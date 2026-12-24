"""副本注册表：合并副本的静态配置与运行期指标，输出路由器可消费的 Replica 快照。

静态部分来自部署配置，动态部分来自 vLLM /metrics（采集线程写入），健康状态来自
采集成败。路由器拿到的是不可变快照，不会与后台线程边写边读。

并发约定：注册表本身不加锁，由单个采集线程更新、多个读线程取快照；需要多线程
写入时由调用方加锁。初始 healthy=False：未采到指标前，不把请求路由到尚未确认
启动的副本。
"""

from __future__ import annotations

import time

# deque：记录前缀哈希写入顺序，用于有界淘汰（近似 LRU）。
from collections import deque
from dataclasses import dataclass, field

from hive.kernel.router import Replica


@dataclass(frozen=True)
class ReplicaSpec:
    """一个副本的静态配置。

    name            唯一名字，重复会在注册表构造时报错。
    base_url        OpenAI 兼容根地址（含 /v1）。
    metrics_url     /metrics 地址；空串时由 base_url 推导（见 collector.py）。
    capabilities    能力标签（如 {"chat", "json"}），路由器做硬过滤。
    models          可服务的模型名；空集合表示通配（兼容未填 models 的旧配置）。
    cost_per_token  相对单价，越小越便宜；本地免费副本填 0.0。
    total_kv_blocks 引擎 KV 总块数（M0 实测 2987）；0 表示未知，此时无法从
                    gpu_cache_usage_perc 换算空闲块，注册表保留上一次的值。
    """

    name: str
    base_url: str
    metrics_url: str = ""
    capabilities: frozenset[str] = frozenset()
    models: frozenset[str] = frozenset()
    cost_per_token: float = 0.0
    total_kv_blocks: int = 0

    def validate(self) -> None:
        """检查静态配置；不合法抛 ValueError。"""
        if not self.name.strip():
            raise ValueError("ReplicaSpec.name 不能为空")
        if not self.base_url.strip():
            raise ValueError(f"{self.name}: base_url 不能为空")
        if self.metrics_url and not self.metrics_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError(f"{self.name}: metrics_url 必须是 http(s) 地址")
        if self.cost_per_token < 0:
            raise ValueError(f"{self.name}: cost_per_token 不能为负")
        if self.total_kv_blocks < 0:
            raise ValueError(f"{self.name}: total_kv_blocks 不能为负")
        # 空字符串模型名会让 request.model in models 永远不命中，须在启动期报错。
        if any(not model.strip() for model in self.models):
            raise ValueError(f"{self.name}: models 里不能有空字符串")


@dataclass
class ReplicaState:
    """一个副本的最新观测值（可变，由采集线程更新）。"""

    spec: ReplicaSpec
    free_kv_blocks: int
    inflight: int = 0
    queue_depth: int = 0
    prefix_hashes: frozenset[str] = frozenset()
    # prefix_hashes 负责成员判断，prefix_order 只维护先进先出的淘汰顺序（近似 LRU）。
    prefix_order: deque[str] = field(default_factory=deque)
    healthy: bool = False
    last_update: float = 0.0


class ReplicaRegistry:
    """保存所有副本的静态配置与最新状态。

    用法：ReplicaRegistry([spec...]) → update_from_metrics() / record_prefix()
    → snapshot() 输出路由用的不可变快照。
    """

    def __init__(self, specs: list[ReplicaSpec]) -> None:
        """按配置创建注册表；初始状态为未观测、不健康，名字重复抛 ValueError。"""
        self._states: dict[str, ReplicaState] = {}

        for spec in specs:
            spec.validate()
            if spec.name in self._states:
                raise ValueError(f"副本名重复：{spec.name}")
            self._states[spec.name] = ReplicaState(
                spec=spec,
                free_kv_blocks=spec.total_kv_blocks,
                healthy=False,
            )

    def names(self) -> list[str]:
        """返回所有副本名（升序，便于日志/测试）。"""
        return sorted(self._states)

    def get(self, name: str) -> ReplicaSpec:
        """按名字取静态配置；不存在时抛 KeyError。"""
        return self._states[name].spec

    def register(self, spec: ReplicaSpec, *, healthy: bool = False) -> None:
        """运行时注册一个新副本。

        healthy 默认 False：刚注册的副本尚未采到指标，不应立即接流量；管理员确认
        已启动时可传 True。名字已存在抛 ValueError（不静默覆盖，避免丢掉旧状态）。
        """
        spec.validate()
        if spec.name in self._states:
            raise ValueError(f"副本已存在：{spec.name}")

        self._states[spec.name] = ReplicaState(
            spec=spec,
            free_kv_blocks=spec.total_kv_blocks,
            healthy=healthy,
        )

    def unregister(self, name: str) -> None:
        """移除一个副本；不存在时抛 KeyError。"""
        if name not in self._states:
            raise KeyError(name)
        del self._states[name]

    def update(
        self,
        name: str,
        *,
        free_kv_blocks: int | None = None,
        inflight: int | None = None,
        queue_depth: int | None = None,
        prefix_hashes: frozenset[str] | None = None,
        healthy: bool | None = None,
        now: float | None = None,
    ) -> None:
        """手动更新一个副本的观测值；各字段传 None 表示不改。

        now 可注入（perf_counter 秒）。负的 free/inflight/queue 抛 ValueError，
        未知名字抛 KeyError（拼错名字必须立刻暴露）。
        """
        state = self._states[name]

        if free_kv_blocks is not None:
            if free_kv_blocks < 0:
                raise ValueError(f"{name}: free_kv_blocks 不能为负")
            state.free_kv_blocks = free_kv_blocks
        if inflight is not None:
            if inflight < 0:
                raise ValueError(f"{name}: inflight 不能为负")
            state.inflight = inflight
        if queue_depth is not None:
            if queue_depth < 0:
                raise ValueError(f"{name}: queue_depth 不能为负")
            state.queue_depth = queue_depth
        if prefix_hashes is not None:
            state.prefix_hashes = frozenset(prefix_hashes)
            # 整体替换前缀集合时同步重置淘汰顺序；是近似 LRU，但比保留旧顺序更不易误删新条目。
            state.prefix_order = deque(state.prefix_hashes)
        if healthy is not None:
            state.healthy = healthy

        state.last_update = time.perf_counter() if now is None else now

    def record_prefix(
        self, name: str, prefix_hash: str, *, max_entries: int = 64
    ) -> None:
        """记录"该副本刚成功处理过这个前缀"，供路由做前缀亲和。

        max_entries 默认 64（经验值）：vLLM 前缀缓存按 block 淘汰，这里只是近似
        提示，保留太多会退化成历史访问记录、降低命中准确率。
        近似而非精确：成功转发才记录；按写入顺序淘汰（近似 LRU）；不做 TTL——
        vLLM 淘汰后这里可能仍认为命中，但前缀只是打分权重，选错副本只会少省
        prefill，不会产生错误响应。
        并发：可能被多个 HTTP 线程同时调用。集合以整体替换 frozenset 的方式更新，
        读者只会看到旧集合或新集合；prefix_order 的淘汰顺序在极端并发下可能略有
        偏差，只影响淘汰对象，不影响路由正确性。
        """
        if not prefix_hash:
            return

        state = self._states[name]
        if prefix_hash in state.prefix_hashes:
            return

        order = state.prefix_order
        order.append(prefix_hash)
        current = state.prefix_hashes | {prefix_hash}

        while len(order) > max_entries:
            dropped = order.popleft()
            # 同一个 hash 可能被重复 append 过；只有它已经不在新集合里时才真正删。
            if dropped != prefix_hash:
                current = current - {dropped}

        state.prefix_hashes = frozenset(current)

    def update_from_metrics(
        self,
        name: str,
        metrics: dict[str, float],
        now: float | None = None,
    ) -> None:
        """从 vLLM /metrics 的一帧更新副本状态。

        free_kv_blocks = total_kv_blocks × (1 - gpu_cache_usage_perc)；
        inflight = vllm:num_requests_running；queue_depth = vllm:num_requests_waiting。
        指标缺失的字段保持原值；本帧非空即置 healthy=True。未知名字抛 KeyError。
        """
        state = self._states[name]
        usage = metrics.get("vllm:gpu_cache_usage_perc")

        if usage is not None and state.spec.total_kv_blocks > 0:
            # 使用率可能因统计口径略超 1；钳到 [0, 1] 避免负数块数。
            usage = min(1.0, max(0.0, float(usage)))
            state.free_kv_blocks = max(
                0, round(state.spec.total_kv_blocks * (1.0 - usage))
            )

        running = metrics.get("vllm:num_requests_running")
        if running is not None:
            state.inflight = max(0, int(running))

        waiting = metrics.get("vllm:num_requests_waiting")
        if waiting is not None:
            state.queue_depth = max(0, int(waiting))

        if metrics:
            state.healthy = True

        state.last_update = time.perf_counter() if now is None else now

    def mark_unhealthy(self, name: str) -> None:
        """把一个副本标记为不健康；未知名字抛 KeyError。"""
        self._states[name].healthy = False

    def snapshot(self) -> list[Replica]:
        """返回路由用的不可变快照，按名字升序。"""
        return [
            Replica(
                name=state.spec.name,
                capabilities=state.spec.capabilities,
                models=state.spec.models,
                free_kv_blocks=state.free_kv_blocks,
                inflight=state.inflight,
                queue_depth=state.queue_depth,
                cost_per_token=state.spec.cost_per_token,
                prefix_hashes=state.prefix_hashes,
                healthy=state.healthy,
            )
            for state in (self._states[name] for name in sorted(self._states))
        ]
