"""网关配置：只放"怎么连上游"和"多久刷新 KV"，不放准入门槛。

准入门槛在 `hive.kernel.admission.AdmissionConfig` 里，两者分开的好处是：
网关可以换上游/换端口，而准入策略（以及它的单测）不用跟着动。
"""

from __future__ import annotations

# json：从 --replicas-json 文件读副本列表 / 写回动态注册结果。
import json

# os.replace：原子替换配置文件，避免写一半进程退出留下坏 JSON。
import os
from dataclasses import dataclass

from hive.kernel.registry import ReplicaSpec
from hive.kernel.router import RouterConfig


@dataclass(frozen=True)
class GatewayConfig:
    """一次网关进程的全部连接参数。

    字段说明
    --------
    upstream_base_url : str
        vLLM 的 OpenAI 兼容根地址，必须含 `/v1`。
    api_key : str
        转发时放进 `Authorization` 的 Bearer token；本地 vLLM 随便填。
    upstream_timeout_s : float
        单次上游 HTTP 操作超时；必须 > 0，否则流式读会永久挂住。
    metrics_url : str
        vLLM `/metrics` 地址；空串表示不采样，KV 闸门用 fallback 值。
    metrics_ttl_ms : int
        指标缓存刷新间隔（毫秒）。200ms 是"比准入热路径慢、又比一次
        decode 快"的折中；设 0 会让后台线程空转。
    fallback_free_kv_blocks : int
        没有指标时返回的"空闲块数"。默认给一个很大的值，等价于
        "KV 闸门暂时不生效"；不要让缺指标变成"所有请求都被拒"。
    default_max_tokens : int
        请求体没带 `max_tokens` 时用于估算 token 的默认输出长度。
    enable_queue : bool
        是否启用网关内排队。False 时保持 MVP 语义：准入不过直接 429；
        True 时先排队，能赶上 deadline 就等，赶不上才拒。
    queue_max_wait_ms : float
        没有 `X-Hive-Deadline-Ms` 时的默认最长排队时间。
    queue_estimated_service_s : float
        单个请求的预估服务时间，用于判断“再等还来不来得及”。
    queue_dispatch_interval_ms : float
        调度线程轮询间隔。
    queue_max_depth : int
        队列最大长度；超过就 `queue_full` 快速失败。
    replicas : tuple[ReplicaSpec, ...]
        多副本配置；非空时启用路由，`upstream_base_url` 只作为兜底。
        每个副本带名字、base_url、capabilities、成本、KV 总量。
    replica_metrics_interval_s : float
        多副本模式下每副本 `/metrics` 的采集间隔。
    replica_failure_threshold : int
        连续采集失败多少次后把副本标记为不健康。
    enable_replica_collector : bool
        是否启动每副本 `/metrics` 采集线程。测试里关掉，
        避免后台线程覆盖手工构造的 `Replica` 观测值。
    enable_multi_upstream : bool
        强制启用多上游模式（即使 replicas 为空），用于运行时
        `POST /admin/replicas` 动态注册副本。
    replicas_file : str
        动态注册要写回的 JSON 路径；空串表示不持久化。
        通常就是 `--replicas-json` 的路径。
    router_config : RouterConfig
        路由打分权重；默认值见 kernel/router.py。
    """

    upstream_base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = "EMPTY"
    upstream_timeout_s: float = 120.0
    metrics_url: str = ""
    metrics_ttl_ms: int = 200
    fallback_free_kv_blocks: int = 1_000_000_000
    default_max_tokens: int = 128
    enable_queue: bool = False
    queue_max_wait_ms: float = 30000.0
    queue_estimated_service_s: float = 12.0
    queue_dispatch_interval_ms: float = 5.0
    queue_max_depth: int = 256
    replicas: tuple[ReplicaSpec, ...] = ()
    replica_metrics_interval_s: float = 0.5
    replica_failure_threshold: int = 3
    enable_replica_collector: bool = True
    enable_multi_upstream: bool = False
    replicas_file: str = ""
    router_config: RouterConfig = RouterConfig()

    def validate(self) -> None:
        """检查参数是否自相矛盾；不合法抛 ValueError。

        失败行为
        --------
        在 `create_gateway_server` 启动前调用，属于"启动即失败"，
        避免网关跑起来后每个请求都超时或全部被 KV 闸门拒绝。
        """
        if not self.upstream_base_url.strip():
            raise ValueError("upstream_base_url 不能为空")
        if self.upstream_timeout_s <= 0:
            raise ValueError("upstream_timeout_s 必须 > 0")
        if self.metrics_ttl_ms <= 0:
            raise ValueError("metrics_ttl_ms 必须 > 0")
        if self.fallback_free_kv_blocks < 0:
            raise ValueError("fallback_free_kv_blocks 不能为负")
        if self.default_max_tokens < 1:
            raise ValueError("default_max_tokens 必须 >= 1")
        if self.queue_max_wait_ms <= 0:
            raise ValueError("queue_max_wait_ms 必须 > 0")
        if self.queue_estimated_service_s <= 0:
            raise ValueError("queue_estimated_service_s 必须 > 0")
        if self.queue_dispatch_interval_ms <= 0:
            raise ValueError("queue_dispatch_interval_ms 必须 > 0")
        if self.queue_max_depth < 1:
            raise ValueError("queue_max_depth 必须 >= 1")
        if self.replica_metrics_interval_s <= 0:
            raise ValueError("replica_metrics_interval_s 必须 > 0")
        if self.replica_failure_threshold < 1:
            raise ValueError("replica_failure_threshold 必须 >= 1")
        self.router_config.validate()

        # 多副本：名字唯一，每个 spec 自己也要通过校验。
        seen: set[str] = set()
        for spec in self.replicas:
            spec.validate()
            if spec.name in seen:
                raise ValueError(f"副本名重复：{spec.name}")
            seen.add(spec.name)


def load_replicas(path: str) -> tuple[ReplicaSpec, ...]:
    """从 JSON 文件读副本列表，供 `--replicas-json` 使用。

    参数
    ----
    path : str
        JSON 文件路径，内容形如：
        ```json
        [
          {"name": "a", "base_url": "http://gpu-a:8000/v1",
           "capabilities": ["chat", "json"],
           "cost_per_token": 0.0, "total_kv_blocks": 2987}
        ]
        ```

    返回
    ----
    tuple[ReplicaSpec, ...]
        按文件顺序返回；是否启用多副本由 `GatewayConfig.replicas` 决定。

    失败行为
    --------
    文件不存在/JSON 非法/顶层不是列表/缺字段时抛 OSError 或 ValueError。
    """
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, list):
        raise ValueError("replicas JSON 顶层必须是列表")

    specs: list[ReplicaSpec] = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("replicas JSON 的每个元素必须是对象")
        if "name" not in item or "base_url" not in item:
            raise ValueError("每个副本必须包含 name 和 base_url")

        specs.append(
            ReplicaSpec(
                name=str(item["name"]),
                base_url=str(item["base_url"]),
                metrics_url=str(item.get("metrics_url") or ""),
                capabilities=frozenset(item.get("capabilities") or []),
                models=frozenset(str(model) for model in (item.get("models") or [])),
                cost_per_token=float(item.get("cost_per_token") or 0.0),
                total_kv_blocks=int(item.get("total_kv_blocks") or 0),
            )
        )

    return tuple(specs)


def save_replicas(
    path: str, specs: list[ReplicaSpec] | tuple[ReplicaSpec, ...]
) -> None:
    """把副本列表写回 JSON（原子替换）。

    参数
    ----
    path : str
        目标文件路径；通常与 `--replicas-json` 一致。
    specs : list[ReplicaSpec] | tuple[ReplicaSpec, ...]
        当前注册表里的静态配置。

    失败行为
    --------
    磁盘/权限错误会抛 OSError；调用方（admin handler）负责转成 500。
    为什么先写 `.tmp` 再 `os.replace`：
        直接覆盖时进程在写一半退出，会留下半截 JSON，下次启动直接挂；
        rename 在同一文件系统上是原子的，要么旧文件、要么新文件。
    """
    data = [
        {
            "name": spec.name,
            "base_url": spec.base_url,
            "metrics_url": spec.metrics_url,
            "capabilities": sorted(spec.capabilities),
            "models": sorted(spec.models),
            "cost_per_token": spec.cost_per_token,
            "total_kv_blocks": spec.total_kv_blocks,
        }
        for spec in specs
    ]

    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)
