"""副本指标采集：定期抓每个副本的 `/metrics`，写进注册表。

为什么单独一个模块
------------------
    `registry.py` 只负责“存状态”，不联网；
    `metrics.py` 只负责“抓一帧/解析”，不关心副本；
    本模块把两者接起来：按 `CollectorConfig.interval_s` 轮询，
    成功就 `update_from_metrics`，连续失败就 `mark_unhealthy`。

设计取舍
--------
    - 采集失败不抛异常：一个副本指标接口挂了，不能让整个注册表停止更新；
    - 连续失败 `failure_threshold` 次才标记不健康：一次超时可能只是抖动；
    - 成功一次就把失败计数清零，并恢复 healthy（由 update_from_metrics 设置）。
"""

from __future__ import annotations

# threading：后台采集线程 + 错误列表锁。
import threading

# Callable：fetch_factory 的类型。
from collections.abc import Callable

# time：Event.wait 控制轮询间隔。
# dataclass：采集参数。
from dataclasses import dataclass

# make_url_fetcher：复用压测器的抓取/解析逻辑，不重复写 urllib。
from hive.bench.metrics import make_url_fetcher
from hive.kernel.registry import ReplicaRegistry, ReplicaSpec


@dataclass(frozen=True)
class CollectorConfig:
    """采集器参数。

    字段说明
    --------
    interval_s : float
        轮询间隔（秒）；必须 > 0。
    timeout_s : float
        单次 `/metrics` 抓取超时；必须 > 0。
    failure_threshold : int
        连续失败多少次后标记不健康；必须 >= 1。
    """

    interval_s: float = 0.5
    timeout_s: float = 2.0
    failure_threshold: int = 3

    def validate(self) -> None:
        """检查参数；不合法抛 ValueError。"""
        if self.interval_s <= 0:
            raise ValueError("interval_s 必须 > 0")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s 必须 > 0")
        if self.failure_threshold < 1:
            raise ValueError("failure_threshold 必须 >= 1")


def metrics_url_for(spec: ReplicaSpec) -> str:
    """返回副本的 `/metrics` 地址。

    参数
    ----
    spec : ReplicaSpec
        静态配置；显式 `metrics_url` 优先，否则从 `base_url` 推导。

    返回
    ----
    str
        例如 `http://h:8000/v1` → `http://h:8000/metrics`。

    失败行为
    --------
    base_url 不以 `/v1` 结尾时也会直接拼 `/metrics`；
    这是约定，不是错误——部署时可以显式填 `metrics_url` 避免歧义。
    """
    if spec.metrics_url:
        return spec.metrics_url

    base = spec.base_url.rstrip("/")
    base = base.removesuffix("/v1")
    return base + "/metrics"


class ReplicaCollector:
    """按固定间隔采集所有副本指标。

    谁产出：网关启动时创建并 `start()`。
    谁消费：`registry.snapshot()` → `choose_replica()`。
    """

    def __init__(
        self,
        registry: ReplicaRegistry,
        config: CollectorConfig | None = None,
        fetch_factory: Callable[[ReplicaSpec], Callable[[], dict[str, float]]]
        | None = None,
    ) -> None:
        """构造采集器，此时**还没有开始轮询**。

        参数
        ----
        registry : ReplicaRegistry
            要更新的注册表。
        config : CollectorConfig | None
            轮询参数；None 用默认值。
        fetch_factory : Callable | None
            输入 ReplicaSpec，返回一个无参 fetch；测试可注入假实现。
            生产默认用 `make_url_fetcher(metrics_url_for(spec), timeout_s)`。
        """
        self.registry = registry
        self.config = config or CollectorConfig()
        self.config.validate()

        self._fetch_factory = fetch_factory or (
            lambda spec: make_url_fetcher(
                metrics_url_for(spec),
                timeout_s=self.config.timeout_s,
            )
        )
        self._failures = {name: 0 for name in registry.names()}
        self._errors: list[str] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """启动后台采集线程；重复调用不会起第二个。"""
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """停止后台线程；没有启动过时安全返回。"""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self.config.interval_s + 1)

    def _run(self) -> None:
        """线程主循环：采一轮 → 等一个间隔。"""
        while not self._stop_event.is_set():
            self.collect_once()
            self._stop_event.wait(self.config.interval_s)

    def collect_once(self) -> dict[str, int]:
        """同步采集一轮，返回 {"ok": n, "failed": m}。

        失败行为
        --------
        单个副本失败只记录并继续，不抛异常；`fetch_factory` 自己抛异常也会被兜住。
        """
        ok = 0
        failed = 0

        for name in self.registry.names():
            spec = self.registry.get(name)
            try:
                metrics = self._fetch_factory(spec)()
            except Exception as exc:  # noqa: BLE001 —— 采集是旁路，必须兜住
                failed += 1
                self._record_failure(name, exc)
                continue

            self.registry.update_from_metrics(name, metrics)
            with self._lock:
                self._failures[name] = 0
            ok += 1

        return {"ok": ok, "failed": failed}

    def _record_failure(self, name: str, exc: Exception) -> None:
        """累计失败次数；达到阈值后标记不健康。"""
        with self._lock:
            count = self._failures.get(name, 0) + 1
            self._failures[name] = count
            self._errors.append(f"{name}: {type(exc).__name__}: {exc}")
            if len(self._errors) > 5:
                self._errors = self._errors[-5:]

        if count >= self.config.failure_threshold:
            self.registry.mark_unhealthy(name)

    def errors(self) -> list[str]:
        """返回最近 5 条采集错误。"""
        with self._lock:
            return list(self._errors)
