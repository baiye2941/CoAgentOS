"""把 vLLM 的 `/metrics` 缓存成准入能直接用的 `free_kv_blocks`。

为什么不在每次 `try_admit` 里现抓：
    抓一次要几毫秒到几秒（网络/序列化），而准入在请求热路径上；
    让每个请求都等一次抓取，会把网关自己变成瓶颈。
    这里用后台线程按 TTL 刷新，热路径只读一个整数。

口径
----
vLLM 暴露的是 `vllm:gpu_cache_usage_perc`（0–1 的比例），
不是"空闲块数"。换算公式：

    free_blocks = total_kv_blocks × (1 - gpu_cache_usage_perc)

`total_kv_blocks` 由启动参数传入（M0 实测 2987）；不知道时用 fallback，
等价于"KV 闸门暂时不生效"，避免因为拿不到指标而拒绝所有请求。
"""

from __future__ import annotations

# threading：后台刷新线程；time：TTL 判断和等待。
import threading
from collections.abc import Callable

# scrape_metrics：复用压测器那边的 Prometheus 解析，避免两套解析逻辑。
from hive.bench.metrics import scrape_metrics


class MetricsCache:
    """周期性抓取 `/metrics`，对外只暴露一个整数。

    谁产出：网关启动时创建并 `start()`。
    谁消费：`GatewayHandler` 在每次准入前调用 `free_kv_blocks()`。
    """

    def __init__(
        self,
        url: str,
        total_kv_blocks: int = 0,
        ttl_ms: int = 200,
        fallback_free_kv_blocks: int = 1_000_000_000,
        fetch: Callable[[], dict[str, float]] | None = None,
    ) -> None:
        """构造缓存，此时**还没有开始抓取**。

        参数
        ----
        url : str
            `/metrics` 地址；空串表示不采样。
        total_kv_blocks : int
            引擎 KV 总块数；0 表示未知，此时始终返回 fallback。
        ttl_ms : int
            刷新间隔（毫秒）；必须 > 0。
        fallback_free_kv_blocks : int
            没指标/抓取失败时返回的值；默认很大，等价于跳过 KV 闸门。
        fetch : Callable | None
            无参抓取函数；测试注入假实现，生产用 url。
        """
        if ttl_ms <= 0:
            raise ValueError("ttl_ms 必须 > 0")
        if total_kv_blocks < 0:
            raise ValueError("total_kv_blocks 不能为负")

        self._url = url
        self._total_kv_blocks = total_kv_blocks
        self._ttl_s = ttl_ms / 1000.0
        self._fallback = fallback_free_kv_blocks
        self._fetch = fetch or (lambda: scrape_metrics(url, timeout_s=2.0))

        self._value = fallback_free_kv_blocks
        self._errors: list[str] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """启动后台刷新线程；没有 metrics_url 或已启动时什么都不做。"""
        if not self._url:
            return
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        """线程主循环：抓一帧 → 更新 → 等 TTL。"""
        while not self._stop_event.is_set():
            try:
                metrics = self._fetch()
            except Exception as exc:  # noqa: BLE001 —— 采样是旁路，不能把网关带崩
                self._record_error(f"{type(exc).__name__}: {exc}")
            else:
                self._update(metrics)
            # Event.wait 让 stop() 能立刻唤醒，不用等满一个 TTL。
            self._stop_event.wait(self._ttl_s)

    def _update(self, metrics: dict[str, float]) -> None:
        """把一帧指标换算成 free_kv_blocks。

        参数
        ----
        metrics : dict[str, float]
            `parse_prometheus` 的结果；缺 `gpu_cache_usage_perc` 时保持旧值。
        """
        usage = metrics.get("vllm:gpu_cache_usage_perc")
        if usage is None:
            return

        # 使用率可能因版本/统计口径略超 1；钳到 [0, 1] 避免负数块数。
        usage = min(1.0, max(0.0, float(usage)))
        if self._total_kv_blocks > 0:
            free = round(self._total_kv_blocks * (1.0 - usage))
        else:
            free = self._fallback

        with self._lock:
            self._value = max(0, int(free))

    def _record_error(self, message: str) -> None:
        """记录最近 5 条抓取错误，供 `/metrics` 和排查使用。"""
        with self._lock:
            self._errors.append(message)
            if len(self._errors) > 5:
                self._errors = self._errors[-5:]

    def free_kv_blocks(self) -> int:
        """返回最近一次换算出的空闲块数（只读，不会触发网络）。"""
        with self._lock:
            return self._value

    def snapshot(self) -> dict:
        """返回看板需要的快照。"""
        with self._lock:
            return {
                "free_kv_blocks": self._value,
                "total_kv_blocks": self._total_kv_blocks,
                "errors": list(self._errors),
            }

    def stop(self) -> None:
        """停止后台线程；没有启动过时安全返回。"""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self._ttl_s + 1)
