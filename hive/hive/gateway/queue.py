"""网关内部排队：请求先入队，由调度线程分批准入，能赶上 deadline 就等、赶不上才拒。

相比"准入不过就 429"的 MVP 语义，排队层让只差几百毫秒的请求等到容量而不是直接
拒绝；仍在 deadline 不够或客户端断开时快速失败。

estimated_service_s 只用于判断"继续等是否还来得及"，不参与准入本身；宁可保守早拒，
也不要拖到 deadline 之后才失败（浪费 GPU 算力）。
"""

from __future__ import annotations

import itertools
import threading

# perf_counter：单调时钟，deadline 与等待计时不受系统时间调整影响。
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from hive.kernel.admission import AdmissionController
from hive.kernel.scheduler import AdaptiveBatcher, ModelRequest, Priority


@dataclass(frozen=True)
class QueueConfig:
    """网关队列参数；每个取值都直接影响延迟与吞吐。

    max_wait_ms=30000          无 X-Hive-Deadline-Ms 时的默认最长排队时间；
                               sysdoctor 一次分析类子任务在 c=8 约 29s，再长应由
                               调用方降级，而不是继续占队列。
    estimated_service_s=12     无 max_tokens 时的兜底服务时间（M0 c=16 的 128
                               token E2E 约 11.8s）。真实 600 token 输出在 c=16
                               约 52s，故正常请求用 estimate_service_s(max_tokens)。
    ttft_ms=400                首 token 延迟（M0 c=16 P50 TTFT≈374ms，取保守值）。
    tpot_ms=84                 每输出 token 的解码时间（M0 c=16 TPOT≈84.6ms）。
    dispatch_interval_ms=5     调度轮询间隔，比 T4 单步（24–85ms）小一个量级，
                               不增加延迟也不空转烧 CPU。
    max_queue_depth=256        排队上限，超过即 queue_full 快速失败，防止进程内存
                               被无限增长的队列打爆。
    """

    max_wait_ms: float = 30000.0
    estimated_service_s: float = 12.0
    ttft_ms: float = 400.0
    tpot_ms: float = 84.0
    dispatch_interval_ms: float = 5.0
    max_queue_depth: int = 256

    def validate(self) -> None:
        """检查参数；不合法抛 ValueError。"""
        if self.max_wait_ms <= 0:
            raise ValueError("max_wait_ms 必须 > 0")
        if self.estimated_service_s <= 0:
            raise ValueError("estimated_service_s 必须 > 0")
        if self.ttft_ms < 0:
            raise ValueError("ttft_ms 不能为负")
        if self.tpot_ms <= 0:
            raise ValueError("tpot_ms 必须 > 0")
        if self.dispatch_interval_ms <= 0:
            raise ValueError("dispatch_interval_ms 必须 > 0")
        if self.max_queue_depth < 1:
            raise ValueError("max_queue_depth 必须 >= 1")

    def estimate_service_s(self, max_tokens: int) -> float:
        """按输出长度估算服务时间（秒）：TTFT + max_tokens × TPOT。

        max_tokens <= 0（未知）时退回 estimated_service_s。线性模型忽略了输入
        prefill 的影响，长 prompt 场景偏乐观，但足以回答"继续等是否来得及"。
        不用 est_tokens 估算：它包含输入，乘 TPOT 会把输入重复计费。
        """
        if max_tokens <= 0:
            return self.estimated_service_s
        return (self.ttft_ms + max_tokens * self.tpot_ms) / 1000.0


@dataclass(frozen=True)
class QueueOutcome:
    """一个排队请求的最终结果。

    reason：ok / deadline_exceeded / queue_full / cancelled / shutting_down /
    timeout，或 AdmissionDecision 的拒绝原因。retry_after_ms 仅拒绝时有意义
    （写入 Retry-After），wait_ms 为入队到放行的毫秒数（仅放行时有意义）。
    """

    allowed: bool
    reason: str
    retry_after_ms: int = 0
    wait_ms: float = 0.0


@dataclass
class QueuedRequest:
    """一次排队中的请求，HTTP 线程与调度线程通过它交接结果。

    状态机：waiting → allowed / rejected / cancelled。
    用 Event 而非 Condition：每个请求只等一次结果，语义更窄、更不易写错，
    wait(timeout) 还能兜住调度线程挂死的极端情况。
    """

    request_id: str
    model_request: ModelRequest
    payload: dict
    submitted_at: float
    deadline_at: float
    replica_name: str = ""
    _event: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _outcome: QueueOutcome | None = None
    _cancelled: bool = False

    def resolve(self, outcome: QueueOutcome) -> bool:
        """写入最终结果并唤醒等待线程；重复 resolve 只认第一次。

        返回 True 表示本次写入生效；False 表示已有结果（如已被 cancel），
        调用方需据此处理"名额已拿到但请求已取消"的竞态。
        """
        with self._lock:
            if self._outcome is not None:
                return False
            self._outcome = outcome
            self._event.set()
            return True

    def cancel(self) -> None:
        """标记取消；如果还没出结果，立即以 cancelled 结束。"""
        with self._lock:
            self._cancelled = True
            if self._outcome is None:
                self._outcome = QueueOutcome(False, "cancelled")
                self._event.set()

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    @property
    def done(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout_s: float | None = None) -> QueueOutcome:
        """阻塞等待结果；超时返回 timeout 结果，不修改内部状态。"""
        self._event.wait(timeout_s)
        with self._lock:
            return self._outcome or QueueOutcome(False, "timeout")


@dataclass
class QueueStats:
    """队列侧统计，和网关 HTTP 统计分开看。"""

    admitted: int = 0
    rejected: dict[str, int] = field(default_factory=dict)
    wait_ms_max: float = 0.0
    wait_ms_total: float = 0.0
    wait_count: int = 0
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def record(self, outcome: QueueOutcome) -> None:
        with self._lock:
            if outcome.allowed:
                self.admitted += 1
                self.wait_ms_total += outcome.wait_ms
                self.wait_count += 1
                self.wait_ms_max = max(self.wait_ms_max, outcome.wait_ms)
            else:
                self.rejected[outcome.reason] = self.rejected.get(outcome.reason, 0) + 1

    def snapshot(self) -> dict:
        with self._lock:
            average = self.wait_ms_total / self.wait_count if self.wait_count else 0.0
            return {
                "admitted": self.admitted,
                "rejected": dict(self.rejected),
                "wait_ms_max": self.wait_ms_max,
                "wait_ms_avg": average,
            }


def _max_tokens_from_payload(payload: dict) -> int:
    """从 OpenAI 请求体取输出上限；缺失或非法时返回 0。

    返回 0 让 estimate_service_s(0) 退回调用方配置的兜底值，而不是默认按 128 估：
    强行假设 128 会把用 estimated_service_s 做快速测试的部署突然估成 11s。
    从 payload 现取而非改 ModelRequest 的公共字段：请求体本来就在手边，取一次 O(1)。
    """
    value = payload.get("max_tokens") if isinstance(payload, dict) else None
    if value is None:
        return 0
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 0


class SchedulerService:
    """把 AdaptiveBatcher 与 AdmissionController 串联的网关调度器。

    网关启动时创建并 start()；HTTP handler 调 submit() 拿 QueuedRequest 并等待结果。
    """

    def __init__(
        self,
        batcher: AdaptiveBatcher,
        admission: AdmissionController,
        config: QueueConfig | None = None,
        free_kv_provider: Callable[[], int] | None = None,
        replica_free_kv_provider: Callable[[str], int] | None = None,
    ) -> None:
        """构造调度器；此时尚未启动调度线程（需显式 start()）。

        batcher 的 max_batch_size 不得超过 admission 的 max_inflight（网关启动时
        校验），admission 必须线程安全。free_kv_provider 提供单副本模式的全局空闲
        KV（None 时视为充足）；replica_free_kv_provider 按副本名返回空闲块，
        请求带 replica_name 时优先使用。
        """
        self.batcher = batcher
        self.admission = admission
        self.config = config or QueueConfig()
        self.config.validate()
        self._free_kv = free_kv_provider or (lambda: 1_000_000_000)
        self._replica_free_kv = replica_free_kv_provider

        self._requests: dict[str, QueuedRequest] = {}
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._counter = itertools.count()
        self.stats = QueueStats()

    # ── 生命周期 ──────────────────────────────────────────────────────

    def start(self) -> None:
        """启动调度线程；重复调用不会起第二个。"""
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """停止调度线程，并把还在排队的请求标记为 shutting_down。"""
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

        with self._lock:
            pending = list(self._requests.values())
            self._requests.clear()
        for request in pending:
            request.resolve(QueueOutcome(False, "shutting_down"))

    # ── 提交 / 取消 ───────────────────────────────────────────────────

    def submit(
        self,
        payload: dict,
        priority: int = 1,
        deadline_ms: float | None = None,
        est_tokens: int = 256,
        replica_name: str = "",
    ) -> QueuedRequest:
        """把请求放入队列，返回可等待的句柄。

        deadline_ms 为客户端相对 deadline（毫秒），None 用 config.max_wait_ms。
        队列满时返回已 resolve 的句柄（reason="queue_full"），调用方无需特判。
        """
        now = time.perf_counter()

        with self._lock:
            if self.batcher.pending_count() >= self.config.max_queue_depth:
                request_id = f"q{next(self._counter)}"
                queued = QueuedRequest(
                    request_id=request_id,
                    model_request=ModelRequest(request_id=request_id, payload=payload),
                    payload=payload,
                    submitted_at=now,
                    deadline_at=now,
                    replica_name=replica_name,
                )
                queued.resolve(QueueOutcome(False, "queue_full", retry_after_ms=100))
                return queued

            request_id = f"q{next(self._counter)}"
            wait_s = (
                self.config.max_wait_ms / 1000.0
                if deadline_ms is None
                else max(0.0, float(deadline_ms) / 1000.0)
            )
            deadline_at = now + wait_s

            model_request = ModelRequest(
                request_id=request_id,
                priority=Priority(int(priority)),
                est_tokens=max(1, int(est_tokens)),
                enqueue_at=now,
                deadline_at=deadline_at,
                payload=payload,
            )
            queued = QueuedRequest(
                request_id=request_id,
                model_request=model_request,
                payload=payload,
                submitted_at=now,
                deadline_at=deadline_at,
                replica_name=replica_name,
            )
            self._requests[request_id] = queued
            self.batcher.submit(model_request)

        self._wake.set()
        return queued

    def cancel(self, queued: QueuedRequest) -> QueueOutcome:
        """取消还在排队的请求（客户端超时/断开时调用）。

        竞态：cancel 与调度线程放行同时发生时，queued.cancel() 不会覆盖已有的
        allowed 结果，返回值仍为 allowed——调用方必须继续转发并 release，
        否则会永久漏掉一个在飞名额。
        """
        with self._lock:
            self._requests.pop(queued.request_id, None)

        # 调度线程已给出结果时 cancel 不覆盖它；统计已由 _finish 记过，不能重复记。
        already_done = queued.done
        queued.cancel()
        outcome = queued.wait(0)
        if not already_done:
            self.stats.record(outcome)
        return outcome

    # ── 调度循环 ──────────────────────────────────────────────────────

    def _loop(self) -> None:
        """调度线程主循环：出队 → 准入 → 放行/重排。

        AdaptiveBatcher 内部是普通 deque，非线程安全：submit() 与出队/重排必须用
        同一把 self._lock 串行化，否则可能丢请求或抛 IndexError。
        """
        while not self._stop.is_set():
            with self._lock:
                batch = self.batcher.next_batch()
            if not batch:
                self._wake.wait(self.config.dispatch_interval_ms / 1000.0)
                self._wake.clear()
                continue

            blocked = self._dispatch(batch)
            if blocked:
                # 队头被在飞上限挡住：等一个调度间隔再试，避免 100% CPU 空转。
                self._wake.wait(self.config.dispatch_interval_ms / 1000.0)
                self._wake.clear()

    def _dispatch(self, batch: list[ModelRequest]) -> bool:
        """处理一批请求；返回 True 表示队头被挡住、需稍后重试。

        一旦某请求因容量不足被重排，其后的请求必须一起重排，否则低优先级请求
        会越过它先跑，破坏同优先级 FIFO。
        """
        for index, model_request in enumerate(batch):
            with self._lock:
                queued = self._requests.get(model_request.request_id)

            # 请求可能被 cancel() 移除了；跳过即可，不用报错。
            if queued is None:
                continue

            now = time.perf_counter()

            # 1. 已经错过 deadline：直接拒，不再浪费一次准入判断。
            if now >= model_request.deadline_at:
                self._finish(queued, QueueOutcome(False, "deadline_exceeded"))
                continue

            # 多副本模式下按选中的副本取空闲块；否则用全局观测。
            if queued.replica_name and self._replica_free_kv is not None:
                free_kv_blocks = self._replica_free_kv(queued.replica_name)
            else:
                free_kv_blocks = self._free_kv()

            decision = self.admission.try_admit(
                est_tokens=model_request.est_tokens,
                free_kv_blocks=free_kv_blocks,
                priority=int(model_request.priority),
            )

            if decision.allowed:
                wait_ms = (time.perf_counter() - model_request.enqueue_at) * 1000.0
                self._finish(
                    queued,
                    QueueOutcome(True, "ok", wait_ms=wait_ms),
                )
                continue

            # 2. 现在放不进去，先判断继续等是否还来得及。用请求自己的 max_tokens
            #    估算而非固定 12s：600 token 输出在 c=16 约 52s，固定值会误判"来得及"。
            estimated_service_s = self.config.estimate_service_s(
                _max_tokens_from_payload(queued.payload)
            )
            if time.perf_counter() + estimated_service_s > model_request.deadline_at:
                self._finish(
                    queued,
                    QueueOutcome(
                        False,
                        decision.reason,
                        retry_after_ms=decision.retry_after_ms,
                    ),
                )
                continue

            # 3. 还来得及：当前请求与后续请求一起放回队首，保持 FIFO。
            #    逐个 appendleft 会颠倒顺序（[A,B,C]→[C,B,A]），必须反向回放。
            with self._lock:
                for pending in reversed(batch[index:]):
                    self.batcher.requeue(pending)
            return True

        return False

    def _finish(self, queued: QueuedRequest, outcome: QueueOutcome) -> None:
        """移除映射、唤醒 HTTP 线程、记统计。

        竞态：调度线程放行后 HTTP 线程才 cancel 时，resolve 会被拒（已有 cancelled
        结果），此时必须 release，否则准入名额永久泄漏。
        """
        with self._lock:
            self._requests.pop(queued.request_id, None)

        accepted = queued.resolve(outcome)
        if not accepted:
            if outcome.allowed:
                self.admission.release(int(queued.model_request.priority))
            return

        self.stats.record(outcome)

    def snapshot(self) -> dict:
        """返回队列看板：深度 + 放行/拒绝 + 等待时间。"""
        with self._lock:
            batcher = self.batcher.snapshot()
        stats = self.stats.snapshot()
        return {
            "queue_depth": batcher["total"],
            "batcher": batcher,
            **stats,
        }
