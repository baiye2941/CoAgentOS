"""网关队列（SchedulerService）的离线单元测试。

不走 HTTP：直接 submit + wait，使用真实的
`AdaptiveBatcher` / `AdmissionController`，可精确控制 release 时机。
"""

import time

from hive.gateway.queue import QueueConfig, SchedulerService
from hive.kernel.admission import AdmissionConfig, AdmissionController
from hive.kernel.scheduler import AdaptiveBatcher, BatchConfig


def _service(
    max_inflight: int = 1,
    max_queue_depth: int = 8,
    estimated_service_s: float = 0.5,
    replica_free_kv_provider=None,
) -> tuple[SchedulerService, AdmissionController]:
    """构造一个已启动的调度器与准入控制器。"""
    admission = AdmissionController(
        AdmissionConfig(
            max_inflight=max_inflight,
            min_free_kv_blocks=0,
            rate_per_s=1000,
            burst=1000,
        )
    )
    batcher = AdaptiveBatcher(
        BatchConfig(
            min_wait_ms=0,
            max_wait_ms=5,
            max_batch_size=max_inflight,
            max_batch_tokens=10000,
        )
    )
    service = SchedulerService(
        batcher,
        admission,
        QueueConfig(
            max_wait_ms=5000,
            estimated_service_s=estimated_service_s,
            dispatch_interval_ms=1,
            max_queue_depth=max_queue_depth,
        ),
        replica_free_kv_provider=replica_free_kv_provider,
    )
    service.start()
    return service, admission


def test_estimate_service_scales_with_max_tokens():
    """600 token 输出必须按 ~50s 估算，而不是固定 12s。"""
    config = QueueConfig(estimated_service_s=12.0, ttft_ms=400.0, tpot_ms=84.0)

    assert 3.0 < config.estimate_service_s(32) < 4.0
    assert 50.0 < config.estimate_service_s(600) < 52.0
    # 没有 max_tokens 时才退回固定兜底值。
    assert config.estimate_service_s(0) == 12.0


def test_deadline_check_uses_request_max_tokens():
    """20s deadline + 600 token 输出时，排队已来不及，应快速拒绝而不是等。"""
    service, admission = _service()
    try:
        first = service.submit({"max_tokens": 8}, priority=1, est_tokens=10)
        assert first.wait(1.0).allowed is True

        started = time.perf_counter()
        second = service.submit(
            {"max_tokens": 600},
            priority=1,
            est_tokens=700,
            deadline_ms=20_000,
        )
        outcome = second.wait(1.0)
        elapsed = time.perf_counter() - started

        assert outcome.allowed is False
        assert outcome.reason == "inflight_limit"
        assert elapsed < 1.0
        admission.release(1)
    finally:
        service.stop()


def test_queue_waits_for_release():
    """在飞满时队列等待，而不是立刻 429；release 后放行。"""
    service, admission = _service()
    try:
        first = service.submit({}, priority=1, est_tokens=10)
        assert first.wait(1.0).allowed is True

        second = service.submit({}, priority=1, est_tokens=10)
        time.sleep(0.05)
        assert second.done is False

        admission.release(1)
        outcome = second.wait(1.0)

        assert outcome.allowed is True
        assert outcome.wait_ms >= 30.0
        admission.release(1)
    finally:
        service.stop()


def test_queue_rejects_when_deadline_cannot_be_met():
    """在飞占满 + deadline 太短：应该快速拒绝，而不是排到超时。"""
    service, admission = _service()
    try:
        first = service.submit({}, priority=1, est_tokens=10)
        assert first.wait(1.0).allowed is True

        second = service.submit({}, priority=1, deadline_ms=20, est_tokens=10)
        outcome = second.wait(1.0)

        assert outcome.allowed is False
        assert outcome.reason in ("deadline_exceeded", "inflight_limit")
        admission.release(1)
    finally:
        service.stop()


def test_interactive_is_admitted_before_batch():
    """交互请求优先于后台；后台不会插到交互前面。"""
    service, admission = _service()
    try:
        blocker = service.submit({}, priority=1, est_tokens=10)
        assert blocker.wait(1.0).allowed is True

        batch = service.submit({}, priority=2, deadline_ms=5000, est_tokens=10)
        interactive = service.submit({}, priority=0, deadline_ms=5000, est_tokens=10)
        time.sleep(0.02)

        admission.release(1)
        assert interactive.wait(1.0).allowed is True

        time.sleep(0.02)
        assert batch.done is False

        admission.release(0)
        assert batch.wait(1.0).allowed is True
        admission.release(2)
    finally:
        service.stop()


def test_queue_full_fails_fast():
    """队列深度满时立刻返回 queue_full，不再占内存。"""
    service, admission = _service(max_inflight=1, max_queue_depth=1)
    try:
        first = service.submit({}, priority=1, est_tokens=10)
        assert first.wait(1.0).allowed is True

        second = service.submit({}, priority=1, est_tokens=10)
        third = service.submit({}, priority=1, est_tokens=10)

        outcome = third.wait(0)
        assert outcome.allowed is False
        assert outcome.reason == "queue_full"

        admission.release(1)
        assert second.wait(1.0).allowed is True
        admission.release(1)
    finally:
        service.stop()


def test_cancel_waiting_request():
    """取消排队请求后，调度线程跳过它，不泄漏名额。"""
    service, admission = _service()
    try:
        first = service.submit({}, priority=1, est_tokens=10)
        assert first.wait(1.0).allowed is True

        second = service.submit({}, priority=1, est_tokens=10)
        time.sleep(0.02)

        outcome = service.cancel(second)

        assert outcome.allowed is False
        assert outcome.reason == "cancelled"
        assert second.done is True

        admission.release(1)
        time.sleep(0.02)
        assert admission.inflight == 0
    finally:
        service.stop()


def test_queue_uses_replica_free_kv():
    """多副本队列：按请求携带的副本名取 KV，而不是全局观测。"""
    calls = []

    def provider(name: str) -> int:
        calls.append(name)
        return 0 if name == "empty" else 1000

    service, admission = _service(replica_free_kv_provider=provider)
    try:
        blocked = service.submit(
            {},
            priority=1,
            deadline_ms=20,
            est_tokens=10,
            replica_name="empty",
        )
        outcome = blocked.wait(1.0)

        assert outcome.allowed is False
        assert "empty" in calls
        assert blocked.replica_name == "empty"

        ok = service.submit({}, priority=1, est_tokens=10, replica_name="ok")
        assert ok.wait(1.0).allowed is True
        admission.release(1)
    finally:
        service.stop()


def test_snapshot_reports_queue_and_admitted():
    """看板要能看到队列深度和累计放行数。"""
    service, admission = _service()
    try:
        queued = service.submit({}, priority=1, est_tokens=10)
        assert queued.wait(1.0).allowed is True

        snapshot = service.snapshot()

        assert snapshot["admitted"] == 1
        assert snapshot["queue_depth"] == 0
        assert snapshot["wait_ms_max"] >= 0.0

        admission.release(1)
    finally:
        service.stop()


def test_blocked_batch_requeue_keeps_fifo_order():
    """一批请求被在飞上限挡住后重排，必须保持原 FIFO 顺序而不是反转。"""
    admission = AdmissionController(
        AdmissionConfig(
            max_inflight=1,
            min_free_kv_blocks=0,
            rate_per_s=1000,
            burst=1000,
        )
    )
    batcher = AdaptiveBatcher(
        BatchConfig(
            min_wait_ms=0, max_wait_ms=2, max_batch_size=4, max_batch_tokens=10000
        )
    )
    service = SchedulerService(
        batcher,
        admission,
        QueueConfig(
            max_wait_ms=5000,
            estimated_service_s=0.01,
            dispatch_interval_ms=1,
            max_queue_depth=16,
        ),
    )
    service.start()
    try:
        first = service.submit({"max_tokens": 8}, priority=1, est_tokens=10)
        assert first.wait(1.0).allowed is True

        second = service.submit({"max_tokens": 8}, priority=1, est_tokens=10)
        third = service.submit({"max_tokens": 8}, priority=1, est_tokens=10)
        # 等调度线程取到批并因 max_inflight=1 把两条重排回队列
        deadline = time.monotonic() + 1.0
        while service.batcher.pending_count() < 2 and time.monotonic() < deadline:
            time.sleep(0.002)
        assert service.batcher.pending_count() == 2

        admission.release(priority=1)
        assert second.wait(1.0).allowed is True
        # 若重排时顺序被反转，third 会先于 second 被放行
        assert third.wait(0.05).reason == "timeout"
        admission.release(priority=1)
        assert third.wait(1.0).allowed is True
    finally:
        service.stop()
