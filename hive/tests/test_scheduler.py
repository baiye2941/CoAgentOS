"""批处理调度器的规则测试。

所有用例都传入固定的 now，不 sleep：
这样"等了 3 毫秒"和"等了 60 毫秒"是构造出来的，不是跑出来的。
"""

import pytest
from hive.kernel.scheduler import AdaptiveBatcher, BatchConfig, ModelRequest, Priority


def make_request(
    rid: str, priority: Priority, enqueue_at: float, est_tokens: int = 100
):
    """造一个请求，enqueue_at 显式传入，方便控制等待时间。"""
    return ModelRequest(
        request_id=rid,
        priority=priority,
        est_tokens=est_tokens,
        enqueue_at=enqueue_at,
    )


def test_interactive_request_dispatches_immediately():
    """交互请求不受 min_wait 限制：到了就发。"""
    batcher = AdaptiveBatcher(BatchConfig(min_wait_ms=5, max_wait_ms=50))
    batcher.submit(make_request("a", Priority.INTERACTIVE, enqueue_at=1.000))

    batch = batcher.next_batch(now=1.001)  # 只等了 1ms

    assert [r.request_id for r in batch] == ["a"]


def test_normal_request_waits_for_aggregation_window():
    """普通请求没等够 min_wait 时，批次为空，外层下次再来。"""
    batcher = AdaptiveBatcher(BatchConfig(min_wait_ms=5, max_wait_ms=50))
    batcher.submit(make_request("n1", Priority.NORMAL, enqueue_at=1.000))

    assert batcher.next_batch(now=1.002) == []

    batch = batcher.next_batch(now=1.006)  # 等了 6ms，超过 5ms
    assert [r.request_id for r in batch] == ["n1"]


def test_max_wait_forces_dispatch_even_if_batch_not_full():
    """等到 max_wait 就必须发车，不能继续攒。"""
    batcher = AdaptiveBatcher(
        BatchConfig(min_wait_ms=5, max_wait_ms=50, max_batch_size=16)
    )
    batcher.submit(make_request("n1", Priority.NORMAL, enqueue_at=1.000))

    batch = batcher.next_batch(now=1.060)  # 等了 60ms
    assert [r.request_id for r in batch] == ["n1"]


def test_batch_size_limit():
    """一批最多 max_batch_size 个。"""
    batcher = AdaptiveBatcher(
        BatchConfig(min_wait_ms=0, max_batch_size=2, max_batch_tokens=10000)
    )
    for i in range(5):
        batcher.submit(make_request(f"n{i}", Priority.NORMAL, enqueue_at=1.0))

    batch = batcher.next_batch(now=1.0)
    assert len(batch) == 2
    assert batcher.pending_count() == 3


def test_batch_token_limit():
    """token 预算放不下队头时，先发已有的部分。"""
    batcher = AdaptiveBatcher(
        BatchConfig(min_wait_ms=0, max_batch_size=16, max_batch_tokens=250)
    )
    batcher.submit(make_request("n1", Priority.NORMAL, enqueue_at=1.0, est_tokens=100))
    batcher.submit(make_request("n2", Priority.NORMAL, enqueue_at=1.0, est_tokens=100))
    batcher.submit(make_request("n3", Priority.NORMAL, enqueue_at=1.0, est_tokens=100))

    batch = batcher.next_batch(now=1.0)

    # 第三个会超过 250，所以只发前两个。
    assert [r.request_id for r in batch] == ["n1", "n2"]


def test_interactive_share_leaves_room_for_normal():
    """交互请求不能占满整批，必须给普通请求留槽位。"""
    batcher = AdaptiveBatcher(
        BatchConfig(
            min_wait_ms=0,
            max_wait_ms=50,
            max_batch_size=4,
            max_batch_tokens=10000,
            interactive_share=0.5,
        )
    )
    for i in range(4):
        batcher.submit(make_request(f"i{i}", Priority.INTERACTIVE, enqueue_at=1.0))
    for i in range(2):
        batcher.submit(make_request(f"n{i}", Priority.NORMAL, enqueue_at=1.0))

    batch = batcher.next_batch(now=1.001)

    # 交互配额 = max(1, 4*0.5) = 2；剩余 2 个槽位给普通请求。
    kinds = [r.priority for r in batch]
    assert kinds.count(Priority.INTERACTIVE) == 2
    assert kinds.count(Priority.NORMAL) == 2


def test_fifo_within_same_priority():
    """同优先级必须保持先进先出。"""
    batcher = AdaptiveBatcher(BatchConfig(min_wait_ms=0, max_batch_size=8))
    for i in range(3):
        batcher.submit(make_request(f"n{i}", Priority.NORMAL, enqueue_at=1.0))

    batch = batcher.next_batch(now=1.0)
    assert [r.request_id for r in batch] == ["n0", "n1", "n2"]


def test_oversized_interactive_request_still_dispatches():
    """单个交互请求超过 token 预算时，也要让它单独发车，不能永远卡住。"""
    batcher = AdaptiveBatcher(BatchConfig(min_wait_ms=0, max_batch_tokens=100))
    batcher.submit(
        make_request("big", Priority.INTERACTIVE, enqueue_at=1.0, est_tokens=500)
    )

    batch = batcher.next_batch(now=1.0)
    assert [r.request_id for r in batch] == ["big"]


def test_invalid_priority_rejected():
    """非法优先级在入队时就报错。"""
    batcher = AdaptiveBatcher()

    class FakePriority:
        def __int__(self):
            return 99

    request = ModelRequest(request_id="x", priority=FakePriority())  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        batcher.submit(request)


def test_snapshot_counts():
    """快照里的各队列长度要准确。"""
    batcher = AdaptiveBatcher(BatchConfig(min_wait_ms=0))
    batcher.submit(make_request("i", Priority.INTERACTIVE, enqueue_at=1.0))
    batcher.submit(make_request("n", Priority.NORMAL, enqueue_at=1.0))
    batcher.submit(make_request("b", Priority.BATCH, enqueue_at=1.0))

    snap = batcher.snapshot()

    assert snap == {"interactive": 1, "normal": 1, "batch": 1, "total": 3}


# ── 以下用例覆盖 deadline 与启动一致性检查 ──────────────────────────────


def test_expired_normal_request_skips_min_wait():
    """deadline 已过的普通请求不再等聚合窗口。

    它已经违约了，再攒 50ms 只会让违约变成超时；
    但优先级顺序不变，它仍排在交互请求后面。
    """
    batcher = AdaptiveBatcher(
        BatchConfig(min_wait_ms=50, max_wait_ms=100, max_batch_size=8)
    )
    batcher.submit(
        ModelRequest(
            request_id="n1",
            priority=Priority.NORMAL,
            enqueue_at=1.0,
            deadline_at=1.0,  # 入队即到期
        )
    )

    # 只等了 1ms，远小于 min_wait=50，但已过期，应立即发车。
    batch = batcher.next_batch(now=1.001)

    assert [r.request_id for r in batch] == ["n1"]


def test_expired_oversized_normal_request_dispatches_alone():
    """过期请求自己就超过 token 预算时，允许单独发车，避免永久卡住。"""
    batcher = AdaptiveBatcher(
        BatchConfig(min_wait_ms=50, max_wait_ms=100, max_batch_tokens=100)
    )
    batcher.submit(
        ModelRequest(
            request_id="big",
            priority=Priority.NORMAL,
            est_tokens=500,
            enqueue_at=1.0,
            deadline_at=1.0,
        )
    )

    batch = batcher.next_batch(now=1.001)

    assert [r.request_id for r in batch] == ["big"]
    assert batcher.pending_count() == 0


def test_expired_batch_does_not_jump_ahead_of_interactive():
    """deadline 只是止损，不是重新定优先级：过期后台请求不能插到交互前面。"""
    batcher = AdaptiveBatcher(
        BatchConfig(min_wait_ms=0, max_wait_ms=100, max_batch_size=8)
    )
    batcher.submit(
        ModelRequest(
            request_id="b1",
            priority=Priority.BATCH,
            enqueue_at=1.0,
            deadline_at=1.0,
        )
    )
    batcher.submit(
        ModelRequest(
            request_id="i1",
            priority=Priority.INTERACTIVE,
            enqueue_at=1.0,
        )
    )

    batch = batcher.next_batch(now=1.001)

    assert [r.request_id for r in batch] == ["i1", "b1"]


def test_validate_against_inflight():
    """批大小超过准在飞上限时，启动阶段就要报错。"""
    cfg = BatchConfig(max_batch_size=12)

    cfg.validate_against_inflight(12)  # 刚好相等，允许

    with pytest.raises(ValueError):
        cfg.validate_against_inflight(8)
    with pytest.raises(ValueError):
        cfg.validate_against_inflight(0)


def test_requeue_puts_request_back_at_head():
    """准入失败重排时必须回到队首，不能排到新请求后面。"""
    batcher = AdaptiveBatcher(BatchConfig(min_wait_ms=0, max_batch_size=1))
    batcher.submit(make_request("n1", Priority.NORMAL, enqueue_at=1.0))
    batcher.submit(make_request("n2", Priority.NORMAL, enqueue_at=1.0))

    first = batcher.next_batch(now=1.0)
    assert [r.request_id for r in first] == ["n1"]

    batcher.requeue(first[0])

    # n1 回到队首，仍然先于 n2 出队。
    again = batcher.next_batch(now=1.0)
    assert [r.request_id for r in again] == ["n1"]
    assert batcher.pending_count() == 1


def test_young_normal_request_does_not_starve_batch():
    """刚到的高优先级请求不能把已等待的低优先级请求永久挡住。"""
    batcher = AdaptiveBatcher(
        BatchConfig(min_wait_ms=50, max_wait_ms=100, max_batch_size=8)
    )
    batcher.submit(make_request("n1", Priority.NORMAL, enqueue_at=1.0))  # 只等了 1ms
    batcher.submit(make_request("b1", Priority.BATCH, enqueue_at=0.0))  # 已经等了 1s

    batch = batcher.next_batch(now=1.001)

    # 普通请求未就绪，不应阻塞已过 max_wait 的后台请求。
    assert [r.request_id for r in batch] == ["b1"]
