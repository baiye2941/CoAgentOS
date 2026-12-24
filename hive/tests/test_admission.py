"""准入控制的边界测试。

重点验证三件事：
    1. 拒绝时不能改变任何状态（否则会漏名额）；
    2. 放行后必须能配对 release；
    3. 令牌桶按时间补充，而不是永远冻结在初始值。
"""

import threading

import pytest
from hive.kernel.admission import (
    AdmissionConfig,
    AdmissionController,
    TokenBucket,
)


def test_token_bucket_allows_burst_then_blocks():
    """初始装满：第一次能过，紧接着第二次被限流。"""
    bucket = TokenBucket(rate_per_s=1.0, burst=1.0)

    assert bucket.try_acquire(now=0.0) is True
    assert bucket.try_acquire(now=0.0) is False


def test_token_bucket_refills_over_time():
    """时间推进 1 秒后，补充 1 个令牌。"""
    bucket = TokenBucket(rate_per_s=1.0, burst=2.0)
    assert bucket.try_acquire(now=0.0) is True
    assert bucket.try_acquire(now=0.0) is True
    assert bucket.try_acquire(now=0.0) is False

    assert bucket.try_acquire(now=1.0) is True


def test_admission_allows_and_release():
    """正常放行后 inflight 加一，release 后减一。"""
    ctl = AdmissionController(
        AdmissionConfig(max_inflight=2, min_free_kv_blocks=10, rate_per_s=100)
    )

    decision = ctl.try_admit(est_tokens=100, free_kv_blocks=1000)
    assert decision.allowed is True
    assert ctl.inflight == 1

    ctl.release()
    assert ctl.inflight == 0


def test_admission_rejects_when_inflight_full():
    """在途数达到上限时拒绝，且不消耗令牌。"""
    ctl = AdmissionController(
        AdmissionConfig(max_inflight=1, min_free_kv_blocks=10, rate_per_s=100)
    )

    assert ctl.try_admit(100, 1000).allowed is True
    decision = ctl.try_admit(100, 1000)

    assert decision.allowed is False
    assert decision.reason == "inflight_limit"
    assert ctl.inflight == 1


def test_admission_rejects_when_kv_low():
    """KV 空闲块低于阈值时拒绝。"""
    ctl = AdmissionController(
        AdmissionConfig(max_inflight=4, min_free_kv_blocks=100, rate_per_s=100)
    )

    decision = ctl.try_admit(100, free_kv_blocks=99)

    assert decision.allowed is False
    assert decision.reason == "kv_low"
    assert ctl.inflight == 0


def test_admission_rejects_when_rate_limited():
    """令牌桶空时拒绝，且不增加 inflight。"""
    ctl = AdmissionController(
        AdmissionConfig(max_inflight=10, min_free_kv_blocks=0, rate_per_s=1, burst=1)
    )

    first = ctl.try_admit(100, 1000, now=0.0)
    second = ctl.try_admit(100, 1000, now=0.0)

    assert first.allowed is True
    assert second.allowed is False
    assert second.reason == "rate_limited"
    assert ctl.inflight == 1


def test_release_twice_raises():
    """重复释放是编程错误，必须报错而不是把计数减成负数。"""
    ctl = AdmissionController(
        AdmissionConfig(max_inflight=1, min_free_kv_blocks=0, rate_per_s=100)
    )
    assert ctl.try_admit(100, 1000).allowed is True
    ctl.release()

    with pytest.raises(RuntimeError):
        ctl.release()


def test_invalid_config_rejected():
    """明显不合理的配置在构造时就要暴露。"""
    with pytest.raises(ValueError):
        AdmissionConfig(max_inflight=0).validate()
    with pytest.raises(ValueError):
        AdmissionConfig(min_free_kv_blocks=-1).validate()


# ── KV / 优先级 / token 桶语义 ──────────────


def _config(**overrides) -> AdmissionConfig:
    """生成一份默认可放行的配置，再按用例覆盖个别字段。
    用关键字参数 + 字典解包：每个用例只关心一两个阈值，避免重复写全量字段。
    """
    base = dict(
        max_inflight=10,
        min_free_kv_blocks=0,
        rate_per_s=100,
        burst=100,
    )
    base.update(overrides)
    return AdmissionConfig(**base)


def test_kv_gate_subtracts_request_size_before_reserve():
    """KV 闸门要先扣掉本请求需要的块，再和保留量比较。

    est_tokens=160、block_size=16 → need=10 块；
    total=1000、ratio=0.1 → reserve=100 块。
    free=110 时 110-10=100 刚好够；free=109 时只剩 99，必须拒绝。
    """
    ctl = AdmissionController(
        _config(total_kv_blocks=1000, kv_reserve_ratio=0.1, block_size=16)
    )

    assert ctl.try_admit(est_tokens=160, free_kv_blocks=110).allowed is True
    ctl.release()

    decision = ctl.try_admit(est_tokens=160, free_kv_blocks=109)
    assert decision.allowed is False
    assert decision.reason == "kv_low"


def test_kv_reserve_uses_larger_of_ratio_and_floor():
    """reserve = max(min_free_kv_blocks, ceil(total × ratio))，不是二选一。"""
    ctl = AdmissionController(
        _config(
            min_free_kv_blocks=50,
            total_kv_blocks=1000,
            kv_reserve_ratio=0.1,
            block_size=16,
        )
    )

    # reserve = max(50, 100) = 100；est=16 → need=1。
    assert ctl.try_admit(est_tokens=16, free_kv_blocks=100).allowed is False
    assert ctl.try_admit(est_tokens=16, free_kv_blocks=101).allowed is True
    ctl.release()


def test_priority_caps_are_independent():
    """交互/后台各有独立配额，但总闸门仍然生效。

    total 故意设成 6 > 2+2，先让分类配额触发；
    再用普通请求把总数填满，验证总闸门最后兜底。
    """
    ctl = AdmissionController(
        _config(max_inflight=6, max_inflight_interactive=2, max_inflight_batch=2)
    )

    assert ctl.try_admit(100, 1000, priority=0).allowed is True
    assert ctl.try_admit(100, 1000, priority=0).allowed is True
    third_interactive = ctl.try_admit(100, 1000, priority=0)
    assert third_interactive.allowed is False
    assert third_interactive.reason == "inflight_interactive"

    assert ctl.try_admit(100, 1000, priority=2).allowed is True
    assert ctl.try_admit(100, 1000, priority=2).allowed is True
    third_batch = ctl.try_admit(100, 1000, priority=2)
    assert third_batch.allowed is False
    assert third_batch.reason == "inflight_batch"

    # 总数 4，普通请求还能进来 2 个；第 3 个被总闸门拒绝。
    assert ctl.try_admit(100, 1000, priority=1).allowed is True
    assert ctl.try_admit(100, 1000, priority=1).allowed is True
    assert ctl.try_admit(100, 1000, priority=1).reason == "inflight_limit"

    for priority in (0, 0, 2, 2, 1, 1):
        ctl.release(priority)
    assert ctl.inflight == 0


def test_release_with_mixed_priorities_requires_explicit_priority():
    """多类同时在途时，release() 不能猜该还哪一类。"""
    ctl = AdmissionController(_config(max_inflight=4))

    ctl.try_admit(100, 1000, priority=0)
    ctl.try_admit(100, 1000, priority=1)

    with pytest.raises(ValueError):
        ctl.release()

    ctl.release(0)
    ctl.release(1)
    assert ctl.inflight == 0


def test_token_bucket_charges_est_tokens():
    """token 桶按 est_tokens 扣费，长请求比短请求更快触发限流。"""
    ctl = AdmissionController(
        _config(
            max_inflight=10,
            rate_per_s=100,
            burst=100,
            token_rate_per_s=10,
            token_burst=20,
        )
    )

    assert ctl.try_admit(15, 1000, now=0.0).allowed is True

    decision = ctl.try_admit(10, 1000, now=0.0)
    assert decision.allowed is False
    assert decision.reason == "token_rate_limited"
    assert decision.retry_after_ms > 0

    assert ctl.try_admit(10, 1000, now=1.0).allowed is True


def test_rejections_carry_retry_after():
    """在途满时也要给 Retry-After，不能让客户端空转。"""
    ctl = AdmissionController(_config(max_inflight=1, default_retry_after_ms=250))

    assert ctl.try_admit(100, 1000).allowed is True
    decision = ctl.try_admit(100, 1000)

    assert decision.reason == "inflight_limit"
    assert decision.retry_after_ms == 250


def test_invalid_priority_and_est_tokens():
    """非法输入是编程错误，必须抛异常而不是静默放行。"""
    ctl = AdmissionController(_config(max_inflight=2))

    with pytest.raises(ValueError):
        ctl.try_admit(est_tokens=0, free_kv_blocks=1000)
    with pytest.raises(ValueError):
        ctl.try_admit(est_tokens=100, free_kv_blocks=1000, priority=3)
    # 1.9 会被 int() 截断成 1，必须在入口拦住。
    with pytest.raises(ValueError):
        ctl.try_admit(est_tokens=100, free_kv_blocks=1000, priority=1.9)


def test_snapshot_counts_by_class():
    """快照要同时给出三类在途数和总数，供网关 metrics 使用。"""
    ctl = AdmissionController(_config(max_inflight=4))

    ctl.try_admit(100, 1000, priority=0)
    ctl.try_admit(100, 1000, priority=2)

    assert ctl.snapshot() == {
        "interactive": 1,
        "normal": 0,
        "batch": 1,
        "total": 2,
    }
    # 每次访问返回新 dict，外部改它不能污染内部计数。
    snapshot = ctl.inflight_by_class
    snapshot["total"] = 999
    assert ctl.inflight == 2


def test_token_bucket_time_until_is_read_only():
    """time_until 只查询，不推进桶的时间基准。"""
    bucket = TokenBucket(rate_per_s=2.0, burst=2.0)

    assert bucket.try_acquire(now=0.0) is True
    assert bucket.try_acquire(now=0.0) is True

    assert bucket.time_until(1.0, now=0.0) == pytest.approx(0.5)
    # 再查一次结果不变：如果 time_until 顺手改了 _last，这里会变短。
    assert bucket.time_until(1.0, now=0.0) == pytest.approx(0.5)
    assert bucket.try_acquire(now=0.5) is True


def test_config_rejects_half_configured_token_bucket():
    """只填 token_rate 不填 token_burst 是手误，启动时就该失败。"""
    with pytest.raises(ValueError):
        AdmissionConfig(token_rate_per_s=10.0, token_burst=0.0).validate()
    with pytest.raises(ValueError):
        AdmissionConfig(kv_reserve_ratio=1.0).validate()
    with pytest.raises(ValueError):
        AdmissionConfig(block_size=0).validate()


def test_admission_is_thread_safe():
    """20 个线程同时抢 5 个名额：只能放 5 个，且最终能全部归还。"""
    ctl = AdmissionController(_config(max_inflight=5))
    barrier = threading.Barrier(20)
    admitted = []
    admitted_lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        decision = ctl.try_admit(100, 1000)
        if decision.allowed:
            with admitted_lock:
                admitted.append(decision)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(admitted) == 5
    assert ctl.inflight == 5

    for _ in admitted:
        ctl.release(1)
    assert ctl.inflight == 0
