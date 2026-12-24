"""压测器与 mock 服务的端到端测试。

这些测试会真的起一个本地 HTTP 服务、真的发请求，
但服务是 mock，不依赖 GPU、不依赖外网，通常几百毫秒内跑完。

覆盖的三条主路径：
    1. 流式成功：TTFT 可测、usage 可读、Goodput 正确；
    2. 全部失败：成功率 0、错误样例非空；
    3. 非流式：TTFT 退化为总耗时。
"""

import random

import pytest
from hive.bench.loadgen import (
    LoadConfig,
    build_prompt_for_request,
    report_to_markdown,
    run_load,
    sample_max_tokens,
)
from hive.bench.mock_server import MockConfig, create_server


def _base_url(server) -> str:
    """从 server 取出实际监听地址，拼成 OpenAI 兼容根路径。"""
    host, port = server.server_address[:2]
    return f"http://{host}:{port}/v1"


@pytest.fixture()
def mock_server():
    """起一个 8 token、1ms 间隔的 mock 服务，测试结束自动关闭。

    yield 之前是 setup，yield 之后是 teardown；即使测试失败也会执行。
    """
    server, _ = create_server(port=0, config=MockConfig(tokens=8, delay_ms=1.0))
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def test_streaming_load_reports_metrics(mock_server):
    """流式压测：成功、TTFT/TPOT 有值、Goodput 按 SLO 计算。"""
    cfg = LoadConfig(
        base_url=_base_url(mock_server),
        model="mock-model",
        concurrency=2,
        requests=6,
        max_tokens=8,
        prompt_chars=40,
        slo_ttft_ms=2000,
    )

    report = run_load(cfg)
    summary = report.summary

    assert summary["ok"] == 6
    assert summary["failed"] == 0
    assert summary["success_rate"] == 1.0
    assert summary["goodput"] == 6
    assert summary["ttft_ms"]["p95"] > 0
    assert summary["tpot_ms"]["mean"] > 0
    assert summary["token_source"] == "usage"
    assert summary["completion_tokens"] == 48  # 6 × 8
    assert report.wall_s > 0


def test_all_failures_are_counted(mock_server):
    """服务端全 500 时：成功率 0，错误样例能定位问题。"""
    server, _ = create_server(
        port=0, config=MockConfig(tokens=4, delay_ms=0.0, fail_rate=1.0)
    )
    try:
        cfg = LoadConfig(
            base_url=_base_url(server),
            model="mock-model",
            concurrency=2,
            requests=4,
            max_tokens=4,
            prompt_chars=20,
        )

        report = run_load(cfg)

        assert report.summary["ok"] == 0
        assert report.summary["failed"] == 4
        assert report.summary["success_rate"] == 0.0
        assert report.summary["goodput"] == 0
        assert report.errors
        assert "HTTP 500" in report.errors[0]
    finally:
        server.shutdown()
        server.server_close()


def test_non_streaming_ttft_equals_total(mock_server):
    """非流式下无法拆分首 token，TTFT 应等于总耗时（报告里会标注口径）。"""
    cfg = LoadConfig(
        base_url=_base_url(mock_server),
        model="mock-model",
        concurrency=1,
        requests=2,
        max_tokens=8,
        prompt_chars=20,
        stream=False,
    )

    report = run_load(cfg)

    assert report.summary["ok"] == 2
    # 单个请求的 TTFT 和 total 相等；P95 也应当一致（只有两个样本）。
    assert report.summary["ttft_ms"]["p95"] == report.summary["total_ms"]["p95"]


def test_markdown_contains_key_sections(mock_server):
    """Markdown 报告必须包含配置表和口径说明，方便直接贴进交接文档。"""
    cfg = LoadConfig(
        base_url=_base_url(mock_server),
        model="mock-model",
        concurrency=1,
        requests=1,
        max_tokens=4,
        prompt_chars=20,
    )
    report = run_load(cfg)
    text = report_to_markdown(report)

    assert "# M0 压测报告" in text
    assert "Goodput" in text
    assert "token_source" in text


def test_invalid_config_rejected_before_network():
    """参数不合法时在发请求前就报错，不能白白打一轮网络。"""
    cfg = LoadConfig(model="", requests=0)

    with pytest.raises(ValueError):
        run_load(cfg)


# ── 以下用例覆盖 warmup / 多 SLO / 随机输出 / prefix 尾部 / poisson ──────


def test_build_prompt_shares_prefix_and_appends_unique_tail():
    """不同 index 共享同一前缀，但尾部唯一。"""
    cfg = LoadConfig(
        model="mock-model",
        prefix_chars=40,
        unique_tail_chars=12,
    )

    p0 = build_prompt_for_request(cfg, 0)
    p1 = build_prompt_for_request(cfg, 1)

    assert len(p0) == len(p1) == 52  # 40 前缀 + 12 尾部
    assert p0[:40] == p1[:40]
    assert p0[40:] != p1[40:]


def test_sample_max_tokens_is_bounded_and_reproducible():
    """输出长度在范围内，同一个 seed 得到同一串长度。"""
    cfg = LoadConfig(model="mock-model", output_len_min=8, output_len_max=16)

    rng_a = random.Random(42)
    rng_b = random.Random(42)
    values_a = [sample_max_tokens(cfg, rng_a) for _ in range(20)]
    values_b = [sample_max_tokens(cfg, rng_b) for _ in range(20)]

    assert values_a == values_b
    assert all(8 <= value <= 16 for value in values_a)


def test_fixed_max_tokens_when_range_disabled():
    """不配范围时退回 max_tokens，保持旧行为。"""
    cfg = LoadConfig(model="mock-model", max_tokens=64)
    assert sample_max_tokens(cfg, random.Random(0)) == 64


def test_warmup_is_not_counted_in_summary(mock_server):
    """预热请求只用于暖机，不进入成功率和吞吐。"""
    cfg = LoadConfig(
        base_url=_base_url(mock_server),
        model="mock-model",
        concurrency=2,
        requests=4,
        warmup=3,
        max_tokens=8,
        prompt_chars=20,
    )

    report = run_load(cfg)
    summary = report.summary

    assert summary["requests"] == 4
    assert summary["warmup_requests"] == 3
    assert summary["ok"] == 4
    assert summary["completion_tokens"] == 32  # 只算 4 个测量请求


def test_multi_slo_goodput_drops_when_e2e_is_tight(mock_server):
    """E2E SLO 收紧后，TTFT 仍然达标，但 goodput_all / dead-work 会暴露问题。"""
    cfg = LoadConfig(
        base_url=_base_url(mock_server),
        model="mock-model",
        concurrency=2,
        requests=4,
        warmup=0,
        max_tokens=8,
        prompt_chars=20,
        slo_ttft_ms=2000,
        slo_e2e_ms=1.0,  # 1ms：mock 生成 8 个 token 必然超过
    )

    summary = run_load(cfg).summary

    assert summary["goodput"] == 4  # TTFT 口径仍然全过
    assert summary["goodput_e2e"] == 0  # E2E 口径全挂
    assert summary["goodput_all"] == 0
    assert summary["goodput_tokens"] == 0
    assert summary["dead_work_tokens"] == 32  # 4 × 8 个白做的 token


def test_on_result_sees_warmup_and_measured(mock_server):
    """回调拿到全部样本，phase 能区分预热和测量。"""
    cfg = LoadConfig(
        base_url=_base_url(mock_server),
        model="mock-model",
        concurrency=2,
        requests=3,
        warmup=2,
        max_tokens=4,
        prompt_chars=20,
    )
    collected = []

    run_load(cfg, on_result=collected.append)

    assert len(collected) == 5
    assert sum(1 for r in collected if r.phase == "warmup") == 2
    assert sum(1 for r in collected if r.phase == "measured") == 3
    # raw 样本里必须带 index / max_tokens，否则离线分析无法定位。
    assert all(r.index >= 0 for r in collected)
    assert all(r.max_tokens == 4 for r in collected)


def test_poisson_arrival_runs_and_reports_client_wait(mock_server):
    """泊松模式能跑完；客户端排队字段有样本。"""
    cfg = LoadConfig(
        base_url=_base_url(mock_server),
        model="mock-model",
        concurrency=2,
        requests=6,
        warmup=0,
        max_tokens=4,
        prompt_chars=20,
        arrival="poisson",
        rate=20.0,
        seed=7,
    )

    summary = run_load(cfg).summary

    assert summary["ok"] == 6
    assert summary["client_wait_ms"]["count"] == 6
    assert summary["client_wait_ms"]["p95"] >= 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"output_len_min": 4, "output_len_max": 0},
        {"output_len_min": 16, "output_len_max": 8},
        {"warmup": -1},
        {"arrival": "poisson", "rate": 0.0},
        {"arrival": "unknown"},
    ],
)
def test_invalid_new_config_combinations(overrides):
    """新参数的自相矛盾组合必须在发请求前报错。"""
    cfg = LoadConfig(model="mock-model", **overrides)

    with pytest.raises(ValueError):
        cfg.validate()


def test_metrics_sampler_is_wired_into_report(monkeypatch, mock_server):
    """配置 metrics_url 时，采样器要在测量窗口 start/stop，并把结果写进报告。"""
    events = []

    class FakeSampler:
        def __init__(self, fetch, interval_s):
            events.append(("init", interval_s))

        def start(self):
            events.append(("start", None))

        def stop(self):
            events.append(("stop", None))

        def summary(self):
            events.append(("summary", None))
            return {
                "samples": 3,
                "gauges_max": {"vllm:num_requests_waiting": 2.0},
                "counters_delta": {},
                "prefix_cache_hit_rate": 0.5,
                "errors": [],
            }

    monkeypatch.setattr("hive.bench.loadgen.MetricsSampler", FakeSampler)

    cfg = LoadConfig(
        base_url=_base_url(mock_server),
        model="mock-model",
        concurrency=1,
        requests=2,
        warmup=0,
        max_tokens=4,
        prompt_chars=20,
        metrics_url="http://example.invalid/metrics",
        metrics_interval_s=0.1,
    )

    report = run_load(cfg)

    assert report.metrics["prefix_cache_hit_rate"] == 0.5
    assert [name for name, _ in events] == ["init", "start", "stop", "summary"]
    assert events[0][1] == 0.1
