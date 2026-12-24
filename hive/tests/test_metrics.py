"""vLLM `/metrics` 解析与采样器的离线测试。

这些用例不联网：HTTP 那一层用假 fetch 注入，
只验证"文本怎么解析、样本怎么折、线程怎么收尾"。
"""

import time

import pytest
from hive.bench.metrics import (
    MetricsSampler,
    parse_prometheus,
    summarize_samples,
)


def test_parse_prometheus_skips_comments_and_merges_labels():
    """注释/空行/坏行跳过；同名不同 label 的样本相加。"""
    text = """
# HELP vllm:num_requests_running 当前在飞请求数
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="qwen"} 3.0
vllm:num_requests_running{model_name="other"} 2.0
vllm:gpu_cache_usage_perc 0.25
this line is broken
"""
    metrics = parse_prometheus(text)

    assert metrics["vllm:num_requests_running"] == pytest.approx(5.0)
    assert metrics["vllm:gpu_cache_usage_perc"] == pytest.approx(0.25)
    assert "this" not in metrics


def test_parse_prometheus_ignores_bad_values():
    """值不是数字时只跳过这一行，不影响其他指标。"""
    metrics = parse_prometheus("vllm:bad not-a-number\nvllm:good 1.0\n")

    assert metrics == {"vllm:good": 1.0}


def test_summarize_samples_gauges_and_counters():
    """gauge 取窗口峰值，counter 取末值减首值，命中率由此算出。"""
    samples = [
        {
            "vllm:num_requests_waiting": 2.0,
            "vllm:num_requests_running": 4.0,
            "vllm:prefix_cache_hits_total": 10.0,
            "vllm:prefix_cache_queries_total": 20.0,
        },
        {
            "vllm:num_requests_waiting": 5.0,
            "vllm:num_requests_running": 3.0,
            "vllm:prefix_cache_hits_total": 18.0,
            "vllm:prefix_cache_queries_total": 40.0,
        },
    ]

    summary = summarize_samples(samples)

    assert summary["samples"] == 2
    assert summary["gauges_max"]["vllm:num_requests_waiting"] == 5.0
    assert summary["gauges_max"]["vllm:num_requests_running"] == 4.0
    assert summary["counters_delta"]["vllm:prefix_cache_hits_total"] == 8.0
    assert summary["counters_delta"]["vllm:prefix_cache_queries_total"] == 20.0
    assert summary["prefix_cache_hit_rate"] == pytest.approx(0.4)


def test_summarize_samples_empty():
    """没有样本时给空结构，而不是抛异常或伪装成 0% 命中。"""
    summary = summarize_samples([])

    assert summary["samples"] == 0
    assert summary["gauges_max"] == {}
    assert summary["counters_delta"] == {}
    assert summary["prefix_cache_hit_rate"] is None


def test_metrics_sampler_collects_with_fake_fetch():
    """采样器只依赖注入的 fetch，不需要真实 HTTP。"""
    frames = [
        {"vllm:num_requests_waiting": 1.0},
        {"vllm:num_requests_waiting": 3.0},
    ]
    calls = {"count": 0}

    def fetch() -> dict[str, float]:
        index = min(calls["count"], len(frames) - 1)
        calls["count"] += 1
        return frames[index]

    sampler = MetricsSampler(fetch, interval_s=0.01)
    sampler.start()
    time.sleep(0.05)
    sampler.stop()

    summary = sampler.summary()

    assert summary["samples"] >= 1
    assert summary["gauges_max"]["vllm:num_requests_waiting"] >= 1.0
    assert summary["errors"] == []


def test_metrics_sampler_records_fetch_errors():
    """单次抓取失败写进 errors，线程继续跑。"""
    calls = {"count": 0}

    def fetch() -> dict[str, float]:
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("fake metrics down")
        return {"vllm:num_requests_waiting": 1.0}

    sampler = MetricsSampler(fetch, interval_s=0.01)
    sampler.start()
    time.sleep(0.05)
    sampler.stop()

    summary = sampler.summary()

    assert summary["errors"]
    assert "fake metrics down" in summary["errors"][0]
