"""统计函数的单元测试。

这些用例不依赖网络、不依赖时间，跑得再快也不会 flaky，
所以可以放心把它们当作"分位数口径"的合同。
"""

import pytest
from hive.bench.stats import percentile, summarize


def test_percentile_nearest_rank_on_1_to_100():
    """1..100 的序列上，P50/P95/P99 必须正好落在第 50/95/99 个。"""
    data = list(range(1, 101))

    assert percentile(data, 50) == 50.0
    assert percentile(data, 95) == 95.0
    assert percentile(data, 99) == 99.0
    assert percentile(data, 0) == 1.0
    assert percentile(data, 100) == 100.0


def test_percentile_does_not_mutate_input():
    """函数内部会排序，但不能改动调用方传进来的列表。"""
    data = [3, 1, 2]
    percentile(data, 50)
    assert data == [3, 1, 2]


def test_percentile_empty_returns_zero():
    """空样本返回 0，让报告仍能生成。"""
    assert percentile([], 95) == 0.0


def test_percentile_rejects_out_of_range():
    """越界百分位必须报错，不能静默截断。"""
    with pytest.raises(ValueError):
        percentile([1, 2, 3], -1)
    with pytest.raises(ValueError):
        percentile([1, 2, 3], 101)


def test_summarize_keys_and_values():
    """汇总结果的键固定，数值符合手算结果。"""
    result = summarize([10.0, 20.0, 30.0])

    assert set(result) == {"count", "mean", "p50", "p95", "p99", "max"}
    assert result["count"] == 3.0
    assert result["mean"] == 20.0
    assert result["max"] == 30.0
    # P95 在 3 个样本上按 nearest-rank 取第 3 个（30）。
    assert result["p95"] == 30.0


def test_summarize_empty():
    """空样本时所有值归零，调用方用 count 判断有效性。"""
    result = summarize([])
    assert result["count"] == 0.0
    assert result["p95"] == 0.0
