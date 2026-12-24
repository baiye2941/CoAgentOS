"""副本指标采集器的离线测试。

用注入的 fetch_factory 模拟 `/metrics`，不联网；
重点验证“成功更新、连续失败降级、恢复后重新健康”。
"""

import time

import pytest
from hive.kernel.collector import (
    CollectorConfig,
    ReplicaCollector,
    metrics_url_for,
)
from hive.kernel.registry import ReplicaRegistry, ReplicaSpec


def _spec(
    name: str, base_url: str = "http://h:8000/v1", metrics_url: str = ""
) -> ReplicaSpec:
    return ReplicaSpec(
        name=name,
        base_url=base_url,
        metrics_url=metrics_url,
        capabilities=frozenset({"chat"}),
        total_kv_blocks=1000,
    )


def test_metrics_url_derivation():
    """显式 metrics_url 优先；否则去掉 /v1 拼 /metrics。"""
    assert metrics_url_for(_spec("a")) == "http://h:8000/metrics"
    assert (
        metrics_url_for(_spec("a", base_url="http://h:8000")) == "http://h:8000/metrics"
    )
    assert (
        metrics_url_for(_spec("a", metrics_url="http://m:9000/metrics"))
        == "http://m:9000/metrics"
    )


def test_collect_once_updates_registry():
    registry = ReplicaRegistry([_spec("a"), _spec("b")])

    def factory(spec: ReplicaSpec):
        def fetch() -> dict[str, float]:
            if spec.name == "a":
                return {
                    "vllm:gpu_cache_usage_perc": 0.25,
                    "vllm:num_requests_running": 3.0,
                }
            return {
                "vllm:gpu_cache_usage_perc": 0.5,
                "vllm:num_requests_waiting": 2.0,
            }

        return fetch

    collector = ReplicaCollector(
        registry,
        CollectorConfig(interval_s=0.01, failure_threshold=2),
        factory,
    )

    assert collector.collect_once() == {"ok": 2, "failed": 0}

    replicas = {replica.name: replica for replica in registry.snapshot()}
    assert replicas["a"].free_kv_blocks == 750
    assert replicas["a"].inflight == 3
    assert replicas["b"].free_kv_blocks == 500
    assert replicas["b"].queue_depth == 2
    assert all(replica.healthy for replica in replicas.values())


def test_failure_threshold_and_recovery():
    """连续失败达到阈值才降级；成功一次就恢复。"""
    registry = ReplicaRegistry([_spec("a")])
    state = {"fail": False}

    def factory(spec: ReplicaSpec):
        def fetch() -> dict[str, float]:
            if state["fail"]:
                raise RuntimeError("metrics down")
            return {"vllm:gpu_cache_usage_perc": 0.0}

        return fetch

    collector = ReplicaCollector(
        registry,
        CollectorConfig(interval_s=0.01, failure_threshold=2),
        factory,
    )

    collector.collect_once()
    assert registry.snapshot()[0].healthy is True

    state["fail"] = True
    collector.collect_once()
    assert registry.snapshot()[0].healthy is True  # 第一次失败，还没到阈值

    collector.collect_once()
    assert registry.snapshot()[0].healthy is False  # 第二次失败，降级

    state["fail"] = False
    collector.collect_once()
    assert registry.snapshot()[0].healthy is True  # 恢复

    assert collector.errors()


def test_start_stop_collects_in_background():
    registry = ReplicaRegistry([_spec("a")])

    def factory(spec: ReplicaSpec):
        return lambda: {"vllm:gpu_cache_usage_perc": 0.0}

    collector = ReplicaCollector(
        registry,
        CollectorConfig(interval_s=0.01, failure_threshold=2),
        factory,
    )
    collector.start()
    time.sleep(0.05)
    collector.stop()

    assert registry.snapshot()[0].healthy is True


def test_fetch_factory_receives_each_spec():
    registry = ReplicaRegistry([_spec("a"), _spec("b")])
    seen = []

    def factory(spec: ReplicaSpec):
        seen.append(spec.name)
        return lambda: {"vllm:gpu_cache_usage_perc": 0.0}

    collector = ReplicaCollector(
        registry,
        CollectorConfig(interval_s=0.01, failure_threshold=2),
        factory,
    )
    collector.collect_once()

    assert seen == ["a", "b"]


@pytest.mark.parametrize(
    "config",
    [
        CollectorConfig(interval_s=0),
        CollectorConfig(timeout_s=0),
        CollectorConfig(failure_threshold=0),
    ],
)
def test_invalid_config_rejected(config):
    with pytest.raises(ValueError):
        config.validate()
