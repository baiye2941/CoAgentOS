"""副本注册表的离线测试。

注册表只做“静态配置 + 指标 → Replica 快照”，不联网；
指标用 `parse_prometheus` 的结果格式手工构造。
"""

import pytest
from hive.kernel.registry import ReplicaRegistry, ReplicaSpec
from hive.kernel.router import RouteRequest, choose_replica


def _spec(
    name: str = "a",
    total_kv_blocks: int = 1000,
    models: frozenset[str] = frozenset(),
) -> ReplicaSpec:
    return ReplicaSpec(
        name=name,
        base_url=f"http://{name}:8000/v1",
        capabilities=frozenset({"chat", "json"}),
        models=models,
        total_kv_blocks=total_kv_blocks,
    )


def test_update_from_metrics_converts_usage():
    """空闲块 = 总量 × (1 - 使用率)；running/waiting 映射到负载字段。"""
    registry = ReplicaRegistry([_spec(total_kv_blocks=1000)])

    registry.update_from_metrics(
        "a",
        {
            "vllm:gpu_cache_usage_perc": 0.25,
            "vllm:num_requests_running": 3.0,
            "vllm:num_requests_waiting": 2.0,
        },
        now=1.0,
    )

    [replica] = registry.snapshot()
    assert replica.free_kv_blocks == 750
    assert replica.inflight == 3
    assert replica.queue_depth == 2
    assert replica.healthy is True
    assert registry._states["a"].last_update == 1.0


def test_total_unknown_keeps_previous_free_blocks():
    """总量未知时不能凭空换算，保留上一次观测值。"""
    registry = ReplicaRegistry([_spec(total_kv_blocks=0)])
    registry.update("a", free_kv_blocks=123)

    registry.update_from_metrics("a", {"vllm:gpu_cache_usage_perc": 0.5})

    [replica] = registry.snapshot()
    assert replica.free_kv_blocks == 123


def test_prefix_hashes_and_unhealthy():
    registry = ReplicaRegistry([_spec()])
    registry.update_from_metrics("a", {"vllm:gpu_cache_usage_perc": 0.0})
    registry.update("a", prefix_hashes=frozenset({"p1"}))
    registry.mark_unhealthy("a")

    [replica] = registry.snapshot()
    assert replica.prefix_hashes == frozenset({"p1"})
    assert replica.healthy is False


def test_record_prefix_is_bounded_and_visible():
    """成功转发后记录前缀；超过上限时淘汰最旧的条目。"""
    registry = ReplicaRegistry([_spec()])

    registry.record_prefix("a", "p1", max_entries=2)
    registry.record_prefix("a", "p2", max_entries=2)
    registry.record_prefix("a", "p3", max_entries=2)

    [replica] = registry.snapshot()
    assert replica.prefix_hashes == frozenset({"p2", "p3"})


def test_snapshot_carries_models():
    """ReplicaSpec.models 必须进入路由快照，否则 model 过滤永远看不到它。"""
    registry = ReplicaRegistry([_spec(models=frozenset({"qwen3-8b"}))])

    [replica] = registry.snapshot()
    assert replica.models == frozenset({"qwen3-8b"})


def test_unknown_name_raises():
    registry = ReplicaRegistry([_spec()])

    with pytest.raises(KeyError):
        registry.update("missing", free_kv_blocks=1)
    with pytest.raises(KeyError):
        registry.get("missing")
    with pytest.raises(KeyError):
        registry.mark_unhealthy("missing")


def test_duplicate_and_invalid_spec_rejected():
    with pytest.raises(ValueError):
        ReplicaRegistry([_spec("a"), _spec("a")])

    with pytest.raises(ValueError):
        ReplicaSpec(name="", base_url="http://x/v1").validate()
    with pytest.raises(ValueError):
        ReplicaSpec(
            name="a",
            base_url="",
        ).validate()
    with pytest.raises(ValueError):
        ReplicaSpec(name="a", base_url="http://x/v1", cost_per_token=-1).validate()
    with pytest.raises(ValueError):
        ReplicaSpec(name="a", base_url="http://x/v1", total_kv_blocks=-1).validate()


def test_negative_updates_rejected():
    registry = ReplicaRegistry([_spec()])

    with pytest.raises(ValueError):
        registry.update("a", free_kv_blocks=-1)
    with pytest.raises(ValueError):
        registry.update("a", inflight=-1)
    with pytest.raises(ValueError):
        registry.update("a", queue_depth=-1)


def test_initial_state_is_unhealthy():
    """还没采到指标前，不能把请求路由到“看起来空闲”的副本。"""
    registry = ReplicaRegistry([_spec()])

    decision = choose_replica(
        RouteRequest(capability="chat", est_tokens=160),
        registry.snapshot(),
    )

    assert decision.replica is None
    assert decision.reason == "no_capable_replica"


def test_snapshot_integrates_with_router():
    """注册表 → snapshot → router：应该选更闲的副本。"""
    registry = ReplicaRegistry(
        [
            _spec("busy", total_kv_blocks=1000),
            _spec("idle", total_kv_blocks=1000),
        ]
    )
    registry.update_from_metrics(
        "busy",
        {"vllm:gpu_cache_usage_perc": 0.1, "vllm:num_requests_running": 10.0},
    )
    registry.update_from_metrics(
        "idle",
        {"vllm:gpu_cache_usage_perc": 0.1, "vllm:num_requests_running": 0.0},
    )

    replicas = registry.snapshot()
    decision = choose_replica(
        RouteRequest(capability="chat", est_tokens=160),
        replicas,
    )

    assert [replica.name for replica in replicas] == ["busy", "idle"]
    assert decision.replica == "idle"
