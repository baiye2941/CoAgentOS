"""模型副本路由的纯逻辑测试。

所有用例都直接构造 `Replica` 的观测值，不依赖 GPU/网络；
分数是启发式，但“谁该赢”必须能用手算解释。
"""

import pytest
from hive.kernel.router import (
    Replica,
    RouterConfig,
    RouteRequest,
    choose_replica,
)


def _replica(
    name: str,
    capabilities=("chat", "json"),
    free_kv_blocks: int = 1000,
    inflight: int = 0,
    queue_depth: int = 0,
    cost_per_token: float = 0.0,
    prefix_hashes=(),
    models=(),
    healthy: bool = True,
) -> Replica:
    return Replica(
        name=name,
        capabilities=frozenset(capabilities),
        free_kv_blocks=free_kv_blocks,
        inflight=inflight,
        queue_depth=queue_depth,
        cost_per_token=cost_per_token,
        prefix_hashes=frozenset(prefix_hashes),
        models=frozenset(models),
        healthy=healthy,
    )


def test_capability_is_a_hard_filter():
    """不支持该能力的副本不参与打分。"""
    replicas = [
        _replica("chat-only", capabilities=("chat",)),
        _replica("json-only", capabilities=("json",)),
    ]

    decision = choose_replica(
        RouteRequest(capability="json", est_tokens=160),
        replicas,
    )

    assert decision.replica == "json-only"
    assert decision.reason == "ok"
    assert "chat-only" not in decision.scores


def test_model_is_a_hard_filter():
    """请求指定 model 时，只能选服务该模型的副本。"""
    replicas = [
        _replica("small", models=("qwen3-8b",)),
        _replica("big", models=("qwen3-32b",)),
    ]

    decision = choose_replica(
        RouteRequest(capability="chat", est_tokens=160, model="qwen3-32b"),
        replicas,
    )

    assert decision.replica == "big"
    assert decision.reason == "ok"


def test_no_model_replica_reason():
    """没有副本服务该模型时，reason 必须能区分于“能力不支持”。"""
    decision = choose_replica(
        RouteRequest(capability="chat", est_tokens=160, model="llama-3"),
        [_replica("small", models=("qwen3-8b",))],
    )

    assert decision.replica is None
    assert decision.reason == "no_model_replica"


def test_empty_models_is_wildcard():
    """老配置没有 models 字段时不能把所有请求都拒掉。"""
    decision = choose_replica(
        RouteRequest(capability="chat", est_tokens=160, model="any-model"),
        [_replica("legacy")],
    )

    assert decision.replica == "legacy"
    assert decision.reason == "ok"


def test_no_capable_replica():
    decision = choose_replica(
        RouteRequest(capability="tools", est_tokens=160),
        [_replica("a"), _replica("b", healthy=False)],
    )

    assert decision.replica is None
    assert decision.reason == "no_capable_replica"


def test_more_free_kv_wins():
    """KV 越宽裕，kv_score 越高；同样负载下应选它。"""
    replicas = [
        _replica("roomy", free_kv_blocks=1000),
        _replica("tight", free_kv_blocks=20),
    ]

    decision = choose_replica(
        RouteRequest(capability="chat", est_tokens=160),
        replicas,
    )

    assert decision.replica == "roomy"
    assert decision.scores["roomy"] > decision.scores["tight"]


def test_no_kv_headroom():
    """能力满足但所有副本都放不下：返回 no_kv_headroom。"""
    replicas = [
        _replica("a", free_kv_blocks=10),
        _replica("b", free_kv_blocks=10),
    ]

    decision = choose_replica(
        RouteRequest(capability="chat", est_tokens=160),
        replicas,
    )

    assert decision.replica is None
    assert decision.reason == "no_kv_headroom"


def test_less_loaded_replica_wins():
    replicas = [
        _replica("busy", inflight=10),
        _replica("idle", inflight=0),
    ]

    decision = choose_replica(
        RouteRequest(capability="chat", est_tokens=160),
        replicas,
    )

    assert decision.replica == "idle"
    assert decision.scores["idle"] > decision.scores["busy"]


def test_prefix_affinity_wins():
    """缓存了前缀的副本应优先，省一次 prefill。"""
    replicas = [
        _replica("cached", prefix_hashes={"p1"}),
        _replica("cold"),
    ]

    decision = choose_replica(
        RouteRequest(capability="chat", est_tokens=160, prefix_hash="p1"),
        replicas,
    )

    assert decision.replica == "cached"
    assert decision.scores["cached"] > decision.scores["cold"]


def test_batch_prefers_cheaper_replica():
    """后台任务把成本权重调高，应选便宜副本。"""
    replicas = [
        _replica("local", cost_per_token=1.0),
        _replica("cheap", cost_per_token=0.0),
    ]

    decision = choose_replica(
        RouteRequest(capability="chat", est_tokens=160, priority=2),
        replicas,
    )

    assert decision.replica == "cheap"


def test_priority_changes_tradeoff_between_load_and_cost():
    """交互优先选闲副本，后台优先选便宜副本。"""
    replicas = [
        _replica("idle-expensive", inflight=1, cost_per_token=1.0),
        _replica("busy-cheap", inflight=5, cost_per_token=0.0),
    ]

    interactive = choose_replica(
        RouteRequest(capability="chat", est_tokens=160, priority=0),
        replicas,
    )
    batch = choose_replica(
        RouteRequest(capability="chat", est_tokens=160, priority=2),
        replicas,
    )

    assert interactive.replica == "idle-expensive"
    assert batch.replica == "busy-cheap"


def test_tie_breaks_by_name():
    """分数完全相同时按名字升序，保证结果可复现。"""
    replicas = [_replica("b"), _replica("a")]

    decision = choose_replica(
        RouteRequest(capability="chat", est_tokens=160),
        replicas,
    )

    assert decision.replica == "a"


def test_invalid_request_rejected():
    with pytest.raises(ValueError):
        choose_replica(RouteRequest(capability="chat", est_tokens=0), [_replica("a")])
    with pytest.raises(ValueError):
        choose_replica(RouteRequest(capability="chat", priority=3), [_replica("a")])


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        RouterConfig(w_kv=-1).validate()
    with pytest.raises(ValueError):
        RouterConfig(min_free_kv_ratio=1.0).validate()
    with pytest.raises(ValueError):
        RouterConfig(block_size=0).validate()
