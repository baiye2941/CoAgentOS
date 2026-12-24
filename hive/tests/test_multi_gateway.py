"""多上游网关的离线测试。

用两个 mock vLLM（token 数不同，便于判断请求落到谁）验证：
能力路由、负载路由、前缀亲和、无健康副本、replicas JSON 解析。
"""

import json
import urllib.error
import urllib.request

import pytest
from hive.bench.mock_server import MockConfig, create_server
from hive.gateway.config import GatewayConfig, load_replicas
from hive.gateway.server import (
    capability_from_payload,
    create_gateway_server,
    prefix_hash_from_payload,
)
from hive.kernel.admission import AdmissionConfig, AdmissionController
from hive.kernel.registry import ReplicaSpec


def _base_url(server) -> str:
    host, port = server.server_address[:2]
    return f"http://{host}:{port}/v1"


def _admission() -> AdmissionController:
    return AdmissionController(
        AdmissionConfig(
            max_inflight=4, min_free_kv_blocks=0, rate_per_s=1000, burst=1000
        )
    )


def _payload(system: str | None = None, json_mode: bool = False) -> dict:
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": "hello"})
    payload = {
        "model": "mock-model",
        "messages": messages,
        "max_tokens": 8,
        "stream": True,
    }
    if json_mode:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "X", "schema": {"type": "object"}},
        }
    return payload


def _post(server, payload: dict):
    host, port = server.server_address[:2]
    request = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _get(server, path: str) -> str:
    host, port = server.server_address[:2]
    with urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=5) as response:
        return response.read().decode("utf-8")


def _config(replicas) -> GatewayConfig:
    return GatewayConfig(
        replicas=tuple(replicas),
        upstream_timeout_s=5.0,
        replica_metrics_interval_s=60.0,
        replica_failure_threshold=100,
        enable_replica_collector=False,
    )


def test_routes_by_capability():
    """只有 chat 能力的请求不能落到 json 副本。"""
    chat_server, _ = create_server(port=0, config=MockConfig(tokens=4, delay_ms=1.0))
    json_server, _ = create_server(port=0, config=MockConfig(tokens=8, delay_ms=1.0))
    specs = [
        ReplicaSpec(
            name="chat",
            base_url=_base_url(chat_server),
            capabilities=frozenset({"chat"}),
            total_kv_blocks=1000,
        ),
        ReplicaSpec(
            name="json",
            base_url=_base_url(json_server),
            capabilities=frozenset({"json"}),
            total_kv_blocks=1000,
        ),
    ]
    server, _ = create_gateway_server(
        port=0, config=_config(specs), admission=_admission()
    )
    try:
        server.replica_registry.update("chat", free_kv_blocks=1000, healthy=True)
        server.replica_registry.update("json", free_kv_blocks=1000, healthy=True)

        status, body = _post(server, _payload())
        assert status == 200
        assert b"t3" in body and b"t7" not in body  # 4-token 副本

        status, body = _post(server, _payload(json_mode=True))
        assert status == 200
        assert b"t7" in body  # 8-token 副本

        metrics = _get(server, "/metrics")
        assert 'hive_routed_total{replica="chat"} 1' in metrics
        assert 'hive_routed_total{replica="json"} 1' in metrics
    finally:
        server.shutdown()
        server.server_close()
        chat_server.shutdown()
        chat_server.server_close()
        json_server.shutdown()
        json_server.server_close()


def test_routes_by_load():
    """能力相同时，更闲的副本优先。"""
    idle_server, _ = create_server(port=0, config=MockConfig(tokens=4, delay_ms=1.0))
    busy_server, _ = create_server(port=0, config=MockConfig(tokens=8, delay_ms=1.0))
    specs = [
        ReplicaSpec(
            name="idle",
            base_url=_base_url(idle_server),
            capabilities=frozenset({"chat"}),
        ),
        ReplicaSpec(
            name="busy",
            base_url=_base_url(busy_server),
            capabilities=frozenset({"chat"}),
        ),
    ]
    server, _ = create_gateway_server(
        port=0, config=_config(specs), admission=_admission()
    )
    try:
        server.replica_registry.update(
            "idle", free_kv_blocks=1000, inflight=0, healthy=True
        )
        server.replica_registry.update(
            "busy", free_kv_blocks=1000, inflight=10, healthy=True
        )

        status, body = _post(server, _payload())

        assert status == 200
        assert b"t3" in body  # idle 是 4-token
        metrics = _get(server, "/metrics")
        assert 'hive_routed_total{replica="idle"} 1' in metrics
    finally:
        server.shutdown()
        server.server_close()
        idle_server.shutdown()
        idle_server.server_close()
        busy_server.shutdown()
        busy_server.server_close()


def test_prefix_affinity_routes_to_cached_replica():
    """system prompt 命中前缀的副本优先。"""
    cached_server, _ = create_server(port=0, config=MockConfig(tokens=4, delay_ms=1.0))
    cold_server, _ = create_server(port=0, config=MockConfig(tokens=8, delay_ms=1.0))
    payload = _payload(system="you are a sysadmin")
    prefix = prefix_hash_from_payload(payload)

    specs = [
        ReplicaSpec(
            name="cached",
            base_url=_base_url(cached_server),
            capabilities=frozenset({"chat"}),
        ),
        ReplicaSpec(
            name="cold",
            base_url=_base_url(cold_server),
            capabilities=frozenset({"chat"}),
        ),
    ]
    server, _ = create_gateway_server(
        port=0, config=_config(specs), admission=_admission()
    )
    try:
        server.replica_registry.update(
            "cached",
            free_kv_blocks=1000,
            healthy=True,
            prefix_hashes=frozenset({prefix}),
        )
        server.replica_registry.update("cold", free_kv_blocks=1000, healthy=True)

        status, body = _post(server, payload)

        assert status == 200
        assert b"t3" in body  # cached 是 4-token
    finally:
        server.shutdown()
        server.server_close()
        cached_server.shutdown()
        cached_server.server_close()
        cold_server.shutdown()
        cold_server.server_close()


def test_successful_forward_records_prefix_for_next_route():
    """成功转发后要把 prefix_hash 记到该副本，否则前缀亲和永远打 0 分。"""
    upstream, _ = create_server(port=0, config=MockConfig(tokens=4, delay_ms=1.0))
    payload = _payload(system="you are a sysadmin")
    prefix = prefix_hash_from_payload(payload)
    specs = [
        ReplicaSpec(
            name="solo",
            base_url=_base_url(upstream),
            capabilities=frozenset({"chat"}),
            total_kv_blocks=1000,
        )
    ]
    server, _ = create_gateway_server(
        port=0, config=_config(specs), admission=_admission()
    )
    try:
        server.replica_registry.update("solo", free_kv_blocks=1000, healthy=True)

        status, _ = _post(server, payload)

        assert status == 200
        [replica] = server.replica_registry.snapshot()
        assert prefix in replica.prefix_hashes
    finally:
        server.shutdown()
        server.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_routes_by_model():
    """请求指定 model 时，不能落到服务其他模型的副本。"""
    small_server, _ = create_server(port=0, config=MockConfig(tokens=4, delay_ms=1.0))
    big_server, _ = create_server(port=0, config=MockConfig(tokens=8, delay_ms=1.0))
    payload = _payload()
    payload["model"] = "big-model"

    specs = [
        ReplicaSpec(
            name="small",
            base_url=_base_url(small_server),
            capabilities=frozenset({"chat"}),
            models=frozenset({"small-model"}),
            total_kv_blocks=1000,
        ),
        ReplicaSpec(
            name="big",
            base_url=_base_url(big_server),
            capabilities=frozenset({"chat"}),
            models=frozenset({"big-model"}),
            total_kv_blocks=1000,
        ),
    ]
    server, _ = create_gateway_server(
        port=0, config=_config(specs), admission=_admission()
    )
    try:
        server.replica_registry.update("small", free_kv_blocks=1000, healthy=True)
        server.replica_registry.update("big", free_kv_blocks=1000, healthy=True)

        status, body = _post(server, payload)

        assert status == 200
        assert b"t7" in body  # 只有 8-token 的 big 副本会输出 t7
    finally:
        server.shutdown()
        server.server_close()
        small_server.shutdown()
        small_server.server_close()
        big_server.shutdown()
        big_server.server_close()


def test_no_healthy_replica_returns_503():
    """所有副本都未观测/不健康时，返回 503，不把请求发给任意上游。"""
    specs = [
        ReplicaSpec(
            name="dead",
            base_url="http://127.0.0.1:1/v1",
            capabilities=frozenset({"chat"}),
            total_kv_blocks=1000,
        )
    ]
    server, _ = create_gateway_server(
        port=0, config=_config(specs), admission=_admission()
    )
    try:
        status, body = _post(server, _payload())

        assert status == 503
        assert b"no_capable_replica" in body
        metrics = _get(server, "/metrics")
        assert 'hive_route_failed_total{reason="no_capable_replica"} 1' in metrics
    finally:
        server.shutdown()
        server.server_close()


def test_load_replicas_from_json(tmp_path):
    """--replicas-json 的解析与能力集合。"""
    path = tmp_path / "replicas.json"
    path.write_text(
        json.dumps(
            [
                {
                    "name": "a",
                    "base_url": "http://gpu-a:8000/v1",
                    "capabilities": ["chat", "json"],
                    "cost_per_token": 0.5,
                    "total_kv_blocks": 2987,
                }
            ]
        ),
        encoding="utf-8",
    )

    specs = load_replicas(str(path))

    assert len(specs) == 1
    assert specs[0].name == "a"
    assert specs[0].capabilities == frozenset({"chat", "json"})
    assert specs[0].total_kv_blocks == 2987
    assert specs[0].cost_per_token == 0.5

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_replicas(str(bad))


def _admin_post(server, spec: dict):
    host, port = server.server_address[:2]
    request = urllib.request.Request(
        f"http://{host}:{port}/admin/replicas",
        data=json.dumps(spec).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _admin_get(server):
    host, port = server.server_address[:2]
    with urllib.request.urlopen(
        f"http://{host}:{port}/admin/replicas", timeout=5
    ) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def _admin_delete(server, name: str):
    host, port = server.server_address[:2]
    request = urllib.request.Request(
        f"http://{host}:{port}/admin/replicas/{name}",
        method="DELETE",
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_admin_register_list_delete():
    """运行时注册/查看/删除副本；删除后没有能力副本就 503。"""
    chat_server, _ = create_server(port=0, config=MockConfig(tokens=4, delay_ms=1.0))
    json_server, _ = create_server(port=0, config=MockConfig(tokens=8, delay_ms=1.0))
    config = GatewayConfig(
        upstream_timeout_s=5.0,
        enable_multi_upstream=True,
        enable_replica_collector=False,
    )
    server, _ = create_gateway_server(port=0, config=config, admission=_admission())
    try:
        status, _ = _admin_post(
            server,
            {
                "name": "chat",
                "base_url": _base_url(chat_server),
                "capabilities": ["chat"],
                "total_kv_blocks": 1000,
                "healthy": True,
            },
        )
        assert status == 200
        status, _ = _admin_post(
            server,
            {
                "name": "json",
                "base_url": _base_url(json_server),
                "capabilities": ["json"],
                "total_kv_blocks": 1000,
                "healthy": True,
            },
        )
        assert status == 200

        status, body = _admin_get(server)
        assert status == 200
        assert {item["name"] for item in body["replicas"]} == {"chat", "json"}

        status, payload = _post(server, _payload())
        assert status == 200
        assert b"t3" in payload

        status, payload = _post(server, _payload(json_mode=True))
        assert status == 200
        assert b"t7" in payload

        status, _ = _admin_delete(server, "json")
        assert status == 200

        status, payload = _post(server, _payload(json_mode=True))
        assert status == 503
        assert b"no_capable_replica" in payload
    finally:
        server.shutdown()
        server.server_close()
        chat_server.shutdown()
        chat_server.server_close()
        json_server.shutdown()
        json_server.server_close()


def test_admin_register_and_delete_persist_to_json(tmp_path):
    """动态注册/删除要写回 replicas JSON，重启后才不会丢配置。"""
    path = tmp_path / "replicas.json"
    config = GatewayConfig(
        upstream_timeout_s=5.0,
        enable_multi_upstream=True,
        enable_replica_collector=False,
        replicas_file=str(path),
    )
    server, _ = create_gateway_server(port=0, config=config, admission=_admission())
    try:
        status, _ = _admin_post(
            server,
            {
                "name": "a",
                "base_url": "http://127.0.0.1:1/v1",
                "capabilities": ["chat"],
                "total_kv_blocks": 100,
                "healthy": True,
            },
        )
        assert status == 200

        saved = load_replicas(str(path))
        assert [spec.name for spec in saved] == ["a"]

        assert _admin_delete(server, "a")[0] == 200
        assert load_replicas(str(path)) == ()
    finally:
        server.shutdown()
        server.server_close()


def test_admin_duplicate_and_unknown_delete():
    config = GatewayConfig(
        upstream_timeout_s=5.0,
        enable_multi_upstream=True,
        enable_replica_collector=False,
    )
    server, _ = create_gateway_server(port=0, config=config, admission=_admission())
    try:
        spec = {
            "name": "a",
            "base_url": "http://127.0.0.1:1/v1",
            "capabilities": ["chat"],
            "total_kv_blocks": 100,
            "healthy": True,
        }
        assert _admin_post(server, spec)[0] == 200
        status, body = _admin_post(server, spec)
        assert status == 400
        assert "已存在" in body["error"]["message"]

        status, body = _admin_delete(server, "missing")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()


def test_capability_and_prefix_helpers():
    assert capability_from_payload({"tools": [{}]}) == "tools"
    assert capability_from_payload({"response_format": {}}) == "json"
    assert capability_from_payload({}) == "chat"

    payload = _payload(system="same")
    assert prefix_hash_from_payload(payload) == prefix_hash_from_payload(
        _payload(system="same")
    )
    assert prefix_hash_from_payload(_payload()) == ""
