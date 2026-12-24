"""网关 MVP 的离线端到端测试。

上游用 `hive.bench.mock_server`，不依赖 GPU；
网关和上游都监听 127.0.0.1:0（系统分配端口），避免端口冲突。
"""

import json
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest
from hive.bench.mock_server import MockConfig, create_server
from hive.gateway.config import GatewayConfig
from hive.gateway.metrics_cache import MetricsCache
from hive.gateway.server import (
    create_gateway_server,
    deadline_ms_from_header,
    estimate_tokens,
    priority_from_header,
)
from hive.kernel.admission import AdmissionConfig, AdmissionController


def _base_url(server, path: str = "/v1") -> str:
    host, port = server.server_address[:2]
    return f"http://{host}:{port}{path}"


def _admission(**overrides) -> AdmissionController:
    """默认放行、按需覆盖的准入控制器。"""
    base = dict(max_inflight=4, min_free_kv_blocks=0, rate_per_s=1000, burst=1000)
    base.update(overrides)
    return AdmissionController(AdmissionConfig(**base))


def _gateway(upstream, admission: AdmissionController):
    config = GatewayConfig(
        upstream_base_url=_base_url(upstream),
        upstream_timeout_s=5.0,
    )
    server, _ = create_gateway_server(port=0, config=config, admission=admission)
    return server


def _payload(stream: bool = True, max_tokens: int = 8) -> dict:
    return {
        "model": "mock-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": max_tokens,
        "stream": stream,
    }


def _post(server, payload: dict, headers: dict | None = None):
    url = _base_url(server, "/v1/chat/completions")
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def _get(server, path: str):
    with urllib.request.urlopen(_base_url(server, path), timeout=5) as response:
        return response.status, response.read().decode("utf-8")


@pytest.fixture()
def upstream():
    server, _ = create_server(port=0, config=MockConfig(tokens=8, delay_ms=10.0))
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture()
def gateway(upstream):
    server = _gateway(upstream, _admission())
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def test_healthz_and_metrics_endpoint(gateway):
    """健康检查和网关指标都要能读。"""
    status, body = _get(gateway, "/healthz")
    assert status == 200
    assert "ok" in body

    status, body = _get(gateway, "/metrics")
    assert status == 200
    assert "hive_inflight" in body
    assert "hive_admitted_total" in body
    assert "hive_kv_free_blocks" in body


def test_streaming_passthrough_and_release(gateway):
    """SSE 原样透传；请求结束后 inflight 必须回到 0。"""
    status, headers, body = _post(gateway, _payload())

    assert status == 200
    assert b"data:" in body
    assert headers.get("Content-Type", "").startswith("text/event-stream")

    # release 在 finally 里执行，可能比客户端读完稍晚几毫秒。
    time.sleep(0.05)
    _, metrics = _get(gateway, "/metrics")
    assert "hive_inflight 0" in metrics
    assert "hive_admitted_total 1" in metrics
    assert "hive_completed_total 1" in metrics


def test_reject_when_inflight_full(upstream):
    """在飞满时第二个请求 429，带 Retry-After；第一个结束后名额归还。"""
    server = _gateway(upstream, _admission(max_inflight=1))
    try:
        results = []
        barrier = threading.Barrier(2)

        def call() -> None:
            barrier.wait()
            results.append(_post(server, _payload()))

        threads = [threading.Thread(target=call) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        statuses = sorted(result[0] for result in results)
        assert statuses == [200, 429]

        rejected = next(result for result in results if result[0] == 429)
        assert "inflight_limit" in rejected[2].decode("utf-8")
        assert any(key.lower() == "retry-after" for key in rejected[1])

        # 等第一个请求彻底结束，release 之后第三个请求应该放行。
        time.sleep(0.2)
        status, _, _ = _post(server, _payload())
        assert status == 200
    finally:
        server.shutdown()
        server.server_close()


def test_priority_reserved_slots():
    """batch 配额满时，interactive 仍能拿到保留槽位。"""
    slow_upstream, _ = create_server(port=0, config=MockConfig(tokens=8, delay_ms=50.0))
    server = _gateway(
        slow_upstream,
        _admission(
            max_inflight=2,
            max_inflight_interactive=1,
            max_inflight_batch=1,
        ),
    )
    try:
        first_batch = []
        thread = threading.Thread(
            target=lambda: first_batch.append(
                _post(server, _payload(), {"X-Hive-Priority": "batch"})
            )
        )
        thread.start()
        # 给第一个 batch 请求足够时间进入在飞状态（上游约 400ms）。
        time.sleep(0.1)

        second_batch = _post(server, _payload(), {"X-Hive-Priority": "batch"})
        assert second_batch[0] == 429
        assert "inflight_batch" in second_batch[2].decode("utf-8")

        interactive = _post(server, _payload(), {"X-Hive-Priority": "interactive"})
        assert interactive[0] == 200

        thread.join()
        assert first_batch[0][0] == 200
    finally:
        server.shutdown()
        server.server_close()
        slow_upstream.shutdown()
        slow_upstream.server_close()


def test_upstream_error_maps_to_502():
    """上游 500 不能把网关线程带崩，要映射成 502。"""
    failing, _ = create_server(
        port=0, config=MockConfig(tokens=4, delay_ms=0.0, fail_rate=1.0)
    )
    server = _gateway(failing, _admission())
    try:
        status, _, body = _post(server, _payload())

        assert status == 502
        assert b"upstream_http_error" in body
    finally:
        server.shutdown()
        server.server_close()
        failing.shutdown()
        failing.server_close()


def test_invalid_priority_header(gateway):
    """拼错优先级必须 400，不能静默按 normal 处理。"""
    status, _, body = _post(gateway, _payload(), {"X-Hive-Priority": "urgent"})

    assert status == 400
    assert b"invalid_priority" in body


def test_estimate_tokens_and_priority_mapping():
    """两个纯函数的边界。"""
    payload = {"messages": [{"content": "甲" * 100}], "max_tokens": 10}
    assert estimate_tokens(payload) == 60  # 100//2 + 10

    assert priority_from_header(None) == 1
    assert priority_from_header("interactive") == 0
    assert priority_from_header(" BATCH ") == 2
    with pytest.raises(ValueError):
        priority_from_header("urgent")


def test_metrics_cache_converts_usage_to_free_blocks():
    """free = total × (1 - usage)，并且抓取在后台线程里。"""
    cache = MetricsCache(
        "http://unused",
        total_kv_blocks=1000,
        ttl_ms=10,
        fallback_free_kv_blocks=10,
        fetch=lambda: {"vllm:gpu_cache_usage_perc": 0.25},
    )
    cache.start()
    time.sleep(0.05)
    cache.stop()

    assert cache.free_kv_blocks() == 750


def test_metrics_cache_falls_back_without_url():
    """没有 metrics_url 时不做网络请求，直接返回 fallback。"""
    cache = MetricsCache(
        "",
        total_kv_blocks=1000,
        ttl_ms=10,
        fallback_free_kv_blocks=123,
    )
    cache.start()
    assert cache.free_kv_blocks() == 123
    cache.stop()


def test_metrics_cache_records_fetch_errors():
    """抓取失败时保留 fallback，并记录错误，不让准入误判为 0 块。"""

    def bad_fetch() -> dict:
        raise RuntimeError("metrics down")

    cache = MetricsCache(
        "http://unused",
        total_kv_blocks=1000,
        ttl_ms=10,
        fallback_free_kv_blocks=456,
        fetch=bad_fetch,
    )
    cache.start()
    time.sleep(0.05)
    cache.stop()

    assert cache.free_kv_blocks() == 456
    assert cache.snapshot()["errors"]


def test_deadline_header_parsing():
    """deadline 头必须是可解析的非负数。"""
    assert deadline_ms_from_header(None) is None
    assert deadline_ms_from_header("500") == 500.0
    with pytest.raises(ValueError):
        deadline_ms_from_header("abc")
    with pytest.raises(ValueError):
        deadline_ms_from_header("-1")


def test_queue_mode_waits_instead_of_rejecting(upstream):
    """开启队列后，第二个请求等第一个完成再放行，而不是立刻 429。"""
    config = GatewayConfig(
        upstream_base_url=_base_url(upstream),
        upstream_timeout_s=5.0,
        enable_queue=True,
        queue_max_wait_ms=5000,
        queue_estimated_service_s=0.5,
        queue_dispatch_interval_ms=1,
        queue_max_depth=8,
    )
    server, _ = create_gateway_server(
        port=0,
        config=config,
        admission=_admission(max_inflight=1),
    )
    try:
        results = []
        barrier = threading.Barrier(2)

        def call() -> None:
            barrier.wait()
            results.append(_post(server, _payload(), {"X-Hive-Deadline-Ms": "5000"}))

        threads = [threading.Thread(target=call) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert sorted(result[0] for result in results) == [200, 200]

        _, metrics = _get(server, "/metrics")
        assert "hive_queue_admitted_total 2" in metrics
        assert "hive_queue_depth 0" in metrics
        assert "hive_queue_wait_ms_max" in metrics
    finally:
        server.shutdown()
        server.server_close()


def test_client_disconnect_cancels_queued_request():
    """排队中的客户端断开后，网关要取消请求并归还名额。"""
    slow_upstream, _ = create_server(port=0, config=MockConfig(tokens=8, delay_ms=50.0))
    config = GatewayConfig(
        upstream_base_url=_base_url(slow_upstream),
        upstream_timeout_s=5.0,
        enable_queue=True,
        queue_max_wait_ms=5000,
        queue_estimated_service_s=0.5,
        queue_dispatch_interval_ms=1,
        queue_max_depth=8,
    )
    server, _ = create_gateway_server(
        port=0,
        config=config,
        admission=_admission(max_inflight=1),
    )
    try:
        # 第一个请求占住唯一名额（约 400ms）。
        first = []
        first_thread = threading.Thread(
            target=lambda: first.append(
                _post(server, _payload(), {"X-Hive-Deadline-Ms": "5000"})
            )
        )
        first_thread.start()
        time.sleep(0.1)

        # 第二个请求：发完 HTTP 头/体立刻关闭 socket，模拟客户端放弃。
        host, port = server.server_address[:2]
        body = json.dumps(_payload()).encode("utf-8")
        raw = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"X-Hive-Deadline-Ms: 5000\r\n"
            f"Connection: close\r\n\r\n"
        ).encode() + body

        client = socket.create_connection((host, port), timeout=2)
        client.sendall(raw)
        client.close()

        time.sleep(0.5)
        _, metrics = _get(server, "/metrics")

        assert "hive_inflight 0" in metrics
        assert "hive_queue_depth 0" in metrics
        assert 'hive_rejected_total{reason="client_disconnected"}' in metrics

        first_thread.join()
        assert first[0][0] == 200
    finally:
        server.shutdown()
        server.server_close()
        slow_upstream.shutdown()
        slow_upstream.server_close()
