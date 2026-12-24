"""AIOS `/query` 适配层的离线测试。

上游用 `hive.bench.mock_server` 模拟 vLLM，不依赖 GPU；
非 LLM 透传用一个小型 ThreadingHTTPServer 模拟真实 AIOS。
"""

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from hive.adapters.aios import (
    AiosAdapterConfig,
    build_openai_payload,
    create_adapter_server,
    openai_to_aios_envelope,
)
from hive.bench.mock_server import MockConfig, create_server


def _base_url(server, path: str = "") -> str:
    host, port = server.server_address[:2]
    return f"http://{host}:{port}{path}"


def _query(server, payload: dict):
    url = _base_url(server, "/query")
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _llm_payload(action_type: str = "chat_with_json_output") -> dict:
    return {
        "agent_name": "storage_analyst",
        "query_type": "llm",
        "query_data": {
            "messages": [{"role": "user", "content": "hello"}],
            "action_type": action_type,
            "message_return_type": "json"
            if action_type.endswith("json_output")
            else "text",
            "temperature": 0.2,
            "max_new_tokens": 8,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "X", "schema": {"type": "object"}},
            },
        },
    }


@pytest.fixture()
def mock_openai():
    server, _ = create_server(port=0, config=MockConfig(tokens=8, delay_ms=1.0))
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture()
def adapter(mock_openai):
    config = AiosAdapterConfig(
        gateway_base_url=_base_url(mock_openai, "/v1"),
        upstream_aios_url="",
        timeout_s=5.0,
    )
    server, _ = create_adapter_server(port=0, config=config)
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def test_healthz(adapter):
    with urllib.request.urlopen(_base_url(adapter, "/healthz"), timeout=5) as response:
        assert response.status == 200
        assert b"ok" in response.read()


def test_llm_json_query_is_translated(adapter):
    """JSON 动作要带 response_format，并包成 AIOS 信封。"""
    status, body = _query(adapter, _llm_payload("chat_with_json_output"))

    assert status == 200
    assert body["response"]["response_class"] == "llm"
    assert body["response"]["finished"] is True
    assert body["response"]["status_code"] == 200
    assert "t0" in body["response"]["response_message"]


def test_llm_text_query(adapter):
    """普通 chat 动作不带 response_format，也能正常返回文本。"""
    status, body = _query(adapter, _llm_payload("chat"))

    assert status == 200
    assert body["response"]["response_message"]
    assert body["response"]["error"] is None


def test_build_openai_payload():
    """AIOS 字段到 OpenAI 字段的映射要准确。"""
    payload = build_openai_payload(
        {
            "messages": [{"role": "user", "content": "x"}],
            "action_type": "chat",
            "temperature": 0.3,
            "max_new_tokens": 64,
        },
        model="m",
    )
    assert payload["model"] == "m"
    assert payload["max_tokens"] == 64
    assert payload["temperature"] == pytest.approx(0.3)
    assert "response_format" not in payload

    json_payload = build_openai_payload(
        {
            "messages": [{"role": "user", "content": "x"}],
            "action_type": "chat_with_json_output",
            "response_format": {"type": "json_schema"},
            "tools": [{"name": "disk", "description": "x", "parameters": {}}],
        },
        model="m",
    )
    assert json_payload["response_format"] == {"type": "json_schema"}
    assert json_payload["tools"][0]["type"] == "function"

    with pytest.raises(ValueError):
        build_openai_payload({"messages": []}, model="m")


def test_openai_to_aios_envelope_handles_missing_choices():
    """上游响应不合法时也要给 AIOS 一个可读的 error。"""
    envelope = openai_to_aios_envelope({})

    assert envelope["response"]["status_code"] == 502
    assert envelope["response"]["error"]


def test_non_llm_without_upstream_returns_501(adapter):
    status, body = _query(
        adapter,
        {"agent_name": "a", "query_type": "tool", "query_data": {"params": {}}},
    )

    assert status == 501
    assert "upstream_aios_url" in body["error"]


class _FakeAiosHandler(BaseHTTPRequestHandler):
    """模拟真实 AIOS 的 `/query`，只用于验证透传。"""

    def log_message(self, format: str, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        body = json.dumps({"response": {"response_class": "tool", "ok": True}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_non_llm_query_is_forwarded_to_upstream_aios(mock_openai):
    """tool/storage/memory 查询要原样转发给真正的 AIOS。"""
    fake = ThreadingHTTPServer(("127.0.0.1", 0), _FakeAiosHandler)
    thread = threading.Thread(target=fake.serve_forever, daemon=True)
    thread.start()

    config = AiosAdapterConfig(
        gateway_base_url=_base_url(mock_openai, "/v1"),
        upstream_aios_url=_base_url(fake),
        timeout_s=5.0,
    )
    adapter, _ = create_adapter_server(port=0, config=config)
    try:
        status, body = _query(
            adapter,
            {"agent_name": "a", "query_type": "tool", "query_data": {"params": {}}},
        )

        assert status == 200
        assert body["response"]["ok"] is True
    finally:
        adapter.shutdown()
        adapter.server_close()
        fake.shutdown()
        fake.server_close()


def test_gateway_failure_is_wrapped_in_envelope():
    """网关 5xx 不能把适配层线程带崩，要变成 AIOS 信封里的 error。"""
    failing, _ = create_server(
        port=0, config=MockConfig(tokens=4, delay_ms=0.0, fail_rate=1.0)
    )
    config = AiosAdapterConfig(
        gateway_base_url=_base_url(failing, "/v1"),
        upstream_aios_url="",
        timeout_s=5.0,
    )
    adapter, _ = create_adapter_server(port=0, config=config)
    try:
        status, body = _query(adapter, _llm_payload("chat"))

        assert status == 200
        assert body["response"]["status_code"] == 500
        assert "gateway HTTP 500" in body["response"]["error"]
    finally:
        adapter.shutdown()
        adapter.server_close()
        failing.shutdown()
        failing.server_close()
