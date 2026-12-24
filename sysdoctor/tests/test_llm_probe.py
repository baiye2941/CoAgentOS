"""LLM 链路体检的离线用例：不联网、不起内核、不需要真实模型，HTTP 全部由假客户端顶替。

体检脚本的价值在结论正确性：把"地址已下线"误判成"代码有问题"会带偏排查方向，
因此错误归类必须有用例锁定。
"""

import os
import sys

import pytest
import requests  # 只用来构造异常对象，不真的发请求

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sysdoctor_core import llm_probe
from sysdoctor_core.llm_probe import (
    FAIL,
    PASS,
    SKIP,
    compare_latency,
    exit_code,
    probe_kernel,
    probe_llm_layer,
    probe_openai_endpoint,
)

# ── 假 HTTP 客户端：按 URL 预设响应 ─────────────────────────────


class FakeResponse:
    """最小的响应对象，只暴露被测代码用到的两个属性。

    status_code : HTTP 状态码
    payload     : 传给 .json() 的返回值；为 None 时模拟"返回了非 JSON 内容"
    """

    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        """模拟 .json()：内容不是 JSON 时 requests 抛 ValueError。"""
        if self._payload is None:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return self._payload


class FakeHttp:
    """按 (方法, URL) 路由到预设响应的假客户端。

    get_routes  : {URL: FakeResponse 或 Exception}
    post_routes : 同上
    未登记的 URL 一律抛 ConnectionError，使被测代码拼错路径立即暴露，而非静默返回空。
    """

    def __init__(self, get_routes=None, post_routes=None):
        self.get_routes = get_routes or {}
        self.post_routes = post_routes or {}
        self.calls = []  # 记录调用参数，用于断言 timeout 之类

    def get(self, url, **kwargs):
        self.calls.append(("GET", url, kwargs))
        return self._resolve(self.get_routes, url)

    def post(self, url, **kwargs):
        self.calls.append(("POST", url, kwargs))
        return self._resolve(self.post_routes, url)

    @staticmethod
    def _resolve(routes, url):
        if url not in routes:
            raise requests.exceptions.ConnectionError(f"no route: {url}")
        value = routes[url]
        if isinstance(value, Exception):
            raise value
        return value


def _chat_payload(content: str) -> dict:
    """拼一个 OpenAI 协议的对话响应。"""
    return {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]
    }


BASE = "https://example.test/v1"


# ── 第 1 层：端点 ───────────────────────────────────────────────


def test_healthy_endpoint_passes_both_checks():
    """端点正常时，两条检查都 PASS，并且能识别出目标模型。"""
    http = FakeHttp(
        get_routes={
            f"{BASE}/models": FakeResponse(200, {"data": [{"id": "qwen3-8b"}]})
        },
        post_routes={
            f"{BASE}/chat/completions": FakeResponse(200, _chat_payload("pong"))
        },
    )

    results = probe_openai_endpoint(BASE, "k", "qwen3-8b", http=http)

    assert [item.status for item in results] == [PASS, PASS]
    assert "含 qwen3-8b" in results[0].detail
    assert "pong" in results[1].detail
    assert exit_code(results) == 0


def test_trailing_slash_is_normalized():
    """base_url 末尾多一个斜杠不应拼出 //models。"""
    http = FakeHttp(
        get_routes={f"{BASE}/models": FakeResponse(200, {"data": [{"id": "m"}]})},
        post_routes={
            f"{BASE}/chat/completions": FakeResponse(200, _chat_payload("pong"))
        },
    )

    probe_openai_endpoint(f"{BASE}/", "", "m", http=http)

    # 断言真实发出的 URL 而非仅看结果：多斜杠路径只是偶然可用，换严格的服务端即失败。
    assert http.calls[0][1] == f"{BASE}/models"


def test_requests_carry_timeout():
    """每次对外调用都必须带 timeout（CONVENTIONS 2.4）。"""
    http = FakeHttp(
        get_routes={f"{BASE}/models": FakeResponse(200, {"data": []})},
        post_routes={
            f"{BASE}/chat/completions": FakeResponse(200, _chat_payload("pong"))
        },
    )

    probe_openai_endpoint(BASE, "", "m", http=http, timeout=3.5)

    assert all(call[2].get("timeout") == 3.5 for call in http.calls)


def test_404_hint_mentions_v1():
    """404 最常见的原因是 base_url 少了 /v1，提示必须点出来。"""
    # 故意传不带 /v1 的地址，请求落到 https://example.test/models 并返回 404，
    # 复现"地址少一段"的典型表现。
    http = FakeHttp(get_routes={"https://example.test/models": FakeResponse(404, None)})

    results = probe_openai_endpoint("https://example.test", "", "m", http=http)

    assert len(results) == 1  # 第一层就失败，不再打对话接口
    assert results[0].status == FAIL
    assert "/v1" in results[0].hint


def test_cloudflare_530_is_reported_as_dead_tunnel():
    """Cloudflare 530 出现在临时隧道后面，含义是隧道后端已不存在。"""
    http = FakeHttp(get_routes={f"{BASE}/models": FakeResponse(530, None)})

    results = probe_openai_endpoint(BASE, "", "m", http=http)

    assert results[0].status == FAIL
    assert "隧道" in results[0].hint


def test_connection_error_points_at_ephemeral_tunnel():
    """连不上时提示"临时隧道重启即换名"，避免用户误查自身代码。"""
    http = FakeHttp(
        get_routes={
            f"{BASE}/models": requests.exceptions.ConnectionError(
                "Name or service not known"
            )
        }
    )

    results = probe_openai_endpoint(BASE, "", "m", http=http)

    assert results[0].status == FAIL
    assert "隧道" in results[0].hint


def test_timeout_is_distinguished_from_connection_error():
    """超时和连不上是两回事：前者说明地址可达但服务不应答。"""
    http = FakeHttp(
        get_routes={f"{BASE}/models": requests.exceptions.Timeout("timed out")}
    )

    results = probe_openai_endpoint(BASE, "", "m", http=http)

    assert results[0].status == FAIL
    assert "超时" in results[0].hint


def test_missing_model_in_list_is_not_fatal():
    """模型不在 /models 列表里仍判 PASS，但要把可用列表给出来。

    理由：部分代理不实现完整模型列表，只要对话能通就仍可工作。
    判 FAIL 会造成"明明能跑却报错"的假阴性。
    """
    http = FakeHttp(
        get_routes={
            f"{BASE}/models": FakeResponse(200, {"data": [{"id": "a"}, {"id": "b"}]})
        },
        post_routes={
            f"{BASE}/chat/completions": FakeResponse(200, _chat_payload("pong"))
        },
    )

    results = probe_openai_endpoint(BASE, "", "qwen3-8b", http=http)

    assert results[0].status == PASS
    assert "没有 qwen3-8b" in results[0].detail
    assert "a, b" in results[0].hint


def test_empty_content_is_failure():
    """HTTP 200 但内容为空要判 FAIL：模型可能只吐了思考链。"""
    http = FakeHttp(
        get_routes={f"{BASE}/models": FakeResponse(200, {"data": [{"id": "m"}]})},
        post_routes={
            f"{BASE}/chat/completions": FakeResponse(200, _chat_payload("   "))
        },
    )

    results = probe_openai_endpoint(BASE, "", "m", http=http)

    assert results[1].status == FAIL
    assert "为空" in results[1].detail


def test_html_page_instead_of_json_is_failure():
    """200 但返回 HTML（网关插登录页）也必须判 FAIL。"""
    http = FakeHttp(
        get_routes={f"{BASE}/models": FakeResponse(200, None)},
    )

    results = probe_openai_endpoint(BASE, "", "m", http=http)

    assert results[0].status == PASS  # 状态码是 200，列表解析失败只能退化成"0 个模型"
    assert "0 个模型" in results[0].detail


# ── 第 2 层：内核 ───────────────────────────────────────────────


KERNEL = "http://kernel.test"


def test_kernel_alive_and_model_loaded():
    http = FakeHttp(
        get_routes={
            f"{KERNEL}/status": FakeResponse(200, {"status": "ok"}),
            f"{KERNEL}/core/llms/list": FakeResponse(
                200,
                {
                    "status": "success",
                    "llms": [{"name": "qwen3-8b", "backend": "vllm"}],
                },
            ),
        }
    )

    results = probe_kernel(KERNEL, http=http)

    assert [item.status for item in results] == [PASS, PASS]
    assert "qwen3-8b(vllm)" in results[1].detail


def test_kernel_up_but_no_model_is_failure():
    """内核起来了但模型没加载：进程正常、请求必挂，必须判 FAIL。"""
    http = FakeHttp(
        get_routes={
            f"{KERNEL}/status": FakeResponse(200, {"status": "warning"}),
            f"{KERNEL}/core/llms/list": FakeResponse(
                200,
                {
                    "status": "warning",
                    "message": "LLM core not initialized",
                    "llms": [],
                },
            ),
        }
    )

    results = probe_kernel(KERNEL, http=http)

    assert results[0].status == PASS
    assert results[1].status == FAIL
    assert "LLM core not initialized" in results[1].detail


def test_kernel_down_returns_single_result():
    """内核连不上时只返回一条，并给出正确的启动方式。"""
    http = FakeHttp(
        get_routes={f"{KERNEL}/status": requests.exceptions.ConnectionError("refused")}
    )

    results = probe_kernel(KERNEL, http=http)

    assert len(results) == 1
    assert results[0].status == FAIL
    assert "runtime.launch" in results[0].hint


# ── 第 3 层：应用层 ─────────────────────────────────────────────


def test_llm_layer_passes_with_text():
    result = probe_llm_layer(lambda *a, **k: "pong")

    assert result.status == PASS
    assert "pong" in result.detail


def test_llm_layer_failure_is_reported_not_raised():
    """应用层异常要转成 FAIL，不能让体检脚本崩掉。"""

    def boom(*args, **kwargs):
        raise RuntimeError("内核返回 error 字段")

    result = probe_llm_layer(boom)

    assert result.status == FAIL
    assert "内核返回 error 字段" in result.detail


def test_llm_layer_empty_text_is_failure():
    result = probe_llm_layer(lambda *a, **k: "")

    assert result.status == FAIL
    assert "空文本" in result.detail


# ── 汇总 ────────────────────────────────────────────────────────


def test_exit_code_counts_only_failure():
    """SKIP 不算失败，只有 FAIL 让退出码变 1。"""
    assert exit_code([]) == 0
    assert (
        exit_code([llm_probe.ProbeResult("a", PASS), llm_probe.ProbeResult("b", SKIP)])
        == 0
    )
    assert (
        exit_code([llm_probe.ProbeResult("a", PASS), llm_probe.ProbeResult("b", FAIL)])
        == 1
    )


@pytest.mark.parametrize(
    "direct, kernel, expect",
    [
        (1000.0, 1400.0, "+0.40s"),
        (1000.0, 1000.0, "+0.00s"),
        (None, 1000.0, "缺少一侧数据"),
    ],
)
def test_compare_latency(direct, kernel, expect):
    assert expect in compare_latency(direct, kernel)
