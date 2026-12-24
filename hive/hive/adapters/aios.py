"""AIOS `/query` → OpenAI `/v1/chat/completions` 的适配层。

为什么需要它
------------
`sysdoctor_core.llm` 只认 AIOS 的 `/query` 信封：
请求是 `{agent_name, query_type, query_data}`，
响应是 `{"response": {response_message, finished, error, status_code}}`。
Hive 网关只认 OpenAI 兼容的 `/v1/chat/completions`。

这个适配层把两者接起来，**不改 AIOS/Cerebrum**：

    sysdoctor --/query--> adapter --/v1/chat/completions--> Hive gateway --> vLLM
                              └─ 非 LLM 查询透传回真正的 AIOS `/query`

边界
----
    - 只翻译 LLM 查询；tool/storage/memory 原样转发给 `upstream_aios_url`；
    - 不传 AIOS 的 `llms` 选择，因为 Hive 网关后面只有一个 vLLM 端点；
    - 非流式：AIOS `/query` 本身不是 SSE，适配层也一次返回完整文本。
"""

from __future__ import annotations

# argparse：命令行入口。
import argparse

# json：请求/响应编解码。
import json

# threading：HTTP 服务线程。
import threading

# time：CLI 主循环的 sleep。
import time

# urllib：转发到网关/真实 AIOS，标准库足够。
import urllib.error
import urllib.request

# dataclass：适配层配置。
from dataclasses import dataclass

# BaseHTTPRequestHandler / ThreadingHTTPServer：标准库 HTTP 服务。
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Any：JSON 字典类型。
from typing import Any


@dataclass(frozen=True)
class AiosAdapterConfig:
    """适配层连接配置。

    字段说明
    --------
    gateway_base_url : str
        Hive 网关的 OpenAI 兼容根地址，例如 http://127.0.0.1:8100/v1。
    upstream_aios_url : str
        真实 AIOS 内核地址，用于透传非 LLM 查询；空串表示不透传（返回 501）。
    model : str
        转发给网关的模型名，必须和 vLLM `--served-model-name` 一致。
    api_key : str
        网关的 Bearer token；本地随便填。
    timeout_s : float
        单次转发超时；必须 > 0。
    default_max_tokens : int
        AIOS 查询没带 `max_new_tokens` 时的默认输出上限。
    """

    gateway_base_url: str = "http://127.0.0.1:8100/v1"
    upstream_aios_url: str = "http://127.0.0.1:8000"
    model: str = "qwen3.5-9b"
    api_key: str = "EMPTY"
    timeout_s: float = 120.0
    default_max_tokens: int = 1000

    def validate(self) -> None:
        """检查参数；不合法抛 ValueError。"""
        if not self.gateway_base_url.strip():
            raise ValueError("gateway_base_url 不能为空")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s 必须 > 0")
        if self.default_max_tokens < 1:
            raise ValueError("default_max_tokens 必须 >= 1")


def _convert_tools(tools: Any) -> list[dict[str, Any]] | None:
    """把 AIOS 的 tools 转成 OpenAI tools 格式。

    参数
    ----
    tools : Any
        AIOS `LLMQuery.tools`，通常是 `[{name, description, parameters}]`；
        也可能已经是 OpenAI 的 `[{"type":"function","function":{...}}]`。

    返回
    ----
    list[dict] | None
        OpenAI tools；没有工具时返回 None。

    为什么需要转换：
        AIOS 的 tool schema 是简化版，直接塞给 vLLM 会 400；
        这里统一包一层 `{"type":"function","function": ...}`。
    """
    if not tools or not isinstance(tools, list):
        return None

    converted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if "type" in tool and "function" in tool:
            converted.append(tool)
        else:
            converted.append({"type": "function", "function": tool})

    return converted or None


def build_openai_payload(
    query_data: dict[str, Any],
    model: str,
    default_max_tokens: int = 1000,
) -> dict[str, Any]:
    """把 AIOS `LLMQuery` 字典翻译成 OpenAI chat payload。

    参数
    ----
    query_data : dict
        AIOS 请求里的 `query_data`，含 messages / action_type / temperature 等。
    model : str
        网关后面的模型名。
    default_max_tokens : int
        查询没写 `max_new_tokens` 时的默认值。

    返回
    ----
    dict
        可直接 POST 给 `/v1/chat/completions` 的 payload。

    失败行为
    --------
    `messages` 不是列表时抛 ValueError；空列表也抛，因为空对话没有意义。
    """
    messages = query_data.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("query_data.messages 必须是非空列表")

    max_tokens = query_data.get("max_new_tokens") or default_max_tokens
    try:
        max_tokens = int(max_tokens)
    except (TypeError, ValueError):
        max_tokens = default_max_tokens

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(query_data.get("temperature", 0.0)),
        "max_tokens": max(1, max_tokens),
        "stream": False,
    }

    # AIOS 只有 action_type=chat_with_json_output 才需要约束格式；
    # 其他动作（chat/tool_use）按普通文本处理。
    if query_data.get("action_type") == "chat_with_json_output":
        response_format = query_data.get("response_format")
        if response_format:
            payload["response_format"] = response_format

    tools = _convert_tools(query_data.get("tools"))
    if tools:
        payload["tools"] = tools

    return payload


def openai_to_aios_envelope(openai_body: dict[str, Any]) -> dict[str, Any]:
    """把 OpenAI 响应包成 AIOS `/query` 的 `{"response": LLMResponse}` 信封。

    参数
    ----
    openai_body : dict
        `/v1/chat/completions` 的 JSON 响应。

    返回
    ----
    dict
        `{"response": {response_class, response_message, tool_calls,
        finished, error, status_code}}`。

    失败行为
    --------
    不抛异常。上游响应不合法时返回一个 finished=True、error 非空的信封，
    让 `sysdoctor_core.llm._post` 走统一的错误分支。
    """
    choices = openai_body.get("choices") or []
    if not choices:
        return {
            "response": {
                "response_class": "llm",
                "response_message": None,
                "tool_calls": None,
                "finished": True,
                "error": "上游响应缺少 choices",
                "status_code": 502,
            }
        }

    message = (choices[0] or {}).get("message") or {}
    return {
        "response": {
            "response_class": "llm",
            "response_message": message.get("content"),
            "tool_calls": message.get("tool_calls"),
            "finished": True,
            "error": None,
            "status_code": 200,
        }
    }


class AiosAdapterHandler(BaseHTTPRequestHandler):
    """处理 `/query`，把 LLM 查询转发到 Hive 网关。"""

    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0].rstrip("/") == "/healthz":
            self._send_json(200, {"status": "ok"})
            return
        self.send_error(404, "only /query and /healthz are supported")

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/query":
            self.send_error(404, "only /query is supported")
            return

        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b""

        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": f"invalid json: {exc}"})
            return

        if not isinstance(body, dict):
            self._send_json(400, {"error": "top-level must be an object"})
            return

        query_type = body.get("query_type")
        if query_type != "llm":
            self._forward_non_llm(raw)
            return

        query_data = body.get("query_data") or {}
        try:
            payload = build_openai_payload(
                query_data,
                self.server.adapter_config.model,
                self.server.adapter_config.default_max_tokens,
            )
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        self._forward_llm(payload)

    def _forward_llm(self, payload: dict[str, Any]) -> None:
        """把 OpenAI payload 发给网关，并包成 AIOS 信封。"""
        config = self.server.adapter_config
        url = f"{config.gateway_base_url.rstrip('/')}/chat/completions"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {config.api_key}",
            },
        )

        try:
            with urllib.request.urlopen(request, timeout=config.timeout_s) as response:
                openai_body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            self._send_json(
                200,
                {
                    "response": {
                        "response_class": "llm",
                        "response_message": None,
                        "tool_calls": None,
                        "finished": True,
                        "error": f"gateway HTTP {exc.code}: {detail}",
                        "status_code": exc.code,
                    }
                },
            )
            return
        except Exception as exc:  # noqa: BLE001 —— 适配层不能把服务线程带崩
            self._send_json(
                200,
                {
                    "response": {
                        "response_class": "llm",
                        "response_message": None,
                        "tool_calls": None,
                        "finished": True,
                        "error": f"{type(exc).__name__}: {exc}",
                        "status_code": 502,
                    }
                },
            )
            return

        self._send_json(200, openai_to_aios_envelope(openai_body))

    def _forward_non_llm(self, raw: bytes) -> None:
        """把 tool/storage/memory 查询原样转发给真正的 AIOS。"""
        config = self.server.adapter_config
        if not config.upstream_aios_url:
            self._send_json(
                501, {"error": "upstream_aios_url 未配置，无法透传非 LLM 查询"}
            )
            return

        url = f"{config.upstream_aios_url.rstrip('/')}/query"
        request = urllib.request.Request(
            url,
            data=raw,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=config.timeout_s) as response:
                body = response.read()
                status = response.status
        except urllib.error.HTTPError as exc:
            body = exc.read()
            status = exc.code
        except Exception as exc:  # noqa: BLE001
            self._send_json(502, {"error": f"{type(exc).__name__}: {exc}"})
            return

        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


class AiosAdapterServer(ThreadingHTTPServer):
    """带配置的 AIOS 适配服务。"""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], config: AiosAdapterConfig) -> None:
        self.adapter_config = config
        super().__init__(address, AiosAdapterHandler)


def create_adapter_server(
    host: str = "127.0.0.1",
    port: int = 0,
    config: AiosAdapterConfig | None = None,
) -> tuple[AiosAdapterServer, threading.Thread]:
    """创建并启动适配服务；port=0 时由系统分配端口。"""
    adapter_config = config or AiosAdapterConfig()
    adapter_config.validate()

    server = AiosAdapterServer((host, port), adapter_config)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    return server, thread


def main(argv: list[str] | None = None) -> int:
    """命令行入口：起一个 AIOS `/query` 适配进程。"""
    parser = argparse.ArgumentParser(description="AIOS /query → Hive 网关适配层")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8200)
    parser.add_argument("--gateway-base-url", default="http://127.0.0.1:8100/v1")
    parser.add_argument("--upstream-aios-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen3.5-9b")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--default-max-tokens", type=int, default=1000)
    args = parser.parse_args(argv)

    config = AiosAdapterConfig(
        gateway_base_url=args.gateway_base_url,
        upstream_aios_url=args.upstream_aios_url,
        model=args.model,
        api_key=args.api_key,
        timeout_s=args.timeout,
        default_max_tokens=args.default_max_tokens,
    )

    server, _ = create_adapter_server(args.host, args.port, config)
    host, port = server.server_address[:2]
    print(f"aios adapter listening on http://{host}:{port}/query")
    print(f"gateway: {config.gateway_base_url}")
    print(f"upstream aios: {config.upstream_aios_url or '<disabled>'}")
    print("Ctrl+C 停止")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        server.shutdown()
        server.server_close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
