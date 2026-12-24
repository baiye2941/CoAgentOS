"""离线假推理服务：复刻 OpenAI 兼容接口，用来在没有 GPU 的机器上验证压测器。

为什么需要它
------------
压测器本身也会写错：SSE 解析、TTFT 计时、usage 统计都可能出 bug。
如果每次都要等一台带 GPU 的机器才能验证，反馈周期太长。

这个 mock 服务用标准库实现，行为刻意贴近 vLLM：

    POST /v1/chat/completions
      - stream=true  ：逐块返回 SSE，最后给 usage，再给 [DONE]
      - stream=false ：一次性返回完整 JSON
      - 可以按比例返回 500，用来验证失败统计

它**不是**推理引擎，不生成有意义的文本，只负责把协议跑通。

和真实服务的差异（报告里要记住）：
    - mock 的延迟是 sleep 出来的，没有队列和批处理效应；
    - token 数固定，不会因为 prompt 变化；
    - 因此 mock 只能验证"测量工具正确"，不能代替 M0 的真实基线。
"""

from __future__ import annotations

# argparse：命令行入口，方便手动起一个服务做联调。
import argparse

# json：请求/响应编解码。
import json

# random：按 fail_rate 随机失败；测试里传 1.0 就是必失败。
import random

# threading：serve_forever 会阻塞，测试需要它在后台线程里跑。
import threading

# time.sleep：模拟每个 token 的生成间隔。
import time
from dataclasses import dataclass

# BaseHTTPRequestHandler / ThreadingHTTPServer：标准库 HTTP 服务。
#   Threading 版本每个连接一个线程，才能同时处理多个并发压测请求。
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@dataclass(frozen=True)
class MockConfig:
    """mock 服务的行为参数。

    字段说明
    --------
    tokens : int
        每次响应生成多少个"token"（实际是一个个固定字符块）。
    delay_ms : float
        两个 token 之间的间隔（毫秒）。压测器测到的 TPOT 应接近这个值。
    fail_rate : float
        返回 HTTP 500 的概率，取值 0–1。用来验证失败统计和错误样例。
    prompt_token_divisor : int
        输入 token 的估算除数：字符数 / 该值。默认 2，接近中文经验值。
    """

    tokens: int = 32
    delay_ms: float = 10.0
    fail_rate: float = 0.0
    prompt_token_divisor: int = 2


class MockHandler(BaseHTTPRequestHandler):
    """处理 /v1/chat/completions 的请求。

    类属性 server 由 ThreadingHTTPServer 在构造时注入，
    所以可以通过 self.server.mock_config 拿到配置。
    """

    # 覆盖父类方法，关掉默认的访问日志（每请求一行，压测时会把终端刷爆）。
    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        """只实现 `/metrics`，方便网关采集器在离线环境自测。

        真实 vLLM 的指标很多；这里只返回路由/采集用到的四个：
        使用率、在飞、排队。数值是静态的，不随 mock 请求变化——
        它只验证“采集链路能跑通”，不模拟真实负载。
        """
        if self.path.rstrip("/") != "/metrics":
            self.send_error(404, "only /metrics is supported")
            return

        body = (
            "# HELP vllm:gpu_cache_usage_perc KV cache 使用率\n"
            "# TYPE vllm:gpu_cache_usage_perc gauge\n"
            "vllm:gpu_cache_usage_perc 0.25\n"
            "# TYPE vllm:num_requests_running gauge\n"
            "vllm:num_requests_running 1.0\n"
            "# TYPE vllm:num_requests_waiting gauge\n"
            "vllm:num_requests_waiting 0.0\n"
        ).encode()

        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def do_POST(self) -> None:
        """只实现 POST；路径不对返回 404。"""
        if self.path.rstrip("/") != "/v1/chat/completions":
            self.send_error(404, "only /v1/chat/completions is supported")
            return

        # Content-Length 是 HTTP 头，告诉我们要读多少字节；
        # 不读够会留下半截请求，下一个请求解析会错位。
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"

        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self.send_error(400, "invalid json")
            return

        cfg: MockConfig = self.server.mock_config  # type: ignore[attr-defined]

        if cfg.fail_rate > 0 and random.random() < cfg.fail_rate:
            self.send_error(500, "mock failure")
            return

        messages = payload.get("messages") or []
        prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
        prompt_tokens = max(1, prompt_chars // cfg.prompt_token_divisor)
        model = payload.get("model") or "mock-model"
        stream = bool(payload.get("stream"))

        if stream:
            self._send_stream(model, prompt_tokens, cfg)
        else:
            self._send_full(model, prompt_tokens, cfg)

    def _send_stream(self, model: str, prompt_tokens: int, cfg: MockConfig) -> None:
        """按 SSE 协议逐块返回。

        参数
        ----
        model : str
            请求里的模型名，原样回显（压测器不校验，但真实服务会）。
        prompt_tokens : int
            估算的输入 token 数，放进最后的 usage。
        cfg : MockConfig
            token 数与间隔。
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        # Connection: keep-alive 让客户端复用连接，接近真实服务。
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        for i in range(cfg.tokens):
            chunk = {
                "id": "mock-1",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [
                    {"index": 0, "delta": {"content": f"t{i} "}, "finish_reason": None}
                ],
            }
            self._write_sse(chunk)
            # sleep 模拟解码耗时；真实引擎的 TPOT 由显存带宽和 batch 决定。
            if cfg.delay_ms > 0:
                time.sleep(cfg.delay_ms / 1000.0)

        # 结束块：choices 为空，只有 finish_reason，属于 OpenAI 规范的一部分。
        self._write_sse(
            {
                "id": "mock-1",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        )

        # usage 块：vLLM 在 stream_options.include_usage=true 时返回。
        self._write_sse(
            {
                "id": "mock-1",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": cfg.tokens,
                    "total_tokens": prompt_tokens + cfg.tokens,
                },
            }
        )

        # 结束标记必须单独一行，客户端据此停止读取。
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _write_sse(self, obj: dict) -> None:
        """把一条 JSON 写成 SSE 事件。"""
        line = "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"
        self.wfile.write(line.encode("utf-8"))
        self.wfile.flush()

    def _send_full(self, model: str, prompt_tokens: int, cfg: MockConfig) -> None:
        """非流式：一次性返回完整响应。"""
        # 模拟整体生成耗时：token 数 × 每 token 间隔。
        if cfg.delay_ms > 0:
            time.sleep(cfg.delay_ms * cfg.tokens / 1000.0)

        text = "".join(f"t{i} " for i in range(cfg.tokens))
        body = {
            "id": "mock-1",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": cfg.tokens,
                "total_tokens": prompt_tokens + cfg.tokens,
            },
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()


class MockServer(ThreadingHTTPServer):
    """带配置的 ThreadingHTTPServer。

    ThreadingHTTPServer 会为每个连接起一个线程；
    daemon_threads=True 让主进程退出时不被残留连接拖住（测试里很重要）。
    """

    # 与 GatewayServer 一致，避免压测并发建连时被默认 backlog=5 卡住。
    request_queue_size = 128

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], config: MockConfig) -> None:
        # 先保存配置，再调用父类构造：父类构造过程中可能已经能接收请求。
        self.mock_config = config
        super().__init__(address, MockHandler)


def create_server(
    host: str = "127.0.0.1",
    port: int = 0,
    config: MockConfig | None = None,
) -> tuple[MockServer, threading.Thread]:
    """创建并启动一个 mock 服务。

    参数
    ----
    host : str
        监听地址。测试用 127.0.0.1，避免暴露到局域网。
    port : int
        端口；0 表示让操作系统分配一个空闲端口（测试首选，避免端口冲突）。
    config : MockConfig | None
        行为配置；None 时用默认值。

    返回
    ----
    tuple[MockServer, threading.Thread]
        server 用于取实际端口和 shutdown()；thread 是后台服务线程。
    """
    server = MockServer((host, port), config or MockConfig())

    # serve_forever 是阻塞循环；放进 daemon 线程，主程序退出时自动结束。
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    return server, thread


def main(argv: list[str] | None = None) -> int:
    """命令行入口：起一个 mock 服务并一直运行。

    参数
    ----
    argv : list[str] | None
        参数列表；None 表示从 sys.argv 读取。

    返回
    ----
    int
        只有 Ctrl+C 或启动失败才返回；正常运行时不会走到返回语句。
    """
    parser = argparse.ArgumentParser(description="OpenAI 兼容的离线假推理服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port", type=int, default=8099, help="监听端口；0 表示自动分配"
    )
    parser.add_argument("--tokens", type=int, default=32, help="每次响应的 token 数")
    parser.add_argument(
        "--delay-ms", type=float, default=10.0, help="每 token 间隔（毫秒）"
    )
    parser.add_argument("--fail-rate", type=float, default=0.0, help="失败概率 0–1")
    args = parser.parse_args(argv)

    config = MockConfig(
        tokens=args.tokens, delay_ms=args.delay_ms, fail_rate=args.fail_rate
    )
    server, _ = create_server(args.host, args.port, config)
    host, port = server.server_address[:2]
    print(f"mock server listening on http://{host}:{port}/v1")
    print("Ctrl+C 停止")

    try:
        # 主线程阻塞在 serve_forever 的 join 上；KeyboardInterrupt 时收尾。
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        server.shutdown()
        server.server_close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
