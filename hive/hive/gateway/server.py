"""OpenAI 兼容的准入网关（MVP）。

请求路径
--------
    client  --POST /v1/chat/completions-->  GatewayHandler
                                              ├─ 解析 body / 优先级
                                              ├─ AdmissionController.try_admit
                                              ├─ 拒绝 → 429 + Retry-After
                                              └─ 放行 → 转发 vLLM，流式回传
                                                         └─ finally release(priority)

准入与排队的关系
----------------
    过载时最危险的是把请求全部收进来，让引擎/显存一起恶化。
    因此网关先做硬准入；`--queue` 打开后，未立即放行的普通请求会在网关内
    按 deadline 有限等待，赶不上 deadline 或客户端断开时仍快速拒绝。

边界
----
    - 支持可选副本注册表与前缀亲和路由；无注册表时退化为单上游转发；
    - 不做失败请求自动重试，避免把已经过载的上游重复放大；
    - 转发是逐行读写，适合 SSE；非流式也能工作，但会按行拆开写；
    - 客户端断开时，`wfile` 抛 BrokenPipe，`finally` 仍会 release。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math

# select / socket：排队阶段用 MSG_PEEK 探测客户端是否已断开。
import select
import socket
import threading
import time

# urllib：转发上游；用标准库避免引入第三方 HTTP 依赖。
import urllib.error
import urllib.request
from dataclasses import dataclass, field

# ThreadingHTTPServer：每连接一线程，才能同时处理多个流式请求。
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from hive.gateway.config import GatewayConfig, load_replicas, save_replicas
from hive.gateway.metrics_cache import MetricsCache
from hive.gateway.queue import QueueConfig, SchedulerService
from hive.kernel.admission import AdmissionConfig, AdmissionController
from hive.kernel.collector import CollectorConfig, ReplicaCollector
from hive.kernel.registry import ReplicaRegistry, ReplicaSpec
from hive.kernel.router import RouteRequest, choose_replica
from hive.kernel.scheduler import AdaptiveBatcher, BatchConfig

# 优先级映射与 scheduler.Priority 数值保持一致，避免网关与内核各有一套映射。
_PRIORITY_BY_NAME = {"interactive": 0, "normal": 1, "batch": 2}


def priority_from_header(value: str | None) -> int:
    """把 `X-Hive-Priority` 头转成内部优先级。

    参数
    ----
    value : str | None
        请求头原值；None/空串表示默认 normal。

    返回
    ----
    int
        0=interactive / 1=normal / 2=batch。

    失败行为
    --------
    无法识别的值抛 ValueError，由 handler 转成 400。
    不静默回落成 normal：调用方拼错优先级时，压测/线上数据会失真。
    """
    if value is None or not value.strip():
        return 1

    key = value.strip().lower()
    if key not in _PRIORITY_BY_NAME:
        raise ValueError(f"未知优先级：{value!r}（只允许 interactive/normal/batch）")
    return _PRIORITY_BY_NAME[key]


def deadline_ms_from_header(value: str | None) -> float | None:
    """把 `X-Hive-Deadline-Ms` 头转成相对 deadline（毫秒）。

    参数
    ----
    value : str | None
        请求头原值；None/空串表示用队列默认值。

    返回
    ----
    float | None
        非负毫秒数；None 表示没有显式 deadline。

    失败行为
    --------
    不是数字或为负数时抛 ValueError，由 handler 转成 400。
    """
    if value is None or not value.strip():
        return None

    try:
        deadline_ms = float(value)
    except ValueError as exc:
        raise ValueError(f"X-Hive-Deadline-Ms 不是数字：{value!r}") from exc

    if deadline_ms < 0:
        raise ValueError("X-Hive-Deadline-Ms 不能为负")
    return deadline_ms


def capability_from_payload(payload: dict[str, Any]) -> str:
    """从 OpenAI 请求体推断能力标签。

    参数
    ----
    payload : dict
        请求体；看 `tools` 和 `response_format`。

    返回
    ----
    str
        "tools" / "json" / "chat"。

    为什么这么分：
        副本的 capabilities 是部署时配的（例如只有 chat 的旧模型、
        支持 JSON 约束解码的 vLLM、支持工具调用的 adapter）。
        这里用最少的字段做硬过滤，不做模型能力推断。
    """
    if payload.get("tools"):
        return "tools"
    # response_format 只要显式出现（哪怕是空对象）就说明要 JSON；
    # 用 is not None 而不是真值判断，避免把 {} 误判成普通 chat。
    if payload.get("response_format") is not None:
        return "json"
    return "chat"


def prefix_hash_from_payload(payload: dict[str, Any]) -> str:
    """把 system 消息拼起来做哈希，作为前缀缓存的亲和键。

    参数
    ----
    payload : dict
        OpenAI 请求体。

    返回
    ----
    str
        sha1 十六进制；没有 system 消息时返回空串。

    为什么只 hash system：
        agent 的共享前缀主要是 system prompt + 工具说明；
        user 消息每个请求都不同，混进去会让前缀永远不命中。
    """
    messages = payload.get("messages") or []
    system_parts = [
        str(message.get("content") or "")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "system"
    ]
    if not system_parts:
        return ""
    return hashlib.sha1("\n".join(system_parts).encode("utf-8")).hexdigest()


def estimate_tokens(payload: dict[str, Any], default_max_tokens: int = 128) -> int:
    """粗略估算一次请求会占多少 token（输入 + 输出）。

    参数
    ----
    payload : dict
        OpenAI 兼容请求体，读取 `messages` 和 `max_tokens`。
    default_max_tokens : int
        请求体没写 `max_tokens` 时的默认输出长度。

    返回
    ----
    int
        估算 token 数，至少为 1。

    为什么用"字符数/2"：
        精确分词要加载 tokenizer（几百 MB），网关启动会变慢；
        M0 只需要一个保守的 KV 预估，字符数/2 对中文是合理近似。
        以后可以在网关里换成真实 tokenizer，接口不变。
    """
    messages = payload.get("messages") or []
    total_chars = 0
    for message in messages:
        if isinstance(message, dict):
            total_chars += len(str(message.get("content") or ""))

    try:
        max_tokens = int(payload.get("max_tokens") or default_max_tokens)
    except (TypeError, ValueError):
        max_tokens = default_max_tokens

    return max(1, total_chars // 2 + max(1, max_tokens))


@dataclass
class GatewayStats:
    """网关自己的计数器，供 `/metrics` 看板使用。

    这些数字和 vLLM 的指标互补：
        vLLM 告诉你"引擎里发生了什么"；
        这里告诉你"网关拦了多少、为什么拦"。
    """

    admitted: int = 0
    completed: int = 0
    failed: int = 0
    rejected: dict[str, int] = field(default_factory=dict)
    routed: dict[str, int] = field(default_factory=dict)
    route_failed: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def record_admitted(self) -> None:
        with self._lock:
            self.admitted += 1

    def record_completed(self) -> None:
        with self._lock:
            self.completed += 1

    def record_failed(self) -> None:
        with self._lock:
            self.failed += 1

    def record_rejected(self, reason: str) -> None:
        with self._lock:
            self.rejected[reason] = self.rejected.get(reason, 0) + 1

    def record_routed(self, replica: str) -> None:
        with self._lock:
            self.routed[replica] = self.routed.get(replica, 0) + 1

    def record_route_failed(self, reason: str) -> None:
        with self._lock:
            self.route_failed[reason] = self.route_failed.get(reason, 0) + 1

    def snapshot(self) -> dict[str, Any]:
        """返回一份拷贝，避免调用方在锁外改内部字典。"""
        with self._lock:
            return {
                "admitted": self.admitted,
                "completed": self.completed,
                "failed": self.failed,
                "rejected": dict(self.rejected),
                "routed": dict(self.routed),
                "route_failed": dict(self.route_failed),
            }


class GatewayHandler(BaseHTTPRequestHandler):
    """处理 `/v1/chat/completions`、`/metrics`、`/healthz`。

    类属性 `server` 由 ThreadingHTTPServer 注入；通过 `self.server`
    拿到 GatewayServer 上挂的 config / admission / metrics / stats。
    """

    # 关闭默认访问日志：压测时逐请求的日志会淹没终端。
    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        """健康检查 + 网关指标 + 副本列表。"""
        self._response_started = False
        path = self.path.split("?", 1)[0].rstrip("/") or "/"

        if path == "/admin/replicas":
            self._handle_admin_list()
            return

        if path == "/healthz":
            self._send_json(200, {"status": "ok"})
            return

        if path == "/metrics":
            self._send_metrics()
            return

        self.send_error(404, "only /healthz and /metrics are supported")

    def do_POST(self) -> None:
        """唯一业务入口：解析 → 准入/排队 → 转发。"""
        # 每个请求重置：用于判断"响应头是否已经发出去"，
        # 避免流到一半出错时再发一个 502 把响应写坏。
        self._response_started = False

        if self.path.rstrip("/") == "/admin/replicas":
            self._handle_admin_register()
            return

        if self.path.rstrip("/") != "/v1/chat/completions":
            self.send_error(404, "only /v1/chat/completions is supported")
            return

        payload = self._read_json()
        if payload is None:
            return

        try:
            priority = priority_from_header(self.headers.get("X-Hive-Priority"))
        except ValueError as exc:
            self._send_json(
                400, {"error": {"type": "invalid_priority", "message": str(exc)}}
            )
            return

        try:
            deadline_ms = deadline_ms_from_header(
                self.headers.get("X-Hive-Deadline-Ms")
            )
        except ValueError as exc:
            self._send_json(
                400, {"error": {"type": "invalid_deadline", "message": str(exc)}}
            )
            return

        config = self.server.gateway_config
        estimate = estimate_tokens(payload, config.default_max_tokens)

        if self.server.replica_registry is not None:
            self._handle_routed(payload, priority, deadline_ms, estimate)
        elif self.server.scheduler is not None:
            self._handle_queued(payload, priority, deadline_ms, estimate)
        else:
            self._handle_direct(payload, priority, estimate)

    def _handle_routed(
        self,
        payload: dict[str, Any],
        priority: int,
        deadline_ms: float | None,
        estimate: int,
    ) -> None:
        """多副本：先路由，再准入/排队，最后转发到选中副本。"""
        route = RouteRequest(
            capability=capability_from_payload(payload),
            est_tokens=estimate,
            prefix_hash=prefix_hash_from_payload(payload),
            priority=priority,
            # OpenAI 请求里的 model 是硬约束：不同副本可能服务不同模型/LoRA。
            # 空串表示调用方没指定，路由器不做模型过滤。
            model=str(payload.get("model") or ""),
        )
        snapshot = self.server.replica_registry.snapshot()
        decision = choose_replica(
            route,
            snapshot,
            self.server.gateway_config.router_config,
        )

        if decision.replica is None:
            self.server.stats.record_route_failed(decision.reason)
            self._send_json(
                503,
                {"error": {"type": "no_replica", "reason": decision.reason}},
            )
            return

        self.server.stats.record_routed(decision.replica)
        spec = self.server.replica_registry.get(decision.replica)
        replica = next(item for item in snapshot if item.name == decision.replica)

        if self.server.scheduler is not None:
            # 队列版：把副本名带进请求，调度线程用该副本的 KV 做准入。
            self._handle_queued(
                payload,
                priority,
                deadline_ms,
                estimate,
                replica_name=decision.replica,
                base_url=spec.base_url,
                prefix_hash=route.prefix_hash,
            )
            return

        admission = self.server.admission.try_admit(
            est_tokens=estimate,
            free_kv_blocks=replica.free_kv_blocks,
            priority=priority,
        )
        if not admission.allowed:
            self.server.stats.record_rejected(admission.reason)
            self._send_reject(admission)
            return

        self._run_forward(
            payload,
            priority,
            base_url=spec.base_url,
            replica_name=decision.replica,
            prefix_hash=route.prefix_hash,
        )

    def do_DELETE(self) -> None:
        """删除一个运行时注册的副本。"""
        self._response_started = False
        path = self.path.split("?", 1)[0].rstrip("/")
        prefix = "/admin/replicas/"
        if not path.startswith(prefix):
            self.send_error(404, "only /admin/replicas/<name> is supported")
            return

        if not self._admin_allowed():
            self._send_json(403, {"error": "admin endpoints are localhost-only"})
            return

        if self.server.replica_registry is None:
            self._send_json(503, {"error": "multi-upstream mode is not enabled"})
            return

        name = path[len(prefix) :]
        try:
            self.server.replica_registry.unregister(name)
        except KeyError:
            self._send_json(404, {"error": f"replica not found: {name}"})
            return

        try:
            self.server.persist_replicas()
        except OSError as exc:
            self._send_json(500, {"error": f"persist failed: {exc}"})
            return

        self._send_json(200, {"deleted": name})

    def _admin_allowed(self) -> bool:
        """管理接口只允许本机访问，避免暴露到局域网后被随意改路由。"""
        return self.client_address[0] in ("127.0.0.1", "::1")

    def _handle_admin_list(self) -> None:
        """返回当前副本快照（静态配置 + 动态观测）。"""
        if not self._admin_allowed():
            self._send_json(403, {"error": "admin endpoints are localhost-only"})
            return
        if self.server.replica_registry is None:
            self._send_json(503, {"error": "multi-upstream mode is not enabled"})
            return

        replicas = []
        for replica in self.server.replica_registry.snapshot():
            spec = self.server.replica_registry.get(replica.name)
            replicas.append(
                {
                    "name": replica.name,
                    "base_url": spec.base_url,
                    "capabilities": sorted(replica.capabilities),
                    "cost_per_token": spec.cost_per_token,
                    "total_kv_blocks": spec.total_kv_blocks,
                    "free_kv_blocks": replica.free_kv_blocks,
                    "inflight": replica.inflight,
                    "queue_depth": replica.queue_depth,
                    "healthy": replica.healthy,
                }
            )

        self._send_json(200, {"replicas": replicas})

    def _handle_admin_register(self) -> None:
        """运行时注册一个副本；默认视为健康（管理员明确知道它已启动）。"""
        if not self._admin_allowed():
            self._send_json(403, {"error": "admin endpoints are localhost-only"})
            return
        if self.server.replica_registry is None:
            self._send_json(503, {"error": "multi-upstream mode is not enabled"})
            return

        payload = self._read_json()
        if payload is None:
            return

        try:
            spec = ReplicaSpec(
                name=str(payload["name"]),
                base_url=str(payload["base_url"]),
                metrics_url=str(payload.get("metrics_url") or ""),
                capabilities=frozenset(
                    str(item) for item in (payload.get("capabilities") or [])
                ),
                models=frozenset(str(item) for item in (payload.get("models") or [])),
                cost_per_token=float(payload.get("cost_per_token") or 0.0),
                total_kv_blocks=int(payload.get("total_kv_blocks") or 0),
            )
            healthy = bool(payload.get("healthy", True))
            self.server.replica_registry.register(spec, healthy=healthy)
        except (KeyError, TypeError, ValueError) as exc:
            self._send_json(
                400,
                {"error": {"type": "invalid_replica", "message": str(exc)}},
            )
            return

        try:
            self.server.persist_replicas()
        except OSError as exc:
            self._send_json(500, {"error": f"persist failed: {exc}"})
            return

        self._send_json(200, {"registered": spec.name})

    def _handle_direct(
        self, payload: dict[str, Any], priority: int, estimate: int
    ) -> None:
        """MVP 语义：准入不过就 429，不排队。"""
        free_blocks = self.server.metrics.free_kv_blocks()

        decision = self.server.admission.try_admit(
            est_tokens=estimate,
            free_kv_blocks=free_blocks,
            priority=priority,
        )
        if not decision.allowed:
            self.server.stats.record_rejected(decision.reason)
            self._send_reject(decision)
            return

        self._run_forward(payload, priority)

    def _handle_queued(
        self,
        payload: dict[str, Any],
        priority: int,
        deadline_ms: float | None,
        estimate: int,
        *,
        replica_name: str = "",
        base_url: str | None = None,
        prefix_hash: str = "",
    ) -> None:
        """队列语义：先排队，能赶上 deadline 就等，赶不上才拒。"""
        queued = self.server.scheduler.submit(
            payload,
            priority=priority,
            deadline_ms=deadline_ms,
            est_tokens=estimate,
            replica_name=replica_name,
        )

        # 多等 2 秒：正常情况下调度线程会在 deadline 前给结果；
        # 这里只是兜住"调度线程卡死"的极端情况，避免 HTTP 线程永久挂住。
        budget_ms = (
            deadline_ms
            if deadline_ms is not None
            else self.server.gateway_config.queue_max_wait_ms
        )
        deadline = time.monotonic() + budget_ms / 1000.0 + 2.0
        outcome = queued.wait(0)

        # 排队阶段不写 socket，无法靠 BrokenPipe 感知断开；
        # 每 100ms 醒一次，用 select + MSG_PEEK 看一眼客户端还在不在。
        while outcome.reason == "timeout":
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                outcome = self.server.scheduler.cancel(queued)
                break

            outcome = queued.wait(timeout_s=min(0.1, remaining))
            if outcome.reason != "timeout":
                break

            if self._client_disconnected():
                outcome = self.server.scheduler.cancel(queued)
                # 竞态：cancel 时调度线程可能刚好放行了它，名额已经扣掉。
                # 这时不能再转发（客户端已经走了），必须立即归还名额。
                if outcome.allowed:
                    self.server.admission.release(priority)
                self.server.stats.record_rejected("client_disconnected")
                return

        if not outcome.allowed:
            self.server.stats.record_rejected(outcome.reason)
            self._send_reject(outcome)
            return

        self._run_forward(
            payload,
            priority,
            base_url=base_url,
            replica_name=replica_name,
            prefix_hash=prefix_hash,
        )

    def _client_disconnected(self) -> bool:
        """排队阶段检测客户端是否已关闭连接。

        为什么只在排队阶段用：
            转发阶段往 `wfile` 写，客户端断开会直接抛 BrokenPipe，
            不需要额外探测；排队阶段不写 socket，只能主动查。

        实现
        ----
            select 判断 socket 是否可读；再用 MSG_PEEK 看一眼：
            返回 b"" 表示对端已关闭（FIN），且不会消费任何请求数据。
        """
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            # MSG_PEEK 只读不消费：客户端发来多余数据时这里返回非空，不会误判为断开。
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            # socket 已关闭/被替换：按"断开"处理，避免请求继续占队列。
            return True

    def _run_forward(
        self,
        payload: dict[str, Any],
        priority: int,
        base_url: str | None = None,
        *,
        replica_name: str = "",
        prefix_hash: str = "",
    ) -> None:
        """真正转发，并保证归还准入名额。

        参数
        ----
        payload : dict
            OpenAI 兼容请求体。
        priority : int
            准入时使用的优先级，release 必须配对同一个值。
        base_url : str | None
            选中的副本地址；None 时用单上游配置。
        replica_name : str
            选中的副本名；空串表示单上游模式，不需要记录前缀亲和。
        prefix_hash : str
            system prompt 的 sha1；成功转发后记到该副本，供下次路由打分。
        """
        self.server.stats.record_admitted()
        ok = False
        try:
            self._forward(payload, base_url=base_url)
            ok = True
        except (BrokenPipeError, ConnectionResetError):
            # 客户端已断开：with 会自动关闭上游连接，这里只记失败。
            pass
        except Exception as exc:  # noqa: BLE001 —— 网关必须兜住，不能把服务线程带崩
            self._send_json(
                502,
                {
                    "error": {
                        "type": "upstream_error",
                        "message": f"{type(exc).__name__}: {exc}",
                    }
                },
            )
        finally:
            # 只有成功转发才记录前缀亲和：失败请求可能根本没到模型，
            # 记下来会让下一次路由误以为该副本缓存了这个前缀。
            if ok and replica_name and prefix_hash:
                registry = self.server.replica_registry
                if registry is not None:
                    registry.record_prefix(replica_name, prefix_hash)
            # 无论成功、失败还是客户端断开，都必须归还名额。
            self.server.admission.release(priority)
            if ok:
                self.server.stats.record_completed()
            else:
                self.server.stats.record_failed()

    # ── 请求解析 ──────────────────────────────────────────────────────

    def _read_json(self) -> dict[str, Any] | None:
        """读并解析请求体；失败时已经回了 400，返回 None。"""
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw:
            self._send_json(
                400, {"error": {"type": "invalid_json", "message": "空请求体"}}
            )
            return None

        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(
                400, {"error": {"type": "invalid_json", "message": str(exc)}}
            )
            return None

        if not isinstance(payload, dict):
            self._send_json(
                400, {"error": {"type": "invalid_json", "message": "顶层必须是对象"}}
            )
            return None

        return payload

    # ── 响应 ──────────────────────────────────────────────────────────

    def _send_json(
        self,
        status: int,
        obj: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        """发一个 JSON 响应；如果响应头已经发出去则直接放弃。"""
        if getattr(self, "_response_started", False):
            return

        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self._response_started = True

        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_reject(self, decision: Any) -> None:
        """把准入/排队拒绝转成 429（内部原因用 503）+ Retry-After。"""
        retry_ms = max(1, int(decision.retry_after_ms))
        retry_s = max(1, math.ceil(retry_ms / 1000.0))
        # 取消/超时/停机不是"过载"，返回 503 比 429 更准确；
        # 调用方对 503 的处理通常是"换实例/稍后重试"，对 429 是"降速"。
        status = (
            503 if decision.reason in ("shutting_down", "cancelled", "timeout") else 429
        )
        self._send_json(
            status,
            {
                "error": {
                    "type": "hive_rejected",
                    "reason": decision.reason,
                    "retry_after_ms": retry_ms,
                }
            },
            extra_headers={"Retry-After": str(retry_s)},
        )

    def _send_text(self, status: int, text: str) -> None:
        """发纯文本响应（用于 `/metrics`）。"""
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self._response_started = True
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_metrics(self) -> None:
        """输出网关自己的 Prometheus 文本。

        只暴露"网关决策"相关的指标；引擎指标请直接看 vLLM 的 `/metrics`。
        """
        stats = self.server.stats.snapshot()
        metrics = self.server.metrics.snapshot()

        lines = [
            "# HELP hive_inflight 当前在途请求数",
            "# TYPE hive_inflight gauge",
            f"hive_inflight {self.server.admission.inflight}",
            "# HELP hive_admitted_total 累计放行请求数",
            "# TYPE hive_admitted_total counter",
            f"hive_admitted_total {stats['admitted']}",
            "# HELP hive_completed_total 累计成功完成请求数",
            "# TYPE hive_completed_total counter",
            f"hive_completed_total {stats['completed']}",
            "# HELP hive_failed_total 累计失败请求数",
            "# TYPE hive_failed_total counter",
            f"hive_failed_total {stats['failed']}",
            "# HELP hive_kv_free_blocks 最近一次换算的空闲 KV 块数",
            "# TYPE hive_kv_free_blocks gauge",
            f"hive_kv_free_blocks {metrics['free_kv_blocks']}",
        ]

        for reason, count in sorted(stats["rejected"].items()):
            lines.append(f'hive_rejected_total{{reason="{reason}"}} {count}')

        if self.server.replica_registry is not None:
            for replica in self.server.replica_registry.snapshot():
                labels = f'{{replica="{replica.name}"}}'
                lines += [
                    f"hive_replica_free_kv_blocks{labels} {replica.free_kv_blocks}",
                    f"hive_replica_inflight{labels} {replica.inflight}",
                    f"hive_replica_healthy{labels} {1 if replica.healthy else 0}",
                ]
            for name, count in sorted(stats["routed"].items()):
                lines.append(f'hive_routed_total{{replica="{name}"}} {count}')
            for reason, count in sorted(stats["route_failed"].items()):
                lines.append(f'hive_route_failed_total{{reason="{reason}"}} {count}')

        if self.server.scheduler is not None:
            queue_stats = self.server.scheduler.snapshot()
            lines += [
                "# HELP hive_queue_depth 网关内排队请求数",
                "# TYPE hive_queue_depth gauge",
                f"hive_queue_depth {queue_stats['queue_depth']}",
                "# HELP hive_queue_admitted_total 队列累计放行数",
                "# TYPE hive_queue_admitted_total counter",
                f"hive_queue_admitted_total {queue_stats['admitted']}",
                "# HELP hive_queue_wait_ms_max 队列等待时间最大值",
                "# TYPE hive_queue_wait_ms_max gauge",
                f"hive_queue_wait_ms_max {queue_stats['wait_ms_max']:.1f}",
                "# HELP hive_queue_wait_ms_avg 队列等待时间平均值",
                "# TYPE hive_queue_wait_ms_avg gauge",
                f"hive_queue_wait_ms_avg {queue_stats['wait_ms_avg']:.1f}",
            ]
            for reason, count in sorted(queue_stats["rejected"].items()):
                lines.append(f'hive_queue_rejected_total{{reason="{reason}"}} {count}')

        for error in metrics.get("errors") or []:
            # 错误只保留最后一条，防止 /metrics 被长错误淹没。
            lines.append(f"# hive_metrics_error {error}")

        self._send_text(200, "\n".join(lines) + "\n")

    # ── 转发 ──────────────────────────────────────────────────────────

    def _forward(self, payload: dict[str, Any], base_url: str | None = None) -> None:
        """把请求原样转发给上游，并把响应（含 SSE）逐行写回。

        参数
        ----
        payload : dict
            OpenAI 兼容请求体。
        base_url : str | None
            选中的副本地址；None 时回落到单上游配置。
        """
        config = self.server.gateway_config
        target = base_url or config.upstream_base_url
        url = f"{target.rstrip('/')}/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {config.api_key}",
            },
        )

        headers_sent = False
        try:
            with urllib.request.urlopen(
                request, timeout=config.upstream_timeout_s
            ) as upstream:
                self.send_response(upstream.status)

                # 透传上游头，但去掉会与"逐行写 + close"冲突的三个。
                for key, value in upstream.headers.items():
                    if key.lower() in (
                        "content-length",
                        "transfer-encoding",
                        "connection",
                    ):
                        continue
                    self.send_header(key, value)
                self.send_header("Connection", "close")
                self.end_headers()
                self._response_started = True
                headers_sent = True

                # 非流式：按 Content-Length 读满就结束。
                # 不这么写会一直 readline() 等 EOF，而 vLLM/mock 可能保持
                # keep-alive，最后只能等满 upstream_timeout，表现为"请求卡住"。
                if not payload.get("stream"):
                    content_length = upstream.headers.get("Content-Length")
                    if content_length:
                        body = upstream.read(int(content_length))
                        self.wfile.write(body)
                        self.wfile.flush()
                        return

                while True:
                    chunk = upstream.readline()
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    # SSE 的结束标记：看到 [DONE] 就主动收尾，不等上游关连接。
                    if chunk.strip() == b"data: [DONE]":
                        break

        except urllib.error.HTTPError as exc:
            # 上游 4xx/5xx：如果还没发响应头，映射成 502；否则只能中断。
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            if not headers_sent:
                self._send_json(
                    502,
                    {
                        "error": {
                            "type": "upstream_http_error",
                            "status": exc.code,
                            "message": detail,
                        }
                    },
                )
            else:
                raise


class GatewayServer(ThreadingHTTPServer):
    """带配置的 ThreadingHTTPServer。

    daemon_threads=True 让主进程退出时不被残留连接拖住；
    allow_reuse_address=True 让测试/重启时不用等 TIME_WAIT。
    """

    daemon_threads = True
    allow_reuse_address = True
    # 标准库默认 backlog=5，多智能体并发建连时容易触发 SYN 重传；提高到 128。
    request_queue_size = 128

    def __init__(
        self,
        address: tuple[str, int],
        config: GatewayConfig,
        admission: AdmissionController | None = None,
        metrics: MetricsCache | None = None,
    ) -> None:
        # 先保存依赖，再调用父类构造：父类构造后可能已经能接请求。
        self.gateway_config = config
        self.replicas_file = config.replicas_file
        self.admission = admission or AdmissionController(AdmissionConfig())
        self.metrics = metrics or MetricsCache(
            config.metrics_url,
            total_kv_blocks=self.admission.config.total_kv_blocks,
            ttl_ms=config.metrics_ttl_ms,
            fallback_free_kv_blocks=config.fallback_free_kv_blocks,
        )
        self.stats = GatewayStats()

        # 多副本：静态配置 → 注册表 → 后台采集。没有 replicas 时保持单上游。
        self.replica_registry: ReplicaRegistry | None = None
        self.replica_collector: ReplicaCollector | None = None
        if config.replicas or config.enable_multi_upstream:
            self.replica_registry = ReplicaRegistry(list(config.replicas))
        if self.replica_registry is not None and config.enable_replica_collector:
            self.replica_collector = ReplicaCollector(
                self.replica_registry,
                CollectorConfig(
                    interval_s=config.replica_metrics_interval_s,
                    failure_threshold=config.replica_failure_threshold,
                ),
            )

        # 队列版是可选的：False 时保持 MVP 的“直接 429”语义，
        # 这样已有的行为/测试不用改；True 时再启动调度线程。
        self.scheduler: SchedulerService | None = None
        if config.enable_queue:
            batch_config = BatchConfig(
                min_wait_ms=0.0,
                max_wait_ms=50.0,
                max_batch_size=self.admission.config.max_inflight,
                max_batch_tokens=8192,
            )
            batch_config.validate()
            batch_config.validate_against_inflight(self.admission.config.max_inflight)
            self.scheduler = SchedulerService(
                AdaptiveBatcher(batch_config),
                self.admission,
                QueueConfig(
                    max_wait_ms=config.queue_max_wait_ms,
                    estimated_service_s=config.queue_estimated_service_s,
                    dispatch_interval_ms=config.queue_dispatch_interval_ms,
                    max_queue_depth=config.queue_max_depth,
                ),
                free_kv_provider=self.metrics.free_kv_blocks,
                replica_free_kv_provider=(
                    self.replica_free_kv_blocks if self.replica_registry else None
                ),
            )

        super().__init__(address, GatewayHandler)

    def persist_replicas(self) -> None:
        """把当前注册表写回 `replicas_file`；没配置路径时什么都不做。

        失败行为
        --------
        磁盘/权限错误抛 OSError，由 admin handler 转成 500。
        注意：写回发生在注册/删除**之后**，写失败时内存状态已经变了；
        对本地管理接口来说，这比"先写文件再改内存"更容易实现，
        调用方可以根据 500 决定重试或回滚。
        """
        if not self.replicas_file or self.replica_registry is None:
            return

        specs = [
            self.replica_registry.get(name) for name in self.replica_registry.names()
        ]
        save_replicas(self.replicas_file, specs)

    def replica_free_kv_blocks(self, name: str) -> int:
        """按副本名取空闲 KV 块；未知副本返回 0（最保守，宁可拒绝）。"""
        if self.replica_registry is None:
            return self.metrics.free_kv_blocks()

        for replica in self.replica_registry.snapshot():
            if replica.name == name:
                return replica.free_kv_blocks
        return 0

    def server_close(self) -> None:
        """先停调度/采样线程，再关 socket。"""
        if self.scheduler is not None:
            self.scheduler.stop()
        if self.replica_collector is not None:
            self.replica_collector.stop()
        self.metrics.stop()
        super().server_close()


def create_gateway_server(
    host: str = "127.0.0.1",
    port: int = 0,
    config: GatewayConfig | None = None,
    admission: AdmissionController | None = None,
    metrics: MetricsCache | None = None,
) -> tuple[GatewayServer, threading.Thread]:
    """创建并启动网关；port=0 时由系统分配端口（测试首选）。"""
    gateway_config = config or GatewayConfig()
    gateway_config.validate()

    server = GatewayServer((host, port), gateway_config, admission, metrics)
    server.metrics.start()
    if server.replica_collector is not None:
        server.replica_collector.start()
    if server.scheduler is not None:
        server.scheduler.start()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    return server, thread


def main(argv: list[str] | None = None) -> int:
    """命令行入口：起一个准入网关并一直运行。"""
    parser = argparse.ArgumentParser(description="Hive 准入网关（OpenAI 兼容）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--upstream-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--upstream-timeout", type=float, default=120.0)
    parser.add_argument("--metrics-url", default="", help="vLLM /metrics 地址")
    parser.add_argument("--metrics-ttl-ms", type=int, default=200)
    parser.add_argument("--max-inflight", type=int, default=12)
    parser.add_argument("--min-free-kv-blocks", type=int, default=299)
    parser.add_argument("--total-kv-blocks", type=int, default=2987)
    parser.add_argument("--max-inflight-interactive", type=int, default=0)
    parser.add_argument("--max-inflight-batch", type=int, default=0)
    parser.add_argument("--rate-per-s", type=float, default=32.0)
    parser.add_argument("--burst", type=float, default=64.0)
    parser.add_argument(
        "--queue", action="store_true", help="启用网关内排队（默认直接 429）"
    )
    parser.add_argument("--queue-max-wait-ms", type=float, default=30000.0)
    parser.add_argument("--queue-estimated-service-s", type=float, default=12.0)
    parser.add_argument("--queue-dispatch-interval-ms", type=float, default=5.0)
    parser.add_argument("--queue-max-depth", type=int, default=256)
    parser.add_argument("--replicas-json", help="副本列表 JSON；提供后启用多上游路由")
    parser.add_argument(
        "--multi-upstream",
        action="store_true",
        help="启用多上游（可从 /admin/replicas 动态注册）",
    )
    parser.add_argument("--replica-metrics-interval-s", type=float, default=0.5)
    parser.add_argument("--replica-failure-threshold", type=int, default=3)
    args = parser.parse_args(argv)

    replicas = load_replicas(args.replicas_json) if args.replicas_json else ()

    admission = AdmissionController(
        AdmissionConfig(
            max_inflight=args.max_inflight,
            max_inflight_interactive=args.max_inflight_interactive,
            max_inflight_batch=args.max_inflight_batch,
            min_free_kv_blocks=args.min_free_kv_blocks,
            total_kv_blocks=args.total_kv_blocks,
            rate_per_s=args.rate_per_s,
            burst=args.burst,
        )
    )
    config = GatewayConfig(
        upstream_base_url=args.upstream_base_url,
        api_key=args.api_key,
        upstream_timeout_s=args.upstream_timeout,
        metrics_url=args.metrics_url,
        metrics_ttl_ms=args.metrics_ttl_ms,
        enable_queue=args.queue,
        queue_max_wait_ms=args.queue_max_wait_ms,
        queue_estimated_service_s=args.queue_estimated_service_s,
        queue_dispatch_interval_ms=args.queue_dispatch_interval_ms,
        queue_max_depth=args.queue_max_depth,
        replicas=replicas,
        replica_metrics_interval_s=args.replica_metrics_interval_s,
        replica_failure_threshold=args.replica_failure_threshold,
        enable_multi_upstream=args.multi_upstream or bool(replicas),
        replicas_file=args.replicas_json or "",
    )

    server, _ = create_gateway_server(args.host, args.port, config, admission)
    host, port = server.server_address[:2]
    print(f"hive gateway listening on http://{host}:{port}")
    if replicas:
        print(
            f"replicas: {len(replicas)} ({', '.join(spec.name for spec in replicas)})"
        )
    else:
        print(f"upstream: {config.upstream_base_url}")
    print(f"queue: {'on' if config.enable_queue else 'off'}")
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
