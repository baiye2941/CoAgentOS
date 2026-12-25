"""LLM 包装层：统一经过 AIOS 内核 /query，提供 ContextVar 并发隔离、流式输出、超时、JSON 校验重试与遥测钩子。"""

import atexit
import contextlib
import contextvars
import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from functools import lru_cache
from typing import Any

import requests
from cerebrum.config.config_manager import config
from cerebrum.llm.apis import LLMQuery

KERNEL = (
    os.environ.get("CEREBRUM_KERNEL_URL")
    or config.get_kernel_url()
    or "http://localhost:8000"
)
_sem = threading.BoundedSemaphore(max(1, int(os.getenv("SD_MAX_PARALLEL", "4"))))
MODEL_NAME = os.getenv("LLM_MODEL", "")
# 与 Studio 默认保持一致：默认开启非思考软开关（Qwen3.5 系列会自动跳过 /no_think）。
NO_THINK = os.getenv("SD_NO_THINK", "1") == "1"
# 默认关闭 guided decoding：T4 实测提示词模板 + pydantic 重试快约 6 倍
STRICT_JSON = os.getenv("SD_STRICT_JSON", "0") == "1"
# 默认走共享连接池直连 HTTP /query（支持每调用超时、stream=True 与中断取消）；
# 置 SD_USE_SDK=1 可切换至 Cerebrum 官方 send_request()（trade-off：无独立超时参数与流式分片）。
USE_SDK = os.getenv("SD_USE_SDK", "0") == "1"

_RUNTIME_CFG: dict[str, Any] = {}
_RUNTIME_CTX: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "sysdoctor_llm_runtime_cfg",
    default=None,
)
_CHAT_JSON_OVERRIDE: contextvars.ContextVar[Callable[..., Any] | None] = (
    contextvars.ContextVar(
        "sysdoctor_llm_chat_json_override",
        default=None,
    )
)
_TELEMETRY_HOOK: contextvars.ContextVar[Callable[[dict], None] | None] = (
    contextvars.ContextVar(
        "sysdoctor_llm_telemetry",
        default=None,
    )
)
# 线程局部保存最近一次后端返回的真实 usage（含 cached_tokens），保持 _post() 返回 str 兼容。
_LAST_USAGE = threading.local()

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>(.*)$", re.DOTALL)
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
_HTTP_POOL_LOCK = threading.Lock()
_HTTP_SESSION: requests.Session | None = None
_QWEN35_RE = re.compile(r"qwen3[._-]?5", re.IGNORECASE)


def _is_qwen35(model_name: str) -> bool:
    return bool(_QWEN35_RE.search(model_name or ""))


def get_runtime_config() -> dict[str, Any]:
    """返回当前 ContextVar 覆盖后的有效 LLM 运行时配置。"""
    ctx = _RUNTIME_CTX.get() or {}
    return {
        "kernel_url": str(ctx.get("kernel_url", KERNEL)).strip().rstrip("/"),
        "model_name": str(ctx.get("model_name", MODEL_NAME)).strip(),
        "no_think": bool(ctx.get("no_think", NO_THINK)),
        "strict_json": bool(ctx.get("strict_json", STRICT_JSON)),
        "use_sdk": bool(ctx.get("use_sdk", USE_SDK)),
        "sem": ctx.get("sem", _sem),
    }


@contextlib.contextmanager
def runtime_config(
    *,
    kernel_url: str | None = None,
    model_name: str | None = None,
    no_think: bool | None = None,
    strict_json: bool | None = None,
    use_sdk: bool | None = None,
    max_parallel: int | None = None,
) -> Iterator[dict[str, Any]]:
    """在当前执行上下文（含 copy_context 子线程）内隔离覆写 LLM 运行时配置。

    不修改模块级全局变量，避免并发会话/探针互相串扰。
    """
    merged = dict(_RUNTIME_CTX.get() or {})
    if kernel_url is not None and kernel_url.strip():
        merged["kernel_url"] = kernel_url.strip().rstrip("/")
    if model_name is not None:
        merged["model_name"] = model_name.strip()
    if no_think is not None:
        merged["no_think"] = bool(no_think)
    if strict_json is not None:
        merged["strict_json"] = bool(strict_json)
    if use_sdk is not None:
        merged["use_sdk"] = bool(use_sdk)
    if max_parallel is not None and int(max_parallel) >= 1:
        merged["sem"] = threading.BoundedSemaphore(int(max_parallel))
    token = _RUNTIME_CTX.set(merged)
    try:
        yield get_runtime_config()
    finally:
        _RUNTIME_CTX.reset(token)


@contextlib.contextmanager
def chat_json_context(fn: Callable[..., Any] | None) -> Iterator[None]:
    """在当前上下文内注入自定义 chat_json 实现（如离线回放模拟器），替代全局 monkeypatch。"""
    token = _CHAT_JSON_OVERRIDE.set(fn)
    try:
        yield
    finally:
        _CHAT_JSON_OVERRIDE.reset(token)


def configure(
    *,
    kernel_url: str | None = None,
    model_name: str | None = None,
    no_think: bool | None = None,
    strict_json: bool | None = None,
    max_parallel: int | None = None,
) -> dict:
    """动态更新模块级 LLM 默认参数，不破坏已有环境变量默认值。"""
    global KERNEL, MODEL_NAME, NO_THINK, STRICT_JSON, _sem
    if kernel_url is not None and kernel_url.strip():
        KERNEL = kernel_url.strip().rstrip("/")
        _RUNTIME_CFG["kernel_url"] = KERNEL
    if model_name is not None:
        MODEL_NAME = model_name.strip()
        _RUNTIME_CFG["model_name"] = MODEL_NAME
    if no_think is not None:
        NO_THINK = bool(no_think)
        _RUNTIME_CFG["no_think"] = NO_THINK
    if strict_json is not None:
        STRICT_JSON = bool(strict_json)
        _RUNTIME_CFG["strict_json"] = STRICT_JSON
    if max_parallel is not None and int(max_parallel) >= 1:
        _sem = threading.BoundedSemaphore(int(max_parallel))
        _RUNTIME_CFG["max_parallel"] = int(max_parallel)
    return {
        "kernel_url": KERNEL,
        "model_name": MODEL_NAME,
        "no_think": NO_THINK,
        "strict_json": STRICT_JSON,
    }


def set_telemetry_hook(hook: Callable[[dict], None] | None) -> contextvars.Token:
    return _TELEMETRY_HOOK.set(hook)


def reset_telemetry_hook(token: contextvars.Token) -> None:
    _TELEMETRY_HOOK.reset(token)


def _emit_telemetry(ev: str, **payload) -> None:
    hook = _TELEMETRY_HOOK.get()
    if hook is None:
        return
    try:
        hook({"ev": ev, "ts": time.time(), **payload})
    except Exception:
        pass


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return max(1, int(ascii_chars / 4 + non_ascii * 0.75))


def _prefix_hash(system: str) -> str:
    return hashlib.sha1(system.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _http() -> requests.Session:
    """返回进程级共享的线程安全 HTTP keep-alive 连接池。

    相比 threading.local()，避免短期工作线程退出后遗留未关闭的 Session 与 TCP 冷启动抖动。
    """
    global _HTTP_SESSION
    session = _HTTP_SESSION
    if session is None:
        with _HTTP_POOL_LOCK:
            if _HTTP_SESSION is None:
                sess = requests.Session()
                adapter = requests.adapters.HTTPAdapter(
                    pool_connections=16,
                    pool_maxsize=16,
                    max_retries=0,
                )
                sess.mount("http://", adapter)
                sess.mount("https://", adapter)
                _HTTP_SESSION = sess
            session = _HTTP_SESSION
    return session


def close_http_pool() -> None:
    """安全关闭共享 HTTP 连接池（进程退出或测试收尾时调用）。"""
    global _HTTP_SESSION
    with _HTTP_POOL_LOCK:
        sess = _HTTP_SESSION
        _HTTP_SESSION = None
    if sess is not None:
        try:
            sess.close()
        except Exception:
            pass


atexit.register(close_http_pool)


@lru_cache(maxsize=64)
def _contract_template(model_cls) -> str:
    return json.dumps(
        _schema_template(
            model_cls.model_json_schema(),
            omit=getattr(model_cls, "PROMPT_OMIT", frozenset()),
        ),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _schema_template(
    schema: dict,
    defs: dict | None = None,
    depth: int = 0,
    omit: frozenset[str] = frozenset(),
) -> object:
    if depth > 8:
        return "..."
    defs = schema.get("$defs", defs or {})
    if "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        return _schema_template(defs.get(name, {}), defs, depth + 1, omit)
    if "anyOf" in schema:
        if any(item.get("type") == "null" for item in schema["anyOf"]):
            return None
        return _schema_template(schema["anyOf"][0], defs, depth + 1, omit)
    if "enum" in schema:
        return schema["enum"][0]

    pattern = schema.get("pattern", "")
    if pattern.startswith("^rc"):
        return "rc1"
    if "resource|disk|network|log" in pattern:
        return "t_disk#0"

    kind = schema.get("type")
    if kind == "object":
        return {
            key: _schema_template(value, defs, depth + 1, omit)
            for key, value in (schema.get("properties") or {}).items()
            if key not in omit
        }
    if kind == "array":
        return [_schema_template(schema.get("items") or {}, defs, depth + 1, omit)]
    if kind == "integer":
        return 0
    if kind == "number":
        return 0.0
    if kind == "boolean":
        return True
    if kind == "null":
        return None
    return ""


def extract_think(text: str) -> tuple[str, str]:
    """拆分 <think> 推理链与正文；兼容未闭合 <think> 截断场景。"""
    thinks = [m.strip() for m in _THINK_RE.findall(text) if m.strip()]
    cleaned = _THINK_RE.sub("", text)
    unclosed = _UNCLOSED_THINK_RE.search(cleaned)
    if unclosed:
        tail = unclosed.group(1).strip()
        if tail:
            thinks.append(tail)
        cleaned = cleaned[: unclosed.start()]
    return "\n".join(thinks), cleaned.strip()


def _strip_think(text: str) -> str:
    _, cleaned = extract_think(text)
    return cleaned


def _extract_json(text: str) -> str:
    # 必须先剥离 <think>，避免思考链内的花括号干扰正则抓取
    cleaned = _strip_think(text)
    match = _JSON_RE.search(cleaned)
    return match.group(0) if match else cleaned


def _ensure_strict_schema(node: Any) -> Any:
    """递归为 JSON Schema 的 object 节点补齐 additionalProperties=False（OpenAI/vLLM strict 兼容）。"""
    if isinstance(node, list):
        return [_ensure_strict_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {k: _ensure_strict_schema(v) for k, v in node.items()}
    if out.get("type") == "object" or "properties" in out:
        out.setdefault("additionalProperties", False)
    return out


def _normalize_usage(raw_usage: Any) -> dict[str, int] | None:
    """规范化 OpenAI/AIOS 响应中的 usage 字典，保留真实 cached_tokens；无则返回 None。"""
    if raw_usage is None:
        return None
    if isinstance(raw_usage, dict):
        prompt_tokens = raw_usage.get("prompt_tokens")
        completion_tokens = raw_usage.get("completion_tokens")
        total_tokens = raw_usage.get("total_tokens")
        cached_tokens = raw_usage.get("cached_tokens")
        details = raw_usage.get("prompt_tokens_details")
    else:
        prompt_tokens = getattr(raw_usage, "prompt_tokens", None)
        completion_tokens = getattr(raw_usage, "completion_tokens", None)
        total_tokens = getattr(raw_usage, "total_tokens", None)
        cached_tokens = getattr(raw_usage, "cached_tokens", None)
        details = getattr(raw_usage, "prompt_tokens_details", None)
    if cached_tokens is None and details is not None:
        cached_tokens = (
            details.get("cached_tokens")
            if isinstance(details, dict)
            else getattr(details, "cached_tokens", None)
        )
    out: dict[str, int] = {}
    for key, val in (
        ("prompt_tokens", prompt_tokens),
        ("completion_tokens", completion_tokens),
        ("total_tokens", total_tokens),
        ("cached_tokens", cached_tokens),
    ):
        if val is None or isinstance(val, bool):
            continue
        try:
            out[key] = int(val)
        except (TypeError, ValueError):
            continue
    return out or None


def _usage_telemetry_fields(usage: dict[str, int] | None) -> dict[str, Any]:
    """将真实 usage 转为遥测字段；缺失项不编造，kv_cache_hit_ratio 仅在两者齐全时计算。"""
    if not usage:
        return {}
    fields: dict[str, Any] = {}
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    tt = usage.get("total_tokens")
    cached = usage.get("cached_tokens")
    if pt is not None:
        fields["prompt_tokens"] = pt
    if ct is not None:
        fields["completion_tokens"] = ct
    if tt is not None:
        fields["total_tokens"] = tt
    if cached is not None:
        fields["cached_tokens"] = cached
    if pt is not None and pt > 0 and cached is not None:
        fields["kv_cache_hit_ratio"] = round(min(1.0, max(0.0, cached / pt)), 4)
    return fields


def _merge_usage(
    acc: dict[str, int] | None, latest: dict[str, int] | None
) -> dict[str, int] | None:
    """累加多次重试调用的真实 token 用量（仅在后端确实返回 usage 时创建）。"""
    if not latest:
        return acc
    merged = dict(acc or {})
    for key, val in latest.items():
        merged[key] = merged.get(key, 0) + val
    return merged


def _post_via_sdk(agent: str, query: LLMQuery, kernel_url: str) -> str:
    """通过 Cerebrum 官方 ``send_request`` 发送 LLM 查询（受 SD_USE_SDK=1 控制）。

    Trade-off：与官方 SDK 完全对齐，但不支持每调用独立 timeout、流式分片或显式取消；
    默认路径仍使用共享连接池 HTTP ``/query``。
    """
    from cerebrum.utils.communication import send_request

    _LAST_USAGE.value = None
    payload = send_request(agent, query, base_url=kernel_url)
    if isinstance(payload, dict):
        body = payload.get("response", payload)
        if isinstance(body, dict):
            _LAST_USAGE.value = _normalize_usage(
                body.get("usage") or payload.get("usage")
            )
            if body.get("error"):
                raise RuntimeError(body["error"])
            return str(body.get("response_message") or "")
        _LAST_USAGE.value = _normalize_usage(payload.get("usage"))
        return str(body or "")
    _LAST_USAGE.value = _normalize_usage(getattr(payload, "usage", None))
    if hasattr(payload, "error") and payload.error:
        raise RuntimeError(str(payload.error))
    if hasattr(payload, "response_message"):
        return str(payload.response_message or "")
    return str(payload or "")


def _post(agent: str, query: LLMQuery, timeout: float) -> str:
    _LAST_USAGE.value = None
    cfg = get_runtime_config()
    if cfg["use_sdk"]:
        with cfg["sem"]:
            return _post_via_sdk(agent, query, cfg["kernel_url"])

    data = {
        "query_type": "llm",
        "agent_name": agent,
        "query_data": query.model_dump(),
    }
    headers = {"X-Hive-Priority": "interactive"}
    with cfg["sem"]:
        resp = _http().post(
            f"{cfg['kernel_url']}/query", json=data, headers=headers, timeout=timeout
        )
    resp.raise_for_status()
    payload = resp.json()
    body = payload["response"]
    if isinstance(body, dict):
        _LAST_USAGE.value = _normalize_usage(body.get("usage") or payload.get("usage"))
        if body.get("error"):
            raise RuntimeError(body["error"])
        return body["response_message"] or ""
    _LAST_USAGE.value = _normalize_usage(getattr(payload, "usage", None))
    return str(body or "")


def _no_think_extra_body(no_think: bool) -> dict[str, Any] | None:
    """云端 OpenAI 兼容端点（如 SiliconFlow/DashScope）不识别 /no_think，需经 extra_body 关闭思考。"""
    if not no_think:
        return None
    flag = os.getenv("SD_EXTRA_NO_THINK", "").strip().lower()
    if flag in {"0", "false", "no"}:
        return None
    if flag in {"1", "true", "yes"}:
        return {"enable_thinking": False}
    base_url = os.getenv("LLM_BASE_URL", "").lower()
    if any(host in base_url for host in ("siliconflow", "dashscope", "aliyuncs", "volces")):
        return {"enable_thinking": False}
    return None


def chat_json(
    agent: str,
    system: str,
    user: str,
    model_cls,
    *,
    temperature: float = 0.2,
    max_tokens: int = 600,
    retries: int = 2,
    strict: bool | None = None,
    timeout: float = 120,
    check: Callable[[object], str | None] | None = None,
):
    """请求模型输出严格符合 model_cls 的 JSON，失败自动回喂错误并重试。"""
    override = _CHAT_JSON_OVERRIDE.get()
    if override is not None:
        return override(
            agent,
            system,
            user,
            model_cls,
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
            strict=strict,
            timeout=timeout,
            check=check,
        )

    cfg = get_runtime_config()
    model_name = cfg["model_name"]
    if cfg["no_think"] and not _is_qwen35(model_name):
        system += "\n/no_think"

    strict = cfg["strict_json"] if strict is None else strict
    contract = _contract_template(model_cls)
    system += (
        "\n输出必须是压缩成一行的 JSON，字段严格匹配此模板；模板中的值只是类型占位，不要照抄："
        + contract
    )
    p_hash = _prefix_hash(system)

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    response_format = None
    if strict:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": model_cls.__name__,
                "schema": _ensure_strict_schema(model_cls.model_json_schema()),
                "strict": True,
            },
        }

    schema_name = getattr(model_cls, "__name__", str(model_cls))
    prompt_tokens_est = _estimate_tokens(system + user)
    started = time.perf_counter()
    _emit_telemetry(
        "llm_call_start",
        agent=agent,
        model=model_name or "default",
        schema=schema_name,
        prefix_hash=p_hash,
        prompt_tokens_est=prompt_tokens_est,
        temperature=temperature,
        max_tokens=max_tokens,
        strict=strict,
    )

    last_error = ""
    total_completion_tokens = 0
    real_usage_acc: dict[str, int] | None = None
    last_think = ""
    last_raw = ""
    extra_body = _no_think_extra_body(bool(cfg["no_think"]))
    for attempt in range(retries + 1):
        query = LLMQuery(
            messages=messages,
            action_type="chat_with_json_output",
            message_return_type="json",
            response_format=response_format,
            temperature=temperature,
            max_new_tokens=max_tokens,
            extra_body=extra_body,
        )
        try:
            raw = _post(agent, query, timeout)
            real_usage_acc = _merge_usage(
                real_usage_acc, getattr(_LAST_USAGE, "value", None)
            )
        except Exception as exc:
            # 传输/HTTP 异常也必须发出 llm_call_end，保证遥测成对闭合
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            _emit_telemetry(
                "llm_call_end",
                agent=agent,
                model=model_name or "default",
                schema=schema_name,
                prefix_hash=p_hash,
                ok=False,
                retries_used=attempt,
                latency_ms=round(elapsed_ms, 2),
                prompt_tokens_est=prompt_tokens_est,
                completion_tokens_est=total_completion_tokens,
                **_usage_telemetry_fields(real_usage_acc),
                think_preview=last_think[:1200],
                raw_preview=last_raw[:1200],
                error=str(exc)[:300],
            )
            raise

        last_raw = raw
        think_text, _ = extract_think(raw)
        if think_text:
            last_think = think_text
        total_completion_tokens += _estimate_tokens(raw)

        try:
            parsed = model_cls.model_validate_json(_extract_json(raw))
            if check is not None:
                problem = check(parsed)
                if problem:
                    raise ValueError(problem)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            _emit_telemetry(
                "llm_call_end",
                agent=agent,
                model=model_name or "default",
                schema=schema_name,
                prefix_hash=p_hash,
                ok=True,
                retries_used=attempt,
                latency_ms=round(elapsed_ms, 2),
                prompt_tokens_est=prompt_tokens_est,
                completion_tokens_est=total_completion_tokens,
                **_usage_telemetry_fields(real_usage_acc),
                tps_est=round(
                    total_completion_tokens / max(elapsed_ms / 1000.0, 0.001), 1
                ),
                think_preview=last_think[:1200],
                raw_preview=raw[:1200],
                parsed=parsed.model_dump(by_alias=True),
            )
            return parsed
        except Exception as exc:
            last_error = str(exc)[:300]
            messages += [
                {"role": "assistant", "content": raw[:1500]},
                {
                    "role": "user",
                    "content": (
                        f"上面的输出不合法：{last_error}\n"
                        "请只输出修正后的 JSON，不要任何解释；不要增加 schema 未定义的字段，"
                        "不要编造输入中不存在的事实或证据 id。"
                    ),
                },
            ]

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    _emit_telemetry(
        "llm_call_end",
        agent=agent,
        model=model_name or "default",
        schema=schema_name,
        prefix_hash=p_hash,
        ok=False,
        retries_used=retries,
        latency_ms=round(elapsed_ms, 2),
        prompt_tokens_est=prompt_tokens_est,
        completion_tokens_est=total_completion_tokens,
        **_usage_telemetry_fields(real_usage_acc),
        think_preview=last_think[:1200],
        raw_preview=last_raw[:1200],
        error=last_error,
    )
    raise ValueError(
        f"{agent}: 输出连续 {retries + 1} 次不合法，最后一次错误：{last_error}"
    )


def chat_text(
    agent: str,
    system: str,
    user: str,
    *,
    temperature: float = 0.3,
    max_tokens: int = 400,
    timeout: float = 120,
) -> str:
    """请求纯文本回复（单次调用，剥离 <think> 推理链）。"""
    _, cleaned = chat_messages(
        agent,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    return cleaned


def chat_messages(
    agent: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.3,
    max_tokens: int = 800,
    timeout: float = 120,
) -> tuple[str, str]:
    """多轮对话接口，返回 (thinking_text, cleaned_text)。"""
    cfg = get_runtime_config()
    model_name = cfg["model_name"]
    sys_content = next(
        (str(m.get("content", "")) for m in messages if m.get("role") == "system"), ""
    )
    p_hash = _prefix_hash(sys_content)
    prompt_tokens_est = _estimate_tokens(
        "".join(str(m.get("content", "")) for m in messages)
    )
    started = time.perf_counter()
    _emit_telemetry(
        "llm_call_start",
        agent=agent,
        model=model_name or "default",
        schema="chat_messages",
        prefix_hash=p_hash,
        prompt_tokens_est=prompt_tokens_est,
        temperature=temperature,
        max_tokens=max_tokens,
        strict=False,
    )
    query = LLMQuery(
        messages=messages,
        action_type="chat",
        message_return_type="text",
        temperature=temperature,
        max_new_tokens=max_tokens,
    )
    try:
        raw = _post(agent, query, timeout)
        real_usage = getattr(_LAST_USAGE, "value", None)
        think_text, cleaned = extract_think(raw)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        comp_tokens = _estimate_tokens(raw)
        _emit_telemetry(
            "llm_call_end",
            agent=agent,
            model=model_name or "default",
            schema="chat_messages",
            prefix_hash=p_hash,
            ok=True,
            retries_used=0,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens_est=prompt_tokens_est,
            completion_tokens_est=comp_tokens,
            **_usage_telemetry_fields(real_usage),
            tps_est=round(comp_tokens / max(elapsed_ms / 1000.0, 0.001), 1),
            think_preview=think_text[:2000],
            raw_preview=cleaned[:2000],
        )
        return think_text, cleaned
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        _emit_telemetry(
            "llm_call_end",
            agent=agent,
            model=model_name or "default",
            schema="chat_messages",
            prefix_hash=p_hash,
            ok=False,
            retries_used=0,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens_est=prompt_tokens_est,
            error=str(exc)[:300],
        )
        raise


class _ThinkStreamSplitter:
    """跨 chunk 拆分 <think>...</think> 流式标签，实时区分 thinking 与 content 增量。"""

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self.in_think = False
        self.buf = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        self.buf += text
        events: list[tuple[str, str]] = []
        while self.buf:
            tag = self.CLOSE_TAG if self.in_think else self.OPEN_TAG
            idx = self.buf.find(tag)
            kind = "thinking" if self.in_think else "content"
            if idx != -1:
                if idx > 0:
                    events.append((kind, self.buf[:idx]))
                self.buf = self.buf[idx + len(tag) :]
                self.in_think = not self.in_think
                continue
            # 保留可能是标签前缀的尾部字符，等待下一个 chunk 到达
            keep = 0
            max_check = min(len(self.buf), len(tag) - 1)
            for n in range(max_check, 0, -1):
                if tag.startswith(self.buf[-n:]):
                    keep = n
                    break
            emit_len = len(self.buf) - keep
            if emit_len > 0:
                events.append((kind, self.buf[:emit_len]))
                self.buf = self.buf[emit_len:]
            break
        return events

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        kind = "thinking" if self.in_think else "content"
        out = [(kind, self.buf)]
        self.buf = ""
        return out


def chat_messages_stream(
    agent: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.3,
    max_tokens: int = 800,
    timeout: float = 120,
    base_url: str = "",
    api_key: str = "",
    model_name: str = "",
    on_delta: Callable[[str, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[str, str]:
    """流式多轮对话接口（优先 OpenAI 兼容 SSE 流式，不支持时无缝回退至阻塞 ``chat_messages``）。

    ``on_delta(kind, text)`` 接收 ``kind="thinking"`` 或 ``kind="content"`` 的增量片段。
    返回完整 ``(thinking_text, cleaned_text)``。
    """
    cfg = get_runtime_config()
    eff_model = (model_name or cfg["model_name"]).strip()
    eff_base = (base_url or "").strip().rstrip("/")

    def _emit_delta(kind: str, chunk: str) -> None:
        if on_delta is not None and chunk:
            on_delta(kind, chunk)

    def _fallback_blocking() -> tuple[str, str]:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("对话请求已取消")
        think_txt, cleaned = chat_messages(
            agent,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        if think_txt and not (cancel_event is not None and cancel_event.is_set()):
            _emit_delta("thinking", think_txt)
        if cleaned and not (cancel_event is not None and cancel_event.is_set()):
            _emit_delta("content", cleaned)
        return think_txt, cleaned

    if not eff_base:
        return _fallback_blocking()

    sys_content = next(
        (str(m.get("content", "")) for m in messages if m.get("role") == "system"), ""
    )
    p_hash = _prefix_hash(sys_content)
    prompt_tokens_est = _estimate_tokens(
        "".join(str(m.get("content", "")) for m in messages)
    )
    started = time.perf_counter()
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": eff_model or "default",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    _emit_telemetry(
        "llm_call_start",
        agent=agent,
        model=eff_model or "default",
        schema="chat_messages_stream",
        prefix_hash=p_hash,
        prompt_tokens_est=prompt_tokens_est,
        temperature=temperature,
        max_tokens=max_tokens,
        strict=False,
    )

    think_parts: list[str] = []
    content_parts: list[str] = []
    real_usage: dict[str, int] | None = None
    splitter = _ThinkStreamSplitter()
    resp = None
    try:
        resp = _http().post(
            f"{eff_base}/chat/completions",
            json=payload,
            headers=headers,
            stream=True,
            timeout=timeout,
        )
        if resp.status_code == 400:
            # 部分旧版/第三方 OpenAI 兼容端点不接受 stream_options，回退重试一次不带该字段。
            resp.close()
            fallback_payload = {
                k: v for k, v in payload.items() if k != "stream_options"
            }
            resp = _http().post(
                f"{eff_base}/chat/completions",
                json=fallback_payload,
                headers=headers,
                stream=True,
                timeout=timeout,
            )
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if resp.status_code in (400, 404, 405, 415, 501):
            resp.close()
            resp = None
            _emit_telemetry(
                "llm_call_end",
                agent=agent,
                model=eff_model or "default",
                schema="chat_messages_stream",
                prefix_hash=p_hash,
                ok=False,
                retries_used=0,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                prompt_tokens_est=prompt_tokens_est,
                error="stream_unsupported_fallback",
            )
            return _fallback_blocking()
        resp.raise_for_status()

        if "text/event-stream" not in ctype:
            # 端点忽略 stream=True 并直接返回了标准 JSON 响应
            body = resp.json()
            real_usage = _normalize_usage(body.get("usage"))
            msg = (body.get("choices") or [{}])[0].get("message") or {}
            raw_reasoning = str(
                msg.get("reasoning_content") or msg.get("thinking") or ""
            )
            raw_content = str(msg.get("content") or "")
            t_in_content, cleaned = extract_think(raw_content)
            think_text = "\n".join(
                p for p in (raw_reasoning.strip(), t_in_content.strip()) if p
            )
            if think_text:
                _emit_delta("thinking", think_text)
            if cleaned:
                _emit_delta("content", cleaned)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            comp_tokens = _estimate_tokens(think_text + cleaned)
            _emit_telemetry(
                "llm_call_end",
                agent=agent,
                model=eff_model or "default",
                schema="chat_messages_stream",
                prefix_hash=p_hash,
                ok=True,
                retries_used=0,
                latency_ms=round(elapsed_ms, 2),
                prompt_tokens_est=prompt_tokens_est,
                completion_tokens_est=comp_tokens,
                **_usage_telemetry_fields(real_usage),
                tps_est=round(comp_tokens / max(elapsed_ms / 1000.0, 0.001), 1),
                think_preview=think_text[:2000],
                raw_preview=cleaned[:2000],
            )
            return think_text, cleaned

        for raw_line in resp.iter_lines(decode_unicode=True):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("对话流已取消")
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk_obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            chunk_usage = _normalize_usage(chunk_obj.get("usage"))
            if chunk_usage:
                real_usage = chunk_usage
            choices = chunk_obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("thinking")
            if reasoning:
                r_txt = str(reasoning)
                think_parts.append(r_txt)
                _emit_delta("thinking", r_txt)
            c_raw = delta.get("content")
            if c_raw:
                for kind, piece in splitter.feed(str(c_raw)):
                    if kind == "thinking":
                        think_parts.append(piece)
                    else:
                        content_parts.append(piece)
                    _emit_delta(kind, piece)

        for kind, piece in splitter.flush():
            if kind == "thinking":
                think_parts.append(piece)
            else:
                content_parts.append(piece)
            _emit_delta(kind, piece)

        think_text = "".join(think_parts).strip()
        cleaned = "".join(content_parts).strip()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        comp_tokens = _estimate_tokens(think_text + cleaned)
        _emit_telemetry(
            "llm_call_end",
            agent=agent,
            model=eff_model or "default",
            schema="chat_messages_stream",
            prefix_hash=p_hash,
            ok=True,
            retries_used=0,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens_est=prompt_tokens_est,
            completion_tokens_est=comp_tokens,
            **_usage_telemetry_fields(real_usage),
            tps_est=round(comp_tokens / max(elapsed_ms / 1000.0, 0.001), 1),
            think_preview=think_text[:2000],
            raw_preview=cleaned[:2000],
        )
        return think_text, cleaned
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        _emit_telemetry(
            "llm_call_end",
            agent=agent,
            model=eff_model or "default",
            schema="chat_messages_stream",
            prefix_hash=p_hash,
            ok=False,
            retries_used=0,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens_est=prompt_tokens_est,
            error=str(exc)[:300],
        )
        raise
    finally:
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
