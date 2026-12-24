"""LLM 三层链路体检：端点 → AIOS 内核 → 应用层（sysdoctor_core.llm）。"""

import time

import requests

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"


class ProbeResult:
    """单项体检结果（status 取值 PASS/FAIL/SKIP）。"""

    def __init__(
        self,
        stage: str,
        status: str,
        detail: str = "",
        latency_ms: float | None = None,
        hint: str = "",
    ):
        self.stage = stage
        self.status = status
        self.detail = detail
        self.latency_ms = latency_ms
        self.hint = hint

    @property
    def ok(self) -> bool:
        return self.status != FAIL

    def line(self) -> str:
        text = f"[{self.status}] {self.stage}"
        if self.detail:
            text += f"  {self.detail}"
        if self.latency_ms is not None:
            text += f"  ({_fmt_duration(self.latency_ms)})"
        return text

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "status": self.status,
            "detail": self.detail,
            "latency_ms": round(self.latency_ms, 2)
            if self.latency_ms is not None
            else None,
            "hint": self.hint,
        }


def _fmt_duration(ms: float) -> str:
    return f"{ms:.0f}ms" if ms < 1000 else f"{ms / 1000:.2f}s"


def classify_http_status(code: int) -> str:
    if code in (401, 403):
        return "密钥无效或没有该模型的权限，找提供方确认 key 是否还在有效期"
    if code == 404:
        return "路径不对：base_url 必须以 /v1 结尾，且端点是 OpenAI 兼容协议"
    if code == 429:
        return "被限流，换时间重试或降低并发（SD_MAX_PARALLEL）"
    if code == 530:
        return "Cloudflare 530：隧道后端不存在，quick tunnel 很可能已经关闭"
    if 500 <= code < 600:
        return "服务端错误，先确认模型服务（vLLM/SGLang）本身是否还在跑"
    if 300 <= code < 400:
        return "被重定向，通常是地址少了 https 或多了路径"
    return ""


def classify_exception(exc: Exception) -> str:
    if isinstance(exc, requests.exceptions.Timeout):
        return "请求超时：地址可达但服务不应答，检查模型是否在加载中或显存已满"
    if isinstance(exc, requests.exceptions.SSLError):
        return "TLS 握手失败：地址协议或证书有问题"
    if isinstance(exc, requests.exceptions.ConnectionError):
        return "连不上：域名解析失败或端口不通。临时隧道（trycloudflare）重启即换名，需重新要地址"
    return "请求失败，检查地址与网络"


def _auth_headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _normalize_base(base_url: str) -> str:
    return base_url.rstrip("/")


def probe_openai_endpoint(
    base_url: str,
    api_key: str = "",
    model: str = "",
    *,
    http=None,
    timeout: float = 10.0,
) -> list[ProbeResult]:
    """第 1 层：直接按 OpenAI 协议探测 /models 与 /chat/completions。"""
    http = http or requests
    base = _normalize_base(base_url)
    headers = _auth_headers(api_key)
    results: list[ProbeResult] = []

    started = time.perf_counter()
    try:
        resp = http.get(f"{base}/models", headers=headers, timeout=timeout)
    except requests.exceptions.RequestException as exc:
        latency = (time.perf_counter() - started) * 1000
        results.append(
            ProbeResult(
                "端点模型列表",
                FAIL,
                f"{type(exc).__name__}: {exc}",
                latency,
                classify_exception(exc),
            )
        )
        return results
    latency = (time.perf_counter() - started) * 1000

    if resp.status_code != 200:
        results.append(
            ProbeResult(
                "端点模型列表",
                FAIL,
                f"HTTP {resp.status_code}",
                latency,
                classify_http_status(resp.status_code),
            )
        )
        return results

    try:
        ids = [item.get("id") for item in (resp.json().get("data") or [])]
    except ValueError:
        ids = []

    if model and ids and model not in ids:
        detail = f"200，{len(ids)} 个模型，列表里没有 {model}"
        hint = f"模型名可能写错，端点上可用：{', '.join(str(i) for i in ids[:5])}"
    else:
        detail = f"200，{len(ids)} 个模型" + (
            f"，含 {model}" if model and model in ids else ""
        )
        hint = ""
    results.append(ProbeResult("端点模型列表", PASS, detail, latency, hint))

    body = {
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 8,
        "temperature": 0,
    }
    started = time.perf_counter()
    try:
        resp = http.post(
            f"{base}/chat/completions",
            headers={**headers, "Content-Type": "application/json"},
            json=body,
            timeout=timeout,
        )
    except requests.exceptions.RequestException as exc:
        latency = (time.perf_counter() - started) * 1000
        results.append(
            ProbeResult(
                "端点对话调用",
                FAIL,
                f"{type(exc).__name__}: {exc}",
                latency,
                classify_exception(exc),
            )
        )
        return results
    latency = (time.perf_counter() - started) * 1000

    if resp.status_code != 200:
        results.append(
            ProbeResult(
                "端点对话调用",
                FAIL,
                f"HTTP {resp.status_code}",
                latency,
                classify_http_status(resp.status_code),
            )
        )
        return results

    try:
        choices = resp.json().get("choices") or []
        content = (choices[0].get("message") or {}).get("content") or ""
    except (ValueError, AttributeError, IndexError):
        content = ""

    if not content.strip():
        results.append(
            ProbeResult(
                "端点对话调用",
                FAIL,
                "200 但内容为空",
                latency,
                "模型可能只输出了思考链或触发了长度上限；把 max_tokens 调大再试",
            )
        )
    else:
        results.append(
            ProbeResult("端点对话调用", PASS, f'"{content.strip()[:40]}"', latency)
        )
    return results


def probe_kernel(
    kernel_url: str, *, http=None, timeout: float = 10.0
) -> list[ProbeResult]:
    """第 2 层：探测 AIOS 内核 /status 与 /core/llms/list。"""
    http = http or requests
    base = _normalize_base(kernel_url)
    results: list[ProbeResult] = []

    started = time.perf_counter()
    try:
        resp = http.get(f"{base}/status", timeout=timeout)
    except requests.exceptions.RequestException as exc:
        latency = (time.perf_counter() - started) * 1000
        hint = classify_exception(exc)
        if isinstance(exc, requests.exceptions.ConnectionError):
            hint = "内核没起来：在 AIOS/ 目录执行 python -m runtime.launch（CWD 决定能否 import 到 aios 包）"
        results.append(
            ProbeResult("内核存活", FAIL, f"{type(exc).__name__}: {exc}", latency, hint)
        )
        return results
    latency = (time.perf_counter() - started) * 1000

    if resp.status_code != 200:
        results.append(
            ProbeResult(
                "内核存活",
                FAIL,
                f"HTTP {resp.status_code}",
                latency,
                classify_http_status(resp.status_code),
            )
        )
        return results

    try:
        state = resp.json().get("status", "")
    except ValueError:
        state = ""
    results.append(
        ProbeResult("内核存活", PASS, f"status={state or 'unknown'}", latency)
    )

    started = time.perf_counter()
    try:
        resp = http.get(f"{base}/core/llms/list", timeout=timeout)
    except requests.exceptions.RequestException as exc:
        latency = (time.perf_counter() - started) * 1000
        results.append(
            ProbeResult(
                "内核模型已加载",
                FAIL,
                f"{type(exc).__name__}: {exc}",
                latency,
                classify_exception(exc),
            )
        )
        return results
    latency = (time.perf_counter() - started) * 1000

    try:
        payload = resp.json()
        configs = payload.get("llms") or []
    except ValueError:
        payload, configs = {}, []

    if not configs:
        results.append(
            ProbeResult(
                "内核模型已加载",
                FAIL,
                payload.get("message") or "llms 为空",
                latency,
                "内核配置没渲染或字段不全：确认 AIOS/aios/config/config.yaml 里 llms.models 有 name/backend/hostname",
            )
        )
        return results

    names = ", ".join(
        f"{item.get('name')}({item.get('backend')})"
        for item in configs
        if isinstance(item, dict)
    )
    results.append(ProbeResult("内核模型已加载", PASS, names, latency))
    return results


def probe_llm_layer(chat_text, *, timeout: float = 120.0) -> ProbeResult:
    """第 3 层：经由 sysdoctor_core.llm.chat_text 发起端到端探测。"""
    started = time.perf_counter()
    try:
        text = chat_text(
            "probe",
            "你是连通性测试助手，只回复 pong，不要解释。",
            "ping",
            max_tokens=16,
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        latency = (time.perf_counter() - started) * 1000
        return ProbeResult(
            "项目 LLM 层（/query）",
            FAIL,
            f"{type(exc).__name__}: {exc}",
            latency,
            "内核能连但 /query 失败：多半是 query_data 报文或内核适配层的问题，先用 curl 直接打内核的 /query 接口验证",
        )
    latency = (time.perf_counter() - started) * 1000
    text = (text or "").strip()
    if not text:
        return ProbeResult(
            "项目 LLM 层（/query）",
            FAIL,
            "返回空文本",
            latency,
            "内核转发成功但模型无输出：检查服务端 chat template/thinking 开关（Qwen3.5 用 enable_thinking=false）与 max_tokens 设置",
        )
    return ProbeResult("项目 LLM 层（/query）", PASS, f'"{text[:40]}"', latency)


def exit_code(results: list[ProbeResult]) -> int:
    return 0 if all(item.ok for item in results) else 1


def first_latency(results: list[ProbeResult], stage: str) -> float | None:
    for item in results:
        if item.stage == stage:
            return item.latency_ms
    return None


def compare_latency(direct_ms: float | None, kernel_ms: float | None) -> str:
    if direct_ms is None or kernel_ms is None:
        return "耗时对比：缺少一侧数据（需要同时给 --base-url 与 --kernel-url）"
    overhead = kernel_ms - direct_ms
    head = (
        f"耗时对比：直连 {_fmt_duration(direct_ms)} / 经内核 {_fmt_duration(kernel_ms)}，"
        f"内核开销 {overhead / 1000:+.2f}s"
    )
    if direct_ms < 50:
        return head + "（直连本身不足 50ms，倍数无参考意义）"
    return head + f"（{kernel_ms / direct_ms:.2f}x）"
