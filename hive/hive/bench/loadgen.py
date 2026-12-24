"""M0 基线压测器：测量单个推理端点（vLLM / Ollama / 任意 OpenAI 兼容服务）的真实能力。
在编写调度器之前，用统一口径量出端点的 TTFT 拐点、TPOT 和可承受并发，为调度器目标值提供依据。
仅使用标准库（urllib / threading / json 等），服务端指标采样复用同包的 metrics.py。

到达模型
--------
closed    固定并发，一个请求完成后补发下一个，测端点的最大有效并发。
poisson   按到达率发请求、允许客户端排队，模拟真实流量下的表现。

指标口径
--------
TTFT  从发出请求到收到第一个非空 content 片段的时间（毫秒）；
      非流式模式下无法拆分，记作总耗时，报告中会标注。
TPOT  首 token 之后平均每输出 token 的耗时（毫秒）。
      公式：(总耗时 - TTFT) / (completion_tokens - 1)。
Goodput  成功且满足 SLO 的请求数。默认只看 TTFT；配置 --slo-e2e-ms /
      --slo-tpot-ms 后还要求总延迟和 TPOT 达标。
Dead-work tokens  已生成但因错过 SLO 而浪费的输出 token 数，
      是准入控制要消除的主要浪费。
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random

# 只用一把锁保护结果列表和计数器。线程模型与真实 agent 的同步调用方式一致，
# 测出的数字更接近生产；不用 asyncio 是为了减少压测器引入的变量。
import threading
import time

# 不用 requests：M0 要求零第三方依赖，流式读取用 urlopen 返回的对象即可。
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

# 服务端指标采样拆在 metrics.py，loadgen 只负责接线。
from hive.bench.metrics import MetricsSampler, make_url_fetcher
from hive.bench.stats import summarize

# ── 默认值：改之前先想清楚影响的报告口径 ──────────────────────────────

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
"""默认端点。vLLM 默认 8000；AIOS 内核也是 8000，但路径不同（/query）。
压测时通常直接打 vLLM 的 /v1，绕过 AIOS，先量引擎本身的上限。"""

DEFAULT_TIMEOUT_S = 120.0
"""单次 HTTP 操作超时。8B 模型在 CPU 上可能很慢，给足 120 秒；
它同时是"卡死保护"：没有超时的压测会永远挂住。"""

DEFAULT_SLO_TTFT_MS = 2000.0
"""M0 的默认 SLO：首 token 2 秒内算"可接受"。
依据是交互式 agent 的常见体感阈值，非官方标准。"""

DEFAULT_WARMUP = 8
"""默认预热请求数。第一次请求会触发 CUDA graph 捕获、Triton autotune、
前缀缓存填充；把这些成本算进 P95 会让第一个并发点异常慢。
8 个是经验值：足够覆盖编译/缓存，又不会让每个并发点多跑太久。"""


@dataclass(frozen=True)
class LoadConfig:
    """一次压测的全部参数。

    实例冻结（frozen）保证配置不被中途修改，结果可追溯到确切参数。

    字段说明
    --------
    base_url : str
        OpenAI 兼容根地址，必须包含 /v1，例如 http://127.0.0.1:8000/v1。
    model : str
        模型名，必须和服务端 --served-model-name 一致。
    api_key : str
        Bearer token。本地 vLLM 随便填，云端必须真 key。
    concurrency : int
        同时最多有多少个请求在途。M0 的核心自变量。
    requests : int
        总共发多少个**测量**请求。样本太少时 P99 没有意义（至少 100 个）。
    max_tokens : int
        每次请求要求生成的最大 token 数。output_len_min/max 都为 0 时用它。
    prompt_chars : int
        输入提示词的字符数（不是 token 数）。用固定字符长度做近似，
        避免为了精确分词再引入 tokenizer 依赖。
    timeout_s : float
        单次 HTTP 操作超时（秒）。
    slo_ttft_ms : float
        Goodput 的 TTFT 阈值（毫秒）。
    slo_e2e_ms : float
        总延迟 SLO（毫秒）；0 表示不启用。
        TTFT 达标不代表整次调用可用：600 token 的输出可能 TTFT 仅 1s、
        总延迟 50s；只看 TTFT 会高估 goodput。
    slo_tpot_ms : float
        TPOT SLO（毫秒/token）；0 表示不启用。用来排除"首 token 快、后面吐字极慢"。
    stream : bool
        是否用流式请求。只有流式才能测出真实 TTFT。
    include_usage : bool
        是否在流式请求里要求服务端在最后一块返回 usage。
        vLLM 支持；个别兼容实现不支持，遇到 400 时关掉，token 数会退化为估算。
    temperature : float
        采样温度。压测建议 0，减少输出长度波动。
    warmup : int
        预热请求数，不计入统计；0 表示不预热。
    output_len_min / output_len_max : int
        每个请求的 max_tokens 采样范围（闭区间）。两者都为 0 时用 max_tokens。
        随机化原因：固定输出长度会让闭环压测变成同步波，
        c 个 worker 同起同落，TTFT 测到的是整波 prefill，不是稳态。
    prefix_chars : int
        共享前缀的字符数；>0 时用它替代 prompt_chars 生成前缀。
        真实 agent 的 system prompt + 工具说明是共享的，用它可以测前缀缓存。
    unique_tail_chars : int
        每个请求在共享前缀后追加的唯一尾部字符数；0 表示不加。
        没有唯一尾部时，100 个请求的输入完全一样，前缀缓存会 100% 命中，
        TTFT 会比真实负载乐观得多。
    arrival : str
        "closed"（固定并发，默认）或 "poisson"（按指数间隔到达）。
    rate : float
        poisson 的到达率（请求/秒）；arrival=poisson 时必须 > 0。
    seed : int
        随机种子：输出长度、泊松间隔都由它派生，便于复现。
    metrics_url : str
        vLLM 的 /metrics 地址；空串表示不采样。
    metrics_interval_s : float
        采样间隔（秒）；太密会给服务端加负担，太疏会漏掉峰值。
    """

    base_url: str = DEFAULT_BASE_URL
    model: str = ""
    api_key: str = "EMPTY"
    concurrency: int = 4
    requests: int = 16
    max_tokens: int = 128
    prompt_chars: int = 800
    timeout_s: float = DEFAULT_TIMEOUT_S
    slo_ttft_ms: float = DEFAULT_SLO_TTFT_MS
    slo_e2e_ms: float = 0.0
    slo_tpot_ms: float = 0.0
    stream: bool = True
    include_usage: bool = True
    temperature: float = 0.0
    warmup: int = DEFAULT_WARMUP
    output_len_min: int = 0
    output_len_max: int = 0
    prefix_chars: int = 0
    unique_tail_chars: int = 0
    arrival: str = "closed"
    rate: float = 0.0
    seed: int = 0
    metrics_url: str = ""
    metrics_interval_s: float = 0.5

    def validate(self) -> None:
        """检查参数是否自相矛盾，不合法直接抛 ValueError。

        不在 __post_init__ 校验：测试需要构造故意非法的配置并控制校验时机。
        """
        if not self.model:
            raise ValueError("必须指定模型名（--model）")
        if self.concurrency < 1:
            raise ValueError("并发数必须 >= 1")
        if self.requests < 1:
            raise ValueError("请求数必须 >= 1")
        if self.max_tokens < 1:
            raise ValueError("max_tokens 必须 >= 1")
        if self.prompt_chars < 1:
            raise ValueError("prompt_chars 必须 >= 1")
        if self.timeout_s <= 0:
            raise ValueError("超时必须 > 0")
        if self.slo_ttft_ms < 0 or self.slo_e2e_ms < 0 or self.slo_tpot_ms < 0:
            raise ValueError("SLO 阈值不能为负（0 表示不启用 E2E/TPOT）")
        if self.warmup < 0:
            raise ValueError("warmup 不能为负")
        if self.output_len_min < 0 or self.output_len_max < 0:
            raise ValueError("output_len_min/max 不能为负")
        if (self.output_len_min == 0) != (self.output_len_max == 0):
            # 只填一个会导致限制看似生效、实际无效。
            raise ValueError(
                "output_len_min 和 output_len_max 必须同时为 0，或同时 > 0"
            )
        if self.output_len_min > 0 and self.output_len_min > self.output_len_max:
            raise ValueError("output_len_min 不能大于 output_len_max")
        if self.prefix_chars < 0 or self.unique_tail_chars < 0:
            raise ValueError("prefix_chars / unique_tail_chars 不能为负")
        if self.arrival not in ("closed", "poisson"):
            raise ValueError("arrival 只能是 closed 或 poisson")
        if self.arrival == "poisson" and self.rate <= 0:
            raise ValueError("arrival=poisson 时必须指定 > 0 的 --rate")
        if self.seed < 0:
            raise ValueError("seed 不能为负")
        if self.metrics_interval_s <= 0:
            raise ValueError("metrics_interval_s 必须 > 0")


@dataclass
class RequestResult:
    """单个请求的结果。

    字段说明
    --------
    ok : bool
        是否成功拿到完整响应。任何异常都记 False，不向外抛。
    ttft_ms : float | None
        首 token 延迟。非流式或失败时为 None（不是 0，0 会被误当成"极快"）。
    total_ms : float
        从发请求到读完响应的总耗时。
    completion_tokens : int
        输出 token 数；优先取服务端 usage，缺失时为近似值。
    prompt_tokens : int
        输入 token 数；优先取 usage，缺失时为字符数/2 的估算。
    token_source : str
        "usage" 表示服务端给了精确值；"estimated" 表示本地估算。
    error : str
        失败原因，成功时为空串。
    index : int
        请求序号（0 开始），用于在闭环压测中定位慢请求。
    scheduled_at_ms : float
        计划发出时刻，相对本次 phase 起点（毫秒）。
    started_at_ms : float
        实际开始时刻，相对本次 phase 起点（毫秒）。
        started - scheduled 就是客户端排队时间：poisson 模式下如果线程池满了，
        请求会先在本地排队，这部分不该算到服务端头上。
    max_tokens : int
        本请求实际使用的输出上限；随机输出长度时每个请求不同。
    phase : str
        "warmup" 或 "measured"；raw JSONL 里靠它区分预热样本。
    """

    ok: bool
    ttft_ms: float | None
    total_ms: float
    completion_tokens: int
    prompt_tokens: int
    token_source: str
    error: str = ""
    index: int = -1
    scheduled_at_ms: float = 0.0
    started_at_ms: float = 0.0
    max_tokens: int = 0
    phase: str = "measured"


@dataclass
class LoadReport:
    """一次压测的完整结果，可直接 json.dumps。

    字段说明
    --------
    config : dict
        压测参数快照，保证报告可追溯。
    wall_s : float
        从第一个**测量**请求发出到最后一个请求结束的墙钟时间（秒）。
        预热阶段不算在里面。
    summary : dict
        汇总指标，键见 run_load 里的构造。
    errors : list[str]
        前 5 条错误样例；全量错误只保留能定位问题的少量样本。
    metrics : dict | None
        vLLM `/metrics` 的窗口汇总；没有配置 --metrics-url 时为 None。
    """

    config: dict[str, Any]
    wall_s: float
    summary: dict[str, Any]
    errors: list[str] = field(default_factory=list)
    metrics: dict[str, Any] | None = None


# ── 请求构造 ──────────────────────────────────────────────────────────

_PROMPT_UNIT = "请阅读下面的运维记录，找出其中与磁盘空间有关的信息，并用一句话概括。"
"""提示词的最小重复单元。选运维文本是为了贴近 sysdoctor 的真实负载。"""


def build_prompt(chars: int) -> str:
    """生成一段固定长度的中文提示词，用来近似控制输入规模。

    参数
    ----
    chars : int
        目标字符数。实际长度会 >= chars（按整句重复，不截断半句）。

    返回
    ----
    str
        可直接放进 messages 的文本。

    不做精确 token 控制的原因：
        精确分词需要加载模型 tokenizer（几百 MB），而 M0 只需要
        "不同并发下输入规模一致"；字符数一致已经足够做横向对比。
    """
    if chars <= 0:
        return ""

    # 整除算出需要重复几遍，再 +1 保证长度不短于目标。
    repeat = chars // len(_PROMPT_UNIT) + 1
    text = _PROMPT_UNIT * repeat

    # 按 Unicode 码点切片，不会截断半个汉字。
    return text[:chars]


def _unique_tail(index: int, chars: int) -> str:
    """生成第 index 个请求独有的尾部文本。

    参数
    ----
    index : int
        请求序号；同一个 index 永远得到同一段文本（可复现）。
    chars : int
        目标字符数；<=0 时返回空串。

    返回
    ----
    str
        长度约等于 chars 的唯一文本。

    限制
    ----
        chars 太短（< 8）时前缀 "req000001-" 会被截断，序号信息可能丢失，
        导致不同请求的尾部相同、前缀缓存假命中。压测时建议 >= 8。
    """
    if chars <= 0:
        return ""

    marker = f"req{index:06d}-"
    if len(marker) >= chars:
        # 尾部过短时只能截断，序号信息可能丢失。
        return marker[:chars]
    # 用"甲"补齐到目标长度；中文在 Qwen tokenizer 里通常 1 字 ≈ 1 token。
    return marker + "甲" * (chars - len(marker))


def build_prompt_for_request(cfg: LoadConfig, index: int) -> str:
    """按配置构造第 index 个请求的 user 内容。

    参数
    ----
    cfg : LoadConfig
        读取 prefix_chars / prompt_chars / unique_tail_chars。
    index : int
        请求序号，用于生成唯一尾部。

    返回
    ----
    str
        共享前缀（可选）+ 唯一尾部（可选）。
    """
    base_chars = cfg.prefix_chars if cfg.prefix_chars > 0 else cfg.prompt_chars
    base = build_prompt(base_chars)
    if cfg.unique_tail_chars > 0:
        return base + _unique_tail(index, cfg.unique_tail_chars)
    return base


def sample_max_tokens(cfg: LoadConfig, rng: random.Random) -> int:
    """为一个请求采样输出上限。

    参数
    ----
    cfg : LoadConfig
        读取 output_len_min / output_len_max / max_tokens。
    rng : random.Random
        随机源。调用方必须保证它只在一个线程里用，或用锁保护。

    返回
    ----
    int
        本次请求的 max_tokens。范围都配 0 时返回 cfg.max_tokens。

    线程启动前预生成的原因：
        random.Random 不是线程安全的；多个 worker 同时调 randint 会让结果
        依赖调度顺序，seed 也就失去复现意义。预生成成列表后 worker 只读。
    """
    if cfg.output_len_min > 0 and cfg.output_len_max > 0:
        return rng.randint(cfg.output_len_min, cfg.output_len_max)
    return cfg.max_tokens


def _make_token_plan(cfg: LoadConfig, count: int, seed_offset: int) -> list[int]:
    """预生成某一阶段的每个请求的 max_tokens。

    参数
    ----
    cfg : LoadConfig
        输出长度配置。
    count : int
        本阶段请求数。
    seed_offset : int
        种子偏移；预热和测量用不同偏移，保证"改 warmup 数量"不会改变
        测量阶段的输出长度序列。

    返回
    ----
    list[int]
        长度为 count 的列表，下标就是请求序号。
    """
    rng = random.Random(cfg.seed + seed_offset)
    return [sample_max_tokens(cfg, rng) for _ in range(count)]


def _http_post_json(url: str, payload: dict[str, Any], api_key: str, timeout_s: float):
    """发一个 JSON POST，返回未读取的响应对象（供流式逐行读）。

    参数
    ----
    url : str
        完整地址，例如 http://host:8000/v1/chat/completions。
    payload : dict
        请求体，会被 json.dumps 编码成 UTF-8。
    api_key : str
        放进 Authorization 头。
    timeout_s : float
        单次 socket 操作超时（连接、读一块数据）。注意它不是"整个请求"的总时限。

    返回
    ----
    http.client.HTTPResponse
        调用方负责 read/readline，并在结束后 close（用 with 自动关）。

    失败行为
    --------
    抛 urllib.error.HTTPError / URLError / TimeoutError，
    由 one_request 统一转成失败结果。
    """
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    # timeout 同时作用于连接和每次读。
    return urllib.request.urlopen(request, timeout=timeout_s)


def _iter_sse_objects(response):
    """把 SSE 响应逐行解析成 JSON 对象。

    参数
    ----
    response : http.client.HTTPResponse
        urlopen 返回的流式响应。

    生成
    ----
    dict
        每一条以 "data: " 开头的 JSON；"[DONE]" 不产出，直接结束循环。

    用生成器而非一次性返回列表：
        流式响应的价值就是"边收边处理"；先读完再解析会把 TTFT 测成总耗时。
        yield 每次只交出一个对象，调用方立刻能记录首 token 时间。
    """
    while True:
        # 连接关闭时 readline 返回 b""，以此结束循环。
        raw = response.readline()
        if not raw:
            break

        # errors="replace"：编码问题不应导致整次压测失败。
        line = raw.decode("utf-8", errors="replace").strip()
        if not line or not line.startswith("data:"):
            # SSE 还可能有 event:/id:/注释行，本脚本不需要，统一跳过。
            continue

        payload = line[len("data:") :].strip()
        if payload == "[DONE]":
            break

        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            # 有些服务会在流里插入非 JSON 的心跳行；跳过比让整次请求失败更合理。
            continue

        yield obj


def _extract_delta_text(obj: dict[str, Any]) -> str:
    """从一块流式响应里取出增量文本。

    参数
    ----
    obj : dict
        单个 SSE JSON 对象。

    返回
    ----
    str
        增量内容；没有内容（例如纯 usage 块）时返回空串。

    兼容性说明
    ----------
    OpenAI/vLLM 用 choices[0].delta.content；
    个别实现用 choices[0].text（补全接口风格），这里一起兼容。
    """
    choices = obj.get("choices") or []
    if not choices:
        # 流式最后一块只带 usage，choices 是空数组，属于正常情况。
        return ""

    first = choices[0] or {}
    delta = first.get("delta") or {}
    content = delta.get("content")

    if content is None:
        content = first.get("text")

    return content or ""


def one_request(
    cfg: LoadConfig,
    prompt: str,
    index: int,
    *,
    max_tokens: int | None = None,
    phase: str = "measured",
    run_started: float | None = None,
    scheduled_at: float | None = None,
) -> RequestResult:
    """发一个请求并计时。

    参数
    ----
    cfg : LoadConfig
        压测参数（只读）。
    prompt : str
        本次请求的输入文本。闭环模式下索引不同、尾部可能不同。
    index : int
        请求序号，用于日志和 raw JSONL 定位。
    max_tokens : int | None
        本次请求的输出上限；None 表示用 cfg.max_tokens。
    phase : str
        "warmup" 或 "measured"，原样写进结果。
    run_started : float | None
        本阶段起点（perf_counter 秒），用来把 started_at 换算成相对毫秒。
        None 表示以本请求开始时刻为起点。
    scheduled_at : float | None
        计划发出时刻（perf_counter 秒）；None 表示与 started 相同。
        poisson 模式下它来自预生成的到达时刻。

    返回
    ----
    RequestResult
        成功或失败的结果；本函数不抛异常。

    个别请求失败属正常现象（限流、超时）；异常若向上传播会中断
        线程池，丢失剩余样本。
    """
    actual_max_tokens = cfg.max_tokens if max_tokens is None else max_tokens
    started = time.perf_counter()
    if run_started is None:
        run_started = started
    if scheduled_at is None:
        scheduled_at = started

    # 各 return 分支共用的字段，集中构造，新增字段只改一处。
    common = {
        "index": index,
        "max_tokens": actual_max_tokens,
        "phase": phase,
        "started_at_ms": (started - run_started) * 1000.0,
        "scheduled_at_ms": (scheduled_at - run_started) * 1000.0,
    }

    url = f"{cfg.base_url.rstrip('/')}/chat/completions"

    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": [
            # system 固定不变，配合相同前缀，服务端的前缀缓存才有机会命中。
            {"role": "system", "content": "你是运维分析助手，回答尽量简短。"},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": actual_max_tokens,
        "temperature": cfg.temperature,
        "stream": cfg.stream,
    }
    if cfg.stream and cfg.include_usage:
        # stream_options 是 OpenAI 的扩展字段：要求最后一块返回 usage，
        # 否则流式响应里没有精确 token 数，只能按块计数估算。
        payload["stream_options"] = {"include_usage": True}

    first_token_at: float | None = None
    completion_tokens = 0
    prompt_tokens = 0
    token_source = "estimated"
    chunks = 0
    text_chars = 0

    try:
        with _http_post_json(url, payload, cfg.api_key, cfg.timeout_s) as response:
            if not cfg.stream:
                # 非流式：一次读完。此时无法拆分首 token，TTFT 记作总耗时。
                body = json.loads(response.read().decode("utf-8", errors="replace"))
                ended = time.perf_counter()
                usage = body.get("usage") or {}
                text = ""
                choices = body.get("choices") or []
                if choices:
                    text = ((choices[0] or {}).get("message") or {}).get(
                        "content"
                    ) or ""
                completion_tokens = int(usage.get("completion_tokens") or 0)
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                token_source = "usage" if completion_tokens else "estimated"
                if not completion_tokens:
                    # 没有 usage 时，用"字符数/2"粗估中文 token：
                    # 中文一个字大约 1–2 token，除以 2 是保守下界，报告里会标明估算。
                    completion_tokens = max(1, len(text) // 2)
                return RequestResult(
                    ok=True,
                    ttft_ms=(ended - started) * 1000.0,
                    total_ms=(ended - started) * 1000.0,
                    completion_tokens=completion_tokens,
                    prompt_tokens=prompt_tokens,
                    token_source=token_source,
                    **common,
                )

            # 流式：逐块读，第一块非空文本就是 TTFT 的时间点。
            for obj in _iter_sse_objects(response):
                now = time.perf_counter()
                delta_text = _extract_delta_text(obj)
                if delta_text:
                    chunks += 1
                    text_chars += len(delta_text)
                    if first_token_at is None:
                        first_token_at = now

                usage = obj.get("usage") or {}
                if usage:
                    # 以服务端最后给出的 usage 为准，它会覆盖之前的估算。
                    completion_tokens = int(
                        usage.get("completion_tokens") or completion_tokens
                    )
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    token_source = "usage"

            ended = time.perf_counter()

    except urllib.error.HTTPError as exc:
        # HTTPError 本身也是响应对象，读取 body 才能看到服务端的报错原因。
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        return RequestResult(
            ok=False,
            ttft_ms=None,
            total_ms=(time.perf_counter() - started) * 1000.0,
            completion_tokens=0,
            prompt_tokens=0,
            token_source="estimated",
            error=f"HTTP {exc.code}: {detail}",
            **common,
        )
    except Exception as exc:  # noqa: BLE001 —— 压测器必须兜住一切，避免线程池被单个请求打断
        return RequestResult(
            ok=False,
            ttft_ms=None,
            total_ms=(time.perf_counter() - started) * 1000.0,
            completion_tokens=0,
            prompt_tokens=0,
            token_source="estimated",
            error=f"{type(exc).__name__}: {str(exc)[:300]}",
            **common,
        )

    if token_source != "usage":
        # 没有 usage 时用块数近似 token 数：vLLM 默认一个块一个 token，
        # 其他实现可能合并多个 token，误差在报告里如实标注。
        completion_tokens = max(1, chunks)
        # 输入 token 用"字符数/2"估算，理由同上。
        prompt_tokens = max(1, len(prompt) // 2)

    total_ms = (ended - started) * 1000.0
    ttft_ms = (
        ((first_token_at - started) * 1000.0) if first_token_at is not None else None
    )

    return RequestResult(
        ok=True,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        completion_tokens=completion_tokens,
        prompt_tokens=prompt_tokens,
        token_source=token_source,
        **common,
    )


def _tpot_ms(result: RequestResult) -> float | None:
    """算单个请求的 TPOT；样本不足时返回 None。

    参数
    ----
    result : RequestResult
        成功的请求结果。

    返回
    ----
    float | None
        毫秒/token；首 token 缺失或输出不足 2 个 token 时返回 None。

    用 (n-1) 而非 n：
        第一个 token 的耗时已经算进 TTFT 了，再除一次会把它重复计入。
    """
    if not result.ok or result.ttft_ms is None:
        return None
    if result.completion_tokens <= 1:
        return None

    return max(0.0, (result.total_ms - result.ttft_ms) / (result.completion_tokens - 1))


def _passes_ttft(result: RequestResult, cfg: LoadConfig) -> bool:
    """请求是否满足 TTFT SLO。

    参数
    ----
    result : RequestResult
        单个结果。
    cfg : LoadConfig
        读取 slo_ttft_ms。

    返回
    ----
    bool
        True 表示成功且 TTFT 在阈值内；失败请求一律 False。
    """
    if not result.ok or result.ttft_ms is None:
        return False
    return result.ttft_ms <= cfg.slo_ttft_ms


def _passes_all(result: RequestResult, cfg: LoadConfig) -> bool:
    """请求是否满足所有已启用的 SLO。

    E2E / TPOT 的 SLO 为 0 时视为未启用，不参与判定；
    TTFT 永远参与，因为它是默认的 goodput 口径。
    """
    if not _passes_ttft(result, cfg):
        return False
    if cfg.slo_e2e_ms > 0 and result.total_ms > cfg.slo_e2e_ms:
        return False
    if cfg.slo_tpot_ms > 0:
        tpot = _tpot_ms(result)
        if tpot is None or tpot > cfg.slo_tpot_ms:
            return False
    return True


# ── 运行阶段 ──────────────────────────────────────────────────────────


def _run_phase(
    cfg: LoadConfig,
    count: int,
    phase: str,
    token_plan: list[int],
    on_result: Callable[[RequestResult], None] | None = None,
) -> list[RequestResult]:
    """跑一个阶段（warmup 或 measured）的 count 个请求。

    参数
    ----
    cfg : LoadConfig
        压测参数。
    count : int
        本阶段请求数；<=0 时直接返回空列表。
    phase : str
        "warmup" / "measured"，写进每个结果。
    token_plan : list[int]
        预生成的本阶段 max_tokens 列表，长度必须 >= count。
    on_result : Callable[[RequestResult], None] | None
        每个请求结束时的回调，用于写 raw JSONL。
        回调可能被多个线程同时调用，调用方需要自己保证线程安全
        （CLI 里用 list.append，在 CPython 下是原子操作）。

    返回
    ----
    list[RequestResult]
        按完成顺序排列，不是请求序号顺序；用 index 字段定位。
    """
    if count <= 0:
        return []

    results: list[RequestResult] = []
    lock = threading.Lock()
    run_started = time.perf_counter()

    def record(result: RequestResult) -> None:
        """先落结果，再回调；回调放在锁外，避免慢回调阻塞其他 worker。"""
        with lock:
            results.append(result)
        if on_result is not None:
            on_result(result)

    def execute(index: int, scheduled_at: float) -> None:
        prompt = build_prompt_for_request(cfg, index)
        result = one_request(
            cfg,
            prompt,
            index,
            max_tokens=token_plan[index],
            phase=phase,
            run_started=run_started,
            scheduled_at=scheduled_at,
        )
        record(result)

    if cfg.arrival == "closed":
        counter = itertools.count()

        def worker() -> None:
            while True:
                # next(counter) 在 CPython 中是原子的，但领号与越界判断不是；
                # 用锁包住领号区间，避免多个线程拿到同一序号。
                with lock:
                    index = next(counter)
                    if index >= count:
                        return
                # 闭环模式下计划时刻即拿号时刻，客户端排队近似为 0。
                execute(index, time.perf_counter())

        with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
            # 退出 with 时 shutdown(wait=True)，保证所有 worker 收尾后再统计。
            list(pool.map(lambda _: worker(), range(cfg.concurrency)))

        return results

    # ── poisson：主线程按指数间隔提交，线程池负责并发 ──
    # 泊松过程的到达间隔服从指数分布，rate 越大请求越密。
    # 用独立的 Random 和种子偏移 104729（一个素数），避免与 token_plan 的
    # 随机序列耦合：改输出长度配置不应该改变到达时刻。
    arrival_rng = random.Random(cfg.seed + 104729)
    schedule: list[float] = []
    offset = 0.0
    for _ in range(count):
        offset += arrival_rng.expovariate(cfg.rate)
        schedule.append(run_started + offset)

    with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
        futures = []
        for index, planned_at in enumerate(schedule):
            delay = planned_at - time.perf_counter()
            if delay > 0:
                # 主线程负责节拍；如果落后了（delay<=0）就直接补发，
                # 落后的时间会体现在 client_wait_ms 里。
                time.sleep(delay)
            futures.append(pool.submit(execute, index, planned_at))

        # 等待所有请求结束（one_request 已兜住请求级异常）。
        for future in futures:
            future.result()

    return results


def run_load(
    cfg: LoadConfig,
    on_result: Callable[[RequestResult], None] | None = None,
) -> LoadReport:
    """按配置跑完预热和测量，返回汇总报告。

    参数
    ----
    cfg : LoadConfig
        压测参数；函数开始前会调用 validate()。
    on_result : Callable[[RequestResult], None] | None
        每个请求结束时的回调；warmup 和 measured 都会回调。
        CLI 用它写 raw JSONL，测试用它断言样本数。

    返回
    ----
    LoadReport
        可直接序列化为 JSON 的报告对象。

    并发模型
    --------
    closed：起 concurrency 个线程，每个线程循环领取下一个请求序号，
    直到 requests 发完。任意时刻在途请求数不超过 concurrency。

    poisson：主线程按到达时刻提交，线程池大小仍是 concurrency；
    如果到达率超过处理能力，请求会先在客户端线程池排队，
    这段等待由 client_wait_ms 单独统计，不会混进 TTFT。

    预热与测量分开跑的原因：
        预热要触发的 CUDA graph / 前缀缓存是"第一次才有"的成本；
        混在一起会让 P95 被前几个样本拉高，而且不同并发点被拉高的幅度不同。
    """
    cfg.validate()

    # 预热结果不参与统计，但仍通过 on_result 写入 raw JSONL，
    # 保留原始错误便于排查。
    warmup_results: list[RequestResult] = []
    if cfg.warmup > 0:
        warmup_plan = _make_token_plan(cfg, cfg.warmup, seed_offset=0)
        warmup_results = _run_phase(cfg, cfg.warmup, "warmup", warmup_plan, on_result)

    measured_plan = _make_token_plan(cfg, cfg.requests, seed_offset=1)

    # 服务端指标只在测量窗口采样：预热会填充前缀缓存，
    # 把预热算进去会把命中率算得虚高。
    sampler: MetricsSampler | None = None
    if cfg.metrics_url:
        sampler = MetricsSampler(
            make_url_fetcher(cfg.metrics_url),
            interval_s=cfg.metrics_interval_s,
        )
        sampler.start()

    try:
        started = time.perf_counter()
        measured = _run_phase(cfg, cfg.requests, "measured", measured_plan, on_result)
        wall_s = time.perf_counter() - started
    finally:
        # 即使压测中途抛异常，也要停掉采样线程，避免阻塞进程退出。
        if sampler is not None:
            sampler.stop()

    metrics = sampler.summary() if sampler is not None else None

    ok_results = [r for r in measured if r.ok]
    ttfts = [r.ttft_ms for r in ok_results if r.ttft_ms is not None]
    totals = [r.total_ms for r in ok_results]
    tpots = [v for v in (_tpot_ms(r) for r in ok_results) if v is not None]

    good_ttft = [r for r in ok_results if _passes_ttft(r, cfg)]
    good_all = [r for r in ok_results if _passes_all(r, cfg)]
    good_e2e = (
        None
        if cfg.slo_e2e_ms <= 0
        else [r for r in ok_results if r.total_ms <= cfg.slo_e2e_ms]
    )
    dead_work = [r for r in ok_results if not _passes_all(r, cfg)]

    completion_tokens = sum(r.completion_tokens for r in ok_results)
    prompt_tokens = sum(r.prompt_tokens for r in ok_results)

    summary: dict[str, Any] = {
        "requests": cfg.requests,
        "warmup_requests": cfg.warmup,
        "warmup_failed": sum(1 for r in warmup_results if not r.ok),
        "ok": len(ok_results),
        "failed": len(measured) - len(ok_results),
        # 成功率用"成功数/计划数"，而不是"成功数/实际发出数"，
        # 这样线程异常导致的漏发也会体现在数字里。
        "success_rate": len(ok_results) / cfg.requests if cfg.requests else 0.0,
        "goodput": len(good_ttft),
        "goodput_rate": len(good_ttft) / cfg.requests if cfg.requests else 0.0,
        "goodput_e2e": None if good_e2e is None else len(good_e2e),
        "goodput_rate_e2e": (
            None
            if good_e2e is None or not cfg.requests
            else len(good_e2e) / cfg.requests
        ),
        "goodput_all": len(good_all),
        "goodput_rate_all": len(good_all) / cfg.requests if cfg.requests else 0.0,
        "goodput_tokens": sum(r.completion_tokens for r in good_all),
        "dead_work_tokens": sum(r.completion_tokens for r in dead_work),
        "ttft_ms": summarize(ttfts),
        "total_ms": summarize(totals),
        "tpot_ms": summarize(tpots),
        "client_wait_ms": summarize(
            [r.started_at_ms - r.scheduled_at_ms for r in measured]
        ),
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        # 吞吐按"输出 token / 墙钟秒"算；输入 token 单独列，方便算成本。
        "output_tokens_per_s": (completion_tokens / wall_s) if wall_s > 0 else 0.0,
        "requests_per_s": (len(ok_results) / wall_s) if wall_s > 0 else 0.0,
        # 任一样本为估算即整体标 estimated，避免误报为精确值。
        "token_source": (
            "usage"
            if ok_results and all(r.token_source == "usage" for r in ok_results)
            else "estimated"
        ),
        "slo_ttft_ms": cfg.slo_ttft_ms,
        "slo_e2e_ms": cfg.slo_e2e_ms,
        "slo_tpot_ms": cfg.slo_tpot_ms,
    }

    # 失败样例：测量阶段优先，剩的位置补预热错误（带 [warmup] 前缀）。
    # 这样 test_all_failures_are_counted 里 errors[0] 仍然是测量样本的 HTTP 500。
    errors = [r.error for r in measured if not r.ok][:5]
    if len(errors) < 5:
        warmup_errors = [f"[warmup] {r.error}" for r in warmup_results if not r.ok]
        errors += warmup_errors[: 5 - len(errors)]

    return LoadReport(
        config=asdict(cfg),
        wall_s=wall_s,
        summary=summary,
        errors=errors,
        metrics=metrics,
    )


# ── 报告输出 ──────────────────────────────────────────────────────────


def _optional_pair(value: Any, rate: Any) -> str:
    """把 (数量, 比例) 渲染成 "n (xx.x%)"；None 表示 SLO 未启用。"""
    if value is None:
        return "-（未启用）"
    if rate is None:
        return str(value)
    return f"{value} ({rate:.1%})"


def report_to_markdown(report: LoadReport) -> str:
    """把报告渲染成一段 Markdown，方便直接贴进交接文档。

    参数
    ----
    report : LoadReport
        run_load 的返回值。

    返回
    ----
    str
        包含配置表、指标表、服务端指标（可选）和错误样例的 Markdown 文本。
    """
    cfg = report.config
    s = report.summary
    ttft = s["ttft_ms"]
    total = s["total_ms"]
    tpot = s["tpot_ms"]
    wait = s["client_wait_ms"]

    lines = [
        "# M0 压测报告",
        "",
        "## 配置",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 端点 | `{cfg['base_url']}` |",
        f"| 模型 | `{cfg['model']}` |",
        f"| 并发 | {cfg['concurrency']} |",
        f"| 请求数（测量） | {cfg['requests']} |",
        f"| 预热请求数 | {cfg['warmup']} |",
        f"| max_tokens | {cfg['max_tokens']} |",
        f"| 输出长度范围 | {cfg['output_len_min']}–{cfg['output_len_max']} |",
        f"| 输入字符数 | {cfg['prompt_chars']} |",
        f"| 共享前缀 / 唯一尾部 | {cfg['prefix_chars']} / {cfg['unique_tail_chars']} |",
        f"| 到达模式 | {cfg['arrival']}（rate={cfg['rate']}） |",
        f"| 流式 | {cfg['stream']} |",
        f"| SLO（TTFT / E2E / TPOT） | {cfg['slo_ttft_ms']} / {cfg['slo_e2e_ms']} / {cfg['slo_tpot_ms']} ms |",
        "",
        "## 结果",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 墙钟时间 | {report.wall_s:.2f} s |",
        f"| 成功 / 失败 | {s['ok']} / {s['failed']} |",
        f"| 成功率 | {s['success_rate']:.1%} |",
        f"| Goodput（TTFT ≤ SLO） | {s['goodput']} ({s['goodput_rate']:.1%}) |",
        f"| Goodput（E2E ≤ SLO） | {_optional_pair(s.get('goodput_e2e'), s.get('goodput_rate_e2e'))} |",
        f"| Goodput（全部 SLO） | {s['goodput_all']} ({s['goodput_rate_all']:.1%}) |",
        f"| Goodput tokens | {s['goodput_tokens']} |",
        f"| Dead-work tokens | {s['dead_work_tokens']} |",
        f"| TTFT 均值 / P50 / P95 / P99 | {ttft['mean']:.1f} / {ttft['p50']:.1f} / {ttft['p95']:.1f} / {ttft['p99']:.1f} ms |",
        f"| 总延迟 均值 / P50 / P95 / P99 | {total['mean']:.1f} / {total['p50']:.1f} / {total['p95']:.1f} / {total['p99']:.1f} ms |",
        f"| TPOT 均值 / P95 | {tpot['mean']:.1f} / {tpot['p95']:.1f} ms |",
        f"| 客户端排队 P95 | {wait['p95']:.1f} ms |",
        f"| 输出吞吐 | {s['output_tokens_per_s']:.1f} tokens/s |",
        f"| 请求吞吐 | {s['requests_per_s']:.2f} req/s |",
        f"| 输出 token 总数 | {s['completion_tokens']} |",
        f"| token 计数来源 | {s['token_source']} |",
        "",
        "> 口径说明：TTFT 只在流式模式下可测；非流式请求的 TTFT 等于总耗时。",
        "> `token_source=estimated` 表示服务端没有返回 usage，token 数由块数/字符数估算。",
        "> `goodput_all` 要求 TTFT、E2E、TPOT 三个 SLO 全部满足（未启用的跳过）。",
        "",
    ]

    if report.metrics:
        lines += ["## 服务端指标", "", "| 指标 | 值 |", "|---|---|"]
        hit = report.metrics.get("prefix_cache_hit_rate")
        lines.append(
            f"| 前缀缓存命中率 | {hit:.1%} |"
            if hit is not None
            else "| 前缀缓存命中率 | -（未采到） |"
        )
        for name, value in sorted((report.metrics.get("gauges_max") or {}).items()):
            lines.append(f"| {name} 峰值 | {value:.2f} |")
        for name, value in sorted((report.metrics.get("counters_delta") or {}).items()):
            lines.append(f"| {name} 增量 | {value:.2f} |")
        metric_errors = report.metrics.get("errors") or []
        if metric_errors:
            lines.append(f"| 采样错误 | `{metric_errors[0]}` |")
        lines.append("")

    if report.errors:
        lines += ["## 错误样例", ""]
        lines += [f"- `{err}`" for err in report.errors]
        lines.append("")

    return "\n".join(lines)


def _ensure_parent(path: str) -> None:
    """确保输出文件的父目录存在。

    参数
    ----
    path : str
        目标文件路径；没有父目录（例如 "out.json"）时什么都不做。

    缺少父目录时 --output runs/m0/c1.json 会抛 FileNotFoundError，
        压测可能已运行很久，不应在写报告时因目录缺失而失败。
    """
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def main(argv: list[str] | None = None) -> int:
    """命令行入口。

    参数
    ----
    argv : list[str] | None
        参数列表；None 表示从 sys.argv 读取（正常命令行调用）。
        测试里传一个列表，就能在不启动子进程的情况下测参数解析。

    返回
    ----
    int
        进程退出码：0 表示压测完成（即使有请求失败），2 表示参数错误。
    """
    parser = argparse.ArgumentParser(
        description="M0 基线压测：测 TTFT / TPOT / 吞吐 / 多 SLO Goodput",
    )
    parser.add_argument(
        "--base-url", default=DEFAULT_BASE_URL, help="OpenAI 兼容根地址，含 /v1"
    )
    parser.add_argument("--model", required=True, help="模型名，必须与服务端一致")
    parser.add_argument(
        "--api-key", default="EMPTY", help="Bearer token；本地服务随便填"
    )
    parser.add_argument("--concurrency", type=int, default=4, help="并发请求数")
    parser.add_argument("--requests", type=int, default=16, help="总请求数")
    parser.add_argument(
        "--max-tokens", type=int, default=128, help="每次生成的最大 token 数"
    )
    parser.add_argument(
        "--prompt-chars", type=int, default=800, help="输入提示词字符数（近似）"
    )
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="单次 HTTP 超时（秒）"
    )
    parser.add_argument(
        "--slo-ttft-ms",
        type=float,
        default=DEFAULT_SLO_TTFT_MS,
        help="TTFT SLO（毫秒）",
    )
    parser.add_argument(
        "--slo-e2e-ms", type=float, default=0.0, help="总延迟 SLO（毫秒）；0 关闭"
    )
    parser.add_argument(
        "--slo-tpot-ms", type=float, default=0.0, help="TPOT SLO（毫秒/token）；0 关闭"
    )
    parser.add_argument(
        "--no-stream", action="store_true", help="关闭流式（TTFT 将退化为总耗时）"
    )
    parser.add_argument(
        "--no-usage", action="store_true", help="不请求 usage（兼容不支持的后端）"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="采样温度，压测建议 0"
    )
    parser.add_argument(
        "--warmup", type=int, default=DEFAULT_WARMUP, help="预热请求数，不计入统计"
    )
    parser.add_argument(
        "--output-len-min",
        type=int,
        default=0,
        help="输出长度采样下界；0 表示固定用 max_tokens",
    )
    parser.add_argument(
        "--output-len-max",
        type=int,
        default=0,
        help="输出长度采样上界；0 表示固定用 max_tokens",
    )
    parser.add_argument(
        "--prefix-chars",
        type=int,
        default=0,
        help="共享前缀字符数；0 表示用 prompt-chars",
    )
    parser.add_argument(
        "--unique-tail-chars",
        type=int,
        default=0,
        help="每请求唯一尾部字符数；0 表示不加",
    )
    parser.add_argument(
        "--arrival", choices=("closed", "poisson"), default="closed", help="到达模型"
    )
    parser.add_argument(
        "--rate", type=float, default=0.0, help="poisson 到达率（req/s）"
    )
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument(
        "--metrics-url", default="", help="vLLM /metrics 地址；空表示不采样"
    )
    parser.add_argument(
        "--metrics-interval-s", type=float, default=0.5, help="metrics 采样间隔（秒）"
    )
    parser.add_argument("--output", help="把 JSON 报告写到这个路径")
    parser.add_argument("--markdown", help="把 Markdown 报告写到这个路径")
    parser.add_argument("--raw-out", help="把每请求结果写成 JSONL（含 warmup）")

    args = parser.parse_args(argv)

    cfg = LoadConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        concurrency=args.concurrency,
        requests=args.requests,
        max_tokens=args.max_tokens,
        prompt_chars=args.prompt_chars,
        timeout_s=args.timeout,
        slo_ttft_ms=args.slo_ttft_ms,
        slo_e2e_ms=args.slo_e2e_ms,
        slo_tpot_ms=args.slo_tpot_ms,
        stream=not args.no_stream,
        include_usage=not args.no_usage,
        temperature=args.temperature,
        warmup=args.warmup,
        output_len_min=args.output_len_min,
        output_len_max=args.output_len_max,
        prefix_chars=args.prefix_chars,
        unique_tail_chars=args.unique_tail_chars,
        arrival=args.arrival,
        rate=args.rate,
        seed=args.seed,
        metrics_url=args.metrics_url,
        metrics_interval_s=args.metrics_interval_s,
    )

    try:
        cfg.validate()
    except ValueError as exc:
        # 参数错误用退出码 2，和"压测跑完但有失败请求"区分开。
        print(f"参数错误：{exc}")
        return 2

    # raw JSONL 在回调里逐条收集；不用在 run_load 里返回大列表，
    # 避免报告对象和原始样本耦合。
    raw_results: list[RequestResult] = []
    report = run_load(cfg, on_result=raw_results.append)
    markdown = report_to_markdown(report)

    print(markdown)

    if args.output:
        _ensure_parent(args.output)
        with open(args.output, "w", encoding="utf-8") as fh:
            # ensure_ascii=False：中文原样写入，方便人看；
            # indent=2：报告要进 git，格式化后 diff 更可读。
            json.dump(asdict(report), fh, ensure_ascii=False, indent=2)

    if args.markdown:
        _ensure_parent(args.markdown)
        with open(args.markdown, "w", encoding="utf-8") as fh:
            fh.write(markdown)

    if args.raw_out:
        _ensure_parent(args.raw_out)
        with open(args.raw_out, "w", encoding="utf-8") as fh:
            for result in raw_results:
                # JSONL：一行一个 JSON，方便后续用脚本逐条分析；
                # 顺序是完成顺序，用 index 字段还原请求序号。
                fh.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")

    return 0


if __name__ == "__main__":
    # 被 import 时不执行，测试可安全导入。
    raise SystemExit(main())
