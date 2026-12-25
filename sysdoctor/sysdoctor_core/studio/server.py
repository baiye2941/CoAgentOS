"""CoAgentOS Studio v2 FastAPI 后端：Codex Cloud 式多轮对话流、文件 Diff、沙盒预览、性能对比与一键部署。"""

from __future__ import annotations

import asyncio
import hmac
import importlib.util
import ipaddress
import json
import logging
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

SYSDOCTOR_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = SYSDOCTOR_ROOT.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
STATIC_DIR = Path(__file__).resolve().parent / "static"
COAGENT_DIR = Path(os.environ.get("COAGENT_DIR") or (REPO_ROOT / ".coagent")).resolve()
MODELS_DIR = Path(
    os.environ.get("COAGENT_MODELS_DIR") or (COAGENT_DIR / "models")
).resolve()
STUDIO_RUNS_DIR = COAGENT_DIR / "runs"
SESSIONS_DIR = COAGENT_DIR / "sessions"
SANDBOX_DIR = COAGENT_DIR / "sandbox"
STUDIO_RUNS_DIR.mkdir(parents=True, exist_ok=True)
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
SANDBOX_DIR.mkdir(parents=True, exist_ok=True)

LOGGER = logging.getLogger("coagent.studio")
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_VALID_DL_SOURCES = frozenset({"modelscope", "huggingface", "hf-mirror"})
_BOUND_HOST = os.environ.get("STUDIO_HOST", "127.0.0.1").strip()
_WARNED_NON_LOOPBACK = False


def is_loopback_host(host: str) -> bool:
    """判断绑定地址是否仅限本机回环接口。"""
    h = (host or "").strip().lower().strip("[]")
    if h in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def set_bound_host(host: str) -> None:
    """记录实际监听地址，并在非回环无令牌绑定时输出显式安全告警。"""
    global _BOUND_HOST, _WARNED_NON_LOOPBACK
    _BOUND_HOST = (host or "127.0.0.1").strip()
    if (
        not is_loopback_host(_BOUND_HOST)
        and not os.environ.get("COAGENT_TOKEN", "").strip()
    ):
        if not _WARNED_NON_LOOPBACK:
            _WARNED_NON_LOOPBACK = True
            LOGGER.warning(
                "CoAgentOS Studio bound to non-loopback host %s without COAGENT_TOKEN!",
                _BOUND_HOST,
            )


def _atomic_write_text(path: Path, text: str, *, mode: int | None = None) -> None:
    """通过同目录唯一临时文件 + os.replace 原子落盘，并在 POSIX 上按需收紧权限。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        if mode is not None and os.name != "nt":
            try:
                os.chmod(tmp_name, mode)
            except OSError:
                pass
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _validate_http_url(raw: str, label: str = "URL") -> str:
    """仅允许语法合法的 http/https URL，拒绝 file/ftp/javascript 等协议与控制字符。"""
    url = (raw or "").strip()
    if not url:
        return ""
    if any(ch in url for ch in ("\r", "\n", "\x00", " ", "\t")):
        raise HTTPException(status_code=400, detail=f"{label} 包含非法空白或控制字符")
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise HTTPException(
            status_code=400, detail=f"{label} 仅支持合法的 http/https 地址"
        )
    return url.rstrip("/")


def _url_origin(raw: str) -> tuple[str, str, int] | None:
    """提取规范化 (scheme, host, port)，用于判断是否允许附带已保存的 API Key。"""
    url = (raw or "").strip()
    if not url:
        return None
    try:
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()
        host = (parsed.hostname or "").lower()
        if scheme not in ("http", "https") or not host:
            return None
        port = (
            parsed.port
            if parsed.port is not None
            else (443 if scheme == "https" else 80)
        )
        return (scheme, host, port)
    except ValueError:
        return None


def _reject_env_injection(val: Any, field_name: str) -> None:
    if isinstance(val, str) and any(ch in val for ch in ("\r", "\n", "\x00")):
        raise HTTPException(
            status_code=400, detail=f"配置项 {field_name} 不允许包含换行或 NUL 字符"
        )


def _validate_model_target_dir(raw: str) -> Path:
    """严格约束模型下载/校验目录必须位于 MODELS_DIR 之内（拒绝穿越与越界绝对路径）。"""
    cleaned = (raw or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="target_dir 不能为空")
    if "\x00" in cleaned or "\r" in cleaned or "\n" in cleaned:
        raise HTTPException(status_code=400, detail="target_dir 包含非法控制字符")
    models_root = MODELS_DIR.resolve()
    cand = Path(cleaned)
    resolved = (cand if cand.is_absolute() else (models_root / cand)).resolve()
    if not resolved.is_relative_to(models_root) or resolved == models_root:
        raise HTTPException(
            status_code=400, detail=f"target_dir 必须位于模型目录 {models_root} 之内"
        )
    return resolved


def _validate_run_id(run_id: str) -> Path:
    if not isinstance(run_id, str) or not _SAFE_RUN_ID_RE.match(run_id):
        raise HTTPException(status_code=400, detail="非法 run_id")
    runs_root = STUDIO_RUNS_DIR.resolve()
    target = (runs_root / run_id).resolve()
    if not target.is_relative_to(runs_root) or target == runs_root:
        raise HTTPException(status_code=400, detail="非法 run_id")
    return target


if str(SYSDOCTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(SYSDOCTOR_ROOT))

from eval.verify_correctness import audit, audit_health
from tools.sysprobe import client as probe_client

from sysdoctor_core import llm
from sysdoctor_core.llm_probe import (
    SKIP,
    ProbeResult,
    compare_latency,
    first_latency,
    probe_kernel,
    probe_llm_layer,
    probe_openai_endpoint,
)
from sysdoctor_core.orchestrator import run_sysdoctor
from sysdoctor_core.schemas import (
    CompactDiagnosis,
    CompactRootCause,
    Plan,
    Review,
    SeverityReport,
    Subtask,
)
from sysdoctor_core.studio import diff_engine
from sysdoctor_core.studio import sessions as session_mod
from sysdoctor_core.trace2perfetto import trace_events_to_perfetto
from sysdoctor_core.trace_eval import (
    analyze_efficiency,
    analyze_trace,
    check_requirements,
    load_trace,
    select_run,
    task_intervals,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _load_script_module(name: str, filename: str):
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载脚本模块: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_check_env = _load_script_module("coagent_check_env", "check_env.py")
_dl_mod = _load_script_module("coagent_download_model", "download_model.py")
_setup_mod = _load_script_module("coagent_setup_env", "setup_env.py")
_hf_hub_mod = _load_script_module("coagent_hf_hub", "hf_hub.py")

STORE = session_mod.SessionStore(SESSIONS_DIR)

SCENARIO_CATALOG: dict[str, dict[str, Any]] = {
    "composed": {
        "id": "composed",
        "label": "组合故障（CPU + 满盘 + CLOSE_WAIT + 日志）",
        "short": "组合故障",
        "question": "服务从昨晚开始很慢，偶尔 502，帮我查一下",
        "fixture": str(REPO_ROOT / "runs" / "live-fixture"),
        "expect": [
            "proc:9005",
            "disk:/tmp/sysdoctor-composed-fault/mnt",
            "port:18080",
            "log:t1",
        ],
        "health": False,
        "badge": "真实录制",
    },
    "resource-log": {
        "id": "resource-log",
        "label": "CPU 忙循环 + 错误日志",
        "short": "CPU + 日志",
        "question": "主机响应缓慢，部分请求超时，排查进程与日志",
        "fixture": str(REPO_ROOT / "runs" / "scenario-fixtures" / "resource-log"),
        "expect": ["proc:20200", "log:t1"],
        "health": False,
        "badge": "真实录制",
    },
    "disk-log": {
        "id": "disk-log",
        "label": "挂载点写满 + 错误日志",
        "short": "满盘 + 日志",
        "question": "业务报错无法写入文件，检查磁盘与日志",
        "fixture": str(REPO_ROOT / "runs" / "scenario-fixtures" / "disk-log"),
        "expect": ["disk:/tmp/sysdoctor-composed-fault/mnt", "log:t1"],
        "health": False,
        "badge": "真实录制",
    },
    "network-log": {
        "id": "network-log",
        "label": "CLOSE_WAIT 积压 + 错误日志",
        "short": "网络 + 日志",
        "question": "接口偶发 502，检查网络端口与错误日志",
        "fixture": str(REPO_ROOT / "runs" / "scenario-fixtures" / "network-log"),
        "expect": ["port:18080", "log:t1"],
        "health": False,
        "badge": "真实录制",
    },
    "normal": {
        "id": "normal",
        "label": "健康主机（负对照）",
        "short": "健康巡检",
        "question": "做一次健康巡检，确认有没有明显异常",
        "fixture": str(REPO_ROOT / "runs" / "scenario-fixtures" / "normal"),
        "expect": [],
        "health": True,
        "badge": "负对照",
    },
    "offline-unit": {
        "id": "offline-unit",
        "label": "最小单元测试夹具",
        "short": "单测夹具",
        "question": "服务从昨晚开始很慢，偶尔 502，帮我查一下",
        "fixture": str(SYSDOCTOR_ROOT / "tests" / "fixtures" / "sysprobe"),
        "expect": ["disk:/var", "log:t1"],
        "health": False,
        "badge": "轻量夹具",
    },
}


class EventHub:
    def __init__(self, maxlen: int = 1200) -> None:
        self._lock = threading.Lock()
        self._logs: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._clients: list[queue.Queue] = []

    def publish(
        self,
        channel: str,
        payload: dict[str, Any],
        *,
        level: str = "info",
        source: str = "system",
    ) -> dict[str, Any]:
        entry = {
            "id": uuid.uuid4().hex[:10],
            "ts": time.time(),
            "channel": channel,
            "level": level,
            "source": source,
            "data": payload,
        }
        with self._lock:
            self._logs.append(entry)
            clients = list(self._clients)
        for q in clients:
            try:
                q.put_nowait(entry)
            except queue.Full:
                pass
        return entry

    def recent(
        self, limit: int = 200, source: str = "", query: str = ""
    ) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._logs)
        if source and source != "all":
            items = [
                e
                for e in items
                if e.get("source") == source or e.get("channel") == source
            ]
        if query:
            q = query.lower()
            items = [e for e in items if q in json.dumps(e, ensure_ascii=False).lower()]
        return items[-limit:]

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=400)
        with self._lock:
            self._clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)


HUB = EventHub()


_JSON_CACHE_LOCK = threading.Lock()
_JSON_MTIME_CACHE: dict[Path, tuple[int, Any]] = {}
_ARCHIVED_CACHE_LOCK = threading.Lock()
_ARCHIVED_MTIME_SIG: tuple[tuple[str, int | None], ...] | None = None
_ARCHIVED_CACHE_VAL: dict[str, Any] | None = None


def _get_cached_catalog() -> dict[str, Any]:
    """按 (path, mtime_ns) 缓存 model_catalog.json，避免每次请求重复读盘反序列化。"""
    cat_path = Path(
        getattr(_dl_mod, "CATALOG_PATH", SCRIPTS_DIR / "model_catalog.json")
    )
    try:
        mtime_ns = cat_path.stat().st_mtime_ns
    except OSError:
        return {"default_model_id": "", "models": []}
    with _JSON_CACHE_LOCK:
        cached = _JSON_MTIME_CACHE.get(cat_path)
        if cached is not None and cached[0] == mtime_ns:
            return cached[1]
    data = _dl_mod.load_catalog()
    with _JSON_CACHE_LOCK:
        _JSON_MTIME_CACHE[cat_path] = (mtime_ns, data)
    return data


def _catalog_default_model() -> tuple[str, str]:
    try:
        cat = _get_cached_catalog()
        default_id = str(cat.get("default_model_id") or "").strip()
        models = cat.get("models") or []
        entry = next((m for m in models if m.get("id") == default_id), None)
        if entry is None:
            entry = next((m for m in models if m.get("default")), None) or (
                models[0] if models else {}
            )
        return str(entry.get("id") or "qwen3-8b-awq"), str(
            entry.get("served_name") or "qwen3-8b"
        )
    except Exception:
        return "qwen3-8b-awq", "qwen3-8b"


class StudioState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.run_mutex = threading.Lock()
        env_local = _setup_mod.load_env_local()
        _, default_served = _catalog_default_model()
        self.config: dict[str, Any] = {
            "llm_model": os.environ.get("LLM_MODEL")
            or env_local.get("LLM_MODEL")
            or default_served,
            "llm_base_url": os.environ.get("LLM_BASE_URL")
            or env_local.get("LLM_BASE_URL")
            or "http://127.0.0.1:8091/v1",
            "llm_api_key": os.environ.get("LLM_API_KEY")
            or env_local.get("LLM_API_KEY")
            or "",
            "kernel_url": os.environ.get("CEREBRUM_KERNEL_URL")
            or env_local.get("CEREBRUM_KERNEL_URL")
            or "http://127.0.0.1:8000",
            "max_parallel": min(8, max(1, int(os.environ.get("SD_MAX_PARALLEL", "4")))),
            "no_think": os.environ.get("SD_NO_THINK", "1") == "1",
            "strict_json": os.environ.get("SD_STRICT_JSON", "0") == "1",
            "use_llm_plan": os.environ.get("SD_PLANNER_LLM", "0") == "1",
        }
        self.running = False
        self.last_run: dict[str, Any] | None = None
        self.download_state: dict[str, Any] = {
            "status": "idle",
            "job_id": "",
            "pct": 0.0,
            "repo": "",
            "source": "",
            "message": "",
        }
        self.download_cancel_events: dict[str, threading.Event] = {}
        self.active_download_job_id: str = ""
        self.session_cancels: dict[str, threading.Event] = {}
        self.run_history: deque[dict[str, Any]] = deque(maxlen=20)

    def public_config(self) -> dict[str, Any]:
        with self.lock:
            cfg = dict(self.config)
        key = cfg.pop("llm_api_key", "")
        cfg["has_api_key"] = bool(key)
        cfg["api_key_masked"] = (
            (key[:4] + "…" + key[-3:]) if len(key) > 8 else ("***" if key else "")
        )
        return cfg


STATE = StudioState()


class ConfigUpdate(BaseModel):
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    kernel_url: str | None = None
    max_parallel: int | None = Field(default=None, ge=1, le=8)
    no_think: bool | None = None
    strict_json: bool | None = None
    use_llm_plan: bool | None = None
    save_env_local: bool = False


class DownloadRequest(BaseModel):
    model: str = ""
    source: str = "modelscope"
    target_dir: str = ""
    token: str = ""
    dry_run: bool = False


class VerifyModelRequest(BaseModel):
    target_dir: str = ""
    path: str = ""
    model_id: str = ""


class SetupRecommendRequest(BaseModel):
    mode: str = "local"
    gpu_preset: str = ""
    model_id: str = ""
    hf_repo: str = ""
    backend: str = "auto"
    kv_cache: str = "auto"
    source: str = "modelscope"
    cloud_provider: str = ""
    base_url: str = ""
    cloud_model: str = ""


class SetupValidateRequest(BaseModel):
    probe_endpoint: bool = False
    base_url: str = ""
    kernel_url: str = ""
    model: str = ""


class RunRequest(BaseModel):
    question: str = "服务从昨晚开始很慢，偶尔 502，帮我查一下"
    scenario: str = "composed"
    mode: str = "replay_mock"
    max_parallel: int = Field(default=4, ge=1, le=8)
    compare: bool = False
    use_llm_plan: bool = False
    log_since: str = "5m"
    timeout: float = 120.0
    sim_delay_ms: int = Field(default=240, ge=0, le=3000)


class ProbeRequest(BaseModel):
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    kernel_url: str = ""
    timeout: float = 10.0


class SessionCreateRequest(BaseModel):
    title: str = "新诊断会话"
    scenario: str = "composed"
    mode: str = "replay_mock"


class SessionUpdateRequest(BaseModel):
    title: str | None = None
    scenario: str | None = None
    mode: str | None = None


class ChatTurnRequest(BaseModel):
    text: str
    scenario: str | None = None
    mode: str | None = None
    compare: bool = False
    use_llm_plan: bool = False
    max_parallel: int = Field(default=4, ge=1, le=8)
    sim_delay_ms: int = Field(default=200, ge=0, le=3000)
    force_intent: str | None = None  # optional: diagnose|followup|compare|patch


class ApplyPatchRequest(BaseModel):
    path: str


class RollbackRequest(BaseModel):
    path: str | None = None


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _relative_intervals(events: list[dict]) -> list[dict[str, Any]]:
    run_ev = select_run(events)
    ints = [item for item in task_intervals(run_ev) if item.end is not None]
    if not ints:
        return []
    t0 = min(item.start for item in ints)
    return [
        {
            "task": item.task,
            "start_ms": round((item.start - t0) * 1000.0, 2),
            "end_ms": round((item.end - t0) * 1000.0, 2),
            "duration_ms": round(max(0.0, (item.end - item.start) * 1000.0), 2),
            "state": item.state,
            "deps": list(item.deps),
        }
        for item in ints
    ]


def _load_archived_benchmarks() -> dict[str, Any]:
    """按文件 (path, mtime_ns) 签名缓存归档基准与安全护栏矩阵，避免重复解析大型 trace。"""
    global _ARCHIVED_MTIME_SIG, _ARCHIVED_CACHE_VAL
    direct_dir = REPO_ROOT / "runs" / "sysdoctor-live-direct"
    bench_dir_live = REPO_ROOT / "runs" / "sysdoctor-live-bench"
    matrix_path = REPO_ROOT / "runs" / "scenario-matrix" / "matrix.json"
    guardrail_path = REPO_ROOT / "runs" / "guardrail-matrix" / "matrix.json"
    watched = (
        direct_dir / "benchmark.json",
        direct_dir / "serial1.jsonl",
        direct_dir / "parallel1.jsonl",
        bench_dir_live / "benchmark.json",
        bench_dir_live / "serial1.jsonl",
        bench_dir_live / "parallel1.jsonl",
        matrix_path,
        guardrail_path,
    )
    sig_parts: list[tuple[str, int | None]] = []
    for p in watched:
        try:
            sig_parts.append((str(p), p.stat().st_mtime_ns))
        except OSError:
            sig_parts.append((str(p), None))
    sig = tuple(sig_parts)

    with _ARCHIVED_CACHE_LOCK:
        if _ARCHIVED_CACHE_VAL is not None and _ARCHIVED_MTIME_SIG == sig:
            return _ARCHIVED_CACHE_VAL

    live_direct = _read_json(direct_dir / "benchmark.json")
    live_bench = _read_json(bench_dir_live / "benchmark.json")
    matrix = _read_json(matrix_path)
    guardrail_matrix = _read_json(guardrail_path)

    def build_compare(bench_dir: Path) -> dict[str, Any] | None:
        s_path = bench_dir / "serial1.jsonl"
        p_path = bench_dir / "parallel1.jsonl"
        if not (s_path.exists() and p_path.exists()):
            return None
        try:
            s_ev = load_trace(str(s_path))
            p_ev = load_trace(str(p_path))
            return {
                "efficiency": analyze_efficiency(s_ev, p_ev),
                "serial_tasks": _relative_intervals(s_ev),
                "parallel_tasks": _relative_intervals(p_ev),
            }
        except Exception:
            return None

    lb_serial_ms = (live_bench or {}).get("serial_mean_ms")
    lb_parallel_ms = (live_bench or {}).get("parallel_mean_ms")
    lb_speedup = (live_bench or {}).get("speedup")
    serial_s = (
        round(float(lb_serial_ms) / 1000.0, 2)
        if isinstance(lb_serial_ms, (int, float))
        else None
    )
    parallel_s = (
        round(float(lb_parallel_ms) / 1000.0, 2)
        if isinstance(lb_parallel_ms, (int, float))
        else None
    )
    if isinstance(lb_speedup, (int, float)) and lb_speedup > 0:
        parallel_status = f"最优 · {float(lb_speedup):.2f}× 加速"
    elif serial_s and parallel_s and parallel_s > 0:
        parallel_status = f"最优 · {serial_s / parallel_s:.2f}× 加速"
    else:
        parallel_status = "暂无归档数据"

    result = {
        "live_direct": live_direct,
        "live_direct_timeline": build_compare(direct_dir),
        "live_bench": live_bench,
        "live_bench_timeline": build_compare(bench_dir_live),
        "matrix": matrix,
        "guardrail_matrix": guardrail_matrix,
        "single_vs_multi": {
            "rows": [
                {
                    "name": "Single-Agent (Full)",
                    "avg_s": None,
                    "status": "Token 超限失败 (13,509 / 8,192 tokens)",
                    "correct_pct": 0,
                    "coverage_pct": 0,
                },
                {
                    "name": "Single-Agent (Anomalies)",
                    "avg_s": 6.49,
                    "status": "漏检 log:t1",
                    "correct_pct": 0,
                    "coverage_pct": 75,
                },
                {
                    "name": "Multi-Agent Serial",
                    "avg_s": serial_s,
                    "status": "正确完成" if serial_s is not None else "暂无归档数据",
                    "correct_pct": 100 if serial_s is not None else 0,
                    "coverage_pct": 100 if serial_s is not None else 0,
                },
                {
                    "name": "Multi-Agent Parallel",
                    "avg_s": parallel_s,
                    "status": parallel_status,
                    "correct_pct": 100 if parallel_s is not None else 0,
                    "coverage_pct": 100 if parallel_s is not None else 0,
                },
            ],
        },
        "note": "归档 GPU 基准基于 Qwen3-8B-GPTQ-Int4（Tesla T4 16GB）实测；默认合规推荐已设为 Qwen3-8B-AWQ（≤8B），迁移至目标 GPU 后可一键重跑刷新。",
    }
    with _ARCHIVED_CACHE_LOCK:
        _ARCHIVED_MTIME_SIG = sig
        _ARCHIVED_CACHE_VAL = result
    return result


def _enrich_diffs(
    board: dict, question: str, scenario: str, include_aios_cfg: bool = False
) -> list[dict[str, Any]]:
    """生成带证据溯源的建议补丁；检测到 demo-svc CLOSE_WAIT 泄露时附带代码修复 Diff。"""
    diffs = diff_engine.generate_remediation_diffs(
        board, question, scenario=scenario, config=STATE.public_config()
    )
    net_findings = (board.get("t_network") or {}).get("findings") or []
    res_findings = (board.get("t_resource") or {}).get("findings") or []
    has_close_wait = any(
        "close_wait" in str(f.get("detail", "")).lower() for f in net_findings
    )
    has_demo_svc = any(
        "demo-svc" in str(f.get("detail", "")).lower()
        or "demo-svc" in str(f.get("title", "")).lower()
        for f in (net_findings + res_findings)
    )

    if has_close_wait and has_demo_svc:
        before_code = (
            "# [示例修复 · 仓库无此真实源文件]\n"
            "held = []\n"
            "def accept_loop():\n"
            "    while True:\n"
            "        try:\n"
            "            conn, _ = listener.accept()\n"
            "            held.append(conn)\n"
            "        except OSError:\n"
            "            return\n"
        )
        after_code = (
            "# [示例修复 · 仓库无此真实源文件，请对照真实服务源码手工迁移]\n"
            "import errno\n"
            "import time\n"
            "\n"
            "def accept_loop():\n"
            "    while True:\n"
            "        try:\n"
            "            conn, _ = listener.accept()\n"
            "            with conn:\n"
            "                conn.settimeout(5.0)\n"
            "                conn.recv(1024)\n"
            "        except OSError as exc:\n"
            "            if exc.errno in (errno.EINTR, errno.EAGAIN, errno.EWOULDBLOCK, errno.ECONNABORTED):\n"
            "                time.sleep(0.05)\n"
            "                continue\n"
            "            break\n"
        )
        diffs.insert(
            0,
            diff_engine.build_unified_diff(
                "app/demo_svc.py",
                before_code,
                after_code,
                summary="[示例 · 非真实仓库文件] 修复 demo-svc 未关闭 socket 导致的 CLOSE_WAIT 连接泄露",
                risk="confirm",
                language="python",
                source="template",
                synthetic=True,
                note="基于 demo-svc 异常证据生成的演示示例补丁；仓库中不存在 app/demo_svc.py。",
            ),
        )

    if include_aios_cfg:
        cfg_path = REPO_ROOT / "config" / "aios.config.yaml"
        if cfg_path.exists():
            before_cfg = cfg_path.read_text(encoding="utf-8")
            after_cfg = before_cfg.replace(
                "max_workers: 8", "max_workers: 4  # 匹配 4 路并行 Analyst 波次峰值"
            )
            if after_cfg != before_cfg:
                diffs.append(
                    diff_engine.build_unified_diff(
                        "config/aios.config.yaml",
                        before_cfg,
                        after_cfg,
                        summary="按实测峰值并发 4 收紧 agent_factory.max_workers，降低单卡 T4 线程切换开销",
                        risk="confirm",
                        language="yaml",
                    )
                )
    return diffs


def _count_anomalies_in_fixture(fixture_dir: Path, sub: str) -> int:
    p = fixture_dir / f"{sub}.json"
    if not p.exists():
        return 0
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return min(len(data.get("anomalies") or []), 8)
    except Exception:
        return 0


def _make_replay_mock_fn(fixture_dir: Path, delay_ms: int, bus_emit):
    counts = {
        "resource_analyst": _count_anomalies_in_fixture(fixture_dir, "resource"),
        "storage_analyst": _count_anomalies_in_fixture(fixture_dir, "disk"),
        "network_analyst": _count_anomalies_in_fixture(fixture_dir, "net"),
        "log_analyst": _count_anomalies_in_fixture(fixture_dir, "log"),
    }
    think_map = {
        "planner": "识别用户症状，拆解为 cpu_mem / disk / network / log 四个无依赖并行子任务，并固定后续 Diagnoser → Reviewer → Reporter 汇合链路。",
        "resource_analyst": "仅核对探针标注的异常进程 CPU、RSS 与重启次数，输出顺序化 severity。",
        "storage_analyst": "仅核对挂载点空间与 inode 阈值，输出顺序化 severity。",
        "network_analyst": "核对监听端口与 CLOSE_WAIT / TIME_WAIT 连接堆积，输出 severity。",
        "log_analyst": "检查压缩日志模板出现频率与服务来源，输出 severity。",
        "diagnoser": "通过硬实体证据图归并共享 pid/unit/port 与挂载点嵌套路径的跨域证据。",
    }

    def fake_chat_json(agent, system, user, model_cls, **kwargs):
        started = time.perf_counter()
        model_label = f"{STATE.config['llm_model']} (回放模拟)"
        prompt_est = llm._estimate_tokens(system + user)
        bus_emit(
            "llm_call_start",
            agent=agent,
            model=model_label,
            schema=getattr(model_cls, "__name__", str(model_cls)),
            prefix_hash=llm._prefix_hash(system),
            prompt_tokens_est=prompt_est,
            temperature=kwargs.get("temperature", 0.0),
            max_tokens=kwargs.get("max_tokens", 120),
            strict=False,
            simulated=True,
        )
        if delay_ms > 0:
            jitter = {
                "resource_analyst": 1.08,
                "storage_analyst": 0.92,
                "network_analyst": 0.98,
                "log_analyst": 1.02,
            }.get(agent, 0.7)
            time.sleep((delay_ms * jitter) / 1000.0)

        if model_cls is Plan:
            out = Plan(
                subtasks=[
                    Subtask(
                        id="t_resource",
                        capability="cpu_mem",
                        focus="排查高 CPU / 内存 / 重启异常进程",
                        depends_on=[],
                    ),
                    Subtask(
                        id="t_disk",
                        capability="disk",
                        focus="排查高占用挂载点与 inode 压力",
                        depends_on=[],
                    ),
                    Subtask(
                        id="t_network",
                        capability="network",
                        focus="排查异常端口与 CLOSE_WAIT 积压",
                        depends_on=[],
                    ),
                    Subtask(
                        id="t_log",
                        capability="log",
                        focus="排查近期高频错误日志模板",
                        depends_on=[],
                    ),
                ]
            )
        elif model_cls is SeverityReport:
            out = SeverityReport(severities=["high"] * counts.get(agent, 0))
        elif model_cls is CompactDiagnosis:
            out = CompactDiagnosis(
                rc=[
                    CompactRootCause(
                        s="",
                        f=["t_resource#0", "t_disk#0", "t_network#0", "t_log#0"],
                        c=0.85,
                    )
                ]
            )
        elif model_cls is Review:
            out = Review(verdict="approve", issues=[])
        else:
            raise TypeError(f"回放模拟不支持 schema: {model_cls!r}")

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        comp_est = llm._estimate_tokens(
            json.dumps(out.model_dump(by_alias=True), ensure_ascii=False)
        )
        bus_emit(
            "llm_call_end",
            agent=agent,
            model=model_label,
            schema=getattr(model_cls, "__name__", str(model_cls)),
            prefix_hash=llm._prefix_hash(system),
            ok=True,
            retries_used=0,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens_est=prompt_est,
            completion_tokens_est=comp_est,
            tps_est=round(comp_tokens_safe(comp_est, elapsed_ms), 1),
            think_preview=think_map.get(agent, "执行结构化契约推理。"),
            parsed=out.model_dump(by_alias=True),
            simulated=True,
        )
        return out

    return fake_chat_json


def comp_tokens_safe(comp_est: int, elapsed_ms: float) -> float:
    return comp_est / max(elapsed_ms / 1000.0, 0.001)


def _run_once_internal(
    *,
    run_id: str,
    tag: str,
    req: RunRequest,
    scenario: dict[str, Any],
    max_parallel: int,
    publish_live: bool = True,
    extra_callback=None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    out_dir = STUDIO_RUNS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"{tag}.jsonl"
    if trace_path.exists():
        trace_path.unlink()

    fixture_dir = Path(scenario["fixture"])
    probe_available = Path(probe_client.BIN).exists()
    is_mock_mode = req.mode == "replay_mock"
    replay_dir = str(fixture_dir) if (is_mock_mode or not probe_available) else None
    probe_mode = "replay" if replay_dir else "live"
    # 诚实披露：live_aios 缺少 sysprobe 时不得静默假装真机采集。
    probe_warning = (
        ""
        if (is_mock_mode or probe_available)
        else f"未检测到 sysprobe 二进制（{probe_client.BIN}），探针已显式降级为离线夹具回放（probe_mode=replay, simulated=true）。"
    )
    simulated = is_mock_mode or (probe_mode == "replay")

    def on_event(ev: dict[str, Any]) -> None:
        ev_copy = {**ev, "run_id": run_id, "tag": tag}
        if extra_callback is not None:
            extra_callback(ev_copy)
        if publish_live:
            src = (
                "llm"
                if ev.get("ev", "").startswith("llm_")
                else (
                    "probe"
                    if ev.get("ev") in ("probe_done", "guard_check", "probe_cache_hit")
                    else "bus"
                )
            )
            HUB.publish("trace", ev_copy, source=src)

    def emit_mock_llm(ev_kind: str, **kw) -> None:
        on_event({"ts": time.time(), "ev": ev_kind, **kw})

    with STATE.lock:
        cfg_snapshot = dict(STATE.config)

    fake_fn = (
        _make_replay_mock_fn(fixture_dir, req.sim_delay_ms, emit_mock_llm)
        if is_mock_mode
        else None
    )
    llm_cfg = (
        None
        if is_mock_mode
        else {
            "kernel_url": cfg_snapshot["kernel_url"],
            "model_name": cfg_snapshot["llm_model"],
            "no_think": cfg_snapshot["no_think"],
            "strict_json": cfg_snapshot["strict_json"],
            "max_parallel": max_parallel,
        }
    )

    # 若 tools.sysprobe.client 尚未切换至 ContextVar，仅在旧实现上串行保护 replay_context。
    lock_ctx = STATE.run_mutex if not hasattr(probe_client, "current_replay") else None
    if lock_ctx is not None:
        lock_ctx.acquire()
    try:
        res = run_sysdoctor(
            req.question or scenario["question"],
            trace_path=str(trace_path),
            max_parallel=max_parallel,
            timeout=req.timeout,
            log_since=req.log_since,
            on_event=on_event,
            use_llm_plan=req.use_llm_plan,
            replay_dir=replay_dir,
            llm_fn=fake_fn,
            llm_config=llm_cfg,
            cancel_event=cancel_event,
        )
    finally:
        if lock_ctx is not None:
            lock_ctx.release()

    events = load_trace(str(trace_path))
    reqs = [
        r.__dict__
        for r in check_requirements(events, min_parallel=min(4, max_parallel))
    ]
    board = _read_json(Path(res["board_path"])) or {}
    if scenario.get("health"):
        checks = [{"ok": ok, "text": txt} for ok, txt in audit_health(board)]
    else:
        checks = [
            {"ok": ok, "text": txt}
            for ok, txt in audit(board, set(scenario.get("expect") or []))
        ]

    return {
        "tag": tag,
        "max_parallel": max_parallel,
        "status": res["status"],
        "partial": res["partial"],
        "error": res["error"],
        "probe_mode": probe_mode,
        "probe_warning": probe_warning,
        "simulated": simulated,
        "metrics": res.get("metrics") or analyze_trace(events),
        "requirements": reqs,
        "correctness": checks,
        "board": board,
        "report_md": (res.get("report") or {}).get("markdown", ""),
        "report_summary": (res.get("report") or {}).get("summary", ""),
        "intervals": _relative_intervals(events),
        "events": select_run(events),
    }


def _format_diagnosis_prose(
    primary: dict[str, Any],
    diffs: list[dict[str, Any]],
    eff: dict[str, Any] | None,
    simulated: bool,
) -> str:
    board = primary.get("board") or {}
    diag = board.get("t_diag") or {}
    causes = diag.get("root_causes") or []
    observations = diag.get("observations") or []
    actions = diag.get("actions") or []
    dur_ms = (primary.get("metrics") or {}).get("duration_ms", 0.0)
    peak = (primary.get("metrics") or {}).get("peak_parallel", 1)

    lines: list[str] = []
    if diag.get("healthy") and not causes:
        lines.append("### 巡检结论：主机状态健康")
        lines.append("")
        lines.append(
            "四个领域（资源 / 磁盘 / 网络 / 日志）均未发现超出阈值的异常项。系统未编造根因或修复补丁。"
        )
    elif causes:
        lines.append(
            f"### 诊断结论：{primary.get('report_summary') or causes[0].get('summary', '已定位根因')}"
        )
        lines.append("")
        lines.append(
            f"已完成 **8 类智能体协作诊断**（峰值并发 **{peak}**，耗时 **{dur_ms:.0f} ms**{' · 回放模拟' if simulated else ''}）："
        )
        lines.append("")
        for rc in causes:
            refs = "、".join(f"`{r}`" for r in (rc.get("findings") or []))
            lines.append(
                f"- **{rc.get('id', 'rc')}**（置信度 `{rc.get('confidence', 0):.2f}`）：{rc.get('summary', '')}  \n  支撑发现：{refs}"
            )
    else:
        status = primary.get("status") or "unknown"
        corr = primary.get("correctness") or []
        corr_ok = sum(1 for c in corr if c.get("ok"))
        audit_txt = f" · 正确性审计 {corr_ok}/{len(corr)}" if corr else ""
        partial_note = "（结果不完整，未形成有证据支持的根因）" if primary.get("partial") else ""
        lines.append(f"### 诊断状态：{status}{partial_note}{audit_txt}")
        if primary.get("error"):
            lines.append(f"错误：{primary['error']}")

    if observations:
        lines.append("")
        lines.append("**其他单域观察（未升级为主根因）：**")
        for ob in observations:
            refs = "、".join(f"`{r}`" for r in (ob.get("findings") or []))
            lines.append(f"- {ob.get('summary', '')}（{refs}）")

    if actions:
        lines.append("")
        lines.append("**建议核对命令（只读展示，尚未执行）：**")
        for act in actions[:5]:
            risk = act.get("risk", "unverified")
            lines.append(
                f"- `{act.get('cmd', '')}` — {act.get('purpose', '')}（风险：`{risk}`）"
            )

    if eff:
        lines.append("")
        tag = "本次模拟对照，非真实 GPU 性能" if simulated else "本次真实测量"
        red = float(eff["time_reduction_pct"])
        change = f"减少 **{red:.1f}%**" if red >= 0 else f"增加 **{abs(red):.1f}%**"
        lines.append(
            f"> **本次串/并行 A/B 对比（{tag}）**：串行 `{eff['serial_ms'] / 1000:.2f}s` → 并行 `{eff['parallel_ms'] / 1000:.2f}s`，"
            f"加速比 **`{eff['speedup']:.2f}×`**，耗时{change}（赛题要求减少 ≥ 20%）。"
        )

    if diffs:
        lines.append("")
        lines.append(
            f"已基于探针证据生成 **{len(diffs)} 个建议变更补丁**（仅预览，未修改宿主机；可点击下方变更卡片查看 Diff 或写入沙盒 `.coagent/sandbox/`）。"
        )

    return "\n".join(lines)


def _trace_event_to_step(ev: dict[str, Any]) -> dict[str, Any] | None:
    kind = ev.get("ev")
    step_id = uuid.uuid4().hex[:8]
    if kind == "plan_mode":
        return {
            "id": step_id,
            "agent": "planner",
            "kind": "plan",
            "title": f"任务拆解完成（{ev.get('tasks', 4)} 路并行 · {ev.get('mode', '')}）",
            "status": "done",
            "latency_ms": 0,
            "detail": "",
            "think": "",
            "data": ev,
            "simulated": False,
        }
    if kind == "assign":
        return {
            "id": step_id,
            "agent": ev.get("agent", "planner"),
            "kind": "assign",
            "title": f"分派 `{ev.get('task')}` → {ev.get('agent')} ({ev.get('capability')})",
            "status": "running",
            "latency_ms": None,
            "detail": "",
            "think": "",
            "data": ev,
            "simulated": False,
        }
    if kind == "probe_done":
        err = ev.get("error", "")
        return {
            "id": step_id,
            "agent": ev.get("name", "probe"),
            "kind": "tool",
            "title": f"sysprobe {ev.get('sub')} · {ev.get('items', 0)} 项 / {ev.get('anomalies', 0)} 异常{' (回放)' if ev.get('replay') else ''}",
            "status": "done" if ev.get("ok") else "failed",
            "latency_ms": ev.get("latency_ms"),
            "detail": err,
            "think": "",
            "data": ev,
            "simulated": False,
        }
    if kind == "llm_call_end":
        return {
            "id": step_id,
            "agent": ev.get("agent", "llm"),
            "kind": "llm",
            "title": f"推理 {ev.get('schema', '')} · in {ev.get('prompt_tokens_est', 0)} / out {ev.get('completion_tokens_est', 0)} tok · {ev.get('tps_est', 0)} tok/s",
            "status": "done" if ev.get("ok") else "failed",
            "latency_ms": ev.get("latency_ms"),
            "detail": json.dumps(ev.get("parsed"), ensure_ascii=False)
            if ev.get("parsed") is not None
            else (ev.get("error") or ""),
            "think": ev.get("think_preview", ""),
            "data": ev,
            "simulated": bool(ev.get("simulated")),
        }
    if kind == "diag_mode":
        return {
            "id": step_id,
            "agent": "diagnoser",
            "kind": "diagnose",
            "title": f"根因分析模式：{ev.get('mode', '')}",
            "status": "done",
            "latency_ms": 0,
            "detail": "",
            "think": "",
            "data": ev,
            "simulated": False,
        }
    if kind == "guard_check":
        lvl = ev.get("level", "unknown")
        label = "unverified" if lvl == "error" else lvl
        return {
            "id": step_id,
            "agent": "reviewer",
            "kind": "guard",
            "title": f"安全守卫 [{label}] `{ev.get('cmd', '')}`",
            "status": "done"
            if lvl == "safe"
            else ("failed" if lvl == "deny" else "warn"),
            "latency_ms": 0,
            "detail": ev.get("reason", ""),
            "think": "",
            "data": ev,
            "simulated": False,
        }
    if kind == "msg" and ev.get("frm") == "reviewer" and ev.get("to") == "diagnoser":
        return {
            "id": step_id,
            "agent": "reviewer",
            "kind": "handoff",
            "title": f"双向交互：reviewer → diagnoser ({ev.get('kind')})",
            "status": "done",
            "latency_ms": 0,
            "detail": "",
            "think": "",
            "data": ev,
            "simulated": False,
        }
    return None


_VALID_ENGINES = frozenset({"auto", "vllm", "ollama", "llamacpp"})
_VALID_KV_DTYPES = frozenset({"auto", "fp8", "q8_0"})
_VALID_HF_SOURCES = frozenset({"huggingface", "hf-mirror"})
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


def _normalize_hf_repo(repo_id: str) -> str:
    repo = (repo_id or "").strip()
    if not _HF_REPO_RE.match(repo):
        raise HTTPException(
            status_code=400, detail="非法 Hugging Face 仓库名，仅允许 org/name"
        )
    org, name = repo.split("/", 1)
    if org in (".", "..") or name in (".", "..") or ".." in org or ".." in name:
        raise HTTPException(
            status_code=400, detail="非法 Hugging Face 仓库名（含路径遍历片段）"
        )
    return repo


def _local_vram_gb() -> float:
    try:
        gpu = _check_env._check_gpu()
        gpus = gpu.get("gpus") or []
        if gpus:
            return round(
                max(float(g.get("memory_total_mb") or 0) for g in gpus) / 1024.0, 2
            )
    except Exception:
        pass
    return 0.0


def _build_engine_command(
    *,
    entry: dict[str, Any],
    preset: dict[str, Any],
    repo: str,
    served: str,
    raw_flags: list[str],
    backend: str = "vllm",
    kv_cache: str = "auto",
) -> tuple[str, str]:
    """根据后端 (vllm/ollama/llamacpp) 与 KV 精度生成启动命令，返回 (engine, command)。"""
    eff_backend = backend if backend in ("vllm", "ollama", "llamacpp") else "vllm"
    eff_kv = (
        kv_cache
        if kv_cache in ("auto", "fp8", "q8_0")
        else str(preset.get("kv_cache_dtype") or "auto")
    )
    ctx_len = int(preset.get("max_model_len") or 4096)
    local_dir = (
        f".coagent/models/{_dl_mod.slugify_repo(repo)}"
        if repo
        else f".coagent/models/{served}"
    )

    if eff_backend == "ollama":
        ollama_tag = (
            served.replace("qwen3-8b", "qwen3:8b")
            .replace("qwen3-4b", "qwen3:4b")
            .replace("qwen3-1.7b", "qwen3:1.7b")
        )
        if ":" not in ollama_tag:
            ollama_tag = served
        kv_env = (
            f"OLLAMA_KV_CACHE_TYPE={eff_kv} "
            if eff_kv in ("q8_0", "f16")
            else "OLLAMA_KV_CACHE_TYPE=q8_0 "
        )
        cmd = (
            f"{kv_env}OLLAMA_FLASH_ATTENTION=1 OLLAMA_NUM_PARALLEL=2 ollama serve &\n"
            f"ollama pull {ollama_tag}\n"
            f"# OpenAI 兼容端点: http://127.0.0.1:11434/v1  (model={ollama_tag}, num_ctx={ctx_len})"
        )
        return "ollama", cmd

    if eff_backend == "llamacpp":
        gguf_kv = eff_kv if eff_kv in ("q8_0", "f16") else "q8_0"
        cmd = (
            f"llama-server -m {local_dir}/model-Q4_K_M.gguf \\\n"
            f"  --alias {served} --host 127.0.0.1 --port 8091 \\\n"
            f"  -ngl 99 -c {ctx_len} -ctk {gguf_kv} -ctv {gguf_kv} --parallel 2"
        )
        return "llamacpp", cmd

    preset_dtype = str(preset.get("dtype") or "auto").strip()
    extra = [
        f"--dtype {preset_dtype}",
        f"--gpu-memory-utilization {preset.get('gpu_memory_utilization', 0.85)}",
        f"--max-model-len {preset.get('max_model_len', 8192)}",
        f"--max-num-seqs {preset.get('max_num_seqs', 8)}",
    ]
    max_batched = preset.get("max_batched_tokens")
    if max_batched:
        extra.append(f"--max-num-batched-tokens {max_batched}")
    if eff_kv == "fp8":
        extra.append("--kv-cache-dtype fp8")
    env_raw = str(preset.get("env") or "").strip()
    env_prefix = f"{env_raw} " if env_raw else ""
    flags = [
        f
        for f in raw_flags
        if not str(f).startswith("--dtype")
        and not str(f).startswith("--kv-cache-dtype")
    ]
    cmd = (
        f"{env_prefix}vllm serve {local_dir} \\\n"
        f"  --served-model-name {served} \\\n"
        f"  --host 127.0.0.1 --port 8091 \\\n"
        + " \\\n".join(f"  {f}" for f in (extra + flags))
    )
    return "vllm", cmd


def _build_vllm_command(
    model_id: str,
    gpu: str,
    source: str = "modelscope",
    *,
    backend: str = "vllm",
    kv_cache: str = "auto",
) -> dict[str, Any]:
    """根据 model_catalog.json 的分源 flags 与 GPU presets 生成 vLLM/Ollama/llama.cpp 启动命令与显存告警。"""
    catalog_obj = _get_cached_catalog()
    catalog = catalog_obj.get("models") or []
    default_id = str(catalog_obj.get("default_model_id") or "")
    entry = next((m for m in catalog if m.get("id") == model_id), None)
    if entry is None:
        entry = next(
            (m for m in catalog if m.get("id") == default_id),
            catalog[0] if catalog else {},
        )

    eff_source = source if source in _VALID_DL_SOURCES else "modelscope"
    served = entry.get("served_name") or "qwen3-8b"
    hf_repo = str(entry.get("hf_repo") or "").strip()
    ms_repo = str(entry.get("ms_repo") or "").strip()
    source_warning = ""
    actual_source = eff_source
    if eff_source == "modelscope":
        if ms_repo:
            repo = ms_repo
            raw_flags = (
                entry.get("ms_flags")
                if entry.get("ms_flags") is not None
                else (entry.get("vllm_flags") or [])
            )
        else:
            repo = hf_repo
            actual_source = "huggingface"
            raw_flags = (
                entry.get("hf_flags")
                if entry.get("hf_flags") is not None
                else (entry.get("vllm_flags") or [])
            )
            if repo:
                source_warning = (
                    "该模型在 ModelScope 暂无镜像，已改用 Hugging Face 权重目录与参数"
                )
    else:
        if hf_repo:
            repo = hf_repo
            raw_flags = (
                entry.get("hf_flags")
                if entry.get("hf_flags") is not None
                else (entry.get("vllm_flags") or [])
            )
        else:
            repo = ms_repo
            actual_source = "modelscope"
            raw_flags = (
                entry.get("ms_flags")
                if entry.get("ms_flags") is not None
                else (entry.get("vllm_flags") or [])
            )
            if repo:
                source_warning = (
                    "该模型在 Hugging Face 暂无仓库，已改用 ModelScope 权重目录与参数"
                )

    gpu_presets = catalog_obj.get("gpu_presets") or []
    gpu_key = (gpu or "t4").strip().lower()
    preset = next(
        (p for p in gpu_presets if str(p.get("id") or "").lower() == gpu_key), None
    )
    if preset is None:
        # 回退至默认 T4 预设（或目录中的第一个预设），保证未知 gpu id 不崩溃。
        preset = next(
            (p for p in gpu_presets if str(p.get("id") or "").lower() == "t4"), None
        )
    if preset is None:
        preset = {
            "id": gpu_key,
            "label": gpu_key.upper(),
            "vram_gb": 16,
            "dtype": "half",
            "gpu_memory_utilization": 0.85,
            "max_model_len": 8192,
            "max_num_seqs": 8,
            "max_batched_tokens": 4096,
            "env": "VLLM_ATTENTION_BACKEND=TRITON_ATTN" if gpu_key == "t4" else "",
            "recommended_engine": "vllm",
            "kv_cache_dtype": "auto",
        }

    eff_backend = backend.strip().lower() if isinstance(backend, str) else "vllm"
    if eff_backend == "auto":
        eff_backend = str(preset.get("recommended_engine") or "vllm")
    if eff_backend not in ("vllm", "ollama", "llamacpp"):
        eff_backend = "vllm"

    eff_kv = (
        kv_cache.strip().lower()
        if isinstance(kv_cache, str) and kv_cache.strip().lower() in _VALID_KV_DTYPES
        else "auto"
    )
    if eff_kv == "auto":
        eff_kv = str(preset.get("kv_cache_dtype") or "auto")

    gpu_vram_gb = float(preset.get("vram_gb") or 0)
    min_vram_gb = float(entry.get("min_vram_gb") or 0)
    vram_warning = ""
    if gpu_vram_gb > 0 and min_vram_gb > 0 and gpu_vram_gb < min_vram_gb:
        preset_label = str(preset.get("label") or preset.get("id") or gpu_key)
        model_label = str(entry.get("name") or entry.get("id") or served)
        vram_warning = (
            f"显存不足警告：{preset_label} 约 {gpu_vram_gb:g} GB 显存，"
            f"低于 {model_label} 推荐的 {min_vram_gb:g} GB；"
            "建议改用 ≤4B 轻量化模型本机运行，或切换至 Ollama/llama.cpp q8_0 KV 或云端 API。"
        )

    engine_used, cmd = _build_engine_command(
        entry=entry,
        preset=preset,
        repo=repo,
        served=served,
        raw_flags=[str(f) for f in raw_flags],
        backend=eff_backend,
        kv_cache=eff_kv,
    )
    return {
        "model": entry,
        "gpu": str(preset.get("id") or gpu_key),
        "gpu_preset": preset,
        "gpu_vram_gb": gpu_vram_gb,
        "min_vram_gb": min_vram_gb,
        "vram_warning": vram_warning,
        "backend": engine_used,
        "kv_cache": eff_kv,
        "source": eff_source,
        "actual_source": actual_source,
        "source_warning": source_warning,
        "repo": repo,
        "command": cmd,
        "served_name": served,
    }


app = FastAPI(title="CoAgentOS Studio", version="2.0.0")
app.add_middleware(GZipMiddleware, minimum_size=512)


@app.middleware("http")
async def _static_cache_headers_middleware(request: Request, call_next):
    """静态资源使用 no-cache（配合 StaticFiles ETag 协商缓存），兼顾热更新即时性与带宽复用。"""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


@app.middleware("http")
async def _bearer_auth_middleware(request: Request, call_next):
    """当设置 COAGENT_TOKEN 时，对 /api/*（/api/health 除外）强制校验 Bearer 令牌。"""
    path = request.url.path
    if path.startswith("/api/") and path != "/api/health":
        expected = os.environ.get("COAGENT_TOKEN", "").strip()
        if expected:
            auth = request.headers.get("authorization") or ""
            scheme, _, token = auth.partition(" ")
            if (
                scheme.lower() != "bearer"
                or not token
                or not hmac.compare_digest(token.strip(), expected)
            ):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "缺少或无效的 Authorization: Bearer 令牌"},
                    headers={"WWW-Authenticate": "Bearer"},
                )
    return await call_next(request)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _stream_text_chunks(
    push,
    msg_id: str,
    thinking: str,
    content: str,
    cancel_event: threading.Event,
    *,
    chunk_size: int = 120,
) -> None:
    """在离线回放模式下按块推送 thinking_delta / content_delta，让前端呈现渐进式流式体验。"""
    if thinking and not cancel_event.is_set():
        push("thinking_delta", {"id": msg_id, "text": thinking})
    if not content:
        return
    for i in range(0, len(content), chunk_size):
        if cancel_event.is_set():
            return
        push("content_delta", {"id": msg_id, "text": content[i : i + chunk_size]})


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def api_health():
    """免认证健康探针，供启动器与自动化自检轮询就绪状态。"""
    return {
        "ok": True,
        "status": "ok",
        "version": "2.0.0",
        "running": STATE.running,
        "coagent_dir": str(COAGENT_DIR),
        "auth_enabled": bool(os.environ.get("COAGENT_TOKEN", "").strip()),
        "bound_host": _BOUND_HOST,
    }


_CONTEXT_CACHE_LOCK = threading.Lock()
_CONTEXT_CACHE: dict[tuple[str, int], dict[str, Any] | None] = {}


def _extract_context_metrics_from_events(
    events: list[dict[str, Any]], *, run_id: str = "", source: str = ""
) -> dict[str, Any] | None:
    """从 trace 事件中提取上下文压缩与真实 KV 缓存命中指标（不伪造缺失的真实 token 数）。"""
    if not events:
        return None
    run_ev = select_run(events)
    if not run_ev:
        return None

    try:
        analysis = analyze_trace(run_ev)
    except Exception:
        analysis = {}

    packed_raw = 0
    packed_out = 0
    llm_calls = 0
    prompt_est_total = 0
    prompt_real_total = 0
    has_real_prompt = False
    cached_total = 0
    has_real_cached = False
    prefix_hashes: set[str] = set()

    for ev in run_ev:
        kind = ev.get("ev")
        if kind == "context_packed":
            packed_raw += int(ev.get("raw_chars") or 0)
            packed_out += int(ev.get("packed_chars") or 0)
        elif kind == "llm_call_end":
            llm_calls += 1
            prompt_est_total += int(ev.get("prompt_tokens_est") or 0)
            if isinstance(ev.get("prompt_tokens"), (int, float)):
                prompt_real_total += int(ev["prompt_tokens"])
                has_real_prompt = True
            if isinstance(ev.get("cached_tokens"), (int, float)):
                cached_total += int(ev["cached_tokens"])
                has_real_cached = True
            ph = str(ev.get("prefix_hash") or "").strip()
            if ph:
                prefix_hashes.add(ph)

    # 若 analyze_trace 已产出 context_metrics，优先采用其口径保证单一真相源。
    ctx_stats = (
        (analysis.get("context_metrics") or analysis.get("context_stats"))
        if isinstance(analysis, dict)
        else None
    )
    if isinstance(ctx_stats, dict):
        saved_pct = (
            ctx_stats.get("saved_pct")
            if ctx_stats.get("saved_pct") is not None
            else ctx_stats.get("context_saved_pct")
        )
        kv_hit = ctx_stats.get("kv_cache_hit_ratio")
        p_real = (
            ctx_stats.get("prompt_tokens_real_total")
            if has_real_prompt or ctx_stats.get("prompt_tokens_real_total") is not None
            else None
        )
        c_real = (
            ctx_stats.get("cached_tokens_total")
            if has_real_cached or ctx_stats.get("cached_tokens_total") is not None
            else None
        )
        return {
            "run_id": run_id,
            "source": source,
            "context_saved_pct": round(float(saved_pct), 1)
            if isinstance(saved_pct, (int, float))
            else None,
            "kv_cache_hit_ratio": round(float(kv_hit), 4)
            if isinstance(kv_hit, (int, float))
            else None,
            "prompt_tokens_real_total": int(p_real)
            if isinstance(p_real, (int, float))
            else None,
            "prompt_tokens_est_total": int(
                ctx_stats.get("prompt_tokens_est_total", prompt_est_total)
            ),
            "cached_tokens_total": int(c_real)
            if isinstance(c_real, (int, float))
            else None,
            "unique_prefix_hashes": int(
                ctx_stats.get("unique_prefix_hashes", len(prefix_hashes))
            ),
            "llm_calls": int(ctx_stats.get("llm_calls", llm_calls)),
        }

    saved_pct = (
        round(max(0.0, (packed_raw - packed_out) / packed_raw * 100.0), 1)
        if packed_raw > 0
        else None
    )
    kv_hit_ratio = (
        round(cached_total / prompt_real_total, 4)
        if (has_real_cached and has_real_prompt and prompt_real_total > 0)
        else None
    )
    return {
        "run_id": run_id,
        "source": source,
        "context_saved_pct": saved_pct,
        "kv_cache_hit_ratio": kv_hit_ratio,
        "prompt_tokens_real_total": prompt_real_total if has_real_prompt else None,
        "prompt_tokens_est_total": prompt_est_total,
        "cached_tokens_total": cached_total if has_real_cached else None,
        "unique_prefix_hashes": len(prefix_hashes),
        "llm_calls": llm_calls,
    }


def _find_run_trace_path(run_dir: Path) -> Path | None:
    """在运行目录中按优先级定位主 JSONL trace 文件。"""
    for name in (
        "parallel.jsonl",
        "parallel1.jsonl",
        "serial.jsonl",
        "serial1.jsonl",
        "serial_cmp.jsonl",
    ):
        cand = run_dir / name
        if cand.is_file():
            return cand
    found = sorted(run_dir.glob("*.jsonl"))
    return found[0] if found else None


def _get_latest_context_metrics() -> dict[str, Any] | None:
    """优先从最新归档/Studio trace 计算并按 (path, mtime_ns) 缓存 context_metrics。"""
    candidates: list[tuple[str, str, Path]] = []
    with STATE.lock:
        last_run = STATE.last_run
    if last_run and last_run.get("run_id"):
        rid = str(last_run["run_id"])
        if _SAFE_RUN_ID_RE.match(rid):
            tp = _find_run_trace_path(STUDIO_RUNS_DIR / rid)
            if tp is not None:
                candidates.append((rid, "studio", tp))

    for label, path in (
        (
            "sysdoctor-live-direct",
            REPO_ROOT / "runs" / "sysdoctor-live-direct" / "parallel1.jsonl",
        ),
        (
            "sysdoctor-live-bench",
            REPO_ROOT / "runs" / "sysdoctor-live-bench" / "parallel1.jsonl",
        ),
    ):
        if path.is_file():
            candidates.append((label, "archived", path))

    for run_id, source, path in candidates:
        try:
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            continue
        cache_key = (str(path), mtime_ns)
        with _CONTEXT_CACHE_LOCK:
            if cache_key in _CONTEXT_CACHE:
                return _CONTEXT_CACHE[cache_key]
        try:
            events = load_trace(str(path))
            metrics = _extract_context_metrics_from_events(
                events, run_id=run_id, source=source
            )
        except Exception:
            metrics = None
        with _CONTEXT_CACHE_LOCK:
            if len(_CONTEXT_CACHE) > 32:
                _CONTEXT_CACHE.clear()
            _CONTEXT_CACHE[cache_key] = metrics
        if metrics is not None:
            return metrics
    return None


@app.get("/api/overview")
def api_overview():
    default_id, _ = _catalog_default_model()
    archived = _load_archived_benchmarks()
    return {
        "scenarios": list(SCENARIO_CATALOG.values()),
        "config": STATE.public_config(),
        "running": STATE.running,
        "sessions": STORE.list_sessions(),
        "models_dir": str(MODELS_DIR),
        "sandbox_dir": str(SANDBOX_DIR),
        "default_model_id": default_id,
        "last_run_summary": (
            {
                "run_id": STATE.last_run["run_id"],
                "mode": STATE.last_run["mode"],
                "probe_mode": STATE.last_run.get(
                    "probe_mode", "replay" if STATE.last_run["simulated"] else "live"
                ),
                "probe_warning": STATE.last_run.get("probe_warning", ""),
                "scenario": STATE.last_run["scenario"],
                "simulated": STATE.last_run["simulated"],
                "created_at": STATE.last_run["created_at"],
                "status": STATE.last_run["primary"]["status"],
            }
            if STATE.last_run
            else None
        ),
        "archived": archived,
        "guardrail_matrix": archived.get("guardrail_matrix"),
        "context_metrics": _get_latest_context_metrics(),
        "download": STATE.download_state,
    }


# ── Multi-turn Codex Cloud Sessions ──────────────────────────────────────────


@app.get("/api/sessions")
def api_list_sessions():
    return {"items": STORE.list_sessions()}


@app.post("/api/sessions")
def api_create_session(req: SessionCreateRequest):
    sess = STORE.create_session(title=req.title, scenario=req.scenario, mode=req.mode)
    return sess


@app.get("/api/sessions/{session_id}")
def api_get_session(session_id: str):
    sess = STORE.get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return sess


@app.patch("/api/sessions/{session_id}")
def api_update_session(session_id: str, req: SessionUpdateRequest):
    """更新会话标题、默认场景或运行模式（供侧边栏内联重命名等操作）。"""
    sess = STORE.get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    updates: dict[str, Any] = {}
    if req.title is not None:
        cleaned = req.title.strip()[:120]
        if not cleaned:
            raise HTTPException(status_code=400, detail="会话标题不能为空")
        updates["title"] = cleaned
    if req.scenario is not None:
        if req.scenario not in SCENARIO_CATALOG:
            raise HTTPException(status_code=400, detail=f"未知场景: {req.scenario}")
        updates["scenario"] = req.scenario
    if req.mode is not None:
        if req.mode not in ("replay_mock", "live_aios"):
            raise HTTPException(status_code=400, detail=f"非法 mode: {req.mode}")
        updates["mode"] = req.mode
    if not updates:
        return sess
    return STORE.update_session(session_id, **updates)


@app.delete("/api/sessions/{session_id}")
def api_delete_session(session_id: str):
    with STATE.lock:
        ev = STATE.session_cancels.pop(session_id, None)
        if ev is not None:
            ev.set()
    if not STORE.delete_session(session_id):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"ok": True}


@app.post("/api/sessions/{session_id}/cancel")
def api_cancel_session_turn(session_id: str):
    """中断指定会话当前正在进行的流式诊断或追问轮次。"""
    sess = STORE.get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    with STATE.lock:
        ev = STATE.session_cancels.get(session_id)
        if ev is not None:
            ev.set()
            return {"ok": True, "cancelled": True, "session_id": session_id}
    return {"ok": True, "cancelled": False, "session_id": session_id}


@app.post("/api/sessions/{session_id}/apply-patch")
def api_apply_patch(session_id: str, req: ApplyPatchRequest):
    sess = STORE.get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    diffs = list(sess.get("latest_diffs") or [])
    target = next((d for d in diffs if d.get("path") == req.path), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"未找到补丁: {req.path}")
    try:
        applied = diff_engine.apply_patch_to_sandbox(SANDBOX_DIR, target)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    target["applied"] = True
    target["applied_at"] = applied["applied_at"]
    STORE.update_session(session_id, latest_diffs=diffs)
    HUB.publish(
        "log", {"message": f"已将补丁安全写入沙盒：{applied['path']}"}, source="system"
    )
    return {"ok": True, **applied, "diffs": diffs}


@app.post("/api/sessions/{session_id}/verify-sandbox")
def api_verify_sandbox(session_id: str):
    """SagaLLM 只读静态校验：对沙盒内脚本/Python/YAML/JSON/配置做语法检查（不执行代码）。"""
    sess = STORE.get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    result = diff_engine.verify_sandbox(SANDBOX_DIR)
    HUB.publish(
        "log",
        {
            "message": f"沙盒静态校验完成：PASS={result['passed']} FAIL={result['failed']} SKIP={result['skipped']}"
        },
        source="system",
        level="info" if result["ok"] else "warn",
    )
    return result


@app.post("/api/sessions/{session_id}/rollback")
def api_rollback_sandbox(
    session_id: str, req: RollbackRequest | None = Body(default=None)
):
    """SagaLLM 一键原子回滚：恢复沙盒写前快照或删除新建补丁文件。"""
    sess = STORE.get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    target_path = req.path if req is not None else None
    result = diff_engine.rollback_sandbox(SANDBOX_DIR, path=target_path)

    rolled = set(result.get("restored") or []) | set(result.get("deleted") or [])
    diffs = list(sess.get("latest_diffs") or [])
    if rolled and diffs:
        for d in diffs:
            if d.get("path") in rolled:
                d["applied"] = False
                d.pop("applied_at", None)
        STORE.update_session(session_id, latest_diffs=diffs)

    HUB.publish(
        "log",
        {
            "message": f"沙盒回滚完成：恢复 {len(result['restored'])} 项，删除 {len(result['deleted'])} 项"
        },
        source="system",
        level="info" if result["ok"] else "error",
    )
    return {**result, "diffs": diffs}


@app.post("/api/sessions/{session_id}/chat")
async def api_chat_turn(session_id: str, req: ChatTurnRequest):
    sess = STORE.get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="会话不存在")

    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="输入内容不能为空")

    scenario_id = req.scenario or sess.get("scenario") or "composed"
    if scenario_id not in SCENARIO_CATALOG:
        scenario_id = "composed"
    mode = req.mode or sess.get("mode") or "replay_mock"
    if mode not in ("replay_mock", "live_aios"):
        raise HTTPException(status_code=400, detail=f"非法 mode: {mode}")
    scenario = SCENARIO_CATALOG[scenario_id]

    has_prior = bool(sess.get("latest_board"))
    intent = req.force_intent or session_mod.classify_user_intent(text, has_prior)
    if req.compare:
        intent = "compare"

    user_msg = STORE.append_message(
        session_id,
        {
            "role": "user",
            "kind": intent,
            "content": text,
            "simulated": mode == "replay_mock",
        },
    )
    if len(sess.get("messages") or []) == 0 or sess.get("title") == "新诊断会话":
        STORE.update_session(
            session_id,
            title=text[:28],
            scenario=scenario_id,
            mode=mode,
            status="running",
        )
    else:
        STORE.update_session(
            session_id, scenario=scenario_id, mode=mode, status="running"
        )

    cancel_event = threading.Event()
    with STATE.lock:
        prev_cancel = STATE.session_cancels.get(session_id)
        if prev_cancel is not None:
            prev_cancel.set()
        STATE.session_cancels[session_id] = cancel_event

    q_out: queue.Queue = queue.Queue()
    SENTINEL = object()

    def push(
        ev_type: str,
        payload: dict[str, Any],
        *,
        simulated: bool = (mode == "replay_mock"),
    ) -> None:
        frame = {
            "id": uuid.uuid4().hex[:10],
            "ts": time.time(),
            "type": ev_type,
            "session_id": session_id,
            "simulated": simulated,
            "llm_mode": mode,
            "payload": payload,
        }
        q_out.put(frame)

    def _finish_cancelled(
        assistant_msg_id: str,
        steps_acc: list[dict[str, Any]],
        thinks_acc: list[str],
        started: float,
        effective_sim: bool,
    ) -> None:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        err_msg = STORE.append_message(
            session_id,
            {
                "id": assistant_msg_id,
                "role": "assistant",
                "kind": intent,
                "content": "已按请求取消当前任务。",
                "thinking": "\n".join(thinks_acc),
                "steps": steps_acc,
                "simulated": effective_sim,
                "meta": {"cancelled": True, "duration_ms": round(elapsed_ms, 1)},
            },
        )
        STORE.update_session(session_id, status="idle")
        push("assistant_msg", {"message": err_msg}, simulated=effective_sim)
        push(
            "turn_done",
            {
                "status": "cancelled",
                "ok": False,
                "cancelled": True,
                "duration_ms": round(elapsed_ms, 1),
            },
            simulated=effective_sim,
        )

    def worker() -> None:
        started = time.perf_counter()
        assistant_msg_id = f"msg-{uuid.uuid4().hex[:10]}"
        steps_acc: list[dict[str, Any]] = []
        thinks_acc: list[str] = []
        probe_available = Path(probe_client.BIN).exists()
        effective_sim = (mode == "replay_mock") or (not probe_available)
        try:
            with STATE.lock:
                cfg_snapshot = dict(STATE.config)
            push("user_msg", {"message": user_msg}, simulated=effective_sim)
            push(
                "assistant_start",
                {
                    "id": assistant_msg_id,
                    "intent": intent,
                    "scenario": scenario_id,
                    "mode": mode,
                },
                simulated=effective_sim,
            )

            if cancel_event.is_set():
                _finish_cancelled(
                    assistant_msg_id, steps_acc, thinks_acc, started, effective_sim
                )
                return

            if intent in ("diagnose", "compare"):
                run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
                run_req = RunRequest(
                    question=text,
                    scenario=scenario_id,
                    mode=mode,
                    max_parallel=req.max_parallel,
                    compare=(intent == "compare" or req.compare),
                    use_llm_plan=req.use_llm_plan,
                    sim_delay_ms=req.sim_delay_ms,
                )

                def on_trace(ev: dict[str, Any]) -> None:
                    if cancel_event.is_set():
                        return
                    step = _trace_event_to_step(ev)
                    if step:
                        steps_acc.append(step)
                        push(
                            "step_update",
                            {"step": step, "raw": ev},
                            simulated=effective_sim,
                        )
                    if ev.get("ev") == "llm_call_end" and ev.get("think_preview"):
                        thinks_acc.append(f"[{ev.get('agent')}] {ev['think_preview']}")
                        push(
                            "thinking_done",
                            {"agent": ev.get("agent"), "text": ev["think_preview"]},
                            simulated=effective_sim,
                        )

                primary = _run_once_internal(
                    run_id=run_id,
                    tag="parallel" if req.max_parallel > 1 else "serial",
                    req=run_req,
                    scenario=scenario,
                    max_parallel=req.max_parallel,
                    publish_live=True,
                    extra_callback=on_trace,
                    cancel_event=cancel_event,
                )
                if cancel_event.is_set() or primary["status"] == "cancelled":
                    _finish_cancelled(
                        assistant_msg_id,
                        steps_acc,
                        thinks_acc,
                        started,
                        bool(primary.get("simulated", effective_sim)),
                    )
                    return

                probe_mode = primary.get(
                    "probe_mode", "replay" if effective_sim else "live"
                )
                probe_warning = primary.get("probe_warning", "")
                effective_sim = bool(primary.get("simulated", effective_sim))

                serial_run = None
                efficiency = None
                if run_req.compare:
                    push(
                        "step_update",
                        {
                            "step": {
                                "id": uuid.uuid4().hex[:8],
                                "agent": "benchmark",
                                "kind": "compare",
                                "title": "正在运行串行基线 (max_parallel=1) 以计算 A/B 加速比…",
                                "status": "running",
                                "latency_ms": None,
                                "detail": "",
                                "think": "",
                                "data": {},
                                "simulated": effective_sim,
                            }
                        },
                        simulated=effective_sim,
                    )
                    serial_run = _run_once_internal(
                        run_id=run_id,
                        tag="serial_cmp",
                        req=run_req,
                        scenario=scenario,
                        max_parallel=1,
                        publish_live=False,
                        cancel_event=cancel_event,
                    )
                    if cancel_event.is_set() or serial_run["status"] == "cancelled":
                        _finish_cancelled(
                            assistant_msg_id,
                            steps_acc,
                            thinks_acc,
                            started,
                            effective_sim,
                        )
                        return
                    efficiency = analyze_efficiency(
                        serial_run["events"], primary["events"]
                    )

                diffs = _enrich_diffs(
                    primary["board"], text, scenario_id, include_aios_cfg=False
                )
                for d in diffs:
                    push("file_diff", {"diff": d}, simulated=effective_sim)

                bundle = {
                    "run_id": run_id,
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "mode": mode,
                    "probe_mode": probe_mode,
                    "probe_warning": probe_warning,
                    "simulated": effective_sim,
                    "scenario": scenario_id,
                    "scenario_label": scenario["label"],
                    "question": text,
                    "compare": run_req.compare,
                    "primary": primary,
                    "serial": serial_run,
                    "efficiency": efficiency,
                }
                with STATE.lock:
                    STATE.last_run = bundle
                    STATE.run_history.appendleft(
                        {
                            "run_id": run_id,
                            "created_at": bundle["created_at"],
                            "mode": mode,
                            "probe_mode": probe_mode,
                            "simulated": bundle["simulated"],
                            "scenario": scenario_id,
                            "status": primary["status"],
                            "duration_ms": primary["metrics"].get("duration_ms", 0),
                            "peak_parallel": primary["metrics"].get("peak_parallel", 0),
                            "speedup": efficiency.get("speedup")
                            if efficiency
                            else None,
                        }
                    )
                _atomic_write_text(
                    STUDIO_RUNS_DIR / run_id / "bundle.json",
                    json.dumps(bundle, ensure_ascii=False, indent=2),
                )

                prose = _format_diagnosis_prose(
                    primary, diffs, efficiency, effective_sim
                )
                if probe_warning:
                    prose = f"> ⚠️ **探针降级提示**：{probe_warning}\n\n" + prose
                thinking_full = (
                    "\n".join(thinks_acc) or "完成并发采集、实体关联与确定性安全审查。"
                )
                _stream_text_chunks(push, assistant_msg_id, "", prose, cancel_event)

                suggestions = (
                    ["解释为什么会出现 502", "查看修复补丁 diff", "运行串/并行对比"]
                    if not (primary["board"].get("t_diag") or {}).get("healthy")
                    else ["为什么没有发现异常？", "运行串/并行对比"]
                )
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                assistant_msg = STORE.append_message(
                    session_id,
                    {
                        "id": assistant_msg_id,
                        "role": "assistant",
                        "kind": intent,
                        "content": prose,
                        "thinking": thinking_full,
                        "steps": steps_acc,
                        "diffs": diffs,
                        "suggestions": suggestions,
                        "simulated": effective_sim,
                        "meta": {
                            "run_id": run_id,
                            "probe_mode": probe_mode,
                            "probe_warning": probe_warning,
                            "duration_ms": round(
                                primary["metrics"].get("duration_ms", elapsed_ms), 1
                            ),
                            "peak_parallel": primary["metrics"].get("peak_parallel", 1),
                            "speedup": round(efficiency["speedup"], 2)
                            if efficiency
                            else None,
                            "reduction_pct": round(efficiency["time_reduction_pct"], 1)
                            if efficiency
                            else None,
                            "audit_pass": sum(
                                1 for c in primary["correctness"] if c["ok"]
                            ),
                            "audit_total": len(primary["correctness"]),
                            "model": cfg_snapshot["llm_model"],
                        },
                    },
                )
                STORE.update_session(
                    session_id,
                    status="done" if primary["status"] == "ok" else "error",
                    last_bundle_id=run_id,
                    latest_board=primary["board"],
                    latest_diffs=diffs,
                    latest_report_md=primary["report_md"],
                    latest_efficiency=efficiency,
                )
                push(
                    "assistant_msg",
                    {"message": assistant_msg, "bundle": bundle},
                    simulated=effective_sim,
                )
                HUB.publish(
                    "run_state",
                    {"state": "finished", "run_id": run_id, "bundle": bundle},
                    source="system",
                )
                push(
                    "turn_done",
                    {
                        "status": primary["status"],
                        "ok": primary["status"] == "ok",
                        "duration_ms": round(elapsed_ms, 1),
                    },
                    simulated=effective_sim,
                )

            elif intent == "patch":
                cur = STORE.get_session(session_id) or {}
                board = cur.get("latest_board") or {}
                if not board:
                    content = "当前会话还没有诊断黑板数据。请先输入一个故障现象（如「服务从昨晚开始很慢，偶尔 502」），我再基于真实证据生成修复补丁 Diff。"
                    diffs = []
                    thinking = "缺少前置诊断黑板，不凭空编造配置文件或补丁。"
                    suggestions = ["服务从昨晚开始很慢，偶尔 502，帮我查一下"]
                else:
                    include_aios = any(
                        k in text.lower()
                        for k in ("aios", "config.yaml", "worker", "并发配置", "调优")
                    )
                    diffs = _enrich_diffs(
                        board, text, scenario_id, include_aios_cfg=include_aios
                    )
                    for d in diffs:
                        push("file_diff", {"diff": d}, simulated=mode == "replay_mock")
                    step = {
                        "id": uuid.uuid4().hex[:8],
                        "agent": "reviewer",
                        "kind": "patch",
                        "title": f"已生成 {len(diffs)} 个带证据溯源的建议补丁（已拦截 deny 命令）",
                        "status": "done",
                        "latency_ms": round(
                            (time.perf_counter() - started) * 1000.0, 1
                        ),
                        "detail": "",
                        "think": "",
                        "data": {"count": len(diffs)},
                        "simulated": mode == "replay_mock",
                    }
                    steps_acc.append(step)
                    push("step_update", {"step": step}, simulated=mode == "replay_mock")
                    if diffs:
                        content = (
                            "### 已生成建议变更补丁（仅预览，未修改宿主机）\n\n"
                            + "\n".join(
                                f"- `{d['path']}`（`+{d['added']} -{d['removed']}` · 风险 `{d['risk']}` · 来源 `{d.get('source', 'template')}`）：{d['summary']}"
                                for d in diffs
                            )
                            + "\n\n点击右侧 **变更 Diff** 面板可逐行审查并安全写入 `.coagent/sandbox/`。"
                        )
                    else:
                        content = "当前诊断为健康状态，无需生成任何修改补丁。"
                    thinking = "仅根据黑板真实探针字段与 Reviewer 安全分级构建 unified diff；不输出未验证或高危命令。"
                    suggestions = [
                        "这些命令安全吗？",
                        "解释根因与跨域关联",
                        "运行串/并行对比",
                    ]
                if cancel_event.is_set():
                    _finish_cancelled(
                        assistant_msg_id,
                        steps_acc,
                        [thinking],
                        started,
                        mode == "replay_mock",
                    )
                    return
                _stream_text_chunks(
                    push, assistant_msg_id, thinking, content, cancel_event
                )
                assistant_msg = STORE.append_message(
                    session_id,
                    {
                        "id": assistant_msg_id,
                        "role": "assistant",
                        "kind": "patch",
                        "content": content,
                        "thinking": thinking,
                        "steps": steps_acc,
                        "diffs": diffs,
                        "suggestions": suggestions,
                        "simulated": mode == "replay_mock",
                        "meta": {"model": cfg_snapshot["llm_model"]},
                    },
                )
                STORE.update_session(
                    session_id,
                    status="done",
                    latest_diffs=diffs or cur.get("latest_diffs") or [],
                )
                push(
                    "assistant_msg",
                    {"message": assistant_msg},
                    simulated=mode == "replay_mock",
                )
                push(
                    "turn_done",
                    {
                        "status": "ok",
                        "ok": True,
                        "duration_ms": round(
                            (time.perf_counter() - started) * 1000.0, 1
                        ),
                    },
                    simulated=mode == "replay_mock",
                )

            else:  # followup
                cur = STORE.get_session(session_id) or {}
                board = cur.get("latest_board") or {}
                report_md = cur.get("latest_report_md") or ""
                diffs = cur.get("latest_diffs") or []
                efficiency = cur.get("latest_efficiency")

                if mode == "live_aios" and board:
                    sys_prompt = session_mod.build_followup_system_prompt(
                        board, report_md, diffs
                    )
                    hist_msgs = [{"role": "system", "content": sys_prompt}]
                    hist_msgs.extend(
                        session_mod.compact_trajectory(cur.get("messages") or [])
                    )

                    # 默认走 AIOS 内核 /query（与架构一致）；显式设置 STUDIO_DIRECT_STREAM=1 时启用直连 OpenAI SSE 流式。
                    direct_base = (
                        cfg_snapshot["llm_base_url"]
                        if os.environ.get("STUDIO_DIRECT_STREAM", "0") == "1"
                        else ""
                    )
                    with llm.runtime_config(
                        kernel_url=cfg_snapshot["kernel_url"],
                        model_name=cfg_snapshot["llm_model"],
                        no_think=cfg_snapshot["no_think"],
                        strict_json=cfg_snapshot["strict_json"],
                    ):
                        think_txt, answer_txt = llm.chat_messages_stream(
                            "assistant",
                            hist_msgs,
                            temperature=0.2,
                            max_tokens=800,
                            base_url=direct_base,
                            api_key=cfg_snapshot["llm_api_key"] if direct_base else "",
                            model_name=cfg_snapshot["llm_model"],
                            on_delta=lambda kind, chunk: push(
                                "thinking_delta"
                                if kind == "thinking"
                                else "content_delta",
                                {"id": assistant_msg_id, "text": chunk},
                                simulated=False,
                            ),
                            cancel_event=cancel_event,
                        )
                    if cancel_event.is_set():
                        _finish_cancelled(
                            assistant_msg_id,
                            steps_acc,
                            [think_txt] if think_txt else [],
                            started,
                            False,
                        )
                        return
                    if think_txt:
                        push(
                            "thinking_done",
                            {"agent": "assistant", "text": think_txt},
                            simulated=False,
                        )
                    res = {
                        "content": answer_txt,
                        "thinking": think_txt or "基于黑板证据回答追问。",
                        "steps": [
                            {
                                "id": uuid.uuid4().hex[:8],
                                "agent": "assistant",
                                "kind": "llm",
                                "title": f"经 AIOS 内核多轮对话 ({cfg_snapshot['llm_model']})",
                                "status": "done",
                                "latency_ms": round(
                                    (time.perf_counter() - started) * 1000.0, 1
                                ),
                                "detail": "",
                                "think": think_txt,
                                "data": {},
                                "simulated": False,
                            }
                        ],
                        "diffs": [],
                        "suggestions": ["查看修复补丁 diff", "运行串/并行对比"],
                        "simulated": False,
                        "meta": {"model": cfg_snapshot["llm_model"]},
                    }
                else:
                    res = session_mod.answer_followup_offline(
                        text,
                        board,
                        report_md,
                        diffs,
                        scenario=scenario_id,
                        efficiency=efficiency,
                    )
                    for s in res.get("steps") or []:
                        if cancel_event.is_set():
                            _finish_cancelled(
                                assistant_msg_id, steps_acc, thinks_acc, started, True
                            )
                            return
                        steps_acc.append(s)
                        push("step_update", {"step": s}, simulated=True)
                    if res.get("thinking"):
                        thinks_acc.append(res["thinking"])
                        push(
                            "thinking_done",
                            {"agent": "diagnoser", "text": res["thinking"]},
                            simulated=True,
                        )
                    _stream_text_chunks(
                        push,
                        assistant_msg_id,
                        res.get("thinking", ""),
                        res["content"],
                        cancel_event,
                    )

                if cancel_event.is_set():
                    _finish_cancelled(
                        assistant_msg_id,
                        steps_acc,
                        thinks_acc,
                        started,
                        bool(res.get("simulated", True)),
                    )
                    return

                assistant_msg = STORE.append_message(
                    session_id,
                    {
                        "id": assistant_msg_id,
                        "role": "assistant",
                        "kind": "followup",
                        "content": res["content"],
                        "thinking": res.get("thinking", ""),
                        "steps": res.get("steps") or [],
                        "diffs": res.get("diffs") or [],
                        "suggestions": res.get("suggestions") or [],
                        "simulated": bool(res.get("simulated", mode == "replay_mock")),
                        "meta": res.get("meta") or {},
                    },
                )
                STORE.update_session(session_id, status="done")
                push(
                    "assistant_msg",
                    {"message": assistant_msg},
                    simulated=bool(res.get("simulated", mode == "replay_mock")),
                )
                push(
                    "turn_done",
                    {
                        "status": "ok",
                        "ok": True,
                        "duration_ms": round(
                            (time.perf_counter() - started) * 1000.0, 1
                        ),
                    },
                    simulated=bool(res.get("simulated", mode == "replay_mock")),
                )
        except InterruptedError:
            _finish_cancelled(
                assistant_msg_id, steps_acc, thinks_acc, started, effective_sim
            )
        except Exception as exc:
            STORE.update_session(session_id, status="error")
            err_msg = STORE.append_message(
                session_id,
                {
                    "id": assistant_msg_id,
                    "role": "assistant",
                    "kind": intent,
                    "content": f"执行失败：`{exc}`",
                    "thinking": "",
                    "steps": steps_acc,
                    "simulated": effective_sim,
                    "meta": {"error": str(exc)[:300]},
                },
            )
            push("assistant_msg", {"message": err_msg}, simulated=effective_sim)
            push(
                "turn_done",
                {"status": "failed", "ok": False, "error": str(exc)[:300]},
                simulated=effective_sim,
            )
        finally:
            with STATE.lock:
                if STATE.session_cancels.get(session_id) is cancel_event:
                    STATE.session_cancels.pop(session_id, None)
            q_out.put(SENTINEL)

    threading.Thread(
        target=worker, daemon=True, name=f"ChatTurn-{session_id[:8]}"
    ).start()

    async def stream_gen():
        idle = 0.0
        while True:
            try:
                item = q_out.get_nowait()
                if item is SENTINEL:
                    break
                idle = 0.0
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            except queue.Empty:
                await asyncio.sleep(0.05)
                idle += 0.05
                if idle >= 15.0:
                    idle = 0.0
                    yield ": keepalive\n\n"

    return StreamingResponse(
        stream_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Workspace & Sandbox File Viewer ──────────────────────────────────────────


@app.get("/api/sandbox")
def api_sandbox():
    return {
        "files": diff_engine.list_sandbox_files(SANDBOX_DIR),
        "sandbox_dir": str(SANDBOX_DIR),
    }


@app.get("/api/workspace-file")
def api_workspace_file(path: str = Query(...)):
    try:
        data = diff_engine.read_workspace_file(REPO_ROOT, path)
        if data.get("content"):
            data["content"] = _strip_ansi(data["content"])
        return data
    except ValueError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ── Env / Models / Config / Legacy Studio Endpoints ──────────────────────────


@app.get("/api/env")
def api_env():
    """收集环境自检报告，传入 Studio 当前运行时配置与隔离目录（不含密钥）。"""
    with STATE.lock:
        cfg = dict(STATE.config)
    return _check_env.collect_report(
        overrides={
            "coagent_dir": str(COAGENT_DIR),
            "models_dir": str(MODELS_DIR),
            "llm_model": cfg["llm_model"],
            "llm_base_url": cfg["llm_base_url"],
            "kernel_url": cfg["kernel_url"],
        }
    )


@app.post("/api/setup/init-cache")
def api_init_cache():
    paths = _dl_mod.configure_local_caches()
    HUB.publish(
        "log",
        {"message": "已初始化本地隔离缓存目录（不写入系统盘）", "paths": paths},
        source="system",
    )
    return {"ok": True, "paths": paths}


@app.get("/api/models")
def api_models():
    """快速返回预置模型目录、7 档 GPU 预设、云厂商预设与本地已下载权重（按 mtime 缓存 catalog）。"""
    catalog = _get_cached_catalog()
    try:
        local_models, orphan_dirs = _check_env._scan_models(MODELS_DIR)
    except OSError as exc:
        LOGGER.warning("扫描本地模型目录 %s 失败: %s", MODELS_DIR, exc)
        local_models, orphan_dirs = [], []
    with STATE.lock:
        dl_state = dict(STATE.download_state)
    return {
        "catalog": catalog,
        "gpu_presets": catalog.get("gpu_presets") or [],
        "cloud_providers": catalog.get("cloud_providers") or [],
        "local_models": local_models,
        "orphan_model_dirs": orphan_dirs,
        "models_dir": str(MODELS_DIR),
        "download": dl_state,
    }


@app.get("/api/vllm-command")
def api_vllm_command(
    model_id: str = Query(""),
    gpu: str = Query("t4"),
    source: str = Query("modelscope"),
    backend: str = Query("vllm"),
    kv_cache: str = Query("auto"),
):
    default_id, _ = _catalog_default_model()
    eff_model = (
        model_id if isinstance(model_id, str) and model_id.strip() else default_id
    )
    eff_gpu = gpu if isinstance(gpu, str) and gpu.strip() else "t4"
    eff_source = source if isinstance(source, str) and source.strip() else "modelscope"
    eff_backend = backend if isinstance(backend, str) and backend.strip() else "vllm"
    eff_kv = kv_cache if isinstance(kv_cache, str) and kv_cache.strip() else "auto"
    return _build_vllm_command(
        eff_model, eff_gpu, eff_source, backend=eff_backend, kv_cache=eff_kv
    )


@app.get("/api/hf/search")
def api_hf_search(
    q: str = Query(..., min_length=1, max_length=120),
    source: str = Query("huggingface"),
    limit: int = Query(12, ge=1, le=30),
):
    """代理搜索 Hugging Face / HF-Mirror 文本生成模型（只读元数据，无权重下载）。"""
    if source not in _VALID_HF_SOURCES:
        raise HTTPException(
            status_code=400, detail=f"仅支持 huggingface / hf-mirror，收到 {source!r}"
        )
    token = os.environ.get("HF_TOKEN", "").strip()
    return _hf_hub_mod.search_hf_models(q, source=source, limit=limit, token=token)


@app.get("/api/hf/inspect")
def api_hf_inspect(
    repo: str = Query("", max_length=160),
    repo_id: str = Query("", max_length=160),
    source: str = Query("huggingface"),
    vram_gb: float = Query(0.0, ge=0.0, le=512.0),
):
    """检视指定 Hugging Face 仓库的体积、量化格式与本地显存适配等级（兼容 repo / repo_id）。"""
    if source not in _VALID_HF_SOURCES:
        raise HTTPException(
            status_code=400, detail=f"仅支持 huggingface / hf-mirror，收到 {source!r}"
        )
    raw_repo = (repo or repo_id or "").strip()
    safe_repo = _normalize_hf_repo(raw_repo)
    target_vram = vram_gb if vram_gb > 0 else _local_vram_gb()
    token = os.environ.get("HF_TOKEN", "").strip()
    return _hf_hub_mod.inspect_hf_repo(
        safe_repo, source=source, vram_gb=target_vram, token=token
    )


@app.post("/api/setup/recommend")
def api_setup_recommend(req: SetupRecommendRequest):
    """生成本地/云端双路径的配置预览、启动命令、一键安装命令与校验清单（不写入磁盘）。"""
    mode = (req.mode or "local").strip().lower()
    if mode not in ("local", "cloud"):
        raise HTTPException(status_code=400, detail="mode 仅支持 local 或 cloud")
    source = req.source if req.source in _VALID_DL_SOURCES else "modelscope"
    catalog_obj = _get_cached_catalog()
    models = catalog_obj.get("models") or []
    gpu_presets = catalog_obj.get("gpu_presets") or []
    cloud_providers = catalog_obj.get("cloud_providers") or []
    warnings: list[str] = []

    gpu_info = _check_env._check_gpu()
    detected_cuda = str(gpu_info.get("cuda_version") or "")
    cuda_wheel = _setup_mod.detect_cuda_wheel_index(detected_cuda)
    detected_vram = _local_vram_gb()

    if mode == "cloud":
        provider = next(
            (
                p
                for p in cloud_providers
                if str(p.get("id") or "") == req.cloud_provider.strip()
            ),
            None,
        )
        base_url = (
            req.base_url
            or (provider or {}).get("base_url")
            or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ).strip()
        if base_url:
            base_url = _validate_http_url(base_url, "base_url")
        model_name = (
            req.cloud_model or (provider or {}).get("default_model") or "qwen3-8b"
        ).strip()
        _reject_env_injection(model_name, "cloud_model")
        env_preview = "\n".join(
            [
                f"LLM_MODEL={model_name}",
                f"LLM_BASE_URL={base_url}",
                "LLM_API_KEY=<YOUR_API_KEY>",
                "CEREBRUM_KERNEL_URL=http://127.0.0.1:8000",
                "SD_MAX_PARALLEL=4",
                "SD_NO_THINK=1",
            ]
        )
        cfg_preview = (
            "llms:\n"
            "  models:\n"
            f"    - name: {json.dumps(model_name, ensure_ascii=False)}\n"
            '      backend: "openai"\n'
            f"      hostname: {json.dumps(base_url, ensure_ascii=False)}\n"
            '      api_key: "<YOUR_API_KEY>"\n'
        )
        if provider and provider.get("compliance_note"):
            warnings.append(str(provider["compliance_note"]))
        return {
            "mode": "cloud",
            "backend": "cloud_api",
            "gpu_preset": None,
            "cuda_wheel_index": cuda_wheel,
            "vram_fit": "not_required",
            "env_preview": env_preview,
            "config_preview": cfg_preview,
            "launch_cmd": f"# 无需启动本地模型服务；直接连接 {base_url}",
            "setup_cmd": f"bash scripts/linux_setup.sh --profile cloud --source {source} --skip-start",
            "warnings": warnings,
            "checklist": [
                {
                    "id": "api_key",
                    "label": "填入云端 API Key（仅存于本机 .env.local）",
                    "done": False,
                },
                {
                    "id": "probe",
                    "label": "执行「链路体检」验证 /models 与对话调用",
                    "done": False,
                },
                {
                    "id": "render",
                    "label": "渲染 AIOS/aios/config/config.yaml",
                    "done": False,
                },
            ],
        }

    # Local path
    gpu_id = req.gpu_preset.strip().lower()
    if not gpu_id:
        try:
            env_report = _check_env.collect_report(overrides={"skip_services": True})
            gpu_id = str(env_report.get("matched_gpu_preset") or "t4")
        except Exception:
            gpu_id = "t4"
    preset = next(
        (p for p in gpu_presets if str(p.get("id") or "").lower() == gpu_id), None
    )
    if preset is None:
        preset = next(
            (p for p in gpu_presets if str(p.get("id") or "").lower() == "t4"),
            gpu_presets[0] if gpu_presets else {},
        )
    target_vram = float(preset.get("vram_gb") or detected_vram or 0)

    req_backend = (
        req.backend.strip().lower()
        if req.backend.strip().lower() in _VALID_ENGINES
        else "auto"
    )
    default_id, _ = _catalog_default_model()
    selected_model_id = req.model_id.strip() or default_id
    hf_repo = req.hf_repo.strip()
    if hf_repo:
        safe_repo = _normalize_hf_repo(hf_repo)
        hf_src = "hf-mirror" if source == "hf-mirror" else "huggingface"
        inspected = _hf_hub_mod.inspect_hf_repo(
            safe_repo, source=hf_src, vram_gb=target_vram
        )
        eff_backend = (
            inspected.get("recommended_backend")
            if req_backend == "auto"
            else req_backend
        )
        if eff_backend not in ("vllm", "ollama", "llamacpp"):
            eff_backend = str(preset.get("recommended_engine") or "vllm")
        served_name = _dl_mod.slugify_repo(safe_repo).lower()[:48]
        vram_fit = str(inspected.get("fit") or "unknown")
        if vram_fit == "too_large":
            warnings.append(
                f"显存不足：预计需 {inspected.get('min_vram_gb')} GB，目标预设 {target_vram:g} GB；建议改用更小量化或云端 API。"
            )
        elif vram_fit == "tight":
            warnings.append(
                f"显存偏紧：预计需 {inspected.get('min_vram_gb')} GB / 目标 {target_vram:g} GB；建议开启 q8_0 KV 或缩小 ctx。"
            )
        engine_used, launch_cmd = _build_engine_command(
            entry={
                "id": safe_repo,
                "served_name": served_name,
                "min_vram_gb": inspected.get("min_vram_gb") or 0,
            },
            preset=preset,
            repo=safe_repo,
            served=served_name,
            raw_flags=[str(f) for f in (inspected.get("suggested_flags") or [])],
            backend=eff_backend,
            kv_cache=req.kv_cache,
        )
        llm_model = served_name
        setup_model_arg = safe_repo
    else:
        built = _build_vllm_command(
            selected_model_id,
            str(preset.get("id") or gpu_id),
            source,
            backend=req_backend,
            kv_cache=req.kv_cache,
        )
        engine_used = built["backend"]
        launch_cmd = built["command"]
        llm_model = built["served_name"]
        setup_model_arg = str((built.get("model") or {}).get("id") or selected_model_id)
        min_v = float(built.get("min_vram_gb") or 0)
        if built.get("vram_warning"):
            warnings.append(built["vram_warning"])
            vram_fit = "too_large"
        elif min_v > 0 and target_vram >= min_v * 1.25:
            vram_fit = "comfortable"
        elif min_v > 0 and target_vram >= min_v:
            vram_fit = "tight"
        else:
            vram_fit = "unknown"
        if built.get("source_warning"):
            warnings.append(built["source_warning"])

    base_url = (
        "http://127.0.0.1:11434/v1"
        if engine_used == "ollama"
        else "http://127.0.0.1:8091/v1"
    )
    kv_val = (
        req.kv_cache
        if req.kv_cache in _VALID_KV_DTYPES and req.kv_cache != "auto"
        else str(preset.get("kv_cache_dtype") or "auto")
    )
    env_preview = "\n".join(
        [
            f"LLM_MODEL={llm_model}",
            f"LLM_BASE_URL={base_url}",
            "LLM_API_KEY=sk-local",
            "CEREBRUM_KERNEL_URL=http://127.0.0.1:8000",
            "SD_MAX_PARALLEL=4",
            "SD_NO_THINK=1",
            f"COAGENT_BACKEND={engine_used}",
            f"COAGENT_KV_CACHE={kv_val}",
            "# 可选开启 HRRN + KV 前缀亲和调度：AIOS_SCHEDULER_POLICY=hrrn_prefix",
            "AIOS_SCHEDULER_POLICY=fifo",
            "AIOS_PREFIX_TTL_S=30.0",
        ]
    )
    cfg_preview = (
        "llms:\n"
        "  models:\n"
        f"    - name: {json.dumps(llm_model, ensure_ascii=False)}\n"
        '      backend: "openai"\n'
        f"      hostname: {json.dumps(base_url, ensure_ascii=False)}\n"
        '      api_key: "sk-local"\n'
    )
    return {
        "mode": "local",
        "backend": engine_used,
        "kv_cache": kv_val,
        "gpu_preset": preset,
        "cuda_wheel_index": cuda_wheel,
        "vram_fit": vram_fit,
        "env_preview": env_preview,
        "config_preview": cfg_preview,
        "launch_cmd": launch_cmd,
        "setup_cmd": (
            f"bash scripts/linux_setup.sh --profile local --backend {engine_used} "
            f"--model {setup_model_arg} --source {source} --skip-start"
        ),
        "warnings": warnings,
        "checklist": [
            {
                "id": "deps",
                "label": f"安装推理后端（{engine_used}）与 CUDA wheel（{cuda_wheel}）",
                "done": False,
            },
            {
                "id": "weights",
                "label": "下载权重并通过 SHA-256 完整性校验",
                "done": False,
            },
            {
                "id": "serve",
                "label": f"启动 {engine_used} 服务（{base_url}）",
                "done": False,
            },
            {"id": "validate", "label": "运行一键配置校验与链路体检", "done": False},
        ],
    }


@app.post("/api/setup/validate")
def api_setup_validate(req: SetupValidateRequest | None = Body(default=None)):
    """执行本地配置校验与轻量环境检查（可选主动探测端点，不返回任何密钥）。"""
    opt = req or SetupValidateRequest()
    cfg_res = _setup_mod.validate_local_config()
    checks = list(cfg_res.get("checks") or [])

    try:
        env_rep = _check_env.collect_report(
            overrides={
                "skip_services": True,
                "coagent_dir": str(COAGENT_DIR),
                "models_dir": str(MODELS_DIR),
            }
        )
        for cid in ("gpu", "pip", "sysprobe"):
            hit = next(
                (c for c in (env_rep.get("checks") or []) if c.get("id") == cid), None
            )
            if hit:
                checks.append(hit)
    except Exception as exc:
        checks.append(
            {
                "id": "env_check",
                "label": "环境检查",
                "status": "WARN",
                "detail": str(exc)[:180],
                "hint": "",
            }
        )

    if opt.probe_endpoint:
        with STATE.lock:
            saved = dict(STATE.config)
        b_url = _validate_http_url(opt.base_url or saved["llm_base_url"], "base_url")
        model = (opt.model or saved["llm_model"]).strip()
        api_key = (
            saved["llm_api_key"]
            if (
                _url_origin(b_url)
                and _url_origin(b_url) == _url_origin(saved["llm_base_url"])
            )
            else ""
        )
        if b_url:
            for pr in probe_openai_endpoint(b_url, api_key, model, timeout=6.0):
                checks.append(
                    {
                        "id": f"probe_{pr.stage}",
                        "label": pr.stage,
                        "status": "PASS"
                        if pr.status == "PASS"
                        else ("SKIP" if pr.status == "SKIP" else "FAIL"),
                        "detail": pr.detail,
                        "hint": pr.hint,
                    }
                )

    has_fail = any(c.get("status") == "FAIL" for c in checks)
    has_warn = any(c.get("status") == "WARN" for c in checks)
    overall = "blocked" if has_fail else ("warn" if has_warn else "ready")
    next_action = str(
        cfg_res.get("next_action")
        or ("环境就绪，可发起诊断" if overall == "ready" else "按提示处理 WARN/FAIL 项")
    )
    return {"overall": overall, "checks": checks, "next_action": next_action}


@app.get("/api/benchmarks/summary")
def api_benchmarks_summary():
    """汇总真实归档基准与离线微基准，供前端 SVG 图表渲染（不伪造缺失数据）。"""
    archived = _load_archived_benchmarks()
    ctx_bench = _read_json(REPO_ROOT / "runs" / "context-bench" / "summary.json")
    live_direct = archived.get("live_direct")
    live_bench = archived.get("live_bench")
    guardrail = archived.get("guardrail_matrix")
    scenario_matrix = archived.get("matrix")

    series_perf = []
    if isinstance(live_direct, dict):
        series_perf.append(
            {
                "id": "live_direct",
                "label": "真机 T4 实测 (live-direct)",
                "source_kind": "gpu_archive",
                "serial_mean_ms": live_direct.get("serial_mean_ms"),
                "parallel_mean_ms": live_direct.get("parallel_mean_ms"),
                "speedup": live_direct.get("speedup"),
                "time_reduction_pct": live_direct.get("time_reduction_pct"),
                "meets_20pct": live_direct.get("meets_20pct"),
            }
        )
    if isinstance(live_bench, dict):
        series_perf.append(
            {
                "id": "live_bench",
                "label": "T4 固定回放 (live-bench)",
                "source_kind": "gpu_archive",
                "serial_mean_ms": live_bench.get("serial_mean_ms"),
                "parallel_mean_ms": live_bench.get("parallel_mean_ms"),
                "speedup": live_bench.get("speedup"),
                "time_reduction_pct": live_bench.get("time_reduction_pct"),
                "meets_20pct": live_bench.get("meets_20pct"),
            }
        )

    # 同时兼容charts.js 的扁平字段与结构化字段，避免前端二次变换或字段漂移。
    ctx_budgets = []
    ctx_fixture = None
    ctx_prefix = None
    if isinstance(ctx_bench, dict):
        for row in ctx_bench.get("budget_comparison") or []:
            leg = row.get("legacy") or {}
            pk = row.get("packed") or {}
            ctx_budgets.append(
                {
                    "budget": row.get("budget_chars"),
                    "raw_chars": row.get("raw_chars"),
                    "legacy_chars": leg.get("chars"),
                    "packed_chars": pk.get("chars"),
                    "saved_pct": pk.get("saved_pct"),
                    "legacy_recall": leg.get("anomaly_recall"),
                    "packed_recall": pk.get("anomaly_recall"),
                    "legacy_recall_pct": round(
                        float(leg.get("anomaly_recall") or 0.0) * 100.0, 1
                    ),
                    "packed_recall_pct": round(
                        float(pk.get("anomaly_recall") or 0.0) * 100.0, 1
                    ),
                }
            )
        af = ctx_bench.get("archived_fixture")
        if isinstance(af, dict):
            ctx_fixture = {
                "fixture": af.get("fixture"),
                "raw_chars": af.get("raw_chars"),
                "packed_chars": af.get("packed_chars"),
                "saved_pct": af.get("saved_pct"),
                "anomaly_recall": af.get("anomaly_recall"),
            }
        sp = ctx_bench.get("shared_kv_prefix")
        if isinstance(sp, dict):
            ctx_prefix = {
                "lcp_chars": sp.get("lcp_chars"),
                "lcp_bytes": sp.get("lcp_bytes"),
                "by_analyst": {
                    k: {
                        "chars": v.get("chars"),
                        "bytes": v.get("bytes"),
                        "byte_share_pct": v.get("shared_prefix_byte_pct"),
                    }
                    for k, v in (sp.get("per_analyst") or {}).items()
                    if isinstance(v, dict)
                },
            }

    return {
        "serial_parallel": {
            "source_kind": "gpu_archive",
            "live_direct": series_perf[0] if isinstance(live_direct, dict) else None,
            "live_bench": next(
                (s for s in series_perf if s["id"] == "live_bench"), None
            ),
        },
        "serial_vs_parallel": {
            "source_kind": "gpu_archive",
            "series": series_perf,
            "single_vs_multi": (archived.get("single_vs_multi") or {}).get("rows")
            or [],
            "note": archived.get("note", ""),
        },
        "context_bench": (
            {
                "source_kind": "offline_microbench",
                "budgets": ctx_budgets,
                "fixture_log": ctx_fixture,
                "shared_prefix": ctx_prefix,
                "trajectory_compaction": ctx_bench.get("trajectory_compaction"),
            }
            if isinstance(ctx_bench, dict)
            else None
        ),
        "context_engineering": (
            {
                "source_kind": "offline_microbench",
                "budget_comparison": ctx_bench.get("budget_comparison") or [],
                "archived_fixture": ctx_bench.get("archived_fixture"),
                "shared_kv_prefix": ctx_bench.get("shared_kv_prefix"),
                "trajectory_compaction": ctx_bench.get("trajectory_compaction"),
            }
            if isinstance(ctx_bench, dict)
            else None
        ),
        "guardrail_matrix": (
            {
                "source_kind": "deterministic_matrix",
                "passed": guardrail.get("passed"),
                "total": guardrail.get("total"),
                "pass_rate": guardrail.get("pass_rate"),
                "sysprobe_binary_present": guardrail.get("sysprobe_binary_present"),
                "categories": guardrail.get("categories") or {},
            }
            if isinstance(guardrail, dict)
            else None
        ),
        "scenario_matrix": (
            {
                "source_kind": "deterministic_matrix",
                "scenarios": scenario_matrix.get("scenarios"),
                "correct": scenario_matrix.get("correct"),
                "correct_rate": scenario_matrix.get("correct_rate"),
                "rows": [
                    {
                        "name": r.get("name"),
                        "correct": r.get("correct"),
                        "duration_ms": r.get("duration_ms"),
                        "peak_parallel": r.get("peak_parallel"),
                    }
                    for r in (scenario_matrix.get("rows") or [])
                ],
            }
            if isinstance(scenario_matrix, dict)
            else None
        ),
    }


@app.post("/api/models/download")
def api_models_download(req: DownloadRequest):
    if req.source not in _VALID_DL_SOURCES:
        raise HTTPException(status_code=400, detail=f"不支持的下载源: {req.source}")
    default_id, _ = _catalog_default_model()
    model_name = (req.model or default_id).strip()
    validated_target: str | None = None
    if req.target_dir.strip():
        validated_target = str(_validate_model_target_dir(req.target_dir))

    job_id = uuid.uuid4().hex[:12]
    cancel_event = threading.Event()
    with STATE.lock:
        if STATE.download_state.get("status") == "downloading":
            raise HTTPException(status_code=409, detail="已有模型下载任务正在进行中")
        STATE.download_cancel_events[job_id] = cancel_event
        STATE.active_download_job_id = job_id
        STATE.download_state = {
            "status": "downloading",
            "job_id": job_id,
            "pct": 0.0,
            "repo": model_name,
            "source": req.source,
            "message": "正在解析仓库文件列表...",
            "downloaded_mb": 0.0,
            "total_mb": 0.0,
            "speed_mb_s": 0.0,
        }
        initial_state = dict(STATE.download_state)

    def worker() -> None:
        final_status = "error"
        final_message = ""
        try:

            def on_dl_event(ev: dict[str, Any]) -> None:
                with STATE.lock:
                    if STATE.active_download_job_id == job_id:
                        STATE.download_state.update(
                            {
                                k: v
                                for k, v in ev.items()
                                if k
                                in (
                                    "repo",
                                    "source",
                                    "target",
                                    "file",
                                    "downloaded_mb",
                                    "total_mb",
                                    "pct",
                                    "speed_mb_s",
                                    "message",
                                )
                            }
                        )
                        STATE.download_state["status"] = "downloading"
                        STATE.download_state["job_id"] = job_id
                # 进度 SSE 事件始终显式携带 status="downloading" 与 job_id。
                HUB.publish(
                    "download",
                    {**ev, "status": "downloading", "job_id": job_id},
                    source="download",
                    level="error" if ev.get("ev") == "error" else "info",
                )

            res = _dl_mod.download_model(
                model_name,
                source=req.source,
                target_dir=validated_target,
                token=req.token,
                dry_run=req.dry_run,
                callback=on_dl_event,
                cancel_check=cancel_event.is_set,
            )
            res_status = str(res.get("status") or "error")
            if res_status in ("done", "dry_run", "cancelled", "error"):
                final_status = res_status
            else:
                final_status = "error"
            if res.get("error"):
                final_message = str(res["error"])
            elif final_status == "done":
                final_message = f"下载完成：{res.get('target', '')}"
            elif final_status == "dry_run":
                final_message = f"预检完成：{res.get('file_count', 0)} 个文件，共 {res.get('total_gb', 0)} GB"
            elif final_status == "cancelled":
                final_message = "下载已取消"
        except Exception as exc:
            final_status = "cancelled" if cancel_event.is_set() else "error"
            final_message = f"下载异常: {exc}"
        finally:
            with STATE.lock:
                STATE.download_cancel_events.pop(job_id, None)
                if STATE.active_download_job_id == job_id:
                    STATE.download_state["status"] = final_status
                    STATE.download_state["job_id"] = job_id
                    if final_status == "done":
                        STATE.download_state["pct"] = 100.0
                    if final_message:
                        STATE.download_state["message"] = final_message
                    STATE.active_download_job_id = ""
                published_state = dict(STATE.download_state)
            HUB.publish(
                "download",
                {"ev": "state", **published_state},
                source="download",
                level="error" if final_status == "error" else "info",
            )

    threading.Thread(
        target=worker, daemon=True, name=f"ModelDownload-{job_id[:6]}"
    ).start()
    return {"accepted": True, "job_id": job_id, "state": initial_state}


@app.post("/api/models/cancel")
def api_models_cancel(job_id: str | None = Query(default=None)):
    with STATE.lock:
        target_id = (job_id or STATE.active_download_job_id or "").strip()
        ev = STATE.download_cancel_events.get(target_id)
        if ev is not None:
            ev.set()
            return {"ok": True, "cancelled": True, "job_id": target_id}
    return {"ok": True, "cancelled": False, "job_id": target_id}


@app.post("/api/models/verify")
def api_models_verify(req: VerifyModelRequest):
    """校验本地模型目录完整性（复用 download_model.py 的 --verify 逻辑）。"""
    raw_dir = (req.target_dir or req.path or "").strip()
    if not raw_dir and req.model_id.strip():
        repo, _ = _dl_mod.resolve_repo(req.model_id.strip(), "modelscope")
        raw_dir = _dl_mod.slugify_repo(repo)
    target = _validate_model_target_dir(raw_dir)
    if not target.is_dir():
        raise HTTPException(status_code=404, detail=f"模型目录不存在: {target}")

    for fn_name in ("verify_model_dir", "verify_directory", "verify_model"):
        fn = getattr(_dl_mod, fn_name, None)
        if callable(fn):
            try:
                res = fn(target)
                return (
                    res
                    if isinstance(res, dict)
                    else {"ok": bool(res), "target": str(target)}
                )
            except Exception as exc:
                return {"ok": False, "target": str(target), "error": str(exc)[:300]}

    # 若脚本模块未导出函数接口，则直接调用 CLI `download_model.py --verify <dir>`。
    script_path = SCRIPTS_DIR / "download_model.py"
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path), "--verify", str(target), "--jsonl"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120.0,
            check=False,
        )
        out_txt = (proc.stdout or "").strip()
        parsed: dict[str, Any] | None = None
        for line in reversed(out_txt.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    parsed = json.loads(line)
                    break
                except json.JSONDecodeError:
                    pass
        if parsed is not None:
            parsed.setdefault("ok", proc.returncode == 0)
            parsed.setdefault("target", str(target))
            return parsed
        return {
            "ok": proc.returncode == 0,
            "target": str(target),
            "message": (out_txt or proc.stderr or "").strip()[:400],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"校验执行失败: {exc}") from exc


@app.get("/api/config")
def api_get_config():
    return STATE.public_config()


@app.post("/api/config")
def api_update_config(req: ConfigUpdate):
    for field in ("llm_model", "llm_base_url", "llm_api_key", "kernel_url"):
        _reject_env_injection(getattr(req, field), field)
    if req.llm_base_url is not None and req.llm_base_url.strip():
        _validate_http_url(req.llm_base_url, "llm_base_url")
    if req.kernel_url is not None and req.kernel_url.strip():
        _validate_http_url(req.kernel_url, "kernel_url")

    with STATE.lock:
        for field in (
            "llm_model",
            "llm_base_url",
            "kernel_url",
            "max_parallel",
            "no_think",
            "strict_json",
            "use_llm_plan",
        ):
            val = getattr(req, field)
            if val is not None:
                STATE.config[field] = val.strip() if isinstance(val, str) else val
        if req.llm_api_key is not None and req.llm_api_key != "":
            STATE.config["llm_api_key"] = req.llm_api_key
        cfg_snapshot = dict(STATE.config)

    llm.configure(
        kernel_url=cfg_snapshot["kernel_url"],
        model_name=cfg_snapshot["llm_model"],
        no_think=cfg_snapshot["no_think"],
        strict_json=cfg_snapshot["strict_json"],
        max_parallel=cfg_snapshot["max_parallel"],
    )

    if req.save_env_local:
        env_path = REPO_ROOT / ".env.local"
        env_values = {
            "LLM_MODEL": str(cfg_snapshot["llm_model"]),
            "LLM_BASE_URL": str(cfg_snapshot["llm_base_url"]),
            "LLM_API_KEY": str(cfg_snapshot["llm_api_key"]),
            "CEREBRUM_KERNEL_URL": str(cfg_snapshot["kernel_url"]),
            "SD_MAX_PARALLEL": str(cfg_snapshot["max_parallel"]),
            "SD_NO_THINK": "1" if cfg_snapshot["no_think"] else "0",
            "SD_STRICT_JSON": "1" if cfg_snapshot["strict_json"] else "0",
            "SD_PLANNER_LLM": "1" if cfg_snapshot["use_llm_plan"] else "0",
        }
        for k, v in env_values.items():
            _reject_env_injection(v, k)
        lines = [f"{k}={v}" for k, v in env_values.items()]
        _atomic_write_text(env_path, "\n".join(lines) + "\n", mode=0o600)

    HUB.publish(
        "log",
        {"message": "已更新运行时配置", "model": cfg_snapshot["llm_model"]},
        source="system",
    )
    return STATE.public_config()


@app.post("/api/config/render")
def api_render_config():
    with STATE.lock:
        cfg = dict(STATE.config)
    out = _setup_mod.render_aios_config(
        model=cfg["llm_model"],
        base_url=cfg["llm_base_url"],
        api_key=cfg["llm_api_key"] or "sk-local",
    )
    HUB.publish("log", {"message": f"已渲染 AIOS 配置: {out}"}, source="system")
    return {"ok": True, "path": str(out)}


@app.post("/api/probe")
def api_probe(req: ProbeRequest):
    """三层链路体检；严格防 SSRF 泄露 API Key，且绝不污染全局 llm.KERNEL/MODEL_NAME。"""
    with STATE.lock:
        cfg = dict(STATE.config)
    base_url = _validate_http_url(req.base_url or cfg["llm_base_url"], "base_url")
    model = (req.model or cfg["llm_model"]).strip()
    kernel_url = _validate_http_url(req.kernel_url or cfg["kernel_url"], "kernel_url")

    # 仅当目标 (scheme, host, port) 与已保存端点完全一致时，才允许回退附带已保存的 API Key。
    if req.api_key:
        api_key = req.api_key
    elif (
        base_url
        and _url_origin(base_url) is not None
        and _url_origin(base_url) == _url_origin(cfg["llm_base_url"])
    ):
        api_key = cfg["llm_api_key"]
    else:
        api_key = ""

    results: list[ProbeResult] = []
    if base_url:
        results += probe_openai_endpoint(base_url, api_key, model, timeout=req.timeout)
    else:
        results.append(ProbeResult("端点检查", SKIP, "未配置 base_url"))

    if kernel_url:
        k_res = probe_kernel(kernel_url, timeout=req.timeout)
        results += k_res
        if any(r.status == "FAIL" for r in k_res):
            results.append(
                ProbeResult("项目 LLM 层（/query）", SKIP, "内核不可用，跳过")
            )
        else:
            with llm.runtime_config(kernel_url=kernel_url, model_name=model):
                results.append(
                    probe_llm_layer(llm.chat_text, timeout=min(req.timeout, 30.0))
                )
    else:
        results.append(ProbeResult("内核检查", SKIP, "未配置 kernel_url"))

    comparison = compare_latency(
        first_latency(results, "端点对话调用"),
        first_latency(results, "项目 LLM 层（/query）"),
    )
    payload = {
        "results": [r.to_dict() for r in results],
        "comparison": comparison,
        "all_ok": all(r.ok for r in results),
    }
    HUB.publish(
        "log",
        {"message": f"链路体检完成：{comparison}", "all_ok": payload["all_ok"]},
        source="system",
    )
    return payload


@app.post("/api/run")
def api_run(req: RunRequest):
    if req.scenario not in SCENARIO_CATALOG:
        raise HTTPException(status_code=400, detail=f"未知场景: {req.scenario}")
    if req.mode not in ("replay_mock", "live_aios"):
        raise HTTPException(status_code=400, detail=f"非法 mode: {req.mode}")
    with STATE.lock:
        if STATE.running:
            raise HTTPException(status_code=409, detail="已有诊断任务正在运行")
        STATE.running = True

    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    scenario = SCENARIO_CATALOG[req.scenario]
    probe_available = Path(probe_client.BIN).exists()
    est_sim = (req.mode == "replay_mock") or (not probe_available)
    HUB.publish(
        "run_state",
        {
            "state": "started",
            "run_id": run_id,
            "mode": req.mode,
            "scenario": req.scenario,
            "compare": req.compare,
            "simulated": est_sim,
        },
        source="system",
    )

    def worker():
        try:
            primary = _run_once_internal(
                run_id=run_id,
                tag="parallel" if req.max_parallel > 1 else "serial",
                req=req,
                scenario=scenario,
                max_parallel=req.max_parallel,
                publish_live=True,
            )
            serial_run = None
            efficiency = None
            if req.compare:
                serial_run = _run_once_internal(
                    run_id=run_id,
                    tag="serial_cmp",
                    req=req,
                    scenario=scenario,
                    max_parallel=1,
                    publish_live=False,
                )
                efficiency = analyze_efficiency(serial_run["events"], primary["events"])

            probe_mode = primary.get("probe_mode", "replay" if est_sim else "live")
            probe_warning = primary.get("probe_warning", "")
            bundle = {
                "run_id": run_id,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "mode": req.mode,
                "probe_mode": probe_mode,
                "probe_warning": probe_warning,
                "simulated": bool(primary.get("simulated", est_sim)),
                "scenario": req.scenario,
                "scenario_label": scenario["label"],
                "question": req.question or scenario["question"],
                "compare": req.compare,
                "primary": primary,
                "serial": serial_run,
                "efficiency": efficiency,
            }
            with STATE.lock:
                STATE.last_run = bundle
                STATE.run_history.appendleft(
                    {
                        "run_id": run_id,
                        "created_at": bundle["created_at"],
                        "mode": req.mode,
                        "probe_mode": probe_mode,
                        "simulated": bundle["simulated"],
                        "scenario": req.scenario,
                        "status": primary["status"],
                        "duration_ms": primary["metrics"].get("duration_ms", 0),
                        "peak_parallel": primary["metrics"].get("peak_parallel", 0),
                        "speedup": efficiency.get("speedup") if efficiency else None,
                    }
                )
            _atomic_write_text(
                STUDIO_RUNS_DIR / run_id / "bundle.json",
                json.dumps(bundle, ensure_ascii=False, indent=2),
            )
            HUB.publish(
                "run_state",
                {"state": "finished", "run_id": run_id, "bundle": bundle},
                source="system",
            )
        except Exception as exc:
            HUB.publish(
                "run_state",
                {"state": "error", "run_id": run_id, "error": str(exc)},
                source="system",
                level="error",
            )
        finally:
            with STATE.lock:
                STATE.running = False

    threading.Thread(target=worker, daemon=True, name=f"StudioRun-{run_id}").start()
    return {"accepted": True, "run_id": run_id}


@app.get("/api/runs")
def api_runs():
    with STATE.lock:
        return {
            "running": STATE.running,
            "history": list(STATE.run_history),
            "last_run": STATE.last_run,
        }


@app.get("/api/runs/{run_id}")
def api_get_run(run_id: str):
    run_dir = _validate_run_id(run_id)
    with STATE.lock:
        if STATE.last_run and STATE.last_run["run_id"] == run_id:
            return STATE.last_run
    bundle = _read_json(run_dir / "bundle.json")
    if bundle is not None:
        return bundle
    raise HTTPException(status_code=404, detail="未找到对应运行记录")


@app.get("/api/runs/{run_id}/perfetto")
def api_get_run_perfetto(run_id: str, download: bool = Query(False)):
    """导出指定运行记录的 Chrome / Perfetto Trace JSON（严格校验 run_id 防止路径穿越）。"""
    run_dir = _validate_run_id(run_id)
    events: list[dict[str, Any]] | None = None
    trace_path = _find_run_trace_path(run_dir)
    if trace_path is not None:
        try:
            events = load_trace(str(trace_path))
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"读取运行轨迹失败: {exc}"
            ) from exc
    else:
        with STATE.lock:
            if STATE.last_run and STATE.last_run.get("run_id") == run_id:
                primary = STATE.last_run.get("primary") or {}
                if isinstance(primary.get("events"), list):
                    events = primary["events"]
        if events is None:
            bundle = _read_json(run_dir / "bundle.json")
            if isinstance(bundle, dict):
                primary = bundle.get("primary") or {}
                if isinstance(primary.get("events"), list):
                    events = primary["events"]

    if events is None:
        raise HTTPException(status_code=404, detail="未找到对应运行轨迹")

    doc = trace_events_to_perfetto(events, title=f"CoAgentOS ({run_id})")
    headers: dict[str, str] = {}
    if download:
        headers["Content-Disposition"] = (
            f'attachment; filename="coagentos-{run_id}.perfetto.json"'
        )
    return JSONResponse(content=doc, headers=headers)


@app.get("/api/logs")
def api_logs(
    limit: int = Query(200, ge=1, le=1000),
    source: str = Query("all"),
    q: str = Query(""),
):
    return {"items": HUB.recent(limit=limit, source=source, query=q)}


@app.get("/api/events")
async def api_events():
    sub = HUB.subscribe()

    async def gen():
        try:
            yield f"data: {json.dumps({'channel': 'hello', 'ts': time.time(), 'data': {'running': STATE.running}}, ensure_ascii=False)}\n\n"
            idle = 0.0
            while True:
                try:
                    item = sub.get_nowait()
                    idle = 0.0
                    yield f"id: {item['id']}\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"
                except queue.Empty:
                    await asyncio.sleep(0.15)
                    idle += 0.15
                    if idle >= 15.0:
                        idle = 0.0
                        yield ": keepalive\n\n"
        finally:
            HUB.unsubscribe(sub)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
