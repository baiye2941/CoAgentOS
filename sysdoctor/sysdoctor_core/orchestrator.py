"""SysDoctor 总控编排器：装配 8 类智能体并执行一次完整诊断。

仅支持 AIOS `--mode local`（远程打包不会携带兄弟 agent 目录）。
"""

import contextlib
import importlib
import json
import os
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from tools.sysprobe import client as probe_client

from sysdoctor_core import llm
from sysdoctor_core.bus import Bus
from sysdoctor_core.llm import reset_telemetry_hook, set_telemetry_hook
from sysdoctor_core.trace_eval import analyze_trace, load_trace

# 兼容 AIOS run-agent 直接按文件路径加载本模块时的 sys.path 缺失
_SYSDOCTOR_ROOT = Path(__file__).resolve().parents[1]
if str(_SYSDOCTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(_SYSDOCTOR_ROOT))

ROLES = {
    "planner": ("agents.planner.entry", "PlannerAgent"),
    "resource_analyst": ("agents.resource_analyst.entry", "ResourceAnalyst"),
    "storage_analyst": ("agents.storage_analyst.entry", "StorageAnalyst"),
    "network_analyst": ("agents.network_analyst.entry", "NetworkAnalyst"),
    "log_analyst": ("agents.log_analyst.entry", "LogAnalyst"),
    "diagnoser": ("agents.diagnoser.entry", "DiagnoserAgent"),
    "reviewer": ("agents.reviewer.entry", "ReviewerAgent"),
    "reporter": ("agents.reporter.entry", "ReporterAgent"),
}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def run_sysdoctor(
    question: str,
    *,
    trace_path: str,
    max_parallel: int = 4,
    timeout: float = 600.0,
    log_since: str = "",
    on_event: Callable[[dict], None] | None = None,
    use_llm_plan: bool | None = None,
    replay_dir: str | None = None,
    llm_fn: Callable | None = None,
    llm_config: dict | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """运行一次完整诊断，落盘 trace/board/report 并返回摘要。

    ``llm_fn`` 与 ``llm_config`` 通过 ContextVar 注入本次诊断线程树，
    不在全局 monkeypatch ``chat_json`` 或改写模块级 LLM 配置，支持并发会话隔离。
    """
    trace = Path(trace_path)
    trace.parent.mkdir(parents=True, exist_ok=True)
    bus = Bus(str(trace))
    if on_event is not None:
        bus.subscribe(on_event)
    bus.register("user")

    def _on_llm(ev: dict) -> None:
        kind = ev.pop("ev", "llm_event")
        ev.pop("ts", None)
        bus.log(kind, **ev)

    agents = {}
    registry = {}
    error = ""
    token = set_telemetry_hook(_on_llm)
    with contextlib.ExitStack() as stack:
        if replay_dir is not None:
            stack.enter_context(probe_client.replay_context(replay_dir))
        if llm_config:
            stack.enter_context(llm.runtime_config(**llm_config))
        if llm_fn is not None:
            stack.enter_context(llm.chat_json_context(llm_fn))
        try:
            if cancel_event is not None and cancel_event.is_set():
                result = {"status": "cancelled", "need": "诊断已在启动前取消"}
            else:
                agents_dir = _SYSDOCTOR_ROOT / "agents"
                for role, (module_name, class_name) in ROLES.items():
                    cfg = json.loads(
                        (agents_dir / role / "config.json").read_text(encoding="utf-8")
                    )
                    cls = getattr(importlib.import_module(module_name), class_name)
                    agents[role] = cls(role, bus, timeout=timeout)
                    registry[role] = cfg.get("capabilities", [])

                for agent in agents.values():
                    agent.registry = registry
                    agent.start()

                bus.log(
                    "run_start",
                    mode="sysdoctor",
                    max_parallel=max_parallel,
                    question=question,
                )
                job_body = {
                    "task_id": "job",
                    "question": question,
                    "max_parallel": max_parallel,
                    "log_since": log_since,
                }
                if use_llm_plan is not None:
                    job_body["use_llm_plan"] = bool(use_llm_plan)

                bus.ask("user", "planner", "job", job_body, timeout=timeout)
                result = bus.get_result("job") or {
                    "status": "failed",
                    "need": "planner 没有写入 job 结果",
                }
        except Exception as exc:
            error = str(exc)[:500]
            result = {"status": "failed", "need": error}
        finally:
            bus.log("run_end", error=error)
            for agent in agents.values():
                agent.stop(wait=0.5)
            reset_telemetry_hook(token)
            bus.close()

    report_markdown = (result.get("report") or {}).get("markdown", "")
    report_path = trace.parent / "report.md"
    if report_markdown:
        _atomic_write_text(report_path, report_markdown)

    # 黑板正文独立落盘，保持 trace.jsonl 仅含轻量时序事件
    board_path = trace.with_suffix(".board.json")
    _atomic_write_text(board_path, json.dumps(bus.board, ensure_ascii=False, indent=2))

    metrics = {}
    try:
        metrics = analyze_trace(load_trace(str(trace)))
    except Exception:
        pass

    return {
        "status": result.get("status", "failed"),
        "states": result.get("states", {}),
        "partial": bool(result.get("partial", False)),
        "report": result.get("report", {}),
        "report_path": str(report_path) if report_markdown else "",
        "trace": str(trace),
        "board_path": str(board_path),
        "metrics": metrics,
        "error": error,
    }
