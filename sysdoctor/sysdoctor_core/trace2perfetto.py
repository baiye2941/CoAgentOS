"""Pure-stdlib converter from SysDoctor JSONL traces to Chrome / Perfetto Trace Event Format.

Supports direct library calls via ``trace_events_to_perfetto()`` and CLI usage::

    python -m sysdoctor_core.trace2perfetto runs/sysdoctor-live-bench/parallel1.jsonl -o out.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from sysdoctor_core.trace_eval import load_trace, role_of, select_run

_LLM_META_KEYS = (
    "model",
    "schema",
    "prefix_hash",
    "ok",
    "retries_used",
    "latency_ms",
    "prompt_tokens",
    "prompt_tokens_est",
    "completion_tokens",
    "completion_tokens_est",
    "cached_tokens",
    "kv_cache_hit_ratio",
    "tps_est",
    "error",
)


def _to_us(ts_s: float, origin_s: float) -> int:
    """Convert epoch/monotonic seconds relative to ``origin_s`` into integer microseconds."""
    return max(0, int(round((ts_s - origin_s) * 1_000_000.0)))


def _task_owner(task: str, assigned_by_task: dict[str, str]) -> str:
    if task in assigned_by_task:
        return assigned_by_task[task]
    return {
        "t_resource": "resource_analyst",
        "t_disk": "storage_analyst",
        "t_network": "network_analyst",
        "t_log": "log_analyst",
        "t_diag": "diagnoser",
        "t_review": "reviewer",
        "t_report": "reporter",
    }.get(task, "dag")


def trace_events_to_perfetto(
    events: Iterable[dict[str, Any]], *, title: str = "CoAgentOS"
) -> dict[str, Any]:
    """Convert a SysDoctor event sequence into Chrome Trace Event Format (JSON-serializable dict).

    Emits:
    - ``M`` ``thread_name`` metadata events per agent/lane
    - ``X`` complete slices for DAG tasks (``task_start``/``task_end``/``task_skip``)
    - ``X`` complete slices for LLM calls (``llm_call_start``/``llm_call_end``) with KV metadata
    - ``s`` / ``f`` flow events linking ``msg`` requests to their ``reply_to`` responses
    - ``i`` instant events for ``context_packed`` and ``guard_check``
    """
    raw = [ev for ev in events if isinstance(ev, dict)]
    run_events = select_run(raw) if raw else []
    timestamps = [
        float(ev["ts"]) for ev in run_events if isinstance(ev.get("ts"), (int, float))
    ]
    origin_s = min(timestamps) if timestamps else 0.0

    # Assign stable integer thread IDs (tid) per agent lane so Perfetto stacks slices cleanly.
    lane_tids: dict[str, int] = {}

    def tid_for(lane: str) -> int:
        key = role_of(lane) or "system"
        if key not in lane_tids:
            lane_tids[key] = len(lane_tids) + 1
        return lane_tids[key]

    assigned_by_task: dict[str, str] = {}
    for ev in run_events:
        if ev.get("ev") == "assign" and ev.get("task") and ev.get("agent"):
            assigned_by_task[str(ev["task"])] = role_of(ev["agent"])

    trace_events: list[dict[str, Any]] = []
    open_tasks: dict[str, dict[str, Any]] = {}
    open_llm: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    pending_flows: dict[int, tuple[int, int, str, str]] = {}

    for ev in run_events:
        kind = str(ev.get("ev") or "")
        ts_s = float(ev.get("ts", origin_s))
        ts_us = _to_us(ts_s, origin_s)

        if kind == "task_start" and ev.get("task"):
            task_id = str(ev["task"])
            open_tasks[task_id] = ev
            continue

        if kind in ("task_end", "task_skip") and ev.get("task"):
            task_id = str(ev["task"])
            lane = _task_owner(task_id, assigned_by_task)
            tid = tid_for(lane)
            start_ev = open_tasks.pop(task_id, None)
            if start_ev is not None:
                start_us = _to_us(float(start_ev.get("ts", ts_s)), origin_s)
                dur_us = max(1, ts_us - start_us)
                state = (
                    "skipped"
                    if kind == "task_skip"
                    else str(ev.get("state") or "unknown")
                )
                trace_events.append(
                    {
                        "name": task_id,
                        "cat": "dag",
                        "ph": "X",
                        "pid": 1,
                        "tid": tid,
                        "ts": start_us,
                        "dur": dur_us,
                        "args": {
                            "agent": lane,
                            "state": state,
                            "deps": list(start_ev.get("deps") or []),
                        },
                    }
                )
            else:
                trace_events.append(
                    {
                        "name": f"{task_id} ({kind})",
                        "cat": "dag",
                        "ph": "i",
                        "s": "t",
                        "pid": 1,
                        "tid": tid,
                        "ts": ts_us,
                        "args": {"agent": lane, "state": str(ev.get("state") or kind)},
                    }
                )
            continue

        if kind == "llm_call_start":
            agent = role_of(ev.get("agent") or "llm") or "llm"
            schema = str(ev.get("schema") or "")
            p_hash = str(ev.get("prefix_hash") or "")
            open_llm.setdefault((agent, schema, p_hash), []).append(ev)
            continue

        if kind == "llm_call_end":
            agent = role_of(ev.get("agent") or "llm") or "llm"
            schema = str(ev.get("schema") or "")
            p_hash = str(ev.get("prefix_hash") or "")
            tid = tid_for(agent)
            key = (agent, schema, p_hash)
            bucket = open_llm.get(key)
            start_ev = bucket.pop(0) if bucket else None
            if start_ev is not None:
                start_us = _to_us(float(start_ev.get("ts", ts_s)), origin_s)
                dur_us = max(1, ts_us - start_us)
            else:
                latency_ms = float(ev.get("latency_ms") or 0.0)
                dur_us = max(1, int(round(latency_ms * 1000.0)))
                start_us = max(0, ts_us - dur_us)
            args = {k: ev[k] for k in _LLM_META_KEYS if k in ev and ev[k] is not None}
            args.setdefault("agent", agent)
            trace_events.append(
                {
                    "name": f"llm:{schema or 'call'}",
                    "cat": "llm",
                    "ph": "X",
                    "pid": 1,
                    "tid": tid,
                    "ts": start_us,
                    "dur": dur_us,
                    "args": args,
                }
            )
            continue

        if kind == "msg":
            frm = role_of(ev.get("frm") or "system") or "system"
            to = role_of(ev.get("to") or "system") or "system"
            msg_id = ev.get("id")
            reply_to = ev.get("reply_to")
            msg_kind = str(ev.get("kind") or "msg")
            if reply_to is None and isinstance(msg_id, int):
                src_tid = tid_for(frm)
                pending_flows[msg_id] = (src_tid, ts_us, frm, msg_kind)
                trace_events.append(
                    {
                        "name": f"msg:{msg_kind}",
                        "cat": "ipc",
                        "ph": "s",
                        "id": msg_id,
                        "pid": 1,
                        "tid": src_tid,
                        "ts": ts_us,
                        "args": {"frm": frm, "to": to, "kind": msg_kind},
                    }
                )
            elif isinstance(reply_to, int) and reply_to in pending_flows:
                pending_flows.pop(reply_to)
                dst_tid = tid_for(frm)
                trace_events.append(
                    {
                        "name": f"msg:{msg_kind}",
                        "cat": "ipc",
                        "ph": "f",
                        "bp": "e",
                        "id": reply_to,
                        "pid": 1,
                        "tid": dst_tid,
                        "ts": ts_us,
                        "args": {
                            "frm": frm,
                            "to": to,
                            "kind": msg_kind,
                            "reply_to": reply_to,
                        },
                    }
                )
            continue

        if kind in ("context_packed", "guard_check"):
            lane = role_of(
                ev.get("name")
                or ev.get("agent")
                or ("reviewer" if kind == "guard_check" else "analyst")
            )
            tid = tid_for(lane)
            args = {k: v for k, v in ev.items() if k not in ("ts", "ev")}
            trace_events.append(
                {
                    "name": kind,
                    "cat": "context" if kind == "context_packed" else "guard",
                    "ph": "i",
                    "s": "t",
                    "pid": 1,
                    "tid": tid,
                    "ts": ts_us,
                    "args": args,
                }
            )

    # Prepend process/thread metadata so Perfetto & chrome://tracing render readable swimlanes.
    metadata_events: list[dict[str, Any]] = [
        {
            "name": "process_name",
            "ph": "M",
            "pid": 1,
            "tid": 0,
            "args": {"name": title},
        }
    ]
    for lane, tid in sorted(lane_tids.items(), key=lambda pair: pair[1]):
        metadata_events.append(
            {
                "name": "thread_name",
                "ph": "M",
                "pid": 1,
                "tid": tid,
                "args": {"name": lane},
            }
        )

    return {
        "traceEvents": metadata_events + trace_events,
        "displayTimeUnit": "ms",
        "metadata": {
            "title": title,
            "source": "sysdoctor_core.trace2perfetto",
            "event_count": len(trace_events),
            "origin_ts_s": origin_s,
            "lanes": sorted(lane_tids, key=lambda name: lane_tids[name]),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert SysDoctor JSONL trace to Perfetto/Chrome Trace JSON"
    )
    parser.add_argument("trace", help="Input JSONL trace path")
    parser.add_argument(
        "-o", "--output", required=True, help="Output Perfetto JSON path"
    )
    parser.add_argument(
        "--title", default="CoAgentOS", help="Process lane title shown in Perfetto"
    )
    args = parser.parse_args(argv)

    events = load_trace(args.trace)
    doc = trace_events_to_perfetto(events, title=args.title)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {doc['metadata']['event_count']} trace events to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
