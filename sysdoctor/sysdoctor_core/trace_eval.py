"""trace 评测器：提取并发、交互、依赖违例、关键路径与串/并行效率指标。"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class TaskInterval:
    task: str
    start: float
    end: float | None
    state: str
    deps: tuple[str, ...]


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def load_trace(path: str) -> list[dict]:
    """读取 JSONL trace；损坏行直接抛 ValueError 避免污染评测数据。"""
    events: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} 不是合法 JSONL：{exc}") from exc
    return events


def select_run(events: list[dict]) -> list[dict]:
    """追加写入的 trace 含多轮记录时，仅切出最后一对 run_start/run_end。"""
    starts = [i for i, ev in enumerate(events) if ev.get("ev") == "run_start"]
    if not starts:
        return events
    start = starts[-1]
    end = next(
        (i for i in range(start + 1, len(events)) if events[i].get("ev") == "run_end"),
        len(events) - 1,
    )
    return events[start : end + 1]


def role_of(name: object) -> str:
    text = str(name or "")
    return text.split("@", 1)[0].split("#", 1)[0]


def agent_types(events: Iterable[dict], *, include_user: bool = False) -> list[str]:
    ignored = {"user"} if not include_user else set()
    found = {
        role_of(ev.get(key))
        for ev in events
        if ev.get("ev") == "msg"
        for key in ("frm", "to")
        if role_of(ev.get(key)) and role_of(ev.get(key)) not in ignored
    }
    return sorted(found)


def task_intervals(events: Iterable[dict]) -> list[TaskInterval]:
    """仅配对带 task 字段的 DAG 子任务事件（排除消息级 task_start）。"""
    starts: dict[str, float] = {}
    ends: dict[str, tuple[float, str]] = {}
    deps: dict[str, tuple[str, ...]] = {}

    for ev in events:
        task = ev.get("task")
        if not task:
            continue
        if ev.get("ev") == "task_start":
            starts[task] = float(ev.get("ts", 0.0))
            deps[task] = tuple(ev.get("deps") or ())
        elif ev.get("ev") == "task_end":
            ends[task] = (float(ev.get("ts", 0.0)), str(ev.get("state", "unknown")))
        elif ev.get("ev") == "task_skip":
            ends[task] = (float(ev.get("ts", 0.0)), "skipped")

    return sorted(
        (
            TaskInterval(
                task=task,
                start=start,
                end=ends.get(task, (None, "unfinished"))[0],
                state=ends.get(task, (None, "unfinished"))[1],
                deps=deps.get(task, ()),
            )
            for task, start in starts.items()
        ),
        key=lambda item: item.start,
    )


def peak_parallel(intervals: Iterable[TaskInterval]) -> int:
    # 同一时刻 end(-1) 先于 start(+1)，防止首尾相接任务误报为并发
    points = [
        point
        for item in intervals
        for point in (
            (item.start, 1),
            *([(item.end, -1)] if item.end is not None else []),
        )
    ]
    current = peak = 0
    for _, delta in sorted(points, key=lambda point: (point[0], point[1])):
        current += delta
        peak = max(peak, current)
    return peak


def critical_path_ms(intervals: Iterable[TaskInterval]) -> float:
    """按依赖 DAG 计算理论关键路径耗时（毫秒）。"""
    items = [item for item in intervals if item.end is not None]
    if not items:
        return 0.0
    durations = {
        item.task: max(0.0, (item.end - item.start) * 1000.0) for item in items
    }
    deps_map = {item.task: item.deps for item in items}
    memo: dict[str, float] = {}

    def longest(tid: str) -> float:
        if tid in memo:
            return memo[tid]
        prev = max(
            (longest(d) for d in deps_map.get(tid, ()) if d in durations), default=0.0
        )
        memo[tid] = prev + durations[tid]
        return memo[tid]

    return max((longest(tid) for tid in durations), default=0.0)


def interaction_pairs(
    events: Iterable[dict], *, include_user: bool = False
) -> list[tuple[str, str]]:
    """按 reply_to 对账，返回去重后的双向交互智能体类型对（默认排除 user）。"""
    pending: dict[int, tuple[str, str]] = {}
    pairs: set[tuple[str, str]] = set()

    for ev in events:
        if ev.get("ev") != "msg":
            continue
        frm = role_of(ev.get("frm"))
        to = role_of(ev.get("to"))
        if not include_user and "user" in (frm, to):
            continue
        reply_to = ev.get("reply_to")
        if reply_to in pending:
            pending.pop(reply_to)
            if frm and to and frm != to:
                pairs.add(tuple(sorted((frm, to))))
        elif reply_to is None and ev.get("id") is not None:
            pending[int(ev["id"])] = (frm, to)

    return sorted(pairs)


def dependency_violations(events: Iterable[dict]) -> list[str]:
    """检查每个任务启动时，其全部依赖是否均已进入终态（task_end 或 task_skip）。"""
    ended: dict[str, float] = {}
    violations: list[str] = []

    for ev in events:
        if ev.get("ev") in {"task_end", "task_skip"} and ev.get("task"):
            ended[str(ev["task"])] = float(ev.get("ts", 0.0))
        elif ev.get("ev") == "task_start" and ev.get("task"):
            task = str(ev["task"])
            start = float(ev.get("ts", 0.0))
            for dep in ev.get("deps") or ():
                if dep not in ended:
                    violations.append(f"{task} 启动时依赖 {dep} 尚未结束")
                elif ended[dep] > start:
                    violations.append(f"{task} 启动早于依赖 {dep} 结束")

    return violations


def duration_ms(events: list[dict]) -> float:
    if not events:
        return 0.0
    start = next(
        (ev["ts"] for ev in events if ev.get("ev") == "run_start"), events[0]["ts"]
    )
    end = next(
        (ev["ts"] for ev in reversed(events) if ev.get("ev") == "run_end"),
        events[-1]["ts"],
    )
    return max(0.0, (float(end) - float(start)) * 1000.0)


def message_breakdown(events: Iterable[dict]) -> dict:
    """区分确定性控制消息（如确定性审查后的 approve/approve_reply）与业务语义消息。"""
    ev_list = list(events)
    review_mode = next(
        (str(ev.get("mode") or "") for ev in ev_list if ev.get("ev") == "review_mode"),
        "",
    )
    deterministic_stages = sorted(
        f"{ev.get('ev')}={ev.get('mode')}"
        for ev in ev_list
        if ev.get("ev") in {"plan_mode", "diag_mode", "review_mode"}
        and str(ev.get("mode") or "").startswith(("deterministic", "no_anomaly"))
    )
    control_msgs = 0
    semantic_msgs = 0
    user_msgs = 0
    stop_msgs = 0
    for ev in ev_list:
        if ev.get("ev") != "msg":
            continue
        kind = str(ev.get("kind") or "")
        frm = role_of(ev.get("frm"))
        to = role_of(ev.get("to"))
        if kind == "__stop__":
            stop_msgs += 1
        elif "user" in (frm, to):
            user_msgs += 1
        elif (
            kind in {"approve", "approve_reply"}
            and review_mode == "deterministic_guard"
        ):
            control_msgs += 1
        else:
            semantic_msgs += 1
    return {
        "control_msgs": control_msgs,
        "semantic_msgs": semantic_msgs,
        "user_msgs": user_msgs,
        "stop_msgs": stop_msgs,
        "deterministic_stages": deterministic_stages,
    }


def context_stats(events: Iterable[dict]) -> dict:
    """聚合 trace 中的上下文打包、真实/估算 token 用量与前缀 KV 缓存命中统计。

    真实 usage 字段仅在后端确实返回时计入；无真实 cached_tokens 时
    ``kv_cache_hit_ratio`` 保持 ``None``，绝不伪造 0%。
    """
    llm_calls = 0
    prompt_est_total = 0
    prompt_real_total = 0
    completion_real_total = 0
    cached_total = 0
    has_real_prompt = False
    has_real_cached = False
    has_real_completion = False
    real_hit_denom = 0
    real_hit_numer = 0
    prefix_hashes: set[str] = set()

    packed_count = 0
    raw_chars_total = 0
    packed_chars_total = 0
    anomalies_total_sum = 0
    anomalies_kept_sum = 0

    for ev in events:
        kind = ev.get("ev")
        if kind == "llm_call_end":
            llm_calls += 1
            if ev.get("prefix_hash"):
                prefix_hashes.add(str(ev["prefix_hash"]))
            prompt_est_total += int(ev.get("prompt_tokens_est") or 0)
            pt = ev.get("prompt_tokens")
            ct = ev.get("completion_tokens")
            cached = ev.get("cached_tokens")
            if isinstance(pt, (int, float)) and not isinstance(pt, bool):
                has_real_prompt = True
                prompt_real_total += int(pt)
            if isinstance(ct, (int, float)) and not isinstance(ct, bool):
                has_real_completion = True
                completion_real_total += int(ct)
            if isinstance(cached, (int, float)) and not isinstance(cached, bool):
                has_real_cached = True
                cached_total += int(cached)
            if (
                isinstance(pt, (int, float))
                and not isinstance(pt, bool)
                and pt > 0
                and isinstance(cached, (int, float))
                and not isinstance(cached, bool)
            ):
                real_hit_denom += int(pt)
                real_hit_numer += int(cached)
        elif kind == "context_packed":
            packed_count += 1
            raw_chars_total += int(ev.get("raw_chars") or 0)
            packed_chars_total += int(ev.get("packed_chars") or 0)
            anomalies_total_sum += int(ev.get("anomalies_total") or 0)
            anomalies_kept_sum += int(ev.get("anomalies_kept") or 0)

    context_saved_pct = (
        round((raw_chars_total - packed_chars_total) / raw_chars_total * 100.0, 2)
        if raw_chars_total > 0
        else None
    )
    anomalies_kept_ratio = (
        round(anomalies_kept_sum / anomalies_total_sum, 4)
        if anomalies_total_sum > 0
        else None
    )
    kv_cache_hit_ratio = (
        round(min(1.0, max(0.0, real_hit_numer / real_hit_denom)), 4)
        if real_hit_denom > 0
        else None
    )
    return {
        "llm_calls": llm_calls,
        "prompt_tokens_est_total": prompt_est_total,
        "prompt_tokens_real_total": prompt_real_total if has_real_prompt else None,
        "completion_tokens_real_total": completion_real_total
        if has_real_completion
        else None,
        "cached_tokens_total": cached_total if has_real_cached else None,
        "kv_cache_hit_ratio": kv_cache_hit_ratio,
        "unique_prefix_hashes": len(prefix_hashes),
        "context_packed_count": packed_count,
        "raw_chars_total": raw_chars_total,
        "packed_chars_total": packed_chars_total,
        "context_saved_pct": context_saved_pct,
        "anomalies_kept_ratio": anomalies_kept_ratio,
    }


def analyze_trace(events: list[dict], *, slice_run: bool = True) -> dict:
    run_events = select_run(events) if slice_run else events
    intervals = task_intervals(run_events)
    types = agent_types(run_events)
    pairs = interaction_pairs(run_events)
    violations = dependency_violations(run_events)
    msg_stats = message_breakdown(run_events)
    ctx_stats = context_stats(run_events)

    total_work_ms = sum(
        max(0.0, (item.end - item.start) * 1000.0)
        for item in intervals
        if item.end is not None
    )
    cp_ms = critical_path_ms(intervals)

    return {
        "event_count": len(run_events),
        "agent_types": types,
        "agent_type_count": len(types),
        "task_count": len(intervals),
        "peak_parallel": peak_parallel(intervals),
        "interaction_pairs": pairs,
        "interaction_pair_count": len(pairs),
        "dependency_violations": violations,
        "dependency_violation_count": len(violations),
        "assignment_count": sum(1 for ev in run_events if ev.get("ev") == "assign"),
        **msg_stats,
        "context_metrics": ctx_stats,
        "duration_ms": duration_ms(run_events),
        "total_work_ms": round(total_work_ms, 2),
        "critical_path_ms": round(cp_ms, 2),
        "tasks": [item.__dict__ for item in intervals],
    }


def check_requirements(
    events: list[dict],
    *,
    min_agent_types: int = 4,
    min_parallel: int = 4,
    min_pairs: int = 3,
    min_assignments: int = 4,
    expected_tasks: Iterable[str] | None = None,
    require_all_done: bool = True,
) -> list[CheckResult]:
    """校验赛题硬性指标，并可选校验所有预期子任务均进入终态 `done`。"""
    summary = analyze_trace(events)
    types = summary["agent_types"]
    pairs = [f"{a}↔{b}" for a, b in summary["interaction_pairs"]]
    violations = summary["dependency_violations"]
    state_by_task = {item["task"]: item["state"] for item in summary["tasks"]}

    results = [
        CheckResult(
            "智能体类型数量",
            summary["agent_type_count"] >= min_agent_types,
            f"{summary['agent_type_count']} 种：{', '.join(types) or '无'}",
        ),
        CheckResult(
            "最大并发子任务数",
            summary["peak_parallel"] >= min_parallel,
            f"峰值 {summary['peak_parallel']} / 要求 {min_parallel}",
        ),
        CheckResult(
            "双向交互类型对",
            summary["interaction_pair_count"] >= min_pairs,
            f"{summary['interaction_pair_count']} 对：{', '.join(pairs) or '无'}",
        ),
        CheckResult(
            "依赖顺序",
            summary["dependency_violation_count"] == 0,
            "无违例" if not violations else "；".join(violations[:5]),
        ),
        CheckResult(
            "自动分配记录",
            summary["assignment_count"] >= min_assignments,
            f"{summary['assignment_count']} 条 / 要求 {min_assignments}",
        ),
    ]
    if expected_tasks is not None:
        exp = list(expected_tasks)
        not_done = [
            f"{tid}={state_by_task.get(tid, 'missing')}"
            for tid in exp
            if state_by_task.get(tid) != "done"
        ]
        results.append(
            CheckResult(
                "预期任务终态",
                not not_done,
                "全部 done" if not not_done else f"未完成：{', '.join(not_done)}",
            )
        )
    elif require_all_done:
        not_done = [f"{tid}={st}" for tid, st in state_by_task.items() if st != "done"]
        results.append(
            CheckResult(
                "子任务完成状态",
                bool(state_by_task) and not not_done,
                f"{len(state_by_task)}/{len(state_by_task)} done"
                if (state_by_task and not not_done)
                else (f"未完成：{', '.join(not_done)}" if not_done else "无任务记录"),
            )
        )
    return results


def compare_durations(serial_events: list[dict], parallel_events: list[dict]) -> dict:
    serial_ms = duration_ms(select_run(serial_events))
    parallel_ms = duration_ms(select_run(parallel_events))
    reduction = (serial_ms - parallel_ms) / serial_ms if serial_ms > 0 else 0.0
    return {
        "serial_ms": serial_ms,
        "parallel_ms": parallel_ms,
        "speedup": serial_ms / parallel_ms if parallel_ms > 0 else 0.0,
        "time_reduction": reduction,
        "time_reduction_pct": reduction * 100.0,
        "meets_20pct": reduction >= 0.20,
    }


def analyze_efficiency(serial_events: list[dict], parallel_events: list[dict]) -> dict:
    """结合 Amdahl 定律拆解串行/并行效率、波次耗时与理论上限。"""
    s_run = select_run(serial_events)
    p_run = select_run(parallel_events)
    cmp = compare_durations(s_run, p_run)
    s_ints = task_intervals(s_run)
    p_ints = task_intervals(p_run)

    wave_tasks = {"t_resource", "t_disk", "t_network", "t_log"}
    serial_wave_ms = sum(
        (i.end - i.start) * 1000.0
        for i in s_ints
        if i.end is not None and i.task in wave_tasks
    )
    serial_tail_ms = sum(
        (i.end - i.start) * 1000.0
        for i in s_ints
        if i.end is not None and i.task not in wave_tasks
    )
    denom = serial_wave_ms + serial_tail_ms
    serial_fraction = (serial_tail_ms / denom) if denom > 0 else 1.0
    # 理想 4 路并发理论最大加速比: 1 / (s + (1-s)/4)
    amdahl_max_4x = (
        1.0 / (serial_fraction + (1.0 - serial_fraction) / 4.0) if denom > 0 else 1.0
    )

    p_wave_items = [i for i in p_ints if i.end is not None and i.task in wave_tasks]
    parallel_wave_ms = (
        (max(i.end for i in p_wave_items) - min(i.start for i in p_wave_items)) * 1000.0
        if p_wave_items
        else 0.0
    )

    return {
        **cmp,
        "serial_wave_ms": round(serial_wave_ms, 2),
        "serial_tail_ms": round(serial_tail_ms, 2),
        "parallel_wave_ms": round(parallel_wave_ms, 2),
        "serial_fraction": round(serial_fraction, 4),
        "amdahl_max_4x": round(amdahl_max_4x, 2),
        "parallel_critical_path_ms": round(critical_path_ms(p_ints), 2),
        "serial_peak_parallel": peak_parallel(s_ints),
        "parallel_peak_parallel": peak_parallel(p_ints),
    }
