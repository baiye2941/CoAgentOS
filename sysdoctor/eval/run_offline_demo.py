#!/usr/bin/env python3
"""离线全链路演示入口：回放探针 + 假模型（仅验证流程正确性，非真实 GPU 性能数据）。"""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

SYSDOCTOR_ROOT = Path(__file__).resolve().parents[1]
if str(SYSDOCTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(SYSDOCTOR_ROOT))

import agents.diagnoser.entry as diagnoser_entry
import agents.planner.entry as planner_entry
from eval.verify_correctness import audit
from sysdoctor_core import base
from sysdoctor_core.orchestrator import run_sysdoctor
from sysdoctor_core.schemas import (
    CompactDiagnosis,
    CompactRootCause,
    Plan,
    Review,
    SeverityReport,
    Subtask,
)
from sysdoctor_core.trace2mermaid import render_file
from sysdoctor_core.trace_eval import (
    analyze_trace,
    check_requirements,
    load_trace,
)
from tools.sysprobe import client

FIXTURES = SYSDOCTOR_ROOT / "tests" / "fixtures" / "sysprobe"
SEVERITY_COUNTS = {
    "resource_analyst": 2,
    "storage_analyst": 2,
    "network_analyst": 1,
    "log_analyst": 1,
}


def fake_chat_json(agent, system, user, model_cls, **kwargs):
    _ = system, user, kwargs
    if model_cls is Plan:
        return Plan(
            subtasks=[
                Subtask(id=f"t_{cap}", capability=cap, focus="离线演示", depends_on=[])
                for cap in ("cpu_mem", "disk", "network", "log")
            ]
        )
    if model_cls is SeverityReport:
        # 短暂模拟推理耗时，避免并发子任务在亚毫秒级首尾相接（默认入口仍可独立调用）。
        time.sleep(0.02)
        return SeverityReport(severities=["high"] * SEVERITY_COUNTS[agent])
    if model_cls is CompactDiagnosis:
        return CompactDiagnosis(
            rc=[
                CompactRootCause(
                    s="demo-svc 写日志失败并伴随磁盘与连接压力",
                    f=["t_resource#1", "t_disk#0", "t_network#0", "t_log#0"],
                    c=0.8,
                )
            ]
        )
    if model_cls is Review:
        return Review(verdict="approve", issues=[])
    raise TypeError(f"离线假模型没有准备 {model_cls!r}")


def run(out_dir: Path, question: str, max_parallel: int, timeout: float) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "trace.jsonl"
    if trace_path.exists():
        trace_path.unlink()

    # 当允许 4 路并发时用 Barrier 对齐四个 Analyst，保证演示 trace 稳定呈现峰值并发 4，
    # 不因 Windows 线程调度在亚毫秒内错开而偶发退化为峰值 3。
    wave_barrier = (
        threading.Barrier(4, timeout=min(1.0, max(0.1, timeout * 0.5)))
        if max_parallel >= 4
        else None
    )

    def run_fake_chat_json(agent, system, user, model_cls, **kwargs):
        if model_cls is SeverityReport:
            if wave_barrier is not None:
                try:
                    wave_barrier.wait()
                except threading.BrokenBarrierError:
                    pass
            time.sleep(0.02)
            return SeverityReport(severities=["high"] * SEVERITY_COUNTS[agent])
        return fake_chat_json(agent, system, user, model_cls, **kwargs)

    originals = {
        base: base.chat_json,
        planner_entry: planner_entry.chat_json,
        diagnoser_entry: diagnoser_entry.chat_json,
    }
    old_replay = client.REPLAY
    try:
        for module in originals:
            module.chat_json = run_fake_chat_json
        client.REPLAY = str(FIXTURES)
        result = run_sysdoctor(
            question,
            trace_path=str(trace_path),
            max_parallel=max_parallel,
            timeout=timeout,
        )
    finally:
        for module, original in originals.items():
            module.chat_json = original
        client.REPLAY = old_replay

    events = load_trace(str(trace_path))
    metrics = analyze_trace(events)
    requirements = check_requirements(events)
    board = json.loads(Path(result["board_path"]).read_text(encoding="utf-8"))
    correctness = audit(board, {"disk:/var", "log:t1"})
    render_file(str(trace_path), str(out_dir / "trace.md"), title="SysDoctor 离线演示")

    print(f"status: {result['status']}（partial={result['partial']}）")
    print(f"report: {result['report_path']}")
    print(f"trace:  {result['trace']}")
    print(f"board:  {result['board_path']}")
    print(f"duration_ms: {metrics['duration_ms']:.1f}")
    print(f"peak_parallel: {metrics['peak_parallel']}")
    print(f"interaction_pairs: {metrics['interaction_pairs']}")

    print("\n== 赛题要求检查 ==")
    for item in requirements:
        print(f"[{'PASS' if item.passed else 'FAIL'}] {item.name}: {item.detail}")
    print("\n== 正确性审计 ==")
    for ok, text in correctness:
        print(f"[{'PASS' if ok else 'FAIL'}] {text}")

    passed = (
        result["status"] == "ok"
        and all(item.passed for item in requirements)
        and all(ok for ok, _ in correctness)
    )
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SysDoctor 离线全链路演示（回放探针 + 假模型）"
    )
    parser.add_argument("--out", default="runs/offline-demo", help="输出目录")
    parser.add_argument(
        "--question",
        default="服务从昨晚开始很慢，偶尔 502，帮我查一下",
        help="用户故障描述",
    )
    parser.add_argument("--max-parallel", type=int, default=4, help="DAG 最大并发")
    parser.add_argument("--timeout", type=float, default=10.0, help="单步消息超时秒数")
    args = parser.parse_args(argv)
    return run(Path(args.out), args.question, args.max_parallel, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
