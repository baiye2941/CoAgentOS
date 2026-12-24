#!/usr/bin/env python3
"""四 Analyst 并行波次测量入口（支持 --mock-llm-ms 离线冒烟）。"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.log_analyst.entry import LogAnalyst
from agents.network_analyst.entry import NetworkAnalyst
from agents.resource_analyst.entry import ResourceAnalyst
from agents.storage_analyst.entry import StorageAnalyst
from sysdoctor_core import base
from sysdoctor_core.bus import Bus
from sysdoctor_core.dag import run_dag
from sysdoctor_core.schemas import CAPS, Findings
from sysdoctor_core.trace_eval import (
    analyze_trace,
    check_requirements,
    load_trace,
)

WAVE = {
    "cpu_mem": ("t_resource", ResourceAnalyst, "检查 CPU、内存和异常进程", {}),
    "disk": ("t_disk", StorageAnalyst, "检查磁盘空间和 inode 使用率", {}),
    "network": ("t_network", NetworkAnalyst, "检查端口监听和 TCP 连接状态", {}),
    "log": ("t_log", LogAnalyst, "检查近期高频错误日志", {"since": "2h"}),
}


def install_mock_llm(delay_ms: float) -> None:
    def fake_chat_json(agent_name, system, user, schema, **kwargs):
        _ = agent_name, system, user, kwargs
        time.sleep(delay_ms / 1000.0)
        if schema is not Findings:
            raise TypeError(f"mock 只支持 Findings，收到 {schema}")
        return Findings(status="ok", findings=[])

    base.chat_json = fake_chat_json


def run_wave(args) -> dict:
    if args.mock_llm_ms is not None:
        install_mock_llm(args.mock_llm_ms)

    trace_path = Path(args.trace)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    bus = Bus(str(trace_path))

    agents = {
        cap: cls(f"{cls.__name__.removesuffix('Analyst').lower()}_analyst", bus)
        for cap, (_, cls, _, _) in WAVE.items()
    }
    tasks = {
        task_id: {"capability": cap, "depends_on": [], "focus": focus, **extra}
        for cap, (task_id, _, focus, extra) in WAVE.items()
    }

    def execute(task: dict) -> dict:
        cap = task["capability"]
        agent = agents[cap]
        bus.log(
            "assign",
            task=task["id"],
            capability=cap,
            agent=agent.name,
            mode="capability_static",
        )
        reply = bus.ask(
            "planner",
            agent.name,
            "task",
            {
                "task_id": task["id"],
                "focus": task.get("focus", ""),
                **{key: task[key] for key in ("target", "since") if key in task},
            },
            timeout=args.timeout,
        )
        stored = bus.get_result(task["id"]) or {}
        status = stored.get("status", reply.body.get("status", "failed"))
        return {"status": "ok" if status == "ok" else "failed"}

    states: dict = {}
    try:
        for agent in agents.values():
            agent.start()
        bus.log(
            "run_start",
            mode="analyst_wave",
            max_parallel=args.max_parallel,
            simulated=args.mock_llm_ms is not None,
        )
        states = run_dag(
            tasks, execute, bus=bus, max_parallel=args.max_parallel, known_caps=CAPS
        )
        bus.log("run_end", states=states)
    finally:
        # 先停线程再关 trace，避免退出时写已关闭文件
        for agent in agents.values():
            agent.stop(wait=0.5)
        bus.close()

    events = load_trace(str(trace_path))
    checks = check_requirements(events)
    summary = analyze_trace(events)
    summary.update(
        {
            "trace": str(trace_path),
            "max_parallel": args.max_parallel,
            "simulated": args.mock_llm_ms is not None,
            "mock_llm_ms": args.mock_llm_ms,
            "states": states,
            "requirements_passed": all(item.passed for item in checks),
            "checks": [item.__dict__ for item in checks],
        }
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="测量 SysDoctor 四 Analyst 波次的串/并行耗时"
    )
    parser.add_argument(
        "--trace", default="runs/sysdoctor/wave.trace.jsonl", help="trace 输出路径"
    )
    parser.add_argument("--max-parallel", type=int, default=4, help="DAG 最大并发数")
    parser.add_argument("--timeout", type=float, default=120.0, help="单次请求超时秒数")
    parser.add_argument(
        "--mock-llm-ms", type=float, default=None, help="固定延迟假模型（离线冒烟）"
    )
    parser.add_argument("--out", default=None, help="可选 summary JSON 输出路径")
    parser.add_argument("--json", action="store_true", help="仅输出 JSON")
    args = parser.parse_args()

    summary = run_wave(args)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"trace: {summary['trace']}")
        print(f"任务状态: {summary['states']}")
        print(f"总耗时: {summary['duration_ms']:.1f} ms")
        print(f"最大并发: {summary['peak_parallel']}")
        print(f"双向交互类型对: {summary['interaction_pair_count']}")
        print(f"赛题硬指标: {'PASS' if summary['requirements_passed'] else 'FAIL'}")
        if summary["simulated"]:
            print("注意: 本次使用 mock LLM，只能证明调度并发，不能作为真实性能数据")
    return 0 if all(state == "done" for state in summary["states"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
