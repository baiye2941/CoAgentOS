#!/usr/bin/env python3
"""运行一次完整 SysDoctor 端到端诊断，并输出 trace/summary。"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sysdoctor_core.orchestrator import run_sysdoctor
from sysdoctor_core.trace_eval import analyze_trace, load_trace


def main() -> int:
    parser = argparse.ArgumentParser(description="SysDoctor 端到端串/并行测量入口")
    parser.add_argument("question", help="用户故障描述")
    parser.add_argument("--trace", required=True, help="trace JSONL 输出路径")
    parser.add_argument(
        "--max-parallel", type=int, default=4, help="DAG 最大并发；串行基线用 1"
    )
    parser.add_argument("--timeout", type=float, default=600.0, help="单步消息超时秒数")
    parser.add_argument(
        "--log-since", default="", help="日志采集窗口，如 10m/2h；默认沿用 sysprobe"
    )
    parser.add_argument("--json", action="store_true", help="输出完整 JSON")
    args = parser.parse_args()

    result = run_sysdoctor(
        args.question,
        trace_path=args.trace,
        max_parallel=args.max_parallel,
        timeout=args.timeout,
        log_since=args.log_since,
    )
    result["metrics"] = analyze_trace(load_trace(args.trace))

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"status: {result['status']}")
        print(f"states: {result['states']}")
        print(f"trace: {result['trace']}")
        print(f"report: {result['report_path']}")
        print(f"duration_ms: {result['metrics']['duration_ms']:.1f}")
        print(f"peak_parallel: {result['metrics']['peak_parallel']}")

    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
