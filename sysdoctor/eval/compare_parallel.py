#!/usr/bin/env python3
"""
串行/并行耗时对比器。

用法：
    uv run python sysdoctor/eval/compare_parallel.py serial.trace.jsonl parallel.trace.jsonl
    uv run python sysdoctor/eval/compare_parallel.py serial.trace.jsonl parallel.trace.jsonl --json

比赛原文要求：并发完成总时间相比串行减少不少于 20%。
输出 speedup、时间减少比例与是否达标。
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sysdoctor_core.trace_eval import compare_durations, load_trace


def main() -> int:
    """命令行入口。返回 0/1，1 表示未达到 20% 或输入文件有问题。"""
    parser = argparse.ArgumentParser(
        description="比较 SysDoctor 串行/并行 trace 的总耗时"
    )
    parser.add_argument("serial", help="串行运行 trace（max_parallel=1）")
    parser.add_argument("parallel", help="并行运行 trace（max_parallel>1）")
    parser.add_argument("--json", action="store_true", help="只输出机器可读 JSON")
    args = parser.parse_args()

    result = compare_durations(load_trace(args.serial), load_trace(args.parallel))

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"串行总耗时: {result['serial_ms']:.1f} ms")
        print(f"并行总耗时: {result['parallel_ms']:.1f} ms")
        print(f"加速比: {result['speedup']:.2f}x")
        print(f"时间减少: {result['time_reduction_pct']:.1f}%")
        print(f"是否达到 20%: {'是' if result['meets_20pct'] else '否'}")

    return 0 if result["meets_20pct"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
