#!/usr/bin/env python3
"""
赛题硬性要求检查器。

用法：
    uv run python sysdoctor/eval/check_requirements.py runs/s8/parallel.trace.jsonl

输出：
    每一项一行 [PASS]/[FAIL]；有任何 FAIL 时退出码为 1。
    退出码供 CI 使用，无需解析输出即可判定失败。

评分逻辑在 sysdoctor_core.trace_eval；本文件只做参数解析与打印，
结果可被报告生成器直接复用，无需解析命令行文本。
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 允许从仓库根目录直接运行本文件：把 sysdoctor/ 放进模块搜索路径。
# 真实包安装后这行是冗余的，保留以便手工运行脚本。

from sysdoctor_core.trace_eval import check_requirements, load_trace


def main() -> int:
    """命令行入口。返回退出码，而不是直接 sys.exit，方便测试。"""
    parser = argparse.ArgumentParser(
        description="检查 SysDoctor trace 是否满足赛题硬性要求"
    )
    parser.add_argument("trace", help="JSONL trace 文件路径")
    parser.add_argument(
        "--min-agent-types", type=int, default=4, help="最少智能体类型数"
    )
    parser.add_argument("--min-parallel", type=int, default=4, help="最少并行子任务数")
    parser.add_argument("--min-pairs", type=int, default=3, help="最少双向交互类型对")
    parser.add_argument(
        "--min-assignments", type=int, default=4, help="最少自动分配记录数"
    )
    parser.add_argument(
        "--expect-task",
        action="append",
        default=None,
        help="要求进入 done 终态的任务 id，可重复传入",
    )
    parser.add_argument(
        "--allow-incomplete", action="store_true", help="允许存在未达到 done 终态的任务"
    )
    args = parser.parse_args()

    results = check_requirements(
        load_trace(args.trace),
        min_agent_types=args.min_agent_types,
        min_parallel=args.min_parallel,
        min_pairs=args.min_pairs,
        min_assignments=args.min_assignments,
        expected_tasks=args.expect_task,
        require_all_done=not args.allow_incomplete,
    )

    for item in results:
        mark = "PASS" if item.passed else "FAIL"
        print(f"[{mark}] {item.name}: {item.detail}")

    return 0 if all(item.passed for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
