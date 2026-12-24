#!/usr/bin/env python3
"""LLM 三层链路体检命令行入口：端点 → AIOS 内核 → 应用层。"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sysdoctor_core.llm_probe import (
    FAIL,
    SKIP,
    ProbeResult,
    compare_latency,
    exit_code,
    first_latency,
    probe_kernel,
    probe_llm_layer,
    probe_openai_endpoint,
)


def _print(results: list[ProbeResult]) -> None:
    for item in results:
        print(item.line())
        if item.status == FAIL and item.hint:
            print(f"       ↳ {item.hint}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="LLM 链路体检：端点 → 内核 → 项目 LLM 层"
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("LLM_BASE_URL", ""),
        help="OpenAI 兼容端点（含 /v1）",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("LLM_API_KEY", ""),
        help="端点密钥（本地 vLLM 可留空）",
    )
    parser.add_argument(
        "--model", default=os.getenv("LLM_MODEL", ""), help="模型名，如 qwen3.5-9b"
    )
    parser.add_argument(
        "--kernel-url",
        default=os.getenv("CEREBRUM_KERNEL_URL", ""),
        help="AIOS 内核根地址",
    )
    parser.add_argument(
        "--timeout", type=float, default=15.0, help="端点与内核超时秒数"
    )
    args = parser.parse_args()

    results: list[ProbeResult] = []
    if args.base_url:
        results += probe_openai_endpoint(
            args.base_url, args.api_key, args.model, timeout=args.timeout
        )
    else:
        results.append(
            ProbeResult("端点检查", SKIP, "未提供 --base-url / LLM_BASE_URL")
        )

    if not args.kernel_url:
        results.append(ProbeResult("内核检查", SKIP, "未提供 --kernel-url"))
        results.append(ProbeResult("应用层检查", SKIP, "未提供 --kernel-url"))
    else:
        kernel_results = probe_kernel(args.kernel_url, timeout=args.timeout)
        results += kernel_results
        if any(item.status == FAIL for item in kernel_results):
            results.append(
                ProbeResult("项目 LLM 层（/query）", SKIP, "内核不可用，跳过")
            )
        else:
            # 须在 import llm 前写入环境变量，使其模块常量生效
            os.environ["CEREBRUM_KERNEL_URL"] = args.kernel_url
            from sysdoctor_core.llm import chat_text

            results.append(probe_llm_layer(chat_text))

    _print(results)
    if args.base_url and args.kernel_url:
        print(
            compare_latency(
                first_latency(results, "端点对话调用"),
                first_latency(results, "项目 LLM 层（/query）"),
            )
        )
    return exit_code(results)


if __name__ == "__main__":
    raise SystemExit(main())
