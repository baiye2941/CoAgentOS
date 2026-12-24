#!/usr/bin/env python3
"""vLLM Prometheus `/metrics` 只读采集与 Prefix Cache 命中率差分工具。

面向后续 T4 / L4 / RTX 4090 真机基准：在实验前后各抓一次 `/metrics` 快照，
用增量（delta hits / delta queries）计算真实前缀缓存命中率，避免把历史累计请求
混入本次实验口径。纯标准库实现，不依赖 `prometheus_client`。

用法示例：
    python sysdoctor/eval/prefix_cache_probe.py --url http://127.0.0.1:8091/metrics --snapshot before.json
    # ... 运行 benchmark_parallel.py ...
    python sysdoctor/eval/prefix_cache_probe.py --url http://127.0.0.1:8091/metrics --snapshot after.json
    python sysdoctor/eval/prefix_cache_probe.py --diff before.json after.json
    python sysdoctor/eval/prefix_cache_probe.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 同时兼容 vLLM v0.6–v0.17+ 常见前缀缓存与吞吐指标名（按优先级保留原始键）。
TRACKED_METRICS = (
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
    "vllm:gpu_prefix_cache_hits_total",
    "vllm:gpu_prefix_cache_queries_total",
    "vllm:gpu_prefix_cache_hit_rate",
    "vllm:prefix_cache_hit_rate",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:request_success_total",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:gpu_cache_usage_perc",
)

# Prometheus text exposition format: metric_name{label="val"} value [timestamp]
_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[+-]?Inf|NaN)(?:\s+\S+)?$"
)


def parse_prometheus_metrics(
    text: str, tracked: tuple[str, ...] = TRACKED_METRICS
) -> dict[str, float]:
    """按指标名聚合 Prometheus 文本快照（同指标多组 label 求和，gauges 按实际单值）。"""
    wanted = set(tracked)
    totals: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if not match:
            continue
        name, val_str = match.group(1), match.group(2)
        if name not in wanted:
            continue
        try:
            value = float(val_str)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        totals[name] = totals.get(name, 0.0) + value
    return totals


def _pick_pair(
    metrics: dict[str, float],
) -> tuple[str | None, float, str | None, float]:
    """选择成对的 (hits, queries) 计数器，兼容旧版 `gpu_prefix_cache_*` 命名。"""
    candidates = (
        ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"),
        ("vllm:gpu_prefix_cache_hits_total", "vllm:gpu_prefix_cache_queries_total"),
    )
    for h_key, q_key in candidates:
        if h_key in metrics and q_key in metrics:
            return h_key, metrics[h_key], q_key, metrics[q_key]
    return None, 0.0, None, 0.0


def build_snapshot(url: str, raw_text: str) -> dict[str, Any]:
    """把抓取到的 `/metrics` 文本转换成带时间戳的结构化快照。"""
    metrics = parse_prometheus_metrics(raw_text)
    h_key, hits, q_key, queries = _pick_pair(metrics)
    hit_rate = (hits / queries) if (q_key and queries > 0) else None
    if hit_rate is None:
        for rate_key in (
            "vllm:gpu_prefix_cache_hit_rate",
            "vllm:prefix_cache_hit_rate",
        ):
            if rate_key in metrics:
                hit_rate = metrics[rate_key]
                break
    return {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "url": url,
        "hits_metric": h_key,
        "queries_metric": q_key,
        "cumulative_hit_rate": round(hit_rate, 6) if hit_rate is not None else None,
        "metrics": metrics,
    }


def diff_snapshots(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """计算两份快照间的增量前缀缓存命中率与 token 增量。"""
    b_m = before.get("metrics") or {}
    a_m = after.get("metrics") or {}
    h_key, a_hits, q_key, a_queries = _pick_pair(a_m)
    delta_hits = 0.0
    delta_queries = 0.0
    delta_hit_rate: float | None = None
    counter_reset = False

    if h_key and q_key and h_key in b_m and q_key in b_m:
        delta_hits = a_hits - float(b_m[h_key])
        delta_queries = a_queries - float(b_m[q_key])
        if delta_hits < 0 or delta_queries < 0:
            # vLLM 进程重启导致计数器归零时显式标注，不产出负数假命中率。
            counter_reset = True
        elif delta_queries > 0:
            delta_hit_rate = round(delta_hits / delta_queries, 6)

    prompt_delta = float(a_m.get("vllm:prompt_tokens_total", 0.0)) - float(
        b_m.get("vllm:prompt_tokens_total", 0.0)
    )
    gen_delta = float(a_m.get("vllm:generation_tokens_total", 0.0)) - float(
        b_m.get("vllm:generation_tokens_total", 0.0)
    )
    req_delta = float(a_m.get("vllm:request_success_total", 0.0)) - float(
        b_m.get("vllm:request_success_total", 0.0)
    )
    return {
        "before_utc": before.get("timestamp_utc"),
        "after_utc": after.get("timestamp_utc"),
        "hits_metric": h_key,
        "queries_metric": q_key,
        "counter_reset": counter_reset,
        "delta_hits": round(delta_hits, 2),
        "delta_queries": round(delta_queries, 2),
        "delta_hit_rate": delta_hit_rate,
        "delta_hit_pct": round(delta_hit_rate * 100.0, 2)
        if delta_hit_rate is not None
        else None,
        "delta_prompt_tokens": round(prompt_delta, 2) if prompt_delta >= 0 else None,
        "delta_generation_tokens": round(gen_delta, 2) if gen_delta >= 0 else None,
        "delta_requests": round(req_delta, 2) if req_delta >= 0 else None,
    }


def fetch_metrics(url: str, timeout: float = 10.0) -> str:
    """只读抓取 HTTP/HTTPS `/metrics` 端点（拒绝非 HTTP scheme）。"""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"只允许 http/https 端点 URL，收到：{url!r}")
    req = urllib.request.Request(url, headers={"Accept": "text/plain"}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _self_test() -> int:
    """离线解析与差分自检（不访问网络）。"""
    sample_before = """
# HELP vllm:prefix_cache_hits_total Prefix cache hits
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0",model_name="qwen3-8b"} 1000
vllm:prefix_cache_queries_total{engine="0",model_name="qwen3-8b"} 2000
vllm:prompt_tokens_total{model_name="qwen3-8b"} 5000
vllm:generation_tokens_total{model_name="qwen3-8b"} 600
vllm:gpu_prefix_cache_hit_rate{model_name="qwen3-8b"} 0.50
vllm:ignored_metric 999
vllm:prefix_cache_hits_total{engine="1",model_name="qwen3-8b"} NaN
"""
    sample_after = """
vllm:prefix_cache_hits_total{engine="0",model_name="qwen3-8b"} 2400
vllm:prefix_cache_queries_total{engine="0",model_name="qwen3-8b"} 4000
vllm:prompt_tokens_total{model_name="qwen3-8b"} 9500
vllm:generation_tokens_total{model_name="qwen3-8b"} 1100
"""
    b = build_snapshot("mock://before", sample_before)
    a = build_snapshot("mock://after", sample_after)
    assert "vllm:ignored_metric" not in b["metrics"]
    assert b["cumulative_hit_rate"] == 0.5
    d = diff_snapshots(b, a)
    assert d["delta_hits"] == 1400.0
    assert d["delta_queries"] == 2000.0
    assert d["delta_hit_rate"] == 0.7
    assert d["delta_hit_pct"] == 70.0
    assert d["delta_prompt_tokens"] == 4500.0
    assert d["delta_generation_tokens"] == 500.0
    reset = diff_snapshots(a, b)
    assert reset["counter_reset"] is True and reset["delta_hit_rate"] is None
    # 验证旧版指标名兼容
    legacy = build_snapshot(
        "mock://legacy",
        "vllm:gpu_prefix_cache_hits_total 30\nvllm:gpu_prefix_cache_queries_total 100\n",
    )
    assert legacy["cumulative_hit_rate"] == 0.3
    print(
        json.dumps(
            {"self_test": "PASS", "sample_diff": d}, ensure_ascii=False, indent=2
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="抓取 vLLM /metrics 并计算 Prefix Cache 增量命中率"
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8091/metrics",
        help="vLLM Prometheus /metrics 地址",
    )
    parser.add_argument("--snapshot", help="将当前抓取结果写入 JSON 快照路径")
    parser.add_argument(
        "--diff",
        nargs=2,
        metavar=("BEFORE_JSON", "AFTER_JSON"),
        help="计算两份快照间的增量命中率",
    )
    parser.add_argument("--timeout", type=float, default=10.0, help="HTTP 超时秒数")
    parser.add_argument(
        "--self-test", action="store_true", help="运行离线解析与差分自检"
    )
    args = parser.parse_args()

    if args.self_test:
        return _self_test()

    if args.diff:
        before = json.loads(Path(args.diff[0]).read_text(encoding="utf-8"))
        after = json.loads(Path(args.diff[1]).read_text(encoding="utf-8"))
        result = diff_snapshots(before, after)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if not result["counter_reset"] else 2

    try:
        raw = fetch_metrics(args.url, timeout=args.timeout)
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        print(f"[ERROR] 抓取 {args.url} 失败：{exc}", file=sys.stderr)
        return 1

    snap = build_snapshot(args.url, raw)
    if args.snapshot:
        out_path = Path(args.snapshot)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(snap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(snap, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
