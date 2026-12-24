#!/usr/bin/env python3
"""上下文工程离线微基准（确定性、零 GPU、零编造数字）。

对比三项核心指标：
1. **旧版截断（前 N 条顺序保留） vs 新版 `pack_context`（异常优先 + 排序稳定）**：
   构造 25 条探针输出并将异常故意放在第 23–25 条，在 `1200 / 2000 / 3500 / 6000`
   四种字符预算下对比 `anomaly_recall`、`packed_chars`、`tokens_est` 与 `saved_pct`；
2. **Wave-1 共享 KV 前缀字节占比**（`sysdoctor/prompts/_shared_analyst_prefix.txt` vs 四路 Analyst）；
3. **多轮轨迹压缩 savings**（`sessions.compact_trajectory_with_stats` 对长诊断会话）。

另外附带检查仓库 `runs/live-fixture/` 真实录制数据的 `log.json` 压缩效果。
输出：`runs/context-bench/summary.json` 与 `runs/context-bench/summary.md`。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SYSDOCTOR_ROOT = REPO_ROOT / "sysdoctor"
if str(SYSDOCTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(SYSDOCTOR_ROOT))

from sysdoctor_core import llm as llm_mod
from sysdoctor_core import prompts as prompts_mod
from sysdoctor_core.base import AnalystAgent
from sysdoctor_core.studio import sessions as sessions_mod

BUDGETS = (1200, 2000, 3500, 6000)
ANALYSTS = ("resource", "storage", "network", "log")


def _legacy_blunt_render(
    task: dict[str, Any], data: dict[str, Any], max_chars: int
) -> str:
    """复刻旧版简单顺序截断逻辑（用于严格同口径 A/B）。"""
    items = data.get("items")
    trimmed = data
    if isinstance(items, list):
        kept: list[dict[str, Any]] = []
        used = 0
        for item in items:
            size = len(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
            if used + size > max_chars:
                break
            kept.append(item)
            used += size
        if len(kept) < len(items):
            trimmed = dict(data)
            trimmed["items"] = kept
    evidence_text = json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))
    task_text = json.dumps(task, ensure_ascii=False, separators=(",", ":"))
    return (
        f"任务：{task_text}\n\n"
        f"探针输出：\n{evidence_text}\n\n"
        "请只输出 JSON，不要解释；只能使用输入中的事实，不得编造。"
    )


def _synthetic_tail_anomaly_payload(
    total_items: int = 25,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """构造 25 条探针数据，把 3 条真正异常放在末尾（#23–#25）考验截断召回率。"""
    task = {
        "task_id": "t_resource",
        "question": "服务变慢偶尔 502，定位 CPU 与内存异常",
    }
    items: list[dict[str, Any]] = []
    for idx in range(1, total_items - 2):
        items.append(
            {
                "id": f"proc:{1000 + idx}",
                "entities": [f"pid:{1000 + idx}", "unit:background-worker"],
                "pid": 1000 + idx,
                "comm": f"worker-{idx:02d}-daemon-service",
                "state": "S",
                "cpu_pct": round(0.4 + (idx % 5) * 0.3, 1),
                "rss_gb": round(0.12 + (idx % 4) * 0.05, 2),
                "cmd_note": "normal steady background worker process polling queue without errors",
            }
        )
    anomalies = ["proc:9901", "proc:9902", "proc:9903"]
    items.extend(
        [
            {
                "id": "proc:9901",
                "entities": ["pid:9901", "unit:demo-svc"],
                "pid": 9901,
                "comm": "demo-svc",
                "state": "R",
                "cpu_pct": 99.4,
                "rss_gb": 1.82,
                "cmd_note": "saturated single-core busy loop causing request timeouts and 502",
            },
            {
                "id": "proc:9902",
                "entities": ["pid:9902", "unit:api-gw"],
                "pid": 9902,
                "comm": "api-gw",
                "state": "D",
                "cpu_pct": 88.2,
                "rss_gb": 2.40,
                "cmd_note": "uninterruptible io wait tied to full loop mount writes",
            },
            {
                "id": "proc:9903",
                "entities": ["pid:9903", "unit:log-shipper"],
                "pid": 9903,
                "comm": "log-shipper",
                "state": "Z",
                "cpu_pct": 0.0,
                "rss_gb": 0.01,
                "cmd_note": "zombie child left after repeated crash restarts",
            },
        ]
    )
    return task, {"items": items, "anomalies": anomalies}, anomalies


def _recall(rendered_text: str, anomalies: list[str]) -> tuple[int, int, float]:
    """仅统计 `items` 中实际保留的异常对象（不含顶部 `anomalies` ID 列表，防止虚高召回率）。"""
    try:
        marker = "探针输出：\n"
        start = rendered_text.index(marker) + len(marker)
        tail = rendered_text[start:]
        json_end = tail.find("\n")
        payload_str = tail if json_end == -1 else tail[:json_end]
        parsed = json.loads(payload_str)
        present_ids = {
            item.get("id")
            for item in (parsed.get("items") or [])
            if isinstance(item, dict) and item.get("id")
        }
        hit = sum(1 for eid in anomalies if eid in present_ids)
    except (ValueError, json.JSONDecodeError, TypeError):
        # 若格式非预期，回退到检查 `"id":"<eid>"` 出现次数（仍避开纯 anomalies 字符串数组）。
        hit = sum(1 for eid in anomalies if f'"id":"{eid}"' in rendered_text)
    total = len(anomalies)
    return hit, total, round(hit / total, 4) if total else 1.0


def _call_pack_context(
    task: dict[str, Any], data: dict[str, Any], max_chars: int
) -> tuple[str, dict[str, Any], str]:
    """若 `AnalystAgent.pack_context` 已落地则直接调用；否则标注并回退到 `_render`。"""
    pack_fn = getattr(AnalystAgent, "pack_context", None)
    if callable(pack_fn):
        text, stats = pack_fn(task, data, max_chars=max_chars)
        return text, dict(stats or {}), "AnalystAgent.pack_context"
    text = AnalystAgent._render(task, data, max_chars=max_chars)
    return text, {}, "AnalystAgent._render (legacy fallback)"


def _bench_shared_prefix() -> dict[str, Any]:
    """测量 4 个并行 Analyst 系统提示词的字节级公共前缀比例。"""
    loaded = {name: prompts_mod.load_analyst(name) for name in ANALYSTS}
    encoded = {name: txt.encode("utf-8") for name, txt in loaded.items()}
    shortest = min(encoded.values(), key=len)
    lcp_len = 0
    for idx, byte in enumerate(shortest):
        if all(buf[idx] == byte for buf in encoded.values()):
            lcp_len = idx + 1
        else:
            break
    lcp_chars = len(shortest[:lcp_len].decode("utf-8", errors="ignore"))
    per_analyst = {}
    for name, txt in loaded.items():
        b_len = len(encoded[name])
        per_analyst[name] = {
            "chars": len(txt),
            "bytes": b_len,
            "shared_prefix_bytes": lcp_len,
            "shared_prefix_byte_pct": round(lcp_len / b_len * 100.0, 2)
            if b_len
            else 0.0,
            "shared_prefix_char_pct": round(lcp_chars / len(txt) * 100.0, 2)
            if txt
            else 0.0,
        }
    return {
        "lcp_chars": lcp_chars,
        "lcp_bytes": lcp_len,
        "per_analyst": per_analyst,
    }


def _bench_trajectory_compaction() -> dict[str, Any]:
    """对典型多轮排障会话测量 `compact_trajectory` 压缩率与锚点保留。"""
    messages = [
        {"role": "user", "content": "服务从昨晚开始很慢，偶尔 502，帮我查一下"},
        {
            "role": "assistant",
            "content": (
                "根因 rc1：demo-svc（proc:9005）CPU 占满 99.5%，挂载点 disk:/tmp/sysdoctor-composed-fault/mnt 使用率 100%，"
                "端口 port:18080 存在 121 个 CLOSE_WAIT，且 log:t1 持续报错 89 次。\n"
                + (
                    "明细日志快照："
                    + (
                        "composed-write failed /tmp/sysdoctor-composed-fault/mnt/data/blob "
                        * 8
                    )
                    + "\n"
                )
                * 6
            ),
        },
        {"role": "user", "content": "为什么这些现象会合并成一个根因？"},
        {
            "role": "assistant",
            "content": (
                "硬实体证据图检测到 t_resource#0 (proc:9005)、t_disk#0 (disk:/tmp/sysdoctor-composed-fault/mnt)、"
                "t_network#0 (port:18080)、t_log#0 (log:t1) 共享 pid/port/path-tree 关联。\n"
                + ("补充背景说明：重复的领域明细输出与原始 JSON 片段。" * 18)
            ),
        },
        {"role": "user", "content": "审查阶段有哪些命令需要确认？"},
        {
            "role": "assistant",
            "content": (
                "journalctl、df、systemctl status 为 safe；ss -tan 为 confirm；未放行任何 deny 命令。\n"
                + ("审计条目：命令通过 sysprobe guard 风险校验并留痕记录。" * 16)
            ),
        },
        {"role": "user", "content": "给我生成 logrotate 和检查脚本建议"},
        {
            "role": "assistant",
            "content": "已生成沙盒补丁建议，请先校验沙盒后再人工审阅。",
        },
    ]
    raw_chars = sum(len(str(m.get("content") or "")) for m in messages)
    with_stats_fn = getattr(sessions_mod, "compact_trajectory_with_stats", None)
    if callable(with_stats_fn):
        compacted, stats = with_stats_fn(messages)
        compacted_chars = sum(len(str(m.get("content") or "")) for m in compacted)
        return {
            "impl": "sessions.compact_trajectory_with_stats",
            "raw_chars": raw_chars,
            "compacted_chars": compacted_chars,
            "saved_pct": round((raw_chars - compacted_chars) / raw_chars * 100.0, 2)
            if raw_chars
            else 0.0,
            "raw_tokens_est": llm_mod._estimate_tokens(
                "".join(str(m.get("content") or "") for m in messages)
            ),
            "compacted_tokens_est": llm_mod._estimate_tokens(
                "".join(str(m.get("content") or "") for m in compacted)
            ),
            "stats": stats,
        }
    compacted = sessions_mod.compact_trajectory(messages)
    compacted_chars = sum(len(str(m.get("content") or "")) for m in compacted)
    return {
        "impl": "sessions.compact_trajectory",
        "raw_chars": raw_chars,
        "compacted_chars": compacted_chars,
        "saved_pct": round((raw_chars - compacted_chars) / raw_chars * 100.0, 2)
        if raw_chars
        else 0.0,
        "raw_tokens_est": llm_mod._estimate_tokens(
            "".join(str(m.get("content") or "") for m in messages)
        ),
        "compacted_tokens_est": llm_mod._estimate_tokens(
            "".join(str(m.get("content") or "") for m in compacted)
        ),
        "stats": None,
    }


def _bench_archived_fixture() -> dict[str, Any] | None:
    """读取真实录制的 `runs/live-fixture/log.json`，评估异常过滤后的 token 节省。"""
    log_path = REPO_ROOT / "runs" / "live-fixture" / "log.json"
    if not log_path.exists():
        return None
    data = json.loads(log_path.read_text(encoding="utf-8"))
    anomalies = list(data.get("anomalies") or [])
    task = {"task_id": "t_log", "question": "检查高频错误日志"}
    raw_text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    packed_text, stats, impl = _call_pack_context(task, data, max_chars=2000)
    hit, total, rec = _recall(packed_text, anomalies)
    raw_chars = len(raw_text)
    packed_chars = len(packed_text)
    return {
        "fixture": "runs/live-fixture/log.json",
        "impl": impl,
        "raw_chars": raw_chars,
        "packed_chars": packed_chars,
        "raw_tokens_est": llm_mod._estimate_tokens(raw_text),
        "packed_tokens_est": llm_mod._estimate_tokens(packed_text),
        "saved_pct": round((raw_chars - packed_chars) / raw_chars * 100.0, 2)
        if raw_chars
        else 0.0,
        "anomaly_hits": hit,
        "anomaly_total": total,
        "anomaly_recall": rec,
        "pack_stats": stats,
    }


def run_benchmark() -> dict[str, Any]:
    task, payload, anomalies = _synthetic_tail_anomaly_payload(total_items=25)
    raw_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    raw_chars = len(raw_json)
    raw_tokens_est = llm_mod._estimate_tokens(raw_json)

    budget_rows = []
    pack_impl = ""
    for budget in BUDGETS:
        legacy_text = _legacy_blunt_render(task, payload, max_chars=budget)
        l_hit, l_total, l_rec = _recall(legacy_text, anomalies)
        packed_text, p_stats, pack_impl = _call_pack_context(
            task, payload, max_chars=budget
        )
        p_hit, p_total, p_rec = _recall(packed_text, anomalies)
        budget_rows.append(
            {
                "budget_chars": budget,
                "raw_chars": raw_chars,
                "legacy": {
                    "chars": len(legacy_text),
                    "tokens_est": llm_mod._estimate_tokens(legacy_text),
                    "saved_pct": round(
                        (raw_chars - len(legacy_text)) / raw_chars * 100.0, 2
                    ),
                    "anomaly_hits": l_hit,
                    "anomaly_total": l_total,
                    "anomaly_recall": l_rec,
                },
                "packed": {
                    "chars": len(packed_text),
                    "tokens_est": llm_mod._estimate_tokens(packed_text),
                    "saved_pct": round(
                        (raw_chars - len(packed_text)) / raw_chars * 100.0, 2
                    ),
                    "anomaly_hits": p_hit,
                    "anomaly_total": p_total,
                    "anomaly_recall": p_rec,
                    "stats": p_stats,
                },
            }
        )

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pack_impl": pack_impl,
        "synthetic_raw_chars": raw_chars,
        "synthetic_raw_tokens_est": raw_tokens_est,
        "synthetic_item_count": len(payload["items"]),
        "synthetic_anomalies_at_end": anomalies,
        "budget_comparison": budget_rows,
        "archived_fixture": _bench_archived_fixture(),
        "shared_kv_prefix": _bench_shared_prefix(),
        "trajectory_compaction": _bench_trajectory_compaction(),
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# 上下文工程离线微基准（Round 4）",
        "",
        f"- 生成时间（UTC）：`{summary['generated_at_utc']}`",
        f"- 打包实现：`{summary['pack_impl']}`",
        f"- 合成负载：{summary['synthetic_item_count']} 条探针项（异常故意置于末尾 {summary['synthetic_anomalies_at_end']}），原始 `{summary['synthetic_raw_chars']}` chars（约 `{summary['synthetic_raw_tokens_est']}` est tokens）",
        "",
        "## 1. 旧版顺序截断 vs `pack_context`（末尾异常召回率）",
        "",
        "| 预算 (chars) | 旧版 chars / 召回率 | 新版 chars / 节省 / 召回率 | 新版 est tokens |",
        "|---:|---|---|---:|",
    ]
    for row in summary["budget_comparison"]:
        leg = row["legacy"]
        pac = row["packed"]
        lines.append(
            f"| {row['budget_chars']} | {leg['chars']} / **{leg['anomaly_recall']:.0%}** ({leg['anomaly_hits']}/{leg['anomaly_total']}) "
            f"| {pac['chars']} / {pac['saved_pct']:.1f}% / **{pac['anomaly_recall']:.0%}** ({pac['anomaly_hits']}/{pac['anomaly_total']}) "
            f"| {pac['tokens_est']} |"
        )
    if summary.get("archived_fixture"):
        af = summary["archived_fixture"]
        lines += [
            "",
            "## 2. 真实归档回放（`runs/live-fixture/log.json`）",
            "",
            f"- 原始 `{af['raw_chars']}` chars（`{af['raw_tokens_est']}` est tokens）→ 打包后 `{af['packed_chars']}` chars（`{af['packed_tokens_est']}` est tokens），节省 **{af['saved_pct']:.1f}%**",
            f"- 异常召回率：**{af['anomaly_recall']:.0%}**（{af['anomaly_hits']}/{af['anomaly_total']}）",
        ]
    sp = summary["shared_kv_prefix"]
    lines += [
        "",
        "## 3. Wave-1 四路共享 KV 前缀占比",
        "",
        f"- 字节级最长公共前缀（LCP）：**{sp['lcp_chars']} chars / {sp['lcp_bytes']} bytes**",
        "",
        "| Analyst | 总字符 | 总字节 | 共享前缀字节占比 |",
        "|---|---:|---:|---:|",
    ]
    for name, st in sp["per_analyst"].items():
        lines.append(
            f"| `{name}` | {st['chars']} | {st['bytes']} | **{st['shared_prefix_byte_pct']:.1f}%** |"
        )
    tc = summary["trajectory_compaction"]
    lines += [
        "",
        "## 4. 多轮轨迹压缩（ACON / AgentDiet 风格）",
        "",
        f"- 实现：`{tc['impl']}`",
        f"- 原始 `{tc['raw_chars']}` chars（`{tc['raw_tokens_est']}` est tokens）→ 压缩后 `{tc['compacted_chars']}` chars（`{tc['compacted_tokens_est']}` est tokens），节省 **{tc['saved_pct']:.1f}%**",
        "",
        "## 复现命令",
        "",
        "```bash",
        "python sysdoctor/eval/bench_context_engineering.py --out-dir runs/context-bench",
        "```",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="运行上下文工程离线微基准")
    parser.add_argument("--out-dir", default="runs/context-bench", help="输出目录")
    parser.add_argument("--json", action="store_true", help="将 JSON 摘要打印到 stdout")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = run_benchmark()
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"context-bench ({summary['pack_impl']}):")
        for row in summary["budget_comparison"]:
            print(
                f"  budget={row['budget_chars']}: "
                f"legacy recall={row['legacy']['anomaly_recall']:.0%} "
                f"vs packed recall={row['packed']['anomaly_recall']:.0%} ({row['packed']['chars']} chars)"
            )
        print(
            f"  shared KV prefix LCP: {summary['shared_kv_prefix']['lcp_bytes']} bytes"
        )
        print(
            f"  trajectory compaction saved: {summary['trajectory_compaction']['saved_pct']:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
