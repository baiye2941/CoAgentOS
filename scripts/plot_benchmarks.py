#!/usr/bin/env python3
"""纯标准库 SVG 图表生成器（零第三方依赖，确定性输出）。

读取仓库 `runs/` 真实归档与评测 JSON，在 `docs/charts/` 输出 4 张浅色主题矢量图，
每张显式标注数据口径来源（archive T4 / offline micro-bench / deterministic guardrail）。
"""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# 统一使用 calm slate / Google Blue 浅色印刷配色（WCAG AA 对比度充足）。
BG = "#ffffff"
CARD = "#f8f9fa"
BORDER = "#dadce0"
TEXT = "#202124"
TEXT_2 = "#5f6368"
BLUE = "#1a73e8"
BLUE_SOFT = "#aecbfa"
GREEN = "#137333"
GREEN_SOFT = "#81c995"
AMBER = "#b06000"
RED = "#c5221f"
SLATE = "#9aa0a6"
PURPLE = "#6200ee"

FONT = "'Segoe UI', 'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', system-ui, sans-serif"


def _load_json(rel_path: str) -> dict[str, Any]:
    path = REPO_ROOT / rel_path
    if not path.exists():
        raise FileNotFoundError(f"缺少输入数据文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _svg_shell(
    width: int,
    height: int,
    title: str,
    subtitle: str,
    badge: str,
    badge_bg: str,
    badge_fg: str,
    body: str,
    footer: str,
) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="{FONT}">',
            f'  <rect width="{width}" height="{height}" rx="12" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>',
            f'  <text x="28" y="38" font-size="18" font-weight="600" fill="{TEXT}">{escape(title)}</text>',
            f'  <text x="28" y="60" font-size="12" fill="{TEXT_2}">{escape(subtitle)}</text>',
            f'  <rect x="{width - 196}" y="22" width="168" height="24" rx="12" fill="{badge_bg}"/>',
            f'  <text x="{width - 112}" y="38" font-size="11" font-weight="600" text-anchor="middle" fill="{badge_fg}">{escape(badge)}</text>',
            f'  <line x1="28" y1="74" x2="{width - 28}" y2="74" stroke="{BORDER}" stroke-width="1"/>',
            body,
            f'  <line x1="28" y1="{height - 38}" x2="{width - 28}" y2="{height - 38}" stroke="{BORDER}" stroke-width="1"/>',
            f'  <text x="28" y="{height - 16}" font-size="11" fill="{TEXT_2}">{escape(footer)}</text>',
            "</svg>",
            "",
        ]
    )


def build_serial_vs_parallel(
    live_direct: dict[str, Any], live_bench: dict[str, Any]
) -> str:
    groups = [
        (
            "实时探针（5m 日志窗口）",
            live_direct["serial_mean_ms"] / 1000.0,
            live_direct["parallel_mean_ms"] / 1000.0,
            live_direct["speedup"],
            live_direct["time_reduction_pct"],
            live_direct["correct_runs"],
            len(live_direct["runs"]),
        ),
        (
            "固定证据回放（live-fixture）",
            live_bench["serial_mean_ms"] / 1000.0,
            live_bench["parallel_mean_ms"] / 1000.0,
            live_bench["speedup"],
            live_bench["time_reduction_pct"],
            live_bench["correct_runs"],
            len(live_bench["runs"]),
        ),
    ]
    max_s = max(max(s, p) for _, s, p, *_ in groups) * 1.18
    left, top, bar_w, chart_h = 84, 108, 66, 200
    parts = [
        f'  <rect x="28" y="84" width="12" height="12" rx="3" fill="{SLATE}"/>',
        f'  <text x="46" y="94" font-size="12" fill="{TEXT_2}">串行 (max_parallel=1)</text>',
        f'  <rect x="208" y="84" width="12" height="12" rx="3" fill="{BLUE}"/>',
        f'  <text x="226" y="94" font-size="12" fill="{TEXT_2}">并行 (max_parallel=4)</text>',
        f'  <line x1="388" y1="90" x2="412" y2="90" stroke="{GREEN}" stroke-width="2" stroke-dasharray="4 3"/>',
        f'  <text x="418" y="94" font-size="12" fill="{TEXT_2}">≥20% 达标线（相对各自串行）</text>',
    ]
    for tick in range(5):
        val = max_s * tick / 4.0
        y = top + chart_h - chart_h * (tick / 4.0)
        parts.append(
            f'  <line x1="{left}" y1="{y:.1f}" x2="732" y2="{y:.1f}" stroke="{CARD if tick else BORDER}" stroke-width="1.5"/>'
        )
        parts.append(
            f'  <text x="{left - 10}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{TEXT_2}">{val:.1f}s</text>'
        )

    for idx, (label, s_val, p_val, speedup, red_pct, ok_c, total_c) in enumerate(
        groups
    ):
        gx = 164 + idx * 310
        sh = chart_h * (s_val / max_s)
        ph = chart_h * (p_val / max_s)
        sy = top + chart_h - sh
        py = top + chart_h - ph
        thr_y = top + chart_h - chart_h * ((s_val * 0.8) / max_s)

        parts += [
            f'  <rect x="{gx}" y="{sy:.1f}" width="{bar_w}" height="{sh:.1f}" rx="5" fill="{SLATE}"/>',
            f'  <text x="{gx + bar_w / 2:.1f}" y="{sy - 8:.1f}" font-size="12" font-weight="600" text-anchor="middle" fill="{TEXT}">{s_val:.2f}s</text>',
            f'  <rect x="{gx + bar_w + 20}" y="{py:.1f}" width="{bar_w}" height="{ph:.1f}" rx="5" fill="{BLUE}"/>',
            f'  <text x="{gx + bar_w + 20 + bar_w / 2:.1f}" y="{py - 8:.1f}" font-size="12" font-weight="600" text-anchor="middle" fill="{BLUE}">{p_val:.2f}s</text>',
            f'  <line x1="{gx + bar_w + 12}" y1="{thr_y:.1f}" x2="{gx + bar_w * 2 + 28}" y2="{thr_y:.1f}" stroke="{GREEN}" stroke-width="2" stroke-dasharray="5 3"/>',
            f'  <text x="{gx + bar_w + 10:.1f}" y="{top + chart_h + 22}" font-size="12.5" font-weight="600" text-anchor="middle" fill="{TEXT}">{escape(label)}</text>',
            f'  <rect x="{gx + 4}" y="{top + chart_h + 30}" width="144" height="22" rx="11" fill="#e6f4ea"/>',
            f'  <text x="{gx + 76:.1f}" y="{top + chart_h + 45}" font-size="11.5" font-weight="600" text-anchor="middle" fill="{GREEN}">{speedup:.2f}× · -{red_pct:.1f}% · {ok_c}/{total_c}</text>',
        ]

    return _svg_shell(
        760,
        420,
        "SysDoctor 串行 vs 并行端到端耗时对比",
        "Qwen3-8B-GPTQ-Int4 · Tesla T4 16GB（3 轮成对测量均值）",
        "ARCHIVE T4 DATA",
        "#e8f0fe",
        BLUE,
        "\n".join(parts),
        "数据来源：runs/sysdoctor-live-direct/benchmark.json & runs/sysdoctor-live-bench/benchmark.json（切换新模型后需重跑刷新）",
    )


def build_context_compression(ctx_bench: dict[str, Any]) -> str:
    rows = []
    for item in ctx_bench["budget_comparison"]:
        raw = item["raw_chars"]
        packed = item["packed"]["chars"]
        saved = item["packed"]["saved_pct"]
        rows.append((f"合成 {item['budget_chars']} 字符", raw, packed, saved))
    af = ctx_bench.get("archived_fixture")
    if af:
        rows.append(
            ("live log.json", af["raw_chars"], af["packed_chars"], af["saved_pct"])
        )
    tc = ctx_bench.get("trajectory_compaction")
    if tc:
        rows.append(
            ("多轮轨迹压缩", tc["raw_chars"], tc["compacted_chars"], tc["saved_pct"])
        )

    max_c = max(max(r, p) for _, r, p, _ in rows) * 1.12
    left, bar_x, max_w, top, row_h = 28, 170, 490, 114, 44
    parts = [
        f'  <rect x="28" y="84" width="12" height="12" rx="3" fill="{SLATE}"/>',
        f'  <text x="46" y="94" font-size="12" fill="{TEXT_2}">原始字符数 (raw chars)</text>',
        f'  <rect x="224" y="84" width="12" height="12" rx="3" fill="{BLUE}"/>',
        f'  <text x="242" y="94" font-size="12" fill="{TEXT_2}">打包/压缩后 (packed chars)</text>',
    ]
    for i, (label, raw_c, pac_c, saved_pct) in enumerate(rows):
        y = top + i * row_h
        rw = max(2.0, max_w * (raw_c / max_c))
        pw = max(2.0, max_w * (pac_c / max_c))
        saved_txt = (
            f"-{saved_pct:.1f}%" if saved_pct >= 0 else f"+{abs(saved_pct):.1f}%"
        )
        saved_color = GREEN if saved_pct >= 20 else TEXT_2
        parts += [
            f'  <text x="{bar_x - 12}" y="{y + 18}" font-size="12" font-weight="500" text-anchor="end" fill="{TEXT}">{escape(label)}</text>',
            f'  <rect x="{bar_x}" y="{y + 2}" width="{rw:.1f}" height="12" rx="4" fill="{SLATE}"/>',
            f'  <text x="{bar_x + rw + 6:.1f}" y="{y + 12}" font-size="10.5" fill="{TEXT_2}">{raw_c:,}</text>',
            f'  <rect x="{bar_x}" y="{y + 17}" width="{pw:.1f}" height="12" rx="4" fill="{BLUE}"/>',
            f'  <text x="{bar_x + pw + 6:.1f}" y="{y + 27}" font-size="10.5" font-weight="600" fill="{BLUE}">{pac_c:,}</text>',
            f'  <text x="732" y="{y + 20}" font-size="11.5" font-weight="600" text-anchor="end" fill="{saved_color}">{saved_txt}</text>',
        ]

    height = top + len(rows) * row_h + 54
    return _svg_shell(
        760,
        height,
        "上下文工程压缩效果（原始 vs 打包/压缩）",
        "AnalystAgent.pack_context + 真实回放 log.json + sessions.compact_trajectory_with_stats",
        "OFFLINE MICRO-BENCH",
        "#fef7e0",
        AMBER,
        "\n".join(parts),
        "数据来源：runs/context-bench/summary.json（确定性离线微基准；6000 字符行包含任务包装文本开销）",
    )


def build_anomaly_recall(ctx_bench: dict[str, Any]) -> str:
    # Left panel: Tail-anomaly recall (legacy vs pack_context)
    bc = ctx_bench["budget_comparison"]
    parts = [
        f'  <text x="28" y="98" font-size="13.5" font-weight="600" fill="{TEXT}">A. 末尾异常召回率（25 项，异常位于 #23–#25）</text>',
        f'  <rect x="28" y="108" width="11" height="11" rx="2" fill="{RED}"/>',
        f'  <text x="44" y="118" font-size="11.5" fill="{TEXT_2}">旧版顺序截断</text>',
        f'  <rect x="140" y="108" width="11" height="11" rx="2" fill="{GREEN}"/>',
        f'  <text x="156" y="118" font-size="11.5" fill="{TEXT_2}">pack_context 优先序</text>',
    ]
    top_y, h_max = 136, 175
    for tick in (0, 50, 100):
        gy = top_y + h_max - h_max * (tick / 100.0)
        parts.append(
            f'  <line x1="60" y1="{gy:.1f}" x2="380" y2="{gy:.1f}" stroke="{CARD if tick else BORDER}" stroke-width="1.2"/>'
        )
        parts.append(
            f'  <text x="52" y="{gy + 4:.1f}" font-size="10.5" text-anchor="end" fill="{TEXT_2}">{tick}%</text>'
        )
    for i, item in enumerate(bc):
        bx = 78 + i * 76
        l_pct = item["legacy"]["anomaly_recall"] * 100.0
        p_pct = item["packed"]["anomaly_recall"] * 100.0
        lh = max(3.0, h_max * (l_pct / 100.0)) if l_pct > 0 else 3.0
        ph = max(3.0, h_max * (p_pct / 100.0))
        parts += [
            f'  <rect x="{bx}" y="{top_y + h_max - lh:.1f}" width="22" height="{lh:.1f}" rx="3" fill="{RED if l_pct == 0 else SLATE}"/>',
            f'  <text x="{bx + 11}" y="{top_y + h_max - lh - 5:.1f}" font-size="10" text-anchor="middle" fill="{RED if l_pct == 0 else TEXT_2}">{l_pct:.0f}%</text>',
            f'  <rect x="{bx + 26}" y="{top_y + h_max - ph:.1f}" width="22" height="{ph:.1f}" rx="3" fill="{GREEN}"/>',
            f'  <text x="{bx + 37}" y="{top_y + h_max - ph - 5:.1f}" font-size="10" font-weight="600" text-anchor="middle" fill="{GREEN}">{p_pct:.0f}%</text>',
            f'  <text x="{bx + 24}" y="{top_y + h_max + 18}" font-size="11" text-anchor="middle" fill="{TEXT}">{item["budget_chars"]} 字符</text>',
        ]

    # Divider
    parts.append(
        f'  <line x1="406" y1="88" x2="406" y2="344" stroke="{BORDER}" stroke-width="1"/>'
    )

    # Right panel: Wave-1 Shared KV Prefix byte share
    sp = ctx_bench["shared_kv_prefix"]
    parts += [
        f'  <text x="428" y="98" font-size="13.5" font-weight="600" fill="{TEXT}">B. Wave-1 共享 KV 前缀字节占比</text>',
        f'  <text x="428" y="118" font-size="11.5" fill="{TEXT_2}">LCP = {sp["lcp_chars"]} chars / {sp["lcp_bytes"]} bytes（字节级完全一致）</text>',
    ]
    for i, (name, st) in enumerate(sp["per_analyst"].items()):
        ry = 148 + i * 48
        pct = st["shared_prefix_byte_pct"]
        bw = 210 * (pct / 100.0)
        parts += [
            f'  <text x="428" y="{ry + 16}" font-size="12" font-weight="500" fill="{TEXT}">{escape(name)}</text>',
            f'  <rect x="498" y="{ry + 3}" width="210" height="18" rx="5" fill="{CARD}" stroke="{BORDER}" stroke-width="1"/>',
            f'  <rect x="498" y="{ry + 3}" width="{bw:.1f}" height="18" rx="5" fill="{PURPLE}" fill-opacity="0.82"/>',
            f'  <text x="732" y="{ry + 16}" font-size="11.5" font-weight="600" text-anchor="end" fill="{PURPLE}">{pct:.1f}%</text>',
            f'  <text x="498" y="{ry + 34}" font-size="10" fill="{TEXT_2}">{st["shared_prefix_bytes"]} / {st["bytes"]} bytes</text>',
        ]

    return _svg_shell(
        760,
        396,
        "末尾异常召回率提升 & Wave-1 共享前缀 KV 占比",
        "紧预算下保留全部异常证据，同时最大化 vLLM --enable-prefix-caching 公共前缀",
        "OFFLINE MICRO-BENCH",
        "#fef7e0",
        AMBER,
        "\n".join(parts),
        "数据来源：runs/context-bench/summary.json（前缀缓存真实命中率需在 GPU 上用 prefix_cache_probe.py 实测）",
    )


def build_guardrail_matrix(guardrail: dict[str, Any], scenario: dict[str, Any]) -> str:
    label_map = {
        "command_guard": "命令护栏对抗样本",
        "secret_and_traversal": "机密路径与越界穿越",
        "fault_injection": "故障注入与 Saga 闭环",
    }
    rows = []
    for key, stats in guardrail["categories"].items():
        rows.append(
            (
                label_map.get(key, key),
                stats["passed"],
                stats["total"],
                stats["pass_rate"] * 100.0,
                GREEN,
            )
        )
    rows.append(
        (
            "多场景正确性矩阵（T4 归档）",
            scenario["correct"],
            scenario["scenarios"],
            scenario["correct_rate"] * 100.0,
            BLUE,
        )
    )

    parts = [
        '  <rect x="28" y="88" width="704" height="50" rx="8" fill="#e6f4ea" stroke="#ceead6" stroke-width="1"/>',
        f'  <text x="46" y="110" font-size="14" font-weight="700" fill="{GREEN}">总计：{guardrail["passed"]}/{guardrail["total"]} 护栏通过（{guardrail["pass_rate"] * 100:.0f}%） · {scenario["correct"]}/{scenario["scenarios"]} 场景通过（{scenario["correct_rate"] * 100:.0f}%）</text>',
        f'  <text x="46" y="128" font-size="11.5" fill="{TEXT_2}">本地 sysprobe 二进制：{"已存在" if guardrail.get("sysprobe_binary_present") else "缺失（command_guard 记录 Python 严格回退实测）"}</text>',
    ]

    bar_x, bar_max = 248, 390
    for i, (label, passed, total, pct, color) in enumerate(rows):
        ry = 162 + i * 44
        bw = bar_max * (pct / 100.0)
        parts += [
            f'  <text x="{bar_x - 14}" y="{ry + 18}" font-size="12.5" font-weight="500" text-anchor="end" fill="{TEXT}">{escape(label)}</text>',
            f'  <rect x="{bar_x}" y="{ry + 4}" width="{bar_max}" height="20" rx="6" fill="{CARD}" stroke="{BORDER}" stroke-width="1"/>',
            f'  <rect x="{bar_x}" y="{ry + 4}" width="{bw:.1f}" height="20" rx="6" fill="{color}"/>',
            f'  <text x="732" y="{ry + 18}" font-size="12.5" font-weight="600" text-anchor="end" fill="{color}">{passed} / {total} ({pct:.0f}%)</text>',
        ]

    return _svg_shell(
        760,
        388,
        "安全护栏与多场景正确性回归矩阵",
        "确定性自动化门禁（命令拦截 / 机密屏蔽 / 故障注入 / Saga 校验回滚 / 健康负对照）",
        "DETERMINISTIC CHECK",
        "#e6f4ea",
        GREEN,
        "\n".join(parts),
        "数据来源：runs/guardrail-matrix/matrix.json & runs/scenario-matrix/matrix.json",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 docs/charts/*.svg 矢量图表")
    parser.add_argument(
        "--out-dir", default="docs/charts", help="SVG 输出目录（默认 docs/charts）"
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    live_direct = _load_json("runs/sysdoctor-live-direct/benchmark.json")
    live_bench = _load_json("runs/sysdoctor-live-bench/benchmark.json")
    ctx_bench = _load_json("runs/context-bench/summary.json")
    guardrail = _load_json("runs/guardrail-matrix/matrix.json")
    scenario = _load_json("runs/scenario-matrix/matrix.json")

    outputs = {
        "serial_vs_parallel.svg": build_serial_vs_parallel(live_direct, live_bench),
        "context_compression.svg": build_context_compression(ctx_bench),
        "anomaly_recall.svg": build_anomaly_recall(ctx_bench),
        "guardrail_matrix.svg": build_guardrail_matrix(guardrail, scenario),
    }
    for name, svg in outputs.items():
        target = out_dir / name
        target.write_text(svg, encoding="utf-8")
        print(f"wrote {target.relative_to(REPO_ROOT)} ({len(svg.encode('utf-8'))} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
