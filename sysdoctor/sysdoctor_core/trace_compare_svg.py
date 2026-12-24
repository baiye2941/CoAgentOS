"""把串行/并行两条 trace 渲染成一张可横向比较的执行时间线 SVG。"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path

from sysdoctor_core.trace2mermaid import load
from sysdoctor_core.trace2svg import LABELS, PALETTE, intervals
from sysdoctor_core.trace_eval import select_run

WIDTH = 1120
LEFT = 158
RIGHT = 78
HEADER = 104
ROW_H = 25
PANEL_PAD = 24
PANEL_GAP = 34
FOOTER = 72
TEXT = "#1F2937"
MUTED = "#667085"
GRID = "#D7DCE3"
ROW_ALT = "#F7F8FA"
WAVE = "#EAF1F8"
TASK_ORDER = (
    "t_resource",
    "t_disk",
    "t_network",
    "t_log",
    "t_diag",
    "t_review",
    "t_report",
)
ANALYSIS = {"t_resource", "t_disk", "t_network", "t_log"}


def normalize(rows: list[tuple[str, float, float]]) -> dict[str, tuple[float, float]]:
    """把绝对时间戳改成相对毫秒，方便串/并行共用一条时间轴。"""
    if not rows:
        return {}
    start = min(begin for _, begin, _ in rows)
    return {
        task: ((begin - start) * 1000, (end - start) * 1000)
        for task, begin, end in rows
    }


def render(
    serial_events: list[dict],
    parallel_events: list[dict],
    *,
    title: str = "Serial vs parallel multi-agent execution",
    subtitle: str = "DAG task intervals on the same Linux evidence replay",
    summary: str = "",
) -> str:
    """渲染共享时间轴的双面板图；上方面板是串行，下方是并行。

    两条 trace 都只取最后一次完整运行：追加文件里的历史轮次不能混入对比。
    """
    serial = normalize(intervals(select_run(serial_events)))
    parallel = normalize(intervals(select_run(parallel_events)))
    tasks = [task for task in TASK_ORDER if task in serial or task in parallel]
    if not serial or not parallel or not tasks:
        raise ValueError("串行/并行 trace 都必须包含完整 DAG 任务区间")

    serial_total = max(end for _, end in serial.values())
    parallel_total = max(end for _, end in parallel.values())
    xmax = max(serial_total, parallel_total, 1.0)
    raw_step = xmax / 5
    magnitude = 10 ** int(math.floor(math.log10(raw_step)))
    nice_step = next(
        multiple * magnitude
        for multiple in (1, 2, 2.5, 5, 10)
        if multiple * magnitude >= raw_step
    )
    axis_max = nice_step * int(math.ceil(xmax / nice_step))
    ticks = [step * nice_step for step in range(round(axis_max / nice_step) + 1)]
    plot_w = WIDTH - LEFT - RIGHT
    panel_h = len(tasks) * ROW_H + PANEL_PAD
    height = HEADER + panel_h * 2 + PANEL_GAP + FOOTER
    scale = plot_w / axis_max

    def x(ms: float) -> float:
        return LEFT + ms * scale

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{escape(title)}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="48" y="32" font-family="Arial, Helvetica, sans-serif" font-size="21" font-weight="600" fill="{TEXT}">{escape(title)}</text>',
        f'<text x="48" y="55" font-family="Arial, Helvetica, sans-serif" font-size="12.5" fill="{MUTED}">{escape(subtitle)}</text>',
    ]

    # 图例只解释阶段颜色，不重复任务名；分析波次共享同一蓝色是因为它们属于同一阶段。
    legend = [
        ("Analysis", PALETTE["t_resource"]),
        ("Diagnosis", PALETTE["t_diag"]),
        ("Review", PALETTE["t_review"]),
        ("Report", PALETTE["t_report"]),
    ]
    lx = WIDTH - 392
    for label, color in legend:
        parts.extend(
            [
                f'<rect x="{lx}" y="22" width="10" height="10" rx="2" fill="{color}"/>',
                f'<text x="{lx + 15}" y="31" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{MUTED}">{label}</text>',
            ]
        )
        lx += 92 if label != "Diagnosis" else 98

    # 共享网格先画，两个面板都沿同一条时间轴读数。
    grid_top = HEADER - 8
    grid_bottom = HEADER + panel_h * 2 + PANEL_GAP - 8
    for tick in ticks:
        gx = LEFT + tick * scale
        parts.extend(
            [
                f'<line x1="{gx:.1f}" y1="{grid_top}" x2="{gx:.1f}" y2="{grid_bottom}" stroke="{GRID}" stroke-width="1"/>',
                f'<text x="{gx:.1f}" y="{grid_bottom + 24}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{MUTED}">{tick:.0f}</text>',
            ]
        )

    # 并行完成线穿过两个面板：串行面板中可以直接看到“此时并行已结束”。
    px = x(parallel_total)
    parts.extend(
        [
            f'<line x1="{px:.1f}" y1="{grid_top}" x2="{px:.1f}" y2="{grid_bottom}" stroke="#344054" stroke-width="1.2" stroke-dasharray="5 4"/>',
            f'<text x="{px - 5:.1f}" y="{grid_top + 12}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="#344054">parallel finish</text>',
        ]
    )

    def panel(
        rows: dict[str, tuple[float, float]],
        y0: int,
        label: str,
        total: float,
        *,
        mark_wave: bool,
    ) -> None:
        parts.append(
            f'<text x="48" y="{y0 + 15}" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="600" fill="{TEXT}">{escape(label)}</text>'
        )
        parts.append(
            f'<text x="{WIDTH - RIGHT}" y="{y0 + 15}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{MUTED}">{total:.0f} ms</text>'
        )
        body_y = y0 + PANEL_PAD
        for index, task in enumerate(tasks):
            y = body_y + index * ROW_H
            if index % 2 == 0:
                parts.append(
                    f'<rect x="42" y="{y}" width="{WIDTH - 84}" height="{ROW_H}" fill="{ROW_ALT}"/>'
                )
            parts.append(
                f'<text x="{LEFT - 14}" y="{y + 17}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="11.5" fill="{TEXT}">{escape(LABELS.get(task, task))}</text>'
            )
        if mark_wave:
            wave_tasks = [
                task for task in TASK_ORDER if task in ANALYSIS and task in rows
            ]
            if wave_tasks:
                wave_rows = [rows[task] for task in wave_tasks]
                wave_start = min(begin for begin, _ in wave_rows)
                wave_end = max(end for _, end in wave_rows)
                indexes = [tasks.index(task) for task in wave_tasks]
                wave_top = body_y + min(indexes) * ROW_H + 1
                wave_height = (max(indexes) - min(indexes) + 1) * ROW_H - 2
                parts.append(
                    f'<rect x="{x(wave_start):.1f}" y="{wave_top}" width="{max((wave_end - wave_start) * scale, 2):.1f}" height="{wave_height}" rx="4" fill="{WAVE}"/>'
                )
        for index, task in enumerate(tasks):
            if task not in rows:
                continue
            y = body_y + index * ROW_H
            begin, end = rows[task]
            width = max((end - begin) * scale, 2.0)
            parts.append(
                f'<rect x="{x(begin):.1f}" y="{y + 5}" width="{width:.1f}" height="15" rx="2" fill="{PALETTE.get(task, "#6B7280")}"/>'
            )

    panel(serial, HEADER, "Serial execution", serial_total, mark_wave=False)
    panel(
        parallel,
        HEADER + panel_h + PANEL_GAP,
        "Parallel execution",
        parallel_total,
        mark_wave=True,
    )

    axis_y = grid_bottom + 44
    parts.append(
        f'<text x="{LEFT + plot_w / 2:.1f}" y="{axis_y}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{MUTED}">Time since first task start (ms)</text>'
    )
    if summary:
        parts.append(
            f'<text x="48" y="{height - 24}" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{TEXT}">{escape(summary)}</text>'
        )
    parts.append(
        f'<text x="{WIDTH - RIGHT}" y="{height - 24}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{MUTED}">Source: trace.jsonl task intervals</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_file(
    serial_trace: str | Path,
    parallel_trace: str | Path,
    out_path: str | Path,
    *,
    title: str = "Serial vs parallel multi-agent execution",
    subtitle: str = "DAG task intervals on the same Linux evidence replay",
    summary: str = "",
) -> str:
    """读取两条 trace 并写比较 SVG；返回输出路径。"""
    text = render(
        load(str(serial_trace)),
        load(str(parallel_trace)),
        title=title,
        subtitle=subtitle,
        summary=summary,
    )
    Path(out_path).write_text(text, encoding="utf-8")
    return str(out_path)
