"""把 DAG task_start/task_end 直接渲染成离线 SVG 甘特图。

Mermaid 适合贴进支持它的 Markdown；SVG 不依赖渲染插件，打包、打印或放进演示视频
都能打开。这里只画 DAG 任务条，不画消息时序：并行证据最重要的是时间重叠。
"""

from __future__ import annotations

from html import escape
from pathlib import Path

from sysdoctor_core.trace_eval import select_run

WIDTH = 1040
LEFT = 150
RIGHT = 96
TOP = 88
ROW_H = 32
BOTTOM = 68

# Okabe–Ito 色盲友好调色板的低饱和变体：分析/诊断/审查/报告四类语义清晰，
# 不依赖红绿对比，也不会像高饱和纯色那样显得像临时截图。
PALETTE = {
    "t_resource": "#4C78A8",
    "t_disk": "#4C78A8",
    "t_network": "#4C78A8",
    "t_log": "#4C78A8",
    "t_diag": "#7A5195",
    "t_review": "#E69F00",
    "t_report": "#59A14F",
}
TEXT = "#1F2937"
LABELS = {
    "t_resource": "Resource",
    "t_disk": "Disk",
    "t_network": "Network",
    "t_log": "Logs",
    "t_diag": "Diagnosis",
    "t_review": "Review",
    "t_report": "Report",
}
MUTED = "#667085"
GRID = "#D7DCE3"
ROW_ALT = "#F7F8FA"


def intervals(events: list[dict]) -> list[tuple[str, float, float]]:
    """提取完整 DAG 任务区间；缺 start/end 的任务不画，避免虚构时长。"""
    starts: dict[str, float] = {}
    ends: dict[str, float] = {}
    order: list[str] = []
    for event in events:
        task = event.get("task")
        if not task:
            continue
        if event.get("ev") == "task_start":
            starts[task] = float(event["ts"])
            if task not in order:
                order.append(task)
        elif event.get("ev") == "task_end":
            ends[task] = float(event["ts"])
    return [
        (task, starts[task], ends[task])
        for task in order
        if task in starts and task in ends
    ]


def render(events: list[dict], *, title: str = "SysDoctor parallel timeline") -> str:
    """把 trace events 渲染成 SVG 字符串。时间轴单位固定为毫秒。

    只画最后一次完整运行：追加模式写出的 trace 可能含历史轮次，
    旧任务的 start/end 不能混进本轮的并行区间。
    """
    rows = intervals(select_run(events))
    if not rows:
        raise ValueError("trace 中没有完整 DAG task_start/task_end 区间")

    start = min(row[1] for row in rows)
    end = max(row[2] for row in rows)
    span = max(end - start, 1e-9)
    width = WIDTH
    plot_w = width - LEFT - RIGHT
    height = TOP + len(rows) * ROW_H + BOTTOM
    peak = _peak(rows)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="48" y="31" font-family="Arial, Helvetica, sans-serif" font-size="20" font-weight="600" fill="{TEXT}">{escape(title)}</text>',
        f'<text x="48" y="53" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{MUTED}">Task execution intervals · peak parallelism {peak}</text>',
    ]

    # 先铺交替行底色，再画网格和任务条；顺序反过来时网格会被底色遮住。
    for index in range(len(rows)):
        if index % 2 == 0:
            y = TOP + index * ROW_H
            parts.append(
                f'<rect x="42" y="{y}" width="{width - 84}" height="{ROW_H}" fill="{ROW_ALT}"/>'
            )

    axis_top = TOP - 10
    axis_bottom = height - BOTTOM + 8
    # 五条竖向网格线：足以估计时间比例，又不会把图切成工程草表。
    for index in range(5):
        ratio = index / 4
        x = LEFT + plot_w * ratio
        ms = span * ratio * 1000
        parts.extend(
            [
                f'<line x1="{x:.1f}" y1="{axis_top}" x2="{x:.1f}" y2="{axis_bottom}" stroke="{GRID}" stroke-width="1"/>',
                f'<text x="{x:.1f}" y="{height - 33}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{MUTED}">{ms:.0f}</text>',
            ]
        )

    for index, (task, begin, finish) in enumerate(rows):
        y = TOP + index * ROW_H
        x = LEFT + (begin - start) / span * plot_w
        w = max(
            (finish - begin) / span * plot_w, 2.0
        )  # 太短的任务也要保留可见性，2px 不用于计时
        color = PALETTE.get(task, "#6B7280")
        duration = (finish - begin) * 1000
        label = LABELS.get(task, task)
        parts.extend(
            [
                f'<text x="{LEFT - 14}" y="{y + 20}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{TEXT}">{escape(label)}</text>',
                f'<rect x="{x:.1f}" y="{y + 7}" width="{w:.1f}" height="17" rx="2.5" fill="{color}"/>',
                f'<text x="{width - 24}" y="{y + 20}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{MUTED}">{duration:.0f} ms</text>',
            ]
        )

    parts.extend(
        [
            f'<text x="{LEFT + plot_w / 2:.1f}" y="{height - 10}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{MUTED}">Time since first task start (ms)</text>',
            f'<text x="{width - 24}" y="31" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{MUTED}">total {span * 1000:.0f} ms</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def _peak(rows: list[tuple[str, float, float]]) -> int:
    """扫描任务区间重叠数；只用于图上标注，和 trace_eval 的口径同源。"""
    points = [(begin, 1) for _, begin, _ in rows] + [(end, -1) for _, _, end in rows]
    current = peak = 0
    # 同一时刻先扣结束再加开始，避免首尾相接被误算成重叠。
    for _, delta in sorted(points, key=lambda item: (item[0], item[1])):
        current += delta
        peak = max(peak, current)
    return peak


def render_file(
    trace_path: str | Path,
    out_path: str | Path,
    *,
    title: str = "SysDoctor parallel timeline",
) -> str:
    """读取 trace.jsonl 并写 SVG；返回输出路径，便于评测脚本记录。"""
    from sysdoctor_core.trace2mermaid import load

    text = render(load(str(trace_path)), title=title)
    Path(out_path).write_text(text, encoding="utf-8")
    return str(out_path)
