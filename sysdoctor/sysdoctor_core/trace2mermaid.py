"""trace.jsonl → Mermaid 时序图与甘特图渲染器。"""

import argparse
import json
from collections import defaultdict

from sysdoctor_core.trace_eval import select_run

_TASK_PREFIX = "t"
DEFAULT_LIMIT = 500
_INTERNAL_KINDS = frozenset({"__stop__"})


def _safe(text: str) -> str:
    return str(text).replace("\n", " ").replace(";", "，").strip()


def load(path: str) -> list[dict]:
    """容错读取 JSONL trace（单行损坏跳过，不丢弃整份文件）。"""
    events: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def sequence(events: list[dict], *, limit: int = DEFAULT_LIMIT) -> str:
    """生成 Mermaid sequenceDiagram；请求实线 ->>，回复虚线 -->>。"""
    names = sorted(
        {
            event[key]
            for event in events
            for key in ("frm", "to", "name")
            if isinstance(event.get(key), str)
        }
    )
    lines = ["sequenceDiagram", "    autonumber"]
    lines += [f"    participant {name}" for name in names]

    drawn = 0
    for event in events:
        kind = event.get("ev")
        if kind == "msg":
            if drawn >= limit:
                continue
            msg_kind = str(event.get("kind", "?"))
            if msg_kind in _INTERNAL_KINDS:
                continue
            sender = event.get("frm")
            receiver = event.get("to")
            if not sender or not receiver:
                continue
            arrow = "-->>" if msg_kind.endswith("_reply") else "->>"
            lines.append(f"    {sender}{arrow}{receiver}: {_safe(msg_kind)}")
            drawn += 1
        elif kind == "evidence_dropped":
            findings = event.get("findings_dropped", 0)
            evidence = event.get("evidence_dropped", 0)
            lines.append(
                f"    Note over {_safe(event.get('name', '?'))}: 剔除证据 {evidence} 条/结论 {findings} 条"
            )

    if drawn > 0 and drawn == limit:
        lines.append(
            f"    Note over {names[0] if names else '?'}: 已达 {limit} 条上限，后续消息未绘制"
        )
    return "\n".join(lines)


def _owners(events: list[dict]) -> dict[int, str]:
    owners: dict[int, str] = {}
    for event in events:
        if event.get("ev") == "msg" and event.get("kind") == "task":
            msg_id = event.get("id")
            if isinstance(msg_id, int):
                owners[msg_id] = str(event.get("to", "unknown"))
    return owners


def gantt(events: list[dict], *, title: str = "SysDoctor 任务时间线") -> str:
    """按接收方 agent 生成 Mermaid 甘特图（相对首事件毫秒数）。"""
    if not events:
        return "gantt\n    title 无事件\n    dateFormat x\n    axisFormat %s\n    %% trace 为空"

    start_base = min(event.get("ts", 0.0) for event in events)
    last_ts = max(event.get("ts", 0.0) for event in events)
    owners = _owners(events)
    spans: dict[int, list] = {}

    for event in events:
        name = event.get("ev")
        msg_id = event.get("id")
        if name == "task_start" and isinstance(msg_id, int):
            spans.setdefault(msg_id, [event.get("ts", start_base), None])
        elif name == "task_end" and isinstance(msg_id, int) and msg_id in spans:
            spans[msg_id][1] = event.get("ts", last_ts)

    if not spans:
        return f"gantt\n    title {_safe(title)}\n    dateFormat x\n    axisFormat %s\n    %% 无任务事件"

    by_agent: dict[str, list[tuple[int, list]]] = defaultdict(list)
    for msg_id, span in spans.items():
        by_agent[owners.get(msg_id, "unknown")].append((msg_id, span))

    lines = [
        "gantt",
        f"    title {_safe(title)}",
        "    dateFormat x",
        "    axisFormat %s",
    ]
    for agent in sorted(by_agent):
        lines.append(f"    section {_safe(agent)}")
        for msg_id, (began, ended) in by_agent[agent]:
            unfinished = ended is None
            end_ts = last_ts if unfinished else ended
            start_ms = max(0, round((began - start_base) * 1000))
            duration_ms = max(1, round((end_ts - began) * 1000))
            label = f"任务 #{msg_id}" + ("（未结束）" if unfinished else "")
            lines.append(
                f"    {label} :{_TASK_PREFIX}{msg_id}, {start_ms}, {duration_ms}ms"
            )
    return "\n".join(lines)


def render(
    events: list[dict],
    *,
    title: str = "SysDoctor 任务时间线",
    limit: int = DEFAULT_LIMIT,
) -> str:
    events = select_run(events)
    return (
        "# trace 可视化\n\n"
        "## 时序图（谁和谁说了什么）\n\n"
        f"```mermaid\n{sequence(events, limit=limit)}\n```\n\n"
        "## 甘特图（谁在哪段时间忙着）\n\n"
        f"```mermaid\n{gantt(events, title=title)}\n```\n"
    )


def render_file(
    trace_path: str,
    out_path: str | None = None,
    *,
    title: str = "SysDoctor 任务时间线",
    limit: int = DEFAULT_LIMIT,
) -> str:
    text = render(load(trace_path), title=title, limit=limit)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="把 trace.jsonl 画成 Mermaid 时序图与甘特图"
    )
    parser.add_argument("trace", help="trace.jsonl 路径")
    parser.add_argument("-o", "--out", help="输出 .md 路径；省略则打印到屏幕")
    parser.add_argument("--title", default="SysDoctor 任务时间线", help="甘特图标题")
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"时序图消息上限（默认 {DEFAULT_LIMIT}）",
    )
    args = parser.parse_args(argv)
    text = render_file(args.trace, args.out, title=args.title, limit=args.limit)
    if not args.out:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
