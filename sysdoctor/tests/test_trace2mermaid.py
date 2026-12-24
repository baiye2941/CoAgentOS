"""trace2mermaid / trace2svg / trace_compare_svg 离线测试。"""

import json
import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sysdoctor_core import trace2mermaid as t2m


def _events() -> list[dict]:
    return [
        {"ts": 1000.0, "ev": "agent_start", "name": "planner"},
        {"ts": 1001.0, "ev": "agent_start", "name": "storage_analyst"},
        {
            "ts": 1002.0,
            "ev": "msg",
            "id": 1,
            "frm": "planner",
            "to": "storage_analyst",
            "kind": "task",
            "reply_to": None,
        },
        {"ts": 1003.0, "ev": "task_start", "id": 1, "frm": "planner", "kind": "task"},
        {"ts": 1005.0, "ev": "board_put", "task_id": "t1"},
        {
            "ts": 1103.0,
            "ev": "msg",
            "id": 2,
            "frm": "storage_analyst",
            "to": "planner",
            "kind": "task_reply",
            "reply_to": 1,
        },
        {"ts": 1103.5, "ev": "task_end", "id": 1, "status": "ok"},
        {
            "ts": 1104.0,
            "ev": "evidence_dropped",
            "name": "storage_analyst",
            "findings_dropped": 1,
            "evidence_dropped": 2,
        },
    ]


def test_sequence_uses_solid_for_request_and_dashed_for_reply():
    text = t2m.sequence(_events())
    assert "sequenceDiagram" in text
    assert "participant planner" in text
    assert "planner->>storage_analyst: task" in text
    assert "storage_analyst-->>planner: task_reply" in text


def test_sequence_renders_evidence_dropped_as_note():
    text = t2m.sequence(_events())
    assert "Note over storage_analyst" in text
    assert "剔除证据 2 条" in text


def test_sequence_hides_internal_stop_message():
    events = _events() + [
        {
            "ts": 1105.0,
            "ev": "msg",
            "id": 3,
            "frm": "storage_analyst",
            "to": "storage_analyst",
            "kind": "__stop__",
            "reply_to": None,
        },
    ]
    text = t2m.sequence(events)
    assert "__stop__" not in text
    assert "task_reply" in text


def test_sequence_respects_limit():
    text = t2m.sequence(_events(), limit=1)
    assert text.count("-->>") + text.count("->>") == 1
    assert "已达 1 条上限" in text


def test_gantt_groups_by_agent_that_did_the_work():
    text = t2m.gantt(_events())
    assert "section storage_analyst" in text
    assert "section planner" not in text
    assert "t1, 3000, 100500ms" in text


def test_gantt_marks_unfinished_task():
    text = t2m.gantt(_events()[:5])
    assert "未结束" in text
    assert "t1, 3000, 2000ms" in text


def test_render_file_writes_both_diagrams(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in _events()),
        encoding="utf-8",
    )
    out = tmp_path / "trace.md"
    text = t2m.render_file(str(trace), str(out))
    assert "sequenceDiagram" in text
    assert "gantt" in text
    assert out.read_text(encoding="utf-8") == text


def test_render_ignores_older_runs_in_appended_trace():
    old = [
        {"ts": 1.0, "ev": "run_start"},
        {
            "ts": 1.1,
            "ev": "msg",
            "id": 1,
            "frm": "user",
            "to": "old_planner",
            "kind": "job",
            "reply_to": None,
        },
        {
            "ts": 1.2,
            "ev": "msg",
            "id": 2,
            "frm": "old_planner",
            "to": "user",
            "kind": "job_reply",
            "reply_to": 1,
        },
        {"ts": 1.3, "ev": "run_end"},
    ]
    new = [
        {"ts": 2.0, "ev": "run_start"},
        {
            "ts": 2.1,
            "ev": "msg",
            "id": 3,
            "frm": "user",
            "to": "planner",
            "kind": "job",
            "reply_to": None,
        },
        {
            "ts": 2.2,
            "ev": "msg",
            "id": 4,
            "frm": "planner",
            "to": "user",
            "kind": "job_reply",
            "reply_to": 3,
        },
        {"ts": 2.3, "ev": "run_end"},
    ]
    text = t2m.render(old + new)
    assert "old_planner" not in text
    assert "user->>planner: job" in text


def test_trace2svg_and_compare_ignore_older_runs():
    from sysdoctor_core.trace2svg import render as render_svg
    from sysdoctor_core.trace_compare_svg import render as render_compare

    old_run = [
        {"ts": 0.0, "ev": "run_start"},
        {"ts": 0.1, "ev": "task_start", "task": "t_resource", "deps": []},
        {"ts": 0.9, "ev": "task_end", "task": "t_resource", "state": "done"},
        {"ts": 1.0, "ev": "run_end"},
    ]
    new_run = [
        {"ts": 2.0, "ev": "run_start"},
        {"ts": 2.1, "ev": "task_start", "task": "t_disk", "deps": []},
        {"ts": 2.9, "ev": "task_end", "task": "t_disk", "state": "done"},
        {"ts": 3.0, "ev": "run_end"},
    ]
    single = render_svg(old_run + new_run)
    assert "Disk" in single
    assert "Resource" not in single

    compare = render_compare(old_run + new_run, old_run + new_run)
    ET.fromstring(compare)
    assert "Disk" in compare
    assert "Resource" not in compare


def test_trace2svg_renders_parallel_gantt(tmp_path):
    from sysdoctor_core.trace2svg import render

    events = [
        {"ev": "task_start", "task": "t_resource", "ts": 10.0},
        {"ev": "task_start", "task": "t_disk", "ts": 10.1},
        {"ev": "task_end", "task": "t_resource", "ts": 11.0},
        {"ev": "task_end", "task": "t_disk", "ts": 11.1},
    ]
    svg = render(events)
    assert svg.startswith("<svg")
    ET.fromstring(svg)
    assert "Resource" in svg
    assert "Disk" in svg
    assert "peak parallelism 2" in svg


def test_trace_compare_svg_renders_shared_axis_panels():
    from sysdoctor_core.trace_compare_svg import render

    serial = [
        {"ev": "task_start", "task": "t_resource", "ts": 0.0},
        {"ev": "task_end", "task": "t_resource", "ts": 1.0},
        {"ev": "task_start", "task": "t_disk", "ts": 1.0},
        {"ev": "task_end", "task": "t_disk", "ts": 2.0},
    ]
    parallel = [
        {"ev": "task_start", "task": "t_resource", "ts": 0.0},
        {"ev": "task_start", "task": "t_disk", "ts": 0.1},
        {"ev": "task_end", "task": "t_resource", "ts": 1.0},
        {"ev": "task_end", "task": "t_disk", "ts": 1.1},
    ]
    svg = render(serial, parallel, summary="serial 2.00 s · parallel 1.10 s")
    ET.fromstring(svg)
    assert "Serial execution" in svg
    assert "Parallel execution" in svg
    assert "parallel finish" in svg
    assert "serial 2.00 s" in svg
    assert svg.count("Resource") == 2
