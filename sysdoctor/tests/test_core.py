"""sysdoctor_core 与 sysprobe 封装的离线单元测试。"""

import json
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sysdoctor_core.bus import Bus
from sysdoctor_core.dag import run_dag, validate
from sysdoctor_core.llm import _extract_json, extract_think
from sysdoctor_core.schemas import Diagnosis, Finding, Plan
from tools.sysprobe import client

CAPS = frozenset({"cpu_mem", "disk", "network", "log"})


def test_plan_accepts_valid_input():
    plan = Plan.model_validate(
        {"subtasks": [{"id": "t_disk", "capability": "disk", "depends_on": []}]}
    )
    assert plan.subtasks[0].id == "t_disk"


@pytest.mark.parametrize(
    "payload",
    [
        {"subtasks": [{"id": "t", "capability": "kernel"}]},
        {"subtasks": []},
        {"subtasks": [{"id": "t", "capability": "disk"}] * 7},
    ],
)
def test_plan_rejects_invalid_input(payload):
    with pytest.raises(Exception):
        Plan.model_validate(payload)


def test_finding_requires_evidence():
    with pytest.raises(Exception):
        Finding(title="磁盘满了", severity="high", evidence=[])


def test_action_alias_roundtrip():
    diag = Diagnosis.model_validate(
        {
            "root_causes": [
                {"id": "rc1", "summary": "日志写满", "findings": ["t_disk#0"]}
            ],
            "actions": [{"cmd": "journalctl --vacuum-size=500M", "for": "rc1"}],
        }
    )
    assert diag.actions[0].for_ == "rc1"
    assert diag.model_dump(by_alias=True)["actions"][0]["for"] == "rc1"


def test_extract_json_from_fence():
    text = '好的：\n```json\n{"a": 1}\n```\n希望有帮助'
    assert json.loads(_extract_json(text)) == {"a": 1}


def test_extract_json_ignores_think_block():
    text = '<think>我该输出 {"fake": 1}</think>{"a": 2}'
    assert json.loads(_extract_json(text)) == {"a": 2}


def test_extract_think_handles_unclosed_tag():
    think, body = extract_think('<think>未闭合推理 {"a": 1}')
    assert "未闭合推理" in think
    assert body == ""


def test_bus_ask_and_reply(tmp_path):
    bus = Bus(str(tmp_path / "trace.jsonl"))
    bus.register("planner")
    bus.register("analyst")

    def worker():
        req = bus.recv("analyst", timeout=3)
        bus.put_result("t_disk", {"ok": True})
        bus.reply(req, {"task_id": "t_disk"})

    threading.Thread(target=worker, daemon=True).start()
    reply = bus.ask("planner", "analyst", "task", {"task_id": "t_disk"}, timeout=3)
    assert reply.kind == "task_reply"
    assert bus.get_result("t_disk") == {"ok": True}

    bus.close()
    lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) >= 2


def test_bus_ask_timeout(tmp_path):
    bus = Bus(str(tmp_path / "trace.jsonl"))
    bus.register("planner")
    bus.register("analyst")
    with pytest.raises(TimeoutError):
        bus.ask("planner", "analyst", "task", {}, timeout=0.2)
    assert bus.stats()["waiting"] == 0
    bus.close()


def test_bus_subscriber_receives_live_events_and_isolates_errors(tmp_path):
    seen = []

    def good(ev):
        seen.append(ev["ev"])

    def bad(ev):
        raise RuntimeError("subscriber boom")

    bus = Bus(str(tmp_path / "trace.jsonl"))
    bus.subscribe(bad)
    bus.subscribe(good)
    bus.log("run_start", mode="test")
    bus.unsubscribe(good)
    bus.log("run_end")
    bus.close()
    assert seen == ["run_start"]


def test_validate_detects_cycle():
    tasks = {
        "a": {"capability": "disk", "depends_on": ["b"]},
        "b": {"capability": "log", "depends_on": ["a"]},
    }
    assert validate(tasks, CAPS) != []


def test_validate_detects_unknown_capability_and_missing_dep():
    assert validate({"a": {"capability": "kernel", "depends_on": []}}, CAPS) != []
    assert validate({"a": {"capability": "disk", "depends_on": ["zzz"]}}, CAPS) != []
    assert validate({"a": {"capability": "disk", "depends_on": []}}, CAPS) == []


def test_run_dag_parallel_is_faster_than_serial():
    tasks = {
        f"t{i}": {"id": f"t{i}", "capability": cap, "depends_on": []}
        for i, cap in enumerate(["cpu_mem", "disk", "network", "log"])
    }

    def execute(task):
        time.sleep(0.2)
        return {"status": "ok"}

    started = time.time()
    state = run_dag(tasks, execute, max_parallel=4, known_caps=CAPS)
    elapsed = time.time() - started

    assert all(v == "done" for v in state.values())
    assert elapsed < 0.6, f"没有并行，耗时 {elapsed:.2f}s"


def test_run_dag_hard_dependency_skips_downstream():
    tasks = {
        "a": {"id": "a", "capability": "disk", "depends_on": []},
        "b": {"id": "b", "capability": "log", "depends_on": ["a"], "hard": True},
    }
    state = run_dag(
        tasks,
        lambda t: {"status": "failed"} if t["id"] == "a" else {"status": "ok"},
        max_parallel=2,
        known_caps=CAPS,
    )
    assert state == {"a": "failed", "b": "skipped"}


def test_client_replay(tmp_path, monkeypatch):
    (tmp_path / "disk.json").write_text(
        '{"items": [{"id": "disk:/var"}], "anomalies": ["disk:/var"]}', encoding="utf-8"
    )
    monkeypatch.setattr(client, "REPLAY", str(tmp_path))
    result = client.disk()
    assert result["anomalies"] == ["disk:/var"]


def test_client_rejects_bad_input():
    assert "error" in client.probe("nope")
    assert "error" in client.probe("disk", target="a b; rm -rf /")
    assert "error" in client.probe("disk", foo="1")


def test_client_missing_binary(monkeypatch):
    monkeypatch.setattr(client, "BIN", "/nonexistent/sysprobe")
    monkeypatch.setattr(client, "REPLAY", None)
    result = client.disk()
    assert "error" in result
