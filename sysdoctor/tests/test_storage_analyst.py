"""StorageAnalyst 离线单元测试。"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.storage_analyst.entry import StorageAnalyst
from sysdoctor_core import base
from sysdoctor_core.bus import Msg
from sysdoctor_core.schemas import Findings, SeverityReport
from tools.sysprobe import client

_HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(_HERE, "fixtures", "sysprobe")
AGENT_DIR = os.path.join(os.path.dirname(_HERE), "agents", "storage_analyst")


def _task(task_id: str = "t_disk") -> Msg:
    return Msg(
        "planner",
        "storage_analyst",
        "task",
        {"task_id": task_id, "focus": "重点看 /var"},
    )


def test_config_declares_entry_and_capability():
    with open(os.path.join(AGENT_DIR, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    assert cfg["name"] == "storage_analyst"
    assert cfg["build"]["entry"] == "entry.py"
    assert cfg["build"]["class"] == "StorageAnalyst"
    assert cfg["capabilities"] == ["disk"]


def test_agent_can_be_built_with_name_only():
    agent = StorageAnalyst("storage_analyst")
    assert agent.name == "storage_analyst"
    assert agent.SUB == "disk"
    assert agent.CAP == "disk"
    assert "/var" in agent.SYSTEM or "磁盘" in agent.SYSTEM


def test_model_only_scores_severity_and_code_expands_evidence(monkeypatch):
    monkeypatch.setattr(client, "REPLAY", FIXTURES)
    monkeypatch.setattr(
        base,
        "chat_json",
        lambda *args, **kwargs: SeverityReport(severities=["high", "medium"]),
    )
    out = StorageAnalyst("storage_analyst").handle(_task())
    assert out["status"] == "ok"
    assert [item["evidence"] for item in out["findings"]] == [
        ["disk:/var"],
        ["disk:/boot"],
    ]
    assert [item["severity"] for item in out["findings"]] == ["high", "medium"]
    assert out["findings"][0]["title"] == "/var 空间使用率异常"


def test_model_input_only_contains_anomaly_items(monkeypatch):
    monkeypatch.setattr(client, "REPLAY", FIXTURES)
    seen = {}

    def fake_chat_json(agent, system, user, *args, **kwargs):
        seen["user"] = user
        return SeverityReport(severities=["high", "medium"])

    monkeypatch.setattr(base, "chat_json", fake_chat_json)
    out = StorageAnalyst("storage_analyst").handle(_task())
    assert out["status"] == "ok"
    assert "disk:/var" in seen["user"]
    assert "disk:/boot" in seen["user"]
    assert 'disk:/"' not in seen["user"]
    assert "已省略 1 条非异常 items" in seen["user"]
    assert "severities 必须恰好 2 项" in seen["user"]


def test_probe_error_does_not_call_model(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "REPLAY", str(tmp_path))
    called = {"n": 0}

    def spy(*args, **kwargs):
        called["n"] += 1
        return Findings(status="ok")

    monkeypatch.setattr(base, "chat_json", spy)
    out = StorageAnalyst("storage_analyst").handle(_task())
    assert out["status"] == "failed"
    assert out["findings"] == []
    assert "error" in out["need"].lower() or "找不到" in out["need"]
    assert called["n"] == 0


def test_run_wraps_task_input_as_task_message(monkeypatch):
    monkeypatch.setattr(client, "REPLAY", FIXTURES)
    monkeypatch.setattr(
        base,
        "chat_json",
        lambda *args, **kwargs: SeverityReport(severities=["medium", "high"]),
    )
    out = StorageAnalyst("storage_analyst").run("看看磁盘")
    assert out["status"] == "ok"
    assert out["findings"][0]["evidence"] == ["disk:/var"]


def test_many_anomalies_are_bounded_and_marked(monkeypatch):
    ids = [f"log:t{index}" for index in range(1, 11)]
    data = {
        "anomalies": ids,
        "items": [
            {"id": eid, "count": 30, "unit": "demo-svc", "entities": []} for eid in ids
        ],
    }
    monkeypatch.setattr(client, "probe", lambda *args, **kwargs: data)
    seen = {}

    def fake_chat_json(agent, system, user, *args, **kwargs):
        seen["user"] = user
        return SeverityReport(severities=["medium"] * 8)

    monkeypatch.setattr(base, "chat_json", fake_chat_json)
    out = StorageAnalyst("storage_analyst").handle(_task())
    assert out["status"] == "ok"
    assert len(out["findings"]) == 8
    assert out["omitted_anomalies"] == ["log:t9", "log:t10"]
    assert "log:t8" in seen["user"]
    assert "log:t9" not in seen["user"]
    assert "另有 2 条 anomalies 未送入本次定级" in seen["user"]
