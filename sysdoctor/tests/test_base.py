"""base.py 离线测试：黑板顺序、异常隔离与证据白名单。"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sysdoctor_core.base import AnalystAgent, BaseAgent
from sysdoctor_core.bus import Bus, Msg
from sysdoctor_core.schemas import Finding, Findings


class _EchoAgent(BaseAgent):
    def __init__(self, bus: Bus, name: str, fn) -> None:
        super().__init__(name, bus)
        self.fn = fn

    def handle(self, msg: Msg) -> dict:
        return self.fn(msg)


class _FakeAnalyst(AnalystAgent):
    SUB = "disk"
    CAP = "disk"
    SYSTEM = "测试用提示词"

    def __init__(self, bus: Bus, findings: Findings) -> None:
        super().__init__("storage_analyst", bus)
        self._findings = findings

    def collect(self, msg: Msg) -> dict:
        return {
            "items": [{"id": "disk:/", "mount": "/", "use_pct": 3.1}],
            "anomalies": ["disk:/"],
        }

    def analyze(self, task: dict, data: dict) -> Findings:
        return self._findings


def _read_trace(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_board_is_written_before_reply(tmp_path):
    trace = str(tmp_path / "trace.jsonl")
    bus = Bus(trace)
    agent = _EchoAgent(bus, "echo", lambda m: {"status": "ok", "value": 1})

    agent.start()
    try:
        reply = bus.ask("tester", "echo", "task", {"task_id": "t1"}, timeout=5)
    finally:
        agent.stop()
        bus.close()

    assert reply.kind == "task_reply"
    assert reply.body == {"task_id": "t1", "status": "ok"}
    assert bus.get_result("t1") == {"status": "ok", "value": 1}

    events = _read_trace(trace)
    board_at = next(i for i, e in enumerate(events) if e["ev"] == "board_put")
    reply_at = next(
        i
        for i, e in enumerate(events)
        if e["ev"] == "msg" and e["kind"] == "task_reply"
    )
    assert board_at < reply_at


def test_exception_becomes_failed_and_agent_survives(tmp_path):
    bus = Bus(str(tmp_path / "trace.jsonl"))
    calls = {"n": 0}

    def flaky(msg: Msg) -> dict:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("故意失败")
        return {"status": "ok"}

    agent = _EchoAgent(bus, "flaky", flaky)
    agent.start()
    try:
        first = bus.ask("tester", "flaky", "task", {"task_id": "t1"}, timeout=5)
        second = bus.ask("tester", "flaky", "task", {"task_id": "t2"}, timeout=5)
    finally:
        agent.stop()
        bus.close()

    assert first.body["status"] == "failed"
    assert "故意失败" in bus.get_result("t1")["need"]
    assert second.body["status"] == "ok"
    assert bus.get_result("t2") == {"status": "ok"}


def test_fabricated_evidence_is_removed(tmp_path):
    findings = Findings(
        status="ok",
        findings=[
            Finding(
                title="根分区快满", severity="high", evidence=["disk:/", "disk:/data"]
            )
        ],
    )
    agent = _FakeAnalyst(Bus(str(tmp_path / "trace.jsonl")), findings)
    out = agent.handle(Msg("planner", "storage_analyst", "task", {"task_id": "t1"}))
    assert out["status"] == "ok"
    assert out["findings"][0]["evidence"] == ["disk:/"]


def test_all_evidence_fabricated_yields_ok_and_empty(tmp_path):
    findings = Findings(
        status="ok",
        findings=[
            Finding(title="不存在的问题", severity="high", evidence=["disk:/data"])
        ],
    )
    agent = _FakeAnalyst(Bus(str(tmp_path / "trace.jsonl")), findings)
    out = agent.handle(Msg("planner", "storage_analyst", "task", {"task_id": "t1"}))
    assert out["status"] == "ok"
    assert out["findings"] == []


def test_analyst_rejects_unknown_kind(tmp_path):
    agent = _FakeAnalyst(Bus(str(tmp_path / "trace.jsonl")), Findings(status="ok"))
    out = agent.handle(
        Msg("diagnoser", "storage_analyst", "supplement", {"question": "还有吗"})
    )
    assert out["status"] == "failed"
    assert "不支持的消息类型" in out["need"]


def test_empty_probe_arguments_are_not_forwarded(monkeypatch):
    from tools.sysprobe import client

    seen = {}

    def fake_probe(sub, /, **kwargs):
        seen["sub"] = sub
        seen["kwargs"] = kwargs
        return {"items": [], "anomalies": []}

    monkeypatch.setattr(client, "probe", fake_probe)
    agent = _FakeAnalyst(Bus(os.devnull), Findings(status="ok"))
    out = AnalystAgent.collect(
        agent, Msg("diagnoser", "storage_analyst", "ask", {"target": "", "since": ""})
    )
    assert out == {"items": [], "anomalies": []}
    assert seen == {"sub": "disk", "kwargs": {}}


def test_duplicate_evidence_findings_are_deduplicated(tmp_path):
    findings = Findings(
        status="ok",
        findings=[
            Finding(title="第一次", severity="high", evidence=["disk:/"]),
            Finding(title="重复", severity="high", evidence=["disk:/"]),
        ],
    )
    agent = _FakeAnalyst(Bus(str(tmp_path / "trace.jsonl")), findings)
    out = agent.handle(Msg("planner", "storage_analyst", "task", {"task_id": "t1"}))
    assert len(out["findings"]) == 1
    assert out["findings"][0]["evidence"] == ["disk:/"]
