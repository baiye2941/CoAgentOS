"""4 个领域 Analyst 的一致性离线测试。"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.log_analyst.entry import LogAnalyst
from agents.network_analyst.entry import NetworkAnalyst
from agents.resource_analyst.entry import ResourceAnalyst
from agents.storage_analyst.entry import StorageAnalyst
from sysdoctor_core import base, prompts
from sysdoctor_core.bus import Msg
from sysdoctor_core.schemas import Answer, SeverityReport
from tools.sysprobe import client

_HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(_HERE, "fixtures", "sysprobe")
AGENTS_ROOT = os.path.join(os.path.dirname(_HERE), "agents")

CASES = [
    ("storage_analyst", StorageAnalyst, "disk", "disk", "storage", "disk:/var"),
    (
        "resource_analyst",
        ResourceAnalyst,
        "resource",
        "cpu_mem",
        "resource",
        "proc:4242",
    ),
    ("network_analyst", NetworkAnalyst, "net", "network", "network", "tcp:states"),
    ("log_analyst", LogAnalyst, "log", "log", "log", "log:t1"),
]


def _task(agent_name: str, cap: str) -> Msg:
    return Msg(
        "planner", agent_name, "task", {"task_id": f"t_{cap}", "focus": "一致性测试"}
    )


@pytest.mark.parametrize(
    "agent_name,cls,sub,cap,prompt_name,valid_id", CASES, ids=[c[0] for c in CASES]
)
def test_agent_package_matches_class(agent_name, cls, sub, cap, prompt_name, valid_id):
    _ = valid_id
    package_dir = os.path.join(AGENTS_ROOT, agent_name)
    with open(os.path.join(package_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)

    assert cfg["name"] == agent_name
    assert cfg["build"] == {
        "entry": "entry.py",
        "module": cls.__name__,
        "class": cls.__name__,
    }
    assert cfg["capabilities"] == [cap]

    agent = cls(agent_name)
    assert agent.SUB == sub
    assert agent.CAP == cap
    assert agent.SYSTEM
    assert prompt_name in prompts.names()


@pytest.mark.parametrize(
    "agent_name,cls,sub,cap,prompt_name,valid_id", CASES, ids=[c[0] for c in CASES]
)
def test_analyst_pipeline_reuses_base_and_filters_evidence(
    agent_name, cls, sub, cap, prompt_name, valid_id, monkeypatch
):
    _ = prompt_name
    monkeypatch.setattr(client, "REPLAY", FIXTURES)
    data = client.probe(sub)
    count = len(data.get("anomalies") or [])
    monkeypatch.setattr(
        base,
        "chat_json",
        lambda *args, **kwargs: SeverityReport(severities=["high"] * count),
    )

    out = cls(agent_name).handle(_task(agent_name, cap))
    assert out["status"] == "ok"
    assert len(out["findings"]) == count
    assert [item["evidence"] for item in out["findings"]] == [
        [eid] for eid in data["anomalies"]
    ]
    assert any(item["evidence"] == [valid_id] for item in out["findings"])


def test_log_analyst_answer_filters_invented_evidence(monkeypatch):
    monkeypatch.setattr(client, "REPLAY", FIXTURES)

    def fake_chat_json(*args, **kwargs):
        return Answer(
            answer="错误主要来自 demo-svc 写文件失败。", evidence=["log:t1", "log:t999"]
        )

    monkeypatch.setattr(base, "chat_json", fake_chat_json)
    msg = Msg(
        "diagnoser",
        "log_analyst",
        "ask",
        {"question": "错误主要来自哪里？", "since": "2h"},
    )
    out = LogAnalyst("log_analyst").handle(msg)
    assert out["answer"] == "错误主要来自 demo-svc 写文件失败。"
    assert out["evidence"] == ["log:t1"]
