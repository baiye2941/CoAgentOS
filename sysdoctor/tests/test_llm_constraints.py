"""LLM 输出约束的离线自检。"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sysdoctor_core import llm
from sysdoctor_core.schemas import Finding, Findings


def test_model_schema_forbids_extra_fields():
    """模型多写契约外字段时必须失败，不能被 pydantic 静默吞掉。"""
    with pytest.raises(Exception):
        Finding.model_validate(
            {
                "title": "磁盘满",
                "severity": "high",
                "evidence": ["disk:/var"],
                "made_up_probe_result": {"use_pct": 99},
            }
        )


def test_chat_json_injects_schema_template_without_strict_guidance(monkeypatch):
    """默认用提示词字段模板保证速度，同时不把缓慢的 guided decoding 打开。"""
    seen = {}

    def fake_post(agent, query, timeout):
        seen["response_format"] = query.response_format
        seen["system"] = query.messages[0]["content"]
        return '{"status":"ok","findings":[]}'

    monkeypatch.setattr(llm, "_post", fake_post)
    out = llm.chat_json("tester", "system", "user", Findings)

    assert out.status == "ok"
    assert seen["response_format"] is None
    assert '"status"' in seen["system"]
    assert '"findings"' in seen["system"]


def test_chat_json_retries_when_semantic_check_rejects_output(monkeypatch):
    """数组长度等跨输入约束也进入同一轮重试，不再由外层叠加第二轮调用。"""
    outputs = iter(
        [
            '{"status":"ok","findings":[{"title":"a","severity":"high","evidence":["disk:/"]}]}',
            '{"status":"ok","findings":[]}',
        ]
    )
    calls = []

    def fake_post(agent, query, timeout):
        calls.append(query)
        return next(outputs)

    monkeypatch.setattr(llm, "_post", fake_post)

    def no_findings(parsed):
        return "findings 必须为空" if parsed.findings else None

    out = llm.chat_json(
        "tester", "system", "user", Findings, retries=1, check=no_findings
    )

    assert out.findings == []
    assert len(calls) == 2
    assert "findings 必须为空" in calls[1].messages[-1]["content"]


def test_chat_json_can_enable_strict_schema_explicitly(monkeypatch):
    """需要硬约束对照实验时，调用方仍可显式打开 strict schema。"""
    seen = {}

    def fake_post(agent, query, timeout):
        seen["response_format"] = query.response_format
        return '{"status":"ok","findings":[]}'

    monkeypatch.setattr(llm, "_post", fake_post)
    llm.chat_json("tester", "system", "user", Findings, strict=True)

    assert seen["response_format"]["type"] == "json_schema"
    assert seen["response_format"]["json_schema"]["strict"] is True
    assert (
        seen["response_format"]["json_schema"]["schema"]["additionalProperties"]
        is False
    )
