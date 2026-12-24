"""性能优化与命令护栏的回归测试。

覆盖：
    - Reviewer 命令去重、畸形动作 fail-closed、guard 异常隔离；
    - Planner 默认模式不预取 brief，模型模式按需懒加载；
    - Diagnoser 追问预算、通用 unit 去噪、合并后 action 重映射；
    - Trace 依赖违例把 task_skip 视为终态；
    - Analyst 追问复用同参数探针结果。
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agents.diagnoser.entry as diagnoser_entry
import agents.planner.entry as planner_entry
from agents.diagnoser.entry import DiagnoserAgent
from agents.planner.entry import PlannerAgent
from agents.reviewer.entry import ReviewerAgent
from sysdoctor_core import base
from sysdoctor_core import llm as llm_module
from sysdoctor_core.bus import Bus, Msg
from sysdoctor_core.schemas import (
    Action,
    Answer,
    Ask,
    CompactDiagnosis,
    Diagnosis,
    Finding,
    Findings,
    Plan,
    RootCause,
    Subtask,
)
from sysdoctor_core.trace_eval import (
    dependency_violations,
    task_intervals,
)
from tools.sysprobe import client


def _ev(ts, ev, **kw):
    return {"ts": ts, "ev": ev, **kw}


# ── Reviewer ──────────────────────────────────────────────────────────


def test_duplicate_and_malformed_actions_are_deduplicated_and_fail_closed(monkeypatch):
    calls = []

    def fake_guard(cmd: str) -> dict:
        calls.append(cmd)
        if cmd == "rm -rf /":
            return {"level": "deny", "reason": "destructive"}
        if cmd == "mystery-cmd":
            return {"level": "mystery"}
        return {"level": "safe"}

    monkeypatch.setattr("agents.reviewer.entry.client.guard", fake_guard)
    diagnosis = {
        "actions": [
            {"cmd": "df -h /tmp", "for": "rc1"},
            {"cmd": "df -h /tmp", "for": "rc1"},
            {"cmd": "   ", "for": "rc1"},
            "not-a-dict",
            {"cmd": "rm -rf /", "for": "rc1"},
            {"cmd": "mystery-cmd", "for": "rc1"},
        ]
    }

    cleaned, issues = ReviewerAgent("reviewer").sanitize_actions(diagnosis)

    # 并发 guard 的调用顺序不保证等于输入顺序，只校验每个唯一命令恰好查一次。
    assert sorted(calls) == sorted(["df -h /tmp", "rm -rf /", "mystery-cmd"])
    assert len(calls) == 3
    # 重复 action 本身保留（只去重底层 guard 调用），两条都标注风险。
    assert [item["cmd"] for item in cleaned["actions"]] == [
        "df -h /tmp",
        "df -h /tmp",
        "mystery-cmd",
    ]
    assert [item["risk"] for item in cleaned["actions"]] == [
        "safe",
        "safe",
        "unverified",
    ]
    assert [item["target"] for item in issues] == [
        "actions[2]",
        "actions[3]",
        "actions[4]",
        "actions[5]",
    ]


def test_guard_exception_is_isolated_per_action(monkeypatch):
    def fake_guard(cmd: str) -> dict:
        if cmd == "boom":
            raise RuntimeError("模拟 guard 崩溃")
        return {"level": "safe"}

    monkeypatch.setattr("agents.reviewer.entry.client.guard", fake_guard)
    diagnosis = {
        "actions": [
            {"cmd": "boom", "for": "rc1"},
            {"cmd": "df -h /tmp", "for": "rc1"},
        ]
    }

    cleaned, issues = ReviewerAgent("reviewer").sanitize_actions(diagnosis)

    assert [item["risk"] for item in cleaned["actions"]] == ["unverified", "safe"]
    assert len(issues) == 1
    assert "模拟 guard 崩溃" in issues[0]["suggest"]


# ── Trace 依赖统计 ────────────────────────────────────────────────────


def test_dependency_violations_treat_task_skip_as_terminal():
    events = [
        _ev(0.0, "task_start", task="t_diag", deps=[]),
        _ev(0.1, "task_end", task="t_diag", state="failed"),
        _ev(0.2, "task_start", task="t_review", deps=["t_diag"]),
        _ev(0.3, "task_skip", task="t_review"),
        _ev(0.4, "task_start", task="t_report", deps=["t_review"]),
        _ev(0.5, "task_end", task="t_report", state="done"),
    ]

    assert dependency_violations(events) == []
    intervals = {item.task: item for item in task_intervals(events)}
    assert intervals["t_review"].state == "skipped"
    assert intervals["t_review"].end == 0.3


# ── Planner brief 懒加载 ──────────────────────────────────────────────


def _planner(tmp_path) -> PlannerAgent:
    return PlannerAgent("planner", Bus(str(tmp_path / "trace.jsonl")))


def test_deterministic_plan_does_not_fetch_brief(tmp_path, monkeypatch):
    monkeypatch.setattr(planner_entry, "USE_LLM_PLAN", False)
    called = {"n": 0}

    def fake_brief():
        called["n"] += 1
        return {"host": "should-not-fetch"}

    monkeypatch.setattr(client, "brief", fake_brief)
    agent = _planner(tmp_path)

    tasks = agent.make_plan("服务很慢", {})

    assert list(tasks) == [
        "t_resource",
        "t_disk",
        "t_network",
        "t_log",
        "t_diag",
        "t_review",
        "t_report",
    ]
    assert called["n"] == 0
    agent.bus.close()


def test_llm_plan_lazily_fetches_brief_only_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(planner_entry, "USE_LLM_PLAN", True)
    called = {"n": 0}

    def fake_brief():
        called["n"] += 1
        return {"host": "dev-box"}

    monkeypatch.setattr(client, "brief", fake_brief)
    seen = {}

    def fake_chat_json(agent, system, user, model_cls, **kwargs):
        seen["user"] = user
        return Plan(subtasks=[Subtask(id="x", capability="disk", focus="重点 /var")])

    monkeypatch.setattr(planner_entry, "chat_json", fake_chat_json)
    agent = _planner(tmp_path)

    tasks = agent.make_plan("服务很慢", {})
    assert called["n"] == 1
    assert "dev-box" in seen["user"]
    assert tasks["t_disk"]["focus"] == "重点 /var"
    agent.bus.close()

    # 显式传入非空 brief 时不应再起探针。
    agent2 = _planner(tmp_path)
    agent2.make_plan("服务很慢", {"host": "provided"})
    assert called["n"] == 1
    assert "provided" in seen["user"]
    agent2.bus.close()


def test_llm_plan_treats_brief_error_as_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(planner_entry, "USE_LLM_PLAN", True)
    monkeypatch.setattr(client, "brief", lambda: {"error": "probe down"})
    seen = {}

    def fake_chat_json(agent, system, user, model_cls, **kwargs):
        seen["user"] = user
        return Plan(subtasks=[])

    monkeypatch.setattr(planner_entry, "chat_json", fake_chat_json)
    agent = _planner(tmp_path)

    agent.make_plan("服务很慢", {})

    assert "probe down" not in seen["user"]
    events = [
        json.loads(line)
        for line in open(tmp_path / "trace.jsonl", encoding="utf-8")
        if line.strip()
    ]
    assert any(ev.get("ev") == "plan_brief_failed" for ev in events)
    agent.bus.close()


# ── Diagnoser ─────────────────────────────────────────────────────────


def test_entity_links_ignore_generic_harness_units():
    upstream = {
        "t_resource": {
            "findings": [{"severity": "high", "evidence": ["proc:1"]}],
            "evidence_map": {"proc:1": ["pid:1", "unit:devin-remote"]},
        },
        "t_log": {
            "findings": [{"severity": "high", "evidence": ["log:t1"]}],
            "evidence_map": {"log:t1": ["unit:devin-remote"]},
        },
    }

    assert DiagnoserAgent._entity_links(upstream) == {}
    assert DiagnoserAgent._deterministic_diagnosis(upstream) is None


def test_entity_links_computed_once_per_diagnosis(monkeypatch):
    upstream = {
        "t_resource": {
            "status": "ok",
            "findings": [
                {"severity": "high", "evidence": ["proc:1"], "detail": "proc:1: comm=x"}
            ],
            "evidence_map": {"proc:1": ["pid:1"]},
        },
        "t_log": {
            "status": "ok",
            "findings": [
                {"severity": "high", "evidence": ["log:t1"], "detail": "log:t1: unit=y"}
            ],
            "evidence_map": {"log:t1": ["pid:1"]},
        },
    }
    original = DiagnoserAgent._entity_links
    calls = {"n": 0}

    def counted(up):
        calls["n"] += 1
        return original(up)

    monkeypatch.setattr(DiagnoserAgent, "_entity_links", staticmethod(counted))
    out = DiagnoserAgent("diagnoser").diagnose(upstream, question="服务慢")

    assert out["status"] == "ok"
    assert calls["n"] == 1


def test_suggest_actions_prefers_comm_and_ignores_noise_unit():
    upstream = {
        "t_resource": {
            "findings": [
                {
                    "severity": "high",
                    "evidence": ["proc:1"],
                    "detail": "proc:1: comm=demo-svc; unit=devin-remote; pid=1",
                }
            ],
            "evidence_map": {"proc:1": ["pid:1", "unit:devin-remote"]},
        },
        "t_log": {
            "findings": [
                {
                    "severity": "high",
                    "evidence": ["log:t1"],
                    "detail": "log:t1: unit=devin-remote; count=5",
                }
            ],
            "evidence_map": {"log:t1": ["unit:devin-remote"]},
        },
    }
    diagnosis = Diagnosis(
        root_causes=[
            RootCause(
                id="rc1",
                summary="x",
                findings=["t_resource#0", "t_log#0"],
                confidence=0.8,
            )
        ]
    )

    actions = DiagnoserAgent("diagnoser")._suggest_actions(diagnosis, upstream)
    cmds = [action.cmd for action in actions]

    assert any("systemctl status demo-svc" in cmd for cmd in cmds)
    assert all("devin-remote" not in cmd for cmd in cmds)


def test_merge_correlated_remaps_actions_to_surviving_root_cause():
    upstream = {
        "t_resource": {
            "findings": [{"severity": "high", "evidence": ["proc:4242"]}],
            "evidence_map": {"proc:4242": ["pid:4242"]},
        },
        "t_log": {
            "findings": [{"severity": "high", "evidence": ["log:t1"]}],
            "evidence_map": {"log:t1": ["pid:4242"]},
        },
    }
    diagnosis = Diagnosis(
        root_causes=[
            RootCause(id="rc1", summary="日志", findings=["t_log#0"], confidence=0.8),
            RootCause(
                id="rc2", summary="进程", findings=["t_resource#0"], confidence=0.8
            ),
        ],
        actions=[
            Action(cmd="df -h /", purpose="核对磁盘", for_="rc2"),
            Action(cmd="journalctl -n 10", purpose="看日志", for_="rc1"),
        ],
    )

    merged = DiagnoserAgent._merge_correlated(upstream, diagnosis)

    assert len(merged.root_causes) == 1
    assert merged.root_causes[0].id == "rc1"
    assert [action.for_ for action in merged.actions] == ["rc1", "rc1"]


def test_last_attempt_ask_does_not_waste_follow_up(monkeypatch):
    upstream = {
        "t_resource": {
            "status": "ok",
            "findings": [
                {"severity": "high", "evidence": ["proc:1"], "detail": "proc:1: comm=x"}
            ],
            "evidence_map": {"proc:1": ["pid:1"]},
        },
        "t_log": {
            "status": "ok",
            "findings": [
                {"severity": "high", "evidence": ["log:t1"], "detail": "log:t1: unit=y"}
            ],
            "evidence_map": {"log:t1": ["unit:y"]},
        },
    }
    calls = {"chat": 0, "follow_up": 0}

    def fake_chat_json(*args, **kwargs):
        calls["chat"] += 1
        return CompactDiagnosis(
            rc=[], a=Ask(capability="log", question="再看一下", target="log:t1")
        )

    monkeypatch.setattr(diagnoser_entry, "chat_json", fake_chat_json)
    agent = DiagnoserAgent("diagnoser")
    agent.follow_up = lambda ask, evidence_ids: (
        calls.__setitem__("follow_up", calls["follow_up"] + 1)
        or {"answer": "无", "evidence": []}
    )

    out = agent.diagnose(upstream, question="服务慢")

    assert out["status"] == "failed"
    assert calls["chat"] == 3
    assert calls["follow_up"] == 2


# ── Analyst 探针缓存 ──────────────────────────────────────────────────


def test_ask_reuses_successful_probe_cache_for_same_args(monkeypatch):
    class _CachingAnalyst(base.AnalystAgent):
        SUB = "disk"
        CAP = "disk"
        SYSTEM = "测试"

        def analyze(self, task, data):
            return Findings(
                status="ok",
                findings=[Finding(title="", severity="high", evidence=["disk:/"])],
            )

    calls = []

    def fake_probe(sub, /, **kwargs):
        calls.append((sub, kwargs))
        return {
            "items": [{"id": "disk:/", "mount": "/", "use_pct": 90.0}],
            "anomalies": ["disk:/"],
        }

    monkeypatch.setattr(client, "probe", fake_probe)
    monkeypatch.setattr(
        base,
        "chat_json",
        lambda *args, **kwargs: Answer(answer="无新异常", evidence=["disk:/"]),
    )
    agent = _CachingAnalyst("storage_analyst", Bus(os.devnull))

    first = agent.handle(
        Msg("planner", "storage_analyst", "task", {"task_id": "t_disk"})
    )
    second = agent.handle(
        Msg("diagnoser", "storage_analyst", "ask", {"question": "再看看"})
    )

    assert first["status"] == "ok"
    assert second["answer"] == "无新异常"
    assert len(calls) == 1


def test_probe_cache_never_caches_failure_and_isolates_args(monkeypatch):
    class _CacheAnalyst(base.AnalystAgent):
        SUB = "disk"
        CAP = "disk"
        SYSTEM = "测试"

        def analyze(self, task, data):
            return Findings(
                status="ok",
                findings=[Finding(title="", severity="high", evidence=["disk:/"])],
            )

    calls = []
    responses = iter(
        [
            {"error": "probe down"},
            {
                "items": [{"id": "disk:/", "mount": "/", "use_pct": 90.0}],
                "anomalies": ["disk:/"],
            },
            {
                "items": [{"id": "disk:/var", "mount": "/var", "use_pct": 95.0}],
                "anomalies": ["disk:/var"],
            },
        ]
    )

    def fake_probe(sub, /, **kwargs):
        calls.append(kwargs)
        return next(responses)

    monkeypatch.setattr(client, "probe", fake_probe)
    monkeypatch.setattr(
        base,
        "chat_json",
        lambda *args, **kwargs: Answer(answer="无新异常", evidence=["disk:/var"]),
    )
    agent = _CacheAnalyst("storage_analyst", Bus(os.devnull))

    first = agent.handle(Msg("diagnoser", "storage_analyst", "ask", {"question": "q"}))
    second = agent.handle(Msg("diagnoser", "storage_analyst", "ask", {"question": "q"}))
    third = agent.handle(
        Msg(
            "diagnoser",
            "storage_analyst",
            "ask",
            {"question": "q", "target": "disk:/var"},
        )
    )

    assert first["status"] == "failed"
    assert second["answer"] == "无新异常"
    assert third["answer"] == "无新异常"
    assert len(calls) == 3
    assert calls[2] == {"target": "disk:/var"}


def test_contract_template_cache_respects_prompt_omit():
    llm_module._contract_template.cache_clear()
    findings = llm_module._contract_template(Findings)
    compact = llm_module._contract_template(CompactDiagnosis)
    diagnosis = llm_module._contract_template(Diagnosis)

    assert '"need"' not in findings and '"detail"' not in findings
    assert '"a"' not in compact
    assert '"actions"' not in diagnosis and '"observations"' not in diagnosis
    assert llm_module._contract_template(Findings) == findings
    assert llm_module._contract_template.cache_info().hits >= 1


def test_no_think_skips_qwen35_soft_switch(monkeypatch):
    systems = []

    def fake_post(agent, query, timeout):
        systems.append(query.messages[0]["content"])
        return '{"status":"ok","findings":[]}'

    monkeypatch.setattr(llm_module, "_post", fake_post)
    monkeypatch.setattr(llm_module, "NO_THINK", True)
    monkeypatch.setattr(llm_module, "MODEL_NAME", "Qwen/Qwen3.5-9B")
    llm_module.chat_json("tester", "system", "user", Findings)
    assert "/no_think" not in systems[-1]

    monkeypatch.setattr(llm_module, "MODEL_NAME", "Qwen/Qwen3-8B")
    llm_module.chat_json("tester", "system", "user", Findings)
    assert "/no_think" in systems[-1]
