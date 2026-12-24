"""Planner 的离线回归测试。

覆盖两条路径：
    1. 默认的确定性 4 领域扫描（SD_PLANNER_LLM=0）；
    2. 模型拆任务（SD_PLANNER_LLM=1）的成功与失败回退。

单独覆盖的原因：端到端假模型只喂给 Analyst/Diagnoser，默认模式下 Planner 不调用模型，
`Plan` 分支若无本文件覆盖将成为未执行路径；赛题要求“复杂任务可分解”，该开关需真实覆盖。
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agents.planner.entry as planner_entry
from agents.planner.entry import PlannerAgent
from sysdoctor_core.bus import Bus
from sysdoctor_core.schemas import Plan, Subtask

ANALYSIS_IDS = ["t_resource", "t_disk", "t_network", "t_log"]


def _agent(tmp_path) -> PlannerAgent:
    """构造一个只做规划、不启动线程的 Planner。"""
    return PlannerAgent("planner", Bus(str(tmp_path / "trace.jsonl")))


def _events(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_make_plan_is_deterministic_by_default(tmp_path, monkeypatch):
    """默认模式不调模型，固定四领域并行，三个汇合节点依赖正确。"""
    monkeypatch.setattr(planner_entry, "USE_LLM_PLAN", False)
    agent = _agent(tmp_path)

    tasks = agent.make_plan("服务很慢", {})

    assert list(tasks) == ANALYSIS_IDS + ["t_diag", "t_review", "t_report"]
    assert all(tasks[tid]["depends_on"] == [] for tid in ANALYSIS_IDS)
    assert tasks["t_diag"]["depends_on"] == ANALYSIS_IDS
    assert tasks["t_review"]["depends_on"] == ["t_diag"]
    assert tasks["t_report"]["depends_on"] == ["t_review"]

    # 单个 Analyst 失败时，诊断仍要跑；审查没有诊断可审才跳过；
    # 报告即使审查被跳过也要出。这三个 hard 标记是失败策略的核心。
    assert not tasks["t_diag"].get("hard")
    assert tasks["t_review"].get("hard") is True
    assert not tasks["t_report"].get("hard")
    agent.bus.close()


def test_make_plan_uses_model_focus(tmp_path, monkeypatch):
    """SD_PLANNER_LLM=1 时，模型给的 focus 要进入对应能力任务。"""
    monkeypatch.setattr(planner_entry, "USE_LLM_PLAN", True)
    plan = Plan(
        subtasks=[
            Subtask(id="x_resource", capability="cpu_mem", focus="先看内存和 demo-svc"),
            Subtask(id="x_disk", capability="disk", focus="重点 /var"),
        ]
    )
    monkeypatch.setattr(planner_entry, "chat_json", lambda *args, **kwargs: plan)
    agent = _agent(tmp_path)

    tasks = agent.make_plan("服务很慢", {"host": "dev-box"})

    # 任务 id 由代码固定，模型只贡献 focus；模型自造的 id 不会进入 DAG。
    assert tasks["t_resource"]["focus"] == "先看内存和 demo-svc"
    assert tasks["t_disk"]["focus"] == "重点 /var"
    assert tasks["t_network"]["focus"] == ""
    assert "x_resource" not in tasks
    agent.bus.close()


def test_make_plan_falls_back_when_model_fails(tmp_path, monkeypatch):
    """模型报错/输出不合法时，回退到四领域全扫，并写 plan_fallback。"""
    monkeypatch.setattr(planner_entry, "USE_LLM_PLAN", True)
    # 离线测试不应依赖真实 sysprobe 二进制/回放环境。
    from tools.sysprobe import client

    monkeypatch.setattr(client, "brief", dict)

    def boom(*args, **kwargs):
        raise ValueError("模型输出不合法")

    monkeypatch.setattr(planner_entry, "chat_json", boom)
    agent = _agent(tmp_path)

    tasks = agent.make_plan("服务很慢", {})

    assert list(tasks) == ANALYSIS_IDS + ["t_diag", "t_review", "t_report"]
    assert all(tasks[tid]["focus"] == "" for tid in ANALYSIS_IDS)
    events = _events(tmp_path / "trace.jsonl")
    assert any(ev.get("ev") == "plan_fallback" for ev in events)
    agent.bus.close()


def test_job_status_requires_critical_chain_not_fallback_report():
    """Reporter 永远能写兜底模板；job=ok 必须同时证明诊断/审查/报告成功。"""
    ok_report = {"status": "ok", "markdown": "# report"}

    assert (
        PlannerAgent._job_status({"status": "ok"}, {"status": "ok"}, ok_report) == "ok"
    )
    assert (
        PlannerAgent._job_status({"status": "failed"}, {"status": "skipped"}, ok_report)
        == "failed"
    )
    assert (
        PlannerAgent._job_status({"status": "ok"}, {"status": "failed"}, ok_report)
        == "failed"
    )
    assert (
        PlannerAgent._job_status(
            {"status": "ok"}, {"status": "ok"}, {"status": "ok", "markdown": ""}
        )
        == "failed"
    )


def test_dispatch_uses_registry_and_logs_assign(tmp_path):
    """能力匹配选中对应 Analyst，并生成 assign 事件。"""
    agent = _agent(tmp_path)
    agent.registry = {
        "storage_analyst": ["disk"],
        "resource_analyst": ["cpu_mem"],
    }

    selected = agent.dispatch({"id": "t_disk", "capability": "disk"})

    assert selected == "storage_analyst"
    events = _events(tmp_path / "trace.jsonl")
    assign = [ev for ev in events if ev.get("ev") == "assign"]
    assert assign and assign[0]["task"] == "t_disk"
    assert assign[0]["capability"] == "disk"
    agent.bus.close()


def test_log_since_is_explicit_collection_window(tmp_path):
    """日志窗口是采集口径配置，只能进入 t_log，不能漏进其他领域任务。"""
    agent = _agent(tmp_path)
    agent.log_since = "10m"

    tasks = agent.make_plan("服务很慢", {})

    assert tasks["t_log"]["since"] == "10m"
    assert all(
        "since" not in tasks[tid] for tid in ("t_resource", "t_disk", "t_network")
    )
    agent.bus.close()
