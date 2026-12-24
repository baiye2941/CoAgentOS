"""父子 Agent 端到端编排的离线测试。"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agents.diagnoser.entry as diagnoser_entry
import agents.planner.entry as planner_entry
from eval.verify_correctness import audit
from sysdoctor_core import base
from sysdoctor_core.orchestrator import run_sysdoctor
from sysdoctor_core.schemas import (
    CompactDiagnosis,
    CompactRootCause,
    Plan,
    Review,
    SeverityReport,
    Subtask,
)
from sysdoctor_core.trace_eval import (
    analyze_trace,
    check_requirements,
    load_trace,
)
from tools.sysprobe import client

FIXTURES = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fixtures", "sysprobe"
)


def _fake_model(agent, system, user, model_cls, **kwargs):
    """按 schema 返回固定对象；用 agent 名选择对应领域的合法证据。"""
    _ = system, user, kwargs
    if model_cls is Plan:
        ids = {
            "cpu_mem": "t_resource",
            "disk": "t_disk",
            "network": "t_network",
            "log": "t_log",
        }
        return Plan(
            subtasks=[
                Subtask(id=tid, capability=cap, focus="测试", depends_on=[])
                for cap, tid in ids.items()
            ]
        )

    if model_cls is SeverityReport:
        # 假模型也留一点执行时间：否则四个任务可能在微秒级首尾相接，
        # trace 峰值无法证明调度器确实打开了四条 worker。
        time.sleep(0.02)
        counts = {
            "resource_analyst": 2,
            "storage_analyst": 2,
            "network_analyst": 1,
            "log_analyst": 1,
        }
        return SeverityReport(severities=["high"] * counts[agent])

    if model_cls is CompactDiagnosis:
        return CompactDiagnosis(
            rc=[
                CompactRootCause(
                    s="demo-svc 持续写失败日志并伴随磁盘压力",
                    f=["t_resource#1", "t_disk#0", "t_network#0", "t_log#0"],
                    c=0.8,
                )
            ]
        )

    if model_cls is Review:
        return Review(verdict="approve", issues=[])

    raise TypeError(f"未准备的 schema: {model_cls}")


def test_orchestrator_parent_child_end_to_end(monkeypatch, tmp_path):
    """回放探针 + 假模型跑完整 DAG，验证并行、交互和报告生成。"""
    monkeypatch.setattr(client, "REPLAY", FIXTURES)
    for module in (base, planner_entry, diagnoser_entry):
        monkeypatch.setattr(module, "chat_json", _fake_model)

    trace = tmp_path / "trace.jsonl"
    result = run_sysdoctor(
        "服务很慢，怀疑磁盘和日志有问题",
        trace_path=str(trace),
        max_parallel=4,
        timeout=10,
    )

    assert result["status"] == "ok"
    assert result["partial"] is False
    assert result["report_path"]
    assert "demo-svc" in result["report"]["markdown"]

    metrics = analyze_trace(load_trace(str(trace)))
    assert metrics["peak_parallel"] == 4
    assert metrics["dependency_violation_count"] == 0
    assert metrics["assignment_count"] >= 4
    assert metrics["interaction_pair_count"] >= 3
    assert metrics["agent_type_count"] >= 4

    # P3：Reviewer 审完必须把标注交回 Diagnoser，而不是自己定稿。
    # 这条断言把“双向交互”从数量要求落到具体的一对角色上。
    assert ("diagnoser", "reviewer") in {
        tuple(sorted(pair)) for pair in metrics["interaction_pairs"]
    }

    # 赛题硬性要求必须全 PASS；这条断言让 e2e 测试直接充当验收脚本。
    checks = check_requirements(load_trace(str(trace)))
    assert all(item.passed for item in checks), [item.__dict__ for item in checks]

    # 正确性审计：根因引用真实 finding、命令回指有效根因、deny 命令未进入建议。
    board = json.loads(open(result["board_path"], encoding="utf-8").read())
    correctness = audit(board, {"disk:/var", "log:t1"})
    assert all(ok for ok, _ in correctness), correctness


def test_orchestrator_survives_one_failed_analyst(monkeypatch, tmp_path):
    """单个领域探针失败时，仍要出部分报告，而不是整条链 skipped。

    这是 hard/soft 依赖策略的回归测试：
        t_diag 软依赖 → 3 个成功领域仍可诊断；
        t_report 软依赖 → 即使审查被跳过，也要出报告并写明未覆盖范围。
    """
    monkeypatch.setattr(client, "REPLAY", FIXTURES)
    for module in (base, planner_entry, diagnoser_entry):
        monkeypatch.setattr(module, "chat_json", _fake_model)

    real_probe = client.probe

    def probe_with_disk_failure(sub, /, **kwargs):
        if sub == "disk":
            return {"error": "模拟：disk 探针不可用"}
        return real_probe(sub, **kwargs)

    monkeypatch.setattr(client, "probe", probe_with_disk_failure)

    trace = tmp_path / "trace.jsonl"
    result = run_sysdoctor(
        "服务很慢，怀疑磁盘和日志有问题",
        trace_path=str(trace),
        max_parallel=4,
        timeout=10,
    )

    assert result["status"] == "ok"
    assert result["partial"] is True
    assert result["states"]["t_disk"] == "failed"
    assert result["states"]["t_diag"] == "done"
    assert result["states"]["t_report"] == "done"

    markdown = result["report"]["markdown"]
    assert "t_disk" in markdown
    assert "分析失败或无结果" in markdown

    board = json.loads(open(result["board_path"], encoding="utf-8").read())
    assert board["t_diag"]["status"] == "ok"
    assert board["t_disk"]["status"] == "failed"
