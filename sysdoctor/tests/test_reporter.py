"""Reporter 确定性渲染的回归测试。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.reporter.entry import ReporterAgent


def test_summary_includes_every_root_cause_in_order():
    """结论摘要是用户最先看到的一行，多根因不能只保留第一条。"""
    diagnosis = {
        "root_causes": [
            {"summary": "demo-svc复合异常导致服务变慢/502"},
            {"summary": "/data磁盘压力导致服务变慢/502"},
            {"summary": "/data磁盘压力导致服务变慢/502"},
        ]
    }

    assert (
        ReporterAgent.summary(diagnosis)
        == "demo-svc复合异常导致服务变慢/502；/data磁盘压力导致服务变慢/502"
    )


def test_healthy_empty_diagnosis_is_rendered_as_health_not_missing_evidence():
    """健康负对照应明确写“未发现异常”，不能像证据不足的失败报告。"""
    diagnosis = {"root_causes": [], "actions": [], "healthy": True}

    assert ReporterAgent.summary(diagnosis) == "未发现需要处理的异常。"
    markdown = ReporterAgent("reporter").render("巡检", {}, diagnosis, {})
    assert "四个领域均未发现需要处理的异常" in markdown
    assert "- 无。" in markdown
    assert "需要人工继续收集证据" not in markdown


def test_render_marks_truncated_anomalies():
    """Analyst 因上限截断时，报告不能把“未分析”表现成“不存在”。"""
    analyses = {
        "t_log": {
            "status": "ok",
            "findings": [],
            "omitted_anomalies": ["log:t9", "log:t10"],
        }
    }
    markdown = ReporterAgent("reporter").render(
        "巡检", analyses, {"root_causes": [], "actions": []}, {}
    )

    assert "另有 2 条低优先级异常未进入本轮定级" in markdown
    assert "log:t9" in markdown


def test_render_lists_single_domain_observations_transparently():
    """次要观察必须可见，但不能伪装成主要根因。"""
    reporter = ReporterAgent("reporter")
    diagnosis = {
        "root_causes": [
            {
                "id": "rc1",
                "summary": "主根因",
                "findings": ["t_resource#0"],
                "confidence": 0.85,
            }
        ],
        "observations": [
            {
                "summary": "VLLM::EngineCor 资源耗尽导致服务变慢/502",
                "findings": ["t_resource#1"],
            }
        ],
        "actions": [],
    }
    analyses = {
        "t_resource": {"status": "ok", "findings": []},
        "t_disk": {"status": "ok", "findings": []},
        "t_network": {"status": "ok", "findings": []},
        "t_log": {"status": "ok", "findings": []},
    }

    report = reporter.render(
        "服务 502", analyses, diagnosis, {"verdict": "approve", "issues": []}
    )

    assert "## 其他观察" in report
    assert "只有单域证据，未升级为主要根因" in report
