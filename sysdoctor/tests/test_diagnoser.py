"""Diagnoser 确定性后处理的回归测试。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.diagnoser.entry import DiagnoserAgent
from sysdoctor_core.bus import Bus, Msg
from sysdoctor_core.schemas import Diagnosis, RootCause


def test_correlated_findings_are_merged_deterministically():
    """同一 unit 的跨域引用即使被模型拆开，也会被确定性合并。"""
    upstream = {
        "t_resource": {
            "findings": [{"severity": "high", "evidence": ["proc:4242"]}],
            "evidence_map": {"proc:4242": ["pid:4242", "unit:demo-svc"]},
        },
        "t_log": {
            "findings": [{"severity": "high", "evidence": ["log:t1"]}],
            "evidence_map": {"log:t1": ["unit:demo-svc"]},
        },
    }
    diagnosis = Diagnosis(
        root_causes=[
            RootCause(
                id="rc1",
                summary="日志导致磁盘压力",
                findings=["t_log#0"],
                confidence=0.8,
            ),
            RootCause(
                id="rc2",
                summary="进程资源异常",
                findings=["t_resource#0"],
                confidence=0.7,
            ),
        ]
    )

    merged = DiagnoserAgent._merge_correlated(upstream, diagnosis)

    assert len(merged.root_causes) == 1
    assert merged.root_causes[0].id == "rc1"
    assert merged.root_causes[0].findings == ["t_log#0", "t_resource#0"]


def test_missing_correlated_evidence_is_attached_without_retry():
    """模型漏写同实体证据时，系统补入已有引用而不是再花一次模型调用。"""
    upstream = {
        "t_resource": {
            "findings": [{"severity": "high", "evidence": ["proc:4242"]}],
            "evidence_map": {"proc:4242": ["pid:4242", "unit:demo-svc"]},
        },
        "t_log": {
            "findings": [{"severity": "high", "evidence": ["log:t1"]}],
            "evidence_map": {"log:t1": ["unit:demo-svc"]},
        },
    }
    diagnosis = Diagnosis(
        root_causes=[
            RootCause(
                id="rc1",
                summary="日志导致磁盘压力",
                findings=["t_log#0"],
                confidence=0.8,
            )
        ]
    )

    merged = DiagnoserAgent._merge_correlated(upstream, diagnosis)

    assert merged.root_causes[0].findings == ["t_log#0", "t_resource#0"]


def test_unrelated_correlated_evidence_is_not_force_attached():
    """唯一根因也不能吸走零交集证据；缺失应交给结构化重试/失败。"""
    upstream = {
        "t_resource": {
            "findings": [{"severity": "high", "evidence": ["proc:4242"]}],
            "evidence_map": {"proc:4242": ["pid:4242", "unit:noisy-svc"]},
        },
        "t_log": {
            "findings": [{"severity": "high", "evidence": ["log:t9"]}],
            "evidence_map": {"log:t9": ["unit:noisy-svc"]},
        },
        "t_disk": {
            "findings": [{"severity": "high", "evidence": ["disk:/data"]}],
            "evidence_map": {"disk:/data": ["path:/data"]},
        },
    }
    diagnosis = Diagnosis(
        root_causes=[
            RootCause(
                id="rc1", summary="磁盘空间不足", findings=["t_disk#0"], confidence=0.8
            )
        ]
    )

    merged = DiagnoserAgent._merge_correlated(upstream, diagnosis)

    assert merged.root_causes[0].findings == ["t_disk#0"]


def test_deterministic_entity_graph_groups_port_process_and_log():
    """硬实体相同时直接构图：网络聚合状态跟随 port，不单独制造重复根因。"""
    upstream = {
        "t_resource": {
            "findings": [{"severity": "high", "evidence": ["proc:4242"]}],
            "evidence_map": {"proc:4242": ["pid:4242", "unit:demo-svc"]},
        },
        "t_network": {
            "findings": [
                {"severity": "medium", "evidence": ["port:8080"]},
                {"severity": "medium", "evidence": ["tcp:states"]},
            ],
            "evidence_map": {
                "port:8080": ["port:8080", "pid:4242"],
                "tcp:states": ["proto:tcp"],
            },
        },
        "t_log": {
            "findings": [{"severity": "high", "evidence": ["log:t1"]}],
            "evidence_map": {"log:t1": ["unit:demo-svc", "pid:4242"]},
        },
    }

    out = DiagnoserAgent._deterministic_diagnosis(upstream)

    assert out is not None
    assert len(out.root_causes) == 1
    assert out.root_causes[0].findings == [
        "t_resource#0",
        "t_network#0",
        "t_network#1",
        "t_log#0",
    ]


def test_deterministic_entity_graph_needs_hard_cross_domain_link():
    """没有跨域硬实体时仍保留模型诊断路径，不用确定性代码猜因果。"""
    upstream = {
        "t_resource": {
            "findings": [{"severity": "high", "evidence": ["proc:1"]}],
            "evidence_map": {"proc:1": ["pid:1"]},
        },
        "t_disk": {
            "findings": [{"severity": "high", "evidence": ["disk:/data"]}],
            "evidence_map": {"disk:/data": ["path:/data"]},
        },
    }

    assert DiagnoserAgent._deterministic_diagnosis(upstream) is None


def test_summary_is_rewritten_from_validated_facts():
    """摘要是 deterministic 渲染：同一组证据重复运行时措辞稳定且不消耗解码 token。"""
    upstream = {
        "t_resource": {
            "findings": [
                {
                    "severity": "high",
                    "evidence": ["proc:4242"],
                    "detail": "proc:4242: comm=demo-svc; cpu_pct=99.0; pid=4242",
                }
            ]
        },
        "t_disk": {
            "findings": [
                {
                    "severity": "high",
                    "evidence": ["disk:/data"],
                    "detail": "disk:/data: mount=/data; use_pct=100.0",
                }
            ]
        },
    }
    diagnosis = Diagnosis(
        root_causes=[
            RootCause(
                id="rc1",
                summary="模型自由文本",
                findings=["t_resource#0", "t_disk#0"],
                confidence=0.8,
            )
        ]
    )

    out = DiagnoserAgent("diagnoser")._rewrite_summaries(
        diagnosis, upstream, "服务从昨晚开始很慢，偶尔 502，帮我查一下"
    )

    assert out.root_causes[0].summary == "demo-svc 资源耗尽、磁盘压力导致服务变慢/502"


def test_action_budget_leaves_room_for_independent_disk_cause():
    """建议命令总数有限，但不能让第一个复合根因占满预算、丢掉磁盘根因核对命令。"""
    upstream = {
        "t_resource": {
            "findings": [
                {
                    "severity": "high",
                    "evidence": ["proc:4242"],
                    "detail": "proc:4242: comm=demo-svc; pid=4242; unit=devin-remote",
                }
            ]
        },
        "t_network": {
            "findings": [
                {
                    "severity": "medium",
                    "evidence": ["tcp:states"],
                    "detail": "tcp:states: close_wait=120",
                }
            ]
        },
        "t_log": {
            "findings": [
                {
                    "severity": "high",
                    "evidence": ["log:t1"],
                    "detail": "log:t1: unit=demo-svc; count=89",
                }
            ]
        },
        "t_disk": {
            "findings": [
                {
                    "severity": "high",
                    "evidence": ["disk:/data"],
                    "detail": "disk:/data: mount=/data; use_pct=100.0",
                }
            ]
        },
    }
    diagnosis = Diagnosis(
        root_causes=[
            RootCause(
                id="rc1",
                summary="复合异常",
                findings=["t_resource#0", "t_network#0", "t_log#0"],
                confidence=0.8,
            ),
            RootCause(
                id="rc2", summary="磁盘压力", findings=["t_disk#0"], confidence=0.8
            ),
        ]
    )

    actions = DiagnoserAgent("diagnoser")._suggest_actions(diagnosis, upstream)

    assert any(
        action.cmd.startswith("df -h /data") and action.for_ == "rc2"
        for action in actions
    )


def test_approve_merges_review_notes_into_diagnosis(tmp_path):
    """P3：Reviewer 的标注由 Diagnoser 合并，Reviewer 不直接定稿。"""
    bus = Bus(str(tmp_path / "trace.jsonl"))
    agent = DiagnoserAgent("diagnoser", bus)
    bus.put_result("t_diag", {"status": "ok", "root_causes": [], "actions": []})

    notes = [{"target": "actions[0]", "problem": "需要人工确认"}]
    out = agent.handle(Msg("reviewer", "diagnoser", "approve", {"notes": notes}))

    assert out == {"status": "ok", "approved": True}
    merged = bus.get_result("t_diag")
    assert merged["review_verdict"] == "approve"
    assert merged["review_notes"] == notes
    bus.close()


def test_compact_diagnosis_normalizes_flattened_model_output():
    """小模型把单个根因拍平输出时，只做结构归一化，不改变字段内容。"""
    from sysdoctor_core.schemas import CompactDiagnosis

    diagnosis = CompactDiagnosis.model_validate_json(
        '{"rc":[],"s":"demo-svc 写日志导致磁盘压力","f":["t_disk#0"],"c":0.9}'
    ).to_diagnosis()

    assert len(diagnosis.root_causes) == 1
    assert diagnosis.root_causes[0].id == "rc1"
    assert diagnosis.root_causes[0].summary == "demo-svc 写日志导致磁盘压力"
    assert diagnosis.root_causes[0].findings == ["t_disk#0"]
    assert diagnosis.root_causes[0].confidence == 0.9


def test_compact_diagnosis_strips_duplicate_top_level_fields():
    """模型同时输出合法 rc 和顶层重复字段时，保留合法嵌套结构。"""
    from sysdoctor_core.schemas import CompactDiagnosis

    diagnosis = CompactDiagnosis.model_validate_json(
        '{"rc":[{"s":"根因","f":["t_log#0"],"c":0.8}],"s":"重复","f":["t_disk#0"],"c":0.1}'
    ).to_diagnosis()

    assert len(diagnosis.root_causes) == 1
    assert diagnosis.root_causes[0].summary == "根因"
    assert diagnosis.root_causes[0].findings == ["t_log#0"]
    assert diagnosis.root_causes[0].confidence == 0.8


def test_mount_nested_error_path_joins_same_deterministic_group():
    """日志错误路径落在已满挂载内时，路径层级是硬关联，不应拆成两个根因。"""
    upstream = {
        "t_disk": {
            "findings": [{"severity": "high", "evidence": ["disk:/data"]}],
            "evidence_map": {"disk:/data": ["path:/data"]},
        },
        "t_log": {
            "findings": [{"severity": "high", "evidence": ["log:t1"]}],
            "evidence_map": {"log:t1": ["unit:demo-svc", "path:/data/blob"]},
        },
    }

    out = DiagnoserAgent._deterministic_diagnosis(upstream)

    assert out is not None
    assert len(out.root_causes) == 1
    assert out.root_causes[0].findings == ["t_disk#0", "t_log#0"]


def test_unrelated_error_path_does_not_join_mount_group():
    """路径不在挂载内就不能硬合并；containment 之外仍避免猜因果。"""
    upstream = {
        "t_disk": {
            "findings": [{"severity": "high", "evidence": ["disk:/data"]}],
            "evidence_map": {"disk:/data": ["path:/data"]},
        },
        "t_log": {
            "findings": [{"severity": "high", "evidence": ["log:t1"]}],
            "evidence_map": {"log:t1": ["unit:demo-svc", "path:/tmp/other/blob"]},
        },
    }

    assert DiagnoserAgent._deterministic_diagnosis(upstream) is None


def test_no_anomaly_is_successful_empty_diagnosis_without_model_call():
    """健康输入不能诱发模型编根因：四域全部可用且无 findings 时直接产出空的成功诊断。"""
    upstream = {
        "t_resource": {"status": "ok", "findings": [], "evidence_map": {}},
        "t_disk": {"status": "ok", "findings": [], "evidence_map": {}},
        "t_network": {"status": "ok", "findings": [], "evidence_map": {}},
        "t_log": {"status": "ok", "findings": [], "evidence_map": {}},
    }

    out = DiagnoserAgent("diagnoser").diagnose(upstream, question="巡检一下")

    assert out["status"] == "ok"
    assert out["root_causes"] == []
    assert out["actions"] == []
    assert out["healthy"] is True
    assert out.get("partial", False) is False


def test_partial_coverage_empty_diagnosis_is_not_healthy():
    """仅覆盖部分领域时即使无 findings 也不能误报 healthy=True。"""
    upstream = {
        "t_resource": {"status": "ok", "findings": [], "evidence_map": {}},
        "t_disk": {"status": "ok", "findings": [], "evidence_map": {}},
    }

    out = DiagnoserAgent("diagnoser").diagnose(upstream, question="巡检一下")

    assert out["root_causes"] == []
    assert out["actions"] == []
    assert out["healthy"] is False
    assert out["partial"] is True
    assert set(out["missing_domains"]) == {"t_network", "t_log"}


def test_single_domain_noise_is_observation_when_cross_domain_cause_exists():
    """有跨域主根因时，单域孤立噪声降级为透明观察，不并列成同等根因。"""
    upstream = {
        "t_resource": {
            "findings": [
                {"severity": "high", "evidence": ["proc:1"]},
                {"severity": "high", "evidence": ["proc:2"]},
            ],
            "evidence_map": {
                "proc:1": ["pid:1", "unit:demo-svc"],
                "proc:2": ["pid:2", "unit:vllm"],
            },
        },
        "t_network": {
            "findings": [{"severity": "high", "evidence": ["port:80"]}],
            "evidence_map": {"port:80": ["pid:1", "port:80"]},
        },
    }

    out = DiagnoserAgent._deterministic_diagnosis(upstream)

    assert out is not None
    assert len(out.root_causes) == 1
    assert out.root_causes[0].findings == ["t_resource#0", "t_network#0"]
    assert out.root_causes[0].confidence == 0.85
    assert len(out.observations) == 1
    assert out.observations[0].findings == ["t_resource#1"]
