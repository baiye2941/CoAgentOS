"""多场景矩阵的 truth 推导与健康审计测试。"""

import json
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval")
)

from eval.run_scenario_matrix import derive_expectations
from eval.verify_correctness import audit_health


def test_derive_expectations_uses_injected_meta_and_log_anomaly(tmp_path):
    """truth 跟随录制时真实 pid/port/mount，不靠手工复制易过期 id。"""
    (tmp_path / "scenario.json").write_text(
        json.dumps(
            {
                "pid": 4242,
                "port": 18080,
                "mount": "/tmp/demo/mnt",
                "clients": 120,
                "fill_pct": 93.0,
                "cpu": True,
                "log": True,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "log.json").write_text(
        json.dumps({"anomalies": ["log:t2", "log:t9"]}), encoding="utf-8"
    )

    assert derive_expectations(tmp_path, {}) == [
        "proc:4242",
        "disk:/tmp/demo/mnt",
        "port:18080",
        "log:t2",
        "log:t9",
    ]


def test_health_audit_requires_success_without_invented_facts():
    """健康负对照不是“输出越少越好”：链路必须成功，同时不能编根因/命令。"""
    board = {
        "job": {"status": "ok"},
        "t_diag": {"root_causes": [], "actions": []},
        "t_resource": {"findings": []},
        "t_disk": {"findings": []},
        "t_network": {"findings": []},
        "t_log": {"findings": []},
    }

    assert all(ok for ok, _ in audit_health(board))

    board["t_diag"]["root_causes"] = [{"id": "rc1"}]
    assert not all(ok for ok, _ in audit_health(board))
