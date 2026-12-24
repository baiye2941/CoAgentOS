#!/usr/bin/env python3
"""运行多场景正确性矩阵：组合故障、单域/双域故障和健康负对照。"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from sysdoctor_core.trace2mermaid import render_file
from sysdoctor_core.trace2svg import render_file as render_svg_file
from verify_correctness import audit, audit_health

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
RUNNER = ROOT / "eval" / "run_end_to_end.py"
QUESTION = "服务从昨晚开始很慢，偶尔 502，帮我查一下"

SCENARIOS = (
    {
        "name": "composed",
        "fixture": "runs/live-fixture",
        "expect": [
            "proc:9005",
            "disk:/tmp/sysdoctor-composed-fault/mnt",
            "port:18080",
            "log:t1",
        ],
        "note": "CPU、磁盘、CLOSE_WAIT、错误日志同时存在",
    },
    {
        "name": "resource-log",
        "fixture": "runs/scenario-fixtures/resource-log",
        "note": "CPU 忙循环 + 错误日志",
    },
    {
        "name": "disk-log",
        "fixture": "runs/scenario-fixtures/disk-log",
        "note": "挂载点写满 + 错误日志",
    },
    {
        "name": "network-log",
        "fixture": "runs/scenario-fixtures/network-log",
        "note": "CLOSE_WAIT 积压 + 错误日志",
    },
    {
        "name": "normal",
        "fixture": "runs/scenario-fixtures/normal",
        "health": True,
        "question": "做一次健康巡检，确认有没有明显异常",
        "note": "无主动故障的负对照",
    },
)


def repo_path(path: str | Path) -> str:
    """输出仓库相对路径，保证归档 Markdown/JSON 拷贝到其他机器后仍可读。"""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def derive_expectations(fixture: Path, scenario: dict) -> list[str]:
    """从注入 meta 和探针异常索引推导 truth，避免手写易过期的 pid/template id。"""
    if "expect" in scenario:
        return list(scenario["expect"])
    meta_path = fixture / "scenario.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{fixture} 缺少 scenario.json，且场景没有显式 expect")

    meta = load_json(meta_path)
    expected = []
    if meta.get("cpu"):
        expected.append(f"proc:{meta['pid']}")
    if float(meta.get("fill_pct", 0)) >= 90:
        expected.append(f"disk:{meta['mount']}")
    if int(meta.get("clients", 0)) > 0:
        expected.append(f"port:{meta['port']}")
    if meta.get("log"):
        # 覆盖全部异常日志模板，避免多模板故障只检出第一条就被判为 PASS。
        expected.extend(load_json(fixture / "log.json").get("anomalies") or [])
    return expected


def run_one(base: Path, scenario: dict, timeout: float) -> dict:
    """在独立子进程跑一个场景，避免 agent/bus 状态跨场景污染。"""
    name = scenario["name"]
    fixture = (REPO / scenario["fixture"]).resolve()
    out_dir = base / name
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = out_dir / "trace.jsonl"
    # Bus 追加写 trace：重复跑矩阵时先清旧文件及派生制品，避免失败轮次误读旧结果。
    for stale in (
        trace,
        trace.with_suffix(".board.json"),
        out_dir / "trace.md",
        out_dir / "trace.svg",
    ):
        if stale.exists():
            stale.unlink()
    env = os.environ.copy()
    env["SYSPROBE_REPLAY"] = str(fixture)
    cmd = [
        sys.executable,
        str(RUNNER),
        scenario.get("question", QUESTION),
        "--trace",
        str(trace),
        "--max-parallel",
        "4",
        "--timeout",
        str(timeout),
        "--json",
    ]
    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    wall_ms = (time.perf_counter() - started) * 1000
    (out_dir / "stdout.json").write_text(proc.stdout, encoding="utf-8")
    if proc.stderr:
        (out_dir / "stderr.txt").write_text(proc.stderr, encoding="utf-8")

    board_path = trace.with_suffix(".board.json")
    board = load_json(board_path) if board_path.exists() else {}
    expected = [] if scenario.get("health") else derive_expectations(fixture, scenario)
    checks = (
        audit_health(board) if scenario.get("health") else audit(board, set(expected))
    )
    correct = all(ok for ok, _ in checks) and proc.returncode == 0

    trace_md = out_dir / "trace.md"
    trace_svg = out_dir / "trace.svg"
    viz_errors: list[str] = []
    if trace.exists():
        try:
            render_file(str(trace), str(trace_md), title=f"{name} 任务时间线")
        except Exception as exc:
            # 可视化失败不能掩盖正确性结果，但必须记录并告警，trace.jsonl 仍是原始证据。
            err = f"trace.md render failed ({name}): {exc}"
            viz_errors.append(err)
            print(f"[WARN] {err}", file=sys.stderr)
            trace_md = None
        try:
            render_svg_file(trace, trace_svg, title=f"{name} parallel timeline")
        except Exception as exc:
            err = f"trace.svg render failed ({name}): {exc}"
            viz_errors.append(err)
            print(f"[WARN] {err}", file=sys.stderr)
            trace_svg = None

    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError:
        result = {}
    diagnosis = board.get("t_diag") or {}
    return {
        "name": name,
        "note": scenario.get("note", ""),
        "fixture": repo_path(fixture),
        "status": result.get("status", "failed"),
        "correct": correct,
        "returncode": proc.returncode,
        "duration_ms": (result.get("metrics") or {}).get("duration_ms", wall_ms),
        "peak_parallel": (result.get("metrics") or {}).get("peak_parallel", 0),
        "expected": expected,
        "root_causes": len(diagnosis.get("root_causes") or []),
        "summary": ((board.get("t_report") or {}).get("summary") or ""),
        "checks": [{"ok": ok, "text": text} for ok, text in checks],
        "report": repo_path(out_dir / "report.md"),
        "trace": repo_path(trace),
        "trace_md": repo_path(trace_md) if trace_md else "",
        "trace_svg": repo_path(trace_svg) if trace_svg else "",
        "viz_errors": viz_errors,
    }


def write_outputs(base: Path, rows: list[dict]) -> dict:
    summary = {
        "scenarios": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "correct_rate": sum(row["correct"] for row in rows) / len(rows) if rows else 0,
        "rows": rows,
    }
    (base / "matrix.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 多场景正确性矩阵",
        "",
        "每个场景都使用真实注入后录制的 sysprobe 回放；`composed` 使用仓库已归档的真实组合故障回放。",
        "矩阵连续运行且各场景输入长度不同，表内耗时只用于冒烟观察；正式性能数字以 sysdoctor-live-bench 为准。",
        "",
        f"- 场景数：{summary['scenarios']}",
        f"- 正确场景：{summary['correct']}/{summary['scenarios']}",
        "",
        "| scenario | status | correct | duration_s | peak_parallel | root_causes | expected evidence | visualization | svg |",
        "|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    lines += [
        f"| {row['name']} | {row['status']} | {'PASS' if row['correct'] else 'FAIL'} | {row['duration_ms'] / 1000:.2f} | {row['peak_parallel']} | {row['root_causes']} | `{','.join(row['expected']) or 'health'}` | `{row.get('trace_md', '')}` | `{row.get('trace_svg', '')}` |"
        for row in rows
    ]
    lines += ["", "## 场景说明"]
    lines += [
        f"- `{row['name']}`：{row['note']}；报告：`{row['report']}`" for row in rows
    ]
    lines += ["", "## 未通过检查"]
    failed = [
        f"- `{row['name']}`：{item['text']}"
        for row in rows
        for item in row["checks"]
        if not item["ok"]
    ]
    lines += failed or ["- 无"]
    (base / "matrix.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="SysDoctor 多场景正确性矩阵")
    parser.add_argument("--out-dir", default="runs/scenario-matrix", help="输出目录")
    parser.add_argument("--timeout", type=float, default=600.0, help="单步消息超时秒数")
    parser.add_argument(
        "--scenario", action="append", help="只运行指定场景，可重复传入"
    )
    args = parser.parse_args()

    selected = set(args.scenario or [])
    scenarios = [item for item in SCENARIOS if not selected or item["name"] in selected]
    if not scenarios:
        raise SystemExit(f"没有匹配场景：{sorted(selected)}")

    base = (REPO / args.out_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    rows = []
    for scenario in scenarios:
        row = run_one(base, scenario, args.timeout)
        rows.append(row)
        print(
            f"{row['name']}: {row['status']} correct={row['correct']} {row['duration_ms'] / 1000:.2f}s"
        )
    summary = write_outputs(base, rows)
    print(
        json.dumps(
            {
                "scenarios": summary["scenarios"],
                "correct": summary["correct"],
                "correct_rate": summary["correct_rate"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if summary["correct"] == summary["scenarios"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
