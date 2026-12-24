#!/usr/bin/env python3
"""批量录制 SysDoctor 多场景真实故障回放。

默认 settle/window 有意的关系是：settle 26s、record window 24s。
demo-svc 第一条错误日志约在启动 1.2s 后出现，因此当前场景能累积约 23 条日志
（超过 sysprobe 的错误模板阈值 20）；上一场景最后一条日志到录制时至少已经
26s+ 场景启动开销，落在 24s 窗口外，避免把上一场故障带进下一份 fixture。
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INJECT = ROOT / "sysdoctor" / "scenarios" / "composed_fault.py"
WORKDIR = "/tmp/sysdoctor-composed-fault"

SCENARIOS = (
    ("normal", ["--clients", "0", "--fill-pct", "10", "--no-cpu", "--no-log"]),
    ("resource-log", ["--clients", "0", "--fill-pct", "10"]),
    ("disk-log", ["--clients", "0", "--fill-pct", "93", "--no-cpu"]),
    ("network-log", ["--clients", "120", "--fill-pct", "10", "--no-cpu"]),
)


def run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    """统一用无 shell 子进程调用注入器，cwd 固定在仓库根目录。"""
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=check)


def scenario_cmd(*args: str) -> list[str]:
    return [sys.executable, str(INJECT), "--workdir", WORKDIR, *args]


def record_one(
    name: str, scenario_args: list[str], out_root: Path, settle: float, window: str
) -> dict:
    """录制一个场景；无论成功失败都清理注入现场。"""
    run(scenario_cmd("stop"), check=False)
    start = run(scenario_cmd("start", "--port", "18080", *scenario_args), check=False)
    if start.returncode != 0:
        run(scenario_cmd("stop"), check=False)
        raise RuntimeError(f"{name} 启动失败：{(start.stderr or start.stdout)[-300:]}")

    try:
        time.sleep(settle)
        out = out_root / name
        out.mkdir(parents=True, exist_ok=True)
        record = run(
            scenario_cmd("record", "--out", str(out), "--since", window), check=False
        )
        if record.returncode != 0:
            raise RuntimeError(
                f"{name} 录制失败：{(record.stderr or record.stdout)[-300:]}"
            )
        shutil.copy2(Path(WORKDIR) / "scenario.json", out / "scenario.json")
        meta = json.loads((out / "scenario.json").read_text(encoding="utf-8"))
        # manifest 是归档材料，写仓库相对路径；录制过程仍使用绝对路径，避免 cwd 歧义。
        try:
            display_out = str(out.relative_to(ROOT))
        except ValueError:
            display_out = str(out)
        return {
            "name": name,
            "out": display_out,
            "pid": meta["pid"],
            "run_id": meta["run_id"],
        }
    finally:
        run(scenario_cmd("stop"), check=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="录制 SysDoctor 多场景真实故障回放")
    parser.add_argument(
        "--out", default="runs/scenario-fixtures", help="fixture 输出根目录"
    )
    parser.add_argument(
        "--settle", type=float, default=26.0, help="启动后等待日志/CPU/连接稳定的秒数"
    )
    parser.add_argument("--window", default="24s", help="录制 journal 的时间窗口")
    parser.add_argument(
        "--scenario", action="append", help="只录制指定场景，可重复传入"
    )
    args = parser.parse_args()

    selected = set(args.scenario or [])
    scenarios = [
        (name, cmd) for name, cmd in SCENARIOS if not selected or name in selected
    ]
    if not scenarios:
        raise SystemExit(f"没有匹配场景：{sorted(selected)}")

    out_root = (ROOT / args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, scenario_args in scenarios:
        row = record_one(name, scenario_args, out_root, args.settle, args.window)
        rows.append(row)
        print(f"{name}: pid={row['pid']} run={row['run_id']} -> {row['out']}")

    (out_root / "recording-manifest.json").write_text(
        json.dumps(
            {"settle": args.settle, "window": args.window, "scenarios": rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
