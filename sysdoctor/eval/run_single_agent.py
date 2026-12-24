#!/usr/bin/env python3
"""运行 single-agent 对照组：一个模型上下文读完全部探针并直接诊断。"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from pydantic import Field
from sysdoctor_core import prompts
from sysdoctor_core.base import AnalystAgent
from sysdoctor_core.llm import chat_json
from sysdoctor_core.schemas import Action, RootCauseId, StrictModel
from tools.sysprobe import client

PROBES = {
    "resource": client.resource,
    "disk": client.disk,
    "network": client.net,
    "log": client.log,
}


class SingleCause(StrictModel):
    """single-agent 的根因；evidence 直接引用探针 id，而不是多智能体的任务引用。"""

    id: RootCauseId
    summary: str = Field(max_length=160)
    evidence: list[str] = Field(min_length=1, max_length=8)
    confidence: float = Field(ge=0, le=1)


class SingleDiagnosis(StrictModel):
    """对照组输出契约；复用 Action，避免为同一语义发明第二张 schema。"""

    root_causes: list[SingleCause] = Field(default_factory=list, max_length=3)
    actions: list[Action] = Field(default_factory=list, max_length=3)


def collect() -> tuple[dict, dict]:
    """按固定顺序串行采集四个领域，返回 (成功数据, 错误)。"""
    data = {}
    errors = {}
    for name, probe in PROBES.items():
        result = probe()
        (errors if "error" in result else data)[name] = result
    return data, errors


def anomaly_view(data: dict) -> dict:
    """过滤出仅含异常 items 的对照视图，并记录隐藏的正常条目数。

    full 视图用于暴露“原始证据全量塞入单上下文”的扩展性问题；anomalies 视图
    是更公平的优化 single baseline：同样使用探针异常索引，但仍在单上下文内
    完成跨域归因与建议生成。
    """
    compact = {}
    for name, result in data.items():
        anomaly_ids = set(result.get("anomalies") or [])
        items = result.get("items") or []
        focused = [item for item in items if item.get("id") in anomaly_ids]
        copied = dict(result)
        copied["items"] = focused
        hidden = len(items) - len(focused)
        if hidden:
            copied["hidden_normal_items"] = hidden
        compact[name] = copied
    return compact


def validate(found: SingleDiagnosis, allowed: set[str]) -> SingleDiagnosis:
    """剔除伪造证据；与多智能体一样，宁可少报也不让假证据进入结论。"""
    causes = []
    for cause in found.root_causes:
        evidence = [eid for eid in cause.evidence if eid in allowed]
        if evidence:
            causes.append(cause.model_copy(update={"evidence": evidence}))
    cause_ids = {cause.id for cause in causes}
    actions = [action for action in found.actions if action.for_ in cause_ids]
    return found.model_copy(update={"root_causes": causes, "actions": actions})


def run_once(question: str, input_view: str = "full") -> dict:
    """执行一次 single-agent 对照；计时包含串行探针采集和一次模型调用。"""
    start = time.perf_counter()
    data, errors = collect()
    if errors:
        return {
            "status": "failed",
            "errors": errors,
            "duration_ms": (time.perf_counter() - start) * 1000,
        }

    model_input = anomaly_view(data) if input_view == "anomalies" else data
    # 使用 sort_keys=True + 紧凑分隔符，与多智能体 pack_context 的规范化 JSON 格式公平对齐
    user = json.dumps(
        {"用户问题": question, "探针输出": model_input},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    try:
        found = chat_json(
            "single_agent",
            prompts.load("single"),
            user,
            SingleDiagnosis,
            temperature=0.0,
            max_tokens=900,
            retries=1,
        )
    except Exception as exc:
        # 上下文超限等模型失败属于实验结果而非脚本异常；结构化记录，
        # 避免关键的 single-agent 失败证据以 traceback 形式丢失。
        return {
            "status": "failed",
            "error": str(exc)[:500],
            "duration_ms": (time.perf_counter() - start) * 1000,
            "input_view": input_view,
            "input_chars": len(user),
        }
    allowed = AnalystAgent._collect_ids(data)
    clean = validate(found, allowed)
    duration = (time.perf_counter() - start) * 1000
    if not clean.root_causes:
        return {
            "status": "failed",
            "error": "没有证据支持的根因",
            "duration_ms": duration,
        }
    return {
        "status": "ok",
        "diagnosis": clean.model_dump(by_alias=True),
        "duration_ms": duration,
        "input_view": input_view,
        "input_chars": len(user),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="SysDoctor single-agent 对照实验")
    parser.add_argument("question")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--out", help="保存 JSON 结果")
    parser.add_argument(
        "--input-view",
        choices=("full", "anomalies"),
        default="full",
        help="full=完整原始探针；anomalies=只看异常 items 的优化 single 对照",
    )
    parser.add_argument(
        "--expect",
        action="append",
        default=[],
        help="必须覆盖的探针证据 id，可重复传入",
    )
    args = parser.parse_args()

    rows = []
    for index in range(1, args.repeat + 1):
        row = run_once(args.question, args.input_view)
        row["index"] = index
        covered = {
            eid
            for cause in (row.get("diagnosis") or {}).get("root_causes", [])
            for eid in cause.get("evidence", [])
        }
        required = set(args.expect)
        row["coverage"] = len(required & covered) / len(required) if required else 1.0
        row["correct"] = row["status"] == "ok" and required <= covered
        rows.append(row)
        print(
            f"single{index}: {row['status']} correct={row['correct']} {row['duration_ms'] / 1000:.2f}s"
        )

    ok = [row["duration_ms"] for row in rows if row["status"] == "ok"]
    result = {
        "mode": "single_agent",
        "input_view": args.input_view,
        "runs": rows,
        "correct_rate": sum(row["correct"] for row in rows) / len(rows),
        "mean_coverage": statistics.mean(row["coverage"] for row in rows),
        "mean_ms": statistics.mean(ok) if ok else 0,
    }
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "runs"},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if all(row["correct"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
