#!/usr/bin/env python3
"""审计一次 SysDoctor 黑板结果是否“正确、完整、经过审查且有证据”。"""

import argparse
import json
import sys
from pathlib import Path

TASKS = ("t_resource", "t_disk", "t_network", "t_log")


def _split_required(required: set[str]) -> tuple[set[str], set[str]]:
    """拆分任务引用（含 `#`）与探针证据 id。"""
    required_refs = {item for item in required if "#" in item}
    return required_refs, required - required_refs


def _finding_evidence_map(board: dict) -> dict[str, set[str]]:
    return {
        f"{tid}#{index}": set(item.get("evidence") or [])
        for tid in TASKS
        for index, item in enumerate((board.get(tid) or {}).get("findings") or [])
    }


def _spurious_causes(board: dict, required: set[str]) -> list[str]:
    """识别与给定场景预期证据完全无交集的多余根因（仅在 required 非空时评估）。"""
    if not required:
        return []
    required_refs, required_evidence = _split_required(required)
    finding_evidence = _finding_evidence_map(board)
    spurious: list[str] = []
    for cause in (board.get("t_diag") or {}).get("root_causes") or []:
        refs = set(cause.get("findings") or [])
        ev = (
            set().union(*(finding_evidence.get(ref, set()) for ref in refs))
            if refs
            else set()
        )
        if not (refs & required_refs) and not (ev & required_evidence):
            spurious.append(str(cause.get("id") or "?"))
    return spurious


def audit_warnings(board: dict, required: set[str]) -> list[str]:
    """返回不直接阻断默认审计但需人工关注的质量提示（例如多余无关根因）。"""
    spurious = _spurious_causes(board, required)
    if spurious:
        return [f"发现与预期证据无关的根因 {spurious}，请复核根因精确率"]
    return []


def audit(
    board: dict,
    required: set[str],
    *,
    allow_partial: bool = False,
    strict_precision: bool = False,
) -> list[tuple[bool, str]]:
    """返回 (是否通过, 人类可读说明) 列表；规则全部确定性，不用模型裁判。"""
    checks = []
    job = board.get("job") or {}
    job_ok = job.get("status") == "ok"
    checks.append((job_ok, "端到端 job 状态为 ok"))

    if not allow_partial:
        checks.append(
            (not bool(job.get("partial", False)), "端到端结果完整（partial=False）")
        )

    refs = {
        f"{tid}#{index}"
        for tid in TASKS
        for index, _ in enumerate((board.get(tid) or {}).get("findings") or [])
    }
    causes = (board.get("t_diag") or {}).get("root_causes") or []
    cause_refs = {ref for cause in causes for ref in cause.get("findings") or []}
    checks.append((bool(causes), "至少形成 1 个根因"))
    checks.append((bool(cause_refs), "根因至少引用 1 条上游 finding"))
    checks.append((cause_refs <= refs, "所有根因引用都指向真实存在的上游 finding"))

    # required 里带 # 的按“任务#序号”检查；不带 # 的按证据 id 检查。
    # 后者更稳健：模型漏掉一条无关 finding 时序号会前移，但 proc:4242 这类事实不变。
    finding_evidence = _finding_evidence_map(board)
    covered_evidence = (
        set().union(*(finding_evidence.get(ref, set()) for ref in cause_refs))
        if cause_refs
        else set()
    )
    required_refs, required_evidence = _split_required(required)
    checks.append(
        (required_refs <= cause_refs, f"覆盖指定 finding 引用 {sorted(required_refs)}")
    )
    checks.append(
        (
            required_evidence <= covered_evidence,
            f"覆盖场景关键证据 {sorted(required_evidence)}",
        )
    )

    evidence_map = {
        eid
        for tid in TASKS
        for eid in (((board.get(tid) or {}).get("evidence_map") or {}).keys())
    }
    used_evidence = {
        eid
        for tid in TASKS
        for item in ((board.get(tid) or {}).get("findings") or [])
        for eid in item.get("evidence") or []
    }
    checks.append(
        (used_evidence <= evidence_map, "所有 finding 证据 id 均来自探针 evidence_map")
    )

    actions = (board.get("t_diag") or {}).get("actions") or []
    cause_ids = {cause.get("id") for cause in causes}
    checks.append(
        (
            all(action.get("for") in cause_ids for action in actions),
            "所有建议命令都回指有效根因",
        )
    )

    # 审查节点必须真正执行，且不得放行任何 risk=deny 或已被审查标记剔除的命令。
    review = board.get("t_review")
    review_state = (job.get("states") or {}).get("t_review")
    review_ok = (
        isinstance(review, dict) and review.get("status") == "ok"
    ) or review_state == "done"
    checks.append((review_ok, "审查任务 t_review 已实际执行完成"))

    action_cmds = {
        str(action.get("cmd") or "").strip() for action in actions if action.get("cmd")
    }
    removed_deny = {
        str(item.get("cmd") or "").strip()
        for item in ((review or {}).get("removed") or [])
        if isinstance(item, dict) and item.get("risk") == "deny" and item.get("cmd")
    }
    no_deny_leak = all(action.get("risk") != "deny" for action in actions) and not (
        action_cmds & removed_deny
    )
    checks.append((no_deny_leak, "deny 命令未进入最终建议"))

    if strict_precision and required:
        spurious = _spurious_causes(board, required)
        checks.append((not spurious, f"无多余无关根因（发现：{spurious or '无'}）"))
    return checks


def audit_health(board: dict, *, allow_partial: bool = False) -> list[tuple[bool, str]]:
    """审计健康负对照：链路应成功，但不能编造根因/命令/领域异常。"""
    job = board.get("job") or {}
    findings = {tid: ((board.get(tid) or {}).get("findings") or []) for tid in TASKS}
    diagnosis = board.get("t_diag") or {}
    checks = [
        (job.get("status") == "ok", "健康巡检 job 状态为 ok"),
        (not (diagnosis.get("root_causes") or []), "健康巡检没有编造根因"),
        (not (diagnosis.get("actions") or []), "健康巡检没有编造建议命令"),
        (all(not items for items in findings.values()), "四个领域均未发现异常"),
    ]
    if not allow_partial and "partial" in job:
        checks.append(
            (not bool(job.get("partial", False)), "健康巡检结果完整（partial=False）")
        )
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description="SysDoctor 正确性证据审计")
    parser.add_argument("board", help="orchestrator 生成的 *.board.json")
    parser.add_argument(
        "--expect",
        action="append",
        default=[],
        help="必须覆盖的证据 id 或 finding 引用，可重复传入",
    )
    parser.add_argument(
        "--expect-health",
        action="store_true",
        help="按健康负对照审计：成功但不能有根因/异常",
    )
    parser.add_argument(
        "--allow-partial", action="store_true", help="允许 partial=True 的降级报告通过"
    )
    parser.add_argument(
        "--strict-precision",
        action="store_true",
        help="将无关多余根因视为 FAIL 而非 WARN",
    )
    args = parser.parse_args()

    board = json.loads(Path(args.board).read_text(encoding="utf-8"))
    if args.expect_health:
        checks = audit_health(board, allow_partial=args.allow_partial)
        warnings: list[str] = []
    else:
        required = set(args.expect)
        checks = audit(
            board,
            required,
            allow_partial=args.allow_partial,
            strict_precision=args.strict_precision,
        )
        warnings = [] if args.strict_precision else audit_warnings(board, required)
    for ok, text in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {text}")
    for note in warnings:
        print(f"[WARN] {note}")
    return 0 if all(ok for ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
