"""Reviewer —— 基于 sysprobe guard 的确定性安全审查智能体。"""

import copy
import os
from concurrent.futures import ThreadPoolExecutor

from sysdoctor_core.base import BaseAgent
from sysdoctor_core.bus import Msg
from sysdoctor_core.schemas import Review, ReviewIssue
from tools.sysprobe import client


class ReviewerAgent(BaseAgent):
    """基于 sysprobe guard 的安全审查智能体：deny 删除、confirm 标注、未知/异常 fail-closed。"""

    def __init__(self, name: str, bus=None, **kwargs) -> None:
        super().__init__(name, bus, **kwargs)
        self.registry: dict[str, list[str]] = {}

    def handle(self, msg: Msg) -> dict:
        if msg.kind != "task":
            return {
                "status": "failed",
                "need": f"Reviewer 只处理 task，收到 {msg.kind}",
            }

        diagnosis = copy.deepcopy(self.bus.get_result("t_diag") or {})
        if not diagnosis or diagnosis.get("status") != "ok":
            return {"status": "failed", "need": "没有可审查的成功诊断"}

        diagnoser = next(
            (name for name, caps in self.registry.items() if "diagnose" in caps),
            "diagnoser",
        )
        # 可选协商演示/严格语义闭环（SD_DEMO_REVISE=1）：
        # 先向 Diagnoser 发起一次真实的 revise 往返，待修正后再执行最终审查与 approve 合并。
        # 默认关闭，保持常规在线诊断零额外延迟与零模型开销。
        if os.getenv("SD_DEMO_REVISE", "0") == "1" and diagnoser in self.bus.inbox:
            pre_diag, pre_issues = self.sanitize_actions(copy.deepcopy(diagnosis))
            revise_issues = pre_issues or [
                {
                    "target": "actions",
                    "problem": "请复核建议动作与根因证据的对应关系（SD_DEMO_REVISE）",
                    "suggest": "仅保留有证据支撑且经 guard 审查的窄命令",
                }
            ]
            self.bus.log("review_revise_request", count=len(revise_issues))
            try:
                revise_reply = self.bus.ask(
                    self.name,
                    diagnoser,
                    "revise",
                    {"issues": revise_issues, "task_id": "t_diag"},
                    timeout=min(30.0, self.timeout),
                )
                revised = self.bus.get_result("t_diag")
                if isinstance(revised, dict) and revised.get("status") == "ok":
                    diagnosis = copy.deepcopy(revised)
                    self.bus.log(
                        "review_revise_applied",
                        status=revise_reply.body.get("status", "ok"),
                    )
                else:
                    diagnosis = pre_diag
            except Exception as exc:  # noqa: BLE001
                self.bus.log("review_revise_failed", err=str(exc)[:200])
                diagnosis = pre_diag

        diagnosis, hard_issues = self.sanitize_actions(diagnosis)
        # 仅当全部动作均为 safe（无 deny/confirm/unverified 或 guard 错误）时才可判定 approve
        verdict = "revise" if hard_issues else "approve"
        review_issues = [
            ReviewIssue(
                target=str(item.get("target") or "")[:64],
                problem=str(item.get("problem") or "")[:160],
                suggest=str(item.get("suggest") or "")[:160],
            )
            for item in hard_issues[:5]
        ]
        review = Review(verdict=verdict, issues=review_issues)
        self.bus.log(
            "review_mode",
            mode="deterministic_guard",
            verdict=review.verdict,
            issues=len(hard_issues),
        )
        self.bus.put_result("t_diag", diagnosis)

        seen = set()
        all_issues = []
        for item in hard_issues:
            key = (item.get("target"), item.get("problem"), item.get("suggest"))
            if key not in seen:
                seen.add(key)
                all_issues.append(item)

        # P3 双向交互：将真实审查结论与标注回传 Diagnoser 合并
        if diagnoser in self.bus.inbox:
            try:
                self.bus.ask(
                    self.name,
                    diagnoser,
                    "approve",
                    {"verdict": review.verdict, "notes": all_issues},
                    timeout=2.0,
                )
            except Exception as exc:  # noqa: BLE001
                self.bus.log("review_approve_failed", err=str(exc)[:200])

        out = review.model_dump()
        out.update({"status": "ok", "issues": all_issues})
        return out

    def sanitize_actions(self, diagnosis: dict) -> tuple[dict, list[dict]]:
        """批量或并行调用 sysprobe guard（去重并保序）过滤高危建议命令。"""
        issues: list[dict] = []
        kept = []
        actions = diagnosis.get("actions") or []
        if not actions:
            diagnosis["actions"] = kept
            return diagnosis, issues

        def cmd_of(action: object) -> str:
            if not isinstance(action, dict):
                return ""
            cmd = action.get("cmd", "")
            return cmd.strip() if isinstance(cmd, str) else ""

        def guard_cmd(cmd: str) -> dict:
            try:
                verdict = client.guard(cmd)
            except Exception as exc:  # noqa: BLE001
                return {"error": str(exc)[:200]}
            return (
                verdict
                if isinstance(verdict, dict)
                else {"error": f"guard 返回非法结果 {type(verdict).__name__}"}
            )

        cmds = [cmd_of(action) for action in actions]
        unique_cmds = list(dict.fromkeys(cmd for cmd in cmds if cmd))
        verdict_by_cmd: dict[str, dict] = {}
        if len(unique_cmds) == 1:
            verdict_by_cmd[unique_cmds[0]] = guard_cmd(unique_cmds[0])
        elif len(unique_cmds) > 1:
            used_batch = False
            if hasattr(client, "guard_batch"):
                try:
                    batch_results = client.guard_batch(unique_cmds)
                    if (
                        isinstance(batch_results, list)
                        and len(batch_results) == len(unique_cmds)
                        and all(isinstance(item, dict) for item in batch_results)
                    ):
                        verdict_by_cmd = dict(zip(unique_cmds, batch_results))
                        used_batch = True
                except Exception as exc:  # noqa: BLE001
                    self.bus.log("guard_batch_fallback", err=str(exc)[:160])
            if not used_batch:
                with ThreadPoolExecutor(
                    max_workers=min(8, len(unique_cmds)),
                    thread_name_prefix="GuardCheck",
                ) as pool:
                    verdict_by_cmd = dict(
                        zip(unique_cmds, pool.map(guard_cmd, unique_cmds))
                    )

        for cmd, verdict in verdict_by_cmd.items():
            self.bus.log(
                "guard_check",
                cmd=cmd[:120],
                level=verdict.get(
                    "level", "error" if "error" in verdict else "unknown"
                ),
                reason=str(verdict.get("reason") or verdict.get("error") or "")[:120],
            )

        for index, action in enumerate(actions):
            if not isinstance(action, dict):
                issues.append(
                    {
                        "target": f"actions[{index}]",
                        "problem": "建议动作不是对象，无法审查",
                        "suggest": "删除该动作",
                    }
                )
                continue
            cmd = cmds[index]
            if not cmd:
                issues.append(
                    {
                        "target": f"actions[{index}]",
                        "problem": "建议命令为空或缺失，无法审查",
                        "suggest": "删除该动作",
                    }
                )
                continue
            verdict = verdict_by_cmd[cmd]
            level = verdict.get("level")
            if "error" in verdict:
                action["risk"] = "unverified"
                issues.append(
                    {
                        "target": f"actions[{index}]",
                        "problem": "安全检查程序不可用，命令只能人工核对",
                        "suggest": verdict["error"],
                    }
                )
            elif level == "deny":
                issues.append(
                    {
                        "target": f"actions[{index}]",
                        "problem": f"命令被 guard 判为 deny：{verdict.get('reason', '')}",
                        "suggest": "删除或改成更窄的只读/低风险命令",
                    }
                )
                continue
            elif level == "confirm":
                action["risk"] = "confirm"
                issues.append(
                    {
                        "target": f"actions[{index}]",
                        "problem": "命令需要人工确认后才能执行",
                        "suggest": "报告中必须保留风险提示",
                    }
                )
            elif level == "safe":
                action["risk"] = "safe"
            else:
                # fail-closed：未知等级不得默认视为 safe
                action["risk"] = "unverified"
                issues.append(
                    {
                        "target": f"actions[{index}]",
                        "problem": f"guard 返回未知风险等级：{level!r}",
                        "suggest": "人工核对后再执行",
                    }
                )
            kept.append(action)

        diagnosis["actions"] = kept
        return diagnosis, issues
