"""Planner —— 父智能体：拆解任务、按能力分派并驱动 DAG 执行。"""

import json
import os

from sysdoctor_core import prompts
from sysdoctor_core.base import BaseAgent
from sysdoctor_core.bus import Msg
from sysdoctor_core.dag import run_dag
from sysdoctor_core.llm import chat_json
from sysdoctor_core.schemas import CAPS, Plan

ANALYSTS = {
    "cpu_mem": ("t_resource", "resource_analyst"),
    "disk": ("t_disk", "storage_analyst"),
    "network": ("t_network", "network_analyst"),
    "log": ("t_log", "log_analyst"),
}
INTERNAL_CAPS = {"diagnose", "review", "report"}
ALL_CAPS = frozenset(CAPS | INTERNAL_CAPS)
DEFAULT_INTERNAL = {"diagnose": "diagnoser", "review": "reviewer", "report": "reporter"}

# 默认采用确定性 4 路并发波次；SD_PLANNER_LLM=1 或 job.use_llm_plan=True 时调用模型提炼 focus
USE_LLM_PLAN = os.getenv("SD_PLANNER_LLM", "0") == "1"


class PlannerAgent(BaseAgent):
    """将用户问题拆为 4 路并行分析，并固定衔接诊断、审查、报告节点。"""

    SYSTEM = prompts.load("planner")

    def __init__(self, name: str, bus=None, **kwargs) -> None:
        super().__init__(name, bus, **kwargs)
        self.registry: dict[str, list[str]] = {}

    def handle(self, msg: Msg) -> dict:
        if msg.kind != "job":
            return {"status": "failed", "need": f"Planner 只处理 job，收到 {msg.kind}"}

        question = str(msg.body.get("question", "")).strip()
        if not question:
            return {"status": "failed", "need": "job 缺少 question"}

        self.question = question
        self.log_since = str(msg.body.get("log_since", "")).strip()
        llm_plan_override = msg.body.get("use_llm_plan")
        tasks = self.make_plan(
            question,
            msg.body.get("brief", {}),
            use_llm_plan=llm_plan_override,
        )
        max_parallel = int(msg.body.get("max_parallel", 4))
        states = run_dag(
            tasks,
            self.execute,
            bus=self.bus,
            max_parallel=max_parallel,
            known_caps=ALL_CAPS,
        )

        report = self.bus.get_result("t_report") or {}
        diagnosis = self.bus.get_result("t_diag") or {}
        review = self.bus.get_result("t_review") or {}
        partial = any(state != "done" for state in states.values())
        return {
            "status": self._job_status(diagnosis, review, report),
            "states": states,
            "report": report,
            "partial": partial,
        }

    @staticmethod
    def _job_status(diagnosis: dict, review: dict, report: dict) -> str:
        """关键诊断链（诊断/审查/报告）全部成功才判定 job=ok。"""
        critical_ok = (
            diagnosis.get("status") == "ok"
            and review.get("status") == "ok"
            and report.get("status") == "ok"
            and bool(report.get("markdown"))
        )
        return "ok" if critical_ok else "failed"

    def make_plan(
        self, question: str, brief: dict, *, use_llm_plan: bool | None = None
    ) -> dict:
        """生成并规范化执行计划；依赖骨架由代码固定。"""
        focuses = {cap: "" for cap in ANALYSTS}
        active_llm_plan = USE_LLM_PLAN if use_llm_plan is None else bool(use_llm_plan)
        if active_llm_plan:
            if not brief:
                try:
                    from tools.sysprobe import client

                    fetched = client.brief()
                    if isinstance(fetched, dict) and "error" not in fetched:
                        brief = fetched
                    else:
                        err = (
                            fetched.get("error")
                            if isinstance(fetched, dict)
                            else fetched
                        )
                        self.bus.log("plan_brief_failed", err=str(err)[:200])
                        brief = {}
                except Exception as exc:  # noqa: BLE001
                    self.bus.log("plan_brief_failed", err=str(exc)[:200])
                    brief = {}
            user = f"【用户问题】{question}\n【主机概况】{json.dumps(brief, ensure_ascii=False, separators=(',', ':'))}"
            try:
                plan = chat_json(
                    self.name,
                    self.SYSTEM,
                    user,
                    Plan,
                    temperature=0.0,
                    max_tokens=500,
                    retries=1,
                )
                focuses.update(
                    (item.capability, item.focus[:200])
                    for item in plan.subtasks
                    if item.capability in focuses
                )
                self.bus.log("plan_mode", mode="llm_focus", tasks=len(ANALYSTS))
            except Exception as exc:
                self.bus.log("plan_fallback", err=str(exc)[:200])
        else:
            self.bus.log("plan_mode", mode="deterministic_wave", tasks=len(ANALYSTS))

        tasks = {
            task_id: {"capability": cap, "depends_on": [], "focus": focuses[cap]}
            for cap, (task_id, _) in ANALYSTS.items()
        }
        if getattr(self, "log_since", ""):
            tasks["t_log"]["since"] = self.log_since
        analysis_ids = list(tasks)
        # 依赖策略：t_diag/t_report 软依赖保证部分成功可出报告；t_review 硬依赖避免审查空诊断
        tasks["t_diag"] = {"capability": "diagnose", "depends_on": analysis_ids}
        if getattr(self, "log_since", ""):
            # 透传给 Diagnoser，使追问 log_analyst 时复用本轮日志窗口而非硬编码 2h
            tasks["t_diag"]["log_since"] = self.log_since
        tasks["t_review"] = {
            "capability": "review",
            "depends_on": ["t_diag"],
            "hard": True,
        }
        tasks["t_report"] = {"capability": "report", "depends_on": ["t_review"]}
        return tasks

    def execute(self, task: dict) -> dict:
        agent = self.dispatch(task)
        upstream = {dep: self.bus.get_result(dep) for dep in task.get("depends_on", [])}
        # 同时保留 id（DAG）与 task_id（黑板键）
        body = {
            **task,
            "task_id": task["id"],
            "upstream": upstream,
            "question": getattr(self, "question", ""),
        }
        reply = self.bus.ask(self.name, agent, "task", body, timeout=self.timeout)
        result = self.bus.get_result(task["id"]) or reply.body
        return {"status": "ok" if result.get("status") == "ok" else "failed"}

    def dispatch(self, task: dict) -> str:
        cap = task["capability"]
        candidates = [name for name, caps in self.registry.items() if cap in caps]
        if not candidates:
            fallback = ANALYSTS.get(cap, (None, DEFAULT_INTERNAL.get(cap)))[1]
            candidates = [fallback] if fallback else []
        if not candidates:
            raise LookupError(f"没有智能体声明能力 {cap}")

        agent = sorted(candidates)[0]
        extra = {"focus": task["focus"]} if task.get("focus") else {}
        self.bus.log(
            "assign",
            task=task["id"],
            capability=cap,
            agent=agent,
            mode="capability",
            **extra,
        )
        return agent
