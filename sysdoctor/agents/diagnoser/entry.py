"""Diagnoser —— 把多个 Analyst 的发现综合成根因和建议。"""

import json
import os
import re
import shlex
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath

from sysdoctor_core import prompts
from sysdoctor_core.base import BaseAgent
from sysdoctor_core.bus import Msg
from sysdoctor_core.context_playbook import PlaybookStore
from sysdoctor_core.llm import chat_json
from sysdoctor_core.schemas import (
    CompactDiagnosis,
    Diagnosis,
    EvidenceObservation,
    RootCause,
)

ANALYSIS_TASKS = ("t_resource", "t_disk", "t_network", "t_log")
TASK_DOMAINS = {
    "t_resource": "resource",
    "t_disk": "disk",
    "t_network": "network",
    "t_log": "log",
}
NOISY_UNITS = frozenset({"devin-remote", "sudo"})
FALLBACK_AGENTS = {
    "cpu_mem": "resource_analyst",
    "disk": "storage_analyst",
    "network": "network_analyst",
    "log": "log_analyst",
}


class DiagnoserAgent(BaseAgent):
    """诊断者：只根据上游 findings 推理；证据不足时向子 Analyst 追问。"""

    SYSTEM = prompts.load("diagnoser")

    def __init__(self, name: str, bus=None, **kwargs) -> None:
        super().__init__(name, bus, **kwargs)
        self.registry: dict[str, list[str]] = {}
        self._log_since: str = ""
        self._deadline: float | None = None

    def handle(self, msg: Msg) -> dict:
        if msg.kind == "task":
            self._log_since = str(
                msg.body.get("log_since")
                or (self.bus.board.get("job") or {}).get("log_since")
                or ""
            ).strip()
            return self.diagnose(
                msg.body.get("upstream") or {}, question=msg.body.get("question", "")
            )
        if msg.kind == "revise":
            self._log_since = str(
                msg.body.get("log_since")
                or (self.bus.board.get("job") or {}).get("log_since")
                or self._log_since
                or ""
            ).strip()
            upstream = {tid: self.bus.get_result(tid) for tid in ANALYSIS_TASKS}
            question = (self.bus.board.get("job") or {}).get("question", "")
            return self.diagnose(
                upstream, issues=msg.body.get("issues") or [], question=question
            )
        if msg.kind == "approve":
            # P3 的后半段：Reviewer 审完把标注交回 Diagnoser，
            # 由 Diagnoser 合并进最终诊断文档（职责分离：只有它能改诊断）。
            # 这里不调模型：Reviewer 的标注已经是确定性 guard 结果，
            # 再让 8B 复述一遍只会增加延迟和新的幻觉面。
            diagnosis = self.bus.get_result("t_diag")
            if not diagnosis:
                return {"status": "failed", "need": "approve 时黑板里没有 t_diag"}
            merged = dict(diagnosis)
            merged["review_verdict"] = str(msg.body.get("verdict") or "approve")
            merged["review_notes"] = list(msg.body.get("notes") or [])
            if merged["review_verdict"] == "approve" and self._use_playbook():
                self._record_approved_playbook(merged)
            self.bus.put_result("t_diag", merged)
            return {"status": "ok", "approved": True}
        return {
            "status": "failed",
            "need": f"Diagnoser 只处理 task/revise/approve，收到 {msg.kind}",
        }

    @staticmethod
    def _use_playbook() -> bool:
        return os.getenv("SD_USE_PLAYBOOK", "0") == "1"

    def _attach_playbook_tips(self, out: dict, usable: dict) -> dict:
        """按需附加 ACE 风格运维经验提示（仅 advisory_only，绝不修改硬证据或根因）。"""
        if not self._use_playbook():
            return out
        domains = [
            TASK_DOMAINS[tid]
            for tid in ANALYSIS_TASKS
            if tid in usable and (usable[tid].get("findings") or [])
        ]
        if not domains:
            return out
        try:
            store = PlaybookStore()
            tips: list[dict] = []
            seen_ids: set[str] = set()
            for domain in domains:
                for item in store.top_tips(domain, limit=2):
                    eid = str(item.get("id") or "")
                    if eid in seen_ids:
                        continue
                    seen_ids.add(eid)
                    tips.append(
                        {
                            "id": eid,
                            "domain": item.get("domain", domain),
                            "tip": item.get("tip", ""),
                            "effective_confidence": item.get(
                                "effective_confidence", item.get("confidence", 0.5)
                            ),
                            "advisory_only": True,
                        }
                    )
                    if len(tips) >= 3:
                        break
                if len(tips) >= 3:
                    break
            if tips:
                out = dict(out)
                out["playbook_tips"] = tips
            self.bus.log("playbook_tips", count=len(tips), domains=domains)
        except Exception as exc:  # noqa: BLE001
            self.bus.log("playbook_error", op="read", error=str(exc)[:160])
        return out

    def _record_approved_playbook(self, diagnosis: dict) -> None:
        """仅在 Reviewer 确定性 approve 后记录建议型排查动作（失败静默隔离）。"""
        try:
            causes = {
                str(c.get("id") or ""): list(c.get("findings") or [])
                for c in (diagnosis.get("root_causes") or [])
                if isinstance(c, dict)
            }
            actions = [
                a for a in (diagnosis.get("actions") or []) if isinstance(a, dict)
            ][:3]
            if not actions:
                return
            store = PlaybookStore()
            recorded = 0
            for action in actions:
                purpose = str(action.get("purpose") or "").strip()
                cmd = str(action.get("cmd") or "").strip()
                if not purpose or not cmd:
                    continue
                for_id = str(action.get("for") or action.get("for_") or "")
                refs = causes.get(for_id) or []
                first_tid = refs[0].split("#", 1)[0] if refs and "#" in refs[0] else ""
                domain = TASK_DOMAINS.get(first_tid, "general")
                store.record_outcome(
                    domain,
                    f"{purpose}: {cmd[:120]}",
                    helpful=True,
                    evidence_key=f"{for_id or 'rc'}:{purpose[:24]}",
                )
                recorded += 1
            if recorded:
                self.bus.log("playbook_recorded", count=recorded)
        except Exception as exc:  # noqa: BLE001
            self.bus.log("playbook_error", op="write", error=str(exc)[:160])

    def _remaining_budget(self, reserve_ratio: float = 0.85) -> float:
        """计算当前诊断阶段可用剩余时间，保证最坏情况下严格小于编排器超时。"""
        budget = max(1.0, float(self.timeout) * reserve_ratio)
        if self._deadline is None:
            return budget
        return max(0.0, self._deadline - time.monotonic())

    def diagnose(
        self, upstream: dict, issues: list | None = None, question: str = ""
    ) -> dict:
        """执行一次综合诊断，最多追问 2 次；最坏耗时受 self.timeout 预算约束。"""
        usable = {
            tid: result
            for tid, result in upstream.items()
            if result and result.get("status") == "ok"
        }
        if len(usable) < 2:
            return {"status": "failed", "need": "成功的领域分析不足 2 项，不能可靠诊断"}
        if not any(result.get("findings") for result in usable.values()):
            # healthy 只能代表全部 4 个领域均分析成功且零异常；
            # 若存在失败或缺失领域，必须显式标为 healthy=False 以防误报“四域均健康”。
            missing_domains = [tid for tid in ANALYSIS_TASKS if tid not in usable]
            if missing_domains:
                self.bus.log(
                    "diag_mode",
                    mode="no_anomaly_incomplete",
                    missing_domains=missing_domains,
                )
                return {
                    "status": "ok",
                    "root_causes": [],
                    "actions": [],
                    "healthy": False,
                    "partial": True,
                    "missing_domains": missing_domains,
                }
            self.bus.log("diag_mode", mode="no_anomaly")
            return {"status": "ok", "root_causes": [], "actions": [], "healthy": True}

        # 预算严格低于 orchestrator job timeout（默认预留 15% 给 Reviewer/Reporter 收尾）
        total_budget = max(1.0, float(self.timeout) * 0.85)
        self._deadline = time.monotonic() + total_budget
        try:
            # 跨域实体关联只依赖 upstream，一次计算供快路径、模型循环、最终校验复用，
            # 避免各自重算导致的最多 8 次重复。
            links = self._entity_links(usable)

            # 快路径：硬实体已经能构图时不再让模型解码分组。
            # Reviewer 打回（issues 非空）或硬关联不足以覆盖上下文时，仍走完整模型诊断。
            fast = (
                self._deterministic_diagnosis(usable, links=links)
                if not issues
                else None
            )
            if fast is not None and not self._missing_correlated(
                usable, fast, links=links
            ):
                self.bus.log(
                    "diag_mode",
                    mode="deterministic_entity_graph",
                    root_causes=len(fast.root_causes),
                )
                clean = self._rewrite_summaries(fast, usable, question)
                actions = self._suggest_actions(clean, usable)
                out = clean.model_copy(update={"actions": actions}).model_dump(
                    by_alias=True
                )
                out["status"] = "ok"
                return self._attach_playbook_tips(out, usable)

            valid_refs = self._valid_refs(usable)
            evidence_ids = set().union(
                *(
                    set((result.get("evidence_map") or {}).keys())
                    for result in usable.values()
                )
            )
            finding_lines = []
            for tid, result in usable.items():
                for index, item in enumerate(result.get("findings") or []):
                    detail = item.get("detail", "")
                    # deterministic detail 形如 “evidence: key=value; ...”。dense 格式单独列出 evidence，
                    # 因此去掉重复前缀；partition 返回固定三元组，缺少分隔符时也能安全解包。
                    _, sep, facts = detail.partition(": ")
                    evidence = ",".join(item.get("evidence") or [""])
                    finding_lines.append(
                        f"{tid}#{index}|{item.get('severity')}|{evidence}|{facts if sep else detail}"
                    )
            # JSON 对象视图里每个 finding 都重复 ref/severity/title/detail/evidence 五组键名；
            # 对小模型来说这些键名只是 prefill 成本。竖线表格把字段语义压缩到表头一次，
            # 实测 prompt token 约减半，同时保留所有事实数字。
            context = (
                f"用户问题: {question}\n"
                "发现(ref|severity|evidence|facts):\n"
                + "\n".join(finding_lines)
                + "\n跨域实体关联: "
                + json.dumps(
                    links, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                )
            )
            if issues:
                context += "\n【审查意见】" + json.dumps(
                    issues, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                )

            diagnosis = None
            missing_correlated: set[str] = set()
            seen_follow_up_eids: set[str] = set()
            max_attempts = 3
            follow_up_budget = 2
            use_sc = os.getenv("SD_DIAG_SC", "0") == "1" and fast is None
            for attempt in range(max_attempts):
                remaining = self._remaining_budget()
                if remaining <= 0.1 and diagnosis is not None:
                    self.bus.log("diag_budget_exhausted", attempt=attempt)
                    break
                # 最多 3 轮诊断 + 2 轮追问：单轮超时按剩余预算均分，确保总耗时不越界
                per_call_timeout = max(
                    0.5,
                    min(
                        120.0,
                        remaining / max(1, max_attempts - attempt + follow_up_budget),
                    ),
                )
                if use_sc and attempt == 0:
                    compact = self._sample_self_consistency(
                        context,
                        valid_refs,
                        usable,
                        links,
                        per_call_timeout=per_call_timeout,
                    )
                else:
                    compact = chat_json(
                        self.name,
                        self.SYSTEM,
                        context,
                        CompactDiagnosis,
                        temperature=0.0,
                        max_tokens=220,
                        retries=1,
                        timeout=per_call_timeout,
                    )
                # 原始紧凑输出对性能剖析很关键：最终 root_causes 会被确定性补齐，
                # 只看最终结果无法判断模型到底多写了多少 ref/summary token。
                self.bus.log(
                    "diag_compact",
                    attempt=attempt,
                    compact=compact.model_dump(by_alias=True),
                )
                diagnosis = compact.to_diagnosis()
                clean = self._merge_correlated(
                    usable, self.validate(diagnosis, valid_refs), links=links
                )
                missing_correlated = self._missing_correlated(
                    usable, clean, links=links
                )
                is_last = attempt == max_attempts - 1
                if missing_correlated and not is_last:
                    # 跨域共享实体是任务“必须多智能体协作”的核心证据。漏掉它们不是风格问题，
                    # 而是把组合故障拆碎；把缺失引用反馈给模型重分组，而不是由代码编造因果。
                    err_tag = (
                        "\n【结构校验错误】以下跨域关联 findings 没有被任何根因引用，必须合并进已有根因或单独成因："
                        + json.dumps(
                            sorted(missing_correlated),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                    )
                    if err_tag not in context:
                        context += err_tag
                    continue
                if clean.ask and not is_last and follow_up_budget > 0:
                    # 追问必须在后面还有一轮诊断时发起；最后一轮再追问，答案不会被任何
                    # 后续推理使用，属于纯浪费的串行尾部。
                    follow_up_budget -= 1
                    answer = self.follow_up(clean.ask, evidence_ids)
                    compact_answer = self._dedup_follow_up_answer(
                        answer, seen_follow_up_eids
                    )
                    context += (
                        "\n【追问】"
                        + json.dumps(
                            clean.ask.model_dump(),
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                        + "\n【回答】"
                        + json.dumps(
                            compact_answer,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    )
                    clean.ask = None
                    continue
                break

            if diagnosis is None:
                return {"status": "failed", "need": "模型没有产出诊断"}

            clean = self._merge_correlated(
                usable, self.validate(diagnosis, valid_refs), links=links
            )
            clean.ask = None
            if not clean.root_causes:
                return {
                    "status": "failed",
                    "need": "模型没有给出能被上游证据支持的根因",
                }
            missing_correlated = self._missing_correlated(usable, clean, links=links)
            if missing_correlated:
                return {
                    "status": "failed",
                    "need": f"跨域关联证据未被根因覆盖：{sorted(missing_correlated)}",
                }

            clean = self._rewrite_summaries(clean, usable, question)
            actions = self._suggest_actions(clean, usable)
            out = clean.model_copy(update={"actions": actions}).model_dump(
                by_alias=True
            )
            out["status"] = "ok"
            return self._attach_playbook_tips(out, usable)
        finally:
            self._deadline = None

    def _sample_self_consistency(
        self,
        context: str,
        valid_refs: set[str],
        usable: dict,
        links: dict[str, list[str]],
        *,
        per_call_timeout: float,
        k: int = 3,
    ) -> CompactDiagnosis:
        """选择性自洽采样（arXiv:2203.11171）：仅在无确定性构图时执行 k=3 投票。

        按证据覆盖率（1 - dropped_ratio）、缺失关联惩罚与分组共识度选出最优候选；
        常规有硬实体关联的故障不进入此路径，保持零额外延迟。
        """
        candidates: list[tuple[tuple, float, CompactDiagnosis, float]] = []
        last_exc: Exception | None = None
        sample_timeout = max(0.5, per_call_timeout / k)
        for _ in range(k):
            try:
                cand = chat_json(
                    self.name,
                    self.SYSTEM,
                    context,
                    CompactDiagnosis,
                    temperature=0.3,
                    max_tokens=220,
                    retries=0,
                    timeout=sample_timeout,
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                continue
            raw_diag = cand.to_diagnosis()
            total_refs = sum(len(cause.findings) for cause in raw_diag.root_causes)
            valid_count = sum(
                1
                for cause in raw_diag.root_causes
                for ref in cause.findings
                if ref in valid_refs
            )
            dropped_ratio = (
                ((total_refs - valid_count) / total_refs) if total_refs else 1.0
            )
            coverage = max(0.0, 1.0 - dropped_ratio)
            merged = self._merge_correlated(
                usable, self.validate(raw_diag, valid_refs), links=links
            )
            missing = self._missing_correlated(usable, merged, links=links)
            sig = tuple(
                sorted(tuple(sorted(cause.findings)) for cause in merged.root_causes)
            )
            mean_conf = (
                sum(cause.confidence for cause in merged.root_causes)
                / len(merged.root_causes)
                if merged.root_causes
                else 0.0
            )
            # 缺跨域关联或无有效根因时降低覆盖分，优先选结构合法的多数派
            penalty = 0.5 if missing else 0.0
            empty_bonus = 1.0 if merged.root_causes else 0.0
            candidates.append((sig, coverage - penalty + empty_bonus, cand, mean_conf))

        if not candidates:
            if last_exc is not None:
                raise last_exc
            raise ValueError("self-consistency 未获得任何候选诊断")

        votes = Counter(item[0] for item in candidates if item[0])
        best_sig, best_score, best_cand, _ = max(
            candidates,
            key=lambda item: (item[1], votes.get(item[0], 0), item[3]),
        )
        self.bus.log(
            "diag_self_consistency",
            k=k,
            valid_candidates=len(candidates),
            consensus_votes=votes.get(best_sig, 0),
            best_score=round(best_score, 3),
        )
        return best_cand

    @staticmethod
    def _valid_refs(upstream: dict) -> set[str]:
        """生成所有合法的“任务id#序号”引用。"""
        return {
            f"{tid}#{index}"
            for tid, result in upstream.items()
            for index, _ in enumerate(result.get("findings") or [])
        }

    @staticmethod
    def _entity_links(upstream: dict) -> dict[str, list[str]]:
        """计算 entity -> 跨领域 finding 引用，直接告诉小模型“哪些事实该合并”。"""
        entity_refs: dict[str, dict[str, list[str]]] = {}
        disk_mount_refs: dict[str, set[str]] = {}
        path_refs: dict[str, set[str]] = {}
        for tid, result in upstream.items():
            evidence_map = result.get("evidence_map") or {}
            for index, item in enumerate(result.get("findings") or []):
                # low 是线索不是必须解释的事故事实；强制覆盖会让 Diagnoser 为噪音反复重试，
                # 反而把串行尾部拉大。high/medium 才参与跨域覆盖约束。
                if item.get("severity") == "low":
                    continue
                ref = f"{tid}#{index}"
                for eid in item.get("evidence") or []:
                    if tid == "t_disk" and eid.startswith("disk:"):
                        disk_mount_refs.setdefault(
                            eid.removeprefix("disk:"), set()
                        ).add(ref)
                    for entity in evidence_map.get(eid) or []:
                        if entity in {f"unit:{u}" for u in NOISY_UNITS}:
                            continue
                        entity_refs.setdefault(entity, {}).setdefault(tid, []).append(
                            ref
                        )
                        if entity.startswith("path:"):
                            path_refs.setdefault(
                                entity.removeprefix("path:"), set()
                            ).add(ref)

        links = {
            entity: sorted(ref for refs in by_task.values() for ref in refs)
            for entity, by_task in sorted(entity_refs.items())
            # 同一任务里可能有两条日志模板共享 unit；是否“跨域”取决于 distinct task 数，
            # 不能让后一条覆盖前一条。
            if len(by_task) >= 2
        }

        # 日志实体常是文件路径（mount/data/blob），磁盘实体是挂载点（mount）。
        # 字符串完全相等看不出二者关系；PurePosixPath.is_relative_to 只做路径层级判断，
        # 不做因果猜测。能进入这里的 log 本身已是异常模板，因此“错误路径落在异常挂载内”
        # 是比关键词匹配更稳定的硬关联。
        # 根挂载 "/" 包含 Linux 上所有绝对路径；若参与 path-tree 关联，
        # 会把任何无关日志错误误绑定到根分区，因此显式排除。
        for mount, mount_refs in sorted(disk_mount_refs.items()):
            if mount == "/":
                continue
            nested = {
                ref
                for path, refs in path_refs.items()
                if path != mount and PurePosixPath(path).is_relative_to(mount)
                for ref in refs
            }
            combined = mount_refs | nested
            if nested and len({ref.split("#", 1)[0] for ref in combined}) >= 2:
                links[f"path-tree:{mount}"] = sorted(combined)
        return links

    @classmethod
    def _missing_correlated(
        cls, upstream: dict, diagnosis: Diagnosis, links: dict | None = None
    ) -> set[str]:
        """找出没有被根因覆盖、且实体跨领域重复出现的 findings。"""
        links = cls._entity_links(upstream) if links is None else links
        required = {ref for refs in links.values() for ref in refs}
        covered = {ref for cause in diagnosis.root_causes for ref in cause.findings}
        return required - covered

    @classmethod
    def _deterministic_diagnosis(
        cls, upstream: dict, links: dict | None = None
    ) -> Diagnosis | None:
        """在硬实体证据足够时直接构图分组，跳过不稳定的 Diagnoser 解码。

        仅在存在至少一组跨域共享实体时启用；无硬关联的开放语义场景仍交给模型。
        探针已证明的 pid/unit/port 相等关系直接确定性落成图，不再消耗模型调用重新猜测。
        """
        rows = []
        for tid, result in upstream.items():
            for index, item in enumerate(result.get("findings") or []):
                if item.get("severity") == "low":
                    continue
                rows.append((f"{tid}#{index}", item))
        if not rows:
            return None

        links = cls._entity_links(upstream) if links is None else links
        if not any(len(refs) > 1 for refs in links.values()):
            return None

        parent = {ref: ref for ref, _ in rows}

        def find(ref: str) -> str:
            """路径压缩的并查集查找。"""
            while parent[ref] != ref:
                parent[ref] = parent[parent[ref]]
                ref = parent[ref]
            return ref

        def union(left: str, right: str) -> None:
            parent[find(left)] = find(right)

        for refs in links.values():
            for ref in refs[1:]:
                union(refs[0], ref)

        # tcp:states 是同一批 socket 的整机/协议聚合，不是独立第二故障；
        # 若同领域已有 port:<p> 证据，把它并入该网络组件，避免重复根因。
        network_detail = next(
            (
                ref
                for ref, item in rows
                if ref.startswith("t_network#")
                and "tcp:states" not in (item.get("evidence") or [])
            ),
            None,
        )
        if network_detail:
            for ref, item in rows:
                if ref.startswith("t_network#") and "tcp:states" in (
                    item.get("evidence") or []
                ):
                    union(ref, network_detail)

        components: dict[str, list[str]] = {}
        severity = {}
        for ref, item in rows:
            components.setdefault(find(ref), []).append(ref)
            severity[ref] = item.get("severity")
        groups = list(components.values())
        if len(groups) > 3:
            return None

        # 有跨域主根因时，单域孤立组件先降级为观察，而不是并列根因。
        # 例如模型服务自身高 CPU 只有资源探针证据；它可能解释一部分机器噪音，
        # 但没有端口/日志/磁盘证据把它和用户报的 502 连起来。反过来，如果全场
        # 都没有跨域组件，单域故障仍必须保留为根因，否则会漏掉纯磁盘/纯 CPU 故障。
        def domains_of(refs: list[str]) -> set[str]:
            return {ref.split("#", 1)[0] for ref in refs}

        has_cross_domain = any(len(domains_of(refs)) >= 2 for refs in groups)
        primary_groups = (
            [refs for refs in groups if len(domains_of(refs)) >= 2]
            if has_cross_domain
            else groups
        )
        observation_groups = (
            [refs for refs in groups if refs not in primary_groups]
            if has_cross_domain
            else []
        )
        if not primary_groups:
            primary_groups, observation_groups = groups, []

        def confidence_for(refs: list[str]) -> float:
            """跨域组件比单域孤立异常更有根因说服力；置信度只表达证据宽度。"""
            high = any(severity.get(ref) == "high" for ref in refs)
            domains = {ref.split("#", 1)[0] for ref in refs}
            return 0.85 if high and len(domains) >= 2 else 0.7

        causes = [
            RootCause(
                id=f"rc{index}",
                summary="",
                findings=refs,
                confidence=confidence_for(refs),
            )
            for index, refs in enumerate(primary_groups, 1)
        ]
        observations = [
            EvidenceObservation(summary="", findings=refs)
            for refs in observation_groups
        ]
        return Diagnosis(
            root_causes=causes, actions=[], observations=observations, ask=None
        )

    @classmethod
    def _merge_correlated(
        cls, upstream: dict, diagnosis: Diagnosis, links: dict | None = None
    ) -> Diagnosis:
        """把同一实体跨域证据确定性并到同一个根因。

        小模型即使看到 entity 关联，也常把同一服务拆成两个“根因”。是否共享
        pid/unit 是探针给出的确定事实，无需模型投票；合并只移动已有引用、
        不新增事实，不会引入幻觉。
        """
        causes = list(diagnosis.root_causes)
        links = cls._entity_links(upstream) if links is None else links
        changed = False
        removed_into: dict[str, str] = {}
        for refs in links.values():
            positions = [
                index
                for index, cause in enumerate(causes)
                if set(refs) & set(cause.findings)
            ]
            if not positions:
                # 这组跨域证据与现有根因没有任何交集时不能猜归属。
                # 交给 _missing_correlated 触发带反馈的重试；最终仍缺失则宁可失败，
                # 也不能把无关日志/进程证据硬塞进唯一根因制造“看似完整”的错案。
                continue
            target = positions[0]
            target_refs = list(causes[target].findings)
            for position in positions[1:]:
                moving = [
                    ref
                    for ref in causes[position].findings
                    if ref in refs and ref not in target_refs
                ]
                if not moving:
                    continue
                target_refs += moving
                remaining = [
                    ref for ref in causes[position].findings if ref not in moving
                ]
                causes[position] = causes[position].model_copy(
                    update={"findings": remaining}
                )
                if not remaining:
                    removed_into[causes[position].id] = causes[target].id
                changed = True

            # 模型有时只写 log/disk，漏掉同一 unit 的 resource 证据。该证据不是新事实，
            # 只是 entity 关联中必然存在的另一半；直接补入可避免一次 2–4s 的结构性重试。
            present = {ref for cause in causes for ref in cause.findings}
            missing = [
                ref for ref in refs if ref not in present and ref not in target_refs
            ]
            if missing:
                target_refs += missing
                changed = True
            causes[target] = causes[target].model_copy(update={"findings": target_refs})

        if not changed:
            return diagnosis
        causes = [cause for cause in causes if cause.findings]
        old_ids = [cause.id for cause in causes]
        renumbered = [
            cause.model_copy(update={"id": f"rc{index}"})
            for index, cause in enumerate(causes, 1)
        ]
        kept_map = {old: new.id for old, new in zip(old_ids, renumbered)}

        def target_id(old_id: str) -> str | None:
            """把被合并/重编号的旧根因 id 解析到新 id；悬空 action 返回 None。"""
            seen: set[str] = set()
            current = old_id
            while (
                current not in kept_map
                and current in removed_into
                and current not in seen
            ):
                seen.add(current)
                current = removed_into[current]
            return kept_map.get(current)

        actions = []
        for action in diagnosis.actions:
            new_for = target_id(action.for_)
            if new_for is not None:
                actions.append(action.model_copy(update={"for_": new_for}))
        return diagnosis.model_copy(
            update={"root_causes": renumbered, "actions": actions}
        )

    @staticmethod
    def _fields(detail: str) -> dict[str, str]:
        """从 deterministic detail 中提取 key=value；只用于命令模板，不反向改写事实。"""
        return {
            key: value.strip()
            for key, value in re.findall(r"([a-zA-Z_]+)=([^;]+)", detail)
        }

    def _rewrite_summaries(
        self, diagnosis: Diagnosis, upstream: dict, question: str
    ) -> Diagnosis:
        """用已校验证据生成简短根因摘要，替代小模型逐字解码 summary。

        摘要措辞不产生新证据；确定性重写可减少约十几个输出 token，并保证
        同一事实在重复实验中措辞稳定。
        """
        findings = {
            f"{tid}#{index}": item
            for tid, result in upstream.items()
            for index, item in enumerate(result.get("findings") or [])
        }
        slow = any(word in question for word in ("慢", "卡", "超时"))
        bad502 = "502" in question
        impact = (
            "服务变慢/502"
            if slow and bad502
            else "服务 502"
            if bad502
            else "服务响应变慢"
            if slow
            else "服务异常"
        )
        behavior_by_task = {
            "t_resource": "资源耗尽",
            "t_network": "连接积压",
            "t_disk": "磁盘压力",
            "t_log": "错误爆发",
        }

        def rewrite_item(item, causal: bool = True):
            details = [
                findings[ref].get("detail", "")
                for ref in item.findings
                if ref in findings
            ]
            fields = [self._fields(detail) for detail in details]
            actor = next((row["comm"] for row in fields if row.get("comm")), "")
            if not actor:
                actor = next(
                    (
                        row["unit"]
                        for row in fields
                        if row.get("unit") and row.get("unit") not in NOISY_UNITS
                    ),
                    "",
                )
            if not actor:
                # 纯磁盘根因没有进程实体；用挂载点做主体比空泛的“相关服务”更可定位。
                actor = next(
                    (row["mount"] for row in fields if row.get("mount")), "相关服务"
                )
            tasks = {ref.split("#", 1)[0] for ref in item.findings}
            parts = [text for tid, text in behavior_by_task.items() if tid in tasks]
            # 直接列出维度比“复合异常”更可定位；parts 来自固定领域表，长度天然有界。
            behavior = "、".join(parts) or "异常"
            # 程序名/挂载点通常是 ASCII，和中文维度之间留一个空格更像人工排版的报告。
            # 观察项不能沿用因果句式：它只有单域证据，系统和用户故障之间的关系尚未确定。
            summary = (
                f"{actor} {behavior}导致{impact}"
                if causal
                else f"{actor} 出现{behavior}"
            )
            return item.model_copy(update={"summary": summary})

        rewritten = [rewrite_item(cause) for cause in diagnosis.root_causes]
        observations = [
            rewrite_item(item, causal=False) for item in diagnosis.observations
        ]
        return diagnosis.model_copy(
            update={"root_causes": rewritten, "observations": observations}
        )

    def _suggest_actions(self, diagnosis: Diagnosis, upstream: dict) -> list:
        """按证据类型生成少量可解释命令，替代小模型自由编写 shell。

        命令模板只使用证据 id 与探针字段，消除编造路径、错配根因、高危命令
        三类风险，并减少 Diagnoser 解码 token。
        """
        from sysdoctor_core.schemas import Action

        findings = {
            f"{tid}#{index}": item
            for tid, result in upstream.items()
            for index, item in enumerate(result.get("findings") or [])
        }
        commands: list = []
        seen = set()

        def add(cmd: str, purpose: str, cause_id: str) -> None:
            # 上限是报告可读性约束，不是诊断约束；至少要给每个根因留下进入报告的机会。
            # 上限过小（如 3）会被第一个复合根因占满，磁盘根因会丢失 df 核对命令。
            if cmd not in seen and len(commands) < 5:
                seen.add(cmd)
                commands.append(Action(cmd=cmd, purpose=purpose, for_=cause_id))

        for cause in diagnosis.root_causes:
            # 按证据类别分别提取字段，避免多实体合并时后者覆盖前者（如 comm/unit/mount）。
            log_unit = ""
            proc_unit = ""
            mounts: list[str] = []
            has_tcp_states = False
            for ref in cause.findings:
                item = findings.get(ref)
                if not item:
                    continue
                ev_ids = item.get("evidence") or []
                row = self._fields(item.get("detail", ""))
                comm = (row.get("comm") or "").strip()
                raw_unit = (row.get("unit") or "").strip()
                clean_unit = comm or (raw_unit if raw_unit not in NOISY_UNITS else "")
                if (
                    any(eid.startswith("log:") for eid in ev_ids)
                    and not log_unit
                    and clean_unit
                ):
                    log_unit = clean_unit
                if (
                    any(eid.startswith("proc:") for eid in ev_ids)
                    and not proc_unit
                    and clean_unit
                ):
                    proc_unit = clean_unit
                if any(eid.startswith("disk:") for eid in ev_ids):
                    mount = (row.get("mount") or "").strip()
                    if mount and mount not in mounts:
                        mounts.append(mount)
                if "tcp:states" in ev_ids:
                    has_tcp_states = True

            if log_unit:
                add(
                    f"journalctl -u {shlex.quote(log_unit)} -n 100 --no-pager",
                    "核对高频错误日志",
                    cause.id,
                )
            for mount in mounts:
                add(f"df -h {shlex.quote(mount)}", "确认挂载点空间压力", cause.id)
            if proc_unit:
                add(
                    f"systemctl status {shlex.quote(proc_unit)} --no-pager",
                    "确认异常进程所属服务状态",
                    cause.id,
                )
            if has_tcp_states:
                add(
                    "ss -tan | grep -E 'CLOSE-WAIT|TIME-WAIT'",
                    "核对 TCP 连接积压状态",
                    cause.id,
                )

        return commands

    def validate(self, diagnosis: Diagnosis, valid_refs: set[str]) -> Diagnosis:
        """删除无证据根因和悬空 action。

        这里宁可少报，也不能让“看起来完整但引用伪造”的诊断进入报告。
        """
        causes = []
        used_refs: set[str] = set()
        for cause in diagnosis.root_causes:
            refs = [ref for ref in cause.findings if ref in valid_refs]
            unique_refs = [ref for ref in refs if ref not in used_refs]
            if unique_refs:
                # 小模型常把同一证据既放进组合根因、又单独复述成一个根因。
                # 后出现的重复引用不含新事实，直接去掉；没有独有证据的重复根因整根删除。
                used_refs.update(unique_refs)
                causes.append(cause.model_copy(update={"findings": unique_refs}))

        cause_ids = {cause.id for cause in causes}
        actions = [action for action in diagnosis.actions if action.for_ in cause_ids]

        ask = diagnosis.ask
        if causes and ask:
            # schema 不允许条件约束“有根因时 ask 必须 null”，所以在这里硬编码。
            # 小模型常一边给出完整根因、一边礼貌性追问；这种追问只会增加串行尾部。
            ask = None
        elif ask and ask.capability is None:
            # 8B 模型常漏 capability，但会把 target 写成 t_log#0/t_disk#0。
            # 任务前缀和能力的映射是系统内部确定事实，可以安全推断；推断不出就丢弃。
            inferred = next(
                (
                    cap
                    for prefix, cap in (
                        ("t_resource", "cpu_mem"),
                        ("t_disk", "disk"),
                        ("t_network", "network"),
                        ("t_log", "log"),
                    )
                    if ask.target.startswith(prefix)
                ),
                None,
            )
            ask = ask.model_copy(update={"capability": inferred}) if inferred else None

        dropped = len(diagnosis.root_causes) - len(causes)
        if dropped:
            self.bus.log(
                "diagnosis_dropped", name=self.name, root_causes_dropped=dropped
            )
        return diagnosis.model_copy(
            update={"root_causes": causes, "actions": actions, "ask": ask}
        )

    @staticmethod
    def _dedup_follow_up_answer(answer: dict, seen_eids: set[str]) -> dict:
        """压缩多轮追问回答中重复出现的 evidence_id，降低 7B/8B 上下文冗余。"""
        if not isinstance(answer, dict):
            return {"answer": str(answer)[:300], "evidence": []}
        compact = dict(answer)
        raw_ev = answer.get("evidence")
        if isinstance(raw_ev, list):
            fresh: list[str] = []
            repeated: list[str] = []
            for item in raw_ev:
                eid = str(item)
                if eid in seen_eids:
                    if eid not in repeated:
                        repeated.append(eid)
                else:
                    seen_eids.add(eid)
                    fresh.append(eid)
            compact["evidence"] = fresh
            if repeated:
                compact["seen_evidence_count"] = len(repeated)
        return compact

    def follow_up_batch(self, asks: list, evidence_ids: set[str]) -> list[dict]:
        """并行派发多条追问请求，按输入顺序返回结果（单条失败隔离为 error dict）。"""
        if not asks:
            return []
        if len(asks) == 1:
            try:
                return [self.follow_up(asks[0], evidence_ids)]
            except Exception as exc:  # noqa: BLE001
                return [{"error": str(exc)[:200]}]

        def _dispatch(ask_item) -> dict:
            try:
                return self.follow_up(ask_item, evidence_ids)
            except Exception as exc:  # noqa: BLE001
                return {"error": str(exc)[:200]}

        with ThreadPoolExecutor(
            max_workers=min(4, len(asks)),
            thread_name_prefix="DiagFollowUp",
        ) as pool:
            return list(pool.map(_dispatch, asks))

    def follow_up(self, ask, evidence_ids: set[str]) -> dict:
        """把一次追问发给对应 Analyst；非法 target 先清空，日志窗口复用当前 job 的 log_since。"""
        target = ask.target if ask.target in evidence_ids else ""
        agent = next(
            (name for name, caps in self.registry.items() if ask.capability in caps),
            FALLBACK_AGENTS[ask.capability],
        )
        body = {"question": ask.question, "target": target}
        if ask.capability == "log":
            body["since"] = self._log_since or "2h"
        self.bus.log(
            "ask_dispatch", capability=ask.capability, agent=agent, target=target
        )
        wait_timeout = (
            max(0.5, min(self.timeout, self._remaining_budget()))
            if self._deadline is not None
            else self.timeout
        )
        reply = self.bus.ask(self.name, agent, "ask", body, timeout=wait_timeout)
        return reply.body
