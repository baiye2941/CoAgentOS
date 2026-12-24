"""CoAgentOS Studio 多轮会话持久化、意图路由与离线黑板问答引擎。"""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

VALID_MODES = frozenset({"replay_mock", "live_aios"})
VALID_STATUSES = frozenset({"idle", "running", "done", "error"})
VALID_ROLES = frozenset({"user", "assistant"})
VALID_KINDS = frozenset({"diagnose", "followup", "compare", "patch", "chat"})
DOMAIN_TASKS = ("t_resource", "t_disk", "t_network", "t_log")
# 与 Diagnoser 保持一致：避免宿主控制进程噪音把无关异常串成一个根因。
NOISY_UNITS = frozenset({"devin-remote", "sudo"})
MUTABLE_SESSION_FIELDS = frozenset(
    {
        "title",
        "scenario",
        "mode",
        "status",
        "messages",
        "last_bundle_id",
        "latest_board",
        "latest_diffs",
        "latest_report_md",
        "latest_efficiency",
    }
)
TASK_DOMAIN_LABEL = {
    "t_resource": "资源 (CPU/内存/进程)",
    "t_disk": "存储 (挂载点/inode)",
    "t_network": "网络 (端口/TCP 状态)",
    "t_log": "日志 (高频错误模板)",
}

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_COMPARE_RE = re.compile(
    r"(串行|并行|对比|加速|吞吐|基准|\b(?:benchmark|speedup)\b|(?<![A-Za-z])a/b(?![A-Za-z]))",
    re.IGNORECASE,
)
_PATCH_RE = re.compile(
    r"(修改|补丁|修复|配置|脚本|优化|改一下|\b(?:diff|patch|fix|logrotate|systemd|sysctl)\b)",
    re.IGNORECASE,
)
_EXPLICIT_DIAGNOSE_RE = re.compile(
    r"(重新诊断|健康巡检|扫描|排查|再跑一次|重跑|\b(?:diagnose|scan|rescan|rerun)\b)",
    re.IGNORECASE,
)
_SYMPTOM_DIAGNOSE_RE = re.compile(r"(502|变慢|很慢|慢|卡顿|故障|异常|超时)")
_FOLLOWUP_RE = re.compile(
    r"(为什么|原因|解释|细节|证据|根因|安全|护栏|风险|报告|命令|总结|追问|关联|合并|并查集|union[- ]?find|"
    r"\b(?:why|detail|details|explain|command|safety|guard|summary|safe|confirm|deny|unverified)\b|"
    r"log:|proc:|disk:|port:|tcp:)",
    re.IGNORECASE,
)
# 中文字符在 Python \w 内，不能依赖 \b 切分证据 ID。
_EVIDENCE_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_:/-])("
    r"log:[A-Za-z0-9_.-]+"
    r"|proc:\d+"
    r"|disk:/[^\s，。；、,;:`'\"!?！？)]*"
    r"|port:\d+"
    r"|tcp:states"
    r"|t_(?:resource|disk|network|log)#\d+"
    r")(?![A-Za-z0-9_])"
)
_SAFETY_TOPIC_RE = re.compile(
    r"(安全|护栏|风险|拦截|确认|审查|\b(?:guard|safety|safe|confirm|deny|unverified|review)\b)",
    re.IGNORECASE,
)
_CORR_TOPIC_RE = re.compile(
    r"(根因|关联|合并|跨域|并查集|归并|为什么.*一起|为何.*一起|\b(?:union[- ]?find|correlat\w*|path-tree|root\s*cause)\b)",
    re.IGNORECASE,
)
_PARALLEL_TOPIC_RE = re.compile(
    r"(串行|并行|对比|加速|吞吐|4\s*[x倍×]|t4|尾延迟|慢的原因|\b(?:benchmark|speedup|parallel|serial)\b|(?<![A-Za-z])a/b(?![A-Za-z]))",
    re.IGNORECASE,
)
_DIFF_TOPIC_RE = re.compile(
    r"(补丁|配置|脚本|修改|修复|优化|改一下|\b(?:diff|patch|fix|logrotate|systemd|sysctl|remediat\w*)\b)",
    re.IGNORECASE,
)
_SUMMARY_TOPIC_RE = re.compile(
    r"(总结|报告|概览|结论|巡检|健康|负对照|有没有异常|汇总|\b(?:summary|report|overview|healthy)\b)",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    # 微秒精度避免同一秒内连续更新会话时 list_sessions() 排序翻转。
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _new_session_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"s-{stamp}-{uuid.uuid4().hex[:6]}"


def _new_message_id() -> str:
    return f"m-{uuid.uuid4().hex[:10]}"


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _normalize_step(
    raw: dict[str, Any], index: int, default_simulated: bool
) -> dict[str, Any]:
    return {
        "id": str(raw.get("id") or f"step-{index}"),
        "agent": str(raw.get("agent") or "studio"),
        "kind": str(raw.get("kind") or "tool"),
        "title": str(raw.get("title") or ""),
        "status": str(raw.get("status") or "ok"),
        "latency_ms": round(float(raw.get("latency_ms") or 0.0), 2),
        "detail": str(raw.get("detail") or ""),
        "think": str(raw.get("think") or ""),
        "data": copy.deepcopy(raw.get("data")) if raw.get("data") is not None else {},
        "simulated": bool(raw.get("simulated", default_simulated)),
    }


def _normalize_message(msg: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(msg, dict):
        raise ValueError("消息必须是 dict")
    role = str(msg.get("role") or "user")
    if role not in VALID_ROLES:
        raise ValueError(f"非法消息 role: {role!r}")
    kind = str(msg.get("kind") or ("chat" if role == "user" else "followup"))
    if kind not in VALID_KINDS:
        kind = "chat"
    simulated = bool(msg.get("simulated", False))
    raw_steps = msg.get("steps") or []
    steps = [
        _normalize_step(item, idx, simulated)
        for idx, item in enumerate(raw_steps, 1)
        if isinstance(item, dict)
    ]
    return {
        "id": str(msg.get("id") or _new_message_id()),
        "role": role,
        "ts": str(msg.get("ts") or _utc_now_iso()),
        "kind": kind,
        "content": str(msg.get("content") or ""),
        "thinking": str(msg.get("thinking") or ""),
        "steps": steps,
        "diffs": copy.deepcopy(list(msg.get("diffs") or [])),
        "suggestions": [
            str(item) for item in (msg.get("suggestions") or []) if str(item).strip()
        ],
        "simulated": simulated,
        "meta": copy.deepcopy(dict(msg.get("meta") or {})),
    }


def _extract_kv(detail: str) -> dict[str, str]:
    return {k: v.strip() for k, v in re.findall(r"([A-Za-z_]+)=([^;]+)", detail or "")}


def _domain_tasks(board: dict[str, Any]) -> list[str]:
    ordered = [tid for tid in DOMAIN_TASKS if isinstance(board.get(tid), dict)]
    extras = sorted(
        tid
        for tid, val in board.items()
        if tid.startswith("t_")
        and tid not in ordered
        and tid not in {"t_diag", "t_review", "t_report"}
        and isinstance(val, dict)
        and ("findings" in val or "evidence_map" in val)
    )
    return ordered + extras


def _index_board(board: dict[str, Any]) -> dict[str, Any]:
    """从黑板提取 findings、证据索引与跨域实体关联图（纯只读、零外部依赖）。"""
    board = board if isinstance(board, dict) else {}
    tasks = _domain_tasks(board)
    findings_by_ref: dict[str, dict[str, Any]] = {}
    evidence_index: dict[str, dict[str, Any]] = {}
    entity_refs: dict[str, dict[str, list[str]]] = {}
    disk_mount_refs: dict[str, set[str]] = {}
    path_refs: dict[str, set[str]] = {}
    domain_stats: dict[str, dict[str, Any]] = {}

    for tid in tasks:
        res = board.get(tid) or {}
        emap = res.get("evidence_map") or {}
        findings = res.get("findings") or []
        domain_stats[tid] = {
            "status": str(res.get("status") or "unknown"),
            "finding_count": len(findings),
            "evidence_count": len(emap),
            "need": str(res.get("need") or ""),
        }
        for eid, entities in emap.items():
            entry = evidence_index.setdefault(
                eid,
                {
                    "eid": eid,
                    "tasks": [],
                    "entities": [],
                    "findings": [],
                    "details": [],
                    "severities": [],
                },
            )
            if tid not in entry["tasks"]:
                entry["tasks"].append(tid)
            for ent in entities or []:
                if ent not in entry["entities"]:
                    entry["entities"].append(ent)

        for idx, item in enumerate(findings):
            if not isinstance(item, dict):
                continue
            ref = f"{tid}#{idx}"
            sev = str(item.get("severity") or "low")
            eids = [str(e) for e in (item.get("evidence") or [])]
            detail = str(item.get("detail") or "")
            findings_by_ref[ref] = {
                "ref": ref,
                "task": tid,
                "severity": sev,
                "title": str(item.get("title") or ""),
                "evidence": eids,
                "detail": detail,
                "kv": _extract_kv(detail),
            }
            for eid in eids:
                entry = evidence_index.setdefault(
                    eid,
                    {
                        "eid": eid,
                        "tasks": [],
                        "entities": [],
                        "findings": [],
                        "details": [],
                        "severities": [],
                    },
                )
                if tid not in entry["tasks"]:
                    entry["tasks"].append(tid)
                if ref not in entry["findings"]:
                    entry["findings"].append(ref)
                if detail and detail not in entry["details"]:
                    entry["details"].append(detail)
                if sev not in entry["severities"]:
                    entry["severities"].append(sev)
                if sev == "low":
                    continue
                if tid == "t_disk" and eid.startswith("disk:"):
                    disk_mount_refs.setdefault(eid.removeprefix("disk:"), set()).add(
                        ref
                    )
                for ent in emap.get(eid) or []:
                    if ent in {f"unit:{u}" for u in NOISY_UNITS}:
                        continue
                    entity_refs.setdefault(ent, {}).setdefault(tid, []).append(ref)
                    if ent.startswith("path:"):
                        path_refs.setdefault(ent.removeprefix("path:"), set()).add(ref)

    links: dict[str, list[str]] = {
        ent: sorted({ref for refs in by_task.values() for ref in refs})
        for ent, by_task in sorted(entity_refs.items())
        if len(by_task) >= 2
    }
    for mount, mount_refs in sorted(disk_mount_refs.items()):
        nested = {
            ref
            for path, refs in path_refs.items()
            if path != mount and PurePosixPath(path).is_relative_to(mount)
            for ref in refs
        }
        combined = mount_refs | nested
        if nested and len({r.split("#", 1)[0] for r in combined}) >= 2:
            links[f"path-tree:{mount}"] = sorted(combined)

    # 重建与 Diagnoser 一致的 Union-Find 连通分量，用于解释为何合并成同一个根因。
    active_refs = [
        ref for ref, row in findings_by_ref.items() if row["severity"] != "low"
    ]
    parent = {ref: ref for ref in active_refs}

    def uf_find(ref: str) -> str:
        while parent[ref] != ref:
            parent[ref] = parent[parent[ref]]
            ref = parent[ref]
        return ref

    def uf_union(left: str, right: str) -> None:
        if left in parent and right in parent:
            parent[uf_find(left)] = uf_find(right)

    for refs in links.values():
        for ref in refs[1:]:
            uf_union(refs[0], ref)

    tcp_peer_merges: list[tuple[str, str]] = []
    network_port_ref = next(
        (
            ref
            for ref in active_refs
            if ref.startswith("t_network#")
            and "tcp:states" not in findings_by_ref[ref]["evidence"]
        ),
        None,
    )
    if network_port_ref:
        for ref in active_refs:
            if (
                ref.startswith("t_network#")
                and "tcp:states" in findings_by_ref[ref]["evidence"]
            ):
                uf_union(ref, network_port_ref)
                tcp_peer_merges.append((ref, network_port_ref))

    components_map: dict[str, list[str]] = {}
    for ref in active_refs:
        components_map.setdefault(uf_find(ref), []).append(ref)

    diag = board.get("t_diag") if isinstance(board.get("t_diag"), dict) else {}
    review = board.get("t_review") if isinstance(board.get("t_review"), dict) else {}
    job = board.get("job") if isinstance(board.get("job"), dict) else {}
    root_causes = list(diag.get("root_causes") or [])
    actions = list(diag.get("actions") or [])
    review_issues = list(review.get("issues") or diag.get("review_notes") or [])
    verdict = str(review.get("verdict") or diag.get("review_verdict") or "")
    healthy = bool(diag.get("healthy")) or (
        bool(tasks) and not findings_by_ref and not root_causes
    )

    return {
        "has_board": bool(tasks or diag or review),
        "tasks": tasks,
        "domain_stats": domain_stats,
        "findings_by_ref": findings_by_ref,
        "evidence_index": evidence_index,
        "links": links,
        "components": list(components_map.values()),
        "tcp_peer_merges": tcp_peer_merges,
        "diag": diag,
        "review": review,
        "job": job,
        "root_causes": root_causes,
        "actions": actions,
        "review_issues": review_issues,
        "verdict": verdict,
        "healthy": healthy,
    }


def _extract_asked_ids(question: str) -> list[str]:
    found: list[str] = []
    for raw in _EVIDENCE_ID_RE.findall(question or ""):
        cleaned = raw.rstrip(".,;:。，；：)")
        if cleaned and cleaned not in found:
            found.append(cleaned)
    return found


def _make_step(
    step_id: str,
    agent: str,
    kind: str,
    title: str,
    *,
    status: str = "ok",
    latency_ms: float = 0.0,
    detail: str = "",
    think: str = "",
    data: dict[str, Any] | None = None,
    simulated: bool = True,
) -> dict[str, Any]:
    return {
        "id": step_id,
        "agent": agent,
        "kind": kind,
        "title": title,
        "status": status,
        "latency_ms": round(max(0.0, latency_ms), 2),
        "detail": detail,
        "think": think,
        "data": data or {},
        "simulated": simulated,
    }


def _build_suggestions(
    idx: dict[str, Any], diffs: list[dict[str, Any]], topics: set[str]
) -> list[str]:
    out: list[str] = []

    def add(item: str) -> None:
        if item and item not in out and len(out) < 3:
            out.append(item)

    if not idx["has_board"]:
        add("对组合故障场景执行一次完整诊断")
        add("对比串行与并行诊断的效率差异")
        add("做一次健康主机负对照巡检")
        return out

    if idx["healthy"]:
        if "summary" not in topics:
            add("总结本次健康巡检的覆盖范围与结论")
        if "parallel" not in topics:
            add("为什么并行诊断加速不到 4 倍？")
        add("切换到组合故障场景重新诊断")
        return out

    # 优先挑选一个未直接追问过的真实异常证据 ID 作为快捷追问 chip。
    asked_eids = {item for item in topics if item.startswith("eid:")}
    sample_eid = next(
        (
            eid
            for row in idx["findings_by_ref"].values()
            for eid in row["evidence"]
            if f"eid:{eid}" not in asked_eids
        ),
        None,
    )
    if sample_eid:
        add(f"解释证据 {sample_eid} 的原始字段与跨域关联")
    if "correlation" not in topics:
        add("这些异常为什么被合并成同一个根因？")
    if "safety" not in topics:
        add("安全护栏为什么将部分命令标为 confirm 或拦截 deny？")
    if "diff" not in topics:
        add(
            "逐项解释待审配置补丁与修复脚本"
            if diffs
            else "列出本次建议命令与可优化配置方向"
        )
    if "parallel" not in topics:
        add("为什么并行执行比串行快，但加速比达不到 4 倍？")
    if "summary" not in topics:
        add("用一页摘要总结本次诊断报告")
    return out[:3]


def _render_evidence_section(
    asked_ids: list[str], idx: dict[str, Any]
) -> tuple[str, list[str], list[str]]:
    lines = ["### 证据核查"]
    matched: list[str] = []
    missing: list[str] = []

    for token in asked_ids:
        if token in idx["findings_by_ref"]:
            row = idx["findings_by_ref"][token]
            matched.append(token)
            lines.append(
                f"- `{token}`（{TASK_DOMAIN_LABEL.get(row['task'], row['task'])}，严重度 `{row['severity']}`）：{row['title']}"
            )
            if row["detail"]:
                lines.append(f"  - 原始字段：`{row['detail']}`")
            linked_ents = [ent for ent, refs in idx["links"].items() if token in refs]
            if linked_ents:
                lines.append(
                    f"  - 跨域共享实体：{', '.join(f'`{e}`' for e in linked_ents)}"
                )
            continue

        entry = idx["evidence_index"].get(token)
        if not entry:
            missing.append(token)
            lines.append(
                f"- `{token}`：**当前黑板中未记录该证据 ID**，无法给出对应数值。"
            )
            continue

        matched.append(token)
        task_label = ", ".join(f"`{t}`" for t in entry["tasks"])
        ents = entry["entities"]
        ent_desc = ", ".join(f"`{e}`" for e in ents) if ents else "无"
        lines.append(f"- `{token}`（来源任务：{task_label}；提取实体：{ent_desc}）")
        if entry["findings"]:
            for ref in entry["findings"]:
                row = idx["findings_by_ref"][ref]
                lines.append(
                    f"  - 关联发现 `{ref}` [{row['severity']}]：{row['title']} — `{row['detail']}`"
                )
                linked_ents = [ent for ent, refs in idx["links"].items() if ref in refs]
                if linked_ents:
                    lines.append(
                        f"  - 参与跨域归并：{', '.join(f'`{e}`' for e in linked_ents)}"
                    )
        else:
            lines.append(
                "  - 异常判定：探针采集到了该条目，但未触发告警阈值（未生成 finding）。"
            )
        noisy_hit = [e for e in ents if e in {f"unit:{u}" for u in NOISY_UNITS}]
        if noisy_hit:
            lines.append(
                f"  - 降噪说明：{', '.join(f'`{e}`' for e in noisy_hit)} 属于噪音白名单单元，不参与跨域根因连边。"
            )

    if missing:
        available = sorted(
            {eid for row in idx["findings_by_ref"].values() for eid in row["evidence"]}
        )
        if available:
            lines.append(
                f"- 当前黑板中的异常证据 ID 为：{', '.join(f'`{e}`' for e in available)}。"
            )
    return "\n".join(lines), matched, missing


def _render_correlation_section(idx: dict[str, Any]) -> str:
    if idx["healthy"]:
        return (
            "### 根因与跨域关联\n"
            "- 当前黑板为**健康负对照**：4 个领域均无异常 finding，`Diagnoser` 走了 `no_anomaly` 快路径，"
            "未调用大模型编造根因。"
        )

    lines = ["### 根因与跨域关联（Union-Find）"]
    root_causes = idx["root_causes"]
    if not root_causes:
        lines.append("- 黑板 `t_diag.root_causes` 为空，尚无确认根因。")
    else:
        for rc in root_causes:
            refs = ", ".join(f"`{r}`" for r in (rc.get("findings") or []))
            conf = rc.get("confidence", 0.0)
            lines.append(
                f"- **{rc.get('id', 'rc?')}**（置信度 `{float(conf):.2f}`）：{rc.get('summary', '')}\n"
                f"  - 覆盖发现：{refs or '无'}"
            )

    if idx["links"]:
        lines.append(
            "- **跨域硬实体连边（仅 high/medium 参与，过滤 `devin-remote`/`sudo`）**："
        )
        for ent, refs in idx["links"].items():
            kind_note = (
                "路径树包含 (`PurePosixPath.is_relative_to`)"
                if ent.startswith("path-tree:")
                else "硬实体精确相等"
            )
            lines.append(
                f"  - `{ent}`（{kind_note}）↔ {', '.join(f'`{r}`' for r in refs)}"
            )
    else:
        lines.append(
            "- 未检测到跨 2 个及以上领域的共享实体连边，根因归并依赖模型或单域证据。"
        )

    if idx["tcp_peer_merges"]:
        pairs = "；".join(
            f"`{src}` 并入 `{dst}`" for src, dst in idx["tcp_peer_merges"]
        )
        lines.append(
            f"- **同域聚合规则**：{pairs}（`tcp:states` 是整机协议聚合，与端口明细属同一网络组件，避免拆出重复根因）。"
        )

    if len(idx["components"]) == 1 and len(idx["findings_by_ref"]) > 1:
        lines.append(
            "- **连通分量结果**：上述连边通过并查集（Union-Find）收敛为 **1 个连通分量**，因此输出单一综合根因。"
        )
    elif idx["components"]:
        lines.append(
            f"- **连通分量结果**：共收敛为 **{len(idx['components'])} 个连通分量**。"
        )
    return "\n".join(lines)


def _render_safety_section(idx: dict[str, Any]) -> str:
    actions = idx["actions"]
    issues = idx["review_issues"]
    verdict = idx["verdict"] or "unknown"
    by_risk: dict[str, list[dict[str, Any]]] = {
        "safe": [],
        "confirm": [],
        "deny": [],
        "unverified": [],
    }
    for act in actions:
        risk = str(act.get("risk") or "unverified")
        by_risk.setdefault(risk, []).append(act)

    lines = [
        "### 安全护栏审查（`sysprobe guard`）",
        f"- 审查结论：`{verdict}`；保留建议命令 **{len(actions)}** 条，审查意见 **{len(issues)}** 条（**均未实际执行**）。",
    ]
    if by_risk["safe"]:
        lines.append(f"- **`safe`（只读核查，{len(by_risk['safe'])} 条）**：")
        for act in by_risk["safe"]:
            lines.append(f"  - `{act.get('cmd', '')}` — {act.get('purpose', '')}")
    if by_risk["confirm"]:
        lines.append(f"- **`confirm`（需人工确认，{len(by_risk['confirm'])} 条）**：")
        for act in by_risk["confirm"]:
            lines.append(f"  - `{act.get('cmd', '')}` — {act.get('purpose', '')}")
    if by_risk["unverified"]:
        lines.append(
            f"- **`unverified`（fail-closed 兜底，{len(by_risk['unverified'])} 条）**："
        )
        for act in by_risk["unverified"]:
            lines.append(f"  - `{act.get('cmd', '')}` — {act.get('purpose', '')}")

    deny_issues = [
        item for item in issues if "deny" in str(item.get("problem") or "").lower()
    ]
    if deny_issues:
        lines.append(f"- **`deny`（已被护栏剔除，{len(deny_issues)} 条）**：")
        for item in deny_issues:
            lines.append(
                f"  - `{item.get('target', '')}`：{item.get('problem', '')}（建议：{item.get('suggest', '')}）"
            )
    elif not by_risk["deny"]:
        lines.append("- **`deny`（已拦截）**：当前黑板审查记录中无 `deny` 命令。")

    other_issues = [item for item in issues if item not in deny_issues]
    if other_issues:
        lines.append("- **审查附注**：")
        for item in other_issues:
            lines.append(
                f"  - `{item.get('target', '')}`：{item.get('problem', '')}；{item.get('suggest', '')}"
            )

    lines.append(
        "- **分级语义**：`safe` 放行只读核对命令；`confirm` 保留但强制附加风险提示；"
        "`deny` 在进入报告前直接删除；护栏异常或未知等级按 `unverified` fail-closed 处理。"
    )
    return "\n".join(lines)


def _render_parallel_section(efficiency: dict[str, Any] | None) -> str:
    lines = ["### 串行 vs 并行效率分析"]
    if isinstance(efficiency, dict) and efficiency.get("speedup"):
        s_ms = efficiency.get("serial_ms") or efficiency.get("serial_mean_ms")
        p_ms = efficiency.get("parallel_ms") or efficiency.get("parallel_mean_ms")
        red = efficiency.get("time_reduction_pct")
        lines.append(
            f"- **本次实测对比**：加速比 **{float(efficiency['speedup']):.2f}×**"
            + (
                f"（串行 `{float(s_ms):.1f} ms` → 并行 `{float(p_ms):.1f} ms`"
                if s_ms and p_ms
                else ""
            )
            + (
                f"，耗时下降 `{float(red):.1f}%`）"
                if red is not None and s_ms and p_ms
                else ("）" if s_ms and p_ms else "")
            )
        )
    else:
        lines.append(
            "- **当前会话未附带新鲜 A/B 对比指标**；作为参考，项目归档 T4 实测（`Qwen3-8B-GPTQ-Int4`，3 轮均值，"
            "`runs/sysdoctor-live-direct/benchmark.json`）为：串行 `2382.4 ms` → 并行 `1159.5 ms`，"
            "加速比 **`2.05×`**（耗时下降 **`51.3%`**，峰值并行度 `4`，依赖违例 `0`）。"
        )
    lines.extend(
        [
            "- **为什么并行明显更快**：`t_resource`、`t_disk`、`t_network`、`t_log` 四个领域无相互依赖，可在一波内并发发起探针采集与结构化分析，总时长从 `ΣTᵢ` 压缩至 `max(Tᵢ)`。",
            "- **为什么加速比达不到理论 4×**：",
            "  1. **Amdahl 串行尾段**：`Planner` → `Diagnoser` → `Reviewer` → `Reporter` 存在硬数据依赖，必须串行收口；",
            "  2. **单卡 T4 算力共享**：vLLM continuous batching 虽能并发批处理 4 路请求，但 16GB T4 的 SM 与显存带宽共享，并发 prefill/decode 不会线性 4× 缩放；",
            "  3. **探针与波次尾延迟**：并行波必须等待最慢的那个分析师返回（如日志模板聚合或进程扫描）；",
            "  4. **回放模式说明**：在 `replay_mock` 下延迟来自模拟抖动休眠，用于验证 DAG 调度与 UI 甘特图，不代表真实 GPU 吞吐。",
        ]
    )
    return "\n".join(lines)


def _render_diffs_section(diffs: list[dict[str, Any]], idx: dict[str, Any]) -> str:
    lines = ["### 配置补丁与修复建议（均未执行/未应用）"]
    if not diffs:
        lines.append("- 当前会话尚未生成结构化配置补丁（`latest_diffs` 为空）。")
        if idx["actions"]:
            lines.append("- 可先行核对黑板中已通过审查的只读诊断命令：")
            for act in idx["actions"]:
                lines.append(
                    f"  - `{act.get('cmd', '')}`（风险：`{act.get('risk', 'unverified')}`）— {act.get('purpose', '')}"
                )
        elif idx["healthy"]:
            lines.append("- 当前为主机健康负对照，无需变更任何配置。")
        return "\n".join(lines)

    for i, item in enumerate(diffs, 1):
        if not isinstance(item, dict):
            continue
        title = str(
            item.get("title") or item.get("name") or item.get("label") or f"补丁 #{i}"
        )
        target = str(item.get("path") or item.get("file") or item.get("target") or "")
        kind = str(
            item.get("kind") or item.get("type") or item.get("category") or "config"
        )
        risk = str(item.get("risk") or "confirm")
        summary = str(
            item.get("summary")
            or item.get("description")
            or item.get("purpose")
            or item.get("reason")
            or ""
        )
        patch_text = str(
            item.get("diff") or item.get("patch") or item.get("unified_diff") or ""
        )
        body_text = patch_text or str(
            item.get("content") or item.get("after") or item.get("script") or ""
        )
        header = f"#### {i}. {title}"
        if target:
            header += f"（`{target}`）"
        lines.append(header)
        meta_parts = [f"类型：`{kind}`", f"风险：`{risk}`"]
        ev_refs = item.get("evidence") or item.get("for") or []
        if isinstance(ev_refs, list) and ev_refs:
            meta_parts.append("依据：" + ", ".join(f"`{r}`" for r in ev_refs))
        elif isinstance(ev_refs, str) and ev_refs:
            meta_parts.append(f"依据：`{ev_refs}`")
        lines.append("- " + " · ".join(meta_parts))
        if summary:
            lines.append(f"- 说明：{summary}")
        if body_text:
            lang = (
                "diff"
                if patch_text
                else (
                    "bash" if kind == "script" or body_text.startswith("#!") else "ini"
                )
            )
            lines.append(f"```{lang}\n{_truncate(body_text.strip(), 1400)}\n```")
    lines.append(
        "> ⚠️ 以上补丁与脚本仅为待审建议，CoAgentOS Studio 不会自动写入目标主机或执行命令。"
    )
    return "\n".join(lines)


def _render_summary_section(idx: dict[str, Any], scenario: str, report_md: str) -> str:
    if not idx["has_board"]:
        if report_md.strip():
            return "### 报告摘要\n" + _truncate(report_md.strip(), 1600)
        return "### 诊断摘要\n- 当前会话尚未产生诊断黑板，请先发起一次诊断。"

    sc_tag = f"（场景：`{scenario}`）" if scenario else ""
    job_status = str(idx["job"].get("status") or "ok")
    partial = bool(idx["job"].get("partial"))
    if idx["healthy"]:
        lines = [
            f"### 健康巡检摘要{sc_tag}",
            f"- 整体状态：**未发现需要处理的异常**（任务状态：`{job_status}`，审查结论：`{idx['verdict'] or 'approve'}`）。",
            "- 四域扫描覆盖：",
        ]
        for tid in idx["tasks"]:
            st = idx["domain_stats"][tid]
            lines.append(
                f"  - `{tid}`（{TASK_DOMAIN_LABEL.get(tid, tid)}）：status=`{st['status']}`，"
                f"扫描证据 `{st['evidence_count']}` 项，异常 `{st['finding_count']}` 条"
            )
        lines.append(
            "- `Diagnoser` 在零异常下跳过 LLM 解码，防止为了凑报告而编造根因。"
        )
        return "\n".join(lines)

    lines = [
        f"### 诊断报告摘要{sc_tag}",
        f"- 任务状态：`{job_status}`"
        + ("（存在降级/部分完成）" if partial else "")
        + f" · 审查结论：`{idx['verdict'] or 'unknown'}` · 异常发现：**{len(idx['findings_by_ref'])}** 条。",
    ]
    for rc in idx["root_causes"]:
        lines.append(
            f"- **根因 {rc.get('id', 'rc?')}**（置信度 `{float(rc.get('confidence', 0.0)):.2f}`）：{rc.get('summary', '')}"
        )
    if idx["findings_by_ref"]:
        lines.append("- 分域关键证据：")
        for ref, row in idx["findings_by_ref"].items():
            eids = ", ".join(f"`{e}`" for e in row["evidence"])
            lines.append(f"  - `{ref}` [{row['severity']}] {row['title']}（{eids}）")
    if idx["actions"]:
        counts: dict[str, int] = {}
        for act in idx["actions"]:
            r = str(act.get("risk") or "unverified")
            counts[r] = counts.get(r, 0) + 1
        c_desc = "，".join(f"{k} {v} 条" for k, v in counts.items())
        lines.append(
            f"- 建议命令：**{len(idx['actions'])}** 条（{c_desc}；**均未执行**）。"
        )
    return "\n".join(lines)


_EXPLICIT_GEN_PATCH_RE = re.compile(
    r"(生成|给我|输出|导出|新建|查看|打开|重新生成).{0,8}(补丁|diff|patch|脚本|修复)",
    re.IGNORECASE,
)


def classify_user_intent(text: str, has_prior_diagnosis: bool) -> str:
    """将用户输入分类为 compare / patch / diagnose / followup。"""
    q = (text or "").strip()
    if _COMPARE_RE.search(q):
        return "compare"
    if not has_prior_diagnosis:
        return "diagnose"
    if _EXPLICIT_DIAGNOSE_RE.search(q):
        return "diagnose"
    # 已有诊断时，提及 diff/补丁 的解释性追问（如“为什么 diff 里有 sysctl？”）应走 followup 而非重生成补丁。
    if _FOLLOWUP_RE.search(q) and not _EXPLICIT_GEN_PATCH_RE.search(q):
        return "followup"
    if _PATCH_RE.search(q):
        return "patch"
    if _SYMPTOM_DIAGNOSE_RE.search(q):
        return "diagnose"
    return "followup"


def answer_followup_offline(
    question: str,
    board: dict[str, Any],
    report_md: str,
    diffs: list[dict[str, Any]],
    scenario: str = "",
    *,
    efficiency: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """无 GPU 场景下严格基于黑板证据生成多轮追问回答（显式标记 simulated=True）。"""
    t0 = time.perf_counter()
    q = (question or "").strip()
    idx = _index_board(board)
    diffs = list(diffs or [])
    t_index_ms = (time.perf_counter() - t0) * 1000.0

    asked_ids = _extract_asked_ids(q)
    topics: set[str] = set()
    if asked_ids:
        topics.add("evidence")
        topics.update(f"eid:{eid}" for eid in asked_ids)
    if _CORR_TOPIC_RE.search(q):
        topics.add("correlation")
    if _SAFETY_TOPIC_RE.search(q):
        topics.add("safety")
    if _PARALLEL_TOPIC_RE.search(q):
        topics.add("parallel")
    if _DIFF_TOPIC_RE.search(q):
        topics.add("diff")
    if _SUMMARY_TOPIC_RE.search(q):
        topics.add("summary")
    if not topics:
        topics.add(
            "summary" if (idx["healthy"] or not idx["has_board"]) else "correlation"
        )

    steps = [
        _make_step(
            "ctx-index",
            "studio_context",
            "tool",
            "索引黑板快照与证据图",
            latency_ms=t_index_ms,
            detail=f"domains={len(idx['tasks'])}, findings={len(idx['findings_by_ref'])}, links={len(idx['links'])}, diffs={len(diffs)}",
            think="读取会话持久化黑板中的四域发现、evidence_map、诊断根因与护栏审查记录。",
            data={
                "domains": idx["tasks"],
                "finding_count": len(idx["findings_by_ref"]),
                "link_entities": sorted(idx["links"].keys()),
                "healthy": idx["healthy"],
            },
            simulated=True,
        )
    ]

    sections: list[str] = []
    evidence_refs: list[str] = []
    think_notes: list[str] = []

    if "evidence" in topics:
        ts = time.perf_counter()
        sec, matched, missing = _render_evidence_section(asked_ids, idx)
        sections.append(sec)
        evidence_refs.extend(matched)
        think_notes.append(
            f"定位指定证据 ID {asked_ids}（命中 {len(matched)}，缺失 {len(missing)}）。"
        )
        steps.append(
            _make_step(
                "evidence-lookup",
                "studio_context",
                "tool",
                "检索指定证据 ID",
                status="ok" if matched else "warn",
                latency_ms=(time.perf_counter() - ts) * 1000.0,
                detail=f"命中 {matched}；缺失 {missing}",
                data={"matched": matched, "missing": missing},
                simulated=True,
            )
        )

    if "correlation" in topics:
        ts = time.perf_counter()
        sections.append(_render_correlation_section(idx))
        think_notes.append(
            f"复算并查集跨域关联：{len(idx['links'])} 条连边，{len(idx['components'])} 个连通分量。"
        )
        steps.append(
            _make_step(
                "corr-trace",
                "diagnoser",
                "analysis",
                "重建跨域 Union-Find 关联图",
                latency_ms=(time.perf_counter() - ts) * 1000.0,
                detail=f"links={sorted(idx['links'].keys())}",
                data={"links": idx["links"], "components": idx["components"]},
                simulated=True,
            )
        )

    if "safety" in topics:
        ts = time.perf_counter()
        sections.append(_render_safety_section(idx))
        think_notes.append(
            f"汇总 Reviewer 审查结果：verdict={idx['verdict'] or 'unknown'}，actions={len(idx['actions'])}，issues={len(idx['review_issues'])}。"
        )
        steps.append(
            _make_step(
                "guard-explain",
                "reviewer",
                "guard",
                "核对安全护栏分级与拦截记录",
                latency_ms=(time.perf_counter() - ts) * 1000.0,
                detail=f"verdict={idx['verdict'] or 'unknown'}, actions={len(idx['actions'])}, issues={len(idx['review_issues'])}",
                data={
                    "verdict": idx["verdict"],
                    "issue_count": len(idx["review_issues"]),
                },
                simulated=True,
            )
        )

    if "parallel" in topics:
        ts = time.perf_counter()
        sections.append(_render_parallel_section(efficiency))
        think_notes.append(
            "结合 Amdahl 串行尾段、T4 算力共享与探针尾延迟解释实际加速比。"
        )
        steps.append(
            _make_step(
                "perf-explain",
                "profiler",
                "analysis",
                "剖析串行与并行波次瓶颈",
                latency_ms=(time.perf_counter() - ts) * 1000.0,
                detail="来源：会话对比指标"
                if (efficiency and efficiency.get("speedup"))
                else "来源：归档 T4 benchmark (2.05×)",
                data={
                    "has_live_efficiency": bool(
                        efficiency and efficiency.get("speedup")
                    )
                },
                simulated=True,
            )
        )

    if "diff" in topics:
        ts = time.perf_counter()
        sections.append(_render_diffs_section(diffs, idx))
        think_notes.append(
            f"整理待审配置补丁/脚本：{len(diffs)} 项（只读展示，未应用）。"
        )
        steps.append(
            _make_step(
                "diff-inspect",
                "patcher",
                "tool",
                "读取待审配置补丁列表",
                latency_ms=(time.perf_counter() - ts) * 1000.0,
                detail=f"diffs={len(diffs)}",
                data={"diff_count": len(diffs)},
                simulated=True,
            )
        )

    if "summary" in topics:
        ts = time.perf_counter()
        sections.append(_render_summary_section(idx, scenario, report_md))
        think_notes.append("汇总黑板状态、根因与分域覆盖概况。")
        steps.append(
            _make_step(
                "report-summary",
                "reporter",
                "synthesis",
                "生成黑板报告摘要",
                latency_ms=(time.perf_counter() - ts) * 1000.0,
                detail=f"healthy={idx['healthy']}, findings={len(idx['findings_by_ref'])}",
                simulated=True,
            )
        )

    out_diffs = copy.deepcopy(diffs) if ("diff" in topics and diffs) else []
    msg_kind = (
        "compare"
        if topics == {"parallel"}
        else ("patch" if topics == {"diff"} else "followup")
    )
    header_note = "> 离线回放问答（`simulated: true`）：以下所有数值、实体与审查结论均直接读取自当前会话黑板，未调用远端 LLM。"
    content = header_note + "\n\n" + "\n\n".join(sections)
    thinking = " ".join(think_notes)
    total_ms = (time.perf_counter() - t0) * 1000.0
    steps.append(
        _make_step(
            "compose",
            "studio_reporter",
            "synthesis",
            "输出结构化追问回答",
            latency_ms=total_ms,
            detail=f"topics={sorted(t for t in topics if not t.startswith('eid:'))}",
            think=thinking,
            simulated=True,
        )
    )

    return {
        "kind": msg_kind,
        "content": content,
        "thinking": thinking,
        "steps": steps,
        "diffs": out_diffs,
        "suggestions": _build_suggestions(idx, diffs, topics),
        "simulated": True,
        "meta": {
            "mode": "offline_grounded",
            "topics": sorted(t for t in topics if not t.startswith("eid:")),
            "evidence_refs": evidence_refs,
            "scenario": scenario,
            "duration_ms": round(total_ms, 2),
            "model": "offline-blackboard-grounding (模拟)",
        },
    }


_ANCHOR_RE = re.compile(
    r"(?<![A-Za-z0-9_:/-])("
    r"proc:\d+"
    r"|disk:/[^\s，。；、,;:`'\"!?！？)\]]*"
    r"|port:\d+"
    r"|log:t[A-Za-z0-9_.-]*"
    r"|tcp:states"
    r"|t_(?:resource|disk|network|log)#\d+"
    r"|rc[1-9][0-9]*"
    r")(?![A-Za-z0-9_])"
)


def _extract_anchor_ids(text: str) -> list[str]:
    """提取需跨轮钉扎的关键证据/根因锚点（保持首次出现顺序并去重）。"""
    found: list[str] = []
    seen: set[str] = set()
    for raw in _ANCHOR_RE.findall(text or ""):
        cleaned = raw.rstrip(".,;:。，；：)")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            found.append(cleaned)
    return found


def compact_trajectory_with_stats(
    messages: list[dict[str, Any]],
    *,
    max_turns: int = 6,
    max_chars: int = 2400,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """ACON / AgentDiet 风格确定性多轮轨迹压缩，并返回压缩统计。

    保留近期两轮消息原貌；对早期消息剔除冗长代码块并将证据/根因锚点跨轮去重钉扎，
    防止 4B/8B/9B 小模型在多轮追问中丢失关键证据或撑爆上下文窗口。
    """
    filtered = [
        m
        for m in (messages or [])
        if isinstance(m, dict)
        and m.get("role") in ("user", "assistant")
        and str(m.get("content") or "").strip()
    ]
    if not filtered:
        return [], {
            "raw_chars": 0,
            "compacted_chars": 0,
            "saved_pct": 0.0,
            "turns_total": 0,
            "turns_kept": 0,
            "pinned_anchors": [],
        }

    raw_chars = sum(len(str(m["content"]).strip()) for m in filtered)
    window = filtered[-max(1, max_turns) :]
    recent_floor = max(0, len(window) - 2)

    # 先收集近期原文已包含的锚点，避免在早期压缩消息中重复钉扎相同 ID。
    seen_anchors: set[str] = set()
    for idx in range(recent_floor, len(window)):
        seen_anchors.update(_extract_anchor_ids(str(window[idx]["content"])))

    out: list[dict[str, str]] = []
    pinned_all: list[str] = []
    total = 0
    for idx in range(len(window) - 1, -1, -1):
        m = window[idx]
        role = str(m["role"])
        raw = str(m["content"]).strip()
        if idx >= recent_floor:
            text = _truncate(raw, 1200)
        else:
            # 早期助手消息剔除大段 fenced 代码块，保留首段结论与未在更近轮次重复出现的证据锚点。
            collapsed = re.sub(r"```[\s\S]*?```", "[代码块已压缩]", raw)
            collapsed = re.sub(r"\n{3,}", "\n\n", collapsed).strip()
            new_anchors = [
                aid for aid in _extract_anchor_ids(raw) if aid not in seen_anchors
            ]
            if new_anchors:
                seen_anchors.update(new_anchors)
                pinned_all.extend(new_anchors[:8])
                suffix = f"\n[钉扎证据: {', '.join(new_anchors[:8])}]"
            else:
                suffix = ""
            text = _truncate(collapsed, 260) + suffix
        if total + len(text) > max_chars and out:
            break
        out.append({"role": role, "content": text})
        total += len(text)

    out.reverse()
    compacted_chars = sum(len(item["content"]) for item in out)
    saved_pct = (
        round(max(0.0, (raw_chars - compacted_chars) / raw_chars * 100.0), 1)
        if raw_chars > 0
        else 0.0
    )
    stats = {
        "raw_chars": raw_chars,
        "compacted_chars": compacted_chars,
        "saved_pct": saved_pct,
        "turns_total": len(filtered),
        "turns_kept": len(out),
        "pinned_anchors": list(dict.fromkeys(pinned_all)),
    }
    return out, stats


def compact_trajectory(
    messages: list[dict[str, Any]],
    *,
    max_turns: int = 6,
    max_chars: int = 2400,
) -> list[dict[str, str]]:
    """ACON / AgentDiet 风格确定性多轮轨迹压缩：保留近期对话原貌，裁剪早期冗长代码块与表格。"""
    compacted, _ = compact_trajectory_with_stats(
        messages, max_turns=max_turns, max_chars=max_chars
    )
    return compacted


def build_followup_system_prompt(
    board: dict[str, Any],
    report_md: str,
    diffs: list[dict[str, Any]],
    *,
    max_chars: int = 4500,
) -> str:
    """为真实 LLM 多轮追问构造防幻觉、紧凑令牌预算的系统提示词（ACON / AgentDiet 轨迹压缩）。"""
    idx = _index_board(board)

    # 仅保留紧凑 evidence_id -> kv 索引与根因摘要，避免冗长重复字段撑爆 4B/8B/9B 窗口。
    ev_kv_lines: list[str] = []
    for ref, row in idx["findings_by_ref"].items():
        kv_str = ",".join(f"{k}={v}" for k, v in list(row["kv"].items())[:8])
        ev_str = ",".join(row["evidence"][:4])
        ev_kv_lines.append(
            f"{ref}|{row['severity']}|{ev_str}|{kv_str or _truncate(row['detail'], 90)}"
        )

    rc_lines = [
        f"{rc.get('id', 'rc?')}(c={float(rc.get('confidence', 0.0)):.2f}):{_truncate(str(rc.get('summary') or ''), 110)}[{','.join(rc.get('findings') or [])}]"
        for rc in idx["root_causes"][:4]
    ]
    compact_links = json.dumps(
        idx["links"], ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )
    action_lines = [
        f"{act.get('risk', 'unverified')}:{_truncate(str(act.get('cmd') or ''), 100)}"
        for act in idx["actions"][:8]
    ]
    issue_lines = [
        f"{it.get('target', '')}:{_truncate(str(it.get('problem') or ''), 80)}"
        for it in idx["review_issues"][:6]
    ]
    diff_lines = [
        f"{d.get('path', '')}[{d.get('risk', 'confirm')},{d.get('source', 'template')}]:{_truncate(str(d.get('summary') or ''), 80)}"
        for d in (diffs or [])[:8]
        if isinstance(d, dict)
    ]

    report_cap = 1600 if not idx["has_board"] else 500
    report_excerpt = _truncate((report_md or "").strip(), report_cap) or "（无）"

    # 静态系统指令与约束固定在最前，便于 vLLM prefix caching 跨多轮复用 KV。
    blocks = [
        "你是 CoAgentOS Studio 的系统故障诊断追问助手。请用简洁、准确的中文 Markdown 回答用户。",
        "严格约束：",
        "1. 只能依据下方黑板证据、审查记录、报告摘要与补丁清单作答；黑板中不存在的指标、PID、端口、日志内容、命令或补丁必须明确说明“当前黑板未记录”，严禁编造。",
        "2. 保留原始证据 ID（如 proc:9005、disk:/...、port:18080、tcp:states、log:t1、t_log#0）以及风险等级（safe / confirm / deny / unverified）。",
        "3. 解释根因归并时，仅引用真实存在的跨域实体连边（pid/unit/port/path-tree）；devin-remote 与 sudo 已作为噪音排除。",
        "4. 所有建议命令与配置补丁均尚未执行/应用，回答中不得表述为“已修复”或“已执行”。",
        f"健康负对照: {idx['healthy']} | 任务状态: {idx['job'].get('status', 'unknown')} | 审查结论: {idx['verdict'] or 'unknown'}",
        "证据索引(ref|sev|evidence|kv):\n"
        + ("\n".join(ev_kv_lines) if ev_kv_lines else "（无异常发现）"),
        f"跨域实体关联: {_truncate(compact_links, 600)}",
        "根因:\n" + ("\n".join(rc_lines) if rc_lines else "（无）"),
        "建议命令(risk:cmd):\n"
        + ("\n".join(action_lines) if action_lines else "（无）"),
        "审查意见:\n" + ("\n".join(issue_lines) if issue_lines else "（无）"),
        "待审补丁:\n" + ("\n".join(diff_lines) if diff_lines else "（无）"),
        f"报告摘录:\n{report_excerpt}",
    ]
    prompt = "\n\n".join(blocks)
    if len(prompt) > max_chars:
        # 若仍超预算，优先裁剪报告摘录与长行，保留核心证据索引和约束头
        core_blocks = blocks[:-1]
        trimmed = "\n\n".join(core_blocks)
        return _truncate(trimmed, max_chars)
    return prompt


class SessionStore:
    """基于本地 JSON 文件的线程安全多轮诊断会话存储。"""

    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _resolve_path(self, session_id: str) -> Path | None:
        if not isinstance(session_id, str) or not _SESSION_ID_RE.match(session_id):
            return None
        candidate = (self.base_dir / f"{session_id}.json").resolve()
        if candidate.parent != self.base_dir.resolve():
            return None
        return candidate

    def _read_unlocked(self, session_id: str) -> dict[str, Any] | None:
        path = self._resolve_path(session_id)
        if path is None or not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _write_unlocked(self, session: dict[str, Any]) -> None:
        path = self._resolve_path(session["id"])
        if path is None:
            raise ValueError(f"非法 session_id: {session.get('id')!r}")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.stem}.{uuid.uuid4().hex[:8]}.tmp")
        payload = json.dumps(session, ensure_ascii=False, indent=2)
        try:
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, path)
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise

    @staticmethod
    def _summarize(session: dict[str, Any]) -> dict[str, Any]:
        messages = session.get("messages") or []
        assistant_msgs = [
            m for m in messages if isinstance(m, dict) and m.get("role") == "assistant"
        ]
        turn_count = sum(
            1 for m in messages if isinstance(m, dict) and m.get("role") == "user"
        )
        simulated = (
            bool(assistant_msgs[-1].get("simulated", False))
            if assistant_msgs
            else session.get("mode", "replay_mock") == "replay_mock"
        )
        return {
            "id": session.get("id", ""),
            "title": session.get("title", "未命名会话"),
            "status": session.get("status", "idle"),
            "turn_count": turn_count,
            "updated_at": session.get("updated_at", ""),
            "created_at": session.get("created_at", ""),
            "scenario": session.get("scenario", ""),
            "mode": session.get("mode", "replay_mock"),
            "last_bundle_id": session.get("last_bundle_id"),
            "simulated": simulated,
        }

    def create_session(
        self,
        title: str = "新诊断会话",
        scenario: str = "composed",
        mode: str = "replay_mock",
        status: str = "idle",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        if mode not in VALID_MODES:
            raise ValueError(f"非法 mode: {mode!r}，可选 {sorted(VALID_MODES)}")
        if status not in VALID_STATUSES:
            raise ValueError(f"非法 status: {status!r}，可选 {sorted(VALID_STATUSES)}")
        sid = session_id or _new_session_id()
        if self._resolve_path(sid) is None:
            raise ValueError(f"非法 session_id: {sid!r}")
        now = _utc_now_iso()
        session: dict[str, Any] = {
            "id": sid,
            "title": (title or "新诊断会话").strip()[:120],
            "created_at": now,
            "updated_at": now,
            "scenario": str(scenario or "composed"),
            "mode": mode,
            "status": status,
            "messages": [],
            "last_bundle_id": None,
            "latest_board": {},
            "latest_diffs": [],
            "latest_report_md": "",
            "latest_efficiency": None,
        }
        with self._lock:
            self._write_unlocked(session)
        return copy.deepcopy(session)

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self.base_dir.exists():
                return []
            items: list[dict[str, Any]] = []
            for path in self.base_dir.glob("*.json"):
                if path.name.startswith("."):
                    continue
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(data, dict) and data.get("id"):
                    items.append(self._summarize(data))
        items.sort(
            key=lambda s: (
                s.get("updated_at", ""),
                s.get("created_at", ""),
                s.get("id", ""),
            ),
            reverse=True,
        )
        return items

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            data = self._read_unlocked(session_id)
        return copy.deepcopy(data) if data is not None else None

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            path = self._resolve_path(session_id)
            if path is None or not path.exists():
                return False
            path.unlink()
            return True

    def append_message(self, session_id: str, msg: dict[str, Any]) -> dict[str, Any]:
        normalized = _normalize_message(msg)
        with self._lock:
            session = self._read_unlocked(session_id)
            if session is None:
                raise KeyError(f"会话不存在: {session_id}")
            session.setdefault("messages", []).append(normalized)
            session["updated_at"] = _utc_now_iso()
            self._write_unlocked(session)
        return copy.deepcopy(normalized)

    def update_session(self, session_id: str, **fields: Any) -> dict[str, Any]:
        invalid = set(fields) - MUTABLE_SESSION_FIELDS
        if invalid:
            raise ValueError(f"不允许更新会话字段: {sorted(invalid)}")
        if "mode" in fields and fields["mode"] not in VALID_MODES:
            raise ValueError(f"非法 mode: {fields['mode']!r}")
        if "status" in fields and fields["status"] not in VALID_STATUSES:
            raise ValueError(f"非法 status: {fields['status']!r}")
        with self._lock:
            session = self._read_unlocked(session_id)
            if session is None:
                raise KeyError(f"会话不存在: {session_id}")
            for key, value in fields.items():
                if key == "messages":
                    session["messages"] = [_normalize_message(m) for m in (value or [])]
                else:
                    session[key] = copy.deepcopy(value)
            session["updated_at"] = _utc_now_iso()
            self._write_unlocked(session)
        return copy.deepcopy(session)

    def update_message(
        self, session_id: str, msg_id: str, patch: dict[str, Any]
    ) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise ValueError("patch 必须是 dict")
        with self._lock:
            session = self._read_unlocked(session_id)
            if session is None:
                raise KeyError(f"会话不存在: {session_id}")
            messages = session.get("messages") or []
            target = next(
                (m for m in messages if isinstance(m, dict) and m.get("id") == msg_id),
                None,
            )
            if target is None:
                raise KeyError(f"消息不存在: {session_id}/{msg_id}")
            for key, value in patch.items():
                if key == "id":
                    continue
                if (
                    key == "meta"
                    and isinstance(value, dict)
                    and isinstance(target.get("meta"), dict)
                ):
                    merged_meta = dict(target["meta"])
                    merged_meta.update(copy.deepcopy(value))
                    target["meta"] = merged_meta
                elif key == "steps" and isinstance(value, list):
                    sim = bool(patch.get("simulated", target.get("simulated", False)))
                    target["steps"] = [
                        _normalize_step(item, idx, sim)
                        for idx, item in enumerate(value, 1)
                        if isinstance(item, dict)
                    ]
                else:
                    target[key] = copy.deepcopy(value)
            session["updated_at"] = _utc_now_iso()
            self._write_unlocked(session)
        return copy.deepcopy(target)


__all__ = [
    "SessionStore",
    "answer_followup_offline",
    "build_followup_system_prompt",
    "classify_user_intent",
    "compact_trajectory",
    "compact_trajectory_with_stats",
]
