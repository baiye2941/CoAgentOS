"""智能体基类：固定「收信 → 处理 → 写黑板 → 回信」流水线与证据白名单护栏。"""

import contextvars
import json
import os
import re
import threading
import time
from typing import Any, ClassVar

from tools.sysprobe import client

from sysdoctor_core.bus import Bus, Msg
from sysdoctor_core.llm import _estimate_tokens, chat_json
from sysdoctor_core.schemas import (
    MAX_ANALYSIS_ITEMS,
    Answer,
    Cap,
    Finding,
    Findings,
    SeverityReport,
)

_STOP_KIND = "__stop__"
_ANALYST_ARGS = ("target", "since")
_FOCUS_TOKEN_RE = re.compile(r"[a-zA-Z0-9_./:-]{2,}|[\u4e00-\u9fff]{2,}")


class BaseAgent:
    """独立收信线程基类；子类仅需实现 handle()。"""

    def __init__(
        self, name: str, bus: Bus | None = None, *, timeout: float = 120.0, chat_fn=None
    ) -> None:
        # 参数顺序 name 在前以兼容 Cerebrum AgentRunner(agent_class(agent_name))
        self.name = name
        self.bus = bus if bus is not None else Bus(os.devnull)
        self.timeout = timeout
        self.chat_fn = chat_fn
        # 必须在 __init__ 注册收件箱，避免 start() 前到达的消息落入临时队列
        self.bus.register(name)
        self._thread: threading.Thread | None = None

    def _call_chat_json(self, *args, **kwargs):
        fn = self.chat_fn if self.chat_fn is not None else chat_json
        return fn(*args, **kwargs)

    def start(self) -> threading.Thread:
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        # copy_context 让 caller 线程绑定的 LLM 遥测 ContextVar 透传至 agent 工作线程
        ctx = contextvars.copy_context()
        thread = threading.Thread(
            target=ctx.run, args=(self.serve,), name=self.name, daemon=True
        )
        self._thread = thread
        thread.start()
        self.bus.log("agent_start", name=self.name)
        return thread

    def stop(self, wait: float = 2.0) -> None:
        self.bus.send(Msg(self.name, self.name, _STOP_KIND, {}))
        if self._thread is not None:
            self._thread.join(timeout=wait)

    def serve(self) -> None:
        while True:
            msg = self.bus.recv(self.name)
            if msg.kind == _STOP_KIND:
                break
            self._run_task(msg)
        self.bus.log("agent_stop", name=self.name)

    def _run_task(self, msg: Msg) -> None:
        self.bus.log("task_start", id=msg.id, frm=msg.sender, kind=msg.kind)
        task_id = msg.body.get("task_id") if isinstance(msg.body, dict) else None

        try:
            result = self.handle(msg)
        except Exception as exc:
            # 异常统一收敛为 failed 响应，防止收信线程退出导致上游永久超时
            result = {"status": "failed", "need": f"处理失败：{exc}"[:300]}
            self.bus.log("task_error", id=msg.id, kind=msg.kind, err=str(exc)[:300])

        if not isinstance(result, dict):
            result = {
                "status": "failed",
                "need": f"handle() 必须返回 dict，实际是 {type(result).__name__}",
            }

        if task_id:
            # 固定顺序：先写黑板再回信，回信只携带 task_id 与状态
            self.bus.put_result(task_id, result)
            self.bus.log("board_put", task_id=task_id)
            reply_body = {"task_id": task_id, "status": result.get("status", "ok")}
        else:
            reply_body = result

        self.bus.reply(msg, reply_body)
        self.bus.log("task_end", id=msg.id, status=reply_body.get("status", "ok"))

    def handle(self, msg: Msg) -> dict:
        raise NotImplementedError(f"{type(self).__name__} 必须实现 handle()")

    def run(self, task_input: str) -> dict:
        """Cerebrum 单智能体调试入口。"""
        return self.handle(Msg("user", self.name, "task", {"task_input": task_input}))


class AnalystAgent(BaseAgent):
    """领域分析员基类：采集 → 模型严重度定级 → 确定性证据校验与字段回填。"""

    SUB: ClassVar[str]
    CAP: ClassVar[Cap]
    SYSTEM: ClassVar[str]
    ARGS: ClassVar[tuple[str, ...]] = _ANALYST_ARGS

    def __init__(self, name: str, bus=None, **kwargs) -> None:
        super().__init__(name, bus, **kwargs)
        # 单任务内缓存探针结果供追问复用，避免重复采样（只缓存成功结果）
        self._probe_cache: dict[tuple, dict] = {}

    def handle(self, msg: Msg) -> dict:
        if msg.kind not in {"task", "ask"}:
            return {
                "status": "failed",
                "findings": [],
                "need": f"不支持的消息类型：{msg.kind}（当前只处理 task/ask）",
            }

        data = self.collect(msg)
        if not client.check(data):
            return {
                "status": "failed",
                "findings": [],
                "need": data.get("error", "探针采集失败"),
            }

        allowed = self._collect_ids(data)

        if msg.kind == "ask":
            answer, dropped = self.answer(msg.body, data, allowed)
            if dropped:
                self.bus.log(
                    "evidence_dropped", name=self.name, evidence_dropped=dropped
                )
            return answer.model_dump()

        _, omitted_ids = self._bounded_anomaly_ids(data)
        found = self.analyze(msg.body, data)
        analysis_allowed = self._analysis_ids(data, allowed)
        clean, stats = self.validate_evidence(found, analysis_allowed, data)

        if stats["findings_dropped"] or stats["evidence_dropped"]:
            self.bus.log("evidence_dropped", name=self.name, **stats)

        out = clean.model_dump()
        if omitted_ids:
            out["omitted_anomalies"] = omitted_ids
        out["evidence_map"] = self._entity_map(data)
        return out

    def collect(self, msg: Msg) -> dict:
        # 过滤空字符串参数，避免触发 client SAFE_ARG 最小长度校验
        kwargs = {key: msg.body[key] for key in self.ARGS if msg.body.get(key)}
        key = (self.SUB, tuple(sorted(kwargs.items())))
        if msg.kind == "task":
            self._probe_cache.clear()
        if msg.kind == "ask" and key in self._probe_cache:
            self.bus.log("probe_cache_hit", name=self.name, sub=self.SUB)
            return self._probe_cache[key]

        started = time.perf_counter()
        data = client.probe(self.SUB, **kwargs)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        ok = client.check(data)
        is_replay = bool(
            client.current_replay()
            if hasattr(client, "current_replay")
            else client.REPLAY
        )
        self.bus.log(
            "probe_done",
            name=self.name,
            sub=self.SUB,
            ok=ok,
            latency_ms=latency_ms,
            items=len(data.get("items") or []) if isinstance(data, dict) else 0,
            anomalies=len(data.get("anomalies") or []) if isinstance(data, dict) else 0,
            replay=is_replay,
            error="" if ok else str(data.get("error", ""))[:160],
        )

        if ok:
            if len(self._probe_cache) >= 8:
                self._probe_cache.clear()
            self._probe_cache[key] = data
        else:
            # 失败不得命中旧缓存
            self._probe_cache.pop(key, None)
        return data

    def analyze(self, task: dict, data: dict) -> Findings:
        """模型仅对 anomalies 输出 severity；title/detail/evidence 由确定性代码组装。"""
        anomaly_ids, omitted_ids = self._bounded_anomaly_ids(data)
        if not anomaly_ids:
            return Findings(status="ok", findings=[])

        expected = len(anomaly_ids)
        anomaly_set = set(anomaly_ids)
        focused = dict(data)
        focused["anomalies"] = anomaly_ids
        # 剔除非异常项与 entities 字段以压缩 prefill token；evidence_map 仍从完整 data 提取
        focused_items = [
            {k: v for k, v in item.items() if k != "entities"}
            for item in (data.get("items") or [])
            if isinstance(item, dict) and item.get("id") in anomaly_set
        ]
        focused["items"] = focused_items
        hidden = len(data.get("items") or []) - len(focused_items)

        rendered, pack_stats = self.pack_context(
            task, focused, max_chars=6000, drop_samples=True
        )
        self.bus.log("context_packed", name=self.name, sub=self.SUB, **pack_stats)
        user = rendered + (
            f"\n【输入视图】已省略 {hidden} 条非异常 items；你只需给列出的 anomalies 定级。"
            f"\n【输出数量】anomalies 共 {expected} 条，severities 必须恰好 {expected} 项，顺序一一对应。"
        )
        if omitted_ids:
            user += f"\n【截断说明】另有 {len(omitted_ids)} 条 anomalies 未送入本次定级；不要为它们输出 severity。"

        def check_count(report: SeverityReport) -> str | None:
            return (
                None
                if len(report.severities) == expected
                else f"severities 长度 {len(report.severities)} 必须等于 anomalies 数量 {expected}"
            )

        report = self._call_chat_json(
            self.name,
            self.SYSTEM,
            user,
            SeverityReport,
            temperature=0.0,
            max_tokens=80,
            retries=1,
            check=check_count,
        )
        findings = [
            Finding(title="", severity=severity, evidence=[eid], detail="")
            for eid, severity in zip(anomaly_ids, report.severities)
        ]
        return Findings(status="ok", findings=findings)

    def answer(self, body: dict, data: dict, allowed: set[str]) -> tuple[Answer, int]:
        rendered, pack_stats = self.pack_context(
            body,
            data,
            max_chars=6000,
            drop_samples=True,
            prune_tier3_entities=True,
        )
        self.bus.log("context_packed", name=self.name, sub=self.SUB, **pack_stats)
        found = self._call_chat_json(
            self.name,
            self.SYSTEM,
            rendered
            + "\n\n这是一次追问。请输出 Answer JSON：answer 用一两句话回答 question；evidence 只列本次探针输出中真实出现的 id，没有就留空。",
            Answer,
            temperature=0.0,
            max_tokens=300,
        )
        good = [eid for eid in found.evidence if eid in allowed]
        return found.model_copy(update={"evidence": good}), len(found.evidence) - len(
            good
        )

    def validate_evidence(
        self, found: Findings, allowed: set[str], data: dict | None = None
    ) -> tuple[Findings, dict]:
        """剔除不在 allowed 白名单中的证据与重复项；零发现时保持 status='ok'。"""
        kept: list[Finding] = []
        stats = {"findings_dropped": 0, "evidence_dropped": 0, "duplicates_dropped": 0}
        used_evidence: set[str] = set()
        index = self._items_by_id(data or {})

        for item in found.findings:
            good = [eid for eid in item.evidence if eid in allowed]
            stats["evidence_dropped"] += len(item.evidence) - len(good)
            if not good:
                stats["findings_dropped"] += 1
                continue
            if used_evidence & set(good):
                stats["duplicates_dropped"] += 1
                continue
            used_evidence.update(good)

            detail = self._detail_for(good, data or {}, _index=index)
            title = self._title_for(good, data or {}, _index=index) or item.title
            kept.append(
                item.model_copy(
                    update={"evidence": good, "detail": detail, "title": title}
                )
            )

        clean = found.model_copy(update={"findings": kept})
        # status 表示分析链路是否成功，不代表主机是否健康
        normalized_need = clean.need if clean.status == "need_info" else ""
        clean = clean.model_copy(update={"status": "ok", "need": normalized_need})
        return clean, stats

    @staticmethod
    def _items_by_id(data: dict) -> dict[str, dict]:
        return {
            item["id"]: item
            for item in (data.get("items") or [])
            if isinstance(item, dict) and item.get("id")
        }

    @staticmethod
    def _title_for(
        evidence: list[str], data: dict, *, _index: dict[str, dict] | None = None
    ) -> str:
        items = _index if _index is not None else AnalystAgent._items_by_id(data)
        first = items.get(evidence[0], {}) if evidence else {}
        if "mount" in first:
            metric = (
                "inode"
                if float(first.get("inode_pct") or 0) > float(first.get("use_pct") or 0)
                else "空间"
            )
            return f"{first['mount']} {metric}使用率异常"
        if "pid" in first:
            return f"{first.get('comm', '未知进程')} 进程资源异常"
        if "load1" in first:
            return "系统负载异常"
        if "use_pct" in first and "total_gb" in first:
            return "内存使用率异常"
        if "close_wait" in first or "time_wait" in first:
            return "TCP 连接状态异常"
        if "listening" in first:
            return f"{first.get('comm', '未知进程')} 端口连接异常"
        if "count" in first and "unit" in first:
            return f"{first['unit']} 错误日志高频"
        return ""

    @staticmethod
    def _detail_for(
        evidence: list[str], data: dict, *, _index: dict[str, dict] | None = None
    ) -> str:
        items = _index if _index is not None else AnalystAgent._items_by_id(data)
        chunks = []
        for eid in evidence:
            item = items.get(eid) or {}
            facts = [
                f"{key}={value}"
                for key, value in item.items()
                if key not in {"id", "entities", "sample", "template"}
                and isinstance(value, (str, int, float, bool))
            ][:8]
            if facts:
                chunks.append(f"{eid}: " + "; ".join(facts))
        return "；".join(chunks)

    @staticmethod
    def _entity_map(data: dict) -> dict[str, list[str]]:
        return {
            item["id"]: list(item.get("entities") or [])
            for item in (data.get("items") or [])
            if isinstance(item, dict) and item.get("id")
        }

    @staticmethod
    def _bounded_anomaly_ids(data: dict) -> tuple[list[str], list[str]]:
        all_ids = list(data.get("anomalies") or [])
        return all_ids[:MAX_ANALYSIS_ITEMS], all_ids[MAX_ANALYSIS_ITEMS:]

    @staticmethod
    def _analysis_ids(data: dict, allowed: set[str]) -> set[str]:
        if "anomalies" not in data:
            return allowed
        return allowed & set(data.get("anomalies") or [])

    @staticmethod
    def _collect_ids(node: Any) -> set[str]:
        found: set[str] = set()
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "id" and isinstance(value, str):
                    found.add(value)
                else:
                    found |= AnalystAgent._collect_ids(value)
        elif isinstance(node, list):
            for item in node:
                found |= AnalystAgent._collect_ids(item)
        return found

    @staticmethod
    def _canonical_json(obj: Any) -> str:
        """确定性紧凑 JSON（sort_keys=True），最大化 vLLM 前缀 KV 缓存命中稳定性。"""
        return json.dumps(
            obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )

    @staticmethod
    def _focus_tokens(task: dict) -> set[str]:
        raw = " ".join(str(task.get(k) or "") for k in ("focus", "question"))
        return {tok.lower() for tok in _FOCUS_TOKEN_RE.findall(raw)}

    @staticmethod
    def _slim_item(item: dict, *, drop_samples: bool, drop_entities: bool) -> dict:
        out = dict(item)
        if drop_samples and "samples" in out:
            samples = out.pop("samples")
            if "sample" not in out and isinstance(samples, list) and samples:
                out["sample"] = str(samples[0])[:160]
        if (
            drop_samples
            and isinstance(out.get("sample"), str)
            and len(out["sample"]) > 160
        ):
            out["sample"] = out["sample"][:160]
        if drop_entities and "entities" in out:
            out.pop("entities", None)
        return out

    @classmethod
    def _item_tier(
        cls, item: Any, target: str, anomalies: set[str], focus_tokens: set[str]
    ) -> int:
        """计算证据项裁剪优先级：0=target 命中，1=anomaly，2=focus/question 关键词命中，3=普通项。"""
        if not isinstance(item, dict):
            return 3
        eid = str(item.get("id") or "")
        if target and eid == target:
            return 0
        if eid and eid in anomalies:
            return 1
        if focus_tokens:
            haystack_parts = [eid]
            for val in item.values():
                if isinstance(val, (str, int, float)):
                    haystack_parts.append(str(val))
                elif isinstance(val, list):
                    haystack_parts.extend(
                        str(x) for x in val[:16] if isinstance(x, (str, int, float))
                    )
            haystack = " ".join(haystack_parts).lower()
            if any(tok in haystack for tok in focus_tokens):
                return 2
        return 3

    @classmethod
    def pack_context(
        cls,
        task: dict,
        data: dict,
        max_chars: int = 6000,
        *,
        drop_samples: bool = True,
        prune_tier3_entities: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        """按优先级分层压缩探针上下文，输出 ``(rendered_text, pack_stats)``。

        相比盲目的“前 N 条截断”，确保 target 与异常项即使位于列表末尾也不会被预算裁掉；
        使用 ``sort_keys=True`` 规范化 JSON 以提高 KV prefix 复用率。
        """
        raw_evidence = cls._canonical_json(data)
        raw_task = cls._canonical_json(task)
        raw_chars = len(raw_evidence) + len(raw_task)

        items = data.get("items")
        anomalies = set(str(x) for x in (data.get("anomalies") or []))
        target = str(task.get("target") or "")
        focus_tokens = cls._focus_tokens(task)

        note = ""
        trimmed = data
        items_total = len(items) if isinstance(items, list) else 0
        items_kept = items_total
        anomalies_total = len(anomalies)
        strategy = "canonical_full"

        if isinstance(items, list):
            ranked = [
                (cls._item_tier(item, target, anomalies, focus_tokens), idx, item)
                for idx, item in enumerate(items)
            ]
            # 先按预算检查是否需要降载（samples / tier3 entities）
            slim_items = [
                cls._slim_item(
                    item,
                    drop_samples=False,
                    drop_entities=False,
                )
                if isinstance(item, dict)
                else item
                for item in items
            ]
            # 对照原始序列化长度判断是否超预算（同时覆盖单条超大 samples 字段）。
            full_size = sum(len(cls._canonical_json(x)) for x in slim_items)
            needs_compaction = full_size > max_chars

            if needs_compaction:
                strategy = "priority_ranked"
                ranked.sort(key=lambda row: (row[0], row[1]))
                if drop_samples or prune_tier3_entities:
                    ranked_slim = [
                        (
                            tier,
                            idx,
                            cls._slim_item(
                                item,
                                drop_samples=drop_samples,
                                drop_entities=prune_tier3_entities and tier == 3,
                            )
                            if isinstance(item, dict)
                            else item,
                        )
                        for tier, idx, item in ranked
                    ]
                    if drop_samples:
                        strategy = "priority_slim_samples"
                    if prune_tier3_entities:
                        strategy = "priority_prune_tier3_entities"
                else:
                    ranked_slim = ranked

                kept_rows: list[tuple[int, int, Any]] = []
                used = 0
                for tier, idx, item in ranked_slim:
                    size = len(cls._canonical_json(item))
                    if kept_rows and used + size > max_chars:
                        # 尽量保住全部 Tier 0/1：已按 tier 升序排列，普通项不会挤占异常项
                        break
                    kept_rows.append((tier, idx, item))
                    used += size

                # 在保留集合内部维持原始顺序，避免干扰依赖顺序的 Severities 对齐语义
                kept_rows.sort(key=lambda row: row[1])
                kept = [row[2] for row in kept_rows]
                items_kept = len(kept)
                trimmed = dict(data)
                trimmed["items"] = kept
                if items_kept < items_total:
                    note = f"\n（证据共 {items_total} 条，按 target>异常>focus>普通 优先级保留 {items_kept} 条）"

        evidence_text = cls._canonical_json(trimmed)
        kept_items = trimmed.get("items") if isinstance(trimmed, dict) else None
        kept_eids = {
            str(x.get("id") or "")
            for x in (kept_items if isinstance(kept_items, list) else [])
            if isinstance(x, dict)
        }
        anomalies_kept = len(anomalies & kept_eids) if anomalies else 0
        packed_chars = len(evidence_text) + len(raw_task)
        raw_tok = _estimate_tokens(raw_evidence + raw_task)
        packed_tok = _estimate_tokens(evidence_text + raw_task)
        saved_pct = (
            round((raw_chars - packed_chars) / raw_chars * 100.0, 2)
            if raw_chars
            else 0.0
        )

        rendered = (
            f"任务：{raw_task}\n\n"
            f"探针输出：\n{evidence_text}{note}\n\n"
            "请只输出 JSON，不要解释；只能使用输入中的事实，不得编造。"
        )
        return rendered, {
            "raw_chars": raw_chars,
            "packed_chars": packed_chars,
            "raw_tokens_est": raw_tok,
            "packed_tokens_est": packed_tok,
            "saved_pct": saved_pct,
            "items_total": items_total,
            "items_kept": items_kept,
            "anomalies_total": anomalies_total,
            "anomalies_kept": anomalies_kept,
            "strategy": strategy,
        }

    @classmethod
    def _render(cls, task: dict, data: dict, max_chars: int = 6000) -> str:
        """向后兼容封装：返回按优先级与规范化 JSON 打包后的提示文本。"""
        rendered, _ = cls.pack_context(task, data, max_chars=max_chars)
        return rendered
