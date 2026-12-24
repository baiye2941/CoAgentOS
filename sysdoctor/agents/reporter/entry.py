"""Reporter —— 用确定性模板生成最终报告。

这里故意不让模型自由写整份报告：报告是评审证据，最重要的性质是可追溯。
模型可以负责诊断，落地成文档时必须按黑板里的结构化结果渲染。
"""

from sysdoctor_core.base import BaseAgent
from sysdoctor_core.bus import Msg

ANALYSIS_TASKS = ("t_resource", "t_disk", "t_network", "t_log")


class ReporterAgent(BaseAgent):
    """报告者：只搬运已验证事实，不新增系统事实。"""

    def handle(self, msg: Msg) -> dict:
        if msg.kind != "task":
            return {
                "status": "failed",
                "need": f"Reporter 只处理 task，收到 {msg.kind}",
            }

        diagnosis = self.bus.get_result("t_diag") or {}
        review = self.bus.get_result("t_review") or {}
        analyses = {tid: self.bus.get_result(tid) for tid in ANALYSIS_TASKS}
        question = msg.body.get("question", "")
        summary = self.summary(diagnosis)
        markdown = self.render(question, analyses, diagnosis, review, summary=summary)
        return {
            "status": "ok",
            "summary": summary,
            "markdown": markdown,
        }

    @staticmethod
    def summary(diagnosis: dict) -> str:
        causes = diagnosis.get("root_causes") or []
        if not causes:
            # healthy 只能由 Diagnoser 的 no_anomaly 快路径设置；普通空结果仍表示证据不足，
            # 这样健康巡检和诊断失败在报告里不会长得一样。
            return (
                "未发现需要处理的异常。"
                if diagnosis.get("healthy")
                else "未形成有证据支持的根因。"
            )
        # 多根因不能只复述第一条，否则结论摘要会漏掉独立磁盘/网络根因。
        # dict.fromkeys 保持顺序去重，避免同一摘要被重复拼接。
        summaries = (cause.get("summary", "") for cause in causes)
        return (
            "；".join(dict.fromkeys(text for text in summaries if text))
            or "未形成有证据支持的根因。"
        )

    def render(
        self,
        question: str,
        analyses: dict,
        diagnosis: dict,
        review: dict,
        *,
        summary: str | None = None,
    ) -> str:
        """渲染 Markdown。所有事实都来自黑板，不调用模型。"""
        summary_text = self.summary(diagnosis) if summary is None else summary
        lines = [
            "# SysDoctor 诊断报告",
            "",
            "## 用户问题",
            question or "（未记录）",
            "",
            "## 结论摘要",
            summary_text,
            "",
            "## 根因与证据",
        ]

        for cause in diagnosis.get("root_causes") or []:
            refs = "、".join(cause.get("findings") or [])
            confidence = cause.get("confidence", 0)
            lines.append(
                f"- **{cause.get('id', 'rc?')}**：{cause.get('summary', '')}（置信度 {confidence:.2f}；证据：{refs}）"
            )
        if not diagnosis.get("root_causes"):
            lines.append(
                "- 四个领域均未发现需要处理的异常。"
                if diagnosis.get("healthy")
                else "- 未形成有证据支持的根因。"
            )

        observations = diagnosis.get("observations") or []
        if observations:
            lines += ["", "## 其他观察"]
            for item in observations:
                refs = "、".join(item.get("findings") or [])
                lines.append(
                    f"- {item.get('summary', '')}（证据：{refs}；只有单域证据，未升级为主要根因）"
                )

        lines += ["", "## 建议操作（尚未执行）"]
        actions = diagnosis.get("actions") or []
        for action in actions:
            risk = action.get("risk", "unverified")
            lines.append(
                f"- `{action.get('cmd', '')}` — {action.get('purpose', '未说明用途')}（风险：{risk}）"
            )
        if not actions:
            lines.append(
                "- 无。" if diagnosis.get("healthy") else "- 无；需要人工继续收集证据。"
            )

        lines += ["", "## 审查结果"]
        verdict = review.get("verdict", "unknown")
        lines.append(f"- 审查结论：{verdict}")
        for issue in review.get("issues") or []:
            lines.append(
                f"- {issue.get('target', '')}: {issue.get('problem', '')}；建议：{issue.get('suggest', '无')}"
            )

        lines += ["", "## 领域发现"]
        for tid, result in analyses.items():
            lines.append(f"### {tid}")
            if not result or result.get("status") != "ok":
                lines.append("- 分析失败或无结果。")
                continue
            for index, item in enumerate(result.get("findings") or []):
                evidence = "、".join(item.get("evidence") or [])
                lines.append(
                    f"- `{tid}#{index}` [{item.get('severity')}] {item.get('title')}；证据：{evidence}；{item.get('detail', '')}"
                )
            if not result.get("findings"):
                lines.append("- 未发现异常。")
            omitted = result.get("omitted_anomalies") or []
            if omitted:
                # 截断是采集侧有意降级，不是模型漏报；报告必须明说，
                # 否则读者会把未分析的证据误认为不存在。
                lines.append(
                    f"- 另有 {len(omitted)} 条低优先级异常未进入本轮定级：{'、'.join(omitted)}。"
                )

        lines += [
            "",
            "## 声明",
            "本报告中的证据 id 均来自 sysprobe 实际输出；建议命令未在本流程中执行。",
        ]
        return "\n".join(lines) + "\n"
