"""智能体间共享的 Pydantic v2 严格数据契约。"""

from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Cap = Literal["cpu_mem", "disk", "network", "log"]
CAPS = frozenset({"cpu_mem", "disk", "network", "log"})

# 约束为合法的 "任务#序号" 引用与 "rcN" 编号（同步进入 strict JSON Schema）
EvidenceRef = Annotated[str, Field(pattern=r"^t_(resource|disk|network|log)#[0-9]+$")]
RootCauseId = Annotated[str, Field(pattern=r"^rc[1-9][0-9]*$")]

MAX_ANALYSIS_ITEMS = 8


class StrictModel(BaseModel):
    """模型输出基类：extra='forbid' 严格禁止契约外字段（与探针宽容策略相反）。"""

    model_config = ConfigDict(extra="forbid")
    PROMPT_OMIT: ClassVar[frozenset[str]] = frozenset()


class Subtask(StrictModel):
    """Planner 拆解的单个子任务。"""

    id: str
    capability: Cap
    focus: str = Field(default="", max_length=100)
    depends_on: list[str] = Field(default_factory=list)


class Plan(StrictModel):
    """Planner 完整计划（1~6 个子任务）。"""

    subtasks: list[Subtask] = Field(min_length=1, max_length=6)


class Finding(StrictModel):
    """单条领域异常发现；evidence 至少包含 1 个真实探针 ID。"""

    title: str = Field(max_length=80)
    severity: Literal["high", "medium", "low"]
    evidence: list[str] = Field(min_length=1)
    detail: str = Field(default="", max_length=160)


class SeverityReport(StrictModel):
    """Analyst 对 anomalies 的顺序化严重度定级，避免模型改写证据 ID。"""

    severities: list[Literal["high", "medium", "low"]] = Field(
        default_factory=list,
        max_length=MAX_ANALYSIS_ITEMS,
    )


class Findings(StrictModel):
    """Analyst 输出结果。"""

    PROMPT_OMIT: ClassVar[frozenset[str]] = frozenset({"detail", "need"})

    status: Literal["ok", "need_info", "failed"]
    findings: list[Finding] = Field(default_factory=list, max_length=MAX_ANALYSIS_ITEMS)
    need: str = ""


class RootCause(StrictModel):
    """Diagnoser 归纳的根因条目。"""

    id: RootCauseId
    summary: str = Field(max_length=120)
    findings: list[EvidenceRef] = Field(min_length=1)
    confidence: float = Field(default=0.5, ge=0, le=1)


class Action(StrictModel):
    """建议命令（只读展示，不自动执行）。

    对外 JSON 字段名为 `for`；内部避让 Python 关键字用 `for_`，
    需配合 populate_by_name=True 与 model_dump(by_alias=True)。
    继承 StrictModel 以确保 strict JSON Schema 输出 additionalProperties=false。
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    cmd: str = Field(max_length=160)
    purpose: str = Field(default="", max_length=120)
    for_: RootCauseId = Field(alias="for")


class Ask(StrictModel):
    """Diagnoser 向领域 Analyst 发起的追问请求。"""

    capability: Cap | None = None
    target: str = ""
    question: str = Field(max_length=160)


class CompactRootCause(StrictModel):
    """短键根因契约（s/f/c），用于压缩模型解码 token。"""

    s: str = Field(max_length=120)
    f: list[EvidenceRef] = Field(min_length=1)
    c: float = Field(ge=0, le=1)


class CompactDiagnosis(StrictModel):
    """Diagnoser 低 token 输出契约；接收后立即展开为 Diagnosis。"""

    PROMPT_OMIT: ClassVar[frozenset[str]] = frozenset({"a"})

    rc: list[CompactRootCause] = Field(default_factory=list, max_length=3)
    a: Ask | None = None

    @model_validator(mode="before")
    @classmethod
    def _wrap_flat_root_cause(cls, data):
        # 兼容小模型把单个根因拍平成 {s,f,c} 的常见结构偏差
        if isinstance(data, dict) and {"s", "f", "c"} <= data.keys():
            normalized = {k: v for k, v in data.items() if k not in {"s", "f", "c"}}
            if not normalized.get("rc"):
                normalized["rc"] = [{"s": data["s"], "f": data["f"], "c": data["c"]}]
            return normalized
        return data

    def to_diagnosis(self) -> "Diagnosis":
        return Diagnosis(
            root_causes=[
                RootCause(
                    id=f"rc{index}", summary=item.s, findings=item.f, confidence=item.c
                )
                for index, item in enumerate(self.rc, 1)
            ],
            actions=[],
            ask=self.a,
        )


class EvidenceObservation(StrictModel):
    """仅由单域证据支撑的次要观察项，不升级为主要根因。"""

    summary: str = Field(max_length=120)
    findings: list[EvidenceRef] = Field(min_length=1)


class Diagnosis(StrictModel):
    """Diagnoser 完整输出；ask 非空表示仍需追问。"""

    PROMPT_OMIT: ClassVar[frozenset[str]] = frozenset({"actions", "observations"})

    root_causes: list[RootCause] = Field(default_factory=list, max_length=3)
    actions: list[Action] = Field(default_factory=list, max_length=5)
    observations: list[EvidenceObservation] = Field(default_factory=list, max_length=3)
    ask: Ask | None = None


class ReviewIssue(StrictModel):
    """Reviewer 标注的单条审查问题。"""

    target: str
    problem: str = Field(max_length=160)
    suggest: str = Field(default="", max_length=160)


class Review(StrictModel):
    """Reviewer 最终裁定。"""

    verdict: Literal["approve", "revise"]
    issues: list[ReviewIssue] = Field(default_factory=list, max_length=5)


class Answer(StrictModel):
    """Analyst 对追问的简洁回复。"""

    answer: str = Field(max_length=300)
    evidence: list[str] = Field(default_factory=list)


class ReportCheck(StrictModel):
    """报告完备性检查结果。"""

    answered: bool
    missing: str = Field(default="", max_length=120)
