"""多级队列 + 动态批处理：按优先级聚合请求并决定发车时机。

三个优先级队列（交互 / 普通 / 后台），用最小等待、最大等待、批次上限控制发车，
每批为低优先级保留份额，避免饿死。

调度器不负责"等"：next_batch() 只返回当前可发车的请求，没到时间返回空列表，
何时再调用由外层循环决定。调度逻辑因此可以脱离时间测试（注入假 now 即可精确
验证任意时刻的行为）。
"""

from __future__ import annotations

# perf_counter：单调时钟，不受系统时间调整影响。
import time
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class Priority(IntEnum):
    """请求优先级。数值越小越优先（和 UNIX nice 值相反，和多数调度器一致）。

    INTERACTIVE：用户在等结果（Planner 的第一步、对话回复）。
    NORMAL     ：agent 的常规子任务（分析、审查）。
    BATCH      ：后台任务（巡检、离线评测、记忆整理）。
    """

    INTERACTIVE = 0
    NORMAL = 1
    BATCH = 2


@dataclass
class ModelRequest:
    """一次待调度的模型请求。

    request_id   全局唯一 ID（trace、重试去重、取消传播）。
    est_tokens   输入+输出 token 预估；无需精确，作用是防止超长请求撑爆整批。
    prefix_hash  稳定前缀哈希（system prompt + 工具说明），路由层用它做 KV 命中
                 选择，调度层暂不使用。
    enqueue_at   入队时间（perf_counter 秒），用于计算等待时长。
    deadline_at  绝对截止时间（perf_counter 秒），None 表示无 deadline；
                 now >= deadline_at 视为过期，只跳过聚合窗口、不改变优先级顺序，
                 全局 EDF 排序留待 M1 后半段。
    payload      请求正文（messages 等），调度器不解析，原样传给执行层。
    """

    request_id: str
    priority: Priority = Priority.NORMAL
    est_tokens: int = 256
    prefix_hash: str = ""
    enqueue_at: float = field(default_factory=time.perf_counter)
    deadline_at: float | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchConfig:
    """批处理窗口参数；每个取值都直接影响延迟与吞吐。

    min_wait_ms=5          同优先级请求的聚合窗口；agent 波次调用通常几毫秒内到齐，
                           5ms 足够聚合且低于可感知阈值。
    max_wait_ms=50         请求最长等待，超过立即发车；P95 交互延迟目标 <2s，
                           调度占时不宜超过 50ms（docs/M0-Baseline.md）。
    max_batch_size=16      一批最多请求数，与引擎 --max-num-seqs 对齐。
    max_batch_tokens=8192  一批 token 预算，与 --max-num-batched-tokens 对齐；
                           以上两项与 2026-12-07 M0 扫描所用 vLLM 参数一致。
    interactive_share=0.5  单批中交互请求的最大占比，防止交互突发饿死低优先级。
    """

    min_wait_ms: float = 5.0
    max_wait_ms: float = 50.0
    max_batch_size: int = 16
    max_batch_tokens: int = 8192
    interactive_share: float = 0.5

    def validate(self) -> None:
        """参数自检；不合法直接抛 ValueError。"""
        if self.min_wait_ms < 0:
            raise ValueError("min_wait_ms 不能为负")
        if self.max_wait_ms < self.min_wait_ms:
            raise ValueError("max_wait_ms 不能小于 min_wait_ms")
        if self.max_batch_size < 1:
            raise ValueError("max_batch_size 必须 >= 1")
        if self.max_batch_tokens < 1:
            raise ValueError("max_batch_tokens 必须 >= 1")
        if not 0 < self.interactive_share <= 1:
            raise ValueError("interactive_share 必须在 (0, 1] 之间")

    def validate_against_inflight(self, max_inflight: int) -> None:
        """与准入层的 max_inflight 做一致性检查，网关启动时调用一次。

        两个上限来自不同配置源（max_batch_size 对齐引擎 --max-num-seqs，
        max_inflight 是准入在途上限）。若 max_batch_size > max_inflight，每批都会有
        请求在准入层被拒，表现为"排队很短却大量 429"且两边日志都正常，故在启动时
        断言挡掉。返回 None 而非 bool：配置错误必须以异常显式处理，不能被
        if not check(...) 忘掉。max_inflight < 1 或 max_batch_size > max_inflight
        时抛 ValueError。
        """
        if max_inflight < 1:
            raise ValueError("max_inflight 必须 >= 1（否则准入永远不放行）")
        if self.max_batch_size > max_inflight:
            raise ValueError(
                f"max_batch_size({self.max_batch_size}) 不能大于 "
                f"max_inflight({max_inflight})，否则每批都会有请求被准入层丢弃"
            )


class AdaptiveBatcher:
    """三优先级队列 + 动态批处理。

    用法：submit() 入队，外层循环反复调 next_batch()，拿到非空批次即执行。
    不用条件变量唤醒：批处理窗口只有几毫秒，1ms 轮询的 CPU 开销可忽略，而条件
    变量需要处理"等待期间又来新请求"的竞态；待 M1 接真实引擎后按实测再优化。
    """

    def __init__(self, config: BatchConfig | None = None) -> None:
        self.config = config or BatchConfig()
        self.config.validate()

        self._queues: list[deque[ModelRequest]] = [deque(), deque(), deque()]
        self._submitted = 0

    def submit(self, request: ModelRequest) -> None:
        """把请求放入对应优先级队列。

        priority 不是合法枚举值时抛 ValueError：必须在入队时暴露，否则请求永远
        不会出队，表现为"任务卡住"。
        """
        try:
            index = int(request.priority)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"非法优先级：{request.priority}") from exc

        if index < 0 or index >= len(self._queues):
            raise ValueError(f"优先级超出范围：{index}")

        self._queues[index].append(request)
        self._submitted += 1

    def requeue(self, request: ModelRequest) -> None:
        """把已出队但未通过准入的请求放回队首。

        放队首而非队尾：该请求已在队首等待最久，放回队尾等于被新请求插队，
        deadline 更容易被拖爆。priority 非法抛 ValueError；不重复计入 _submitted。
        """
        try:
            index = int(request.priority)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"非法优先级：{request.priority}") from exc

        if index < 0 or index >= len(self._queues):
            raise ValueError(f"优先级超出范围：{index}")

        self._queues[index].appendleft(request)

    def pending_count(self) -> int:
        """当前排队的请求总数（不含已发车）。"""
        return sum(len(q) for q in self._queues)

    def next_batch(self, now: float | None = None) -> list[ModelRequest]:
        """取出当前可以发车的一批请求；没有就返回空列表。

        now 可注入（perf_counter 秒）以便测试，None 表示取真实时间。
        规则（顺序有语义）：
        1. 交互请求不等聚合窗口，到了就发；
        2. 普通/后台请求等 min_wait_ms，最多等 max_wait_ms；
        3. 一批不超过 max_batch_size 个请求、max_batch_tokens 个 token；
        4. 交互请求最多占 interactive_share，剩余槽位留给低优先级；
        5. 队头 now >= deadline_at 时跳过聚合窗口立即发车；批次为空且该请求超
           token 预算时也允许它单独发车（否则会永远卡住）。
        deadline 只在本队列内生效：过期仅豁免等待、不插队。全局按 deadline 排序
        会让过期的后台任务挤掉交互请求——deadline 是止损，不是重新定优先级。
        返回按优先级从高到低排列，同优先级内保持 FIFO。
        """
        if now is None:
            now = time.perf_counter()

        batch: list[ModelRequest] = []
        tokens = 0
        interactive_count = 0
        # 交互配额至少 1，否则 max_batch_size=1 时会把交互请求彻底挡掉。
        interactive_limit = max(
            1, int(self.config.max_batch_size * self.config.interactive_share)
        )

        for priority_index in (Priority.INTERACTIVE, Priority.NORMAL, Priority.BATCH):
            queue = self._queues[int(priority_index)]

            while queue:
                head = queue[0]
                waited_ms = (now - head.enqueue_at) * 1000.0

                # now >= deadline_at 即算过期：承诺时刻已到，没有"恰好赶上"的余地。
                expired = head.deadline_at is not None and now >= head.deadline_at

                if len(batch) >= self.config.max_batch_size:
                    return batch
                if tokens + head.est_tokens > self.config.max_batch_tokens:
                    # 队头超预算：交互或已过期请求允许单独发车，否则会永远卡在队头。
                    if not batch and (
                        priority_index == Priority.INTERACTIVE or expired
                    ):
                        queue.popleft()
                        return [head]
                    return batch

                # 规则 4：交互请求配额用完，跳过交互队列，把槽位留给后面的优先级。
                if (
                    priority_index == Priority.INTERACTIVE
                    and interactive_count >= interactive_limit
                ):
                    break

                # 聚合窗口（规则 2）；已过期的请求不再等待。
                if (
                    priority_index != Priority.INTERACTIVE
                    and not expired
                    and waited_ms < self.config.min_wait_ms
                ):
                    if not batch:
                        # 队头未等够聚合窗口：跳出本队列，去看下一个优先级。
                        # 用 break 而非 continue/return——continue 会停在本队头，return [] 会饿死低优先级。
                        break
                    return batch

                queue.popleft()
                batch.append(head)
                tokens += head.est_tokens
                if priority_index == Priority.INTERACTIVE:
                    interactive_count += 1

                # 等满 max_wait_ms，立即发车。
                if waited_ms >= self.config.max_wait_ms:
                    return batch

        return batch

    def snapshot(self) -> dict[str, int]:
        """各队列排队长度快照：interactive / normal / batch / total。"""
        return {
            "interactive": len(self._queues[int(Priority.INTERACTIVE)]),
            "normal": len(self._queues[int(Priority.NORMAL)]),
            "batch": len(self._queues[int(Priority.BATCH)]),
            "total": self.pending_count(),
        }
