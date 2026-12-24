"""准入控制：在请求进入模型副本之前决定是否接收，过载时快速失败并返回 retry_after。

判据按检查成本从低到高：
1. 总在途请求数——防止线程/连接与内存被打爆；
2. 分类在途请求数——给交互/后台各自留配额，避免互相饿死；
3. KV 空闲块——显存硬约束，不足时继续收请求只会触发抢占或 OOM；
4. 请求令牌桶——平滑请求速率（按个计费）；
5. token 令牌桶——平滑 token 吞吐（按 est_tokens 计费）；
   长短请求算力差异大，仅按个数限流无效。

本模块是纯逻辑：不读真实 GPU、不发送 HTTP，观测值（free_kv_blocks）由调用方传入，
测试可精确构造边界条件。
"""

from __future__ import annotations

import functools

# math.ceil 必须向上取整：KV 块不可再分，截断会放行装不下的请求。
import math

# threading：try_admit / release 会被多线程并发调用，计数与令牌桶必须串行化。
import threading

# perf_counter：单调时钟，不受系统时间回拨影响。
import time
from dataclasses import dataclass


@dataclass
class TokenBucket:
    """令牌桶限流器：按 rate_per_s 补充令牌、容量 burst，取不到令牌即拒绝。

    允许 burst 以内的瞬时突发，长期速率受 rate_per_s 约束。
    """

    rate_per_s: float
    burst: float

    def __post_init__(self) -> None:
        if self.rate_per_s <= 0:
            raise ValueError("rate_per_s 必须 > 0")
        if self.burst <= 0:
            raise ValueError("burst 必须 > 0")

        # 初始装满，允许冷启动时的突发。
        self._tokens = float(self.burst)
        self._last = time.perf_counter()

    def try_acquire(self, amount: float = 1.0, now: float | None = None) -> bool:
        """尝试取走 amount 个令牌；成功扣减返回 True，不足返回 False。

        now 可注入（perf_counter 秒）以便测试，None 表示当前时间。
        amount <= 0 抛 ValueError。
        """
        if amount <= 0:
            raise ValueError("amount 必须 > 0")

        current = time.perf_counter() if now is None else now

        elapsed = max(0.0, current - self._last)
        self._tokens = min(self.burst, self._tokens + elapsed * self.rate_per_s)
        self._last = current

        if self._tokens < amount:
            return False

        self._tokens -= amount
        return True

    def time_until(self, amount: float = 1.0, now: float | None = None) -> float:
        """估算攒够 amount 个令牌所需秒数；已够时返回 0.0，用于计算 Retry-After。

        只读查询：不写回 _tokens / _last，否则查询本身会推进时间基准、吞掉本应
        补上的令牌，使限流严于配置。
        """
        if amount <= 0:
            raise ValueError("amount 必须 > 0")

        current = time.perf_counter() if now is None else now

        elapsed = max(0.0, current - self._last)
        available = min(self.burst, self._tokens + elapsed * self.rate_per_s)

        if available >= amount:
            return 0.0
        return (amount - available) / self.rate_per_s


# 优先级下标 → 名字（下标即协议数字 0/1/2）；元组保证顺序固定且不可变。
_PRIORITY_NAMES: tuple[str, str, str] = ("interactive", "normal", "batch")


def _synchronized(method):
    """把方法体包进 self._lock 的装饰器。

    网关多线程并发调用 try_admit / release，检查-扣减序列必须原子，否则会超发放行。
    用装饰器而非手动 with：try_admit 有多个 return 分支，统一加锁不会遗漏。
    注意 Lock 不可重入：被装饰方法不能再调用其他被装饰方法
    （release 内部不调 snapshot 即为此故）。
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


@dataclass(frozen=True)
class AdmissionConfig:
    """准入阈值配置；validate() 启动时校验，任一字段不合法抛 ValueError。

    取值依据（2026-12-07 T4 + Qwen3-8B GPTQ-Int4 M0 扫描，见 docs/M0-Baseline.md）：
    max_inflight=12            吞吐平台在并发 16，取 80% 后向下取整；应接近引擎真实
                               并行度，设太大等于没有闸门。
    min_free_kv_blocks=299     vLLM 报告 2987 个 GPU KV block，预留 10% 后向上取整。
    rate_per_s / burst         请求令牌桶的长期速率与瞬时突发上限。
    max_inflight_interactive   交互请求（priority=0）独立在途上限，0 表示只受
                               max_inflight 约束。
    max_inflight_batch         后台请求（priority=2）独立在途上限，0 表示不限制；
                               限之是因为长输出后台任务会吃光 KV，逼交互请求排队。
    total_kv_blocks            引擎 KV 总块数，0 表示未知（只按 min_free_kv_blocks 判）；
                               >0 时保留量取 max(min_free_kv_blocks,
                               ceil(total * kv_reserve_ratio))，换机型无需手调绝对阈值。
    kv_reserve_ratio=0.10      单个解码请求约吃 1%~2% 的块，留 10% 可容纳 5~8 个在途
                               请求的增量分配。
    block_size=16              一个 KV 块的 token 容量，必须与引擎 --block-size 一致。
    token_rate_per_s           token 桶补充速度（token/秒），0 表示关闭 token 桶。
    token_burst                token 桶容量，必须 >= 单请求最大 est_tokens，否则长请求
                               进不来。
    default_retry_after_ms=200 非限流类拒绝的建议重试间隔，约等于在途请求 P50 剩余
                               执行时间。
    """

    max_inflight: int = 12
    min_free_kv_blocks: int = 299
    rate_per_s: float = 32.0
    burst: float = 64.0

    max_inflight_interactive: int = 0
    max_inflight_batch: int = 0

    total_kv_blocks: int = 0
    kv_reserve_ratio: float = 0.10
    block_size: int = 16

    token_rate_per_s: float = 0.0
    token_burst: float = 0.0

    default_retry_after_ms: int = 200

    def validate(self) -> None:
        """校验各阈值；任一字段不合法抛 ValueError。

        构造控制器时调用，启动即失败，避免错配置拖到过载时才暴露。
        """
        if self.max_inflight < 1:
            raise ValueError("max_inflight 必须 >= 1")
        if self.min_free_kv_blocks < 0:
            raise ValueError("min_free_kv_blocks 不能为负")
        if self.rate_per_s <= 0:
            raise ValueError("rate_per_s 必须 > 0")
        if self.burst < 1:
            raise ValueError("burst 必须 >= 1")

        # 0 是"不限制"的哨兵值，故只拒绝负数。
        if self.max_inflight_interactive < 0:
            raise ValueError("max_inflight_interactive 不能为负（0 表示不单独限制）")
        if self.max_inflight_batch < 0:
            raise ValueError("max_inflight_batch 不能为负（0 表示不单独限制）")

        # total_kv_blocks=0 表示未知，此时退回绝对阈值。
        if self.total_kv_blocks < 0:
            raise ValueError("total_kv_blocks 不能为负（0 表示未知）")
        if not 0 <= self.kv_reserve_ratio < 1:
            # 1.0 会把所有块都留起来，任何请求都进不来，等价于服务停摆。
            raise ValueError("kv_reserve_ratio 必须在 [0, 1) 之间")
        if self.block_size < 1:
            # 0 会让 need 的计算除零，负数在业务上无意义。
            raise ValueError("block_size 必须 >= 1")

        # 速率与容量成对开启，避免半配置。
        if self.token_rate_per_s < 0:
            raise ValueError("token_rate_per_s 不能为负")
        if self.token_rate_per_s > 0 and self.token_burst <= 0:
            # token_burst=0 会让桶永远为空、全部拒绝，几乎必是手误，启动即暴露。
            raise ValueError(
                "开启 token 桶（token_rate_per_s > 0）时 token_burst 必须 > 0"
            )

        if self.default_retry_after_ms < 0:
            raise ValueError("default_retry_after_ms 不能为负")


@dataclass(frozen=True)
class AdmissionDecision:
    """一次准入判定的结果。

    allowed=False 时 reason 为拒绝原因（inflight_limit / inflight_interactive /
    inflight_batch / kv_low / rate_limited / token_rate_limited），retry_after_ms
    为建议的重试等待毫秒数；放行时 reason="ok"、retry_after_ms=0。
    """

    allowed: bool
    reason: str
    retry_after_ms: int = 0


class AdmissionController:
    """准入控制器：串起五个判据，维护在途计数与令牌桶。

    try_admit 放行后必须配对 release()。release 需独立调用而非 with 形式：
    执行可能在其他线程或异步上下文中结束。
    """

    def __init__(self, config: AdmissionConfig | None = None) -> None:
        self.config = config or AdmissionConfig()
        self.config.validate()

        self._lock = threading.Lock()
        self._inflight = 0
        # 三类在途计数，下标 = priority（0 交互 / 1 普通 / 2 后台）。
        self._inflight_by_class: list[int] = [0, 0, 0]
        self._bucket = TokenBucket(self.config.rate_per_s, self.config.burst)

        # token_rate_per_s=0 表示关闭 token 桶，留 None 供判定时显式跳过。
        self._token_bucket: TokenBucket | None = (
            TokenBucket(self.config.token_rate_per_s, self.config.token_burst)
            if self.config.token_rate_per_s > 0
            else None
        )

        # config 为 frozen，保留量只算一次，避免准入热路径重复计算。
        self._kv_reserve = max(
            self.config.min_free_kv_blocks,
            math.ceil(self.config.total_kv_blocks * self.config.kv_reserve_ratio),
        )

    # ── 只读视图（看板 / metrics）──

    @property
    @_synchronized
    def inflight(self) -> int:
        """当前在途请求数（只读）。"""
        return self._inflight

    @property
    def inflight_by_class(self) -> dict[str, int]:
        """按类别拆分的在途数快照（只读，每次返回新 dict）。

        键为 interactive / normal / batch / total；total 是控制器维护的总计数，
        不是三者之和的临时计算，便于自检一致性。
        """
        return self.snapshot()

    @_synchronized
    def snapshot(self) -> dict[str, int]:
        """返回完整的在途计数快照，键名与 scheduler.snapshot() 对齐。

        网关把两者拼进同一条 metrics 记录，键名不一致会导致看板写两套映射。
        """
        counts = {
            name: self._inflight_by_class[index]
            for index, name in enumerate(_PRIORITY_NAMES)
        }
        counts["total"] = self._inflight
        return counts

    # ── 准入判定 ──

    @_synchronized
    def try_admit(
        self,
        est_tokens: int,
        free_kv_blocks: int,
        *,
        priority: int = 1,
        now: float | None = None,
    ) -> AdmissionDecision:
        """判断一个请求能否进入执行层。

        est_tokens >= 1（0 会把 KV 用量算成 0 块，绕过显存闸门）；priority 只接受
        0/1/2，非法值抛 ValueError，不静默回落——回落会让调用方写错优先级时无从
        察觉，压测数据随之失真。
        过载类拒绝一律返回 allowed=False 而不抛异常：过载是正常业务状态。
        allowed=True 时已累加总在途与分类在途计数，调用方必须配对 release(priority=...)。
        检查顺序：总在飞 → 分类在飞 → KV → 请求桶 → token 桶 → 计数。便宜的判据先查、
        会改状态的放最后，避免"令牌扣了但请求没放行"的浪费。
        """
        if est_tokens < 1:
            raise ValueError("est_tokens 必须 >= 1")

        index = self._check_priority(priority)

        # 1. 总在飞闸门
        if self._inflight >= self.config.max_inflight:
            return AdmissionDecision(
                False, "inflight_limit", self.config.default_retry_after_ms
            )

        # 2. 分类在飞闸门；0 是哨兵值，该类不单独限制。
        if index == 0 and self.config.max_inflight_interactive > 0:
            if self._inflight_by_class[0] >= self.config.max_inflight_interactive:
                return AdmissionDecision(
                    False, "inflight_interactive", self.config.default_retry_after_ms
                )
        if index == 2 and self.config.max_inflight_batch > 0:
            if self._inflight_by_class[2] >= self.config.max_inflight_batch:
                return AdmissionDecision(
                    False, "inflight_batch", self.config.default_retry_after_ms
                )

        # 3. KV 闸门：est_tokens 向上取整换算块数后与保留量比较。
        need = math.ceil(est_tokens / self.config.block_size)
        if free_kv_blocks - need < self._kv_reserve:
            # 比较的是扣除本请求所需后的余量：只看 free >= reserve 会放过吃光
            # 预留的请求，之后在途请求申请新块时就要抢占。
            return AdmissionDecision(
                False, "kv_low", self.config.default_retry_after_ms
            )

        # 4. 请求令牌桶：按"个"限速
        if not self._bucket.try_acquire(1.0, now):
            return AdmissionDecision(
                False, "rate_limited", self._retry_after_ms(self._bucket, 1.0, now)
            )

        # 5. token 令牌桶：按 est_tokens 扣费
        if self._token_bucket is not None:
            charge = float(est_tokens)
            if not self._token_bucket.try_acquire(charge, now):
                # 已知取舍：请求令牌已扣不退还，以保持"先便宜后贵、先不改状态"的检查顺序。
                return AdmissionDecision(
                    False,
                    "token_rate_limited",
                    self._retry_after_ms(self._token_bucket, charge, now),
                )

        # 6. 计数：全部闸门通过后才落地，拒绝的请求不占名额。
        self._inflight += 1
        self._inflight_by_class[index] += 1
        return AdmissionDecision(True, "ok")

    @_synchronized
    def release(self, priority: int | None = None) -> None:
        """请求结束时调用，归还一个在途名额。

        priority（0/1/2）可省略，但仅当只有一类在途时可由控制器自行判定；多类在途
        必须显式指定。失败行为（均视为编程错误，响亮失败）：在途数为 0 或指定类
        计数为 0 抛 RuntimeError；多类在途且 priority=None 或 priority 非法抛
        ValueError。静默减成负数会让闸门永久变松。
        """
        if self._inflight <= 0:
            raise RuntimeError("release() 调用次数多于 try_admit() 成功次数")

        if priority is None:
            # 从分类计数定位该归还的类别；直接减总数会让分类计数永久偏移。
            busy = [
                i for i in range(len(_PRIORITY_NAMES)) if self._inflight_by_class[i] > 0
            ]
            if len(busy) != 1:
                # 不能调用 self.snapshot()：已被 _synchronized 包住，Lock 不可重入会死锁。
                current = {
                    name: self._inflight_by_class[idx]
                    for idx, name in enumerate(_PRIORITY_NAMES)
                }
                current["total"] = self._inflight
                raise ValueError(
                    "多类请求同时在途，release() 必须显式指定 priority="
                    f"0/1/2（当前 {current}）"
                )
            index = busy[0]
        else:
            index = self._check_priority(priority)
            if self._inflight_by_class[index] <= 0:
                raise RuntimeError(
                    f"{_PRIORITY_NAMES[index]} 类没有在途请求，release(priority={index}) 无效"
                )

        self._inflight_by_class[index] -= 1
        self._inflight -= 1

    # ── 内部工具 ──

    @staticmethod
    def _check_priority(priority: int) -> int:
        """校验优先级并转成队列下标（0/1/2）。

        接受 int 与可 int() 的枚举（如 scheduler.Priority）；类型不是整数或数值
        超出 0/1/2 时抛 ValueError。
        """
        # 小数优先级会被 int() 静默截断（1.9 → 1），必须在入口拦住。
        if isinstance(priority, float) and not priority.is_integer():
            raise ValueError(f"非法优先级：{priority!r}（必须是整数 0/1/2）")

        try:
            index = int(priority)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"非法优先级：{priority!r}") from exc

        if index < 0 or index >= len(_PRIORITY_NAMES):
            raise ValueError(f"非法优先级：{priority!r}（只允许 0/1/2）")
        return index

    @staticmethod
    def _retry_after_ms(bucket: TokenBucket, amount: float, now: float | None) -> int:
        """把"还差多久攒够 amount 个令牌"换算成毫秒整数，至少为 1。

        至少 1ms：给 0 会让客户端立刻重试并再次被拒，形成忙等。
        向上取整：retry_after 是给客户端的承诺时间，向下取整会让它提前回来再被拒。
        now 与判定时取同一个值，保证等待时间自洽。
        """
        seconds = bucket.time_until(amount, now)
        return max(1, math.ceil(seconds * 1000.0))
