"""压测指标的统计函数。

这个文件只做一件事：把一串延迟数字变成"能写进报告的几个数"。
刻意不依赖 numpy/pandas —— M0 要在任何机器上跑，少一个依赖少一个坑。

几个术语先说明白（后面报告里会反复出现）：

    TTFT   Time To First Token，从发出请求到收到第一个 token 的时间。
           用户感知"卡不卡"主要看它。
    TPOT   Time Per Output Token，首 token 之后平均每个 token 的耗时。
           它决定"吐字快不快"，和模型大小、批处理大小强相关。
    P95    把 100 个样本从小到大排，第 95 个的值。
           比平均值更能反映"最难受的那 5% 用户"。

为什么不用 statistics.quantiles：
    它默认按"分成 n 份"算，边界行为和压测报告的常用口径（nearest-rank）
    不一致，而且样本少时容易给出反直觉的结果。这里手写 nearest-rank，
    规则简单、可解释、测试能锁住。
"""

from __future__ import annotations

# math.ceil：向上取整。nearest-rank 用它把"第 95% 个"换算成数组下标。
import math

# statistics.mean：算术平均。只用于报告里的参考值，不参与 SLO 判定。
import statistics

# Iterable 是类型注解用的抽象类型：表示"任何能 for 循环的东西"。
from collections.abc import Iterable


def percentile(values: Iterable[float], p: float) -> float:
    """返回一组数的第 p 百分位（nearest-rank 口径）。

    参数
    ----
    values : Iterable[float]
        样本序列，允许乱序；函数内部会先排序，不会修改调用方的列表。
    p : float
        百分位，取值 0–100。例如 95 表示 P95。

    返回
    ----
    float
        第 p 百分位的值；样本为空时返回 0.0。

    失败行为
    --------
    p 超出 [0, 100] 时抛 ValueError —— 这是调用方的编程错误，
    静默截断只会让报告里的数字看起来正常、实际是错的。
    """
    # 先转成 list：values 可能是生成器，只能遍历一次；
    # 后面既要 len() 又要按下标取，必须先落地。
    data = sorted(values)

    if not data:
        # 没有样本时返回 0.0 而不是抛异常：
        # 压测可能在第一个请求就全失败，报告仍要能生成（失败数会体现出来）。
        return 0.0

    if p < 0 or p > 100:
        raise ValueError(f"百分位必须在 0–100 之间，收到 {p}")

    # nearest-rank 的公式：ceil(p/100 * N) 得到"第几个"，再减 1 变成下标。
    # 例：N=100、p=95 → ceil(95)=95 → 下标 94，正好是第 95 个。
    # max(1, ...) 防止 p=0 时算出下标 -1。
    rank = max(1, math.ceil(p / 100.0 * len(data)))
    return float(data[rank - 1])


def summarize(values: Iterable[float]) -> dict[str, float]:
    """把一组延迟汇总成报告需要的五个数。

    参数
    ----
    values : Iterable[float]
        延迟样本，单位由调用方决定（本项目统一用毫秒）。

    返回
    ----
    dict[str, float]
        键固定为 count / mean / p50 / p95 / p99 / max。
        count 也是 float 是刻意的：写进 JSON 后前端不用做类型转换，
        而且这些值最终都进图表，统一数值类型更省事。

    失败行为
    --------
    不抛异常。空序列返回全 0，调用方用 count 判断有没有样本。
    """
    data = list(values)

    if not data:
        return {
            "count": 0.0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }

    return {
        "count": float(len(data)),
        # statistics.mean 对 int/float 都适用；这里统一转 float 保持类型一致。
        "mean": float(statistics.mean(data)),
        "p50": percentile(data, 50),
        "p95": percentile(data, 95),
        "p99": percentile(data, 99),
        # max() 是内置函数；这里不叫 maximum 是为了和报告的键名对齐。
        "max": float(max(data)),
    }
