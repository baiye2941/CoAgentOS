"""模型副本路由：在多个推理副本之间选一个。

为什么需要路由
--------------
M0 只测了单副本，所以“所有请求发给同一个端点”就够了。一旦有：
    - 两个 vLLM 副本（不同 GPU / 不同机器）；
    - 同一个副本上的多个 LoRA adapter；
    - 本地小模型 + 云端大模型级联；
就不能再“取第一个可用副本”，而要按下面四件事打分：

    1. 能力：副本是否支持请求要求的 capability（chat/json/tools/...）；
    2. KV：剩余块够不够放下这次请求（不够就别送，送了也会抢占）；
    3. 负载：在飞数 + 排队数，越闲越好；
    4. 成本：本地/小模型便宜，云端/大模型贵；
    5. 前缀亲和：副本是否缓存了这次请求的 prefix_hash（命中能省 prefill）。

本模块是纯函数：不读 GPU、不发 HTTP。调用方把观测值塞进 `Replica`，
这样测试可以精确构造“A 副本只剩 10 块、B 副本很闲”这类边界。
"""

from __future__ import annotations

# math.ceil：把 token 预估换算成 KV 块数，必须向上取整。
import math

# dataclass：Replica / 请求 / 决策都用它，少写样板代码。
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Replica:
    """一个可路由的推理副本（或同一副本上的一个 adapter）。

    字段说明
    --------
    name : str
        副本唯一名字，用于日志和决策结果。
    capabilities : frozenset[str]
        支持的能力标签，例如 {"chat", "json"}；请求的 capability 必须在里面。
        为什么用 frozenset：只读、可哈希，适合做集合判断。
    free_kv_blocks : int
        当前空闲 KV 块数；必须是观测值，不是"总量"。
    inflight : int
        当前在飞请求数。
    queue_depth : int
        当前排队请求数；没有队列时填 0。
    cost_per_token : float
        相对成本，越小越便宜；本地免费副本填 0.0。
    prefix_hashes : frozenset[str]
        该副本已缓存的前缀哈希集合；空集合表示没有前缀缓存信息。
    models : frozenset[str]
        该副本能服务的模型名（请求体里的 `model`）；空集合 = 通配，不限制。
        为什么空集合表示通配而不是"什么都不能服务"：
            现有部署配置里没有 `models` 字段，若把空集合当成"不支持任何模型"，
            升级后所有老配置会立刻 no_model_replica；空=通配保证向后兼容。
    healthy : bool
        False 表示副本不健康，直接排除。
    """

    name: str
    capabilities: frozenset[str]
    free_kv_blocks: int
    inflight: int = 0
    queue_depth: int = 0
    cost_per_token: float = 0.0
    prefix_hashes: frozenset[str] = frozenset()
    models: frozenset[str] = frozenset()
    healthy: bool = True


@dataclass(frozen=True)
class RouteRequest:
    """一次待路由的请求。

    字段说明
    --------
    capability : str
        请求需要的能力，例如 "json" / "chat" / "tools"。
    est_tokens : int
        预估输入 + 输出 token 总数，用于 KV 判断；必须 >= 1。
    prefix_hash : str
        稳定前缀哈希；空串表示没有前缀缓存信息。
    priority : int
        0=interactive / 1=normal / 2=batch；用于调整负载/成本权重。
    model : str
        请求体里的模型名（OpenAI 的 `model` 字段）；空串表示"不限定模型"。
        它是硬过滤条件：不同副本可能服务不同模型（小模型/大模型/LoRA），
        发错副本的上游会直接 404，或者更糟——用错模型给出错误答案。
    """

    capability: str
    est_tokens: int = 256
    prefix_hash: str = ""
    priority: int = 1
    model: str = ""


@dataclass(frozen=True)
class RouterConfig:
    """路由打分权重。

    字段说明
    --------
    w_kv : float
        空闲 KV 的权重；越大越偏向"显存宽裕"的副本。
    w_load : float
        负载的权重；越大越偏向"闲"的副本。
    w_cost : float
        成本的权重；越大越偏向便宜副本。
    w_prefix : float
        前缀命中的权重；越大越偏向已缓存该前缀的副本。
    min_free_kv_ratio : float
        路由时为副本保留的 KV 比例，取值 [0, 1)。
        0.1 表示只有 90% 的空闲块参与"能不能放下"的判断。
    block_size : int
        一个 KV 块装多少 token；必须和引擎一致（vLLM 常见 16）。
    """

    w_kv: float = 0.4
    w_load: float = 0.4
    w_cost: float = 0.1
    w_prefix: float = 0.3
    min_free_kv_ratio: float = 0.10
    block_size: int = 16

    def validate(self) -> None:
        """检查权重和边界；不合法抛 ValueError。"""
        for name, value in (
            ("w_kv", self.w_kv),
            ("w_load", self.w_load),
            ("w_cost", self.w_cost),
            ("w_prefix", self.w_prefix),
        ):
            if value < 0:
                raise ValueError(f"{name} 不能为负")
        if not 0 <= self.min_free_kv_ratio < 1:
            raise ValueError("min_free_kv_ratio 必须在 [0, 1) 之间")
        if self.block_size < 1:
            raise ValueError("block_size 必须 >= 1")


@dataclass(frozen=True)
class RouteDecision:
    """一次路由的结果。

    字段说明
    --------
    replica : str | None
        选中的副本名；None 表示没有可用副本。
    reason : str
        ok / no_capable_replica / no_model_replica / no_kv_headroom。
        前三个都是硬过滤失败：分别对应"能力没人支持""模型没人服务""KV 放不下"。
    scores : dict[str, float]
        参与打分的副本及总分，便于日志和调试。
    """

    replica: str | None
    reason: str
    scores: dict[str, float] = field(default_factory=dict)


def _priority_weights(config: RouterConfig, priority: int) -> tuple[float, float]:
    """按优先级调整负载/成本权重。

    参数
    ----
    config : RouterConfig
        基础权重。
    priority : int
        0=interactive / 1=normal / 2=batch。

    返回
    ----
    tuple[float, float]
        (负载权重, 成本权重)。

    为什么这么调：
        交互请求最怕排队，所以负载权重 ×1.5、成本权重 ×0.5；
        后台请求最怕贵，所以成本权重 ×1.5、负载权重 ×0.5。
        这是启发式，不是硬规则；M2 有真实数据后再校准。
    """
    if priority == 0:
        return config.w_load * 1.5, config.w_cost * 0.5
    if priority == 2:
        return config.w_load * 0.5, config.w_cost * 1.5
    return config.w_load, config.w_cost


def choose_replica(
    request: RouteRequest,
    replicas: list[Replica],
    config: RouterConfig | None = None,
) -> RouteDecision:
    """给一个请求挑副本。

    参数
    ----
    request : RouteRequest
        能力、token 预估、前缀哈希、优先级、模型名。
    replicas : list[Replica]
        当前观测到的副本列表；顺序不影响结果（同分按名字排序）。
    config : RouterConfig | None
        权重；None 用默认值。

    返回
    ----
    RouteDecision
        选中副本与原因。没有可用副本时 replica=None，不抛异常——
        路由失败是正常业务状态，调用方应降级/排队/拒绝，而不是崩溃。

    失败行为
    --------
    request.est_tokens < 1、priority 不在 0/1/2 时抛 ValueError；
    其余情况返回 RouteDecision。
    """
    router_config = config or RouterConfig()
    router_config.validate()

    if request.est_tokens < 1:
        raise ValueError("est_tokens 必须 >= 1")
    if request.priority not in (0, 1, 2):
        raise ValueError(f"非法优先级：{request.priority}")

    # 1. 能力/健康：这是硬过滤，不参与打分。
    capable = [
        replica
        for replica in replicas
        if replica.healthy and request.capability in replica.capabilities
    ]
    if not capable:
        return RouteDecision(None, "no_capable_replica")

    # 2. 模型：同样是硬过滤，但不参与打分。
    #    两边都非空才比较：request.model 空 = 调用方没指定；replica.models 空 = 不限制。
    #    为什么先判空再判包含：空集合做 `in` 判断永远 False，
    #    若直接写 `request.model not in replica.models` 就会把"通配副本"全排除掉。
    if request.model:
        model_compatible = [
            replica
            for replica in capable
            if not replica.models or request.model in replica.models
        ]
        if not model_compatible:
            # 单独一个 reason：这和"能力不支持"是两回事，看板要能区分
            # "该加副本"（no_model_replica）还是"该加能力"（no_capable_replica）。
            return RouteDecision(None, "no_model_replica")
    else:
        model_compatible = capable

    # 3. KV：把 token 预估换成块数，并给副本留出 min_free_kv_ratio。
    need_blocks = math.ceil(request.est_tokens / router_config.block_size)
    fitting = []
    for replica in model_compatible:
        usable = replica.free_kv_blocks * (1.0 - router_config.min_free_kv_ratio)
        if usable >= need_blocks:
            fitting.append(replica)

    if not fitting:
        return RouteDecision(None, "no_kv_headroom")

    # 3. 打分：能力已经过滤，剩下 KV/负载/成本/前缀四项。
    load_weight, cost_weight = _priority_weights(router_config, request.priority)
    scores: dict[str, float] = {}

    for replica in fitting:
        usable = replica.free_kv_blocks * (1.0 - router_config.min_free_kv_ratio)
        # headroom 比例：刚好放下时接近 0，越宽裕越接近 1。
        kv_score = (usable - need_blocks) / max(1.0, usable)
        # 负载：在飞 + 排队越多，分数越低。
        load_score = 1.0 / (1.0 + replica.inflight + replica.queue_depth)
        # 成本：0 成本得 1 分，越贵越低。
        cost_score = 1.0 / (1.0 + replica.cost_per_token)
        # 前缀：命中得 1 分，不命中得 0 分。
        prefix_score = (
            1.0
            if request.prefix_hash and request.prefix_hash in replica.prefix_hashes
            else 0.0
        )

        scores[replica.name] = (
            router_config.w_kv * kv_score
            + load_weight * load_score
            + cost_weight * cost_score
            + router_config.w_prefix * prefix_score
        )

    # 4. 选最高分；同分按名字排序，保证同一输入永远得到同一结果。
    # sorted 的 key 是 (-分数, 名字)：分数降序，同分时名字升序。
    best_name = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[0][0]

    return RouteDecision(best_name, "ok", scores)
