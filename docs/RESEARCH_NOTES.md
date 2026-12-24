# 前沿文献调研与架构映射笔记（Round 5）

> 本文档遵循 CC-BY-SA 4.0 协议。严格区分**仓库已实现能力**与**路线图 / 待 GPU 实测验证项**，绝不把论文数字当作本项目实测成绩。

## 1. 核心文献综合与系统映射

| 文献 | 核心思想 | 在 CoAgentOS / SysDoctor 的落地状态 | 边界与待验证项 |
|---|---|---|---|
| KVFlow（`arXiv:2507.07400`） | 按智能体工作流拓扑共享并预留 KV 前缀缓存，减少多 Agent 并发 prefill 重复计算 | **已实现**：`sysdoctor/prompts/_shared_analyst_prefix.txt` + `prompts.load_analyst()`，四路 Wave-1 Analyst 字节级共享前缀 LCP 430 chars / 880 bytes（69.8%–73.1%） | 真实 GPU 命中率与 TTFT 收益待用 `prefix_cache_probe.py` 在 T4/L4/4090 上实测 |
| Continuum（Agentic KV 持久化） | 针对多轮工具调用间隙保留热 KV 块，避免等待工具期间反复驱逐重算 | **部分借鉴（调研方向）**：`llm.py` 采用全局 HTTP keep-alive 连接池并保留规范化 JSON 键顺序与稳定前缀哈希；AIOS 侧尚无 KV 驻留提示 API | 跨工具调用 KV pinning 属 vLLM/SGLang 引擎层路线图 |
| TokenDance（上下文/token 调度） | 将预算意识与请求形状感知引入多 Agent 上下文分配，防止长尾巴淹没关键信息 | **已实现（离线可验证）**：`AnalystAgent.pack_context()` 按 `target > anomalies > focus/question > normal` 分层打包，25 项紧预算（1200–3500B）末尾异常召回率 0% → 100%，`live-fixture/log.json` 省 87.1% | 端到端真实 token 与延迟收益待 GPU 复测 |
| KVCOMM（跨智能体 KV 复用） | 在不同 Agent 角色间近似对齐/复用重叠语义块的 KV 状态 | **概念参考（未实现）**：目前只采用无损精确前缀共享（`_shared_analyst_prefix.txt` + `sort_keys=True`），避免近似 KV 带来的诊断幻觉风险 | 不引入未经验证的近似 KV 复用 |
| ACE — Agentic Context Engineering（`arXiv:2510.04618`） | 把上下文视为持续演进、去重增量更新的 playbook，避免每次重写造成“上下文塌缩” | **部分实现**：`sessions.py` `compact_trajectory_with_stats()` 在压缩旧轮次时显式钉住去重证据锚点（`proc:*`/`disk:*`/`port:*`/`log:t*`/`rc*`），节省 84.8%（`4,746 → 719` chars） | 自动从成功故障修复沉淀跨会话 playbook 属下一阶段路线图 |
| AgentDiet（ACM FSE 2026） | 确定性裁剪多步轨迹中过时、重复且无信息增量的工具输出 | **已实现**：`DiagnoserAgent._dedup_follow_up_answer()` 对跨轮追问重复 `evidence_id` 去重，`base.py` 剥离非异常项与冗余 `entities`/`samples` | 需在长多轮真机排障会话上评估对准确率的长期影响 |
| SLMs for Agentic AI（`arXiv:2506.02153` / `2510.03847`） | 窄任务、强 Schema 约束与确定性工具护栏使 4B–8B 小模型在特定代理任务上具备高性价比 | **核心架构原则**：Rust 探针负责阈值与压缩，Python 负责白名单、Union-Find 硬实体图与命令守卫，模型只做严重度定级与开放语义兜底；提供 0.8B–8B 全档位合规模型目录 | 开放语义（无硬实体共享）场景仍受 8B 能力上限约束 |

## 2. 与 5 个同赛道 `proj4` 公开项目的干净架构对比

以下仅基于公开仓库 README 事实（详见 [SUBMISSION.md §4](SUBMISSION.md)），不含任何代码复用：

| 工程维度 | `StateTrail` | `CAE-Kernel` | `AuditFlow-AIOS` | `PerfHive` | `MVP` | CoAgentOS / SysDoctor |
|---|---|---|---|---|---|---|
| 问题域 | 通用/AutoRepo | 通用长上下文工作流 | SQLite 审计分析 | 推理调度与隔离 | C 项目调试修复 | 真实 Linux 4 域组合故障运维 |
| 底层探针/执行隔离 | SQLite WAL + worktree | daemon + MVCC | Python + SQLite | `/proc/smaps_rollup` | gdb / ASan | 编译型 Rust `sysprobe-rs`（只读零 shell + `guard --batch`） |
| 本地 ≤8B 合规性 | 4090 本地 7B/8B | 云 API（非本地 7B/8B） | 4060 8G Ollama 7B | L4 7B/8B/9B | 本地模型 | `qwen3-8b-awq` 默认 + 14 核实模型 + 3050/4060 双模式 |
| 上下文与 KV 工程 | 150-token purifier | 流边界检查点 | 固定 `num_ctx=8192` | 有界前缀亲和 | 分片静态扫描 | `pack_context` 优先序（召回 100%）+ 69.8%–73.1% 共享前缀 + `cached_tokens` 实测桩 + 轨迹锚点压缩（-84.8%） |
| 可观测性与工作台 | CLI / 报告 | CLI / 指标 | CLI / 报告 | 性能曲线 | Perfetto + FlowMorph | Zero-Node Studio v2 三栏实时工作台（Diff/沙盒回滚/HF 检索/SVG 图表导出/Perfetto 导出） |
| 安全护栏验证 | CAS / lease | — | SQL Oracle | — | Verifier→Fixer | 自动化 `guardrail-matrix` 29/29 PASS + Saga 静态校验与字节级回滚 |

## 3. 已实现 vs 路线图 / 待验证边界

### 已在本仓库实现并离线验证
- 8 角色 DAG/Bus 协作、硬实体证据图、`SD_DEMO_REVISE=1` 协商闭环、`follow_up_batch` 并发追问；
- `AnalystAgent.pack_context()`、`DiagnoserAgent._dedup_follow_up_answer()`、`sessions.compact_trajectory_with_stats()`；
- Wave-1 `_shared_analyst_prefix.txt`（LCP 880B）、全局 HTTP keep-alive 连接池、可选 `SD_USE_SDK=1` 官方路径；
- `llm.py` 真实 `usage`/`cached_tokens` 提取（缺省为 `None`，绝不伪造）、`trace2perfetto.py` Chrome Trace 导出；
- `benchmark_parallel.py` ABBA `--interleaved`、Mann-Whitney U、Bootstrap CI95、Cold/Warm；
- `guardrail-matrix` 29/29 PASS、`context-bench`（召回 100% / `log.json` -87.1% / 轨迹 -84.8%）、`prefix_cache_probe.py --self-test` PASS。

### 路线图 / 依赖 Linux 或 GPU 环境待执行
1. Linux 主机编译并测试加固后的 `sysprobe-rs`（`cargo fmt/clippy/test --release` + 重跑 `guardrail-matrix`）；
2. 在 T4 / L4 / RTX 4090 上重跑 `benchmark_parallel.py --interleaved` 与 `prefix_cache_probe.py`，采集真实 `qwen3-8b-awq` 与多家族 7B/8B 的延迟、命中率与 token 数据；
3. 在 RTX 3050 8 GB / 3050 Ti 4 GB 笔记本上实测 Ollama `q8_0` KV 档位端到端体验；
4. 跨会话故障 playbook（完整 ACE 闭环）与 AIOS 引擎级 KV 驻留提示。
