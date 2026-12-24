# SysDoctor / CoAgentOS 系统验证与提交报告

> 赛道与评分对齐：2026 年全国大学生计算机系统能力大赛操作系统设计赛（中西部与华南区域赛）OS 功能挑战赛道（截止日期 2026-12-27）。官方评分维度：项目/代码执行展示 30%、文档撰写 20%、文档与代码工程规范 20%、AI 工具说明 10%、演示视频 20%。  
> 许可证：源代码采用 MIT；文档（含本文与 `docs/`、`README.md`）采用 CC-BY-SA 4.0。  
> 模型口径：赛题原文限定端侧模型为 7B/8B，因此仓库安全默认模型为 `qwen3-8b-awq`（≤8B 合规），同时提供笔记本友好的 `4B / 2B / 0.8B` 选项；`Qwen3.5-9B` 仅作为非默认可选升级项（标注“需确认赛题原文”）。本文归档的所有真机性能与正确性 benchmark 均在 Tesla T4 16GB + `Qwen3-8B-GPTQ-Int4` 环境下实测获得；切换 `Qwen3-8B-AWQ` 或 `Qwen3.5-9B` 后须在目标 GPU 上重跑 `benchmark_parallel.py` 更新数据。

## 1. 系统设计思路与能力总览

SysDoctor 接收一句自然语言故障描述（如“服务从昨晚开始很慢，偶尔 502”），完成一次可审计、可回放的 Linux 多智能体协作巡检：Planner 把问题拆解为资源、磁盘、网络、日志 4 个并行子任务，按 capability 分派给对应 Analyst；Diagnoser 基于硬实体证据图合并跨域根因（开放语义场景回退模型诊断）；Reviewer 调用 Rust `sysprobe guard` 审查命令风险；Reporter 输出带证据引用的 Markdown 报告。

项目同时提供零 Node.js 依赖的图形化工作台 CoAgentOS Studio v2（FastAPI + SSE 三栏布局：会话与任务管理、多轮协作流、Unified/Split Diff 与沙盒验证回滚、DAG/Gantt 轨迹对比、独立日志面板与模型/环境设置弹窗）。

| 能力 | 实现方式 | 可复查证据 |
|---|---|---|
| 多角色协作 | 8 类角色：Planner、Resource/Storage/Network/Log Analyst、Diagnoser、Reviewer、Reporter | `runs/sysdoctor-live-bench/parallel1.jsonl`；`runs/offline-demo/trace.md` |
| 并行巡检 | `t_resource`、`t_disk`、`t_network`、`t_log` 在同一波次并发执行 | benchmark 中 parallel 峰值并发均为 4 |
| 按能力分派 | Planner 生成 capability，DAG/Bus 记录 `assign` 事件并路由到对应 Analyst | trace 中 `assign` 事件 |
| 双向消息 | 单轮完整运行出现 8 组请求-响应对（含控制面 `approve` 交接与业务面 `task` 委派） | `trace_eval.py` 区分 `control_msgs` 与 `semantic_msgs` |
| 依赖约束 | Analyst 波次结束后启动 Diagnoser；Reviewer/Reporter 依次依赖上游 | `sysdoctor/sysdoctor_core/dag.py`；`check_requirements.py` |
| 并发收益（T4 归档） | 实时探针 2.38s → 1.16s；固定回放 1.12s → 0.53s（`0.5347s`） | `runs/sysdoctor-live-direct/benchmark.md`；`runs/sysdoctor-live-bench/benchmark.md` |
| 结果可审计 | 6/6 轮通过证据审计，关键证据覆盖率 100% | `runs/sysdoctor-live-bench/benchmark.json` 及各轮 board/result |

## 2. 功能、性能与创新点测试分析

故障通过 `sysdoctor/scenarios/composed_fault.py` 在 Linux 用户态真实注入（CPU 忙循环、CLOSE_WAIT 连接积压、ext4 loop 挂载写满、持续错误日志）。保留两组独立口径：

- 实时探针模式：每次重新采集主机状态，最接近现场部署；
- 固定回放模式：将 `runs/live-fixture/` 同一份证据输入串行和并行，严格控制输入漂移。

每轮必须覆盖 4 类关键证据：`proc:29221`（实时）/ `proc:9005`（回放）、`disk:/tmp/sysdoctor-composed-fault/mnt`、`port:18080`、`log:t1`。

| 测量口径（Qwen3-8B-GPTQ-Int4, T4 16GB） | multi-agent 串行 | multi-agent 并行 | 加速比 | 总时间减少 | 正确轮次 |
|---|---:|---:|---:|---:|---:|
| 实时探针，日志窗口 5m | 2.38s | 1.16s | 2.05x | 51.3% | 6/6 |
| 固定证据回放 | 1.12s | 0.53s | 2.09x | 52.2% | 6/6 |

> 注：以上数据来自迁移前的 `Qwen3-8B-GPTQ-Int4` 归档（`runs/sysdoctor-live-bench/benchmark.json` 精确均值 `1118.68ms / 534.72ms`）。本轮升级后的 `benchmark_parallel.py` 已强制写入完整溯源头（`git_sha`、`dirty`、`model`、`gpu`、`vllm_version`、环境变量、阶段执行模式、真实/估算 token）、支持 `--warmup`、报告中位数/标准差/min/max/P95/配对加速比，并仅在 `meets_20pct && correct_rate == 1.0 && all_runs_ok` 时退出码为 0。

### 2.1 多场景正确性矩阵

`runs/scenario-matrix/matrix.md` 保留 5 场景回放测试（组合故障、CPU+日志、磁盘+日志、网络+日志、健康负对照），当前 5/5 正确。健康负对照验证：无异常时系统返回 `healthy=True` 与空根因，不编造故障或命令。本轮已更新 `run_scenario_matrix.py`，从 `log.json` 推导全部异常日志模板（不再只取 `[:1]`）。

### 2.2 正确性审计检查项（原 9 项 + 本轮加固）

`sysdoctor/eval/verify_correctness.py` 采用全确定性规则（无模型裁判），覆盖原始 9 项核心检查与本轮新增的完整性/审查执行加固：

1. 端到端 `job` 状态为 `ok`（关键链 Diagnoser/Reviewer/Reporter 均成功）；
2. 端到端结果完整（`partial=False`，除非显式传 `--allow-partial`）； *(本轮新增)*
3. 至少形成 1 个根因；
4. 根因至少引用 1 条上游 finding；
5. 所有根因引用均指向真实存在的上游 finding；
6. 覆盖所有指定的 finding 引用（`task#index`）；
7. 覆盖所有场景关键证据 ID；
8. 所有 finding 证据 ID 均来自探针 `evidence_map`；
9. 所有建议命令都回指有效根因；
10. 审查任务 `t_review` 已实际执行完成； *(本轮新增)*
11. 任何 `risk == "deny"` 或被 Reviewer 剔除的命令均未进入最终建议。 *(强化)*

此外，脚本对与场景预期证据无关的多余根因输出 `[WARN]`（传 `--strict-precision` 可升级为硬失败）。`trace_eval.py` 额外校验子任务终态 `state == "done"`，并区分确定性控制消息 `control_msgs` 与业务语义消息 `semantic_msgs`。

### 2.3 安全护栏与故障注入回归矩阵（本轮实测）

`sysdoctor/eval/run_guardrail_matrix.py` 执行真实自动化检查（零编造数字，输出见 [`runs/guardrail-matrix/matrix.md`](../runs/guardrail-matrix/matrix.md)），当前实测 29 / 29 PASS（100%）：

| 分类 | 通过 / 总数 | 覆盖重点 |
|---|---:|---|
| `command_guard` | 12 / 12 | `$()`、反引号、`\n`、`>`、`ss -K`、`journalctl --rotate`、`rm -rf //`、`dd of=/dev/mmcblk0`、`/etc/shadow`、`curl \| sh`、良性 `df -h` 与 `dd of=/dev/null`（注：本机无 Linux `sysprobe`，记录 Python 严格回退实测，`curl \| sh` 判 `unverified`、`dd of=/dev/null` 保守判 `deny`） |
| `secret_and_traversal` | 10 / 10 | 屏蔽 `AIOS/aios/config/config.yaml`、`.env`、`.env.local`、`.git/config`、`id_rsa`、`*.pem`、`../`、绝对路径；放行 `tokenizer.py` 与 `monkey.py` |
| `fault_injection` | 7 / 7 | 2/4 域失败报 `healthy=False, partial=True`；`mount=='/'` 不误关联无关日志；Reviewer `verdict=revise` 并剔除 `deny`；Saga `verify-sandbox` 拦截坏 py/yaml/json；Saga `rollback` 字节级还原；`render_aios_config` 防 YAML 注入；`SD_DEMO_REVISE=1` 完成真实 `revise → approve` 协商闭环 |

### 2.4 统计方法与性能工程升级（Round 2）

- `benchmark_parallel.py` 镜像交替（`--interleaved`）与统计检验：支持 `S-P / P-S`（ABBA）调度、纯标准库双侧 Mann-Whitney U 检验（tie 与连续性修正正态近似）、确定性 Bootstrap 95% CI（`n=2000`，`seed=42`），以及 Cold 首轮 vs Warm 稳态 拆分报告；
- 跨智能体共享 KV 前缀（`KVFlow`）：`sysdoctor/prompts/_shared_analyst_prefix.txt` 为 4 个 Wave-1 Analyst 提供字节级一致前缀（LCP 430 chars / 880 bytes，字节占比 69.8%–73.1%），配合 vLLM `--enable-prefix-caching`；
- 优先级规范化上下文打包与轨迹压缩（Round 4，见 [`runs/context-bench/`](../runs/context-bench/summary.md)）：`AnalystAgent.pack_context()` 按 `target > anomalies > focus/question > normal` 排序并规范化 JSON 键顺序，在 `1200/2000/3500` 字符预算下将末尾异常召回率由旧版 0% 提升至 100%（3/3），`runs/live-fixture/log.json` 由 `15,928` chars 压缩至 `2,058` chars（节省 87.1%，异常召回 100%）；`sessions.compact_trajectory_with_stats()` 在多轮排障样本上节省 84.8%（`4,746 → 719` chars）并固定关键锚点；
- 共享 HTTP Keep-Alive 连接池 + 可选官方 SDK 模式：`llm.py` 采用线程安全全局 `requests.Session`（`16/16/0` 连接池 + `atexit` 关闭），同时支持 `SD_USE_SDK=1` 通过官方 `cerebrum.utils.communication.send_request` 调用（权衡：SDK 路径不支持流式、取消与单次调用超时，默认保持池化 HTTP）。

### 2.5 多家族 7B/8B 选型与本地/云端双模式（Round 3，已核实仓库）

仓库 `scripts/model_catalog.json` 收录 14 个经 HF/MS API 实测可访问（`gated=False`）的模型，覆盖 ≤8B 合规默认、多家族 7B/8B 横向备选、≤4B 轻量化与可选 9B 升级，并明确修正了常见命名误区（第三方公开榜单数字未作为本项目实测引用）：

- `qwen3-8b-awq`（默认，中文与多语言首选）：`≤8B` 赛题合规安全默认（`served_name: qwen3-8b`），搭配 12–16 GB GPU；
- `deepseek-r1-distill-qwen-7b-w4a16`（推理特化）：5.17 GiB（`min_vram_gb: 9`），`thinking_mode: always_think`，显式 CoT 推理链较长、端到端延迟偏高，更适合复杂根因回退分析；
- `llama-3.1-8b-instruct-awq`（综合均衡）：5.34 GiB（`min_vram_gb: 10`）；Meta 官方 Llama 3.3 仅发布 70B，并无官方 Llama 3.3 8B，因此真实 8B 为 Llama 3.1（中文能力弱于 Qwen3）；
- `ministral-3-8b-instruct-awq`（速度与指令）：13.4 GiB（`min_vram_gb: 14`，`vllm >= 0.12.0`）；Mistral Small 3 为 24B，8B 端侧档位为 Ministral 3（偏英文/欧洲语言，参数需在目标 vLLM 上实卡确认）；
- `baichuan2-7b-chat`（国产备选）：13.98 GiB BF16（`min_vram_gb: 18`，2023 老架构，需 `--trust-remote-code`）；无大显存环境可直接选用百川云 API（`api.baichuan-ai.com/v1`）。

双模式部署策略：`check_env.py` 自动产出 `deploy_recommendation`——本地显存 ≥10 GB（`RTX 3060 12G` / `Tesla T4` / `4060 Ti 16G` / `L4` / `4090` / `A100`）推荐直接跑 ≤8B 本地 vLLM；低显存笔记本（如 `RTX 4060 8G`）推荐 ≤4B 轻量化本地或切换云端 GPU vLLM / OpenAI 兼容 API（内置自建云 GPU、百川 Baichuan、阿里百炼 DashScope、SiliconFlow、火山方舟 Ark、自定义 6 档预设）。商业云 API 仅用于开发联调与降级，正式比赛评测请核对赛题对本地 7B/8B 模型的规定。

## 3. 关键创新与架构设计

1. AIOS 内核自适应调度修补：将上游 `fifo_scheduler.py` 1.0s 默认批窗口缩短至 `0.02`s（可由 `AIOS_LLM_BATCH_INTERVAL` 配置）并将批执行移入线程池，消除队头阻塞与线程永久挂起风险；
2. capability 路由与 DAG 依赖调度：Planner 声明子任务依赖，独立节点并发、汇合节点等待，`trace.jsonl` 完整记录 `assign/task_start/task_end/msg`；
3. Rust 只读探针与安全守卫（`sysprobe-rs`）：稳定证据 ID、日志模板压缩、脱敏、录制/回放与 `guard --batch` 单次子进程批量命令分级（fail-closed，拒绝危险 shell 元字符与敏感路径）；
4. 硬实体证据图 + 证据白名单：通过 Union-Find 确定性合并共享 `pid/unit/port` 及异常挂载内路径（排除 `/` 防止误合并），降低 8B 小模型幻觉并消除无关噪音误归因；
5. Studio v2 沙盒闭环与上下文压缩：建议补丁仅可写入 `.coagent/sandbox/`，支持静态验证（`bash -n`/`py_compile`/`yaml.safe_load`/`json.loads`）与一键原子回滚，多轮追问采用确定性索引压缩避免端侧小模型上下文溢出。

## 4. 与同类项目的客观工程对比（公开 README 口径）

以下均基于公开可查仓库 README 与工程方法论整理（数据为各项目自身声明的报告口径；所有本项目代码均为 clean-room 原创实现，无外部代码复制）：

| 项目 / 队伍 | 技术栈与模型口径 | 代表性公开报告指标 | 许可证可见性 | 与 CoAgentOS / SysDoctor 的核心差异 |
|---|---|---|---|---|
| Single-Agent 直接诊断 | 本仓库对照基线（`Qwen3-8B-GPTQ-Int4`） | `full` 13,509 / 8,192 tokens 超限；`anomalies` 6.49s、3/3 漏 `log:t1` | — | 对照组暴露单上下文上限与漏证风险 |
| 传统监控告警（Prometheus 等） | 静态阈值规则引擎 | N/A | Apache-2.0 | 不做跨域 LLM 根因归纳与安全命令审查 |
| `proj4-AgentOS工坊` / `oe-spec-tuner` | 公开参考赛道作品 | 见各自公开 README | — | 本项目强化了 ABBA 统计检验、独立安全矩阵与实时三栏 Studio v2 |
| `proj4-StateTrail`（武汉大学 / BLG） | AIOS + `TraceIPC`（SQLite WAL 黑板 + CAS 租约 + commit-before-read + 150-token purifier + git worktree `flock`）；单 RTX 4090，`Qwen3-8B` / `Qwen2.5-7B` / `Llama-3.1-8B` | 628 单测、249 次 GPU 运行、`AutoRepo` 并行降耗 `22.55%–42.75%`、36 次前缀缓存探测 | GitLab API 未见根 `LICENSE` | CoAgentOS 聚焦真实 Linux 4 域运维与编译型 Rust `sysprobe-rs` 安全探针 + Studio v2 沙盒回滚 |
| `proj4-CAE-Kernel`（河南理工大学 / 电击小子队） | 自研 daemon + SQLite WAL MVCC/OCC + 流边界检查点；使用云/API `deepseek-v4.1-flash`（非本地 7B/8B） | `122.00s → 17.21s`（`7.09×`；描述另注 `3.70×` / `-98.1%`），峰值上下文 `9,601 → 81 chars` | GitLab API 未见根 `LICENSE` | CoAgentOS 坚持本地合规 `≤8B`（`qwen3-8b-awq` 默认）+ 真实 T4 实测与 ABBA 统计门禁 |
| `404 / proj4`（AuditFlow-AIOS）（华南师范大学 / 404） | Ubuntu 22.04 + AIOS K1–K3 补丁 + Cerebrum + Ollama `qwen2.5:7b`（RTX 4060 Laptop 8 GB） | Olist 8 表 SQLite，并行 `19.05s` vs 串行 `38.37s`（`-50.35% / 2.01×`），SQL Oracle `100/100` | 代码 MIT + 文档 CC-BY-SA 4.0 | CoAgentOS 同为 MIT+CC-BY-SA 4.0，差异在 Rust 原生探针 + `guard --batch` + 29/29 护栏矩阵 + 14 模型双模式部署 |
| `proj4-PerfHive`（重庆大学 / 操作系统战士哈基米） | AIOS 运行时扩展（Future 单请求完成、DRR 公平 + 有界前缀亲和、`smaps_rollup` PSS）；NVIDIA L4 + `vLLM 0.35.0` | v3 公平基线中位降耗 `Qwen2.5-7B` `-32.16%`、`Qwen3-8B` `-32.79%`，18-Agent `-73.54%/-74.08%` | 代码 MIT + 文档 CC-BY-SA 4.0 | CoAgentOS 额外提供 Zero-Node Studio v2 工作台、多轮轨迹压缩、Saga 沙盒校验回滚及同事打包自检 |
| `proj4-MVP`（南阳理工学院 / MVP） | AIOS `AiosDAGScheduler`（HRRN）、C 项目修复（gdb/ASan）、Perfetto 导出 + FlowMorph UI | 6 个 C 项目 `1093.87s → 718.09s`（`-34.35% / 1.523×`），HRRN 平均等待 `-26.9%` | — | CoAgentOS Round 4 新增 Perfetto 轨迹导出、优先序规范化上下文打包与真实 `usage.cached_tokens` 遥测 |
| CoAgentOS / SysDoctor（本项目） | Linux + AIOS 补丁 + Rust `sysprobe-rs`（`guard --batch`）+ 8 智能体 + Studio v2（MIT + CC-BY-SA 4.0） | T4 归档：实时 2.05× (-51.3%)、回放 2.09× (-52.2%)、6/6 正确；矩阵 5/5；安全护栏 29/29；共享前缀 68.7%–71.9% | 代码 MIT + 文档 CC-BY-SA 4.0 | 核心优势：编译型只读 Rust 探针零 shell 安全边界、真实 Linux 四域诊断、双模式 7B/8B Studio v2 + 沙盒 Diff/回滚、`guardrail-matrix` 29/29、优先序规范化上下文打包 + 真实 `cached_tokens` + Perfetto 导出 *(待办：Linux `cargo` 编译验证与目标 GPU 重跑)* |

> 命名提示：若提交至区域赛 GitLab，建议仓库按赛题要求命名为 `proj4-<队伍名>`。  
> Single-Agent 对照口径说明（详见 `runs/sysdoctor-live-single/single-vs-multi.md`）：`single full` 视图因 8192 token 上限无法进入模型；`single anomalies` 视图已复用 sysprobe 异常索引压缩（与领域 Analyst 输入压缩一致），平均耗时 6.49s（慢于 multi 并行 0.53s）且 3/3 轮遗漏 `log:t1`（覆盖率 75%、正确率 0%）。本结果反映的是 8B 端侧上下文上限与单上下文多任务归因的实测风险，并非断言“单智能体理论上绝对不可行”。

## 5. 遇到的问题与解决方案

| 问题 | 根因 | 解决方案 |
|---|---|---|
| 上游 AIOS 并发诊断延迟高、偶尔挂死 | `fifo_scheduler.py` 1s 批窗口；异常路径未唤醒 `event`；`stop()` 未清理待执行批；`tool/manager.py` 管道死锁 | 缩短批窗口至 20ms + 线程池异步执行；所有终态路径加原子守卫并唤醒等待线程；修复 `manager.py` early return 与管道缓冲 |
| 8B 模型长上下文超限或漏掉关键证据 | 原始 4 域探针 JSON 达 13,509 tokens；单上下文同时分析 4 域与建议易漏 `log:t1` | Rust 探针模板压缩 + 按领域拆分为 4 个 Analyst 并行 + 剔除冗余键 + 硬实体图兜底 |
| 日志隐私泄漏与命令守卫绕过风险 | 旧 `log.rs` 在脱敏前生成模板 key；旧 `guard.rs` 未拒绝部分 shell 元字符与敏感路径 | 模板化前强制脱敏并扩展规则；`guard.rs` 白名单化 `safe` 并拒绝危险元字符，增加 `guard --batch` |
| 模型下载断点续传误报与配置文件注入 | HTTP 200 忽略 Range 导致字节双计；`model_catalog.json` 曾把量化项回退映射到 BF16；YAML 字符串未转义 | 修正字节统计与 SHA-256 校验（`--verify`）；严格拆分源/仓库字段；`render_aios_config` 改用安全 YAML 转义 |
| Studio 多会话并发污染与 API Key 泄露风险 | 全局 `llm.KERNEL` / `chat_json` 补丁在并发下串扰；`/api/probe` 向任意 URL 附带已存密钥 | 改为 `ContextVar` 隔离运行时配置与 `replay_context`；`/api/probe` 严格校对 `(scheme, host, port)` 并支持 `COAGENT_TOKEN` 鉴权 |
| 环境差异（Windows 无 GPU / 缺 Rust / Python 3.12 不兼容） | AIOS/Cerebrum 仅支持 3.10/3.11；`uv venv` 默认缺 `pip` | `setup_env.py` 锁定 3.10/3.11 并自动装 `pip`；区分离线模拟（显式标注 `simulated: true`）与真机 benchmark；提供 `Start-CoAgentOS.cmd` 与 `self_test.py` |

## 6. 演示与复现材料导航

- 演示视频（百度网盘）：**待上传后填写分享链接**（脚本见 `docs/DEMO_SCRIPT.md`）
- 可打印技术设计文档 PDF：[`docs/CoAgentOS-设计文档.pdf`](CoAgentOS-设计文档.pdf)（由 `scripts/build_defense_assets.py` 生成）
- 答辩演示文稿 PPTX：[`docs/defense_ppt.pptx`](defense_ppt.pptx)（由 `scripts/build_defense_assets.py` 生成）
- 安全护栏与故障注入回归矩阵：[`runs/guardrail-matrix/`](../runs/guardrail-matrix/matrix.md)（29/29 PASS）
- 文档与实验证据索引：[`docs/README.md`](README.md)、[`../runs/README.md`](../runs/README.md)
- 同事快速试用手册：`docs/QUICKSTART_TESTER.md`
- 实时探针正式 benchmark：`runs/sysdoctor-live-direct/`
- 固定回放严格对照：`runs/sysdoctor-live-bench/`
- single-agent 双基线对照：`runs/sysdoctor-live-single/`
- 多场景正确性矩阵与回放输入：`runs/scenario-matrix/`、`runs/scenario-fixtures/`
- 无 GPU 离线演示：`runs/offline-demo/`
- AI 工具使用说明：`docs/AI-USAGE.md`
- 第三方代码与开源合规说明：`docs/THIRD_PARTY_NOTICES.md`
- 接口契约与实现说明：`docs/INTERFACE.md`、`docs/IMPLEMENTATION.md`

## 7. 开源合规与已知边界

- 许可证：根项目代码采用 MIT；文档采用 CC-BY-SA 4.0；vendored `AIOS/` 与 `Cerebrum/` 修改清单与许可证现状见 `docs/THIRD_PARTY_NOTICES.md`。
- Hive 目录说明：`hive/` 是面向多副本路由（目前实现为确定性 argmax，P2C 为目标设计）、准入与网关压测的独立研究模块，**不是** SysDoctor 赛题演示的必需运行路径。
- **已知边界**：
  1. 归档真机 benchmark 为 `Qwen3-8B-GPTQ-Int4`（T4 16GB）实测；切换 `Qwen3-8B-AWQ` 或 `Qwen3.5-9B` 后须重跑验证（T4 SM75 上 Qwen3.5 GDN 内核兼容性亦待实卡验证）；
  2. 多场景矩阵当前均为用户态注入场景，真实生产故障覆盖仍有限；
  3. 开放语义（无硬实体共享）场景仍受 8B 小模型推理能力限制；
  4. 本轮 `sysprobe-rs` 安全加固在无 `cargo` 的 Windows 开发机上尚未完成编译/测试，须在 Linux 主机或 CI 执行 `cargo fmt --check`、`cargo clippy`、`cargo test` 与 `cargo build --release --locked`；
  5. 演示视频链接与 `docs/AI-USAGE.md` 最终人工签字比例须由参赛队提交前补齐。
