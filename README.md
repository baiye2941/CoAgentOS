# CoAgentOS / SysDoctor

基于 Linux + AIOS + 端侧 `≤8B` 量化模型（默认 `qwen3-8b-awq`）的多智能体协作 Linux 故障诊断系统与图形化工作台。SysDoctor 把一次组合故障巡检拆解为资源、磁盘、网络、日志 4 个并行子任务，由 Planner 自动分派给领域 Analyst，再由 Diagnoser、Reviewer、Reporter 完成跨域根因归纳、命令安全审查与可追溯报告。

> 演示视频（百度网盘）：**待上传后填写分享链接**（录制脚本见 [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md)）  
> 赛道对齐：2026 全国大学生计算机系统能力大赛操作系统设计赛 · OS 功能挑战赛道（截止 2026-12-27；评分：执行展示 30% / 文档 20% / 工程规范 20% / AI 工具说明 10% / 视频 20%）。

## CoAgentOS Studio v2（三栏多智能体对话与 Diff 工作台）

项目提供零 Node.js 依赖的桌面风图形化工作台 CoAgentOS Studio v2（FastAPI + SSE 实时事件流，Codex 风格三栏布局）：

- **左栏（任务与会话）**：多轮诊断会话持久化（`.coagent/sessions/`）、搜索与日期分组、一键新建任务、`模型与设置`弹窗入口与明暗主题切换；
- **中栏（多轮协作对话画布）**：浮动输入器（支持 `max_parallel` 与停止生成）、可折叠「思考与执行」时间线（`<think>` 流式输出、探针调用、风险标签与 JSON 契约）、可点击证据芯片、内联 A/B 对比胶囊与建议补丁卡片；
- **右栏（可拖拽上下文抽屉）**：
  - `变更 Diff`：Unified / Split 双视图、语法高亮、建议补丁仅可写入 `.coagent/sandbox/`，内置校验沙盒与一键回滚；
  - `轨迹与性能`：8 角色 DAG 拓扑、同轴串/并行甘特时间线、20% 提速红线、5/5 多场景矩阵与 Single-Agent 对照表；
  - `报告与审计`：Markdown 诊断报告、审计检查与黑板 JSON；
  - `日志`：按来源（`bus/probe/llm/download/system`）过滤、搜索与 JSONL 导出；
- **模型与设置弹窗**：
  - **本地/云端双模式**：自动检测显存并给出 `deploy_recommendation`（8 GB 以下笔记本推荐 ≤4B 本地或云 GPU/云 API），内置 7 档 GPU 预设（`RTX 4060 8GB` / `RTX 3060 12GB` / `Tesla T4 16GB` / `RTX 4060 Ti 16GB` / `L4 24GB` / `RTX 4090 24GB` / `A100 40/80GB`）与 6 档云端预设（自建云 GPU vLLM / 百川 Baichuan / 阿里百炼 DashScope / SiliconFlow / 火山方舟 Ark / 自定义），显存不足时自动提示 `vram_warning`；
  - **≤8B 合规默认**：`qwen3-8b-awq`（推荐，中文与多语言首选）、`qwen3-8b-gptq-int4`（历史 T4 基准）、`qwen2.5-7b-instruct-awq`；
  - **≤8B 多家族经核实备选**：`deepseek-r1-distill-qwen-7b-w4a16`（推理特化，常开 `<think>` 延迟较高）、`llama-3.1-8b-instruct-awq`（综合均衡；Meta 官方 8B 为 Llama 3.1，无官方 Llama 3.3 8B）、`ministral-3-8b-instruct-awq`（速度与指令；Mistral Small 3 为 24B，8B 档为 Ministral 3）、`baichuan2-7b-chat`（2023 老架构 BF16，需 ≥18 GB；低显存可改用百川云 API）；
  - **≤4B 轻量化（本机友好）**：`qwen3.5-4b-w4a16`（5.2 GiB）、`qwen3-4b-awq`（2.5 GiB，8GB 笔记本友好）、`qwen3.5-2b-awq`（2.4 GiB，仅 HF）、`qwen3.5-0.8b-awq`（1.0 GiB，仅 HF）（详见 `scripts/model_catalog.json`）；
  - **9B 可选升级（需确认赛题原文）**：`qwen3.5-9b-w4a16` / `qwen3.5-9b-awq` / `qwen3.5-9b-bf16`（仅非默认可选）；
  支持 ModelScope 魔搭 / HF-Mirror / Hugging Face 断点续传下载与 SHA-256 完整性校验、vLLM 命令生成、AIOS `config.yaml` 安全渲染与环境诊断。

所有虚拟环境、缓存、会话与模型权重默认收敛在工作区 `.coagent/` 目录，避免污染系统盘。

## 同事一键试用与打包分发

详见一页版 [docs/QUICKSTART_TESTER.md](docs/QUICKSTART_TESTER.md)。

```bash
# Windows 双击启动（自动检查 Python 3.10/3.11、安装依赖并打开浏览器）
Start-CoAgentOS.cmd

# Linux / macOS 启动
bash start-coagentos.sh

# 打包干净的演示 zip（自动排除 .env/.coagent/.git，生成 SHA-256 清单，.sh 统一 LF）
python scripts/package_release.py --mode demo --out-dir dist

# 解压后一键自检（环境、模型目录合规、离线端到端演示、Studio HTTP/SSE 冒烟）
python scripts/self_test.py
# 若已下载本地模型，附加完整性校验：
python scripts/self_test.py --model-dir .coagent/models/qwen3-8b-awq
```

也可以直接用脚本启动或排查：

```bash
# Windows（无 GPU 调试 / 离线演示）
powershell -ExecutionPolicy Bypass -File scripts/launch_studio.ps1

# Linux（轻量控制台）
bash scripts/launch_studio.sh

# Linux GPU 服务器一键全栈（默认合规 ≤8B：qwen3-8b-awq）
MODEL_ID=qwen3-8b-awq MODEL_SOURCE=modelscope bash scripts/launch_gpu_stack.sh

# 单独执行环境检查 / 模型下载 / 完整性校验
python scripts/check_env.py
python scripts/download_model.py qwen3-8b-awq --source modelscope
python scripts/download_model.py --verify .coagent/models/qwen3-8b-awq
```

启动后访问 `http://127.0.0.1:7860`（默认仅监听回环地址；若对外暴露须设置 `COAGENT_TOKEN` 启用 Bearer 鉴权）。回放演示模式会在界面显式标注「模拟推理 · 非真实 GPU 性能」，不会与真机基准混淆。

## 环境要求

- Python 3.10 或 3.11（AIOS/Cerebrum 不支持 3.12+）；
- [uv](https://github.com/astral-sh/uv)（依赖版本由 `uv.lock` 固定）；
- Rust ≥ 1.88（`sysprobe-rs/Cargo.toml` 声明 `edition = "2024"`、`rust-version = "1.88"`），需要 `rustfmt`/`clippy`；
- Linux 主机环境（故障注入与 loop 挂载演示需无交互 `sudo`）；
- GPU、CUDA 和 vLLM 仅在运行真实模型推理/benchmark 时需要；离线回放、单元测试与 Studio 演示模式无需 GPU。

## 开发者安装

```bash
git clone https://cnb.cool/baiye-2941/CoAgentOS.git
cd CoAgentOS

# Python 依赖：Cerebrum/sysdoctor/hive 以 workspace 方式 editable 安装
uv sync

# Cerebrum 加载 agent 时会调用 python -m pip；uv venv 默认没有 pip
uv pip install pip

# Rust 探针（Linux）
cd sysprobe-rs && cargo build --release --locked && cd ..
```

`AIOS/` 不是 uv workspace 成员，运行时靠 `PYTHONPATH`/`cd AIOS` 导入；`Cerebrum/`、`sysdoctor/`、`hive/` 是 workspace 成员，本地修改即时生效。

## 模型与内核配置

当前仓库安全默认选用 `Qwen3-8B-AWQ`（`≤8B` 合规，vLLM 启动脚本：`sysdoctor/profiles/serve_qwen3_awq_vllm.sh`）。历史归档 T4 基准使用 `Qwen3-8B-GPTQ-Int4`（`sysdoctor/profiles/serve_qwen3_vllm.sh`）；如需尝试可选升级 `Qwen3.5-9B`（`sysdoctor/profiles/serve_qwen35_vllm.sh`，vLLM ≥ 0.17.0，T4 SM75 GDN 内核待实卡验证），请先确认赛题原文对模型参数量的限制。

仓库提供模板 `config/aios.config.yaml`，密钥不入库（推荐通过 `scripts/setup_env.py` 或 Studio 设置弹窗安全渲染，避免特殊字符破坏 YAML）：

```bash
export LLM_MODEL=qwen3-8b   # qwen3-8b-awq 在 model_catalog.json 中的 served_name
export LLM_BASE_URL=http://127.0.0.1:8091/v1
export LLM_API_KEY=sk-placeholder

envsubst '${LLM_MODEL} ${LLM_BASE_URL} ${LLM_API_KEY}' \
  < config/aios.config.yaml > AIOS/aios/config/config.yaml
```

云端 OpenAI 兼容端点只需修改 `LLM_BASE_URL`、`LLM_API_KEY` 与 `LLM_MODEL`；本地密钥请放在 `.env.local`（已在 `.gitignore` 中），切勿提交 `AIOS/aios/config/config.yaml`。

常用探针命令：

```bash
sysprobe-rs/target/release/sysprobe brief
sysprobe-rs/target/release/sysprobe resource
sysprobe-rs/target/release/sysprobe disk
sysprobe-rs/target/release/sysprobe net
sysprobe-rs/target/release/sysprobe log --since=10m
sysprobe-rs/target/release/sysprobe guard --cmd 'rm -rf /'
sysprobe-rs/target/release/sysprobe guard --batch   # stdin JSON 数组或逐行 JSON 字符串
sysprobe-rs/target/release/sysprobe record --dir runs/live-fixture --since=5m
```

## 快速验收（无 GPU）

```bash
uv sync
uv run python -m pytest sysdoctor/tests hive/tests -q
uv run python sysdoctor/eval/run_offline_demo.py --out runs/offline-demo
```

离线演示使用回放探针和固定假模型，只证明协作链路、依赖调度、双向交互和审计脚本正确；不能作为真实模型性能数据。

## 真实故障注入与录制（Linux）

```bash
cd sysprobe-rs && cargo build --release --locked && cd ..

# 启动组合故障：CPU 忙循环 + CLOSE_WAIT + 满盘 loop 挂载 + 高频错误日志
python3 sysdoctor/scenarios/composed_fault.py start
python3 sysdoctor/scenarios/composed_fault.py status

# 复用 sysprobe record 录制真实证据；之后可重复回放
python3 sysdoctor/scenarios/composed_fault.py record \
  --out runs/live-fixture --since 5m

# 演示结束后必须清理
python3 sysdoctor/scenarios/composed_fault.py stop
```

`start` 需要无交互 `sudo`（仅用于 loop mount/umount）。所有注入资源都在 `/tmp/sysdoctor-composed-fault` 下，不写系统盘、不杀系统进程。

## 真实模型串/并行测量

1. 启动统一模型服务（合规默认 `Qwen3-8B-AWQ`）：

```bash
MODEL_PATH=/path/to/Qwen3-8B-AWQ \
bash sysdoctor/profiles/serve_qwen3_awq_vllm.sh

# 历史 GPTQ-Int4 基线回退：
# QWEN3_MODEL_PATH=/path/to/Qwen3-8B-GPTQ-Int4 bash sysdoctor/profiles/serve_qwen3_vllm.sh
# 可选 9B 升级（需确认赛题原文，vLLM >= 0.17.0，T4 SM75 待实卡验证）：
# QWEN35_MODEL_PATH=/path/to/Qwen3.5-9B-W4A16 bash sysdoctor/profiles/serve_qwen35_vllm.sh
```

> `llm.py` 默认开启 `SD_NO_THINK=1`（对 Qwen3.5 自动跳过 `/no_think` 软开关），并会剥离 `<think>` 块。默认 `SD_STRICT_JSON=0`（紧凑模板 + pydantic 校验重试），可用 `SD_STRICT_JSON=1` 做 guided decoding A/B。

2. 启动 AIOS 内核：

```bash
cd AIOS
uv run python runtime/launch.py
```

3. 运行正式测量（`benchmark_parallel.py` 默认 `--warmup 1`，写入完整溯源头、统计中位数/std/min/max/P95/配对加速比，仅在 `meets_20pct && correct_rate == 1.0 && all_runs_ok` 时退出码为 0）：

```bash
PID=$(python3 -c 'import json; print(json.load(open("/tmp/sysdoctor-composed-fault/scenario.json"))["pid"])')
uv run python sysdoctor/eval/benchmark_parallel.py \
  '服务从昨晚开始很慢，偶尔 502，帮我查一下' \
  --repeat 3 \
  --warmup 1 \
  --out-dir runs/sysdoctor-live-direct \
  --log-since 5m \
  --expect proc:$PID \
  --expect disk:/tmp/sysdoctor-composed-fault/mnt \
  --expect port:18080 \
  --expect log:t1
```

固定回放模式（严格控制变量对照）：

```bash
uv run python sysdoctor/eval/benchmark_parallel.py \
  '服务从昨晚开始很慢，偶尔 502，帮我查一下' \
  --repeat 3 \
  --warmup 1 \
  --out-dir runs/sysdoctor-live-bench \
  --replay runs/live-fixture \
  --expect proc:9005 \
  --expect disk:/tmp/sysdoctor-composed-fault/mnt \
  --expect port:18080 \
  --expect log:t1
```

## 多场景正确性矩阵

```bash
uv run python sysdoctor/eval/run_scenario_matrix.py --out-dir runs/scenario-matrix
```

矩阵覆盖组合故障、CPU+日志、磁盘+日志、网络+日志和健康负对照（并校验 `log.json` 中**全部**异常模板）。如需重新录制四类隔离场景（需无交互 `sudo`，约 2 分钟）：

```bash
uv run python sysdoctor/scenarios/record_fault_matrix.py --out runs/scenario-fixtures
```

### 已归档测量结果（`Qwen3-8B-GPTQ-Int4` · Tesla T4 16GB 实测）

> [!NOTE]
> 以下归档结果在模型目录升级前使用 `Qwen3-8B-GPTQ-Int4` 测得；切换至 `Qwen3-8B-AWQ`、`4B/2B/0.8B` 或 `Qwen3.5-9B` 后，请在目标 GPU 上重跑 `benchmark_parallel.py` 更新实测数据。

- `runs/sysdoctor-live-direct/benchmark.md`：**实时探针正式证据**，串行平均 2.38s、并行平均 1.16s，加速比 2.05x、总时间减少 51.3%，正确率 6/6；
- `runs/sysdoctor-live-direct/serial-vs-parallel.svg`：实时 trace 生成的串/并行时间线对比图；
- `runs/sysdoctor-live-bench/benchmark.md`：固定回放严格对照，串行平均 1.12s、并行平均 0.53s，加速比 2.09x、总时间减少 52.2%，正确率 6/6；
- `runs/live-fixture/`：上述 benchmark 使用的真实故障回放输入；
- `runs/offline-demo/`：无 GPU 离线协作链路演示归档；
- `runs/scenario-matrix/matrix.md`：多场景正确性矩阵，5/5 场景正确，包含健康负对照；
- `runs/scenario-fixtures/`：矩阵使用的真实注入回放输入；
- `runs/sysdoctor-live-single/single-vs-multi.md`：同一真实故障回放下的 single-agent 双基线对照（`full` 13,509/8,192 token 超限；`anomalies` 6.49s 且 3/3 漏掉 `log:t1`）；
- `runs/sysdoctor-final/performance.md`：分阶段性能拆解与优化依据（历史优化记录）。

## 仓库结构

| 目录 | 作用 |
|---|---|
| `sysdoctor/` | 8 类协作智能体、DAG/Bus、Studio v2 工作台、评测、故障注入与测试 |
| `sysprobe-rs/` | Rust 只读探针、日志脱敏压缩、命令守卫（含 `--batch`）、证据录制 |
| `scripts/` | 模型目录、校验下载、环境检查、安全配置渲染、打包与自检脚本 |
| `AIOS/` | 上游 AIOS 内核及少量阻塞修复/调度优化（见 `docs/THIRD_PARTY_NOTICES.md`） |
| `Cerebrum/` | 上游 AIOS Agent SDK 及少量阻塞修复 |
| `hive/` | 额外的模型网关/调度/压测研究，**不是** SysDoctor MVP 必需路径 |
| `config/` | AIOS 配置模板，模型地址和密钥由环境变量/脚本渲染 |
| `docs/` | 设计文档、快速试用手册、接口契约、提交与合规材料 |
| `doc/` | 开发协作、交接与历史笔记归档（`doc/archive/DEV_NOTES.md`、`notes.md`） |
| `runs/` | 已归档测试证据、benchmark 与 `guardrail-matrix/` 输出（见 [runs/README.md](runs/README.md)） |

## 提交材料导航

- 文档总览与研究归档：[docs/README.md](docs/README.md)
- 实验证据与回归矩阵索引：[runs/README.md](runs/README.md)
- 同事一键试用手册：[docs/QUICKSTART_TESTER.md](docs/QUICKSTART_TESTER.md)
- 系统验证与提交报告：[docs/SUBMISSION.md](docs/SUBMISSION.md)
- 可打印设计文档 PDF：[docs/CoAgentOS-设计文档.pdf](docs/CoAgentOS-设计文档.pdf)（由 `scripts/build_defense_assets.py` 生成）
- 答辩演示文稿 PPTX：[docs/defense_ppt.pptx](docs/defense_ppt.pptx)（由 `scripts/build_defense_assets.py` 生成）
- 当前实现说明：[docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md)
- 早期方案推演与扩展设想：[docs/research/SysDoctor.md](docs/research/SysDoctor.md)
- 演示视频脚本：[docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md)
- AI 工具使用说明：[docs/AI-USAGE.md](docs/AI-USAGE.md)
- 第三方代码与开源合规说明：[docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md)
- Rust/Python 接口契约：[docs/INTERFACE.md](docs/INTERFACE.md)

## 许可证与第三方说明

- **源代码**：采用 [MIT License](LICENSE)。
- **文档**（`README.md`、`docs/` 等项目文档）：遵循大赛章程要求，采用 **CC-BY-SA 4.0**（Creative Commons Attribution-ShareAlike 4.0 International）。
- **第三方与 vendored 代码**：本项目包含上游 `AIOS/` 与 `Cerebrum/` 的代码及局部补丁（修改文件头均附来源与 MIT 声明）；详细来源、修改清单与许可证风险复核指引见 [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md)。
