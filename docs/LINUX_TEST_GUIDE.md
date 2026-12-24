# CoAgentOS Linux 真机测试与问题修复手册

> 本文档遵循 CC-BY-SA 4.0 协议。适用于在 Linux 主机（含 RTX 3050 Ti 4 GB / RTX 3050 8 GB / 4060 / T4 / 4090 / 云 GPU）上对 CoAgentOS / SysDoctor + Studio v2 进行真机测试与问题修复协作。
>
> 更多按显卡与引擎选型细节可参考 [LINUX_DEPLOY.md](./LINUX_DEPLOY.md)；基准口径与同类对比可参考 [SUBMISSION.md](./SUBMISSION.md)。

---

## 一、拉取最新代码

可通过 GitHub 主仓库或 CNB 镜像仓库拉取（以最新提交 `0c9281b` 及之后版本为基线）：

```bash
# GitHub 主仓库
git clone https://github.com/baiye2941/CoAgentOS.git
cd CoAgentOS

# 或从 CNB 仓库拉取（同步自 GitHub 最新 main 后）
# git clone https://cnb.cool/baiye-2941/CoAgentOS.git
# cd CoAgentOS

# 若本地已有仓库：
# git pull origin main

git log -1 --oneline   # 确认至少包含 0c9281b
```

---

## 二、一键环境检测与安装（先预检，再正式装）

```bash
# 1) 预检（不改动系统、不下载权重）
bash scripts/linux_setup.sh --dry-run --skip-start

# 2) 确认检测到的 GPU / CUDA wheel / 推荐后端没问题后正式安装
bash scripts/linux_setup.sh --profile local --backend auto --source modelscope --skip-start
```

> 说明：
> - 全部缓存和虚拟环境默认隔离在 `.coagent/` 下，不会污染系统 Python。
> - 重跑 `scripts/linux_setup.sh` 会自动保留既有 `.env.local` 中的 `LLM_API_KEY`、`AIOS_SCHEDULER_POLICY` 与 `AIOS_PREFIX_TTL_S`（使用 `awk` 按键读取，不会 `source` 执行），放心重跑。
> - 要求 Python 3.10 或 3.11（脚本会自动查找，或通过 `uv` 隔离）。

---

## 三、按显卡选一种运行方案

### 方案 A：RTX 3050 / 3050 Ti 本地跑（最省心，推荐 Ollama）

- RTX 3050 Ti 4 GB：不要硬上 vLLM 8B，优先用 `qwen3:1.7b`（稳）或 `qwen3:4b`（部分层会自动卸载到内存）。
- RTX 3050 8 GB：优先用 `qwen3:4b`（或 vLLM `qwen3-4b-awq`）。

```bash
# 终端 1：启动 Ollama（开启 q8_0 KV 省显存）
OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_FLASH_ATTENTION=1 ollama serve

# 终端 2：拉取模型并启动 Studio
ollama pull qwen3:4b      # 4GB 显存可换成 qwen3:1.7b
bash scripts/launch_studio.sh
```

打开浏览器访问 `http://127.0.0.1:7860`，在「设置 → 环境与部署向导 → 2A. 本地部署」核对 `Base URL = http://127.0.0.1:11434/v1`、模型名与已拉取模型一致，点击「保存并体检」。

### 方案 B：控制面本地 + 云 GPU 跑 vLLM（推荐想测合规 `qwen3-8b-awq` 满血速度）

- 在租用的云 GPU（T4 / L4 / 4090 等）上拉取同一份开源权重并启动 vLLM（监听 `127.0.0.1:8091`）；
- 本地通过 SSH 隧道映射端口：
  ```bash
  ssh -N -L 8091:127.0.0.1:8091 <云主机用户名>@<云主机IP>
  ```
- 本地运行 `bash scripts/launch_studio.sh`，端点填 `http://127.0.0.1:8091/v1`、模型填 `qwen3-8b`。

> 说明：此模式下 Studio、AIOS 内核、Rust 探针、沙盒 Diff/回滚和原始日志都留在本地，只有压缩脱敏后的摘要发往云 GPU 推理服务。

### 方案 C：纯云端 OpenAI 兼容 API（无 GPU 或快速体验）

```bash
bash scripts/linux_setup.sh --profile cloud --skip-start
bash scripts/launch_studio.sh
```

打开 Studio 的「2B. 云算力 / API」选择预设（如通义 DashScope），填入你自己的 API Key，点击「保存并体检连通性」。

---

## 四、打开 Studio v2 后重点测这 6 件事

1. **自动环境检测**：进入「设置 → 环境与部署向导」，核对 GPU / 显存 / CUDA wheel / 推荐引擎是否识别准确。
2. **2A. 本地部署向导**：切换 GPU 档位（`rtx3050ti_4g` / `rtx3050_8g` / `t4`）、引擎（`auto` / `vllm` / `ollama` / `llamacpp`）和 KV 精度，确认下方正确显示：
   - 引擎 / CUDA wheel / 显存匹配徽章
   - 显存不足警告（如在 4 GB 档选 `qwen3-8b-awq`）
   - `linux_setup.sh` 与对应引擎启动命令
   - `.env.local` 预览（包含 `AIOS_SCHEDULER_POLICY=fifo` 与 `hrrn_prefix` 注释）、`config.yaml` 预览、可勾选部署清单
   - 在模型输入框输入 Hugging Face 仓库（如 `Qwen/Qwen3-4B-GGUF`）按回车，确认可正常返回预检结果。
3. **跑一轮诊断与轨迹导出**：用回放模式和真实模式各跑一次诊断，确认：
   - 右侧证据链 / Trace 显示正常；
   - 点击 Perfetto 导出，可下载 JSON，且能在 Perfetto UI（`https://ui.perfetto.dev`）正常打开；
   - 沙盒 Diff / 校验 / 一键回滚按钮工作正常。
4. **图表显示检查**：打开基准图表视图，确认：
   - 上下文压缩图 `6000` 档显示 `+1.8%`（灰色/次要色），**不得再出现 `--1.8%`**；
   - [context_compression.svg](./charts/context_compression.svg) 与 [anomaly_recall.svg](./charts/anomaly_recall.svg) 预算单位显示为「字符」而非 `B`；
   - `single_vs_multi` 表中 `Multi-Agent Parallel` 显示为 `2.09×`（不再是旧的 `2.11×`）。
5. **经验手册开关（可选）**：
   ```bash
   SD_USE_PLAYBOOK=1 bash scripts/launch_studio.sh
   ```
   跑完一轮诊断后检查 `.coagent/playbook.json` 是否生成，且每条记录均带 `"advisory_only": true`。
6. **调度策略透传（仅跑 `launch_gpu_stack.sh` 时）**：
   ```bash
   AIOS_SCHEDULER_POLICY=hrrn_prefix AIOS_PREFIX_TTL_S=30.0 bash scripts/launch_gpu_stack.sh
   ```
   确认第 `[4/5]` 步启动日志打印 `scheduler=hrrn_prefix, prefix_ttl=30.0s`。

---

## 五、最关键的 4 项 Linux 真机验证（Windows 开发机无法覆盖）

### 1) 编译并测试 Rust 探针 `sysprobe-rs`（需要 Rust ≥ 1.88）

```bash
# 如没有 cargo，先用：bash scripts/linux_setup.sh --profile local --install-rust --skip-start
cd sysprobe-rs
cargo fmt --check
cargo clippy --all-targets
cargo test --release
cargo build --release --locked
/usr/bin/time -v ./target/release/sysprobe brief
./target/release/sysprobe guard --batch <<< '["df -h /tmp", "rm -rf //", "ss -K dst 1.2.3.4"]'
cd ..
```

### 2) 用真实 `sysprobe` 二进制重跑安全护栏矩阵

```bash
.coagent/venv/bin/python sysdoctor/eval/run_guardrail_matrix.py --out-dir runs/guardrail-matrix
```

检查 `runs/guardrail-matrix/matrix.json` 中 `sysprobe_binary_present` 是否变为 `true`，以及是否仍保持 `29/29`。

### 3) 若接入 vLLM（本地或云 GPU），实测 Prefix Cache 命中率与串并行基准

```bash
.coagent/venv/bin/python sysdoctor/eval/prefix_cache_probe.py --url http://127.0.0.1:8091/metrics --snapshot /tmp/before.json

.coagent/venv/bin/python sysdoctor/eval/benchmark_parallel.py \
  '服务从昨晚开始很慢，偶尔 502，帮我查一下' \
  --repeat 5 --warmup 1 --interleaved \
  --replay runs/live-fixture \
  --out-dir runs/sysdoctor-live-bench \
  --expect proc:9005 --expect disk:/tmp/sysdoctor-composed-fault/mnt \
  --expect port:18080 --expect log:t1

.coagent/venv/bin/python sysdoctor/eval/prefix_cache_probe.py --url http://127.0.0.1:8091/metrics --snapshot /tmp/after.json
.coagent/venv/bin/python sysdoctor/eval/prefix_cache_probe.py --diff /tmp/before.json /tmp/after.json
```

### 4) 运行关键回归单测

```bash
.coagent/venv/bin/python -m pytest \
  sysdoctor/tests/test_studio_setup_api.py \
  sysdoctor/tests/test_scheduler_policies.py \
  sysdoctor/tests/test_context_engineering.py -q
```

---

## 六、常见报错排查与直接修改规范

| 报错 / 现象 | 常见原因 | 处理方式 |
|---|---|---|
| `CUDA out of memory` | 显存不足或上下文过长 | 改用 `≤4B`（Ollama `q8_0` KV），或将 `--max-model-len` 调到 `4096`、`--gpu-memory-utilization` 调到 `0.80` |
| `ValueError: Unsupported quantization` | HF / ModelScope 量化格式混用 | 严格使用 Studio 向导或 `scripts/model_catalog.json` 给出的按源命令 |
| `No module named 'pip'` | `uv` 创建的 venv 默认无 `pip` | 运行 `.coagent/venv/bin/python scripts/setup_env.py --mode studio` 或 `uv pip install pip` |
| `Python 3.12+` 依赖冲突 | 上游 `AIOS` / `Cerebrum` 仅官方兼容 3.10/3.11 | 运行 `uv venv --python 3.11 .coagent/venv` |
| `\r: command not found` | 编辑器把 `.sh` 改为 CRLF | 执行 `sed -i 's/\r$//' scripts/*.sh`（仓库 `.gitattributes` 已约束 LF） |
| `sysprobe: command not found` | 尚未编译 Linux 二进制 | 按第五节第 1 步执行 `cargo build --release --locked` |
| `cargo` 编译报错（`sysprobe-rs/`） | 本轮 Rust 改写在 Windows 未编译验证 | 直接修复编译 / clippy 报错并跑通 `cargo test --release` 后提交 |
| 页面排版、文案、CSS 瑕疵 | 尚未做真实浏览器像素级验收 | 直接修改 `sysdoctor/sysdoctor_core/studio/static/` 对应文件并用 `node --check` 校验 |

### 协作修改与提交规则

1. **先建修复分支**（避免直接强推 `main`）：
   ```bash
   git checkout -b fix/linux-test-$(date +%m%d)
   ```
2. **改完必做的最小检查**：
   - 改 Python：运行对应 `pytest`
   - 改 JS：`node --check sysdoctor/sysdoctor_core/studio/static/app.js sysdoctor/sysdoctor_core/studio/static/charts.js`
   - 改 `.sh`：`bash -n scripts/*.sh` 且保持 LF 行尾
   - 改 Rust：`cargo fmt --check && cargo clippy --all-targets && cargo test --release`
3. **安全底线**：
   - **严禁提交** `.env.local`、API Key、`.coagent/` 缓存或含个人路径/真实 IP 的未脱敏日志；
   - 提交前执行 `git status && git diff --stat` 核对变更范围；
   - 若更新了基准数据，请重新运行 `.coagent/venv/bin/python scripts/plot_benchmarks.py` 生成 SVG，不要手改图表数值。

---

## 七、测试结果反馈模板

测试完成后，直接按以下格式回贴即可：

- **机器配置**：Linux 发行版 / GPU 型号与显存 / Python 版本 / Rust 版本
- **运行方案与模型**：方案 A / B / C；实际使用的模型名与后端
- **真机验证结果**：
  - `sysprobe-rs`（`cargo test` / `build` / `brief` 耗时）：
  - `run_guardrail_matrix.py`（`sysprobe_binary_present` 与通过率）：
  - `benchmark_parallel.py` + `prefix_cache_probe.py --diff`（如有 vLLM）：
  - `pytest` 结果：
- **改动与问题**：修复分支名 / commit SHA、改动摘要、未解决的报错日志片段
