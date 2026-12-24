# CoAgentOS Linux 测试与问题修复手册（基于 `0c9281b`）

> 本文档遵循 CC-BY-SA 4.0 协议。适用对象：在 Linux 主机（含 RTX 3050 / 3050 Ti / 4060 或云 GPU）上开展功能测试、真机验证与问题修复的同事。

明天麻烦帮忙把最新版本的 CoAgentOS / SysDoctor + Studio v2 完整测一遍。遇到能直接修的小问题，欢迎按文末规则改完推个分支（或小步提交）。

---

## 一、拉取最新代码

优先从 CNB 拉取（国内直连快），也可以从 GitHub 拉取（两边代码已同步）：

```bash
# 方式 1：CNB
git clone https://cnb.cool/baiye-2941/CoAgentOS.git
# 方式 2：GitHub
# git clone https://github.com/baiye2941/CoAgentOS.git

cd CoAgentOS
# 如果本地已经 clone 过，改为：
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
> - 重跑 `linux_setup.sh` 会自动保留你之前写在 `.env.local` 里的 `LLM_API_KEY` 和 `AIOS_SCHEDULER_POLICY`，放心重跑。
> - 要求 Python 3.10 或 3.11（脚本会自动找，或用 `uv` 隔离）。

---

## 三、按你的显卡选一种跑法

### 方案 A：RTX 3050 / 3050 Ti 本地跑（最省心，推荐 Ollama）
- RTX 3050 Ti 4 GB：不要硬上 vLLM 8B，用 `qwen3:1.7b`（稳）或 `qwen3:4b`（会有一部分卸载到内存）
- RTX 3050 8 GB：优先 `qwen3:4b`（或 vLLM `qwen3-4b-awq`）

```bash
# 终端 1：启动 Ollama（开启 q8_0 KV 省显存）
OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_FLASH_ATTENTION=1 ollama serve

# 终端 2：拉模型并启动 Studio
ollama pull qwen3:4b      # 4GB 显存可换成 qwen3:1.7b
bash scripts/launch_studio.sh
```

打开浏览器访问 `http://127.0.0.1:7860`，在「设置 → 环境与部署向导 → 2A. 本地部署」里核对 `Base URL = http://127.0.0.1:11434/v1`、模型名和你 pull 的一致，点击「保存并体检」即可。

### 方案 B：控制面本地 + 云 GPU 跑 vLLM（想测合规 `qwen3-8b-awq` 满血速度）
- 在租用的云 GPU（T4 / L4 / 4090）上按仓库脚本拉权重并启动 vLLM（监听 `127.0.0.1:8091`）；
- 本地执行 SSH 隧道把云端端口映射到本机：
  ```bash
  ssh -N -L 8091:127.0.0.1:8091 <云主机用户名>@<云主机IP>
  ```
- 本地运行 `bash scripts/launch_studio.sh`，端点填 `http://127.0.0.1:8091/v1`、模型填 `qwen3-8b`。

> 注意：只有压缩/脱敏后的摘要发给云 GPU，原始日志、沙盒补丁和 AIOS 控制面都在本地。

### 方案 C：纯云端 OpenAI 兼容 API（无 GPU 或显存不够快速体验）
```bash
bash scripts/linux_setup.sh --profile cloud --skip-start
bash scripts/launch_studio.sh
```
然后在 Studio 的「2B. 云算力 / API」选预设（如通义 DashScope），填你自己的 API Key，点「保存并体检连通性」。

---

## 四、打开 Studio v2 后重点测这 6 件事

1. **自动环境检测**：点「设置 → 环境与部署向导」，看 GPU / 显存 / CUDA wheel / 推荐引擎是否识别准确。
2. **2A. 本地部署向导（本次新接通）**：切换 GPU 档位（`rtx3050ti_4g` / `rtx3050_8g` / `t4`）、引擎（`auto`/`vllm`/`ollama`/`llamacpp`）和 KV 精度，确认下方能正常显示：
   - 引擎 / CUDA wheel / 显存匹配徽章
   - 显存不足警告（如在 4GB 档选 `qwen3-8b-awq`）
   - `linux_setup.sh` + 启动命令
   - `.env.local` 预览（包含 `AIOS_SCHEDULER_POLICY=fifo` 与 `hrrn_prefix` 注释）、`config.yaml` 预览、可勾选部署清单
   - 试着在模型框输入一个 Hugging Face 仓库（如 `Qwen/Qwen3-4B-GGUF`）按回车，看是否正常返回预检结果。
3. **跑一轮诊断 & 轨迹导出**：用回放模式和真实模式各跑一次诊断，确认：
   - 右侧证据链 / Trace 正常；
   - 点击 Perfetto 导出，能下载 JSON（可在 https://ui.perfetto.dev 打开）；
   - 沙盒 Diff / 校验 / 回滚按钮正常。
4. **图表显示检查**：打开基准图表视图，确认：
   - 上下文压缩图里 `6000` 档显示的是 `+1.8%`（灰色/次要色），**不能再出现 `--1.8%`**；
   - `docs/charts/context_compression.svg` 和 `anomaly_recall.svg` 单位显示为「字符」而非 `B`；
   - `single_vs_multi` 表里 `Multi-Agent Parallel` 显示的是 `2.09×`（不再是旧的 `2.11×`）。
5. **经验手册开关（可选）**：
   ```bash
   SD_USE_PLAYBOOK=1 bash scripts/launch_studio.sh
   ```
   跑完一轮诊断后看 `.coagent/playbook.json` 是否生成、且条目均带 `"advisory_only": true`。
6. **调度策略透传（仅跑 `launch_gpu_stack.sh` 时）**：
   ```bash
   AIOS_SCHEDULER_POLICY=hrrn_prefix AIOS_PREFIX_TTL_S=30.0 bash scripts/launch_gpu_stack.sh
   ```
   确认启动日志第 4 步打印 `scheduler=hrrn_prefix, prefix_ttl=30.0s`。

---

## 五、最关键的 4 项 Linux 真机验证（Windows 开发机跑不了的）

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
检查生成的 `runs/guardrail-matrix/matrix.json` 里 `sysprobe_binary_present` 是否变为 `true`，以及是否仍为 `29/29`。

### 3) 如果接了 vLLM（本地或云 GPU），测真实 Prefix Cache 命中率与串并行基准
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

### 4) 跑一轮关键单测
```bash
.coagent/venv/bin/python -m pytest \
  sysdoctor/tests/test_studio_setup_api.py \
  sysdoctor/tests/test_scheduler_policies.py \
  sysdoctor/tests/test_context_engineering.py -q
```

---

## 六、常见报错 & 你可以直接改的地方

| 报错 / 现象 | 原因 | 处理方式 |
|---|---|---|
| `CUDA out of memory` | 显存不够或 ctx 太大 | 换 `≤4B`（Ollama `q8_0` KV），或把 `--max-model-len` 调到 `4096`、`--gpu-memory-utilization` 调到 `0.80` |
| `ValueError: Unsupported quantization` | HF / ModelScope 量化格式混用 | 严格用 Studio 向导或 `scripts/model_catalog.json` 给出的按源命令，不要混抄参数 |
| `No module named 'pip'` | `uv` 建的 venv 默认没装 pip | 跑 `.coagent/venv/bin/python scripts/setup_env.py --mode studio` 或 `uv pip install pip` |
| `Python 3.12+` 依赖冲突 | `AIOS`/`Cerebrum` 仅官方兼容 3.10/3.11 | `uv venv --python 3.11 .coagent/venv` |
| `\r: command not found` | 编辑器把 `.sh` 改成了 CRLF | `sed -i 's/\r$//' scripts/*.sh`（仓库 `.gitattributes` 已约束 LF） |
| `sysprobe: command not found` | 还没编译 Rust 二进制 | 按第五节第 1 步执行 `cargo build --release --locked` |
| `cargo` 编译报错（`sysprobe-rs/`） | 本轮 Rust 改写在 Windows 未编译过 | 直接修编译/clippy 报错并跑通 `cargo test --release`，然后提交修复 |
| 界面排版、文案、CSS 瑕疵 | 尚未做真实浏览器像素级验收 | 直接改 `sysdoctor/sysdoctor_core/studio/static/` 下对应文件，`node --check` 确认无语法错 |

### 遇到问题需要改代码时的协作规范
1. **新建分支修改**（别直接强推 `main`）：
   ```bash
   git checkout -b fix/linux-test-$(date +%m%d)
   ```
2. **改完必做的最小检查**：
   - 改 Python：跑相关 `pytest`
   - 改 JS：`node --check sysdoctor/sysdoctor_core/studio/static/app.js charts.js`
   - 改 `.sh`：`bash -n scripts/*.sh` 且保持 LF 行尾
   - 改 Rust：`cargo fmt --check && cargo clippy --all-targets && cargo test --release`
3. **安全底线**：
   - **绝对不要提交** `.env.local`、API Key、`runs/` 里含个人路径/真实 IP 的未脱敏日志或 `.coagent/` 缓存；
   - 提交前用 `git status && git diff --stat` 看一眼变更范围；
   - 如果修了图表数据，务必重新跑 `.coagent/venv/bin/python scripts/plot_benchmarks.py`，不要手改 SVG 数字。
4. **提交后告诉我这几条就行**：
   - 你的机器配置（Linux 发行版、GPU 型号与显存、Python / Rust 版本）
   - 走的哪个方案（A / B / C）以及用到的模型
   - 第五节 4 项的结果（贴 `matrix.json` 汇总、`cargo test`、串并行 speedup、prefix cache diff）
   - 改了什么、分支名 / commit hash，还有哪块没跑通（直接贴报错日志）
