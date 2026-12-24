# Linux 部署指南（含 RTX 3050 / 3050 Ti / 4060 / 4090 与低显存方案）

> 本文档遵循 CC-BY-SA 4.0 协议。适用于在 Ubuntu / Debian / Fedora / Arch 等 Linux 主机上快速部署 CoAgentOS / SysDoctor + Studio v2。

## 1. 一键自动化脚本（`scripts/linux_setup.sh`）

先做 `--dry-run` 预检，确认环境探测、CUDA wheel 源与选型无误后再正式执行：

```bash
# 预检（不改动系统或下载权重）
bash scripts/linux_setup.sh --dry-run

# 本地部署（自动识别 GPU/VRAM，选择最佳预设与推理后端）
bash scripts/linux_setup.sh --profile local --backend auto --source modelscope

# 云 API / 无 GPU 机器（只装 Studio 与离线环境）
bash scripts/linux_setup.sh --profile cloud --skip-start

# 仅在需要安装 Rust 工具链以编译 sysprobe-rs 时显式传入：
bash scripts/linux_setup.sh --profile local --install-rust
```

脚本会幂等完成：包管理器与 Python 3.10–3.12 检测（优先 `uv`）→ NVIDIA 显存 / CUDA 探测 → 匹配 PyTorch wheel index → 创建隔离 `.coagent/venv` → 渲染 `.env.local`（权限 `0600`）与 `AIOS/aios/config/config.yaml` → 可选编译 `sysprobe-rs`（需 `cargo`）→ 可选启动 Studio（`127.0.0.1:7860`）。

## 2. 按显卡与显存选型（本地 vs 云端双模式）

| GPU / 显存 | 对应预设 ID | 推荐推理后端 | 推荐模型 / 关键参数 | 说明 |
|---|---|---|---|---|
| **RTX 3050 Ti 4 GB**（笔记本） | `rtx3050ti_4g` | **Ollama / llama.cpp** | GGUF `Q4_K_M`（≤4B，`qwen3:1.7b` / `qwen3:4b` 或 `0.8B/2B`），KV `q8_0` | **不要强行用 vLLM 跑 8B**；也可用云端 OpenAI 兼容 API |
| **RTX 3050 8 GB** | `rtx3050_8g` | **Ollama `q8_0` KV** 或 vLLM（≤4B） | `qwen3-4b-awq`（2.5 GiB） / `qwen3.5-4b-w4a16`（5.2 GiB）；8B 仅限紧 `4096` ctx | 留足 KV 与桌面显存余量，防 OOM |
| **RTX 4060 8 GB** | `rtx4060` | Ollama `q8_0` 或 vLLM（≤4B） | 同上；若需严格跑 `qwen3-8b-awq`，建议切换 **云 GPU / 云 API** | Studio 向导会自动提示 `vram_warning` |
| **RTX 3060 12 GB** | `rtx3060` | **vLLM** | **`qwen3-8b-awq`**（合规默认，4K ctx，`max_num_seqs=4`） | 性价比本地合规主力 |
| **Tesla T4 16 GB** | `t4` | **vLLM** | **`qwen3-8b-awq`**（`--dtype half`，`VLLM_ATTENTION_BACKEND=TRITON_ATTN`，8K ctx） | 仓库历史实测硬件；SM75 上 Qwen3.5 GDN 内核仍待实卡验证 |
| **RTX 4060 Ti 16 GB** | `rtx4060ti` | **vLLM** | **`qwen3-8b-awq`**（8K ctx，`max_num_seqs=8`） | Ampere/Ada 架构兼容好 |
| **L4 / RTX 4090 24 GB** | `l4` / `rtx4090` | **vLLM** | **`qwen3-8b-awq`**（8K–16K ctx）或对比 `llama-3.1-8b-instruct-awq` / `deepseek-r1-distill-qwen-7b-w4a16` | 也可测试可选 `qwen3.5-9b`（须先确认赛题原文） |
| **A100 40/80 GB** | `a100` | **vLLM** | `--dtype bfloat16`，`max_num_seqs=32` | 高并发吞吐与批量消融 |

## 3. vLLM vs Ollama `q8_0` KV vs llama.cpp

- vLLM（推荐 ≥12 GB GPU）：支持连续批处理（Continuous Batching）、`--enable-prefix-caching`（充分利用本仓库 Wave-1 共享前缀 69.8%–73.1%）与 `/metrics` 观测（配合 `sysdoctor/eval/prefix_cache_probe.py`）。启动脚本：`sysdoctor/profiles/serve_qwen3_awq_vllm.sh`。
- Ollama（推荐 4–8 GB 笔记本）：安装轻量，支持 `OLLAMA_KV_CACHE_TYPE=q8_0`、`OLLAMA_FLASH_ATTENTION=1` 压缩 KV 显存；暴露 OpenAI 兼容地址 `http://127.0.0.1:11434/v1`。
- llama.cpp（`llama-server`）：适合无 CUDA/受限容器环境直接运行 GGUF `Q4_K_M`，参数 `--ctx-size 4096 --cache-type-k q8_0 --cache-type-v q8_0 --parallel 2`。

## 4. 自定义 Hugging Face 模型工作流

在 Studio v2 设置向导的「本地部署 → 搜索 Hugging Face / HF-Mirror」中：

1. 输入关键词（如 `Qwen3-4B-AWQ` 或 `Ministral-3-8B`），选择源（国内建议 `hf-mirror`）；
2. 点击「预检兼容性」，系统实时汇总 `.safetensors/.gguf/.bin` 权重体积、量化格式与显存余量，输出 `舒适 / 紧凑 / 超出显存` 状态与推荐后端；
3. 确认合法且非 gated 后点击「下载」，下载完成后自动/手动触发 SHA-256 校验（命令行等价：`python scripts/download_model.py --verify <模型目录>`）。

## 5. 编译与基准测试 `sysprobe-rs`（Linux 必跑）

> 本仓库的 Rust 安全加固与性能优化在无 `cargo` 的 Windows 开发机上尚未编译验证，请在 Linux 主机执行：

```bash
cd sysprobe-rs
cargo fmt --check
cargo clippy --all-targets
cargo test --release
cargo build --release --locked
/usr/bin/time -v ./target/release/sysprobe brief
./target/release/sysprobe guard --batch <<< '["df -h /tmp", "rm -rf //", "ss -K dst 1.2.3.4"]'
cd ..
```

Rust 工具链要求：≥ 1.88（`edition = "2024"`、`rust-version = "1.88"`）。编译完成后在 Linux 上重跑：

```bash
python sysdoctor/eval/run_guardrail_matrix.py --out-dir runs/guardrail-matrix
```

即可用真实 `sysprobe` 二进制替换当前 Windows 记录的 Python 严格回退实测。

## 6. 在线 GPU 基准与 Prefix Cache 实测

```bash
# 1. 记录实验前 vLLM /metrics 快照
python sysdoctor/eval/prefix_cache_probe.py --url http://127.0.0.1:8091/metrics --snapshot /tmp/before.json

# 2. 运行 ABBA 交替、带预热与统计检验的正式基准
python sysdoctor/eval/benchmark_parallel.py \
  '服务从昨晚开始很慢，偶尔 502，帮我查一下' \
  --repeat 5 --warmup 1 --interleaved \
  --replay runs/live-fixture \
  --out-dir runs/sysdoctor-live-bench \
  --expect proc:9005 --expect disk:/tmp/sysdoctor-composed-fault/mnt \
  --expect port:18080 --expect log:t1

# 3. 差分计算本次基准的真实前缀缓存命中率
python sysdoctor/eval/prefix_cache_probe.py --url http://127.0.0.1:8091/metrics --snapshot /tmp/after.json
python sysdoctor/eval/prefix_cache_probe.py --diff /tmp/before.json /tmp/after.json
```

## 7. 常见报错排查表

| 现象 | 常见原因 | 解决方案 |
|---|---|---|
| `CUDA out of memory` | 显存 < `min_vram_gb` 或 `max_model_len` 过大 | 调小 `--max-model-len 4096`、`--gpu-memory-utilization 0.80`，或切 `≤4B` / Ollama `q8_0` KV |
| `ValueError: Unsupported quantization` | HF/MS 不同仓库量化格式混用（如 `compressed-tensors` vs `awq`） | 使用 `model_catalog.json` / Studio 生成的按源命令，勿混抄参数 |
| `No module named 'pip'` | `uv` 创建的虚拟环境默认不含 `pip` | 执行 `uv pip install pip` 或 `python scripts/setup_env.py --mode studio` |
| `Python 3.12+` 依赖冲突 | 上游 `AIOS`/`Cerebrum` 仅官方兼容 3.10/3.11 | 用 `uv venv --python 3.11 .coagent/venv` |
| `TRITON_ATTN` / GDN 内核报错 | Tesla T4 (SM75) 不支持部分 SM80+ 融合内核 | Qwen3.5 回退合规默认 `qwen3-8b-awq`，或设 `CUDA_COMPAT=1` |
| `sysprobe: command not found` | 未编译 Linux 二进制或未加入 `PATH` | 见第 5 节编译；Studio 会自动降级回放并醒目提示 `probe_warning` |
| `chmod` / `\r: command not found` | `.sh` 被编辑器保存为 CRLF | 仓库 `.gitattributes` 已强制 `*.sh eol=lf`；本地可 `sed -i 's/\r$//' scripts/*.sh` |
| `HTTP 401 Unauthorized` | 启动时设置了 `COAGENT_TOKEN` | 请求头附带 `Authorization: Bearer <token>`（`/api/health` 免鉴权） |
