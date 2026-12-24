# CoAgentOS Studio 快速试用手册（同事/评测者 1 页版）

> 本文档遵循 CC-BY-SA 4.0 协议。适用对象：收到压缩包或克隆仓库、想在 5 分钟内体验与反馈的同事/评测者。

## 1. 一键启动（不需要 Node.js 或提前装包）

解压到**不含特殊控制字符**的普通目录（支持空格和中文路径）：

- Windows：直接双击 `Start-CoAgentOS.cmd`（或运行 `Start-CoAgentOS.cmd --self-test` 先自检再启动）。
- Linux / macOS：执行 `bash start-coagentos.sh`（支持 `--self-test`）。

启动器会自动：检测 Python 3.10 / 3.11（拒绝 3.12+ 与微软商店空壳）→ 在当前目录 `.coagent/` 下建立隔离虚拟环境与缓存（不污染系统盘）→ 寻找 `7860` 起的第一个空闲端口 → 仅绑定 `127.0.0.1` 启动 → 自动打开浏览器。

## 2. 本地部署 vs 云算力 / 云 API 双模式（右上角「模型与设置」）

系统启动后会在「模型与设置 → 模型与端点」自动给出 `deploy_recommendation` 建议：

- 本地显存不足 10 GB（如 RTX 4060 8 GB 笔记本）：推荐切 ≤4B 轻量化模型本地运行，或改用 云 GPU（vLLM）/ 云端 OpenAI 兼容 API；
- 本地显存 ≥ 10–16 GB（RTX 3060 12G / Tesla T4 / 4060 Ti 16G）：直接部署官方合规默认 `qwen3-8b-awq`；
- 云 GPU / 更大显存（L4 / RTX 4090 / A100）：可在设置页 GPU 档位选择器中切换 7 档预设（`rtx4060` / `rtx3060` / `t4` / `rtx4060ti` / `l4` / `rtx4090` / `a100`），自动生成对应 `vllm serve` 命令并在显存不足时显示 `vram_warning`。

| 档位 / 厂商 | 模型 / 端点预设 | 定位与注意 | 合规说明 |
|---|---|---|---|
| ≤4B 轻量化 | `qwen3.5-0.8b-awq` / `qwen3.5-2b-awq`（仅 HF）/ `qwen3-4b-awq` / `qwen3.5-4b-w4a16` | 4–8 GB 显存笔记本本地可跑 | 轻量化，本机易跑 |
| ≤8B 官方默认 | `qwen3-8b-awq`（`served_name: qwen3-8b`） / `qwen2.5-7b-instruct-awq` | 12–16 GB GPU；中文与多语言首选 | **赛题合规默认** |
| ≤8B 多家族备选 | `deepseek-r1-distill-qwen-7b-w4a16`（推理特化，常开 `<think>` 延迟较高）、`llama-3.1-8b-instruct-awq`（综合均衡，官方 8B 为 3.1 非 3.3）、`ministral-3-8b-instruct-awq`（速度与指令，Mistral Small 3 为 24B，8B 档为 Ministral 3，13.4 GiB）、`baichuan2-7b-chat`（2023 老架构 BF16，需 ≥18 GB） | 供横向对比与场景切换（未在本仓库重跑 benchmark） | **≤8B 合规** |
| 9B 可选升级 | `qwen3.5-9b-w4a16` / `qwen3.5-9b-awq` / `qwen3.5-9b-bf16` | ≥12–24 GB GPU（vLLM ≥ 0.17.0） | 非默认，**需确认赛题原文** |
| 云端 OpenAI 兼容 API | 一键预设：自建云 GPU vLLM / 百川 Baichuan（`api.baichuan-ai.com/v1`）/ 阿里百炼 DashScope / SiliconFlow 硅基流动 / 火山方舟 Ark / 自定义 | 无 GPU 或低显存电脑联调；切换预设不会覆盖已有 API Key | 商业 API 仅作联调/降级，正式评测请核对赛题本地 7B/8B 要求 |

- 本地权重支持 ModelScope 魔搭 / HF-Mirror / Hugging Face 断点续传下载；下载后点击 「校验完整性」 验证 SHA-256。
- 在 Linux GPU 服务器 上可一键拉起全栈：`MODEL_ID=qwen3-8b-awq MODEL_SOURCE=modelscope bash scripts/launch_gpu_stack.sh`。
- 密钥仅写入本地 `.env.local`（不会进 git 或打包产物）；如对外网监听，请先设置环境变量 `COAGENT_TOKEN`。

## 3. 离线体验 vs 真实 GPU（不要混淆）

- 离线回放模式（无 GPU 可用）：界面顶栏圆点显示琥珀色并明确标注 「模拟推理 · 非真实 GPU 性能」。用于体验 8 角色协作流程、DAG/Gantt 轨迹、Diff 视图、沙盒校验与一键回滚，**不代表真实模型速度或准确率**。
- 真机 AIOS 模式（Linux + vLLM + AIOS）：界面顶栏圆点显示绿色；若缺少 `sysprobe` 二进制，系统会自动退回回放并给出醒目 `probe_warning`，绝不静默伪造真机结果。
- 建议补丁默认仅写入 `.coagent/sandbox/` 沙盒目录，可点击 「校验沙盒」 和 「一键回滚」，不会修改你的宿主机系统配置。

## 4. 一条命令自检（推荐解压后先跑）

```bash
# Windows（也可直接传 --self-test 给 Start-CoAgentOS.cmd）
.coagent\venv\Scripts\python.exe scripts\self_test.py

# Linux / macOS
.coagent/venv/bin/python scripts/self_test.py

# 若已下载本地权重，附加完整性检查：
.coagent/venv/bin/python scripts/self_test.py --model-dir .coagent/models/qwen3-8b-awq
```

退出码为 `0`（无 `FAIL`）即表示环境、模型目录合规性、离线端到端演示与 Studio HTTP/SSE 均正常。

## 5. 反馈问题时请附带

1. 操作系统、Python 版本、GPU 型号与显存（或写“无 GPU / 云端 API”）；
2. `scripts/self_test.py --json` 输出（**先确认不含任何 API Key**）；
3. 浏览器内点击 「日志」→ 导出 JSONL 的对应片段；
4. 若界面异常，附截图与「模型与设置 → 环境与自检」状态。
