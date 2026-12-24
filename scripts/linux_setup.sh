#!/usr/bin/env bash
# CoAgentOS Linux 一键自动检测与部署脚本（支持 RTX 3050 Ti 4GB / RTX 3050 8GB / 4060 / T4 / 4090 / A100）
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PROFILE="local"
BACKEND="auto"
MODEL_ID=""
MODEL_SOURCE="modelscope"
DRY_RUN=0
SKIP_START=0
INSTALL_RUST=0
STUDIO_HOST="${STUDIO_HOST:-127.0.0.1}"
STUDIO_PORT="${STUDIO_PORT:-7860}"

usage() {
  cat <<'EOF'
用法: bash scripts/linux_setup.sh [选项]

选项:
  --profile <local|cloud>                 部署模式（默认: local）
  --backend <auto|vllm|ollama|llamacpp>   本地推理后端（默认: auto，按显存自动匹配）
  --model <id|served_name|repo>           指定模型 ID 或 HF/MS 仓库（默认按显存自动选）
  --source <modelscope|hf-mirror|huggingface>  下载源（默认: modelscope）
  --dry-run                               仅打印检测结果与待执行命令，不修改系统或安装依赖
  --skip-start                            完成安装与配置校验后不自动启动 Studio
  --install-rust                          若缺少 cargo，允许安装 rustup（默认不静默安装）
  --help                                  显示本帮助
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="${2:-}"; shift 2 ;;
    --backend) BACKEND="${2:-}"; shift 2 ;;
    --model) MODEL_ID="${2:-}"; shift 2 ;;
    --source) MODEL_SOURCE="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-start) SKIP_START=1; shift ;;
    --install-rust) INSTALL_RUST=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "[ERROR] 未知参数: $1" >&2; usage; exit 2 ;;
  esac
done

case "$PROFILE" in
  local|cloud) ;;
  *) echo "[ERROR] --profile 仅支持 local 或 cloud，实得: $PROFILE" >&2; exit 2 ;;
esac
case "$BACKEND" in
  auto|vllm|ollama|llamacpp) ;;
  *) echo "[ERROR] --backend 仅支持 auto/vllm/ollama/llamacpp，实得: $BACKEND" >&2; exit 2 ;;
esac
case "$MODEL_SOURCE" in
  modelscope|hf-mirror|huggingface) ;;
  *) echo "[ERROR] --source 仅支持 modelscope/hf-mirror/huggingface，实得: $MODEL_SOURCE" >&2; exit 2 ;;
esac

COAGENT_DIR="${COAGENT_DIR:-$REPO_ROOT/.coagent}"
CACHE_ROOT="$COAGENT_DIR/cache"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export PIP_CACHE_DIR="$CACHE_ROOT/pip"
export HF_HOME="$CACHE_ROOT/huggingface"
export MODELSCOPE_CACHE="$CACHE_ROOT/modelscope"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm"
export TMPDIR="$CACHE_ROOT/tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export PYTHONUTF8=1

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[DRY-RUN]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

DISTRO="Linux"
PKG_MGR="unknown"
if [[ -r /etc/os-release ]]; then
  DISTRO="$(awk -F= '/^PRETTY_NAME=/{gsub(/"/,"",$2); print $2}' /etc/os-release)"
fi
if command -v apt-get >/dev/null 2>&1; then
  PKG_MGR="apt"
elif command -v dnf >/dev/null 2>&1; then
  PKG_MGR="dnf"
elif command -v pacman >/dev/null 2>&1; then
  PKG_MGR="pacman"
fi

PY_INIT="$(command -v python3.11 || command -v python3.10 || command -v python3 || true)"
if [[ -z "$PY_INIT" ]]; then
  echo "[ERROR] 未检测到 python3，请先用 $PKG_MGR 安装 python3.11。" >&2
  exit 1
fi
PY_VER="$("$PY_INIT" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"

GPU_NAME="none"
VRAM_MB=0
CUDA_VER=""
WHEEL_INDEX="cpu"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
  if [[ -n "$GPU_LINE" ]]; then
    GPU_NAME="$(echo "$GPU_LINE" | awk -F',' '{gsub(/^ +| +$/,"",$1); print $1}')"
    VRAM_MB="$(echo "$GPU_LINE" | awk -F',' '{gsub(/[^0-9]/,"",$2); print $2+0}')"
  fi
  CUDA_VER="$(nvidia-smi 2>/dev/null | awk 'match($0, /CUDA( UMD)? Version: *([0-9]+\.[0-9]+)/, a){print a[2]; exit}' || true)"
  WHEEL_INDEX="$("$PY_INIT" -c 'import sys; sys.path.insert(0,"scripts"); import setup_env; print(setup_env.detect_cuda_wheel_index(sys.argv[1]))' "$CUDA_VER")"
fi

VRAM_GB=$(( (VRAM_MB + 512) / 1024 ))
GPU_PRESET="none"
GPU_LOWER="$(echo "$GPU_NAME" | tr '[:upper:]' '[:lower:]')"
if [[ "$VRAM_MB" -gt 0 ]]; then
  if [[ "$GPU_LOWER" == *"3050 ti"* || "$VRAM_MB" -le 4900 ]]; then
    GPU_PRESET="rtx3050ti_4g"
  elif [[ "$GPU_LOWER" == *"3050"* && "$VRAM_MB" -le 9200 ]]; then
    GPU_PRESET="rtx3050_8g"
  elif [[ "$GPU_LOWER" == *"4060 ti"* ]]; then
    GPU_PRESET="rtx4060ti"
  elif [[ "$GPU_LOWER" == *"4060"* && "$VRAM_MB" -le 9200 ]]; then
    GPU_PRESET="rtx4060"
  elif [[ "$GPU_LOWER" == *"3060"* || "$VRAM_MB" -le 13800 ]]; then
    GPU_PRESET="rtx3060"
  elif [[ "$GPU_LOWER" == *"t4"* ]]; then
    GPU_PRESET="t4"
  elif [[ "$GPU_LOWER" == *"4090"* ]]; then
    GPU_PRESET="rtx4090"
  elif [[ "$GPU_LOWER" == *"l4"* || "$GPU_LOWER" == *"a10"* ]]; then
    GPU_PRESET="l4"
  elif [[ "$GPU_LOWER" == *"a100"* || "$VRAM_MB" -ge 32768 ]]; then
    GPU_PRESET="a100"
  else
    GPU_PRESET="rtx4060"
  fi
fi

CHOSEN_BACKEND="$BACKEND"
if [[ "$PROFILE" == "cloud" ]]; then
  CHOSEN_BACKEND="cloud"
elif [[ "$CHOSEN_BACKEND" == "auto" ]]; then
  if [[ "$GPU_PRESET" == "rtx3050ti_4g" || "$GPU_PRESET" == "rtx3050_8g" ]]; then
    CHOSEN_BACKEND="ollama"
  elif [[ "$VRAM_MB" -gt 0 ]]; then
    CHOSEN_BACKEND="vllm"
  else
    CHOSEN_BACKEND="cloud"
  fi
fi

if [[ -z "$MODEL_ID" ]]; then
  if [[ "$CHOSEN_BACKEND" == "ollama" ]]; then
    if [[ "$GPU_PRESET" == "rtx3050ti_4g" ]]; then
      MODEL_ID="qwen3:1.7b"
    else
      MODEL_ID="qwen3:4b"
    fi
  elif [[ "$GPU_PRESET" == "rtx3050ti_4g" ]]; then
    MODEL_ID="qwen3.5-2b-awq"
  elif [[ "$GPU_PRESET" == "rtx3050_8g" || "$GPU_PRESET" == "rtx4060" ]]; then
    MODEL_ID="qwen3-4b-awq"
  else
    MODEL_ID="qwen3-8b-awq"
  fi
fi

if [[ "$CHOSEN_BACKEND" == "ollama" ]]; then
  LLM_BASE_URL="http://127.0.0.1:11434/v1"
  SERVED_NAME="$MODEL_ID"
elif [[ "$CHOSEN_BACKEND" == "llamacpp" ]]; then
  LLM_BASE_URL="http://127.0.0.1:8080/v1"
  SERVED_NAME="$MODEL_ID"
elif [[ "$CHOSEN_BACKEND" == "cloud" ]]; then
  LLM_BASE_URL="${LLM_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
  SERVED_NAME="${LLM_MODEL:-qwen3-8b}"
else
  LLM_BASE_URL="http://127.0.0.1:8091/v1"
  SERVED_NAME="$MODEL_ID"
fi

echo "=== CoAgentOS Linux Auto-Setup ==="
echo "  Distro:      $DISTRO (pkg=$PKG_MGR)"
echo "  Python:      $PY_INIT ($PY_VER)"
echo "  GPU:         $GPU_NAME (${VRAM_MB} MB / ~${VRAM_GB} GB, preset=$GPU_PRESET)"
echo "  CUDA/Wheel:  ${CUDA_VER:-none} -> $WHEEL_INDEX"
echo "  Profile:     $PROFILE | Backend: $CHOSEN_BACKEND | Model: $MODEL_ID ($MODEL_SOURCE)"
echo "  Endpoint:    $LLM_BASE_URL"
echo "  Dry-Run:     $DRY_RUN"

run_cmd mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$HF_HOME" "$MODELSCOPE_CACHE" \
  "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$TMPDIR" \
  "$COAGENT_DIR/models" "$COAGENT_DIR/logs" "$COAGENT_DIR/aios-root"

run_cmd "$PY_INIT" "$REPO_ROOT/scripts/setup_env.py" --mode studio

VENV_PY="$COAGENT_DIR/venv/bin/python"
if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  VENV_PY="$REPO_ROOT/.venv/bin/python"
fi

# 可选编译 Rust 探针 sysprobe-rs；未经 --install-rust 授权不静默安装 rustup
if command -v cargo >/dev/null 2>&1; then
  echo "[sysprobe] 检测到 cargo，按需编译 release 二进制..."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] (cd $REPO_ROOT/sysprobe-rs && cargo build --release --locked)"
  else
    (cd "$REPO_ROOT/sysprobe-rs" && cargo build --release --locked)
  fi
elif [[ "$INSTALL_RUST" -eq 1 ]]; then
  echo "[sysprobe] --install-rust 已启用，安装 rustup 并编译 sysprobe-rs..."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y"
  else
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
    (cd "$REPO_ROOT/sysprobe-rs" && cargo build --release --locked)
  fi
else
  echo "[sysprobe] 未检测到 cargo，跳过编译（可加 --install-rust 安装后编译，或继续使用回放模式）。"
fi

# 写入 .env.local (0600) 与 config.yaml：保留既有 LLM_API_KEY 与调度策略，读取时不做 source 执行
ENV_FILE="$REPO_ROOT/.env.local"
EXISTING_API_KEY=""
EXISTING_SCHEDULER_POLICY=""
EXISTING_PREFIX_TTL_S=""
if [[ -r "$ENV_FILE" ]]; then
  EXISTING_API_KEY="$(awk -F= '/^LLM_API_KEY=/{sub(/^LLM_API_KEY=/,""); print; exit}' "$ENV_FILE" || true)"
  EXISTING_SCHEDULER_POLICY="$(awk -F= '/^AIOS_SCHEDULER_POLICY=/{sub(/^AIOS_SCHEDULER_POLICY=/,""); print; exit}' "$ENV_FILE" || true)"
  EXISTING_PREFIX_TTL_S="$(awk -F= '/^AIOS_PREFIX_TTL_S=/{sub(/^AIOS_PREFIX_TTL_S=/,""); print; exit}' "$ENV_FILE" || true)"
fi
if [[ -n "${LLM_API_KEY:-}" ]]; then
  EFFECTIVE_API_KEY="$LLM_API_KEY"
  KEY_SOURCE="env"
elif [[ -n "$EXISTING_API_KEY" ]]; then
  EFFECTIVE_API_KEY="$EXISTING_API_KEY"
  KEY_SOURCE="preserved(.env.local)"
else
  EFFECTIVE_API_KEY="sk-local"
  KEY_SOURCE="default(sk-local)"
fi
EFFECTIVE_SCHEDULER_POLICY="${AIOS_SCHEDULER_POLICY:-${EXISTING_SCHEDULER_POLICY:-fifo}}"
case "$EFFECTIVE_SCHEDULER_POLICY" in
  fifo|hrrn_prefix) ;;
  *) echo "[WARN] 未知 AIOS_SCHEDULER_POLICY=${EFFECTIVE_SCHEDULER_POLICY}，回退 fifo"; EFFECTIVE_SCHEDULER_POLICY="fifo" ;;
esac
EFFECTIVE_PREFIX_TTL_S="${AIOS_PREFIX_TTL_S:-${EXISTING_PREFIX_TTL_S:-30.0}}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] write $ENV_FILE (chmod 0600) LLM_MODEL=$SERVED_NAME LLM_BASE_URL=$LLM_BASE_URL key_source=$KEY_SOURCE scheduler=$EFFECTIVE_SCHEDULER_POLICY"
else
  TMP_ENV="$(mktemp "$TMPDIR/env_local.XXXXXX")"
  cat > "$TMP_ENV" <<EOF
LLM_MODEL=${SERVED_NAME}
LLM_BASE_URL=${LLM_BASE_URL}
LLM_API_KEY=${EFFECTIVE_API_KEY}
CEREBRUM_KERNEL_URL=http://127.0.0.1:8000
COAGENT_PROFILE=${PROFILE}
COAGENT_BACKEND=${CHOSEN_BACKEND}
COAGENT_GPU_PRESET=${GPU_PRESET}
COAGENT_CUDA_WHEEL=${WHEEL_INDEX}
OLLAMA_KV_CACHE_TYPE=q8_0
AIOS_SCHEDULER_POLICY=${EFFECTIVE_SCHEDULER_POLICY}
AIOS_PREFIX_TTL_S=${EFFECTIVE_PREFIX_TTL_S}
SD_MAX_PARALLEL=4
SD_NO_THINK=1
EOF
  chmod 0600 "$TMP_ENV"
  mv "$TMP_ENV" "$ENV_FILE"
fi

run_cmd "$VENV_PY" "$REPO_ROOT/scripts/setup_env.py" --render-only \
  --model "$SERVED_NAME" --base-url "$LLM_BASE_URL" --storage-dir "$COAGENT_DIR/aios-root"

if [[ "$CHOSEN_BACKEND" == "ollama" ]]; then
  echo "[HINT] 检测到低显存/入门显卡 ($GPU_PRESET)，推荐 Ollama q8_0 KV Cache："
  echo "       OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_FLASH_ATTENTION=1 ollama serve"
  echo "       ollama pull $MODEL_ID"
elif [[ "$CHOSEN_BACKEND" == "vllm" ]]; then
  echo "[HINT] 如需本地 vLLM，可下载并启动："
  echo "       $VENV_PY scripts/download_model.py $MODEL_ID --source $MODEL_SOURCE"
  echo "       MODEL_ID=$MODEL_ID MODEL_SOURCE=$MODEL_SOURCE bash scripts/launch_gpu_stack.sh"
fi

run_cmd "$VENV_PY" "$REPO_ROOT/scripts/setup_env.py" --validate || true

if [[ "$SKIP_START" -eq 1 || "$DRY_RUN" -eq 1 ]]; then
  echo "[OK] 安装/预演流程结束。手动启动 Studio: bash scripts/launch_studio.sh"
  exit 0
fi

echo "[CoAgentOS] 启动 Studio: http://${STUDIO_HOST}:${STUDIO_PORT}"
exec "$VENV_PY" -m sysdoctor_core.studio --host "$STUDIO_HOST" --port "$STUDIO_PORT"
