#!/usr/bin/env bash
# CoAgentOS Studio 启动脚本（Linux / macOS）：隔离所有缓存与虚拟环境到 .coagent/
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

COAGENT_DIR="${COAGENT_DIR:-$REPO_ROOT/.coagent}"
MODELS_DIR="${COAGENT_MODELS_DIR:-$COAGENT_DIR/models}"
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

mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$HF_HOME" "$MODELSCOPE_CACHE" \
  "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$TMPDIR" \
  "$MODELS_DIR" "$COAGENT_DIR/logs"

HOST="${STUDIO_HOST:-127.0.0.1}"
PORT="${STUDIO_PORT:-7860}"

# 非回环绑定且未设置 COAGENT_TOKEN 会暴露未鉴权的 /api/*；此处仅告警，不阻断启动
if [[ "$HOST" != "127.0.0.1" && "$HOST" != "localhost" && "$HOST" != "::1" && -z "${COAGENT_TOKEN:-}" ]]; then
  echo "[WARN] STUDIO_HOST=${HOST} 为非本机回环地址且未设置 COAGENT_TOKEN，建议设置访问令牌后再对外监听。" >&2
fi

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY="$REPO_ROOT/.venv/bin/python"
elif [[ -x "$COAGENT_DIR/venv/bin/python" ]]; then
  PY="$COAGENT_DIR/venv/bin/python"
else
  echo "[CoAgentOS] 初始化轻量隔离环境 (.coagent/venv)..."
  PY_INIT="$(command -v python3.11 || command -v python3.10 || command -v python3)"
  "$PY_INIT" "$REPO_ROOT/scripts/setup_env.py" --mode studio
  PY="$COAGENT_DIR/venv/bin/python"
fi

echo "[CoAgentOS] 启动 Studio: http://${HOST}:${PORT}"
exec "$PY" -m sysdoctor_core.studio --host "$HOST" --port "$PORT"
