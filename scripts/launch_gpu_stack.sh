#!/usr/bin/env bash
# Linux GPU 一键全栈启动脚本：
# 依赖检查 → 按 model_catalog.json 解析模型与启动参数 → 下载/校验 → 渲染配置 → 启动 vLLM & AIOS 并等待就绪 → 启动 Studio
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
  "$MODELS_DIR" "$COAGENT_DIR/logs" "$COAGENT_DIR/aios-root"

MODEL_ID="${MODEL_ID:-qwen3-8b-awq}"
MODEL_SOURCE="${MODEL_SOURCE:-modelscope}"
VLLM_BIN="${VLLM_BIN:-vllm}"
VLLM_PORT="${VLLM_PORT:-8091}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-8192}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-8}"
VLLM_MAX_BATCHED_TOKENS="${VLLM_MAX_BATCHED_TOKENS:-4096}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.85}"
AIOS_PORT="${AIOS_PORT:-8000}"
AIOS_SCHEDULER_POLICY="${AIOS_SCHEDULER_POLICY:-fifo}"
AIOS_PREFIX_TTL_S="${AIOS_PREFIX_TTL_S:-30.0}"
case "$AIOS_SCHEDULER_POLICY" in
  fifo|hrrn_prefix) ;;
  *) echo "[WARN] 未知 AIOS_SCHEDULER_POLICY=${AIOS_SCHEDULER_POLICY}，回退 fifo"; AIOS_SCHEDULER_POLICY="fifo" ;;
esac
export AIOS_SCHEDULER_POLICY AIOS_PREFIX_TTL_S
STUDIO_HOST="${STUDIO_HOST:-127.0.0.1}"
STUDIO_PORT="${STUDIO_PORT:-7860}"
READY_TIMEOUT="${READY_TIMEOUT:-180}"

# 安全护栏：默认仅监听回环地址；如需对外暴露必须显式设置 COAGENT_TOKEN
if [[ "$STUDIO_HOST" != "127.0.0.1" && "$STUDIO_HOST" != "localhost" && "$STUDIO_HOST" != "::1" && -z "${COAGENT_TOKEN:-}" ]]; then
  echo "[ERROR] STUDIO_HOST=${STUDIO_HOST} 为非回环地址，必须设置 COAGENT_TOKEN 以保护 /api/* 接口。" >&2
  exit 1
fi

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY="$REPO_ROOT/.venv/bin/python"
else
  echo "[1/5] 安装完整依赖 (uv sync)..."
  PY_INIT="$(command -v python3.11 || command -v python3.10 || command -v python3)"
  "$PY_INIT" "$REPO_ROOT/scripts/setup_env.py" --mode full
  PY="$REPO_ROOT/.venv/bin/python"
fi

# 从 model_catalog.json 解析 repo / served_name / 按源区分的 vLLM 参数，不猜测模型目录
RESOLVED_FILE="$(mktemp "$TMPDIR/coagent_model_resolve.XXXXXX")"
"$PY" - "$REPO_ROOT/scripts/model_catalog.json" "$MODEL_ID" "$MODEL_SOURCE" "$MODELS_DIR" > "$RESOLVED_FILE" <<'PY'
import json
import re
import shlex
import sys
from pathlib import Path

catalog_path, model_id, source, models_dir = sys.argv[1:5]
data = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
entry = next(
    (m for m in data.get("models") or [] if m.get("id") == model_id or m.get("served_name") == model_id),
    None,
)
if entry is None:
    raise SystemExit(f"[ERROR] 未在 model_catalog.json 中找到模型: {model_id}")

repo = (entry.get("ms_repo") if source == "modelscope" else entry.get("hf_repo")) or ""
if not repo:
    raise SystemExit(f"[ERROR] 模型 {entry['id']} 暂无已验证的 {source} 仓库，请切换下载源")

slug = re.sub(r"[^A-Za-z0-9._-]+", "--", repo.strip("/"))
model_path = str(Path(models_dir) / slug)
served_name = entry["served_name"]

flag_key = "ms_flags" if source == "modelscope" else "hf_flags"
raw_flags = entry.get(flag_key) or entry.get("vllm_flags") or []
argv = []
for f in raw_flags:
    argv.extend(shlex.split(f))

print(entry["id"])
print(repo)
print(served_name)
print(model_path)
for tok in argv:
    print(tok)
PY

mapfile -t RESOLVED_LINES < "$RESOLVED_FILE"
rm -f "$RESOLVED_FILE"

RESOLVED_ID="${RESOLVED_LINES[0]}"
RESOLVED_REPO="${RESOLVED_LINES[1]}"
SERVED_MODEL="${LLM_MODEL:-${RESOLVED_LINES[2]}}"
DEFAULT_MODEL_PATH="${RESOLVED_LINES[3]}"
VLLM_EXTRA_FLAGS=("${RESOLVED_LINES[@]:4}")

MODEL_PATH="${MODEL_PATH:-${QWEN3_MODEL_PATH:-${QWEN35_MODEL_PATH:-$DEFAULT_MODEL_PATH}}}"
echo "[2/5] 检查/下载模型: id=$RESOLVED_ID repo=$RESOLVED_REPO source=$MODEL_SOURCE target=$MODEL_PATH"
if [[ -f "$MODEL_PATH/config.json" ]] && "$PY" "$REPO_ROOT/scripts/download_model.py" --verify "$MODEL_PATH" --no-hash >/dev/null 2>&1; then
  echo "      本地模型已存在且结构校验通过: $MODEL_PATH"
else
  "$PY" "$REPO_ROOT/scripts/download_model.py" "$RESOLVED_ID" --source "$MODEL_SOURCE" --target "$MODEL_PATH"
fi

echo "[3/5] 渲染 AIOS 配置 (LLM_MODEL=${SERVED_MODEL})..."
export LLM_MODEL="$SERVED_MODEL"
export LLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
export LLM_API_KEY="${LLM_API_KEY:-sk-local}"
export CEREBRUM_KERNEL_URL="http://127.0.0.1:${AIOS_PORT}"
"$PY" "$REPO_ROOT/scripts/setup_env.py" --render-config \
  --model "$LLM_MODEL" --base-url "$LLM_BASE_URL" --api-key "$LLM_API_KEY" \
  --storage-dir "$COAGENT_DIR/aios-root"

VLLM_PID=""
AIOS_PID=""
USE_SETSID=0
if command -v setsid >/dev/null 2>&1; then
  USE_SETSID=1
fi

kill_tree() {
  local pid="$1"
  [[ -z "$pid" ]] && return 0
  if [[ "$USE_SETSID" -eq 1 ]]; then
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  else
    kill -TERM "$pid" 2>/dev/null || true
  fi
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  echo "[CoAgentOS] 正在停止后台服务 (AIOS=${AIOS_PID:-none}, vLLM=${VLLM_PID:-none})..."
  kill_tree "$AIOS_PID"
  kill_tree "$VLLM_PID"
  for pid in "$AIOS_PID" "$VLLM_PID"; do
    [[ -n "$pid" ]] && wait "$pid" 2>/dev/null || true
  done
  exit "$rc"
}
trap cleanup EXIT INT TERM

wait_http_ready() {
  local name="$1"
  local url="$2"
  local pid="$3"
  local log_path="$4"
  local waited=0
  while (( waited < READY_TIMEOUT )); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[ERROR] $name 进程提前退出，最近日志 ($log_path)：" >&2
      tail -n 30 "$log_path" >&2 || true
      exit 1
    fi
    if "$PY" -c "import sys, urllib.request; r = urllib.request.urlopen(sys.argv[1], timeout=2); sys.exit(0 if 200 <= r.status < 300 else 1)" "$url" >/dev/null 2>&1; then
      echo "      [OK] $name 就绪: $url (${waited}s)"
      return 0
    fi
    sleep 2
    waited=$((waited + 2))
  done
  echo "[ERROR] 等待 $name 就绪超时 (${READY_TIMEOUT}s): $url，请检查 $log_path" >&2
  exit 1
}

echo "[4/5] 启动 vLLM 与 AIOS 内核并等待就绪 (scheduler=${AIOS_SCHEDULER_POLICY}, prefix_ttl=${AIOS_PREFIX_TTL_S}s, 日志位于 $COAGENT_DIR/logs/)..."
VLLM_CMD=(
  "$VLLM_BIN" serve "$MODEL_PATH"
  --served-model-name "$SERVED_MODEL"
  --host 127.0.0.1
  --port "$VLLM_PORT"
  --max-model-len "$VLLM_MAX_MODEL_LEN"
  --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION"
  --max-num-seqs "$VLLM_MAX_NUM_SEQS"
  --max-num-batched-tokens "$VLLM_MAX_BATCHED_TOKENS"
  "${VLLM_EXTRA_FLAGS[@]}"
)
if [[ "$USE_SETSID" -eq 1 ]]; then
  setsid "${VLLM_CMD[@]}" > "$COAGENT_DIR/logs/vllm.log" 2>&1 &
else
  "${VLLM_CMD[@]}" > "$COAGENT_DIR/logs/vllm.log" 2>&1 &
fi
VLLM_PID=$!
wait_http_ready "vLLM" "http://127.0.0.1:${VLLM_PORT}/v1/models" "$VLLM_PID" "$COAGENT_DIR/logs/vllm.log"

if [[ "$USE_SETSID" -eq 1 ]]; then
  setsid bash -c 'cd "$1" && exec "$2" runtime/launch.py' _ "$REPO_ROOT/AIOS" "$PY" > "$COAGENT_DIR/logs/aios.log" 2>&1 &
else
  (cd "$REPO_ROOT/AIOS" && exec "$PY" runtime/launch.py) > "$COAGENT_DIR/logs/aios.log" 2>&1 &
fi
AIOS_PID=$!
wait_http_ready "AIOS" "http://127.0.0.1:${AIOS_PORT}/status" "$AIOS_PID" "$COAGENT_DIR/logs/aios.log"

echo "[5/5] 启动 CoAgentOS Studio: http://${STUDIO_HOST}:${STUDIO_PORT}"
# 注意：此处禁止使用 exec，否则当前 shell 被替换后 EXIT trap 不会执行，导致子进程泄露
"$PY" -m sysdoctor_core.studio --host "$STUDIO_HOST" --port "$STUDIO_PORT"
