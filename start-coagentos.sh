#!/usr/bin/env bash
# CoAgentOS Studio one-click Linux/macOS launcher (must remain LF line endings).
set -euo pipefail

APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

DO_SELFTEST=0
DO_SETUP=0
OPEN_BROWSER=1
START_PORT="${STUDIO_PORT:-7860}"

show_help() {
  cat <<'EOF'
Usage: ./start-coagentos.sh [--self-test] [--setup] [--no-browser] [--port N]
  --self-test   Run scripts/self_test.py before launching Studio
  --setup       Force re-running scripts/setup_env.py --mode studio
  --no-browser  Do not automatically open the default browser
  --port N      Starting port on 127.0.0.1 (default: 7860)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --self-test) DO_SELFTEST=1; shift ;;
    --setup) DO_SETUP=1; shift ;;
    --no-browser) OPEN_BROWSER=0; shift ;;
    --port)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --port requires a numeric value" >&2
        exit 2
      fi
      START_PORT="$2"
      shift 2
      ;;
    --help|-h) show_help; exit 0 ;;
    *) echo "[WARN] Unknown option ignored: $1" >&2; shift ;;
  esac
done

# Keep all caches, virtualenvs, models, sessions, and temp files under .coagent/.
export COAGENT_DIR="${COAGENT_DIR:-$APP_DIR/.coagent}"
export COAGENT_MODELS_DIR="${COAGENT_MODELS_DIR:-$COAGENT_DIR/models}"
export UV_CACHE_DIR="$COAGENT_DIR/cache/uv"
export PIP_CACHE_DIR="$COAGENT_DIR/cache/pip"
export HF_HOME="$COAGENT_DIR/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$COAGENT_DIR/cache/huggingface/hub"
export MODELSCOPE_CACHE="$COAGENT_DIR/cache/modelscope"
export TORCH_HOME="$COAGENT_DIR/cache/torch"
export TRITON_CACHE_DIR="$COAGENT_DIR/cache/triton"
export VLLM_CACHE_ROOT="$COAGENT_DIR/cache/vllm"
export XDG_CACHE_HOME="$COAGENT_DIR/cache/xdg"
export TMPDIR="$COAGENT_DIR/cache/tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" \
  "$MODELSCOPE_CACHE" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" \
  "$XDG_CACHE_HOME" "$TMPDIR" "$COAGENT_MODELS_DIR" "$COAGENT_DIR/logs" \
  "$COAGENT_DIR/sessions" "$COAGENT_DIR/runs" "$COAGENT_DIR/sandbox"

VENV_DIR="$COAGENT_DIR/venv"
VENV_PY="$VENV_DIR/bin/python"
UV_BIN="$(command -v uv || true)"

check_py_supported() {
  local py="$1"
  command -v "$py" >/dev/null 2>&1 || return 1
  "$py" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 12) else 1)' >/dev/null 2>&1
}

BOOT_PY=""
if check_py_supported python3.11; then
  BOOT_PY="$(command -v python3.11)"
elif check_py_supported python3.10; then
  BOOT_PY="$(command -v python3.10)"
elif check_py_supported python3; then
  BOOT_PY="$(command -v python3)"
fi

if [[ -z "$BOOT_PY" ]]; then
  if [[ -n "$UV_BIN" ]]; then
    echo "[CoAgentOS] Bootstrapping isolated Python 3.11 environment via uv..."
    if ! "$UV_BIN" venv "$VENV_DIR" --python 3.11; then
      "$UV_BIN" venv "$VENV_DIR" --python 3.10
    fi
    BOOT_PY="$VENV_PY"
  else
    echo "[ERROR] Python 3.10 or 3.11 is required (Python 3.12+ is unsupported by AIOS)." >&2
    echo "  Install uv (recommended): https://docs.astral.sh/uv/" >&2
    echo "  Or install Python 3.11.9: https://www.python.org/downloads/release/python-3119/" >&2
    exit 1
  fi
fi

NEED_SETUP="$DO_SETUP"
if [[ ! -x "$VENV_PY" ]]; then
  NEED_SETUP=1
elif ! "$VENV_PY" -c 'import sys, pip, pydantic, requests, yaml, fastapi, uvicorn; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 12) else 1)' >/dev/null 2>&1; then
  NEED_SETUP=1
fi

if [[ "$NEED_SETUP" -eq 1 ]]; then
  echo "[CoAgentOS] Setting up isolated Studio environment in .coagent/venv..."
  "$BOOT_PY" "$APP_DIR/scripts/setup_env.py" --mode studio
fi

# Guarantee pip exists inside .coagent/venv (uv venv omits pip by default).
if ! "$VENV_PY" -m pip --version >/dev/null 2>&1; then
  echo "[CoAgentOS] Installing pip inside .coagent/venv..."
  if [[ -n "$UV_BIN" ]]; then
    "$UV_BIN" pip install --python "$VENV_PY" pip
  else
    "$VENV_PY" -m ensurepip --upgrade
  fi
fi

if [[ "$DO_SELFTEST" -eq 1 ]]; then
  echo "[CoAgentOS] Running self-test..."
  "$VENV_PY" "$APP_DIR/scripts/self_test.py"
fi

PORT="$("$VENV_PY" - "$START_PORT" <<'PY'
import socket
import sys

start = int(sys.argv[1])
for p in range(start, start + 100):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", p))
        print(p)
        break
    except OSError:
        pass
    finally:
        sock.close()
else:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
    sock.close()
PY
)"

STUDIO_HOST="${STUDIO_HOST:-127.0.0.1}"
if [[ "$STUDIO_HOST" == "0.0.0.0" || "$STUDIO_HOST" == "::" ]]; then
  STUDIO_URL="http://127.0.0.1:${PORT}"
else
  STUDIO_URL="http://${STUDIO_HOST}:${PORT}"
fi
echo "[CoAgentOS] Starting Studio at ${STUDIO_URL} (bind: ${STUDIO_HOST}, isolated dir: ${COAGENT_DIR})"
if [[ "$STUDIO_HOST" != "127.0.0.1" && "$STUDIO_HOST" != "localhost" && "$STUDIO_HOST" != "::1" && -z "${COAGENT_TOKEN:-}" ]]; then
  echo "[WARN] STUDIO_HOST=${STUDIO_HOST} 为非本机回环地址且未设置 COAGENT_TOKEN，/api/* 将无鉴权暴露。" >&2
fi

cd "$APP_DIR"
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

"$VENV_PY" -m sysdoctor_core.studio --host "$STUDIO_HOST" --port "$PORT" &
SERVER_PID=$!

# Poll /api/health (fallback /api/overview) before opening the default browser.
READY=0
if "$VENV_PY" - "$STUDIO_URL" <<'PY'
import sys
import time
import urllib.request

url = sys.argv[1]
deadline = time.monotonic() + 30.0
while time.monotonic() < deadline:
    for path in ("/api/health", "/api/overview"):
        try:
            with urllib.request.urlopen(url + path, timeout=1.0) as resp:
                if resp.status == 200:
                    raise SystemExit(0)
        except Exception:
            pass
    time.sleep(0.3)
raise SystemExit(1)
PY
then
  READY=1
fi

if [[ "$READY" -eq 1 && "$OPEN_BROWSER" -eq 1 ]]; then
  if command -v open >/dev/null 2>&1; then
    open "$STUDIO_URL" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1 && [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    xdg-open "$STUDIO_URL" >/dev/null 2>&1 || true
  fi
fi

wait "$SERVER_PID"
