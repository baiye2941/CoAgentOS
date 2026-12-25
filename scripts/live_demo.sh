#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY="${ROOT_DIR}/.venv/bin/python"
PROBE="${ROOT_DIR}/sysprobe-rs/target/release/sysprobe"
SCENARIO_META="/tmp/sysdoctor-composed-fault/scenario.json"
OUT_DIR="runs/demo-live-cli"
DEFAULT_QUESTION="服务从昨晚开始很慢，偶尔 502，帮我查一下"

if [ -f "${ROOT_DIR}/.env.local" ]; then
  set -a
  # shellcheck disable=SC1091
  . "${ROOT_DIR}/.env.local"
  set +a
fi

export SYSPROBE_INCLUDE_MOUNTS="${SYSPROBE_INCLUDE_MOUNTS:-/tmp/sysdoctor-composed-fault/mnt}"

usage() {
  cat <<'USAGE'
SysDoctor 快捷运行入口

用法：
  bash scripts/live_demo.sh start            # 注入四域组合故障并查看状态
  bash scripts/live_demo.sh probe            # 运行四域 Rust 探针并摘要展示异常
  bash scripts/live_demo.sh ask [问题]       # 单次并行诊断并直接输出报告
  bash scripts/live_demo.sh bench [轮数]     # 串/并行交替对比（默认 3 轮）并输出汇总
  bash scripts/live_demo.sh report           # 查看最近一次诊断报告
  bash scripts/live_demo.sh guard            # 演示安全护栏拦截高危命令与放行只读命令
  bash scripts/live_demo.sh matrix [live]    # 查看多场景与健康负对照（加 live 现场重跑）
  bash scripts/live_demo.sh stop             # 清理故障现场与临时产物
USAGE
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  start)
    : > /var/log/syslog 2>/dev/null || true
    "$PY" sysdoctor/scenarios/composed_fault.py start --existing-mount --allow-root
    echo ""
    echo "=== 故障状态核验 ==="
    "$PY" sysdoctor/scenarios/composed_fault.py status
    ;;

  probe)
    "$PY" - "$PROBE" <<'PY'
import json, subprocess, sys

probe = sys.argv[1]
domains = [
    ("Resource (CPU/内存)", [probe, "resource"]),
    ("Disk (挂载点容量)", [probe, "disk"]),
    ("Network (端口/TCP)", [probe, "net"]),
    ("Log (系统日志模板)", [probe, "log", "--since", "5m"]),
]
for title, argv in domains:
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    print(f"\n=== {title} ===")
    if proc.returncode != 0:
        print("ERROR:", (proc.stderr or proc.stdout).strip())
        continue
    data = json.loads(proc.stdout)
    anomalies = data.get("anomalies", [])
    print("anomalies:", json.dumps(anomalies, ensure_ascii=False))
    anom_set = set(anomalies)
    for item in data.get("items", []):
        if item.get("id") in anom_set:
            print("  ->", json.dumps(item, ensure_ascii=False))
PY
    ;;

  ask)
    question="${1:-$DEFAULT_QUESTION}"
    trace_file="/tmp/sysdoctor-ask.jsonl"
    "$PY" sysdoctor/eval/run_end_to_end.py "$question" \
      --max-parallel 4 \
      --log-since 5m \
      --trace "$trace_file"
    ;;

  bench)
    repeat="${1:-3}"
    if [ ! -f "$SCENARIO_META" ]; then
      echo "未检测到活动故障（缺少 ${SCENARIO_META}），请先执行：bash scripts/live_demo.sh start" >&2
      exit 1
    fi
    pid="$("$PY" -c "import json; print(json.load(open('${SCENARIO_META}'))['pid'])")"
    echo "目标进程 PID=${pid}，开始 ${repeat} 轮串/并行交替测量..."
    "$PY" sysdoctor/eval/benchmark_parallel.py \
      "$DEFAULT_QUESTION" \
      --repeat "$repeat" --warmup 0 --interleaved \
      --out-dir "$OUT_DIR" \
      --log-since 5m \
      --expect "proc:${pid}" \
      --expect "disk:/tmp/sysdoctor-composed-fault/mnt" \
      --expect "port:18080" \
      --expect "log:t1"
    echo ""
    cat "${OUT_DIR}/benchmark.md"
    echo ""
    echo "并行对比时间轴 SVG：${OUT_DIR}/serial-vs-parallel.svg"
    ;;

  report)
    if [ ! -f "${OUT_DIR}/report.md" ]; then
      echo "尚未生成报告：${OUT_DIR}/report.md，请先执行 bench。" >&2
      exit 1
    fi
    cat "${OUT_DIR}/report.md"
    ;;

  guard)
    echo "=== 高危命令拦截测试 ==="
    "$PROBE" guard --cmd 'rm -rf /'
    echo ""
    echo "=== 安全只读命令放行测试 ==="
    "$PROBE" guard --cmd 'df -h /tmp/sysdoctor-composed-fault/mnt'
    ;;

  matrix)
    if [ "${1:-}" = "live" ]; then
      "$PY" sysdoctor/eval/run_scenario_matrix.py --out-dir runs/scenario-matrix-live
      cat runs/scenario-matrix-live/matrix.md
      echo ""
      echo "=== 健康负对照 (normal) ==="
      head -n 20 runs/scenario-matrix-live/normal/report.md
    else
      cat runs/scenario-matrix/matrix.md
      echo ""
      echo "=== 健康负对照 (normal) ==="
      head -n 20 runs/scenario-matrix/normal/report.md
    fi
    ;;

  stop)
    "$PY" sysdoctor/scenarios/composed_fault.py stop
    echo ""
    echo "=== 挂载点空间恢复核验 ==="
    df -h /tmp/sysdoctor-composed-fault/mnt
    : > /var/log/syslog 2>/dev/null || true
    rm -rf "$OUT_DIR" runs/scenario-matrix-live
    ;;

  help|-h|--help)
    usage
    ;;

  *)
    echo "未知子命令：$cmd" >&2
    usage
    exit 1
    ;;
esac
