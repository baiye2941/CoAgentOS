#!/usr/bin/env python3
"""组合故障注入与录制：在真实 Linux 证据上构造跨领域组合故障演示。

注入以单个用户态 `demo-svc` 为共同主体，四类异常通过同一 pid/port/path 关联：
    1. 持续占满约一个 CPU 核（resource 证据）；
    2. 监听 TCP 端口并保留已断开的连接（net 的 CLOSE_WAIT 证据）；
    3. 向 journal/syslog 写重复错误日志，日志带 pid/port/path（log 证据）；
    4. 数据目录位于小型 ext4 loop 挂载点，填充至 >90%（disk 证据）。
所有注入均可清理；仅 mount/losetup 需要 sudo，普通用户不能创建 loop 挂载。

常用流程：
    python sysdoctor/scenarios/composed_fault.py start
    python sysdoctor/scenarios/composed_fault.py status
    python sysdoctor/scenarios/composed_fault.py record --out runs/live-fixture
    SYSPROBE_REPLAY=runs/live-fixture uv run python sysdoctor/eval/run_end_to_end.py ...
    python sysdoctor/scenarios/composed_fault.py stop
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

# 默认放在 /tmp：这是演示环境，不占仓库空间；重启后残留挂载仍可手工 umount。
DEFAULT_WORKDIR = Path("/tmp/sysdoctor-composed-fault")
META_NAME = "scenario.json"
SERVICE_SOURCE = r'''
import logging
import logging.handlers
import os
import socket
import sys
import threading
import time

port = int(sys.argv[1])
mount = sys.argv[2]
# run_id 让每次注入的日志模板互不相同；否则旧演示/手工测试的同模板日志会污染实体关联。
run_id = sys.argv[3] if len(sys.argv) > 3 else "manual"
# 后两个内部开关由外层 argparse 传入；保持位置参数是为了让服务源码短小，
# 它不面向最终用户，合法性由外层 CLI 保证。
cpu_on = sys.argv[4] != "0" if len(sys.argv) > 4 else True
log_on = sys.argv[5] != "0" if len(sys.argv) > 5 else True

listener = socket.socket()
listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
listener.bind(("127.0.0.1", port))
listener.listen(256)
held = []


def accept_loop():
    """接受连接但故意不关闭：客户端断开后服务端 fd 进入 CLOSE_WAIT。"""
    while True:
        try:
            conn, _ = listener.accept()
            held.append(conn)
        except OSError:
            return


threading.Thread(target=accept_loop, daemon=True).start()

# journald 会把可执行文件名作为 SYSLOG_IDENTIFIER。外层把 python 二进制复制成
# demo-svc 再运行，所以这里产生的日志 unit/identifier 也是 demo-svc。
handler = logging.handlers.SysLogHandler(address="/dev/log")
handler.setFormatter(logging.Formatter("demo-svc: %(message)s"))
logger = logging.getLogger("demo-svc")
logger.addHandler(handler)
logger.setLevel(logging.INFO)
message = f"composed-write failed: {mount}/data/blob pid={os.getpid()} port={port} run={run_id}"


def log_loop():
    """启动时先写出一批错误突发（>=20 条）再持续写入，避免刚启动即采集时未达阈值。"""
    for _ in range(22):
        logger.error(message)
        time.sleep(0.02)
    while True:
        logger.error(message)
        time.sleep(1.0)


if log_on:
    threading.Thread(target=log_loop, daemon=True).start()
# 先等第一批日志进入 journald，再让调用方制造网络/磁盘证据。
time.sleep(1.2)

# 64MiB 常驻内存让进程在 RSS 榜中可见；真正触发异常的是下面的单核忙循环。
memory_ballast = bytearray(64 * 1024 * 1024)
memory_ballast[0] = 1
counter = 0
while True:
    if cpu_on:
        # 单核忙循环：resource 探针按单核容量折算 CPU，持续 >80% 即异常。
        counter = (counter + 1) % 1_000_000
    else:
        # 健康/非 CPU 场景仍要保持服务存活，但不能把忙循环变成隐藏故障。
        time.sleep(1.0)
'''


def run(
    cmd: list[str], *, sudo: bool = False, check: bool = True
) -> subprocess.CompletedProcess:
    """运行无 shell 命令；sudo 统一加 -n，避免演示脚本在密码提示处卡死。"""
    argv = ["sudo", "-n", *cmd] if sudo else cmd
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:300]
        raise RuntimeError(f"命令失败（{proc.returncode}）：{' '.join(argv)}\n{detail}")
    return proc


def meta_path(workdir: Path) -> Path:
    return workdir / META_NAME


def load_meta(workdir: Path) -> dict:
    path = meta_path(workdir)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def wait_port(port: int, timeout: float = 3.0) -> None:
    """等服务监听就绪；只探测 localhost，不发送业务数据。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"demo-svc 没有在 {timeout}s 内监听 {port}")


def close_wait_clients(port: int, count: int) -> None:
    """制造 count 条 CLOSE_WAIT：客户端立即关闭，服务端按故障设定保留 fd。"""
    for _ in range(count):
        sock = socket.create_connection(("127.0.0.1", port), timeout=1.0)
        sock.close()
    # accept 线程有少量调度延迟；sleep 比轮询 ss 更简单，也不依赖 iproute2 输出格式。
    time.sleep(0.8)


def fill_mount(mount: Path, target_pct: float) -> None:
    """用真实写盘填满 loop 文件系统；稀疏文件不会占块，必须写真实零页。"""
    data = mount / "data"
    data.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(mount)
    target = usage.total * target_pct / 100.0
    blob = data / "blob"
    with blob.open("wb") as f:
        while shutil.disk_usage(mount).used < target:
            # 1MiB 小块便于精确控制目标百分比；128MiB 演示盘最多写一百多次。
            try:
                f.write(b"\0" * 1024 * 1024)
                f.flush()
            except OSError as exc:
                # ext4 会保留少量 root 块，普通用户写到最后可能先撞 ENOSPC。
                # 对故障注入来说“写不进去”本身就是满盘证据；其他 I/O 错误仍要上抛。
                if exc.errno != 28:
                    raise
                break
    final = shutil.disk_usage(mount)
    final_pct = final.used / final.total * 100
    if final_pct < target_pct - 2:
        raise RuntimeError(f"填充不足：{final_pct:.1f}% < {target_pct:.1f}%")


def process_alive(pid: int) -> bool:
    """只按 /proc 判断，避免把错误 pid 杀掉。"""
    return pid > 0 and Path(f"/proc/{pid}").exists()


def stop_process(pid: int) -> None:
    if not process_alive(pid):
        return
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and process_alive(pid):
        time.sleep(0.05)
    if process_alive(pid):
        os.kill(pid, signal.SIGKILL)


def clear_mount_contents(mount: Path) -> None:
    """清空已有挂载点下的写入文件，保留挂载点目录本身以支持重复 start。"""
    if not mount.exists():
        return
    for child in mount.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        else:
            try:
                child.unlink()
            except OSError:
                pass


def cleanup_mount(workdir: Path, *, existing_mount: bool = False) -> None:
    """卸载 loop 并脱离 loop 设备；existing_mount 模式只清空内容不卸载。"""
    mount = workdir / "mnt"
    image = workdir / "disk.img"
    if existing_mount:
        clear_mount_contents(mount)
        return
    if (
        mount.exists()
        and subprocess.run(["mountpoint", "-q", str(mount)], check=False).returncode
        == 0
    ):
        run(["umount", str(mount)], sudo=True)
    if image.exists():
        losetup = run(["losetup", "-j", str(image)], sudo=True, check=False).stdout
        for line in losetup.splitlines():
            device = line.split(":", 1)[0].strip()
            if device:
                run(["losetup", "-d", device], sudo=True, check=False)


def start(args: argparse.Namespace) -> dict:
    # 默认要求普通用户启动；容器演示场景显式传 --allow-root 放行。
    allow_root = bool(getattr(args, "allow_root", False))
    existing_mount = bool(getattr(args, "existing_mount", False))
    if os.geteuid() == 0 and not allow_root:
        raise RuntimeError(
            "请以普通用户运行 start；脚本只在 mount/losetup/chown 时内部使用 sudo（容器环境可加 --allow-root）"
        )
    workdir = Path(args.workdir).resolve()
    if meta_path(workdir).exists():
        stop_namespace = argparse.Namespace(workdir=str(workdir))
        stop(stop_namespace)

    workdir.mkdir(parents=True, exist_ok=True)
    mount = workdir / "mnt"
    image = workdir / "disk.img"
    mount.mkdir(parents=True, exist_ok=True)

    try:
        if existing_mount:
            if not os.path.ismount(mount):
                raise RuntimeError(
                    f"--existing-mount 要求 {mount} 已是独立挂载点（例如 docker --tmpfs {mount}:rw,size=128m）"
                )
            clear_mount_contents(mount)
        else:
            run(["truncate", "-s", f"{args.disk_mb}M", str(image)])
            run(["mkfs.ext4", "-q", str(image)])
            run(["mount", "-o", "loop", str(image), str(mount)], sudo=True)
            # ext4 loop 默认属于 root；chown 后填充文件和清理都不需要再提权。
            run(["chown", f"{os.getuid()}:{os.getgid()}", str(mount)], sudo=True)

        python_bin = Path(sys.executable).resolve()
        service_bin = workdir / "demo-svc"
        shutil.copy2(python_bin, service_bin)
        service_py = workdir / "demo_svc.py"
        service_py.write_text(SERVICE_SOURCE, encoding="utf-8")

        service_log = (workdir / "service.stdout.log").open("ab")
        run_id = uuid.uuid4().hex[:10]
        proc = subprocess.Popen(
            [
                str(service_bin),
                str(service_py),
                str(args.port),
                str(mount),
                run_id,
                "1" if args.cpu else "0",
                "1" if args.log else "0",
            ],
            stdout=service_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # 防止 Ctrl+C 把演示服务连同脚本一起杀掉
        )
        wait_port(args.port)
        close_wait_clients(args.port, args.clients)
        fill_mount(mount, args.fill_pct)
        time.sleep(0.8)  # 等 syslog/journal 落盘，避免马上 record 时少几条日志

        meta = {
            "pid": proc.pid,
            "port": args.port,
            "workdir": str(workdir),
            "mount": str(mount),
            "image": "" if existing_mount else str(image),
            "existing_mount": existing_mount,
            "clients": args.clients,
            "fill_pct": args.fill_pct,
            "cpu": args.cpu,
            "log": args.log,
            "run_id": run_id,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        meta_path(workdir).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return meta
    except Exception:
        # 注入脚本必须“失败也干净”：半挂载/半进程比没有演示更危险。
        if "proc" in locals():
            stop_process(proc.pid)
        cleanup_mount(workdir, existing_mount=existing_mount)
        raise


def stop(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    meta = load_meta(workdir)
    pid = int(meta.get("pid") or 0)
    if pid:
        stop_process(pid)
    mount = workdir / "mnt"
    existing_mount = bool(meta.get("existing_mount")) or (
        mount.exists() and not (workdir / "disk.img").exists() and os.path.ismount(mount)
    )
    cleanup_mount(workdir, existing_mount=existing_mount)
    # 只删除脚本自己创建的 workdir；拒绝删除根目录和 home，防止参数手滑。
    if workdir in (Path("/"), Path.home()):
        raise ValueError(f"拒绝清理危险目录：{workdir}")
    if existing_mount:
        # 保留已挂载的 mnt 目录本身，仅清理 workdir 下其他临时文件。
        if workdir.exists():
            for child in workdir.iterdir():
                if child == mount:
                    continue
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    try:
                        child.unlink()
                    except OSError:
                        pass
    else:
        shutil.rmtree(workdir, ignore_errors=True)
    print(f"stopped: {workdir}")
    return 0


def close_wait_count_from_proc(port: int, proc_tcp_paths: tuple[Path, ...] = (Path("/proc/net/tcp"), Path("/proc/net/tcp6"))) -> int:
    """直接解析 /proc/net/tcp* 中状态为 08 (CLOSE_WAIT) 且匹配本地端口的条目。"""
    port_hex = f":{port:04X}"
    total = 0
    readable = False
    for path in proc_tcp_paths:
        if not path.exists():
            continue
        readable = True
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
            cols = line.split()
            if len(cols) >= 4 and cols[3].upper() == "08" and cols[1].upper().endswith(port_hex):
                total += 1
    return total if readable else -1


def close_wait_count(port: int) -> int:
    """优先用 ss 统计当前 CLOSE_WAIT；容器未安装 ss 时回退解析 /proc/net/tcp。"""
    if shutil.which("ss"):
        proc = run(["ss", "-tan", "state", "close-wait"], check=False)
        if proc.returncode == 0:
            suffix = f":{port}"
            return sum(1 for line in proc.stdout.splitlines() if suffix in line)
    return close_wait_count_from_proc(port)


def status(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    meta = load_meta(workdir)
    if not meta:
        print(f"not running: {workdir}")
        return 1
    pid = int(meta["pid"])
    mount = Path(meta["mount"])
    usage = shutil.disk_usage(mount) if mount.exists() else None
    out = {
        **meta,
        "process_alive": process_alive(pid),
        "close_wait": close_wait_count(int(meta["port"])),
        "disk_use_pct": round(usage.used / usage.total * 100, 1) if usage else None,
        "comm": Path(f"/proc/{pid}/comm").read_text().strip()
        if process_alive(pid)
        else "",
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    # status 的期望值必须跟随注入参数：健康场景本来就没有 CLOSE_WAIT/满盘，
    # 不能拿组合故障阈值把它误判成故障注入失败。
    expected_clients = int(meta.get("clients", 100))
    network_ok = (
        out["close_wait"] >= expected_clients
        if expected_clients
        else out["close_wait"] >= 0
    )
    disk_ok = (
        (out["disk_use_pct"] or 0) >= 90
        if float(meta.get("fill_pct", 93)) >= 90
        else usage is not None
    )
    ok = out["process_alive"] and network_ok and disk_ok
    return 0 if ok else 1


def record(args: argparse.Namespace) -> int:
    """复用 sysprobe 自带 record；这里不加第二套录制逻辑，避免两边格式分叉。"""
    binary = Path(args.sysprobe_bin).resolve()
    if not binary.exists():
        raise FileNotFoundError(
            f"找不到 sysprobe：binary={binary}（先 cargo build --release）"
        )
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    run([str(binary), "record", "--dir", str(out), "--since", args.since])
    print(f"recorded: {out}")
    print(f"manifest: {out / 'manifest.json'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SysDoctor 可清理组合故障注入")
    parser.add_argument("--workdir", default=str(DEFAULT_WORKDIR), help="注入工作目录")
    sub = parser.add_subparsers(dest="cmd", required=True)

    start_parser = sub.add_parser("start", help="启动组合故障")
    start_parser.add_argument(
        "--port", type=int, default=18080, help="demo-svc 监听端口"
    )
    start_parser.add_argument(
        "--clients", type=int, default=120, help="CLOSE_WAIT 客户端数量"
    )
    start_parser.add_argument(
        "--disk-mb", type=int, default=128, help="ext4 loop 盘大小 MiB"
    )
    start_parser.add_argument(
        "--fill-pct", type=float, default=93.0, help="填充目标百分比"
    )
    start_parser.add_argument(
        "--no-cpu",
        dest="cpu",
        action="store_false",
        help="关闭单核忙循环，用于隔离磁盘/网络场景",
    )
    start_parser.add_argument(
        "--no-log",
        dest="log",
        action="store_false",
        help="关闭持续错误日志，用于健康负对照",
    )
    start_parser.add_argument(
        "--existing-mount",
        action="store_true",
        help="容器模式：跳过 mkfs.ext4/loop 挂载，直接复用已挂载的 workdir/mnt 限容文件系统",
    )
    start_parser.add_argument(
        "--allow-root",
        action="store_true",
        help="容器模式：允许以 root 身份启动 demo-svc",
    )
    start_parser.set_defaults(func=start)

    stop_parser = sub.add_parser("stop", help="停止并清理组合故障")
    stop_parser.set_defaults(func=stop)

    status_parser = sub.add_parser("status", help="检查故障是否仍然成立")
    status_parser.set_defaults(func=status)

    record_parser = sub.add_parser("record", help="录制当前真实证据为 replay fixture")
    record_parser.add_argument("--out", required=True, help="fixture 输出目录")
    record_parser.add_argument("--since", default="30m", help="日志时间范围")
    record_parser.add_argument(
        "--sysprobe-bin",
        default="sysprobe-rs/target/release/sysprobe",
        help="sysprobe 二进制路径",
    )
    record_parser.set_defaults(func=record)

    args = parser.parse_args(argv)
    result = args.func(args)
    return 0 if result is None else int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
