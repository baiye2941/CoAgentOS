"""故障注入脚本的离线约束测试。

真实 start/stop 需要 sudo、loop mount 和 journald，不适合单元测试；
这里固定住不依赖系统的关键契约：嵌入服务源码可编译、元数据路径规则稳定。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios import composed_fault


def test_embedded_service_source_is_valid_python():
    """嵌入服务会被写入临时目录独立执行，语法错误必须在仓库测试期暴露。"""
    compile(composed_fault.SERVICE_SOURCE, "demo_svc.py", "exec")


def test_meta_path_stays_inside_workdir(tmp_path):
    """元数据必须落在指定工作目录内，stop 才能按同一位置幂等清理。"""
    path = composed_fault.meta_path(tmp_path)
    assert path.parent == tmp_path
    assert path.name == composed_fault.META_NAME


def test_close_wait_count_from_proc(tmp_path):
    """无 ss 命令时应能直接从 /proc/net/tcp 精确统计指定端口的 CLOSE_WAIT。"""
    fake_tcp = tmp_path / "tcp"
    fake_tcp.write_text(
        "  sl  local_address rem_address   st tx_queue rx_queue\n"
        "   0: 0100007F:46A0 0100007F:C350 08 00000000:00000000\n"
        "   1: 0100007F:46A0 0100007F:C351 08 00000000:00000000\n"
        "   2: 0100007F:46A0 00000000:0000 0A 00000000:00000000\n"
        "   3: 0100007F:1F90 0100007F:C352 08 00000000:00000000\n",
        encoding="utf-8",
    )
    # 0x46A0 == 18080
    assert composed_fault.close_wait_count_from_proc(18080, (fake_tcp,)) == 2
    assert composed_fault.close_wait_count_from_proc(8080, (fake_tcp,)) == 1


def test_clear_mount_contents_preserves_mount_dir(tmp_path):
    """existing_mount 清理只删挂载点内部数据，保留 mnt 目录本身。"""
    mnt = tmp_path / "mnt"
    data = mnt / "data"
    data.mkdir(parents=True)
    (data / "blob").write_bytes(b"abc")
    composed_fault.clear_mount_contents(mnt)
    assert mnt.exists()
    assert list(mnt.iterdir()) == []
