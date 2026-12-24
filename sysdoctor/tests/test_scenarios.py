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
