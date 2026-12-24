"""pytest 公共路径设置：把 sysdoctor/ 加入 sys.path，使测试可导入 sysdoctor_core、agents、tools。

`agents` 不在安装包内（wheel 只打包 sysdoctor_core），依赖此处的路径插入；
置于 conftest.py 可对全部用例统一生效。
"""

import os
import sys

SYSDOCTOR_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if SYSDOCTOR_ROOT not in sys.path:
    sys.path.insert(0, SYSDOCTOR_ROOT)
