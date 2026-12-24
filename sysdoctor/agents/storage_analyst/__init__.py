"""storage_analyst —— 磁盘分析 agent 包。

entry.py 为智能体入口，config.json 为 AIOS 元数据；两者被打包进 .agent 后
解压到缓存目录加载。因此 entry.py 不能 import 本目录下的其他 Python 模块；
.txt / .json 资源文件随包分发，可正常读取。
"""
