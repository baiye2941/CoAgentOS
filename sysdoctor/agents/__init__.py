"""agents —— 9 个 AIOS agent 包的容器。

每个子目录是一个独立 agent 包：entry.py 定义智能体类（必须可导入、支持单参数构造），
config.json 提供名称、描述、版本、入口文件名、入口类名与能力标签。

注意：AIOS 加载 agent 时不经过本包，而是把子目录文件复制到缓存后按路径单独加载
entry.py（见 Cerebrum/cerebrum/manager/agent.py 的 load_agent）。因此 entry.py
只能导入环境中已安装的包，不能使用包内相对导入。
"""
