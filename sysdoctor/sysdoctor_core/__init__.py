"""sysdoctor_core —— SysDoctor 公共库：与具体智能体角色无关的共享组件。

    schemas.py       数据结构定义（契约层）
    llm.py           LLM 包装层（温度、超时、JSON 校验重试）
    bus.py           消息总线 + 黑板 + trace
    dag.py           计划校验 + 依赖调度
    base.py          智能体基类、Analyst 基类
    trace2mermaid.py trace 时序图与甘特图

约定：不做 re-export，调用方使用全路径导入（如 from sysdoctor_core.schemas import Plan），
便于直接看出每个类的来源文件。
"""
