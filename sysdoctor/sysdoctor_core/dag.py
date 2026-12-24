"""DAG 校验与多线程拓扑并发调度器。"""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

TERMINAL = frozenset({"done", "failed", "skipped"})


def validate(tasks: dict, known_caps: frozenset | set) -> list[str]:
    """校验能力标签、依赖存在性与无环约束（Kahn 拓扑排序）。"""
    errors: list[str] = []
    for tid, task in tasks.items():
        if task.get("capability") not in known_caps:
            errors.append(f"{tid}: 未知能力 {task.get('capability')}")
        for dep in task.get("depends_on", []):
            if dep not in tasks:
                errors.append(f"{tid}: 依赖 {dep} 不存在")
            elif dep == tid:
                errors.append(f"{tid}: 依赖了自己")

    if errors:
        return errors

    indegree = {tid: len(task.get("depends_on", [])) for tid, task in tasks.items()}
    children: dict[str, list[str]] = {tid: [] for tid in tasks}
    for tid, task in tasks.items():
        for dep in task.get("depends_on", []):
            children[dep].append(tid)

    queue_ready = deque(tid for tid, deg in indegree.items() if deg == 0)
    resolved = 0
    while queue_ready:
        current = queue_ready.popleft()
        resolved += 1
        for child in children[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue_ready.append(child)

    if resolved != len(tasks):
        return ["依赖关系有环，会导致死锁"]
    return []


def run_dag(
    tasks: dict,
    execute,
    bus=None,
    max_parallel: int = 4,
    known_caps: frozenset | set = frozenset(),
    cancel_event=None,
) -> dict:
    """按依赖关系并发执行任务，返回 {tid: done|failed|skipped}。

    支持可选的 ``cancel_event``（threading.Event）：置位后不再提交新的待执行任务，
    将剩余 pending 节点标记为 ``skipped``，等待已在途任务自然收口。
    """
    problems = validate(tasks, known_caps) if known_caps else []
    if problems:
        raise ValueError(f"计划不合法：{problems}")

    workers = max(1, int(max_parallel))

    def log(event: str, **kw) -> None:
        if bus is not None:
            bus.log(event, **kw)

    state = {tid: "pending" for tid in tasks}

    def runner(task: dict) -> dict:
        # task_start 与 task_end 均在 worker 线程内记录，避免排队耗时污染甘特图与峰值并发统计
        log("task_start", task=task["id"], deps=list(task.get("depends_on", [])))
        try:
            result = execute(task)
        except Exception as exc:
            result = {"status": "failed", "error": str(exc)[:200]}
        if result.get("status") != "wait":
            log(
                "task_end",
                task=task["id"],
                state="done" if result.get("status") == "ok" else "failed",
            )
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        running: dict = {}
        while True:
            cancelled = cancel_event is not None and cancel_event.is_set()
            changed = True
            while changed:
                changed = False
                for tid, task in tasks.items():
                    if state[tid] != "pending":
                        continue
                    if cancelled:
                        state[tid] = "skipped"
                        log("task_skip", task=tid, reason="cancelled")
                        changed = True
                        continue
                    deps = task.get("depends_on", [])
                    if any(state[d] not in TERMINAL for d in deps):
                        continue
                    if task.get("hard") and any(state[d] != "done" for d in deps):
                        state[tid] = "skipped"
                        log("task_skip", task=tid)
                        changed = True
                        continue
                    state[tid] = "running"
                    running[pool.submit(runner, {**task, "id": tid})] = tid

            if not running:
                break

            finished, _ = wait(running.keys(), return_when=FIRST_COMPLETED)
            for future in finished:
                tid = running.pop(future)
                result = future.result()
                if result.get("status") == "wait":
                    extra = result.get("add_deps", [])
                    tasks[tid]["depends_on"] = list(
                        tasks[tid].get("depends_on", [])
                    ) + list(extra)
                    if known_caps and validate(tasks, known_caps):
                        tasks[tid]["depends_on"] = [
                            d for d in tasks[tid]["depends_on"] if d not in extra
                        ]
                        state[tid] = "failed"
                    else:
                        state[tid] = "pending"
                else:
                    state[tid] = "done" if result.get("status") == "ok" else "failed"

    return state
