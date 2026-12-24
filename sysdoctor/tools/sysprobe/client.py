"""sysprobe Rust 探针的 Python 唯一入口（参数白名单、异常吞没、支持回放）。"""

import contextlib
import contextvars
import json
import os
import re
import subprocess
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))

BIN = os.environ.get(
    "SYSPROBE_BIN",
    os.path.join(
        _REPO_ROOT,
        "sysprobe-rs",
        "target",
        "release",
        "sysprobe.exe" if os.name == "nt" else "sysprobe",
    ),
)
# 模块级默认值保留给旧测试直接 monkeypatch；并发作用域应优先走 replay_context()
REPLAY = os.environ.get("SYSPROBE_REPLAY")
_UNSET = object()
_REPLAY_CTX: contextvars.ContextVar[object] = contextvars.ContextVar(
    "sysprobe_replay",
    default=_UNSET,
)
TIMEOUT = float(os.environ.get("SYSPROBE_TIMEOUT", "15"))

SUBS = frozenset({"brief", "resource", "disk", "net", "log", "guard", "record"})
KEYS = frozenset({"target", "since", "cmd", "dir"})
SAFE_ARG = re.compile(r"^[\w./:@-]{1,128}$")


def current_replay() -> str | None:
    """返回当前上下文生效的回放目录（ContextVar 优先，模块级 REPLAY 兜底）。"""
    scoped = _REPLAY_CTX.get()
    if scoped is not _UNSET:
        return scoped  # type: ignore[return-value]
    return REPLAY


@contextlib.contextmanager
def replay_context(replay_dir: str | None) -> Iterator[None]:
    """在当前执行上下文内临时切换回放目录，线程安全且退出自动恢复。"""
    token = _REPLAY_CTX.set(replay_dir)
    try:
        yield
    finally:
        _REPLAY_CTX.reset(token)


def _replay_file(sub: str, target: str | None) -> str:
    """生成与 sysprobe-rs/src/record.rs replay_name() 一致的回放文件名。

    注意：非字母数字/下划线字符统一折叠为 '_'，理论上不同 target（如 'a-b' 与
    'a_b'）可能碰撞；为兼容既有 fixtures 与 record.rs，此处保持一致映射规则。
    """
    replay_dir = current_replay() or ""
    if not target:
        return os.path.join(replay_dir, f"{sub}.json")
    safe_name = re.sub(r"\W", "_", target)
    return os.path.join(replay_dir, f"{sub}@{safe_name}.json")


def probe(sub: str, /, **args) -> dict:
    """执行一次只读探针采集；任何失败统一返回 {'error': ...}，绝不抛异常。

    不抛异常的原因：AIOS 工具管理器在工具抛异常后会将其留在冲突表并永久跳过。
    """
    try:
        if sub not in SUBS:
            return {"error": f"未知子命令 {sub}"}
        unknown = set(args) - KEYS
        if unknown:
            return {"error": f"不支持的参数 {sorted(unknown)}"}

        argv = [BIN, sub]
        for key, value in args.items():
            text = str(value)
            if key != "cmd" and not SAFE_ARG.match(text):
                return {"error": f"参数 {key} 格式不合法"}
            argv.append(f"--{key}={text}")

        # guard 为纯函数、record 为采集写入，均不得从回放目录读取
        replay_dir = current_replay()
        if replay_dir and sub not in {"guard", "record"}:
            path = _replay_file(sub, args.get("target"))
            with open(path, encoding="utf-8") as f:
                return json.load(f)

        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
            check=False,
        )
        if proc.returncode != 0:
            return {"error": (proc.stderr or "sysprobe 执行失败").strip()[:300]}
        return json.loads(proc.stdout)

    except FileNotFoundError:
        return {
            "error": f"找不到 sysprobe 二进制：{BIN}（Linux 下执行 cargo build --release）"
        }
    except json.JSONDecodeError as exc:
        return {"error": f"sysprobe 输出不是合法 JSON：{exc}"}
    except Exception as exc:
        return {"error": str(exc)[:300]}


def brief() -> dict:
    return probe("brief")


def resource(target: str | None = None) -> dict:
    return probe("resource") if target is None else probe("resource", target=target)


def disk(target: str | None = None) -> dict:
    return probe("disk") if target is None else probe("disk", target=target)


def net(target: str | None = None) -> dict:
    return probe("net") if target is None else probe("net", target=target)


def log(since: str = "2h", target: str | None = None) -> dict:
    args: dict = {"since": since}
    if target:
        args["target"] = target
    return probe("log", **args)


def record(dir_path: str, since: str = "2h") -> dict:
    """调用 sysprobe record 将当前主机五域快照录制成回放目录。"""
    return probe("record", dir=dir_path, since=since)


def guard(cmd: str) -> dict:
    return probe("guard", cmd=cmd)


_ORIG_GUARD = guard


def _guard_parallel(cmds: list[str]) -> list[dict]:
    """按输入顺序返回去重后的并行单条 guard 结果。"""
    unique_cmds = list(dict.fromkeys(cmds))

    def _safe_one(cmd: str) -> dict:
        try:
            verdict = guard(cmd)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)[:200]}
        return (
            verdict
            if isinstance(verdict, dict)
            else {"error": f"guard 返回非法结果 {type(verdict).__name__}"}
        )

    if len(unique_cmds) == 1:
        verdict_by_cmd = {unique_cmds[0]: _safe_one(unique_cmds[0])}
    else:
        with ThreadPoolExecutor(
            max_workers=min(8, len(unique_cmds)),
            thread_name_prefix="GuardCheck",
        ) as pool:
            verdict_by_cmd = dict(zip(unique_cmds, pool.map(_safe_one, unique_cmds)))
    return [dict(verdict_by_cmd[cmd]) for cmd in cmds]


def guard_batch(cmds: list[str]) -> list[dict]:
    """批量执行命令安全审查；优先单进程 guard --batch，不兼容时回退并行单调用。"""
    if not cmds:
        return []
    # 单测 monkeypatch client.guard 时直接走并行回退，避免绕过测试替身
    if guard is not _ORIG_GUARD:
        return _guard_parallel(cmds)

    try:
        proc = subprocess.run(
            [BIN, "guard", "--batch"],
            input=json.dumps(cmds, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
            check=False,
        )
        if proc.returncode == 0:
            parsed = json.loads(proc.stdout)
            if (
                isinstance(parsed, list)
                and len(parsed) == len(cmds)
                and all(isinstance(item, dict) for item in parsed)
            ):
                return parsed
    except FileNotFoundError:
        err = {
            "error": f"找不到 sysprobe 二进制：{BIN}（Linux 下执行 cargo build --release）"
        }
        return [dict(err) for _ in cmds]
    except Exception:  # noqa: BLE001
        pass

    return _guard_parallel(cmds)


def check(result: dict) -> bool:
    return isinstance(result, dict) and "error" not in result
