#!/usr/bin/env python3
"""One-click isolated dependency setup and safe AIOS config renderer.

All caches and virtualenvs are confined to the workspace directory (`.coagent/`
or `.venv/`, overridable via `COAGENT_DIR`) so nothing leaks onto the system
drive (C: on Windows).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COAGENT_DIR = Path(os.environ.get("COAGENT_DIR") or (REPO_ROOT / ".coagent"))
CACHE_DIR = COAGENT_DIR / "cache"
TEMPLATE_PATH = REPO_ROOT / "config" / "aios.config.yaml"
TARGET_CONFIG = REPO_ROOT / "AIOS" / "aios" / "config" / "config.yaml"
ENV_LOCAL = REPO_ROOT / ".env.local"
DEFAULT_MODEL_SERVED = "qwen3-8b"


def local_env() -> dict[str, str]:
    """Return a subprocess environment with all caches and temp dirs under `.coagent/cache/`."""
    env = os.environ.copy()
    for key, rel in (
        ("UV_CACHE_DIR", "uv"),
        ("PIP_CACHE_DIR", "pip"),
        ("HF_HOME", "huggingface"),
        ("MODELSCOPE_CACHE", "modelscope"),
        ("XDG_CACHE_HOME", "xdg"),
        ("TRITON_CACHE_DIR", "triton"),
        ("VLLM_CACHE_ROOT", "vllm"),
        ("TMPDIR", "tmp"),
        ("TEMP", "tmp"),
        ("TMP", "tmp"),
    ):
        d = CACHE_DIR / rel
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    return env


def load_env_local(path: Path | None = None) -> dict[str, str]:
    """Parse `.env.local` key/value pairs without executing shell syntax."""
    target = path or ENV_LOCAL
    values: dict[str, str] = {}
    if not target.exists():
        return values
    for raw in target.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        if k:
            values[k] = v
    return values


def _yaml_quote(value: str) -> str:
    """Encode arbitrary string as a YAML 1.2 safe double-quoted scalar.

    JSON double-quoted strings are strictly valid YAML 1.2 scalars and escape
    quotes, backslashes, control chars, and newlines so values cannot inject keys.
    """
    return json.dumps(str(value), ensure_ascii=False)


def _atomic_write_secret(target: Path, content: str) -> None:
    """Atomically write config file and restrict permissions to 0600 on POSIX."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".aios_cfg_", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        if os.name != "nt":
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, target)
        if os.name != "nt":
            os.chmod(target, 0o600)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def render_aios_config(
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    storage_dir: str | None = None,
) -> Path:
    """Render `config/aios.config.yaml` -> `AIOS/aios/config/config.yaml` safely.

    Uses JSON/YAML-safe double-quoting for substituted values and `root_dir`,
    writes atomically, and enforces `0600` permissions on POSIX.
    """
    env_vals = load_env_local()
    llm_model = (
        model
        or os.environ.get("LLM_MODEL")
        or env_vals.get("LLM_MODEL")
        or DEFAULT_MODEL_SERVED
    )
    llm_base = (
        base_url
        or os.environ.get("LLM_BASE_URL")
        or env_vals.get("LLM_BASE_URL")
        or "http://127.0.0.1:8091/v1"
    )
    llm_key = (
        api_key
        if api_key is not None
        else (
            os.environ.get("LLM_API_KEY") or env_vals.get("LLM_API_KEY") or "sk-local"
        )
    )

    text = TEMPLATE_PATH.read_text(encoding="utf-8")
    replacements = {
        "LLM_MODEL": str(llm_model),
        "LLM_BASE_URL": str(llm_base),
        "LLM_API_KEY": str(llm_key),
    }

    # 先替换带双引号的 "${VAR}"，避免产生双重引号；再兜底替换未加引号的 ${VAR}
    rendered = re.sub(
        r'"\$\{(LLM_MODEL|LLM_BASE_URL|LLM_API_KEY)\}"',
        lambda m: _yaml_quote(replacements[m.group(1)]),
        text,
    )
    rendered = re.sub(
        r"\$\{(LLM_MODEL|LLM_BASE_URL|LLM_API_KEY)\}",
        lambda m: _yaml_quote(replacements[m.group(1)]),
        rendered,
    )

    resolved_root: str | None = None
    if storage_dir:
        resolved_root = str(storage_dir).replace("\\", "/")
    elif os.name == "nt" or not Path("/opt/hf-cache").exists():
        resolved_root = str((COAGENT_DIR / "aios-root").resolve()).replace("\\", "/")

    if resolved_root is not None:
        rendered = re.sub(
            r'root_dir:\s*"/opt/hf-cache/aios-root"',
            lambda _m: f"root_dir: {_yaml_quote(resolved_root)}",
            rendered,
        )

    # 若当前环境安装了 PyYAML，做一次结构化校验防止意外生成非法 YAML
    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(rendered)
        if not isinstance(parsed, dict) or "llms" not in parsed:
            raise ValueError("渲染结果缺少 llms 配置段")
    except ImportError:
        pass

    _atomic_write_secret(TARGET_CONFIG, rendered)
    return TARGET_CONFIG


def _is_windows_apps_stub(path_str: str) -> bool:
    return "windowsapps" in path_str.lower()


def _probe_python_version(cmd: list[str]) -> tuple[tuple[int, int] | None, str]:
    """Return ((major, minor), executable_path) for a candidate Python command."""
    try:
        proc = subprocess.run(
            [
                *cmd,
                "-c",
                "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}|{sys.executable}')",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0 or "|" not in proc.stdout:
            return None, ""
        ver_s, exe = proc.stdout.strip().splitlines()[-1].split("|", 1)
        maj, minor = (int(p) for p in ver_s.split(".", 1))
        if _is_windows_apps_stub(exe):
            return None, ""
        return (maj, minor), exe
    except Exception:
        return None, ""


def _find_python_310_311() -> tuple[list[str] | None, str]:
    """Locate a non-WindowsApps Python 3.10 or 3.11 interpreter (rejecting 3.12+)."""
    candidates: list[list[str]] = []
    if not _is_windows_apps_stub(sys.executable):
        candidates.append([sys.executable])
    if os.name == "nt" and shutil.which("py"):
        candidates.extend([["py", "-3.11"], ["py", "-3.10"]])
    for name in ("python3.11", "python3.10", "python3", "python"):
        found = shutil.which(name)
        if found and not _is_windows_apps_stub(found):
            candidates.append([found])

    seen: set[str] = set()
    for cmd in candidates:
        key = " ".join(cmd)
        if key in seen:
            continue
        seen.add(key)
        ver, exe = _probe_python_version(cmd)
        if ver and (3, 10) <= ver < (3, 12):
            return cmd, f"{ver[0]}.{ver[1]} ({exe})"
    return None, ""


def _ensure_pip_in_venv(py_bin: Path, uv: str | None, env: dict[str, str]) -> None:
    """Guarantee `pip` is importable inside the target venv (required by Cerebrum)."""
    chk = subprocess.run(
        [str(py_bin), "-c", "import pip"], capture_output=True, check=False
    )
    if chk.returncode == 0:
        return
    if uv:
        subprocess.run(
            [uv, "pip", "install", "--python", str(py_bin), "pip"], env=env, check=True
        )
    else:
        subprocess.run(
            [str(py_bin), "-m", "ensurepip", "--upgrade"], env=env, check=True
        )


def _write_coagent_paths_pth(venv_dir: Path) -> None:
    """Expose workspace source dirs (Cerebrum / hive / sysdoctor) inside the isolated venv.

    Computes the real path from `venv_dir` to `REPO_ROOT` (instead of assuming a
    fixed `../..` depth), and encodes non-ASCII characters as ASCII escapes to
    work around the CPython 3.11 GBK site.py bug on Windows with CJK paths.
    """
    if os.name == "nt":
        sp = venv_dir / "Lib" / "site-packages"
    else:
        candidates = sorted((venv_dir / "lib").glob("python*/site-packages"))
        sp = candidates[-1] if candidates else None
    if sp is None or not sp.exists():
        return
    for pth in sp.glob("_editable_impl_*.pth"):
        pth.unlink(missing_ok=True)
    try:
        rel = os.path.relpath(REPO_ROOT, venv_dir)
        base_expr = f"os.path.join(sys.prefix, {rel!r})"
    except ValueError:
        # 跨盘符场景下无法计算相对路径，回退到 ASCII 转义的绝对路径
        base_expr = repr(str(REPO_ROOT.resolve()))
    # .pth 每行在独立的 exec 作用域执行：列表推导不能引用同一行里赋值的局部变量，
    # 因此直接以内联表达式构造路径，避免 `_r` 在推导作用域中不可见。
    root_expr = f"os.path.abspath({base_expr})"
    line = (
        "import os, sys; "
        "sys.path[0:0] = [p for p in ["
        f"os.path.join({root_expr}, d) "
        "for d in ('Cerebrum', 'hive', 'sysdoctor')] "
        "if os.path.isdir(p)]\n"
    )
    (sp / "_coagent_paths.pth").write_bytes(
        line.encode("ascii", errors="backslashreplace")
    )


def install_studio(env: dict[str, str]) -> int:
    """Create/update `.coagent/venv` using Python 3.10/3.11 and install Studio dependencies."""
    uv = shutil.which("uv")
    venv_dir = COAGENT_DIR / "venv"
    py_bin = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    studio_pkgs = [
        "pip",
        "pydantic>=2.7.0",
        "requests",
        "PyYAML",
        "fastapi",
        "uvicorn",
        "pytest",
    ]

    if py_bin.exists():
        ver, exe = _probe_python_version([str(py_bin)])
        if not ver or not ((3, 10) <= ver < (3, 12)):
            print(
                f"[FAIL] 现有虚拟环境 Python 版本不兼容 AIOS（检测到 {ver or '未知'}: {exe or py_bin}）。"
                f"请删除 {venv_dir} 后重新运行，以创建 Python 3.10/3.11 环境。",
                file=sys.stderr,
            )
            return 1
    else:
        py_cmd, py_desc = _find_python_310_311()
        if uv:
            target_py = py_desc.split(" ", 1)[1].strip("()") if py_desc else "3.11"
            try:
                subprocess.run(
                    [uv, "venv", str(venv_dir), "--python", target_py],
                    env=env,
                    check=True,
                )
            except subprocess.CalledProcessError:
                if target_py != "3.10":
                    subprocess.run(
                        [uv, "venv", str(venv_dir), "--python", "3.10"],
                        env=env,
                        check=True,
                    )
                else:
                    raise
        else:
            if not py_cmd:
                print(
                    "[FAIL] 未找到可用的 Python 3.10/3.11 解释器（已拒绝 Python 3.12+ 与 WindowsApps 占位程序）。"
                    "请安装 Python 3.11 或 uv（https://docs.astral.sh/uv/）。",
                    file=sys.stderr,
                )
                return 1
            subprocess.run([*py_cmd, "-m", "venv", str(venv_dir)], env=env, check=True)

        ver, _ = _probe_python_version([str(py_bin)])
        if not ver or not ((3, 10) <= ver < (3, 12)):
            print(
                f"[FAIL] 新建虚拟环境 Python 版本 {ver} 不在 [3.10, 3.12) 范围内。",
                file=sys.stderr,
            )
            return 1

    if uv:
        subprocess.run(
            [uv, "pip", "install", "--python", str(py_bin), *studio_pkgs],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                uv,
                "pip",
                "install",
                "--python",
                str(py_bin),
                "--no-deps",
                "-e",
                "sysdoctor",
                "-e",
                "hive",
            ],
            cwd=REPO_ROOT,
            env=env,
            check=True,
        )
    else:
        _ensure_pip_in_venv(py_bin, None, env)
        subprocess.run(
            [str(py_bin), "-m", "pip", "install", *studio_pkgs], env=env, check=True
        )
        subprocess.run(
            [
                str(py_bin),
                "-m",
                "pip",
                "install",
                "--no-deps",
                "-e",
                "sysdoctor",
                "-e",
                "hive",
            ],
            cwd=REPO_ROOT,
            env=env,
            check=True,
        )

    _ensure_pip_in_venv(py_bin, uv, env)
    _write_coagent_paths_pth(venv_dir)
    print(f"[OK] Studio 隔离环境已就绪: {py_bin}")
    return 0


def install_full(env: dict[str, str]) -> int:
    """Install full AIOS workspace via `uv sync` and build `sysprobe-rs` when Cargo is present."""
    uv = shutil.which("uv")
    if not uv:
        print(
            "[FAIL] full 模式需要 uv，请先安装 uv：https://docs.astral.sh/uv/",
            file=sys.stderr,
        )
        return 1
    subprocess.run([uv, "sync"], cwd=REPO_ROOT, env=env, check=True)
    if shutil.which("cargo"):
        subprocess.run(
            ["cargo", "build", "--release", "--locked"],
            cwd=REPO_ROOT / "sysprobe-rs",
            env=env,
            check=True,
        )
        print("[OK] sysprobe-rs 已编译")
    else:
        print("[WARN] 未检测到 cargo，跳过 sysprobe-rs 编译（离线回放不受影响）")
    return 0


def detect_cuda_wheel_index(cuda_version: str | None) -> str:
    """Map a CUDA version string (e.g. '12.4', '13.5') to a PyTorch wheel index tag."""
    if not cuda_version:
        return "cpu"
    m = re.search(r"(\d+)\.(\d+)", str(cuda_version))
    if not m:
        return "cpu"
    maj, minor = int(m.group(1)), int(m.group(2))
    ver = (maj, minor)
    if ver >= (12, 8):
        return "cu128"
    if ver >= (12, 6):
        return "cu126"
    if ver >= (12, 4):
        return "cu124"
    if ver >= (12, 1):
        return "cu121"
    if ver >= (11, 8):
        return "cu118"
    return "cpu"


def _validate_http_url(url: str) -> bool:
    return bool(re.match(r"^https?://[^\s/]+", (url or "").strip(), re.IGNORECASE))


def validate_local_config(
    config_path: Path | str | None = None,
    env_path: Path | str | None = None,
) -> dict:
    """Validate `.env.local` and `AIOS/aios/config/config.yaml` before launching services.

    Returns `{overall: "ready"|"warn"|"blocked", checks: [...], next_action}`.
    Never returns or logs secret API key values.
    """
    cfg_p = Path(config_path) if config_path else TARGET_CONFIG
    env_p = Path(env_path) if env_path else ENV_LOCAL
    checks: list[dict[str, str]] = []

    env_vals: dict[str, str] = {}
    if not env_p.exists():
        checks.append(
            {
                "id": "env_local",
                "label": ".env.local 环境文件",
                "status": "WARN",
                "detail": f"未找到 {env_p}（可直接使用 config.yaml 或环境变量）",
                "hint": "运行 scripts/setup_env.py --profile local/cloud 或在 Studio 向导中保存",
            }
        )
    else:
        raw_env = env_p.read_bytes()
        has_crlf = b"\r\n" in raw_env
        env_vals = load_env_local(env_p)
        env_status = "WARN" if has_crlf else "PASS"
        env_detail = (
            "检测到 CRLF 换行符（Linux `source .env.local` 可能报错）"
            if has_crlf
            else f"已加载 {len(env_vals)} 个配置键（LF）"
        )
        checks.append(
            {
                "id": "env_local",
                "label": ".env.local 环境文件",
                "status": env_status,
                "detail": env_detail,
                "hint": "建议转为 LF 换行符" if has_crlf else "",
            }
        )
        base_env = env_vals.get("LLM_BASE_URL", "")
        if base_env and not _validate_http_url(base_env):
            checks.append(
                {
                    "id": "env_llm_url",
                    "label": ".env.local LLM_BASE_URL",
                    "status": "FAIL",
                    "detail": f"URL 格式无效: {base_env}",
                    "hint": "应以 http:// 或 https:// 开头",
                }
            )

    if not cfg_p.exists():
        checks.append(
            {
                "id": "aios_config",
                "label": "AIOS config.yaml",
                "status": "FAIL",
                "detail": f"未生成 {cfg_p}",
                "hint": "运行 python scripts/setup_env.py --render-config",
            }
        )
    else:
        try:
            import yaml  # type: ignore

            parsed = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
        except Exception as exc:
            parsed = None
            checks.append(
                {
                    "id": "aios_config",
                    "label": "AIOS config.yaml",
                    "status": "FAIL",
                    "detail": f"YAML 解析失败: {exc}",
                    "hint": "重新运行 python scripts/setup_env.py --render-config",
                }
            )
        if parsed is not None:
            models = (
                ((parsed.get("llms") or {}).get("models") or [])
                if isinstance(parsed, dict)
                else []
            )
            has_core_sections = (
                isinstance(parsed, dict)
                and bool(models)
                and "storage" in parsed
                and "server" in parsed
            )
            checks.append(
                {
                    "id": "aios_config",
                    "label": "AIOS config.yaml",
                    "status": "PASS" if has_core_sections else "FAIL",
                    "detail": "YAML 结构有效（llms/storage/server 齐全）"
                    if has_core_sections
                    else "缺少 llms.models / storage / server 必填段",
                    "hint": ""
                    if has_core_sections
                    else "重新运行 python scripts/setup_env.py --render-config",
                }
            )
            if models and isinstance(models[0], dict):
                hostname = str(models[0].get("hostname") or "")
                model_name = str(models[0].get("name") or "")
                if "${" in hostname or "${" in model_name:
                    checks.append(
                        {
                            "id": "unresolved_placeholders",
                            "label": "配置模板占位符",
                            "status": "FAIL",
                            "detail": "存在未替换的 ${...} 占位符",
                            "hint": "运行 python scripts/setup_env.py --render-config 完成渲染",
                        }
                    )
                elif not _validate_http_url(hostname):
                    checks.append(
                        {
                            "id": "config_llm_url",
                            "label": "config.yaml LLM 端点",
                            "status": "FAIL",
                            "detail": f"端点 URL 无效: {hostname}",
                            "hint": "填入合法的 http(s)://... 地址",
                        }
                    )
                else:
                    checks.append(
                        {
                            "id": "config_llm_url",
                            "label": "config.yaml LLM 端点",
                            "status": "PASS",
                            "detail": f"端点={hostname} · 模型={model_name}",
                            "hint": "",
                        }
                    )
            root_dir_s = (
                str(((parsed.get("storage") or {}).get("root_dir")) or "").strip()
                if isinstance(parsed, dict)
                else ""
            )
            if root_dir_s:
                rd = Path(root_dir_s)
                probe = rd
                while not probe.exists() and probe != probe.parent:
                    probe = probe.parent
                writable = os.access(probe, os.W_OK)
                checks.append(
                    {
                        "id": "storage_root",
                        "label": "AIOS 存储目录可写性",
                        "status": "PASS" if writable else "WARN",
                        "detail": f"{root_dir_s}（{'可写' if writable else '不可写或权限不足'}）",
                        "hint": ""
                        if writable
                        else "重新渲染并将 storage.root_dir 指向工作区 .coagent/aios-root",
                    }
                )

    has_fail = any(c["status"] == "FAIL" for c in checks)
    has_warn = any(c["status"] == "WARN" for c in checks)
    overall = "blocked" if has_fail else ("warn" if has_warn else "ready")
    first_issue = next((c for c in checks if c["status"] == "FAIL"), None) or next(
        (c for c in checks if c["status"] == "WARN"), None
    )
    next_action = (
        first_issue.get("hint", "")
        if first_issue
        else "配置已就绪，可启动服务或执行端到端验证"
    )
    return {"overall": overall, "checks": checks, "next_action": next_action}


def _detect_cuda_version_quick() -> str:
    if not shutil.which("nvidia-smi"):
        return ""
    try:
        proc = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
        )
        m = re.search(
            r"CUDA(?:\s+UMD)?\s+Version:\s*([\d.]+)", proc.stdout or "", re.IGNORECASE
        )
        return m.group(1) if m else ""
    except Exception:
        return ""


def _write_env_local(values: dict[str, str], path: Path | None = None) -> Path:
    target = path or ENV_LOCAL
    lines = []
    for k, v in values.items():
        clean_v = str(v).replace("\r", "").replace("\n", "")
        lines.append(f"{k}={clean_v}")
    _atomic_write_secret(target, "\n".join(lines) + "\n")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CoAgentOS 一键依赖配置与 AIOS 模板渲染"
    )
    parser.add_argument(
        "--mode",
        choices=["studio", "full"],
        default="studio",
        help="studio=轻量调试/UI，full=完整 AIOS 环境",
    )
    parser.add_argument(
        "--profile",
        choices=["local", "cloud"],
        default="",
        help="快速写入 local 或 cloud 预设参数",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "vllm", "ollama", "llamacpp", "none"],
        default="auto",
        help="本地推理引擎预设",
    )
    parser.add_argument(
        "--render-config", action="store_true", help="渲染 AIOS/aios/config/config.yaml"
    )
    parser.add_argument(
        "--render-only", action="store_true", help="仅渲染 config.yaml（不安装依赖）"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="校验 .env.local 与 AIOS config.yaml 并输出 JSON",
    )
    parser.add_argument(
        "--verify-cuda",
        action="store_true",
        help="输出检测到的 CUDA 版本与对应 PyTorch wheel 索引",
    )
    parser.add_argument("--model", default="", help="覆盖 LLM_MODEL")
    parser.add_argument("--base-url", default="", help="覆盖 LLM_BASE_URL")
    parser.add_argument("--api-key", default=None, help="覆盖 LLM_API_KEY")
    parser.add_argument("--storage-dir", default="", help="覆盖 AIOS 存储目录")
    args = parser.parse_args()

    if args.verify_cuda:
        cuda_ver = _detect_cuda_version_quick()
        wheel = detect_cuda_wheel_index(cuda_ver)
        print(
            json.dumps(
                {"cuda_version": cuda_ver, "wheel_index": wheel}, ensure_ascii=False
            )
        )
        return 0

    if args.validate:
        res = validate_local_config()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["overall"] != "blocked" else 1

    resolved_model = args.model or None
    resolved_base = args.base_url or None
    if args.profile == "local":
        if not resolved_base:
            if args.backend in ("ollama",):
                resolved_base = "http://127.0.0.1:11434/v1"
            elif args.backend in ("llamacpp",):
                resolved_base = "http://127.0.0.1:8080/v1"
            else:
                resolved_base = "http://127.0.0.1:8091/v1"
        if not resolved_model:
            resolved_model = (
                "qwen3:4b" if args.backend == "ollama" else DEFAULT_MODEL_SERVED
            )
    elif args.profile == "cloud":
        if not resolved_base:
            resolved_base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        if not resolved_model:
            resolved_model = "qwen3-8b"

    env = local_env()
    if args.render_config or args.render_only:
        out = render_aios_config(
            model=resolved_model,
            base_url=resolved_base,
            api_key=args.api_key,
            storage_dir=args.storage_dir or None,
        )
        print(f"[OK] 已渲染 AIOS 配置: {out}")
        return 0

    code = install_studio(env) if args.mode == "studio" else install_full(env)
    if code == 0 and (args.profile or not TARGET_CONFIG.exists()):
        out = render_aios_config(
            model=resolved_model,
            base_url=resolved_base,
            api_key=args.api_key,
            storage_dir=args.storage_dir or None,
        )
        print(f"[OK] 已生成默认 AIOS 配置: {out}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
