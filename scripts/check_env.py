#!/usr/bin/env python3
"""Cross-platform one-click environment checker for CoAgentOS / SysDoctor."""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
COAGENT_DIR = Path(os.environ.get("COAGENT_DIR") or (REPO_ROOT / ".coagent"))
MODELS_DIR = Path(os.environ.get("COAGENT_MODELS_DIR") or (COAGENT_DIR / "models"))
CATALOG_PATH = Path(__file__).resolve().parent / "model_catalog.json"
ENV_LOCAL = REPO_ROOT / ".env.local"

# 仅读取非敏感配置键，绝不向报告或日志暴露任何 API key / Token 值
_NON_SECRET_ENV_KEYS = {
    "LLM_MODEL",
    "LLM_BASE_URL",
    "CEREBRUM_KERNEL_URL",
    "HIVE_GATEWAY_URL",
    "SYSPROBE_BIN",
    "COAGENT_DIR",
    "COAGENT_MODELS_DIR",
    "MODEL_ID",
}


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        return proc.returncode == 0, out
    except Exception as exc:
        return False, str(exc)


def _read_env_local_safe() -> dict[str, str]:
    """Read only non-secret keys from `.env.local` so credentials never leak into reports."""
    values: dict[str, str] = {}
    if not ENV_LOCAL.exists():
        return values
    for raw in ENV_LOCAL.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        k, v = line.split("=", 1)
        k = k.strip()
        if k not in _NON_SECRET_ENV_KEYS:
            continue
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        values[k] = v
    return values


def _load_catalog() -> dict[str, Any]:
    if not CATALOG_PATH.exists():
        return {"default_model_id": "", "models": []}
    try:
        return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"default_model_id": "", "models": []}


def _check_gpu() -> dict[str, Any]:
    if not shutil.which("nvidia-smi"):
        return {
            "available": False,
            "gpus": [],
            "cuda_version": "",
            "note": "未检测到 NVIDIA GPU（调试与离线回放无需 GPU，真机推理请迁移至 GPU 平台）",
        }
    ok, out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus = []
    if ok and out:
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append(
                    {
                        "name": parts[0],
                        "memory_total_mb": int(float(parts[1])),
                        "memory_free_mb": int(float(parts[2])),
                        "driver": parts[3],
                        "compute_cap": parts[4],
                    }
                )
    cuda_version = ""
    ok_hdr, hdr = _run_cmd(["nvidia-smi"])
    if ok_hdr and hdr:
        # 兼容新驱动（如 621.40）输出 "CUDA UMD Version: 13.5" 与旧驱动 "CUDA Version: 12.x"
        m = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([\d.]+)", hdr, re.IGNORECASE)
        if m:
            cuda_version = m.group(1)
    if not cuda_version and shutil.which("nvcc"):
        ok_nvcc, nvcc_out = _run_cmd(["nvcc", "--version"])
        if ok_nvcc and nvcc_out:
            m = re.search(r"release\s+([\d.]+)", nvcc_out, re.IGNORECASE)
            if m:
                cuda_version = m.group(1)
    return {
        "available": bool(gpus),
        "gpus": gpus,
        "cuda_version": cuda_version,
        "note": f"检测到 {len(gpus)} 张 GPU" if gpus else "nvidia-smi 返回空列表",
    }


def _check_packages() -> dict[str, dict[str, Any]]:
    pkgs = [
        ("pydantic", "pydantic", True),
        ("requests", "requests", True),
        ("pyyaml", "yaml", True),
        ("fastapi", "fastapi", False),
        ("uvicorn", "uvicorn", False),
        ("pytest", "pytest", False),
        ("huggingface_hub", "huggingface_hub", False),
        ("modelscope", "modelscope", False),
        ("vllm", "vllm", False),
    ]
    result = {}
    for label, mod_name, required in pkgs:
        try:
            mod = __import__(mod_name)
            result[label] = {
                "installed": True,
                "version": str(getattr(mod, "__version__", "ok")),
                "required": required,
            }
        except Exception:
            result[label] = {"installed": False, "version": "", "required": required}
    return result


def _scan_models(models_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Scan local model directories and report empty/orphan directories separately."""
    found: list[dict[str, Any]] = []
    orphans: list[str] = []
    search_dirs = [models_dir, REPO_ROOT / ".coagent-models"]

    seen: set[Path] = set()
    for base in search_dirs:
        if not base.exists():
            continue
        for entry in sorted(base.iterdir()):
            if not entry.is_dir() or entry in seen:
                continue
            seen.add(entry)
            cfg = entry / "config.json"
            manifest = entry / ".coagent_manifest.json"
            weights = (
                list(entry.glob("*.safetensors"))
                + list(entry.glob("*.bin"))
                + list(entry.glob("*.gguf"))
            )
            parts = list(entry.rglob("*.part"))
            size_bytes = sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
            if cfg.exists() or manifest.exists() or weights:
                meta: dict[str, Any] = {}
                if manifest.exists():
                    try:
                        meta = json.loads(manifest.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}
                found.append(
                    {
                        "name": entry.name,
                        "path": str(entry),
                        "ready": cfg.exists() and bool(weights) and not parts,
                        "has_config": cfg.exists(),
                        "weight_files": len(weights),
                        "has_part_files": bool(parts),
                        "verified": bool(meta.get("verified", False)),
                        "size_gb": round(size_bytes / (1024**3), 2),
                        "source": meta.get("source", "local"),
                        "repo": meta.get("repo", ""),
                    }
                )
            elif base == models_dir:
                # 仅将默认模型目录下的空目录或纯 .part 残留标记为孤儿目录
                orphans.append(entry.name)
    return found, orphans


def _check_shell_crlf() -> list[str]:
    """Return workspace shell scripts that still contain CRLF line endings."""
    bad: list[str] = []
    for rel_dir in ("scripts", "sysdoctor/profiles"):
        d = REPO_ROOT / rel_dir
        if not d.exists():
            continue
        for sh in sorted(d.glob("*.sh")):
            try:
                if b"\r\n" in sh.read_bytes():
                    bad.append(str(sh.relative_to(REPO_ROOT)).replace("\\", "/"))
            except OSError:
                continue
    return bad


def _check_pip_available(venv_path: Path, coagent_venv: Path) -> tuple[bool, str, str]:
    """Verify `pip` is importable in the active or workspace venv (Cerebrum requires it)."""
    target_py: Path | None = None
    for cand_dir in (venv_path, coagent_venv):
        cand_py = cand_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if cand_py.exists():
            target_py = cand_py
            break

    cur_has_pip = importlib.util.find_spec("pip") is not None
    if target_py is None or target_py.resolve() == Path(sys.executable).resolve():
        if cur_has_pip:
            return True, f"可用 ({sys.executable})", ""
        return (
            False,
            f"缺失 ({sys.executable})：Cerebrum 加载 Agent 依赖 python -m pip",
            f'执行 uv pip install --python "{sys.executable}" pip 或 python scripts/setup_env.py --mode studio',
        )

    ok, out = _run_cmd([str(target_py), "-c", "import pip; print(pip.__version__)"])
    if ok:
        return True, f"pip {out} ({target_py})", ""
    return (
        False,
        f"缺失 ({target_py})：Cerebrum 加载 Agent 依赖 python -m pip",
        f'执行 uv pip install --python "{target_py}" pip 或 python scripts/setup_env.py --mode studio',
    )


def _check_http(url: str, timeout: float = 1.5) -> dict[str, Any]:
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return {"online": 200 <= resp.status < 300, "status": resp.status}
    except urllib.error.HTTPError as exc:
        return {"online": False, "status": exc.code, "error": f"HTTP {exc.code}"}
    except Exception as exc:
        return {"online": False, "status": 0, "error": type(exc).__name__}


def _check_disk(path: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(path)
    return {
        "path": str(path),
        "total_gb": round(usage.total / (1024**3), 1),
        "free_gb": round(usage.free / (1024**3), 1),
        "used_pct": round((usage.used / usage.total) * 100, 1) if usage.total else 0.0,
    }


def _check_ram_gb() -> tuple[float, float]:
    """Return (total_gb, avail_gb) using pure stdlib on Linux and Windows."""
    try:
        if os.name == "nt":

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 1), round(
                    stat.ullAvailPhys / (1024**3), 1
                )
        elif Path("/proc/meminfo").exists():
            total_kb = 0
            avail_kb = 0
            for line in (
                Path("/proc/meminfo")
                .read_text(encoding="utf-8", errors="replace")
                .splitlines()
            ):
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb and avail_kb:
                    break
            return round(total_kb / (1024**2), 1), round(avail_kb / (1024**2), 1)
    except Exception:
        pass
    return 0.0, 0.0


def _detect_linux_distro() -> str:
    """Return pretty distro name from `/etc/os-release` on Linux, else empty string."""
    if os.name == "nt":
        return ""
    os_release = Path("/etc/os-release")
    if not os_release.exists():
        return ""
    try:
        kv: dict[str, str] = {}
        for line in os_release.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if "=" not in line or line.startswith("#"):
                continue
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip().strip('"').strip("'")
        return kv.get("PRETTY_NAME") or kv.get("NAME") or ""
    except Exception:
        return ""


def _check_runtimes() -> dict[str, Any]:
    """Detect local inference engines and build toolchains without heavy imports."""
    ollama_installed = bool(shutil.which("ollama"))
    ollama_online = False
    if ollama_installed:
        ollama_online = bool(
            _check_http("http://127.0.0.1:11434/api/tags", timeout=1.0).get("online")
        )
    llama_server_installed = bool(
        shutil.which("llama-server") or shutil.which("llama-cli")
    )
    cargo_installed = bool(shutil.which("cargo"))
    rustc_version = ""
    if shutil.which("rustc"):
        ok_rc, rc_out = _run_cmd(["rustc", "--version"], timeout=3.0)
        if ok_rc:
            rustc_version = rc_out.splitlines()[0].strip()

    # 仅在当前环境已安装 torch spec 时才起轻量短超时子进程探测，避免冷启动卡顿
    torch_version = ""
    torch_cuda_version = ""
    torch_cuda_available = False
    if importlib.util.find_spec("torch") is not None:
        ok_t, t_out = _run_cmd(
            [
                sys.executable,
                "-c",
                "import json, torch; print(json.dumps({'v': torch.__version__, 'c': torch.version.cuda or '', 'ok': bool(torch.cuda.is_available())}))",
            ],
            timeout=4.0,
        )
        if ok_t and t_out:
            try:
                info = json.loads(t_out.splitlines()[-1])
                torch_version = str(info.get("v") or "")
                torch_cuda_version = str(info.get("c") or "")
                torch_cuda_available = bool(info.get("ok"))
            except Exception:
                pass

    return {
        "ollama_installed": ollama_installed,
        "ollama_online": ollama_online,
        "llama_server_installed": llama_server_installed,
        "cargo_installed": cargo_installed,
        "rustc_version": rustc_version,
        "torch_cuda_available": torch_cuda_available,
        "torch_version": torch_version,
        "torch_cuda_version": torch_cuda_version,
    }


def _match_gpu_preset(gpu: dict[str, Any], catalog: dict[str, Any]) -> tuple[str, str]:
    """Map detected GPU name + VRAM to the best preset id and recommended engine."""
    if not gpu.get("available") or not gpu.get("gpus"):
        return "none", "cloud"
    g0 = gpu["gpus"][0]
    name = str(g0.get("name") or "").lower()
    vram_gb = float(g0.get("memory_total_mb") or 0) / 1024.0
    preset_id = "none"
    if "3050 ti" in name or (0 < vram_gb <= 4.8):
        preset_id = "rtx3050ti_4g"
    elif "3050" in name and vram_gb <= 9.0:
        preset_id = "rtx3050_8g"
    elif "4060 ti" in name:
        preset_id = "rtx4060ti"
    elif "4060" in name and vram_gb <= 9.0:
        preset_id = "rtx4060"
    elif "3060" in name or (9.0 < vram_gb <= 13.5):
        preset_id = "rtx3060"
    elif "t4" in name:
        preset_id = "t4"
    elif "4090" in name:
        preset_id = "rtx4090"
    elif "l4" in name or "a10" in name:
        preset_id = "l4"
    elif "a100" in name or vram_gb >= 32.0:
        preset_id = "a100"
    elif vram_gb >= 20.0:
        preset_id = "rtx4090"
    elif vram_gb >= 14.0:
        preset_id = "t4"
    elif vram_gb >= 6.5:
        preset_id = "rtx4060"
    else:
        preset_id = "rtx3050ti_4g"

    presets = {str(p.get("id")): p for p in (catalog.get("gpu_presets") or [])}
    rec_engine = str((presets.get(preset_id) or {}).get("recommended_engine") or "vllm")
    return preset_id, rec_engine


def _build_auto_fix_actions(
    *,
    pip_ok: bool,
    sysprobe_ok: bool,
    aios_cfg_exists: bool,
    models_ready: bool,
    orphan_dirs: list[str],
    crlf_scripts: list[str],
    recommended_engine: str,
    runtimes: dict[str, Any],
    target_py: str,
) -> list[dict[str, str]]:
    """Return concrete, actionable setup/repair commands for Studio & CLI."""
    actions: list[dict[str, str]] = []
    if not pip_ok:
        actions.append(
            {
                "id": "install_pip",
                "title": "为虚拟环境补装 pip（Cerebrum 必需）",
                "command": f'uv pip install --python "{target_py}" pip',
                "severity": "warn",
            }
        )
    if not aios_cfg_exists:
        actions.append(
            {
                "id": "render_config",
                "title": "生成本地 AIOS 配置文件",
                "command": "python scripts/setup_env.py --render-config",
                "severity": "warn",
            }
        )
    if recommended_engine == "ollama" and not runtimes.get("ollama_installed"):
        actions.append(
            {
                "id": "install_ollama",
                "title": "安装 Ollama（4GB/8GB 笔记本推荐 GGUF + q8_0 KV）",
                "command": "curl -fsSL https://ollama.com/install.sh | sh",
                "severity": "info",
            }
        )
    if not models_ready:
        actions.append(
            {
                "id": "download_model",
                "title": "下载合规默认模型权重（≤8B 或 ≤4B 轻量）",
                "command": "python scripts/download_model.py qwen3-8b-awq --source modelscope",
                "severity": "info",
            }
        )
    if orphan_dirs:
        actions.append(
            {
                "id": "clean_orphans",
                "title": f"清理空/残留模型目录（{len(orphan_dirs)} 个）",
                "command": f"rm -rf {', '.join('.coagent/models/' + d for d in orphan_dirs)}",
                "severity": "info",
            }
        )
    if crlf_scripts:
        actions.append(
            {
                "id": "fix_sh_eol",
                "title": "转换 Shell 脚本为 LF 换行符",
                "command": "python -c \"from pathlib import Path; [p.write_bytes(p.read_bytes().replace(b'\\r\\n', b'\\n')) for p in Path('scripts').glob('*.sh')]\"",
                "severity": "warn",
            }
        )
    if not sysprobe_ok and os.name != "nt":
        actions.append(
            {
                "id": "build_sysprobe",
                "title": "编译 Linux 实时探针 sysprobe-rs",
                "command": "cd sysprobe-rs && cargo build --release --locked",
                "severity": "info",
            }
        )
    return actions


def _build_deploy_recommendation(
    catalog: dict[str, Any],
    selected_entry: dict[str, Any] | None,
    gpu: dict[str, Any],
) -> dict[str, Any]:
    """Recommend local GPU deployment vs ≤4B lightweight local or cloud GPU/API."""
    sel_id = selected_entry.get("id", "") if selected_entry else ""
    min_vram_gb = float((selected_entry or {}).get("min_vram_gb") or 0)
    vram_mb = (
        int(gpu["gpus"][0]["memory_total_mb"])
        if gpu.get("available") and gpu.get("gpus")
        else 0
    )
    vram_gb = vram_mb / 1024.0 if vram_mb > 0 else 0.0

    light_candidates = [
        m["id"]
        for m in (catalog.get("models") or [])
        if m.get("compliance") == "compliant_light"
        and (vram_gb <= 0 or float(m.get("min_vram_gb") or 0) <= vram_gb)
    ]

    if not gpu.get("available"):
        mode = "local_light_or_cloud"
        reason = "未检测到 NVIDIA GPU；建议使用离线回放调试，或切换至云算力 GPU / 云端 OpenAI 兼容 API。"
    elif min_vram_gb > 0 and vram_gb < min_vram_gb:
        mode = "local_light_or_cloud"
        reason = (
            f"当前 GPU 显存约 {vram_gb:.1f} GB，低于 {sel_id} 建议显存 {min_vram_gb:g} GB；"
            "建议本机选用 ≤4B 轻量化量化模型，或改用云 GPU vLLM / 云 API。"
        )
    else:
        mode = "local"
        reason = f"当前 GPU 显存约 {vram_gb:.1f} GB，满足 {sel_id or '所选模型'}（≥{min_vram_gb:g} GB）本地部署要求。"

    return {
        "recommended_mode": mode,
        "vram_mb": vram_mb,
        "vram_gb": round(vram_gb, 1),
        "selected_model_id": sel_id,
        "min_vram_gb": min_vram_gb,
        "local_light_candidates": light_candidates,
        "reason": reason,
    }


def _select_model_entry(
    catalog: dict[str, Any], target_name: str
) -> dict[str, Any] | None:
    models = catalog.get("models") or []
    for m in models:
        if target_name and (
            target_name == m.get("id") or target_name == m.get("served_name")
        ):
            return m
    default_id = catalog.get("default_model_id", "")
    for m in models:
        if m.get("default") or (default_id and m.get("id") == default_id):
            return m
    return models[0] if models else None


def collect_report(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Collect a structured environment diagnostics report.

    Precedence for non-secret settings: `overrides` > `os.environ` > `.env.local` > defaults.
    Secret keys (API keys / tokens) are intentionally never read or returned here.
    """
    ov = overrides or {}
    env_local_vals = _read_env_local_safe()

    def pick(ov_keys: tuple[str, ...], env_key: str, default: str) -> str:
        for ok in ov_keys:
            if ov.get(ok):
                return str(ov[ok]).strip()
        if os.environ.get(env_key):
            return os.environ[env_key].strip()
        if env_local_vals.get(env_key):
            return env_local_vals[env_key].strip()
        return default

    coagent_dir = Path(
        pick(("coagent_dir", "COAGENT_DIR"), "COAGENT_DIR", str(COAGENT_DIR))
    )
    models_dir = Path(
        pick(
            ("models_dir", "COAGENT_MODELS_DIR"),
            "COAGENT_MODELS_DIR",
            str(coagent_dir / "models"),
        )
    )

    py_ver = (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    py_aios_ok = (3, 10) <= sys.version_info[:2] < (3, 12)

    aios_dir = REPO_ROOT / "AIOS"
    cerebrum_dir = REPO_ROOT / "Cerebrum"
    aios_cfg = aios_dir / "aios" / "config" / "config.yaml"
    aios_tpl = REPO_ROOT / "config" / "aios.config.yaml"
    sysprobe_default = str(
        REPO_ROOT
        / "sysprobe-rs"
        / "target"
        / "release"
        / ("sysprobe.exe" if os.name == "nt" else "sysprobe")
    )
    sysprobe_bin = Path(
        pick(("sysprobe_bin", "SYSPROBE_BIN"), "SYSPROBE_BIN", sysprobe_default)
    )
    venv_path = REPO_ROOT / ".venv"
    coagent_venv = coagent_dir / "venv"

    kernel_url = pick(
        ("kernel_url", "CEREBRUM_KERNEL_URL"),
        "CEREBRUM_KERNEL_URL",
        "http://127.0.0.1:8000",
    ).rstrip("/")
    llm_base = pick(
        ("llm_base_url", "LLM_BASE_URL"), "LLM_BASE_URL", "http://127.0.0.1:8091/v1"
    ).rstrip("/")
    hive_url = pick(
        ("hive_url", "HIVE_GATEWAY_URL"), "HIVE_GATEWAY_URL", "http://127.0.0.1:8100"
    ).rstrip("/")
    selected_model_ref = pick(
        ("model_id", "llm_model", "MODEL_ID", "LLM_MODEL"), "LLM_MODEL", ""
    )

    catalog = _load_catalog()
    selected_entry = _select_model_entry(catalog, selected_model_ref)
    packages = _check_packages()
    gpu = _check_gpu()
    disk = _check_disk(REPO_ROOT)
    ram_total_gb, ram_avail_gb = _check_ram_gb()
    linux_distro = _detect_linux_distro()
    runtimes = _check_runtimes()
    matched_gpu_preset, recommended_engine = _match_gpu_preset(gpu, catalog)
    models, orphan_dirs = _scan_models(models_dir)
    pip_ok, pip_detail, pip_hint = _check_pip_available(venv_path, coagent_venv)
    crlf_scripts = _check_shell_crlf()
    auto_fix_actions = _build_auto_fix_actions(
        pip_ok=pip_ok,
        sysprobe_ok=(sysprobe_bin.exists() and False),
        aios_cfg_exists=aios_cfg.exists(),
        models_ready=any(m["ready"] for m in models),
        orphan_dirs=orphan_dirs,
        crlf_scripts=crlf_scripts,
        recommended_engine=recommended_engine,
        runtimes=runtimes,
        target_py=str(
            (venv_path / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
            if (
                venv_path / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            ).exists()
            else (
                (
                    coagent_venv
                    / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                )
                if (
                    coagent_venv
                    / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                ).exists()
                else sys.executable
            )
        ),
    )

    sysprobe_ok = False
    sysprobe_detail = "未编译（Linux 真机实时采集需要；回放模式无需编译）"
    if sysprobe_bin.exists():
        ok_sp, sp_out = _run_cmd([str(sysprobe_bin), "--version"])
        sysprobe_ok = ok_sp
        sysprobe_detail = (
            f"{sysprobe_bin} ({sp_out.splitlines()[0]})"
            if ok_sp and sp_out
            else (
                str(sysprobe_bin)
                if ok_sp
                else f"文件存在但无法执行 ({sysprobe_bin}): {sp_out[:120]}"
            )
        )
    if sysprobe_ok:
        auto_fix_actions = [a for a in auto_fix_actions if a["id"] != "build_sysprobe"]

    if not gpu["available"]:
        vram_status, vram_detail, vram_hint = (
            "SKIP",
            "未检测到 NVIDIA GPU，跳过显存匹配校验",
            "",
        )
    elif selected_entry is None:
        vram_status, vram_detail, vram_hint = (
            "SKIP",
            "模型目录为空，跳过显存匹配校验",
            "",
        )
    else:
        total_vram_gb = gpu["gpus"][0]["memory_total_mb"] / 1024.0
        min_vram_gb = float(selected_entry.get("min_vram_gb") or 0)
        sel_name = selected_entry.get("id", "unknown")
        if min_vram_gb <= 0 or total_vram_gb >= min_vram_gb:
            vram_status = "PASS"
            vram_detail = (
                f"{total_vram_gb:.1f} GB ≥ {sel_name} 建议显存 {min_vram_gb:g} GB"
            )
            vram_hint = ""
        else:
            vram_status = "WARN"
            vram_detail = f"{total_vram_gb:.1f} GB < {sel_name} 建议显存 {min_vram_gb:g} GB（可能 OOM 或频繁换出）"
            vram_hint = "建议切换为 ≤4B/2B/0.8B 轻量化量化模型，或迁移到 ≥16GB 显存 GPU"

    skip_services = bool(ov.get("skip_services", False))
    services = {
        "llm_endpoint": {
            "url": f"{llm_base}/models",
            **(
                {"online": False, "status": 0, "error": "skipped"}
                if skip_services
                else _check_http(f"{llm_base}/models")
            ),
        },
        "aios_kernel": {
            "url": f"{kernel_url}/status",
            **(
                {"online": False, "status": 0, "error": "skipped"}
                if skip_services
                else _check_http(f"{kernel_url}/status")
            ),
        },
        "hive_gateway": {
            "url": f"{hive_url}/metrics",
            **(
                {"online": False, "status": 0, "error": "skipped"}
                if skip_services
                else _check_http(f"{hive_url}/metrics")
            ),
        },
    }

    cache_root = coagent_dir / "cache"
    checks = [
        {
            "id": "python",
            "label": "Python 版本",
            "status": "PASS" if py_aios_ok else "WARN",
            "detail": f"{py_ver}（{'符合 AIOS 3.10/3.11 要求' if py_aios_ok else 'AIOS 建议 3.10/3.11'}）",
            "hint": "" if py_aios_ok else "使用 uv venv --python 3.11 创建隔离环境",
        },
        {
            "id": "uv",
            "label": "uv 包管理器",
            "status": "PASS" if shutil.which("uv") else "WARN",
            "detail": shutil.which("uv") or "未安装（仅影响 uv sync）",
            "hint": ""
            if shutil.which("uv")
            else "pip install uv 或参考 https://docs.astral.sh/uv/",
        },
        {
            "id": "venv",
            "label": "工作区隔离环境",
            "status": "PASS"
            if (venv_path.exists() or coagent_venv.exists())
            else "WARN",
            "detail": str(
                venv_path
                if venv_path.exists()
                else coagent_venv
                if coagent_venv.exists()
                else "未创建"
            ),
            "hint": ""
            if (venv_path.exists() or coagent_venv.exists())
            else "运行 python scripts/setup_env.py --mode studio",
        },
        {
            "id": "pip",
            "label": "虚拟环境 pip 模块",
            "status": "PASS" if pip_ok else "WARN",
            "detail": pip_detail,
            "hint": pip_hint,
        },
        {
            "id": "disk",
            "label": "工作区磁盘空间",
            "status": "PASS"
            if disk["free_gb"] >= 20
            else ("WARN" if disk["free_gb"] >= 5 else "FAIL"),
            "detail": f"可用 {disk['free_gb']} GB / 总计 {disk['total_gb']} GB（建议 ≥20 GB；缓存与模型存放于 .coagent/）",
            "hint": ""
            if disk["free_gb"] >= 20
            else "可用空间低于 20 GB；建议清理磁盘或仅下载 ≤8B/4B 量化模型",
        },
        {
            "id": "gpu",
            "label": "GPU / CUDA 环境",
            "status": "PASS" if gpu["available"] else "SKIP",
            "detail": (
                f"{gpu['gpus'][0]['name']} · {gpu['gpus'][0]['memory_total_mb']} MB"
                + (f" · CUDA {gpu['cuda_version']}" if gpu["cuda_version"] else "")
                if gpu["available"]
                else gpu["note"]
            ),
            "hint": ""
            if gpu["available"]
            else "可在无 GPU 环境使用回放/离线演示模式调试，录制真机性能时切换至 GPU 机器",
        },
        {
            "id": "gpu_vram",
            "label": "显存与目标模型匹配",
            "status": vram_status,
            "detail": vram_detail,
            "hint": vram_hint,
        },
        {
            "id": "sysprobe",
            "label": "Rust 探针 sysprobe",
            "status": "PASS" if sysprobe_ok else "WARN",
            "detail": sysprobe_detail,
            "hint": ""
            if sysprobe_ok
            else "Linux 下执行 cd sysprobe-rs && cargo build --release --locked",
        },
        {
            "id": "shell_eol",
            "label": "Shell 脚本换行符 (LF)",
            "status": "PASS" if not crlf_scripts else "WARN",
            "detail": "所有 *.sh 均为 LF"
            if not crlf_scripts
            else f"检测到 CRLF：{', '.join(crlf_scripts)}",
            "hint": ""
            if not crlf_scripts
            else "在 Linux 运行前请转为 LF 换行符（仓库 .gitattributes 已强制 *.sh text eol=lf）",
        },
        {
            "id": "aios_source",
            "label": "AIOS 内核与 Cerebrum SDK",
            "status": "PASS"
            if (aios_dir.exists() and cerebrum_dir.exists())
            else "FAIL",
            "detail": f"AIOS={'OK' if aios_dir.exists() else '缺失'}, Cerebrum={'OK' if cerebrum_dir.exists() else '缺失'}",
            "hint": "",
        },
        {
            "id": "aios_config",
            "label": "AIOS 配置渲染",
            "status": "PASS" if aios_cfg.exists() else "WARN",
            "detail": str(aios_cfg)
            if aios_cfg.exists()
            else f"未生成（模板 {aios_tpl.name} 就绪）",
            "hint": ""
            if aios_cfg.exists()
            else "在 Studio「模型与设置」一键渲染，或执行 scripts/setup_env.py --render-config",
        },
        {
            "id": "models",
            "label": "本地模型权重",
            "status": "PASS" if any(m["ready"] for m in models) else "WARN",
            "detail": (
                f"已就绪 {sum(1 for m in models if m['ready'])} 个：{', '.join(m['name'] for m in models if m['ready'])}"
                if any(m["ready"] for m in models)
                else f"未下载到本地（目录：{models_dir}）"
            ),
            "hint": ""
            if any(m["ready"] for m in models)
            else "在 Studio「模型与设置」一键从魔搭 ModelScope 或 Hugging Face 下载",
        },
        {
            "id": "orphan_models",
            "label": "模型目录残留检查",
            "status": "PASS" if not orphan_dirs else "WARN",
            "detail": "无空目录或异常残留"
            if not orphan_dirs
            else f"检测到空/残留目录：{', '.join(orphan_dirs)}",
            "hint": ""
            if not orphan_dirs
            else "可安全删除空的残留目录，或重新运行下载器完成校验",
        },
        {
            "id": "core_deps",
            "label": "核心 Python 依赖",
            "status": "PASS"
            if all(packages[k]["installed"] for k in ("pydantic", "requests", "pyyaml"))
            else "FAIL",
            "detail": ", ".join(
                f"{k}={v['version'] or '缺失'}"
                for k, v in packages.items()
                if k
                in ("pydantic", "requests", "pyyaml", "fastapi", "uvicorn", "pytest")
            ),
            "hint": ""
            if all(packages[k]["installed"] for k in ("pydantic", "requests", "pyyaml"))
            else "运行 python scripts/setup_env.py --mode studio",
        },
        {
            "id": "service_llm",
            "label": "LLM 推理端点",
            "status": "PASS" if services["llm_endpoint"]["online"] else "SKIP",
            "detail": (
                f"在线 ({services['llm_endpoint']['url']})"
                if services["llm_endpoint"]["online"]
                else f"离线或未启动 ({services['llm_endpoint']['url']} · {services['llm_endpoint'].get('error', '')})"
            ),
            "hint": ""
            if services["llm_endpoint"]["online"]
            else "离线回放模式无需启动；真机模式请运行 vLLM 服务",
        },
        {
            "id": "service_aios",
            "label": "AIOS 内核服务",
            "status": "PASS" if services["aios_kernel"]["online"] else "SKIP",
            "detail": (
                f"在线 ({services['aios_kernel']['url']})"
                if services["aios_kernel"]["online"]
                else f"离线或未启动 ({services['aios_kernel']['url']} · {services['aios_kernel'].get('error', '')})"
            ),
            "hint": ""
            if services["aios_kernel"]["online"]
            else "离线回放模式无需启动；真机模式请运行 AIOS/runtime/launch.py",
        },
        {
            "id": "service_hive",
            "label": "Hive 集群网关",
            "status": "PASS" if services["hive_gateway"]["online"] else "SKIP",
            "detail": (
                f"在线 ({services['hive_gateway']['url']})"
                if services["hive_gateway"]["online"]
                else f"离线或未启动 ({services['hive_gateway']['url']} · {services['hive_gateway'].get('error', '')})"
            ),
            "hint": ""
            if services["hive_gateway"]["online"]
            else "仅集群多机压测场景需要",
        },
    ]

    return {
        "os": f"{platform.system()} {platform.release()}",
        "linux_distro": linux_distro,
        "machine": platform.machine(),
        "python": py_ver,
        "python_executable": sys.executable,
        "repo_root": str(REPO_ROOT),
        "coagent_dir": str(coagent_dir),
        "cache_root": str(cache_root),
        "models_dir": str(models_dir),
        "env_local_exists": ENV_LOCAL.exists(),
        "has_cargo": bool(shutil.which("cargo")),
        "has_node": bool(shutil.which("node")),
        "ram_total_gb": ram_total_gb,
        "ram_avail_gb": ram_avail_gb,
        "selected_model_id": selected_entry.get("id", "") if selected_entry else "",
        "matched_gpu_preset": matched_gpu_preset,
        "recommended_engine": recommended_engine,
        "runtimes": runtimes,
        "auto_fix_actions": auto_fix_actions,
        "gpu": gpu,
        "disk": disk,
        "packages": packages,
        "models": models,
        "orphan_model_dirs": orphan_dirs,
        "deploy_recommendation": _build_deploy_recommendation(
            catalog, selected_entry, gpu
        ),
        "services": services,
        "checks": checks,
        "summary": {
            "pass": sum(1 for c in checks if c["status"] == "PASS"),
            "warn": sum(1 for c in checks if c["status"] == "WARN"),
            "fail": sum(1 for c in checks if c["status"] == "FAIL"),
            "skip": sum(1 for c in checks if c["status"] == "SKIP"),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="CoAgentOS 一键环境检测")
    parser.add_argument("--json", action="store_true", help="输出结构化 JSON")
    parser.add_argument(
        "--model", default="", help="指定目标模型 ID 或 served_name 用于显存匹配"
    )
    parser.add_argument(
        "--skip-services", action="store_true", help="跳过在线 HTTP 服务探测"
    )
    args = parser.parse_args()

    overrides: dict[str, Any] = {}
    if args.model:
        overrides["model_id"] = args.model
    if args.skip_services:
        overrides["skip_services"] = True

    report = collect_report(overrides=overrides or None)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["summary"]["fail"] == 0 else 1

    print(f"CoAgentOS 环境检测 · {report['os']} ({report['machine']})")
    print(f"仓库根目录: {report['repo_root']}")
    print(f"隔离目录:   {report['coagent_dir']} (所有缓存与模型均不写入系统盘)")
    print("-" * 64)
    for item in report["checks"]:
        print(f"[{item['status']:<4}] {item['label']}: {item['detail']}")
        if item["hint"] and item["status"] in ("WARN", "FAIL"):
            print(f"       ↳ {item['hint']}")
    print("-" * 64)
    s = report["summary"]
    print(f"汇总: PASS={s['pass']} WARN={s['warn']} FAIL={s['fail']} SKIP={s['skip']}")
    return 0 if s["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
