#!/usr/bin/env python3
"""Build a verifiable CoAgentOS Studio release archive.

Excludes VCS state, virtualenvs, caches, model weights, logs, and local
secret/config files; a secret-scan gate aborts packaging if any forbidden path
or key pattern slips in. Emits `RELEASE_MANIFEST.json` plus `<zipname>.sha256`
for tamper-evident distribution.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SYSDOCTOR_PYPROJECT = REPO_ROOT / "sysdoctor" / "pyproject.toml"
CATALOG_PATH = REPO_ROOT / "scripts" / "model_catalog.json"

# Directories excluded at any depth inside the repository.
EXCLUDED_DIR_NAMES = frozenset(
    {
        ".git",
        ".coagent",
        ".venv",
        "venv",
        "dist",
        "__pycache__",
        ".pytest_cache",
        ".hypothesis",
        "node_modules",
        ".coagent-models",
        ".aios-root",
        ".mem0",
    }
)
EXCLUDED_DIR_GLOBS = ("*.egg-info", ".Trash-*")
EXCLUDED_TOP_DIRS = frozenset({"proc", "root"})
# Relative POSIX directory prefixes excluded in both demo and full modes.
EXCLUDED_REL_DIR_PREFIXES = ("sysprobe-rs/target",)

# Extra dev/internal artifacts omitted from lightweight demo archives.
DEMO_EXCLUDED_REL_PATHS = frozenset(
    {
        ".cnb.yml",
        "DEV_NOTES.md",
        "notes.md",
        "docs/research/DEV_NOTES.md",
        "docs/research/notes.md",
        "doc/archive/DEV_NOTES.md",
        "doc/archive/notes.md",
    }
)
DEMO_EXCLUDED_REL_PREFIXES = (
    ".ide",
    ".vscode",
    "runs/m0",
    "runs/offline-demo",
    "runs/sysdoctor-final",
    "runs/sysdoctor-live-single",
)

# File suffixes/names excluded everywhere (keep defense PDF/PPTX, drop temp scratch).
EXCLUDED_FILE_SUFFIXES = (
    ".pyc",
    ".pyo",
    ".pyd",
    ".log",
    ".gguf",
    ".safetensors",
    ".part",
    ".pem",
    ".pfx",
    ".p12",
    ".tmp",
    ".bak",
)
EXCLUDED_EXACT_FILENAMES = frozenset({"id_rsa", "id_ed25519", ".DS_Store", "Thumbs.db"})
ALLOWED_ENV_EXAMPLES = frozenset({".env.example", ".env.sample", ".env.template"})
FORBIDDEN_EXACT_REL_PATHS = frozenset({"aios/aios/config/config.yaml"})

# High-signal secret patterns checked only on small text configuration files.
_SECRET_CONTENT_PATTERNS = (
    (
        "private_key",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    ),
    ("github_token", re.compile(r"\bghp_[A-Za-z0-9]{36}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("openai_like_key", re.compile(r"\bsk-[A-Za-z0-9]{32,}\b")),
)
_CONTENT_SCAN_SUFFIXES = frozenset(
    {
        ".yaml",
        ".yml",
        ".json",
        ".toml",
        ".ini",
        ".cfg",
        ".conf",
        ".env",
        ".sh",
        ".cmd",
        ".ps1",
    }
)

# Studio wheelhouse packages for offline `--mode demo --with-wheelhouse`.
DEMO_WHEELHOUSE_REQS = (
    "pydantic>=2.7.0",
    "requests",
    "PyYAML",
    "fastapi",
    "uvicorn",
    "pytest",
    "pip",
)

# Default zip Unix permissions stored in ZipInfo.external_attr.
_ZIP_MODE_EXEC = 0o100755 << 16
_ZIP_MODE_FILE = 0o100644 << 16
_BUNDLE_SYSPROBE_ARC = "bin/linux-x86_64/sysprobe"
_MANIFEST_ARC = "RELEASE_MANIFEST.json"


def read_project_version(pyproject_path: Path = SYSDOCTOR_PYPROJECT) -> str:
    """Read `[project].version` from `sysdoctor/pyproject.toml` (Python 3.10+ safe)."""
    if not pyproject_path.is_file():
        return "0.1.0"
    raw = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+ stdlib

        data = tomllib.loads(raw)
        ver = str((data.get("project") or {}).get("version") or "").strip()
        if ver:
            return ver
    except ImportError:
        pass
    except Exception:
        pass

    # Fallback regex scoped to the [project] section for Python 3.10.
    in_project = False
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_project = stripped == "[project]"
            continue
        if in_project:
            m = re.match(r'^version\s*=\s*["\']([^"\']+)["\']', stripped)
            if m:
                return m.group(1).strip()
    return "0.1.0"


def _is_env_secret_name(name: str) -> bool:
    """Return True for `.env` and `.env.*`, except explicit safe example templates."""
    lower = name.lower()
    if lower in ALLOWED_ENV_EXAMPLES:
        return False
    return lower == ".env" or lower.startswith(".env.")


def is_forbidden_arcname(arcname: str) -> str | None:
    """Return a rejection reason if `arcname` is a forbidden secret or runtime path."""
    norm = arcname.replace("\\", "/").lstrip("/")
    if not norm:
        return "empty archive path"
    if norm.startswith("../") or "/../" in norm or norm == "..":
        return f"path traversal in archive entry: {norm}"

    parts = norm.split("/")
    lower_parts = [p.lower() for p in parts]
    lower_norm = norm.lower()
    name_lower = lower_parts[-1]

    if lower_norm in FORBIDDEN_EXACT_REL_PATHS:
        return f"forbidden local config file: {norm}"
    if any(
        p
        in {
            ".git",
            ".coagent",
            ".venv",
            "venv",
            "dist",
            "node_modules",
            "__pycache__",
            ".pytest_cache",
        }
        for p in lower_parts[:-1]
    ):
        return f"forbidden excluded directory in path: {norm}"
    if _is_env_secret_name(name_lower):
        return f"forbidden env secret file: {norm}"
    if name_lower in EXCLUDED_EXACT_FILENAMES or any(
        name_lower.endswith(sfx) for sfx in (".pem", ".pfx", ".p12")
    ):
        return f"forbidden key/certificate file: {norm}"
    if any(
        name_lower.endswith(sfx)
        for sfx in (".gguf", ".safetensors", ".part", ".log", ".pyc", ".pyo")
    ):
        return f"forbidden weight/cache/log artifact: {norm}"
    return None


def should_exclude(rel_posix: str, *, mode: str = "demo", is_dir: bool = False) -> bool:
    """Decide whether a repository-relative POSIX path must be excluded from packaging."""
    norm = rel_posix.replace("\\", "/").strip("/")
    if not norm:
        return False
    parts = norm.split("/")
    name = parts[-1]
    name_lower = name.lower()

    if parts[0] in EXCLUDED_TOP_DIRS:
        return True
    for part in parts[:-1] if not is_dir else parts:
        if part in EXCLUDED_DIR_NAMES:
            return True
        if any(fnmatch.fnmatch(part, pat) for pat in EXCLUDED_DIR_GLOBS):
            return True

    for prefix in EXCLUDED_REL_DIR_PREFIXES:
        if norm == prefix or norm.startswith(prefix + "/"):
            return True

    if mode == "demo":
        if norm in DEMO_EXCLUDED_REL_PATHS:
            return True
        for prefix in DEMO_EXCLUDED_REL_PREFIXES:
            if norm == prefix or norm.startswith(prefix + "/"):
                return True

    if is_dir:
        return False

    if norm.lower() in FORBIDDEN_EXACT_REL_PATHS:
        return True
    if _is_env_secret_name(name_lower):
        return True
    if name_lower in EXCLUDED_EXACT_FILENAMES:
        return True
    if any(name_lower.endswith(sfx) for sfx in EXCLUDED_FILE_SUFFIXES):
        return True
    return False


def normalize_shell_lf(data: bytes) -> bytes:
    """Convert CRLF / CR line endings to Unix LF bytes for shell scripts."""
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_metadata(repo_root: Path) -> tuple[str, bool | None]:
    """Read-only git SHA / dirty probe (returns empty string if git unavailable)."""
    if not shutil.which("git") or not (repo_root / ".git").exists():
        return "", None
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        if sha.returncode != 0:
            return "", None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return sha.stdout.strip(), dirty
    except Exception:
        return "", None


def _summarize_model_catalog(catalog_path: Path = CATALOG_PATH) -> dict[str, Any]:
    """Build a compact catalog summary for RELEASE_MANIFEST.json."""
    if not catalog_path.is_file():
        return {"default_model_id": "", "count": 0, "models": []}
    try:
        raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    except Exception:
        return {"default_model_id": "", "count": 0, "models": []}
    models_out = []
    for item in raw.get("models") or []:
        if not isinstance(item, dict):
            continue
        models_out.append(
            {
                "id": item.get("id", ""),
                "served_name": item.get("served_name", ""),
                "quant": item.get("quant", ""),
                "size_gb": item.get("size_gb"),
                "min_vram_gb": item.get("min_vram_gb"),
                "compliance": item.get("compliance", ""),
                "compliance_label": item.get("compliance_label", ""),
                "default": bool(item.get("default", False)),
            }
        )
    return {
        "default_model_id": raw.get("default_model_id", ""),
        "count": len(models_out),
        "models": models_out,
    }


def collect_repo_files(
    repo_root: Path, *, mode: str = "demo"
) -> list[tuple[str, Path]]:
    """Walk `repo_root` and return sorted `(arcname, source_path)` pairs."""
    root = repo_root.resolve()
    entries: list[tuple[str, Path]] = []

    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).resolve().relative_to(root)
        rel_dir_posix = "" if rel_dir == Path(".") else rel_dir.as_posix()

        # Prune excluded directories in-place so os.walk never enters .git/.coagent/dist.
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            cand = f"{rel_dir_posix}/{d}" if rel_dir_posix else d
            if not should_exclude(cand, mode=mode, is_dir=True):
                kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            rel_posix = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
            if should_exclude(rel_posix, mode=mode, is_dir=False):
                continue
            src = Path(dirpath) / fname
            if src.is_symlink() or not src.is_file():
                continue
            entries.append((rel_posix, src))

    entries.sort(key=lambda pair: pair[0])
    return entries


def validate_archive_entries(
    entries: list[tuple[str, Path]], *, scan_content: bool = True
) -> list[str]:
    """Verify no forbidden secret paths or obvious key literals slip into the package."""
    violations: list[str] = []
    seen: set[str] = set()
    for arcname, src in entries:
        if arcname in seen:
            violations.append(f"duplicate archive path: {arcname}")
            continue
        seen.add(arcname)

        reason = is_forbidden_arcname(arcname)
        if reason:
            violations.append(reason)
            continue

        if scan_content and src.is_file():
            suffix = Path(arcname).suffix.lower()
            name_lower = Path(arcname).name.lower()
            if suffix in _CONTENT_SCAN_SUFFIXES or name_lower.startswith(".env"):
                if src.stat().st_size <= 512 * 1024:
                    try:
                        text = src.read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        text = ""
                    for label, pat in _SECRET_CONTENT_PATTERNS:
                        if pat.search(text):
                            violations.append(
                                f"potential secret ({label}) detected in {arcname}"
                            )
                            break
    return violations


def _download_wheelhouse(
    dest_dir: Path, *, mode: str, repo_root: Path
) -> dict[str, Any]:
    """Download Python 3.11 wheels into `dest_dir` for offline installation."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = repo_root / ".coagent" / "cache" / "pip"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PIP_CACHE_DIR"] = str(cache_dir)

    reqs = list(DEMO_WHEELHOUSE_REQS)
    if mode == "full":
        uv = shutil.which("uv")
        if uv and (repo_root / "uv.lock").is_file():
            export_path = dest_dir / "_requirements.txt"
            proc = subprocess.run(
                [
                    uv,
                    "export",
                    "--no-hashes",
                    "--no-emit-project",
                    "--no-dev",
                    "-o",
                    str(export_path),
                ],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and export_path.is_file():
                req_args = ["-r", str(export_path)]
            else:
                req_args = reqs
        else:
            req_args = reqs
    else:
        req_args = reqs

    pip_check = subprocess.run(
        [sys.executable, "-m", "pip", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    if pip_check.returncode != 0:
        raise RuntimeError(
            "Current Python environment has no `pip` module. "
            "Install pip first (e.g. `uv pip install pip` or `python -m ensurepip --upgrade`) "
            "before using --with-wheelhouse."
        )

    cmd = [
        sys.executable,
        "-m",
        "pip",
        "download",
        "--dest",
        str(dest_dir),
        "--python-version",
        "3.11",
        "--only-binary=:all:",
        *req_args,
    ]
    # On non-Linux hosts or when packages lack cross-platform wheels, retry with native ABI.
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        fallback_cmd = [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--dest",
            str(dest_dir),
            *req_args,
        ]
        proc2 = subprocess.run(
            fallback_cmd, env=env, capture_output=True, text=True, check=False
        )
        if proc2.returncode != 0:
            raise RuntimeError(f"pip download failed:\n{proc2.stderr or proc2.stdout}")

    export_tmp = dest_dir / "_requirements.txt"
    if export_tmp.exists():
        export_tmp.unlink()

    wheels = sorted(
        p
        for p in dest_dir.iterdir()
        if p.is_file() and p.suffix in (".whl", ".gz", ".zip")
    )
    if not wheels:
        raise RuntimeError(
            "Wheelhouse download completed but produced zero wheel files."
        )
    return {
        "path": "wheelhouse",
        "wheel_count": len(wheels),
        "python_version": "3.11",
        "wheels": [w.name for w in wheels],
    }


def _make_zip_info(arcname: str, src: Path, *, executable: bool) -> zipfile.ZipInfo:
    """Create a deterministic Unix-flagged ZipInfo entry."""
    mtime = src.stat().st_mtime
    dt = time.gmtime(max(mtime, 315532800.0))  # ZIP epoch floor: 1980-01-01
    info = zipfile.ZipInfo(
        filename=arcname,
        date_time=(dt.tm_year, dt.tm_mon, dt.tm_mday, dt.tm_hour, dt.tm_min, dt.tm_sec),
    )
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3  # Unix so unzip/Python preserve POSIX mode bits
    info.external_attr = _ZIP_MODE_EXEC if executable else _ZIP_MODE_FILE
    return info


def build_release(
    *,
    repo_root: Path = REPO_ROOT,
    out_dir: Path | None = None,
    version: str | None = None,
    mode: str = "demo",
    with_wheelhouse: bool = False,
    sysprobe_bin: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Assemble the release archive, manifest, and sidecar SHA-256 digest."""
    if mode not in ("demo", "full"):
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'demo' or 'full')")

    root = repo_root.resolve()
    ver = (
        version or read_project_version(root / "sysdoctor" / "pyproject.toml")
    ).strip()
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,40}$", ver):
        raise ValueError(f"Invalid version string: {ver!r}")

    target_out = (out_dir if out_dir is not None else (root / "dist")).resolve()
    zip_name = f"CoAgentOS-Studio-{mode}-{ver}.zip"
    zip_path = target_out / zip_name
    sha_path = target_out / f"{zip_name}.sha256"

    entries = collect_repo_files(root, mode=mode)
    violations = validate_archive_entries(entries, scan_content=True)
    if violations:
        msg = "Secret/exclusion gate aborted packaging:\n- " + "\n- ".join(violations)
        raise RuntimeError(msg)

    bundled_sysprobe: dict[str, Any] | None = None
    extra_entries: list[tuple[str, Path, bool]] = []
    if sysprobe_bin is not None:
        sp = sysprobe_bin.resolve()
        if not sp.is_file():
            raise FileNotFoundError(f"--sysprobe-bin not found: {sp}")
        raw_head = sp.read_bytes()[:4]
        is_elf = raw_head == b"\x7fELF"
        bundled_sysprobe = {
            "path": _BUNDLE_SYSPROBE_ARC,
            "source_name": sp.name,
            "size_bytes": sp.stat().st_size,
            "sha256": _sha256_file(sp),
            "is_elf": is_elf,
        }
        extra_entries.append((_BUNDLE_SYSPROBE_ARC, sp, True))

    total_est_bytes = sum(src.stat().st_size for _, src in entries) + (
        bundled_sysprobe["size_bytes"] if bundled_sysprobe else 0
    )
    sh_count = sum(1 for arc, _ in entries if arc.lower().endswith(".sh"))
    git_sha, git_dirty = _git_metadata(root)
    catalog_summary = _summarize_model_catalog(root / "scripts" / "model_catalog.json")

    if dry_run:
        return {
            "dry_run": True,
            "mode": mode,
            "version": ver,
            "zip_path": str(zip_path),
            "sha256_path": str(sha_path),
            "file_count": len(entries) + len(extra_entries),
            "shell_scripts_normalized_lf": sh_count,
            "estimated_bytes": total_est_bytes,
            "secret_scan": "PASS",
            "with_wheelhouse": with_wheelhouse,
            "bundled_sysprobe": bundled_sysprobe,
            "git_sha": git_sha,
            "git_dirty": git_dirty,
            "model_catalog": catalog_summary,
        }

    target_out.mkdir(parents=True, exist_ok=True)
    wheelhouse_info: dict[str, Any] | None = None
    tmp_zip_fd, tmp_zip_str = tempfile.mkstemp(
        prefix=".coagent-pkg-", suffix=".zip", dir=str(target_out)
    )
    os.close(tmp_zip_fd)
    tmp_zip = Path(tmp_zip_str)

    try:
        with tempfile.TemporaryDirectory(prefix="coagent-whl-") as whl_tmp:
            whl_entries: list[tuple[str, Path, bool]] = []
            if with_wheelhouse:
                whl_dir = Path(whl_tmp) / "wheelhouse"
                wheelhouse_info = _download_wheelhouse(
                    whl_dir, mode=mode, repo_root=root
                )
                for wf in sorted(whl_dir.iterdir()):
                    if wf.is_file():
                        whl_entries.append((f"wheelhouse/{wf.name}", wf, False))

            manifest_files: dict[str, dict[str, Any]] = {}
            total_written_bytes = 0

            with zipfile.ZipFile(
                tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
            ) as zf:
                all_items: list[tuple[str, Path, bool]] = (
                    [(arc, src, arc.lower().endswith(".sh")) for arc, src in entries]
                    + extra_entries
                    + whl_entries
                )
                all_items.sort(key=lambda item: item[0])

                for arcname, src, is_exec in all_items:
                    # Re-check forbidden paths right before writing bytes into the zip.
                    reason = is_forbidden_arcname(arcname)
                    if reason:
                        raise RuntimeError(
                            f"Secret gate tripped while writing archive: {reason}"
                        )
                    raw = src.read_bytes()
                    if arcname.lower().endswith(".sh"):
                        raw = normalize_shell_lf(raw)
                    zinfo = _make_zip_info(arcname, src, executable=is_exec)
                    zf.writestr(zinfo, raw)
                    digest = _sha256_bytes(raw)
                    total_written_bytes += len(raw)
                    manifest_files[arcname] = {
                        "sha256": digest,
                        "size_bytes": len(raw),
                        "mode": "0755" if is_exec else "0644",
                    }

                manifest = {
                    "package": "CoAgentOS-Studio",
                    "version": ver,
                    "mode": mode,
                    "git_sha": git_sha,
                    "git_dirty": git_dirty,
                    "built_at_utc": datetime.now(timezone.utc)
                    .isoformat(timespec="seconds")
                    .replace("+00:00", "Z"),
                    "built_on": platform.platform(),
                    "model_catalog": catalog_summary,
                    "bundled_sysprobe": bundled_sysprobe,
                    "wheelhouse": wheelhouse_info,
                    "file_count": len(manifest_files),
                    "total_bytes": total_written_bytes,
                    "files": manifest_files,
                }
                manifest_bytes = (
                    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
                ).encode("utf-8")
                m_info = zipfile.ZipInfo(
                    filename=_MANIFEST_ARC, date_time=time.gmtime()[:6]
                )
                m_info.compress_type = zipfile.ZIP_DEFLATED
                m_info.create_system = 3
                m_info.external_attr = _ZIP_MODE_FILE
                zf.writestr(m_info, manifest_bytes)

        os.replace(tmp_zip, zip_path)
        zip_sha = _sha256_file(zip_path)
        sha_path.write_text(f"{zip_sha}  {zip_name}\n", encoding="utf-8", newline="\n")

        return {
            "dry_run": False,
            "mode": mode,
            "version": ver,
            "zip_path": str(zip_path),
            "zip_bytes": zip_path.stat().st_size,
            "zip_sha256": zip_sha,
            "sha256_path": str(sha_path),
            "file_count": len(manifest_files),
            "total_uncompressed_bytes": total_written_bytes,
            "shell_scripts_normalized_lf": sh_count,
            "secret_scan": "PASS",
            "bundled_sysprobe": bundled_sysprobe,
            "wheelhouse": wheelhouse_info,
            "git_sha": git_sha,
            "model_catalog_count": catalog_summary["count"],
            "default_model_id": catalog_summary["default_model_id"],
        }
    except Exception:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package CoAgentOS Studio into a clean distributable zip archive."
    )
    parser.add_argument(
        "--out-dir", default="dist", help="Output directory (default: dist)"
    )
    parser.add_argument(
        "--version",
        default="",
        help="Override package version (default: sysdoctor/pyproject.toml)",
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "full"],
        default="demo",
        help="Archive profile: demo or full (default: demo)",
    )
    parser.add_argument(
        "--with-wheelhouse",
        action="store_true",
        help="Bundle offline Python 3.11 wheels under wheelhouse/",
    )
    parser.add_argument(
        "--sysprobe-bin",
        default="",
        help="Optional prebuilt Linux x86_64 sysprobe binary to bundle",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate exclusions and print release plan without writing zip",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON result summary")
    args = parser.parse_args(argv)

    try:
        summary = build_release(
            repo_root=REPO_ROOT,
            out_dir=(REPO_ROOT / args.out_dir)
            if not Path(args.out_dir).is_absolute()
            else Path(args.out_dir),
            version=args.version or None,
            mode=args.mode,
            with_wheelhouse=args.with_wheelhouse,
            sysprobe_bin=Path(args.sysprobe_bin) if args.sysprobe_bin else None,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        if args.json:
            print(
                json.dumps(
                    {"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2
                )
            )
        else:
            print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({"ok": True, **summary}, ensure_ascii=False, indent=2))
        return 0

    tag = "DRY-RUN" if summary["dry_run"] else "OK"
    print(f"[{tag}] CoAgentOS-Studio {summary['mode']} v{summary['version']}")
    print(f"  archive:      {summary['zip_path']}")
    print(
        f"  files:        {summary['file_count']} (LF-normalized *.sh: {summary['shell_scripts_normalized_lf']})"
    )
    print(f"  secret scan:  {summary['secret_scan']}")
    if summary.get("bundled_sysprobe"):
        sp = summary["bundled_sysprobe"]
        elf_note = "ELF" if sp["is_elf"] else "WARNING: not ELF header"
        print(
            f"  sysprobe:     {sp['path']} ({sp['size_bytes']} B, sha256={sp['sha256'][:12]}…, {elf_note})"
        )
    if summary["dry_run"]:
        print(
            f"  est. size:    {summary['estimated_bytes'] / (1024**2):.2f} MB uncompressed"
        )
        print(
            f"  wheelhouse:   {'planned' if summary['with_wheelhouse'] else 'skipped'}"
        )
    else:
        print(f"  zip size:     {summary['zip_bytes'] / (1024**2):.2f} MB")
        print(f"  zip sha256:   {summary['zip_sha256']}")
        print(f"  sha256 file:  {summary['sha256_path']}")
        if summary.get("wheelhouse"):
            print(f"  wheelhouse:   {summary['wheelhouse']['wheel_count']} wheels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
