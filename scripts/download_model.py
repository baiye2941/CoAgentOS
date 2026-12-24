#!/usr/bin/env python3
"""One-click resumable model downloader supporting ModelScope and Hugging Face.

Caches and downloads stay inside the repository's `.coagent/` directory
(overridable via `COAGENT_DIR` / `COAGENT_MODELS_DIR`). Downloads use streaming
resumable HTTP with size + SHA-256 integrity checks and atomic manifest commits;
no `huggingface_hub` / `modelscope` SDK dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[1]
COAGENT_DIR = Path(os.environ.get("COAGENT_DIR") or (REPO_ROOT / ".coagent"))
DEFAULT_MODELS_DIR = Path(
    os.environ.get("COAGENT_MODELS_DIR") or (COAGENT_DIR / "models")
)
DEFAULT_CACHE_DIR = COAGENT_DIR / "cache"
CATALOG_PATH = Path(__file__).resolve().parent / "model_catalog.json"

SKIP_SUFFIXES = (".md", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf")
SKIP_NAMES = {".gitattributes", ".gitignore", "README.md", "LICENSE.txt"}
MANIFEST_NAME = ".coagent_manifest.json"

_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RETRY_STATUS_CODES = {429, 502, 503, 504}
_MIN_FREE_HEADROOM_BYTES = 2 * 1024 * 1024 * 1024  # 至少预留 2 GB 磁盘余量
_MAX_RETRIES = 4
_HASH_CHUNK_BYTES = 4 * 1024 * 1024


def _get_coagent_dir() -> Path:
    return Path(os.environ.get("COAGENT_DIR") or COAGENT_DIR)


def _get_models_dir() -> Path:
    return Path(os.environ.get("COAGENT_MODELS_DIR") or (_get_coagent_dir() / "models"))


def _get_cache_dir() -> Path:
    return _get_coagent_dir() / "cache"


def configure_local_caches(cache_root: Path | None = None) -> dict[str, str]:
    """Redirect HF, ModelScope, pip, uv, Triton, vLLM, XDG, and temp caches into the workspace."""
    root = Path(cache_root) if cache_root is not None else _get_cache_dir()
    mapping = {
        "HF_HOME": root / "huggingface",
        "HUGGINGFACE_HUB_CACHE": root / "huggingface" / "hub",
        "MODELSCOPE_CACHE": root / "modelscope",
        "TORCH_HOME": root / "torch",
        "PIP_CACHE_DIR": root / "pip",
        "UV_CACHE_DIR": root / "uv",
        "XDG_CACHE_HOME": root / "xdg",
        "TRITON_CACHE_DIR": root / "triton",
        "VLLM_CACHE_ROOT": root / "vllm",
        "TMPDIR": root / "tmp",
        "TEMP": root / "tmp",
        "TMP": root / "tmp",
    }
    out: dict[str, str] = {}
    for key, path in mapping.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
        out[key] = str(path)
    return out


def load_catalog() -> dict[str, Any]:
    if not CATALOG_PATH.exists():
        return {"default_model_id": "", "models": []}
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def slugify_repo(repo_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "--", repo_id.strip("/"))


def _validate_repo_id(repo_id: str) -> str:
    repo = repo_id.strip()
    if not _REPO_RE.match(repo):
        raise ValueError(f"非法仓库名: {repo_id!r}（仅允许 org/name 形式）")
    org, name = repo.split("/", 1)
    if org in (".", "..") or name in (".", "..") or ".." in org or ".." in name:
        raise ValueError(f"非法仓库名（包含路径遍历片段）: {repo_id!r}")
    return repo


def _validate_remote_relpath(rel_path: str) -> str:
    """Reject traversal, absolute paths, drive letters, backslashes, and control chars."""
    if not rel_path or "\x00" in rel_path or "\\" in rel_path:
        raise ValueError(f"非法远端文件路径: {rel_path!r}")
    if rel_path.startswith("/") or re.match(r"^[A-Za-z]:", rel_path):
        raise ValueError(f"拒绝绝对远端路径: {rel_path!r}")
    p = PurePosixPath(rel_path)
    if p.is_absolute() or any(part in ("..", ".", "") for part in p.parts):
        raise ValueError(f"拒绝越界远端路径: {rel_path!r}")
    return p.as_posix()


def _safe_dest(out_dir: Path, rel_path: str) -> Path:
    root = out_dir.resolve()
    dest = (root / rel_path).resolve()
    if not dest.is_relative_to(root) or dest == root:
        raise ValueError(f"远端路径越界逃逸目标目录: {rel_path!r}")
    return dest


def _normalize_sha256(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    s = value.strip().lower()
    s = s.removeprefix("sha256:")
    return s if _SHA256_RE.match(s) else ""


def _sha256_file(path: Path, cancel_check: Callable[[], bool] | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            if cancel_check and cancel_check():
                raise InterruptedError("校验已取消")
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sleep_cancellable(seconds: float, cancel_check: Callable[[], bool] | None) -> None:
    deadline = time.monotonic() + max(seconds, 0.0)
    while True:
        if cancel_check and cancel_check():
            raise InterruptedError("下载已取消")
        rem = deadline - time.monotonic()
        if rem <= 0:
            return
        time.sleep(min(rem, 0.25))


def _disk_free_for_target(target: Path) -> int:
    """Query free disk space on the nearest existing ancestor without creating `target`."""
    probe = target.resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def resolve_repo(model_or_repo: str, source: str) -> tuple[str, dict[str, Any] | None]:
    """Resolve a catalog model ID / served_name to an explicit repo for the chosen source.

    Never falls back to a BF16 repository or mismatched source repo.
    """
    catalog = load_catalog()
    ref = model_or_repo.strip()
    for item in catalog.get("models") or []:
        if ref == item.get("id") or ref == item.get("served_name"):
            if source == "modelscope":
                repo = (item.get("ms_repo") or "").strip()
                if not repo:
                    raise ValueError(
                        f"模型 {item['id']} 暂无已验证的 ModelScope 量化仓，请切换至 huggingface 或 hf-mirror"
                    )
                return _validate_repo_id(repo), item
            repo = (item.get("hf_repo") or "").strip()
            if not repo:
                raise ValueError(
                    f"模型 {item['id']} 暂无已验证的 Hugging Face 量化仓，请切换至 modelscope"
                )
            return _validate_repo_id(repo), item
    return _validate_repo_id(ref), None


def _emit_fn(jsonl: bool, callback: Callable[[dict[str, Any]], None] | None):
    def emit(event: dict[str, Any]) -> None:
        event.setdefault("ts", time.time())
        if callback is not None:
            callback(event)
        if jsonl:
            print(json.dumps(event, ensure_ascii=False), flush=True)
        else:
            kind = event.get("ev")
            if kind == "progress":
                pct = event.get("pct", 0.0)
                cur = event.get("file", "")
                spd = event.get("speed_mb_s", 0.0)
                done_mb = event.get("downloaded_mb", 0.0)
                total_mb = event.get("total_mb", 0.0)
                print(
                    f"\r[{pct:5.1f}%] {done_mb:.1f}/{total_mb:.1f} MB ({spd:.1f} MB/s) · {cur[:40]:<40}",
                    end="",
                    flush=True,
                )
            elif kind in ("start", "info", "file_done", "done", "error"):
                print(f"\n[{kind.upper()}] {event.get('message', '')}", flush=True)

    return emit


def _should_skip(rel_path: str) -> bool:
    name = PurePosixPath(rel_path).name
    if name in SKIP_NAMES:
        return True
    if any(rel_path.lower().endswith(sfx) for sfx in SKIP_SUFFIXES):
        return True
    return False


def _http_get_json_with_retry(
    url: str,
    headers: dict[str, str],
    timeout: float,
    cancel_check: Callable[[], bool] | None,
) -> Any:
    import requests

    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        if cancel_check and cancel_check():
            raise InterruptedError("下载已取消")
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            if resp.status_code in _RETRY_STATUS_CODES and attempt + 1 < _MAX_RETRIES:
                ra = resp.headers.get("Retry-After", "")
                delay = (
                    min(float(ra), 30.0) if ra.isdigit() else min(2.0**attempt, 16.0)
                )
                _sleep_cancellable(delay, cancel_check)
                continue
            resp.raise_for_status()
            return resp.json()
        except InterruptedError:
            raise
        except (
            requests.exceptions.ReadTimeout,
            requests.exceptions.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
        ) as exc:
            last_exc = exc
            if attempt + 1 >= _MAX_RETRIES:
                raise
            _sleep_cancellable(min(2.0**attempt, 16.0), cancel_check)
    if last_exc:
        raise last_exc
    raise RuntimeError(f"请求失败: {url}")


def _list_hf_files(
    repo_id: str,
    endpoint: str,
    token: str,
    timeout: float = 20.0,
    cancel_check: Callable[[], bool] | None = None,
) -> list[dict[str, Any]]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = f"{endpoint.rstrip('/')}/api/models/{repo_id}/tree/main?recursive=true"
    payload = _http_get_json_with_retry(url, headers, timeout, cancel_check)
    if not isinstance(payload, list):
        raise ValueError("Hugging Face 文件列表返回格式异常")
    files: list[dict[str, Any]] = []
    for item in payload:
        if cancel_check and cancel_check():
            raise InterruptedError("下载已取消")
        item_type = str(item.get("type") or "").lower()
        if item_type == "symlink" or str(item.get("mode") or "") == "120000":
            raise ValueError(f"拒绝仓库内符号链接文件: {item.get('path')!r}")
        if item_type != "file":
            continue
        raw_rel = item.get("path", "")
        if not raw_rel:
            continue
        rel = _validate_remote_relpath(raw_rel)
        if _should_skip(rel):
            continue
        lfs = item.get("lfs") or {}
        size = int(item.get("size") or lfs.get("size") or 0)
        sha256 = _normalize_sha256(lfs.get("oid"))
        dl_url = f"{endpoint.rstrip('/')}/{repo_id}/resolve/main/{quote(rel, safe='/')}"
        files.append({"path": rel, "size": size, "sha256": sha256, "url": dl_url})
    return files


def _list_ms_files(
    repo_id: str,
    token: str,
    timeout: float = 20.0,
    cancel_check: Callable[[], bool] | None = None,
) -> list[dict[str, Any]]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = f"https://www.modelscope.cn/api/v1/models/{repo_id}/repo/files?Recursive=True"
    payload = _http_get_json_with_retry(url, headers, timeout, cancel_check)
    raw_files = (payload.get("Data") or {}).get("Files") or []
    files: list[dict[str, Any]] = []
    for item in raw_files:
        if cancel_check and cancel_check():
            raise InterruptedError("下载已取消")
        item_type = str(item.get("Type") or "").lower()
        if item_type == "symlink" or str(item.get("Mode") or "") == "120000":
            raise ValueError(f"拒绝仓库内符号链接文件: {item.get('Path')!r}")
        if item_type != "blob":
            continue
        raw_rel = item.get("Path", "")
        if not raw_rel:
            continue
        rel = _validate_remote_relpath(raw_rel)
        if _should_skip(rel):
            continue
        size = int(item.get("Size") or 0)
        sha256 = _normalize_sha256(item.get("Sha256"))
        dl_url = f"https://www.modelscope.cn/api/v1/models/{repo_id}/repo?Revision=master&FilePath={quote(rel, safe='')}"
        files.append({"path": rel, "size": size, "sha256": sha256, "url": dl_url})
    return files


def _download_file_resumable(
    url: str,
    dest: Path,
    expected_size: int,
    expected_sha256: str,
    headers: dict[str, str],
    on_progress: Callable[[int, int], None],
    cancel_check: Callable[[], bool] | None = None,
    timeout: float = 60.0,
) -> tuple[int, str]:
    """Download one file with HTTP Range resume, retry backoff, and strict size/SHA-256 checks.

    `on_progress(current_bytes_on_disk, delta_network_bytes)` separates disk
    progress from actual network bytes transferred this session so HTTP 200
    (Range ignored) never double-counts progress or inflates transfer speed.
    """
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not dest.is_symlink():
        st_size = dest.stat().st_size
        if expected_size > 0 and st_size == expected_size:
            actual_sha = _sha256_file(dest, cancel_check)
            if not expected_sha256 or actual_sha == expected_sha256:
                on_progress(expected_size, 0)
                return expected_size, actual_sha
            # 本地旧文件哈希不符，删掉重下
            dest.unlink(missing_ok=True)

    part = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None

    for attempt in range(_MAX_RETRIES):
        if cancel_check and cancel_check():
            raise InterruptedError("下载已取消")

        resume_from = part.stat().st_size if part.exists() else 0
        if expected_size > 0 and resume_from > expected_size:
            part.unlink(missing_ok=True)
            resume_from = 0

        req_headers = dict(headers)
        if resume_from > 0:
            req_headers["Range"] = f"bytes={resume_from}-"

        on_progress(resume_from, 0)
        try:
            with requests.get(
                url,
                headers=req_headers,
                stream=True,
                timeout=timeout,
                allow_redirects=True,
            ) as resp:
                if (
                    resp.status_code == 416
                    and expected_size > 0
                    and resume_from == expected_size
                ):
                    downloaded = resume_from
                else:
                    if (
                        resp.status_code in _RETRY_STATUS_CODES
                        and attempt + 1 < _MAX_RETRIES
                    ):
                        ra = resp.headers.get("Retry-After", "")
                        delay = (
                            min(float(ra), 30.0)
                            if ra.isdigit()
                            else min(2.0**attempt, 16.0)
                        )
                        _sleep_cancellable(delay, cancel_check)
                        continue
                    resp.raise_for_status()
                    if resp.status_code == 200 and resume_from > 0:
                        # 服务端忽略 Range 返回完整 200：重置当前文件进度，避免双倍计数
                        resume_from = 0
                        on_progress(0, 0)
                    downloaded = resume_from
                    mode = "ab" if resume_from > 0 and resp.status_code == 206 else "wb"
                    with open(part, mode) as fh:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if cancel_check and cancel_check():
                                raise InterruptedError("下载已取消")
                            if not chunk:
                                continue
                            fh.write(chunk)
                            downloaded += len(chunk)
                            on_progress(downloaded, len(chunk))
        except InterruptedError:
            raise
        except (
            requests.exceptions.ReadTimeout,
            requests.exceptions.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
        ) as exc:
            last_exc = exc
            if attempt + 1 >= _MAX_RETRIES:
                raise
            _sleep_cancellable(min(2.0**attempt, 16.0), cancel_check)
            continue

        actual_size = part.stat().st_size if part.exists() else 0
        if expected_size > 0 and actual_size != expected_size:
            err = ValueError(
                f"文件长度不匹配 ({dest.name}): 实得 {actual_size} 字节，期望 {expected_size} 字节"
            )
            if actual_size > expected_size:
                part.unlink(missing_ok=True)
            last_exc = err
            if attempt + 1 < _MAX_RETRIES:
                _sleep_cancellable(min(2.0**attempt, 16.0), cancel_check)
                continue
            raise err

        actual_sha = _sha256_file(part, cancel_check)
        if expected_sha256 and actual_sha != expected_sha256:
            part.unlink(missing_ok=True)
            err = ValueError(
                f"SHA-256 校验失败 ({dest.name}): 实得 {actual_sha[:12]}…，期望 {expected_sha256[:12]}…"
            )
            last_exc = err
            if attempt + 1 < _MAX_RETRIES:
                _sleep_cancellable(min(2.0**attempt, 16.0), cancel_check)
                continue
            raise err

        part.replace(dest)
        return actual_size, actual_sha

    if last_exc:
        raise last_exc
    raise RuntimeError(f"下载未完成: {dest.name}")


def _write_manifest_atomic(out_dir: Path, manifest: dict[str, Any]) -> Path:
    dest = out_dir / MANIFEST_NAME
    fd, tmp_name = tempfile.mkstemp(
        prefix=".manifest_", suffix=".tmp", dir=str(out_dir)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def verify_model_dir(
    model_dir: str | Path,
    *,
    check_hashes: bool = True,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Verify completeness and optional SHA-256 integrity of a local model directory."""
    root = Path(model_dir).resolve()
    errors: list[str] = []
    warnings: list[str] = []

    if not root.exists() or not root.is_dir():
        return {
            "ok": False,
            "path": str(root),
            "errors": [f"目录不存在: {root}"],
            "warnings": [],
        }

    part_files = sorted(
        str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*.part")
    )
    if part_files:
        errors.append(f"存在未完成的临时分片文件 (.part): {', '.join(part_files[:5])}")

    cfg_path = root / "config.json"
    if not cfg_path.exists():
        errors.append("缺少 config.json")
    else:
        try:
            json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"config.json 解析失败: {exc}")

    tok_path = root / "tokenizer.json"
    if not tok_path.exists():
        errors.append("缺少 tokenizer.json")
    else:
        try:
            json.loads(tok_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"tokenizer.json 解析失败: {exc}")

    idx_path = root / "model.safetensors.index.json"
    checked_shards = 0
    if idx_path.exists():
        try:
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            weight_map = idx_data.get("weight_map") or {}
            if not isinstance(weight_map, dict) or not weight_map:
                errors.append("model.safetensors.index.json 缺少有效的 weight_map")
            else:
                shards = sorted(set(str(v) for v in weight_map.values()))
                checked_shards = len(shards)
                for shard in shards:
                    try:
                        rel = _validate_remote_relpath(shard)
                        sp = _safe_dest(root, rel)
                    except ValueError as exc:
                        errors.append(str(exc))
                        continue
                    if not sp.exists() or sp.stat().st_size == 0:
                        errors.append(f"缺失或空权重分片: {rel}")
        except Exception as exc:
            errors.append(f"model.safetensors.index.json 解析失败: {exc}")
    else:
        weights = (
            list(root.glob("*.safetensors"))
            + list(root.glob("*.bin"))
            + list(root.glob("*.gguf"))
        )
        non_empty = [w for w in weights if w.stat().st_size > 0]
        checked_shards = len(non_empty)
        if not non_empty:
            errors.append("未找到任何非空权重文件 (*.safetensors / *.bin / *.gguf)")

    manifest_path = root / MANIFEST_NAME
    manifest_checked = 0
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entries = manifest.get("files") or []
            if not isinstance(entries, list) or not entries:
                warnings.append(
                    f"{MANIFEST_NAME} 未包含逐文件 SHA-256 清单（可能为旧版下载产物）"
                )
            else:
                for entry in entries:
                    rel = _validate_remote_relpath(str(entry.get("path") or ""))
                    fp = _safe_dest(root, rel)
                    manifest_checked += 1
                    if not fp.exists():
                        errors.append(f"清单文件缺失: {rel}")
                        continue
                    exp_size = int(entry.get("size") or 0)
                    actual_size = fp.stat().st_size
                    if exp_size > 0 and actual_size != exp_size:
                        errors.append(
                            f"文件长度不匹配 ({rel}): 实得 {actual_size}，期望 {exp_size}"
                        )
                        continue
                    exp_sha = _normalize_sha256(entry.get("sha256"))
                    if check_hashes and exp_sha:
                        actual_sha = _sha256_file(fp, cancel_check)
                        if actual_sha != exp_sha:
                            errors.append(
                                f"SHA-256 不匹配 ({rel}): 实得 {actual_sha[:12]}…，期望 {exp_sha[:12]}…"
                            )
        except InterruptedError:
            return {
                "ok": False,
                "path": str(root),
                "errors": ["校验已取消"],
                "warnings": warnings,
            }
        except Exception as exc:
            errors.append(f"{MANIFEST_NAME} 解析或校验失败: {exc}")
    else:
        warnings.append(f"缺少 {MANIFEST_NAME}，仅执行基础结构检查")

    return {
        "ok": not errors,
        "path": str(root),
        "checked_shards": checked_shards,
        "manifest_files_checked": manifest_checked,
        "hashes_checked": check_hashes,
        "errors": errors,
        "warnings": warnings,
    }


def download_model(
    model_or_repo: str,
    *,
    source: str = "modelscope",
    target_dir: str | Path | None = None,
    token: str = "",
    dry_run: bool = False,
    jsonl: bool = False,
    callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Download a model repository using resumable streaming HTTP into `.coagent/models/`."""
    configure_local_caches()
    emit = _emit_fn(jsonl, callback)

    try:
        repo_id, meta = resolve_repo(model_or_repo, source)
    except Exception as exc:
        msg = str(exc)
        emit({"ev": "error", "message": msg})
        return {"status": "error", "error": msg, "source": source}

    out_dir = (
        Path(target_dir) if target_dir else (_get_models_dir() / slugify_repo(repo_id))
    )
    endpoint = {
        "huggingface": "https://huggingface.co",
        "hf-mirror": "https://hf-mirror.com",
        "modelscope": "https://www.modelscope.cn",
    }.get(source, "https://www.modelscope.cn")

    emit(
        {
            "ev": "start",
            "repo": repo_id,
            "source": source,
            "target": str(out_dir),
            "message": f"解析 {source}: {repo_id}",
        }
    )

    # 先拉取并校验文件清单与磁盘空间，全部通过后才创建 out_dir，避免产生空孤儿目录
    try:
        if source == "modelscope":
            files = _list_ms_files(repo_id, token, cancel_check=cancel_check)
        else:
            files = _list_hf_files(repo_id, endpoint, token, cancel_check=cancel_check)
    except InterruptedError:
        msg = "获取文件列表时已取消"
        emit({"ev": "error", "message": msg})
        return {"status": "cancelled", "error": msg, "repo": repo_id, "source": source}
    except Exception as exc:
        msg = f"获取文件列表失败 ({source}/{repo_id}): {exc}"
        emit({"ev": "error", "message": msg})
        return {"status": "error", "error": msg, "repo": repo_id, "source": source}

    if not files:
        msg = f"仓库 {repo_id} 未找到可下载的模型文件"
        emit({"ev": "error", "message": msg})
        return {"status": "error", "error": msg, "repo": repo_id, "source": source}

    total_bytes = sum(f["size"] for f in files)
    free_bytes = _disk_free_for_target(out_dir)
    required_bytes = total_bytes + _MIN_FREE_HEADROOM_BYTES
    if free_bytes < required_bytes:
        msg = (
            f"磁盘空间不足：模型约 {total_bytes / 1024**3:.1f} GB（另需 ≥2.0 GB 预留余量），"
            f"当前可用 {free_bytes / 1024**3:.1f} GB"
        )
        emit({"ev": "error", "message": msg})
        return {"status": "error", "error": msg, "repo": repo_id, "source": source}

    if dry_run:
        summary = {
            "status": "dry_run",
            "repo": repo_id,
            "source": source,
            "target": str(out_dir),
            "file_count": len(files),
            "total_gb": round(total_bytes / (1024**3), 2),
            "files": [
                {
                    "path": f["path"],
                    "size_mb": round(f["size"] / 1024**2, 2),
                    "has_sha256": bool(f["sha256"]),
                }
                for f in files
            ],
        }
        emit(
            {
                "ev": "done",
                **summary,
                "message": f"预检完成：{len(files)} 个文件，共 {summary['total_gb']} GB",
            }
        )
        return summary

    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    file_done_bytes: dict[str, int] = {f["path"]: 0 for f in files}
    session_wire_bytes = 0
    started = time.monotonic()
    last_emit = 0.0

    def report_progress(
        file_rel: str, current_file_bytes: int, delta_wire: int
    ) -> None:
        nonlocal session_wire_bytes, last_emit
        file_done_bytes[file_rel] = current_file_bytes
        session_wire_bytes += delta_wire
        downloaded_total = sum(file_done_bytes.values())
        now = time.monotonic()
        if now - last_emit >= 0.25 or (
            total_bytes > 0 and downloaded_total >= total_bytes
        ):
            last_emit = now
            elapsed = max(now - started, 0.05)
            speed_mb_s = (session_wire_bytes / (1024**2)) / elapsed
            pct = (downloaded_total / total_bytes * 100.0) if total_bytes else 0.0
            emit(
                {
                    "ev": "progress",
                    "repo": repo_id,
                    "file": file_rel,
                    "downloaded_mb": round(downloaded_total / (1024**2), 2),
                    "total_mb": round(total_bytes / (1024**2), 2),
                    "pct": round(min(pct, 100.0), 1),
                    "speed_mb_s": round(speed_mb_s, 2),
                }
            )

    recorded_files: list[dict[str, Any]] = []
    try:
        for item in files:
            dest = _safe_dest(out_dir, item["path"])
            actual_size, actual_sha = _download_file_resumable(
                item["url"],
                dest,
                item["size"],
                item["sha256"],
                headers,
                lambda cur, delta, p=item["path"]: report_progress(p, cur, delta),
                cancel_check=cancel_check,
            )
            recorded_files.append(
                {
                    "path": item["path"],
                    "size": actual_size,
                    "sha256": actual_sha,
                    "expected_sha256": item["sha256"],
                }
            )
            emit(
                {
                    "ev": "file_done",
                    "file": item["path"],
                    "message": f"完成并校验 {item['path']}",
                }
            )
    except InterruptedError:
        msg = "下载已暂停/取消，再次执行将自动断点续传"
        emit({"ev": "error", "message": msg})
        return {"status": "cancelled", "error": msg, "target": str(out_dir)}
    except Exception as exc:
        msg = f"下载失败: {exc}（再次执行可断点续传）"
        emit({"ev": "error", "message": msg})
        return {"status": "error", "error": msg, "target": str(out_dir)}

    manifest = {
        "repo": repo_id,
        "source": source,
        "model_id": meta["id"] if meta else model_or_repo,
        "served_name": meta["served_name"] if meta else slugify_repo(repo_id),
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "file_count": len(recorded_files),
        "total_bytes": sum(f["size"] for f in recorded_files),
        "verified": False,
        "files": recorded_files,
    }
    _write_manifest_atomic(out_dir, manifest)

    verify_res = verify_model_dir(
        out_dir, check_hashes=False, cancel_check=cancel_check
    )
    if not verify_res["ok"]:
        msg = "完整性校验未通过: " + "; ".join(verify_res["errors"])
        emit({"ev": "error", "message": msg})
        return {
            "status": "error",
            "error": msg,
            "target": str(out_dir),
            "verify": verify_res,
        }

    manifest["verified"] = True
    _write_manifest_atomic(out_dir, manifest)
    result = {
        "status": "done",
        "target": str(out_dir),
        "verify": verify_res,
        **manifest,
    }
    emit({"ev": "done", **result, "message": f"下载并校验完成：{out_dir}"})
    return result


def main() -> int:
    catalog = load_catalog()
    default_id = catalog.get("default_model_id") or "qwen3-8b-awq"

    parser = argparse.ArgumentParser(
        description="CoAgentOS 一键模型下载器（ModelScope / Hugging Face / HF-Mirror）"
    )
    parser.add_argument(
        "model",
        nargs="?",
        default=default_id,
        help="目录 ID 或 HF/MS 仓名（如 Qwen/Qwen3-8B-AWQ）",
    )
    parser.add_argument(
        "--source",
        choices=["modelscope", "huggingface", "hf-mirror"],
        default="modelscope",
        help="下载源，国内默认推荐 modelscope",
    )
    parser.add_argument(
        "--target", default="", help="保存目录（默认 <repo>/.coagent/models/<slug>）"
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN")
        or os.environ.get("MODELSCOPE_API_TOKEN")
        or "",
        help="可选访问令牌",
    )
    parser.add_argument("--list", action="store_true", help="列出预置模型目录")
    parser.add_argument(
        "--dry-run", action="store_true", help="仅检查仓库文件列表与大小，不下载权重"
    )
    parser.add_argument(
        "--verify", default="", help="校验指定本地模型目录完整性与 SHA-256"
    )
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="与 --verify 联用：仅校验结构与大小，跳过重算 SHA-256",
    )
    parser.add_argument(
        "--jsonl", action="store_true", help="输出 JSONL 进度事件（供 Studio 调用）"
    )
    args = parser.parse_args()

    if args.list:
        print(json.dumps(catalog, ensure_ascii=False, indent=2))
        return 0

    if args.verify:
        res = verify_model_dir(args.verify, check_hashes=not args.no_hash)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    res = download_model(
        args.model,
        source=args.source,
        target_dir=args.target or None,
        token=args.token,
        dry_run=args.dry_run,
        jsonl=args.jsonl,
    )
    return 0 if res.get("status") in ("done", "dry_run") else 1


if __name__ == "__main__":
    raise SystemExit(main())
