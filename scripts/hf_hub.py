#!/usr/bin/env python3
"""Lightweight Hugging Face / HF-Mirror model search and VRAM-fit inspector.

Uses only `requests` and the standard library; never downloads weights.
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any
from urllib.parse import quote

ENDPOINTS: dict[str, str] = {
    "huggingface": "https://huggingface.co",
    "hf-mirror": "https://hf-mirror.com",
}

_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_SAFE_QUERY_RE = re.compile(r"[\x00-\x1f\x7f]")
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf")
_DEFAULT_TIMEOUT = 8.0


def _resolve_endpoint(source: str) -> tuple[str, str]:
    key = (source or "huggingface").strip().lower()
    if key not in ENDPOINTS:
        raise ValueError(f"不支持的源 {source!r}（仅支持 huggingface / hf-mirror）")
    return key, ENDPOINTS[key]


def _validate_repo_id(repo_id: str) -> str:
    repo = (repo_id or "").strip()
    if not _REPO_RE.match(repo):
        raise ValueError(f"非法仓库名: {repo_id!r}（仅允许 org/name 形式）")
    org, name = repo.split("/", 1)
    if org in (".", "..") or name in (".", "..") or ".." in org or ".." in name:
        raise ValueError(f"非法仓库名（包含路径遍历片段）: {repo_id!r}")
    return repo


def _detect_quant_hint(
    repo_id: str, tags: list[str] | None = None, filenames: list[str] | None = None
) -> str:
    """Infer a concise quantization label from repo name, tags, or filenames."""
    blob = " ".join([repo_id, *(tags or []), *(filenames or [])]).lower()
    if "gguf" in blob:
        for q in ("q4_k_m", "q4_k_s", "q4_0", "q5_k_m", "q6_k", "q8_0", "iq4_xs"):
            if q in blob:
                return f"GGUF {q.upper()}"
        return "GGUF"
    if "w4a16" in blob:
        return "W4A16 INT4"
    if "awq" in blob:
        return "AWQ 4-bit"
    if "gptq" in blob:
        return "GPTQ-Int4"
    if "fp8" in blob:
        return "FP8"
    if "bf16" in blob or "bfloat16" in blob:
        return "BF16"
    if "fp16" in blob or "float16" in blob:
        return "FP16"
    if "compressed-tensors" in blob:
        return "compressed-tensors"
    return "BF16/FP16"


def _detect_backend_hint(
    quant_hint: str, tags: list[str] | None = None, repo_id: str = ""
) -> str:
    """Recommend the best serving engine from quantization format and tags."""
    q = quant_hint.lower()
    tag_set = {str(t).lower() for t in (tags or [])}
    if "gguf" in q or "gguf" in tag_set or "gguf" in repo_id.lower():
        return "ollama"
    if any(k in q for k in ("awq", "gptq", "w4a16", "fp8", "compressed-tensors")):
        return "vllm"
    return "vllm"


def _suggest_flags(
    quant_hint: str, backend: str, repo_id: str, config: dict[str, Any] | None = None
) -> list[str]:
    """Produce concise engine flags for a given inspected repo."""
    if backend in ("ollama", "llamacpp"):
        return [
            "-ngl 99",
            "--ctx-size 4096",
            "--cache-type-k q8_0",
            "--cache-type-v q8_0",
        ]
    flags: list[str] = []
    qc = (config or {}).get("quantization_config") or {}
    qm = str(qc.get("quant_method") or "").lower()
    ql = quant_hint.lower()
    if qm == "compressed-tensors" or "w4a16" in ql or "compressed-tensors" in ql:
        flags.append("--quantization compressed-tensors")
    elif qm == "awq" or "awq" in ql:
        flags.append("--quantization awq")
    elif qm == "gptq" or "gptq" in ql:
        flags.append("--quantization gptq")
    archs = [str(a).lower() for a in ((config or {}).get("architectures") or [])]
    if (
        any("conditionalgeneration" in a or "vl" in a for a in archs)
        or "qwen3.5" in repo_id.lower()
    ):
        flags.append("--language-model-only")
    flags.append("--enable-prefix-caching")
    return flags


def _compute_fit(min_vram_gb: float, vram_gb: float) -> str:
    if vram_gb <= 0 or min_vram_gb <= 0:
        return "unknown"
    if vram_gb >= min_vram_gb * 1.15:
        return "comfortable"
    if vram_gb >= min_vram_gb:
        return "tight"
    return "too_large"


def search_hf_models(
    query: str,
    *,
    source: str = "huggingface",
    limit: int = 12,
    pipeline_tag: str = "text-generation",
    token: str = "",
    timeout: float = _DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Search Hugging Face or HF-Mirror models safely with bounded timeout and error handling."""
    import requests

    try:
        src_key, endpoint = _resolve_endpoint(source)
    except ValueError as exc:
        return {
            "source": source,
            "query": query,
            "count": 0,
            "models": [],
            "error": str(exc),
        }

    q = _SAFE_QUERY_RE.sub("", (query or "").strip())[:120]
    if not q:
        return {
            "source": src_key,
            "query": "",
            "count": 0,
            "models": [],
            "error": "搜索关键词不能为空",
        }

    capped_limit = max(1, min(int(limit or 12), 30))
    params: dict[str, Any] = {
        "search": q,
        "limit": capped_limit,
        "sort": "downloads",
        "direction": "-1",
    }
    if pipeline_tag and pipeline_tag.strip():
        params["pipeline_tag"] = pipeline_tag.strip()

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = f"{endpoint}/api/models"

    try:
        resp = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=min(float(timeout), _DEFAULT_TIMEOUT),
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list):
            return {
                "source": src_key,
                "query": q,
                "count": 0,
                "models": [],
                "error": "接口返回格式异常",
            }
    except Exception as exc:
        return {
            "source": src_key,
            "query": q,
            "count": 0,
            "models": [],
            "error": f"查询 {src_key} 失败（可能离线或超时）: {type(exc).__name__}: {exc}",
        }

    models: list[dict[str, Any]] = []
    for item in payload:
        repo_id = str(item.get("id") or item.get("modelId") or "").strip()
        if not _REPO_RE.match(repo_id):
            continue
        tags = [str(t) for t in (item.get("tags") or [])][:20]
        quant_hint = _detect_quant_hint(repo_id, tags)
        backend_hint = _detect_backend_hint(quant_hint, tags, repo_id)
        models.append(
            {
                "repo_id": repo_id,
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "tags": tags,
                "pipeline_tag": str(item.get("pipeline_tag") or ""),
                "gated": bool(item.get("gated", False)),
                "quant_hint": quant_hint,
                "backend_hint": backend_hint,
                "url": f"https://huggingface.co/{repo_id}",
                "mirror_url": f"https://hf-mirror.com/{repo_id}",
            }
        )

    return {"source": src_key, "query": q, "count": len(models), "models": models}


def inspect_hf_repo(
    repo_id: str,
    *,
    source: str = "huggingface",
    vram_gb: float = 0.0,
    token: str = "",
    timeout: float = _DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Inspect a Hugging Face / HF-Mirror repo's weight size, quant format, and VRAM fit."""
    import requests

    try:
        src_key, endpoint = _resolve_endpoint(source)
        repo = _validate_repo_id(repo_id)
    except ValueError as exc:
        return {
            "ok": False,
            "repo_id": repo_id,
            "source": source,
            "error": str(exc),
            "fit": "unknown",
        }

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req_timeout = min(float(timeout), _DEFAULT_TIMEOUT)
    meta: dict[str, Any] = {}
    files: list[dict[str, Any]] = []

    try:
        r_meta = requests.get(
            f"{endpoint}/api/models/{quote(repo, safe='/')}",
            params={"blobs": "true"},
            headers=headers,
            timeout=req_timeout,
        )
        if r_meta.status_code == 200:
            data = r_meta.json()
            if isinstance(data, dict):
                meta = data
                for sib in data.get("siblings") or []:
                    fname = str(sib.get("rfilename") or "")
                    size = int(
                        sib.get("size") or (sib.get("lfs") or {}).get("size") or 0
                    )
                    if fname:
                        files.append({"path": fname, "size": size})
        elif r_meta.status_code in (401, 403):
            return {
                "ok": False,
                "repo_id": repo,
                "source": src_key,
                "gated": True,
                "fit": "unknown",
                "error": f"仓库需要授权访问或为 gated 模型 (HTTP {r_meta.status_code})，请提供有效的 HF_TOKEN",
            }
        elif r_meta.status_code == 404:
            return {
                "ok": False,
                "repo_id": repo,
                "source": src_key,
                "fit": "unknown",
                "error": f"在 {src_key} 未找到仓库 {repo} (HTTP 404)",
            }
        else:
            r_meta.raise_for_status()
    except Exception as exc:
        return {
            "ok": False,
            "repo_id": repo,
            "source": src_key,
            "fit": "unknown",
            "error": f"获取仓库元数据失败: {type(exc).__name__}: {exc}",
        }

    # 若 blobs=true 未返回字节大小，则回退到 tree 递归接口
    if not files or not any(f["size"] > 0 for f in files):
        try:
            r_tree = requests.get(
                f"{endpoint}/api/models/{quote(repo, safe='/')}/tree/main?recursive=true",
                headers=headers,
                timeout=req_timeout,
            )
            if r_tree.status_code == 200 and isinstance(r_tree.json(), list):
                tree_files: list[dict[str, Any]] = []
                for it in r_tree.json():
                    if str(it.get("type") or "").lower() != "file":
                        continue
                    fname = str(it.get("path") or "")
                    size = int(it.get("size") or (it.get("lfs") or {}).get("size") or 0)
                    if fname:
                        tree_files.append({"path": fname, "size": size})
                if tree_files:
                    files = tree_files
        except Exception:
            pass

    weight_files = [f for f in files if f["path"].lower().endswith(_WEIGHT_SUFFIXES)]
    filenames = [f["path"] for f in files]
    gguf_files = [f for f in weight_files if f["path"].lower().endswith(".gguf")]
    # 对包含多个量化档位的 GGUF 仓，估算常见 Q4_K_M 单文件大小而非累加全部档位
    if gguf_files:
        q4 = [f for f in gguf_files if "q4_k_m" in f["path"].lower()]
        if q4:
            weight_bytes = q4[0]["size"]
        else:
            sized = sorted(f["size"] for f in gguf_files if f["size"] > 0)
            weight_bytes = sized[len(sized) // 2] if sized else 0
    else:
        weight_bytes = sum(f["size"] for f in weight_files)

    size_gb = round(weight_bytes / (1024**3), 2) if weight_bytes > 0 else 0.0
    tags = [str(t) for t in (meta.get("tags") or [])]

    # 轻量拉取 config.json（若存在）以识别精确量化方式
    config_json: dict[str, Any] = {}
    if any(f["path"] == "config.json" for f in files) and not gguf_files:
        try:
            r_cfg = requests.get(
                f"{endpoint}/{quote(repo, safe='/')}/resolve/main/config.json",
                headers=headers,
                timeout=min(req_timeout, 5.0),
            )
            if r_cfg.status_code == 200:
                parsed = r_cfg.json()
                if isinstance(parsed, dict):
                    config_json = parsed
        except Exception:
            pass

    qc = config_json.get("quantization_config") or {}
    if qc.get("quant_method") == "compressed-tensors":
        quant_hint = "W4A16/INT4 (compressed-tensors)"
    elif qc.get("quant_method") == "awq":
        quant_hint = "AWQ 4-bit"
    elif qc.get("quant_method") == "gptq":
        quant_hint = "GPTQ-Int4"
    else:
        quant_hint = _detect_quant_hint(repo, tags, filenames)

    recommended_backend = _detect_backend_hint(quant_hint, tags, repo)
    kv_headroom = 1.0 if size_gb < 3.5 else (1.5 if size_gb < 7.0 else 2.5)
    min_vram_gb = round(size_gb * 1.2 + kv_headroom, 1) if size_gb > 0 else 0.0
    fit = _compute_fit(min_vram_gb, float(vram_gb or 0.0))
    if fit == "too_large" and recommended_backend == "vllm":
        recommended_backend = (
            "cloud"
            if float(vram_gb or 0.0) >= 4.0 and min_vram_gb > float(vram_gb) * 1.35
            else "ollama"
        )

    return {
        "ok": True,
        "repo_id": repo,
        "source": src_key,
        "gated": bool(meta.get("gated", False)),
        "quant_hint": quant_hint,
        "backend_hint": _detect_backend_hint(quant_hint, tags, repo),
        "recommended_backend": recommended_backend,
        "files_count": len(files),
        "weight_files_count": len(weight_files),
        "size_gb": size_gb,
        "min_vram_gb": min_vram_gb,
        "target_vram_gb": round(float(vram_gb or 0.0), 1),
        "fit": fit,
        "suggested_flags": _suggest_flags(
            quant_hint, recommended_backend, repo, config_json
        ),
        "url": f"https://huggingface.co/{repo}",
        "mirror_url": f"https://hf-mirror.com/{repo}",
        "multi_gguf_note": "检测到多个 GGUF 文件，已按 Q4_K_M / 中位文件估算显存"
        if len(gguf_files) > 1
        else "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CoAgentOS Hugging Face / HF-Mirror 模型搜索与显存预检"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search", help="搜索模型")
    p_search.add_argument("query", help="搜索关键词")
    p_search.add_argument(
        "--source", choices=["huggingface", "hf-mirror"], default="hf-mirror"
    )
    p_search.add_argument("--limit", type=int, default=12)
    p_search.add_argument("--pipeline-tag", default="text-generation")

    p_inspect = sub.add_parser("inspect", help="预检单个仓库大小与显存匹配")
    p_inspect.add_argument("repo_id", help="org/name 仓库名")
    p_inspect.add_argument(
        "--source", choices=["huggingface", "hf-mirror"], default="hf-mirror"
    )
    p_inspect.add_argument("--vram-gb", type=float, default=0.0)

    args = parser.parse_args()
    if args.cmd == "search":
        res = search_hf_models(
            args.query,
            source=args.source,
            limit=args.limit,
            pipeline_tag=args.pipeline_tag,
        )
    else:
        res = inspect_hf_repo(args.repo_id, source=args.source, vram_gb=args.vram_gb)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok", True) and not res.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
