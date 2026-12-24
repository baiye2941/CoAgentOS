"""Offline unit and HTTP API tests for Round 5 Studio setup, HF explorer, and benchmark summary routes."""

from __future__ import annotations

import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import requests
import uvicorn

SYSDOCTOR_ROOT = Path(__file__).resolve().parents[1]
if str(SYSDOCTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(SYSDOCTOR_ROOT))

from sysdoctor_core.studio import server as studio


@pytest.fixture
def studio_http(tmp_path, monkeypatch):
    """Spin up an isolated ephemeral 127.0.0.1 uvicorn server with zero shared repo mutations."""
    coagent_dir = tmp_path / ".coagent"
    models_dir = coagent_dir / "models"
    sandbox_dir = coagent_dir / "sandbox"
    sessions_dir = coagent_dir / "sessions"
    runs_dir = coagent_dir / "runs"
    for d in (models_dir, sandbox_dir, sessions_dir, runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(studio, "COAGENT_DIR", coagent_dir)
    monkeypatch.setattr(studio, "MODELS_DIR", models_dir)
    monkeypatch.setattr(studio, "SANDBOX_DIR", sandbox_dir)
    monkeypatch.setattr(studio, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(studio, "STUDIO_RUNS_DIR", runs_dir)
    monkeypatch.delenv("COAGENT_TOKEN", raising=False)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    cfg = uvicorn.Config(studio.app, host="127.0.0.1", port=port, log_level="error")
    uv = uvicorn.Server(cfg)
    th = threading.Thread(target=uv.run, daemon=True)
    th.start()
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            if requests.get(f"{base_url}/api/health", timeout=0.5).status_code == 200:
                break
        except Exception:
            time.sleep(0.05)

    try:
        yield base_url, {"coagent_dir": coagent_dir, "models_dir": models_dir}
    finally:
        uv.should_exit = True
        th.join(timeout=3)


def test_hf_search_and_inspect_routes_and_validation(studio_http, monkeypatch):
    base_url, _ = studio_http

    fake_search = {
        "source": "hf-mirror",
        "query": "qwen3-4b",
        "count": 1,
        "models": [
            {
                "repo_id": "Qwen/Qwen3-4B-GGUF",
                "downloads": 1234,
                "likes": 56,
                "tags": ["gguf"],
                "pipeline_tag": "text-generation",
                "gated": False,
                "quant_hint": "GGUF Q4_K_M",
                "backend_hint": "ollama",
                "url": "https://huggingface.co/Qwen/Qwen3-4B-GGUF",
                "mirror_url": "https://hf-mirror.com/Qwen/Qwen3-4B-GGUF",
            }
        ],
    }
    monkeypatch.setattr(
        studio._hf_hub_mod, "search_hf_models", lambda q, **kw: fake_search
    )
    r_s = requests.get(f"{base_url}/api/hf/search?q=qwen3-4b&source=hf-mirror&limit=5")
    assert r_s.status_code == 200
    assert r_s.json()["count"] == 1
    assert r_s.json()["models"][0]["repo_id"] == "Qwen/Qwen3-4B-GGUF"

    # Reject invalid source and traversal repo_id
    assert (
        requests.get(f"{base_url}/api/hf/search?q=abc&source=evil").status_code == 400
    )
    assert (
        requests.get(f"{base_url}/api/hf/inspect?repo=../../etc/passwd").status_code
        == 400
    )

    # Support both `repo` and `repo_id` query parameters
    captured = {}

    def fake_inspect(repo_id, **kw):
        captured["repo_id"] = repo_id
        captured["vram_gb"] = kw.get("vram_gb")
        return {
            "ok": True,
            "repo_id": repo_id,
            "source": kw.get("source"),
            "fit": "comfortable",
            "recommended_backend": "ollama",
            "size_gb": 2.33,
            "min_vram_gb": 3.5,
            "suggested_flags": ["-ngl 99"],
        }

    monkeypatch.setattr(studio._hf_hub_mod, "inspect_hf_repo", fake_inspect)
    r_i1 = requests.get(f"{base_url}/api/hf/inspect?repo=Qwen/Qwen3-4B-GGUF&vram_gb=4")
    assert r_i1.status_code == 200 and r_i1.json()["fit"] == "comfortable"
    assert captured == {"repo_id": "Qwen/Qwen3-4B-GGUF", "vram_gb": 4.0}

    r_i2 = requests.get(
        f"{base_url}/api/hf/inspect?repo_id=Qwen/Qwen3-4B-GGUF&vram_gb=8"
    )
    assert r_i2.status_code == 200 and captured["vram_gb"] == 8.0


def test_setup_recommend_local_3050_cloud_and_validate(studio_http, monkeypatch):
    base_url, _ = studio_http

    # RTX 3050 Ti 4GB preset recommending Ollama q8_0
    r_3050ti = requests.post(
        f"{base_url}/api/setup/recommend",
        json={
            "mode": "local",
            "gpu_preset": "rtx3050ti_4g",
            "model_id": "qwen3-1.7b-awq",
            "backend": "auto",
        },
    )
    assert r_3050ti.status_code == 200
    d1 = r_3050ti.json()
    assert d1["backend"] == "ollama"
    assert d1["kv_cache"] == "q8_0"
    assert "OLLAMA_KV_CACHE_TYPE=q8_0" in d1["launch_cmd"]
    assert "linux_setup.sh" in d1["setup_cmd"]
    assert "AIOS_SCHEDULER_POLICY=fifo" in d1["env_preview"]

    # Cloud provider recommendation (no API key hardcoded or leaked)
    r_cloud = requests.post(
        f"{base_url}/api/setup/recommend",
        json={"mode": "cloud", "cloud_provider": "dashscope"},
    )
    assert r_cloud.status_code == 200
    dc = r_cloud.json()
    assert dc["mode"] == "cloud" and "dashscope.aliyuncs.com" in dc["env_preview"]
    assert "<YOUR_API_KEY>" in dc["env_preview"]

    # Engine command backward compatibility + ollama / llamacpp / fp8 flags
    r_llama = requests.get(
        f"{base_url}/api/vllm-command?model_id=qwen3-8b-awq&gpu=rtx3050_8g&backend=llamacpp&kv_cache=q8_0"
    )
    assert (
        r_llama.status_code == 200
        and "llama-server" in r_llama.json()["command"]
        and "-ctk q8_0" in r_llama.json()["command"]
    )
    r_fp8 = requests.get(
        f"{base_url}/api/vllm-command?model_id=qwen3-8b-awq&gpu=rtx4090&backend=vllm&kv_cache=fp8"
    )
    assert (
        r_fp8.status_code == 200 and "--kv-cache-dtype fp8" in r_fp8.json()["command"]
    )

    # /api/setup/validate delegates to setup_env.validate_local_config
    monkeypatch.setattr(
        studio._setup_mod,
        "validate_local_config",
        lambda: {
            "overall": "warn",
            "checks": [
                {
                    "id": "cfg",
                    "label": "配置",
                    "status": "WARN",
                    "detail": "missing",
                    "hint": "render",
                }
            ],
            "next_action": "render",
        },
    )
    r_val = requests.post(
        f"{base_url}/api/setup/validate", json={"probe_endpoint": False}
    )
    assert r_val.status_code == 200
    dv = r_val.json()
    assert dv["overall"] in ("ready", "warn", "blocked")
    assert any(c["id"] == "cfg" for c in dv["checks"])


def test_benchmarks_summary_and_arbitrary_hf_download(studio_http, monkeypatch):
    base_url, _ = studio_http

    r_sum = requests.get(f"{base_url}/api/benchmarks/summary")
    assert r_sum.status_code == 200
    s = r_sum.json()
    # Both charts.js flat keys and structured keys must be present
    assert s["serial_parallel"]["source_kind"] == "gpu_archive"
    assert s["serial_parallel"]["live_direct"]["speedup"] > 1.0
    # Verify single_vs_multi derives speedup dynamically from live_bench instead of hardcoded 2.11×
    arch = studio._load_archived_benchmarks()
    svm_rows = (arch.get("single_vs_multi") or {}).get("rows") or []
    par_row = next(r for r in svm_rows if r["name"] == "Multi-Agent Parallel")
    expected_speedup = arch["live_bench"]["speedup"]
    assert f"{expected_speedup:.2f}×" in par_row["status"]
    assert s["context_bench"]["source_kind"] == "offline_microbench"
    assert len(s["context_bench"]["budgets"]) >= 3
    assert s["context_bench"]["shared_prefix"]["lcp_bytes"] > 0
    assert s["guardrail_matrix"]["source_kind"] == "deterministic_matrix"
    assert s["scenario_matrix"]["source_kind"] == "deterministic_matrix"

    # Arbitrary validated org/name HF repo can be submitted to /api/models/download
    seen = {}

    def fake_dl(model_name, **kw):
        seen["model"] = model_name
        seen["source"] = kw.get("source")
        return {"status": "dry_run", "file_count": 3, "total_gb": 2.4}

    monkeypatch.setattr(studio._dl_mod, "download_model", fake_dl)
    r_dl = requests.post(
        f"{base_url}/api/models/download",
        json={"model": "Qwen/Qwen3-4B-GGUF", "source": "hf-mirror", "dry_run": True},
    )
    assert r_dl.status_code == 200
    deadline = time.time() + 3.0
    while (
        studio.STATE.download_state["status"] == "downloading"
        and time.time() < deadline
    ):
        time.sleep(0.05)
    assert seen == {"model": "Qwen/Qwen3-4B-GGUF", "source": "hf-mirror"}
    assert studio.STATE.download_state["status"] == "dry_run"
