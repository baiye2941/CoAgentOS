"""Repo scripts, model catalog compliance, packaging, and shell EOL unit tests."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import zipfile
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script(name: str, filename: str):
    """Load a script module directly from `scripts/` without installing it."""
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_model_catalog_schema_and_compliance():
    """Verify catalog ids, served names, compliance labels, and quantized repo integrity."""
    catalog_path = SCRIPTS_DIR / "model_catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    models = catalog["models"]
    assert len(models) >= 6

    ids = [m["id"] for m in models]
    served = [m["served_name"] for m in models]
    assert len(ids) == len(set(ids)), "model id 必须唯一"
    assert len(served) == len(set(served)), "served_name 必须无歧义且唯一"

    valid_compliance = {"compliant_8b", "compliant_light", "upgrade_9b"}
    for m in models:
        assert m["compliance"] in valid_compliance, f"非法 compliance: {m}"
        assert m.get("compliance_label"), f"缺少 compliance_label: {m['id']}"
        assert float(m.get("size_gb", 0)) > 0
        assert float(m.get("min_vram_gb", 0)) > 0

    default_id = catalog.get("default_model_id")
    defaults = [m for m in models if m.get("default")]
    assert default_id == "qwen3-8b-awq"
    assert len(defaults) == 1 and defaults[0]["id"] == default_id
    assert defaults[0]["compliance"] == "compliant_8b"

    by_id = {m["id"]: m for m in models}
    m_4b = by_id["qwen3.5-4b-w4a16"]
    assert m_4b.get("ms_repo") != "Qwen/Qwen3.5-4B", "量化 4B 不得指向 BF16 仓库"
    assert "--language-model-only" in (m_4b.get("vllm_flags") or [])

    m_9b_w4 = by_id["qwen3.5-9b-w4a16"]
    assert not m_9b_w4.get("ms_fallback_repo"), "不得存在 BF16 ms_fallback_repo"
    assert "0.35.0" not in json.dumps(m_9b_w4, ensure_ascii=False)
    assert m_9b_w4["compliance"] == "upgrade_9b"

    m_9b_awq = by_id["qwen3.5-9b-awq"]
    assert "--language-model-only" in (m_9b_awq.get("vllm_flags") or [])
    assert "--language-model-only" in (m_9b_awq.get("hf_flags") or [])
    assert "--language-model-only" in (m_9b_awq.get("ms_flags") or [])
    assert m_9b_awq["hf_flags"] != m_9b_awq["ms_flags"], (
        "HF/MS 不同量化格式不得混用同一 flag"
    )

    # Round 3: 4 verified 7B/8B multi-family entries + role_tag + gpu_presets + cloud_providers
    assert len(models) == 14
    for m in models:
        assert m.get("role_tag"), f"缺少 role_tag: {m['id']}"
    for mid in (
        "deepseek-r1-distill-qwen-7b-w4a16",
        "llama-3.1-8b-instruct-awq",
        "ministral-3-8b-instruct-awq",
        "baichuan2-7b-chat",
    ):
        assert (
            mid in by_id
            and by_id[mid]["compliance"] == "compliant_8b"
            and by_id[mid].get("verified") is True
        )
    assert by_id["deepseek-r1-distill-qwen-7b-w4a16"]["thinking_mode"] == "always_think"
    assert "--trust-remote-code" in (by_id["baichuan2-7b-chat"].get("vllm_flags") or [])
    assert "--tokenizer-mode mistral" in (
        by_id["ministral-3-8b-instruct-awq"].get("vllm_flags") or []
    )

    gpu_ids = [g["id"] for g in (catalog.get("gpu_presets") or [])]
    assert gpu_ids == [
        "rtx3050ti_4g",
        "rtx3050_8g",
        "rtx4060",
        "rtx3060",
        "t4",
        "rtx4060ti",
        "l4",
        "rtx4090",
        "a100",
    ]
    for gp in catalog["gpu_presets"]:
        assert gp.get("recommended_engine") in {"vllm", "ollama", "llamacpp"}
        assert gp.get("kv_cache_dtype") in {"auto", "fp8", "q8_0"}

    cloud_ids = [c["id"] for c in (catalog.get("cloud_providers") or [])]
    assert set(cloud_ids) == {
        "self_hosted_gpu",
        "baichuan",
        "dashscope",
        "siliconflow",
        "ark",
        "custom",
    }


def test_download_model_validation_and_integrity(tmp_path, monkeypatch):
    """Test repo/path validation, SHA-256/size verification, HTTP 200 resume, and no orphan dir."""
    dl = _load_script("test_dl_mod", "download_model.py")

    # 1. repo_id validation
    assert dl._validate_repo_id("Qwen/Qwen3-8B-AWQ") == "Qwen/Qwen3-8B-AWQ"
    for bad_repo in (
        "",
        "Qwen",
        "a/b/c",
        "../evil",
        "Qwen/..",
        "org/name with space",
        "org/bad$name",
    ):
        with pytest.raises(ValueError):
            dl._validate_repo_id(bad_repo)

    # 2. remote path traversal rejection
    assert (
        dl._validate_remote_relpath("subdir/model.safetensors")
        == "subdir/model.safetensors"
    )
    for bad_rel in (
        "",
        "../escape",
        "a/../../b",
        "/etc/passwd",
        "C:/Windows/win.ini",
        "a\\b",
        "bad\x00name",
    ):
        with pytest.raises(ValueError):
            dl._validate_remote_relpath(bad_rel)

    # 3. verify_model_dir catches valid, truncated, corrupted, .part, and missing shard
    model_dir = tmp_path / "valid_model"
    model_dir.mkdir()
    cfg = b'{"model_type": "qwen3"}'
    tok = b'{"version": "1.0"}'
    shard = b"0123456789abcdef"
    idx = json.dumps(
        {"weight_map": {"layer.0": "model-00001-of-00001.safetensors"}}
    ).encode("utf-8")
    files = {
        "config.json": cfg,
        "tokenizer.json": tok,
        "model.safetensors.index.json": idx,
        "model-00001-of-00001.safetensors": shard,
    }
    manifest_files = []
    for name, data in files.items():
        (model_dir / name).write_bytes(data)
        manifest_files.append(
            {
                "path": name,
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    (model_dir / dl.MANIFEST_NAME).write_text(
        json.dumps({"verified": True, "files": manifest_files}),
        encoding="utf-8",
    )
    assert dl.verify_model_dir(model_dir)["ok"] is True

    # Corrupted bytes with same size -> SHA-256 mismatch
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(b"X123456789abcdef")
    res_bad_sha = dl.verify_model_dir(model_dir)
    assert res_bad_sha["ok"] is False
    assert any("SHA-256" in e for e in res_bad_sha["errors"])

    # Truncated file -> size mismatch
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(b"0123")
    res_trunc = dl.verify_model_dir(model_dir)
    assert res_trunc["ok"] is False
    assert any("长度不匹配" in e for e in res_trunc["errors"])

    # Stray .part file & missing shard
    (model_dir / "model-00001-of-00001.safetensors").unlink()
    (model_dir / "model.part").write_bytes(b"partial")
    res_part = dl.verify_model_dir(model_dir)
    assert res_part["ok"] is False
    assert any(".part" in e for e in res_part["errors"])
    assert any("缺失" in e for e in res_part["errors"])

    # 4. HTTP 200 (Range ignored) resume must reset progress instead of double-counting
    dest = tmp_path / "weights.bin"
    part = dest.with_suffix(dest.suffix + ".part")
    full_payload = b"ABCDEFGHIJ"  # 10 bytes
    part.write_bytes(b"ABCD")  # simulate 4-byte partial download

    progress_events: list[tuple[int, int]] = []
    seen_headers: list[dict] = []

    class _FakeResp:
        status_code = 200
        headers: dict[str, str] = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1024):
            yield full_payload[:5]
            yield full_payload[5:]

    import requests

    def fake_get(url, headers=None, stream=False, timeout=0, allow_redirects=True):
        seen_headers.append(dict(headers or {}))
        return _FakeResp()

    monkeypatch.setattr(requests, "get", fake_get)
    size, sha = dl._download_file_resumable(
        "https://example.invalid/weights.bin",
        dest,
        expected_size=len(full_payload),
        expected_sha256=hashlib.sha256(full_payload).hexdigest(),
        headers={},
        on_progress=lambda done, delta: progress_events.append((done, delta)),
    )
    assert seen_headers[0]["Range"] == "bytes=4-"
    assert size == len(full_payload)
    assert sha == hashlib.sha256(full_payload).hexdigest()
    assert dest.read_bytes() == full_payload
    assert not part.exists()
    # Must emit reset to (0, 0) when server returns 200 ignoring Range, ending at exact 10 bytes
    assert (0, 0) in progress_events
    assert progress_events[-1][0] == len(full_payload)
    assert max(done for done, _ in progress_events) == len(full_payload)

    # 5. No empty directory created before file listing / disk headroom check succeeds
    monkeypatch.setattr(
        dl,
        "_list_hf_files",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("upstream unavailable")
        ),
    )
    target_orphan = tmp_path / "should_not_exist"
    out_fail = dl.download_model(
        "qwen3-8b-awq", source="huggingface", target_dir=target_orphan
    )
    assert out_fail["status"] == "error"
    assert not target_orphan.exists()

    # Low disk headroom check also happens before mkdir
    monkeypatch.setattr(
        dl,
        "_list_hf_files",
        lambda *args, **kwargs: [{"path": "config.json", "size": 100, "sha256": ""}],
    )
    monkeypatch.setattr(dl, "_disk_free_for_target", lambda _p: 1024)
    target_lowdisk = tmp_path / "low_disk_orphan"
    out_low = dl.download_model(
        "qwen3-8b-awq", source="huggingface", target_dir=target_lowdisk
    )
    assert out_low["status"] == "error"
    assert not target_lowdisk.exists()


def test_check_env_cuda_621_overrides_and_services_folded(tmp_path, monkeypatch):
    """Verify CUDA UMD regex (driver 621.40), overrides precedence, and service check folding."""
    ce = _load_script("test_check_env_mod", "check_env.py")

    def fake_which(cmd: str):
        return "nvidia-smi" if cmd == "nvidia-smi" else None

    def fake_run(cmd: list[str], timeout: float = 5.0):
        if (
            "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap"
            in cmd
        ):
            return True, "NVIDIA GeForce RTX 4060, 8188, 7000, 621.40, 8.9"
        if cmd == ["nvidia-smi"]:
            return True, (
                "+-----------------------------------------------------------------------------------------+\n"
                "| NVIDIA-SMI 621.40       Driver Version: 621.40       CUDA UMD Version: 13.5             |\n"
                "+-----------------------------------------------------------------------------------------+\n"
            )
        return False, "mocked"

    monkeypatch.setattr(ce.shutil, "which", fake_which)
    monkeypatch.setattr(ce, "_run_cmd", fake_run)
    gpu_info = ce._check_gpu()
    assert gpu_info["available"] is True
    assert gpu_info["cuda_version"] == "13.5"

    # Legacy header format still parses cleanly
    def fake_run_legacy(cmd: list[str], timeout: float = 5.0):
        if (
            "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap"
            in cmd
        ):
            return True, "Tesla T4, 15360, 14000, 535.129, 7.5"
        if cmd == ["nvidia-smi"]:
            return (
                True,
                "| NVIDIA-SMI 535.129   Driver Version: 535.129   CUDA Version: 12.2 |",
            )
        return False, "mocked"

    monkeypatch.setattr(ce, "_run_cmd", fake_run_legacy)
    assert ce._check_gpu()["cuda_version"] == "12.2"

    # collect_report accepts overrides and folds services into checks[] + summary counts
    coagent_dir = tmp_path / ".coagent"
    models_dir = coagent_dir / "models"
    models_dir.mkdir(parents=True)
    monkeypatch.setattr(
        ce,
        "_check_http",
        lambda url, timeout=1.5: {
            "online": "8091" in url,
            "status": 200 if "8091" in url else 0,
        },
    )
    report = ce.collect_report(
        overrides={
            "coagent_dir": str(coagent_dir),
            "models_dir": str(models_dir),
            "model_id": "qwen3-4b-awq",
            "llm_base_url": "http://127.0.0.1:8091/v1",
            "kernel_url": "http://127.0.0.1:8000",
            "hive_url": "http://127.0.0.1:8100",
        }
    )
    assert report["coagent_dir"] == str(coagent_dir)
    assert report["models_dir"] == str(models_dir)
    assert report["selected_model_id"] == "qwen3-4b-awq"

    checks_by_id = {c["id"]: c for c in report["checks"]}
    assert checks_by_id["service_llm"]["status"] == "PASS"
    assert checks_by_id["service_aios"]["status"] == "SKIP"
    assert checks_by_id["service_hive"]["status"] == "SKIP"
    assert report["summary"]["pass"] == sum(
        1 for c in report["checks"] if c["status"] == "PASS"
    )
    assert report["summary"]["warn"] == sum(
        1 for c in report["checks"] if c["status"] == "WARN"
    )
    assert report["summary"]["fail"] == sum(
        1 for c in report["checks"] if c["status"] == "FAIL"
    )
    assert report["summary"]["skip"] == sum(
        1 for c in report["checks"] if c["status"] == "SKIP"
    )
    assert report["deploy_recommendation"]["recommended_mode"] == "local"

    # Round 3: low-VRAM 8GB laptop + 8B model must recommend local_light_or_cloud
    monkeypatch.setattr(ce, "_run_cmd", fake_run)
    report_8b = ce.collect_report(
        overrides={
            "coagent_dir": str(coagent_dir),
            "models_dir": str(models_dir),
            "model_id": "qwen3-8b-awq",
            "skip_services": True,
        }
    )
    dr = report_8b["deploy_recommendation"]
    assert dr["recommended_mode"] == "local_light_or_cloud"
    assert dr["vram_mb"] == 8188
    assert dr["min_vram_gb"] == 10
    assert dr["local_light_candidates"] and dr["reason"]


def test_setup_env_render_aios_config_safe_yaml(tmp_path, monkeypatch):
    """Ensure quotes, Windows backslashes, and newline payloads cannot inject YAML keys."""
    se = _load_script("test_setup_env_mod", "setup_env.py")
    target = tmp_path / "config.yaml"
    monkeypatch.setattr(se, "TARGET_CONFIG", target)

    tricky_model = 'qwen3-8b" # comment\ninjected_root: true'
    tricky_key = 'sk-test"quoted\\path\nadmin: yes'
    tricky_dir = r"D:\a\b\c"

    out_path = se.render_aios_config(
        model=tricky_model,
        base_url="http://127.0.0.1:8091/v1",
        api_key=tricky_key,
        storage_dir=tricky_dir,
    )
    assert out_path == target
    raw = out_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict)
    assert "injected_root" not in parsed
    assert "admin" not in parsed
    models = parsed["llms"]["models"]
    assert models[0]["name"] == tricky_model
    assert (
        parsed["llms"]["api_key"] == tricky_key
        if "api_key" in parsed["llms"]
        else raw.count("injected_root") == 1
    )
    assert parsed["storage"]["root_dir"] == "D:/a/b/c"


def test_package_release_exclusions_lf_and_manifest(tmp_path):
    """Build a synthetic release zip and assert secret blocking, LF normalization, and SHA-256."""
    pkg = _load_script("test_pkg_mod", "package_release.py")
    fake_repo = tmp_path / "repo"
    (fake_repo / ".git").mkdir(parents=True)
    (fake_repo / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (fake_repo / ".coagent" / "cache").mkdir(parents=True)
    (fake_repo / ".coagent" / "cache" / "blob").write_bytes(b"x")
    (fake_repo / "AIOS" / "aios" / "config").mkdir(parents=True)
    (fake_repo / "AIOS" / "aios" / "config" / "config.yaml").write_text(
        "api_key: secret\n", encoding="utf-8"
    )
    (fake_repo / ".env").write_text("OPENAI_API_KEY=nope\n", encoding="utf-8")
    (fake_repo / ".env.local").write_text("LLM_API_KEY=nope\n", encoding="utf-8")
    (fake_repo / ".env.example").write_text("LLM_MODEL=qwen3-8b\n", encoding="utf-8")
    (fake_repo / "scripts").mkdir(parents=True)
    (fake_repo / "scripts" / "demo.sh").write_bytes(
        b"#!/usr/bin/env bash\r\necho hi\r\n"
    )
    (fake_repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    (fake_repo / "sysdoctor").mkdir(parents=True)
    (fake_repo / "sysdoctor" / "pyproject.toml").write_text(
        '[project]\nname="x"\nversion="2.0.1"\n', encoding="utf-8"
    )

    # Secret gate must explicitly reject forbidden entries
    assert pkg.validate_archive_entries(
        [(".env.local", fake_repo / ".env.local")], scan_content=False
    )
    assert pkg.validate_archive_entries(
        [
            (
                "AIOS/aios/config/config.yaml",
                fake_repo / "AIOS" / "aios" / "config" / "config.yaml",
            )
        ],
        scan_content=False,
    )

    out_dir = tmp_path / "dist"
    res = pkg.build_release(
        repo_root=fake_repo, out_dir=out_dir, version="2.0.1", mode="demo"
    )
    zip_path = Path(res["zip_path"])
    sha_sidecar = Path(res["sha256_path"])
    assert zip_path.is_file() and sha_sidecar.is_file()
    expected_zip_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    assert sha_sidecar.read_text(encoding="utf-8").split()[0] == expected_zip_sha

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        for forbidden in (
            ".git/config",
            ".coagent/cache/blob",
            ".env",
            ".env.local",
            "AIOS/aios/config/config.yaml",
        ):
            assert forbidden not in names, f"压缩包不得包含敏感/排除文件: {forbidden}"
        assert ".env.example" in names
        assert "scripts/demo.sh" in names

        sh_bytes = zf.read("scripts/demo.sh")
        assert b"\r" not in sh_bytes, "zip 内 *.sh 必须归一化为 LF"
        info = zf.getinfo("scripts/demo.sh")
        assert (info.external_attr >> 16) & 0o111 == 0o111, "zip 内 *.sh 应保留可执行位"

        manifest = json.loads(zf.read("RELEASE_MANIFEST.json").decode("utf-8"))
        assert manifest["version"] == "2.0.1"
        assert isinstance(manifest["files"], dict) and manifest["files"], (
            "RELEASE_MANIFEST.json 应列出文件校验清单"
        )
        for arc_path, meta in manifest["files"].items():
            arc_bytes = zf.read(arc_path)
            assert hashlib.sha256(arc_bytes).hexdigest() == meta["sha256"], (
                f"清单哈希不匹配: {arc_path}"
            )


def test_all_tracked_shell_scripts_use_lf():
    """Verify every tracked `*.sh` file in git uses Unix LF endings (zero CRLF)."""
    tracked = subprocess.check_output(
        ["git", "ls-files", "*.sh"],
        cwd=REPO_ROOT,
        text=True,
        encoding="utf-8",
    ).splitlines()
    assert tracked, "未找到任何受追踪的 *.sh 文件"
    crlf_files = []
    for rel in tracked:
        data = (REPO_ROOT / rel).read_bytes()
        if b"\r\n" in data:
            crlf_files.append(rel)
    assert crlf_files == [], f"以下受追踪 *.sh 文件包含 CRLF: {crlf_files}"
