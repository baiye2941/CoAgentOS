#!/usr/bin/env python3
"""Single-command self-test for CoAgentOS Studio.

Exits 0 only when zero FAIL entries occur across five stages:
1. Environment, Python 3.10/3.11 constraint, and `pip` availability (check_env.py).
2. `scripts/model_catalog.json` schema, uniqueness, and competition compliance.
3. Optional `--model-dir` integrity check (`download_model.py --verify`).
4. Offline end-to-end SysDoctor demo (`run_offline_demo.py`).
5. Studio HTTP + SSE smoke test against an ephemeral `127.0.0.1` server.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
SYSDOCTOR_ROOT = REPO_ROOT / "sysdoctor"
CATALOG_PATH = SCRIPTS_DIR / "model_catalog.json"
DOWNLOAD_SCRIPT = SCRIPTS_DIR / "download_model.py"
DEMO_SCRIPT = SYSDOCTOR_ROOT / "eval" / "run_offline_demo.py"

COAGENT_DIR = Path(os.environ.get("COAGENT_DIR") or (REPO_ROOT / ".coagent")).resolve()
SELFTEST_ROOT = COAGENT_DIR / "selftest"

VALID_COMPLIANCE = frozenset({"compliant_8b", "compliant_light", "upgrade_9b"})
COMPLIANT_DEFAULT_TIERS = frozenset({"compliant_8b", "compliant_light"})
_BARE_BF16_QWEN_RE = re.compile(
    r"^Qwen/Qwen[\d.]+-[\d.]+B(?:-(?:Instruct|Chat))?$", re.IGNORECASE
)
_QUANT_HINT_RE = re.compile(
    r"(w4a16|awq|gptq|int4|int8|4-?bit|8-?bit|fp8|gguf|quant)", re.IGNORECASE
)
_NON_FATAL_ENV_IDS = frozenset({"gpu", "sysprobe", "models", "aios_config", "uv"})
_REQUIRED_STUDIO_PKGS = ("pydantic", "requests", "yaml", "fastapi", "uvicorn")


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _result(
    section: str, check_id: str, name: str, status: str, detail: str, hint: str = ""
) -> dict[str, str]:
    return {
        "section": section,
        "id": check_id,
        "name": name,
        "status": status,
        "detail": detail,
        "hint": hint,
    }


def _find_free_port(start: int = 18760, limit: int = 60) -> int:
    for port in range(start, start + limit):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def check_environment() -> list[dict[str, str]]:
    """Stage 1: Python 3.10/3.11, pip, required packages, and check_env report."""
    items: list[dict[str, str]] = []
    py_ver = (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    py_ok = (3, 10) <= sys.version_info[:2] < (3, 12)
    items.append(
        _result(
            "env",
            "python_range",
            "Python 3.10/3.11",
            "PASS" if py_ok else "FAIL",
            f"{py_ver} ({sys.executable})",
            ""
            if py_ok
            else "Use uv or Python 3.11/3.10; AIOS does not support Python 3.12+.",
        )
    )

    has_pip = importlib.util.find_spec("pip") is not None
    pip_detail = "importable"
    if has_pip:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        has_pip = proc.returncode == 0
        pip_detail = (
            (proc.stdout or proc.stderr or "").strip().splitlines()[0]
            if (proc.stdout or proc.stderr)
            else "ok"
        )
    else:
        pip_detail = "missing `pip` module in current interpreter"
    items.append(
        _result(
            "env",
            "pip_available",
            "pip inside venv",
            "PASS" if has_pip else "FAIL",
            pip_detail,
            ""
            if has_pip
            else "Run `uv pip install --python <venv>/python pip` or `python -m ensurepip --upgrade`.",
        )
    )

    missing_pkgs = [
        mod for mod in _REQUIRED_STUDIO_PKGS if importlib.util.find_spec(mod) is None
    ]
    items.append(
        _result(
            "env",
            "studio_deps",
            "Studio dependencies",
            "PASS" if not missing_pkgs else "FAIL",
            "all present"
            if not missing_pkgs
            else f"missing: {', '.join(missing_pkgs)}",
            ""
            if not missing_pkgs
            else "Run `python scripts/setup_env.py --mode studio`.",
        )
    )

    try:
        check_env = _load_script_module(
            "selftest_check_env", SCRIPTS_DIR / "check_env.py"
        )
        report = check_env.collect_report()
        for row in report.get("checks") or []:
            cid = str(row.get("id") or "")
            raw_status = str(row.get("status") or "WARN").upper()
            if cid == "python":
                # Already enforced strictly as FAIL/PASS above.
                continue
            status = raw_status
            if cid in _NON_FATAL_ENV_IDS and status == "FAIL":
                status = "WARN"
            if status not in ("PASS", "WARN", "FAIL", "SKIP"):
                status = "WARN"
            items.append(
                _result(
                    "env",
                    f"env_{cid}",
                    str(row.get("label") or cid),
                    status,
                    str(row.get("detail") or ""),
                    str(row.get("hint") or ""),
                )
            )
    except Exception as exc:
        items.append(
            _result("env", "check_env_exec", "scripts/check_env.py", "FAIL", str(exc))
        )
    return items


def check_model_catalog(catalog_path: Path = CATALOG_PATH) -> list[dict[str, str]]:
    """Stage 2: Validate schema, unique IDs/served_name, compliance, and quant repo hygiene."""
    items: list[dict[str, str]] = []
    if not catalog_path.is_file():
        return [
            _result(
                "catalog",
                "catalog_exists",
                "model_catalog.json",
                "FAIL",
                f"Missing {catalog_path}",
            )
        ]

    try:
        data = json.loads(catalog_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [
            _result(
                "catalog", "catalog_json", "model_catalog.json JSON", "FAIL", str(exc)
            )
        ]

    models = data.get("models")
    if not isinstance(models, list) or not models:
        return [
            _result(
                "catalog",
                "catalog_models",
                "model_catalog.json models",
                "FAIL",
                "`models` must be a non-empty list",
            )
        ]

    ids: list[str] = []
    served_names: list[str] = []
    bad_compliance: list[str] = []
    bf16_mislabeled: list[str] = []
    awq_missing_lm_only: list[str] = []
    default_flagged: list[dict[str, Any]] = []

    for entry in models:
        if not isinstance(entry, dict):
            continue
        mid = str(entry.get("id") or "").strip()
        served = str(entry.get("served_name") or "").strip()
        quant = str(entry.get("quant") or "")
        comp = str(entry.get("compliance") or "").strip()

        ids.append(mid)
        served_names.append(served)
        if comp not in VALID_COMPLIANCE:
            bad_compliance.append(f"{mid}:{comp or '<missing>'}")
        if entry.get("default") is True:
            default_flagged.append(entry)

        if _QUANT_HINT_RE.search(quant):
            for field in ("hf_repo", "ms_repo", "ms_fallback_repo"):
                repo_val = str(entry.get(field) or "").strip()
                if repo_val and _BARE_BF16_QWEN_RE.match(repo_val):
                    bf16_mislabeled.append(f"{mid}.{field}={repo_val}")

        if mid == "qwen3.5-9b-awq":
            all_flags = " ".join(
                str(flag)
                for key in ("vllm_flags", "hf_flags", "ms_flags")
                for flag in (entry.get(key) or [])
            )
            if "--language-model-only" not in all_flags:
                awq_missing_lm_only.append(mid)

    dup_ids = sorted({x for x in ids if not x or ids.count(x) > 1})
    items.append(
        _result(
            "catalog",
            "unique_ids",
            "Unique model IDs",
            "PASS" if not dup_ids else "FAIL",
            f"{len(ids)} models"
            if not dup_ids
            else f"invalid/duplicate ids: {dup_ids}",
        )
    )

    dup_served = sorted({x for x in served_names if not x or served_names.count(x) > 1})
    items.append(
        _result(
            "catalog",
            "unique_served_name",
            "Unambiguous served_name",
            "PASS" if not dup_served else "FAIL",
            "all unique"
            if not dup_served
            else f"duplicate/empty served_name: {dup_served}",
            ""
            if not dup_served
            else "Give each catalog entry a distinct `served_name`.",
        )
    )

    items.append(
        _result(
            "catalog",
            "compliance_labels",
            "Compliance tier fields",
            "PASS" if not bad_compliance else "FAIL",
            f"all valid {sorted(VALID_COMPLIANCE)}"
            if not bad_compliance
            else f"invalid: {bad_compliance}",
        )
    )

    items.append(
        _result(
            "catalog",
            "no_bf16_as_quant",
            "No BF16 mislabeled as quantized",
            "PASS" if not bf16_mislabeled else "FAIL",
            "clean" if not bf16_mislabeled else f"mislabeled repos: {bf16_mislabeled}",
        )
    )

    default_id = str(data.get("default_model_id") or "").strip()
    by_id = {str(e.get("id") or ""): e for e in models if isinstance(e, dict)}
    default_entry = by_id.get(default_id)
    default_ok = (
        default_entry is not None
        and len(default_flagged) == 1
        and default_flagged[0].get("id") == default_id
        and str(default_entry.get("compliance") or "") in COMPLIANT_DEFAULT_TIERS
    )
    items.append(
        _result(
            "catalog",
            "compliant_default",
            "Compliant default model",
            "PASS" if default_ok else "FAIL",
            (
                f"{default_id} ({default_entry.get('compliance', '')})"
                if default_entry
                else f"default_model_id={default_id!r} not found"
            ),
            ""
            if default_ok
            else "Ensure exactly one `default: true` matching `default_model_id` in compliant_8b/compliant_light.",
        )
    )

    if "qwen3.5-9b-awq" in by_id:
        items.append(
            _result(
                "catalog",
                "qwen35_9b_awq_flag",
                "qwen3.5-9b-awq flags",
                "PASS" if not awq_missing_lm_only else "FAIL",
                "has --language-model-only"
                if not awq_missing_lm_only
                else "missing --language-model-only",
            )
        )
    return items


def check_model_dir(model_dir: str | None) -> list[dict[str, str]]:
    """Stage 3: Optional integrity verification via `scripts/download_model.py --verify`."""
    if not model_dir:
        return [
            _result(
                "model_dir",
                "model_verify",
                "Model integrity (--model-dir)",
                "SKIP",
                "not supplied",
            )
        ]

    target = Path(model_dir).resolve()
    if not target.is_dir():
        return [
            _result(
                "model_dir",
                "model_verify",
                "Model integrity (--model-dir)",
                "FAIL",
                f"Directory not found: {target}",
            )
        ]

    proc = subprocess.run(
        [sys.executable, str(DOWNLOAD_SCRIPT), "--verify", str(target)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        check=False,
    )
    output = (proc.stdout or proc.stderr or "").strip()
    snippet = output.splitlines()[-1][:200] if output else f"exit={proc.returncode}"
    return [
        _result(
            "model_dir",
            "model_verify",
            "Model integrity (--model-dir)",
            "PASS" if proc.returncode == 0 else "FAIL",
            snippet,
            ""
            if proc.returncode == 0
            else "Re-run `scripts/download_model.py` to repair missing or corrupted shards.",
        )
    ]


def check_offline_demo(*, keep_artifacts: bool = False) -> list[dict[str, str]]:
    """Stage 4: Run `run_offline_demo.py` and verify 5 hard checks + 9 correctness audits."""
    SELFTEST_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="demo-", dir=str(SELFTEST_ROOT)))
    try:
        proc = subprocess.run(
            [sys.executable, str(DEMO_SCRIPT), "--out", str(run_dir)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
        trace_path = run_dir / "trace.jsonl"
        board_files = sorted(run_dir.glob("*.board.json"))
        if not trace_path.is_file() or not board_files:
            err = (proc.stderr or proc.stdout or "").strip()[-300:]
            return [
                _result(
                    "offline_demo",
                    "demo_exec",
                    "Offline SysDoctor demo",
                    "FAIL",
                    f"exit={proc.returncode}, missing trace/board artifacts: {err}",
                )
            ]

        if str(SYSDOCTOR_ROOT) not in sys.path:
            sys.path.insert(0, str(SYSDOCTOR_ROOT))
        from eval.verify_correctness import audit
        from sysdoctor_core.trace_eval import check_requirements, load_trace

        events = load_trace(str(trace_path))
        requirements = check_requirements(events)
        board = json.loads(board_files[0].read_text(encoding="utf-8"))
        correctness = audit(board, {"disk:/var", "log:t1"})

        req_pass = sum(1 for r in requirements if r.passed)
        aud_pass = sum(1 for ok, _ in correctness if ok)
        req_ok = len(requirements) >= 5 and req_pass == len(requirements)
        aud_ok = len(correctness) >= 9 and aud_pass == len(correctness)

        return [
            _result(
                "offline_demo",
                "demo_exit",
                "run_offline_demo.py exit",
                "PASS" if proc.returncode == 0 else "FAIL",
                f"exit={proc.returncode}",
            ),
            _result(
                "offline_demo",
                "demo_hard_checks",
                "Competition hard checks",
                "PASS" if req_ok else "FAIL",
                f"{req_pass}/{len(requirements)} passed (expected ≥5)",
            ),
            _result(
                "offline_demo",
                "demo_correctness",
                "Correctness audits",
                "PASS" if aud_ok else "FAIL",
                f"{aud_pass}/{len(correctness)} passed (expected ≥9)",
            ),
        ]
    except Exception as exc:
        return [
            _result(
                "offline_demo", "demo_exec", "Offline SysDoctor demo", "FAIL", str(exc)
            )
        ]
    finally:
        if not keep_artifacts:
            shutil.rmtree(run_dir, ignore_errors=True)


def _iter_sse_events(resp) -> list[dict[str, Any]]:
    """Parse JSON `data:` frames from a streaming SSE HTTP response."""
    frames: list[dict[str, Any]] = []
    for raw_line in resp.iter_lines(decode_unicode=True):
        if raw_line is None:
            continue
        line = raw_line.strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            payload = line[5:].strip()
            if not payload:
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                frames.append(obj)
    return frames


def check_studio_smoke() -> list[dict[str, str]]:
    """Stage 5: Ephemeral HTTP + SSE smoke test for Studio (zero httpx dependency)."""
    import requests

    SELFTEST_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_coagent = Path(tempfile.mkdtemp(prefix="studio-", dir=str(SELFTEST_ROOT)))
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"

    env = os.environ.copy()
    env["COAGENT_DIR"] = str(tmp_coagent)
    env["COAGENT_TOKEN"] = ""
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = str(SYSDOCTOR_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "sysdoctor_core.studio",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    items: list[dict[str, str]] = []
    session_id = ""
    applied_path = ""
    try:
        ready = False
        health_status = 0
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err = (proc.stderr.read() if proc.stderr else "")[-300:]
                raise RuntimeError(
                    f"Studio exited early (code={proc.returncode}): {err}"
                )
            try:
                hr = requests.get(f"{base_url}/api/health", timeout=1.5)
                health_status = hr.status_code
                if hr.status_code == 200:
                    ready = True
                    break
                if hr.status_code == 404:
                    ov = requests.get(f"{base_url}/api/overview", timeout=1.5)
                    if ov.status_code == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.25)

        if not ready:
            raise RuntimeError(
                f"Studio failed to become ready on {base_url} within 20s"
            )

        items.append(
            _result(
                "studio",
                "studio_health",
                "GET /api/health",
                "PASS" if health_status == 200 else "WARN",
                f"HTTP {health_status}"
                if health_status == 200
                else "not implemented yet (fell back to /api/overview)",
            )
        )

        ov = requests.get(f"{base_url}/api/overview", timeout=5)
        ov_data = ov.json() if ov.status_code == 200 else {}
        ov_ok = ov.status_code == 200 and bool(ov_data.get("scenarios"))
        items.append(
            _result(
                "studio",
                "studio_overview",
                "GET /api/overview",
                "PASS" if ov_ok else "FAIL",
                f"HTTP {ov.status_code}",
            )
        )

        md = requests.get(f"{base_url}/api/models", timeout=5)
        md_data = md.json() if md.status_code == 200 else {}
        md_ok = md.status_code == 200 and bool(
            (md_data.get("catalog") or {}).get("models")
        )
        items.append(
            _result(
                "studio",
                "studio_models",
                "GET /api/models",
                "PASS" if md_ok else "FAIL",
                f"HTTP {md.status_code}",
            )
        )

        sc = requests.post(
            f"{base_url}/api/sessions",
            json={
                "title": "selftest-smoke",
                "scenario": "composed",
                "mode": "replay_mock",
            },
            timeout=5,
        )
        sc_ok = sc.status_code == 200 and bool(sc.json().get("id"))
        session_id = str(sc.json().get("id") or "") if sc_ok else ""
        items.append(
            _result(
                "studio",
                "studio_session_create",
                "POST /api/sessions",
                "PASS" if sc_ok else "FAIL",
                f"HTTP {sc.status_code}",
            )
        )

        if session_id:
            with requests.post(
                f"{base_url}/api/sessions/{session_id}/chat",
                json={
                    "text": "服务很慢，偶尔 502，帮我排查",
                    "mode": "replay_mock",
                    "sim_delay_ms": 10,
                },
                stream=True,
                timeout=45,
            ) as sse_resp:
                sse_status = sse_resp.status_code
                frames = _iter_sse_events(sse_resp) if sse_status == 200 else []

            ev_types = [f.get("type") for f in frames]
            turn_done = next(
                (f for f in reversed(frames) if f.get("type") == "turn_done"), None
            )
            assistant_frame = next(
                (f for f in reversed(frames) if f.get("type") == "assistant_msg"), None
            )
            assistant_msg = ((assistant_frame or {}).get("payload") or {}).get(
                "message"
            ) or {}
            simulated_ok = assistant_msg.get("simulated") is True
            sse_ok = (
                sse_status == 200
                and "step_update" in ev_types
                and assistant_frame is not None
                and turn_done is not None
                and bool((turn_done.get("payload") or {}).get("ok"))
                and simulated_ok
            )
            items.append(
                _result(
                    "studio",
                    "studio_chat_sse",
                    "SSE replay_mock turn",
                    "PASS" if sse_ok else "FAIL",
                    f"HTTP {sse_status}, events={len(frames)}, simulated={assistant_msg.get('simulated')}",
                )
            )

            diffs = assistant_msg.get("diffs") or []
            if diffs:
                first_path = str(diffs[0].get("path") or "")
                ap = requests.post(
                    f"{base_url}/api/sessions/{session_id}/apply-patch",
                    json={"path": first_path},
                    timeout=5,
                )
                ap_ok = ap.status_code == 200 and bool(ap.json().get("ok"))
                if ap_ok:
                    applied_path = first_path
                items.append(
                    _result(
                        "studio",
                        "studio_apply_patch",
                        "POST apply-patch",
                        "PASS" if ap_ok else "FAIL",
                        f"HTTP {ap.status_code} ({first_path})",
                    )
                )

                vs = requests.post(
                    f"{base_url}/api/sessions/{session_id}/verify-sandbox",
                    json={},
                    timeout=15,
                )
                if vs.status_code == 404:
                    items.append(
                        _result(
                            "studio",
                            "studio_verify_sandbox",
                            "POST verify-sandbox",
                            "WARN",
                            "endpoint not present",
                        )
                    )
                else:
                    vs_ok = vs.status_code == 200
                    items.append(
                        _result(
                            "studio",
                            "studio_verify_sandbox",
                            "POST verify-sandbox",
                            "PASS" if vs_ok else "FAIL",
                            f"HTTP {vs.status_code}",
                        )
                    )

                rb = requests.post(
                    f"{base_url}/api/sessions/{session_id}/rollback",
                    json={},
                    timeout=10,
                )
                if rb.status_code == 404:
                    items.append(
                        _result(
                            "studio",
                            "studio_rollback",
                            "POST rollback",
                            "WARN",
                            "endpoint not present",
                        )
                    )
                else:
                    rb_ok = rb.status_code == 200
                    items.append(
                        _result(
                            "studio",
                            "studio_rollback",
                            "POST rollback",
                            "PASS" if rb_ok else "FAIL",
                            f"HTTP {rb.status_code}",
                        )
                    )
            else:
                items.append(
                    _result(
                        "studio",
                        "studio_diffs",
                        "Remediation diffs",
                        "WARN",
                        "no diffs returned in replay turn",
                    )
                )

            # Clean up created session so workspaces without COAGENT_DIR override stay clean.
            requests.delete(f"{base_url}/api/sessions/{session_id}", timeout=5)
            session_id = ""
    except Exception as exc:
        items.append(
            _result(
                "studio", "studio_smoke_error", "Studio smoke test", "FAIL", str(exc)
            )
        )
    finally:
        if session_id:
            try:
                requests.delete(f"{base_url}/api/sessions/{session_id}", timeout=3)
            except Exception:
                pass
        if applied_path:
            # Best-effort cleanup if backend didn't honor COAGENT_DIR and rollback was absent.
            real_sandbox_file = REPO_ROOT / ".coagent" / "sandbox" / applied_path
            if real_sandbox_file.is_file():
                try:
                    real_sandbox_file.unlink()
                except Exception:
                    pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
        shutil.rmtree(tmp_coagent, ignore_errors=True)
    return items


def run_self_test(
    *, model_dir: str | None = None, keep_artifacts: bool = False
) -> dict[str, Any]:
    """Execute all 5 self-test stages and save a compact summary under `.coagent/selftest/`."""
    started = time.monotonic()
    checks: list[dict[str, str]] = []
    checks.extend(check_environment())
    checks.extend(check_model_catalog())
    checks.extend(check_model_dir(model_dir))
    checks.extend(check_offline_demo(keep_artifacts=keep_artifacts))
    checks.extend(check_studio_smoke())

    counts = {
        "pass": sum(1 for c in checks if c["status"] == "PASS"),
        "warn": sum(1 for c in checks if c["status"] == "WARN"),
        "fail": sum(1 for c in checks if c["status"] == "FAIL"),
        "skip": sum(1 for c in checks if c["status"] == "SKIP"),
    }
    report = {
        "ok": counts["fail"] == 0,
        "duration_s": round(time.monotonic() - started, 2),
        "python": sys.version.split()[0],
        "repo_root": str(REPO_ROOT),
        "summary": counts,
        "checks": checks,
    }
    try:
        SELFTEST_ROOT.mkdir(parents=True, exist_ok=True)
        (SELFTEST_ROOT / "last_summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception:
        pass
    return report


def _print_table(report: dict[str, Any]) -> None:
    print(
        f"CoAgentOS Studio Self-Test  (Python {report['python']}, {report['duration_s']:.2f}s)"
    )
    print(f"Root: {report['repo_root']}")
    print("-" * 78)
    print(f"{'STATUS':<6}  {'STAGE':<12}  {'CHECK':<28}  DETAIL")
    print("-" * 78)
    for row in report["checks"]:
        print(
            f"[{row['status']:<4}]  {row['section']:<12}  {row['name']:<28}  {row['detail']}"
        )
        if row.get("hint") and row["status"] in ("WARN", "FAIL"):
            print(f"        -> {row['hint']}")
    print("-" * 78)
    s = report["summary"]
    verdict = "READY" if report["ok"] else "FAILED"
    print(
        f"{verdict}: PASS={s['pass']}  WARN={s['warn']}  FAIL={s['fail']}  SKIP={s['skip']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CoAgentOS Studio single-command self-test"
    )
    parser.add_argument(
        "--model-dir",
        default="",
        help="Optional local model directory to verify via download_model.py --verify",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit structured JSON output"
    )
    parser.add_argument(
        "--keep-artifacts",
        action="store_true",
        help="Retain temporary offline demo artifacts under .coagent/selftest/",
    )
    args = parser.parse_args(argv)

    report = run_self_test(
        model_dir=args.model_dir or None, keep_artifacts=args.keep_artifacts
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_table(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
