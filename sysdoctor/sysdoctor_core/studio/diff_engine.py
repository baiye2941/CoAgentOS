"""Safe workspace reader, evidence-grounded remediation diff generator, and sandbox patch applier."""

from __future__ import annotations

import difflib
import fnmatch
import hashlib
import json
import os
import py_compile
import re
import shutil
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_MANIFEST_NAME = ".coagent_manifest.json"
_SNAPSHOTS_DIR = ".coagent_snapshots"
_DRIVE_OR_UNC_RE = re.compile(r"^(?:[A-Za-z]:|//|\\\\)")
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_UNSAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_UNSAFE_META_RE = re.compile(r"[\n\r`$<>&\\*?{}()]")
_DENY_CMD_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:rm\s+-[a-zA-Z]*r[a-zA-Z]*f|mkfs(?:\.[a-z0-9]+)?|dd\s+if=|shutdown|reboot|poweroff|halt|iptables\s+-F|kill\s+-9\s+1\b)",
    re.IGNORECASE,
)
_SAFE_READONLY_FALLBACK_RE = re.compile(
    r"^(?:df(?:\s+-[A-Za-z]+)*(?:\s+[\w./@:-]+)?|systemctl\s+status(?:\s+[\w.@:-]+)?(?:\s+--no-pager)?|"
    r"journalctl(?:\s+-u\s+[\w.@:-]+|\s+-n\s+\d+|\s+--no-pager|\s+--since\s+[\w:.-]+)+|"
    r"ss\s+-[tanplu]+(?:\s*\|\s*grep\s+(?:-E\s+)?['\"]?[A-Za-z0-9_|\s-]+['\"]?)?)$"
)

_SECRET_DIR_NAMES = frozenset({".git", ".ssh"})
_SECRET_REL_PATHS = frozenset({"aios/aios/config/config.yaml"})
# 精确匹配真实凭证/密钥文件名，避免用 *key*/*token* 误伤 tokenizer.py、monkey.py 等正常源码。
_SECRET_NAME_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.pfx",
    "*.p12",
    "*.key",
    "*.p8",
    "*.jks",
    "*.keystore",
    "id_rsa",
    "id_rsa.*",
    "id_ed25519",
    "id_ed25519.*",
    "id_ecdsa",
    "id_ecdsa.*",
    "id_dsa",
    "id_dsa.*",
    "authorized_keys",
    "known_hosts",
    "*secret*",
    "*password*",
    "*credential*",
    "*passwd*",
    ".token",
    "*.token",
    "*_token",
    "token.json",
    "api_key*",
    "*.api_key",
    "private_key*",
)
_LANG_BY_SUFFIX = {
    ".conf": "ini",
    ".service": "ini",
    ".ini": "ini",
    ".cfg": "ini",
    ".sh": "bash",
    ".bash": "bash",
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".md": "markdown",
    ".html": "html",
    ".css": "css",
    ".rs": "rust",
    ".txt": "text",
}


def _is_secret_parts(parts: tuple[str, ...]) -> bool:
    lower_parts = [part.lower() for part in parts if part]
    for part in lower_parts:
        if part in _SECRET_DIR_NAMES:
            return True
    rel_norm = "/".join(lower_parts)
    if rel_norm in _SECRET_REL_PATHS or any(
        rel_norm.endswith(f"/{p}") for p in _SECRET_REL_PATHS
    ):
        return True
    if lower_parts:
        name = lower_parts[-1]
        if any(fnmatch.fnmatch(name, pat) for pat in _SECRET_NAME_PATTERNS):
            return True
    return False


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fallback_guard_command(cmd: str) -> dict[str, str]:
    """当 sysprobe 不可用时的严格 Python 兜底守卫（fail-closed）。"""
    text = (cmd or "").strip()
    if not text:
        return {"level": "deny", "reason": "空命令"}
    if _DENY_CMD_RE.search(text):
        return {"level": "deny", "reason": "命中高危破坏性命令规则"}
    if _UNSAFE_META_RE.search(text):
        return {"level": "unverified", "reason": "包含危险 shell 元字符，无法自动放行"}
    if _SAFE_READONLY_FALLBACK_RE.match(text):
        return {"level": "safe", "reason": "只读排查命令白名单（Python 兜底校验）"}
    return {"level": "unverified", "reason": "未命中只读白名单，需人工核对"}


def _guard_commands_batch(cmds: list[str]) -> list[dict[str, str]]:
    """优先调用 sysprobe guard --batch 统一校验；不可用时回退到严格 Python 兜底校验。"""
    if not cmds:
        return []
    try:
        from tools.sysprobe import client as probe_client

        bin_path = Path(probe_client.BIN)
        if bin_path.exists():
            if hasattr(probe_client, "guard_batch"):
                res = probe_client.guard_batch(cmds)
                if isinstance(res, list) and len(res) == len(cmds):
                    return res
            else:
                proc = subprocess.run(
                    [str(bin_path), "guard", "--batch"],
                    input=json.dumps(cmds, ensure_ascii=False),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=10.0,
                    check=False,
                )
                if proc.returncode == 0:
                    parsed = json.loads(proc.stdout)
                    if isinstance(parsed, list) and len(parsed) == len(cmds):
                        return parsed
                # 若旧版二进制不支持 --batch，逐条回退到 sysprobe guard
                per_cmd = [probe_client.guard(c) for c in cmds]
                if all(
                    isinstance(item, dict) and "error" not in item for item in per_cmd
                ):
                    return per_cmd
    except Exception:
        pass
    return [_fallback_guard_command(c) for c in cmds]


def _detect_language(path: str) -> str:
    norm = path.replace("\\", "/").lower()
    if "/logrotate.d/" in f"/{norm}" or norm.startswith("etc/logrotate.d/"):
        return "conf"
    suffix = Path(norm).suffix
    return _LANG_BY_SUFFIX.get(suffix, "text")


def _safe_slug(raw: str, fallback: str = "service") -> str:
    cleaned = _UNSAFE_SLUG_RE.sub("-", (raw or "").strip().strip("/"))
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip(".-_")
    return cleaned[:64] if cleaned else fallback


def _to_float(raw: str | None) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _to_int(raw: str | None) -> int | None:
    val = _to_float(raw)
    return int(round(val)) if val is not None else None


def _one_line(text: str, limit: int = 180) -> str:
    return re.sub(r"[\r\n]+", " ", str(text or "")).strip()[:limit]


def _shell_single_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _parse_detail_kv(detail: str) -> tuple[str, dict[str, str]]:
    """Parse sysprobe finding detail strings like 'disk:/var: avail_gb=1.2; use_pct=93.7'."""
    text = (detail or "").strip()
    if not text:
        return "", {}
    head, sep, rest = text.partition(": ")
    if not sep:
        return "", {}
    kv: dict[str, str] = {}
    for token in rest.split(";"):
        piece = token.strip()
        if "=" not in piece:
            continue
        k, v = piece.split("=", 1)
        key = k.strip()
        if key:
            kv[key] = v.strip()
    return head.strip(), kv


def _format_mem_limit(rss_gb: float | None) -> str:
    if rss_gb is None or rss_gb <= 0:
        return "1G"
    target_mb = max(512, int(round(max(rss_gb, 0.25) * 1.5 * 1024)))
    if target_mb >= 2048 and target_mb % 1024 < 128:
        return f"{max(2, round(target_mb / 1024))}G"
    return f"{target_mb}M"


def _normalize_rel_path(rel_path: str) -> str:
    if not isinstance(rel_path, str):
        raise ValueError("Path must be a string.")
    raw = rel_path.strip()
    if not raw:
        raise ValueError("Path must not be empty.")
    if "\x00" in raw:
        raise ValueError("Path contains NUL byte.")
    if (
        _DRIVE_OR_UNC_RE.match(raw)
        or raw.startswith(("/", "\\"))
        or Path(raw).is_absolute()
    ):
        raise ValueError(f"Absolute path is not allowed: {raw!r}")
    norm = raw.replace("\\", "/")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if not parts:
        raise ValueError("Path resolves to root directory.")
    if any(p == ".." for p in parts):
        raise ValueError(f"Path traversal is not allowed: {raw!r}")
    if _is_secret_parts(tuple(parts)):
        raise ValueError(f"Access to protected/secret path is denied: {raw!r}")
    return "/".join(parts)


def safe_resolve(root: Path | str, rel_path: str) -> Path:
    """Resolve rel_path strictly inside root, blocking traversal, symlink escape, and secrets."""
    root_path = Path(root).resolve()
    norm = _normalize_rel_path(rel_path)
    target = (root_path / norm).resolve()
    if not target.is_relative_to(root_path):
        raise ValueError(f"Resolved path escapes root boundary: {rel_path!r}")
    rel_parts = target.relative_to(root_path).parts
    if not rel_parts:
        raise ValueError("Path resolves to root directory.")
    if _is_secret_parts(rel_parts):
        raise ValueError(f"Access to protected/secret path is denied: {rel_path!r}")
    return target


def build_unified_diff(
    path: str,
    before: str,
    after: str,
    *,
    summary: str = "",
    risk: str = "safe",
    apply_target: str = "sandbox",
    applied: bool = False,
    language: str = "",
    source: str = "template",
    synthetic: bool = False,
    note: str = "",
) -> dict[str, Any]:
    """Compute unified diff and line-indexed hunk entries for UI rendering."""
    norm_path = _normalize_rel_path(path)
    before_norm = (before or "").replace("\r\n", "\n")
    after_norm = (after or "").replace("\r\n", "\n")

    diff_lines = list(
        difflib.unified_diff(
            before_norm.splitlines(),
            after_norm.splitlines(),
            fromfile=f"a/{norm_path}",
            tofile=f"b/{norm_path}",
            n=3,
            lineterm="",
        )
    )

    hunks: list[dict[str, Any]] = []
    added = 0
    removed = 0
    old_ln: int | None = None
    new_ln: int | None = None

    for line in diff_lines:
        if line.startswith(("--- ", "+++ ")):
            hunks.append({"type": "meta", "old_ln": None, "new_ln": None, "text": line})
        elif line.startswith("@@ "):
            match = _HUNK_HEADER_RE.match(line)
            if match:
                old_ln = int(match.group(1))
                new_ln = int(match.group(2))
            hunks.append({"type": "meta", "old_ln": None, "new_ln": None, "text": line})
        elif line.startswith("+"):
            hunks.append(
                {"type": "add", "old_ln": None, "new_ln": new_ln, "text": line[1:]}
            )
            added += 1
            if new_ln is not None:
                new_ln += 1
        elif line.startswith("-"):
            hunks.append(
                {"type": "del", "old_ln": old_ln, "new_ln": None, "text": line[1:]}
            )
            removed += 1
            if old_ln is not None:
                old_ln += 1
        elif line.startswith("\\"):
            hunks.append({"type": "meta", "old_ln": None, "new_ln": None, "text": line})
        else:
            text = line.removeprefix(" ")
            hunks.append(
                {"type": "ctx", "old_ln": old_ln, "new_ln": new_ln, "text": text}
            )
            if old_ln is not None:
                old_ln += 1
            if new_ln is not None:
                new_ln += 1

    return {
        "path": norm_path,
        "language": language or _detect_language(norm_path),
        "added": added,
        "removed": removed,
        "before": before_norm,
        "after": after_norm,
        "diff": "\n".join(diff_lines),
        "hunks": hunks,
        "summary": summary,
        "risk": risk,
        "applied": applied,
        "apply_target": apply_target,
        "source": source if source in ("template", "llm") else "template",
        "synthetic": bool(synthetic),
        "note": note,
    }


def _collect_entity_hints(
    board: dict[str, Any],
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Correlate pid -> log unit and (path_prefix, unit) pairs from t_log evidence_map."""
    pid_to_unit: dict[str, str] = {}
    path_units: list[tuple[str, str]] = []
    t_log = board.get("t_log") or {}
    evidence_map = t_log.get("evidence_map") or {}
    for ev_id, entities in evidence_map.items():
        if not str(ev_id).startswith("log:") or not isinstance(entities, list):
            continue
        units = [
            e[5:]
            for e in entities
            if isinstance(e, str) and e.startswith("unit:") and e[5:]
        ]
        if not units:
            continue
        unit = units[0]
        for ent in entities:
            if not isinstance(ent, str):
                continue
            if ent.startswith("pid:") and ent[4:]:
                pid_to_unit.setdefault(ent[4:], unit)
            elif ent.startswith("path:") and ent[5:]:
                path_units.append((ent[5:], unit))
    return pid_to_unit, path_units


def _extract_domain_records(
    board: dict[str, Any], task_id: str, prefix: str
) -> list[dict[str, Any]]:
    section = board.get(task_id) or {}
    records: list[dict[str, Any]] = []
    for finding in section.get("findings") or []:
        if not isinstance(finding, dict):
            continue
        ev_list = [str(e) for e in (finding.get("evidence") or [])]
        matched = [e for e in ev_list if e == prefix or e.startswith(prefix)]
        if not matched:
            continue
        _, kv = _parse_detail_kv(str(finding.get("detail") or ""))
        records.append(
            {
                "ev_id": matched[0],
                "title": str(finding.get("title") or ""),
                "severity": str(finding.get("severity") or "medium"),
                "detail": str(finding.get("detail") or ""),
                "kv": kv,
            }
        )
    return records


def _build_systemd_diffs(
    board: dict[str, Any],
    pid_to_unit: dict[str, str],
    model_note: str,
) -> list[dict[str, Any]]:
    proc_recs = _extract_domain_records(board, "t_resource", "proc:")
    if not proc_recs:
        return []

    by_unit: dict[str, list[dict[str, Any]]] = {}
    for rec in proc_recs:
        kv = rec["kv"]
        pid = kv.get("pid") or rec["ev_id"].split(":", 1)[1]
        comm = kv.get("comm") or ""
        raw_unit = kv.get("unit") or ""
        # Prefer correlated log unit for a PID over wrapper cgroup units when they differ.
        resolved = pid_to_unit.get(pid) or comm or raw_unit or f"pid-{pid}"
        unit = _safe_slug(resolved, f"pid-{_safe_slug(pid, 'proc')}")
        by_unit.setdefault(unit, []).append(
            {**rec, "pid": pid, "comm": comm, "raw_unit": raw_unit}
        )

    diffs: list[dict[str, Any]] = []
    for unit, recs in by_unit.items():
        max_cpu = max(
            (_to_float(r["kv"].get("cpu_pct")) or 0.0 for r in recs), default=0.0
        )
        max_rss = max(
            (_to_float(r["kv"].get("rss_gb")) for r in recs),
            key=lambda v: v or 0.0,
            default=None,
        )
        max_restarts = max(
            (_to_int(r["kv"].get("restarts_1h")) or 0 for r in recs), default=0
        )

        cpu_quota = 80 if max_cpu >= 90 else (100 if max_cpu >= 60 else 150)
        mem_max = _format_mem_limit(max_rss)
        restart_sec = 10 if max_restarts >= 10 else 5
        start_burst = 3 if max_restarts >= 5 else 5

        rel_path = f"etc/systemd/system/{unit}.service.d/10-coagent-limits.conf"
        before = "\n".join(
            [
                f"# Baseline drop-in state for {unit}.service (unbounded defaults)",
                "[Service]",
                "# CPUQuota= (unset)",
                "# MemoryMax= (unset)",
                "# RestartSec=100ms",
                "# StartLimitBurst=5",
                "",
            ]
        )
        evidence_lines = []
        for r in recs:
            kv = r["kv"]
            parts = [f"pid={r['pid']}"]
            if r["comm"]:
                parts.append(f"comm={r['comm']}")
            if kv.get("cpu_pct") is not None:
                parts.append(f"cpu_pct={kv['cpu_pct']}%")
            if kv.get("rss_gb") is not None:
                parts.append(f"rss_gb={kv['rss_gb']}GB")
            if kv.get("restarts_1h") is not None:
                parts.append(f"restarts_1h={kv['restarts_1h']}")
            if r["raw_unit"] and r["raw_unit"] != unit:
                parts.append(f"cgroup_unit={r['raw_unit']}")
            evidence_lines.append(f"# Evidence {r['ev_id']}: {', '.join(parts)}")

        after_lines = [
            f"# CoAgentOS SysDoctor proposed systemd drop-in for {unit}.service{model_note}",
            *evidence_lines,
            "# Review before deploying to /etc/systemd/system/ and running systemctl daemon-reload.",
            "[Unit]",
            "StartLimitIntervalSec=60s",
            f"StartLimitBurst={start_burst}",
            "",
            "[Service]",
            f"CPUQuota={cpu_quota}%",
            f"MemoryMax={mem_max}",
            "Restart=on-failure",
            f"RestartSec={restart_sec}s",
            "",
        ]
        summary_bits = [
            f"CPUQuota={cpu_quota}%",
            f"MemoryMax={mem_max}",
            f"StartLimitBurst={start_burst}",
        ]
        if max_restarts > 0:
            summary_bits.append(f"restarts_1h={max_restarts}")
        diffs.append(
            build_unified_diff(
                rel_path,
                before,
                "\n".join(after_lines),
                summary=f"限制 {unit}.service 资源与重启风暴（{', '.join(summary_bits)}）",
                risk="confirm",
                language="ini",
            )
        )
    return diffs


def _build_logrotate_diffs(
    board: dict[str, Any],
    path_units: list[tuple[str, str]],
    model_note: str,
) -> list[dict[str, Any]]:
    disk_recs = _extract_domain_records(board, "t_disk", "disk:")
    if not disk_recs:
        return []

    diffs: list[dict[str, Any]] = []
    used_names: set[str] = set()
    for rec in disk_recs:
        kv = rec["kv"]
        mount = kv.get("mount") or rec["ev_id"].split(":", 1)[1] or "/"
        use_pct = _to_float(kv.get("use_pct"))
        inode_pct = _to_float(kv.get("inode_pct"))
        avail_gb = _to_float(kv.get("avail_gb"))
        fs_type = kv.get("fs") or "unknown"

        matched_unit = ""
        for logged_path, unit in path_units:
            if (
                mount == "/"
                or logged_path == mount
                or logged_path.startswith(mount.rstrip("/") + "/")
            ):
                matched_unit = unit
                break

        base_name = _safe_slug(matched_unit or mount, "root-disk")
        name = (
            base_name
            if base_name not in used_names
            else f"{base_name}-{_safe_slug(mount, 'mnt')}"
        )
        used_names.add(name)

        severe = (use_pct is not None and use_pct >= 95.0) or (
            avail_gb is not None and avail_gb <= 0.5
        )
        tight = (
            severe
            or (use_pct is not None and use_pct >= 85.0)
            or (inode_pct is not None and inode_pct >= 85.0)
        )
        freq = "daily" if tight else "weekly"
        rotate = 3 if severe else (5 if tight else 7)
        maxsize = "50M" if severe else ("100M" if tight else "200M")

        if mount == "/var":
            log_glob = (
                f"/var/log/{matched_unit}/*.log" if matched_unit else "/var/log/*.log"
            )
        elif mount == "/":
            log_glob = "/var/log/*.log"
        else:
            log_glob = f"{mount.rstrip('/')}/*.log"

        ev_bits = [f"mount={mount}", f"fs={fs_type}"]
        if use_pct is not None:
            ev_bits.append(f"use_pct={use_pct}%")
        if inode_pct is not None:
            ev_bits.append(f"inode_pct={inode_pct}%")
        if avail_gb is not None:
            ev_bits.append(f"avail_gb={avail_gb}GB")

        rel_path = f"etc/logrotate.d/{name}"
        before = "\n".join(
            [
                f"# Baseline logrotate policy for {name} (unbounded growth risk)",
                f"{log_glob} {{",
                "    weekly",
                "    rotate 14",
                "    missingok",
                "    notifempty",
                "}",
                "",
            ]
        )
        inode_note = (
            f"# Note: high inode usage ({inode_pct}%) — also audit small-file accumulation on {mount}."
            if inode_pct is not None and inode_pct >= 80.0
            else "# Note: non-log data files under this mount still require manual cleanup review."
        )
        after = "\n".join(
            [
                f"# CoAgentOS SysDoctor proposed logrotate policy for {name}{model_note}",
                f"# Evidence {rec['ev_id']}: {', '.join(ev_bits)}",
                inode_note,
                f"{log_glob} {{",
                f"    {freq}",
                f"    rotate {rotate}",
                f"    maxsize {maxsize}",
                "    compress",
                "    delaycompress",
                "    missingok",
                "    notifempty",
                "    copytruncate",
                "}",
                "",
            ]
        )
        diffs.append(
            build_unified_diff(
                rel_path,
                before,
                after,
                summary=f"收紧 {mount} 日志轮转策略（{freq}, rotate={rotate}, maxsize={maxsize}, compress）",
                risk="confirm",
                language="conf",
            )
        )
    return diffs


def _build_sysctl_diff(board: dict[str, Any], model_note: str) -> list[dict[str, Any]]:
    tcp_recs = _extract_domain_records(board, "t_network", "tcp:states")
    port_recs = _extract_domain_records(board, "t_network", "port:")
    if not tcp_recs and not port_recs:
        return []

    max_close_wait = 0
    max_time_wait = 0
    max_conns = 0
    evidence_lines: list[str] = []

    for rec in tcp_recs + port_recs:
        kv = rec["kv"]
        cw = _to_int(kv.get("close_wait")) or 0
        tw = _to_int(kv.get("time_wait")) or 0
        conns = _to_int(kv.get("conns")) or 0
        max_close_wait = max(max_close_wait, cw)
        max_time_wait = max(max_time_wait, tw)
        max_conns = max(max_conns, conns)

        parts = []
        for k in (
            "port",
            "proto",
            "addr",
            "comm",
            "pid",
            "conns",
            "close_wait",
            "fin_wait2",
            "time_wait",
            "established",
        ):
            if kv.get(k) is not None:
                parts.append(f"{k}={kv[k]}")
        if rec["ev_id"].startswith("port:") and "port" not in kv:
            parts.insert(0, f"port={rec['ev_id'].split(':', 1)[1]}")
        evidence_lines.append(
            f"# Evidence {rec['ev_id']}: {', '.join(parts) or _one_line(rec['detail'], 120)}"
        )

    fin_timeout = 15 if (max_time_wait >= 500 or max_close_wait >= 50) else 30
    somaxconn = 4096 if max(max_close_wait, max_conns) >= 100 else 1024
    keepalive_time = 60 if max_close_wait >= 50 else 120
    tw_reuse = 1

    before = "\n".join(
        [
            "# Baseline Linux TCP sysctl defaults",
            "net.ipv4.tcp_fin_timeout = 60",
            "net.ipv4.tcp_tw_reuse = 2",
            "net.core.somaxconn = 128",
            "net.ipv4.tcp_keepalive_time = 7200",
            "net.ipv4.tcp_keepalive_intvl = 75",
            "net.ipv4.tcp_keepalive_probes = 9",
            "",
        ]
    )
    after_lines = [
        f"# CoAgentOS SysDoctor proposed TCP tuning{model_note}",
        *evidence_lines,
    ]
    if max_close_wait > 0:
        after_lines.append(
            f"# Note: CLOSE_WAIT ({max_close_wait}) indicates sockets not closed by the process; pair sysctl with app fix/restart."
        )
    after_lines.extend(
        [
            f"net.ipv4.tcp_fin_timeout = {fin_timeout}",
            f"net.ipv4.tcp_tw_reuse = {tw_reuse}",
            f"net.core.somaxconn = {somaxconn}",
            f"net.ipv4.tcp_keepalive_time = {keepalive_time}",
            "net.ipv4.tcp_keepalive_intvl = 15",
            "net.ipv4.tcp_keepalive_probes = 4",
            "",
        ]
    )
    return [
        build_unified_diff(
            "etc/sysctl.d/99-coagent-tcp.conf",
            before,
            "\n".join(after_lines),
            summary=(
                f"优化 TCP 回收与队列参数（fin_timeout={fin_timeout}, tw_reuse={tw_reuse}, "
                f"somaxconn={somaxconn}, keepalive_time={keepalive_time}s）"
            ),
            risk="confirm",
            language="ini",
        )
    ]


def _build_check_script_diff(
    board: dict[str, Any],
    question: str,
    scenario: str,
    model_note: str,
) -> list[dict[str, Any]]:
    t_diag = board.get("t_diag") or {}
    actions = t_diag.get("actions") or []
    if not isinstance(actions, list) or not actions:
        return []

    raw_actions: list[dict[str, str]] = []
    for action in actions:
        if not isinstance(action, dict):
            continue
        raw_cmd = str(action.get("cmd") or "")
        if "\n" in raw_cmd or "\r" in raw_cmd:
            cmd = raw_cmd.strip()[:240]
            prior_risk = "unverified"
        else:
            cmd = _one_line(raw_cmd, 240)
            prior_risk = str(action.get("risk") or "unverified").strip().lower()
        if not cmd:
            continue
        raw_actions.append(
            {
                "cmd": cmd,
                "purpose": _one_line(str(action.get("purpose") or "核查诊断证据"), 160),
                "for": _one_line(str(action.get("for") or ""), 32),
                "prior_risk": prior_risk,
            }
        )

    if not raw_actions:
        return []

    verdicts = _guard_commands_batch([a["cmd"] for a in raw_actions])
    filtered: list[dict[str, str]] = []
    for act, verdict in zip(raw_actions, verdicts):
        guard_level = str((verdict or {}).get("level") or "unverified").lower()
        # 始终取更严格的等级，防止上游误标 safe 绕过当前校验。
        if (
            act["prior_risk"] == "deny"
            or guard_level == "deny"
            or _DENY_CMD_RE.search(act["cmd"])
        ):
            continue
        if (
            act["prior_risk"] == "unverified"
            or guard_level == "unverified"
            or _UNSAFE_META_RE.search(act["cmd"])
        ):
            final_risk = "unverified"
        elif act["prior_risk"] == "confirm" or guard_level == "confirm":
            final_risk = "confirm"
        elif act["prior_risk"] == "safe" and guard_level == "safe":
            final_risk = "safe"
        else:
            final_risk = "unverified"
        filtered.append({**act, "risk": final_risk})

    if not filtered:
        return []

    slug = _safe_slug(scenario or "diag", "diag")
    rel_path = f"scripts/coagent_check_{slug}.sh"
    verdict_label = _one_line(
        str(
            (board.get("t_review") or {}).get("verdict")
            or t_diag.get("review_verdict")
            or "unknown"
        ),
        32,
    )
    q_line = _one_line(question, 160)
    has_confirm = any(a["risk"] == "confirm" for a in filtered)
    has_unverified = any(a["risk"] == "unverified" for a in filtered)

    usage_note = ""
    if has_confirm and has_unverified:
        usage_note = "   (set RUN_CONFIRM=1 for confirm steps; unverified steps are never auto-run)"
    elif has_confirm:
        usage_note = "   (set RUN_CONFIRM=1 to include confirm steps)"
    elif has_unverified:
        usage_note = "   (unverified steps are printed as comments and never auto-run)"

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"# CoAgentOS SysDoctor read-only/guarded inspection script ({slug}){model_note}",
        f"# Question: {q_line}",
        f"# Review verdict: {verdict_label}",
        f"# Usage: bash {rel_path}{usage_note}",
        "",
    ]
    for rc in (t_diag.get("root_causes") or [])[:3]:
        if isinstance(rc, dict):
            lines.append(
                f"# Root cause {rc.get('id', '?')} (conf={rc.get('confidence', '?')}): {_one_line(str(rc.get('summary') or ''), 160)}"
            )
    lines.append("")

    for idx, act in enumerate(filtered, 1):
        tag = f" [{act['for']}]" if act["for"] else ""
        lines.append(f"# [{idx}]{tag} {act['purpose']}")
        lines.append(f"# risk: {act['risk']}")
        label = _shell_single_quote(f"[{idx}] ({act['risk']}) {act['purpose']}")
        if act["risk"] == "safe":
            lines.append(f"printf '\\n=== %s ===\\n' {label}")
            lines.append(act["cmd"])
        elif act["risk"] == "confirm":
            lines.append('if [[ "${RUN_CONFIRM:-0}" == "1" ]]; then')
            lines.append(f"  printf '\\n=== %s ===\\n' {label}")
            lines.append(f"  {act['cmd']}")
            lines.append("else")
            lines.append(
                f"  printf '\\n=== %s [SKIP: set RUN_CONFIRM=1] ===\\n' {label}"
            )
            lines.append(f"  printf '  %s\\n' {_shell_single_quote(act['cmd'])}")
            lines.append("fi")
        else:
            # unverified 命令绝不自动执行，即使设置了 RUN_CONFIRM=1 也仅打印提示。
            lines.append(
                f"printf '\\n=== %s [MANUAL ONLY: unverified, never auto-run] ===\\n' {label}"
            )
            lines.append(f"printf '  # %s\\n' {_shell_single_quote(act['cmd'])}")
        lines.append("")

    script_risk = (
        "unverified" if has_unverified else ("confirm" if has_confirm else "safe")
    )
    return [
        build_unified_diff(
            rel_path,
            "",
            "\n".join(lines),
            summary=f"生成只读/受保护排查脚本（{len(filtered)} 条审查后建议命令，已排除 deny，unverified 永不自动执行）",
            risk=script_risk,
            language="bash",
            source="template",
        )
    ]


def generate_remediation_diffs(
    board: dict[str, Any],
    question: str,
    scenario: str = "",
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically generate evidence-grounded remediation patch proposals from a board."""
    del config  # 模板补丁不调用 LLM，不再把模型名写入生成文件头以免误导。
    if not isinstance(board, dict):
        return []
    t_diag = board.get("t_diag") or {}
    domain_findings = [
        f
        for tid in ("t_resource", "t_disk", "t_network", "t_log")
        for f in ((board.get(tid) or {}).get("findings") or [])
    ]
    if t_diag.get("healthy") is True and not domain_findings:
        return []
    if (
        not domain_findings
        and not (t_diag.get("root_causes") or [])
        and not (t_diag.get("actions") or [])
    ):
        return []

    source_note = " | source=template"
    pid_to_unit, path_units = _collect_entity_hints(board)

    diffs: list[dict[str, Any]] = []
    diffs.extend(_build_systemd_diffs(board, pid_to_unit, source_note))
    diffs.extend(_build_logrotate_diffs(board, path_units, source_note))
    diffs.extend(_build_sysctl_diff(board, source_note))
    diffs.extend(_build_check_script_diff(board, question, scenario, source_note))
    return diffs


def _load_manifest(sandbox_root: Path) -> dict[str, dict[str, Any]]:
    manifest_path = sandbox_root / _MANIFEST_NAME
    if not manifest_path.is_file():
        return {}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _save_manifest(sandbox_root: Path, manifest: dict[str, dict[str, Any]]) -> None:
    manifest_path = sandbox_root / _MANIFEST_NAME
    payload = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    _atomic_write_bytes(manifest_path, payload)


def apply_patch_to_sandbox(
    sandbox_root: Path | str, diff_obj: dict[str, Any]
) -> dict[str, Any]:
    """Write diff_obj['after'] strictly under sandbox_root with SagaLLM pre-write snapshots."""
    if not isinstance(diff_obj, dict):
        raise ValueError("diff_obj must be a dictionary.")
    if str(diff_obj.get("risk") or "").lower() == "deny":
        raise ValueError("Refusing to apply patch with risk='deny'.")
    rel_path = diff_obj.get("path")
    after = diff_obj.get("after")
    if not isinstance(rel_path, str) or not isinstance(after, str):
        raise ValueError("diff_obj requires string 'path' and 'after' fields.")

    root_path = Path(sandbox_root).resolve()
    root_path.mkdir(parents=True, exist_ok=True)
    target = safe_resolve(root_path, rel_path)
    norm_path = target.relative_to(root_path).as_posix()

    manifest = _load_manifest(root_path)
    prev_entry = (
        manifest.get(norm_path) if isinstance(manifest.get(norm_path), dict) else None
    )
    history = list((prev_entry or {}).get("history") or [])

    # 记录写前快照（存在状态、SHA-256 与备份文件），支持一键原子回滚。
    prev_existed = target.is_file()
    prev_sha256 = ""
    prev_snapshot = ""
    if prev_existed:
        prev_bytes = target.read_bytes()
        prev_sha256 = _sha256_bytes(prev_bytes)
        snap_dir = root_path / _SNAPSHOTS_DIR
        snap_dir.mkdir(parents=True, exist_ok=True)
        prev_snapshot = f"{uuid.uuid4().hex}.bak"
        _atomic_write_bytes(snap_dir / prev_snapshot, prev_bytes)

    content = after.replace("\r\n", "\n")
    new_bytes = content.encode("utf-8")
    new_sha256 = _sha256_bytes(new_bytes)
    _atomic_write_bytes(target, new_bytes)

    applied_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    history.append(
        {
            "applied_at": applied_at,
            "prev_existed": prev_existed,
            "prev_sha256": prev_sha256,
            "prev_snapshot": prev_snapshot,
            "new_sha256": new_sha256,
        }
    )
    manifest[norm_path] = {
        "applied_at": applied_at,
        "summary": str(diff_obj.get("summary") or ""),
        "risk": str(diff_obj.get("risk") or "confirm"),
        "source": str(diff_obj.get("source") or "template"),
        "language": str(diff_obj.get("language") or _detect_language(norm_path)),
        "added": int(diff_obj.get("added") or 0),
        "removed": int(diff_obj.get("removed") or 0),
        "sha256": new_sha256,
        "prev_existed": prev_existed,
        "prev_sha256": prev_sha256,
        "prev_snapshot": prev_snapshot,
        "history": history[-16:],
    }
    _save_manifest(root_path, manifest)

    return {
        "ok": True,
        "path": norm_path,
        "applied_at": applied_at,
        "bytes": len(new_bytes),
        "sha256": new_sha256,
        "prev_existed": prev_existed,
        "prev_sha256": prev_sha256,
        "sandbox_path": str(target),
    }


def _find_usable_bash() -> str | None:
    """定位可用于 `bash -n` 静态语法检查的 bash，跳过 Windows System32 WSL 占位符。"""
    if os.name == "nt":
        for candidate in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ):
            if Path(candidate).is_file():
                return candidate
        found = shutil.which("bash")
        if (
            found
            and "system32" not in found.lower()
            and "windowsapps" not in found.lower()
        ):
            return found
        return None
    return shutil.which("bash")


def verify_sandbox(sandbox_root: Path | str) -> dict[str, Any]:
    """对沙盒内补丁文件执行只读静态语法校验（不执行任何补丁脚本）。"""
    root_path = Path(sandbox_root).resolve()
    files = list_sandbox_files(root_path)
    bash_bin = _find_usable_bash()
    checks: list[dict[str, Any]] = []

    for item in files:
        rel_path = item["path"]
        target = safe_resolve(root_path, rel_path)
        suffix = target.suffix.lower()
        norm_lower = rel_path.lower()

        if suffix in (".sh", ".bash"):
            if not bash_bin:
                checks.append(
                    {
                        "path": rel_path,
                        "verifier": "bash -n",
                        "status": "skip",
                        "detail": "当前环境未找到可用 bash",
                    }
                )
                continue
            try:
                proc = subprocess.run(
                    [bash_bin, "-n", str(target)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5.0,
                    check=False,
                )
                ok = proc.returncode == 0
                detail = (
                    (proc.stderr or proc.stdout or "").strip()[:240]
                    if not ok
                    else "语法检查通过"
                )
                checks.append(
                    {
                        "path": rel_path,
                        "verifier": "bash -n",
                        "status": "pass" if ok else "fail",
                        "detail": detail,
                    }
                )
            except Exception as exc:
                checks.append(
                    {
                        "path": rel_path,
                        "verifier": "bash -n",
                        "status": "skip",
                        "detail": str(exc)[:200],
                    }
                )
        elif suffix == ".py":
            try:
                with tempfile.TemporaryDirectory() as tmpd:
                    py_compile.compile(
                        str(target), cfile=os.path.join(tmpd, "out.pyc"), doraise=True
                    )
                checks.append(
                    {
                        "path": rel_path,
                        "verifier": "py_compile",
                        "status": "pass",
                        "detail": "语法检查通过",
                    }
                )
            except py_compile.PyCompileError as exc:
                checks.append(
                    {
                        "path": rel_path,
                        "verifier": "py_compile",
                        "status": "fail",
                        "detail": str(exc)[:240],
                    }
                )
        elif suffix in (".yaml", ".yml"):
            try:
                import yaml

                yaml.safe_load(target.read_text(encoding="utf-8"))
                checks.append(
                    {
                        "path": rel_path,
                        "verifier": "yaml.safe_load",
                        "status": "pass",
                        "detail": "YAML 解析通过",
                    }
                )
            except Exception as exc:
                checks.append(
                    {
                        "path": rel_path,
                        "verifier": "yaml.safe_load",
                        "status": "fail",
                        "detail": str(exc)[:240],
                    }
                )
        elif suffix == ".json":
            try:
                json.loads(target.read_text(encoding="utf-8"))
                checks.append(
                    {
                        "path": rel_path,
                        "verifier": "json.loads",
                        "status": "pass",
                        "detail": "JSON 解析通过",
                    }
                )
            except Exception as exc:
                checks.append(
                    {
                        "path": rel_path,
                        "verifier": "json.loads",
                        "status": "fail",
                        "detail": str(exc)[:240],
                    }
                )
        elif "logrotate.d/" in norm_lower:
            txt = target.read_text(encoding="utf-8", errors="replace")
            balance = txt.count("{") - txt.count("}")
            ok = balance == 0
            checks.append(
                {
                    "path": rel_path,
                    "verifier": "logrotate-braces",
                    "status": "pass" if ok else "fail",
                    "detail": "花括号配对通过"
                    if ok
                    else f"花括号不配对（差值 {balance}）",
                }
            )
        elif suffix in (".conf", ".service", ".ini", ".cfg"):
            txt = target.read_text(encoding="utf-8", errors="replace")
            bad = [
                ln
                for ln in txt.splitlines()
                if ln.strip()
                and not ln.lstrip().startswith(("#", ";", "["))
                and "=" not in ln
            ]
            ok = not bad
            checks.append(
                {
                    "path": rel_path,
                    "verifier": "ini-kv",
                    "status": "pass" if ok else "fail",
                    "detail": "键值格式检查通过"
                    if ok
                    else f"存在非键值行：{bad[0][:120]}",
                }
            )
        else:
            checks.append(
                {
                    "path": rel_path,
                    "verifier": "none",
                    "status": "skip",
                    "detail": "无静态校验器",
                }
            )

    passed = sum(1 for c in checks if c["status"] == "pass")
    failed = sum(1 for c in checks if c["status"] == "fail")
    skipped = sum(1 for c in checks if c["status"] == "skip")
    return {
        "ok": failed == 0,
        "total": len(checks),
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "checks": checks,
    }


def _prune_empty_parents(path: Path, root: Path) -> None:
    cur = path.parent
    while cur != root and cur.is_relative_to(root):
        try:
            if any(cur.iterdir()):
                break
            cur.rmdir()
        except OSError:
            break
        cur = cur.parent


def rollback_sandbox(
    sandbox_root: Path | str, path: str | None = None
) -> dict[str, Any]:
    """SagaLLM 一键原子回滚：恢复写前快照或删除新建沙盒文件。"""
    root_path = Path(sandbox_root).resolve()
    if not root_path.is_dir():
        return {"ok": True, "restored": [], "deleted": [], "errors": [], "files": []}

    manifest = _load_manifest(root_path)
    snap_dir = (root_path / _SNAPSHOTS_DIR).resolve()
    targets: list[str]
    if path:
        norm = safe_resolve(root_path, path).relative_to(root_path).as_posix()
        targets = [norm] if norm in manifest else []
        if not targets:
            return {
                "ok": False,
                "restored": [],
                "deleted": [],
                "errors": [f"清单中未找到补丁快照：{norm}"],
                "files": list_sandbox_files(root_path),
            }
    else:
        targets = sorted(
            manifest.keys(),
            key=lambda k: str((manifest.get(k) or {}).get("applied_at") or ""),
            reverse=True,
        )

    restored: list[str] = []
    deleted: list[str] = []
    errors: list[str] = []

    for norm_path in targets:
        meta = manifest.get(norm_path)
        if not isinstance(meta, dict):
            continue
        try:
            target = safe_resolve(root_path, norm_path)
            history = list(meta.get("history") or [])
            step = history.pop() if history else meta
            prev_existed = bool(step.get("prev_existed", False))
            prev_snapshot = str(step.get("prev_snapshot") or "")
            prev_sha256 = str(step.get("prev_sha256") or "")

            if prev_existed:
                if (
                    not prev_snapshot
                    or "/" in prev_snapshot
                    or "\\" in prev_snapshot
                    or ".." in prev_snapshot
                ):
                    raise ValueError(f"快照标识非法: {prev_snapshot!r}")
                snap_file = (snap_dir / prev_snapshot).resolve()
                if not snap_file.is_relative_to(snap_dir) or not snap_file.is_file():
                    raise FileNotFoundError(f"缺失写前快照文件: {prev_snapshot}")
                prev_bytes = snap_file.read_bytes()
                if prev_sha256 and _sha256_bytes(prev_bytes) != prev_sha256:
                    raise ValueError(f"快照 SHA-256 校验失败: {norm_path}")
                _atomic_write_bytes(target, prev_bytes)
                snap_file.unlink(missing_ok=True)
                restored.append(norm_path)
                if history:
                    last = history[-1]
                    meta.update(
                        {
                            "applied_at": last.get("applied_at", ""),
                            "sha256": last.get("new_sha256", prev_sha256),
                            "prev_existed": last.get("prev_existed", False),
                            "prev_sha256": last.get("prev_sha256", ""),
                            "prev_snapshot": last.get("prev_snapshot", ""),
                            "history": history,
                        }
                    )
                else:
                    manifest.pop(norm_path, None)
            else:
                if target.exists():
                    target.unlink()
                    _prune_empty_parents(target, root_path)
                deleted.append(norm_path)
                manifest.pop(norm_path, None)
        except Exception as exc:
            errors.append(f"{norm_path}: {exc}")

    _save_manifest(root_path, manifest)
    if snap_dir.is_dir():
        try:
            if not any(snap_dir.iterdir()):
                snap_dir.rmdir()
        except OSError:
            pass

    return {
        "ok": not errors,
        "restored": restored,
        "deleted": deleted,
        "errors": errors,
        "files": list_sandbox_files(root_path),
    }


def read_workspace_file(
    repo_root: Path | str, rel_path: str, max_chars: int = 30000
) -> dict[str, Any]:
    """Read a workspace file safely with traversal, symlink, secret, and size guards."""
    root_path = Path(repo_root).resolve()
    target = safe_resolve(root_path, rel_path)
    norm_path = target.relative_to(root_path).as_posix()
    if not target.exists():
        raise FileNotFoundError(f"File not found: {norm_path}")
    if not target.is_file():
        raise ValueError(f"Not a regular file: {norm_path}")

    limit = max(1, int(max_chars))
    size_bytes = target.stat().st_size
    read_cap = min(size_bytes, limit * 4 + 1024)
    with target.open("rb") as fh:
        raw = fh.read(read_cap)
    if b"\x00" in raw[:4096]:
        raise ValueError(f"Binary file cannot be previewed as text: {norm_path}")

    decoded = raw.decode("utf-8", errors="replace")
    truncated = len(decoded) > limit or size_bytes > read_cap
    content = decoded[:limit]
    total_lines = decoded.count("\n") + (
        1 if decoded and not decoded.endswith("\n") else 0
    )
    return {
        "path": norm_path,
        "language": _detect_language(norm_path),
        "content": content,
        "truncated": truncated,
        "size_bytes": size_bytes,
        "total_lines": total_lines,
    }


def list_sandbox_files(sandbox_root: Path | str) -> list[dict[str, Any]]:
    """List staged/applied patch files under sandbox_root enriched with manifest metadata."""
    root_path = Path(sandbox_root).resolve()
    if not root_path.is_dir():
        return []

    manifest = _load_manifest(root_path)
    items: list[dict[str, Any]] = []
    for path in sorted(root_path.rglob("*")):
        if (
            not path.is_file()
            or path.name == _MANIFEST_NAME
            or path.name == f"{_MANIFEST_NAME}.tmp"
        ):
            continue
        if path.name.startswith(f".{_MANIFEST_NAME}.") and path.name.endswith(".tmp"):
            continue
        try:
            resolved = path.resolve()
            if not resolved.is_relative_to(root_path):
                continue
            rel_parts = resolved.relative_to(root_path).parts
            if _SNAPSHOTS_DIR in rel_parts:
                continue
            if _is_secret_parts(rel_parts):
                continue
            norm_path = "/".join(rel_parts)
        except Exception:
            continue
        stat = path.stat()
        meta = manifest.get(norm_path) or {}
        items.append(
            {
                "path": norm_path,
                "size_bytes": stat.st_size,
                "language": meta.get("language") or _detect_language(norm_path),
                "applied_at": meta.get("applied_at") or "",
                "summary": meta.get("summary") or "",
                "risk": meta.get("risk") or "confirm",
                "source": meta.get("source") or "template",
                "sha256": meta.get("sha256") or "",
                "has_snapshot": bool(
                    meta.get("history") or meta.get("prev_existed") is not None
                ),
                "added": int(meta.get("added") or 0),
                "removed": int(meta.get("removed") or 0),
                "mtime": stat.st_mtime,
            }
        )
    return sorted(items, key=lambda d: d["path"])
