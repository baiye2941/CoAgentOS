"""有界持久化运维经验手册（灵感源自 ACE, arXiv:2510.04618）。

仅保存操作员侧的可选排查建议与历史命中置信度，绝不参与或替代探针证据生成；
采用同目录临时文件 + 原子替换落盘，内置条目上限与时间衰减淘汰。
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_COAGENT_DIR = Path(
    os.environ.get("COAGENT_DIR") or (_DEFAULT_REPO_ROOT / ".coagent")
)
DEFAULT_PLAYBOOK_PATH = _DEFAULT_COAGENT_DIR / "playbook.json"


class PlaybookStore:
    """线程安全的轻量经验条目存储（默认 `.coagent/playbook.json`）。"""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_entries: int = 40,
        half_life_days: float = 30.0,
    ) -> None:
        if path is not None:
            self.path = Path(path)
        else:
            custom_pb = os.environ.get("COAGENT_PLAYBOOK_PATH", "").strip()
            if custom_pb:
                self.path = Path(custom_pb)
            else:
                coagent_dir = Path(
                    os.environ.get("COAGENT_DIR") or (_DEFAULT_REPO_ROOT / ".coagent")
                )
                self.path = coagent_dir / "playbook.json"
        self.max_entries = max(1, int(max_entries))
        self.half_life_s = max(1.0, float(half_life_days) * 86400.0)
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            # 损坏文件不阻塞诊断主链路，按空手册启动
            self._entries = {}
            return
        raw_entries = data.get("entries") if isinstance(data, dict) else None
        if isinstance(raw_entries, dict):
            self._entries = {
                str(k): v for k, v in raw_entries.items() if isinstance(v, dict)
            }
        elif isinstance(raw_entries, list):
            for item in raw_entries:
                if isinstance(item, dict) and item.get("id"):
                    self._entries[str(item["id"])] = item

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "updated_at": time.time(),
            "entries": self._entries,
        }
        raw = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".playbook-",
            suffix=".tmp",
            dir=str(self.path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _effective_confidence(self, entry: dict[str, Any], now: float) -> float:
        base_conf = float(entry.get("confidence", 0.5))
        last_ts = float(entry.get("updated_at", now))
        age_s = max(0.0, now - last_ts)
        # 指数半衰期衰减：久未验证的经验自然让位给近期有效建议
        decay = 0.5 ** (age_s / self.half_life_s)
        return max(0.0, min(1.0, base_conf * decay))

    def _prune(self, now: float) -> None:
        if len(self._entries) <= self.max_entries:
            return
        ranked = sorted(
            self._entries.items(),
            key=lambda kv: (
                self._effective_confidence(kv[1], now),
                float(kv[1].get("updated_at", 0.0)),
            ),
            reverse=True,
        )
        self._entries = dict(ranked[: self.max_entries])

    def record_outcome(
        self,
        domain: str,
        tip: str,
        *,
        helpful: bool,
        evidence_key: str = "",
        entry_id: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """记录一条运维经验的反馈结果（EMA 更新置信度并持久化）。

        ``tip`` 仅作为展示性建议，不得包含伪造的探针输出或凭据。
        """
        clean_domain = str(domain or "general").strip().lower()[:32]
        clean_tip = str(tip or "").strip()[:240]
        if not clean_tip:
            raise ValueError("playbook tip 不能为空")
        ts = time.time() if now is None else float(now)
        key = (entry_id or f"{clean_domain}:{evidence_key or clean_tip[:48]}").strip()[
            :96
        ]

        with self._lock:
            existing = self._entries.get(key)
            if existing is None:
                entry = {
                    "id": key,
                    "domain": clean_domain,
                    "tip": clean_tip,
                    "evidence_key": str(evidence_key or "")[:64],
                    "hits": 1 if helpful else 0,
                    "misses": 0 if helpful else 1,
                    "confidence": 0.65 if helpful else 0.35,
                    "updated_at": ts,
                    "advisory_only": True,
                }
            else:
                prev_eff = self._effective_confidence(existing, ts)
                target = 1.0 if helpful else 0.0
                # 轻量指数滑动平均（α=0.35），单次误报不会直接覆盖长期积累
                new_conf = round(0.65 * prev_eff + 0.35 * target, 4)
                entry = {
                    **existing,
                    "domain": clean_domain,
                    "tip": clean_tip,
                    "evidence_key": str(
                        evidence_key or existing.get("evidence_key") or ""
                    )[:64],
                    "hits": int(existing.get("hits", 0)) + (1 if helpful else 0),
                    "misses": int(existing.get("misses", 0)) + (0 if helpful else 1),
                    "confidence": max(0.05, min(0.99, new_conf)),
                    "updated_at": ts,
                    "advisory_only": True,
                }
            self._entries[key] = entry
            self._prune(ts)
            self._save()
            return dict(entry)

    def top_tips(
        self,
        domain: str,
        limit: int = 3,
        *,
        min_confidence: float = 0.2,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """按衰减后置信度返回指定领域的 Top-N 建议（仅 advisory_only）。"""
        clean_domain = str(domain or "").strip().lower()
        ts = time.time() if now is None else float(now)
        max_n = max(0, int(limit))
        if max_n == 0:
            return []

        with self._lock:
            scored: list[tuple[float, float, dict[str, Any]]] = []
            for entry in self._entries.values():
                if (
                    clean_domain
                    and str(entry.get("domain", "")).lower() != clean_domain
                ):
                    continue
                eff = self._effective_confidence(entry, ts)
                if eff < min_confidence:
                    continue
                item = dict(entry)
                item["effective_confidence"] = round(eff, 4)
                scored.append((eff, float(entry.get("updated_at", 0.0)), item))
            scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
            return [row[2] for row in scored[:max_n]]

    def list_entries(self) -> list[dict[str, Any]]:
        """返回当前全部条目快照（按更新时间倒序）。"""
        with self._lock:
            return sorted(
                (dict(v) for v in self._entries.values()),
                key=lambda item: float(item.get("updated_at", 0.0)),
                reverse=True,
            )
