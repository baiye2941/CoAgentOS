"""FIFOScheduler 策略（fifo / hrrn_prefix）与 ACE 风格 PlaybookStore 的轻量单线程单测。"""

import importlib.util
import queue
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sysdoctor"))
sys.path.insert(0, str(ROOT / "Cerebrum"))

from sysdoctor_core.context_playbook import PlaybookStore


def _load_fifo_scheduler():
    """直接按路径加载 AIOS fifo_scheduler.py，无需运行期 config.yaml 或重依赖。"""
    stub_modules = [
        "aios.hooks",
        "aios.hooks.types",
        "aios.hooks.types.llm",
        "aios.hooks.types.memory",
        "aios.hooks.types.tool",
        "aios.hooks.types.storage",
        "aios.memory",
        "aios.memory.manager",
        "aios.storage",
        "aios.storage.storage",
        "aios.llm_core",
        "aios.llm_core.adapter",
        "aios.tool",
        "aios.tool.manager",
        "aios.utils",
        "aios.utils.logger",
    ]
    saved = {
        name: sys.modules.get(name)
        for name in stub_modules
        + ["aios.scheduler", "aios.scheduler.base", "aios.scheduler.fifo_scheduler"]
    }
    try:
        for name in stub_modules:
            if name not in sys.modules:
                mod = types.ModuleType(name)
                mod.__path__ = []
                sys.modules[name] = mod
        for name, sym in [
            ("aios.hooks.types.llm", "LLMRequestQueueGetMessage"),
            ("aios.hooks.types.memory", "MemoryRequestQueueGetMessage"),
            ("aios.hooks.types.tool", "ToolRequestQueueGetMessage"),
            ("aios.hooks.types.storage", "StorageRequestQueueGetMessage"),
            ("aios.memory.manager", "MemoryManager"),
            ("aios.storage.storage", "StorageManager"),
            ("aios.llm_core.adapter", "LLMAdapter"),
            ("aios.tool.manager", "ToolManager"),
        ]:
            setattr(sys.modules[name], sym, object)

        class _DummyLogger:
            def __init__(self, *args):
                pass

            def log(self, *args):
                pass

        sys.modules["aios.utils.logger"].SchedulerLogger = _DummyLogger

        sched_pkg = types.ModuleType("aios.scheduler")
        sched_pkg.__path__ = [str(ROOT / "AIOS" / "aios" / "scheduler")]
        sys.modules["aios.scheduler"] = sched_pkg

        for mod_name, file_name in (
            ("aios.scheduler.base", "base.py"),
            ("aios.scheduler.fifo_scheduler", "fifo_scheduler.py"),
        ):
            spec = importlib.util.spec_from_file_location(
                mod_name,
                str(ROOT / "AIOS" / "aios" / "scheduler" / file_name),
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)

        return sys.modules["aios.scheduler.fifo_scheduler"].FIFOScheduler
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


FIFOScheduler = _load_fifo_scheduler()


class _FakeSyscall:
    def __init__(
        self,
        name: str,
        *,
        sys_prompt: str = "",
        max_tokens: int = 200,
        created_time: float | None = None,
    ):
        self.agent_name = name
        self.event = threading.Event()
        self.status = None
        self.response = None
        self.start_time = None
        self.end_time = None
        self._created = time.time() if created_time is None else created_time
        self.query = SimpleNamespace(
            messages=[{"role": "system", "content": sys_prompt}] if sys_prompt else [],
            max_new_tokens=max_tokens,
        )

    def get_created_time(self):
        return self._created

    def set_status(self, s):
        self.status = s

    def set_response(self, r):
        self.response = r

    def set_start_time(self, t):
        self.start_time = t

    def set_end_time(self, t):
        self.end_time = t

    def get_pid(self):
        return 1


def _make_scheduler(policy: str | None = None, prefix_ttl_s: float = 30.0):
    q = queue.Queue()
    sched = FIFOScheduler(
        llm=SimpleNamespace(execute_llm_syscalls=lambda batch: None),
        memory_manager=None,
        storage_manager=None,
        tool_manager=None,
        log_mode="console",
        get_llm_syscall=q.get,
        get_memory_syscall=lambda: (_ for _ in ()).throw(queue.Empty()),
        get_storage_syscall=lambda: (_ for _ in ()).throw(queue.Empty()),
        get_tool_syscall=lambda: (_ for _ in ()).throw(queue.Empty()),
        policy=policy,
        prefix_ttl_s=prefix_ttl_s,
    )
    return sched


def test_default_fifo_policy_preserves_arrival_order():
    """默认 fifo 策略必须保持严格到达顺序，不重排批内请求。"""
    sched = _make_scheduler()
    try:
        assert sched.policy == "fifo"
        now = time.time()
        s_long = _FakeSyscall("long", sys_prompt="A", max_tokens=2000, created_time=now)
        s_short = _FakeSyscall("short", sys_prompt="B", max_tokens=50, created_time=now)
        ordered = sched._order_batch([s_long, s_short], now_mono=10.0, now_wall=now)
        assert [s.agent_name for s in ordered] == ["long", "short"]
        stats = sched.scheduler_stats()
        assert stats["policy"] == "fifo"
        assert stats["prefix_affinity_hits"] == 0
    finally:
        sched.stop()


def test_hrrn_prefix_prioritizes_short_and_warm_prefix_without_starvation():
    """hrrn_prefix 优先短请求与 TTL 内热前缀，并对超龄等待请求防饿死提权。"""
    sched = _make_scheduler(policy="hrrn_prefix", prefix_ttl_s=30.0)
    try:
        now = time.time()
        # 1) 同等待时长下，短作业 HRRN 高于长作业
        s_long = _FakeSyscall(
            "long", sys_prompt="shared-a", max_tokens=2000, created_time=now - 0.5
        )
        s_short = _FakeSyscall(
            "short", sys_prompt="shared-a", max_tokens=100, created_time=now - 0.5
        )
        first = sched._order_batch([s_long, s_short], now_mono=100.0, now_wall=now)
        assert [s.agent_name for s in first] == ["short", "long"]

        # 2) TTL 内再次出现同前缀请求，应命中前缀亲和并压过同成本冷前缀请求
        s_cold = _FakeSyscall(
            "cold", sys_prompt="cold-b", max_tokens=200, created_time=now - 0.2
        )
        s_warm = _FakeSyscall(
            "warm", sys_prompt="shared-a", max_tokens=200, created_time=now - 0.2
        )
        second = sched._order_batch([s_cold, s_warm], now_mono=105.0, now_wall=now)
        assert [s.agent_name for s in second] == ["warm", "cold"]
        assert sched.scheduler_stats()["prefix_affinity_hits"] >= 1

        # 3) 超长等待（15s）的冷长作业必须靠 aging 压过刚到的热短作业，避免饿死
        s_fresh_warm = _FakeSyscall(
            "fresh_warm", sys_prompt="shared-a", max_tokens=100, created_time=now - 0.05
        )
        s_starving = _FakeSyscall(
            "starving", sys_prompt="cold-c", max_tokens=2000, created_time=now - 15.0
        )
        third = sched._order_batch(
            [s_fresh_warm, s_starving], now_mono=106.0, now_wall=now
        )
        assert third[0].agent_name == "starving"

        # 4) 执行批后 scheduler_stats 记录完成数与平均排队等待时间
        sched._execute_batch_syscalls(
            [_FakeSyscall("done1", created_time=now - 0.05)],
            lambda batch: None,
            "LLM",
        )
        stats = sched.scheduler_stats()
        assert stats["policy"] == "hrrn_prefix"
        assert stats["requests_completed"] == 1
        assert stats["avg_queue_wait_ms"] >= 0.0
    finally:
        sched.stop()


def test_hrrn_prefix_ttl_expiry_drops_stale_prefix():
    """超过 prefix_ttl_s 后旧前缀不得继续计为命中。"""
    sched = _make_scheduler(policy="hrrn_prefix", prefix_ttl_s=5.0)
    try:
        now = time.time()
        sched._order_batch(
            [
                _FakeSyscall("a", sys_prompt="p1", created_time=now),
                _FakeSyscall("b", sys_prompt="p2", created_time=now),
            ],
            now_mono=10.0,
            now_wall=now,
        )
        before_hits = sched.scheduler_stats()["prefix_affinity_hits"]
        sched._order_batch(
            [
                _FakeSyscall("c", sys_prompt="p1", created_time=now),
                _FakeSyscall("d", sys_prompt="p3", created_time=now),
            ],
            now_mono=20.0,  # 超过 5s TTL
            now_wall=now,
        )
        assert sched.scheduler_stats()["prefix_affinity_hits"] == before_hits
    finally:
        sched.stop()


def test_invalid_policy_env_falls_back_to_fifo(monkeypatch):
    monkeypatch.setenv("AIOS_SCHEDULER_POLICY", "unknown_policy")
    sched = _make_scheduler(policy=None)
    try:
        assert sched.policy == "fifo"
    finally:
        sched.stop()


def test_playbook_persistence_bounds_and_decay(tmp_path):
    """PlaybookStore 应支持原子持久化、max_entries 上限裁剪与时间半衰期衰减。"""
    pb_path = tmp_path / "playbook.json"
    store = PlaybookStore(pb_path, max_entries=3, half_life_days=10.0)
    t0 = 1_700_000_000.0

    store.record_outcome(
        "disk", "检查 inode 使用率 df -i", helpful=True, evidence_key="inode", now=t0
    )
    store.record_outcome(
        "disk",
        "检查 lsof deleted 文件",
        helpful=True,
        evidence_key="deleted",
        now=t0 + 1,
    )
    store.record_outcome(
        "log",
        "先看最近 10 分钟错误模板",
        helpful=True,
        evidence_key="recent_log",
        now=t0 + 2,
    )
    store.record_outcome(
        "network",
        "排查 CLOSE-WAIT 对端超时",
        helpful=True,
        evidence_key="close_wait",
        now=t0 + 3,
    )

    # 超过 max_entries=3 时只保留 3 条
    assert len(store.list_entries()) == 3

    # 新实例重新加载持久化文件
    reloaded = PlaybookStore(pb_path, max_entries=3, half_life_days=10.0)
    tips_now = reloaded.top_tips("disk", limit=3, now=t0 + 10)
    assert tips_now and all(item["advisory_only"] is True for item in tips_now)

    # 经过 20 天（2 个半衰期）后置信度衰减到约 1/4
    tips_later = reloaded.top_tips(
        "disk", limit=3, min_confidence=0.0, now=t0 + 20 * 86400.0
    )
    assert (
        tips_later[0]["effective_confidence"]
        < tips_now[0]["effective_confidence"] * 0.35
    )

    # 损坏 JSON 文件时应安全回退为空手册而非抛异常
    pb_path.write_text("{broken json", encoding="utf-8")
    broken_ok = PlaybookStore(pb_path)
    assert broken_ok.list_entries() == []


def test_diagnoser_playbook_opt_in_advisory_only(tmp_path, monkeypatch):
    """SD_USE_PLAYBOOK=1 时 Diagnoser 应按 COAGENT_DIR 读取/记录建议型条目，默认关闭不影响行为。"""
    from agents.diagnoser.entry import DiagnoserAgent
    from sysdoctor_core.bus import Bus, Msg

    monkeypatch.setenv("COAGENT_DIR", str(tmp_path))
    monkeypatch.delenv("COAGENT_PLAYBOOK_PATH", raising=False)
    store = PlaybookStore()
    assert store.path == tmp_path / "playbook.json"
    store.record_outcome(
        "disk", "确认挂载点 inode df -i", helpful=True, evidence_key="inode"
    )

    upstream = {
        "t_disk": {
            "status": "ok",
            "findings": [
                {
                    "severity": "high",
                    "title": "disk full",
                    "detail": "mount=/data; used=98%",
                    "evidence": ["disk:/data"],
                }
            ],
            "evidence_map": {"disk:/data": ["path:/data/logs"]},
        },
        "t_log": {
            "status": "ok",
            "findings": [
                {
                    "severity": "high",
                    "title": "io error",
                    "detail": "comm=app; path=/data/logs/err.log",
                    "evidence": ["log:t1"],
                }
            ],
            "evidence_map": {"log:t1": ["path:/data/logs/err.log"]},
        },
    }

    # 默认关闭：不附加 playbook_tips
    monkeypatch.delenv("SD_USE_PLAYBOOK", raising=False)
    diag_off = DiagnoserAgent("diagnoser", bus=Bus(str(tmp_path / "trace_off.jsonl")))
    res_off = diag_off.diagnose(upstream, question="磁盘满了")
    assert res_off["status"] == "ok"
    assert "playbook_tips" not in res_off

    # 开启后：附加 advisory_only 提示且不改动硬证据；approve 时记录建议型动作
    monkeypatch.setenv("SD_USE_PLAYBOOK", "1")
    bus_on = Bus(str(tmp_path / "trace_on.jsonl"))
    diag_on = DiagnoserAgent("diagnoser", bus=bus_on)
    res_on = diag_on.diagnose(upstream, question="磁盘满了")
    assert res_on["status"] == "ok"
    assert res_on["root_causes"] == res_off["root_causes"]
    assert res_on.get("playbook_tips") and all(
        t["advisory_only"] is True for t in res_on["playbook_tips"]
    )

    bus_on.put_result("t_diag", res_on)
    approve_res = diag_on.handle(
        Msg("reviewer", "diagnoser", "approve", {"verdict": "approve", "notes": []})
    )
    assert approve_res == {"status": "ok", "approved": True}
    assert len(PlaybookStore().list_entries()) >= 2
