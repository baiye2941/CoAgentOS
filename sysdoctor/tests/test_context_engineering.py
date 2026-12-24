"""上下文工程、优先级打包与真实 KV 缓存遥测的单元测试。"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.diagnoser.entry import DiagnoserAgent
from sysdoctor_core import base
from sysdoctor_core import llm as llm_module
from sysdoctor_core.bus import Bus, Msg
from sysdoctor_core.schemas import (
    Answer,
    Ask,
    CompactDiagnosis,
    CompactRootCause,
    SeverityReport,
)
from sysdoctor_core.trace_eval import analyze_trace, context_stats
from tools.sysprobe import client


def _make_25_item_payload() -> dict:
    items = [
        {
            "id": f"log:n{i}",
            "unit": "normal-svc" if i != 18 else "focus-svc",
            "count": i + 1,
            "entities": [f"unit:normal-{i}"],
            "samples": [f"verbose sample line {i} " + ("x" * 120)],
        }
        for i in range(24)
    ]
    # 关键异常放在第 25 项（末尾），验证不会被“前 N 截断”策略裁掉
    items.append(
        {
            "id": "log:t25",
            "unit": "demo-svc",
            "count": 999,
            "entities": ["unit:demo-svc"],
            "samples": ["ENOSPC write failed " + ("y" * 120)],
        }
    )
    items.append(
        {
            "id": "log:t26",
            "unit": "target-svc",
            "count": 500,
            "entities": ["unit:target-svc"],
            "samples": ["timeout " + ("z" * 120)],
        }
    )
    return {"items": items, "anomalies": ["log:t25"]}


def test_pack_context_prioritizes_target_anomaly_focus_over_normal():
    """target > anomaly > focus > normal，即使关键项位于列表末尾也必须保留。"""
    data = _make_25_item_payload()
    task = {"target": "log:t26", "focus": "重点查看 focus-svc"}

    rendered, stats = base.AnalystAgent.pack_context(
        task,
        data,
        max_chars=1200,
        drop_samples=True,
        prune_tier3_entities=True,
    )

    assert "log:t26" in rendered
    assert "log:t25" in rendered
    assert "focus-svc" in rendered
    assert stats["items_kept"] < stats["items_total"]
    assert stats["anomalies_total"] == 1
    assert stats["anomalies_kept"] == 1
    assert stats["saved_pct"] > 0
    assert stats["strategy"] == "priority_prune_tier3_entities"


def test_pack_context_canonical_json_sort_keys():
    """键顺序不同的等价 dict 必须序列化出完全一致的提示文本。"""
    data_a = {
        "b": 2,
        "a": 1,
        "items": [{"z": 9, "id": "disk:/var", "a": 0}],
        "anomalies": ["disk:/var"],
    }
    data_b = {
        "anomalies": ["disk:/var"],
        "items": [{"id": "disk:/var", "a": 0, "z": 9}],
        "a": 1,
        "b": 2,
    }
    task_a = {"focus": "x", "target": "disk:/var"}
    task_b = {"target": "disk:/var", "focus": "x"}

    text_a, _ = base.AnalystAgent.pack_context(task_a, data_a, max_chars=6000)
    text_b, _ = base.AnalystAgent.pack_context(task_b, data_b, max_chars=6000)

    assert text_a == text_b
    assert (
        '{"a":1,"anomalies":["disk:/var"],"b":2,"items":[{"a":0,"id":"disk:/var","z":9}]}'
        in text_a
    )


def test_analyst_emits_context_packed_event(tmp_path, monkeypatch):
    """Analyst.analyze 与 answer 均应向 Bus 发出 context_packed 事件。"""

    class _DummyAnalyst(base.AnalystAgent):
        SUB = "log"
        CAP = "log"
        SYSTEM = "测试"

    trace = tmp_path / "trace.jsonl"
    bus = Bus(str(trace))
    agent = _DummyAnalyst("log_analyst", bus)
    payload = _make_25_item_payload()
    monkeypatch.setattr(client, "probe", lambda *a, **kw: payload)
    monkeypatch.setattr(
        base,
        "chat_json",
        lambda *a, **kw: (
            Answer(answer="ok", evidence=["log:t25"])
            if kw.get("max_tokens") == 300
            else SeverityReport(severities=["high"])
        ),
    )

    out_task = agent.handle(Msg("planner", "log_analyst", "task", {"task_id": "t_log"}))
    out_ask = agent.handle(
        Msg(
            "diagnoser",
            "log_analyst",
            "ask",
            {"question": "看 log:t25", "target": "log:t25"},
        )
    )
    bus.close()

    assert out_task["status"] == "ok"
    assert out_ask["evidence"] == ["log:t25"]
    events = [
        json.loads(line)
        for line in trace.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    packed = [ev for ev in events if ev.get("ev") == "context_packed"]
    assert len(packed) == 2
    for ev in packed:
        assert {
            "raw_chars",
            "packed_chars",
            "raw_tokens_est",
            "packed_tokens_est",
            "saved_pct",
            "anomalies_kept",
        } <= ev.keys()


def test_diagnoser_follow_up_dedup_and_canonical_context(monkeypatch):
    """多轮追问中重复 evidence_id 应被去重压缩，且序列化键序保持确定性。"""
    seen_users: list[str] = []
    calls = {"n": 0}

    def fake_chat_json(agent, system, user, model_cls, **kwargs):
        seen_users.append(user)
        calls["n"] += 1
        if calls["n"] == 1:
            return CompactDiagnosis(
                rc=[], a=Ask(capability="log", target="log:t1", question="q1")
            )
        if calls["n"] == 2:
            return CompactDiagnosis(
                rc=[], a=Ask(capability="log", target="log:t1", question="q2")
            )
        return CompactDiagnosis(
            rc=[CompactRootCause(s="", f=["t_resource#0", "t_log#0"], c=0.8)]
        )

    answers = iter(
        [
            {"answer": "首次", "evidence": ["log:t1", "log:t2"]},
            {"answer": "重复", "evidence": ["log:t1", "log:t2", "log:t3"]},
        ]
    )
    import agents.diagnoser.entry as de

    monkeypatch.setattr(de, "chat_json", fake_chat_json)
    diag = DiagnoserAgent("diagnoser")
    diag.follow_up = lambda ask, eids: next(answers)

    upstream = {
        "t_resource": {
            "status": "ok",
            "findings": [
                {"severity": "high", "evidence": ["proc:1"], "detail": "proc:1: comm=x"}
            ],
            "evidence_map": {"proc:1": ["pid:1"]},
        },
        "t_log": {
            "status": "ok",
            "findings": [
                {"severity": "high", "evidence": ["log:t1"], "detail": "log:t1: unit=y"}
            ],
            "evidence_map": {"log:t1": ["unit:y"], "log:t2": [], "log:t3": []},
        },
    }
    out = diag.diagnose(upstream, question="slow")

    assert out["status"] == "ok"
    assert '"seen_evidence_count":2' in seen_users[-1]
    assert '"evidence":["log:t3"]' in seen_users[-1]
    # 校验 sort_keys=True 后的追问键顺序（capability < question < target）
    assert '{"capability":"log","question":"q1","target":"log:t1"}' in seen_users[1]


def test_llm_post_and_stream_extract_real_usage(monkeypatch):
    """_post、_post_via_sdk 与 chat_messages_stream(含 400 回退) 均正确提取真实 usage。"""
    events: list[dict] = []
    token = llm_module.set_telemetry_hook(events.append)
    try:

        class _FakeResp:
            def __init__(self, status_code, body=None, headers=None, lines=None):
                self.status_code = status_code
                self._body = body or {}
                self.headers = headers or {"Content-Type": "application/json"}
                self._lines = lines or []
                self.closed = False

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise RuntimeError(f"HTTP {self.status_code}")

            def json(self):
                return self._body

            def iter_lines(self, decode_unicode=True):
                yield from self._lines

            def close(self):
                self.closed = True

        # 1) _post HTTP 路径提取 usage.prompt_tokens_details.cached_tokens
        class _FakeHttp:
            def __init__(self):
                self.posts = []
                self.stream_calls = 0

            def post(self, url, json=None, headers=None, timeout=None, stream=False):
                self.posts.append((url, json, stream))
                if url.endswith("/query"):
                    return _FakeResp(
                        200,
                        body={
                            "response": {
                                "response_message": '{"severities":["high"]}',
                                "usage": {
                                    "prompt_tokens": 200,
                                    "completion_tokens": 10,
                                    "total_tokens": 210,
                                    "prompt_tokens_details": {"cached_tokens": 150},
                                },
                            }
                        },
                    )
                self.stream_calls += 1
                if self.stream_calls == 1 and "stream_options" in (json or {}):
                    return _FakeResp(400)
                return _FakeResp(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    lines=[
                        'data: {"choices":[{"delta":{"content":"hello "}}]}',
                        'data: {"choices":[{"delta":{"content":"world"}}]}',
                        'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":80}}}',
                        "data: [DONE]",
                    ],
                )

        fake_http = _FakeHttp()
        monkeypatch.setattr(llm_module, "_http", lambda: fake_http)
        with llm_module.runtime_config(
            kernel_url="http://fake:8000", model_name="qwen3-8b", use_sdk=False
        ):
            parsed = llm_module.chat_json(
                "resource_analyst", "sys", "usr", SeverityReport, retries=0
            )
            assert parsed.severities == ["high"]
            think, txt = llm_module.chat_messages_stream(
                "studio",
                [{"role": "user", "content": "hi"}],
                base_url="http://fake:8091/v1",
                model_name="qwen3-8b",
            )
            assert think == "" and txt == "hello world"
            # 确认第一次因 stream_options 返回 400 后回退重试成功
            assert fake_http.stream_calls == 2
            assert "stream_options" in fake_http.posts[1][1]
            assert "stream_options" not in fake_http.posts[2][1]

        # 2) _post_via_sdk 路径提取 usage（且无 usage 时绝不编造）
        import cerebrum.utils.communication as comm

        monkeypatch.setattr(
            comm,
            "send_request",
            lambda *a, **kw: {
                "response": {
                    "response_message": "sdk reply",
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 8,
                        "cached_tokens": 25,
                    },
                }
            },
        )
        with llm_module.runtime_config(
            kernel_url="http://fake:8000", model_name="qwen3-8b", use_sdk=True
        ):
            _, sdk_txt = llm_module.chat_messages(
                "tester", [{"role": "user", "content": "hi"}]
            )
            assert sdk_txt == "sdk reply"

        # 3) 无 usage 时不得出现 cached_tokens / kv_cache_hit_ratio
        monkeypatch.setattr(
            comm,
            "send_request",
            lambda *a, **kw: {"response": {"response_message": "no usage"}},
        )
        with llm_module.runtime_config(
            kernel_url="http://fake:8000", model_name="qwen3-8b", use_sdk=True
        ):
            llm_module.chat_messages("tester", [{"role": "user", "content": "hi"}])

        ends = [
            ev for ev in events if ev["ev"] == "llm_call_end" and ev.get("ok") is True
        ]
        assert len(ends) == 4
        assert ends[0]["prompt_tokens"] == 200
        assert ends[0]["cached_tokens"] == 150
        assert ends[0]["kv_cache_hit_ratio"] == 0.75
        assert ends[1]["prompt_tokens"] == 100
        assert ends[1]["cached_tokens"] == 80
        assert ends[1]["kv_cache_hit_ratio"] == 0.8
        assert ends[2]["kv_cache_hit_ratio"] == 0.5
        assert "cached_tokens" not in ends[3]
        assert "kv_cache_hit_ratio" not in ends[3]
    finally:
        llm_module.reset_telemetry_hook(token)


def test_trace_eval_context_stats_and_analyze_trace():
    """context_stats 正确聚合真实/估算用量与打包节省率；缺失真实 usage 时返回 None。"""
    no_real = context_stats(
        [
            {"ev": "llm_call_end", "prefix_hash": "aaa", "prompt_tokens_est": 120},
            {"ev": "llm_call_end", "prefix_hash": "aaa", "prompt_tokens_est": 80},
        ]
    )
    assert no_real["llm_calls"] == 2
    assert no_real["prompt_tokens_est_total"] == 200
    assert no_real["prompt_tokens_real_total"] is None
    assert no_real["cached_tokens_total"] is None
    assert no_real["kv_cache_hit_ratio"] is None
    assert no_real["unique_prefix_hashes"] == 1

    events = [
        {"ts": 0.0, "ev": "run_start"},
        {
            "ts": 0.1,
            "ev": "context_packed",
            "raw_chars": 2000,
            "packed_chars": 800,
            "anomalies_total": 2,
            "anomalies_kept": 2,
        },
        {
            "ts": 0.2,
            "ev": "llm_call_end",
            "prefix_hash": "p1",
            "prompt_tokens_est": 300,
            "prompt_tokens": 200,
            "completion_tokens": 20,
            "cached_tokens": 120,
        },
        {
            "ts": 0.3,
            "ev": "llm_call_end",
            "prefix_hash": "p2",
            "prompt_tokens_est": 250,
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "cached_tokens": 30,
        },
        {"ts": 0.4, "ev": "run_end"},
    ]
    analyzed = analyze_trace(events)
    cm = analyzed["context_metrics"]
    assert cm["llm_calls"] == 2
    assert cm["prompt_tokens_est_total"] == 550
    assert cm["prompt_tokens_real_total"] == 300
    assert cm["completion_tokens_real_total"] == 30
    assert cm["cached_tokens_total"] == 150
    assert cm["kv_cache_hit_ratio"] == 0.5
    assert cm["unique_prefix_hashes"] == 2
    assert cm["context_packed_count"] == 1
    assert cm["context_saved_pct"] == 60.0
    assert cm["anomalies_kept_ratio"] == 1.0
