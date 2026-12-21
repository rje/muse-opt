"""Unit tests for scripts/bench_muse.py (SSE/usage/kind parsing, steady-state & verify-step diagnostics, cold nonces, growing multi-turn, invariance diff, dry-run)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bench_muse.py"


def _load_bench():
    spec = importlib.util.spec_from_file_location("bench_muse", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_parse_sse_delta_and_event_usage():
    mod = _load_bench()
    assert mod.parse_sse_delta(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n') == ("hello", False)
    assert mod.parse_sse_delta(b'data: {"choices":[{"delta":{"reasoning_content":"step"}}]}\n') == ("step", False)
    assert mod.parse_sse_delta(b'data: {"choices":[{"delta":{}}]}\n') == (None, False)
    assert mod.parse_sse_delta(b"data: [DONE]\n") == (None, True)
    assert mod.parse_sse_delta(b": keepalive\n") == (None, False)

    assert mod.parse_sse_event(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n') == ("hi", "content", False, None)
    assert mod.parse_sse_event(b'data: {"choices":[{"delta":{"reasoning_content":"th"}}]}\n') == ("th", "reasoning", False, None)

    delta, kind, done, usage = mod.parse_sse_event(
        b'data: {"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":50,"prompt_tokens_details":{"cached_tokens":750}}}\n'
    )
    assert delta is None and kind is None and done is False
    assert usage is not None
    um = mod.extract_usage_metrics(usage)
    assert um == {
        "prompt_tokens": 1000,
        "completion_tokens": 50,
        "cached_tokens": 750,
        "cache_hit_ratio": 0.75,
    }


def test_stream_true_vs_chunk_tok_s(monkeypatch):
    mod = _load_bench()

    class _FakeResp:
        status = 200

        def __init__(self):
            self._lines = [
                b'data: {"choices":[{"delta":{"reasoning_content":"a b "}}]}\n',
                b'data: {"choices":[{"delta":{"content":"c d"}}]}\n',
                b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":11,"prompt_tokens_details":{"cached_tokens":0}}}\n',
                b"data: [DONE]\n",
            ]

        def readline(self):
            return self._lines.pop(0) if self._lines else b""

    class _FakeConn:
        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            return _FakeResp()

        def close(self):
            pass

    ticks = iter([0.0, 0.2, 1.2, 1.2])
    monkeypatch.setattr(mod, "_open_conn", lambda url, timeout: _FakeConn())
    monkeypatch.setattr(mod.time, "perf_counter", lambda: next(ticks))

    out = mod.stream_chat_completion("http://127.0.0.1:8000", "glimmer_1_5", [{"role": "user", "content": "hi"}], 32)
    assert out["n_chunks"] == 2
    assert out["n_reasoning_chunks"] == 1
    assert out["n_content_chunks"] == 1
    assert out["completion_tokens"] == 11
    assert out["ttft_ms"] == 200.0
    assert out["chunk_tok_s"] == 1.0
    assert out["decode_tok_s"] == 10.0


def test_compute_decode_diagnostics_bursty_dflash():
    mod = _load_bench()
    # Simulate 200 chunks emitted in bursts of 4 tokens every 36ms (0.7ms intra-burst).
    times = []
    t = 0.0
    for step in range(50):
        for j in range(4):
            times.append(t + j * 0.0007)
        t += 0.036
    diag = mod.compute_decode_diagnostics(times, completion_tokens=200)
    assert diag["n_verify_steps"] == 50
    assert 33.0 <= diag["verify_step_ms_p50"] <= 35.0
    assert diag["est_accepted_per_step"] == 4.0
    assert diag["steady_decode_tok_s"] is not None
    assert 95.0 <= diag["steady_decode_tok_s"] <= 125.0


def test_cold_nonce_uniqueness_and_growing_multiturn():
    mod = _load_bench()
    base = [{"role": "user", "content": "hello world"}]
    m1 = mod.inject_cold_nonce(base, "r0-aaa")
    m2 = mod.inject_cold_nonce(base, "r1-bbb")
    assert m1[0]["content"] != m2[0]["content"]
    assert base[0]["content"] == "hello world"

    w = mod.build_workloads(["agent_multiturn"])[0]
    assert w["growing"] is True
    h1 = mod.build_growing_turn_messages([], w["turns"][0], system_prefix=w["system_prefix"])
    assert [m["role"] for m in h1] == ["system", "user"]
    h2 = mod.build_growing_turn_messages(h1, w["turns"][1], prev_assistant_text="Reply 1")
    assert [m["role"] for m in h2] == ["system", "user", "assistant", "user"]
    assert "Reply 1" == h2[2]["content"]
    assert "tool_output" in h2[3]["content"]


def test_diff_invariance():
    mod = _load_bench()
    ref = [
        {"id": "p1", "output_text": "exact match"},
        {"id": "p2", "output_text": "abcdef"},
    ]
    cand = [
        {"id": "p1", "output_text": "exact match"},
        {"id": "p2", "output_text": "abcXYZ"},
    ]
    res = mod.diff_invariance(ref, cand)
    assert res["n_prompts"] == 2
    assert res["n_exact_match"] == 1
    assert res["exact_match_rate"] == 0.5
    p2 = next(d for d in res["details"] if d["id"] == "p2")
    assert p2["exact_match"] is False
    assert p2["common_prefix_chars"] == 3


def test_build_workloads_and_dry_run(tmp_path, monkeypatch, capsys):
    mod = _load_bench()
    wl = mod.build_workloads()
    names = [w["name"] for w in wl]
    assert names == ["short_cold", "reasoning_cold", "med_code", "long_ctx_16k", "long_ctx_32k", "agent_multiturn"]
    by_name = {w["name"]: w for w in wl}
    assert by_name["short_cold"]["max_tokens"] == 512
    assert by_name["reasoning_cold"]["max_tokens"] == 512
    assert by_name["med_code"]["max_tokens"] == 512
    assert by_name["long_ctx_16k"]["max_tokens"] == 512
    assert by_name["long_ctx_32k"]["max_tokens"] == 256
    assert by_name["agent_multiturn"]["max_tokens"] == 256

    out_json = tmp_path / "dry.json"
    monkeypatch.setattr(sys, "argv", ["bench_muse.py", "--dry-run", "--out", str(out_json)])
    rc = mod.main()
    assert rc == 0
    data = json.loads(out_json.read_text())
    assert data["dry_run"] is True
    assert set(data["cases"].keys()) == set(names)
    assert '"step": 6' in capsys.readouterr().out


def test_per_case_error_continues_remaining_cases(tmp_path, monkeypatch):
    mod = _load_bench()
    calls = []

    def fake_stream(base_url, model, messages, max_tokens, **kwargs):
        calls.append(len(messages))
        if len(calls) == 1:
            raise RuntimeError("HTTP 500: simulated OOM")
        return {
            "n_chunks": 2,
            "n_reasoning_chunks": 0,
            "n_content_chunks": 2,
            "prompt_tokens": 50,
            "completion_tokens": 2,
            "cached_tokens": 0,
            "cache_hit_ratio": 0.0,
            "ttft_ms": 100.0,
            "itl_p50_ms": 10.0,
            "itl_p95_ms": 10.0,
            "itl_mean_ms": 10.0,
            "chunk_tok_s": 100.0,
            "decode_tok_s": 100.0,
            "steady_decode_tok_s": None,
            "n_verify_steps": 2,
            "verify_step_ms_p50": 10.0,
            "verify_step_ms_p95": 10.0,
            "est_accepted_per_step": 1.0,
            "e2e_ms": 110.0,
            "output_preview": "ok",
        }

    monkeypatch.setattr(mod, "discover_model", lambda url: "glimmer_1_5")
    monkeypatch.setattr(mod, "stream_chat_completion", fake_stream)
    monkeypatch.setattr(mod, "close_session", lambda url, sid: None)
    monkeypatch.setattr(mod, "query_gpu_info", lambda: {"gpu_name": "mock"})

    out_json = tmp_path / "err_continue.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench_muse.py",
            "--cases",
            "short_cold,reasoning_cold",
            "--reps",
            "1",
            "--warmup",
            "0",
            "--out",
            str(out_json),
        ],
    )
    assert mod.main() == 0
    report = json.loads(out_json.read_text())
    assert "error" in report["results"]["short_cold"]
    assert "simulated OOM" in report["results"]["short_cold"]["error"]
    assert report["results"]["reasoning_cold"]["n_runs"] == 1


def test_model_override_and_no_session_id(tmp_path, monkeypatch):
    mod = _load_bench()
    seen_models = []
    seen_sids = []
    closed_sids = []

    def fake_stream(base_url, model, messages, max_tokens, **kwargs):
        seen_models.append(model)
        seen_sids.append(kwargs.get("session_id"))
        return {
            "n_chunks": 2,
            "n_reasoning_chunks": 0,
            "n_content_chunks": 2,
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "cached_tokens": 0,
            "cache_hit_ratio": 0.0,
            "ttft_ms": 50.0,
            "itl_p50_ms": 10.0,
            "itl_p95_ms": 10.0,
            "itl_mean_ms": 10.0,
            "chunk_tok_s": 100.0,
            "decode_tok_s": 100.0,
            "steady_decode_tok_s": None,
            "n_verify_steps": 2,
            "verify_step_ms_p50": 10.0,
            "verify_step_ms_p95": 10.0,
            "est_accepted_per_step": 1.0,
            "e2e_ms": 60.0,
            "output_preview": "ok",
        }

    monkeypatch.setattr(mod, "discover_model", lambda url: (_ for _ in ()).throw(AssertionError("should not call discover_model")))
    monkeypatch.setattr(mod, "stream_chat_completion", fake_stream)
    monkeypatch.setattr(mod, "close_session", lambda url, sid: closed_sids.append(sid))
    monkeypatch.setattr(mod, "query_gpu_info", lambda: {"gpu_name": "mock"})

    out_json = tmp_path / "nosid.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench_muse.py",
            "--model",
            "custom-llama-model",
            "--no-session-id",
            "--cases",
            "short_cold",
            "--reps",
            "1",
            "--warmup",
            "0",
            "--out",
            str(out_json),
        ],
    )
    assert mod.main() == 0
    assert seen_models == ["custom-llama-model"]
    assert seen_sids == [None]
    assert closed_sids == []
    report = json.loads(out_json.read_text())
    assert report["model"] == "custom-llama-model"
