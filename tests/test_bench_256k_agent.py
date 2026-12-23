"""Unit tests for scripts/bench_256k_agent.py (pure CPU, no server required)."""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

SCRIPT_PATH = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "bench_256k_agent.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("bench_256k_agent", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_parse_tier_tokens():
    m = _load_mod()
    assert m.parse_tier_tokens("32k") == 32_000
    assert m.parse_tier_tokens("64K") == 64_000
    assert m.parse_tier_tokens("128k") == 128_000
    assert m.parse_tier_tokens("240k") == 240_000
    assert m.parse_tier_tokens("256k") == 245_000
    assert m.parse_tier_tokens("480k") == 480_000
    assert m.parse_tier_tokens("512k") == 495_000
    assert m.parse_tier_tokens("50000") == 50_000
    with pytest.raises(ValueError):
        m.parse_tier_tokens("invalid")


def test_build_corpus_unique_needles_and_positions():
    m = _load_mod()
    c32, n32, est32 = m.build_corpus("32k", 32_000)
    c64, n64, est64 = m.build_corpus("64k", 64_000)

    # Unique needles per tier prevent cross-tier prefix/answer contamination.
    assert n32["early_grpc_port"] != n64["early_grpc_port"]
    assert n32["mid_retry_backoff_ms"] != n64["mid_retry_backoff_ms"]
    assert n32["late_schema_magic_token"] != n64["late_schema_magic_token"]

    # Approximate target length calibration (within +/-15%).
    assert 27_000 <= est32 <= 37_000
    assert 54_000 <= est64 <= 74_000

    # Early / middle / late relative ordering in the corpus.
    p_early = c32.index(n32["early_grpc_port"]) / len(c32)
    p_mid = c32.index(n32["mid_retry_backoff_ms"]) / len(c32)
    p_late = c32.index(n32["late_schema_magic_token"]) / len(c32)
    assert 0.05 < p_early < 0.20
    assert 0.40 < p_mid < 0.60
    assert 0.80 < p_late < 0.98


def test_score_needles_and_append_only_messages():
    m = _load_mod()
    turns, needles, _ = m.build_agent_turns("32k", 8_000)
    assert [t["name"] for t in turns] == [
        "turn1_cold_ingest",
        "turn2_cached_diff",
        "turn3_cached_testlog",
    ]

    full_reply = (
        f'{{"early_grpc_port": "{needles["early_grpc_port"]}", '
        f'"mid_retry_backoff_ms": "{needles["mid_retry_backoff_ms"]}", '
        f'"late_schema_magic_token": "{needles["late_schema_magic_token"]}"}}'
    )
    hits, total, hmap = m.score_needles(
        full_reply, needles, ("early_grpc_port", "mid_retry_backoff_ms", "late_schema_magic_token")
    )
    assert (hits, total) == (3, 3)
    assert all(hmap.values())

    h1 = m.append_turn_messages([], turns[0]["user"])
    h2 = m.append_turn_messages(h1, turns[1]["user"], prev_assistant_text=full_reply)
    h3 = m.append_turn_messages(h2, turns[2]["user"], prev_assistant_text="def make_default_endpoint...")

    # Strictly append-only prefix property
    assert h2[: len(h1)] == h1
    assert h3[: len(h2)] == h2
    assert h1[0]["role"] == "system"
    assert [x["role"] for x in h3] == ["system", "user", "assistant", "user", "assistant", "user"]
