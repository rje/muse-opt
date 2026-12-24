"""CPU unit tests for Track 1 SAM-Decoding (scripts/patch_executorch_c14.py)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


class _RefSuffixAutomaton:
    """Exact Python mirror of C++ SuffixAutomaton in patch_executorch_c14.py."""

    def __init__(self, max_tokens: int = 262144) -> None:
        self.max_tokens = max_tokens
        self.reset()

    def reset(self) -> None:
        self.tokens: list[int] = []
        self.states: list[dict] = [{"len": 0, "link": -1, "end_pos": -1, "edges": {}}]
        self.last = 0
        self.match_state = 0
        self.match_len = 0
        self.synced_hist = 0
        self.match_hist = 0

    def extend(self, tok: int) -> None:
        if len(self.tokens) >= self.max_tokens:
            return
        pos = len(self.tokens)
        self.tokens.append(tok)
        cur = len(self.states)
        self.states.append({"len": self.states[self.last]["len"] + 1, "link": 0, "end_pos": pos, "edges": {}})
        p = self.last
        while p != -1 and tok not in self.states[p]["edges"]:
            self.states[p]["edges"][tok] = cur
            p = self.states[p]["link"]
        if p == -1:
            self.states[cur]["link"] = 0
        else:
            q = self.states[p]["edges"][tok]
            if self.states[p]["len"] + 1 == self.states[q]["len"]:
                self.states[cur]["link"] = q
            else:
                clone = len(self.states)
                self.states.append({
                    "len": self.states[p]["len"] + 1,
                    "link": self.states[q]["link"],
                    "end_pos": self.states[q]["end_pos"],
                    "edges": dict(self.states[q]["edges"]),
                })
                while p != -1 and self.states[p]["edges"].get(tok) == q:
                    self.states[p]["edges"][tok] = clone
                    p = self.states[p]["link"]
                self.states[q]["link"] = clone
                self.states[cur]["link"] = clone
        self.last = cur

    def step_from(self, st: int, ln: int, tok: int) -> tuple[int, int]:
        while st > 0 and tok not in self.states[st]["edges"]:
            st = self.states[st]["link"]
            ln = self.states[st]["len"]
        nxt = self.states[st]["edges"].get(tok, -1)
        if nxt != -1:
            return nxt, ln + 1
        return 0, 0

    def sync_from_history(self, hist: list[int], eff_hn: int | None = None, min_sep: int = 16) -> None:
        if eff_hn is None:
            eff_hn = len(hist)
        if eff_hn > len(hist):
            eff_hn = len(hist)
        if eff_hn < self.synced_hist or eff_hn < self.match_hist:
            self.reset()
        limit = min(max(0, eff_hn - min_sep), self.max_tokens)
        while self.synced_hist < limit:
            self.extend(hist[self.synced_hist])
            self.synced_hist += 1
        # Recompute cursor over bounded tail [tail_start, eff_hn) so SAM state
        # cloning during extend() can never leave match_state/match_len stale.
        self.match_state = 0
        self.match_len = 0
        tail_start = max(0, eff_hn - 64)
        for ti in range(tail_start, eff_hn):
            self.match_state, self.match_len = self.step_from(self.match_state, self.match_len, hist[ti])
        self.match_hist = eff_hn

    def peek_match(self, anchor: int) -> tuple[int, int]:
        if not self.tokens:
            return 0, -1
        st, ln = self.step_from(self.match_state, self.match_len, anchor)
        if st <= 0 or ln <= 0:
            return 0, -1
        return ln, self.states[st]["end_pos"]


def test_sam_exact_longest_suffix_and_rewind():
    # Repeated 20-token code block followed by 40 distinct continuation tokens.
    block = list(range(100, 120))
    cont = list(range(500, 540))
    filler = list(range(900, 940))
    hist = block + cont + filler + block[:10]
    sam = _RefSuffixAutomaton()
    sam.sync_from_history(hist, len(hist), min_sep=16)
    mlen, end_pos = sam.peek_match(block[10])
    assert mlen == 11
    assert end_pos == 10
    assert hist[end_pos + 1 : end_pos + 1 + 15] == block[11:] + cont[:6]

    # Rewind triggers clean reset and exact rebuild.
    short_hist = block + cont
    sam.sync_from_history(short_hist, len(short_hist), min_sep=16)
    assert sam.synced_hist == len(short_hist) - 16


def test_sam_decode_step_frontier_plus_one_alignment_and_cloning():
    # After commit() in C7/C13, hist.size() == frontier + 1 and hist[frontier] == anchors[0].
    # Use repeated overlapping motifs to force SAM state cloning during extend().
    block = [1, 2, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    middle = [50 + i for i in range(40)]
    prefix = block + middle + [1, 2, 3, 4, 5, 6, 7]
    anchor = 8
    hist = prefix + [anchor]
    fr = len(prefix)
    assert len(hist) == fr + 1 and hist[fr] == anchor

    sam = _RefSuffixAutomaton()
    # First sync partway to force subsequent extend() cloning on the same SAM.
    sam.sync_from_history(hist, fr - 4, min_sep=16)
    sam.sync_from_history(hist, fr, min_sep=16)
    mlen, end_pos = sam.peek_match(anchor)
    assert mlen == 8
    assert end_pos == 12
    assert hist[end_pos] == anchor
    assert hist[end_pos + 1 : end_pos + 16] == [9, 10, 11] + middle[:12]


def test_sam_shared_pool_cross_request():
    shared = _RefSuffixAutomaton(max_tokens=1024)
    prev_reply = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19] + list(range(200, 240))
    for t in prev_reply:
        shared.extend(t)
    query = [99, 98, 10, 11, 12, 13, 14, 15]
    st, ln = 0, 0
    for t in query:
        st, ln = shared.step_from(st, ln, t)
    st, ln = shared.step_from(st, ln, 16)
    assert ln == 7
    ep = shared.states[st]["end_pos"]
    assert shared.tokens[ep] == 16
    assert shared.tokens[ep + 1 : ep + 16] == [17, 18, 19] + list(range(200, 212))


def test_patch_executorch_c14_loads_and_markers():
    p = ROOT / "scripts" / "patch_executorch_c14.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_c14", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert hasattr(mod, "apply_all")
    src = p.read_text(encoding="utf-8")
    for tok in (
        "MUSE_OPT_SAM_DECODING",
        "MUSE_OPT_SAM_SHARED_POOL",
        "MUSE_OPT_SAM_MIN_MATCH",
        "MUSE_OPT_SAM_MAX_PROPOSALS",
        "SuffixAutomaton",
        "sam_hit",
        "sam_stats",
        "hist_aligned",
        "sam_min_match_explicit_",
        "sam_tree_gate_",
        "best_src_len",
        "sync_from_history(hist, fr, 16)",
    ):
        assert tok in src
