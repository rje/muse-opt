#!/usr/bin/env python3
"""Track 1 runtime patcher (workers/c14):
Extends patch_executorch_c13 with opt-in **SAM-Decoding** (ACL 2025):
dual Suffix Automaton (per-session prompt/output + optional cross-request
shared host-RAM pool) replacing fixed 4-gram prompt lookup with exact longest
suffix matching in amortized O(1) time.

Key design invariants:
  - 100% lossless: routes proposed tokens directly through target `verify()`.
  - Zero extra VRAM: runs purely on CPU host RAM (~16-32 MB bounded cap).
  - CUDA-graph-snapped proposals: strictly proposes `31` (`forward_32`) or
    `15` (`forward_16`) tokens — never intermediate sizes that miss graphs.
  - Strictly preserves `hidden.rows() + pcount + 1 <= fresh_context_` guard.
  - All flags default OFF (preserving workers/c13 behavior identically).

Env controls:
  - MUSE_OPT_SAM_DECODING=1       enable SAM-Decoding (overrides C7 4-gram lookup)
  - MUSE_OPT_SAM_SHARED_POOL=1    enable cross-request in-RAM assistant token pool
  - MUSE_OPT_SAM_MIN_MATCH=N      min suffix match len (default 6 if tree>1, else 4)
  - MUSE_OPT_SAM_MAX_PROPOSALS=N  max proposal cap clamped [15, 31] (default 15; set 31 only when verifier supports M=32)

Usage:
  python3 scripts/patch_executorch_c14.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c13():
    p = pathlib.Path(__file__).with_name("patch_executorch_c13.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c13", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


SAM_HEADER_CLASS = """
// [muse-opt C14] Compact Suffix Automaton (SAM-Decoding, ACL 2025).
// Root transitions live in a hash map for O(1) first-token lookup; non-root
// states store small sorted/flat edge vectors for low RAM overhead.
struct SuffixAutomaton {
  struct State {
    int len = 0;
    int link = -1;
    int end_pos = -1;
    std::vector<std::pair<std::int32_t, int>> edges;
  };

  std::size_t max_tokens = 262144;
  std::vector<batching::Token> tokens;
  std::vector<State> states;
  std::unordered_map<std::int32_t, int> root_edges;
  int last = 0;
  int match_state = 0;
  int match_len = 0;
  std::size_t synced_hist = 0;
  std::size_t match_hist = 0;

  explicit SuffixAutomaton(std::size_t cap = 262144) : max_tokens(cap) {
    reset();
  }

  void reset() {
    tokens.clear();
    states.clear();
    root_edges.clear();
    states.push_back(State{0, -1, -1, {}});
    last = 0;
    match_state = 0;
    match_len = 0;
    synced_hist = 0;
    match_hist = 0;
  }

  int find_edge(int st, std::int32_t tok) const {
    if (st == 0) {
      const auto it = root_edges.find(tok);
      return (it == root_edges.end()) ? -1 : it->second;
    }
    for (const auto& kv : states[static_cast<std::size_t>(st)].edges) {
      if (kv.first == tok) {
        return kv.second;
      }
    }
    return -1;
  }

  void set_edge(int st, std::int32_t tok, int dst) {
    if (st == 0) {
      root_edges[tok] = dst;
      return;
    }
    auto& edges = states[static_cast<std::size_t>(st)].edges;
    for (auto& kv : edges) {
      if (kv.first == tok) {
        kv.second = dst;
        return;
      }
    }
    edges.emplace_back(tok, dst);
  }

  void extend(batching::Token raw_tok) {
    if (tokens.size() >= max_tokens) {
      return;
    }
    const std::int32_t c = static_cast<std::int32_t>(raw_tok);
    const int pos = static_cast<int>(tokens.size());
    tokens.push_back(raw_tok);

    const int cur = static_cast<int>(states.size());
    states.push_back(State{states[static_cast<std::size_t>(last)].len + 1, 0, pos, {}});
    int p = last;
    while (p != -1 && find_edge(p, c) == -1) {
      set_edge(p, c, cur);
      p = states[static_cast<std::size_t>(p)].link;
    }
    if (p == -1) {
      states[static_cast<std::size_t>(cur)].link = 0;
    } else {
      const int q = find_edge(p, c);
      if (states[static_cast<std::size_t>(p)].len + 1 ==
          states[static_cast<std::size_t>(q)].len) {
        states[static_cast<std::size_t>(cur)].link = q;
      } else {
        const int clone = static_cast<int>(states.size());
        State cs = states[static_cast<std::size_t>(q)];
        cs.len = states[static_cast<std::size_t>(p)].len + 1;
        states.push_back(std::move(cs));
        while (p != -1 && find_edge(p, c) == q) {
          set_edge(p, c, clone);
          p = states[static_cast<std::size_t>(p)].link;
        }
        states[static_cast<std::size_t>(q)].link = clone;
        states[static_cast<std::size_t>(cur)].link = clone;
      }
    }
    last = cur;
  }

  std::pair<int, int> step_from(int st, int len, batching::Token raw_tok) const {
    const std::int32_t c = static_cast<std::int32_t>(raw_tok);
    while (st > 0 && find_edge(st, c) == -1) {
      st = states[static_cast<std::size_t>(st)].link;
      len = states[static_cast<std::size_t>(st)].len;
    }
    const int nxt = find_edge(st, c);
    if (nxt != -1) {
      return {nxt, len + 1};
    }
    return {0, 0};
  }

  void advance_match(batching::Token raw_tok) {
    const auto res = step_from(match_state, match_len, raw_tok);
    match_state = res.first;
    match_len = res.second;
  }

  // Sync automaton and match cursor from a session's token_history prefix [0, eff_hn).
  // Keeps the last `min_sep` tokens out of the indexed SAM window so matches never
  // trivially self-match the tail of the current query. Recomputes the cursor over
  // the bounded tail after any extend() so state cloning can never leave it stale.
  void sync_from_history(
      const std::vector<batching::Token>& hist,
      std::size_t eff_hn,
      std::size_t min_sep = 16) {
    if (eff_hn > hist.size()) {
      eff_hn = hist.size();
    }
    if (eff_hn < synced_hist || eff_hn < match_hist) {
      reset();
    }
    const std::size_t target_idx = (eff_hn > min_sep) ? (eff_hn - min_sep) : 0;
    const std::size_t limit = std::min(target_idx, max_tokens);
    while (synced_hist < limit) {
      extend(hist[synced_hist]);
      ++synced_hist;
    }
    // Recompute cursor over bounded tail [tail_start, eff_hn) so SAM state
    // cloning during extend() can never leave match_state/match_len stale.
    match_state = 0;
    match_len = 0;
    const std::size_t tail_start = (eff_hn > 64) ? (eff_hn - 64) : 0;
    for (std::size_t ti = tail_start; ti < eff_hn; ++ti) {
      advance_match(hist[ti]);
    }
    match_hist = eff_hn;
  }

  // Query longest suffix match ending with `anchor` against indexed tokens.
  // Returns {match_len, end_pos_in_tokens}; {-1} end_pos when no match.
  std::pair<int, int> peek_match(batching::Token anchor) const {
    if (tokens.empty()) {
      return {0, -1};
    }
    const auto res = step_from(match_state, match_len, anchor);
    if (res.first <= 0 || res.second <= 0) {
      return {0, -1};
    }
    return {res.second, states[static_cast<std::size_t>(res.first)].end_pos};
  }
};
"""


def patch_dflash_header_c14(src: str) -> str:
    marker = "// [muse-opt C14] Compact Suffix Automaton"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """  // [muse-opt C13] tree verify helpers""",
        f"""  {marker} (defined above session state)
  // [muse-opt C13] tree verify helpers""",
        "dflash_header.c14_marker",
    )

    # Inject SuffixAutomaton right before `struct State`
    src = _replace_exact(
        src,
        """  struct State {""",
        f"""{SAM_HEADER_CLASS}
  struct State {{""",
        "dflash_header.c14_sam_struct",
    )

    src = _replace_exact(
        src,
        """    std::unordered_map<std::uint64_t, std::size_t> ngram_index;
  };""",
        """    std::unordered_map<std::uint64_t, std::size_t> ngram_index;
    // [muse-opt C14] per-session suffix automaton (host RAM only)
    SuffixAutomaton sam{262144};
  };""",
        "dflash_header.c14_state_field",
    )

    src = _replace_exact(
        src,
        """  std::uint64_t tree_verify_accepted_ = 0;""",
        """  std::uint64_t tree_verify_accepted_ = 0;
  // [muse-opt C14] SAM-Decoding controls & shared host-RAM pool
  bool sam_decoding_ = false;
  bool sam_shared_pool_ = false;
  int sam_min_match_ = 4;
  bool sam_min_match_explicit_ = false;
  int sam_tree_gate_ = 160000;
  int sam_max_proposals_ = 15;
  std::uint64_t sam_hits_ = 0;
  std::uint64_t sam_shared_hits_ = 0;
  std::uint64_t sam_misses_ = 0;
  SuffixAutomaton shared_sam_{131072};""",
        "dflash_header.c14_exec_fields",
    )
    return src


def patch_dflash_cpp_c14(src: str) -> str:
    marker = "// [muse-opt C14] SAM-Decoding controls"
    if marker in src:
        return src

    # 1. Constructor env reads
    src = _replace_exact(
        src,
        """  if (prompt_lookup_) {
    ET_LOG(Error, "[muse-opt C7] hybrid prompt-lookup speculation ENABLED");
  }""",
        f"""  if (prompt_lookup_) {{
    ET_LOG(Error, "[muse-opt C7] hybrid prompt-lookup speculation ENABLED");
  }}
  {marker}
  const char* sd = std::getenv("MUSE_OPT_SAM_DECODING");
  sam_decoding_ = (sd && sd[0] == '1');
  if (sam_decoding_) {{
    // SAM requires token_history to be populated across prefill/decode/rewind.
    prompt_lookup_ = true;
    const char* sp = std::getenv("MUSE_OPT_SAM_SHARED_POOL");
    sam_shared_pool_ = (sp && sp[0] == '1');
    const char* sm = std::getenv("MUSE_OPT_SAM_MIN_MATCH");
    if (sm && sm[0] != '\\0') {{
      sam_min_match_ = std::max(2, std::min(64, std::atoi(sm)));
      sam_min_match_explicit_ = true;
    }} else {{
      sam_min_match_ = (target_ && target_->tree_verify_width() > 1) ? 6 : 4;
      sam_min_match_explicit_ = false;
    }}
    const char* mf_sam = std::getenv("MUSE_OPT_TREE_MAX_FRONTIER");
    if (mf_sam && mf_sam[0] != '\\0') {{
      sam_tree_gate_ = std::max(0, std::atoi(mf_sam));
    }} else {{
      sam_tree_gate_ = (target_ && target_->tree_verify_width() > 64) ? 80000 : 160000;
    }}
    const char* smp = std::getenv("MUSE_OPT_SAM_MAX_PROPOSALS");
    if (smp && smp[0] != '\\0') {{
      sam_max_proposals_ = std::max(15, std::min(31, std::atoi(smp)));
    }} else {{
      sam_max_proposals_ = 15;
    }}
    ET_LOG(
        Error,
        "[muse-opt C14] SAM-Decoding ENABLED (shared_pool=%d, min_match=%d, explicit=%d, tree_gate=%d, max_proposals=%d)",
        sam_shared_pool_ ? 1 : 0,
        sam_min_match_,
        sam_min_match_explicit_ ? 1 : 0,
        sam_tree_gate_,
        sam_max_proposals_);
  }}""",
        "dflash_cpp.c14_ctor",
    )

    # 2. Destructor summary log
    src = _replace_exact(
        src,
        """  if (prompt_lookup_) {
    ET_LOG(
        Error,
        "[muse-opt C7] prompt_lookup summary hits=%llu misses=%llu",
        static_cast<unsigned long long>(prompt_lookup_hits_),
        static_cast<unsigned long long>(prompt_lookup_misses_));
  }""",
        """  if (sam_decoding_) {
    ET_LOG(
        Error,
        "[muse-opt C14] sam_decoding summary hits=%llu shared_hits=%llu misses=%llu shared_pool_tokens=%zu",
        static_cast<unsigned long long>(sam_hits_),
        static_cast<unsigned long long>(sam_shared_hits_),
        static_cast<unsigned long long>(sam_misses_),
        shared_sam_.tokens.size());
  }
  if (prompt_lookup_) {
    ET_LOG(
        Error,
        "[muse-opt C7] prompt_lookup summary hits=%llu misses=%llu",
        static_cast<unsigned long long>(prompt_lookup_hits_),
        static_cast<unsigned long long>(prompt_lookup_misses_));
  }""",
        "dflash_cpp.c14_dtor",
    )

    # 3. Rewind resets session SAM cursor cleanly
    src = _replace_exact(
        src,
        """  if (prompt_lookup_ && static_cast<std::size_t>(position) < state.token_history.size()) {
    state.token_history.resize(static_cast<std::size_t>(position));
  }""",
        """  if (prompt_lookup_ && static_cast<std::size_t>(position) < state.token_history.size()) {
    state.token_history.resize(static_cast<std::size_t>(position));
    if (sam_decoding_) {
      state.sam.reset();
    }
  }""",
        "dflash_cpp.c14_rewind",
    )

    # 4. Speculate: SAM-Decoding replaces 4-gram lookup when enabled.
    # Strictly snaps proposals to 31 (forward_32) or 15 (forward_16) CUDA graphs.
    src = _replace_exact(
        src,
        """    bool used_lookup = false;
    if (prompt_lookup_ && owners.size() == 1) {""",
        """    bool used_lookup = false;
    if (sam_decoding_ && owners.size() == 1) {
      auto& st = sessions_.at(owners[0]);
      const std::size_t max_h = static_cast<std::size_t>(fresh_context_);
      const auto& hist = st.token_history;
      const std::size_t hn = hist.size();
      const std::size_t fr = static_cast<std::size_t>(st.frontier);
      // After commit(), record_history_tokens writes anchors[0] at start_pos and
      // all k committed tokens at start_pos+1..start_pos+k, leaving hn == fr + 1
      // with hist[fr] == next cycle's anchors[0]. Step 0 after prefill has hn == fr.
      const bool hist_aligned =
          (hn == fr) || (hn == fr + 1 && fr < hn && hist[fr] == anchors[0]);
      const int eff_min_match =
          sam_min_match_explicit_
              ? sam_min_match_
              : ((target_ && target_->tree_verify_width() > 1 &&
                  (sam_tree_gate_ == 0 || st.frontier <= sam_tree_gate_))
                     ? 6
                     : 4);
      if (hist_aligned && fr >= static_cast<std::size_t>(eff_min_match)) {
        st.sam.sync_from_history(hist, fr, 16);
        const auto m_sess = st.sam.peek_match(anchors[0]);
        int best_len = 0;
        int best_end = -1;
        const std::vector<Token>* best_src = nullptr;
        std::size_t best_src_len = 0;
        const char* best_name = "none";

        const std::size_t h_room =
            (max_h > st.hidden.rows() + 1) ? (max_h - st.hidden.rows() - 1) : 0;
        const std::size_t c_room =
            (static_cast<std::size_t>(max_context_) > fr + 1)
                ? (static_cast<std::size_t>(max_context_) - fr - 1)
                : 0;
        const std::size_t room = std::min(h_room, c_room);

        if (m_sess.first >= eff_min_match && m_sess.second >= 0 &&
            static_cast<std::size_t>(m_sess.second) < st.sam.tokens.size() &&
            st.sam.tokens[static_cast<std::size_t>(m_sess.second)] == anchors[0] &&
            static_cast<std::size_t>(m_sess.second) + 16 <= fr) {
          best_len = m_sess.first;
          best_end = m_sess.second;
          best_src = &hist;
          best_src_len = fr;
          best_name = "session";
        }
        if (sam_shared_pool_ && !shared_sam_.tokens.empty()) {
          // Track session suffix against shared pool independently (bounded tail walk).
          int s_st = 0;
          int s_ln = 0;
          const std::size_t tail_start = (fr > 64) ? (fr - 64) : 0;
          for (std::size_t ti = tail_start; ti < fr; ++ti) {
            const auto adv = shared_sam_.step_from(s_st, s_ln, hist[ti]);
            s_st = adv.first;
            s_ln = adv.second;
          }
          const auto adv_a = shared_sam_.step_from(s_st, s_ln, anchors[0]);
          if (adv_a.first > 0 && adv_a.second > best_len &&
              adv_a.second >= eff_min_match) {
            const int ep = shared_sam_.states[static_cast<std::size_t>(adv_a.first)].end_pos;
            if (ep >= 0 &&
                static_cast<std::size_t>(ep) < shared_sam_.tokens.size() &&
                shared_sam_.tokens[static_cast<std::size_t>(ep)] == anchors[0] &&
                static_cast<std::size_t>(ep) + 16 <= shared_sam_.tokens.size()) {
              best_len = adv_a.second;
              best_end = ep;
              best_src = &shared_sam_.tokens;
              best_src_len = shared_sam_.tokens.size();
              best_name = "shared";
            }
          }
        }
        if (best_src != nullptr) {
          const std::size_t avail = best_src_len - static_cast<std::size_t>(best_end + 1);
          int pcount = 0;
          // Strictly snap to CUDA graph buckets: 31 (forward_32) or 15 (forward_16).
          if (sam_max_proposals_ >= 31 && best_len >= 8 &&
              avail >= 31 && room >= 31) {
            pcount = 31;
          } else if (avail >= 15 && room >= 15) {
            pcount = 15;
          }
          if (pcount > 0) {
            std::vector<Token> prop;
            prop.reserve(static_cast<std::size_t>(pcount));
            for (int pj = 0; pj < pcount; ++pj) {
              prop.push_back((*best_src)[static_cast<std::size_t>(best_end + 1 + pj)]);
            }
            proposals.push_back(std::move(prop));
            used_lookup = true;
            ++sam_hits_;
            if (best_name[1] == 'h') {
              ++sam_shared_hits_;
            }
            if (sam_hits_ <= 5 || (sam_hits_ % 25) == 0) {
              ET_LOG(
                  Error,
                  "[muse-opt C14] sam_hit #%llu (src=%s, match_len=%d, prop=%d, shared_hits=%llu, misses=%llu, frontier=%d)",
                  static_cast<unsigned long long>(sam_hits_),
                  best_name,
                  best_len,
                  pcount,
                  static_cast<unsigned long long>(sam_shared_hits_),
                  static_cast<unsigned long long>(sam_misses_),
                  st.frontier);
            }
          }
        }
      }
      if (!used_lookup) {
        ++sam_misses_;
        if (sam_misses_ == 50 || sam_misses_ == 200 || (sam_misses_ % 500) == 0) {
          ET_LOG(
              Error,
              "[muse-opt C14] sam_stats hits=%llu shared_hits=%llu misses=%llu shared_pool_tokens=%zu frontier=%d hn=%zu aligned=%d",
              static_cast<unsigned long long>(sam_hits_),
              static_cast<unsigned long long>(sam_shared_hits_),
              static_cast<unsigned long long>(sam_misses_),
              shared_sam_.tokens.size(),
              st.frontier,
              hn,
              hist_aligned ? 1 : 0);
        }
      }
    } else if (prompt_lookup_ && owners.size() == 1) {""",
        "dflash_cpp.c14_spec_sam",
    )

    # 5. Feed committed assistant tokens into shared cross-request SAM pool (both tree and linear paths)
    src = _replace_exact(
        src,
        """        record_history_tokens(
            state.token_history, state.ngram_index, s_pos + 1,
            accepted_tokens.data(), accepted_tokens.size());""",
        """        record_history_tokens(
            state.token_history, state.ngram_index, s_pos + 1,
            accepted_tokens.data(), accepted_tokens.size());
        if (sam_decoding_ && sam_shared_pool_) {
          for (const Token t : accepted_tokens) {
            shared_sam_.extend(t);
          }
        }""",
        "dflash_cpp.c14_shared_tree_commit",
    )

    src = _replace_exact(
        src,
        """        record_history_tokens(
            state.token_history,
            state.ngram_index,
            s_pos + 1,
            burst.tokens.data(),
            burst.tokens.size());""",
        """        record_history_tokens(
            state.token_history,
            state.ngram_index,
            s_pos + 1,
            burst.tokens.data(),
            burst.tokens.size());
        if (sam_decoding_ && sam_shared_pool_) {
          for (const Token t : burst.tokens) {
            shared_sam_.extend(t);
          }
        }""",
        "dflash_cpp.c14_shared_linear_commit",
    )
    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c13 = _load_c13()
    modified = list(c13.apply_all(root))

    patches = [
        ("examples/models/muse-glimmer/runtime/cuda_dflash_executor.h", patch_dflash_header_c14),
        ("examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp", patch_dflash_cpp_c14),
    ]
    for rel, fn in patches:
        p = root / rel
        orig = p.read_text(encoding="utf-8")
        upd = fn(orig)
        if upd != orig:
            p.write_text(upd, encoding="utf-8")
            if p not in modified:
                modified.append(p)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c14] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
