#pragma once

// Lightweight, zero-dependency, cross-platform flat Suffix Automaton (SAM) for
// speculative decoding (`SAM-in-Tree` / `Repo-SAM` persistent corpus + verbatim
// prompt+output continuation). Uses 4 inline edges per state + contiguous overflow
// arena (zero per-state heap malloc), tracks true most-recent occurrence via
// (last_end, prev_end), respects document-boundary sentinel `kDocSep = -1`, and
// slide-rebuilds when full instead of silently dropping new tokens.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace glimmer {

class SuffixAutomaton {
 public:
  static constexpr int32_t kDocSep = -1;
  static constexpr int kInlineEdges = 4;

  explicit SuffixAutomaton(size_t max_tokens = 262144) : max_tokens_(max_tokens) {
    reset();
  }

  void reset() {
    states_.clear();
    arena_.clear();
    tokens_.clear();
    if (states_.capacity() < 1024) states_.reserve(1024);
    if (arena_.capacity() < 256) arena_.reserve(256);
    states_.push_back(State{});
    last_ = 0;
  }

  void reset_with_cap(size_t max_tokens) {
    max_tokens_ = max_tokens;
    reset();
  }

  void push(int32_t tok) {
    if (tokens_.size() >= max_tokens_) {
      // Slide-rebuild keeping newest half instead of silently freezing.
      size_t keep = max_tokens_ / 2;
      if (keep == 0 || keep >= tokens_.size()) {
        reset();
      } else {
        std::vector<int32_t> tail(tokens_.end() - static_cast<std::ptrdiff_t>(keep), tokens_.end());
        reset();
        for (int32_t t : tail) push_unchecked(t);
      }
    }
    push_unchecked(tok);
  }

  void extend(const int32_t* toks, size_t n) {
    for (size_t i = 0; i < n; ++i) push(toks[i]);
  }

  void ingest_document(const int32_t* toks, size_t n) {
    if (n == 0) return;
    if (!tokens_.empty() && tokens_.back() != kDocSep) push(kDocSep);
    extend(toks, n);
  }

  int match_continuation(
      const int32_t* query, int qlen,
      int max_out, int32_t* out_toks, int* out_n) const {
    int32_t branches[1][32];
    int bn[1] = {0};
    int bml[1] = {0};
    int nb = match_continuations(query, qlen, 1, std::min(max_out, 32), branches, bn, bml, nullptr);
    if (nb <= 0) {
      *out_n = 0;
      return 0;
    }
    for (int i = 0; i < bn[0]; ++i) out_toks[i] = branches[0][i];
    *out_n = bn[0];
    return bml[0];
  }

  // Single-branch verbatim continuation up to 64 tokens (used by sam64 on tree64 builds).
  int match_continuation_long(
      const int32_t* query, int qlen,
      int max_out, int32_t* out_toks, int* out_n, int* out_hits = nullptr) const {
    *out_n = 0;
    if (out_hits) *out_hits = 0;
    if (qlen <= 0 || tokens_.empty() || max_out <= 0) return 0;
    int32_t cur = 0;
    int match_len = 0, best_len = 0, best_end = -1;
    int32_t best_state = -1;
    int total = static_cast<int>(tokens_.size());
    int cap_out = std::min(max_out, 64);
    auto earlier_end = [&](int32_t st) -> int {
      int limit = total - 1;
      const State& S = states_[st];
      if (S.last_end >= 0 && S.last_end < limit) return S.last_end;
      if (S.prev_end >= 0 && S.prev_end < limit) return S.prev_end;
      return -1;
    };
    int start = std::max(0, qlen - 64);
    for (int i = start; i < qlen; ++i) {
      int32_t t = query[i];
      if (t == kDocSep) { cur = 0; match_len = 0; continue; }
      while (cur != 0 && find_edge(cur, t) < 0) {
        cur = states_[cur].link;
        match_len = states_[cur].len;
      }
      int32_t nxt = find_edge(cur, t);
      if (nxt >= 0) { cur = nxt; ++match_len; }
      else { cur = 0; match_len = 0; }
      if (i == qlen - 1 && match_len > 0) {
        int32_t s = cur;
        int slen = match_len;
        while (s > 0) {
          int ep = earlier_end(s);
          if (ep >= 0 && tokens_[ep + 1] != kDocSep) {
            best_len = std::min(slen, states_[s].len);
            best_end = ep;
            best_state = s;
            break;
          }
          s = states_[s].link;
          if (s > 0) slen = std::min(slen, states_[s].len);
        }
      }
    }
    if (best_end < 0 || best_len < 2 || best_state <= 0) return 0;
    int n0 = 0;
    for (int p = best_end + 1; p < total && n0 < cap_out; ++p) {
      int32_t tok = tokens_[p];
      if (tok == kDocSep) break;
      out_toks[n0++] = tok;
    }
    if (n0 == 0) return 0;
    *out_n = n0;
    if (out_hits) *out_hits = static_cast<int>(states_[best_state].hits);
    return best_len;
  }

  // Matches the longest suffix of `query[0..qlen-1]` and returns up to `max_branches`
  // continuation branches (branch 0 = longest/most-recent earlier match; branches 1+ =
  // highest-frequency alternate continuations out of the matched suffix state).
  // Never crosses `kDocSep` when reading continuation tokens.
  // Returns the number of populated branches (0..max_branches).
  int match_continuations(
      const int32_t* query, int qlen,
      int max_branches, int max_out,
      int32_t out_toks[][32], int out_n[], int out_mlen[],
      int out_hits[] = nullptr) const {
    for (int b = 0; b < max_branches; ++b) {
      out_n[b] = 0;
      out_mlen[b] = 0;
      if (out_hits) out_hits[b] = 0;
    }
    if (qlen <= 0 || tokens_.empty() || max_out <= 0 || max_branches <= 0) return 0;

    int32_t cur = 0;
    int match_len = 0;
    int best_len = 0;
    int best_end = -1;
    int32_t best_state = -1;
    int total = static_cast<int>(tokens_.size());
    int cap_out = std::min(max_out, 32);

    auto earlier_end = [&](int32_t st, bool need_next) -> int {
      int limit = need_next ? (total - 1) : total;
      const State& S = states_[st];
      int ep = S.last_end;
      if (ep >= 0 && ep < limit) return ep;
      ep = S.prev_end;
      if (ep >= 0 && ep < limit) return ep;
      return -1;
    };

    int start = std::max(0, qlen - 64);
    for (int i = start; i < qlen; ++i) {
      int32_t t = query[i];
      if (t == kDocSep) {
        cur = 0;
        match_len = 0;
        continue;
      }
      while (cur != 0 && find_edge(cur, t) < 0) {
        cur = states_[cur].link;
        match_len = states_[cur].len;
      }
      int32_t nxt = find_edge(cur, t);
      if (nxt >= 0) {
        cur = nxt;
        ++match_len;
      } else {
        cur = 0;
        match_len = 0;
      }
      if (i == qlen - 1 && match_len > 0) {
        int32_t s = cur;
        int slen = match_len;
        while (s > 0) {
          int ep = earlier_end(s, true);
          if (ep >= 0 && tokens_[ep + 1] != kDocSep) {
            best_len = std::min(slen, states_[s].len);
            best_end = ep;
            best_state = s;
            break;
          }
          s = states_[s].link;
          if (s > 0) slen = std::min(slen, states_[s].len);
        }
      }
    }

    if (best_end < 0 || best_len < 2 || best_state <= 0) return 0;
    int n0 = 0;
    for (int p = best_end + 1; p < total && n0 < cap_out; ++p) {
      int32_t tok = tokens_[p];
      if (tok == kDocSep) break;
      out_toks[0][n0++] = tok;
    }
    if (n0 == 0) return 0;
    out_n[0] = n0;
    out_mlen[0] = best_len;
    if (out_hits) out_hits[0] = static_cast<int>(states_[best_state].hits);
    int n_branches = 1;

    if (max_branches > 1) {
      struct Alt {
        uint32_t hits;
        int32_t tok;
        int32_t ep;
      };
      Alt alts[16];
      int n_alts = 0;
      auto consider_alt = [&](int32_t tok, int32_t dst) {
        if (tok == out_toks[0][0] || tok == kDocSep || dst < 0) return;
        int ep2 = earlier_end(dst, false);
        if (ep2 < 0) return;
        uint32_t h = states_[dst].hits;
        if (n_alts < 16) {
          alts[n_alts++] = Alt{h, tok, ep2};
        } else {
          int mi = 0;
          for (int k = 1; k < 16; ++k) {
            if (alts[k].hits < alts[mi].hits) mi = k;
          }
          if (h > alts[mi].hits) alts[mi] = Alt{h, tok, ep2};
        }
      };
      const State& BS = states_[best_state];
      for (int k = 0; k < BS.in_len; ++k) consider_alt(BS.in_edges[k].tok, BS.in_edges[k].dst);
      for (int k = 0; k < BS.ov_len; ++k) {
        const Edge& e = arena_[BS.ov_off + k];
        consider_alt(e.tok, e.dst);
      }
      std::sort(alts, alts + n_alts, [](const Alt& a, const Alt& b) {
        return a.hits > b.hits;
      });
      for (int i = 0; i < n_alts && n_branches < max_branches; ++i) {
        int nb = 0;
        out_toks[n_branches][nb++] = alts[i].tok;
        for (int p = alts[i].ep + 1; p < total && nb < cap_out; ++p) {
          int32_t tok = tokens_[p];
          if (tok == kDocSep) break;
          out_toks[n_branches][nb++] = tok;
        }
        out_n[n_branches] = nb;
        out_mlen[n_branches] = best_len;
        if (out_hits) out_hits[n_branches] = static_cast<int>(alts[i].hits);
        ++n_branches;
      }
    }
    return n_branches;
  }

  size_t size() const { return tokens_.size(); }
  size_t max_tokens() const { return max_tokens_; }

 private:
  struct Edge {
    int32_t tok = 0;
    int32_t dst = -1;
  };
  struct State {
    int32_t len = 0;
    int32_t link = -1;
    int32_t last_end = -1;
    int32_t prev_end = -1;
    uint32_t hits = 1;
    uint32_t ov_off = 0;
    uint16_t ov_len = 0;
    uint16_t ov_cap = 0;
    uint8_t in_len = 0;
    uint8_t _pad[3] = {};
    Edge in_edges[kInlineEdges];
  };

  inline void record_end(int32_t st, int32_t pos) {
    State& S = states_[st];
    if (S.last_end != pos) {
      S.prev_end = S.last_end;
      S.last_end = pos;
    }
  }

  inline int32_t find_edge(int32_t st, int32_t tok) const {
    const State& S = states_[st];
    for (int i = 0; i < S.in_len; ++i) {
      if (S.in_edges[i].tok == tok) return S.in_edges[i].dst;
    }
    for (int i = 0; i < S.ov_len; ++i) {
      const Edge& e = arena_[S.ov_off + i];
      if (e.tok == tok) return e.dst;
    }
    return -1;
  }

  inline void set_edge(int32_t st, int32_t tok, int32_t dst) {
    State& S = states_[st];
    for (int i = 0; i < S.in_len; ++i) {
      if (S.in_edges[i].tok == tok) {
        S.in_edges[i].dst = dst;
        return;
      }
    }
    for (int i = 0; i < S.ov_len; ++i) {
      Edge& e = arena_[S.ov_off + i];
      if (e.tok == tok) {
        e.dst = dst;
        return;
      }
    }
    if (S.in_len < kInlineEdges) {
      S.in_edges[S.in_len++] = Edge{tok, dst};
      return;
    }
    if (S.ov_len == S.ov_cap) {
      uint32_t old_off = S.ov_off;
      uint16_t old_len = S.ov_len;
      uint16_t new_cap = (S.ov_cap == 0) ? 8 : static_cast<uint16_t>(std::min<uint32_t>(S.ov_cap * 2u, 65535u));
      if (new_cap == S.ov_len) return;  // saturated extreme fan-out guard
      uint32_t new_off = static_cast<uint32_t>(arena_.size());
      arena_.resize(static_cast<size_t>(new_off) + new_cap);
      for (uint16_t i = 0; i < old_len; ++i) {
        arena_[new_off + i] = arena_[old_off + i];
      }
      states_[st].ov_off = new_off;
      states_[st].ov_cap = new_cap;
      states_[st].ov_len = old_len;
    }
    State& S2 = states_[st];
    arena_[S2.ov_off + S2.ov_len++] = Edge{tok, dst};
  }

  inline void clone_overflow(int32_t dst_st, int32_t src_st) {
    uint16_t len = states_[src_st].ov_len;
    if (len == 0) {
      states_[dst_st].ov_off = 0;
      states_[dst_st].ov_len = 0;
      states_[dst_st].ov_cap = 0;
      return;
    }
    uint32_t src_off = states_[src_st].ov_off;
    uint32_t new_off = static_cast<uint32_t>(arena_.size());
    uint16_t new_cap = len;
    arena_.resize(static_cast<size_t>(new_off) + new_cap);
    for (uint16_t i = 0; i < len; ++i) {
      arena_[new_off + i] = arena_[src_off + i];
    }
    states_[dst_st].ov_off = new_off;
    states_[dst_st].ov_len = len;
    states_[dst_st].ov_cap = new_cap;
  }

  void push_unchecked(int32_t tok) {
    int32_t pos = static_cast<int32_t>(tokens_.size());
    tokens_.push_back(tok);

    int32_t cur = static_cast<int32_t>(states_.size());
    states_.push_back(State{});
    states_[cur].len = states_[last_].len + 1;
    states_[cur].last_end = pos;
    states_[cur].prev_end = -1;
    states_[cur].hits = 1;

    int32_t p = last_;
    while (p != -1 && find_edge(p, tok) < 0) {
      set_edge(p, tok, cur);
      p = states_[p].link;
    }
    if (p == -1) {
      states_[cur].link = 0;
    } else {
      int32_t q = find_edge(p, tok);
      ++states_[q].hits;
      if (states_[p].len + 1 == states_[q].len) {
        states_[cur].link = q;
      } else {
        int32_t clone = static_cast<int32_t>(states_.size());
        states_.push_back(states_[q]);
        states_[clone].len = states_[p].len + 1;
        clone_overflow(clone, q);
        while (p != -1) {
          int32_t nxt = find_edge(p, tok);
          if (nxt != q) break;
          set_edge(p, tok, clone);
          p = states_[p].link;
        }
        states_[q].link = clone;
        states_[cur].link = clone;
      }
      // Propagate true most-recent occurrence up to 16 suffix-link ancestors (bounded O(1)).
      int32_t a = states_[cur].link;
      for (int hop = 0; hop < 16 && a > 0; ++hop) {
        record_end(a, pos);
        a = states_[a].link;
      }
    }
    last_ = cur;
  }

  size_t max_tokens_;
  std::vector<State> states_;
  std::vector<Edge> arena_;
  std::vector<int32_t> tokens_;
  int32_t last_ = 0;
};

}  // namespace glimmer
