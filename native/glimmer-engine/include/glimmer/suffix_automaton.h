#pragma once

// Lightweight, zero-dependency, cross-platform Suffix Automaton (SAM) for
// speculative decoding (`SAM-in-Tree` / verbatim prompt+output continuation).
// Tracks token sequences in O(1) amortized time per appended token.

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace glimmer {

class SuffixAutomaton {
 public:
  explicit SuffixAutomaton(size_t max_tokens = 131072) : max_tokens_(max_tokens) {
    reset();
  }

  void reset() {
    states_.clear();
    states_.reserve(1024);
    states_.push_back(State{});
    tokens_.clear();
    last_ = 0;
  }

  void push(int32_t tok) {
    if (tokens_.size() >= max_tokens_) return;
    int32_t pos = static_cast<int32_t>(tokens_.size());
    tokens_.push_back(tok);

    int32_t cur = static_cast<int32_t>(states_.size());
    states_.push_back(State{});
    states_[cur].len = states_[last_].len + 1;
    states_[cur].end_pos = pos;
    states_[cur].first_end = pos;
    states_[cur].hits = 1;

    int32_t p = last_;
    while (p != -1 && states_[p].next.find(tok) == states_[p].next.end()) {
      states_[p].next[tok] = cur;
      p = states_[p].link;
    }
    if (p == -1) {
      states_[cur].link = 0;
    } else {
      int32_t q = states_[p].next[tok];
      ++states_[q].hits;
      if (states_[p].len + 1 == states_[q].len) {
        states_[cur].link = q;
      } else {
        int32_t clone = static_cast<int32_t>(states_.size());
        states_.push_back(states_[q]);
        states_[clone].len = states_[p].len + 1;
        while (p != -1) {
          auto it = states_[p].next.find(tok);
          if (it == states_[p].next.end() || it->second != q) break;
          it->second = clone;
          p = states_[p].link;
        }
        states_[q].link = clone;
        states_[cur].link = clone;
      }
    }
    last_ = cur;
  }

  void extend(const int32_t* toks, size_t n) {
    for (size_t i = 0; i < n; ++i) push(toks[i]);
  }

  int match_continuation(
      const int32_t* query, int qlen,
      int max_out, int32_t* out_toks, int* out_n) const {
    int32_t branches[1][32];
    int bn[1] = {0};
    int bml[1] = {0};
    int nb = match_continuations(query, qlen, 1, std::min(max_out, 32), branches, bn, bml);
    if (nb <= 0) {
      *out_n = 0;
      return 0;
    }
    for (int i = 0; i < bn[0]; ++i) out_toks[i] = branches[0][i];
    *out_n = bn[0];
    return bml[0];
  }

  // Matches the longest suffix of `query[0..qlen-1]` and returns up to `max_branches`
  // continuation branches (branch 0 = longest/most-recent earlier match; branches 1+ =
  // highest-frequency alternate continuations out of the matched suffix state).
  // Returns the number of populated branches (0..max_branches).
  int match_continuations(
      const int32_t* query, int qlen,
      int max_branches, int max_out,
      int32_t out_toks[][32], int out_n[], int out_mlen[]) const {
    for (int b = 0; b < max_branches; ++b) {
      out_n[b] = 0;
      out_mlen[b] = 0;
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
      int ep = states_[st].end_pos;
      if (ep >= 0 && ep < limit) return ep;
      int fe = states_[st].first_end;
      if (fe >= 0 && fe < limit) return fe;
      return -1;
    };

    int start = std::max(0, qlen - 64);
    for (int i = start; i < qlen; ++i) {
      int32_t t = query[i];
      while (cur != 0 && states_[cur].next.find(t) == states_[cur].next.end()) {
        cur = states_[cur].link;
        match_len = states_[cur].len;
      }
      auto it = states_[cur].next.find(t);
      if (it != states_[cur].next.end()) {
        cur = it->second;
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
          if (ep >= 0) {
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
      out_toks[0][n0++] = tokens_[p];
    }
    if (n0 == 0) return 0;
    out_n[0] = n0;
    out_mlen[0] = best_len;
    int n_branches = 1;

    if (max_branches > 1) {
      struct Alt {
        uint32_t hits;
        int32_t tok;
        int32_t ep;
      };
      std::vector<Alt> alts;
      alts.reserve(states_[best_state].next.size());
      for (const auto& kv : states_[best_state].next) {
        if (kv.first == out_toks[0][0]) continue;
        int ep2 = earlier_end(kv.second, false);
        if (ep2 >= 0) {
          alts.push_back(Alt{states_[kv.second].hits, kv.first, ep2});
        }
      }
      std::sort(alts.begin(), alts.end(), [](const Alt& a, const Alt& b) {
        return a.hits > b.hits;
      });
      for (size_t i = 0; i < alts.size() && n_branches < max_branches; ++i) {
        int nb = 0;
        out_toks[n_branches][nb++] = alts[i].tok;
        for (int p = alts[i].ep + 1; p < total && nb < cap_out; ++p) {
          out_toks[n_branches][nb++] = tokens_[p];
        }
        out_n[n_branches] = nb;
        out_mlen[n_branches] = best_len;
        ++n_branches;
      }
    }
    return n_branches;
  }

  size_t size() const { return tokens_.size(); }

 private:
  struct State {
    int32_t len = 0;
    int32_t link = -1;
    int32_t end_pos = -1;
    int32_t first_end = -1;
    uint32_t hits = 1;
    std::unordered_map<int32_t, int32_t> next;
  };
  size_t max_tokens_;
  std::vector<State> states_;
  std::vector<int32_t> tokens_;
  int32_t last_ = 0;
};

}  // namespace glimmer
