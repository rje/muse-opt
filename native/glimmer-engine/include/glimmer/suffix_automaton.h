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

    int32_t p = last_;
    while (p != -1 && states_[p].next.find(tok) == states_[p].next.end()) {
      states_[p].next[tok] = cur;
      p = states_[p].link;
    }
    if (p == -1) {
      states_[cur].link = 0;
    } else {
      int32_t q = states_[p].next[tok];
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

  // Matches the longest suffix of `query[0..qlen-1]` (excluding the very last
  // occurrence if `end_pos == tokens_.size() - 1` when we need continuation tokens)
  // and returns up to `max_out` continuation tokens starting right after the match.
  // Returns matched suffix length (0 if no usable continuation exists).
  int match_continuation(
      const int32_t* query, int qlen,
      int max_out, int32_t* out_toks, int* out_n) const {
    *out_n = 0;
    if (qlen <= 0 || tokens_.empty() || max_out <= 0) return 0;

    // Search the last min(qlen, 32) query tokens from the root via suffix transitions.
    // To avoid matching the trivial current end, walk backwards trying the longest suffix.
    int32_t cur = 0;
    int match_len = 0;
    int best_len = 0;
    int best_end = -1;
    int total = static_cast<int>(tokens_.size());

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
        // Walk suffix links to find a state with an earlier end_pos that has continuation tokens.
        int32_t s = cur;
        int slen = match_len;
        while (s > 0) {
          int ep = states_[s].end_pos;
          if (ep >= 0 && ep + 1 < total) {
            best_len = std::min(slen, states_[s].len);
            best_end = ep;
            break;
          }
          s = states_[s].link;
          if (s > 0) slen = std::min(slen, states_[s].len);
        }
      }
    }

    if (best_end < 0 || best_len < 2) return 0;
    int n = 0;
    for (int p = best_end + 1; p < total && n < max_out; ++p) {
      out_toks[n++] = tokens_[p];
    }
    *out_n = n;
    return best_len;
  }

  size_t size() const { return tokens_.size(); }

 private:
  struct State {
    int32_t len = 0;
    int32_t link = -1;
    int32_t end_pos = -1;
    std::unordered_map<int32_t, int32_t> next;
  };
  size_t max_tokens_;
  std::vector<State> states_;
  std::vector<int32_t> tokens_;
  int32_t last_ = 0;
};

}  // namespace glimmer
