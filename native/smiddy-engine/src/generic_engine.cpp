#include "smiddy/generic_engine.h"

#include "runtime/context.h"
#include "runtime/model_builder.h"
#include "runtime/subop_prof.h"
#include "runtime/weights.h"
#include "smiddy/generic_ops.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace smiddy {

namespace {
std::vector<int32_t> parse_dev_csv(const char* s) {
  std::vector<int32_t> out;
  if (!s || !*s) return out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
  }
  return out;
}

// Strictly-lossless online Suffix Automaton (0 VRAM) for hybrid SAM + DFlash2 drafting.
struct GenericSam {
  struct Node {
    int link = -1;
    int len = 0;
    int end_pos = -1;
    int32_t in_k[4] = {};
    int32_t in_v[4] = {};
    int n_in = 0;
    std::vector<std::pair<int32_t, int32_t>> extra;
  };
  std::vector<Node> st;
  std::vector<int32_t> hist;
  int last = 0;

  void reset(size_t reserve_toks = 0) {
    st.clear();
    hist.clear();
    if (reserve_toks > 0) {
      st.reserve(reserve_toks * 2 + 16);
      hist.reserve(reserve_toks + 256);
    }
    st.emplace_back();
    last = 0;
  }

  int find_edge(int s, int32_t tok) const {
    const Node& nd = st[s];
    for (int i = 0; i < nd.n_in; ++i) {
      if (nd.in_k[i] == tok) return nd.in_v[i];
    }
    for (const auto& kv : nd.extra) {
      if (kv.first == tok) return kv.second;
    }
    return -1;
  }

  void set_edge(int s, int32_t tok, int to) {
    Node& nd = st[s];
    for (int i = 0; i < nd.n_in; ++i) {
      if (nd.in_k[i] == tok) { nd.in_v[i] = to; return; }
    }
    for (auto& kv : nd.extra) {
      if (kv.first == tok) { kv.second = to; return; }
    }
    if (nd.n_in < 4) {
      nd.in_k[nd.n_in] = tok;
      nd.in_v[nd.n_in] = to;
      ++nd.n_in;
    } else {
      nd.extra.emplace_back(tok, to);
    }
  }

  void extend(int32_t tok, int* out_match_len = nullptr, int* out_prev_ep = nullptr) {
    hist.push_back(tok);
    const int pos = static_cast<int>(hist.size()) - 1;
    const int cur = static_cast<int>(st.size());
    st.emplace_back();
    st[cur].len = st[last].len + 1;
    st[cur].end_pos = pos;
    int p = last;
    while (p != -1 && find_edge(p, tok) == -1) {
      set_edge(p, tok, cur);
      p = st[p].link;
    }
    if (p == -1) {
      st[cur].link = 0;
    } else {
      int q = find_edge(p, tok);
      if (st[p].len + 1 == st[q].len) {
        st[cur].link = q;
      } else {
        const int clone = static_cast<int>(st.size());
        Node cloned = st[q];
        cloned.len = st[p].len + 1;
        st.push_back(std::move(cloned));
        while (p != -1 && find_edge(p, tok) == q) {
          set_edge(p, tok, clone);
          p = st[p].link;
        }
        st[q].link = clone;
        st[cur].link = clone;
      }
    }
    last = cur;
    const int u = st[cur].link;
    if (out_match_len) *out_match_len = (u > 0) ? st[u].len : 0;
    if (out_prev_ep) *out_prev_ep = (u > 0) ? st[u].end_pos : -1;
    // Freshen end_pos AFTER reading prev_ep so future matches see the latest occurrence without self-match.
    if (u > 0) st[u].end_pos = pos;
  }

  int propose(int32_t* out_toks, int max_k, int cur_mlen, int cur_prev_ep) const {
    if (cur_mlen <= 0 || cur_prev_ep < 0 || cur_prev_ep + 1 >= static_cast<int>(hist.size()) || max_k <= 0) {
      return 0;
    }
    const int avail = std::min(max_k, static_cast<int>(hist.size()) - 1 - cur_prev_ep);
    for (int i = 0; i < avail; ++i) {
      out_toks[i] = hist[cur_prev_ep + 1 + i];
    }
    return avail;
  }
};
}  // namespace

using runtime::CompiledLayer;
using runtime::DensePrefetchState;
using runtime::LinearProj;
using runtime::RuntimeContext;
using runtime::TargetDraftContext;
using runtime::prefetch_dense_nvfp4;
using runtime::run_linear;
using runtime::sample_logits_host;
using runtime::set_err;

struct GenericEngine::Impl {
  struct TpWorker {
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<cudaError_t()> job;
    cudaError_t result = cudaSuccess;
    bool has_job = false;
    bool done = false;
    bool stop = false;
    std::thread th;

    void start() {
      th = std::thread([this]() {
        for (;;) {
          std::function<cudaError_t()> fn;
          {
            std::unique_lock<std::mutex> lk(mu);
            cv_work.wait(lk, [&]() { return has_job || stop; });
            if (stop && !has_job) return;
            fn = std::move(job);
            has_job = false;
          }
          cudaError_t r = fn();
          {
            std::lock_guard<std::mutex> lk(mu);
            result = r;
            done = true;
          }
          cv_done.notify_one();
        }
      });
    }
    void submit(std::function<cudaError_t()> fn) {
      std::lock_guard<std::mutex> lk(mu);
      job = std::move(fn);
      has_job = true;
      done = false;
      cv_work.notify_one();
    }
    cudaError_t wait() {
      std::unique_lock<std::mutex> lk(mu);
      cv_done.wait(lk, [&]() { return done; });
      return result;
    }
    ~TpWorker() {
      if (th.joinable()) {
        {
          std::lock_guard<std::mutex> lk(mu);
          stop = true;
        }
        cv_work.notify_one();
        th.join();
      }
    }
  };

  WeightArchive archive;
  std::vector<std::unique_ptr<RuntimeContext>> stages;
  std::vector<bool> p2p_next;
  std::vector<bool> p2p_to_last;
  std::vector<bool> stage_has_remote_tap;
  __nv_bfloat16* h_pp_bounce = nullptr;
  size_t pp_bounce_elems = 0;
  bool pp_force_bounce = false;

  bool tp_mode = false;
  bool tp_p2p = false;
  std::unique_ptr<TpWorker> tp_worker;
  __nv_bfloat16* tp_dev_buf[2][2] = {};
  __nv_bfloat16* tp_host_buf[2][2] = {};
  uint32_t* tp_h_flags = nullptr;
  uint32_t* tp_d_flags[2] = {};
  uint32_t* tp_d_seq[2] = {};

  RuntimeContext& first() { return *stages.front(); }
  const RuntimeContext& first() const { return *stages.front(); }
  RuntimeContext& last() { return tp_mode ? *stages.front() : *stages.back(); }
  const RuntimeContext& last() const { return tp_mode ? *stages.front() : *stages.back(); }
  bool is_multi_gpu() const { return stages.size() > 1; }

  struct StageCheckpoint {
    std::vector<std::vector<uint8_t>> gdn_bufs;
    std::vector<std::vector<uint8_t>> ple_bufs;
    std::vector<std::vector<int32_t>> ple_prevs;
    std::vector<std::vector<uint8_t>> qsa_bufs;
    std::vector<std::vector<uint8_t>> swa_bufs;
  };
  struct HostBlob {
    uint8_t* ptr = nullptr;
    size_t len = 0;
    bool pinned = false;
    std::vector<uint8_t> fallback;

    HostBlob() = default;
    HostBlob(const HostBlob&) = delete;
    HostBlob& operator=(const HostBlob&) = delete;
    HostBlob(HostBlob&& o) noexcept
        : ptr(o.ptr), len(o.len), pinned(o.pinned), fallback(std::move(o.fallback)) {
      o.ptr = nullptr;
      o.len = 0;
      o.pinned = false;
    }
    HostBlob& operator=(HostBlob&& o) noexcept {
      if (this != &o) {
        release();
        ptr = o.ptr;
        len = o.len;
        pinned = o.pinned;
        fallback = std::move(o.fallback);
        o.ptr = nullptr;
        o.len = 0;
        o.pinned = false;
      }
      return *this;
    }
    ~HostBlob() { release(); }

    void release() {
      if (pinned && ptr) {
        cudaFreeHost(ptr);
      }
      ptr = nullptr;
      len = 0;
      pinned = false;
      fallback.clear();
    }

    bool allocate(size_t bytes, bool allow_pinned) {
      release();
      if (bytes == 0) return true;
      if (allow_pinned) {
        void* p = nullptr;
        if (cudaMallocHost(&p, bytes) == cudaSuccess && p != nullptr) {
          ptr = static_cast<uint8_t*>(p);
          len = bytes;
          pinned = true;
          return true;
        }
        cudaGetLastError();
      }
      try {
        fallback.resize(bytes);
        ptr = fallback.data();
        len = bytes;
        pinned = false;
        return true;
      } catch (...) {
        return false;
      }
    }

    uint8_t* data() { return ptr; }
    const uint8_t* data() const { return ptr; }
    size_t size() const { return len; }
  };

  struct KvHostSlot {
    std::vector<int32_t> tokens;
    int dirty_len = 0;
    int prompt_len = 0;
    std::vector<int32_t> snap_tokens;
    int snap_prompt_len = 0;
    std::vector<StageCheckpoint> end_stages;
    std::vector<StageCheckpoint> snap_stages;
    HostBlob kv_blob;
    std::vector<uint8_t> drafter_blob;
    int drafter_cached_len = 0;
    int drafter_dirty_len = 0;
    int drafter_snap_pos = 0;
    std::vector<std::vector<uint8_t>> drafter_snap_k;
    std::vector<std::vector<uint8_t>> drafter_snap_v;
    size_t total_bytes = 0;
    uint64_t lru_tick = 0;
  };

  std::vector<int32_t> cached_tokens;
  int cached_dirty_len = 0;
  int last_prompt_len = 0;
  std::vector<int32_t> snap_tokens;
  int cached_prompt_len = 0;
  std::vector<StageCheckpoint> snap_stages;

  std::vector<KvHostSlot> kv_ram_slots;
  size_t kv_ram_budget_bytes = 4096ULL * 1024 * 1024;
  size_t kv_ram_used_bytes = 0;
  uint64_t kv_ram_clock = 0;

  void clear_prefix_cache() {
    cached_tokens.clear();
    cached_dirty_len = 0;
    last_prompt_len = 0;
    snap_tokens.clear();
    cached_prompt_len = 0;
    snap_stages.clear();
  }

  void evict_kv_ram_to_budget(size_t reserve_bytes) {
    while (!kv_ram_slots.empty() && (kv_ram_used_bytes + reserve_bytes > kv_ram_budget_bytes)) {
      size_t oldest = 0;
      for (size_t i = 1; i < kv_ram_slots.size(); ++i) {
        if (kv_ram_slots[i].lru_tick < kv_ram_slots[oldest].lru_tick) oldest = i;
      }
      kv_ram_used_bytes -= kv_ram_slots[oldest].total_bytes;
      kv_ram_slots.erase(kv_ram_slots.begin() + static_cast<ptrdiff_t>(oldest));
    }
  }

  size_t estimate_kv_blob_bytes(int tok_len, int dirty_len) const {
    size_t total = 0;
    for (const auto& S : stages) {
      for (int li = S->li_begin; li < S->li_end; ++li) {
        const auto& L = S->layers[li];
        if (L.seq_mixer.kind != runtime::SequenceMixer::Kind::Attention) continue;
        const auto& attn = L.seq_mixer.attn;
        const int rows = attn.kv.snapshot_rows(tok_len, dirty_len);
        total += attn.kv.rows_bytes(rows);
        if (attn.has_draft_kv) {
          const int drows = attn.draft_kv.snapshot_rows(tok_len, dirty_len);
          total += attn.draft_kv.rows_bytes(drows);
        }
      }
    }
    return total;
  }

  static size_t checkpoint_vec_bytes(const std::vector<StageCheckpoint>& cks) {
    size_t total = 0;
    for (const auto& ck : cks) {
      for (const auto& b : ck.gdn_bufs) total += b.size();
      for (const auto& b : ck.ple_bufs) total += b.size();
      for (const auto& b : ck.qsa_bufs) total += b.size();
      for (const auto& b : ck.swa_bufs) total += b.size();
    }
    return total;
  }

  bool capture_stage_checkpoints(std::vector<StageCheckpoint>& out, bool include_swa) {
    out.resize(stages.size());
    for (size_t si = 0; si < stages.size(); ++si) {
      auto& S = *stages[si];
      auto& ck = out[si];
      const int n_l = S.li_end - S.li_begin;
      ck.gdn_bufs.resize(n_l);
      ck.ple_bufs.resize(n_l);
      ck.ple_prevs.resize(n_l);
      ck.qsa_bufs.resize(n_l);
      ck.swa_bufs.resize(n_l);
      cudaSetDevice(S.device_id);
      for (int li = S.li_begin; li < S.li_end; ++li) {
        const int idx = li - S.li_begin;
        const auto& L = S.layers[li];
        if (L.ple.enabled) {
          size_t nb = L.ple.state_bytes();
          ck.ple_bufs[idx].resize(nb);
          if (L.ple.save_state_to_host(nb ? ck.ple_bufs[idx].data() : nullptr, ck.ple_prevs[idx], S.stream) != cudaSuccess) {
            return false;
          }
        }
        if (L.seq_mixer.kind == runtime::SequenceMixer::Kind::GatedDeltaNet) {
          size_t nb = L.seq_mixer.gdn.state_bytes();
          ck.gdn_bufs[idx].resize(nb);
          if (nb && L.seq_mixer.gdn.save_state_to_host(ck.gdn_bufs[idx].data(), S.stream) != cudaSuccess) {
            return false;
          }
        } else {
          if (L.seq_mixer.attn.qsa.enabled) {
            size_t qb = L.seq_mixer.attn.qsa.state_bytes();
            ck.qsa_bufs[idx].resize(qb);
            if (qb && L.seq_mixer.attn.qsa.save_state_to_host(ck.qsa_bufs[idx].data(), S.stream) != cudaSuccess) {
              return false;
            }
          }
          if (include_swa && L.seq_mixer.attn.kv.ring_mode) {
            size_t rb = L.seq_mixer.attn.kv.ring_bytes();
            ck.swa_bufs[idx].resize(rb);
            if (rb && L.seq_mixer.attn.kv.save_ring_to_host(ck.swa_bufs[idx].data(), S.stream) != cudaSuccess) {
              return false;
            }
          } else {
            ck.swa_bufs[idx].clear();
          }
        }
      }
      if (cudaStreamSynchronize(S.stream) != cudaSuccess) return false;
    }
    return true;
  }

  bool apply_stage_checkpoints(const std::vector<StageCheckpoint>& cks, bool include_swa) {
    if (cks.size() != stages.size()) return false;
    for (size_t si = 0; si < stages.size(); ++si) {
      auto& S = *stages[si];
      const auto& ck = cks[si];
      const int n_l = S.li_end - S.li_begin;
      if (static_cast<int>(ck.gdn_bufs.size()) != n_l) return false;
      cudaSetDevice(S.device_id);
      for (int li = S.li_begin; li < S.li_end; ++li) {
        const int idx = li - S.li_begin;
        auto& L = S.layers[li];
        if (L.ple.enabled) {
          size_t nb = L.ple.state_bytes();
          if (ck.ple_bufs[idx].size() != nb) return false;
          if (L.ple.load_state_from_host(nb ? ck.ple_bufs[idx].data() : nullptr, ck.ple_prevs[idx], S.stream) != cudaSuccess) {
            return false;
          }
        }
        if (L.seq_mixer.kind == runtime::SequenceMixer::Kind::GatedDeltaNet) {
          size_t nb = L.seq_mixer.gdn.state_bytes();
          if (nb && (ck.gdn_bufs[idx].size() != nb ||
                     L.seq_mixer.gdn.load_state_from_host(ck.gdn_bufs[idx].data(), S.stream) != cudaSuccess)) {
            return false;
          }
        } else {
          if (L.seq_mixer.attn.qsa.enabled) {
            size_t qb = L.seq_mixer.attn.qsa.state_bytes();
            if (qb && (ck.qsa_bufs[idx].size() != qb ||
                       L.seq_mixer.attn.qsa.load_state_from_host(ck.qsa_bufs[idx].data(), S.stream) != cudaSuccess)) {
              return false;
            }
          }
          if (include_swa && L.seq_mixer.attn.kv.ring_mode) {
            size_t rb = L.seq_mixer.attn.kv.ring_bytes();
            if (rb && (ck.swa_bufs[idx].size() != rb ||
                       L.seq_mixer.attn.kv.load_ring_from_host(ck.swa_bufs[idx].data(), S.stream) != cudaSuccess)) {
              return false;
            }
          }
        }
      }
    }
    return true;
  }

  void save_gpu_kv_to_ram() {
    if (kv_ram_budget_bytes == 0) return;
    const int tok_len = static_cast<int>(cached_tokens.size());
    if (tok_len < 256) return;
    const int dirty = std::max(cached_dirty_len, tok_len);
    const size_t kv_need = estimate_kv_blob_bytes(tok_len, dirty);
    auto& C = last();
    const bool has_dr = (C.drafter && C.drafter->enabled() && C.drafter->has_host_kv());
    const size_t dr_need = has_dr ? C.drafter->host_slot_bytes() : 0;
    const size_t snap_need = checkpoint_vec_bytes(snap_stages);
    const size_t est_need = kv_need + dr_need + snap_need;
    if (est_need == 0 || est_need > kv_ram_budget_bytes) return;

    // Deduplicate stale prefix snapshots from the same growing conversation thread.
    for (size_t i = kv_ram_slots.size(); i-- > 0;) {
      const auto& st = kv_ram_slots[i].tokens;
      if (st.size() <= cached_tokens.size() &&
          std::equal(st.begin(), st.end(), cached_tokens.begin())) {
        kv_ram_used_bytes -= kv_ram_slots[i].total_bytes;
        kv_ram_slots.erase(kv_ram_slots.begin() + static_cast<ptrdiff_t>(i));
      }
    }

    KvHostSlot slot;
    slot.tokens = cached_tokens;
    slot.dirty_len = dirty;
    slot.prompt_len = last_prompt_len;
    slot.snap_tokens = snap_tokens;
    slot.snap_prompt_len = cached_prompt_len;
    slot.snap_stages = snap_stages;
    slot.lru_tick = ++kv_ram_clock;

    if (has_any_stateful_layers()) {
      if (!capture_stage_checkpoints(slot.end_stages, /*include_swa=*/false)) {
        cudaSetDevice(first().device_id);
        return;
      }
    }

    const size_t end_need = checkpoint_vec_bytes(slot.end_stages);
    size_t dr_snap_need = 0;
    size_t pinned_used = 0;
    for (const auto& s : kv_ram_slots) {
      if (s.kv_blob.pinned) pinned_used += s.kv_blob.size();
    }
    constexpr size_t kMaxPinnedKvBytes = 2048ULL * 1024 * 1024;
    const bool allow_pin = (pinned_used + kv_need <= kMaxPinnedKvBytes);
    if (!slot.kv_blob.allocate(kv_need, allow_pin)) {
      cudaSetDevice(first().device_id);
      return;
    }

    uint8_t* ptr = slot.kv_blob.data();
    for (size_t si = 0; si < stages.size(); ++si) {
      auto& S = *stages[si];
      cudaSetDevice(S.device_id);
      for (int li = S.li_begin; li < S.li_end; ++li) {
        const auto& L = S.layers[li];
        if (L.seq_mixer.kind != runtime::SequenceMixer::Kind::Attention) continue;
        const auto& attn = L.seq_mixer.attn;
        const int rows = attn.kv.snapshot_rows(tok_len, dirty);
        const size_t rb = attn.kv.rows_bytes(rows);
        if (rb > 0) {
          if (attn.kv.save_rows_to_host(rows, ptr, S.stream) != cudaSuccess) {
            cudaSetDevice(first().device_id);
            return;
          }
          ptr += rb;
        }
        if (attn.has_draft_kv) {
          const int drows = attn.draft_kv.snapshot_rows(tok_len, dirty);
          const size_t drb = attn.draft_kv.rows_bytes(drows);
          if (drb > 0) {
            if (attn.draft_kv.save_rows_to_host(drows, ptr, S.stream) != cudaSuccess) {
              cudaSetDevice(first().device_id);
              return;
            }
            ptr += drb;
          }
        }
      }
    }

    if (has_dr) {
      cudaSetDevice(C.device_id);
      if (!C.drafter->save_host_slot(
              slot.drafter_blob, &slot.drafter_cached_len, &slot.drafter_dirty_len,
              &slot.drafter_snap_pos, slot.drafter_snap_k, slot.drafter_snap_v, C.stream)) {
        cudaSetDevice(first().device_id);
        return;
      }
      for (const auto& b : slot.drafter_snap_k) dr_snap_need += b.size();
      for (const auto& b : slot.drafter_snap_v) dr_snap_need += b.size();
    }

    bool ok = true;
    for (auto& S : stages) {
      cudaSetDevice(S->device_id);
      if (cudaStreamSynchronize(S->stream) != cudaSuccess) ok = false;
    }
    cudaSetDevice(first().device_id);
    if (!ok) return;

    slot.total_bytes = slot.kv_blob.size() + slot.drafter_blob.size() +
                       snap_need + end_need + dr_snap_need;
    if (slot.total_bytes > kv_ram_budget_bytes) return;
    evict_kv_ram_to_budget(slot.total_bytes);
    kv_ram_used_bytes += slot.total_bytes;
    kv_ram_slots.push_back(std::move(slot));
  }

  bool restore_ram_kv_to_gpu(const KvHostSlot& slot, bool use_snap_checkpoint) {
    const int tok_len = static_cast<int>(slot.tokens.size());
    const size_t expect = estimate_kv_blob_bytes(tok_len, slot.dirty_len);
    if (expect != slot.kv_blob.size()) return false;

    const uint8_t* ptr = slot.kv_blob.data();
    for (size_t si = 0; si < stages.size(); ++si) {
      auto& S = *stages[si];
      cudaSetDevice(S.device_id);
      for (int li = S.li_begin; li < S.li_end; ++li) {
        auto& L = S.layers[li];
        if (L.seq_mixer.kind != runtime::SequenceMixer::Kind::Attention) continue;
        auto& attn = L.seq_mixer.attn;
        const int rows = attn.kv.snapshot_rows(tok_len, slot.dirty_len);
        const size_t rb = attn.kv.rows_bytes(rows);
        if (rb > 0) {
          if (attn.kv.load_rows_from_host(rows, ptr, S.stream) != cudaSuccess) {
            cudaSetDevice(first().device_id);
            return false;
          }
          ptr += rb;
        }
        if (attn.has_draft_kv) {
          const int drows = attn.draft_kv.snapshot_rows(tok_len, slot.dirty_len);
          const size_t drb = attn.draft_kv.rows_bytes(drows);
          if (drb > 0) {
            if (attn.draft_kv.load_rows_from_host(drows, ptr, S.stream) != cudaSuccess) {
              cudaSetDevice(first().device_id);
              return false;
            }
            ptr += drb;
          }
        }
      }
    }

    auto& C = last();
    const bool has_dr = (C.drafter && C.drafter->enabled() && C.drafter->has_host_kv());
    if (has_dr) {
      cudaSetDevice(C.device_id);
      if (!C.drafter->restore_host_slot(
              slot.drafter_blob, slot.drafter_cached_len, slot.drafter_dirty_len,
              slot.drafter_snap_pos, slot.drafter_snap_k, slot.drafter_snap_v, C.stream)) {
        cudaSetDevice(first().device_id);
        return false;
      }
      if (use_snap_checkpoint && C.drafter->has_ring_layers() && slot.snap_prompt_len > 0) {
        if (!C.drafter->restore_prefix_snapshot(slot.snap_prompt_len, C.stream)) {
          cudaSetDevice(first().device_id);
          return false;
        }
      }
    }

    if (use_snap_checkpoint) {
      if ((has_any_stateful_layers() || has_any_swa_ring_layers()) &&
          !apply_stage_checkpoints(slot.snap_stages, /*include_swa=*/true)) {
        cudaSetDevice(first().device_id);
        return false;
      }
    } else if (has_any_stateful_layers()) {
      if (!apply_stage_checkpoints(slot.end_stages, /*include_swa=*/false)) {
        cudaSetDevice(first().device_id);
        return false;
      }
    }

    for (auto& S : stages) {
      cudaSetDevice(S->device_id);
      if (cudaStreamSynchronize(S->stream) != cudaSuccess) {
        cudaSetDevice(first().device_id);
        return false;
      }
    }
    cudaSetDevice(first().device_id);
    cached_tokens = slot.tokens;
    cached_dirty_len = use_snap_checkpoint ? std::max(slot.snap_prompt_len, 0) : slot.dirty_len;
    last_prompt_len = slot.prompt_len;
    snap_tokens = slot.snap_tokens;
    cached_prompt_len = slot.snap_prompt_len;
    snap_stages = slot.snap_stages;
    return true;
  }

  bool has_any_stateful_layers() const {
    for (const auto& S : stages) {
      if (S->has_stateful_layers) return true;
    }
    return false;
  }

  bool has_any_swa_ring_layers() const {
    for (const auto& S : stages) {
      for (int li = S->li_begin; li < S->li_end; ++li) {
        const auto& L = S->layers[li];
        if (L.seq_mixer.kind == runtime::SequenceMixer::Kind::Attention &&
            L.seq_mixer.attn.kv.ring_mode && L.seq_mixer.attn.kv.ring_bytes() > 0) {
          return true;
        }
      }
    }
    return false;
  }

  bool swa_ring_ok_for(int target_pos, int dirty_len) const {
    for (const auto& S : stages) {
      for (int li = S->li_begin; li < S->li_end; ++li) {
        const auto& L = S->layers[li];
        if (L.seq_mixer.kind == runtime::SequenceMixer::Kind::Attention &&
            L.seq_mixer.attn.kv.ring_mode) {
          const auto& kv = L.seq_mixer.attn.kv;
          if (dirty_len > kv.cache_cap &&
              (dirty_len - target_pos) > (kv.cache_cap - kv.window_size)) {
            return false;
          }
        }
      }
    }
    return true;
  }

  bool swa_ring_ok(int target_pos) const {
    return swa_ring_ok_for(target_pos, cached_dirty_len);
  }

  bool save_stage_checkpoints() {
    return capture_stage_checkpoints(snap_stages, /*include_swa=*/true);
  }

  bool restore_stage_checkpoints() {
    return apply_stage_checkpoints(snap_stages, /*include_swa=*/true);
  }

  ~Impl() {
    tp_worker.reset();
    for (int r = 0; r < 2; ++r) {
      if (r < static_cast<int>(stages.size())) cudaSetDevice(stages[r]->device_id);
      if (tp_d_seq[r]) { cudaFree(tp_d_seq[r]); tp_d_seq[r] = nullptr; }
      for (int s = 0; s < 2; ++s) {
        if (tp_dev_buf[r][s]) { cudaFree(tp_dev_buf[r][s]); tp_dev_buf[r][s] = nullptr; }
        if (tp_host_buf[r][s]) { cudaFreeHost(tp_host_buf[r][s]); tp_host_buf[r][s] = nullptr; }
      }
    }
    if (tp_h_flags) { cudaFreeHost(tp_h_flags); tp_h_flags = nullptr; }
    if (h_pp_bounce) { cudaFreeHost(h_pp_bounce); h_pp_bounce = nullptr; }
    stages.clear();
    archive.close();
  }

  template <typename Fn>
  cudaError_t run_tp_both(Fn&& fn) {
    tp_worker->submit([&]() -> cudaError_t {
      cudaSetDevice(stages[1]->device_id);
      return fn(1, *stages[1]);
    });
    cudaSetDevice(stages[0]->device_id);
    cudaError_t e0 = fn(0, *stages[0]);
    cudaError_t e1 = tp_worker->wait();
    if (e0 != cudaSuccess || e1 != cudaSuccess) {
      std::fprintf(stderr, "[tp2] run_tp_both err: e0=%s e1=%s\n",
                   cudaGetErrorString(e0), cudaGetErrorString(e1));
    }
    return (e0 != cudaSuccess) ? e0 : e1;
  }

  cudaError_t transfer_device_buf(
      RuntimeContext& src_c, const __nv_bfloat16* src_p,
      RuntimeContext& dst_c, __nv_bfloat16* dst_p,
      size_t elems, bool can_p2p) {
    if (elems == 0) return cudaSuccess;
    const size_t bytes = elems * sizeof(__nv_bfloat16);
    if (can_p2p && !pp_force_bounce && src_c.device_id != dst_c.device_id) {
      cudaSetDevice(src_c.device_id);
      cudaError_t ce = cudaEventRecord(src_c.pp_done_ev, src_c.stream);
      if (ce != cudaSuccess) return ce;
      cudaSetDevice(dst_c.device_id);
      ce = cudaStreamWaitEvent(dst_c.stream, src_c.pp_done_ev, 0);
      if (ce == cudaSuccess) {
        ce = cudaMemcpyPeerAsync(dst_p, dst_c.device_id, src_p, src_c.device_id, bytes, dst_c.stream);
      }
      return ce;
    }
    cudaSetDevice(src_c.device_id);
    cudaError_t ce = cudaMemcpyAsync(h_pp_bounce, src_p, bytes, cudaMemcpyDeviceToHost, src_c.stream);
    if (ce == cudaSuccess) ce = cudaEventRecord(src_c.pp_done_ev, src_c.stream);
    if (ce != cudaSuccess) return ce;
    cudaSetDevice(dst_c.device_id);
    ce = cudaStreamWaitEvent(dst_c.stream, src_c.pp_done_ev, 0);
    if (ce == cudaSuccess) {
      ce = cudaMemcpyAsync(dst_p, h_pp_bounce, bytes, cudaMemcpyHostToDevice, dst_c.stream);
    }
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(dst_c.stream);
    return ce;
  }

  cudaError_t gather_embed_host(const int32_t* host_toks, int M) {
    auto& F = first();
    const int H = F.mc.hidden_size;
    const float sc = F.mc.embed_scale;
    const bool apply_scale = (sc != 1.0f);
    for (int m = 0; m < M; ++m) {
      int tid = host_toks[m];
      if (tid < 0 || tid >= F.mc.vocab_size) tid = 0;
      __nv_bfloat16* dst = F.h_embed_pin + static_cast<size_t>(m) * H;
      if (F.h_embed_mmap != nullptr) {
        const __nv_bfloat16* src = F.h_embed_mmap + static_cast<size_t>(tid) * H;
        if (!apply_scale) {
          std::memcpy(dst, src, static_cast<size_t>(H) * sizeof(__nv_bfloat16));
        } else {
          for (int i = 0; i < H; ++i) {
            dst[i] = __float2bfloat16_rn(__bfloat162float(src[i]) * sc);
          }
        }
      } else {
        const float* src = F.h_embed_mmap_f32 + static_cast<size_t>(tid) * H;
        for (int i = 0; i < H; ++i) {
          dst[i] = __float2bfloat16_rn(src[i] * sc);
        }
      }
    }
    const size_t bytes = static_cast<size_t>(M) * H * sizeof(__nv_bfloat16);
    cudaError_t ce = cudaMemcpyAsync(F.x, F.h_embed_pin, bytes, cudaMemcpyHostToDevice, F.stream);
    if (ce == cudaSuccess && tp_mode) {
      auto& S1 = *stages[1];
      cudaSetDevice(S1.device_id);
      ce = cudaMemcpyAsync(S1.x, F.h_embed_pin, bytes, cudaMemcpyHostToDevice, S1.stream);
      cudaSetDevice(F.device_id);
    }
    return ce;
  }

  cudaError_t upload_embed_all(const int32_t* host_toks, int M) {
    auto& F = first();
    if (F.embed_tokens == nullptr) return gather_embed_host(host_toks, M);
    cudaSetDevice(F.device_id);
    cudaError_t ce = cudaMemcpyAsync(F.d_toks, host_toks, size_t(M) * 4, cudaMemcpyHostToDevice, F.stream);
    if (ce == cudaSuccess) ce = run_embed_if_gpu(F, M);
    if (ce == cudaSuccess && tp_mode) {
      auto& S1 = *stages[1];
      cudaSetDevice(S1.device_id);
      ce = cudaMemcpyAsync(S1.d_toks, host_toks, size_t(M) * 4, cudaMemcpyHostToDevice, S1.stream);
      if (ce == cudaSuccess) ce = run_embed_if_gpu(S1, M);
      cudaSetDevice(F.device_id);
    }
    return ce;
  }

  cudaError_t run_embed_if_gpu(RuntimeContext& F, int M) {
    if (F.embed_tokens == nullptr) return cudaSuccess;
    return cuda::generic_embed_bf16(
        F.embed_tokens, F.d_toks, F.x, M,
        F.mc.vocab_size, F.mc.hidden_size, F.mc.embed_scale, F.stream);
  }

  cudaError_t prepare_ple_host(const int32_t* host_toks, int M) {
    if (!host_toks || !first().hc_active) return cudaSuccess;
    for (auto& S : stages) {
      cudaSetDevice(S->device_id);
      for (int li = S->li_begin; li < S->li_end; ++li) {
        if (S->layers[li].ple.enabled) {
          cudaError_t ce = S->layers[li].ple.prepare_host(*S, host_toks, M);
          if (ce != cudaSuccess) return ce;
        }
      }
    }
    return cudaSuccess;
  }

  cudaError_t emit_tap(
      size_t stage_idx, RuntimeContext& C, int tap_id,
      const __nv_bfloat16* tap_ptr, int M, int start_pos, int H) {
    auto& Lc = last();
    if (!Lc.drafter || !Lc.drafter->needs_layer_taps()) return cudaSuccess;
    if (!is_multi_gpu() || C.is_last_stage) {
      return Lc.drafter->on_layer_output(tap_id, tap_ptr, M, start_pos, H, C.stream);
    }
    if (!Lc.drafter->wants_tap(tap_id)) return cudaSuccess;
    cudaError_t ce = transfer_device_buf(
        C, tap_ptr, Lc, Lc.tap_recv_buf, static_cast<size_t>(M) * H, p2p_to_last[stage_idx]);
    if (ce == cudaSuccess) {
      cudaSetDevice(Lc.device_id);
      ce = Lc.drafter->on_layer_output(tap_id, Lc.tap_recv_buf, M, start_pos, H, Lc.stream);
    }
    cudaSetDevice(C.device_id);
    return ce;
  }

  cudaError_t run_stage_layers(
      size_t stage_idx, RuntimeContext& C,
      int li_begin, int li_end, int M, int start_pos, const int32_t* d_pos_opt) {
    cudaError_t ce = cudaSuccess;
    if (C.hc_active && li_begin == 0) {
      ce = cuda::generic_hc_init_bf16(C.x, C.x_hc, M, C.mc.hc_count, C.mc.hidden_size, C.stream);
      if (ce != cudaSuccess) return ce;
    }
    const bool use_cpu_decode_gemv =
        (M >= 1 && M <= RuntimeContext::kMaxVerifyM && !C.in_graph_capture &&
         C.cpu_offload_gemv && C.cpu_pool != nullptr);
    DensePrefetchState pf;
    pf.enabled =
        (!use_cpu_decode_gemv && C.dense_async_dma &&
         C.d_lin_b[1] != nullptr && C.d_lin_s[1] != nullptr &&
         C.dma_stream != nullptr && d_pos_opt == nullptr);
    if (pf.enabled) {
      int first_pf_li = li_begin;
      while (first_pf_li < li_end &&
             (C.layers[first_pf_li].ffn.moe.enabled() ||
              !C.layers[first_pf_li].ffn.dense.has_fused_gate_up ||
              C.layers[first_pf_li].ffn.first_offloaded_dense_nvfp4() == nullptr)) {
        ++first_pf_li;
      }
      const LinearProj* p0 =
          (first_pf_li < li_end) ? C.layers[first_pf_li].ffn.first_offloaded_dense_nvfp4() : nullptr;
      if (p0 != nullptr) {
        ce = prefetch_dense_nvfp4(C, *p0, 0);
        if (ce != cudaSuccess) return ce;
        pf.pf_proj = p0;
        pf.pf_slot = 0;
      }
    }

    const int H = C.mc.hidden_size;
    auto& Lc = last();
    const bool tap_active =
        (Lc.drafter && Lc.drafter->needs_layer_taps() &&
         (!is_multi_gpu() || C.is_last_stage || (!tp_mode && !C.in_graph_capture)));
    static const bool prof_layers =
        (std::getenv("SMIDDY_PROFILE_LAYERS") && std::string(std::getenv("SMIDDY_PROFILE_LAYERS")) == "1");
    const bool do_sp_layers = runtime::subop_prof().enabled_subops() && !C.in_graph_capture;
    if (do_sp_layers) runtime::subop_prof().reset_layer_accum();
    const bool do_prof = prof_layers && !C.in_graph_capture;
    cudaEvent_t p_ev0 = nullptr, p_ev1 = nullptr;
    float p_ple = 0.0f, p_hc = 0.0f, p_gdn = 0.0f, p_attn = 0.0f;
    float p_moe_res = 0.0f, p_moe_off = 0.0f, p_dense_res = 0.0f, p_dense_off = 0.0f, p_norm = 0.0f;
    if (do_prof) {
      cudaEventCreate(&p_ev0);
      cudaEventCreate(&p_ev1);
    }
    auto prof_begin = [&]() { if (do_prof) cudaEventRecord(p_ev0, C.stream); };
    auto prof_end = [&](float& acc) {
      if (do_prof) {
        cudaEventRecord(p_ev1, C.stream);
        cudaEventSynchronize(p_ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, p_ev0, p_ev1);
        acc += ms;
      }
    };
    if (tap_active && li_begin == 0 && !C.hc_active) {
      ce = emit_tap(stage_idx, C, 0, C.x, M, start_pos, H);
      if (ce != cudaSuccess) {
        if (do_prof) { cudaEventDestroy(p_ev0); cudaEventDestroy(p_ev1); }
        return ce;
      }
    }
    const bool do_prefill_pf =
        (M >= 512 && C.expert_pool_mode && !C.in_graph_capture &&
         C.prefill_slab_slots >= 2 && C.dma_stream != nullptr);
    if (do_prefill_pf) {
      ce = cudaEventRecord(C.dma_done_ev[0], C.stream);
      if (ce == cudaSuccess) ce = cudaEventRecord(C.dma_done_ev[1], C.stream);
      if (ce == cudaSuccess) ce = runtime::start_prefill_cold_prefetch(C, li_begin, 0);
      if (ce != cudaSuccess) {
        C.prefill_pf_active = false;
        C.prefill_pf_layer = -1;
        C.prefill_pf_slot = -1;
        if (do_prof) { cudaEventDestroy(p_ev0); cudaEventDestroy(p_ev1); }
        return ce;
      }
    }
    bool pending_mlp_inject = false;
    for (int li = li_begin; li < li_end; ++li) {
      const auto& L = C.layers[li];
      if (C.hc_active) {
        if (L.ple.enabled) {
          if (pending_mlp_inject) {
            prof_begin();
            ce = C.layers[li - 1].mlp_hc.inject(C, C.x_hc, C.mlp_out, C.hc_inj_buf, M);
            prof_end(p_hc);
            pending_mlp_inject = false;
          }
          if (ce == cudaSuccess) {
            prof_begin();
            ce = const_cast<runtime::PleNgramModule&>(L.ple).run_gpu(C, M, C.x_hc);
            prof_end(p_ple);
          }
        }
        if (ce == cudaSuccess) {
          prof_begin();
          if (pending_mlp_inject) {
            ce = L.attn_hc.inject_and_mix_in(C, C.x_hc, C.mlp_out, C.hc_inj_buf, C.h, C.hc_inj_buf, M);
            pending_mlp_inject = false;
          } else {
            ce = L.attn_hc.mix_in(C, C.x_hc, C.h, C.hc_inj_buf, M);
          }
          prof_end(p_hc);
        }
        if (ce == cudaSuccess && tap_active) {
          ce = emit_tap(stage_idx, C, li, C.h, M, start_pos, H);
        }
        if (ce == cudaSuccess) {
          prof_begin();
          ce = L.seq_mixer.run(C, M, start_pos, d_pos_opt);
          if (ce == cudaSuccess && C.tp_size > 1) {
            ce = cuda::generic_tp2_allreduce_bf16(C.o_out, int64_t(M) * H, C.tp_ar, C.stream);
          }
          prof_end(L.seq_mixer.kind == runtime::SequenceMixer::Kind::GatedDeltaNet ? p_gdn : p_attn);
        }
        if (ce == cudaSuccess) {
          prof_begin();
          ce = L.mlp_hc.inject_and_mix_in(C, C.x_hc, C.o_out, C.hc_inj_buf, C.h, C.hc_inj_buf, M);
          prof_end(p_hc);
        }
        if (ce == cudaSuccess) {
          prof_begin();
          int next_pf_li = (do_prefill_pf && li + 1 < li_end) ? (li + 1) : -1;
          ce = L.ffn.run(C, li, M, pf, nullptr, false, next_pf_li);
          if (ce == cudaSuccess && C.tp_size > 1) {
            ce = cuda::generic_tp2_allreduce_bf16(C.mlp_out, int64_t(M) * H, C.tp_ar, C.stream);
          }
          prof_end(L.ffn.moe.enabled()
                       ? (L.ffn.moe.moe.offloaded ? p_moe_off : p_moe_res)
                       : (L.ffn.has_offloaded_dense_weights() ? p_dense_off : p_dense_res));
        }
        if (ce == cudaSuccess) {
          if (li + 1 < li_end && !C.layers[li + 1].ple.enabled) {
            pending_mlp_inject = true;
          } else {
            prof_begin();
            ce = L.mlp_hc.inject(C, C.x_hc, C.mlp_out, C.hc_inj_buf, M);
            prof_end(p_hc);
          }
        }
      } else {
        prof_begin();
        ce = cuda::generic_rmsnorm_bf16(C.x, L.norms.input_ln, nullptr, C.h, M, H, C.mc.norm_eps, C.stream);
        prof_end(p_norm);
        if (ce == cudaSuccess) {
          prof_begin();
          ce = L.seq_mixer.run(C, M, start_pos, d_pos_opt);
          if (ce == cudaSuccess && C.tp_size > 1) {
            ce = cuda::generic_tp2_allreduce_bf16(C.o_out, int64_t(M) * H, C.tp_ar, C.stream);
          }
          prof_end(L.seq_mixer.kind == runtime::SequenceMixer::Kind::GatedDeltaNet ? p_gdn : p_attn);
        }
        prof_begin();
        if (ce == cudaSuccess && L.norms.post_attn_ln != nullptr) {
          ce = cuda::generic_rmsnorm_bf16(C.o_out, L.norms.post_attn_ln, nullptr, C.o_out, M, H, C.mc.norm_eps, C.stream);
        }
        if (ce == cudaSuccess) {
          ce = cuda::generic_residual_add_rmsnorm_bf16(
              C.x, C.o_out, L.norms.pre_ffn_ln, nullptr, C.h, M, H, C.mc.norm_eps, C.stream);
        }
        prof_end(p_norm);
        if (ce == cudaSuccess) {
          const LinearProj* next_pf = nullptr;
          if (pf.enabled && !L.ffn.moe.enabled() && L.ffn.dense.has_fused_gate_up) {
            for (int nj = li + 1; nj < li_end; ++nj) {
              if (C.layers[nj].ffn.moe.enabled()) break;
              if (!C.layers[nj].ffn.dense.has_fused_gate_up) continue;
              next_pf = C.layers[nj].ffn.first_offloaded_dense_nvfp4();
              if (next_pf != nullptr) break;
            }
          }
          prof_begin();
          ce = L.ffn.run(C, li, M, pf, next_pf);
          if (ce == cudaSuccess && C.tp_size > 1) {
            ce = cuda::generic_tp2_allreduce_bf16(C.mlp_out, int64_t(M) * H, C.tp_ar, C.stream);
          }
          prof_end(L.ffn.moe.enabled()
                       ? (L.ffn.moe.moe.offloaded ? p_moe_off : p_moe_res)
                       : (L.ffn.has_offloaded_dense_weights() ? p_dense_off : p_dense_res));
        }
        prof_begin();
        if (ce == cudaSuccess && L.norms.post_ffn_ln != nullptr) {
          ce = cuda::generic_rmsnorm_bf16(C.mlp_out, L.norms.post_ffn_ln, nullptr, C.mlp_out, M, H, C.mc.norm_eps, C.stream);
        }
        if (ce == cudaSuccess) {
          ce = cuda::generic_residual_add_scale_bf16(
              C.x, C.mlp_out, C.x, int64_t(M) * H, 1.0f, L.norms.layer_scalar, C.stream);
        }
        prof_end(p_norm);
      }
      if (ce == cudaSuccess && tap_active && !C.hc_active) {
        ce = emit_tap(stage_idx, C, li + 1, C.x, M, start_pos, H);
      }
      if (ce != cudaSuccess) {
        if (C.tp_size > 1) {
          std::fprintf(stderr, "[tp2] layer=%d dev=%d M=%d err=%s\n",
                       li, C.device_id, M, cudaGetErrorString(ce));
        }
        if (do_prefill_pf) {
          C.prefill_pf_active = false;
          C.prefill_pf_layer = -1;
          C.prefill_pf_slot = -1;
        }
        if (do_prof) { cudaEventDestroy(p_ev0); cudaEventDestroy(p_ev1); }
        return ce;
      }
    }
    if (do_prefill_pf) {
      C.prefill_pf_active = false;
      C.prefill_pf_layer = -1;
      C.prefill_pf_slot = -1;
    }
    if (do_sp_layers) {
      static int sp_dec_cnt = 0;
      const bool emit = (M >= 64) || (M <= 9 && ((++sp_dec_cnt % 16) == 1));
      if (emit) runtime::subop_prof().print_layer_accum(C.device_id, M, start_pos);
    }
    if (do_prof) {
      cudaEventDestroy(p_ev0);
      cudaEventDestroy(p_ev1);
      static int prof_dec_cnt = 0;
      const bool emit = (M >= 64) || (M <= 9 && ((++prof_dec_cnt % 16) == 1));
      if (emit) {
        float total = p_ple + p_hc + p_gdn + p_attn + p_moe_res + p_moe_off + p_dense_res + p_dense_off + p_norm;
        std::fprintf(stderr,
                     "[prof] gpu=%d M=%d start_pos=%d total=%.2fms | ple=%.2f hc=%.2f gdn=%.2f attn=%.2f "
                     "moe_res=%.2f moe_off=%.2f dense_res=%.2f dense_off=%.2f norm=%.2f\n",
                     C.device_id, M, start_pos, total, p_ple, p_hc, p_gdn, p_attn,
                     p_moe_res, p_moe_off, p_dense_res, p_dense_off, p_norm);
      }
    }
    return cudaSuccess;
  }

  cudaError_t run_all_stages(int M, int start_pos, bool spec_verify) {
    if (tp_mode) {
      return run_tp_both([&](size_t s, RuntimeContext& S) -> cudaError_t {
        S.in_spec_verify = spec_verify && S.has_stateful_layers;
        cudaError_t ce = run_stage_layers(s, S, S.li_begin, S.li_end, M, start_pos, nullptr);
        S.in_spec_verify = false;
        return ce;
      });
    }
    const size_t act_elems =
        static_cast<size_t>(M) * static_cast<size_t>(first().mc.hidden_size) *
        static_cast<size_t>(first().hc_active ? first().mc.hc_count : 1);
    for (size_t s = 0; s < stages.size(); ++s) {
      auto& S = *stages[s];
      cudaSetDevice(S.device_id);
      S.in_spec_verify = spec_verify && S.has_stateful_layers;
      cudaError_t ce = run_stage_layers(s, S, S.li_begin, S.li_end, M, start_pos, nullptr);
      S.in_spec_verify = false;
      if (ce != cudaSuccess) return ce;
      if (s + 1 < stages.size()) {
        auto& N = *stages[s + 1];
        const __nv_bfloat16* src_p = S.hc_active ? S.x_hc : S.x;
        __nv_bfloat16* dst_p = N.hc_active ? N.x_hc : N.x;
        ce = transfer_device_buf(S, src_p, N, dst_p, act_elems, p2p_next[s]);
        if (ce != cudaSuccess) return ce;
      }
    }
    return cudaSuccess;
  }

  cudaError_t run_head(int M, bool greedy_fast) {
    auto& C = last();
    cudaSetDevice(C.device_id);
    cudaError_t ce = cudaSuccess;
    if (C.hc_active) {
      const size_t hcH = size_t(C.mc.hc_count) * C.mc.hidden_size;
      ce = C.final_hc.mix_in(C, C.x_hc + size_t(M - 1) * hcH, C.h, nullptr, 1);
    } else {
      const __nv_bfloat16* last_x = C.x + size_t(M - 1) * C.mc.hidden_size;
      ce = cuda::generic_rmsnorm_bf16(
          last_x, C.final_norm, nullptr, C.h, 1, C.mc.hidden_size, C.mc.norm_eps, C.stream);
    }
    if (ce == cudaSuccess) {
      if (C.has_untied_head) {
        ce = run_linear(C, C.lm_head_proj, C.h, C.logits_bf16, 1);
      } else if (C.lm_head_i8 != nullptr) {
        ce = cuda::generic_i8_gemv_bf16(
            C.h, C.lm_head_i8, C.lm_head_i8_scale, C.logits_bf16, 1,
            C.mc.vocab_size, C.mc.hidden_size, C.stream);
      } else {
        ce = cuda::generic_bf16_linear(
            C.h, C.embed_tokens, C.logits_bf16, 1,
            C.mc.vocab_size, C.mc.hidden_size, C.stream);
      }
    }
    if (ce == cudaSuccess && greedy_fast && C.mc.logit_softcap <= 0.0f) {
      return cuda::generic_argmax_bf16(C.logits_bf16, C.mc.vocab_size, C.d_argmax, C.stream);
    }
    if (ce == cudaSuccess) {
      ce = cuda::generic_bf16_to_f32(C.logits_bf16, C.logits_f32, C.mc.vocab_size, C.stream);
    }
    if (ce == cudaSuccess && C.mc.logit_softcap > 0.0f) {
      ce = cuda::generic_logit_softcap_f32(C.logits_f32, C.mc.vocab_size, C.mc.logit_softcap, C.stream);
    }
    if (ce == cudaSuccess) {
      ce = cuda::generic_argmax_f32(C.logits_f32, C.mc.vocab_size, C.d_argmax, C.stream);
    }
    return ce;
  }

  cudaError_t run_head_batch_gpu(int M, int start_pos) {
    auto& C = last();
    auto& sp = runtime::subop_prof();
    const bool do_step_ev = sp.enabled_step() && !C.in_graph_capture;
    cudaEvent_t eh0 = nullptr, eh1 = nullptr, eh2 = nullptr, eh3 = nullptr;
    if (do_step_ev) {
      cudaEventCreate(&eh0); cudaEventCreate(&eh1);
      cudaEventCreate(&eh2); cudaEventCreate(&eh3);
      cudaEventRecord(eh0, C.stream);
    }
    cudaError_t ce = C.hc_active
        ? C.final_hc.mix_in(C, C.x_hc, C.h, nullptr, M)
        : cuda::generic_rmsnorm_bf16(
              C.x, C.final_norm, nullptr, C.h, M, C.mc.hidden_size, C.mc.norm_eps, C.stream);
    if (ce == cudaSuccess && C.hc_active && C.drafter && C.drafter->needs_layer_taps()) {
      ce = C.drafter->on_layer_output(
          C.mc.num_layers, C.h, M, start_pos, C.mc.hidden_size, C.stream);
    }
    if (do_step_ev) cudaEventRecord(eh1, C.stream);
    if (ce == cudaSuccess) {
      if (C.has_untied_head) {
        ce = run_linear(C, C.lm_head_proj, C.h, C.logits_bf16_batch, M);
      } else if (C.lm_head_i8 != nullptr) {
        ce = cuda::generic_i8_gemv_bf16(
            C.h, C.lm_head_i8, C.lm_head_i8_scale, C.logits_bf16_batch, M,
            C.mc.vocab_size, C.mc.hidden_size, C.stream);
      } else {
        ce = cuda::generic_bf16_linear(
            C.h, C.embed_tokens, C.logits_bf16_batch, M,
            C.mc.vocab_size, C.mc.hidden_size, C.stream);
      }
    }
    if (do_step_ev) cudaEventRecord(eh2, C.stream);
    if (ce == cudaSuccess) {
      ce = cuda::generic_argmax_rows_bf16(
          C.logits_bf16_batch, M, C.mc.vocab_size, C.d_argmax_batch, C.stream);
    }
    if (do_step_ev) {
      cudaEventRecord(eh3, C.stream);
      cudaEventSynchronize(eh3);
      float fhc = 0.0f, flm = 0.0f, fam = 0.0f;
      cudaEventElapsedTime(&fhc, eh0, eh1);
      cudaEventElapsedTime(&flm, eh1, eh2);
      cudaEventElapsedTime(&fam, eh2, eh3);
      sp.step_final_hc_ms += fhc;
      sp.step_lm_head_ms += flm;
      sp.step_argmax_sync_ms += fam;
      cudaEventDestroy(eh0); cudaEventDestroy(eh1);
      cudaEventDestroy(eh2); cudaEventDestroy(eh3);
    }
    return ce;
  }

  cudaError_t run_head_batch(int M, int start_pos, int32_t* h_preds_out) {
    auto& C = last();
    cudaSetDevice(C.device_id);
    cudaError_t ce = run_head_batch_gpu(M, start_pos);
    if (ce == cudaSuccess) {
      ce = cudaMemcpyAsync(h_preds_out, C.d_argmax_batch, static_cast<size_t>(M) * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, C.stream);
    }
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(C.stream);
    return ce;
  }

  cudaError_t wait_pending_commit(RuntimeContext& C, bool host_sync = false) {
    if (!C.commit_pending || !C.commit_done_ev) return cudaSuccess;
    C.commit_pending = false;
    return host_sync
        ? cudaEventSynchronize(C.commit_done_ev)
        : cudaStreamWaitEvent(C.stream, C.commit_done_ev, 0);
  }

  cudaError_t commit_spec_state(int n_commit, int start_pos) {
    if (n_commit <= 0) return cudaSuccess;
    if (!is_multi_gpu()) {
      auto& C = first();
      if (C.has_stateful_layers && C.use_verify_graph &&
          n_commit >= 1 && n_commit <= RuntimeContext::kMaxVerifyM &&
          C.d_verify_pos != nullptr && C.h_verify_pos_pin != nullptr) {
        cudaSetDevice(C.device_id);
        for (int li = C.li_begin; li < C.li_end; ++li) {
          cudaError_t ce = C.layers[li].ple.commit_verify_host(n_commit);
          if (ce != cudaSuccess) return ce;
        }
        static const bool async_commit_env =
            !(std::getenv("SMIDDY_ASYNC_COMMIT") &&
              std::string(std::getenv("SMIDDY_ASYNC_COMMIT")) == "0");
        const bool use_async =
            async_commit_env && C.aux_stream != nullptr &&
            C.commit_start_ev != nullptr && C.commit_done_ev != nullptr &&
            C.d_commit_pos != nullptr && C.h_commit_pos_pin != nullptr;
        if (use_async && C.commit_pending) {
          cudaError_t we = wait_pending_commit(C, /*host_sync=*/true);
          if (we != cudaSuccess) return we;
        }
        cudaStream_t run_st = use_async ? C.aux_stream : C.stream;
        int32_t* h_pos = use_async ? C.h_commit_pos_pin : C.h_verify_pos_pin;
        int32_t* d_pos = use_async ? C.d_commit_pos : C.d_verify_pos;
        cudaError_t ce = cudaSuccess;
        if (use_async) {
          ce = cudaEventRecord(C.commit_start_ev, C.stream);
          if (ce == cudaSuccess) ce = cudaStreamWaitEvent(C.aux_stream, C.commit_start_ev, 0);
        }
        *h_pos = start_pos;
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(d_pos, h_pos, sizeof(int32_t), cudaMemcpyHostToDevice, run_st);
        }
        cudaGraphExec_t& slot = C.commit_graph[n_commit];
        cudaStream_t saved_st = C.stream;
        C.stream = run_st;
        if (ce == cudaSuccess && !slot) {
          cudaGraph_t g = nullptr;
          C.in_graph_capture = true;
          cudaError_t cap = cudaStreamBeginCapture(C.stream, cudaStreamCaptureModeThreadLocal);
          for (int li = C.li_begin; li < C.li_end && cap == cudaSuccess; ++li) {
            cap = C.layers[li].ple.commit_verify_gpu(C, n_commit);
            if (cap == cudaSuccess) {
              cap = C.layers[li].seq_mixer.commit_verify(C, n_commit, start_pos, d_pos);
            }
          }
          cudaError_t ec = cudaStreamEndCapture(C.stream, &g);
          C.in_graph_capture = false;
          if (cap == cudaSuccess) cap = ec;
          if (cap == cudaSuccess && g != nullptr) {
            cap = cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0);
            cudaGraphDestroy(g);
          } else if (g != nullptr) {
            cudaGraphDestroy(g);
          }
          if (cap != cudaSuccess || !slot) {
            std::fprintf(stderr, "[smiddy] warn: commit_spec_state CUDA graph capture failed (n=%d: %s); falling back to eager\n",
                         n_commit, cudaGetErrorString(cap));
            cudaGetLastError();
            slot = nullptr;
            for (int li = C.li_begin; li < C.li_end; ++li) {
              ce = C.layers[li].ple.commit_verify_gpu(C, n_commit);
              if (ce == cudaSuccess) ce = C.layers[li].seq_mixer.commit_verify(C, n_commit, start_pos, nullptr);
              if (ce != cudaSuccess) break;
            }
            if (ce == cudaSuccess && use_async) {
              ce = cudaEventRecord(C.commit_done_ev, C.aux_stream);
              if (ce == cudaSuccess) C.commit_pending = true;
            }
            C.stream = saved_st;
            return ce;
          }
        }
        if (ce == cudaSuccess) ce = cudaGraphLaunch(slot, C.stream);
        if (ce == cudaSuccess && use_async) {
          ce = cudaEventRecord(C.commit_done_ev, C.aux_stream);
          if (ce == cudaSuccess) C.commit_pending = true;
        }
        C.stream = saved_st;
        return ce;
      }
    }
    if (tp_mode) {
      return run_tp_both([&](size_t s, RuntimeContext& S) -> cudaError_t {
        (void)s;
        if (!S.has_stateful_layers) return cudaSuccess;
        for (int li = S.li_begin; li < S.li_end; ++li) {
          cudaError_t ce = S.layers[li].ple.commit_verify_host(n_commit);
          if (ce != cudaSuccess) return ce;
        }
        if (S.use_verify_graph && n_commit >= 1 && n_commit <= RuntimeContext::kMaxVerifyM &&
            S.d_verify_pos != nullptr && S.h_verify_pos_pin != nullptr) {
          *S.h_verify_pos_pin = start_pos;
          cudaError_t ce = cudaMemcpyAsync(S.d_verify_pos, S.h_verify_pos_pin, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, S.stream);
          cudaGraphExec_t& slot = S.commit_graph[n_commit];
          if (ce == cudaSuccess && !slot) {
            cudaGraph_t g = nullptr;
            S.in_graph_capture = true;
            cudaError_t cap = cudaStreamBeginCapture(S.stream, cudaStreamCaptureModeThreadLocal);
            for (int li = S.li_begin; li < S.li_end && cap == cudaSuccess; ++li) {
              cap = S.layers[li].ple.commit_verify_gpu(S, n_commit);
              if (cap == cudaSuccess) {
                cap = S.layers[li].seq_mixer.commit_verify(S, n_commit, start_pos, S.d_verify_pos);
              }
            }
            cudaError_t ec = cudaStreamEndCapture(S.stream, &g);
            S.in_graph_capture = false;
            if (cap == cudaSuccess) cap = ec;
            if (cap == cudaSuccess && g != nullptr) {
              cap = cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0);
              cudaGraphDestroy(g);
            } else if (g != nullptr) {
              cudaGraphDestroy(g);
            }
            if (cap != cudaSuccess || !slot) {
              std::fprintf(stderr, "[smiddy] warn: TP=2 commit_spec_state CUDA graph capture failed (gpu=%d n=%d: %s); falling back to eager\n",
                           S.device_id, n_commit, cudaGetErrorString(cap));
              cudaGetLastError();
              slot = nullptr;
              for (int li = S.li_begin; li < S.li_end; ++li) {
                ce = S.layers[li].ple.commit_verify_gpu(S, n_commit);
                if (ce == cudaSuccess) ce = S.layers[li].seq_mixer.commit_verify(S, n_commit, start_pos, nullptr);
                if (ce != cudaSuccess) return ce;
              }
              return ce;
            }
          }
          if (ce == cudaSuccess) ce = cudaGraphLaunch(slot, S.stream);
          return ce;
        }
        for (int li = S.li_begin; li < S.li_end; ++li) {
          cudaError_t ce = S.layers[li].ple.commit_verify_gpu(S, n_commit);
          if (ce == cudaSuccess) ce = S.layers[li].seq_mixer.commit_verify(S, n_commit, start_pos, nullptr);
          if (ce != cudaSuccess) return ce;
        }
        return cudaSuccess;
      });
    }
    for (auto& S : stages) {
      if (!S->has_stateful_layers) continue;
      cudaSetDevice(S->device_id);
      for (int li = S->li_begin; li < S->li_end; ++li) {
        cudaError_t ce = S->layers[li].ple.commit_verify(*S, n_commit);
        if (ce == cudaSuccess) ce = S->layers[li].seq_mixer.commit_verify(*S, n_commit, start_pos);
        if (ce != cudaSuccess) return ce;
      }
    }
    return cudaSuccess;
  }

  cudaError_t forward_verify_eager(const int32_t* host_toks, int M, int start_pos, int32_t* h_preds_out) {
    auto& F = first();
    auto& sp = runtime::subop_prof();
    const bool do_step = sp.enabled_step();
    std::chrono::steady_clock::time_point t0, t1, t2;
    if (do_step) t0 = std::chrono::steady_clock::now();
    cudaSetDevice(F.device_id);
    cudaError_t ce = wait_pending_commit(F, /*host_sync=*/false);
    if (ce != cudaSuccess) return ce;
    if (F.embed_tokens != nullptr) {
      ce = cudaMemcpyAsync(F.d_toks, host_toks, size_t(M) * 4, cudaMemcpyHostToDevice, F.stream);
      if (ce == cudaSuccess) ce = run_embed_if_gpu(F, M);
    } else {
      ce = gather_embed_host(host_toks, M);
    }
    if (ce != cudaSuccess) return ce;
    for (auto& S : stages) S->in_spec_verify = S->has_stateful_layers;
    ce = prepare_ple_host(host_toks, M);
    if (do_step) {
      t1 = std::chrono::steady_clock::now();
      sp.step_embed_ple_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    if (ce == cudaSuccess) {
      const bool use_d_pos =
          (stages.size() == 1 && F.use_verify_graph &&
           F.d_verify_pos != nullptr && F.h_verify_pos_pin != nullptr &&
           M >= 2 && M <= RuntimeContext::kMaxVerifyM &&
           !(F.qsa_budget > 0 && start_pos < F.qsa_budget && start_pos + M > F.qsa_budget));
      if (use_d_pos) {
        *F.h_verify_pos_pin = start_pos;
        ce = cudaMemcpyAsync(F.d_verify_pos, F.h_verify_pos_pin, sizeof(int32_t),
                             cudaMemcpyHostToDevice, F.stream);
        if (ce == cudaSuccess) {
          ce = run_stage_layers(0, F, 0, F.mc.num_layers, M, start_pos, F.d_verify_pos);
        }
      } else {
        ce = run_all_stages(M, start_pos, /*spec_verify=*/true);
      }
    }
    if (do_step) {
      t2 = std::chrono::steady_clock::now();
      sp.step_layers_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    for (auto& S : stages) S->in_spec_verify = false;
    if (ce != cudaSuccess) return ce;
    return run_head_batch(M, start_pos, h_preds_out);
  }

  cudaError_t forward_verify_batch_tp(const int32_t* host_toks, int M, int start_pos, int32_t* h_preds_out) {
    cudaError_t ce = upload_embed_all(host_toks, M);
    for (auto& S : stages) S->in_spec_verify = S->has_stateful_layers;
    if (ce == cudaSuccess) ce = prepare_ple_host(host_toks, M);
    if (ce != cudaSuccess) {
      for (auto& S : stages) S->in_spec_verify = false;
      return ce;
    }

    auto& S0 = *stages[0];
    auto& S1 = *stages[1];
    const bool cross_qsa = (S0.qsa_budget > 0 && start_pos < S0.qsa_budget && start_pos + M > S0.qsa_budget);
    const bool sparse_regime = (S0.qsa_budget > 0 && start_pos >= S0.qsa_budget);
    const bool can_graph =
        S0.use_verify_graph && S1.use_verify_graph &&
        S0.use_full_decode_graph && S1.use_full_decode_graph &&
        M >= 2 && M <= RuntimeContext::kMaxVerifyM && !cross_qsa &&
        S0.d_verify_pos && S0.h_verify_pos_pin && S1.d_verify_pos && S1.h_verify_pos_pin &&
        S0.verify_warmed_up[M] && S1.verify_warmed_up[M];

    if (can_graph) {
      cudaGraphExec_t& slot0 = sparse_regime ? S0.verify_graph_sparse[M] : S0.verify_graph[M];
      cudaGraphExec_t& slot1 = sparse_regime ? S1.verify_graph_sparse[M] : S1.verify_graph[M];
      bool need_cap = (!slot0 || !slot1);
      bool cap_ok = true;
      if (need_cap) {
        auto cap_one = [&](size_t s, RuntimeContext& S, cudaGraphExec_t& slot) -> bool {
          cudaSetDevice(S.device_id);
          if (slot) return true;
          cudaGraph_t g = nullptr;
          S.in_spec_verify = S.has_stateful_layers;
          S.in_graph_capture = true;
          cudaError_t c = cudaStreamBeginCapture(S.stream, cudaStreamCaptureModeThreadLocal);
          if (c == cudaSuccess) c = run_stage_layers(s, S, S.li_begin, S.li_end, M, start_pos, S.d_verify_pos);
          if (c == cudaSuccess && s == 0) c = run_head_batch_gpu(M, start_pos);
          cudaError_t ec = cudaStreamEndCapture(S.stream, &g);
          S.in_graph_capture = false;
          S.in_spec_verify = false;
          if (c == cudaSuccess) c = ec;
          if (c == cudaSuccess && g) {
            c = cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0);
            cudaGraphDestroy(g);
          } else if (g) {
            cudaGraphDestroy(g);
          }
          if (c != cudaSuccess || !slot) {
            std::fprintf(stderr, "[smiddy] warn: TP=2 verify graph capture failed on gpu=%d M=%d (%s); disabling graph on both ranks\n",
                         S.device_id, M, cudaGetErrorString(c));
            cudaGetLastError();
            slot = nullptr;
            return false;
          }
          return true;
        };
        if (!cap_one(0, S0, slot0) || !cap_one(1, S1, slot1)) {
          cap_ok = false;
          S0.use_verify_graph = false;
          S1.use_verify_graph = false;
        }
      }
      if (cap_ok) {
        for (auto& S : stages) S->in_spec_verify = false;
        ce = run_tp_both([&](size_t s, RuntimeContext& S) -> cudaError_t {
          *S.h_verify_pos_pin = start_pos;
          cudaError_t c = cudaMemcpyAsync(S.d_verify_pos, S.h_verify_pos_pin, sizeof(int32_t), cudaMemcpyHostToDevice, S.stream);
          if (c == cudaSuccess) {
            cudaGraphExec_t& sl = sparse_regime ? S.verify_graph_sparse[M] : S.verify_graph[M];
            c = cudaGraphLaunch(sl, S.stream);
          }
          (void)s;
          return c;
        });
        if (ce != cudaSuccess) return ce;
        cudaSetDevice(S0.device_id);
        ce = cudaMemcpyAsync(h_preds_out, S0.d_argmax_batch, static_cast<size_t>(M) * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, S0.stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(S0.stream);
        return ce;
      }
    }

    ce = run_tp_both([&](size_t s, RuntimeContext& S) -> cudaError_t {
      S.in_spec_verify = S.has_stateful_layers;
      cudaError_t c = run_stage_layers(s, S, S.li_begin, S.li_end, M, start_pos, nullptr);
      if (c == cudaSuccess && s == 0) c = run_head_batch_gpu(M, start_pos);
      S.in_spec_verify = false;
      if (c == cudaSuccess && M >= 2 && M <= RuntimeContext::kMaxVerifyM && !cross_qsa) {
        S.verify_warmed_up[M] = true;
      }
      return c;
    });
    for (auto& S : stages) S->in_spec_verify = false;
    if (ce != cudaSuccess) return ce;
    cudaSetDevice(S0.device_id);
    ce = cudaMemcpyAsync(h_preds_out, S0.d_argmax_batch, static_cast<size_t>(M) * sizeof(int32_t),
                         cudaMemcpyDeviceToHost, S0.stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(S0.stream);
    return ce;
  }

  cudaError_t forward_verify_batch_multi(const int32_t* host_toks, int M, int start_pos, int32_t* h_preds_out) {
    if (tp_mode) return forward_verify_batch_tp(host_toks, M, start_pos, h_preds_out);
    auto& F = first();
    cudaSetDevice(F.device_id);
    cudaError_t ce = cudaSuccess;
    if (F.embed_tokens != nullptr) {
      ce = cudaMemcpyAsync(F.d_toks, host_toks, size_t(M) * 4, cudaMemcpyHostToDevice, F.stream);
      if (ce == cudaSuccess) ce = run_embed_if_gpu(F, M);
    } else {
      ce = gather_embed_host(host_toks, M);
    }
    for (auto& S : stages) S->in_spec_verify = S->has_stateful_layers;
    if (ce == cudaSuccess) ce = prepare_ple_host(host_toks, M);
    if (ce != cudaSuccess) {
      for (auto& S : stages) S->in_spec_verify = false;
      return ce;
    }

    const size_t act_elems =
        static_cast<size_t>(M) * static_cast<size_t>(F.mc.hidden_size) *
        static_cast<size_t>(F.hc_active ? F.mc.hc_count : 1);
    const bool cross_qsa = (last().qsa_budget > 0 && start_pos < last().qsa_budget && start_pos + M > last().qsa_budget);
    const bool sparse_regime = (last().qsa_budget > 0 && start_pos >= last().qsa_budget);

    for (size_t s = 0; s < stages.size(); ++s) {
      auto& S = *stages[s];
      cudaSetDevice(S.device_id);
      const bool stage_can_graph =
          S.use_verify_graph && S.use_full_decode_graph && !stage_has_remote_tap[s] &&
          M >= 2 && M <= RuntimeContext::kMaxVerifyM && !cross_qsa &&
          S.d_verify_pos != nullptr && S.h_verify_pos_pin != nullptr &&
          S.verify_warmed_up[M];
      S.in_spec_verify = S.has_stateful_layers;
      if (stage_can_graph) {
        *S.h_verify_pos_pin = start_pos;
        ce = cudaMemcpyAsync(S.d_verify_pos, S.h_verify_pos_pin, sizeof(int32_t), cudaMemcpyHostToDevice, S.stream);
        cudaGraphExec_t& slot = sparse_regime ? S.verify_graph_sparse[M] : S.verify_graph[M];
        if (ce == cudaSuccess && !slot) {
          cudaGraph_t g = nullptr;
          S.in_graph_capture = true;
          ce = cudaStreamBeginCapture(S.stream, cudaStreamCaptureModeThreadLocal);
          if (ce == cudaSuccess) ce = run_stage_layers(s, S, S.li_begin, S.li_end, M, start_pos, S.d_verify_pos);
          if (ce == cudaSuccess && S.is_last_stage) ce = run_head_batch_gpu(M, start_pos);
          cudaError_t ec = cudaStreamEndCapture(S.stream, &g);
          S.in_graph_capture = false;
          if (ce == cudaSuccess) ce = ec;
          if (ce == cudaSuccess && g != nullptr) {
            ce = cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0);
            cudaGraphDestroy(g);
          } else if (g != nullptr) {
            cudaGraphDestroy(g);
          }
          if (ce != cudaSuccess || !slot) {
            cudaGetLastError();
            slot = nullptr;
            S.use_verify_graph = false;
            ce = run_stage_layers(s, S, S.li_begin, S.li_end, M, start_pos, nullptr);
            if (ce == cudaSuccess && S.is_last_stage) ce = run_head_batch_gpu(M, start_pos);
          } else {
            ce = cudaGraphLaunch(slot, S.stream);
          }
        } else if (ce == cudaSuccess) {
          ce = cudaGraphLaunch(slot, S.stream);
        }
      } else {
        ce = run_stage_layers(s, S, S.li_begin, S.li_end, M, start_pos, nullptr);
        if (ce == cudaSuccess && S.is_last_stage) ce = run_head_batch_gpu(M, start_pos);
        if (ce == cudaSuccess && M >= 2 && M <= RuntimeContext::kMaxVerifyM && !cross_qsa) {
          S.verify_warmed_up[M] = true;
        }
      }
      S.in_spec_verify = false;
      if (ce != cudaSuccess) return ce;
      if (s + 1 < stages.size()) {
        auto& N = *stages[s + 1];
        const __nv_bfloat16* src_p = S.hc_active ? S.x_hc : S.x;
        __nv_bfloat16* dst_p = N.hc_active ? N.x_hc : N.x;
        ce = transfer_device_buf(S, src_p, N, dst_p, act_elems, p2p_next[s]);
        if (ce != cudaSuccess) return ce;
      }
    }
    auto& Lc = last();
    cudaSetDevice(Lc.device_id);
    ce = cudaMemcpyAsync(h_preds_out, Lc.d_argmax_batch, static_cast<size_t>(M) * sizeof(int32_t),
                         cudaMemcpyDeviceToHost, Lc.stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(Lc.stream);
    return ce;
  }

  cudaError_t wait_lru_promote(RuntimeContext& C, bool host_sync = false) {
    if (!C.lru_promote_pending || !C.lru_promote_ev) return cudaSuccess;
    cudaError_t e = host_sync
        ? cudaEventSynchronize(C.lru_promote_ev)
        : cudaStreamWaitEvent(C.stream, C.lru_promote_ev, 0);
    if (e == cudaSuccess) C.lru_promote_pending = false;
    return e;
  }

  cudaError_t forward_verify_batch(const int32_t* host_toks, int M, int start_pos, int32_t* h_preds_out) {
    if (is_multi_gpu()) return forward_verify_batch_multi(host_toks, M, start_pos, h_preds_out);
    auto& C = first();
    const bool cross_qsa_boundary =
        (C.qsa_budget > 0 && start_pos < C.qsa_budget && start_pos + M > C.qsa_budget);
    static const bool prof_layers_v =
        (std::getenv("SMIDDY_PROFILE_LAYERS") && std::string(std::getenv("SMIDDY_PROFILE_LAYERS")) == "1");
    const bool can_gpu_moe_graph =
        C.use_gpu_moe_graph && C.expert_pool_mode && !prof_layers_v && !runtime::subop_prof().enabled_subops() &&
        C.use_verify_graph && M >= 2 && M <= RuntimeContext::kMaxVerifyM &&
        !cross_qsa_boundary && C.d_verify_pos != nullptr && C.h_verify_pos_pin != nullptr &&
        C.d_exp_to_slot != nullptr && C.d_miss_log != nullptr && C.d_miss_log_cnt != nullptr;
    const bool sparse_regime = (C.qsa_budget > 0 && start_pos >= C.qsa_budget);
    bool can_layer_graph =
        !can_gpu_moe_graph &&
        C.use_layer_pre_moe_graph && C.expert_pool_mode && !prof_layers_v && !runtime::subop_prof().enabled_subops() &&
        C.use_verify_graph && M >= 2 && M <= RuntimeContext::kMaxVerifyM &&
        !cross_qsa_boundary && C.d_verify_pos != nullptr && C.h_verify_pos_pin != nullptr;
    static const bool defer_tail_graph =
        !(std::getenv("SMIDDY_DEFER_TAIL_GRAPH") &&
          std::string(std::getenv("SMIDDY_DEFER_TAIL_GRAPH")) == "0");
    if (can_layer_graph && !C.use_full_decode_graph && defer_tail_graph) {
      const int primary_m = (C.drafter && C.drafter->draft_k() > 0) ? (C.drafter->draft_k() + 1) : 0;
      const int sr_idx = sparse_regime ? 1 : 0;
      const auto& gvec_chk = sparse_regime ? C.layer_pre_moe_graph_sparse[M] : C.layer_pre_moe_graph[M];
      const bool gvec_ready = (static_cast<int>(gvec_chk.size()) == C.mc.num_layers && gvec_chk[0] != nullptr);
      if (!gvec_ready && M != primary_m) {
        if (++C.layer_graph_seen[sr_idx][M] < 2) {
          can_layer_graph = false;
        }
      }
    }
    const bool can_graph =
        C.use_verify_graph && M >= 2 && M <= RuntimeContext::kMaxVerifyM &&
        !cross_qsa_boundary &&
        (C.use_full_decode_graph || C.use_prefix_decode_graph || can_gpu_moe_graph || can_layer_graph) &&
        C.d_verify_pos != nullptr && C.h_verify_pos_pin != nullptr;
    if (!can_graph || !C.verify_warmed_up[M]) {
      cudaError_t we = wait_lru_promote(C, /*host_sync=*/false);
      if (we != cudaSuccess) return we;
      cudaError_t ce = forward_verify_eager(host_toks, M, start_pos, h_preds_out);
      if (ce == cudaSuccess && can_graph) C.verify_warmed_up[M] = true;
      return ce;
    }

    auto& sp_step = runtime::subop_prof();
    const bool do_step = sp_step.enabled_step();
    std::chrono::steady_clock::time_point _st0, _st1;
    if (do_step) _st0 = std::chrono::steady_clock::now();
    cudaError_t ce = wait_lru_promote(C, /*host_sync=*/(can_gpu_moe_graph && C.d_exp_to_slot_dirty));
    if (ce == cudaSuccess) ce = wait_pending_commit(C, /*host_sync=*/false);
    if (ce == cudaSuccess && can_gpu_moe_graph && C.d_exp_to_slot_dirty) {
      const size_t e2s_bytes = C.exp_to_slot.size() * sizeof(int32_t);
      std::memcpy(C.h_exp_to_slot_pin, C.exp_to_slot.data(), e2s_bytes);
      ce = cudaMemcpyAsync(C.d_exp_to_slot, C.h_exp_to_slot_pin, e2s_bytes,
                           cudaMemcpyHostToDevice, C.stream);
      if (ce == cudaSuccess) C.d_exp_to_slot_dirty = false;
    }
    *C.h_verify_pos_pin = start_pos;
    if (ce == cudaSuccess) {
      ce = cudaMemcpyAsync(C.d_verify_pos, C.h_verify_pos_pin, sizeof(int32_t),
                           cudaMemcpyHostToDevice, C.stream);
    }
    if (ce == cudaSuccess) {
      if (C.embed_tokens != nullptr) {
        ce = cudaMemcpyAsync(C.d_toks, host_toks, size_t(M) * 4, cudaMemcpyHostToDevice, C.stream);
      } else {
        ce = gather_embed_host(host_toks, M);
      }
    }
    static const bool defer_ple_env =
        !(std::getenv("SMIDDY_DEFER_PLE") && std::string(std::getenv("SMIDDY_DEFER_PLE")) == "0");
    const bool defer_ple =
        defer_ple_env && can_layer_graph && !C.use_full_decode_graph && !can_gpu_moe_graph &&
        C.hc_active && C.mc.num_layers > 0 && !C.layers[0].ple.enabled;
    C.in_spec_verify = C.has_stateful_layers;
    if (ce == cudaSuccess && !defer_ple) ce = prepare_ple_host(host_toks, M);
    if (do_step) {
      _st1 = std::chrono::steady_clock::now();
      sp_step.step_embed_ple_ms += std::chrono::duration<double, std::milli>(_st1 - _st0).count();
    }
    if (ce != cudaSuccess) {
      C.in_spec_verify = false;
      return ce;
    }

    if (can_gpu_moe_graph && !C.use_full_decode_graph) {
      cudaGraphExec_t& slot = sparse_regime ? C.verify_graph_sparse[M] : C.verify_graph[M];
      if (!slot) {
        cudaGraph_t g = nullptr;
        C.in_graph_capture = true;
        C.in_gpu_moe_verify = true;
        ce = cudaStreamBeginCapture(C.stream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) {
          ce = cudaMemsetAsync(C.d_miss_log_cnt, 0, sizeof(int32_t), C.stream);
        }
        if (ce == cudaSuccess) ce = run_embed_if_gpu(C, M);
        if (ce == cudaSuccess) ce = run_stage_layers(0, C, 0, C.mc.num_layers, M, start_pos, C.d_verify_pos);
        if (ce == cudaSuccess) ce = run_head_batch_gpu(M, start_pos);
        cudaError_t ec = cudaStreamEndCapture(C.stream, &g);
        C.in_gpu_moe_verify = false;
        C.in_graph_capture = false;
        if (ce == cudaSuccess) ce = ec;
        if (ce == cudaSuccess && g != nullptr) {
          ce = cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0);
          cudaGraphDestroy(g);
        } else if (g != nullptr) {
          cudaGraphDestroy(g);
        }
        if (ce != cudaSuccess || !slot) {
          std::fprintf(stderr, "[smiddy] warn: gpu-moe verify CUDA graph capture failed (M=%d: %s); falling back to eager\n",
                       M, cudaGetErrorString(ce));
          cudaGetLastError();
          slot = nullptr;
          C.use_gpu_moe_graph = false;
          C.in_spec_verify = false;
          return forward_verify_eager(host_toks, M, start_pos, h_preds_out);
        }
      }
      ce = cudaGraphLaunch(slot, C.stream);
      C.in_spec_verify = false;
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(h_preds_out, C.d_argmax_batch, static_cast<size_t>(M) * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, C.stream);
      }
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(C.h_miss_log_cnt_pin, C.d_miss_log_cnt, sizeof(int32_t),
                             cudaMemcpyDeviceToHost, C.stream);
      }
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(C.h_miss_log_pin, C.d_miss_log,
                             static_cast<size_t>(RuntimeContext::kMissLogCap) * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, C.stream);
      }
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(C.stream);
      if (do_step) {
        sp_step.step_layers_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _st1).count();
      }
      if (ce == cudaSuccess && C.lru_cap > 0 && C.dma_stream != nullptr && C.lru_promote_ev != nullptr) {
        const int n_log = std::min(RuntimeContext::kMissLogCap, std::max(0, *C.h_miss_log_cnt_pin));
        if (n_log > 0) {
          constexpr int kMaxPromote = 8;
          int n_promoted = 0;
          C.lru_misses += static_cast<uint64_t>(n_log);
          for (int i = 0; i < n_log && n_promoted < kMaxPromote && ce == cudaSuccess; ++i) {
            const uint32_t packed = static_cast<uint32_t>(C.h_miss_log_pin[i]);
            const int li = static_cast<int>(packed >> 16);
            const int e = static_cast<int>(packed & 0xFFFFu);
            if (li < 0 || li >= C.mc.num_layers) continue;
            const auto& moe = C.layers[li].ffn.moe.moe;
            if (!moe.enabled || !moe.offloaded || !moe.fused_gate_up || !moe.h_exp_packed) continue;
            if (e < 0 || e >= moe.E) continue;
            const size_t idx = static_cast<size_t>(li) * moe.E + e;
            if (idx >= C.exp_to_slot.size() || C.exp_to_slot[idx] >= 0) continue;
            int victim = C.lru_pop_victim();
            if (victim < 0 || victim >= C.lru_cap) break;
            int old_l = C.slot_layer[victim];
            int old_e = C.slot_exp[victim];
            if (old_l >= 0 && old_e >= 0) {
              const int old_E = C.layers[old_l].ffn.moe.moe.E;
              const size_t old_idx = static_cast<size_t>(old_l) * old_E + old_e;
              if (old_idx < C.exp_to_slot.size()) {
                C.exp_to_slot[old_idx] = -1;
                C.h_exp_to_slot_pin[old_idx] = -1;
              }
            }
            C.slot_layer[victim] = li;
            C.slot_exp[victim] = e;
            C.slot_last_use[victim] = ++C.lru_clock;
            C.exp_to_slot[idx] = victim;
            C.h_exp_to_slot_pin[idx] = victim;
            uint8_t* dst = C.d_exp_cache + static_cast<size_t>(victim) * C.exp_cache_stride;
            ce = cudaMemcpyAsync(
                dst,
                moe.h_exp_packed + static_cast<size_t>(e) * moe.exp_packed_stride,
                moe.exp_packed_stride,
                cudaMemcpyHostToDevice,
                C.dma_stream);
            ++n_promoted;
          }
          if (n_promoted > 0 && ce == cudaSuccess) {
            ce = cudaMemcpyAsync(
                C.d_exp_to_slot, C.h_exp_to_slot_pin,
                C.exp_to_slot.size() * sizeof(int32_t),
                cudaMemcpyHostToDevice, C.dma_stream);
            if (ce == cudaSuccess) ce = cudaEventRecord(C.lru_promote_ev, C.dma_stream);
            if (ce == cudaSuccess) {
              C.lru_promote_pending = true;
              C.d_exp_to_slot_dirty = false;
            }
          }
        }
      }
      return ce;
    }
    if (can_layer_graph && !C.use_full_decode_graph) {
      auto& gvec = sparse_regime ? C.layer_pre_moe_graph_sparse[M] : C.layer_pre_moe_graph[M];
      if (static_cast<int>(gvec.size()) != C.mc.num_layers) {
        gvec.assign(C.mc.num_layers, nullptr);
      }
      const int H = C.mc.hidden_size;
      const bool tap_active = (C.drafter && C.drafter->needs_layer_taps());
      runtime::DensePrefetchState no_pf;
      for (int li = 0; li < C.mc.num_layers && ce == cudaSuccess; ++li) {
        const auto& L = C.layers[li];
        const bool is_off_moe = L.ffn.moe.enabled() && L.ffn.moe.moe.offloaded;
        if (defer_ple && L.ple.enabled) {
          ce = const_cast<runtime::PleNgramModule&>(L.ple).upload_host_async(C, M);
          if (ce != cudaSuccess) break;
        }
        if (!gvec[li]) {
          cudaGraph_t g = nullptr;
          C.in_graph_capture = true;
          cudaError_t cap = cudaStreamBeginCapture(C.stream, cudaStreamCaptureModeThreadLocal);
          if (cap == cudaSuccess && li == 0) {
            cap = run_embed_if_gpu(C, M);
            if (cap == cudaSuccess && C.hc_active) {
              cap = cuda::generic_hc_init_bf16(C.x, C.x_hc, M, C.mc.hc_count, C.mc.hidden_size, C.stream);
            }
            if (cap == cudaSuccess && !C.hc_active && tap_active) {
              cap = emit_tap(0, C, 0, C.x, M, start_pos, H);
            }
          }
          if (cap == cudaSuccess && li > 0) {
            const auto& Lp = C.layers[li - 1];
            if (C.hc_active) {
              if (L.ple.enabled) {
                cap = Lp.mlp_hc.inject(C, C.x_hc, C.mlp_out, C.hc_inj_buf, M);
              }
            } else {
              if (Lp.norms.post_ffn_ln != nullptr) {
                cap = cuda::generic_rmsnorm_bf16(C.mlp_out, Lp.norms.post_ffn_ln, nullptr, C.mlp_out, M, H, C.mc.norm_eps, C.stream);
              }
              if (cap == cudaSuccess) {
                cap = cuda::generic_residual_add_scale_bf16(
                    C.x, C.mlp_out, C.x, int64_t(M) * H, 1.0f, Lp.norms.layer_scalar, C.stream);
              }
              if (cap == cudaSuccess && tap_active) {
                cap = emit_tap(0, C, li, C.x, M, start_pos, H);
              }
            }
          }
          if (cap == cudaSuccess) {
            if (C.hc_active) {
              if (L.ple.enabled) {
                cap = const_cast<runtime::PleNgramModule&>(L.ple).run_gpu(C, M, C.x_hc);
              }
              if (cap == cudaSuccess) {
                if (li > 0 && !L.ple.enabled) {
                  cap = L.attn_hc.inject_and_mix_in(C, C.x_hc, C.mlp_out, C.hc_inj_buf, C.h, C.hc_inj_buf, M);
                } else {
                  cap = L.attn_hc.mix_in(C, C.x_hc, C.h, C.hc_inj_buf, M);
                }
              }
              if (cap == cudaSuccess && tap_active) cap = emit_tap(0, C, li, C.h, M, start_pos, H);
              if (cap == cudaSuccess) cap = L.seq_mixer.run(C, M, start_pos, C.d_verify_pos);
              if (cap == cudaSuccess) {
                cap = L.mlp_hc.inject_and_mix_in(C, C.x_hc, C.o_out, C.hc_inj_buf, C.h, C.hc_inj_buf, M);
              }
            } else {
              cap = cuda::generic_rmsnorm_bf16(C.x, L.norms.input_ln, nullptr, C.h, M, H, C.mc.norm_eps, C.stream);
              if (cap == cudaSuccess) cap = L.seq_mixer.run(C, M, start_pos, C.d_verify_pos);
              if (cap == cudaSuccess && L.norms.post_attn_ln != nullptr) {
                cap = cuda::generic_rmsnorm_bf16(C.o_out, L.norms.post_attn_ln, nullptr, C.o_out, M, H, C.mc.norm_eps, C.stream);
              }
              if (cap == cudaSuccess) {
                cap = cuda::generic_residual_add_rmsnorm_bf16(
                    C.x, C.o_out, L.norms.pre_ffn_ln, nullptr, C.h, M, H, C.mc.norm_eps, C.stream);
              }
            }
          }
          const bool fuse_router_sgate =
              !(std::getenv("SMIDDY_FUSE_ROUTER_SGATE") &&
                std::string(std::getenv("SMIDDY_FUSE_ROUTER_SGATE")) == "0");
          const runtime::LinearProj* sg_fuse =
              (fuse_router_sgate && M >= 2 && M <= 9 && L.ffn.shared_expert.enabled &&
               L.ffn.shared_expert_gate.N == 1 && !L.ffn.shared_expert_gate.is_nvfp4 &&
               !L.ffn.shared_expert_gate.offloaded && L.ffn.shared_expert_gate.bias == nullptr &&
               L.ffn.shared_expert_gate.w_bf16 != nullptr &&
               L.ffn.shared_expert_gate.K == H && C.shared_gate_buf != nullptr)
                  ? &L.ffn.shared_expert_gate
                  : nullptr;
          if (cap == cudaSuccess && is_off_moe) {
            cap = L.ffn.moe.run_router_d2h(C, M, sg_fuse);
          }
          cudaError_t ec = cudaStreamEndCapture(C.stream, &g);
          C.in_graph_capture = false;
          if (cap == cudaSuccess) cap = ec;
          if (cap == cudaSuccess && g != nullptr) {
            cap = cudaGraphInstantiate(&gvec[li], g, nullptr, nullptr, 0);
            cudaGraphDestroy(g);
          } else if (g != nullptr) {
            cudaGraphDestroy(g);
          }
          if (cap != cudaSuccess || !gvec[li]) {
            std::fprintf(stderr, "[smiddy] warn: layer pre-MoE CUDA graph capture failed (li=%d M=%d: %s); falling back to eager\n",
                         li, M, cudaGetErrorString(cap));
            cudaGetLastError();
            gvec[li] = nullptr;
            C.use_layer_pre_moe_graph = false;
            C.in_spec_verify = false;
            return forward_verify_eager(host_toks, M, start_pos, h_preds_out);
          }
        }
        ce = cudaGraphLaunch(gvec[li], C.stream);
        if (ce == cudaSuccess && defer_ple && li + 1 < C.mc.num_layers && C.layers[li + 1].ple.enabled) {
          ce = const_cast<runtime::PleNgramModule&>(C.layers[li + 1].ple).prepare_host_cpu(C, host_toks, M);
        }
        if (ce == cudaSuccess) {
          static const bool fuse_router_sgate =
              !(std::getenv("SMIDDY_FUSE_ROUTER_SGATE") &&
                std::string(std::getenv("SMIDDY_FUSE_ROUTER_SGATE")) == "0");
          const bool sg_done_in_graph =
              is_off_moe && fuse_router_sgate && M >= 2 && M <= 9 && L.ffn.shared_expert.enabled &&
              L.ffn.shared_expert_gate.N == 1 && !L.ffn.shared_expert_gate.is_nvfp4 &&
              !L.ffn.shared_expert_gate.offloaded && L.ffn.shared_expert_gate.bias == nullptr &&
              L.ffn.shared_expert_gate.w_bf16 != nullptr &&
              L.ffn.shared_expert_gate.K == H && C.shared_gate_buf != nullptr;
          ce = L.ffn.run(C, li, M, no_pf, nullptr, /*skip_router_d2h=*/is_off_moe,
                         /*next_prefill_li=*/-1, /*shared_gate_done=*/sg_done_in_graph);
        }
      }
      if (ce == cudaSuccess && C.mc.num_layers > 0) {
        const auto& Ll = C.layers[C.mc.num_layers - 1];
        if (C.hc_active) {
          ce = Ll.mlp_hc.inject(C, C.x_hc, C.mlp_out, C.hc_inj_buf, M);
        } else {
          if (Ll.norms.post_ffn_ln != nullptr) {
            ce = cuda::generic_rmsnorm_bf16(C.mlp_out, Ll.norms.post_ffn_ln, nullptr, C.mlp_out, M, H, C.mc.norm_eps, C.stream);
          }
          if (ce == cudaSuccess) {
            ce = cuda::generic_residual_add_scale_bf16(
                C.x, C.mlp_out, C.x, int64_t(M) * H, 1.0f, Ll.norms.layer_scalar, C.stream);
          }
          if (ce == cudaSuccess && tap_active) {
            ce = emit_tap(0, C, C.mc.num_layers, C.x, M, start_pos, H);
          }
        }
      }
      C.in_spec_verify = false;
      if (do_step) {
        sp_step.step_layers_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _st1).count();
      }
      if (ce == cudaSuccess) ce = run_head_batch(M, start_pos, h_preds_out);
      return ce;
    }
    if (C.use_full_decode_graph) {
      cudaGraphExec_t& slot = sparse_regime ? C.verify_graph_sparse[M] : C.verify_graph[M];
      if (!slot) {
        cudaGraph_t g = nullptr;
        C.in_graph_capture = true;
        ce = cudaStreamBeginCapture(C.stream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) ce = run_embed_if_gpu(C, M);
        if (ce == cudaSuccess) ce = run_stage_layers(0, C, 0, C.mc.num_layers, M, start_pos, C.d_verify_pos);
        if (ce == cudaSuccess) ce = run_head_batch_gpu(M, start_pos);
        cudaError_t ec = cudaStreamEndCapture(C.stream, &g);
        C.in_graph_capture = false;
        if (ce == cudaSuccess) ce = ec;
        if (ce == cudaSuccess && g != nullptr) {
          ce = cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0);
          cudaGraphDestroy(g);
        } else if (g != nullptr) {
          cudaGraphDestroy(g);
        }
        if (ce != cudaSuccess || !slot) {
          std::fprintf(stderr, "[smiddy] warn: full verify CUDA graph capture failed (M=%d: %s); falling back to eager\n",
                       M, cudaGetErrorString(ce));
          cudaGetLastError();
          slot = nullptr;
          C.use_verify_graph = false;
          C.in_spec_verify = false;
          return forward_verify_eager(host_toks, M, start_pos, h_preds_out);
        }
      }
      ce = cudaGraphLaunch(slot, C.stream);
      C.in_spec_verify = false;
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(h_preds_out, C.d_argmax_batch, static_cast<size_t>(M) * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, C.stream);
      }
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(C.stream);
      return ce;
    }

    cudaGraphExec_t& pslot = sparse_regime ? C.verify_prefix_graph_sparse[M] : C.verify_prefix_graph[M];
    if (!pslot) {
      cudaGraph_t g = nullptr;
      C.in_graph_capture = true;
      ce = cudaStreamBeginCapture(C.stream, cudaStreamCaptureModeThreadLocal);
      if (ce == cudaSuccess) ce = run_embed_if_gpu(C, M);
      if (ce == cudaSuccess) ce = run_stage_layers(0, C, 0, C.first_offload_layer, M, start_pos, C.d_verify_pos);
      cudaError_t ec = cudaStreamEndCapture(C.stream, &g);
      C.in_graph_capture = false;
      if (ce == cudaSuccess) ce = ec;
      if (ce == cudaSuccess && g != nullptr) {
        ce = cudaGraphInstantiate(&pslot, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
      } else if (g != nullptr) {
        cudaGraphDestroy(g);
      }
      if (ce != cudaSuccess || !pslot) {
        std::fprintf(stderr, "[smiddy] warn: prefix verify CUDA graph capture failed (M=%d: %s); falling back to eager\n",
                     M, cudaGetErrorString(ce));
        cudaGetLastError();
        pslot = nullptr;
        C.use_verify_graph = false;
        C.in_spec_verify = false;
        return forward_verify_eager(host_toks, M, start_pos, h_preds_out);
      }
    }
    ce = cudaGraphLaunch(pslot, C.stream);
    if (ce == cudaSuccess) ce = run_stage_layers(0, C, C.first_offload_layer, C.mc.num_layers, M, start_pos, nullptr);
    C.in_spec_verify = false;
    if (ce == cudaSuccess) ce = run_head_batch(M, start_pos, h_preds_out);
    return ce;
  }

  cudaError_t forward_chunk(const int32_t* host_toks, int M, int start_pos, bool need_logits, bool greedy_fast = false) {
    auto& F = first();
    cudaSetDevice(F.device_id);
    cudaError_t ce = wait_lru_promote(F, /*host_sync=*/false);
    if (ce == cudaSuccess) ce = wait_pending_commit(F, /*host_sync=*/false);
    if (ce != cudaSuccess) return ce;
    ce = upload_embed_all(host_toks, M);
    if (ce != cudaSuccess) return ce;
    ce = prepare_ple_host(host_toks, M);
    if (ce != cudaSuccess) return ce;
    ce = run_all_stages(M, start_pos, /*spec_verify=*/false);
    if (ce != cudaSuccess || !need_logits) return ce;
    return run_head(M, greedy_fast);
  }

  cudaError_t forward_decode_fast(int32_t tok, int32_t pos) {
    if (is_multi_gpu()) return forward_chunk(&tok, 1, pos, true, /*greedy_fast=*/true);
    auto& C = first();
    cudaError_t we = wait_lru_promote(C, /*host_sync=*/false);
    if (we == cudaSuccess) we = wait_pending_commit(C, /*host_sync=*/false);
    if (we != cudaSuccess) return we;
    if (!C.decode_warmed_up || (!C.use_full_decode_graph && !C.use_prefix_decode_graph)) {
      cudaError_t ce = forward_chunk(&tok, 1, pos, true, /*greedy_fast=*/true);
      if (ce == cudaSuccess) C.decode_warmed_up = true;
      return ce;
    }
    C.h_decode_meta_pin[0] = tok;
    C.h_decode_meta_pin[1] = pos;
    cudaError_t ce = cudaMemcpyAsync(C.d_toks, C.h_decode_meta_pin, 8, cudaMemcpyHostToDevice, C.stream);
    if (ce == cudaSuccess && C.embed_tokens == nullptr) {
      ce = gather_embed_host(&tok, 1);
    }
    if (ce == cudaSuccess) {
      ce = prepare_ple_host(&tok, 1);
    }
    if (ce != cudaSuccess) return ce;

    const int32_t* d_pos = C.d_toks + 1;
    const bool sparse_regime = (C.qsa_budget > 0 && pos >= C.qsa_budget);
    if (C.use_full_decode_graph) {
      cudaGraphExec_t& slot = sparse_regime ? C.decode_graph_sparse : C.decode_graph;
      if (!slot) {
        cudaGraph_t g = nullptr;
        C.in_graph_capture = true;
        ce = cudaStreamBeginCapture(C.stream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) ce = run_embed_if_gpu(C, 1);
        if (ce == cudaSuccess) ce = run_stage_layers(0, C, 0, C.mc.num_layers, 1, pos, d_pos);
        if (ce == cudaSuccess) ce = run_head(1, /*greedy_fast=*/true);
        cudaError_t ec = cudaStreamEndCapture(C.stream, &g);
        C.in_graph_capture = false;
        if (ce == cudaSuccess) ce = ec;
        if (ce == cudaSuccess && g != nullptr) {
          ce = cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0);
          cudaGraphDestroy(g);
        } else if (g != nullptr) {
          cudaGraphDestroy(g);
        }
        if (ce != cudaSuccess || !slot) {
          std::fprintf(stderr, "[smiddy] warn: full decode CUDA graph capture failed (%s); falling back to eager\n",
                       cudaGetErrorString(ce));
          cudaGetLastError();
          slot = nullptr;
          C.use_full_decode_graph = false;
          return forward_chunk(&tok, 1, pos, true, /*greedy_fast=*/true);
        }
      }
      return cudaGraphLaunch(slot, C.stream);
    }

    cudaGraphExec_t& pslot = sparse_regime ? C.res_prefix_graph_sparse : C.res_prefix_graph;
    if (!pslot) {
      cudaGraph_t g = nullptr;
      C.in_graph_capture = true;
      ce = cudaStreamBeginCapture(C.stream, cudaStreamCaptureModeThreadLocal);
      if (ce == cudaSuccess) ce = run_embed_if_gpu(C, 1);
      if (ce == cudaSuccess) ce = run_stage_layers(0, C, 0, C.first_offload_layer, 1, pos, d_pos);
      cudaError_t ec = cudaStreamEndCapture(C.stream, &g);
      C.in_graph_capture = false;
      if (ce == cudaSuccess) ce = ec;
      if (ce == cudaSuccess && g != nullptr) {
        ce = cudaGraphInstantiate(&pslot, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
      } else if (g != nullptr) {
        cudaGraphDestroy(g);
      }
      if (ce != cudaSuccess || !pslot) {
        std::fprintf(stderr, "[smiddy] warn: prefix decode CUDA graph capture failed (%s); falling back to eager\n",
                     cudaGetErrorString(ce));
        cudaGetLastError();
        pslot = nullptr;
        C.use_prefix_decode_graph = false;
        return forward_chunk(&tok, 1, pos, true, /*greedy_fast=*/true);
      }
    }
    ce = cudaGraphLaunch(pslot, C.stream);
    if (ce == cudaSuccess) ce = run_stage_layers(0, C, C.first_offload_layer, C.mc.num_layers, 1, pos, nullptr);
    if (ce == cudaSuccess) ce = run_head(1, /*greedy_fast=*/true);
    return ce;
  }

  static int32_t sample_from_top64_host(
      const float* vals_in,
      const int32_t* ids_in,
      const SmiddySampleParams& sp,
      std::mt19937_64& rng,
      const std::vector<int32_t>* extra_seen_ids = nullptr) {
    float vals[64];
    int32_t ids[64];
    int n_valid = 0;
    const float rep = (sp.repetition_penalty > 0.0f) ? sp.repetition_penalty : 1.0f;
    const bool do_rep = std::abs(rep - 1.0f) > 1e-6f;
    const float pres = sp.presence_penalty;
    const bool do_pres = std::abs(pres) > 1e-6f;
    for (int i = 0; i < 64; ++i) {
      if (ids_in[i] < 0 || !std::isfinite(vals_in[i])) continue;
      float v = vals_in[i];
      if (extra_seen_ids && !extra_seen_ids->empty() && (do_rep || do_pres)) {
        for (int32_t tid : *extra_seen_ids) {
          if (tid == ids_in[i]) {
            if (do_rep) v = (v > 0.0f) ? (v / rep) : (v * rep);
            if (do_pres) v -= pres;
            break;
          }
        }
      }
      vals[n_valid] = v;
      ids[n_valid] = ids_in[i];
      ++n_valid;
    }
    if (n_valid <= 0) return 0;
    // Re-sort small 64-element array if intra-batch extra_seen_ids modified values.
    if (extra_seen_ids && !extra_seen_ids->empty() && (do_rep || do_pres)) {
      for (int i = 1; i < n_valid; ++i) {
        float kv = vals[i];
        int32_t ki = ids[i];
        int j = i - 1;
        while (j >= 0 && (vals[j] < kv || (vals[j] == kv && ids[j] > ki))) {
          vals[j + 1] = vals[j];
          ids[j + 1] = ids[j];
          --j;
        }
        vals[j + 1] = kv;
        ids[j + 1] = ki;
      }
    }
    if (sp.temperature <= 0.0f) {
      return ids[0];
    }
    int k = (sp.top_k > 0) ? std::min(std::min(sp.top_k, 64), n_valid) : n_valid;
    float inv_t = 1.0f / sp.temperature;
    float max_l = vals[0] * inv_t;
    double probs[64];
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
      double p = std::exp(static_cast<double>(vals[i] * inv_t - max_l));
      probs[i] = p;
      sum += p;
    }
    double inv_s = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (int i = 0; i < k; ++i) probs[i] *= inv_s;

    int keep = k;
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
      double cum = 0.0;
      for (int i = 0; i < k; ++i) {
        cum += probs[i];
        if (cum >= static_cast<double>(sp.top_p)) {
          keep = i + 1;
          break;
        }
      }
    }
    double keep_sum = 0.0;
    for (int i = 0; i < keep; ++i) keep_sum += probs[i];
    std::uniform_real_distribution<double> dist(0.0, keep_sum);
    double r = dist(rng);
    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
      acc += probs[i];
      if (acc >= r) return ids[i];
    }
    return ids[keep - 1];
  }

  cudaError_t pick_next_token(
      const SmiddySampleParams* sample,
      std::mt19937_64& rng,
      int32_t* out_tok,
      const std::vector<uint32_t>* rep_bits = nullptr,
      const std::vector<uint32_t>* pres_bits = nullptr) {
    auto& C = last();
    cudaSetDevice(C.device_id);
    const bool do_rep = sample && sample->repetition_penalty > 0.0f &&
                        std::abs(sample->repetition_penalty - 1.0f) > 1e-6f;
    const bool do_pres = sample && std::abs(sample->presence_penalty) > 1e-6f;
    const bool has_pen = do_rep || do_pres;
    if (sample && (sample->temperature > 0.0f || has_pen)) {
      if (C.d_sample_top64_vals && C.d_sample_top64_ids &&
          C.h_sample_top64_vals_pin && C.h_sample_top64_ids_pin) {
        const uint32_t* d_rep = nullptr;
        const uint32_t* d_pres = nullptr;
        cudaError_t ce = cudaSuccess;
        if (do_rep && rep_bits && C.d_rep_bits && rep_bits->size() == C.seen_bits_words) {
          ce = cudaMemcpyAsync(C.d_rep_bits, rep_bits->data(), C.seen_bits_words * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, C.stream);
          d_rep = C.d_rep_bits;
        }
        if (ce == cudaSuccess && do_pres && pres_bits && C.d_pres_bits && pres_bits->size() == C.seen_bits_words) {
          ce = cudaMemcpyAsync(C.d_pres_bits, pres_bits->data(), C.seen_bits_words * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, C.stream);
          d_pres = C.d_pres_bits;
        }
        if (ce == cudaSuccess) {
          ce = cuda::generic_logits_topk64_bf16(
              C.logits_bf16, 1, C.mc.vocab_size, C.mc.logit_softcap,
              d_rep, d_pres, sample->repetition_penalty, sample->presence_penalty,
              C.d_sample_top64_vals, C.d_sample_top64_ids, C.stream);
        }
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(C.h_sample_top64_vals_pin, C.d_sample_top64_vals, 64 * sizeof(float),
                               cudaMemcpyDeviceToHost, C.stream);
        }
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(C.h_sample_top64_ids_pin, C.d_sample_top64_ids, 64 * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, C.stream);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(C.stream);
        if (ce != cudaSuccess) return ce;
        *out_tok = sample_from_top64_host(C.h_sample_top64_vals_pin, C.h_sample_top64_ids_pin, *sample, rng);
        return cudaSuccess;
      }
      C.h_logits.resize(C.mc.vocab_size);
      cudaError_t ce = cudaMemcpyAsync(C.h_logits.data(), C.logits_f32, size_t(C.mc.vocab_size) * 4,
                                       cudaMemcpyDeviceToHost, C.stream);
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(C.stream);
      if (ce != cudaSuccess) return ce;
      *out_tok = sample_logits_host(C.h_logits, *sample, rng, nullptr);
      return cudaSuccess;
    }
    cudaError_t ce = cudaMemcpyAsync(out_tok, C.d_argmax, 4, cudaMemcpyDeviceToHost, C.stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(C.stream);
    return ce;
  }

  cudaError_t sample_verify_batch_gpu_top64(
      int M,
      int k_step,
      const int32_t* draft_toks,
      const SmiddySampleParams& sp,
      std::mt19937_64& rng,
      const std::vector<uint32_t>* rep_bits,
      const std::vector<uint32_t>* pres_bits,
      int32_t* v_preds_out,
      int* n_acc_out) {
    auto& C = last();
    cudaSetDevice(C.device_id);
    const int V = C.mc.vocab_size;
    const bool do_rep = sp.repetition_penalty > 0.0f && std::abs(sp.repetition_penalty - 1.0f) > 1e-6f;
    const bool do_pres = std::abs(sp.presence_penalty) > 1e-6f;
    const uint32_t* d_rep = nullptr;
    const uint32_t* d_pres = nullptr;
    cudaError_t ce = cudaSuccess;
    if (do_rep && rep_bits && C.d_rep_bits && rep_bits->size() == C.seen_bits_words) {
      ce = cudaMemcpyAsync(C.d_rep_bits, rep_bits->data(), C.seen_bits_words * sizeof(uint32_t),
                           cudaMemcpyHostToDevice, C.stream);
      d_rep = C.d_rep_bits;
    }
    if (ce == cudaSuccess && do_pres && pres_bits && C.d_pres_bits && pres_bits->size() == C.seen_bits_words) {
      ce = cudaMemcpyAsync(C.d_pres_bits, pres_bits->data(), C.seen_bits_words * sizeof(uint32_t),
                           cudaMemcpyHostToDevice, C.stream);
      d_pres = C.d_pres_bits;
    }
    if (ce == cudaSuccess) {
      ce = cuda::generic_logits_topk64_bf16(
          C.logits_bf16_batch, M, V, C.mc.logit_softcap,
          d_rep, d_pres, sp.repetition_penalty, sp.presence_penalty,
          C.d_sample_top64_vals, C.d_sample_top64_ids, C.stream);
    }
    const size_t n_copy = static_cast<size_t>(M) * 64ULL;
    if (ce == cudaSuccess) {
      ce = cudaMemcpyAsync(C.h_sample_top64_vals_pin, C.d_sample_top64_vals, n_copy * sizeof(float),
                           cudaMemcpyDeviceToHost, C.stream);
    }
    if (ce == cudaSuccess) {
      ce = cudaMemcpyAsync(C.h_sample_top64_ids_pin, C.d_sample_top64_ids, n_copy * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, C.stream);
    }
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(C.stream);
    if (ce != cudaSuccess) return ce;

    std::vector<int32_t> temp_flipped;
    temp_flipped.reserve(k_step);
    auto bit_is_set = [](const std::vector<uint32_t>* bits, int32_t tid) -> bool {
      if (!bits || tid < 0) return false;
      size_t w = static_cast<size_t>(tid) >> 5;
      return w < bits->size() && (((*bits)[w] >> (tid & 31)) & 1u) != 0u;
    };
    int n_acc = 0;
    for (int i = 0; i <= k_step; ++i) {
      const float* row_v = C.h_sample_top64_vals_pin + static_cast<size_t>(i) * 64ULL;
      const int32_t* row_i = C.h_sample_top64_ids_pin + static_cast<size_t>(i) * 64ULL;
      int32_t y = sample_from_top64_host(row_v, row_i, sp, rng, temp_flipped.empty() ? nullptr : &temp_flipped);
      v_preds_out[i] = y;
      if (i < k_step) {
        if (y != draft_toks[i]) {
          n_acc = i;
          break;
        }
        if ((do_rep && !bit_is_set(rep_bits, y)) || (do_pres && !bit_is_set(pres_bits, y))) {
          if (std::find(temp_flipped.begin(), temp_flipped.end(), y) == temp_flipped.end()) {
            temp_flipped.push_back(y);
          }
        }
      } else {
        n_acc = k_step;
      }
    }
    *n_acc_out = n_acc;
    return cudaSuccess;
  }

  TargetDraftContext make_draft_context() {
    auto& Lc = last();
    auto& F = first();
    TargetDraftContext tc;
    tc.mc = &Lc.mc;
    tc.rctx = &Lc;
    tc.stream = Lc.stream;
    tc.use_i8_kv = Lc.use_i8_kv;
    tc.kv_mode = Lc.kv_mode;
    tc.d_toks = Lc.d_toks;
    tc.embed_tokens = Lc.embed_tokens ? Lc.embed_tokens : F.embed_tokens;
    tc.h_embed_mmap = Lc.h_embed_mmap ? Lc.h_embed_mmap : F.h_embed_mmap;
    tc.h_embed_mmap_f32 = Lc.h_embed_mmap_f32 ? Lc.h_embed_mmap_f32 : F.h_embed_mmap_f32;
    tc.layers = &Lc.layers;
    return tc;
  }
};

GenericEngine::~GenericEngine() {
  delete impl_;
}

GenericEngine* GenericEngine::create(
    WeightArchive&& archive,
    const ModelConfig& mc,
    const SmiddyEngineConfig* cfg,
    char* err_buf,
    size_t err_cap,
    const int32_t* gpu_devices,
    const int32_t* gpu_layer_counts,
    int32_t n_gpus) {
  std::vector<int32_t> devs;
  if (gpu_devices && n_gpus > 0) {
    devs.assign(gpu_devices, gpu_devices + n_gpus);
  } else if (const char* gd = std::getenv("SMIDDY_GPU_DEVICES")) {
    devs = parse_dev_csv(gd);
  }
  if (devs.empty()) {
    int cur_dev = 0;
    cudaGetDevice(&cur_dev);
    devs.push_back(cur_dev);
  }

  std::vector<int32_t> counts;
  if (gpu_layer_counts && n_gpus == static_cast<int32_t>(devs.size()) && devs.size() > 1) {
    counts.assign(gpu_layer_counts, gpu_layer_counts + n_gpus);
  } else if (devs.size() > 1) {
    if (const char* gs = std::getenv("SMIDDY_GPU_SPLIT")) {
      counts = parse_dev_csv(gs);
    }
  }
  const int ng = static_cast<int>(devs.size());
  if (ng == 1) {
    counts = {mc.num_layers};
  } else if (static_cast<int>(counts.size()) != ng) {
    // Auto VRAM-balanced layer split (reserving 1.5 GB on the last GPU for head + drafter).
    counts.assign(ng, 0);
    std::vector<double> weights(ng, 1.0);
    for (int s = 0; s < ng; ++s) {
      size_t fr = 0, tot = 0;
      cudaSetDevice(devs[s]);
      if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
        double eff = static_cast<double>(fr);
        if (s == ng - 1) eff = std::max(eff * 0.5, eff - 1.5e9);
        weights[s] = std::max(eff, 1e9);
      }
    }
    double wsum = 0.0;
    for (double w : weights) wsum += w;
    int assigned = 0;
    for (int s = 0; s < ng; ++s) {
      int c = (s == ng - 1) ? (mc.num_layers - assigned)
                            : std::max(1, static_cast<int>(mc.num_layers * (weights[s] / wsum)));
      counts[s] = c;
      assigned += c;
    }
    // Ensure Gemma4 last stage contains at least 2 layers (last_swa + last_full for MTP assistant).
    if (mc.model_type.find("gemma4") != std::string::npos && counts.back() < 2 && counts.front() > 2) {
      int need = 2 - counts.back();
      counts.front() -= need;
      counts.back() += need;
    }
  }
  int sum_c = 0;
  for (int c : counts) {
    if (c <= 0) {
      set_err(err_buf, err_cap, "GenericEngine: invalid gpu_layer_counts (must be > 0)");
      return nullptr;
    }
    sum_c += c;
  }
  if (sum_c != mc.num_layers) {
    set_err(err_buf, err_cap, "GenericEngine: gpu_layer_counts must sum to num_layers=" + std::to_string(mc.num_layers));
    return nullptr;
  }

  int common_chunk_m = 0;
  if (ng > 1) {
    size_t min_tot = static_cast<size_t>(-1);
    for (int d : devs) {
      size_t fr = 0, tot = 0;
      cudaSetDevice(d);
      if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && tot < min_tot) min_tot = tot;
    }
    if (mc.num_experts > 0 && mc.hidden_size <= 2048) {
      common_chunk_m = (min_tot >= 20ULL * 1024 * 1024 * 1024) ? 2048 : 1024;
    } else if (mc.num_experts == 0 && mc.hidden_size <= 5376) {
      common_chunk_m = (min_tot >= 20ULL * 1024 * 1024 * 1024) ? 512 : RuntimeContext::kDefaultChunkM;
    } else {
      common_chunk_m = RuntimeContext::kDefaultChunkM;
    }
  }

  const char* tp_env = std::getenv("SMIDDY_TP");
  const bool want_tp2 =
      (tp_env && std::string(tp_env) == "1") && ng == 2 &&
      (mc.num_heads % 2) == 0 && (mc.num_kv_heads % 2) == 0 &&
      (mc.num_experts == 0 || (mc.num_experts % 2) == 0) &&
      (mc.linear_num_key_heads == 0 ||
       ((mc.linear_num_key_heads % 2) == 0 && (mc.linear_num_value_heads % 2) == 0)) &&
      (mc.num_experts > 0 || (mc.ffn_dim % 2) == 0);
  if (tp_env && std::string(tp_env) == "1" && ng == 2 && !want_tp2) {
    std::fprintf(stderr, "[smiddy] warn: SMIDDY_TP=1 requested but model dims incompatible; falling back to PP\n");
  }

  auto* I = new Impl();
  I->archive = std::move(archive);
  I->pp_force_bounce =
      (std::getenv("SMIDDY_PP_FORCE_BOUNCE") && std::string(std::getenv("SMIDDY_PP_FORCE_BOUNCE")) == "1");
  I->tp_mode = want_tp2;
  if (want_tp2) {
    for (int r = 0; r < 2; ++r) {
      runtime::StageBuildOptions opt;
      opt.device_id = devs[r];
      opt.li_begin = 0;
      opt.li_end = mc.num_layers;
      opt.is_first_stage = true;
      opt.is_last_stage = (r == 0);
      opt.chunk_m_override = common_chunk_m;
      opt.tp_rank = r;
      opt.tp_size = 2;
      auto st = runtime::build_runtime(I->archive, mc, cfg, opt, err_buf, err_cap);
      if (!st) {
        delete I;
        return nullptr;
      }
      I->stages.push_back(std::move(st));
    }
  } else {
    int li = 0;
    for (int s = 0; s < ng; ++s) {
      runtime::StageBuildOptions opt;
      opt.device_id = devs[s];
      opt.li_begin = li;
      opt.li_end = li + counts[s];
      opt.is_first_stage = (s == 0);
      opt.is_last_stage = (s == ng - 1);
      opt.chunk_m_override = common_chunk_m;
      auto st = runtime::build_runtime(I->archive, mc, cfg, opt, err_buf, err_cap);
      if (!st) {
        delete I;
        return nullptr;
      }
      I->stages.push_back(std::move(st));
      li += counts[s];
    }
  }

  for (const auto& st_ptr : I->stages) {
    auto& S = *st_ptr;
    for (int l = S.li_begin; l < S.li_end; ++l) {
      if (S.layers[l].ple.enabled) {
        S.layers[l].ple.finalize_storage_mode(I->archive);
      }
    }
  }

  {
    std::vector<std::pair<const void*, size_t>> keep_ranges;
    for (const auto& st_ptr : I->stages) {
      const auto& S = *st_ptr;
      if (S.h_embed_mmap) {
        keep_ranges.emplace_back(S.h_embed_mmap, static_cast<size_t>(mc.vocab_size) * mc.hidden_size * 2ULL);
      }
      if (S.h_embed_mmap_f32) {
        keep_ranges.emplace_back(S.h_embed_mmap_f32, static_cast<size_t>(mc.vocab_size) * mc.hidden_size * 4ULL);
      }
      for (int l = S.li_begin; l < S.li_end; ++l) {
        const auto& ple = S.layers[l].ple;
        if (!ple.enabled || ple.streaming) continue;
        for (const auto& sv : ple.shards) {
          size_t esz = sv.is_fp8 ? 1ULL : 2ULL;
          keep_ranges.emplace_back(sv.data, static_cast<size_t>(sv.rows) * ple.head_dim * esz);
        }
      }
    }
    I->archive.advise_dontneed(keep_ranges);
  }

  if (want_tp2) {
    constexpr int kMaxArCtas = 32;
    int ar_ctas = 16;
    if (const char* ae = std::getenv("SMIDDY_TP_AR_CTAS")) {
      int v = std::atoi(ae);
      if (v >= 1 && v <= kMaxArCtas) ar_ctas = v;
    }
    const size_t ar_align = static_cast<size_t>(kMaxArCtas) * 8ULL;
    const size_t raw_ar_elems =
        static_cast<size_t>(std::max(1, I->first().chunk_m)) *
        static_cast<size_t>(mc.hidden_size);
    const size_t ar_elems = ((raw_ar_elems + ar_align - 1ULL) / ar_align) * ar_align;
    const size_t ar_bytes = ar_elems * sizeof(__nv_bfloat16);
    bool p2p01 = false, p2p10 = false;
    if (devs[0] != devs[1] && !I->pp_force_bounce) {
      int c01 = 0, c10 = 0;
      cudaDeviceCanAccessPeer(&c01, devs[0], devs[1]);
      cudaDeviceCanAccessPeer(&c10, devs[1], devs[0]);
      if (c01 && c10) {
        cudaSetDevice(devs[0]);
        cudaError_t e0 = cudaDeviceEnablePeerAccess(devs[1], 0);
        if (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); p2p01 = true; }
        cudaSetDevice(devs[1]);
        cudaError_t e1 = cudaDeviceEnablePeerAccess(devs[0], 0);
        if (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); p2p10 = true; }
      }
    }
    I->tp_p2p = (p2p01 && p2p10);
    // 128B-padded flags in mapped pinned host RAM: 4 banks of kMaxArCtas slots (r0_ready, r1_ready, r0_done, r1_done)
    constexpr size_t kFlagU32s = 4ULL * kMaxArCtas * 32ULL;
    cudaSetDevice(devs[0]);
    if (cudaHostAlloc(&I->tp_h_flags, kFlagU32s * sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
      set_err(err_buf, err_cap, "GenericEngine TP=2: OOM allocating mapped flags");
      delete I;
      return nullptr;
    }
    std::memset(I->tp_h_flags, 0, kFlagU32s * sizeof(uint32_t));
    for (int r = 0; r < 2; ++r) {
      cudaSetDevice(devs[r]);
      if (cudaHostGetDevicePointer(&I->tp_d_flags[r], I->tp_h_flags, 0) != cudaSuccess ||
          cudaMalloc(&I->tp_d_seq[r], kMaxArCtas * sizeof(uint32_t)) != cudaSuccess ||
          cudaMemset(I->tp_d_seq[r], 0, kMaxArCtas * sizeof(uint32_t)) != cudaSuccess) {
        set_err(err_buf, err_cap, "GenericEngine TP=2: OOM allocating flags/seq");
        delete I;
        return nullptr;
      }
    }
    __nv_bfloat16* ar_ptr[2][2] = {};
    if (I->tp_p2p) {
      for (int r = 0; r < 2; ++r) {
        cudaSetDevice(devs[r]);
        for (int s = 0; s < 2; ++s) {
          if (cudaMalloc(&I->tp_dev_buf[r][s], ar_bytes) != cudaSuccess) {
            set_err(err_buf, err_cap, "GenericEngine TP=2: OOM allocating P2P AllReduce buffer");
            delete I;
            return nullptr;
          }
          ar_ptr[r][s] = I->tp_dev_buf[r][s];
        }
      }
    } else {
      for (int r = 0; r < 2; ++r) {
        cudaSetDevice(devs[0]);
        for (int s = 0; s < 2; ++s) {
          if (cudaHostAlloc(&I->tp_host_buf[r][s], ar_bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            set_err(err_buf, err_cap, "GenericEngine TP=2: OOM allocating mapped pinned AllReduce buffer");
            delete I;
            return nullptr;
          }
        }
      }
    }
    for (int r = 0; r < 2; ++r) {
      auto& S = *I->stages[r];
      cudaSetDevice(devs[r]);
      S.tp_ar.max_elems = ar_elems;
      S.tp_ar.n_ctas = ar_ctas;
      S.tp_ar.d_seq = I->tp_d_seq[r];
      S.tp_ar.my_ready_flag = I->tp_d_flags[r] + (r == 0 ? 0 : kMaxArCtas) * 32;
      S.tp_ar.peer_ready_flag = I->tp_d_flags[r] + (r == 0 ? kMaxArCtas : 0) * 32;
      S.tp_ar.my_done_flag = I->tp_d_flags[r] + (r == 0 ? 2 * kMaxArCtas : 3 * kMaxArCtas) * 32;
      S.tp_ar.peer_done_flag = I->tp_d_flags[r] + (r == 0 ? 3 * kMaxArCtas : 2 * kMaxArCtas) * 32;
      for (int s = 0; s < 2; ++s) {
        if (I->tp_p2p) {
          S.tp_ar.my_buf[s] = ar_ptr[r][s];
          S.tp_ar.peer_buf[s] = ar_ptr[1 - r][s];
        } else {
          if (cudaHostGetDevicePointer(&S.tp_ar.my_buf[s], I->tp_host_buf[r][s], 0) != cudaSuccess ||
              cudaHostGetDevicePointer(&S.tp_ar.peer_buf[s], I->tp_host_buf[1 - r][s], 0) != cudaSuccess) {
            set_err(err_buf, err_cap, "GenericEngine TP=2: cudaHostGetDevicePointer failed");
            delete I;
            return nullptr;
          }
        }
      }
    }
    I->tp_worker = std::make_unique<Impl::TpWorker>();
    I->tp_worker->start();
    std::fprintf(stderr, "[smiddy] GenericEngine TP=2 ready: devices=[%d,%d] transport=%s ar_max_elems=%zu ar_ctas=%d\n",
                 devs[0], devs[1], I->tp_p2p ? "p2p" : "pinned_host", ar_elems, ar_ctas);
  } else if (ng > 1) {
    I->p2p_next.assign(ng, false);
    I->p2p_to_last.assign(ng, false);
    I->stage_has_remote_tap.assign(ng, false);
    auto& Lc = I->last();
    for (int s = 0; s < ng; ++s) {
      int sd = devs[s];
      if (s + 1 < ng && sd != devs[s + 1] && !I->pp_force_bounce) {
        int can = 0;
        cudaDeviceCanAccessPeer(&can, devs[s + 1], sd);
        if (can) {
          cudaSetDevice(devs[s + 1]);
          cudaError_t ce = cudaDeviceEnablePeerAccess(sd, 0);
          if (ce == cudaSuccess || ce == cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();
            I->p2p_next[s] = true;
          }
        }
      }
      if (s < ng - 1 && sd != devs.back() && !I->pp_force_bounce) {
        int can = 0;
        cudaDeviceCanAccessPeer(&can, devs.back(), sd);
        if (can) {
          cudaSetDevice(devs.back());
          cudaError_t ce = cudaDeviceEnablePeerAccess(sd, 0);
          if (ce == cudaSuccess || ce == cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();
            I->p2p_to_last[s] = true;
          }
        }
      }
      if (s < ng - 1 && Lc.drafter && Lc.drafter->needs_layer_taps()) {
        for (int l = I->stages[s]->li_begin; l < I->stages[s]->li_end; ++l) {
          int tid = I->stages[s]->hc_active ? l : (l + 1);
          if (Lc.drafter->wants_tap(tid) || (!I->stages[s]->hc_active && l == 0 && Lc.drafter->wants_tap(0))) {
            I->stage_has_remote_tap[s] = true;
            break;
          }
        }
      }
    }
    I->pp_bounce_elems =
        static_cast<size_t>(I->first().chunk_m) * static_cast<size_t>(mc.hidden_size) *
        static_cast<size_t>(I->first().hc_active ? mc.hc_count : 1);
    if (cudaMallocHost(&I->h_pp_bounce, I->pp_bounce_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
      set_err(err_buf, err_cap, "GenericEngine: OOM allocating PP pinned bounce buffer");
      delete I;
      return nullptr;
    }
    std::fprintf(stderr, "[smiddy] GenericEngine multi-GPU PP ready: n_gpus=%d devices=[", ng);
    for (int s = 0; s < ng; ++s) std::fprintf(stderr, "%s%d", s ? "," : "", devs[s]);
    std::fprintf(stderr, "] split=[");
    for (int s = 0; s < ng; ++s) std::fprintf(stderr, "%s%d", s ? "," : "", counts[s]);
    std::fprintf(stderr, "] p2p=[");
    for (int s = 0; s + 1 < ng; ++s) std::fprintf(stderr, "%s%d", s ? "," : "", I->p2p_next[s] ? 1 : 0);
    std::fprintf(stderr, "] force_bounce=%d\n", I->pp_force_bounce ? 1 : 0);
  }
  cudaSetDevice(I->first().device_id);
  if (const char* kr = (std::getenv("SMIDDY_KV_RAM_MB")
                            ? std::getenv("SMIDDY_KV_RAM_MB")
                            : std::getenv("GLIMMER_KV_RAM_MB"))) {
    long long mb = std::atoll(kr);
    I->kv_ram_budget_bytes = (mb > 0) ? (static_cast<size_t>(mb) * 1024ULL * 1024ULL) : 0ULL;
  }

  auto* ge = new GenericEngine();
  ge->impl_ = I;
  return ge;
}

void GenericEngine::set_kv_ram_mb(size_t max_mb) {
  if (!impl_) return;
  impl_->kv_ram_budget_bytes = max_mb * 1024ULL * 1024ULL;
  impl_->evict_kv_ram_to_budget(0);
}

int32_t GenericEngine::generate(
    const int32_t* prompt_ids,
    int32_t n_prompt,
    int32_t max_new_tokens,
    int32_t stop_eos,
    const SmiddySampleParams* sample,
    SmiddyTokenCb on_token,
    void* user_data,
    SmiddyStats* out_stats,
    char* err_buf,
    size_t err_cap) {
  auto* I = impl_;
  if (!I || I->stages.empty() || !prompt_ids || n_prompt <= 0 || max_new_tokens < 0) {
    set_err(err_buf, err_cap, "GenericEngine::generate: invalid arguments");
    return -1;
  }
  auto& F = I->first();
  auto& C = I->last();
  auto t0 = std::chrono::steady_clock::now();
  static std::atomic<uint64_t> s_rng_seq{0};
  const uint64_t rng_seed = (sample && sample->seed != 0)
      ? sample->seed
      : (static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
         ((s_rng_seq.fetch_add(1, std::memory_order_relaxed) + 1ULL) * 0x9e3779b97f4a7c15ULL));
  std::mt19937_64 rng(rng_seed);

  static const bool env_prefix_cache_enabled =
      !(std::getenv("SMIDDY_PREFIX_CACHE") && std::string(std::getenv("SMIDDY_PREFIX_CACHE")) == "0");
  const bool req_no_prefix_cache =
      (sample && (sample->flags & SMIDDY_SAMPLE_NO_PREFIX_CACHE) != 0u);
  const bool prefix_cache_enabled = env_prefix_cache_enabled && !req_no_prefix_cache;
  const bool is_sampling = (sample && sample->temperature > 0.0f);
  const bool do_rep_pen = sample && sample->repetition_penalty > 0.0f &&
                          std::abs(sample->repetition_penalty - 1.0f) > 1e-6f;
  const bool do_pres_pen = sample && std::abs(sample->presence_penalty) > 1e-6f;
  const bool has_penalties = do_rep_pen || do_pres_pen;
  const bool need_host_sample = is_sampling || has_penalties;
  const bool want_spec = (C.drafter && C.drafter->enabled() && max_new_tokens > 1);
  const bool has_stateful = I->has_any_stateful_layers();
  const bool has_swa_ring = I->has_any_swa_ring_layers();
  const size_t bits_words = (static_cast<size_t>(C.mc.vocab_size) + 31ULL) / 32ULL;
  std::vector<uint32_t> rep_seen_bits;
  std::vector<uint32_t> pres_seen_bits;
  auto mark_seen_gen = [&](int32_t tid) {
    if (tid < 0 || tid >= C.mc.vocab_size) return;
    const size_t w = static_cast<size_t>(tid) >> 5;
    const uint32_t m = 1u << (tid & 31);
    if (do_rep_pen) rep_seen_bits[w] |= m;
    if (do_pres_pen) pres_seen_bits[w] |= m;
  };
  if (do_rep_pen) {
    rep_seen_bits.assign(bits_words, 0u);
    const int p_start = std::max(0, n_prompt - 256);
    for (int i = p_start; i < n_prompt; ++i) {
      int32_t t = prompt_ids[i];
      if (t >= 0 && t < C.mc.vocab_size) {
        rep_seen_bits[static_cast<size_t>(t) >> 5] |= (1u << (t & 31));
      }
    }
  }
  if (do_pres_pen) {
    // OpenAI/vLLM semantics: presence_penalty applies to generated tokens only.
    pres_seen_bits.assign(bits_words, 0u);
  }
  static const bool loop_guard_enabled =
      !(std::getenv("SMIDDY_LOOP_GUARD") && std::string(std::getenv("SMIDDY_LOOP_GUARD")) == "0");
  std::vector<int32_t> loop_hist;
  if (loop_guard_enabled) loop_hist.reserve(2048);
  auto check_runaway_loop = [&](int32_t tid) -> bool {
    if (!loop_guard_enabled) return false;
    loop_hist.push_back(tid);
    const size_t n = loop_hist.size();
    if (n < 512 || (n & 31u) != 0u) return false;
    for (size_t p = 1; p <= 64; ++p) {
      const size_t need = std::max<size_t>(512, p * 32);
      if (n < need + p) continue;
      bool match = true;
      for (size_t k = 0; k < need; ++k) {
        if (loop_hist[n - 1 - k] != loop_hist[n - 1 - k - p]) {
          match = false;
          break;
        }
      }
      if (match) {
        std::fprintf(stderr, "[smiddy] warn: runaway repetition loop guard triggered (period=%zu, run>=%zu tokens)\n", p, need);
        return true;
      }
    }
    if (n > 8192) {
      loop_hist.erase(loop_hist.begin(), loop_hist.begin() + 4096);
    }
    return false;
  };

  for (auto& S : I->stages) {
    if (!S->has_stateful_layers) continue;
    cudaSetDevice(S->device_id);
    I->wait_pending_commit(*S, /*host_sync=*/true);
  }

  int gpu_reused = 0;
  bool gpu_used_snap = false;
  if (prefix_cache_enabled && n_prompt > 1) {
    int max_lcp = std::min(static_cast<int>(I->cached_tokens.size()), n_prompt - 1);
    int lcp = 0;
    while (lcp < max_lcp && I->cached_tokens[lcp] == prompt_ids[lcp]) ++lcp;
    int fast_lcp = (want_spec && !has_stateful) ? C.drafter->max_reusable_prefix(lcp) : lcp;
    bool fast_ok = (fast_lcp > 0) &&
        (!has_stateful || fast_lcp == static_cast<int>(I->cached_tokens.size())) &&
        I->swa_ring_ok(fast_lcp) &&
        (!want_spec || C.drafter->can_reuse_prefix(fast_lcp));
    if (fast_ok) {
      gpu_reused = fast_lcp;
    } else if (I->cached_prompt_len > 0 &&
               static_cast<int>(I->snap_tokens.size()) == I->cached_prompt_len) {
      int snap_max = std::min(I->cached_prompt_len, n_prompt - 1);
      int snap_lcp = 0;
      while (snap_lcp < snap_max && I->snap_tokens[snap_lcp] == prompt_ids[snap_lcp]) ++snap_lcp;
      bool snap_ok = has_stateful
          ? (snap_lcp == I->cached_prompt_len)
          : (snap_lcp > 0 &&
             I->swa_ring_ok_for(snap_lcp, I->cached_prompt_len) &&
             (!want_spec || !C.drafter->has_ring_layers() || snap_lcp == I->cached_prompt_len));
      if (snap_ok) {
        gpu_reused = snap_lcp;
        gpu_used_snap = true;
      }
    }
  }

  // Check multi-session host-RAM LRU KV prefix cache for a significantly longer match.
  int best_slot_idx = -1;
  int best_slot_reused = 0;
  bool best_slot_use_snap = false;
  if (prefix_cache_enabled && n_prompt > 1 && I->kv_ram_budget_bytes > 0 && !I->kv_ram_slots.empty()) {
    for (size_t si = 0; si < I->kv_ram_slots.size(); ++si) {
      const auto& sl = I->kv_ram_slots[si];
      int cand_reused = 0;
      bool cand_snap = false;
      int smax = std::min(static_cast<int>(sl.tokens.size()), n_prompt - 1);
      int slcp = 0;
      while (slcp < smax && sl.tokens[slcp] == prompt_ids[slcp]) ++slcp;
      int fast_slcp = (want_spec && !has_stateful && C.drafter->has_host_kv())
          ? std::min(slcp, sl.drafter_cached_len)
          : slcp;
      bool sfast_ok = (fast_slcp > 0) &&
          (!has_stateful || fast_slcp == static_cast<int>(sl.tokens.size())) &&
          I->swa_ring_ok_for(fast_slcp, sl.dirty_len) &&
          (!want_spec || C.drafter->can_reuse_host_slot(fast_slcp, sl.drafter_cached_len, sl.drafter_dirty_len));
      if (sfast_ok) {
        cand_reused = fast_slcp;
      } else if (sl.snap_prompt_len > 0 &&
                 static_cast<int>(sl.snap_tokens.size()) == sl.snap_prompt_len) {
        int s2max = std::min(sl.snap_prompt_len, n_prompt - 1);
        int s2lcp = 0;
        while (s2lcp < s2max && sl.snap_tokens[s2lcp] == prompt_ids[s2lcp]) ++s2lcp;
        bool s2_ok = has_stateful
            ? (s2lcp == sl.snap_prompt_len)
            : (s2lcp > 0 &&
               I->swa_ring_ok_for(s2lcp, sl.snap_prompt_len) &&
               (!want_spec || !C.drafter->has_ring_layers() || s2lcp == sl.snap_prompt_len));
        if (s2_ok && (!want_spec || !C.drafter->has_host_kv() || sl.drafter_cached_len >= s2lcp)) {
          cand_reused = s2lcp;
          cand_snap = true;
        }
      }
      if (cand_reused > best_slot_reused) {
        best_slot_reused = cand_reused;
        best_slot_idx = static_cast<int>(si);
        best_slot_use_snap = cand_snap;
      }
    }
  }

  int reused = 0;
  const bool pick_ram_slot =
      (best_slot_idx >= 0) &&
      ((gpu_reused == 0 && best_slot_reused >= 256) || (best_slot_reused > gpu_reused + 256));
  if (pick_ram_slot) {
    // Move slot out first so saving the outgoing GPU thread cannot invalidate its buffer.
    GenericEngine::Impl::KvHostSlot incoming = std::move(I->kv_ram_slots[best_slot_idx]);
    I->kv_ram_used_bytes -= incoming.total_bytes;
    I->kv_ram_slots.erase(I->kv_ram_slots.begin() + best_slot_idx);
    I->save_gpu_kv_to_ram();
    if (I->restore_ram_kv_to_gpu(incoming, best_slot_use_snap)) {
      reused = best_slot_reused;
    } else {
      I->clear_prefix_cache();
      reused = 0;
    }
  } else {
    // Save outgoing thread whenever switching away discards >256 prompt tokens
    // (skip snapshot on same-thread next turns that only strip prior <thought> output).
    if (prefix_cache_enabled && I->last_prompt_len > gpu_reused + 256) {
      I->save_gpu_kv_to_ram();
    }
    if (gpu_reused > 0) {
      if (gpu_used_snap) {
        cudaSetDevice(C.device_id);
        bool draft_ok = !want_spec || C.drafter->restore_prefix_snapshot(I->cached_prompt_len, C.stream);
        bool stage_ok = (!has_stateful && !has_swa_ring) ? true : I->restore_stage_checkpoints();
        if (draft_ok && stage_ok) {
          reused = gpu_reused;
          I->cached_dirty_len = std::max(reused, I->cached_prompt_len);
        }
      } else {
        reused = gpu_reused;
      }
    }
  }
  if (reused == 0) {
    I->clear_prefix_cache();
    for (auto& S : I->stages) {
      if (!S->has_stateful_layers) continue;
      cudaSetDevice(S->device_id);
      for (int li = S->li_begin; li < S->li_end; ++li) {
        S->layers[li].ple.reset_state(S->stream);
        S->layers[li].seq_mixer.reset_state(S->stream);
      }
    }
  }
  if (runtime::subop_prof().enabled_step()) runtime::subop_prof().reset_step_accum();
  if (want_spec) {
    cudaSetDevice(C.device_id);
    C.drafter->on_generate_begin(n_prompt, reused, C.stream);
  }
  int pos = reused;
  while (pos < n_prompt) {
    int ch = std::min(F.chunk_m, n_prompt - pos);
    bool is_last_chunk = (pos + ch == n_prompt);
    cudaError_t ce = I->forward_chunk(prompt_ids + pos, ch, pos, is_last_chunk, /*greedy_fast=*/!need_host_sample);
    if (ce == cudaSuccess && want_spec) {
      cudaSetDevice(C.device_id);
      ce = C.drafter->on_prefill_chunk_done(ch, pos, C.stream);
    }
    if (ce != cudaSuccess) {
      I->clear_prefix_cache();
      set_err(err_buf, err_cap, std::string("GenericEngine prefill error: ") + cudaGetErrorString(ce));
      cudaSetDevice(F.device_id);
      return -1;
    }
    pos += ch;
  }
  if (prefix_cache_enabled) {
    I->cached_tokens.assign(prompt_ids, prompt_ids + n_prompt);
    I->cached_dirty_len = std::max(I->cached_dirty_len, n_prompt);
    I->last_prompt_len = n_prompt;
    const bool want_draft_ring_snap = want_spec && C.drafter->has_ring_layers();
    if (n_prompt >= 64 && (has_stateful || has_swa_ring || want_draft_ring_snap)) {
      bool stage_saved = (!has_stateful && !has_swa_ring) ? true : I->save_stage_checkpoints();
      if (stage_saved) {
        bool draft_saved = true;
        if (want_spec) {
          cudaSetDevice(C.device_id);
          draft_saved = C.drafter->save_prefix_snapshot(n_prompt, C.stream);
        }
        if (draft_saved) {
          I->snap_tokens.assign(prompt_ids, prompt_ids + n_prompt);
          I->cached_prompt_len = n_prompt;
        }
      }
    }
  }
  cudaSetDevice(C.device_id);
  cudaStreamSynchronize(C.stream);
  if (const char* cal_env = std::getenv("SMIDDY_CALIBRATE_KV_MU"); cal_env && cal_env[0] != '\0') {
    const int n_total_layers = C.mc.num_layers;
    std::vector<uint32_t> rec_kh(n_total_layers, 0), rec_hd(n_total_layers, 0), rec_cnt(n_total_layers, 0);
    std::vector<std::vector<float>> rec_mu(n_total_layers);
    double sum_norm = 0.0;
    int n_cal_layers = 0;
    for (auto& S : I->stages) {
      cudaSetDevice(S->device_id);
      cudaStreamSynchronize(S->stream);
      for (int li = S->li_begin; li < S->li_end; ++li) {
        auto& L = S->layers[li];
        if (L.seq_mixer.kind != runtime::SequenceMixer::Kind::Attention) continue;
        auto& kv = L.seq_mixer.attn.kv;
        if (!kv.k_mu_accum || kv.k_mu_accum_tokens == 0) continue;
        const size_t n_el = static_cast<size_t>(kv.kv_heads) * static_cast<size_t>(kv.head_dim);
        std::vector<float> h(n_el, 0.0f);
        if (cudaMemcpy(h.data(), kv.k_mu_accum, n_el * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
          const float inv_n = 1.0f / static_cast<float>(kv.k_mu_accum_tokens);
          double sq = 0.0;
          for (float& x : h) {
            x *= inv_n;
            sq += static_cast<double>(x) * static_cast<double>(x);
          }
          rec_kh[li] = static_cast<uint32_t>(kv.kv_heads);
          rec_hd[li] = static_cast<uint32_t>(kv.head_dim);
          rec_cnt[li] = static_cast<uint32_t>(std::min<uint64_t>(kv.k_mu_accum_tokens, 0xFFFFFFFFULL));
          rec_mu[li] = std::move(h);
          sum_norm += std::sqrt(sq / std::max(1, kv.kv_heads));
          ++n_cal_layers;
        }
      }
    }
    cudaSetDevice(C.device_id);
    if (n_cal_layers > 0) {
      std::string tmp_path = std::string(cal_env) + ".tmp";
      if (std::FILE* fp = std::fopen(tmp_path.c_str(), "wb")) {
        uint32_t hdr[4] = {0x554D564Bu, 1u, static_cast<uint32_t>(n_total_layers), 0u};
        std::fwrite(hdr, sizeof(uint32_t), 4, fp);
        for (int li = 0; li < n_total_layers; ++li) {
          uint32_t rec[4] = {static_cast<uint32_t>(li), rec_kh[li], rec_hd[li], rec_cnt[li]};
          std::fwrite(rec, sizeof(uint32_t), 4, fp);
          if (!rec_mu[li].empty()) {
            std::fwrite(rec_mu[li].data(), sizeof(float), rec_mu[li].size(), fp);
          }
        }
        std::fclose(fp);
        std::rename(tmp_path.c_str(), cal_env);
        std::fprintf(stderr,
                     "[smiddy] wrote RoPE pre-key mean sidecar: %s (%d layers, tokens=%u, avg_head_mu_l2=%.3f)\n",
                     cal_env, n_cal_layers, rec_cnt[0] ? rec_cnt[0] : (n_cal_layers ? rec_cnt[I->first().li_begin] : 0u),
                     sum_norm / static_cast<double>(n_cal_layers));
      }
    }
  }
  auto t1 = std::chrono::steady_clock::now();

  int generated = 0;
  int hit_eos = 0;
  int draft_steps = 0;
  int total_accepted = 0;
  double draft_ms_sum = 0.0;
  double target_ms_sum = 0.0;
  int32_t next_tok = 0;
  if (max_new_tokens > 0) {
    cudaError_t ce = I->pick_next_token(
        sample, rng, &next_tok,
        do_rep_pen ? &rep_seen_bits : nullptr,
        do_pres_pen ? &pres_seen_bits : nullptr);
    if (ce != cudaSuccess) {
      set_err(err_buf, err_cap, std::string("GenericEngine sampling error: ") + cudaGetErrorString(ce));
      cudaSetDevice(F.device_id);
      return -1;
    }
    mark_seen_gen(next_tok);
  }

  const bool use_spec = (C.drafter && C.drafter->enabled() && pos >= 1 && max_new_tokens > 1);
  if (use_spec) {
    cudaSetDevice(C.device_id);
    cudaError_t ce = C.drafter->seed_hidden(C.h, C.mc.hidden_size, C.stream);
    if (ce != cudaSuccess) {
      set_err(err_buf, err_cap, std::string("GenericEngine assistant init error: ") + cudaGetErrorString(ce));
      cudaSetDevice(F.device_id);
      return -1;
    }
    if (on_token && on_token(next_tok, user_data) != 0) {
      generated = 1;
      hit_eos = 1;
    } else {
      generated = 1;
      if (stop_eos && C.mc.is_eos(next_tok)) hit_eos = 1;
    }
    int32_t draft_toks[RuntimeContext::kMaxVerifyM];
    int32_t v_toks[RuntimeContext::kMaxVerifyM];
    int32_t v_preds[RuntimeContext::kMaxVerifyM];
    TargetDraftContext tctx = I->make_draft_context();
    static const bool sam_enabled =
        (std::getenv("SMIDDY_SAM") && std::string(std::getenv("SMIDDY_SAM")) == "1");
    GenericSam sam;
    int last_sam_mlen = 0;
    int last_sam_ep = -1;
    static const bool adaptive_k_env =
        (std::getenv("SMIDDY_ADAPTIVE_K") && std::string(std::getenv("SMIDDY_ADAPTIVE_K")) == "1");
    static const bool fixed_draft_k_env =
        (std::getenv("SMIDDY_DRAFT_K") != nullptr && std::getenv("SMIDDY_DRAFT_K")[0] != '\0');
    float acc_ema = 5.5f;
    bool cur_high_k = true;
    if (sam_enabled) {
      const int sam_keep = std::min(n_prompt, 131072);
      const int sam_skip = n_prompt - sam_keep;
      sam.reset(static_cast<size_t>(sam_keep) + std::max(0, max_new_tokens));
      for (int i = sam_skip; i < n_prompt; ++i) sam.extend(prompt_ids[i]);
      sam.extend(next_tok, &last_sam_mlen, &last_sam_ep);
    }
    while (!hit_eos && generated < max_new_tokens && pos < C.cfg.max_ctx - 1) {
      int max_sam_k = std::min({RuntimeContext::kMaxVerifyM - 1, max_new_tokens - generated - 1, C.cfg.max_ctx - 1 - pos});
      int base_k = C.drafter->draft_k();
      if (adaptive_k_env && !fixed_draft_k_env && base_k >= 7) {
        if (cur_high_k && acc_ema < 3.5f) {
          cur_high_k = false;
        } else if (!cur_high_k && acc_ema >= 3.8f) {
          cur_high_k = true;
        }
        base_k = cur_high_k ? base_k : std::min(5, base_k);
      }
      int k_step = std::min(base_k, max_sam_k);
      if (k_step <= 0) {
        ce = need_host_sample
            ? I->forward_chunk(&next_tok, 1, pos, true, /*greedy_fast=*/false)
            : I->forward_decode_fast(next_tok, pos);
        if (ce == cudaSuccess) {
          if (prefix_cache_enabled) {
            I->cached_tokens.push_back(next_tok);
            I->cached_dirty_len = std::max(I->cached_dirty_len, pos + 1);
            cudaSetDevice(C.device_id);
            ce = C.drafter->on_verify_commit(1, pos, C.h, C.mc.hidden_size, C.stream);
          }
          if (ce == cudaSuccess) {
            ce = I->pick_next_token(
                sample, rng, &next_tok,
                do_rep_pen ? &rep_seen_bits : nullptr,
                do_pres_pen ? &pres_seen_bits : nullptr);
          }
        }
        if (ce != cudaSuccess) {
          I->clear_prefix_cache();
          set_err(err_buf, err_cap, std::string("GenericEngine decode error: ") + cudaGetErrorString(ce));
          cudaSetDevice(F.device_id);
          return -1;
        }
        mark_seen_gen(next_tok);
        if (on_token && on_token(next_tok, user_data) != 0) break;
        ++generated;
        ++pos;
        if (stop_eos && C.mc.is_eos(next_tok)) hit_eos = 1;
        break;
      }
      cudaSetDevice(C.device_id);
      bool used_sam = false;
      if (sam_enabled && (last_sam_mlen >= 6 && max_sam_k >= 4)) {
        int sam_n = sam.propose(draft_toks, max_sam_k, last_sam_mlen, last_sam_ep);
        if (sam_n >= 4) {
          k_step = sam_n;
          used_sam = true;
        }
      }
      auto td0 = std::chrono::steady_clock::now();
      if (!used_sam) {
        ce = C.drafter->draft_tokens(tctx, next_tok, pos, k_step, draft_toks);
      }
      auto td1 = std::chrono::steady_clock::now();
      if (ce != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("GenericEngine assistant draft error: ") + cudaGetErrorString(ce));
        cudaSetDevice(F.device_id);
        return -1;
      }
      v_toks[0] = next_tok;
      for (int i = 0; i < k_step; ++i) v_toks[1 + i] = draft_toks[i];
      const int M = 1 + k_step;
      auto tt0 = std::chrono::steady_clock::now();
      ce = I->forward_verify_batch(v_toks, M, pos, v_preds);
      auto tt1 = std::chrono::steady_clock::now();
      if (prefix_cache_enabled) {
        I->cached_dirty_len = std::max(I->cached_dirty_len, pos + M);
      }
      if (ce != cudaSuccess) {
        I->clear_prefix_cache();
        set_err(err_buf, err_cap, std::string("GenericEngine verify error: ") + cudaGetErrorString(ce));
        cudaSetDevice(F.device_id);
        return -1;
      }
      draft_ms_sum += std::chrono::duration<double, std::milli>(td1 - td0).count();
      target_ms_sum += std::chrono::duration<double, std::milli>(tt1 - tt0).count();
      ++draft_steps;

      int n_acc = 0;
      if (need_host_sample) {
        ce = I->sample_verify_batch_gpu_top64(
            M, k_step, draft_toks, *sample, rng,
            do_rep_pen ? &rep_seen_bits : nullptr,
            do_pres_pen ? &pres_seen_bits : nullptr,
            v_preds, &n_acc);
        if (ce != cudaSuccess) {
          I->clear_prefix_cache();
          set_err(err_buf, err_cap, std::string("GenericEngine verify sample error: ") + cudaGetErrorString(ce));
          cudaSetDevice(F.device_id);
          return -1;
        }
      } else {
        while (n_acc < k_step && v_preds[n_acc] == draft_toks[n_acc]) ++n_acc;
      }
      total_accepted += (n_acc + 1);
      if (!used_sam) {
        acc_ema = 0.80f * acc_ema + 0.20f * static_cast<float>(n_acc + 1);
      }

      // Emit tokens first to compute exact `n_commit` without overshooting past EOS/stop/max_new_tokens
      // (prevents stateful GDN/PLE prefix-cache rollback on Turn N+1).
      bool stopped = false;
      int n_commit = n_acc + 1;
      for (int i = 0; i < n_acc; ++i) {
        mark_seen_gen(draft_toks[i]);
        if (on_token && on_token(draft_toks[i], user_data) != 0) {
          n_commit = i + 1;
          stopped = true;
          break;
        }
        ++generated;
        if (stop_eos && C.mc.is_eos(draft_toks[i])) {
          hit_eos = 1;
          n_commit = i + 2;
          stopped = true;
          break;
        }
        if (generated >= max_new_tokens || check_runaway_loop(draft_toks[i])) {
          if (generated < max_new_tokens) hit_eos = 1;
          n_commit = i + 2;
          stopped = true;
          break;
        }
      }
      if (!stopped) {
        int32_t bonus = v_preds[n_acc];
        mark_seen_gen(bonus);
        if (on_token && on_token(bonus, user_data) != 0) {
          stopped = true;
        } else {
          ++generated;
          if (stop_eos && C.mc.is_eos(bonus)) {
            hit_eos = 1;
            stopped = true;
          } else if (check_runaway_loop(bonus)) {
            hit_eos = 1;
            stopped = true;
          }
        }
        next_tok = bonus;
      }
      if (n_commit > n_acc + 1) n_commit = n_acc + 1;

      const int commit_start = pos;
      auto tc0 = std::chrono::steady_clock::now();
      ce = I->commit_spec_state(n_commit, commit_start);
      auto tc1 = std::chrono::steady_clock::now();
      if (runtime::subop_prof().enabled_step()) {
        auto& sp_s = runtime::subop_prof();
        sp_s.step_cnt += 1;
        sp_s.step_draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
        sp_s.step_verify_total_ms += std::chrono::duration<double, std::milli>(tt1 - tt0).count();
        sp_s.step_commit_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
      }
      if (ce != cudaSuccess) {
        I->clear_prefix_cache();
        set_err(err_buf, err_cap, std::string("GenericEngine state commit error: ") + cudaGetErrorString(ce));
        cudaSetDevice(F.device_id);
        return -1;
      }
      if (prefix_cache_enabled) {
        for (int i = 0; i < n_commit; ++i) I->cached_tokens.push_back(v_toks[i]);
      }
      pos += n_commit;
      if (prefix_cache_enabled) {
        cudaSetDevice(C.device_id);
        ce = C.drafter->on_verify_commit(
            n_commit, commit_start,
            C.h + static_cast<size_t>(n_commit - 1) * C.mc.hidden_size, C.mc.hidden_size, C.stream);
        if (ce != cudaSuccess) {
          I->clear_prefix_cache();
          set_err(err_buf, err_cap, std::string("GenericEngine hidden copy error: ") + cudaGetErrorString(ce));
          cudaSetDevice(F.device_id);
          return -1;
        }
      }
      if (stopped) break;
      if (sam_enabled) {
        for (int i = 0; i < n_acc; ++i) sam.extend(draft_toks[i]);
        sam.extend(next_tok, &last_sam_mlen, &last_sam_ep);
      }
      if (!prefix_cache_enabled) {
        cudaSetDevice(C.device_id);
        ce = C.drafter->on_verify_commit(
            n_commit, commit_start,
            C.h + static_cast<size_t>(n_commit - 1) * C.mc.hidden_size, C.mc.hidden_size, C.stream);
        if (ce != cudaSuccess) {
          set_err(err_buf, err_cap, std::string("GenericEngine hidden copy error: ") + cudaGetErrorString(ce));
          cudaSetDevice(F.device_id);
          return -1;
        }
      }
    }
  } else {
    while (generated < max_new_tokens && pos < C.cfg.max_ctx) {
      if (on_token && on_token(next_tok, user_data) != 0) break;
      ++generated;
      if (stop_eos && C.mc.is_eos(next_tok)) {
        hit_eos = 1;
        break;
      }
      if (check_runaway_loop(next_tok)) {
        hit_eos = 1;
        break;
      }
      if (generated >= max_new_tokens) break;
      cudaError_t ce = need_host_sample
          ? I->forward_chunk(&next_tok, 1, pos, true, /*greedy_fast=*/false)
          : I->forward_decode_fast(next_tok, pos);
      if (ce == cudaSuccess) {
        if (prefix_cache_enabled) {
          I->cached_tokens.push_back(next_tok);
          I->cached_dirty_len = std::max(I->cached_dirty_len, pos + 1);
        }
        ce = I->pick_next_token(
            sample, rng, &next_tok,
            do_rep_pen ? &rep_seen_bits : nullptr,
            do_pres_pen ? &pres_seen_bits : nullptr);
        if (ce == cudaSuccess) mark_seen_gen(next_tok);
      }
      if (ce != cudaSuccess) {
        I->clear_prefix_cache();
        set_err(err_buf, err_cap, std::string("GenericEngine decode error: ") + cudaGetErrorString(ce));
        cudaSetDevice(F.device_id);
        return -1;
      }
      ++pos;
    }
  }
  cudaSetDevice(F.device_id);
  auto t2 = std::chrono::steady_clock::now();
  if (runtime::subop_prof().enabled_step()) {
    runtime::subop_prof().print_step_accum(n_prompt);
  }
  if (out_stats) {
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->prompt_tokens = n_prompt;
    out_stats->reused_prompt_tokens = reused;
    out_stats->generated_tokens = generated;
    out_stats->draft_steps = draft_steps;
    out_stats->hit_eos = hit_eos;
    out_stats->prefill_s = std::chrono::duration<double>(t1 - t0).count();
    out_stats->decode_s = std::chrono::duration<double>(t2 - t1).count();
    if (draft_steps > 0) {
      out_stats->avg_accept = static_cast<double>(total_accepted) / static_cast<double>(draft_steps);
      out_stats->avg_draft_ms = draft_ms_sum / static_cast<double>(draft_steps);
      out_stats->avg_target_ms = target_ms_sum / static_cast<double>(draft_steps);
    }
  }
  return 0;
}

}  // namespace smiddy
