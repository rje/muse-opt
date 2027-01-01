#pragma once

#include "runtime/drafters.h"
#include "runtime/ffn.h"
#include "runtime/hyper_conn.h"
#include "runtime/mixers.h"
#include "runtime/ple.h"
#include "runtime/types.h"

#include "smiddy/cpu_nvfp4.h"
#include "smiddy/generic_ops.h"
#include "smiddy/smiddy_engine_c.h"

#include <cuda_fp8.h>

#include <memory>
#include <vector>

namespace smiddy::runtime {

struct CompiledLayer {
  LayerNorms norms;
  PleNgramModule ple;
  GatedResidual attn_hc;
  GatedResidual mlp_hc;
  SequenceMixer seq_mixer;
  ChannelMixer ffn;

  void free_all() {
    norms.free_all();
    ple.free_all();
    attn_hc.free_all();
    mlp_hc.free_all();
    seq_mixer.free_all();
    ffn.free_all();
  }
};

struct RuntimeContext {
  static constexpr int kDefaultChunkM = 256;
  static constexpr int kMoeGroupedSubM = 256;
  static constexpr int kMaxVerifyM = 9;
  static constexpr int kMissLogCap = 256;
  static constexpr int kQsaBatch = 64;
  int qsa_batch = kQsaBatch;
  int chunk_m = kDefaultChunkM;
  int device_id = 0;
  int li_begin = 0;
  int li_end = 0;
  bool is_first_stage = true;
  bool is_last_stage = true;
  int tp_rank = 0;
  int tp_size = 1;
  cuda::Tp2AllReduceDesc tp_ar{};
  cudaEvent_t pp_done_ev = nullptr;
  __nv_bfloat16* tap_recv_buf = nullptr;

  ModelConfig mc;
  SmiddyEngineConfig cfg{};
  cudaStream_t stream = nullptr;

  bool use_geglu = false;
  bool use_i8_kv = false;
  int kv_mode = 0;  // 0=bf16, 1=i8, 2=q4
  bool dense_async_dma = false;
  bool cpu_offload_gemv = false;
  bool cpu_offload_moe = false;
  bool use_tied_i8_lm_head = false;
  bool use_tied_nvfp4_lm_head = false;
  bool in_graph_capture = false;
  bool in_spec_verify = false;

  std::unique_ptr<cpu::CpuThreadPool> cpu_pool;
  uint16_t* h_cpu_in = nullptr;
  uint16_t* h_cpu_out = nullptr;
  std::vector<float> cpu_x_f32;
  std::vector<float> cpu_mid_f32;
  std::vector<float> cpu_y_f32;
  std::vector<cpu::MoeCpuExpertDesc> cpu_moe_descs;

  __nv_bfloat16* embed_tokens = nullptr;
  const __nv_bfloat16* h_embed_mmap = nullptr;
  const float* h_embed_mmap_f32 = nullptr;
  __nv_bfloat16* h_embed_pin = nullptr;
  int8_t* lm_head_i8 = nullptr;
  float* lm_head_i8_scale = nullptr;
  LinearProj lm_head_proj;
  bool has_untied_head = false;
  __nv_bfloat16* final_norm = nullptr;
  bool hc_active = false;
  bool has_stateful_layers = false;
  GatedResidual final_hc;

  std::vector<CompiledLayer> layers;
  std::unique_ptr<IDrafter> drafter;

  // Persistent M=1 greedy decode CUDA graph state (dense + QSA sparse variants).
  cudaGraphExec_t decode_graph = nullptr;
  cudaGraphExec_t decode_graph_sparse = nullptr;
  cudaGraphExec_t res_prefix_graph = nullptr;
  cudaGraphExec_t res_prefix_graph_sparse = nullptr;
  cudaGraphExec_t verify_graph[kMaxVerifyM + 1] = {};
  cudaGraphExec_t verify_graph_sparse[kMaxVerifyM + 1] = {};
  cudaGraphExec_t verify_prefix_graph[kMaxVerifyM + 1] = {};
  cudaGraphExec_t verify_prefix_graph_sparse[kMaxVerifyM + 1] = {};
  cudaGraphExec_t commit_graph[kMaxVerifyM + 1] = {};
  std::vector<cudaGraphExec_t> layer_pre_moe_graph[kMaxVerifyM + 1];
  std::vector<cudaGraphExec_t> layer_pre_moe_graph_sparse[kMaxVerifyM + 1];
  int layer_graph_seen[2][kMaxVerifyM + 1] = {};
  bool verify_warmed_up[kMaxVerifyM + 1] = {};
  int qsa_budget = 0;
  int moe_max_sub_rows = 4096;
  int first_offload_layer = 0;
  bool use_full_decode_graph = false;
  bool use_prefix_decode_graph = false;
  bool use_verify_graph = true;
  bool use_layer_pre_moe_graph = false;
  bool use_gpu_moe_graph = false;
  bool in_gpu_moe_verify = false;
  bool d_exp_to_slot_dirty = false;
  bool lru_promote_pending = false;
  bool decode_warmed_up = false;
  int32_t* h_decode_meta_pin = nullptr;  // [tok_id, pos]
  int32_t* h_verify_pos_pin = nullptr;   // [start_pos]
  int32_t* d_verify_pos = nullptr;       // [start_pos]
  // Dedicated non-blocking stream for async commit_spec_state overlapped with DFlash2 drafting.
  cudaStream_t aux_stream = nullptr;
  cudaEvent_t commit_start_ev = nullptr;
  cudaEvent_t commit_done_ev = nullptr;
  bool commit_pending = false;
  int32_t* h_commit_pos_pin = nullptr;
  int32_t* d_commit_pos = nullptr;

  // Reusable device staging buffers for offloaded projections (d_stage_b/s alias slot 0).
  bool is_sm120 = false;
  bool is_sm89 = false;
  bool use_w4a4 = false;
  bool use_w4a8 = false;
  uint8_t* w4a4_a_fp4 = nullptr;
  uint8_t* w4a4_a_sc = nullptr;
  size_t w4a4_a_cap_elems = 0;
  uint8_t* w4a4_mid_fp4 = nullptr;
  uint8_t* w4a4_mid_sc = nullptr;
  size_t w4a4_mid_cap_elems = 0;
  __nv_fp8_e4m3* w4a8_a_fp8 = nullptr;
  float* w4a8_a_sc = nullptr;
  size_t w4a8_a_cap_elems = 0;
  __nv_fp8_e4m3* w4a8_mid_fp8 = nullptr;
  float* w4a8_mid_sc = nullptr;
  size_t w4a8_mid_cap_elems = 0;
  size_t w4a8_mid_sc_cap = 0;
  uint8_t* d_stage_b = nullptr;
  uint8_t* d_stage_s = nullptr;
  uint8_t* d_lin_b[2] = {nullptr, nullptr};
  uint8_t* d_lin_s[2] = {nullptr, nullptr};
  __nv_bfloat16* d_stage_bf16 = nullptr;

  // Double-buffered async DMA stream & staging slots for offloaded NVFP4 MoE experts.
  cudaStream_t dma_stream = nullptr;
  cudaEvent_t dma_ready_ev[2] = {nullptr, nullptr};
  cudaEvent_t dma_done_ev[2] = {nullptr, nullptr};
  uint8_t* d_exp_packed[2] = {nullptr, nullptr};
  uint8_t* d_exp_b[2][3] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
  uint8_t* d_exp_s[2][3] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};

  // Hot-Expert LRU GPU cache for offloaded fused NVFP4 MoE layers.
  bool expert_pool_mode = false;
  bool prefill_pf_active = false;
  int prefill_pf_layer = -1;
  int prefill_pf_slot = -1;
  std::vector<int32_t> prefill_pf_eids;
  std::vector<int32_t> prefill_pf_eid_to_pos;
  uint8_t* d_exp_cache = nullptr;
  size_t exp_cache_stride = 0;
  int exp_cache_slots = 0;
  int lru_cap = 0;             // persistent LRU slots [0, lru_cap)
  int prefill_slab_slots = 0;  // ping-pong cold-expert staging [lru_cap, exp_cache_slots)
  std::vector<int32_t> exp_to_slot;
  std::vector<int32_t> slot_layer;
  std::vector<int32_t> slot_exp;
  std::vector<uint64_t> slot_last_use;
  std::vector<int32_t> lru_prev;
  std::vector<int32_t> lru_next;
  int32_t lru_head = -1;       // MRU
  int32_t lru_tail = -1;       // LRU
  std::vector<int32_t> lru_use_slot;
  std::vector<uint8_t> lru_need_dma;
  std::vector<uint8_t> lru_slot_pin;
  uint64_t lru_clock = 0;
  uint64_t lru_hits = 0;
  uint64_t lru_misses = 0;
  cudaEvent_t cache_evict_ev = nullptr;
  cudaEvent_t router_done_ev = nullptr;
  cudaEvent_t shared_done_ev = nullptr;
  cudaEvent_t lru_promote_ev = nullptr;
  int32_t* d_exp_to_slot = nullptr;
  int32_t* h_exp_to_slot_pin = nullptr;
  int32_t* d_moe_n_tiles = nullptr;
  int32_t* d_miss_log = nullptr;
  int32_t* d_miss_log_cnt = nullptr;
  int32_t* h_miss_log_pin = nullptr;
  int32_t* h_miss_log_cnt_pin = nullptr;
  std::vector<cudaEvent_t> exp_dma_ev;

  // Pre-allocated Warm Pool Prefill CPU scratch (zero heap allocs per layer).
  struct WpResAssign { int32_t cs; int32_t e; int32_t m; float w; };
  struct WpColdAssign { int32_t e; int32_t m; float w; };
  std::vector<int32_t> wp_exp_slot_map;
  std::vector<int32_t> wp_exp_pf_pos;
  std::vector<int32_t> wp_exp_cnt;
  std::vector<int32_t> wp_exp_off;
  std::vector<int32_t> wp_bucket_head;
  std::vector<int32_t> wp_bucket_next;
  std::vector<int32_t> wp_touched_m;
  std::vector<WpResAssign> wp_res_a;
  std::vector<WpColdAssign> wp_pf_a;
  std::vector<WpColdAssign> wp_cold_a;

  void lru_init(int cap) {
    lru_cap = cap;
    lru_prev.assign(cap, -1);
    lru_next.assign(cap, -1);
    if (cap <= 0) {
      lru_head = -1;
      lru_tail = -1;
      return;
    }
    lru_head = 0;
    lru_tail = cap - 1;
    for (int i = 0; i < cap; ++i) {
      lru_prev[i] = (i > 0) ? (i - 1) : -1;
      lru_next[i] = (i + 1 < cap) ? (i + 1) : -1;
    }
  }

  void lru_touch(int s) {
    if (s < 0 || s >= lru_cap || s == lru_head) return;
    int p = lru_prev[s];
    int n = lru_next[s];
    if (p >= 0) lru_next[p] = n;
    if (n >= 0) lru_prev[n] = p;
    else lru_tail = p;
    lru_prev[s] = -1;
    lru_next[s] = lru_head;
    if (lru_head >= 0) lru_prev[lru_head] = s;
    lru_head = s;
  }

  int lru_pop_victim() {
    int s = lru_tail;
    while (s >= 0 && lru_slot_pin[s]) {
      s = lru_prev[s];
    }
    if (s >= 0) lru_touch(s);
    return s;
  }

  // Scratch buffers sized for kChunkM.
  __nv_bfloat16* x = nullptr;
  __nv_bfloat16* h = nullptr;
  __nv_bfloat16* qkv_buf = nullptr;
  __nv_bfloat16* q_buf = nullptr;
  __nv_bfloat16* q_rope = nullptr;
  __nv_bfloat16* k_buf = nullptr;
  __nv_bfloat16* v_buf = nullptr;
  __nv_bfloat16* attn_out = nullptr;
  __nv_bfloat16* o_out = nullptr;
  __nv_bfloat16* gate_buf = nullptr;
  __nv_bfloat16* up_buf = nullptr;
  __nv_bfloat16* mid_buf = nullptr;
  __nv_bfloat16* mlp_out = nullptr;
  float* mlp_out_f32 = nullptr;
  double* mlp_out_f64 = nullptr;
  __nv_bfloat16* logits_bf16 = nullptr;
  __nv_bfloat16* logits_bf16_batch = nullptr;
  float* logits_f32 = nullptr;
  int32_t* d_toks = nullptr;
  int32_t* d_argmax = nullptr;
  int32_t* d_argmax_batch = nullptr;
  float* d_sample_top64_vals = nullptr;
  int32_t* d_sample_top64_ids = nullptr;
  float* h_sample_top64_vals_pin = nullptr;
  int32_t* h_sample_top64_ids_pin = nullptr;
  uint32_t* d_rep_bits = nullptr;
  uint32_t* d_pres_bits = nullptr;
  size_t seen_bits_words = 0;
  std::vector<float> h_logits;

  // MoE scratch buffers (allocated only when mc.num_experts > 0).
  int max_E = 0;
  int max_top_k = 0;
  __nv_bfloat16* router_logits_bf16 = nullptr;
  int32_t* d_topk_ids = nullptr;
  float* d_topk_weights = nullptr;
  int32_t* d_exp_row_ids = nullptr;
  int32_t* d_exp_slot_ids = nullptr;
  float* d_exp_weights = nullptr;
  __nv_bfloat16* exp_in_buf = nullptr;
  __nv_bfloat16* exp_out_buf = nullptr;
  int32_t* h_topk_ids_pin = nullptr;
  float* h_topk_weights_pin = nullptr;
  int32_t* d_topk_ids_host = nullptr;      // Device alias for mapped h_topk_ids_pin (do not cudaFree)
  float* d_topk_weights_host = nullptr;    // Device alias for mapped h_topk_weights_pin (do not cudaFree)
  int32_t* h_exp_row_ids_pin = nullptr;
  int32_t* h_exp_slot_ids_pin = nullptr;
  float* h_exp_weights_pin = nullptr;
  int32_t* d_red_meta = nullptr;
  int32_t* h_red_meta_pin = nullptr;
  int moe_tile_meta_cap = 0;   // n_assign_max + max_E (3 int32 per tile)
  int32_t* d_moe_tile_meta = nullptr;
  int32_t* h_moe_tile_meta_pin = nullptr;
  int32_t* d_moe_tile_exp_ids = nullptr;
  int32_t* h_moe_tile_exp_ids_pin = nullptr;
  int moe_batch_meta_cap = 0;  // max_slots = kMaxVerifyM * max_top_k
  int32_t* d_moe_batch_meta = nullptr;
  int32_t* h_moe_batch_meta_pin = nullptr;
  int32_t* d_wp_exp_cnt = nullptr;
  int32_t* h_wp_exp_cnt_pin = nullptr;
  int32_t* d_wp_exp_off = nullptr;
  int32_t* h_wp_exp_off_pin = nullptr;
  int32_t* h_verify_pack_pin = nullptr;
  int32_t* d_verify_pack = nullptr;
  int32_t* d_verify_pack_host = nullptr;  // Device alias for mapped h_verify_pack_pin (do not cudaFree)
  int verify_pack_slot = 0;
  static constexpr int kVerifyPackSlots = 64;
  size_t verify_pack_ints = 0;

  int max_q_dim = 0;
  int max_kv_dim = 0;
  int max_ffn = 0;

  // Qwen4 hybrid MoE scratch buffers (non-overlapping mixer views alias `mixer_scratch`).
  uint8_t* mixer_scratch = nullptr;
  float* gdn_chunk_scratch = nullptr;
  __nv_bfloat16* x_hc = nullptr;
  __nv_bfloat16* hc_norm_buf = nullptr;
  float* hc_inv_rms = nullptr;
  __nv_bfloat16* hc_down_buf = nullptr;
  __nv_bfloat16* hc_up_buf = nullptr;
  __nv_bfloat16* hc_inj_buf = nullptr;
  __nv_bfloat16* q_gate_buf = nullptr;
  __nv_bfloat16* q_gate_out = nullptr;
  __nv_bfloat16* gdn_qkv_buf = nullptr;
  __nv_bfloat16* gdn_conv_out = nullptr;
  __nv_bfloat16* gdn_z_buf = nullptr;
  __nv_bfloat16* gdn_a_buf = nullptr;
  __nv_bfloat16* gdn_b_buf = nullptr;
  __nv_bfloat16* gdn_ab_buf = nullptr;
  __nv_bfloat16* gdn_y_buf = nullptr;
  __nv_bfloat16* ple_emb_buf = nullptr;
  __nv_bfloat16* ple_k_buf = nullptr;
  __nv_bfloat16* ple_q_buf = nullptr;
  __nv_bfloat16* ple_v_buf = nullptr;
  __nv_bfloat16* ple_gv_buf = nullptr;
  __nv_bfloat16* shared_mlp_out = nullptr;
  __nv_bfloat16* shared_gate_buf = nullptr;
  __nv_bfloat16* shared_gate_tmp = nullptr;
  size_t shared_gate_tmp_elems = 0;
  __nv_bfloat16* shared_mid_tmp = nullptr;
  size_t shared_mid_tmp_elems = 0;
  __nv_bfloat16* qsa_qk_buf = nullptr;
  __nv_bfloat16* qsa_q_buf = nullptr;
  __nv_bfloat16* qsa_k_buf = nullptr;
  float* qsa_scores_buf = nullptr;
  int32_t* qsa_sel_groups = nullptr;

  ~RuntimeContext() {
    cudaSetDevice(device_id);
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    if (pp_done_ev) { cudaEventDestroy(pp_done_ev); pp_done_ev = nullptr; }
    f(tap_recv_buf);
    if (decode_graph) { cudaGraphExecDestroy(decode_graph); decode_graph = nullptr; }
    if (decode_graph_sparse) { cudaGraphExecDestroy(decode_graph_sparse); decode_graph_sparse = nullptr; }
    if (res_prefix_graph) { cudaGraphExecDestroy(res_prefix_graph); res_prefix_graph = nullptr; }
    if (res_prefix_graph_sparse) { cudaGraphExecDestroy(res_prefix_graph_sparse); res_prefix_graph_sparse = nullptr; }
    for (int i = 0; i <= kMaxVerifyM; ++i) {
      if (verify_graph[i]) { cudaGraphExecDestroy(verify_graph[i]); verify_graph[i] = nullptr; }
      if (verify_graph_sparse[i]) { cudaGraphExecDestroy(verify_graph_sparse[i]); verify_graph_sparse[i] = nullptr; }
      if (verify_prefix_graph[i]) { cudaGraphExecDestroy(verify_prefix_graph[i]); verify_prefix_graph[i] = nullptr; }
      if (verify_prefix_graph_sparse[i]) { cudaGraphExecDestroy(verify_prefix_graph_sparse[i]); verify_prefix_graph_sparse[i] = nullptr; }
      if (commit_graph[i]) { cudaGraphExecDestroy(commit_graph[i]); commit_graph[i] = nullptr; }
      for (auto& g : layer_pre_moe_graph[i]) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } }
      layer_pre_moe_graph[i].clear();
      for (auto& g : layer_pre_moe_graph_sparse[i]) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } }
      layer_pre_moe_graph_sparse[i].clear();
    }
    if (lru_hits + lru_misses > 0) {
      std::fprintf(stderr, "[smiddy] MoE LRU cache stats: hits=%llu misses=%llu (hit_rate=%.1f%%, slots=%d, lru=%d, slab=%d, pool=%d)\n",
                   static_cast<unsigned long long>(lru_hits),
                   static_cast<unsigned long long>(lru_misses),
                   100.0 * static_cast<double>(lru_hits) / static_cast<double>(lru_hits + lru_misses),
                   exp_cache_slots, lru_cap, prefill_slab_slots, expert_pool_mode ? 1 : 0);
    }
    f(d_exp_cache);
    f(w4a4_a_fp4);
    f(w4a4_a_sc);
    f(w4a4_mid_fp4);
    f(w4a4_mid_sc);
    f(w4a8_a_fp8);
    f(w4a8_a_sc);
    f(w4a8_mid_fp8);
    f(w4a8_mid_sc);
    if (cache_evict_ev) { cudaEventDestroy(cache_evict_ev); cache_evict_ev = nullptr; }
    if (router_done_ev) { cudaEventDestroy(router_done_ev); router_done_ev = nullptr; }
    if (shared_done_ev) { cudaEventDestroy(shared_done_ev); shared_done_ev = nullptr; }
    if (lru_promote_ev) { cudaEventDestroy(lru_promote_ev); lru_promote_ev = nullptr; }
    f(d_exp_to_slot);
    if (h_exp_to_slot_pin) { cudaFreeHost(h_exp_to_slot_pin); h_exp_to_slot_pin = nullptr; }
    f(d_moe_n_tiles);
    f(d_miss_log);
    f(d_miss_log_cnt);
    if (h_miss_log_pin) { cudaFreeHost(h_miss_log_pin); h_miss_log_pin = nullptr; }
    if (h_miss_log_cnt_pin) { cudaFreeHost(h_miss_log_cnt_pin); h_miss_log_cnt_pin = nullptr; }
    for (auto ev : exp_dma_ev) { if (ev) cudaEventDestroy(ev); }
    exp_dma_ev.clear();
    if (h_embed_pin) { cudaFreeHost(h_embed_pin); h_embed_pin = nullptr; }
    if (h_cpu_in) { cudaFreeHost(h_cpu_in); h_cpu_in = nullptr; }
    if (h_cpu_out) { cudaFreeHost(h_cpu_out); h_cpu_out = nullptr; }
    if (h_decode_meta_pin) { cudaFreeHost(h_decode_meta_pin); h_decode_meta_pin = nullptr; }
    if (h_verify_pos_pin) { cudaFreeHost(h_verify_pos_pin); h_verify_pos_pin = nullptr; }
    f(d_verify_pos);
    if (aux_stream) {
      cudaStreamSynchronize(aux_stream);
      cudaStreamDestroy(aux_stream);
      aux_stream = nullptr;
    }
    if (commit_start_ev) { cudaEventDestroy(commit_start_ev); commit_start_ev = nullptr; }
    if (commit_done_ev) { cudaEventDestroy(commit_done_ev); commit_done_ev = nullptr; }
    if (h_commit_pos_pin) { cudaFreeHost(h_commit_pos_pin); h_commit_pos_pin = nullptr; }
    f(d_commit_pos);
    f(embed_tokens);
    f(lm_head_i8);
    f(lm_head_i8_scale);
    lm_head_proj.free_all();
    drafter.reset();
    f(final_norm);
    final_hc.free_all();
    for (auto& L : layers) L.free_all();
    f(mixer_scratch); f(gdn_chunk_scratch);
    f(x_hc); f(hc_norm_buf); f(hc_inv_rms); f(hc_down_buf); f(hc_up_buf); f(hc_inj_buf);
    f(ple_emb_buf);
    f(shared_mlp_out); f(shared_gate_buf);
    f(qsa_qk_buf); f(qsa_q_buf); f(qsa_k_buf); f(qsa_scores_buf); f(qsa_sel_groups);
    f(d_lin_b[0]); f(d_lin_b[1]); f(d_lin_s[0]); f(d_lin_s[1]);
    d_stage_b = nullptr; d_stage_s = nullptr;
    f(d_stage_bf16);
    for (int s = 0; s < 2; ++s) {
      f(d_exp_packed[s]);
      for (int k = 0; k < 3; ++k) {
        f(d_exp_b[s][k]);
        f(d_exp_s[s][k]);
      }
      if (dma_ready_ev[s]) cudaEventDestroy(dma_ready_ev[s]);
      if (dma_done_ev[s]) cudaEventDestroy(dma_done_ev[s]);
    }
    if (dma_stream) cudaStreamDestroy(dma_stream);
    if (h_topk_ids_pin) cudaFreeHost(h_topk_ids_pin);
    if (h_topk_weights_pin) cudaFreeHost(h_topk_weights_pin);
    if (h_exp_row_ids_pin) cudaFreeHost(h_exp_row_ids_pin);
    if (h_exp_slot_ids_pin) cudaFreeHost(h_exp_slot_ids_pin);
    if (h_exp_weights_pin) cudaFreeHost(h_exp_weights_pin);
    if (h_red_meta_pin) cudaFreeHost(h_red_meta_pin);
    if (h_moe_tile_meta_pin) cudaFreeHost(h_moe_tile_meta_pin);
    if (h_moe_tile_exp_ids_pin) cudaFreeHost(h_moe_tile_exp_ids_pin);
    if (h_moe_batch_meta_pin) cudaFreeHost(h_moe_batch_meta_pin);
    if (h_wp_exp_cnt_pin) cudaFreeHost(h_wp_exp_cnt_pin);
    if (h_wp_exp_off_pin) cudaFreeHost(h_wp_exp_off_pin);
    if (h_verify_pack_pin) cudaFreeHost(h_verify_pack_pin);
    d_verify_pack_host = nullptr;
    f(d_wp_exp_cnt);
    f(d_wp_exp_off);
    f(d_verify_pack);
    f(shared_gate_tmp);
    f(shared_mid_tmp);
    f(d_red_meta);
    f(d_moe_tile_meta);
    f(d_moe_tile_exp_ids);
    f(d_moe_batch_meta);
    f(x); f(h); f(qkv_buf); f(q_buf); f(q_rope); f(k_buf); f(v_buf);
    f(attn_out); f(o_out); f(gate_buf); f(up_buf); f(mid_buf); f(mlp_out); f(mlp_out_f32); f(mlp_out_f64);
    f(logits_bf16); f(logits_bf16_batch); f(logits_f32); f(d_toks); f(d_argmax); f(d_argmax_batch);
    f(d_sample_top64_vals); f(d_sample_top64_ids);
    if (h_sample_top64_vals_pin) cudaFreeHost(h_sample_top64_vals_pin);
    if (h_sample_top64_ids_pin) cudaFreeHost(h_sample_top64_ids_pin);
    f(d_rep_bits); f(d_pres_bits);
    f(router_logits_bf16); f(d_topk_ids); f(d_topk_weights);
    f(d_exp_row_ids); f(d_exp_slot_ids); f(d_exp_weights); f(exp_in_buf); f(exp_out_buf);
    if (stream) cudaStreamDestroy(stream);
  }
};

}  // namespace smiddy::runtime
