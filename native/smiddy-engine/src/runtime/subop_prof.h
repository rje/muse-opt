#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace smiddy::runtime {

struct SubopProf {
  int mode = 0;  // 0=off, 1=full subop+step (eager), 2=outer step only (graphs ON)
  cudaEvent_t ev0[16] = {};
  cudaEvent_t ev1[16] = {};

  // Per-forward layer sub-op accumulators (ms)
  float attn_qkv = 0.0f;
  float attn_kv_rope = 0.0f;
  float attn_qsa_idx = 0.0f;
  float attn_qsa_topk = 0.0f;
  float attn_sdpa_dense = 0.0f;
  float attn_sdpa_sparse = 0.0f;
  float attn_out_proj = 0.0f;

  float gdn_in_proj = 0.0f;
  float gdn_conv1d = 0.0f;
  float gdn_delta = 0.0f;
  float gdn_norm_gate = 0.0f;
  float gdn_out_proj = 0.0f;

  float hc_norm_q = 0.0f;
  float hc_down = 0.0f;
  float hc_up_red = 0.0f;
  float hc_inj_only = 0.0f;

  float moe_router = 0.0f;
  float moe_cpu_pack = 0.0f;
  float moe_quant = 0.0f;
  float moe_res = 0.0f;
  float moe_pf = 0.0f;
  float moe_ovf = 0.0f;
  float moe_miss_wait = 0.0f;
  float moe_miss_run = 0.0f;
  float moe_reduce = 0.0f;
  float moe_shared = 0.0f;
  int moe_hits_cnt = 0;
  int moe_misses_cnt = 0;
  int moe_umiss_cnt = 0;

  // Per-generate outer spec-step accumulators (ms)
  int step_cnt = 0;
  double step_draft_ms = 0.0;
  double step_embed_ple_ms = 0.0;
  double step_layers_ms = 0.0;
  double step_final_hc_ms = 0.0;
  double step_lm_head_ms = 0.0;
  double step_argmax_sync_ms = 0.0;
  double step_commit_ms = 0.0;
  double step_verify_total_ms = 0.0;

  SubopProf() {
    if (const char* e = std::getenv("SMIDDY_PROFILE_SUBOPS")) {
      std::string s(e);
      if (s == "1") mode = 1;
      else if (s == "2") mode = 2;
    }
  }

  bool enabled_subops() const { return mode == 1; }
  bool enabled_step() const { return mode >= 1; }

  void ensure_events(int dev) {
    if (dev < 0 || dev >= 16) return;
    if (!ev0[dev]) cudaEventCreate(&ev0[dev]);
    if (!ev1[dev]) cudaEventCreate(&ev1[dev]);
  }

  void reset_layer_accum() {
    attn_qkv = attn_kv_rope = attn_qsa_idx = attn_qsa_topk = 0.0f;
    attn_sdpa_dense = attn_sdpa_sparse = attn_out_proj = 0.0f;
    gdn_in_proj = gdn_conv1d = gdn_delta = gdn_norm_gate = gdn_out_proj = 0.0f;
    hc_norm_q = hc_down = hc_up_red = hc_inj_only = 0.0f;
    moe_router = moe_cpu_pack = moe_quant = moe_res = moe_pf = moe_ovf = 0.0f;
    moe_miss_wait = moe_miss_run = moe_reduce = moe_shared = 0.0f;
    moe_hits_cnt = moe_misses_cnt = moe_umiss_cnt = 0;
  }

  void print_layer_accum(int dev, int M, int start_pos) const {
    float attn_tot = attn_qkv + attn_kv_rope + attn_qsa_idx + attn_qsa_topk +
                     attn_sdpa_dense + attn_sdpa_sparse + attn_out_proj;
    float gdn_tot = gdn_in_proj + gdn_conv1d + gdn_delta + gdn_norm_gate + gdn_out_proj;
    float hc_tot = hc_norm_q + hc_down + hc_up_red + hc_inj_only;
    float moe_tot = moe_router + moe_cpu_pack + moe_quant + moe_res + moe_pf + moe_ovf +
                    moe_miss_wait + moe_miss_run + moe_reduce + moe_shared;
    std::fprintf(
        stderr,
        "[subop] gpu=%d M=%d start_pos=%d sum=%.2fms\n"
        "  ATTN(%.2f): qkv=%.2f kv_rope=%.2f qsa_idx=%.2f qsa_topk=%.2f sdpa_d=%.2f sdpa_s=%.2f out=%.2f\n"
        "  GDN (%.2f): in_proj=%.2f conv1d=%.2f delta=%.2f norm_gate=%.2f out=%.2f\n"
        "  HC  (%.2f): norm_q=%.2f down=%.2f up_red=%.2f inj_only=%.2f\n"
        "  MOE (%.2f): router=%.2f cpu_pack=%.2f quant=%.2f res=%.2f pf=%.2f ovf=%.2f "
        "miss_wait=%.2f miss_run=%.2f red=%.2f shared=%.2f | hit=%d miss=%d umiss=%d\n",
        dev, M, start_pos, attn_tot + gdn_tot + hc_tot + moe_tot,
        attn_tot, attn_qkv, attn_kv_rope, attn_qsa_idx, attn_qsa_topk,
        attn_sdpa_dense, attn_sdpa_sparse, attn_out_proj,
        gdn_tot, gdn_in_proj, gdn_conv1d, gdn_delta, gdn_norm_gate, gdn_out_proj,
        hc_tot, hc_norm_q, hc_down, hc_up_red, hc_inj_only,
        moe_tot, moe_router, moe_cpu_pack, moe_quant, moe_res, moe_pf, moe_ovf,
        moe_miss_wait, moe_miss_run, moe_reduce, moe_shared,
        moe_hits_cnt, moe_misses_cnt, moe_umiss_cnt);
  }

  void reset_step_accum() {
    step_cnt = 0;
    step_draft_ms = step_embed_ple_ms = step_layers_ms = 0.0;
    step_final_hc_ms = step_lm_head_ms = step_argmax_sync_ms = 0.0;
    step_commit_ms = step_verify_total_ms = 0.0;
  }

  void print_step_accum(int n_prompt) const {
    if (step_cnt <= 0) return;
    double d = static_cast<double>(step_cnt);
    std::fprintf(
        stderr,
        "[subop_step] mode=%d prompt=%d steps=%d | "
        "draft=%.3fms embed_ple=%.3fms layers=%.3fms final_hc=%.3fms "
        "lm_head=%.3fms argmax_sync=%.3fms commit=%.3fms verify_total=%.3fms\n",
        mode, n_prompt, step_cnt,
        step_draft_ms / d, step_embed_ple_ms / d, step_layers_ms / d,
        step_final_hc_ms / d, step_lm_head_ms / d, step_argmax_sync_ms / d,
        step_commit_ms / d, step_verify_total_ms / d);
  }
};

inline SubopProf& subop_prof() {
  static SubopProf p;
  return p;
}

struct SubopScope {
  float& acc;
  cudaStream_t st;
  int dev;
  bool active;

  SubopScope(float& a, cudaStream_t s, bool act, int device_id = 0)
      : acc(a), st(s), dev(device_id), active(act) {
    if (active) {
      auto& p = subop_prof();
      p.ensure_events(dev);
      cudaEventRecord(p.ev0[dev], st);
    }
  }
  ~SubopScope() {
    if (active) {
      auto& p = subop_prof();
      cudaEventRecord(p.ev1[dev], st);
      cudaEventSynchronize(p.ev1[dev]);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, p.ev0[dev], p.ev1[dev]);
      acc += ms;
    }
  }
};

struct CpuScope {
  float& acc;
  bool active;
  std::chrono::steady_clock::time_point t0;

  CpuScope(float& a, bool act) : acc(a), active(act) {
    if (active) t0 = std::chrono::steady_clock::now();
  }
  ~CpuScope() {
    if (active) {
      auto t1 = std::chrono::steady_clock::now();
      acc += std::chrono::duration<float, std::milli>(t1 - t0).count();
    }
  }
};

}  // namespace smiddy::runtime
