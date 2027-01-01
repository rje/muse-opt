#pragma once

#include "runtime/kv_store.h"
#include "runtime/types.h"

namespace smiddy::runtime {

struct RuntimeContext;

struct QsaIndexer {
  bool enabled = false;
  int n_q_heads = 4;
  int head_dim = 128;
  int rotary_dim = 64;
  int budget = 2048;
  int compress_ratio = 4;
  int group_budget = 512;
  int max_groups = 0;

  LinearProj index_qk_proj;
  __nv_bfloat16* q_layernorm = nullptr;
  __nv_bfloat16* k_layernorm = nullptr;
  float* inv_freq = nullptr;
  __nv_bfloat16* idx_k_tail = nullptr;   // [compress_ratio, head_dim]
  __nv_bfloat16* idx_k_cache = nullptr;  // [max_groups, head_dim]
  __nv_bfloat16* idx_k_tail_saved = nullptr;  // [compress_ratio, head_dim] (spec verify rollback)
  __nv_bfloat16* verify_k_buf = nullptr;      // [kMaxVerifyM, head_dim]

  void free_all();
  void reset_state(cudaStream_t st);
  size_t state_bytes() const;
  cudaError_t save_state_to_host(void* dst, cudaStream_t st) const;
  cudaError_t load_state_from_host(const void* src, cudaStream_t st);
  cudaError_t commit_verify(
      RuntimeContext& ctx,
      int n_commit,
      int start_pos,
      const int32_t* d_pos_opt = nullptr) const;
};

struct AttentionMixer {
  bool has_output_gate = false;
  bool norm_1plus = false;
  int rotary_dim = 0;
  __nv_bfloat16* q_norm = nullptr;
  __nv_bfloat16* k_norm = nullptr;
  float* inv_freq = nullptr;

  bool has_fused_qkv = false;
  bool has_fused_kv = false;
  LinearProj qkv_proj;
  LinearProj kv_proj;
  LinearProj q_proj;
  LinearProj k_proj;
  LinearProj v_proj;
  LinearProj o_proj;
  KvLayerCache kv;
  bool has_draft_kv = false;
  LinearProj draft_k_proj;
  LinearProj draft_v_proj;
  KvLayerCache draft_kv;
  QsaIndexer qsa;

  void free_all();
  void reset_state(cudaStream_t st);
  bool has_offloaded_weights() const;
  bool has_offloaded_dense_weights() const;

  cudaError_t run(
      RuntimeContext& ctx,
      int M,
      int start_pos,
      const int32_t* d_pos_opt) const;
  cudaError_t commit_verify(
      RuntimeContext& ctx,
      int n_commit,
      int start_pos,
      const int32_t* d_pos_opt = nullptr) const;
};

struct GatedDeltaNetMixer {
  int n_k_heads = 0;
  int n_v_heads = 0;
  int dk = 128;
  int dv = 128;
  int conv_k = 4;
  bool use_sigmoid_gate = true;

  LinearProj in_proj_qkv;
  LinearProj in_proj_z;
  LinearProj in_proj_a;
  LinearProj in_proj_b;
  LinearProj in_proj_ab;
  LinearProj out_proj;
  __nv_bfloat16* conv1d_w = nullptr;   // [qkv_dim, conv_k]
  __nv_bfloat16* norm_w = nullptr;     // [dv] (plain w, NOT 1+w)
  float* A_log = nullptr;              // [n_v_heads] F32
  float* dt_bias = nullptr;            // [n_v_heads] F32

  // O(1) recurrent state (constant across arbitrary context length!).
  __nv_bfloat16* conv_state = nullptr; // [conv_k - 1, qkv_dim]
  float* S_state = nullptr;            // [n_v_heads, dk, dv] F32
  // Speculative verify replay buffers (allocated only when a drafter is loaded).
  __nv_bfloat16* verify_qkv = nullptr; // [kMaxVerifyM, qkv_dim]
  __nv_bfloat16* verify_a = nullptr;   // [kMaxVerifyM, n_v_heads] (or [kMaxVerifyM, 2*n_v_heads] if interleaved)
  __nv_bfloat16* verify_b = nullptr;   // [kMaxVerifyM, n_v_heads] (or verify_a + n_v_heads if interleaved)
  bool verify_ab_interleaved = false;

  void free_all();
  void reset_state(cudaStream_t st);
  size_t state_bytes() const;
  cudaError_t save_state_to_host(void* dst, cudaStream_t st) const;
  cudaError_t load_state_from_host(const void* src, cudaStream_t st);
  bool has_offloaded_weights() const;
  bool has_offloaded_dense_weights() const;

  cudaError_t run(RuntimeContext& ctx, int M) const;
  cudaError_t commit_verify(RuntimeContext& ctx, int n_commit) const;
};

struct SequenceMixer {
  enum class Kind {
    Attention,
    GatedDeltaNet,
  };

  Kind kind = Kind::Attention;
  AttentionMixer attn;
  GatedDeltaNetMixer gdn;

  void free_all();
  void reset_state(cudaStream_t st);
  bool has_offloaded_weights() const;
  bool has_offloaded_dense_weights() const;

  cudaError_t run(
      RuntimeContext& ctx,
      int M,
      int start_pos,
      const int32_t* d_pos_opt) const;
  cudaError_t commit_verify(
      RuntimeContext& ctx,
      int n_commit,
      int start_pos,
      const int32_t* d_pos_opt = nullptr) const;
};

}  // namespace smiddy::runtime
