#pragma once

#include "runtime/types.h"

namespace smiddy::runtime {

struct KvLayerCache {
  bool is_global = false;
  bool use_i8_kv = false;
  int kv_mode = 0;  // 0=bf16, 1=i8, 2=q4
  bool ring_mode = false;
  bool k_eq_v = false;
  int kv_heads = 16;
  int head_dim = 256;
  int cache_cap = 0;
  int window_size = 0;

  __nv_bfloat16* k_cache = nullptr;
  __nv_bfloat16* v_cache = nullptr;
  int8_t* k_cache_i8 = nullptr;
  int8_t* v_cache_i8 = nullptr;
  float* k_scale = nullptr;
  float* v_scale = nullptr;
  uint8_t* k_cache_q4 = nullptr;
  uint8_t* v_cache_q4 = nullptr;
  uint16_t* k_scale_q4 = nullptr;
  uint16_t* v_scale_q4 = nullptr;
  // Optional pre-RoPE per-head key mean [kv_heads, head_dim] FP32 (arXiv:2612.40502 Sec 2.1).
  float* k_key_mean = nullptr;
  float* k_mu_accum = nullptr;
  mutable uint64_t k_mu_accum_tokens = 0;
  const float* inv_freq_ref = nullptr;
  int rotary_dim_ref = 0;

  static uint64_t estimate_bytes(
      const ModelConfig& mc, int li, int max_ctx, int chunk_m, int kv_mode);

  void configure(
      const ModelConfig& mc, int li, int max_ctx, int chunk_m, int kv_mode);

  bool allocate(int li, uint64_t* remaining_kv_bytes, char* err_buf, size_t err_cap);
  void free_all();
  int snapshot_rows(int tok_len, int dirty_len) const;
  size_t rows_bytes(int rows) const;
  cudaError_t save_rows_to_host(int rows, void* dst, cudaStream_t st) const;
  cudaError_t load_rows_from_host(int rows, const void* src, cudaStream_t st);
  size_t ring_bytes() const;
  cudaError_t save_ring_to_host(void* dst, cudaStream_t st) const;
  cudaError_t load_ring_from_host(const void* src, cudaStream_t st);

  KvLayerView view() const;

  cudaError_t write_and_rope(
      const __nv_bfloat16* q_in,
      const __nv_bfloat16* k_in,
      const __nv_bfloat16* v_in,
      const __nv_bfloat16* q_norm,
      const __nv_bfloat16* k_norm,
      const float* inv_freq,
      __nv_bfloat16* q_rope,
      int M,
      int num_heads,
      int start_pos,
      bool use_v_norm,
      float norm_eps,
      cudaStream_t stream,
      const int32_t* d_pos_opt,
      bool norm_1plus = false,
      int rotary_dim = 0) const;

  cudaError_t attend(
      const __nv_bfloat16* q_rope,
      __nv_bfloat16* attn_out,
      int M,
      int num_heads,
      int start_pos,
      float scale,
      cudaStream_t stream,
      const int32_t* d_pos_opt,
      int max_seq_hint = 0) const;
};

}  // namespace smiddy::runtime
