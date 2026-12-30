#pragma once

#include "runtime/types.h"

namespace smiddy::runtime {

struct KvLayerCache {
  bool is_global = false;
  bool use_i8_kv = false;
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

  static uint64_t estimate_bytes(
      const ModelConfig& mc, int li, int max_ctx, int chunk_m, bool use_i8_kv);

  void configure(
      const ModelConfig& mc, int li, int max_ctx, int chunk_m, bool use_i8_kv);

  bool allocate(int li, uint64_t* remaining_kv_bytes, char* err_buf, size_t err_cap);
  void free_all();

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
      const int32_t* d_pos_opt) const;
};

}  // namespace smiddy::runtime
