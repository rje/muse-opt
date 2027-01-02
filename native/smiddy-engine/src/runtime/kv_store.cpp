#include "runtime/kv_store.h"

#include "smiddy/generic_ops.h"

#include <string>

namespace smiddy::runtime {

void KvLayerCache::configure(
    const ModelConfig& mc, int li, int max_ctx, int chunk_m, int mode) {
  is_global = mc.is_global_layer(li);
  head_dim = mc.layer_head_dim(li);
  kv_heads = mc.layer_kv_heads(li);
  k_eq_v = is_global && mc.k_eq_v;
  window_size = is_global ? 0 : mc.sliding_window;
  ring_mode = (!is_global && mc.sliding_window > 0 && mc.sliding_window < max_ctx);
  cache_cap = ring_mode ? (mc.sliding_window + chunk_m) : max_ctx;
  kv_mode = mode;
  use_i8_kv = (mode == 1);
}

uint64_t KvLayerCache::estimate_bytes(
    const ModelConfig& mc, int li, int max_ctx, int chunk_m, int mode) {
  KvLayerCache tmp;
  tmp.configure(mc, li, max_ctx, chunk_m, mode);
  int kv_dim = tmp.kv_heads * tmp.head_dim;
  uint64_t kv_plane_b = 0;
  if (mode == 2) {
    kv_plane_b = static_cast<uint64_t>(tmp.cache_cap) * static_cast<uint64_t>(kv_dim / 2) +
                 static_cast<uint64_t>(tmp.cache_cap) * static_cast<uint64_t>(tmp.kv_heads) *
                     static_cast<uint64_t>(tmp.head_dim / 32) * sizeof(uint16_t);
  } else if (mode == 1) {
    kv_plane_b = static_cast<uint64_t>(tmp.cache_cap) * kv_dim * sizeof(int8_t) +
                 static_cast<uint64_t>(tmp.cache_cap) * tmp.kv_heads * sizeof(float);
  } else {
    kv_plane_b = static_cast<uint64_t>(tmp.cache_cap) * kv_dim * sizeof(__nv_bfloat16);
  }
  return 2ULL * kv_plane_b;
}

bool KvLayerCache::allocate(
    int li, uint64_t* remaining_kv_bytes, char* err_buf, size_t err_cap) {
  int kv_dim = kv_heads * head_dim;
  if (kv_mode == 2) {
    size_t kv_q4_b = static_cast<size_t>(cache_cap) * static_cast<size_t>(kv_dim / 2);
    size_t kv_sc_b = static_cast<size_t>(cache_cap) * static_cast<size_t>(kv_heads) *
                     static_cast<size_t>(head_dim / 32) * sizeof(uint16_t);
    if (cudaMalloc(&k_cache_q4, kv_q4_b) != cudaSuccess ||
        cudaMalloc(&v_cache_q4, kv_q4_b) != cudaSuccess ||
        cudaMalloc(&k_scale_q4, kv_sc_b) != cudaSuccess ||
        cudaMalloc(&v_scale_q4, kv_sc_b) != cudaSuccess) {
      free_all();
      set_err(err_buf, err_cap, "OOM allocating Q4 KV cache for layer " + std::to_string(li));
      return false;
    }
    uint64_t dec = 2ULL * (kv_q4_b + kv_sc_b);
    if (remaining_kv_bytes) {
      *remaining_kv_bytes = (*remaining_kv_bytes > dec) ? (*remaining_kv_bytes - dec) : 0ULL;
    }
  } else if (kv_mode == 1) {
    size_t kv_i8_b = static_cast<size_t>(cache_cap) * kv_dim * sizeof(int8_t);
    size_t kv_sc_b = static_cast<size_t>(cache_cap) * kv_heads * sizeof(float);
    if (cudaMalloc(&k_cache_i8, kv_i8_b) != cudaSuccess ||
        cudaMalloc(&v_cache_i8, kv_i8_b) != cudaSuccess ||
        cudaMalloc(&k_scale, kv_sc_b) != cudaSuccess ||
        cudaMalloc(&v_scale, kv_sc_b) != cudaSuccess) {
      free_all();
      set_err(err_buf, err_cap, "OOM allocating INT8 KV cache for layer " + std::to_string(li));
      return false;
    }
    uint64_t dec = 2ULL * (kv_i8_b + kv_sc_b);
    if (remaining_kv_bytes) {
      *remaining_kv_bytes = (*remaining_kv_bytes > dec) ? (*remaining_kv_bytes - dec) : 0ULL;
    }
  } else {
    size_t kv_bytes = static_cast<size_t>(cache_cap) * kv_dim * sizeof(__nv_bfloat16);
    if (cudaMalloc(&k_cache, kv_bytes) != cudaSuccess ||
        cudaMalloc(&v_cache, kv_bytes) != cudaSuccess) {
      free_all();
      set_err(err_buf, err_cap, "OOM allocating KV cache for layer " + std::to_string(li));
      return false;
    }
    uint64_t dec = 2ULL * kv_bytes;
    if (remaining_kv_bytes) {
      *remaining_kv_bytes = (*remaining_kv_bytes > dec) ? (*remaining_kv_bytes - dec) : 0ULL;
    }
  }
  return true;
}

void KvLayerCache::free_all() {
  auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  f(k_cache);
  f(v_cache);
  f(k_cache_i8);
  f(v_cache_i8);
  f(k_scale);
  f(v_scale);
  f(k_cache_q4);
  f(v_cache_q4);
  f(k_scale_q4);
  f(v_scale_q4);
  f(k_key_mean);
  f(k_mu_accum);
  k_mu_accum_tokens = 0;
  inv_freq_ref = nullptr;
  rotary_dim_ref = 0;
}

int KvLayerCache::snapshot_rows(int tok_len, int dirty_len) const {
  if (cache_cap <= 0) return 0;
  if (!ring_mode) {
    return std::min(cache_cap, std::max(tok_len, 0));
  }
  return (dirty_len <= cache_cap)
      ? std::min(cache_cap, std::max(tok_len, dirty_len))
      : cache_cap;
}

size_t KvLayerCache::rows_bytes(int rows) const {
  if (rows <= 0 || cache_cap <= 0) return 0;
  int r = std::min(rows, cache_cap);
  int kv_dim = kv_heads * head_dim;
  if (kv_mode == 2) {
    if (!k_cache_q4 || !v_cache_q4 || !k_scale_q4 || !v_scale_q4) return 0;
    size_t kb = static_cast<size_t>(r) * static_cast<size_t>(kv_dim / 2);
    size_t sb = static_cast<size_t>(r) * static_cast<size_t>(kv_heads) *
                static_cast<size_t>(head_dim / 32) * sizeof(uint16_t);
    return 2ULL * (kb + sb);
  }
  if (kv_mode == 1) {
    if (!k_cache_i8 || !v_cache_i8 || !k_scale || !v_scale) return 0;
    size_t kb = static_cast<size_t>(r) * static_cast<size_t>(kv_dim) * sizeof(int8_t);
    size_t sb = static_cast<size_t>(r) * static_cast<size_t>(kv_heads) * sizeof(float);
    return 2ULL * (kb + sb);
  }
  if (!k_cache || !v_cache) return 0;
  return 2ULL * static_cast<size_t>(r) * static_cast<size_t>(kv_dim) * sizeof(__nv_bfloat16);
}

cudaError_t KvLayerCache::save_rows_to_host(int rows, void* dst, cudaStream_t st) const {
  if (rows_bytes(rows) == 0 || !dst) return cudaSuccess;
  int r = std::min(rows, cache_cap);
  uint8_t* p = static_cast<uint8_t*>(dst);
  int kv_dim = kv_heads * head_dim;
  auto cp = [&](const void* src, size_t nb) -> cudaError_t {
    cudaError_t ce = cudaMemcpyAsync(p, src, nb, cudaMemcpyDeviceToHost, st);
    p += nb;
    return ce;
  };
  cudaError_t ce = cudaSuccess;
  if (kv_mode == 2) {
    size_t kb = static_cast<size_t>(r) * static_cast<size_t>(kv_dim / 2);
    size_t sb = static_cast<size_t>(r) * static_cast<size_t>(kv_heads) *
                static_cast<size_t>(head_dim / 32) * sizeof(uint16_t);
    if ((ce = cp(k_cache_q4, kb)) == cudaSuccess &&
        (ce = cp(v_cache_q4, kb)) == cudaSuccess &&
        (ce = cp(k_scale_q4, sb)) == cudaSuccess) {
      ce = cp(v_scale_q4, sb);
    }
  } else if (kv_mode == 1) {
    size_t kb = static_cast<size_t>(r) * static_cast<size_t>(kv_dim) * sizeof(int8_t);
    size_t sb = static_cast<size_t>(r) * static_cast<size_t>(kv_heads) * sizeof(float);
    if ((ce = cp(k_cache_i8, kb)) == cudaSuccess &&
        (ce = cp(v_cache_i8, kb)) == cudaSuccess &&
        (ce = cp(k_scale, sb)) == cudaSuccess) {
      ce = cp(v_scale, sb);
    }
  } else {
    size_t kb = static_cast<size_t>(r) * static_cast<size_t>(kv_dim) * sizeof(__nv_bfloat16);
    if ((ce = cp(k_cache, kb)) == cudaSuccess) {
      ce = cp(v_cache, kb);
    }
  }
  return ce;
}

cudaError_t KvLayerCache::load_rows_from_host(int rows, const void* src, cudaStream_t st) {
  if (rows_bytes(rows) == 0 || !src) return cudaSuccess;
  int r = std::min(rows, cache_cap);
  const uint8_t* p = static_cast<const uint8_t*>(src);
  int kv_dim = kv_heads * head_dim;
  auto cp = [&](void* dst, size_t nb) -> cudaError_t {
    cudaError_t ce = cudaMemcpyAsync(dst, p, nb, cudaMemcpyHostToDevice, st);
    p += nb;
    return ce;
  };
  cudaError_t ce = cudaSuccess;
  if (kv_mode == 2) {
    size_t kb = static_cast<size_t>(r) * static_cast<size_t>(kv_dim / 2);
    size_t sb = static_cast<size_t>(r) * static_cast<size_t>(kv_heads) *
                static_cast<size_t>(head_dim / 32) * sizeof(uint16_t);
    if ((ce = cp(k_cache_q4, kb)) == cudaSuccess &&
        (ce = cp(v_cache_q4, kb)) == cudaSuccess &&
        (ce = cp(k_scale_q4, sb)) == cudaSuccess) {
      ce = cp(v_scale_q4, sb);
    }
  } else if (kv_mode == 1) {
    size_t kb = static_cast<size_t>(r) * static_cast<size_t>(kv_dim) * sizeof(int8_t);
    size_t sb = static_cast<size_t>(r) * static_cast<size_t>(kv_heads) * sizeof(float);
    if ((ce = cp(k_cache_i8, kb)) == cudaSuccess &&
        (ce = cp(v_cache_i8, kb)) == cudaSuccess &&
        (ce = cp(k_scale, sb)) == cudaSuccess) {
      ce = cp(v_scale, sb);
    }
  } else {
    size_t kb = static_cast<size_t>(r) * static_cast<size_t>(kv_dim) * sizeof(__nv_bfloat16);
    if ((ce = cp(k_cache, kb)) == cudaSuccess) {
      ce = cp(v_cache, kb);
    }
  }
  return ce;
}

size_t KvLayerCache::ring_bytes() const {
  if (!ring_mode || cache_cap <= 0) return 0;
  return rows_bytes(cache_cap);
}

cudaError_t KvLayerCache::save_ring_to_host(void* dst, cudaStream_t st) const {
  if (!ring_mode) return cudaSuccess;
  return save_rows_to_host(cache_cap, dst, st);
}

cudaError_t KvLayerCache::load_ring_from_host(const void* src, cudaStream_t st) {
  if (!ring_mode) return cudaSuccess;
  return load_rows_from_host(cache_cap, src, st);
}

KvLayerView KvLayerCache::view() const {
  KvLayerView v;
  v.is_global = is_global;
  v.use_i8_kv = use_i8_kv;
  v.kv_mode = kv_mode;
  v.ring_mode = ring_mode;
  v.k_eq_v = k_eq_v;
  v.kv_heads = kv_heads;
  v.head_dim = head_dim;
  v.cache_cap = cache_cap;
  v.window_size = window_size;
  v.k_cache = k_cache;
  v.v_cache = v_cache;
  v.k_cache_i8 = k_cache_i8;
  v.v_cache_i8 = v_cache_i8;
  v.k_scale = k_scale;
  v.v_scale = v_scale;
  v.k_cache_q4 = k_cache_q4;
  v.v_cache_q4 = v_cache_q4;
  v.k_scale_q4 = k_scale_q4;
  v.v_scale_q4 = v_scale_q4;
  v.k_key_mean = k_key_mean;
  v.inv_freq = inv_freq_ref;
  v.rotary_dim = rotary_dim_ref;
  return v;
}

cudaError_t KvLayerCache::write_and_rope(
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
    bool norm_1plus,
    int rotary_dim) const {
  if (kv_mode == 2) {
    if (k_mu_accum != nullptr && d_pos_opt == nullptr) {
      k_mu_accum_tokens += static_cast<uint64_t>(M);
    }
    return cuda::generic_qk_norm_rope_kv_write_q4(
        q_in, k_in, v_in,
        q_norm, nullptr, k_norm, nullptr, inv_freq,
        q_rope, k_cache_q4, v_cache_q4, k_scale_q4, v_scale_q4,
        M, num_heads, kv_heads, head_dim,
        start_pos, cache_cap, window_size, ring_mode,
        use_v_norm, k_eq_v, norm_eps, stream, d_pos_opt, norm_1plus, rotary_dim,
        k_key_mean, (d_pos_opt == nullptr) ? k_mu_accum : nullptr);
  }
  if (kv_mode == 1) {
    return cuda::generic_qk_norm_rope_kv_write_i8(
        q_in, k_in, v_in,
        q_norm, nullptr, k_norm, nullptr, inv_freq,
        q_rope, k_cache_i8, v_cache_i8, k_scale, v_scale,
        M, num_heads, kv_heads, head_dim,
        start_pos, cache_cap, window_size, ring_mode,
        use_v_norm, k_eq_v, norm_eps, stream, d_pos_opt, norm_1plus, rotary_dim);
  }
  return cuda::generic_qk_norm_rope_kv_write(
      q_in, k_in, v_in,
      q_norm, nullptr, k_norm, nullptr, inv_freq,
      q_rope, k_cache, v_cache,
      M, num_heads, kv_heads, head_dim,
      start_pos, cache_cap, window_size, ring_mode,
      use_v_norm, k_eq_v, norm_eps, stream, d_pos_opt, norm_1plus, rotary_dim);
}

cudaError_t KvLayerCache::attend(
    const __nv_bfloat16* q_rope,
    __nv_bfloat16* attn_out,
    int M,
    int num_heads,
    int start_pos,
    float scale,
    cudaStream_t stream,
    const int32_t* d_pos_opt,
    int max_seq_hint) const {
  if (kv_mode == 2) {
    return cuda::generic_sdpa_q4(
        q_rope, k_cache_q4, v_cache_q4, k_scale_q4, v_scale_q4, attn_out,
        M, num_heads, kv_heads, head_dim,
        start_pos, cache_cap, window_size, ring_mode,
        scale, stream, d_pos_opt, max_seq_hint,
        k_key_mean, inv_freq_ref, rotary_dim_ref);
  }
  if (kv_mode == 1) {
    return cuda::generic_sdpa_i8(
        q_rope, k_cache_i8, v_cache_i8, k_scale, v_scale, attn_out,
        M, num_heads, kv_heads, head_dim,
        start_pos, cache_cap, window_size, ring_mode,
        scale, stream, d_pos_opt, max_seq_hint);
  }
  return cuda::generic_sdpa_bf16(
      q_rope, k_cache, v_cache, attn_out,
      M, num_heads, kv_heads, head_dim,
      start_pos, cache_cap, window_size, ring_mode,
      scale, stream, d_pos_opt, max_seq_hint);
}

}  // namespace smiddy::runtime
