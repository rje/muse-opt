#include "smiddy/generic_engine.h"

#include "smiddy/generic_ops.h"
#include "smiddy/marlin_sm120.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace smiddy {

namespace {

using cuda::MarlinMode;

void set_err(char* buf, size_t cap, const std::string& msg) {
  if (!buf || cap == 0) return;
  std::snprintf(buf, cap, "%s", msg.c_str());
}

struct LinearProj {
  bool is_nvfp4 = false;
  bool offloaded = false;
  int N = 0;
  int K = 0;
  uint64_t b_bytes = 0;
  uint64_t s_bytes = 0;
  uint64_t bf16_bytes = 0;

  // Device-resident storage (used when !offloaded; w_pts & bias stay resident even if offloaded).
  __nv_bfloat16* w_bf16 = nullptr;
  uint8_t* b = nullptr;
  uint8_t* s = nullptr;
  float* w_pts = nullptr;
  __nv_bfloat16* bias = nullptr;

  // Pinned host storage (used when offloaded == true).
  __nv_bfloat16* h_bf16 = nullptr;
  uint8_t* h_b = nullptr;
  uint8_t* h_s = nullptr;

  void free_all() {
    if (w_bf16) cudaFree(w_bf16);
    if (b) cudaFree(b);
    if (s) cudaFree(s);
    if (w_pts) cudaFree(w_pts);
    if (bias) cudaFree(bias);
    if (h_bf16) cudaFreeHost(h_bf16);
    if (h_b) cudaFreeHost(h_b);
    if (h_s) cudaFreeHost(h_s);
    w_bf16 = nullptr;
    b = s = nullptr;
    w_pts = nullptr;
    bias = nullptr;
    h_bf16 = nullptr;
    h_b = h_s = nullptr;
  }
};

constexpr size_t align256(size_t x) {
  return (x + 255ULL) & ~255ULL;
}

struct MoEBlock {
  bool enabled = false;
  bool is_nvfp4 = false;
  bool offloaded = false;
  bool fused_gate_up = false;
  int E = 0;
  int top_k = 0;
  int H = 0;
  int moe_ffn = 0;

  uint64_t gu_b_bytes = 0;
  uint64_t gu_s_bytes = 0;
  uint64_t dn_b_bytes = 0;
  uint64_t dn_s_bytes = 0;
  uint64_t gu_bf16_bytes = 0;
  uint64_t dn_bf16_bytes = 0;

  // Packed 1-copy per-expert offload layout (used when is_nvfp4 && fused_gate_up && offloaded).
  size_t off_gu_b = 0;
  size_t off_gu_s = 0;
  size_t off_dn_b = 0;
  size_t off_dn_s = 0;
  size_t exp_packed_stride = 0;

  // Router weight [E, H] always resident on GPU.
  __nv_bfloat16* router_w = nullptr;

  // Per-expert tensor scale_2 [E] always resident on GPU when is_nvfp4.
  float* gate_s2 = nullptr;
  float* up_s2 = nullptr;
  float* gate_up_s2 = nullptr;
  float* down_s2 = nullptr;

  // Device-resident contiguous expert slabs (used when !offloaded).
  uint8_t* gate_b = nullptr;
  uint8_t* gate_s = nullptr;
  uint8_t* up_b = nullptr;
  uint8_t* up_s = nullptr;
  uint8_t* gate_up_b = nullptr;
  uint8_t* gate_up_s = nullptr;
  uint8_t* down_b = nullptr;
  uint8_t* down_s = nullptr;
  __nv_bfloat16* gate_bf16 = nullptr;
  __nv_bfloat16* up_bf16 = nullptr;
  __nv_bfloat16* down_bf16 = nullptr;

  // Pinned-host contiguous expert slabs (used when offloaded).
  uint8_t* h_gate_b = nullptr;
  uint8_t* h_gate_s = nullptr;
  uint8_t* h_up_b = nullptr;
  uint8_t* h_up_s = nullptr;
  uint8_t* h_down_b = nullptr;
  uint8_t* h_down_s = nullptr;
  uint8_t* h_exp_packed = nullptr;
  __nv_bfloat16* h_gate_bf16 = nullptr;
  __nv_bfloat16* h_up_bf16 = nullptr;
  __nv_bfloat16* h_down_bf16 = nullptr;

  void free_all() {
    auto fd = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto fh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    fd(router_w);
    fd(gate_s2); fd(up_s2); fd(gate_up_s2); fd(down_s2);
    fd(gate_b); fd(gate_s); fd(up_b); fd(up_s);
    fd(gate_up_b); fd(gate_up_s); fd(down_b); fd(down_s);
    fd(gate_bf16); fd(up_bf16); fd(down_bf16);
    fh(h_gate_b); fh(h_gate_s); fh(h_up_b); fh(h_up_s); fh(h_down_b); fh(h_down_s);
    fh(h_exp_packed);
    fh(h_gate_bf16); fh(h_up_bf16); fh(h_down_bf16);
  }
};

struct LayerWeights {
  bool is_global = false;
  int head_dim = 256;
  int kv_heads = 16;
  int cache_cap = 0;
  int window_size = 0;
  bool ring_mode = false;
  bool k_eq_v = false;
  bool has_fused_qkv = false;
  bool has_fused_gate_up = false;

  __nv_bfloat16* input_ln = nullptr;
  __nv_bfloat16* post_attn_ln = nullptr;
  __nv_bfloat16* pre_ffn_ln = nullptr;
  __nv_bfloat16* post_ffn_ln = nullptr;
  __nv_bfloat16* q_norm = nullptr;
  __nv_bfloat16* k_norm = nullptr;
  float* layer_scalar = nullptr;
  float* inv_freq = nullptr;

  LinearProj q_proj;
  LinearProj k_proj;
  LinearProj v_proj;
  LinearProj qkv_proj;
  LinearProj o_proj;
  LinearProj gate_proj;
  LinearProj up_proj;
  LinearProj gate_up_proj;
  LinearProj down_proj;
  MoEBlock moe;

  __nv_bfloat16* k_cache = nullptr;
  __nv_bfloat16* v_cache = nullptr;

  void free_all() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(input_ln); f(post_attn_ln); f(pre_ffn_ln); f(post_ffn_ln);
    f(q_norm); f(k_norm); f(layer_scalar); f(inv_freq);
    q_proj.free_all();
    k_proj.free_all();
    v_proj.free_all();
    qkv_proj.free_all();
    o_proj.free_all();
    gate_proj.free_all();
    up_proj.free_all();
    gate_up_proj.free_all();
    down_proj.free_all();
    moe.free_all();
    f(k_cache); f(v_cache);
  }
};

__nv_bfloat16* load_bf16_tensor(
    const WeightArchive& ar,
    const std::string& name,
    size_t expected_elems,
    cudaStream_t st,
    char* err_buf,
    size_t err_cap) {
  const TensorInfo* ti = ar.find(name);
  if (!ti) {
    set_err(err_buf, err_cap, "missing BF16 tensor: " + name);
    return nullptr;
  }
  const uint8_t* raw = ar.data_ptr(*ti);
  if (!raw) {
    set_err(err_buf, err_cap, "null data_ptr for: " + name);
    return nullptr;
  }
  size_t out_bytes = expected_elems * sizeof(__nv_bfloat16);
  __nv_bfloat16* d = nullptr;
  if (cudaMalloc(&d, out_bytes) != cudaSuccess) {
    set_err(err_buf, err_cap, "OOM allocating BF16 tensor: " + name);
    return nullptr;
  }
  if (ti->dtype == "F32") {
    if (ti->nbytes != expected_elems * 4) {
      cudaFree(d);
      set_err(err_buf, err_cap, "size mismatch for F32->BF16 tensor: " + name);
      return nullptr;
    }
    std::vector<__nv_bfloat16> tmp(expected_elems);
    const float* fp = reinterpret_cast<const float*>(raw);
    for (size_t i = 0; i < expected_elems; ++i) tmp[i] = __float2bfloat16_rn(fp[i]);
    if (cudaMemcpyAsync(d, tmp.data(), out_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      cudaFree(d);
      set_err(err_buf, err_cap, "H2D copy failed for F32->BF16 tensor: " + name);
      return nullptr;
    }
    return d;
  }
  if (ti->nbytes != out_bytes) {
    cudaFree(d);
    set_err(err_buf, err_cap, "size mismatch for BF16 tensor: " + name);
    return nullptr;
  }
  if (cudaMemcpyAsync(d, raw, out_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
    cudaFree(d);
    set_err(err_buf, err_cap, "H2D copy failed for BF16 tensor: " + name);
    return nullptr;
  }
  return d;
}

__nv_bfloat16* load_bf16_tensor_opt(
    const WeightArchive& ar,
    const std::string& name,
    size_t expected_elems,
    cudaStream_t st,
    bool* ok,
    char* err_buf,
    size_t err_cap) {
  if (!ar.find(name)) {
    *ok = true;
    return nullptr;
  }
  __nv_bfloat16* p = load_bf16_tensor(ar, name, expected_elems, st, err_buf, err_cap);
  *ok = (p != nullptr);
  return p;
}

float* load_scalar_f32_opt(
    const WeightArchive& ar,
    const std::string& name,
    cudaStream_t st,
    bool* ok,
    char* err_buf,
    size_t err_cap) {
  const TensorInfo* ti = ar.find(name);
  if (!ti) {
    *ok = true;
    return nullptr;
  }
  float v = 1.0f;
  const uint8_t* raw = ar.data_ptr(*ti);
  if (raw) {
    if (ti->dtype == "F32" && ti->nbytes == 4) {
      std::memcpy(&v, raw, 4);
    } else if (ti->dtype == "BF16" && ti->nbytes == 2) {
      __nv_bfloat16 b;
      std::memcpy(&b, raw, 2);
      v = __bfloat162float(b);
    }
  }
  float* d = nullptr;
  if (cudaMalloc(&d, sizeof(float)) != cudaSuccess ||
      cudaMemcpyAsync(d, &v, sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
    if (d) cudaFree(d);
    set_err(err_buf, err_cap, "CUDA alloc/copy failed for scalar: " + name);
    *ok = false;
    return nullptr;
  }
  *ok = true;
  return d;
}

uint64_t estimate_proj_bytes(const WeightArchive& ar, const std::string& prefix, int N, int K) {
  if (ar.find(prefix + ".weight_scale_2") != nullptr) {
    return static_cast<uint64_t>(N) * (K / 2) + static_cast<uint64_t>(N) * (K / 16) + 4;
  }
  return static_cast<uint64_t>(N) * K * sizeof(__nv_bfloat16);
}

bool load_linear_proj(
    const WeightArchive& ar,
    const std::string& prefix,
    int N,
    int K,
    bool force_offload,
    uint64_t reserve_bytes,
    uint64_t* resident_bytes,
    uint64_t* offloaded_bytes,
    uint64_t* max_stage_b,
    uint64_t* max_stage_s,
    uint64_t* max_stage_bf16,
    cudaStream_t st,
    LinearProj& out,
    char* err_buf,
    size_t err_cap) {
  out.N = N;
  out.K = K;
  uint64_t est = estimate_proj_bytes(ar, prefix, N, K);
  size_t cur_free = 0, cur_total = 0;
  bool auto_offload = false;
  if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
    if (cur_free < est + reserve_bytes) {
      auto_offload = true;
    }
  }
  out.offloaded = force_offload || auto_offload;

  // Optional 1D bias (kept resident on GPU).
  bool bias_ok = true;
  out.bias = load_bf16_tensor_opt(ar, prefix + ".bias", static_cast<size_t>(N), st, &bias_ok, err_buf, err_cap);
  if (!bias_ok) {
    out.free_all();
    return false;
  }

  std::string err;
  if (ar.find(prefix + ".weight_scale_2") != nullptr) {
    out.is_nvfp4 = true;
    uint64_t q_bytes = static_cast<uint64_t>(N) * (K / 2);
    uint64_t s_bytes = static_cast<uint64_t>(N) * (K / 16);
    out.b_bytes = q_bytes;
    out.s_bytes = s_bytes;
    const uint8_t* qh = ar.require_tensor(prefix + ".weight", q_bytes, &err);
    const uint8_t* sh = ar.require_tensor(prefix + ".weight_scale", s_bytes, &err);
    const uint8_t* s2h = ar.require_tensor(prefix + ".weight_scale_2", 4, &err);
    if (!qh || !sh || !s2h) {
      out.free_all();
      set_err(err_buf, err_cap, "missing ModelOpt NVFP4 tensor for " + prefix + ": " + err);
      return false;
    }
    uint8_t *sq = nullptr, *ss = nullptr, *db = nullptr, *ds = nullptr;
    if (cudaMalloc(&sq, q_bytes) != cudaSuccess ||
        cudaMalloc(&ss, s_bytes) != cudaSuccess ||
        cudaMalloc(&db, q_bytes) != cudaSuccess ||
        cudaMalloc(&ds, s_bytes) != cudaSuccess ||
        cudaMalloc(&out.w_pts, 4) != cudaSuccess) {
      if (sq) cudaFree(sq);
      if (ss) cudaFree(ss);
      if (db) cudaFree(db);
      if (ds) cudaFree(ds);
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating NVFP4 LinearProj: " + prefix);
      return false;
    }
    cudaError_t ce = cudaMemcpyAsync(sq, qh, q_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, sh, s_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.w_pts, s2h, 4, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) {
      ce = cuda::marlin_repack_nvfp4(sq, ss, db, ds, N, K, MarlinMode::W4A16, false, st);
    }
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
    cudaFree(sq);
    cudaFree(ss);
    if (ce != cudaSuccess) {
      cudaFree(db);
      cudaFree(ds);
      out.free_all();
      set_err(err_buf, err_cap, std::string("CUDA error repacking ") + prefix + ": " + cudaGetErrorString(ce));
      return false;
    }
    if (out.offloaded) {
      if (cudaMallocHost(&out.h_b, q_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_s, s_bytes) != cudaSuccess) {
        cudaFree(db);
        cudaFree(ds);
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating pinned host RAM for " + prefix);
        return false;
      }
      ce = cudaMemcpyAsync(out.h_b, db, q_bytes, cudaMemcpyDeviceToHost, st);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.h_s, ds, s_bytes, cudaMemcpyDeviceToHost, st);
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
      cudaFree(db);
      cudaFree(ds);
      if (ce != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, std::string("CUDA D2H offload failed for ") + prefix + ": " + cudaGetErrorString(ce));
        return false;
      }
      *offloaded_bytes += q_bytes + s_bytes;
      *max_stage_b = std::max(*max_stage_b, q_bytes);
      *max_stage_s = std::max(*max_stage_s, s_bytes);
    } else {
      out.b = db;
      out.s = ds;
      *resident_bytes += q_bytes + s_bytes;
    }
    return true;
  }

  // BF16 linear projection.
  out.is_nvfp4 = false;
  size_t elems = static_cast<size_t>(N) * K;
  uint64_t bytes = static_cast<uint64_t>(elems) * sizeof(__nv_bfloat16);
  out.bf16_bytes = bytes;
  if (out.offloaded) {
    const TensorInfo* ti = ar.find(prefix + ".weight");
    if (!ti) {
      out.free_all();
      set_err(err_buf, err_cap, "missing BF16 weight: " + prefix + ".weight");
      return false;
    }
    const uint8_t* raw = ar.data_ptr(*ti);
    if (!raw) {
      out.free_all();
      set_err(err_buf, err_cap, "null data_ptr for: " + prefix + ".weight");
      return false;
    }
    if (cudaMallocHost(&out.h_bf16, bytes) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating pinned host BF16 for " + prefix);
      return false;
    }
    if (ti->dtype == "F32" && ti->nbytes == elems * 4) {
      const float* fp = reinterpret_cast<const float*>(raw);
      for (size_t i = 0; i < elems; ++i) out.h_bf16[i] = __float2bfloat16_rn(fp[i]);
    } else if (ti->nbytes == bytes) {
      std::memcpy(out.h_bf16, raw, bytes);
    } else {
      out.free_all();
      set_err(err_buf, err_cap, "size mismatch for offloaded BF16 weight: " + prefix + ".weight");
      return false;
    }
    *offloaded_bytes += bytes;
    *max_stage_bf16 = std::max(*max_stage_bf16, bytes);
    return true;
  }

  out.w_bf16 = load_bf16_tensor(ar, prefix + ".weight", elems, st, err_buf, err_cap);
  if (!out.w_bf16) {
    out.free_all();
    return false;
  }
  *resident_bytes += bytes;
  return true;
}

// Attempts to fuse 2 or 3 vertically stacked LinearProjs (e.g. gate+up or q+k+v)
// into a single projection. Returns:
//   1  = loaded fused
//   0  = not fusible (caller falls back cleanly to individual projections)
//  -1  = hard error (err_buf populated)
int load_fused_linear_proj(
    const WeightArchive& ar,
    const std::vector<std::string>& prefixes,
    const std::vector<int>& Ns,
    int K,
    bool force_offload,
    bool allow_offload,
    uint64_t reserve_bytes,
    uint64_t* resident_bytes,
    uint64_t* offloaded_bytes,
    uint64_t* max_stage_b,
    uint64_t* max_stage_s,
    uint64_t* max_stage_bf16,
    cudaStream_t st,
    LinearProj& out,
    char* err_buf,
    size_t err_cap) {
  if (prefixes.size() < 2 || prefixes.size() != Ns.size()) return 0;
  int N_total = 0;
  bool any_nvfp4 = false;
  bool all_nvfp4 = true;
  for (size_t i = 0; i < prefixes.size(); ++i) {
    if (ar.find(prefixes[i] + ".bias") != nullptr) return 0;
    bool is_fp4 = (ar.find(prefixes[i] + ".weight_scale_2") != nullptr);
    any_nvfp4 = any_nvfp4 || is_fp4;
    all_nvfp4 = all_nvfp4 && is_fp4;
    N_total += Ns[i];
  }
  if (any_nvfp4 && !all_nvfp4) return 0;

  if (all_nvfp4) {
    if ((N_total % 64) != 0 || (K % 64) != 0) return 0;
    std::string err;
    const uint8_t* ref_s2 = ar.require_tensor(prefixes[0] + ".weight_scale_2", 4, &err);
    if (!ref_s2) return 0;
    for (size_t i = 1; i < prefixes.size(); ++i) {
      const uint8_t* s2i = ar.require_tensor(prefixes[i] + ".weight_scale_2", 4, &err);
      if (!s2i || std::memcmp(ref_s2, s2i, 4) != 0) return 0;
    }
    uint64_t q_bytes = uint64_t(N_total) * (K / 2);
    uint64_t s_bytes = uint64_t(N_total) * (K / 16);
    uint64_t est = q_bytes + s_bytes + 4;
    size_t cur_free = 0, cur_total = 0;
    bool auto_offload = false;
    if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
      if (cur_free < est + reserve_bytes) auto_offload = true;
    }
    bool offloaded = force_offload || auto_offload;
    if (offloaded && (!allow_offload || est > 256ULL * 1024 * 1024)) return 0;

    std::vector<uint8_t> q_cat(q_bytes);
    std::vector<uint8_t> s_cat(s_bytes);
    size_t q_off = 0, s_off = 0;
    for (size_t i = 0; i < prefixes.size(); ++i) {
      uint64_t qi = uint64_t(Ns[i]) * (K / 2);
      uint64_t si = uint64_t(Ns[i]) * (K / 16);
      const uint8_t* qh = ar.require_tensor(prefixes[i] + ".weight", qi, &err);
      const uint8_t* sh = ar.require_tensor(prefixes[i] + ".weight_scale", si, &err);
      if (!qh || !sh) return 0;
      std::memcpy(q_cat.data() + q_off, qh, qi);
      std::memcpy(s_cat.data() + s_off, sh, si);
      q_off += qi;
      s_off += si;
    }
    out.is_nvfp4 = true;
    out.offloaded = offloaded;
    out.N = N_total;
    out.K = K;
    out.b_bytes = q_bytes;
    out.s_bytes = s_bytes;
    uint8_t *sq = nullptr, *ss = nullptr, *db = nullptr, *ds = nullptr;
    if (cudaMalloc(&sq, q_bytes) != cudaSuccess ||
        cudaMalloc(&ss, s_bytes) != cudaSuccess ||
        cudaMalloc(&db, q_bytes) != cudaSuccess ||
        cudaMalloc(&ds, s_bytes) != cudaSuccess ||
        cudaMalloc(&out.w_pts, 4) != cudaSuccess) {
      if (sq) cudaFree(sq);
      if (ss) cudaFree(ss);
      if (db) cudaFree(db);
      if (ds) cudaFree(ds);
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating fused NVFP4 LinearProj: " + prefixes[0]);
      return -1;
    }
    cudaError_t ce = cudaMemcpyAsync(sq, q_cat.data(), q_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, s_cat.data(), s_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.w_pts, ref_s2, 4, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) {
      ce = cuda::marlin_repack_nvfp4(sq, ss, db, ds, N_total, K, MarlinMode::W4A16, false, st);
    }
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
    cudaFree(sq);
    cudaFree(ss);
    if (ce != cudaSuccess) {
      cudaFree(db);
      cudaFree(ds);
      out.free_all();
      set_err(err_buf, err_cap, std::string("CUDA error repacking fused ") + prefixes[0] + ": " + cudaGetErrorString(ce));
      return -1;
    }
    if (offloaded) {
      if (cudaMallocHost(&out.h_b, q_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_s, s_bytes) != cudaSuccess) {
        cudaFree(db);
        cudaFree(ds);
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating pinned host RAM for fused " + prefixes[0]);
        return -1;
      }
      ce = cudaMemcpyAsync(out.h_b, db, q_bytes, cudaMemcpyDeviceToHost, st);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.h_s, ds, s_bytes, cudaMemcpyDeviceToHost, st);
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
      cudaFree(db);
      cudaFree(ds);
      if (ce != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, std::string("CUDA D2H failed for fused ") + prefixes[0] + ": " + cudaGetErrorString(ce));
        return -1;
      }
      *offloaded_bytes += q_bytes + s_bytes;
      *max_stage_b = std::max(*max_stage_b, q_bytes);
      *max_stage_s = std::max(*max_stage_s, s_bytes);
    } else {
      out.b = db;
      out.s = ds;
      *resident_bytes += q_bytes + s_bytes;
    }
    return 1;
  }

  // BF16 fusion path.
  uint64_t total_bytes = uint64_t(N_total) * K * sizeof(__nv_bfloat16);
  size_t cur_free = 0, cur_total = 0;
  bool auto_offload = false;
  if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
    if (cur_free < total_bytes + reserve_bytes) auto_offload = true;
  }
  bool offloaded = force_offload || auto_offload;
  if (offloaded && (!allow_offload || total_bytes > 256ULL * 1024 * 1024)) return 0;

  for (size_t i = 0; i < prefixes.size(); ++i) {
    const TensorInfo* ti = ar.find(prefixes[i] + ".weight");
    if (!ti || !ar.data_ptr(*ti)) return 0;
    size_t elems = size_t(Ns[i]) * K;
    if (!((ti->dtype == "BF16" && ti->nbytes == elems * 2) ||
          (ti->dtype == "F32" && ti->nbytes == elems * 4))) {
      return 0;
    }
  }
  out.is_nvfp4 = false;
  out.offloaded = offloaded;
  out.N = N_total;
  out.K = K;
  out.bf16_bytes = total_bytes;
  if (offloaded) {
    if (cudaMallocHost(&out.h_bf16, total_bytes) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating pinned host BF16 for fused " + prefixes[0]);
      return -1;
    }
    size_t elem_off = 0;
    for (size_t i = 0; i < prefixes.size(); ++i) {
      const TensorInfo* ti = ar.find(prefixes[i] + ".weight");
      const uint8_t* raw = ar.data_ptr(*ti);
      size_t elems = size_t(Ns[i]) * K;
      if (ti->dtype == "F32") {
        const float* fp = reinterpret_cast<const float*>(raw);
        for (size_t j = 0; j < elems; ++j) out.h_bf16[elem_off + j] = __float2bfloat16_rn(fp[j]);
      } else {
        std::memcpy(out.h_bf16 + elem_off, raw, elems * 2);
      }
      elem_off += elems;
    }
    *offloaded_bytes += total_bytes;
    *max_stage_bf16 = std::max(*max_stage_bf16, total_bytes);
    return 1;
  }

  std::vector<__nv_bfloat16> cat(size_t(N_total) * K);
  size_t elem_off = 0;
  for (size_t i = 0; i < prefixes.size(); ++i) {
    const TensorInfo* ti = ar.find(prefixes[i] + ".weight");
    const uint8_t* raw = ar.data_ptr(*ti);
    size_t elems = size_t(Ns[i]) * K;
    if (ti->dtype == "F32") {
      const float* fp = reinterpret_cast<const float*>(raw);
      for (size_t j = 0; j < elems; ++j) cat[elem_off + j] = __float2bfloat16_rn(fp[j]);
    } else {
      std::memcpy(cat.data() + elem_off, raw, elems * 2);
    }
    elem_off += elems;
  }
  if (cudaMalloc(&out.w_bf16, total_bytes) != cudaSuccess ||
      cudaMemcpyAsync(out.w_bf16, cat.data(), total_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    out.free_all();
    set_err(err_buf, err_cap, "OOM/H2D failed for fused BF16 " + prefixes[0]);
    return -1;
  }
  *resident_bytes += total_bytes;
  return 1;
}

bool load_moe_block(
    const WeightArchive& ar,
    const std::string& layer_pfx,
    int E,
    int top_k,
    int H,
    int moe_ffn,
    bool force_offload,
    uint64_t reserve_bytes,
    uint64_t* resident_bytes,
    uint64_t* offloaded_bytes,
    uint64_t* max_stage_b,
    uint64_t* max_stage_s,
    uint64_t* max_stage_bf16,
    uint64_t* max_exp_packed_stride,
    bool* need_unfused_dma,
    cudaStream_t st,
    MoEBlock& out,
    char* err_buf,
    size_t err_cap) {
  out.enabled = true;
  out.E = E;
  out.top_k = top_k;
  out.H = H;
  out.moe_ffn = moe_ffn;

  out.router_w = load_bf16_tensor(ar, layer_pfx + ".mlp.gate.weight", size_t(E) * H, st, err_buf, err_cap);
  if (!out.router_w) {
    out.free_all();
    return false;
  }
  *resident_bytes += uint64_t(E) * H * sizeof(__nv_bfloat16);

  const std::string e0_pfx = layer_pfx + ".mlp.experts.0";
  out.is_nvfp4 = (ar.find(e0_pfx + ".gate_proj.weight_scale_2") != nullptr);

  if (out.is_nvfp4) {
    // Check if every expert's gate_proj and up_proj share bit-identical weight_scale_2.
    bool can_fuse = ((moe_ffn % 64) == 0) && ((H % 64) == 0);
    if (can_fuse) {
      std::string serr;
      for (int e = 0; e < E; ++e) {
        std::string ep = layer_pfx + ".mlp.experts." + std::to_string(e);
        const uint8_t* sg = ar.require_tensor(ep + ".gate_proj.weight_scale_2", 4, &serr);
        const uint8_t* su = ar.require_tensor(ep + ".up_proj.weight_scale_2", 4, &serr);
        if (!sg || !su || std::memcmp(sg, su, 4) != 0) {
          can_fuse = false;
          break;
        }
      }
    }
    out.fused_gate_up = can_fuse;

    uint64_t single_gu_b = uint64_t(moe_ffn) * (H / 2);
    uint64_t single_gu_s = uint64_t(moe_ffn) * (H / 16);
    out.gu_b_bytes = out.fused_gate_up ? (2ULL * single_gu_b) : single_gu_b;
    out.gu_s_bytes = out.fused_gate_up ? (2ULL * single_gu_s) : single_gu_s;
    out.dn_b_bytes = uint64_t(H) * (moe_ffn / 2);
    out.dn_s_bytes = uint64_t(H) * (moe_ffn / 16);
    uint64_t total_slab = uint64_t(E) * (2ULL * (single_gu_b + single_gu_s) + out.dn_b_bytes + out.dn_s_bytes);
    size_t cur_free = 0, cur_total = 0;
    bool auto_offload = false;
    if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
      if (cur_free < total_slab + reserve_bytes) auto_offload = true;
    }
    out.offloaded = force_offload || auto_offload;

    if (out.fused_gate_up) {
      if (cudaMalloc(&out.gate_up_s2, size_t(E) * 4) != cudaSuccess ||
          cudaMalloc(&out.down_s2, size_t(E) * 4) != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating fused MoE scale_2 vectors for " + layer_pfx);
        return false;
      }
      if (out.offloaded) {
        out.off_gu_b = 0;
        out.off_gu_s = align256(out.gu_b_bytes);
        out.off_dn_b = align256(out.off_gu_s + out.gu_s_bytes);
        out.off_dn_s = align256(out.off_dn_b + out.dn_b_bytes);
        out.exp_packed_stride = align256(out.off_dn_s + out.dn_s_bytes);
        if (cudaMallocHost(&out.h_exp_packed, uint64_t(E) * out.exp_packed_stride) != cudaSuccess) {
          out.free_all();
          set_err(err_buf, err_cap, "OOM allocating packed pinned host MoE slab for " + layer_pfx);
          return false;
        }
      } else {
        if (cudaMalloc(&out.gate_up_b, uint64_t(E) * out.gu_b_bytes) != cudaSuccess ||
            cudaMalloc(&out.gate_up_s, uint64_t(E) * out.gu_s_bytes) != cudaSuccess ||
            cudaMalloc(&out.down_b, uint64_t(E) * out.dn_b_bytes) != cudaSuccess ||
            cudaMalloc(&out.down_s, uint64_t(E) * out.dn_s_bytes) != cudaSuccess) {
          out.free_all();
          set_err(err_buf, err_cap, "OOM allocating fused GPU MoE slabs for " + layer_pfx);
          return false;
        }
      }

      uint64_t max_q = std::max(out.gu_b_bytes, out.dn_b_bytes);
      uint64_t max_s = std::max(out.gu_s_bytes, out.dn_s_bytes);
      uint8_t *sq = nullptr, *ss = nullptr, *db = nullptr, *ds = nullptr;
      if (cudaMalloc(&sq, max_q) != cudaSuccess || cudaMalloc(&ss, max_s) != cudaSuccess ||
          (out.offloaded && (cudaMalloc(&db, max_q) != cudaSuccess || cudaMalloc(&ds, max_s) != cudaSuccess))) {
        if (sq) cudaFree(sq);
        if (ss) cudaFree(ss);
        if (db) cudaFree(db);
        if (ds) cudaFree(ds);
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating transient MoE repack scratch for " + layer_pfx);
        return false;
      }
      std::vector<uint8_t> gu_q_cat(out.gu_b_bytes), gu_s_cat(out.gu_s_bytes);
      std::vector<float> s2_gu(E), s2_d(E);
      std::string err;
      bool ok = true;
      for (int e = 0; e < E && ok; ++e) {
        std::string ep = layer_pfx + ".mlp.experts." + std::to_string(e);
        size_t es = static_cast<size_t>(e);
        const uint8_t* gq = ar.require_tensor(ep + ".gate_proj.weight", single_gu_b, &err);
        const uint8_t* gs = ar.require_tensor(ep + ".gate_proj.weight_scale", single_gu_s, &err);
        const uint8_t* gs2 = ar.require_tensor(ep + ".gate_proj.weight_scale_2", 4, &err);
        const uint8_t* uq = ar.require_tensor(ep + ".up_proj.weight", single_gu_b, &err);
        const uint8_t* us = ar.require_tensor(ep + ".up_proj.weight_scale", single_gu_s, &err);
        const uint8_t* dq = ar.require_tensor(ep + ".down_proj.weight", out.dn_b_bytes, &err);
        const uint8_t* ds_h = ar.require_tensor(ep + ".down_proj.weight_scale", out.dn_s_bytes, &err);
        const uint8_t* ds2 = ar.require_tensor(ep + ".down_proj.weight_scale_2", 4, &err);
        if (!gq || !gs || !gs2 || !uq || !us || !dq || !ds_h || !ds2) {
          set_err(err_buf, err_cap, "missing fused MoE NVFP4 tensor for " + ep + ": " + err);
          ok = false;
          break;
        }
        std::memcpy(&s2_gu[e], gs2, 4);
        std::memcpy(&s2_d[e], ds2, 4);
        std::memcpy(gu_q_cat.data(), gq, single_gu_b);
        std::memcpy(gu_q_cat.data() + single_gu_b, uq, single_gu_b);
        std::memcpy(gu_s_cat.data(), gs, single_gu_s);
        std::memcpy(gu_s_cat.data() + single_gu_s, us, single_gu_s);

        cudaError_t ce = cudaMemcpyAsync(sq, gu_q_cat.data(), out.gu_b_bytes, cudaMemcpyHostToDevice, st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, gu_s_cat.data(), out.gu_s_bytes, cudaMemcpyHostToDevice, st);
        uint8_t* rb = out.offloaded ? db : (out.gate_up_b + es * out.gu_b_bytes);
        uint8_t* rs = out.offloaded ? ds : (out.gate_up_s + es * out.gu_s_bytes);
        if (ce == cudaSuccess) ce = cuda::marlin_repack_nvfp4(sq, ss, rb, rs, 2 * moe_ffn, H, MarlinMode::W4A16, false, st);
        if (ce == cudaSuccess && out.offloaded) {
          uint8_t* rec = out.h_exp_packed + es * out.exp_packed_stride;
          ce = cudaMemcpyAsync(rec + out.off_gu_b, rb, out.gu_b_bytes, cudaMemcpyDeviceToHost, st);
          if (ce == cudaSuccess) ce = cudaMemcpyAsync(rec + out.off_gu_s, rs, out.gu_s_bytes, cudaMemcpyDeviceToHost, st);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);

        if (ce == cudaSuccess) ce = cudaMemcpyAsync(sq, dq, out.dn_b_bytes, cudaMemcpyHostToDevice, st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, ds_h, out.dn_s_bytes, cudaMemcpyHostToDevice, st);
        rb = out.offloaded ? db : (out.down_b + es * out.dn_b_bytes);
        rs = out.offloaded ? ds : (out.down_s + es * out.dn_s_bytes);
        if (ce == cudaSuccess) ce = cuda::marlin_repack_nvfp4(sq, ss, rb, rs, H, moe_ffn, MarlinMode::W4A16, false, st);
        if (ce == cudaSuccess && out.offloaded) {
          uint8_t* rec = out.h_exp_packed + es * out.exp_packed_stride;
          ce = cudaMemcpyAsync(rec + out.off_dn_b, rb, out.dn_b_bytes, cudaMemcpyDeviceToHost, st);
          if (ce == cudaSuccess) ce = cudaMemcpyAsync(rec + out.off_dn_s, rs, out.dn_s_bytes, cudaMemcpyDeviceToHost, st);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
        if (ce != cudaSuccess) {
          set_err(err_buf, err_cap, std::string("CUDA error repacking fused MoE ") + ep + ": " + cudaGetErrorString(ce));
          ok = false;
        }
      }
      cudaFree(sq);
      cudaFree(ss);
      if (db) cudaFree(db);
      if (ds) cudaFree(ds);
      if (!ok) {
        out.free_all();
        return false;
      }
      if (cudaMemcpyAsync(out.gate_up_s2, s2_gu.data(), size_t(E) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(out.down_s2, s2_d.data(), size_t(E) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, "CUDA error uploading fused MoE scale_2 vectors for " + layer_pfx);
        return false;
      }
      if (out.offloaded) {
        *offloaded_bytes += total_slab;
        *max_stage_b = std::max(*max_stage_b, max_q);
        *max_stage_s = std::max(*max_stage_s, max_s);
        *max_exp_packed_stride = std::max(*max_exp_packed_stride, uint64_t(out.exp_packed_stride));
      } else {
        *resident_bytes += total_slab;
      }
      return true;
    }

    // Unfused fallback path.
    if (cudaMalloc(&out.gate_s2, size_t(E) * 4) != cudaSuccess ||
        cudaMalloc(&out.up_s2, size_t(E) * 4) != cudaSuccess ||
        cudaMalloc(&out.down_s2, size_t(E) * 4) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating MoE scale_2 vectors for " + layer_pfx);
      return false;
    }
    if (out.offloaded) {
      *need_unfused_dma = true;
      if (cudaMallocHost(&out.h_gate_b, uint64_t(E) * out.gu_b_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_gate_s, uint64_t(E) * out.gu_s_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_up_b, uint64_t(E) * out.gu_b_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_up_s, uint64_t(E) * out.gu_s_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_down_b, uint64_t(E) * out.dn_b_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_down_s, uint64_t(E) * out.dn_s_bytes) != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating pinned host MoE slabs for " + layer_pfx);
        return false;
      }
    } else {
      if (cudaMalloc(&out.gate_b, uint64_t(E) * out.gu_b_bytes) != cudaSuccess ||
          cudaMalloc(&out.gate_s, uint64_t(E) * out.gu_s_bytes) != cudaSuccess ||
          cudaMalloc(&out.up_b, uint64_t(E) * out.gu_b_bytes) != cudaSuccess ||
          cudaMalloc(&out.up_s, uint64_t(E) * out.gu_s_bytes) != cudaSuccess ||
          cudaMalloc(&out.down_b, uint64_t(E) * out.dn_b_bytes) != cudaSuccess ||
          cudaMalloc(&out.down_s, uint64_t(E) * out.dn_s_bytes) != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating GPU MoE slabs for " + layer_pfx);
        return false;
      }
    }

    // Reuse a single transient GPU scratch set across all experts in this layer.
    uint64_t max_q = std::max(out.gu_b_bytes, out.dn_b_bytes);
    uint64_t max_s = std::max(out.gu_s_bytes, out.dn_s_bytes);
    uint8_t *sq = nullptr, *ss = nullptr, *db = nullptr, *ds = nullptr;
    if (cudaMalloc(&sq, max_q) != cudaSuccess || cudaMalloc(&ss, max_s) != cudaSuccess ||
        (out.offloaded && (cudaMalloc(&db, max_q) != cudaSuccess || cudaMalloc(&ds, max_s) != cudaSuccess))) {
      if (sq) cudaFree(sq);
      if (ss) cudaFree(ss);
      if (db) cudaFree(db);
      if (ds) cudaFree(ds);
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating transient MoE repack scratch for " + layer_pfx);
      return false;
    }

    std::vector<float> s2_g(E), s2_u(E), s2_d(E);
    std::string err;
    cudaError_t ce = cudaSuccess;
    auto repack_one = [&](const std::string& pfx, int N, int K, uint64_t qb, uint64_t sb,
                          uint8_t* dst_dev, uint8_t* dst_s_dev, uint8_t* dst_host, uint8_t* dst_s_host,
                          float* out_s2) -> bool {
      const uint8_t* qh = ar.require_tensor(pfx + ".weight", qb, &err);
      const uint8_t* sh = ar.require_tensor(pfx + ".weight_scale", sb, &err);
      const uint8_t* s2h = ar.require_tensor(pfx + ".weight_scale_2", 4, &err);
      if (!qh || !sh || !s2h) {
        set_err(err_buf, err_cap, "missing MoE NVFP4 tensor for " + pfx + ": " + err);
        return false;
      }
      std::memcpy(out_s2, s2h, 4);
      ce = cudaMemcpyAsync(sq, qh, qb, cudaMemcpyHostToDevice, st);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, sh, sb, cudaMemcpyHostToDevice, st);
      uint8_t* rep_b = out.offloaded ? db : dst_dev;
      uint8_t* rep_s = out.offloaded ? ds : dst_s_dev;
      if (ce == cudaSuccess) ce = cuda::marlin_repack_nvfp4(sq, ss, rep_b, rep_s, N, K, MarlinMode::W4A16, false, st);
      if (ce == cudaSuccess && out.offloaded) {
        ce = cudaMemcpyAsync(dst_host, rep_b, qb, cudaMemcpyDeviceToHost, st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(dst_s_host, rep_s, sb, cudaMemcpyDeviceToHost, st);
      }
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
      if (ce != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("CUDA error repacking MoE ") + pfx + ": " + cudaGetErrorString(ce));
        return false;
      }
      return true;
    };

    bool ok = true;
    for (int e = 0; e < E && ok; ++e) {
      std::string ep = layer_pfx + ".mlp.experts." + std::to_string(e);
      size_t e_sz = static_cast<size_t>(e);
      ok = repack_one(ep + ".gate_proj", moe_ffn, H, out.gu_b_bytes, out.gu_s_bytes,
                      out.gate_b ? out.gate_b + e_sz * out.gu_b_bytes : nullptr,
                      out.gate_s ? out.gate_s + e_sz * out.gu_s_bytes : nullptr,
                      out.h_gate_b ? out.h_gate_b + e_sz * out.gu_b_bytes : nullptr,
                      out.h_gate_s ? out.h_gate_s + e_sz * out.gu_s_bytes : nullptr,
                      &s2_g[e]) &&
           repack_one(ep + ".up_proj", moe_ffn, H, out.gu_b_bytes, out.gu_s_bytes,
                      out.up_b ? out.up_b + e_sz * out.gu_b_bytes : nullptr,
                      out.up_s ? out.up_s + e_sz * out.gu_s_bytes : nullptr,
                      out.h_up_b ? out.h_up_b + e_sz * out.gu_b_bytes : nullptr,
                      out.h_up_s ? out.h_up_s + e_sz * out.gu_s_bytes : nullptr,
                      &s2_u[e]) &&
           repack_one(ep + ".down_proj", H, moe_ffn, out.dn_b_bytes, out.dn_s_bytes,
                      out.down_b ? out.down_b + e_sz * out.dn_b_bytes : nullptr,
                      out.down_s ? out.down_s + e_sz * out.dn_s_bytes : nullptr,
                      out.h_down_b ? out.h_down_b + e_sz * out.dn_b_bytes : nullptr,
                      out.h_down_s ? out.h_down_s + e_sz * out.dn_s_bytes : nullptr,
                      &s2_d[e]);
    }
    cudaFree(sq);
    cudaFree(ss);
    if (db) cudaFree(db);
    if (ds) cudaFree(ds);
    if (!ok) {
      out.free_all();
      return false;
    }
    if (cudaMemcpyAsync(out.gate_s2, s2_g.data(), size_t(E) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(out.up_s2, s2_u.data(), size_t(E) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(out.down_s2, s2_d.data(), size_t(E) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "CUDA error uploading MoE scale_2 vectors for " + layer_pfx);
      return false;
    }
    if (out.offloaded) {
      *offloaded_bytes += total_slab;
      *max_stage_b = std::max(*max_stage_b, max_q);
      *max_stage_s = std::max(*max_stage_s, max_s);
    } else {
      *resident_bytes += total_slab;
    }
    return true;
  }

  // BF16 MoE expert slabs.
  out.gu_bf16_bytes = uint64_t(moe_ffn) * H * sizeof(__nv_bfloat16);
  out.dn_bf16_bytes = uint64_t(H) * moe_ffn * sizeof(__nv_bfloat16);
  uint64_t total_slab = uint64_t(E) * (2ULL * out.gu_bf16_bytes + out.dn_bf16_bytes);
  size_t cur_free = 0, cur_total = 0;
  bool auto_offload = false;
  if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
    if (cur_free < total_slab + reserve_bytes) auto_offload = true;
  }
  out.offloaded = force_offload || auto_offload;

  if (out.offloaded) {
    if (cudaMallocHost(&out.h_gate_bf16, uint64_t(E) * out.gu_bf16_bytes) != cudaSuccess ||
        cudaMallocHost(&out.h_up_bf16, uint64_t(E) * out.gu_bf16_bytes) != cudaSuccess ||
        cudaMallocHost(&out.h_down_bf16, uint64_t(E) * out.dn_bf16_bytes) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating pinned host BF16 MoE slabs for " + layer_pfx);
      return false;
    }
  } else {
    if (cudaMalloc(&out.gate_bf16, uint64_t(E) * out.gu_bf16_bytes) != cudaSuccess ||
        cudaMalloc(&out.up_bf16, uint64_t(E) * out.gu_bf16_bytes) != cudaSuccess ||
        cudaMalloc(&out.down_bf16, uint64_t(E) * out.dn_bf16_bytes) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating GPU BF16 MoE slabs for " + layer_pfx);
      return false;
    }
  }
  std::string err;
  auto copy_bf16 = [&](const std::string& name, uint64_t bytes, __nv_bfloat16* d_dst, __nv_bfloat16* h_dst) -> bool {
    const uint8_t* raw = ar.require_tensor(name, bytes, &err);
    if (!raw) {
      set_err(err_buf, err_cap, "missing BF16 MoE tensor " + name + ": " + err);
      return false;
    }
    if (out.offloaded) {
      std::memcpy(h_dst, raw, bytes);
    } else if (cudaMemcpyAsync(d_dst, raw, bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
      set_err(err_buf, err_cap, "CUDA H2D failed for BF16 MoE tensor " + name);
      return false;
    }
    return true;
  };
  bool ok = true;
  for (int e = 0; e < E && ok; ++e) {
    std::string ep = layer_pfx + ".mlp.experts." + std::to_string(e);
    size_t gu_off = static_cast<size_t>(e) * (size_t(moe_ffn) * H);
    size_t dn_off = static_cast<size_t>(e) * (size_t(H) * moe_ffn);
    ok = copy_bf16(ep + ".gate_proj.weight", out.gu_bf16_bytes, out.gate_bf16 ? out.gate_bf16 + gu_off : nullptr, out.h_gate_bf16 ? out.h_gate_bf16 + gu_off : nullptr) &&
         copy_bf16(ep + ".up_proj.weight", out.gu_bf16_bytes, out.up_bf16 ? out.up_bf16 + gu_off : nullptr, out.h_up_bf16 ? out.h_up_bf16 + gu_off : nullptr) &&
         copy_bf16(ep + ".down_proj.weight", out.dn_bf16_bytes, out.down_bf16 ? out.down_bf16 + dn_off : nullptr, out.h_down_bf16 ? out.h_down_bf16 + dn_off : nullptr);
  }
  if (!ok || (!out.offloaded && cudaStreamSynchronize(st) != cudaSuccess)) {
    out.free_all();
    return false;
  }
  if (out.offloaded) {
    *offloaded_bytes += total_slab;
    *max_stage_bf16 = std::max(*max_stage_bf16, std::max(out.gu_bf16_bytes, out.dn_bf16_bytes));
  } else {
    *resident_bytes += total_slab;
  }
  return true;
}

int32_t sample_logits_host(
    std::vector<float>& logits,
    const SmiddySampleParams& sp,
    std::mt19937_64& rng) {
  int V = static_cast<int>(logits.size());
  float inv_t = 1.0f / sp.temperature;
  for (int i = 0; i < V; ++i) logits[i] *= inv_t;

  int k = (sp.top_k > 0) ? std::min(std::min(sp.top_k, 64), V) : std::min(256, V);
  std::vector<int> idx(V);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return logits[a] > logits[b]; });

  float max_l = logits[idx[0]];
  std::vector<double> probs(k);
  double sum = 0.0;
  for (int i = 0; i < k; ++i) {
    double p = std::exp(static_cast<double>(logits[idx[i]] - max_l));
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
    if (acc >= r) return idx[i];
  }
  return idx[keep - 1];
}

}  // namespace

struct GenericEngine::Impl {
  WeightArchive archive;
  ModelConfig mc;
  SmiddyEngineConfig cfg{};
  cudaStream_t stream = nullptr;

  bool use_geglu = false;
  __nv_bfloat16* embed_tokens = nullptr;
  LinearProj lm_head_proj;
  bool has_untied_head = false;
  __nv_bfloat16* final_norm = nullptr;
  std::vector<LayerWeights> layers;

  // Reusable device staging buffers for offloaded projections.
  uint8_t* d_stage_b = nullptr;
  uint8_t* d_stage_s = nullptr;
  __nv_bfloat16* d_stage_bf16 = nullptr;

  // Double-buffered async DMA stream & staging slots for offloaded NVFP4 MoE experts.
  cudaStream_t dma_stream = nullptr;
  cudaEvent_t dma_ready_ev[2] = {nullptr, nullptr};
  cudaEvent_t dma_done_ev[2] = {nullptr, nullptr};
  uint8_t* d_exp_packed[2] = {nullptr, nullptr};
  uint8_t* d_exp_b[2][3] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
  uint8_t* d_exp_s[2][3] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};

  // Scratch buffers sized for kChunkM
  static constexpr int kChunkM = 64;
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
  __nv_bfloat16* logits_bf16 = nullptr;
  float* logits_f32 = nullptr;
  int32_t* d_toks = nullptr;
  int32_t* d_argmax = nullptr;
  std::vector<float> h_logits;

  // MoE scratch buffers (allocated only when mc.num_experts > 0).
  int max_E = 0;
  int max_top_k = 0;
  __nv_bfloat16* router_logits_bf16 = nullptr;
  int32_t* d_topk_ids = nullptr;
  float* d_topk_weights = nullptr;
  int32_t* d_exp_row_ids = nullptr;
  float* d_exp_weights = nullptr;
  __nv_bfloat16* exp_in_buf = nullptr;
  __nv_bfloat16* exp_out_buf = nullptr;
  int32_t* h_topk_ids_pin = nullptr;
  float* h_topk_weights_pin = nullptr;
  std::vector<int32_t> h_topk_ids;
  std::vector<float> h_topk_weights;

  int max_q_dim = 0;
  int max_kv_dim = 0;
  int max_ffn = 0;

  ~Impl() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(embed_tokens);
    lm_head_proj.free_all();
    f(final_norm);
    for (auto& L : layers) L.free_all();
    f(d_stage_b); f(d_stage_s); f(d_stage_bf16);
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
    f(x); f(h); f(qkv_buf); f(q_buf); f(q_rope); f(k_buf); f(v_buf);
    f(attn_out); f(o_out); f(gate_buf); f(up_buf); f(mid_buf); f(mlp_out);
    f(logits_bf16); f(logits_f32); f(d_toks); f(d_argmax);
    f(router_logits_bf16); f(d_topk_ids); f(d_topk_weights);
    f(d_exp_row_ids); f(d_exp_weights); f(exp_in_buf); f(exp_out_buf);
    if (stream) cudaStreamDestroy(stream);
  }

  cudaError_t run_expert_proj(
      const MoEBlock& moe,
      int e,
      int kind,  // 0=gate, 1=up, 2=down, 3=fused gate_up
      const __nv_bfloat16* in,
      __nv_bfloat16* out,
      int M) {
    int N = (kind == 2) ? moe.H : (kind == 3 ? 2 * moe.moe_ffn : moe.moe_ffn);
    int K = (kind == 2) ? moe.moe_ffn : moe.H;
    size_t e_sz = static_cast<size_t>(e);
    if (moe.is_nvfp4) {
      uint64_t qb = (kind == 2) ? moe.dn_b_bytes : moe.gu_b_bytes;
      uint64_t sb = (kind == 2) ? moe.dn_s_bytes : moe.gu_s_bytes;
      const float* w_pts = (kind == 3 ? moe.gate_up_s2 : ((kind == 0) ? moe.gate_s2 : (kind == 1) ? moe.up_s2 : moe.down_s2)) + e_sz;
      const uint8_t* b_ptr = nullptr;
      const uint8_t* s_ptr = nullptr;
      if (moe.offloaded) {
        const uint8_t* hb = nullptr;
        const uint8_t* hs = nullptr;
        if (moe.fused_gate_up) {
          const uint8_t* rec = moe.h_exp_packed + e_sz * moe.exp_packed_stride;
          hb = rec + ((kind == 2) ? moe.off_dn_b : moe.off_gu_b);
          hs = rec + ((kind == 2) ? moe.off_dn_s : moe.off_gu_s);
        } else {
          hb = ((kind == 0) ? moe.h_gate_b : (kind == 1) ? moe.h_up_b : moe.h_down_b) + e_sz * qb;
          hs = ((kind == 0) ? moe.h_gate_s : (kind == 1) ? moe.h_up_s : moe.h_down_s) + e_sz * sb;
        }
        cudaError_t ce = cudaMemcpyAsync(d_stage_b, hb, qb, cudaMemcpyHostToDevice, stream);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_stage_s, hs, sb, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) return ce;
        b_ptr = d_stage_b;
        s_ptr = d_stage_s;
      } else {
        b_ptr = (kind == 3 ? moe.gate_up_b : ((kind == 0) ? moe.gate_b : (kind == 1) ? moe.up_b : moe.down_b)) + e_sz * qb;
        s_ptr = (kind == 3 ? moe.gate_up_s : ((kind == 0) ? moe.gate_s : (kind == 1) ? moe.up_s : moe.down_s)) + e_sz * sb;
      }
      return cuda::marlin_w4a16_linear(
          in, reinterpret_cast<const uint4*>(b_ptr), reinterpret_cast<const uint4*>(s_ptr),
          w_pts, false, out, M, N, K, stream, -1);
    }
    uint64_t bytes = (kind == 2) ? moe.dn_bf16_bytes : moe.gu_bf16_bytes;
    size_t elem_off = e_sz * (static_cast<size_t>(N) * K);
    const __nv_bfloat16* w_ptr = nullptr;
    if (moe.offloaded) {
      const __nv_bfloat16* hw = ((kind == 0) ? moe.h_gate_bf16 : (kind == 1) ? moe.h_up_bf16 : moe.h_down_bf16) + elem_off;
      cudaError_t ce = cudaMemcpyAsync(d_stage_bf16, hw, bytes, cudaMemcpyHostToDevice, stream);
      if (ce != cudaSuccess) return ce;
      w_ptr = d_stage_bf16;
    } else {
      w_ptr = ((kind == 0) ? moe.gate_bf16 : (kind == 1) ? moe.up_bf16 : moe.down_bf16) + elem_off;
    }
    return cuda::generic_bf16_linear(in, w_ptr, out, M, N, K, stream);
  }

  cudaError_t run_linear(const LinearProj& proj, const __nv_bfloat16* in, __nv_bfloat16* out, int M) {
    cudaError_t ce = cudaSuccess;
    if (proj.is_nvfp4) {
      const uint8_t* b_ptr = proj.b;
      const uint8_t* s_ptr = proj.s;
      if (proj.offloaded) {
        ce = cudaMemcpyAsync(d_stage_b, proj.h_b, proj.b_bytes, cudaMemcpyHostToDevice, stream);
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(d_stage_s, proj.h_s, proj.s_bytes, cudaMemcpyHostToDevice, stream);
        }
        if (ce != cudaSuccess) return ce;
        b_ptr = d_stage_b;
        s_ptr = d_stage_s;
      }
      ce = cuda::marlin_w4a16_linear(
          in,
          reinterpret_cast<const uint4*>(b_ptr),
          reinterpret_cast<const uint4*>(s_ptr),
          proj.w_pts,
          false,
          out,
          M,
          proj.N,
          proj.K,
          stream,
          -1);
    } else {
      const __nv_bfloat16* w_ptr = proj.w_bf16;
      if (proj.offloaded) {
        ce = cudaMemcpyAsync(d_stage_bf16, proj.h_bf16, proj.bf16_bytes, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) return ce;
        w_ptr = d_stage_bf16;
      }
      ce = cuda::generic_bf16_linear(in, w_ptr, out, M, proj.N, proj.K, stream);
    }
    if (ce == cudaSuccess && proj.bias != nullptr) {
      ce = cuda::generic_add_bias_bf16(out, proj.bias, M, proj.N, stream);
    }
    return ce;
  }

  cudaError_t forward_chunk(const int32_t* host_toks, int M, int start_pos, bool need_logits) {
    cudaError_t ce = cudaMemcpyAsync(d_toks, host_toks, size_t(M) * 4, cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return ce;

    ce = cuda::generic_embed_bf16(embed_tokens, d_toks, x, M, mc.vocab_size, mc.hidden_size, mc.embed_scale, stream);
    if (ce != cudaSuccess) return ce;

    for (int li = 0; li < mc.num_layers; ++li) {
      const auto& L = layers[li];
      int q_dim = mc.num_heads * L.head_dim;
      float scale = (mc.attn_scale > 0.0f) ? mc.attn_scale : (1.0f / std::sqrt(static_cast<float>(L.head_dim)));

      ce = cuda::generic_rmsnorm_bf16(x, L.input_ln, nullptr, h, M, mc.hidden_size, mc.norm_eps, stream);
      const __nv_bfloat16* q_in_ptr = q_buf;
      const __nv_bfloat16* k_in_ptr = k_buf;
      const __nv_bfloat16* v_in_ptr = L.k_eq_v ? nullptr : v_buf;
      if (ce == cudaSuccess && L.has_fused_qkv) {
        int kv_dim = L.kv_heads * L.head_dim;
        ce = run_linear(L.qkv_proj, h, qkv_buf, M);
        if (ce == cudaSuccess) {
          if (M == 1) {
            q_in_ptr = qkv_buf;
            k_in_ptr = qkv_buf + q_dim;
            v_in_ptr = qkv_buf + q_dim + kv_dim;
          } else {
            ce = cuda::generic_split_qkv_bf16(qkv_buf, q_buf, k_buf, v_buf, M, q_dim, kv_dim, stream);
          }
        }
      } else {
        if (ce == cudaSuccess) ce = run_linear(L.q_proj, h, q_buf, M);
        if (ce == cudaSuccess) ce = run_linear(L.k_proj, h, k_buf, M);
        if (ce == cudaSuccess && !L.k_eq_v) ce = run_linear(L.v_proj, h, v_buf, M);
      }
      if (ce == cudaSuccess) {
        ce = cuda::generic_qk_norm_rope_kv_write(
            q_in_ptr, k_in_ptr, v_in_ptr,
            L.q_norm, nullptr, L.k_norm, nullptr, L.inv_freq,
            q_rope, L.k_cache, L.v_cache,
            M, mc.num_heads, L.kv_heads, L.head_dim,
            start_pos, L.cache_cap, L.window_size, L.ring_mode,
            mc.use_v_norm, L.k_eq_v, mc.norm_eps, stream);
      }
      if (ce == cudaSuccess) {
        ce = cuda::generic_sdpa_bf16(
            q_rope, L.k_cache, L.v_cache, attn_out,
            M, mc.num_heads, L.kv_heads, L.head_dim,
            start_pos, L.cache_cap, L.window_size, L.ring_mode,
            scale, stream);
      }
      if (ce == cudaSuccess) ce = run_linear(L.o_proj, attn_out, o_out, M);
      if (ce == cudaSuccess && L.post_attn_ln != nullptr) {
        ce = cuda::generic_rmsnorm_bf16(o_out, L.post_attn_ln, nullptr, o_out, M, mc.hidden_size, mc.norm_eps, stream);
      }
      if (ce == cudaSuccess) ce = cuda::generic_residual_add_scale_bf16(x, o_out, x, int64_t(M) * mc.hidden_size, 1.0f, nullptr, stream);

      if (ce == cudaSuccess) ce = cuda::generic_rmsnorm_bf16(x, L.pre_ffn_ln, nullptr, h, M, mc.hidden_size, mc.norm_eps, stream);
      if (ce == cudaSuccess && L.moe.enabled) {
        int E = L.moe.E;
        int tk = L.moe.top_k;
        int n_assign = M * tk;
        ce = cuda::generic_bf16_linear(h, L.moe.router_w, router_logits_bf16, M, E, mc.hidden_size, stream);
        if (ce == cudaSuccess) ce = cuda::generic_moe_router_topk_bf16(router_logits_bf16, d_topk_ids, d_topk_weights, M, E, tk, mc.norm_topk_prob, stream);
        if (M == 1 && L.moe.is_nvfp4 && !L.moe.offloaded && ce == cudaSuccess) {
          // ZERO-SYNC batched device-indexed resident MoE decode fast path!
          if (L.moe.fused_gate_up) {
            ce = cuda::marlin_w4a16_moe_decode(
                h,
                reinterpret_cast<const uint4*>(L.moe.gate_up_b),
                reinterpret_cast<const uint4*>(L.moe.gate_up_s),
                L.moe.gate_up_s2,
                d_topk_ids,
                tk,
                L.moe.gu_b_bytes / 16,
                L.moe.gu_s_bytes / 16,
                false,
                gate_buf,
                2 * L.moe.moe_ffn,
                L.moe.H,
                stream);
            if (ce == cudaSuccess) {
              ce = use_geglu
                  ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, tk, L.moe.moe_ffn, stream)
                  : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, tk, L.moe.moe_ffn, stream);
            }
          } else {
            ce = cuda::marlin_w4a16_moe_decode(
                h,
                reinterpret_cast<const uint4*>(L.moe.gate_b),
                reinterpret_cast<const uint4*>(L.moe.gate_s),
                L.moe.gate_s2,
                d_topk_ids,
                tk,
                L.moe.gu_b_bytes / 16,
                L.moe.gu_s_bytes / 16,
                false,
                gate_buf,
                L.moe.moe_ffn,
                L.moe.H,
                stream);
            if (ce == cudaSuccess) {
              ce = cuda::marlin_w4a16_moe_decode(
                  h,
                  reinterpret_cast<const uint4*>(L.moe.up_b),
                  reinterpret_cast<const uint4*>(L.moe.up_s),
                  L.moe.up_s2,
                  d_topk_ids,
                  tk,
                  L.moe.gu_b_bytes / 16,
                  L.moe.gu_s_bytes / 16,
                  false,
                  up_buf,
                  L.moe.moe_ffn,
                  L.moe.H,
                  stream);
            }
            if (ce == cudaSuccess) {
              ce = use_geglu
                  ? cuda::generic_geglu_bf16(gate_buf, up_buf, mid_buf, tk, L.moe.moe_ffn, stream)
                  : cuda::generic_swiglu_bf16(gate_buf, up_buf, mid_buf, tk, L.moe.moe_ffn, stream);
            }
          }
          if (ce == cudaSuccess) {
            ce = cuda::marlin_w4a16_moe_decode(
                mid_buf,
                reinterpret_cast<const uint4*>(L.moe.down_b),
                reinterpret_cast<const uint4*>(L.moe.down_s),
                L.moe.down_s2,
                d_topk_ids,
                tk,
                L.moe.dn_b_bytes / 16,
                L.moe.dn_s_bytes / 16,
                true,
                exp_out_buf,
                L.moe.H,
                L.moe.moe_ffn,
                stream);
          }
          if (ce == cudaSuccess) {
            ce = cuda::generic_moe_reduce_weighted_bf16(exp_out_buf, d_topk_weights, mlp_out, tk, mc.hidden_size, stream);
          }
        } else {
          if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_topk_ids_pin, d_topk_ids, size_t(n_assign) * 4, cudaMemcpyDeviceToHost, stream);
          if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_topk_weights_pin, d_topk_weights, size_t(n_assign) * 4, cudaMemcpyDeviceToHost, stream);
          if (M == 1 && ce == cudaSuccess) {
            // Fast zero-alloc single-token decode path with double-buffered async expert DMA.
            ce = cudaStreamSynchronize(stream);
            if (ce == cudaSuccess && L.moe.is_nvfp4 && L.moe.offloaded && dma_stream != nullptr && L.moe.fused_gate_up) {
              // 1-copy packed per-expert DMA + fused gate_up GEMV!
              auto prefetch_packed = [&](int e_id, int slot) -> cudaError_t {
                size_t es = static_cast<size_t>(e_id);
                cudaError_t pe = cudaStreamWaitEvent(dma_stream, dma_done_ev[slot], 0);
                if (pe == cudaSuccess) {
                  pe = cudaMemcpyAsync(
                      d_exp_packed[slot],
                      L.moe.h_exp_packed + es * L.moe.exp_packed_stride,
                      L.moe.exp_packed_stride,
                      cudaMemcpyHostToDevice,
                      dma_stream);
                }
                if (pe == cudaSuccess) pe = cudaEventRecord(dma_ready_ev[slot], dma_stream);
                return pe;
              };
              ce = prefetch_packed(h_topk_ids_pin[0], 0);
              for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
                int slot = k & 1;
                if (k + 1 < tk) {
                  ce = prefetch_packed(h_topk_ids_pin[k + 1], (k + 1) & 1);
                }
                if (ce == cudaSuccess) ce = cudaStreamWaitEvent(stream, dma_ready_ev[slot], 0);
                size_t es = static_cast<size_t>(h_topk_ids_pin[k]);
                const uint8_t* rec = d_exp_packed[slot];
                if (ce == cudaSuccess) {
                  ce = cuda::marlin_w4a16_linear(
                      h,
                      reinterpret_cast<const uint4*>(rec + L.moe.off_gu_b),
                      reinterpret_cast<const uint4*>(rec + L.moe.off_gu_s),
                      L.moe.gate_up_s2 + es, false, gate_buf, 1, 2 * L.moe.moe_ffn, L.moe.H, stream, -1);
                }
                if (ce == cudaSuccess) {
                  ce = use_geglu
                      ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, 1, L.moe.moe_ffn, stream)
                      : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, 1, L.moe.moe_ffn, stream);
                }
                if (ce == cudaSuccess) {
                  ce = cuda::marlin_w4a16_linear(
                      mid_buf,
                      reinterpret_cast<const uint4*>(rec + L.moe.off_dn_b),
                      reinterpret_cast<const uint4*>(rec + L.moe.off_dn_s),
                      L.moe.down_s2 + es, false, exp_out_buf, 1, L.moe.H, L.moe.moe_ffn, stream, -1);
                }
                if (ce == cudaSuccess) ce = cudaEventRecord(dma_done_ev[slot], stream);
                if (ce == cudaSuccess) {
                  ce = cuda::generic_weighted_add_bf16(exp_out_buf, h_topk_weights_pin[k], mlp_out, mc.hidden_size, k == 0, stream);
                }
              }
            } else if (ce == cudaSuccess && L.moe.is_nvfp4 && L.moe.offloaded && dma_stream != nullptr && d_exp_b[0][0] != nullptr) {
              auto prefetch_exp = [&](int e_id, int slot) -> cudaError_t {
                size_t es = static_cast<size_t>(e_id);
                cudaError_t pe = cudaStreamWaitEvent(dma_stream, dma_done_ev[slot], 0);
                if (pe == cudaSuccess) pe = cudaMemcpyAsync(d_exp_b[slot][0], L.moe.h_gate_b + es * L.moe.gu_b_bytes, L.moe.gu_b_bytes, cudaMemcpyHostToDevice, dma_stream);
                if (pe == cudaSuccess) pe = cudaMemcpyAsync(d_exp_s[slot][0], L.moe.h_gate_s + es * L.moe.gu_s_bytes, L.moe.gu_s_bytes, cudaMemcpyHostToDevice, dma_stream);
                if (pe == cudaSuccess) pe = cudaMemcpyAsync(d_exp_b[slot][1], L.moe.h_up_b + es * L.moe.gu_b_bytes, L.moe.gu_b_bytes, cudaMemcpyHostToDevice, dma_stream);
                if (pe == cudaSuccess) pe = cudaMemcpyAsync(d_exp_s[slot][1], L.moe.h_up_s + es * L.moe.gu_s_bytes, L.moe.gu_s_bytes, cudaMemcpyHostToDevice, dma_stream);
                if (pe == cudaSuccess) pe = cudaMemcpyAsync(d_exp_b[slot][2], L.moe.h_down_b + es * L.moe.dn_b_bytes, L.moe.dn_b_bytes, cudaMemcpyHostToDevice, dma_stream);
                if (pe == cudaSuccess) pe = cudaMemcpyAsync(d_exp_s[slot][2], L.moe.h_down_s + es * L.moe.dn_s_bytes, L.moe.dn_s_bytes, cudaMemcpyHostToDevice, dma_stream);
                if (pe == cudaSuccess) pe = cudaEventRecord(dma_ready_ev[slot], dma_stream);
                return pe;
              };
              ce = prefetch_exp(h_topk_ids_pin[0], 0);
              for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
                int slot = k & 1;
                if (k + 1 < tk) {
                  ce = prefetch_exp(h_topk_ids_pin[k + 1], (k + 1) & 1);
                }
                if (ce == cudaSuccess) ce = cudaStreamWaitEvent(stream, dma_ready_ev[slot], 0);
                size_t es = static_cast<size_t>(h_topk_ids_pin[k]);
                if (ce == cudaSuccess) {
                  ce = cuda::marlin_w4a16_linear(
                      h, reinterpret_cast<const uint4*>(d_exp_b[slot][0]), reinterpret_cast<const uint4*>(d_exp_s[slot][0]),
                      L.moe.gate_s2 + es, false, gate_buf, 1, L.moe.moe_ffn, L.moe.H, stream, -1);
                }
                if (ce == cudaSuccess) {
                  ce = cuda::marlin_w4a16_linear(
                      h, reinterpret_cast<const uint4*>(d_exp_b[slot][1]), reinterpret_cast<const uint4*>(d_exp_s[slot][1]),
                      L.moe.up_s2 + es, false, up_buf, 1, L.moe.moe_ffn, L.moe.H, stream, -1);
                }
                if (ce == cudaSuccess) {
                  ce = use_geglu
                      ? cuda::generic_geglu_bf16(gate_buf, up_buf, mid_buf, 1, L.moe.moe_ffn, stream)
                      : cuda::generic_swiglu_bf16(gate_buf, up_buf, mid_buf, 1, L.moe.moe_ffn, stream);
                }
                if (ce == cudaSuccess) {
                  ce = cuda::marlin_w4a16_linear(
                      mid_buf, reinterpret_cast<const uint4*>(d_exp_b[slot][2]), reinterpret_cast<const uint4*>(d_exp_s[slot][2]),
                      L.moe.down_s2 + es, false, exp_out_buf, 1, L.moe.H, L.moe.moe_ffn, stream, -1);
                }
                if (ce == cudaSuccess) ce = cudaEventRecord(dma_done_ev[slot], stream);
                if (ce == cudaSuccess) {
                  ce = cuda::generic_weighted_add_bf16(exp_out_buf, h_topk_weights_pin[k], mlp_out, mc.hidden_size, k == 0, stream);
                }
              }
            } else if (ce == cudaSuccess) {
              for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
                int e = h_topk_ids_pin[k];
                if (L.moe.fused_gate_up) {
                  ce = run_expert_proj(L.moe, e, 3, h, gate_buf, 1);
                  if (ce == cudaSuccess) {
                    ce = use_geglu
                        ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, 1, L.moe.moe_ffn, stream)
                        : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, 1, L.moe.moe_ffn, stream);
                  }
                } else {
                  ce = run_expert_proj(L.moe, e, 0, h, gate_buf, 1);
                  if (ce == cudaSuccess) ce = run_expert_proj(L.moe, e, 1, h, up_buf, 1);
                  if (ce == cudaSuccess) {
                    ce = use_geglu
                        ? cuda::generic_geglu_bf16(gate_buf, up_buf, mid_buf, 1, L.moe.moe_ffn, stream)
                        : cuda::generic_swiglu_bf16(gate_buf, up_buf, mid_buf, 1, L.moe.moe_ffn, stream);
                  }
                }
                if (ce == cudaSuccess) ce = run_expert_proj(L.moe, e, 2, mid_buf, exp_out_buf, 1);
                if (ce == cudaSuccess) {
                  ce = cuda::generic_weighted_add_bf16(exp_out_buf, h_topk_weights_pin[k], mlp_out, mc.hidden_size, k == 0, stream);
                }
              }
            }
          } else {
            if (ce == cudaSuccess) ce = cudaMemsetAsync(mlp_out, 0, size_t(M) * mc.hidden_size * sizeof(__nv_bfloat16), stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
            if (ce == cudaSuccess) {
              struct Assign { int32_t e; int32_t m; float w; };
              std::vector<Assign> assigns(n_assign);
              for (int m = 0; m < M; ++m) {
                for (int k = 0; k < tk; ++k) {
                  int idx = m * tk + k;
                  assigns[idx] = {h_topk_ids_pin[idx], m, h_topk_weights_pin[idx]};
                }
              }
              std::sort(assigns.begin(), assigns.end(), [](const Assign& a, const Assign& b) {
                return (a.e != b.e) ? (a.e < b.e) : (a.m < b.m);
              });
              std::vector<int32_t> all_rids(n_assign);
              std::vector<float> all_ws(n_assign);
              for (int i = 0; i < n_assign; ++i) {
                all_rids[i] = assigns[i].m;
                all_ws[i] = assigns[i].w;
              }
              ce = cudaMemcpyAsync(d_exp_row_ids, all_rids.data(), size_t(n_assign) * 4, cudaMemcpyHostToDevice, stream);
              if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_exp_weights, all_ws.data(), size_t(n_assign) * 4, cudaMemcpyHostToDevice, stream);

              int pos = 0;
              while (pos < n_assign && ce == cudaSuccess) {
                int e = assigns[pos].e;
                int end = pos + 1;
                while (end < n_assign && assigns[end].e == e) ++end;
                int n_tok = end - pos;
                const __nv_bfloat16* ein = h;
                if (!(M == 1 && n_tok == 1)) {
                  ce = cuda::generic_gather_rows_bf16(h, d_exp_row_ids + pos, exp_in_buf, n_tok, mc.hidden_size, stream);
                  ein = exp_in_buf;
                }
                if (L.moe.fused_gate_up) {
                  if (ce == cudaSuccess) ce = run_expert_proj(L.moe, e, 3, ein, gate_buf, n_tok);
                  if (ce == cudaSuccess) {
                    ce = use_geglu
                        ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, n_tok, L.moe.moe_ffn, stream)
                        : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, n_tok, L.moe.moe_ffn, stream);
                  }
                } else {
                  if (ce == cudaSuccess) ce = run_expert_proj(L.moe, e, 0, ein, gate_buf, n_tok);
                  if (ce == cudaSuccess) ce = run_expert_proj(L.moe, e, 1, ein, up_buf, n_tok);
                  if (ce == cudaSuccess) {
                    ce = use_geglu
                        ? cuda::generic_geglu_bf16(gate_buf, up_buf, mid_buf, n_tok, L.moe.moe_ffn, stream)
                        : cuda::generic_swiglu_bf16(gate_buf, up_buf, mid_buf, n_tok, L.moe.moe_ffn, stream);
                  }
                }
                if (ce == cudaSuccess) ce = run_expert_proj(L.moe, e, 2, mid_buf, exp_out_buf, n_tok);
                if (ce == cudaSuccess) {
                  ce = cuda::generic_scatter_weighted_add_bf16(
                      exp_out_buf, d_exp_row_ids + pos, d_exp_weights + pos, mlp_out, n_tok, mc.hidden_size, stream);
                }
                pos = end;
              }
            }
          }
        }
      } else if (ce == cudaSuccess) {
        if (L.has_fused_gate_up) {
          ce = run_linear(L.gate_up_proj, h, gate_buf, M);
          if (ce == cudaSuccess) {
            ce = use_geglu
                ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, M, mc.ffn_dim, stream)
                : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, M, mc.ffn_dim, stream);
          }
        } else {
          ce = run_linear(L.gate_proj, h, gate_buf, M);
          if (ce == cudaSuccess) ce = run_linear(L.up_proj, h, up_buf, M);
          if (ce == cudaSuccess) {
            ce = use_geglu
                ? cuda::generic_geglu_bf16(gate_buf, up_buf, mid_buf, M, mc.ffn_dim, stream)
                : cuda::generic_swiglu_bf16(gate_buf, up_buf, mid_buf, M, mc.ffn_dim, stream);
          }
        }
        if (ce == cudaSuccess) ce = run_linear(L.down_proj, mid_buf, mlp_out, M);
      }
      if (ce == cudaSuccess && L.post_ffn_ln != nullptr) {
        ce = cuda::generic_rmsnorm_bf16(mlp_out, L.post_ffn_ln, nullptr, mlp_out, M, mc.hidden_size, mc.norm_eps, stream);
      }
      if (ce == cudaSuccess) ce = cuda::generic_residual_add_scale_bf16(x, mlp_out, x, int64_t(M) * mc.hidden_size, 1.0f, L.layer_scalar, stream);
      if (ce != cudaSuccess) return ce;
    }

    if (!need_logits) return cudaSuccess;

    const __nv_bfloat16* last_x = x + size_t(M - 1) * mc.hidden_size;
    ce = cuda::generic_rmsnorm_bf16(last_x, final_norm, nullptr, h, 1, mc.hidden_size, mc.norm_eps, stream);
    if (ce == cudaSuccess) {
      if (has_untied_head) {
        ce = run_linear(lm_head_proj, h, logits_bf16, 1);
      } else {
        ce = cuda::generic_bf16_linear(h, embed_tokens, logits_bf16, 1, mc.vocab_size, mc.hidden_size, stream);
      }
    }
    if (ce == cudaSuccess) {
      ce = cuda::generic_bf16_to_f32(logits_bf16, logits_f32, mc.vocab_size, stream);
    }
    if (ce == cudaSuccess && mc.logit_softcap > 0.0f) {
      ce = cuda::generic_logit_softcap_f32(logits_f32, mc.vocab_size, mc.logit_softcap, stream);
    }
    if (ce == cudaSuccess) {
      ce = cuda::generic_argmax_f32(logits_f32, mc.vocab_size, d_argmax, stream);
    }
    return ce;
  }

  cudaError_t pick_next_token(const SmiddySampleParams* sample, std::mt19937_64& rng, int32_t* out_tok) {
    if (sample && sample->temperature > 0.0f) {
      h_logits.resize(mc.vocab_size);
      cudaError_t ce = cudaMemcpyAsync(h_logits.data(), logits_f32, size_t(mc.vocab_size) * 4, cudaMemcpyDeviceToHost, stream);
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
      if (ce != cudaSuccess) return ce;
      *out_tok = sample_logits_host(h_logits, *sample, rng);
      return cudaSuccess;
    }
    cudaError_t ce = cudaMemcpyAsync(out_tok, d_argmax, 4, cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    return ce;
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
    size_t err_cap) {
  auto* ge = new GenericEngine();
  auto* I = new Impl();
  ge->impl_ = I;
  I->archive = std::move(archive);
  I->mc = mc;
  I->cfg = *cfg;
  I->use_geglu = (mc.hidden_act.find("gelu") != std::string::npos);

  if (cudaStreamCreate(&I->stream) != cudaSuccess ||
      cuda::init_marlin_scratch(0, I->stream) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: CUDA stream / Marlin scratch init failed");
    delete ge;
    return nullptr;
  }

  // Auto-detect HF prefix ("model.language_model" for Gemma 4 multimodal checkpoints, else "model").
  const std::string base_pfx =
      I->archive.find("model.language_model.embed_tokens.weight") != nullptr
          ? "model.language_model"
          : "model";

  int max_ctx = std::max(64, cfg->max_ctx);
  I->layers.resize(mc.num_layers);

  // Precompute KV cache & scratch reservation so auto-offload leaves safe VRAM headroom.
  uint64_t total_kv_bytes = 0;
  for (int li = 0; li < mc.num_layers; ++li) {
    auto& L = I->layers[li];
    L.is_global = mc.is_global_layer(li);
    L.head_dim = mc.layer_head_dim(li);
    L.kv_heads = mc.layer_kv_heads(li);
    L.k_eq_v = L.is_global && mc.k_eq_v;
    L.window_size = L.is_global ? 0 : mc.sliding_window;
    L.ring_mode = (!L.is_global && mc.sliding_window > 0 && mc.sliding_window < max_ctx);
    L.cache_cap = L.ring_mode ? (mc.sliding_window + Impl::kChunkM) : max_ctx;
    int kv_dim = L.kv_heads * L.head_dim;
    total_kv_bytes += 2ULL * static_cast<uint64_t>(L.cache_cap) * kv_dim * sizeof(__nv_bfloat16);
    I->max_q_dim = std::max(I->max_q_dim, mc.num_heads * L.head_dim);
    I->max_kv_dim = std::max(I->max_kv_dim, kv_dim);
  }
  I->max_ffn = std::max(mc.ffn_dim, mc.moe_intermediate_size);
  if (mc.num_experts > 0) {
    I->max_E = mc.num_experts;
    I->max_top_k = std::max(1, mc.num_experts_per_tok);
  }
  size_t init_free = 0, init_total = 0;
  uint64_t headroom_bytes = 1024ULL * 1024 * 1024;
  if (cudaMemGetInfo(&init_free, &init_total) == cudaSuccess && init_total > 0) {
    headroom_bytes = std::clamp<uint64_t>(init_total / 16ULL, 512ULL * 1024 * 1024, 1024ULL * 1024 * 1024);
  }
  constexpr uint64_t kScratchEstBytes = 192ULL * 1024 * 1024;
  const uint64_t reserve_bytes = total_kv_bytes + kScratchEstBytes + headroom_bytes;

  uint64_t resident_bytes = 0;
  uint64_t offloaded_bytes = 0;
  uint64_t max_stage_b = 0;
  uint64_t max_stage_s = 0;
  uint64_t max_stage_bf16 = 0;
  uint64_t max_exp_packed_stride = 0;
  bool need_unfused_dma = false;
  int fused_qkv_layers = 0;
  int fused_dense_gu_layers = 0;
  int fused_moe_gu_layers = 0;
  int resident_moe_layers = 0;
  int offloaded_moe_layers = 0;

  // Load embeddings & final norm (kept resident on GPU).
  I->embed_tokens = load_bf16_tensor(
      I->archive, base_pfx + ".embed_tokens.weight",
      size_t(mc.vocab_size) * mc.hidden_size, I->stream, err_buf, err_cap);
  if (!I->embed_tokens) { delete ge; return nullptr; }
  resident_bytes += uint64_t(mc.vocab_size) * mc.hidden_size * sizeof(__nv_bfloat16);

  if (!mc.tie_word_embeddings &&
      (I->archive.find("lm_head.weight") != nullptr || I->archive.find("lm_head.weight_scale_2") != nullptr)) {
    I->has_untied_head = true;
    if (!load_linear_proj(
            I->archive, "lm_head", mc.vocab_size, mc.hidden_size, false, reserve_bytes,
            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
            I->stream, I->lm_head_proj, err_buf, err_cap)) {
      delete ge;
      return nullptr;
    }
  }

  I->final_norm = load_bf16_tensor(
      I->archive, base_pfx + ".norm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
  if (!I->final_norm) { delete ge; return nullptr; }

  const int req_offload_layers = std::max(0, std::min(cfg->offload_mlps, mc.num_layers));
  const int offload_start_layer = mc.num_layers - req_offload_layers;

  for (int li = 0; li < mc.num_layers; ++li) {
    auto& L = I->layers[li];
    std::string p = base_pfx + ".layers." + std::to_string(li);
    int q_dim = mc.num_heads * L.head_dim;
    int kv_dim = L.kv_heads * L.head_dim;
    bool force_mlp_offload = (req_offload_layers > 0 && li >= offload_start_layer);

    L.input_ln = load_bf16_tensor(I->archive, p + ".input_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
    if (!L.input_ln) { delete ge; return nullptr; }

    if (mc.has_post_norm) {
      // Gemma 4: 4 norms per layer.
      L.post_attn_ln = load_bf16_tensor(I->archive, p + ".post_attention_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      L.pre_ffn_ln = load_bf16_tensor(I->archive, p + ".pre_feedforward_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      L.post_ffn_ln = load_bf16_tensor(I->archive, p + ".post_feedforward_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      if (!L.post_attn_ln || !L.pre_ffn_ln || !L.post_ffn_ln) { delete ge; return nullptr; }
    } else {
      // Qwen2/Qwen3/Llama: only 2 norms per layer (`post_attention_layernorm` is actually pre-MLP!).
      L.post_attn_ln = nullptr;
      L.post_ffn_ln = nullptr;
      L.pre_ffn_ln = load_bf16_tensor(I->archive, p + ".post_attention_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      if (!L.pre_ffn_ln) { delete ge; return nullptr; }
    }

    bool ok = true;
    L.q_norm = load_bf16_tensor_opt(I->archive, p + ".self_attn.q_norm.weight", L.head_dim, I->stream, &ok, err_buf, err_cap);
    if (!ok) { delete ge; return nullptr; }
    L.k_norm = load_bf16_tensor_opt(I->archive, p + ".self_attn.k_norm.weight", L.head_dim, I->stream, &ok, err_buf, err_cap);
    if (!ok) { delete ge; return nullptr; }
    L.layer_scalar = load_scalar_f32_opt(I->archive, p + ".layer_scalar", I->stream, &ok, err_buf, err_cap);
    if (!ok) { delete ge; return nullptr; }

    if (!L.k_eq_v) {
      int fr = load_fused_linear_proj(
          I->archive,
          {p + ".self_attn.q_proj", p + ".self_attn.k_proj", p + ".self_attn.v_proj"},
          {q_dim, kv_dim, kv_dim}, mc.hidden_size,
          false, false, reserve_bytes,
          &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
          I->stream, L.qkv_proj, err_buf, err_cap);
      if (fr < 0) { delete ge; return nullptr; }
      if (fr == 1) {
        L.has_fused_qkv = true;
        ++fused_qkv_layers;
      }
    }
    if (!L.has_fused_qkv) {
      if (!load_linear_proj(
              I->archive, p + ".self_attn.q_proj", q_dim, mc.hidden_size, false, reserve_bytes,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, L.q_proj, err_buf, err_cap) ||
          !load_linear_proj(
              I->archive, p + ".self_attn.k_proj", kv_dim, mc.hidden_size, false, reserve_bytes,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, L.k_proj, err_buf, err_cap) ||
          (!L.k_eq_v && !load_linear_proj(
              I->archive, p + ".self_attn.v_proj", kv_dim, mc.hidden_size, false, reserve_bytes,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, L.v_proj, err_buf, err_cap))) {
        delete ge;
        return nullptr;
      }
    }
    if (!load_linear_proj(
            I->archive, p + ".self_attn.o_proj", mc.hidden_size, q_dim, false, reserve_bytes,
            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
            I->stream, L.o_proj, err_buf, err_cap)) {
      delete ge;
      return nullptr;
    }

    if (mc.num_experts > 0 && I->archive.find(p + ".mlp.gate.weight") != nullptr) {
      int moe_ffn = (mc.moe_intermediate_size > 0) ? mc.moe_intermediate_size : mc.ffn_dim;
      if (!load_moe_block(
              I->archive, p, mc.num_experts, std::max(1, mc.num_experts_per_tok),
              mc.hidden_size, moe_ffn, force_mlp_offload, reserve_bytes,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              &max_exp_packed_stride, &need_unfused_dma,
              I->stream, L.moe, err_buf, err_cap)) {
        delete ge;
        return nullptr;
      }
      if (L.moe.fused_gate_up) ++fused_moe_gu_layers;
      if (L.moe.offloaded) ++offloaded_moe_layers;
      else ++resident_moe_layers;
    } else {
      int fr = load_fused_linear_proj(
          I->archive,
          {p + ".mlp.gate_proj", p + ".mlp.up_proj"},
          {mc.ffn_dim, mc.ffn_dim}, mc.hidden_size,
          force_mlp_offload, true, reserve_bytes,
          &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
          I->stream, L.gate_up_proj, err_buf, err_cap);
      if (fr < 0) { delete ge; return nullptr; }
      if (fr == 1) {
        L.has_fused_gate_up = true;
        ++fused_dense_gu_layers;
      } else if (!load_linear_proj(
              I->archive, p + ".mlp.gate_proj", mc.ffn_dim, mc.hidden_size, force_mlp_offload, reserve_bytes,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, L.gate_proj, err_buf, err_cap) ||
          !load_linear_proj(
              I->archive, p + ".mlp.up_proj", mc.ffn_dim, mc.hidden_size, force_mlp_offload, reserve_bytes,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, L.up_proj, err_buf, err_cap)) {
        delete ge;
        return nullptr;
      }
      if (!load_linear_proj(
              I->archive, p + ".mlp.down_proj", mc.hidden_size, mc.ffn_dim, force_mlp_offload, reserve_bytes,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, L.down_proj, err_buf, err_cap)) {
        delete ge;
        return nullptr;
      }
    }

    // Precompute inv_freq for this layer (proportional tail-zero RoPE on global layers when configured).
    int half_d = L.head_dim / 2;
    std::vector<float> hinv(half_d, 0.0f);
    float theta = L.is_global ? mc.global_rope_theta : mc.rope_theta;
    float frac = (L.is_global && mc.proportional_rope) ? mc.partial_rotary_factor : 1.0f;
    if (theta > 0.0f) {
      int rope_angles = static_cast<int>(frac * static_cast<float>(L.head_dim) / 2.0f);
      for (int j = 0; j < rope_angles; ++j) {
        hinv[j] = 1.0f / std::pow(theta, (2.0f * j) / static_cast<float>(L.head_dim));
      }
    }
    if (cudaMalloc(&L.inv_freq, size_t(half_d) * 4) != cudaSuccess ||
        cudaMemcpyAsync(L.inv_freq, hinv.data(), size_t(half_d) * 4, cudaMemcpyHostToDevice, I->stream) != cudaSuccess) {
      set_err(err_buf, err_cap, "OOM allocating inv_freq for layer " + std::to_string(li));
      delete ge;
      return nullptr;
    }

    size_t kv_bytes = size_t(L.cache_cap) * kv_dim * sizeof(__nv_bfloat16);
    if (cudaMalloc(&L.k_cache, kv_bytes) != cudaSuccess ||
        cudaMalloc(&L.v_cache, kv_bytes) != cudaSuccess) {
      set_err(err_buf, err_cap, "OOM allocating KV cache for layer " + std::to_string(li));
      delete ge;
      return nullptr;
    }
  }

  // Allocate reusable staging buffers for offloaded projections.
  if (max_stage_b > 0 && cudaMalloc(&I->d_stage_b, max_stage_b) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating NVFP4 offload staging buffer (b)");
    delete ge;
    return nullptr;
  }
  if (max_stage_s > 0 && cudaMalloc(&I->d_stage_s, max_stage_s) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating NVFP4 offload staging buffer (s)");
    delete ge;
    return nullptr;
  }
  if (max_stage_bf16 > 0 && cudaMalloc(&I->d_stage_bf16, max_stage_bf16) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating BF16 offload staging buffer");
    delete ge;
    return nullptr;
  }

  const size_t cm = Impl::kChunkM;
  const size_t tk_sz = static_cast<size_t>(std::max(1, I->max_top_k));
  auto alloc_b = [&](__nv_bfloat16*& p, size_t elems) -> bool {
    return cudaMalloc(&p, elems * sizeof(__nv_bfloat16)) == cudaSuccess;
  };
  if (!alloc_b(I->x, cm * mc.hidden_size) ||
      !alloc_b(I->h, cm * mc.hidden_size) ||
      !alloc_b(I->qkv_buf, cm * (I->max_q_dim + 2 * I->max_kv_dim)) ||
      !alloc_b(I->q_buf, cm * I->max_q_dim) ||
      !alloc_b(I->q_rope, cm * I->max_q_dim) ||
      !alloc_b(I->k_buf, cm * I->max_kv_dim) ||
      !alloc_b(I->v_buf, cm * I->max_kv_dim) ||
      !alloc_b(I->attn_out, cm * I->max_q_dim) ||
      !alloc_b(I->o_out, cm * mc.hidden_size) ||
      !alloc_b(I->gate_buf, std::max<size_t>(cm * 2 * I->max_ffn, tk_sz * 2 * I->max_ffn)) ||
      !alloc_b(I->up_buf, std::max<size_t>(cm * I->max_ffn, tk_sz * I->max_ffn)) ||
      !alloc_b(I->mid_buf, std::max<size_t>(cm * I->max_ffn, tk_sz * I->max_ffn)) ||
      !alloc_b(I->mlp_out, cm * mc.hidden_size) ||
      !alloc_b(I->logits_bf16, mc.vocab_size) ||
      cudaMalloc(&I->logits_f32, size_t(mc.vocab_size) * 4) != cudaSuccess ||
      cudaMalloc(&I->d_toks, cm * 4) != cudaSuccess ||
      cudaMalloc(&I->d_argmax, 4) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating scratch buffers");
    delete ge;
    return nullptr;
  }
  if (I->max_E > 0) {
    size_t n_assign = cm * static_cast<size_t>(I->max_top_k);
    if (!alloc_b(I->router_logits_bf16, cm * I->max_E) ||
        cudaMalloc(&I->d_topk_ids, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_topk_weights, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_exp_row_ids, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_exp_weights, n_assign * 4) != cudaSuccess ||
        cudaMallocHost(&I->h_topk_ids_pin, n_assign * 4) != cudaSuccess ||
        cudaMallocHost(&I->h_topk_weights_pin, n_assign * 4) != cudaSuccess ||
        !alloc_b(I->exp_in_buf, cm * mc.hidden_size) ||
        !alloc_b(I->exp_out_buf, std::max<size_t>(cm * mc.hidden_size, tk_sz * mc.hidden_size))) {
      set_err(err_buf, err_cap, "GenericEngine: OOM allocating MoE scratch buffers");
      delete ge;
      return nullptr;
    }
    if (max_exp_packed_stride > 0 || (need_unfused_dma && max_stage_b > 0 && max_stage_s > 0)) {
      if (cudaStreamCreateWithFlags(&I->dma_stream, cudaStreamNonBlocking) != cudaSuccess ||
          cudaEventCreateWithFlags(&I->dma_ready_ev[0], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&I->dma_ready_ev[1], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&I->dma_done_ev[0], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&I->dma_done_ev[1], cudaEventDisableTiming) != cudaSuccess) {
        set_err(err_buf, err_cap, "GenericEngine: failed creating MoE async DMA stream/events");
        delete ge;
        return nullptr;
      }
      for (int s = 0; s < 2; ++s) {
        if (max_exp_packed_stride > 0 &&
            cudaMalloc(&I->d_exp_packed[s], max_exp_packed_stride) != cudaSuccess) {
          set_err(err_buf, err_cap, "GenericEngine: OOM allocating packed double-buffered MoE DMA staging");
          delete ge;
          return nullptr;
        }
        if (need_unfused_dma) {
          for (int k = 0; k < 3; ++k) {
            if (cudaMalloc(&I->d_exp_b[s][k], max_stage_b) != cudaSuccess ||
                cudaMalloc(&I->d_exp_s[s][k], max_stage_s) != cudaSuccess) {
              set_err(err_buf, err_cap, "GenericEngine: OOM allocating double-buffered MoE DMA staging");
              delete ge;
              return nullptr;
            }
          }
        }
        cudaEventRecord(I->dma_done_ev[s], I->stream);
      }
    }
  }

  cudaStreamSynchronize(I->stream);
  std::fprintf(stderr,
               "[smiddy] GenericEngine loaded model_type=%s (%dL, prefix=%s, act=%s): "
               "resident=%.2f GB, offloaded=%.2f GB, kv=%.2f GB, headroom=%.0f MiB, "
               "fused_qkv=%d, fused_dense_gu=%d, fused_moe_gu=%d, moe_res=%d, moe_off=%d\n",
               mc.model_type.c_str(), mc.num_layers, base_pfx.c_str(), mc.hidden_act.c_str(),
               static_cast<double>(resident_bytes) / 1e9,
               static_cast<double>(offloaded_bytes) / 1e9,
               static_cast<double>(total_kv_bytes) / 1e9,
               static_cast<double>(headroom_bytes) / (1024.0 * 1024.0),
               fused_qkv_layers, fused_dense_gu_layers, fused_moe_gu_layers,
               resident_moe_layers, offloaded_moe_layers);
  return ge;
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
  if (!I || !prompt_ids || n_prompt <= 0 || max_new_tokens < 0) {
    set_err(err_buf, err_cap, "GenericEngine::generate: invalid arguments");
    return -1;
  }
  auto t0 = std::chrono::steady_clock::now();
  std::mt19937_64 rng((sample && sample->seed != 0) ? sample->seed : 0x9e3779b97f4a7c15ULL);

  int pos = 0;
  while (pos < n_prompt) {
    int ch = std::min(Impl::kChunkM, n_prompt - pos);
    bool last = (pos + ch == n_prompt);
    cudaError_t ce = I->forward_chunk(prompt_ids + pos, ch, pos, last);
    if (ce != cudaSuccess) {
      set_err(err_buf, err_cap, std::string("GenericEngine prefill error: ") + cudaGetErrorString(ce));
      return -1;
    }
    pos += ch;
  }
  cudaStreamSynchronize(I->stream);
  auto t1 = std::chrono::steady_clock::now();

  int generated = 0;
  int hit_eos = 0;
  int32_t next_tok = 0;
  if (max_new_tokens > 0) {
    cudaError_t ce = I->pick_next_token(sample, rng, &next_tok);
    if (ce != cudaSuccess) {
      set_err(err_buf, err_cap, std::string("GenericEngine sampling error: ") + cudaGetErrorString(ce));
      return -1;
    }
  }
  while (generated < max_new_tokens && pos < I->cfg.max_ctx) {
    if (on_token && on_token(next_tok, user_data) != 0) break;
    ++generated;
    if (stop_eos && I->mc.is_eos(next_tok)) {
      hit_eos = 1;
      break;
    }
    if (generated >= max_new_tokens) break;
    cudaError_t ce = I->forward_chunk(&next_tok, 1, pos, true);
    if (ce == cudaSuccess) ce = I->pick_next_token(sample, rng, &next_tok);
    if (ce != cudaSuccess) {
      set_err(err_buf, err_cap, std::string("GenericEngine decode error: ") + cudaGetErrorString(ce));
      return -1;
    }
    ++pos;
  }
  auto t2 = std::chrono::steady_clock::now();
  if (out_stats) {
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->prompt_tokens = n_prompt;
    out_stats->generated_tokens = generated;
    out_stats->hit_eos = hit_eos;
    out_stats->prefill_s = std::chrono::duration<double>(t1 - t0).count();
    out_stats->decode_s = std::chrono::duration<double>(t2 - t1).count();
  }
  return 0;
}

}  // namespace smiddy
