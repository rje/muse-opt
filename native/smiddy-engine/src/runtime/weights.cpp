#include "runtime/weights.h"

#include "runtime/context.h"
#include "smiddy/cpu_nvfp4.h"
#include "smiddy/generic_ops.h"
#include "smiddy/marlin_sm120.h"
#include "smiddy/ops_sm120.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace smiddy::runtime {

using cuda::MarlinMode;

static thread_local bool g_build_w4a4 = false;
static thread_local bool g_build_w4a8 = false;

void set_w4a4_build_mode(bool enabled) { g_build_w4a4 = enabled; }
bool get_w4a4_build_mode() { return g_build_w4a4; }
void set_w4a8_build_mode(bool enabled) { g_build_w4a8 = enabled; }
bool get_w4a8_build_mode() { return g_build_w4a8; }

static bool use_w4a4_for_shape(int N, int K) {
  return g_build_w4a4 && (N % 128) == 0 && (K % 64) == 0;
}

static bool use_w4a8_for_shape(int N, int K) {
  return g_build_w4a8 && !g_build_w4a4 && (N % 128) == 0 && (K % 64) == 0;
}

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

namespace {

bool load_quantized_nvfp4_parts_raw(
    const uint8_t* raw0, bool is_f32_0, int N0,
    const uint8_t* raw1, bool is_f32_1, int N1,
    int K,
    cudaStream_t st,
    LinearProj& out,
    uint64_t* resident_bytes,
    char* err_buf,
    size_t err_cap) {
  const int N = N0 + N1;
  if (!raw0 || N0 <= 0 || N1 < 0 || (N1 > 0 && !raw1) || (N % 64) != 0 || (K % 64) != 0) {
    set_err(err_buf, err_cap, "load_quantized_nvfp4: invalid shape or null ptr");
    return false;
  }
  const int stripe_rows = std::min(N, 16384);
  const size_t q_bytes = static_cast<size_t>(N) * (K / 2);
  const size_t s_raw_bytes = static_cast<size_t>(N) * (K / 16);
  const size_t tmp_bytes = static_cast<size_t>(stripe_rows) * K * sizeof(__nv_bfloat16);

  __nv_bfloat16* d_tmp = nullptr;
  float* d_amax = nullptr;
  uint8_t *d_q = nullptr, *d_s_raw = nullptr, *d_b = nullptr, *d_s_rep = nullptr, *d_s6b = nullptr;
  auto fail = [&](const std::string& msg) {
    if (d_tmp) cudaFree(d_tmp);
    if (d_amax) cudaFree(d_amax);
    if (d_q) cudaFree(d_q);
    if (d_s_raw) cudaFree(d_s_raw);
    if (d_b) cudaFree(d_b);
    if (d_s_rep) cudaFree(d_s_rep);
    if (d_s6b) cudaFree(d_s6b);
    out.free_all();
    set_err(err_buf, err_cap, msg);
    return false;
  };

  if (cudaMalloc(&d_tmp, tmp_bytes) != cudaSuccess ||
      cudaMalloc(&d_amax, sizeof(float)) != cudaSuccess ||
      cudaMemsetAsync(d_amax, 0, sizeof(float), st) != cudaSuccess) {
    return fail("load_quantized_nvfp4: OOM allocating temp BF16/amax buffer");
  }

  std::vector<__nv_bfloat16> h_cv;
  auto upload_stripe = [&](int r0, int cnt) -> bool {
    int rem = cnt;
    int dst_r = 0;
    while (rem > 0) {
      int cur_r = r0 + dst_r;
      const bool in1 = (cur_r >= N0);
      int part_end = in1 ? N : N0;
      int take = std::min(rem, part_end - cur_r);
      const uint8_t* base = in1 ? raw1 : raw0;
      bool is_f32 = in1 ? is_f32_1 : is_f32_0;
      int local_r = in1 ? (cur_r - N0) : cur_r;
      size_t elems = static_cast<size_t>(take) * K;
      __nv_bfloat16* dst = d_tmp + static_cast<size_t>(dst_r) * K;
      if (is_f32) {
        h_cv.resize(elems);
        const float* fp = reinterpret_cast<const float*>(base) + static_cast<size_t>(local_r) * K;
        for (size_t i = 0; i < elems; ++i) h_cv[i] = __float2bfloat16_rn(fp[i]);
        if (cudaMemcpyAsync(dst, h_cv.data(), elems * 2, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
          return false;
        }
      } else {
        const uint8_t* src = base + static_cast<size_t>(local_r) * K * 2;
        if (cudaMemcpyAsync(dst, src, elems * 2, cudaMemcpyHostToDevice, st) != cudaSuccess) {
          return false;
        }
      }
      dst_r += take;
      rem -= take;
    }
    return true;
  };

  // Pass 1: global absmax across all stripes.
  for (int r0 = 0; r0 < N; r0 += stripe_rows) {
    int cnt = std::min(stripe_rows, N - r0);
    if (!upload_stripe(r0, cnt) ||
        cuda::generic_absmax_bf16(d_tmp, static_cast<int64_t>(cnt) * K, d_amax, st) != cudaSuccess) {
      return fail("load_quantized_nvfp4: absmax pass failed");
    }
  }
  float h_amax = 0.0f;
  if (cudaMemcpyAsync(&h_amax, d_amax, sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return fail("load_quantized_nvfp4: failed reading absmax");
  }
  cudaFree(d_amax);
  d_amax = nullptr;

  float w_pts = (h_amax > 0.0f) ? (h_amax / (6.0f * 448.0f)) : 1.0f;
  if (cudaMalloc(&out.w_pts, sizeof(float)) != cudaSuccess ||
      cudaMemcpyAsync(out.w_pts, &w_pts, sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess ||
      cudaMalloc(&d_q, q_bytes) != cudaSuccess ||
      cudaMalloc(&d_s_raw, s_raw_bytes) != cudaSuccess) {
    return fail("load_quantized_nvfp4: OOM allocating raw NVFP4 buffers");
  }

  // Pass 2: quantize BF16 stripes into raw NVFP4 (skip re-upload when single stripe).
  for (int r0 = 0; r0 < N; r0 += stripe_rows) {
    int cnt = std::min(stripe_rows, N - r0);
    if (stripe_rows < N && !upload_stripe(r0, cnt)) {
      return fail("load_quantized_nvfp4: stripe upload failed in quant pass");
    }
    if (cuda::generic_quantize_bf16_to_nvfp4(
            d_tmp, w_pts,
            d_q + static_cast<size_t>(r0) * (K / 2),
            d_s_raw + static_cast<size_t>(r0) * (K / 16),
            cnt, K, st) != cudaSuccess) {
      return fail("load_quantized_nvfp4: quant kernel failed");
    }
  }
  cudaStreamSynchronize(st);
  cudaFree(d_tmp);
  d_tmp = nullptr;
  h_cv.clear();
  h_cv.shrink_to_fit();

  // Repack to Marlin W4A16 layout on GPU.
  if (cudaMalloc(&d_b, q_bytes) != cudaSuccess ||
      cudaMalloc(&d_s_rep, s_raw_bytes) != cudaSuccess) {
    return fail("load_quantized_nvfp4: OOM allocating Marlin buffers");
  }
  const bool use_w4a4 = use_w4a4_for_shape(N, K);
  const bool use_w4a8 = use_w4a8_for_shape(N, K);
  cudaError_t ce = cuda::marlin_repack_nvfp4(
      d_q, d_s_raw, d_b, d_s_rep, N, K,
      use_w4a4 ? MarlinMode::W4A4 : (use_w4a8 ? MarlinMode::W4A8 : MarlinMode::W4A16), false, st);
  if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
  cudaFree(d_q);
  d_q = nullptr;
  if (ce != cudaSuccess) {
    return fail(std::string("load_quantized_nvfp4: marlin repack failed: ") + cudaGetErrorString(ce));
  }

  // Check lossless 6-bit scale packing (s6b).
  std::vector<uint8_t> h_s(s_raw_bytes);
  ce = cudaMemcpyAsync(h_s.data(), d_s_raw, s_raw_bytes, cudaMemcpyDeviceToHost, st);
  if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
  cudaFree(d_s_raw);
  d_s_raw = nullptr;
  if (ce != cudaSuccess) {
    return fail("load_quantized_nvfp4: failed copying scales for s6b check");
  }
  int s_base = -1;
  if ((s_raw_bytes % 64) == 0 && cuda::marlin_can_pack_s6b_raw(h_s.data(), s_raw_bytes, &s_base, false)) {
    s_base = std::min(s_base, 192);
  } else {
    s_base = -1;
  }
  uint64_t s_store_bytes = s_raw_bytes;
  uint8_t* ds_final = d_s_rep;
  if (s_base >= 0) {
    s_store_bytes = (s_raw_bytes / 4) * 3;
    if (cudaMalloc(&d_s6b, s_store_bytes) == cudaSuccess) {
      ce = cuda::marlin_pack_s6b_device(d_s_rep, s_raw_bytes, d_s6b, s_base, false, st);
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
      if (ce == cudaSuccess) {
        cudaFree(d_s_rep);
        d_s_rep = nullptr;
        ds_final = d_s6b;
        d_s6b = nullptr;
      } else {
        cudaFree(d_s6b);
        d_s6b = nullptr;
        s_base = -1;
        s_store_bytes = s_raw_bytes;
      }
    } else {
      cudaGetLastError();
      s_base = -1;
      s_store_bytes = s_raw_bytes;
    }
  }
  out.is_nvfp4 = true;
  out.is_w4a4 = use_w4a4;
  out.is_w4a8 = use_w4a8;
  out.offloaded = false;
  out.N = N;
  out.K = K;
  out.s_base = s_base;
  out.b = d_b;
  out.s = ds_final;
  out.b_bytes = q_bytes;
  out.s_bytes = s_store_bytes;
  d_b = nullptr;
  d_s_rep = nullptr;
  if (resident_bytes) *resident_bytes += q_bytes + s_store_bytes + 4ULL;
  return true;
}

}  // namespace

bool load_quantized_nvfp4_proj_raw(
    const uint8_t* raw_data, bool is_f32, int N, int K, cudaStream_t st,
    LinearProj& out, uint64_t* resident_bytes, char* err_buf, size_t err_cap) {
  return load_quantized_nvfp4_parts_raw(
      raw_data, is_f32, N, nullptr, false, 0, K, st, out, resident_bytes, err_buf, err_cap);
}

bool load_quantized_nvfp4_fused_proj_raw(
    const uint8_t* raw0, bool is_f32_0, int N0,
    const uint8_t* raw1, bool is_f32_1, int N1,
    int K, cudaStream_t st,
    LinearProj& out, uint64_t* resident_bytes, char* err_buf, size_t err_cap) {
  return load_quantized_nvfp4_parts_raw(
      raw0, is_f32_0, N0, raw1, is_f32_1, N1, K, st, out, resident_bytes, err_buf, err_cap);
}

bool load_linear_proj_sliced(
    const WeightArchive& ar,
    const std::string& prefix,
    const WeightSlice& slice,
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
  (void)force_offload;
  (void)reserve_bytes;
  (void)offloaded_bytes;
  (void)max_stage_b;
  (void)max_stage_s;
  (void)max_stage_bf16;
  std::vector<std::pair<int, int>> ranges = slice.row_ranges;
  if (ranges.empty()) ranges.emplace_back(0, slice.full_N);
  int N = 0;
  for (const auto& rg : ranges) N += rg.second;
  const int k_off = slice.k_off;
  const int K = (slice.k_len > 0) ? slice.k_len : slice.full_K;
  if (N <= 0 || K <= 0 || k_off < 0 || k_off + K > slice.full_K) {
    set_err(err_buf, err_cap, "invalid WeightSlice for " + prefix);
    return false;
  }
  out.N = N;
  out.K = K;
  out.offloaded = false;

  if (slice.load_bias && ar.find(prefix + ".bias") != nullptr) {
    const TensorInfo* bti = ar.find(prefix + ".bias");
    const uint8_t* braw = bti ? ar.data_ptr(*bti) : nullptr;
    if (!braw) {
      out.free_all();
      set_err(err_buf, err_cap, "null bias pointer for " + prefix);
      return false;
    }
    std::vector<__nv_bfloat16> hb(static_cast<size_t>(N));
    size_t dst_r = 0;
    for (const auto& rg : ranges) {
      if (bti->dtype == "F32" && bti->nbytes == static_cast<size_t>(slice.full_N) * 4) {
        const float* fp = reinterpret_cast<const float*>(braw) + rg.first;
        for (int i = 0; i < rg.second; ++i) hb[dst_r + i] = __float2bfloat16_rn(fp[i]);
      } else if (bti->nbytes == static_cast<size_t>(slice.full_N) * 2) {
        std::memcpy(hb.data() + dst_r, reinterpret_cast<const __nv_bfloat16*>(braw) + rg.first,
                    static_cast<size_t>(rg.second) * 2);
      } else {
        out.free_all();
        set_err(err_buf, err_cap, "unexpected bias size for " + prefix);
        return false;
      }
      dst_r += static_cast<size_t>(rg.second);
    }
    if (cudaMalloc(&out.bias, static_cast<size_t>(N) * 2) != cudaSuccess ||
        cudaMemcpyAsync(out.bias, hb.data(), static_cast<size_t>(N) * 2, cudaMemcpyHostToDevice, st) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "OOM uploading sliced bias for " + prefix);
      return false;
    }
  }

  std::string err;
  if (ar.find(prefix + ".weight_scale_2") != nullptr) {
    if ((k_off & 15) != 0 || (K & 15) != 0 || (slice.full_K & 15) != 0) {
      out.free_all();
      set_err(err_buf, err_cap, "NVFP4 K-slice must be 16-aligned for " + prefix);
      return false;
    }
    out.is_nvfp4 = true;
    const uint64_t full_qb = static_cast<uint64_t>(slice.full_N) * (slice.full_K / 2);
    const uint64_t full_sb = static_cast<uint64_t>(slice.full_N) * (slice.full_K / 16);
    const uint8_t* qh_full = ar.require_tensor(prefix + ".weight", full_qb, &err);
    const uint8_t* sh_full = ar.require_tensor(prefix + ".weight_scale", full_sb, &err);
    const uint8_t* s2h = ar.require_tensor(prefix + ".weight_scale_2", 4, &err);
    if (!qh_full || !sh_full || !s2h) {
      out.free_all();
      set_err(err_buf, err_cap, "missing ModelOpt NVFP4 tensor for " + prefix + ": " + err);
      return false;
    }
    const size_t full_qrow = static_cast<size_t>(slice.full_K / 2);
    const size_t full_srow = static_cast<size_t>(slice.full_K / 16);
    const size_t loc_qrow = static_cast<size_t>(K / 2);
    const size_t loc_srow = static_cast<size_t>(K / 16);
    const uint64_t q_bytes = static_cast<uint64_t>(N) * loc_qrow;
    const uint64_t s_raw_bytes = static_cast<uint64_t>(N) * loc_srow;
    std::vector<uint8_t> q_cat(q_bytes);
    std::vector<uint8_t> s_cat(s_raw_bytes);
    size_t dst_row = 0;
    for (const auto& rg : ranges) {
      for (int r = 0; r < rg.second; ++r) {
        size_t src_row = static_cast<size_t>(rg.first + r);
        std::memcpy(q_cat.data() + dst_row * loc_qrow,
                    qh_full + src_row * full_qrow + static_cast<size_t>(k_off / 2), loc_qrow);
        std::memcpy(s_cat.data() + dst_row * loc_srow,
                    sh_full + src_row * full_srow + static_cast<size_t>(k_off / 16), loc_srow);
        ++dst_row;
      }
    }
    int s_base = -1;
    if ((s_raw_bytes % 64) == 0 && cuda::marlin_can_pack_s6b_raw(s_cat.data(), s_raw_bytes, &s_base, false)) {
      s_base = std::min<int>(s_base, 192);
    } else {
      s_base = -1;
    }
    const uint64_t s_store_bytes = (s_base >= 0) ? ((s_raw_bytes / 4) * 3) : s_raw_bytes;
    out.s_base = s_base;
    out.b_bytes = q_bytes;
    out.s_bytes = s_store_bytes;
    uint8_t *sq = nullptr, *ss = nullptr, *db = nullptr, *ds_raw = nullptr, *ds = nullptr;
    if (cudaMalloc(&sq, q_bytes) != cudaSuccess ||
        cudaMalloc(&ss, s_raw_bytes) != cudaSuccess ||
        cudaMalloc(&db, q_bytes) != cudaSuccess ||
        cudaMalloc(&ds_raw, s_raw_bytes) != cudaSuccess ||
        (s_base >= 0 && cudaMalloc(&ds, s_store_bytes) != cudaSuccess) ||
        cudaMalloc(&out.w_pts, 4) != cudaSuccess) {
      if (sq) cudaFree(sq);
      if (ss) cudaFree(ss);
      if (db) cudaFree(db);
      if (ds_raw) cudaFree(ds_raw);
      if (ds) cudaFree(ds);
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating sliced NVFP4 LinearProj: " + prefix);
      return false;
    }
    cudaError_t ce = cudaMemcpyAsync(sq, q_cat.data(), q_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, s_cat.data(), s_raw_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.w_pts, s2h, 4, cudaMemcpyHostToDevice, st);
    const bool use_w4a4 = use_w4a4_for_shape(N, K);
    const bool use_w4a8 = use_w4a8_for_shape(N, K);
    out.is_w4a4 = use_w4a4;
    out.is_w4a8 = use_w4a8;
    if (ce == cudaSuccess) {
      ce = cuda::marlin_repack_nvfp4(
          sq, ss, db, ds_raw, N, K,
          use_w4a4 ? MarlinMode::W4A4 : (use_w4a8 ? MarlinMode::W4A8 : MarlinMode::W4A16), false, st);
    }
    if (ce == cudaSuccess && s_base >= 0) {
      ce = cuda::marlin_pack_s6b_device(ds_raw, s_raw_bytes, ds, s_base, false, st);
    }
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
    cudaFree(sq);
    cudaFree(ss);
    uint8_t* ds_final = (s_base >= 0) ? ds : ds_raw;
    if (s_base >= 0) cudaFree(ds_raw);
    if (ce != cudaSuccess) {
      cudaFree(db);
      cudaFree(ds_final);
      out.free_all();
      set_err(err_buf, err_cap, std::string("CUDA error repacking sliced ") + prefix + ": " + cudaGetErrorString(ce));
      return false;
    }
    out.b = db;
    out.s = ds_final;
    *resident_bytes += q_bytes + s_store_bytes;
    return true;
  }

  // BF16 / F32 sliced linear projection.
  out.is_nvfp4 = false;
  const TensorInfo* ti = ar.find(prefix + ".weight");
  const uint8_t* raw = ti ? ar.data_ptr(*ti) : nullptr;
  const size_t full_elems = static_cast<size_t>(slice.full_N) * slice.full_K;
  if (!ti || !raw) {
    out.free_all();
    set_err(err_buf, err_cap, "missing sliced BF16 weight: " + prefix + ".weight");
    return false;
  }
  const bool is_f32 = (ti->dtype == "F32" && ti->nbytes == full_elems * 4);
  if (!is_f32 && ti->nbytes != full_elems * 2) {
    out.free_all();
    set_err(err_buf, err_cap, "size mismatch for sliced weight: " + prefix + ".weight");
    return false;
  }
  const size_t elems = static_cast<size_t>(N) * K;
  const uint64_t bytes = static_cast<uint64_t>(elems) * sizeof(__nv_bfloat16);
  out.bf16_bytes = bytes;
  std::vector<__nv_bfloat16> hbuf(elems);
  size_t dst_row = 0;
  for (const auto& rg : ranges) {
    for (int r = 0; r < rg.second; ++r) {
      size_t src_off = static_cast<size_t>(rg.first + r) * slice.full_K + k_off;
      __nv_bfloat16* dst_p = hbuf.data() + dst_row * K;
      if (is_f32) {
        const float* fp = reinterpret_cast<const float*>(raw) + src_off;
        for (int k = 0; k < K; ++k) dst_p[k] = __float2bfloat16_rn(fp[k]);
      } else {
        std::memcpy(dst_p, reinterpret_cast<const __nv_bfloat16*>(raw) + src_off,
                    static_cast<size_t>(K) * 2);
      }
      ++dst_row;
    }
  }
  if (cudaMalloc(&out.w_bf16, bytes) != cudaSuccess ||
      cudaMemcpyAsync(out.w_bf16, hbuf.data(), bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    out.free_all();
    set_err(err_buf, err_cap, "OOM/error uploading sliced BF16 weight: " + prefix);
    return false;
  }
  *resident_bytes += bytes;
  return true;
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
    uint64_t s_raw_bytes = static_cast<uint64_t>(N) * (K / 16);
    const uint8_t* qh = ar.require_tensor(prefix + ".weight", q_bytes, &err);
    const uint8_t* sh = ar.require_tensor(prefix + ".weight_scale", s_raw_bytes, &err);
    const uint8_t* s2h = ar.require_tensor(prefix + ".weight_scale_2", 4, &err);
    if (!qh || !sh || !s2h) {
      out.free_all();
      set_err(err_buf, err_cap, "missing ModelOpt NVFP4 tensor for " + prefix + ": " + err);
      return false;
    }
    int s_base = -1;
    if ((s_raw_bytes % 64) == 0 && cuda::marlin_can_pack_s6b_raw(sh, s_raw_bytes, &s_base, false)) {
      s_base = std::min<int>(s_base, 192);
    } else {
      s_base = -1;
    }
    uint64_t s_store_bytes = (s_base >= 0) ? ((s_raw_bytes / 4) * 3) : s_raw_bytes;
    out.s_base = s_base;
    out.b_bytes = q_bytes;
    out.s_bytes = s_store_bytes;
    uint8_t *sq = nullptr, *ss = nullptr, *db = nullptr, *ds_raw = nullptr, *ds = nullptr;
    if (cudaMalloc(&sq, q_bytes) != cudaSuccess ||
        cudaMalloc(&ss, s_raw_bytes) != cudaSuccess ||
        cudaMalloc(&db, q_bytes) != cudaSuccess ||
        cudaMalloc(&ds_raw, s_raw_bytes) != cudaSuccess ||
        (s_base >= 0 && cudaMalloc(&ds, s_store_bytes) != cudaSuccess) ||
        cudaMalloc(&out.w_pts, 4) != cudaSuccess) {
      if (sq) cudaFree(sq);
      if (ss) cudaFree(ss);
      if (db) cudaFree(db);
      if (ds_raw) cudaFree(ds_raw);
      if (ds) cudaFree(ds);
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating NVFP4 LinearProj: " + prefix);
      return false;
    }
    cudaError_t ce = cudaMemcpyAsync(sq, qh, q_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, sh, s_raw_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.w_pts, s2h, 4, cudaMemcpyHostToDevice, st);
    const bool use_w4a4 = use_w4a4_for_shape(N, K);
    const bool use_w4a8 = use_w4a8_for_shape(N, K);
    out.is_w4a4 = use_w4a4;
    out.is_w4a8 = use_w4a8;
    if (ce == cudaSuccess) {
      ce = cuda::marlin_repack_nvfp4(sq, ss, db, ds_raw, N, K,
                                     use_w4a4 ? MarlinMode::W4A4 : (use_w4a8 ? MarlinMode::W4A8 : MarlinMode::W4A16), false, st);
    }
    if (ce == cudaSuccess && s_base >= 0) {
      ce = cuda::marlin_pack_s6b_device(ds_raw, s_raw_bytes, ds, s_base, false, st);
    }
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
    cudaFree(sq);
    cudaFree(ss);
    uint8_t* ds_final = (s_base >= 0) ? ds : ds_raw;
    if (s_base >= 0) cudaFree(ds_raw);
    if (ce != cudaSuccess) {
      cudaFree(db);
      cudaFree(ds_final);
      out.free_all();
      set_err(err_buf, err_cap, std::string("CUDA error repacking ") + prefix + ": " + cudaGetErrorString(ce));
      return false;
    }
    if (out.offloaded) {
      if (cudaMallocHost(&out.h_b, q_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_s, s_store_bytes) != cudaSuccess) {
        cudaFree(db);
        cudaFree(ds_final);
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating pinned host RAM for " + prefix);
        return false;
      }
      ce = cudaMemcpyAsync(out.h_b, db, q_bytes, cudaMemcpyDeviceToHost, st);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.h_s, ds_final, s_store_bytes, cudaMemcpyDeviceToHost, st);
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
      cudaFree(db);
      cudaFree(ds_final);
      if (ce != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, std::string("CUDA D2H offload failed for ") + prefix + ": " + cudaGetErrorString(ce));
        return false;
      }
      if (q_bytes >= (1ULL << 20)) ar.advise_dontneed_range(qh, q_bytes);
      *offloaded_bytes += q_bytes + s_store_bytes;
      *max_stage_b = std::max(*max_stage_b, q_bytes);
      *max_stage_s = std::max(*max_stage_s, s_store_bytes);
      out.h_raw_parts = 1;
      out.h_raw_b[0] = qh;
      out.h_raw_s[0] = sh;
      std::memcpy(&out.h_raw_pts[0], s2h, 4);
      out.h_raw_n[0] = N;
    } else {
      out.b = db;
      out.s = ds_final;
      *resident_bytes += q_bytes + s_store_bytes;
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
    if (bytes >= (1ULL << 20)) ar.advise_dontneed_range(raw, bytes);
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
    uint64_t s_raw_bytes = uint64_t(N_total) * (K / 16);
    std::vector<uint8_t> q_cat(q_bytes);
    std::vector<uint8_t> s_cat(s_raw_bytes);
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
    int s_base = -1;
    if ((s_raw_bytes % 64) == 0 && cuda::marlin_can_pack_s6b_raw(s_cat.data(), s_raw_bytes, &s_base, false)) {
      s_base = std::min<int>(s_base, 192);
    } else {
      s_base = -1;
    }
    uint64_t s_store_bytes = (s_base >= 0) ? ((s_raw_bytes / 4) * 3) : s_raw_bytes;
    uint64_t est = q_bytes + s_store_bytes + 4;
    size_t cur_free = 0, cur_total = 0;
    bool auto_offload = false;
    if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
      if (cur_free < est + reserve_bytes) auto_offload = true;
    }
    bool offloaded = force_offload || auto_offload;
    if (offloaded && (!allow_offload || est > 256ULL * 1024 * 1024)) return 0;

    out.is_nvfp4 = true;
    out.offloaded = offloaded;
    out.N = N_total;
    out.K = K;
    out.s_base = s_base;
    out.b_bytes = q_bytes;
    out.s_bytes = s_store_bytes;
    uint8_t *sq = nullptr, *ss = nullptr, *db = nullptr, *ds_raw = nullptr, *ds = nullptr;
    if (cudaMalloc(&sq, q_bytes) != cudaSuccess ||
        cudaMalloc(&ss, s_raw_bytes) != cudaSuccess ||
        cudaMalloc(&db, q_bytes) != cudaSuccess ||
        cudaMalloc(&ds_raw, s_raw_bytes) != cudaSuccess ||
        (s_base >= 0 && cudaMalloc(&ds, s_store_bytes) != cudaSuccess) ||
        cudaMalloc(&out.w_pts, 4) != cudaSuccess) {
      if (sq) cudaFree(sq);
      if (ss) cudaFree(ss);
      if (db) cudaFree(db);
      if (ds_raw) cudaFree(ds_raw);
      if (ds) cudaFree(ds);
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating fused NVFP4 LinearProj: " + prefixes[0]);
      return -1;
    }
    cudaError_t ce = cudaMemcpyAsync(sq, q_cat.data(), q_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, s_cat.data(), s_raw_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.w_pts, ref_s2, 4, cudaMemcpyHostToDevice, st);
    const bool use_w4a4 = use_w4a4_for_shape(N_total, K);
    const bool use_w4a8 = use_w4a8_for_shape(N_total, K);
    out.is_w4a4 = use_w4a4;
    out.is_w4a8 = use_w4a8;
    if (ce == cudaSuccess) {
      ce = cuda::marlin_repack_nvfp4(sq, ss, db, ds_raw, N_total, K,
                                     use_w4a4 ? MarlinMode::W4A4 : (use_w4a8 ? MarlinMode::W4A8 : MarlinMode::W4A16), false, st);
    }
    if (ce == cudaSuccess && s_base >= 0) {
      ce = cuda::marlin_pack_s6b_device(ds_raw, s_raw_bytes, ds, s_base, false, st);
    }
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
    cudaFree(sq);
    cudaFree(ss);
    uint8_t* ds_final = (s_base >= 0) ? ds : ds_raw;
    if (s_base >= 0) cudaFree(ds_raw);
    if (ce != cudaSuccess) {
      cudaFree(db);
      cudaFree(ds_final);
      out.free_all();
      set_err(err_buf, err_cap, std::string("CUDA error repacking fused ") + prefixes[0] + ": " + cudaGetErrorString(ce));
      return -1;
    }
    if (offloaded) {
      if (cudaMallocHost(&out.h_b, q_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_s, s_store_bytes) != cudaSuccess) {
        cudaFree(db);
        cudaFree(ds_final);
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating pinned host RAM for fused " + prefixes[0]);
        return -1;
      }
      ce = cudaMemcpyAsync(out.h_b, db, q_bytes, cudaMemcpyDeviceToHost, st);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.h_s, ds_final, s_store_bytes, cudaMemcpyDeviceToHost, st);
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
      cudaFree(db);
      cudaFree(ds_final);
      if (ce != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, std::string("CUDA D2H failed for fused ") + prefixes[0] + ": " + cudaGetErrorString(ce));
        return -1;
      }
      *offloaded_bytes += q_bytes + s_store_bytes;
      *max_stage_b = std::max(*max_stage_b, q_bytes);
      *max_stage_s = std::max(*max_stage_s, s_store_bytes);
      if (prefixes.size() == 2) {
        out.h_raw_parts = 2;
        for (int i = 0; i < 2; ++i) {
          uint64_t qi = uint64_t(Ns[i]) * (K / 2);
          uint64_t si = uint64_t(Ns[i]) * (K / 16);
          out.h_raw_b[i] = ar.require_tensor(prefixes[i] + ".weight", qi, &err);
          out.h_raw_s[i] = ar.require_tensor(prefixes[i] + ".weight_scale", si, &err);
          std::memcpy(&out.h_raw_pts[i], ref_s2, 4);
          out.h_raw_n[i] = Ns[i];
        }
      }
    } else {
      out.b = db;
      out.s = ds_final;
      *resident_bytes += q_bytes + s_store_bytes;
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
    size_t err_cap,
    int ep_begin,
    int ep_end) {
  const int e_lo = (ep_end > ep_begin) ? ep_begin : 0;
  const int e_hi = (ep_end > ep_begin) ? ep_end : E;
  const int E_global = E;
  const int E_local = e_hi - e_lo;
  out.enabled = true;
  out.E = E_local;
  out.E_global = E_global;
  out.ep_begin = e_lo;
  out.ep_end = e_hi;
  out.top_k = top_k;
  out.H = H;
  out.moe_ffn = moe_ffn;

  if (!out.router_w) {
    out.router_w = load_bf16_tensor(ar, layer_pfx + ".mlp.gate.weight", size_t(E_global) * H, st, err_buf, err_cap);
    if (!out.router_w) {
      out.free_all();
      return false;
    }
    *resident_bytes += uint64_t(E_global) * H * sizeof(__nv_bfloat16);
  }
  E = E_local;

  const std::string e0_pfx = layer_pfx + ".mlp.experts.0";
  out.is_nvfp4 = (ar.find(e0_pfx + ".gate_proj.weight_scale_2") != nullptr);

  if (out.is_nvfp4) {
    bool can_fuse = ((moe_ffn % 64) == 0) && ((H % 64) == 0);
    std::string serr;
    uint8_t g_mn = 255, g_mx = 0, u_mn = 255, u_mx = 0, d_mn = 255, d_mx = 0;
    uint64_t single_gu_b = uint64_t(moe_ffn) * (H / 2);
    uint64_t single_gu_s_raw = uint64_t(moe_ffn) * (H / 16);
    uint64_t dn_b = uint64_t(H) * (moe_ffn / 2);
    uint64_t dn_s_raw = uint64_t(H) * (moe_ffn / 16);

    for (int le = 0; le < E; ++le) {
      std::string ep = layer_pfx + ".mlp.experts." + std::to_string(e_lo + le);
      if (can_fuse) {
        const uint8_t* sg2 = ar.require_tensor(ep + ".gate_proj.weight_scale_2", 4, &serr);
        const uint8_t* su2 = ar.require_tensor(ep + ".up_proj.weight_scale_2", 4, &serr);
        if (!sg2 || !su2) {
          can_fuse = false;
        } else {
          float g_s2 = 0.0f, u_s2 = 0.0f;
          std::memcpy(&g_s2, sg2, 4);
          std::memcpy(&u_s2, su2, 4);
          float ratio = (g_s2 > 0.0f) ? (u_s2 / g_s2) : 0.0f;
          if (!(g_s2 > 0.0f && u_s2 > 0.0f && ratio >= 0.05f && ratio <= 20.0f)) {
            can_fuse = false;
          }
        }
      }
      const uint8_t* gs = ar.require_tensor(ep + ".gate_proj.weight_scale", single_gu_s_raw, &serr);
      const uint8_t* us = ar.require_tensor(ep + ".up_proj.weight_scale", single_gu_s_raw, &serr);
      const uint8_t* ds = ar.require_tensor(ep + ".down_proj.weight_scale", dn_s_raw, &serr);
      if (gs) scan_s_minmax(gs, single_gu_s_raw, &g_mn, &g_mx); else { g_mn = 0; g_mx = 255; }
      if (us) scan_s_minmax(us, single_gu_s_raw, &u_mn, &u_mx); else { u_mn = 0; u_mx = 255; }
      if (ds) scan_s_minmax(ds, dn_s_raw, &d_mn, &d_mx); else { d_mn = 0; d_mx = 255; }
    }
    out.fused_gate_up = can_fuse;

    uint64_t gu_s_raw = out.fused_gate_up ? (2ULL * single_gu_s_raw) : single_gu_s_raw;
    out.dn_s_base = finalize_s6b_base(d_mn, d_mx, dn_s_raw);
    if (out.fused_gate_up) {
      out.gu_s_base = finalize_s6b_base(std::min(g_mn, u_mn), std::max(g_mx, u_mx), gu_s_raw);
      out.g_s_base = out.u_s_base = out.gu_s_base;
    } else {
      int gb = finalize_s6b_base(g_mn, g_mx, single_gu_s_raw);
      int ub = finalize_s6b_base(u_mn, u_mx, single_gu_s_raw);
      if (gb >= 0 && ub >= 0) {
        out.g_s_base = gb;
        out.u_s_base = ub;
      } else {
        out.g_s_base = out.u_s_base = -1;
      }
      out.gu_s_base = -1;
    }

    bool gu_is_s6b = out.fused_gate_up ? (out.gu_s_base >= 0) : (out.g_s_base >= 0 && out.u_s_base >= 0);
    uint64_t gu_s_store = gu_is_s6b ? ((gu_s_raw / 4) * 3) : gu_s_raw;
    uint64_t dn_s_store = (out.dn_s_base >= 0) ? ((dn_s_raw / 4) * 3) : dn_s_raw;

    out.gu_b_bytes = out.fused_gate_up ? (2ULL * single_gu_b) : single_gu_b;
    out.gu_s_bytes = gu_s_store;
    out.dn_b_bytes = dn_b;
    out.dn_s_bytes = dn_s_store;
    uint64_t total_slab = out.fused_gate_up
        ? uint64_t(E) * (out.gu_b_bytes + out.gu_s_bytes + out.dn_b_bytes + out.dn_s_bytes)
        : uint64_t(E) * (2ULL * (out.gu_b_bytes + out.gu_s_bytes) + out.dn_b_bytes + out.dn_s_bytes);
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
        const size_t packed_bytes = static_cast<size_t>(E) * out.exp_packed_stride;
        int can_map_host = 0;
        int cur_dev = 0;
        cudaGetDevice(&cur_dev);
        cudaDeviceGetAttribute(&can_map_host, cudaDevAttrCanMapHostMemory, cur_dev);
        bool mapped_ok = false;
        if (can_map_host) {
          if (cudaHostAlloc(&out.h_exp_packed, packed_bytes, cudaHostAllocMapped) == cudaSuccess) {
            if (cudaHostGetDevicePointer(&out.d_exp_packed_host, out.h_exp_packed, 0) == cudaSuccess &&
                out.d_exp_packed_host != nullptr) {
              mapped_ok = true;
            } else {
              cudaGetLastError();
              out.d_exp_packed_host = nullptr;
              mapped_ok = true;  // h_exp_packed is still valid pinned memory
            }
          } else {
            cudaGetLastError();
            out.h_exp_packed = nullptr;
            out.d_exp_packed_host = nullptr;
          }
        }
        if (!mapped_ok) {
          if (cudaMallocHost(&out.h_exp_packed, packed_bytes) != cudaSuccess) {
            out.free_all();
            set_err(err_buf, err_cap, "OOM allocating packed pinned host MoE slab for " + layer_pfx);
            return false;
          }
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
      uint64_t max_s_raw = std::max(gu_s_raw, dn_s_raw);
      uint64_t max_s_store = std::max(out.gu_s_bytes, out.dn_s_bytes);
      bool need_ds_raw = (out.gu_s_base >= 0 || out.dn_s_base >= 0);
      uint8_t *sq = nullptr, *ss = nullptr, *db = nullptr, *ds = nullptr, *ds_raw = nullptr;
      if (cudaMalloc(&sq, max_q) != cudaSuccess || cudaMalloc(&ss, max_s_raw) != cudaSuccess ||
          (need_ds_raw && cudaMalloc(&ds_raw, max_s_raw) != cudaSuccess) ||
          (out.offloaded && (cudaMalloc(&db, max_q) != cudaSuccess || cudaMalloc(&ds, max_s_store) != cudaSuccess))) {
        if (sq) cudaFree(sq);
        if (ss) cudaFree(ss);
        if (db) cudaFree(db);
        if (ds) cudaFree(ds);
        if (ds_raw) cudaFree(ds_raw);
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating transient MoE repack scratch for " + layer_pfx);
        return false;
      }
      std::vector<uint8_t> gu_q_cat(out.gu_b_bytes), gu_s_cat(gu_s_raw);
      std::vector<float> s2_gu(E), s2_d(E);
      if (out.offloaded) {
        out.h_raw_gate_b.assign(E, nullptr);
        out.h_raw_gate_s.assign(E, nullptr);
        out.h_raw_up_b.assign(E, nullptr);
        out.h_raw_up_s.assign(E, nullptr);
        out.h_raw_down_b.assign(E, nullptr);
        out.h_raw_down_s.assign(E, nullptr);
        out.h_raw_gate_pts.assign(E, 0.0f);
        out.h_raw_up_pts.assign(E, 0.0f);
        out.h_raw_down_pts.assign(E, 0.0f);
      }
      std::string err;
      bool ok = true;
      const char* moe_w4a4_env = std::getenv("SMIDDY_MOE_W4A4");
      const bool moe_w4a4_off = (moe_w4a4_env && std::string(moe_w4a4_env) == "0");
      const bool use_moe_w4a4 =
          get_w4a4_build_mode() && !moe_w4a4_off &&
          ((2 * moe_ffn) % 64) == 0 && (H % 64) == 0 && (moe_ffn % 64) == 0;
      const cuda::MarlinMode moe_mm = use_moe_w4a4 ? cuda::MarlinMode::W4A4 : cuda::MarlinMode::W4A16;
      out.is_w4a4 = use_moe_w4a4;
      for (int e = 0; e < E && ok; ++e) {
        std::string ep = layer_pfx + ".mlp.experts." + std::to_string(e_lo + e);
        size_t es = static_cast<size_t>(e);
        const uint8_t* gq = ar.require_tensor(ep + ".gate_proj.weight", single_gu_b, &err);
        const uint8_t* gs = ar.require_tensor(ep + ".gate_proj.weight_scale", single_gu_s_raw, &err);
        const uint8_t* gs2 = ar.require_tensor(ep + ".gate_proj.weight_scale_2", 4, &err);
        const uint8_t* uq = ar.require_tensor(ep + ".up_proj.weight", single_gu_b, &err);
        const uint8_t* us = ar.require_tensor(ep + ".up_proj.weight_scale", single_gu_s_raw, &err);
        const uint8_t* us2 = ar.require_tensor(ep + ".up_proj.weight_scale_2", 4, &err);
        const uint8_t* dq = ar.require_tensor(ep + ".down_proj.weight", out.dn_b_bytes, &err);
        const uint8_t* ds_h = ar.require_tensor(ep + ".down_proj.weight_scale", dn_s_raw, &err);
        const uint8_t* ds2 = ar.require_tensor(ep + ".down_proj.weight_scale_2", 4, &err);
        if (!gq || !gs || !gs2 || !uq || !us || !us2 || !dq || !ds_h || !ds2) {
          set_err(err_buf, err_cap, "missing fused MoE NVFP4 tensor for " + ep + ": " + err);
          ok = false;
          break;
        }
        float g_s2 = 0.0f, u_s2 = 0.0f, d_s2 = 0.0f;
        std::memcpy(&g_s2, gs2, 4);
        std::memcpy(&u_s2, us2, 4);
        std::memcpy(&d_s2, ds2, 4);
        s2_gu[e] = g_s2;
        s2_d[e] = d_s2 * (u_s2 / g_s2);
        if (out.offloaded) {
          out.h_raw_gate_b[e] = gq;
          out.h_raw_gate_s[e] = gs;
          out.h_raw_up_b[e] = uq;
          out.h_raw_up_s[e] = us;
          out.h_raw_down_b[e] = dq;
          out.h_raw_down_s[e] = ds_h;
          out.h_raw_gate_pts[e] = g_s2;
          out.h_raw_up_pts[e] = u_s2;
          out.h_raw_down_pts[e] = d_s2;
        }
        std::memcpy(gu_q_cat.data(), gq, single_gu_b);
        std::memcpy(gu_q_cat.data() + single_gu_b, uq, single_gu_b);
        std::memcpy(gu_s_cat.data(), gs, single_gu_s_raw);
        std::memcpy(gu_s_cat.data() + single_gu_s_raw, us, single_gu_s_raw);

        cudaError_t ce = cudaMemcpyAsync(sq, gu_q_cat.data(), out.gu_b_bytes, cudaMemcpyHostToDevice, st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, gu_s_cat.data(), gu_s_raw, cudaMemcpyHostToDevice, st);
        uint8_t* rb = out.offloaded ? db : (out.gate_up_b + es * out.gu_b_bytes);
        uint8_t* rs = out.offloaded ? ds : (out.gate_up_s + es * out.gu_s_bytes);
        uint8_t* rs_repack = (out.gu_s_base >= 0) ? ds_raw : rs;
        if (ce == cudaSuccess) ce = cuda::marlin_repack_nvfp4(sq, ss, rb, rs_repack, 2 * moe_ffn, H, moe_mm, false, st);
        if (ce == cudaSuccess && out.gu_s_base >= 0) {
          ce = cuda::marlin_pack_s6b_device(ds_raw, gu_s_raw, rs, out.gu_s_base, false, st);
        }
        if (ce == cudaSuccess && out.offloaded) {
          uint8_t* rec = out.h_exp_packed + es * out.exp_packed_stride;
          ce = cudaMemcpyAsync(rec + out.off_gu_b, rb, out.gu_b_bytes, cudaMemcpyDeviceToHost, st);
          if (ce == cudaSuccess) ce = cudaMemcpyAsync(rec + out.off_gu_s, rs, out.gu_s_bytes, cudaMemcpyDeviceToHost, st);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);

        if (ce == cudaSuccess) ce = cudaMemcpyAsync(sq, dq, out.dn_b_bytes, cudaMemcpyHostToDevice, st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, ds_h, dn_s_raw, cudaMemcpyHostToDevice, st);
        rb = out.offloaded ? db : (out.down_b + es * out.dn_b_bytes);
        rs = out.offloaded ? ds : (out.down_s + es * out.dn_s_bytes);
        rs_repack = (out.dn_s_base >= 0) ? ds_raw : rs;
        if (ce == cudaSuccess) ce = cuda::marlin_repack_nvfp4(sq, ss, rb, rs_repack, H, moe_ffn, moe_mm, false, st);
        if (ce == cudaSuccess && out.dn_s_base >= 0) {
          ce = cuda::marlin_pack_s6b_device(ds_raw, dn_s_raw, rs, out.dn_s_base, false, st);
        }
        if (ce == cudaSuccess && out.offloaded) {
          uint8_t* rec = out.h_exp_packed + es * out.exp_packed_stride;
          ce = cudaMemcpyAsync(rec + out.off_dn_b, rb, out.dn_b_bytes, cudaMemcpyDeviceToHost, st);
          if (ce == cudaSuccess) ce = cudaMemcpyAsync(rec + out.off_dn_s, rs, out.dn_s_bytes, cudaMemcpyDeviceToHost, st);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
        if (ce != cudaSuccess) {
          set_err(err_buf, err_cap, std::string("CUDA error repacking fused MoE ") + ep + ": " + cudaGetErrorString(ce));
          ok = false;
        } else {
          ar.advise_dontneed_range(gq, single_gu_b);
          ar.advise_dontneed_range(uq, single_gu_b);
          ar.advise_dontneed_range(dq, out.dn_b_bytes);
        }
      }
      cudaFree(sq);
      cudaFree(ss);
      if (db) cudaFree(db);
      if (ds) cudaFree(ds);
      if (ds_raw) cudaFree(ds_raw);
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
        *max_stage_s = std::max(*max_stage_s, max_s_store);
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

    uint64_t max_q = std::max(out.gu_b_bytes, out.dn_b_bytes);
    uint64_t max_s_raw = std::max(single_gu_s_raw, dn_s_raw);
    uint64_t max_s_store = std::max(out.gu_s_bytes, out.dn_s_bytes);
    bool need_ds_raw = (out.g_s_base >= 0 || out.u_s_base >= 0 || out.dn_s_base >= 0);
    uint8_t *sq = nullptr, *ss = nullptr, *db = nullptr, *ds = nullptr, *ds_raw = nullptr;
    if (cudaMalloc(&sq, max_q) != cudaSuccess || cudaMalloc(&ss, max_s_raw) != cudaSuccess ||
        (need_ds_raw && cudaMalloc(&ds_raw, max_s_raw) != cudaSuccess) ||
        (out.offloaded && (cudaMalloc(&db, max_q) != cudaSuccess || cudaMalloc(&ds, max_s_store) != cudaSuccess))) {
      if (sq) cudaFree(sq);
      if (ss) cudaFree(ss);
      if (db) cudaFree(db);
      if (ds) cudaFree(ds);
      if (ds_raw) cudaFree(ds_raw);
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating transient MoE repack scratch for " + layer_pfx);
      return false;
    }

    std::vector<float> s2_g(E), s2_u(E), s2_d(E);
    if (out.offloaded) {
      out.h_raw_gate_b.assign(E, nullptr);
      out.h_raw_gate_s.assign(E, nullptr);
      out.h_raw_up_b.assign(E, nullptr);
      out.h_raw_up_s.assign(E, nullptr);
      out.h_raw_down_b.assign(E, nullptr);
      out.h_raw_down_s.assign(E, nullptr);
      out.h_raw_gate_pts.assign(E, 0.0f);
      out.h_raw_up_pts.assign(E, 0.0f);
      out.h_raw_down_pts.assign(E, 0.0f);
    }
    std::string err;
    cudaError_t ce = cudaSuccess;
    auto repack_one = [&](const std::string& pfx, int N, int K, uint64_t qb, uint64_t sb_raw, uint64_t sb_store,
                          int s_base,
                          uint8_t* dst_dev, uint8_t* dst_s_dev, uint8_t* dst_host, uint8_t* dst_s_host,
                          float* out_s2,
                          const uint8_t** raw_b_out, const uint8_t** raw_s_out, float* raw_pts_out) -> bool {
      const uint8_t* qh = ar.require_tensor(pfx + ".weight", qb, &err);
      const uint8_t* sh = ar.require_tensor(pfx + ".weight_scale", sb_raw, &err);
      const uint8_t* s2h = ar.require_tensor(pfx + ".weight_scale_2", 4, &err);
      if (!qh || !sh || !s2h) {
        set_err(err_buf, err_cap, "missing MoE NVFP4 tensor for " + pfx + ": " + err);
        return false;
      }
      std::memcpy(out_s2, s2h, 4);
      if (raw_b_out) *raw_b_out = qh;
      if (raw_s_out) *raw_s_out = sh;
      if (raw_pts_out) *raw_pts_out = *out_s2;
      ce = cudaMemcpyAsync(sq, qh, qb, cudaMemcpyHostToDevice, st);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, sh, sb_raw, cudaMemcpyHostToDevice, st);
      uint8_t* rep_b = out.offloaded ? db : dst_dev;
      uint8_t* rep_s = out.offloaded ? ds : dst_s_dev;
      uint8_t* rep_s_raw = (s_base >= 0) ? ds_raw : rep_s;
      if (ce == cudaSuccess) ce = cuda::marlin_repack_nvfp4(sq, ss, rep_b, rep_s_raw, N, K, MarlinMode::W4A16, false, st);
      if (ce == cudaSuccess && s_base >= 0) {
        ce = cuda::marlin_pack_s6b_device(ds_raw, sb_raw, rep_s, s_base, false, st);
      }
      if (ce == cudaSuccess && out.offloaded) {
        ce = cudaMemcpyAsync(dst_host, rep_b, qb, cudaMemcpyDeviceToHost, st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(dst_s_host, rep_s, sb_store, cudaMemcpyDeviceToHost, st);
      }
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
      if (ce != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("CUDA error repacking MoE ") + pfx + ": " + cudaGetErrorString(ce));
        return false;
      }
      ar.advise_dontneed_range(qh, qb);
      return true;
    };

    bool ok = true;
    for (int e = 0; e < E && ok; ++e) {
      std::string ep = layer_pfx + ".mlp.experts." + std::to_string(e_lo + e);
      size_t e_sz = static_cast<size_t>(e);
      ok = repack_one(ep + ".gate_proj", moe_ffn, H, out.gu_b_bytes, single_gu_s_raw, out.gu_s_bytes,
                      out.g_s_base,
                      out.gate_b ? out.gate_b + e_sz * out.gu_b_bytes : nullptr,
                      out.gate_s ? out.gate_s + e_sz * out.gu_s_bytes : nullptr,
                      out.h_gate_b ? out.h_gate_b + e_sz * out.gu_b_bytes : nullptr,
                      out.h_gate_s ? out.h_gate_s + e_sz * out.gu_s_bytes : nullptr,
                      &s2_g[e],
                      out.offloaded ? &out.h_raw_gate_b[e] : nullptr,
                      out.offloaded ? &out.h_raw_gate_s[e] : nullptr,
                      out.offloaded ? &out.h_raw_gate_pts[e] : nullptr) &&
           repack_one(ep + ".up_proj", moe_ffn, H, out.gu_b_bytes, single_gu_s_raw, out.gu_s_bytes,
                      out.u_s_base,
                      out.up_b ? out.up_b + e_sz * out.gu_b_bytes : nullptr,
                      out.up_s ? out.up_s + e_sz * out.gu_s_bytes : nullptr,
                      out.h_up_b ? out.h_up_b + e_sz * out.gu_b_bytes : nullptr,
                      out.h_up_s ? out.h_up_s + e_sz * out.gu_s_bytes : nullptr,
                      &s2_u[e],
                      out.offloaded ? &out.h_raw_up_b[e] : nullptr,
                      out.offloaded ? &out.h_raw_up_s[e] : nullptr,
                      out.offloaded ? &out.h_raw_up_pts[e] : nullptr) &&
           repack_one(ep + ".down_proj", H, moe_ffn, out.dn_b_bytes, dn_s_raw, out.dn_s_bytes,
                      out.dn_s_base,
                      out.down_b ? out.down_b + e_sz * out.dn_b_bytes : nullptr,
                      out.down_s ? out.down_s + e_sz * out.dn_s_bytes : nullptr,
                      out.h_down_b ? out.h_down_b + e_sz * out.dn_b_bytes : nullptr,
                      out.h_down_s ? out.h_down_s + e_sz * out.dn_s_bytes : nullptr,
                      &s2_d[e],
                      out.offloaded ? &out.h_raw_down_b[e] : nullptr,
                      out.offloaded ? &out.h_raw_down_s[e] : nullptr,
                      out.offloaded ? &out.h_raw_down_pts[e] : nullptr);
    }
    cudaFree(sq);
    cudaFree(ss);
    if (db) cudaFree(db);
    if (ds) cudaFree(ds);
    if (ds_raw) cudaFree(ds_raw);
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
      *max_stage_s = std::max(*max_stage_s, max_s_store);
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
    if (out.offloaded && bytes >= (1ULL << 20)) {
      ar.advise_dontneed_range(raw, bytes);
    }
    return true;
  };
  bool ok = true;
  for (int e = 0; e < E && ok; ++e) {
    std::string ep = layer_pfx + ".mlp.experts." + std::to_string(e_lo + e);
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

cudaError_t run_expert_proj(
    RuntimeContext& ctx,
    const MoEBlock& moe,
    int e,
    int kind,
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
      cudaError_t ce = cudaMemcpyAsync(ctx.d_stage_b, hb, qb, cudaMemcpyHostToDevice, ctx.stream);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(ctx.d_stage_s, hs, sb, cudaMemcpyHostToDevice, ctx.stream);
      if (ce != cudaSuccess) return ce;
      b_ptr = ctx.d_stage_b;
      s_ptr = ctx.d_stage_s;
    } else {
      b_ptr = (kind == 3 ? moe.gate_up_b : ((kind == 0) ? moe.gate_b : (kind == 1) ? moe.up_b : moe.down_b)) + e_sz * qb;
      s_ptr = (kind == 3 ? moe.gate_up_s : ((kind == 0) ? moe.gate_s : (kind == 1) ? moe.up_s : moe.down_s)) + e_sz * sb;
    }
    const int s_base = (kind == 3) ? moe.gu_s_base : ((kind == 0) ? moe.g_s_base : (kind == 1) ? moe.u_s_base : moe.dn_s_base);
    if (moe.is_w4a4) {
      if (M <= RuntimeContext::kMaxVerifyM) {
        return cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
            in, reinterpret_cast<const uint4*>(b_ptr), reinterpret_cast<const uint4*>(s_ptr),
            w_pts, out, M, N, K, ctx.stream, s_base);
      }
      if (ctx.w4a4_a_fp4 != nullptr && static_cast<size_t>(M) * K <= ctx.w4a4_a_cap_elems) {
        cudaError_t ce = cuda::quant_bf16_to_nvfp4(
            in, nullptr, ctx.w4a4_a_fp4, ctx.w4a4_a_sc, M, K, ctx.stream);
        if (ce == cudaSuccess) {
          ce = cuda::marlin_w4a4_linear(
              ctx.w4a4_a_fp4, ctx.w4a4_a_sc, nullptr,
              reinterpret_cast<const uint4*>(b_ptr), reinterpret_cast<const uint4*>(s_ptr),
              w_pts, false, out, M, N, K, ctx.stream, s_base);
        }
        return ce;
      }
      return cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
          in, reinterpret_cast<const uint4*>(b_ptr), reinterpret_cast<const uint4*>(s_ptr),
          w_pts, out, M, N, K, ctx.stream, s_base);
    }
    return cuda::marlin_w4a16_linear(
        in, reinterpret_cast<const uint4*>(b_ptr), reinterpret_cast<const uint4*>(s_ptr),
        w_pts, false, out, M, N, K, ctx.stream, s_base);
  }
  uint64_t bytes = (kind == 2) ? moe.dn_bf16_bytes : moe.gu_bf16_bytes;
  size_t elem_off = e_sz * (static_cast<size_t>(N) * K);
  const __nv_bfloat16* w_ptr = nullptr;
  if (moe.offloaded) {
    const __nv_bfloat16* hw = ((kind == 0) ? moe.h_gate_bf16 : (kind == 1) ? moe.h_up_bf16 : moe.h_down_bf16) + elem_off;
    cudaError_t ce = cudaMemcpyAsync(ctx.d_stage_bf16, hw, bytes, cudaMemcpyHostToDevice, ctx.stream);
    if (ce != cudaSuccess) return ce;
    w_ptr = ctx.d_stage_bf16;
  } else {
    w_ptr = ((kind == 0) ? moe.gate_bf16 : (kind == 1) ? moe.up_bf16 : moe.down_bf16) + elem_off;
  }
  return cuda::generic_bf16_linear(in, w_ptr, out, M, N, K, ctx.stream);
}

namespace {
inline bool w4a4_nosplit_sm120_dev(int dev) {
  static int cached[16] = {};
  if (dev < 0 || dev >= 16) return false;
  if (cached[dev] == 0) {
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
      cached[dev] = (maj * 10 + min == 120) ? 1 : -1;
    } else {
      cached[dev] = -1;
    }
  }
  return cached[dev] > 0;
}

inline bool use_w4a4_decode_nosplit(const RuntimeContext& ctx, const LinearProj& proj, int M) {
  static const bool enabled_all =
      (std::getenv("SMIDDY_W4A4_DECODE_NOSPLIT") &&
       std::string(std::getenv("SMIDDY_W4A4_DECODE_NOSPLIT")) == "1");
  static const bool enabled_smallk =
      !(std::getenv("SMIDDY_W4A4_DECODE_NOSPLIT_SMALLK") &&
        std::string(std::getenv("SMIDDY_W4A4_DECODE_NOSPLIT_SMALLK")) == "0");
  if (proj.offloaded || M < 1 || M > 16 ||
      (proj.N % 64) != 0 || (proj.K % 64) != 0 ||
      !w4a4_nosplit_sm120_dev(ctx.device_id)) {
    return false;
  }
  if (enabled_smallk && proj.K <= 512 && proj.N >= 2048) return true;
  return enabled_all && proj.N >= 1024 && proj.N <= 16384;
}
}  // namespace

cudaError_t run_linear(
    RuntimeContext& ctx,
    const LinearProj& proj,
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int M) {
  cudaError_t ce = cudaSuccess;
  if (proj.is_nvfp4 && proj.offloaded && M >= 1 && M <= RuntimeContext::kMaxVerifyM && !ctx.in_graph_capture &&
      ctx.cpu_offload_gemv && ctx.cpu_pool != nullptr && proj.h_raw_parts > 0 &&
      ctx.h_cpu_in != nullptr && ctx.h_cpu_out != nullptr) {
    ce = cudaMemcpyAsync(ctx.h_cpu_in, in, static_cast<size_t>(M) * proj.K * 2, cudaMemcpyDeviceToHost, ctx.stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(ctx.stream);
    if (ce != cudaSuccess) return ce;
    cpu::bf16_to_f32(ctx.h_cpu_in, ctx.cpu_x_f32.data(), M * proj.K);
    int n_off = 0;
    for (int part = 0; part < proj.h_raw_parts; ++part) {
      if (M == 1) {
        cpu::nvfp4_gemv_f32(
            *ctx.cpu_pool, ctx.cpu_x_f32.data(),
            proj.h_raw_b[part], proj.h_raw_s[part], proj.h_raw_pts[part],
            ctx.cpu_y_f32.data() + n_off, proj.h_raw_n[part], proj.K);
      } else {
        std::vector<float> tmp_part(static_cast<size_t>(M) * proj.h_raw_n[part]);
        cpu::nvfp4_gemv_batch_f32(
            *ctx.cpu_pool, ctx.cpu_x_f32.data(), M,
            proj.h_raw_b[part], proj.h_raw_s[part], proj.h_raw_pts[part],
            tmp_part.data(), proj.h_raw_n[part], proj.K);
        for (int m = 0; m < M; ++m) {
          std::memcpy(ctx.cpu_y_f32.data() + static_cast<size_t>(m) * proj.N + n_off,
                      tmp_part.data() + static_cast<size_t>(m) * proj.h_raw_n[part],
                      static_cast<size_t>(proj.h_raw_n[part]) * sizeof(float));
        }
      }
      n_off += proj.h_raw_n[part];
    }
    cpu::f32_to_bf16(ctx.cpu_y_f32.data(), ctx.h_cpu_out, M * proj.N);
    ce = cudaMemcpyAsync(out, ctx.h_cpu_out, static_cast<size_t>(M) * proj.N * 2, cudaMemcpyHostToDevice, ctx.stream);
    if (ce == cudaSuccess && proj.bias != nullptr) {
      ce = cuda::generic_add_bias_bf16(out, proj.bias, M, proj.N, ctx.stream);
    }
    return ce;
  }
  if (proj.is_nvfp4) {
    const uint8_t* b_ptr = proj.b;
    const uint8_t* s_ptr = proj.s;
    if (proj.offloaded) {
      ce = cudaMemcpyAsync(ctx.d_stage_b, proj.h_b, proj.b_bytes, cudaMemcpyHostToDevice, ctx.stream);
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(ctx.d_stage_s, proj.h_s, proj.s_bytes, cudaMemcpyHostToDevice, ctx.stream);
      }
      if (ce != cudaSuccess) return ce;
      b_ptr = ctx.d_stage_b;
      s_ptr = ctx.d_stage_s;
    }
    static const bool use_smalln_splitk =
        !(std::getenv("SMIDDY_SMALLN_LINEAR_SPLITK") &&
          std::string(std::getenv("SMIDDY_SMALLN_LINEAR_SPLITK")) == "0");
    if (use_smalln_splitk && !proj.offloaded && !proj.is_w4a8 && M >= 1 && M <= 16 &&
        proj.N <= 512 && proj.K >= 2048 && (proj.N % 64) == 0 && (proj.K % 64) == 0) {
      ce = cuda::generic_marlin_w4a4b_w4a16_smalln_splitk_bf16(
          in,
          reinterpret_cast<const uint4*>(b_ptr),
          reinterpret_cast<const uint4*>(s_ptr),
          proj.w_pts, out, M, proj.N, proj.K, proj.is_w4a4, ctx.stream, proj.s_base);
    } else if (proj.is_w4a4 && ctx.w4a4_a_fp4 != nullptr &&
               static_cast<size_t>(M) * proj.K <= ctx.w4a4_a_cap_elems) {
      ce = cuda::quant_bf16_to_nvfp4(
          in, nullptr, ctx.w4a4_a_fp4, ctx.w4a4_a_sc, M, proj.K, ctx.stream);
      if (ce == cudaSuccess) {
        if (use_w4a4_decode_nosplit(ctx, proj, M)) {
          ce = cuda::generic_marlin_w4a4_decode_nosplit_bf16(
              ctx.w4a4_a_fp4, ctx.w4a4_a_sc,
              reinterpret_cast<const uint4*>(b_ptr),
              reinterpret_cast<const uint4*>(s_ptr),
              proj.w_pts, out, M, proj.N, proj.K, ctx.stream, proj.s_base);
        } else {
          ce = cuda::marlin_w4a4_linear(
              ctx.w4a4_a_fp4, ctx.w4a4_a_sc, nullptr,
              reinterpret_cast<const uint4*>(b_ptr),
              reinterpret_cast<const uint4*>(s_ptr),
              proj.w_pts, false, out, M, proj.N, proj.K, ctx.stream, proj.s_base);
        }
      }
    } else if (proj.is_w4a8 && ctx.w4a8_a_fp8 != nullptr &&
               static_cast<size_t>(M) * proj.K <= ctx.w4a8_a_cap_elems &&
               (proj.K & 7) == 0) {
      ce = cuda::generic_quant_bf16_to_fp8_e4m3(
          in, ctx.w4a8_a_fp8, ctx.w4a8_a_sc, M, proj.K, ctx.stream);
      if (ce == cudaSuccess) {
        ce = cuda::marlin_w4a8_linear(
            ctx.w4a8_a_fp8, ctx.w4a8_a_sc,
            reinterpret_cast<const uint4*>(b_ptr),
            reinterpret_cast<const uint4*>(s_ptr),
            proj.w_pts, false, out, M, proj.N, proj.K, ctx.stream, proj.s_base, false);
      }
    } else if (ctx.use_w4a8 && !proj.is_w4a4 && M >= 32 &&
               (proj.N % 128) == 0 && (proj.K % 64) == 0 &&
               ctx.w4a8_a_fp8 != nullptr &&
               static_cast<size_t>(M) * proj.K <= ctx.w4a8_a_cap_elems) {
      ce = cuda::generic_quant_bf16_to_fp8_e4m3(
          in, ctx.w4a8_a_fp8, ctx.w4a8_a_sc, M, proj.K, ctx.stream);
      if (ce == cudaSuccess) {
        ce = cuda::generic_marlin_w4a16b_w4a8_linear_bf16(
            ctx.w4a8_a_fp8, ctx.w4a8_a_sc,
            reinterpret_cast<const uint4*>(b_ptr),
            reinterpret_cast<const uint4*>(s_ptr),
            proj.w_pts, out, M, proj.N, proj.K, ctx.stream, proj.s_base);
      }
    } else {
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
          ctx.stream,
          proj.s_base);
    }
  } else {
    const __nv_bfloat16* w_ptr = proj.w_bf16;
    if (proj.offloaded) {
      ce = cudaMemcpyAsync(ctx.d_stage_bf16, proj.h_bf16, proj.bf16_bytes, cudaMemcpyHostToDevice, ctx.stream);
      if (ce != cudaSuccess) return ce;
      w_ptr = ctx.d_stage_bf16;
    }
    ce = cuda::generic_bf16_linear(in, w_ptr, out, M, proj.N, proj.K, ctx.stream);
  }
  if (ce == cudaSuccess && proj.bias != nullptr) {
    ce = cuda::generic_add_bias_bf16(out, proj.bias, M, proj.N, ctx.stream);
  }
  return ce;
}

bool can_w4a4_linear(
    const RuntimeContext& ctx,
    const LinearProj& proj,
    int M) {
  return proj.is_nvfp4 && !proj.offloaded && proj.is_w4a4 &&
         ctx.w4a4_a_fp4 != nullptr &&
         static_cast<size_t>(M) * proj.K <= ctx.w4a4_a_cap_elems;
}

cudaError_t quant_w4a4_input(
    RuntimeContext& ctx,
    const __nv_bfloat16* in,
    int M,
    int K) {
  return cuda::quant_bf16_to_nvfp4(
      in, nullptr, ctx.w4a4_a_fp4, ctx.w4a4_a_sc, M, K, ctx.stream);
}

cudaError_t run_linear_w4a4_prequant(
    RuntimeContext& ctx,
    const LinearProj& proj,
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int M,
    bool input_is_quantized) {
  static const bool use_smalln_splitk =
      !(std::getenv("SMIDDY_SMALLN_LINEAR_SPLITK") &&
        std::string(std::getenv("SMIDDY_SMALLN_LINEAR_SPLITK")) == "0");
  if (use_smalln_splitk && proj.is_nvfp4 && !proj.offloaded && !proj.is_w4a8 && M >= 1 && M <= 16 &&
      proj.N <= 512 && proj.K >= 2048 && (proj.N % 64) == 0 && (proj.K % 64) == 0) {
    cudaError_t ce = cuda::generic_marlin_w4a4b_w4a16_smalln_splitk_bf16(
        in,
        reinterpret_cast<const uint4*>(proj.b),
        reinterpret_cast<const uint4*>(proj.s),
        proj.w_pts, out, M, proj.N, proj.K, proj.is_w4a4, ctx.stream, proj.s_base);
    if (ce == cudaSuccess && proj.bias != nullptr) {
      ce = cuda::generic_add_bias_bf16(out, proj.bias, M, proj.N, ctx.stream);
    }
    return ce;
  }
  if (input_is_quantized && can_w4a4_linear(ctx, proj, M)) {
    cudaError_t ce = use_w4a4_decode_nosplit(ctx, proj, M)
        ? cuda::generic_marlin_w4a4_decode_nosplit_bf16(
              ctx.w4a4_a_fp4, ctx.w4a4_a_sc,
              reinterpret_cast<const uint4*>(proj.b),
              reinterpret_cast<const uint4*>(proj.s),
              proj.w_pts, out, M, proj.N, proj.K, ctx.stream, proj.s_base)
        : cuda::marlin_w4a4_linear(
              ctx.w4a4_a_fp4, ctx.w4a4_a_sc, nullptr,
              reinterpret_cast<const uint4*>(proj.b),
              reinterpret_cast<const uint4*>(proj.s),
              proj.w_pts, false, out, M, proj.N, proj.K, ctx.stream, proj.s_base);
    if (ce == cudaSuccess && proj.bias != nullptr) {
      ce = cuda::generic_add_bias_bf16(out, proj.bias, M, proj.N, ctx.stream);
    }
    return ce;
  }
  return run_linear(ctx, proj, in, out, M);
}

cudaError_t prefetch_dense_nvfp4(RuntimeContext& ctx, const LinearProj& p, int slot) {
  cudaError_t ce = cudaStreamWaitEvent(ctx.dma_stream, ctx.dma_done_ev[slot], 0);
  if (ce == cudaSuccess) {
    ce = cudaMemcpyAsync(ctx.d_lin_b[slot], p.h_b, p.b_bytes, cudaMemcpyHostToDevice, ctx.dma_stream);
  }
  if (ce == cudaSuccess) {
    ce = cudaMemcpyAsync(ctx.d_lin_s[slot], p.h_s, p.s_bytes, cudaMemcpyHostToDevice, ctx.dma_stream);
  }
  if (ce == cudaSuccess) {
    ce = cudaEventRecord(ctx.dma_ready_ev[slot], ctx.dma_stream);
  }
  return ce;
}

cudaError_t run_prefetched_nvfp4(
    RuntimeContext& ctx,
    const LinearProj& p,
    int slot,
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int M) {
  cudaError_t ce = cudaStreamWaitEvent(ctx.stream, ctx.dma_ready_ev[slot], 0);
  if (ce == cudaSuccess) {
    if (p.is_w4a4 && ctx.w4a4_a_fp4 != nullptr &&
        static_cast<size_t>(M) * p.K <= ctx.w4a4_a_cap_elems) {
      ce = cuda::quant_bf16_to_nvfp4(
          in, nullptr, ctx.w4a4_a_fp4, ctx.w4a4_a_sc, M, p.K, ctx.stream);
      if (ce == cudaSuccess) {
        ce = cuda::marlin_w4a4_linear(
            ctx.w4a4_a_fp4, ctx.w4a4_a_sc, nullptr,
            reinterpret_cast<const uint4*>(ctx.d_lin_b[slot]),
            reinterpret_cast<const uint4*>(ctx.d_lin_s[slot]),
            p.w_pts, false, out, M, p.N, p.K, ctx.stream, p.s_base);
      }
    } else if (p.is_w4a8 && ctx.w4a8_a_fp8 != nullptr &&
               static_cast<size_t>(M) * p.K <= ctx.w4a8_a_cap_elems &&
               (p.K & 7) == 0) {
      ce = cuda::generic_quant_bf16_to_fp8_e4m3(
          in, ctx.w4a8_a_fp8, ctx.w4a8_a_sc, M, p.K, ctx.stream);
      if (ce == cudaSuccess) {
        ce = cuda::marlin_w4a8_linear(
            ctx.w4a8_a_fp8, ctx.w4a8_a_sc,
            reinterpret_cast<const uint4*>(ctx.d_lin_b[slot]),
            reinterpret_cast<const uint4*>(ctx.d_lin_s[slot]),
            p.w_pts, false, out, M, p.N, p.K, ctx.stream, p.s_base, false);
      }
    } else if (ctx.use_w4a8 && !p.is_w4a4 && M >= 32 &&
               (p.N % 128) == 0 && (p.K % 64) == 0 &&
               ctx.w4a8_a_fp8 != nullptr &&
               static_cast<size_t>(M) * p.K <= ctx.w4a8_a_cap_elems) {
      ce = cuda::generic_quant_bf16_to_fp8_e4m3(
          in, ctx.w4a8_a_fp8, ctx.w4a8_a_sc, M, p.K, ctx.stream);
      if (ce == cudaSuccess) {
        ce = cuda::generic_marlin_w4a16b_w4a8_linear_bf16(
            ctx.w4a8_a_fp8, ctx.w4a8_a_sc,
            reinterpret_cast<const uint4*>(ctx.d_lin_b[slot]),
            reinterpret_cast<const uint4*>(ctx.d_lin_s[slot]),
            p.w_pts, out, M, p.N, p.K, ctx.stream, p.s_base);
      }
    } else {
      ce = cuda::marlin_w4a16_linear(
          in,
          reinterpret_cast<const uint4*>(ctx.d_lin_b[slot]),
          reinterpret_cast<const uint4*>(ctx.d_lin_s[slot]),
          p.w_pts, false, out, M, p.N, p.K, ctx.stream, p.s_base);
    }
  }
  if (ce == cudaSuccess) {
    ce = cudaEventRecord(ctx.dma_done_ev[slot], ctx.stream);
  }
  if (ce == cudaSuccess && p.bias != nullptr) {
    ce = cuda::generic_add_bias_bf16(out, p.bias, M, p.N, ctx.stream);
  }
  return ce;
}

int32_t sample_logits_host(
    std::vector<float>& logits,
    const SmiddySampleParams& sp,
    std::mt19937_64& rng,
    const std::vector<uint8_t>* seen_tokens) {
  int V = static_cast<int>(logits.size());
  if (seen_tokens != nullptr && static_cast<int>(seen_tokens->size()) >= V) {
    const float rep = (sp.repetition_penalty > 0.0f) ? sp.repetition_penalty : 1.0f;
    const float pres = sp.presence_penalty;
    if (std::abs(rep - 1.0f) > 1e-6f || std::abs(pres) > 1e-6f) {
      for (int i = 0; i < V; ++i) {
        if (!(*seen_tokens)[i]) continue;
        if (std::abs(rep - 1.0f) > 1e-6f) {
          logits[i] = (logits[i] > 0.0f) ? (logits[i] / rep) : (logits[i] * rep);
        }
        if (std::abs(pres) > 1e-6f) {
          logits[i] -= pres;
        }
      }
    }
  }
  if (sp.temperature <= 0.0f) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < V; ++i) {
      if (logits[i] > best_v) {
        best_v = logits[i];
        best = i;
      }
    }
    return best;
  }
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

}  // namespace smiddy::runtime
