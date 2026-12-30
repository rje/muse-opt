#include "runtime/hyper_conn.h"

#include "runtime/context.h"
#include "runtime/subop_prof.h"
#include "runtime/weights.h"
#include "smiddy/generic_ops.h"

#include <cstdlib>
#include <string>

namespace smiddy::runtime {

bool GatedResidual::load(
    const WeightArchive& ar,
    const std::string& prefix,
    int hc_count_in,
    int hidden_size,
    int hc_lowrank,
    bool use_combine_in,
    uint64_t reserve_bytes,
    uint64_t* resident_bytes,
    uint64_t* offloaded_bytes,
    uint64_t* max_stage_b,
    uint64_t* max_stage_s,
    uint64_t* max_stage_bf16,
    cudaStream_t st,
    char* err_buf,
    size_t err_cap) {
  hc_count = hc_count_in;
  H = hidden_size;
  lowrank = hc_lowrank;
  use_combine = use_combine_in;
  const int hcH = hc_count * H;

  hc_norm = load_bf16_tensor(ar, prefix + ".hc_norm.weight", hcH, st, err_buf, err_cap);
  if (!hc_norm) return false;
  if (resident_bytes) *resident_bytes += uint64_t(hcH) * sizeof(__nv_bfloat16);

  bool want_hc_nvfp4 = true;
  if (const char* hq = std::getenv("SMIDDY_HC_QUANT")) {
    if (std::string(hq) == "bf16" || std::string(hq) == "0") want_hc_nvfp4 = false;
  }
  const bool want_hc_w4a16 =
      (std::getenv("SMIDDY_HC_W4A16_WEIGHTS") &&
       std::string(std::getenv("SMIDDY_HC_W4A16_WEIGHTS")) == "1");
  const bool want_hc_up_w4a16 =
      want_hc_w4a16 ||
      (std::getenv("SMIDDY_HC_UP_W4A16") &&
       std::string(std::getenv("SMIDDY_HC_UP_W4A16")) == "1");
  struct HcW4a4Guard {
    bool prev_;
    bool prev_w8_;
    explicit HcW4a4Guard(bool on)
        : prev_(get_w4a4_build_mode()), prev_w8_(get_w4a8_build_mode()) {
      set_w4a4_build_mode(on);
      set_w4a8_build_mode(false);
    }
    ~HcW4a4Guard() {
      set_w4a4_build_mode(prev_);
      set_w4a8_build_mode(prev_w8_);
    }
  };
  auto load_hc_proj = [&](const std::string& pfx, int N, int K, LinearProj& dst, bool force_w4a16) -> bool {
    if (want_hc_nvfp4 && (N % 64) == 0 && (K % 64) == 0 &&
        ar.find(pfx + ".weight_scale_2") == nullptr) {
      const TensorInfo* ti = ar.find(pfx + ".weight");
      const uint8_t* raw = ti ? ar.data_ptr(*ti) : nullptr;
      const size_t elems = static_cast<size_t>(N) * K;
      const bool is_b = (ti && ti->dtype == "BF16" && ti->nbytes == elems * 2);
      const bool is_f = (ti && ti->dtype == "F32" && ti->nbytes == elems * 4);
      if (raw && (is_b || is_f)) {
        HcW4a4Guard guard(force_w4a16 ? false : get_w4a4_build_mode());
        return load_quantized_nvfp4_proj_raw(
            raw, is_f, N, K, st, dst, resident_bytes, err_buf, err_cap);
      }
    }
    return load_linear_proj(
        ar, pfx, N, K, false, reserve_bytes, resident_bytes, offloaded_bytes,
        max_stage_b, max_stage_s, max_stage_bf16, st, dst, err_buf, err_cap);
  };
  if (!load_hc_proj(prefix + ".input_mix_weight_down", lowrank, hcH, mix_down, want_hc_w4a16)) {
    return false;
  }
  if (!load_hc_proj(prefix + ".input_mix_weight_up", hcH, lowrank, mix_up, want_hc_up_w4a16)) {
    return false;
  }
  if (use_combine) {
    if (!load_linear_proj(
            ar, prefix + ".block_inject_weight", hc_count, hcH,
            false, reserve_bytes, resident_bytes, offloaded_bytes,
            max_stage_b, max_stage_s, max_stage_bf16, st, block_inject, err_buf, err_cap)) {
      return false;
    }
  }
  enabled = true;
  return true;
}

void GatedResidual::free_all() {
  if (hc_norm) {
    cudaFree(hc_norm);
    hc_norm = nullptr;
  }
  mix_down.free_all();
  mix_up.free_all();
  block_inject.free_all();
  enabled = false;
}

bool GatedResidual::has_offloaded_weights() const {
  return enabled && (mix_down.offloaded || mix_up.offloaded || block_inject.offloaded);
}

namespace {

cudaError_t run_hc_mix_in_slice(
    const GatedResidual& gr,
    RuntimeContext& ctx,
    __nv_bfloat16* x_hc,
    const __nv_bfloat16* prev_sub_out,
    const __nv_bfloat16* prev_inj_logits,
    __nv_bfloat16* out_h,
    __nv_bfloat16* inj_out_opt,
    int M) {
  const int hcH = gr.hc_count * gr.H;
  const bool do_prev_inj = (prev_sub_out != nullptr && prev_inj_logits != nullptr);
  const bool use_fused = (gr.hc_count == 4 && (gr.H % 64) == 0 && gr.H <= 4096);
  const bool fuse_inj =
      use_fused && gr.use_combine && inj_out_opt != nullptr &&
      !gr.block_inject.offloaded && !gr.block_inject.is_nvfp4 &&
      gr.block_inject.bias == nullptr && gr.block_inject.N <= 8;
  static const bool hc_dec_w4a4 =
      (std::getenv("SMIDDY_HC_DECODE_W4A4") && std::string(std::getenv("SMIDDY_HC_DECODE_W4A4")) == "1");
  static const bool hc_down_w4a4 =
      hc_dec_w4a4 ||
      !(std::getenv("SMIDDY_HC_DOWN_W4A4") && std::string(std::getenv("SMIDDY_HC_DOWN_W4A4")) == "0");
  auto is_sm120_dev = [](int dev) -> bool {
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
  };
  const bool down_splitk =
      use_fused && M <= 16 && gr.mix_down.is_nvfp4 && !gr.mix_down.offloaded &&
      gr.mix_down.bias == nullptr && (gr.mix_down.N % 64) == 0 && gr.mix_down.N <= 512 &&
      (gr.mix_down.K % 64) == 0 && gr.mix_down.K >= 2048;
  const bool down_splitk_w4a4 =
      down_splitk && hc_down_w4a4 && gr.mix_down.is_w4a4 && is_sm120_dev(ctx.device_id) &&
      ctx.w4a4_a_fp4 != nullptr && static_cast<size_t>(M) * gr.mix_down.K <= ctx.w4a4_a_cap_elems;
  const bool down_w4a4 = (use_fused && !down_splitk && can_w4a4_linear(ctx, gr.mix_down, M)) || down_splitk_w4a4;
  const bool fuse_up_red =
      use_fused && gr.mix_up.is_nvfp4 && !gr.mix_up.offloaded &&
      gr.mix_up.bias == nullptr && (gr.lowrank % 64) == 0 && gr.lowrank <= 512;
  static const bool skip_norm_buf_en =
      !(std::getenv("SMIDDY_HC_SKIP_NORM_BUF") &&
        std::string(std::getenv("SMIDDY_HC_SKIP_NORM_BUF")) == "0");
  const bool skip_norm_buf =
      skip_norm_buf_en && use_fused && M > 64 && down_w4a4 &&
      (!gr.use_combine || inj_out_opt == nullptr || fuse_inj) &&
      fuse_up_red && gr.mix_up.is_w4a4 && is_sm120_dev(ctx.device_id) &&
      ctx.hc_inv_rms != nullptr;
  auto& sp = subop_prof();
  const bool do_sp = sp.enabled_subops() && !ctx.in_graph_capture;
  cudaError_t ce = cudaSuccess;
  {
    SubopScope _s(sp.hc_norm_q, ctx.stream, do_sp, ctx.device_id);
    if (use_fused) {
      if (do_prev_inj) {
        ce = cuda::generic_hc_inject_norm_quant_bf16(
            x_hc, prev_sub_out, prev_inj_logits, gr.hc_norm,
            fuse_inj ? gr.block_inject.w_bf16 : nullptr,
            skip_norm_buf ? nullptr : ctx.hc_norm_buf,
            down_w4a4 ? ctx.w4a4_a_fp4 : nullptr,
            down_w4a4 ? ctx.w4a4_a_sc : nullptr,
            fuse_inj ? inj_out_opt : nullptr,
            M, gr.hc_count, gr.H, fuse_inj ? gr.block_inject.N : 0,
            ctx.mc.norm_eps, ctx.stream,
            skip_norm_buf ? ctx.hc_inv_rms : nullptr);
      } else {
        ce = cuda::generic_hc_norm_quant_inject_bf16(
            x_hc, gr.hc_norm,
            fuse_inj ? gr.block_inject.w_bf16 : nullptr,
            skip_norm_buf ? nullptr : ctx.hc_norm_buf,
            down_w4a4 ? ctx.w4a4_a_fp4 : nullptr,
            down_w4a4 ? ctx.w4a4_a_sc : nullptr,
            fuse_inj ? inj_out_opt : nullptr,
            M, gr.hc_count, gr.H, fuse_inj ? gr.block_inject.N : 0,
            ctx.mc.norm_eps, ctx.stream,
            skip_norm_buf ? ctx.hc_inv_rms : nullptr);
      }
    } else {
      if (do_prev_inj) {
        ce = cuda::generic_hc_inject_bf16(
            x_hc, prev_sub_out, prev_inj_logits, M, gr.hc_count, gr.H, ctx.stream);
      }
      if (ce == cudaSuccess) {
        ce = cuda::generic_group_rmsnorm_bf16(
            x_hc, gr.hc_norm, ctx.hc_norm_buf, M, hcH, gr.H, ctx.mc.norm_eps, true, ctx.stream);
      }
    }
  }
  if (ce == cudaSuccess) {
    SubopScope _s(sp.hc_down, ctx.stream, do_sp, ctx.device_id);
    if (down_splitk_w4a4) {
      ce = cuda::generic_marlin_w4a4_smalln_splitk_bf16(
          ctx.w4a4_a_fp4, ctx.w4a4_a_sc,
          reinterpret_cast<const uint4*>(gr.mix_down.b),
          reinterpret_cast<const uint4*>(gr.mix_down.s),
          gr.mix_down.w_pts,
          ctx.hc_down_buf,
          M, gr.mix_down.N, gr.mix_down.K,
          ctx.stream, gr.mix_down.s_base);
    } else if (down_splitk) {
      ce = cuda::generic_marlin_w4a4b_w4a16_smalln_splitk_bf16(
          ctx.hc_norm_buf,
          reinterpret_cast<const uint4*>(gr.mix_down.b),
          reinterpret_cast<const uint4*>(gr.mix_down.s),
          gr.mix_down.w_pts,
          ctx.hc_down_buf,
          M, gr.mix_down.N, gr.mix_down.K,
          gr.mix_down.is_w4a4, ctx.stream, gr.mix_down.s_base);
    } else {
      ce = run_linear_w4a4_prequant(ctx, gr.mix_down, ctx.hc_norm_buf, ctx.hc_down_buf, M, down_w4a4);
    }
  }
  {
    SubopScope _s(sp.hc_up_red, ctx.stream, do_sp, ctx.device_id);
    if (ce == cudaSuccess && fuse_up_red) {
      ce = cuda::generic_hc_mix_up_reduce_nvfp4_bf16(
          ctx.hc_down_buf,
          reinterpret_cast<const uint4*>(gr.mix_up.b),
          reinterpret_cast<const uint4*>(gr.mix_up.s),
          gr.mix_up.w_pts,
          skip_norm_buf ? x_hc : ctx.hc_norm_buf,
          out_h,
          M, gr.H, gr.lowrank,
          gr.mix_up.is_w4a4, ctx.stream, gr.mix_up.s_base,
          skip_norm_buf ? gr.hc_norm : nullptr,
          skip_norm_buf ? ctx.hc_inv_rms : nullptr);
    } else {
      const bool up_w4a4 = can_w4a4_linear(ctx, gr.mix_up, M) && (gr.lowrank % 16) == 0;
      if (ce == cudaSuccess) {
        if (up_w4a4) {
          ce = cuda::generic_hc_silu_div_to_nvfp4(
              ctx.hc_down_buf, ctx.w4a4_a_fp4, ctx.w4a4_a_sc,
              M, gr.lowrank, static_cast<float>(gr.hc_count), ctx.stream);
        } else {
          ce = cuda::generic_hc_silu_div_bf16(
              ctx.hc_down_buf, ctx.hc_down_buf, int64_t(M) * gr.lowrank,
              static_cast<float>(gr.hc_count), ctx.stream);
        }
      }
      if (ce == cudaSuccess) {
        ce = run_linear_w4a4_prequant(ctx, gr.mix_up, ctx.hc_down_buf, ctx.hc_up_buf, M, up_w4a4);
      }
      if (ce == cudaSuccess) {
        ce = cuda::generic_hc_mix_reduce_bf16(
            ctx.hc_up_buf, ctx.hc_norm_buf, out_h, M, gr.hc_count, gr.H, ctx.stream);
      }
    }
    if (ce == cudaSuccess && gr.use_combine && inj_out_opt != nullptr && !fuse_inj) {
      ce = run_linear(ctx, gr.block_inject, ctx.hc_norm_buf, inj_out_opt, M);
    }
  }
  return ce;
}

cudaError_t run_hc_mix_in_impl(
    const GatedResidual& gr,
    RuntimeContext& ctx,
    __nv_bfloat16* x_hc,
    const __nv_bfloat16* prev_sub_out,
    const __nv_bfloat16* prev_inj_logits,
    __nv_bfloat16* out_h,
    __nv_bfloat16* inj_out_opt,
    int M) {
  static const int tile_m = []() {
    const char* env = std::getenv("SMIDDY_HC_TILE_M");
    if (!env || env[0] == '\0') return 0;
    int v = std::atoi(env);
    return (v >= 0) ? v : 0;
  }();
  if (tile_m > 0 && M > tile_m && gr.hc_count == 4 && (gr.H % 64) == 0 && gr.H <= 4096) {
    const int hcH = gr.hc_count * gr.H;
    cudaError_t ce = cudaSuccess;
    for (int m0 = 0; m0 < M && ce == cudaSuccess; m0 += tile_m) {
      int mb = std::min(tile_m, M - m0);
      ce = run_hc_mix_in_slice(
          gr, ctx,
          x_hc + static_cast<size_t>(m0) * hcH,
          prev_sub_out ? (prev_sub_out + static_cast<size_t>(m0) * gr.H) : nullptr,
          prev_inj_logits ? (prev_inj_logits + static_cast<size_t>(m0) * gr.hc_count) : nullptr,
          out_h + static_cast<size_t>(m0) * gr.H,
          inj_out_opt ? (inj_out_opt + static_cast<size_t>(m0) * gr.block_inject.N) : nullptr,
          mb);
    }
    return ce;
  }
  return run_hc_mix_in_slice(gr, ctx, x_hc, prev_sub_out, prev_inj_logits, out_h, inj_out_opt, M);
}

}  // namespace

cudaError_t GatedResidual::mix_in(
    RuntimeContext& ctx,
    const __nv_bfloat16* x_hc,
    __nv_bfloat16* out_h,
    __nv_bfloat16* inj_out_opt,
    int M) const {
  return run_hc_mix_in_impl(
      *this, ctx, const_cast<__nv_bfloat16*>(x_hc), nullptr, nullptr, out_h, inj_out_opt, M);
}

cudaError_t GatedResidual::inject_and_mix_in(
    RuntimeContext& ctx,
    __nv_bfloat16* x_hc,
    const __nv_bfloat16* prev_sub_out,
    const __nv_bfloat16* prev_inj_logits,
    __nv_bfloat16* out_h,
    __nv_bfloat16* inj_out_opt,
    int M) const {
  return run_hc_mix_in_impl(
      *this, ctx, x_hc, prev_sub_out, prev_inj_logits, out_h, inj_out_opt, M);
}

cudaError_t GatedResidual::inject(
    RuntimeContext& ctx,
    __nv_bfloat16* x_hc,
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* inj_logits,
    int M) const {
  auto& sp = subop_prof();
  SubopScope _s(sp.hc_inj_only, ctx.stream, sp.enabled_subops() && !ctx.in_graph_capture, ctx.device_id);
  return cuda::generic_hc_inject_bf16(
      x_hc, sub_out, inj_logits, M, hc_count, H, ctx.stream);
}

}  // namespace smiddy::runtime
