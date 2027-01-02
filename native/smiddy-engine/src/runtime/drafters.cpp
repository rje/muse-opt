#include "runtime/drafters.h"

#include "runtime/context.h"
#include "runtime/weights.h"
#include "smiddy/generic_ops.h"
#include "smiddy/marlin_sm120.h"
#include "smiddy/ops_sm120.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace smiddy::runtime {

static inline void smiddy_prefetch_nta(const void* p) {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 0, 0);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_NTA);
#else
  (void)p;
#endif
}

KvLayerView TargetDraftContext::kv_layer(int li) const {
  const auto& a = (*layers)[li].seq_mixer.attn;
  return a.has_draft_kv ? a.draft_kv.view() : a.kv.view();
}

cudaError_t TargetDraftContext::run_target_lm_head(
    const __nv_bfloat16* h_in,
    __nv_bfloat16* logits_out,
    int M) const {
  if (!rctx || !mc || !h_in || !logits_out || M <= 0) return cudaErrorInvalidValue;
  if (rctx->has_untied_head) {
    return run_linear(*rctx, rctx->lm_head_proj, h_in, logits_out, M);
  }
  if (rctx->lm_head_i8 != nullptr) {
    return cuda::generic_i8_gemv_bf16(
        h_in, rctx->lm_head_i8, rctx->lm_head_i8_scale, logits_out, M,
        mc->vocab_size, mc->hidden_size, stream);
  }
  if (rctx->embed_tokens != nullptr) {
    return cuda::generic_bf16_linear(
        h_in, rctx->embed_tokens, logits_out, M,
        mc->vocab_size, mc->hidden_size, stream);
  }
  return cudaErrorInvalidDevicePointer;
}

namespace {

struct AsstProj {
  bool is_i8 = false;
  bool is_nvfp4 = false;
  int N = 0;
  int K = 0;
  __nv_bfloat16* w_bf16 = nullptr;
  int8_t* w_i8 = nullptr;
  float* scale_i8 = nullptr;
  LinearProj nvfp4;

  void free_all() {
    if (w_bf16) cudaFree(w_bf16);
    if (w_i8) cudaFree(w_i8);
    if (scale_i8) cudaFree(scale_i8);
    nvfp4.free_all();
    w_bf16 = nullptr;
    w_i8 = nullptr;
    scale_i8 = nullptr;
    is_i8 = false;
    is_nvfp4 = false;
  }
};

struct AsstLayer {
  bool is_global = false;
  int head_dim = 256;
  int src_kv_layer = -1;
  __nv_bfloat16* input_ln = nullptr;
  __nv_bfloat16* q_norm = nullptr;
  __nv_bfloat16* post_attn_ln = nullptr;
  __nv_bfloat16* pre_ffn_ln = nullptr;
  __nv_bfloat16* post_ffn_ln = nullptr;
  float layer_scalar = 1.0f;
  float* inv_freq = nullptr;
  AsstProj q_proj;
  AsstProj o_proj;
  AsstProj gate_up_proj;
  AsstProj down_proj;

  void free_all() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(input_ln); f(q_norm); f(post_attn_ln); f(pre_ffn_ln); f(post_ffn_ln); f(inv_freq);
    q_proj.free_all(); o_proj.free_all(); gate_up_proj.free_all(); down_proj.free_all();
  }
};

int parse_draft_quant_mode() {
  const char* dd = std::getenv("SMIDDY_DRAFT_DTYPE");
  if (!dd || dd[0] == '\0') return 2;  // default: nvfp4
  std::string s(dd);
  if (s == "bf16") return 0;
  if (s == "i8") return 1;
  return 2;
}

const char* draft_quant_label(int mode) {
  return (mode == 2) ? "nvfp4" : ((mode == 1) ? "i8" : "bf16");
}

bool load_asst_proj(
    const WeightArchive& ar,
    const std::string& name,
    int N,
    int K,
    int quant_mode,
    cudaStream_t st,
    AsstProj& out,
    uint64_t* vram_bytes,
    char* err_buf,
    size_t err_cap) {
  out.N = N;
  out.K = K;
  const TensorInfo* ti = ar.find(name);
  const uint8_t* raw = ti ? ar.data_ptr(*ti) : nullptr;
  const size_t elems = static_cast<size_t>(N) * K;
  const bool is_bf16 = (ti && ti->dtype == "BF16" && ti->nbytes == elems * 2);
  const bool is_f32 = (ti && ti->dtype == "F32" && ti->nbytes == elems * 4);
  if (!raw || (!is_bf16 && !is_f32)) {
    std::string detail = name;
    if (!ti) {
      detail += " (not found)";
    } else {
      detail += " (dtype=" + ti->dtype +
                " nbytes=" + std::to_string(ti->nbytes) +
                " expected=" + std::to_string(elems * 2) +
                " N=" + std::to_string(N) + " K=" + std::to_string(K) +
                " raw=" + (raw ? "ok" : "null") + ")";
    }
    set_err(err_buf, err_cap, "Assistant: missing/bad tensor " + detail);
    return false;
  }
  if (quant_mode == 2 && (N % 64) == 0 && (K % 64) == 0) {
    out.is_nvfp4 = true;
    struct LocalW4A8Off {
      bool prev_;
      LocalW4A8Off() : prev_(get_w4a8_build_mode()) { set_w4a8_build_mode(false); }
      ~LocalW4A8Off() { set_w4a8_build_mode(prev_); }
    } w8_off;
    return load_quantized_nvfp4_proj_raw(
        raw, is_f32, N, K, st, out.nvfp4, vram_bytes, err_buf, err_cap);
  }
  if (quant_mode >= 1 && (K & 15) == 0) {
    out.is_i8 = true;
    std::vector<int8_t> hq(elems);
    std::vector<float> hsc(N);
    const __nv_bfloat16* bf = is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(raw) : nullptr;
    const float* ff = is_f32 ? reinterpret_cast<const float*>(raw) : nullptr;
    const int nt = std::max(1, std::min<int>(16, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> ths;
    ths.reserve(nt);
    for (int t = 0; t < nt; ++t) {
      ths.emplace_back([&, t]() {
        int r0 = static_cast<int>((static_cast<int64_t>(t) * N) / nt);
        int r1 = static_cast<int>((static_cast<int64_t>(t + 1) * N) / nt);
        for (int r = r0; r < r1; ++r) {
          size_t off = static_cast<size_t>(r) * K;
          float amax = 0.0f;
          for (int k = 0; k < K; ++k) {
            float v = is_bf16 ? __bfloat162float(bf[off + k]) : ff[off + k];
            float av = std::fabs(v);
            if (av > amax) amax = av;
          }
          float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
          float inv = 1.0f / sc;
          hsc[r] = sc;
          for (int k = 0; k < K; ++k) {
            float v = is_bf16 ? __bfloat162float(bf[off + k]) : ff[off + k];
            hq[off + k] = static_cast<int8_t>(std::lrintf(std::clamp(v * inv, -127.0f, 127.0f)));
          }
        }
      });
    }
    for (auto& th : ths) th.join();
    if (cudaMalloc(&out.w_i8, elems) != cudaSuccess ||
        cudaMalloc(&out.scale_i8, size_t(N) * 4) != cudaSuccess ||
        cudaMemcpyAsync(out.w_i8, hq.data(), elems, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(out.scale_i8, hsc.data(), size_t(N) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "Gemma4Assistant: OOM uploading INT8 " + name);
      return false;
    }
    *vram_bytes += elems + uint64_t(N) * 4ULL;
    return true;
  }
  out.is_i8 = false;
  if (cudaMalloc(&out.w_bf16, elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
    set_err(err_buf, err_cap, "Gemma4Assistant: OOM allocating BF16 " + name);
    return false;
  }
  if (is_bf16) {
    if (cudaMemcpyAsync(out.w_bf16, raw, elems * 2, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "Gemma4Assistant: H2D failed for " + name);
      return false;
    }
  } else {
    const float* ff = reinterpret_cast<const float*>(raw);
    std::vector<__nv_bfloat16> hb(elems);
    for (size_t i = 0; i < elems; ++i) hb[i] = __float2bfloat16_rn(ff[i]);
    if (cudaMemcpyAsync(out.w_bf16, hb.data(), elems * 2, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "Gemma4Assistant: H2D failed for " + name);
      return false;
    }
  }
  *vram_bytes += elems * 2ULL;
  return true;
}

bool load_asst_fused_proj(
    const WeightArchive& ar,
    const std::string& name0,
    const std::string& name1,
    int N0,
    int N1,
    int K,
    int quant_mode,
    cudaStream_t st,
    AsstProj& out,
    uint64_t* vram_bytes,
    char* err_buf,
    size_t err_cap) {
  const int N = N0 + N1;
  out.N = N;
  out.K = K;
  const TensorInfo* t0 = ar.find(name0);
  const TensorInfo* t1 = ar.find(name1);
  const uint8_t* r0 = t0 ? ar.data_ptr(*t0) : nullptr;
  const uint8_t* r1 = t1 ? ar.data_ptr(*t1) : nullptr;
  const size_t e0 = static_cast<size_t>(N0) * K;
  const size_t e1 = static_cast<size_t>(N1) * K;
  const bool b0 = (t0 && t0->dtype == "BF16" && t0->nbytes == e0 * 2);
  const bool f0 = (t0 && t0->dtype == "F32" && t0->nbytes == e0 * 4);
  const bool b1 = (t1 && t1->dtype == "BF16" && t1->nbytes == e1 * 2);
  const bool f1 = (t1 && t1->dtype == "F32" && t1->nbytes == e1 * 4);
  if (!r0 || !r1 || (!b0 && !f0) || (!b1 && !f1)) {
    set_err(err_buf, err_cap, "DFlashDrafter: missing/bad fused tensors " + name0 + " + " + name1);
    return false;
  }
  if (quant_mode == 2 && (N % 64) == 0 && (K % 64) == 0) {
    out.is_nvfp4 = true;
    struct LocalW4A8Off {
      bool prev_;
      LocalW4A8Off() : prev_(get_w4a8_build_mode()) { set_w4a8_build_mode(false); }
      ~LocalW4A8Off() { set_w4a8_build_mode(prev_); }
    } w8_off;
    return load_quantized_nvfp4_fused_proj_raw(
        r0, f0, N0, r1, f1, N1, K, st, out.nvfp4, vram_bytes, err_buf, err_cap);
  }
  const size_t elems = e0 + e1;
  if (quant_mode >= 1 && (K & 15) == 0) {
    out.is_i8 = true;
    std::vector<int8_t> hq(elems);
    std::vector<float> hsc(N);
    const int nt = std::max(1, std::min<int>(16, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> ths;
    ths.reserve(nt);
    for (int t = 0; t < nt; ++t) {
      ths.emplace_back([&, t]() {
        int r_begin = static_cast<int>((static_cast<int64_t>(t) * N) / nt);
        int r_end = static_cast<int>((static_cast<int64_t>(t + 1) * N) / nt);
        for (int r = r_begin; r < r_end; ++r) {
          const bool in1 = (r >= N0);
          const bool is_b = in1 ? b1 : b0;
          const uint8_t* base = in1 ? r1 : r0;
          const size_t src_off = static_cast<size_t>(in1 ? (r - N0) : r) * K;
          const size_t dst_off = static_cast<size_t>(r) * K;
          const __nv_bfloat16* bf = is_b ? reinterpret_cast<const __nv_bfloat16*>(base) : nullptr;
          const float* ff = !is_b ? reinterpret_cast<const float*>(base) : nullptr;
          float amax = 0.0f;
          for (int k = 0; k < K; ++k) {
            float v = is_b ? __bfloat162float(bf[src_off + k]) : ff[src_off + k];
            float av = std::fabs(v);
            if (av > amax) amax = av;
          }
          float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
          float inv = 1.0f / sc;
          hsc[r] = sc;
          for (int k = 0; k < K; ++k) {
            float v = is_b ? __bfloat162float(bf[src_off + k]) : ff[src_off + k];
            hq[dst_off + k] = static_cast<int8_t>(std::lrintf(std::clamp(v * inv, -127.0f, 127.0f)));
          }
        }
      });
    }
    for (auto& th : ths) th.join();
    if (cudaMalloc(&out.w_i8, elems) != cudaSuccess ||
        cudaMalloc(&out.scale_i8, size_t(N) * 4) != cudaSuccess ||
        cudaMemcpyAsync(out.w_i8, hq.data(), elems, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(out.scale_i8, hsc.data(), size_t(N) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "DFlashDrafter: OOM uploading fused INT8 " + name0);
      return false;
    }
    *vram_bytes += elems + uint64_t(N) * 4ULL;
    return true;
  }
  out.is_i8 = false;
  if (cudaMalloc(&out.w_bf16, elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
    set_err(err_buf, err_cap, "DFlashDrafter: OOM allocating fused BF16 " + name0);
    return false;
  }
  auto copy_part = [&](const uint8_t* raw, bool is_b, size_t n_el, size_t dst_el) -> bool {
    if (is_b) {
      return cudaMemcpyAsync(out.w_bf16 + dst_el, raw, n_el * 2, cudaMemcpyHostToDevice, st) == cudaSuccess;
    }
    const float* ff = reinterpret_cast<const float*>(raw);
    std::vector<__nv_bfloat16> hb(n_el);
    for (size_t i = 0; i < n_el; ++i) hb[i] = __float2bfloat16_rn(ff[i]);
    return cudaMemcpyAsync(out.w_bf16 + dst_el, hb.data(), n_el * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
           cudaStreamSynchronize(st) == cudaSuccess;
  };
  if (!copy_part(r0, b0, e0, 0) || !copy_part(r1, b1, e1, e0) || cudaStreamSynchronize(st) != cudaSuccess) {
    out.free_all();
    set_err(err_buf, err_cap, "DFlashDrafter: H2D failed for fused " + name0);
    return false;
  }
  *vram_bytes += elems * 2ULL;
  return true;
}

inline cudaError_t run_asst_proj(
    const AsstProj& p, const __nv_bfloat16* in, __nv_bfloat16* out, int M, cudaStream_t st) {
  if (p.is_nvfp4) {
    static const bool use_asst_smalln_splitk =
        !(std::getenv("SMIDDY_ASST_SMALLN_SPLITK") &&
          std::string(std::getenv("SMIDDY_ASST_SMALLN_SPLITK")) == "0");
    if (use_asst_smalln_splitk && M >= 1 && M <= 16 &&
        p.N <= 512 && p.K >= 2048 && (p.N % 64) == 0 && (p.K % 64) == 0) {
      return cuda::generic_marlin_w4a4b_w4a16_smalln_splitk_bf16(
          in,
          reinterpret_cast<const uint4*>(p.nvfp4.b),
          reinterpret_cast<const uint4*>(p.nvfp4.s),
          p.nvfp4.w_pts, out, M, p.N, p.K, p.nvfp4.is_w4a4, st, p.nvfp4.s_base);
    }
    return cuda::marlin_w4a16_linear(
        in,
        reinterpret_cast<const uint4*>(p.nvfp4.b),
        reinterpret_cast<const uint4*>(p.nvfp4.s),
        p.nvfp4.w_pts, false, out, M, p.N, p.K, st, p.nvfp4.s_base);
  }
  if (p.is_i8) return cuda::generic_i8_gemv_bf16(in, p.w_i8, p.scale_i8, out, M, p.N, p.K, st);
  return cuda::generic_bf16_linear(in, p.w_bf16, out, M, p.N, p.K, st);
}

class Gemma4MtpDrafter final : public IDrafter {
 public:
  ~Gemma4MtpDrafter() override { free_all(); }

  bool enabled() const override { return enabled_; }
  const char* name() const override { return "gemma4_assistant"; }
  int draft_k() const override { return draft_k_; }
  int max_verify_m() const override { return draft_k_ + 1; }
  uint64_t vram_bytes() const override { return vram_bytes_; }
  const char* dtype_label() const override { return draft_quant_label(quant_mode_); }

  cudaError_t seed_hidden(
      const __nv_bfloat16* d_h, int hidden_size, cudaStream_t stream) override {
    return cudaMemcpyAsync(
        last_hidden_, d_h, static_cast<size_t>(hidden_size) * 2,
        cudaMemcpyDeviceToDevice, stream);
  }

  cudaError_t draft_tokens(
      TargetDraftContext& tctx,
      int32_t last_tok,
      int kv_len,
      int k_step,
      int32_t* draft_toks_out) override {
    const auto& mc = *tctx.mc;
    const auto stream = tctx.stream;
    const int bH = backbone_hidden_size_;
    const int aH = hidden_size_;
    const int rope_pos = std::max(0, kv_len - 1);
    const int sdpa_pos = std::max(0, kv_len - 1);
    const float sc = mc.embed_scale;
    const bool apply_sc = (sc != 1.0f);
    static const bool use_graph_env =
        !(std::getenv("SMIDDY_GEMMA4_DRAFT_GRAPH") &&
          std::string(std::getenv("SMIDDY_GEMMA4_DRAFT_GRAPH")) == "0");
    const bool can_graph = use_graph_env && d_pos_ != nullptr && h_pos_pin_ != nullptr;

    if (can_graph && captured_stream_ != nullptr && captured_stream_ != stream) {
      if (step_graph_cont_) { cudaGraphExecDestroy(step_graph_cont_); step_graph_cont_ = nullptr; }
      if (step_graph_last_) { cudaGraphExecDestroy(step_graph_last_); step_graph_last_ = nullptr; }
      captured_stream_ = nullptr;
    }

    auto run_step_body = [&](bool run_post, const int32_t* d_pos_ptr) -> cudaError_t {
      cudaError_t e = cudaMemcpyAsync(in_2h_ + bH, last_hidden_, static_cast<size_t>(bH) * 2,
                                      cudaMemcpyDeviceToDevice, stream);
      if (e == cudaSuccess) e = run_asst_proj(pre_proj_, in_2h_, x_, 1, stream);
      for (size_t li = 0; li < layers_.size() && e == cudaSuccess; ++li) {
        const auto& AL = layers_[li];
        const KvLayerView TL = tctx.kv_layer(AL.src_kv_layer);
        const int D = AL.head_dim;
        const float attn_scale = (mc.attn_scale > 0.0f) ? mc.attn_scale : (1.0f / std::sqrt(static_cast<float>(D)));
        e = cuda::generic_rmsnorm_bf16(x_, AL.input_ln, nullptr, h_, 1, aH, norm_eps_, stream);
        if (e == cudaSuccess) e = run_asst_proj(AL.q_proj, h_, q_, 1, stream);
        if (e == cudaSuccess) {
          e = cuda::generic_q_norm_rope_bf16(
              q_, AL.q_norm, AL.inv_freq, q_rope_, 1, num_heads_, D, rope_pos, norm_eps_, stream, d_pos_ptr);
        }
        if (e == cudaSuccess) {
          if (TL.kv_mode == 2) {
            e = cuda::generic_sdpa_q4(
                q_rope_, TL.k_cache_q4, TL.v_cache_q4, TL.k_scale_q4, TL.v_scale_q4, attn_out_,
                1, num_heads_, TL.kv_heads, D, sdpa_pos, TL.cache_cap, TL.window_size, TL.ring_mode,
                attn_scale, stream, d_pos_ptr, 0, TL.k_key_mean, TL.inv_freq, TL.rotary_dim);
          } else if (TL.kv_mode == 1) {
            e = cuda::generic_sdpa_i8(
                q_rope_, TL.k_cache_i8, TL.v_cache_i8, TL.k_scale, TL.v_scale, attn_out_,
                1, num_heads_, TL.kv_heads, D, sdpa_pos, TL.cache_cap, TL.window_size, TL.ring_mode,
                attn_scale, stream, d_pos_ptr);
          } else {
            e = cuda::generic_sdpa_bf16(
                q_rope_, TL.k_cache, TL.v_cache, attn_out_,
                1, num_heads_, TL.kv_heads, D, sdpa_pos, TL.cache_cap, TL.window_size, TL.ring_mode,
                attn_scale, stream, d_pos_ptr);
          }
        }
        if (e == cudaSuccess) e = run_asst_proj(AL.o_proj, attn_out_, o_out_, 1, stream);
        if (e == cudaSuccess && AL.post_attn_ln != nullptr) {
          e = cuda::generic_rmsnorm_bf16(o_out_, AL.post_attn_ln, nullptr, o_out_, 1, aH, norm_eps_, stream);
        }
        if (e == cudaSuccess) {
          e = cuda::generic_residual_add_scale_bf16(x_, o_out_, x_, aH, 1.0f, nullptr, stream);
        }
        if (e == cudaSuccess) {
          e = cuda::generic_rmsnorm_bf16(x_, AL.pre_ffn_ln, nullptr, h_, 1, aH, norm_eps_, stream);
        }
        if (e == cudaSuccess) e = run_asst_proj(AL.gate_up_proj, h_, gate_, 1, stream);
        if (e == cudaSuccess) e = cuda::generic_geglu_concat_bf16(gate_, mid_, 1, ffn_size_, stream);
        if (e == cudaSuccess) e = run_asst_proj(AL.down_proj, mid_, mlp_out_, 1, stream);
        if (e == cudaSuccess && AL.post_ffn_ln != nullptr) {
          e = cuda::generic_rmsnorm_bf16(mlp_out_, AL.post_ffn_ln, nullptr, mlp_out_, 1, aH, norm_eps_, stream);
        }
        if (e == cudaSuccess) {
          e = cuda::generic_residual_add_scale_bf16(x_, mlp_out_, x_, aH, AL.layer_scalar, nullptr, stream);
        }
      }
      if (e == cudaSuccess) e = cuda::generic_rmsnorm_bf16(x_, norm_, nullptr, h_, 1, aH, norm_eps_, stream);
      if (e == cudaSuccess) e = run_asst_proj(lm_head_, h_, logits_, 1, stream);
      if (e == cudaSuccess) e = cuda::generic_argmax_bf16(logits_, vocab_size_, d_argmax_, stream);
      if (e == cudaSuccess && run_post) {
        e = run_asst_proj(post_proj_, h_, last_hidden_, 1, stream);
      }
      return e;
    };

    auto launch_step = [&](bool run_post) -> cudaError_t {
      if (!can_graph || graph_failed_) {
        return run_step_body(run_post, nullptr);
      }
      cudaGraphExec_t& slot = run_post ? step_graph_cont_ : step_graph_last_;
      if (!slot) {
        cudaGraph_t g = nullptr;
        cudaError_t cap = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (cap == cudaSuccess) cap = run_step_body(run_post, d_pos_);
        cudaError_t ec = cudaStreamEndCapture(stream, &g);
        if (cap == cudaSuccess) cap = ec;
        if (cap == cudaSuccess && g != nullptr) {
          cap = cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0);
          cudaGraphDestroy(g);
        } else if (g != nullptr) {
          cudaGraphDestroy(g);
        }
        if (cap != cudaSuccess || !slot) {
          std::fprintf(stderr, "[smiddy] warn: Gemma4MtpDrafter CUDA graph capture failed (%s); falling back to eager\n",
                       cudaGetErrorString(cap));
          cudaGetLastError();
          slot = nullptr;
          graph_failed_ = true;
          return run_step_body(run_post, nullptr);
        }
        captured_stream_ = stream;
      }
      return cudaGraphLaunch(slot, stream);
    };

    cudaError_t ce = cudaSuccess;
    if (can_graph && !graph_failed_) {
      *h_pos_pin_ = rope_pos;
      ce = cudaMemcpyAsync(d_pos_, h_pos_pin_, 4, cudaMemcpyHostToDevice, stream);
    }

    // Fast path when target embeddings live on GPU: run all k_step steps asynchronously
    // with zero inter-step host syncs, copying out all draft tokens in one D2H at the end.
    const bool gpu_embed = (tctx.h_embed_mmap == nullptr && tctx.h_embed_mmap_f32 == nullptr &&
                            tctx.embed_tokens != nullptr && d_draft_toks_ != nullptr &&
                            k_step <= kMaxDraftTokens);
    if (ce == cudaSuccess && gpu_embed) {
      int tid0 = (last_tok >= 0 && last_tok < mc.vocab_size) ? last_tok : 0;
      if (h_tid_pin_) {
        *h_tid_pin_ = tid0;
        ce = cudaMemcpyAsync(tctx.d_toks, h_tid_pin_, 4, cudaMemcpyHostToDevice, stream);
      } else {
        ce = cudaMemcpy(tctx.d_toks, &tid0, 4, cudaMemcpyHostToDevice);
      }
      for (int s = 0; s < k_step && ce == cudaSuccess; ++s) {
        const int32_t* tok_ptr = (s == 0) ? tctx.d_toks : d_argmax_;
        ce = cuda::generic_embed_bf16(tctx.embed_tokens, tok_ptr, in_2h_, 1, mc.vocab_size, bH, sc, stream);
        if (ce == cudaSuccess) ce = launch_step(/*run_post=*/(s + 1 < k_step));
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(d_draft_toks_ + s, d_argmax_, 4, cudaMemcpyDeviceToDevice, stream);
        }
      }
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(h_draft_toks_pin_, d_draft_toks_, static_cast<size_t>(k_step) * 4,
                             cudaMemcpyDeviceToHost, stream);
      }
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
      if (ce == cudaSuccess) {
        std::memcpy(draft_toks_out, h_draft_toks_pin_, static_cast<size_t>(k_step) * 4);
      }
      return ce;
    }

    for (int s = 0; s < k_step && ce == cudaSuccess; ++s) {
      int tid = (last_tok >= 0 && last_tok < mc.vocab_size) ? last_tok : 0;
      if (tctx.h_embed_mmap != nullptr) {
        const __nv_bfloat16* src = tctx.h_embed_mmap + static_cast<size_t>(tid) * bH;
        if (!apply_sc) {
          std::memcpy(h_embed_pin_, src, static_cast<size_t>(bH) * 2);
        } else {
          for (int i = 0; i < bH; ++i) {
            h_embed_pin_[i] = __float2bfloat16_rn(__bfloat162float(src[i]) * sc);
          }
        }
        ce = cudaMemcpyAsync(in_2h_, h_embed_pin_, static_cast<size_t>(bH) * 2, cudaMemcpyHostToDevice, stream);
      } else if (tctx.h_embed_mmap_f32 != nullptr) {
        const float* src = tctx.h_embed_mmap_f32 + static_cast<size_t>(tid) * bH;
        for (int i = 0; i < bH; ++i) h_embed_pin_[i] = __float2bfloat16_rn(src[i] * sc);
        ce = cudaMemcpyAsync(in_2h_, h_embed_pin_, static_cast<size_t>(bH) * 2, cudaMemcpyHostToDevice, stream);
      } else {
        if (h_tid_pin_) {
          *h_tid_pin_ = tid;
          ce = cudaMemcpyAsync(tctx.d_toks, h_tid_pin_, 4, cudaMemcpyHostToDevice, stream);
        } else {
          ce = cudaMemcpy(tctx.d_toks, &tid, 4, cudaMemcpyHostToDevice);
        }
        if (ce == cudaSuccess) {
          ce = cuda::generic_embed_bf16(tctx.embed_tokens, tctx.d_toks, in_2h_, 1, mc.vocab_size, bH, sc, stream);
        }
      }
      if (ce == cudaSuccess) ce = launch_step(/*run_post=*/(s + 1 < k_step));
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(h_draft_toks_pin_ ? h_draft_toks_pin_ : &draft_toks_out[s],
                             d_argmax_, 4, cudaMemcpyDeviceToHost, stream);
      }
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
      if (ce != cudaSuccess) return ce;
      if (h_draft_toks_pin_) draft_toks_out[s] = h_draft_toks_pin_[0];
      last_tok = draft_toks_out[s];
    }
    return ce;
  }

  static std::unique_ptr<Gemma4MtpDrafter> try_load(
      const std::string& asst_dir,
      WeightArchive&& ar,
      const std::string& acfg,
      const ModelConfig& mc,
      const std::vector<CompiledLayer>& target_layers,
      int max_verify_m,
      cudaStream_t stream,
      uint64_t* resident_bytes,
      char* err_buf,
      size_t err_cap,
      int li_begin = 0,
      int tp_size = 1) {
    if (tp_size > 1) {
      std::fprintf(stderr, "[smiddy] warn: Gemma4MtpDrafter disabled under TP=%d (target KV heads are sharded across ranks)\n", tp_size);
      return nullptr;
    }
    int bH = static_cast<int>(j_get_num(acfg, "backbone_hidden_size", 0));
    std::string tc = j_find_obj(acfg, "text_config");
    if (tc.empty()) tc = acfg;
    int aV = static_cast<int>(j_get_num(tc, "vocab_size", 0));
    if (bH != mc.hidden_size || aV != mc.vocab_size) return nullptr;

    auto A = std::make_unique<Gemma4MtpDrafter>();
    A->archive_ = std::move(ar);
    A->hidden_size_ = static_cast<int>(j_get_num(tc, "hidden_size", 1024));
    A->ffn_size_ = static_cast<int>(j_get_num(tc, "intermediate_size", 8192));
    A->num_heads_ = static_cast<int>(j_get_num(tc, "num_attention_heads", 32));
    A->head_dim_ = static_cast<int>(j_get_num(tc, "head_dim", 256));
    A->global_head_dim_ = static_cast<int>(j_get_num(tc, "global_head_dim", A->head_dim_));
    A->vocab_size_ = aV;
    A->backbone_hidden_size_ = bH;
    A->norm_eps_ = static_cast<float>(j_get_num(tc, "rms_norm_eps", 1e-6));
    std::string rp = j_find_obj(tc, "rope_parameters");
    std::string rp_full = j_find_obj(rp, "full_attention");
    std::string rp_swa = j_find_obj(rp, "sliding_attention");
    A->rope_theta_ = static_cast<float>(j_get_num(rp_swa, "rope_theta", 10000.0));
    A->global_rope_theta_ = static_cast<float>(j_get_num(rp_full, "rope_theta", 1000000.0));
    A->partial_rotary_factor_ = static_cast<float>(j_get_num(rp_full, "partial_rotary_factor", 0.25));
    int num_al = static_cast<int>(j_get_num(tc, "num_hidden_layers", 4));
    auto ltypes = j_get_str_list(tc, "layer_types");
    // Respect generation_config.json `num_assistant_tokens` (6 for google/gemma-4-31b-it-assistant),
    // reducing redundant 262K lm_head passes & serial syncs vs hardcoded K=8.
    int default_k = 6;
    {
      std::ifstream gf(asst_dir + "/generation_config.json");
      if (gf.good()) {
        std::string gcfg((std::istreambuf_iterator<char>(gf)), std::istreambuf_iterator<char>());
        int nat = static_cast<int>(j_get_num(gcfg, "num_assistant_tokens", 0));
        if (nat >= 1 && nat <= 16) default_k = nat;
      }
    }
    A->draft_k_ = std::min(default_k, max_verify_m - 1);
    if (const char* dk = std::getenv("SMIDDY_DRAFT_K")) {
      int kv = std::atoi(dk);
      if (kv >= 1 && kv <= max_verify_m - 1) A->draft_k_ = kv;
    }
    A->quant_mode_ = parse_draft_quant_mode();
    int last_swa = -1, last_full = -1;
    for (int li = li_begin; li < mc.num_layers; ++li) {
      if (target_layers[li].seq_mixer.attn.kv.is_global) last_full = li;
      else last_swa = li;
    }
    if (last_swa < li_begin || last_full < li_begin) {
      std::fprintf(stderr, "[smiddy] warn: Gemma4MtpDrafter skipped (last stage li_begin=%d lacks both SWA & full KV layers)\n", li_begin);
      return nullptr;
    }

    bool ok = true;
    uint64_t avram = 0;
    ok = ok && load_asst_proj(A->archive_, "pre_projection.weight", A->hidden_size_, 2 * bH, A->quant_mode_, stream, A->pre_proj_, &avram, err_buf, err_cap);
    ok = ok && load_asst_proj(A->archive_, "post_projection.weight", bH, A->hidden_size_, A->quant_mode_, stream, A->post_proj_, &avram, err_buf, err_cap);
    ok = ok && load_asst_proj(A->archive_, "model.embed_tokens.weight", A->vocab_size_, A->hidden_size_, A->quant_mode_, stream, A->lm_head_, &avram, err_buf, err_cap);
    if (ok) {
      A->norm_ = load_bf16_tensor(A->archive_, "model.norm.weight", A->hidden_size_, stream, err_buf, err_cap);
      ok = (A->norm_ != nullptr);
      avram += uint64_t(A->hidden_size_) * 2ULL;
    }
    A->layers_.resize(num_al);
    int max_aq = 0;
    for (int li = 0; li < num_al && ok; ++li) {
      auto& AL = A->layers_[li];
      std::string lp = "model.layers." + std::to_string(li);
      bool is_glob = (li < static_cast<int>(ltypes.size()))
          ? (ltypes[li].find("full") != std::string::npos)
          : (li == num_al - 1);
      AL.is_global = is_glob;
      AL.head_dim = is_glob ? A->global_head_dim_ : A->head_dim_;
      AL.src_kv_layer = is_glob ? last_full : last_swa;
      int q_dim = A->num_heads_ * AL.head_dim;
      max_aq = std::max(max_aq, q_dim);
      AL.input_ln = load_bf16_tensor(A->archive_, lp + ".input_layernorm.weight", A->hidden_size_, stream, err_buf, err_cap);
      AL.q_norm = load_bf16_tensor(A->archive_, lp + ".self_attn.q_norm.weight", AL.head_dim, stream, err_buf, err_cap);
      AL.post_attn_ln = load_bf16_tensor_opt(A->archive_, lp + ".post_attention_layernorm.weight", A->hidden_size_, stream, &ok, err_buf, err_cap);
      AL.pre_ffn_ln = load_bf16_tensor_opt(A->archive_, lp + ".pre_feedforward_layernorm.weight", A->hidden_size_, stream, &ok, err_buf, err_cap);
      AL.post_ffn_ln = load_bf16_tensor_opt(A->archive_, lp + ".post_feedforward_layernorm.weight", A->hidden_size_, stream, &ok, err_buf, err_cap);
      if (!AL.input_ln || !AL.q_norm) ok = false;
      const TensorInfo* ls_ti = A->archive_.find(lp + ".layer_scalar");
      if (ls_ti && A->archive_.data_ptr(*ls_ti)) {
        if (ls_ti->dtype == "BF16" && ls_ti->nbytes == 2) {
          AL.layer_scalar = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(A->archive_.data_ptr(*ls_ti)));
        } else if (ls_ti->dtype == "F32" && ls_ti->nbytes == 4) {
          std::memcpy(&AL.layer_scalar, A->archive_.data_ptr(*ls_ti), 4);
        }
      }
      int half_d = AL.head_dim / 2;
      std::vector<float> hinv(half_d, 0.0f);
      float theta = is_glob ? A->global_rope_theta_ : A->rope_theta_;
      float frac = is_glob ? A->partial_rotary_factor_ : 1.0f;
      int rope_angles = static_cast<int>(frac * static_cast<float>(AL.head_dim) / 2.0f);
      for (int j = 0; j < rope_angles; ++j) {
        hinv[j] = 1.0f / std::pow(theta, (2.0f * j) / static_cast<float>(AL.head_dim));
      }
      if (cudaMalloc(&AL.inv_freq, size_t(half_d) * 4) != cudaSuccess ||
          cudaMemcpyAsync(AL.inv_freq, hinv.data(), size_t(half_d) * 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        ok = false;
      }
      ok = ok && load_asst_proj(A->archive_, lp + ".self_attn.q_proj.weight", q_dim, A->hidden_size_, A->quant_mode_, stream, AL.q_proj, &avram, err_buf, err_cap);
      ok = ok && load_asst_proj(A->archive_, lp + ".self_attn.o_proj.weight", A->hidden_size_, q_dim, A->quant_mode_, stream, AL.o_proj, &avram, err_buf, err_cap);
      ok = ok && load_asst_fused_proj(A->archive_, lp + ".mlp.gate_proj.weight", lp + ".mlp.up_proj.weight",
                                      A->ffn_size_, A->ffn_size_, A->hidden_size_, A->quant_mode_, stream, AL.gate_up_proj, &avram, err_buf, err_cap);
      ok = ok && load_asst_proj(A->archive_, lp + ".mlp.down_proj.weight", A->hidden_size_, A->ffn_size_, A->quant_mode_, stream, AL.down_proj, &avram, err_buf, err_cap);
    }
    auto ab = [&](__nv_bfloat16*& p, size_t n) -> bool {
      avram += n * 2ULL;
      return cudaMalloc(&p, n * 2ULL) == cudaSuccess;
    };
    if (ok &&
        ab(A->in_2h_, 2ULL * bH) && ab(A->x_, A->hidden_size_) && ab(A->h_, A->hidden_size_) &&
        ab(A->q_, max_aq) && ab(A->q_rope_, max_aq) && ab(A->attn_out_, max_aq) &&
        ab(A->o_out_, A->hidden_size_) && ab(A->gate_, 2ULL * A->ffn_size_) &&
        ab(A->mid_, A->ffn_size_) && ab(A->mlp_out_, A->hidden_size_) && ab(A->logits_, A->vocab_size_) &&
        ab(A->last_hidden_, bH) &&
        cudaMalloc(&A->d_argmax_, 4) == cudaSuccess &&
        cudaMalloc(&A->d_pos_, 4) == cudaSuccess &&
        cudaMalloc(&A->d_draft_toks_, static_cast<size_t>(kMaxDraftTokens) * 4) == cudaSuccess &&
        cudaMallocHost(&A->h_tid_pin_, 4) == cudaSuccess &&
        cudaMallocHost(&A->h_pos_pin_, 4) == cudaSuccess &&
        cudaMallocHost(&A->h_draft_toks_pin_, static_cast<size_t>(kMaxDraftTokens) * 4) == cudaSuccess &&
        cudaMallocHost(&A->h_embed_pin_, static_cast<size_t>(bH) * 2) == cudaSuccess) {
      cuda::init_generic_sdpa_scratch(
          1, A->num_heads_, std::max(A->head_dim_, A->global_head_dim_), stream);
      A->vram_bytes_ = avram;
      A->enabled_ = true;
      *resident_bytes += avram;
      A->archive_.advise_dontneed();
      if (err_buf && err_cap) err_buf[0] = '\0';
      return A;
    }
    std::fprintf(stderr, "[smiddy] warn: failed loading companion assistant %s: %s\n",
                 asst_dir.c_str(), (err_buf && err_buf[0]) ? err_buf : "OOM");
    if (err_buf && err_cap) err_buf[0] = '\0';
    cudaGetLastError();
    return nullptr;
  }

 private:
  void free_all() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    if (step_graph_cont_) { cudaGraphExecDestroy(step_graph_cont_); step_graph_cont_ = nullptr; }
    if (step_graph_last_) { cudaGraphExecDestroy(step_graph_last_); step_graph_last_ = nullptr; }
    captured_stream_ = nullptr;
    graph_failed_ = false;
    pre_proj_.free_all();
    post_proj_.free_all();
    lm_head_.free_all();
    f(norm_);
    for (auto& L : layers_) L.free_all();
    layers_.clear();
    f(in_2h_); f(x_); f(h_); f(q_); f(q_rope_); f(attn_out_); f(o_out_);
    f(gate_); f(up_); f(mid_); f(mlp_out_); f(logits_); f(last_hidden_);
    f(d_argmax_); f(d_pos_); f(d_draft_toks_);
    if (h_embed_pin_) { cudaFreeHost(h_embed_pin_); h_embed_pin_ = nullptr; }
    if (h_tid_pin_) { cudaFreeHost(h_tid_pin_); h_tid_pin_ = nullptr; }
    if (h_pos_pin_) { cudaFreeHost(h_pos_pin_); h_pos_pin_ = nullptr; }
    if (h_draft_toks_pin_) { cudaFreeHost(h_draft_toks_pin_); h_draft_toks_pin_ = nullptr; }
    archive_.close();
    enabled_ = false;
  }

  static constexpr int kMaxDraftTokens = 16;
  int32_t* h_tid_pin_ = nullptr;
  int32_t* h_pos_pin_ = nullptr;
  int32_t* h_draft_toks_pin_ = nullptr;
  int32_t* d_pos_ = nullptr;
  int32_t* d_draft_toks_ = nullptr;
  cudaGraphExec_t step_graph_cont_ = nullptr;
  cudaGraphExec_t step_graph_last_ = nullptr;
  cudaStream_t captured_stream_ = nullptr;
  bool graph_failed_ = false;

  bool enabled_ = false;
  int quant_mode_ = 2;
  int draft_k_ = 4;
  int hidden_size_ = 0;
  int ffn_size_ = 0;
  int num_heads_ = 0;
  int head_dim_ = 256;
  int global_head_dim_ = 512;
  int vocab_size_ = 0;
  int backbone_hidden_size_ = 0;
  float norm_eps_ = 1e-6f;
  float rope_theta_ = 10000.0f;
  float global_rope_theta_ = 1000000.0f;
  float partial_rotary_factor_ = 0.25f;
  uint64_t vram_bytes_ = 0;

  WeightArchive archive_;
  AsstProj pre_proj_;
  AsstProj post_proj_;
  AsstProj lm_head_;
  __nv_bfloat16* norm_ = nullptr;
  std::vector<AsstLayer> layers_;

  __nv_bfloat16* in_2h_ = nullptr;
  __nv_bfloat16* x_ = nullptr;
  __nv_bfloat16* h_ = nullptr;
  __nv_bfloat16* q_ = nullptr;
  __nv_bfloat16* q_rope_ = nullptr;
  __nv_bfloat16* attn_out_ = nullptr;
  __nv_bfloat16* o_out_ = nullptr;
  __nv_bfloat16* gate_ = nullptr;
  __nv_bfloat16* up_ = nullptr;
  __nv_bfloat16* mid_ = nullptr;
  __nv_bfloat16* mlp_out_ = nullptr;
  __nv_bfloat16* logits_ = nullptr;
  __nv_bfloat16* last_hidden_ = nullptr;
  __nv_bfloat16* h_embed_pin_ = nullptr;
  int32_t* d_argmax_ = nullptr;
};

struct DFlashLayer {
  bool is_sliding = false;
  bool ring_mode = false;
  bool block_causal = true;
  bool has_conv = false;
  int window_size = 0;
  int cache_cap = 0;

  __nv_bfloat16* input_ln = nullptr;
  __nv_bfloat16* post_attn_ln = nullptr;
  __nv_bfloat16* q_norm = nullptr;
  __nv_bfloat16* k_norm = nullptr;
  AsstProj q_proj;
  AsstProj kv_proj;
  AsstProj k_proj;
  AsstProj v_proj;
  AsstProj o_proj;
  AsstProj gate_up_proj;
  AsstProj down_proj;
  __nv_bfloat16* attn_conv_base = nullptr;
  AsstProj attn_conv_proj;
  __nv_bfloat16* mlp_conv_base = nullptr;
  AsstProj mlp_conv_proj;
  __nv_bfloat16* k_cache = nullptr;
  __nv_bfloat16* v_cache = nullptr;
  int8_t* k_cache_i8 = nullptr;
  int8_t* v_cache_i8 = nullptr;
  float* k_scale = nullptr;
  float* v_scale = nullptr;
  bool use_i8_kv = false;

  void free_all() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(input_ln); f(post_attn_ln); f(q_norm); f(k_norm);
    q_proj.free_all(); kv_proj.free_all(); k_proj.free_all(); v_proj.free_all(); o_proj.free_all();
    gate_up_proj.free_all(); down_proj.free_all();
    f(attn_conv_base); attn_conv_proj.free_all();
    f(mlp_conv_base); mlp_conv_proj.free_all();
    f(k_cache); f(v_cache);
    f(k_cache_i8); f(v_cache_i8); f(k_scale); f(v_scale);
    use_i8_kv = false;
    has_conv = false;
  }
};

class DFlashDrafter final : public IDrafter {
 public:
  ~DFlashDrafter() override { free_all(); }

  bool enabled() const override { return enabled_; }
  const char* name() const override { return is_dflash2_ ? "dflash2" : "dflash"; }
  int draft_k() const override { return draft_k_; }
  int max_verify_m() const override { return std::min(block_size_, draft_k_ + 1); }
  uint64_t vram_bytes() const override { return vram_bytes_; }
  const char* dtype_label() const override { return draft_quant_label(quant_mode_); }
  bool needs_layer_taps() const override { return enabled_; }
  bool wants_tap(int tap_id) const override {
    return tap_id >= 0 && tap_id < static_cast<int>(tap_id_to_slot_.size()) &&
           tap_id_to_slot_[tap_id] >= 0;
  }

  cudaError_t seed_hidden(
      const __nv_bfloat16* d_h, int hidden_size, cudaStream_t stream) override {
    (void)d_h; (void)hidden_size; (void)stream;
    return cudaSuccess;
  }

  void on_generate_begin(int n_prompt, int reused_len, cudaStream_t stream) override {
    (void)stream;
    in_prefill_ = true;
    ctx_len_ = reused_len;
    if (reused_len <= 0) {
      cached_len_ = 0;
      cached_dirty_len_ = 0;
    }
    prefill_capture_start_ = std::max(
        reused_len, all_sliding_ ? std::max(0, n_prompt - sliding_window_) : 0);
  }

  bool has_ring_layers() const override {
    for (const auto& L : layers_) {
      if (L.ring_mode && L.k_cache && L.v_cache) return true;
    }
    return false;
  }

  bool has_host_kv() const override { return !layers_.empty(); }

  bool can_reuse_host_slot(
      int reused_len, int slot_cached_len, int slot_dirty_len) const override {
    if (reused_len <= 0) return true;
    if (reused_len > slot_cached_len) return false;
    for (const auto& L : layers_) {
      if (!L.ring_mode) continue;
      if (slot_dirty_len > L.cache_cap &&
          (slot_dirty_len - reused_len) > (L.cache_cap - L.window_size)) {
        return false;
      }
    }
    return true;
  }

  size_t host_slot_bytes() const override {
    if (layers_.empty() || cached_len_ <= 0) return 0;
    const int kv_dim = num_kv_heads_ * head_dim_;
    size_t total = 0;
    for (const auto& L : layers_) {
      const int rows = L.ring_mode
          ? ((cached_dirty_len_ <= L.cache_cap)
                 ? std::min(L.cache_cap, std::max(cached_len_, cached_dirty_len_))
                 : L.cache_cap)
          : std::min(L.cache_cap, std::max(cached_len_, 0));
      if (rows <= 0) continue;
      if (L.use_i8_kv) {
        if (!L.k_cache_i8 || !L.v_cache_i8 || !L.k_scale || !L.v_scale) return 0;
        total += 2ULL * static_cast<size_t>(rows) *
                 (static_cast<size_t>(kv_dim) * sizeof(int8_t) +
                  static_cast<size_t>(num_kv_heads_) * sizeof(float));
      } else {
        if (!L.k_cache || !L.v_cache) return 0;
        total += 2ULL * static_cast<size_t>(rows) * static_cast<size_t>(kv_dim) * sizeof(__nv_bfloat16);
      }
    }
    return total;
  }

  bool save_host_slot(
      std::vector<uint8_t>& out_kv,
      int* out_cached_len,
      int* out_dirty_len,
      int* out_snap_pos,
      std::vector<std::vector<uint8_t>>& out_snap_k,
      std::vector<std::vector<uint8_t>>& out_snap_v,
      cudaStream_t stream) const override {
    const size_t nb = host_slot_bytes();
    if (nb == 0) {
      out_kv.clear();
      if (out_cached_len) *out_cached_len = 0;
      if (out_dirty_len) *out_dirty_len = 0;
      if (out_snap_pos) *out_snap_pos = 0;
      out_snap_k.clear();
      out_snap_v.clear();
      return true;
    }
    try {
      out_kv.resize(nb);
    } catch (...) {
      return false;
    }
    const int kv_dim = num_kv_heads_ * head_dim_;
    uint8_t* p = out_kv.data();
    auto cp = [&](const void* src, size_t bytes) -> bool {
      if (bytes == 0) return true;
      if (cudaMemcpyAsync(p, src, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
      p += bytes;
      return true;
    };
    for (const auto& L : layers_) {
      const int rows = L.ring_mode
          ? ((cached_dirty_len_ <= L.cache_cap)
                 ? std::min(L.cache_cap, std::max(cached_len_, cached_dirty_len_))
                 : L.cache_cap)
          : std::min(L.cache_cap, std::max(cached_len_, 0));
      if (rows <= 0) continue;
      if (L.use_i8_kv) {
        const size_t kb = static_cast<size_t>(rows) * static_cast<size_t>(kv_dim) * sizeof(int8_t);
        const size_t sb = static_cast<size_t>(rows) * static_cast<size_t>(num_kv_heads_) * sizeof(float);
        if (!cp(L.k_cache_i8, kb) || !cp(L.v_cache_i8, kb) ||
            !cp(L.k_scale, sb) || !cp(L.v_scale, sb)) {
          return false;
        }
      } else {
        const size_t kb = static_cast<size_t>(rows) * static_cast<size_t>(kv_dim) * sizeof(__nv_bfloat16);
        if (!cp(L.k_cache, kb) || !cp(L.v_cache, kb)) return false;
      }
    }
    if (out_cached_len) *out_cached_len = cached_len_;
    if (out_dirty_len) *out_dirty_len = cached_dirty_len_;
    if (out_snap_pos) *out_snap_pos = snap_pos_;
    out_snap_k = snap_k_;
    out_snap_v = snap_v_;
    return true;
  }

  bool restore_host_slot(
      const std::vector<uint8_t>& in_kv,
      int cached_len,
      int dirty_len,
      int snap_pos,
      const std::vector<std::vector<uint8_t>>& snap_k,
      const std::vector<std::vector<uint8_t>>& snap_v,
      cudaStream_t stream) override {
    if (layers_.empty() || cached_len <= 0) {
      cached_len_ = 0;
      cached_dirty_len_ = 0;
      ctx_len_ = 0;
      return true;
    }
    const int kv_dim = num_kv_heads_ * head_dim_;
    size_t expect = 0;
    for (const auto& L : layers_) {
      const int rows = L.ring_mode
          ? ((dirty_len <= L.cache_cap)
                 ? std::min(L.cache_cap, std::max(cached_len, dirty_len))
                 : L.cache_cap)
          : std::min(L.cache_cap, std::max(cached_len, 0));
      if (rows <= 0) continue;
      if (L.use_i8_kv) {
        expect += 2ULL * static_cast<size_t>(rows) *
                  (static_cast<size_t>(kv_dim) * sizeof(int8_t) +
                   static_cast<size_t>(num_kv_heads_) * sizeof(float));
      } else {
        expect += 2ULL * static_cast<size_t>(rows) * static_cast<size_t>(kv_dim) * sizeof(__nv_bfloat16);
      }
    }
    if (expect != in_kv.size()) return false;
    const uint8_t* p = in_kv.data();
    auto cp = [&](void* dst, size_t bytes) -> bool {
      if (bytes == 0) return true;
      if (cudaMemcpyAsync(dst, p, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
      p += bytes;
      return true;
    };
    for (auto& L : layers_) {
      const int rows = L.ring_mode
          ? ((dirty_len <= L.cache_cap)
                 ? std::min(L.cache_cap, std::max(cached_len, dirty_len))
                 : L.cache_cap)
          : std::min(L.cache_cap, std::max(cached_len, 0));
      if (rows <= 0) continue;
      if (L.use_i8_kv) {
        const size_t kb = static_cast<size_t>(rows) * static_cast<size_t>(kv_dim) * sizeof(int8_t);
        const size_t sb = static_cast<size_t>(rows) * static_cast<size_t>(num_kv_heads_) * sizeof(float);
        if (!cp(L.k_cache_i8, kb) || !cp(L.v_cache_i8, kb) ||
            !cp(L.k_scale, sb) || !cp(L.v_scale, sb)) {
          return false;
        }
      } else {
        const size_t kb = static_cast<size_t>(rows) * static_cast<size_t>(kv_dim) * sizeof(__nv_bfloat16);
        if (!cp(L.k_cache, kb) || !cp(L.v_cache, kb)) return false;
      }
    }
    cached_len_ = cached_len;
    cached_dirty_len_ = dirty_len;
    ctx_len_ = cached_len;
    snap_pos_ = snap_pos;
    snap_k_ = snap_k;
    snap_v_ = snap_v;
    return true;
  }

  bool can_reuse_prefix(int reused_len) const override {
    if (reused_len <= 0) return true;
    if (reused_len > cached_len_) return false;
    for (const auto& L : layers_) {
      if (!L.ring_mode) continue;
      if (cached_dirty_len_ > L.cache_cap &&
          (cached_dirty_len_ - reused_len) > (L.cache_cap - L.window_size)) {
        return false;
      }
    }
    return true;
  }

  int max_reusable_prefix(int max_lcp) const override {
    int cand = std::min(max_lcp, cached_len_);
    if (cand <= 0) return 0;
    return can_reuse_prefix(cand) ? cand : 0;
  }

  bool save_prefix_snapshot(int pos, cudaStream_t stream) override {
    if (pos <= 0 || cached_len_ < pos) return false;
    bool any_ring = false;
    for (const auto& L : layers_) {
      if (L.ring_mode && L.k_cache && L.v_cache) any_ring = true;
    }
    if (!any_ring) {
      snap_pos_ = pos;
      return true;
    }
    if (snap_k_.size() != layers_.size()) {
      snap_k_.resize(layers_.size());
      snap_v_.resize(layers_.size());
    }
    for (size_t li = 0; li < layers_.size(); ++li) {
      const auto& L = layers_[li];
      if (!L.ring_mode || !L.k_cache || !L.v_cache) continue;
      const size_t nb = static_cast<size_t>(L.cache_cap) * num_kv_heads_ * head_dim_ * sizeof(__nv_bfloat16);
      if (snap_k_[li].size() != nb) snap_k_[li].resize(nb);
      if (snap_v_[li].size() != nb) snap_v_[li].resize(nb);
      if (cudaMemcpyAsync(snap_k_[li].data(), L.k_cache, nb, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaMemcpyAsync(snap_v_[li].data(), L.v_cache, nb, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        snap_pos_ = 0;
        return false;
      }
    }
    snap_pos_ = pos;
    return true;
  }

  bool restore_prefix_snapshot(int pos, cudaStream_t stream) override {
    if (pos <= 0) return false;
    bool any_ring = false;
    for (const auto& L : layers_) {
      if (L.ring_mode && L.k_cache && L.v_cache) any_ring = true;
    }
    if (!any_ring) {
      if (cached_len_ >= pos) {
        ctx_len_ = pos;
        return true;
      }
      return false;
    }
    if (snap_pos_ != pos || snap_k_.size() != layers_.size()) return false;
    for (size_t li = 0; li < layers_.size(); ++li) {
      const auto& L = layers_[li];
      if (!L.ring_mode || !L.k_cache || !L.v_cache) continue;
      const size_t nb = static_cast<size_t>(L.cache_cap) * num_kv_heads_ * head_dim_ * sizeof(__nv_bfloat16);
      if (snap_k_[li].size() != nb || snap_v_[li].size() != nb) return false;
      if (cudaMemcpyAsync(L.k_cache, snap_k_[li].data(), nb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(L.v_cache, snap_v_[li].data(), nb, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
      }
    }
    cached_len_ = pos;
    cached_dirty_len_ = pos;
    ctx_len_ = pos;
    return true;
  }

  cudaError_t on_layer_output(
      int tap_id,
      const __nv_bfloat16* d_x,
      int M,
      int start_pos,
      int hidden_size,
      cudaStream_t stream) override {
    if (tap_id < 0 || tap_id >= static_cast<int>(tap_id_to_slot_.size())) return cudaSuccess;
    int slot = tap_id_to_slot_[tap_id];
    if (slot < 0) return cudaSuccess;
    if (in_prefill_ && start_pos + M <= prefill_capture_start_) return cudaSuccess;
    if (hidden_size != target_hidden_size_ || M <= 0 || M > chunk_m_) return cudaErrorInvalidValue;
    const size_t row_bytes = static_cast<size_t>(target_hidden_size_) * sizeof(__nv_bfloat16);
    const size_t dpitch = static_cast<size_t>(n_taps_) * row_bytes;
    return cudaMemcpy2DAsync(
        tap_concat_ + static_cast<size_t>(slot) * target_hidden_size_, dpitch,
        d_x, row_bytes, row_bytes, static_cast<size_t>(M),
        cudaMemcpyDeviceToDevice, stream);
  }

  cudaError_t on_prefill_chunk_done(int M, int start_pos, cudaStream_t stream) override {
    if (start_pos + M <= prefill_capture_start_) return cudaSuccess;
    int row0 = std::max(0, prefill_capture_start_ - start_pos);
    return ingest_context_taps(row0, M - row0, start_pos + row0, stream);
  }

  cudaError_t on_verify_commit(
      int n_committed,
      int start_pos,
      const __nv_bfloat16* d_h_last_accepted,
      int hidden_size,
      cudaStream_t stream) override {
    (void)d_h_last_accepted; (void)hidden_size;
    in_prefill_ = false;
    if (n_committed <= 0) return cudaSuccess;
    if (use_ingest_graph_ && n_committed >= 1 && n_committed <= 16 &&
        d_ingest_pos_ != nullptr && h_ingest_pos_pin_ != nullptr) {
      if (!ingest_warmed_up_[n_committed]) {
        cudaError_t ce = ingest_context_taps(0, n_committed, start_pos, stream);
        if (ce == cudaSuccess) ingest_warmed_up_[n_committed] = true;
        return ce;
      }
      *h_ingest_pos_pin_ = start_pos;
      cudaError_t ce = cudaMemcpyAsync(d_ingest_pos_, h_ingest_pos_pin_, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream);
      cudaGraphExec_t& slot = ingest_graph_[n_committed];
      if (ce == cudaSuccess && !slot) {
        cudaGraph_t g = nullptr;
        ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) {
          ce = ingest_context_taps_body(0, n_committed, start_pos, d_ingest_pos_, stream);
        }
        cudaError_t ec = cudaStreamEndCapture(stream, &g);
        if (ce == cudaSuccess) ce = ec;
        if (ce == cudaSuccess && g != nullptr) {
          ce = cudaGraphInstantiate(&slot, g, nullptr, nullptr, 0);
          cudaGraphDestroy(g);
        } else if (g != nullptr) {
          cudaGraphDestroy(g);
        }
        if (ce != cudaSuccess || !slot) {
          std::fprintf(stderr, "[smiddy] warn: DFlash ingest CUDA graph capture failed (n=%d: %s); falling back to eager\n",
                       n_committed, cudaGetErrorString(ce));
          cudaGetLastError();
          slot = nullptr;
          use_ingest_graph_ = false;
          return ingest_context_taps(0, n_committed, start_pos, stream);
        }
      }
      if (ce == cudaSuccess) {
        ce = cudaGraphLaunch(slot, stream);
      }
      ctx_len_ = start_pos + n_committed;
      cached_len_ = ctx_len_;
      if (ctx_len_ > cached_dirty_len_) cached_dirty_len_ = ctx_len_;
      return ce;
    }
    return ingest_context_taps(0, n_committed, start_pos, stream);
  }

  cudaError_t draft_tokens(
      TargetDraftContext& tctx,
      int32_t last_tok,
      int kv_len,
      int k_step,
      int32_t* draft_toks_out) override {
    in_prefill_ = false;
    const auto stream = tctx.stream;
    const int H = hidden_size_;
    const int Hq = num_heads_;
    const int Hkv = num_kv_heads_;
    const int D = head_dim_;
    const int F = ffn_size_;
    const int q_dim = Hq * D;
    const int kv_dim = Hkv * D;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int n_pred = std::min(k_step, draft_k_);
    if (n_pred <= 0) return cudaSuccess;
    const int blk = all_block_causal_
        ? std::min(block_size_, n_pred + (sample_from_anchor_ ? 0 : 1))
        : block_size_;

    int32_t blk_toks[16];
    const int blk_cap = std::min(blk, 16);
    blk_toks[0] = (last_tok >= 0 && last_tok < target_vocab_size_) ? last_tok : 0;
    const int32_t mask_tid = (mask_token_id_ >= 0 && mask_token_id_ < target_vocab_size_) ? mask_token_id_ : 0;
    for (int i = 1; i < blk_cap; ++i) blk_toks[i] = mask_tid;

    cudaError_t ce = cudaSuccess;
    const __nv_bfloat16* mmap_src = h_embed_mmap_ ? h_embed_mmap_ : tctx.h_embed_mmap;
    const bool use_fast_mask_emb =
        (mmap_src != nullptr || tctx.h_embed_mmap_f32 != nullptr) &&
        !(std::getenv("SMIDDY_DFLASH_MASK_CACHE") &&
          std::string(std::getenv("SMIDDY_DFLASH_MASK_CACHE")) == "0");
    if (use_fast_mask_emb && blk > 1 && !mask_emb_ready_ && !draft_warmed_up_) {
      if (!d_mask_emb_) {
        if (cudaMalloc(&d_mask_emb_, static_cast<size_t>(block_size_) * H * sizeof(__nv_bfloat16)) != cudaSuccess) {
          cudaGetLastError();
          d_mask_emb_ = nullptr;
        }
      }
      if (d_mask_emb_) {
        const size_t mb = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
        if (mmap_src != nullptr) {
          for (int i = 1; i < block_size_; ++i) {
            std::memcpy(h_embed_pin_ + static_cast<size_t>(i) * H,
                        mmap_src + static_cast<size_t>(mask_tid) * H, mb);
          }
        } else {
          const float* src = tctx.h_embed_mmap_f32 + static_cast<size_t>(mask_tid) * H;
          __nv_bfloat16* dst1 = h_embed_pin_ + H;
          for (int j = 0; j < H; ++j) dst1[j] = __float2bfloat16_rn(src[j]);
          for (int i = 2; i < block_size_; ++i) {
            std::memcpy(h_embed_pin_ + static_cast<size_t>(i) * H, dst1, mb);
          }
        }
        if (cudaMemcpyAsync(d_mask_emb_ + H, h_embed_pin_ + H,
                            static_cast<size_t>(block_size_ - 1) * mb,
                            cudaMemcpyHostToDevice, stream) == cudaSuccess) {
          mask_emb_ready_ = true;
        } else {
          cudaGetLastError();
        }
      }
    }
    if (h_embed_mmap_ != nullptr) {
      if (mask_emb_ready_) {
        std::memcpy(h_embed_pin_, h_embed_mmap_ + static_cast<size_t>(blk_toks[0]) * H,
                    static_cast<size_t>(H) * sizeof(__nv_bfloat16));
        ce = cudaMemcpyAsync(x_, h_embed_pin_, static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream);
      } else {
        for (int i = 0; i < blk; ++i) {
          std::memcpy(
              h_embed_pin_ + static_cast<size_t>(i) * H,
              h_embed_mmap_ + static_cast<size_t>(blk_toks[i]) * H,
              static_cast<size_t>(H) * sizeof(__nv_bfloat16));
        }
        ce = cudaMemcpyAsync(x_, h_embed_pin_, static_cast<size_t>(blk) * H * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream);
      }
    } else if (tctx.h_embed_mmap != nullptr) {
      if (mask_emb_ready_) {
        std::memcpy(h_embed_pin_, tctx.h_embed_mmap + static_cast<size_t>(blk_toks[0]) * H,
                    static_cast<size_t>(H) * sizeof(__nv_bfloat16));
        ce = cudaMemcpyAsync(x_, h_embed_pin_, static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream);
      } else {
        for (int i = 0; i < blk; ++i) {
          std::memcpy(
              h_embed_pin_ + static_cast<size_t>(i) * H,
              tctx.h_embed_mmap + static_cast<size_t>(blk_toks[i]) * H,
              static_cast<size_t>(H) * sizeof(__nv_bfloat16));
        }
        ce = cudaMemcpyAsync(x_, h_embed_pin_, static_cast<size_t>(blk) * H * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream);
      }
    } else if (tctx.h_embed_mmap_f32 != nullptr) {
      if (mask_emb_ready_) {
        const float* src = tctx.h_embed_mmap_f32 + static_cast<size_t>(blk_toks[0]) * H;
        for (int j = 0; j < H; ++j) h_embed_pin_[j] = __float2bfloat16_rn(src[j]);
        ce = cudaMemcpyAsync(x_, h_embed_pin_, static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream);
      } else {
        for (int i = 0; i < blk; ++i) {
          const float* src = tctx.h_embed_mmap_f32 + static_cast<size_t>(blk_toks[i]) * H;
          __nv_bfloat16* dst = h_embed_pin_ + static_cast<size_t>(i) * H;
          for (int j = 0; j < H; ++j) dst[j] = __float2bfloat16_rn(src[j]);
        }
        ce = cudaMemcpyAsync(x_, h_embed_pin_, static_cast<size_t>(blk) * H * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream);
      }
    } else if (tctx.embed_tokens != nullptr) {
      ce = cudaMemcpyAsync(tctx.d_toks, blk_toks, static_cast<size_t>(blk) * 4, cudaMemcpyHostToDevice, stream);
      if (ce == cudaSuccess) {
        ce = cuda::generic_embed_bf16(tctx.embed_tokens, tctx.d_toks, x_, blk, target_vocab_size_, H, 1.0f, stream);
      }
    } else {
      return cudaErrorInvalidDevicePointer;
    }

    if (ce != cudaSuccess) return ce;

    const bool can_graph =
        use_draft_graph_ && d_kv_len_ != nullptr && h_kv_len_pin_ != nullptr &&
        n_pred >= 1 && n_pred <= 16 &&
        !(use_target_lm_head_ && tctx.rctx && tctx.rctx->lm_head_proj.offloaded);
    if (can_graph && draft_warmed_up_) {
      *h_kv_len_pin_ = kv_len;
      ce = cudaMemcpyAsync(d_kv_len_, h_kv_len_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
      cudaGraphExec_t& dg = draft_graph_[n_pred];
      int& dg_blk = draft_graph_blk_[n_pred];
      if (ce == cudaSuccess && (!dg || dg_blk != blk)) {
        if (dg) {
          cudaGraphExecDestroy(dg);
          dg = nullptr;
        }
        cudaGraph_t g = nullptr;
        ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) ce = run_draft_body_gpu(tctx, blk, n_pred, kv_len, d_kv_len_);
        cudaError_t ec = cudaStreamEndCapture(stream, &g);
        if (ce == cudaSuccess) ce = ec;
        if (ce == cudaSuccess && g != nullptr) {
          ce = cudaGraphInstantiate(&dg, g, nullptr, nullptr, 0);
          cudaGraphDestroy(g);
        } else if (g != nullptr) {
          cudaGraphDestroy(g);
        }
        if (ce != cudaSuccess || !dg) {
          std::fprintf(stderr, "[smiddy] warn: DFlash CUDA graph capture failed (blk=%d n_pred=%d: %s); falling back to eager\n",
                       blk, n_pred, cudaGetErrorString(ce));
          cudaGetLastError();
          dg = nullptr;
          use_draft_graph_ = false;
          ce = run_draft_body_gpu(tctx, blk, n_pred, kv_len, nullptr);
        } else {
          dg_blk = blk;
          ce = cudaGraphLaunch(dg, stream);
        }
      } else if (ce == cudaSuccess) {
        ce = cudaGraphLaunch(dg, stream);
      }
    } else {
      ce = run_draft_body_gpu(tctx, blk, n_pred, kv_len, nullptr);
      if (ce == cudaSuccess && can_graph) draft_warmed_up_ = true;
    }
    if (ce != cudaSuccess) return ce;

    if (has_selector_) {
      const int K = selector_top_k_;
      const int R = selector_rank_;
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
      if (ce != cudaSuccess) return ce;

      auto bf16_bits_to_f32 = [](uint16_t u) -> float {
        uint32_t bits = static_cast<uint32_t>(u) << 16;
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
      };
      float ph[512];
      int32_t prev_tok = blk_toks[0];
      for (int p = 0; p < n_pred; ++p) {
        if (prev_tok < 0 || prev_tok >= target_vocab_size_) prev_tok = 0;
        const uint16_t* pr = reinterpret_cast<const uint16_t*>(pred_cb_mmap_ + static_cast<size_t>(prev_tok) * R);
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(h_sel_h_proj_pin_ + static_cast<size_t>(p) * R);
#if defined(__AVX2__) && defined(__FMA__)
        int r = 0;
        for (; r + 8 <= R; r += 8) {
          __m256 pv = _mm256_castsi256_ps(
              _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + r))), 16));
          __m256 hv = _mm256_castsi256_ps(
              _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + r))), 16));
          _mm256_storeu_ps(ph + r, _mm256_mul_ps(pv, hv));
        }
        for (; r < R; ++r) {
          ph[r] = bf16_bits_to_f32(pr[r]) * bf16_bits_to_f32(hp[r]);
        }
#else
        for (int r = 0; r < R; ++r) {
          ph[r] = bf16_bits_to_f32(pr[r]) * bf16_bits_to_f32(hp[r]);
        }
#endif
        const float* tv = h_topk_vals_pin_ + static_cast<size_t>(p) * K;
        const int32_t* ti = h_topk_ids_pin_ + static_cast<size_t>(p) * K;
        float best_score = -1e30f;
        int32_t best_tok = (ti[0] >= 0 && ti[0] < target_vocab_size_) ? ti[0] : 0;
        for (int c = 0; c < K; ++c) {
          if (c + 1 < K) {
            int32_t ncid = ti[c + 1];
            if (ncid < 0 || ncid >= target_vocab_size_) ncid = 0;
            smiddy_prefetch_nta(succ_cb_mmap_ + static_cast<size_t>(ncid) * R);
          }
          if (c + 2 < K) {
            int32_t ncid2 = ti[c + 2];
            if (ncid2 < 0 || ncid2 >= target_vocab_size_) ncid2 = 0;
            smiddy_prefetch_nta(succ_cb_mmap_ + static_cast<size_t>(ncid2) * R);
          }
          int32_t cid = ti[c];
          if (cid < 0 || cid >= target_vocab_size_) cid = 0;
          const uint16_t* sr = reinterpret_cast<const uint16_t*>(succ_cb_mmap_ + static_cast<size_t>(cid) * R);
          float dot = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
          __m256 acc0 = _mm256_setzero_ps();
          __m256 acc1 = _mm256_setzero_ps();
          int rr = 0;
          for (; rr + 16 <= R; rr += 16) {
            __m256 sv0 = _mm256_castsi256_ps(
                _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + rr))), 16));
            __m256 sv1 = _mm256_castsi256_ps(
                _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + rr + 8))), 16));
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ph + rr), sv0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ph + rr + 8), sv1, acc1);
          }
          __m256 sum = _mm256_add_ps(acc0, acc1);
          __m128 hi = _mm256_extractf128_ps(sum, 1);
          __m128 lo = _mm256_castps256_ps128(sum);
          __m128 s4 = _mm_add_ps(lo, hi);
          __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
          __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
          dot = _mm_cvtss_f32(s1);
          for (; rr < R; ++rr) {
            dot += ph[rr] * bf16_bits_to_f32(sr[rr]);
          }
#else
          for (int r = 0; r < R; ++r) {
            dot += ph[r] * bf16_bits_to_f32(sr[r]);
          }
#endif
          float sc = tv[c] + dot;
          if (sc > best_score) {
            best_score = sc;
            best_tok = cid;
          }
        }
        draft_toks_out[p] = best_tok;
        prev_tok = best_tok;
      }
      (void)q_dim;
      (void)kv_dim;
      return cudaSuccess;
    }
    int32_t h_raw[16];
    ce = cudaMemcpyAsync(h_raw, d_argmax_batch_, static_cast<size_t>(n_pred) * sizeof(int32_t),
                         cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ce;
    for (int i = 0; i < n_pred; ++i) {
      int32_t raw_id = h_raw[i];
      if (use_draft_vocab_) {
        if (raw_id < 0 || raw_id >= static_cast<int32_t>(d2t_host_.size())) raw_id = 0;
        int64_t tid = static_cast<int64_t>(raw_id) + d2t_host_[raw_id];
        if (tid < 0 || tid >= target_vocab_size_) tid = 0;
        draft_toks_out[i] = static_cast<int32_t>(tid);
      } else {
        draft_toks_out[i] = (raw_id >= 0 && raw_id < target_vocab_size_) ? raw_id : 0;
      }
    }
    (void)q_dim;
    (void)kv_dim;
    return cudaSuccess;
  }

  static std::unique_ptr<DFlashDrafter> try_load(
      const std::string& asst_dir,
      WeightArchive&& ar,
      const std::string& acfg,
      const ModelConfig& mc,
      int max_verify_m,
      int max_ctx,
      int chunk_m,
      cudaStream_t stream,
      uint64_t* resident_bytes,
      char* err_buf,
      size_t err_cap) {
    const std::string dcfg = j_find_obj(acfg, "dflash_config");
    auto aux_ids = j_get_int_list(acfg, "aux_hidden_state_layer_ids");
    if (aux_ids.empty()) {
      auto tgt_ids = j_get_int_list(dcfg, "target_layer_ids");
      if (tgt_ids.empty()) tgt_ids = j_get_int_list(acfg, "target_layer_ids");
      for (int id : tgt_ids) aux_ids.push_back(id + 1);  // SGLang captures before layer (id + 1).
    }
    if (aux_ids.empty()) {
      std::fprintf(stderr, "[smiddy] warn: DFlash %s missing aux_hidden_state_layer_ids / target_layer_ids\n",
                   asst_dir.c_str());
      return nullptr;
    }
    if (const char* ts_env = std::getenv("SMIDDY_DFLASH_TAP_SHIFT")) {
      const int shift = std::atoi(ts_env);
      if (shift != 0) {
        for (int& id : aux_ids) {
          id = std::max(0, std::min(mc.num_layers, id + shift));
        }
      }
    }
    for (int id : aux_ids) {
      if (id < 0 || id > mc.num_layers) {
        std::fprintf(stderr, "[smiddy] warn: DFlash %s tap layer %d out of [0, %d]\n",
                     asst_dir.c_str(), id, mc.num_layers);
        return nullptr;
      }
    }
    std::string tc = j_find_obj(acfg, "transformer_layer_config");
    if (tc.empty()) tc = acfg;

    auto D = std::make_unique<DFlashDrafter>();
    D->archive_ = std::move(ar);
    D->block_size_ = static_cast<int>(
        j_get_num(dcfg, "block_size", j_get_num(acfg, "block_size", 8)));
    if (D->block_size_ <= 0 || D->block_size_ > 16) {
      std::fprintf(stderr, "[smiddy] warn: DFlash %s unsupported block_size=%d (expected 1..16)\n",
                   asst_dir.c_str(), D->block_size_);
      return nullptr;
    }
    D->target_vocab_size_ = static_cast<int>(j_get_num(tc, "vocab_size", mc.vocab_size));
    if (D->target_vocab_size_ != mc.vocab_size) {
      std::fprintf(stderr, "[smiddy] warn: DFlash %s vocab_size=%d != target=%d\n",
                   asst_dir.c_str(), D->target_vocab_size_, mc.vocab_size);
      return nullptr;
    }
    D->hidden_size_ = static_cast<int>(j_get_num(tc, "hidden_size", mc.hidden_size));
    int tgt_h = static_cast<int>(j_get_num(acfg, "target_hidden_size", 0));
    D->target_hidden_size_ = (tgt_h > 0) ? tgt_h : mc.hidden_size;
    if (D->target_hidden_size_ != mc.hidden_size || D->hidden_size_ != mc.hidden_size) {
      std::fprintf(stderr, "[smiddy] warn: DFlash %s hidden mismatch (draft=%d, tgt=%d, model=%d)\n",
                   asst_dir.c_str(), D->hidden_size_, D->target_hidden_size_, mc.hidden_size);
      return nullptr;
    }
    D->ffn_size_ = static_cast<int>(j_get_num(tc, "intermediate_size", 6144));
    D->num_heads_ = static_cast<int>(j_get_num(tc, "num_attention_heads", 32));
    D->num_kv_heads_ = static_cast<int>(j_get_num(tc, "num_key_value_heads", 4));
    D->head_dim_ = static_cast<int>(j_get_num(tc, "head_dim", D->hidden_size_ / std::max(1, D->num_heads_)));
    D->norm_eps_ = static_cast<float>(j_get_num(tc, "rms_norm_eps", 1e-6));
    D->sliding_window_ = static_cast<int>(j_get_num(tc, "sliding_window", 0.0));
    D->sliding_window_non_causal_ = j_get_bool(acfg, "sliding_window_non_causal", false);
    D->sample_from_anchor_ = j_get_bool(acfg, "sample_from_anchor", false);
    D->mask_token_id_ = static_cast<int32_t>(
        j_get_num(dcfg, "mask_token_id", j_get_num(acfg, "mask_token_id", -1)));
    D->conv_kernel_size_ = static_cast<int>(j_get_num(dcfg, "conv_kernel_size", 0));
    D->conv_group_size_ = static_cast<int>(j_get_num(dcfg, "conv_group_size", 16));
    D->selector_rank_ = static_cast<int>(j_get_num(dcfg, "selector_rank", 0));
    D->selector_top_k_ = static_cast<int>(j_get_num(dcfg, "selector_top_k", 0));
    D->output_multiplier_ = static_cast<float>(j_get_num(dcfg, "output_multiplier", 1.0));
    D->is_dflash2_ = (D->conv_kernel_size_ > 0 || D->selector_rank_ > 0);
    // DFlash2 sets is_causal=true explicitly; DFlash v1 omits it and uses non-causal draft blocks.
    bool cfg_is_causal = j_get_bool(tc, "is_causal", D->is_dflash2_);
    if (const char* ce = std::getenv("SMIDDY_DFLASH_CAUSAL")) {
      cfg_is_causal = (std::string(ce) != "0");
    }
    if (D->conv_kernel_size_ != 0 && D->conv_kernel_size_ != 2) {
      std::fprintf(stderr, "[smiddy] warn: DFlash2 %s unsupported conv_kernel_size=%d\n",
                   asst_dir.c_str(), D->conv_kernel_size_);
      return nullptr;
    }
    if (D->conv_kernel_size_ == 2 && (D->conv_group_size_ <= 0 || (D->hidden_size_ % D->conv_group_size_) != 0)) {
      std::fprintf(stderr, "[smiddy] warn: DFlash2 %s invalid conv_group_size=%d for H=%d\n",
                   asst_dir.c_str(), D->conv_group_size_, D->hidden_size_);
      return nullptr;
    }
    if (D->selector_rank_ > 0) {
      if (D->selector_rank_ > 512 || D->selector_top_k_ <= 0 || D->selector_top_k_ > 32) {
        std::fprintf(stderr, "[smiddy] warn: DFlash2 %s unsupported selector rank=%d top_k=%d\n",
                     asst_dir.c_str(), D->selector_rank_, D->selector_top_k_);
        return nullptr;
      }
      D->has_selector_ = true;
    }
    int num_layers = static_cast<int>(j_get_num(tc, "num_hidden_layers", 5));
    auto ltypes = j_get_str_list(tc, "layer_types");
    std::string rp = j_find_obj(tc, "rope_parameters");
    D->rope_theta_ = static_cast<float>(
        !rp.empty() ? j_get_num(rp, "rope_theta", j_get_num(tc, "rope_theta", 1000000.0))
                    : j_get_num(tc, "rope_theta", 1000000.0));
    D->draft_vocab_size_ = static_cast<int>(j_get_num(acfg, "draft_vocab_size", 0));
    D->use_draft_vocab_ = (D->draft_vocab_size_ > 0 && D->draft_vocab_size_ != D->target_vocab_size_);
    D->lm_vocab_size_ = D->use_draft_vocab_ ? D->draft_vocab_size_ : D->target_vocab_size_;
    D->n_taps_ = static_cast<int>(aux_ids.size());
    D->chunk_m_ = chunk_m;
    D->draft_k_ = D->sample_from_anchor_ ? D->block_size_ : (D->block_size_ - 1);
    if (D->draft_k_ > max_verify_m - 1) D->draft_k_ = max_verify_m - 1;
    if (mc.num_experts >= 32) {
      const int moe_k_cap = 7;
      if (D->draft_k_ > moe_k_cap) D->draft_k_ = moe_k_cap;
    }
    if (const char* dk = std::getenv("SMIDDY_DRAFT_K")) {
      int kv = std::atoi(dk);
      int max_k = D->sample_from_anchor_ ? D->block_size_ : (D->block_size_ - 1);
      if (kv >= 1 && kv <= max_verify_m - 1 && kv <= max_k) D->draft_k_ = kv;
    }
    D->quant_mode_ = parse_draft_quant_mode();
    D->use_draft_graph_ =
        !(std::getenv("SMIDDY_NO_DRAFT_GRAPH") && std::string(std::getenv("SMIDDY_NO_DRAFT_GRAPH")) == "1");
    D->use_ingest_graph_ =
        D->use_draft_graph_ &&
        !(std::getenv("SMIDDY_DFLASH_INGEST_GRAPH") && std::string(std::getenv("SMIDDY_DFLASH_INGEST_GRAPH")) == "0");
    {
      int dev = 0, maj = 0, min = 0;
      const bool is_sm120 =
          (cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
           maj * 10 + min == 120);
      const bool allow_w4a4 =
          !(std::getenv("SMIDDY_W4A4") && std::string(std::getenv("SMIDDY_W4A4")) == "0");
      const char* df_w4a4_env = std::getenv("SMIDDY_DFLASH_W4A4");
      const bool want_df_w4a4 = (df_w4a4_env && df_w4a4_env[0] != '\0')
          ? (std::string(df_w4a4_env) != "0")
          : false;  // Keep DFlash2/v1 on W4A16; W4A4 drops DFlash2 K=7 acceptance (6.05 -> 5.29).
      D->use_w4a4_ = (D->quant_mode_ == 2 && is_sm120 && allow_w4a4 && want_df_w4a4);
    }
    struct LocalW4A4Guard {
      bool prev_;
      explicit LocalW4A4Guard(bool on) : prev_(get_w4a4_build_mode()) { set_w4a4_build_mode(on); }
      ~LocalW4A4Guard() { set_w4a4_build_mode(prev_); }
    };
    LocalW4A4Guard df_w4a4_guard(D->use_w4a4_);
    D->tap_id_to_slot_.assign(mc.num_layers + 1, -1);
    for (int s = 0; s < D->n_taps_; ++s) {
      D->tap_id_to_slot_[aux_ids[s]] = s;
    }

    // Host-mmap embed_tokens (zero GPU VRAM).
    const TensorInfo* eti = D->archive_.find("embed_tokens.weight");
    if (!eti) eti = D->archive_.find("model.embed_tokens.weight");
    if (eti && eti->dtype == "BF16" &&
        eti->nbytes == static_cast<size_t>(D->target_vocab_size_) * D->hidden_size_ * 2 &&
        D->archive_.data_ptr(*eti) != nullptr) {
      D->h_embed_mmap_ = reinterpret_cast<const __nv_bfloat16*>(D->archive_.data_ptr(*eti));
#ifdef __linux__
      long pg = sysconf(_SC_PAGESIZE);
      if (pg > 0) {
        uintptr_t a = reinterpret_cast<uintptr_t>(D->h_embed_mmap_);
        uintptr_t al = a & ~(static_cast<uintptr_t>(pg) - 1ULL);
        const size_t fl = (a - al) + eti->nbytes;
        madvise(reinterpret_cast<void*>(al), fl, MADV_RANDOM);
        if (!(std::getenv("SMIDDY_PLE_PREWARM") && std::string(std::getenv("SMIDDY_PLE_PREWARM")) == "0")) {
          madvise(reinterpret_cast<void*>(al), fl, MADV_WILLNEED);
        }
      }
#endif
    }

    bool ok = true;
    if (D->use_draft_vocab_) {
      const TensorInfo* d2t_ti = D->archive_.find("d2t");
      const uint8_t* raw = d2t_ti ? D->archive_.data_ptr(*d2t_ti) : nullptr;
      if (!raw || d2t_ti->dtype != "I64" ||
          d2t_ti->nbytes != static_cast<size_t>(D->draft_vocab_size_) * sizeof(int64_t)) {
        set_err(err_buf, err_cap, "DFlashDrafter: missing/bad d2t tensor");
        ok = false;
      } else {
        D->d2t_host_.resize(D->draft_vocab_size_);
        std::memcpy(D->d2t_host_.data(), raw, d2t_ti->nbytes);
      }
    }

    uint64_t avram = 0;
    const int fc_in = D->n_taps_ * D->target_hidden_size_;
    const std::string pfx_fc = (D->archive_.find("fc.weight") != nullptr) ? "" : "model.";
    ok = ok && load_asst_proj(D->archive_, pfx_fc + "fc.weight", D->hidden_size_, fc_in,
                              D->quant_mode_, stream, D->fc_, &avram, err_buf, err_cap);
    if (ok) {
      D->hidden_norm_ = load_bf16_tensor(D->archive_, pfx_fc + "hidden_norm.weight", D->hidden_size_, stream, err_buf, err_cap);
      D->norm_ = load_bf16_tensor(D->archive_, pfx_fc + "norm.weight", D->hidden_size_, stream, err_buf, err_cap);
      ok = (D->hidden_norm_ != nullptr && D->norm_ != nullptr);
      avram += 2ULL * D->hidden_size_ * sizeof(__nv_bfloat16);
    }
    if (ok) {
      const bool has_lm = (D->archive_.find("lm_head.weight") != nullptr) ||
                          (D->archive_.find("model.lm_head.weight") != nullptr);
      if (has_lm) {
        const std::string lm_name =
            (D->archive_.find("lm_head.weight") != nullptr) ? "lm_head.weight" : "model.lm_head.weight";
        ok = load_asst_proj(D->archive_, lm_name, D->lm_vocab_size_, D->hidden_size_,
                            D->quant_mode_, stream, D->lm_head_, &avram, err_buf, err_cap);
      } else {
        D->use_target_lm_head_ = true;
        D->use_draft_vocab_ = false;
        D->lm_vocab_size_ = D->target_vocab_size_;
      }
    }
    if (ok && D->has_selector_) {
      const std::string spfx = (D->archive_.find("candidate_selector.hidden_projection.weight") != nullptr)
          ? "candidate_selector."
          : "model.candidate_selector.";
      // Keep the small [R, H] hidden projection in BF16 for exact selector scoring.
      ok = load_asst_proj(D->archive_, spfx + "hidden_projection.weight",
                          D->selector_rank_, D->hidden_size_, /*quant_mode=*/0,
                          stream, D->sel_hidden_proj_, &avram, err_buf, err_cap);
      const size_t cb_bytes = static_cast<size_t>(D->target_vocab_size_) * D->selector_rank_ * sizeof(__nv_bfloat16);
      const TensorInfo* pti = D->archive_.find(spfx + "predecessor_codebook");
      const TensorInfo* sti = D->archive_.find(spfx + "successor_codebook");
      if (ok && (!pti || !sti || pti->dtype != "BF16" || sti->dtype != "BF16" ||
                 pti->nbytes != cb_bytes || sti->nbytes != cb_bytes ||
                 !D->archive_.data_ptr(*pti) || !D->archive_.data_ptr(*sti))) {
        set_err(err_buf, err_cap, "DFlash2: missing/bad candidate_selector codebooks");
        ok = false;
      } else if (ok) {
        D->pred_cb_mmap_ = reinterpret_cast<const __nv_bfloat16*>(D->archive_.data_ptr(*pti));
        D->succ_cb_mmap_ = reinterpret_cast<const __nv_bfloat16*>(D->archive_.data_ptr(*sti));
#ifdef __linux__
        long pg = sysconf(_SC_PAGESIZE);
        if (pg > 0) {
          const bool prewarm =
              !(std::getenv("SMIDDY_PLE_PREWARM") && std::string(std::getenv("SMIDDY_PLE_PREWARM")) == "0");
          auto adv = [pg, cb_bytes, prewarm](const void* p) {
            uintptr_t a = reinterpret_cast<uintptr_t>(p);
            uintptr_t al = a & ~(static_cast<uintptr_t>(pg) - 1ULL);
            const size_t fl = (a - al) + cb_bytes;
            madvise(reinterpret_cast<void*>(al), fl, MADV_RANDOM);
            if (prewarm) {
#ifdef MADV_POPULATE_READ
              if (madvise(reinterpret_cast<void*>(al), fl, MADV_POPULATE_READ) != 0) {
                madvise(reinterpret_cast<void*>(al), fl, MADV_WILLNEED);
              }
#else
              madvise(reinterpret_cast<void*>(al), fl, MADV_WILLNEED);
#endif
            }
          };
          adv(D->pred_cb_mmap_);
          adv(D->succ_cb_mmap_);
        }
#endif
      }
    }

    // RoPE inv_freq
    int half_d = D->head_dim_ / 2;
    std::vector<float> hinv(half_d, 0.0f);
    for (int j = 0; j < half_d; ++j) {
      hinv[j] = 1.0f / std::pow(D->rope_theta_, (2.0f * j) / static_cast<float>(D->head_dim_));
    }
    if (ok && (cudaMalloc(&D->inv_freq_, size_t(half_d) * 4) != cudaSuccess ||
               cudaMemcpyAsync(D->inv_freq_, hinv.data(), size_t(half_d) * 4, cudaMemcpyHostToDevice, stream) != cudaSuccess)) {
      set_err(err_buf, err_cap, "DFlashDrafter: OOM allocating inv_freq");
      ok = false;
    }
    avram += uint64_t(half_d) * 4ULL;

    D->layers_.resize(num_layers);
    D->all_sliding_ = (D->sliding_window_ > 0);
    D->all_block_causal_ = true;
    const int q_dim = D->num_heads_ * D->head_dim_;
    const int kv_dim = D->num_kv_heads_ * D->head_dim_;
    const int H = D->hidden_size_;
    const int F = D->ffn_size_;
    const int head_d = D->head_dim_;

    for (int li = 0; li < num_layers && ok; ++li) {
      auto& L = D->layers_[li];
      std::string lp = "layers." + std::to_string(li);
      if (D->archive_.find(lp + ".input_layernorm.weight") == nullptr) {
        lp = "model." + lp;
      }
      L.is_sliding = (D->sliding_window_ > 0) &&
                     (li < static_cast<int>(ltypes.size())
                          ? (ltypes[li].find("sliding") != std::string::npos)
                          : false);
      if (!L.is_sliding) D->all_sliding_ = false;
      L.window_size = L.is_sliding ? D->sliding_window_ : 0;
      L.block_causal = cfg_is_causal && !(L.is_sliding && D->sliding_window_non_causal_);
      if (!L.block_causal) D->all_block_causal_ = false;
      L.ring_mode = L.is_sliding && (D->sliding_window_ < max_ctx);
      L.cache_cap = L.ring_mode ? D->sliding_window_ : max_ctx;

      L.input_ln = load_bf16_tensor(D->archive_, lp + ".input_layernorm.weight", H, stream, err_buf, err_cap);
      L.post_attn_ln = load_bf16_tensor(D->archive_, lp + ".post_attention_layernorm.weight", H, stream, err_buf, err_cap);
      L.q_norm = load_bf16_tensor(D->archive_, lp + ".self_attn.q_norm.weight", head_d, stream, err_buf, err_cap);
      L.k_norm = load_bf16_tensor(D->archive_, lp + ".self_attn.k_norm.weight", head_d, stream, err_buf, err_cap);
      if (!L.input_ln || !L.post_attn_ln || !L.q_norm || !L.k_norm) ok = false;
      avram += 2ULL * (H + head_d) * sizeof(__nv_bfloat16);

      ok = ok && load_asst_proj(D->archive_, lp + ".self_attn.q_proj.weight", q_dim, H, D->quant_mode_, stream, L.q_proj, &avram, err_buf, err_cap);
      if (ok && !load_asst_fused_proj(D->archive_, lp + ".self_attn.k_proj.weight", lp + ".self_attn.v_proj.weight",
                                      kv_dim, kv_dim, H, D->quant_mode_, stream, L.kv_proj, &avram, err_buf, err_cap)) {
        L.kv_proj.free_all();
        if (err_buf && err_cap) err_buf[0] = '\0';
        ok = ok && load_asst_proj(D->archive_, lp + ".self_attn.k_proj.weight", kv_dim, H, D->quant_mode_, stream, L.k_proj, &avram, err_buf, err_cap);
        ok = ok && load_asst_proj(D->archive_, lp + ".self_attn.v_proj.weight", kv_dim, H, D->quant_mode_, stream, L.v_proj, &avram, err_buf, err_cap);
      }
      ok = ok && load_asst_proj(D->archive_, lp + ".self_attn.o_proj.weight", H, q_dim, D->quant_mode_, stream, L.o_proj, &avram, err_buf, err_cap);
      ok = ok && load_asst_fused_proj(D->archive_, lp + ".mlp.gate_proj.weight", lp + ".mlp.up_proj.weight",
                                      F, F, H, D->quant_mode_, stream, L.gate_up_proj, &avram, err_buf, err_cap);
      ok = ok && load_asst_proj(D->archive_, lp + ".mlp.down_proj.weight", H, F, D->quant_mode_, stream, L.down_proj, &avram, err_buf, err_cap);
      if (ok && D->conv_kernel_size_ == 2) {
        const int conv_out = 4 * (H / D->conv_group_size_);
        L.attn_conv_base = load_bf16_tensor(D->archive_, lp + ".attention_conv.base_kernel", 4ULL * H, stream, err_buf, err_cap);
        L.mlp_conv_base = load_bf16_tensor(D->archive_, lp + ".mlp_conv.base_kernel", 4ULL * H, stream, err_buf, err_cap);
        avram += 8ULL * H * sizeof(__nv_bfloat16);
        if (!L.attn_conv_base || !L.mlp_conv_base) ok = false;
        ok = ok && load_asst_proj(D->archive_, lp + ".attention_conv.kernel_projection.weight",
                                  conv_out, H, D->quant_mode_, stream, L.attn_conv_proj, &avram, err_buf, err_cap);
        ok = ok && load_asst_proj(D->archive_, lp + ".mlp_conv.kernel_projection.weight",
                                  conv_out, H, D->quant_mode_, stream, L.mlp_conv_proj, &avram, err_buf, err_cap);
        if (ok) L.has_conv = true;
      }

      static const bool dflash_kv_i8 =
          !(std::getenv("SMIDDY_DFLASH_KV_I8") && std::string(std::getenv("SMIDDY_DFLASH_KV_I8")) == "0");
      L.use_i8_kv = dflash_kv_i8 && !L.ring_mode;
      if (L.use_i8_kv) {
        size_t kv_i8_bytes = static_cast<size_t>(L.cache_cap) * kv_dim * sizeof(int8_t);
        size_t sc_bytes = static_cast<size_t>(L.cache_cap) * D->num_kv_heads_ * sizeof(float);
        if (ok && (cudaMalloc(&L.k_cache_i8, kv_i8_bytes) != cudaSuccess ||
                   cudaMalloc(&L.v_cache_i8, kv_i8_bytes) != cudaSuccess ||
                   cudaMalloc(&L.k_scale, sc_bytes) != cudaSuccess ||
                   cudaMalloc(&L.v_scale, sc_bytes) != cudaSuccess)) {
          set_err(err_buf, err_cap, "DFlashDrafter: OOM allocating INT8 KV cache");
          ok = false;
        }
        avram += 2ULL * (kv_i8_bytes + sc_bytes);
      } else {
        size_t kv_bytes = static_cast<size_t>(L.cache_cap) * kv_dim * sizeof(__nv_bfloat16);
        if (ok && (cudaMalloc(&L.k_cache, kv_bytes) != cudaSuccess ||
                   cudaMalloc(&L.v_cache, kv_bytes) != cudaSuccess)) {
          set_err(err_buf, err_cap, "DFlashDrafter: OOM allocating KV cache");
          ok = false;
        }
        avram += 2ULL * kv_bytes;
      }
    }

    auto ab = [&](__nv_bfloat16*& p, size_t n) -> bool {
      avram += n * 2ULL;
      return cudaMalloc(&p, n * 2ULL) == cudaSuccess;
    };
    const size_t blk = static_cast<size_t>(D->block_size_);
    const bool need_conv_buf = (D->conv_kernel_size_ == 2);
    const size_t conv_out = need_conv_buf ? static_cast<size_t>(4 * (H / D->conv_group_size_)) : 0;
    if (ok &&
        ab(D->tap_concat_, static_cast<size_t>(chunk_m) * fc_in) &&
        ab(D->fc_out_, static_cast<size_t>(kIngestMaxBatch) * H) &&
        ab(D->k_ctx_tmp_, static_cast<size_t>(kIngestMaxBatch) * kv_dim) &&
        ab(D->v_ctx_tmp_, static_cast<size_t>(kIngestMaxBatch) * kv_dim) &&
        ab(D->kv_tmp_, static_cast<size_t>(std::max<size_t>(kIngestMaxBatch, blk)) * 2ULL * kv_dim) &&
        ab(D->x_, blk * H) && ab(D->h_, blk * H) &&
        ab(D->o_out_, blk * H) && ab(D->mlp_out_, blk * H) &&
        (!need_conv_buf || (ab(D->conv_tmp_, blk * H) && ab(D->conv_coeff_, blk * conv_out))) &&
        ab(D->q_, blk * q_dim) && ab(D->q_rope_, blk * q_dim) && ab(D->attn_out_, blk * q_dim) &&
        ab(D->k_noise_, blk * kv_dim) && ab(D->k_noise_rope_, blk * kv_dim) && ab(D->v_noise_, blk * kv_dim) &&
        ab(D->gate_up_, blk * 2ULL * F) && ab(D->mid_, blk * F) &&
        ab(D->logits_, blk * D->lm_vocab_size_) &&
        (!D->has_selector_ ||
         (ab(D->sel_h_proj_, blk * static_cast<size_t>(D->selector_rank_)) &&
          cudaMalloc(&D->d_topk_vals_, blk * static_cast<size_t>(D->selector_top_k_) * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&D->d_topk_ids_, blk * static_cast<size_t>(D->selector_top_k_) * sizeof(int32_t)) == cudaSuccess &&
          cudaMallocHost(&D->h_topk_vals_pin_, blk * static_cast<size_t>(D->selector_top_k_) * sizeof(float)) == cudaSuccess &&
          cudaMallocHost(&D->h_topk_ids_pin_, blk * static_cast<size_t>(D->selector_top_k_) * sizeof(int32_t)) == cudaSuccess &&
          cudaMallocHost(&D->h_sel_h_proj_pin_, blk * static_cast<size_t>(D->selector_rank_) * sizeof(__nv_bfloat16)) == cudaSuccess)) &&
        cudaMalloc(&D->d_argmax_batch_, blk * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&D->d_kv_len_, sizeof(int32_t)) == cudaSuccess &&
        cudaMallocHost(&D->h_kv_len_pin_, sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&D->d_ingest_pos_, sizeof(int32_t)) == cudaSuccess &&
        cudaMallocHost(&D->h_ingest_pos_pin_, sizeof(int32_t)) == cudaSuccess &&
        cudaMallocHost(&D->h_embed_pin_, blk * H * sizeof(__nv_bfloat16)) == cudaSuccess) {
      if (D->use_w4a4_) {
        const size_t cap_k = static_cast<size_t>(std::max<int>(fc_in, std::max<int>(H, F)));
        const size_t cap_m = static_cast<size_t>(std::max<int>(kIngestMaxBatch, D->block_size_));
        const size_t cap_elems = cap_m * cap_k;
        const size_t fp4_b = (cap_elems + 1) / 2;
        const size_t sc_b = (cap_elems + 15) / 16;
        if (cudaMalloc(&D->w4a4_a_fp4_, fp4_b) == cudaSuccess &&
            cudaMalloc(&D->w4a4_a_sc_, sc_b) == cudaSuccess) {
          D->w4a4_a_cap_elems_ = cap_elems;
          avram += fp4_b + sc_b;
        } else {
          cudaGetLastError();
          if (D->w4a4_a_fp4_) { cudaFree(D->w4a4_a_fp4_); D->w4a4_a_fp4_ = nullptr; }
          if (D->w4a4_a_sc_) { cudaFree(D->w4a4_a_sc_); D->w4a4_a_sc_ = nullptr; }
          D->w4a4_a_cap_elems_ = 0;
          D->use_w4a4_ = false;
        }
      }
      cuda::init_generic_sdpa_scratch(D->block_size_, D->num_heads_, D->head_dim_, stream);
      D->vram_bytes_ = avram;
      D->enabled_ = true;
      *resident_bytes += avram;
      {
        std::vector<std::pair<const void*, size_t>> keep_ranges;
        if (D->h_embed_mmap_) {
          keep_ranges.emplace_back(D->h_embed_mmap_, static_cast<size_t>(D->target_vocab_size_) * D->hidden_size_ * 2ULL);
        }
        if (D->pred_cb_mmap_) {
          keep_ranges.emplace_back(D->pred_cb_mmap_, static_cast<size_t>(D->target_vocab_size_) * D->selector_rank_ * 2ULL);
        }
        if (D->succ_cb_mmap_) {
          keep_ranges.emplace_back(D->succ_cb_mmap_, static_cast<size_t>(D->target_vocab_size_) * D->selector_rank_ * 2ULL);
        }
        D->archive_.advise_dontneed(keep_ranges);
      }
      if (err_buf && err_cap) err_buf[0] = '\0';
      int dev = 0;
      cudaGetDevice(&dev);
      cuda::init_generic_smalln_scratch(dev, stream);
      return D;
    }
    std::fprintf(stderr, "[smiddy] warn: failed loading DFlash drafter %s: %s\n",
                 asst_dir.c_str(), (err_buf && err_buf[0]) ? err_buf : "OOM");
    if (err_buf && err_cap) err_buf[0] = '\0';
    cudaGetLastError();
    return nullptr;
  }

 private:
  cudaError_t run_dflash_proj(
      const AsstProj& p, const __nv_bfloat16* in, __nv_bfloat16* out, int M, cudaStream_t st,
      bool input_is_quantized = false) const {
    if (use_w4a4_ && p.is_nvfp4 && p.nvfp4.is_w4a4 &&
        w4a4_a_fp4_ != nullptr && w4a4_a_sc_ != nullptr &&
        static_cast<size_t>(M) * p.K <= w4a4_a_cap_elems_ &&
        (p.K % 64) == 0 && (p.N % 64) == 0) {
      cudaError_t ce = input_is_quantized
          ? cudaSuccess
          : cuda::quant_bf16_to_nvfp4(in, nullptr, w4a4_a_fp4_, w4a4_a_sc_, M, p.K, st);
      if (ce != cudaSuccess) return ce;
      if (M >= 1 && M <= 16 && p.N <= 512 && p.K >= 2048) {
        ce = cuda::generic_marlin_w4a4_smalln_splitk_bf16(
            w4a4_a_fp4_, w4a4_a_sc_,
            reinterpret_cast<const uint4*>(p.nvfp4.b),
            reinterpret_cast<const uint4*>(p.nvfp4.s),
            p.nvfp4.w_pts, out, M, p.N, p.K, st, p.nvfp4.s_base);
        if (ce != cudaErrorNotSupported) return ce;
      }
      if (M >= 1 && M <= 16 && p.K <= 512 && p.N >= 2048) {
        ce = cuda::generic_marlin_w4a4_decode_nosplit_bf16(
            w4a4_a_fp4_, w4a4_a_sc_,
            reinterpret_cast<const uint4*>(p.nvfp4.b),
            reinterpret_cast<const uint4*>(p.nvfp4.s),
            p.nvfp4.w_pts, out, M, p.N, p.K, st, p.nvfp4.s_base);
        if (ce != cudaErrorNotSupported) return ce;
      }
      if ((p.N % 128) == 0) {
        return cuda::marlin_w4a4_linear(
            w4a4_a_fp4_, w4a4_a_sc_, nullptr,
            reinterpret_cast<const uint4*>(p.nvfp4.b),
            reinterpret_cast<const uint4*>(p.nvfp4.s),
            p.nvfp4.w_pts, false, out, M, p.N, p.K, st, p.nvfp4.s_base);
      }
    }
    return run_asst_proj(p, in, out, M, st);
  }

  cudaError_t run_draft_body_gpu(
      TargetDraftContext& tctx,
      int blk,
      int n_pred,
      int kv_len,
      const int32_t* d_kv_len_opt) {
    const auto stream = tctx.stream;
    const int H = hidden_size_;
    const int Hq = num_heads_;
    const int Hkv = num_kv_heads_;
    const int D = head_dim_;
    const int F = ffn_size_;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
    cudaError_t ce = cudaSuccess;
    if (blk > 1 && mask_emb_ready_ && d_mask_emb_ != nullptr) {
      ce = cudaMemcpyAsync(
          x_ + H, d_mask_emb_ + H,
          static_cast<size_t>(blk - 1) * H * sizeof(__nv_bfloat16),
          cudaMemcpyDeviceToDevice, stream);
    }
    for (size_t li = 0; li < layers_.size() && ce == cudaSuccess; ++li) {
      const auto& L = layers_[li];
      const bool prev_fused_ln = (li > 0 && layers_[li - 1].has_conv);
      if (!prev_fused_ln) {
        ce = cuda::generic_rmsnorm_bf16(x_, L.input_ln, nullptr, h_, blk, H, norm_eps_, stream);
      }
      const __nv_bfloat16* attn_in = h_;
      if (ce == cudaSuccess && L.has_conv) {
        ce = run_dflash_proj(L.attn_conv_proj, h_, conv_coeff_, blk, stream);
        if (ce == cudaSuccess) {
          ce = cuda::generic_dflash_grouped_conv_apply_bf16(
              h_, L.attn_conv_base, conv_coeff_, /*side=*/0, conv_tmp_,
              blk, H, conv_group_size_, stream);
        }
        attn_in = conv_tmp_;
      }
      bool did_dual_qkv = false;
      if (ce == cudaSuccess && use_w4a4_ && blk <= 16 && L.kv_proj.N > 0 &&
          L.q_proj.is_nvfp4 && L.q_proj.nvfp4.is_w4a4 &&
          L.kv_proj.is_nvfp4 && L.kv_proj.nvfp4.is_w4a4 &&
          w4a4_a_fp4_ != nullptr && w4a4_a_sc_ != nullptr &&
          static_cast<size_t>(blk) * H <= w4a4_a_cap_elems_ &&
          (H % 64) == 0 && (L.q_proj.N % 64) == 0 && (L.kv_proj.N % 64) == 0) {
        ce = cuda::quant_bf16_to_nvfp4(attn_in, nullptr, w4a4_a_fp4_, w4a4_a_sc_, blk, H, stream);
        if (ce == cudaSuccess) {
          cudaError_t de = cuda::generic_marlin_w4a4_decode_dual_bf16(
              w4a4_a_fp4_, w4a4_a_sc_,
              reinterpret_cast<const uint4*>(L.q_proj.nvfp4.b),
              reinterpret_cast<const uint4*>(L.q_proj.nvfp4.s),
              L.q_proj.nvfp4.w_pts, q_, L.q_proj.N, L.q_proj.nvfp4.s_base,
              reinterpret_cast<const uint4*>(L.kv_proj.nvfp4.b),
              reinterpret_cast<const uint4*>(L.kv_proj.nvfp4.s),
              L.kv_proj.nvfp4.w_pts, kv_tmp_, L.kv_proj.N, L.kv_proj.nvfp4.s_base,
              blk, H, stream);
          if (de == cudaSuccess) {
            did_dual_qkv = true;
            ce = cuda::generic_dflash_qkv_norm_rope_bf16(
                q_, kv_tmp_, L.q_norm, L.k_norm, inv_freq_,
                q_rope_, k_noise_rope_, v_noise_,
                blk, Hq, Hkv, D, kv_len, norm_eps_, stream, d_kv_len_opt);
          } else if (de != cudaErrorNotSupported) {
            ce = de;
          }
        }
      }
      if (!did_dual_qkv) {
        if (ce == cudaSuccess) ce = run_dflash_proj(L.q_proj, attn_in, q_, blk, stream);
        if (ce == cudaSuccess) {
          if (L.kv_proj.N > 0) {
            ce = run_dflash_proj(L.kv_proj, attn_in, kv_tmp_, blk, stream);
            if (ce == cudaSuccess) {
              ce = cuda::generic_dflash_qkv_norm_rope_bf16(
                  q_, kv_tmp_, L.q_norm, L.k_norm, inv_freq_,
                  q_rope_, k_noise_rope_, v_noise_,
                  blk, Hq, Hkv, D, kv_len, norm_eps_, stream, d_kv_len_opt);
            }
          } else {
            ce = run_dflash_proj(L.k_proj, attn_in, k_noise_, blk, stream);
            if (ce == cudaSuccess) ce = run_dflash_proj(L.v_proj, attn_in, v_noise_, blk, stream);
            if (ce == cudaSuccess) {
              ce = cuda::generic_q_norm_rope_bf16(
                  q_, L.q_norm, inv_freq_, q_rope_, blk, Hq, D, kv_len, norm_eps_, stream, d_kv_len_opt);
            }
            if (ce == cudaSuccess) {
              ce = cuda::generic_q_norm_rope_bf16(
                  k_noise_, L.k_norm, inv_freq_, k_noise_rope_, blk, Hkv, D, kv_len, norm_eps_, stream, d_kv_len_opt);
            }
          }
        }
      }
      if (ce == cudaSuccess) {
        if (L.use_i8_kv) {
          ce = cuda::generic_dflash_sdpa_i8(
              q_rope_, L.k_cache_i8, L.v_cache_i8, L.k_scale, L.v_scale, k_noise_rope_, v_noise_, attn_out_,
              blk, Hq, Hkv, D, kv_len, L.cache_cap, L.window_size, L.ring_mode, L.block_causal, attn_scale, stream, d_kv_len_opt);
        } else {
          ce = cuda::generic_dflash_sdpa_bf16(
              q_rope_, L.k_cache, L.v_cache, k_noise_rope_, v_noise_, attn_out_,
              blk, Hq, Hkv, D, kv_len, L.cache_cap, L.window_size, L.ring_mode, L.block_causal, attn_scale, stream, d_kv_len_opt);
        }
      }
      if (ce == cudaSuccess) ce = run_dflash_proj(L.o_proj, attn_out_, o_out_, blk, stream);
      if (ce == cudaSuccess && L.has_conv) {
        ce = cuda::generic_dflash_conv_res_norm_bf16(
            o_out_, L.attn_conv_base, conv_coeff_, x_, L.post_attn_ln, h_,
            blk, H, conv_group_size_, norm_eps_, stream);
      } else if (ce == cudaSuccess) {
        ce = cuda::generic_residual_add_scale_bf16(x_, o_out_, x_, int64_t(blk) * H, 1.0f, nullptr, stream);
        if (ce == cudaSuccess) {
          ce = cuda::generic_rmsnorm_bf16(x_, L.post_attn_ln, nullptr, h_, blk, H, norm_eps_, stream);
        }
      }
      const __nv_bfloat16* mlp_in = h_;
      if (ce == cudaSuccess && L.has_conv) {
        ce = run_dflash_proj(L.mlp_conv_proj, h_, conv_coeff_, blk, stream);
        if (ce == cudaSuccess) {
          ce = cuda::generic_dflash_grouped_conv_apply_bf16(
              h_, L.mlp_conv_base, conv_coeff_, /*side=*/0, conv_tmp_,
              blk, H, conv_group_size_, stream);
        }
        mlp_in = conv_tmp_;
      }
      if (ce == cudaSuccess) ce = run_dflash_proj(L.gate_up_proj, mlp_in, gate_up_, blk, stream);
      const bool fuse_dflash_swiglu_q =
          use_w4a4_ && L.down_proj.is_nvfp4 && L.down_proj.nvfp4.is_w4a4 &&
          w4a4_a_fp4_ != nullptr && w4a4_a_sc_ != nullptr &&
          static_cast<size_t>(blk) * F <= w4a4_a_cap_elems_ &&
          (F % 64) == 0 && (L.down_proj.N % 128) == 0;
      if (ce == cudaSuccess) {
        if (fuse_dflash_swiglu_q) {
          ce = cuda::generic_swiglu_concat_to_nvfp4(gate_up_, w4a4_a_fp4_, w4a4_a_sc_, blk, F, stream);
          if (ce == cudaSuccess) ce = run_dflash_proj(L.down_proj, mid_, mlp_out_, blk, stream, /*input_is_quantized=*/true);
        } else {
          ce = cuda::generic_swiglu_concat_bf16(gate_up_, mid_, blk, F, stream);
          if (ce == cudaSuccess) ce = run_dflash_proj(L.down_proj, mid_, mlp_out_, blk, stream);
        }
      }
      if (ce == cudaSuccess && L.has_conv) {
        const __nv_bfloat16* next_ln = (li + 1 < layers_.size()) ? layers_[li + 1].input_ln : nullptr;
        ce = cuda::generic_dflash_conv_res_norm_bf16(
            mlp_out_, L.mlp_conv_base, conv_coeff_, x_, next_ln, next_ln ? h_ : nullptr,
            blk, H, conv_group_size_, norm_eps_, stream);
      } else if (ce == cudaSuccess) {
        ce = cuda::generic_residual_add_scale_bf16(x_, mlp_out_, x_, int64_t(blk) * H, 1.0f, nullptr, stream);
      }
    }
    const int slot_start = sample_from_anchor_ ? 0 : 1;
    if (ce == cudaSuccess) {
      ce = cuda::generic_rmsnorm_bf16(
          x_ + static_cast<size_t>(slot_start) * H, norm_, nullptr, h_, n_pred, H, norm_eps_, stream);
    }
    if (ce == cudaSuccess) {
      ce = use_target_lm_head_
          ? tctx.run_target_lm_head(h_, logits_, n_pred)
          : run_asst_proj(lm_head_, h_, logits_, n_pred, stream);
    }
    if (has_selector_) {
      const int K = selector_top_k_;
      const int R = selector_rank_;
      if (ce == cudaSuccess) {
        ce = cuda::generic_topk_rows_bf16(
            logits_, n_pred, lm_vocab_size_, K,
            d_topk_vals_, d_topk_ids_, output_multiplier_, stream);
      }
      if (ce == cudaSuccess) {
        ce = run_asst_proj(sel_hidden_proj_, h_, sel_h_proj_, n_pred, stream);
      }
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(h_topk_vals_pin_, d_topk_vals_,
                             static_cast<size_t>(n_pred) * K * sizeof(float),
                             cudaMemcpyDeviceToHost, stream);
      }
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(h_topk_ids_pin_, d_topk_ids_,
                             static_cast<size_t>(n_pred) * K * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, stream);
      }
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(h_sel_h_proj_pin_, sel_h_proj_,
                             static_cast<size_t>(n_pred) * R * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost, stream);
      }
    } else {
      ce = cuda::generic_argmax_rows_bf16(
          logits_, n_pred, lm_vocab_size_, d_argmax_batch_, stream);
    }
    return ce;
  }

  cudaError_t ingest_context_taps_body(
      int row_offset, int b, int start_pos, const int32_t* d_pos_opt, cudaStream_t stream) {
    const int H = hidden_size_;
    const int Hkv = num_kv_heads_;
    const int D = head_dim_;
    const int fc_in = n_taps_ * target_hidden_size_;
    const __nv_bfloat16* src = tap_concat_ + static_cast<size_t>(row_offset) * fc_in;
    cudaError_t ce = run_dflash_proj(fc_, src, fc_out_, b, stream);
    if (ce == cudaSuccess) {
      ce = cuda::generic_rmsnorm_bf16(fc_out_, hidden_norm_, nullptr, fc_out_, b, H, norm_eps_, stream);
    }
    for (size_t li = 0; li < layers_.size() && ce == cudaSuccess; ++li) {
      const auto& L = layers_[li];
      if (L.kv_proj.N > 0) {
        ce = run_dflash_proj(L.kv_proj, fc_out_, kv_tmp_, b, stream);
        if (ce == cudaSuccess) {
          ce = cuda::generic_split_2d_bf16(kv_tmp_, k_ctx_tmp_, v_ctx_tmp_, b, Hkv * D, Hkv * D, stream);
        }
      } else {
        ce = run_dflash_proj(L.k_proj, fc_out_, k_ctx_tmp_, b, stream);
        if (ce == cudaSuccess) ce = run_dflash_proj(L.v_proj, fc_out_, v_ctx_tmp_, b, stream);
      }
      if (ce == cudaSuccess) {
        if (L.use_i8_kv) {
          ce = cuda::generic_kv_norm_rope_write_i8(
              k_ctx_tmp_, v_ctx_tmp_, L.k_norm, inv_freq_,
              L.k_cache_i8, L.v_cache_i8, L.k_scale, L.v_scale, b, Hkv, D, start_pos,
              L.cache_cap, L.ring_mode, norm_eps_, stream, d_pos_opt);
        } else {
          ce = cuda::generic_kv_norm_rope_write_bf16(
              k_ctx_tmp_, v_ctx_tmp_, L.k_norm, inv_freq_,
              L.k_cache, L.v_cache, b, Hkv, D, start_pos,
              L.cache_cap, L.ring_mode, norm_eps_, stream, d_pos_opt);
        }
      }
    }
    return ce;
  }

  cudaError_t ingest_context_taps(int row_offset, int n_rows, int start_pos, cudaStream_t stream) {
    if (n_rows <= 0) return cudaSuccess;
    cudaError_t ce = cudaSuccess;
    for (int r = 0; r < n_rows && ce == cudaSuccess; r += kIngestMaxBatch) {
      const int b = std::min(kIngestMaxBatch, n_rows - r);
      ce = ingest_context_taps_body(row_offset + r, b, start_pos + r, nullptr, stream);
    }
    ctx_len_ = start_pos + n_rows;
    cached_len_ = ctx_len_;
    if (ctx_len_ > cached_dirty_len_) cached_dirty_len_ = ctx_len_;
    return ce;
  }

  void free_all() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    for (int i = 0; i < 17; ++i) {
      if (draft_graph_[i]) { cudaGraphExecDestroy(draft_graph_[i]); draft_graph_[i] = nullptr; }
      draft_graph_blk_[i] = 0;
    }
    for (int i = 0; i < 17; ++i) {
      if (ingest_graph_[i]) { cudaGraphExecDestroy(ingest_graph_[i]); ingest_graph_[i] = nullptr; }
      ingest_warmed_up_[i] = false;
    }
    f(d_ingest_pos_);
    if (h_ingest_pos_pin_) { cudaFreeHost(h_ingest_pos_pin_); h_ingest_pos_pin_ = nullptr; }
    f(d_kv_len_);
    if (h_kv_len_pin_) { cudaFreeHost(h_kv_len_pin_); h_kv_len_pin_ = nullptr; }
    f(d_mask_emb_);
    mask_emb_ready_ = false;
    f(w4a4_a_fp4_);
    f(w4a4_a_sc_);
    w4a4_a_cap_elems_ = 0;
    fc_.free_all();
    lm_head_.free_all();
    sel_hidden_proj_.free_all();
    f(hidden_norm_);
    f(norm_);
    f(inv_freq_);
    for (auto& L : layers_) L.free_all();
    layers_.clear();
    f(tap_concat_); f(fc_out_); f(k_ctx_tmp_); f(v_ctx_tmp_); f(kv_tmp_);
    f(x_); f(h_); f(o_out_); f(mlp_out_); f(conv_tmp_); f(conv_coeff_);
    f(q_); f(q_rope_); f(attn_out_);
    f(k_noise_); f(k_noise_rope_); f(v_noise_);
    f(gate_up_); f(mid_); f(logits_); f(d_argmax_batch_);
    f(sel_h_proj_); f(d_topk_vals_); f(d_topk_ids_);
    if (h_embed_pin_) { cudaFreeHost(h_embed_pin_); h_embed_pin_ = nullptr; }
    if (h_topk_vals_pin_) { cudaFreeHost(h_topk_vals_pin_); h_topk_vals_pin_ = nullptr; }
    if (h_topk_ids_pin_) { cudaFreeHost(h_topk_ids_pin_); h_topk_ids_pin_ = nullptr; }
    if (h_sel_h_proj_pin_) { cudaFreeHost(h_sel_h_proj_pin_); h_sel_h_proj_pin_ = nullptr; }
    pred_cb_mmap_ = nullptr;
    succ_cb_mmap_ = nullptr;
    snap_k_.clear();
    snap_v_.clear();
    snap_pos_ = 0;
    cached_len_ = 0;
    cached_dirty_len_ = 0;
    archive_.close();
    enabled_ = false;
  }

  static constexpr int kIngestMaxBatch = 256;
  bool enabled_ = false;
  bool is_dflash2_ = false;
  int quant_mode_ = 2;
  bool use_draft_graph_ = true;
  bool use_ingest_graph_ = true;
  bool draft_warmed_up_ = false;
  int draft_graph_blk_[17] = {};
  cudaGraphExec_t draft_graph_[17] = {};
  cudaGraphExec_t ingest_graph_[17] = {};
  bool ingest_warmed_up_[17] = {};
  int32_t* d_ingest_pos_ = nullptr;
  int32_t* h_ingest_pos_pin_ = nullptr;
  int32_t* d_kv_len_ = nullptr;
  int32_t* h_kv_len_pin_ = nullptr;
  __nv_bfloat16* d_mask_emb_ = nullptr;
  bool mask_emb_ready_ = false;
  bool use_w4a4_ = false;
  uint8_t* w4a4_a_fp4_ = nullptr;
  uint8_t* w4a4_a_sc_ = nullptr;
  size_t w4a4_a_cap_elems_ = 0;
  bool use_draft_vocab_ = false;
  bool use_target_lm_head_ = false;
  bool has_selector_ = false;
  bool sliding_window_non_causal_ = false;
  bool sample_from_anchor_ = false;
  bool all_sliding_ = false;
  bool all_block_causal_ = true;
  bool in_prefill_ = false;

  int block_size_ = 8;
  int draft_k_ = 7;
  int n_taps_ = 0;
  int chunk_m_ = 256;
  int target_hidden_size_ = 0;
  int hidden_size_ = 0;
  int ffn_size_ = 0;
  int num_heads_ = 0;
  int num_kv_heads_ = 0;
  int head_dim_ = 128;
  int conv_kernel_size_ = 0;
  int conv_group_size_ = 16;
  int selector_rank_ = 0;
  int selector_top_k_ = 0;
  float output_multiplier_ = 1.0f;
  int sliding_window_ = 0;
  int target_vocab_size_ = 0;
  int draft_vocab_size_ = 0;
  int lm_vocab_size_ = 0;
  int32_t mask_token_id_ = -1;
  float norm_eps_ = 1e-6f;
  float rope_theta_ = 1000000.0f;
  int ctx_len_ = 0;
  int cached_len_ = 0;
  int cached_dirty_len_ = 0;
  int snap_pos_ = 0;
  std::vector<std::vector<uint8_t>> snap_k_;
  std::vector<std::vector<uint8_t>> snap_v_;
  int prefill_capture_start_ = 0;
  uint64_t vram_bytes_ = 0;

  std::vector<int> tap_id_to_slot_;
  std::vector<int64_t> d2t_host_;

  WeightArchive archive_;
  const __nv_bfloat16* h_embed_mmap_ = nullptr;
  const __nv_bfloat16* pred_cb_mmap_ = nullptr;
  const __nv_bfloat16* succ_cb_mmap_ = nullptr;
  __nv_bfloat16* h_embed_pin_ = nullptr;
  float* h_topk_vals_pin_ = nullptr;
  int32_t* h_topk_ids_pin_ = nullptr;
  __nv_bfloat16* h_sel_h_proj_pin_ = nullptr;
  AsstProj fc_;
  AsstProj lm_head_;
  AsstProj sel_hidden_proj_;
  __nv_bfloat16* hidden_norm_ = nullptr;
  __nv_bfloat16* norm_ = nullptr;
  float* inv_freq_ = nullptr;
  std::vector<DFlashLayer> layers_;

  __nv_bfloat16* tap_concat_ = nullptr;
  __nv_bfloat16* fc_out_ = nullptr;
  __nv_bfloat16* k_ctx_tmp_ = nullptr;
  __nv_bfloat16* v_ctx_tmp_ = nullptr;
  __nv_bfloat16* kv_tmp_ = nullptr;
  __nv_bfloat16* x_ = nullptr;
  __nv_bfloat16* h_ = nullptr;
  __nv_bfloat16* o_out_ = nullptr;
  __nv_bfloat16* mlp_out_ = nullptr;
  __nv_bfloat16* conv_tmp_ = nullptr;
  __nv_bfloat16* conv_coeff_ = nullptr;
  __nv_bfloat16* q_ = nullptr;
  __nv_bfloat16* q_rope_ = nullptr;
  __nv_bfloat16* attn_out_ = nullptr;
  __nv_bfloat16* k_noise_ = nullptr;
  __nv_bfloat16* k_noise_rope_ = nullptr;
  __nv_bfloat16* v_noise_ = nullptr;
  __nv_bfloat16* gate_up_ = nullptr;
  __nv_bfloat16* mid_ = nullptr;
  __nv_bfloat16* logits_ = nullptr;
  __nv_bfloat16* sel_h_proj_ = nullptr;
  float* d_topk_vals_ = nullptr;
  int32_t* d_topk_ids_ = nullptr;
  int32_t* d_argmax_batch_ = nullptr;
};

}  // namespace

std::unique_ptr<IDrafter> try_load_companion_drafter(
    const char* model_path,
    const ModelConfig& mc,
    const std::vector<CompiledLayer>& layers,
    int max_verify_m,
    int max_ctx,
    int chunk_m,
    cudaStream_t stream,
    uint64_t* resident_bytes,
    char* err_buf,
    size_t err_cap,
    int li_begin,
    int tp_size) {
  std::string asst_dir = find_companion_assistant_dir(model_path);
  if (asst_dir.empty()) return nullptr;
  WeightArchive ar;
  std::string aerr;
  if (!ar.open(asst_dir, &aerr) || !ar.has_config_json()) {
    return nullptr;
  }
  const std::string acfg = ar.config_json();
  std::string amt = j_get_str(acfg, "model_type", "");
  if (amt == "gemma4_assistant") {
    return Gemma4MtpDrafter::try_load(
        asst_dir, std::move(ar), acfg, mc, layers, max_verify_m, stream, resident_bytes, err_buf, err_cap, li_begin, tp_size);
  }
  std::string smt = j_get_str(acfg, "speculators_model_type", "");
  auto archs = j_get_str_list(acfg, "architectures");
  bool is_dflash = (smt == "dflash") ||
                   (std::find(archs.begin(), archs.end(), "DFlashDraftModel") != archs.end()) ||
                   (std::find(archs.begin(), archs.end(), "DFlash2DraftModel") != archs.end());
  if (is_dflash) {
    return DFlashDrafter::try_load(
        asst_dir, std::move(ar), acfg, mc, max_verify_m, max_ctx, chunk_m, stream, resident_bytes, err_buf, err_cap);
  }
  return nullptr;
}

}  // namespace smiddy::runtime
