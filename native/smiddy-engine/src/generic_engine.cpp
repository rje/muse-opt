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
#include <string>
#include <vector>

namespace smiddy {

namespace {

using cuda::MarlinMode;

void set_err(char* buf, size_t cap, const std::string& msg) {
  if (!buf || cap == 0) return;
  std::snprintf(buf, cap, "%s", msg.c_str());
}

struct MlpProj {
  bool is_nvfp4 = false;
  __nv_bfloat16* w_bf16 = nullptr;
  uint8_t* b = nullptr;
  uint8_t* s = nullptr;
  float* w_pts = nullptr;
  float* a_gs = nullptr;
  int N = 0;
  int K = 0;

  void free_all() {
    if (w_bf16) cudaFree(w_bf16);
    if (b) cudaFree(b);
    if (s) cudaFree(s);
    if (w_pts) cudaFree(w_pts);
    if (a_gs) cudaFree(a_gs);
    w_bf16 = nullptr;
    b = s = nullptr;
    w_pts = a_gs = nullptr;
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

  __nv_bfloat16* input_ln = nullptr;
  __nv_bfloat16* post_attn_ln = nullptr;
  __nv_bfloat16* pre_ffn_ln = nullptr;
  __nv_bfloat16* post_ffn_ln = nullptr;
  __nv_bfloat16* q_norm = nullptr;
  __nv_bfloat16* k_norm = nullptr;
  float* layer_scalar = nullptr;
  float* inv_freq = nullptr;

  __nv_bfloat16* q_proj = nullptr;
  __nv_bfloat16* k_proj = nullptr;
  __nv_bfloat16* v_proj = nullptr;
  __nv_bfloat16* o_proj = nullptr;

  MlpProj gate_proj;
  MlpProj up_proj;
  MlpProj down_proj;

  __nv_bfloat16* k_cache = nullptr;
  __nv_bfloat16* v_cache = nullptr;

  void free_all() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(input_ln); f(post_attn_ln); f(pre_ffn_ln); f(post_ffn_ln);
    f(q_norm); f(k_norm); f(layer_scalar); f(inv_freq);
    f(q_proj); f(k_proj); f(v_proj); f(o_proj);
    gate_proj.free_all();
    up_proj.free_all();
    down_proj.free_all();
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

float* load_scalar_f32(
    const WeightArchive& ar,
    const std::string& name,
    float default_val,
    cudaStream_t st,
    char* err_buf,
    size_t err_cap) {
  float v = default_val;
  if (const TensorInfo* ti = ar.find(name)) {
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
  }
  float* d = nullptr;
  if (cudaMalloc(&d, sizeof(float)) != cudaSuccess ||
      cudaMemcpyAsync(d, &v, sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
    if (d) cudaFree(d);
    set_err(err_buf, err_cap, "CUDA alloc/copy failed for scalar: " + name);
    return nullptr;
  }
  return d;
}

bool load_mlp_proj(
    const WeightArchive& ar,
    const std::string& prefix,
    int N,
    int K,
    cudaStream_t st,
    MlpProj& out,
    char* err_buf,
    size_t err_cap) {
  out.N = N;
  out.K = K;
  std::string err;
  if (ar.find(prefix + ".weight_scale_2") != nullptr) {
    out.is_nvfp4 = true;
    uint64_t q_bytes = static_cast<uint64_t>(N) * (K / 2);
    uint64_t s_bytes = static_cast<uint64_t>(N) * (K / 16);
    const uint8_t* qh = ar.require_tensor(prefix + ".weight", q_bytes, &err);
    const uint8_t* sh = ar.require_tensor(prefix + ".weight_scale", s_bytes, &err);
    const uint8_t* s2h = ar.require_tensor(prefix + ".weight_scale_2", 4, &err);
    if (!qh || !sh || !s2h) {
      set_err(err_buf, err_cap, "missing ModelOpt NVFP4 tensor for " + prefix + ": " + err);
      return false;
    }
    uint8_t *sq = nullptr, *ss = nullptr;
    if (cudaMalloc(&sq, q_bytes) != cudaSuccess ||
        cudaMalloc(&ss, s_bytes) != cudaSuccess ||
        cudaMalloc(&out.b, q_bytes) != cudaSuccess ||
        cudaMalloc(&out.s, s_bytes) != cudaSuccess ||
        cudaMalloc(&out.w_pts, 4) != cudaSuccess) {
      if (sq) cudaFree(sq);
      if (ss) cudaFree(ss);
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating NVFP4 MLP proj: " + prefix);
      return false;
    }
    cudaError_t ce = cudaMemcpyAsync(sq, qh, q_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, sh, s_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.w_pts, s2h, 4, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) {
      // Use W4A16 Marlin layout so generic_engine works identically on sm_86, sm_89, and sm_120a
      // with zero activation quantization loss on arbitrary Gemma 4 MLP widths.
      ce = cuda::marlin_repack_nvfp4(sq, ss, out.b, out.s, N, K, MarlinMode::W4A16, false, st);
    }
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
    cudaFree(sq);
    cudaFree(ss);
    if (ce != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, std::string("CUDA error repacking ") + prefix + ": " + cudaGetErrorString(ce));
      return false;
    }
    return true;
  }
  out.is_nvfp4 = false;
  out.w_bf16 = load_bf16_tensor(ar, prefix + ".weight", static_cast<size_t>(N) * K, st, err_buf, err_cap);
  return out.w_bf16 != nullptr;
}

}  // namespace

struct GenericEngine::Impl {
  WeightArchive archive;
  ModelConfig mc;
  SmiddyEngineConfig cfg{};
  cudaStream_t stream = nullptr;

  __nv_bfloat16* embed_tokens = nullptr;
  __nv_bfloat16* lm_head_bf16 = nullptr;  // null when tied with embed_tokens
  __nv_bfloat16* final_norm = nullptr;
  std::vector<LayerWeights> layers;

  // Scratch buffers sized for kChunkM
  static constexpr int kChunkM = 64;
  __nv_bfloat16* x = nullptr;
  __nv_bfloat16* h = nullptr;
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

  int max_q_dim = 0;
  int max_kv_dim = 0;

  ~Impl() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(embed_tokens);
    f(lm_head_bf16);
    f(final_norm);
    for (auto& L : layers) L.free_all();
    f(x); f(h); f(q_buf); f(q_rope); f(k_buf); f(v_buf);
    f(attn_out); f(o_out); f(gate_buf); f(up_buf); f(mid_buf); f(mlp_out);
    f(logits_bf16); f(logits_f32); f(d_toks); f(d_argmax);
    if (stream) cudaStreamDestroy(stream);
  }

  cudaError_t run_mlp_proj(const MlpProj& proj, const __nv_bfloat16* in, __nv_bfloat16* out, int M) {
    if (proj.is_nvfp4) {
      return cuda::marlin_w4a16_linear(
          in,
          reinterpret_cast<const uint4*>(proj.b),
          reinterpret_cast<const uint4*>(proj.s),
          proj.w_pts,
          false,
          out,
          M,
          proj.N,
          proj.K,
          stream,
          -1);
    }
    return cuda::generic_bf16_linear(in, proj.w_bf16, out, M, proj.N, proj.K, stream);
  }

  cudaError_t forward_chunk(const int32_t* host_toks, int M, int start_pos, bool need_logits) {
    cudaError_t ce = cudaMemcpyAsync(d_toks, host_toks, size_t(M) * 4, cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return ce;

    ce = cuda::generic_embed_bf16(embed_tokens, d_toks, x, M, mc.vocab_size, mc.hidden_size, mc.embed_scale, stream);
    if (ce != cudaSuccess) return ce;

    for (int li = 0; li < mc.num_layers; ++li) {
      const auto& L = layers[li];
      int q_dim = mc.num_heads * L.head_dim;
      int kv_dim = L.kv_heads * L.head_dim;
      float scale = (mc.attn_scale > 0.0f) ? mc.attn_scale : (1.0f / std::sqrt(static_cast<float>(L.head_dim)));

      ce = cuda::generic_rmsnorm_bf16(x, L.input_ln, nullptr, h, M, mc.hidden_size, mc.norm_eps, stream);
      if (ce == cudaSuccess) ce = cuda::generic_bf16_linear(h, L.q_proj, q_buf, M, q_dim, mc.hidden_size, stream);
      if (ce == cudaSuccess) ce = cuda::generic_bf16_linear(h, L.k_proj, k_buf, M, kv_dim, mc.hidden_size, stream);
      if (ce == cudaSuccess && !L.k_eq_v) ce = cuda::generic_bf16_linear(h, L.v_proj, v_buf, M, kv_dim, mc.hidden_size, stream);
      if (ce == cudaSuccess) {
        ce = cuda::generic_qk_norm_rope_kv_write(
            q_buf, k_buf, L.k_eq_v ? nullptr : v_buf,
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
      if (ce == cudaSuccess) ce = cuda::generic_bf16_linear(attn_out, L.o_proj, o_out, M, mc.hidden_size, q_dim, stream);
      if (ce == cudaSuccess) ce = cuda::generic_rmsnorm_bf16(o_out, L.post_attn_ln, nullptr, o_out, M, mc.hidden_size, mc.norm_eps, stream);
      if (ce == cudaSuccess) ce = cuda::generic_residual_add_scale_bf16(x, o_out, x, int64_t(M) * mc.hidden_size, 1.0f, nullptr, stream);

      if (ce == cudaSuccess) ce = cuda::generic_rmsnorm_bf16(x, L.pre_ffn_ln, nullptr, h, M, mc.hidden_size, mc.norm_eps, stream);
      if (ce == cudaSuccess) ce = run_mlp_proj(L.gate_proj, h, gate_buf, M);
      if (ce == cudaSuccess) ce = run_mlp_proj(L.up_proj, h, up_buf, M);
      if (ce == cudaSuccess) ce = cuda::generic_geglu_bf16(gate_buf, up_buf, mid_buf, M, mc.ffn_dim, stream);
      if (ce == cudaSuccess) ce = run_mlp_proj(L.down_proj, mid_buf, mlp_out, M);
      if (ce == cudaSuccess) ce = cuda::generic_rmsnorm_bf16(mlp_out, L.post_ffn_ln, nullptr, mlp_out, M, mc.hidden_size, mc.norm_eps, stream);
      if (ce == cudaSuccess) ce = cuda::generic_residual_add_scale_bf16(x, mlp_out, x, int64_t(M) * mc.hidden_size, 1.0f, L.layer_scalar, stream);
      if (ce != cudaSuccess) return ce;
    }

    if (!need_logits) return cudaSuccess;

    const __nv_bfloat16* last_x = x + size_t(M - 1) * mc.hidden_size;
    ce = cuda::generic_rmsnorm_bf16(last_x, final_norm, nullptr, h, 1, mc.hidden_size, mc.norm_eps, stream);
    const __nv_bfloat16* head_w = lm_head_bf16 ? lm_head_bf16 : embed_tokens;
    if (ce == cudaSuccess) ce = cuda::generic_bf16_linear(h, head_w, logits_bf16, 1, mc.vocab_size, mc.hidden_size, stream);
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

  if (cudaStreamCreate(&I->stream) != cudaSuccess ||
      cuda::init_marlin_scratch(0, I->stream) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: CUDA stream / Marlin scratch init failed");
    delete ge;
    return nullptr;
  }

  // Load embeddings & final norm
  I->embed_tokens = load_bf16_tensor(
      I->archive, "model.language_model.embed_tokens.weight",
      size_t(mc.vocab_size) * mc.hidden_size, I->stream, err_buf, err_cap);
  if (!I->embed_tokens) { delete ge; return nullptr; }

  if (!mc.tie_word_embeddings && I->archive.find("lm_head.weight") != nullptr) {
    I->lm_head_bf16 = load_bf16_tensor(
        I->archive, "lm_head.weight",
        size_t(mc.vocab_size) * mc.hidden_size, I->stream, err_buf, err_cap);
    if (!I->lm_head_bf16) { delete ge; return nullptr; }
  }

  I->final_norm = load_bf16_tensor(
      I->archive, "model.language_model.norm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
  if (!I->final_norm) { delete ge; return nullptr; }

  int max_ctx = std::max(64, cfg->max_ctx);
  I->layers.resize(mc.num_layers);
  for (int li = 0; li < mc.num_layers; ++li) {
    auto& L = I->layers[li];
    std::string p = "model.language_model.layers." + std::to_string(li);
    L.is_global = mc.is_global_layer(li);
    L.head_dim = mc.layer_head_dim(li);
    L.kv_heads = mc.layer_kv_heads(li);
    L.k_eq_v = L.is_global && mc.k_eq_v;
    L.window_size = L.is_global ? 0 : mc.sliding_window;
    L.ring_mode = (!L.is_global && mc.sliding_window > 0 && mc.sliding_window < max_ctx);
    L.cache_cap = L.ring_mode ? (mc.sliding_window + Impl::kChunkM) : max_ctx;

    int q_dim = mc.num_heads * L.head_dim;
    int kv_dim = L.kv_heads * L.head_dim;
    I->max_q_dim = std::max(I->max_q_dim, q_dim);
    I->max_kv_dim = std::max(I->max_kv_dim, kv_dim);

    L.input_ln = load_bf16_tensor(I->archive, p + ".input_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
    L.post_attn_ln = load_bf16_tensor(I->archive, p + ".post_attention_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
    L.pre_ffn_ln = load_bf16_tensor(I->archive, p + ".pre_feedforward_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
    L.post_ffn_ln = load_bf16_tensor(I->archive, p + ".post_feedforward_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
    L.q_norm = load_bf16_tensor(I->archive, p + ".self_attn.q_norm.weight", L.head_dim, I->stream, err_buf, err_cap);
    L.k_norm = load_bf16_tensor(I->archive, p + ".self_attn.k_norm.weight", L.head_dim, I->stream, err_buf, err_cap);
    L.layer_scalar = load_scalar_f32(I->archive, p + ".layer_scalar", 1.0f, I->stream, err_buf, err_cap);

    L.q_proj = load_bf16_tensor(I->archive, p + ".self_attn.q_proj.weight", size_t(q_dim) * mc.hidden_size, I->stream, err_buf, err_cap);
    L.k_proj = load_bf16_tensor(I->archive, p + ".self_attn.k_proj.weight", size_t(kv_dim) * mc.hidden_size, I->stream, err_buf, err_cap);
    if (!L.k_eq_v) {
      L.v_proj = load_bf16_tensor(I->archive, p + ".self_attn.v_proj.weight", size_t(kv_dim) * mc.hidden_size, I->stream, err_buf, err_cap);
    }
    L.o_proj = load_bf16_tensor(I->archive, p + ".self_attn.o_proj.weight", size_t(mc.hidden_size) * q_dim, I->stream, err_buf, err_cap);

    if (!L.input_ln || !L.post_attn_ln || !L.pre_ffn_ln || !L.post_ffn_ln ||
        !L.q_norm || !L.k_norm || !L.layer_scalar ||
        !L.q_proj || !L.k_proj || (!L.k_eq_v && !L.v_proj) || !L.o_proj) {
      delete ge;
      return nullptr;
    }

    if (!load_mlp_proj(I->archive, p + ".mlp.gate_proj", mc.ffn_dim, mc.hidden_size, I->stream, L.gate_proj, err_buf, err_cap) ||
        !load_mlp_proj(I->archive, p + ".mlp.up_proj", mc.ffn_dim, mc.hidden_size, I->stream, L.up_proj, err_buf, err_cap) ||
        !load_mlp_proj(I->archive, p + ".mlp.down_proj", mc.hidden_size, mc.ffn_dim, I->stream, L.down_proj, err_buf, err_cap)) {
      delete ge;
      return nullptr;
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

  const size_t cm = Impl::kChunkM;
  auto alloc_b = [&](__nv_bfloat16*& p, size_t elems) -> bool {
    return cudaMalloc(&p, elems * sizeof(__nv_bfloat16)) == cudaSuccess;
  };
  if (!alloc_b(I->x, cm * mc.hidden_size) ||
      !alloc_b(I->h, cm * mc.hidden_size) ||
      !alloc_b(I->q_buf, cm * I->max_q_dim) ||
      !alloc_b(I->q_rope, cm * I->max_q_dim) ||
      !alloc_b(I->k_buf, cm * I->max_kv_dim) ||
      !alloc_b(I->v_buf, cm * I->max_kv_dim) ||
      !alloc_b(I->attn_out, cm * I->max_q_dim) ||
      !alloc_b(I->o_out, cm * mc.hidden_size) ||
      !alloc_b(I->gate_buf, cm * mc.ffn_dim) ||
      !alloc_b(I->up_buf, cm * mc.ffn_dim) ||
      !alloc_b(I->mid_buf, cm * mc.ffn_dim) ||
      !alloc_b(I->mlp_out, cm * mc.hidden_size) ||
      !alloc_b(I->logits_bf16, mc.vocab_size) ||
      cudaMalloc(&I->logits_f32, size_t(mc.vocab_size) * 4) != cudaSuccess ||
      cudaMalloc(&I->d_toks, cm * 4) != cudaSuccess ||
      cudaMalloc(&I->d_argmax, 4) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating scratch buffers");
    delete ge;
    return nullptr;
  }

  cudaStreamSynchronize(I->stream);
  return ge;
}

int32_t GenericEngine::generate(
    const int32_t* prompt_ids,
    int32_t n_prompt,
    int32_t max_new_tokens,
    int32_t stop_eos,
    const SmiddySampleParams* /*sample*/,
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
    cudaMemcpy(&next_tok, I->d_argmax, 4, cudaMemcpyDeviceToHost);
  }
  while (generated < max_new_tokens && pos < I->cfg.max_ctx) {
    if (on_token && on_token(next_tok, user_data) != 0) break;
    ++generated;
    if (stop_eos && next_tok == I->mc.eos_token_id) {
      hit_eos = 1;
      break;
    }
    if (generated >= max_new_tokens) break;
    cudaError_t ce = I->forward_chunk(&next_tok, 1, pos, true);
    if (ce != cudaSuccess) {
      set_err(err_buf, err_cap, std::string("GenericEngine decode error: ") + cudaGetErrorString(ce));
      return -1;
    }
    cudaMemcpyAsync(&next_tok, I->d_argmax, 4, cudaMemcpyDeviceToHost, I->stream);
    cudaStreamSynchronize(I->stream);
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
  return generated;
}

}  // namespace smiddy
