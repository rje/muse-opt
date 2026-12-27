// Phase 0 standalone Muse Glimmer 1.5 30B greedy forward proof (ZERO Python/PyTorch/ExecuTorch).
// Loads all 52 target layers + lm_head directly from existing HuggingFace `aoti_cuda_blob.ptd`
// (keeping `embed_tokens` in CPU mmap so the entire 30B target fits on a 16 GB RTX 5080!).
#include "glimmer/marlin_sm120.h"
#include "glimmer/ops_sm120.h"
#include "glimmer/ptd_loader.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK_CUDA(expr)                                                        \
  do {                                                                          \
    cudaError_t _e = (expr);                                                    \
    if (_e != cudaSuccess) {                                                    \
      std::fprintf(stderr, "CUDA ERROR %s at %s:%d: %s\n", #expr, __FILE__,     \
                   __LINE__, cudaGetErrorString(_e));                           \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

using namespace glimmer::cuda;

struct MarlinLinear {
  uint8_t* b = nullptr;
  uint8_t* s = nullptr;
  float* w_pts = nullptr;
  float* a_gs = nullptr;
  int N = 0;
  int K = 0;
};

struct TargetLayer {
  float* qkv_norm = nullptr;
  float* mlp_norm = nullptr;
  float* post_attn_norm = nullptr;
  float* post_ffn_norm = nullptr;
  float* inv_freq = nullptr;
  MarlinLinear qkv, o, gate_up, down;
  __nv_bfloat16* k_cache = nullptr;
  __nv_bfloat16* v_cache = nullptr;
  bool is_global = false;
  int cache_cap = 0;
};

static float host_ue4m3_to_f32(uint8_t b) {
  int sign = (b >> 7) & 1;
  int exp = (b >> 3) & 0x0F;
  int man = b & 0x07;
  float v = 0.0f;
  if (exp == 0) {
    v = std::ldexp(static_cast<float>(man), -9);
  } else if (exp == 15 && man == 7) {
    v = NAN;
  } else {
    v = std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
  }
  return sign ? -v : v;
}

static void embed_row_cpu_norm(
    const uint8_t* qdata_all, const uint8_t* scale_all,
    int32_t tok, std::vector<__nv_bfloat16>& out_row) {
  static constexpr float kE2M1[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  const uint8_t* qr = qdata_all + static_cast<size_t>(tok) * (kTargetDim / 2);
  const uint8_t* sr = scale_all + static_cast<size_t>(tok) * (kTargetDim / 16);
  std::vector<float> tmp(kTargetDim);
  double sq = 0.0;
  for (int c = 0; c < kTargetDim; ++c) {
    uint8_t byte = qr[c >> 1];
    uint8_t nib = (c & 1) ? (byte >> 4) : (byte & 0x0Fu);
    float val = kE2M1[nib] * host_ue4m3_to_f32(sr[c >> 4]);
    tmp[c] = val;
    sq += static_cast<double>(val) * val;
  }
  float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / kTargetDim + kTargetNormEps));
  out_row.resize(kTargetDim);
  for (int c = 0; c < kTargetDim; ++c) {
    out_row[c] = __float2bfloat16_rn(tmp[c] * inv_rms);
  }
}

static MarlinLinear load_linear(
    const glimmer::PtdArchive& ptd,
    const std::string& prefix,
    int N_src, int N_dst, int K,
    MarlinMode mode, bool interleave_gu, bool has_act_gs,
    uint8_t* stage_q, uint8_t* stage_s, cudaStream_t stream) {
  std::string err;
  uint64_t q_src_bytes = static_cast<uint64_t>(N_src) * (K / 2);
  uint64_t s_src_bytes = static_cast<uint64_t>(N_src) * (K / 16);
  uint64_t q_dst_bytes = static_cast<uint64_t>(N_dst) * (K / 2);
  uint64_t s_dst_bytes = static_cast<uint64_t>(N_dst) * (K / 16);

  const uint8_t* qh = ptd.require_tensor(prefix + ".parametrizations.weight.original0", q_src_bytes, &err);
  if (!qh) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }
  const uint8_t* sh = ptd.require_tensor(prefix + ".parametrizations.weight.original1", s_src_bytes, &err);
  if (!sh) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }
  const uint8_t* wph = ptd.require_tensor(prefix + ".parametrizations.weight.original2", 4, &err);
  if (!wph) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }

  MarlinLinear ml;
  ml.N = N_dst;
  ml.K = K;
  CHECK_CUDA(cudaMalloc(&ml.b, q_dst_bytes));
  CHECK_CUDA(cudaMalloc(&ml.s, s_dst_bytes));
  CHECK_CUDA(cudaMalloc(&ml.w_pts, sizeof(float)));

  if (N_dst > N_src) {
    CHECK_CUDA(cudaMemsetAsync(stage_q + q_src_bytes, 0, q_dst_bytes - q_src_bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(stage_s + s_src_bytes, 0, s_dst_bytes - s_src_bytes, stream));
  }
  CHECK_CUDA(cudaMemcpyAsync(stage_q, qh, q_src_bytes, cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(stage_s, sh, s_src_bytes, cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(ml.w_pts, wph, 4, cudaMemcpyHostToDevice, stream));

  if (has_act_gs) {
    const uint8_t* agsh = ptd.require_tensor(prefix + ".parametrizations.weight.original3", 4, &err);
    if (!agsh) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }
    float raw = 0.0f;
    std::memcpy(&raw, agsh, 4);
    float inv_gs = 1.0f / raw;
    CHECK_CUDA(cudaMalloc(&ml.a_gs, sizeof(float)));
    CHECK_CUDA(cudaMemcpyAsync(ml.a_gs, &inv_gs, 4, cudaMemcpyHostToDevice, stream));
  }

  CHECK_CUDA(marlin_repack_nvfp4(stage_q, stage_s, ml.b, ml.s, N_dst, K, mode, interleave_gu, stream));
  return ml;
}

static float* load_f32(const glimmer::PtdArchive& ptd, const std::string& name, size_t n_floats, cudaStream_t stream) {
  std::string err;
  const uint8_t* h = ptd.require_tensor(name, n_floats * 4, &err);
  if (!h) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }
  float* d = nullptr;
  CHECK_CUDA(cudaMalloc(&d, n_floats * 4));
  CHECK_CUDA(cudaMemcpyAsync(d, h, n_floats * 4, cudaMemcpyHostToDevice, stream));
  return d;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <aoti_cuda_blob.ptd> [--tokens id0,id1,...] [--gen N] [--max-ctx 512]\n", argv[0]);
    return 2;
  }
  std::string ptd_path = argv[1];
  std::vector<int32_t> prompt_tokens = {2, 2323, 389, 279, 6864, 315, 9822, 30};  // default dummy ids if omitted
  int gen_tokens = 16;
  int max_ctx = 512;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--tokens" && i + 1 < argc) {
      prompt_tokens.clear();
      const char* s = argv[++i];
      while (*s) {
        char* end = nullptr;
        prompt_tokens.push_back(static_cast<int32_t>(std::strtol(s, &end, 10)));
        if (*end == ',') s = end + 1;
        else break;
      }
    } else if (a == "--gen" && i + 1 < argc) {
      gen_tokens = std::atoi(argv[++i]);
    } else if (a == "--max-ctx" && i + 1 < argc) {
      max_ctx = std::atoi(argv[++i]);
    }
  }

  auto t_start = std::chrono::steady_clock::now();
  glimmer::PtdArchive ptd;
  std::string err;
  if (!ptd.open(ptd_path, &err)) {
    std::fprintf(stderr, "ERROR opening .ptd: %s\n", err.c_str());
    return 1;
  }

  // Keep embed_tokens on CPU mmap to save 756 MB VRAM on 16 GB GPUs!
  const uint8_t* embed_q = ptd.require_tensor(
      "embed_tokens.parametrizations.weight.original0",
      static_cast<uint64_t>(kTargetVocab) * (kTargetDim / 2), &err);
  const uint8_t* embed_s = ptd.require_tensor(
      "embed_tokens.parametrizations.weight.original1",
      static_cast<uint64_t>(kTargetVocab) * (kTargetDim / 16), &err);
  if (!embed_q || !embed_s) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); return 1; }

  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreate(&stream));
  CHECK_CUDA(init_marlin_scratch(0, stream));

  // Staging buffer sized for padded lm_head [202112, 6656].
  uint8_t *stage_q = nullptr, *stage_s = nullptr;
  CHECK_CUDA(cudaMalloc(&stage_q, static_cast<uint64_t>(kTargetVocabPadded) * (kTargetDim / 2)));
  CHECK_CUDA(cudaMalloc(&stage_s, static_cast<uint64_t>(kTargetVocabPadded) * (kTargetDim / 16)));

  std::vector<TargetLayer> layers(kTargetLayers);
  int ring_cap = std::min(kTargetWindow + 1, max_ctx);
  for (int i = 0; i < kTargetLayers; ++i) {
    auto& L = layers[i];
    std::string p = "layers." + std::to_string(i);
    L.is_global = is_global_layer(i);
    L.cache_cap = L.is_global ? max_ctx : ring_cap;
    L.qkv_norm = load_f32(ptd, p + ".self_attn.qkv_proj_norm.weight", kTargetDim, stream);
    L.mlp_norm = load_f32(ptd, p + ".mlp.norm.weight", kTargetDim, stream);
    L.post_attn_norm = load_f32(ptd, p + ".post_attn_norm.weight", kTargetDim, stream);
    L.post_ffn_norm = load_f32(ptd, p + ".post_ffn_norm.weight", kTargetDim, stream);
    if (!L.is_global) {
      L.inv_freq = load_f32(ptd, p + ".self_attn.inv_freq", kTargetHeadDim / 2, stream);
    }
    L.qkv = load_linear(ptd, p + ".self_attn.qkv_proj", kTargetQkvOut, kTargetQkvOut, kTargetDim,
                        MarlinMode::W4A8, false, false, stage_q, stage_s, stream);
    L.o = load_linear(ptd, p + ".self_attn.o_proj", kTargetDim, kTargetDim, kTargetQDim,
                      MarlinMode::W4A16, false, false, stage_q, stage_s, stream);
    L.gate_up = load_linear(ptd, p + ".mlp.gate_up_proj", 2 * kTargetFfnDim, 2 * kTargetFfnDim, kTargetDim,
                            MarlinMode::W4A4, true, true, stage_q, stage_s, stream);
    L.down = load_linear(ptd, p + ".mlp.down_proj", kTargetDim, kTargetDim, kTargetFfnDim,
                         MarlinMode::W4A4, false, true, stage_q, stage_s, stream);
    size_t kv_elems = static_cast<size_t>(kTargetKvHeads) * L.cache_cap * kTargetHeadDim;
    CHECK_CUDA(cudaMalloc(&L.k_cache, kv_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&L.v_cache, kv_elems * sizeof(__nv_bfloat16)));
  }
  float* output_norm = load_f32(ptd, "output_norm.weight", kTargetDim, stream);
  MarlinLinear lm_head = load_linear(
      ptd, "lm_head", kTargetVocab, kTargetVocabPadded, kTargetDim,
      MarlinMode::W4A8, false, false, stage_q, stage_s, stream);
  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK_CUDA(cudaFree(stage_q));
  CHECK_CUDA(cudaFree(stage_s));

  size_t free_b = 0, total_b = 0;
  CHECK_CUDA(cudaMemGetInfo(&free_b, &total_b));
  double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  std::printf("Loaded & repacked 52 target layers + lm_head in %.2fs! VRAM used=%.2f/%.2f GiB (free=%.2f GiB)\n",
              load_s, (total_b - free_b) / 1e9, total_b / 1e9, free_b / 1e9);

  // Allocate M=1 decode scratch buffers.
  __nv_bfloat16 *x, *qkv_out, *q_rot, *attn_out, *o_out, *mlp_out, *logits;
  __nv_fp8_e4m3* a_fp8;
  float* a_fp8_sc;
  uint8_t *a_fp4, *a_fp4_sc, *mid_fp4, *mid_fp4_sc;
  int32_t *d_pos, *d_next_tok;
  CHECK_CUDA(cudaMalloc(&x, kTargetDim * 2));
  CHECK_CUDA(cudaMalloc(&qkv_out, kTargetQkvOut * 2));
  CHECK_CUDA(cudaMalloc(&q_rot, kTargetQDim * 2));
  CHECK_CUDA(cudaMalloc(&attn_out, kTargetQDim * 2));
  CHECK_CUDA(cudaMalloc(&o_out, kTargetDim * 2));
  CHECK_CUDA(cudaMalloc(&mlp_out, kTargetDim * 2));
  CHECK_CUDA(cudaMalloc(&logits, kTargetVocabPadded * 2));
  CHECK_CUDA(cudaMalloc(&a_fp8, kTargetDim));
  CHECK_CUDA(cudaMalloc(&a_fp8_sc, 4));
  CHECK_CUDA(cudaMalloc(&a_fp4, kTargetDim / 2));
  CHECK_CUDA(cudaMalloc(&a_fp4_sc, kTargetDim / 16));
  CHECK_CUDA(cudaMalloc(&mid_fp4, kTargetFfnDim / 2));
  CHECK_CUDA(cudaMalloc(&mid_fp4_sc, kTargetFfnDim / 16));
  CHECK_CUDA(cudaMalloc(&d_pos, 4));
  CHECK_CUDA(cudaMalloc(&d_next_tok, 4));

  std::vector<__nv_bfloat16> host_embed;
  auto step_one = [&](int32_t tok, int32_t pos) -> int32_t {
    embed_row_cpu_norm(embed_q, embed_s, tok, host_embed);
    CHECK_CUDA(cudaMemcpyAsync(x, host_embed.data(), kTargetDim * 2, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, stream));
    for (int i = 0; i < kTargetLayers; ++i) {
      const auto& L = layers[i];
      CHECK_CUDA(marlin_res_rmsnorm_to_fp8(
          x, nullptr, L.qkv_norm, true, kTargetNormEps, nullptr, a_fp8, a_fp8_sc, 1, kTargetDim, stream));
      CHECK_CUDA(marlin_w4a8_linear(
          a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(L.qkv.b), reinterpret_cast<const uint4*>(L.qkv.s),
          L.qkv.w_pts, false, qkv_out, 1, kTargetQkvOut, kTargetDim, stream));
      CHECK_CUDA(qk_norm_rope_kv_write_bf16(
          qkv_out, d_pos, L.inv_freq, !L.is_global, !L.is_global, L.cache_cap,
          q_rot, L.k_cache, L.v_cache, 1, stream));
      CHECK_CUDA(sdpa_dense_og_bf16(
          q_rot, qkv_out, L.k_cache, L.v_cache, d_pos, !L.is_global, L.cache_cap,
          L.is_global ? 0 : kTargetWindow, attn_out, 1, stream));
      CHECK_CUDA(marlin_w4a16_linear(
          attn_out, reinterpret_cast<const uint4*>(L.o.b), reinterpret_cast<const uint4*>(L.o.s),
          L.o.w_pts, false, o_out, 1, kTargetDim, kTargetQDim, stream));
      CHECK_CUDA(post_norm_res_add_fp32w(o_out, x, L.post_attn_norm, x, 1, kTargetDim, kTargetPostNormEps, stream));

      CHECK_CUDA(marlin_res_rmsnorm_to_nvfp4(
          x, nullptr, L.mlp_norm, true, kTargetNormEps, L.gate_up.a_gs, nullptr, a_fp4, a_fp4_sc, 1, kTargetDim, stream));
      CHECK_CUDA(marlin_w4a4_gate_up_swiglu_nvfp4(
          a_fp4, a_fp4_sc, L.gate_up.a_gs,
          reinterpret_cast<const uint4*>(L.gate_up.b), reinterpret_cast<const uint4*>(L.gate_up.s),
          L.gate_up.w_pts, false, L.down.a_gs, mid_fp4, mid_fp4_sc, 1, kTargetFfnDim, kTargetDim, stream));
      CHECK_CUDA(marlin_w4a4_linear(
          mid_fp4, mid_fp4_sc, L.down.a_gs,
          reinterpret_cast<const uint4*>(L.down.b), reinterpret_cast<const uint4*>(L.down.s),
          L.down.w_pts, false, mlp_out, 1, kTargetDim, kTargetFfnDim, stream));
      CHECK_CUDA(post_norm_res_add_fp32w(mlp_out, x, L.post_ffn_norm, x, 1, kTargetDim, kTargetPostNormEps, stream));
    }
    CHECK_CUDA(marlin_res_rmsnorm_to_fp8(
        x, nullptr, output_norm, true, kTargetNormEps, nullptr, a_fp8, a_fp8_sc, 1, kTargetDim, stream));
    CHECK_CUDA(marlin_w4a8_linear(
        a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(lm_head.b), reinterpret_cast<const uint4*>(lm_head.s),
        lm_head.w_pts, false, logits, 1, kTargetVocabPadded, kTargetDim, stream));
    CHECK_CUDA(softcap_argmax_bf16(logits, kTargetVocab, kTargetOutputMult, kTargetSoftcap, d_next_tok, stream));
    int32_t next_id = 0;
    CHECK_CUDA(cudaMemcpyAsync(&next_id, d_next_tok, 4, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return next_id;
  };

  int32_t pos = 0;
  int32_t next = 0;
  for (int32_t tok : prompt_tokens) {
    next = step_one(tok, pos++);
  }
  std::vector<int32_t> generated;
  generated.push_back(next);
  auto t_gen0 = std::chrono::steady_clock::now();
  for (int g = 1; g < gen_tokens; ++g) {
    next = step_one(next, pos++);
    generated.push_back(next);
  }
  double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();
  std::printf("Generated %zu tokens in %.3fs (%.1f tok/s target-only M=1 eager, NO drafter, NO CUDA graph):\n",
              generated.size(), gen_s, (generated.size() - 1) / std::max(gen_s, 1e-6));
  std::printf("IDS:");
  for (int32_t id : generated) std::printf(" %d", id);
  std::printf("\n");
  return 0;
}
