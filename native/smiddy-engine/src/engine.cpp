#include "smiddy/smiddy_engine_c.h"

#include "smiddy/dflash_sm120.h"
#include "smiddy/generic_engine.h"
#include "smiddy/marlin_sm120.h"
#include "smiddy/ops_sm120.h"
#include "smiddy/weight_archive.h"
#include "smiddy/suffix_automaton.h"
#include "smiddy/vision_encoder.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace smiddy::cuda;

namespace {

static std::vector<int> parse_int_csv(const char* s) {
  std::vector<int> out;
  if (!s || !*s) return out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    size_t a = tok.find_first_not_of(" \t\r\n");
    size_t b = tok.find_last_not_of(" \t\r\n");
    if (a == std::string::npos) continue;
    std::string sub = tok.substr(a, b - a + 1);
    char* endp = nullptr;
    long v = std::strtol(sub.c_str(), &endp, 10);
    if (endp == sub.c_str() || *endp != '\0') return {};
    out.push_back(static_cast<int>(v));
  }
  return out;
}

static void set_err(char* buf, size_t cap, const std::string& msg) {
  if (!buf || cap == 0) return;
  size_t n = std::min(cap - 1, msg.size());
  std::memcpy(buf, msg.data(), n);
  buf[n] = '\0';
}

#define ENG_CUDA(expr)                                                          \
  do {                                                                          \
    cudaError_t _e = (expr);                                                    \
    if (_e != cudaSuccess) {                                                    \
      set_err(err_buf, err_cap, std::string("CUDA error in ") + #expr + ": " +  \
                                    cudaGetErrorString(_e));                    \
      return nullptr;                                                           \
    }                                                                           \
  } while (0)

#define ENG_CUDA_INT(expr)                                                      \
  do {                                                                          \
    cudaError_t _e = (expr);                                                    \
    if (_e != cudaSuccess) {                                                    \
      set_err(err_buf, err_cap, std::string("CUDA error in ") + #expr + ": " +  \
                                    cudaGetErrorString(_e));                    \
      return -1;                                                                \
    }                                                                           \
  } while (0)

static float g_ue4m3_lut[256];
static bool g_lut_ready = false;

static void init_ue4m3_lut() {
  if (g_lut_ready) return;
  for (int i = 0; i < 256; ++i) {
    uint8_t b = static_cast<uint8_t>(i);
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0x0F;
    int man = b & 0x07;
    float v = 0.0f;
    if (exp == 0) v = std::ldexp(static_cast<float>(man), -9);
    else if (exp == 15 && man == 7) v = NAN;
    else v = std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
    g_ue4m3_lut[i] = sign ? -v : v;
  }
  g_lut_ready = true;
}

static void embed_rows_cpu(
    const uint8_t* q_all, const uint8_t* s_all,
    const int32_t* toks, int M, bool apply_norm, float w_pts,
    int vocab_size, int hidden_size, float norm_eps,
    __nv_bfloat16* out) {
  static constexpr float kE2M1[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  alignas(32) thread_local float tmp_static[8192];
  thread_local std::vector<float> tmp_dyn;
  float* tmp = tmp_static;
  if (hidden_size > 8192) {
    if (static_cast<int>(tmp_dyn.size()) < hidden_size) tmp_dyn.resize(hidden_size);
    tmp = tmp_dyn.data();
  }
#if defined(__AVX2__) && defined(__FMA__)
  const __m128i lut_2x = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i mask_0f = _mm_set1_epi8(0x0F);
  const __m256i rne_base = _mm256_set1_epi32(0x7FFF);
  const __m256i one32 = _mm256_set1_epi32(1);
  auto f32x16_to_bf16x16 = [&](__m256 v0, __m256 v1, __nv_bfloat16* dst16) {
    __m256i u0 = _mm256_castps_si256(v0);
    __m256i u1 = _mm256_castps_si256(v1);
    __m256i b0 = _mm256_add_epi32(rne_base, _mm256_and_si256(_mm256_srli_epi32(u0, 16), one32));
    __m256i b1 = _mm256_add_epi32(rne_base, _mm256_and_si256(_mm256_srli_epi32(u1, 16), one32));
    __m256i r0 = _mm256_srli_epi32(_mm256_add_epi32(u0, b0), 16);
    __m256i r1 = _mm256_srli_epi32(_mm256_add_epi32(u1, b1), 16);
    __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi32(r0, r1), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst16), pk);
  };
  for (int m = 0; m < M; ++m) {
    int32_t tok = toks[m];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const uint8_t* qr = q_all + static_cast<size_t>(tok) * (hidden_size / 2);
    const uint8_t* sr = s_all + static_cast<size_t>(tok) * (hidden_size / 16);
    __nv_bfloat16* dst = out + static_cast<size_t>(m) * hidden_size;
    const float w_half = w_pts * 0.5f;
    if (apply_norm) {
      __m256 sq0 = _mm256_setzero_ps();
      __m256 sq1 = _mm256_setzero_ps();
      for (int blk = 0; blk < hidden_size / 16; ++blk) {
        __m256 sc = _mm256_set1_ps(g_ue4m3_lut[sr[blk]] * w_half);
        __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qr + (blk << 3)));
        __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw8, mask_0f));
        __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw8, 4), mask_0f));
        __m128i interleaved = _mm_unpacklo_epi8(lo, hi);
        __m256 v0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(interleaved)), sc);
        __m256 v1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(interleaved, 8))), sc);
        _mm256_storeu_ps(tmp + (blk << 4), v0);
        _mm256_storeu_ps(tmp + (blk << 4) + 8, v1);
        sq0 = _mm256_fmadd_ps(v0, v0, sq0);
        sq1 = _mm256_fmadd_ps(v1, v1, sq1);
      }
      __m256 sqv = _mm256_add_ps(sq0, sq1);
      __m128 lo4 = _mm256_castps256_ps128(sqv);
      __m128 hi4 = _mm256_extractf128_ps(sqv, 1);
      __m128 s4 = _mm_add_ps(lo4, hi4);
      s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
      s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
      float sq = _mm_cvtss_f32(s4);
      __m256 inv_rms = _mm256_set1_ps(1.0f / std::sqrt(sq / static_cast<float>(hidden_size) + norm_eps));
      for (int c = 0; c < hidden_size; c += 16) {
        __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(tmp + c), inv_rms);
        __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(tmp + c + 8), inv_rms);
        f32x16_to_bf16x16(v0, v1, dst + c);
      }
    } else {
      for (int blk = 0; blk < hidden_size / 16; ++blk) {
        __m256 sc = _mm256_set1_ps(g_ue4m3_lut[sr[blk]] * w_half);
        __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qr + (blk << 3)));
        __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw8, mask_0f));
        __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw8, 4), mask_0f));
        __m128i interleaved = _mm_unpacklo_epi8(lo, hi);
        __m256 v0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(interleaved)), sc);
        __m256 v1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(interleaved, 8))), sc);
        f32x16_to_bf16x16(v0, v1, dst + (blk << 4));
      }
    }
  }
#else
  for (int m = 0; m < M; ++m) {
    int32_t tok = toks[m];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const uint8_t* qr = q_all + static_cast<size_t>(tok) * (hidden_size / 2);
    const uint8_t* sr = s_all + static_cast<size_t>(tok) * (hidden_size / 16);
    __nv_bfloat16* dst = out + static_cast<size_t>(m) * hidden_size;
    if (apply_norm) {
      float sq = 0.0f;
      for (int blk = 0; blk < hidden_size / 16; ++blk) {
        float sc = g_ue4m3_lut[sr[blk]] * w_pts;
        int col = blk << 4;
        const uint8_t* qb = qr + (blk << 3);
        for (int b = 0; b < 8; ++b) {
          uint8_t byte = qb[b];
          float v0 = kE2M1[byte & 0x0Fu] * sc;
          float v1 = kE2M1[byte >> 4] * sc;
          tmp[col + b * 2 + 0] = v0;
          tmp[col + b * 2 + 1] = v1;
          sq += v0 * v0 + v1 * v1;
        }
      }
      float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(hidden_size) + norm_eps);
      for (int c = 0; c < hidden_size; ++c) dst[c] = __float2bfloat16_rn(tmp[c] * inv_rms);
    } else {
      for (int blk = 0; blk < hidden_size / 16; ++blk) {
        float sc = g_ue4m3_lut[sr[blk]] * w_pts;
        int col = blk << 4;
        const uint8_t* qb = qr + (blk << 3);
        for (int b = 0; b < 8; ++b) {
          uint8_t byte = qb[b];
          dst[col + b * 2 + 0] = __float2bfloat16_rn(kE2M1[byte & 0x0Fu] * sc);
          dst[col + b * 2 + 1] = __float2bfloat16_rn(kE2M1[byte >> 4] * sc);
        }
      }
    }
  }
#endif
}

static void draft_select_chain_topk_cpu(
    const float top_vals_all[15 * 16],
    const int32_t top_ids_all[15 * 16],
    const float* h_proj,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    int32_t anchor_tok,
    int32_t out_draft[16]) {
  out_draft[0] = anchor_tok;
  int32_t prev_tok = anchor_tok;
  constexpr int K = kDraftSelectorTopK;
  constexpr int R = kDraftSelectorRank;
  for (int p = 0; p < 15; ++p) {
    const float* tv = top_vals_all + p * K;
    const int32_t* ti = top_ids_all + p * K;
    const __nv_bfloat16* pr = pred_cb + static_cast<size_t>(prev_tok) * R;
    const float* hp = h_proj + static_cast<size_t>(p) * R;
    float best_s = -1e30f;
    int32_t best_id = ti[0];
    for (int c = 0; c < K; ++c) {
      const __nv_bfloat16* sr = succ_cb + static_cast<size_t>(ti[c]) * R;
      float dot = 0.0f;
      for (int r = 0; r < R; ++r) {
        dot += (__bfloat162float(pr[r]) * hp[r]) * __bfloat162float(sr[r]);
      }
      float total = tv[c] + dot;
      if (total > best_s) { best_s = total; best_id = ti[c]; }
    }
    out_draft[p + 1] = best_id;
    prev_tok = best_id;
  }
}

struct MarlinLinear {
  uint8_t* b = nullptr;
  uint8_t* s = nullptr;
  float* w_pts = nullptr;
  float* a_gs = nullptr;
  uint8_t* h_b = nullptr;
  uint8_t* h_s = nullptr;
  size_t b_bytes = 0;
  size_t s_bytes = 0;
  int s_base = -1;
  bool offloaded = false;
  bool is_b2 = false;
  void free_all() {
    if (b) cudaFree(b);
    if (s) cudaFree(s);
    if (w_pts) cudaFree(w_pts);
    if (a_gs) cudaFree(a_gs);
    if (h_b) cudaFreeHost(h_b);
    if (h_s) cudaFreeHost(h_s);
    b = s = nullptr; w_pts = a_gs = nullptr; h_b = h_s = nullptr;
  }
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
  uint8_t* k_q_cache = nullptr;
  uint8_t* k_s_cache = nullptr;
  uint8_t* v_q_cache = nullptr;
  uint8_t* v_s_cache = nullptr;
  bool is_global = false;
  bool offloaded = false;
  bool gu_offloaded = false;
  int cache_cap = 0;
  void free_all() {
    if (qkv_norm) cudaFree(qkv_norm);
    if (mlp_norm) cudaFree(mlp_norm);
    if (post_attn_norm) cudaFree(post_attn_norm);
    if (post_ffn_norm) cudaFree(post_ffn_norm);
    if (inv_freq) cudaFree(inv_freq);
    qkv.free_all(); o.free_all(); gate_up.free_all(); down.free_all();
    if (k_cache) cudaFree(k_cache);
    if (v_cache) cudaFree(v_cache);
    if (k_q_cache) cudaFree(k_q_cache);
    if (k_s_cache) cudaFree(k_s_cache);
    if (v_q_cache) cudaFree(v_q_cache);
    if (v_s_cache) cudaFree(v_s_cache);
  }
};

struct DraftLayer {
  __nv_bfloat16* input_ln = nullptr;
  __nv_bfloat16* post_attn_ln = nullptr;
  __nv_bfloat16* q_norm = nullptr;
  __nv_bfloat16* k_norm = nullptr;
  float* inv_freq = nullptr;
  __nv_bfloat16* attn_conv_base = nullptr;
  int8_t* attn_conv_q = nullptr;
  __nv_bfloat16* attn_conv_sc = nullptr;
  __nv_bfloat16* mlp_conv_base = nullptr;
  int8_t* mlp_conv_q = nullptr;
  __nv_bfloat16* mlp_conv_sc = nullptr;
  MarlinLinear q, kv, o, gate_up, down;
  __nv_bfloat16* k_cache = nullptr;
  __nv_bfloat16* v_cache = nullptr;
  int cache_cap = 0;
  void free_all() {
    if (input_ln) cudaFree(input_ln);
    if (post_attn_ln) cudaFree(post_attn_ln);
    if (q_norm) cudaFree(q_norm);
    if (k_norm) cudaFree(k_norm);
    if (inv_freq) cudaFree(inv_freq);
    if (attn_conv_base) cudaFree(attn_conv_base);
    if (attn_conv_q) cudaFree(attn_conv_q);
    if (attn_conv_sc) cudaFree(attn_conv_sc);
    if (mlp_conv_base) cudaFree(mlp_conv_base);
    if (mlp_conv_q) cudaFree(mlp_conv_q);
    if (mlp_conv_sc) cudaFree(mlp_conv_sc);
    q.free_all(); kv.free_all(); o.free_all(); gate_up.free_all(); down.free_all();
    if (k_cache) cudaFree(k_cache);
    if (v_cache) cudaFree(v_cache);
  }
};

struct DownStageSlot {
  uint8_t* dn_b = nullptr;
  uint8_t* dn_s = nullptr;
  cudaEvent_t ready_ev = nullptr;
  cudaEvent_t done_ev = nullptr;
  void free_all() {
    if (dn_b) cudaFree(dn_b);
    if (dn_s) cudaFree(dn_s);
    if (ready_ev) cudaEventDestroy(ready_ev);
    if (done_ev) cudaEventDestroy(done_ev);
  }
};

static MarlinMode marlin_mode_from_int(int m) {
  if (m == 2) return MarlinMode::W4A4;
  if (m == 1) return MarlinMode::W4A8;
  return MarlinMode::W4A16;
}

static bool load_linear(
    const smiddy::WeightArchive& ar,
    const std::string& q_key, const std::string& s_key,
    const std::string& wpts_key, const std::string& ags_key,
    int N_src, int N_dst, int K,
    MarlinMode mode, bool interleave_gu, bool has_act_gs, bool offload_to_host,
    uint8_t* stage_q, uint8_t* stage_s, uint8_t* tmp_b, uint8_t* tmp_s,
    cudaStream_t stream, MarlinLinear& ml, char* err_buf, size_t err_cap,
    bool try_s6b = false, bool quant_2b = false) {
  std::string err;
  uint64_t q_src = static_cast<uint64_t>(N_src) * (K / 2);
  uint64_t s_src = static_cast<uint64_t>(N_src) * (K / 16);
  uint64_t q_dst = static_cast<uint64_t>(N_dst) * (K / 2);
  uint64_t s_dst = static_cast<uint64_t>(N_dst) * (K / 16);

  const uint8_t* qh = ar.require_tensor(q_key, q_src, &err);
  if (!qh) { set_err(err_buf, err_cap, err); return false; }
  const uint8_t* sh = ar.require_tensor(s_key, s_src, &err);
  if (!sh) { set_err(err_buf, err_cap, err); return false; }
  const uint8_t* wph = ar.require_tensor(wpts_key, 4, &err);
  if (!wph) { set_err(err_buf, err_cap, err); return false; }

  int s_base = -1;
  uint64_t s_use = s_dst;
  bool use_s6b = false;
  if (try_s6b && (s_dst % 64) == 0 &&
      marlin_can_pack_s6b_raw(sh, s_src, &s_base, /*ignore_zeros=*/(N_dst > N_src))) {
    use_s6b = true;
    s_use = (s_dst / 4) * 3;
  }

  ml.b_bytes = q_dst;
  ml.s_bytes = s_use;
  ml.s_base = use_s6b ? s_base : -1;
  ml.offloaded = offload_to_host;
  auto ck = [&](cudaError_t e, const char* what) -> bool {
    if (e != cudaSuccess) {
      set_err(err_buf, err_cap, std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
      return false;
    }
    return true;
  };
  if (!ck(cudaMalloc(&ml.w_pts, 4), "cudaMalloc w_pts")) return false;
  if (!ck(cudaMemcpyAsync(ml.w_pts, wph, 4, cudaMemcpyHostToDevice, stream), "memcpy w_pts")) return false;
  if (has_act_gs) {
    const uint8_t* agsh = ar.require_tensor(ags_key, 4, &err);
    if (!agsh) { set_err(err_buf, err_cap, err); return false; }
    float raw = 0.0f;
    std::memcpy(&raw, agsh, 4);
    float inv_gs = 1.0f / raw;
    if (!ck(cudaMalloc(&ml.a_gs, 4), "cudaMalloc a_gs")) return false;
    if (!ck(cudaMemcpyAsync(ml.a_gs, &inv_gs, 4, cudaMemcpyHostToDevice, stream), "memcpy a_gs")) return false;
  }
  if (N_dst > N_src) {
    if (!ck(cudaMemsetAsync(stage_q + q_src, 0, q_dst - q_src, stream), "memset sq")) return false;
    if (!ck(cudaMemsetAsync(stage_s + s_src, 0, s_dst - s_src, stream), "memset ss")) return false;
  }
  if (!ck(cudaMemcpyAsync(stage_q, qh, q_src, cudaMemcpyHostToDevice, stream), "memcpy sq")) return false;
  if (!ck(cudaMemcpyAsync(stage_s, sh, s_src, cudaMemcpyHostToDevice, stream), "memcpy ss")) return false;

  if (quant_2b && !offload_to_host && (q_dst % 16) == 0 && (K % 16) == 0) {
    if (!ck(marlin_quant_nvfp4_to_lm2b_device(stage_q, stage_s, N_dst, K, stream), "quant lm2b")) return false;
    std::vector<uint8_t> s_tmp(s_dst);
    if (!ck(cudaMemcpyAsync(s_tmp.data(), stage_s, s_dst, cudaMemcpyDeviceToHost, stream), "d2h lm2b s")) return false;
    if (!ck(cudaStreamSynchronize(stream), "sync lm2b s")) return false;
    int s2_base = -1;
    bool use_s2_6b = try_s6b && (s_dst % 64) == 0 &&
                     marlin_can_pack_s6b_raw(s_tmp.data(), s_dst, &s2_base, /*ignore_zeros=*/(N_dst > N_src));
    uint64_t s2_use = use_s2_6b ? ((s_dst / 4) * 3) : s_dst;
    uint64_t b2_bytes = q_dst >> 1;
    uint8_t* d_b4 = nullptr;
    uint8_t* d_s8 = tmp_s;
    bool own_s8 = false;
    if (!ck(cudaMalloc(&d_b4, q_dst), "cudaMalloc d_b4")) return false;
    if (use_s2_6b && !d_s8) {
      if (!ck(cudaMalloc(&d_s8, s_dst), "cudaMalloc d_s8 lm2b")) { cudaFree(d_b4); return false; }
      own_s8 = true;
    }
    if (!ck(cudaMalloc(&ml.b, b2_bytes), "cudaMalloc ml.b2")) { cudaFree(d_b4); if (own_s8) cudaFree(d_s8); return false; }
    if (!ck(cudaMalloc(&ml.s, s2_use), "cudaMalloc ml.s2")) { cudaFree(ml.b); ml.b = nullptr; cudaFree(d_b4); if (own_s8) cudaFree(d_s8); return false; }
    bool ok2 = ck(marlin_repack_nvfp4(stage_q, stage_s, d_b4, use_s2_6b ? d_s8 : ml.s, N_dst, K, mode, interleave_gu, stream), "repack lm2b")
            && ck(marlin_compress_b4_to_b2_device(d_b4, ml.b, q_dst, stream), "compress b2")
            && (!use_s2_6b || ck(marlin_pack_s6b_device(d_s8, s_dst, ml.s, s2_base, N_dst > N_src, stream), "pack s6b lm2b"))
            && ck(cudaStreamSynchronize(stream), "sync lm2b");
    cudaFree(d_b4);
    if (own_s8) cudaFree(d_s8);
    if (!ok2) return false;
    ml.b_bytes = b2_bytes;
    ml.s_bytes = s2_use;
    ml.s_base = use_s2_6b ? s2_base : -1;
    ml.offloaded = false;
    ml.is_b2 = true;
    return true;
  }

  if (offload_to_host) {
    if (!ck(marlin_repack_nvfp4(stage_q, stage_s, tmp_b, tmp_s, N_dst, K, mode, interleave_gu, stream), "repack off")) return false;
    if (!ck(cudaHostAlloc(&ml.h_b, q_dst, cudaHostAllocDefault), "cudaHostAlloc h_b")) return false;
    if (!ck(cudaHostAlloc(&ml.h_s, s_use, cudaHostAllocDefault), "cudaHostAlloc h_s")) return false;
    if (!ck(cudaMemcpyAsync(ml.h_b, tmp_b, q_dst, cudaMemcpyDeviceToHost, stream), "d2h h_b")) return false;
    if (use_s6b) {
      if (!ck(marlin_pack_s6b_device(tmp_s, s_dst, stage_s, s_base, N_dst > N_src, stream), "pack s6b off")) return false;
      if (!ck(cudaMemcpyAsync(ml.h_s, stage_s, s_use, cudaMemcpyDeviceToHost, stream), "d2h h_s6b")) return false;
    } else {
      if (!ck(cudaMemcpyAsync(ml.h_s, tmp_s, s_dst, cudaMemcpyDeviceToHost, stream), "d2h h_s")) return false;
    }
    if (!ck(cudaStreamSynchronize(stream), "sync off")) return false;
  } else {
    if (!ck(cudaMalloc(&ml.b, q_dst), "cudaMalloc ml.b")) return false;
    if (!ck(cudaMalloc(&ml.s, s_use), "cudaMalloc ml.s")) return false;
    if (use_s6b) {
      uint8_t* d_s8 = tmp_s;
      bool own_s8 = false;
      if (!d_s8) {
        if (!ck(cudaMalloc(&d_s8, s_dst), "cudaMalloc d_s8")) return false;
        own_s8 = true;
      }
      if (!ck(marlin_repack_nvfp4(stage_q, stage_s, ml.b, d_s8, N_dst, K, mode, interleave_gu, stream), "repack s8")) {
        if (own_s8) cudaFree(d_s8);
        return false;
      }
      if (!ck(marlin_pack_s6b_device(d_s8, s_dst, ml.s, s_base, N_dst > N_src, stream), "pack s6b")) {
        if (own_s8) cudaFree(d_s8);
        return false;
      }
      if (own_s8) {
        cudaStreamSynchronize(stream);
        cudaFree(d_s8);
      }
    } else {
      if (!ck(marlin_repack_nvfp4(stage_q, stage_s, ml.b, ml.s, N_dst, K, mode, interleave_gu, stream), "repack")) return false;
    }
  }
  return true;
}

static bool load_std(
    const smiddy::WeightArchive& ar, const std::string& p,
    int N_src, int N_dst, int K, MarlinMode mode, bool gu, bool ags, bool off,
    uint8_t* sq, uint8_t* ss, uint8_t* tb, uint8_t* ts, cudaStream_t st,
    MarlinLinear& out, char* err_buf, size_t err_cap, MarlinMode file_mode = MarlinMode::W4A4,
    bool has_file_mode = false, bool try_s6b = false, bool quant_2b = false) {
  // Auto-detect pre-packed Marlin-Sm120 Pro tensors (f7 / safetensors) vs raw torchao (f5).
  if (ar.find(p + ".b_pack") != nullptr) {
    MarlinMode src_mode = has_file_mode ? file_mode : mode;
    std::string err;
    uint64_t q_dst = static_cast<uint64_t>(N_dst) * (K / 2);
    uint64_t s_dst = static_cast<uint64_t>(N_dst) * (K / 16);
    const uint8_t* bh = ar.require_tensor(p + ".b_pack", q_dst, &err);
    if (!bh) { set_err(err_buf, err_cap, err); return false; }
    const uint8_t* sh = ar.require_tensor(p + ".s_pack", s_dst, &err);
    if (!sh) { set_err(err_buf, err_cap, err); return false; }
    const uint8_t* wph = ar.require_tensor(p + ".w_pts", 4, &err);
    if (!wph) { set_err(err_buf, err_cap, err); return false; }

    std::vector<uint8_t> s6_buf;
    const uint8_t* s_src_ptr = sh;
    uint64_t s_use = s_dst;
    int s_base = -1;
    if (try_s6b && (s_dst % 64) == 0) {
      size_t s6_bytes = (s_dst / 4) * 3;
      s6_buf.resize(s6_bytes);
      if (marlin_try_pack_s6b_host(sh, s_dst, s6_buf.data(), &s_base, bh)) {
        s_src_ptr = s6_buf.data();
        s_use = s6_bytes;
      } else {
        s6_buf.clear();
      }
    }

    out.b_bytes = q_dst;
    out.s_bytes = s_use;
    out.s_base = s_base;
    out.offloaded = off;
    auto ck = [&](cudaError_t e, const char* what) -> bool {
      if (e != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
        return false;
      }
      return true;
    };
    if (!ck(cudaMalloc(&out.w_pts, 4), "cudaMalloc w_pts")) return false;
    if (!ck(cudaMemcpyAsync(out.w_pts, wph, 4, cudaMemcpyHostToDevice, st), "memcpy w_pts")) return false;
    if (ags) {
      // f7 `.a_gs` is already inverted (1.0f / raw_original3).
      const uint8_t* agsh = ar.require_tensor(p + ".a_gs", 4, &err);
      if (!agsh) { set_err(err_buf, err_cap, err); return false; }
      if (!ck(cudaMalloc(&out.a_gs, 4), "cudaMalloc a_gs")) return false;
      if (!ck(cudaMemcpyAsync(out.a_gs, agsh, 4, cudaMemcpyHostToDevice, st), "memcpy a_gs")) return false;
    }
    if (off) {
      if (!ck(cudaHostAlloc(&out.h_b, q_dst, cudaHostAllocDefault), "cudaHostAlloc h_b")) return false;
      if (!ck(cudaHostAlloc(&out.h_s, s_use, cudaHostAllocDefault), "cudaHostAlloc h_s")) return false;
      if (src_mode != mode) {
        if (!ck(cudaMemcpyAsync(sq, bh, q_dst, cudaMemcpyHostToDevice, st), "memcpy sq conv")) return false;
        if (!ck(marlin_repack_b_between_modes(sq, tb, N_dst, K, src_mode, mode, st), "repack off conv")) return false;
        if (!ck(cudaMemcpyAsync(out.h_b, tb, q_dst, cudaMemcpyDeviceToHost, st), "d2h h_b conv")) return false;
        std::memcpy(out.h_s, s_src_ptr, s_use);
        if (!ck(cudaStreamSynchronize(st), "sync off conv")) return false;
      } else {
        std::memcpy(out.h_b, bh, q_dst);
        std::memcpy(out.h_s, s_src_ptr, s_use);
      }
    } else {
      if (!ck(cudaMalloc(&out.b, q_dst), "cudaMalloc out.b")) return false;
      if (!ck(cudaMalloc(&out.s, s_use), "cudaMalloc out.s")) return false;
      if (src_mode != mode) {
        if (!ck(cudaMemcpyAsync(sq, bh, q_dst, cudaMemcpyHostToDevice, st), "memcpy sq conv")) return false;
        if (!ck(marlin_repack_b_between_modes(sq, out.b, N_dst, K, src_mode, mode, st), "repack conv")) return false;
      } else {
        if (!ck(cudaMemcpyAsync(out.b, bh, q_dst, cudaMemcpyHostToDevice, st), "memcpy out.b")) return false;
      }
      if (s_base >= 0) {
        if (!ck(cudaMemcpy(out.s, s_src_ptr, s_use, cudaMemcpyHostToDevice), "memcpy out.s6b")) return false;
      } else {
        if (!ck(cudaMemcpyAsync(out.s, s_src_ptr, s_use, cudaMemcpyHostToDevice, st), "memcpy out.s")) return false;
      }
    }
    return true;
  }
  if (ar.find(p + ".qdata") != nullptr) {
    return load_linear(
        ar,
        p + ".qdata",
        p + ".scale",
        p + ".w_pts",
        ags ? (p + ".inv_scale") : "",
        N_src, N_dst, K, mode, gu, ags, off, sq, ss, tb, ts, st, out, err_buf, err_cap, try_s6b, quant_2b);
  }
  return load_linear(
      ar,
      p + ".parametrizations.weight.original0",
      p + ".parametrizations.weight.original1",
      p + ".parametrizations.weight.original2",
      ags ? (p + ".parametrizations.weight.original3") : "",
      N_src, N_dst, K, mode, gu, ags, off, sq, ss, tb, ts, st, out, err_buf, err_cap, try_s6b, quant_2b);
}

static bool load_draft_kv(
    const smiddy::WeightArchive& ar, const std::string& p,
    MarlinMode mode, uint8_t* sq, uint8_t* ss, cudaStream_t st,
    MarlinLinear& ml, char* err_buf, size_t err_cap, bool try_s6b = false) {
  std::string err;
  constexpr int N_half = kDraftKvDim;
  constexpr int N_dst = 2 * kDraftKvDim;
  constexpr int K = kDraftDim;
  uint64_t q_half = static_cast<uint64_t>(N_half) * (K / 2);
  uint64_t s_half = static_cast<uint64_t>(N_half) * (K / 16);
  std::string kp_s = p + ".self_attn.k_proj";
  std::string vp_s = p + ".self_attn.v_proj";
  std::string kp_l = kp_s + ".parametrizations.weight.original";
  std::string vp_l = vp_s + ".parametrizations.weight.original";
  const uint8_t* kq = ar.require_tensor_any({kp_s + ".qdata", kp_l + "0"}, q_half, &err); if (!kq) { set_err(err_buf, err_cap, err); return false; }
  const uint8_t* ks = ar.require_tensor_any({kp_s + ".scale", kp_l + "1"}, s_half, &err); if (!ks) { set_err(err_buf, err_cap, err); return false; }
  const uint8_t* kw = ar.require_tensor_any({kp_s + ".w_pts", kp_l + "2"}, 4, &err); if (!kw) { set_err(err_buf, err_cap, err); return false; }
  const uint8_t* vq = ar.require_tensor_any({vp_s + ".qdata", vp_l + "0"}, q_half, &err); if (!vq) { set_err(err_buf, err_cap, err); return false; }
  const uint8_t* vs = ar.require_tensor_any({vp_s + ".scale", vp_l + "1"}, s_half, &err); if (!vs) { set_err(err_buf, err_cap, err); return false; }
  const uint8_t* vw = ar.require_tensor_any({vp_s + ".w_pts", vp_l + "2"}, 4, &err); if (!vw) { set_err(err_buf, err_cap, err); return false; }
  float k_wp = 0.0f, v_wp = 0.0f;
  std::memcpy(&k_wp, kw, 4);
  std::memcpy(&v_wp, vw, 4);
  std::vector<float> wp(N_dst);
  for (int i = 0; i < N_half; ++i) wp[i] = k_wp;
  for (int i = N_half; i < N_dst; ++i) wp[i] = v_wp;
  uint64_t s_dst = s_half * 2;
  int s_base = -1;
  uint64_t s_use = s_dst;
  if (try_s6b && (s_dst % 64) == 0) {
    uint8_t mn = 255, mx = 0;
    for (uint64_t i = 0; i < s_half; ++i) {
      if (ks[i] < mn) mn = ks[i]; if (ks[i] > mx) mx = ks[i];
      if (vs[i] < mn) mn = vs[i]; if (vs[i] > mx) mx = vs[i];
    }
    if (mn <= mx && int(mx) - int(mn) < 64) {
      s_base = int(mn);
      s_use = (s_dst / 4) * 3;
    }
  }
  ml.b_bytes = q_half * 2;
  ml.s_bytes = s_use;
  ml.s_base = s_base;
  if (cudaMalloc(&ml.w_pts, size_t(N_dst) * 4) != cudaSuccess ||
      cudaMemcpyAsync(ml.w_pts, wp.data(), size_t(N_dst) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
      cudaMemcpyAsync(sq, kq, q_half, cudaMemcpyHostToDevice, st) != cudaSuccess ||
      cudaMemcpyAsync(sq + q_half, vq, q_half, cudaMemcpyHostToDevice, st) != cudaSuccess ||
      cudaMemcpyAsync(ss, ks, s_half, cudaMemcpyHostToDevice, st) != cudaSuccess ||
      cudaMemcpyAsync(ss + s_half, vs, s_half, cudaMemcpyHostToDevice, st) != cudaSuccess ||
      cudaMalloc(&ml.b, ml.b_bytes) != cudaSuccess ||
      cudaMalloc(&ml.s, ml.s_bytes) != cudaSuccess) {
    set_err(err_buf, err_cap, "load_draft_kv failed for " + p);
    return false;
  }
  if (s_base >= 0) {
    uint8_t* d_s8 = nullptr;
    if (cudaMalloc(&d_s8, s_dst) != cudaSuccess ||
        marlin_repack_nvfp4(sq, ss, ml.b, d_s8, N_dst, K, mode, false, st) != cudaSuccess ||
        marlin_pack_s6b_device(d_s8, s_dst, ml.s, s_base, false, st) != cudaSuccess) {
      if (d_s8) cudaFree(d_s8);
      set_err(err_buf, err_cap, "load_draft_kv s6b failed for " + p);
      return false;
    }
    cudaStreamSynchronize(st);
    cudaFree(d_s8);
  } else if (marlin_repack_nvfp4(sq, ss, ml.b, ml.s, N_dst, K, mode, false, st) != cudaSuccess) {
    set_err(err_buf, err_cap, "load_draft_kv repack failed for " + p);
    return false;
  }
  return true;
}

static void* load_raw(
    const smiddy::WeightArchive& ar, const std::string& name, size_t nbytes,
    cudaStream_t st, char* err_buf, size_t err_cap) {
  std::string err;
  const uint8_t* h = ar.require_tensor(name, nbytes, &err);
  if (!h) { set_err(err_buf, err_cap, err); return nullptr; }
  void* d = nullptr;
  if (cudaMalloc(&d, nbytes) != cudaSuccess ||
      cudaMemcpyAsync(d, h, nbytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
    if (d) cudaFree(d);
    set_err(err_buf, err_cap, "CUDA alloc/copy failed for " + name);
    return nullptr;
  }
  return d;
}

static float* load_norm_f32_any(
    const smiddy::WeightArchive& ar,
    const std::string& primary,
    const std::string& fallback,
    int count,
    cudaStream_t st,
    char* err_buf,
    size_t err_cap,
    bool add_one = false) {
  const smiddy::TensorInfo* ti = ar.find(primary);
  if (!ti && !fallback.empty()) ti = ar.find(fallback);
  if (!ti) {
    set_err(err_buf, err_cap, "missing norm tensor: " + primary + (fallback.empty() ? "" : " / " + fallback));
    return nullptr;
  }
  const uint8_t* raw = ar.data_ptr(*ti);
  if (!raw) {
    set_err(err_buf, err_cap, "null data_ptr for norm tensor: " + ti->name);
    return nullptr;
  }
  size_t out_bytes = static_cast<size_t>(count) * sizeof(float);
  float* d = nullptr;
  if (cudaMalloc(&d, out_bytes) != cudaSuccess) {
    set_err(err_buf, err_cap, "OOM allocating norm tensor: " + ti->name);
    return nullptr;
  }
  const float bias = add_one ? 1.0f : 0.0f;
  if (ti->dtype == "BF16") {
    if (ti->nbytes != static_cast<size_t>(count) * 2) {
      cudaFree(d);
      set_err(err_buf, err_cap, "unexpected BF16 norm size for " + ti->name);
      return nullptr;
    }
    std::vector<float> tmp(static_cast<size_t>(count));
    const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(raw);
    for (int i = 0; i < count; ++i) tmp[i] = __bfloat162float(bp[i]) + bias;
    if (cudaMemcpyAsync(d, tmp.data(), out_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      cudaFree(d);
      set_err(err_buf, err_cap, "CUDA copy failed for BF16 norm " + ti->name);
      return nullptr;
    }
    return d;
  }
  if (ti->nbytes != out_bytes) {
    cudaFree(d);
    set_err(err_buf, err_cap, "unexpected F32 norm size for " + ti->name);
    return nullptr;
  }
  if (add_one) {
    std::vector<float> tmp(static_cast<size_t>(count));
    std::memcpy(tmp.data(), raw, out_bytes);
    for (int i = 0; i < count; ++i) tmp[i] += 1.0f;
    if (cudaMemcpyAsync(d, tmp.data(), out_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      cudaFree(d);
      set_err(err_buf, err_cap, "CUDA copy failed for shifted F32 norm " + ti->name);
      return nullptr;
    }
    return d;
  }
  if (cudaMemcpyAsync(d, raw, out_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
    cudaFree(d);
    set_err(err_buf, err_cap, "CUDA copy failed for F32 norm " + ti->name);
    return nullptr;
  }
  return d;
}

static bool load_modelopt_nvfp4_concat(
    const smiddy::WeightArchive& ar,
    const std::vector<std::string>& prefixes,
    const std::vector<int>& n_rows_each,
    int N_dst,
    int K,
    MarlinMode mode,
    bool interleave_gu,
    bool has_act_gs,
    bool offload_to_host,
    uint8_t* stage_q,
    uint8_t* stage_s,
    uint8_t* tmp_b,
    uint8_t* tmp_s,
    cudaStream_t stream,
    MarlinLinear& ml,
    char* err_buf,
    size_t err_cap,
    bool try_s6b = false,
    const std::vector<int>* rope_permute_head_dims = nullptr) {
  if (prefixes.empty() || prefixes.size() != n_rows_each.size()) {
    set_err(err_buf, err_cap, "invalid prefixes/rows in load_modelopt_nvfp4_concat");
    return false;
  }
  std::string err;
  uint64_t q_dst = static_cast<uint64_t>(N_dst) * (K / 2);
  uint64_t s_dst = static_cast<uint64_t>(N_dst) * (K / 16);
  uint64_t q_off = 0, s_off = 0;
  float shared_s2 = 0.0f;
  float shared_is = 0.0f;
  uint8_t s_min = 255;
  uint8_t s_max = 0;

  auto ck = [&](cudaError_t e, const char* what) -> bool {
    if (e != cudaSuccess) {
      set_err(err_buf, err_cap, std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
      return false;
    }
    return true;
  };

  for (size_t idx = 0; idx < prefixes.size(); ++idx) {
    const std::string& p = prefixes[idx];
    int ni = n_rows_each[idx];
    uint64_t qi = static_cast<uint64_t>(ni) * (K / 2);
    uint64_t si = static_cast<uint64_t>(ni) * (K / 16);
    const uint8_t* qh = ar.require_tensor(p + ".weight", qi, &err);
    if (!qh) { set_err(err_buf, err_cap, err); return false; }
    const uint8_t* sh = ar.require_tensor(p + ".weight_scale", si, &err);
    if (!sh) { set_err(err_buf, err_cap, err); return false; }
    for (uint64_t bi = 0; bi < si; ++bi) {
      uint8_t sv = sh[bi];
      if (sv < s_min) s_min = sv;
      if (sv > s_max) s_max = sv;
    }
    const uint8_t* s2h = ar.require_tensor(p + ".weight_scale_2", 4, &err);
    if (!s2h) { set_err(err_buf, err_cap, err); return false; }
    float s2 = 0.0f;
    std::memcpy(&s2, s2h, 4);
    if (idx == 0) {
      shared_s2 = s2;
    } else if (std::fabs(s2 - shared_s2) > 1e-6f * std::fmax(1.0f, std::fabs(shared_s2))) {
      set_err(err_buf, err_cap, "mismatched weight_scale_2 in fused ModelOpt group at " + p);
      return false;
    }
    if (has_act_gs) {
      const uint8_t* ish = ar.require_tensor(p + ".input_scale", 4, &err);
      if (!ish) { set_err(err_buf, err_cap, err); return false; }
      float is_v = 0.0f;
      std::memcpy(&is_v, ish, 4);
      if (idx == 0) shared_is = is_v;
    }
    int rope_hd = (rope_permute_head_dims && idx < rope_permute_head_dims->size())
                      ? (*rope_permute_head_dims)[idx]
                      : 0;
    if (rope_hd > 0 && (rope_hd % 2) == 0 && (ni % rope_hd) == 0) {
      std::vector<uint8_t> q_perm(qi);
      std::vector<uint8_t> s_perm(si);
      const size_t q_row_b = static_cast<size_t>(K / 2);
      const size_t s_row_b = static_cast<size_t>(K / 16);
      const int n_heads = ni / rope_hd;
      const int half_d = rope_hd / 2;
      for (int h = 0; h < n_heads; ++h) {
        for (int j = 0; j < half_d; ++j) {
          const size_t src0 = static_cast<size_t>(h * rope_hd + j);
          const size_t src1 = static_cast<size_t>(h * rope_hd + half_d + j);
          const size_t dst0 = static_cast<size_t>(h * rope_hd + 2 * j);
          const size_t dst1 = static_cast<size_t>(h * rope_hd + 2 * j + 1);
          std::memcpy(q_perm.data() + dst0 * q_row_b, qh + src0 * q_row_b, q_row_b);
          std::memcpy(q_perm.data() + dst1 * q_row_b, qh + src1 * q_row_b, q_row_b);
          std::memcpy(s_perm.data() + dst0 * s_row_b, sh + src0 * s_row_b, s_row_b);
          std::memcpy(s_perm.data() + dst1 * s_row_b, sh + src1 * s_row_b, s_row_b);
        }
      }
      if (!ck(cudaMemcpyAsync(stage_q + q_off, q_perm.data(), qi, cudaMemcpyHostToDevice, stream), "mo memcpy sq perm")) return false;
      if (!ck(cudaMemcpyAsync(stage_s + s_off, s_perm.data(), si, cudaMemcpyHostToDevice, stream), "mo memcpy ss perm")) return false;
      if (!ck(cudaStreamSynchronize(stream), "mo sync rope perm")) return false;
    } else {
      if (!ck(cudaMemcpyAsync(stage_q + q_off, qh, qi, cudaMemcpyHostToDevice, stream), "mo memcpy sq")) return false;
      if (!ck(cudaMemcpyAsync(stage_s + s_off, sh, si, cudaMemcpyHostToDevice, stream), "mo memcpy ss")) return false;
    }
    q_off += qi;
    s_off += si;
  }
  if (q_off < q_dst) {
    if (!ck(cudaMemsetAsync(stage_q + q_off, 0, q_dst - q_off, stream), "mo memset sq")) return false;
    if (!ck(cudaMemsetAsync(stage_s + s_off, 0, s_dst - s_off, stream), "mo memset ss")) return false;
  }

  int s_base = -1;
  uint64_t s_use = s_dst;
  bool use_s6b = false;
  if (try_s6b && (s_dst % 64) == 0 && s_min <= s_max &&
      (static_cast<int>(s_max) - static_cast<int>(s_min)) < 64) {
    s_base = std::min<int>(static_cast<int>(s_min), 192);
    use_s6b = true;
    s_use = (s_dst / 4) * 3;
  }

  ml.b_bytes = q_dst;
  ml.s_bytes = s_use;
  ml.s_base = use_s6b ? s_base : -1;
  ml.offloaded = offload_to_host;
  if (!ck(cudaMalloc(&ml.w_pts, 4), "mo cudaMalloc w_pts")) return false;
  if (!ck(cudaMemcpyAsync(ml.w_pts, &shared_s2, 4, cudaMemcpyHostToDevice, stream), "mo memcpy w_pts")) return false;
  if (has_act_gs) {
    float inv_gs = 1.0f / shared_is;
    if (!ck(cudaMalloc(&ml.a_gs, 4), "mo cudaMalloc a_gs")) return false;
    if (!ck(cudaMemcpyAsync(ml.a_gs, &inv_gs, 4, cudaMemcpyHostToDevice, stream), "mo memcpy a_gs")) return false;
  }
  if (offload_to_host) {
    if (!ck(marlin_repack_nvfp4(stage_q, stage_s, tmp_b, tmp_s, N_dst, K, mode, interleave_gu, stream), "mo repack off")) return false;
    if (!ck(cudaHostAlloc(&ml.h_b, q_dst, cudaHostAllocDefault), "mo cudaHostAlloc h_b")) return false;
    if (!ck(cudaHostAlloc(&ml.h_s, s_use, cudaHostAllocDefault), "mo cudaHostAlloc h_s")) return false;
    if (!ck(cudaMemcpyAsync(ml.h_b, tmp_b, q_dst, cudaMemcpyDeviceToHost, stream), "mo d2h h_b")) return false;
    if (use_s6b) {
      if (!ck(marlin_pack_s6b_device(tmp_s, s_dst, stage_s, s_base, q_dst > q_off, stream), "mo pack s6b off")) return false;
      if (!ck(cudaMemcpyAsync(ml.h_s, stage_s, s_use, cudaMemcpyDeviceToHost, stream), "mo d2h h_s6b")) return false;
    } else {
      if (!ck(cudaMemcpyAsync(ml.h_s, tmp_s, s_dst, cudaMemcpyDeviceToHost, stream), "mo d2h h_s")) return false;
    }
    if (!ck(cudaStreamSynchronize(stream), "mo sync off")) return false;
  } else {
    if (!ck(cudaMalloc(&ml.b, q_dst), "mo cudaMalloc ml.b")) return false;
    if (!ck(cudaMalloc(&ml.s, s_use), "mo cudaMalloc ml.s")) return false;
    if (use_s6b) {
      uint8_t* d_s8 = tmp_s;
      bool own_s8 = false;
      if (!d_s8) {
        if (!ck(cudaMalloc(&d_s8, s_dst), "mo cudaMalloc d_s8")) return false;
        own_s8 = true;
      }
      if (!ck(marlin_repack_nvfp4(stage_q, stage_s, ml.b, d_s8, N_dst, K, mode, interleave_gu, stream), "mo repack s8")) {
        if (own_s8) cudaFree(d_s8);
        return false;
      }
      if (!ck(marlin_pack_s6b_device(d_s8, s_dst, ml.s, s_base, q_dst > q_off, stream), "mo pack s6b")) {
        if (own_s8) cudaFree(d_s8);
        return false;
      }
      if (own_s8) {
        cudaStreamSynchronize(stream);
        cudaFree(d_s8);
      }
    } else {
      if (!ck(marlin_repack_nvfp4(stage_q, stage_s, ml.b, ml.s, N_dst, K, mode, interleave_gu, stream), "mo repack")) return false;
    }
  }
  return true;
}

}  // namespace

static int build_tree32_cpu(
    const float top_vals_all[15 * 16],
    const int32_t top_ids_all[15 * 16],
    const float* h_proj,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    int32_t anchor_tok,
    const int32_t* sam_toks,
    int sam_n,
    int sam_mlen,
    int max_nodes,
    int32_t out_tok[64],
    int32_t out_parent[64],
    int32_t out_depth[64],
    uint64_t out_mask[64]) {
  constexpr int K = kDraftSelectorTopK;
  constexpr int R = kDraftSelectorRank;
  auto score_one = [&](int p, int32_t prev_tok, int32_t cand_tok, float tv) -> float {
    const __nv_bfloat16* pr = pred_cb + static_cast<size_t>(prev_tok) * R;
    const __nv_bfloat16* sr = succ_cb + static_cast<size_t>(cand_tok) * R;
    const float* hp = h_proj + static_cast<size_t>(p) * R;
    float dot = 0.0f;
    for (int r = 0; r < R; ++r) {
      dot += (__bfloat162float(pr[r]) * hp[r]) * __bfloat162float(sr[r]);
    }
    return tv + dot;
  };
  auto has_child = [&](int n_nodes, int parent, int32_t tok) -> int {
    for (int i = parent + 1; i < n_nodes; ++i) {
      if (out_parent[i] == parent && out_tok[i] == tok) return i;
    }
    return -1;
  };

  out_tok[0] = anchor_tok;
  out_parent[0] = -1;
  out_depth[0] = 0;
  out_mask[0] = 1ULL;
  int n_nodes = 1;

  float primary_scores[15][16];
  float primary_best[15];
  int32_t prev_tok = anchor_tok;
  for (int p = 0; p < 15; ++p) {
    const float* tv = top_vals_all + p * K;
    const int32_t* ti = top_ids_all + p * K;
    float best_s = -1e30f;
    int32_t best_id = ti[0];
    for (int c = 0; c < K; ++c) {
      float sc = score_one(p, prev_tok, ti[c], tv[c]);
      primary_scores[p][c] = sc;
      if (sc > best_s) { best_s = sc; best_id = ti[c]; }
    }
    primary_best[p] = best_s;
    out_tok[n_nodes] = best_id;
    out_parent[n_nodes] = p;
    out_depth[n_nodes] = p + 1;
    out_mask[n_nodes] = out_mask[p] | (1ULL << n_nodes);
    ++n_nodes;
    prev_tok = best_id;
  }

  // SAM-in-Tree: graft verbatim continuation branch off matching primary prefix.
  if (sam_toks && sam_mlen >= 4 && sam_n >= 1 && n_nodes < max_nodes) {
    int cur = 0;
    int limit = std::min(sam_n, 15);
    int max_new_sam = std::min((max_nodes >= 48) ? 15 : 8, max_nodes - n_nodes);
    int added = 0;
    for (int d = 0; d < limit && added < max_new_sam && n_nodes < max_nodes; ++d) {
      int existing = has_child(n_nodes, cur, sam_toks[d]);
      if (existing >= 0) {
        cur = existing;
      } else {
        int idx = n_nodes++;
        out_tok[idx] = sam_toks[d];
        out_parent[idx] = cur;
        out_depth[idx] = out_depth[cur] + 1;
        out_mask[idx] = out_mask[cur] | (1ULL << idx);
        cur = idx;
        ++added;
      }
    }
  }

  // Best-first alternate branches scored by gap vs primary chain (with extension on close forks).
  struct Fork {
    int parent;
    int depth_p;
    int32_t tok;
    float gap;
  };
  Fork pool[512];
  int pool_n = 0;
  auto push_fork = [&](int parent, int depth_p, int32_t tok, float gap) {
    if (pool_n < 512 && depth_p < 15) pool[pool_n++] = {parent, depth_p, tok, gap};
  };

  int p_lim = (max_nodes >= 48) ? 14 : 12;
  for (int p = 0; p < p_lim; ++p) {
    const int32_t* ti = top_ids_all + p * K;
    for (int c = 0; c < K; ++c) {
      if (ti[c] == out_tok[p + 1]) continue;
      float gap = primary_scores[p][c] - primary_best[p];
      if (gap > -8.0f) push_fork(p, p, ti[c], gap);
    }
  }

  while (n_nodes < max_nodes && pool_n > 0) {
    int best_i = 0;
    for (int i = 1; i < pool_n; ++i) {
      if (pool[i].gap > pool[best_i].gap) best_i = i;
    }
    Fork f = pool[best_i];
    pool[best_i] = pool[--pool_n];
    if (has_child(n_nodes, f.parent, f.tok) >= 0) continue;
    int idx = n_nodes++;
    out_tok[idx] = f.tok;
    out_parent[idx] = f.parent;
    out_depth[idx] = f.depth_p + 1;
    out_mask[idx] = out_mask[f.parent] | (1ULL << idx);

    int np = f.depth_p + 1;
    if (np < 15 && n_nodes < max_nodes) {
      const float* tv = top_vals_all + np * K;
      const int32_t* ti = top_ids_all + np * K;
      float best_s = -1e30f;
      int32_t best_id = ti[0];
      for (int c = 0; c < K; ++c) {
        float sc = score_one(np, f.tok, ti[c], tv[c]);
        if (sc > best_s) { best_s = sc; best_id = ti[c]; }
      }
      push_fork(idx, np, best_id, f.gap - 0.65f);
    }
  }
  return n_nodes;
}

static int build_tree_optimal_cpu(
    const float top_vals_all[15 * 16],
    const int32_t top_ids_all[15 * 16],
    const float* h_proj,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    int32_t anchor_tok,
    const int32_t sam_toks[][32],
    const int sam_n[],
    const int sam_mlen[],
    int sam_branches,
    int max_nodes,
    float tree_temp,
    float tree_alpha,
    bool use_dscale,
    double ema_dft_ms,
    double ema_tgt16_ms,
    double ema_tgt32_ms,
    int32_t out_tok[64],
    int32_t out_parent[64],
    int32_t out_depth[64],
    uint64_t out_mask[64]) {
  constexpr int K = kDraftSelectorTopK;
  constexpr int R = kDraftSelectorRank;
  const float base_temp = std::max(tree_temp, 0.05f);

  // Pre-unpack 15*16=240 BF16 successor rows once per step into an L2-hot FP32 buffer
  // (avoids 32x redundant reads & BF16 conversions from the 100 MB mmapped codebook).
  alignas(32) thread_local float succ_buf[15 * K * R];
  for (int p = 0; p < 15; ++p) {
    const int32_t* ti = top_ids_all + p * K;
    for (int c = 0; c < K; ++c) {
      const __nv_bfloat16* sr = succ_cb + static_cast<size_t>(ti[c]) * R;
      float* dst = succ_buf + (p * K + c) * R;
      for (int r = 0; r < R; ++r) dst[r] = __bfloat162float(sr[r]);
    }
  }

  auto score_dist = [&](int p, int32_t prev_tok, float out_lp[K], int32_t out_ids[K]) {
    const float* tv = top_vals_all + p * K;
    const int32_t* ti = top_ids_all + p * K;
    const __nv_bfloat16* pr = pred_cb + static_cast<size_t>(prev_tok) * R;
    const float* hp = h_proj + static_cast<size_t>(p) * R;
    // Hoist pr[r] * hp[r] ONCE per score_dist call instead of 16x redundantly.
    alignas(32) float ph[R];
    for (int r = 0; r < R; ++r) ph[r] = __bfloat162float(pr[r]) * hp[r];
    float s[K];
    float max_s = -1e30f;
    for (int c = 0; c < K; ++c) {
      const float* sr = succ_buf + (p * K + c) * R;
      float dot = 0.0f;
      for (int r = 0; r < R; ++r) dot += ph[r] * sr[r];
      float val = tv[c] + dot;
      s[c] = val;
      out_ids[c] = ti[c];
      if (val > max_s) max_s = val;
    }
    const float eff_temp = std::max(base_temp * (1.0f + tree_alpha * static_cast<float>(p)), 0.05f);
    const float inv_temp = 1.0f / eff_temp;
    float sum_e = 0.0f;
    for (int c = 0; c < K; ++c) {
      float z = (s[c] - max_s) * inv_temp;
      s[c] = z;
      sum_e += std::exp(z);
    }
    float lse = std::log(std::max(sum_e, 1e-30f));
    for (int c = 0; c < K; ++c) out_lp[c] = s[c] - lse;
  };
  auto has_child = [&](int n_nodes, int parent, int32_t tok) -> int {
    for (int i = parent + 1; i < n_nodes; ++i) {
      if (out_parent[i] == parent && out_tok[i] == tok) return i;
    }
    return -1;
  };

  float node_cum_lp[64] = {};
  out_tok[0] = anchor_tok;
  out_parent[0] = -1;
  out_depth[0] = 0;
  out_mask[0] = 1ULL;
  node_cum_lp[0] = 0.0f;
  int n_nodes = 1;
  bool expanded[64] = {};

  // Compute depth-0 DFlash confidence once if needed to gate weak mlen=4..5 SAM grafts.
  float d0_lp[K];
  int32_t d0_ids[K];
  score_dist(0, anchor_tok, d0_lp, d0_ids);
  float d0_top1_p = 0.0f;
  for (int c = 0; c < K; ++c) d0_top1_p = std::max(d0_top1_p, std::exp(d0_lp[c]));

  // Multi-branch SAM-in-Tree grafting (upgraded caps: up to 18 spine nodes on tree32 + alt branch b=1).
  if (sam_branches > 0 && sam_mlen && sam_mlen[0] >= 4 && n_nodes < max_nodes) {
    bool allow_weak = true;
    if (sam_mlen[0] < 6) {
      bool in_top16 = false;
      for (int c = 0; c < K; ++c) {
        if (d0_ids[c] == sam_toks[0][0]) { in_top16 = true; break; }
      }
      allow_weak = (d0_top1_p < 0.85f) || in_top16;
    }
    if (allow_weak) {
      int total_sam_cap = (max_nodes >= 48) ? (max_nodes / 2) : 20;
      int sam_added = 0;
      for (int b = 0; b < sam_branches && sam_added < total_sam_cap && n_nodes < max_nodes; ++b) {
        if (sam_mlen[b] < 4 || sam_n[b] <= 0) continue;
        if (b > 0 && sam_mlen[b] < 6) continue;
        int branch_cap = 4;
        if (b == 0) {
          if (sam_mlen[0] >= 8) branch_cap = (max_nodes >= 48) ? 22 : 18;
          else if (sam_mlen[0] >= 6) branch_cap = (max_nodes >= 48) ? 15 : 12;
          else branch_cap = 4;
        } else {
          branch_cap = (max_nodes >= 48) ? 6 : 4;
        }
        float step_lp = (sam_mlen[b] >= 8) ? -0.13f : ((sam_mlen[b] >= 6) ? -0.29f : -0.60f);
        int cur = 0;
        int added_b = 0;
        int limit = std::min(sam_n[b], 22);
        for (int d = 0; d < limit && added_b < branch_cap && sam_added < total_sam_cap && n_nodes < max_nodes; ++d) {
          int existing = has_child(n_nodes, cur, sam_toks[b][d]);
          if (existing >= 0) {
            cur = existing;
          } else {
            int idx = n_nodes++;
            out_tok[idx] = sam_toks[b][d];
            out_parent[idx] = cur;
            out_depth[idx] = out_depth[cur] + 1;
            out_mask[idx] = out_mask[cur] | (1ULL << idx);
            node_cum_lp[idx] = node_cum_lp[cur] + step_lp;
            cur = idx;
            ++added_b;
            ++sam_added;
          }
        }
      }
    }
  }

  // Exact cumulative-log-P frontier expansion (maximizes expected accepted tokens per step).
  struct Cand {
    int parent;
    int depth_p;
    int32_t tok;
    float cum_lp;
  };
  Cand pool[1024];
  int pool_n = 0;
  auto push_cand = [&](int parent, int depth_p, int32_t tok, float cum_lp) {
    if (pool_n < 1024 && depth_p < 15) {
      pool[pool_n++] = {parent, depth_p, tok, cum_lp};
    } else if (depth_p < 15) {
      int min_i = 0;
      for (int i = 1; i < pool_n; ++i) {
        if (pool[i].cum_lp < pool[min_i].cum_lp) min_i = i;
      }
      if (cum_lp > pool[min_i].cum_lp) pool[min_i] = {parent, depth_p, tok, cum_lp};
    }
  };
  auto expand_with_dist = [&](int node_idx, int depth_p, const float lp[K], const int32_t ids[K], float node_lp) {
    int top_k = (depth_p == 0) ? 6 : 4;
    bool used[K] = {};
    for (int t = 0; t < top_k; ++t) {
      int bi = -1;
      float bv = -1e30f;
      for (int c = 0; c < K; ++c) {
        if (!used[c] && lp[c] > bv) { bv = lp[c]; bi = c; }
      }
      if (bi < 0 || bv <= -6.0f) break;
      used[bi] = true;
      push_cand(node_idx, depth_p, ids[bi], node_lp + bv);
    }
  };
  auto expand_node = [&](int node_idx, int depth_p, int32_t tok, float node_lp) {
    if (depth_p >= 15) return;
    float lp[K];
    int32_t ids[K];
    score_dist(depth_p, tok, lp, ids);
    expand_with_dist(node_idx, depth_p, lp, ids, node_lp);
  };

  expanded[0] = true;
  expand_with_dist(0, 0, d0_lp, d0_ids, 0.0f);

  while (n_nodes < max_nodes && pool_n > 0) {
    int best_i = 0;
    for (int i = 1; i < pool_n; ++i) {
      if (pool[i].cum_lp > pool[best_i].cum_lp) best_i = i;
    }
    Cand c = pool[best_i];
    pool[best_i] = pool[--pool_n];

    int existing = has_child(n_nodes, c.parent, c.tok);
    if (existing >= 0) {
      if (!expanded[existing]) {
        expanded[existing] = true;
        node_cum_lp[existing] = std::max(node_cum_lp[existing], c.cum_lp);
        expand_node(existing, c.depth_p + 1, c.tok, node_cum_lp[existing]);
      }
      continue;
    }
    int idx = n_nodes++;
    out_tok[idx] = c.tok;
    out_parent[idx] = c.parent;
    out_depth[idx] = c.depth_p + 1;
    out_mask[idx] = out_mask[c.parent] | (1ULL << idx);
    node_cum_lp[idx] = c.cum_lp;
    expanded[idx] = true;
    expand_node(idx, c.depth_p + 1, c.tok, c.cum_lp);
  }

  // Optional DScale discrete-bucket sizing (M=16 vs M=32) maximizing E[acc(M)] / (draft_ms + target_ms[M]).
  int target_m = max_nodes;
  if (use_dscale && max_nodes == 32 && n_nodes > 16 && ema_tgt16_ms > 0.0 && ema_tgt32_ms > 0.0) {
    double e16 = 1.0;
    for (int i = 1; i < 16; ++i) e16 += std::exp(static_cast<double>(node_cum_lp[i]));
    double e32 = e16;
    for (int i = 16; i < n_nodes; ++i) e32 += std::exp(static_cast<double>(node_cum_lp[i]));
    double tps16 = e16 / std::max(ema_dft_ms + ema_tgt16_ms, 0.1);
    double tps32 = e32 / std::max(ema_dft_ms + ema_tgt32_ms, 0.1);
    if (tps16 > tps32) target_m = 16;
  }
  if (n_nodes > target_m) n_nodes = target_m;

  // Pad to exact discrete bucket (16/32/64) with unreachable dummy leaves so target_graphs never thrashes.
  while (n_nodes < target_m) {
    int idx = n_nodes++;
    out_tok[idx] = anchor_tok;
    out_parent[idx] = -2;  // unreachable during verification
    out_depth[idx] = 1;
    out_mask[idx] = 1ULL << idx;
  }
  return n_nodes;
}

struct GpuStage {
  int stage_id = 0;
  int dev_id = 0;
  int cc = 0;
  bool has_w4a4 = false;
  bool has_w4a8 = false;
  MarlinMode qkv_mode = MarlinMode::W4A8;
  MarlinMode o_mode = MarlinMode::W4A16;
  MarlinMode tgt_mlp_mode = MarlinMode::W4A8;
  int layer_start = 0;
  int layer_end = 0;  // half-open [layer_start, layer_end)
  bool needs_tidal_in = false;
  bool exports_tidal_out = false;
  bool can_p2p_prev = false;
  bool can_p2p_zero = false;

  cudaStream_t stream = nullptr;
  cudaStream_t xfer_stream = nullptr;
  cudaEvent_t done_ev = nullptr;
  cudaEvent_t xfer_ev = nullptr;

  // Per-stage device scratch (for stage 0 these alias SmiddyEngine's primary buffers).
  __nv_bfloat16 *x = nullptr, *qkv_out = nullptr, *q_rot = nullptr, *attn_out = nullptr;
  __nv_bfloat16 *o_out = nullptr, *mlp_out = nullptr, *dgu = nullptr, *dmid = nullptr;
  __nv_fp8_e4m3* a_fp8 = nullptr;
  float* a_fp8_sc = nullptr;
  uint8_t *a_fp4 = nullptr, *a_fp4_sc = nullptr, *mid_fp4 = nullptr, *mid_fp4_sc = nullptr;
  float* d_prefill_ags = nullptr;
  int32_t* d_pos = nullptr;
  uint64_t* d_tree_mask = nullptr;
  int32_t* d_tgt_step = nullptr;
  int32_t* d_win_nodes = nullptr;
  KvCompactLayerDesc* d_kv_desc = nullptr;
  float *d_kv_tmp_acc = nullptr, *d_kv_tmp_ml = nullptr, *d_tidal_scores = nullptr;
  int32_t *d_tidal_sel = nullptr, *d_tidal_cnt = nullptr;
  uint8_t* scratch_pool = nullptr;
  bool own_a_fp8 = false;
  bool own_o_out = false;
  bool own_dgu = false;
  bool own_dmid = false;
  bool own_kv_tmp_acc = false;

  // For secondary stages (s > 0): contiguous [local_idx][tap_cap][kTargetDim] BF16 tap cache.
  std::vector<std::pair<int, int>> local_taps;  // (global_tap_slot, layer_idx_plus_1)
  std::vector<int> local_tap_idx;               // indexed by layer_idx_plus_1 (-1 if not local)
  __nv_bfloat16* stage_tapped = nullptr;
  // Copy of next stage's first qkv_proj_norm.weight residing on this stage's GPU for fused FP8 boundary handoff.
  float* boundary_next_qkv_norm = nullptr;

  std::unordered_map<uint64_t, cudaGraphExec_t> stage_graphs;
  std::unordered_set<uint64_t> stage_graph_seen;

  void free_secondary_resources(std::vector<TargetLayer>& layers) {
    cudaSetDevice(dev_id);
    for (auto& kv : stage_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
    stage_graphs.clear();
    stage_graph_seen.clear();
    for (int i = layer_start; i < layer_end && i < static_cast<int>(layers.size()); ++i) {
      layers[i].free_all();
    }
    auto ff = [](void* p) { if (p) cudaFree(p); };
    ff(scratch_pool);
    if (own_kv_tmp_acc) ff(d_kv_tmp_acc);
    if (own_a_fp8) ff(a_fp8);
    if (own_o_out) ff(o_out);
    if (own_dgu) ff(dgu);
    if (own_dmid) ff(dmid);
    ff(stage_tapped);
    ff(boundary_next_qkv_norm);
    ff(d_prefill_ags); ff(d_pos); ff(d_tree_mask); ff(d_tgt_step);
    ff(d_win_nodes); ff(d_kv_desc); ff(a_fp8_sc); ff(a_fp4_sc); ff(mid_fp4_sc);
    ff(d_kv_tmp_ml); ff(d_tidal_scores); ff(d_tidal_sel); ff(d_tidal_cnt);
    if (done_ev) cudaEventDestroy(done_ev);
    if (xfer_ev) cudaEventDestroy(xfer_ev);
    if (xfer_stream) cudaStreamDestroy(xfer_stream);
    if (stream) cudaStreamDestroy(stream);
    stream = xfer_stream = nullptr;
    done_ev = xfer_ev = nullptr;
  }
};

struct SmiddyEngine {
  static constexpr int kMaxM = 64;
  static constexpr int kMaxPrefillM = 2048;

  std::vector<GpuStage> stages;
  std::vector<int> layer_to_stage;
  bool pp_force_bounce = false;
  __nv_bfloat16* h_pp_bounce = nullptr;
  __nv_bfloat16* d_pp_tap_recv = nullptr;
  int32_t* h_pp_tidal_sel = nullptr;
  int32_t* h_pp_tidal_cnt = nullptr;

  smiddy::WeightArchive archive;
  smiddy::WeightArchive draft_archive;
  smiddy::WeightArchive vision_archive;
  smiddy::ModelConfig mc{};
  SmiddyEngineConfig cfg{};
  double load_s = 0.0;
  bool has_w4a4 = true;   // sm_120+
  bool has_w4a8 = true;   // sm_89+
  bool tidal_prefill = true;
  bool tidal_prescore = true;
  int prefill_o_mode = 0; // 0=w4a16, 1=w4a8, 2=w4a4 (exp env SMIDDY_PREFILL_O)
  bool prefill_qkv_a4 = false; // exp env SMIDDY_PREFILL_QKV=a4
  int prefill_min_m = 128;
  MarlinMode o_mode = MarlinMode::W4A16;
  MarlinMode qkv_mode_active = MarlinMode::W4A8;
  float* d_prefill_ags = nullptr;
  int prefill_chunk = 256;
  int tap_cap = 0;
  int max_flush_rows = 0;

  const uint8_t* embed_q = nullptr;
  const uint8_t* embed_s = nullptr;
  float embed_w_pts = 1.0f;
  const __nv_bfloat16* pred_cb = nullptr;
  const __nv_bfloat16* succ_cb = nullptr;

  cudaStream_t stream = nullptr;
  cudaStream_t dma_stream = nullptr;
  std::vector<int> offloaded_ids;
  std::vector<int> offloaded_gu_ids;
  std::vector<bool> is_tap;
  std::vector<int> tap_slot;

  MarlinLinear lm_head;
  MarlinLinear lm_head_lo;
  bool use_split_head = false;
  bool draft_full_head_turn = false;
  int lm_head_hi_n = 0;       // multiple of 128, all valid vocab ids (< kTargetVocab)
  int lm_head_lo_n = 0;       // kTargetVocabPadded - lm_head_hi_n (multiple of 128)
  int lm_head_lo_valid = 0;   // kTargetVocab - lm_head_hi_n
  std::vector<int32_t> h_perm;
  std::vector<int32_t> h_inv_perm;
  int32_t* d_perm = nullptr;
  std::vector<TargetLayer> layers;
  float* output_norm = nullptr;

  MarlinLinear draft_fc;
  __nv_bfloat16* draft_hidden_norm = nullptr;
  __nv_bfloat16* draft_out_norm = nullptr;
  __nv_bfloat16* draft_hproj_w = nullptr;
  std::vector<DraftLayer> dlayers;
  bool has_draft = true;
  bool has_draft_conv = true;
  bool has_draft_selector = true;

  DownStageSlot slots[2];
  DownStageSlot gu_slots[2];
  int prefetched_down_mask = 0;
  int prefetched_gu_mask = 0;
  bool enable_s6b = true;
  bool early_dma = true;
  int tree_mode = 1;
  float tree_temp = 1.0f;
  float tree_alpha = 0.0f;
  bool enable_dscale = true;
  double ema_dft_ms = 2.08;
  double ema_tgt16_ms = 18.4;
  double ema_tgt32_ms = 19.7;
  bool enable_sam32 = true;
  bool enable_draft_2b = true;
  int target_graph_mode = 1;  // 0=off, 1=auto (offload_mlps==0), 2=force (including offload_mlps>0)
  cudaGraphExec_t draft_graphs[16] = {};
  std::unordered_map<uint64_t, cudaGraphExec_t> target_graphs;
  std::unordered_set<uint64_t> target_graph_seen;
  int32_t* d_tgt_step = nullptr;
  int32_t* h_tgt_step = nullptr;
  cudaEvent_t tgt_graph_fork_ev = nullptr;
  cudaEvent_t tgt_graph_join_ev = nullptr;
  cudaEvent_t g_dn_ready_ev[2] = {};
  cudaEvent_t g_dn_done_ev[2] = {};
  cudaEvent_t g_gu_ready_ev[2] = {};
  cudaEvent_t g_gu_done_ev[2] = {};

  // Multi-turn exact KV prefix reuse tracking
  std::vector<int32_t> cached_tokens;
  int cached_prompt_len = 0;
  int cached_tgt_dirty = 0;
  int cached_draft_len = 0;
  int cached_draft_dirty = 0;
  int tgt_ring_cap = 0;
  int draft_ring_cap = 0;

  // Host-RAM multi-slot LRU KV prefix cache (0 VRAM, bit-exact NVFP4/K8V4/BF16 snapshots).
  struct KvHostSlot {
    std::vector<int32_t> tokens;
    int prompt_len = 0;
    int tgt_dirty = 0;
    int draft_len = 0;
    int draft_dirty = 0;
    uint64_t lru_tick = 0;
    std::vector<uint8_t> blob;
  };
  std::vector<KvHostSlot> kv_ram_slots;
  size_t kv_ram_budget_bytes = 4096ULL * 1024 * 1024;
  size_t kv_ram_used_bytes = 0;
  uint64_t kv_ram_clock = 0;

  int kv_tgt_rows(int layer_idx, int tok_len, int tgt_dirty) const {
    const auto& L = layers[layer_idx];
    if (L.is_global) return std::min(L.cache_cap, std::max(tok_len, 0));
    return (tgt_dirty <= L.cache_cap) ? std::min(L.cache_cap, std::max(tok_len, tgt_dirty)) : L.cache_cap;
  }

  int kv_draft_rows(int layer_idx, int draft_len, int draft_dirty) const {
    const auto& D = dlayers[layer_idx];
    return (draft_dirty <= D.cache_cap) ? std::min(D.cache_cap, std::max(draft_len, draft_dirty)) : D.cache_cap;
  }

  size_t kv_snapshot_bytes(int tok_len, int tgt_dirty, int draft_len, int draft_dirty) const {
    bool nvfp4_kv = (cfg.kv_dtype == 1 || cfg.kv_dtype == 2);
    bool k8_kv = (cfg.kv_dtype == 2);
    size_t total = 0;
    for (int i = 0; i < mc.num_layers; ++i) {
      size_t r = static_cast<size_t>(mc.num_kv_heads) * static_cast<size_t>(kv_tgt_rows(i, tok_len, tgt_dirty));
      if (nvfp4_kv) {
        total += r * (k8_kv ? (128 + 64 + 8) : (64 + 8 + 64 + 8));
      } else {
        total += r * (2 * mc.head_dim * 2);
      }
    }
    for (int i = 0; i < static_cast<int>(dlayers.size()); ++i) {
      size_t r = static_cast<size_t>(kDraftKvHeads) * static_cast<size_t>(kv_draft_rows(i, draft_len, draft_dirty));
      total += r * (2 * kDraftHeadDim * 2);
    }
    return total;
  }

  void evict_kv_ram_to_budget(size_t reserve_bytes) {
    while (!kv_ram_slots.empty() && (kv_ram_used_bytes + reserve_bytes > kv_ram_budget_bytes)) {
      size_t oldest = 0;
      for (size_t i = 1; i < kv_ram_slots.size(); ++i) {
        if (kv_ram_slots[i].lru_tick < kv_ram_slots[oldest].lru_tick) oldest = i;
      }
      kv_ram_used_bytes -= kv_ram_slots[oldest].blob.size();
      kv_ram_slots.erase(kv_ram_slots.begin() + static_cast<ptrdiff_t>(oldest));
    }
  }

  void copy_kv_plane(uint8_t* dst_or_src_ram, uint8_t* gpu_ptr, int hkv, int cache_cap, int rows, size_t row_b, bool to_host) {
    if (rows <= 0) return;
    size_t w = static_cast<size_t>(rows) * row_b;
    size_t gpu_pitch = static_cast<size_t>(cache_cap) * row_b;
    if (to_host) {
      cudaMemcpy2DAsync(dst_or_src_ram, w, gpu_ptr, gpu_pitch, w, static_cast<size_t>(hkv), cudaMemcpyDeviceToHost, stream);
    } else {
      cudaMemcpy2DAsync(gpu_ptr, gpu_pitch, dst_or_src_ram, w, w, static_cast<size_t>(hkv), cudaMemcpyHostToDevice, stream);
    }
  }

  void save_gpu_kv_to_ram() {
    if (kv_ram_budget_bytes == 0) return;
    int tok_len = static_cast<int>(cached_tokens.size());
    if (tok_len < 256 || (has_draft && cached_draft_len < tok_len)) return;
    size_t need = kv_snapshot_bytes(tok_len, cached_tgt_dirty, cached_draft_len, cached_draft_dirty);
    if (need == 0 || need > kv_ram_budget_bytes) return;

    // Deduplicate stale prefix snapshots from the same growing conversation thread.
    for (size_t i = kv_ram_slots.size(); i-- > 0;) {
      const auto& st = kv_ram_slots[i].tokens;
      if (st.size() <= cached_tokens.size() &&
          std::equal(st.begin(), st.end(), cached_tokens.begin())) {
        kv_ram_used_bytes -= kv_ram_slots[i].blob.size();
        kv_ram_slots.erase(kv_ram_slots.begin() + static_cast<ptrdiff_t>(i));
      }
    }
    evict_kv_ram_to_budget(need);

    KvHostSlot slot;
    slot.tokens = cached_tokens;
    slot.prompt_len = cached_prompt_len;
    slot.tgt_dirty = cached_tgt_dirty;
    slot.draft_len = cached_draft_len;
    slot.draft_dirty = cached_draft_dirty;
    slot.lru_tick = ++kv_ram_clock;
    try {
      slot.blob.resize(need);
    } catch (...) {
      return;
    }

    uint8_t* ptr = slot.blob.data();
    bool nvfp4_kv = (cfg.kv_dtype == 1 || cfg.kv_dtype == 2);
    bool k8_kv = (cfg.kv_dtype == 2);
    for (int i = 0; i < mc.num_layers; ++i) {
      auto& L = layers[i];
      int si = (stages.size() > 1 && i < static_cast<int>(layer_to_stage.size())) ? layer_to_stage[i] : 0;
      cudaStream_t st = (stages.size() > 1) ? stages[si].stream : stream;
      if (stages.size() > 1) cudaSetDevice(stages[si].dev_id);
      int rows = kv_tgt_rows(i, tok_len, cached_tgt_dirty);
      if (nvfp4_kv) {
        size_t kb = k8_kv ? 128 : 64;
        size_t w = static_cast<size_t>(rows) * kb;
        if (rows > 0) cudaMemcpy2DAsync(ptr, w, L.k_q_cache, static_cast<size_t>(L.cache_cap) * kb, w, mc.num_kv_heads, cudaMemcpyDeviceToHost, st);
        ptr += static_cast<size_t>(mc.num_kv_heads) * rows * kb;
        if (!k8_kv) {
          size_t ws = static_cast<size_t>(rows) * 8;
          if (rows > 0) cudaMemcpy2DAsync(ptr, ws, L.k_s_cache, static_cast<size_t>(L.cache_cap) * 8, ws, mc.num_kv_heads, cudaMemcpyDeviceToHost, st);
          ptr += static_cast<size_t>(mc.num_kv_heads) * rows * 8;
        }
        size_t wv = static_cast<size_t>(rows) * 64;
        if (rows > 0) cudaMemcpy2DAsync(ptr, wv, L.v_q_cache, static_cast<size_t>(L.cache_cap) * 64, wv, mc.num_kv_heads, cudaMemcpyDeviceToHost, st);
        ptr += static_cast<size_t>(mc.num_kv_heads) * rows * 64;
        size_t wvs = static_cast<size_t>(rows) * 8;
        if (rows > 0) cudaMemcpy2DAsync(ptr, wvs, L.v_s_cache, static_cast<size_t>(L.cache_cap) * 8, wvs, mc.num_kv_heads, cudaMemcpyDeviceToHost, st);
        ptr += static_cast<size_t>(mc.num_kv_heads) * rows * 8;
      } else {
        size_t eb = static_cast<size_t>(mc.head_dim) * 2;
        size_t w = static_cast<size_t>(rows) * eb;
        if (rows > 0) {
          cudaMemcpy2DAsync(ptr, w, reinterpret_cast<uint8_t*>(L.k_cache), static_cast<size_t>(L.cache_cap) * eb, w, mc.num_kv_heads, cudaMemcpyDeviceToHost, st);
          cudaMemcpy2DAsync(ptr + static_cast<size_t>(mc.num_kv_heads) * rows * eb, w, reinterpret_cast<uint8_t*>(L.v_cache), static_cast<size_t>(L.cache_cap) * eb, w, mc.num_kv_heads, cudaMemcpyDeviceToHost, st);
        }
        ptr += static_cast<size_t>(mc.num_kv_heads) * rows * eb * 2;
      }
    }
    if (stages.size() > 1) cudaSetDevice(stages[0].dev_id);
    for (int i = 0; i < static_cast<int>(dlayers.size()); ++i) {
      auto& D = dlayers[i];
      int rows = kv_draft_rows(i, cached_draft_len, cached_draft_dirty);
      size_t eb = static_cast<size_t>(kDraftHeadDim) * 2;
      copy_kv_plane(ptr, reinterpret_cast<uint8_t*>(D.k_cache), kDraftKvHeads, D.cache_cap, rows, eb, true);
      ptr += static_cast<size_t>(kDraftKvHeads) * rows * eb;
      copy_kv_plane(ptr, reinterpret_cast<uint8_t*>(D.v_cache), kDraftKvHeads, D.cache_cap, rows, eb, true);
      ptr += static_cast<size_t>(kDraftKvHeads) * rows * eb;
    }
    if (stages.size() > 1) {
      bool ok = true;
      for (auto& stg : stages) {
        cudaSetDevice(stg.dev_id);
        if (cudaStreamSynchronize(stg.stream) != cudaSuccess) ok = false;
      }
      cudaSetDevice(stages[0].dev_id);
      if (!ok) return;
    } else {
      if (cudaStreamSynchronize(stream) != cudaSuccess) return;
    }
    kv_ram_used_bytes += slot.blob.size();
    kv_ram_slots.push_back(std::move(slot));
  }

  bool restore_ram_kv_to_gpu(const KvHostSlot& slot) {
    int tok_len = static_cast<int>(slot.tokens.size());
    size_t need = kv_snapshot_bytes(tok_len, slot.tgt_dirty, slot.draft_len, slot.draft_dirty);
    if (need != slot.blob.size()) return false;
    uint8_t* ptr = const_cast<uint8_t*>(slot.blob.data());
    bool nvfp4_kv = (cfg.kv_dtype == 1 || cfg.kv_dtype == 2);
    bool k8_kv = (cfg.kv_dtype == 2);
    for (int i = 0; i < mc.num_layers; ++i) {
      auto& L = layers[i];
      int si = (stages.size() > 1 && i < static_cast<int>(layer_to_stage.size())) ? layer_to_stage[i] : 0;
      cudaStream_t st = (stages.size() > 1) ? stages[si].stream : stream;
      if (stages.size() > 1) cudaSetDevice(stages[si].dev_id);
      int rows = kv_tgt_rows(i, tok_len, slot.tgt_dirty);
      if (nvfp4_kv) {
        size_t kb = k8_kv ? 128 : 64;
        size_t w = static_cast<size_t>(rows) * kb;
        if (rows > 0) cudaMemcpy2DAsync(L.k_q_cache, static_cast<size_t>(L.cache_cap) * kb, ptr, w, w, mc.num_kv_heads, cudaMemcpyHostToDevice, st);
        ptr += static_cast<size_t>(mc.num_kv_heads) * rows * kb;
        if (!k8_kv) {
          size_t ws = static_cast<size_t>(rows) * 8;
          if (rows > 0) cudaMemcpy2DAsync(L.k_s_cache, static_cast<size_t>(L.cache_cap) * 8, ptr, ws, ws, mc.num_kv_heads, cudaMemcpyHostToDevice, st);
          ptr += static_cast<size_t>(mc.num_kv_heads) * rows * 8;
        }
        size_t wv = static_cast<size_t>(rows) * 64;
        if (rows > 0) cudaMemcpy2DAsync(L.v_q_cache, static_cast<size_t>(L.cache_cap) * 64, ptr, wv, wv, mc.num_kv_heads, cudaMemcpyHostToDevice, st);
        ptr += static_cast<size_t>(mc.num_kv_heads) * rows * 64;
        size_t wvs = static_cast<size_t>(rows) * 8;
        if (rows > 0) cudaMemcpy2DAsync(L.v_s_cache, static_cast<size_t>(L.cache_cap) * 8, ptr, wvs, wvs, mc.num_kv_heads, cudaMemcpyHostToDevice, st);
        ptr += static_cast<size_t>(mc.num_kv_heads) * rows * 8;
      } else {
        size_t eb = static_cast<size_t>(mc.head_dim) * 2;
        size_t w = static_cast<size_t>(rows) * eb;
        if (rows > 0) {
          cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(L.k_cache), static_cast<size_t>(L.cache_cap) * eb, ptr, w, w, mc.num_kv_heads, cudaMemcpyHostToDevice, st);
          cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(L.v_cache), static_cast<size_t>(L.cache_cap) * eb, ptr + static_cast<size_t>(mc.num_kv_heads) * rows * eb, w, w, mc.num_kv_heads, cudaMemcpyHostToDevice, st);
        }
        ptr += static_cast<size_t>(mc.num_kv_heads) * rows * eb * 2;
      }
    }
    if (stages.size() > 1) cudaSetDevice(stages[0].dev_id);
    for (int i = 0; i < static_cast<int>(dlayers.size()); ++i) {
      auto& D = dlayers[i];
      int rows = kv_draft_rows(i, slot.draft_len, slot.draft_dirty);
      size_t eb = static_cast<size_t>(kDraftHeadDim) * 2;
      copy_kv_plane(ptr, reinterpret_cast<uint8_t*>(D.k_cache), kDraftKvHeads, D.cache_cap, rows, eb, false);
      ptr += static_cast<size_t>(kDraftKvHeads) * rows * eb;
      copy_kv_plane(ptr, reinterpret_cast<uint8_t*>(D.v_cache), kDraftKvHeads, D.cache_cap, rows, eb, false);
      ptr += static_cast<size_t>(kDraftKvHeads) * rows * eb;
    }
    if (stages.size() > 1) {
      bool ok = true;
      for (auto& stg : stages) {
        cudaSetDevice(stg.dev_id);
        if (cudaStreamSynchronize(stg.stream) != cudaSuccess) ok = false;
      }
      cudaSetDevice(stages[0].dev_id);
      if (!ok) return false;
    } else {
      if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    }
    cached_tokens = slot.tokens;
    cached_prompt_len = slot.prompt_len;
    cached_tgt_dirty = slot.tgt_dirty;
    cached_draft_len = slot.draft_len;
    cached_draft_dirty = slot.draft_dirty;
    sam_synced = false;
    return true;
  }

  // Cross-platform two-tier flat Suffix Automaton (session 256K + persistent Repo-SAM 1M, 0 VRAM)
  smiddy::SuffixAutomaton sam{262144};
  smiddy::SuffixAutomaton corpus_sam{1048576};
  std::vector<int32_t> sam_hist;
  std::vector<int32_t> sam_last_prompt;
  bool sam_synced = false;

  // Lightweight single-slot prefill-end SWA+draft ring snapshot (0 VRAM, ~129 MB host RAM on 16 GB cards).
  // Global attention KV layers never wrap and stay live on GPU.
  struct PromptRingSnap {
    std::vector<int32_t> tokens;
    int prompt_len = 0;
    int tgt_dirty = 0;
    int draft_len = 0;
    int draft_dirty = 0;
    std::vector<uint8_t> blob;
    void clear() {
      tokens.clear();
      prompt_len = 0;
      tgt_dirty = 0;
      draft_len = 0;
      draft_dirty = 0;
    }
  };
  PromptRingSnap prompt_ring_snap;

  size_t ring_snap_bytes(int tok_len, int tgt_dirty, int draft_len, int draft_dirty) const {
    size_t total = 0;
    bool nvfp4_kv = (cfg.kv_dtype == 1 || cfg.kv_dtype == 2);
    bool k8_kv = (cfg.kv_dtype == 2);
    for (int i = 0; i < mc.num_layers; ++i) {
      if (layers[i].is_global) continue;
      size_t r = static_cast<size_t>(mc.num_kv_heads) * static_cast<size_t>(kv_tgt_rows(i, tok_len, tgt_dirty));
      if (nvfp4_kv) {
        total += r * (k8_kv ? 128 : 72);
        total += r * 72;
      } else {
        total += r * (2 * mc.head_dim * 2);
      }
    }
    for (int i = 0; i < static_cast<int>(dlayers.size()); ++i) {
      size_t r = static_cast<size_t>(kDraftKvHeads) * static_cast<size_t>(kv_draft_rows(i, draft_len, draft_dirty));
      total += r * (2 * kDraftHeadDim * 2);
    }
    return total;
  }

  bool transfer_ring_snap(uint8_t* ptr, int tok_len, int tgt_dirty, int draft_len, int draft_dirty, bool to_host) {
    bool nvfp4_kv = (cfg.kv_dtype == 1 || cfg.kv_dtype == 2);
    bool k8_kv = (cfg.kv_dtype == 2);
    auto kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    for (int i = 0; i < mc.num_layers; ++i) {
      if (layers[i].is_global) continue;
      auto& L = layers[i];
      int si = (stages.size() > 1 && i < static_cast<int>(layer_to_stage.size())) ? layer_to_stage[i] : 0;
      cudaStream_t st = (stages.size() > 1) ? stages[si].stream : stream;
      if (stages.size() > 1) cudaSetDevice(stages[si].dev_id);
      int rows = kv_tgt_rows(i, tok_len, tgt_dirty);
      if (nvfp4_kv) {
        size_t kb = k8_kv ? 128 : 64;
        size_t w = static_cast<size_t>(rows) * kb;
        if (rows > 0) {
          if (to_host) cudaMemcpy2DAsync(ptr, w, L.k_q_cache, static_cast<size_t>(L.cache_cap) * kb, w, mc.num_kv_heads, kind, st);
          else         cudaMemcpy2DAsync(L.k_q_cache, static_cast<size_t>(L.cache_cap) * kb, ptr, w, w, mc.num_kv_heads, kind, st);
        }
        ptr += static_cast<size_t>(mc.num_kv_heads) * rows * kb;
        if (!k8_kv) {
          size_t ws = static_cast<size_t>(rows) * 8;
          if (rows > 0) {
            if (to_host) cudaMemcpy2DAsync(ptr, ws, L.k_s_cache, static_cast<size_t>(L.cache_cap) * 8, ws, mc.num_kv_heads, kind, st);
            else         cudaMemcpy2DAsync(L.k_s_cache, static_cast<size_t>(L.cache_cap) * 8, ptr, ws, ws, mc.num_kv_heads, kind, st);
          }
          ptr += static_cast<size_t>(mc.num_kv_heads) * rows * 8;
        }
        size_t wv = static_cast<size_t>(rows) * 64;
        if (rows > 0) {
          if (to_host) cudaMemcpy2DAsync(ptr, wv, L.v_q_cache, static_cast<size_t>(L.cache_cap) * 64, wv, mc.num_kv_heads, kind, st);
          else         cudaMemcpy2DAsync(L.v_q_cache, static_cast<size_t>(L.cache_cap) * 64, ptr, wv, wv, mc.num_kv_heads, kind, st);
        }
        ptr += static_cast<size_t>(mc.num_kv_heads) * rows * 64;
        size_t wvs = static_cast<size_t>(rows) * 8;
        if (rows > 0) {
          if (to_host) cudaMemcpy2DAsync(ptr, wvs, L.v_s_cache, static_cast<size_t>(L.cache_cap) * 8, wvs, mc.num_kv_heads, kind, st);
          else         cudaMemcpy2DAsync(L.v_s_cache, static_cast<size_t>(L.cache_cap) * 8, ptr, wvs, wvs, mc.num_kv_heads, kind, st);
        }
        ptr += static_cast<size_t>(mc.num_kv_heads) * rows * 8;
      } else {
        size_t eb = static_cast<size_t>(mc.head_dim) * 2;
        size_t w = static_cast<size_t>(rows) * eb;
        if (rows > 0) {
          if (to_host) {
            cudaMemcpy2DAsync(ptr, w, reinterpret_cast<uint8_t*>(L.k_cache), static_cast<size_t>(L.cache_cap) * eb, w, mc.num_kv_heads, kind, st);
            cudaMemcpy2DAsync(ptr + static_cast<size_t>(mc.num_kv_heads) * rows * eb, w, reinterpret_cast<uint8_t*>(L.v_cache), static_cast<size_t>(L.cache_cap) * eb, w, mc.num_kv_heads, kind, st);
          } else {
            cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(L.k_cache), static_cast<size_t>(L.cache_cap) * eb, ptr, w, w, mc.num_kv_heads, kind, st);
            cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(L.v_cache), static_cast<size_t>(L.cache_cap) * eb, ptr + static_cast<size_t>(mc.num_kv_heads) * rows * eb, w, w, mc.num_kv_heads, kind, st);
          }
        }
        ptr += static_cast<size_t>(mc.num_kv_heads) * rows * eb * 2;
      }
    }
    if (stages.size() > 1) cudaSetDevice(stages[0].dev_id);
    for (int i = 0; i < static_cast<int>(dlayers.size()); ++i) {
      auto& D = dlayers[i];
      int rows = kv_draft_rows(i, draft_len, draft_dirty);
      size_t eb = static_cast<size_t>(kDraftHeadDim) * 2;
      copy_kv_plane(ptr, reinterpret_cast<uint8_t*>(D.k_cache), kDraftKvHeads, D.cache_cap, rows, eb, to_host);
      ptr += static_cast<size_t>(kDraftKvHeads) * rows * eb;
      copy_kv_plane(ptr, reinterpret_cast<uint8_t*>(D.v_cache), kDraftKvHeads, D.cache_cap, rows, eb, to_host);
      ptr += static_cast<size_t>(kDraftKvHeads) * rows * eb;
    }
    if (stages.size() > 1) {
      bool ok = true;
      for (auto& stg : stages) {
        cudaSetDevice(stg.dev_id);
        if (cudaStreamSynchronize(stg.stream) != cudaSuccess) ok = false;
      }
      cudaSetDevice(stages[0].dev_id);
      return ok;
    }
    return cudaStreamSynchronize(stream) == cudaSuccess;
  }

  void save_prompt_ring_snap(int n_prompt) {
    if (kv_ram_budget_bytes == 0 || n_prompt < 256) return;
    size_t need = ring_snap_bytes(n_prompt, cached_tgt_dirty, cached_draft_len, cached_draft_dirty);
    if (need == 0 || need > kv_ram_budget_bytes) return;
    try {
      prompt_ring_snap.blob.resize(need);
    } catch (...) {
      prompt_ring_snap.clear();
      return;
    }
    if (!transfer_ring_snap(prompt_ring_snap.blob.data(), n_prompt, cached_tgt_dirty, cached_draft_len, cached_draft_dirty, true)) {
      prompt_ring_snap.clear();
      return;
    }
    prompt_ring_snap.tokens = cached_tokens;
    prompt_ring_snap.prompt_len = n_prompt;
    prompt_ring_snap.tgt_dirty = cached_tgt_dirty;
    prompt_ring_snap.draft_len = cached_draft_len;
    prompt_ring_snap.draft_dirty = cached_draft_dirty;
  }

  bool restore_prompt_ring_snap() {
    auto& s = prompt_ring_snap;
    if (s.prompt_len <= 0) return false;
    size_t need = ring_snap_bytes(s.prompt_len, s.tgt_dirty, s.draft_len, s.draft_dirty);
    if (need != s.blob.size()) return false;
    if (!transfer_ring_snap(s.blob.data(), s.prompt_len, s.tgt_dirty, s.draft_len, s.draft_dirty, false)) {
      return false;
    }
    cached_tgt_dirty = s.tgt_dirty;
    cached_draft_len = s.draft_len;
    cached_draft_dirty = s.draft_dirty;
    sam_synced = false;
    return true;
  }

  void reset_kv_prefix() {
    cached_tokens.clear();
    cached_prompt_len = 0;
    cached_tgt_dirty = 0;
    cached_draft_len = 0;
    cached_draft_dirty = 0;
    prompt_ring_snap.clear();
    sam_synced = false;
  }

  // Write `n_new` tapped target hidden states (starting at `tap_row_off`) into draft K/V cache without running draft decode.
  cudaError_t flush_draft_ctx(int n_new, int ctx_start, bool sync_after = true, int tap_row_off = 0) {
    if (!has_draft || n_new <= 0) return cudaSuccess;
    const int chunk_max = std::max(1, max_flush_rows);
    for (int off = 0; off < n_new; off += chunk_max) {
      int k = std::min(chunk_max, n_new - off);
      h_draft_ctx[0] = ctx_start + off;
      cudaMemcpyAsync(d_draft_ctx, h_draft_ctx, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
      const __nv_bfloat16* src = tapped + size_t(tap_row_off + off) * (5 * kDraftDim);
      marlin_w4a16_linear(src, reinterpret_cast<const uint4*>(draft_fc.b), reinterpret_cast<const uint4*>(draft_fc.s), draft_fc.w_pts, false, dctx, k, kDraftDim, 5 * kDraftDim, stream, draft_fc.s_base);
      rmsnorm_bf16w(dctx, draft_hidden_norm, dctx, k, kDraftDim, mc.draft_norm_eps, stream);
      for (int i = 0; i < mc.draft_layers; ++i) {
        const auto& D = dlayers[i];
        marlin_w4a16_linear(dctx, reinterpret_cast<const uint4*>(D.kv.b), reinterpret_cast<const uint4*>(D.kv.s), D.kv.w_pts, true, dgu, k, 2 * kDraftKvDim, kDraftDim, stream, D.kv.s_base);
        dflash_k_norm_rope_write_bf16_dptr(dgu, dgu + kDraftKvDim, D.k_norm, D.inv_freq, d_draft_ctx, D.cache_cap, D.k_cache, D.v_cache, k, stream, 2 * kDraftKvDim);
      }
      if (sync_after || off + k < n_new) {
        cudaError_t se = cudaStreamSynchronize(stream);
        if (se != cudaSuccess) return se;
      }
    }
    return cudaGetLastError();
  }

  // Target & draft GPU scratch
  __nv_bfloat16 *x = nullptr, *qkv_out = nullptr, *q_rot = nullptr, *attn_out = nullptr;
  __nv_bfloat16 *o_out = nullptr, *mlp_out = nullptr, *logits = nullptr, *tapped = nullptr;
  __nv_bfloat16 *dx = nullptr, *dctx = nullptr, *dh = nullptr, *dc = nullptr, *dprep = nullptr;
  __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dqr = nullptr, *dkr = nullptr;
  __nv_bfloat16 *dkctx = nullptr, *dvctx = nullptr, *dattn = nullptr, *do_out = nullptr;
  __nv_bfloat16 *dgu = nullptr, *dmid = nullptr, *dmlp = nullptr, *d_draft_mask_15 = nullptr;
  float *dhproj = nullptr, *d_topk_vals = nullptr, *a_fp8_sc = nullptr;
  int32_t *d_topk_ids = nullptr, *d_pos = nullptr, *d_tgt_ids = nullptr, *d_draft_ctx = nullptr;
  float* d_tgt_top_vals = nullptr;
  int32_t* d_tgt_top_ids = nullptr;
  float* d_lo_top_vals = nullptr;
  int32_t* d_lo_top_ids = nullptr;
  __nv_fp8_e4m3* a_fp8 = nullptr;
  uint8_t *a_fp4 = nullptr, *a_fp4_sc = nullptr, *mid_fp4 = nullptr, *mid_fp4_sc = nullptr;
  uint8_t* scratch_pool = nullptr;
  bool own_logits = false;
  bool own_kv_tmp_acc = false;
  bool own_a_fp8 = false;
  bool own_o_out = false;
  bool own_dgu = false;
  bool own_dmid = false;
  float *d_kv_tmp_acc = nullptr, *d_kv_tmp_ml = nullptr, *d_tidal_scores = nullptr;
  int32_t *d_tidal_sel = nullptr, *d_tidal_cnt = nullptr;
  int tidal_max_blocks = 0, tidal_max_sel = 0;
  uint64_t* d_tree_mask = nullptr;
  int32_t* d_win_nodes = nullptr;
  KvCompactLayerDesc* d_kv_desc = nullptr;

  struct EmbedOverlay {
    int start = 0;
    int len = 0;
    const __nv_bfloat16* dev = nullptr;
  };
  smiddy::cuda::VisionEncoder vision;
  smiddy::GenericEngine* generic = nullptr;
  // Pinned host staging
  cudaEvent_t h_in_ev = nullptr;
  bool h_in_pending = false;
  __nv_bfloat16* h_embed = nullptr;
  float* h_proj = nullptr;
  float* h_topk_vals = nullptr;
  int32_t* h_topk_ids = nullptr;
  float* h_tgt_top_vals = nullptr;
  int32_t* h_tgt_top_ids = nullptr;
  float* h_lo_top_vals = nullptr;
  int32_t* h_lo_top_ids = nullptr;
  int32_t* h_tgt_ids = nullptr;
  int32_t* h_pos = nullptr;
  int32_t* h_draft_ctx = nullptr;
  uint64_t* h_tree_mask = nullptr;
  int32_t* h_win_nodes = nullptr;

  ~SmiddyEngine() {
    if (generic) { delete generic; generic = nullptr; return; }
    if (stages.size() > 1) {
      for (size_t s = 1; s < stages.size(); ++s) {
        stages[s].free_secondary_resources(layers);
      }
      cudaSetDevice(stages[0].dev_id);
      for (auto& kv : stages[0].stage_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
      stages[0].stage_graphs.clear();
      if (stages[0].done_ev) cudaEventDestroy(stages[0].done_ev);
      if (stages[0].xfer_ev) cudaEventDestroy(stages[0].xfer_ev);
      if (stages[0].xfer_stream) cudaStreamDestroy(stages[0].xfer_stream);
      if (stages[0].boundary_next_qkv_norm) {
        cudaFree(stages[0].boundary_next_qkv_norm);
        stages[0].boundary_next_qkv_norm = nullptr;
      }
      int l0_end = std::min(stages[0].layer_end, static_cast<int>(layers.size()));
      for (int i = 0; i < l0_end; ++i) layers[i].free_all();
      layers.clear();
    }
    for (auto& g : draft_graphs) if (g) cudaGraphExecDestroy(g);
    for (auto& kv : target_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
    target_graphs.clear();
    for (auto& L : layers) L.free_all();
    for (auto& D : dlayers) D.free_all();
    for (auto& s : slots) s.free_all();
    for (auto& s : gu_slots) s.free_all();
    lm_head.free_all();
    lm_head_lo.free_all();
    draft_fc.free_all();
    if (d_perm) cudaFree(d_perm);
    if (output_norm) cudaFree(output_norm);
    if (draft_hidden_norm) cudaFree(draft_hidden_norm);
    if (draft_out_norm) cudaFree(draft_out_norm);
    if (draft_hproj_w) cudaFree(draft_hproj_w);
    auto ff = [](void* p) { if (p) cudaFree(p); };
    ff(scratch_pool);
    if (own_logits) ff(logits);
    if (own_kv_tmp_acc) ff(d_kv_tmp_acc);
    if (own_a_fp8) ff(a_fp8);
    if (own_o_out) ff(o_out);
    if (own_dgu) ff(dgu);
    if (own_dmid) ff(dmid);
    ff(tapped); ff(d_draft_mask_15); ff(d_pp_tap_recv);
    ff(dhproj); ff(d_topk_vals); ff(a_fp8_sc); ff(d_topk_ids); ff(d_pos); ff(d_tgt_ids);
    ff(d_tgt_top_vals); ff(d_tgt_top_ids); ff(d_lo_top_vals); ff(d_lo_top_ids);
    ff(d_draft_ctx); ff(a_fp4_sc); ff(mid_fp4_sc);
    ff(d_kv_tmp_ml); ff(d_tidal_scores); ff(d_tidal_sel); ff(d_tidal_cnt);
    ff(d_tree_mask); ff(d_win_nodes); ff(d_kv_desc); ff(d_prefill_ags); ff(d_tgt_step);
    auto fh = [](void* p) { if (p) cudaFreeHost(p); };
    fh(h_embed); fh(h_proj); fh(h_topk_vals); fh(h_topk_ids); fh(h_tgt_ids); fh(h_pos); fh(h_draft_ctx);
    fh(h_tgt_top_vals); fh(h_tgt_top_ids); fh(h_lo_top_vals); fh(h_lo_top_ids);
    fh(h_tree_mask); fh(h_win_nodes); fh(h_tgt_step);
    fh(h_pp_bounce); fh(h_pp_tidal_sel); fh(h_pp_tidal_cnt);
    if (tgt_graph_fork_ev) cudaEventDestroy(tgt_graph_fork_ev);
    if (tgt_graph_join_ev) cudaEventDestroy(tgt_graph_join_ev);
    for (int s = 0; s < 2; ++s) {
      if (g_dn_ready_ev[s]) cudaEventDestroy(g_dn_ready_ev[s]);
      if (g_dn_done_ev[s]) cudaEventDestroy(g_dn_done_ev[s]);
      if (g_gu_ready_ev[s]) cudaEventDestroy(g_gu_ready_ev[s]);
      if (g_gu_done_ev[s]) cudaEventDestroy(g_gu_done_ev[s]);
    }
    if (h_in_ev) cudaEventDestroy(h_in_ev);
    if (dma_stream) cudaStreamDestroy(dma_stream);
    if (stream) cudaStreamDestroy(stream);
  }

  void prefetch_down(int off_idx, int slot, bool graph_mode = false, bool skip_done_wait = false) {
    const auto& L = layers[offloaded_ids[off_idx]];
    auto& S = slots[slot];
    cudaEvent_t done_ev = graph_mode ? g_dn_done_ev[slot] : S.done_ev;
    cudaEvent_t ready_ev = graph_mode ? g_dn_ready_ev[slot] : S.ready_ev;
    if (!skip_done_wait) cudaStreamWaitEvent(dma_stream, done_ev, 0);
    cudaMemcpyAsync(S.dn_b, L.down.h_b, L.down.b_bytes, cudaMemcpyHostToDevice, dma_stream);
    cudaMemcpyAsync(S.dn_s, L.down.h_s, L.down.s_bytes, cudaMemcpyHostToDevice, dma_stream);
    cudaEventRecord(ready_ev, dma_stream);
  }

  void prefetch_gu(int off_idx, int slot, bool graph_mode = false, bool skip_done_wait = false) {
    const auto& L = layers[offloaded_gu_ids[off_idx]];
    auto& S = gu_slots[slot];
    cudaEvent_t done_ev = graph_mode ? g_gu_done_ev[slot] : S.done_ev;
    cudaEvent_t ready_ev = graph_mode ? g_gu_ready_ev[slot] : S.ready_ev;
    if (!skip_done_wait) cudaStreamWaitEvent(dma_stream, done_ev, 0);
    cudaMemcpyAsync(S.dn_b, L.gate_up.h_b, L.gate_up.b_bytes, cudaMemcpyHostToDevice, dma_stream);
    cudaMemcpyAsync(S.dn_s, L.gate_up.h_s, L.gate_up.s_bytes, cudaMemcpyHostToDevice, dma_stream);
    cudaEventRecord(ready_ev, dma_stream);
  }

  void emit_draft_body(int n_new, cudaStream_t st) {
    cudaMemcpyAsync(dx + kDraftDim, d_draft_mask_15, 15 * kDraftDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
    marlin_w4a16_linear(tapped, reinterpret_cast<const uint4*>(draft_fc.b), reinterpret_cast<const uint4*>(draft_fc.s), draft_fc.w_pts, false, dctx, n_new, kDraftDim, 5 * kDraftDim, st, draft_fc.s_base);
    rmsnorm_bf16w(dctx, draft_hidden_norm, dctx, n_new, kDraftDim, mc.draft_norm_eps, st);
    const int32_t* d_cs = d_draft_ctx;
    const int32_t* d_tc = d_draft_ctx + 1;
    rmsnorm_bf16w(dx, dlayers[0].input_ln, dh, 16, kDraftDim, mc.draft_norm_eps, st);
    for (int i = 0; i < mc.draft_layers; ++i) {
      const auto& D = dlayers[i];
      __nv_bfloat16* dprep_kv = dctx + size_t(n_new) * kDraftDim;
      if (has_draft_conv) {
        int8_w8a16_conv_mm(dh, D.attn_conv_q, D.attn_conv_sc, dc, 16, kDraftConvProjOut, kDraftDim, st);
        dflash_grouped_conv_apply(dh, D.attn_conv_base, dc, 0, dprep_kv, 16, st);
      } else {
        cudaMemcpyAsync(dprep_kv, dh, 16 * kDraftDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
      }
      // Batch [dctx (n_new); dprep (16)] through D.kv once per layer (-38 MB weight reads, -5 launches).
      marlin_w4a16_linear(dctx, reinterpret_cast<const uint4*>(D.kv.b), reinterpret_cast<const uint4*>(D.kv.s), D.kv.w_pts, true, dgu, n_new + 16, 2 * kDraftKvDim, kDraftDim, st, D.kv.s_base);
      dflash_k_norm_rope_write_bf16_dptr(dgu, dgu + kDraftKvDim, D.k_norm, D.inv_freq, d_cs, D.cache_cap, D.k_cache, D.v_cache, n_new, st, 2 * kDraftKvDim);
      marlin_w4a16_linear(dprep_kv, reinterpret_cast<const uint4*>(D.q.b), reinterpret_cast<const uint4*>(D.q.s), D.q.w_pts, false, dq, 16, kDraftQDim, kDraftDim, st, D.q.s_base);
      __nv_bfloat16* kv_blk = dgu + size_t(n_new) * (2 * kDraftKvDim);
      dflash_blk_qk_norm_rope_bf16_dptr(dq, kv_blk, D.q_norm, D.k_norm, D.inv_freq, d_tc, dqr, dkr, 16, st, 2 * kDraftKvDim);
      dflash_sdpa_noncausal_bf16_dptr(dqr, D.k_cache, D.v_cache, dkr, kv_blk + kDraftKvDim, d_tc, D.cache_cap, mc.draft_window, dattn, 16, st, 2 * kDraftKvDim);
      marlin_w4a16_linear(dattn, reinterpret_cast<const uint4*>(D.o.b), reinterpret_cast<const uint4*>(D.o.s), D.o.w_pts, false, do_out, 16, kDraftDim, kDraftQDim, st, D.o.s_base);
      if (has_draft_conv) {
        dflash_conv_apply_add_rmsnorm_bf16w(do_out, D.attn_conv_base, dc, 1, dx, D.post_attn_ln, dh, 16, mc.draft_norm_eps, st);
      } else {
        add_inplace_bf16(dx, do_out, 16 * kDraftDim, st);
        rmsnorm_bf16w(dx, D.post_attn_ln, dh, 16, kDraftDim, mc.draft_norm_eps, st);
      }

      if (has_draft_conv) {
        int8_w8a16_conv_mm(dh, D.mlp_conv_q, D.mlp_conv_sc, dc, 16, kDraftConvProjOut, kDraftDim, st);
      }
      if (has_w4a8) {
        if (has_draft_conv) {
          dflash_conv_apply_quant_fp8_k6656(dh, D.mlp_conv_base, dc, 0, a_fp8, a_fp8_sc, 16, st);
        } else {
          quant_fp8_rowwise_bf16(dh, a_fp8, a_fp8_sc, 16, kDraftDim, st);
        }
        marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(D.gate_up.b), reinterpret_cast<const uint4*>(D.gate_up.s), D.gate_up.w_pts, false, dgu, 16, 2 * kDraftFfnDim, kDraftDim, st, D.gate_up.s_base, D.gate_up.is_b2);
        swiglu_split_2d_quant_fp8(dgu, a_fp8, a_fp8_sc, 16, kDraftFfnDim, st);
        marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(D.down.b), reinterpret_cast<const uint4*>(D.down.s), D.down.w_pts, false, dmlp, 16, kDraftDim, kDraftFfnDim, st, D.down.s_base, D.down.is_b2);
      } else {
        const __nv_bfloat16* mlp_in = dh;
        if (has_draft_conv) {
          dflash_grouped_conv_apply(dh, D.mlp_conv_base, dc, 0, dprep, 16, st);
          mlp_in = dprep;
        }
        marlin_w4a16_linear(mlp_in, reinterpret_cast<const uint4*>(D.gate_up.b), reinterpret_cast<const uint4*>(D.gate_up.s), D.gate_up.w_pts, false, dgu, 16, 2 * kDraftFfnDim, kDraftDim, st, D.gate_up.s_base, D.gate_up.is_b2);
        swiglu_split_2d_bf16(dgu, dmid, 16, kDraftFfnDim, st);
        marlin_w4a16_linear(dmid, reinterpret_cast<const uint4*>(D.down.b), reinterpret_cast<const uint4*>(D.down.s), D.down.w_pts, false, dmlp, 16, kDraftDim, kDraftFfnDim, st, D.down.s_base, D.down.is_b2);
      }
      if (has_draft_conv) {
        if (i + 1 < mc.draft_layers) {
          dflash_conv_apply_add_rmsnorm_bf16w(dmlp, D.mlp_conv_base, dc, 1, dx, dlayers[i + 1].input_ln, dh, 16, mc.draft_norm_eps, st);
        } else {
          dflash_conv_apply_add_rmsnorm_bf16w(dmlp, D.mlp_conv_base, dc, 1, dx, draft_out_norm, dx, 16, mc.draft_norm_eps, st);
        }
      } else {
        add_inplace_bf16(dx, dmlp, 16 * kDraftDim, st);
        if (i + 1 < mc.draft_layers) {
          rmsnorm_bf16w(dx, dlayers[i + 1].input_ln, dh, 16, kDraftDim, mc.draft_norm_eps, st);
        } else {
          rmsnorm_bf16w(dx, draft_out_norm, dx, 16, kDraftDim, mc.draft_norm_eps, st);
        }
      }
    }
    const __nv_bfloat16* h15 = dx + kDraftDim;
    int head_n = use_split_head ? lm_head_hi_n : mc.vocab_padded;
    int head_v = use_split_head ? lm_head_hi_n : mc.vocab_size;
    if (has_w4a8) {
      quant_fp8_rowwise_bf16(h15, a_fp8, a_fp8_sc, 15, mc.hidden_size, st);
      marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(lm_head.b), reinterpret_cast<const uint4*>(lm_head.s), lm_head.w_pts, false, logits, 15, head_n, mc.hidden_size, st, lm_head.s_base);
    } else {
      marlin_w4a16_linear(h15, reinterpret_cast<const uint4*>(lm_head.b), reinterpret_cast<const uint4*>(lm_head.s), lm_head.w_pts, false, logits, 15, head_n, mc.hidden_size, st, lm_head.s_base);
    }
    if (has_draft_selector) {
      bf16_linear_nt_small(h15, draft_hproj_w, dhproj, 15, kDraftSelectorRank, kDraftDim, st);
      cudaMemcpyAsync(h_proj, dhproj, 15 * kDraftSelectorRank * sizeof(float), cudaMemcpyDeviceToHost, st);
    }
    topk16_bf16(logits, 15, head_v, head_n, d_topk_vals, d_topk_ids, st);
    cudaMemcpyAsync(h_topk_vals, d_topk_vals, 15 * 16 * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_topk_ids, d_topk_ids, 15 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    if (use_split_head && draft_full_head_turn) {
      __nv_bfloat16* logits_lo = logits + size_t(15) * lm_head_hi_n;
      marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(lm_head_lo.b), reinterpret_cast<const uint4*>(lm_head_lo.s), lm_head_lo.w_pts, false, logits_lo, 15, lm_head_lo_n, mc.hidden_size, st, lm_head_lo.s_base);
      topk16_bf16(logits_lo, 15, lm_head_lo_valid, lm_head_lo_n, d_lo_top_vals, d_lo_top_ids, st);
      cudaMemcpyAsync(h_lo_top_vals, d_lo_top_vals, 15 * 16 * sizeof(float), cudaMemcpyDeviceToHost, st);
      cudaMemcpyAsync(h_lo_top_ids, d_lo_top_ids, 15 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    }
  }

  void wait_h_in() {
    if (h_in_pending && h_in_ev) {
      cudaEventSynchronize(h_in_ev);
      h_in_pending = false;
    }
  }

  void copy_bytes_between_stages(int src_s, const void* src, int dst_s, void* dst, size_t bytes, bool use_p2p) {
    if (bytes == 0) return;
    auto& S = stages[src_s];
    auto& D = stages[dst_s];
    if (S.dev_id == D.dev_id) {
      cudaSetDevice(D.dev_id);
      cudaStreamWaitEvent(D.stream, S.done_ev, 0);
      cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, D.stream);
    } else if (use_p2p && !pp_force_bounce) {
      cudaSetDevice(D.dev_id);
      cudaStreamWaitEvent(D.stream, S.done_ev, 0);
      cudaMemcpyPeerAsync(dst, D.dev_id, src, S.dev_id, bytes, D.stream);
    } else {
      cudaSetDevice(S.dev_id);
      cudaMemcpyAsync(h_pp_bounce, src, bytes, cudaMemcpyDeviceToHost, S.stream);
      cudaStreamSynchronize(S.stream);
      cudaSetDevice(D.dev_id);
      cudaMemcpyAsync(dst, h_pp_bounce, bytes, cudaMemcpyHostToDevice, D.stream);
      cudaStreamSynchronize(D.stream);
    }
  }

  void copy_x_between_stages(int src_s, const __nv_bfloat16* src, int dst_s, __nv_bfloat16* dst, int rows, bool use_p2p) {
    copy_bytes_between_stages(src_s, src, dst_s, dst, size_t(rows) * mc.hidden_size * sizeof(__nv_bfloat16), use_p2p);
  }

  void copy_tap_to_stage0(int src_s, const __nv_bfloat16* src_contig, int global_slot, int M) {
    if (M <= 0) return;
    size_t width_b = size_t(mc.hidden_size) * sizeof(__nv_bfloat16);
    size_t dst_pitch = size_t(5 * mc.hidden_size) * sizeof(__nv_bfloat16);
    size_t bytes = size_t(M) * width_b;
    __nv_bfloat16* dst = tapped + size_t(global_slot) * mc.hidden_size;
    auto& S = stages[src_s];
    auto& D0 = stages[0];
    if (src_s == 0) {
      cudaSetDevice(D0.dev_id);
      cudaMemcpy2DAsync(dst, dst_pitch, src_contig, width_b, width_b, M, cudaMemcpyDeviceToDevice, D0.stream);
    } else if (S.dev_id == D0.dev_id) {
      cudaSetDevice(D0.dev_id);
      cudaStreamWaitEvent(D0.stream, S.done_ev, 0);
      cudaMemcpy2DAsync(dst, dst_pitch, src_contig, width_b, width_b, M, cudaMemcpyDeviceToDevice, D0.stream);
    } else if (S.can_p2p_zero && !pp_force_bounce && d_pp_tap_recv) {
      cudaSetDevice(D0.dev_id);
      cudaStreamWaitEvent(D0.stream, S.done_ev, 0);
      cudaMemcpyPeerAsync(d_pp_tap_recv, D0.dev_id, src_contig, S.dev_id, bytes, D0.stream);
      cudaMemcpy2DAsync(dst, dst_pitch, d_pp_tap_recv, width_b, width_b, M, cudaMemcpyDeviceToDevice, D0.stream);
    } else {
      cudaSetDevice(S.dev_id);
      cudaMemcpyAsync(h_pp_bounce, src_contig, bytes, cudaMemcpyDeviceToHost, S.stream);
      cudaStreamSynchronize(S.stream);
      cudaSetDevice(D0.dev_id);
      cudaMemcpy2DAsync(dst, dst_pitch, h_pp_bounce, width_b, width_b, M, cudaMemcpyHostToDevice, D0.stream);
      cudaStreamSynchronize(D0.stream);
    }
  }

  void copy_tidal_between_stages(int src_s, int dst_s, bool use_p2p) {
    auto& S = stages[src_s];
    auto& D = stages[dst_s];
    if (!S.d_tidal_sel || !D.d_tidal_sel) return;
    size_t sel_b = size_t(mc.num_kv_heads) * tidal_max_sel * sizeof(int32_t);
    size_t cnt_b = size_t(mc.num_kv_heads) * sizeof(int32_t);
    if (S.dev_id == D.dev_id) {
      cudaSetDevice(D.dev_id);
      cudaStreamWaitEvent(D.stream, S.done_ev, 0);
      cudaMemcpyAsync(D.d_tidal_sel, S.d_tidal_sel, sel_b, cudaMemcpyDeviceToDevice, D.stream);
      cudaMemcpyAsync(D.d_tidal_cnt, S.d_tidal_cnt, cnt_b, cudaMemcpyDeviceToDevice, D.stream);
    } else if (use_p2p && !pp_force_bounce) {
      cudaSetDevice(D.dev_id);
      cudaStreamWaitEvent(D.stream, S.done_ev, 0);
      cudaMemcpyPeerAsync(D.d_tidal_sel, D.dev_id, S.d_tidal_sel, S.dev_id, sel_b, D.stream);
      cudaMemcpyPeerAsync(D.d_tidal_cnt, D.dev_id, S.d_tidal_cnt, S.dev_id, cnt_b, D.stream);
    } else {
      cudaSetDevice(S.dev_id);
      cudaMemcpyAsync(h_pp_tidal_sel, S.d_tidal_sel, sel_b, cudaMemcpyDeviceToHost, S.stream);
      cudaMemcpyAsync(h_pp_tidal_cnt, S.d_tidal_cnt, cnt_b, cudaMemcpyDeviceToHost, S.stream);
      cudaStreamSynchronize(S.stream);
      cudaSetDevice(D.dev_id);
      cudaMemcpyAsync(D.d_tidal_sel, h_pp_tidal_sel, sel_b, cudaMemcpyHostToDevice, D.stream);
      cudaMemcpyAsync(D.d_tidal_cnt, h_pp_tidal_cnt, cnt_b, cudaMemcpyHostToDevice, D.stream);
      cudaStreamSynchronize(D.stream);
    }
  }

  cudaError_t run_target_pp(
      const int32_t* toks, int M, int start_pos, bool need_all_logits, bool slot0_prefetched,
      const int32_t* tree_pos_opt, const uint64_t* tree_mask_opt,
      bool want_topk64, bool tap_all, bool skip_lm_head,
      const std::vector<EmbedOverlay>* overlays_opt,
      bool prefetch_next) {
    (void)slot0_prefetched;
    (void)prefetch_next;
    wait_h_in();
    embed_rows_cpu(embed_q, embed_s, toks, M, true, embed_w_pts, mc.vocab_size, mc.hidden_size, mc.norm_eps, h_embed);
    if (tree_pos_opt) {
      std::memcpy(h_pos, tree_pos_opt, M * sizeof(int32_t));
    } else {
      for (int m = 0; m < M; ++m) h_pos[m] = start_pos + m;
    }
    if (tree_mask_opt) {
      std::memcpy(h_tree_mask, tree_mask_opt, M * sizeof(uint64_t));
    }
    bool nvfp4_kv = (cfg.kv_dtype == 1 || cfg.kv_dtype == 2);
    int kv_slot_base = tree_mask_opt ? start_pos : -1;
    bool use_tidal_step = cfg.use_tidal && (stages[0].d_tidal_scores != nullptr) && ((start_pos + M) > 16384);
    bool want_taps = (need_all_logits || M <= kMaxM || tap_all);
    h_tgt_step[0] = kv_slot_base;
    h_tgt_step[1] = start_pos;
    h_tgt_step[2] = (start_pos + M + 63) / 64;

    auto splits_for = [M](int span) -> int {
      if (M > 16) return (span <= 64) ? 2 : ((span <= 256) ? 4 : ((span <= 2048) ? 6 : 8));
      return (span <= 64) ? 2 : ((span <= 128) ? 4 : ((span <= 512) ? 8 : ((span <= 2048) ? 12 : 16)));
    };
    int swa_splits = splits_for(std::min(start_pos + M, mc.sliding_window));
    int global_splits = use_tidal_step
        ? (tree_mask_opt ? ((M > 16) ? 8 : 16) : ((start_pos + M <= 8192) ? 16 : 32))
        : splits_for(start_pos + M);

    const int n_stages = static_cast<int>(stages.size());
    cudaSetDevice(stages[0].dev_id);
    cudaMemcpyAsync(stages[0].x, h_embed, size_t(M) * mc.hidden_size * 2, cudaMemcpyHostToDevice, stages[0].stream);
    if (overlays_opt && !tree_pos_opt) {
      for (const auto& ov : *overlays_opt) {
        int lo = std::max(start_pos, ov.start);
        int hi = std::min(start_pos + M, ov.start + ov.len);
        if (hi > lo) {
          cudaMemcpyAsync(
              stages[0].x + size_t(lo - start_pos) * mc.hidden_size,
              ov.dev + size_t(lo - ov.start) * mc.hidden_size,
              size_t(hi - lo) * mc.hidden_size * 2,
              cudaMemcpyDeviceToDevice, stages[0].stream);
        }
      }
    }
    if (!skip_lm_head && h_in_ev && !tree_mask_opt && overlays_opt) {
      // keep existing semantics
    }

    bool any_offload_s0 = (!offloaded_ids.empty() || !offloaded_gu_ids.empty());
    bool prev_sent_fp8 = false;
    for (int s = 0; s < n_stages; ++s) {
      auto& st = stages[s];
      cudaSetDevice(st.dev_id);
      bool stage_has_offload = (s == 0 && any_offload_s0);
      bool can_graph_stage =
          !overlays_opt && nvfp4_kv && (M <= kMaxM) &&
          (st.d_tgt_step != nullptr) && (h_tgt_step != nullptr) &&
          (target_graph_mode >= 2 || (target_graph_mode == 1 && !stage_has_offload));
      bool is_last_stage = (s + 1 == n_stages);
      bool fuse_fp8_out = (!is_last_stage) && st.has_w4a8 && stages[s + 1].has_w4a8 &&
                          (st.qkv_mode != MarlinMode::W4A4) && (stages[s + 1].qkv_mode != MarlinMode::W4A4) &&
                          (st.boundary_next_qkv_norm != nullptr);
      bool skip_init_norm = prev_sent_fp8;
      bool write_final_res = (!is_last_stage) || (!skip_lm_head);
      uint64_t gkey = uint64_t(M)
                    | (uint64_t(tree_mask_opt != nullptr) << 8)
                    | (uint64_t(use_tidal_step) << 9)
                    | (uint64_t(want_taps) << 10)
                    | (uint64_t(write_final_res) << 11)
                    | (uint64_t(swa_splits) << 12)
                    | (uint64_t(global_splits) << 20)
                    | (uint64_t(fuse_fp8_out) << 28)
                    | (uint64_t(skip_init_norm) << 29)
                    | (uint64_t(s) << 32);

      auto emit_stage_body = [&](bool graph_mode) -> cudaError_t {
        cudaMemcpyAsync(st.d_pos, h_pos, M * 4, cudaMemcpyHostToDevice, st.stream);
        if (tree_mask_opt) {
          cudaMemcpyAsync(st.d_tree_mask, h_tree_mask, M * sizeof(uint64_t), cudaMemcpyHostToDevice, st.stream);
        }
        if (graph_mode) {
          cudaMemcpyAsync(st.d_tgt_step, h_tgt_step, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st.stream);
        }
        if (graph_mode && stage_has_offload) {
          cudaEventRecord(tgt_graph_fork_ev, st.stream);
          cudaStreamWaitEvent(dma_stream, tgt_graph_fork_ev, 0);
        }
        int next_off = 0, next_gu = 0, cur_off = 0, cur_gu = 0;
        if (s == 0) {
          int pf_gu_mask = graph_mode ? 0 : prefetched_gu_mask;
          int pf_dn_mask = graph_mode ? 0 : prefetched_down_mask;
          if (!graph_mode) { prefetched_gu_mask = 0; prefetched_down_mask = 0; }
          if (!offloaded_gu_ids.empty()) {
            if (!(pf_gu_mask & 1)) prefetch_gu(0, 0, graph_mode, graph_mode);
            next_gu = 1;
          }
          if (!offloaded_ids.empty()) {
            if (!(pf_dn_mask & 1)) prefetch_down(0, 0, graph_mode, graph_mode);
            next_off = 1;
            if (offloaded_ids.size() > 1 && offloaded_gu_ids.empty()) {
              if (!(pf_dn_mask & 2)) prefetch_down(1, 1, graph_mode, graph_mode);
              next_off = 2;
            }
          }
          if (!offloaded_gu_ids.empty()) {
            if (offloaded_gu_ids.size() > 1) {
              if (!(pf_gu_mask & 2)) prefetch_gu(1, 1, graph_mode, graph_mode);
              next_gu = 2;
            }
            if (offloaded_ids.size() > 1) {
              if (!(pf_dn_mask & 2)) prefetch_down(1, 1, graph_mode, graph_mode);
              next_off = 2;
            }
          }
        }
        bool use_qkv_a4_here = (st.qkv_mode == MarlinMode::W4A4);
        bool w4a16_f16_prefill = (!st.has_w4a8 && get_marlin_prefill_f16acc_enabled() && M >= 128);
        if (skip_init_norm) {
          // Pre-fused residual + RMSNorm + FP8 quantization already transferred from stage s-1 (bit-exact!).
        } else if (use_qkv_a4_here) {
          marlin_res_rmsnorm_to_nvfp4(st.x, nullptr, layers[st.layer_start].qkv_norm, true, mc.norm_eps, st.d_prefill_ags, nullptr, st.a_fp4, st.a_fp4_sc, M, mc.hidden_size, st.stream);
        } else if (st.has_w4a8) {
          marlin_res_rmsnorm_to_fp8(st.x, nullptr, layers[st.layer_start].qkv_norm, true, mc.norm_eps, nullptr, st.a_fp8, st.a_fp8_sc, M, mc.hidden_size, st.stream);
        } else {
          post_norm_res_add_rmsnorm_bf16_fp32w(st.x, nullptr, nullptr, layers[st.layer_start].qkv_norm, nullptr, st.o_out, nullptr, 0, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, st.stream, w4a16_f16_prefill);
        }
        bool sdpa_out_f16 = (nvfp4_kv && st.o_mode == MarlinMode::W4A16 &&
                             ((get_marlin_prefill_f16acc_enabled() && M >= 128 && !tree_mask_opt && M > 16) ||
                              M <= 64));
        const int32_t* d_kv_slot_opt = graph_mode ? (st.d_tgt_step + 0) : nullptr;
        const int32_t* d_tree_base_opt = graph_mode ? (st.d_tgt_step + 1) : nullptr;
        const int32_t* d_n_blks_opt = graph_mode ? (st.d_tgt_step + 2) : nullptr;
        bool qkv_prev_a4 = use_qkv_a4_here;

        for (int i = st.layer_start; i < st.layer_end; ++i) {
          const auto& L = layers[i];
          if (qkv_prev_a4) {
            marlin_w4a4_linear(st.a_fp4, st.a_fp4_sc, st.d_prefill_ags, reinterpret_cast<const uint4*>(L.qkv.b), reinterpret_cast<const uint4*>(L.qkv.s), L.qkv.w_pts, false, st.qkv_out, M, mc.qkv_out_dim(), mc.hidden_size, st.stream, L.qkv.s_base);
          } else if (st.has_w4a8) {
            marlin_w4a8_linear(st.a_fp8, st.a_fp8_sc, reinterpret_cast<const uint4*>(L.qkv.b), reinterpret_cast<const uint4*>(L.qkv.s), L.qkv.w_pts, false, st.qkv_out, M, mc.qkv_out_dim(), mc.hidden_size, st.stream, L.qkv.s_base);
          } else if (w4a16_f16_prefill) {
            marlin_w4a16_linear_f16(reinterpret_cast<const __half*>(st.o_out), reinterpret_cast<const uint4*>(L.qkv.b), reinterpret_cast<const uint4*>(L.qkv.s), L.qkv.w_pts, false, st.qkv_out, M, mc.qkv_out_dim(), mc.hidden_size, st.stream, L.qkv.s_base);
          } else {
            marlin_w4a16_linear(st.o_out, reinterpret_cast<const uint4*>(L.qkv.b), reinterpret_cast<const uint4*>(L.qkv.s), L.qkv.w_pts, false, st.qkv_out, M, mc.qkv_out_dim(), mc.hidden_size, st.stream, L.qkv.s_base);
          }
          if (nvfp4_kv) {
            int win = L.is_global ? 0 : mc.sliding_window;
            cudaError_t ae = qk_norm_rope_kv_write_nvfp4(st.qkv_out, st.d_pos, L.inv_freq, !L.is_global, !L.is_global, L.cache_cap, st.q_rot, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, M, st.stream, kv_slot_base, d_kv_slot_opt);
            if (ae != cudaSuccess) return ae;
            bool use_tidal_here = L.is_global && use_tidal_step;
            if (tree_mask_opt) {
              int min_p = (win > 0) ? std::max(0, start_pos - win + 1) : 0;
              if (use_tidal_here && is_tidal_anchor_layer(i)) {
                int n_blks = (start_pos + M + 63) / 64;
                ae = tidal_clear_scores(st.d_tidal_scores, mc.num_kv_heads * tidal_max_blocks, st.stream);
                if (ae == cudaSuccess) ae = sdpa_og_nvfp4_tree(st.q_rot, st.qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, st.d_pos, st.d_tree_mask, start_pos, false, L.cache_cap, 0, 0, start_pos + M - 1, st.d_kv_tmp_acc, st.d_kv_tmp_ml, st.d_tidal_scores, tidal_max_blocks, nullptr, nullptr, 0, st.attn_out, M, st.stream, d_tree_base_opt, sdpa_out_f16);
                if (ae == cudaSuccess) ae = tidal_select_blocks(st.d_tidal_scores, n_blks, tidal_max_blocks, 4, 16, cfg.tidal_topk, st.d_tidal_sel, st.d_tidal_cnt, tidal_max_sel, st.stream, d_n_blks_opt);
              } else if (use_tidal_here) {
                ae = sdpa_og_nvfp4_tree(st.q_rot, st.qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, st.d_pos, st.d_tree_mask, start_pos, false, L.cache_cap, 0, 0, start_pos + M - 1, st.d_kv_tmp_acc, st.d_kv_tmp_ml, nullptr, 0, st.d_tidal_sel, st.d_tidal_cnt, tidal_max_sel, st.attn_out, M, st.stream, d_tree_base_opt, sdpa_out_f16);
              } else {
                ae = sdpa_og_nvfp4_tree(st.q_rot, st.qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, st.d_pos, st.d_tree_mask, start_pos, !L.is_global, L.cache_cap, win, min_p, start_pos + M - 1, st.d_kv_tmp_acc, st.d_kv_tmp_ml, nullptr, 0, nullptr, nullptr, 0, st.attn_out, M, st.stream, d_tree_base_opt, sdpa_out_f16);
              }
            } else if (M > 16) {
              if (use_tidal_here && tidal_prefill && is_tidal_anchor_layer(i)) {
                int n_blks = (start_pos + M + 63) / 64;
                int local_blks = (M + 63) / 64 + 16;
                if (tidal_prescore && M >= 128 && (start_pos + M) > 16384 && n_blks > 4 + local_blks + cfg.tidal_topk) {
                  int n_score = n_blks - local_blks;
                  ae = tidal_prescore_nvfp4_stride4(st.q_rot, L.k_q_cache, L.k_s_cache, L.cache_cap, n_score, st.d_tidal_scores, tidal_max_blocks, M, st.stream);
                  if (ae == cudaSuccess) ae = tidal_select_blocks(st.d_tidal_scores, n_blks, tidal_max_blocks, 4, local_blks, cfg.tidal_topk, st.d_tidal_sel, st.d_tidal_cnt, tidal_max_sel, st.stream);
                  if (ae == cudaSuccess) ae = sdpa_prefill_og_nvfp4_tidal(st.q_rot, st.qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, st.d_pos, L.cache_cap, nullptr, 0, st.d_tidal_sel, st.d_tidal_cnt, tidal_max_sel, st.attn_out, M, st.stream, sdpa_out_f16);
                } else {
                  ae = tidal_clear_scores(st.d_tidal_scores, mc.num_kv_heads * tidal_max_blocks, st.stream);
                  if (ae == cudaSuccess) ae = sdpa_prefill_og_nvfp4_tidal(st.q_rot, st.qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, st.d_pos, L.cache_cap, st.d_tidal_scores, tidal_max_blocks, nullptr, nullptr, 0, st.attn_out, M, st.stream, sdpa_out_f16);
                  if (ae == cudaSuccess) ae = tidal_select_blocks(st.d_tidal_scores, n_blks, tidal_max_blocks, 4, local_blks, cfg.tidal_topk, st.d_tidal_sel, st.d_tidal_cnt, tidal_max_sel, st.stream);
                }
              } else if (use_tidal_here && tidal_prefill) {
                ae = sdpa_prefill_og_nvfp4_tidal(st.q_rot, st.qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, st.d_pos, L.cache_cap, nullptr, 0, st.d_tidal_sel, st.d_tidal_cnt, tidal_max_sel, st.attn_out, M, st.stream, sdpa_out_f16);
              } else {
                int min_p = (win > 0) ? std::max(0, start_pos - win + 1) : 0;
                ae = sdpa_og_nvfp4(st.q_rot, st.qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, st.d_pos, !L.is_global, L.cache_cap, win, min_p, start_pos + M - 1, st.d_kv_tmp_acc, st.d_kv_tmp_ml, st.attn_out, M, st.stream, sdpa_out_f16);
              }
            } else if (use_tidal_here && is_tidal_anchor_layer(i)) {
              int n_blks = (start_pos + M + 63) / 64;
              ae = tidal_clear_scores(st.d_tidal_scores, mc.num_kv_heads * tidal_max_blocks, st.stream);
              if (ae == cudaSuccess) ae = sdpa_og_nvfp4_tidal(st.q_rot, st.qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, st.d_pos, L.cache_cap, 0, start_pos + M - 1, st.d_kv_tmp_acc, st.d_kv_tmp_ml, st.d_tidal_scores, tidal_max_blocks, nullptr, nullptr, 0, st.attn_out, M, st.stream, sdpa_out_f16);
              if (ae == cudaSuccess) ae = tidal_select_blocks(st.d_tidal_scores, n_blks, tidal_max_blocks, 4, 16, cfg.tidal_topk, st.d_tidal_sel, st.d_tidal_cnt, tidal_max_sel, st.stream, d_n_blks_opt);
            } else if (use_tidal_here) {
              ae = sdpa_og_nvfp4_tidal(st.q_rot, st.qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, st.d_pos, L.cache_cap, 0, start_pos + M - 1, st.d_kv_tmp_acc, st.d_kv_tmp_ml, nullptr, 0, st.d_tidal_sel, st.d_tidal_cnt, tidal_max_sel, st.attn_out, M, st.stream, sdpa_out_f16);
            } else {
              int min_p = (win > 0) ? std::max(0, start_pos - win + 1) : 0;
              ae = sdpa_og_nvfp4(st.q_rot, st.qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, st.d_pos, !L.is_global, L.cache_cap, win, min_p, start_pos + M - 1, st.d_kv_tmp_acc, st.d_kv_tmp_ml, st.attn_out, M, st.stream, sdpa_out_f16);
            }
            if (ae != cudaSuccess) return ae;
          } else {
            qk_norm_rope_kv_write_bf16(st.qkv_out, st.d_pos, L.inv_freq, !L.is_global, !L.is_global, L.cache_cap, st.q_rot, L.k_cache, L.v_cache, M, st.stream);
            sdpa_dense_og_bf16(st.q_rot, st.qkv_out, L.k_cache, L.v_cache, st.d_pos, !L.is_global, L.cache_cap, L.is_global ? 0 : mc.sliding_window, st.attn_out, M, st.stream);
          }
          if (st.o_mode == MarlinMode::W4A4) {
            quant_bf16_to_nvfp4(st.attn_out, st.d_prefill_ags, st.a_fp4, st.a_fp4_sc, M, mc.q_dim(), st.stream);
            marlin_w4a4_linear(st.a_fp4, st.a_fp4_sc, st.d_prefill_ags, reinterpret_cast<const uint4*>(L.o.b), reinterpret_cast<const uint4*>(L.o.s), L.o.w_pts, false, st.o_out, M, mc.hidden_size, mc.q_dim(), st.stream, L.o.s_base);
          } else if (st.o_mode == MarlinMode::W4A8) {
            quant_fp8_rowwise_bf16(st.attn_out, st.a_fp8, st.a_fp8_sc, M, mc.q_dim(), st.stream);
            marlin_w4a8_linear(st.a_fp8, st.a_fp8_sc, reinterpret_cast<const uint4*>(L.o.b), reinterpret_cast<const uint4*>(L.o.s), L.o.w_pts, false, st.o_out, M, mc.hidden_size, mc.q_dim(), st.stream, L.o.s_base);
          } else if (sdpa_out_f16) {
            marlin_w4a16_linear_f16(reinterpret_cast<const __half*>(st.attn_out), reinterpret_cast<const uint4*>(L.o.b), reinterpret_cast<const uint4*>(L.o.s), L.o.w_pts, false, st.o_out, M, mc.hidden_size, mc.q_dim(), st.stream, L.o.s_base);
          } else {
            marlin_w4a16_linear(st.attn_out, reinterpret_cast<const uint4*>(L.o.b), reinterpret_cast<const uint4*>(L.o.s), L.o.w_pts, false, st.o_out, M, mc.hidden_size, mc.q_dim(), st.stream, L.o.s_base);
          }
          const uint8_t *gu_b = L.gate_up.b, *gu_s = L.gate_up.s;
          const uint8_t *dn_b = L.down.b, *dn_s = L.down.s;
          int slot = -1, gu_slot = -1;
          if (st.has_w4a4) {
            post_norm_res_add_rmsnorm_to_nvfp4_fp32w(st.o_out, st.x, L.post_attn_norm, L.mlp_norm, st.x, L.gate_up.a_gs, st.a_fp4, st.a_fp4_sc, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, st.stream);
            if (L.gu_offloaded) {
              gu_slot = cur_gu & 1;
              cudaStreamWaitEvent(st.stream, graph_mode ? g_gu_ready_ev[gu_slot] : gu_slots[gu_slot].ready_ev, 0);
              gu_b = gu_slots[gu_slot].dn_b; gu_s = gu_slots[gu_slot].dn_s;
            }
            marlin_w4a4_gate_up_swiglu_nvfp4(st.a_fp4, st.a_fp4_sc, L.gate_up.a_gs, reinterpret_cast<const uint4*>(gu_b), reinterpret_cast<const uint4*>(gu_s), L.gate_up.w_pts, false, L.down.a_gs, st.mid_fp4, st.mid_fp4_sc, M, mc.ffn_dim, mc.hidden_size, st.stream, L.gate_up.s_base);
            if (L.gu_offloaded) {
              cudaEventRecord(graph_mode ? g_gu_done_ev[gu_slot] : gu_slots[gu_slot].done_ev, st.stream);
              if (next_gu < static_cast<int>(offloaded_gu_ids.size())) { prefetch_gu(next_gu, next_gu & 1, graph_mode, false); ++next_gu; }
              ++cur_gu;
            }
            if (L.offloaded) {
              slot = cur_off & 1;
              cudaStreamWaitEvent(st.stream, graph_mode ? g_dn_ready_ev[slot] : slots[slot].ready_ev, 0);
              dn_b = slots[slot].dn_b; dn_s = slots[slot].dn_s;
            }
            marlin_w4a4_linear(st.mid_fp4, st.mid_fp4_sc, L.down.a_gs, reinterpret_cast<const uint4*>(dn_b), reinterpret_cast<const uint4*>(dn_s), L.down.w_pts, false, st.mlp_out, M, mc.hidden_size, mc.ffn_dim, st.stream, L.down.s_base);
          } else if (st.has_w4a8) {
            post_norm_res_add_rmsnorm_to_fp8_fp32w(st.o_out, st.x, L.post_attn_norm, L.mlp_norm, st.x, nullptr, 0, st.a_fp8, st.a_fp8_sc, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, st.stream);
            if (L.gu_offloaded) {
              gu_slot = cur_gu & 1;
              cudaStreamWaitEvent(st.stream, graph_mode ? g_gu_ready_ev[gu_slot] : gu_slots[gu_slot].ready_ev, 0);
              gu_b = gu_slots[gu_slot].dn_b; gu_s = gu_slots[gu_slot].dn_s;
            }
            marlin_w4a8_linear(st.a_fp8, st.a_fp8_sc, reinterpret_cast<const uint4*>(gu_b), reinterpret_cast<const uint4*>(gu_s), L.gate_up.w_pts, false, st.dgu, M, 2 * mc.ffn_dim, mc.hidden_size, st.stream, L.gate_up.s_base);
            if (L.gu_offloaded) {
              cudaEventRecord(graph_mode ? g_gu_done_ev[gu_slot] : gu_slots[gu_slot].done_ev, st.stream);
              if (next_gu < static_cast<int>(offloaded_gu_ids.size())) { prefetch_gu(next_gu, next_gu & 1, graph_mode, false); ++next_gu; }
              ++cur_gu;
            }
            swiglu_interleaved16_quant_fp8(st.dgu, st.a_fp8, st.a_fp8_sc, M, mc.ffn_dim, st.stream);
            if (L.offloaded) {
              slot = cur_off & 1;
              cudaStreamWaitEvent(st.stream, graph_mode ? g_dn_ready_ev[slot] : slots[slot].ready_ev, 0);
              dn_b = slots[slot].dn_b; dn_s = slots[slot].dn_s;
            }
            marlin_w4a8_linear(st.a_fp8, st.a_fp8_sc, reinterpret_cast<const uint4*>(dn_b), reinterpret_cast<const uint4*>(dn_s), L.down.w_pts, false, st.mlp_out, M, mc.hidden_size, mc.ffn_dim, st.stream, L.down.s_base);
          } else {
            post_norm_res_add_rmsnorm_bf16_fp32w(st.o_out, st.x, L.post_attn_norm, L.mlp_norm, st.x, st.o_out, nullptr, 0, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, st.stream, w4a16_f16_prefill);
            if (L.gu_offloaded) {
              gu_slot = cur_gu & 1;
              cudaStreamWaitEvent(st.stream, graph_mode ? g_gu_ready_ev[gu_slot] : gu_slots[gu_slot].ready_ev, 0);
              gu_b = gu_slots[gu_slot].dn_b; gu_s = gu_slots[gu_slot].dn_s;
            }
            if (w4a16_f16_prefill) {
              marlin_w4a16_linear_f16(reinterpret_cast<const __half*>(st.o_out), reinterpret_cast<const uint4*>(gu_b), reinterpret_cast<const uint4*>(gu_s), L.gate_up.w_pts, false, st.dgu, M, 2 * mc.ffn_dim, mc.hidden_size, st.stream, L.gate_up.s_base);
            } else {
              marlin_w4a16_linear(st.o_out, reinterpret_cast<const uint4*>(gu_b), reinterpret_cast<const uint4*>(gu_s), L.gate_up.w_pts, false, st.dgu, M, 2 * mc.ffn_dim, mc.hidden_size, st.stream, L.gate_up.s_base);
            }
            if (L.gu_offloaded) {
              cudaEventRecord(graph_mode ? g_gu_done_ev[gu_slot] : gu_slots[gu_slot].done_ev, st.stream);
              if (next_gu < static_cast<int>(offloaded_gu_ids.size())) { prefetch_gu(next_gu, next_gu & 1, graph_mode, false); ++next_gu; }
              ++cur_gu;
            }
            swiglu_interleaved16_bf16(st.dgu, st.dmid, M, mc.ffn_dim, st.stream, w4a16_f16_prefill);
            if (L.offloaded) {
              slot = cur_off & 1;
              cudaStreamWaitEvent(st.stream, graph_mode ? g_dn_ready_ev[slot] : slots[slot].ready_ev, 0);
              dn_b = slots[slot].dn_b; dn_s = slots[slot].dn_s;
            }
            if (w4a16_f16_prefill) {
              marlin_w4a16_linear_f16(reinterpret_cast<const __half*>(st.dmid), reinterpret_cast<const uint4*>(dn_b), reinterpret_cast<const uint4*>(dn_s), L.down.w_pts, false, st.mlp_out, M, mc.hidden_size, mc.ffn_dim, st.stream, L.down.s_base);
            } else {
              marlin_w4a16_linear(st.dmid, reinterpret_cast<const uint4*>(dn_b), reinterpret_cast<const uint4*>(dn_s), L.down.w_pts, false, st.mlp_out, M, mc.hidden_size, mc.ffn_dim, st.stream, L.down.s_base);
            }
          }
          if (L.offloaded) {
            cudaEventRecord(graph_mode ? g_dn_done_ev[slot] : slots[slot].done_ev, st.stream);
            if (next_off < static_cast<int>(offloaded_ids.size())) {
              prefetch_down(next_off, next_off & 1, graph_mode, false); ++next_off;
            }
            ++cur_off;
          }

          if (i + 1 < st.layer_end) {
            __nv_bfloat16* tap_dst = nullptr;
            int tap_stride = 5 * mc.hidden_size;
            if (want_taps && is_tap[i + 1]) {
              if (s == 0) {
                tap_dst = tapped + size_t(tap_slot[i + 1]) * mc.hidden_size;
                tap_stride = 5 * mc.hidden_size;
              } else {
                int lidx = st.local_tap_idx[i + 1];
                if (lidx >= 0) {
                  tap_dst = st.stage_tapped + size_t(lidx) * size_t(tap_cap) * mc.hidden_size;
                  tap_stride = mc.hidden_size;
                }
              }
            }
            if (use_qkv_a4_here) {
              if (tap_dst) {
                post_norm_res_add_rmsnorm_to_fp8_fp32w(st.mlp_out, st.x, L.post_ffn_norm, layers[i + 1].qkv_norm, st.x, tap_dst, tap_stride, st.a_fp8, st.a_fp8_sc, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, st.stream);
                marlin_res_rmsnorm_to_nvfp4(st.x, nullptr, layers[i + 1].qkv_norm, true, mc.norm_eps, st.d_prefill_ags, nullptr, st.a_fp4, st.a_fp4_sc, M, mc.hidden_size, st.stream);
              } else {
                post_norm_res_add_rmsnorm_to_nvfp4_fp32w(st.mlp_out, st.x, L.post_ffn_norm, layers[i + 1].qkv_norm, st.x, st.d_prefill_ags, st.a_fp4, st.a_fp4_sc, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, st.stream);
              }
              qkv_prev_a4 = true;
            } else if (st.has_w4a8) {
              post_norm_res_add_rmsnorm_to_fp8_fp32w(st.mlp_out, st.x, L.post_ffn_norm, layers[i + 1].qkv_norm, st.x, tap_dst, tap_stride, st.a_fp8, st.a_fp8_sc, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, st.stream);
              qkv_prev_a4 = false;
            } else {
              post_norm_res_add_rmsnorm_bf16_fp32w(st.mlp_out, st.x, L.post_ffn_norm, layers[i + 1].qkv_norm, st.x, st.o_out, tap_dst, tap_stride, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, st.stream, w4a16_f16_prefill);
              qkv_prev_a4 = false;
            }
          } else if (fuse_fp8_out) {
            post_norm_res_add_rmsnorm_to_fp8_fp32w(st.mlp_out, st.x, L.post_ffn_norm, st.boundary_next_qkv_norm, st.x, nullptr, 0, st.a_fp8, st.a_fp8_sc, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, st.stream);
          } else if (write_final_res) {
            post_norm_res_add_fp32w(st.mlp_out, st.x, L.post_ffn_norm, st.x, M, mc.hidden_size, mc.post_norm_eps, st.stream);
          }
        }
        if (graph_mode && stage_has_offload) {
          cudaEventRecord(tgt_graph_join_ev, dma_stream);
          cudaStreamWaitEvent(st.stream, tgt_graph_join_ev, 0);
        }
        return cudaGetLastError();
      };

      if (can_graph_stage) {
        auto git = st.stage_graphs.find(gkey);
        if (git != st.stage_graphs.end()) {
          cudaError_t le = cudaGraphLaunch(git->second, st.stream);
          if (le != cudaSuccess) { cudaSetDevice(stages[0].dev_id); return le; }
        } else if (st.stage_graph_seen.count(gkey) && st.stage_graphs.size() < 64) {
          cudaGraph_t gr = nullptr;
          cudaError_t ce = cudaStreamBeginCapture(st.stream, cudaStreamCaptureModeThreadLocal);
          if (ce == cudaSuccess) {
            ce = emit_stage_body(true);
            cudaError_t ee = cudaStreamEndCapture(st.stream, &gr);
            if (ce == cudaSuccess) ce = ee;
          }
          cudaGraphExec_t exec = nullptr;
          if (ce == cudaSuccess && gr) {
            ce = cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
          }
          if (gr) cudaGraphDestroy(gr);
          if (ce == cudaSuccess && exec) {
            st.stage_graphs.emplace(gkey, exec);
            cudaError_t le = cudaGraphLaunch(exec, st.stream);
            if (le != cudaSuccess) { cudaSetDevice(stages[0].dev_id); return le; }
          } else {
            std::fprintf(stderr, "smiddy_engine: stage %d CUDA graph capture failed (gkey=0x%llx): %s; falling back to eager\n",
                         s, static_cast<unsigned long long>(gkey), cudaGetErrorString(ce));
            target_graph_mode = 0;
            cudaError_t ee = emit_stage_body(false);
            if (ee != cudaSuccess) { cudaSetDevice(stages[0].dev_id); return ee; }
          }
        } else {
          st.stage_graph_seen.insert(gkey);
          cudaError_t ee = emit_stage_body(false);
          if (ee != cudaSuccess) { cudaSetDevice(stages[0].dev_id); return ee; }
        }
      } else {
        cudaError_t ee = emit_stage_body(false);
        if (ee != cudaSuccess) { cudaSetDevice(stages[0].dev_id); return ee; }
      }
      cudaEventRecord(st.done_ev, st.stream);

      if (s > 0 && want_taps) {
        for (size_t li = 0; li < st.local_taps.size(); ++li) {
          int gslot = st.local_taps[li].first;
          copy_tap_to_stage0(s, st.stage_tapped + li * size_t(tap_cap) * mc.hidden_size, gslot, M);
        }
      }
      if (!is_last_stage) {
        if (want_taps && is_tap[st.layer_end]) {
          copy_tap_to_stage0(s, st.x, tap_slot[st.layer_end], M);
        }
        if (use_tidal_step && st.exports_tidal_out) {
          copy_tidal_between_stages(s, s + 1, stages[s + 1].can_p2p_prev);
        }
        copy_x_between_stages(s, st.x, s + 1, stages[s + 1].x, M, stages[s + 1].can_p2p_prev);
        if (fuse_fp8_out) {
          copy_bytes_between_stages(s, st.a_fp8, s + 1, stages[s + 1].a_fp8, size_t(M) * mc.hidden_size, stages[s + 1].can_p2p_prev);
          copy_bytes_between_stages(s, st.a_fp8_sc, s + 1, stages[s + 1].a_fp8_sc, size_t(M) * sizeof(float), stages[s + 1].can_p2p_prev);
        }
        prev_sent_fp8 = fuse_fp8_out;
      } else {
        prev_sent_fp8 = false;
      }
    }

    if (skip_lm_head) {
      auto& last_s = stages[n_stages - 1];
      cudaSetDevice(last_s.dev_id);
      cudaError_t se = cudaStreamSynchronize(last_s.stream);
      cudaSetDevice(stages[0].dev_id);
      return se;
    }

    int rows_out = need_all_logits ? M : 1;
    auto& last_st = stages[n_stages - 1];
    const __nv_bfloat16* final_src = need_all_logits ? last_st.x : (last_st.x + size_t(M - 1) * mc.hidden_size);
    copy_x_between_stages(n_stages - 1, final_src, 0, stages[0].x, rows_out, last_st.can_p2p_zero);

    cudaSetDevice(stages[0].dev_id);
    if (has_w4a8) {
      marlin_res_rmsnorm_to_fp8(x, nullptr, output_norm, true, mc.norm_eps, nullptr, a_fp8, a_fp8_sc, rows_out, mc.hidden_size, stream);
    } else {
      post_norm_res_add_rmsnorm_bf16_fp32w(x, nullptr, nullptr, output_norm, nullptr, o_out, nullptr, 0, rows_out, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, stream);
    }
    if (use_split_head) {
      __nv_bfloat16* logits_lo = logits + size_t(rows_out) * lm_head_hi_n;
      marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(lm_head.b), reinterpret_cast<const uint4*>(lm_head.s), lm_head.w_pts, false, logits, rows_out, lm_head_hi_n, mc.hidden_size, stream, lm_head.s_base);
      marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(lm_head_lo.b), reinterpret_cast<const uint4*>(lm_head_lo.s), lm_head_lo.w_pts, false, logits_lo, rows_out, lm_head_lo_n, mc.hidden_size, stream, lm_head_lo.s_base);
      if (want_topk64) {
        topk64_bf16(logits, rows_out, lm_head_hi_n, lm_head_hi_n, d_tgt_top_vals, d_tgt_top_ids, stream);
        topk64_bf16(logits_lo, rows_out, lm_head_lo_valid, lm_head_lo_n, d_lo_top_vals, d_lo_top_ids, stream);
        cudaMemcpyAsync(h_tgt_top_vals, d_tgt_top_vals, size_t(rows_out) * 64 * 4, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_tgt_top_ids, d_tgt_top_ids, size_t(rows_out) * 64 * 4, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_lo_top_vals, d_lo_top_vals, size_t(rows_out) * 64 * 4, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_lo_top_ids, d_lo_top_ids, size_t(rows_out) * 64 * 4, cudaMemcpyDeviceToHost, stream);
      } else {
        argmax_bf16_pair_mapped(logits, lm_head_hi_n, lm_head_hi_n, logits_lo, lm_head_lo_valid, lm_head_lo_n, d_perm, rows_out, d_tgt_ids, stream);
        cudaMemcpyAsync(h_tgt_ids, d_tgt_ids, size_t(rows_out) * 4, cudaMemcpyDeviceToHost, stream);
      }
    } else {
      if (has_w4a8) {
        marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(lm_head.b), reinterpret_cast<const uint4*>(lm_head.s), lm_head.w_pts, false, logits, rows_out, mc.vocab_padded, mc.hidden_size, stream, lm_head.s_base);
      } else {
        marlin_w4a16_linear(o_out, reinterpret_cast<const uint4*>(lm_head.b), reinterpret_cast<const uint4*>(lm_head.s), lm_head.w_pts, false, logits, rows_out, mc.vocab_padded, mc.hidden_size, stream, lm_head.s_base);
      }
      if (want_topk64) {
        topk64_bf16(logits, rows_out, mc.vocab_size, mc.vocab_padded, d_tgt_top_vals, d_tgt_top_ids, stream);
        cudaMemcpyAsync(h_tgt_top_vals, d_tgt_top_vals, size_t(rows_out) * 64 * 4, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_tgt_top_ids, d_tgt_top_ids, size_t(rows_out) * 64 * 4, cudaMemcpyDeviceToHost, stream);
      } else {
        argmax_bf16(logits, rows_out, mc.vocab_size, mc.vocab_padded, d_tgt_ids, stream);
        cudaMemcpyAsync(h_tgt_ids, d_tgt_ids, size_t(rows_out) * 4, cudaMemcpyDeviceToHost, stream);
      }
    }
    cudaError_t _se = cudaStreamSynchronize(stream);
    if (_se == cudaSuccess && use_split_head && want_topk64) {
      float mv[64];
      int32_t mi[64];
      for (int r = 0; r < rows_out; ++r) {
        const float* hv = h_tgt_top_vals + size_t(r) * 64;
        const int32_t* hi = h_tgt_top_ids + size_t(r) * 64;
        const float* lv = h_lo_top_vals + size_t(r) * 64;
        const int32_t* li = h_lo_top_ids + size_t(r) * 64;
        int a = 0, b = 0;
        for (int k = 0; k < 64; ++k) {
          int32_t oi_a = h_perm[hi[a]];
          int32_t oi_b = h_perm[lm_head_hi_n + li[b]];
          if (hv[a] > lv[b] || (hv[a] == lv[b] && oi_a < oi_b)) {
            mv[k] = hv[a]; mi[k] = oi_a; ++a;
          } else {
            mv[k] = lv[b]; mi[k] = oi_b; ++b;
          }
        }
        std::memcpy(h_tgt_top_vals + size_t(r) * 64, mv, 64 * sizeof(float));
        std::memcpy(h_tgt_top_ids + size_t(r) * 64, mi, 64 * sizeof(int32_t));
      }
    }
    return _se;
  }

  cudaError_t run_target(
      const int32_t* toks, int M, int start_pos, bool need_all_logits, bool slot0_prefetched,
      const int32_t* tree_pos_opt = nullptr, const uint64_t* tree_mask_opt = nullptr,
      bool want_topk64 = false, bool tap_all = false, bool skip_lm_head = false,
      const std::vector<EmbedOverlay>* overlays_opt = nullptr,
      bool prefetch_next = false) {
    if (stages.size() > 1) {
      return run_target_pp(toks, M, start_pos, need_all_logits, slot0_prefetched,
                           tree_pos_opt, tree_mask_opt, want_topk64, tap_all,
                           skip_lm_head, overlays_opt, prefetch_next);
    }
    wait_h_in();
    embed_rows_cpu(embed_q, embed_s, toks, M, true, embed_w_pts, mc.vocab_size, mc.hidden_size, mc.norm_eps, h_embed);
    if (tree_pos_opt) {
      std::memcpy(h_pos, tree_pos_opt, M * sizeof(int32_t));
    } else {
      for (int m = 0; m < M; ++m) h_pos[m] = start_pos + m;
    }
    if (tree_mask_opt) {
      std::memcpy(h_tree_mask, tree_mask_opt, M * sizeof(uint64_t));
    }
    bool nvfp4_kv = (cfg.kv_dtype == 1 || cfg.kv_dtype == 2);
    int kv_slot_base = tree_mask_opt ? start_pos : -1;
    bool use_tidal_step = cfg.use_tidal && (d_tidal_scores != nullptr) && ((start_pos + M) > 16384);
    h_tgt_step[0] = kv_slot_base;
    h_tgt_step[1] = start_pos;
    h_tgt_step[2] = (start_pos + M + 63) / 64;

    bool can_graph = (target_graph_mode >= 2 || (target_graph_mode == 1 && offloaded_ids.size() <= 8 && offloaded_gu_ids.empty())) &&
                     need_all_logits && !skip_lm_head &&
                     !overlays_opt && nvfp4_kv && (M <= kMaxM) &&
                     (prefetched_down_mask == 0) && (prefetched_gu_mask == 0) &&
                     !slot0_prefetched && (d_tgt_step != nullptr) && (h_tgt_step != nullptr);

    auto splits_for = [M](int span) -> int {
      if (M > 16) return (span <= 64) ? 2 : ((span <= 256) ? 4 : ((span <= 2048) ? 6 : 8));
      return (span <= 64) ? 2 : ((span <= 128) ? 4 : ((span <= 512) ? 8 : ((span <= 2048) ? 12 : 16)));
    };
    int swa_splits = splits_for(std::min(start_pos + M, mc.sliding_window));
    int global_splits = use_tidal_step
        ? (tree_mask_opt ? ((M > 16) ? 8 : 16) : ((start_pos + M <= 8192) ? 16 : 32))
        : splits_for(start_pos + M);
    uint64_t gkey = uint64_t(M)
                  | (uint64_t(tree_mask_opt != nullptr) << 8)
                  | (uint64_t(use_tidal_step) << 9)
                  | (uint64_t(want_topk64) << 10)
                  | (uint64_t(tap_all) << 11)
                  | (uint64_t(swa_splits) << 12)
                  | (uint64_t(global_splits) << 20);

    auto emit_target_body = [&](bool graph_mode) -> cudaError_t {
    cudaMemcpyAsync(x, h_embed, size_t(M) * mc.hidden_size * 2, cudaMemcpyHostToDevice, stream);
    if (!graph_mode && overlays_opt && !tree_pos_opt) {
      for (const auto& ov : *overlays_opt) {
        int lo = std::max(start_pos, ov.start);
        int hi = std::min(start_pos + M, ov.start + ov.len);
        if (hi > lo) {
          cudaMemcpyAsync(
              x + size_t(lo - start_pos) * mc.hidden_size,
              ov.dev + size_t(lo - ov.start) * mc.hidden_size,
              size_t(hi - lo) * mc.hidden_size * 2,
              cudaMemcpyDeviceToDevice, stream);
        }
      }
    }
    cudaMemcpyAsync(d_pos, h_pos, M * 4, cudaMemcpyHostToDevice, stream);
    if (tree_mask_opt) {
      cudaMemcpyAsync(d_tree_mask, h_tree_mask, M * sizeof(uint64_t), cudaMemcpyHostToDevice, stream);
    }
    if (graph_mode) {
      cudaMemcpyAsync(d_tgt_step, h_tgt_step, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    }
    bool has_offload = (!offloaded_ids.empty() || !offloaded_gu_ids.empty());
    if (graph_mode && has_offload) {
      cudaEventRecord(tgt_graph_fork_ev, stream);
      cudaStreamWaitEvent(dma_stream, tgt_graph_fork_ev, 0);
    }
    if (!graph_mode && skip_lm_head && h_in_ev) {
      cudaEventRecord(h_in_ev, stream);
      h_in_pending = true;
    }
    int next_off = 0, next_gu = 0;
    int pf_gu_mask = graph_mode ? 0 : (prefetched_gu_mask | ((slot0_prefetched && !offloaded_gu_ids.empty()) ? 1 : 0));
    int pf_dn_mask = graph_mode ? 0 : (prefetched_down_mask | ((slot0_prefetched && !offloaded_ids.empty()) ? 1 : 0));
    if (!graph_mode) {
      prefetched_gu_mask = 0;
      prefetched_down_mask = 0;
    }
    // Queue layer-0 gate_up before down so the DMA ring delivers weights in strict execution order.
    if (!offloaded_gu_ids.empty()) {
      if (!(pf_gu_mask & 1)) prefetch_gu(0, 0, graph_mode, graph_mode);
      next_gu = 1;
    }
    if (!offloaded_ids.empty()) {
      if (!(pf_dn_mask & 1)) prefetch_down(0, 0, graph_mode, graph_mode);
      next_off = 1;
      if (offloaded_ids.size() > 1 && offloaded_gu_ids.empty()) {
        if (!(pf_dn_mask & 2)) prefetch_down(1, 1, graph_mode, graph_mode);
        next_off = 2;
      }
    }
    if (!offloaded_gu_ids.empty()) {
      if (offloaded_gu_ids.size() > 1) {
        if (!(pf_gu_mask & 2)) prefetch_gu(1, 1, graph_mode, graph_mode);
        next_gu = 2;
      }
      if (offloaded_ids.size() > 1) {
        if (!(pf_dn_mask & 2)) prefetch_down(1, 1, graph_mode, graph_mode);
        next_off = 2;
      }
    }
    int cur_off = 0, cur_gu = 0;
    bool use_qkv_a4_here = (qkv_mode_active == MarlinMode::W4A4);
    bool w4a16_f16_prefill = (!has_w4a8 && get_marlin_prefill_f16acc_enabled() && M >= 128);
    if (use_qkv_a4_here) {
      marlin_res_rmsnorm_to_nvfp4(x, nullptr, layers[0].qkv_norm, true, mc.norm_eps, d_prefill_ags, nullptr, a_fp4, a_fp4_sc, M, mc.hidden_size, stream);
    } else if (has_w4a8) {
      marlin_res_rmsnorm_to_fp8(x, nullptr, layers[0].qkv_norm, true, mc.norm_eps, nullptr, a_fp8, a_fp8_sc, M, mc.hidden_size, stream);
    } else {
      post_norm_res_add_rmsnorm_bf16_fp32w(x, nullptr, nullptr, layers[0].qkv_norm, nullptr, o_out, nullptr, 0, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, stream, w4a16_f16_prefill);
    }
    bool sdpa_out_f16 = (nvfp4_kv && o_mode == MarlinMode::W4A16 &&
                         ((get_marlin_prefill_f16acc_enabled() && M >= 128 && !tree_mask_opt && M > 16) ||
                          M <= 64));
    const int32_t* d_kv_slot_opt = graph_mode ? (d_tgt_step + 0) : nullptr;
    const int32_t* d_tree_base_opt = graph_mode ? (d_tgt_step + 1) : nullptr;
    const int32_t* d_n_blks_opt = graph_mode ? (d_tgt_step + 2) : nullptr;
    bool qkv_prev_a4 = use_qkv_a4_here;
    for (int i = 0; i < mc.num_layers; ++i) {
      const auto& L = layers[i];
      if (qkv_prev_a4) {
        marlin_w4a4_linear(a_fp4, a_fp4_sc, d_prefill_ags, reinterpret_cast<const uint4*>(L.qkv.b), reinterpret_cast<const uint4*>(L.qkv.s), L.qkv.w_pts, false, qkv_out, M, mc.qkv_out_dim(), mc.hidden_size, stream, L.qkv.s_base);
      } else if (has_w4a8) {
        marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(L.qkv.b), reinterpret_cast<const uint4*>(L.qkv.s), L.qkv.w_pts, false, qkv_out, M, mc.qkv_out_dim(), mc.hidden_size, stream, L.qkv.s_base);
      } else if (w4a16_f16_prefill) {
        marlin_w4a16_linear_f16(reinterpret_cast<const __half*>(o_out), reinterpret_cast<const uint4*>(L.qkv.b), reinterpret_cast<const uint4*>(L.qkv.s), L.qkv.w_pts, false, qkv_out, M, mc.qkv_out_dim(), mc.hidden_size, stream, L.qkv.s_base);
      } else {
        marlin_w4a16_linear(o_out, reinterpret_cast<const uint4*>(L.qkv.b), reinterpret_cast<const uint4*>(L.qkv.s), L.qkv.w_pts, false, qkv_out, M, mc.qkv_out_dim(), mc.hidden_size, stream, L.qkv.s_base);
      }
      if (nvfp4_kv) {
        int win = L.is_global ? 0 : mc.sliding_window;
        cudaError_t ae = qk_norm_rope_kv_write_nvfp4(qkv_out, d_pos, L.inv_freq, !L.is_global, !L.is_global, L.cache_cap, q_rot, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, M, stream, kv_slot_base, d_kv_slot_opt);
        if (ae != cudaSuccess) return ae;
        bool use_tidal_here = L.is_global && use_tidal_step;
        if (tree_mask_opt) {
          int min_p = (win > 0) ? std::max(0, start_pos - win + 1) : 0;
          if (use_tidal_here && is_tidal_anchor_layer(i)) {
            int n_blks = (start_pos + M + 63) / 64;
            ae = tidal_clear_scores(d_tidal_scores, mc.num_kv_heads * tidal_max_blocks, stream);
            if (ae == cudaSuccess) ae = sdpa_og_nvfp4_tree(q_rot, qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, d_pos, d_tree_mask, start_pos, false, L.cache_cap, 0, 0, start_pos + M - 1, d_kv_tmp_acc, d_kv_tmp_ml, d_tidal_scores, tidal_max_blocks, nullptr, nullptr, 0, attn_out, M, stream, d_tree_base_opt, sdpa_out_f16);
            if (ae == cudaSuccess) ae = tidal_select_blocks(d_tidal_scores, n_blks, tidal_max_blocks, 4, 16, cfg.tidal_topk, d_tidal_sel, d_tidal_cnt, tidal_max_sel, stream, d_n_blks_opt);
          } else if (use_tidal_here) {
            ae = sdpa_og_nvfp4_tree(q_rot, qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, d_pos, d_tree_mask, start_pos, false, L.cache_cap, 0, 0, start_pos + M - 1, d_kv_tmp_acc, d_kv_tmp_ml, nullptr, 0, d_tidal_sel, d_tidal_cnt, tidal_max_sel, attn_out, M, stream, d_tree_base_opt, sdpa_out_f16);
          } else {
            ae = sdpa_og_nvfp4_tree(q_rot, qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, d_pos, d_tree_mask, start_pos, !L.is_global, L.cache_cap, win, min_p, start_pos + M - 1, d_kv_tmp_acc, d_kv_tmp_ml, nullptr, 0, nullptr, nullptr, 0, attn_out, M, stream, d_tree_base_opt, sdpa_out_f16);
          }
        } else if (M > 16) {
          if (use_tidal_here && tidal_prefill && is_tidal_anchor_layer(i)) {
            int n_blks = (start_pos + M + 63) / 64;
            int local_blks = (M + 63) / 64 + 16;
            if (tidal_prescore && M >= 128 && (start_pos + M) > 16384 && n_blks > 4 + local_blks + cfg.tidal_topk) {
              int n_score = n_blks - local_blks;
              ae = tidal_prescore_nvfp4_stride4(q_rot, L.k_q_cache, L.k_s_cache, L.cache_cap, n_score, d_tidal_scores, tidal_max_blocks, M, stream);
              if (ae == cudaSuccess) ae = tidal_select_blocks(d_tidal_scores, n_blks, tidal_max_blocks, 4, local_blks, cfg.tidal_topk, d_tidal_sel, d_tidal_cnt, tidal_max_sel, stream);
              if (ae == cudaSuccess) ae = sdpa_prefill_og_nvfp4_tidal(q_rot, qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, d_pos, L.cache_cap, nullptr, 0, d_tidal_sel, d_tidal_cnt, tidal_max_sel, attn_out, M, stream, sdpa_out_f16);
            } else {
              ae = tidal_clear_scores(d_tidal_scores, mc.num_kv_heads * tidal_max_blocks, stream);
              if (ae == cudaSuccess) ae = sdpa_prefill_og_nvfp4_tidal(q_rot, qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, d_pos, L.cache_cap, d_tidal_scores, tidal_max_blocks, nullptr, nullptr, 0, attn_out, M, stream, sdpa_out_f16);
              if (ae == cudaSuccess) ae = tidal_select_blocks(d_tidal_scores, n_blks, tidal_max_blocks, 4, local_blks, cfg.tidal_topk, d_tidal_sel, d_tidal_cnt, tidal_max_sel, stream);
            }
          } else if (use_tidal_here && tidal_prefill) {
            ae = sdpa_prefill_og_nvfp4_tidal(q_rot, qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, d_pos, L.cache_cap, nullptr, 0, d_tidal_sel, d_tidal_cnt, tidal_max_sel, attn_out, M, stream, sdpa_out_f16);
          } else {
            int min_p = (win > 0) ? std::max(0, start_pos - win + 1) : 0;
            ae = sdpa_og_nvfp4(q_rot, qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, d_pos, !L.is_global, L.cache_cap, win, min_p, start_pos + M - 1, d_kv_tmp_acc, d_kv_tmp_ml, attn_out, M, stream, sdpa_out_f16);
          }
        } else if (use_tidal_here && is_tidal_anchor_layer(i)) {
          int n_blks = (start_pos + M + 63) / 64;
          ae = tidal_clear_scores(d_tidal_scores, mc.num_kv_heads * tidal_max_blocks, stream);
          if (ae == cudaSuccess) ae = sdpa_og_nvfp4_tidal(q_rot, qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, d_pos, L.cache_cap, 0, start_pos + M - 1, d_kv_tmp_acc, d_kv_tmp_ml, d_tidal_scores, tidal_max_blocks, nullptr, nullptr, 0, attn_out, M, stream, sdpa_out_f16);
          if (ae == cudaSuccess) ae = tidal_select_blocks(d_tidal_scores, n_blks, tidal_max_blocks, 4, 16, cfg.tidal_topk, d_tidal_sel, d_tidal_cnt, tidal_max_sel, stream, d_n_blks_opt);
        } else if (use_tidal_here) {
          ae = sdpa_og_nvfp4_tidal(q_rot, qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, d_pos, L.cache_cap, 0, start_pos + M - 1, d_kv_tmp_acc, d_kv_tmp_ml, nullptr, 0, d_tidal_sel, d_tidal_cnt, tidal_max_sel, attn_out, M, stream, sdpa_out_f16);
        } else {
          int min_p = (win > 0) ? std::max(0, start_pos - win + 1) : 0;
          ae = sdpa_og_nvfp4(q_rot, qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, d_pos, !L.is_global, L.cache_cap, win, min_p, start_pos + M - 1, d_kv_tmp_acc, d_kv_tmp_ml, attn_out, M, stream, sdpa_out_f16);
        }
        if (ae != cudaSuccess) return ae;
      } else {
        qk_norm_rope_kv_write_bf16(qkv_out, d_pos, L.inv_freq, !L.is_global, !L.is_global, L.cache_cap, q_rot, L.k_cache, L.v_cache, M, stream);
        sdpa_dense_og_bf16(q_rot, qkv_out, L.k_cache, L.v_cache, d_pos, !L.is_global, L.cache_cap, L.is_global ? 0 : mc.sliding_window, attn_out, M, stream);
      }
      if (o_mode == MarlinMode::W4A4) {
        quant_bf16_to_nvfp4(attn_out, d_prefill_ags, a_fp4, a_fp4_sc, M, mc.q_dim(), stream);
        marlin_w4a4_linear(a_fp4, a_fp4_sc, d_prefill_ags, reinterpret_cast<const uint4*>(L.o.b), reinterpret_cast<const uint4*>(L.o.s), L.o.w_pts, false, o_out, M, mc.hidden_size, mc.q_dim(), stream, L.o.s_base);
      } else if (o_mode == MarlinMode::W4A8) {
        quant_fp8_rowwise_bf16(attn_out, a_fp8, a_fp8_sc, M, mc.q_dim(), stream);
        marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(L.o.b), reinterpret_cast<const uint4*>(L.o.s), L.o.w_pts, false, o_out, M, mc.hidden_size, mc.q_dim(), stream, L.o.s_base);
      } else if (sdpa_out_f16) {
        marlin_w4a16_linear_f16(reinterpret_cast<const __half*>(attn_out), reinterpret_cast<const uint4*>(L.o.b), reinterpret_cast<const uint4*>(L.o.s), L.o.w_pts, false, o_out, M, mc.hidden_size, mc.q_dim(), stream, L.o.s_base);
      } else {
        marlin_w4a16_linear(attn_out, reinterpret_cast<const uint4*>(L.o.b), reinterpret_cast<const uint4*>(L.o.s), L.o.w_pts, false, o_out, M, mc.hidden_size, mc.q_dim(), stream, L.o.s_base);
      }
      const uint8_t *gu_b = L.gate_up.b, *gu_s = L.gate_up.s;
      const uint8_t *dn_b = L.down.b, *dn_s = L.down.s;
      int slot = -1, gu_slot = -1;
      if (has_w4a4) {
        post_norm_res_add_rmsnorm_to_nvfp4_fp32w(o_out, x, L.post_attn_norm, L.mlp_norm, x, L.gate_up.a_gs, a_fp4, a_fp4_sc, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, stream);
        if (L.gu_offloaded) {
          gu_slot = cur_gu & 1;
          cudaStreamWaitEvent(stream, graph_mode ? g_gu_ready_ev[gu_slot] : gu_slots[gu_slot].ready_ev, 0);
          gu_b = gu_slots[gu_slot].dn_b; gu_s = gu_slots[gu_slot].dn_s;
        }
        marlin_w4a4_gate_up_swiglu_nvfp4(a_fp4, a_fp4_sc, L.gate_up.a_gs, reinterpret_cast<const uint4*>(gu_b), reinterpret_cast<const uint4*>(gu_s), L.gate_up.w_pts, false, L.down.a_gs, mid_fp4, mid_fp4_sc, M, mc.ffn_dim, mc.hidden_size, stream, L.gate_up.s_base);
        if (L.gu_offloaded) {
          cudaEventRecord(graph_mode ? g_gu_done_ev[gu_slot] : gu_slots[gu_slot].done_ev, stream);
          if (next_gu < static_cast<int>(offloaded_gu_ids.size())) {
            prefetch_gu(next_gu, next_gu & 1, graph_mode, false); ++next_gu;
          } else if (!graph_mode && prefetch_next && early_dma) {
            if (gu_slot == 0 && !offloaded_gu_ids.empty() && !(prefetched_gu_mask & 1)) {
              prefetch_gu(0, 0); prefetched_gu_mask |= 1;
            } else if (gu_slot == 1 && offloaded_gu_ids.size() > 1 && !(prefetched_gu_mask & 2)) {
              prefetch_gu(1, 1); prefetched_gu_mask |= 2;
            }
          }
          ++cur_gu;
        }
        if (L.offloaded) {
          slot = cur_off & 1;
          cudaStreamWaitEvent(stream, graph_mode ? g_dn_ready_ev[slot] : slots[slot].ready_ev, 0);
          dn_b = slots[slot].dn_b; dn_s = slots[slot].dn_s;
        }
        marlin_w4a4_linear(mid_fp4, mid_fp4_sc, L.down.a_gs, reinterpret_cast<const uint4*>(dn_b), reinterpret_cast<const uint4*>(dn_s), L.down.w_pts, false, mlp_out, M, mc.hidden_size, mc.ffn_dim, stream, L.down.s_base);
      } else if (has_w4a8) {
        post_norm_res_add_rmsnorm_to_fp8_fp32w(o_out, x, L.post_attn_norm, L.mlp_norm, x, nullptr, 0, a_fp8, a_fp8_sc, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, stream);
        if (L.gu_offloaded) {
          gu_slot = cur_gu & 1;
          cudaStreamWaitEvent(stream, graph_mode ? g_gu_ready_ev[gu_slot] : gu_slots[gu_slot].ready_ev, 0);
          gu_b = gu_slots[gu_slot].dn_b; gu_s = gu_slots[gu_slot].dn_s;
        }
        marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(gu_b), reinterpret_cast<const uint4*>(gu_s), L.gate_up.w_pts, false, dgu, M, 2 * mc.ffn_dim, mc.hidden_size, stream, L.gate_up.s_base);
        if (L.gu_offloaded) {
          cudaEventRecord(graph_mode ? g_gu_done_ev[gu_slot] : gu_slots[gu_slot].done_ev, stream);
          if (next_gu < static_cast<int>(offloaded_gu_ids.size())) { prefetch_gu(next_gu, next_gu & 1, graph_mode, false); ++next_gu; }
          ++cur_gu;
        }
        swiglu_interleaved16_quant_fp8(dgu, a_fp8, a_fp8_sc, M, mc.ffn_dim, stream);
        if (L.offloaded) {
          slot = cur_off & 1;
          cudaStreamWaitEvent(stream, graph_mode ? g_dn_ready_ev[slot] : slots[slot].ready_ev, 0);
          dn_b = slots[slot].dn_b; dn_s = slots[slot].dn_s;
        }
        marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(dn_b), reinterpret_cast<const uint4*>(dn_s), L.down.w_pts, false, mlp_out, M, mc.hidden_size, mc.ffn_dim, stream, L.down.s_base);
      } else {
        post_norm_res_add_rmsnorm_bf16_fp32w(o_out, x, L.post_attn_norm, L.mlp_norm, x, o_out, nullptr, 0, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, stream, w4a16_f16_prefill);
        if (L.gu_offloaded) {
          gu_slot = cur_gu & 1;
          cudaStreamWaitEvent(stream, graph_mode ? g_gu_ready_ev[gu_slot] : gu_slots[gu_slot].ready_ev, 0);
          gu_b = gu_slots[gu_slot].dn_b; gu_s = gu_slots[gu_slot].dn_s;
        }
        if (w4a16_f16_prefill) {
          marlin_w4a16_linear_f16(reinterpret_cast<const __half*>(o_out), reinterpret_cast<const uint4*>(gu_b), reinterpret_cast<const uint4*>(gu_s), L.gate_up.w_pts, false, dgu, M, 2 * mc.ffn_dim, mc.hidden_size, stream, L.gate_up.s_base);
        } else {
          marlin_w4a16_linear(o_out, reinterpret_cast<const uint4*>(gu_b), reinterpret_cast<const uint4*>(gu_s), L.gate_up.w_pts, false, dgu, M, 2 * mc.ffn_dim, mc.hidden_size, stream, L.gate_up.s_base);
        }
        if (L.gu_offloaded) {
          cudaEventRecord(graph_mode ? g_gu_done_ev[gu_slot] : gu_slots[gu_slot].done_ev, stream);
          if (next_gu < static_cast<int>(offloaded_gu_ids.size())) { prefetch_gu(next_gu, next_gu & 1, graph_mode, false); ++next_gu; }
          ++cur_gu;
        }
        swiglu_interleaved16_bf16(dgu, dmid, M, mc.ffn_dim, stream, w4a16_f16_prefill);
        if (L.offloaded) {
          slot = cur_off & 1;
          cudaStreamWaitEvent(stream, graph_mode ? g_dn_ready_ev[slot] : slots[slot].ready_ev, 0);
          dn_b = slots[slot].dn_b; dn_s = slots[slot].dn_s;
        }
        if (w4a16_f16_prefill) {
          marlin_w4a16_linear_f16(reinterpret_cast<const __half*>(dmid), reinterpret_cast<const uint4*>(dn_b), reinterpret_cast<const uint4*>(dn_s), L.down.w_pts, false, mlp_out, M, mc.hidden_size, mc.ffn_dim, stream, L.down.s_base);
        } else {
          marlin_w4a16_linear(dmid, reinterpret_cast<const uint4*>(dn_b), reinterpret_cast<const uint4*>(dn_s), L.down.w_pts, false, mlp_out, M, mc.hidden_size, mc.ffn_dim, stream, L.down.s_base);
        }
      }
      if (L.offloaded) {
        cudaEventRecord(graph_mode ? g_dn_done_ev[slot] : slots[slot].done_ev, stream);
        if (next_off < static_cast<int>(offloaded_ids.size())) {
          prefetch_down(next_off, next_off & 1, graph_mode, false); ++next_off;
        } else if (!graph_mode && prefetch_next && early_dma) {
          if (slot == 0 && !offloaded_ids.empty() && !(prefetched_down_mask & 1)) {
            prefetch_down(0, 0); prefetched_down_mask |= 1;
          } else if (slot == 1 && offloaded_ids.size() > 1 && !(prefetched_down_mask & 2)) {
            prefetch_down(1, 1); prefetched_down_mask |= 2;
          }
        }
        ++cur_off;
      }
      if (i + 1 < mc.num_layers) {
        __nv_bfloat16* tap_dst = (need_all_logits || M <= kMaxM || tap_all)
            ? (is_tap[i + 1] ? (tapped + size_t(tap_slot[i + 1]) * mc.hidden_size) : nullptr)
            : nullptr;
        if (use_qkv_a4_here) {
          if (tap_dst) {
            post_norm_res_add_rmsnorm_to_fp8_fp32w(mlp_out, x, L.post_ffn_norm, layers[i + 1].qkv_norm, x, tap_dst, 5 * mc.hidden_size, a_fp8, a_fp8_sc, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, stream);
            marlin_res_rmsnorm_to_nvfp4(x, nullptr, layers[i + 1].qkv_norm, true, mc.norm_eps, d_prefill_ags, nullptr, a_fp4, a_fp4_sc, M, mc.hidden_size, stream);
          } else {
            post_norm_res_add_rmsnorm_to_nvfp4_fp32w(mlp_out, x, L.post_ffn_norm, layers[i + 1].qkv_norm, x, d_prefill_ags, a_fp4, a_fp4_sc, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, stream);
          }
          qkv_prev_a4 = true;
        } else if (has_w4a8) {
          post_norm_res_add_rmsnorm_to_fp8_fp32w(mlp_out, x, L.post_ffn_norm, layers[i + 1].qkv_norm, x, tap_dst, 5 * mc.hidden_size, a_fp8, a_fp8_sc, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, stream);
          qkv_prev_a4 = false;
        } else {
          post_norm_res_add_rmsnorm_bf16_fp32w(mlp_out, x, L.post_ffn_norm, layers[i + 1].qkv_norm, x, o_out, tap_dst, 5 * mc.hidden_size, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, stream, w4a16_f16_prefill);
          qkv_prev_a4 = false;
        }
      } else if (need_all_logits) {
        if (has_w4a8) {
          post_norm_res_add_rmsnorm_to_fp8_fp32w(mlp_out, x, L.post_ffn_norm, output_norm, x, nullptr, 0, a_fp8, a_fp8_sc, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, stream);
        } else {
          post_norm_res_add_rmsnorm_bf16_fp32w(mlp_out, x, L.post_ffn_norm, output_norm, x, o_out, nullptr, 0, M, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, stream);
        }
      } else if (skip_lm_head) {
        continue;
      } else {
        post_norm_res_add_fp32w(mlp_out, x, L.post_ffn_norm, x, M, mc.hidden_size, mc.post_norm_eps, stream);
        if (has_w4a8) {
          marlin_res_rmsnorm_to_fp8(x + size_t(M - 1) * mc.hidden_size, nullptr, output_norm, true, mc.norm_eps, nullptr, a_fp8, a_fp8_sc, 1, mc.hidden_size, stream);
        } else {
          post_norm_res_add_rmsnorm_bf16_fp32w(x + size_t(M - 1) * mc.hidden_size, nullptr, nullptr, output_norm, nullptr, o_out, nullptr, 0, 1, mc.hidden_size, mc.post_norm_eps, mc.norm_eps, stream);
        }
      }
    }
    if (graph_mode && has_offload) {
      cudaEventRecord(tgt_graph_join_ev, dma_stream);
      cudaStreamWaitEvent(stream, tgt_graph_join_ev, 0);
    }
    if (skip_lm_head) return cudaGetLastError();
    int rows_out = need_all_logits ? M : 1;
    if (use_split_head) {
      __nv_bfloat16* logits_lo = logits + size_t(rows_out) * lm_head_hi_n;
      marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(lm_head.b), reinterpret_cast<const uint4*>(lm_head.s), lm_head.w_pts, false, logits, rows_out, lm_head_hi_n, mc.hidden_size, stream, lm_head.s_base);
      marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(lm_head_lo.b), reinterpret_cast<const uint4*>(lm_head_lo.s), lm_head_lo.w_pts, false, logits_lo, rows_out, lm_head_lo_n, mc.hidden_size, stream, lm_head_lo.s_base);
      if (want_topk64) {
        topk64_bf16(logits, rows_out, lm_head_hi_n, lm_head_hi_n, d_tgt_top_vals, d_tgt_top_ids, stream);
        topk64_bf16(logits_lo, rows_out, lm_head_lo_valid, lm_head_lo_n, d_lo_top_vals, d_lo_top_ids, stream);
        cudaMemcpyAsync(h_tgt_top_vals, d_tgt_top_vals, size_t(rows_out) * 64 * 4, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_tgt_top_ids, d_tgt_top_ids, size_t(rows_out) * 64 * 4, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_lo_top_vals, d_lo_top_vals, size_t(rows_out) * 64 * 4, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_lo_top_ids, d_lo_top_ids, size_t(rows_out) * 64 * 4, cudaMemcpyDeviceToHost, stream);
      } else {
        argmax_bf16_pair_mapped(logits, lm_head_hi_n, lm_head_hi_n, logits_lo, lm_head_lo_valid, lm_head_lo_n, d_perm, rows_out, d_tgt_ids, stream);
        cudaMemcpyAsync(h_tgt_ids, d_tgt_ids, size_t(rows_out) * 4, cudaMemcpyDeviceToHost, stream);
      }
      return cudaGetLastError();
    }
    if (has_w4a8) {
      marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(lm_head.b), reinterpret_cast<const uint4*>(lm_head.s), lm_head.w_pts, false, logits, rows_out, mc.vocab_padded, mc.hidden_size, stream, lm_head.s_base);
    } else {
      marlin_w4a16_linear(o_out, reinterpret_cast<const uint4*>(lm_head.b), reinterpret_cast<const uint4*>(lm_head.s), lm_head.w_pts, false, logits, rows_out, mc.vocab_padded, mc.hidden_size, stream, lm_head.s_base);
    }
    if (want_topk64) {
      topk64_bf16(logits, rows_out, mc.vocab_size, mc.vocab_padded, d_tgt_top_vals, d_tgt_top_ids, stream);
      cudaMemcpyAsync(h_tgt_top_vals, d_tgt_top_vals, size_t(rows_out) * 64 * 4, cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(h_tgt_top_ids, d_tgt_top_ids, size_t(rows_out) * 64 * 4, cudaMemcpyDeviceToHost, stream);
    } else {
      argmax_bf16(logits, rows_out, mc.vocab_size, mc.vocab_padded, d_tgt_ids, stream);
      cudaMemcpyAsync(h_tgt_ids, d_tgt_ids, size_t(rows_out) * 4, cudaMemcpyDeviceToHost, stream);
    }
    return cudaGetLastError();
    };

    if (can_graph) {
      auto git = target_graphs.find(gkey);
      if (git != target_graphs.end()) {
        cudaError_t le = cudaGraphLaunch(git->second, stream);
        if (le != cudaSuccess) return le;
      } else if (target_graph_seen.count(gkey) && target_graphs.size() < 64) {
        cudaGraph_t gr = nullptr;
        cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) {
          ce = emit_target_body(true);
          cudaError_t ee = cudaStreamEndCapture(stream, &gr);
          if (ce == cudaSuccess) ce = ee;
        }
        cudaGraphExec_t exec = nullptr;
        if (ce == cudaSuccess && gr) {
          ce = cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
        }
        if (gr) cudaGraphDestroy(gr);
        if (ce == cudaSuccess && exec) {
          target_graphs.emplace(gkey, exec);
          cudaError_t le = cudaGraphLaunch(exec, stream);
          if (le != cudaSuccess) return le;
        } else {
          std::fprintf(stderr, "smiddy_engine: target CUDA graph capture failed (gkey=0x%llx): %s; falling back to eager\n",
                       static_cast<unsigned long long>(gkey), cudaGetErrorString(ce));
          target_graph_mode = 0;
          cudaError_t ee = emit_target_body(false);
          if (ee != cudaSuccess) return ee;
        }
      } else {
        target_graph_seen.insert(gkey);
        cudaError_t ee = emit_target_body(false);
        if (ee != cudaSuccess) return ee;
      }
    } else {
      cudaError_t ee = emit_target_body(false);
      if (ee != cudaSuccess) return ee;
    }

    if (skip_lm_head) return cudaGetLastError();
    cudaError_t _se = cudaStreamSynchronize(stream);
    if (_se == cudaSuccess && use_split_head && want_topk64) {
      int rows_out = need_all_logits ? M : 1;
      float mv[64];
      int32_t mi[64];
      for (int r = 0; r < rows_out; ++r) {
        const float* hv = h_tgt_top_vals + size_t(r) * 64;
        const int32_t* hi = h_tgt_top_ids + size_t(r) * 64;
        const float* lv = h_lo_top_vals + size_t(r) * 64;
        const int32_t* li = h_lo_top_ids + size_t(r) * 64;
        int a = 0, b = 0;
        for (int k = 0; k < 64; ++k) {
          int32_t oi_a = h_perm[hi[a]];
          int32_t oi_b = h_perm[lm_head_hi_n + li[b]];
          if (hv[a] > lv[b] || (hv[a] == lv[b] && oi_a < oi_b)) {
            mv[k] = hv[a]; mi[k] = oi_a; ++a;
          } else {
            mv[k] = lv[b]; mi[k] = oi_b; ++b;
          }
        }
        std::memcpy(h_tgt_top_vals + size_t(r) * 64, mv, 64 * sizeof(float));
        std::memcpy(h_tgt_top_ids + size_t(r) * 64, mi, 64 * sizeof(int32_t));
      }
    }
    return _se;
  }

  cudaError_t run_draft_raw(int32_t anchor_tok, int n_new, int ctx_start) {
    wait_h_in();
    embed_rows_cpu(embed_q, embed_s, &anchor_tok, 1, false, embed_w_pts, mc.vocab_size, mc.hidden_size, mc.norm_eps, h_embed);
    h_draft_ctx[0] = ctx_start;
    h_draft_ctx[1] = ctx_start + n_new;
    cudaMemcpyAsync(dx, h_embed, kDraftDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_draft_ctx, h_draft_ctx, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (cfg.use_draft_graph && !(use_split_head && draft_full_head_turn) && n_new >= 1 && n_new <= 16) {
      int gidx = n_new - 1;
      if (!draft_graphs[gidx]) {
        cudaGraph_t gr = nullptr;
        cudaError_t e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return e;
        emit_draft_body(n_new, stream);
        e = cudaStreamEndCapture(stream, &gr);
        if (e != cudaSuccess) return e;
        e = cudaGraphInstantiate(&draft_graphs[gidx], gr, nullptr, nullptr, 0);
        cudaGraphDestroy(gr);
        if (e != cudaSuccess) return e;
      }
      cudaGraphLaunch(draft_graphs[gidx], stream);
    } else {
      emit_draft_body(n_new, stream);
    }
    cudaError_t e = cudaStreamSynchronize(stream);
    if (e == cudaSuccess && use_split_head) {
      if (draft_full_head_turn) {
        float mv[16];
        int32_t mi[16];
        for (int p = 0; p < 15; ++p) {
          const float* hv = h_topk_vals + p * 16;
          const int32_t* hi = h_topk_ids + p * 16;
          const float* lv = h_lo_top_vals + p * 16;
          const int32_t* li = h_lo_top_ids + p * 16;
          int a = 0, b = 0;
          for (int k = 0; k < 16; ++k) {
            int32_t oi_a = h_perm[hi[a]];
            int32_t oi_b = h_perm[lm_head_hi_n + li[b]];
            if (hv[a] > lv[b] || (hv[a] == lv[b] && oi_a < oi_b)) {
              mv[k] = hv[a]; mi[k] = oi_a; ++a;
            } else {
              mv[k] = lv[b]; mi[k] = oi_b; ++b;
            }
          }
          std::memcpy(h_topk_vals + p * 16, mv, 16 * sizeof(float));
          std::memcpy(h_topk_ids + p * 16, mi, 16 * sizeof(int32_t));
        }
      } else {
        for (int i = 0; i < 15 * 16; ++i) {
          h_topk_ids[i] = h_perm[h_topk_ids[i]];
        }
      }
    }
    return e;
  }

  cudaError_t run_draft(int32_t anchor_tok, int n_new, int ctx_start, int32_t out_draft[16]) {
    cudaError_t e = run_draft_raw(anchor_tok, n_new, ctx_start);
    if (e != cudaSuccess) return e;
    if (!has_draft_selector) {
      out_draft[0] = anchor_tok;
      for (int k = 0; k < 15; ++k) out_draft[k + 1] = h_topk_ids[k * 16];
      return cudaSuccess;
    }
    draft_select_chain_topk_cpu(h_topk_vals, h_topk_ids, h_proj, pred_cb, succ_cb, anchor_tok, out_draft);
    return cudaSuccess;
  }
};

extern "C" {

SMIDDY_API SmiddyEngineConfig smiddy_default_config(const char* ptd_path) {
  SmiddyEngineConfig c{};
  c.ptd_path = ptd_path;
  c.max_ctx = 32768;
  c.offload_mlps = -1;  // auto: 14 for legacy Glimmer, 0 (VRAM-packed) for GenericEngine
  c.kv_dtype = 1;
  c.use_tidal = 1;
  c.tidal_topk = 128;
  c.use_draft_graph = 1;
  c.eos_token_id = 200001;
  c.sam_in_tree = 0;
  c.tree_size = 16;
  c.use_pdl = 0;
  return c;
}

SMIDDY_API SmiddyEngine* smiddy_engine_create(
    const SmiddyEngineConfig* cfg, char* err_buf, size_t err_cap) {
  return smiddy_engine_create_ex(cfg, nullptr, 0, nullptr, nullptr, 0, err_buf, err_cap);
}

SMIDDY_API SmiddyEngine* smiddy_engine_create_with_shortlist(
    const SmiddyEngineConfig* cfg, const int32_t* hi_ids, int32_t n_hi,
    char* err_buf, size_t err_cap) {
  return smiddy_engine_create_ex(cfg, hi_ids, n_hi, nullptr, nullptr, 0, err_buf, err_cap);
}

SMIDDY_API SmiddyEngine* smiddy_engine_create_ex(
    const SmiddyEngineConfig* cfg, const int32_t* hi_ids, int32_t n_hi,
    const int32_t* gpu_devices, const int32_t* gpu_layer_counts, int32_t n_gpus,
    char* err_buf, size_t err_cap) {
  if (!cfg || !cfg->ptd_path) {
    set_err(err_buf, err_cap, "cfg or cfg->ptd_path is null");
    return nullptr;
  }
  init_ue4m3_lut();
  auto t0 = std::chrono::steady_clock::now();
  auto* E = new SmiddyEngine();
  E->cfg = *cfg;
  if (E->cfg.tidal_topk <= 0) E->cfg.tidal_topk = 128;
  if (E->cfg.eos_token_id <= 0) E->cfg.eos_token_id = 200001;
  if (E->cfg.tree_size != 32 && E->cfg.tree_size != 64) E->cfg.tree_size = 16;
  set_marlin_pdl_enabled(E->cfg.use_pdl != 0);
  if (const char* fa = (std::getenv("SMIDDY_PREFILL_F16ACC") ? std::getenv("SMIDDY_PREFILL_F16ACC") : std::getenv("GLIMMER_PREFILL_F16ACC"))) {
    set_marlin_prefill_f16acc_enabled(std::atoi(fa) != 0);
  } else {
    set_marlin_prefill_f16acc_enabled(true);
  }
  int eng_dev = 0;
  float ags_val = 16.0f;
  std::vector<int> early_devs;
  if (gpu_devices && n_gpus > 0) {
    early_devs.assign(gpu_devices, gpu_devices + n_gpus);
  } else if (const char* gd = (std::getenv("SMIDDY_GPU_DEVICES") ? std::getenv("SMIDDY_GPU_DEVICES") : std::getenv("GLIMMER_GPU_DEVICES"))) {
    early_devs = parse_int_csv(gd);
  }
  if (!early_devs.empty()) {
    int n_cuda = 0;
    if (cudaGetDeviceCount(&n_cuda) == cudaSuccess && early_devs[0] >= 0 && early_devs[0] < n_cuda) {
      cudaSetDevice(early_devs[0]);
    }
  }
  {
    int cc_maj = 0, cc_min = 0, dev = 0;
    cudaGetDevice(&dev);
    eng_dev = dev;
    cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev);
    int cc = cc_maj * 10 + cc_min;
    if (const char* fcc = (std::getenv("SMIDDY_FORCE_CC") ? std::getenv("SMIDDY_FORCE_CC") : std::getenv("GLIMMER_FORCE_CC"))) {
      int v = std::atoi(fcc);
      if (v >= 80 && v <= 130) cc = v;
    }
    E->has_w4a4 = (cc >= 120);
    E->has_w4a8 = (cc >= 89);
    // Unlock full M=256 Tensor-Core prefill on sm_86/sm_89/sm_120 (fixes silent sdpa_tidal M>16 bug on 3090/4090!).
    E->prefill_chunk = SmiddyEngine::kMaxPrefillM;
    if (const char* tp = (std::getenv("SMIDDY_TIDAL_PREFILL") ? std::getenv("SMIDDY_TIDAL_PREFILL") : std::getenv("GLIMMER_TIDAL_PREFILL"))) {
      E->tidal_prefill = (std::atoi(tp) != 0);
    }
    if (const char* po = (std::getenv("SMIDDY_PREFILL_O") ? std::getenv("SMIDDY_PREFILL_O") : std::getenv("GLIMMER_PREFILL_O"))) {
      if (std::string(po) == "a8") E->prefill_o_mode = 1;
      else if (std::string(po) == "a4") E->prefill_o_mode = 2;
      else E->prefill_o_mode = 0;
    }
    if (const char* pq = (std::getenv("SMIDDY_PREFILL_QKV") ? std::getenv("SMIDDY_PREFILL_QKV") : std::getenv("GLIMMER_PREFILL_QKV"))) {
      E->prefill_qkv_a4 = (std::string(pq) == "a4");
    }
    if (const char* pm = (std::getenv("SMIDDY_PREFILL_MIN_M") ? std::getenv("SMIDDY_PREFILL_MIN_M") : std::getenv("GLIMMER_PREFILL_MIN_M"))) {
      int v = std::atoi(pm);
      if (v > 0) E->prefill_min_m = v;
    }
    if (const char* ag = (std::getenv("SMIDDY_AGS") ? std::getenv("SMIDDY_AGS") : std::getenv("GLIMMER_AGS"))) {
      float v = std::strtof(ag, nullptr);
      if (v > 0.0f) ags_val = v;
    }
    if (const char* fb = (std::getenv("SMIDDY_PP_FORCE_BOUNCE") ? std::getenv("SMIDDY_PP_FORCE_BOUNCE") : std::getenv("GLIMMER_PP_FORCE_BOUNCE"))) {
      E->pp_force_bounce = (std::atoi(fb) != 0);
    }
    cudaMalloc(&E->d_prefill_ags, sizeof(float));
    cudaMemcpy(E->d_prefill_ags, &ags_val, sizeof(float), cudaMemcpyHostToDevice);
    if (const char* ps = (std::getenv("SMIDDY_TIDAL_PRESCORE") ? std::getenv("SMIDDY_TIDAL_PRESCORE") : std::getenv("GLIMMER_TIDAL_PRESCORE"))) {
      E->tidal_prescore = (std::atoi(ps) != 0);
    }
  }
  if (const char* s6 = (std::getenv("SMIDDY_S6B") ? std::getenv("SMIDDY_S6B") : std::getenv("GLIMMER_S6B"))) {
    E->enable_s6b = (std::atoi(s6) != 0);
  }
  if (const char* s32 = (std::getenv("SMIDDY_SAM32") ? std::getenv("SMIDDY_SAM32") : std::getenv("GLIMMER_SAM32"))) {
    E->enable_sam32 = (std::atoi(s32) != 0);
  }
  if (const char* d2 = (std::getenv("SMIDDY_DRAFT_2B") ? std::getenv("SMIDDY_DRAFT_2B") : std::getenv("GLIMMER_DRAFT_2B"))) {
    E->enable_draft_2b = (std::atoi(d2) != 0);
  }
  if (const char* tg = (std::getenv("SMIDDY_TARGET_GRAPH") ? std::getenv("SMIDDY_TARGET_GRAPH") : std::getenv("GLIMMER_TARGET_GRAPH"))) {
    E->target_graph_mode = std::atoi(tg);
  }
  if (const char* ed = (std::getenv("SMIDDY_EARLY_DMA") ? std::getenv("SMIDDY_EARLY_DMA") : std::getenv("GLIMMER_EARLY_DMA"))) {
    E->early_dma = (std::atoi(ed) != 0);
  }
  if (const char* tm = (std::getenv("SMIDDY_TREE_MODE") ? std::getenv("SMIDDY_TREE_MODE") : std::getenv("GLIMMER_TREE_MODE"))) {
    E->tree_mode = std::atoi(tm);
  }
  if (const char* tt = (std::getenv("SMIDDY_TREE_TEMP") ? std::getenv("SMIDDY_TREE_TEMP") : std::getenv("GLIMMER_TREE_TEMP"))) {
    float v = std::strtof(tt, nullptr);
    if (v >= 0.05f && v <= 10.0f) E->tree_temp = v;
  }
  if (const char* ta = (std::getenv("SMIDDY_TREE_ALPHA") ? std::getenv("SMIDDY_TREE_ALPHA") : std::getenv("GLIMMER_TREE_ALPHA"))) {
    float v = std::strtof(ta, nullptr);
    if (v >= 0.0f && v <= 1.0f) E->tree_alpha = v;
  }
  if (const char* ds = (std::getenv("SMIDDY_DSCALE") ? std::getenv("SMIDDY_DSCALE") : std::getenv("GLIMMER_DSCALE"))) {
    E->enable_dscale = (std::atoi(ds) != 0);
  }
  if (const char* kr = (std::getenv("SMIDDY_KV_RAM_MB") ? std::getenv("SMIDDY_KV_RAM_MB") : std::getenv("GLIMMER_KV_RAM_MB"))) {
    long long mb = std::atoll(kr);
    E->kv_ram_budget_bytes = (mb > 0) ? (static_cast<size_t>(mb) * 1024ULL * 1024ULL) : 0ULL;
  }
  const MarlinMode qkv_mode = (E->prefill_qkv_a4 && E->has_w4a4) ? MarlinMode::W4A4 : (E->has_w4a8 ? MarlinMode::W4A8 : MarlinMode::W4A16);
  const MarlinMode o_mode = (E->prefill_o_mode == 2 && E->has_w4a4) ? MarlinMode::W4A4 : ((E->prefill_o_mode >= 1 && E->has_w4a8) ? MarlinMode::W4A8 : MarlinMode::W4A16);
  E->qkv_mode_active = qkv_mode;
  E->o_mode = o_mode;
  const MarlinMode tgt_mlp_mode = E->has_w4a4 ? MarlinMode::W4A4 : (E->has_w4a8 ? MarlinMode::W4A8 : MarlinMode::W4A16);
  const MarlinMode draft_mlp_mode = E->has_w4a8 ? MarlinMode::W4A8 : MarlinMode::W4A16;
  const MarlinMode head_mode = E->has_w4a8 ? MarlinMode::W4A8 : MarlinMode::W4A16;

  std::string err;
  if (!E->archive.open(cfg->ptd_path, &err)) {
    set_err(err_buf, err_cap, "Failed opening weight archive: " + err);
    delete E; return nullptr;
  }
  if (!smiddy::ModelConfig::from_archive(E->archive, &E->mc, &err)) {
    set_err(err_buf, err_cap, err);
    delete E; return nullptr;
  }
  const auto& mc = E->mc;
  const bool is_generic_model =
      mc.model_type == "gemma4_text" || mc.model_type == "gemma4" ||
      mc.model_type == "qwen3" || mc.model_type == "qwen2" ||
      mc.model_type == "llama" || mc.model_type == "qwen3_moe" ||
      mc.model_type == "qwen4_moe_text" || mc.model_type == "qwen4_moe";
  if (is_generic_model) {
    E->generic = smiddy::GenericEngine::create(
        std::move(E->archive), mc, &E->cfg, err_buf, err_cap,
        gpu_devices, gpu_layer_counts, n_gpus);
    if (!E->generic) { delete E; return nullptr; }
    return E;
  }
  if (E->cfg.offload_mlps < 0) E->cfg.offload_mlps = 14;
  if (mc.hidden_size != 6656 || mc.ffn_dim != 19968 || mc.num_heads != 32 ||
      mc.num_kv_heads != 2 || mc.head_dim != 128) {
    set_err(err_buf, err_cap,
            "loaded model_type='" + mc.model_type + "' (" +
            std::to_string(mc.num_layers) + "L, hidden=" + std::to_string(mc.hidden_size) +
            ", head_dim=" + std::to_string(mc.head_dim) +
            ") parsed cleanly, but CUDA kernels for non-Glimmer dims are not yet wired (Phase 1B-2)");
    delete E; return nullptr;
  }
  if (E->cfg.eos_token_id <= 0) E->cfg.eos_token_id = mc.eos_token_id;
  E->embed_q = E->archive.require_tensor_any(
      {"embed_tokens.qdata", "embed_tokens.parametrizations.weight.original0",
       "model.language_model.embed_tokens.weight"},
      uint64_t(mc.vocab_size) * (mc.hidden_size / 2), &err);
  E->embed_s = E->archive.require_tensor_any(
      {"embed_tokens.scale", "embed_tokens.parametrizations.weight.original1",
       "model.language_model.embed_tokens.weight_scale"},
      uint64_t(mc.vocab_size) * (mc.hidden_size / 16), &err);
  if (const uint8_t* embed_o3 = E->archive.require_tensor_any(
          {"embed_tokens.inv_scale", "embed_tokens.parametrizations.weight.original3"},
          4, nullptr)) {
    float raw = 1.0f;
    std::memcpy(&raw, embed_o3, 4);
    E->embed_w_pts = 1.0f / raw;
  } else if (const uint8_t* embed_s2 = E->archive.require_tensor(
                 "model.language_model.embed_tokens.weight_scale_2", 4, &err)) {
    float s2 = 1.0f;
    std::memcpy(&s2, embed_s2, 4);
    E->embed_w_pts = s2;
  }
  bool env_no_draft = (std::getenv("SMIDDY_NO_DRAFT") && std::string(std::getenv("SMIDDY_NO_DRAFT")) == "1");
  bool archive_has_draft = smiddy::archive_has_embedded_draft(E->archive);
  bool draft_is_modelopt = false;
  E->has_draft = archive_has_draft && !env_no_draft;
  E->has_draft_conv = E->has_draft && (E->archive.find("draft.layers.0.attention_conv.base_kernel") != nullptr);
  E->has_draft_selector = E->has_draft && (E->archive.find("draft.candidate_selector.hidden_projection.weight") != nullptr);
  if (!archive_has_draft && E->archive.find("draft.hidden_norm.weight") != nullptr) {
    std::fprintf(
        stderr,
        "[smiddy] WARNING: archive contains draft.hidden_norm.weight but no recognized draft.fc.* tensor — embedded drafter NOT loaded!\n");
  }
  if (!archive_has_draft && !env_no_draft && cfg->ptd_path) {
    std::string base_path(cfg->ptd_path);
    while (base_path.size() > 1 && base_path.back() == '/') base_path.pop_back();
    std::vector<std::string> cands;
    if (const char* dm = std::getenv("SMIDDY_DRAFT_MODEL")) {
      if (dm[0] != '\0') cands.emplace_back(dm);
    }
    cands.push_back(base_path + "-assistant");
    cands.push_back(base_path + "/assistant");
    for (const auto& cand : cands) {
      std::error_code ec;
      if (!std::filesystem::exists(cand, ec)) continue;
      std::string derr;
      if (E->draft_archive.open(cand, &derr) &&
          E->draft_archive.find("encoder.fc.weight_scale_2") != nullptr) {
        smiddy::ModelConfig dmc = E->mc;
        if (!smiddy::parse_draft_config(E->draft_archive, &dmc, &derr)) {
          std::fprintf(stderr, "smiddy_engine: skipping companion assistant %s: %s\n", cand.c_str(), derr.c_str());
          E->draft_archive.close();
          continue;
        }
        if (dmc.draft_hidden_size != kDraftDim || dmc.draft_ffn_dim != kDraftFfnDim ||
            dmc.draft_heads != kDraftHeads || dmc.draft_kv_heads != kDraftKvHeads ||
            dmc.draft_head_dim != kDraftHeadDim || dmc.draft_layers <= 0 ||
            dmc.draft_tap_layers.size() != 5) {
          std::fprintf(
              stderr,
              "smiddy_engine: skipping incompatible companion assistant %s "
              "(hidden=%d, ffn=%d, heads=%d/%d, head_dim=%d, layers=%d, taps=%zu)\n",
              cand.c_str(), dmc.draft_hidden_size, dmc.draft_ffn_dim,
              dmc.draft_heads, dmc.draft_kv_heads, dmc.draft_head_dim,
              dmc.draft_layers, dmc.draft_tap_layers.size());
          E->draft_archive.close();
          continue;
        }
        E->mc = std::move(dmc);
        E->has_draft = true;
        E->has_draft_conv = false;
        E->has_draft_selector = false;
        draft_is_modelopt = true;
        std::fprintf(stderr, "smiddy_engine: loaded ModelOpt DFlash1 companion assistant from %s\n", cand.c_str());
        break;
      }
      E->draft_archive.close();
    }
  }
  std::fprintf(
      stderr,
      "[smiddy] Glimmer draft: has_draft=%d (embedded=%d, conv=%d, selector=%d, modelopt=%d, layers=%d)\n",
      E->has_draft ? 1 : 0, archive_has_draft ? 1 : 0, E->has_draft_conv ? 1 : 0,
      E->has_draft_selector ? 1 : 0, draft_is_modelopt ? 1 : 0,
      E->has_draft ? E->mc.draft_layers : 0);

  if (E->has_draft_selector) {
    E->pred_cb = reinterpret_cast<const __nv_bfloat16*>(
        E->archive.require_tensor("draft.candidate_selector.predecessor_codebook.weight",
                                  uint64_t(mc.vocab_size) * kDraftSelectorRank * 2, &err));
    E->succ_cb = reinterpret_cast<const __nv_bfloat16*>(
        E->archive.require_tensor("draft.candidate_selector.successor_codebook.weight",
                                  uint64_t(mc.vocab_size) * kDraftSelectorRank * 2, &err));
  }
  if (!E->embed_q || !E->embed_s || (E->has_draft_selector && (!E->pred_cb || !E->succ_cb))) {
    set_err(err_buf, err_cap, err);
    delete E; return nullptr;
  }

  std::vector<std::pair<const void*, size_t>> archive_keep_ranges;
  archive_keep_ranges.emplace_back(E->embed_q, uint64_t(mc.vocab_size) * (mc.hidden_size / 2));
  archive_keep_ranges.emplace_back(E->embed_s, uint64_t(mc.vocab_size) * (mc.hidden_size / 16));
  if (E->has_draft_selector) {
    archive_keep_ranges.emplace_back(E->pred_cb, uint64_t(mc.vocab_size) * kDraftSelectorRank * 2);
    archive_keep_ranges.emplace_back(E->succ_cb, uint64_t(mc.vocab_size) * kDraftSelectorRank * 2);
  }

  auto fail = [&]() -> SmiddyEngine* { delete E; return nullptr; };
  if (cudaStreamCreate(&E->stream) != cudaSuccess ||
      cudaStreamCreateWithFlags(&E->dma_stream, cudaStreamNonBlocking) != cudaSuccess ||
      init_marlin_scratch(eng_dev, E->stream) != cudaSuccess) {
    set_err(err_buf, err_cap, "CUDA stream / Marlin scratch init failed");
    return fail();
  }

  // Resolve multi-GPU layer-split Pipeline Parallelism stages.
  std::vector<int> dev_list;
  if (gpu_devices && n_gpus > 0) {
    dev_list.assign(gpu_devices, gpu_devices + n_gpus);
  } else if (const char* gd = (std::getenv("SMIDDY_GPU_DEVICES") ? std::getenv("SMIDDY_GPU_DEVICES") : std::getenv("GLIMMER_GPU_DEVICES"))) {
    dev_list = parse_int_csv(gd);
  }
  if (dev_list.empty()) dev_list.push_back(eng_dev);

  int total_cuda_devs = 0;
  if (cudaGetDeviceCount(&total_cuda_devs) != cudaSuccess || total_cuda_devs <= 0) {
    set_err(err_buf, err_cap, "no CUDA devices found");
    return fail();
  }
  for (int d : dev_list) {
    if (d < 0 || d >= total_cuda_devs) {
      set_err(err_buf, err_cap, "invalid CUDA device id in gpu_devices/SMIDDY_GPU_DEVICES");
      return fail();
    }
  }
  if (static_cast<int>(dev_list.size()) > mc.num_layers) {
    dev_list.resize(mc.num_layers);
  }

  std::vector<int> layer_counts;
  if (dev_list.size() > 1) {
    if (gpu_layer_counts && n_gpus == static_cast<int>(dev_list.size())) {
      layer_counts.assign(gpu_layer_counts, gpu_layer_counts + n_gpus);
    } else if (const char* gs = (std::getenv("SMIDDY_GPU_SPLIT") ? std::getenv("SMIDDY_GPU_SPLIT") : std::getenv("GLIMMER_GPU_SPLIT"))) {
      layer_counts = parse_int_csv(gs);
    }
    if (!layer_counts.empty()) {
      int sum = 0;
      bool valid = (layer_counts.size() == dev_list.size());
      for (int c : layer_counts) {
        if (c <= 0) valid = false;
        sum += c;
      }
      if (!valid || sum != mc.num_layers) {
        set_err(err_buf, err_cap, "gpu_layer_counts/SMIDDY_GPU_SPLIT must have n_gpus positive ints summing to num_layers");
        return fail();
      }
    } else {
      // Auto VRAM-balanced split with largest-remainder rounding (reserves ~1.5 GiB on stage 0 for draft+lm_head).
      std::vector<double> eff(dev_list.size(), 0.5);
      double total_eff = 0.0;
      for (size_t s = 0; s < dev_list.size(); ++s) {
        cudaSetDevice(dev_list[s]);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        double gb = static_cast<double>(fb) / (1024.0 * 1024.0 * 1024.0);
        double res = (s == 0) ? 1.5 : 0.1;
        eff[s] = std::max(0.5, gb - res);
        total_eff += eff[s];
      }
      cudaSetDevice(dev_list[0]);
      layer_counts.assign(dev_list.size(), 1);
      int rem_layers = mc.num_layers - static_cast<int>(dev_list.size());
      std::vector<std::pair<double, size_t>> fracs;
      int assigned = static_cast<int>(dev_list.size());
      for (size_t s = 0; s < dev_list.size(); ++s) {
        double exact = (eff[s] / total_eff) * rem_layers;
        int whole = static_cast<int>(std::floor(exact));
        layer_counts[s] += whole;
        assigned += whole;
        fracs.push_back({exact - whole, s});
      }
      std::sort(fracs.begin(), fracs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      for (int k = 0; k < mc.num_layers - assigned; ++k) {
        layer_counts[fracs[k % fracs.size()].second] += 1;
      }
    }
  } else {
    layer_counts.push_back(mc.num_layers);
  }

  E->stages.resize(dev_list.size());
  E->layer_to_stage.assign(mc.num_layers, 0);
  {
    int cur_l = 0;
    for (size_t s = 0; s < dev_list.size(); ++s) {
      auto& st = E->stages[s];
      st.stage_id = static_cast<int>(s);
      st.dev_id = dev_list[s];
      st.layer_start = cur_l;
      st.layer_end = cur_l + layer_counts[s];
      for (int i = st.layer_start; i < st.layer_end; ++i) E->layer_to_stage[i] = static_cast<int>(s);
      cur_l = st.layer_end;

      cudaSetDevice(st.dev_id);
      int maj = 0, minr = 0;
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, st.dev_id);
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, st.dev_id);
      st.cc = maj * 10 + minr;
      if (const char* fcc = (std::getenv("SMIDDY_FORCE_CC") ? std::getenv("SMIDDY_FORCE_CC") : std::getenv("GLIMMER_FORCE_CC"))) {
        int v = std::atoi(fcc);
        if (v >= 80 && v <= 130) st.cc = v;
      }
      st.has_w4a4 = (st.cc >= 120);
      st.has_w4a8 = (st.cc >= 89);
      st.qkv_mode = (E->prefill_qkv_a4 && st.has_w4a4) ? MarlinMode::W4A4 : (st.has_w4a8 ? MarlinMode::W4A8 : MarlinMode::W4A16);
      st.o_mode = (E->prefill_o_mode == 2 && st.has_w4a4) ? MarlinMode::W4A4 : ((E->prefill_o_mode >= 1 && st.has_w4a8) ? MarlinMode::W4A8 : MarlinMode::W4A16);
      st.tgt_mlp_mode = st.has_w4a4 ? MarlinMode::W4A4 : (st.has_w4a8 ? MarlinMode::W4A8 : MarlinMode::W4A16);
      if (s == 0) {
        st.stream = E->stream;
        eng_dev = st.dev_id;
        E->has_w4a4 = st.has_w4a4;
        E->has_w4a8 = st.has_w4a8;
        E->qkv_mode_active = st.qkv_mode;
        E->o_mode = st.o_mode;
      } else {
        if (cudaStreamCreate(&st.stream) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st.xfer_stream, cudaStreamNonBlocking) != cudaSuccess ||
            init_marlin_scratch(st.dev_id, st.stream) != cudaSuccess) {
          set_err(err_buf, err_cap, "CUDA stream / Marlin scratch init failed on secondary GPU");
          return fail();
        }
      }
      if (E->stages.size() > 1) {
        cudaEventCreateWithFlags(&st.done_ev, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&st.xfer_ev, cudaEventDisableTiming);
      }
    }
    if (E->stages.size() > 1) {
      auto enable_peer = [](int a, int b) -> bool {
        if (a == b) return true;
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, a, b) != cudaSuccess || !can) return false;
        cudaSetDevice(a);
        cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) {
          cudaGetLastError();
          return true;
        }
        return (e == cudaSuccess);
      };
      for (size_t s = 1; s < E->stages.size(); ++s) {
        int prev_d = E->stages[s - 1].dev_id;
        int cur_d = E->stages[s].dev_id;
        int z_d = E->stages[0].dev_id;
        E->stages[s].can_p2p_prev = enable_peer(cur_d, prev_d);
        if (enable_peer(prev_d, cur_d)) E->stages[s].can_p2p_prev = true;
        E->stages[s].can_p2p_zero = enable_peer(z_d, cur_d);
        if (enable_peer(cur_d, z_d)) E->stages[s].can_p2p_zero = true;
      }
    }
    cudaSetDevice(E->stages[0].dev_id);
  }

  // 1..N offload L.down (74.8 MB each); N+1..2N additionally offload L.gate_up (149.5 MB each)
  // to minimize PCIe bytes per step on 12 GB GPUs (RTX 5070 / 4070 / 3060).
  int off_pool = (E->stages.size() > 1) ? E->stages[0].layer_end : mc.num_layers;
  int off_n = std::clamp(cfg->offload_mlps, 0, 2 * off_pool);
  int down_off_n = std::min(off_n, off_pool);
  int gu_off_n = std::max(0, off_n - off_pool);
  std::vector<bool> offload_mask(mc.num_layers, false);
  int dn_start = (down_off_n <= 17) ? 3 : 1;
  for (int k = 0; k < down_off_n; ++k) {
    int lid = ((k * off_pool) / down_off_n + dn_start) % off_pool;
    while (offload_mask[lid]) lid = (lid + 1) % off_pool;
    offload_mask[lid] = true;
  }
  std::vector<bool> offload_gu_mask(mc.num_layers, false);
  int gu_start = (gu_off_n <= 17) ? 3 : 1;
  for (int k = 0; k < gu_off_n; ++k) {
    int lid = ((k * off_pool) / gu_off_n + gu_start) % off_pool;
    while (offload_gu_mask[lid]) lid = (lid + 1) % off_pool;
    offload_gu_mask[lid] = true;
  }
  for (int i = 0; i < mc.num_layers; ++i) {
    if (offload_mask[i]) E->offloaded_ids.push_back(i);
    if (offload_gu_mask[i]) E->offloaded_gu_ids.push_back(i);
  }

  uint8_t *sq = nullptr, *ss = nullptr, *tb = nullptr, *ts = nullptr;
  if (cudaMalloc(&sq, uint64_t(mc.vocab_padded) * (mc.hidden_size / 2)) != cudaSuccess ||
      cudaMalloc(&ss, uint64_t(mc.vocab_padded) * (mc.hidden_size / 16)) != cudaSuccess) {
    if (sq) cudaFree(sq); if (ss) cudaFree(ss);
    set_err(err_buf, err_cap, "OOM allocating lm_head staging");
    return fail();
  }
  bool will_split_head = (E->has_w4a8 && hi_ids && n_hi >= 128 && n_hi < mc.vocab_size - 128);
  bool lm_head_mo = (E->archive.find("lm_head.b_pack") == nullptr &&
                     E->archive.find("lm_head.qdata") == nullptr &&
                     E->archive.find("lm_head.parametrizations.weight.original0") == nullptr &&
                     E->archive.find("lm_head.weight_scale_2") != nullptr);
  bool lm_ok = lm_head_mo
      ? load_modelopt_nvfp4_concat(E->archive, {"lm_head"}, {mc.vocab_size}, mc.vocab_padded, mc.hidden_size, head_mode, false, false, false, sq, ss, nullptr, nullptr, E->stream, E->lm_head, err_buf, err_cap, E->enable_s6b && !will_split_head)
      : load_std(E->archive, "lm_head", mc.vocab_size, mc.vocab_padded, mc.hidden_size, head_mode, false, false, false, sq, ss, nullptr, nullptr, E->stream, E->lm_head, err_buf, err_cap, marlin_mode_from_int(mc.lm_head_marlin_mode), true, E->enable_s6b && !will_split_head);
  if (!lm_ok) {
    cudaFree(sq); cudaFree(ss); return fail();
  }
  if (will_split_head) {
    // Build zero-extra-VRAM lossless split lm_head: [0..N_hi) ASCII+special, [N_hi..vocab_size) rest.
    std::vector<uint8_t> in_hi(mc.vocab_size, 0);
    E->h_perm.clear();
    E->h_perm.reserve(mc.vocab_padded);
    for (int i = 0; i < n_hi; ++i) {
      int32_t tid = hi_ids[i];
      if (tid >= 0 && tid < mc.vocab_size && !in_hi[tid]) {
        in_hi[tid] = 1;
        E->h_perm.push_back(tid);
      }
    }
    int uniq_hi = static_cast<int>(E->h_perm.size());
    int n_hi_pad = ((uniq_hi + 127) / 128) * 128;
    if (n_hi_pad >= 128 && n_hi_pad <= mc.vocab_size - 128) {
      std::vector<int32_t> lo_list;
      lo_list.reserve(mc.vocab_size - uniq_hi);
      for (int32_t tid = 0; tid < mc.vocab_size; ++tid) {
        if (!in_hi[tid]) lo_list.push_back(tid);
      }
      int lo_idx = 0;
      while (static_cast<int>(E->h_perm.size()) < n_hi_pad) {
        E->h_perm.push_back(lo_list[lo_idx++]);
      }
      while (lo_idx < static_cast<int>(lo_list.size())) {
        E->h_perm.push_back(lo_list[lo_idx++]);
      }
      for (int32_t tid = mc.vocab_size; tid < mc.vocab_padded; ++tid) {
        E->h_perm.push_back(tid);
      }
      E->h_inv_perm.assign(mc.vocab_padded, 0);
      for (int i = 0; i < mc.vocab_padded; ++i) E->h_inv_perm[E->h_perm[i]] = i;
      E->lm_head_hi_n = n_hi_pad;
      E->lm_head_lo_n = mc.vocab_padded - n_hi_pad;
      E->lm_head_lo_valid = mc.vocab_size - n_hi_pad;

      uint64_t hi_b = uint64_t(E->lm_head_hi_n) * (mc.hidden_size / 2);
      uint64_t hi_s = uint64_t(E->lm_head_hi_n) * (mc.hidden_size / 16);
      uint64_t lo_b = uint64_t(E->lm_head_lo_n) * (mc.hidden_size / 2);
      uint64_t lo_s = uint64_t(E->lm_head_lo_n) * (mc.hidden_size / 16);
      uint8_t *hb = nullptr, *hs = nullptr, *lb = nullptr, *ls = nullptr;
      float* lw = nullptr;
      cudaError_t ce = cudaSuccess;
      ce = cudaMemcpyAsync(sq, E->lm_head.b, hi_b + lo_b, cudaMemcpyDeviceToDevice, E->stream);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, E->lm_head.s, hi_s + lo_s, cudaMemcpyDeviceToDevice, E->stream);
      if (ce == cudaSuccess) cudaStreamSynchronize(E->stream);
      float* orig_wpts = E->lm_head.w_pts;
      E->lm_head.w_pts = nullptr;
      E->lm_head.free_all();
      if (ce == cudaSuccess) ce = cudaMalloc(&E->d_perm, size_t(mc.vocab_padded) * 4);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(E->d_perm, E->h_perm.data(), size_t(mc.vocab_padded) * 4, cudaMemcpyHostToDevice, E->stream);
      if (ce == cudaSuccess) ce = cudaMalloc(&hb, hi_b);
      if (ce == cudaSuccess) ce = cudaMalloc(&hs, hi_s);
      if (ce == cudaSuccess) ce = cudaMalloc(&lb, lo_b);
      if (ce == cudaSuccess) ce = cudaMalloc(&ls, lo_s);
      if (ce == cudaSuccess) ce = cudaMalloc(&lw, 4);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(lw, orig_wpts, 4, cudaMemcpyDeviceToDevice, E->stream);
      if (ce == cudaSuccess) ce = marlin_w4a8_permute_rows(sq, ss, E->d_perm, hb, hs, 0, E->lm_head_hi_n, mc.vocab_padded, mc.hidden_size, E->stream);
      if (ce == cudaSuccess) ce = marlin_w4a8_permute_rows(sq, ss, E->d_perm, lb, ls, E->lm_head_hi_n, E->lm_head_lo_n, mc.vocab_padded, mc.hidden_size, E->stream);
      if (ce != cudaSuccess) {
        if (orig_wpts) cudaFree(orig_wpts);
        if (hb) cudaFree(hb); if (hs) cudaFree(hs); if (lb) cudaFree(lb); if (ls) cudaFree(ls); if (lw) cudaFree(lw);
        cudaFree(sq); cudaFree(ss);
        set_err(err_buf, err_cap, std::string("shortlist split lm_head failed: ") + cudaGetErrorString(ce));
        return fail();
      }
      E->lm_head.b = hb; E->lm_head.s = hs; E->lm_head.w_pts = orig_wpts; E->lm_head.b_bytes = hi_b; E->lm_head.s_bytes = hi_s; E->lm_head.s_base = -1;
      E->lm_head_lo.b = lb; E->lm_head_lo.s = ls; E->lm_head_lo.w_pts = lw; E->lm_head_lo.b_bytes = lo_b; E->lm_head_lo.s_bytes = lo_s; E->lm_head_lo.s_base = -1;
      if (E->enable_s6b && (hi_s % 64) == 0 && (lo_s % 64) == 0) {
        int lm_s_base = -1;
        std::string lerr;
        uint64_t full_s = uint64_t(mc.vocab_padded) * (mc.hidden_size / 16);
        uint64_t full_b = uint64_t(mc.vocab_padded) * (mc.hidden_size / 2);
        const uint8_t* raw_ls = E->archive.find("lm_head.s_pack") ? E->archive.require_tensor("lm_head.s_pack", full_s, &lerr) : nullptr;
        const uint8_t* raw_lb = E->archive.find("lm_head.b_pack") ? E->archive.require_tensor("lm_head.b_pack", full_b, &lerr) : nullptr;
        if (raw_ls && raw_lb) {
          bool z_ok = true;
          uint8_t mn = 255, mx = 0;
          size_t n_ch = full_s >> 6;
          for (size_t c = 0; c < n_ch && z_ok; ++c) {
            bool any0 = false, all0 = true;
            for (int j = 0; j < 64; ++j) {
              uint8_t v = raw_ls[(c << 6) + j];
              if (v == 0) any0 = true;
              else { all0 = false; if (v < mn) mn = v; if (v > mx) mx = v; }
            }
            if (any0) {
              if (!all0) { z_ok = false; break; }
              const uint64_t* bp = reinterpret_cast<const uint64_t*>(raw_lb + (c << 9));
              for (int j = 0; j < 64; ++j) if (bp[j] != 0ULL) { z_ok = false; break; }
            }
          }
          if (z_ok && mn <= mx && int(mx) - int(mn) < 64) lm_s_base = int(mn);
        }
        if (lm_s_base >= 0) {
          uint64_t hi_s6 = (hi_s / 4) * 3, lo_s6 = (lo_s / 4) * 3;
          uint8_t *hs6 = nullptr, *ls6 = nullptr;
          if (cudaMalloc(&hs6, hi_s6) == cudaSuccess &&
              cudaMalloc(&ls6, lo_s6) == cudaSuccess &&
              marlin_pack_s6b_device(hs, hi_s, hs6, lm_s_base, true, E->stream) == cudaSuccess &&
              marlin_pack_s6b_device(ls, lo_s, ls6, lm_s_base, true, E->stream) == cudaSuccess) {
            cudaStreamSynchronize(E->stream);
            cudaFree(hs); cudaFree(ls);
            E->lm_head.s = hs6; E->lm_head.s_bytes = hi_s6; E->lm_head.s_base = lm_s_base;
            E->lm_head_lo.s = ls6; E->lm_head_lo.s_bytes = lo_s6; E->lm_head_lo.s_base = lm_s_base;
          } else {
            if (hs6) cudaFree(hs6);
            if (ls6) cudaFree(ls6);
          }
        }
      }
      E->use_split_head = true;
    }
  }
  cudaStreamSynchronize(E->stream);
  cudaFree(sq); cudaFree(ss);
  sq = ss = nullptr;

  size_t free_init_rs = 0, total_vram_rs = 0;
  cudaMemGetInfo(&free_init_rs, &total_vram_rs);
  bool multi_stage_rs = (E->stages.size() > 1);
  int ring_slack = (total_vram_rs >= (22ULL << 30) && cfg->max_ctx >= 16384 && cfg->offload_mlps == 0) ? 4096
                 : (total_vram_rs >= (22ULL << 30) && cfg->max_ctx >= 16384) ? 2048
                 : (multi_stage_rs && cfg->max_ctx >= 8192) ? 2048
                 : (cfg->max_ctx >= 8192 && cfg->offload_mlps <= 16) ? 512
                 : 256;
  if (const char* pc_rs = (std::getenv("SMIDDY_PREFILL_CHUNK") ? std::getenv("SMIDDY_PREFILL_CHUNK") : std::getenv("GLIMMER_PREFILL_CHUNK"))) {
    int v_rs = std::atoi(pc_rs);
    if (v_rs >= 128) {
      int want_rs = std::min(SmiddyEngine::kMaxPrefillM, (v_rs / 64) * 64);
      if (want_rs > ring_slack) ring_slack = want_rs;
    }
  }

  // Load draft weights FIRST while VRAM is nearly empty to avoid peak staging spikes after target layers.
  if (cudaMalloc(&sq, uint64_t(2 * mc.ffn_dim) * (mc.hidden_size / 2)) != cudaSuccess ||
      cudaMalloc(&ss, uint64_t(2 * mc.ffn_dim) * (mc.hidden_size / 16)) != cudaSuccess) {
    if (sq) cudaFree(sq); if (ss) cudaFree(ss);
    set_err(err_buf, err_cap, "OOM allocating MLP/draft staging");
    return fail();
  }
  E->output_norm = load_norm_f32_any(E->archive, "output_norm.weight", "model.language_model.norm.weight", mc.hidden_size, E->stream, err_buf, err_cap);
  if (!E->output_norm) {
    cudaFree(sq); cudaFree(ss); return fail();
  }
  if (E->has_draft) {
    int draft_ring_slack = (total_vram_rs >= (22ULL << 30) && cfg->max_ctx >= 16384 && cfg->offload_mlps == 0)
                         ? 4096
                         : std::min(ring_slack, 1024);
    int draft_cap = std::min(mc.draft_window + draft_ring_slack, cfg->max_ctx + 64);
    E->draft_ring_cap = draft_cap;
    E->dlayers.resize(mc.draft_layers);
    if (draft_is_modelopt) {
      if (!load_modelopt_nvfp4_concat(
              E->draft_archive, {"encoder.fc"}, {kDraftDim}, kDraftDim, 5 * kDraftDim,
              MarlinMode::W4A16, false, false, false, sq, ss, nullptr, nullptr,
              E->stream, E->draft_fc, err_buf, err_cap, E->enable_s6b)) {
        cudaFree(sq); cudaFree(ss); return fail();
      }
      E->draft_hidden_norm = static_cast<__nv_bfloat16*>(
          load_raw(E->draft_archive, "encoder.output_norm_enc.weight", kDraftDim * 2, E->stream, err_buf, err_cap));
      E->draft_out_norm = static_cast<__nv_bfloat16*>(
          load_raw(E->draft_archive, "norm.weight", kDraftDim * 2, E->stream, err_buf, err_cap));
      if (!E->draft_hidden_norm || !E->draft_out_norm) {
        cudaFree(sq); cudaFree(ss); return fail();
      }
      const float draft_rope_theta = (mc.draft_rope_theta > 0.0f) ? mc.draft_rope_theta : 500000.0f;
      std::vector<float> h_inv_freq(kDraftHeadDim / 2);
      for (int j = 0; j < kDraftHeadDim / 2; ++j) {
        h_inv_freq[j] = 1.0f / std::pow(draft_rope_theta, (2.0f * static_cast<float>(j)) / static_cast<float>(kDraftHeadDim));
      }
      MarlinMode mo_draft_mlp = E->has_w4a8 ? MarlinMode::W4A8 : MarlinMode::W4A16;
      for (int i = 0; i < mc.draft_layers; ++i) {
        auto& D = E->dlayers[i];
        std::string p = "layers." + std::to_string(i);
        D.cache_cap = draft_cap;
        D.input_ln = static_cast<__nv_bfloat16*>(load_raw(E->draft_archive, p + ".input_layernorm.weight", kDraftDim * 2, E->stream, err_buf, err_cap));
        D.post_attn_ln = static_cast<__nv_bfloat16*>(load_raw(E->draft_archive, p + ".post_attention_layernorm.weight", kDraftDim * 2, E->stream, err_buf, err_cap));
        D.q_norm = static_cast<__nv_bfloat16*>(load_raw(E->draft_archive, p + ".self_attn.q_norm.weight", kDraftHeadDim * 2, E->stream, err_buf, err_cap));
        D.k_norm = static_cast<__nv_bfloat16*>(load_raw(E->draft_archive, p + ".self_attn.k_norm.weight", kDraftHeadDim * 2, E->stream, err_buf, err_cap));
        if (cudaMalloc(&D.inv_freq, size_t(kDraftHeadDim / 2) * 4) != cudaSuccess ||
            cudaMemcpyAsync(D.inv_freq, h_inv_freq.data(), size_t(kDraftHeadDim / 2) * 4, cudaMemcpyHostToDevice, E->stream) != cudaSuccess) {
          set_err(err_buf, err_cap, "OOM allocating ModelOpt draft inv_freq");
          cudaFree(sq); cudaFree(ss); return fail();
        }
        if (!D.input_ln || !D.post_attn_ln || !D.q_norm || !D.k_norm ||
            !load_modelopt_nvfp4_concat(E->draft_archive, {p + ".self_attn.q_proj"}, {kDraftQDim}, kDraftQDim, kDraftDim, MarlinMode::W4A16, false, false, false, sq, ss, nullptr, nullptr, E->stream, D.q, err_buf, err_cap, E->enable_s6b) ||
            !load_modelopt_nvfp4_concat(E->draft_archive, {p + ".self_attn.k_proj", p + ".self_attn.v_proj"}, {kDraftKvDim, kDraftKvDim}, 2 * kDraftKvDim, kDraftDim, MarlinMode::W4A16, false, false, false, sq, ss, nullptr, nullptr, E->stream, D.kv, err_buf, err_cap, E->enable_s6b) ||
            !load_modelopt_nvfp4_concat(E->draft_archive, {p + ".self_attn.o_proj"}, {kDraftDim}, kDraftDim, kDraftQDim, MarlinMode::W4A16, false, false, false, sq, ss, nullptr, nullptr, E->stream, D.o, err_buf, err_cap, E->enable_s6b) ||
            !load_modelopt_nvfp4_concat(E->draft_archive, {p + ".mlp.gate_proj", p + ".mlp.up_proj"}, {kDraftFfnDim, kDraftFfnDim}, 2 * kDraftFfnDim, kDraftDim, mo_draft_mlp, false, false, false, sq, ss, nullptr, nullptr, E->stream, D.gate_up, err_buf, err_cap, E->enable_s6b) ||
            !load_modelopt_nvfp4_concat(E->draft_archive, {p + ".mlp.down_proj"}, {kDraftDim}, kDraftDim, kDraftFfnDim, mo_draft_mlp, false, false, false, sq, ss, nullptr, nullptr, E->stream, D.down, err_buf, err_cap, E->enable_s6b)) {
          cudaFree(sq); cudaFree(ss); return fail();
        }
        // D.kv is invoked with per_channel=true in emit_draft_body/flush_draft_ctx; expand its shared scale_2 to 2*kDraftKvDim floats.
        float kv_s2 = 1.0f;
        const uint8_t* kv_s2h = E->draft_archive.require_tensor(p + ".self_attn.k_proj.weight_scale_2", 4, nullptr);
        if (kv_s2h) std::memcpy(&kv_s2, kv_s2h, 4);
        std::vector<float> wp(2 * kDraftKvDim, kv_s2);
        if (D.kv.w_pts) cudaFree(D.kv.w_pts);
        D.kv.w_pts = nullptr;
        if (cudaMalloc(&D.kv.w_pts, size_t(2 * kDraftKvDim) * 4) != cudaSuccess ||
            cudaMemcpyAsync(D.kv.w_pts, wp.data(), size_t(2 * kDraftKvDim) * 4, cudaMemcpyHostToDevice, E->stream) != cudaSuccess) {
          set_err(err_buf, err_cap, "OOM expanding ModelOpt draft kv w_pts");
          cudaFree(sq); cudaFree(ss); return fail();
        }
      }
      cudaStreamSynchronize(E->stream);
    } else {
      if (!load_std(E->archive, "draft.fc", kDraftDim, kDraftDim, 5 * kDraftDim, MarlinMode::W4A16, false, false, false, sq, ss, nullptr, nullptr, E->stream, E->draft_fc, err_buf, err_cap, MarlinMode::W4A4, false, E->enable_s6b)) {
        cudaFree(sq); cudaFree(ss); return fail();
      }
      E->draft_hidden_norm = static_cast<__nv_bfloat16*>(load_raw(E->archive, "draft.hidden_norm.weight", kDraftDim * 2, E->stream, err_buf, err_cap));
      E->draft_out_norm = static_cast<__nv_bfloat16*>(load_raw(E->archive, "draft.norm.weight", kDraftDim * 2, E->stream, err_buf, err_cap));
      if (E->has_draft_selector) {
        E->draft_hproj_w = static_cast<__nv_bfloat16*>(load_raw(E->archive, "draft.candidate_selector.hidden_projection.weight", size_t(kDraftSelectorRank) * kDraftDim * 2, E->stream, err_buf, err_cap));
      }
      if (!E->draft_hidden_norm || !E->draft_out_norm || (E->has_draft_selector && !E->draft_hproj_w)) {
        cudaFree(sq); cudaFree(ss); return fail();
      }
      for (int i = 0; i < mc.draft_layers; ++i) {
        auto& D = E->dlayers[i];
        std::string p = "draft.layers." + std::to_string(i);
        D.cache_cap = draft_cap;
        D.input_ln = static_cast<__nv_bfloat16*>(load_raw(E->archive, p + ".input_layernorm.weight", kDraftDim * 2, E->stream, err_buf, err_cap));
        D.post_attn_ln = static_cast<__nv_bfloat16*>(load_raw(E->archive, p + ".post_attention_layernorm.weight", kDraftDim * 2, E->stream, err_buf, err_cap));
        D.q_norm = static_cast<__nv_bfloat16*>(load_raw(E->archive, p + ".self_attn.q_norm.weight", kDraftHeadDim * 2, E->stream, err_buf, err_cap));
        D.k_norm = static_cast<__nv_bfloat16*>(load_raw(E->archive, p + ".self_attn.k_norm.weight", kDraftHeadDim * 2, E->stream, err_buf, err_cap));
        D.inv_freq = static_cast<float*>(load_raw(E->archive, p + ".self_attn.inv_freq", (kDraftHeadDim / 2) * 4, E->stream, err_buf, err_cap));
        if (E->has_draft_conv) {
          D.attn_conv_base = static_cast<__nv_bfloat16*>(load_raw(E->archive, p + ".attention_conv.base_kernel", size_t(2 * kDraftConvTaps) * kDraftDim * 2, E->stream, err_buf, err_cap));
          D.attn_conv_q = static_cast<int8_t*>(load_raw(E->archive, p + ".attention_conv.kernel_projection.q", size_t(kDraftConvProjOut) * kDraftDim, E->stream, err_buf, err_cap));
          D.attn_conv_sc = static_cast<__nv_bfloat16*>(load_raw(E->archive, p + ".attention_conv.kernel_projection.scale", kDraftConvProjOut * 2, E->stream, err_buf, err_cap));
          D.mlp_conv_base = static_cast<__nv_bfloat16*>(load_raw(E->archive, p + ".mlp_conv.base_kernel", size_t(2 * kDraftConvTaps) * kDraftDim * 2, E->stream, err_buf, err_cap));
          D.mlp_conv_q = static_cast<int8_t*>(load_raw(E->archive, p + ".mlp_conv.kernel_projection.q", size_t(kDraftConvProjOut) * kDraftDim, E->stream, err_buf, err_cap));
          D.mlp_conv_sc = static_cast<__nv_bfloat16*>(load_raw(E->archive, p + ".mlp_conv.kernel_projection.scale", kDraftConvProjOut * 2, E->stream, err_buf, err_cap));
        }
        bool has_new_gu = (E->archive.find(p + ".mlp.gate_up.qdata") != nullptr);
        bool conv_ok = !E->has_draft_conv ||
                       (D.attn_conv_base && D.attn_conv_q && D.attn_conv_sc &&
                        D.mlp_conv_base && D.mlp_conv_q && D.mlp_conv_sc);
        if (!D.input_ln || !D.post_attn_ln || !D.q_norm || !D.k_norm || !D.inv_freq || !conv_ok ||
            !load_std(E->archive, p + ".self_attn.q_proj", kDraftQDim, kDraftQDim, kDraftDim, MarlinMode::W4A16, false, false, false, sq, ss, nullptr, nullptr, E->stream, D.q, err_buf, err_cap, MarlinMode::W4A4, false, E->enable_s6b) ||
            !load_draft_kv(E->archive, p, MarlinMode::W4A16, sq, ss, E->stream, D.kv, err_buf, err_cap, E->enable_s6b) ||
            !load_std(E->archive, p + ".self_attn.o_proj", kDraftDim, kDraftDim, kDraftQDim, MarlinMode::W4A16, false, false, false, sq, ss, nullptr, nullptr, E->stream, D.o, err_buf, err_cap, MarlinMode::W4A4, false, E->enable_s6b) ||
            !load_linear(E->archive,
                         has_new_gu ? (p + ".mlp.gate_up.qdata") : (p + ".mlp.gate_up_q"),
                         has_new_gu ? (p + ".mlp.gate_up.scale") : (p + ".mlp.gate_up_s"),
                         has_new_gu ? (p + ".mlp.gate_up.w_pts") : (p + ".mlp.pts_g"),
                         "", 2 * kDraftFfnDim, 2 * kDraftFfnDim, kDraftDim, draft_mlp_mode, false, false, false, sq, ss, nullptr, nullptr, E->stream, D.gate_up, err_buf, err_cap, E->enable_s6b, E->enable_draft_2b) ||
            !load_std(E->archive, p + ".mlp.down_proj", kDraftDim, kDraftDim, kDraftFfnDim, draft_mlp_mode, false, false, false, sq, ss, nullptr, nullptr, E->stream, D.down, err_buf, err_cap, marlin_mode_from_int(mc.draft_down_marlin_mode), true, E->enable_s6b, E->enable_draft_2b)) {
          cudaFree(sq); cudaFree(ss); return fail();
        }
      }
      cudaStreamSynchronize(E->stream);
    }
  }

  // Free draft staging buffers before loading target layers per stage.
  cudaStreamSynchronize(E->stream);
  if (sq) cudaFree(sq); if (ss) cudaFree(ss); if (tb) cudaFree(tb); if (ts) cudaFree(ts);
  sq = ss = tb = ts = nullptr;
  E->archive.advise_dontneed(archive_keep_ranges);
  if (E->draft_archive.is_open()) E->draft_archive.advise_dontneed();

  bool has_prepacked_tgt = (E->archive.find("layers.0.mlp.gate_up_proj.b_pack") != nullptr) &&
                           (E->archive.find("layers.0.mlp.down_proj.b_pack") != nullptr) &&
                           (E->archive.find("layers.0.self_attn.qkv_proj.b_pack") != nullptr) &&
                           (E->archive.find("layers.0.self_attn.o_proj.b_pack") != nullptr);

  E->is_tap.assign(mc.num_layers, false);
  E->tap_slot.assign(mc.num_layers, 0);
  if (E->has_draft) {
    for (int t = 0; t < static_cast<int>(mc.draft_tap_layers.size()); ++t) {
      int lid = mc.draft_tap_layers[t];
      if (lid >= 0 && lid < mc.num_layers) { E->is_tap[lid] = true; E->tap_slot[lid] = t; }
    }
  }
  int ring_cap = std::min(mc.sliding_window + ring_slack, cfg->max_ctx + 64);
  E->tgt_ring_cap = ring_cap;
  bool nvfp4_kv = (cfg->kv_dtype == 1 || cfg->kv_dtype == 2);
  bool k8_kv = (cfg->kv_dtype == 2);
  E->layers.resize(mc.num_layers);

  for (size_t s = 0; s < E->stages.size(); ++s) {
    auto& st = E->stages[s];
    cudaSetDevice(st.dev_id);
    if (s > 0) {
      st.local_tap_idx.assign(mc.num_layers, -1);
      for (int i = st.layer_start; i < st.layer_end - 1; ++i) {
        if (E->is_tap[i + 1]) {
          st.local_tap_idx[i + 1] = static_cast<int>(st.local_taps.size());
          st.local_taps.push_back({E->tap_slot[i + 1], i + 1});
        }
      }
    }
    bool tgt_mode_match_s = has_prepacked_tgt &&
                            (st.tgt_mlp_mode == marlin_mode_from_int(mc.mlp_marlin_mode)) &&
                            (st.qkv_mode == marlin_mode_from_int(mc.qkv_marlin_mode)) &&
                            (st.o_mode == marlin_mode_from_int(mc.o_marlin_mode));
    uint8_t *ssq = nullptr, *sss = nullptr, *stb = nullptr, *sts = nullptr;
    if (!tgt_mode_match_s) {
      if (cudaMalloc(&ssq, uint64_t(2 * mc.ffn_dim) * (mc.hidden_size / 2)) != cudaSuccess ||
          cudaMalloc(&sss, uint64_t(2 * mc.ffn_dim) * (mc.hidden_size / 16)) != cudaSuccess) {
        if (ssq) cudaFree(ssq); if (sss) cudaFree(sss);
        set_err(err_buf, err_cap, "OOM allocating MLP staging");
        return fail();
      }
      bool need_tb_gu = (s == 0 && !E->offloaded_gu_ids.empty());
      bool need_tb_dn = (s == 0 && !E->offloaded_ids.empty());
      bool need_tb = need_tb_gu || need_tb_dn;
      uint64_t tb_bytes = need_tb_gu ? uint64_t(2 * mc.ffn_dim) * (mc.hidden_size / 2) : uint64_t(mc.hidden_size) * (mc.ffn_dim / 2);
      uint64_t ts_bytes = need_tb_gu ? uint64_t(2 * mc.ffn_dim) * (mc.hidden_size / 16) : uint64_t(mc.hidden_size) * (mc.ffn_dim / 16);
      if (need_tb && (cudaMalloc(&stb, tb_bytes) != cudaSuccess ||
                      cudaMalloc(&sts, ts_bytes) != cudaSuccess)) {
        cudaFree(ssq); cudaFree(sss); if (stb) cudaFree(stb); if (sts) cudaFree(sts);
        set_err(err_buf, err_cap, "OOM allocating MLP staging");
        return fail();
      }
    }
    for (int i = st.layer_start; i < st.layer_end; ++i) {
      auto& L = E->layers[i];
      std::string p = "layers." + std::to_string(i);
      std::string hf_p = "model.language_model.layers." + std::to_string(i);
      bool hf_mo_layer = (E->archive.find(p + ".self_attn.qkv_proj.b_pack") == nullptr &&
                          E->archive.find(p + ".self_attn.qkv_proj.qdata") == nullptr &&
                          E->archive.find(hf_p + ".self_attn.q_proj.weight_scale_2") != nullptr);
      L.is_global = mc.is_global_layer(i);
      L.offloaded = offload_mask[i];
      L.gu_offloaded = offload_gu_mask[i];
      L.cache_cap = L.is_global ? (cfg->max_ctx + 32) : ring_cap;
      if (hf_mo_layer) {
        // MuseGlimmerTextCenteredRMSNorm stores (w - 1.0); shift by +1.0 to match pre-shifted ops_sm120 kernels.
        L.qkv_norm = load_norm_f32_any(E->archive, hf_p + ".input_layernorm.weight", "", mc.hidden_size, st.stream, err_buf, err_cap, /*add_one=*/true);
        L.mlp_norm = load_norm_f32_any(E->archive, hf_p + ".pre_feedforward_layernorm.weight", "", mc.hidden_size, st.stream, err_buf, err_cap, /*add_one=*/true);
        L.post_attn_norm = load_norm_f32_any(E->archive, hf_p + ".post_attention_layernorm.weight", "", mc.hidden_size, st.stream, err_buf, err_cap, /*add_one=*/true);
        L.post_ffn_norm = load_norm_f32_any(E->archive, hf_p + ".post_feedforward_layernorm.weight", "", mc.hidden_size, st.stream, err_buf, err_cap, /*add_one=*/true);
        if (!L.qkv_norm || !L.mlp_norm || !L.post_attn_norm || !L.post_ffn_norm) { if (ssq) cudaFree(ssq); if (sss) cudaFree(sss); if (stb) cudaFree(stb); if (sts) cudaFree(sts); return fail(); }
        if (!L.is_global) {
          int half_d = mc.head_dim / 2;
          std::vector<float> hinv(half_d);
          for (int j = 0; j < half_d; ++j) {
            hinv[j] = 1.0f / std::pow(mc.rope_theta, (2.0f * j) / static_cast<float>(mc.head_dim));
          }
          if (cudaMalloc(&L.inv_freq, size_t(half_d) * 4) != cudaSuccess ||
              cudaMemcpyAsync(L.inv_freq, hinv.data(), size_t(half_d) * 4, cudaMemcpyHostToDevice, st.stream) != cudaSuccess) {
            if (ssq) cudaFree(ssq); if (sss) cudaFree(sss); if (stb) cudaFree(stb); if (sts) cudaFree(sts);
            set_err(err_buf, err_cap, "CUDA alloc/copy failed for computed inv_freq");
            return fail();
          }
          cudaStreamSynchronize(st.stream);
        }
        std::vector<std::string> qkv_ps = {
            hf_p + ".self_attn.q_proj", hf_p + ".self_attn.k_proj",
            hf_p + ".self_attn.v_proj", hf_p + ".self_attn.gate_proj"};
        std::vector<int> qkv_ns = {mc.q_dim(), mc.kv_dim(), mc.kv_dim(), mc.q_dim()};
        // HF rotate_half [0..D/2-1, D/2..D-1] -> ops_sm120 interleaved pairs [0, D/2, 1, D/2+1, ...] on RoPE layers.
        std::vector<int> qkv_rope_hd = {!L.is_global ? mc.head_dim : 0, !L.is_global ? mc.head_dim : 0, 0, 0};
        if (!load_modelopt_nvfp4_concat(E->archive, qkv_ps, qkv_ns, mc.qkv_out_dim(), mc.hidden_size, st.qkv_mode, false, false, false, ssq, sss, stb, sts, st.stream, L.qkv, err_buf, err_cap, E->enable_s6b, &qkv_rope_hd) ||
            !load_modelopt_nvfp4_concat(E->archive, {hf_p + ".self_attn.o_proj"}, {mc.hidden_size}, mc.hidden_size, mc.q_dim(), st.o_mode, false, false, false, ssq, sss, stb, sts, st.stream, L.o, err_buf, err_cap, E->enable_s6b) ||
            !load_modelopt_nvfp4_concat(E->archive, {hf_p + ".mlp.gate_proj", hf_p + ".mlp.up_proj"}, {mc.ffn_dim, mc.ffn_dim}, 2 * mc.ffn_dim, mc.hidden_size, st.tgt_mlp_mode, true, true, L.gu_offloaded, ssq, sss, stb, sts, st.stream, L.gate_up, err_buf, err_cap, E->enable_s6b) ||
            !load_modelopt_nvfp4_concat(E->archive, {hf_p + ".mlp.down_proj"}, {mc.hidden_size}, mc.hidden_size, mc.ffn_dim, st.tgt_mlp_mode, false, true, L.offloaded, ssq, sss, stb, sts, st.stream, L.down, err_buf, err_cap, E->enable_s6b)) {
          if (ssq) cudaFree(ssq); if (sss) cudaFree(sss); if (stb) cudaFree(stb); if (sts) cudaFree(sts); return fail();
        }
      } else {
        L.qkv_norm = static_cast<float*>(load_raw(E->archive, p + ".self_attn.qkv_proj_norm.weight", mc.hidden_size * 4, st.stream, err_buf, err_cap));
        L.mlp_norm = static_cast<float*>(load_raw(E->archive, p + ".mlp.norm.weight", mc.hidden_size * 4, st.stream, err_buf, err_cap));
        L.post_attn_norm = static_cast<float*>(load_raw(E->archive, p + ".post_attn_norm.weight", mc.hidden_size * 4, st.stream, err_buf, err_cap));
        L.post_ffn_norm = static_cast<float*>(load_raw(E->archive, p + ".post_ffn_norm.weight", mc.hidden_size * 4, st.stream, err_buf, err_cap));
        if (!L.qkv_norm || !L.mlp_norm || !L.post_attn_norm || !L.post_ffn_norm) { if (ssq) cudaFree(ssq); if (sss) cudaFree(sss); if (stb) cudaFree(stb); if (sts) cudaFree(sts); return fail(); }
        if (!L.is_global) {
          L.inv_freq = static_cast<float*>(load_raw(E->archive, p + ".self_attn.inv_freq", (mc.head_dim / 2) * 4, st.stream, err_buf, err_cap));
          if (!L.inv_freq) { if (ssq) cudaFree(ssq); if (sss) cudaFree(sss); if (stb) cudaFree(stb); if (sts) cudaFree(sts); return fail(); }
        }
        if (!load_std(E->archive, p + ".self_attn.qkv_proj", mc.qkv_out_dim(), mc.qkv_out_dim(), mc.hidden_size, st.qkv_mode, false, false, false, ssq, sss, stb, sts, st.stream, L.qkv, err_buf, err_cap, marlin_mode_from_int(mc.qkv_marlin_mode), true, E->enable_s6b) ||
            !load_std(E->archive, p + ".self_attn.o_proj", mc.hidden_size, mc.hidden_size, mc.q_dim(), st.o_mode, false, false, false, ssq, sss, stb, sts, st.stream, L.o, err_buf, err_cap, marlin_mode_from_int(mc.o_marlin_mode), true, E->enable_s6b) ||
            !load_std(E->archive, p + ".mlp.gate_up_proj", 2 * mc.ffn_dim, 2 * mc.ffn_dim, mc.hidden_size, st.tgt_mlp_mode, true, true, L.gu_offloaded, ssq, sss, stb, sts, st.stream, L.gate_up, err_buf, err_cap, marlin_mode_from_int(mc.mlp_marlin_mode), true, E->enable_s6b) ||
            !load_std(E->archive, p + ".mlp.down_proj", mc.hidden_size, mc.hidden_size, mc.ffn_dim, st.tgt_mlp_mode, false, true, L.offloaded, ssq, sss, stb, sts, st.stream, L.down, err_buf, err_cap, marlin_mode_from_int(mc.mlp_marlin_mode), true, E->enable_s6b)) {
          if (ssq) cudaFree(ssq); if (sss) cudaFree(sss); if (stb) cudaFree(stb); if (sts) cudaFree(sts); return fail();
        }
      }
      if (((i + 1) % 8) == 0) {
        cudaStreamSynchronize(st.stream);
        E->archive.advise_dontneed(archive_keep_ranges);
      }
    }
    if (s + 1 < E->stages.size()) {
      std::string next_p = "layers." + std::to_string(st.layer_end);
      std::string next_hf = "model.language_model.layers." + std::to_string(st.layer_end);
      st.boundary_next_qkv_norm = load_norm_f32_any(E->archive, next_p + ".self_attn.qkv_proj_norm.weight", next_hf + ".input_layernorm.weight", mc.hidden_size, st.stream, err_buf, err_cap, /*add_one=*/(E->archive.find(next_p + ".self_attn.qkv_proj_norm.weight") == nullptr));
      if (!st.boundary_next_qkv_norm) {
        if (ssq) cudaFree(ssq); if (sss) cudaFree(sss); if (stb) cudaFree(stb); if (sts) cudaFree(sts);
        return fail();
      }
    }
    cudaStreamSynchronize(st.stream);
    if (ssq) cudaFree(ssq); if (sss) cudaFree(sss); if (stb) cudaFree(stb); if (sts) cudaFree(sts);
  }
  cudaSetDevice(E->stages[0].dev_id);

  // Compute cross-stage Tidal anchor flow backwards across stages.
  if (E->stages.size() > 1) {
    for (int s = static_cast<int>(E->stages.size()) - 1; s >= 1; --s) {
      auto& st = E->stages[s];
      bool seen_anchor = false;
      bool need_in = false;
      for (int i = st.layer_start; i < st.layer_end; ++i) {
        if (E->layers[i].is_global && is_tidal_anchor_layer(i)) { seen_anchor = true; break; }
        if (E->layers[i].is_global) { need_in = true; break; }
      }
      if (!seen_anchor && s + 1 < static_cast<int>(E->stages.size()) && E->stages[s + 1].needs_tidal_in) {
        need_in = true;
      }
      st.needs_tidal_in = need_in;
    }
    for (size_t s = 0; s + 1 < E->stages.size(); ++s) {
      E->stages[s].exports_tidal_out = E->stages[s + 1].needs_tidal_in;
    }
  }

  // Allocate KV caches on each layer's owning GPU only after freeing all staging buffers (-224 MB peak VRAM!).
  for (int i = 0; i < mc.num_layers; ++i) {
    auto& L = E->layers[i];
    if (E->stages.size() > 1) cudaSetDevice(E->stages[E->layer_to_stage[i]].dev_id);
    if (nvfp4_kv) {
      size_t r = size_t(mc.num_kv_heads) * L.cache_cap;
      if (k8_kv) {
        if (cudaMalloc(&L.k_q_cache, r * 128) != cudaSuccess ||
            cudaMalloc(&L.v_q_cache, r * 64) != cudaSuccess || cudaMalloc(&L.v_s_cache, r * 8) != cudaSuccess) {
          set_err(err_buf, err_cap, "OOM allocating K8V4 KV cache"); return fail();
        }
        L.k_s_cache = nullptr;
      } else {
        if (cudaMalloc(&L.k_q_cache, r * 64) != cudaSuccess || cudaMalloc(&L.k_s_cache, r * 8) != cudaSuccess ||
            cudaMalloc(&L.v_q_cache, r * 64) != cudaSuccess || cudaMalloc(&L.v_s_cache, r * 8) != cudaSuccess) {
          set_err(err_buf, err_cap, "OOM allocating NVFP4 KV cache"); return fail();
        }
      }
    } else {
      size_t e = size_t(mc.num_kv_heads) * L.cache_cap * mc.head_dim * 2;
      if (cudaMalloc(&L.k_cache, e) != cudaSuccess || cudaMalloc(&L.v_cache, e) != cudaSuccess) {
        set_err(err_buf, err_cap, "OOM allocating BF16 KV cache"); return fail();
      }
    }
  }
  if (E->stages.size() > 1) cudaSetDevice(E->stages[0].dev_id);
  for (int i = 0; i < static_cast<int>(E->dlayers.size()); ++i) {
    auto& D = E->dlayers[i];
    size_t dkv = size_t(kDraftKvHeads) * D.cache_cap * kDraftHeadDim * 2;
    if (cudaMalloc(&D.k_cache, dkv) != cudaSuccess || cudaMalloc(&D.v_cache, dkv) != cudaSuccess) {
      set_err(err_buf, err_cap, "OOM allocating draft KV cache"); return fail();
    }
  }

  if (!E->offloaded_ids.empty()) {
    size_t dn_b = size_t(mc.hidden_size) * (mc.ffn_dim / 2);
    size_t dn_s = 0;
    for (int lid : E->offloaded_ids) dn_s = std::max(dn_s, E->layers[lid].down.s_bytes);
    if (dn_s == 0) dn_s = size_t(mc.hidden_size) * (mc.ffn_dim / 16);
    for (int s = 0; s < 2; ++s) {
      if (cudaMalloc(&E->slots[s].dn_b, dn_b) != cudaSuccess ||
          cudaMalloc(&E->slots[s].dn_s, dn_s) != cudaSuccess ||
          cudaEventCreateWithFlags(&E->slots[s].ready_ev, cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&E->slots[s].done_ev, cudaEventDisableTiming) != cudaSuccess) {
        set_err(err_buf, err_cap, "OOM allocating DMA ring"); return fail();
      }
      cudaEventRecord(E->slots[s].done_ev, E->stream);
    }
  }
  if (!E->offloaded_gu_ids.empty()) {
    size_t gu_b = size_t(2 * mc.ffn_dim) * (mc.hidden_size / 2);
    size_t gu_s = 0;
    for (int lid : E->offloaded_gu_ids) gu_s = std::max(gu_s, E->layers[lid].gate_up.s_bytes);
    if (gu_s == 0) gu_s = size_t(2 * mc.ffn_dim) * (mc.hidden_size / 16);
    for (int s = 0; s < 2; ++s) {
      if (cudaMalloc(&E->gu_slots[s].dn_b, gu_b) != cudaSuccess ||
          cudaMalloc(&E->gu_slots[s].dn_s, gu_s) != cudaSuccess ||
          cudaEventCreateWithFlags(&E->gu_slots[s].ready_ev, cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&E->gu_slots[s].done_ev, cudaEventDisableTiming) != cudaSuccess) {
        set_err(err_buf, err_cap, "OOM allocating gate_up DMA ring"); return fail();
      }
      cudaEventRecord(E->gu_slots[s].done_ev, E->stream);
    }
  }

  auto ma = [&](auto** ptr, size_t bytes) -> bool {
    if (cudaMalloc(ptr, bytes) != cudaSuccess) {
      set_err(err_buf, err_cap, "OOM allocating engine scratch");
      return false;
    }
    return true;
  };
  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

  cudaEventCreateWithFlags(&E->h_in_ev, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&E->tgt_graph_fork_ev, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&E->tgt_graph_join_ev, cudaEventDisableTiming);
  for (int s = 0; s < 2; ++s) {
    cudaEventCreateWithFlags(&E->g_dn_ready_ev[s], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&E->g_dn_done_ev[s], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&E->g_gu_ready_ev[s], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&E->g_gu_done_ev[s], cudaEventDisableTiming);
  }
  const int MM = (E->cfg.tree_size == 64) ? 64 : 32;
  const size_t kMaxPM = SmiddyEngine::kMaxPrefillM;

  // Allocate small non-aliased scratch buffers first so free_b reflects exact space left for pool+tapped.
  if (!ma(&E->d_pos, kMaxPM * 4) || !ma(&E->d_tgt_ids, MM * 4) || !ma(&E->d_draft_ctx, 8) ||
      !ma(&E->d_tgt_step, 3 * sizeof(int32_t)) ||
      !ma(&E->a_fp8_sc, kMaxPM * 4) ||
      !ma(&E->a_fp4_sc, kMaxPM * (mc.hidden_size / 16)) ||
      !ma(&E->mid_fp4_sc, kMaxPM * (mc.ffn_dim / 16)) ||
      !ma(&E->dhproj, MM * kDraftSelectorRank * 4) ||
      !ma(&E->d_topk_vals, MM * 16 * 4) || !ma(&E->d_topk_ids, MM * 16 * 4) ||
      !ma(&E->d_tgt_top_vals, MM * 64 * 4) || !ma(&E->d_tgt_top_ids, MM * 64 * 4) ||
      !ma(&E->d_lo_top_vals, MM * 64 * 4) || !ma(&E->d_lo_top_ids, MM * 64 * 4) ||
      !ma(&E->d_draft_mask_15, 15 * kDraftDim * 2) ||
      !ma(&E->d_tree_mask, MM * sizeof(uint64_t)) ||
      !ma(&E->d_win_nodes, MM * sizeof(int32_t)) ||
      !ma(&E->d_kv_desc, mc.num_layers * sizeof(KvCompactLayerDesc))) {
    return fail();
  }
  if (nvfp4_kv) {
    int s0_n = (E->stages.size() > 1) ? E->stages[0].layer_end : mc.num_layers;
    std::vector<KvCompactLayerDesc> descs(s0_n);
    for (int i = 0; i < s0_n; ++i) {
      descs[i] = {E->layers[i].k_q_cache, E->layers[i].k_s_cache, E->layers[i].v_q_cache,
                  E->layers[i].v_s_cache, E->layers[i].cache_cap, E->layers[i].is_global ? 0 : 1};
    }
    cudaMemcpyAsync(E->d_kv_desc, descs.data(), s0_n * sizeof(KvCompactLayerDesc), cudaMemcpyHostToDevice, E->stream);
  }

  // Alias d_kv_tmp_acc and logits into persistent marlin_workspace (strictly serialized on E->stream).
  size_t ws_bytes = 0;
  float* ws_ptr = get_marlin_workspace(eng_dev, &ws_bytes);
  size_t kv_acc_bytes = size_t(MM) * mc.num_heads * 32 * mc.head_dim * 4;
  if (nvfp4_kv && cfg->max_ctx > 1024) {
    if (ws_ptr && kv_acc_bytes <= ws_bytes) {
      E->d_kv_tmp_acc = ws_ptr;
      E->own_kv_tmp_acc = false;
    } else {
      if (!ma(&E->d_kv_tmp_acc, kv_acc_bytes)) return fail();
      E->own_kv_tmp_acc = true;
    }
    if (!ma(&E->d_kv_tmp_ml, size_t(MM) * mc.num_heads * 32 * 2 * 4)) return fail();
  }
  size_t logits_bytes = size_t(MM) * mc.vocab_padded * 2;
  bool logits_no_sk = (mc.vocab_padded > 16384) &&
                      (!E->use_split_head || (E->lm_head_hi_n > 16384 && E->lm_head_lo_n > 16384));
  if (ws_ptr && logits_no_sk && logits_bytes <= ws_bytes) {
    E->logits = reinterpret_cast<__nv_bfloat16*>(ws_ptr);
    E->own_logits = false;
  } else if (E->d_kv_tmp_acc && E->own_kv_tmp_acc && logits_bytes <= kv_acc_bytes) {
    E->logits = reinterpret_cast<__nv_bfloat16*>(E->d_kv_tmp_acc);
    E->own_logits = false;
  } else {
    if (!ma(&E->logits, logits_bytes)) return fail();
    E->own_logits = true;
  }

  // Reserve tidal buffers (upper-bounded for PM_max so PM sizing below sees exact free_b).
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  bool any_no_w4a4 = false;
  for (const auto& st : E->stages) if (!st.has_w4a4) any_no_w4a4 = true;
  int PM_max = SmiddyEngine::kMaxPrefillM;
  if (any_no_w4a4 && free_b < 768ULL * 1024 * 1024) PM_max = 512;
  if (const char* pc = (std::getenv("SMIDDY_PREFILL_CHUNK") ? std::getenv("SMIDDY_PREFILL_CHUNK") : std::getenv("GLIMMER_PREFILL_CHUNK"))) {
    int v = std::atoi(pc);
    if (v >= 128) PM_max = std::min(PM_max, (v / 64) * 64);
  }
  // SWA ring-buffer safety invariant: prefill writes M=PM keys into slot = pos % tgt_ring_cap
  // BEFORE SDPA reads [start_pos - sliding_window + 1 .. start_pos + M - 1].
  // Unless the ring never wraps (tgt_ring_cap >= max_ctx), enforce PM <= tgt_ring_cap - sliding_window
  // so the tail of a chunk can never overwrite live SWA keys needed by earlier queries in the same chunk.
  if (E->tgt_ring_cap < cfg->max_ctx) {
    int safe_pm = std::max(64, E->tgt_ring_cap - mc.sliding_window);
    PM_max = std::min(PM_max, (safe_pm / 64) * 64);
  }
  if (nvfp4_kv && cfg->max_ctx > 1024) {
    E->tidal_max_blocks = (cfg->max_ctx + 64) / 64 + 1;
    E->tidal_max_sel = std::min(E->tidal_max_blocks, 4 + (PM_max + 63) / 64 + 16 + E->cfg.tidal_topk);
    if (cfg->use_tidal && E->tidal_max_blocks <= 8192) {
      if (!ma(&E->d_tidal_scores, size_t(mc.num_kv_heads) * E->tidal_max_blocks * 4) ||
          !ma(&E->d_tidal_sel, size_t(mc.num_kv_heads) * E->tidal_max_sel * 4) ||
          !ma(&E->d_tidal_cnt, size_t(mc.num_kv_heads) * 4)) {
        return fail();
      }
    }
  }

  // Re-query exact free VRAM right before sizing scratch_pool + tapped (across all stages if multi-GPU).
  cudaMemGetInfo(&free_b, &total_b);
  if (E->stages.size() > 1) {
    std::unordered_map<int, int> stages_per_dev;
    for (const auto& st : E->stages) stages_per_dev[st.dev_id]++;
    size_t min_per_stage = free_b / std::max(1, stages_per_dev[E->stages[0].dev_id]);
    for (size_t s = 1; s < E->stages.size(); ++s) {
      cudaSetDevice(E->stages[s].dev_id);
      size_t fb_s = 0, tb_s = 0;
      cudaMemGetInfo(&fb_s, &tb_s);
      size_t share = fb_s / std::max(1, stages_per_dev[E->stages[s].dev_id]);
      min_per_stage = std::min(min_per_stage, share);
    }
    cudaSetDevice(E->stages[0].dev_id);
    free_b = min_per_stage;
  }
  auto compute_pool_bytes = [&](int pm, int tap_c, size_t* out_sep_bytes) -> size_t {
    int mfr = std::max(MM, std::min(tap_c, 256));
    size_t draft_small = align256(size_t(mfr) * kDraftDim * 2) +
                         align256(size_t(MM) * kDraftDim * 2) +  // dx
                         align256(size_t(MM) * kDraftDim * 2) +  // dh
                         align256(size_t(MM) * kDraftConvProjOut * 2) +  // dc
                         align256(size_t(MM) * kDraftDim * 2) +  // dprep
                         align256(size_t(MM) * kDraftQDim * 2) +  // dq
                         align256(size_t(MM) * kDraftKvDim * 2) +  // dk
                         align256(size_t(MM) * kDraftKvDim * 2) +  // dv
                         align256(size_t(MM) * kDraftQDim * 2) +  // dqr
                         align256(size_t(MM) * kDraftKvDim * 2) +  // dkr
                         align256(size_t(MM) * kDraftKvDim * 2) +  // dkctx
                         align256(size_t(MM) * kDraftKvDim * 2) +  // dvctx
                         align256(size_t(MM) * kDraftQDim * 2) +  // dattn
                         align256(size_t(MM) * kDraftDim * 2) +  // do_out
                         align256(size_t(MM) * kDraftDim * 2);   // dmlp
    if (E->has_w4a4) {
      size_t tgt_end = align256(2 * size_t(pm) * mc.q_dim() * 2) +
                       align256(size_t(pm) * mc.hidden_size * 2) +
                       align256(size_t(pm) * mc.qkv_out_dim() * 2);
      size_t draft_off = align256(std::max<size_t>(size_t(pm) * mc.hidden_size, 16ULL * kDraftFfnDim));
      size_t draft_end = draft_off + draft_small +
                         align256(size_t(MM) * 2 * kDraftFfnDim * 2) +
                         (E->has_w4a8 ? 0 : align256(size_t(MM) * kDraftFfnDim * 2));
      if (out_sep_bytes) *out_sep_bytes = 0;
      return std::max(tgt_end, draft_end);
    }
    size_t tgt_end = align256(size_t(pm) * mc.hidden_size * 2) +
                     align256(size_t(pm) * mc.qkv_out_dim() * 2) +
                     align256(size_t(pm) * mc.q_dim() * 2) +
                     align256(size_t(pm) * mc.q_dim() * 2);
    size_t sep = size_t(pm) * mc.ffn_dim +                          // a_fp8
                 size_t(pm) * mc.hidden_size * 2 +                         // o_out
                 size_t(pm) * 2 * kDraftFfnDim * 2 +                   // dgu
                 (E->has_w4a8 ? 0 : size_t(pm) * kDraftFfnDim * 2);    // dmid
    if (out_sep_bytes) *out_sep_bytes = sep;
    return std::max(tgt_end, draft_small);
  };
  auto total_scratch_need = [&](int pm, int tap_c) -> size_t {
    size_t sep = 0;
    size_t pool = compute_pool_bytes(pm, tap_c, &sep);
    return pool + sep + size_t(tap_c) * 5 * mc.hidden_size * 2;
  };

  constexpr size_t kDriverReserve = 160ULL * 1024 * 1024;
  size_t avail_b = (free_b > kDriverReserve) ? (free_b - kDriverReserve) : 0;
  int PM_min = std::min(256, PM_max);
  int PM = PM_min;
  int tap_cap = MM;
  bool found_fast = false;
  for (int cand = PM_max; cand >= PM_min; cand >>= 1) {
    if (cand < PM_min) break;
    if (total_scratch_need(cand, cand) <= avail_b) {
      PM = cand;
      tap_cap = cand;
      found_fast = true;
      break;
    }
  }
  if (!found_fast) {
    PM = PM_min;
    tap_cap = MM;
  }
  E->prefill_chunk = PM;
  E->tap_cap = tap_cap;
  E->max_flush_rows = std::max(MM, std::min(E->tap_cap, 256));

  size_t sep_unused = 0;
  size_t pool_bytes = compute_pool_bytes(PM, tap_cap, &sep_unused);
  if (!ma(&E->scratch_pool, pool_bytes) ||
      !ma(&E->tapped, size_t(E->tap_cap) * 5 * mc.hidden_size * 2)) {
    return fail();
  }
  uint8_t* pool = E->scratch_pool;
  auto take = [&](size_t& cur, size_t bytes) -> void* {
    void* p = pool + cur;
    cur += align256(bytes);
    return p;
  };

  if (E->has_w4a4) {
    size_t cur_t = 0;
    size_t off_a2 = cur_t;
    cur_t += align256(2 * size_t(PM) * mc.q_dim() * 2);
    E->q_rot = reinterpret_cast<__nv_bfloat16*>(pool + off_a2);
    E->a_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(pool + off_a2);
    E->a_fp4 = pool + off_a2;
    E->attn_out = reinterpret_cast<__nv_bfloat16*>(pool + off_a2 + align256(size_t(PM) * mc.q_dim() * 2));
    E->mid_fp4 = pool + off_a2 + align256(size_t(PM) * (mc.hidden_size / 2));
    E->x = reinterpret_cast<__nv_bfloat16*>(take(cur_t, size_t(PM) * mc.hidden_size * 2));
    size_t off_a1 = cur_t;
    cur_t += align256(size_t(PM) * mc.qkv_out_dim() * 2);
    E->qkv_out = reinterpret_cast<__nv_bfloat16*>(pool + off_a1);
    E->o_out = reinterpret_cast<__nv_bfloat16*>(pool + off_a1);
    E->mlp_out = reinterpret_cast<__nv_bfloat16*>(pool + off_a1);

    size_t cur_d = align256(std::max<size_t>(size_t(PM) * mc.hidden_size, 16ULL * kDraftFfnDim));
    E->dctx = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(E->max_flush_rows) * kDraftDim * 2));
    E->dgu = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * 2 * kDraftFfnDim * 2));
    E->dmid = E->has_w4a8 ? nullptr : reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftFfnDim * 2));
    E->dx = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftDim * 2));
    E->dh = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftDim * 2));
    E->dc = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftConvProjOut * 2));
    E->dprep = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftDim * 2));
    E->dq = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftQDim * 2));
    E->dk = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftKvDim * 2));
    E->dv = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftKvDim * 2));
    E->dqr = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftQDim * 2));
    E->dkr = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftKvDim * 2));
    E->dkctx = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftKvDim * 2));
    E->dvctx = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftKvDim * 2));
    E->dattn = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftQDim * 2));
    E->do_out = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftDim * 2));
    E->dmlp = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftDim * 2));
  } else {
    if (!ma(&E->a_fp8, size_t(PM) * mc.ffn_dim)) return fail();
    E->own_a_fp8 = true;
    if (!ma(&E->o_out, size_t(PM) * mc.hidden_size * 2)) return fail();
    E->own_o_out = true;
    if (!ma(&E->dgu, size_t(PM) * 2 * kDraftFfnDim * 2)) return fail();
    E->own_dgu = true;
    if (!E->has_w4a8) {
      if (!ma(&E->dmid, size_t(PM) * kDraftFfnDim * 2)) return fail();
      E->own_dmid = true;
    }
    size_t cur_t = 0;
    E->x = reinterpret_cast<__nv_bfloat16*>(take(cur_t, size_t(PM) * mc.hidden_size * 2));
    E->qkv_out = reinterpret_cast<__nv_bfloat16*>(take(cur_t, size_t(PM) * mc.qkv_out_dim() * 2));
    E->mlp_out = E->qkv_out;
    E->q_rot = reinterpret_cast<__nv_bfloat16*>(take(cur_t, size_t(PM) * mc.q_dim() * 2));
    E->attn_out = reinterpret_cast<__nv_bfloat16*>(take(cur_t, size_t(PM) * mc.q_dim() * 2));

    size_t cur_d = 0;
    E->dctx = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(E->max_flush_rows) * kDraftDim * 2));
    E->dx = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftDim * 2));
    E->dh = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftDim * 2));
    E->dc = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftConvProjOut * 2));
    E->dprep = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftDim * 2));
    E->dq = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftQDim * 2));
    E->dk = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftKvDim * 2));
    E->dv = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftKvDim * 2));
    E->dqr = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftQDim * 2));
    E->dkr = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftKvDim * 2));
    E->dkctx = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftKvDim * 2));
    E->dvctx = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftKvDim * 2));
    E->dattn = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftQDim * 2));
    E->do_out = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftDim * 2));
    E->dmlp = reinterpret_cast<__nv_bfloat16*>(take(cur_d, size_t(MM) * kDraftDim * 2));
  }
  if (cudaHostAlloc(&E->h_embed, PM * mc.hidden_size * 2, cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&E->h_proj, 15 * kDraftSelectorRank * 4, cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&E->h_topk_vals, MM * 16 * 4, cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&E->h_topk_ids, MM * 16 * 4, cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&E->h_tgt_top_vals, MM * 64 * 4, cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&E->h_tgt_top_ids, MM * 64 * 4, cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&E->h_lo_top_vals, MM * 64 * 4, cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&E->h_lo_top_ids, MM * 64 * 4, cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&E->h_tgt_ids, MM * 4, cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&E->h_pos, PM * 4, cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&E->h_draft_ctx, 8, cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&E->h_tree_mask, MM * sizeof(uint64_t), cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&E->h_win_nodes, MM * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
      cudaHostAlloc(&E->h_tgt_step, 3 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
    set_err(err_buf, err_cap, "cudaHostAlloc failed");
    return fail();
  }
  if (E->has_draft) {
    int32_t mtok = mc.draft_mask_token_id;
    embed_rows_cpu(E->embed_q, E->embed_s, &mtok, 1, false, E->embed_w_pts, mc.vocab_size, mc.hidden_size, mc.norm_eps, E->h_embed);
    for (int r = 0; r < 15; ++r) {
      cudaMemcpyAsync(E->d_draft_mask_15 + size_t(r) * kDraftDim, E->h_embed,
                      kDraftDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, E->stream);
    }
  }
  if (init_dflash_scratch() != cudaSuccess) {
    set_err(err_buf, err_cap, "init_dflash_scratch failed");
    return fail();
  }
  if (E->stages.size() > 1) {
    // Wire stage 0 aliases to primary buffers.
    auto& st0 = E->stages[0];
    st0.x = E->x; st0.qkv_out = E->qkv_out; st0.q_rot = E->q_rot; st0.attn_out = E->attn_out;
    st0.o_out = E->o_out; st0.mlp_out = E->mlp_out; st0.dgu = E->dgu; st0.dmid = E->dmid;
    st0.a_fp8 = E->a_fp8; st0.a_fp8_sc = E->a_fp8_sc;
    st0.a_fp4 = E->a_fp4; st0.a_fp4_sc = E->a_fp4_sc;
    st0.mid_fp4 = E->mid_fp4; st0.mid_fp4_sc = E->mid_fp4_sc;
    st0.d_prefill_ags = E->d_prefill_ags;
    st0.d_pos = E->d_pos; st0.d_tree_mask = E->d_tree_mask; st0.d_tgt_step = E->d_tgt_step;
    st0.d_win_nodes = E->d_win_nodes; st0.d_kv_desc = E->d_kv_desc;
    st0.d_kv_tmp_acc = E->d_kv_tmp_acc; st0.d_kv_tmp_ml = E->d_kv_tmp_ml;
    st0.d_tidal_scores = E->d_tidal_scores; st0.d_tidal_sel = E->d_tidal_sel; st0.d_tidal_cnt = E->d_tidal_cnt;

    // Allocate tiny cross-stage tap receive buffer on Stage 0 + pinned host bounce buffers.
    if (cudaMalloc(&E->d_pp_tap_recv, size_t(PM) * mc.hidden_size * 2) != cudaSuccess ||
        cudaHostAlloc(&E->h_pp_bounce, size_t(PM) * mc.hidden_size * 2, cudaHostAllocDefault) != cudaSuccess) {
      set_err(err_buf, err_cap, "failed allocating multi-GPU PP staging buffers");
      return fail();
    }
    if (cfg->use_tidal && E->tidal_max_sel > 0) {
      if (cudaHostAlloc(&E->h_pp_tidal_sel, size_t(mc.num_kv_heads) * E->tidal_max_sel * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
          cudaHostAlloc(&E->h_pp_tidal_cnt, size_t(mc.num_kv_heads) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        set_err(err_buf, err_cap, "failed allocating multi-GPU PP Tidal bounce buffers");
        return fail();
      }
    }

    // Allocate lightweight target-only scratch buffers on secondary stages.
    for (size_t s = 1; s < E->stages.size(); ++s) {
      auto& st = E->stages[s];
      cudaSetDevice(st.dev_id);
      auto sma = [&](auto** ptr, size_t bytes) -> bool {
        if (cudaMalloc(ptr, bytes) != cudaSuccess) {
          set_err(err_buf, err_cap, "OOM allocating secondary GPU stage scratch");
          return false;
        }
        return true;
      };
      int sn = st.layer_end - st.layer_start;
      if (!sma(&st.d_prefill_ags, sizeof(float)) ||
          !sma(&st.d_pos, kMaxPM * 4) ||
          !sma(&st.d_tgt_step, 3 * sizeof(int32_t)) ||
          !sma(&st.a_fp8_sc, kMaxPM * 4) ||
          !sma(&st.a_fp4_sc, kMaxPM * (mc.hidden_size / 16)) ||
          !sma(&st.mid_fp4_sc, kMaxPM * (mc.ffn_dim / 16)) ||
          !sma(&st.d_tree_mask, MM * sizeof(uint64_t)) ||
          !sma(&st.d_win_nodes, MM * sizeof(int32_t)) ||
          !sma(&st.d_kv_desc, sn * sizeof(KvCompactLayerDesc))) {
        return fail();
      }
      cudaMemcpy(st.d_prefill_ags, &ags_val, sizeof(float), cudaMemcpyHostToDevice);
      if (nvfp4_kv) {
        std::vector<KvCompactLayerDesc> sdescs(sn);
        for (int i = 0; i < sn; ++i) {
          const auto& L = E->layers[st.layer_start + i];
          sdescs[i] = {L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, L.cache_cap, L.is_global ? 0 : 1};
        }
        cudaMemcpyAsync(st.d_kv_desc, sdescs.data(), sn * sizeof(KvCompactLayerDesc), cudaMemcpyHostToDevice, st.stream);
        if (cfg->max_ctx > 1024) {
          size_t sws_bytes = 0;
          float* sws_ptr = get_marlin_workspace(st.dev_id, &sws_bytes);
          if (sws_ptr && kv_acc_bytes <= sws_bytes) {
            st.d_kv_tmp_acc = sws_ptr;
            st.own_kv_tmp_acc = false;
          } else {
            if (!sma(&st.d_kv_tmp_acc, kv_acc_bytes)) return fail();
            st.own_kv_tmp_acc = true;
          }
          if (!sma(&st.d_kv_tmp_ml, size_t(MM) * mc.num_heads * 32 * 2 * 4)) return fail();
          if (cfg->use_tidal && E->tidal_max_blocks <= 8192) {
            if (!sma(&st.d_tidal_scores, size_t(mc.num_kv_heads) * E->tidal_max_blocks * 4) ||
                !sma(&st.d_tidal_sel, size_t(mc.num_kv_heads) * E->tidal_max_sel * 4) ||
                !sma(&st.d_tidal_cnt, size_t(mc.num_kv_heads) * 4)) {
              return fail();
            }
          }
        }
      }
      if (!st.local_taps.empty()) {
        if (!sma(&st.stage_tapped, st.local_taps.size() * size_t(E->tap_cap) * mc.hidden_size * 2)) return fail();
      }
      if (st.has_w4a4) {
        size_t s_pool_b = align256(2 * size_t(PM) * mc.q_dim() * 2) +
                          align256(size_t(PM) * mc.hidden_size * 2) +
                          align256(size_t(PM) * mc.qkv_out_dim() * 2);
        if (!sma(&st.scratch_pool, s_pool_b)) return fail();
        uint8_t* sp = st.scratch_pool;
        size_t sc = 0;
        size_t off_a2 = sc;
        sc += align256(2 * size_t(PM) * mc.q_dim() * 2);
        st.q_rot = reinterpret_cast<__nv_bfloat16*>(sp + off_a2);
        st.a_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(sp + off_a2);
        st.a_fp4 = sp + off_a2;
        st.attn_out = reinterpret_cast<__nv_bfloat16*>(sp + off_a2 + align256(size_t(PM) * mc.q_dim() * 2));
        st.mid_fp4 = sp + off_a2 + align256(size_t(PM) * (mc.hidden_size / 2));
        st.x = reinterpret_cast<__nv_bfloat16*>(sp + sc); sc += align256(size_t(PM) * mc.hidden_size * 2);
        size_t off_a1 = sc;
        st.qkv_out = reinterpret_cast<__nv_bfloat16*>(sp + off_a1);
        st.o_out = reinterpret_cast<__nv_bfloat16*>(sp + off_a1);
        st.mlp_out = reinterpret_cast<__nv_bfloat16*>(sp + off_a1);
      } else {
        if (!sma(&st.a_fp8, size_t(PM) * mc.ffn_dim)) return fail();
        st.own_a_fp8 = true;
        if (!sma(&st.o_out, size_t(PM) * mc.hidden_size * 2)) return fail();
        st.own_o_out = true;
        if (!sma(&st.dgu, size_t(PM) * 2 * mc.ffn_dim * 2)) return fail();
        st.own_dgu = true;
        if (!st.has_w4a8) {
          if (!sma(&st.dmid, size_t(PM) * mc.ffn_dim * 2)) return fail();
          st.own_dmid = true;
        }
        size_t s_pool_b = align256(size_t(PM) * mc.hidden_size * 2) +
                          align256(size_t(PM) * mc.qkv_out_dim() * 2) +
                          align256(size_t(PM) * mc.q_dim() * 2) +
                          align256(size_t(PM) * mc.q_dim() * 2);
        if (!sma(&st.scratch_pool, s_pool_b)) return fail();
        uint8_t* sp = st.scratch_pool;
        size_t sc = 0;
        st.x = reinterpret_cast<__nv_bfloat16*>(sp + sc); sc += align256(size_t(PM) * mc.hidden_size * 2);
        st.qkv_out = reinterpret_cast<__nv_bfloat16*>(sp + sc); sc += align256(size_t(PM) * mc.qkv_out_dim() * 2);
        st.mlp_out = st.qkv_out;
        st.q_rot = reinterpret_cast<__nv_bfloat16*>(sp + sc); sc += align256(size_t(PM) * mc.q_dim() * 2);
        st.attn_out = reinterpret_cast<__nv_bfloat16*>(sp + sc);
      }
      cudaStreamSynchronize(st.stream);
    }
    cudaSetDevice(E->stages[0].dev_id);

    std::string desc = "smiddy_engine: PP enabled (" + std::to_string(E->stages.size()) + " stages, PM=" + std::to_string(PM) + "):";
    for (const auto& st : E->stages) {
      desc += " [s" + std::to_string(st.stage_id) + " dev=" + std::to_string(st.dev_id)
           + " sm_" + std::to_string(st.cc)
           + " L" + std::to_string(st.layer_start) + ".." + std::to_string(st.layer_end - 1)
           + (st.stage_id > 0 ? (st.can_p2p_prev && !E->pp_force_bounce ? " p2p" : " bounce") : "")
           + (st.exports_tidal_out ? " tidal_out" : "")
           + "]";
    }
    std::fprintf(stderr, "%s\n", desc.c_str());
  }

  topk16_bf16(E->logits, 15, mc.vocab_size, mc.vocab_padded, E->d_topk_vals, E->d_topk_ids, E->stream);
  cudaStreamSynchronize(E->stream);
  E->archive.advise_dontneed(archive_keep_ranges);
  if (E->draft_archive.is_open()) E->draft_archive.advise_dontneed();
  E->load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return E;
}

static void build_probs_top64(
    const float vals[64], const int32_t ids[64], const SmiddySampleParams& sp,
    float output_multiplier, float logit_softcap,
    const std::vector<uint8_t>* rep_seen, const std::vector<uint8_t>* pres_seen,
    float probs[64], int& n_kept) {
  const bool greedy_pen = (sp.temperature <= 0.0f);
  float temp = std::max(sp.temperature, 1e-5f);
  int k = (sp.top_k > 0 && sp.top_k < 64) ? sp.top_k : 64;
  const float rep = (sp.repetition_penalty > 0.0f) ? sp.repetition_penalty : 1.0f;
  const bool do_rep = (rep_seen != nullptr && std::abs(rep - 1.0f) > 1e-6f);
  const float pres = sp.presence_penalty;
  const bool do_pres = (pres_seen != nullptr && std::abs(pres) > 1e-6f);
  float sc[64];
  float mx = -1e30f;
  int best_idx = 0;
  for (int i = 0; i < k; ++i) {
    if (!std::isfinite(vals[i])) {
      sc[i] = -1e30f;
      continue;
    }
    float z = vals[i] * output_multiplier;
    if (logit_softcap > 0.0f) {
      z = logit_softcap * std::tanh(z / logit_softcap);
    }
    int32_t tid = ids ? ids[i] : -1;
    if (do_rep && tid >= 0 && static_cast<size_t>(tid) < rep_seen->size() && (*rep_seen)[tid]) {
      z = (z > 0.0f) ? (z / rep) : (z * rep);
    }
    if (do_pres && tid >= 0 && static_cast<size_t>(tid) < pres_seen->size() && (*pres_seen)[tid]) {
      z -= pres;
    }
    sc[i] = z;
    if (z > mx) {
      mx = z;
      best_idx = i;
    }
  }
  if (greedy_pen) {
    for (int i = 0; i < k; ++i) probs[i] = (i == best_idx) ? 1.0f : 0.0f;
    n_kept = k;
    return;
  }
  float sum = 0.0f;
  for (int i = 0; i < k; ++i) {
    float w = std::isfinite(sc[i]) && sc[i] > -1e20f ? std::exp((sc[i] - mx) / temp) : 0.0f;
    probs[i] = w;
    sum += w;
  }
  if (sum <= 0.0f) {
    probs[0] = 1.0f;
    n_kept = 1;
    return;
  }
  float inv = 1.0f / sum;
  for (int i = 0; i < k; ++i) probs[i] *= inv;
  n_kept = k;
  if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
    float cum = 0.0f;
    float kept_sum = 0.0f;
    for (int i = 0; i < k; ++i) {
      cum += probs[i];
      kept_sum += probs[i];
      if (cum >= sp.top_p) {
        n_kept = i + 1;
        break;
      }
    }
    if (kept_sum > 0.0f) {
      float rinv = 1.0f / kept_sum;
      for (int i = 0; i < n_kept; ++i) probs[i] *= rinv;
    }
  }
}

static int32_t sample_from_probs(
    const float probs[64], const int32_t ids[64], int n_kept, float rem, std::mt19937_64& rng) {
  if (rem <= 1e-7f) return ids[0];
  std::uniform_real_distribution<float> dist(0.0f, rem);
  float u = dist(rng);
  float acc = 0.0f;
  int32_t last = ids[0];
  for (int i = 0; i < n_kept; ++i) {
    if (probs[i] <= 0.0f) continue;
    last = ids[i];
    acc += probs[i];
    if (u <= acc) return ids[i];
  }
  return last;
}

static int32_t generate_core(
    SmiddyEngine* E,
    const int32_t* prompt_ids,
    int32_t n_prompt,
    int32_t max_new_tokens,
    int32_t stop_eos,
    const SmiddySampleParams* sample_opt,
    const std::vector<SmiddyEngine::EmbedOverlay>* overlays_opt,
    SmiddyTokenCb on_token,
    void* user_data,
    SmiddyStats* out_stats,
    char* err_buf,
    size_t err_cap) {
  if (!E || !prompt_ids || n_prompt <= 0 || max_new_tokens <= 0) {
    set_err(err_buf, err_cap, "invalid arguments");
    return -1;
  }
  if (n_prompt + 40 >= E->cfg.max_ctx) {
    set_err(err_buf, err_cap, "prompt exceeds configured max_ctx");
    return -2;
  }
  max_new_tokens = std::min(max_new_tokens, E->cfg.max_ctx - n_prompt - 40);
  const bool has_penalties = (sample_opt != nullptr) &&
      ((sample_opt->repetition_penalty > 0.0f && std::abs(sample_opt->repetition_penalty - 1.0f) > 1e-6f) ||
       std::abs(sample_opt->presence_penalty) > 1e-6f);
  bool do_sample = (sample_opt != nullptr && (sample_opt->temperature > 0.0f || has_penalties));
  E->draft_full_head_turn = false;
  SmiddySampleParams sp{};
  if (sample_opt != nullptr) sp = *sample_opt;
  std::mt19937_64 rng(do_sample && sp.seed != 0 ? sp.seed : std::random_device{}());
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  std::vector<uint8_t> rep_seen;
  std::vector<uint8_t> pres_seen;
  const bool do_rep_pen = has_penalties && sp.repetition_penalty > 0.0f && std::abs(sp.repetition_penalty - 1.0f) > 1e-6f;
  const bool do_pres_pen = has_penalties && std::abs(sp.presence_penalty) > 1e-6f;
  if (do_rep_pen) {
    rep_seen.assign(static_cast<size_t>(E->mc.vocab_size), 0u);
    const int ps = std::max(0, n_prompt - 256);
    for (int i = ps; i < n_prompt; ++i) {
      int32_t t = prompt_ids[i];
      if (t >= 0 && t < E->mc.vocab_size) rep_seen[static_cast<size_t>(t)] = 1u;
    }
  }
  if (do_pres_pen) {
    pres_seen.assign(static_cast<size_t>(E->mc.vocab_size), 0u);
  }
  const std::vector<uint8_t>* rep_seen_ptr = do_rep_pen ? &rep_seen : nullptr;
  const std::vector<uint8_t>* pres_seen_ptr = do_pres_pen ? &pres_seen : nullptr;

  auto t_p0 = std::chrono::steady_clock::now();
  bool has_overlays = (overlays_opt != nullptr && !overlays_opt->empty());
  int min_ov_start = n_prompt;
  if (has_overlays) {
    for (const auto& ov : *overlays_opt) {
      min_ov_start = std::min(min_ov_start, ov.start);
    }
    if (min_ov_start < 0) min_ov_start = 0;
  }
  // Exact multi-turn KV prefix reuse. For multimodal prompts, reuse text strictly before the first image overlay.
  static const bool env_prefix_cache_enabled =
      !(std::getenv("SMIDDY_PREFIX_CACHE") && std::string(std::getenv("SMIDDY_PREFIX_CACHE")) == "0");
  const bool prefix_cache_enabled =
      env_prefix_cache_enabled && !(sample_opt && (sample_opt->flags & SMIDDY_SAMPLE_NO_PREFIX_CACHE) != 0u);
  int max_lcp = prefix_cache_enabled ? std::min(static_cast<int>(E->cached_tokens.size()), n_prompt - 1) : 0;
  if (has_overlays) {
    max_lcp = std::min(max_lcp, min_ov_start);
  }
  int lcp = 0;
  while (lcp < max_lcp && E->cached_tokens[lcp] == prompt_ids[lcp]) ++lcp;
  if (E->has_draft) lcp = std::min(lcp, E->cached_draft_len);
  bool tgt_ring_ok = (E->cached_tgt_dirty <= E->tgt_ring_cap) ||
                     (E->cached_tgt_dirty - lcp <= E->tgt_ring_cap - E->mc.sliding_window);
  bool draft_ring_ok = !E->has_draft || (E->cached_draft_dirty <= E->draft_ring_cap) ||
                       (E->cached_draft_dirty - lcp <= E->draft_ring_cap - E->mc.draft_window);
  int gpu_reused = (lcp > 0 && (!E->has_draft || E->cached_draft_len >= lcp) && tgt_ring_ok && draft_ring_ok) ? lcp : 0;

  // Lightweight prefill-end ring snapshot restore when decode wrapped SWA/draft rings (global KV stays on GPU).
  if (prefix_cache_enabled && gpu_reused == 0 && !has_overlays && E->prompt_ring_snap.prompt_len > 0) {
    const auto& s = E->prompt_ring_snap;
    int smax = std::min({static_cast<int>(s.tokens.size()), static_cast<int>(E->cached_tokens.size()), n_prompt - 1});
    int slcp = 0;
    while (slcp < smax && s.tokens[slcp] == prompt_ids[slcp] && E->cached_tokens[slcp] == prompt_ids[slcp]) ++slcp;
    if (E->has_draft) slcp = std::min(slcp, s.draft_len);
    bool st_ok = (s.tgt_dirty <= E->tgt_ring_cap) ||
                 (s.tgt_dirty - slcp <= E->tgt_ring_cap - E->mc.sliding_window);
    bool sd_ok = !E->has_draft || (s.draft_len >= slcp &&
                 ((s.draft_dirty <= E->draft_ring_cap) ||
                  (s.draft_dirty - slcp <= E->draft_ring_cap - E->mc.draft_window)));
    if (slcp > 0 && st_ok && sd_ok && E->restore_prompt_ring_snap()) {
      gpu_reused = slcp;
    }
  }

  // Check host-RAM multi-slot LRU KV prefix cache for a significantly longer match.
  int best_slot_idx = -1;
  int best_slot_reused = 0;
  if (prefix_cache_enabled && E->kv_ram_budget_bytes > 0 && !E->kv_ram_slots.empty()) {
    for (size_t si = 0; si < E->kv_ram_slots.size(); ++si) {
      const auto& sl = E->kv_ram_slots[si];
      int smax = std::min(static_cast<int>(sl.tokens.size()), n_prompt - 1);
      if (has_overlays) smax = std::min(smax, min_ov_start);
      int slcp = 0;
      while (slcp < smax && sl.tokens[slcp] == prompt_ids[slcp]) ++slcp;
      bool st_ok = (sl.tgt_dirty <= E->tgt_ring_cap) ||
                   (sl.tgt_dirty - slcp <= E->tgt_ring_cap - E->mc.sliding_window);
      bool sd_ok = !E->has_draft || (sl.draft_dirty <= E->draft_ring_cap) ||
                   (sl.draft_dirty - slcp <= E->draft_ring_cap - E->mc.draft_window);
      int sre = (slcp > 0 && (!E->has_draft || sl.draft_len >= slcp) && st_ok && sd_ok) ? slcp : 0;
      if (sre > best_slot_reused) {
        best_slot_reused = sre;
        best_slot_idx = static_cast<int>(si);
      }
    }
  }

  int reused = gpu_reused;
  if (best_slot_idx >= 0 && best_slot_reused > gpu_reused + 256) {
    // Move slot out first so saving the outgoing GPU thread cannot invalidate its buffer.
    SmiddyEngine::KvHostSlot incoming = std::move(E->kv_ram_slots[best_slot_idx]);
    E->kv_ram_used_bytes -= incoming.blob.size();
    E->kv_ram_slots.erase(E->kv_ram_slots.begin() + best_slot_idx);
    E->save_gpu_kv_to_ram();
    if (E->restore_ram_kv_to_gpu(incoming)) {
      reused = best_slot_reused;
      E->cached_tokens.resize(reused);
      E->cached_prompt_len = reused;
    } else {
      E->reset_kv_prefix();
      reused = 0;
    }
  } else {
    // Save outgoing thread whenever switching away discards >256 prompt tokens
    // (do NOT snapshot on same-thread next turns that only strip the prior turn's <thought> completion).
    if (E->cached_prompt_len > gpu_reused + 256) {
      E->save_gpu_kv_to_ram();
    }
    if (gpu_reused == 0) {
      E->reset_kv_prefix();
    } else {
      E->cached_tokens.resize(reused);
      E->cached_prompt_len = reused;
    }
  }

  int pos = reused, ctx_start = reused, n_new = 0;
  int draft_start = std::max(0, n_prompt - E->mc.draft_window);
  if (E->tap_cap >= E->prefill_chunk || !E->has_draft) {
    while (pos < n_prompt) {
      int ch = std::min(E->prefill_chunk, n_prompt - pos);
      bool last_chunk = (pos + ch >= n_prompt);
      int flush_lo = E->has_draft ? std::max(pos, draft_start) : pos;
      int flush_hi = E->has_draft ? (last_chunk ? (n_prompt - 1) : (pos + ch)) : pos;
      bool need_tap_all = E->has_draft && ((flush_hi > flush_lo) || last_chunk);
      cudaError_t _ce = E->run_target(
          prompt_ids + pos, ch, pos, false, false,
          nullptr, nullptr, do_sample && last_chunk, need_tap_all, !last_chunk, overlays_opt);
      if (_ce != cudaSuccess) { E->reset_kv_prefix(); set_err(err_buf, err_cap, std::string("CUDA error in prefill: ") + cudaGetErrorString(_ce)); return -1; }
      E->cached_tgt_dirty = std::max(E->cached_tgt_dirty, pos + ch);
      if (flush_hi > flush_lo) {
        _ce = E->flush_draft_ctx(flush_hi - flush_lo, flush_lo, true, flush_lo - pos);
        if (_ce != cudaSuccess) { E->reset_kv_prefix(); set_err(err_buf, err_cap, std::string("CUDA error in prefill draft flush: ") + cudaGetErrorString(_ce)); return -1; }
        E->cached_draft_dirty = std::max(E->cached_draft_dirty, flush_hi);
        ctx_start = flush_hi;
      } else if (pos + ch <= draft_start) {
        ctx_start = pos + ch;
      }
      if (last_chunk) {
        if (E->has_draft && ch > 1) {
          _ce = cudaMemcpyAsync(
              E->tapped, E->tapped + size_t(ch - 1) * (5 * E->mc.hidden_size),
              size_t(5 * E->mc.hidden_size) * sizeof(__nv_bfloat16),
              cudaMemcpyDeviceToDevice, E->stream);
          if (_ce != cudaSuccess) { E->reset_kv_prefix(); set_err(err_buf, err_cap, std::string("CUDA error copying last tap row: ") + cudaGetErrorString(_ce)); return -1; }
        }
        ctx_start = n_prompt - 1;
        n_new = 1;
      }
      pos += ch;
    }
  } else {
    while (pos < n_prompt) {
      if (pos < draft_start && n_prompt - pos > 16) {
        int ch = std::min(E->prefill_chunk, draft_start - pos);
        cudaError_t _ce = E->run_target(prompt_ids + pos, ch, pos, false, false, nullptr, nullptr, false, false, true, overlays_opt);
        if (_ce != cudaSuccess) { E->reset_kv_prefix(); set_err(err_buf, err_cap, std::string("CUDA error in prefill: ") + cudaGetErrorString(_ce)); return -1; }
        E->cached_tgt_dirty = std::max(E->cached_tgt_dirty, pos + ch);
        pos += ch; ctx_start = pos; n_new = 0;
        continue;
      }
      int ch = std::min(16, n_prompt - pos);
      bool last_chunk = (pos + ch >= n_prompt);
      cudaError_t _ce = E->run_target(prompt_ids + pos, ch, pos, false, false, nullptr, nullptr, do_sample && last_chunk, false, false, overlays_opt);
      if (_ce != cudaSuccess) { E->reset_kv_prefix(); set_err(err_buf, err_cap, std::string("CUDA error in prefill: ") + cudaGetErrorString(_ce)); return -1; }
      E->cached_tgt_dirty = std::max(E->cached_tgt_dirty, pos + ch);
      pos += ch; n_new = ch;
      if (pos < n_prompt) {
        int32_t dummy[16];
        _ce = E->run_draft(prompt_ids[pos - 1], n_new, ctx_start, dummy);
        if (_ce != cudaSuccess) { E->reset_kv_prefix(); set_err(err_buf, err_cap, std::string("CUDA error in prefill draft: ") + cudaGetErrorString(_ce)); return -1; }
        E->cached_draft_dirty = std::max(E->cached_draft_dirty, ctx_start + n_new);
        ctx_start += n_new;
      }
    }
  }
  E->cached_tokens.assign(prompt_ids, prompt_ids + n_prompt);
  E->cached_prompt_len = n_prompt;
  E->cached_draft_len = ctx_start;
  if (prefix_cache_enabled && !has_overlays && n_prompt >= 256) {
    E->save_prompt_ring_snap(n_prompt);
  }
  double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_p0).count();

  int32_t anchor = 0;
  if (do_sample) {
    float probs[64];
    int n_kept = 0;
    build_probs_top64(E->h_tgt_top_vals, E->h_tgt_top_ids, sp, E->mc.output_multiplier, E->mc.logit_softcap, rep_seen_ptr, pres_seen_ptr, probs, n_kept);
    anchor = sample_from_probs(probs, E->h_tgt_top_ids, n_kept, 1.0f, rng);
  } else {
    anchor = E->h_tgt_ids[0];
  }
  uint16_t miss_ring = 0;
  auto mark_emitted = [&](int32_t tok) {
    if (do_rep_pen && tok >= 0 && tok < E->mc.vocab_size) rep_seen[static_cast<size_t>(tok)] = 1u;
    if (do_pres_pen && tok >= 0 && tok < E->mc.vocab_size) pres_seen[static_cast<size_t>(tok)] = 1u;
    if (E->use_split_head && !E->draft_full_head_turn) {
      bool is_miss = (tok < 0 || tok >= E->mc.vocab_size || E->h_inv_perm[tok] >= E->lm_head_hi_n);
      miss_ring = static_cast<uint16_t>((miss_ring << 1) | (is_miss ? 1u : 0u));
      if (std::popcount(static_cast<unsigned>(miss_ring)) >= 4) {
        E->draft_full_head_turn = true;
      }
    }
  };
  mark_emitted(anchor);
  int gen_count = 1;
  bool hit_eos = false;
  bool stop_loop = false;
  if (on_token && on_token(anchor, user_data) != 0) stop_loop = true;
  if (stop_eos && anchor == E->cfg.eos_token_id) { hit_eos = true; stop_loop = true; }

  // Sync two-tier flat SAM decoupled from KV prefix reuse (keeps prior turns across compaction/reasoning strip).
  if (E->cfg.sam_in_tree && !stop_loop) {
    int p_lcp = 0;
    int max_pl = std::min(static_cast<int>(E->sam_last_prompt.size()), n_prompt);
    while (p_lcp < max_pl && E->sam_last_prompt[p_lcp] == prompt_ids[p_lcp]) ++p_lcp;
    if (E->sam_synced && E->sam_hist.size() == static_cast<size_t>(reused) &&
        reused > 0 && n_prompt - reused <= 131072) {
      E->sam.extend(prompt_ids + reused, static_cast<size_t>(n_prompt - reused));
      E->sam_hist.insert(E->sam_hist.end(), prompt_ids + reused, prompt_ids + n_prompt);
    } else if (p_lcp >= 64 && E->sam.size() > 0) {
      // Prompt diverged (e.g. reasoning stripped or compaction) — keep prior context separated by kDocSep!
      E->sam.push(smiddy::SuffixAutomaton::kDocSep);
      int tail_start = std::max(p_lcp, n_prompt - 65536);
      E->sam.extend(prompt_ids + tail_start, static_cast<size_t>(n_prompt - tail_start));
      E->sam_hist.assign(prompt_ids + std::max(0, n_prompt - 65536), prompt_ids + n_prompt);
    } else {
      int hist_start = std::max(0, n_prompt - 131072);
      E->sam.reset();
      E->sam.extend(prompt_ids + hist_start, static_cast<size_t>(n_prompt - hist_start));
      E->sam_hist.assign(prompt_ids + hist_start, prompt_ids + n_prompt);
    }
    E->sam_last_prompt.assign(prompt_ids, prompt_ids + n_prompt);
    E->sam.push(anchor);
    E->sam_hist.push_back(anchor);
    E->sam_synced = true;
  } else {
    E->sam_synced = false;
  }

  int32_t draft_blk[64];
  int32_t tree_parent[64], tree_depth[64], tree_pos[64];
  uint64_t tree_mask[64];
  int32_t sam_toks[64];
  int total_steps = 0, total_acc = 0;
  double draft_ms = 0.0, target_ms = 0.0;
  int req_tree = ((E->cfg.kv_dtype == 1 || E->cfg.kv_dtype == 2) && E->d_kv_tmp_acc != nullptr) ? E->cfg.tree_size : 16;
  bool use_tree = E->has_draft && E->has_draft_selector && (req_tree == 32 || req_tree == 64);
  auto t_d0 = std::chrono::steady_clock::now();
  bool use_tgraph_here = (E->target_graph_mode >= 2) ||
                         (E->target_graph_mode == 1 && E->offloaded_ids.size() <= 8 && E->offloaded_gu_ids.empty());
  while (gen_count < max_new_tokens && !stop_loop) {
    auto s0 = std::chrono::steady_clock::now();
    bool pf0 = (E->prefetched_down_mask != 0 || E->prefetched_gu_mask != 0);
    if (!use_tgraph_here) {
      if (!E->offloaded_gu_ids.empty() && !(E->prefetched_gu_mask & 1)) { E->prefetch_gu(0, 0); E->prefetched_gu_mask |= 1; pf0 = true; }
      if (!E->offloaded_ids.empty() && !(E->prefetched_down_mask & 1)) { E->prefetch_down(0, 0); E->prefetched_down_mask |= 1; pf0 = true; }
    }

    int prop_m = 16;
    bool is_tree_step = false;
    int sam_n = 0, mlen = 0;
    int32_t sam_br_toks[3][32];
    int sam_br_n[3] = {0, 0, 0};
    int sam_br_mlen[3] = {0, 0, 0};
    int sam_br_hits[3] = {0, 0, 0};
    int sam_branches = 0;
    if (E->cfg.sam_in_tree) {
      int max_sam_out = E->enable_sam32 ? 31 : 15;
      if (use_tree && E->tree_mode == 1) {
        sam_branches = E->sam.match_continuations(
            E->sam_hist.data(), static_cast<int>(E->sam_hist.size()),
            3, max_sam_out, sam_br_toks, sam_br_n, sam_br_mlen, sam_br_hits);
        // Query persistent Repo-SAM when session match is missing or short (<8).
        if (E->corpus_sam.size() > 0 && (sam_branches == 0 || sam_br_mlen[0] < 8)) {
          int32_t c_toks[2][32];
          int c_n[2] = {0, 0}, c_ml[2] = {0, 0}, c_h[2] = {0, 0};
          int cn = E->corpus_sam.match_continuations(
              E->sam_hist.data(), static_cast<int>(E->sam_hist.size()),
              2, max_sam_out, c_toks, c_n, c_ml, c_h);
          if (cn > 0) {
            if (sam_branches == 0 || c_ml[0] > sam_br_mlen[0]) {
              // Promote corpus match to branch 0, preserve old branch 0 as branch 1 if present.
              if (sam_branches > 0) {
                sam_br_n[1] = sam_br_n[0];
                sam_br_mlen[1] = sam_br_mlen[0];
                sam_br_hits[1] = sam_br_hits[0];
                std::memcpy(sam_br_toks[1], sam_br_toks[0], sam_br_n[0] * sizeof(int32_t));
                sam_branches = 2;
              } else {
                sam_branches = 1;
              }
              sam_br_n[0] = c_n[0];
              sam_br_mlen[0] = c_ml[0];
              sam_br_hits[0] = c_h[0];
              std::memcpy(sam_br_toks[0], c_toks[0], c_n[0] * sizeof(int32_t));
            } else if (sam_branches < 2 && c_ml[0] >= 6) {
              sam_br_n[1] = c_n[0];
              sam_br_mlen[1] = c_ml[0];
              sam_br_hits[1] = c_h[0];
              std::memcpy(sam_br_toks[1], c_toks[0], c_n[0] * sizeof(int32_t));
              sam_branches = 2;
            }
          }
        }
        if (sam_branches > 0) {
          mlen = sam_br_mlen[0];
          sam_n = sam_br_n[0];
          for (int k = 0; k < sam_n; ++k) sam_toks[k] = sam_br_toks[0][k];
        }
      } else {
        mlen = E->sam.match_continuation(
            E->sam_hist.data(), static_cast<int>(E->sam_hist.size()), 15, sam_toks, &sam_n);
        if (E->corpus_sam.size() > 0 && mlen < 8) {
          int32_t ct[32]; int cn = 0;
          int cml = E->corpus_sam.match_continuation(
              E->sam_hist.data(), static_cast<int>(E->sam_hist.size()), 15, ct, &cn);
          if (cml > mlen) {
            mlen = cml; sam_n = cn;
            std::memcpy(sam_toks, ct, cn * sizeof(int32_t));
          }
        }
      }
    }

    int sam_hits_long = 0;
    bool trigger_sam64 = false;
    if (use_tree && req_tree == 64 && E->enable_sam32 && E->cfg.sam_in_tree) {
      int32_t lt[64]; int ln = 0, lh = 0;
      int lml = E->sam.match_continuation_long(
          E->sam_hist.data(), static_cast<int>(E->sam_hist.size()), 63, lt, &ln, &lh);
      if (E->corpus_sam.size() > 0 && lml < 8) {
        int32_t ct[64]; int cn = 0, ch = 0;
        int cml = E->corpus_sam.match_continuation_long(
            E->sam_hist.data(), static_cast<int>(E->sam_hist.size()), 63, ct, &cn, &ch);
        if (cml > lml) {
          lml = cml; ln = cn; lh = ch;
          std::memcpy(lt, ct, cn * sizeof(int32_t));
        }
      }
      if (lml >= 10 && ln >= 32) {
        mlen = lml; sam_n = ln; sam_hits_long = lh;
        std::memcpy(sam_toks, lt, ln * sizeof(int32_t));
        trigger_sam64 = true;
      }
    }
    bool trigger_sam32 = trigger_sam64 || (use_tree && E->enable_sam32 && E->cfg.sam_in_tree &&
        ((mlen >= 9 && sam_n >= 20) || (mlen >= 7 && sam_n >= 24 && sam_br_hits[0] <= 2)));
    if (trigger_sam32) {
      cudaError_t _fe = E->flush_draft_ctx(n_new, ctx_start, false);
      if (_fe != cudaSuccess) { E->reset_kv_prefix(); set_err(err_buf, err_cap, std::string("CUDA error in sam32 flush: ") + cudaGetErrorString(_fe)); return -1; }
      (void)sam_hits_long;
      prop_m = trigger_sam64 ? 64 : 32;  // exact discrete bucket so target_graphs never thrashes
      int live_m = std::min(prop_m, sam_n + 1);
      draft_blk[0] = anchor;
      tree_parent[0] = -1;
      tree_depth[0] = 0;
      tree_mask[0] = 1ULL;
      tree_pos[0] = pos;
      for (int i = 1; i < live_m; ++i) {
        draft_blk[i] = sam_toks[i - 1];
        tree_parent[i] = i - 1;
        tree_depth[i] = i;
        tree_mask[i] = tree_mask[i - 1] | (1ULL << i);
        tree_pos[i] = pos + i;
      }
      for (int i = live_m; i < prop_m; ++i) {
        draft_blk[i] = anchor;
        tree_parent[i] = -2;
        tree_depth[i] = 1;
        tree_mask[i] = 1ULL << i;
        tree_pos[i] = pos + 1;
      }
      is_tree_step = true;
    } else if (use_tree) {
      cudaError_t _ce = E->run_draft_raw(anchor, n_new, ctx_start);
      if (_ce != cudaSuccess) { E->reset_kv_prefix(); set_err(err_buf, err_cap, std::string("CUDA error in run_draft_raw: ") + cudaGetErrorString(_ce)); return -1; }
      if (E->tree_mode == 1) {
        float eff_base_temp = do_sample ? std::max(E->tree_temp, sp.temperature) : E->tree_temp;
        prop_m = build_tree_optimal_cpu(
            E->h_topk_vals, E->h_topk_ids, E->h_proj, E->pred_cb, E->succ_cb,
            anchor, E->cfg.sam_in_tree ? sam_br_toks : nullptr, sam_br_n, sam_br_mlen,
            E->cfg.sam_in_tree ? sam_branches : 0, req_tree, eff_base_temp, E->tree_alpha,
            E->enable_dscale, E->ema_dft_ms, E->ema_tgt16_ms, E->ema_tgt32_ms,
            draft_blk, tree_parent, tree_depth, tree_mask);
      } else {
        prop_m = build_tree32_cpu(
            E->h_topk_vals, E->h_topk_ids, E->h_proj, E->pred_cb, E->succ_cb,
            anchor, E->cfg.sam_in_tree ? sam_toks : nullptr, sam_n, mlen, req_tree,
            draft_blk, tree_parent, tree_depth, tree_mask);
      }
      for (int i = 0; i < prop_m; ++i) tree_pos[i] = pos + tree_depth[i];
      is_tree_step = true;
    } else if (E->cfg.sam_in_tree && mlen >= 6 && sam_n >= 15) {
      cudaError_t _fe = E->flush_draft_ctx(n_new, ctx_start, false);
      if (_fe != cudaSuccess) { E->reset_kv_prefix(); set_err(err_buf, err_cap, std::string("CUDA error in flush_draft_ctx: ") + cudaGetErrorString(_fe)); return -1; }
      draft_blk[0] = anchor;
      for (int k = 0; k < 15; ++k) draft_blk[k + 1] = sam_toks[k];
      prop_m = 16;
    } else if (!E->has_draft) {
      draft_blk[0] = anchor;
      prop_m = 1;
    } else {
      cudaError_t _ce = E->run_draft(anchor, n_new, ctx_start, draft_blk);
      if (_ce != cudaSuccess) { E->reset_kv_prefix(); set_err(err_buf, err_cap, std::string("CUDA error in run_draft: ") + cudaGetErrorString(_ce)); return -1; }
    }

    auto s1 = std::chrono::steady_clock::now();
    E->cached_draft_dirty = std::max(E->cached_draft_dirty, ctx_start + n_new);
    ctx_start += n_new;
    E->cached_draft_len = ctx_start;
    cudaError_t _ce = E->run_target(
        draft_blk, prop_m, pos, true, pf0,
        is_tree_step ? tree_pos : nullptr,
        is_tree_step ? tree_mask : nullptr,
        do_sample, false, false, nullptr, /*prefetch_next=*/!use_tgraph_here);
    if (_ce != cudaSuccess) { E->reset_kv_prefix(); set_err(err_buf, err_cap, std::string("CUDA error in run_target: ") + cudaGetErrorString(_ce)); return -1; }
    E->cached_tgt_dirty = std::max(E->cached_tgt_dirty, pos + prop_m);
    auto s2 = std::chrono::steady_clock::now();
    double step_dft_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    double step_tgt_ms = std::chrono::duration<double, std::milli>(s2 - s1).count();
    draft_ms += step_dft_ms;
    target_ms += step_tgt_ms;
    if (!trigger_sam32 && step_dft_ms > 0.2 && step_dft_ms < 20.0) {
      E->ema_dft_ms = 0.9 * E->ema_dft_ms + 0.1 * step_dft_ms;
    }
    if (prop_m == 16 && step_tgt_ms > 1.0 && step_tgt_ms < 200.0) {
      E->ema_tgt16_ms = 0.9 * E->ema_tgt16_ms + 0.1 * step_tgt_ms;
    } else if (prop_m == 32 && step_tgt_ms > 1.0 && step_tgt_ms < 200.0) {
      E->ema_tgt32_ms = 0.9 * E->ema_tgt32_ms + 0.1 * step_tgt_ms;
    }

    int acc = 0;
    int32_t bonus = 0;
    if (is_tree_step) {
      int32_t win_nodes[64];
      int n_win = 0;
      win_nodes[n_win++] = 0;
      int cur = 0;
      bool need_compact = false;
      const int max_vstep = (prop_m > 32) ? std::min(prop_m - 1, 63) : (E->enable_sam32 ? 31 : 15);
      for (int step = 0; step < max_vstep; ++step) {
        int match = -1;
        int32_t pred = 0;
        if (do_sample) {
          const float* rv = E->h_tgt_top_vals + static_cast<size_t>(cur) * 64;
          const int32_t* ri = E->h_tgt_top_ids + static_cast<size_t>(cur) * 64;
          float probs[64];
          int n_kept = 0;
          build_probs_top64(rv, ri, sp, E->mc.output_multiplier, E->mc.logit_softcap, rep_seen_ptr, pres_seen_ptr, probs, n_kept);
          float rem = 1.0f;
          for (int i = cur + 1; i < prop_m; ++i) {
            if (tree_parent[i] != cur) continue;
            int32_t ctok = draft_blk[i];
            int idx = -1;
            for (int j = 0; j < n_kept; ++j) {
              if (ri[j] == ctok) { idx = j; break; }
            }
            if (idx >= 0 && probs[idx] > 0.0f && rem > 1e-7f) {
              if (u01(rng) < (probs[idx] / rem)) {
                match = i;
                pred = ctok;
                break;
              }
              rem -= probs[idx];
              probs[idx] = 0.0f;
            }
          }
          if (match < 0) {
            bonus = sample_from_probs(probs, ri, n_kept, rem, rng);
            break;
          }
        } else {
          pred = E->h_tgt_ids[cur];
          for (int i = cur + 1; i < prop_m; ++i) {
            if (tree_parent[i] == cur && draft_blk[i] == pred) { match = i; break; }
          }
          if (match < 0) { bonus = pred; break; }
        }
        if (match != n_win) need_compact = true;
        win_nodes[n_win++] = match;
        mark_emitted(pred);
        ++gen_count; ++acc;
        if (on_token && on_token(pred, user_data) != 0) { stop_loop = true; break; }
        if (stop_eos && pred == E->cfg.eos_token_id) { hit_eos = true; stop_loop = true; break; }
        if (gen_count >= max_new_tokens) { stop_loop = true; break; }
        cur = match;
      }
      if (!stop_loop) {
        if (acc == max_vstep) {
          if (do_sample) {
            const float* rv = E->h_tgt_top_vals + static_cast<size_t>(cur) * 64;
            const int32_t* ri = E->h_tgt_top_ids + static_cast<size_t>(cur) * 64;
            float probs[64]; int n_kept = 0;
            build_probs_top64(rv, ri, sp, E->mc.output_multiplier, E->mc.logit_softcap, rep_seen_ptr, pres_seen_ptr, probs, n_kept);
            bonus = sample_from_probs(probs, ri, n_kept, 1.0f, rng);
          } else {
            bonus = E->h_tgt_ids[cur];
          }
        }
        ++gen_count;
        mark_emitted(bonus);
        if (on_token && on_token(bonus, user_data) != 0) stop_loop = true;
        if (stop_eos && bonus == E->cfg.eos_token_id) { hit_eos = true; stop_loop = true; }
        anchor = bonus;
      }
      if (need_compact) {
        // Async on E->stream (no extra sync); its short tail completes before step t+1's draft sync.
        std::memcpy(E->h_win_nodes, win_nodes, n_win * sizeof(int32_t));
        if (E->stages.size() > 1) {
          for (auto& stg : E->stages) {
            cudaSetDevice(stg.dev_id);
            cudaMemcpyAsync(stg.d_win_nodes, E->h_win_nodes, n_win * sizeof(int32_t), cudaMemcpyHostToDevice, stg.stream);
            compact_kv_nvfp4_all_layers(stg.d_kv_desc, stg.layer_end - stg.layer_start, pos, stg.d_win_nodes, n_win, stg.stream);
          }
          cudaSetDevice(E->stages[0].dev_id);
          compact_rows_bf16_inplace(E->tapped, 5 * E->mc.hidden_size, E->d_win_nodes, n_win, E->stream);
        } else {
          cudaMemcpyAsync(E->d_win_nodes, E->h_win_nodes, n_win * sizeof(int32_t), cudaMemcpyHostToDevice, E->stream);
          compact_kv_nvfp4_all_layers(E->d_kv_desc, E->mc.num_layers, pos, E->d_win_nodes, n_win, E->stream);
          compact_rows_bf16_inplace(E->tapped, 5 * E->mc.hidden_size, E->d_win_nodes, n_win, E->stream);
        }
      }
      for (int k = 0; k < n_win; ++k) E->cached_tokens.push_back(draft_blk[win_nodes[k]]);
      if (E->sam_synced) {
        for (int k = 1; k < n_win; ++k) {
          E->sam.push(draft_blk[win_nodes[k]]);
          E->sam_hist.push_back(draft_blk[win_nodes[k]]);
        }
        if (!stop_loop) {
          E->sam.push(anchor);
          E->sam_hist.push_back(anchor);
        }
      }
    } else {
      int n_draft = prop_m - 1;
      for (int k = 0; k < n_draft; ++k) {
        int32_t ctok = draft_blk[k + 1];
        bool accepted = false;
        int32_t tgt = 0;
        if (do_sample) {
          const float* rv = E->h_tgt_top_vals + static_cast<size_t>(k) * 64;
          const int32_t* ri = E->h_tgt_top_ids + static_cast<size_t>(k) * 64;
          float probs[64]; int n_kept = 0;
          build_probs_top64(rv, ri, sp, E->mc.output_multiplier, E->mc.logit_softcap, rep_seen_ptr, pres_seen_ptr, probs, n_kept);
          int idx = -1;
          for (int j = 0; j < n_kept; ++j) {
            if (ri[j] == ctok) { idx = j; break; }
          }
          if (idx >= 0 && probs[idx] > 0.0f && u01(rng) < probs[idx]) {
            accepted = true;
            tgt = ctok;
          } else {
            float rem = 1.0f;
            if (idx >= 0) { rem -= probs[idx]; probs[idx] = 0.0f; }
            bonus = sample_from_probs(probs, ri, n_kept, rem, rng);
            break;
          }
        } else {
          tgt = E->h_tgt_ids[k];
          if (tgt == ctok) { accepted = true; }
          else { bonus = tgt; break; }
        }
        if (accepted) {
          mark_emitted(tgt);
          ++gen_count; ++acc;
          if (on_token && on_token(tgt, user_data) != 0) { stop_loop = true; break; }
          if (stop_eos && tgt == E->cfg.eos_token_id) { hit_eos = true; stop_loop = true; break; }
          if (gen_count >= max_new_tokens) { stop_loop = true; break; }
        }
      }
      if (!stop_loop) {
        if (acc == n_draft) {
          if (do_sample) {
            const float* rv = E->h_tgt_top_vals + static_cast<size_t>(n_draft) * 64;
            const int32_t* ri = E->h_tgt_top_ids + static_cast<size_t>(n_draft) * 64;
            float probs[64]; int n_kept = 0;
            build_probs_top64(rv, ri, sp, E->mc.output_multiplier, E->mc.logit_softcap, rep_seen_ptr, pres_seen_ptr, probs, n_kept);
            bonus = sample_from_probs(probs, ri, n_kept, 1.0f, rng);
          } else {
            bonus = E->h_tgt_ids[n_draft];
          }
        }
        ++gen_count;
        mark_emitted(bonus);
        if (on_token && on_token(bonus, user_data) != 0) stop_loop = true;
        if (stop_eos && bonus == E->cfg.eos_token_id) { hit_eos = true; stop_loop = true; }
        anchor = bonus;
      }
      for (int k = 0; k <= acc; ++k) E->cached_tokens.push_back(draft_blk[k]);
      if (E->sam_synced) {
        for (int k = 1; k <= acc; ++k) {
          E->sam.push(draft_blk[k]);
          E->sam_hist.push_back(draft_blk[k]);
        }
        if (!stop_loop) {
          E->sam.push(anchor);
          E->sam_hist.push_back(anchor);
        }
      }
    }
    n_new = acc + 1;
    pos += acc + 1;
    total_acc += acc + 1;
    ++total_steps;
  }
  double decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_d0).count();
  // Flush the final step's tapped hidden states so draft KV matches target KV for the next turn.
  if (has_overlays) {
    if (min_ov_start <= 0) {
      E->reset_kv_prefix();
    } else {
      // Keep text KV strictly before the first <|patch|> overlay so subsequent turns reuse the system/text prefix.
      E->cached_tokens.resize(std::min(static_cast<int>(E->cached_tokens.size()), min_ov_start));
      E->cached_prompt_len = std::min(E->cached_prompt_len, min_ov_start);
      E->cached_draft_len = std::min(E->cached_draft_len, min_ov_start);
      E->cached_tgt_dirty = std::min(E->cached_tgt_dirty, pos);
      E->cached_draft_dirty = std::min(E->cached_draft_dirty, std::max(ctx_start, min_ov_start));
      E->sam_synced = false;
    }
  } else if (n_new > 0 && ctx_start + n_new == pos && (!E->has_draft || E->flush_draft_ctx(n_new, ctx_start) == cudaSuccess)) {
    if (E->has_draft) E->cached_draft_dirty = std::max(E->cached_draft_dirty, ctx_start + n_new);
    E->cached_draft_len = ctx_start + n_new;
  } else if (ctx_start + n_new != pos) {
    E->reset_kv_prefix();
  }
  if (out_stats) {
    out_stats->prompt_tokens = n_prompt;
    out_stats->generated_tokens = gen_count;
    out_stats->draft_steps = total_steps;
    out_stats->hit_eos = hit_eos ? 1 : 0;
    out_stats->load_s = E->load_s;
    out_stats->prefill_s = prefill_s;
    out_stats->decode_s = decode_s;
    out_stats->avg_accept = total_steps ? double(total_acc) / total_steps : 0.0;
    out_stats->avg_draft_ms = total_steps ? draft_ms / total_steps : 0.0;
    out_stats->avg_target_ms = total_steps ? target_ms / total_steps : 0.0;
    out_stats->reused_prompt_tokens = reused;
    out_stats->_reserved = 0;
  }
  return 0;
}

SMIDDY_API int32_t smiddy_engine_generate_sampled(
    SmiddyEngine* E,
    const int32_t* prompt_ids,
    int32_t n_prompt,
    int32_t max_new_tokens,
    int32_t stop_eos,
    const SmiddySampleParams* sample_opt,
    SmiddyTokenCb on_token,
    void* user_data,
    SmiddyStats* out_stats,
    char* err_buf,
    size_t err_cap) {
  if (E && E->generic) {
    return E->generic->generate(
        prompt_ids, n_prompt, max_new_tokens, stop_eos, sample_opt,
        on_token, user_data, out_stats, err_buf, err_cap);
  }
  return generate_core(
      E, prompt_ids, n_prompt, max_new_tokens, stop_eos, sample_opt, nullptr,
      on_token, user_data, out_stats, err_buf, err_cap);
}

SMIDDY_API int32_t smiddy_engine_load_vision_archive(
    SmiddyEngine* E,
    const char* vision_path,
    const char* pos_embed_bin_path,
    int32_t pos_emb_ij,
    int32_t keep_on_host,
    char* err_buf,
    size_t err_cap) {
  if (!E) {
    set_err(err_buf, err_cap, "invalid engine pointer for smiddy_engine_load_vision_archive");
    return -1;
  }
  std::string err;
  const smiddy::WeightArchive* src_ar = &E->archive;
  if (vision_path && vision_path[0] != '\0') {
    if (!E->vision_archive.open(vision_path, &err)) {
      set_err(err_buf, err_cap, "failed opening vision archive: " + err);
      return -2;
    }
    src_ar = &E->vision_archive;
  }
  if (!archive_has_vision(*src_ar)) {
    set_err(err_buf, err_cap, "vision archive does not contain vision encoder weights");
    return -2;
  }
  std::string pos_path = (pos_embed_bin_path && pos_embed_bin_path[0] != '\0')
      ? std::string(pos_embed_bin_path)
      : std::string();
  if (!E->vision.load(*src_ar, pos_path, pos_emb_ij, keep_on_host != 0, E->stream, &err)) {
    set_err(err_buf, err_cap, err);
    return -3;
  }
  return 0;
}

SMIDDY_API int32_t smiddy_engine_load_vision(
    SmiddyEngine* E,
    const char* pos_embed_bin_path,
    int32_t pos_emb_ij,
    int32_t keep_on_host,
    char* err_buf,
    size_t err_cap) {
  return smiddy_engine_load_vision_archive(
      E, nullptr, pos_embed_bin_path, pos_emb_ij, keep_on_host, err_buf, err_cap);
}

SMIDDY_API int32_t smiddy_engine_has_vision(const SmiddyEngine* E) {
  return (E && E->vision.loaded()) ? 1 : 0;
}

SMIDDY_API int32_t smiddy_engine_generate_vision(
    SmiddyEngine* E,
    const int32_t* prompt_ids,
    int32_t n_prompt,
    const uint8_t* const* img_rgb_u8,
    const int32_t* img_h,
    const int32_t* img_w,
    const int32_t* img_insert_pos,
    int32_t n_images,
    int32_t max_patches_per_img,
    int32_t max_new_tokens,
    int32_t stop_eos,
    const SmiddySampleParams* sample_opt,
    SmiddyTokenCb on_token,
    void* user_data,
    SmiddyStats* out_stats,
    char* err_buf,
    size_t err_cap) {
  if (!E || !prompt_ids || n_prompt <= 0 || max_new_tokens <= 0 || n_images < 0) {
    set_err(err_buf, err_cap, "invalid arguments to smiddy_engine_generate_vision");
    return -1;
  }
  if (n_images == 0) {
    return generate_core(
        E, prompt_ids, n_prompt, max_new_tokens, stop_eos, sample_opt, nullptr,
        on_token, user_data, out_stats, err_buf, err_cap);
  }
  if (!E->vision.loaded()) {
    set_err(err_buf, err_cap, "vision encoder not loaded");
    return -2;
  }
  if (!img_rgb_u8 || !img_h || !img_w || !img_insert_pos) {
    set_err(err_buf, err_cap, "null image arrays");
    return -1;
  }
  const int32_t image_start_id = E->mc.image_start_token_id;
  const int32_t image_end_id = E->mc.image_end_token_id;
  const int32_t patch_id = E->mc.patch_token_id;
  int max_p = (max_patches_per_img >= 4) ? max_patches_per_img : 4096;

  struct PrepImg {
    std::vector<float> patches;
    int gh = 0, gw = 0, n_toks = 0;
  };
  std::vector<PrepImg> preps(static_cast<size_t>(n_images));
  int total_vis_toks = 0;
  for (int i = 0; i < n_images; ++i) {
    if (img_insert_pos[i] < 0 || img_insert_pos[i] > n_prompt ||
        (i > 0 && img_insert_pos[i] < img_insert_pos[i - 1])) {
      set_err(err_buf, err_cap, "img_insert_pos must be ascending in [0, n_prompt]");
      return -1;
    }
    std::string err;
    if (!vision_preprocess_rgb_u8(
            img_rgb_u8[i], img_h[i], img_w[i], max_p,
            &preps[i].patches, &preps[i].gh, &preps[i].gw, &err)) {
      set_err(err_buf, err_cap, err);
      return -3;
    }
    preps[i].n_toks = (preps[i].gh / kVisDownsample) * (preps[i].gw / kVisDownsample);
    total_vis_toks += preps[i].n_toks;
  }

  __nv_bfloat16* d_vis_all = nullptr;
  if (cudaMalloc(&d_vis_all, size_t(total_vis_toks) * E->mc.hidden_size * 2) != cudaSuccess) {
    set_err(err_buf, err_cap, "failed allocating vision embedding buffer");
    return -4;
  }
  std::vector<int32_t> expanded;
  expanded.reserve(static_cast<size_t>(n_prompt) + total_vis_toks + 2 * n_images);
  std::vector<SmiddyEngine::EmbedOverlay> overlays;
  overlays.reserve(static_cast<size_t>(n_images));
  int prev = 0;
  int vis_off = 0;
  for (int i = 0; i < n_images; ++i) {
    int ins = img_insert_pos[i];
    expanded.insert(expanded.end(), prompt_ids + prev, prompt_ids + ins);
    prev = ins;
    expanded.push_back(image_start_id);
    int ov_start = static_cast<int>(expanded.size());
    expanded.insert(expanded.end(), static_cast<size_t>(preps[i].n_toks), patch_id);
    expanded.push_back(image_end_id);
    int got_n = 0;
    cudaError_t ce = E->vision.encode_patches(
        preps[i].patches.data(), preps[i].gh, preps[i].gw,
        d_vis_all + size_t(vis_off) * E->mc.hidden_size, preps[i].n_toks, &got_n, E->stream);
    if (ce != cudaSuccess || got_n != preps[i].n_toks) {
      cudaFree(d_vis_all);
      set_err(err_buf, err_cap, std::string("vision encode failed: ") + cudaGetErrorString(ce));
      return -5;
    }
    overlays.push_back({ov_start, got_n, d_vis_all + size_t(vis_off) * E->mc.hidden_size});
    vis_off += got_n;
  }
  expanded.insert(expanded.end(), prompt_ids + prev, prompt_ids + n_prompt);

  int32_t rc = generate_core(
      E, expanded.data(), static_cast<int32_t>(expanded.size()),
      max_new_tokens, stop_eos, sample_opt, &overlays,
      on_token, user_data, out_stats, err_buf, err_cap);
  cudaStreamSynchronize(E->stream);
  cudaFree(d_vis_all);
  return rc;
}

SMIDDY_API int32_t smiddy_engine_generate(
    SmiddyEngine* E,
    const int32_t* prompt_ids,
    int32_t n_prompt,
    int32_t max_new_tokens,
    int32_t stop_eos,
    SmiddyTokenCb on_token,
    void* user_data,
    SmiddyStats* out_stats,
    char* err_buf,
    size_t err_cap) {
  return smiddy_engine_generate_sampled(
      E, prompt_ids, n_prompt, max_new_tokens, stop_eos, nullptr,
      on_token, user_data, out_stats, err_buf, err_cap);
}

SMIDDY_API int32_t smiddy_engine_extract_taps_topk(
    SmiddyEngine* E,
    const int32_t* token_ids,
    int32_t n_tokens,
    void* d_out_taps_bf16,
    float* d_out_top64_vals,
    int32_t* d_out_top64_ids,
    char* err_buf,
    size_t err_cap) {
  if (!E || !token_ids || n_tokens <= 0 || !d_out_taps_bf16) {
    set_err(err_buf, err_cap, "invalid arguments to smiddy_engine_extract_taps_topk");
    return -1;
  }
  if (n_tokens > E->cfg.max_ctx) {
    set_err(err_buf, err_cap, "n_tokens exceeds engine max_ctx");
    return -1;
  }
  if (E->use_split_head) {
    set_err(err_buf, err_cap, "smiddy_engine_extract_taps_topk requires an engine created without shortlist");
    return -1;
  }
  bool want_topk = (d_out_top64_vals != nullptr && d_out_top64_ids != nullptr);
  const int32_t max_chunk = (E->cfg.tree_size == 64) ? 64 : 32;
  E->reset_kv_prefix();
  for (int32_t pos = 0; pos < n_tokens; pos += max_chunk) {
    int chunk = std::min(max_chunk, n_tokens - pos);
    cudaError_t ce = E->run_target(
        token_ids + pos, chunk, pos,
        /*need_all_logits=*/want_topk,
        /*slot0_prefetched=*/false,
        /*tree_pos_opt=*/nullptr,
        /*tree_mask_opt=*/nullptr,
        /*want_topk64=*/want_topk,
        /*tap_all=*/true,
        /*skip_lm_head=*/!want_topk);
    if (ce != cudaSuccess) {
      E->reset_kv_prefix();
      set_err(err_buf, err_cap, std::string("CUDA error in extract_taps_topk run_target: ") + cudaGetErrorString(ce));
      return -1;
    }
    uint8_t* tap_dst = static_cast<uint8_t*>(d_out_taps_bf16) +
                       static_cast<size_t>(pos) * (5 * E->mc.hidden_size) * 2;
    ce = cudaMemcpyAsync(
        tap_dst, E->tapped,
        static_cast<size_t>(chunk) * (5 * E->mc.hidden_size) * 2,
        cudaMemcpyDeviceToDevice, E->stream);
    if (ce == cudaSuccess && want_topk) {
      ce = cudaMemcpyAsync(
          d_out_top64_vals + static_cast<size_t>(pos) * 64, E->d_tgt_top_vals,
          static_cast<size_t>(chunk) * 64 * sizeof(float),
          cudaMemcpyDeviceToDevice, E->stream);
    }
    if (ce == cudaSuccess && want_topk) {
      ce = cudaMemcpyAsync(
          d_out_top64_ids + static_cast<size_t>(pos) * 64, E->d_tgt_top_ids,
          static_cast<size_t>(chunk) * 64 * sizeof(int32_t),
          cudaMemcpyDeviceToDevice, E->stream);
    }
    if (ce != cudaSuccess) {
      E->reset_kv_prefix();
      set_err(err_buf, err_cap, std::string("CUDA error copying extract_taps_topk output: ") + cudaGetErrorString(ce));
      return -1;
    }
    if (!want_topk) {
      ce = cudaStreamSynchronize(E->stream);
      if (ce != cudaSuccess) {
        E->reset_kv_prefix();
        set_err(err_buf, err_cap, std::string("CUDA sync error in extract_taps_topk: ") + cudaGetErrorString(ce));
        return -1;
      }
    }
  }
  cudaError_t se = cudaStreamSynchronize(E->stream);
  E->reset_kv_prefix();
  if (se != cudaSuccess) {
    set_err(err_buf, err_cap, std::string("CUDA final sync error in extract_taps_topk: ") + cudaGetErrorString(se));
    return -1;
  }
  return 0;
}

SMIDDY_API int64_t smiddy_engine_sam_ingest(
    SmiddyEngine* engine,
    const int32_t* token_ids,
    int32_t n_tokens,
    int32_t reset_existing) {
  if (!engine || (n_tokens > 0 && !token_ids) || n_tokens < 0) return -1;
  if (reset_existing) engine->corpus_sam.reset();
  if (n_tokens > 0) engine->corpus_sam.ingest_document(token_ids, static_cast<size_t>(n_tokens));
  return static_cast<int64_t>(engine->corpus_sam.size());
}

SMIDDY_API void smiddy_engine_sam_clear(SmiddyEngine* engine) {
  if (!engine) return;
  engine->corpus_sam.reset();
}

SMIDDY_API void smiddy_engine_set_kv_ram_mb(SmiddyEngine* engine, size_t max_mb) {
  if (!engine) return;
  if (engine->generic) {
    engine->generic->set_kv_ram_mb(max_mb);
    return;
  }
  engine->kv_ram_budget_bytes = max_mb * 1024ULL * 1024ULL;
  engine->evict_kv_ram_to_budget(0);
}

SMIDDY_API int32_t smiddy_engine_vram_info(
    const SmiddyEngine* engine, uint64_t* used_bytes, uint64_t* total_bytes) {
  if (engine && engine->stages.size() > 1) {
    std::unordered_set<int> seen;
    uint64_t sum_used = 0, sum_total = 0;
    for (const auto& st : engine->stages) {
      if (!seen.insert(st.dev_id).second) continue;
      if (cudaSetDevice(st.dev_id) != cudaSuccess) return -1;
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaSetDevice(engine->stages[0].dev_id);
        return -1;
      }
      sum_used += static_cast<uint64_t>(total_b - free_b);
      sum_total += static_cast<uint64_t>(total_b);
    }
    cudaSetDevice(engine->stages[0].dev_id);
    if (used_bytes) *used_bytes = sum_used;
    if (total_bytes) *total_bytes = sum_total;
    return 0;
  }
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -1;
  if (used_bytes) *used_bytes = static_cast<uint64_t>(total_b - free_b);
  if (total_bytes) *total_bytes = static_cast<uint64_t>(total_b);
  return 0;
}

SMIDDY_API void smiddy_engine_destroy(SmiddyEngine* engine) {
  delete engine;
}

}  // extern "C"
