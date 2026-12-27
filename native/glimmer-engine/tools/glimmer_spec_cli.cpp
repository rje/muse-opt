// Phase 1B standalone speculative Muse Glimmer 1.5 30B + DFlash2 5-layer drafter
// in pure C++/CUDA (ZERO Python, ZERO PyTorch, ZERO ExecuTorch, ZERO .pte, ZERO LD_PRELOAD).
//
// Fits on a single 16 GB RTX 5080 by keeping `embed_tokens` + selector codebooks in CPU mmap
// and streaming `--offload-mlps N` interleaved target MLPs over an explicit double-buffered
// pinned-host DMA ring on a dedicated non-blocking CUDA stream!
// On 24-32 GB GPUs (RTX 5090/4090/3090), pass `--offload-mlps 0` for 100% VRAM residency.
#include "glimmer/dflash_sm120.h"
#include "glimmer/marlin_sm120.h"
#include "glimmer/ops_sm120.h"
#include "glimmer/ptd_loader.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
  // Optional pinned-host backing when offloaded (b/s are null on GPU).
  uint8_t* h_b = nullptr;
  uint8_t* h_s = nullptr;
  size_t b_bytes = 0;
  size_t s_bytes = 0;
  bool offloaded = false;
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
  uint8_t* k_q_cache = nullptr;
  uint8_t* k_s_cache = nullptr;
  uint8_t* v_q_cache = nullptr;
  uint8_t* v_s_cache = nullptr;
  bool is_global = false;
  bool offloaded = false;
  int cache_cap = 0;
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

  MarlinLinear q, k, v, o, gate_up, down;
  __nv_bfloat16* k_cache = nullptr;
  __nv_bfloat16* v_cache = nullptr;
  int cache_cap = 0;
};

struct DownStageSlot {
  uint8_t* dn_b = nullptr;
  uint8_t* dn_s = nullptr;
  cudaEvent_t ready_ev = nullptr;
  cudaEvent_t done_ev = nullptr;
};

static float g_ue4m3_lut[256];

static void init_ue4m3_lut() {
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
}

static void embed_rows_cpu(
    const uint8_t* q_all, const uint8_t* s_all,
    const int32_t* toks, int M, bool apply_norm, float w_pts,
    __nv_bfloat16* out) {
  static constexpr float kE2M1[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  alignas(32) thread_local float tmp[kTargetDim];
  for (int m = 0; m < M; ++m) {
    int32_t tok = toks[m];
    const uint8_t* qr = q_all + static_cast<size_t>(tok) * (kTargetDim / 2);
    const uint8_t* sr = s_all + static_cast<size_t>(tok) * (kTargetDim / 16);
    float sq = 0.0f;
    __nv_bfloat16* dst = out + static_cast<size_t>(m) * kTargetDim;
    if (apply_norm) {
      for (int blk = 0; blk < kTargetDim / 16; ++blk) {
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
      float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(kTargetDim) + kTargetNormEps);
      for (int c = 0; c < kTargetDim; ++c) dst[c] = __float2bfloat16_rn(tmp[c] * inv_rms);
    } else {
      for (int blk = 0; blk < kTargetDim / 16; ++blk) {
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
}

static MarlinLinear load_linear(
    const glimmer::PtdArchive& ptd,
    const std::string& q_key, const std::string& s_key,
    const std::string& wpts_key, const std::string& ags_key,
    int N_src, int N_dst, int K,
    MarlinMode mode, bool interleave_gu, bool has_act_gs, bool offload_to_host,
    uint8_t* stage_q, uint8_t* stage_s, uint8_t* tmp_b, uint8_t* tmp_s,
    cudaStream_t stream) {
  std::string err;
  uint64_t q_src = static_cast<uint64_t>(N_src) * (K / 2);
  uint64_t s_src = static_cast<uint64_t>(N_src) * (K / 16);
  uint64_t q_dst = static_cast<uint64_t>(N_dst) * (K / 2);
  uint64_t s_dst = static_cast<uint64_t>(N_dst) * (K / 16);

  const uint8_t* qh = ptd.require_tensor(q_key, q_src, &err);
  if (!qh) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }
  const uint8_t* sh = ptd.require_tensor(s_key, s_src, &err);
  if (!sh) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }
  const uint8_t* wph = ptd.require_tensor(wpts_key, 4, &err);
  if (!wph) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }

  MarlinLinear ml;
  ml.N = N_dst;
  ml.K = K;
  ml.b_bytes = q_dst;
  ml.s_bytes = s_dst;
  ml.offloaded = offload_to_host;
  CHECK_CUDA(cudaMalloc(&ml.w_pts, 4));
  CHECK_CUDA(cudaMemcpyAsync(ml.w_pts, wph, 4, cudaMemcpyHostToDevice, stream));
  if (has_act_gs) {
    const uint8_t* agsh = ptd.require_tensor(ags_key, 4, &err);
    if (!agsh) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }
    float raw = 0.0f;
    std::memcpy(&raw, agsh, 4);
    float inv_gs = 1.0f / raw;
    CHECK_CUDA(cudaMalloc(&ml.a_gs, 4));
    CHECK_CUDA(cudaMemcpyAsync(ml.a_gs, &inv_gs, 4, cudaMemcpyHostToDevice, stream));
  }

  if (N_dst > N_src) {
    CHECK_CUDA(cudaMemsetAsync(stage_q + q_src, 0, q_dst - q_src, stream));
    CHECK_CUDA(cudaMemsetAsync(stage_s + s_src, 0, s_dst - s_src, stream));
  }
  CHECK_CUDA(cudaMemcpyAsync(stage_q, qh, q_src, cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(stage_s, sh, s_src, cudaMemcpyHostToDevice, stream));

  if (offload_to_host) {
    CHECK_CUDA(marlin_repack_nvfp4(stage_q, stage_s, tmp_b, tmp_s, N_dst, K, mode, interleave_gu, stream));
    CHECK_CUDA(cudaHostAlloc(&ml.h_b, q_dst, cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&ml.h_s, s_dst, cudaHostAllocDefault));
    CHECK_CUDA(cudaMemcpyAsync(ml.h_b, tmp_b, q_dst, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(ml.h_s, tmp_s, s_dst, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
  } else {
    CHECK_CUDA(cudaMalloc(&ml.b, q_dst));
    CHECK_CUDA(cudaMalloc(&ml.s, s_dst));
    CHECK_CUDA(marlin_repack_nvfp4(stage_q, stage_s, ml.b, ml.s, N_dst, K, mode, interleave_gu, stream));
  }
  return ml;
}

static MarlinLinear load_std(
    const glimmer::PtdArchive& ptd, const std::string& p,
    int N_src, int N_dst, int K, MarlinMode mode, bool gu, bool ags, bool off,
    uint8_t* sq, uint8_t* ss, uint8_t* tb, uint8_t* ts, cudaStream_t st) {
  return load_linear(
      ptd,
      p + ".parametrizations.weight.original0",
      p + ".parametrizations.weight.original1",
      p + ".parametrizations.weight.original2",
      ags ? (p + ".parametrizations.weight.original3") : "",
      N_src, N_dst, K, mode, gu, ags, off, sq, ss, tb, ts, st);
}

static void* load_raw(const glimmer::PtdArchive& ptd, const std::string& name, size_t nbytes, cudaStream_t st) {
  std::string err;
  const uint8_t* h = ptd.require_tensor(name, nbytes, &err);
  if (!h) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }
  void* d = nullptr;
  CHECK_CUDA(cudaMalloc(&d, nbytes));
  CHECK_CUDA(cudaMemcpyAsync(d, h, nbytes, cudaMemcpyHostToDevice, st));
  return d;
}

// Fast CPU DFlash2 CandidateSelector greedy chain walk using GPU-computed top-16 candidates!
// Reads only 240 rows of the CPU-mmapped BF16 codebooks (~120 KB/step, <20 us).
static void draft_select_chain_topk_cpu(
    const float top_vals_all[15 * 16],
    const int32_t top_ids_all[15 * 16],
    const float* h_proj,               // [15, 256]
    const __nv_bfloat16* pred_cb,      // [V, 256] CPU mmap
    const __nv_bfloat16* succ_cb,      // [V, 256] CPU mmap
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

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <aoti_cuda_blob.ptd> [--tokens id0,...] [--gen 120] [--max-ctx 512] [--offload-mlps 8]\n", argv[0]);
    return 2;
  }
  std::string ptd_path = argv[1];
  std::vector<int32_t> prompt_tokens = {200000, 954, 7963, 323, 11698, 373};
  int gen_tokens = 120;
  int max_ctx = 512;
  int offload_mlps = 8;
  bool do_profile = false;
  bool use_draft_graph = true;
  bool use_nvfp4_kv = false;
  bool use_tidal = false;
  int tidal_topk = 128;
  bool stop_eos = false;
  int fill_ctx = 0;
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
    } else if (a == "--tokens-file" && i + 1 < argc) {
      prompt_tokens.clear();
      FILE* fp = std::fopen(argv[++i], "r");
      if (!fp) { std::fprintf(stderr, "ERROR opening tokens file\n"); return 1; }
      long tid = 0;
      while (std::fscanf(fp, "%ld", &tid) == 1) {
        prompt_tokens.push_back(static_cast<int32_t>(tid));
        int ch = std::fgetc(fp);
        if (ch != ',' && ch != ' ' && ch != '\n' && ch != '\r' && ch != '\t' && ch != EOF) {
          std::ungetc(ch, fp);
        }
      }
      std::fclose(fp);
    } else if (a == "--gen" && i + 1 < argc) gen_tokens = std::atoi(argv[++i]);
    else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
    else if (a == "--offload-mlps" && i + 1 < argc) offload_mlps = std::atoi(argv[++i]);
    else if (a == "--kv-dtype" && i + 1 < argc) {
      std::string kv = argv[++i];
      if (kv == "nvfp4") use_nvfp4_kv = true;
      else if (kv == "bf16") use_nvfp4_kv = false;
      else { std::fprintf(stderr, "Unknown --kv-dtype %s\n", kv.c_str()); return 2; }
    } else if (a == "--fill-ctx" && i + 1 < argc) fill_ctx = std::atoi(argv[++i]);
    else if (a == "--tidal") use_tidal = true;
    else if (a == "--tidal-topk" && i + 1 < argc) tidal_topk = std::atoi(argv[++i]);
    else if (a == "--stop-eos") stop_eos = true;
    else if (a == "--profile") do_profile = true;
    else if (a == "--no-draft-graph") use_draft_graph = false;
  }
  if (fill_ctx > 0) {
    std::vector<int32_t> base = prompt_tokens;
    prompt_tokens.clear();
    prompt_tokens.push_back(base[0]);
    while (static_cast<int>(prompt_tokens.size()) < fill_ctx) {
      for (size_t j = 1; j < base.size() && static_cast<int>(prompt_tokens.size()) < fill_ctx; ++j) {
        prompt_tokens.push_back(base[j]);
      }
    }
    if (max_ctx < fill_ctx + gen_tokens + 64) max_ctx = fill_ctx + gen_tokens + 64;
  }

  if (max_ctx < static_cast<int>(prompt_tokens.size()) + gen_tokens + 64) {
    max_ctx = static_cast<int>(prompt_tokens.size()) + gen_tokens + 64;
  }
  init_ue4m3_lut();

  auto t_start = std::chrono::steady_clock::now();
  glimmer::PtdArchive ptd;
  std::string err;
  if (!ptd.open(ptd_path, &err)) {
    std::fprintf(stderr, "ERROR opening .ptd: %s\n", err.c_str());
    return 1;
  }

  const uint8_t* embed_q = ptd.require_tensor("embed_tokens.parametrizations.weight.original0", uint64_t(kTargetVocab) * (kTargetDim / 2), &err);
  const uint8_t* embed_s = ptd.require_tensor("embed_tokens.parametrizations.weight.original1", uint64_t(kTargetVocab) * (kTargetDim / 16), &err);
  const uint8_t* embed_o3 = ptd.require_tensor("embed_tokens.parametrizations.weight.original3", 4, &err);
  float embed_w_pts = 1.0f;
  if (embed_o3) {
    float raw = 1.0f;
    std::memcpy(&raw, embed_o3, 4);
    embed_w_pts = 1.0f / raw;
  }
  const __nv_bfloat16* pred_cb = reinterpret_cast<const __nv_bfloat16*>(
      ptd.require_tensor("draft.candidate_selector.predecessor_codebook.weight", uint64_t(kTargetVocab) * kDraftSelectorRank * 2, &err));
  const __nv_bfloat16* succ_cb = reinterpret_cast<const __nv_bfloat16*>(
      ptd.require_tensor("draft.candidate_selector.successor_codebook.weight", uint64_t(kTargetVocab) * kDraftSelectorRank * 2, &err));
  if (!embed_q || !embed_s || !pred_cb || !succ_cb) {
    std::fprintf(stderr, "ERROR: %s\n", err.c_str());
    return 1;
  }

  cudaStream_t stream = nullptr, dma_stream = nullptr;
  CHECK_CUDA(cudaStreamCreate(&stream));
  CHECK_CUDA(cudaStreamCreateWithFlags(&dma_stream, cudaStreamNonBlocking));
  CHECK_CUDA(init_marlin_scratch(0, stream));

  // Choose evenly interleaved target MLP layers to offload to pinned host RAM.
  std::vector<bool> offload_mask(kTargetLayers, false);
  std::vector<int> offloaded_ids;
  if (offload_mlps > 0) {
    offload_mlps = std::min(offload_mlps, kTargetLayers);
    for (int k = 0; k < offload_mlps; ++k) {
      int lid = ((k * kTargetLayers) / offload_mlps + 1) % kTargetLayers;
      while (offload_mask[lid]) lid = (lid + 1) % kTargetLayers;
      offload_mask[lid] = true;
    }
    for (int i = 0; i < kTargetLayers; ++i) if (offload_mask[i]) offloaded_ids.push_back(i);
  }

  // Load lm_head FIRST while VRAM is empty so we immediately free the 756 MB staging buffers!
  uint8_t *sq = nullptr, *ss = nullptr, *tb = nullptr, *ts = nullptr;
  CHECK_CUDA(cudaMalloc(&sq, uint64_t(kTargetVocabPadded) * (kTargetDim / 2)));
  CHECK_CUDA(cudaMalloc(&ss, uint64_t(kTargetVocabPadded) * (kTargetDim / 16)));
  MarlinLinear lm_head = load_std(ptd, "lm_head", kTargetVocab, kTargetVocabPadded, kTargetDim, MarlinMode::W4A8, false, false, false, sq, ss, nullptr, nullptr, stream);
  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK_CUDA(cudaFree(sq)); CHECK_CUDA(cudaFree(ss));

  // Re-allocate compact staging buffers sized only for gate_up (133 MB) and down_proj (66 MB).
  CHECK_CUDA(cudaMalloc(&sq, uint64_t(2 * kTargetFfnDim) * (kTargetDim / 2)));
  CHECK_CUDA(cudaMalloc(&ss, uint64_t(2 * kTargetFfnDim) * (kTargetDim / 16)));
  CHECK_CUDA(cudaMalloc(&tb, uint64_t(kTargetDim) * (kTargetFfnDim / 2)));
  CHECK_CUDA(cudaMalloc(&ts, uint64_t(kTargetDim) * (kTargetFfnDim / 16)));

  std::vector<TargetLayer> layers(kTargetLayers);
  int ring_cap = std::min(kTargetWindow + 32, max_ctx + 32);
  bool is_tap[kTargetLayers] = {};
  int tap_slot[kTargetLayers] = {};
  for (int t = 0; t < 5; ++t) {
    is_tap[kDraftTargetLayerIds[t]] = true;
    tap_slot[kDraftTargetLayerIds[t]] = t;
  }

  for (int i = 0; i < kTargetLayers; ++i) {
    auto& L = layers[i];
    std::string p = "layers." + std::to_string(i);
    L.is_global = is_global_layer(i);
    L.offloaded = offload_mask[i];
    L.cache_cap = L.is_global ? (max_ctx + 32) : ring_cap;
    L.qkv_norm = static_cast<float*>(load_raw(ptd, p + ".self_attn.qkv_proj_norm.weight", kTargetDim * 4, stream));
    L.mlp_norm = static_cast<float*>(load_raw(ptd, p + ".mlp.norm.weight", kTargetDim * 4, stream));
    L.post_attn_norm = static_cast<float*>(load_raw(ptd, p + ".post_attn_norm.weight", kTargetDim * 4, stream));
    L.post_ffn_norm = static_cast<float*>(load_raw(ptd, p + ".post_ffn_norm.weight", kTargetDim * 4, stream));
    if (!L.is_global) L.inv_freq = static_cast<float*>(load_raw(ptd, p + ".self_attn.inv_freq", (kTargetHeadDim / 2) * 4, stream));
    L.qkv = load_std(ptd, p + ".self_attn.qkv_proj", kTargetQkvOut, kTargetQkvOut, kTargetDim, MarlinMode::W4A8, false, false, false, sq, ss, tb, ts, stream);
    L.o = load_std(ptd, p + ".self_attn.o_proj", kTargetDim, kTargetDim, kTargetQDim, MarlinMode::W4A16, false, false, false, sq, ss, tb, ts, stream);
    L.gate_up = load_std(ptd, p + ".mlp.gate_up_proj", 2 * kTargetFfnDim, 2 * kTargetFfnDim, kTargetDim, MarlinMode::W4A4, true, true, false, sq, ss, tb, ts, stream);
    // Fine-grained down_proj-only offload (74.7 MB granule vs 241 MB full MLP -> 331 MB smaller staging ring!).
    L.down = load_std(ptd, p + ".mlp.down_proj", kTargetDim, kTargetDim, kTargetFfnDim, MarlinMode::W4A4, false, true, L.offloaded, sq, ss, tb, ts, stream);
    if (use_nvfp4_kv) {
      size_t kv_rows = size_t(kTargetKvHeads) * L.cache_cap;
      CHECK_CUDA(cudaMalloc(&L.k_q_cache, kv_rows * 64));
      CHECK_CUDA(cudaMalloc(&L.k_s_cache, kv_rows * 8));
      CHECK_CUDA(cudaMalloc(&L.v_q_cache, kv_rows * 64));
      CHECK_CUDA(cudaMalloc(&L.v_s_cache, kv_rows * 8));
    } else {
      size_t kv_elems = size_t(kTargetKvHeads) * L.cache_cap * kTargetHeadDim;
      CHECK_CUDA(cudaMalloc(&L.k_cache, kv_elems * 2));
      CHECK_CUDA(cudaMalloc(&L.v_cache, kv_elems * 2));
    }
  }
  float* output_norm = static_cast<float*>(load_raw(ptd, "output_norm.weight", kTargetDim * 4, stream));

  // Load DFlash2 5-layer drafter!
  MarlinLinear draft_fc = load_std(ptd, "draft.fc", kDraftDim, kDraftDim, 5 * kDraftDim, MarlinMode::W4A16, false, false, false, sq, ss, tb, ts, stream);
  auto* draft_hidden_norm = static_cast<__nv_bfloat16*>(load_raw(ptd, "draft.hidden_norm.weight", kDraftDim * 2, stream));
  auto* draft_out_norm = static_cast<__nv_bfloat16*>(load_raw(ptd, "draft.norm.weight", kDraftDim * 2, stream));
  auto* draft_hproj_w = static_cast<__nv_bfloat16*>(load_raw(ptd, "draft.candidate_selector.hidden_projection.weight", size_t(kDraftSelectorRank) * kDraftDim * 2, stream));

  std::vector<DraftLayer> dlayers(kDraftLayers);
  int draft_cap = std::min(kDraftWindow + 32, max_ctx + 32);
  for (int i = 0; i < kDraftLayers; ++i) {
    auto& D = dlayers[i];
    std::string p = "draft.layers." + std::to_string(i);
    D.cache_cap = draft_cap;
    D.input_ln = static_cast<__nv_bfloat16*>(load_raw(ptd, p + ".input_layernorm.weight", kDraftDim * 2, stream));
    D.post_attn_ln = static_cast<__nv_bfloat16*>(load_raw(ptd, p + ".post_attention_layernorm.weight", kDraftDim * 2, stream));
    D.q_norm = static_cast<__nv_bfloat16*>(load_raw(ptd, p + ".self_attn.q_norm.weight", kDraftHeadDim * 2, stream));
    D.k_norm = static_cast<__nv_bfloat16*>(load_raw(ptd, p + ".self_attn.k_norm.weight", kDraftHeadDim * 2, stream));
    D.inv_freq = static_cast<float*>(load_raw(ptd, p + ".self_attn.inv_freq", (kDraftHeadDim / 2) * 4, stream));

    D.attn_conv_base = static_cast<__nv_bfloat16*>(load_raw(ptd, p + ".attention_conv.base_kernel", size_t(2 * kDraftConvTaps) * kDraftDim * 2, stream));
    D.attn_conv_q = static_cast<int8_t*>(load_raw(ptd, p + ".attention_conv.kernel_projection.q", size_t(kDraftConvProjOut) * kDraftDim, stream));
    D.attn_conv_sc = static_cast<__nv_bfloat16*>(load_raw(ptd, p + ".attention_conv.kernel_projection.scale", kDraftConvProjOut * 2, stream));
    D.mlp_conv_base = static_cast<__nv_bfloat16*>(load_raw(ptd, p + ".mlp_conv.base_kernel", size_t(2 * kDraftConvTaps) * kDraftDim * 2, stream));
    D.mlp_conv_q = static_cast<int8_t*>(load_raw(ptd, p + ".mlp_conv.kernel_projection.q", size_t(kDraftConvProjOut) * kDraftDim, stream));
    D.mlp_conv_sc = static_cast<__nv_bfloat16*>(load_raw(ptd, p + ".mlp_conv.kernel_projection.scale", kDraftConvProjOut * 2, stream));

    D.q = load_std(ptd, p + ".self_attn.q_proj", kDraftQDim, kDraftQDim, kDraftDim, MarlinMode::W4A16, false, false, false, sq, ss, tb, ts, stream);
    D.k = load_std(ptd, p + ".self_attn.k_proj", kDraftKvDim, kDraftKvDim, kDraftDim, MarlinMode::W4A16, false, false, false, sq, ss, tb, ts, stream);
    D.v = load_std(ptd, p + ".self_attn.v_proj", kDraftKvDim, kDraftKvDim, kDraftDim, MarlinMode::W4A16, false, false, false, sq, ss, tb, ts, stream);
    D.o = load_std(ptd, p + ".self_attn.o_proj", kDraftDim, kDraftDim, kDraftQDim, MarlinMode::W4A16, false, false, false, sq, ss, tb, ts, stream);
    D.gate_up = load_linear(ptd, p + ".mlp.gate_up_q", p + ".mlp.gate_up_s", p + ".mlp.pts_g", "",
                            2 * kDraftFfnDim, 2 * kDraftFfnDim, kDraftDim, MarlinMode::W4A16, false, false, false, sq, ss, tb, ts, stream);
    D.down = load_std(ptd, p + ".mlp.down_proj", kDraftDim, kDraftDim, kDraftFfnDim, MarlinMode::W4A16, false, false, false, sq, ss, tb, ts, stream);
    size_t dkv_elems = size_t(kDraftKvHeads) * D.cache_cap * kDraftHeadDim;
    CHECK_CUDA(cudaMalloc(&D.k_cache, dkv_elems * 2));
    CHECK_CUDA(cudaMalloc(&D.v_cache, dkv_elems * 2));
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK_CUDA(cudaFree(sq)); CHECK_CUDA(cudaFree(ss));
  CHECK_CUDA(cudaFree(tb)); CHECK_CUDA(cudaFree(ts));

  // Double-buffered explicit DMA ring for down_proj only (2 * 74.7 MB = 149 MB).
  DownStageSlot slots[2];
  if (!offloaded_ids.empty()) {
    size_t dn_b = size_t(kTargetDim) * (kTargetFfnDim / 2);
    size_t dn_s = size_t(kTargetDim) * (kTargetFfnDim / 16);
    for (int s = 0; s < 2; ++s) {
      CHECK_CUDA(cudaMalloc(&slots[s].dn_b, dn_b));
      CHECK_CUDA(cudaMalloc(&slots[s].dn_s, dn_s));
      CHECK_CUDA(cudaEventCreateWithFlags(&slots[s].ready_ev, cudaEventDisableTiming));
      CHECK_CUDA(cudaEventCreateWithFlags(&slots[s].done_ev, cudaEventDisableTiming));
      CHECK_CUDA(cudaEventRecord(slots[s].done_ev, stream));
    }
  }

  size_t free_b = 0, total_b = 0;
  CHECK_CUDA(cudaMemGetInfo(&free_b, &total_b));
  double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  std::printf("Loaded 52 target + 5 DFlash2 layers (%zu offloaded MLPs, kv=%s, max_ctx=%d) in %.2fs! VRAM=%.2f/%.2f GiB (free=%.2f GiB)\n",
              offloaded_ids.size(), use_nvfp4_kv ? "nvfp4" : "bf16", max_ctx, load_s,
              (total_b - free_b) / 1e9, total_b / 1e9, free_b / 1e9);

  // Scratch buffers: target supports PM=128 fast prefill (skips drafter before final 2048 window),
  // decode/draft stays M <= 16. Extra PM=128 target scratch is only ~12 MB.
  constexpr int MAX_M = 16;
  constexpr int MAX_PREFILL_M = 256;
  __nv_bfloat16 *x, *qkv_out, *q_rot, *attn_out, *o_out, *mlp_out, *logits, *tapped;
  __nv_bfloat16 *dx, *dctx, *dh, *dc, *dprep, *dq, *dk, *dv, *dqr, *dkr, *dkctx, *dvctx, *dattn, *do_out, *dgu, *dmid, *dmlp;
  float *dhproj, *d_topk_vals;
  int32_t* d_topk_ids;
  __nv_fp8_e4m3* a_fp8;
  float* a_fp8_sc;
  uint8_t *a_fp4, *a_fp4_sc, *mid_fp4, *mid_fp4_sc;
  int32_t *d_pos, *d_toks;
  CHECK_CUDA(cudaMalloc(&x, MAX_PREFILL_M * kTargetDim * 2));
  CHECK_CUDA(cudaMalloc(&qkv_out, MAX_PREFILL_M * kTargetQkvOut * 2));
  CHECK_CUDA(cudaMalloc(&q_rot, MAX_PREFILL_M * kTargetQDim * 2));
  CHECK_CUDA(cudaMalloc(&attn_out, MAX_PREFILL_M * kTargetQDim * 2));
  CHECK_CUDA(cudaMalloc(&o_out, MAX_PREFILL_M * kTargetDim * 2));
  CHECK_CUDA(cudaMalloc(&mlp_out, MAX_PREFILL_M * kTargetDim * 2));
  CHECK_CUDA(cudaMalloc(&logits, MAX_M * kTargetVocabPadded * 2));
  CHECK_CUDA(cudaMalloc(&tapped, MAX_M * 5 * kTargetDim * 2));
  CHECK_CUDA(cudaMalloc(&a_fp8, MAX_PREFILL_M * kTargetDim));
  CHECK_CUDA(cudaMalloc(&a_fp8_sc, MAX_PREFILL_M * 4));
  CHECK_CUDA(cudaMalloc(&a_fp4, MAX_PREFILL_M * (kTargetDim / 2)));
  CHECK_CUDA(cudaMalloc(&a_fp4_sc, MAX_PREFILL_M * (kTargetDim / 16)));
  CHECK_CUDA(cudaMalloc(&mid_fp4, MAX_PREFILL_M * (kTargetFfnDim / 2)));
  CHECK_CUDA(cudaMalloc(&mid_fp4_sc, MAX_PREFILL_M * (kTargetFfnDim / 16)));
  CHECK_CUDA(cudaMalloc(&d_pos, MAX_PREFILL_M * 4));
  CHECK_CUDA(cudaMalloc(&d_toks, MAX_PREFILL_M * 4));

  CHECK_CUDA(cudaMalloc(&dx, MAX_M * kDraftDim * 2));
  CHECK_CUDA(cudaMalloc(&dctx, MAX_M * kDraftDim * 2));
  CHECK_CUDA(cudaMalloc(&dh, MAX_M * kDraftDim * 2));
  CHECK_CUDA(cudaMalloc(&dc, MAX_M * kDraftConvProjOut * 2));
  CHECK_CUDA(cudaMalloc(&dprep, MAX_M * kDraftDim * 2));
  CHECK_CUDA(cudaMalloc(&dq, MAX_M * kDraftQDim * 2));
  CHECK_CUDA(cudaMalloc(&dk, MAX_M * kDraftKvDim * 2));
  CHECK_CUDA(cudaMalloc(&dv, MAX_M * kDraftKvDim * 2));
  CHECK_CUDA(cudaMalloc(&dqr, MAX_M * kDraftQDim * 2));
  CHECK_CUDA(cudaMalloc(&dkr, MAX_M * kDraftKvDim * 2));
  CHECK_CUDA(cudaMalloc(&dkctx, MAX_M * kDraftKvDim * 2));
  CHECK_CUDA(cudaMalloc(&dvctx, MAX_M * kDraftKvDim * 2));
  CHECK_CUDA(cudaMalloc(&dattn, MAX_M * kDraftQDim * 2));
  CHECK_CUDA(cudaMalloc(&do_out, MAX_M * kDraftDim * 2));
  CHECK_CUDA(cudaMalloc(&dgu, MAX_M * 2 * kDraftFfnDim * 2));
  CHECK_CUDA(cudaMalloc(&dmid, MAX_M * kDraftFfnDim * 2));
  CHECK_CUDA(cudaMalloc(&dmlp, MAX_M * kDraftDim * 2));
  CHECK_CUDA(cudaMalloc(&dhproj, MAX_M * kDraftSelectorRank * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_topk_vals, MAX_M * 16 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_topk_ids, MAX_M * 16 * sizeof(int32_t)));

  // Simple async prefetch helper for down_proj only.
  auto prefetch_down = [&](int off_idx, int slot) {
    int lid = offloaded_ids[off_idx];
    const auto& L = layers[lid];
    auto& S = slots[slot];
    CHECK_CUDA(cudaStreamWaitEvent(dma_stream, S.done_ev, 0));
    CHECK_CUDA(cudaMemcpyAsync(S.dn_b, L.down.h_b, L.down.b_bytes, cudaMemcpyHostToDevice, dma_stream));
    CHECK_CUDA(cudaMemcpyAsync(S.dn_s, L.down.h_s, L.down.s_bytes, cudaMemcpyHostToDevice, dma_stream));
    CHECK_CUDA(cudaEventRecord(S.ready_ev, dma_stream));
  };

  __nv_bfloat16* h_embed = nullptr;
  float* h_proj = nullptr;
  float* h_topk_vals = nullptr;
  int32_t* h_topk_ids = nullptr;
  int32_t* h_tgt_ids = nullptr;
  int32_t* h_pos = nullptr;
  int32_t* h_draft_ctx = nullptr;
  CHECK_CUDA(cudaHostAlloc(&h_embed, MAX_PREFILL_M * kTargetDim * 2, cudaHostAllocDefault));
  CHECK_CUDA(cudaHostAlloc(&h_proj, 15 * kDraftSelectorRank * sizeof(float), cudaHostAllocDefault));
  CHECK_CUDA(cudaHostAlloc(&h_topk_vals, MAX_M * 16 * sizeof(float), cudaHostAllocDefault));
  CHECK_CUDA(cudaHostAlloc(&h_topk_ids, MAX_M * 16 * sizeof(int32_t), cudaHostAllocDefault));
  CHECK_CUDA(cudaHostAlloc(&h_tgt_ids, MAX_M * sizeof(int32_t), cudaHostAllocDefault));
  CHECK_CUDA(cudaHostAlloc(&h_pos, MAX_PREFILL_M * sizeof(int32_t), cudaHostAllocDefault));
  CHECK_CUDA(cudaHostAlloc(&h_draft_ctx, 2 * sizeof(int32_t), cudaHostAllocDefault));
  int32_t* d_tgt_ids = nullptr;
  CHECK_CUDA(cudaMalloc(&d_tgt_ids, MAX_M * sizeof(int32_t)));

  // Precompute 15x draft mask-token embeddings directly on GPU (saves 15/16 of draft CPU decode + 200KB H2D/step!).
  __nv_bfloat16* d_draft_mask_15 = nullptr;
  CHECK_CUDA(cudaMalloc(&d_draft_mask_15, 15 * kDraftDim * sizeof(__nv_bfloat16)));
  {
    int32_t mtok = kDraftMaskTokenId;
    embed_rows_cpu(embed_q, embed_s, &mtok, 1, false, embed_w_pts, h_embed);
    for (int r = 0; r < 15; ++r) {
      CHECK_CUDA(cudaMemcpyAsync(d_draft_mask_15 + size_t(r) * kDraftDim, h_embed,
                                 kDraftDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
  }

  float *d_kv_tmp_acc = nullptr, *d_kv_tmp_ml = nullptr;
  float* d_tidal_scores = nullptr;
  int32_t *d_tidal_sel = nullptr, *d_tidal_cnt = nullptr;
  int tidal_max_blocks = (max_ctx + 64) / 64 + 1;
  int tidal_max_sel = std::min(tidal_max_blocks, 4 + 16 + tidal_topk);
  if (use_nvfp4_kv && max_ctx > 1024) {
    CHECK_CUDA(cudaMalloc(&d_kv_tmp_acc, size_t(MAX_M) * kTargetHeads * 32 * kTargetHeadDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kv_tmp_ml, size_t(MAX_M) * kTargetHeads * 32 * 2 * sizeof(float)));
    if (use_tidal && tidal_max_blocks <= 4096) {
      CHECK_CUDA(cudaMalloc(&d_tidal_scores, size_t(kTargetKvHeads) * tidal_max_blocks * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_tidal_sel, size_t(kTargetKvHeads) * tidal_max_sel * sizeof(int32_t)));
      CHECK_CUDA(cudaMalloc(&d_tidal_cnt, size_t(kTargetKvHeads) * sizeof(int32_t)));
    }
  }

  cudaEvent_t ev_a, ev_b;
  CHECK_CUDA(cudaEventCreate(&ev_a));
  CHECK_CUDA(cudaEventCreate(&ev_b));
  auto ev_dt = [&](cudaEvent_t s, cudaEvent_t e) -> float {
    float ms = 0.0f;
    CHECK_CUDA(cudaEventSynchronize(e));
    CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
    return ms;
  };
  bool prof_this = false;

  // Run M tokens through target (writes KV caches, populates tapped[m, 0..4, dim], computes GPU argmax!).
  auto run_target = [&](const int32_t* toks, int M, int start_pos, bool need_all_logits, bool slot0_prefetched = false) {
    auto te0 = std::chrono::steady_clock::now();
    embed_rows_cpu(embed_q, embed_s, toks, M, true, embed_w_pts, h_embed);
    for (int m = 0; m < M; ++m) h_pos[m] = start_pos + m;
    CHECK_CUDA(cudaMemcpyAsync(x, h_embed, size_t(M) * kTargetDim * 2, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_pos, h_pos, M * 4, cudaMemcpyHostToDevice, stream));
    auto te1 = std::chrono::steady_clock::now();

    int next_off = 0;
    if (!offloaded_ids.empty()) {
      if (!slot0_prefetched) {
        prefetch_down(0, 0);
      }
      next_off = 1;
      if (offloaded_ids.size() > 1) {
        prefetch_down(1, 1);
        next_off = 2;
      }
    }
    int cur_off = 0;
    float t_qkv = 0, t_sdpa = 0, t_o = 0, t_mlp = 0, t_norm = 0, t_head = 0;
    auto tick = [&]() { if (prof_this) CHECK_CUDA(cudaEventRecord(ev_a, stream)); };
    auto tock = [&](float& acc) {
      if (prof_this) { CHECK_CUDA(cudaEventRecord(ev_b, stream)); acc += ev_dt(ev_a, ev_b); }
    };

    tick();
    CHECK_CUDA(marlin_res_rmsnorm_to_fp8(x, nullptr, layers[0].qkv_norm, true, kTargetNormEps, nullptr, a_fp8, a_fp8_sc, M, kTargetDim, stream));
    tock(t_norm);

    for (int i = 0; i < kTargetLayers; ++i) {
      const auto& L = layers[i];
      tick();
      CHECK_CUDA(marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(L.qkv.b), reinterpret_cast<const uint4*>(L.qkv.s), L.qkv.w_pts, false, qkv_out, M, kTargetQkvOut, kTargetDim, stream));
      tock(t_qkv);
      tick();
      if (use_nvfp4_kv) {
        int win = L.is_global ? 0 : kTargetWindow;
        CHECK_CUDA(qk_norm_rope_kv_write_nvfp4(
            qkv_out, d_pos, L.inv_freq, !L.is_global, !L.is_global, L.cache_cap,
            q_rot, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache, M, stream));
        bool tidal_active = use_tidal && L.is_global && d_tidal_scores && (M <= MAX_M) &&
                            ((start_pos + M) > 16384);
        if (tidal_active && is_tidal_anchor_layer(i)) {
          int n_blks = (start_pos + M + 63) / 64;
          CHECK_CUDA(tidal_clear_scores(d_tidal_scores, kTargetKvHeads * tidal_max_blocks, stream));
          CHECK_CUDA(sdpa_og_nvfp4_tidal(
              q_rot, qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache,
              d_pos, L.cache_cap, 0, start_pos + M - 1,
              d_kv_tmp_acc, d_kv_tmp_ml,
              d_tidal_scores, tidal_max_blocks, nullptr, nullptr, 0,
              attn_out, M, stream));
          CHECK_CUDA(tidal_select_blocks(
              d_tidal_scores, n_blks, tidal_max_blocks,
              4, 16, tidal_topk, d_tidal_sel, d_tidal_cnt, tidal_max_sel, stream));
        } else if (tidal_active) {
          CHECK_CUDA(sdpa_og_nvfp4_tidal(
              q_rot, qkv_out, L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache,
              d_pos, L.cache_cap, 0, start_pos + M - 1,
              d_kv_tmp_acc, d_kv_tmp_ml,
              nullptr, 0, d_tidal_sel, d_tidal_cnt, tidal_max_sel,
              attn_out, M, stream));
        } else {
          for (int mo = 0; mo < M; mo += 16) {
            int mc = std::min(16, M - mo);
            int mp = start_pos + mo;
            int min_p = (win > 0) ? std::max(0, mp - win + 1) : 0;
            CHECK_CUDA(sdpa_og_nvfp4(
                q_rot + size_t(mo) * kTargetQDim, qkv_out + size_t(mo) * kTargetQkvOut,
                L.k_q_cache, L.k_s_cache, L.v_q_cache, L.v_s_cache,
                d_pos + mo, !L.is_global, L.cache_cap, win, min_p, mp + mc - 1,
                d_kv_tmp_acc, d_kv_tmp_ml, attn_out + size_t(mo) * kTargetQDim, mc, stream));
          }
        }
      } else {
        CHECK_CUDA(qk_norm_rope_kv_write_bf16(qkv_out, d_pos, L.inv_freq, !L.is_global, !L.is_global, L.cache_cap, q_rot, L.k_cache, L.v_cache, M, stream));
        CHECK_CUDA(sdpa_dense_og_bf16(q_rot, qkv_out, L.k_cache, L.v_cache, d_pos, !L.is_global, L.cache_cap, L.is_global ? 0 : kTargetWindow, attn_out, M, stream));
      }
      tock(t_sdpa);
      tick();
      CHECK_CUDA(marlin_w4a16_linear(attn_out, reinterpret_cast<const uint4*>(L.o.b), reinterpret_cast<const uint4*>(L.o.s), L.o.w_pts, false, o_out, M, kTargetDim, kTargetQDim, stream));
      tock(t_o);
      tick();
      CHECK_CUDA(post_norm_res_add_rmsnorm_to_nvfp4_fp32w(
          o_out, x, L.post_attn_norm, L.mlp_norm, x, L.gate_up.a_gs,
          a_fp4, a_fp4_sc, M, kTargetDim, kTargetPostNormEps, kTargetNormEps, stream));
      tock(t_norm);

      tick();
      CHECK_CUDA(marlin_w4a4_gate_up_swiglu_nvfp4(a_fp4, a_fp4_sc, L.gate_up.a_gs, reinterpret_cast<const uint4*>(L.gate_up.b), reinterpret_cast<const uint4*>(L.gate_up.s), L.gate_up.w_pts, false, L.down.a_gs, mid_fp4, mid_fp4_sc, M, kTargetFfnDim, kTargetDim, stream));
      const uint8_t *dn_b = L.down.b, *dn_s = L.down.s;
      int slot = -1;
      if (L.offloaded) {
        slot = cur_off & 1;
        CHECK_CUDA(cudaStreamWaitEvent(stream, slots[slot].ready_ev, 0));
        dn_b = slots[slot].dn_b; dn_s = slots[slot].dn_s;
      }
      CHECK_CUDA(marlin_w4a4_linear(mid_fp4, mid_fp4_sc, L.down.a_gs, reinterpret_cast<const uint4*>(dn_b), reinterpret_cast<const uint4*>(dn_s), L.down.w_pts, false, mlp_out, M, kTargetDim, kTargetFfnDim, stream));
      if (L.offloaded) {
        CHECK_CUDA(cudaEventRecord(slots[slot].done_ev, stream));
        if (next_off < static_cast<int>(offloaded_ids.size())) {
          prefetch_down(next_off, next_off & 1);
          ++next_off;
        }
        ++cur_off;
      }
      tock(t_mlp);

      tick();
      if (i + 1 < kTargetLayers) {
        __nv_bfloat16* tap_dst = (need_all_logits || M <= MAX_M)
            ? (is_tap[i + 1] ? (tapped + size_t(tap_slot[i + 1]) * kTargetDim) : nullptr)
            : nullptr;
        CHECK_CUDA(post_norm_res_add_rmsnorm_to_fp8_fp32w(
            mlp_out, x, L.post_ffn_norm, layers[i + 1].qkv_norm, x, tap_dst, 5 * kTargetDim,
            a_fp8, a_fp8_sc, M, kTargetDim, kTargetPostNormEps, kTargetNormEps, stream));
      } else if (need_all_logits) {
        CHECK_CUDA(post_norm_res_add_rmsnorm_to_fp8_fp32w(
            mlp_out, x, L.post_ffn_norm, output_norm, x, nullptr, 0,
            a_fp8, a_fp8_sc, M, kTargetDim, kTargetPostNormEps, kTargetNormEps, stream));
      } else {
        CHECK_CUDA(post_norm_res_add_fp32w(mlp_out, x, L.post_ffn_norm, x, M, kTargetDim, kTargetPostNormEps, stream));
        CHECK_CUDA(marlin_res_rmsnorm_to_fp8(x + size_t(M - 1) * kTargetDim, nullptr, output_norm, true, kTargetNormEps, nullptr, a_fp8, a_fp8_sc, 1, kTargetDim, stream));
      }
      tock(t_norm);
    }

    int rows_out = need_all_logits ? M : 1;
    tick();
    CHECK_CUDA(marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(lm_head.b), reinterpret_cast<const uint4*>(lm_head.s), lm_head.w_pts, false, logits, rows_out, kTargetVocabPadded, kTargetDim, stream));
    CHECK_CUDA(argmax_bf16(logits, rows_out, kTargetVocab, kTargetVocabPadded, d_tgt_ids, stream));
    tock(t_head);
    CHECK_CUDA(cudaMemcpyAsync(h_tgt_ids, d_tgt_ids, size_t(rows_out) * 4, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (prof_this) {
      std::printf("PROF step3 target: qkv=%.2f sdpa=%.2f o=%.2f mlp=%.2f norm=%.2f head=%.2f (sum=%.2f ms) embed_cpu=%.2fms\n",
                  t_qkv, t_sdpa, t_o, t_mlp, t_norm, t_head, t_qkv + t_sdpa + t_o + t_mlp + t_norm + t_head,
                  std::chrono::duration<double, std::milli>(te1 - te0).count());
    }
  };

  // Pre-allocate topk16 + draft Split-KV scratch before CUDA graph capture!
  CHECK_CUDA(init_dflash_scratch());
  CHECK_CUDA(topk16_bf16(logits, 15, kTargetVocab, kTargetVocabPadded, d_topk_vals, d_topk_ids, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  int32_t* d_draft_ctx = nullptr;  // [2] = {ctx_start, total_ctx}
  CHECK_CUDA(cudaMalloc(&d_draft_ctx, 2 * sizeof(int32_t)));
  cudaGraphExec_t draft_graphs[16] = {};

  auto emit_draft_body = [&](int n_new, cudaStream_t st) {
    CHECK_CUDA(cudaMemcpyAsync(dx + kDraftDim, d_draft_mask_15, 15 * kDraftDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st));
    CHECK_CUDA(marlin_w4a16_linear(tapped, reinterpret_cast<const uint4*>(draft_fc.b), reinterpret_cast<const uint4*>(draft_fc.s), draft_fc.w_pts, false, dctx, n_new, kDraftDim, 5 * kDraftDim, st));
    CHECK_CUDA(rmsnorm_bf16w(dctx, draft_hidden_norm, dctx, n_new, kDraftDim, kDraftNormEps, st));
    const int32_t* d_cs = d_draft_ctx;
    const int32_t* d_tc = d_draft_ctx + 1;
    for (int i = 0; i < kDraftLayers; ++i) {
      const auto& D = dlayers[i];
      CHECK_CUDA(rmsnorm_bf16w(dx, D.input_ln, dh, 16, kDraftDim, kDraftNormEps, st));
      CHECK_CUDA(int8_w8a16_conv_mm(dh, D.attn_conv_q, D.attn_conv_sc, dc, 16, kDraftConvProjOut, kDraftDim, st));
      CHECK_CUDA(dflash_grouped_conv_apply(dh, D.attn_conv_base, dc, 0, dprep, 16, st));

      CHECK_CUDA(marlin_w4a16_linear(dctx, reinterpret_cast<const uint4*>(D.k.b), reinterpret_cast<const uint4*>(D.k.s), D.k.w_pts, false, dkctx, n_new, kDraftKvDim, kDraftDim, st));
      CHECK_CUDA(marlin_w4a16_linear(dctx, reinterpret_cast<const uint4*>(D.v.b), reinterpret_cast<const uint4*>(D.v.s), D.v.w_pts, false, dvctx, n_new, kDraftKvDim, kDraftDim, st));
      CHECK_CUDA(dflash_k_norm_rope_write_bf16_dptr(dkctx, dvctx, D.k_norm, D.inv_freq, d_cs, D.cache_cap, D.k_cache, D.v_cache, n_new, st));

      CHECK_CUDA(marlin_w4a16_linear(dprep, reinterpret_cast<const uint4*>(D.q.b), reinterpret_cast<const uint4*>(D.q.s), D.q.w_pts, false, dq, 16, kDraftQDim, kDraftDim, st));
      CHECK_CUDA(marlin_w4a16_linear(dprep, reinterpret_cast<const uint4*>(D.k.b), reinterpret_cast<const uint4*>(D.k.s), D.k.w_pts, false, dk, 16, kDraftKvDim, kDraftDim, st));
      CHECK_CUDA(marlin_w4a16_linear(dprep, reinterpret_cast<const uint4*>(D.v.b), reinterpret_cast<const uint4*>(D.v.s), D.v.w_pts, false, dv, 16, kDraftKvDim, kDraftDim, st));
      CHECK_CUDA(dflash_blk_qk_norm_rope_bf16_dptr(dq, dk, D.q_norm, D.k_norm, D.inv_freq, d_tc, dqr, dkr, 16, st));
      CHECK_CUDA(dflash_sdpa_noncausal_bf16_dptr(dqr, D.k_cache, D.v_cache, dkr, dv, d_tc, D.cache_cap, kDraftWindow, dattn, 16, st));
      CHECK_CUDA(marlin_w4a16_linear(dattn, reinterpret_cast<const uint4*>(D.o.b), reinterpret_cast<const uint4*>(D.o.s), D.o.w_pts, false, do_out, 16, kDraftDim, kDraftQDim, st));
      CHECK_CUDA(dflash_grouped_conv_apply(do_out, D.attn_conv_base, dc, 1, dprep, 16, st));
      CHECK_CUDA(add_inplace_bf16(dx, dprep, 16 * kDraftDim, st));

      CHECK_CUDA(rmsnorm_bf16w(dx, D.post_attn_ln, dh, 16, kDraftDim, kDraftNormEps, st));
      CHECK_CUDA(int8_w8a16_conv_mm(dh, D.mlp_conv_q, D.mlp_conv_sc, dc, 16, kDraftConvProjOut, kDraftDim, st));
      CHECK_CUDA(dflash_grouped_conv_apply(dh, D.mlp_conv_base, dc, 0, dprep, 16, st));
      CHECK_CUDA(marlin_w4a16_linear(dprep, reinterpret_cast<const uint4*>(D.gate_up.b), reinterpret_cast<const uint4*>(D.gate_up.s), D.gate_up.w_pts, false, dgu, 16, 2 * kDraftFfnDim, kDraftDim, st));
      CHECK_CUDA(swiglu_split_2d_bf16(dgu, dmid, 16, kDraftFfnDim, st));
      CHECK_CUDA(marlin_w4a16_linear(dmid, reinterpret_cast<const uint4*>(D.down.b), reinterpret_cast<const uint4*>(D.down.s), D.down.w_pts, false, dmlp, 16, kDraftDim, kDraftFfnDim, st));
      CHECK_CUDA(dflash_grouped_conv_apply(dmlp, D.mlp_conv_base, dc, 1, dprep, 16, st));
      CHECK_CUDA(add_inplace_bf16(dx, dprep, 16 * kDraftDim, st));
    }
    CHECK_CUDA(rmsnorm_bf16w(dx, draft_out_norm, dx, 16, kDraftDim, kDraftNormEps, st));
    const __nv_bfloat16* h15 = dx + kDraftDim;
    CHECK_CUDA(quant_fp8_rowwise_bf16(h15, a_fp8, a_fp8_sc, 15, kTargetDim, st));
    CHECK_CUDA(marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(lm_head.b), reinterpret_cast<const uint4*>(lm_head.s), lm_head.w_pts, false, logits, 15, kTargetVocabPadded, kTargetDim, st));
    CHECK_CUDA(bf16_linear_nt_small(h15, draft_hproj_w, dhproj, 15, kDraftSelectorRank, kDraftDim, st));
    CHECK_CUDA(topk16_bf16(logits, 15, kTargetVocab, kTargetVocabPadded, d_topk_vals, d_topk_ids, st));
    CHECK_CUDA(cudaMemcpyAsync(h_topk_vals, d_topk_vals, 15 * 16 * sizeof(float), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaMemcpyAsync(h_topk_ids, d_topk_ids, 15 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaMemcpyAsync(h_proj, dhproj, 15 * kDraftSelectorRank * sizeof(float), cudaMemcpyDeviceToHost, st));
  };

  auto run_draft = [&](int32_t anchor_tok, int n_new, int ctx_start, int32_t out_draft[16]) {
    auto te0 = std::chrono::steady_clock::now();
    embed_rows_cpu(embed_q, embed_s, &anchor_tok, 1, false, embed_w_pts, h_embed);
    h_draft_ctx[0] = ctx_start;
    h_draft_ctx[1] = ctx_start + n_new;
    CHECK_CUDA(cudaMemcpyAsync(dx, h_embed, kDraftDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_draft_ctx, h_draft_ctx, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    auto te1 = std::chrono::steady_clock::now();

    if (use_draft_graph && !prof_this && n_new >= 1 && n_new <= 16) {
      int gidx = n_new - 1;
      if (!draft_graphs[gidx]) {
        cudaGraph_t gr = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        emit_draft_body(n_new, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &gr));
        CHECK_CUDA(cudaGraphInstantiate(&draft_graphs[gidx], gr, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(gr));
      }
      CHECK_CUDA(cudaGraphLaunch(draft_graphs[gidx], stream));
    } else if (!prof_this) {
      emit_draft_body(n_new, stream);
    } else {
      float t_fc = 0, t_cmm = 0, t_capp = 0, t_attn_mm = 0, t_sdpa = 0, t_mlp = 0, t_head = 0, t_sel = 0;
      auto tick = [&]() { CHECK_CUDA(cudaEventRecord(ev_a, stream)); };
      auto tock = [&](float& acc) { CHECK_CUDA(cudaEventRecord(ev_b, stream)); acc += ev_dt(ev_a, ev_b); };
      CHECK_CUDA(cudaMemcpyAsync(dx + kDraftDim, d_draft_mask_15, 15 * kDraftDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
      tick();
      CHECK_CUDA(marlin_w4a16_linear(tapped, reinterpret_cast<const uint4*>(draft_fc.b), reinterpret_cast<const uint4*>(draft_fc.s), draft_fc.w_pts, false, dctx, n_new, kDraftDim, 5 * kDraftDim, stream));
      CHECK_CUDA(rmsnorm_bf16w(dctx, draft_hidden_norm, dctx, n_new, kDraftDim, kDraftNormEps, stream));
      tock(t_fc);
      const int32_t* d_cs = d_draft_ctx;
      const int32_t* d_tc = d_draft_ctx + 1;
      for (int i = 0; i < kDraftLayers; ++i) {
        const auto& D = dlayers[i];
        tick();
        CHECK_CUDA(rmsnorm_bf16w(dx, D.input_ln, dh, 16, kDraftDim, kDraftNormEps, stream));
        tock(t_capp);
        tick();
        CHECK_CUDA(int8_w8a16_conv_mm(dh, D.attn_conv_q, D.attn_conv_sc, dc, 16, kDraftConvProjOut, kDraftDim, stream));
        tock(t_cmm);
        tick();
        CHECK_CUDA(dflash_grouped_conv_apply(dh, D.attn_conv_base, dc, 0, dprep, 16, stream));
        tock(t_capp);
        tick();
        CHECK_CUDA(marlin_w4a16_linear(dctx, reinterpret_cast<const uint4*>(D.k.b), reinterpret_cast<const uint4*>(D.k.s), D.k.w_pts, false, dkctx, n_new, kDraftKvDim, kDraftDim, stream));
        CHECK_CUDA(marlin_w4a16_linear(dctx, reinterpret_cast<const uint4*>(D.v.b), reinterpret_cast<const uint4*>(D.v.s), D.v.w_pts, false, dvctx, n_new, kDraftKvDim, kDraftDim, stream));
        CHECK_CUDA(dflash_k_norm_rope_write_bf16_dptr(dkctx, dvctx, D.k_norm, D.inv_freq, d_cs, D.cache_cap, D.k_cache, D.v_cache, n_new, stream));
        CHECK_CUDA(marlin_w4a16_linear(dprep, reinterpret_cast<const uint4*>(D.q.b), reinterpret_cast<const uint4*>(D.q.s), D.q.w_pts, false, dq, 16, kDraftQDim, kDraftDim, stream));
        CHECK_CUDA(marlin_w4a16_linear(dprep, reinterpret_cast<const uint4*>(D.k.b), reinterpret_cast<const uint4*>(D.k.s), D.k.w_pts, false, dk, 16, kDraftKvDim, kDraftDim, stream));
        CHECK_CUDA(marlin_w4a16_linear(dprep, reinterpret_cast<const uint4*>(D.v.b), reinterpret_cast<const uint4*>(D.v.s), D.v.w_pts, false, dv, 16, kDraftKvDim, kDraftDim, stream));
        tock(t_attn_mm);
        tick();
        CHECK_CUDA(dflash_blk_qk_norm_rope_bf16_dptr(dq, dk, D.q_norm, D.k_norm, D.inv_freq, d_tc, dqr, dkr, 16, stream));
        CHECK_CUDA(dflash_sdpa_noncausal_bf16_dptr(dqr, D.k_cache, D.v_cache, dkr, dv, d_tc, D.cache_cap, kDraftWindow, dattn, 16, stream));
        tock(t_sdpa);
        tick();
        CHECK_CUDA(marlin_w4a16_linear(dattn, reinterpret_cast<const uint4*>(D.o.b), reinterpret_cast<const uint4*>(D.o.s), D.o.w_pts, false, do_out, 16, kDraftDim, kDraftQDim, stream));
        tock(t_attn_mm);
        tick();
        CHECK_CUDA(dflash_grouped_conv_apply(do_out, D.attn_conv_base, dc, 1, dprep, 16, stream));
        CHECK_CUDA(add_inplace_bf16(dx, dprep, 16 * kDraftDim, stream));
        CHECK_CUDA(rmsnorm_bf16w(dx, D.post_attn_ln, dh, 16, kDraftDim, kDraftNormEps, stream));
        tock(t_capp);
        tick();
        CHECK_CUDA(int8_w8a16_conv_mm(dh, D.mlp_conv_q, D.mlp_conv_sc, dc, 16, kDraftConvProjOut, kDraftDim, stream));
        tock(t_cmm);
        tick();
        CHECK_CUDA(dflash_grouped_conv_apply(dh, D.mlp_conv_base, dc, 0, dprep, 16, stream));
        tock(t_capp);
        tick();
        CHECK_CUDA(marlin_w4a16_linear(dprep, reinterpret_cast<const uint4*>(D.gate_up.b), reinterpret_cast<const uint4*>(D.gate_up.s), D.gate_up.w_pts, false, dgu, 16, 2 * kDraftFfnDim, kDraftDim, stream));
        CHECK_CUDA(swiglu_split_2d_bf16(dgu, dmid, 16, kDraftFfnDim, stream));
        CHECK_CUDA(marlin_w4a16_linear(dmid, reinterpret_cast<const uint4*>(D.down.b), reinterpret_cast<const uint4*>(D.down.s), D.down.w_pts, false, dmlp, 16, kDraftDim, kDraftFfnDim, stream));
        tock(t_mlp);
        tick();
        CHECK_CUDA(dflash_grouped_conv_apply(dmlp, D.mlp_conv_base, dc, 1, dprep, 16, stream));
        CHECK_CUDA(add_inplace_bf16(dx, dprep, 16 * kDraftDim, stream));
        tock(t_capp);
      }
      CHECK_CUDA(rmsnorm_bf16w(dx, draft_out_norm, dx, 16, kDraftDim, kDraftNormEps, stream));
      const __nv_bfloat16* h15 = dx + kDraftDim;
      tick();
      CHECK_CUDA(quant_fp8_rowwise_bf16(h15, a_fp8, a_fp8_sc, 15, kTargetDim, stream));
      CHECK_CUDA(marlin_w4a8_linear(a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(lm_head.b), reinterpret_cast<const uint4*>(lm_head.s), lm_head.w_pts, false, logits, 15, kTargetVocabPadded, kTargetDim, stream));
      tock(t_head);
      tick();
      CHECK_CUDA(bf16_linear_nt_small(h15, draft_hproj_w, dhproj, 15, kDraftSelectorRank, kDraftDim, stream));
      CHECK_CUDA(topk16_bf16(logits, 15, kTargetVocab, kTargetVocabPadded, d_topk_vals, d_topk_ids, stream));
      tock(t_sel);
      CHECK_CUDA(cudaMemcpyAsync(h_topk_vals, d_topk_vals, 15 * 16 * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaMemcpyAsync(h_topk_ids, d_topk_ids, 15 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaMemcpyAsync(h_proj, dhproj, 15 * kDraftSelectorRank * sizeof(float), cudaMemcpyDeviceToHost, stream));
      std::printf("PROF step3 draft: fc=%.2f conv_mm=%.2f conv_ln_add=%.2f attn_mm=%.2f sdpa=%.2f mlp=%.2f head=%.2f sel=%.2f (sum=%.2f ms) embed_cpu=%.2fms\n",
                  t_fc, t_cmm, t_capp, t_attn_mm, t_sdpa, t_mlp, t_head, t_sel,
                  t_fc + t_cmm + t_capp + t_attn_mm + t_sdpa + t_mlp + t_head + t_sel,
                  std::chrono::duration<double, std::milli>(te1 - te0).count());
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    auto ts0 = std::chrono::steady_clock::now();
    draft_select_chain_topk_cpu(h_topk_vals, h_topk_ids, h_proj, pred_cb, succ_cb, anchor_tok, out_draft);
    auto ts1 = std::chrono::steady_clock::now();
    if (prof_this) {
      std::printf("PROF step3 draft cpu_sel=%.2fms\n", std::chrono::duration<double, std::milli>(ts1 - ts0).count());
    }
  };

  auto argmax_row = [&](int row) -> int32_t {
    return h_tgt_ids[row];
  };

  // Prefill prompt tokens: use fast M=128 target chunks before the final 2048-token draft window!
  int pos = 0;
  int n_prompt = static_cast<int>(prompt_tokens.size());
  int32_t anchor = 0;
  int ctx_start = 0;
  int n_new = 0;
  auto t_prefill0 = std::chrono::steady_clock::now();
  int draft_start_pos = std::max(0, n_prompt - kDraftWindow);
  while (pos < n_prompt) {
    if (pos < draft_start_pos && n_prompt - pos > 16) {
      int ch = std::min(MAX_PREFILL_M, draft_start_pos - pos);
      run_target(prompt_tokens.data() + pos, ch, pos, false);
      pos += ch;
      ctx_start = pos;
      n_new = 0;
      continue;
    }
    int ch = std::min(16, n_prompt - pos);
    run_target(prompt_tokens.data() + pos, ch, pos, false);
    pos += ch;
    n_new = ch;
    if (pos < n_prompt) {
      // Populate draft context cache for the trailing <=2048 window only.
      int32_t dummy[16];
      run_draft(prompt_tokens[pos - 1], n_new, ctx_start, dummy);
      ctx_start += n_new;
    }
  }
  double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prefill0).count();
  if (n_prompt >= 256) {
    std::printf("Prefill: %d tokens in %.2fs = %.0f tok/s\n", n_prompt, prefill_s, n_prompt / std::max(prefill_s, 1e-6));
  }
  anchor = argmax_row(0);
  std::vector<int32_t> generated;
  generated.push_back(anchor);

  int32_t draft_blk[16];
  int total_steps = 0;
  int total_acc = 0;
  bool hit_eos = false;
  double draft_ms_sum = 0.0, target_ms_sum = 0.0;
  auto t_gen0 = std::chrono::steady_clock::now();
  while (static_cast<int>(generated.size()) < gen_tokens && !hit_eos) {
    prof_this = do_profile && (total_steps == 3);
    auto td0 = std::chrono::steady_clock::now();
    // Overlap first offloaded down_proj H2D DMA with the entire 5-layer draft step!
    bool prefetched0 = false;
    if (!offloaded_ids.empty()) {
      prefetch_down(0, 0);
      prefetched0 = true;
    }
    run_draft(anchor, n_new, ctx_start, draft_blk);
    auto td1 = std::chrono::steady_clock::now();
    ctx_start += n_new;
    run_target(draft_blk, 16, pos, true, prefetched0);
    auto td2 = std::chrono::steady_clock::now();
    prof_this = false;
    draft_ms_sum += std::chrono::duration<double, std::milli>(td1 - td0).count();
    target_ms_sum += std::chrono::duration<double, std::milli>(td2 - td1).count();
    int acc = 0;
    int32_t bonus = 0;
    for (int k = 0; k < 15; ++k) {
      int32_t tgt = argmax_row(k);
      if (tgt == draft_blk[k + 1]) {
        generated.push_back(tgt);
        ++acc;
        if (stop_eos && tgt == 200001) { hit_eos = true; break; }
      } else {
        bonus = tgt;
        break;
      }
    }
    if (!hit_eos) {
      if (acc == 15) bonus = argmax_row(15);
      generated.push_back(bonus);
      if (stop_eos && bonus == 200001) hit_eos = true;
      anchor = bonus;
    }
    n_new = acc + 1;
    pos += acc + 1;
    total_acc += acc + 1;
    ++total_steps;
  }
  double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();
  std::printf("Speculative DFlash2: %zu tokens in %.3fs = %.1f tok/s | steps=%d avg_acc=%.2f/step | draft=%.2fms target=%.2fms\n",
              generated.size(), gen_s, (generated.size() - 1) / std::max(gen_s, 1e-6),
              total_steps, double(total_acc) / std::max(total_steps, 1),
              draft_ms_sum / std::max(total_steps, 1),
              target_ms_sum / std::max(total_steps, 1));
  std::printf("IDS:");
  for (int32_t id : generated) std::printf(" %d", id);
  std::printf("\n");
  return 0;
}
