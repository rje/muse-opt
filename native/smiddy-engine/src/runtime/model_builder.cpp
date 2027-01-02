#include "runtime/model_builder.h"

#include "runtime/drafters.h"
#include "runtime/kv_store.h"
#include "runtime/weights.h"
#include "smiddy/generic_ops.h"
#include "smiddy/marlin_sm120.h"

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

namespace smiddy::runtime {

namespace {
inline uint64_t read_mem_available_bytes_mb() {
#ifdef __linux__
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  uint64_t kb = 0;
  while (std::fgets(line, sizeof(line), f)) {
    if (std::sscanf(line, "MemAvailable: %lu kB", &kb) == 1) break;
  }
  std::fclose(f);
  return kb * 1024ULL;
#else
  return 0;
#endif
}

inline void advise_embed_random(const void* ptr, size_t bytes) {
#ifdef __linux__
  if (!ptr || bytes == 0) return;
  long pg = sysconf(_SC_PAGESIZE);
  if (pg <= 0) return;
  uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  uintptr_t aligned = addr & ~(static_cast<uintptr_t>(pg) - 1ULL);
  const size_t full_len = (addr - aligned) + bytes;
  madvise(reinterpret_cast<void*>(aligned), full_len, MADV_RANDOM);
  const bool allow_prewarm =
      !(std::getenv("SMIDDY_PLE_PREWARM") && std::string(std::getenv("SMIDDY_PLE_PREWARM")) == "0");
  const uint64_t mem_avail = read_mem_available_bytes_mb();
  if (allow_prewarm && mem_avail > bytes + (10ULL << 30)) {
    madvise(reinterpret_cast<void*>(aligned), full_len, MADV_WILLNEED);
  }
#else
  (void)ptr; (void)bytes;
#endif
}
}  // namespace

std::unique_ptr<RuntimeContext> build_runtime(
    const WeightArchive& archive,
    const ModelConfig& mc,
    const SmiddyEngineConfig* cfg,
    const StageBuildOptions& opt,
    char* err_buf,
    size_t err_cap) {
  if (cudaSetDevice(opt.device_id) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: cudaSetDevice failed for device " + std::to_string(opt.device_id));
    return nullptr;
  }
  auto ctx = std::make_unique<RuntimeContext>();
  auto* I = ctx.get();
  I->device_id = opt.device_id;
  I->li_begin = std::max(0, opt.li_begin);
  I->li_end = (opt.li_end < 0) ? mc.num_layers : std::min(mc.num_layers, opt.li_end);
  I->is_first_stage = opt.is_first_stage;
  I->is_last_stage = opt.is_last_stage;
  I->tp_rank = opt.tp_rank;
  I->tp_size = opt.tp_size;
  const bool is_tp2 = (opt.tp_size == 2);
  const int tp_r = opt.tp_rank;
  const int full_num_heads = mc.num_heads;
  if (is_tp2 && (full_num_heads % 2) != 0) {
    set_err(err_buf, err_cap, "GenericEngine TP=2: num_heads must be even");
    return nullptr;
  }
  I->mc = mc;
  if (is_tp2) {
    I->mc.num_heads = full_num_heads / 2;
  }
  I->cfg = *cfg;
  I->use_geglu = (mc.hidden_act.find("gelu") != std::string::npos);
  if (cfg->kv_dtype == 0) {
    I->kv_mode = 0;
  } else {
    const char* q4_env = std::getenv("SMIDDY_KV_Q4");
    if (q4_env && std::string(q4_env) == "0") {
      I->kv_mode = 1;
    } else {
      I->kv_mode = 2;
    }
  }
  I->use_i8_kv = (I->kv_mode == 1);
  {
    const char* cpu_env = std::getenv("SMIDDY_CPU_OFFLOAD_GEMV");
    if (cpu_env && std::string(cpu_env) == "0") {
      I->cpu_offload_gemv = false;
    } else if (cpu_env && std::string(cpu_env) == "1") {
      I->cpu_offload_gemv = true;
    } else {
      // GPU double-buffered dense_async_dma beats CPU AVX-512 GEMV for drafted verify (M>=2)
      // on PCIe 4/5 rigs; keep SMIDDY_CPU_OFFLOAD_GEMV=1 opt-in for slow-PCIe hosts.
      I->cpu_offload_gemv = false;
    }
  }
  I->dense_async_dma =
      !(std::getenv("SMIDDY_DENSE_ASYNC_DMA") && std::string(std::getenv("SMIDDY_DENSE_ASYNC_DMA")) == "0");

  const cudaError_t sc_err = is_tp2
      ? cudaStreamCreateWithFlags(&I->stream, cudaStreamNonBlocking)
      : cudaStreamCreate(&I->stream);
  if (sc_err != cudaSuccess ||
      cuda::init_marlin_scratch(opt.device_id, I->stream) != cudaSuccess ||
      cuda::init_generic_smalln_scratch(opt.device_id, I->stream) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: CUDA stream / Marlin scratch init failed");
    return nullptr;
  }
  struct W4A4BuildGuard {
    bool prev_;
    explicit W4A4BuildGuard(bool on) : prev_(get_w4a4_build_mode()) { set_w4a4_build_mode(on); }
    ~W4A4BuildGuard() { set_w4a4_build_mode(prev_); }
  };
  struct W4A8BuildGuard {
    bool prev_;
    explicit W4A8BuildGuard(bool on) : prev_(get_w4a8_build_mode()) { set_w4a8_build_mode(on); }
    ~W4A8BuildGuard() { set_w4a8_build_mode(prev_); }
  };
  {
    int cc_major = 0, cc_minor = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, opt.device_id);
    cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, opt.device_id);
    I->is_sm120 = (cc_major == 12 && cc_minor == 0);
    I->is_sm89 = (cc_major == 8 && cc_minor == 9);
    // Gemma-4's extreme pre_ffn_ln/down_proj activation outliers (|w| up to 512, input_scale up to 0.41)
    // corrupt sm_120a W4A4 prefill; default Gemma-4 to W4A16 (same speed-class at small M, 100% clean).
    const bool is_gemma4 = (mc.model_type.find("gemma4") != std::string::npos);
    // Honor checkpoints calibrated specifically for W4A16_NVFP4 (no input_scale).
    bool is_w4a16_nvfp4 = false;
    if (cfg && cfg->ptd_path && cfg->ptd_path[0]) {
      std::string p(cfg->ptd_path);
      auto slash = p.find_last_of("/\\");
      std::ifstream f_dir(p + "/hf_quant_config.json");
      if (!f_dir.good() && slash != std::string::npos) {
        f_dir.open(p.substr(0, slash) + "/hf_quant_config.json");
      }
      if (f_dir.good()) {
        std::string qc((std::istreambuf_iterator<char>(f_dir)), std::istreambuf_iterator<char>());
        if (qc.find("\"W4A16_NVFP4\"") != std::string::npos) is_w4a16_nvfp4 = true;
      } else if (archive.has_config_json()) {
        const std::string& cjson = archive.config_json();
        if (cjson.find("\"W4A16_NVFP4\"") != std::string::npos) is_w4a16_nvfp4 = true;
      }
    }
    I->use_w4a4 = I->is_sm120 && !is_gemma4 && !is_w4a16_nvfp4;
    if (const char* we = std::getenv("SMIDDY_W4A4")) {
      if (std::string(we) == "0") I->use_w4a4 = false;
      else if (std::string(we) == "1" && I->is_sm120) I->use_w4a4 = true;
    }
    // v3.3 (W567): W4A16-layout-compatible FP32-accum W4A8 dense + MoE prefill kernels
    // are verified 100% accurate via SMIDDY_W4A8=1, but empirical 1x4090 Ada sm_89 testing
    // showed FP32-accum FP8 MMA matches (does not beat) FP16-accum W4A16 TFLOPS on GeForce
    // Ada (7,435 vs 8,696 tok/s on Qwen4, while FP16-accum FP8 overflows on ModelOpt scales).
    // Keep W4A16 f16acc as default on sm_89 and expose W4A8 prefill as opt-in SMIDDY_W4A8=1.
    I->use_w4a8 = false;
    if (const char* w8e = std::getenv("SMIDDY_W4A8")) {
      if (std::string(w8e) == "0") {
        I->use_w4a8 = false;
      } else if (std::string(w8e) == "1" && (I->is_sm89 || I->is_sm120)) {
        I->use_w4a4 = false;
        I->use_w4a8 = true;
      }
    }
    bool f16acc = true;
    if (const char* fe = std::getenv("SMIDDY_PREFILL_F16ACC")) f16acc = (std::string(fe) != "0");
    bool pdl = (cc_major >= 9);
    if (const char* pe = std::getenv("SMIDDY_PDL")) pdl = (std::string(pe) != "0");
    cuda::set_marlin_prefill_f16acc_enabled(f16acc);
    cuda::set_marlin_pdl_enabled(pdl);
  }
  W4A4BuildGuard w4a4_guard(I->use_w4a4);
  // Keep weights packed in standard MarlinMode::W4A16 layout even when use_w4a8 is active;
  // W4A8 prefill kernels transpose B in registers and M<32 decode stays fast W4A16.
  W4A8BuildGuard w4a8_guard(false);

  // Auto-detect HF prefix ("model.language_model" for Gemma 4 multimodal checkpoints, else "model").
  const std::string base_pfx =
      archive.find("model.language_model.embed_tokens.weight") != nullptr
          ? "model.language_model"
          : "model";

  size_t init_free = 0, init_total = 0;
  uint64_t headroom_bytes = 512ULL * 1024 * 1024;
  if (cudaMemGetInfo(&init_free, &init_total) == cudaSuccess && init_total > 0) {
    headroom_bytes = std::clamp<uint64_t>(init_total / 24ULL, 384ULL * 1024 * 1024, 512ULL * 1024 * 1024);
  }
  if (const char* hr_env = std::getenv("SMIDDY_VRAM_HEADROOM_MB")) {
    long mb = std::atol(hr_env);
    if (mb > 0) headroom_bytes = static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
  }

  int max_ctx = std::max(64, cfg->max_ctx);
  if (opt.chunk_m_override > 0) {
    I->chunk_m = opt.chunk_m_override;
  } else if (mc.num_experts > 0 && mc.hidden_size <= 2048) {
    I->chunk_m = (init_total >= 14ULL * 1024 * 1024 * 1024) ? 4096 : 1024;
  } else if (mc.num_experts == 0 && mc.hidden_size <= 5376) {
    I->chunk_m = (init_total >= 14ULL * 1024 * 1024 * 1024) ? 1024 : RuntimeContext::kDefaultChunkM;
  } else {
    I->chunk_m = RuntimeContext::kDefaultChunkM;
  }
  if (const char* ce_env = std::getenv("SMIDDY_PREFILL_CHUNK_M")) {
    int cmv = std::atoi(ce_env);
    if (cmv >= 64) I->chunk_m = std::clamp(cmv, 64, 4096);
  }
  I->chunk_m = std::min(I->chunk_m, max_ctx);
  I->layers.resize(mc.num_layers);
  I->hc_active = (mc.hc_count > 1);
  bool has_gdn = false;
  bool has_ple = false;
  bool has_qsa = false;
  bool has_attn_og = false;
  bool has_shared_exp = false;
  int max_gdn_qkv = 0;
  int max_gdn_val = 0;
  int max_gdn_nv = 0;
  int max_qsa_q = 0;
  int max_qsa_k = 0;
  int max_qsa_gb = 0;
  int max_qsa_groups = 0;

  // Precompute KV cache & scratch reservation so auto-offload leaves safe VRAM headroom.
  uint64_t total_kv_bytes = 0;
  uint64_t extra_state_bytes = 0;
  int max_head_dim = 64;
  for (int li = I->li_begin; li < I->li_end; ++li) {
    if (mc.is_linear_layer(li)) {
      has_gdn = true;
      int nk = std::max(1, mc.linear_num_key_heads);
      int nv = std::max(1, mc.linear_num_value_heads);
      int dk = (mc.linear_key_head_dim > 0) ? mc.linear_key_head_dim : 128;
      int dv = (mc.linear_value_head_dim > 0) ? mc.linear_value_head_dim : 128;
      int qkv_d = 2 * nk * dk + nv * dv;
      max_gdn_qkv = std::max(max_gdn_qkv, qkv_d);
      max_gdn_val = std::max(max_gdn_val, nv * dv);
      max_gdn_nv = std::max(max_gdn_nv, nv);
      extra_state_bytes += uint64_t(nv) * dk * dv * 4ULL +
                           uint64_t(std::max(1, mc.linear_conv_kernel_dim - 1)) * qkv_d * 2ULL;
      continue;
    }
    auto& kv = I->layers[li].seq_mixer.attn.kv;
    kv.configure(mc, li, max_ctx, I->chunk_m, I->kv_mode);
    total_kv_bytes += KvLayerCache::estimate_bytes(mc, li, max_ctx, I->chunk_m, I->kv_mode);
    max_head_dim = std::max(max_head_dim, kv.head_dim);
    I->max_q_dim = std::max(I->max_q_dim, mc.num_heads * kv.head_dim);
    I->max_kv_dim = std::max(I->max_kv_dim, kv.kv_heads * kv.head_dim);
    if (mc.has_attn_output_gate) has_attn_og = true;
    if (mc.indexer_budget > 0 && mc.indexer_compress_ratio > 0 && mc.indexer_head_dim > 0) {
      has_qsa = true;
      int mg = (max_ctx + mc.indexer_compress_ratio - 1) / mc.indexer_compress_ratio;
      int gb = mc.indexer_budget / mc.indexer_compress_ratio;
      max_qsa_q = std::max(max_qsa_q, mc.indexer_n_heads * mc.indexer_head_dim);
      max_qsa_k = std::max(max_qsa_k, mc.indexer_head_dim);
      max_qsa_gb = std::max(max_qsa_gb, gb);
      max_qsa_groups = std::max(max_qsa_groups, mg);
      extra_state_bytes += uint64_t(mg) * mc.indexer_head_dim * 2ULL;
    }
  }
  if (!mc.ple_layer_ids.empty()) has_ple = true;
  if (mc.shared_expert_intermediate_size > 0) has_shared_exp = true;
  if (I->max_q_dim == 0) {
    I->max_q_dim = mc.num_heads * mc.head_dim;
    I->max_kv_dim = mc.num_kv_heads * mc.head_dim;
    max_head_dim = std::max(max_head_dim, mc.head_dim);
  }
  if (cuda::init_generic_sdpa_scratch(
          RuntimeContext::kMaxVerifyM, mc.num_heads, max_head_dim, I->stream) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: Split-KV SDPA scratch init failed");
    return nullptr;
  }
  I->max_ffn = std::max({mc.ffn_dim, mc.moe_intermediate_size, mc.shared_expert_intermediate_size});
  if (mc.num_experts > 0) {
    I->max_E = mc.num_experts;
    I->max_top_k = std::max(1, mc.num_experts_per_tok);
  }
  const uint64_t cm_u64 = static_cast<uint64_t>(I->chunk_m);
  const uint64_t tk_u64 = static_cast<uint64_t>(std::max(1, I->max_top_k));
  const uint64_t moe_sub_assign_u64 =
      (I->max_E > 0)
          ? std::max<uint64_t>(
                (I->chunk_m >= 4096 && ((mc.moe_intermediate_size > 0 ? mc.moe_intermediate_size : mc.ffn_dim) <= 1024)) ? 8192ULL : cm_u64,
                static_cast<uint64_t>(RuntimeContext::kMoeGroupedSubM) * tk_u64)
          : 0ULL;
  I->moe_max_sub_rows = (I->max_E > 0) ? static_cast<int>(moe_sub_assign_u64) : I->chunk_m;
  const int moe_ffn_est = (mc.moe_intermediate_size > 0) ? mc.moe_intermediate_size : mc.ffn_dim;
  const uint64_t moe_gu_elems = (I->max_E > 0) ? (moe_sub_assign_u64 * 2ULL * uint64_t(moe_ffn_est)) : 0ULL;
  const uint64_t moe_mid_elems = (I->max_E > 0) ? (moe_sub_assign_u64 * uint64_t(moe_ffn_est)) : 0ULL;
  const uint64_t moe_out_elems = (I->max_E > 0) ? (moe_sub_assign_u64 * uint64_t(mc.hidden_size)) : 0ULL;
  uint64_t exact_scratch_bytes =
      2ULL * (cm_u64 * mc.hidden_size * 4ULL +
              cm_u64 * (I->max_q_dim + 2ULL * I->max_kv_dim) +
              cm_u64 * I->max_q_dim * 3ULL +
              cm_u64 * I->max_kv_dim * 2ULL +
              std::max<uint64_t>(std::max<uint64_t>(cm_u64, tk_u64) * 2ULL * I->max_ffn, moe_gu_elems) +
              std::max<uint64_t>(std::max<uint64_t>(cm_u64, tk_u64) * I->max_ffn, moe_mid_elems) * 2ULL +
              static_cast<uint64_t>(mc.vocab_size)) +
      static_cast<uint64_t>(mc.vocab_size) * 4ULL +
      (cm_u64 + 1ULL) * 4ULL + 4ULL;
  if (I->max_E > 0) {
    uint64_t n_assign_u64 = cm_u64 * tk_u64;
    uint64_t exp_packed_est = align256(uint64_t(moe_ffn_est) * mc.hidden_size) +
                              align256(uint64_t(moe_ffn_est) * (mc.hidden_size / 8)) +
                              align256(uint64_t(mc.hidden_size) * (moe_ffn_est / 2)) +
                              align256(uint64_t(mc.hidden_size) * (moe_ffn_est / 16)) + 1024ULL;
    exact_scratch_bytes +=
        cm_u64 * I->max_E * 2ULL +
        n_assign_u64 * 24ULL +
        n_assign_u64 * 12ULL +
        (n_assign_u64 + uint64_t((I->chunk_m + RuntimeContext::kMoeGroupedSubM - 1) / RuntimeContext::kMoeGroupedSubM) * uint64_t(I->max_E)) * 12ULL +
        2ULL * (cm_u64 * mc.hidden_size + std::max<uint64_t>(std::max<uint64_t>(cm_u64, tk_u64) * mc.hidden_size, moe_out_elems)) +
        2ULL * exp_packed_est;
  }
  uint64_t dense_stage_reserve = 0;
  if (I->max_E == 0 && I->dense_async_dma) {
    uint64_t est_gu = 2ULL * static_cast<uint64_t>(mc.ffn_dim) *
                      (static_cast<uint64_t>(mc.hidden_size / 2) + static_cast<uint64_t>(mc.hidden_size / 16));
    dense_stage_reserve = 1ULL * est_gu;
  }
  const uint64_t sdpa_scratch_bytes =
      static_cast<uint64_t>(RuntimeContext::kMaxVerifyM) * static_cast<uint64_t>(mc.num_heads) * 32ULL *
      (static_cast<uint64_t>(max_head_dim) * 4ULL + 8ULL);
  const uint64_t q_gate_bytes = has_attn_og
      ? (align256(cm_u64 * 2ULL * I->max_q_dim * 2ULL) + align256(cm_u64 * I->max_q_dim * 2ULL))
      : 0ULL;
  const uint64_t gdn_bytes = has_gdn
      ? (align256(cm_u64 * max_gdn_qkv * 2ULL) * 2ULL +
         align256(cm_u64 * max_gdn_val * 2ULL) * 2ULL +
         align256(cm_u64 * max_gdn_nv * 2ULL) * 3ULL)
      : 0ULL;
  const uint64_t ple_work_bytes = has_ple
      ? (align256(cm_u64 * uint64_t(mc.hc_count) * mc.hidden_size * 2ULL) * 3ULL +
         align256(cm_u64 * mc.hidden_size * 2ULL))
      : 0ULL;
  const uint64_t mixer_scratch_bytes = std::max({q_gate_bytes, gdn_bytes, ple_work_bytes});
  const uint64_t gdn_chunk_bytes = has_gdn
      ? (uint64_t(max_gdn_nv) * 147968ULL * 4ULL)
      : 0ULL;
  uint64_t qwen4_scratch_bytes = mixer_scratch_bytes + gdn_chunk_bytes;
  if (I->hc_active) {
    qwen4_scratch_bytes += cm_u64 * uint64_t(mc.hc_count) * mc.hidden_size * 4ULL +
                           cm_u64 * uint64_t(std::max(1, mc.hc_lowrank)) * 2ULL;
  }
  if (has_ple) {
    size_t pdim = size_t(mc.ple_embed_dim > 0 ? mc.ple_embed_dim : mc.hidden_size);
    qwen4_scratch_bytes += cm_u64 * uint64_t(pdim) * 2ULL;
  }
  if (has_qsa) {
    I->qsa_batch = std::clamp<int>(
        static_cast<int>((16ULL * 1024 * 1024) / (static_cast<uint64_t>(std::max(1, max_qsa_groups)) * 4ULL)),
        RuntimeContext::kQsaBatch, 512);
    qwen4_scratch_bytes += uint64_t(I->qsa_batch) * uint64_t(max_qsa_groups) * 4ULL +
                           cm_u64 * uint64_t(max_qsa_gb) * 4ULL;
  }
  const uint64_t base_reserve_bytes =
      exact_scratch_bytes + sdpa_scratch_bytes + dense_stage_reserve +
      extra_state_bytes + qwen4_scratch_bytes +
      21ULL * 1024 * 1024 + 64ULL * 1024 * 1024 + headroom_bytes;
  uint64_t remaining_kv_bytes = total_kv_bytes;

  uint64_t resident_bytes = 0;
  uint64_t offloaded_bytes = 0;
  uint64_t max_stage_b = 0;
  uint64_t max_stage_s = 0;
  uint64_t max_stage_bf16 = 0;
  uint64_t max_exp_packed_stride = 0;
  bool need_unfused_dma = false;
  int fused_qkv_layers = 0;
  int fused_kv_layers = 0;
  int fused_dense_gu_layers = 0;
  int fused_moe_gu_layers = 0;
  int resident_moe_layers = 0;
  int offloaded_moe_layers = 0;
  int s6b_lin = 0;
  int s6b_moe_gu = 0;
  int s6b_moe_dn = 0;
  bool embed_mmap = false;

  // ==================== PASS A: non-MLP weights, router weights, norms, KV caches ====================
  const std::string embed_name = base_pfx + ".embed_tokens.weight";
  if (!mc.tie_word_embeddings) {
    const TensorInfo* eti = archive.find(embed_name);
    if (!eti || !archive.data_ptr(*eti)) {
      set_err(err_buf, err_cap, "missing untied embed_tokens: " + embed_name);
      return nullptr;
    }
    size_t elems = size_t(mc.vocab_size) * mc.hidden_size;
    if (eti->dtype == "BF16" && eti->nbytes == elems * 2) {
      I->h_embed_mmap = reinterpret_cast<const __nv_bfloat16*>(archive.data_ptr(*eti));
      advise_embed_random(I->h_embed_mmap, elems * 2);
    } else if (eti->dtype == "F32" && eti->nbytes == elems * 4) {
      I->h_embed_mmap_f32 = reinterpret_cast<const float*>(archive.data_ptr(*eti));
      advise_embed_random(I->h_embed_mmap_f32, elems * 4);
    } else {
      set_err(err_buf, err_cap, "unexpected dtype/size for untied embed_tokens: " + embed_name);
      return nullptr;
    }
    if (I->is_first_stage) {
      if (cudaMallocHost(&I->h_embed_pin, size_t(I->chunk_m) * size_t(mc.hidden_size) * sizeof(__nv_bfloat16)) != cudaSuccess) {
        set_err(err_buf, err_cap, "GenericEngine: OOM allocating pinned host embed gather buffer");
        return nullptr;
      }
    }
    embed_mmap = true;
  } else {
    const uint64_t embed_bf16_bytes = uint64_t(mc.vocab_size) * uint64_t(mc.hidden_size) * 2ULL;
    const TensorInfo* eti = archive.find(embed_name);
    const uint8_t* raw_ptr = eti ? archive.data_ptr(*eti) : nullptr;
    const size_t elems = size_t(mc.vocab_size) * mc.hidden_size;
    const bool is_bf16 = (eti && eti->dtype == "BF16" && eti->nbytes == elems * 2);
    const bool is_f32 = (eti && eti->dtype == "F32" && eti->nbytes == elems * 4);
    if (raw_ptr && is_bf16) {
      I->h_embed_mmap = reinterpret_cast<const __nv_bfloat16*>(raw_ptr);
      advise_embed_random(I->h_embed_mmap, elems * 2);
    } else if (raw_ptr && is_f32) {
      I->h_embed_mmap_f32 = reinterpret_cast<const float*>(raw_ptr);
      advise_embed_random(I->h_embed_mmap_f32, elems * 4);
    }

    std::string lm_mode = "auto";
    if (const char* le = std::getenv("SMIDDY_TIED_LM_HEAD_DTYPE")) {
      lm_mode = le;
    }
    bool want_quant_tied = false;
    if (lm_mode == "i8" || lm_mode == "nvfp4") {
      want_quant_tied = true;
    } else if (lm_mode != "bf16" && embed_bf16_bytes >= (256ULL << 20)) {
      if (raw_ptr && (is_bf16 || is_f32) &&
          ((mc.vocab_size % 64) == 0) && ((mc.hidden_size % 64) == 0)) {
        // Always quantize large (>=256 MiB) tied lm_head to NVFP4 unless BF16 is explicitly requested;
        // cuts lm_head bandwidth ~4x on 24-32 GB cards and frees VRAM for KV/experts.
        want_quant_tied = true;
      } else {
        uint64_t text_bytes = 0;
        for (const auto& te : archive.entries()) {
          if (te.name.find("vision") != std::string::npos ||
              te.name.find(".visual.") != std::string::npos ||
              te.name.rfind("mtp.", 0) == 0 ||
              te.name.find("ngram_embedding") != std::string::npos) {
            continue;
          }
          text_bytes += te.nbytes;
        }
        size_t cur_free = 0, cur_total = 0;
        if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
          uint64_t budget = (cur_free > base_reserve_bytes + total_kv_bytes)
                                ? (uint64_t(cur_free) - base_reserve_bytes - total_kv_bytes)
                                : 0ULL;
          if (text_bytes > budget) want_quant_tied = true;
        }
      }
    }
    if (want_quant_tied) {
      if (!raw_ptr || (!is_bf16 && !is_f32)) {
        set_err(err_buf, err_cap, "unexpected dtype/size for tied quantized embed_tokens: " + embed_name);
        return nullptr;
      }
      if (I->is_first_stage) {
        if (cudaMallocHost(&I->h_embed_pin, size_t(I->chunk_m) * size_t(mc.hidden_size) * sizeof(__nv_bfloat16)) != cudaSuccess) {
          set_err(err_buf, err_cap, "GenericEngine: OOM allocating pinned host embed gather buffer");
          return nullptr;
        }
      }
      embed_mmap = true;

      if (I->is_last_stage) {
        const bool want_nvfp4_tied =
            (lm_mode != "i8") && ((mc.vocab_size % 64) == 0) && ((mc.hidden_size % 64) == 0);
        if (want_nvfp4_tied) {
          if (!load_quantized_nvfp4_proj_raw(
                  raw_ptr, is_f32, mc.vocab_size, mc.hidden_size,
                  I->stream, I->lm_head_proj, &resident_bytes, err_buf, err_cap)) {
            return nullptr;
          }
          I->has_untied_head = true;
          I->use_tied_nvfp4_lm_head = true;
          if (I->lm_head_proj.s_base >= 0) ++s6b_lin;
        } else {
          std::vector<int8_t> hq(elems);
          std::vector<float> hsc(mc.vocab_size);
          const int V = mc.vocab_size;
          const int H = mc.hidden_size;
          const int nt = std::max(1, std::min<int>(16, static_cast<int>(std::thread::hardware_concurrency())));
          std::vector<std::thread> threads;
          threads.reserve(nt);
          for (int t = 0; t < nt; ++t) {
            threads.emplace_back([&, t]() {
              int v0 = static_cast<int>((static_cast<int64_t>(t) * V) / nt);
              int v1 = static_cast<int>((static_cast<int64_t>(t + 1) * V) / nt);
              const __nv_bfloat16* bf = is_bf16 ? I->h_embed_mmap : nullptr;
              const float* ff = is_f32 ? I->h_embed_mmap_f32 : nullptr;
              for (int v = v0; v < v1; ++v) {
                size_t row = size_t(v) * H;
                float amax = 0.0f;
                for (int k = 0; k < H; ++k) {
                  float val = is_bf16 ? __bfloat162float(bf[row + k]) : ff[row + k];
                  float av = std::fabs(val);
                  if (av > amax) amax = av;
                }
                float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                float inv = 1.0f / sc;
                hsc[v] = sc;
                for (int k = 0; k < H; ++k) {
                  float val = is_bf16 ? __bfloat162float(bf[row + k]) : ff[row + k];
                  float qf = std::clamp(val * inv, -127.0f, 127.0f);
                  hq[row + k] = static_cast<int8_t>(std::lrintf(qf));
                }
              }
            });
          }
          for (auto& th : threads) th.join();
          if (cudaMalloc(&I->lm_head_i8, elems) != cudaSuccess ||
              cudaMalloc(&I->lm_head_i8_scale, size_t(V) * 4) != cudaSuccess ||
              cudaMemcpyAsync(I->lm_head_i8, hq.data(), elems, cudaMemcpyHostToDevice, I->stream) != cudaSuccess ||
              cudaMemcpyAsync(I->lm_head_i8_scale, hsc.data(), size_t(V) * 4, cudaMemcpyHostToDevice, I->stream) != cudaSuccess ||
              cudaStreamSynchronize(I->stream) != cudaSuccess) {
            set_err(err_buf, err_cap, "GenericEngine: OOM/error uploading tied INT8 lm_head");
            return nullptr;
          }
          I->use_tied_i8_lm_head = true;
          resident_bytes += elems + uint64_t(V) * 4ULL;
        }
      }
    } else if (I->is_first_stage || I->is_last_stage) {
      I->embed_tokens = load_bf16_tensor(
          archive, embed_name,
          size_t(mc.vocab_size) * mc.hidden_size, I->stream, err_buf, err_cap);
      if (!I->embed_tokens) return nullptr;
      resident_bytes += embed_bf16_bytes;
    }
  }

  if (I->is_last_stage && !mc.tie_word_embeddings &&
      (archive.find("lm_head.weight") != nullptr || archive.find("lm_head.weight_scale_2") != nullptr)) {
    I->has_untied_head = true;
    const TensorInfo* lti = archive.find("lm_head.weight");
    const uint8_t* raw_ptr = lti ? archive.data_ptr(*lti) : nullptr;
    const size_t elems = size_t(mc.vocab_size) * size_t(mc.hidden_size);
    const bool is_bf16 = (lti && lti->dtype == "BF16" && lti->nbytes == elems * 2);
    const bool is_f32 = (lti && lti->dtype == "F32" && lti->nbytes == elems * 4);
    const bool has_s2 = (archive.find("lm_head.weight_scale_2") != nullptr);
    std::string lm_mode = "auto";
    if (const char* ue = std::getenv("SMIDDY_UNTIED_LM_HEAD_DTYPE")) {
      lm_mode = ue;
    } else if (const char* te = std::getenv("SMIDDY_TIED_LM_HEAD_DTYPE")) {
      lm_mode = te;
    }
    bool want_quant_untied = false;
    if (!has_s2 && raw_ptr && (is_bf16 || is_f32) &&
        ((mc.vocab_size % 64) == 0) && ((mc.hidden_size % 64) == 0)) {
      if (lm_mode == "nvfp4") {
        want_quant_untied = true;
      } else if (lm_mode != "bf16" && uint64_t(elems) * 2ULL >= (256ULL << 20)) {
        size_t cur_free = 0, cur_total = 0;
        const uint64_t bf16_bytes = uint64_t(elems) * 2ULL;
        const bool vram_tight =
            (cudaMemGetInfo(&cur_free, &cur_total) != cudaSuccess) ||
            (cur_free < bf16_bytes + base_reserve_bytes + remaining_kv_bytes + (2ULL << 30));
        if (vram_tight) want_quant_untied = true;
      }
    }
    if (want_quant_untied) {
      if (!load_quantized_nvfp4_proj_raw(
              raw_ptr, is_f32, mc.vocab_size, mc.hidden_size,
              I->stream, I->lm_head_proj, &resident_bytes, err_buf, err_cap)) {
        return nullptr;
      }
    } else if (!load_linear_proj(
                   archive, "lm_head", mc.vocab_size, mc.hidden_size, false, base_reserve_bytes + remaining_kv_bytes,
                   &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                   I->stream, I->lm_head_proj, err_buf, err_cap)) {
      return nullptr;
    }
    if (I->lm_head_proj.is_nvfp4 && I->lm_head_proj.s_base >= 0) ++s6b_lin;
  }

  if (I->is_last_stage) {
    if (I->hc_active) {
      if (!I->final_hc.load(
              archive, base_pfx + ".hyper_connection_mixer",
              mc.hc_count, mc.hidden_size, mc.hc_lowrank, /*use_combine=*/false,
              base_reserve_bytes + remaining_kv_bytes,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, err_buf, err_cap)) {
        return nullptr;
      }
    } else {
      I->final_norm = load_bf16_tensor(
          archive, base_pfx + ".norm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      if (!I->final_norm) return nullptr;
    }
  }

  const int req_offload_layers = std::max(0, std::min(cfg->offload_mlps, mc.num_layers));
  const int offload_start_layer = mc.num_layers - req_offload_layers;

  int gemma4_last_swa = -1, gemma4_last_full = -1;
  if (is_tp2 && tp_r == 0 && mc.model_type.find("gemma4") != std::string::npos) {
    for (int l = 0; l < mc.num_layers; ++l) {
      if (mc.is_global_layer(l)) gemma4_last_full = l;
      else gemma4_last_swa = l;
    }
  }

  for (int li = I->li_begin; li < I->li_end; ++li) {
    auto& L = I->layers[li];
    std::string p = base_pfx + ".layers." + std::to_string(li);
    const uint64_t pass_a_res = base_reserve_bytes + remaining_kv_bytes;

    // 1. Optional PLE n-gram module (ple_layer_ids is 1-indexed).
    if (std::find(mc.ple_layer_ids.begin(), mc.ple_layer_ids.end(), li + 1) != mc.ple_layer_ids.end()) {
      I->has_stateful_layers = true;
      if (!L.ple.load(
              archive, p, mc, I->chunk_m, pass_a_res,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, err_buf, err_cap)) {
        return nullptr;
      }
    }

    // 2. Norms or Hyper-Connections.
    if (I->hc_active) {
      if (!L.attn_hc.load(
              archive, p + ".attn_hyper_connection",
              mc.hc_count, mc.hidden_size, mc.hc_lowrank, /*use_combine=*/true,
              pass_a_res, &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, err_buf, err_cap) ||
          !L.mlp_hc.load(
              archive, p + ".mlp_hyper_connection",
              mc.hc_count, mc.hidden_size, mc.hc_lowrank, /*use_combine=*/true,
              pass_a_res, &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, err_buf, err_cap)) {
        return nullptr;
      }
    } else {
      L.norms.input_ln = load_bf16_tensor(archive, p + ".input_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      if (!L.norms.input_ln) return nullptr;

      if (mc.has_post_norm) {
        L.norms.post_attn_ln = load_bf16_tensor(archive, p + ".post_attention_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
        L.norms.pre_ffn_ln = load_bf16_tensor(archive, p + ".pre_feedforward_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
        L.norms.post_ffn_ln = load_bf16_tensor(archive, p + ".post_feedforward_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
        if (!L.norms.post_attn_ln || !L.norms.pre_ffn_ln || !L.norms.post_ffn_ln) return nullptr;
      } else {
        L.norms.post_attn_ln = nullptr;
        L.norms.post_ffn_ln = nullptr;
        L.norms.pre_ffn_ln = load_bf16_tensor(archive, p + ".post_attention_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
        if (!L.norms.pre_ffn_ln) return nullptr;
      }
      bool ok_s = true;
      L.norms.layer_scalar = load_scalar_f32_opt(archive, p + ".layer_scalar", I->stream, &ok_s, err_buf, err_cap);
      if (!ok_s) return nullptr;
    }

    // 3. Sequence Mixer: GatedDeltaNet OR Full/Sliding Attention (+ optional QSA Indexer).
    if (mc.is_linear_layer(li)) {
      I->has_stateful_layers = true;
      L.seq_mixer.kind = SequenceMixer::Kind::GatedDeltaNet;
      auto& gdn = L.seq_mixer.gdn;
      const int full_nk = mc.linear_num_key_heads;
      const int full_nv = mc.linear_num_value_heads;
      if (is_tp2 && (((full_nk % 2) != 0) || ((full_nv % 2) != 0))) {
        set_err(err_buf, err_cap, "GenericEngine TP=2: GDN head counts must be even");
        return nullptr;
      }
      gdn.n_k_heads = is_tp2 ? (full_nk / 2) : full_nk;
      gdn.n_v_heads = is_tp2 ? (full_nv / 2) : full_nv;
      gdn.dk = (mc.linear_key_head_dim > 0) ? mc.linear_key_head_dim : 128;
      gdn.dv = (mc.linear_value_head_dim > 0) ? mc.linear_value_head_dim : 128;
      gdn.conv_k = mc.linear_conv_kernel_dim;
      gdn.use_sigmoid_gate = (mc.output_gate_type != "silu");
      const int full_qkv_d = 2 * full_nk * gdn.dk + full_nv * gdn.dv;
      const int full_val_d = full_nv * gdn.dv;
      int qkv_d = 2 * gdn.n_k_heads * gdn.dk + gdn.n_v_heads * gdn.dv;
      int val_d = gdn.n_v_heads * gdn.dv;
      std::string lp = p + ".linear_attn";
      const std::vector<std::pair<int, int>> qkv_ranges = {
          {tp_r * gdn.n_k_heads * gdn.dk, gdn.n_k_heads * gdn.dk},
          {full_nk * gdn.dk + tp_r * gdn.n_k_heads * gdn.dk, gdn.n_k_heads * gdn.dk},
          {2 * full_nk * gdn.dk + tp_r * gdn.n_v_heads * gdn.dv, gdn.n_v_heads * gdn.dv},
      };
      if (is_tp2) {
        WeightSlice s_qkv{full_qkv_d, mc.hidden_size, qkv_ranges, 0, 0, true};
        WeightSlice s_z{full_val_d, mc.hidden_size, {{tp_r * val_d, val_d}}, 0, 0, true};
        WeightSlice s_ab{full_nv, mc.hidden_size, {{tp_r * gdn.n_v_heads, gdn.n_v_heads}}, 0, 0, true};
        WeightSlice s_out{mc.hidden_size, full_val_d, {}, tp_r * val_d, val_d, tp_r == 0};
        if (!load_linear_proj_sliced(archive, lp + ".in_proj_qkv", s_qkv, false, pass_a_res,
                                     &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                                     I->stream, gdn.in_proj_qkv, err_buf, err_cap) ||
            !load_linear_proj_sliced(archive, lp + ".in_proj_z", s_z, false, pass_a_res,
                                     &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                                     I->stream, gdn.in_proj_z, err_buf, err_cap) ||
            !load_linear_proj_sliced(archive, lp + ".in_proj_a", s_ab, false, pass_a_res,
                                     &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                                     I->stream, gdn.in_proj_a, err_buf, err_cap) ||
            !load_linear_proj_sliced(archive, lp + ".in_proj_b", s_ab, false, pass_a_res,
                                     &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                                     I->stream, gdn.in_proj_b, err_buf, err_cap) ||
            !load_linear_proj_sliced(archive, lp + ".out_proj", s_out, false, pass_a_res,
                                     &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                                     I->stream, gdn.out_proj, err_buf, err_cap)) {
          return nullptr;
        }
      } else if (!load_linear_proj(archive, lp + ".in_proj_qkv", qkv_d, mc.hidden_size, false, pass_a_res,
                            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                            I->stream, gdn.in_proj_qkv, err_buf, err_cap) ||
          !load_linear_proj(archive, lp + ".in_proj_z", val_d, mc.hidden_size, false, pass_a_res,
                            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                            I->stream, gdn.in_proj_z, err_buf, err_cap) ||
          !load_linear_proj(archive, lp + ".in_proj_a", gdn.n_v_heads, mc.hidden_size, false, pass_a_res,
                            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                            I->stream, gdn.in_proj_a, err_buf, err_cap) ||
          !load_linear_proj(archive, lp + ".in_proj_b", gdn.n_v_heads, mc.hidden_size, false, pass_a_res,
                            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                            I->stream, gdn.in_proj_b, err_buf, err_cap) ||
          !load_linear_proj(archive, lp + ".out_proj", mc.hidden_size, val_d, false, pass_a_res,
                            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                            I->stream, gdn.out_proj, err_buf, err_cap)) {
        return nullptr;
      }
      if (gdn.in_proj_qkv.is_nvfp4 && gdn.in_proj_qkv.s_base >= 0) ++s6b_lin;
      if (gdn.in_proj_z.is_nvfp4 && gdn.in_proj_z.s_base >= 0) ++s6b_lin;
      if (gdn.out_proj.is_nvfp4 && gdn.out_proj.s_base >= 0) ++s6b_lin;

      // Fuse resident BF16 in_proj_a + in_proj_b -> [2*n_v_heads, H] (exact BN=64 tile for MMA GEMM).
      if (!gdn.in_proj_a.offloaded && !gdn.in_proj_b.offloaded &&
          !gdn.in_proj_a.is_nvfp4 && !gdn.in_proj_b.is_nvfp4 &&
          gdn.in_proj_a.w_bf16 != nullptr && gdn.in_proj_b.w_bf16 != nullptr &&
          gdn.in_proj_a.bias == nullptr && gdn.in_proj_b.bias == nullptr &&
          gdn.in_proj_a.N == gdn.n_v_heads && gdn.in_proj_b.N == gdn.n_v_heads &&
          gdn.in_proj_a.K == mc.hidden_size && gdn.in_proj_b.K == mc.hidden_size) {
        size_t ab_elems = size_t(gdn.n_v_heads) * mc.hidden_size;
        __nv_bfloat16* d_ab = nullptr;
        if (cudaMalloc(&d_ab, 2ULL * ab_elems * sizeof(__nv_bfloat16)) == cudaSuccess) {
          cudaError_t ce_a = cudaMemcpyAsync(
              d_ab, gdn.in_proj_a.w_bf16, ab_elems * sizeof(__nv_bfloat16),
              cudaMemcpyDeviceToDevice, I->stream);
          cudaError_t ce_b = (ce_a == cudaSuccess)
              ? cudaMemcpyAsync(
                    d_ab + ab_elems, gdn.in_proj_b.w_bf16, ab_elems * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, I->stream)
              : ce_a;
          if (ce_b == cudaSuccess) {
            gdn.in_proj_ab.w_bf16 = d_ab;
            gdn.in_proj_ab.N = 2 * gdn.n_v_heads;
            gdn.in_proj_ab.K = mc.hidden_size;
            gdn.in_proj_ab.bf16_bytes = 2ULL * ab_elems * sizeof(__nv_bfloat16);
            gdn.in_proj_ab.offloaded = false;
            gdn.in_proj_ab.is_nvfp4 = false;
            resident_bytes += gdn.in_proj_ab.bf16_bytes;
          } else {
            cudaFree(d_ab);
          }
        } else {
          cudaGetLastError();
        }
      }

      if (is_tp2) {
        const TensorInfo* cti = archive.find(lp + ".conv1d.weight");
        const uint8_t* cptr = cti ? archive.data_ptr(*cti) : nullptr;
        const size_t full_ce = size_t(full_qkv_d) * gdn.conv_k;
        if (!cptr || (cti->dtype != "BF16" && cti->dtype != "F32") ||
            (cti->dtype == "BF16" && cti->nbytes != full_ce * 2) ||
            (cti->dtype == "F32" && cti->nbytes != full_ce * 4)) {
          set_err(err_buf, err_cap, "GDN TP=2: bad conv1d.weight for " + lp);
          return nullptr;
        }
        std::vector<__nv_bfloat16> hc(size_t(qkv_d) * gdn.conv_k);
        size_t dst_r = 0;
        for (const auto& rg : qkv_ranges) {
          for (int r = 0; r < rg.second; ++r) {
            size_t src_off = size_t(rg.first + r) * gdn.conv_k;
            if (cti->dtype == "F32") {
              const float* fp = reinterpret_cast<const float*>(cptr) + src_off;
              for (int j = 0; j < gdn.conv_k; ++j) hc[dst_r * gdn.conv_k + j] = __float2bfloat16_rn(fp[j]);
            } else {
              std::memcpy(hc.data() + dst_r * gdn.conv_k,
                          reinterpret_cast<const __nv_bfloat16*>(cptr) + src_off,
                          size_t(gdn.conv_k) * 2);
            }
            ++dst_r;
          }
        }
        if (cudaMalloc(&gdn.conv1d_w, hc.size() * 2) != cudaSuccess ||
            cudaMemcpyAsync(gdn.conv1d_w, hc.data(), hc.size() * 2, cudaMemcpyHostToDevice, I->stream) != cudaSuccess) {
          set_err(err_buf, err_cap, "GDN TP=2: OOM uploading sliced conv1d.weight");
          return nullptr;
        }
      } else {
        gdn.conv1d_w = load_bf16_tensor(archive, lp + ".conv1d.weight", size_t(qkv_d) * gdn.conv_k, I->stream, err_buf, err_cap);
      }
      gdn.norm_w = load_bf16_tensor(archive, lp + ".norm.weight", gdn.dv, I->stream, err_buf, err_cap);
      if (!gdn.conv1d_w || !gdn.norm_w) return nullptr;
      auto load_f32_vec = [&](const std::string& name, int n_full, int n_off, int n_take) -> float* {
        const TensorInfo* ti = archive.find(name);
        const uint8_t* ptr = ti ? archive.data_ptr(*ti) : nullptr;
        if (!ptr || (ti->dtype != "BF16" && ti->dtype != "F32")) {
          set_err(err_buf, err_cap, "GDN: missing/bad tensor " + name);
          return nullptr;
        }
        std::vector<float> tmp(n_take);
        if (ti->dtype == "F32" && ti->nbytes == size_t(n_full) * 4) {
          std::memcpy(tmp.data(), reinterpret_cast<const float*>(ptr) + n_off, size_t(n_take) * 4);
        } else if (ti->dtype == "BF16" && ti->nbytes == size_t(n_full) * 2) {
          const __nv_bfloat16* bf = reinterpret_cast<const __nv_bfloat16*>(ptr) + n_off;
          for (int i = 0; i < n_take; ++i) tmp[i] = __bfloat162float(bf[i]);
        } else {
          set_err(err_buf, err_cap, "GDN: unexpected size for " + name);
          return nullptr;
        }
        float* d = nullptr;
        if (cudaMalloc(&d, size_t(n_take) * 4) != cudaSuccess ||
            cudaMemcpyAsync(d, tmp.data(), size_t(n_take) * 4, cudaMemcpyHostToDevice, I->stream) != cudaSuccess) {
          if (d) cudaFree(d);
          set_err(err_buf, err_cap, "GDN: OOM uploading " + name);
          return nullptr;
        }
        return d;
      };
      gdn.A_log = load_f32_vec(lp + ".A_log", full_nv, is_tp2 ? (tp_r * gdn.n_v_heads) : 0, gdn.n_v_heads);
      gdn.dt_bias = load_f32_vec(lp + ".dt_bias", full_nv, is_tp2 ? (tp_r * gdn.n_v_heads) : 0, gdn.n_v_heads);
      if (!gdn.A_log || !gdn.dt_bias) return nullptr;
      size_t cs_bytes = size_t(std::max(1, gdn.conv_k - 1)) * qkv_d * sizeof(__nv_bfloat16);
      size_t ss_bytes = size_t(gdn.n_v_heads) * gdn.dk * gdn.dv * sizeof(float);
      if (cudaMalloc(&gdn.conv_state, cs_bytes) != cudaSuccess ||
          cudaMalloc(&gdn.S_state, ss_bytes) != cudaSuccess ||
          cudaMemsetAsync(gdn.conv_state, 0, cs_bytes, I->stream) != cudaSuccess ||
          cudaMemsetAsync(gdn.S_state, 0, ss_bytes, I->stream) != cudaSuccess) {
        set_err(err_buf, err_cap, "GDN: OOM allocating recurrent state");
        return nullptr;
      }
      resident_bytes += cs_bytes + ss_bytes + uint64_t(qkv_d * gdn.conv_k + gdn.dv) * 2ULL;
    } else {
      auto& attn = L.seq_mixer.attn;
      const int full_kv_heads = attn.kv.kv_heads;
      const bool shard_kv = is_tp2 && ((full_kv_heads % 2) == 0);
      if (shard_kv) attn.kv.kv_heads = full_kv_heads / 2;
      const int full_q_dim = full_num_heads * attn.kv.head_dim;
      const int full_kv_dim = full_kv_heads * attn.kv.head_dim;
      int q_dim = I->mc.num_heads * attn.kv.head_dim;
      int kv_dim = attn.kv.kv_heads * attn.kv.head_dim;
      attn.has_output_gate = mc.has_attn_output_gate;
      attn.norm_1plus = mc.norm_1plus;
      attn.rotary_dim = (mc.partial_rotary_factor > 0.0f && mc.partial_rotary_factor < 1.0f && !mc.proportional_rope)
                            ? static_cast<int>(mc.partial_rotary_factor * attn.kv.head_dim)
                            : 0;
      bool ok = true;
      attn.q_norm = load_bf16_tensor_opt(archive, p + ".self_attn.q_norm.weight", attn.kv.head_dim, I->stream, &ok, err_buf, err_cap);
      if (!ok) return nullptr;
      attn.k_norm = load_bf16_tensor_opt(archive, p + ".self_attn.k_norm.weight", attn.kv.head_dim, I->stream, &ok, err_buf, err_cap);
      if (!ok) return nullptr;

      if (!is_tp2 && !attn.kv.k_eq_v && !attn.has_output_gate) {
        int fr = load_fused_linear_proj(
            archive,
            {p + ".self_attn.q_proj", p + ".self_attn.k_proj", p + ".self_attn.v_proj"},
            {q_dim, kv_dim, kv_dim}, mc.hidden_size,
            false, false, pass_a_res,
            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
            I->stream, attn.qkv_proj, err_buf, err_cap);
        if (fr < 0) return nullptr;
        if (fr == 1) {
          attn.has_fused_qkv = true;
          ++fused_qkv_layers;
          if (attn.qkv_proj.is_nvfp4 && attn.qkv_proj.s_base >= 0) ++s6b_lin;
        }
      }
      if (!attn.has_fused_qkv) {
        int q_proj_n = attn.has_output_gate ? (2 * q_dim) : q_dim;
        int full_q_proj_n = attn.has_output_gate ? (2 * full_q_dim) : full_q_dim;
        if (is_tp2) {
          WeightSlice sq{full_q_proj_n, mc.hidden_size, {{tp_r * q_proj_n, q_proj_n}}, 0, 0, true};
          if (!load_linear_proj_sliced(
                  archive, p + ".self_attn.q_proj", sq, false, pass_a_res,
                  &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                  I->stream, attn.q_proj, err_buf, err_cap)) {
            return nullptr;
          }
        } else if (!load_linear_proj(
                archive, p + ".self_attn.q_proj", q_proj_n, mc.hidden_size, false, pass_a_res,
                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                I->stream, attn.q_proj, err_buf, err_cap)) {
          return nullptr;
        }
        if (attn.q_proj.is_nvfp4 && attn.q_proj.s_base >= 0) ++s6b_lin;
        if (!is_tp2 && !attn.kv.k_eq_v) {
          int fr_kv = load_fused_linear_proj(
              archive,
              {p + ".self_attn.k_proj", p + ".self_attn.v_proj"},
              {kv_dim, kv_dim}, mc.hidden_size,
              false, false, pass_a_res,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, attn.kv_proj, err_buf, err_cap);
          if (fr_kv < 0) return nullptr;
          if (fr_kv == 1) {
            attn.has_fused_kv = true;
            ++fused_kv_layers;
            if (attn.kv_proj.is_nvfp4 && attn.kv_proj.s_base >= 0) ++s6b_lin;
          }
        }
        if (!attn.has_fused_kv) {
          if (is_tp2) {
            const int kv_off = shard_kv ? (tp_r * kv_dim) : 0;
            WeightSlice skv{full_kv_dim, mc.hidden_size, {{kv_off, kv_dim}}, 0, 0, true};
            if (!load_linear_proj_sliced(
                    archive, p + ".self_attn.k_proj", skv, false, pass_a_res,
                    &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                    I->stream, attn.k_proj, err_buf, err_cap) ||
                (!attn.kv.k_eq_v && !load_linear_proj_sliced(
                    archive, p + ".self_attn.v_proj", skv, false, pass_a_res,
                    &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                    I->stream, attn.v_proj, err_buf, err_cap))) {
              return nullptr;
            }
          } else if (!load_linear_proj(
                  archive, p + ".self_attn.k_proj", kv_dim, mc.hidden_size, false, pass_a_res,
                  &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                  I->stream, attn.k_proj, err_buf, err_cap) ||
              (!attn.kv.k_eq_v && !load_linear_proj(
                  archive, p + ".self_attn.v_proj", kv_dim, mc.hidden_size, false, pass_a_res,
                  &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                  I->stream, attn.v_proj, err_buf, err_cap))) {
            return nullptr;
          }
          if (attn.k_proj.is_nvfp4 && attn.k_proj.s_base >= 0) ++s6b_lin;
          if (!attn.kv.k_eq_v && attn.v_proj.is_nvfp4 && attn.v_proj.s_base >= 0) ++s6b_lin;
        }
      }
      if (is_tp2) {
        WeightSlice so{mc.hidden_size, full_q_dim, {}, tp_r * q_dim, q_dim, tp_r == 0};
        if (!load_linear_proj_sliced(
                archive, p + ".self_attn.o_proj", so, false, pass_a_res,
                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                I->stream, attn.o_proj, err_buf, err_cap)) {
          return nullptr;
        }
      } else if (!load_linear_proj(
              archive, p + ".self_attn.o_proj", mc.hidden_size, q_dim, false, pass_a_res,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, attn.o_proj, err_buf, err_cap)) {
        return nullptr;
      }
      if (attn.o_proj.is_nvfp4 && attn.o_proj.s_base >= 0) ++s6b_lin;

      int eff_rot = (attn.rotary_dim > 0) ? attn.rotary_dim : attn.kv.head_dim;
      int half_d = eff_rot / 2;
      std::vector<float> hinv(half_d, 0.0f);
      float theta = attn.kv.is_global ? mc.global_rope_theta : mc.rope_theta;
      float frac = (attn.kv.is_global && mc.proportional_rope) ? mc.partial_rotary_factor : 1.0f;
      if (theta > 0.0f) {
        int rope_angles = static_cast<int>(frac * static_cast<float>(eff_rot) / 2.0f);
        for (int j = 0; j < rope_angles; ++j) {
          hinv[j] = 1.0f / std::pow(theta, (2.0f * j) / static_cast<float>(eff_rot));
        }
      }
      if (cudaMalloc(&attn.inv_freq, size_t(half_d) * 4) != cudaSuccess ||
          cudaMemcpyAsync(attn.inv_freq, hinv.data(), size_t(half_d) * 4, cudaMemcpyHostToDevice, I->stream) != cudaSuccess) {
        set_err(err_buf, err_cap, "OOM allocating inv_freq for layer " + std::to_string(li));
        return nullptr;
      }

      if (!attn.kv.allocate(li, &remaining_kv_bytes, err_buf, err_cap)) {
        return nullptr;
      }
      attn.kv.inv_freq_ref = attn.inv_freq;
      attn.kv.rotary_dim_ref = attn.rotary_dim;
      if (shard_kv && tp_r == 0 && (li == gemma4_last_swa || li == gemma4_last_full)) {
        attn.draft_kv.configure(mc, li, max_ctx, I->chunk_m, I->kv_mode);
        if (!attn.draft_kv.allocate(li, nullptr, err_buf, err_cap)) return nullptr;
        attn.draft_kv.inv_freq_ref = attn.inv_freq;
        attn.draft_kv.rotary_dim_ref = attn.rotary_dim;
        if (!load_linear_proj(
                archive, p + ".self_attn.k_proj", full_kv_dim, mc.hidden_size, false, pass_a_res,
                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                I->stream, attn.draft_k_proj, err_buf, err_cap) ||
            (!attn.draft_kv.k_eq_v && !load_linear_proj(
                archive, p + ".self_attn.v_proj", full_kv_dim, mc.hidden_size, false, pass_a_res,
                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                I->stream, attn.draft_v_proj, err_buf, err_cap))) {
          return nullptr;
        }
        attn.has_draft_kv = true;
      }

      // Optional QSA Indexer for full-attention layers.
      std::string ip = p + ".self_attn.indexer";
      if (mc.indexer_budget > 0 && mc.indexer_compress_ratio > 0 &&
          archive.find(ip + ".index_qk_proj.weight") != nullptr) {
        I->has_stateful_layers = true;
        auto& qsa = attn.qsa;
        qsa.n_q_heads = mc.indexer_n_heads;
        qsa.head_dim = mc.indexer_head_dim;
        qsa.rotary_dim = (attn.rotary_dim > 0) ? attn.rotary_dim : mc.indexer_head_dim;
        qsa.budget = mc.indexer_budget;
        qsa.compress_ratio = mc.indexer_compress_ratio;
        qsa.group_budget = qsa.budget / qsa.compress_ratio;
        qsa.max_groups = (max_ctx + qsa.compress_ratio - 1) / qsa.compress_ratio;
        int qk_n = (qsa.n_q_heads + 1) * qsa.head_dim;
        if (!load_linear_proj(
                archive, ip + ".index_qk_proj", qk_n, mc.hidden_size, false, pass_a_res,
                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                I->stream, qsa.index_qk_proj, err_buf, err_cap)) {
          return nullptr;
        }
        qsa.q_layernorm = load_bf16_tensor(archive, ip + ".q_layernorm.weight", qsa.head_dim, I->stream, err_buf, err_cap);
        qsa.k_layernorm = load_bf16_tensor(archive, ip + ".k_layernorm.weight", qsa.head_dim, I->stream, err_buf, err_cap);
        if (!qsa.q_layernorm || !qsa.k_layernorm) return nullptr;
        int qsa_hr = qsa.rotary_dim / 2;
        std::vector<float> qi_inv(qsa_hr, 0.0f);
        if (theta > 0.0f) {
          for (int j = 0; j < qsa_hr; ++j) {
            qi_inv[j] = 1.0f / std::pow(theta, (2.0f * j) / static_cast<float>(qsa.rotary_dim));
          }
        }
        size_t tail_b = size_t(qsa.compress_ratio) * qsa.head_dim * sizeof(__nv_bfloat16);
        size_t kc_b = size_t(qsa.max_groups) * qsa.head_dim * sizeof(__nv_bfloat16);
        if (cudaMalloc(&qsa.inv_freq, size_t(qsa_hr) * 4) != cudaSuccess ||
            cudaMemcpyAsync(qsa.inv_freq, qi_inv.data(), size_t(qsa_hr) * 4, cudaMemcpyHostToDevice, I->stream) != cudaSuccess ||
            cudaMalloc(&qsa.idx_k_tail, tail_b) != cudaSuccess ||
            cudaMemsetAsync(qsa.idx_k_tail, 0, tail_b, I->stream) != cudaSuccess ||
            cudaMalloc(&qsa.idx_k_cache, kc_b) != cudaSuccess) {
          set_err(err_buf, err_cap, "QSA: OOM allocating indexer buffers");
          return nullptr;
        }
        resident_bytes += tail_b + kc_b + uint64_t(2 * qsa.head_dim) * 2ULL;
        qsa.enabled = true;
      }
    }

    // 4. Router weight (always resident on GPU for MoE layers).
    if (mc.num_experts > 0 && archive.find(p + ".mlp.gate.weight") != nullptr) {
      auto& router_w = L.ffn.moe.moe.router_w;
      router_w = load_bf16_tensor(
          archive, p + ".mlp.gate.weight", size_t(mc.num_experts) * mc.hidden_size,
          I->stream, err_buf, err_cap);
      if (!router_w) return nullptr;
      resident_bytes += uint64_t(mc.num_experts) * mc.hidden_size * sizeof(__nv_bfloat16);
    }

    // 5. Optional shared_expert + scalar gate (always resident in Pass A; rank 0 only in TP=2).
    if ((!is_tp2 || tp_r == 0) &&
        mc.shared_expert_intermediate_size > 0 &&
        archive.find(p + ".mlp.shared_expert.gate_proj.weight") != nullptr) {
      auto& se = L.ffn.shared_expert;
      int sffn = mc.shared_expert_intermediate_size;
      se.enabled = true;
      se.ffn_dim_override = sffn;
      const bool want_shared_w4a16 =
          (std::getenv("SMIDDY_SHARED_W4A16") &&
           std::string(std::getenv("SMIDDY_SHARED_W4A16")) == "1");
      {
        W4A4BuildGuard shared_guard(want_shared_w4a16 ? false : get_w4a4_build_mode());
        int fr = load_fused_linear_proj(
            archive,
            {p + ".mlp.shared_expert.gate_proj", p + ".mlp.shared_expert.up_proj"},
            {sffn, sffn}, mc.hidden_size,
            /*force_offload=*/false, /*allow_offload=*/false, pass_a_res,
            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
            I->stream, se.gate_up_proj, err_buf, err_cap);
        if (fr < 0) return nullptr;
        if (fr > 0) {
          se.has_fused_gate_up = true;
        } else {
          if (!load_linear_proj(archive, p + ".mlp.shared_expert.gate_proj", sffn, mc.hidden_size, false, pass_a_res,
                                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                                I->stream, se.gate_proj, err_buf, err_cap) ||
              !load_linear_proj(archive, p + ".mlp.shared_expert.up_proj", sffn, mc.hidden_size, false, pass_a_res,
                                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                                I->stream, se.up_proj, err_buf, err_cap)) {
            return nullptr;
          }
        }
        if (!load_linear_proj(archive, p + ".mlp.shared_expert.down_proj", mc.hidden_size, sffn, false, pass_a_res,
                              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                              I->stream, se.down_proj, err_buf, err_cap)) {
          return nullptr;
        }
      }
      if (archive.find(p + ".mlp.shared_expert_gate.weight") != nullptr) {
        if (!load_linear_proj(archive, p + ".mlp.shared_expert_gate", 1, mc.hidden_size, false, pass_a_res,
                              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                              I->stream, L.ffn.shared_expert_gate, err_buf, err_cap)) {
          return nullptr;
        }
      }
    }
  }

  // ==================== COMPANION DRAFTER (reserved on last stage before Pass B) ====================
  if (I->is_last_stage) {
    W4A4BuildGuard draft_guard(false);
    I->drafter = try_load_companion_drafter(
        cfg->ptd_path, mc, I->layers, RuntimeContext::kMaxVerifyM,
        max_ctx, I->chunk_m,
        I->stream, &resident_bytes, err_buf, err_cap, I->li_begin, I->tp_size);
  }
  const bool multi_gpu_stage = (!I->is_first_stage || !I->is_last_stage);
  const bool want_rollback =
      I->has_stateful_layers && ((I->drafter && I->drafter->enabled()) ||
                                 (multi_gpu_stage && !find_companion_assistant_dir(cfg->ptd_path).empty()));

  // Allocate exact stateful verify rollback buffers (~4.7 MB for Qwen4) only when a drafter is active.
  if (want_rollback) {
    const size_t vm = static_cast<size_t>(RuntimeContext::kMaxVerifyM);
    for (int li = I->li_begin; li < I->li_end; ++li) {
      auto& L = I->layers[li];
      if (L.seq_mixer.kind == SequenceMixer::Kind::GatedDeltaNet) {
        auto& gdn = L.seq_mixer.gdn;
        const size_t qkv_d = size_t(2 * gdn.n_k_heads * gdn.dk + gdn.n_v_heads * gdn.dv);
        const size_t qkv_b = vm * qkv_d * sizeof(__nv_bfloat16);
        const size_t ab_b = vm * size_t(gdn.n_v_heads) * sizeof(__nv_bfloat16);
        if (gdn.in_proj_ab.w_bf16 != nullptr && !gdn.in_proj_ab.offloaded) {
          if (cudaMalloc(&gdn.verify_qkv, qkv_b) != cudaSuccess ||
              cudaMalloc(&gdn.verify_a, 2ULL * ab_b) != cudaSuccess) {
            set_err(err_buf, err_cap, "GDN: OOM allocating verify rollback buffers");
            return nullptr;
          }
          gdn.verify_b = gdn.verify_a + gdn.n_v_heads;
          gdn.verify_ab_interleaved = true;
        } else {
          if (cudaMalloc(&gdn.verify_qkv, qkv_b) != cudaSuccess ||
              cudaMalloc(&gdn.verify_a, ab_b) != cudaSuccess ||
              cudaMalloc(&gdn.verify_b, ab_b) != cudaSuccess) {
            set_err(err_buf, err_cap, "GDN: OOM allocating verify rollback buffers");
            return nullptr;
          }
          gdn.verify_ab_interleaved = false;
        }
        resident_bytes += qkv_b + 2ULL * ab_b;
      } else if (L.seq_mixer.attn.qsa.enabled) {
        auto& qsa = L.seq_mixer.attn.qsa;
        const size_t tail_b = size_t(qsa.compress_ratio) * size_t(qsa.head_dim) * sizeof(__nv_bfloat16);
        const size_t vk_b = vm * size_t(qsa.head_dim) * sizeof(__nv_bfloat16);
        if (cudaMalloc(&qsa.idx_k_tail_saved, tail_b) != cudaSuccess ||
            cudaMalloc(&qsa.verify_k_buf, vk_b) != cudaSuccess) {
          set_err(err_buf, err_cap, "QSA: OOM allocating verify rollback buffers");
          return nullptr;
        }
        resident_bytes += tail_b + vk_b;
      }
      if (L.ple.enabled) {
        const size_t vci_b = vm * size_t(L.ple.hc_count) * size_t(L.ple.H) * sizeof(__nv_bfloat16);
        if (cudaMalloc(&L.ple.verify_conv_in, vci_b) != cudaSuccess) {
          set_err(err_buf, err_cap, "PLE: OOM allocating verify rollback buffer");
          return nullptr;
        }
        resident_bytes += vci_b;
      }
    }
  }

  // ==================== PASS B: MoE expert slabs & dense MLPs ====================
  // Drop already-allocated Pass A items (extra_state_bytes, sdpa_scratch, 21 MiB marlin_scratch)
  // from Pass B reserve; add an explicit MoE LRU reserve only when MoE offloading is required.
  const uint64_t pass_b_base_reserve =
      exact_scratch_bytes + dense_stage_reserve + qwen4_scratch_bytes +
      32ULL * 1024 * 1024 + headroom_bytes;
  uint64_t pass_b_reserve = pass_b_base_reserve;
  if (mc.num_experts > 0) {
    uint64_t est_moe_layer = uint64_t(mc.num_experts) *
        (uint64_t(moe_ffn_est) * uint64_t(mc.hidden_size) * 3ULL / 2ULL +
         uint64_t(moe_ffn_est) * uint64_t(mc.hidden_size) * 3ULL / 16ULL);
    int stage_moe_layers = 0;
    for (int li = I->li_begin; li < I->li_end; ++li) {
      std::string mp = base_pfx + ".layers." + std::to_string(li) + ".mlp.gate.weight";
      if (archive.find(mp) != nullptr) ++stage_moe_layers;
    }
    size_t fb_free = 0, fb_total = 0;
    bool all_moe_fit = false;
    uint64_t est_total_moe = uint64_t(stage_moe_layers) * est_moe_layer;
    if (cudaMemGetInfo(&fb_free, &fb_total) == cudaSuccess) {
      all_moe_fit = (est_total_moe + pass_b_base_reserve <= fb_free);
    }
    const char* ep_env = std::getenv("SMIDDY_EXPERT_POOL");
    const bool ep_off = (ep_env && std::string(ep_env) == "0");
    const bool ep_force = (ep_env && std::string(ep_env) == "1");
    uint64_t avail_ram = 0;
    {
      std::ifstream mi("/proc/meminfo");
      std::string k;
      uint64_t v = 0;
      std::string unit;
      while (mi >> k >> v >> unit) {
        if (k == "MemAvailable:") {
          avail_ram = v * 1024ULL;
          break;
        }
      }
    }
    const bool can_fuse_shape = ((moe_ffn_est % 64) == 0) && ((mc.hidden_size % 64) == 0);
    const bool ram_ok = (avail_ram == 0 || avail_ram > est_total_moe + 4ULL * 1024 * 1024 * 1024);
    if (!ep_off && can_fuse_shape && stage_moe_layers >= 2 && ram_ok &&
        !all_moe_fit && (req_offload_layers == 0 || ep_force)) {
      I->expert_pool_mode = true;
    }
    bool need_moe_off = I->expert_pool_mode || (req_offload_layers > 0) || !all_moe_fit;
    if (need_moe_off && !I->expert_pool_mode) {
      uint64_t lru_res = (init_total >= 14ULL * 1024 * 1024 * 1024)
          ? (512ULL * 1024 * 1024)
          : (256ULL * 1024 * 1024);
      if (const char* le = std::getenv("SMIDDY_MOE_LRU_MB")) {
        long mb = std::atol(le);
        if (mb >= 0) lru_res = static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
      }
      pass_b_reserve += lru_res;
    }
  }
  for (int li = I->li_begin; li < I->li_end; ++li) {
    auto& L = I->layers[li];
    std::string p = base_pfx + ".layers." + std::to_string(li);
    bool force_mlp_offload = I->expert_pool_mode || (req_offload_layers > 0 && li >= offload_start_layer);

    if (mc.num_experts > 0 && archive.find(p + ".mlp.gate.weight") != nullptr) {
      int moe_ffn = (mc.moe_intermediate_size > 0) ? mc.moe_intermediate_size : mc.ffn_dim;
      auto& moe = L.ffn.moe.moe;
      if (is_tp2 && (mc.num_experts % 2) != 0) {
        set_err(err_buf, err_cap, "GenericEngine TP=2: num_experts must be even");
        return nullptr;
      }
      const int ep_lo = is_tp2 ? (tp_r * (mc.num_experts / 2)) : 0;
      const int ep_hi = is_tp2 ? ((tp_r + 1) * (mc.num_experts / 2)) : -1;
      if (!load_moe_block(
              archive, p, mc.num_experts, std::max(1, mc.num_experts_per_tok),
              mc.hidden_size, moe_ffn, is_tp2 ? false : force_mlp_offload, pass_b_reserve,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              &max_exp_packed_stride, &need_unfused_dma,
              I->stream, moe, err_buf, err_cap, ep_lo, ep_hi)) {
        return nullptr;
      }
      if (moe.fused_gate_up) ++fused_moe_gu_layers;
      if (moe.is_nvfp4 && (moe.fused_gate_up ? (moe.gu_s_base >= 0) : (moe.g_s_base >= 0 && moe.u_s_base >= 0))) ++s6b_moe_gu;
      if (moe.is_nvfp4 && moe.dn_s_base >= 0) ++s6b_moe_dn;
      if (moe.offloaded) ++offloaded_moe_layers;
      else ++resident_moe_layers;
    } else {
      auto& dm = L.ffn.dense;
      dm.enabled = true;
      if (is_tp2) {
        if ((mc.ffn_dim % 2) != 0) {
          set_err(err_buf, err_cap, "GenericEngine TP=2: ffn_dim must be even");
          return nullptr;
        }
        const int loc_ffn = mc.ffn_dim / 2;
        dm.ffn_dim_override = loc_ffn;
        WeightSlice s_gu{mc.ffn_dim, mc.hidden_size, {{tp_r * loc_ffn, loc_ffn}}, 0, 0, true};
        WeightSlice s_dn{mc.hidden_size, mc.ffn_dim, {}, tp_r * loc_ffn, loc_ffn, tp_r == 0};
        if (!load_linear_proj_sliced(
                archive, p + ".mlp.gate_proj", s_gu, false, pass_b_reserve,
                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                I->stream, dm.gate_proj, err_buf, err_cap) ||
            !load_linear_proj_sliced(
                archive, p + ".mlp.up_proj", s_gu, false, pass_b_reserve,
                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                I->stream, dm.up_proj, err_buf, err_cap) ||
            !load_linear_proj_sliced(
                archive, p + ".mlp.down_proj", s_dn, false, pass_b_reserve,
                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                I->stream, dm.down_proj, err_buf, err_cap)) {
          return nullptr;
        }
        if (dm.gate_proj.is_nvfp4 && dm.gate_proj.s_base >= 0) ++s6b_lin;
        if (dm.up_proj.is_nvfp4 && dm.up_proj.s_base >= 0) ++s6b_lin;
        if (dm.down_proj.is_nvfp4 && dm.down_proj.s_base >= 0) ++s6b_lin;
      } else {
        int fr = load_fused_linear_proj(
            archive,
            {p + ".mlp.gate_proj", p + ".mlp.up_proj"},
            {mc.ffn_dim, mc.ffn_dim}, mc.hidden_size,
            force_mlp_offload, true, pass_b_reserve,
            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
            I->stream, dm.gate_up_proj, err_buf, err_cap);
        if (fr < 0) return nullptr;
        if (fr == 1) {
          dm.has_fused_gate_up = true;
          ++fused_dense_gu_layers;
          if (dm.gate_up_proj.is_nvfp4 && dm.gate_up_proj.s_base >= 0) ++s6b_lin;
        } else {
          if (!load_linear_proj(
                  archive, p + ".mlp.gate_proj", mc.ffn_dim, mc.hidden_size, force_mlp_offload, pass_b_reserve,
                  &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                  I->stream, dm.gate_proj, err_buf, err_cap) ||
              !load_linear_proj(
                  archive, p + ".mlp.up_proj", mc.ffn_dim, mc.hidden_size, force_mlp_offload, pass_b_reserve,
                  &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                  I->stream, dm.up_proj, err_buf, err_cap)) {
            return nullptr;
          }
          if (dm.gate_proj.is_nvfp4 && dm.gate_proj.s_base >= 0) ++s6b_lin;
          if (dm.up_proj.is_nvfp4 && dm.up_proj.s_base >= 0) ++s6b_lin;
        }
        if (!load_linear_proj(
                archive, p + ".mlp.down_proj", mc.hidden_size, mc.ffn_dim, force_mlp_offload, pass_b_reserve,
                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                I->stream, dm.down_proj, err_buf, err_cap)) {
          return nullptr;
        }
        if (dm.down_proj.is_nvfp4 && dm.down_proj.s_base >= 0) ++s6b_lin;
      }
    }
  }

  // Reusable staging buffers for offloaded projections (slot 1 enables dense async DMA).
  if (max_stage_b > 0 && cudaMalloc(&I->d_lin_b[0], max_stage_b) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating NVFP4 offload staging buffer (b)");
    return nullptr;
  }
  if (max_stage_s > 0 && cudaMalloc(&I->d_lin_s[0], max_stage_s) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating NVFP4 offload staging buffer (s)");
    return nullptr;
  }
  I->d_stage_b = I->d_lin_b[0];
  I->d_stage_s = I->d_lin_s[0];
  if (max_stage_bf16 > 0 && cudaMalloc(&I->d_stage_bf16, max_stage_bf16) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating BF16 offload staging buffer");
    return nullptr;
  }
  bool all_attn_res = true;
  for (int li = I->li_begin; li < I->li_end; ++li) {
    if (I->layers[li].seq_mixer.has_offloaded_weights()) {
      all_attn_res = false;
      break;
    }
  }
  if (!all_attn_res) I->dense_async_dma = false;
  if (I->dense_async_dma && I->max_E == 0 && max_stage_b > 0 && max_stage_s > 0) {
    size_t free_dp = 0, total_dp = 0;
    if (cudaMemGetInfo(&free_dp, &total_dp) == cudaSuccess &&
        free_dp > max_stage_b + max_stage_s + headroom_bytes) {
      if (cudaMalloc(&I->d_lin_b[1], max_stage_b) == cudaSuccess &&
          cudaMalloc(&I->d_lin_s[1], max_stage_s) == cudaSuccess) {
        if (cudaStreamCreateWithFlags(&I->dma_stream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&I->dma_ready_ev[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&I->dma_ready_ev[1], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&I->dma_done_ev[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&I->dma_done_ev[1], cudaEventDisableTiming) == cudaSuccess) {
          cudaEventRecord(I->dma_done_ev[0], I->stream);
          cudaEventRecord(I->dma_done_ev[1], I->stream);
        } else {
          if (I->d_lin_b[1]) { cudaFree(I->d_lin_b[1]); I->d_lin_b[1] = nullptr; }
          if (I->d_lin_s[1]) { cudaFree(I->d_lin_s[1]); I->d_lin_s[1] = nullptr; }
          I->dense_async_dma = false;
        }
      } else {
        if (I->d_lin_b[1]) { cudaFree(I->d_lin_b[1]); I->d_lin_b[1] = nullptr; }
        if (I->d_lin_s[1]) { cudaFree(I->d_lin_s[1]); I->d_lin_s[1] = nullptr; }
        cudaGetLastError();
        I->dense_async_dma = false;
      }
    } else {
      I->dense_async_dma = false;
    }
  } else if (I->max_E > 0 || max_stage_b == 0) {
    I->dense_async_dma = false;
  }

  const size_t cm = static_cast<size_t>(I->chunk_m);
  const size_t tk_sz = static_cast<size_t>(std::max(1, I->max_top_k));
  const bool has_drafter = (I->drafter && I->drafter->enabled());
  const bool need_verify_pos = has_drafter || multi_gpu_stage;
  auto alloc_b = [&](__nv_bfloat16*& p, size_t elems) -> bool {
    return cudaMalloc(&p, elems * sizeof(__nv_bfloat16)) == cudaSuccess;
  };
  const bool need_qkv_buf = (fused_qkv_layers > 0 || fused_kv_layers > 0);
  const size_t qkv_buf_cols =
      (fused_qkv_layers > 0) ? static_cast<size_t>(I->max_q_dim + 2 * I->max_kv_dim)
                             : static_cast<size_t>(2 * I->max_kv_dim);
  bool need_up_buf = false;
  for (int li = I->li_begin; li < I->li_end && !need_up_buf; ++li) {
    const auto& ffn = I->layers[li].ffn;
    if (ffn.dense.enabled && !ffn.dense.has_fused_gate_up) need_up_buf = true;
    if (ffn.shared_expert.enabled && !ffn.shared_expert.has_fused_gate_up) need_up_buf = true;
    if (ffn.moe.enabled() && !ffn.moe.moe.fused_gate_up) need_up_buf = true;
  }
  if (!alloc_b(I->x, cm * mc.hidden_size) ||
      !alloc_b(I->h, cm * mc.hidden_size) ||
      (need_qkv_buf && !alloc_b(I->qkv_buf, cm * qkv_buf_cols)) ||
      !alloc_b(I->q_buf, cm * I->max_q_dim) ||
      !alloc_b(I->q_rope, cm * I->max_q_dim) ||
      !alloc_b(I->k_buf, cm * I->max_kv_dim) ||
      !alloc_b(I->v_buf, cm * I->max_kv_dim) ||
      !alloc_b(I->attn_out, cm * I->max_q_dim) ||
      !alloc_b(I->o_out, cm * mc.hidden_size) ||
      !alloc_b(I->gate_buf, std::max<size_t>(std::max<size_t>(cm * 2 * I->max_ffn, tk_sz * 2 * I->max_ffn), static_cast<size_t>(moe_gu_elems))) ||
      (need_up_buf && !alloc_b(I->up_buf, std::max<size_t>(std::max<size_t>(cm * I->max_ffn, tk_sz * I->max_ffn), static_cast<size_t>(moe_mid_elems)))) ||
      !alloc_b(I->mid_buf, std::max<size_t>(std::max<size_t>(cm * I->max_ffn, tk_sz * I->max_ffn), static_cast<size_t>(moe_mid_elems))) ||
      !alloc_b(I->mlp_out, cm * mc.hidden_size) ||
      (I->expert_pool_mode && [&]() {
        if (cudaMalloc(&I->mlp_out_f64, cm * mc.hidden_size * sizeof(double)) != cudaSuccess) {
          cudaGetLastError();
          I->mlp_out_f64 = nullptr;
          if (cudaMalloc(&I->mlp_out_f32, cm * mc.hidden_size * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            I->mlp_out_f32 = nullptr;
          }
        }
        return false;
      }()) ||
      !alloc_b(I->logits_bf16, mc.vocab_size) ||
      (has_drafter && !alloc_b(I->logits_bf16_batch, static_cast<size_t>(RuntimeContext::kMaxVerifyM) * mc.vocab_size)) ||
      cudaMalloc(&I->logits_f32, size_t(mc.vocab_size) * 4) != cudaSuccess ||
      cudaMalloc(&I->d_toks, (cm + 1) * 4) != cudaSuccess ||
      cudaMalloc(&I->d_argmax, 4) != cudaSuccess ||
      (has_drafter && cudaMalloc(&I->d_argmax_batch, RuntimeContext::kMaxVerifyM * 4) != cudaSuccess) ||
      (I->is_last_stage && [&]() {
        I->seen_bits_words = (static_cast<size_t>(mc.vocab_size) + 31ULL) / 32ULL;
        const size_t top64_n = static_cast<size_t>(RuntimeContext::kMaxVerifyM) * 64ULL;
        return cudaMalloc(&I->d_sample_top64_vals, top64_n * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&I->d_sample_top64_ids, top64_n * sizeof(int32_t)) == cudaSuccess &&
               cudaMallocHost(&I->h_sample_top64_vals_pin, top64_n * sizeof(float)) == cudaSuccess &&
               cudaMallocHost(&I->h_sample_top64_ids_pin, top64_n * sizeof(int32_t)) == cudaSuccess &&
               cudaMalloc(&I->d_rep_bits, I->seen_bits_words * sizeof(uint32_t)) == cudaSuccess &&
               cudaMalloc(&I->d_pres_bits, I->seen_bits_words * sizeof(uint32_t)) == cudaSuccess;
      }() == false) ||
      (need_verify_pos && cudaMalloc(&I->d_verify_pos, sizeof(int32_t)) != cudaSuccess) ||
      (need_verify_pos && cudaMallocHost(&I->h_verify_pos_pin, sizeof(int32_t)) != cudaSuccess) ||
      (has_drafter && I->has_stateful_layers &&
       (cudaStreamCreateWithFlags(&I->aux_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&I->commit_start_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&I->commit_done_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc(&I->d_commit_pos, sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&I->h_commit_pos_pin, sizeof(int32_t)) != cudaSuccess)) ||
      cudaMallocHost(&I->h_decode_meta_pin, 2 * sizeof(int32_t)) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating scratch buffers");
    return nullptr;
  }
  bool q4_ok = true;
  if (mixer_scratch_bytes > 0) {
    q4_ok = (cudaMalloc(&I->mixer_scratch, static_cast<size_t>(mixer_scratch_bytes)) == cudaSuccess);
    if (q4_ok) {
      auto bump_bf16 = [](uint8_t* base, size_t& off, size_t elems) {
        auto* p = reinterpret_cast<__nv_bfloat16*>(base + off);
        off += align256(elems * sizeof(__nv_bfloat16));
        return p;
      };
      if (has_attn_og) {
        size_t off = 0;
        I->q_gate_buf = bump_bf16(I->mixer_scratch, off, cm * 2ULL * I->max_q_dim);
        I->q_gate_out = bump_bf16(I->mixer_scratch, off, cm * I->max_q_dim);
      }
      if (has_gdn) {
        size_t off = 0;
        I->gdn_qkv_buf = bump_bf16(I->mixer_scratch, off, cm * max_gdn_qkv);
        I->gdn_conv_out = bump_bf16(I->mixer_scratch, off, cm * max_gdn_qkv);
        I->gdn_z_buf = bump_bf16(I->mixer_scratch, off, cm * max_gdn_val);
        I->gdn_y_buf = bump_bf16(I->mixer_scratch, off, cm * max_gdn_val);
        I->gdn_a_buf = bump_bf16(I->mixer_scratch, off, cm * max_gdn_nv);
        I->gdn_b_buf = bump_bf16(I->mixer_scratch, off, cm * max_gdn_nv);
        I->gdn_ab_buf = bump_bf16(I->mixer_scratch, off, cm * 2ULL * max_gdn_nv);
      }
      if (has_ple) {
        size_t off = 0;
        size_t hcH = size_t(mc.hc_count) * mc.hidden_size;
        I->ple_k_buf = bump_bf16(I->mixer_scratch, off, cm * hcH);
        I->ple_q_buf = bump_bf16(I->mixer_scratch, off, cm * hcH);
        I->ple_gv_buf = bump_bf16(I->mixer_scratch, off, cm * hcH);
        I->ple_v_buf = bump_bf16(I->mixer_scratch, off, cm * mc.hidden_size);
      }
    }
  }
  if (has_gdn && gdn_chunk_bytes > 0) {
    q4_ok = q4_ok && (cudaMalloc(&I->gdn_chunk_scratch, static_cast<size_t>(gdn_chunk_bytes)) == cudaSuccess);
  }
  if (I->hc_active) {
    size_t hcH = size_t(mc.hc_count) * mc.hidden_size;
    bool all_hc_fused_up =
        (mc.hc_count == 4) && ((mc.hidden_size % 64) == 0) && (mc.hidden_size <= 4096) &&
        ((mc.hc_lowrank % 64) == 0) && (mc.hc_lowrank > 0) && (mc.hc_lowrank <= 512);
    auto check_hc = [](const GatedResidual& gr) {
      return !gr.enabled || (gr.mix_up.is_nvfp4 && !gr.mix_up.offloaded && gr.mix_up.bias == nullptr);
    };
    if (all_hc_fused_up) {
      if (I->is_last_stage && !check_hc(I->final_hc)) all_hc_fused_up = false;
      for (int li = I->li_begin; li < I->li_end && all_hc_fused_up; ++li) {
        if (!check_hc(I->layers[li].attn_hc) || !check_hc(I->layers[li].mlp_hc)) {
          all_hc_fused_up = false;
        }
      }
    }
    q4_ok = q4_ok && alloc_b(I->x_hc, cm * hcH) && alloc_b(I->hc_norm_buf, cm * hcH) &&
            (cudaMalloc(&I->hc_inv_rms, cm * static_cast<size_t>(mc.hc_count) * sizeof(float)) == cudaSuccess) &&
            alloc_b(I->hc_down_buf, cm * std::max(1, mc.hc_lowrank)) &&
            (all_hc_fused_up || alloc_b(I->hc_up_buf, cm * hcH)) &&
            alloc_b(I->hc_inj_buf, cm * mc.hc_count);
    if (q4_ok) resident_bytes += cm * static_cast<size_t>(mc.hc_count) * sizeof(float);
  }
  if (has_ple) {
    size_t pdim = size_t(mc.ple_embed_dim > 0 ? mc.ple_embed_dim : mc.hidden_size);
    q4_ok = q4_ok && alloc_b(I->ple_emb_buf, cm * pdim);
  }
  if (has_shared_exp) {
    size_t s_ffn_cap = static_cast<size_t>(std::max(1, std::min(I->max_ffn, 4096)));
    I->shared_gate_tmp_elems = static_cast<size_t>(RuntimeContext::kMaxVerifyM) * 2ULL * s_ffn_cap;
    I->shared_mid_tmp_elems = static_cast<size_t>(RuntimeContext::kMaxVerifyM) * s_ffn_cap;
    q4_ok = q4_ok && alloc_b(I->shared_mlp_out, cm * mc.hidden_size) &&
            alloc_b(I->shared_gate_buf, cm) &&
            alloc_b(I->shared_gate_tmp, I->shared_gate_tmp_elems) &&
            alloc_b(I->shared_mid_tmp, I->shared_mid_tmp_elems);
    if (q4_ok && !I->aux_stream) {
      q4_ok = (cudaStreamCreateWithFlags(&I->aux_stream, cudaStreamNonBlocking) == cudaSuccess);
    }
    if (q4_ok && !I->router_done_ev) {
      q4_ok = (cudaEventCreateWithFlags(&I->router_done_ev, cudaEventDisableTiming) == cudaSuccess);
    }
    if (q4_ok && !I->shared_done_ev) {
      q4_ok = (cudaEventCreateWithFlags(&I->shared_done_ev, cudaEventDisableTiming) == cudaSuccess);
    }
  }
  if (has_qsa) {
    I->qsa_budget = mc.indexer_budget;
    q4_ok = q4_ok && alloc_b(I->qsa_qk_buf, cm * (max_qsa_q + max_qsa_k)) &&
            alloc_b(I->qsa_q_buf, cm * max_qsa_q) &&
            alloc_b(I->qsa_k_buf, cm * max_qsa_k) &&
            cudaMalloc(&I->qsa_scores_buf, size_t(I->qsa_batch) * max_qsa_groups * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&I->qsa_sel_groups, cm * max_qsa_gb * sizeof(int32_t)) == cudaSuccess;
  }
  if (I->use_w4a4) {
    size_t max_k = static_cast<size_t>(std::max({
        mc.hidden_size,
        mc.hc_count * mc.hidden_size,
        I->max_ffn,
        I->max_q_dim,
        max_gdn_val,
        std::max(1, mc.hc_lowrank),
    }));
    max_k = (max_k + 63ULL) & ~63ULL;
    I->w4a4_a_cap_elems = cm * max_k;
    if (cudaMalloc(&I->w4a4_a_fp4, I->w4a4_a_cap_elems / 2ULL) != cudaSuccess ||
        cudaMalloc(&I->w4a4_a_sc, I->w4a4_a_cap_elems / 16ULL) != cudaSuccess) {
      set_err(err_buf, err_cap, "GenericEngine: OOM allocating W4A4 activation scratch");
      return nullptr;
    }
    if (I->max_E > 0) {
      size_t mid_cap = std::max<size_t>(static_cast<size_t>(moe_mid_elems), cm * static_cast<size_t>(I->max_ffn));
      I->w4a4_mid_cap_elems = (mid_cap + 63ULL) & ~63ULL;
      if (cudaMalloc(&I->w4a4_mid_fp4, I->w4a4_mid_cap_elems / 2ULL) != cudaSuccess ||
          cudaMalloc(&I->w4a4_mid_sc, I->w4a4_mid_cap_elems / 16ULL) != cudaSuccess) {
        set_err(err_buf, err_cap, "GenericEngine: OOM allocating W4A4 MoE mid activation scratch");
        return nullptr;
      }
    }
  }
  if (I->use_w4a8) {
    size_t max_k = static_cast<size_t>(std::max({
        mc.hidden_size,
        mc.hc_count * mc.hidden_size,
        I->max_ffn,
        I->max_q_dim,
        max_gdn_val,
        std::max(1, mc.hc_lowrank),
    }));
    max_k = (max_k + 63ULL) & ~63ULL;
    I->w4a8_a_cap_elems = cm * max_k;
    if (cudaMalloc(&I->w4a8_a_fp8, I->w4a8_a_cap_elems) != cudaSuccess ||
        cudaMalloc(&I->w4a8_a_sc, cm * sizeof(float)) != cudaSuccess) {
      set_err(err_buf, err_cap, "GenericEngine: OOM allocating W4A8 activation scratch");
      return nullptr;
    }
    if (I->max_E > 0) {
      size_t moe_rows = std::max<size_t>(
          static_cast<size_t>(I->moe_max_sub_rows),
          std::max<size_t>(cm, static_cast<size_t>(RuntimeContext::kMoeGroupedSubM) * static_cast<size_t>(I->max_top_k)));
      size_t mid_cap = std::max<size_t>(
          static_cast<size_t>(moe_mid_elems),
          cm * static_cast<size_t>(I->max_ffn));
      I->w4a8_mid_cap_elems = (mid_cap + 63ULL) & ~63ULL;
      I->w4a8_mid_sc_cap = moe_rows;
      if (cudaMalloc(&I->w4a8_mid_fp8, I->w4a8_mid_cap_elems) != cudaSuccess ||
          cudaMalloc(&I->w4a8_mid_sc, I->w4a8_mid_sc_cap * sizeof(float)) != cudaSuccess) {
        set_err(err_buf, err_cap, "GenericEngine: OOM allocating W4A8 MoE mid activation scratch");
        return nullptr;
      }
    }
  }
  if (!q4_ok) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating Qwen4 scratch buffers");
    return nullptr;
  }
  if (I->max_E > 0) {
    size_t n_assign = cm * static_cast<size_t>(I->max_top_k);
    size_t n_slices = (cm + RuntimeContext::kMoeGroupedSubM - 1) / RuntimeContext::kMoeGroupedSubM;
    I->moe_tile_meta_cap = static_cast<int>(n_assign + (n_slices + 2) * static_cast<size_t>(I->max_E));
    size_t tile_meta_bytes = static_cast<size_t>(I->moe_tile_meta_cap) * 3ULL * sizeof(int32_t);
    I->moe_batch_meta_cap = RuntimeContext::kMaxVerifyM * I->max_top_k;
    size_t meta_bytes = static_cast<size_t>(I->moe_batch_meta_cap) * 4ULL * sizeof(int32_t);
    if (!alloc_b(I->router_logits_bf16, cm * I->max_E) ||
        cudaMalloc(&I->d_topk_ids, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_topk_weights, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_exp_row_ids, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_exp_slot_ids, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_exp_weights, n_assign * 4) != cudaSuccess ||
        cudaHostAlloc(&I->h_topk_ids_pin, n_assign * 4, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc(&I->h_topk_weights_pin, n_assign * 4, cudaHostAllocMapped) != cudaSuccess ||
        cudaMallocHost(&I->h_exp_row_ids_pin, n_assign * 4) != cudaSuccess ||
        cudaMallocHost(&I->h_exp_slot_ids_pin, n_assign * 4) != cudaSuccess ||
        cudaMallocHost(&I->h_exp_weights_pin, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_red_meta, n_assign * 6 * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&I->h_red_meta_pin, n_assign * 6 * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&I->d_moe_tile_meta, tile_meta_bytes) != cudaSuccess ||
        cudaMallocHost(&I->h_moe_tile_meta_pin, tile_meta_bytes) != cudaSuccess ||
        cudaMalloc(&I->d_moe_tile_exp_ids, static_cast<size_t>(I->moe_tile_meta_cap) * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&I->h_moe_tile_exp_ids_pin, static_cast<size_t>(I->moe_tile_meta_cap) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&I->d_moe_n_tiles, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&I->d_moe_batch_meta, meta_bytes) != cudaSuccess ||
        cudaMallocHost(&I->h_moe_batch_meta_pin, meta_bytes) != cudaSuccess ||
        cudaMalloc(&I->d_wp_exp_cnt, static_cast<size_t>(I->max_E) * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&I->h_wp_exp_cnt_pin, static_cast<size_t>(I->max_E) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&I->d_wp_exp_off, static_cast<size_t>(I->max_E) * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&I->h_wp_exp_off_pin, static_cast<size_t>(I->max_E) * sizeof(int32_t)) != cudaSuccess ||
        [&]() {
          void* pid = nullptr;
          void* pw = nullptr;
          if (cudaHostGetDevicePointer(&pid, I->h_topk_ids_pin, 0) == cudaSuccess &&
              cudaHostGetDevicePointer(&pw, I->h_topk_weights_pin, 0) == cudaSuccess) {
            I->d_topk_ids_host = static_cast<int32_t*>(pid);
            I->d_topk_weights_host = static_cast<float*>(pw);
          } else {
            I->d_topk_ids_host = nullptr;
            I->d_topk_weights_host = nullptr;
            cudaGetLastError();
          }
          cuda::init_generic_smalln_scratch(I->device_id, I->stream);
          const size_t max_va = std::max<size_t>(128ULL, static_cast<size_t>(I->max_top_k) * RuntimeContext::kMaxVerifyM);
          I->verify_pack_ints = max_va * 6ULL;
          bool ok_vp = cudaHostAlloc(
              &I->h_verify_pack_pin,
              static_cast<size_t>(RuntimeContext::kVerifyPackSlots) * I->verify_pack_ints * sizeof(int32_t),
              cudaHostAllocMapped) == cudaSuccess &&
              cudaMalloc(&I->d_verify_pack, I->verify_pack_ints * sizeof(int32_t)) == cudaSuccess;
          if (ok_vp) {
            void* pvp = nullptr;
            if (cudaHostGetDevicePointer(&pvp, I->h_verify_pack_pin, 0) == cudaSuccess) {
              I->d_verify_pack_host = static_cast<int32_t*>(pvp);
            } else {
              I->d_verify_pack_host = nullptr;
              cudaGetLastError();
            }
          }
          return ok_vp;
        }() == false ||
        !alloc_b(I->exp_in_buf, cm * mc.hidden_size) ||
        !alloc_b(I->exp_out_buf, std::max<size_t>(std::max<size_t>(cm * mc.hidden_size, tk_sz * mc.hidden_size), static_cast<size_t>(moe_out_elems)))) {
      set_err(err_buf, err_cap, "GenericEngine: OOM allocating MoE scratch buffers");
      return nullptr;
    }
    if (max_exp_packed_stride > 0 || (need_unfused_dma && max_stage_b > 0 && max_stage_s > 0)) {
      if (cudaStreamCreateWithFlags(&I->dma_stream, cudaStreamNonBlocking) != cudaSuccess ||
          cudaEventCreateWithFlags(&I->dma_ready_ev[0], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&I->dma_ready_ev[1], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&I->dma_done_ev[0], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&I->dma_done_ev[1], cudaEventDisableTiming) != cudaSuccess) {
        set_err(err_buf, err_cap, "GenericEngine: failed creating MoE async DMA stream/events");
        return nullptr;
      }
      for (int s = 0; s < 2; ++s) {
        if (max_exp_packed_stride > 0 &&
            cudaMalloc(&I->d_exp_packed[s], max_exp_packed_stride) != cudaSuccess) {
          set_err(err_buf, err_cap, "GenericEngine: OOM allocating packed double-buffered MoE DMA staging");
          return nullptr;
        }
        if (need_unfused_dma) {
          for (int k = 0; k < 3; ++k) {
            if (cudaMalloc(&I->d_exp_b[s][k], max_stage_b) != cudaSuccess ||
                cudaMalloc(&I->d_exp_s[s][k], max_stage_s) != cudaSuccess) {
              set_err(err_buf, err_cap, "GenericEngine: OOM allocating double-buffered MoE DMA staging");
              return nullptr;
            }
          }
        }
        cudaEventRecord(I->dma_done_ev[s], I->stream);
      }
    }
  }

  // Compute CUDA graph coverage boundary (first layer with any offload or non-NVFP4 MoE).
  I->first_offload_layer = I->li_end;
  for (int li = I->li_begin; li < I->li_end; ++li) {
    const auto& L = I->layers[li];
    if (L.seq_mixer.has_offloaded_weights() || L.ffn.has_offloaded_weights() || L.ffn.has_sync_moe()) {
      I->first_offload_layer = li;
      break;
    }
  }
  if (I->first_offload_layer == I->li_end && (!I->is_last_stage || !I->lm_head_proj.offloaded)) {
    I->use_full_decode_graph = true;
  } else if (I->first_offload_layer - I->li_begin >= 4) {
    I->use_prefix_decode_graph = true;
  }
  if (multi_gpu_stage) {
    if (cudaEventCreateWithFlags(&I->pp_done_ev, cudaEventDisableTiming) != cudaSuccess) {
      set_err(err_buf, err_cap, "GenericEngine: failed creating PP event");
      return nullptr;
    }
    if (I->is_last_stage && I->drafter && I->drafter->needs_layer_taps()) {
      if (cudaMalloc(&I->tap_recv_buf, cm * size_t(mc.hidden_size) * sizeof(__nv_bfloat16)) != cudaSuccess) {
        set_err(err_buf, err_cap, "GenericEngine: OOM allocating PP tap recv buffer");
        return nullptr;
      }
    }
  }

  I->use_verify_graph =
      !(std::getenv("SMIDDY_NO_VERIFY_GRAPH") && std::string(std::getenv("SMIDDY_NO_VERIFY_GRAPH")) == "1");
  I->use_layer_pre_moe_graph =
      I->use_verify_graph && I->expert_pool_mode &&
      !(std::getenv("SMIDDY_NO_LAYER_GRAPH") && std::string(std::getenv("SMIDDY_NO_LAYER_GRAPH")) == "1");
  // Optional Hot-Expert LRU GPU cache for offloaded fused NVFP4 MoE layers.
  if (offloaded_moe_layers > 0 && max_exp_packed_stride > 0 && I->dma_stream != nullptr) {
    size_t free_now = 0, total_now = 0;
    if (cudaMemGetInfo(&free_now, &total_now) == cudaSuccess) {
      uint64_t guard = headroom_bytes + 32ULL * 1024 * 1024;
      uint64_t cache_budget = (free_now > guard) ? (static_cast<uint64_t>(free_now) - guard) : 0ULL;
      size_t total_off_exp = static_cast<size_t>(offloaded_moe_layers) * static_cast<size_t>(I->max_E);
      size_t slots = std::min<size_t>(cache_budget / max_exp_packed_stride, total_off_exp);
      if (slots >= 16 && slots >= static_cast<size_t>(I->max_top_k)) {
        size_t cache_bytes = slots * static_cast<size_t>(max_exp_packed_stride);
        if (cudaMalloc(&I->d_exp_cache, cache_bytes) == cudaSuccess &&
            cudaEventCreateWithFlags(&I->cache_evict_ev, cudaEventDisableTiming) == cudaSuccess &&
            (I->router_done_ev != nullptr || cudaEventCreateWithFlags(&I->router_done_ev, cudaEventDisableTiming) == cudaSuccess) &&
            (I->shared_done_ev != nullptr || cudaEventCreateWithFlags(&I->shared_done_ev, cudaEventDisableTiming) == cudaSuccess)) {
          const int ev_count = I->max_top_k * (has_drafter ? RuntimeContext::kMaxVerifyM : 1);
          I->exp_dma_ev.assign(ev_count, nullptr);
          bool ev_ok = true;
          for (int k = 0; k < ev_count; ++k) {
            if (cudaEventCreateWithFlags(&I->exp_dma_ev[k], cudaEventDisableTiming) != cudaSuccess) {
              ev_ok = false;
              break;
            }
          }
          if (ev_ok) {
            I->exp_cache_stride = static_cast<size_t>(max_exp_packed_stride);
            I->exp_cache_slots = static_cast<int>(slots);
            int slab_slots = 0;
            if (I->expert_pool_mode && slots >= 256) {
              int est_cold_per_layer = std::max(
                  1, I->max_E - static_cast<int>(slots / std::max(1, offloaded_moe_layers)));
              int max_slab_b = std::min<int>(I->max_E, static_cast<int>(slots / 10));
              int min_slab_b = std::min<int>(32, max_slab_b);
              int slab_b = std::clamp(est_cold_per_layer + 4, min_slab_b, max_slab_b);
              if (const char* sb_env = std::getenv("SMIDDY_MOE_SLAB_B")) {
                int v = std::atoi(sb_env);
                if (v > 0) slab_b = std::clamp(v, 1, std::min<int>(I->max_E, static_cast<int>(slots / 4)));
              }
              slab_slots = 2 * slab_b;
              if (slab_slots < 2 || slab_slots >= static_cast<int>(slots)) slab_slots = 0;
            }
            I->prefill_slab_slots = slab_slots;
            I->prefill_pf_eid_to_pos.assign(I->max_E, -1);
            const int lru_cap = static_cast<int>(slots) - slab_slots;
            I->exp_to_slot.assign(static_cast<size_t>(mc.num_layers) * I->max_E, -1);
            I->slot_layer.assign(slots, -1);
            I->slot_exp.assign(slots, -1);
            I->slot_last_use.assign(slots, 0);
            I->lru_use_slot.assign(I->max_top_k, -1);
            I->lru_need_dma.assign(I->max_top_k, 0);
            I->lru_slot_pin.assign(slots, 0);
            I->lru_init(lru_cap);
            const bool do_warm = I->expert_pool_mode &&
                !(std::getenv("SMIDDY_EXPERT_POOL_WARM") && std::string(std::getenv("SMIDDY_EXPERT_POOL_WARM")) == "0");
            if (do_warm && lru_cap > 0) {
              int ws = 0;
              for (int e = 0; e < I->max_E && ws < lru_cap; ++e) {
                for (int li = I->li_begin; li < I->li_end && ws < lru_cap; ++li) {
                  const auto& moe = I->layers[li].ffn.moe.moe;
                  if (!moe.enabled || !moe.offloaded || !moe.fused_gate_up || !moe.h_exp_packed) continue;
                  if (e >= moe.E) continue;
                  uint8_t* dst = I->d_exp_cache + static_cast<size_t>(ws) * I->exp_cache_stride;
                  cudaMemcpyAsync(
                      dst,
                      moe.h_exp_packed + static_cast<size_t>(e) * moe.exp_packed_stride,
                      moe.exp_packed_stride,
                      cudaMemcpyHostToDevice,
                      I->stream);
                  I->exp_to_slot[static_cast<size_t>(li) * moe.E + e] = ws;
                  I->slot_layer[ws] = li;
                  I->slot_exp[ws] = e;
                  I->slot_last_use[ws] = ++I->lru_clock;
                  ++ws;
                }
              }
            }
            const char* gmg_env = std::getenv("SMIDDY_GPU_MOE_GRAPH");
            const bool gmg_force_on = (gmg_env && std::string(gmg_env) == "1");
            const bool gmg_force_off = (gmg_env && std::string(gmg_env) == "0");
            const bool gmg_auto_ok =
                (total_off_exp > 0) &&
                (static_cast<double>(I->lru_cap) >= 0.99 * static_cast<double>(total_off_exp));
            bool gpu_moe_ok =
                !multi_gpu_stage &&
                I->use_verify_graph && I->expert_pool_mode &&
                I->lru_cap >= 16 && I->d_exp_cache != nullptr &&
                I->max_top_k > 0 && I->max_top_k * RuntimeContext::kMaxVerifyM <= 128 &&
                I->moe_tile_meta_cap >= I->max_top_k * RuntimeContext::kMaxVerifyM &&
                !I->lm_head_proj.offloaded &&
                offloaded_moe_layers > 0 &&
                !gmg_force_off && (gmg_force_on || gmg_auto_ok);
            for (int li = I->li_begin; li < I->li_end && gpu_moe_ok; ++li) {
              const auto& L = I->layers[li];
              if (L.seq_mixer.has_offloaded_dense_weights() ||
                  L.ffn.has_offloaded_dense_weights() ||
                  L.ffn.has_sync_moe() ||
                  L.ple.key_proj.offloaded || L.ple.value_proj.offloaded) {
                gpu_moe_ok = false;
                break;
              }
              if (L.ffn.moe.enabled() && L.ffn.moe.moe.offloaded) {
                const auto& m = L.ffn.moe.moe;
                if (!m.is_nvfp4 || !m.fused_gate_up || m.d_exp_packed_host == nullptr ||
                    m.h_exp_packed == nullptr || (m.H % 64) != 0 || (m.moe_ffn % 64) != 0) {
                  gpu_moe_ok = false;
                  break;
                }
              }
            }
            if (gpu_moe_ok) {
              const size_t e2s_bytes = I->exp_to_slot.size() * sizeof(int32_t);
              if (cudaMalloc(&I->d_exp_to_slot, e2s_bytes) == cudaSuccess &&
                  cudaMallocHost(&I->h_exp_to_slot_pin, e2s_bytes) == cudaSuccess &&
                  (I->d_moe_n_tiles != nullptr || cudaMalloc(&I->d_moe_n_tiles, sizeof(int32_t)) == cudaSuccess) &&
                  cudaMalloc(&I->d_miss_log, static_cast<size_t>(RuntimeContext::kMissLogCap) * sizeof(int32_t)) == cudaSuccess &&
                  cudaMalloc(&I->d_miss_log_cnt, sizeof(int32_t)) == cudaSuccess &&
                  cudaMallocHost(&I->h_miss_log_pin, static_cast<size_t>(RuntimeContext::kMissLogCap) * sizeof(int32_t)) == cudaSuccess &&
                  cudaMallocHost(&I->h_miss_log_cnt_pin, sizeof(int32_t)) == cudaSuccess &&
                  cudaEventCreateWithFlags(&I->lru_promote_ev, cudaEventDisableTiming) == cudaSuccess) {
                std::memcpy(I->h_exp_to_slot_pin, I->exp_to_slot.data(), e2s_bytes);
                if (cudaMemcpyAsync(I->d_exp_to_slot, I->h_exp_to_slot_pin, e2s_bytes,
                                    cudaMemcpyHostToDevice, I->stream) == cudaSuccess) {
                  I->d_exp_to_slot_dirty = false;
                  I->use_gpu_moe_graph = true;
                }
              }
              if (!I->use_gpu_moe_graph) {
                cudaGetLastError();
                if (I->d_exp_to_slot) { cudaFree(I->d_exp_to_slot); I->d_exp_to_slot = nullptr; }
                if (I->h_exp_to_slot_pin) { cudaFreeHost(I->h_exp_to_slot_pin); I->h_exp_to_slot_pin = nullptr; }
                if (I->d_moe_n_tiles) { cudaFree(I->d_moe_n_tiles); I->d_moe_n_tiles = nullptr; }
                if (I->d_miss_log) { cudaFree(I->d_miss_log); I->d_miss_log = nullptr; }
                if (I->d_miss_log_cnt) { cudaFree(I->d_miss_log_cnt); I->d_miss_log_cnt = nullptr; }
                if (I->h_miss_log_pin) { cudaFreeHost(I->h_miss_log_pin); I->h_miss_log_pin = nullptr; }
                if (I->h_miss_log_cnt_pin) { cudaFreeHost(I->h_miss_log_cnt_pin); I->h_miss_log_cnt_pin = nullptr; }
                if (I->lru_promote_ev) { cudaEventDestroy(I->lru_promote_ev); I->lru_promote_ev = nullptr; }
              }
            }
          } else {
            cudaFree(I->d_exp_cache);
            I->d_exp_cache = nullptr;
            cudaEventDestroy(I->cache_evict_ev);
            I->cache_evict_ev = nullptr;
            for (auto ev : I->exp_dma_ev) { if (ev) cudaEventDestroy(ev); }
            I->exp_dma_ev.clear();
          }
        } else {
          if (I->d_exp_cache) { cudaFree(I->d_exp_cache); I->d_exp_cache = nullptr; }
          if (I->cache_evict_ev) { cudaEventDestroy(I->cache_evict_ev); I->cache_evict_ev = nullptr; }
          cudaGetLastError();
        }
      }
    }
  }

  {
    const char* moe_cpu_env = std::getenv("SMIDDY_CPU_OFFLOAD_MOE");
    if (moe_cpu_env && std::string(moe_cpu_env) == "1") {
      I->cpu_offload_moe = true;
    } else if (moe_cpu_env && std::string(moe_cpu_env) == "0") {
      I->cpu_offload_moe = false;
    } else {
      I->cpu_offload_moe = I->cpu_offload_gemv && (I->lru_cap < I->max_top_k);
    }
  }
  bool has_offloaded_dense = I->lm_head_proj.offloaded;
  for (int li = I->li_begin; li < I->li_end && !has_offloaded_dense; ++li) {
    if (I->layers[li].seq_mixer.has_offloaded_dense_weights() ||
        I->layers[li].ffn.has_offloaded_dense_weights()) {
      has_offloaded_dense = true;
    }
  }
  if ((I->cpu_offload_gemv && has_offloaded_dense) ||
      (I->cpu_offload_moe && offloaded_moe_layers > 0)) {
    const size_t cpu_m = has_drafter ? static_cast<size_t>(RuntimeContext::kMaxVerifyM) : 1ULL;
    size_t max_cpu_vec = cpu_m * std::max<size_t>(
        static_cast<size_t>(mc.hidden_size),
        std::max<size_t>(2ULL * static_cast<size_t>(I->max_ffn),
                         static_cast<size_t>(I->max_q_dim + 2 * I->max_kv_dim)));
    size_t max_cpu_mid = std::max<size_t>(
        cpu_m * static_cast<size_t>(I->max_ffn),
        static_cast<size_t>(std::max(1, I->max_top_k)) * static_cast<size_t>(I->max_ffn));
    if (cudaMallocHost(&I->h_cpu_in, max_cpu_vec * sizeof(uint16_t)) != cudaSuccess ||
        cudaMallocHost(&I->h_cpu_out, max_cpu_vec * sizeof(uint16_t)) != cudaSuccess) {
      set_err(err_buf, err_cap, "GenericEngine: OOM allocating pinned CPU offload bounce buffers");
      return nullptr;
    }
    I->cpu_x_f32.assign(max_cpu_vec, 0.0f);
    I->cpu_y_f32.assign(max_cpu_vec, 0.0f);
    I->cpu_mid_f32.assign(max_cpu_mid, 0.0f);
    I->cpu_pool = std::make_unique<cpu::CpuThreadPool>(cpu::default_cpu_threads());
  }

  if (const char* l2e = std::getenv("SMIDDY_L2_PERSIST");
      l2e && std::string(l2e) == "1" && I->x_hc != nullptr) {
    int l2_bytes = 0, max_persist = 0;
    if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, I->device_id) == cudaSuccess &&
        cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, I->device_id) == cudaSuccess &&
        l2_bytes >= 32 * 1024 * 1024 && max_persist > 0) {
      const size_t x_hc_bytes = cm * static_cast<size_t>(mc.hc_count) * static_cast<size_t>(mc.hidden_size) * sizeof(__nv_bfloat16);
      const size_t persist_lim = std::min<size_t>(static_cast<size_t>(max_persist), static_cast<size_t>(l2_bytes) / 2ULL);
      if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_lim) == cudaSuccess) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = I->x_hc;
        attr.accessPolicyWindow.num_bytes = std::min<size_t>(x_hc_bytes, persist_lim);
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        cudaStreamSetAttribute(I->stream, cudaStreamAttributeAccessPolicyWindow, &attr);
      } else {
        cudaGetLastError();
      }
    }
  }

  // Optional RoPE pre-key mean calibration / sidecar loading (arXiv:2612.40502 Sec 2.1).
  if (I->kv_mode == 2) {
    const char* cal_env = std::getenv("SMIDDY_CALIBRATE_KV_MU");
    const char* mu_env = std::getenv("SMIDDY_KV_KEY_MEAN");
    if (cal_env && cal_env[0] != '\0') {
      int n_cal = 0;
      for (int li = I->li_begin; li < I->li_end; ++li) {
        auto& L = I->layers[li];
        if (L.seq_mixer.kind != SequenceMixer::Kind::Attention) continue;
        auto& attn = L.seq_mixer.attn;
        if (attn.qsa.enabled) continue;
        const size_t n_el = static_cast<size_t>(attn.kv.kv_heads) * static_cast<size_t>(attn.kv.head_dim);
        if (cudaMalloc(&attn.kv.k_mu_accum, n_el * sizeof(float)) == cudaSuccess) {
          cudaMemsetAsync(attn.kv.k_mu_accum, 0, n_el * sizeof(float), I->stream);
          attn.kv.k_mu_accum_tokens = 0;
          ++n_cal;
        }
      }
      std::fprintf(stderr, "[smiddy] RoPE pre-key mean calibration armed (%d Q4 attention layers -> %s)\n",
                   n_cal, cal_env);
    } else if (mu_env && mu_env[0] != '\0' && std::string(mu_env) != "0") {
      std::string mu_path = mu_env;
      if (mu_path == "auto" && cfg && cfg->ptd_path) {
        std::string mp = cfg->ptd_path;
        size_t sl = mp.find_last_of("/\\");
        std::string dir = (sl == std::string::npos) ? "." : mp.substr(0, sl);
        mu_path = dir + "/kv_key_mean.smiddy";
      }
      if (std::FILE* fp = std::fopen(mu_path.c_str(), "rb")) {
        uint32_t hdr[4] = {};
        if (std::fread(hdr, sizeof(uint32_t), 4, fp) == 4 && hdr[0] == 0x554D564Bu && hdr[1] == 1u) {
          int loaded_layers = 0;
          size_t loaded_bytes = 0;
          for (uint32_t ri = 0; ri < hdr[2]; ++ri) {
            uint32_t rec[4] = {};
            if (std::fread(rec, sizeof(uint32_t), 4, fp) != 4) break;
            const int li = static_cast<int>(rec[0]);
            const int kh = static_cast<int>(rec[1]);
            const int hd = static_cast<int>(rec[2]);
            const uint32_t cnt = rec[3];
            const size_t n_el = static_cast<size_t>(kh) * static_cast<size_t>(hd);
            std::vector<float> hbuf(n_el);
            if (n_el > 0 && std::fread(hbuf.data(), sizeof(float), n_el, fp) != n_el) break;
            if (cnt == 0 || li < I->li_begin || li >= I->li_end) continue;
            auto& L = I->layers[li];
            if (L.seq_mixer.kind != SequenceMixer::Kind::Attention) continue;
            auto& attn = L.seq_mixer.attn;
            if (attn.qsa.enabled) continue;
            if (attn.kv.kv_heads == kh && attn.kv.head_dim == hd && n_el > 0) {
              if (cudaMalloc(&attn.kv.k_key_mean, n_el * sizeof(float)) == cudaSuccess &&
                  cudaMemcpyAsync(attn.kv.k_key_mean, hbuf.data(), n_el * sizeof(float),
                                  cudaMemcpyHostToDevice, I->stream) == cudaSuccess) {
                ++loaded_layers;
                loaded_bytes += n_el * sizeof(float);
              }
            }
          }
          std::fprintf(stderr, "[smiddy] loaded RoPE pre-key mean sidecar: %s (%d layers, %.1f KB VRAM)\n",
                       mu_path.c_str(), loaded_layers, static_cast<double>(loaded_bytes) / 1024.0);
        } else {
          std::fprintf(stderr, "[smiddy] warn: invalid KVMU sidecar header in %s\n", mu_path.c_str());
        }
        std::fclose(fp);
      } else if (std::string(mu_env) != "auto") {
        std::fprintf(stderr, "[smiddy] warn: could not open SMIDDY_KV_KEY_MEAN=%s\n", mu_path.c_str());
      }
    }
  }

  cudaStreamSynchronize(I->stream);
  std::fprintf(stderr,
               "[smiddy] GenericEngine loaded model_type=%s (gpu=%d layers=[%d..%d)/%d, prefix=%s, act=%s, kv_dtype=%s, tied_lm_head=%s): "
               "resident=%.2f GB, offloaded=%.2f GB, kv=%.2f GB, headroom=%.0f MiB, chunk_m=%d, "
               "fused_qkv=%d, fused_dense_gu=%d, fused_moe_gu=%d, moe_res=%d, moe_off=%d, "
               "s6b_lin=%d, s6b_moe_gu=%d, s6b_moe_dn=%d, embed_mmap=%d, dense_async_dma=%d, "
               "cpu_offload_gemv=%d cpu_offload_moe=%d (threads=%d), decode_graph=%s(%d/%d), gpu_moe_graph=%d, "
               "exp_lru_slots=%d (lru=%d, slab=%d, pool=%d, %.0f MiB), draft=%s(K=%d, dtype=%s, vram=%.2fGB)\n",
               mc.model_type.c_str(), I->device_id, I->li_begin, I->li_end, mc.num_layers, base_pfx.c_str(), mc.hidden_act.c_str(),
               I->kv_mode == 2 ? "q4" : (I->kv_mode == 1 ? "i8" : "bf16"),
               (I->use_tied_nvfp4_lm_head || (I->has_untied_head && I->lm_head_proj.is_nvfp4))
                   ? "nvfp4"
                   : (I->use_tied_i8_lm_head ? "i8" : "bf16"),
               static_cast<double>(resident_bytes) / 1e9,
               static_cast<double>(offloaded_bytes) / 1e9,
               static_cast<double>(total_kv_bytes) / 1e9,
               static_cast<double>(headroom_bytes) / (1024.0 * 1024.0),
               I->chunk_m,
               fused_qkv_layers, fused_dense_gu_layers, fused_moe_gu_layers,
               resident_moe_layers, offloaded_moe_layers,
               s6b_lin, s6b_moe_gu, s6b_moe_dn,
               embed_mmap ? 1 : 0,
               I->dense_async_dma ? 1 : 0,
               I->cpu_pool ? 1 : 0,
               I->cpu_offload_moe ? 1 : 0,
               I->cpu_pool ? I->cpu_pool->num_threads() : 0,
               I->use_full_decode_graph ? "full" : (I->use_prefix_decode_graph ? "prefix" : "off"),
               I->first_offload_layer - I->li_begin, I->li_end - I->li_begin,
               I->use_gpu_moe_graph ? 1 : 0,
               I->exp_cache_slots, I->lru_cap, I->prefill_slab_slots, I->expert_pool_mode ? 1 : 0,
               static_cast<double>(I->exp_cache_slots) * static_cast<double>(I->exp_cache_stride) / (1024.0 * 1024.0),
               has_drafter ? I->drafter->name() : "off",
               has_drafter ? I->drafter->draft_k() : 0,
               has_drafter ? I->drafter->dtype_label() : "-",
               has_drafter ? static_cast<double>(I->drafter->vram_bytes()) / 1e9 : 0.0);
  return ctx;
}

}  // namespace smiddy::runtime
