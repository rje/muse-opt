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
#include <string>
#include <thread>
#include <vector>

namespace smiddy::runtime {

std::unique_ptr<RuntimeContext> build_runtime(
    WeightArchive&& archive,
    const ModelConfig& mc,
    const SmiddyEngineConfig* cfg,
    char* err_buf,
    size_t err_cap) {
  auto ctx = std::make_unique<RuntimeContext>();
  auto* I = ctx.get();
  I->archive = std::move(archive);
  I->mc = mc;
  I->cfg = *cfg;
  I->use_geglu = (mc.hidden_act.find("gelu") != std::string::npos);
  I->use_i8_kv = (cfg->kv_dtype != 0);
  {
    const char* cpu_env = std::getenv("SMIDDY_CPU_OFFLOAD_GEMV");
    if (cpu_env && std::string(cpu_env) == "0") {
      I->cpu_offload_gemv = false;
    } else if (cpu_env && std::string(cpu_env) == "1") {
      I->cpu_offload_gemv = true;
    } else {
      I->cpu_offload_gemv = (std::thread::hardware_concurrency() >= 8);
    }
  }
  I->dense_async_dma =
      !I->cpu_offload_gemv &&
      !(std::getenv("SMIDDY_DENSE_ASYNC_DMA") && std::string(std::getenv("SMIDDY_DENSE_ASYNC_DMA")) == "0");

  if (cudaStreamCreate(&I->stream) != cudaSuccess ||
      cuda::init_marlin_scratch(0, I->stream) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: CUDA stream / Marlin scratch init failed");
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
  int max_head_dim = 64;
  for (int li = 0; li < mc.num_layers; ++li) {
    auto& kv = I->layers[li].seq_mixer.attn.kv;
    kv.configure(mc, li, max_ctx, RuntimeContext::kChunkM, I->use_i8_kv);
    total_kv_bytes += KvLayerCache::estimate_bytes(mc, li, max_ctx, RuntimeContext::kChunkM, I->use_i8_kv);
    max_head_dim = std::max(max_head_dim, kv.head_dim);
    I->max_q_dim = std::max(I->max_q_dim, mc.num_heads * kv.head_dim);
    I->max_kv_dim = std::max(I->max_kv_dim, kv.kv_heads * kv.head_dim);
  }
  if (cuda::init_generic_sdpa_scratch(
          RuntimeContext::kMaxVerifyM, mc.num_heads, max_head_dim, I->stream) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: Split-KV SDPA scratch init failed");
    return nullptr;
  }
  I->max_ffn = std::max(mc.ffn_dim, mc.moe_intermediate_size);
  if (mc.num_experts > 0) {
    I->max_E = mc.num_experts;
    I->max_top_k = std::max(1, mc.num_experts_per_tok);
  }
  size_t init_free = 0, init_total = 0;
  uint64_t headroom_bytes = 512ULL * 1024 * 1024;
  if (cudaMemGetInfo(&init_free, &init_total) == cudaSuccess && init_total > 0) {
    headroom_bytes = std::clamp<uint64_t>(init_total / 24ULL, 384ULL * 1024 * 1024, 512ULL * 1024 * 1024);
  }
  if (const char* hr_env = std::getenv("SMIDDY_VRAM_HEADROOM_MB")) {
    long mb = std::atol(hr_env);
    if (mb > 0) headroom_bytes = static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
  }
  const uint64_t cm_u64 = RuntimeContext::kChunkM;
  const uint64_t tk_u64 = static_cast<uint64_t>(std::max(1, I->max_top_k));
  uint64_t exact_scratch_bytes =
      2ULL * (cm_u64 * mc.hidden_size * 4ULL +
              cm_u64 * (I->max_q_dim + 2ULL * I->max_kv_dim) +
              cm_u64 * I->max_q_dim * 3ULL +
              cm_u64 * I->max_kv_dim * 2ULL +
              std::max(cm_u64, tk_u64) * 2ULL * I->max_ffn +
              std::max(cm_u64, tk_u64) * I->max_ffn * 2ULL +
              static_cast<uint64_t>(mc.vocab_size)) +
      static_cast<uint64_t>(mc.vocab_size) * 4ULL +
      (cm_u64 + 1ULL) * 4ULL + 4ULL;
  if (I->max_E > 0) {
    uint64_t n_assign_u64 = cm_u64 * tk_u64;
    int moe_ffn_est = (mc.moe_intermediate_size > 0) ? mc.moe_intermediate_size : mc.ffn_dim;
    uint64_t exp_packed_est = align256(uint64_t(moe_ffn_est) * mc.hidden_size) +
                              align256(uint64_t(moe_ffn_est) * (mc.hidden_size / 8)) +
                              align256(uint64_t(mc.hidden_size) * (moe_ffn_est / 2)) +
                              align256(uint64_t(mc.hidden_size) * (moe_ffn_est / 16)) + 1024ULL;
    exact_scratch_bytes +=
        cm_u64 * I->max_E * 2ULL +
        n_assign_u64 * 16ULL +
        2ULL * (cm_u64 * mc.hidden_size + std::max(cm_u64, tk_u64) * mc.hidden_size) +
        2ULL * exp_packed_est;
  }
  uint64_t dense_stage_reserve = 0;
  if (I->max_E == 0 && I->dense_async_dma) {
    uint64_t est_gu = 2ULL * static_cast<uint64_t>(mc.ffn_dim) *
                      (static_cast<uint64_t>(mc.hidden_size / 2) + static_cast<uint64_t>(mc.hidden_size / 16));
    dense_stage_reserve = 2ULL * est_gu;
  }
  const uint64_t sdpa_scratch_bytes =
      static_cast<uint64_t>(RuntimeContext::kMaxVerifyM) * static_cast<uint64_t>(mc.num_heads) * 32ULL *
      (static_cast<uint64_t>(max_head_dim) * 4ULL + 8ULL);
  const uint64_t base_reserve_bytes =
      exact_scratch_bytes + sdpa_scratch_bytes + dense_stage_reserve +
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
    const TensorInfo* eti = I->archive.find(embed_name);
    if (!eti || !I->archive.data_ptr(*eti)) {
      set_err(err_buf, err_cap, "missing untied embed_tokens: " + embed_name);
      return nullptr;
    }
    size_t elems = size_t(mc.vocab_size) * mc.hidden_size;
    if (eti->dtype == "BF16" && eti->nbytes == elems * 2) {
      I->h_embed_mmap = reinterpret_cast<const __nv_bfloat16*>(I->archive.data_ptr(*eti));
    } else if (eti->dtype == "F32" && eti->nbytes == elems * 4) {
      I->h_embed_mmap_f32 = reinterpret_cast<const float*>(I->archive.data_ptr(*eti));
    } else {
      set_err(err_buf, err_cap, "unexpected dtype/size for untied embed_tokens: " + embed_name);
      return nullptr;
    }
    if (cudaMallocHost(&I->h_embed_pin, RuntimeContext::kChunkM * size_t(mc.hidden_size) * sizeof(__nv_bfloat16)) != cudaSuccess) {
      set_err(err_buf, err_cap, "GenericEngine: OOM allocating pinned host embed gather buffer");
      return nullptr;
    }
    embed_mmap = true;
  } else {
    const uint64_t embed_bf16_bytes = uint64_t(mc.vocab_size) * uint64_t(mc.hidden_size) * 2ULL;
    std::string lm_mode = "auto";
    if (const char* le = std::getenv("SMIDDY_TIED_LM_HEAD_DTYPE")) {
      lm_mode = le;
    }
    bool want_i8_tied = false;
    if (lm_mode == "i8") {
      want_i8_tied = true;
    } else if (lm_mode != "bf16" && embed_bf16_bytes >= (1ULL << 30)) {
      uint64_t text_bytes = 0;
      for (const auto& te : I->archive.entries()) {
        if (te.name.find("vision") != std::string::npos) continue;
        text_bytes += te.nbytes;
      }
      size_t cur_free = 0, cur_total = 0;
      if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
        uint64_t budget = (cur_free > base_reserve_bytes + total_kv_bytes)
                              ? (uint64_t(cur_free) - base_reserve_bytes - total_kv_bytes)
                              : 0ULL;
        if (text_bytes > budget) want_i8_tied = true;
      }
    }
    if (want_i8_tied) {
      const TensorInfo* eti = I->archive.find(embed_name);
      const uint8_t* raw_ptr = eti ? I->archive.data_ptr(*eti) : nullptr;
      const size_t elems = size_t(mc.vocab_size) * mc.hidden_size;
      const bool is_bf16 = (eti && eti->dtype == "BF16" && eti->nbytes == elems * 2);
      const bool is_f32 = (eti && eti->dtype == "F32" && eti->nbytes == elems * 4);
      if (!raw_ptr || (!is_bf16 && !is_f32)) {
        set_err(err_buf, err_cap, "unexpected dtype/size for tied INT8 embed_tokens: " + embed_name);
        return nullptr;
      }
      if (is_bf16) I->h_embed_mmap = reinterpret_cast<const __nv_bfloat16*>(raw_ptr);
      else I->h_embed_mmap_f32 = reinterpret_cast<const float*>(raw_ptr);
      if (cudaMallocHost(&I->h_embed_pin, RuntimeContext::kChunkM * size_t(mc.hidden_size) * sizeof(__nv_bfloat16)) != cudaSuccess) {
        set_err(err_buf, err_cap, "GenericEngine: OOM allocating pinned host embed gather buffer");
        return nullptr;
      }
      embed_mmap = true;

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
    } else {
      I->embed_tokens = load_bf16_tensor(
          I->archive, embed_name,
          size_t(mc.vocab_size) * mc.hidden_size, I->stream, err_buf, err_cap);
      if (!I->embed_tokens) return nullptr;
      resident_bytes += embed_bf16_bytes;
    }
  }

  if (!mc.tie_word_embeddings &&
      (I->archive.find("lm_head.weight") != nullptr || I->archive.find("lm_head.weight_scale_2") != nullptr)) {
    I->has_untied_head = true;
    if (!load_linear_proj(
            I->archive, "lm_head", mc.vocab_size, mc.hidden_size, false, base_reserve_bytes + remaining_kv_bytes,
            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
            I->stream, I->lm_head_proj, err_buf, err_cap)) {
      return nullptr;
    }
    if (I->lm_head_proj.is_nvfp4 && I->lm_head_proj.s_base >= 0) ++s6b_lin;
  }

  I->final_norm = load_bf16_tensor(
      I->archive, base_pfx + ".norm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
  if (!I->final_norm) return nullptr;

  const int req_offload_layers = std::max(0, std::min(cfg->offload_mlps, mc.num_layers));
  const int offload_start_layer = mc.num_layers - req_offload_layers;

  for (int li = 0; li < mc.num_layers; ++li) {
    auto& L = I->layers[li];
    auto& attn = L.seq_mixer.attn;
    std::string p = base_pfx + ".layers." + std::to_string(li);
    int q_dim = mc.num_heads * attn.kv.head_dim;
    int kv_dim = attn.kv.kv_heads * attn.kv.head_dim;

    L.norms.input_ln = load_bf16_tensor(I->archive, p + ".input_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
    if (!L.norms.input_ln) return nullptr;

    if (mc.has_post_norm) {
      L.norms.post_attn_ln = load_bf16_tensor(I->archive, p + ".post_attention_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      L.norms.pre_ffn_ln = load_bf16_tensor(I->archive, p + ".pre_feedforward_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      L.norms.post_ffn_ln = load_bf16_tensor(I->archive, p + ".post_feedforward_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      if (!L.norms.post_attn_ln || !L.norms.pre_ffn_ln || !L.norms.post_ffn_ln) return nullptr;
    } else {
      L.norms.post_attn_ln = nullptr;
      L.norms.post_ffn_ln = nullptr;
      L.norms.pre_ffn_ln = load_bf16_tensor(I->archive, p + ".post_attention_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      if (!L.norms.pre_ffn_ln) return nullptr;
    }

    bool ok = true;
    attn.q_norm = load_bf16_tensor_opt(I->archive, p + ".self_attn.q_norm.weight", attn.kv.head_dim, I->stream, &ok, err_buf, err_cap);
    if (!ok) return nullptr;
    attn.k_norm = load_bf16_tensor_opt(I->archive, p + ".self_attn.k_norm.weight", attn.kv.head_dim, I->stream, &ok, err_buf, err_cap);
    if (!ok) return nullptr;
    L.norms.layer_scalar = load_scalar_f32_opt(I->archive, p + ".layer_scalar", I->stream, &ok, err_buf, err_cap);
    if (!ok) return nullptr;

    const uint64_t pass_a_res = base_reserve_bytes + remaining_kv_bytes;
    if (!attn.kv.k_eq_v) {
      int fr = load_fused_linear_proj(
          I->archive,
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
      if (!load_linear_proj(
              I->archive, p + ".self_attn.q_proj", q_dim, mc.hidden_size, false, pass_a_res,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, attn.q_proj, err_buf, err_cap) ||
          !load_linear_proj(
              I->archive, p + ".self_attn.k_proj", kv_dim, mc.hidden_size, false, pass_a_res,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, attn.k_proj, err_buf, err_cap) ||
          (!attn.kv.k_eq_v && !load_linear_proj(
              I->archive, p + ".self_attn.v_proj", kv_dim, mc.hidden_size, false, pass_a_res,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, attn.v_proj, err_buf, err_cap))) {
        return nullptr;
      }
      if (attn.q_proj.is_nvfp4 && attn.q_proj.s_base >= 0) ++s6b_lin;
      if (attn.k_proj.is_nvfp4 && attn.k_proj.s_base >= 0) ++s6b_lin;
      if (!attn.kv.k_eq_v && attn.v_proj.is_nvfp4 && attn.v_proj.s_base >= 0) ++s6b_lin;
    }
    if (!load_linear_proj(
            I->archive, p + ".self_attn.o_proj", mc.hidden_size, q_dim, false, pass_a_res,
            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
            I->stream, attn.o_proj, err_buf, err_cap)) {
      return nullptr;
    }
    if (attn.o_proj.is_nvfp4 && attn.o_proj.s_base >= 0) ++s6b_lin;

    if (mc.num_experts > 0 && I->archive.find(p + ".mlp.gate.weight") != nullptr) {
      auto& router_w = L.ffn.moe.moe.router_w;
      router_w = load_bf16_tensor(
          I->archive, p + ".mlp.gate.weight", size_t(mc.num_experts) * mc.hidden_size,
          I->stream, err_buf, err_cap);
      if (!router_w) return nullptr;
      resident_bytes += uint64_t(mc.num_experts) * mc.hidden_size * sizeof(__nv_bfloat16);
    }

    int half_d = attn.kv.head_dim / 2;
    std::vector<float> hinv(half_d, 0.0f);
    float theta = attn.kv.is_global ? mc.global_rope_theta : mc.rope_theta;
    float frac = (attn.kv.is_global && mc.proportional_rope) ? mc.partial_rotary_factor : 1.0f;
    if (theta > 0.0f) {
      int rope_angles = static_cast<int>(frac * static_cast<float>(attn.kv.head_dim) / 2.0f);
      for (int j = 0; j < rope_angles; ++j) {
        hinv[j] = 1.0f / std::pow(theta, (2.0f * j) / static_cast<float>(attn.kv.head_dim));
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
  }

  // ==================== COMPANION DRAFTER (reserved before Pass B) ====================
  I->drafter = try_load_companion_drafter(
      cfg->ptd_path, mc, I->layers, RuntimeContext::kMaxVerifyM,
      max_ctx, RuntimeContext::kChunkM,
      I->stream, &resident_bytes, err_buf, err_cap);

  // ==================== PASS B: MoE expert slabs & dense MLPs ====================
  for (int li = 0; li < mc.num_layers; ++li) {
    auto& L = I->layers[li];
    std::string p = base_pfx + ".layers." + std::to_string(li);
    bool force_mlp_offload = (req_offload_layers > 0 && li >= offload_start_layer);

    if (mc.num_experts > 0 && I->archive.find(p + ".mlp.gate.weight") != nullptr) {
      int moe_ffn = (mc.moe_intermediate_size > 0) ? mc.moe_intermediate_size : mc.ffn_dim;
      auto& moe = L.ffn.moe.moe;
      if (!load_moe_block(
              I->archive, p, mc.num_experts, std::max(1, mc.num_experts_per_tok),
              mc.hidden_size, moe_ffn, force_mlp_offload, base_reserve_bytes,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              &max_exp_packed_stride, &need_unfused_dma,
              I->stream, moe, err_buf, err_cap)) {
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
      int fr = load_fused_linear_proj(
          I->archive,
          {p + ".mlp.gate_proj", p + ".mlp.up_proj"},
          {mc.ffn_dim, mc.ffn_dim}, mc.hidden_size,
          force_mlp_offload, true, base_reserve_bytes,
          &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
          I->stream, dm.gate_up_proj, err_buf, err_cap);
      if (fr < 0) return nullptr;
      if (fr == 1) {
        dm.has_fused_gate_up = true;
        ++fused_dense_gu_layers;
        if (dm.gate_up_proj.is_nvfp4 && dm.gate_up_proj.s_base >= 0) ++s6b_lin;
      } else {
        if (!load_linear_proj(
                I->archive, p + ".mlp.gate_proj", mc.ffn_dim, mc.hidden_size, force_mlp_offload, base_reserve_bytes,
                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                I->stream, dm.gate_proj, err_buf, err_cap) ||
            !load_linear_proj(
                I->archive, p + ".mlp.up_proj", mc.ffn_dim, mc.hidden_size, force_mlp_offload, base_reserve_bytes,
                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                I->stream, dm.up_proj, err_buf, err_cap)) {
          return nullptr;
        }
        if (dm.gate_proj.is_nvfp4 && dm.gate_proj.s_base >= 0) ++s6b_lin;
        if (dm.up_proj.is_nvfp4 && dm.up_proj.s_base >= 0) ++s6b_lin;
      }
      if (!load_linear_proj(
              I->archive, p + ".mlp.down_proj", mc.hidden_size, mc.ffn_dim, force_mlp_offload, base_reserve_bytes,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, dm.down_proj, err_buf, err_cap)) {
        return nullptr;
      }
      if (dm.down_proj.is_nvfp4 && dm.down_proj.s_base >= 0) ++s6b_lin;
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
  for (int li = 0; li < mc.num_layers; ++li) {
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

  const size_t cm = RuntimeContext::kChunkM;
  const size_t tk_sz = static_cast<size_t>(std::max(1, I->max_top_k));
  const bool has_drafter = (I->drafter && I->drafter->enabled());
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
      (has_drafter && !alloc_b(I->logits_bf16_batch, static_cast<size_t>(RuntimeContext::kMaxVerifyM) * mc.vocab_size)) ||
      cudaMalloc(&I->logits_f32, size_t(mc.vocab_size) * 4) != cudaSuccess ||
      cudaMalloc(&I->d_toks, (cm + 1) * 4) != cudaSuccess ||
      cudaMalloc(&I->d_argmax, 4) != cudaSuccess ||
      (has_drafter && cudaMalloc(&I->d_argmax_batch, RuntimeContext::kMaxVerifyM * 4) != cudaSuccess) ||
      cudaMallocHost(&I->h_decode_meta_pin, 2 * sizeof(int32_t)) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating scratch buffers");
    return nullptr;
  }
  if (I->max_E > 0) {
    size_t n_assign = cm * static_cast<size_t>(I->max_top_k);
    I->moe_batch_meta_cap = RuntimeContext::kMaxVerifyM * I->max_top_k;
    size_t meta_bytes = static_cast<size_t>(I->moe_batch_meta_cap) * 4ULL * sizeof(int32_t);
    if (!alloc_b(I->router_logits_bf16, cm * I->max_E) ||
        cudaMalloc(&I->d_topk_ids, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_topk_weights, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_exp_row_ids, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_exp_weights, n_assign * 4) != cudaSuccess ||
        cudaMallocHost(&I->h_topk_ids_pin, n_assign * 4) != cudaSuccess ||
        cudaMallocHost(&I->h_topk_weights_pin, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_moe_batch_meta, meta_bytes) != cudaSuccess ||
        cudaMallocHost(&I->h_moe_batch_meta_pin, meta_bytes) != cudaSuccess ||
        !alloc_b(I->exp_in_buf, cm * mc.hidden_size) ||
        !alloc_b(I->exp_out_buf, std::max<size_t>(cm * mc.hidden_size, tk_sz * mc.hidden_size))) {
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
  I->first_offload_layer = mc.num_layers;
  for (int li = 0; li < mc.num_layers; ++li) {
    const auto& L = I->layers[li];
    if (L.seq_mixer.has_offloaded_weights() || L.ffn.has_offloaded_weights() || L.ffn.has_sync_moe()) {
      I->first_offload_layer = li;
      break;
    }
  }
  if (I->first_offload_layer == mc.num_layers && !I->lm_head_proj.offloaded) {
    I->use_full_decode_graph = true;
  } else if (I->first_offload_layer >= 4) {
    I->use_prefix_decode_graph = true;
  }

  // Optional Hot-Expert LRU GPU cache for offloaded fused NVFP4 MoE layers.
  if (offloaded_moe_layers > 0 && max_exp_packed_stride > 0 && I->dma_stream != nullptr) {
    size_t free_now = 0, total_now = 0;
    if (cudaMemGetInfo(&free_now, &total_now) == cudaSuccess) {
      uint64_t guard = headroom_bytes + 64ULL * 1024 * 1024;
      uint64_t cache_budget = (free_now > guard) ? (static_cast<uint64_t>(free_now) - guard) : 0ULL;
      size_t total_off_exp = static_cast<size_t>(offloaded_moe_layers) * static_cast<size_t>(I->max_E);
      size_t slots = std::min<size_t>(cache_budget / max_exp_packed_stride, total_off_exp);
      if (slots >= 16 && slots >= static_cast<size_t>(I->max_top_k)) {
        size_t cache_bytes = slots * static_cast<size_t>(max_exp_packed_stride);
        if (cudaMalloc(&I->d_exp_cache, cache_bytes) == cudaSuccess &&
            cudaEventCreateWithFlags(&I->cache_evict_ev, cudaEventDisableTiming) == cudaSuccess) {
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
            I->exp_to_slot.assign(static_cast<size_t>(mc.num_layers) * I->max_E, -1);
            I->slot_layer.assign(slots, -1);
            I->slot_exp.assign(slots, -1);
            I->slot_last_use.assign(slots, 0);
            I->lru_use_slot.assign(I->max_top_k, -1);
            I->lru_need_dma.assign(I->max_top_k, 0);
            I->lru_slot_pin.assign(slots, 0);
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
      I->cpu_offload_moe = I->cpu_offload_gemv && (I->exp_cache_slots < I->max_top_k);
    }
  }
  bool has_offloaded_dense = I->lm_head_proj.offloaded;
  for (int li = 0; li < mc.num_layers && !has_offloaded_dense; ++li) {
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

  cudaStreamSynchronize(I->stream);
  std::fprintf(stderr,
               "[smiddy] GenericEngine loaded model_type=%s (%dL, prefix=%s, act=%s, kv_dtype=%s, tied_lm_head=%s): "
               "resident=%.2f GB, offloaded=%.2f GB, kv=%.2f GB, headroom=%.0f MiB, "
               "fused_qkv=%d, fused_dense_gu=%d, fused_moe_gu=%d, moe_res=%d, moe_off=%d, "
               "s6b_lin=%d, s6b_moe_gu=%d, s6b_moe_dn=%d, embed_mmap=%d, dense_async_dma=%d, "
               "cpu_offload_gemv=%d cpu_offload_moe=%d (threads=%d), decode_graph=%s(%d/%d), "
               "exp_lru_slots=%d (%.0f MiB), draft=%s(K=%d, dtype=%s, vram=%.2fGB)\n",
               mc.model_type.c_str(), mc.num_layers, base_pfx.c_str(), mc.hidden_act.c_str(),
               I->use_i8_kv ? "i8" : "bf16",
               I->use_tied_i8_lm_head ? "i8" : "bf16",
               static_cast<double>(resident_bytes) / 1e9,
               static_cast<double>(offloaded_bytes) / 1e9,
               static_cast<double>(total_kv_bytes) / 1e9,
               static_cast<double>(headroom_bytes) / (1024.0 * 1024.0),
               fused_qkv_layers, fused_dense_gu_layers, fused_moe_gu_layers,
               resident_moe_layers, offloaded_moe_layers,
               s6b_lin, s6b_moe_gu, s6b_moe_dn,
               embed_mmap ? 1 : 0,
               I->dense_async_dma ? 1 : 0,
               I->cpu_pool ? 1 : 0,
               I->cpu_offload_moe ? 1 : 0,
               I->cpu_pool ? I->cpu_pool->num_threads() : 0,
               I->use_full_decode_graph ? "full" : (I->use_prefix_decode_graph ? "prefix" : "off"),
               I->first_offload_layer, mc.num_layers,
               I->exp_cache_slots,
               static_cast<double>(I->exp_cache_slots) * static_cast<double>(I->exp_cache_stride) / (1024.0 * 1024.0),
               has_drafter ? I->drafter->name() : "off",
               has_drafter ? I->drafter->draft_k() : 0,
               has_drafter ? I->drafter->dtype_label() : "-",
               has_drafter ? static_cast<double>(I->drafter->vram_bytes()) / 1e9 : 0.0);
  return ctx;
}

}  // namespace smiddy::runtime
