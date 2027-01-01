#pragma once

/*
 * Cross-platform C99 ABI for the native Muse Glimmer 1.5 (30B) + DFlash2 CUDA engine.
 * Designed for direct in-process linking from Rust (`smiddy`), C++, Python ctypes,
 * or Go on both Linux (libsmiddy_engine.so) and Windows (smiddy_engine.dll).
 * Zero Python, zero PyTorch, zero ExecuTorch, zero OS-specific .pte files.
 */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(SMIDDY_ENGINE_BUILD_SHARED)
#    define SMIDDY_API __declspec(dllexport)
#  elif defined(SMIDDY_ENGINE_USE_SHARED)
#    define SMIDDY_API __declspec(dllimport)
#  else
#    define SMIDDY_API
#  endif
#else
#  define SMIDDY_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SmiddyEngine SmiddyEngine;

typedef struct SmiddyEngineConfig {
  const char* ptd_path;      /* Path to OS-independent `.safetensors` or legacy `.ptd` weight archive. */
  int32_t max_ctx;           /* Max context length (e.g. 8192, 32768, 131072). */
  int32_t offload_mlps;      /* 0=VRAM; 1..52 offload down_proj; 53..104 also offload gate_up_proj (down to 5.9 GB VRAM). */
  int32_t kv_dtype;          /* 0 = bf16, 1 = nvfp4 (144 B/tok-head), 2 = k8v4 (FP8 K + NVFP4 V, 200 B/tok-head). */
  int32_t use_tidal;         /* 1 = enable TidalDecode-3L sparse global attention above 16K context. */
  int32_t tidal_topk;        /* Top-K 64-token global blocks for TidalDecode-3L (default 128). */
  int32_t use_draft_graph;   /* 1 = capture persistent CUDA graphs for DFlash2 drafter. */
  int32_t eos_token_id;      /* Default 200001 for Glimmer 1.5. */
  int32_t sam_in_tree;       /* 1 = enable SuffixAutomaton continuation grafting / preemption. */
  int32_t tree_size;         /* 0 or 16 = linear16; 32 or 64 = DFlash2 candidate tree (NVFP4 KV only). */
  int32_t use_pdl;           /* 1 = enable Blackwell Programmatic Dependent Launch (PDL) in Marlin. */
  int32_t _reserved[1];
} SmiddyEngineConfig;

typedef struct SmiddyStats {
  int32_t prompt_tokens;
  int32_t generated_tokens;
  int32_t draft_steps;
  int32_t hit_eos;
  double load_s;
  double prefill_s;
  double decode_s;
  double avg_accept;
  double avg_draft_ms;
  double avg_target_ms;
  int32_t reused_prompt_tokens;
  int32_t _reserved;
} SmiddyStats;

/* Called once per newly accepted token ID. Return 0 to continue, non-zero to abort generation. */
typedef int32_t (*SmiddyTokenCb)(int32_t token_id, void* user_data);

/* Returns default-initialized config (nvfp4 KV, TidalDecode-3L on, draft CUDA graphs on). */
SMIDDY_API SmiddyEngineConfig smiddy_default_config(const char* ptd_path);

/* Loads model weights directly from `.ptd` onto GPU (+ optional pinned-host down_proj offload). */
SMIDDY_API SmiddyEngine* smiddy_engine_create(
    const SmiddyEngineConfig* cfg,
    char* err_buf,
    size_t err_cap);

/* Same as smiddy_engine_create, plus zero-extra-VRAM lossless split `lm_head` vocab shortlist.
 * `hi_ids` lists preferred draft token IDs (e.g. ASCII + special control tokens). Draft runs
 * ONLY the `hi` slice (-0.33 ms/step on RTX 5080) unless a prompt or emitted token falls outside
 * `hi`, while target ALWAYS evaluates both `hi` and `lo` for 100% lossless full-vocab output. */
SMIDDY_API SmiddyEngine* smiddy_engine_create_with_shortlist(
    const SmiddyEngineConfig* cfg,
    const int32_t* hi_ids,
    int32_t n_hi,
    char* err_buf,
    size_t err_cap);

/* Same as smiddy_engine_create_with_shortlist, plus optional multi-GPU layer-split
 * pipeline parallelism (zero NCCL, zero NVLink required; works on asymmetric VRAM and
 * mixed Ampere/Ada/Blackwell rigs).
 *   - `gpu_devices`: optional array of CUDA device IDs (`n_gpus` elements). Pass NULL or
 *     `n_gpus <= 0` to use the current device (or `SMIDDY_GPU_DEVICES` env var, e.g. "0,1").
 *   - `gpu_layer_counts`: optional array of `n_gpus` layer counts summing to `num_layers` (52).
 *     Pass NULL for automatic VRAM-balanced splitting (or `SMIDDY_GPU_SPLIT` env var). */
SMIDDY_API SmiddyEngine* smiddy_engine_create_ex(
    const SmiddyEngineConfig* cfg,
    const int32_t* hi_ids,
    int32_t n_hi,
    const int32_t* gpu_devices,
    const int32_t* gpu_layer_counts,
    int32_t n_gpus,
    char* err_buf,
    size_t err_cap);

/* Runs prefill + DFlash2 speculative decode synchronously, streaming tokens via `on_token`. */
SMIDDY_API int32_t smiddy_engine_generate(
    SmiddyEngine* engine,
    const int32_t* prompt_ids,
    int32_t n_prompt,
    int32_t max_new_tokens,
    int32_t stop_eos,
    SmiddyTokenCb on_token,
    void* user_data,
    SmiddyStats* out_stats,
    char* err_buf,
    size_t err_cap);

#define SMIDDY_SAMPLE_NO_PREFIX_CACHE 1u

typedef struct SmiddySampleParams {
  float temperature;        /* <= 0.0f => exact greedy argmax fast path. */
  float top_p;              /* (0.0, 1.0], e.g. 0.95f (ignored if <= 0 or >= 1). */
  int32_t top_k;            /* <= 0 => disabled (capped to 64). */
  float repetition_penalty; /* <= 0.0f or 1.0f => disabled (HF convention, e.g. 1.05f). */
  uint64_t seed;            /* 0 => deterministic internal sequence seed. */
  float presence_penalty;   /* 0.0f => disabled (OpenAI convention, e.g. 1.5f). */
  uint32_t flags;           /* Bitmask: SMIDDY_SAMPLE_NO_PREFIX_CACHE (1u) bypasses prefix cache. */
} SmiddySampleParams;

/* Same as smiddy_engine_generate with lossless SpecInfer sampling when temperature > 0. */
SMIDDY_API int32_t smiddy_engine_generate_sampled(
    SmiddyEngine* engine,
    const int32_t* prompt_ids,
    int32_t n_prompt,
    int32_t max_new_tokens,
    int32_t stop_eos,
    const SmiddySampleParams* sample,
    SmiddyTokenCb on_token,
    void* user_data,
    SmiddyStats* out_stats,
    char* err_buf,
    size_t err_cap);

/* Loads optional native CUDA vision encoder weights from the engine's archive + `pos_embed.bin`.
 * `keep_on_host != 0` streams vision blocks layer-by-layer (~240 MiB VRAM for 16 GB cards). */
SMIDDY_API int32_t smiddy_engine_load_vision(
    SmiddyEngine* engine,
    const char* pos_embed_bin_path,
    int32_t pos_emb_ij,
    int32_t keep_on_host,
    char* err_buf,
    size_t err_cap);

/* Loads optional native CUDA vision encoder weights from a standalone `vision.safetensors`
 * (or legacy `.ptd` when `vision_path` is null/empty). When `vision.safetensors` embeds
 * `pos_embed`, `pos_embed_bin_path` may be null/empty. `pos_emb_ij < 0` uses metadata default. */
SMIDDY_API int32_t smiddy_engine_load_vision_archive(
    SmiddyEngine* engine,
    const char* vision_path,
    const char* pos_embed_bin_path,
    int32_t pos_emb_ij,
    int32_t keep_on_host,
    char* err_buf,
    size_t err_cap);

/* Returns non-zero if a native vision encoder is loaded on `engine`. */
SMIDDY_API int32_t smiddy_engine_has_vision(const SmiddyEngine* engine);

/* Multimodal generation: splices `<|image_start|> N*<|patch|> <|image_end|>` and encoded RGB
 * embeddings at each ascending `img_insert_pos[k]` (in [0, n_prompt]) before running prefill + DFlash2. */
SMIDDY_API int32_t smiddy_engine_generate_vision(
    SmiddyEngine* engine,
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
    const SmiddySampleParams* sample,
    SmiddyTokenCb on_token,
    void* user_data,
    SmiddyStats* out_stats,
    char* err_buf,
    size_t err_cap);

/* Runs target-only chunked forward (M<=64) on `token_ids[0..n_tokens-1]`, writing
 * 5-layer tapped hidden states [n_tokens, 5*6656] (BF16) and optional top-64 target logits
 * ([n_tokens, 64] FP32 vals, [n_tokens, 64] INT32 ids) directly to caller-provided
 * CUDA device pointers (vals/ids optional if NULL). Resets KV prefix before/after.
 * Requires an engine created without shortlist (use_split_head == false). */
SMIDDY_API int32_t smiddy_engine_extract_taps_topk(
    SmiddyEngine* engine,
    const int32_t* token_ids,
    int32_t n_tokens,
    void* d_out_taps_bf16,
    float* d_out_top64_vals,
    int32_t* d_out_top64_ids,
    char* err_buf,
    size_t err_cap);

/* Appends pre-tokenized repo/workspace tokens into the persistent Corpus-SAM (0 VRAM).
 * Automatically inserts an internal document-boundary sentinel between ingestions.
 * Returns total indexed corpus tokens, or <0 on invalid arguments. */
SMIDDY_API int64_t smiddy_engine_sam_ingest(
    SmiddyEngine* engine,
    const int32_t* token_ids,
    int32_t n_tokens,
    int32_t reset_existing);

/* Clears all tokens from the persistent Corpus-SAM. */
SMIDDY_API void smiddy_engine_sam_clear(SmiddyEngine* engine);

/* Sets host-RAM multi-slot KV prefix cache budget in MiB (0 disables; default 4096 MiB). */
SMIDDY_API void smiddy_engine_set_kv_ram_mb(SmiddyEngine* engine, size_t max_mb);

/* Queries current device VRAM usage in bytes. */
SMIDDY_API int32_t smiddy_engine_vram_info(
    const SmiddyEngine* engine,
    uint64_t* used_bytes,
    uint64_t* total_bytes);

/* Frees all GPU and pinned-host allocations held by the engine. */
SMIDDY_API void smiddy_engine_destroy(SmiddyEngine* engine);

#ifdef __cplusplus
}  /* extern "C" */
#endif
