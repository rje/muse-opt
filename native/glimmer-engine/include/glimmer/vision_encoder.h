#pragma once

#include "glimmer/weight_archive.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace glimmer::cuda {

constexpr int kVisPatchSize = 14;
constexpr int kVisPatchTemporal = 2;
constexpr int kVisPatchDim = kVisPatchTemporal * 3 * kVisPatchSize * kVisPatchSize;  // 1176
constexpr int kVisDownsample = 2;
constexpr int kVisSparseFactor = 4;
constexpr int kVisPosGridH = 32;
constexpr int kVisPosGridW = 32;
constexpr int kVisDim = 1536;
constexpr int kVisHeads = 16;
constexpr int kVisHeadDim = kVisDim / kVisHeads;  // 96
constexpr int kVisMlpHidden = 8960;
constexpr int kVisAdapterDim = 4096;
constexpr int kVisEncOutDim = kVisDim * kVisDownsample * kVisDownsample;  // 6144
constexpr int kVisTextDim = 6656;
constexpr int kVisLayers = 50;
constexpr float kVisEps = 1e-5f;
constexpr float kVisRopeTheta = 10000.0f;

// Returns true if the opened archive contains vision tower weights.
bool archive_has_vision(const WeightArchive& ar) noexcept;

// Resizes interleaved RGB uint8 image [h, w, 3] to a multiple of (patch_size * downsample = 28),
// normalizes to [-1, 1], and unfolds into temporal-2 patches [grid_h * grid_w, 1176] float32.
bool vision_preprocess_rgb_u8(
    const uint8_t* rgb,
    int height,
    int width,
    int max_patches,
    std::vector<float>* patches_out,
    int* grid_h_out,
    int* grid_w_out,
    std::string* err = nullptr);

// Zero-Python, zero-cuBLAS native CUDA Muse Glimmer 1.5 Vision Encoder (sm_86 / sm_89 / sm_120a).
// Loads Q4_1 (q/k/o/c_fc), Q8_0 (v/c_proj), and BF16 (conv1/ln/adapter/vision_proj) directly from
// either standalone `vision.safetensors` (with embedded `pos_embed`) or legacy
// `sm120-vision/aoti_cuda_blob.ptd` + `pos_embed.bin`.
class VisionEncoder {
 public:
  VisionEncoder() = default;
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  // Loads weights from an opened WeightArchive. If the archive contains `pos_embed`,
  // `pos_embed_bin_path` is ignored; otherwise `pos_embed.bin` (FP32 [32*32*1536]) is read.
  // `pos_emb_ij_override`: <0 uses archive metadata default, 0=false, >0=true.
  // When `keep_on_host` is true, quantized per-block weights stay in CPU memory (mmap)
  // and stream layer-by-layer (~240 MB GPU scratch total for 16 GB cards).
  bool load(
      const WeightArchive& ar,
      const std::string& pos_embed_bin_path,
      int pos_emb_ij_override,
      bool keep_on_host,
      cudaStream_t stream,
      std::string* err = nullptr);

  void destroy() noexcept;

  bool loaded() const noexcept { return loaded_; }
  size_t vram_bytes() const noexcept { return vram_bytes_; }

  // Encodes host patches [grid_h * grid_w, 1176] FP32 into `out_embeds_dev` [(grid_h*grid_w)/4, 6656] BF16.
  // `grid_h` and `grid_w` must be positive even integers.
  cudaError_t encode_patches(
      const float* patches_host,
      int grid_h,
      int grid_w,
      __nv_bfloat16* out_embeds_dev,
      int max_out_tokens,
      int* out_n_tokens,
      cudaStream_t stream);

 private:
  struct BlockWeights {
    const uint8_t* ln1_w_host = nullptr;
    const uint8_t* ln1_b_host = nullptr;
    const uint8_t* q_w_host = nullptr;
    const uint8_t* q_b_host = nullptr;
    const uint8_t* k_w_host = nullptr;
    const uint8_t* k_b_host = nullptr;
    const uint8_t* v_w_host = nullptr;
    const uint8_t* v_b_host = nullptr;
    const uint8_t* o_w_host = nullptr;
    const uint8_t* o_b_host = nullptr;
    const uint8_t* ln2_w_host = nullptr;
    const uint8_t* ln2_b_host = nullptr;
    const uint8_t* cfc_w_host = nullptr;
    const uint8_t* cfc_b_host = nullptr;
    const uint8_t* cproj_w_host = nullptr;
    const uint8_t* cproj_b_host = nullptr;

    __nv_bfloat16 *ln1_w = nullptr, *ln1_b = nullptr;
    uint8_t *q_w = nullptr, *k_w = nullptr, *v_w = nullptr, *o_w = nullptr;
    __nv_bfloat16 *q_b = nullptr, *k_b = nullptr, *v_b = nullptr, *o_b = nullptr;
    __nv_bfloat16 *ln2_w = nullptr, *ln2_b = nullptr;
    uint8_t *cfc_w = nullptr, *cproj_w = nullptr;
    __nv_bfloat16 *cfc_b = nullptr, *cproj_b = nullptr;
    bool is_global = false;
  };

  bool ensure_scratch(int P, std::string* err);
  bool upload_block_to_stage(const BlockWeights& B, cudaStream_t stream);

  bool loaded_ = false;
  bool keep_on_host_ = false;
  bool pos_emb_ij_ = true;
  VisionConfig cfg_{};
  size_t vram_bytes_ = 0;

  std::vector<float> pos_embed_host_;  // [32 * 32 * 1536] FP32
  BlockWeights blocks_[kVisLayers]{};

  __nv_bfloat16* conv1_w_ = nullptr;       // [1536, 1176]
  __nv_bfloat16* ln_pre_w_ = nullptr;      // [1536]
  __nv_bfloat16* ln_pre_b_ = nullptr;      // [1536]
  __nv_bfloat16* ln_post_w_ = nullptr;     // [1536]
  __nv_bfloat16* ln_post_b_ = nullptr;     // [1536]
  __nv_bfloat16* adapter_fc_w_ = nullptr;  // [4096, 6144]
  __nv_bfloat16* adapter_proj_w_ = nullptr;// [4096, 4096]
  __nv_bfloat16* vision_proj_w_ = nullptr; // [6656, 4096]

  // Reusable staging buffers for host-streaming mode (1 block at a time).
  uint8_t* stage_q_ = nullptr;      // [max Q8_0 c_proj = 14.6 MB]
  uint8_t* stage_q4_ = nullptr;     // [max Q4_1 c_fc = 8.6 MB]
  __nv_bfloat16* stage_b_ = nullptr;// [max bias = 17.9 KB]
  __nv_bfloat16* stage_ln_w_ = nullptr;
  __nv_bfloat16* stage_ln_b_ = nullptr;

  // Reusable dequantized weight buffer [max 1536 * 8960 BF16 = 27.5 MB].
  __nv_bfloat16* w_bf16_ = nullptr;

  // Dynamic activation scratch sized to max_P_.
  int max_p_ = 0;
  float* patches_dev_ = nullptr;    // [P, 1176]
  __nv_bfloat16* patches_bf16_ = nullptr;
  __nv_bfloat16* pos_dev_ = nullptr;// [P, 1536]
  __nv_bfloat16* x_ = nullptr;      // [P, 1536]
  __nv_bfloat16* x_tmp_ = nullptr;  // [P, 1536]
  __nv_bfloat16* h_ = nullptr;      // [P, 1536]
  __nv_bfloat16* q_ = nullptr;      // [P, 1536]
  __nv_bfloat16* k_ = nullptr;      // [P, 1536]
  __nv_bfloat16* v_ = nullptr;      // [P, 1536]
  __nv_bfloat16* attn_ = nullptr;   // [P, 1536]
  __nv_bfloat16* mlp_ = nullptr;    // [P, 8960]
  __nv_bfloat16* x_ds_ = nullptr;   // [P/4, 6144]
  __nv_bfloat16* ad_a_ = nullptr;   // [P/4, 4096]
  __nv_bfloat16* ad_b_ = nullptr;   // [P/4, 4096]
  float* cos_dev_ = nullptr;        // [P, 48]
  float* sin_dev_ = nullptr;        // [P, 48]
  int32_t* perm_dev_ = nullptr;     // [P]
  int32_t* inv_perm_dev_ = nullptr; // [P]
  int32_t* pix_perm_dev_ = nullptr; // [P]
  int32_t* seg_dev_ = nullptr;      // [2 * P] (start, end) per token? Actually [2 * max_segs]
  size_t scratch_bytes_ = 0;
};

}  // namespace glimmer::cuda
