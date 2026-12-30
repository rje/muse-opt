#pragma once

#include "runtime/types.h"

#include <memory>
#include <vector>

namespace smiddy::runtime {

struct CompiledLayer;

struct TargetDraftContext {
  const ModelConfig* mc = nullptr;
  cudaStream_t stream = nullptr;
  bool use_i8_kv = false;
  int32_t* d_toks = nullptr;
  const __nv_bfloat16* embed_tokens = nullptr;
  const __nv_bfloat16* h_embed_mmap = nullptr;
  const float* h_embed_mmap_f32 = nullptr;
  const std::vector<CompiledLayer>* layers = nullptr;

  KvLayerView kv_layer(int li) const;
};

class IDrafter {
 public:
  virtual ~IDrafter() = default;
  virtual bool enabled() const = 0;
  virtual const char* name() const = 0;
  virtual int draft_k() const = 0;
  virtual int max_verify_m() const = 0;
  virtual uint64_t vram_bytes() const = 0;
  virtual const char* dtype_label() const = 0;
  virtual cudaError_t seed_hidden(
      const __nv_bfloat16* d_h, int hidden_size, cudaStream_t stream) = 0;
  virtual cudaError_t draft_tokens(
      TargetDraftContext& tctx,
      int32_t last_tok,
      int kv_len,
      int k_step,
      int32_t* draft_toks_out) = 0;
};

// Companion drafter factory (Gemma 4 MTP assistant today; DFlash / Qwen4 MTP register here).
std::unique_ptr<IDrafter> try_load_companion_drafter(
    const char* model_path,
    const ModelConfig& mc,
    const std::vector<CompiledLayer>& layers,
    int max_verify_m,
    cudaStream_t stream,
    uint64_t* resident_bytes,
    char* err_buf,
    size_t err_cap);

}  // namespace smiddy::runtime
