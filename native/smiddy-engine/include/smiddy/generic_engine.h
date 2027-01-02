#pragma once

#include "smiddy/smiddy_engine_c.h"
#include "smiddy/weight_archive.h"

#include <cstddef>
#include <cstdint>

namespace smiddy {

// Clean, self-contained CUDA runtime for non-Glimmer architectures (starting with
// Gemma 4 `gemma4_text` / `gemma4`), built on top of `generic_ops.cu` and `marlin_sm120.cu`.
// Glimmer 1.5's specialized `engine.cpp` fast path remains 100% untouched.
class GenericEngine {
 public:
  ~GenericEngine();

  static GenericEngine* create(
      WeightArchive&& archive,
      const ModelConfig& mc,
      const SmiddyEngineConfig* cfg,
      char* err_buf,
      size_t err_cap,
      const int32_t* gpu_devices = nullptr,
      const int32_t* gpu_layer_counts = nullptr,
      int32_t n_gpus = 0);

  int32_t generate(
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

  void set_kv_ram_mb(size_t max_mb);

 private:
  struct Impl;
  Impl* impl_ = nullptr;
};

}  // namespace smiddy
