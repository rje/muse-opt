#pragma once

#include "runtime/context.h"

#include <memory>

namespace smiddy::runtime {

struct StageBuildOptions {
  int device_id = 0;
  int li_begin = 0;
  int li_end = -1;
  bool is_first_stage = true;
  bool is_last_stage = true;
  int chunk_m_override = 0;
  int tp_rank = 0;
  int tp_size = 1;
};

std::unique_ptr<RuntimeContext> build_runtime(
    const WeightArchive& archive,
    const ModelConfig& mc,
    const SmiddyEngineConfig* cfg,
    const StageBuildOptions& opt,
    char* err_buf,
    size_t err_cap);

}  // namespace smiddy::runtime
