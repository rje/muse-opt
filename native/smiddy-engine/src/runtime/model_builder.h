#pragma once

#include "runtime/context.h"

#include <memory>

namespace smiddy::runtime {

std::unique_ptr<RuntimeContext> build_runtime(
    WeightArchive&& archive,
    const ModelConfig& mc,
    const SmiddyEngineConfig* cfg,
    char* err_buf,
    size_t err_cap);

}  // namespace smiddy::runtime
