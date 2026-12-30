#pragma once

#include "runtime/types.h"

namespace smiddy::runtime {

struct RuntimeContext;

struct DenseMlp {
  bool enabled = false;
  bool has_fused_gate_up = false;
  LinearProj gate_up_proj;
  LinearProj gate_proj;
  LinearProj up_proj;
  LinearProj down_proj;

  void free_all();
  bool has_offloaded_weights() const;
  const LinearProj* first_offloaded_nvfp4() const;

  cudaError_t run(
      RuntimeContext& ctx,
      int M,
      DensePrefetchState& pf,
      const LinearProj* next_layer_pf) const;
};

struct RoutedMoeMlp {
  MoEBlock moe;

  void free_all();
  bool enabled() const { return moe.enabled; }
  bool has_offloaded_weights() const { return moe.offloaded; }
  bool has_sync_moe() const { return moe.enabled && !moe.is_nvfp4; }

  cudaError_t run(
      RuntimeContext& ctx,
      int li,
      int M) const;
};

struct ChannelMixer {
  DenseMlp dense;
  RoutedMoeMlp moe;

  void free_all();
  bool has_offloaded_weights() const;
  bool has_offloaded_dense_weights() const;
  bool has_sync_moe() const;
  const LinearProj* first_offloaded_dense_nvfp4() const;

  cudaError_t run(
      RuntimeContext& ctx,
      int li,
      int M,
      DensePrefetchState& pf,
      const LinearProj* next_layer_pf) const;
};

}  // namespace smiddy::runtime
