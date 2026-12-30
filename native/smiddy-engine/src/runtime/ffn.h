#pragma once

#include "runtime/types.h"

namespace smiddy::runtime {

struct RuntimeContext;

struct DenseMlp {
  bool enabled = false;
  bool has_fused_gate_up = false;
  int ffn_dim_override = 0;  // 0 => ctx.mc.ffn_dim (used for shared_expert)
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
      const LinearProj* next_layer_pf,
      __nv_bfloat16* out_override = nullptr) const;
};

struct DenseMlp;
cudaError_t start_prefill_cold_prefetch(
    RuntimeContext& ctx,
    int li,
    int slot);

struct RoutedMoeMlp {
  MoEBlock moe;

  void free_all();
  bool enabled() const { return moe.enabled; }
  bool has_offloaded_weights() const { return moe.offloaded; }
  bool has_sync_moe() const { return moe.enabled && !moe.is_nvfp4; }

  cudaError_t run_router_d2h(
      RuntimeContext& ctx,
      int M,
      const LinearProj* shared_gate_opt = nullptr) const;

  cudaError_t run(
      RuntimeContext& ctx,
      int li,
      int M,
      const DenseMlp* shared_overlap = nullptr,
      const LinearProj* shared_gate_overlap = nullptr,
      bool* shared_ran_out = nullptr,
      bool skip_router_d2h = false,
      int next_prefill_li = -1,
      bool* shared_added_out = nullptr,
      bool* shared_gate_done_inout = nullptr) const;
};

struct ChannelMixer {
  DenseMlp dense;
  RoutedMoeMlp moe;
  DenseMlp shared_expert;
  LinearProj shared_expert_gate;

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
      const LinearProj* next_layer_pf,
      bool skip_router_d2h = false,
      int next_prefill_li = -1,
      bool shared_gate_done = false) const;
};

}  // namespace smiddy::runtime
