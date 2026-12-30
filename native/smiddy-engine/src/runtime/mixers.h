#pragma once

#include "runtime/kv_store.h"
#include "runtime/types.h"

namespace smiddy::runtime {

struct RuntimeContext;

struct AttentionMixer {
  __nv_bfloat16* q_norm = nullptr;
  __nv_bfloat16* k_norm = nullptr;
  float* inv_freq = nullptr;

  bool has_fused_qkv = false;
  LinearProj qkv_proj;
  LinearProj q_proj;
  LinearProj k_proj;
  LinearProj v_proj;
  LinearProj o_proj;
  KvLayerCache kv;

  void free_all();
  bool has_offloaded_weights() const;
  bool has_offloaded_dense_weights() const;

  cudaError_t run(
      RuntimeContext& ctx,
      int M,
      int start_pos,
      const int32_t* d_pos_opt) const;
};

struct SequenceMixer {
  enum class Kind {
    Attention,
    // GatedDeltaNet will plug in here for Qwen4 without changing RuntimeContext or GenericEngine.
  };

  Kind kind = Kind::Attention;
  AttentionMixer attn;

  void free_all();
  bool has_offloaded_weights() const;
  bool has_offloaded_dense_weights() const;

  cudaError_t run(
      RuntimeContext& ctx,
      int M,
      int start_pos,
      const int32_t* d_pos_opt) const;
};

}  // namespace smiddy::runtime
