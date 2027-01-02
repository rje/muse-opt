#pragma once

#include "runtime/types.h"

#include <memory>
#include <vector>

namespace smiddy::runtime {

struct CompiledLayer;
struct RuntimeContext;

struct TargetDraftContext {
  const ModelConfig* mc = nullptr;
  RuntimeContext* rctx = nullptr;
  cudaStream_t stream = nullptr;
  bool use_i8_kv = false;
  int kv_mode = 0;  // 0=bf16, 1=i8, 2=q4
  int32_t* d_toks = nullptr;
  const __nv_bfloat16* embed_tokens = nullptr;
  const __nv_bfloat16* h_embed_mmap = nullptr;
  const float* h_embed_mmap_f32 = nullptr;
  const std::vector<CompiledLayer>* layers = nullptr;

  KvLayerView kv_layer(int li) const;
  cudaError_t run_target_lm_head(
      const __nv_bfloat16* h_in,
      __nv_bfloat16* logits_out,
      int M) const;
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
  virtual void on_generate_begin(int n_prompt, cudaStream_t stream) {
    on_generate_begin(n_prompt, 0, stream);
  }
  virtual void on_generate_begin(int n_prompt, int reused_len, cudaStream_t stream) {
    (void)n_prompt; (void)reused_len; (void)stream;
  }
  virtual bool can_reuse_prefix(int reused_len) const {
    (void)reused_len;
    return true;
  }
  virtual int max_reusable_prefix(int max_lcp) const {
    return can_reuse_prefix(max_lcp) ? max_lcp : 0;
  }
  virtual bool has_ring_layers() const { return false; }
  virtual bool has_host_kv() const { return false; }
  virtual bool can_reuse_host_slot(
      int reused_len, int slot_cached_len, int slot_dirty_len) const {
    (void)reused_len; (void)slot_cached_len; (void)slot_dirty_len;
    return true;
  }
  virtual size_t host_slot_bytes() const { return 0; }
  virtual bool save_host_slot(
      std::vector<uint8_t>& out_kv,
      int* out_cached_len,
      int* out_dirty_len,
      int* out_snap_pos,
      std::vector<std::vector<uint8_t>>& out_snap_k,
      std::vector<std::vector<uint8_t>>& out_snap_v,
      cudaStream_t stream) const {
    (void)out_kv; (void)out_snap_k; (void)out_snap_v; (void)stream;
    if (out_cached_len) *out_cached_len = 0;
    if (out_dirty_len) *out_dirty_len = 0;
    if (out_snap_pos) *out_snap_pos = 0;
    return true;
  }
  virtual bool restore_host_slot(
      const std::vector<uint8_t>& in_kv,
      int cached_len,
      int dirty_len,
      int snap_pos,
      const std::vector<std::vector<uint8_t>>& snap_k,
      const std::vector<std::vector<uint8_t>>& snap_v,
      cudaStream_t stream) {
    (void)in_kv; (void)cached_len; (void)dirty_len;
    (void)snap_pos; (void)snap_k; (void)snap_v; (void)stream;
    return true;
  }
  virtual bool save_prefix_snapshot(int pos, cudaStream_t stream) {
    (void)pos; (void)stream;
    return true;
  }
  virtual bool restore_prefix_snapshot(int pos, cudaStream_t stream) {
    (void)pos; (void)stream;
    return true;
  }
  virtual bool needs_layer_taps() const { return false; }
  virtual bool wants_tap(int tap_id) const { (void)tap_id; return false; }
  virtual cudaError_t on_layer_output(
      int tap_id,
      const __nv_bfloat16* d_x,
      int M,
      int start_pos,
      int hidden_size,
      cudaStream_t stream) {
    (void)tap_id; (void)d_x; (void)M; (void)start_pos; (void)hidden_size; (void)stream;
    return cudaSuccess;
  }
  virtual cudaError_t on_prefill_chunk_done(
      int M, int start_pos, cudaStream_t stream) {
    (void)M; (void)start_pos; (void)stream;
    return cudaSuccess;
  }
  virtual cudaError_t on_verify_commit(
      int n_committed,
      int start_pos,
      const __nv_bfloat16* d_h_last_accepted,
      int hidden_size,
      cudaStream_t stream) {
    (void)n_committed; (void)start_pos;
    return seed_hidden(d_h_last_accepted, hidden_size, stream);
  }
  virtual cudaError_t seed_hidden(
      const __nv_bfloat16* d_h, int hidden_size, cudaStream_t stream) = 0;
  virtual cudaError_t draft_tokens(
      TargetDraftContext& tctx,
      int32_t last_tok,
      int kv_len,
      int k_step,
      int32_t* draft_toks_out) = 0;
};

// Companion drafter factory (Gemma 4 MTP assistant & DFlash drafters register here).
std::unique_ptr<IDrafter> try_load_companion_drafter(
    const char* model_path,
    const ModelConfig& mc,
    const std::vector<CompiledLayer>& layers,
    int max_verify_m,
    int max_ctx,
    int chunk_m,
    cudaStream_t stream,
    uint64_t* resident_bytes,
    char* err_buf,
    size_t err_cap,
    int li_begin = 0,
    int tp_size = 1);

}  // namespace smiddy::runtime
