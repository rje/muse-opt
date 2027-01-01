#pragma once

#include "runtime/types.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace smiddy::runtime {

struct RuntimeContext;

// Host-mmap FP8 E4M3 / BF16 Per-Layer Embedding (PLE) hashed n-gram module for Qwen4.
// Keeps the 20.5 GB n-gram table strictly in host mmap (0 GPU VRAM) and runs gating +
// dilated depthwise causal Conv1D on GPU.
struct PleNgramModule {
  bool enabled = false;
  int hc_count = 4;
  int H = 0;
  int ple_embed_dim = 0;
  int ngram_size = 3;
  int context_len = 2;
  int heads_per_ngram = 8;
  int ngram_heads = 16;
  int head_dim = 128;
  int conv_k = 4;
  int conv_dilation = 3;
  int conv_state_len = 9;
  int32_t eos_token_id = 248044;

  // Host-side hash metadata & mmap shard pointers (zero GPU VRAM).
  std::vector<int64_t> multipliers;
  std::vector<int64_t> head_vocab_sizes;
  std::vector<int64_t> head_offsets;
  struct ShardView {
    const uint8_t* data = nullptr;
    bool is_fp8 = true;
    float scale = 1.0f;
    int64_t rows = 0;
    int64_t row_start = 0;
    size_t archive_shard_idx = 0;
    uint64_t file_offset = 0;
    uint16_t bf16_lut[256] = {};
  };
  std::vector<ShardView> shards;
  bool streaming = false;
  struct DiskStreamer;
  std::unique_ptr<DiskStreamer> disk_streamer;
  struct PrefaultWorker {
    std::atomic<bool> stop{false};
    std::vector<std::thread> ths;
    ~PrefaultWorker() {
      stop.store(true, std::memory_order_relaxed);
      for (auto& th : ths) {
        if (th.joinable()) th.join();
      }
    }
  };
  std::unique_ptr<PrefaultWorker> prefault_worker;
  float fp8_lut[256] = {};
  std::vector<int32_t> prev_tokens;
  std::vector<int32_t> verify_toks;
  __nv_bfloat16* h_ple_pin = nullptr;

  // GPU-resident PLE projections, norms, conv weight, and O(1) conv state.
  LinearProj key_proj;
  LinearProj value_proj;
  __nv_bfloat16* norm_key = nullptr;
  __nv_bfloat16* norm_query = nullptr;
  __nv_bfloat16* norm_conv = nullptr;
  __nv_bfloat16* conv1d_w = nullptr;     // [hc*H, conv_k]
  __nv_bfloat16* conv_state = nullptr;   // [conv_state_len, hc*H]
  __nv_bfloat16* verify_conv_in = nullptr;  // [kMaxVerifyM, hc*H] (spec verify rollback)

  bool load(
      const WeightArchive& ar,
      const std::string& layer_pfx,
      const ModelConfig& mc,
      int chunk_m,
      uint64_t reserve_bytes,
      uint64_t* resident_bytes,
      uint64_t* offloaded_bytes,
      uint64_t* max_stage_b,
      uint64_t* max_stage_s,
      uint64_t* max_stage_bf16,
      cudaStream_t st,
      char* err_buf,
      size_t err_cap);

  void finalize_storage_mode(const WeightArchive& ar);
  PleNgramModule();
  ~PleNgramModule();
  PleNgramModule(PleNgramModule&&) noexcept;
  PleNgramModule& operator=(PleNgramModule&&) noexcept;
  PleNgramModule(const PleNgramModule&) = delete;
  PleNgramModule& operator=(const PleNgramModule&) = delete;
  void free_all();
  void reset_state(cudaStream_t st);
  size_t state_bytes() const;
  cudaError_t save_state_to_host(void* dst, std::vector<int32_t>& out_prev, cudaStream_t st) const;
  cudaError_t load_state_from_host(const void* src, const std::vector<int32_t>& in_prev, cudaStream_t st);

  // Hoisted host-side n-gram hash + gather + async H2D into ctx.ple_emb_buf.
  // Safe to call before CUDA graph capture/launch.
  cudaError_t prepare_host_cpu(
      RuntimeContext& ctx,
      const int32_t* host_toks,
      int M);
  cudaError_t upload_host_async(
      RuntimeContext& ctx,
      int M);
  cudaError_t prepare_host(
      RuntimeContext& ctx,
      const int32_t* host_toks,
      int M);

  // Pure-GPU gating + dilated causal Conv1D reading ctx.ple_emb_buf (CUDA-graph-capturable).
  cudaError_t run_gpu(
      RuntimeContext& ctx,
      int M,
      __nv_bfloat16* x_hc);

  cudaError_t run(
      RuntimeContext& ctx,
      const int32_t* host_toks,
      int M,
      __nv_bfloat16* x_hc);

  cudaError_t commit_verify_host(int n_commit);
  cudaError_t commit_verify_gpu(RuntimeContext& ctx, int n_commit);
  cudaError_t commit_verify(
      RuntimeContext& ctx,
      int n_commit);
};

}  // namespace smiddy::runtime
