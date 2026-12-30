#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace smiddy::cpu {

// Persistent low-latency thread pool with brief spin-wait before parking so
// consecutive offloaded transformer layers wake in microseconds.
class CpuThreadPool {
 public:
  explicit CpuThreadPool(int n_threads = 0);
  ~CpuThreadPool();

  CpuThreadPool(const CpuThreadPool&) = delete;
  CpuThreadPool& operator=(const CpuThreadPool&) = delete;

  int num_threads() const { return n_threads_; }

  // Runs fn(begin, end) over [0, n_items) partitioned across threads (caller executes chunk 0).
  void parallel_for(int n_items, int grain, const std::function<void(int, int)>& fn);

 private:
  void worker_loop(int tid);

  int n_threads_ = 1;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::atomic<uint64_t> gen_{0};
  std::atomic<int> remaining_{0};
  std::atomic<bool> stop_{false};

  int cur_n_items_ = 0;
  int cur_grain_ = 1;
  const std::function<void(int, int)>* cur_fn_ = nullptr;
};

// Default CPU thread count honoring SMIDDY_CPU_THREADS (capped at 24 when unset).
int default_cpu_threads();

// Round-to-nearest-even BF16 <-> FP32 conversion helpers.
void bf16_to_f32(const uint16_t* src, float* dst, int n);
void f32_to_bf16(const float* src, uint16_t* dst, int n);

// Exact ModelOpt NVFP4 (row-major FP4 E2M1, low nibble=even k, high nibble=odd k,
// FP8 E4M3 group-16 scale, FP32 per-tensor scale_2) single-token GEMV:
//   y[n] = (sum_k x[k] * w[n, k])
void nvfp4_gemv_f32(
    CpuThreadPool& pool,
    const float* x_f32,
    const uint8_t* b_raw,
    const uint8_t* s_raw,
    float w_pts,
    float* y_f32,
    int N,
    int K);

// Batched NVFP4 GEMM for small speculative verify batches (1 <= M <= 9):
//   x_f32: [M, K] row-major, y_f32: [M, N] row-major.
// Dequantizes each weight block ONCE across all M tokens.
void nvfp4_gemv_batch_f32(
    CpuThreadPool& pool,
    const float* x_f32,
    int M,
    const uint8_t* b_raw,
    const uint8_t* s_raw,
    float w_pts,
    float* y_f32,
    int N,
    int K);

// Fused dense MLP on CPU for offloaded NVFP4 layers (single PCIe round-trip per layer):
//   mid[n] = act(dot(gate[n], x)) * dot(up[n], x)
//   y[h]   = dot(down[h], mid)
void nvfp4_dense_mlp_f32(
    CpuThreadPool& pool,
    const float* x_f32,
    const uint8_t* gate_b,
    const uint8_t* gate_s,
    float gate_pts,
    const uint8_t* up_b,
    const uint8_t* up_s,
    float up_pts,
    const uint8_t* down_b,
    const uint8_t* down_s,
    float down_pts,
    float* mid_f32,
    float* y_f32,
    int H,
    int FFN,
    bool use_geglu);

// Batched fused dense MLP on CPU (1 <= M <= 9) for speculative verify:
// reads gate/up/down weights from DRAM ONCE for all M tokens!
// `mid_f32` must hold at least `M * FFN` floats.
void nvfp4_dense_mlp_batch_f32(
    CpuThreadPool& pool,
    const float* x_f32,
    int M,
    const uint8_t* gate_b,
    const uint8_t* gate_s,
    float gate_pts,
    const uint8_t* up_b,
    const uint8_t* up_s,
    float up_pts,
    const uint8_t* down_b,
    const uint8_t* down_s,
    float down_pts,
    float* mid_f32,
    float* y_f32,
    int H,
    int FFN,
    bool use_geglu);

struct MoeCpuExpertDesc {
  const uint8_t* gate_b = nullptr;
  const uint8_t* gate_s = nullptr;
  float gate_pts = 0.0f;
  const uint8_t* up_b = nullptr;
  const uint8_t* up_s = nullptr;
  float up_pts = 0.0f;
  const uint8_t* down_b = nullptr;
  const uint8_t* down_s = nullptr;
  float down_pts = 0.0f;
  float router_weight = 0.0f;
};

// Executes `num_misses` missed MoE experts on CPU and accumulates their weighted sum into y_f32[H].
// `mid_bufs` must point to at least `num_misses * moe_ffn` floats.
void nvfp4_moe_misses_f32(
    CpuThreadPool& pool,
    const float* x_f32,
    int num_misses,
    const MoeCpuExpertDesc* descs,
    float* mid_bufs,
    float* y_f32,
    int H,
    int moe_ffn,
    bool use_geglu);

}  // namespace smiddy::cpu
