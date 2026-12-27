#include "glimmer/marlin_sm120.h"
#include "glimmer/ptd_loader.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK_CUDA(expr)                                                        \
  do {                                                                          \
    cudaError_t _e = (expr);                                                    \
    if (_e != cudaSuccess) {                                                    \
      std::fprintf(stderr, "CUDA ERROR %s at %s:%d: %s\n", #expr, __FILE__,     \
                   __LINE__, cudaGetErrorString(_e));                           \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

struct PackedWeight {
  uint8_t* b = nullptr;
  uint8_t* s = nullptr;
  float* w_pts = nullptr;
  float* a_gs = nullptr;
  int N = 0;
  int K = 0;
};

static PackedWeight load_and_repack(
    const glimmer::PtdArchive& ptd,
    const std::string& prefix,
    int N,
    int K,
    glimmer::cuda::MarlinMode mode,
    bool interleave_gate_up,
    bool has_act_gs,
    cudaStream_t stream,
    float* repack_ms_accum) {
  std::string err;
  uint64_t q_bytes = static_cast<uint64_t>(N) * (K / 2);
  uint64_t s_bytes = static_cast<uint64_t>(N) * (K / 16);
  const uint8_t* q_host = ptd.require_tensor(prefix + ".parametrizations.weight.original0", q_bytes, &err);
  if (!q_host) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }
  const uint8_t* s_host = ptd.require_tensor(prefix + ".parametrizations.weight.original1", s_bytes, &err);
  if (!s_host) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }
  const uint8_t* wpts_host = ptd.require_tensor(prefix + ".parametrizations.weight.original2", 4, &err);
  if (!wpts_host) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }

  uint8_t *q_dev = nullptr, *s_dev = nullptr;
  PackedWeight pw;
  pw.N = N;
  pw.K = K;
  CHECK_CUDA(cudaMalloc(&q_dev, q_bytes));
  CHECK_CUDA(cudaMalloc(&s_dev, s_bytes));
  CHECK_CUDA(cudaMalloc(&pw.b, q_bytes));
  CHECK_CUDA(cudaMalloc(&pw.s, s_bytes));
  CHECK_CUDA(cudaMalloc(&pw.w_pts, sizeof(float)));

  CHECK_CUDA(cudaMemcpyAsync(q_dev, q_host, q_bytes, cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(s_dev, s_host, s_bytes, cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(pw.w_pts, wpts_host, sizeof(float), cudaMemcpyHostToDevice, stream));

  if (has_act_gs) {
    const uint8_t* ags_raw = ptd.require_tensor(prefix + ".parametrizations.weight.original3", 4, &err);
    if (!ags_raw) { std::fprintf(stderr, "ERROR: %s\n", err.c_str()); std::exit(1); }
    float raw_val = *reinterpret_cast<const float*>(ags_raw);
    float inv_gs = 1.0f / raw_val;
    CHECK_CUDA(cudaMalloc(&pw.a_gs, sizeof(float)));
    CHECK_CUDA(cudaMemcpyAsync(pw.a_gs, &inv_gs, sizeof(float), cudaMemcpyHostToDevice, stream));
  }

  cudaEvent_t ev0, ev1;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));
  CHECK_CUDA(cudaEventRecord(ev0, stream));
  CHECK_CUDA(glimmer::cuda::marlin_repack_nvfp4(
      q_dev, s_dev, pw.b, pw.s, N, K, mode, interleave_gate_up, stream));
  CHECK_CUDA(cudaEventRecord(ev1, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
  *repack_ms_accum += ms;
  CHECK_CUDA(cudaEventDestroy(ev0));
  CHECK_CUDA(cudaEventDestroy(ev1));
  CHECK_CUDA(cudaFree(q_dev));
  CHECK_CUDA(cudaFree(s_dev));
  return pw;
}

static void free_pw(PackedWeight& pw) {
  if (pw.b) cudaFree(pw.b);
  if (pw.s) cudaFree(pw.s);
  if (pw.w_pts) cudaFree(pw.w_pts);
  if (pw.a_gs) cudaFree(pw.a_gs);
  pw = {};
}

static void run_chain(
    int M, int K, int F, int N_QKV, int N_O, int reps, bool use_pdl,
    const __nv_bfloat16* x_in, const __nv_bfloat16* res_in,
    const float* norm_qkv, const float* norm_mlp,
    const PackedWeight& w_qkv, const PackedWeight& w_o,
    const PackedWeight& w_gu, const PackedWeight& w_down,
    __nv_bfloat16* res_buf, __nv_fp8_e4m3* a_fp8, float* a_fp8_sc,
    __nv_bfloat16* qkv_out, __nv_bfloat16* o_out,
    uint8_t* a_fp4, uint8_t* a_fp4_sc,
    uint8_t* mid_fp4, uint8_t* mid_fp4_sc,
    __nv_bfloat16* mlp_out,
    cudaStream_t stream,
    const char* label,
    std::vector<float>* check_out) {
  glimmer::cuda::set_marlin_pdl_enabled(use_pdl);

  auto emit_one = [&]() {
    CHECK_CUDA(glimmer::cuda::marlin_res_rmsnorm_to_fp8(
        x_in, res_in, norm_qkv, true, 1e-5f, res_buf, a_fp8, a_fp8_sc, M, K, stream));
    CHECK_CUDA(glimmer::cuda::marlin_w4a8_linear(
        a_fp8, a_fp8_sc,
        reinterpret_cast<const uint4*>(w_qkv.b), reinterpret_cast<const uint4*>(w_qkv.s),
        w_qkv.w_pts, false, qkv_out, M, N_QKV, K, stream));
    CHECK_CUDA(glimmer::cuda::marlin_w4a16_linear(
        qkv_out,
        reinterpret_cast<const uint4*>(w_o.b), reinterpret_cast<const uint4*>(w_o.s),
        w_o.w_pts, false, o_out, M, K, N_O, stream));
    CHECK_CUDA(glimmer::cuda::marlin_res_rmsnorm_to_nvfp4(
        o_out, res_buf, norm_mlp, true, 1e-5f, w_gu.a_gs, res_buf, a_fp4, a_fp4_sc, M, K, stream));
    CHECK_CUDA(glimmer::cuda::marlin_w4a4_gate_up_swiglu_nvfp4(
        a_fp4, a_fp4_sc, w_gu.a_gs,
        reinterpret_cast<const uint4*>(w_gu.b), reinterpret_cast<const uint4*>(w_gu.s),
        w_gu.w_pts, false, w_down.a_gs, mid_fp4, mid_fp4_sc, M, F, K, stream));
    CHECK_CUDA(glimmer::cuda::marlin_w4a4_linear(
        mid_fp4, mid_fp4_sc, w_down.a_gs,
        reinterpret_cast<const uint4*>(w_down.b), reinterpret_cast<const uint4*>(w_down.s),
        w_down.w_pts, false, mlp_out, M, K, F, stream));
  };

  // Warmup & capture 52 chained layer replays in a single CUDA Graph (mimicking 52-layer forward).
  emit_one();
  CHECK_CUDA(cudaStreamSynchronize(stream));

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < 52; ++i) emit_one();
  CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
  CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

  for (int w = 0; w < 5; ++w) CHECK_CUDA(cudaGraphLaunch(exec, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  cudaEvent_t ev0, ev1;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));
  CHECK_CUDA(cudaEventRecord(ev0, stream));
  for (int r = 0; r < reps; ++r) {
    CHECK_CUDA(cudaGraphLaunch(exec, stream));
  }
  CHECK_CUDA(cudaEventRecord(ev1, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  float total_ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&total_ms, ev0, ev1));
  float per_graph_ms = total_ms / static_cast<float>(reps);
  float per_layer_us = per_graph_ms * 1000.0f / 52.0f;

  // Read back mlp_out sample for PDL vs non-PDL bit-exactness check.
  std::vector<__nv_bfloat16> host_out(static_cast<size_t>(M) * K);
  CHECK_CUDA(cudaMemcpy(host_out.data(), mlp_out, host_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  check_out->resize(host_out.size());
  bool all_finite = true;
  for (size_t i = 0; i < host_out.size(); ++i) {
    float v = __bfloat162float(host_out[i]);
    if (!std::isfinite(v)) all_finite = false;
    (*check_out)[i] = v;
  }

  std::printf("  [%s M=%2d pdl=%d] 52-layer graph: %.3f ms  (%.2f us/layer)  finite=%d\n",
              label, M, use_pdl ? 1 : 0, per_graph_ms, per_layer_us, all_finite ? 1 : 0);

  CHECK_CUDA(cudaEventDestroy(ev0));
  CHECK_CUDA(cudaEventDestroy(ev1));
  CHECK_CUDA(cudaGraphExecDestroy(exec));
  CHECK_CUDA(cudaGraphDestroy(graph));
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <path/to/aoti_cuda_blob.ptd>\n", argv[0]);
    return 2;
  }
  std::string ptd_path = argv[1];
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("GPU: %s (sm_%d%d, %.2f GiB)\n",
              prop.name, prop.major, prop.minor,
              static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

  glimmer::PtdArchive ptd;
  std::string err;
  if (!ptd.open(ptd_path, &err)) {
    std::fprintf(stderr, "ERROR opening .ptd: %s\n", err.c_str());
    return 1;
  }

  constexpr int K = 6656;
  constexpr int F = 19968;
  constexpr int N_QKV = 8704;
  constexpr int N_O = 4096;
  constexpr int MAX_M = 32;

  cudaStream_t stream = nullptr;
  CHECK_CUDA(cudaStreamCreate(&stream));
  CHECK_CUDA(glimmer::cuda::init_marlin_scratch(0, stream));

  float repack_ms = 0.0f;
  auto w_qkv = load_and_repack(ptd, "layers.0.self_attn.qkv_proj", N_QKV, K, glimmer::cuda::MarlinMode::W4A8, false, false, stream, &repack_ms);
  auto w_o = load_and_repack(ptd, "layers.0.self_attn.o_proj", K, N_O, glimmer::cuda::MarlinMode::W4A16, false, false, stream, &repack_ms);
  auto w_gu = load_and_repack(ptd, "layers.0.mlp.gate_up_proj", 2 * F, K, glimmer::cuda::MarlinMode::W4A4, true, true, stream, &repack_ms);
  auto w_down = load_and_repack(ptd, "layers.0.mlp.down_proj", K, F, glimmer::cuda::MarlinMode::W4A4, false, true, stream, &repack_ms);

  uint64_t l0_bytes = static_cast<uint64_t>(N_QKV) * K / 2 + static_cast<uint64_t>(K) * N_O / 2 +
                      static_cast<uint64_t>(2 * F) * K / 2 + static_cast<uint64_t>(K) * F / 2;
  std::printf("Repacked real layer 0 (%.1f MB codes) on GPU in %.3f ms (est 52 layers: %.1f ms)\n",
              static_cast<double>(l0_bytes) / (1024.0 * 1024.0), repack_ms, repack_ms * 52.0f);

  std::string nerr;
  const uint8_t* nq_host = ptd.require_tensor("layers.0.self_attn.qkv_proj_norm.weight", K * 4, &nerr);
  const uint8_t* nm_host = ptd.require_tensor("layers.0.mlp.norm.weight", K * 4, &nerr);
  if (!nq_host || !nm_host) { std::fprintf(stderr, "ERROR: %s\n", nerr.c_str()); return 1; }

  float *norm_qkv = nullptr, *norm_mlp = nullptr;
  CHECK_CUDA(cudaMalloc(&norm_qkv, K * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&norm_mlp, K * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(norm_qkv, nq_host, K * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(norm_mlp, nm_host, K * sizeof(float), cudaMemcpyHostToDevice));

  std::vector<__nv_bfloat16> h_x(MAX_M * K), h_r(MAX_M * K);
  for (int i = 0; i < MAX_M * K; ++i) {
    h_x[i] = __float2bfloat16(std::sin(static_cast<float>(i) * 0.013f) * 0.5f);
    h_r[i] = __float2bfloat16(std::cos(static_cast<float>(i) * 0.007f) * 0.5f);
  }
  __nv_bfloat16 *x_in, *res_in, *res_buf, *qkv_out, *o_out, *mlp_out;
  __nv_fp8_e4m3* a_fp8;
  float* a_fp8_sc;
  uint8_t *a_fp4, *a_fp4_sc, *mid_fp4, *mid_fp4_sc;
  CHECK_CUDA(cudaMalloc(&x_in, MAX_M * K * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&res_in, MAX_M * K * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&res_buf, MAX_M * K * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&qkv_out, MAX_M * N_QKV * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&o_out, MAX_M * K * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&mlp_out, MAX_M * K * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&a_fp8, MAX_M * K));
  CHECK_CUDA(cudaMalloc(&a_fp8_sc, MAX_M * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&a_fp4, MAX_M * (K / 2)));
  CHECK_CUDA(cudaMalloc(&a_fp4_sc, MAX_M * (K / 16)));
  CHECK_CUDA(cudaMalloc(&mid_fp4, MAX_M * (F / 2)));
  CHECK_CUDA(cudaMalloc(&mid_fp4_sc, MAX_M * (F / 16)));
  CHECK_CUDA(cudaMemcpy(x_in, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(res_in, h_r.data(), h_r.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  std::printf("NOTE: Single-layer weights looped 52x (231 MB > 64 MB L2, streams DRAM).\n");
  // Per-kernel latency & achieved DRAM bandwidth breakdown (M=16 & M=32).
  auto time_op = [&](const char* name, double weight_mb, auto&& fn) {
    constexpr int kWarm = 10;
    constexpr int kIters = 100;
    for (int i = 0; i < kWarm; ++i) fn();
    CHECK_CUDA(cudaStreamSynchronize(stream));
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    CHECK_CUDA(cudaEventRecord(e0, stream));
    for (int i = 0; i < kIters; ++i) fn();
    CHECK_CUDA(cudaEventRecord(e1, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    double us = (ms * 1000.0) / kIters;
    double gbs = (weight_mb > 0.0) ? (weight_mb / (us / 1e6) / 1024.0) : 0.0;
    std::printf("    %-26s  %7.2f us   %6.1f MB   %6.1f GB/s\n", name, us, weight_mb, gbs);
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
  };

  for (int M : {16, 32}) {
    std::printf("\n--- Per-kernel breakdown (M=%d, RTX 5080 peak ~960 GB/s) ---\n", M);
    glimmer::cuda::set_marlin_pdl_enabled(false);
    // Include NVFP4 codes + E4M3 block scales (weight_bytes = N*K/2 + N*K/16).
    auto wmb = [](double n, double k) { return (n * k * 0.5625) / (1024.0 * 1024.0); };
    time_op("res_rmsnorm_to_fp8", (M * K * 4.0) / (1024.0 * 1024.0), [&]() {
      CHECK_CUDA(glimmer::cuda::marlin_res_rmsnorm_to_fp8(
          x_in, res_in, norm_qkv, true, 1e-5f, res_buf, a_fp8, a_fp8_sc, M, K, stream));
    });
    time_op("w4a8_qkv (8704x6656)", wmb(N_QKV, K), [&]() {
      CHECK_CUDA(glimmer::cuda::marlin_w4a8_linear(
          a_fp8, a_fp8_sc, reinterpret_cast<const uint4*>(w_qkv.b),
          reinterpret_cast<const uint4*>(w_qkv.s), w_qkv.w_pts, false, qkv_out, M, N_QKV, K, stream));
    });
    time_op("w4a16_o_proj (6656x4096)", wmb(K, N_O), [&]() {
      CHECK_CUDA(glimmer::cuda::marlin_w4a16_linear(
          qkv_out, reinterpret_cast<const uint4*>(w_o.b),
          reinterpret_cast<const uint4*>(w_o.s), w_o.w_pts, false, o_out, M, K, N_O, stream));
    });
    time_op("res_rmsnorm_to_nvfp4", (M * K * 4.0) / (1024.0 * 1024.0), [&]() {
      CHECK_CUDA(glimmer::cuda::marlin_res_rmsnorm_to_nvfp4(
          o_out, res_buf, norm_mlp, true, 1e-5f, w_gu.a_gs, res_buf, a_fp4, a_fp4_sc, M, K, stream));
    });
    time_op("w4a4_gate_up_swi (2FxK)", wmb(2 * F, K), [&]() {
      CHECK_CUDA(glimmer::cuda::marlin_w4a4_gate_up_swiglu_nvfp4(
          a_fp4, a_fp4_sc, w_gu.a_gs, reinterpret_cast<const uint4*>(w_gu.b),
          reinterpret_cast<const uint4*>(w_gu.s), w_gu.w_pts, false, w_down.a_gs, mid_fp4, mid_fp4_sc, M, F, K, stream));
    });
    time_op("w4a4_down (6656x19968)", wmb(K, F), [&]() {
      CHECK_CUDA(glimmer::cuda::marlin_w4a4_linear(
          mid_fp4, mid_fp4_sc, w_down.a_gs, reinterpret_cast<const uint4*>(w_down.b),
          reinterpret_cast<const uint4*>(w_down.s), w_down.w_pts, false, mlp_out, M, K, F, stream));
    });

    std::vector<float> ref_off, ref_on;
    run_chain(M, K, F, N_QKV, N_O, 40, false, x_in, res_in, norm_qkv, norm_mlp,
              w_qkv, w_o, w_gu, w_down, res_buf, a_fp8, a_fp8_sc, qkv_out, o_out,
              a_fp4, a_fp4_sc, mid_fp4, mid_fp4_sc, mlp_out, stream, "L0x52", &ref_off);
    run_chain(M, K, F, N_QKV, N_O, 40, true, x_in, res_in, norm_qkv, norm_mlp,
              w_qkv, w_o, w_gu, w_down, res_buf, a_fp8, a_fp8_sc, qkv_out, o_out,
              a_fp4, a_fp4_sc, mid_fp4, mid_fp4_sc, mlp_out, stream, "L0x52", &ref_on);
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref_off.size(); ++i) {
      max_abs = std::max(max_abs, std::fabs(ref_off[i] - ref_on[i]));
    }
    std::printf("    -> PDL parity M=%d max_abs=%.6f\n", M, max_abs);
  }

  free_pw(w_qkv); free_pw(w_o); free_pw(w_gu); free_pw(w_down);
  cudaFree(norm_qkv); cudaFree(norm_mlp);
  cudaFree(x_in); cudaFree(res_in); cudaFree(res_buf);
  cudaFree(qkv_out); cudaFree(o_out); cudaFree(mlp_out);
  cudaFree(a_fp8); cudaFree(a_fp8_sc);
  cudaFree(a_fp4); cudaFree(a_fp4_sc);
  cudaFree(mid_fp4); cudaFree(mid_fp4_sc);
  cudaStreamDestroy(stream);
  return 0;
}
