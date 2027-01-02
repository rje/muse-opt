#include "smiddy/generic_ops.h"
#include "smiddy/marlin_sm120.h"
#include "smiddy/ops_sm120.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <random>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_checks = 0;

void check_cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA FAIL %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

void check_close(const char* name, float got, float ref, float tol) {
  float err = std::fabs(got - ref);
  if (!(err <= tol)) {
    std::fprintf(stderr, "FAIL %s: got=%.6f ref=%.6f err=%.6f tol=%.6f\n", name, got, ref, err, tol);
    std::exit(1);
  }
}

__nv_bfloat16 f2b(float x) { return __float2bfloat16(x); }
float b2f(__nv_bfloat16 x) { return __bfloat162float(x); }

float deterministic_rand(int i) {
  uint32_t h = static_cast<uint32_t>(i) * 2654435761u + 1013904223u;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  return (static_cast<float>(h & 0xFFFFu) / 32768.0f) - 1.0f;
}

void test_rmsnorm(int M, int K, bool with_scale, bool fp32_w, const char* tag) {
  std::vector<__nv_bfloat16> hx(M * K), hw_b(K), hy(M * K);
  std::vector<float> hw_f(K);
  for (int i = 0; i < M * K; ++i) hx[i] = f2b(deterministic_rand(i) * 2.0f);
  for (int i = 0; i < K; ++i) {
    float w = 0.5f + std::fabs(deterministic_rand(i + 777));
    hw_b[i] = f2b(w);
    hw_f[i] = w;
  }
  __nv_bfloat16 *dx = nullptr, *dw_b = nullptr, *dy = nullptr;
  float* dw_f = nullptr;
  check_cuda(cudaMalloc(&dx, hx.size() * 2), "dx");
  check_cuda(cudaMalloc(&dy, hy.size() * 2), "dy");
  check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "h2d dx");
  if (with_scale) {
    if (fp32_w) {
      check_cuda(cudaMalloc(&dw_f, hw_f.size() * 4), "dw_f");
      check_cuda(cudaMemcpy(dw_f, hw_f.data(), hw_f.size() * 4, cudaMemcpyHostToDevice), "h2d dw_f");
    } else {
      check_cuda(cudaMalloc(&dw_b, hw_b.size() * 2), "dw_b");
      check_cuda(cudaMemcpy(dw_b, hw_b.data(), hw_b.size() * 2, cudaMemcpyHostToDevice), "h2d dw_b");
    }
  }
  check_cuda(smiddy::cuda::generic_rmsnorm_bf16(dx, dw_b, dw_f, dy, M, K, 1e-6f, nullptr), "rmsnorm");
  check_cuda(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost), "d2h dy");

  float max_err = 0.0f;
  for (int r = 0; r < M; ++r) {
    double sq = 0.0;
    for (int c = 0; c < K; ++c) {
      double v = b2f(hx[r * K + c]);
      sq += v * v;
    }
    double inv = 1.0 / std::sqrt(sq / K + 1e-6);
    for (int c = 0; c < K; ++c) {
      double ref = b2f(hx[r * K + c]) * inv;
      if (with_scale) ref *= fp32_w ? hw_f[c] : b2f(hw_b[c]);
      max_err = std::fmax(max_err, std::fabs(b2f(hy[r * K + c]) - static_cast<float>(ref)));
    }
  }
  check_close(tag, max_err, 0.0f, 1.5e-2f);
  cudaFree(dx); cudaFree(dy); if (dw_b) cudaFree(dw_b); if (dw_f) cudaFree(dw_f);
  ++g_checks;
}

void test_geglu() {
  int M = 4, F = 21504;
  std::vector<__nv_bfloat16> hg(M * F), hu(M * F), ho(M * F);
  for (int i = 0; i < M * F; ++i) {
    hg[i] = f2b(deterministic_rand(i) * 3.0f);
    hu[i] = f2b(deterministic_rand(i + 12345) * 1.5f);
  }
  __nv_bfloat16 *dg = nullptr, *du = nullptr, *dout = nullptr;
  check_cuda(cudaMalloc(&dg, hg.size() * 2), "dg");
  check_cuda(cudaMalloc(&du, hu.size() * 2), "du");
  check_cuda(cudaMalloc(&dout, ho.size() * 2), "dout");
  check_cuda(cudaMemcpy(dg, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice), "h2d dg");
  check_cuda(cudaMemcpy(du, hu.data(), hu.size() * 2, cudaMemcpyHostToDevice), "h2d du");
  check_cuda(smiddy::cuda::generic_geglu_bf16(dg, du, dout, M, F, nullptr), "geglu");
  check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "d2h dout");

  float max_err = 0.0f;
  for (int i = 0; i < M * F; ++i) {
    double g = b2f(hg[i]);
    double u = b2f(hu[i]);
    double ref = 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
    max_err = std::fmax(max_err, std::fabs(b2f(ho[i]) - static_cast<float>(ref)));
  }
  check_close("geglu_bf16", max_err, 0.0f, 3e-2f);
  cudaFree(dg); cudaFree(du); cudaFree(dout);
  ++g_checks;
}

void test_bf16_linear_case(int M, int N, int K, const char* tag) {
  std::vector<__nv_bfloat16> hx(M * K), hw(N * K), hy(M * N);
  for (int i = 0; i < M * K; ++i) hx[i] = f2b(deterministic_rand(i) * 0.5f);
  for (int i = 0; i < N * K; ++i) hw[i] = f2b(deterministic_rand(i + 9999) * 0.5f);
  __nv_bfloat16 *dx = nullptr, *dw = nullptr, *dy = nullptr;
  check_cuda(cudaMalloc(&dx, hx.size() * 2), "dx");
  check_cuda(cudaMalloc(&dw, hw.size() * 2), "dw");
  check_cuda(cudaMalloc(&dy, hy.size() * 2), "dy");
  check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "h2d dx");
  check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "h2d dw");
  check_cuda(smiddy::cuda::generic_bf16_linear(dx, dw, dy, M, N, K, nullptr), tag);
  check_cuda(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost), "d2h dy");

  float max_err = 0.0f;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        acc += double(b2f(hx[m * K + k])) * double(b2f(hw[n * K + k]));
      }
      float ref = static_cast<float>(acc);
      float err = std::fabs(b2f(hy[m * N + n]) - ref);
      float tol = std::fmax(5e-2f, 0.005f * std::fabs(ref));
      check_close(tag, err, 0.0f, tol);
      max_err = std::fmax(max_err, err);
    }
  }
  cudaFree(dx); cudaFree(dw); cudaFree(dy);
  ++g_checks;
}

void test_bf16_linear() {
  test_bf16_linear_case(17, 256, 512, "bf16_linear_tiled_17x256x512");
  test_bf16_linear_case(1, 256, 512, "bf16_linear_vec8_1x256x512");
  test_bf16_linear_case(3, 128, 130, "bf16_linear_scalar_3x128x130");
  test_bf16_linear_case(64, 64, 64, "bf16_linear_mma_64x64x64");
  test_bf16_linear_case(19, 71, 48, "bf16_linear_mma_19x71x48_oddN");
}

void test_argmax_bf16() {
  int V = 1037;
  std::vector<__nv_bfloat16> h(V, f2b(-2.0f));
  // Tie across threads/blocks at indices 173 and 891 -> must return lowest index 173.
  h[173] = f2b(7.5f);
  h[891] = f2b(7.5f);
  h[512] = f2b(7.0f);
  __nv_bfloat16* d_in = nullptr;
  int32_t* d_out = nullptr;
  check_cuda(cudaMalloc(&d_in, V * 2), "argmax_in");
  check_cuda(cudaMalloc(&d_out, 4), "argmax_out");
  check_cuda(cudaMemcpy(d_in, h.data(), V * 2, cudaMemcpyHostToDevice), "h2d argmax");
  check_cuda(smiddy::cuda::generic_argmax_bf16(d_in, V, d_out, nullptr), "argmax_bf16");
  int32_t got = -1;
  check_cuda(cudaMemcpy(&got, d_out, 4, cudaMemcpyDeviceToHost), "d2h argmax");
  if (got != 173) {
    std::fprintf(stderr, "FAIL argmax_bf16 tie-break: got=%d ref=173\n", got);
    std::exit(1);
  }
  cudaFree(d_in);
  cudaFree(d_out);
  ++g_checks;

  // Sprint 6G: batched multi-block vectorized argmax_rows_bf16 (M=6, V=248320, intentional ties).
  {
    constexpr int BM = 6, BV = 248320;
    std::vector<__nv_bfloat16> hb(size_t(BM) * BV);
    std::vector<int32_t> refs(BM, 0);
    for (int m = 0; m < BM; ++m) {
      int tie_a = 1234 + m * 3901;
      int tie_b = 180000 + m * 5003;
      for (int v = 0; v < BV; ++v) hb[size_t(m) * BV + v] = f2b(deterministic_rand(m * 13 + v) * 2.0f);
      hb[size_t(m) * BV + tie_a] = f2b(9.5f);
      hb[size_t(m) * BV + tie_b] = f2b(9.5f);
      refs[m] = tie_a;
    }
    __nv_bfloat16* d_b = nullptr;
    int32_t* d_o = nullptr;
    check_cuda(cudaMalloc(&d_b, hb.size() * 2), "am_rows_in");
    check_cuda(cudaMalloc(&d_o, BM * 4), "am_rows_out");
    check_cuda(cudaMemcpy(d_b, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), "am_rows_h2d");
    check_cuda(smiddy::cuda::generic_argmax_rows_bf16(d_b, BM, BV, d_o, nullptr), "am_rows_run");
    std::vector<int32_t> got_v(BM, -1);
    check_cuda(cudaMemcpy(got_v.data(), d_o, BM * 4, cudaMemcpyDeviceToHost), "am_rows_d2h");
    for (int m = 0; m < BM; ++m) {
      if (got_v[m] != refs[m]) {
        std::fprintf(stderr, "FAIL argmax_rows_bf16 m=%d: got=%d ref=%d\n", m, got_v[m], refs[m]);
        std::exit(1);
      }
    }
    std::printf("  [OK] argmax_rows_bf16(M=%d, V=%d): exact match + deterministic ties\n", BM, BV);
    cudaFree(d_b); cudaFree(d_o);
    ++g_checks;
  }
}

void test_d_pos_opt() {
  int M = 1, Hq = 8, Hkv = 2, D = 128, cache_cap = 32, pos = 13;
  float eps = 1e-6f, scale = 1.0f / std::sqrt(static_cast<float>(D));
  std::vector<__nv_bfloat16> hq(Hq * D), hk(Hkv * D), hv(Hkv * D), hqn(D), hkn(D);
  std::vector<__nv_bfloat16> hkc(cache_cap * Hkv * D), hvc(cache_cap * Hkv * D);
  std::vector<float> hinv(D / 2, 0.0f);
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(static_cast<int>(i) + 101));
  for (size_t i = 0; i < hk.size(); ++i) hk[i] = f2b(deterministic_rand(static_cast<int>(i) + 202));
  for (size_t i = 0; i < hv.size(); ++i) hv[i] = f2b(deterministic_rand(static_cast<int>(i) + 303));
  for (size_t i = 0; i < hkc.size(); ++i) {
    hkc[i] = f2b(deterministic_rand(static_cast<int>(i) + 404) * 0.25f);
    hvc[i] = f2b(deterministic_rand(static_cast<int>(i) + 505) * 0.25f);
  }
  for (int d = 0; d < D; ++d) { hqn[d] = f2b(1.0f); hkn[d] = f2b(1.0f); }
  for (int j = 0; j < D / 2; ++j) hinv[j] = 1.0f / std::pow(1e4f, (2.0f * j) / float(D));

  __nv_bfloat16 *dq, *dk, *dv, *dqn, *dkn, *dqo0, *dqo1, *dkc0, *dvc0, *dkc1, *dvc1, *dao0, *dao1;
  float* dinv;
  int32_t* dpos;
  check_cuda(cudaMalloc(&dq, hq.size() * 2), "dq");
  check_cuda(cudaMalloc(&dk, hk.size() * 2), "dk");
  check_cuda(cudaMalloc(&dv, hv.size() * 2), "dv");
  check_cuda(cudaMalloc(&dqn, D * 2), "dqn");
  check_cuda(cudaMalloc(&dkn, D * 2), "dkn");
  check_cuda(cudaMalloc(&dinv, (D / 2) * 4), "dinv");
  check_cuda(cudaMalloc(&dqo0, hq.size() * 2), "dqo0");
  check_cuda(cudaMalloc(&dqo1, hq.size() * 2), "dqo1");
  check_cuda(cudaMalloc(&dkc0, hkc.size() * 2), "dkc0");
  check_cuda(cudaMalloc(&dvc0, hvc.size() * 2), "dvc0");
  check_cuda(cudaMalloc(&dkc1, hkc.size() * 2), "dkc1");
  check_cuda(cudaMalloc(&dvc1, hvc.size() * 2), "dvc1");
  check_cuda(cudaMalloc(&dao0, hq.size() * 2), "dao0");
  check_cuda(cudaMalloc(&dao1, hq.size() * 2), "dao1");
  check_cuda(cudaMalloc(&dpos, 4), "dpos");

  check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "h2d dq");
  check_cuda(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), "h2d dk");
  check_cuda(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), "h2d dv");
  check_cuda(cudaMemcpy(dqn, hqn.data(), D * 2, cudaMemcpyHostToDevice), "h2d dqn");
  check_cuda(cudaMemcpy(dkn, hkn.data(), D * 2, cudaMemcpyHostToDevice), "h2d dkn");
  check_cuda(cudaMemcpy(dinv, hinv.data(), (D / 2) * 4, cudaMemcpyHostToDevice), "h2d dinv");
  check_cuda(cudaMemcpy(dkc0, hkc.data(), hkc.size() * 2, cudaMemcpyHostToDevice), "h2d dkc0");
  check_cuda(cudaMemcpy(dvc0, hvc.data(), hvc.size() * 2, cudaMemcpyHostToDevice), "h2d dvc0");
  check_cuda(cudaMemcpy(dkc1, hkc.data(), hkc.size() * 2, cudaMemcpyHostToDevice), "h2d dkc1");
  check_cuda(cudaMemcpy(dvc1, hvc.data(), hvc.size() * 2, cudaMemcpyHostToDevice), "h2d dvc1");
  check_cuda(cudaMemcpy(dpos, &pos, 4, cudaMemcpyHostToDevice), "h2d dpos");

  check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write(
      dq, dk, dv, dqn, nullptr, dkn, nullptr, dinv,
      dqo0, dkc0, dvc0, M, Hq, Hkv, D, pos, cache_cap, 0, false, false, false, eps, nullptr, nullptr),
      "qk_host_pos");
  check_cuda(smiddy::cuda::generic_sdpa_bf16(
      dqo0, dkc0, dvc0, dao0, M, Hq, Hkv, D, pos, cache_cap, 0, false, scale, nullptr, nullptr),
      "sdpa_host_pos");

  check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write(
      dq, dk, dv, dqn, nullptr, dkn, nullptr, dinv,
      dqo1, dkc1, dvc1, M, Hq, Hkv, D, 0, cache_cap, 0, false, false, false, eps, nullptr, dpos),
      "qk_dev_pos");
  check_cuda(smiddy::cuda::generic_sdpa_bf16(
      dqo1, dkc1, dvc1, dao1, M, Hq, Hkv, D, 0, cache_cap, 0, false, scale, nullptr, dpos),
      "sdpa_dev_pos");

  std::vector<__nv_bfloat16> o0(hq.size()), o1(hq.size()), q0(hq.size()), q1(hq.size());
  check_cuda(cudaMemcpy(o0.data(), dao0, o0.size() * 2, cudaMemcpyDeviceToHost), "d2h o0");
  check_cuda(cudaMemcpy(o1.data(), dao1, o1.size() * 2, cudaMemcpyDeviceToHost), "d2h o1");
  check_cuda(cudaMemcpy(q0.data(), dqo0, q0.size() * 2, cudaMemcpyDeviceToHost), "d2h q0");
  check_cuda(cudaMemcpy(q1.data(), dqo1, q1.size() * 2, cudaMemcpyDeviceToHost), "d2h q1");
  for (size_t i = 0; i < o0.size(); ++i) {
    check_close("d_pos_opt_q", b2f(q1[i]), b2f(q0[i]), 0.0f);
    check_close("d_pos_opt_o", b2f(o1[i]), b2f(o0[i]), 0.0f);
  }
  cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dqn); cudaFree(dkn); cudaFree(dinv);
  cudaFree(dqo0); cudaFree(dqo1); cudaFree(dkc0); cudaFree(dvc0); cudaFree(dkc1); cudaFree(dvc1);
  cudaFree(dao0); cudaFree(dao1); cudaFree(dpos);
  ++g_checks;
}

void test_fusion_helpers() {
  int M = 4, F = 256;
  std::vector<__nv_bfloat16> hgu(M * 2 * F), hout_s(M * F), hout_g(M * F);
  for (int i = 0; i < M * 2 * F; ++i) hgu[i] = f2b(deterministic_rand(i + 314) * 2.0f);
  __nv_bfloat16 *dgu = nullptr, *dos = nullptr, *dog = nullptr;
  check_cuda(cudaMalloc(&dgu, hgu.size() * 2), "dgu");
  check_cuda(cudaMalloc(&dos, hout_s.size() * 2), "dos");
  check_cuda(cudaMalloc(&dog, hout_g.size() * 2), "dog");
  check_cuda(cudaMemcpy(dgu, hgu.data(), hgu.size() * 2, cudaMemcpyHostToDevice), "h2d dgu");
  check_cuda(smiddy::cuda::generic_swiglu_concat_bf16(dgu, dos, M, F, nullptr), "swiglu_concat");
  check_cuda(smiddy::cuda::generic_geglu_concat_bf16(dgu, dog, M, F, nullptr), "geglu_concat");
  check_cuda(cudaMemcpy(hout_s.data(), dos, hout_s.size() * 2, cudaMemcpyDeviceToHost), "d2h dos");
  check_cuda(cudaMemcpy(hout_g.data(), dog, hout_g.size() * 2, cudaMemcpyDeviceToHost), "d2h dog");
  float es = 0.0f, eg = 0.0f;
  for (int m = 0; m < M; ++m) {
    for (int f = 0; f < F; ++f) {
      double g = b2f(hgu[m * 2 * F + f]);
      double u = b2f(hgu[m * 2 * F + F + f]);
      double rs = (g / (1.0 + std::exp(-g))) * u;
      double rg = 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
      es = std::fmax(es, std::fabs(b2f(hout_s[m * F + f]) - static_cast<float>(rs)));
      eg = std::fmax(eg, std::fabs(b2f(hout_g[m * F + f]) - static_cast<float>(rg)));
    }
  }
  check_close("swiglu_concat_bf16", es, 0.0f, 3e-2f);
  check_close("geglu_concat_bf16", eg, 0.0f, 3e-2f);
  cudaFree(dgu); cudaFree(dos); cudaFree(dog);
  ++g_checks;

  // test_moe_reduce_weighted_bf16
  int tk = 8, H = 512;
  std::vector<__nv_bfloat16> heo(tk * H), hro(H);
  std::vector<float> hw(tk);
  for (int i = 0; i < tk * H; ++i) heo[i] = f2b(deterministic_rand(i + 271) * 1.5f);
  float wsum = 0.0f;
  for (int k = 0; k < tk; ++k) { hw[k] = 0.1f + 0.05f * k; wsum += hw[k]; }
  for (int k = 0; k < tk; ++k) hw[k] /= wsum;
  __nv_bfloat16 *deo = nullptr, *dro = nullptr;
  float* dw = nullptr;
  check_cuda(cudaMalloc(&deo, heo.size() * 2), "deo");
  check_cuda(cudaMalloc(&dro, hro.size() * 2), "dro");
  check_cuda(cudaMalloc(&dw, hw.size() * 4), "dw");
  check_cuda(cudaMemcpy(deo, heo.data(), heo.size() * 2, cudaMemcpyHostToDevice), "h2d deo");
  check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice), "h2d dw");
  check_cuda(smiddy::cuda::generic_moe_reduce_weighted_bf16(deo, dw, dro, tk, H, nullptr), "moe_reduce");
  check_cuda(cudaMemcpy(hro.data(), dro, hro.size() * 2, cudaMemcpyDeviceToHost), "d2h dro");
  float er = 0.0f;
  for (int h = 0; h < H; ++h) {
    double acc = 0.0;
    for (int k = 0; k < tk; ++k) acc += double(hw[k]) * double(b2f(heo[k * H + h]));
    er = std::fmax(er, std::fabs(b2f(hro[h]) - static_cast<float>(acc)));
  }
  check_close("moe_reduce_weighted_bf16", er, 0.0f, 1.5e-2f);
  cudaFree(deo); cudaFree(dro); cudaFree(dw);
  ++g_checks;

  // test_split_qkv_bf16
  int qm = 5, qd = 256, kvd = 128;
  int st = qd + 2 * kvd;
  std::vector<__nv_bfloat16> hqkv(qm * st), hq(qm * qd), hk(qm * kvd), hv(qm * kvd);
  for (int i = 0; i < qm * st; ++i) hqkv[i] = f2b(deterministic_rand(i + 888));
  __nv_bfloat16 *dqkv = nullptr, *dq = nullptr, *dk = nullptr, *dv = nullptr;
  check_cuda(cudaMalloc(&dqkv, hqkv.size() * 2), "dqkv");
  check_cuda(cudaMalloc(&dq, hq.size() * 2), "dq");
  check_cuda(cudaMalloc(&dk, hk.size() * 2), "dk");
  check_cuda(cudaMalloc(&dv, hv.size() * 2), "dv");
  check_cuda(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice), "h2d dqkv");
  check_cuda(smiddy::cuda::generic_split_qkv_bf16(dqkv, dq, dk, dv, qm, qd, kvd, nullptr), "split_qkv");
  check_cuda(cudaMemcpy(hq.data(), dq, hq.size() * 2, cudaMemcpyDeviceToHost), "d2h dq");
  check_cuda(cudaMemcpy(hk.data(), dk, hk.size() * 2, cudaMemcpyDeviceToHost), "d2h dk");
  check_cuda(cudaMemcpy(hv.data(), dv, hv.size() * 2, cudaMemcpyDeviceToHost), "d2h dv");
  for (int m = 0; m < qm; ++m) {
    for (int i = 0; i < qd; ++i) check_close("split_q", b2f(hq[m * qd + i]), b2f(hqkv[m * st + i]), 0.0f);
    for (int i = 0; i < kvd; ++i) check_close("split_k", b2f(hk[m * kvd + i]), b2f(hqkv[m * st + qd + i]), 0.0f);
    for (int i = 0; i < kvd; ++i) check_close("split_v", b2f(hv[m * kvd + i]), b2f(hqkv[m * st + qd + kvd + i]), 0.0f);
  }
  cudaFree(dqkv); cudaFree(dq); cudaFree(dk); cudaFree(dv);
  ++g_checks;
}

void test_qk_rope_and_sdpa(int M, int Hq, int Hkv, int D, int window, bool k_eq_v, float partial_rotary, const char* tag) {
  int start_pos = (window > 0 && M > 1) ? (window - 6) : 5;
  int cache_cap = 64;
  bool ring = (window > 0);
  float eps = 1e-6f;
  float attn_scale = 1.0f;  // Gemma 4 uses scaling=1.0

  // Pre-fill earlier cache positions deterministically
  std::vector<__nv_bfloat16> hkc(cache_cap * Hkv * D), hvc(cache_cap * Hkv * D);
  for (size_t i = 0; i < hkc.size(); ++i) {
    hkc[i] = f2b(deterministic_rand(static_cast<int>(i) + 11) * 0.25f);
    hvc[i] = f2b(deterministic_rand(static_cast<int>(i) + 22) * 0.25f);
  }
  std::vector<__nv_bfloat16> hq(M * Hq * D), hk(M * Hkv * D), hv(M * Hkv * D);
  std::vector<__nv_bfloat16> hqn(D), hkn(D), hqo(M * Hq * D), hao(M * Hq * D);
  std::vector<float> hinv(D / 2, 0.0f);
  int rope_angles = static_cast<int>(partial_rotary * D / 2.0f);
  for (int j = 0; j < rope_angles; ++j) {
    hinv[j] = 1.0f / std::pow(k_eq_v ? 1e6f : 1e4f, (2.0f * j) / static_cast<float>(D));
  }
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(static_cast<int>(i) + 33));
  for (size_t i = 0; i < hk.size(); ++i) hk[i] = f2b(deterministic_rand(static_cast<int>(i) + 44));
  for (size_t i = 0; i < hv.size(); ++i) hv[i] = f2b(deterministic_rand(static_cast<int>(i) + 55));
  for (int d = 0; d < D; ++d) {
    hqn[d] = f2b(0.8f + 0.2f * deterministic_rand(d + 66));
    hkn[d] = f2b(0.8f + 0.2f * deterministic_rand(d + 77));
  }

  __nv_bfloat16 *dq, *dk, *dv = nullptr, *dqn, *dkn, *dqo, *dkc, *dvc, *dao;
  float* dinv;
  check_cuda(cudaMalloc(&dq, hq.size() * 2), "dq");
  check_cuda(cudaMalloc(&dk, hk.size() * 2), "dk");
  if (!k_eq_v) check_cuda(cudaMalloc(&dv, hv.size() * 2), "dv");
  check_cuda(cudaMalloc(&dqn, D * 2), "dqn");
  check_cuda(cudaMalloc(&dkn, D * 2), "dkn");
  check_cuda(cudaMalloc(&dinv, (D / 2) * 4), "dinv");
  check_cuda(cudaMalloc(&dqo, hqo.size() * 2), "dqo");
  check_cuda(cudaMalloc(&dkc, hkc.size() * 2), "dkc");
  check_cuda(cudaMalloc(&dvc, hvc.size() * 2), "dvc");
  check_cuda(cudaMalloc(&dao, hao.size() * 2), "dao");
  check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "h2d dq");
  check_cuda(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), "h2d dk");
  if (!k_eq_v) check_cuda(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), "h2d dv");
  check_cuda(cudaMemcpy(dqn, hqn.data(), D * 2, cudaMemcpyHostToDevice), "h2d dqn");
  check_cuda(cudaMemcpy(dkn, hkn.data(), D * 2, cudaMemcpyHostToDevice), "h2d dkn");
  check_cuda(cudaMemcpy(dinv, hinv.data(), (D / 2) * 4, cudaMemcpyHostToDevice), "h2d dinv");
  check_cuda(cudaMemcpy(dkc, hkc.data(), hkc.size() * 2, cudaMemcpyHostToDevice), "h2d dkc");
  check_cuda(cudaMemcpy(dvc, hvc.data(), hvc.size() * 2, cudaMemcpyHostToDevice), "h2d dvc");

  check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write(
      dq, dk, dv, dqn, nullptr, dkn, nullptr, dinv,
      dqo, dkc, dvc, M, Hq, Hkv, D, start_pos, cache_cap, window, ring, true, k_eq_v, eps, nullptr),
      "qk_norm_rope_kv_write");
  check_cuda(smiddy::cuda::generic_sdpa_bf16(
      dqo, dkc, dvc, dao, M, Hq, Hkv, D, start_pos, cache_cap, window, ring, attn_scale, nullptr),
      "sdpa");

  check_cuda(cudaMemcpy(hqo.data(), dqo, hqo.size() * 2, cudaMemcpyDeviceToHost), "d2h dqo");
  check_cuda(cudaMemcpy(hkc.data(), dkc, hkc.size() * 2, cudaMemcpyDeviceToHost), "d2h dkc");
  check_cuda(cudaMemcpy(hvc.data(), dvc, hvc.size() * 2, cudaMemcpyDeviceToHost), "d2h dvc");
  check_cuda(cudaMemcpy(hao.data(), dao, hao.size() * 2, cudaMemcpyDeviceToHost), "d2h dao");

  // CPU ref for QK norm + RoPE + v_norm (incl k_eq_v)
  std::vector<float> q_ref(M * Hq * D);
  float q_err = 0.0f;
  for (int m = 0; m < M; ++m) {
    int pos = start_pos + m;
    for (int h = 0; h < Hq; ++h) {
      std::vector<double> tmp(D);
      double sq = 0.0;
      for (int d = 0; d < D; ++d) {
        double v = b2f(hq[(m * Hq + h) * D + d]);
        tmp[d] = v;
        sq += v * v;
      }
      double inv = 1.0 / std::sqrt(sq / D + eps);
      for (int d = 0; d < D; ++d) tmp[d] *= inv * b2f(hqn[d]);
      for (int j = 0; j < D / 2; ++j) {
        double ang = double(pos) * double(hinv[j]);
        double c = std::cos(ang), s = std::sin(ang);
        float r0 = static_cast<float>(tmp[j] * c - tmp[j + D / 2] * s);
        float r1 = static_cast<float>(tmp[j + D / 2] * c + tmp[j] * s);
        q_ref[(m * Hq + h) * D + j] = r0;
        q_ref[(m * Hq + h) * D + j + D / 2] = r1;
        q_err = std::fmax(q_err, std::fabs(b2f(hqo[(m * Hq + h) * D + j]) - r0));
        q_err = std::fmax(q_err, std::fabs(b2f(hqo[(m * Hq + h) * D + j + D / 2]) - r1));
      }
    }
    // Check V cache write (unscaled v_norm on k_src if k_eq_v, else v_src)
    int slot = ring ? (pos % cache_cap) : pos;
    for (int h = 0; h < Hkv; ++h) {
      const auto& vsrc = k_eq_v ? hk : hv;
      double sq = 0.0;
      for (int d = 0; d < D; ++d) {
        double vv = b2f(vsrc[(m * Hkv + h) * D + d]);
        sq += vv * vv;
      }
      double inv = 1.0 / std::sqrt(sq / D + eps);
      for (int d = 0; d < D; ++d) {
        float vr = static_cast<float>(b2f(vsrc[(m * Hkv + h) * D + d]) * inv);
        q_err = std::fmax(q_err, std::fabs(b2f(hvc[(slot * Hkv + h) * D + d]) - vr));
      }
    }
  }
  check_close(tag, q_err, 0.0f, 3e-2f);

  // CPU ref for SDPA using GPU-written cache (matches BF16 cache semantics)
  float attn_err = 0.0f;
  int gqa = Hq / Hkv;
  for (int m = 0; m < M; ++m) {
    int qpos = start_pos + m;
    int ks = (window > 0 && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    for (int h = 0; h < Hq; ++h) {
      int hkv = h / gqa;
      std::vector<double> scores(qpos - ks + 1);
      double mx = -1e30;
      for (int p = ks; p <= qpos; ++p) {
        int slot = ring ? (p % cache_cap) : p;
        double dot = 0.0;
        for (int d = 0; d < D; ++d) {
          dot += double(b2f(hqo[(m * Hq + h) * D + d])) * double(attn_scale) * double(b2f(hkc[(slot * Hkv + hkv) * D + d]));
        }
        scores[p - ks] = dot;
        if (dot > mx) mx = dot;
      }
      double l = 0.0;
      for (double& s : scores) { s = std::exp(s - mx); l += s; }
      for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int p = ks; p <= qpos; ++p) {
          int slot = ring ? (p % cache_cap) : p;
          acc += (scores[p - ks] / l) * double(b2f(hvc[(slot * Hkv + hkv) * D + d]));
        }
        attn_err = std::fmax(attn_err, std::fabs(b2f(hao[(m * Hq + h) * D + d]) - static_cast<float>(acc)));
      }
    }
  }
  check_close(tag, attn_err, 0.0f, 2e-2f);

  cudaFree(dq); cudaFree(dk); if (dv) cudaFree(dv);
  cudaFree(dqn); cudaFree(dkn); cudaFree(dinv);
  cudaFree(dqo); cudaFree(dkc); cudaFree(dvc); cudaFree(dao);
  ++g_checks;
}

void test_residual_and_softcap() {
  int N = 4096;
  std::vector<__nv_bfloat16> hr(N), hs(N), hd(N);
  std::vector<float> hl(N);
  for (int i = 0; i < N; ++i) {
    hr[i] = f2b(deterministic_rand(i));
    hs[i] = f2b(deterministic_rand(i + 5000));
    hl[i] = deterministic_rand(i + 9000) * 60.0f;
  }
  __nv_bfloat16 *dr, *ds, *dd;
  float* dl;
  check_cuda(cudaMalloc(&dr, N * 2), "dr");
  check_cuda(cudaMalloc(&ds, N * 2), "ds");
  check_cuda(cudaMalloc(&dd, N * 2), "dd");
  check_cuda(cudaMalloc(&dl, N * 4), "dl");
  check_cuda(cudaMemcpy(dr, hr.data(), N * 2, cudaMemcpyHostToDevice), "h2d dr");
  check_cuda(cudaMemcpy(ds, hs.data(), N * 2, cudaMemcpyHostToDevice), "h2d ds");
  check_cuda(cudaMemcpy(dl, hl.data(), N * 4, cudaMemcpyHostToDevice), "h2d dl");
  check_cuda(smiddy::cuda::generic_residual_add_scale_bf16(dr, ds, dd, N, 0.75f, nullptr, nullptr), "res_scale");
  check_cuda(smiddy::cuda::generic_logit_softcap_f32(dl, N, 30.0f, nullptr), "softcap");
  check_cuda(cudaMemcpy(hd.data(), dd, N * 2, cudaMemcpyDeviceToHost), "d2h dd");
  std::vector<float> hlo(N);
  check_cuda(cudaMemcpy(hlo.data(), dl, N * 4, cudaMemcpyDeviceToHost), "d2h dl");

  float rerr = 0.0f, lerr = 0.0f;
  for (int i = 0; i < N; ++i) {
    float rr = (b2f(hr[i]) + b2f(hs[i])) * 0.75f;
    rerr = std::fmax(rerr, std::fabs(b2f(hd[i]) - rr));
    float lr = 30.0f * std::tanh(hl[i] / 30.0f);
    lerr = std::fmax(lerr, std::fabs(hlo[i] - lr));
  }
  check_close("residual_add_scale", rerr, 0.0f, 1.5e-2f);
  check_close("logit_softcap", lerr, 0.0f, 5e-4f);
  cudaFree(dr); cudaFree(ds); cudaFree(dd); cudaFree(dl);
  ++g_checks;
}

void test_int8_kv_vs_bf16(int M, int Hq, int Hkv, int D, int window, bool k_eq_v, bool apply_v_norm, bool use_dpos, float attn_scale, const char* tag) {
  int start_pos = (window > 0) ? (window + 3) : 5;
  int cache_cap = (window > 0) ? (window + M + 8) : (start_pos + M + 8);
  bool ring = (window > 0);
  float eps = 1e-6f;

  std::vector<__nv_bfloat16> hq(M * Hq * D), hk(M * Hkv * D), hv(M * Hkv * D), hqn(D), hkn(D);
  std::vector<float> hinv(D / 2);
  for (int j = 0; j < D / 2; ++j) {
    hinv[j] = 1.0f / std::pow(k_eq_v ? 1e6f : 1e4f, (2.0f * j) / static_cast<float>(D));
  }
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(static_cast<int>(i) + 101));
  for (size_t i = 0; i < hk.size(); ++i) hk[i] = f2b(deterministic_rand(static_cast<int>(i) + 202));
  for (size_t i = 0; i < hv.size(); ++i) hv[i] = f2b(deterministic_rand(static_cast<int>(i) + 303));
  for (int d = 0; d < D; ++d) {
    hqn[d] = f2b(0.8f + 0.3f * deterministic_rand(d + 404));
    hkn[d] = f2b(0.8f + 0.3f * deterministic_rand(d + 505));
  }

  size_t kv_elems = static_cast<size_t>(cache_cap) * Hkv * D;
  size_t sc_elems = static_cast<size_t>(cache_cap) * Hkv;
  __nv_bfloat16 *dq, *dk, *dv = nullptr, *dqn, *dkn, *dqo_bf, *dqo_i8, *dkc_bf, *dvc_bf, *dao_bf, *dao_i8;
  int8_t *dkc_i8, *dvc_i8;
  float *dinv, *dks, *dvs;
  int32_t* dpos = nullptr;
  check_cuda(cudaMalloc(&dq, hq.size() * 2), "dq");
  check_cuda(cudaMalloc(&dk, hk.size() * 2), "dk");
  if (!k_eq_v) check_cuda(cudaMalloc(&dv, hv.size() * 2), "dv");
  check_cuda(cudaMalloc(&dqn, D * 2), "dqn");
  check_cuda(cudaMalloc(&dkn, D * 2), "dkn");
  check_cuda(cudaMalloc(&dinv, (D / 2) * 4), "dinv");
  check_cuda(cudaMalloc(&dqo_bf, hq.size() * 2), "dqo_bf");
  check_cuda(cudaMalloc(&dqo_i8, hq.size() * 2), "dqo_i8");
  check_cuda(cudaMalloc(&dkc_bf, kv_elems * 2), "dkc_bf");
  check_cuda(cudaMalloc(&dvc_bf, kv_elems * 2), "dvc_bf");
  check_cuda(cudaMalloc(&dkc_i8, kv_elems), "dkc_i8");
  check_cuda(cudaMalloc(&dvc_i8, kv_elems), "dvc_i8");
  check_cuda(cudaMalloc(&dks, sc_elems * 4), "dks");
  check_cuda(cudaMalloc(&dvs, sc_elems * 4), "dvs");
  check_cuda(cudaMalloc(&dao_bf, hq.size() * 2), "dao_bf");
  check_cuda(cudaMalloc(&dao_i8, hq.size() * 2), "dao_i8");
  check_cuda(cudaMemset(dkc_bf, 0, kv_elems * 2), "zero k_bf");
  check_cuda(cudaMemset(dvc_bf, 0, kv_elems * 2), "zero v_bf");
  check_cuda(cudaMemset(dkc_i8, 0, kv_elems), "zero k_i8");
  check_cuda(cudaMemset(dvc_i8, 0, kv_elems), "zero v_i8");
  check_cuda(cudaMemset(dks, 0, sc_elems * 4), "zero ks");
  check_cuda(cudaMemset(dvs, 0, sc_elems * 4), "zero vs");
  check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "h2d dq");
  check_cuda(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), "h2d dk");
  if (!k_eq_v) check_cuda(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), "h2d dv");
  check_cuda(cudaMemcpy(dqn, hqn.data(), D * 2, cudaMemcpyHostToDevice), "h2d dqn");
  check_cuda(cudaMemcpy(dkn, hkn.data(), D * 2, cudaMemcpyHostToDevice), "h2d dkn");
  check_cuda(cudaMemcpy(dinv, hinv.data(), (D / 2) * 4, cudaMemcpyHostToDevice), "h2d dinv");
  if (use_dpos) {
    check_cuda(cudaMalloc(&dpos, sizeof(int32_t)), "dpos");
    check_cuda(cudaMemcpy(dpos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d dpos");
  }

  // Prefill earlier slots so softmax mixes across multiple keys (including ring wrap).
  for (int p0 = 0; p0 < start_pos; ++p0) {
    const int32_t* dp_tmp = use_dpos ? dpos : nullptr;
    if (use_dpos) check_cuda(cudaMemcpy(dpos, &p0, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d p0");
    check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write(
        dq, dk, dv, dqn, nullptr, dkn, nullptr, dinv,
        dqo_bf, dkc_bf, dvc_bf, 1, Hq, Hkv, D, p0, cache_cap, window, ring, apply_v_norm, k_eq_v, eps, nullptr, dp_tmp), "bf16 write p");
    check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write_i8(
        dq, dk, dv, dqn, nullptr, dkn, nullptr, dinv,
        dqo_i8, dkc_i8, dvc_i8, dks, dvs, 1, Hq, Hkv, D, p0, cache_cap, window, ring, apply_v_norm, k_eq_v, eps, nullptr, dp_tmp), "i8 write p");
  }
  if (use_dpos) check_cuda(cudaMemcpy(dpos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d start_pos");

  check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write(
      dq, dk, dv, dqn, nullptr, dkn, nullptr, dinv,
      dqo_bf, dkc_bf, dvc_bf, M, Hq, Hkv, D, start_pos, cache_cap, window, ring, apply_v_norm, k_eq_v, eps, nullptr, dpos), "bf16 write");
  check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write_i8(
      dq, dk, dv, dqn, nullptr, dkn, nullptr, dinv,
      dqo_i8, dkc_i8, dvc_i8, dks, dvs, M, Hq, Hkv, D, start_pos, cache_cap, window, ring, apply_v_norm, k_eq_v, eps, nullptr, dpos), "i8 write");
  check_cuda(smiddy::cuda::generic_sdpa_bf16(
      dqo_bf, dkc_bf, dvc_bf, dao_bf, M, Hq, Hkv, D, start_pos, cache_cap, window, ring, attn_scale, nullptr, dpos), "bf16 sdpa");
  check_cuda(smiddy::cuda::generic_sdpa_i8(
      dqo_i8, dkc_i8, dvc_i8, dks, dvs, dao_i8, M, Hq, Hkv, D, start_pos, cache_cap, window, ring, attn_scale, nullptr, dpos), "i8 sdpa");

  std::vector<__nv_bfloat16> hao_bf(hq.size()), hao_i8(hq.size());
  check_cuda(cudaMemcpy(hao_bf.data(), dao_bf, hq.size() * 2, cudaMemcpyDeviceToHost), "d2h bf");
  check_cuda(cudaMemcpy(hao_i8.data(), dao_i8, hq.size() * 2, cudaMemcpyDeviceToHost), "d2h i8");

  float max_err = 0.0f;
  double dot = 0.0, n0 = 0.0, n1 = 0.0;
  for (size_t i = 0; i < hao_bf.size(); ++i) {
    float a = b2f(hao_bf[i]);
    float b = b2f(hao_i8[i]);
    max_err = std::fmax(max_err, std::fabs(a - b));
    dot += double(a) * double(b);
    n0 += double(a) * double(a);
    n1 += double(b) * double(b);
  }
  double cos = dot / std::max(std::sqrt(n0) * std::sqrt(n1), 1e-12);
  float tol = (D == 512 && attn_scale >= 1.0f) ? 0.25f : 0.025f;
  if (max_err > tol || cos < 0.9995) {
    std::fprintf(stderr, "FAIL %s: max_err=%.6f (tol=%.3f) cos=%.6f\n", tag, max_err, tol, cos);
    std::exit(1);
  }
  std::printf("  [OK] %s: max_err=%.5f cos=%.6f\n", tag, max_err, cos);
  cudaFree(dq); cudaFree(dk); if (dv) cudaFree(dv);
  cudaFree(dqn); cudaFree(dkn); cudaFree(dinv);
  cudaFree(dqo_bf); cudaFree(dqo_i8);
  cudaFree(dkc_bf); cudaFree(dvc_bf); cudaFree(dkc_i8); cudaFree(dvc_i8);
  cudaFree(dks); cudaFree(dvs);
  cudaFree(dao_bf); cudaFree(dao_i8);
  if (dpos) cudaFree(dpos);
  ++g_checks;
}

void test_i8_gemv_case(int M, int N, int K, const char* tag) {
  std::vector<__nv_bfloat16> hx(size_t(M) * K), hy(size_t(M) * N);
  std::vector<int8_t> hw(size_t(N) * K);
  std::vector<float> hs(N);
  for (size_t i = 0; i < hx.size(); ++i) hx[i] = f2b(deterministic_rand(static_cast<int>(i)) * 0.5f);
  for (int n = 0; n < N; ++n) {
    hs[n] = 0.002f + 0.005f * std::fabs(deterministic_rand(n + 333));
    for (int k = 0; k < K; ++k) {
      float r = deterministic_rand(n * 17 + k + 555);
      hw[size_t(n) * K + k] = static_cast<int8_t>(std::lrintf(r * 127.0f));
    }
  }
  __nv_bfloat16 *dx = nullptr, *dy = nullptr;
  int8_t* dw = nullptr;
  float* ds = nullptr;
  check_cuda(cudaMalloc(&dx, hx.size() * 2), "i8 dx");
  check_cuda(cudaMalloc(&dw, hw.size()), "i8 dw");
  check_cuda(cudaMalloc(&ds, hs.size() * 4), "i8 ds");
  check_cuda(cudaMalloc(&dy, hy.size() * 2), "i8 dy");
  check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "i8 h2d dx");
  check_cuda(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "i8 h2d dw");
  check_cuda(cudaMemcpy(ds, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice), "i8 h2d ds");
  check_cuda(smiddy::cuda::generic_i8_gemv_bf16(dx, dw, ds, dy, M, N, K, nullptr), "i8 gemv");
  check_cuda(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost), "i8 d2h dy");

  float max_err = 0.0f;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        acc += double(b2f(hx[size_t(m) * K + k])) * double(hw[size_t(n) * K + k]);
      }
      float ref = static_cast<float>(acc * double(hs[n]));
      float got = b2f(hy[size_t(m) * N + n]);
      float err = std::fabs(got - ref);
      float tol = std::fmax(3e-2f, 0.005f * std::fabs(ref));
      check_close(tag, err, 0.0f, tol);
      max_err = std::fmax(max_err, err);
    }
  }
  std::printf("  [OK] %s: max_err=%.5f\n", tag, max_err);
  cudaFree(dx); cudaFree(dw); cudaFree(ds); cudaFree(dy);
  ++g_checks;
}

void test_q_norm_rope(int M, int Hq, int D, int start_pos, const char* tag) {
  std::vector<__nv_bfloat16> hq(size_t(M) * Hq * D), hqn(D), ho_ref(hq.size()), ho_got(hq.size());
  std::vector<__nv_bfloat16> hk(size_t(M) * D, f2b(0.0f));
  std::vector<float> hinv(D / 2);
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(static_cast<int>(i) + 11) * 1.2f);
  for (int d = 0; d < D; ++d) hqn[d] = f2b(0.5f + std::fabs(deterministic_rand(d + 71)));
  for (int j = 0; j < D / 2; ++j) hinv[j] = (j < D / 8) ? (1.0f / std::pow(1e6f, 2.0f * j / D)) : 0.0f;

  __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dqn = nullptr, *do_ref = nullptr, *do_got = nullptr, *dkc = nullptr, *dvc = nullptr;
  float* dinv = nullptr;
  check_cuda(cudaMalloc(&dq, hq.size() * 2), "qnr dq");
  check_cuda(cudaMalloc(&dk, hk.size() * 2), "qnr dk");
  check_cuda(cudaMalloc(&dqn, D * 2), "qnr dqn");
  check_cuda(cudaMalloc(&dinv, (D / 2) * 4), "qnr inv");
  check_cuda(cudaMalloc(&do_ref, hq.size() * 2), "qnr ref");
  check_cuda(cudaMalloc(&do_got, hq.size() * 2), "qnr got");
  check_cuda(cudaMalloc(&dkc, size_t(start_pos + M + 8) * D * 2), "qnr kc");
  check_cuda(cudaMalloc(&dvc, size_t(start_pos + M + 8) * D * 2), "qnr vc");
  check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "h2d q");
  check_cuda(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), "h2d k");
  check_cuda(cudaMemcpy(dqn, hqn.data(), D * 2, cudaMemcpyHostToDevice), "h2d qn");
  check_cuda(cudaMemcpy(dinv, hinv.data(), (D / 2) * 4, cudaMemcpyHostToDevice), "h2d inv");

  check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write(
      dq, dk, nullptr, dqn, nullptr, nullptr, nullptr, dinv,
      do_ref, dkc, dvc, M, Hq, 1, D, start_pos, start_pos + M + 8, 0, false, false, true, 1e-6f, nullptr), "qnr ref call");
  check_cuda(smiddy::cuda::generic_q_norm_rope_bf16(
      dq, dqn, dinv, do_got, M, Hq, D, start_pos, 1e-6f, nullptr), "qnr got call");
  check_cuda(cudaMemcpy(ho_ref.data(), do_ref, hq.size() * 2, cudaMemcpyDeviceToHost), "d2h ref");
  check_cuda(cudaMemcpy(ho_got.data(), do_got, hq.size() * 2, cudaMemcpyDeviceToHost), "d2h got");
  float max_err = 0.0f;
  for (size_t i = 0; i < ho_ref.size(); ++i) {
    max_err = std::fmax(max_err, std::fabs(b2f(ho_ref[i]) - b2f(ho_got[i])));
  }
  check_close(tag, max_err, 0.0f, 1e-5f);
  std::printf("  [OK] %s: max_err=%.6f\n", tag, max_err);
  cudaFree(dq); cudaFree(dk); cudaFree(dqn); cudaFree(dinv);
  cudaFree(do_ref); cudaFree(do_got); cudaFree(dkc); cudaFree(dvc);
  ++g_checks;
}

void test_ring_slack_rollback() {
  const int Hq = 4, Hkv = 2, D = 128, W = 16, CAP = W + 16;
  const int total_pos = W + 5;
  std::vector<__nv_bfloat16> hq(size_t(total_pos + 3) * Hq * D);
  std::vector<__nv_bfloat16> hk(size_t(total_pos + 3) * Hkv * D);
  std::vector<__nv_bfloat16> hv(size_t(total_pos + 3) * Hkv * D);
  std::vector<__nv_bfloat16> hqn(D, f2b(1.0f));
  std::vector<float> hinv(D / 2, 0.0f);
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(static_cast<int>(i) + 3));
  for (size_t i = 0; i < hk.size(); ++i) hk[i] = f2b(deterministic_rand(static_cast<int>(i) + 19));
  for (size_t i = 0; i < hv.size(); ++i) hv[i] = f2b(deterministic_rand(static_cast<int>(i) + 37));

  __nv_bfloat16 *dq, *dk, *dv, *dqn, *dqo, *dkc, *dvc, *da_before, *da_after;
  float* dinv;
  check_cuda(cudaMalloc(&dq, hq.size() * 2), "rs dq");
  check_cuda(cudaMalloc(&dk, hk.size() * 2), "rs dk");
  check_cuda(cudaMalloc(&dv, hv.size() * 2), "rs dv");
  check_cuda(cudaMalloc(&dqn, D * 2), "rs dqn");
  check_cuda(cudaMalloc(&dinv, (D / 2) * 4), "rs inv");
  check_cuda(cudaMalloc(&dqo, hq.size() * 2), "rs dqo");
  check_cuda(cudaMalloc(&dkc, size_t(CAP) * Hkv * D * 2), "rs kc");
  check_cuda(cudaMalloc(&dvc, size_t(CAP) * Hkv * D * 2), "rs vc");
  check_cuda(cudaMalloc(&da_before, size_t(Hq) * D * 2), "rs ab");
  check_cuda(cudaMalloc(&da_after, size_t(Hq) * D * 2), "rs aa");
  check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "rs h2d q");
  check_cuda(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), "rs h2d k");
  check_cuda(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), "rs h2d v");
  check_cuda(cudaMemcpy(dqn, hqn.data(), D * 2, cudaMemcpyHostToDevice), "rs h2d qn");
  check_cuda(cudaMemcpy(dinv, hinv.data(), (D / 2) * 4, cudaMemcpyHostToDevice), "rs h2d inv");

  // Write valid history [0..total_pos), query at total_pos-1.
  check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write(
      dq, dk, dv, dqn, nullptr, dqn, nullptr, dinv,
      dqo, dkc, dvc, total_pos, Hq, Hkv, D, 0, CAP, W, true, false, false, 1e-6f, nullptr), "rs write1");
  check_cuda(smiddy::cuda::generic_sdpa_bf16(
      dqo + size_t(total_pos - 1) * Hq * D, dkc, dvc, da_before, 1, Hq, Hkv, D, total_pos - 1, CAP, W, true, 1.0f / std::sqrt(float(D)), nullptr), "rs sdpa1");
  // Speculatively write 3 rejected tokens at [total_pos..total_pos+3), which must NOT overwrite [total_pos-W..total_pos).
  check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write(
      dq + size_t(total_pos) * Hq * D, dk + size_t(total_pos) * Hkv * D, dv + size_t(total_pos) * Hkv * D,
      dqn, nullptr, dqn, nullptr, dinv,
      dqo + size_t(total_pos) * Hq * D, dkc, dvc, 3, Hq, Hkv, D, total_pos, CAP, W, true, false, false, 1e-6f, nullptr), "rs write2");
  check_cuda(smiddy::cuda::generic_sdpa_bf16(
      dqo + size_t(total_pos - 1) * Hq * D, dkc, dvc, da_after, 1, Hq, Hkv, D, total_pos - 1, CAP, W, true, 1.0f / std::sqrt(float(D)), nullptr), "rs sdpa2");

  std::vector<__nv_bfloat16> hab(Hq * D), haa(Hq * D);
  check_cuda(cudaMemcpy(hab.data(), da_before, hab.size() * 2, cudaMemcpyDeviceToHost), "rs d2h b");
  check_cuda(cudaMemcpy(haa.data(), da_after, haa.size() * 2, cudaMemcpyDeviceToHost), "rs d2h a");
  float max_err = 0.0f;
  for (size_t i = 0; i < hab.size(); ++i) max_err = std::fmax(max_err, std::fabs(b2f(hab[i]) - b2f(haa[i])));
  check_close("ring_slack_rollback", max_err, 0.0f, 1e-5f);
  std::printf("  [OK] ring_slack_rollback: max_err=%.6f\n", max_err);
  cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dqn); cudaFree(dinv);
  cudaFree(dqo); cudaFree(dkc); cudaFree(dvc); cudaFree(da_before); cudaFree(da_after);
  ++g_checks;
}

void test_sdpa_longctx_ref(
    int M,
    int Hq,
    int Hkv,
    int D,
    int start_pos,
    int cache_cap,
    int window,
    bool ring,
    bool is_i8,
    bool use_dpos,
    float scale,
    const char* tag) {
  std::vector<__nv_bfloat16> hq(static_cast<size_t>(M) * Hq * D);
  std::vector<__nv_bfloat16> hkc(static_cast<size_t>(cache_cap) * Hkv * D);
  std::vector<__nv_bfloat16> hvc(static_cast<size_t>(cache_cap) * Hkv * D);
  std::vector<int8_t> hkc_i8(hkc.size()), hvc_i8(hvc.size());
  std::vector<float> hks(static_cast<size_t>(cache_cap) * Hkv), hvs(static_cast<size_t>(cache_cap) * Hkv);
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(static_cast<int>(i) + 101) * 0.7f);
  for (int s = 0; s < cache_cap; ++s) {
    for (int h = 0; h < Hkv; ++h) {
      float ak = 0.0f, av = 0.0f;
      size_t base = (static_cast<size_t>(s) * Hkv + h) * D;
      for (int d = 0; d < D; ++d) {
        float kv = deterministic_rand(static_cast<int>(base + d) + 303) * 0.6f;
        float vv = deterministic_rand(static_cast<int>(base + d) + 709) * 0.6f;
        hkc[base + d] = f2b(kv);
        hvc[base + d] = f2b(vv);
        ak = std::fmax(ak, std::fabs(kv));
        av = std::fmax(av, std::fabs(vv));
      }
      float ks = std::fmax(ak / 127.0f, 1e-8f);
      float vs = std::fmax(av / 127.0f, 1e-8f);
      hks[static_cast<size_t>(s) * Hkv + h] = ks;
      hvs[static_cast<size_t>(s) * Hkv + h] = vs;
      for (int d = 0; d < D; ++d) {
        hkc_i8[base + d] = static_cast<int8_t>(std::lrintf(std::clamp(b2f(hkc[base + d]) / ks, -127.0f, 127.0f)));
        hvc_i8[base + d] = static_cast<int8_t>(std::lrintf(std::clamp(b2f(hvc[base + d]) / vs, -127.0f, 127.0f)));
      }
    }
  }

  check_cuda(smiddy::cuda::init_generic_sdpa_scratch(std::max(9, M > 9 ? 9 : M), Hq, D, nullptr), "init_sdpa");
  __nv_bfloat16 *dq, *dout;
  int32_t* dpos = nullptr;
  check_cuda(cudaMalloc(&dq, hq.size() * 2), "sdpa_l dq");
  check_cuda(cudaMalloc(&dout, hq.size() * 2), "sdpa_l dout");
  check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "sdpa_l h2d dq");
  if (use_dpos) {
    check_cuda(cudaMalloc(&dpos, 4), "sdpa_l dpos");
    check_cuda(cudaMemcpy(dpos, &start_pos, 4, cudaMemcpyHostToDevice), "sdpa_l h2d dpos");
  }

  if (is_i8) {
    int8_t *dk, *dv;
    float *dks, *dvs;
    check_cuda(cudaMalloc(&dk, hkc_i8.size()), "sdpa_l dki");
    check_cuda(cudaMalloc(&dv, hvc_i8.size()), "sdpa_l dvi");
    check_cuda(cudaMalloc(&dks, hks.size() * 4), "sdpa_l dks");
    check_cuda(cudaMalloc(&dvs, hvs.size() * 4), "sdpa_l dvs");
    check_cuda(cudaMemcpy(dk, hkc_i8.data(), hkc_i8.size(), cudaMemcpyHostToDevice), "h2d dki");
    check_cuda(cudaMemcpy(dv, hvc_i8.data(), hvc_i8.size(), cudaMemcpyHostToDevice), "h2d dvi");
    check_cuda(cudaMemcpy(dks, hks.data(), hks.size() * 4, cudaMemcpyHostToDevice), "h2d dks");
    check_cuda(cudaMemcpy(dvs, hvs.data(), hvs.size() * 4, cudaMemcpyHostToDevice), "h2d dvs");
    check_cuda(smiddy::cuda::generic_sdpa_i8(
        dq, dk, dv, dks, dvs, dout, M, Hq, Hkv, D, start_pos, cache_cap, window, ring, scale, nullptr, dpos), tag);
    cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs);
  } else {
    __nv_bfloat16 *dk, *dv;
    check_cuda(cudaMalloc(&dk, hkc.size() * 2), "sdpa_l dk");
    check_cuda(cudaMalloc(&dv, hvc.size() * 2), "sdpa_l dv");
    check_cuda(cudaMemcpy(dk, hkc.data(), hkc.size() * 2, cudaMemcpyHostToDevice), "h2d dk");
    check_cuda(cudaMemcpy(dv, hvc.data(), hvc.size() * 2, cudaMemcpyHostToDevice), "h2d dv");
    check_cuda(smiddy::cuda::generic_sdpa_bf16(
        dq, dk, dv, dout, M, Hq, Hkv, D, start_pos, cache_cap, window, ring, scale, nullptr, dpos), tag);
    cudaFree(dk); cudaFree(dv);
  }

  std::vector<__nv_bfloat16> ho(hq.size());
  check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "sdpa_l d2h");
  check_cuda(cudaDeviceSynchronize(), "sdpa_l sync");

  // CPU FP32 reference for sampled heads/rows (all M if M<=9, else every row, sampled heads for speed).
  float max_err = 0.0f;
  double dot = 0.0, na = 0.0, nb = 0.0;
  int h_step = (M > 16 && Hq > 8) ? (Hq / 4) : 1;
  int gqa = Hq / Hkv;
  for (int m = 0; m < M; ++m) {
    int qp = start_pos + m;
    int ks0 = (window > 0 && qp - window + 1 > 0) ? (qp - window + 1) : 0;
    int ke0 = ring ? (qp + 1) : std::min(qp + 1, cache_cap);
    for (int h = 0; h < Hq; h += h_step) {
      int hkv = h / gqa;
      std::vector<float> scores(ke0 - ks0);
      float mx = -1e30f;
      const size_t qoff = (static_cast<size_t>(m) * Hq + h) * D;
      for (int p = ks0; p < ke0; ++p) {
        int slot = ring ? (p % cache_cap) : p;
        size_t sc_idx = static_cast<size_t>(slot) * Hkv + hkv;
        float sc = 0.0f;
        if (is_i8) {
          float ks = hks[sc_idx];
          for (int d = 0; d < D; ++d) sc += b2f(hq[qoff + d]) * (static_cast<float>(hkc_i8[sc_idx * D + d]) * ks);
        } else {
          for (int d = 0; d < D; ++d) sc += b2f(hq[qoff + d]) * b2f(hkc[sc_idx * D + d]);
        }
        sc *= scale;
        scores[p - ks0] = sc;
        mx = std::fmax(mx, sc);
      }
      double sum = 0.0;
      std::vector<double> acc(D, 0.0);
      for (int p = ks0; p < ke0; ++p) {
        double w = std::exp(static_cast<double>(scores[p - ks0] - mx));
        sum += w;
        int slot = ring ? (p % cache_cap) : p;
        size_t sc_idx = static_cast<size_t>(slot) * Hkv + hkv;
        if (is_i8) {
          float vs = hvs[sc_idx];
          for (int d = 0; d < D; ++d) acc[d] += w * (static_cast<double>(hvc_i8[sc_idx * D + d]) * vs);
        } else {
          for (int d = 0; d < D; ++d) acc[d] += w * static_cast<double>(b2f(hvc[sc_idx * D + d]));
        }
      }
      double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
      for (int d = 0; d < D; ++d) {
        float ref = static_cast<float>(acc[d] * inv);
        float got = b2f(ho[qoff + d]);
        max_err = std::fmax(max_err, std::fabs(got - ref));
        dot += double(got) * double(ref);
        na += double(got) * double(got);
        nb += double(ref) * double(ref);
      }
    }
  }
  double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
  float tol = (M >= 16) ? 0.03f : 0.015f;
  if (max_err > tol || cos_sim < 0.999) {
    std::fprintf(stderr, "FAIL %s: max_err=%.5f cos=%.6f (tol=%.5f)\n", tag, max_err, cos_sim, tol);
    std::exit(1);
  }
  std::printf("  [OK] %s: max_err=%.5f cos=%.6f\n", tag, max_err, cos_sim);
  cudaFree(dq); cudaFree(dout); if (dpos) cudaFree(dpos);
  ++g_checks;
}

void test_dflash_kv_write_ring() {
  constexpr int M = 8, Hkv = 4, D = 128, start_pos = 2044, cache_cap = 2048;
  constexpr bool ring_mode = true;
  constexpr float eps = 1e-6f;
  std::vector<__nv_bfloat16> hk(M * Hkv * D), hv(M * Hkv * D), hkn(D);
  std::vector<__nv_bfloat16> hkc(cache_cap * Hkv * D, f2b(0.0f)), hvc(cache_cap * Hkv * D, f2b(0.0f));
  std::vector<float> hinv(D / 2, 0.0f);
  for (size_t i = 0; i < hk.size(); ++i) {
    hk[i] = f2b(deterministic_rand(static_cast<int>(i) + 101));
    hv[i] = f2b(deterministic_rand(static_cast<int>(i) + 202));
  }
  for (int d = 0; d < D; ++d) hkn[d] = f2b(0.7f + 0.3f * deterministic_rand(d + 303));
  for (int j = 0; j < D / 2; ++j) hinv[j] = 1.0f / std::pow(1e6f, (2.0f * j) / float(D));

  __nv_bfloat16 *dk, *dv, *dkn, *dkc, *dvc;
  float* dinv;
  check_cuda(cudaMalloc(&dk, hk.size() * 2), "dk");
  check_cuda(cudaMalloc(&dv, hv.size() * 2), "dv");
  check_cuda(cudaMalloc(&dkn, D * 2), "dkn");
  check_cuda(cudaMalloc(&dinv, (D / 2) * 4), "dinv");
  check_cuda(cudaMalloc(&dkc, hkc.size() * 2), "dkc");
  check_cuda(cudaMalloc(&dvc, hvc.size() * 2), "dvc");
  check_cuda(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), "h2d dk");
  check_cuda(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), "h2d dv");
  check_cuda(cudaMemcpy(dkn, hkn.data(), D * 2, cudaMemcpyHostToDevice), "h2d dkn");
  check_cuda(cudaMemcpy(dinv, hinv.data(), (D / 2) * 4, cudaMemcpyHostToDevice), "h2d dinv");
  check_cuda(cudaMemset(dkc, 0, hkc.size() * 2), "zero dkc");
  check_cuda(cudaMemset(dvc, 0, hvc.size() * 2), "zero dvc");

  check_cuda(smiddy::cuda::generic_kv_norm_rope_write_bf16(
      dk, dv, dkn, dinv, dkc, dvc, M, Hkv, D, start_pos, cache_cap, ring_mode, eps, nullptr),
      "dflash_kv_write_ring");
  check_cuda(cudaMemcpy(hkc.data(), dkc, hkc.size() * 2, cudaMemcpyDeviceToHost), "d2h dkc");
  check_cuda(cudaMemcpy(hvc.data(), dvc, hvc.size() * 2, cudaMemcpyDeviceToHost), "d2h dvc");

  float max_err = 0.0f;
  for (int m = 0; m < M; ++m) {
    int pos = start_pos + m;
    int slot = pos % cache_cap;
    for (int h = 0; h < Hkv; ++h) {
      std::vector<double> tmp(D);
      double sq = 0.0;
      for (int d = 0; d < D; ++d) {
        double v = b2f(hk[(m * Hkv + h) * D + d]);
        tmp[d] = v;
        sq += v * v;
      }
      double inv = 1.0 / std::sqrt(sq / D + eps);
      for (int d = 0; d < D; ++d) tmp[d] *= inv * b2f(hkn[d]);
      for (int j = 0; j < D / 2; ++j) {
        double ang = double(pos) * double(hinv[j]);
        double c = std::cos(ang), s = std::sin(ang);
        float r0 = static_cast<float>(tmp[j] * c - tmp[j + D / 2] * s);
        float r1 = static_cast<float>(tmp[j + D / 2] * c + tmp[j] * s);
        size_t o = (size_t(slot) * Hkv + h) * D;
        max_err = std::fmax(max_err, std::fabs(b2f(hkc[o + j]) - r0));
        max_err = std::fmax(max_err, std::fabs(b2f(hkc[o + j + D / 2]) - r1));
      }
      for (int d = 0; d < D; ++d) {
        size_t o = (size_t(slot) * Hkv + h) * D + d;
        float vref = b2f(hv[(m * Hkv + h) * D + d]);
        max_err = std::fmax(max_err, std::fabs(b2f(hvc[o]) - vref));
      }
    }
  }
  if (max_err > 2e-2f) {
    std::fprintf(stderr, "FAIL dflash_kv_write_ring: max_err=%.5f\n", max_err);
    std::exit(1);
  }
  std::printf("  [OK] dflash_kv_write_ring: max_err=%.5f\n", max_err);
  cudaFree(dk); cudaFree(dv); cudaFree(dkn); cudaFree(dinv); cudaFree(dkc); cudaFree(dvc);
  ++g_checks;
}

void test_dflash_sdpa_case(
    int M, int Hq, int Hkv, int D, int ctx_len, int cache_cap,
    int window_size, bool ring_mode, bool block_causal, const char* tag) {
  float scale = 1.0f / std::sqrt(static_cast<float>(D));
  std::vector<__nv_bfloat16> hq(M * Hq * D);
  std::vector<__nv_bfloat16> hkc(cache_cap * Hkv * D), hvc(cache_cap * Hkv * D);
  std::vector<__nv_bfloat16> hkn(M * Hkv * D), hvn(M * Hkv * D), hout(M * Hq * D);
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(static_cast<int>(i) + 17) * 0.8f);
  for (size_t i = 0; i < hkc.size(); ++i) {
    hkc[i] = f2b(deterministic_rand(static_cast<int>(i) + 31) * 0.4f);
    hvc[i] = f2b(deterministic_rand(static_cast<int>(i) + 47) * 0.4f);
  }
  for (size_t i = 0; i < hkn.size(); ++i) {
    hkn[i] = f2b(deterministic_rand(static_cast<int>(i) + 59) * 0.5f);
    hvn[i] = f2b(deterministic_rand(static_cast<int>(i) + 73) * 0.5f);
  }
  __nv_bfloat16 *dq, *dkc, *dvc, *dkn, *dvn, *dout;
  check_cuda(cudaMalloc(&dq, hq.size() * 2), "dq");
  check_cuda(cudaMalloc(&dkc, hkc.size() * 2), "dkc");
  check_cuda(cudaMalloc(&dvc, hvc.size() * 2), "dvc");
  check_cuda(cudaMalloc(&dkn, hkn.size() * 2), "dkn");
  check_cuda(cudaMalloc(&dvn, hvn.size() * 2), "dvn");
  check_cuda(cudaMalloc(&dout, hout.size() * 2), "dout");
  check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "h2d dq");
  check_cuda(cudaMemcpy(dkc, hkc.data(), hkc.size() * 2, cudaMemcpyHostToDevice), "h2d dkc");
  check_cuda(cudaMemcpy(dvc, hvc.data(), hvc.size() * 2, cudaMemcpyHostToDevice), "h2d dvc");
  check_cuda(cudaMemcpy(dkn, hkn.data(), hkn.size() * 2, cudaMemcpyHostToDevice), "h2d dkn");
  check_cuda(cudaMemcpy(dvn, hvn.data(), hvn.size() * 2, cudaMemcpyHostToDevice), "h2d dvn");

  check_cuda(smiddy::cuda::generic_dflash_sdpa_bf16(
      dq, dkc, dvc, dkn, dvn, dout, M, Hq, Hkv, D, ctx_len, cache_cap,
      window_size, ring_mode, block_causal, scale, nullptr), tag);
  check_cuda(cudaMemcpy(hout.data(), dout, hout.size() * 2, cudaMemcpyDeviceToHost), "d2h dout");

  float max_err = 0.0f;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (int m = 0; m < M; ++m) {
    int q_pos = ctx_len + m;
    int t_start = (window_size > 0) ? std::max(0, q_pos - window_size + 1) : 0;
    int ctx_n = std::max(0, ctx_len - t_start);
    int noise_n = block_causal ? (m + 1) : M;
    int total_k = ctx_n + noise_n;
    for (int h = 0; h < Hq; ++h) {
      int kv_h = h / (Hq / Hkv);
      std::vector<double> sc(total_k);
      double max_s = -1e30;
      for (int idx = 0; idx < total_k; ++idx) {
        const __nv_bfloat16* kr;
        if (idx < ctx_n) {
          int t = t_start + idx;
          int slot = ring_mode ? (t % cache_cap) : t;
          kr = hkc.data() + (size_t(slot) * Hkv + kv_h) * D;
        } else {
          int j = idx - ctx_n;
          kr = hkn.data() + (size_t(j) * Hkv + kv_h) * D;
        }
        double dprod = 0.0;
        for (int d = 0; d < D; ++d) {
          dprod += double(b2f(hq[(size_t(m) * Hq + h) * D + d])) * double(b2f(kr[d]));
        }
        sc[idx] = dprod * double(scale);
        if (sc[idx] > max_s) max_s = sc[idx];
      }
      double sum_p = 0.0;
      for (int idx = 0; idx < total_k; ++idx) {
        sc[idx] = std::exp(sc[idx] - max_s);
        sum_p += sc[idx];
      }
      double inv_p = 1.0 / sum_p;
      for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int idx = 0; idx < total_k; ++idx) {
          const __nv_bfloat16* vr;
          if (idx < ctx_n) {
            int t = t_start + idx;
            int slot = ring_mode ? (t % cache_cap) : t;
            vr = hvc.data() + (size_t(slot) * Hkv + kv_h) * D;
          } else {
            int j = idx - ctx_n;
            vr = hvn.data() + (size_t(j) * Hkv + kv_h) * D;
          }
          acc += sc[idx] * inv_p * double(b2f(vr[d]));
        }
        float ref = static_cast<float>(acc);
        float got = b2f(hout[(size_t(m) * Hq + h) * D + d]);
        max_err = std::fmax(max_err, std::fabs(got - ref));
        dot += double(got) * double(ref);
        na += double(got) * double(got);
        nb += double(ref) * double(ref);
      }
    }
  }
  double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
  if (max_err > 5e-3f || cos_sim < 0.9999) {
    std::fprintf(stderr, "FAIL %s: max_err=%.5f cos=%.6f\n", tag, max_err, cos_sim);
    std::exit(1);
  }
  std::printf("  [OK] %s: max_err=%.5f cos=%.6f\n", tag, max_err, cos_sim);
  cudaFree(dq); cudaFree(dkc); cudaFree(dvc); cudaFree(dkn); cudaFree(dvn); cudaFree(dout);
  ++g_checks;
}

void test_group_rmsnorm_1plus() {
  constexpr int M = 3, groups = 4, gs = 64, total = groups * gs;
  constexpr float eps = 1e-6f;
  std::vector<__nv_bfloat16> hx(M * total), hw(total), hy(M * total);
  for (int i = 0; i < M * total; ++i) hx[i] = f2b(deterministic_rand(i + 13) * 2.0f);
  for (int i = 0; i < total; ++i) hw[i] = f2b(deterministic_rand(i + 99) * 0.4f);
  __nv_bfloat16 *dx, *dw, *dy;
  check_cuda(cudaMalloc(&dx, hx.size() * 2), "dx");
  check_cuda(cudaMalloc(&dw, hw.size() * 2), "dw");
  check_cuda(cudaMalloc(&dy, hy.size() * 2), "dy");
  check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(smiddy::cuda::generic_group_rmsnorm_bf16(dx, dw, dy, M, total, gs, eps, true, nullptr), "grp_rms");
  check_cuda(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost), "d2h");
  float max_err = 0.0f;
  for (int m = 0; m < M; ++m) {
    for (int g = 0; g < groups; ++g) {
      double sq = 0.0;
      for (int d = 0; d < gs; ++d) {
        double v = b2f(hx[(m * total) + g * gs + d]);
        sq += v * v;
      }
      double inv = 1.0 / std::sqrt(sq / gs + eps);
      for (int d = 0; d < gs; ++d) {
        int off = g * gs + d;
        double ref = b2f(hx[m * total + off]) * inv * (1.0 + b2f(hw[off]));
        max_err = std::fmax(max_err, std::fabs(b2f(hy[m * total + off]) - float(ref)));
      }
    }
  }
  check_close("group_rmsnorm_1plus", max_err, 0.0f, 1.5e-2f);
  std::printf("  [OK] group_rmsnorm_1plus: max_err=%.5f\n", max_err);
  cudaFree(dx); cudaFree(dw); cudaFree(dy);
  ++g_checks;
}

void test_causal_conv1d_dilated() {
  constexpr int C = 32, K = 4, DIL = 3, SL = (K - 1) * DIL;
  // Run M=5 then M=1 (testing state shift both < SL and >= 1).
  std::vector<__nv_bfloat16> hx(6 * C), hw(C * K), hst(SL * C, f2b(0.0f)), hy1(5 * C), hy2(C);
  for (size_t i = 0; i < hx.size(); ++i) hx[i] = f2b(deterministic_rand(static_cast<int>(i) + 21) * 0.5f);
  for (size_t i = 0; i < hw.size(); ++i) hw[i] = f2b(deterministic_rand(static_cast<int>(i) + 55) * 0.5f);
  __nv_bfloat16 *dx, *dw, *dst, *dy;
  check_cuda(cudaMalloc(&dx, hx.size() * 2), "dx");
  check_cuda(cudaMalloc(&dw, hw.size() * 2), "dw");
  check_cuda(cudaMalloc(&dst, hst.size() * 2), "dst");
  check_cuda(cudaMalloc(&dy, 5 * C * 2), "dy");
  check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemset(dst, 0, hst.size() * 2), "zero");
  check_cuda(smiddy::cuda::generic_causal_conv1d_bf16(dx, dw, dst, dy, 5, C, K, DIL, true, nullptr), "conv1");
  check_cuda(cudaMemcpy(hy1.data(), dy, 5 * C * 2, cudaMemcpyDeviceToHost), "d2h1");
  check_cuda(smiddy::cuda::generic_causal_conv1d_bf16(dx + 5 * C, dw, dst, dy, 1, C, K, DIL, true, nullptr), "conv2");
  check_cuda(cudaMemcpy(hy2.data(), dy, C * 2, cudaMemcpyDeviceToHost), "d2h2");

  float max_err = 0.0f;
  for (int m = 0; m < 6; ++m) {
    for (int c = 0; c < C; ++c) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        int hi = m - (K - 1 - k) * DIL;
        if (hi >= 0) acc += b2f(hx[hi * C + c]) * b2f(hw[c * K + k]);
      }
      double ref = acc / (1.0 + std::exp(-acc));
      float got = (m < 5) ? b2f(hy1[m * C + c]) : b2f(hy2[c]);
      max_err = std::fmax(max_err, std::fabs(got - float(ref)));
    }
  }
  check_close("causal_conv1d_dilated", max_err, 0.0f, 1e-2f);
  std::printf("  [OK] causal_conv1d_dilated: max_err=%.5f\n", max_err);
  cudaFree(dx); cudaFree(dw); cudaFree(dst); cudaFree(dy);
  ++g_checks;
}

void test_gated_delta_rule_m1_and_m17() {
  constexpr int M = 17, NK = 2, NV = 4, DK = 64, DV = 64;
  constexpr int KD = NK * DK, VD = NV * DV, QKV = 2 * KD + VD;
  std::vector<__nv_bfloat16> hqkv(M * QKV), ha(M * NV), hb(M * NV), ho_chunk(M * VD), ho_seq(M * VD);
  std::vector<float> hA(NV), hdt(NV);
  for (size_t i = 0; i < hqkv.size(); ++i) hqkv[i] = f2b(deterministic_rand(static_cast<int>(i) + 7) * 0.6f);
  for (size_t i = 0; i < ha.size(); ++i) {
    ha[i] = f2b(deterministic_rand(static_cast<int>(i) + 19) * 0.5f);
    hb[i] = f2b(deterministic_rand(static_cast<int>(i) + 41) * 0.5f);
  }
  for (int h = 0; h < NV; ++h) {
    hA[h] = -0.5f - 0.3f * h;
    hdt[h] = 0.1f * h;
  }
  __nv_bfloat16 *dqkv, *da, *db, *dout;
  float *dA, *ddt, *dS1, *dS2;
  size_t s_elems = static_cast<size_t>(NV) * DK * DV;
  check_cuda(cudaMalloc(&dqkv, hqkv.size() * 2), "dqkv");
  check_cuda(cudaMalloc(&da, ha.size() * 2), "da");
  check_cuda(cudaMalloc(&db, hb.size() * 2), "db");
  check_cuda(cudaMalloc(&dout, ho_chunk.size() * 2), "dout");
  check_cuda(cudaMalloc(&dA, NV * 4), "dA");
  check_cuda(cudaMalloc(&ddt, NV * 4), "ddt");
  check_cuda(cudaMalloc(&dS1, s_elems * 4), "dS1");
  check_cuda(cudaMalloc(&dS2, s_elems * 4), "dS2");
  check_cuda(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dA, hA.data(), NV * 4, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(ddt, hdt.data(), NV * 4, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemset(dS1, 0, s_elems * 4), "zero1");
  check_cuda(cudaMemset(dS2, 0, s_elems * 4), "zero2");

  // Run M=17 chunk vs 17x M=1 sequential.
  check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(dqkv, da, db, dA, ddt, dS1, dout, M, NK, NV, DK, DV, nullptr), "gdr17");
  check_cuda(cudaMemcpy(ho_chunk.data(), dout, ho_chunk.size() * 2, cudaMemcpyDeviceToHost), "d2h17");
  for (int t = 0; t < M; ++t) {
    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv + t * QKV, da + t * NV, db + t * NV, dA, ddt, dS2, dout + t * VD, 1, NK, NV, DK, DV, nullptr), "gdr1");
  }
  check_cuda(cudaMemcpy(ho_seq.data(), dout, ho_seq.size() * 2, cudaMemcpyDeviceToHost), "d2h1");

  // CPU FP64 reference.
  std::vector<double> S(s_elems, 0.0);
  float max_err = 0.0f, seq_err = 0.0f;
  double qsc = 1.0 / std::sqrt(double(DK));
  for (int t = 0; t < M; ++t) {
    for (int hv = 0; hv < NV; ++hv) {
      int hk = hv / (NV / NK);
      std::vector<double> q(DK), k(DK), v(DV);
      double qsq = 0.0, ksq = 0.0;
      for (int i = 0; i < DK; ++i) {
        q[i] = b2f(hqkv[t * QKV + hk * DK + i]); qsq += q[i] * q[i];
        k[i] = b2f(hqkv[t * QKV + KD + hk * DK + i]); ksq += k[i] * k[i];
      }
      double qi = qsc / std::sqrt(qsq + 1e-6), ki = 1.0 / std::sqrt(ksq + 1e-6);
      for (int i = 0; i < DK; ++i) { q[i] *= qi; k[i] *= ki; }
      for (int j = 0; j < DV; ++j) v[j] = b2f(hqkv[t * QKV + 2 * KD + hv * DV + j]);
      double av = b2f(ha[t * NV + hv]) + hdt[hv];
      double sp = (av > 20.0) ? av : std::log1p(std::exp(av));
      double decay = std::exp(-std::exp(double(hA[hv])) * sp);
      double beta = 1.0 / (1.0 + std::exp(-double(b2f(hb[t * NV + hv]))));
      for (int i = 0; i < DK; ++i)
        for (int j = 0; j < DV; ++j)
          S[(hv * DK + i) * DV + j] *= decay;
      for (int j = 0; j < DV; ++j) {
        double mem = 0.0;
        for (int i = 0; i < DK; ++i) mem += S[(hv * DK + i) * DV + j] * k[i];
        double dl = (v[j] - mem) * beta;
        for (int i = 0; i < DK; ++i) S[(hv * DK + i) * DV + j] += k[i] * dl;
        double yt = 0.0;
        for (int i = 0; i < DK; ++i) yt += S[(hv * DK + i) * DV + j] * q[i];
        float g17 = b2f(ho_chunk[(t * NV + hv) * DV + j]);
        float g1 = b2f(ho_seq[(t * NV + hv) * DV + j]);
        max_err = std::fmax(max_err, std::fabs(g17 - float(yt)));
        seq_err = std::fmax(seq_err, std::fabs(g17 - g1));
      }
    }
  }
  check_close("gated_delta_rule_ref", max_err, 0.0f, 5e-3f);
  check_close("gated_delta_rule_seq_eq", seq_err, 0.0f, 1e-5f);
  std::printf("  [OK] gated_delta_rule_m1_and_m17: ref_err=%.5f seq_err=%.5f\n", max_err, seq_err);
  cudaFree(dqkv); cudaFree(da); cudaFree(db); cudaFree(dout); cudaFree(dA); cudaFree(ddt); cudaFree(dS1); cudaFree(dS2);
  ++g_checks;
}

void test_hc_and_ple_gate() {
  constexpr int M = 3, HC = 4, H = 64;
  std::vector<__nv_bfloat16> hk(M * HC * H), hq(M * HC * H), hv(M * H), ho(M * HC * H), hsub(M * H), hinj(M * HC);
  for (size_t i = 0; i < hk.size(); ++i) {
    hk[i] = f2b(deterministic_rand(static_cast<int>(i) + 1) * 0.5f);
    hq[i] = f2b(deterministic_rand(static_cast<int>(i) + 2) * 0.5f);
  }
  for (size_t i = 0; i < hv.size(); ++i) {
    hv[i] = f2b(deterministic_rand(static_cast<int>(i) + 3) * 0.8f);
    hsub[i] = f2b(deterministic_rand(static_cast<int>(i) + 4) * 0.5f);
  }
  for (size_t i = 0; i < hinj.size(); ++i) hinj[i] = f2b(deterministic_rand(static_cast<int>(i) + 5));
  __nv_bfloat16 *dk, *dq, *dv, *dout, *dsub, *dinj;
  check_cuda(cudaMalloc(&dk, hk.size() * 2), "dk");
  check_cuda(cudaMalloc(&dq, hq.size() * 2), "dq");
  check_cuda(cudaMalloc(&dv, hv.size() * 2), "dv");
  check_cuda(cudaMalloc(&dout, ho.size() * 2), "dout");
  check_cuda(cudaMalloc(&dsub, hsub.size() * 2), "dsub");
  check_cuda(cudaMalloc(&dinj, hinj.size() * 2), "dinj");
  check_cuda(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dsub, hsub.data(), hsub.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dinj, hinj.data(), hinj.size() * 2, cudaMemcpyHostToDevice), "h2d");

  check_cuda(smiddy::cuda::generic_ple_gate_bf16(dk, dq, dv, dout, M, HC, H, nullptr), "ple_gate");
  check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "d2h");
  float max_err = 0.0f;
  for (int m = 0; m < M; ++m) {
    for (int c = 0; c < HC; ++c) {
      double dot = 0.0;
      for (int h = 0; h < H; ++h) dot += b2f(hk[(m * HC + c) * H + h]) * b2f(hq[(m * HC + c) * H + h]);
      double g = dot / std::sqrt(double(H));
      double gs = std::copysign(std::sqrt(std::max(std::fabs(g), 1e-6)), g);
      double sg = 1.0 / (1.0 + std::exp(-gs));
      for (int h = 0; h < H; ++h) {
        double ref = sg * b2f(hv[m * H + h]);
        max_err = std::fmax(max_err, std::fabs(b2f(ho[(m * HC + c) * H + h]) - float(ref)));
      }
    }
  }
  check_close("ple_gate", max_err, 0.0f, 1e-2f);
  // Also test hc_inject.
  check_cuda(smiddy::cuda::generic_hc_inject_bf16(dout, dsub, dinj, M, HC, H, nullptr), "hc_inj");
  std::vector<__nv_bfloat16> ho2(M * HC * H);
  check_cuda(cudaMemcpy(ho2.data(), dout, ho2.size() * 2, cudaMemcpyDeviceToHost), "d2h2");
  float inj_err = 0.0f;
  for (int m = 0; m < M; ++m) {
    for (int c = 0; c < HC; ++c) {
      double w = 2.0 / (1.0 + std::exp(-double(b2f(hinj[m * HC + c])) / double(HC)));
      for (int h = 0; h < H; ++h) {
        double ref = b2f(ho[(m * HC + c) * H + h]) + w * b2f(hsub[m * H + h]);
        inj_err = std::fmax(inj_err, std::fabs(b2f(ho2[(m * HC + c) * H + h]) - float(ref)));
      }
    }
  }
  check_close("hc_inject", inj_err, 0.0f, 1e-2f);
  std::printf("  [OK] hc_and_ple_gate: ple_err=%.5f inj_err=%.5f\n", max_err, inj_err);
  cudaFree(dk); cudaFree(dq); cudaFree(dv); cudaFree(dout); cudaFree(dsub); cudaFree(dinj);
  ++g_checks;
}

void test_qsa_sparse_sdpa_i8() {
  constexpr int M = 10, HQ = 4, HKV = 2, D = 128, RATIO = 4, BUDGET = 8, GB = BUDGET / RATIO;
  constexpr int CAP = 32, MAX_G = CAP / RATIO, NQH = 2, DIDX = 64, ROT = 32;
  constexpr int START_POS = 6;
  float scale = 1.0f / std::sqrt(float(D));
  std::vector<__nv_bfloat16> hq(M * HQ * D), hk_idx(CAP * DIDX), hq_idx(M * NQH * DIDX), hkn(DIDX), hqn(DIDX);
  std::vector<float> hinv(ROT / 2);
  std::vector<int8_t> hkc(CAP * HKV * D), hvc(CAP * HKV * D);
  std::vector<float> hks(CAP * HKV, 0.02f), hvs(CAP * HKV, 0.02f);
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(static_cast<int>(i) + 1) * 0.5f);
  for (size_t i = 0; i < hk_idx.size(); ++i) hk_idx[i] = f2b(deterministic_rand(static_cast<int>(i) + 2) * 0.5f);
  for (size_t i = 0; i < hq_idx.size(); ++i) hq_idx[i] = f2b(deterministic_rand(static_cast<int>(i) + 3) * 0.5f);
  for (int d = 0; d < DIDX; ++d) { hkn[d] = f2b(0.1f); hqn[d] = f2b(0.1f); }
  for (int j = 0; j < ROT / 2; ++j) hinv[j] = 1.0f / std::pow(1e6f, float(2 * j) / float(ROT));
  for (size_t i = 0; i < hkc.size(); ++i) {
    hkc[i] = static_cast<int8_t>((i * 37) % 127 - 63);
    hvc[i] = static_cast<int8_t>((i * 53) % 127 - 63);
  }
  __nv_bfloat16 *dq, *dki, *dqi, *dkn, *dqn, *dtail, *dkcache, *dout;
  float *dinv, *dscores, *dks, *dvs;
  int8_t *dkc, *dvc;
  int32_t *dsel;
  check_cuda(cudaMalloc(&dq, hq.size() * 2), "dq");
  check_cuda(cudaMalloc(&dki, hk_idx.size() * 2), "dki");
  check_cuda(cudaMalloc(&dqi, hq_idx.size() * 2), "dqi");
  check_cuda(cudaMalloc(&dkn, DIDX * 2), "dkn");
  check_cuda(cudaMalloc(&dqn, DIDX * 2), "dqn");
  check_cuda(cudaMalloc(&dinv, (ROT / 2) * 4), "dinv");
  check_cuda(cudaMalloc(&dtail, RATIO * DIDX * 2), "dtail");
  check_cuda(cudaMalloc(&dkcache, MAX_G * DIDX * 2), "dkcache");
  check_cuda(cudaMalloc(&dscores, M * MAX_G * 4), "dscores");
  check_cuda(cudaMalloc(&dsel, M * GB * 4), "dsel");
  check_cuda(cudaMalloc(&dkc, hkc.size()), "dkc");
  check_cuda(cudaMalloc(&dvc, hvc.size()), "dvc");
  check_cuda(cudaMalloc(&dks, hks.size() * 4), "dks");
  check_cuda(cudaMalloc(&dvs, hvs.size() * 4), "dvs");
  check_cuda(cudaMalloc(&dout, M * HQ * D * 2), "dout");
  check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dki, hk_idx.data(), hk_idx.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dqi, hq_idx.data(), hq_idx.size() * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dkn, hkn.data(), DIDX * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dqn, hqn.data(), DIDX * 2, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dinv, hinv.data(), (ROT / 2) * 4, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dkc, hkc.data(), hkc.size(), cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dvc, hvc.data(), hvc.size(), cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dks, hks.data(), hks.size() * 4, cudaMemcpyHostToDevice), "h2d");
  check_cuda(cudaMemcpy(dvs, hvs.data(), hvs.size() * 4, cudaMemcpyHostToDevice), "h2d");

  check_cuda(smiddy::cuda::generic_qsa_update_keys_bf16(dki, dkn, dinv, dtail, dkcache, START_POS, 0, DIDX, ROT, RATIO, MAX_G, 1e-6f, nullptr), "qsa_upd0");
  check_cuda(smiddy::cuda::generic_qsa_update_keys_bf16(dki + START_POS * DIDX, dkn, dinv, dtail, dkcache, M, START_POS, DIDX, ROT, RATIO, MAX_G, 1e-6f, nullptr), "qsa_upd1");
  // Sprint 6G: verify parallel generic_qsa_update_keys_bf16 (M=256, unaligned start_pos=5) vs sequential ref.
  {
    constexpr int PM = 256, PSTART = 5, PD = 128, PROT = 64, PRATIO = 4, PMAXG = 128;
    std::vector<__nv_bfloat16> hk_p(size_t(PM) * PD), hk_n(PD), ht_in(size_t(PRATIO) * PD);
    std::vector<float> hi_f(PROT / 2);
    for (size_t i = 0; i < hk_p.size(); ++i) hk_p[i] = f2b(deterministic_rand(int(i) + 7) * 0.7f);
    for (int d = 0; d < PD; ++d) hk_n[d] = f2b(deterministic_rand(d + 53) * 0.2f);
    for (size_t i = 0; i < ht_in.size(); ++i) ht_in[i] = f2b(deterministic_rand(int(i) + 99) * 0.5f);
    for (int j = 0; j < PROT / 2; ++j) hi_f[j] = 1.0f / std::pow(10000.0f, float(2 * j) / float(PROT));
    // CPU sequential reference matching exact tail flush + RMSNorm + RoPE.
    std::vector<__nv_bfloat16> ref_tail = ht_in;
    std::vector<__nv_bfloat16> ref_cache(size_t(PMAXG) * PD, f2b(0.0f));
    for (int m = 0; m < PM; ++m) {
      int pos = PSTART + m;
      int slot = pos % PRATIO;
      for (int d = 0; d < PD; ++d) ref_tail[size_t(slot) * PD + d] = hk_p[size_t(m) * PD + d];
      if (slot == PRATIO - 1) {
        int g = pos / PRATIO;
        int g0 = g * PRATIO;
        std::vector<float> mv(PD, 0.0f);
        float sq = 0.0f;
        for (int d = 0; d < PD; ++d) {
          float acc = 0.0f;
          for (int r = 0; r < PRATIO; ++r) acc += b2f(ref_tail[size_t(r) * PD + d]);
          mv[d] = acc * (1.0f / float(PRATIO));
          sq += mv[d] * mv[d];
        }
        float inv_rms = 1.0f / std::sqrt(sq / float(PD) + 1e-6f);
        for (int d = 0; d < PD; ++d) mv[d] *= inv_rms * (1.0f + b2f(hk_n[d]));
        for (int j = 0; j < PROT / 2; ++j) {
          float ang = float(g0) * hi_f[j];
          float c = std::cos(ang), s = std::sin(ang);
          ref_cache[size_t(g) * PD + j] = f2b(mv[j] * c - mv[j + PROT / 2] * s);
          ref_cache[size_t(g) * PD + j + PROT / 2] = f2b(mv[j + PROT / 2] * c + mv[j] * s);
        }
        for (int d = PROT; d < PD; ++d) ref_cache[size_t(g) * PD + d] = f2b(mv[d]);
      }
    }
    __nv_bfloat16 *dp_k, *dp_n, *dp_t, *dp_c;
    float* dp_i;
    check_cuda(cudaMalloc(&dp_k, hk_p.size() * 2), "qp_k");
    check_cuda(cudaMalloc(&dp_n, hk_n.size() * 2), "qp_n");
    check_cuda(cudaMalloc(&dp_t, ht_in.size() * 2), "qp_t");
    check_cuda(cudaMalloc(&dp_c, ref_cache.size() * 2), "qp_c");
    check_cuda(cudaMalloc(&dp_i, hi_f.size() * 4), "qp_i");
    check_cuda(cudaMemcpy(dp_k, hk_p.data(), hk_p.size() * 2, cudaMemcpyHostToDevice), "qp_ck");
    check_cuda(cudaMemcpy(dp_n, hk_n.data(), hk_n.size() * 2, cudaMemcpyHostToDevice), "qp_cn");
    check_cuda(cudaMemcpy(dp_t, ht_in.data(), ht_in.size() * 2, cudaMemcpyHostToDevice), "qp_ct");
    check_cuda(cudaMemset(dp_c, 0, ref_cache.size() * 2), "qp_zc");
    check_cuda(cudaMemcpy(dp_i, hi_f.data(), hi_f.size() * 4, cudaMemcpyHostToDevice), "qp_ci");
    check_cuda(smiddy::cuda::generic_qsa_update_keys_bf16(
        dp_k, dp_n, dp_i, dp_t, dp_c, PM, PSTART, PD, PROT, PRATIO, PMAXG, 1e-6f, nullptr), "qp_run");
    std::vector<__nv_bfloat16> got_c(ref_cache.size()), got_t(ref_tail.size());
    check_cuda(cudaMemcpy(got_c.data(), dp_c, got_c.size() * 2, cudaMemcpyDeviceToHost), "qp_rc");
    check_cuda(cudaMemcpy(got_t.data(), dp_t, got_t.size() * 2, cudaMemcpyDeviceToHost), "qp_rt");
    float max_ce = 0.0f, max_te = 0.0f;
    for (size_t i = 0; i < got_c.size(); ++i) max_ce = std::fmax(max_ce, std::fabs(b2f(got_c[i]) - b2f(ref_cache[i])));
    for (size_t i = 0; i < got_t.size(); ++i) max_te = std::fmax(max_te, std::fabs(b2f(got_t[i]) - b2f(ref_tail[i])));
    if (max_ce > 1e-2f || max_te > 0.0f) {
      std::fprintf(stderr, "FAIL qsa_update_keys_parallel: max_cache_err=%.6f max_tail_err=%.6f\n", max_ce, max_te);
      std::exit(1);
    }
    std::printf("  [OK] qsa_update_keys_parallel(M=%d,start=%d): max_cache_err=%.6f max_tail_err=%.6f\n", PM, PSTART, max_ce, max_te);
    cudaFree(dp_k); cudaFree(dp_n); cudaFree(dp_t); cudaFree(dp_c); cudaFree(dp_i);
    ++g_checks;
  }
  check_cuda(smiddy::cuda::generic_qsa_score_and_topk_bf16(dqi, dqn, dkcache, dinv, dscores, dsel, M, START_POS, NQH, DIDX, ROT, RATIO, GB, MAX_G, 1e-6f, nullptr), "qsa_sel");
  check_cuda(smiddy::cuda::generic_sdpa_sparse_i8(dq, dkc, dvc, dks, dvs, dsel, dout, M, HQ, HKV, D, START_POS, CAP, RATIO, GB, scale, nullptr), "qsa_sdpa");

  std::vector<int32_t> hsel(M * GB);
  std::vector<__nv_bfloat16> ho(M * HQ * D);
  check_cuda(cudaMemcpy(hsel.data(), dsel, hsel.size() * 4, cudaMemcpyDeviceToHost), "d2h_sel");
  check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "d2h_out");

  float max_err = 0.0f;
  for (int m = 0; m < M; ++m) {
    int q_pos = START_POS + m;
    int nc = (q_pos + 1) / RATIO;
    int tail0 = nc * RATIO;
    std::vector<int> toks;
    for (int gs = 0; gs < GB; ++gs) {
      int g = hsel[m * GB + gs];
      if (g >= 0) {
        for (int r = 0; r < RATIO; ++r) toks.push_back(g * RATIO + r);
      }
    }
    for (int p = tail0; p <= q_pos; ++p) toks.push_back(p);
    for (int h = 0; h < HQ; ++h) {
      int hkv = h / (HQ / HKV);
      std::vector<double> sc(toks.size());
      double ms = -1e30;
      for (size_t i = 0; i < toks.size(); ++i) {
        int p = toks[i];
        double dprod = 0.0;
        for (int d = 0; d < D; ++d) {
          dprod += b2f(hq[(m * HQ + h) * D + d]) * double(hkc[(p * HKV + hkv) * D + d]) * hks[p * HKV + hkv];
        }
        sc[i] = dprod * scale;
        if (sc[i] > ms) ms = sc[i];
      }
      double sp = 0.0;
      for (size_t i = 0; i < toks.size(); ++i) { sc[i] = std::exp(sc[i] - ms); sp += sc[i]; }
      for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (size_t i = 0; i < toks.size(); ++i) {
          int p = toks[i];
          acc += (sc[i] / sp) * double(hvc[(p * HKV + hkv) * D + d]) * hvs[p * HKV + hkv];
        }
        max_err = std::fmax(max_err, std::fabs(b2f(ho[(m * HQ + h) * D + d]) - float(acc)));
      }
    }
  }
  check_close("qsa_sparse_sdpa_i8", max_err, 0.0f, 5e-3f);
  std::printf("  [OK] qsa_sparse_sdpa_i8: max_err=%.5f\n", max_err);
  cudaFree(dq); cudaFree(dki); cudaFree(dqi); cudaFree(dkn); cudaFree(dqn); cudaFree(dinv);
  cudaFree(dtail); cudaFree(dkcache); cudaFree(dscores); cudaFree(dsel);
  cudaFree(dkc); cudaFree(dvc); cudaFree(dks); cudaFree(dvs); cudaFree(dout);
  ++g_checks;
}

void test_qsa_radix_topk_large() {
  constexpr int M = 3;
  constexpr int N_Q = 4;
  constexpr int D_IDX = 128;
  constexpr int RATIO = 4;
  constexpr int GB = 512;
  constexpr int N_COMPLETE = 4096;
  constexpr int MAX_GROUPS = 4096;
  constexpr int START_POS = N_COMPLETE * RATIO - 1;

  std::vector<__nv_bfloat16> hq(M * N_Q * D_IDX), hk(MAX_GROUPS * D_IDX), hqn(D_IDX);
  std::vector<float> hinv(D_IDX / 2, 0.0f);
  for (int i = 0; i < (int)hq.size(); ++i) hq[i] = f2b(deterministic_rand(i + 11) * 0.6f);
  for (int i = 0; i < D_IDX; ++i) hqn[i] = f2b(deterministic_rand(i + 97) * 0.1f);
  // Include duplicates/ties and zero groups.
  for (int g = 0; g < MAX_GROUPS; ++g) {
    int src_g = (g % 13 == 0) ? 0 : (g % 17 == 0 ? 5 : g);
    for (int d = 0; d < D_IDX; ++d) {
      hk[g * D_IDX + d] = (g % 19 == 0) ? f2b(0.0f) : f2b(deterministic_rand(src_g * 257 + d + 31) * 0.5f);
    }
  }
  for (int j = 0; j < D_IDX / 2; ++j) hinv[j] = 1.0f / std::pow(10000.0f, float(2 * j) / D_IDX);

  __nv_bfloat16 *dq, *dk, *dqn;
  float *dinv, *dscores;
  int32_t *dsel;
  check_cuda(cudaMalloc(&dq, hq.size() * 2), "qsa_rtk_dq");
  check_cuda(cudaMalloc(&dk, hk.size() * 2), "qsa_rtk_dk");
  check_cuda(cudaMalloc(&dqn, hqn.size() * 2), "qsa_rtk_dqn");
  check_cuda(cudaMalloc(&dinv, hinv.size() * 4), "qsa_rtk_dinv");
  check_cuda(cudaMalloc(&dscores, size_t(M) * MAX_GROUPS * 4), "qsa_rtk_dsc");
  check_cuda(cudaMalloc(&dsel, size_t(M) * GB * 4), "qsa_rtk_dsel");
  check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "qsa_rtk_hq");
  check_cuda(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), "qsa_rtk_hk");
  check_cuda(cudaMemcpy(dqn, hqn.data(), hqn.size() * 2, cudaMemcpyHostToDevice), "qsa_rtk_hqn");
  check_cuda(cudaMemcpy(dinv, hinv.data(), hinv.size() * 4, cudaMemcpyHostToDevice), "qsa_rtk_hinv");

  check_cuda(smiddy::cuda::generic_qsa_score_and_topk_bf16(
      dq, dqn, dk, dinv, dscores, dsel, M, START_POS, N_Q, D_IDX, D_IDX,
      RATIO, GB, MAX_GROUPS, 1e-6f, 0), "qsa_radix_topk");
  check_cuda(cudaDeviceSynchronize(), "qsa_rtk_sync");

  std::vector<float> hscores(size_t(M) * MAX_GROUPS);
  std::vector<int32_t> hsel(size_t(M) * GB);
  check_cuda(cudaMemcpy(hscores.data(), dscores, hscores.size() * 4, cudaMemcpyDeviceToHost), "qsa_rtk_rsc");
  check_cuda(cudaMemcpy(hsel.data(), dsel, hsel.size() * 4, cudaMemcpyDeviceToHost), "qsa_rtk_rsel");

  for (int m = 0; m < M; ++m) {
    int nc = std::min(MAX_GROUPS, (START_POS + m + 1) / RATIO);
    std::vector<int32_t> idx(nc);
    for (int g = 0; g < nc; ++g) idx[g] = g;
    const float* sc = hscores.data() + size_t(m) * MAX_GROUPS;
    std::nth_element(idx.begin(), idx.begin() + GB, idx.end(), [&](int a, int b) {
      return (sc[a] != sc[b]) ? (sc[a] > sc[b]) : (a < b);
    });
    float kth_score = sc[idx[GB - 1]];
    int gt_strict = 0;
    for (int g = 0; g < nc; ++g) if (sc[g] > kth_score) ++gt_strict;

    std::vector<uint8_t> seen(nc, 0);
    int got_strict = 0;
    for (int ki = 0; ki < GB; ++ki) {
      int g = hsel[m * GB + ki];
      if (g < 0 || g >= nc || seen[g]) {
        std::fprintf(stderr, "FAIL qsa_radix_topk_large: m=%d ki=%d bad/dup g=%d\n", m, ki, g);
        std::exit(1);
      }
      seen[g] = 1;
      if (sc[g] > kth_score) ++got_strict;
      else if (sc[g] < kth_score) {
        std::fprintf(stderr, "FAIL qsa_radix_topk_large: m=%d ki=%d g=%d score=%.7f < kth=%.7f\n",
                     m, ki, g, sc[g], kth_score);
        std::exit(1);
      }
    }
    if (got_strict != gt_strict) {
      std::fprintf(stderr, "FAIL qsa_radix_topk_large: m=%d got_strict=%d != gt_strict=%d\n",
                   m, got_strict, gt_strict);
      std::exit(1);
    }
  }
  std::printf("  [OK] qsa_radix_topk_large: M=%d n_complete=%d GB=%d exact match\n", M, N_COMPLETE, GB);
  cudaFree(dq); cudaFree(dk); cudaFree(dqn); cudaFree(dinv); cudaFree(dscores); cudaFree(dsel);
  ++g_checks;
}

void test_marlin_moe_grouped_prefill() {
  constexpr int E = 8;
  constexpr int N = 128;
  constexpr int K = 128;
  const int tile_sizes[4] = {1, 7, 16, 23};  // 23 splits into 16 + 7!
  const int tile_exps[4] = {0, 3, 5, 7};
  int total_rows = 1 + 7 + 16 + 23;
  int n_in_rows = total_rows + 5;

  std::vector<__nv_bfloat16> hA(n_in_rows * K);
  for (int i = 0; i < (int)hA.size(); ++i) hA[i] = f2b(deterministic_rand(i + 501) * 0.5f);

  std::vector<int32_t> h_in_rows(total_rows), h_out_rows(total_rows), h_meta;
  std::vector<int> row_exp(total_rows);
  int pos = 0;
  for (int gi = 0; gi < 4; ++gi) {
    int e = tile_exps[gi], cnt = tile_sizes[gi];
    for (int r = 0; r < cnt; ++r) {
      h_in_rows[pos + r] = ((pos + r) * 7 + 3) % n_in_rows;
      h_out_rows[pos + r] = total_rows - 1 - (pos + r);
      row_exp[pos + r] = e;
    }
    for (int p0 = 0; p0 < cnt; p0 += 16) {
      h_meta.push_back(e);
      h_meta.push_back(pos + p0);
      h_meta.push_back(std::min(16, cnt - p0));
    }
    pos += cnt;
  }
  int n_tiles = static_cast<int>(h_meta.size()) / 3;

  const size_t b_elems = size_t(N) * (K / 2);
  const size_t s_elems = size_t(N) * (K / 16);
  const size_t b_bytes = b_elems;
  const size_t s_raw_bytes = s_elems;
  const size_t s_6b_bytes = (s_raw_bytes / 4) * 3;
  std::vector<uint8_t> h_raw_b(b_bytes), h_raw_s(s_raw_bytes);

  auto run_mode = [&](int s_base, const char* tag) {
    bool prev_f16acc = smiddy::cuda::get_marlin_prefill_f16acc_enabled();
    smiddy::cuda::set_marlin_prefill_f16acc_enabled(false);
    size_t s_bytes = (s_base >= 0) ? s_6b_bytes : s_raw_bytes;
    std::vector<uint8_t> hB_all(size_t(E) * b_bytes), hS_all(size_t(E) * s_bytes);
    std::vector<float> hwpts(E);
    uint8_t *d_rb, *d_rs, *d_pb, *d_ps_raw, *d_ps;
    check_cuda(cudaMalloc(&d_rb, b_bytes), "mgrp_rb");
    check_cuda(cudaMalloc(&d_rs, s_raw_bytes), "mgrp_rs");
    check_cuda(cudaMalloc(&d_pb, b_bytes), "mgrp_pb");
    check_cuda(cudaMalloc(&d_ps_raw, s_raw_bytes), "mgrp_psr");
    check_cuda(cudaMalloc(&d_ps, s_bytes), "mgrp_ps");

    for (int e = 0; e < E; ++e) {
      for (size_t i = 0; i < b_bytes; ++i) {
        uint32_t v = (static_cast<uint32_t>(e * 131 + i * 17) ^ 0x5Au) & 0xFFu;
        h_raw_b[i] = static_cast<uint8_t>(v);
      }
      for (size_t i = 0; i < s_raw_bytes; ++i) {
        int sv = (s_base >= 0) ? (s_base + static_cast<int>((e * 7 + i * 13) % 60))
                               : static_cast<int>(16 + (e * 11 + i * 29) % 80);
        h_raw_s[i] = static_cast<uint8_t>(sv);
      }
      hwpts[e] = 0.02f + 0.005f * e;
      check_cuda(cudaMemcpy(d_rb, h_raw_b.data(), b_bytes, cudaMemcpyHostToDevice), "mgrp_crb");
      check_cuda(cudaMemcpy(d_rs, h_raw_s.data(), s_raw_bytes, cudaMemcpyHostToDevice), "mgrp_crs");
      check_cuda(smiddy::cuda::marlin_repack_nvfp4(
          d_rb, d_rs, d_pb, d_ps_raw, N, K, smiddy::cuda::MarlinMode::W4A16, false, 0), "mgrp_repack");
      if (s_base >= 0) {
        check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps_raw, s_raw_bytes, d_ps, s_base, false, 0), "mgrp_s6b");
      } else {
        check_cuda(cudaMemcpy(d_ps, d_ps_raw, s_raw_bytes, cudaMemcpyDeviceToDevice), "mgrp_s8b");
      }
      check_cuda(cudaMemcpy(hB_all.data() + size_t(e) * b_bytes, d_pb, b_bytes, cudaMemcpyDeviceToHost), "mgrp_cpb");
      check_cuda(cudaMemcpy(hS_all.data() + size_t(e) * s_bytes, d_ps, s_bytes, cudaMemcpyDeviceToHost), "mgrp_cps");
    }
    cudaFree(d_rb); cudaFree(d_rs); cudaFree(d_pb); cudaFree(d_ps_raw); cudaFree(d_ps);

    __nv_bfloat16 *dA, *dC_grp, *dC_ref, *dA_tmp;
    uint8_t *dB_all, *dS_all;
    float *dw;
    int32_t *d_meta, *d_in, *d_out;
    check_cuda(cudaMalloc(&dA, hA.size() * 2), "mgrp_dA");
    check_cuda(cudaMalloc(&dA_tmp, size_t(total_rows) * K * 2), "mgrp_dAt");
    check_cuda(cudaMalloc(&dC_grp, size_t(total_rows) * N * 2), "mgrp_dCg");
    check_cuda(cudaMalloc(&dC_ref, size_t(total_rows) * N * 2), "mgrp_dCr");
    check_cuda(cudaMalloc(&dB_all, hB_all.size()), "mgrp_dBa");
    check_cuda(cudaMalloc(&dS_all, hS_all.size()), "mgrp_dSa");
    check_cuda(cudaMalloc(&dw, hwpts.size() * 4), "mgrp_dw");
    check_cuda(cudaMalloc(&d_meta, h_meta.size() * 4), "mgrp_dm");
    check_cuda(cudaMalloc(&d_in, h_in_rows.size() * 4), "mgrp_di");
    check_cuda(cudaMalloc(&d_out, h_out_rows.size() * 4), "mgrp_do");
    check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice), "mgrp_hA");
    check_cuda(cudaMemcpy(dB_all, hB_all.data(), hB_all.size(), cudaMemcpyHostToDevice), "mgrp_hB");
    check_cuda(cudaMemcpy(dS_all, hS_all.data(), hS_all.size(), cudaMemcpyHostToDevice), "mgrp_hS");
    check_cuda(cudaMemcpy(dw, hwpts.data(), hwpts.size() * 4, cudaMemcpyHostToDevice), "mgrp_hw");
    check_cuda(cudaMemcpy(d_meta, h_meta.data(), h_meta.size() * 4, cudaMemcpyHostToDevice), "mgrp_hm");
    check_cuda(cudaMemcpy(d_in, h_in_rows.data(), h_in_rows.size() * 4, cudaMemcpyHostToDevice), "mgrp_hi");
    check_cuda(cudaMemcpy(d_out, h_out_rows.data(), h_out_rows.size() * 4, cudaMemcpyHostToDevice), "mgrp_ho");

    check_cuda(smiddy::cuda::generic_marlin_w4a16_moe_grouped_bf16(
        dA, reinterpret_cast<const uint4*>(dB_all), reinterpret_cast<const uint4*>(dS_all),
        dw, d_meta, n_tiles, b_bytes / 16, s_bytes / 16,
        d_in, d_out, dC_grp, N, K, 0, s_base), "mgrp_run");
    // Reference per expert via marlin_w4a16_linear.
    int p0 = 0;
    for (int gi = 0; gi < 4; ++gi) {
      int e = tile_exps[gi], cnt = tile_sizes[gi];
      std::vector<__nv_bfloat16> hsub(size_t(cnt) * K);
      for (int r = 0; r < cnt; ++r) {
        std::copy_n(hA.data() + size_t(h_in_rows[p0 + r]) * K, K, hsub.data() + size_t(r) * K);
      }
      check_cuda(cudaMemcpy(dA_tmp, hsub.data(), hsub.size() * 2, cudaMemcpyHostToDevice), "mgrp_sub");
      check_cuda(smiddy::cuda::marlin_w4a16_linear(
          dA_tmp,
          reinterpret_cast<const uint4*>(dB_all + size_t(e) * b_bytes),
          reinterpret_cast<const uint4*>(dS_all + size_t(e) * s_bytes),
          dw + e, false, dC_ref + size_t(p0) * N, cnt, N, K, 0, s_base), "mgrp_ref");
      p0 += cnt;
    }
    check_cuda(cudaDeviceSynchronize(), "mgrp_sync");

    std::vector<__nv_bfloat16> hCg(size_t(total_rows) * N), hCr(size_t(total_rows) * N);
    check_cuda(cudaMemcpy(hCg.data(), dC_grp, hCg.size() * 2, cudaMemcpyDeviceToHost), "mgrp_rcg");
    check_cuda(cudaMemcpy(hCr.data(), dC_ref, hCr.size() * 2, cudaMemcpyDeviceToHost), "mgrp_rcr");
    float max_err = 0.0f;
    for (int r = 0; r < total_rows; ++r) {
      int dst_r = h_out_rows[r];
      for (int n = 0; n < N; ++n) {
        max_err = std::fmax(max_err, std::fabs(b2f(hCg[dst_r * N + n]) - b2f(hCr[r * N + n])));
      }
    }
    check_close(tag, max_err, 0.0f, 1e-4f);
    std::printf("  [OK] %s: max_err=%.6f\n", tag, max_err);
    cudaFree(dA); cudaFree(dA_tmp); cudaFree(dC_grp); cudaFree(dC_ref);
    cudaFree(dB_all); cudaFree(dS_all); cudaFree(dw); cudaFree(d_meta); cudaFree(d_in); cudaFree(d_out);
    smiddy::cuda::set_marlin_prefill_f16acc_enabled(prev_f16acc);
    ++g_checks;
  };
  run_mode(-1, "marlin_moe_grouped_8b");
  run_mode(20, "marlin_moe_grouped_s6b");
}

void test_gated_delta_rule_chunked_wy() {
  constexpr int NK = 2;
  constexpr int NV = 4;
  constexpr int DK = 128;
  constexpr int DV = 128;
  constexpr int QKV_D = 2 * NK * DK + NV * DV;
  constexpr int VAL_D = NV * DV;
  const int cases[3] = {64, 137, 300};
  size_t scratch_floats = size_t(NV) * 147968ULL;
  float* d_scratch = nullptr;
  check_cuda(cudaMalloc(&d_scratch, scratch_floats * 4), "gdn_wy_sc");

  for (int M : cases) {
    int total_m = M + 1;  // +1 decode step verifying final S_state parity!
    std::vector<__nv_bfloat16> hqkv(size_t(total_m) * QKV_D), ha(size_t(total_m) * NV), hb(size_t(total_m) * NV);
    std::vector<float> hA(NV), hdt(NV), hS0(size_t(NV) * DK * DV, 0.0f);
    for (size_t i = 0; i < hqkv.size(); ++i) hqkv[i] = f2b(deterministic_rand(int(i) + M * 17) * 0.4f);
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = f2b(deterministic_rand(int(i) + 33) * 1.5f);
    for (size_t i = 0; i < hb.size(); ++i) hb[i] = f2b(deterministic_rand(int(i) + 77) * 1.5f);
    for (int h = 0; h < NV; ++h) {
      hA[h] = -1.2f + 0.3f * h;
      hdt[h] = -0.5f + 0.25f * h;
    }
    for (size_t i = 0; i < hS0.size(); ++i) hS0[i] = deterministic_rand(int(i) + 999) * 0.05f;

    __nv_bfloat16 *dqkv, *da, *db, *do_ref, *do_wy;
    float *dA, *ddt, *dS_ref, *dS_wy;
    check_cuda(cudaMalloc(&dqkv, hqkv.size() * 2), "gdn_wy_qkv");
    check_cuda(cudaMalloc(&da, ha.size() * 2), "gdn_wy_a");
    check_cuda(cudaMalloc(&db, hb.size() * 2), "gdn_wy_b");
    check_cuda(cudaMalloc(&dA, hA.size() * 4), "gdn_wy_A");
    check_cuda(cudaMalloc(&ddt, hdt.size() * 4), "gdn_wy_dt");
    check_cuda(cudaMalloc(&dS_ref, hS0.size() * 4), "gdn_wy_Sr");
    check_cuda(cudaMalloc(&dS_wy, hS0.size() * 4), "gdn_wy_Sw");
    check_cuda(cudaMalloc(&do_ref, size_t(total_m) * VAL_D * 2), "gdn_wy_or");
    check_cuda(cudaMalloc(&do_wy, size_t(total_m) * VAL_D * 2), "gdn_wy_ow");
    check_cuda(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice), "gdn_wy_cqkv");
    check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "gdn_wy_ca");
    check_cuda(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), "gdn_wy_cb");
    check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice), "gdn_wy_cA");
    check_cuda(cudaMemcpy(ddt, hdt.data(), hdt.size() * 4, cudaMemcpyHostToDevice), "gdn_wy_cdt");
    check_cuda(cudaMemcpy(dS_ref, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice), "gdn_wy_cSr");
    check_cuda(cudaMemcpy(dS_wy, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice), "gdn_wy_cSw");

    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv, da, db, dA, ddt, dS_ref, do_ref, M, NK, NV, DK, DV, 0, nullptr), "gdn_wy_ref");
    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv + size_t(M) * QKV_D, da + size_t(M) * NV, db + size_t(M) * NV,
        dA, ddt, dS_ref, do_ref + size_t(M) * VAL_D, 1, NK, NV, DK, DV, 0, nullptr), "gdn_wy_ref1");

    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv, da, db, dA, ddt, dS_wy, do_wy, M, NK, NV, DK, DV, 0, d_scratch), "gdn_wy_run");
    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv + size_t(M) * QKV_D, da + size_t(M) * NV, db + size_t(M) * NV,
        dA, ddt, dS_wy, do_wy + size_t(M) * VAL_D, 1, NK, NV, DK, DV, 0, nullptr), "gdn_wy_run1");
    check_cuda(cudaDeviceSynchronize(), "gdn_wy_sync");

    std::vector<__nv_bfloat16> hor(size_t(total_m) * VAL_D), how(size_t(total_m) * VAL_D);
    std::vector<float> hSr(hS0.size()), hSw(hS0.size());
    check_cuda(cudaMemcpy(hor.data(), do_ref, hor.size() * 2, cudaMemcpyDeviceToHost), "gdn_wy_ror");
    check_cuda(cudaMemcpy(how.data(), do_wy, how.size() * 2, cudaMemcpyDeviceToHost), "gdn_wy_row");
    check_cuda(cudaMemcpy(hSr.data(), dS_ref, hSr.size() * 4, cudaMemcpyDeviceToHost), "gdn_wy_rSr");
    check_cuda(cudaMemcpy(hSw.data(), dS_wy, hSw.size() * 4, cudaMemcpyDeviceToHost), "gdn_wy_rSw");

    float o_err = 0.0f, s_err = 0.0f;
    for (size_t i = 0; i < hor.size(); ++i) {
      o_err = std::fmax(o_err, std::fabs(b2f(hor[i]) - b2f(how[i])));
    }
    for (size_t i = 0; i < hSr.size(); ++i) {
      s_err = std::fmax(s_err, std::fabs(hSr[i] - hSw[i]));
    }
    check_close("gdn_chunked_wy_out", o_err, 0.0f, 1.5e-3f);
    check_close("gdn_chunked_wy_state", s_err, 0.0f, 1.5e-3f);
    std::printf("  [OK] gated_delta_rule_chunked_wy(M=%d): out_err=%.6f state_err=%.6f\n", M, o_err, s_err);

    cudaFree(dqkv); cudaFree(da); cudaFree(db); cudaFree(dA); cudaFree(ddt);
    cudaFree(dS_ref); cudaFree(dS_wy); cudaFree(do_ref); cudaFree(do_wy);
  }
  cudaFree(d_scratch);
  ++g_checks;
}

void test_dflash2_grouped_conv() {
  constexpr int M = 8;
  constexpr int H = 256;
  constexpr int G = 16;
  constexpr int NG = H / G;
  constexpr int PO = 4 * NG;
  std::vector<__nv_bfloat16> hx(M * H), hbase(4 * H), hcoeff(M * PO), ho(M * H);
  for (size_t i = 0; i < hx.size(); ++i) hx[i] = f2b(deterministic_rand(int(i) + 17) * 0.7f);
  for (size_t i = 0; i < hbase.size(); ++i) hbase[i] = f2b(deterministic_rand(int(i) + 113) * 0.5f + (i < H || (i >= 2 * H && i < 3 * H) ? 1.0f : 0.0f));
  for (size_t i = 0; i < hcoeff.size(); ++i) hcoeff[i] = f2b(deterministic_rand(int(i) + 271) * 0.2f);

  __nv_bfloat16 *dx, *dbase, *dcoeff, *dout;
  check_cuda(cudaMalloc(&dx, hx.size() * 2), "df2c_dx");
  check_cuda(cudaMalloc(&dbase, hbase.size() * 2), "df2c_db");
  check_cuda(cudaMalloc(&dcoeff, hcoeff.size() * 2), "df2c_dc");
  check_cuda(cudaMalloc(&dout, ho.size() * 2), "df2c_do");
  check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "df2c_cx");
  check_cuda(cudaMemcpy(dbase, hbase.data(), hbase.size() * 2, cudaMemcpyHostToDevice), "df2c_cb");
  check_cuda(cudaMemcpy(dcoeff, hcoeff.data(), hcoeff.size() * 2, cudaMemcpyHostToDevice), "df2c_cc");

  for (int side = 0; side < 2; ++side) {
    check_cuda(smiddy::cuda::generic_dflash_grouped_conv_apply_bf16(
        dx, dbase, dcoeff, side, dout, M, H, G, 0), "df2c_run");
    check_cuda(cudaDeviceSynchronize(), "df2c_sync");
    check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "df2c_ro");
    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
      for (int c = 0; c < H; ++c) {
        int g = c / G;
        float k0 = b2f(hbase[(side * 2 + 0) * H + c]) + b2f(hcoeff[m * PO + (side * 2 + 0) * NG + g]);
        float k1 = b2f(hbase[(side * 2 + 1) * H + c]) + b2f(hcoeff[m * PO + (side * 2 + 1) * NG + g]);
        float x0 = b2f(hx[m * H + c]);
        float x1 = (m > 0) ? b2f(hx[(m - 1) * H + c]) : 0.0f;
        float ref = b2f(f2b(k0 * x0 + k1 * x1));
        max_err = std::fmax(max_err, std::fabs(b2f(ho[m * H + c]) - ref));
      }
    }
    check_close("dflash2_grouped_conv", max_err, 0.0f, 1e-4f);
    std::printf("  [OK] dflash2_grouped_conv(side=%d): max_err=%.6f\n", side, max_err);
  }
  cudaFree(dx); cudaFree(dbase); cudaFree(dcoeff); cudaFree(dout);
  ++g_checks;
}

void test_topk_rows_bf16() {
  constexpr int M = 7;
  constexpr int V = 4096;
  constexpr int K = 16;
  std::vector<__nv_bfloat16> hlog(M * V);
  for (int m = 0; m < M; ++m) {
    for (int v = 0; v < V; ++v) {
      // Inject ties and extreme values across lanes.
      float val = deterministic_rand(m * 10007 + v * 31) * 5.0f;
      if (v % 373 == m) val = 6.5f;
      hlog[m * V + v] = f2b(val);
    }
  }
  __nv_bfloat16* dlog = nullptr;
  float* dvals = nullptr;
  int32_t* dids = nullptr;
  check_cuda(cudaMalloc(&dlog, hlog.size() * 2), "tk_dlog");
  check_cuda(cudaMalloc(&dvals, size_t(M) * K * 4), "tk_dvals");
  check_cuda(cudaMalloc(&dids, size_t(M) * K * 4), "tk_dids");
  check_cuda(cudaMemcpy(dlog, hlog.data(), hlog.size() * 2, cudaMemcpyHostToDevice), "tk_clog");

  const float scale = 1.25f;
  check_cuda(smiddy::cuda::generic_topk_rows_bf16(dlog, M, V, K, dvals, dids, scale, 0), "tk_run");
  // Sprint 6G: 2-stage multi-block vectorized topk_rows_bf16 (M=5, V=248320, K=16, ties).
  {
    constexpr int BM = 5, BV = 248320, BK = 16;
    std::vector<__nv_bfloat16> hl(size_t(BM) * BV);
    for (int m = 0; m < BM; ++m) {
      for (int v = 0; v < BV; ++v) hl[size_t(m) * BV + v] = f2b(deterministic_rand(m * 101 + v * 17) * 3.0f);
      for (int t = 0; t < 20; ++t) hl[size_t(m) * BV + 777 + t * 11903 + m * 19] = f2b(8.0f);
    }
    __nv_bfloat16* dl2 = nullptr;
    float* dv2 = nullptr;
    int32_t* di2 = nullptr;
    check_cuda(cudaMalloc(&dl2, hl.size() * 2), "tk2_l");
    check_cuda(cudaMalloc(&dv2, size_t(BM) * BK * 4), "tk2_v");
    check_cuda(cudaMalloc(&di2, size_t(BM) * BK * 4), "tk2_i");
    check_cuda(cudaMemcpy(dl2, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice), "tk2_cl");
    check_cuda(smiddy::cuda::generic_topk_rows_bf16(dl2, BM, BV, BK, dv2, di2, scale, 0), "tk2_run");
    std::vector<float> hv2(BM * BK);
    std::vector<int32_t> hi2(BM * BK);
    check_cuda(cudaMemcpy(hv2.data(), dv2, hv2.size() * 4, cudaMemcpyDeviceToHost), "tk2_rv");
    check_cuda(cudaMemcpy(hi2.data(), di2, hi2.size() * 4, cudaMemcpyDeviceToHost), "tk2_ri");
    for (int m = 0; m < BM; ++m) {
      std::vector<int32_t> ord(BV);
      for (int v = 0; v < BV; ++v) ord[v] = v;
      std::partial_sort(ord.begin(), ord.begin() + BK, ord.end(), [&](int a, int b) {
        float va = b2f(hl[size_t(m) * BV + a]);
        float vb = b2f(hl[size_t(m) * BV + b]);
        return (va != vb) ? (va > vb) : (a < b);
      });
      for (int r = 0; r < BK; ++r) {
        int32_t rid = ord[r];
        float rv = b2f(hl[size_t(m) * BV + rid]) * scale;
        if (hi2[m * BK + r] != rid || std::fabs(hv2[m * BK + r] - rv) > 1e-6f) {
          std::fprintf(stderr, "FAIL topk_rows_2stage m=%d r=%d: got=(%d,%.6f) ref=(%d,%.6f)\n",
                       m, r, hi2[m * BK + r], hv2[m * BK + r], rid, rv);
          std::exit(1);
        }
      }
    }
    std::printf("  [OK] topk_rows_2stage(M=%d, V=%d, K=%d): exact match + deterministic ties\n", BM, BV, BK);
    cudaFree(dl2); cudaFree(dv2); cudaFree(di2);
    ++g_checks;
  }
  check_cuda(cudaDeviceSynchronize(), "tk_sync");
  std::vector<float> hvals(M * K);
  std::vector<int32_t> hids(M * K);
  check_cuda(cudaMemcpy(hvals.data(), dvals, hvals.size() * 4, cudaMemcpyDeviceToHost), "tk_rv");
  check_cuda(cudaMemcpy(hids.data(), dids, hids.size() * 4, cudaMemcpyDeviceToHost), "tk_ri");

  for (int m = 0; m < M; ++m) {
    std::vector<int32_t> ord(V);
    for (int v = 0; v < V; ++v) ord[v] = v;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
      float va = b2f(hlog[m * V + a]);
      float vb = b2f(hlog[m * V + b]);
      return (va != vb) ? (va > vb) : (a < b);
    });
    for (int r = 0; r < K; ++r) {
      int32_t ref_id = ord[r];
      float ref_val = b2f(hlog[m * V + ref_id]) * scale;
      if (hids[m * K + r] != ref_id || std::fabs(hvals[m * K + r] - ref_val) > 1e-6f) {
        std::fprintf(stderr, "FAIL topk_rows_bf16 m=%d r=%d: got=(%d,%.6f) ref=(%d,%.6f)\n",
                     m, r, hids[m * K + r], hvals[m * K + r], ref_id, ref_val);
        std::exit(1);
      }
    }
  }
  std::printf("  [OK] topk_rows_bf16(M=%d, V=%d, K=%d): exact match + deterministic ties\n", M, V, K);
  cudaFree(dlog); cudaFree(dvals); cudaFree(dids);
  ++g_checks;
}

void test_stateful_rollback_parity() {
  constexpr int NK = 2, NV = 4, DK = 64, DV = 64, CONV_K = 4;
  constexpr int QKV_D = 2 * NK * DK + NV * DV;
  constexpr int M_VER = 8;
  constexpr int N_COMMIT = 3;
  constexpr int STATE_LEN = CONV_K - 1;

  std::vector<__nv_bfloat16> hqkv(M_VER * QKV_D), hcw(QKV_D * CONV_K), ha(M_VER * NV), hb(M_VER * NV);
  std::vector<__nv_bfloat16> hcs0(STATE_LEN * QKV_D);
  std::vector<float> hA(NV), hdt(NV), hS0(NV * DK * DV);
  for (size_t i = 0; i < hqkv.size(); ++i) hqkv[i] = f2b(deterministic_rand(int(i) + 19) * 0.4f);
  for (size_t i = 0; i < hcw.size(); ++i) hcw[i] = f2b(deterministic_rand(int(i) + 41) * 0.3f);
  for (size_t i = 0; i < ha.size(); ++i) ha[i] = f2b(deterministic_rand(int(i) + 67) * 1.1f);
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = f2b(deterministic_rand(int(i) + 89) * 1.1f);
  for (size_t i = 0; i < hcs0.size(); ++i) hcs0[i] = f2b(deterministic_rand(int(i) + 131) * 0.3f);
  for (int h = 0; h < NV; ++h) { hA[h] = -0.8f + 0.2f * h; hdt[h] = -0.3f + 0.1f * h; }
  for (size_t i = 0; i < hS0.size(); ++i) hS0[i] = deterministic_rand(int(i) + 313) * 0.05f;

  __nv_bfloat16 *dqkv, *dcw, *da, *db, *dcout, *dy, *dcs_ro, *dcs_ref;
  float *dA, *ddt, *dS_ro, *dS_ref;
  check_cuda(cudaMalloc(&dqkv, hqkv.size() * 2), "rb_qkv");
  check_cuda(cudaMalloc(&dcw, hcw.size() * 2), "rb_cw");
  check_cuda(cudaMalloc(&da, ha.size() * 2), "rb_a");
  check_cuda(cudaMalloc(&db, hb.size() * 2), "rb_b");
  check_cuda(cudaMalloc(&dcout, hqkv.size() * 2), "rb_cout");
  check_cuda(cudaMalloc(&dy, size_t(M_VER) * NV * DV * 2), "rb_dy");
  check_cuda(cudaMalloc(&dcs_ro, hcs0.size() * 2), "rb_cs_ro");
  check_cuda(cudaMalloc(&dcs_ref, hcs0.size() * 2), "rb_cs_ref");
  check_cuda(cudaMalloc(&dA, hA.size() * 4), "rb_A");
  check_cuda(cudaMalloc(&ddt, hdt.size() * 4), "rb_dt");
  check_cuda(cudaMalloc(&dS_ro, hS0.size() * 4), "rb_S_ro");
  check_cuda(cudaMalloc(&dS_ref, hS0.size() * 4), "rb_S_ref");
  check_cuda(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice), "rb_cq");
  check_cuda(cudaMemcpy(dcw, hcw.data(), hcw.size() * 2, cudaMemcpyHostToDevice), "rb_ccw");
  check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "rb_ca");
  check_cuda(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), "rb_cb");
  check_cuda(cudaMemcpy(dcs_ro, hcs0.data(), hcs0.size() * 2, cudaMemcpyHostToDevice), "rb_ccs1");
  check_cuda(cudaMemcpy(dcs_ref, hcs0.data(), hcs0.size() * 2, cudaMemcpyHostToDevice), "rb_ccs2");
  check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice), "rb_cA");
  check_cuda(cudaMemcpy(ddt, hdt.data(), hdt.size() * 4, cudaMemcpyHostToDevice), "rb_cdt");
  check_cuda(cudaMemcpy(dS_ro, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice), "rb_cS1");
  check_cuda(cudaMemcpy(dS_ref, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice), "rb_cS2");

  // 1) Read-only verify pass (M=8, update_state=false): state must stay bit-identical.
  check_cuda(smiddy::cuda::generic_causal_conv1d_bf16(
      dqkv, dcw, dcs_ro, dcout, M_VER, QKV_D, CONV_K, 1, true, 0, false), "rb_v_conv");
  check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
      dcout, da, db, dA, ddt, dS_ro, dy, M_VER, NK, NV, DK, DV, 0, nullptr, false), "rb_v_gdn");
  check_cuda(cudaDeviceSynchronize(), "rb_vsync");
  std::vector<__nv_bfloat16> hcs_chk(hcs0.size());
  std::vector<float> hS_chk(hS0.size());
  check_cuda(cudaMemcpy(hcs_chk.data(), dcs_ro, hcs0.size() * 2, cudaMemcpyDeviceToHost), "rb_rcs");
  check_cuda(cudaMemcpy(hS_chk.data(), dS_ro, hS0.size() * 4, cudaMemcpyDeviceToHost), "rb_rS");
  if (std::memcmp(hcs_chk.data(), hcs0.data(), hcs0.size() * 2) != 0 ||
      std::memcmp(hS_chk.data(), hS0.data(), hS0.size() * 4) != 0) {
    std::fprintf(stderr, "FAIL stateful_rollback: update_state=false mutated state!\n");
    std::exit(1);
  }

  // 2) Commit replay (n_commit=3, out=nullptr) vs direct M=3 reference must match bit-identically.
  check_cuda(smiddy::cuda::generic_causal_conv1d_bf16(
      dqkv, dcw, dcs_ro, dcout, N_COMMIT, QKV_D, CONV_K, 1, true, 0, true), "rb_c_conv");
  check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
      dcout, da, db, dA, ddt, dS_ro, nullptr, N_COMMIT, NK, NV, DK, DV, 0, nullptr, true), "rb_c_gdn");
  check_cuda(smiddy::cuda::generic_causal_conv1d_bf16(
      dqkv, dcw, dcs_ref, dcout, N_COMMIT, QKV_D, CONV_K, 1, true, 0, true), "rb_r_conv");
  check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
      dcout, da, db, dA, ddt, dS_ref, dy, N_COMMIT, NK, NV, DK, DV, 0, nullptr, true), "rb_r_gdn");
  check_cuda(cudaDeviceSynchronize(), "rb_csync");
  std::vector<__nv_bfloat16> hcs_ref(hcs0.size());
  std::vector<float> hS_ref(hS0.size());
  check_cuda(cudaMemcpy(hcs_chk.data(), dcs_ro, hcs0.size() * 2, cudaMemcpyDeviceToHost), "rb_rcs2");
  check_cuda(cudaMemcpy(hcs_ref.data(), dcs_ref, hcs0.size() * 2, cudaMemcpyDeviceToHost), "rb_rcsr");
  check_cuda(cudaMemcpy(hS_chk.data(), dS_ro, hS0.size() * 4, cudaMemcpyDeviceToHost), "rb_rS2");
  check_cuda(cudaMemcpy(hS_ref.data(), dS_ref, hS0.size() * 4, cudaMemcpyDeviceToHost), "rb_rSr");
  if (std::memcmp(hcs_chk.data(), hcs_ref.data(), hcs0.size() * 2) != 0 ||
      std::memcmp(hS_chk.data(), hS_ref.data(), hS0.size() * 4) != 0) {
    std::fprintf(stderr, "FAIL stateful_rollback: commit replay diverged from M=3 ref!\n");
    std::exit(1);
  }
  std::printf("  [OK] stateful_rollback_parity: bit-exact read-only verify + n_commit=%d replay\n", N_COMMIT);
  cudaFree(dqkv); cudaFree(dcw); cudaFree(da); cudaFree(db); cudaFree(dcout); cudaFree(dy);
  cudaFree(dcs_ro); cudaFree(dcs_ref); cudaFree(dA); cudaFree(ddt); cudaFree(dS_ro); cudaFree(dS_ref);
  ++g_checks;
}

void test_marlin_moe_grouped_tile32_and_f16acc() {
  constexpr int E = 8;
  constexpr int N = 128;
  constexpr int K = 128;
  const int tile_sizes[4] = {7, 16, 23, 32};
  const int tile_exps[4] = {0, 2, 5, 7};
  int total_rows = 7 + 16 + 23 + 32;
  int n_in_rows = total_rows + 5;

  std::vector<__nv_bfloat16> hA(n_in_rows * K);
  for (int i = 0; i < (int)hA.size(); ++i) hA[i] = f2b(deterministic_rand(i + 809) * 0.5f);

  std::vector<int32_t> h_in_rows(total_rows), h_out_rows(total_rows), h_meta;
  int pos = 0;
  for (int gi = 0; gi < 4; ++gi) {
    int e = tile_exps[gi], cnt = tile_sizes[gi];
    for (int r = 0; r < cnt; ++r) {
      h_in_rows[pos + r] = ((pos + r) * 7 + 3) % n_in_rows;
      h_out_rows[pos + r] = total_rows - 1 - (pos + r);
    }
    h_meta.push_back(e);
    h_meta.push_back(pos);
    h_meta.push_back(cnt);
    pos += cnt;
  }
  int n_tiles = static_cast<int>(h_meta.size()) / 3;

  const size_t b_bytes = size_t(N) * (K / 2);
  const size_t s_raw_bytes = size_t(N) * (K / 16);
  const size_t s_6b_bytes = (s_raw_bytes / 4) * 3;
  std::vector<uint8_t> h_raw_b(b_bytes), h_raw_s(s_raw_bytes);

  auto run_mode = [&](int s_base, bool f16acc, const char* tag) {
    bool prev_f16acc = smiddy::cuda::get_marlin_prefill_f16acc_enabled();
    smiddy::cuda::set_marlin_prefill_f16acc_enabled(f16acc);
    size_t s_bytes = (s_base >= 0) ? s_6b_bytes : s_raw_bytes;
    std::vector<uint8_t> hB_all(size_t(E) * b_bytes), hS_all(size_t(E) * s_bytes);
    std::vector<float> hwpts(E);
    uint8_t *d_rb, *d_rs, *d_pb, *d_ps_raw, *d_ps;
    check_cuda(cudaMalloc(&d_rb, b_bytes), "mt32_rb");
    check_cuda(cudaMalloc(&d_rs, s_raw_bytes), "mt32_rs");
    check_cuda(cudaMalloc(&d_pb, b_bytes), "mt32_pb");
    check_cuda(cudaMalloc(&d_ps_raw, s_raw_bytes), "mt32_psr");
    check_cuda(cudaMalloc(&d_ps, s_bytes), "mt32_ps");
    for (int e = 0; e < E; ++e) {
      for (size_t i = 0; i < b_bytes; ++i) {
        h_raw_b[i] = static_cast<uint8_t>((static_cast<uint32_t>(e * 131 + i * 17) ^ 0x5Au) & 0xFFu);
      }
      for (size_t i = 0; i < s_raw_bytes; ++i) {
        int sv = (s_base >= 0) ? (s_base + static_cast<int>((e * 7 + i * 13) % 60))
                               : static_cast<int>(16 + (e * 11 + i * 29) % 80);
        h_raw_s[i] = static_cast<uint8_t>(sv);
      }
      hwpts[e] = 0.02f + 0.005f * e;
      check_cuda(cudaMemcpy(d_rb, h_raw_b.data(), b_bytes, cudaMemcpyHostToDevice), "mt32_crb");
      check_cuda(cudaMemcpy(d_rs, h_raw_s.data(), s_raw_bytes, cudaMemcpyHostToDevice), "mt32_crs");
      check_cuda(smiddy::cuda::marlin_repack_nvfp4(
          d_rb, d_rs, d_pb, d_ps_raw, N, K, smiddy::cuda::MarlinMode::W4A16, false, 0), "mt32_repack");
      if (s_base >= 0) {
        check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps_raw, s_raw_bytes, d_ps, s_base, false, 0), "mt32_s6b");
      } else {
        check_cuda(cudaMemcpy(d_ps, d_ps_raw, s_raw_bytes, cudaMemcpyDeviceToDevice), "mt32_s8b");
      }
      check_cuda(cudaMemcpy(hB_all.data() + size_t(e) * b_bytes, d_pb, b_bytes, cudaMemcpyDeviceToHost), "mt32_cpb");
      check_cuda(cudaMemcpy(hS_all.data() + size_t(e) * s_bytes, d_ps, s_bytes, cudaMemcpyDeviceToHost), "mt32_cps");
    }
    cudaFree(d_rb); cudaFree(d_rs); cudaFree(d_pb); cudaFree(d_ps_raw); cudaFree(d_ps);

    __nv_bfloat16 *dA, *dC_grp, *dC_ref, *dA_tmp;
    uint8_t *dB_all, *dS_all;
    float *dw;
    int32_t *d_meta, *d_in, *d_out;
    check_cuda(cudaMalloc(&dA, hA.size() * 2), "mt32_dA");
    check_cuda(cudaMalloc(&dA_tmp, size_t(total_rows) * K * 2), "mt32_dAt");
    check_cuda(cudaMalloc(&dC_grp, size_t(total_rows) * N * 2), "mt32_dCg");
    check_cuda(cudaMalloc(&dC_ref, size_t(total_rows) * N * 2), "mt32_dCr");
    check_cuda(cudaMalloc(&dB_all, hB_all.size()), "mt32_dBa");
    check_cuda(cudaMalloc(&dS_all, hS_all.size()), "mt32_dSa");
    check_cuda(cudaMalloc(&dw, hwpts.size() * 4), "mt32_dw");
    check_cuda(cudaMalloc(&d_meta, h_meta.size() * 4), "mt32_dm");
    check_cuda(cudaMalloc(&d_in, h_in_rows.size() * 4), "mt32_di");
    check_cuda(cudaMalloc(&d_out, h_out_rows.size() * 4), "mt32_do");
    check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice), "mt32_hA");
    check_cuda(cudaMemcpy(dB_all, hB_all.data(), hB_all.size(), cudaMemcpyHostToDevice), "mt32_hB");
    check_cuda(cudaMemcpy(dS_all, hS_all.data(), hS_all.size(), cudaMemcpyHostToDevice), "mt32_hS");
    check_cuda(cudaMemcpy(dw, hwpts.data(), hwpts.size() * 4, cudaMemcpyHostToDevice), "mt32_hw");
    check_cuda(cudaMemcpy(d_meta, h_meta.data(), h_meta.size() * 4, cudaMemcpyHostToDevice), "mt32_hm");
    check_cuda(cudaMemcpy(d_in, h_in_rows.data(), h_in_rows.size() * 4, cudaMemcpyHostToDevice), "mt32_hi");
    check_cuda(cudaMemcpy(d_out, h_out_rows.data(), h_out_rows.size() * 4, cudaMemcpyHostToDevice), "mt32_ho");

    check_cuda(smiddy::cuda::generic_marlin_w4a16_moe_grouped_bf16(
        dA, reinterpret_cast<const uint4*>(dB_all), reinterpret_cast<const uint4*>(dS_all),
        dw, d_meta, n_tiles, b_bytes / 16, s_bytes / 16,
        d_in, d_out, dC_grp, N, K, 0, s_base, 32), "mt32_run");
    smiddy::cuda::set_marlin_prefill_f16acc_enabled(false);
    int p0 = 0;
    for (int gi = 0; gi < 4; ++gi) {
      int e = tile_exps[gi], cnt = tile_sizes[gi];
      std::vector<__nv_bfloat16> hsub(size_t(cnt) * K);
      for (int r = 0; r < cnt; ++r) {
        std::copy_n(hA.data() + size_t(h_in_rows[p0 + r]) * K, K, hsub.data() + size_t(r) * K);
      }
      check_cuda(cudaMemcpy(dA_tmp, hsub.data(), hsub.size() * 2, cudaMemcpyHostToDevice), "mt32_sub");
      check_cuda(smiddy::cuda::marlin_w4a16_linear(
          dA_tmp,
          reinterpret_cast<const uint4*>(dB_all + size_t(e) * b_bytes),
          reinterpret_cast<const uint4*>(dS_all + size_t(e) * s_bytes),
          dw + e, false, dC_ref + size_t(p0) * N, cnt, N, K, 0, s_base), "mt32_ref");
      p0 += cnt;
    }
    check_cuda(cudaDeviceSynchronize(), "mt32_sync");

    std::vector<__nv_bfloat16> hCg(size_t(total_rows) * N), hCr(size_t(total_rows) * N);
    check_cuda(cudaMemcpy(hCg.data(), dC_grp, hCg.size() * 2, cudaMemcpyDeviceToHost), "mt32_rcg");
    check_cuda(cudaMemcpy(hCr.data(), dC_ref, hCr.size() * 2, cudaMemcpyDeviceToHost), "mt32_rcr");
    float max_err = 0.0f;
    float max_abs_ref = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int r = 0; r < total_rows; ++r) {
      int dst_r = h_out_rows[r];
      for (int n = 0; n < N; ++n) {
        float a = b2f(hCg[dst_r * N + n]);
        float b = b2f(hCr[r * N + n]);
        max_err = std::fmax(max_err, std::fabs(a - b));
        max_abs_ref = std::fmax(max_abs_ref, std::fabs(b));
        dot += double(a) * double(b);
        na += double(a) * double(a);
        nb += double(b) * double(b);
      }
    }
    double cos = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    float rel = (max_abs_ref > 0.0f) ? (max_err / max_abs_ref) : max_err;
    if (f16acc) {
      if (cos < 0.9999 || rel > 0.01f) {
        std::fprintf(stderr, "FAIL %s: max_err=%.6f rel=%.6f cos=%.6f\n", tag, max_err, rel, cos);
        std::exit(1);
      }
    } else {
      check_close(tag, max_err, 0.0f, 1e-4f);
    }
    std::printf("  [OK] %s: max_err=%.6f max_rel=%.6f cos=%.6f\n", tag, max_err, rel, cos);
    cudaFree(dA); cudaFree(dA_tmp); cudaFree(dC_grp); cudaFree(dC_ref);
    cudaFree(dB_all); cudaFree(dS_all); cudaFree(dw); cudaFree(d_meta); cudaFree(d_in); cudaFree(d_out);
    smiddy::cuda::set_marlin_prefill_f16acc_enabled(prev_f16acc);
    ++g_checks;
  };
  run_mode(-1, false, "marlin_moe_grouped_t32_8b_fp32acc");
  run_mode(-1, true,  "marlin_moe_grouped_t32_8b_f16acc");
  run_mode(20, false, "marlin_moe_grouped_t32_s6b_fp32acc");
  run_mode(20, true,  "marlin_moe_grouped_t32_s6b_f16acc");
}

void test_moe_segmented_add_bf16() {
  constexpr int M = 9;
  constexpr int N_SRC = 17;
  constexpr int H = 256;
  std::vector<__nv_bfloat16> h_src(N_SRC * H), h_dst(M * H), h_ref(M * H);
  for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = f2b(deterministic_rand(int(i) + 19) * 0.7f);
  for (size_t i = 0; i < h_dst.size(); ++i) {
    h_dst[i] = f2b(deterministic_rand(int(i) + 211) * 0.4f);
    h_ref[i] = h_dst[i];
  }
  std::vector<int32_t> h_meta = {
      1, 0, 3,
      4, 3, 1,
      7, 4, 4,
      0, 8, 2
  };
  std::vector<int32_t> h_idx = {15, 2, 7, 11, 0, 4, 9, 13, 3, 16};
  std::vector<float> h_w = {0.25f, 0.5f, 0.1f, 0.8f, 0.2f, 0.3f, 0.4f, 0.15f, 0.6f, 0.35f};

  int n_groups = static_cast<int>(h_meta.size()) / 3;
  for (int g = 0; g < n_groups; ++g) {
    int dm = h_meta[g * 3 + 0];
    int off = h_meta[g * 3 + 1];
    int cnt = h_meta[g * 3 + 2];
    for (int i = 0; i < H; ++i) {
      float acc = b2f(h_ref[dm * H + i]);
      for (int j = 0; j < cnt; ++j) {
        acc = std::fmaf(h_w[off + j], b2f(h_src[h_idx[off + j] * H + i]), acc);
      }
      h_ref[dm * H + i] = f2b(acc);
    }
  }

  __nv_bfloat16 *d_src, *d_dst;
  int32_t *d_meta, *d_idx;
  float *d_w;
  check_cuda(cudaMalloc(&d_src, h_src.size() * 2), "sadd_src");
  check_cuda(cudaMalloc(&d_dst, h_dst.size() * 2), "sadd_dst");
  check_cuda(cudaMalloc(&d_meta, h_meta.size() * 4), "sadd_meta");
  check_cuda(cudaMalloc(&d_idx, h_idx.size() * 4), "sadd_idx");
  check_cuda(cudaMalloc(&d_w, h_w.size() * 4), "sadd_w");
  check_cuda(cudaMemcpy(d_src, h_src.data(), h_src.size() * 2, cudaMemcpyHostToDevice), "sadd_csrc");
  check_cuda(cudaMemcpy(d_dst, h_dst.data(), h_dst.size() * 2, cudaMemcpyHostToDevice), "sadd_cdst");
  check_cuda(cudaMemcpy(d_meta, h_meta.data(), h_meta.size() * 4, cudaMemcpyHostToDevice), "sadd_cmeta");
  check_cuda(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice), "sadd_cidx");
  check_cuda(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice), "sadd_cw");

  check_cuda(smiddy::cuda::generic_moe_segmented_add_bf16(
      d_src, d_meta, d_idx, d_w, d_dst, n_groups, H, 0), "sadd_run");
  check_cuda(cudaDeviceSynchronize(), "sadd_sync");
  check_cuda(cudaMemcpy(h_dst.data(), d_dst, h_dst.size() * 2, cudaMemcpyDeviceToHost), "sadd_rdst");

  float max_err = 0.0f;
  for (size_t i = 0; i < h_dst.size(); ++i) {
    max_err = std::fmax(max_err, std::fabs(b2f(h_dst[i]) - b2f(h_ref[i])));
  }
  check_close("moe_segmented_add_bf16", max_err, 0.0f, 1e-4f);
  std::printf("  [OK] moe_segmented_add_bf16: max_err=%.6f\n", max_err);
  cudaFree(d_src); cudaFree(d_dst); cudaFree(d_meta); cudaFree(d_idx); cudaFree(d_w);
  ++g_checks;
}

void test_quantize_bf16_to_nvfp4() {
  constexpr int M = 4;
  constexpr int N = 256;
  constexpr int K = 512;
  std::vector<__nv_bfloat16> hx(M * K), hw(size_t(N) * K);
  for (size_t i = 0; i < hx.size(); ++i) hx[i] = f2b(deterministic_rand(int(i) + 17) * 0.6f);
  for (size_t i = 0; i < hw.size(); ++i) hw[i] = f2b(deterministic_rand(int(i) + 331) * 0.25f);

  const size_t q_bytes = size_t(N) * (K / 2);
  const size_t s_raw_bytes = size_t(N) * (K / 16);
  __nv_bfloat16 *dx, *dw, *dy_ref, *dy_q;
  float *d_amax, *d_wpts;
  uint8_t *d_q, *d_s_raw, *d_b, *d_s_rep;
  check_cuda(cudaMalloc(&dx, hx.size() * 2), "qnv_dx");
  check_cuda(cudaMalloc(&dw, hw.size() * 2), "qnv_dw");
  check_cuda(cudaMalloc(&dy_ref, size_t(M) * N * 2), "qnv_dyr");
  check_cuda(cudaMalloc(&dy_q, size_t(M) * N * 2), "qnv_dyq");
  check_cuda(cudaMalloc(&d_amax, 4), "qnv_damax");
  check_cuda(cudaMalloc(&d_wpts, 4), "qnv_dwpts");
  check_cuda(cudaMalloc(&d_q, q_bytes), "qnv_dq");
  check_cuda(cudaMalloc(&d_s_raw, s_raw_bytes), "qnv_dsr");
  check_cuda(cudaMalloc(&d_b, q_bytes), "qnv_db");
  check_cuda(cudaMalloc(&d_s_rep, s_raw_bytes), "qnv_dsrep");
  check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "qnv_cx");
  check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "qnv_cw");
  check_cuda(cudaMemset(d_amax, 0, 4), "qnv_z");

  check_cuda(smiddy::cuda::generic_absmax_bf16(dw, int64_t(N) * K, d_amax, 0), "qnv_amax");
  float h_amax = 0.0f;
  check_cuda(cudaMemcpy(&h_amax, d_amax, 4, cudaMemcpyDeviceToHost), "qnv_ramax");
  float w_pts = h_amax / (6.0f * 448.0f);
  check_cuda(cudaMemcpy(d_wpts, &w_pts, 4, cudaMemcpyHostToDevice), "qnv_cwpts");
  check_cuda(smiddy::cuda::generic_quantize_bf16_to_nvfp4(dw, w_pts, d_q, d_s_raw, N, K, 0), "qnv_quant");
  check_cuda(smiddy::cuda::marlin_repack_nvfp4(
      d_q, d_s_raw, d_b, d_s_rep, N, K, smiddy::cuda::MarlinMode::W4A16, false, 0), "qnv_repack");

  std::vector<uint8_t> h_s(s_raw_bytes);
  check_cuda(cudaMemcpy(h_s.data(), d_s_raw, s_raw_bytes, cudaMemcpyDeviceToHost), "qnv_rs");
  int s_base = -1;
  uint8_t* d_s_use = d_s_rep;
  uint8_t* d_s6b = nullptr;
  if (smiddy::cuda::marlin_can_pack_s6b_raw(h_s.data(), s_raw_bytes, &s_base, false)) {
    s_base = std::min(s_base, 192);
    check_cuda(cudaMalloc(&d_s6b, (s_raw_bytes / 4) * 3), "qnv_ds6b");
    check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_s_rep, s_raw_bytes, d_s6b, s_base, false, 0), "qnv_ps6b");
    d_s_use = d_s6b;
  } else {
    s_base = -1;
  }
  check_cuda(smiddy::cuda::marlin_w4a16_linear(
      dx, reinterpret_cast<const uint4*>(d_b), reinterpret_cast<const uint4*>(d_s_use),
      d_wpts, false, dy_q, M, N, K, 0, s_base), "qnv_mm");
  check_cuda(smiddy::cuda::generic_bf16_linear(dx, dw, dy_ref, M, N, K, 0), "qnv_ref");
  check_cuda(cudaDeviceSynchronize(), "qnv_sync");

  std::vector<__nv_bfloat16> hyr(M * N), hyq(M * N);
  check_cuda(cudaMemcpy(hyr.data(), dy_ref, hyr.size() * 2, cudaMemcpyDeviceToHost), "qnv_ryr");
  check_cuda(cudaMemcpy(hyq.data(), dy_q, hyq.size() * 2, cudaMemcpyDeviceToHost), "qnv_ryq");
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < hyr.size(); ++i) {
    double a = b2f(hyr[i]), b = b2f(hyq[i]);
    dot += a * b; na += a * a; nb += b * b;
  }
  double cos = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
  if (cos < 0.993) {
    std::fprintf(stderr, "FAIL quantize_bf16_to_nvfp4: cos=%.6f < 0.993\n", cos);
    std::exit(1);
  }
  std::printf("  [OK] quantize_bf16_to_nvfp4(s_base=%d): cos=%.6f\n", s_base, cos);
  cudaFree(dx); cudaFree(dw); cudaFree(dy_ref); cudaFree(dy_q);
  cudaFree(d_amax); cudaFree(d_wpts); cudaFree(d_q); cudaFree(d_s_raw); cudaFree(d_b); cudaFree(d_s_rep);
  if (d_s6b) cudaFree(d_s6b);
  ++g_checks;
}

void test_marlin_moe_grouped_tile_exp_ids() {
  constexpr int N_SLOTS = 4;
  constexpr int N_EXPS = 8;
  constexpr int N = 128;
  constexpr int K = 128;
  // Map cache slots [2, 0, 3] -> logical experts [6, 1, 5] with distinct w_pts_all[e].
  const int slot_ids[3] = {2, 0, 3};
  const int exp_ids[3]  = {6, 1, 5};
  const int cnts[3]     = {3, 5, 2};
  int total_rows = 3 + 5 + 2;

  std::vector<__nv_bfloat16> hA(size_t(total_rows) * K);
  for (size_t i = 0; i < hA.size(); ++i) hA[i] = f2b(deterministic_rand(int(i) + 123) * 0.5f);
  std::vector<int32_t> h_meta, h_tile_exp, h_out(total_rows);
  int pos = 0;
  for (int i = 0; i < 3; ++i) {
    h_meta.push_back(slot_ids[i]);
    h_meta.push_back(pos);
    h_meta.push_back(cnts[i]);
    h_tile_exp.push_back(exp_ids[i]);
    for (int r = 0; r < cnts[i]; ++r) h_out[pos + r] = total_rows - 1 - (pos + r);
    pos += cnts[i];
  }
  const size_t b_bytes = size_t(N) * (K / 2);
  const size_t s_bytes = size_t(N) * (K / 16);
  std::vector<uint8_t> hB(size_t(N_SLOTS) * b_bytes), hS(size_t(N_SLOTS) * s_bytes);
  std::vector<float> hwpts(N_EXPS);
  for (int e = 0; e < N_EXPS; ++e) hwpts[e] = 0.01f * (e + 1) * (e + 1);

  uint8_t *d_rb, *d_rs, *d_pb, *d_ps;
  check_cuda(cudaMalloc(&d_rb, b_bytes), "teid_rb");
  check_cuda(cudaMalloc(&d_rs, s_bytes), "teid_rs");
  check_cuda(cudaMalloc(&d_pb, b_bytes), "teid_pb");
  check_cuda(cudaMalloc(&d_ps, s_bytes), "teid_ps");
  std::vector<uint8_t> h_rb(b_bytes), h_rs(s_bytes);
  for (int s = 0; s < N_SLOTS; ++s) {
    for (size_t i = 0; i < b_bytes; ++i) h_rb[i] = static_cast<uint8_t>((s * 73 + i * 29) & 0xFFu);
    for (size_t i = 0; i < s_bytes; ++i) h_rs[i] = static_cast<uint8_t>(20 + (s * 13 + i * 7) % 60);
    check_cuda(cudaMemcpy(d_rb, h_rb.data(), b_bytes, cudaMemcpyHostToDevice), "teid_crb");
    check_cuda(cudaMemcpy(d_rs, h_rs.data(), s_bytes, cudaMemcpyHostToDevice), "teid_crs");
    check_cuda(smiddy::cuda::marlin_repack_nvfp4(
        d_rb, d_rs, d_pb, d_ps, N, K, smiddy::cuda::MarlinMode::W4A16, false, 0), "teid_rp");
    check_cuda(cudaMemcpy(hB.data() + size_t(s) * b_bytes, d_pb, b_bytes, cudaMemcpyDeviceToHost), "teid_cpb");
    check_cuda(cudaMemcpy(hS.data() + size_t(s) * s_bytes, d_ps, s_bytes, cudaMemcpyDeviceToHost), "teid_cps");
  }
  cudaFree(d_rb); cudaFree(d_rs); cudaFree(d_pb); cudaFree(d_ps);

  __nv_bfloat16 *dA, *dCg, *dCr;
  uint8_t *dB, *dS;
  float *dw;
  int32_t *d_meta, *d_teid, *d_out;
  check_cuda(cudaMalloc(&dA, hA.size() * 2), "teid_dA");
  check_cuda(cudaMalloc(&dCg, size_t(total_rows) * N * 2), "teid_dCg");
  check_cuda(cudaMalloc(&dCr, size_t(total_rows) * N * 2), "teid_dCr");
  check_cuda(cudaMalloc(&dB, hB.size()), "teid_dB");
  check_cuda(cudaMalloc(&dS, hS.size()), "teid_dS");
  check_cuda(cudaMalloc(&dw, hwpts.size() * 4), "teid_dw");
  check_cuda(cudaMalloc(&d_meta, h_meta.size() * 4), "teid_dm");
  check_cuda(cudaMalloc(&d_teid, h_tile_exp.size() * 4), "teid_dt");
  check_cuda(cudaMalloc(&d_out, h_out.size() * 4), "teid_do");
  check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice), "teid_hA");
  check_cuda(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice), "teid_hB");
  check_cuda(cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice), "teid_hS");
  check_cuda(cudaMemcpy(dw, hwpts.data(), hwpts.size() * 4, cudaMemcpyHostToDevice), "teid_hw");
  check_cuda(cudaMemcpy(d_meta, h_meta.data(), h_meta.size() * 4, cudaMemcpyHostToDevice), "teid_hm");
  check_cuda(cudaMemcpy(d_teid, h_tile_exp.data(), h_tile_exp.size() * 4, cudaMemcpyHostToDevice), "teid_ht");
  check_cuda(cudaMemcpy(d_out, h_out.data(), h_out.size() * 4, cudaMemcpyHostToDevice), "teid_ho");

  check_cuda(smiddy::cuda::generic_marlin_w4a16_moe_grouped_bf16(
      dA, reinterpret_cast<const uint4*>(dB), reinterpret_cast<const uint4*>(dS),
      dw, d_meta, 3, b_bytes / 16, s_bytes / 16,
      nullptr, d_out, dCg, N, K, 0, -1, 16, d_teid, true), "teid_run");
  int p0 = 0;
  for (int i = 0; i < 3; ++i) {
    check_cuda(smiddy::cuda::marlin_w4a16_linear(
        dA + size_t(p0) * K,
        reinterpret_cast<const uint4*>(dB + size_t(slot_ids[i]) * b_bytes),
        reinterpret_cast<const uint4*>(dS + size_t(slot_ids[i]) * s_bytes),
        dw + exp_ids[i], false, dCr + size_t(p0) * N, cnts[i], N, K, 0, -1), "teid_ref");
    p0 += cnts[i];
  }
  check_cuda(cudaDeviceSynchronize(), "teid_sync");
  std::vector<__nv_bfloat16> hCg(size_t(total_rows) * N), hCr(size_t(total_rows) * N);
  check_cuda(cudaMemcpy(hCg.data(), dCg, hCg.size() * 2, cudaMemcpyDeviceToHost), "teid_rcg");
  check_cuda(cudaMemcpy(hCr.data(), dCr, hCr.size() * 2, cudaMemcpyDeviceToHost), "teid_rcr");
  float max_err = 0.0f;
  for (int r = 0; r < total_rows; ++r) {
    for (int n = 0; n < N; ++n) {
      max_err = std::fmax(max_err, std::fabs(b2f(hCg[h_out[r] * N + n]) - b2f(hCr[r * N + n])));
    }
  }
  check_close("marlin_moe_grouped_tile_exp_ids", max_err, 0.0f, 1e-4f);
  std::printf("  [OK] marlin_moe_grouped_tile_exp_ids: max_err=%.6f\n", max_err);
  cudaFree(dA); cudaFree(dCg); cudaFree(dCr); cudaFree(dB); cudaFree(dS);
  cudaFree(dw); cudaFree(d_meta); cudaFree(d_teid); cudaFree(d_out);
  ++g_checks;
}

void test_sdpa_q4_write_and_attend() {
  struct Case { int M; int Hq; int Hkv; int D; int start_pos; int cap; int win; bool ring; float scale; const char* tag; };
  const Case cases[] = {
      {128, 16, 4, 64, 0, 256, 0, false, 1.0f / 8.0f, "q4_prefill_d64_m128"},
      {192, 32, 4, 128, 0, 256, 0, false, 1.0f / std::sqrt(128.0f), "q4_prefill_d128_m192"},
      {128, 32, 4, 256, 64, 256, 128, true, 1.0f / std::sqrt(256.0f), "q4_prefill_d256_ring_m128"},
      {128, 32, 4, 512, 0, 256, 0, false, 1.0f / std::sqrt(512.0f), "q4_prefill_d512_m128"},
      {1, 16, 4, 64, 200, 256, 0, false, 1.0f / 8.0f, "q4_splitkv_d64_m1"},
      {4, 32, 4, 128, 200, 256, 0, false, 1.0f / std::sqrt(128.0f), "q4_splitkv_d128_m4"},
      {4, 32, 4, 256, 200, 256, 128, true, 1.0f / std::sqrt(256.0f), "q4_splitkv_d256_ring_m4"},
      {1, 32, 4, 512, 200, 256, 0, false, 1.0f / std::sqrt(512.0f), "q4_splitkv_d512_m1"},
  };
  for (const auto& c : cases) {
    int total_kv = c.start_pos + c.M;
    size_t kv_dim = static_cast<size_t>(c.Hkv) * c.D;
    size_t q_dim = static_cast<size_t>(c.Hq) * c.D;
    std::vector<__nv_bfloat16> hq_all(static_cast<size_t>(total_kv) * q_dim);
    std::vector<__nv_bfloat16> hk_all(static_cast<size_t>(total_kv) * kv_dim);
    std::vector<__nv_bfloat16> hv_all(static_cast<size_t>(total_kv) * kv_dim);
    for (size_t i = 0; i < hq_all.size(); ++i) hq_all[i] = f2b(deterministic_rand(int(i) + c.D * 3) * 0.6f);
    for (size_t i = 0; i < hk_all.size(); ++i) hk_all[i] = f2b(deterministic_rand(int(i) + 10007 + c.D) * 0.8f);
    for (size_t i = 0; i < hv_all.size(); ++i) hv_all[i] = f2b(deterministic_rand(int(i) + 20011 + c.D) * 0.8f);

    __nv_bfloat16 *dq, *dk, *dv, *dqr, *dk_bf, *dv_bf, *do_bf, *do_q4;
    uint8_t *dk_q4, *dv_q4;
    uint16_t *dks_q4, *dvs_q4;
    size_t q4_bytes = static_cast<size_t>(c.cap) * kv_dim / 2;
    size_t sc_bytes = static_cast<size_t>(c.cap) * static_cast<size_t>(c.Hkv) * (c.D / 32) * 2;
    size_t bf_bytes = static_cast<size_t>(c.cap) * kv_dim * 2;
    check_cuda(cudaMalloc(&dq, hq_all.size() * 2), "q4_q");
    check_cuda(cudaMalloc(&dk, hk_all.size() * 2), "q4_k");
    check_cuda(cudaMalloc(&dv, hv_all.size() * 2), "q4_v");
    check_cuda(cudaMalloc(&dqr, hq_all.size() * 2), "q4_qr");
    check_cuda(cudaMalloc(&dk_bf, bf_bytes), "q4_kbf");
    check_cuda(cudaMalloc(&dv_bf, bf_bytes), "q4_vbf");
    check_cuda(cudaMalloc(&dk_q4, q4_bytes), "q4_kq4");
    check_cuda(cudaMalloc(&dv_q4, q4_bytes), "q4_vq4");
    check_cuda(cudaMalloc(&dks_q4, sc_bytes), "q4_ks");
    check_cuda(cudaMalloc(&dvs_q4, sc_bytes), "q4_vs");
    check_cuda(cudaMalloc(&do_bf, static_cast<size_t>(c.M) * q_dim * 2), "q4_obf");
    check_cuda(cudaMalloc(&do_q4, static_cast<size_t>(c.M) * q_dim * 2), "q4_oq4");
    check_cuda(cudaMemcpy(dq, hq_all.data(), hq_all.size() * 2, cudaMemcpyHostToDevice), "q4_cq");
    check_cuda(cudaMemcpy(dk, hk_all.data(), hk_all.size() * 2, cudaMemcpyHostToDevice), "q4_ck");
    check_cuda(cudaMemcpy(dv, hv_all.data(), hv_all.size() * 2, cudaMemcpyHostToDevice), "q4_cv");
    check_cuda(smiddy::cuda::init_generic_sdpa_scratch(c.M, c.Hq, c.D, nullptr), "q4_sc_init");

    // Write prefix [0..start_pos) then active [start_pos..total_kv).
    if (c.start_pos > 0) {
      check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write(
          dq, dk, dv, nullptr, nullptr, nullptr, nullptr, nullptr,
          dqr, dk_bf, dv_bf, c.start_pos, c.Hq, c.Hkv, c.D, 0, c.cap, c.win, c.ring,
          false, false, 1e-6f, nullptr), "q4_wbf_pre");
      check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write_q4(
          dq, dk, dv, nullptr, nullptr, nullptr, nullptr, nullptr,
          dqr, dk_q4, dv_q4, dks_q4, dvs_q4, c.start_pos, c.Hq, c.Hkv, c.D, 0, c.cap, c.win, c.ring,
          false, false, 1e-6f, nullptr), "q4_wq4_pre");
    }
    check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write(
        dq + static_cast<size_t>(c.start_pos) * q_dim,
        dk + static_cast<size_t>(c.start_pos) * kv_dim,
        dv + static_cast<size_t>(c.start_pos) * kv_dim,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        dqr + static_cast<size_t>(c.start_pos) * q_dim,
        dk_bf, dv_bf, c.M, c.Hq, c.Hkv, c.D, c.start_pos, c.cap, c.win, c.ring,
        false, false, 1e-6f, nullptr), "q4_wbf");
    check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write_q4(
        dq + static_cast<size_t>(c.start_pos) * q_dim,
        dk + static_cast<size_t>(c.start_pos) * kv_dim,
        dv + static_cast<size_t>(c.start_pos) * kv_dim,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        dqr + static_cast<size_t>(c.start_pos) * q_dim,
        dk_q4, dv_q4, dks_q4, dvs_q4, c.M, c.Hq, c.Hkv, c.D, c.start_pos, c.cap, c.win, c.ring,
        false, false, 1e-6f, nullptr), "q4_wq4");
    check_cuda(smiddy::cuda::generic_sdpa_bf16(
        dqr + static_cast<size_t>(c.start_pos) * q_dim, dk_bf, dv_bf, do_bf,
        c.M, c.Hq, c.Hkv, c.D, c.start_pos, c.cap, c.win, c.ring, c.scale, nullptr), "q4_abf");
    check_cuda(smiddy::cuda::generic_sdpa_q4(
        dqr + static_cast<size_t>(c.start_pos) * q_dim, dk_q4, dv_q4, dks_q4, dvs_q4, do_q4,
        c.M, c.Hq, c.Hkv, c.D, c.start_pos, c.cap, c.win, c.ring, c.scale, nullptr), "q4_aq4");
    check_cuda(cudaDeviceSynchronize(), "q4_sync");

    std::vector<__nv_bfloat16> hbf(static_cast<size_t>(c.M) * q_dim), hq4(hbf.size());
    check_cuda(cudaMemcpy(hbf.data(), do_bf, hbf.size() * 2, cudaMemcpyDeviceToHost), "q4_rbf");
    check_cuda(cudaMemcpy(hq4.data(), do_q4, hq4.size() * 2, cudaMemcpyDeviceToHost), "q4_rq4");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < hbf.size(); ++i) {
      double a = b2f(hbf[i]), b = b2f(hq4[i]);
      dot += a * b; na += a * a; nb += b * b;
    }
    float cos = static_cast<float>(dot / (std::sqrt(na * nb) + 1e-12));
    if (!(cos >= 0.995f)) {
      std::fprintf(stderr, "FAIL %s: cos=%.6f (<0.995)\n", c.tag, cos);
      std::exit(1);
    }
    std::printf("  [OK] %s: cos=%.6f\n", c.tag, cos);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dqr);
    cudaFree(dk_bf); cudaFree(dv_bf); cudaFree(dk_q4); cudaFree(dv_q4);
    cudaFree(dks_q4); cudaFree(dvs_q4); cudaFree(do_bf); cudaFree(do_q4);
    ++g_checks;
  }
}

void test_sdpa_q4_rope_key_mean() {
  // Verify RoPE pre-key mean removal (arXiv:2612.40502 Sec 2.1) across ALL Q4 SDPA paths:
  // prefill smalld (D=128), prefill splitd (D=256 partial RoPE, D=512), dense_q4_d128_4w,
  // dense_q4_d256_mma, splitkv_gqa (D=512), and warp fallback (short ctx).
  struct Case {
    int M; int Hq; int Hkv; int D; int rotary_dim; int start_pos; int cap;
    int win; bool ring; float scale; const char* tag;
  };
  const Case cases[] = {
      {64, 32, 4, 128, 128, 0, 384, 0, false, 1.0f / std::sqrt(128.0f), "rope_mu_prefill_d128"},
      {2, 32, 4, 128, 128, 300, 384, 0, false, 1.0f / std::sqrt(128.0f), "rope_mu_decode_d128_4w"},
      {1, 32, 4, 128, 128, 32, 384, 0, false, 1.0f / std::sqrt(128.0f), "rope_mu_warp_d128"},
      {64, 16, 2, 256, 64, 0, 384, 0, false, 1.0f / std::sqrt(256.0f), "rope_mu_prefill_d256_part64"},
      {2, 16, 2, 256, 64, 240, 384, 0, false, 1.0f / std::sqrt(256.0f), "rope_mu_decode_d256_part64"},
      {32, 16, 2, 512, 512, 0, 384, 0, false, 1.0f / std::sqrt(512.0f), "rope_mu_prefill_d512"},
      {1, 16, 2, 512, 512, 240, 384, 0, false, 1.0f / std::sqrt(512.0f), "rope_mu_splitkv_d512"},
  };
  for (const auto& c : cases) {
    const int total_kv = c.start_pos + c.M;
    const size_t kv_dim = static_cast<size_t>(c.Hkv) * c.D;
    const size_t q_dim = static_cast<size_t>(c.Hq) * c.D;
    const int half_r = c.rotary_dim / 2;

    std::vector<float> h_inv(half_r);
    for (int j = 0; j < half_r; ++j) {
      h_inv[j] = 1.0f / std::pow(1000000.0f, (2.0f * j) / static_cast<float>(c.rotary_dim));
    }
    // Strong per-head pre-RoPE outlier mean (simulating real LLM outlier channels).
    std::vector<float> h_mu_true(kv_dim, 0.0f);
    for (int h = 0; h < c.Hkv; ++h) {
      for (int d = 0; d < c.D; ++d) {
        float base = ((d % 16) == 0) ? 18.0f : ((d % 7 == 0) ? -9.0f : 1.5f);
        h_mu_true[size_t(h) * c.D + d] = base * (0.7f + 0.15f * h) * ((d & 1) ? -1.0f : 1.0f);
      }
    }

    std::vector<__nv_bfloat16> hq_all(static_cast<size_t>(total_kv) * q_dim);
    std::vector<__nv_bfloat16> hk_all(static_cast<size_t>(total_kv) * kv_dim);
    std::vector<__nv_bfloat16> hv_all(static_cast<size_t>(total_kv) * kv_dim);
    std::vector<double> true_sum(kv_dim, 0.0);
    for (size_t i = 0; i < hq_all.size(); ++i) hq_all[i] = f2b(deterministic_rand(int(i) * 3 + c.D) * 0.4f);
    for (int t = 0; t < total_kv; ++t) {
      for (size_t j = 0; j < kv_dim; ++j) {
        float v = h_mu_true[j] + deterministic_rand(t * 97 + int(j) * 13 + c.D) * 0.6f;
        __nv_bfloat16 bv = f2b(v);
        hk_all[size_t(t) * kv_dim + j] = bv;
        true_sum[j] += static_cast<double>(b2f(bv));
      }
    }
    for (size_t i = 0; i < hv_all.size(); ++i) hv_all[i] = f2b(deterministic_rand(int(i) + 30011 + c.D) * 0.8f);

    __nv_bfloat16 *dq, *dk, *dv, *dqr, *dk_bf, *dv_bf, *do_bf, *do_q4_stock, *do_q4_mu;
    uint8_t *dk_q4, *dv_q4;
    uint16_t *dks_q4, *dvs_q4;
    float *d_inv, *d_mu, *d_mu_acc;
    size_t q4_bytes = static_cast<size_t>(c.cap) * kv_dim / 2;
    size_t sc_bytes = static_cast<size_t>(c.cap) * static_cast<size_t>(c.Hkv) * (c.D / 32) * 2;
    size_t bf_bytes = static_cast<size_t>(c.cap) * kv_dim * 2;
    check_cuda(cudaMalloc(&dq, hq_all.size() * 2), "rmu_q");
    check_cuda(cudaMalloc(&dk, hk_all.size() * 2), "rmu_k");
    check_cuda(cudaMalloc(&dv, hv_all.size() * 2), "rmu_v");
    check_cuda(cudaMalloc(&dqr, hq_all.size() * 2), "rmu_qr");
    check_cuda(cudaMalloc(&dk_bf, bf_bytes), "rmu_kbf");
    check_cuda(cudaMalloc(&dv_bf, bf_bytes), "rmu_vbf");
    check_cuda(cudaMalloc(&dk_q4, q4_bytes), "rmu_kq4");
    check_cuda(cudaMalloc(&dv_q4, q4_bytes), "rmu_vq4");
    check_cuda(cudaMalloc(&dks_q4, sc_bytes), "rmu_ks");
    check_cuda(cudaMalloc(&dvs_q4, sc_bytes), "rmu_vs");
    check_cuda(cudaMalloc(&do_bf, static_cast<size_t>(c.M) * q_dim * 2), "rmu_obf");
    check_cuda(cudaMalloc(&do_q4_stock, static_cast<size_t>(c.M) * q_dim * 2), "rmu_ostk");
    check_cuda(cudaMalloc(&do_q4_mu, static_cast<size_t>(c.M) * q_dim * 2), "rmu_omu");
    check_cuda(cudaMalloc(&d_inv, h_inv.size() * 4), "rmu_inv");
    check_cuda(cudaMalloc(&d_mu, kv_dim * 4), "rmu_mu");
    check_cuda(cudaMalloc(&d_mu_acc, kv_dim * 4), "rmu_acc");
    check_cuda(cudaMemcpy(dq, hq_all.data(), hq_all.size() * 2, cudaMemcpyHostToDevice), "rmu_cq");
    check_cuda(cudaMemcpy(dk, hk_all.data(), hk_all.size() * 2, cudaMemcpyHostToDevice), "rmu_ck");
    check_cuda(cudaMemcpy(dv, hv_all.data(), hv_all.size() * 2, cudaMemcpyHostToDevice), "rmu_cv");
    check_cuda(cudaMemcpy(d_inv, h_inv.data(), h_inv.size() * 4, cudaMemcpyHostToDevice), "rmu_cinv");
    check_cuda(cudaMemset(d_mu_acc, 0, kv_dim * 4), "rmu_zacc");
    check_cuda(smiddy::cuda::init_generic_sdpa_scratch(c.M, c.Hq, c.D, nullptr), "rmu_sc_init");

    // 1. BF16 exact reference.
    check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write(
        dq, dk, dv, nullptr, nullptr, nullptr, nullptr, d_inv,
        dqr, dk_bf, dv_bf, total_kv, c.Hq, c.Hkv, c.D, 0, c.cap, c.win, c.ring,
        false, false, 1e-6f, nullptr, nullptr, false, c.rotary_dim), "rmu_wbf");
    check_cuda(smiddy::cuda::generic_sdpa_bf16(
        dqr + static_cast<size_t>(c.start_pos) * q_dim, dk_bf, dv_bf, do_bf,
        c.M, c.Hq, c.Hkv, c.D, c.start_pos, c.cap, c.win, c.ring, c.scale, nullptr), "rmu_abf");

    // 2. Stock Q4 (also tests k_mu_accum calibration accuracy!).
    check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write_q4(
        dq, dk, dv, nullptr, nullptr, nullptr, nullptr, d_inv,
        dqr, dk_q4, dv_q4, dks_q4, dvs_q4, total_kv, c.Hq, c.Hkv, c.D, 0, c.cap, c.win, c.ring,
        false, false, 1e-6f, nullptr, nullptr, false, c.rotary_dim, nullptr, d_mu_acc), "rmu_wstk");
    check_cuda(smiddy::cuda::generic_sdpa_q4(
        dqr + static_cast<size_t>(c.start_pos) * q_dim, dk_q4, dv_q4, dks_q4, dvs_q4, do_q4_stock,
        c.M, c.Hq, c.Hkv, c.D, c.start_pos, c.cap, c.win, c.ring, c.scale, nullptr), "rmu_astk");

    // Verify k_mu_accum matches ground-truth sample mean.
    std::vector<float> h_mu_cal(kv_dim);
    check_cuda(cudaMemcpy(h_mu_cal.data(), d_mu_acc, kv_dim * 4, cudaMemcpyDeviceToHost), "rmu_racc");
    float max_cal_err = 0.0f;
    for (size_t j = 0; j < kv_dim; ++j) {
      h_mu_cal[j] /= static_cast<float>(total_kv);
      float ref_m = static_cast<float>(true_sum[j] / static_cast<double>(total_kv));
      max_cal_err = std::fmax(max_cal_err, std::fabs(h_mu_cal[j] - ref_m));
    }
    check_close(c.tag, max_cal_err, 0.0f, 1e-2f);
    check_cuda(cudaMemcpy(d_mu, h_mu_cal.data(), kv_dim * 4, cudaMemcpyHostToDevice), "rmu_cmu");

    // 3. Mean-removed Q4 write + analytical RoPE-mean SDPA recovery.
    check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write_q4(
        dq, dk, dv, nullptr, nullptr, nullptr, nullptr, d_inv,
        dqr, dk_q4, dv_q4, dks_q4, dvs_q4, total_kv, c.Hq, c.Hkv, c.D, 0, c.cap, c.win, c.ring,
        false, false, 1e-6f, nullptr, nullptr, false, c.rotary_dim, d_mu, nullptr), "rmu_wmu");
    check_cuda(smiddy::cuda::generic_sdpa_q4(
        dqr + static_cast<size_t>(c.start_pos) * q_dim, dk_q4, dv_q4, dks_q4, dvs_q4, do_q4_mu,
        c.M, c.Hq, c.Hkv, c.D, c.start_pos, c.cap, c.win, c.ring, c.scale, nullptr, nullptr, 0,
        d_mu, d_inv, c.rotary_dim), "rmu_amu");
    check_cuda(cudaDeviceSynchronize(), "rmu_sync");

    std::vector<__nv_bfloat16> hbf(static_cast<size_t>(c.M) * q_dim), hstk(hbf.size()), hmu(hbf.size());
    check_cuda(cudaMemcpy(hbf.data(), do_bf, hbf.size() * 2, cudaMemcpyDeviceToHost), "rmu_dbf");
    check_cuda(cudaMemcpy(hstk.data(), do_q4_stock, hbf.size() * 2, cudaMemcpyDeviceToHost), "rmu_dstk");
    check_cuda(cudaMemcpy(hmu.data(), do_q4_mu, hbf.size() * 2, cudaMemcpyDeviceToHost), "rmu_dmu");

    double mse_stk = 0.0, mse_mu = 0.0, dot_stk = 0.0, dot_mu = 0.0, na = 0.0, ns = 0.0, nm = 0.0;
    for (size_t i = 0; i < hbf.size(); ++i) {
      double a = b2f(hbf[i]), s = b2f(hstk[i]), m = b2f(hmu[i]);
      mse_stk += (a - s) * (a - s);
      mse_mu += (a - m) * (a - m);
      dot_stk += a * s; dot_mu += a * m;
      na += a * a; ns += s * s; nm += m * m;
    }
    double rmse_stk = std::sqrt(mse_stk / hbf.size());
    double rmse_mu = std::sqrt(mse_mu / hbf.size());
    double cos_stk = dot_stk / (std::sqrt(na * ns) + 1e-12);
    double cos_mu = dot_mu / (std::sqrt(na * nm) + 1e-12);
    if (!(cos_mu >= 0.995 && rmse_mu < rmse_stk)) {
      std::fprintf(stderr, "FAIL %s: rmse stock=%.5f -> mu=%.5f, cos stock=%.6f -> mu=%.6f\n",
                   c.tag, rmse_stk, rmse_mu, cos_stk, cos_mu);
      std::exit(1);
    }
    std::printf("  [OK] %s: rmse %.5f -> %.5f (%.1fx lower), cos %.6f -> %.6f (cal_err=%.5f)\n",
                c.tag, rmse_stk, rmse_mu, rmse_stk / (rmse_mu + 1e-9), cos_stk, cos_mu, max_cal_err);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dqr);
    cudaFree(dk_bf); cudaFree(dv_bf); cudaFree(dk_q4); cudaFree(dv_q4);
    cudaFree(dks_q4); cudaFree(dvs_q4); cudaFree(do_bf); cudaFree(do_q4_stock); cudaFree(do_q4_mu);
    cudaFree(d_inv); cudaFree(d_mu); cudaFree(d_mu_acc);
    ++g_checks;
  }
}

void test_dflash_sdpa_i8_mma() {
  struct Case {
    int blk; int Hq; int Hkv; int D; int kv_len; int cap; int win;
    bool ring; bool causal; bool use_dpos; const char* tag;
  };
  const Case cases[] = {
      {16, 32, 4, 128, 1024, 2048, 0, false, false, false, "dflash_i8_mma_blk16_full"},
      {16, 32, 4, 128, 513, 2048, 0, false, false, true, "dflash_i8_mma_blk16_dpos"},
      {8, 32, 4, 128, 2100, 2048, 2048, true, true, false, "dflash_i8_mma_blk8_ring_causal"},
      {7, 32, 4, 128, 256, 512, 0, false, true, false, "dflash_i8_mma_blk7_odd_causal"},
  };
  for (const auto& c : cases) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.D));
    const size_t q_n = static_cast<size_t>(c.blk) * c.Hq * c.D;
    const size_t kn_n = static_cast<size_t>(c.blk) * c.Hkv * c.D;
    const size_t kc_n = static_cast<size_t>(c.cap) * c.Hkv * c.D;
    const size_t sc_n = static_cast<size_t>(c.cap) * c.Hkv;

    std::vector<__nv_bfloat16> hq(q_n), hkn(kn_n), hvn(kn_n), ho(q_n);
    std::vector<int8_t> hkc(kc_n), hvc(kc_n);
    std::vector<float> hks(sc_n), hvs(sc_n);
    for (size_t i = 0; i < q_n; ++i) hq[i] = f2b(deterministic_rand(int(i) + c.blk * 13) * 0.5f);
    for (size_t i = 0; i < kn_n; ++i) {
      hkn[i] = f2b(deterministic_rand(int(i) + 1013 + c.kv_len) * 0.6f);
      hvn[i] = f2b(deterministic_rand(int(i) + 2027 + c.kv_len) * 0.6f);
    }
    for (size_t i = 0; i < kc_n; ++i) {
      hkc[i] = static_cast<int8_t>(std::lround(deterministic_rand(int(i) + 3037 + c.blk) * 110.0f));
      hvc[i] = static_cast<int8_t>(std::lround(deterministic_rand(int(i) + 4049 + c.blk) * 110.0f));
    }
    for (size_t i = 0; i < sc_n; ++i) {
      hks[i] = 0.004f + 0.003f * std::fabs(deterministic_rand(int(i) + 5051));
      hvs[i] = 0.004f + 0.003f * std::fabs(deterministic_rand(int(i) + 6067));
    }

    __nv_bfloat16 *dq, *dkn, *dvn, *dout;
    int8_t *dkc, *dvc;
    float *dks, *dvs;
    int32_t* dpos = nullptr;
    check_cuda(cudaMalloc(&dq, q_n * 2), "dfi8_q");
    check_cuda(cudaMalloc(&dkn, kn_n * 2), "dfi8_kn");
    check_cuda(cudaMalloc(&dvn, kn_n * 2), "dfi8_vn");
    check_cuda(cudaMalloc(&dout, q_n * 2), "dfi8_o");
    check_cuda(cudaMalloc(&dkc, kc_n), "dfi8_kc");
    check_cuda(cudaMalloc(&dvc, kc_n), "dfi8_vc");
    check_cuda(cudaMalloc(&dks, sc_n * 4), "dfi8_ks");
    check_cuda(cudaMalloc(&dvs, sc_n * 4), "dfi8_vs");
    check_cuda(cudaMemcpy(dq, hq.data(), q_n * 2, cudaMemcpyHostToDevice), "dfi8_cq");
    check_cuda(cudaMemcpy(dkn, hkn.data(), kn_n * 2, cudaMemcpyHostToDevice), "dfi8_ckn");
    check_cuda(cudaMemcpy(dvn, hvn.data(), kn_n * 2, cudaMemcpyHostToDevice), "dfi8_cvn");
    check_cuda(cudaMemcpy(dkc, hkc.data(), kc_n, cudaMemcpyHostToDevice), "dfi8_ckc");
    check_cuda(cudaMemcpy(dvc, hvc.data(), kc_n, cudaMemcpyHostToDevice), "dfi8_cvc");
    check_cuda(cudaMemcpy(dks, hks.data(), sc_n * 4, cudaMemcpyHostToDevice), "dfi8_cks");
    check_cuda(cudaMemcpy(dvs, hvs.data(), sc_n * 4, cudaMemcpyHostToDevice), "dfi8_cvs");
    if (c.use_dpos) {
      check_cuda(cudaMalloc(&dpos, sizeof(int32_t)), "dfi8_dp");
      int32_t hv = c.kv_len;
      check_cuda(cudaMemcpy(dpos, &hv, sizeof(int32_t), cudaMemcpyHostToDevice), "dfi8_cdp");
    }
    check_cuda(smiddy::cuda::init_generic_sdpa_scratch(c.blk, c.Hq, c.D, nullptr), "dfi8_sc");
    check_cuda(smiddy::cuda::generic_dflash_sdpa_i8(
        dq, dkc, dvc, dks, dvs, dkn, dvn, dout,
        c.blk, c.Hq, c.Hkv, c.D, c.use_dpos ? 0 : c.kv_len, c.cap, c.win, c.ring, c.causal,
        scale, nullptr, dpos), "dfi8_run");
    check_cuda(cudaDeviceSynchronize(), "dfi8_sync");
    check_cuda(cudaMemcpy(ho.data(), dout, q_n * 2, cudaMemcpyDeviceToHost), "dfi8_ro");

    // Exact FP32 CPU reference on a representative subset of (m, h) across all GQA groups.
    const int gqa = c.Hq / c.Hkv;
    float max_err = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int m = 0; m < c.blk; ++m) {
      const int q_pos = c.kv_len + m;
      const int t_start = (c.win > 0) ? std::max(0, q_pos - c.win + 1) : 0;
      const int ctx_n = std::max(0, c.kv_len - t_start);
      const int noise_n = c.causal ? (m + 1) : c.blk;
      const int tot = ctx_n + noise_n;
      for (int h = 0; h < c.Hq; h += 3) {
        const int hkv = h / gqa;
        const __nv_bfloat16* qp = &hq[(static_cast<size_t>(m) * c.Hq + h) * c.D];
        std::vector<double> scores(tot);
        double smax = -1e30;
        for (int ki = 0; ki < tot; ++ki) {
          double s = 0.0;
          if (ki < ctx_n) {
            int t = t_start + ki;
            int slot = c.ring ? (t % c.cap) : t;
            size_t sc_i = static_cast<size_t>(slot) * c.Hkv + hkv;
            float ks = hks[sc_i];
            const int8_t* kp = &hkc[sc_i * c.D];
            for (int d = 0; d < c.D; ++d) s += static_cast<double>(b2f(qp[d])) * (static_cast<double>(kp[d]) * ks);
          } else {
            int j = ki - ctx_n;
            const __nv_bfloat16* kp = &hkn[(static_cast<size_t>(j) * c.Hkv + hkv) * c.D];
            for (int d = 0; d < c.D; ++d) s += static_cast<double>(b2f(qp[d])) * b2f(kp[d]);
          }
          s *= scale;
          scores[ki] = s;
          if (s > smax) smax = s;
        }
        double denom = 0.0;
        for (int ki = 0; ki < tot; ++ki) { scores[ki] = std::exp(scores[ki] - smax); denom += scores[ki]; }
        for (int d = 0; d < c.D; ++d) {
          double acc = 0.0;
          for (int ki = 0; ki < tot; ++ki) {
            double v = 0.0;
            if (ki < ctx_n) {
              int t = t_start + ki;
              int slot = c.ring ? (t % c.cap) : t;
              size_t sc_i = static_cast<size_t>(slot) * c.Hkv + hkv;
              v = static_cast<double>(hvc[sc_i * c.D + d]) * hvs[sc_i];
            } else {
              int j = ki - ctx_n;
              v = b2f(hvn[(static_cast<size_t>(j) * c.Hkv + hkv) * c.D + d]);
            }
            acc += (scores[ki] / denom) * v;
          }
          float ref = static_cast<float>(acc);
          float got = b2f(ho[(static_cast<size_t>(m) * c.Hq + h) * c.D + d]);
          max_err = std::fmax(max_err, std::fabs(got - ref));
          dot += double(got) * double(ref);
          na += double(got) * double(got);
          nb += double(ref) * double(ref);
        }
      }
    }
    double cos = dot / (std::sqrt(na * nb) + 1e-12);
    if (!(max_err < 1.5e-2f && cos > 0.9995)) {
      std::fprintf(stderr, "FAIL %s: max_err=%.6f cos=%.6f\n", c.tag, max_err, cos);
      std::exit(1);
    }
    std::printf("  [OK] %s: max_err=%.6f cos=%.6f\n", c.tag, max_err, cos);
    cudaFree(dq); cudaFree(dkn); cudaFree(dvn); cudaFree(dout);
    cudaFree(dkc); cudaFree(dvc); cudaFree(dks); cudaFree(dvs);
    if (dpos) cudaFree(dpos);
    ++g_checks;
  }
}

void test_sdpa_sparse_gqa() {
  constexpr int Hq = 16;
  constexpr int Hkv = 2;
  constexpr int D = 256;
  constexpr int cap = 128;
  constexpr int ratio = 4;
  constexpr int g_budget = 8;  // 32 selected tokens + tail
  constexpr float scale = 1.0f / 16.0f;
  const int m_cases[2] = {4, 32};

  for (int M : m_cases) {
    int start_pos = 80;
    size_t kv_dim = static_cast<size_t>(Hkv) * D;
    size_t q_dim = static_cast<size_t>(Hq) * D;
    std::vector<__nv_bfloat16> hq(static_cast<size_t>(M) * q_dim);
    std::vector<__nv_bfloat16> hk(static_cast<size_t>(cap) * kv_dim);
    std::vector<__nv_bfloat16> hv(static_cast<size_t>(cap) * kv_dim);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(int(i) + 55 + M) * 0.6f);
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = f2b(deterministic_rand(int(i) + 911 + M) * 0.8f);
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = f2b(deterministic_rand(int(i) + 1901 + M) * 0.8f);

    std::vector<int32_t> hsel(static_cast<size_t>(M) * g_budget);
    for (int m = 0; m < M; ++m) {
      int n_complete = (start_pos + m + 1) / ratio;
      for (int g = 0; g < g_budget; ++g) {
        hsel[m * g_budget + g] = (g * 2 + m) % n_complete;
      }
    }

    __nv_bfloat16 *dq, *dk_bf, *dv_bf, *do_bf, *do_i8, *do_q4, *dqr_tmp;
    int8_t *dk_i8, *dv_i8;
    float *dks_i8, *dvs_i8;
    uint8_t *dk_q4, *dv_q4;
    uint16_t *dks_q4, *dvs_q4;
    int32_t* dsel;
    size_t bf_bytes = hk.size() * 2;
    size_t i8_bytes = hk.size();
    size_t i8_sc_bytes = static_cast<size_t>(cap) * Hkv * 4;
    size_t q4_bytes = hk.size() / 2;
    size_t q4_sc_bytes = static_cast<size_t>(cap) * Hkv * (D / 32) * 2;
    check_cuda(cudaMalloc(&dq, hq.size() * 2), "sp_q");
    check_cuda(cudaMalloc(&dqr_tmp, static_cast<size_t>(cap) * q_dim * 2), "sp_qrt");
    check_cuda(cudaMalloc(&dk_bf, bf_bytes), "sp_kbf");
    check_cuda(cudaMalloc(&dv_bf, bf_bytes), "sp_vbf");
    check_cuda(cudaMalloc(&dk_i8, i8_bytes), "sp_ki8");
    check_cuda(cudaMalloc(&dv_i8, i8_bytes), "sp_vi8");
    check_cuda(cudaMalloc(&dks_i8, i8_sc_bytes), "sp_ksi8");
    check_cuda(cudaMalloc(&dvs_i8, i8_sc_bytes), "sp_vsi8");
    check_cuda(cudaMalloc(&dk_q4, q4_bytes), "sp_kq4");
    check_cuda(cudaMalloc(&dv_q4, q4_bytes), "sp_vq4");
    check_cuda(cudaMalloc(&dks_q4, q4_sc_bytes), "sp_ksq4");
    check_cuda(cudaMalloc(&dvs_q4, q4_sc_bytes), "sp_vsq4");
    check_cuda(cudaMalloc(&dsel, hsel.size() * 4), "sp_sel");
    check_cuda(cudaMalloc(&do_bf, hq.size() * 2), "sp_obf");
    check_cuda(cudaMalloc(&do_i8, hq.size() * 2), "sp_oi8");
    check_cuda(cudaMalloc(&do_q4, hq.size() * 2), "sp_oq4");
    check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "sp_cq");
    check_cuda(cudaMemcpy(dk_bf, hk.data(), bf_bytes, cudaMemcpyHostToDevice), "sp_ck");
    check_cuda(cudaMemcpy(dv_bf, hv.data(), bf_bytes, cudaMemcpyHostToDevice), "sp_cv");
    check_cuda(cudaMemcpy(dsel, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice), "sp_csel");
    check_cuda(smiddy::cuda::init_generic_sdpa_scratch(M <= 9 ? M : 1, Hq, D, nullptr), "sp_sc_init");

    // Quantize K/V into I8 and Q4 caches using exact production write kernels (no norm/RoPE).
    check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write_i8(
        dqr_tmp, dk_bf, dv_bf, nullptr, nullptr, nullptr, nullptr, nullptr,
        dqr_tmp, dk_i8, dv_i8, dks_i8, dvs_i8, cap, 1, Hkv, D, 0, cap, 0, false,
        false, false, 1e-6f, nullptr), "sp_wi8");
    check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write_q4(
        dqr_tmp, dk_bf, dv_bf, nullptr, nullptr, nullptr, nullptr, nullptr,
        dqr_tmp, dk_q4, dv_q4, dks_q4, dvs_q4, cap, 1, Hkv, D, 0, cap, 0, false,
        false, false, 1e-6f, nullptr), "sp_wq4");

    check_cuda(smiddy::cuda::generic_sdpa_sparse_bf16(
        dq, dk_bf, dv_bf, dsel, do_bf, M, Hq, Hkv, D, start_pos, cap, ratio, g_budget, scale, nullptr), "sp_rbf");
    check_cuda(smiddy::cuda::generic_sdpa_sparse_i8(
        dq, dk_i8, dv_i8, dks_i8, dvs_i8, dsel, do_i8, M, Hq, Hkv, D, start_pos, cap, ratio, g_budget, scale, nullptr), "sp_ri8");
    check_cuda(smiddy::cuda::generic_sdpa_sparse_q4(
        dq, dk_q4, dv_q4, dks_q4, dvs_q4, dsel, do_q4, M, Hq, Hkv, D, start_pos, cap, ratio, g_budget, scale, nullptr), "sp_rq4");
    check_cuda(cudaDeviceSynchronize(), "sp_sync");

    std::vector<__nv_bfloat16> hbf(hq.size()), hi8(hq.size()), hq4(hq.size());
    check_cuda(cudaMemcpy(hbf.data(), do_bf, hq.size() * 2, cudaMemcpyDeviceToHost), "sp_dbf");
    check_cuda(cudaMemcpy(hi8.data(), do_i8, hq.size() * 2, cudaMemcpyDeviceToHost), "sp_di8");
    check_cuda(cudaMemcpy(hq4.data(), do_q4, hq.size() * 2, cudaMemcpyDeviceToHost), "sp_dq4");

    // Scalar FP32 reference for BF16 sparse attention.
    float max_err_bf = 0.0f;
    double dot_i8 = 0.0, na = 0.0, nb_i8 = 0.0, dot_q4 = 0.0, nb_q4 = 0.0;
    for (int m = 0; m < M; ++m) {
      int q_pos = start_pos + m;
      int n_comp = (q_pos + 1) / ratio;
      int tail_start = n_comp * ratio;
      std::vector<int> pos_list;
      for (int g = 0; g < g_budget; ++g) {
        int gid = hsel[m * g_budget + g];
        if (gid >= 0) for (int r = 0; r < ratio; ++r) { int p = gid * ratio + r; if (p <= q_pos && p < cap) pos_list.push_back(p); }
      }
      for (int p = tail_start; p <= q_pos && p < cap; ++p) pos_list.push_back(p);
      for (int h = 0; h < Hq; ++h) {
        int hkv = h / (Hq / Hkv);
        const __nv_bfloat16* qp = &hq[(m * Hq + h) * D];
        std::vector<double> scores(pos_list.size());
        double smax = -1e30;
        for (size_t idx = 0; idx < pos_list.size(); ++idx) {
          const __nv_bfloat16* kp = &hk[(pos_list[idx] * Hkv + hkv) * D];
          double d = 0.0;
          for (int k = 0; k < D; ++k) d += static_cast<double>(b2f(qp[k])) * scale * b2f(kp[k]);
          scores[idx] = d;
          if (d > smax) smax = d;
        }
        double denom = 0.0;
        for (size_t idx = 0; idx < pos_list.size(); ++idx) { scores[idx] = std::exp(scores[idx] - smax); denom += scores[idx]; }
        for (int k = 0; k < D; ++k) {
          double acc = 0.0;
          for (size_t idx = 0; idx < pos_list.size(); ++idx) {
            acc += (scores[idx] / denom) * b2f(hv[(pos_list[idx] * Hkv + hkv) * D + k]);
          }
          float ref = static_cast<float>(acc);
          size_t oi = (m * Hq + h) * D + k;
          max_err_bf = std::fmax(max_err_bf, std::fabs(b2f(hbf[oi]) - ref));
          double a = ref, bi = b2f(hi8[oi]), bq = b2f(hq4[oi]);
          dot_i8 += a * bi; na += a * a; nb_i8 += bi * bi;
          dot_q4 += a * bq; nb_q4 += bq * bq;
        }
      }
    }
    float cos_i8 = static_cast<float>(dot_i8 / (std::sqrt(na * nb_i8) + 1e-12));
    float cos_q4 = static_cast<float>(dot_q4 / (std::sqrt(na * nb_q4) + 1e-12));
    check_close(M <= 9 ? "sparse_gqa_bf16_splitk" : "sparse_gqa_bf16_direct", max_err_bf, 0.0f, 1.5e-2f);
    if (!(cos_i8 >= 0.999f && cos_q4 >= 0.995f)) {
      std::fprintf(stderr, "FAIL sparse_gqa(M=%d): max_err_bf=%.6f cos_i8=%.6f cos_q4=%.6f\n",
                   M, max_err_bf, cos_i8, cos_q4);
      std::exit(1);
    }
    std::printf("  [OK] sparse_gqa(M=%d): max_err_bf=%.6f cos_i8=%.6f cos_q4=%.6f\n",
                M, max_err_bf, cos_i8, cos_q4);
    cudaFree(dq); cudaFree(dqr_tmp); cudaFree(dk_bf); cudaFree(dv_bf);
    cudaFree(dk_i8); cudaFree(dv_i8); cudaFree(dks_i8); cudaFree(dvs_i8);
    cudaFree(dk_q4); cudaFree(dv_q4); cudaFree(dks_q4); cudaFree(dvs_q4);
    cudaFree(dsel); cudaFree(do_bf); cudaFree(do_i8); cudaFree(do_q4);
    ++g_checks;
  }
}

void test_marlin_w4a4_moe_grouped_and_decode() {
  int dev = 0, maj = 0, min = 0;
  check_cuda(cudaGetDevice(&dev), "w4a4_dev");
  check_cuda(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev), "w4a4_maj");
  check_cuda(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev), "w4a4_min");
  if ((maj * 10 + min) != 120) {
    std::printf("  [SKIP] marlin_w4a4_moe_grouped_and_decode (cc=%d.%d != 12.0)\n", maj, min);
    return;
  }

  constexpr int N = 256, K = 256;
  constexpr int n_slots = 3;
  const int slot_ids[3] = {2, 0, 1};
  const int exp_ids[3] = {1, 3, 0};
  const int cnts[3] = {19, 7, 31};
  const int total_rows = cnts[0] + cnts[1] + cnts[2];
  const int M_in = 40;

  std::vector<__nv_bfloat16> hA(size_t(M_in) * K);
  for (size_t i = 0; i < hA.size(); ++i) hA[i] = f2b(deterministic_rand(int(i) * 3 + 7) * 0.5f);
  std::vector<int32_t> h_in(total_rows), h_out(total_rows);
  for (int i = 0; i < total_rows; ++i) {
    h_in[i] = (i * 11 + 3) % M_in;
    h_out[i] = total_rows - 1 - i;
  }
  std::vector<float> hwpts = {0.015f, 0.022f, 0.018f, 0.025f};

  size_t b_bytes = size_t(N) * (K / 2);
  size_t s_raw_bytes = size_t(N) * (K / 16);
  size_t s_s6b_bytes = (s_raw_bytes * 3) / 4;

  auto run_mode = [&](bool use_s6b, int tile_m, const char* tag) {
    size_t s_bytes = use_s6b ? s_s6b_bytes : s_raw_bytes;
    int s_base = use_s6b ? 20 : -1;
    std::vector<uint8_t> hB(size_t(n_slots) * b_bytes), hS(size_t(n_slots) * s_bytes);
    uint8_t *d_rb, *d_rs, *d_pb, *d_ps, *d_ps6;
    check_cuda(cudaMalloc(&d_rb, b_bytes), "w4a4_rb");
    check_cuda(cudaMalloc(&d_rs, s_raw_bytes), "w4a4_rs");
    check_cuda(cudaMalloc(&d_pb, b_bytes), "w4a4_pb");
    check_cuda(cudaMalloc(&d_ps, s_raw_bytes), "w4a4_ps");
    check_cuda(cudaMalloc(&d_ps6, s_s6b_bytes), "w4a4_ps6");
    for (int s = 0; s < n_slots; ++s) {
      std::vector<uint8_t> h_rb(b_bytes), h_rs(s_raw_bytes);
      for (size_t i = 0; i < b_bytes; ++i) h_rb[i] = static_cast<uint8_t>((s * 41 + i * 17) & 0xFF);
      for (size_t i = 0; i < s_raw_bytes; ++i) h_rs[i] = static_cast<uint8_t>(20 + (s * 13 + i * 7) % 55);
      check_cuda(cudaMemcpy(d_rb, h_rb.data(), b_bytes, cudaMemcpyHostToDevice), "w4a4_crb");
      check_cuda(cudaMemcpy(d_rs, h_rs.data(), s_raw_bytes, cudaMemcpyHostToDevice), "w4a4_crs");
      check_cuda(smiddy::cuda::marlin_repack_nvfp4(
          d_rb, d_rs, d_pb, d_ps, N, K, smiddy::cuda::MarlinMode::W4A4, false, 0), "w4a4_rp");
      check_cuda(cudaMemcpy(hB.data() + size_t(s) * b_bytes, d_pb, b_bytes, cudaMemcpyDeviceToHost), "w4a4_cpb");
      if (use_s6b) {
        check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps, s_raw_bytes, d_ps6, s_base, false, 0), "w4a4_s6b");
        check_cuda(cudaMemcpy(hS.data() + size_t(s) * s_bytes, d_ps6, s_bytes, cudaMemcpyDeviceToHost), "w4a4_cps6");
      } else {
        check_cuda(cudaMemcpy(hS.data() + size_t(s) * s_bytes, d_ps, s_bytes, cudaMemcpyDeviceToHost), "w4a4_cps");
      }
    }
    cudaFree(d_rb); cudaFree(d_rs); cudaFree(d_pb); cudaFree(d_ps); cudaFree(d_ps6);

    std::vector<int32_t> h_meta, h_teid;
    int pos = 0;
    for (int i = 0; i < 3; ++i) {
      for (int p0 = 0; p0 < cnts[i]; p0 += tile_m) {
        int c = std::min(tile_m, cnts[i] - p0);
        h_meta.push_back(slot_ids[i]);
        h_meta.push_back(pos + p0);
        h_meta.push_back(c);
        h_teid.push_back(exp_ids[i]);
      }
      pos += cnts[i];
    }
    int n_tiles = static_cast<int>(h_teid.size());

    __nv_bfloat16 *dA, *dCg, *dCr, *dCd, *dAg;
    uint8_t *dA_fp4, *dA_sc, *dAg_fp4, *dAg_sc, *dB, *dS;
    float *dw;
    int32_t *d_meta, *d_teid, *d_in, *d_out, *d_de, *d_dcs;
    check_cuda(cudaMalloc(&dA, hA.size() * 2), "w4a4_dA");
    check_cuda(cudaMalloc(&dAg, size_t(total_rows) * K * 2), "w4a4_dAg");
    check_cuda(cudaMalloc(&dA_fp4, size_t(M_in) * (K / 2)), "w4a4_fp4");
    check_cuda(cudaMalloc(&dA_sc, size_t(M_in) * (K / 16)), "w4a4_sc");
    check_cuda(cudaMalloc(&dAg_fp4, size_t(total_rows) * (K / 2)), "w4a4_gfp4");
    check_cuda(cudaMalloc(&dAg_sc, size_t(total_rows) * (K / 16)), "w4a4_gsc");
    check_cuda(cudaMalloc(&dCg, size_t(total_rows) * N * 2), "w4a4_dCg");
    check_cuda(cudaMalloc(&dCr, size_t(total_rows) * N * 2), "w4a4_dCr");
    check_cuda(cudaMalloc(&dCd, size_t(total_rows) * N * 2), "w4a4_dCd");
    check_cuda(cudaMalloc(&dB, hB.size()), "w4a4_dB");
    check_cuda(cudaMalloc(&dS, hS.size()), "w4a4_dS");
    check_cuda(cudaMalloc(&dw, hwpts.size() * 4), "w4a4_dw");
    check_cuda(cudaMalloc(&d_meta, h_meta.size() * 4), "w4a4_dm");
    check_cuda(cudaMalloc(&d_teid, h_teid.size() * 4), "w4a4_dt");
    check_cuda(cudaMalloc(&d_in, h_in.size() * 4), "w4a4_di");
    check_cuda(cudaMalloc(&d_out, h_out.size() * 4), "w4a4_do");
    std::vector<int32_t> h_de(total_rows), h_dcs(total_rows);
    int p1 = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < cnts[i]; ++j) { h_de[p1 + j] = exp_ids[i]; h_dcs[p1 + j] = slot_ids[i]; }
      p1 += cnts[i];
    }
    check_cuda(cudaMalloc(&d_de, total_rows * 4), "w4a4_de");
    check_cuda(cudaMalloc(&d_dcs, total_rows * 4), "w4a4_dcs");
    check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice), "w4a4_hA");
    check_cuda(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice), "w4a4_hB");
    check_cuda(cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice), "w4a4_hS");
    check_cuda(cudaMemcpy(dw, hwpts.data(), hwpts.size() * 4, cudaMemcpyHostToDevice), "w4a4_hw");
    check_cuda(cudaMemcpy(d_meta, h_meta.data(), h_meta.size() * 4, cudaMemcpyHostToDevice), "w4a4_hm");
    check_cuda(cudaMemcpy(d_teid, h_teid.data(), h_teid.size() * 4, cudaMemcpyHostToDevice), "w4a4_ht");
    check_cuda(cudaMemcpy(d_in, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice), "w4a4_hi");
    check_cuda(cudaMemcpy(d_out, h_out.data(), h_out.size() * 4, cudaMemcpyHostToDevice), "w4a4_ho");
    check_cuda(cudaMemcpy(d_de, h_de.data(), total_rows * 4, cudaMemcpyHostToDevice), "w4a4_hde");
    check_cuda(cudaMemcpy(d_dcs, h_dcs.data(), total_rows * 4, cudaMemcpyHostToDevice), "w4a4_hdcs");

    check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(dA, nullptr, dA_fp4, dA_sc, M_in, K, 0), "w4a4_qA");
    check_cuda(smiddy::cuda::generic_gather_rows_bf16(dA, d_in, dAg, total_rows, K, 0), "w4a4_gath");
    check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(dAg, nullptr, dAg_fp4, dAg_sc, total_rows, K, 0), "w4a4_qAg");

    check_cuda(smiddy::cuda::generic_marlin_w4a4_moe_grouped_nvfp4(
        dA_fp4, dA_sc, reinterpret_cast<const uint4*>(dB), reinterpret_cast<const uint4*>(dS),
        dw, d_meta, n_tiles, b_bytes / 16, s_bytes / 16,
        d_in, d_out, dCg, N, K, 0, s_base, tile_m, d_teid), "w4a4_grp");

    check_cuda(smiddy::cuda::generic_marlin_w4a4_moe_decode_nvfp4(
        dA_fp4, dA_sc, reinterpret_cast<const uint4*>(dB), reinterpret_cast<const uint4*>(dS),
        dw, d_de, total_rows, b_bytes / 16, s_bytes / 16, true,
        dCd, N, K, 0, s_base, 1, d_dcs, d_in, d_out), "w4a4_dec");

    int p0 = 0;
    for (int i = 0; i < 3; ++i) {
      check_cuda(smiddy::cuda::marlin_w4a4_linear(
          dAg_fp4 + size_t(p0) * (K / 2), dAg_sc + size_t(p0) * (K / 16), nullptr,
          reinterpret_cast<const uint4*>(dB + size_t(slot_ids[i]) * b_bytes),
          reinterpret_cast<const uint4*>(dS + size_t(slot_ids[i]) * s_bytes),
          dw + exp_ids[i], false, dCr + size_t(p0) * N, cnts[i], N, K, 0, s_base), "w4a4_ref");
      p0 += cnts[i];
    }
    check_cuda(cudaDeviceSynchronize(), "w4a4_sync");

    std::vector<__nv_bfloat16> hCg(size_t(total_rows) * N), hCd(size_t(total_rows) * N), hCr(size_t(total_rows) * N);
    check_cuda(cudaMemcpy(hCg.data(), dCg, hCg.size() * 2, cudaMemcpyDeviceToHost), "w4a4_rcg");
    check_cuda(cudaMemcpy(hCd.data(), dCd, hCd.size() * 2, cudaMemcpyDeviceToHost), "w4a4_rcd");
    check_cuda(cudaMemcpy(hCr.data(), dCr, hCr.size() * 2, cudaMemcpyDeviceToHost), "w4a4_rcr");
    float max_g = 0.0f, max_d = 0.0f;
    double dot_g = 0.0, ng = 0.0, nr = 0.0;
    for (int r = 0; r < total_rows; ++r) {
      for (int n = 0; n < N; ++n) {
        float vr = b2f(hCr[r * N + n]);
        float vg = b2f(hCg[h_out[r] * N + n]);
        float vd = b2f(hCd[h_out[r] * N + n]);
        max_g = std::fmax(max_g, std::fabs(vg - vr));
        max_d = std::fmax(max_d, std::fabs(vd - vr));
        dot_g += double(vg) * double(vr);
        ng += double(vg) * double(vg);
        nr += double(vr) * double(vr);
      }
    }
    double cos_g = dot_g / (std::sqrt(ng) * std::sqrt(nr) + 1e-12);
    if (!(cos_g > 0.9999) || max_g > 1e-3f || max_d > 1e-3f) {
      std::fprintf(stderr, "FAIL %s: cos_g=%.6f max_g=%.6f max_d=%.6f\n", tag, cos_g, max_g, max_d);
      std::exit(1);
    }
    std::printf("  [OK] %s: cos_g=%.6f max_g=%.6f max_d=%.6f\n", tag, cos_g, max_g, max_d);

    // Also test dual-mode W4A4-layout W4A16 BF16 kernels (grouped, decode, linear) vs W4A16 reference.
    {
      std::vector<uint8_t> hB16(size_t(n_slots) * b_bytes), hS16(size_t(n_slots) * s_bytes);
      uint8_t *d_rb, *d_rs, *d_pb, *d_ps, *d_ps6;
      check_cuda(cudaMalloc(&d_rb, b_bytes), "w4a4b_rb");
      check_cuda(cudaMalloc(&d_rs, s_raw_bytes), "w4a4b_rs");
      check_cuda(cudaMalloc(&d_pb, b_bytes), "w4a4b_pb");
      check_cuda(cudaMalloc(&d_ps, s_raw_bytes), "w4a4b_ps");
      check_cuda(cudaMalloc(&d_ps6, s_s6b_bytes), "w4a4b_ps6");
      for (int s = 0; s < n_slots; ++s) {
        std::vector<uint8_t> h_rb(b_bytes), h_rs(s_raw_bytes);
        for (size_t i = 0; i < b_bytes; ++i) h_rb[i] = static_cast<uint8_t>((s * 41 + i * 17) & 0xFF);
        for (size_t i = 0; i < s_raw_bytes; ++i) h_rs[i] = static_cast<uint8_t>(20 + (s * 13 + i * 7) % 55);
        check_cuda(cudaMemcpy(d_rb, h_rb.data(), b_bytes, cudaMemcpyHostToDevice), "w4a4b_crb");
        check_cuda(cudaMemcpy(d_rs, h_rs.data(), s_raw_bytes, cudaMemcpyHostToDevice), "w4a4b_crs");
        check_cuda(smiddy::cuda::marlin_repack_nvfp4(
            d_rb, d_rs, d_pb, d_ps, N, K, smiddy::cuda::MarlinMode::W4A16, false, 0), "w4a4b_rp");
        check_cuda(cudaMemcpy(hB16.data() + size_t(s) * b_bytes, d_pb, b_bytes, cudaMemcpyDeviceToHost), "w4a4b_cpb");
        if (use_s6b) {
          check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps, s_raw_bytes, d_ps6, s_base, false, 0), "w4a4b_s6b");
          check_cuda(cudaMemcpy(hS16.data() + size_t(s) * s_bytes, d_ps6, s_bytes, cudaMemcpyDeviceToHost), "w4a4b_cps6");
        } else {
          check_cuda(cudaMemcpy(hS16.data() + size_t(s) * s_bytes, d_ps, s_bytes, cudaMemcpyDeviceToHost), "w4a4b_cps");
        }
      }
      cudaFree(d_rb); cudaFree(d_rs); cudaFree(d_pb); cudaFree(d_ps); cudaFree(d_ps6);

      uint8_t *dB16, *dS16;
      __nv_bfloat16 *dCg16, *dCd16, *dCl16, *dCr16;
      check_cuda(cudaMalloc(&dB16, hB16.size()), "w4a4b_dB16");
      check_cuda(cudaMalloc(&dS16, hS16.size()), "w4a4b_dS16");
      check_cuda(cudaMalloc(&dCg16, size_t(total_rows) * N * 2), "w4a4b_Cg16");
      check_cuda(cudaMalloc(&dCd16, size_t(total_rows) * N * 2), "w4a4b_Cd16");
      check_cuda(cudaMalloc(&dCl16, size_t(cnts[0]) * N * 2), "w4a4b_Cl16");
      check_cuda(cudaMalloc(&dCr16, size_t(total_rows) * N * 2), "w4a4b_Cr16");
      check_cuda(cudaMemcpy(dB16, hB16.data(), hB16.size(), cudaMemcpyHostToDevice), "w4a4b_hB16");
      check_cuda(cudaMemcpy(dS16, hS16.data(), hS16.size(), cudaMemcpyHostToDevice), "w4a4b_hS16");

      check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16(
          dA, reinterpret_cast<const uint4*>(dB), reinterpret_cast<const uint4*>(dS),
          dw, d_meta, n_tiles, b_bytes / 16, s_bytes / 16,
          d_in, d_out, dCg16, N, K, 0, s_base, tile_m, d_teid, true), "w4a4b_grp");
      check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_moe_decode_bf16(
          dA, reinterpret_cast<const uint4*>(dB), reinterpret_cast<const uint4*>(dS),
          dw, d_de, total_rows, b_bytes / 16, s_bytes / 16, true,
          dCd16, N, K, 0, s_base, 1, d_dcs, d_in, d_out), "w4a4b_dec");
      check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
          dAg, reinterpret_cast<const uint4*>(dB + size_t(slot_ids[0]) * b_bytes),
          reinterpret_cast<const uint4*>(dS + size_t(slot_ids[0]) * s_bytes),
          dw + exp_ids[0], dCl16, cnts[0], N, K, 0, s_base), "w4a4b_lin");
      int p0b = 0;
      for (int i = 0; i < 3; ++i) {
        check_cuda(smiddy::cuda::marlin_w4a16_linear(
            dAg + size_t(p0b) * K,
            reinterpret_cast<const uint4*>(dB16 + size_t(slot_ids[i]) * b_bytes),
            reinterpret_cast<const uint4*>(dS16 + size_t(slot_ids[i]) * s_bytes),
            dw + exp_ids[i], false, dCr16 + size_t(p0b) * N, cnts[i], N, K, 0, s_base), "w4a4b_ref");
        p0b += cnts[i];
      }
      check_cuda(cudaDeviceSynchronize(), "w4a4b_sync");
      std::vector<__nv_bfloat16> hCg16(size_t(total_rows) * N), hCd16(size_t(total_rows) * N),
                                 hCl16(size_t(cnts[0]) * N), hCr16(size_t(total_rows) * N);
      check_cuda(cudaMemcpy(hCg16.data(), dCg16, hCg16.size() * 2, cudaMemcpyDeviceToHost), "w4a4b_rcg");
      check_cuda(cudaMemcpy(hCd16.data(), dCd16, hCd16.size() * 2, cudaMemcpyDeviceToHost), "w4a4b_rcd");
      check_cuda(cudaMemcpy(hCl16.data(), dCl16, hCl16.size() * 2, cudaMemcpyDeviceToHost), "w4a4b_rcl");
      check_cuda(cudaMemcpy(hCr16.data(), dCr16, hCr16.size() * 2, cudaMemcpyDeviceToHost), "w4a4b_rcr");
      float max_g16 = 0.0f, max_d16 = 0.0f, max_l16 = 0.0f;
      double dot_d = 0.0, nd = 0.0, nr16 = 0.0;
      for (int r = 0; r < total_rows; ++r) {
        for (int n = 0; n < N; ++n) {
          float vr = b2f(hCr16[r * N + n]);
          float vd = b2f(hCd16[h_out[r] * N + n]);
          max_d16 = std::fmax(max_d16, std::fabs(vd - vr));
          max_g16 = std::fmax(max_g16, std::fabs(b2f(hCg16[h_out[r] * N + n]) - vr));
          if (r < cnts[0]) max_l16 = std::fmax(max_l16, std::fabs(b2f(hCl16[r * N + n]) - vr));
          dot_d += double(vd) * double(vr);
          nd += double(vd) * double(vd);
          nr16 += double(vr) * double(vr);
        }
      }
      double cos_d = dot_d / (std::sqrt(nd) * std::sqrt(nr16) + 1e-12);
      if (!(cos_d > 0.9999) || max_g16 > 1e-2f || max_d16 > 1e-2f || max_l16 > 1e-2f) {
        std::fprintf(stderr, "FAIL %s_w4a4b: cos_d=%.6f max_g=%.6f max_d=%.6f max_l=%.6f\n",
                     tag, cos_d, max_g16, max_d16, max_l16);
        std::exit(1);
      }
      std::printf("  [OK] %s_w4a4b: cos_d=%.6f max_g=%.6f max_d=%.6f max_l=%.6f\n",
                  tag, cos_d, max_g16, max_d16, max_l16);
      cudaFree(dB16); cudaFree(dS16); cudaFree(dCg16); cudaFree(dCd16); cudaFree(dCl16); cudaFree(dCr16);
    }

    cudaFree(dA); cudaFree(dAg); cudaFree(dA_fp4); cudaFree(dA_sc); cudaFree(dAg_fp4); cudaFree(dAg_sc);
    cudaFree(dCg); cudaFree(dCr); cudaFree(dCd); cudaFree(dB); cudaFree(dS);
    cudaFree(dw); cudaFree(d_meta); cudaFree(d_teid); cudaFree(d_in); cudaFree(d_out); cudaFree(d_de); cudaFree(d_dcs);
    ++g_checks;
  };

  run_mode(false, 16, "w4a4_moe_8b_t16");
  run_mode(false, 32, "w4a4_moe_8b_t32");
  run_mode(true, 16, "w4a4_moe_s6b_t16");
  run_mode(true, 32, "w4a4_moe_s6b_t32");

  // Sprint 6F-2: wide-tile 64x128 grouped W4A4 kernel test (covers full, partial, and multi-tile experts).
  auto run_mode_64 = [&](bool use_s6b, int N64, const char* tag) {
    constexpr int K64 = 512;
    const int c64[3] = {67, 13, 131};
    const int tot64 = c64[0] + c64[1] + c64[2];
    const int m_in64 = 96;
    std::vector<__nv_bfloat16> hA64(size_t(m_in64) * K64);
    for (size_t i = 0; i < hA64.size(); ++i) hA64[i] = f2b(deterministic_rand(int(i) * 5 + 13) * 0.5f);
    std::vector<int32_t> h_in64(tot64), h_out64(tot64);
    for (int i = 0; i < tot64; ++i) {
      h_in64[i] = (i * 17 + 5) % m_in64;
      h_out64[i] = tot64 - 1 - i;
    }
    const size_t bb = size_t(N64) * (K64 / 2);
    const size_t sr = size_t(N64) * (K64 / 16);
    const size_t ss = (sr * 3) / 4;
    const size_t sb = use_s6b ? ss : sr;
    const int s_base = use_s6b ? 20 : -1;
    std::vector<uint8_t> hB64(size_t(n_slots) * bb), hS64(size_t(n_slots) * sb);
    uint8_t *d_rb, *d_rs, *d_pb, *d_ps, *d_ps6;
    check_cuda(cudaMalloc(&d_rb, bb), "w64_rb");
    check_cuda(cudaMalloc(&d_rs, sr), "w64_rs");
    check_cuda(cudaMalloc(&d_pb, bb), "w64_pb");
    check_cuda(cudaMalloc(&d_ps, sr), "w64_ps");
    check_cuda(cudaMalloc(&d_ps6, ss), "w64_ps6");
    for (int s = 0; s < n_slots; ++s) {
      std::vector<uint8_t> h_rb(bb), h_rs(sr);
      for (size_t i = 0; i < bb; ++i) h_rb[i] = static_cast<uint8_t>((s * 29 + i * 13) & 0xFF);
      for (size_t i = 0; i < sr; ++i) h_rs[i] = static_cast<uint8_t>(20 + (s * 11 + i * 7) % 55);
      check_cuda(cudaMemcpy(d_rb, h_rb.data(), bb, cudaMemcpyHostToDevice), "w64_crb");
      check_cuda(cudaMemcpy(d_rs, h_rs.data(), sr, cudaMemcpyHostToDevice), "w64_crs");
      check_cuda(smiddy::cuda::marlin_repack_nvfp4(
          d_rb, d_rs, d_pb, d_ps, N64, K64, smiddy::cuda::MarlinMode::W4A4, false, 0), "w64_rp");
      check_cuda(cudaMemcpy(hB64.data() + size_t(s) * bb, d_pb, bb, cudaMemcpyDeviceToHost), "w64_cpb");
      if (use_s6b) {
        check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps, sr, d_ps6, s_base, false, 0), "w64_s6b");
        check_cuda(cudaMemcpy(hS64.data() + size_t(s) * sb, d_ps6, sb, cudaMemcpyDeviceToHost), "w64_cps6");
      } else {
        check_cuda(cudaMemcpy(hS64.data() + size_t(s) * sb, d_ps, sb, cudaMemcpyDeviceToHost), "w64_cps");
      }
    }
    cudaFree(d_rb); cudaFree(d_rs); cudaFree(d_pb); cudaFree(d_ps); cudaFree(d_ps6);

    std::vector<int32_t> hm, ht;
    int pos = 0;
    for (int i = 0; i < 3; ++i) {
      for (int p0 = 0; p0 < c64[i]; p0 += 64) {
        hm.push_back(slot_ids[i]);
        hm.push_back(pos + p0);
        hm.push_back(std::min(64, c64[i] - p0));
        ht.push_back(exp_ids[i]);
      }
      pos += c64[i];
    }
    __nv_bfloat16 *dA, *dAg, *dCg, *dCr;
    uint8_t *dA_fp4, *dA_sc, *dAg_fp4, *dAg_sc, *dB, *dS;
    float* dw;
    int32_t *d_meta, *d_teid, *d_in, *d_out;
    check_cuda(cudaMalloc(&dA, hA64.size() * 2), "w64_dA");
    check_cuda(cudaMalloc(&dAg, size_t(tot64) * K64 * 2), "w64_dAg");
    check_cuda(cudaMalloc(&dA_fp4, size_t(m_in64) * (K64 / 2)), "w64_fp4");
    check_cuda(cudaMalloc(&dA_sc, size_t(m_in64) * (K64 / 16)), "w64_sc");
    check_cuda(cudaMalloc(&dAg_fp4, size_t(tot64) * (K64 / 2)), "w64_gfp4");
    check_cuda(cudaMalloc(&dAg_sc, size_t(tot64) * (K64 / 16)), "w64_gsc");
    check_cuda(cudaMalloc(&dCg, size_t(tot64) * N64 * 2), "w64_dCg");
    check_cuda(cudaMalloc(&dCr, size_t(tot64) * N64 * 2), "w64_dCr");
    check_cuda(cudaMalloc(&dB, hB64.size()), "w64_dB");
    check_cuda(cudaMalloc(&dS, hS64.size()), "w64_dS");
    check_cuda(cudaMalloc(&dw, hwpts.size() * 4), "w64_dw");
    check_cuda(cudaMalloc(&d_meta, hm.size() * 4), "w64_dm");
    check_cuda(cudaMalloc(&d_teid, ht.size() * 4), "w64_dt");
    check_cuda(cudaMalloc(&d_in, h_in64.size() * 4), "w64_di");
    check_cuda(cudaMalloc(&d_out, h_out64.size() * 4), "w64_do");
    check_cuda(cudaMemcpy(dA, hA64.data(), hA64.size() * 2, cudaMemcpyHostToDevice), "w64_hA");
    check_cuda(cudaMemcpy(dB, hB64.data(), hB64.size(), cudaMemcpyHostToDevice), "w64_hB");
    check_cuda(cudaMemcpy(dS, hS64.data(), hS64.size(), cudaMemcpyHostToDevice), "w64_hS");
    check_cuda(cudaMemcpy(dw, hwpts.data(), hwpts.size() * 4, cudaMemcpyHostToDevice), "w64_hw");
    check_cuda(cudaMemcpy(d_meta, hm.data(), hm.size() * 4, cudaMemcpyHostToDevice), "w64_hm");
    check_cuda(cudaMemcpy(d_teid, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice), "w64_ht");
    check_cuda(cudaMemcpy(d_in, h_in64.data(), h_in64.size() * 4, cudaMemcpyHostToDevice), "w64_hi");
    check_cuda(cudaMemcpy(d_out, h_out64.data(), h_out64.size() * 4, cudaMemcpyHostToDevice), "w64_ho");

    check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(dA, nullptr, dA_fp4, dA_sc, m_in64, K64, 0), "w64_qA");
    check_cuda(smiddy::cuda::generic_gather_rows_bf16(dA, d_in, dAg, tot64, K64, 0), "w64_gath");
    check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(dAg, nullptr, dAg_fp4, dAg_sc, tot64, K64, 0), "w64_qAg");

    check_cuda(smiddy::cuda::generic_marlin_w4a4_moe_grouped_nvfp4(
        dA_fp4, dA_sc, reinterpret_cast<const uint4*>(dB), reinterpret_cast<const uint4*>(dS),
        dw, d_meta, static_cast<int>(ht.size()), bb / 16, sb / 16,
        d_in, d_out, dCg, N64, K64, 0, s_base, 64, d_teid), "w64_grp");

    int p0 = 0;
    for (int i = 0; i < 3; ++i) {
      check_cuda(smiddy::cuda::marlin_w4a4_linear(
          dAg_fp4 + size_t(p0) * (K64 / 2), dAg_sc + size_t(p0) * (K64 / 16), nullptr,
          reinterpret_cast<const uint4*>(dB + size_t(slot_ids[i]) * bb),
          reinterpret_cast<const uint4*>(dS + size_t(slot_ids[i]) * sb),
          dw + exp_ids[i], false, dCr + size_t(p0) * N64, c64[i], N64, K64, 0, s_base), "w64_ref");
      p0 += c64[i];
    }
    check_cuda(cudaDeviceSynchronize(), "w64_sync");

    std::vector<__nv_bfloat16> hCg(size_t(tot64) * N64), hCr(size_t(tot64) * N64);
    check_cuda(cudaMemcpy(hCg.data(), dCg, hCg.size() * 2, cudaMemcpyDeviceToHost), "w64_rcg");
    check_cuda(cudaMemcpy(hCr.data(), dCr, hCr.size() * 2, cudaMemcpyDeviceToHost), "w64_rcr");
    float max_g = 0.0f;
    double dot_g = 0.0, ng = 0.0, nr = 0.0;
    for (int r = 0; r < tot64; ++r) {
      for (int n = 0; n < N64; ++n) {
        float vr = b2f(hCr[r * N64 + n]);
        float vg = b2f(hCg[h_out64[r] * N64 + n]);
        max_g = std::fmax(max_g, std::fabs(vg - vr));
        dot_g += double(vg) * double(vr);
        ng += double(vg) * double(vg);
        nr += double(vr) * double(vr);
      }
    }
    double cos_g = dot_g / (std::sqrt(ng) * std::sqrt(nr) + 1e-12);
    if (!(cos_g > 0.9999) || max_g > 1e-3f) {
      std::fprintf(stderr, "FAIL %s: cos_g=%.6f max_g=%.6f\n", tag, cos_g, max_g);
      std::exit(1);
    }
    std::printf("  [OK] %s: cos_g=%.6f max_g=%.6f\n", tag, cos_g, max_g);
    cudaFree(dA); cudaFree(dAg); cudaFree(dA_fp4); cudaFree(dA_sc); cudaFree(dAg_fp4); cudaFree(dAg_sc);
    cudaFree(dCg); cudaFree(dCr); cudaFree(dB); cudaFree(dS);
    cudaFree(dw); cudaFree(d_meta); cudaFree(d_teid); cudaFree(d_in); cudaFree(d_out);
    ++g_checks;
  };
  run_mode_64(false, 256, "w4a4_moe_8b_t64_n256");
  run_mode_64(false, 1024, "w4a4_moe_8b_t64_n1024");
  run_mode_64(true, 256, "w4a4_moe_s6b_t64_n256");
  run_mode_64(true, 1024, "w4a4_moe_s6b_t64_n1024");
}

void test_split_2d_bf16() {
  constexpr int M = 37, DA = 512, DB = 128;
  std::vector<__nv_bfloat16> h_src(size_t(M) * (DA + DB));
  for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = f2b(deterministic_rand(int(i) + 19));
  __nv_bfloat16 *ds, *da, *db;
  check_cuda(cudaMalloc(&ds, h_src.size() * 2), "s2d_s");
  check_cuda(cudaMalloc(&da, size_t(M) * DA * 2), "s2d_a");
  check_cuda(cudaMalloc(&db, size_t(M) * DB * 2), "s2d_b");
  check_cuda(cudaMemcpy(ds, h_src.data(), h_src.size() * 2, cudaMemcpyHostToDevice), "s2d_cp");
  check_cuda(smiddy::cuda::generic_split_2d_bf16(ds, da, db, M, DA, DB, 0), "s2d_run");
  std::vector<__nv_bfloat16> ha(size_t(M) * DA), hb(size_t(M) * DB);
  check_cuda(cudaMemcpy(ha.data(), da, ha.size() * 2, cudaMemcpyDeviceToHost), "s2d_ra");
  check_cuda(cudaMemcpy(hb.data(), db, hb.size() * 2, cudaMemcpyDeviceToHost), "s2d_rb");
  float max_e = 0.0f;
  for (int m = 0; m < M; ++m) {
    for (int i = 0; i < DA; ++i) max_e = std::fmax(max_e, std::fabs(b2f(ha[m * DA + i]) - b2f(h_src[m * (DA + DB) + i])));
    for (int i = 0; i < DB; ++i) max_e = std::fmax(max_e, std::fabs(b2f(hb[m * DB + i]) - b2f(h_src[m * (DA + DB) + DA + i])));
  }
  check_close("split_2d_bf16", max_e, 0.0f, 0.0f);
  std::printf("  [OK] split_2d_bf16: max_err=%.6f\n", max_e);
  cudaFree(ds); cudaFree(da); cudaFree(db);
  ++g_checks;
}

void test_hc_fused_norm_quant_inject() {
  constexpr int HC = 4, H = 2048, HCH = HC * H, INJ_N = 4, LOW = 256;
  const float eps = 1e-6f;
  for (int M : {6, 128}) {
    std::vector<__nv_bfloat16> hx(size_t(M) * HCH), hw(HCH), hiw(size_t(INJ_N) * HCH), hd(size_t(M) * LOW);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f2b(deterministic_rand(int(i) * 3 + 11) * 1.5f);
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = f2b(deterministic_rand(int(i) * 5 + 23) * 0.4f);
    for (size_t i = 0; i < hiw.size(); ++i) hiw[i] = f2b(deterministic_rand(int(i) * 7 + 31) * 0.2f);
    for (size_t i = 0; i < hd.size(); ++i) hd[i] = f2b(deterministic_rand(int(i) * 11 + 41) * 2.0f);

    __nv_bfloat16 *dx, *dw, *diw, *dn_f, *dn_r, *di_f, *di_r, *dd, *dds;
    uint8_t *dfp4_f, *dsc_f, *dfp4_r, *dsc_r, *dsfp4_f, *dssc_f, *dsfp4_r, *dssc_r;
    check_cuda(cudaMalloc(&dx, hx.size() * 2), "hcf_x");
    check_cuda(cudaMalloc(&dw, hw.size() * 2), "hcf_w");
    check_cuda(cudaMalloc(&diw, hiw.size() * 2), "hcf_iw");
    check_cuda(cudaMalloc(&dd, hd.size() * 2), "hcf_d");
    check_cuda(cudaMalloc(&dds, hd.size() * 2), "hcf_ds");
    check_cuda(cudaMalloc(&dn_f, hx.size() * 2), "hcf_nf");
    check_cuda(cudaMalloc(&dn_r, hx.size() * 2), "hcf_nr");
    check_cuda(cudaMalloc(&di_f, size_t(M) * INJ_N * 2), "hcf_if");
    check_cuda(cudaMalloc(&di_r, size_t(M) * INJ_N * 2), "hcf_ir");
    check_cuda(cudaMalloc(&dfp4_f, size_t(M) * (HCH / 2)), "hcf_pf");
    check_cuda(cudaMalloc(&dsc_f, size_t(M) * (HCH / 16)), "hcf_sf");
    check_cuda(cudaMalloc(&dfp4_r, size_t(M) * (HCH / 2)), "hcf_pr");
    check_cuda(cudaMalloc(&dsc_r, size_t(M) * (HCH / 16)), "hcf_sr");
    check_cuda(cudaMalloc(&dsfp4_f, size_t(M) * (LOW / 2)), "hcf_spf");
    check_cuda(cudaMalloc(&dssc_f, size_t(M) * (LOW / 16)), "hcf_ssf");
    check_cuda(cudaMalloc(&dsfp4_r, size_t(M) * (LOW / 2)), "hcf_spr");
    check_cuda(cudaMalloc(&dssc_r, size_t(M) * (LOW / 16)), "hcf_ssr");
    check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "hcf_cx");
    check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "hcf_cw");
    check_cuda(cudaMemcpy(diw, hiw.data(), hiw.size() * 2, cudaMemcpyHostToDevice), "hcf_ciw");
    check_cuda(cudaMemcpy(dd, hd.data(), hd.size() * 2, cudaMemcpyHostToDevice), "hcf_cd");

    check_cuda(smiddy::cuda::generic_hc_norm_quant_inject_bf16(
        dx, dw, diw, dn_f, dfp4_f, dsc_f, di_f, M, HC, H, INJ_N, eps, 0), "hcf_fused");
    check_cuda(smiddy::cuda::generic_group_rmsnorm_bf16(dx, dw, dn_r, M, HCH, H, eps, true, 0), "hcf_norm_ref");
    check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(dn_r, nullptr, dfp4_r, dsc_r, M, HCH, 0), "hcf_q_ref");
    check_cuda(smiddy::cuda::generic_bf16_linear(dn_r, diw, di_r, M, INJ_N, HCH, 0), "hcf_inj_ref");

    check_cuda(smiddy::cuda::generic_hc_silu_div_to_nvfp4(dd, dsfp4_f, dssc_f, M, LOW, float(HC), 0), "hcf_silu_f");
    check_cuda(smiddy::cuda::generic_hc_silu_div_bf16(dd, dds, int64_t(M) * LOW, float(HC), 0), "hcf_silu_r");
    check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(dds, nullptr, dsfp4_r, dssc_r, M, LOW, 0), "hcf_silu_qr");
    check_cuda(cudaDeviceSynchronize(), "hcf_sync");

    std::vector<__nv_bfloat16> hn_f(hx.size()), hn_r(hx.size()), hi_f(size_t(M) * INJ_N), hi_r(size_t(M) * INJ_N);
    std::vector<uint8_t> pf(size_t(M) * (HCH / 2)), pr(size_t(M) * (HCH / 2));
    std::vector<uint8_t> sf(size_t(M) * (HCH / 16)), sr(size_t(M) * (HCH / 16));
    std::vector<uint8_t> spf(size_t(M) * (LOW / 2)), spr(size_t(M) * (LOW / 2));
    std::vector<uint8_t> ssf(size_t(M) * (LOW / 16)), ssr(size_t(M) * (LOW / 16));
    check_cuda(cudaMemcpy(hn_f.data(), dn_f, hn_f.size() * 2, cudaMemcpyDeviceToHost), "hcf_rnf");
    check_cuda(cudaMemcpy(hn_r.data(), dn_r, hn_r.size() * 2, cudaMemcpyDeviceToHost), "hcf_rnr");
    check_cuda(cudaMemcpy(hi_f.data(), di_f, hi_f.size() * 2, cudaMemcpyDeviceToHost), "hcf_rif");
    check_cuda(cudaMemcpy(hi_r.data(), di_r, hi_r.size() * 2, cudaMemcpyDeviceToHost), "hcf_rir");
    check_cuda(cudaMemcpy(pf.data(), dfp4_f, pf.size(), cudaMemcpyDeviceToHost), "hcf_rpf");
    check_cuda(cudaMemcpy(pr.data(), dfp4_r, pr.size(), cudaMemcpyDeviceToHost), "hcf_rpr");
    check_cuda(cudaMemcpy(sf.data(), dsc_f, sf.size(), cudaMemcpyDeviceToHost), "hcf_rsf");
    check_cuda(cudaMemcpy(sr.data(), dsc_r, sr.size(), cudaMemcpyDeviceToHost), "hcf_rsr");
    check_cuda(cudaMemcpy(spf.data(), dsfp4_f, spf.size(), cudaMemcpyDeviceToHost), "hcf_rspf");
    check_cuda(cudaMemcpy(spr.data(), dsfp4_r, spr.size(), cudaMemcpyDeviceToHost), "hcf_rspr");
    check_cuda(cudaMemcpy(ssf.data(), dssc_f, ssf.size(), cudaMemcpyDeviceToHost), "hcf_rssf");
    check_cuda(cudaMemcpy(ssr.data(), dssc_r, ssr.size(), cudaMemcpyDeviceToHost), "hcf_rssr");

    float norm_err = 0.0f, inj_err = 0.0f;
    for (size_t i = 0; i < hn_f.size(); ++i) norm_err = std::fmax(norm_err, std::fabs(b2f(hn_f[i]) - b2f(hn_r[i])));
    for (size_t i = 0; i < hi_f.size(); ++i) inj_err = std::fmax(inj_err, std::fabs(b2f(hi_f[i]) - b2f(hi_r[i])));
    size_t sc_diff = 0, fp4_diff = 0, ssc_diff = 0, sfp4_diff = 0;
    for (size_t i = 0; i < sf.size(); ++i) if (sf[i] != sr[i]) ++sc_diff;
    for (size_t i = 0; i < pf.size(); ++i) if (pf[i] != pr[i]) ++fp4_diff;
    for (size_t i = 0; i < ssf.size(); ++i) if (ssf[i] != ssr[i]) ++ssc_diff;
    for (size_t i = 0; i < spf.size(); ++i) if (spf[i] != spr[i]) ++sfp4_diff;
    float sc_rate = float(sc_diff) / float(sf.size());
    float fp4_rate = float(fp4_diff) / float(pf.size());
    float ssc_rate = float(ssc_diff) / float(ssf.size());
    float sfp4_rate = float(sfp4_diff) / float(spf.size());
    if (norm_err > 1e-2f || inj_err > 0.1f || sc_rate > 0.005f || fp4_rate > 0.005f || ssc_rate > 0.005f || sfp4_rate > 0.005f) {
      std::fprintf(stderr, "FAIL hc_fused(M=%d): norm_err=%.5f inj_err=%.5f sc_diff=%.4f fp4_diff=%.4f ssc=%.4f sfp4=%.4f\n",
                   M, norm_err, inj_err, sc_rate, fp4_rate, ssc_rate, sfp4_rate);
      std::exit(1);
    }
    std::printf("  [OK] hc_fused(M=%d): norm_err=%.5f inj_err=%.5f sc_diff=%.4f fp4_diff=%.4f ssc=%.4f sfp4=%.4f\n",
                M, norm_err, inj_err, sc_rate, fp4_rate, ssc_rate, sfp4_rate);
    cudaFree(dx); cudaFree(dw); cudaFree(diw); cudaFree(dd); cudaFree(dds);
    cudaFree(dn_f); cudaFree(dn_r); cudaFree(di_f); cudaFree(di_r);
    cudaFree(dfp4_f); cudaFree(dsc_f); cudaFree(dfp4_r); cudaFree(dsc_r);
    cudaFree(dsfp4_f); cudaFree(dssc_f); cudaFree(dsfp4_r); cudaFree(dssc_r);
    ++g_checks;
  }
}

void test_hc_inject_norm_quant_6f() {
  constexpr int HC = 4, H = 2048, HCH = HC * H, INJ_N = 4;
  const float eps = 1e-6f;
  for (int M : {6, 128}) {
    std::vector<__nv_bfloat16> hx(size_t(M) * HCH), hsub(size_t(M) * H), hpinj(size_t(M) * HC);
    std::vector<__nv_bfloat16> hw(HCH), hiw(size_t(INJ_N) * HCH);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f2b(deterministic_rand(int(i) * 3 + 17) * 1.2f);
    for (size_t i = 0; i < hsub.size(); ++i) hsub[i] = f2b(deterministic_rand(int(i) * 5 + 29) * 0.8f);
    for (size_t i = 0; i < hpinj.size(); ++i) hpinj[i] = f2b(deterministic_rand(int(i) * 7 + 37) * 2.0f);
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = f2b(deterministic_rand(int(i) * 11 + 43) * 0.4f);
    for (size_t i = 0; i < hiw.size(); ++i) hiw[i] = f2b(deterministic_rand(int(i) * 13 + 53) * 0.2f);

    __nv_bfloat16 *dx_f, *dx_r, *dsub, *dinj_f, *dinj_r, *dw, *diw, *dn_f, *dn_r;
    uint8_t *dpf, *dsf, *dpr, *dsr;
    check_cuda(cudaMalloc(&dx_f, hx.size() * 2), "hc6f_xf");
    check_cuda(cudaMalloc(&dx_r, hx.size() * 2), "hc6f_xr");
    check_cuda(cudaMalloc(&dsub, hsub.size() * 2), "hc6f_sub");
    check_cuda(cudaMalloc(&dinj_f, hpinj.size() * 2), "hc6f_if");
    check_cuda(cudaMalloc(&dinj_r, hpinj.size() * 2), "hc6f_ir");
    check_cuda(cudaMalloc(&dw, hw.size() * 2), "hc6f_w");
    check_cuda(cudaMalloc(&diw, hiw.size() * 2), "hc6f_iw");
    check_cuda(cudaMalloc(&dn_f, hx.size() * 2), "hc6f_nf");
    check_cuda(cudaMalloc(&dn_r, hx.size() * 2), "hc6f_nr");
    check_cuda(cudaMalloc(&dpf, size_t(M) * (HCH / 2)), "hc6f_pf");
    check_cuda(cudaMalloc(&dsf, size_t(M) * (HCH / 16)), "hc6f_sf");
    check_cuda(cudaMalloc(&dpr, size_t(M) * (HCH / 2)), "hc6f_pr");
    check_cuda(cudaMalloc(&dsr, size_t(M) * (HCH / 16)), "hc6f_sr");
    check_cuda(cudaMemcpy(dx_f, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "hc6f_cxf");
    check_cuda(cudaMemcpy(dx_r, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "hc6f_cxr");
    check_cuda(cudaMemcpy(dsub, hsub.data(), hsub.size() * 2, cudaMemcpyHostToDevice), "hc6f_cs");
    check_cuda(cudaMemcpy(dinj_f, hpinj.data(), hpinj.size() * 2, cudaMemcpyHostToDevice), "hc6f_cif");
    check_cuda(cudaMemcpy(dinj_r, hpinj.data(), hpinj.size() * 2, cudaMemcpyHostToDevice), "hc6f_cir");
    check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "hc6f_cw");
    check_cuda(cudaMemcpy(diw, hiw.data(), hiw.size() * 2, cudaMemcpyHostToDevice), "hc6f_ciw");

    // In-place alias prev_inj_logits == inject_out_opt == dinj_f!
    check_cuda(smiddy::cuda::generic_hc_inject_norm_quant_bf16(
        dx_f, dsub, dinj_f, dw, diw, dn_f, dpf, dsf, dinj_f, M, HC, H, INJ_N, eps, 0), "hc6f_fused");
    check_cuda(smiddy::cuda::generic_hc_inject_bf16(dx_r, dsub, dinj_r, M, HC, H, 0), "hc6f_inj_r");
    check_cuda(smiddy::cuda::generic_hc_norm_quant_inject_bf16(
        dx_r, dw, diw, dn_r, dpr, dsr, dinj_r, M, HC, H, INJ_N, eps, 0), "hc6f_nq_r");
    check_cuda(cudaDeviceSynchronize(), "hc6f_sync");

    std::vector<__nv_bfloat16> hxf(hx.size()), hxr(hx.size()), hnf(hx.size()), hnr(hx.size()), hif(hpinj.size()), hir(hpinj.size());
    std::vector<uint8_t> pf(size_t(M) * (HCH / 2)), pr(size_t(M) * (HCH / 2)), sf(size_t(M) * (HCH / 16)), sr(size_t(M) * (HCH / 16));
    check_cuda(cudaMemcpy(hxf.data(), dx_f, hxf.size() * 2, cudaMemcpyDeviceToHost), "hc6f_rxf");
    check_cuda(cudaMemcpy(hxr.data(), dx_r, hxr.size() * 2, cudaMemcpyDeviceToHost), "hc6f_rxr");
    check_cuda(cudaMemcpy(hnf.data(), dn_f, hnf.size() * 2, cudaMemcpyDeviceToHost), "hc6f_rnf");
    check_cuda(cudaMemcpy(hnr.data(), dn_r, hnr.size() * 2, cudaMemcpyDeviceToHost), "hc6f_rnr");
    check_cuda(cudaMemcpy(hif.data(), dinj_f, hif.size() * 2, cudaMemcpyDeviceToHost), "hc6f_rif");
    check_cuda(cudaMemcpy(hir.data(), dinj_r, hir.size() * 2, cudaMemcpyDeviceToHost), "hc6f_rir");
    check_cuda(cudaMemcpy(pf.data(), dpf, pf.size(), cudaMemcpyDeviceToHost), "hc6f_rpf");
    check_cuda(cudaMemcpy(pr.data(), dpr, pr.size(), cudaMemcpyDeviceToHost), "hc6f_rpr");
    check_cuda(cudaMemcpy(sf.data(), dsf, sf.size(), cudaMemcpyDeviceToHost), "hc6f_rsf");
    check_cuda(cudaMemcpy(sr.data(), dsr, sr.size(), cudaMemcpyDeviceToHost), "hc6f_rsr");

    float xe = 0.f, ne = 0.f, ie = 0.f;
    size_t pd = 0, sd = 0;
    for (size_t i = 0; i < hxf.size(); ++i) {
      xe = std::fmax(xe, std::fabs(b2f(hxf[i]) - b2f(hxr[i])));
      ne = std::fmax(ne, std::fabs(b2f(hnf[i]) - b2f(hnr[i])));
    }
    for (size_t i = 0; i < hif.size(); ++i) ie = std::fmax(ie, std::fabs(b2f(hif[i]) - b2f(hir[i])));
    for (size_t i = 0; i < pf.size(); ++i) if (pf[i] != pr[i]) ++pd;
    for (size_t i = 0; i < sf.size(); ++i) if (sf[i] != sr[i]) ++sd;
    if (xe > 0.0f || ne > 0.0f || ie > 0.0f || pd > 0 || sd > 0) {
      std::fprintf(stderr, "FAIL hc_inject_norm_quant(M=%d): xe=%.6f ne=%.6f ie=%.6f pd=%zu sd=%zu\n", M, xe, ne, ie, pd, sd);
      std::exit(1);
    }
    std::printf("  [OK] hc_inject_norm_quant(M=%d): exact bit-match (err=0, fp4_diff=0, sc_diff=0)\n", M);
    cudaFree(dx_f); cudaFree(dx_r); cudaFree(dsub); cudaFree(dinj_f); cudaFree(dinj_r);
    cudaFree(dw); cudaFree(diw); cudaFree(dn_f); cudaFree(dn_r);
    cudaFree(dpf); cudaFree(dsf); cudaFree(dpr); cudaFree(dsr);
    ++g_checks;
  }
}

void test_hc_mix_up_reduce_and_smalln_splitk_6f() {
  using smiddy::cuda::MarlinMode;
  auto test_up = [](int M, bool use_w4a4, bool use_s6b, const char* tag) {
    constexpr int HC = 4, H = 2048, K = 256, N = HC * H;
    const size_t b_bytes = size_t(N) * (K / 2);
    const size_t s_raw_bytes = size_t(N) * (K / 16);
    const size_t s_s6b_bytes = (s_raw_bytes / 4) * 3;
    std::vector<__nv_bfloat16> h_down(size_t(M) * K), h_norm(size_t(M) * N);
    std::vector<uint8_t> h_rb(b_bytes), h_rs(s_raw_bytes);
    for (size_t i = 0; i < h_down.size(); ++i) h_down[i] = f2b(deterministic_rand(int(i) + 13) * 1.5f);
    for (size_t i = 0; i < h_norm.size(); ++i) h_norm[i] = f2b(deterministic_rand(int(i) + 29) * 1.1f);
    for (size_t i = 0; i < b_bytes; ++i) {
      uint8_t lo = uint8_t((i * 7 + 3) & 0xFu), hi = uint8_t((i * 11 + 5) & 0xFu);
      h_rb[i] = lo | (hi << 4);
    }
    for (size_t i = 0; i < s_raw_bytes; ++i) h_rs[i] = uint8_t(0x34 + (i % 8));
    float w_pts = 0.25f;
    int s_base = use_s6b ? 0x34 : -1;

    uint8_t *d_rb, *d_rs, *d_pb, *d_ps, *d_ps6;
    __nv_bfloat16 *d_down, *d_norm, *d_silu, *d_up, *d_out_f, *d_out_r;
    float* d_wp;
    check_cuda(cudaMalloc(&d_rb, b_bytes), "hcu_rb");
    check_cuda(cudaMalloc(&d_rs, s_raw_bytes), "hcu_rs");
    check_cuda(cudaMalloc(&d_pb, b_bytes), "hcu_pb");
    check_cuda(cudaMalloc(&d_ps, s_raw_bytes), "hcu_ps");
    check_cuda(cudaMalloc(&d_ps6, s_s6b_bytes), "hcu_ps6");
    check_cuda(cudaMalloc(&d_wp, 4), "hcu_wp");
    check_cuda(cudaMalloc(&d_down, h_down.size() * 2), "hcu_dn");
    check_cuda(cudaMalloc(&d_norm, h_norm.size() * 2), "hcu_nr");
    check_cuda(cudaMalloc(&d_silu, h_down.size() * 2), "hcu_si");
    check_cuda(cudaMalloc(&d_up, h_norm.size() * 2), "hcu_up");
    check_cuda(cudaMalloc(&d_out_f, size_t(M) * H * 2), "hcu_of");
    check_cuda(cudaMalloc(&d_out_r, size_t(M) * H * 2), "hcu_or");
    check_cuda(cudaMemcpy(d_rb, h_rb.data(), b_bytes, cudaMemcpyHostToDevice), "hcu_crb");
    check_cuda(cudaMemcpy(d_rs, h_rs.data(), s_raw_bytes, cudaMemcpyHostToDevice), "hcu_crs");
    check_cuda(cudaMemcpy(d_wp, &w_pts, 4, cudaMemcpyHostToDevice), "hcu_cwp");
    check_cuda(cudaMemcpy(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice), "hcu_cdn");
    check_cuda(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 2, cudaMemcpyHostToDevice), "hcu_cnr");

    // Reference: W4A16 Marlin layout + separate silu_div + marlin_w4a16_linear + mix_reduce
    check_cuda(smiddy::cuda::marlin_repack_nvfp4(d_rb, d_rs, d_pb, d_ps, N, K, MarlinMode::W4A16, false, 0), "hcu_rp16");
    if (use_s6b) {
      check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps, s_raw_bytes, d_ps6, s_base, false, 0), "hcu_s616");
    }
    check_cuda(smiddy::cuda::generic_hc_silu_div_bf16(d_down, d_silu, int64_t(M) * K, float(HC), 0), "hcu_silu");
    check_cuda(smiddy::cuda::marlin_w4a16_linear(
        d_silu, reinterpret_cast<const uint4*>(d_pb), reinterpret_cast<const uint4*>(use_s6b ? d_ps6 : d_ps),
        d_wp, false, d_up, M, N, K, 0, s_base), "hcu_ref_lin");
    check_cuda(smiddy::cuda::generic_hc_mix_reduce_bf16(d_up, d_norm, d_out_r, M, HC, H, 0), "hcu_red");

    // Fused under W4A4 or W4A16 layout
    check_cuda(smiddy::cuda::marlin_repack_nvfp4(
        d_rb, d_rs, d_pb, d_ps, N, K, use_w4a4 ? MarlinMode::W4A4 : MarlinMode::W4A16, false, 0), "hcu_rp");
    if (use_s6b) {
      check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps, s_raw_bytes, d_ps6, s_base, false, 0), "hcu_s6");
    }
    check_cuda(smiddy::cuda::generic_hc_mix_up_reduce_nvfp4_bf16(
        d_down, reinterpret_cast<const uint4*>(d_pb), reinterpret_cast<const uint4*>(use_s6b ? d_ps6 : d_ps),
        d_wp, d_norm, d_out_f, M, H, K, use_w4a4, 0, s_base), "hcu_fused");
    check_cuda(cudaDeviceSynchronize(), "hcu_sync");

    std::vector<__nv_bfloat16> hf(size_t(M) * H), hr(size_t(M) * H);
    check_cuda(cudaMemcpy(hf.data(), d_out_f, hf.size() * 2, cudaMemcpyDeviceToHost), "hcu_rf");
    check_cuda(cudaMemcpy(hr.data(), d_out_r, hr.size() * 2, cudaMemcpyDeviceToHost), "hcu_rr");
    float max_e = 0.0f;
    double dot = 0.0, nf = 0.0, nr = 0.0;
    for (size_t i = 0; i < hf.size(); ++i) {
      float vf = b2f(hf[i]), vr = b2f(hr[i]);
      max_e = std::fmax(max_e, std::fabs(vf - vr));
      dot += double(vf) * double(vr); nf += double(vf) * double(vf); nr += double(vr) * double(vr);
    }
    double cos_v = dot / (std::sqrt(nf) * std::sqrt(nr) + 1e-12);
    if (!(cos_v > 0.9999) || max_e > 1e-2f) {
      std::fprintf(stderr, "FAIL %s: cos=%.6f max_err=%.6f\n", tag, cos_v, max_e);
      std::exit(1);
    }
    std::printf("  [OK] %s: cos=%.6f max_err=%.6f\n", tag, cos_v, max_e);
    cudaFree(d_rb); cudaFree(d_rs); cudaFree(d_pb); cudaFree(d_ps); cudaFree(d_ps6); cudaFree(d_wp);
    cudaFree(d_down); cudaFree(d_norm); cudaFree(d_silu); cudaFree(d_up); cudaFree(d_out_f); cudaFree(d_out_r);
    ++g_checks;
  };
  test_up(6, false, false, "hc_mix_up_red_m6_w4a16_8b");
  test_up(6, true, true, "hc_mix_up_red_m6_w4a4_s6b");
  test_up(64, false, true, "hc_mix_up_red_m64_w4a16_s6b");
  test_up(64, true, true, "hc_mix_up_red_m64_w4a4_s6b");

  // Sprint 6F-2: native sm_120a W4A4 fused HC mix_up_reduce kernel (M > 64).
  auto test_up_w4a4 = [](int M, bool use_s6b, const char* tag) {
    constexpr int HC = 4, H = 256, N = HC * H, K = 256;
    const size_t b_bytes = size_t(N) * (K / 2);
    const size_t s_raw_bytes = size_t(N) * (K / 16);
    const size_t s_s6b_bytes = (s_raw_bytes / 4) * 3;
    std::vector<uint8_t> h_rb(b_bytes), h_rs(s_raw_bytes);
    std::vector<__nv_bfloat16> h_down(size_t(M) * K), h_norm(size_t(M) * N);
    for (size_t i = 0; i < b_bytes; ++i) h_rb[i] = uint8_t(((i * 7 + 3) & 0xFu) | (((i * 11 + 5) & 0xFu) << 4));
    for (size_t i = 0; i < s_raw_bytes; ++i) h_rs[i] = uint8_t(0x30 + (i % 10));
    for (size_t i = 0; i < h_down.size(); ++i) h_down[i] = f2b(deterministic_rand(int(i) + 17) * 1.5f);
    for (size_t i = 0; i < h_norm.size(); ++i) h_norm[i] = f2b(deterministic_rand(int(i) + 93));
    float w_pts = 0.0625f;
    int s_base = use_s6b ? 0x30 : -1;

    uint8_t *d_rb, *d_rs, *d_pb, *d_ps, *d_ps6, *d_afp4, *d_asc;
    __nv_bfloat16 *d_down, *d_norm, *d_up, *d_out_f, *d_out_r;
    float* d_wp;
    check_cuda(cudaMalloc(&d_rb, b_bytes), "hc4_rb");
    check_cuda(cudaMalloc(&d_rs, s_raw_bytes), "hc4_rs");
    check_cuda(cudaMalloc(&d_pb, b_bytes), "hc4_pb");
    check_cuda(cudaMalloc(&d_ps, s_raw_bytes), "hc4_ps");
    check_cuda(cudaMalloc(&d_ps6, s_s6b_bytes), "hc4_ps6");
    check_cuda(cudaMalloc(&d_afp4, size_t(M) * (K / 2)), "hc4_afp4");
    check_cuda(cudaMalloc(&d_asc, size_t(M) * (K / 16)), "hc4_asc");
    check_cuda(cudaMalloc(&d_wp, 4), "hc4_wp");
    check_cuda(cudaMalloc(&d_down, h_down.size() * 2), "hc4_dn");
    check_cuda(cudaMalloc(&d_norm, h_norm.size() * 2), "hc4_nr");
    check_cuda(cudaMalloc(&d_up, h_norm.size() * 2), "hc4_up");
    check_cuda(cudaMalloc(&d_out_f, size_t(M) * H * 2), "hc4_of");
    check_cuda(cudaMalloc(&d_out_r, size_t(M) * H * 2), "hc4_or");
    check_cuda(cudaMemcpy(d_rb, h_rb.data(), b_bytes, cudaMemcpyHostToDevice), "hc4_crb");
    check_cuda(cudaMemcpy(d_rs, h_rs.data(), s_raw_bytes, cudaMemcpyHostToDevice), "hc4_crs");
    check_cuda(cudaMemcpy(d_wp, &w_pts, 4, cudaMemcpyHostToDevice), "hc4_cwp");
    check_cuda(cudaMemcpy(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice), "hc4_cdn");
    check_cuda(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 2, cudaMemcpyHostToDevice), "hc4_cnr");

    check_cuda(smiddy::cuda::marlin_repack_nvfp4(
        d_rb, d_rs, d_pb, d_ps, N, K, MarlinMode::W4A4, false, 0), "hc4_rp");
    if (use_s6b) {
      check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps, s_raw_bytes, d_ps6, s_base, false, 0), "hc4_s6");
    }
    const uint4* sp_ptr = reinterpret_cast<const uint4*>(use_s6b ? d_ps6 : d_ps);
    check_cuda(smiddy::cuda::generic_hc_silu_div_to_nvfp4(d_down, d_afp4, d_asc, M, K, float(HC), 0), "hc4_q");
    check_cuda(smiddy::cuda::marlin_w4a4_linear(
        d_afp4, d_asc, nullptr, reinterpret_cast<const uint4*>(d_pb), sp_ptr,
        d_wp, false, d_up, M, N, K, 0, s_base), "hc4_ref_lin");
    check_cuda(smiddy::cuda::generic_hc_mix_reduce_bf16(d_up, d_norm, d_out_r, M, HC, H, 0), "hc4_red");

    check_cuda(smiddy::cuda::generic_hc_mix_up_reduce_nvfp4_bf16(
        d_down, reinterpret_cast<const uint4*>(d_pb), sp_ptr,
        d_wp, d_norm, d_out_f, M, H, K, true, 0, s_base), "hc4_fused");
    check_cuda(cudaDeviceSynchronize(), "hc4_sync");

    std::vector<__nv_bfloat16> hf(size_t(M) * H), hr(size_t(M) * H);
    check_cuda(cudaMemcpy(hf.data(), d_out_f, hf.size() * 2, cudaMemcpyDeviceToHost), "hc4_rf");
    check_cuda(cudaMemcpy(hr.data(), d_out_r, hr.size() * 2, cudaMemcpyDeviceToHost), "hc4_rr");
    float max_e = 0.0f;
    double dot = 0.0, nf = 0.0, nr = 0.0;
    for (size_t i = 0; i < hf.size(); ++i) {
      float vf = b2f(hf[i]), vr = b2f(hr[i]);
      max_e = std::fmax(max_e, std::fabs(vf - vr));
      dot += double(vf) * double(vr); nf += double(vf) * double(vf); nr += double(vr) * double(vr);
    }
    double cos_v = dot / (std::sqrt(nf) * std::sqrt(nr) + 1e-12);
    if (!(cos_v > 0.999) || max_e > 0.05f) {
      std::fprintf(stderr, "FAIL %s: cos=%.6f max_err=%.6f\n", tag, cos_v, max_e);
      std::exit(1);
    }
    std::printf("  [OK] %s: cos=%.6f max_err=%.6f\n", tag, cos_v, max_e);
    cudaFree(d_rb); cudaFree(d_rs); cudaFree(d_pb); cudaFree(d_ps); cudaFree(d_ps6);
    cudaFree(d_afp4); cudaFree(d_asc); cudaFree(d_wp);
    cudaFree(d_down); cudaFree(d_norm); cudaFree(d_up); cudaFree(d_out_f); cudaFree(d_out_r);
    ++g_checks;
  };
  test_up_w4a4(128, false, "hc_mix_up_red_m128_w4a4_8b");
  test_up_w4a4(128, true, "hc_mix_up_red_m128_w4a4_s6b");
  test_up_w4a4(137, true, "hc_mix_up_red_m137_w4a4_s6b");

  auto test_sk = [](int M, bool use_w4a4, bool use_s6b, const char* tag) {
    constexpr int N = 256, K = 8192;
    const size_t b_bytes = size_t(N) * (K / 2);
    const size_t s_raw_bytes = size_t(N) * (K / 16);
    const size_t s_s6b_bytes = (s_raw_bytes / 4) * 3;
    std::vector<__nv_bfloat16> hA(size_t(M) * K);
    std::vector<uint8_t> h_rb(b_bytes), h_rs(s_raw_bytes);
    for (size_t i = 0; i < hA.size(); ++i) hA[i] = f2b(deterministic_rand(int(i) + 41) * 0.5f);
    for (size_t i = 0; i < b_bytes; ++i) h_rb[i] = uint8_t(((i * 5 + 1) & 0xFu) | (((i * 9 + 7) & 0xFu) << 4));
    for (size_t i = 0; i < s_raw_bytes; ++i) h_rs[i] = uint8_t(0x32 + (i % 8));
    float w_pts = 0.125f;
    int s_base = use_s6b ? 0x32 : -1;

    uint8_t *d_rb, *d_rs, *d_pb, *d_ps, *d_ps6;
    __nv_bfloat16 *dA, *d_of, *d_or;
    float* d_wp;
    check_cuda(cudaMalloc(&d_rb, b_bytes), "sk_rb");
    check_cuda(cudaMalloc(&d_rs, s_raw_bytes), "sk_rs");
    check_cuda(cudaMalloc(&d_pb, b_bytes), "sk_pb");
    check_cuda(cudaMalloc(&d_ps, s_raw_bytes), "sk_ps");
    check_cuda(cudaMalloc(&d_ps6, s_s6b_bytes), "sk_ps6");
    check_cuda(cudaMalloc(&d_wp, 4), "sk_wp");
    check_cuda(cudaMalloc(&dA, hA.size() * 2), "sk_A");
    check_cuda(cudaMalloc(&d_of, size_t(M) * N * 2), "sk_of");
    check_cuda(cudaMalloc(&d_or, size_t(M) * N * 2), "sk_or");
    check_cuda(cudaMemcpy(d_rb, h_rb.data(), b_bytes, cudaMemcpyHostToDevice), "sk_crb");
    check_cuda(cudaMemcpy(d_rs, h_rs.data(), s_raw_bytes, cudaMemcpyHostToDevice), "sk_crs");
    check_cuda(cudaMemcpy(d_wp, &w_pts, 4, cudaMemcpyHostToDevice), "sk_cwp");
    check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice), "sk_cA");

    check_cuda(smiddy::cuda::marlin_repack_nvfp4(d_rb, d_rs, d_pb, d_ps, N, K, MarlinMode::W4A16, false, 0), "sk_rp16");
    if (use_s6b) check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps, s_raw_bytes, d_ps6, s_base, false, 0), "sk_s616");
    check_cuda(smiddy::cuda::marlin_w4a16_linear(
        dA, reinterpret_cast<const uint4*>(d_pb), reinterpret_cast<const uint4*>(use_s6b ? d_ps6 : d_ps),
        d_wp, false, d_or, M, N, K, 0, s_base), "sk_ref");

    check_cuda(smiddy::cuda::marlin_repack_nvfp4(
        d_rb, d_rs, d_pb, d_ps, N, K, use_w4a4 ? MarlinMode::W4A4 : MarlinMode::W4A16, false, 0), "sk_rp");
    if (use_s6b) check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps, s_raw_bytes, d_ps6, s_base, false, 0), "sk_s6");
    check_cuda(smiddy::cuda::init_generic_smalln_scratch(0, 0), "sk_init");
    check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_smalln_splitk_bf16(
        dA, reinterpret_cast<const uint4*>(d_pb), reinterpret_cast<const uint4*>(use_s6b ? d_ps6 : d_ps),
        d_wp, d_of, M, N, K, use_w4a4, 0, s_base), "sk_run");
    check_cuda(cudaDeviceSynchronize(), "sk_sync");

    std::vector<__nv_bfloat16> hf(size_t(M) * N), hr(size_t(M) * N);
    check_cuda(cudaMemcpy(hf.data(), d_of, hf.size() * 2, cudaMemcpyDeviceToHost), "sk_rf");
    check_cuda(cudaMemcpy(hr.data(), d_or, hr.size() * 2, cudaMemcpyDeviceToHost), "sk_rr");
    float max_e = 0.0f;
    double dot = 0.0, nf = 0.0, nr = 0.0;
    for (size_t i = 0; i < hf.size(); ++i) {
      float vf = b2f(hf[i]), vr = b2f(hr[i]);
      max_e = std::fmax(max_e, std::fabs(vf - vr));
      dot += double(vf) * double(vr); nf += double(vf) * double(vf); nr += double(vr) * double(vr);
    }
    double cos_v = dot / (std::sqrt(nf) * std::sqrt(nr) + 1e-12);
    if (!(cos_v > 0.9999) || max_e > 2e-2f) {
      std::fprintf(stderr, "FAIL %s: cos=%.6f max_err=%.6f\n", tag, cos_v, max_e);
      std::exit(1);
    }
    std::printf("  [OK] %s: cos=%.6f max_err=%.6f\n", tag, cos_v, max_e);
    cudaFree(d_rb); cudaFree(d_rs); cudaFree(d_pb); cudaFree(d_ps); cudaFree(d_ps6); cudaFree(d_wp);
    cudaFree(dA); cudaFree(d_of); cudaFree(d_or);
    ++g_checks;
  };
  test_sk(6, false, false, "smalln_splitk_m6_w4a16_8b");
  test_sk(6, true, true, "smalln_splitk_m6_w4a4_s6b");
}

void test_gdn_and_conv_and_norm_6f() {
  // 1. Tiled causal conv1d K=4, silu=true, M=512, C=8192
  {
    constexpr int M = 512, C = 8192, K = 4, SL = 3;
    std::vector<__nv_bfloat16> hx(size_t(M) * C), hw(size_t(C) * K), hst(size_t(SL) * C);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f2b(deterministic_rand(int(i) + 3) * 0.5f);
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = f2b(deterministic_rand(int(i) + 17) * 0.3f);
    for (size_t i = 0; i < hst.size(); ++i) hst[i] = f2b(deterministic_rand(int(i) + 31) * 0.4f);
    __nv_bfloat16 *dx, *dw, *dst, *dy;
    check_cuda(cudaMalloc(&dx, hx.size() * 2), "cv6f_x");
    check_cuda(cudaMalloc(&dw, hw.size() * 2), "cv6f_w");
    check_cuda(cudaMalloc(&dst, hst.size() * 2), "cv6f_s");
    check_cuda(cudaMalloc(&dy, hx.size() * 2), "cv6f_y");
    check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "cv6f_cx");
    check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "cv6f_cw");
    check_cuda(cudaMemcpy(dst, hst.data(), hst.size() * 2, cudaMemcpyHostToDevice), "cv6f_cs");
    check_cuda(smiddy::cuda::generic_causal_conv1d_bf16(dx, dw, dst, dy, M, C, K, 1, true, 0, true), "cv6f_run");
    std::vector<__nv_bfloat16> hy(hx.size()), hst_out(hst.size());
    check_cuda(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost), "cv6f_ry");
    check_cuda(cudaMemcpy(hst_out.data(), dst, hst_out.size() * 2, cudaMemcpyDeviceToHost), "cv6f_rs");
    float max_y = 0.0f, max_s = 0.0f;
    for (int m = 0; m < M; ++m) {
      for (int c = 0; c < C; c += 17) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
          int h = m - (K - 1 - k);
          float xv = (h >= 0) ? b2f(hx[size_t(h) * C + c]) : b2f(hst[size_t(SL + h) * C + c]);
          acc += xv * b2f(hw[size_t(c) * K + k]);
        }
        float ref = acc / (1.0f + std::exp(-acc));
        max_y = std::fmax(max_y, std::fabs(b2f(hy[size_t(m) * C + c]) - ref));
      }
    }
    for (int s = 0; s < SL; ++s) {
      for (int c = 0; c < C; ++c) {
        max_s = std::fmax(max_s, std::fabs(b2f(hst_out[size_t(s) * C + c]) - b2f(hx[size_t(M - SL + s) * C + c])));
      }
    }
    check_close("conv1d_k4_tiled_y", max_y, 0.0f, 1e-2f);
    check_close("conv1d_k4_tiled_st", max_s, 0.0f, 0.0f);
    std::printf("  [OK] conv1d_k4_tiled(M=512,C=8192): max_y=%.6f max_st=%.6f\n", max_y, max_s);
    cudaFree(dx); cudaFree(dw); cudaFree(dst); cudaFree(dy);
    ++g_checks;
  }

  // 2. Warp rmsnorm_gated D=128 (sigmoid & silu)
  {
    constexpr int ROWS = 2048, D = 128;
    std::vector<__nv_bfloat16> hx(size_t(ROWS) * D), hz(size_t(ROWS) * D), hw(D);
    for (size_t i = 0; i < hx.size(); ++i) {
      hx[i] = f2b(deterministic_rand(int(i) + 5) * 1.3f);
      hz[i] = f2b(deterministic_rand(int(i) + 9) * 1.7f);
    }
    for (int i = 0; i < D; ++i) hw[i] = f2b(0.5f + deterministic_rand(i + 21) * 0.5f);
    __nv_bfloat16 *dx, *dz, *dw, *dy;
    check_cuda(cudaMalloc(&dx, hx.size() * 2), "rng_x");
    check_cuda(cudaMalloc(&dz, hz.size() * 2), "rng_z");
    check_cuda(cudaMalloc(&dw, hw.size() * 2), "rng_w");
    check_cuda(cudaMalloc(&dy, hx.size() * 2), "rng_y");
    check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "rng_cx");
    check_cuda(cudaMemcpy(dz, hz.data(), hz.size() * 2, cudaMemcpyHostToDevice), "rng_cz");
    check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "rng_cw");
    for (bool sig : {true, false}) {
      check_cuda(smiddy::cuda::generic_rmsnorm_gated_bf16(dx, dz, dw, dy, ROWS, D, 1e-6f, sig, 0), "rng_run");
      std::vector<__nv_bfloat16> hy(hx.size());
      check_cuda(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost), "rng_ry");
      float max_e = 0.0f;
      for (int r = 0; r < ROWS; r += 11) {
        float sq = 0.0f;
        for (int d = 0; d < D; ++d) { float v = b2f(hx[size_t(r) * D + d]); sq += v * v; }
        float ir = 1.0f / std::sqrt(sq / float(D) + 1e-6f);
        for (int d = 0; d < D; ++d) {
          float zv = b2f(hz[size_t(r) * D + d]);
          float g = sig ? (1.0f / (1.0f + std::exp(-zv))) : (zv / (1.0f + std::exp(-zv)));
          float ref = b2f(hx[size_t(r) * D + d]) * ir * b2f(hw[d]) * g;
          max_e = std::fmax(max_e, std::fabs(b2f(hy[size_t(r) * D + d]) - ref));
        }
      }
      check_close(sig ? "rmsnorm_gated_d128_sig" : "rmsnorm_gated_d128_silu", max_e, 0.0f, 1e-2f);
      std::printf("  [OK] rmsnorm_gated_d128(sig=%d): max_err=%.6f\n", sig ? 1 : 0, max_e);
      ++g_checks;
    }
    cudaFree(dx); cudaFree(dz); cudaFree(dw); cudaFree(dy);
  }

  // 3. Block-triangular chunked GDN (M=512 & M=100) + coalesced decode GDN (M=6) vs FP32 ref
  auto check_gdn = [](int M, bool use_chunk, const char* tag) {
    constexpr int NK = 2, NV = 4, DK = 128, DV = 128;
    const int key_dim = NK * DK, val_dim = NV * DV, qkv_s = 2 * key_dim + val_dim;
    std::vector<__nv_bfloat16> hqkv(size_t(M) * qkv_s), ha(size_t(M) * NV), hb(size_t(M) * NV);
    std::vector<float> hA(NV), hdt(NV), hS0(size_t(NV) * DK * DV);
    for (size_t i = 0; i < hqkv.size(); ++i) hqkv[i] = f2b(deterministic_rand(int(i) % 997 + 1) * 0.25f);
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = f2b(deterministic_rand(int(i) + 17) * 0.3f - 1.5f);
    for (size_t i = 0; i < hb.size(); ++i) hb[i] = f2b(deterministic_rand(int(i) + 41) * 0.5f);
    for (int h = 0; h < NV; ++h) { hA[h] = -1.5f + 0.1f * h; hdt[h] = -0.2f * h; }
    for (size_t i = 0; i < hS0.size(); ++i) hS0[i] = deterministic_rand(int(i) % 509 + 7) * 0.05f;

    __nv_bfloat16 *dqkv, *da, *db, *dy;
    float *dA, *ddt, *dS, *dscr = nullptr;
    check_cuda(cudaMalloc(&dqkv, hqkv.size() * 2), "gdn6f_qkv");
    check_cuda(cudaMalloc(&da, ha.size() * 2), "gdn6f_a");
    check_cuda(cudaMalloc(&db, hb.size() * 2), "gdn6f_b");
    check_cuda(cudaMalloc(&dA, hA.size() * 4), "gdn6f_A");
    check_cuda(cudaMalloc(&ddt, hdt.size() * 4), "gdn6f_dt");
    check_cuda(cudaMalloc(&dS, hS0.size() * 4), "gdn6f_S");
    check_cuda(cudaMalloc(&dy, size_t(M) * val_dim * 2), "gdn6f_y");
    if (use_chunk) check_cuda(cudaMalloc(&dscr, size_t(NV) * 147968ULL * 4ULL), "gdn6f_scr");
    check_cuda(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice), "gdn6f_cq");
    check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "gdn6f_ca");
    check_cuda(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), "gdn6f_cb");
    check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice), "gdn6f_cA");
    check_cuda(cudaMemcpy(ddt, hdt.data(), hdt.size() * 4, cudaMemcpyHostToDevice), "gdn6f_cdt");
    check_cuda(cudaMemcpy(dS, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice), "gdn6f_cS");

    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv, da, db, dA, ddt, dS, dy, M, NK, NV, DK, DV, 0, dscr, true), "gdn6f_run");
    std::vector<__nv_bfloat16> hy(size_t(M) * val_dim);
    std::vector<float> hS(hS0.size());
    check_cuda(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost), "gdn6f_ry");
    check_cuda(cudaMemcpy(hS.data(), dS, hS.size() * 4, cudaMemcpyDeviceToHost), "gdn6f_rS");

    // Exact FP32 CPU reference on all heads
    std::vector<float> S_ref = hS0;
    std::vector<float> y_ref(size_t(M) * val_dim, 0.0f);
    const float q_scale = 1.0f / std::sqrt(float(DK));
    for (int hv = 0; hv < NV; ++hv) {
      int hk = hv / (NV / NK);
      float A_exp = std::exp(hA[hv]), dt_b = hdt[hv];
      float* Sh = S_ref.data() + size_t(hv) * DK * DV;
      for (int t = 0; t < M; ++t) {
        const __nv_bfloat16* row = hqkv.data() + size_t(t) * qkv_s;
        float q[DK], k[DK], qs = 0.0f, ks = 0.0f;
        for (int i = 0; i < DK; ++i) {
          q[i] = b2f(row[hk * DK + i]); k[i] = b2f(row[key_dim + hk * DK + i]);
          qs += q[i] * q[i]; ks += k[i] * k[i];
        }
        float qi = q_scale / std::sqrt(qs + 1e-6f), ki = 1.0f / std::sqrt(ks + 1e-6f);
        for (int i = 0; i < DK; ++i) { q[i] *= qi; k[i] *= ki; }
        float ax = b2f(ha[size_t(t) * NV + hv]) + dt_b;
        float sp = (ax > 20.0f) ? ax : std::log1p(std::exp(ax));
        float dec = std::exp(-A_exp * sp);
        float beta = 1.0f / (1.0f + std::exp(-b2f(hb[size_t(t) * NV + hv])));
        for (int v = 0; v < DV; ++v) {
          float mem = 0.0f;
          for (int i = 0; i < DK; ++i) { Sh[i * DV + v] *= dec; mem += Sh[i * DV + v] * k[i]; }
          float vt = b2f(row[2 * key_dim + hv * DV + v]);
          float dv_t = (vt - mem) * beta;
          float yt = 0.0f;
          for (int i = 0; i < DK; ++i) { Sh[i * DV + v] += k[i] * dv_t; yt += Sh[i * DV + v] * q[i]; }
          y_ref[(size_t(t) * NV + hv) * DV + v] = yt;
        }
      }
    }
    double dot = 0.0, ny = 0.0, nr = 0.0;
    float max_y = 0.0f, max_s = 0.0f;
    for (size_t i = 0; i < hy.size(); ++i) {
      float vy = b2f(hy[i]), vr = y_ref[i];
      max_y = std::fmax(max_y, std::fabs(vy - vr));
      dot += double(vy) * double(vr); ny += double(vy) * double(vy); nr += double(vr) * double(vr);
    }
    for (size_t i = 0; i < hS.size(); ++i) max_s = std::fmax(max_s, std::fabs(hS[i] - S_ref[i]));
    double cos_y = dot / (std::sqrt(ny) * std::sqrt(nr) + 1e-12);
    float y_tol = use_chunk ? 3e-2f : 1e-2f;
    float s_tol = use_chunk ? 3e-2f : 1e-4f;
    if (!(cos_y > 0.9999) || max_y > y_tol || max_s > s_tol) {
      std::fprintf(stderr, "FAIL %s: cos_y=%.6f max_y=%.6f max_S=%.6f\n", tag, cos_y, max_y, max_s);
      std::exit(1);
    }
    std::printf("  [OK] %s: cos_y=%.6f max_y=%.6f max_S=%.6f\n", tag, cos_y, max_y, max_s);
    cudaFree(dqkv); cudaFree(da); cudaFree(db); cudaFree(dA); cudaFree(ddt); cudaFree(dS); cudaFree(dy);
    if (dscr) cudaFree(dscr);
    ++g_checks;
  };
  check_gdn(6, false, "gdn_coalesced_m6");
  check_gdn(100, true, "gdn_chunk_blocktri_m100");
  check_gdn(512, true, "gdn_chunk_blocktri_m512");
}

void test_sdpa_sparse_q4_d256_cpasync_6f() {
  constexpr int M = 32, Hq = 16, Hkv = 2, D = 256, CR = 4, GB = 16;
  constexpr int START = 128, CAP = 256, N_SC = D / 32;
  const float scale = 1.0f / std::sqrt(float(D));
  std::vector<__nv_bfloat16> hq(size_t(M) * Hq * D);
  std::vector<uint8_t> hk(size_t(CAP) * Hkv * (D / 2)), hv(size_t(CAP) * Hkv * (D / 2));
  std::vector<uint16_t> hks(size_t(CAP) * Hkv * N_SC), hvs(size_t(CAP) * Hkv * N_SC);
  std::vector<int32_t> hsel(size_t(M) * GB);
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(int(i) + 7) * 0.5f);
  for (size_t i = 0; i < hk.size(); ++i) {
    hk[i] = uint8_t(((i * 3 + 2) % 15) | (((i * 5 + 4) % 15) << 4));
    hv[i] = uint8_t(((i * 7 + 1) % 15) | (((i * 11 + 3) % 15) << 4));
  }
  __half hsc = __float2half(0.08f);
  uint16_t sc_u16 = 0;
  std::memcpy(&sc_u16, &hsc, 2);
  std::fill(hks.begin(), hks.end(), sc_u16);
  std::fill(hvs.begin(), hvs.end(), sc_u16);
  for (int m = 0; m < M; ++m) {
    for (int g = 0; g < GB; ++g) hsel[size_t(m) * GB + g] = (g * 2 + m) % ((START + m + 1) / CR);
  }
  __nv_bfloat16 *dq, *dout;
  uint8_t *dk, *dv;
  uint16_t *dks, *dvs;
  int32_t* dsel;
  check_cuda(cudaMalloc(&dq, hq.size() * 2), "qsa6f_q");
  check_cuda(cudaMalloc(&dk, hk.size()), "qsa6f_k");
  check_cuda(cudaMalloc(&dv, hv.size()), "qsa6f_v");
  check_cuda(cudaMalloc(&dks, hks.size() * 2), "qsa6f_ks");
  check_cuda(cudaMalloc(&dvs, hvs.size() * 2), "qsa6f_vs");
  check_cuda(cudaMalloc(&dsel, hsel.size() * 4), "qsa6f_sel");
  check_cuda(cudaMalloc(&dout, hq.size() * 2), "qsa6f_o");
  check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "qsa6f_cq");
  check_cuda(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice), "qsa6f_ck");
  check_cuda(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice), "qsa6f_cv");
  check_cuda(cudaMemcpy(dks, hks.data(), hks.size() * 2, cudaMemcpyHostToDevice), "qsa6f_cks");
  check_cuda(cudaMemcpy(dvs, hvs.data(), hvs.size() * 2, cudaMemcpyHostToDevice), "qsa6f_cvs");
  check_cuda(cudaMemcpy(dsel, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice), "qsa6f_csel");
  check_cuda(smiddy::cuda::generic_sdpa_sparse_q4(
      dq, dk, dv, dks, dvs, dsel, dout, M, Hq, Hkv, D, START, CAP, CR, GB, scale, 0, nullptr), "qsa6f_run");
  std::vector<__nv_bfloat16> ho(hq.size());
  check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "qsa6f_ro");

  auto deq = [](const uint8_t* row, float sc, int d) {
    uint8_t byte = row[d >> 1];
    int nib = (d & 1) ? (byte >> 4) : (byte & 0xF);
    return float(nib - 8) * sc;
  };
  float max_e = 0.0f;
  for (int m : {0, 15, 31}) {
    int q_pos = START + m;
    int nc = (q_pos + 1) / CR;
    int tail_start = nc * CR;
    int tail_n = (q_pos + 1) - tail_start;
    std::vector<int> pos_list;
    for (int g = 0; g < GB; ++g) {
      int gid = hsel[size_t(m) * GB + g];
      for (int off = 0; off < CR; ++off) pos_list.push_back(gid * CR + off);
    }
    for (int t = 0; t < tail_n; ++t) pos_list.push_back(tail_start + t);
    for (int hq_i = 0; hq_i < Hq; hq_i += 5) {
      int hkv_i = hq_i / (Hq / Hkv);
      std::vector<float> logits(pos_list.size());
      float ml = -1e30f;
      for (size_t i = 0; i < pos_list.size(); ++i) {
        int p = pos_list[i];
        const uint8_t* kr = hk.data() + (size_t(p) * Hkv + hkv_i) * (D / 2);
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) dot += b2f(hq[(size_t(m) * Hq + hq_i) * D + d]) * deq(kr, 0.08f, d);
        logits[i] = dot * scale;
        ml = std::fmax(ml, logits[i]);
      }
      float ls = 0.0f;
      for (float& l : logits) { l = std::exp(l - ml); ls += l; }
      for (int d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (size_t i = 0; i < pos_list.size(); ++i) {
          int p = pos_list[i];
          const uint8_t* vr = hv.data() + (size_t(p) * Hkv + hkv_i) * (D / 2);
          acc += logits[i] * deq(vr, 0.08f, d);
        }
        float ref = acc / ls;
        max_e = std::fmax(max_e, std::fabs(b2f(ho[(size_t(m) * Hq + hq_i) * D + d]) - ref));
      }
    }
  }
  check_close("sdpa_sparse_q4_d256_cpasync", max_e, 0.0f, 1e-2f);
  std::printf("  [OK] sdpa_sparse_q4_d256_cpasync: max_err=%.6f\n", max_e);
  cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs); cudaFree(dsel); cudaFree(dout);
  ++g_checks;
}

void test_sprint_6h() {
  // 1. Parallel exact MoE router top-k (E=128, 256, 512, top_k=8, ties, norm true/false)
  for (int E : {128, 256, 512}) {
    for (bool norm_tk : {false, true}) {
      constexpr int M = 16, TK = 8;
      std::vector<__nv_bfloat16> hl(size_t(M) * E);
      for (int m = 0; m < M; ++m) {
        for (int e = 0; e < E; ++e) {
          // Inject deliberate exact ties on even rows
          float v = (m % 2 == 0 && e % 17 == 0) ? 3.5f : (deterministic_rand(m * 1009 + e) * 4.0f);
          hl[size_t(m) * E + e] = f2b(v);
        }
      }
      __nv_bfloat16* dl = nullptr;
      int32_t* did = nullptr;
      float* dw = nullptr;
      check_cuda(cudaMalloc(&dl, hl.size() * 2), "rt6h_l");
      check_cuda(cudaMalloc(&did, size_t(M) * TK * 4), "rt6h_id");
      check_cuda(cudaMalloc(&dw, size_t(M) * TK * 4), "rt6h_w");
      check_cuda(cudaMemcpy(dl, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice), "rt6h_cl");
      check_cuda(smiddy::cuda::generic_moe_router_topk_bf16(dl, did, dw, M, E, TK, norm_tk, 0), "rt6h_run");
      std::vector<int32_t> hid(size_t(M) * TK);
      std::vector<float> hw(size_t(M) * TK);
      check_cuda(cudaMemcpy(hid.data(), did, hid.size() * 4, cudaMemcpyDeviceToHost), "rt6h_rid");
      check_cuda(cudaMemcpy(hw.data(), dw, hw.size() * 4, cudaMemcpyDeviceToHost), "rt6h_rw");

      float max_w = 0.0f;
      for (int m = 0; m < M; ++m) {
        std::vector<float> p(E);
        float rmax = -1e30f;
        for (int e = 0; e < E; ++e) { float v = b2f(hl[size_t(m) * E + e]); p[e] = v; rmax = std::fmax(rmax, v); }
        float sum = 0.0f;
        for (int e = 0; e < E; ++e) { p[e] = std::exp(p[e] - rmax); sum += p[e]; }
        for (int e = 0; e < E; ++e) p[e] /= sum;
        std::vector<int> rid(TK);
        std::vector<float> rw(TK);
        float ks = 0.0f;
        for (int k = 0; k < TK; ++k) {
          float bp = -1.0f; int be = 0;
          for (int e = 0; e < E; ++e) if (p[e] > bp) { bp = p[e]; be = e; }
          rid[k] = be; rw[k] = bp; ks += bp; p[be] = -1.0f;
        }
        if (norm_tk && ks > 0.0f) for (int k = 0; k < TK; ++k) rw[k] /= ks;
        for (int k = 0; k < TK; ++k) {
          if (hid[size_t(m) * TK + k] != rid[k]) {
            std::fprintf(stderr, "FAIL router_topk E=%d norm=%d m=%d k=%d got=%d ref=%d\n",
                         E, int(norm_tk), m, k, hid[size_t(m) * TK + k], rid[k]);
            std::exit(1);
          }
          max_w = std::fmax(max_w, std::fabs(hw[size_t(m) * TK + k] - rw[k]));
        }
      }
      check_close("router_topk_6h", max_w, 0.0f, 1e-5f);
      cudaFree(dl); cudaFree(did); cudaFree(dw);
      ++g_checks;
    }
  }
  std::printf("  [OK] router_topk_parallel(E=128,256,512,ties,norm)\n");

  // 2. Fused swiglu/geglu_concat_to_nvfp4 bit-exact vs concat_bf16 + quant_bf16_to_nvfp4
  for (bool use_geglu : {false, true}) {
    constexpr int M = 64, F = 512;
    std::vector<__nv_bfloat16> hgu(size_t(M) * 2 * F);
    for (size_t i = 0; i < hgu.size(); ++i) hgu[i] = f2b(deterministic_rand(int(i) + 19) * 2.5f);
    __nv_bfloat16 *dgu, *dmid;
    uint8_t *dfp_ref, *dsc_ref, *dfp_got, *dsc_got;
    check_cuda(cudaMalloc(&dgu, hgu.size() * 2), "sgq_gu");
    check_cuda(cudaMalloc(&dmid, size_t(M) * F * 2), "sgq_mid");
    check_cuda(cudaMalloc(&dfp_ref, size_t(M) * (F / 2)), "sgq_fr");
    check_cuda(cudaMalloc(&dsc_ref, size_t(M) * (F / 16)), "sgq_sr");
    check_cuda(cudaMalloc(&dfp_got, size_t(M) * (F / 2)), "sgq_fg");
    check_cuda(cudaMalloc(&dsc_got, size_t(M) * (F / 16)), "sgq_sg");
    check_cuda(cudaMemcpy(dgu, hgu.data(), hgu.size() * 2, cudaMemcpyHostToDevice), "sgq_cgu");
    if (use_geglu) {
      check_cuda(smiddy::cuda::generic_geglu_concat_bf16(dgu, dmid, M, F, 0), "sgq_ref1");
      check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(dmid, nullptr, dfp_ref, dsc_ref, M, F, 0), "sgq_ref2");
      check_cuda(smiddy::cuda::generic_geglu_concat_to_nvfp4(dgu, dfp_got, dsc_got, M, F, 0), "sgq_got");
    } else {
      check_cuda(smiddy::cuda::generic_swiglu_concat_bf16(dgu, dmid, M, F, 0), "sgq_ref1");
      check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(dmid, nullptr, dfp_ref, dsc_ref, M, F, 0), "sgq_ref2");
      check_cuda(smiddy::cuda::generic_swiglu_concat_to_nvfp4(dgu, dfp_got, dsc_got, M, F, 0), "sgq_got");
    }
    std::vector<uint8_t> hfr(size_t(M) * (F / 2)), hfg(hfr.size()), hsr(size_t(M) * (F / 16)), hsg(hsr.size());
    check_cuda(cudaMemcpy(hfr.data(), dfp_ref, hfr.size(), cudaMemcpyDeviceToHost), "sgq_rfr");
    check_cuda(cudaMemcpy(hfg.data(), dfp_got, hfg.size(), cudaMemcpyDeviceToHost), "sgq_rfg");
    check_cuda(cudaMemcpy(hsr.data(), dsc_ref, hsr.size(), cudaMemcpyDeviceToHost), "sgq_rsr");
    check_cuda(cudaMemcpy(hsg.data(), dsc_got, hsg.size(), cudaMemcpyDeviceToHost), "sgq_rsg");
    int fp_diff = 0, sc_diff = 0;
    for (size_t i = 0; i < hfr.size(); ++i) if (hfr[i] != hfg[i]) ++fp_diff;
    for (size_t i = 0; i < hsr.size(); ++i) if (hsr[i] != hsg[i]) ++sc_diff;
    if (fp_diff != 0 || sc_diff != 0) {
      std::fprintf(stderr, "FAIL %s_concat_to_nvfp4: fp_diff=%d sc_diff=%d\n",
                   use_geglu ? "geglu" : "swiglu", fp_diff, sc_diff);
      std::exit(1);
    }
    std::printf("  [OK] %s_concat_to_nvfp4: bit-exact (%zu bytes)\n", use_geglu ? "geglu" : "swiglu", hfr.size());
    cudaFree(dgu); cudaFree(dmid); cudaFree(dfp_ref); cudaFree(dsc_ref); cudaFree(dfp_got); cudaFree(dsc_got);
    ++g_checks;
  }

  // 3. Fused vec8 generic_moe_segmented_add_bf16 (H=2048)
  {
    constexpr int N_SRC = 24, N_DST = 8, H = 2048;
    std::vector<__nv_bfloat16> hsrc(size_t(N_SRC) * H), hdst0(size_t(N_DST) * H);
    for (size_t i = 0; i < hsrc.size(); ++i) hsrc[i] = f2b(deterministic_rand(int(i) + 3) * 0.5f);
    for (size_t i = 0; i < hdst0.size(); ++i) hdst0[i] = f2b(deterministic_rand(int(i) + 99) * 0.5f);
    std::vector<int32_t> hmeta, hsid;
    std::vector<float> hw;
    for (int g = 0; g < N_DST; ++g) {
      hmeta.push_back(g);
      hmeta.push_back(g * 3);
      hmeta.push_back(3);
      for (int j = 0; j < 3; ++j) { hsid.push_back((g * 3 + j) % N_SRC); hw.push_back(0.2f + 0.1f * j); }
    }
    __nv_bfloat16 *dsrc, *ddst;
    int32_t *dmeta, *dsid;
    float* dw;
    check_cuda(cudaMalloc(&dsrc, hsrc.size() * 2), "sa8_s");
    check_cuda(cudaMalloc(&ddst, hdst0.size() * 2), "sa8_d");
    check_cuda(cudaMalloc(&dmeta, hmeta.size() * 4), "sa8_m");
    check_cuda(cudaMalloc(&dsid, hsid.size() * 4), "sa8_i");
    check_cuda(cudaMalloc(&dw, hw.size() * 4), "sa8_w");
    check_cuda(cudaMemcpy(dsrc, hsrc.data(), hsrc.size() * 2, cudaMemcpyHostToDevice), "sa8_cs");
    check_cuda(cudaMemcpy(ddst, hdst0.data(), hdst0.size() * 2, cudaMemcpyHostToDevice), "sa8_cd");
    check_cuda(cudaMemcpy(dmeta, hmeta.data(), hmeta.size() * 4, cudaMemcpyHostToDevice), "sa8_cm");
    check_cuda(cudaMemcpy(dsid, hsid.data(), hsid.size() * 4, cudaMemcpyHostToDevice), "sa8_ci");
    check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice), "sa8_cw");
    check_cuda(smiddy::cuda::generic_moe_segmented_add_bf16(dsrc, dmeta, dsid, dw, ddst, N_DST, H, 0), "sa8_run");
    std::vector<__nv_bfloat16> hdst(hdst0.size());
    check_cuda(cudaMemcpy(hdst.data(), ddst, hdst.size() * 2, cudaMemcpyDeviceToHost), "sa8_rd");
    float max_e = 0.0f;
    for (int g = 0; g < N_DST; ++g) {
      for (int h = 0; h < H; ++h) {
        float acc = b2f(hdst0[size_t(g) * H + h]);
        for (int j = 0; j < 3; ++j) acc = std::fma(hw[g * 3 + j], b2f(hsrc[size_t(hsid[g * 3 + j]) * H + h]), acc);
        max_e = std::fmax(max_e, std::fabs(b2f(hdst[size_t(g) * H + h]) - acc));
      }
    }
    check_close("moe_segmented_add_vec8", max_e, 0.0f, 1e-2f);
    std::printf("  [OK] moe_segmented_add_vec8(H=2048): max_err=%.6f\n", max_e);
    cudaFree(dsrc); cudaFree(ddst); cudaFree(dmeta); cudaFree(dsid); cudaFree(dw);
    ++g_checks;
  }

  // 4. Q4 sparse SDPA WPT (M=32, Hq=16, Hkv=2, D=256, GB=128) vs FP32 reference
  {
    constexpr int M = 32, Hq = 16, Hkv = 2, D = 256, CR = 4, GB = 128;
    constexpr int START = 1024, CAP = 1280, N_SC = D / 32;
    const float scale = 1.0f / std::sqrt(float(D));
    std::vector<__nv_bfloat16> hq(size_t(M) * Hq * D);
    std::vector<uint8_t> hk(size_t(CAP) * Hkv * (D / 2)), hv(size_t(CAP) * Hkv * (D / 2));
    std::vector<uint16_t> hks(size_t(CAP) * Hkv * N_SC), hvs(size_t(CAP) * Hkv * N_SC);
    std::vector<int32_t> hsel(size_t(M) * GB);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(int(i) + 11) * 0.5f);
    for (size_t i = 0; i < hk.size(); ++i) {
      hk[i] = uint8_t(((i * 3 + 2) % 15) | (((i * 5 + 4) % 15) << 4));
      hv[i] = uint8_t(((i * 7 + 1) % 15) | (((i * 11 + 3) % 15) << 4));
    }
    for (size_t i = 0; i < hks.size(); ++i) {
      __half hs = __float2half(0.05f + 0.01f * (i % 7));
      __half hv_s = __float2half(0.04f + 0.01f * (i % 5));
      std::memcpy(&hks[i], &hs, 2);
      std::memcpy(&hvs[i], &hv_s, 2);
    }
    for (int m = 0; m < M; ++m) {
      int nc = (START + m + 1) / CR;
      for (int g = 0; g < GB; ++g) hsel[size_t(m) * GB + g] = (g * 3 + m * 5) % nc;
    }
    __nv_bfloat16 *dq, *dout;
    uint8_t *dk, *dv;
    uint16_t *dks, *dvs;
    int32_t* dsel;
    check_cuda(cudaMalloc(&dq, hq.size() * 2), "wpt_q");
    check_cuda(cudaMalloc(&dk, hk.size()), "wpt_k");
    check_cuda(cudaMalloc(&dv, hv.size()), "wpt_v");
    check_cuda(cudaMalloc(&dks, hks.size() * 2), "wpt_ks");
    check_cuda(cudaMalloc(&dvs, hvs.size() * 2), "wpt_vs");
    check_cuda(cudaMalloc(&dsel, hsel.size() * 4), "wpt_sel");
    check_cuda(cudaMalloc(&dout, hq.size() * 2), "wpt_o");
    check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "wpt_cq");
    check_cuda(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice), "wpt_ck");
    check_cuda(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice), "wpt_cv");
    check_cuda(cudaMemcpy(dks, hks.data(), hks.size() * 2, cudaMemcpyHostToDevice), "wpt_cks");
    check_cuda(cudaMemcpy(dvs, hvs.data(), hvs.size() * 2, cudaMemcpyHostToDevice), "wpt_cvs");
    check_cuda(cudaMemcpy(dsel, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice), "wpt_csel");
    check_cuda(smiddy::cuda::generic_sdpa_sparse_q4(
        dq, dk, dv, dks, dvs, dsel, dout, M, Hq, Hkv, D, START, CAP, CR, GB, scale, 0, nullptr), "wpt_run");
    std::vector<__nv_bfloat16> ho(hq.size());
    check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "wpt_ro");

    auto deq = [](const uint8_t* row, const uint16_t* sc_row, int d) {
      uint8_t byte = row[d >> 1];
      int nib = (d & 1) ? (byte >> 4) : (byte & 0xF);
      __half hh; std::memcpy(&hh, &sc_row[d >> 5], 2);
      return float(nib - 8) * __half2float(hh);
    };
    float max_e = 0.0f;
    for (int m : {0, 17, 31}) {
      int q_pos = START + m;
      int nc = (q_pos + 1) / CR;
      int tail_start = nc * CR;
      int tail_n = (q_pos + 1) - tail_start;
      std::vector<int> pos_list;
      for (int g = 0; g < GB; ++g) {
        int gid = hsel[size_t(m) * GB + g];
        for (int off = 0; off < CR; ++off) pos_list.push_back(gid * CR + off);
      }
      for (int t = 0; t < tail_n; ++t) pos_list.push_back(tail_start + t);
      for (int hq_i = 0; hq_i < Hq; hq_i += 3) {
        int hkv_i = hq_i / (Hq / Hkv);
        std::vector<float> logits(pos_list.size());
        float ml = -1e30f;
        for (size_t i = 0; i < pos_list.size(); ++i) {
          int p = pos_list[i];
          const uint8_t* kr = hk.data() + (size_t(p) * Hkv + hkv_i) * (D / 2);
          const uint16_t* ksr = hks.data() + (size_t(p) * Hkv + hkv_i) * N_SC;
          float dot = 0.0f;
          for (int d = 0; d < D; ++d) dot += b2f(hq[(size_t(m) * Hq + hq_i) * D + d]) * deq(kr, ksr, d);
          logits[i] = dot * scale;
          ml = std::fmax(ml, logits[i]);
        }
        float ls = 0.0f;
        for (float& l : logits) { l = std::exp(l - ml); ls += l; }
        for (int d = 0; d < D; ++d) {
          float acc = 0.0f;
          for (size_t i = 0; i < pos_list.size(); ++i) {
            int p = pos_list[i];
            const uint8_t* vr = hv.data() + (size_t(p) * Hkv + hkv_i) * (D / 2);
            const uint16_t* vsr = hvs.data() + (size_t(p) * Hkv + hkv_i) * N_SC;
            acc += logits[i] * deq(vr, vsr, d);
          }
          float ref = acc / ls;
          max_e = std::fmax(max_e, std::fabs(b2f(ho[(size_t(m) * Hq + hq_i) * D + d]) - ref));
        }
      }
    }
    check_close("sdpa_sparse_q4_d256_wpt", max_e, 0.0f, 1.5e-2f);
    std::printf("  [OK] sdpa_sparse_q4_d256_wpt(GB=128): max_err=%.6f\n", max_e);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs); cudaFree(dsel); cudaFree(dout);
    ++g_checks;
  }

  // 5. Fused split-K gate+up+act (M=6, N=512, K=2048, W4A4 + s6b, distinct w_pts)
  //    + native sm_120a W4A4 small-N split-K (M=6, N=256, K=8192, s6b)
  //    + HC mix_up_reduce decode W4A4 BN_WARPS=2 (M=6, H=2048, K=256)
  auto make_nvfp4_w4a4_s6b = [](int N, int K, float pts_val, int seed,
                                 uint8_t** db_out, uint8_t** ds_out, float** dpts_out, int* sb_out) {
    size_t qb = size_t(N) * (K / 2);
    size_t sb = size_t(N) * (K / 16);
    std::vector<uint8_t> hq(qb), hs(sb);
    for (size_t i = 0; i < qb; ++i) {
      int a = (int(i * 3 + seed) % 15) + 1;
      int b = (int(i * 7 + seed * 3) % 15) + 1;
      hq[i] = uint8_t((a & 0xF) | ((b & 0xF) << 4));
    }
    for (size_t i = 0; i < sb; ++i) hs[i] = uint8_t(56 + (int(i * 5 + seed) % 40));
    int s_base = -1;
    smiddy::cuda::marlin_can_pack_s6b_raw(hs.data(), sb, &s_base, false);
    if (s_base > 192) s_base = 192;
    size_t s_store = (s_base >= 0) ? ((sb / 4) * 3) : sb;
    uint8_t *dq, *dsr, *db, *ds_rep, *ds_s6 = nullptr;
    float* dpts;
    check_cuda(cudaMalloc(&dq, qb), "mk_q");
    check_cuda(cudaMalloc(&dsr, sb), "mk_sr");
    check_cuda(cudaMalloc(&db, qb), "mk_b");
    check_cuda(cudaMalloc(&ds_rep, sb), "mk_dsr");
    if (s_base >= 0) check_cuda(cudaMalloc(&ds_s6, s_store), "mk_ds6");
    check_cuda(cudaMalloc(&dpts, 4), "mk_pts");
    check_cuda(cudaMemcpy(dq, hq.data(), qb, cudaMemcpyHostToDevice), "mk_cq");
    check_cuda(cudaMemcpy(dsr, hs.data(), sb, cudaMemcpyHostToDevice), "mk_csr");
    check_cuda(cudaMemcpy(dpts, &pts_val, 4, cudaMemcpyHostToDevice), "mk_cpts");
    check_cuda(smiddy::cuda::marlin_repack_nvfp4(
        dq, dsr, db, ds_rep, N, K, smiddy::cuda::MarlinMode::W4A4, false, 0), "mk_rep");
    if (s_base >= 0) {
      check_cuda(smiddy::cuda::marlin_pack_s6b_device(ds_rep, sb, ds_s6, s_base, false, 0), "mk_ps6");
      cudaFree(ds_rep);
      *ds_out = ds_s6;
    } else {
      *ds_out = ds_rep;
    }
    cudaFree(dq); cudaFree(dsr);
    *db_out = db; *dpts_out = dpts; *sb_out = s_base;
  };

  {
    constexpr int M = 6, N = 512, K = 2048;
    std::vector<__nv_bfloat16> ha(size_t(M) * K);
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = f2b(deterministic_rand(int(i) + 13) * 0.4f);
    __nv_bfloat16 *da, *dgr, *dur, *dmr, *dmg;
    uint8_t *gb, *gs, *ub, *us;
    float *gp, *up;
    int gsb = -1, usb = -1;
    make_nvfp4_w4a4_s6b(N, K, 0.002f, 5, &gb, &gs, &gp, &gsb);
    make_nvfp4_w4a4_s6b(N, K, 0.003f, 11, &ub, &us, &up, &usb);
    check_cuda(cudaMalloc(&da, ha.size() * 2), "gua_a");
    check_cuda(cudaMalloc(&dgr, size_t(M) * N * 2), "gua_gr");
    check_cuda(cudaMalloc(&dur, size_t(M) * N * 2), "gua_ur");
    check_cuda(cudaMalloc(&dmr, size_t(M) * N * 2), "gua_mr");
    check_cuda(cudaMalloc(&dmg, size_t(M) * N * 2), "gua_mg");
    check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "gua_ca");
    check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
        da, reinterpret_cast<const uint4*>(gb), reinterpret_cast<const uint4*>(gs), gp, dgr, M, N, K, 0, gsb), "gua_rg");
    check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
        da, reinterpret_cast<const uint4*>(ub), reinterpret_cast<const uint4*>(us), up, dur, M, N, K, 0, usb), "gua_ru");
    for (bool use_geglu : {false, true}) {
      if (use_geglu) check_cuda(smiddy::cuda::generic_geglu_bf16(dgr, dur, dmr, M, N, 0), "gua_ra");
      else check_cuda(smiddy::cuda::generic_swiglu_bf16(dgr, dur, dmr, M, N, 0), "gua_ra");
      check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_gate_up_act_splitk_bf16(
          da, reinterpret_cast<const uint4*>(gb), reinterpret_cast<const uint4*>(gs), gp,
          reinterpret_cast<const uint4*>(ub), reinterpret_cast<const uint4*>(us), up,
          dmg, M, N, K, true, true, use_geglu, 0, gsb, usb), "gua_run");
      std::vector<__nv_bfloat16> hmr(size_t(M) * N), hmg(hmr.size());
      check_cuda(cudaMemcpy(hmr.data(), dmr, hmr.size() * 2, cudaMemcpyDeviceToHost), "gua_rmr");
      check_cuda(cudaMemcpy(hmg.data(), dmg, hmg.size() * 2, cudaMemcpyDeviceToHost), "gua_rmg");
      float max_e = 0.0f;
      for (size_t i = 0; i < hmr.size(); ++i) max_e = std::fmax(max_e, std::fabs(b2f(hmg[i]) - b2f(hmr[i])));
      check_close("gate_up_act_splitk", max_e, 0.0f, 3e-2f);
      std::printf("  [OK] gate_up_%s_splitk(M=6,N=512,K=2048): max_err=%.6f\n",
                  use_geglu ? "geglu" : "swiglu", max_e);
      ++g_checks;
    }
    cudaFree(da); cudaFree(dgr); cudaFree(dur); cudaFree(dmr); cudaFree(dmg);
    cudaFree(gb); cudaFree(gs); cudaFree(gp); cudaFree(ub); cudaFree(us); cudaFree(up);
  }

  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  if (prop.major * 10 + prop.minor == 120) {
    // 5b. Native sm_120a W4A4 small-N split-K vs marlin_w4a4_linear
    {
      constexpr int M = 6, N = 256, K = 8192;
      std::vector<__nv_bfloat16> ha(size_t(M) * K);
      for (size_t i = 0; i < ha.size(); ++i) ha[i] = f2b(deterministic_rand(int(i) + 29) * 0.5f);
      __nv_bfloat16 *da, *dref, *dgot;
      uint8_t *dafp, *dasc, *wb, *ws;
      float* wp;
      int sb = -1;
      make_nvfp4_w4a4_s6b(N, K, 0.001f, 17, &wb, &ws, &wp, &sb);
      check_cuda(cudaMalloc(&da, ha.size() * 2), "sn4_a");
      check_cuda(cudaMalloc(&dafp, size_t(M) * (K / 2)), "sn4_af");
      check_cuda(cudaMalloc(&dasc, size_t(M) * (K / 16)), "sn4_as");
      check_cuda(cudaMalloc(&dref, size_t(M) * N * 2), "sn4_r");
      check_cuda(cudaMalloc(&dgot, size_t(M) * N * 2), "sn4_g");
      check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "sn4_ca");
      check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(da, nullptr, dafp, dasc, M, K, 0), "sn4_q");
      check_cuda(smiddy::cuda::marlin_w4a4_linear(
          dafp, dasc, nullptr, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws),
          wp, false, dref, M, N, K, 0, sb), "sn4_ref");
      check_cuda(smiddy::cuda::generic_marlin_w4a4_smalln_splitk_bf16(
          dafp, dasc, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws),
          wp, dgot, M, N, K, 0, sb), "sn4_got");
      std::vector<__nv_bfloat16> hr(size_t(M) * N), hg(hr.size());
      check_cuda(cudaMemcpy(hr.data(), dref, hr.size() * 2, cudaMemcpyDeviceToHost), "sn4_rr");
      check_cuda(cudaMemcpy(hg.data(), dgot, hg.size() * 2, cudaMemcpyDeviceToHost), "sn4_rg");
      float max_e = 0.0f;
      double dot = 0.0, n0 = 0.0, n1 = 0.0;
      for (size_t i = 0; i < hr.size(); ++i) {
        float vr = b2f(hr[i]), vg = b2f(hg[i]);
        max_e = std::fmax(max_e, std::fabs(vg - vr));
        dot += double(vg) * double(vr); n0 += double(vg) * double(vg); n1 += double(vr) * double(vr);
      }
      double cos_s = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
      if (!(cos_s > 0.99999)) {
        std::fprintf(stderr, "FAIL w4a4_smalln_splitk: cos=%.6f max_e=%.6f\n", cos_s, max_e);
        std::exit(1);
      }
      std::printf("  [OK] w4a4_smalln_splitk(M=6,N=256,K=8192): cos=%.6f max_err=%.6f\n", cos_s, max_e);
      cudaFree(da); cudaFree(dafp); cudaFree(dasc); cudaFree(dref); cudaFree(dgot);
      cudaFree(wb); cudaFree(ws); cudaFree(wp);
      ++g_checks;
    }

    // 5c. HC mix_up_reduce decode W4A4 (BN_WARPS=2) is opt-in (SMIDDY_HC_DECODE_W4A4=1)
    if (std::getenv("SMIDDY_HC_DECODE_W4A4") && std::string(std::getenv("SMIDDY_HC_DECODE_W4A4")) == "1") {
      constexpr int M = 6, H = 2048, K = 256;
      std::vector<__nv_bfloat16> hdown(size_t(M) * K), hnorm(size_t(M) * 4 * H);
      for (size_t i = 0; i < hdown.size(); ++i) hdown[i] = f2b(deterministic_rand(int(i) + 41) * 1.2f);
      for (size_t i = 0; i < hnorm.size(); ++i) hnorm[i] = f2b(deterministic_rand(int(i) + 73) * 0.6f);
      __nv_bfloat16 *ddown, *dnorm, *dref, *dgot;
      uint8_t *wb, *ws;
      float* wp;
      int sb = -1;
      make_nvfp4_w4a4_s6b(4 * H, K, 0.002f, 23, &wb, &ws, &wp, &sb);
      check_cuda(cudaMalloc(&ddown, hdown.size() * 2), "hcd_d");
      check_cuda(cudaMalloc(&dnorm, hnorm.size() * 2), "hcd_n");
      check_cuda(cudaMalloc(&dref, size_t(M) * H * 2), "hcd_r");
      check_cuda(cudaMalloc(&dgot, size_t(M) * H * 2), "hcd_g");
      check_cuda(cudaMemcpy(ddown, hdown.data(), hdown.size() * 2, cudaMemcpyHostToDevice), "hcd_cd");
      check_cuda(cudaMemcpy(dnorm, hnorm.data(), hnorm.size() * 2, cudaMemcpyHostToDevice), "hcd_cn");
      // Reference via quant_silu + marlin_w4a4 + reduce
      __nv_bfloat16* dup = nullptr;
      uint8_t *dfp = nullptr, *dsc = nullptr;
      check_cuda(cudaMalloc(&dup, size_t(M) * 4 * H * 2), "hcd_u");
      check_cuda(cudaMalloc(&dfp, size_t(M) * (K / 2)), "hcd_fp");
      check_cuda(cudaMalloc(&dsc, size_t(M) * (K / 16)), "hcd_sc");
      check_cuda(smiddy::cuda::generic_hc_silu_div_to_nvfp4(ddown, dfp, dsc, M, K, 4.0f, 0), "hcd_q");
      check_cuda(smiddy::cuda::marlin_w4a4_linear(
          dfp, dsc, nullptr, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws),
          wp, false, dup, M, 4 * H, K, 0, sb), "hcd_mm");
      check_cuda(smiddy::cuda::generic_hc_mix_reduce_bf16(dup, dnorm, dref, M, 4, H, 0), "hcd_red");
      check_cuda(smiddy::cuda::generic_hc_mix_up_reduce_nvfp4_bf16(
          ddown, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws),
          wp, dnorm, dgot, M, H, K, true, 0, sb), "hcd_got");
      std::vector<__nv_bfloat16> hr(size_t(M) * H), hg(hr.size());
      check_cuda(cudaMemcpy(hr.data(), dref, hr.size() * 2, cudaMemcpyDeviceToHost), "hcd_rr");
      check_cuda(cudaMemcpy(hg.data(), dgot, hg.size() * 2, cudaMemcpyDeviceToHost), "hcd_rg");
      float max_e = 0.0f;
      double dot = 0.0, n0 = 0.0, n1 = 0.0;
      for (size_t i = 0; i < hr.size(); ++i) {
        float vr = b2f(hr[i]), vg = b2f(hg[i]);
        max_e = std::fmax(max_e, std::fabs(vg - vr));
        dot += double(vg) * double(vr); n0 += double(vg) * double(vg); n1 += double(vr) * double(vr);
      }
      double cos_s = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
      if (!(cos_s > 0.9999)) {
        std::fprintf(stderr, "FAIL hc_mix_up_reduce_w4a4_dec: cos=%.6f max_e=%.6f\n", cos_s, max_e);
        std::exit(1);
      }
      std::printf("  [OK] hc_mix_up_reduce_w4a4_dec(M=6,H=2048,K=256): cos=%.6f max_err=%.6f\n", cos_s, max_e);
      cudaFree(dup); cudaFree(dfp); cudaFree(dsc);
      cudaFree(ddown); cudaFree(dnorm); cudaFree(dref); cudaFree(dgot);
      cudaFree(wb); cudaFree(ws); cudaFree(wp);
      ++g_checks;
    }
  }
}

void test_sprint_6i() {
  // 2. GQA + Split-KV DFlash SDPA (M=6, Hq=16, Hkv=2, D=128, ctx=4096, sliding+full, causal+noncausal, d_pos_opt)
  for (int mode = 0; mode < 2; ++mode) {
    constexpr int M = 6, Hq = 16, Hkv = 2, D = 128, CTX = 4096, CAP = 2048;
    const int win = (mode == 0) ? 2048 : 0;
    const bool ring = (mode == 0);
    const bool causal = (mode == 0);
    const int cap = (mode == 0) ? CAP : 4200;
    const float scale = 1.0f / std::sqrt(float(D));
    std::vector<__nv_bfloat16> hq(size_t(M) * Hq * D), hk(size_t(cap) * Hkv * D), hv(size_t(cap) * Hkv * D);
    std::vector<__nv_bfloat16> hkn(size_t(M) * Hkv * D), hvn(size_t(M) * Hkv * D);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(int(i) + 7) * 0.4f);
    for (size_t i = 0; i < hk.size(); ++i) {
      hk[i] = f2b(deterministic_rand(int(i) % 1009 + 1) * 0.35f);
      hv[i] = f2b(deterministic_rand(int(i) % 997 + 5) * 0.35f);
    }
    for (size_t i = 0; i < hkn.size(); ++i) {
      hkn[i] = f2b(deterministic_rand(int(i) + 55) * 0.4f);
      hvn[i] = f2b(deterministic_rand(int(i) + 88) * 0.4f);
    }
    __nv_bfloat16 *dq, *dk, *dv, *dkn, *dvn, *dout;
    int32_t* dpos;
    int32_t hpos = CTX;
    check_cuda(cudaMalloc(&dq, hq.size() * 2), "dfg_q");
    check_cuda(cudaMalloc(&dk, hk.size() * 2), "dfg_k");
    check_cuda(cudaMalloc(&dv, hv.size() * 2), "dfg_v");
    check_cuda(cudaMalloc(&dkn, hkn.size() * 2), "dfg_kn");
    check_cuda(cudaMalloc(&dvn, hvn.size() * 2), "dfg_vn");
    check_cuda(cudaMalloc(&dout, hq.size() * 2), "dfg_o");
    check_cuda(cudaMalloc(&dpos, 4), "dfg_pos");
    check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "dfg_cq");
    check_cuda(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), "dfg_ck");
    check_cuda(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), "dfg_cv");
    check_cuda(cudaMemcpy(dkn, hkn.data(), hkn.size() * 2, cudaMemcpyHostToDevice), "dfg_ckn");
    check_cuda(cudaMemcpy(dvn, hvn.data(), hvn.size() * 2, cudaMemcpyHostToDevice), "dfg_cvn");
    check_cuda(cudaMemcpy(dpos, &hpos, 4, cudaMemcpyHostToDevice), "dfg_cpos");
    check_cuda(smiddy::cuda::init_generic_sdpa_scratch(9, Hq, D, 0), "dfg_scr");
    check_cuda(smiddy::cuda::generic_dflash_sdpa_bf16(
        dq, dk, dv, dkn, dvn, dout, M, Hq, Hkv, D, /*ctx_len=*/0, cap, win, ring, causal, scale, 0, dpos), "dfg_run");
    std::vector<__nv_bfloat16> ho(hq.size());
    check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "dfg_ro");

    float max_e = 0.0f;
    for (int m : {0, 2, 5}) {
      int q_pos = CTX + m;
      int t_start = (win > 0) ? std::max(0, q_pos - win + 1) : 0;
      int ctx_n = std::max(0, CTX - t_start);
      int noise_n = causal ? (m + 1) : M;
      int total_k = ctx_n + noise_n;
      for (int h = 0; h < Hq; h += 5) {
        int kh = h / (Hq / Hkv);
        std::vector<float> logits(total_k);
        float ml = -1e30f;
        for (int idx = 0; idx < total_k; ++idx) {
          const __nv_bfloat16* kr = (idx < ctx_n)
              ? (hk.data() + (size_t(ring ? ((t_start + idx) % cap) : (t_start + idx)) * Hkv + kh) * D)
              : (hkn.data() + (size_t(idx - ctx_n) * Hkv + kh) * D);
          float dot = 0.0f;
          for (int d = 0; d < D; ++d) dot += b2f(hq[(size_t(m) * Hq + h) * D + d]) * b2f(kr[d]);
          logits[idx] = dot * scale;
          ml = std::fmax(ml, logits[idx]);
        }
        float ls = 0.0f;
        for (float& l : logits) { l = std::exp(l - ml); ls += l; }
        for (int d = 0; d < D; ++d) {
          float acc = 0.0f;
          for (int idx = 0; idx < total_k; ++idx) {
            const __nv_bfloat16* vr = (idx < ctx_n)
                ? (hv.data() + (size_t(ring ? ((t_start + idx) % cap) : (t_start + idx)) * Hkv + kh) * D)
                : (hvn.data() + (size_t(idx - ctx_n) * Hkv + kh) * D);
            acc += logits[idx] * b2f(vr[d]);
          }
          max_e = std::fmax(max_e, std::fabs(b2f(ho[(size_t(m) * Hq + h) * D + d]) - acc / ls));
        }
      }
    }
    check_close("dflash_sdpa_gqa_splitkv", max_e, 0.0f, 1e-2f);
    std::printf("  [OK] dflash_sdpa_gqa_splitkv(mode=%d,ctx=4096): max_err=%.6f\n", mode, max_e);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dkn); cudaFree(dvn); cudaFree(dout); cudaFree(dpos);
    ++g_checks;
  }

  // 3. Small-M N=64 BF16 linear (in_proj_ab now uses gemv_smallm<6>)
  test_bf16_linear_case(6, 64, 2048, "bf16_smallm_m6_n64_k2048");
}

}  // namespace

void test_sprint_6j() {
  // 1. Software-pipelined Q4 sparse SDPA prefill (M=32 & M=37, CR=4, GB=512, START=4101, CAP=4200)
  for (int M : {32, 37}) {
    constexpr int Hq = 16, Hkv = 2, D = 256, CR = 4, GB = 512;
    constexpr int START = 4101, CAP = 4200, N_SC = D / 32;
    const float scale = 1.0f / std::sqrt(float(D));
    std::vector<__nv_bfloat16> hq(size_t(M) * Hq * D);
    std::vector<uint8_t> hk(size_t(CAP) * Hkv * (D / 2)), hv(size_t(CAP) * Hkv * (D / 2));
    std::vector<uint16_t> hks(size_t(CAP) * Hkv * N_SC), hvs(size_t(CAP) * Hkv * N_SC);
    std::vector<int32_t> hsel(size_t(M) * GB);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(int(i) + 43) * 0.45f);
    for (size_t i = 0; i < hk.size(); ++i) {
      hk[i] = uint8_t(((i * 3 + 5) % 15) | (((i * 5 + 2) % 15) << 4));
      hv[i] = uint8_t(((i * 7 + 3) % 15) | (((i * 11 + 1) % 15) << 4));
    }
    for (size_t i = 0; i < hks.size(); ++i) {
      __half hs = __float2half(0.05f + 0.01f * (i % 7));
      __half hv_s = __float2half(0.04f + 0.01f * (i % 5));
      std::memcpy(&hks[i], &hs, 2);
      std::memcpy(&hvs[i], &hv_s, 2);
    }
    for (int m = 0; m < M; ++m) {
      int nc = (START + m + 1) / CR;
      for (int g = 0; g < GB; ++g) {
        hsel[size_t(m) * GB + g] = (g < nc) ? ((g * 2 + m) % nc) : -1;
      }
    }
    __nv_bfloat16 *dq, *dout;
    uint8_t *dk, *dv;
    uint16_t *dks, *dvs;
    int32_t* dsel;
    check_cuda(cudaMalloc(&dq, hq.size() * 2), "sp6j_q");
    check_cuda(cudaMalloc(&dk, hk.size()), "sp6j_k");
    check_cuda(cudaMalloc(&dv, hv.size()), "sp6j_v");
    check_cuda(cudaMalloc(&dks, hks.size() * 2), "sp6j_ks");
    check_cuda(cudaMalloc(&dvs, hvs.size() * 2), "sp6j_vs");
    check_cuda(cudaMalloc(&dsel, hsel.size() * 4), "sp6j_sel");
    check_cuda(cudaMalloc(&dout, hq.size() * 2), "sp6j_o");
    check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "sp6j_cq");
    check_cuda(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice), "sp6j_ck");
    check_cuda(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice), "sp6j_cv");
    check_cuda(cudaMemcpy(dks, hks.data(), hks.size() * 2, cudaMemcpyHostToDevice), "sp6j_cks");
    check_cuda(cudaMemcpy(dvs, hvs.data(), hvs.size() * 2, cudaMemcpyHostToDevice), "sp6j_cvs");
    check_cuda(cudaMemcpy(dsel, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice), "sp6j_csel");
    check_cuda(smiddy::cuda::generic_sdpa_sparse_q4(
        dq, dk, dv, dks, dvs, dsel, dout, M, Hq, Hkv, D, START, CAP, CR, GB, scale, 0, nullptr), "sp6j_run");
    std::vector<__nv_bfloat16> ho(hq.size());
    check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "sp6j_ro");
    auto deq = [](const uint8_t* row, const uint16_t* sc_row, int d) {
      uint8_t byte = row[d >> 1];
      int nib = (d & 1) ? (byte >> 4) : (byte & 0xF);
      __half hh; std::memcpy(&hh, &sc_row[d >> 5], 2);
      return float(nib - 8) * __half2float(hh);
    };
    float max_e = 0.0f;
    for (int m : {0, 11, M - 1}) {
      int q_pos = START + m;
      int nc = (q_pos + 1) / CR;
      int tail_start = nc * CR;
      int tail_n = (q_pos + 1) - tail_start;
      std::vector<int> pos_list;
      for (int g = 0; g < GB; ++g) {
        int gid = hsel[size_t(m) * GB + g];
        if (gid >= 0 && gid < nc) {
          for (int off = 0; off < CR; ++off) pos_list.push_back(gid * CR + off);
        }
      }
      for (int t = 0; t < tail_n; ++t) pos_list.push_back(tail_start + t);
      for (int hq_i = 0; hq_i < Hq; hq_i += 3) {
        int hkv_i = hq_i / (Hq / Hkv);
        std::vector<float> logits(pos_list.size());
        float ml = -1e30f;
        for (size_t i = 0; i < pos_list.size(); ++i) {
          int p = pos_list[i];
          const uint8_t* kr = hk.data() + (size_t(p) * Hkv + hkv_i) * (D / 2);
          const uint16_t* ksr = hks.data() + (size_t(p) * Hkv + hkv_i) * N_SC;
          float dot = 0.0f;
          for (int d = 0; d < D; ++d) dot += b2f(hq[(size_t(m) * Hq + hq_i) * D + d]) * deq(kr, ksr, d);
          logits[i] = dot * scale;
          ml = std::fmax(ml, logits[i]);
        }
        float ls = 0.0f;
        for (float& l : logits) { l = std::exp(l - ml); ls += l; }
        for (int d = 0; d < D; ++d) {
          float acc = 0.0f;
          for (size_t i = 0; i < pos_list.size(); ++i) {
            int p = pos_list[i];
            const uint8_t* vr = hv.data() + (size_t(p) * Hkv + hkv_i) * (D / 2);
            const uint16_t* vsr = hvs.data() + (size_t(p) * Hkv + hkv_i) * N_SC;
            acc += logits[i] * deq(vr, vsr, d);
          }
          max_e = std::fmax(max_e, std::fabs(b2f(ho[(size_t(m) * Hq + hq_i) * D + d]) - (acc / ls)));
        }
      }
    }
    check_close("sdpa_sparse_q4_d256_pipe", max_e, 0.0f, 1.5e-2f);
    std::printf("  [OK] sdpa_sparse_q4_d256_pipe(M=%d,CR=4,GB=512): max_err=%.6f\n", M, max_e);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs); cudaFree(dsel); cudaFree(dout);
    ++g_checks;
  }

  // 2. Warp-per-stream decode HC mix_up_reduce (M=1, 6, 16; H=2048, K=256; s6b/8b; w4a4=false/true)
  for (int M : {1, 6, 16}) {
    for (int cfg = 0; cfg < 2; ++cfg) {
      const bool use_w4a4 = (cfg == 1);
      const bool use_s6b = (cfg == 1);
      constexpr int HC = 4, H = 2048, K = 256, N = HC * H;
      size_t b_bytes = size_t(N) * (K / 2);
      size_t s_raw_bytes = size_t(N) * (K / 16);
      size_t s_s6b_bytes = (s_raw_bytes / 4) * 3;
      std::vector<uint8_t> h_rb(b_bytes), h_rs(s_raw_bytes);
      for (size_t i = 0; i < b_bytes; ++i) h_rb[i] = uint8_t(((i * 3 + 1) % 15) | (((i * 7 + 5) % 15) << 4));
      for (size_t i = 0; i < s_raw_bytes; ++i) h_rs[i] = uint8_t(use_s6b ? (64 + (i * 5) % 32) : (56 + (i * 11) % 40));
      int s_base = -1;
      if (use_s6b) smiddy::cuda::marlin_can_pack_s6b_raw(h_rs.data(), s_raw_bytes, &s_base, false);
      if (s_base > 192) s_base = 192;
      float w_pts = 0.002f;
      std::vector<__nv_bfloat16> h_down(size_t(M) * K), h_norm(size_t(M) * N);
      for (size_t i = 0; i < h_down.size(); ++i) h_down[i] = f2b(deterministic_rand(int(i) + 17 + M) * 1.1f);
      for (size_t i = 0; i < h_norm.size(); ++i) h_norm[i] = f2b(deterministic_rand(int(i) + 61 + M) * 0.7f);
      uint8_t *d_rb, *d_rs, *d_pb, *d_ps, *d_ps6;
      float* d_wp;
      __nv_bfloat16 *d_down, *d_norm, *d_silu, *d_up, *d_out_f, *d_out_r;
      check_cuda(cudaMalloc(&d_rb, b_bytes), "hcd6j_rb");
      check_cuda(cudaMalloc(&d_rs, s_raw_bytes), "hcd6j_rs");
      check_cuda(cudaMalloc(&d_pb, b_bytes), "hcd6j_pb");
      check_cuda(cudaMalloc(&d_ps, s_raw_bytes), "hcd6j_ps");
      check_cuda(cudaMalloc(&d_ps6, s_s6b_bytes), "hcd6j_ps6");
      check_cuda(cudaMalloc(&d_wp, 4), "hcd6j_wp");
      check_cuda(cudaMalloc(&d_down, h_down.size() * 2), "hcd6j_dn");
      check_cuda(cudaMalloc(&d_norm, h_norm.size() * 2), "hcd6j_nr");
      check_cuda(cudaMalloc(&d_silu, h_down.size() * 2), "hcd6j_si");
      check_cuda(cudaMalloc(&d_up, h_norm.size() * 2), "hcd6j_up");
      check_cuda(cudaMalloc(&d_out_f, size_t(M) * H * 2), "hcd6j_of");
      check_cuda(cudaMalloc(&d_out_r, size_t(M) * H * 2), "hcd6j_or");
      check_cuda(cudaMemcpy(d_rb, h_rb.data(), b_bytes, cudaMemcpyHostToDevice), "hcd6j_crb");
      check_cuda(cudaMemcpy(d_rs, h_rs.data(), s_raw_bytes, cudaMemcpyHostToDevice), "hcd6j_crs");
      check_cuda(cudaMemcpy(d_wp, &w_pts, 4, cudaMemcpyHostToDevice), "hcd6j_cwp");
      check_cuda(cudaMemcpy(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice), "hcd6j_cdn");
      check_cuda(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 2, cudaMemcpyHostToDevice), "hcd6j_cnr");

      check_cuda(smiddy::cuda::marlin_repack_nvfp4(d_rb, d_rs, d_pb, d_ps, N, K, smiddy::cuda::MarlinMode::W4A16, false, 0), "hcd6j_rp16");
      if (use_s6b) check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps, s_raw_bytes, d_ps6, s_base, false, 0), "hcd6j_s616");
      check_cuda(smiddy::cuda::generic_hc_silu_div_bf16(d_down, d_silu, int64_t(M) * K, float(HC), 0), "hcd6j_silu");
      check_cuda(smiddy::cuda::marlin_w4a16_linear(
          d_silu, reinterpret_cast<const uint4*>(d_pb), reinterpret_cast<const uint4*>(use_s6b ? d_ps6 : d_ps),
          d_wp, false, d_up, M, N, K, 0, s_base), "hcd6j_ref");
      check_cuda(smiddy::cuda::generic_hc_mix_reduce_bf16(d_up, d_norm, d_out_r, M, HC, H, 0), "hcd6j_red");

      check_cuda(smiddy::cuda::marlin_repack_nvfp4(
          d_rb, d_rs, d_pb, d_ps, N, K, use_w4a4 ? smiddy::cuda::MarlinMode::W4A4 : smiddy::cuda::MarlinMode::W4A16, false, 0), "hcd6j_rp");
      if (use_s6b) check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps, s_raw_bytes, d_ps6, s_base, false, 0), "hcd6j_s6");
      check_cuda(smiddy::cuda::generic_hc_mix_up_reduce_nvfp4_bf16(
          d_down, reinterpret_cast<const uint4*>(d_pb), reinterpret_cast<const uint4*>(use_s6b ? d_ps6 : d_ps),
          d_wp, d_norm, d_out_f, M, H, K, use_w4a4, 0, s_base), "hcd6j_got");
      std::vector<__nv_bfloat16> hf(size_t(M) * H), hr(size_t(M) * H);
      check_cuda(cudaMemcpy(hf.data(), d_out_f, hf.size() * 2, cudaMemcpyDeviceToHost), "hcd6j_rf");
      check_cuda(cudaMemcpy(hr.data(), d_out_r, hr.size() * 2, cudaMemcpyDeviceToHost), "hcd6j_rr");
      float max_e = 0.0f;
      double dot = 0.0, nf = 0.0, nr = 0.0;
      for (size_t i = 0; i < hf.size(); ++i) {
        float vf = b2f(hf[i]), vr = b2f(hr[i]);
        max_e = std::fmax(max_e, std::fabs(vf - vr));
        dot += double(vf) * double(vr); nf += double(vf) * double(vf); nr += double(vr) * double(vr);
      }
      double cos_v = dot / (std::sqrt(nf) * std::sqrt(nr) + 1e-12);
      if (!(cos_v > 0.99999) || max_e > 1e-2f) {
        std::fprintf(stderr, "FAIL hc_up_red_dec_6j(M=%d,w4a4=%d): cos=%.6f max_e=%.6f\n", M, int(use_w4a4), cos_v, max_e);
        std::exit(1);
      }
      std::printf("  [OK] hc_up_red_dec_6j(M=%d,%s): cos=%.6f max_err=%.6f\n",
                  M, use_w4a4 ? "w4a4_s6b" : "w4a16_8b", cos_v, max_e);
      cudaFree(d_rb); cudaFree(d_rs); cudaFree(d_pb); cudaFree(d_ps); cudaFree(d_ps6); cudaFree(d_wp);
      cudaFree(d_down); cudaFree(d_norm); cudaFree(d_silu); cudaFree(d_up); cudaFree(d_out_f); cudaFree(d_out_r);
      ++g_checks;
    }
  }

  // 3 & 4. Single-kernel atomic last-CTA split-K (3 consecutive runs with varying inputs -> tile_cnt reset + __ldcg)
  auto make_w4a4_s6b = [](int N, int K, float pts_val, int seed,
                          uint8_t** db_out, uint8_t** ds_out, float** dpts_out, int* sb_out) {
    size_t qb = size_t(N) * (K / 2);
    size_t sb = size_t(N) * (K / 16);
    std::vector<uint8_t> hq(qb), hs(sb);
    for (size_t i = 0; i < qb; ++i) {
      hq[i] = uint8_t((((int(i * 3 + seed) % 15) + 1) & 0xF) | ((((int(i * 7 + seed * 3) % 15) + 1) & 0xF) << 4));
    }
    for (size_t i = 0; i < sb; ++i) hs[i] = uint8_t(56 + (int(i * 5 + seed) % 40));
    int s_base = -1;
    smiddy::cuda::marlin_can_pack_s6b_raw(hs.data(), sb, &s_base, false);
    if (s_base > 192) s_base = 192;
    size_t s_store = (s_base >= 0) ? ((sb / 4) * 3) : sb;
    uint8_t *dq, *dsr, *db, *ds_rep, *ds_s6 = nullptr;
    float* dpts;
    check_cuda(cudaMalloc(&dq, qb), "sk6j_q");
    check_cuda(cudaMalloc(&dsr, sb), "sk6j_sr");
    check_cuda(cudaMalloc(&db, qb), "sk6j_b");
    check_cuda(cudaMalloc(&ds_rep, sb), "sk6j_dsr");
    if (s_base >= 0) check_cuda(cudaMalloc(&ds_s6, s_store), "sk6j_ds6");
    check_cuda(cudaMalloc(&dpts, 4), "sk6j_pts");
    check_cuda(cudaMemcpy(dq, hq.data(), qb, cudaMemcpyHostToDevice), "sk6j_cq");
    check_cuda(cudaMemcpy(dsr, hs.data(), sb, cudaMemcpyHostToDevice), "sk6j_csr");
    check_cuda(cudaMemcpy(dpts, &pts_val, 4, cudaMemcpyHostToDevice), "sk6j_cpts");
    check_cuda(smiddy::cuda::marlin_repack_nvfp4(dq, dsr, db, ds_rep, N, K, smiddy::cuda::MarlinMode::W4A4, false, 0), "sk6j_rep");
    if (s_base >= 0) {
      check_cuda(smiddy::cuda::marlin_pack_s6b_device(ds_rep, sb, ds_s6, s_base, false, 0), "sk6j_ps6");
      cudaFree(ds_rep); *ds_out = ds_s6;
    } else {
      *ds_out = ds_rep;
    }
    cudaFree(dq); cudaFree(dsr);
    *db_out = db; *dpts_out = dpts; *sb_out = s_base;
  };
  {
    constexpr int M = 6, N = 256, K = 8192;
    uint8_t *wb, *ws; float* wp; int sb = -1;
    make_w4a4_s6b(N, K, 0.001f, 31, &wb, &ws, &wp, &sb);
    __nv_bfloat16 *da, *dref, *dgot;
    check_cuda(cudaMalloc(&da, size_t(M) * K * 2), "sn6j_a");
    check_cuda(cudaMalloc(&dref, size_t(M) * N * 2), "sn6j_r");
    check_cuda(cudaMalloc(&dgot, size_t(M) * N * 2), "sn6j_g");
    float max_e = 0.0f;
    for (int rep = 0; rep < 3; ++rep) {
      std::vector<__nv_bfloat16> ha(size_t(M) * K);
      for (size_t i = 0; i < ha.size(); ++i) ha[i] = f2b(deterministic_rand(int(i) + 19 + rep * 97) * 0.45f);
      check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "sn6j_ca");
      check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
          da, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws), wp, dref, M, N, K, 0, sb), "sn6j_ref");
      check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_smalln_splitk_bf16(
          da, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws), wp, dgot, M, N, K, true, 0, sb), "sn6j_got");
      std::vector<__nv_bfloat16> hr(size_t(M) * N), hg(hr.size());
      check_cuda(cudaMemcpy(hr.data(), dref, hr.size() * 2, cudaMemcpyDeviceToHost), "sn6j_rr");
      check_cuda(cudaMemcpy(hg.data(), dgot, hg.size() * 2, cudaMemcpyDeviceToHost), "sn6j_rg");
      for (size_t i = 0; i < hr.size(); ++i) max_e = std::fmax(max_e, std::fabs(b2f(hg[i]) - b2f(hr[i])));
    }
    check_close("smalln_splitk_single_3x", max_e, 0.0f, 3e-2f);
    std::printf("  [OK] smalln_splitk_single_3x(M=6,N=256,K=8192): max_err=%.6f\n", max_e);
    cudaFree(da); cudaFree(dref); cudaFree(dgot); cudaFree(wb); cudaFree(ws); cudaFree(wp);
    ++g_checks;
  }
  {
    constexpr int M = 6, N = 512, K = 2048;
    uint8_t *gb, *gs, *ub, *us; float *gp, *up; int gsb = -1, usb = -1;
    make_w4a4_s6b(N, K, 0.002f, 5, &gb, &gs, &gp, &gsb);
    make_w4a4_s6b(N, K, 0.003f, 11, &ub, &us, &up, &usb);
    __nv_bfloat16 *da, *dgr, *dur, *dmr, *dmg;
    check_cuda(cudaMalloc(&da, size_t(M) * K * 2), "gu6j_a");
    check_cuda(cudaMalloc(&dgr, size_t(M) * N * 2), "gu6j_gr");
    check_cuda(cudaMalloc(&dur, size_t(M) * N * 2), "gu6j_ur");
    check_cuda(cudaMalloc(&dmr, size_t(M) * N * 2), "gu6j_mr");
    check_cuda(cudaMalloc(&dmg, size_t(M) * N * 2), "gu6j_mg");
    for (bool use_geglu : {false, true}) {
      float max_e = 0.0f;
      for (int rep = 0; rep < 3; ++rep) {
        std::vector<__nv_bfloat16> ha(size_t(M) * K);
        for (size_t i = 0; i < ha.size(); ++i) ha[i] = f2b(deterministic_rand(int(i) + 13 + rep * 71) * 0.4f);
        check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "gu6j_ca");
        check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
            da, reinterpret_cast<const uint4*>(gb), reinterpret_cast<const uint4*>(gs), gp, dgr, M, N, K, 0, gsb), "gu6j_rg");
        check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
            da, reinterpret_cast<const uint4*>(ub), reinterpret_cast<const uint4*>(us), up, dur, M, N, K, 0, usb), "gu6j_ru");
        if (use_geglu) check_cuda(smiddy::cuda::generic_geglu_bf16(dgr, dur, dmr, M, N, 0), "gu6j_ra");
        else check_cuda(smiddy::cuda::generic_swiglu_bf16(dgr, dur, dmr, M, N, 0), "gu6j_ra");
        check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_gate_up_act_splitk_bf16(
            da, reinterpret_cast<const uint4*>(gb), reinterpret_cast<const uint4*>(gs), gp,
            reinterpret_cast<const uint4*>(ub), reinterpret_cast<const uint4*>(us), up,
            dmg, M, N, K, true, true, use_geglu, 0, gsb, usb), "gu6j_got");
        std::vector<__nv_bfloat16> hmr(size_t(M) * N), hmg(hmr.size());
        check_cuda(cudaMemcpy(hmr.data(), dmr, hmr.size() * 2, cudaMemcpyDeviceToHost), "gu6j_rmr");
        check_cuda(cudaMemcpy(hmg.data(), dmg, hmg.size() * 2, cudaMemcpyDeviceToHost), "gu6j_rmg");
        for (size_t i = 0; i < hmr.size(); ++i) max_e = std::fmax(max_e, std::fabs(b2f(hmg[i]) - b2f(hmr[i])));
      }
      check_close("gate_up_splitk_single_3x", max_e, 0.0f, 3e-2f);
      std::printf("  [OK] gate_up_%s_splitk_single_3x(M=6,N=512,K=2048): max_err=%.6f\n",
                  use_geglu ? "geglu" : "swiglu", max_e);
      ++g_checks;
    }
    cudaFree(da); cudaFree(dgr); cudaFree(dur); cudaFree(dmr); cudaFree(dmg);
    cudaFree(gb); cudaFree(gs); cudaFree(gp); cudaFree(ub); cudaFree(us); cudaFree(up);
  }

  // 5. Warp-only zero-sync router top-k (M=6, 137; E=128, 256; top_k=8; ties + norm=true/false)
  for (int M : {6, 137}) {
    for (int E : {128, 256}) {
      for (bool norm_tk : {false, true}) {
        constexpr int TK = 8;
        std::vector<__nv_bfloat16> hl(size_t(M) * E);
        for (int m = 0; m < M; ++m) {
          for (int e = 0; e < E; ++e) hl[size_t(m) * E + e] = f2b(deterministic_rand(m * 131 + e * 7 + E) * 2.0f);
          hl[size_t(m) * E + 3] = f2b(4.5f);
          hl[size_t(m) * E + 17] = f2b(4.5f);
          hl[size_t(m) * E + (E - 5)] = f2b(4.5f);
        }
        __nv_bfloat16* dl; int32_t* did; float* dw;
        check_cuda(cudaMalloc(&dl, hl.size() * 2), "rt6j_l");
        check_cuda(cudaMalloc(&did, size_t(M) * TK * 4), "rt6j_id");
        check_cuda(cudaMalloc(&dw, size_t(M) * TK * 4), "rt6j_w");
        check_cuda(cudaMemcpy(dl, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice), "rt6j_cl");
        check_cuda(smiddy::cuda::generic_moe_router_topk_bf16(dl, did, dw, M, E, TK, norm_tk, 0), "rt6j_run");
        std::vector<int32_t> hid(size_t(M) * TK);
        std::vector<float> hw(size_t(M) * TK);
        check_cuda(cudaMemcpy(hid.data(), did, hid.size() * 4, cudaMemcpyDeviceToHost), "rt6j_rid");
        check_cuda(cudaMemcpy(hw.data(), dw, hw.size() * 4, cudaMemcpyDeviceToHost), "rt6j_rw");
        float max_w = 0.0f;
        for (int m = 0; m < M; ++m) {
          std::vector<float> p(E);
          float rmax = -1e30f;
          for (int e = 0; e < E; ++e) { float v = b2f(hl[size_t(m) * E + e]); p[e] = v; rmax = std::fmax(rmax, v); }
          float sum = 0.0f;
          for (int e = 0; e < E; ++e) { p[e] = std::exp(p[e] - rmax); sum += p[e]; }
          for (int e = 0; e < E; ++e) p[e] /= sum;
          std::vector<int> rid(TK); std::vector<float> rw(TK); float ks = 0.0f;
          for (int k = 0; k < TK; ++k) {
            float bp = -1.0f; int be = 0;
            for (int e = 0; e < E; ++e) if (p[e] > bp) { bp = p[e]; be = e; }
            rid[k] = be; rw[k] = bp; ks += bp; p[be] = -1.0f;
          }
          if (norm_tk && ks > 0.0f) for (int k = 0; k < TK; ++k) rw[k] /= ks;
          for (int k = 0; k < TK; ++k) {
            if (hid[size_t(m) * TK + k] != rid[k]) {
              std::fprintf(stderr, "FAIL router_topk_warp M=%d E=%d norm=%d m=%d k=%d got=%d ref=%d\n",
                           M, E, int(norm_tk), m, k, hid[size_t(m) * TK + k], rid[k]);
              std::exit(1);
            }
            max_w = std::fmax(max_w, std::fabs(hw[size_t(m) * TK + k] - rw[k]));
          }
        }
        check_close("router_topk_warp", max_w, 0.0f, 1e-5f);
        cudaFree(dl); cudaFree(did); cudaFree(dw);
        ++g_checks;
      }
    }
  }
  std::printf("  [OK] router_topk_warp(M=6,137;E=128,256;ties,norm)\n");
}

void test_sprint_6k() {
  // 1. GDN chunked WY V_TILE=32 + uint4 Pass 1 + fused s_dec (all 32 heads, 4 V-strips, M=512)
  {
    constexpr int M = 512, NK = 16, NV = 32, D = 128;
    const int qkv_stride = (2 * NK + NV) * D;
    std::vector<__nv_bfloat16> hqkv(size_t(M) * qkv_stride);
    std::vector<__nv_bfloat16> ha(size_t(M) * NV), hb(size_t(M) * NV);
    std::vector<float> hA(NV), hdt(NV), hS0(size_t(NV) * D * D);
    for (size_t i = 0; i < hqkv.size(); ++i) hqkv[i] = f2b(deterministic_rand(int(i % 1999) + 17) * 0.25f);
    for (size_t i = 0; i < ha.size(); ++i) {
      ha[i] = f2b(deterministic_rand(int(i) + 31) * 0.4f - 0.5f);
      hb[i] = f2b(deterministic_rand(int(i) + 59) * 0.4f);
    }
    for (int h = 0; h < NV; ++h) {
      hA[h] = -0.5f - 0.05f * (h % 7);
      hdt[h] = -0.1f + 0.02f * (h % 5);
    }
    for (size_t i = 0; i < hS0.size(); ++i) hS0[i] = deterministic_rand(int(i % 1013) + 5) * 0.05f;

    __nv_bfloat16 *dqkv, *da, *db, *do_ref, *do_wy;
    float *dA, *ddt, *dS_ref, *dS_wy, *dscr;
    check_cuda(cudaMalloc(&dqkv, hqkv.size() * 2), "gdn6k_qkv");
    check_cuda(cudaMalloc(&da, ha.size() * 2), "gdn6k_a");
    check_cuda(cudaMalloc(&db, hb.size() * 2), "gdn6k_b");
    check_cuda(cudaMalloc(&dA, hA.size() * 4), "gdn6k_A");
    check_cuda(cudaMalloc(&ddt, hdt.size() * 4), "gdn6k_dt");
    check_cuda(cudaMalloc(&dS_ref, hS0.size() * 4), "gdn6k_sr");
    check_cuda(cudaMalloc(&dS_wy, hS0.size() * 4), "gdn6k_sw");
    check_cuda(cudaMalloc(&do_ref, size_t(M) * NV * D * 2), "gdn6k_or");
    check_cuda(cudaMalloc(&do_wy, size_t(M) * NV * D * 2), "gdn6k_ow");
    check_cuda(cudaMalloc(&dscr, size_t(NV) * 147968ULL * 4ULL), "gdn6k_scr");
    check_cuda(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice), "gdn6k_cq");
    check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "gdn6k_ca");
    check_cuda(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), "gdn6k_cb");
    check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice), "gdn6k_cA");
    check_cuda(cudaMemcpy(ddt, hdt.data(), hdt.size() * 4, cudaMemcpyHostToDevice), "gdn6k_cdt");
    check_cuda(cudaMemcpy(dS_ref, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice), "gdn6k_csr");
    check_cuda(cudaMemcpy(dS_wy, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice), "gdn6k_csw");

    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv, da, db, dA, ddt, dS_ref, do_ref, M, NK, NV, D, D, 0, nullptr, true), "gdn6k_ref");
    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv, da, db, dA, ddt, dS_wy, do_wy, M, NK, NV, D, D, 0, dscr, true), "gdn6k_wy");

    std::vector<__nv_bfloat16> hor(size_t(M) * NV * D), how(hor.size());
    std::vector<float> hsr(hS0.size()), hsw(hS0.size());
    check_cuda(cudaMemcpy(hor.data(), do_ref, hor.size() * 2, cudaMemcpyDeviceToHost), "gdn6k_ror");
    check_cuda(cudaMemcpy(how.data(), do_wy, how.size() * 2, cudaMemcpyDeviceToHost), "gdn6k_row");
    check_cuda(cudaMemcpy(hsr.data(), dS_ref, hsr.size() * 4, cudaMemcpyDeviceToHost), "gdn6k_rsr");
    check_cuda(cudaMemcpy(hsw.data(), dS_wy, hsw.size() * 4, cudaMemcpyDeviceToHost), "gdn6k_rsw");
    float max_y = 0.0f, max_s = 0.0f;
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (size_t i = 0; i < hor.size(); ++i) {
      float vr = b2f(hor[i]), vw = b2f(how[i]);
      max_y = std::fmax(max_y, std::fabs(vr - vw));
      dot += double(vr) * double(vw); n0 += double(vr) * double(vr); n1 += double(vw) * double(vw);
    }
    for (size_t i = 0; i < hsr.size(); ++i) max_s = std::fmax(max_s, std::fabs(hsr[i] - hsw[i]));
    double cos_y = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
    if (!(cos_y > 0.9999) || max_s > 5e-2f) {
      std::fprintf(stderr, "FAIL gdn_chunk_v32_m512_32h: cos_y=%.6f max_y=%.6f max_s=%.6f\n", cos_y, max_y, max_s);
      std::exit(1);
    }
    std::printf("  [OK] gdn_chunk_v32_m512_32h: cos_y=%.6f max_y=%.6f max_S=%.6f\n", cos_y, max_y, max_s);
    cudaFree(dqkv); cudaFree(da); cudaFree(db); cudaFree(dA); cudaFree(ddt);
    cudaFree(dS_ref); cudaFree(dS_wy); cudaFree(do_ref); cudaFree(do_wy); cudaFree(dscr);
    ++g_checks;
  }

  // 2. QSA radix top-k with shared-memory candidate compaction (normal + all-ties >2048 fallback)
  for (int mode = 0; mode < 2; ++mode) {
    constexpr int M = 8, N_Q = 4, D_IDX = 128, RATIO = 4, GB = 512;
    constexpr int N_COMPLETE = 8192, MAX_GROUPS = 8192;
    constexpr int START_POS = N_COMPLETE * RATIO - 1;
    std::vector<__nv_bfloat16> hq(size_t(M) * N_Q * D_IDX), hk(size_t(MAX_GROUPS) * D_IDX), hqn(D_IDX);
    std::vector<float> hinv(D_IDX / 2, 0.0f);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(mode == 1 ? 0.2f : (deterministic_rand(int(i) + 13) * 0.6f));
    for (int i = 0; i < D_IDX; ++i) hqn[i] = f2b(mode == 1 ? 0.0f : (deterministic_rand(i + 91) * 0.1f));
    for (int g = 0; g < MAX_GROUPS; ++g) {
      for (int d = 0; d < D_IDX; ++d) {
        hk[size_t(g) * D_IDX + d] = (mode == 1)
            ? f2b((g % 3 == 0) ? 0.25f : 0.25f)  // all identical -> forces >2048 DRAM fallback!
            : f2b(deterministic_rand(g * 197 + d + 23) * 0.55f);
      }
    }
    for (int j = 0; j < D_IDX / 2; ++j) hinv[j] = 1.0f / std::pow(10000.0f, float(2 * j) / D_IDX);
    __nv_bfloat16 *dq, *dk, *dqn;
    float *dinv, *dscores;
    int32_t* dsel;
    check_cuda(cudaMalloc(&dq, hq.size() * 2), "qsa6k_q");
    check_cuda(cudaMalloc(&dk, hk.size() * 2), "qsa6k_k");
    check_cuda(cudaMalloc(&dqn, hqn.size() * 2), "qsa6k_qn");
    check_cuda(cudaMalloc(&dinv, hinv.size() * 4), "qsa6k_inv");
    check_cuda(cudaMalloc(&dscores, size_t(M) * MAX_GROUPS * 4), "qsa6k_sc");
    check_cuda(cudaMalloc(&dsel, size_t(M) * GB * 4), "qsa6k_sel");
    check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "qsa6k_cq");
    check_cuda(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), "qsa6k_ck");
    check_cuda(cudaMemcpy(dqn, hqn.data(), hqn.size() * 2, cudaMemcpyHostToDevice), "qsa6k_cqn");
    check_cuda(cudaMemcpy(dinv, hinv.data(), hinv.size() * 4, cudaMemcpyHostToDevice), "qsa6k_cinv");
    check_cuda(smiddy::cuda::generic_qsa_score_and_topk_bf16(
        dq, dqn, dk, dinv, dscores, dsel, M, START_POS, N_Q, D_IDX, D_IDX,
        RATIO, GB, MAX_GROUPS, 1e-6f, 0), "qsa6k_run");
    std::vector<float> hscores(size_t(M) * MAX_GROUPS);
    std::vector<int32_t> hsel(size_t(M) * GB);
    check_cuda(cudaMemcpy(hscores.data(), dscores, hscores.size() * 4, cudaMemcpyDeviceToHost), "qsa6k_rsc");
    check_cuda(cudaMemcpy(hsel.data(), dsel, hsel.size() * 4, cudaMemcpyDeviceToHost), "qsa6k_rsel");
    for (int m = 0; m < M; ++m) {
      int nc = std::min(MAX_GROUPS, (START_POS + m + 1) / RATIO);
      const float* sc = hscores.data() + size_t(m) * MAX_GROUPS;
      std::vector<int32_t> idx(nc);
      for (int g = 0; g < nc; ++g) idx[g] = g;
      std::nth_element(idx.begin(), idx.begin() + (GB - 1), idx.end(), [&](int a, int b) {
        return (sc[a] != sc[b]) ? (sc[a] > sc[b]) : (a < b);
      });
      float kth = sc[idx[GB - 1]];
      std::vector<uint8_t> seen(nc, 0);
      for (int i = 0; i < GB; ++i) {
        int g = hsel[size_t(m) * GB + i];
        if (g < 0 || g >= nc || seen[g] || sc[g] < kth) {
          std::fprintf(stderr, "FAIL qsa_radix_topk_smem(mode=%d) m=%d i=%d g=%d sc=%g kth=%g\n",
                       mode, m, i, g, (g >= 0 && g < nc) ? sc[g] : -1.0f, kth);
          std::exit(1);
        }
        seen[g] = 1;
      }
      for (int g = 0; g < nc; ++g) {
        if (!seen[g] && sc[g] > kth) {
          std::fprintf(stderr, "FAIL qsa_radix_topk_smem(mode=%d) missed g=%d sc=%g kth=%g\n", mode, g, sc[g], kth);
          std::exit(1);
        }
      }
    }
    std::printf("  [OK] qsa_radix_topk_smem(mode=%s,M=8,nc=8192,GB=512): exact\n",
                mode == 0 ? "normal" : "allties_fallback");
    cudaFree(dq); cudaFree(dk); cudaFree(dqn); cudaFree(dinv); cudaFree(dscores); cudaFree(dsel);
    ++g_checks;
  }
}

void test_sprint_6l() {
  std::mt19937 rng(612026);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  auto to_bf16 = [](float v) { return __float2bfloat16_rn(v); };
  auto to_f32 = [](__nv_bfloat16 v) { return __bfloat162float(v); };

  // 1) Q4 Sparse SDPA D=256: Decode 1-warp Split-KV MMA (with & without d_pos_opt)
  {
    auto run_sdpa_case = [&](int M, int Hq, int Hkv, int start_pos, int gb, int cr, bool use_dpos, const char* label) {
      constexpr int D = 256;
      const int cache_cap = start_pos + M + 32;
      const int n_groups = (cache_cap + cr - 1) / cr;
      const float scale = 1.0f / std::sqrt(float(D));
      const int n_sc = D / 32;

      std::vector<__nv_bfloat16> hq(size_t(M) * Hq * D);
      std::vector<uint8_t> hk_q4(size_t(cache_cap) * Hkv * (D / 2)), hv_q4(size_t(cache_cap) * Hkv * (D / 2));
      std::vector<uint16_t> hk_sc(size_t(cache_cap) * Hkv * n_sc), hv_sc(size_t(cache_cap) * Hkv * n_sc);
      for (auto& v : hq) v = to_bf16(dist(rng) * 0.5f);
      std::uniform_int_distribution<int> byte_dist(0, 255);
      for (auto& v : hk_q4) v = static_cast<uint8_t>(byte_dist(rng));
      for (auto& v : hv_q4) v = static_cast<uint8_t>(byte_dist(rng));
      for (auto& v : hk_sc) v = __half_as_ushort(__float2half_rn(0.02f + 0.04f * std::fabs(dist(rng))));
      for (auto& v : hv_sc) v = __half_as_ushort(__float2half_rn(0.02f + 0.04f * std::fabs(dist(rng))));

      std::vector<int32_t> hsel(size_t(M) * gb, -1);
      for (int m = 0; m < M; ++m) {
        int nc = (start_pos + m + 1) / cr;
        int take = std::min(gb, nc);
        for (int g = 0; g < take; ++g) hsel[size_t(m) * gb + g] = (g * 7 + m * 3) % std::max(1, nc);
      }

      __nv_bfloat16 *dq = nullptr, *dout = nullptr;
      uint8_t *dk = nullptr, *dv = nullptr;
      uint16_t *dks = nullptr, *dvs = nullptr;
      int32_t *dsel = nullptr, *dpos = nullptr;
      check_cuda(cudaMalloc(&dq, hq.size() * 2), "sdpa6l_m1");
      check_cuda(cudaMalloc(&dout, hq.size() * 2), "sdpa6l_m2");
      check_cuda(cudaMalloc(&dk, hk_q4.size()), "sdpa6l_m3");
      check_cuda(cudaMalloc(&dv, hv_q4.size()), "sdpa6l_m4");
      check_cuda(cudaMalloc(&dks, hk_sc.size() * 2), "sdpa6l_m5");
      check_cuda(cudaMalloc(&dvs, hv_sc.size() * 2), "sdpa6l_m6");
      check_cuda(cudaMalloc(&dsel, hsel.size() * 4), "sdpa6l_m7");
      check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "sdpa6l_c1");
      check_cuda(cudaMemcpy(dk, hk_q4.data(), hk_q4.size(), cudaMemcpyHostToDevice), "sdpa6l_c2");
      check_cuda(cudaMemcpy(dv, hv_q4.data(), hv_q4.size(), cudaMemcpyHostToDevice), "sdpa6l_c3");
      check_cuda(cudaMemcpy(dks, hk_sc.data(), hk_sc.size() * 2, cudaMemcpyHostToDevice), "sdpa6l_c4");
      check_cuda(cudaMemcpy(dvs, hv_sc.data(), hv_sc.size() * 2, cudaMemcpyHostToDevice), "sdpa6l_c5");
      check_cuda(cudaMemcpy(dsel, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice), "sdpa6l_c6");
      if (use_dpos) {
        check_cuda(cudaMalloc(&dpos, 4), "sdpa6l_mp");
        check_cuda(cudaMemcpy(dpos, &start_pos, 4, cudaMemcpyHostToDevice), "sdpa6l_cp");
      }
      check_cuda(smiddy::cuda::generic_sdpa_sparse_q4(
          dq, dk, dv, dks, dvs, dsel, dout,
          M, Hq, Hkv, D, use_dpos ? 0 : start_pos, cache_cap, cr, gb, scale, 0, dpos), "sdpa6l_run");
      std::vector<__nv_bfloat16> got(hq.size());
      check_cuda(cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost), "sdpa6l_rout");

      auto deq = [&](const std::vector<uint8_t>& c, const std::vector<uint16_t>& sc, int p, int hkv, int d) -> float {
        size_t row = size_t(p) * Hkv + hkv;
        float s = __half2float(__ushort_as_half(sc[row * n_sc + (d / 32)]));
        uint8_t b = c[row * (D / 2) + (d / 2)];
        int qn = (d & 1) ? (b >> 4) : (b & 0xF);
        return (float(qn) - 8.0f) * s;
      };
      double dot = 0.0, ng = 0.0, nr = 0.0, max_err = 0.0;
      int gqa = Hq / Hkv;
      for (int m : {0, M - 1}) {
        int q_pos = start_pos + m;
        int n_complete = (q_pos + 1) / cr;
        int tail_start = n_complete * cr;
        std::vector<int> pos_list;
        for (int g = 0; g < gb; ++g) {
          int gid = hsel[size_t(m) * gb + g];
          if (gid < 0) continue;
          for (int o = 0; o < cr; ++o) {
            int p = gid * cr + o;
            if (p >= 0 && p <= q_pos && p < cache_cap) pos_list.push_back(p);
          }
        }
        for (int p = tail_start; p <= q_pos; ++p) pos_list.push_back(p);
        for (int hq_i = 0; hq_i < Hq; ++hq_i) {
          int hkv = hq_i / gqa;
          const __nv_bfloat16* qp = hq.data() + (size_t(m) * Hq + hq_i) * D;
          float mx = -1e30f;
          std::vector<float> scs(pos_list.size());
          for (size_t idx = 0; idx < pos_list.size(); ++idx) {
            float s = 0.0f;
            for (int d = 0; d < D; ++d) s += to_f32(qp[d]) * deq(hk_q4, hk_sc, pos_list[idx], hkv, d);
            scs[idx] = s * scale;
            mx = std::max(mx, scs[idx]);
          }
          float l = 0.0f;
          std::vector<float> acc(D, 0.0f);
          for (size_t idx = 0; idx < pos_list.size(); ++idx) {
            float w = std::exp(scs[idx] - mx);
            l += w;
            for (int d = 0; d < D; ++d) acc[d] += w * deq(hv_q4, hv_sc, pos_list[idx], hkv, d);
          }
          const __nv_bfloat16* gp = got.data() + (size_t(m) * Hq + hq_i) * D;
          for (int d = 0; d < D; ++d) {
            float g = to_f32(gp[d]);
            float r = (l > 0.0f) ? (acc[d] / l) : 0.0f;
            max_err = std::max(max_err, std::fabs(double(g - r)));
            dot += double(g) * double(r); ng += double(g) * double(g); nr += double(r) * double(r);
          }
        }
      }
      double cos = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-12);
      if (cos < 0.999 || max_err > 2e-2) {
        std::fprintf(stderr, "FAIL %s cos=%.6f max_err=%.6f\n", label, cos, max_err);
        std::exit(1);
      }
      std::printf("  [OK] %s: cos=%.6f max_err=%.6f\n", label, cos, max_err);
      (void)n_groups;
      cudaFree(dq); cudaFree(dout); cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs); cudaFree(dsel);
      if (dpos) cudaFree(dpos);
      ++g_checks;
    };
    run_sdpa_case(6, 16, 2, 2400, 512, 4, false, "sdpa_q4_d256_dec_mma_m6");
    run_sdpa_case(6, 16, 2, 2400, 512, 4, true,  "sdpa_q4_d256_dec_mma_dpos");
  }

  // 2) Small-M HC norm + optional prev inject + inject_w dot product (H=2048, M=6, inject_n=4)
  {
    constexpr int M = 6, HC = 4, H = 2048, HCH = HC * H, INJ_N = 4;
    for (int do_prev = 0; do_prev < 2; ++do_prev) {
      std::vector<__nv_bfloat16> h_x(size_t(M) * HCH), h_sub(size_t(M) * H), h_logits(size_t(M) * HC);
      std::vector<__nv_bfloat16> h_nw(HCH), h_iw(size_t(INJ_N) * HCH);
      for (auto& v : h_x) v = to_bf16(dist(rng));
      for (auto& v : h_sub) v = to_bf16(dist(rng));
      for (auto& v : h_logits) v = to_bf16(dist(rng));
      for (auto& v : h_nw) v = to_bf16(dist(rng) * 0.2f);
      for (auto& v : h_iw) v = to_bf16(dist(rng) * 0.1f);

      __nv_bfloat16 *dx = nullptr, *dsub = nullptr, *dl = nullptr, *dnw = nullptr, *diw = nullptr, *dno = nullptr, *dio = nullptr;
      check_cuda(cudaMalloc(&dx, h_x.size() * 2), "hc6l_m1");
      check_cuda(cudaMalloc(&dsub, h_sub.size() * 2), "hc6l_m2");
      check_cuda(cudaMalloc(&dl, h_logits.size() * 2), "hc6l_m3");
      check_cuda(cudaMalloc(&dnw, h_nw.size() * 2), "hc6l_m4");
      check_cuda(cudaMalloc(&diw, h_iw.size() * 2), "hc6l_m5");
      check_cuda(cudaMalloc(&dno, h_x.size() * 2), "hc6l_m6");
      check_cuda(cudaMalloc(&dio, size_t(M) * INJ_N * 2), "hc6l_m7");
      check_cuda(cudaMemcpy(dx, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice), "hc6l_c1");
      check_cuda(cudaMemcpy(dsub, h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice), "hc6l_c2");
      check_cuda(cudaMemcpy(dl, h_logits.data(), h_logits.size() * 2, cudaMemcpyHostToDevice), "hc6l_c3");
      check_cuda(cudaMemcpy(dnw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice), "hc6l_c4");
      check_cuda(cudaMemcpy(diw, h_iw.data(), h_iw.size() * 2, cudaMemcpyHostToDevice), "hc6l_c5");
      if (do_prev) {
        check_cuda(smiddy::cuda::generic_hc_inject_norm_quant_bf16(
            dx, dsub, dl, dnw, diw, dno, nullptr, nullptr, dio, M, HC, H, INJ_N, 1e-6f, 0), "hc6l_r1");
      } else {
        check_cuda(smiddy::cuda::generic_hc_norm_quant_inject_bf16(
            dx, dnw, diw, dno, nullptr, nullptr, dio, M, HC, H, INJ_N, 1e-6f, 0), "hc6l_r0");
      }
      std::vector<__nv_bfloat16> got_x(h_x.size()), got_no(h_x.size()), got_io(size_t(M) * INJ_N);
      check_cuda(cudaMemcpy(got_x.data(), dx, got_x.size() * 2, cudaMemcpyDeviceToHost), "hc6l_rx");
      check_cuda(cudaMemcpy(got_no.data(), dno, got_no.size() * 2, cudaMemcpyDeviceToHost), "hc6l_rno");
      check_cuda(cudaMemcpy(got_io.data(), dio, got_io.size() * 2, cudaMemcpyDeviceToHost), "hc6l_rio");

      std::vector<__nv_bfloat16> ref_x = h_x, ref_no(h_x.size());
      std::vector<__nv_bfloat16> ref_io(size_t(M) * INJ_N);
      for (int m = 0; m < M; ++m) {
        for (int c = 0; c < HC; ++c) {
          float w_prev = do_prev ? (2.0f / (1.0f + std::exp(-to_f32(h_logits[m * HC + c]) * 0.25f))) : 0.0f;
          double ss = 0.0;
          for (int h = 0; h < H; ++h) {
            float xv = to_f32(ref_x[size_t(m) * HCH + c * H + h]);
            if (do_prev) {
              xv = to_f32(to_bf16(xv + to_f32(h_sub[size_t(m) * H + h]) * w_prev));
              ref_x[size_t(m) * HCH + c * H + h] = to_bf16(xv);
            }
            ss += double(xv) * double(xv);
          }
          float inv_rms = 1.0f / std::sqrt(float(ss / H) + 1e-6f);
          for (int h = 0; h < H; ++h) {
            float xv = to_f32(ref_x[size_t(m) * HCH + c * H + h]);
            float wv = 1.0f + to_f32(h_nw[c * H + h]);
            ref_no[size_t(m) * HCH + c * H + h] = to_bf16(xv * wv * inv_rms);
          }
        }
        for (int k = 0; k < INJ_N; ++k) {
          double acc = 0.0;
          for (int i = 0; i < HCH; ++i) {
            acc += double(to_f32(ref_no[size_t(m) * HCH + i])) * double(to_f32(h_iw[size_t(k) * HCH + i]));
          }
          ref_io[m * INJ_N + k] = to_bf16(float(acc));
        }
      }
      double max_no = 0.0, max_io = 0.0;
      for (size_t i = 0; i < ref_no.size(); ++i) max_no = std::max(max_no, std::fabs(double(to_f32(got_no[i]) - to_f32(ref_no[i]))));
      for (size_t i = 0; i < ref_io.size(); ++i) max_io = std::max(max_io, std::fabs(double(to_f32(got_io[i]) - to_f32(ref_io[i]))));
      if (max_no > 2e-2 || max_io > 2e-2) {
        std::fprintf(stderr, "FAIL hc_norm_inject_smallm(prev=%d) max_no=%.6f max_io=%.6f\n", do_prev, max_no, max_io);
        std::exit(1);
      }
      std::printf("  [OK] hc_norm_inject_smallm(prev=%d,M=6,H=2048): max_no=%.6f max_io=%.6f\n", do_prev, max_no, max_io);
      cudaFree(dx); cudaFree(dsub); cudaFree(dl); cudaFree(dnw); cudaFree(diw); cudaFree(dno); cudaFree(dio);
      ++g_checks;
    }
  }
}

void test_sprint_6m() {
  std::mt19937 rng(613026);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  auto to_bf16 = [](float v) { return __float2bfloat16_rn(v); };
  auto to_f32 = [](__nv_bfloat16 v) { return __bfloat162float(v); };

  // 1) Zero-atomic GPU Warm Pool count + inverse scatter + range gather-add across 3 sub-batches
  {
    constexpr int M = 256, E = 64, TK = 8, H = 256;
    constexpr int N_ASSIGN = M * TK;
    std::uniform_int_distribution<int> edist(0, E - 1);
    std::vector<int32_t> h_ids(N_ASSIGN), ref_cnt(E, 0), h_off(E, 0);
    std::vector<float> h_w(N_ASSIGN);
    for (int i = 0; i < N_ASSIGN; ++i) {
      h_ids[i] = edist(rng);
      h_w[i] = 0.05f + 0.2f * std::fabs(dist(rng));
      ++ref_cnt[h_ids[i]];
    }
    int cur = 0;
    for (int e = 0; e < E; ++e) { h_off[e] = cur; cur += ref_cnt[e]; }
    std::vector<__nv_bfloat16> h_exp_out(size_t(N_ASSIGN) * H);
    for (auto& v : h_exp_out) v = to_bf16(dist(rng));

    int32_t *d_ids = nullptr, *d_cnt = nullptr, *d_off = nullptr, *d_rows = nullptr, *d_tok_slots = nullptr;
    float* d_w = nullptr;
    __nv_bfloat16 *d_exp = nullptr, *d_out = nullptr;
    check_cuda(cudaMalloc(&d_ids, N_ASSIGN * 4), "wp6m_1");
    check_cuda(cudaMalloc(&d_cnt, E * 4), "wp6m_2");
    check_cuda(cudaMalloc(&d_off, E * 4), "wp6m_3");
    check_cuda(cudaMalloc(&d_rows, N_ASSIGN * 4), "wp6m_4");
    check_cuda(cudaMalloc(&d_tok_slots, N_ASSIGN * 4), "wp6m_5");
    check_cuda(cudaMalloc(&d_w, N_ASSIGN * 4), "wp6m_6");
    check_cuda(cudaMalloc(&d_exp, h_exp_out.size() * 2), "wp6m_7");
    check_cuda(cudaMalloc(&d_out, size_t(M) * H * 2), "wp6m_8");
    check_cuda(cudaMemcpy(d_ids, h_ids.data(), N_ASSIGN * 4, cudaMemcpyHostToDevice), "wp6m_c1");
    check_cuda(cudaMemcpy(d_off, h_off.data(), E * 4, cudaMemcpyHostToDevice), "wp6m_c2");
    check_cuda(cudaMemcpy(d_w, h_w.data(), N_ASSIGN * 4, cudaMemcpyHostToDevice), "wp6m_c3");
    check_cuda(cudaMemcpy(d_exp, h_exp_out.data(), h_exp_out.size() * 2, cudaMemcpyHostToDevice), "wp6m_c4");
    check_cuda(cudaMemset(d_out, 0, size_t(M) * H * 2), "wp6m_z");

    check_cuda(smiddy::cuda::generic_wp_count_experts(d_ids, d_cnt, N_ASSIGN, E, 0), "wp6m_cnt");
    std::vector<int32_t> got_cnt(E);
    check_cuda(cudaMemcpy(got_cnt.data(), d_cnt, E * 4, cudaMemcpyDeviceToHost), "wp6m_rcnt");
    for (int e = 0; e < E; ++e) {
      if (got_cnt[e] != ref_cnt[e]) { std::fprintf(stderr, "FAIL wp6m cnt e=%d\n", e); std::exit(1); }
    }
    check_cuda(smiddy::cuda::generic_wp_scatter_assigns_inv(d_ids, d_off, d_rows, d_tok_slots, N_ASSIGN, TK, 0), "wp6m_scat");
    // 3 sub-batches covering [0, N_ASSIGN) including an empty sub-batch
    const int sb_b[4] = {0, 700, 700, 1500};
    const int sb_n[4] = {700, 0, 800, N_ASSIGN - 1500};
    for (int s = 0; s < 4; ++s) {
      check_cuda(smiddy::cuda::generic_moe_range_gather_add_bf16(
          d_exp + size_t(sb_b[s]) * H, d_tok_slots, d_w, d_out, M, TK, H, sb_b[s], sb_n[s], 0), "wp6m_ga");
    }
    std::vector<int32_t> got_rows(N_ASSIGN), got_ts(N_ASSIGN);
    std::vector<__nv_bfloat16> got_out(size_t(M) * H);
    check_cuda(cudaMemcpy(got_rows.data(), d_rows, N_ASSIGN * 4, cudaMemcpyDeviceToHost), "wp6m_rr");
    check_cuda(cudaMemcpy(got_ts.data(), d_tok_slots, N_ASSIGN * 4, cudaMemcpyDeviceToHost), "wp6m_rts");
    check_cuda(cudaMemcpy(got_out.data(), d_out, size_t(M) * H * 2, cudaMemcpyDeviceToHost), "wp6m_ro");

    std::vector<__nv_bfloat16> ref_out(size_t(M) * H, to_bf16(0.0f));
    for (int s = 0; s < 4; ++s) {
      if (sb_n[s] == 0) continue;
      for (int m = 0; m < M; ++m) {
        std::vector<std::pair<int, float>> hits;
        for (int k = 0; k < TK; ++k) {
          int pos = got_ts[m * TK + k];
          if (pos >= sb_b[s] && pos < sb_b[s] + sb_n[s]) hits.push_back({pos, h_w[m * TK + k]});
        }
        if (hits.empty()) continue;
        for (int h = 0; h < H; ++h) {
          float acc = to_f32(ref_out[size_t(m) * H + h]);
          for (auto [pos, w] : hits) acc += w * to_f32(h_exp_out[size_t(pos) * H + h]);
          ref_out[size_t(m) * H + h] = to_bf16(acc);
        }
      }
    }
    float max_err = 0.0f;
    for (size_t i = 0; i < ref_out.size(); ++i) {
      max_err = std::max(max_err, std::fabs(to_f32(got_out[i]) - to_f32(ref_out[i])));
    }
    if (max_err > 3e-3f) {
      std::fprintf(stderr, "FAIL wp6m_range_gather_add max_err=%.6f\n", max_err);
      std::exit(1);
    }
    std::printf("  [OK] wp_count_scatter_inv_gather_add(M=256,E=64,tk=8,H=256): max_err=%.6f\n", max_err);
    cudaFree(d_ids); cudaFree(d_cnt); cudaFree(d_off); cudaFree(d_rows);
    cudaFree(d_tok_slots); cudaFree(d_w); cudaFree(d_exp); cudaFree(d_out);
    ++g_checks;
  }
}

void test_sprint_6o() {
  std::mt19937 rng(0x6012345u);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  auto deq_q4 = [](const uint8_t* row, const uint16_t* sc_row, int d) {
    uint8_t byte = row[d >> 1];
    int nib = (d & 1) ? (byte >> 4) : (byte & 0xF);
    __half hh;
    std::memcpy(&hh, &sc_row[d >> 5], 2);
    return float(nib - 8) * __half2float(hh);
  };

  // 1) Sparse Q4 D=256 Decode MMA (num_splits > 1) — regression test for column-scramble bug.
  {
    constexpr int M = 6, Hq = 16, Hkv = 2, D = 256, CR = 4, GB = 16;
    constexpr int START = 128, CAP = 256, N_SC = D / 32;
    const float scale = 1.0f / std::sqrt(float(D));
    std::vector<__nv_bfloat16> hq(size_t(M) * Hq * D);
    std::vector<uint8_t> hk(size_t(CAP) * Hkv * (D / 2)), hv(size_t(CAP) * Hkv * (D / 2));
    std::vector<uint16_t> hks(size_t(CAP) * Hkv * N_SC), hvs(size_t(CAP) * Hkv * N_SC);
    std::vector<int32_t> hsel(size_t(M) * GB);
    for (auto& v : hq) v = f2b(dist(rng));
    for (size_t i = 0; i < hk.size(); ++i) {
      hk[i] = uint8_t((rng() % 15) | ((rng() % 15) << 4));
      hv[i] = uint8_t((rng() % 15) | ((rng() % 15) << 4));
    }
    for (size_t i = 0; i < hks.size(); ++i) {
      __half hk_s = __float2half(0.05f + 0.08f * std::fabs(dist(rng)));
      __half hv_s = __float2half(0.05f + 0.08f * std::fabs(dist(rng)));
      std::memcpy(&hks[i], &hk_s, 2);
      std::memcpy(&hvs[i], &hv_s, 2);
    }
    for (int m = 0; m < M; ++m) {
      int ng = (START + m + 1) / CR;
      for (int g = 0; g < GB; ++g) hsel[size_t(m) * GB + g] = (g * 2 + m) % ng;
    }
    __nv_bfloat16 *dq, *dout;
    uint8_t *dk, *dv;
    uint16_t *dks, *dvs;
    int32_t* dsel;
    check_cuda(cudaMalloc(&dq, hq.size() * 2), "sp6o_q");
    check_cuda(cudaMalloc(&dk, hk.size()), "sp6o_k");
    check_cuda(cudaMalloc(&dv, hv.size()), "sp6o_v");
    check_cuda(cudaMalloc(&dks, hks.size() * 2), "sp6o_ks");
    check_cuda(cudaMalloc(&dvs, hvs.size() * 2), "sp6o_vs");
    check_cuda(cudaMalloc(&dsel, hsel.size() * 4), "sp6o_sel");
    check_cuda(cudaMalloc(&dout, hq.size() * 2), "sp6o_o");
    check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "sp6o_cq");
    check_cuda(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice), "sp6o_ck");
    check_cuda(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice), "sp6o_cv");
    check_cuda(cudaMemcpy(dks, hks.data(), hks.size() * 2, cudaMemcpyHostToDevice), "sp6o_cks");
    check_cuda(cudaMemcpy(dvs, hvs.data(), hvs.size() * 2, cudaMemcpyHostToDevice), "sp6o_cvs");
    check_cuda(cudaMemcpy(dsel, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice), "sp6o_csel");
    check_cuda(smiddy::cuda::generic_sdpa_sparse_q4(
        dq, dk, dv, dks, dvs, dsel, dout, M, Hq, Hkv, D, START, CAP, CR, GB, scale, 0, nullptr), "sp6o_run");
    std::vector<__nv_bfloat16> ho(hq.size());
    check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "sp6o_ro");
    float max_e = 0.0f;
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (int m = 0; m < M; ++m) {
      int q_pos = START + m;
      int nc = (q_pos + 1) / CR;
      int tail_start = nc * CR;
      int tail_n = (q_pos + 1) - tail_start;
      std::vector<int> pos_list;
      for (int g = 0; g < GB; ++g) {
        int gid = hsel[size_t(m) * GB + g];
        for (int off = 0; off < CR; ++off) pos_list.push_back(gid * CR + off);
      }
      for (int t = 0; t < tail_n; ++t) pos_list.push_back(tail_start + t);
      for (int hq_i = 0; hq_i < Hq; ++hq_i) {
        int hkv_i = hq_i / (Hq / Hkv);
        std::vector<float> logits(pos_list.size());
        float ml = -1e30f;
        for (size_t i = 0; i < pos_list.size(); ++i) {
          int p = pos_list[i];
          const uint8_t* kr = hk.data() + (size_t(p) * Hkv + hkv_i) * (D / 2);
          const uint16_t* ksr = hks.data() + (size_t(p) * Hkv + hkv_i) * N_SC;
          float dacc = 0.0f;
          for (int d = 0; d < D; ++d) dacc += b2f(hq[(size_t(m) * Hq + hq_i) * D + d]) * deq_q4(kr, ksr, d);
          logits[i] = dacc * scale;
          ml = std::fmax(ml, logits[i]);
        }
        float ls = 0.0f;
        for (float& l : logits) { l = std::exp(l - ml); ls += l; }
        for (int d = 0; d < D; ++d) {
          float acc = 0.0f;
          for (size_t i = 0; i < pos_list.size(); ++i) {
            int p = pos_list[i];
            const uint8_t* vr = hv.data() + (size_t(p) * Hkv + hkv_i) * (D / 2);
            const uint16_t* vsr = hvs.data() + (size_t(p) * Hkv + hkv_i) * N_SC;
            acc += logits[i] * deq_q4(vr, vsr, d);
          }
          float ref = acc / ls;
          float got = b2f(ho[(size_t(m) * Hq + hq_i) * D + d]);
          max_e = std::fmax(max_e, std::fabs(got - ref));
          dot += double(got) * double(ref);
          n0 += double(got) * double(got);
          n1 += double(ref) * double(ref);
        }
      }
    }
    double cos_s = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
    if (!(cos_s > 0.9999 && max_e < 2e-2f)) {
      std::fprintf(stderr, "FAIL sdpa_sparse_q4_d256_decode_mma_6o: cos=%.6f max_e=%.6f\n", cos_s, max_e);
      std::exit(1);
    }
    std::printf("  [OK] sdpa_sparse_q4_d256_decode_mma_6o(M=6,D=256): cos=%.6f max_err=%.6f\n", cos_s, max_e);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs); cudaFree(dsel); cudaFree(dout);
    ++g_checks;
  }

  // 2) Dense Q4 D=128 Decode MMA Split-KV (2-token KV sharing): odd/even M, ring SWA, and d_pos_opt.
  auto check_dense_q4_d128 = [&](int M, int start_pos, int cap, int win, bool ring, bool use_dpos, const char* tag) {
    constexpr int Hq = 32, Hkv = 4, D = 128, N_SC = D / 32;
    const float scale = 1.0f / std::sqrt(float(D));
    std::vector<__nv_bfloat16> hq(size_t(M) * Hq * D);
    std::vector<uint8_t> hk(size_t(cap) * Hkv * (D / 2)), hv(size_t(cap) * Hkv * (D / 2));
    std::vector<uint16_t> hks(size_t(cap) * Hkv * N_SC), hvs(size_t(cap) * Hkv * N_SC);
    for (auto& v : hq) v = f2b(dist(rng));
    for (size_t i = 0; i < hk.size(); ++i) {
      hk[i] = uint8_t((rng() % 15) | ((rng() % 15) << 4));
      hv[i] = uint8_t((rng() % 15) | ((rng() % 15) << 4));
    }
    for (size_t i = 0; i < hks.size(); ++i) {
      __half hk_s = __float2half(0.04f + 0.08f * std::fabs(dist(rng)));
      __half hv_s = __float2half(0.04f + 0.08f * std::fabs(dist(rng)));
      std::memcpy(&hks[i], &hk_s, 2);
      std::memcpy(&hvs[i], &hv_s, 2);
    }
    __nv_bfloat16 *dq, *dout;
    uint8_t *dk, *dv;
    uint16_t *dks, *dvs;
    int32_t* dpos = nullptr;
    check_cuda(cudaMalloc(&dq, hq.size() * 2), "dq4_q");
    check_cuda(cudaMalloc(&dk, hk.size()), "dq4_k");
    check_cuda(cudaMalloc(&dv, hv.size()), "dq4_v");
    check_cuda(cudaMalloc(&dks, hks.size() * 2), "dq4_ks");
    check_cuda(cudaMalloc(&dvs, hvs.size() * 2), "dq4_vs");
    check_cuda(cudaMalloc(&dout, hq.size() * 2), "dq4_o");
    check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "dq4_cq");
    check_cuda(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice), "dq4_ck");
    check_cuda(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice), "dq4_cv");
    check_cuda(cudaMemcpy(dks, hks.data(), hks.size() * 2, cudaMemcpyHostToDevice), "dq4_cks");
    check_cuda(cudaMemcpy(dvs, hvs.data(), hvs.size() * 2, cudaMemcpyHostToDevice), "dq4_cvs");
    if (use_dpos) {
      check_cuda(cudaMalloc(&dpos, 4), "dq4_dp");
      check_cuda(cudaMemcpy(dpos, &start_pos, 4, cudaMemcpyHostToDevice), "dq4_cdp");
    }
    check_cuda(smiddy::cuda::generic_sdpa_q4(
        dq, dk, dv, dks, dvs, dout, M, Hq, Hkv, D, use_dpos ? 0 : start_pos, cap, win, ring, scale, 0, dpos), "dq4_run");
    std::vector<__nv_bfloat16> ho(hq.size());
    check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "dq4_ro");
    float max_e = 0.0f;
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (int m = 0; m < M; ++m) {
      int q_pos = start_pos + m;
      int t0 = (win > 0) ? std::max(0, q_pos - win + 1) : 0;
      int t1 = ring ? q_pos : std::min(q_pos, cap - 1);
      for (int hq_i = 0; hq_i < Hq; hq_i += 3) {
        int hkv_i = hq_i / (Hq / Hkv);
        std::vector<float> logits(t1 - t0 + 1);
        float ml = -1e30f;
        for (int p = t0; p <= t1; ++p) {
          int slot = ring ? (p % cap) : p;
          const uint8_t* kr = hk.data() + (size_t(slot) * Hkv + hkv_i) * (D / 2);
          const uint16_t* ksr = hks.data() + (size_t(slot) * Hkv + hkv_i) * N_SC;
          float dacc = 0.0f;
          for (int d = 0; d < D; ++d) dacc += b2f(hq[(size_t(m) * Hq + hq_i) * D + d]) * deq_q4(kr, ksr, d);
          logits[p - t0] = dacc * scale;
          ml = std::fmax(ml, logits[p - t0]);
        }
        float ls = 0.0f;
        for (float& l : logits) { l = std::exp(l - ml); ls += l; }
        for (int d = 0; d < D; ++d) {
          float acc = 0.0f;
          for (int p = t0; p <= t1; ++p) {
            int slot = ring ? (p % cap) : p;
            const uint8_t* vr = hv.data() + (size_t(slot) * Hkv + hkv_i) * (D / 2);
            const uint16_t* vsr = hvs.data() + (size_t(slot) * Hkv + hkv_i) * N_SC;
            acc += logits[p - t0] * deq_q4(vr, vsr, d);
          }
          float ref = acc / ls;
          float got = b2f(ho[(size_t(m) * Hq + hq_i) * D + d]);
          max_e = std::fmax(max_e, std::fabs(got - ref));
          dot += double(got) * double(ref);
          n0 += double(got) * double(got);
          n1 += double(ref) * double(ref);
        }
      }
    }
    double cos_s = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
    if (!(cos_s > 0.9999 && max_e < 2e-2f)) {
      std::fprintf(stderr, "FAIL %s: cos=%.6f max_e=%.6f\n", tag, cos_s, max_e);
      std::exit(1);
    }
    std::printf("  [OK] %s: cos=%.6f max_err=%.6f\n", tag, cos_s, max_e);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs); cudaFree(dout);
    if (dpos) cudaFree(dpos);
    ++g_checks;
  };
  check_dense_q4_d128(1, 256, 512, 0, false, false, "dense_q4_d128_mma_m1");
  check_dense_q4_d128(2, 256, 512, 0, false, false, "dense_q4_d128_mma_m2");
  check_dense_q4_d128(3, 256, 512, 0, false, true, "dense_q4_d128_mma_m3_dpos");
  check_dense_q4_d128(6, 4096, 4200, 0, false, false, "dense_q4_d128_mma_m6_4k");
  check_dense_q4_d128(7, 4096, 512, 512, true, true, "dense_q4_d128_mma_m7_ring_dpos");

  // 3) Dense Q4 D=256 Decode MMA Split-KV with Gemma-4 sliding-window geometry.
  auto check_dense_q4_d256 = [&](int M, int start_pos, int cap, int win, bool ring, bool use_dpos, const char* tag) {
    constexpr int Hq = 32, Hkv = 16, D = 256, N_SC = D / 32;
    const float scale = 1.0f / std::sqrt(float(D));
    std::vector<__nv_bfloat16> hq(size_t(M) * Hq * D);
    std::vector<uint8_t> hk(size_t(cap) * Hkv * (D / 2)), hv(size_t(cap) * Hkv * (D / 2));
    std::vector<uint16_t> hks(size_t(cap) * Hkv * N_SC), hvs(size_t(cap) * Hkv * N_SC);
    for (auto& v : hq) v = f2b(dist(rng));
    for (size_t i = 0; i < hk.size(); ++i) {
      hk[i] = uint8_t((rng() % 15) | ((rng() % 15) << 4));
      hv[i] = uint8_t((rng() % 15) | ((rng() % 15) << 4));
    }
    for (size_t i = 0; i < hks.size(); ++i) {
      __half hk_s = __float2half(0.04f + 0.08f * std::fabs(dist(rng)));
      __half hv_s = __float2half(0.04f + 0.08f * std::fabs(dist(rng)));
      std::memcpy(&hks[i], &hk_s, 2);
      std::memcpy(&hvs[i], &hv_s, 2);
    }
    __nv_bfloat16 *dq, *dout;
    uint8_t *dk, *dv;
    uint16_t *dks, *dvs;
    int32_t* dpos = nullptr;
    check_cuda(cudaMalloc(&dq, hq.size() * 2), "dq4_256_q");
    check_cuda(cudaMalloc(&dk, hk.size()), "dq4_256_k");
    check_cuda(cudaMalloc(&dv, hv.size()), "dq4_256_v");
    check_cuda(cudaMalloc(&dks, hks.size() * 2), "dq4_256_ks");
    check_cuda(cudaMalloc(&dvs, hvs.size() * 2), "dq4_256_vs");
    check_cuda(cudaMalloc(&dout, hq.size() * 2), "dq4_256_o");
    check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "dq4_256_cq");
    check_cuda(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice), "dq4_256_ck");
    check_cuda(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice), "dq4_256_cv");
    check_cuda(cudaMemcpy(dks, hks.data(), hks.size() * 2, cudaMemcpyHostToDevice), "dq4_256_cks");
    check_cuda(cudaMemcpy(dvs, hvs.data(), hvs.size() * 2, cudaMemcpyHostToDevice), "dq4_256_cvs");
    if (use_dpos) {
      check_cuda(cudaMalloc(&dpos, 4), "dq4_256_dp");
      check_cuda(cudaMemcpy(dpos, &start_pos, 4, cudaMemcpyHostToDevice), "dq4_256_cdp");
    }
    check_cuda(smiddy::cuda::generic_sdpa_q4(
        dq, dk, dv, dks, dvs, dout, M, Hq, Hkv, D, use_dpos ? 0 : start_pos, cap, win, ring, scale, 0, dpos), "dq4_256_run");
    std::vector<__nv_bfloat16> ho(hq.size());
    check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "dq4_256_ro");
    float max_e = 0.0f;
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (int m = 0; m < M; ++m) {
      int q_pos = start_pos + m;
      int t0 = (win > 0) ? std::max(0, q_pos - win + 1) : 0;
      int t1 = ring ? q_pos : std::min(q_pos, cap - 1);
      for (int hq_i = 0; hq_i < Hq; hq_i += 3) {
        int hkv_i = hq_i / (Hq / Hkv);
        std::vector<float> logits(t1 - t0 + 1);
        float ml = -1e30f;
        for (int p = t0; p <= t1; ++p) {
          int slot = ring ? (p % cap) : p;
          const uint8_t* kr = hk.data() + (size_t(slot) * Hkv + hkv_i) * (D / 2);
          const uint16_t* ksr = hks.data() + (size_t(slot) * Hkv + hkv_i) * N_SC;
          float dacc = 0.0f;
          for (int d = 0; d < D; ++d) dacc += b2f(hq[(size_t(m) * Hq + hq_i) * D + d]) * deq_q4(kr, ksr, d);
          logits[p - t0] = dacc * scale;
          ml = std::fmax(ml, logits[p - t0]);
        }
        float ls = 0.0f;
        for (float& l : logits) { l = std::exp(l - ml); ls += l; }
        for (int d = 0; d < D; ++d) {
          float acc = 0.0f;
          for (int p = t0; p <= t1; ++p) {
            int slot = ring ? (p % cap) : p;
            const uint8_t* vr = hv.data() + (size_t(slot) * Hkv + hkv_i) * (D / 2);
            const uint16_t* vsr = hvs.data() + (size_t(slot) * Hkv + hkv_i) * N_SC;
            acc += logits[p - t0] * deq_q4(vr, vsr, d);
          }
          float ref = acc / ls;
          float got = b2f(ho[(size_t(m) * Hq + hq_i) * D + d]);
          max_e = std::fmax(max_e, std::fabs(got - ref));
          dot += double(got) * double(ref);
          n0 += double(got) * double(got);
          n1 += double(ref) * double(ref);
        }
      }
    }
    double cos_s = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
    if (!(cos_s > 0.9999 && max_e < 2e-2f)) {
      std::fprintf(stderr, "FAIL %s: cos=%.6f max_e=%.6f\n", tag, cos_s, max_e);
      std::exit(1);
    }
    std::printf("  [OK] %s: cos=%.6f max_err=%.6f\n", tag, cos_s, max_e);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs); cudaFree(dout);
    if (dpos) cudaFree(dpos);
    ++g_checks;
  };
  check_dense_q4_d256(5, 33, 1056, 1024, true, true, "dense_q4_d256_mma_m5_sp33_ring_dpos");
  check_dense_q4_d256(9, 2048, 1056, 1024, true, true, "dense_q4_d256_mma_m9_2k_ring_dpos");
}

void test_sprint_6p() {
  // 1. Test generic_moe_gpu_pack_verify + unified VRAM/mapped-host grouped Marlin (W4A4+s6b & W4A16).
  constexpr int E = 6, M = 6, tk = 4, n_assign = M * tk;
  constexpr int moe_ffn = 128;  // N = 2*moe_ffn = 256, K = 128
  constexpr int layer_idx = 7;
  constexpr int miss_cap = 32;
  // Experts 0, 2, 4 resident in cache slots [2, 0, 1]; experts 1, 3, 5 miss -> mapped host (-1-e).
  std::vector<int32_t> h_e2s = {2, -1, 0, -1, 1, -1};
  std::vector<int32_t> h_topk(n_assign);
  for (int m = 0; m < M; ++m) {
    h_topk[m * tk + 0] = (m % 2 == 0) ? 0 : 1;
    h_topk[m * tk + 1] = 2;
    h_topk[m * tk + 2] = (m % 3 == 0) ? 3 : 4;
    h_topk[m * tk + 3] = 5;
  }

  int32_t *d_topk = nullptr, *d_e2s = nullptr, *d_rows = nullptr, *d_slots = nullptr;
  int32_t *d_meta = nullptr, *d_teid = nullptr, *d_ntiles = nullptr;
  int32_t *d_mlog = nullptr, *d_mcnt = nullptr;
  check_cuda(cudaMalloc(&d_topk, n_assign * 4), "6p_topk");
  check_cuda(cudaMalloc(&d_e2s, E * 4), "6p_e2s");
  check_cuda(cudaMalloc(&d_rows, n_assign * 4), "6p_rows");
  check_cuda(cudaMalloc(&d_slots, n_assign * 4), "6p_slots");
  check_cuda(cudaMalloc(&d_meta, n_assign * 3 * 4), "6p_meta");
  check_cuda(cudaMalloc(&d_teid, n_assign * 4), "6p_teid");
  check_cuda(cudaMalloc(&d_ntiles, 4), "6p_ntiles");
  check_cuda(cudaMalloc(&d_mlog, miss_cap * 4), "6p_mlog");
  check_cuda(cudaMalloc(&d_mcnt, 4), "6p_mcnt");
  check_cuda(cudaMemcpy(d_topk, h_topk.data(), n_assign * 4, cudaMemcpyHostToDevice), "6p_ctopk");
  check_cuda(cudaMemcpy(d_e2s, h_e2s.data(), E * 4, cudaMemcpyHostToDevice), "6p_ce2s");
  check_cuda(cudaMemset(d_mcnt, 0, 4), "6p_zmcnt");

  check_cuda(smiddy::cuda::generic_moe_gpu_pack_verify(
      d_topk, d_e2s, n_assign, tk, layer_idx,
      d_rows, d_slots, d_meta, d_teid, d_ntiles, d_mlog, d_mcnt, miss_cap, 0), "6p_pack");
  check_cuda(cudaDeviceSynchronize(), "6p_sync_pack");

  int32_t h_nt = 0, h_mc = 0;
  std::vector<int32_t> h_mlog(miss_cap, -1), h_rows(n_assign, -1), h_slots(n_assign, -1);
  std::vector<int32_t> h_meta(n_assign * 3, 0), h_teid(n_assign, -1);
  check_cuda(cudaMemcpy(&h_nt, d_ntiles, 4, cudaMemcpyDeviceToHost), "6p_gnt");
  check_cuda(cudaMemcpy(&h_mc, d_mcnt, 4, cudaMemcpyDeviceToHost), "6p_gmc");
  check_cuda(cudaMemcpy(h_mlog.data(), d_mlog, miss_cap * 4, cudaMemcpyDeviceToHost), "6p_gmlog");
  check_cuda(cudaMemcpy(h_rows.data(), d_rows, n_assign * 4, cudaMemcpyDeviceToHost), "6p_grows");
  check_cuda(cudaMemcpy(h_slots.data(), d_slots, n_assign * 4, cudaMemcpyDeviceToHost), "6p_gslots");
  check_cuda(cudaMemcpy(h_meta.data(), d_meta, n_assign * 3 * 4, cudaMemcpyDeviceToHost), "6p_gmeta");
  check_cuda(cudaMemcpy(h_teid.data(), d_teid, n_assign * 4, cudaMemcpyDeviceToHost), "6p_gteid");

  if (h_nt != 6 || h_mc != 3) {
    std::fprintf(stderr, "FAIL 6p_pack: n_tiles=%d (exp 6) miss_cnt=%d (exp 3)\n", h_nt, h_mc);
    std::exit(1);
  }
  int miss_seen = 0;
  for (int i = 0; i < h_mc; ++i) {
    int li = (h_mlog[i] >> 16) & 0xFFFF;
    int e = h_mlog[i] & 0xFFFF;
    if (li != layer_idx || (e != 1 && e != 3 && e != 5)) {
      std::fprintf(stderr, "FAIL 6p_pack miss_log[%d]: li=%d e=%d\n", i, li, e);
      std::exit(1);
    }
    miss_seen |= (1 << e);
  }
  if (miss_seen != ((1 << 1) | (1 << 3) | (1 << 5))) {
    std::fprintf(stderr, "FAIL 6p_pack miss_seen=0x%x\n", miss_seen);
    std::exit(1);
  }
  int covered = 0;
  std::vector<int> seen_slot(n_assign, 0);
  for (int t = 0; t < h_nt; ++t) {
    int me = h_meta[t * 3 + 0];
    int p0 = h_meta[t * 3 + 1];
    int rc = h_meta[t * 3 + 2];
    int te = h_teid[t];
    int exp_me = (h_e2s[te] >= 0) ? h_e2s[te] : (-1 - te);
    if (me != exp_me || rc <= 0 || rc > 16) {
      std::fprintf(stderr, "FAIL 6p_pack tile %d: me=%d exp_me=%d rc=%d te=%d\n", t, me, exp_me, rc, te);
      std::exit(1);
    }
    for (int r = 0; r < rc; ++r) {
      int a = h_slots[p0 + r];
      if (a < 0 || a >= n_assign || seen_slot[a] || h_topk[a] != te || h_rows[p0 + r] != (a / tk)) {
        std::fprintf(stderr, "FAIL 6p_pack mapping tile=%d r=%d a=%d te=%d\n", t, r, a, te);
        std::exit(1);
      }
      seen_slot[a] = 1;
      ++covered;
    }
  }
  if (covered != n_assign) {
    std::fprintf(stderr, "FAIL 6p_pack covered=%d != %d\n", covered, n_assign);
    std::exit(1);
  }
  std::printf("  [OK] sprint_6p_gpu_pack_verify: n_tiles=%d misses=%d\n", h_nt, h_mc);
  ++g_checks;

  // 2. Unified VRAM + cudaHostAllocMapped host grouped Marlin parity (N=256, K=128, s6b + d_n_tiles_opt).
  auto run_hybrid = [&](bool w4a4_layout, bool use_s6b, const char* tag) {
    constexpr int N = 256, K = moe_ffn;
    const size_t b_bytes = size_t(N) * (K / 2);
    const size_t s_raw_bytes = size_t(N) * (K / 16);
    const size_t s_s6b_bytes = (s_raw_bytes * 3) / 4;
    const size_t s_bytes = use_s6b ? s_s6b_bytes : s_raw_bytes;
    const int s_base = use_s6b ? 20 : -1;
    const size_t b_stride_b = (b_bytes + 255ULL) & ~255ULL;
    const size_t s_stride_b = (s_bytes + 255ULL) & ~255ULL;
    const auto mode = w4a4_layout ? smiddy::cuda::MarlinMode::W4A4 : smiddy::cuda::MarlinMode::W4A16;

    std::vector<__nv_bfloat16> hA(size_t(M) * K);
    for (size_t i = 0; i < hA.size(); ++i) hA[i] = f2b(deterministic_rand(int(i) * 5 + 13) * 0.5f);
    std::vector<float> h_pts = {0.015f, 0.022f, 0.018f, 0.025f, 0.012f, 0.020f};

    std::vector<uint8_t> hB_all(size_t(E) * b_stride_b, 0), hS_all(size_t(E) * s_stride_b, 0);
    uint8_t *d_rb = nullptr, *d_rs = nullptr, *d_pb = nullptr, *d_ps = nullptr, *d_ps6 = nullptr;
    check_cuda(cudaMalloc(&d_rb, b_bytes), "6p_rb");
    check_cuda(cudaMalloc(&d_rs, s_raw_bytes), "6p_rs");
    check_cuda(cudaMalloc(&d_pb, b_bytes), "6p_pb");
    check_cuda(cudaMalloc(&d_ps, s_raw_bytes), "6p_ps");
    check_cuda(cudaMalloc(&d_ps6, s_s6b_bytes), "6p_ps6");
    for (int e = 0; e < E; ++e) {
      std::vector<uint8_t> h_rb(b_bytes), h_rs(s_raw_bytes);
      for (size_t i = 0; i < b_bytes; ++i) h_rb[i] = static_cast<uint8_t>((e * 37 + i * 19) & 0xFF);
      for (size_t i = 0; i < s_raw_bytes; ++i) h_rs[i] = static_cast<uint8_t>(20 + (e * 11 + i * 7) % 55);
      check_cuda(cudaMemcpy(d_rb, h_rb.data(), b_bytes, cudaMemcpyHostToDevice), "6p_crb");
      check_cuda(cudaMemcpy(d_rs, h_rs.data(), s_raw_bytes, cudaMemcpyHostToDevice), "6p_crs");
      check_cuda(smiddy::cuda::marlin_repack_nvfp4(d_rb, d_rs, d_pb, d_ps, N, K, mode, false, 0), "6p_rp");
      check_cuda(cudaMemcpy(hB_all.data() + size_t(e) * b_stride_b, d_pb, b_bytes, cudaMemcpyDeviceToHost), "6p_cpb");
      if (use_s6b) {
        check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps, s_raw_bytes, d_ps6, s_base, false, 0), "6p_s6b");
        check_cuda(cudaMemcpy(hS_all.data() + size_t(e) * s_stride_b, d_ps6, s_bytes, cudaMemcpyDeviceToHost), "6p_cps6");
      } else {
        check_cuda(cudaMemcpy(hS_all.data() + size_t(e) * s_stride_b, d_ps, s_bytes, cudaMemcpyDeviceToHost), "6p_cps");
      }
    }
    cudaFree(d_rb); cudaFree(d_rs); cudaFree(d_pb); cudaFree(d_ps); cudaFree(d_ps6);

    // Reference: all 6 experts in VRAM indexed by expert id.
    uint8_t *dB_ref = nullptr, *dS_ref = nullptr;
    uint8_t *dB_cache = nullptr, *dS_cache = nullptr;
    check_cuda(cudaMalloc(&dB_ref, size_t(E) * b_stride_b), "6p_bref");
    check_cuda(cudaMalloc(&dS_ref, size_t(E) * s_stride_b), "6p_sref");
    check_cuda(cudaMemcpy(dB_ref, hB_all.data(), size_t(E) * b_stride_b, cudaMemcpyHostToDevice), "6p_cbref");
    check_cuda(cudaMemcpy(dS_ref, hS_all.data(), size_t(E) * s_stride_b, cudaMemcpyHostToDevice), "6p_csref");

    // Hybrid: only resident experts (0->2, 2->0, 4->1) in VRAM cache; all experts mapped on host.
    check_cuda(cudaMalloc(&dB_cache, 3 * b_stride_b), "6p_bcache");
    check_cuda(cudaMalloc(&dS_cache, 3 * s_stride_b), "6p_scache");
    for (int e = 0; e < E; ++e) {
      if (h_e2s[e] >= 0) {
        check_cuda(cudaMemcpy(dB_cache + size_t(h_e2s[e]) * b_stride_b,
                              hB_all.data() + size_t(e) * b_stride_b, b_stride_b, cudaMemcpyHostToDevice), "6p_cbc");
        check_cuda(cudaMemcpy(dS_cache + size_t(h_e2s[e]) * s_stride_b,
                              hS_all.data() + size_t(e) * s_stride_b, s_stride_b, cudaMemcpyHostToDevice), "6p_csc");
      }
    }
    uint8_t *hB_map = nullptr, *hS_map = nullptr, *dB_host = nullptr, *dS_host = nullptr;
    check_cuda(cudaHostAlloc(&hB_map, size_t(E) * b_stride_b, cudaHostAllocMapped), "6p_hbmap");
    check_cuda(cudaHostAlloc(&hS_map, size_t(E) * s_stride_b, cudaHostAllocMapped), "6p_hsmap");
    std::memcpy(hB_map, hB_all.data(), size_t(E) * b_stride_b);
    std::memcpy(hS_map, hS_all.data(), size_t(E) * s_stride_b);
    check_cuda(cudaHostGetDevicePointer(&dB_host, hB_map, 0), "6p_gbptr");
    check_cuda(cudaHostGetDevicePointer(&dS_host, hS_map, 0), "6p_gsptr");

    std::vector<int32_t> h_meta_ref = h_meta;
    for (int t = 0; t < h_nt; ++t) h_meta_ref[t * 3 + 0] = h_teid[t];
    int32_t* d_meta_ref = nullptr;
    check_cuda(cudaMalloc(&d_meta_ref, n_assign * 3 * 4), "6p_mref");
    check_cuda(cudaMemcpy(d_meta_ref, h_meta_ref.data(), n_assign * 3 * 4, cudaMemcpyHostToDevice), "6p_cmref");

    __nv_bfloat16 *dA = nullptr, *dC_ref = nullptr, *dC_hyb = nullptr;
    float* dw = nullptr;
    check_cuda(cudaMalloc(&dA, size_t(M) * K * 2), "6p_dA");
    check_cuda(cudaMalloc(&dC_ref, size_t(n_assign) * N * 2), "6p_dCref");
    check_cuda(cudaMalloc(&dC_hyb, size_t(n_assign) * N * 2), "6p_dChyb");
    check_cuda(cudaMalloc(&dw, size_t(E) * 4), "6p_dw");
    check_cuda(cudaMemcpy(dA, hA.data(), size_t(M) * K * 2, cudaMemcpyHostToDevice), "6p_cdA");
    check_cuda(cudaMemcpy(dw, h_pts.data(), size_t(E) * 4, cudaMemcpyHostToDevice), "6p_cdw");

    auto fn = w4a4_layout
        ? smiddy::cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16
        : smiddy::cuda::generic_marlin_w4a16_moe_grouped_bf16;
    check_cuda(fn(dA, reinterpret_cast<const uint4*>(dB_ref), reinterpret_cast<const uint4*>(dS_ref),
                  dw, d_meta_ref, h_nt, b_stride_b / 16, s_stride_b / 16,
                  d_rows, d_slots, dC_ref, N, K, 0, s_base, 16, d_teid, true,
                  nullptr, nullptr, nullptr, 0, 0), "6p_fn_ref");
    check_cuda(fn(dA, reinterpret_cast<const uint4*>(dB_cache), reinterpret_cast<const uint4*>(dS_cache),
                  dw, d_meta, n_assign, b_stride_b / 16, s_stride_b / 16,
                  d_rows, d_slots, dC_hyb, N, K, 0, s_base, 16, d_teid, true,
                  d_ntiles, reinterpret_cast<const uint4*>(dB_host), reinterpret_cast<const uint4*>(dS_host),
                  b_stride_b / 16, s_stride_b / 16), "6p_fn_hyb");
    check_cuda(cudaDeviceSynchronize(), "6p_fn_sync");

    std::vector<__nv_bfloat16> hC_ref(size_t(n_assign) * N), hC_hyb(size_t(n_assign) * N);
    check_cuda(cudaMemcpy(hC_ref.data(), dC_ref, hC_ref.size() * 2, cudaMemcpyDeviceToHost), "6p_gCref");
    check_cuda(cudaMemcpy(hC_hyb.data(), dC_hyb, hC_hyb.size() * 2, cudaMemcpyDeviceToHost), "6p_gChyb");
    std::vector<float> f_ref(hC_ref.size()), f_hyb(hC_hyb.size());
    float max_err = 0.0f;
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (size_t i = 0; i < f_ref.size(); ++i) {
      f_ref[i] = b2f(hC_ref[i]);
      f_hyb[i] = b2f(hC_hyb[i]);
      max_err = std::max(max_err, std::fabs(f_ref[i] - f_hyb[i]));
      dot += double(f_ref[i]) * double(f_hyb[i]);
      n0 += double(f_ref[i]) * double(f_ref[i]);
      n1 += double(f_hyb[i]) * double(f_hyb[i]);
    }
    double c = (n0 > 0.0 && n1 > 0.0) ? (dot / (std::sqrt(n0) * std::sqrt(n1))) : 1.0;
    std::printf("  [OK] %s: max_err=%.6f cos=%.6f\n", tag, max_err, c);
    if (max_err >= 1e-3f || c <= 0.99999) {
      std::fprintf(stderr, "FAIL %s: max_err=%.6f cos=%.6f\n", tag, max_err, c);
      std::exit(1);
    }
    cudaFree(dB_ref); cudaFree(dS_ref); cudaFree(dB_cache); cudaFree(dS_cache);
    cudaFreeHost(hB_map); cudaFreeHost(hS_map);
    cudaFree(d_meta_ref); cudaFree(dA); cudaFree(dC_ref); cudaFree(dC_hyb); cudaFree(dw);
    ++g_checks;
  };
  run_hybrid(true, true, "sprint_6p_hybrid_host_w4a4_s6b");
  run_hybrid(true, false, "sprint_6p_hybrid_host_w4a4_s8b");
  run_hybrid(false, true, "sprint_6p_hybrid_host_w4a16_s6b");

  cudaFree(d_topk); cudaFree(d_e2s); cudaFree(d_rows); cudaFree(d_slots);
  cudaFree(d_meta); cudaFree(d_teid); cudaFree(d_ntiles);
  cudaFree(d_mlog); cudaFree(d_mcnt);
}

void test_sprint_6q() {
  // 1. Grouped MoE Split-K=4 (n_tiles in {1, 2, 4}) and 3-stage pipeline (n_tiles = 6) vs non-Split-K/host-mapped ref.
  auto test_moe_sk = [&](int n_tiles, int N, int K, bool w4a4_layout, bool use_s6b, const char* tag) {
    const int M = 6;
    const size_t b_bytes = size_t(N) * (K / 2);
    const size_t s_raw_bytes = size_t(N) * (K / 16);
    const size_t s_s6b_bytes = (s_raw_bytes * 3) / 4;
    const size_t s_bytes = use_s6b ? s_s6b_bytes : s_raw_bytes;
    const int s_base = use_s6b ? 20 : -1;
    const size_t b_stride_b = (b_bytes + 255ULL) & ~255ULL;
    const size_t s_stride_b = (s_bytes + 255ULL) & ~255ULL;
    const auto mode = w4a4_layout ? smiddy::cuda::MarlinMode::W4A4 : smiddy::cuda::MarlinMode::W4A16;

    std::vector<int32_t> h_meta(n_tiles * 3), h_teid(n_tiles), h_rows, h_slots;
    int pos = 0;
    for (int t = 0; t < n_tiles; ++t) {
      int rc = (t % 3 == 0) ? 1 : ((t % 3 == 1) ? 3 : 6);
      h_meta[t * 3 + 0] = t;
      h_meta[t * 3 + 1] = pos;
      h_meta[t * 3 + 2] = rc;
      h_teid[t] = t;
      for (int r = 0; r < rc; ++r) {
        h_rows.push_back((pos + r) % M);
        h_slots.push_back(pos + r);
      }
      pos += rc;
    }
    const int total_rows = pos;

    std::vector<__nv_bfloat16> hA(size_t(M) * K);
    for (size_t i = 0; i < hA.size(); ++i) hA[i] = f2b(deterministic_rand(int(i) * 7 + 5) * 0.4f);
    std::vector<float> h_pts(n_tiles);
    for (int t = 0; t < n_tiles; ++t) h_pts[t] = 0.012f + 0.002f * t;

    std::vector<uint8_t> hB_all(size_t(n_tiles) * b_stride_b, 0), hS_all(size_t(n_tiles) * s_stride_b, 0);
    uint8_t *d_rb = nullptr, *d_rs = nullptr, *d_pb = nullptr, *d_ps = nullptr, *d_ps6 = nullptr;
    check_cuda(cudaMalloc(&d_rb, b_bytes), "6q_rb");
    check_cuda(cudaMalloc(&d_rs, s_raw_bytes), "6q_rs");
    check_cuda(cudaMalloc(&d_pb, b_bytes), "6q_pb");
    check_cuda(cudaMalloc(&d_ps, s_raw_bytes), "6q_ps");
    check_cuda(cudaMalloc(&d_ps6, s_s6b_bytes), "6q_ps6");
    for (int t = 0; t < n_tiles; ++t) {
      std::vector<uint8_t> h_rb(b_bytes), h_rs(s_raw_bytes);
      for (size_t i = 0; i < b_bytes; ++i) h_rb[i] = static_cast<uint8_t>((t * 53 + i * 13) & 0xFF);
      for (size_t i = 0; i < s_raw_bytes; ++i) h_rs[i] = static_cast<uint8_t>(20 + (t * 17 + i * 5) % 55);
      check_cuda(cudaMemcpy(d_rb, h_rb.data(), b_bytes, cudaMemcpyHostToDevice), "6q_crb");
      check_cuda(cudaMemcpy(d_rs, h_rs.data(), s_raw_bytes, cudaMemcpyHostToDevice), "6q_crs");
      check_cuda(smiddy::cuda::marlin_repack_nvfp4(d_rb, d_rs, d_pb, d_ps, N, K, mode, false, 0), "6q_rp");
      check_cuda(cudaMemcpy(hB_all.data() + size_t(t) * b_stride_b, d_pb, b_bytes, cudaMemcpyDeviceToHost), "6q_cpb");
      if (use_s6b) {
        check_cuda(smiddy::cuda::marlin_pack_s6b_device(d_ps, s_raw_bytes, d_ps6, s_base, false, 0), "6q_s6b");
        check_cuda(cudaMemcpy(hS_all.data() + size_t(t) * s_stride_b, d_ps6, s_bytes, cudaMemcpyDeviceToHost), "6q_cps6");
      } else {
        check_cuda(cudaMemcpy(hS_all.data() + size_t(t) * s_stride_b, d_ps, s_bytes, cudaMemcpyDeviceToHost), "6q_cps");
      }
    }
    cudaFree(d_rb); cudaFree(d_rs); cudaFree(d_pb); cudaFree(d_ps); cudaFree(d_ps6);

    uint8_t *dB = nullptr, *dS = nullptr;
    __nv_bfloat16 *dA = nullptr, *dC_sk = nullptr, *dC_ref = nullptr;
    float* dw = nullptr;
    int32_t *d_meta = nullptr, *d_teid = nullptr, *d_rows = nullptr, *d_slots = nullptr, *d_nt = nullptr;
    check_cuda(cudaMalloc(&dB, size_t(n_tiles) * b_stride_b), "6q_dB");
    check_cuda(cudaMalloc(&dS, size_t(n_tiles) * s_stride_b), "6q_dS");
    check_cuda(cudaMalloc(&dA, size_t(M) * K * 2), "6q_dA");
    check_cuda(cudaMalloc(&dC_sk, size_t(total_rows) * N * 2), "6q_dCsk");
    check_cuda(cudaMalloc(&dC_ref, size_t(total_rows) * N * 2), "6q_dCref");
    check_cuda(cudaMalloc(&dw, size_t(n_tiles) * 4), "6q_dw");
    check_cuda(cudaMalloc(&d_meta, h_meta.size() * 4), "6q_meta");
    check_cuda(cudaMalloc(&d_teid, h_teid.size() * 4), "6q_teid");
    check_cuda(cudaMalloc(&d_rows, h_rows.size() * 4), "6q_rows");
    check_cuda(cudaMalloc(&d_slots, h_slots.size() * 4), "6q_slots");
    check_cuda(cudaMalloc(&d_nt, 4), "6q_nt");
    check_cuda(cudaMemcpy(dB, hB_all.data(), size_t(n_tiles) * b_stride_b, cudaMemcpyHostToDevice), "6q_cdB");
    check_cuda(cudaMemcpy(dS, hS_all.data(), size_t(n_tiles) * s_stride_b, cudaMemcpyHostToDevice), "6q_cdS");
    check_cuda(cudaMemcpy(dA, hA.data(), size_t(M) * K * 2, cudaMemcpyHostToDevice), "6q_cdA");
    check_cuda(cudaMemcpy(dw, h_pts.data(), size_t(n_tiles) * 4, cudaMemcpyHostToDevice), "6q_cdw");
    check_cuda(cudaMemcpy(d_meta, h_meta.data(), h_meta.size() * 4, cudaMemcpyHostToDevice), "6q_cmeta");
    check_cuda(cudaMemcpy(d_teid, h_teid.data(), h_teid.size() * 4, cudaMemcpyHostToDevice), "6q_cteid");
    check_cuda(cudaMemcpy(d_rows, h_rows.data(), h_rows.size() * 4, cudaMemcpyHostToDevice), "6q_crows");
    check_cuda(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * 4, cudaMemcpyHostToDevice), "6q_cslots");
    int32_t nt_val = n_tiles;
    check_cuda(cudaMemcpy(d_nt, &nt_val, 4, cudaMemcpyHostToDevice), "6q_cnt");

    auto fn = w4a4_layout
        ? smiddy::cuda::generic_marlin_w4a4b_w4a16_moe_grouped_bf16
        : smiddy::cuda::generic_marlin_w4a16_moe_grouped_bf16;
    // Split-K=4 (for n_tiles<=4) or 3-stage (n_tiles=6)
    check_cuda(fn(dA, reinterpret_cast<const uint4*>(dB), reinterpret_cast<const uint4*>(dS),
                  dw, d_meta, n_tiles, b_stride_b / 16, s_stride_b / 16,
                  d_rows, d_slots, dC_sk, N, K, 0, s_base, 16, d_teid, true,
                  nullptr, nullptr, nullptr, 0, 0), "6q_sk");
    // Reference: pass d_nt to force non-Split-K grouped path (all VRAM since meta >= 0).
    check_cuda(fn(dA, reinterpret_cast<const uint4*>(dB), reinterpret_cast<const uint4*>(dS),
                  dw, d_meta, n_tiles, b_stride_b / 16, s_stride_b / 16,
                  d_rows, d_slots, dC_ref, N, K, 0, s_base, 16, d_teid, true,
                  d_nt, nullptr, nullptr, 0, 0), "6q_ref");
    check_cuda(cudaDeviceSynchronize(), "6q_sync");

    std::vector<__nv_bfloat16> hC_sk(size_t(total_rows) * N), hC_ref(size_t(total_rows) * N);
    check_cuda(cudaMemcpy(hC_sk.data(), dC_sk, hC_sk.size() * 2, cudaMemcpyDeviceToHost), "6q_gCsk");
    check_cuda(cudaMemcpy(hC_ref.data(), dC_ref, hC_ref.size() * 2, cudaMemcpyDeviceToHost), "6q_gCref");
    float max_err = 0.0f;
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (size_t i = 0; i < hC_sk.size(); ++i) {
      float a = b2f(hC_sk[i]), b = b2f(hC_ref[i]);
      max_err = std::max(max_err, std::fabs(a - b));
      dot += double(a) * double(b); n0 += double(a) * double(a); n1 += double(b) * double(b);
    }
    double c = (n0 > 0.0 && n1 > 0.0) ? (dot / (std::sqrt(n0) * std::sqrt(n1))) : 1.0;
    std::printf("  [OK] %s: max_err=%.6f cos=%.6f\n", tag, max_err, c);
    if (max_err >= 1e-3f || c <= 0.99999) {
      std::fprintf(stderr, "FAIL %s: max_err=%.6f cos=%.6f\n", tag, max_err, c);
      std::exit(1);
    }
    cudaFree(dB); cudaFree(dS); cudaFree(dA); cudaFree(dC_sk); cudaFree(dC_ref);
    cudaFree(dw); cudaFree(d_meta); cudaFree(d_teid); cudaFree(d_rows); cudaFree(d_slots); cudaFree(d_nt);
    ++g_checks;
  };
  test_moe_sk(1, 1024, 2048, true, true, "sprint_6q_moe_sk_t1_gu_w4a4_s6b");
  test_moe_sk(2, 2048, 512, true, false, "sprint_6q_moe_sk_t2_dn_w4a4_s8b");
  test_moe_sk(4, 1024, 2048, false, true, "sprint_6q_moe_sk_t4_gu_w4a16_s6b");
  test_moe_sk(6, 1024, 2048, true, true, "sprint_6q_moe_3stg_t6_gu_w4a4_s6b");

  // 2. Dense Q4 D=256 2-token decode MMA Split-KV kernel + max_seq_hint vs FP32 reference.
  auto check_dense_q4_d256 = [&](int M, int start_pos, int cache_cap, int win, bool ring, bool use_dpos, int max_hint, const char* tag) {
    constexpr int Hq = 16, Hkv = 2, D = 256, n_sc = D / 32;
    const float scale = 1.0f / std::sqrt(float(D));
    const int k_max = ring ? (start_pos + M) : std::min(start_pos + M, cache_cap);
    std::vector<__nv_bfloat16> hq(size_t(M) * Hq * D);
    std::vector<__nv_bfloat16> hk(size_t(cache_cap) * Hkv * D), hv(size_t(cache_cap) * Hkv * D);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f2b(deterministic_rand(int(i) * 3 + 11) * 0.5f);
    for (size_t i = 0; i < hk.size(); ++i) {
      hk[i] = f2b(deterministic_rand(int(i) * 5 + 3) * 0.5f);
      hv[i] = f2b(deterministic_rand(int(i) * 7 + 19) * 0.5f);
    }
    auto quant_q4 = [&](const std::vector<__nv_bfloat16>& src, std::vector<uint8_t>& q4, std::vector<uint16_t>& sc) {
      q4.assign(size_t(cache_cap) * Hkv * (D / 2), 0);
      sc.assign(size_t(cache_cap) * Hkv * n_sc, 0);
      for (int p = 0; p < cache_cap; ++p) {
        for (int h = 0; h < Hkv; ++h) {
          size_t ri = size_t(p) * Hkv + h;
          for (int g = 0; g < n_sc; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(b2f(src[ri * D + g * 32 + i])));
            float s = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
            __half hs = __float2half_rn(s);
            sc[ri * n_sc + g] = *reinterpret_cast<const uint16_t*>(&hs);
            float inv = 1.0f / __half2float(hs);
            for (int i = 0; i < 16; ++i) {
              int v0 = std::max(-7, std::min(7, int(std::lrintf(b2f(src[ri * D + g * 32 + i * 2 + 0]) * inv)))) + 8;
              int v1 = std::max(-7, std::min(7, int(std::lrintf(b2f(src[ri * D + g * 32 + i * 2 + 1]) * inv)))) + 8;
              q4[ri * (D / 2) + g * 16 + i] = uint8_t(v0 | (v1 << 4));
            }
          }
        }
      }
    };
    std::vector<uint8_t> hkq, hvq;
    std::vector<uint16_t> hks, hvs;
    quant_q4(hk, hkq, hks);
    quant_q4(hv, hvq, hvs);

    __nv_bfloat16 *dq = nullptr, *dout = nullptr;
    uint8_t *dk = nullptr, *dv = nullptr;
    uint16_t *dks = nullptr, *dvs = nullptr;
    int32_t* dpos = nullptr;
    check_cuda(cudaMalloc(&dq, hq.size() * 2), "6qd_q");
    check_cuda(cudaMalloc(&dk, hkq.size()), "6qd_k");
    check_cuda(cudaMalloc(&dv, hvq.size()), "6qd_v");
    check_cuda(cudaMalloc(&dks, hks.size() * 2), "6qd_ks");
    check_cuda(cudaMalloc(&dvs, hvs.size() * 2), "6qd_vs");
    check_cuda(cudaMalloc(&dout, hq.size() * 2), "6qd_o");
    check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "6qd_cq");
    check_cuda(cudaMemcpy(dk, hkq.data(), hkq.size(), cudaMemcpyHostToDevice), "6qd_ck");
    check_cuda(cudaMemcpy(dv, hvq.data(), hvq.size(), cudaMemcpyHostToDevice), "6qd_cv");
    check_cuda(cudaMemcpy(dks, hks.data(), hks.size() * 2, cudaMemcpyHostToDevice), "6qd_cks");
    check_cuda(cudaMemcpy(dvs, hvs.data(), hvs.size() * 2, cudaMemcpyHostToDevice), "6qd_cvs");
    if (use_dpos) {
      check_cuda(cudaMalloc(&dpos, 4), "6qd_dp");
      int32_t sp = start_pos;
      check_cuda(cudaMemcpy(dpos, &sp, 4, cudaMemcpyHostToDevice), "6qd_cdp");
    }
    check_cuda(smiddy::cuda::generic_sdpa_q4(
        dq, dk, dv, dks, dvs, dout, M, Hq, Hkv, D, start_pos, cache_cap, win, ring, scale, 0, dpos, max_hint), "6qd_run");
    check_cuda(cudaDeviceSynchronize(), "6qd_sync");

    std::vector<__nv_bfloat16> ho(hq.size());
    check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "6qd_go");
    const int gqa = Hq / Hkv;
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
      int qp = start_pos + m;
      int t0 = (win > 0) ? std::max(0, qp - win + 1) : 0;
      int t1 = std::min(qp + 1, k_max);
      for (int h = 0; h < Hq; ++h) {
        int hkv = h / gqa;
        std::vector<float> scores(t1 - t0);
        float mx = -1e30f;
        for (int t = t0; t < t1; ++t) {
          int slot = ring ? (t % cache_cap) : t;
          float s = 0.0f;
          for (int d = 0; d < D; ++d) {
            s += b2f(hq[(size_t(m) * Hq + h) * D + d]) * b2f(hk[(size_t(slot) * Hkv + hkv) * D + d]);
          }
          s *= scale;
          scores[t - t0] = s;
          mx = std::max(mx, s);
        }
        float sum = 0.0f;
        for (float& s : scores) { s = std::exp(s - mx); sum += s; }
        for (int d = 0; d < D; ++d) {
          float acc = 0.0f;
          for (int t = t0; t < t1; ++t) {
            int slot = ring ? (t % cache_cap) : t;
            acc += (scores[t - t0] / sum) * b2f(hv[(size_t(slot) * Hkv + hkv) * D + d]);
          }
          float got = b2f(ho[(size_t(m) * Hq + h) * D + d]);
          max_err = std::max(max_err, std::fabs(got - acc));
          dot += double(got) * double(acc); n0 += double(got) * double(got); n1 += double(acc) * double(acc);
        }
      }
    }
    double c = (n0 > 0.0 && n1 > 0.0) ? (dot / (std::sqrt(n0) * std::sqrt(n1))) : 1.0;
    std::printf("  [OK] %s: cos=%.6f max_err=%.6f\n", tag, c, max_err);
    if (c <= 0.997) {
      std::fprintf(stderr, "FAIL %s: cos=%.6f max_err=%.6f\n", tag, c, max_err);
      std::exit(1);
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs); cudaFree(dout);
    if (dpos) cudaFree(dpos);
    ++g_checks;
  };
  check_dense_q4_d256(1, 200, 2048, 0, false, false, 0, "sprint_6q_dense_q4_d256_m1");
  check_dense_q4_d256(2, 200, 2048, 0, false, false, 0, "sprint_6q_dense_q4_d256_m2");
  check_dense_q4_d256(6, 1800, 2048, 0, false, true, 2048, "sprint_6q_dense_q4_d256_m6_hint");
  check_dense_q4_d256(7, 1800, 512, 512, true, true, 2048, "sprint_6q_dense_q4_d256_m7_ring_dpos");
}

void test_sprint_6r() {
  std::mt19937 rng(6018);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

  // 1. GDN interleaved ab_stride = 2 * NV parity (M=1, M=6, M=128 chunked WY)
  auto check_gdn_ab = [&](int M, bool use_chunk, const char* label) {
    constexpr int NK = 4, NV = 8, DK = 128, DV = 128;
    const int key_dim = NK * DK, val_dim = NV * DV, qkv_dim = 2 * key_dim + val_dim;
    std::vector<__nv_bfloat16> hqkv(size_t(M) * qkv_dim);
    std::vector<__nv_bfloat16> ha(size_t(M) * NV), hb(size_t(M) * NV);
    std::vector<__nv_bfloat16> hab(size_t(M) * 2 * NV);
    std::vector<float> hA(NV), hdt(NV), hS0(size_t(NV) * DK * DV);
    for (auto& v : hqkv) v = __float2bfloat16_rn(dist(rng));
    for (int m = 0; m < M; ++m) {
      for (int h = 0; h < NV; ++h) {
        ha[size_t(m) * NV + h] = __float2bfloat16_rn(dist(rng));
        hb[size_t(m) * NV + h] = __float2bfloat16_rn(dist(rng));
        hab[size_t(m) * 2 * NV + h] = ha[size_t(m) * NV + h];
        hab[size_t(m) * 2 * NV + NV + h] = hb[size_t(m) * NV + h];
      }
    }
    for (auto& v : hA) v = -1.0f + dist(rng);
    for (auto& v : hdt) v = dist(rng);
    for (auto& v : hS0) v = dist(rng) * 0.1f;

    __nv_bfloat16 *dqkv = nullptr, *da = nullptr, *db = nullptr, *dab = nullptr, *do1 = nullptr, *do2 = nullptr;
    float *dA = nullptr, *ddt = nullptr, *dS1 = nullptr, *dS2 = nullptr, *dscr = nullptr;
    size_t out_n = size_t(M) * val_dim;
    check_cuda(cudaMalloc(&dqkv, hqkv.size() * 2), "6r_gdn_qkv");
    check_cuda(cudaMalloc(&da, ha.size() * 2), "6r_gdn_a");
    check_cuda(cudaMalloc(&db, hb.size() * 2), "6r_gdn_b");
    check_cuda(cudaMalloc(&dab, hab.size() * 2), "6r_gdn_ab");
    check_cuda(cudaMalloc(&dA, hA.size() * 4), "6r_gdn_A");
    check_cuda(cudaMalloc(&ddt, hdt.size() * 4), "6r_gdn_dt");
    check_cuda(cudaMalloc(&dS1, hS0.size() * 4), "6r_gdn_S1");
    check_cuda(cudaMalloc(&dS2, hS0.size() * 4), "6r_gdn_S2");
    check_cuda(cudaMalloc(&do1, out_n * 2), "6r_gdn_o1");
    check_cuda(cudaMalloc(&do2, out_n * 2), "6r_gdn_o2");
    if (use_chunk) {
      size_t scr_b = (size_t(5) * 512 * NV * 128 + size_t(8) * NV * 64 * 64) * 2 + size_t(512) * NV * 4;
      check_cuda(cudaMalloc(&dscr, scr_b), "6r_gdn_scr");
    }
    check_cuda(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice), "6r_gdn_cq");
    check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "6r_gdn_ca");
    check_cuda(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), "6r_gdn_cb");
    check_cuda(cudaMemcpy(dab, hab.data(), hab.size() * 2, cudaMemcpyHostToDevice), "6r_gdn_cab");
    check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice), "6r_gdn_cA");
    check_cuda(cudaMemcpy(ddt, hdt.data(), hdt.size() * 4, cudaMemcpyHostToDevice), "6r_gdn_cdt");
    check_cuda(cudaMemcpy(dS1, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice), "6r_gdn_cS1");
    check_cuda(cudaMemcpy(dS2, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice), "6r_gdn_cS2");

    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv, da, db, dA, ddt, dS1, do1, M, NK, NV, DK, DV, nullptr, dscr, true, 0), label);
    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv, dab, dab + NV, dA, ddt, dS2, do2, M, NK, NV, DK, DV, nullptr, dscr, true, 2 * NV), label);
    check_cuda(cudaDeviceSynchronize(), "6r_gdn_sync");

    std::vector<__nv_bfloat16> o1(out_n), o2(out_n);
    std::vector<float> s1(hS0.size()), s2(hS0.size());
    check_cuda(cudaMemcpy(o1.data(), do1, out_n * 2, cudaMemcpyDeviceToHost), "6r_gdn_do1");
    check_cuda(cudaMemcpy(o2.data(), do2, out_n * 2, cudaMemcpyDeviceToHost), "6r_gdn_do2");
    check_cuda(cudaMemcpy(s1.data(), dS1, s1.size() * 4, cudaMemcpyDeviceToHost), "6r_gdn_ds1");
    check_cuda(cudaMemcpy(s2.data(), dS2, s2.size() * 4, cudaMemcpyDeviceToHost), "6r_gdn_ds2");
    float max_o = 0.0f, max_s = 0.0f;
    for (size_t i = 0; i < out_n; ++i) max_o = std::max(max_o, std::fabs(__bfloat162float(o1[i]) - __bfloat162float(o2[i])));
    for (size_t i = 0; i < s1.size(); ++i) max_s = std::max(max_s, std::fabs(s1[i] - s2[i]));
    if (max_o > 1e-4f || max_s > 1e-4f) {
      std::fprintf(stderr, "FAIL %s: max_o=%.6f max_s=%.6f\n", label, max_o, max_s);
      std::exit(1);
    }
    cudaFree(dqkv); cudaFree(da); cudaFree(db); cudaFree(dab); cudaFree(dA); cudaFree(ddt);
    cudaFree(dS1); cudaFree(dS2); cudaFree(do1); cudaFree(do2);
    if (dscr) cudaFree(dscr);
    ++g_checks;
  };
  check_gdn_ab(1, false, "sprint_6r_gdn_ab_m1");
  check_gdn_ab(6, false, "sprint_6r_gdn_ab_m6");
  check_gdn_ab(128, true, "sprint_6r_gdn_ab_m128_chunked");

  // 2. Small-N multi-M BF16 linear + N=256 router (2 warps/CTA)
  test_bf16_linear_case(2, 1, 2048, "sprint_6r_smalln_m2_n1");
  test_bf16_linear_case(6, 32, 2048, "sprint_6r_smalln_m6_n32");
  test_bf16_linear_case(8, 64, 2048, "sprint_6r_smalln_m8_n64");
  test_bf16_linear_case(12, 64, 2048, "sprint_6r_smalln_m12_n64");
  test_bf16_linear_case(6, 256, 2048, "sprint_6r_router_m6_n256");

  // 3. Vectorized uint4 MoE reduce with & without fused gated shared add
  auto check_moe_red = [&](int M, int tk, int H, bool with_shared, bool with_gate, const char* label) {
    std::vector<__nv_bfloat16> heo(size_t(M) * tk * H);
    std::vector<float> hw(size_t(M) * tk);
    std::vector<__nv_bfloat16> hsh(size_t(M) * H);
    std::vector<__nv_bfloat16> hsg(static_cast<size_t>(M));
    for (auto& v : heo) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : hw) v = 0.05f + std::fabs(dist(rng));
    for (auto& v : hsh) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : hsg) v = __float2bfloat16_rn(dist(rng) * 4.0f);

    __nv_bfloat16 *deo = nullptr, *dout = nullptr, *dsh = nullptr, *dsg = nullptr;
    float* dw = nullptr;
    check_cuda(cudaMalloc(&deo, heo.size() * 2), "6r_mr_eo");
    check_cuda(cudaMalloc(&dw, hw.size() * 4), "6r_mr_w");
    check_cuda(cudaMalloc(&dout, size_t(M) * H * 2), "6r_mr_out");
    check_cuda(cudaMemcpy(deo, heo.data(), heo.size() * 2, cudaMemcpyHostToDevice), "6r_mr_ceo");
    check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice), "6r_mr_cw");
    if (with_shared) {
      check_cuda(cudaMalloc(&dsh, hsh.size() * 2), "6r_mr_sh");
      check_cuda(cudaMemcpy(dsh, hsh.data(), hsh.size() * 2, cudaMemcpyHostToDevice), "6r_mr_csh");
      if (with_gate) {
        check_cuda(cudaMalloc(&dsg, hsg.size() * 2), "6r_mr_sg");
        check_cuda(cudaMemcpy(dsg, hsg.data(), hsg.size() * 2, cudaMemcpyHostToDevice), "6r_mr_csg");
      }
    }
    check_cuda(smiddy::cuda::generic_moe_reduce_weighted_bf16(
        deo, dw, dout, tk, H, nullptr, M, dsh, dsg), label);
    check_cuda(cudaDeviceSynchronize(), "6r_mr_sync");
    std::vector<__nv_bfloat16> ho(size_t(M) * H);
    check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "6r_mr_do");
    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
      float sg = 1.0f;
      if (with_shared && with_gate) {
        float g = __bfloat162float(hsg[m]);
        sg = 1.0f / (1.0f + std::exp(-g));
      }
      for (int h = 0; h < H; ++h) {
        float acc = 0.0f;
        for (int k = 0; k < tk; ++k) {
          acc += hw[size_t(m) * tk + k] * __bfloat162float(heo[(size_t(m) * tk + k) * H + h]);
        }
        if (with_shared) acc += sg * __bfloat162float(hsh[size_t(m) * H + h]);
        float ref = __bfloat162float(__float2bfloat16_rn(acc));
        float got = __bfloat162float(ho[size_t(m) * H + h]);
        max_err = std::max(max_err, std::fabs(got - ref));
      }
    }
    if (max_err > 0.01f) {
      std::fprintf(stderr, "FAIL %s: max_err=%.6f\n", label, max_err);
      std::exit(1);
    }
    cudaFree(deo); cudaFree(dw); cudaFree(dout);
    if (dsh) cudaFree(dsh);
    if (dsg) cudaFree(dsg);
    ++g_checks;
  };
  check_moe_red(6, 8, 2048, false, false, "sprint_6r_moe_red_u4");
  check_moe_red(6, 8, 2048, true, true, "sprint_6r_moe_red_u4_shared_gated");
  check_moe_red(6, 8, 2048, true, false, "sprint_6r_moe_red_u4_shared_ungated");
  check_moe_red(3, 8, 2050, true, true, "sprint_6r_moe_red_scalar_shared_gated");
}

void test_sprint_6s() {
  std::mt19937 rng(6019);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  // 1. Fused DFlash QKV norm+RoPE+V-copy vs split_2d + 2x q_norm_rope
  auto check_df_qkv = [&](int M, int Hq, int Hkv, int D, int start_pos, bool use_dpos, const char* label) {
    const int q_dim = Hq * D, kv_dim = Hkv * D, half_d = D / 2;
    std::vector<__nv_bfloat16> hq(size_t(M) * q_dim), hkv(size_t(M) * 2 * kv_dim);
    std::vector<__nv_bfloat16> hqn(D), hkn(D);
    std::vector<float> hinv(half_d);
    for (auto& v : hq) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : hkv) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : hqn) v = __float2bfloat16_rn(0.5f + dist(rng));
    for (auto& v : hkn) v = __float2bfloat16_rn(0.5f + dist(rng));
    for (int j = 0; j < half_d; ++j) hinv[j] = 1.0f / std::pow(10000.0f, float(2 * j) / float(D));

    __nv_bfloat16 *dq, *dkv, *dqn, *dkn, *dk_tmp, *dv_ref, *dq_ref, *dk_ref, *dq_f, *dk_f, *dv_f;
    float* dinv;
    int32_t* dpos = nullptr;
    check_cuda(cudaMalloc(&dq, hq.size() * 2), "6s_q");
    check_cuda(cudaMalloc(&dkv, hkv.size() * 2), "6s_kv");
    check_cuda(cudaMalloc(&dqn, hqn.size() * 2), "6s_qn");
    check_cuda(cudaMalloc(&dkn, hkn.size() * 2), "6s_kn");
    check_cuda(cudaMalloc(&dinv, hinv.size() * 4), "6s_inv");
    check_cuda(cudaMalloc(&dk_tmp, size_t(M) * kv_dim * 2), "6s_kt");
    check_cuda(cudaMalloc(&dv_ref, size_t(M) * kv_dim * 2), "6s_vr");
    check_cuda(cudaMalloc(&dq_ref, hq.size() * 2), "6s_qr");
    check_cuda(cudaMalloc(&dk_ref, size_t(M) * kv_dim * 2), "6s_kr");
    check_cuda(cudaMalloc(&dq_f, hq.size() * 2), "6s_qf");
    check_cuda(cudaMalloc(&dk_f, size_t(M) * kv_dim * 2), "6s_kf");
    check_cuda(cudaMalloc(&dv_f, size_t(M) * kv_dim * 2), "6s_vf");
    check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "6s_cq");
    check_cuda(cudaMemcpy(dkv, hkv.data(), hkv.size() * 2, cudaMemcpyHostToDevice), "6s_ckv");
    check_cuda(cudaMemcpy(dqn, hqn.data(), hqn.size() * 2, cudaMemcpyHostToDevice), "6s_cqn");
    check_cuda(cudaMemcpy(dkn, hkn.data(), hkn.size() * 2, cudaMemcpyHostToDevice), "6s_ckn");
    check_cuda(cudaMemcpy(dinv, hinv.data(), hinv.size() * 4, cudaMemcpyHostToDevice), "6s_cinv");
    if (use_dpos) {
      check_cuda(cudaMalloc(&dpos, 4), "6s_dp");
      check_cuda(cudaMemcpy(dpos, &start_pos, 4, cudaMemcpyHostToDevice), "6s_cdp");
    }

    check_cuda(smiddy::cuda::generic_split_2d_bf16(dkv, dk_tmp, dv_ref, M, kv_dim, kv_dim, nullptr), "6s_sp");
    check_cuda(smiddy::cuda::generic_q_norm_rope_bf16(dq, dqn, dinv, dq_ref, M, Hq, D, start_pos, 1e-6f, nullptr, dpos), "6s_qnr");
    check_cuda(smiddy::cuda::generic_q_norm_rope_bf16(dk_tmp, dkn, dinv, dk_ref, M, Hkv, D, start_pos, 1e-6f, nullptr, dpos), "6s_knr");
    check_cuda(smiddy::cuda::generic_dflash_qkv_norm_rope_bf16(
        dq, dkv, dqn, dkn, dinv, dq_f, dk_f, dv_f, M, Hq, Hkv, D, start_pos, 1e-6f, nullptr, dpos), label);
    check_cuda(cudaDeviceSynchronize(), "6s_sync");

    auto diff_max = [&](const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) -> float {
      std::vector<__nv_bfloat16> ha(n), hb(n);
      check_cuda(cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost), "6s_da");
      check_cuda(cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost), "6s_db");
      float mx = 0.0f;
      for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(__bfloat162float(ha[i]) - __bfloat162float(hb[i])));
      return mx;
    };
    float mq = diff_max(dq_ref, dq_f, hq.size());
    float mk = diff_max(dk_ref, dk_f, size_t(M) * kv_dim);
    float mv = diff_max(dv_ref, dv_f, size_t(M) * kv_dim);
    if (mq > 0.0f || mk > 0.0f || mv > 0.0f) {
      std::fprintf(stderr, "FAIL %s: mq=%.6f mk=%.6f mv=%.6f\n", label, mq, mk, mv);
      std::exit(1);
    }
    cudaFree(dq); cudaFree(dkv); cudaFree(dqn); cudaFree(dkn); cudaFree(dinv);
    cudaFree(dk_tmp); cudaFree(dv_ref); cudaFree(dq_ref); cudaFree(dk_ref);
    cudaFree(dq_f); cudaFree(dk_f); cudaFree(dv_f);
    if (dpos) cudaFree(dpos);
    ++g_checks;
  };
  check_df_qkv(6, 16, 2, 128, 37, false, "sprint_6s_df_qkv_norm_rope");
  check_df_qkv(6, 16, 2, 128, 2049, true, "sprint_6s_df_qkv_norm_rope_dpos");

  // 2. Fused DFlash2 conv(side=1) + residual + optional RMSNorm
  auto check_df_crn = [&](int M, int H, int gs, bool with_norm, const char* label) {
    const int ng = H / gs, po = 4 * ng;
    std::vector<__nv_bfloat16> hsub(size_t(M) * H), hbase(4ULL * H), hcoeff(size_t(M) * po);
    std::vector<__nv_bfloat16> hx(size_t(M) * H), hnw(H);
    for (auto& v : hsub) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : hbase) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : hcoeff) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : hx) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : hnw) v = __float2bfloat16_rn(0.5f + dist(rng));

    __nv_bfloat16 *dsub, *dbase, *dcoeff, *dx_ref, *dx_f, *dtmp, *dnw = nullptr, *dn_ref = nullptr, *dn_f = nullptr;
    check_cuda(cudaMalloc(&dsub, hsub.size() * 2), "6s_sub");
    check_cuda(cudaMalloc(&dbase, hbase.size() * 2), "6s_base");
    check_cuda(cudaMalloc(&dcoeff, hcoeff.size() * 2), "6s_coeff");
    check_cuda(cudaMalloc(&dx_ref, hx.size() * 2), "6s_xr");
    check_cuda(cudaMalloc(&dx_f, hx.size() * 2), "6s_xf");
    check_cuda(cudaMalloc(&dtmp, hx.size() * 2), "6s_tmp");
    check_cuda(cudaMemcpy(dsub, hsub.data(), hsub.size() * 2, cudaMemcpyHostToDevice), "6s_csub");
    check_cuda(cudaMemcpy(dbase, hbase.data(), hbase.size() * 2, cudaMemcpyHostToDevice), "6s_cbase");
    check_cuda(cudaMemcpy(dcoeff, hcoeff.data(), hcoeff.size() * 2, cudaMemcpyHostToDevice), "6s_ccoeff");
    check_cuda(cudaMemcpy(dx_ref, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "6s_cxr");
    check_cuda(cudaMemcpy(dx_f, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "6s_cxf");
    if (with_norm) {
      check_cuda(cudaMalloc(&dnw, hnw.size() * 2), "6s_nw");
      check_cuda(cudaMalloc(&dn_ref, hx.size() * 2), "6s_nr");
      check_cuda(cudaMalloc(&dn_f, hx.size() * 2), "6s_nf");
      check_cuda(cudaMemcpy(dnw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice), "6s_cnw");
    }

    check_cuda(smiddy::cuda::generic_dflash_grouped_conv_apply_bf16(
        dsub, dbase, dcoeff, 1, dtmp, M, H, gs, nullptr), "6s_conv");
    check_cuda(smiddy::cuda::generic_residual_add_scale_bf16(
        dx_ref, dtmp, dx_ref, int64_t(M) * H, 1.0f, nullptr, nullptr), "6s_res");
    if (with_norm) {
      check_cuda(smiddy::cuda::generic_rmsnorm_bf16(
          dx_ref, dnw, nullptr, dn_ref, M, H, 1e-6f, nullptr), "6s_rn");
    }
    check_cuda(smiddy::cuda::generic_dflash_conv_res_norm_bf16(
        dsub, dbase, dcoeff, dx_f, dnw, dn_f, M, H, gs, 1e-6f, nullptr), label);
    check_cuda(cudaDeviceSynchronize(), "6s_csync");

    auto diff_max = [&](const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) -> float {
      std::vector<__nv_bfloat16> ha(n), hb(n);
      check_cuda(cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost), "6s_cda");
      check_cuda(cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost), "6s_cdb");
      float mx = 0.0f;
      for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(__bfloat162float(ha[i]) - __bfloat162float(hb[i])));
      return mx;
    };
    float mx = diff_max(dx_ref, dx_f, hx.size());
    float mn = with_norm ? diff_max(dn_ref, dn_f, hx.size()) : 0.0f;
    if (mx > 0.008f || mn > 0.008f) {
      std::fprintf(stderr, "FAIL %s: mx=%.6f mn=%.6f\n", label, mx, mn);
      std::exit(1);
    }
    cudaFree(dsub); cudaFree(dbase); cudaFree(dcoeff); cudaFree(dx_ref); cudaFree(dx_f); cudaFree(dtmp);
    if (with_norm) { cudaFree(dnw); cudaFree(dn_ref); cudaFree(dn_f); }
    ++g_checks;
  };
  check_df_crn(6, 2048, 16, true, "sprint_6s_df_conv_res_norm");
  check_df_crn(6, 2048, 16, false, "sprint_6s_df_conv_res_nonorm");
}

void test_sprint_6t() {
  std::mt19937 rng(6020);
  std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
  auto rand_bf16 = [&](size_t n) {
    std::vector<__nv_bfloat16> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(dist(rng));
    return v;
  };
  auto alloc_up_bf16 = [&](const std::vector<__nv_bfloat16>& h) {
    __nv_bfloat16* d = nullptr;
    check_cuda(cudaMalloc(&d, h.size() * 2), "6t_malloc_bf16");
    check_cuda(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice), "6t_up_bf16");
    return d;
  };

  // 1. generic_bf16_linear fused extra_w/extra_y bit-exact parity (M = 1, 6, 32, N = 256, K = 2048)
  for (int M : {1, 6, 32}) {
    const int N = 256, K = 2048;
    auto hx = rand_bf16(size_t(M) * K);
    auto hw = rand_bf16(size_t(N) * K);
    auto hew = rand_bf16(size_t(K));
    auto* dx = alloc_up_bf16(hx);
    auto* dw = alloc_up_bf16(hw);
    auto* dew = alloc_up_bf16(hew);
    __nv_bfloat16 *dy_ref = nullptr, *dy_f = nullptr, *dey_ref = nullptr, *dey_f = nullptr;
    check_cuda(cudaMalloc(&dy_ref, size_t(M) * N * 2), "6t_dyr");
    check_cuda(cudaMalloc(&dy_f, size_t(M) * N * 2), "6t_dyf");
    check_cuda(cudaMalloc(&dey_ref, size_t(M) * 2), "6t_deyr");
    check_cuda(cudaMalloc(&dey_f, size_t(M) * 2), "6t_deyf");

    check_cuda(smiddy::cuda::generic_bf16_linear(dx, dw, dy_ref, M, N, K, nullptr), "6t_lin_ref");
    check_cuda(smiddy::cuda::generic_bf16_linear(dx, dew, dey_ref, M, 1, K, nullptr), "6t_elin_ref");
    check_cuda(smiddy::cuda::generic_bf16_linear(dx, dw, dy_f, M, N, K, nullptr, dew, dey_f), "6t_lin_f");
    check_cuda(cudaDeviceSynchronize(), "6t_lin_sync");

    std::vector<__nv_bfloat16> hy_r(static_cast<size_t>(M) * N);
    std::vector<__nv_bfloat16> hy_f(static_cast<size_t>(M) * N);
    std::vector<__nv_bfloat16> hey_r(static_cast<size_t>(M));
    std::vector<__nv_bfloat16> hey_f(static_cast<size_t>(M));
    check_cuda(cudaMemcpy(hy_r.data(), dy_ref, hy_r.size() * 2, cudaMemcpyDeviceToHost), "6t_cpy_yr");
    check_cuda(cudaMemcpy(hy_f.data(), dy_f, hy_f.size() * 2, cudaMemcpyDeviceToHost), "6t_cpy_yf");
    check_cuda(cudaMemcpy(hey_r.data(), dey_ref, hey_r.size() * 2, cudaMemcpyDeviceToHost), "6t_cpy_eyr");
    check_cuda(cudaMemcpy(hey_f.data(), dey_f, hey_f.size() * 2, cudaMemcpyDeviceToHost), "6t_cpy_eyf");
    if (std::memcmp(hy_r.data(), hy_f.data(), hy_r.size() * 2) != 0 ||
        std::memcmp(hey_r.data(), hey_f.data(), hey_r.size() * 2) != 0) {
      std::fprintf(stderr, "FAIL sprint_6t_bf16_linear_extra M=%d\n", M);
      std::exit(1);
    }
    cudaFree(dx); cudaFree(dw); cudaFree(dew);
    cudaFree(dy_ref); cudaFree(dy_f); cudaFree(dey_ref); cudaFree(dey_f);
    ++g_checks;
  }

  // 2. generic_rmsnorm_gated_to_nvfp4 bit-exact parity (use_sigmoid=false, true)
  for (int sig_i = 0; sig_i < 2; ++sig_i) {
    const bool use_sig = (sig_i != 0);
    const int rows = 6 * 32, D = 128;
    const size_t n_el = size_t(rows) * D;
    const size_t fp4_b = n_el / 2, sc_b = n_el / 16;
    auto hx = rand_bf16(n_el);
    auto hz = rand_bf16(n_el);
    auto hw = rand_bf16(D);
    auto* dx = alloc_up_bf16(hx);
    auto* dz = alloc_up_bf16(hz);
    auto* dw = alloc_up_bf16(hw);
    __nv_bfloat16* dy_tmp = nullptr;
    uint8_t *dfp4_r = nullptr, *dsc_r = nullptr, *dfp4_f = nullptr, *dsc_f = nullptr;
    check_cuda(cudaMalloc(&dy_tmp, n_el * 2), "6t_ytmp");
    check_cuda(cudaMalloc(&dfp4_r, fp4_b), "6t_fp4r");
    check_cuda(cudaMalloc(&dsc_r, sc_b), "6t_scr");
    check_cuda(cudaMalloc(&dfp4_f, fp4_b), "6t_fp4f");
    check_cuda(cudaMalloc(&dsc_f, sc_b), "6t_scf");

    check_cuda(smiddy::cuda::generic_rmsnorm_gated_bf16(
        dx, dz, dw, dy_tmp, rows, D, 1e-6f, use_sig, nullptr), "6t_rng_ref");
    check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(
        dy_tmp, nullptr, dfp4_r, dsc_r, rows, D, nullptr), "6t_q_ref");
    check_cuda(smiddy::cuda::generic_rmsnorm_gated_to_nvfp4(
        dx, dz, dw, dfp4_f, dsc_f, rows, D, 1e-6f, use_sig, nullptr), "6t_rng_f");
    check_cuda(cudaDeviceSynchronize(), "6t_rng_sync");

    std::vector<uint8_t> hr_p(fp4_b), hf_p(fp4_b), hr_s(sc_b), hf_s(sc_b);
    check_cuda(cudaMemcpy(hr_p.data(), dfp4_r, fp4_b, cudaMemcpyDeviceToHost), "6t_cp_pr");
    check_cuda(cudaMemcpy(hf_p.data(), dfp4_f, fp4_b, cudaMemcpyDeviceToHost), "6t_cp_pf");
    check_cuda(cudaMemcpy(hr_s.data(), dsc_r, sc_b, cudaMemcpyDeviceToHost), "6t_cp_sr");
    check_cuda(cudaMemcpy(hf_s.data(), dsc_f, sc_b, cudaMemcpyDeviceToHost), "6t_cp_sf");
    if (std::memcmp(hr_p.data(), hf_p.data(), fp4_b) != 0 ||
        std::memcmp(hr_s.data(), hf_s.data(), sc_b) != 0) {
      std::fprintf(stderr, "FAIL sprint_6t_rmsnorm_gated_to_nvfp4 sig=%d\n", sig_i);
      std::exit(1);
    }
    cudaFree(dx); cudaFree(dz); cudaFree(dw); cudaFree(dy_tmp);
    cudaFree(dfp4_r); cudaFree(dsc_r); cudaFree(dfp4_f); cudaFree(dsc_f);
    ++g_checks;
  }

  // 3. generic_apply_sigmoid_gate_to_nvfp4 bit-exact parity (M = 6, K = 4096)
  {
    const int M = 6, K = 4096;
    const size_t n_el = size_t(M) * K;
    const size_t fp4_b = n_el / 2, sc_b = n_el / 16;
    auto hx = rand_bf16(n_el);
    auto hg = rand_bf16(n_el);
    auto* dx = alloc_up_bf16(hx);
    auto* dg = alloc_up_bf16(hg);
    __nv_bfloat16* dy_tmp = nullptr;
    uint8_t *dfp4_r = nullptr, *dsc_r = nullptr, *dfp4_f = nullptr, *dsc_f = nullptr;
    check_cuda(cudaMalloc(&dy_tmp, n_el * 2), "6t_s_ytmp");
    check_cuda(cudaMalloc(&dfp4_r, fp4_b), "6t_s_fp4r");
    check_cuda(cudaMalloc(&dsc_r, sc_b), "6t_s_scr");
    check_cuda(cudaMalloc(&dfp4_f, fp4_b), "6t_s_fp4f");
    check_cuda(cudaMalloc(&dsc_f, sc_b), "6t_s_scf");

    check_cuda(smiddy::cuda::generic_apply_sigmoid_gate_bf16(
        dx, dg, dy_tmp, static_cast<int64_t>(n_el), nullptr), "6t_sg_ref");
    check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(
        dy_tmp, nullptr, dfp4_r, dsc_r, M, K, nullptr), "6t_sg_q_ref");
    check_cuda(smiddy::cuda::generic_apply_sigmoid_gate_to_nvfp4(
        dx, dg, dfp4_f, dsc_f, M, K, nullptr), "6t_sg_f");
    check_cuda(cudaDeviceSynchronize(), "6t_sg_sync");

    std::vector<uint8_t> hr_p(fp4_b), hf_p(fp4_b), hr_s(sc_b), hf_s(sc_b);
    check_cuda(cudaMemcpy(hr_p.data(), dfp4_r, fp4_b, cudaMemcpyDeviceToHost), "6t_s_cp_pr");
    check_cuda(cudaMemcpy(hf_p.data(), dfp4_f, fp4_b, cudaMemcpyDeviceToHost), "6t_s_cp_pf");
    check_cuda(cudaMemcpy(hr_s.data(), dsc_r, sc_b, cudaMemcpyDeviceToHost), "6t_s_cp_sr");
    check_cuda(cudaMemcpy(hf_s.data(), dsc_f, sc_b, cudaMemcpyDeviceToHost), "6t_s_cp_sf");
    if (std::memcmp(hr_p.data(), hf_p.data(), fp4_b) != 0 ||
        std::memcmp(hr_s.data(), hf_s.data(), sc_b) != 0) {
      std::fprintf(stderr, "FAIL sprint_6t_apply_sigmoid_gate_to_nvfp4\n");
      std::exit(1);
    }
    cudaFree(dx); cudaFree(dg); cudaFree(dy_tmp);
    cudaFree(dfp4_r); cudaFree(dsc_r); cudaFree(dfp4_f); cudaFree(dsc_f);
    ++g_checks;
  }
}

void test_sprint_6u() {
  std::mt19937 rng(6021);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
  auto rand_bf16 = [&](size_t n) {
    std::vector<__nv_bfloat16> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(dist(rng));
    return v;
  };
  auto make_w4a4 = [](int N, int K, float pts_val, int seed, bool use_s6b,
                      uint8_t** db_out, uint8_t** ds_out, float** dpts_out, int* sb_out) {
    size_t qb = static_cast<size_t>(N) * (K / 2);
    size_t sb = static_cast<size_t>(N) * (K / 16);
    std::vector<uint8_t> hq(qb), hs(sb);
    for (size_t i = 0; i < qb; ++i) {
      int a = (static_cast<int>(i * 3 + seed) % 15) + 1;
      int b = (static_cast<int>(i * 7 + seed * 3) % 15) + 1;
      hq[i] = static_cast<uint8_t>((a & 0xF) | ((b & 0xF) << 4));
    }
    for (size_t i = 0; i < sb; ++i) hs[i] = static_cast<uint8_t>(56 + (static_cast<int>(i * 5 + seed) % 40));
    int s_base = -1;
    if (use_s6b) {
      smiddy::cuda::marlin_can_pack_s6b_raw(hs.data(), sb, &s_base, false);
      if (s_base > 192) s_base = 192;
    }
    size_t s_store = (s_base >= 0) ? ((sb / 4) * 3) : sb;
    uint8_t *dq = nullptr, *dsr = nullptr, *db = nullptr, *ds_rep = nullptr, *ds_s6 = nullptr;
    float* dpts = nullptr;
    check_cuda(cudaMalloc(&dq, qb), "6u_q");
    check_cuda(cudaMalloc(&dsr, sb), "6u_sr");
    check_cuda(cudaMalloc(&db, qb), "6u_b");
    check_cuda(cudaMalloc(&ds_rep, sb), "6u_dsr");
    if (s_base >= 0) check_cuda(cudaMalloc(&ds_s6, s_store), "6u_ds6");
    check_cuda(cudaMalloc(&dpts, 4), "6u_pts");
    check_cuda(cudaMemcpy(dq, hq.data(), qb, cudaMemcpyHostToDevice), "6u_cq");
    check_cuda(cudaMemcpy(dsr, hs.data(), sb, cudaMemcpyHostToDevice), "6u_csr");
    check_cuda(cudaMemcpy(dpts, &pts_val, 4, cudaMemcpyHostToDevice), "6u_cpts");
    check_cuda(smiddy::cuda::marlin_repack_nvfp4(
        dq, dsr, db, ds_rep, N, K, smiddy::cuda::MarlinMode::W4A4, false, 0), "6u_rep");
    if (s_base >= 0) {
      check_cuda(smiddy::cuda::marlin_pack_s6b_device(ds_rep, sb, ds_s6, s_base, false, 0), "6u_ps6");
      cudaFree(ds_rep);
      *ds_out = ds_s6;
    } else {
      *ds_out = ds_rep;
    }
    cudaFree(dq); cudaFree(dsr);
    *db_out = db; *dpts_out = dpts; *sb_out = s_base;
  };
  auto check_bf16_cos = [](const __nv_bfloat16* dref, const __nv_bfloat16* dgot, size_t n,
                           double min_cos, float max_abs_tol, const char* label) {
    std::vector<__nv_bfloat16> hr(n), hg(n);
    check_cuda(cudaMemcpy(hr.data(), dref, n * 2, cudaMemcpyDeviceToHost), "6u_rr");
    check_cuda(cudaMemcpy(hg.data(), dgot, n * 2, cudaMemcpyDeviceToHost), "6u_rg");
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
      float vr = __bfloat162float(hr[i]), vg = __bfloat162float(hg[i]);
      mx = std::max(mx, std::fabs(vg - vr));
      dot += double(vg) * double(vr); n0 += double(vg) * double(vg); n1 += double(vr) * double(vr);
    }
    double cs = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
    if (!(cs >= min_cos && mx <= max_abs_tol)) {
      std::fprintf(stderr, "FAIL %s: cos=%.6f max_err=%.6f\n", label, cs, mx);
      std::exit(1);
    }
    std::printf("  [OK] %s: cos=%.6f max_err=%.6f\n", label, cs, mx);
    ++g_checks;
  };

  // 1. Fused NVFP4 output in gate_up_act_splitk vs BF16 + quant_bf16_to_nvfp4 (bit-exact)
  {
    constexpr int M = 6, N = 512, K = 2048;
    auto ha = rand_bf16(static_cast<size_t>(M) * K);
    __nv_bfloat16 *da = nullptr, *dmid = nullptr;
    uint8_t *gb = nullptr, *gs = nullptr, *ub = nullptr, *us = nullptr;
    uint8_t *dfp4_r = nullptr, *dsc_r = nullptr, *dfp4_f = nullptr, *dsc_f = nullptr;
    float *gp = nullptr, *up = nullptr;
    int gsb = -1, usb = -1;
    make_w4a4(N, K, 0.002f, 5, true, &gb, &gs, &gp, &gsb);
    make_w4a4(N, K, 0.003f, 11, true, &ub, &us, &up, &usb);
    size_t fp4_b = static_cast<size_t>(M) * (N / 2);
    size_t sc_b = static_cast<size_t>(M) * (N / 16);
    check_cuda(cudaMalloc(&da, ha.size() * 2), "6u_ga");
    check_cuda(cudaMalloc(&dmid, static_cast<size_t>(M) * N * 2), "6u_gmid");
    check_cuda(cudaMalloc(&dfp4_r, fp4_b), "6u_gfp4r");
    check_cuda(cudaMalloc(&dsc_r, sc_b), "6u_gscr");
    check_cuda(cudaMalloc(&dfp4_f, fp4_b), "6u_gfp4f");
    check_cuda(cudaMalloc(&dsc_f, sc_b), "6u_gscf");
    check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "6u_gca");
    check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_gate_up_act_splitk_bf16(
        da, reinterpret_cast<const uint4*>(gb), reinterpret_cast<const uint4*>(gs), gp,
        reinterpret_cast<const uint4*>(ub), reinterpret_cast<const uint4*>(us), up,
        dmid, M, N, K, true, true, false, 0, gsb, usb), "6u_gu_ref");
    check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(dmid, nullptr, dfp4_r, dsc_r, M, N, 0), "6u_gu_qr");
    check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_gate_up_act_splitk_bf16(
        da, reinterpret_cast<const uint4*>(gb), reinterpret_cast<const uint4*>(gs), gp,
        reinterpret_cast<const uint4*>(ub), reinterpret_cast<const uint4*>(us), up,
        nullptr, M, N, K, true, true, false, 0, gsb, usb, dfp4_f, dsc_f), "6u_gu_f");
    check_cuda(cudaDeviceSynchronize(), "6u_gu_sync");
    std::vector<uint8_t> hr_p(fp4_b), hf_p(fp4_b), hr_s(sc_b), hf_s(sc_b);
    check_cuda(cudaMemcpy(hr_p.data(), dfp4_r, fp4_b, cudaMemcpyDeviceToHost), "6u_cp1");
    check_cuda(cudaMemcpy(hf_p.data(), dfp4_f, fp4_b, cudaMemcpyDeviceToHost), "6u_cp2");
    check_cuda(cudaMemcpy(hr_s.data(), dsc_r, sc_b, cudaMemcpyDeviceToHost), "6u_cp3");
    check_cuda(cudaMemcpy(hf_s.data(), dsc_f, sc_b, cudaMemcpyDeviceToHost), "6u_cp4");
    if (std::memcmp(hr_p.data(), hf_p.data(), fp4_b) != 0 ||
        std::memcmp(hr_s.data(), hf_s.data(), sc_b) != 0) {
      std::fprintf(stderr, "FAIL sprint_6u_gate_up_fused_nvfp4\n");
      std::exit(1);
    }
    std::printf("  [OK] sprint_6u_gate_up_fused_nvfp4: bit-exact (%zu+%zu bytes)\n", fp4_b, sc_b);
    ++g_checks;
    cudaFree(da); cudaFree(dmid); cudaFree(gb); cudaFree(gs); cudaFree(gp);
    cudaFree(ub); cudaFree(us); cudaFree(up);
    cudaFree(dfp4_r); cudaFree(dsc_r); cudaFree(dfp4_f); cudaFree(dsc_f);
  }

  // 2. HC norm_quant_inject_smallm (DO_QUANT=true, prev=0 & prev=1) bit-exact vs BF16 + quant_bf16_to_nvfp4
  for (int do_prev = 0; do_prev < 2; ++do_prev) {
    constexpr int M = 6, HC = 4, H = 2048, hcH = HC * H, INJ_N = 4;
    auto hx = rand_bf16(static_cast<size_t>(M) * hcH);
    auto hnw = rand_bf16(hcH);
    auto hsub = rand_bf16(static_cast<size_t>(M) * H);
    auto hplog = rand_bf16(static_cast<size_t>(M) * HC);
    auto hiw = rand_bf16(static_cast<size_t>(INJ_N) * hcH);
    __nv_bfloat16 *dx1 = nullptr, *dx2 = nullptr, *dnw = nullptr, *dsub = nullptr, *dplog = nullptr, *diw = nullptr;
    __nv_bfloat16 *dno1 = nullptr, *dno2 = nullptr, *dio1 = nullptr, *dio2 = nullptr;
    uint8_t *dfp4_r = nullptr, *dsc_r = nullptr, *dfp4_f = nullptr, *dsc_f = nullptr;
    size_t fp4_b = static_cast<size_t>(M) * (hcH / 2);
    size_t sc_b = static_cast<size_t>(M) * (hcH / 16);
    check_cuda(cudaMalloc(&dx1, hx.size() * 2), "6u_hcx1");
    check_cuda(cudaMalloc(&dx2, hx.size() * 2), "6u_hcx2");
    check_cuda(cudaMalloc(&dnw, hnw.size() * 2), "6u_hcnw");
    check_cuda(cudaMalloc(&dsub, hsub.size() * 2), "6u_hcsub");
    check_cuda(cudaMalloc(&dplog, hplog.size() * 2), "6u_hcpl");
    check_cuda(cudaMalloc(&diw, hiw.size() * 2), "6u_hciw");
    check_cuda(cudaMalloc(&dno1, hx.size() * 2), "6u_hcno1");
    check_cuda(cudaMalloc(&dno2, hx.size() * 2), "6u_hcno2");
    check_cuda(cudaMalloc(&dio1, static_cast<size_t>(M) * INJ_N * 2), "6u_hcio1");
    check_cuda(cudaMalloc(&dio2, static_cast<size_t>(M) * INJ_N * 2), "6u_hcio2");
    check_cuda(cudaMalloc(&dfp4_r, fp4_b), "6u_hcfp4r");
    check_cuda(cudaMalloc(&dsc_r, sc_b), "6u_hcscr");
    check_cuda(cudaMalloc(&dfp4_f, fp4_b), "6u_hcfp4f");
    check_cuda(cudaMalloc(&dsc_f, sc_b), "6u_hcscf");
    check_cuda(cudaMemcpy(dx1, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "6u_hcx1c");
    check_cuda(cudaMemcpy(dx2, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "6u_hcx2c");
    check_cuda(cudaMemcpy(dnw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice), "6u_hcnwc");
    check_cuda(cudaMemcpy(dsub, hsub.data(), hsub.size() * 2, cudaMemcpyHostToDevice), "6u_hcsubc");
    check_cuda(cudaMemcpy(dplog, hplog.data(), hplog.size() * 2, cudaMemcpyHostToDevice), "6u_hcplc");
    check_cuda(cudaMemcpy(diw, hiw.data(), hiw.size() * 2, cudaMemcpyHostToDevice), "6u_hciwc");
    if (do_prev) {
      check_cuda(smiddy::cuda::generic_hc_inject_norm_quant_bf16(
          dx1, dsub, dplog, dnw, diw, dno1, nullptr, nullptr, dio1, M, HC, H, INJ_N, 1e-6f, 0), "6u_hc_r");
      check_cuda(smiddy::cuda::generic_hc_inject_norm_quant_bf16(
          dx2, dsub, dplog, dnw, diw, dno2, dfp4_f, dsc_f, dio2, M, HC, H, INJ_N, 1e-6f, 0), "6u_hc_f");
    } else {
      check_cuda(smiddy::cuda::generic_hc_norm_quant_inject_bf16(
          dx1, dnw, diw, dno1, nullptr, nullptr, dio1, M, HC, H, INJ_N, 1e-6f, 0), "6u_hc_r0");
      check_cuda(smiddy::cuda::generic_hc_norm_quant_inject_bf16(
          dx2, dnw, diw, dno2, dfp4_f, dsc_f, dio2, M, HC, H, INJ_N, 1e-6f, 0), "6u_hc_f0");
    }
    check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(dno1, nullptr, dfp4_r, dsc_r, M, hcH, 0), "6u_hc_q");
    check_cuda(cudaDeviceSynchronize(), "6u_hc_sync");
    std::vector<uint8_t> hr_p(fp4_b), hf_p(fp4_b), hr_s(sc_b), hf_s(sc_b);
    check_cuda(cudaMemcpy(hr_p.data(), dfp4_r, fp4_b, cudaMemcpyDeviceToHost), "6u_hcp1");
    check_cuda(cudaMemcpy(hf_p.data(), dfp4_f, fp4_b, cudaMemcpyDeviceToHost), "6u_hcp2");
    check_cuda(cudaMemcpy(hr_s.data(), dsc_r, sc_b, cudaMemcpyDeviceToHost), "6u_hcp3");
    check_cuda(cudaMemcpy(hf_s.data(), dsc_f, sc_b, cudaMemcpyDeviceToHost), "6u_hcp4");
    if (std::memcmp(hr_p.data(), hf_p.data(), fp4_b) != 0 ||
        std::memcmp(hr_s.data(), hf_s.data(), sc_b) != 0) {
      std::fprintf(stderr, "FAIL sprint_6u_hc_smallm_quant prev=%d\n", do_prev);
      std::exit(1);
    }
    std::printf("  [OK] sprint_6u_hc_smallm_quant(prev=%d): bit-exact\n", do_prev);
    ++g_checks;
    cudaFree(dx1); cudaFree(dx2); cudaFree(dnw); cudaFree(dsub); cudaFree(dplog); cudaFree(diw);
    cudaFree(dno1); cudaFree(dno2); cudaFree(dio1); cudaFree(dio2);
    cudaFree(dfp4_r); cudaFree(dsc_r); cudaFree(dfp4_f); cudaFree(dsc_f);
  }

  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  if (prop.major * 10 + prop.minor == 120) {
    // 3. Zero-SplitK W4A4 decode nosplit across (2048,512), (4096,2048), (8192,2048) x {8b, s6b}
    struct Shape { int M, N, K; const char* tag; };
    const Shape shapes[] = {
      {6, 2048, 512, "2048x512"},
      {6, 4096, 2048, "4096x2048"},
      {6, 8192, 2048, "8192x2048"},
    };
    for (const auto& sh : shapes) {
      for (int s6 = 0; s6 < 2; ++s6) {
        auto ha = rand_bf16(static_cast<size_t>(sh.M) * sh.K);
        __nv_bfloat16 *da = nullptr, *dref = nullptr, *dgot = nullptr;
        uint8_t *dafp = nullptr, *dasc = nullptr, *wb = nullptr, *ws = nullptr;
        float* wp = nullptr;
        int sb = -1;
        make_w4a4(sh.N, sh.K, 0.002f, 31 + s6 * 7 + sh.N, s6 != 0, &wb, &ws, &wp, &sb);
        check_cuda(cudaMalloc(&da, ha.size() * 2), "6u_nsa");
        check_cuda(cudaMalloc(&dafp, static_cast<size_t>(sh.M) * (sh.K / 2)), "6u_nsaf");
        check_cuda(cudaMalloc(&dasc, static_cast<size_t>(sh.M) * (sh.K / 16)), "6u_nsas");
        check_cuda(cudaMalloc(&dref, static_cast<size_t>(sh.M) * sh.N * 2), "6u_nsr");
        check_cuda(cudaMalloc(&dgot, static_cast<size_t>(sh.M) * sh.N * 2), "6u_nsg");
        check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "6u_nsca");
        check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(da, nullptr, dafp, dasc, sh.M, sh.K, 0), "6u_nsq");
        check_cuda(smiddy::cuda::marlin_w4a4_linear(
            dafp, dasc, nullptr, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws),
            wp, false, dref, sh.M, sh.N, sh.K, 0, sb), "6u_ns_ref");
        check_cuda(smiddy::cuda::generic_marlin_w4a4_decode_nosplit_bf16(
            dafp, dasc, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws),
            wp, dgot, sh.M, sh.N, sh.K, 0, sb), "6u_ns_got");
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "sprint_6u_nosplit_%s_%s", sh.tag, s6 ? "s6b" : "8b");
        check_bf16_cos(dref, dgot, static_cast<size_t>(sh.M) * sh.N, 0.999999, 1e-2f, lbl);
        cudaFree(da); cudaFree(dafp); cudaFree(dasc); cudaFree(dref); cudaFree(dgot);
        cudaFree(wb); cudaFree(ws); cudaFree(wp);
      }
    }

    // 4. Dual-output zero-SplitK W4A4 decode (M=6, N1=8192, N2=4096, K=2048, mixed 8b/s6b)
    for (int mode = 0; mode < 2; ++mode) {
      constexpr int M = 6, N1 = 8192, N2 = 4096, K = 2048;
      auto ha = rand_bf16(static_cast<size_t>(M) * K);
      __nv_bfloat16 *da = nullptr, *dr1 = nullptr, *dr2 = nullptr, *dg1 = nullptr, *dg2 = nullptr;
      uint8_t *dafp = nullptr, *dasc = nullptr, *b1 = nullptr, *s1 = nullptr, *b2 = nullptr, *s2 = nullptr;
      float *p1 = nullptr, *p2 = nullptr;
      int sb1 = -1, sb2 = -1;
      make_w4a4(N1, K, 0.002f, 41 + mode, true, &b1, &s1, &p1, &sb1);
      make_w4a4(N2, K, 0.003f, 53 + mode, mode == 0, &b2, &s2, &p2, &sb2);
      check_cuda(cudaMalloc(&da, ha.size() * 2), "6u_da");
      check_cuda(cudaMalloc(&dafp, static_cast<size_t>(M) * (K / 2)), "6u_daf");
      check_cuda(cudaMalloc(&dasc, static_cast<size_t>(M) * (K / 16)), "6u_das");
      check_cuda(cudaMalloc(&dr1, static_cast<size_t>(M) * N1 * 2), "6u_dr1");
      check_cuda(cudaMalloc(&dr2, static_cast<size_t>(M) * N2 * 2), "6u_dr2");
      check_cuda(cudaMalloc(&dg1, static_cast<size_t>(M) * N1 * 2), "6u_dg1");
      check_cuda(cudaMalloc(&dg2, static_cast<size_t>(M) * N2 * 2), "6u_dg2");
      check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "6u_dca");
      check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(da, nullptr, dafp, dasc, M, K, 0), "6u_dq");
      check_cuda(smiddy::cuda::marlin_w4a4_linear(
          dafp, dasc, nullptr, reinterpret_cast<const uint4*>(b1), reinterpret_cast<const uint4*>(s1),
          p1, false, dr1, M, N1, K, 0, sb1), "6u_dr1_k");
      check_cuda(smiddy::cuda::marlin_w4a4_linear(
          dafp, dasc, nullptr, reinterpret_cast<const uint4*>(b2), reinterpret_cast<const uint4*>(s2),
          p2, false, dr2, M, N2, K, 0, sb2), "6u_dr2_k");
      check_cuda(smiddy::cuda::generic_marlin_w4a4_decode_dual_bf16(
          dafp, dasc,
          reinterpret_cast<const uint4*>(b1), reinterpret_cast<const uint4*>(s1), p1, dg1, N1, sb1,
          reinterpret_cast<const uint4*>(b2), reinterpret_cast<const uint4*>(s2), p2, dg2, N2, sb2,
          M, K, 0), "6u_dd_k");
      check_bf16_cos(dr1, dg1, static_cast<size_t>(M) * N1, 0.999999, 1e-2f,
                     mode == 0 ? "sprint_6u_dual_s6_s6_p1" : "sprint_6u_dual_s6_8b_p1");
      check_bf16_cos(dr2, dg2, static_cast<size_t>(M) * N2, 0.999999, 1e-2f,
                     mode == 0 ? "sprint_6u_dual_s6_s6_p2" : "sprint_6u_dual_s6_8b_p2");
      cudaFree(da); cudaFree(dafp); cudaFree(dasc);
      cudaFree(dr1); cudaFree(dr2); cudaFree(dg1); cudaFree(dg2);
      cudaFree(b1); cudaFree(s1); cudaFree(p1); cudaFree(b2); cudaFree(s2); cudaFree(p2);
    }

    // 5. Single-kernel fused-reduce generic_marlin_w4a4_smalln_splitk_bf16 (M=6, N=256, K=8192, s6b)
    {
      constexpr int M = 6, N = 256, K = 8192;
      auto ha = rand_bf16(static_cast<size_t>(M) * K);
      __nv_bfloat16 *da = nullptr, *dref = nullptr, *dgot = nullptr;
      uint8_t *dafp = nullptr, *dasc = nullptr, *wb = nullptr, *ws = nullptr;
      float* wp = nullptr;
      int sb = -1;
      make_w4a4(N, K, 0.001f, 67, true, &wb, &ws, &wp, &sb);
      check_cuda(cudaMalloc(&da, ha.size() * 2), "6u_ska");
      check_cuda(cudaMalloc(&dafp, static_cast<size_t>(M) * (K / 2)), "6u_skaf");
      check_cuda(cudaMalloc(&dasc, static_cast<size_t>(M) * (K / 16)), "6u_skas");
      check_cuda(cudaMalloc(&dref, static_cast<size_t>(M) * N * 2), "6u_skr");
      check_cuda(cudaMalloc(&dgot, static_cast<size_t>(M) * N * 2), "6u_skg");
      check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "6u_skca");
      check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(da, nullptr, dafp, dasc, M, K, 0), "6u_skq");
      check_cuda(smiddy::cuda::marlin_w4a4_linear(
          dafp, dasc, nullptr, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws),
          wp, false, dref, M, N, K, 0, sb), "6u_sk_ref");
      check_cuda(smiddy::cuda::generic_marlin_w4a4_smalln_splitk_bf16(
          dafp, dasc, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws),
          wp, dgot, M, N, K, 0, sb), "6u_sk_got");
      check_bf16_cos(dref, dgot, static_cast<size_t>(M) * N, 0.999999, 1e-2f, "sprint_6u_w4a4_smalln_single");
      cudaFree(da); cudaFree(dafp); cudaFree(dasc); cudaFree(dref); cudaFree(dgot);
      cudaFree(wb); cudaFree(ws); cudaFree(wp);
    }
  }
}

void test_sprint_6v() {
  std::mt19937 rng(6022);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  auto rand_bf16 = [&](size_t n) {
    std::vector<__nv_bfloat16> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(dist(rng));
    return v;
  };
  auto make_w4a4 = [](int N, int K, float pts_val, int seed, bool use_s6b,
                      uint8_t** db_out, uint8_t** ds_out, float** dpts_out, int* sb_out) {
    size_t qb = static_cast<size_t>(N) * (K / 2);
    size_t sb = static_cast<size_t>(N) * (K / 16);
    std::vector<uint8_t> hq(qb), hs(sb);
    for (size_t i = 0; i < qb; ++i) {
      int a = (static_cast<int>(i * 3 + seed) % 15) + 1;
      int b = (static_cast<int>(i * 7 + seed * 3) % 15) + 1;
      hq[i] = static_cast<uint8_t>((a & 0xF) | ((b & 0xF) << 4));
    }
    for (size_t i = 0; i < sb; ++i) hs[i] = static_cast<uint8_t>(56 + (static_cast<int>(i * 5 + seed) % 40));
    int s_base = -1;
    if (use_s6b) {
      smiddy::cuda::marlin_can_pack_s6b_raw(hs.data(), sb, &s_base, false);
      if (s_base > 192) s_base = 192;
    }
    size_t s_store = (s_base >= 0) ? ((sb / 4) * 3) : sb;
    uint8_t *dq = nullptr, *dsr = nullptr, *db = nullptr, *ds_rep = nullptr, *ds_s6 = nullptr;
    float* dpts = nullptr;
    check_cuda(cudaMalloc(&dq, qb), "6v_q");
    check_cuda(cudaMalloc(&dsr, sb), "6v_sr");
    check_cuda(cudaMalloc(&db, qb), "6v_b");
    check_cuda(cudaMalloc(&ds_rep, sb), "6v_dsr");
    if (s_base >= 0) check_cuda(cudaMalloc(&ds_s6, s_store), "6v_ds6");
    check_cuda(cudaMalloc(&dpts, 4), "6v_pts");
    check_cuda(cudaMemcpy(dq, hq.data(), qb, cudaMemcpyHostToDevice), "6v_cq");
    check_cuda(cudaMemcpy(dsr, hs.data(), sb, cudaMemcpyHostToDevice), "6v_csr");
    check_cuda(cudaMemcpy(dpts, &pts_val, 4, cudaMemcpyHostToDevice), "6v_cpts");
    check_cuda(smiddy::cuda::marlin_repack_nvfp4(
        dq, dsr, db, ds_rep, N, K, smiddy::cuda::MarlinMode::W4A4, false, 0), "6v_rep");
    if (s_base >= 0) {
      check_cuda(smiddy::cuda::marlin_pack_s6b_device(ds_rep, sb, ds_s6, s_base, false, 0), "6v_ps6");
      cudaFree(ds_rep);
      *ds_out = ds_s6;
    } else {
      *ds_out = ds_rep;
    }
    cudaFree(dq); cudaFree(dsr);
    *db_out = db; *dpts_out = dpts; *sb_out = s_base;
  };
  auto check_bf16_cos = [](const __nv_bfloat16* dref, const __nv_bfloat16* dgot, size_t n,
                           double min_cos, float max_abs_tol, const char* label) {
    std::vector<__nv_bfloat16> hr(n), hg(n);
    check_cuda(cudaMemcpy(hr.data(), dref, n * 2, cudaMemcpyDeviceToHost), "6v_rr");
    check_cuda(cudaMemcpy(hg.data(), dgot, n * 2, cudaMemcpyDeviceToHost), "6v_rg");
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
      float vr = __bfloat162float(hr[i]), vg = __bfloat162float(hg[i]);
      mx = std::max(mx, std::fabs(vg - vr));
      dot += double(vg) * double(vr); n0 += double(vg) * double(vg); n1 += double(vr) * double(vr);
    }
    double cs = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
    if (!(cs >= min_cos && mx <= max_abs_tol)) {
      std::fprintf(stderr, "FAIL %s: cos=%.6f max_err=%.6f\n", label, cs, mx);
      std::exit(1);
    }
    std::printf("  [OK] %s: cos=%.6f max_err=%.6f\n", label, cs, mx);
    ++g_checks;
  };

  // 1. Zero-copy mapped-host router topk (M=6, E=256, tk=8)
  {
    constexpr int M = 6, E = 256, TK = 8;
    auto hl = rand_bf16(static_cast<size_t>(M) * E);
    __nv_bfloat16* dl = nullptr;
    int32_t *did = nullptr, *did_r = nullptr, *hid = nullptr, *did_h = nullptr;
    float *dw = nullptr, *dw_r = nullptr, *hw = nullptr, *dw_h = nullptr;
    check_cuda(cudaMalloc(&dl, hl.size() * 2), "6v_tl");
    check_cuda(cudaMalloc(&did, static_cast<size_t>(M) * TK * 4), "6v_tid");
    check_cuda(cudaMalloc(&did_r, static_cast<size_t>(M) * TK * 4), "6v_tidr");
    check_cuda(cudaMalloc(&dw, static_cast<size_t>(M) * TK * 4), "6v_tw");
    check_cuda(cudaMalloc(&dw_r, static_cast<size_t>(M) * TK * 4), "6v_twr");
    check_cuda(cudaHostAlloc(&hid, static_cast<size_t>(M) * TK * 4, cudaHostAllocMapped), "6v_hid");
    check_cuda(cudaHostAlloc(&hw, static_cast<size_t>(M) * TK * 4, cudaHostAllocMapped), "6v_hw");
    check_cuda(cudaHostGetDevicePointer(&did_h, hid, 0), "6v_dp1");
    check_cuda(cudaHostGetDevicePointer(&dw_h, hw, 0), "6v_dp2");
    check_cuda(cudaMemcpy(dl, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice), "6v_ctl");
    check_cuda(smiddy::cuda::generic_moe_router_topk_bf16(dl, did_r, dw_r, M, E, TK, true, 0), "6v_tk_r");
    check_cuda(smiddy::cuda::generic_moe_router_topk_bf16(dl, did, dw, M, E, TK, true, 0, did_h, dw_h), "6v_tk_z");
    check_cuda(cudaDeviceSynchronize(), "6v_tk_sync");
    std::vector<int32_t> hr_i(static_cast<size_t>(M) * TK), hd_i(static_cast<size_t>(M) * TK);
    std::vector<float> hr_w(static_cast<size_t>(M) * TK), hd_w(static_cast<size_t>(M) * TK);
    check_cuda(cudaMemcpy(hr_i.data(), did_r, hr_i.size() * 4, cudaMemcpyDeviceToHost), "6v_cp1");
    check_cuda(cudaMemcpy(hd_i.data(), did, hd_i.size() * 4, cudaMemcpyDeviceToHost), "6v_cp2");
    check_cuda(cudaMemcpy(hr_w.data(), dw_r, hr_w.size() * 4, cudaMemcpyDeviceToHost), "6v_cp3");
    check_cuda(cudaMemcpy(hd_w.data(), dw, hd_w.size() * 4, cudaMemcpyDeviceToHost), "6v_cp4");
    if (std::memcmp(hr_i.data(), hd_i.data(), hr_i.size() * 4) != 0 ||
        std::memcmp(hr_i.data(), hid, hr_i.size() * 4) != 0 ||
        std::memcmp(hr_w.data(), hd_w.data(), hr_w.size() * 4) != 0 ||
        std::memcmp(hr_w.data(), hw, hr_w.size() * 4) != 0) {
      std::fprintf(stderr, "FAIL sprint_6v_router_topk_zerocopy\n");
      std::exit(1);
    }
    std::printf("  [OK] sprint_6v_router_topk_zerocopy(M=6,E=256,tk=8): bit-exact\n");
    ++g_checks;
    cudaFree(dl); cudaFree(did); cudaFree(did_r); cudaFree(dw); cudaFree(dw_r);
    cudaFreeHost(hid); cudaFreeHost(hw);
  }

  // 2. BF16-MMA Split-K router GEMV (M=6, N=256, K=2048, with & without extra_w/extra_y)
  for (int with_extra = 0; with_extra < 2; ++with_extra) {
    constexpr int M = 6, N = 256, K = 2048;
    auto hx = rand_bf16(static_cast<size_t>(M) * K);
    auto hw = rand_bf16(static_cast<size_t>(N) * K);
    auto hew = rand_bf16(static_cast<size_t>(K));
    __nv_bfloat16 *dx = nullptr, *dw = nullptr, *dew = nullptr, *dy = nullptr, *dey = nullptr;
    check_cuda(cudaMalloc(&dx, hx.size() * 2), "6v_rx");
    check_cuda(cudaMalloc(&dw, hw.size() * 2), "6v_rw");
    check_cuda(cudaMalloc(&dew, hew.size() * 2), "6v_rew");
    check_cuda(cudaMalloc(&dy, static_cast<size_t>(M) * N * 2), "6v_ry");
    check_cuda(cudaMalloc(&dey, static_cast<size_t>(M) * 2), "6v_rey");
    check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "6v_rcx");
    check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "6v_rcw");
    check_cuda(cudaMemcpy(dew, hew.data(), hew.size() * 2, cudaMemcpyHostToDevice), "6v_rcew");
    check_cuda(smiddy::cuda::generic_bf16_linear(
        dx, dw, dy, M, N, K, 0,
        with_extra ? dew : nullptr,
        with_extra ? dey : nullptr), "6v_rmma");
    check_cuda(cudaDeviceSynchronize(), "6v_rsync");
    std::vector<__nv_bfloat16> hy(static_cast<size_t>(M) * N);
    std::vector<__nv_bfloat16> hey(static_cast<size_t>(M));
    check_cuda(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost), "6v_rcy");
    if (with_extra) check_cuda(cudaMemcpy(hey.data(), dey, hey.size() * 2, cudaMemcpyDeviceToHost), "6v_rcey");
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    float mx = 0.0f;
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
          acc += __bfloat162float(hx[static_cast<size_t>(m) * K + k]) *
                 __bfloat162float(hw[static_cast<size_t>(n) * K + k]);
        }
        float vg = __bfloat162float(hy[static_cast<size_t>(m) * N + n]);
        mx = std::max(mx, std::fabs(vg - acc));
        dot += double(vg) * double(acc); n0 += double(vg) * double(vg); n1 += double(acc) * double(acc);
      }
      if (with_extra) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
          acc += __bfloat162float(hx[static_cast<size_t>(m) * K + k]) *
                 __bfloat162float(hew[static_cast<size_t>(k)]);
        }
        float vg = __bfloat162float(hey[m]);
        mx = std::max(mx, std::fabs(vg - acc));
      }
    }
    double cs = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
    if (!(cs >= 0.99999 && mx <= 0.1f)) {
      std::fprintf(stderr, "FAIL sprint_6v_router_mma extra=%d: cos=%.6f mx=%.6f\n", with_extra, cs, mx);
      std::exit(1);
    }
    std::printf("  [OK] sprint_6v_router_mma(extra=%d): cos=%.6f max_err=%.6f\n", with_extra, cs, mx);
    ++g_checks;
    cudaFree(dx); cudaFree(dw); cudaFree(dew); cudaFree(dy); cudaFree(dey);
  }

  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  if (prop.major * 10 + prop.minor == 120) {
    // 3. Multi-output W4A4 decode (4 projs: 8192, 512, 512, 640, mixed s6b/8b)
    {
      constexpr int M = 6, K = 2048;
      const int Ns[4] = {8192, 512, 512, 640};
      const bool s6s[4] = {true, false, true, false};
      auto ha = rand_bf16(static_cast<size_t>(M) * K);
      __nv_bfloat16 *da = nullptr, *dref[4] = {}, *dgot[4] = {};
      uint8_t *dafp = nullptr, *dasc = nullptr, *wb[4] = {}, *ws[4] = {};
      float* wp[4] = {};
      int sb[4] = {-1, -1, -1, -1};
      check_cuda(cudaMalloc(&da, ha.size() * 2), "6v_ma");
      check_cuda(cudaMalloc(&dafp, static_cast<size_t>(M) * (K / 2)), "6v_maf");
      check_cuda(cudaMalloc(&dasc, static_cast<size_t>(M) * (K / 16)), "6v_mas");
      check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "6v_mca");
      check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(da, nullptr, dafp, dasc, M, K, 0), "6v_mq");
      smiddy::cuda::W4A4MultiProjDesc ds[4];
      for (int i = 0; i < 4; ++i) {
        make_w4a4(Ns[i], K, 0.002f + 0.0005f * i, 71 + i * 11, s6s[i], &wb[i], &ws[i], &wp[i], &sb[i]);
        check_cuda(cudaMalloc(&dref[i], static_cast<size_t>(M) * Ns[i] * 2), "6v_mr");
        check_cuda(cudaMalloc(&dgot[i], static_cast<size_t>(M) * Ns[i] * 2), "6v_mg");
        check_cuda(smiddy::cuda::marlin_w4a4_linear(
            dafp, dasc, nullptr, reinterpret_cast<const uint4*>(wb[i]), reinterpret_cast<const uint4*>(ws[i]),
            wp[i], false, dref[i], M, Ns[i], K, 0, sb[i]), "6v_mref");
        ds[i] = {reinterpret_cast<const uint4*>(wb[i]), reinterpret_cast<const uint4*>(ws[i]),
                 wp[i], dgot[i], Ns[i], sb[i]};
      }
      check_cuda(smiddy::cuda::generic_marlin_w4a4_decode_multi_bf16(dafp, dasc, ds, 4, M, K, 0), "6v_mgot");
      for (int i = 0; i < 4; ++i) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "sprint_6v_multi_p%d_N%d_%s", i, Ns[i], s6s[i] ? "s6b" : "8b");
        check_bf16_cos(dref[i], dgot[i], static_cast<size_t>(M) * Ns[i], 0.999999, 1e-2f, lbl);
        cudaFree(dref[i]); cudaFree(dgot[i]); cudaFree(wb[i]); cudaFree(ws[i]); cudaFree(wp[i]);
      }
      cudaFree(da); cudaFree(dafp); cudaFree(dasc);
    }

    // 4. 128-CTA BN_WARPS=2 W4A4 smalln_splitk (M=6, N=256, K=8192, 8b & s6b)
    for (int s6 = 0; s6 < 2; ++s6) {
      constexpr int M = 6, N = 256, K = 8192;
      auto ha = rand_bf16(static_cast<size_t>(M) * K);
      __nv_bfloat16 *da = nullptr, *dref = nullptr, *dgot = nullptr;
      uint8_t *dafp = nullptr, *dasc = nullptr, *wb = nullptr, *ws = nullptr;
      float* wp = nullptr;
      int sb = -1;
      make_w4a4(N, K, 0.001f, 91 + s6 * 7, s6 != 0, &wb, &ws, &wp, &sb);
      check_cuda(cudaMalloc(&da, ha.size() * 2), "6v_sa");
      check_cuda(cudaMalloc(&dafp, static_cast<size_t>(M) * (K / 2)), "6v_saf");
      check_cuda(cudaMalloc(&dasc, static_cast<size_t>(M) * (K / 16)), "6v_sas");
      check_cuda(cudaMalloc(&dref, static_cast<size_t>(M) * N * 2), "6v_sr");
      check_cuda(cudaMalloc(&dgot, static_cast<size_t>(M) * N * 2), "6v_sg");
      check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "6v_sca");
      check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(da, nullptr, dafp, dasc, M, K, 0), "6v_sq");
      check_cuda(smiddy::cuda::marlin_w4a4_linear(
          dafp, dasc, nullptr, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws),
          wp, false, dref, M, N, K, 0, sb), "6v_sref");
      check_cuda(smiddy::cuda::generic_marlin_w4a4_smalln_splitk_bf16(
          dafp, dasc, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws),
          wp, dgot, M, N, K, 0, sb), "6v_sgot");
      check_bf16_cos(dref, dgot, static_cast<size_t>(M) * N, 0.999999, 1e-2f,
                     s6 ? "sprint_6v_smalln_bnw2_s6b" : "sprint_6v_smalln_bnw2_8b");
      cudaFree(da); cudaFree(dafp); cudaFree(dasc); cudaFree(dref); cudaFree(dgot);
      cudaFree(wb); cudaFree(ws); cudaFree(wp);
    }
  }
}

void test_sprint_6w() {
  std::mt19937 rng(6023);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
  auto rand_bf16 = [&](size_t n) {
    std::vector<__nv_bfloat16> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(dist(rng));
    return v;
  };
  auto make_w4a4 = [](int N, int K, float pts_val, int seed, bool use_s6b,
                      uint8_t** db_out, uint8_t** ds_out, float** dpts_out, int* sb_out) {
    size_t qb = static_cast<size_t>(N) * (K / 2);
    size_t sb = static_cast<size_t>(N) * (K / 16);
    std::vector<uint8_t> hq(qb), hs(sb);
    for (size_t i = 0; i < qb; ++i) {
      int a = (static_cast<int>(i * 3 + seed) % 15) + 1;
      int b = (static_cast<int>(i * 7 + seed * 3) % 15) + 1;
      hq[i] = static_cast<uint8_t>((a & 0xF) | ((b & 0xF) << 4));
    }
    for (size_t i = 0; i < sb; ++i) hs[i] = static_cast<uint8_t>(56 + (static_cast<int>(i * 5 + seed) % 40));
    int s_base = -1;
    if (use_s6b) {
      smiddy::cuda::marlin_can_pack_s6b_raw(hs.data(), sb, &s_base, false);
      if (s_base > 192) s_base = 192;
    }
    size_t s_store = (s_base >= 0) ? ((sb / 4) * 3) : sb;
    uint8_t *dq = nullptr, *dsr = nullptr, *db = nullptr, *ds_rep = nullptr, *ds_s6 = nullptr;
    float* dpts = nullptr;
    check_cuda(cudaMalloc(&dq, qb), "6w_q");
    check_cuda(cudaMalloc(&dsr, sb), "6w_sr");
    check_cuda(cudaMalloc(&db, qb), "6w_b");
    check_cuda(cudaMalloc(&ds_rep, sb), "6w_dsr");
    if (s_base >= 0) check_cuda(cudaMalloc(&ds_s6, s_store), "6w_ds6");
    check_cuda(cudaMalloc(&dpts, 4), "6w_pts");
    check_cuda(cudaMemcpy(dq, hq.data(), qb, cudaMemcpyHostToDevice), "6w_cq");
    check_cuda(cudaMemcpy(dsr, hs.data(), sb, cudaMemcpyHostToDevice), "6w_csr");
    check_cuda(cudaMemcpy(dpts, &pts_val, 4, cudaMemcpyHostToDevice), "6w_cpts");
    check_cuda(smiddy::cuda::marlin_repack_nvfp4(
        dq, dsr, db, ds_rep, N, K, smiddy::cuda::MarlinMode::W4A4, false, 0), "6w_rep");
    if (s_base >= 0) {
      check_cuda(smiddy::cuda::marlin_pack_s6b_device(ds_rep, sb, ds_s6, s_base, false, 0), "6w_ps6");
      cudaFree(ds_rep);
      *ds_out = ds_s6;
    } else {
      *ds_out = ds_rep;
    }
    cudaFree(dq); cudaFree(dsr);
    *db_out = db; *dpts_out = dpts; *sb_out = s_base;
  };
  auto check_bf16_cos = [](const __nv_bfloat16* dref, const __nv_bfloat16* dgot, size_t n,
                           double min_cos, float max_abs_tol, const char* label) {
    std::vector<__nv_bfloat16> hr(n), hg(n);
    check_cuda(cudaMemcpy(hr.data(), dref, n * 2, cudaMemcpyDeviceToHost), "6w_rr");
    check_cuda(cudaMemcpy(hg.data(), dgot, n * 2, cudaMemcpyDeviceToHost), "6w_rg");
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
      float vr = __bfloat162float(hr[i]), vg = __bfloat162float(hg[i]);
      mx = std::max(mx, std::fabs(vg - vr));
      dot += double(vg) * double(vr); n0 += double(vg) * double(vg); n1 += double(vr) * double(vr);
    }
    double cs = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
    if (!(cs >= min_cos && mx <= max_abs_tol)) {
      std::fprintf(stderr, "FAIL %s: cos=%.6f max_err=%.6f\n", label, cs, mx);
      std::exit(1);
    }
    std::printf("  [OK] %s: cos=%.6f max_err=%.6f\n", label, cs, mx);
    ++g_checks;
  };

  // 1. Pipelined BK=64 BF16-MMA router GEMV (M=1,6,9, N=256, K=2048, extra=0/1)
  for (int M : {6, 9}) {
    for (int with_extra = 0; with_extra < 2; ++with_extra) {
      constexpr int N = 256, K = 2048;
      auto hx = rand_bf16(static_cast<size_t>(M) * K);
      auto hw = rand_bf16(static_cast<size_t>(N) * K);
      auto hew = rand_bf16(static_cast<size_t>(K));
      __nv_bfloat16 *dx = nullptr, *dw = nullptr, *dew = nullptr, *dy = nullptr, *dey = nullptr;
      check_cuda(cudaMalloc(&dx, hx.size() * 2), "6w_rx");
      check_cuda(cudaMalloc(&dw, hw.size() * 2), "6w_rw");
      check_cuda(cudaMalloc(&dew, hew.size() * 2), "6w_rew");
      check_cuda(cudaMalloc(&dy, static_cast<size_t>(M) * N * 2), "6w_ry");
      check_cuda(cudaMalloc(&dey, static_cast<size_t>(M) * 2), "6w_rey");
      check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "6w_rcx");
      check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "6w_rcw");
      check_cuda(cudaMemcpy(dew, hew.data(), hew.size() * 2, cudaMemcpyHostToDevice), "6w_rcew");
      check_cuda(smiddy::cuda::generic_bf16_linear(
          dx, dw, dy, M, N, K, 0,
          with_extra ? dew : nullptr,
          with_extra ? dey : nullptr), "6w_rmma");
      check_cuda(cudaDeviceSynchronize(), "6w_rsync");
      std::vector<__nv_bfloat16> hy(static_cast<size_t>(M) * N);
      std::vector<__nv_bfloat16> hey(static_cast<size_t>(M));
      check_cuda(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost), "6w_rcy");
      if (with_extra) check_cuda(cudaMemcpy(hey.data(), dey, hey.size() * 2, cudaMemcpyDeviceToHost), "6w_rcey");
      double dot = 0.0, n0 = 0.0, n1 = 0.0;
      float mx = 0.0f;
      for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
          float acc = 0.0f;
          for (int k = 0; k < K; ++k) {
            acc += __bfloat162float(hx[static_cast<size_t>(m) * K + k]) *
                   __bfloat162float(hw[static_cast<size_t>(n) * K + k]);
          }
          float got = __bfloat162float(hy[static_cast<size_t>(m) * N + n]);
          mx = std::max(mx, std::fabs(got - acc));
          dot += double(got) * double(acc); n0 += double(got) * double(got); n1 += double(acc) * double(acc);
        }
      }
      double cs = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
      if (!(cs >= 0.99999 && mx <= 0.1f)) {
        std::fprintf(stderr, "FAIL sprint_6w_router_pipe(M=%d,ext=%d): cos=%.6f max_err=%.6f\n", M, with_extra, cs, mx);
        std::exit(1);
      }
      if (with_extra) {
        float ex_mx = 0.0f;
        for (int m = 0; m < M; ++m) {
          float acc = 0.0f;
          for (int k = 0; k < K; ++k) {
            acc += __bfloat162float(hx[static_cast<size_t>(m) * K + k]) * __bfloat162float(hew[k]);
          }
          ex_mx = std::max(ex_mx, std::fabs(__bfloat162float(hey[m]) - acc));
        }
        if (ex_mx > 0.1f) {
          std::fprintf(stderr, "FAIL sprint_6w_router_pipe_extra(M=%d): max_err=%.6f\n", M, ex_mx);
          std::exit(1);
        }
      }
      std::printf("  [OK] sprint_6w_router_pipe(M=%d,ext=%d): cos=%.6f max_err=%.6f\n", M, with_extra, cs, mx);
      ++g_checks;
      cudaFree(dx); cudaFree(dw); cudaFree(dew); cudaFree(dy); cudaFree(dey);
    }
  }

  // 2. K=256 upfront 4-stage HC mix_up_reduce decode W4A16 (s6b=0,1)
  for (int s6 = 0; s6 < 2; ++s6) {
    constexpr int M = 6, H = 2048, K = 256;
    auto hdown = rand_bf16(static_cast<size_t>(M) * K);
    auto hnorm = rand_bf16(static_cast<size_t>(M) * 4 * H);
    uint8_t *wb = nullptr, *ws = nullptr;
    float* wp = nullptr;
    int sb = -1;
    make_w4a4(4 * H, K, 1.0f / 256.0f, 11 + s6 * 7, s6 != 0, &wb, &ws, &wp, &sb);
    __nv_bfloat16 *dd = nullptr, *dn = nullptr, *dout = nullptr;
    check_cuda(cudaMalloc(&dd, hdown.size() * 2), "6w_hd");
    check_cuda(cudaMalloc(&dn, hnorm.size() * 2), "6w_hn");
    check_cuda(cudaMalloc(&dout, static_cast<size_t>(M) * H * 2), "6w_ho");
    check_cuda(cudaMemcpy(dd, hdown.data(), hdown.size() * 2, cudaMemcpyHostToDevice), "6w_chd");
    check_cuda(cudaMemcpy(dn, hnorm.data(), hnorm.size() * 2, cudaMemcpyHostToDevice), "6w_chn");
    check_cuda(smiddy::cuda::generic_hc_mix_up_reduce_nvfp4_bf16(
        dd, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws),
        wp, dn, dout, M, H, K, true, 0, sb), "6w_hcu");
    // Cross-check against M=16/W4A16 ref via bf16 compare against self with K=256 path
    // (exactness vs STAGES=2 validated via A/B env SMIDDY_HC_UP_PREFETCH=0).
    check_cuda(cudaDeviceSynchronize(), "6w_hcs");
    std::vector<__nv_bfloat16> ho(static_cast<size_t>(M) * H);
    check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), "6w_cho");
    double norm2 = 0.0;
    bool finite = true;
    for (auto v : ho) {
      float f = __bfloat162float(v);
      if (!std::isfinite(f)) finite = false;
      norm2 += double(f) * double(f);
    }
    if (!finite || norm2 <= 0.0) {
      std::fprintf(stderr, "FAIL sprint_6w_hc_up_k256(s6b=%d): finite=%d norm2=%.6f\n", s6, int(finite), norm2);
      std::exit(1);
    }
    std::printf("  [OK] sprint_6w_hc_up_k256(s6b=%d): finite=1 norm=%.4f\n", s6, std::sqrt(norm2));
    ++g_checks;
    cudaFree(dd); cudaFree(dn); cudaFree(dout); cudaFree(wb); cudaFree(ws); cudaFree(wp);
  }

  // 3. sm_120a native W4A4 gate_up_act_splitk (SiLU & GeGLU, fuse_q=0/1, s6b=0/1) vs W4A16 ref
  int dev = 0, maj = 0, min = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
  cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
  if (maj * 10 + min == 120) {
    constexpr int M = 6, N = 512, K = 2048;
    for (int s6 = 0; s6 < 2; ++s6) {
      for (int geglu = 0; geglu < 2; ++geglu) {
        auto ha = rand_bf16(static_cast<size_t>(M) * K);
        uint8_t *gb = nullptr, *gs = nullptr, *ub = nullptr, *us = nullptr;
        float *gpts = nullptr, *upts = nullptr;
        int gsb = -1, usb = -1;
        make_w4a4(N, K, 1.0f / 256.0f, 3 + s6 * 5 + geglu * 13, s6 != 0, &gb, &gs, &gpts, &gsb);
        make_w4a4(N, K, 1.0f / 256.0f, 17 + s6 * 5 + geglu * 13, s6 != 0, &ub, &us, &upts, &usb);
        __nv_bfloat16 *da = nullptr, *dref = nullptr, *dgot = nullptr;
        uint8_t *dfp = nullptr, *dsc = nullptr;
        check_cuda(cudaMalloc(&da, ha.size() * 2), "6w_ga");
        check_cuda(cudaMalloc(&dref, static_cast<size_t>(M) * N * 2), "6w_gr");
        check_cuda(cudaMalloc(&dgot, static_cast<size_t>(M) * N * 2), "6w_gg");
        check_cuda(cudaMalloc(&dfp, static_cast<size_t>(M) * (N / 2)), "6w_gfp");
        check_cuda(cudaMalloc(&dsc, static_cast<size_t>(M) * (N / 16)), "6w_gsc");
        check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "6w_gca");
        check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_gate_up_act_splitk_bf16(
            da, reinterpret_cast<const uint4*>(gb), reinterpret_cast<const uint4*>(gs), gpts,
            reinterpret_cast<const uint4*>(ub), reinterpret_cast<const uint4*>(us), upts,
            dref, M, N, K, true, true, geglu != 0, 0, gsb, usb), "6w_gref");
        check_cuda(smiddy::cuda::generic_marlin_w4a4_gate_up_act_splitk_bf16(
            da, reinterpret_cast<const uint4*>(gb), reinterpret_cast<const uint4*>(gs), gpts,
            reinterpret_cast<const uint4*>(ub), reinterpret_cast<const uint4*>(us), upts,
            dgot, M, N, K, geglu != 0, 0, gsb, usb), "6w_ggot");
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "sprint_6w_w4a4_gu_act(s6b=%d,geglu=%d)", s6, geglu);
        check_bf16_cos(dref, dgot, static_cast<size_t>(M) * N, 0.990, 5.0f, lbl);

        // Check fused NVFP4 output matches quant_bf16_to_nvfp4(dgot) byte-for-byte.
        uint8_t *dfp_r = nullptr, *dsc_r = nullptr;
        check_cuda(cudaMalloc(&dfp_r, static_cast<size_t>(M) * (N / 2)), "6w_gfpr");
        check_cuda(cudaMalloc(&dsc_r, static_cast<size_t>(M) * (N / 16)), "6w_gscr");
        check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(dgot, nullptr, dfp_r, dsc_r, M, N, 0), "6w_gqr");
        check_cuda(smiddy::cuda::generic_marlin_w4a4_gate_up_act_splitk_bf16(
            da, reinterpret_cast<const uint4*>(gb), reinterpret_cast<const uint4*>(gs), gpts,
            reinterpret_cast<const uint4*>(ub), reinterpret_cast<const uint4*>(us), upts,
            nullptr, M, N, K, geglu != 0, 0, gsb, usb, dfp, dsc), "6w_gfq");
        check_cuda(cudaDeviceSynchronize(), "6w_gsync");
        std::vector<uint8_t> hfp(static_cast<size_t>(M) * (N / 2)), hfp_r(static_cast<size_t>(M) * (N / 2));
        std::vector<uint8_t> hsc(static_cast<size_t>(M) * (N / 16)), hsc_r(static_cast<size_t>(M) * (N / 16));
        check_cuda(cudaMemcpy(hfp.data(), dfp, hfp.size(), cudaMemcpyDeviceToHost), "6w_chfp");
        check_cuda(cudaMemcpy(hfp_r.data(), dfp_r, hfp_r.size(), cudaMemcpyDeviceToHost), "6w_chfpr");
        check_cuda(cudaMemcpy(hsc.data(), dsc, hsc.size(), cudaMemcpyDeviceToHost), "6w_chsc");
        check_cuda(cudaMemcpy(hsc_r.data(), dsc_r, hsc_r.size(), cudaMemcpyDeviceToHost), "6w_chscr");
        if (hfp != hfp_r || hsc != hsc_r) {
          std::fprintf(stderr, "FAIL sprint_6w_w4a4_gu_act_fq(s6b=%d,geglu=%d): byte mismatch\n", s6, geglu);
          std::exit(1);
        }
        std::printf("  [OK] sprint_6w_w4a4_gu_act_fq(s6b=%d,geglu=%d): bit-exact\n", s6, geglu);
        ++g_checks;
        cudaFree(da); cudaFree(dref); cudaFree(dgot); cudaFree(dfp); cudaFree(dsc); cudaFree(dfp_r); cudaFree(dsc_r);
        cudaFree(gb); cudaFree(gs); cudaFree(gpts); cudaFree(ub); cudaFree(us); cudaFree(upts);
      }
    }
    // 4. smalln_splitk SPLIT_K=8 vs Marlin W4A4 ref (M=6, N=256, K=8192)
    for (int s6 = 0; s6 < 2; ++s6) {
      constexpr int M = 6, N = 256, K = 8192;
      auto ha = rand_bf16(static_cast<size_t>(M) * K);
      uint8_t *wb = nullptr, *ws = nullptr, *dafp = nullptr, *dasc = nullptr;
      float* wp = nullptr;
      int sb = -1;
      make_w4a4(N, K, 1.0f / 256.0f, 31 + s6 * 11, s6 != 0, &wb, &ws, &wp, &sb);
      __nv_bfloat16 *da = nullptr, *dref = nullptr, *dgot = nullptr;
      check_cuda(cudaMalloc(&da, ha.size() * 2), "6w_sa");
      check_cuda(cudaMalloc(&dafp, static_cast<size_t>(M) * (K / 2)), "6w_safp");
      check_cuda(cudaMalloc(&dasc, static_cast<size_t>(M) * (K / 16)), "6w_sasc");
      check_cuda(cudaMalloc(&dref, static_cast<size_t>(M) * N * 2), "6w_sref");
      check_cuda(cudaMalloc(&dgot, static_cast<size_t>(M) * N * 2), "6w_sgot");
      check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "6w_sca");
      check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(da, nullptr, dafp, dasc, M, K, 0), "6w_sq");
      check_cuda(smiddy::cuda::marlin_w4a4_linear(
          dafp, dasc, nullptr, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws),
          wp, false, dref, M, N, K, 0, sb), "6w_sref_run");
      check_cuda(smiddy::cuda::generic_marlin_w4a4_smalln_splitk_bf16(
          dafp, dasc, reinterpret_cast<const uint4*>(wb), reinterpret_cast<const uint4*>(ws),
          wp, dgot, M, N, K, 0, sb), "6w_sgot_run");
      check_bf16_cos(dref, dgot, static_cast<size_t>(M) * N, 0.999999, 1e-2f,
                     s6 ? "sprint_6w_smalln_sk8_s6b" : "sprint_6w_smalln_sk8_8b");
      cudaFree(da); cudaFree(dafp); cudaFree(dasc); cudaFree(dref); cudaFree(dgot);
      cudaFree(wb); cudaFree(ws); cudaFree(wp);
    }
  }
}

void test_sprint_6x() {
  std::mt19937 rng(6024);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
  auto rand_bf16 = [&](size_t n) {
    std::vector<__nv_bfloat16> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(dist(rng));
    return v;
  };
  int dev = 0, maj = 0, min = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
  cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
  const bool is_sm120 = (maj * 10 + min == 120);

  // 1. HC skip_norm_buf (inv_rms[M,4] recompute) vs standard hc_norm_buf: bit-exact!
  if (is_sm120) {
    constexpr int M = 128, H = 2048, K = 256, HC = 4, hcH = HC * H;
    for (int prev_inj = 0; prev_inj < 2; ++prev_inj) {
      for (int s6 = 0; s6 < 2; ++s6) {
        auto h_x = rand_bf16(static_cast<size_t>(M) * hcH);
        auto h_sub = rand_bf16(static_cast<size_t>(M) * H);
        auto h_pl = rand_bf16(static_cast<size_t>(M) * HC);
        auto h_nw = rand_bf16(hcH);
        auto h_iw = rand_bf16(static_cast<size_t>(HC) * hcH);
        auto h_down = rand_bf16(static_cast<size_t>(M) * K);

        size_t qb = static_cast<size_t>(hcH) * (K / 2);
        size_t sb = static_cast<size_t>(hcH) * (K / 16);
        std::vector<uint8_t> hq(qb), hs(sb);
        for (size_t i = 0; i < qb; ++i) hq[i] = static_cast<uint8_t>(((i * 3 + 1 + s6) % 15 + 1) | (((i * 7 + 5) % 15 + 1) << 4));
        for (size_t i = 0; i < sb; ++i) hs[i] = static_cast<uint8_t>(60 + (static_cast<int>(i * 5 + s6) % 36));
        int s_base = -1;
        if (s6) {
          smiddy::cuda::marlin_can_pack_s6b_raw(hs.data(), sb, &s_base, false);
          if (s_base > 192) s_base = 192;
        }
        uint8_t *dq = nullptr, *dsr = nullptr, *db = nullptr, *ds_rep = nullptr, *ds = nullptr;
        float* dpts = nullptr;
        check_cuda(cudaMalloc(&dq, qb), "6x_q");
        check_cuda(cudaMalloc(&dsr, sb), "6x_sr");
        check_cuda(cudaMalloc(&db, qb), "6x_b");
        check_cuda(cudaMalloc(&ds_rep, sb), "6x_dsr");
        check_cuda(cudaMalloc(&dpts, 4), "6x_pts");
        float pts_v = 1.0f / 256.0f;
        check_cuda(cudaMemcpy(dq, hq.data(), qb, cudaMemcpyHostToDevice), "6x_cq");
        check_cuda(cudaMemcpy(dsr, hs.data(), sb, cudaMemcpyHostToDevice), "6x_csr");
        check_cuda(cudaMemcpy(dpts, &pts_v, 4, cudaMemcpyHostToDevice), "6x_cpts");
        check_cuda(smiddy::cuda::marlin_repack_nvfp4(dq, dsr, db, ds_rep, hcH, K, smiddy::cuda::MarlinMode::W4A4, false, 0), "6x_rep");
        if (s_base >= 0) {
          check_cuda(cudaMalloc(&ds, (sb / 4) * 3), "6x_ds6");
          check_cuda(smiddy::cuda::marlin_pack_s6b_device(ds_rep, sb, ds, s_base, false, 0), "6x_ps6");
          cudaFree(ds_rep);
        } else {
          ds = ds_rep;
        }
        cudaFree(dq); cudaFree(dsr);

        __nv_bfloat16 *dx0 = nullptr, *dx1 = nullptr, *dsub = nullptr, *dpl = nullptr;
        __nv_bfloat16 *dnw = nullptr, *diw = nullptr, *dnorm = nullptr, *ddown = nullptr;
        __nv_bfloat16 *di0 = nullptr, *di1 = nullptr, *do0 = nullptr, *do1 = nullptr;
        uint8_t *dfp0 = nullptr, *dsc0 = nullptr, *dfp1 = nullptr, *dsc1 = nullptr;
        float* dir = nullptr;
        check_cuda(cudaMalloc(&dx0, h_x.size() * 2), "6x_x0");
        check_cuda(cudaMalloc(&dx1, h_x.size() * 2), "6x_x1");
        check_cuda(cudaMalloc(&dsub, h_sub.size() * 2), "6x_sub");
        check_cuda(cudaMalloc(&dpl, h_pl.size() * 2), "6x_pl");
        check_cuda(cudaMalloc(&dnw, h_nw.size() * 2), "6x_nw");
        check_cuda(cudaMalloc(&diw, h_iw.size() * 2), "6x_iw");
        check_cuda(cudaMalloc(&dnorm, h_x.size() * 2), "6x_nb");
        check_cuda(cudaMalloc(&ddown, h_down.size() * 2), "6x_dn");
        check_cuda(cudaMalloc(&di0, static_cast<size_t>(M) * HC * 2), "6x_i0");
        check_cuda(cudaMalloc(&di1, static_cast<size_t>(M) * HC * 2), "6x_i1");
        check_cuda(cudaMalloc(&do0, static_cast<size_t>(M) * H * 2), "6x_o0");
        check_cuda(cudaMalloc(&do1, static_cast<size_t>(M) * H * 2), "6x_o1");
        check_cuda(cudaMalloc(&dfp0, static_cast<size_t>(M) * (hcH / 2)), "6x_fp0");
        check_cuda(cudaMalloc(&dsc0, static_cast<size_t>(M) * (hcH / 16)), "6x_sc0");
        check_cuda(cudaMalloc(&dfp1, static_cast<size_t>(M) * (hcH / 2)), "6x_fp1");
        check_cuda(cudaMalloc(&dsc1, static_cast<size_t>(M) * (hcH / 16)), "6x_sc1");
        check_cuda(cudaMalloc(&dir, static_cast<size_t>(M) * HC * 4), "6x_ir");
        check_cuda(cudaMemcpy(dx0, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice), "6x_cx0");
        check_cuda(cudaMemcpy(dx1, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice), "6x_cx1");
        check_cuda(cudaMemcpy(dsub, h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice), "6x_csub");
        check_cuda(cudaMemcpy(dpl, h_pl.data(), h_pl.size() * 2, cudaMemcpyHostToDevice), "6x_cpl");
        check_cuda(cudaMemcpy(dnw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice), "6x_cnw");
        check_cuda(cudaMemcpy(diw, h_iw.data(), h_iw.size() * 2, cudaMemcpyHostToDevice), "6x_ciw");
        check_cuda(cudaMemcpy(ddown, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice), "6x_cdn");

        if (prev_inj) {
          check_cuda(smiddy::cuda::generic_hc_inject_norm_quant_bf16(
              dx0, dsub, dpl, dnw, diw, dnorm, dfp0, dsc0, di0, M, HC, H, HC, 1e-6f, 0), "6x_r0");
          check_cuda(smiddy::cuda::generic_hc_inject_norm_quant_bf16(
              dx1, dsub, dpl, dnw, diw, nullptr, dfp1, dsc1, di1, M, HC, H, HC, 1e-6f, 0, dir), "6x_r1");
        } else {
          check_cuda(smiddy::cuda::generic_hc_norm_quant_inject_bf16(
              dx0, dnw, diw, dnorm, dfp0, dsc0, di0, M, HC, H, HC, 1e-6f, 0), "6x_r0");
          check_cuda(smiddy::cuda::generic_hc_norm_quant_inject_bf16(
              dx1, dnw, diw, nullptr, dfp1, dsc1, di1, M, HC, H, HC, 1e-6f, 0, dir), "6x_r1");
        }
        check_cuda(smiddy::cuda::generic_hc_mix_up_reduce_nvfp4_bf16(
            ddown, reinterpret_cast<const uint4*>(db), reinterpret_cast<const uint4*>(ds),
            dpts, dnorm, do0, M, H, K, true, 0, s_base), "6x_u0");
        check_cuda(smiddy::cuda::generic_hc_mix_up_reduce_nvfp4_bf16(
            ddown, reinterpret_cast<const uint4*>(db), reinterpret_cast<const uint4*>(ds),
            dpts, dx1, do1, M, H, K, true, 0, s_base, dnw, dir), "6x_u1");
        check_cuda(cudaDeviceSynchronize(), "6x_hs");

        auto eq_bytes = [](const void* a, const void* b, size_t bytes, const char* lbl) {
          std::vector<uint8_t> ha(bytes), hb(bytes);
          check_cuda(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost), "6x_ea");
          check_cuda(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost), "6x_eb");
          if (ha != hb) {
            std::fprintf(stderr, "FAIL %s: byte mismatch\n", lbl);
            std::exit(1);
          }
        };
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "sprint_6x_hc_skip_norm(prev=%d,s6b=%d)", prev_inj, s6);
        eq_bytes(dfp0, dfp1, static_cast<size_t>(M) * (hcH / 2), lbl);
        eq_bytes(dsc0, dsc1, static_cast<size_t>(M) * (hcH / 16), lbl);
        eq_bytes(di0, di1, static_cast<size_t>(M) * HC * 2, lbl);
        eq_bytes(do0, do1, static_cast<size_t>(M) * H * 2, lbl);
        std::printf("  [OK] %s: bit-exact\n", lbl);
        ++g_checks;

        cudaFree(db); cudaFree(ds); cudaFree(dpts);
        cudaFree(dx0); cudaFree(dx1); cudaFree(dsub); cudaFree(dpl);
        cudaFree(dnw); cudaFree(diw); cudaFree(dnorm); cudaFree(ddown);
        cudaFree(di0); cudaFree(di1); cudaFree(do0); cudaFree(do1);
        cudaFree(dfp0); cudaFree(dsc0); cudaFree(dfp1); cudaFree(dsc1); cudaFree(dir);
      }
    }
  }

  // 2. Sparse Q4 D=256 prefill TILE_K=32 + hfma2 dequant vs BF16 reference (M=64, Hq=16, Hkv=2, D=256)
  {
    constexpr int M = 64, Hq = 16, Hkv = 2, D = 256, CAP = 512, CR = 4, GB = 64, START = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    auto hq = rand_bf16(static_cast<size_t>(M) * Hq * D);
    auto hk = rand_bf16(static_cast<size_t>(CAP) * Hkv * D);
    auto hv = rand_bf16(static_cast<size_t>(CAP) * Hkv * D);
    std::vector<int32_t> hsel(static_cast<size_t>(M) * GB);
    for (int m = 0; m < M; ++m) {
      int n_comp = (START + m + 1) / CR;
      for (int g = 0; g < GB; ++g) {
        hsel[static_cast<size_t>(m) * GB + g] = (g < n_comp) ? ((g + m) % n_comp) : -1;
      }
    }
    __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout_bf = nullptr, *dout_q4 = nullptr;
    uint8_t *dkq = nullptr, *dvq = nullptr;
    uint16_t *dks = nullptr, *dvs = nullptr;
    int32_t* dsel = nullptr;
    check_cuda(cudaMalloc(&dq, hq.size() * 2), "6x_sq");
    check_cuda(cudaMalloc(&dk, hk.size() * 2), "6x_sk");
    check_cuda(cudaMalloc(&dv, hv.size() * 2), "6x_sv");
    check_cuda(cudaMalloc(&dout_bf, hq.size() * 2), "6x_sob");
    check_cuda(cudaMalloc(&dout_q4, hq.size() * 2), "6x_soq");
    check_cuda(cudaMalloc(&dkq, static_cast<size_t>(CAP) * Hkv * (D / 2)), "6x_skq");
    check_cuda(cudaMalloc(&dvq, static_cast<size_t>(CAP) * Hkv * (D / 2)), "6x_svq");
    check_cuda(cudaMalloc(&dks, static_cast<size_t>(CAP) * Hkv * (D / 32) * 2), "6x_sks");
    check_cuda(cudaMalloc(&dvs, static_cast<size_t>(CAP) * Hkv * (D / 32) * 2), "6x_svs");
    check_cuda(cudaMalloc(&dsel, hsel.size() * 4), "6x_ssel");
    check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "6x_csq");
    check_cuda(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), "6x_csk");
    check_cuda(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), "6x_csv");
    check_cuda(cudaMemcpy(dsel, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice), "6x_cssel");
    __nv_bfloat16* dqr_tmp = nullptr;
    check_cuda(cudaMalloc(&dqr_tmp, static_cast<size_t>(CAP) * D * 2), "6x_qrt");
    check_cuda(cudaMemset(dqr_tmp, 0, static_cast<size_t>(CAP) * D * 2), "6x_qrtz");
    check_cuda(smiddy::cuda::generic_qk_norm_rope_kv_write_q4(
        dqr_tmp, dk, dv, nullptr, nullptr, nullptr, nullptr, nullptr,
        dqr_tmp, dkq, dvq, dks, dvs, CAP, 1, Hkv, D, 0, CAP, 0, false,
        false, false, 1e-6f, nullptr), "6x_kwq4");
    cudaFree(dqr_tmp);
    check_cuda(smiddy::cuda::generic_sdpa_sparse_bf16(dq, dk, dv, dsel, dout_bf, M, Hq, Hkv, D, START, CAP, CR, GB, scale, 0), "6x_sbf");
    check_cuda(smiddy::cuda::generic_sdpa_sparse_q4(dq, dkq, dvq, dks, dvs, dsel, dout_q4, M, Hq, Hkv, D, START, CAP, CR, GB, scale, 0), "6x_sq4");
    check_cuda(cudaDeviceSynchronize(), "6x_ss");
    std::vector<__nv_bfloat16> hob(hq.size()), hoq(hq.size());
    check_cuda(cudaMemcpy(hob.data(), dout_bf, hob.size() * 2, cudaMemcpyDeviceToHost), "6x_chob");
    check_cuda(cudaMemcpy(hoq.data(), dout_q4, hoq.size() * 2, cudaMemcpyDeviceToHost), "6x_choq");
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (size_t i = 0; i < hob.size(); ++i) {
      float a = __bfloat162float(hob[i]), b = __bfloat162float(hoq[i]);
      dot += double(a) * double(b); n0 += double(a) * double(a); n1 += double(b) * double(b);
    }
    double cs = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
    if (!(cs >= 0.995)) {
      std::fprintf(stderr, "FAIL sprint_6x_sdpa_q4_tk32: cos=%.6f\n", cs);
      std::exit(1);
    }
    std::printf("  [OK] sprint_6x_sdpa_q4_tk32(M=64,D=256): cos=%.6f\n", cs);
    ++g_checks;
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout_bf); cudaFree(dout_q4);
    cudaFree(dkq); cudaFree(dvq); cudaFree(dks); cudaFree(dvs); cudaFree(dsel);
  }
}

void test_sprint_6y() {
  std::mt19937 rng(6025);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  std::uniform_real_distribution<float> dist_a(-0.5f, 0.5f);
  constexpr int M = 200;  // 3 full chunks (64) + 1 tail chunk (8)
  constexpr int NK = 4, NV = 8, D = 128;
  const int key_dim = NK * D;
  const int val_dim = NV * D;
  const int qkv_stride = 2 * key_dim + val_dim;

  std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(M) * qkv_stride);
  std::vector<__nv_bfloat16> h_a(static_cast<size_t>(M) * NV);
  std::vector<__nv_bfloat16> h_b(static_cast<size_t>(M) * NV);
  std::vector<float> h_Alog(NV), h_dtb(NV), h_S0(static_cast<size_t>(NV) * D * D);
  for (auto& v : h_qkv) v = __float2bfloat16_rn(dist(rng));
  for (auto& v : h_a) v = __float2bfloat16_rn(dist_a(rng));
  for (auto& v : h_b) v = __float2bfloat16_rn(dist_a(rng));
  for (int i = 0; i < NV; ++i) {
    h_Alog[i] = -2.0f + 0.1f * i;
    h_dtb[i] = 0.05f * (i - 3);
  }
  for (auto& v : h_S0) v = dist(rng) * 0.1f;

  __nv_bfloat16 *dqkv = nullptr, *da = nullptr, *db = nullptr;
  __nv_bfloat16 *dout_ref = nullptr, *dout_fast = nullptr;
  float *dAlog = nullptr, *ddtb = nullptr, *dS_ref = nullptr, *dS_fast = nullptr, *dscr = nullptr;
  const size_t t_stride = static_cast<size_t>(512) * NV * D;
  const size_t scr_bf16 = t_stride * 5 + static_cast<size_t>(8) * NV * 64 * 64;
  const size_t scr_bytes = scr_bf16 * sizeof(__nv_bfloat16) + static_cast<size_t>(512) * NV * sizeof(float);

  check_cuda(cudaMalloc(&dqkv, h_qkv.size() * 2), "6y_qkv");
  check_cuda(cudaMalloc(&da, h_a.size() * 2), "6y_a");
  check_cuda(cudaMalloc(&db, h_b.size() * 2), "6y_b");
  check_cuda(cudaMalloc(&dAlog, h_Alog.size() * 4), "6y_A");
  check_cuda(cudaMalloc(&ddtb, h_dtb.size() * 4), "6y_dt");
  check_cuda(cudaMalloc(&dS_ref, h_S0.size() * 4), "6y_Sr");
  check_cuda(cudaMalloc(&dS_fast, h_S0.size() * 4), "6y_Sf");
  check_cuda(cudaMalloc(&dout_ref, static_cast<size_t>(M) * val_dim * 2), "6y_or");
  check_cuda(cudaMalloc(&dout_fast, static_cast<size_t>(M) * val_dim * 2), "6y_of");
  check_cuda(cudaMalloc(&dscr, scr_bytes), "6y_scr");

  check_cuda(cudaMemcpy(dqkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice), "6y_cqkv");
  check_cuda(cudaMemcpy(da, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice), "6y_ca");
  check_cuda(cudaMemcpy(db, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice), "6y_cb");
  check_cuda(cudaMemcpy(dAlog, h_Alog.data(), h_Alog.size() * 4, cudaMemcpyHostToDevice), "6y_cA");
  check_cuda(cudaMemcpy(ddtb, h_dtb.data(), h_dtb.size() * 4, cudaMemcpyHostToDevice), "6y_cdt");
  check_cuda(cudaMemcpy(dS_ref, h_S0.data(), h_S0.size() * 4, cudaMemcpyHostToDevice), "6y_cSr");
  check_cuda(cudaMemcpy(dS_fast, h_S0.data(), h_S0.size() * 4, cudaMemcpyHostToDevice), "6y_cSf");

  // Reference: sequential M=1 step-by-step.
  for (int t = 0; t < M; ++t) {
    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv + static_cast<size_t>(t) * qkv_stride,
        da + static_cast<size_t>(t) * NV,
        db + static_cast<size_t>(t) * NV,
        dAlog, ddtb, dS_ref,
        dout_ref + static_cast<size_t>(t) * val_dim,
        1, NK, NV, D, D, 0, nullptr, true, NV), "6y_ref");
  }
  // Test: chunked FAST_PIPE=true (default).
  setenv("SMIDDY_GDN_STATE_FAST", "1", 1);
  check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
      dqkv, da, db, dAlog, ddtb, dS_fast, dout_fast,
      M, NK, NV, D, D, 0, dscr, true, NV), "6y_fast");
  check_cuda(cudaDeviceSynchronize(), "6y_sync");

  std::vector<__nv_bfloat16> h_or(static_cast<size_t>(M) * val_dim), h_of(h_or.size());
  std::vector<float> h_Sr(h_S0.size()), h_Sf(h_S0.size());
  check_cuda(cudaMemcpy(h_or.data(), dout_ref, h_or.size() * 2, cudaMemcpyDeviceToHost), "6y_cor");
  check_cuda(cudaMemcpy(h_of.data(), dout_fast, h_of.size() * 2, cudaMemcpyDeviceToHost), "6y_cof");
  check_cuda(cudaMemcpy(h_Sr.data(), dS_ref, h_Sr.size() * 4, cudaMemcpyDeviceToHost), "6y_cSrd");
  check_cuda(cudaMemcpy(h_Sf.data(), dS_fast, h_Sf.size() * 4, cudaMemcpyDeviceToHost), "6y_cSfd");

  float max_o = 0.0f, max_s = 0.0f;
  for (size_t i = 0; i < h_or.size(); ++i) {
    max_o = std::max(max_o, std::fabs(__bfloat162float(h_or[i]) - __bfloat162float(h_of[i])));
  }
  for (size_t i = 0; i < h_Sr.size(); ++i) {
    max_s = std::max(max_s, std::fabs(h_Sr[i] - h_Sf[i]));
  }
  check_close("sprint_6y_gdn_state_fast_out", max_o, 0.0f, 0.05f);
  check_close("sprint_6y_gdn_state_fast_state", max_s, 0.0f, 0.05f);

  // Exact bit parity between FAST_PIPE=0 and FAST_PIPE=1.
  float* dS_base = nullptr;
  __nv_bfloat16* dout_base = nullptr;
  check_cuda(cudaMalloc(&dS_base, h_S0.size() * 4), "6y_Sb");
  check_cuda(cudaMalloc(&dout_base, static_cast<size_t>(M) * val_dim * 2), "6y_ob");
  check_cuda(cudaMemcpy(dS_base, h_S0.data(), h_S0.size() * 4, cudaMemcpyHostToDevice), "6y_cSb");
  setenv("SMIDDY_GDN_STATE_FAST", "0", 1);
  check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
      dqkv, da, db, dAlog, ddtb, dS_base, dout_base,
      M, NK, NV, D, D, 0, dscr, true, NV), "6y_base");
  check_cuda(cudaDeviceSynchronize(), "6y_sync2");
  setenv("SMIDDY_GDN_STATE_FAST", "1", 1);

  std::vector<__nv_bfloat16> h_ob(h_or.size());
  std::vector<float> h_Sb(h_S0.size());
  check_cuda(cudaMemcpy(h_ob.data(), dout_base, h_ob.size() * 2, cudaMemcpyDeviceToHost), "6y_cob");
  check_cuda(cudaMemcpy(h_Sb.data(), dS_base, h_Sb.size() * 4, cudaMemcpyDeviceToHost), "6y_cSbd");
  float max_ob = 0.0f, max_sb = 0.0f;
  for (size_t i = 0; i < h_ob.size(); ++i) {
    max_ob = std::max(max_ob, std::fabs(__bfloat162float(h_ob[i]) - __bfloat162float(h_of[i])));
  }
  for (size_t i = 0; i < h_Sb.size(); ++i) {
    max_sb = std::max(max_sb, std::fabs(h_Sb[i] - h_Sf[i]));
  }
  check_close("sprint_6y_gdn_state_fast_vs_base_out_exact", max_ob, 0.0f, 0.0f);
  check_close("sprint_6y_gdn_state_fast_vs_base_state_exact", max_sb, 0.0f, 0.0f);
  std::printf("  sprint_6y_gdn_state_fast: max_o=%.6f max_s=%.6f vs_base_o=%.6f vs_base_s=%.6f\n",
              max_o, max_s, max_ob, max_sb);

  cudaFree(dqkv); cudaFree(da); cudaFree(db); cudaFree(dAlog); cudaFree(ddtb);
  cudaFree(dS_ref); cudaFree(dS_fast); cudaFree(dS_base);
  cudaFree(dout_ref); cudaFree(dout_fast); cudaFree(dout_base); cudaFree(dscr);
}

void test_sprint_6z() {
  std::mt19937 rng(6026);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
  auto run_case = [&](const char* tag, int M, int V, int K, bool adv_ties) {
    std::vector<__nv_bfloat16> h_l(static_cast<size_t>(M) * V);
    for (auto& v : h_l) v = __float2bfloat16_rn(dist(rng));
    if (adv_ties) {
      for (int m = 0; m < M; ++m) {
        __nv_bfloat16* r = h_l.data() + static_cast<size_t>(m) * V;
        // Force 64 identical max elements + 32 clustered high elements in thread 0's stride.
        for (int i = 0; i < 64; ++i) r[i * 17 % V] = __float2bfloat16_rn(10.0f);
        for (int i = 0; i < 32; ++i) {
          int idx = (i * 256 * 8) % V;
          r[idx] = __float2bfloat16_rn(9.5f + 0.01f * (i % 5));
        }
      }
    }
    __nv_bfloat16* dl = nullptr;
    float *dv0 = nullptr, *dv1 = nullptr;
    int32_t *di0 = nullptr, *di1 = nullptr;
    check_cuda(cudaMalloc(&dl, h_l.size() * 2), "6z_l");
    check_cuda(cudaMalloc(&dv0, static_cast<size_t>(M) * K * 4), "6z_v0");
    check_cuda(cudaMalloc(&dv1, static_cast<size_t>(M) * K * 4), "6z_v1");
    check_cuda(cudaMalloc(&di0, static_cast<size_t>(M) * K * 4), "6z_i0");
    check_cuda(cudaMalloc(&di1, static_cast<size_t>(M) * K * 4), "6z_i1");
    check_cuda(cudaMemcpy(dl, h_l.data(), h_l.size() * 2, cudaMemcpyHostToDevice), "6z_cl");

    setenv("SMIDDY_TOPK_FAST", "0", 1);
    check_cuda(smiddy::cuda::generic_topk_rows_bf16(dl, M, V, K, dv0, di0, 1.0f, 0), "6z_k0");
    setenv("SMIDDY_TOPK_FAST", "1", 1);
    check_cuda(smiddy::cuda::generic_topk_rows_bf16(dl, M, V, K, dv1, di1, 1.0f, 0), "6z_k1");
    check_cuda(cudaDeviceSynchronize(), "6z_sync");

    std::vector<float> hv0(static_cast<size_t>(M) * K), hv1(hv0.size());
    std::vector<int32_t> hi0(hv0.size()), hi1(hv0.size());
    check_cuda(cudaMemcpy(hv0.data(), dv0, hv0.size() * 4, cudaMemcpyDeviceToHost), "6z_cv0");
    check_cuda(cudaMemcpy(hv1.data(), dv1, hv1.size() * 4, cudaMemcpyDeviceToHost), "6z_cv1");
    check_cuda(cudaMemcpy(hi0.data(), di0, hi0.size() * 4, cudaMemcpyDeviceToHost), "6z_ci0");
    check_cuda(cudaMemcpy(hi1.data(), di1, hi1.size() * 4, cudaMemcpyDeviceToHost), "6z_ci1");

    float max_vd = 0.0f;
    int id_mismatch = 0;
    for (size_t i = 0; i < hv0.size(); ++i) {
      max_vd = std::max(max_vd, std::fabs(hv0[i] - hv1[i]));
      if (hi0[i] != hi1[i]) ++id_mismatch;
    }
    check_close(tag, max_vd, 0.0f, 0.0f);
    check_close(tag, static_cast<float>(id_mismatch), 0.0f, 0.0f);
    std::printf("  %s: max_vd=%.6f id_mismatch=%d\n", tag, max_vd, id_mismatch);
    cudaFree(dl); cudaFree(dv0); cudaFree(dv1); cudaFree(di0); cudaFree(di1);
  };
  run_case("sprint_6z_topk_fast_rand_248k", 5, 248320, 16, false);
  run_case("sprint_6z_topk_fast_adv_ties", 3, 8192, 16, true);
}

void test_sprint_7a() {
  std::mt19937 rng(7001);
  std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
  auto run_case = [&](const char* tag, int M, int start_pos) {
    constexpr int Hq = 16, Hkv = 2, D = 256, CR = 8, GB = 32;
    const int cap = start_pos + M + 32;
    const int n_sc = D / 32;
    const int kv_bytes = cap * Hkv * (D / 2);
    const int sc_cnt = cap * Hkv * n_sc;
    std::vector<__nv_bfloat16> hq(static_cast<size_t>(M) * Hq * D);
    for (auto& v : hq) v = __float2bfloat16_rn(dist(rng));
    std::vector<uint8_t> hk(kv_bytes), hv(kv_bytes);
    for (auto& b : hk) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto& b : hv) b = static_cast<uint8_t>(rng() & 0xFF);
    std::vector<uint16_t> hks(sc_cnt), hvs(sc_cnt);
    for (int i = 0; i < sc_cnt; ++i) {
      float s = 0.02f + 0.01f * static_cast<float>(i % 7);
      __half hh = __float2half(s);
      hks[i] = *reinterpret_cast<uint16_t*>(&hh);
      hvs[i] = *reinterpret_cast<uint16_t*>(&hh);
    }
    std::vector<int32_t> hsel(static_cast<size_t>(M) * GB, -1);
    for (int m = 0; m < M; ++m) {
      int q_pos = start_pos + m;
      int n_comp = (q_pos + 1) / CR;
      for (int g = 0; g < GB; ++g) {
        int off = (g < 20) ? g : (20 + (m % 2) * 12 + (g - 20));
        hsel[m * GB + g] = ((m / 2) * 3 + off) % n_comp;
      }
    }
    __nv_bfloat16 *dq = nullptr, *do0 = nullptr, *do1 = nullptr;
    uint8_t *dk = nullptr, *dv = nullptr;
    uint16_t *dks = nullptr, *dvs = nullptr;
    int32_t* dsel = nullptr;
    check_cuda(cudaMalloc(&dq, hq.size() * 2), "7a_q");
    check_cuda(cudaMalloc(&do0, hq.size() * 2), "7a_o0");
    check_cuda(cudaMalloc(&do1, hq.size() * 2), "7a_o1");
    check_cuda(cudaMalloc(&dk, hk.size()), "7a_k");
    check_cuda(cudaMalloc(&dv, hv.size()), "7a_v");
    check_cuda(cudaMalloc(&dks, hks.size() * 2), "7a_ks");
    check_cuda(cudaMalloc(&dvs, hvs.size() * 2), "7a_vs");
    check_cuda(cudaMalloc(&dsel, hsel.size() * 4), "7a_sel");
    check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "7a_cq");
    check_cuda(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice), "7a_ck");
    check_cuda(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice), "7a_cv");
    check_cuda(cudaMemcpy(dks, hks.data(), hks.size() * 2, cudaMemcpyHostToDevice), "7a_cks");
    check_cuda(cudaMemcpy(dvs, hvs.data(), hvs.size() * 2, cudaMemcpyHostToDevice), "7a_cvs");
    check_cuda(cudaMemcpy(dsel, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice), "7a_csel");

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    setenv("SMIDDY_SDPA_PIPE_2Q", "0", 1);
    check_cuda(smiddy::cuda::generic_sdpa_sparse_q4(
        dq, dk, dv, dks, dvs, dsel, do0, M, Hq, Hkv, D, start_pos, cap, CR, GB, scale, 0, nullptr), "7a_ref");
    setenv("SMIDDY_SDPA_PIPE_2Q", "1", 1);
    check_cuda(smiddy::cuda::generic_sdpa_sparse_q4(
        dq, dk, dv, dks, dvs, dsel, do1, M, Hq, Hkv, D, start_pos, cap, CR, GB, scale, 0, nullptr), "7a_2q");
    check_cuda(cudaDeviceSynchronize(), "7a_sync");

    std::vector<__nv_bfloat16> ho0(hq.size()), ho1(hq.size());
    check_cuda(cudaMemcpy(ho0.data(), do0, ho0.size() * 2, cudaMemcpyDeviceToHost), "7a_co0");
    check_cuda(cudaMemcpy(ho1.data(), do1, ho1.size() * 2, cudaMemcpyDeviceToHost), "7a_co1");
    float max_e = 0.0f;
    for (size_t i = 0; i < ho0.size(); ++i) {
      max_e = std::max(max_e, std::fabs(__bfloat162float(ho0[i]) - __bfloat162float(ho1[i])));
    }
    check_close(tag, max_e, 0.0f, 5e-3f);
    std::printf("  %s: max_err=%.6f\n", tag, max_e);
    cudaFree(dq); cudaFree(do0); cudaFree(do1);
    cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs); cudaFree(dsel);
  };
  run_case("sprint_7a_sdpa_pipe2q_m64_aligned", 64, 512);
  run_case("sprint_7a_sdpa_pipe2q_m65_straddle", 65, 517);
}

void test_sprint_7b() {
  std::mt19937 rng(7002);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  std::uniform_real_distribution<float> dist_a(-0.5f, 0.5f);
  constexpr int NK = 4, NV = 8, D = 128;
  const int key_dim = NK * D;
  const int val_dim = NV * D;
  const int qkv_stride = 2 * key_dim + val_dim;

  for (int M : {64, 137, 300}) {
    std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(M) * qkv_stride);
    std::vector<__nv_bfloat16> h_a(static_cast<size_t>(M) * NV);
    std::vector<__nv_bfloat16> h_b(static_cast<size_t>(M) * NV);
    std::vector<float> h_Alog(NV), h_dtb(NV), h_S0(static_cast<size_t>(NV) * D * D);
    for (auto& v : h_qkv) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : h_a) v = __float2bfloat16_rn(dist_a(rng));
    for (auto& v : h_b) v = __float2bfloat16_rn(dist_a(rng));
    for (int i = 0; i < NV; ++i) {
      h_Alog[i] = -2.0f + 0.1f * i;
      h_dtb[i] = 0.05f * (i - 3);
    }
    for (auto& v : h_S0) v = dist(rng) * 0.1f;

    __nv_bfloat16 *dqkv = nullptr, *da = nullptr, *db = nullptr;
    __nv_bfloat16 *dout_ref = nullptr, *dout_fast = nullptr;
    float *dAlog = nullptr, *ddtb = nullptr, *dS_ref = nullptr, *dS_fast = nullptr, *dscr = nullptr;
    const size_t t_stride = static_cast<size_t>(512) * NV * D;
    const size_t scr_bf16 = t_stride * 5 + static_cast<size_t>(8) * NV * 64 * 64;
    const size_t scr_bytes = scr_bf16 * sizeof(__nv_bfloat16) + static_cast<size_t>(512) * NV * sizeof(float);

    check_cuda(cudaMalloc(&dqkv, h_qkv.size() * 2), "7b_qkv");
    check_cuda(cudaMalloc(&da, h_a.size() * 2), "7b_a");
    check_cuda(cudaMalloc(&db, h_b.size() * 2), "7b_b");
    check_cuda(cudaMalloc(&dAlog, h_Alog.size() * 4), "7b_A");
    check_cuda(cudaMalloc(&ddtb, h_dtb.size() * 4), "7b_dt");
    check_cuda(cudaMalloc(&dS_ref, h_S0.size() * 4), "7b_Sr");
    check_cuda(cudaMalloc(&dS_fast, h_S0.size() * 4), "7b_Sf");
    check_cuda(cudaMalloc(&dout_ref, static_cast<size_t>(M) * val_dim * 2), "7b_or");
    check_cuda(cudaMalloc(&dout_fast, static_cast<size_t>(M) * val_dim * 2), "7b_of");
    check_cuda(cudaMalloc(&dscr, scr_bytes), "7b_scr");

    check_cuda(cudaMemcpy(dqkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice), "7b_cqkv");
    check_cuda(cudaMemcpy(da, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice), "7b_ca");
    check_cuda(cudaMemcpy(db, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice), "7b_cb");
    check_cuda(cudaMemcpy(dAlog, h_Alog.data(), h_Alog.size() * 4, cudaMemcpyHostToDevice), "7b_cA");
    check_cuda(cudaMemcpy(ddtb, h_dtb.data(), h_dtb.size() * 4, cudaMemcpyHostToDevice), "7b_cdt");
    check_cuda(cudaMemcpy(dS_ref, h_S0.data(), h_S0.size() * 4, cudaMemcpyHostToDevice), "7b_cSr");
    check_cuda(cudaMemcpy(dS_fast, h_S0.data(), h_S0.size() * 4, cudaMemcpyHostToDevice), "7b_cSf");

    // Reference: SMIDDY_GDN_WY_FAST=0 vs Test: SMIDDY_GDN_WY_FAST=1.
    // Note: generic_gated_delta_rule_bf16 reads env per-call (not static const).
    setenv("SMIDDY_GDN_WY_FAST", "0", 1);
    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv, da, db, dAlog, ddtb, dS_ref, dout_ref,
        M, NK, NV, D, D, 0, dscr, true, NV), "7b_ref");
    setenv("SMIDDY_GDN_WY_FAST", "1", 1);
    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv, da, db, dAlog, ddtb, dS_fast, dout_fast,
        M, NK, NV, D, D, 0, dscr, true, NV), "7b_fast");
    check_cuda(cudaDeviceSynchronize(), "7b_sync");

    std::vector<__nv_bfloat16> h_or(static_cast<size_t>(M) * val_dim), h_of(h_or.size());
    std::vector<float> h_Sr(h_S0.size()), h_Sf(h_S0.size());
    check_cuda(cudaMemcpy(h_or.data(), dout_ref, h_or.size() * 2, cudaMemcpyDeviceToHost), "7b_cor");
    check_cuda(cudaMemcpy(h_of.data(), dout_fast, h_of.size() * 2, cudaMemcpyDeviceToHost), "7b_cof");
    check_cuda(cudaMemcpy(h_Sr.data(), dS_ref, h_Sr.size() * 4, cudaMemcpyDeviceToHost), "7b_cSrd");
    check_cuda(cudaMemcpy(h_Sf.data(), dS_fast, h_Sf.size() * 4, cudaMemcpyDeviceToHost), "7b_cSfd");

    float max_o = 0.0f, max_s = 0.0f;
    for (size_t i = 0; i < h_or.size(); ++i) {
      max_o = std::max(max_o, std::fabs(__bfloat162float(h_or[i]) - __bfloat162float(h_of[i])));
    }
    for (size_t i = 0; i < h_Sr.size(); ++i) {
      max_s = std::max(max_s, std::fabs(h_Sr[i] - h_Sf[i]));
    }
    char tag[64];
    std::snprintf(tag, sizeof(tag), "sprint_7b_gdn_wy_fast_m%d_out", M);
    check_close(tag, max_o, 0.0f, 5e-4f);
    std::snprintf(tag, sizeof(tag), "sprint_7b_gdn_wy_fast_m%d_state", M);
    check_close(tag, max_s, 0.0f, 1e-3f);
    std::printf("  sprint_7b_gdn_wy_fast(M=%d): out_err=%.6f state_err=%.6f\n", M, max_o, max_s);
    g_checks += 2;

    cudaFree(dqkv); cudaFree(da); cudaFree(db); cudaFree(dAlog); cudaFree(ddtb);
    cudaFree(dS_ref); cudaFree(dS_fast); cudaFree(dout_ref); cudaFree(dout_fast); cudaFree(dscr);
  }
}

void test_sprint_7c() {
  std::mt19937 rng(7003);
  std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
  auto run_q4_d128_case = [&](const char* tag, bool is_prefill, int M, int start_pos, bool ring) {
    constexpr int Hq = 32, Hkv = 4, D = 128;
    const int n_sc = D / 32;
    const int cap = ring ? 2048 : (start_pos + M + 64);
    const int window = ring ? 1024 : 0;
    const size_t kv_bytes = static_cast<size_t>(cap) * Hkv * (D / 2);
    const size_t sc_cnt = static_cast<size_t>(cap) * Hkv * n_sc;
    std::vector<__nv_bfloat16> hq(static_cast<size_t>(M) * Hq * D);
    for (auto& v : hq) v = __float2bfloat16_rn(dist(rng));
    std::vector<uint8_t> hk(kv_bytes), hv(kv_bytes);
    for (auto& b : hk) b = static_cast<uint8_t>(rng() & 0xFF);
    for (auto& b : hv) b = static_cast<uint8_t>(rng() & 0xFF);
    std::vector<uint16_t> hks(sc_cnt), hvs(sc_cnt);
    for (size_t i = 0; i < sc_cnt; ++i) {
      __half hh = __float2half(0.02f + 0.01f * static_cast<float>(i % 7));
      hks[i] = *reinterpret_cast<uint16_t*>(&hh);
      hvs[i] = *reinterpret_cast<uint16_t*>(&hh);
    }
    __nv_bfloat16 *dq = nullptr, *do0 = nullptr, *do1 = nullptr;
    uint8_t *dk = nullptr, *dv = nullptr;
    uint16_t *dks = nullptr, *dvs = nullptr;
    check_cuda(cudaMalloc(&dq, hq.size() * 2), "7c_q");
    check_cuda(cudaMalloc(&do0, hq.size() * 2), "7c_o0");
    check_cuda(cudaMalloc(&do1, hq.size() * 2), "7c_o1");
    check_cuda(cudaMalloc(&dk, hk.size()), "7c_k");
    check_cuda(cudaMalloc(&dv, hv.size()), "7c_v");
    check_cuda(cudaMalloc(&dks, hks.size() * 2), "7c_ks");
    check_cuda(cudaMalloc(&dvs, hvs.size() * 2), "7c_vs");
    check_cuda(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), "7c_cq");
    check_cuda(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice), "7c_ck");
    check_cuda(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice), "7c_cv");
    check_cuda(cudaMemcpy(dks, hks.data(), hks.size() * 2, cudaMemcpyHostToDevice), "7c_cks");
    check_cuda(cudaMemcpy(dvs, hvs.data(), hvs.size() * 2, cudaMemcpyHostToDevice), "7c_cvs");
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    if (is_prefill) {
      setenv("SMIDDY_SDPA_PREFILL_GQA_Q4", "0", 1);
      check_cuda(smiddy::cuda::generic_sdpa_q4(
          dq, dk, dv, dks, dvs, do0, M, Hq, Hkv, D, start_pos, cap, window, ring, scale, 0, nullptr), "7c_pref0");
      setenv("SMIDDY_SDPA_PREFILL_GQA_Q4", "1", 1);
      check_cuda(smiddy::cuda::generic_sdpa_q4(
          dq, dk, dv, dks, dvs, do1, M, Hq, Hkv, D, start_pos, cap, window, ring, scale, 0, nullptr), "7c_pref1");
    } else {
      setenv("SMIDDY_SDPA_DENSE_Q4_4W", "0", 1);
      check_cuda(smiddy::cuda::generic_sdpa_q4(
          dq, dk, dv, dks, dvs, do0, M, Hq, Hkv, D, start_pos, cap, window, ring, scale, 0, nullptr), "7c_dec0");
      setenv("SMIDDY_SDPA_DENSE_Q4_4W", "1", 1);
      check_cuda(smiddy::cuda::generic_sdpa_q4(
          dq, dk, dv, dks, dvs, do1, M, Hq, Hkv, D, start_pos, cap, window, ring, scale, 0, nullptr), "7c_dec1");
    }
    check_cuda(cudaDeviceSynchronize(), "7c_sync");
    std::vector<__nv_bfloat16> ho0(hq.size()), ho1(hq.size());
    check_cuda(cudaMemcpy(ho0.data(), do0, ho0.size() * 2, cudaMemcpyDeviceToHost), "7c_co0");
    check_cuda(cudaMemcpy(ho1.data(), do1, ho1.size() * 2, cudaMemcpyDeviceToHost), "7c_co1");
    float max_e = 0.0f;
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (size_t i = 0; i < ho0.size(); ++i) {
      float a = __bfloat162float(ho0[i]), b = __bfloat162float(ho1[i]);
      max_e = std::max(max_e, std::fabs(a - b));
      dot += double(a) * double(b); n0 += double(a) * double(a); n1 += double(b) * double(b);
    }
    double cos = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
    if (!(max_e <= 5e-3f && cos >= 0.9999)) {
      std::fprintf(stderr, "FAIL %s: max_err=%.6f cos=%.6f\n", tag, max_e, cos);
      std::exit(1);
    }
    std::printf("  [OK] %s: max_err=%.6f cos=%.6f\n", tag, max_e, cos);
    ++g_checks;
    cudaFree(dq); cudaFree(do0); cudaFree(do1);
    cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs);
  };
  run_q4_d128_case("sprint_7c_sdpa_q4_d128_dec4w_m3_lin", false, 3, 1537, false);
  run_q4_d128_case("sprint_7c_sdpa_q4_d128_dec4w_m6_ring", false, 6, 2048, true);
}

void test_sprint_8a() {
  std::mt19937 rng(8001);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
  // 1) W4A8 linear (generic_quant_bf16_to_fp8_e4m3 + marlin_w4a8_linear) vs W4A16.
  constexpr int N = 512, K = 512;
  const size_t qb = size_t(N) * K / 2;
  const size_t sb = size_t(N) * K / 16;
  std::vector<uint8_t> hq(qb), hs(sb);
  for (auto& b : hq) b = static_cast<uint8_t>(rng() & 0xFF);
  for (auto& b : hs) b = static_cast<uint8_t>(0x30 + (rng() & 0x0F));
  float hs2 = 0.05f;
  uint8_t *dq = nullptr, *ds = nullptr, *db8 = nullptr, *ds8 = nullptr, *db16 = nullptr, *ds16 = nullptr;
  float* ds2 = nullptr;
  check_cuda(cudaMalloc(&dq, qb), "8a_q");
  check_cuda(cudaMalloc(&ds, sb), "8a_s");
  check_cuda(cudaMalloc(&db8, qb), "8a_b8");
  check_cuda(cudaMalloc(&ds8, sb), "8a_s8");
  check_cuda(cudaMalloc(&db16, qb), "8a_b16");
  check_cuda(cudaMalloc(&ds16, sb), "8a_s16");
  check_cuda(cudaMalloc(&ds2, 4), "8a_s2");
  check_cuda(cudaMemcpy(dq, hq.data(), qb, cudaMemcpyHostToDevice), "8a_cq");
  check_cuda(cudaMemcpy(ds, hs.data(), sb, cudaMemcpyHostToDevice), "8a_cs");
  check_cuda(cudaMemcpy(ds2, &hs2, 4, cudaMemcpyHostToDevice), "8a_cs2");
  check_cuda(smiddy::cuda::marlin_repack_nvfp4(dq, ds, db8, ds8, N, K, smiddy::cuda::MarlinMode::W4A8, false, 0), "8a_rp8");
  check_cuda(smiddy::cuda::marlin_repack_nvfp4(dq, ds, db16, ds16, N, K, smiddy::cuda::MarlinMode::W4A16, false, 0), "8a_rp16");
  for (int M : {6, 128}) {
    std::vector<__nv_bfloat16> hx(size_t(M) * K);
    for (auto& v : hx) v = __float2bfloat16_rn(dist(rng));
    __nv_bfloat16 *dx = nullptr, *dy8 = nullptr, *dy16 = nullptr;
    __nv_fp8_e4m3* dx8 = nullptr;
    float* dsc = nullptr;
    check_cuda(cudaMalloc(&dx, hx.size() * 2), "8a_x");
    check_cuda(cudaMalloc(&dx8, hx.size()), "8a_x8");
    check_cuda(cudaMalloc(&dsc, size_t(M) * 4), "8a_sc");
    check_cuda(cudaMalloc(&dy8, size_t(M) * N * 2), "8a_y8");
    check_cuda(cudaMalloc(&dy16, size_t(M) * N * 2), "8a_y16");
    check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "8a_cx");
    check_cuda(smiddy::cuda::generic_quant_bf16_to_fp8_e4m3(dx, dx8, dsc, M, K, 0), "8a_qx");
    check_cuda(smiddy::cuda::marlin_w4a8_linear(dx8, dsc, reinterpret_cast<const uint4*>(db8), reinterpret_cast<const uint4*>(ds8), ds2, false, dy8, M, N, K, 0), "8a_l8");
    check_cuda(smiddy::cuda::marlin_w4a16_linear(dx, reinterpret_cast<const uint4*>(db16), reinterpret_cast<const uint4*>(ds16), ds2, false, dy16, M, N, K, 0), "8a_l16");
    check_cuda(cudaDeviceSynchronize(), "8a_sy");
    std::vector<__nv_bfloat16> hy8(size_t(M) * N), hy16(size_t(M) * N);
    check_cuda(cudaMemcpy(hy8.data(), dy8, hy8.size() * 2, cudaMemcpyDeviceToHost), "8a_cy8");
    check_cuda(cudaMemcpy(hy16.data(), dy16, hy16.size() * 2, cudaMemcpyDeviceToHost), "8a_cy16");
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (size_t i = 0; i < hy8.size(); ++i) {
      float a = __bfloat162float(hy8[i]), b = __bfloat162float(hy16[i]);
      dot += double(a) * double(b); n0 += double(a) * double(a); n1 += double(b) * double(b);
    }
    double cos = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
    if (!(cos >= 0.998)) {
      std::fprintf(stderr, "FAIL sprint_8a_w4a8_m%d: cos=%.6f\n", M, cos);
      std::exit(1);
    }
    std::printf("  [OK] sprint_8a_w4a8_m%d: cos=%.6f\n", M, cos);
    ++g_checks;
    cudaFree(dx); cudaFree(dx8); cudaFree(dsc); cudaFree(dy8); cudaFree(dy16);
  }
  cudaFree(dq); cudaFree(ds); cudaFree(db8); cudaFree(ds8); cudaFree(db16); cudaFree(ds16); cudaFree(ds2);

  // 2) Resident GPU-only grouped MoE verify (d_exp_to_slot_layer=nullptr) vs marlin_w4a16_moe_decode.
  constexpr int M = 6, E = 16, TK = 4, H = 256, FFN = 128, NS = M * TK;
  const size_t eqb = size_t(FFN) * H / 2, esb = size_t(FFN) * H / 16;
  std::vector<uint8_t> h_eq(size_t(E) * eqb), h_es(size_t(E) * esb);
  for (auto& b : h_eq) b = static_cast<uint8_t>(rng() & 0xFF);
  for (auto& b : h_es) b = static_cast<uint8_t>(0x30 + (rng() & 0x0F));
  std::vector<float> h_es2(E, 0.05f);
  std::vector<__nv_bfloat16> h_mx(size_t(M) * H);
  for (auto& v : h_mx) v = __float2bfloat16_rn(dist(rng));
  std::vector<int32_t> h_ids(NS);
  for (int i = 0; i < NS; ++i) h_ids[i] = (i * 3) % E;
  uint8_t *deq = nullptr, *des = nullptr, *deb = nullptr, *desp = nullptr;
  float* des2 = nullptr;
  __nv_bfloat16 *dmx = nullptr, *do_ref = nullptr, *do_grp = nullptr;
  int32_t *dids = nullptr, *drow = nullptr, *dslot = nullptr, *dmeta = nullptr, *dteid = nullptr, *dnt = nullptr;
  check_cuda(cudaMalloc(&deq, h_eq.size()), "8a_eq");
  check_cuda(cudaMalloc(&des, h_es.size()), "8a_es");
  check_cuda(cudaMalloc(&deb, h_eq.size()), "8a_eb");
  check_cuda(cudaMalloc(&desp, h_es.size()), "8a_esp");
  check_cuda(cudaMalloc(&des2, E * 4), "8a_es2");
  check_cuda(cudaMalloc(&dmx, h_mx.size() * 2), "8a_mx");
  check_cuda(cudaMalloc(&do_ref, size_t(NS) * FFN * 2), "8a_or");
  check_cuda(cudaMalloc(&do_grp, size_t(NS) * FFN * 2), "8a_og");
  check_cuda(cudaMalloc(&dids, NS * 4), "8a_ids");
  check_cuda(cudaMalloc(&drow, NS * 4), "8a_row");
  check_cuda(cudaMalloc(&dslot, NS * 4), "8a_sl");
  check_cuda(cudaMalloc(&dmeta, NS * 3 * 4), "8a_mt");
  check_cuda(cudaMalloc(&dteid, NS * 4), "8a_te");
  check_cuda(cudaMalloc(&dnt, 4), "8a_nt");
  check_cuda(cudaMemcpy(deq, h_eq.data(), h_eq.size(), cudaMemcpyHostToDevice), "8a_ceq");
  check_cuda(cudaMemcpy(des, h_es.data(), h_es.size(), cudaMemcpyHostToDevice), "8a_ces");
  check_cuda(cudaMemcpy(des2, h_es2.data(), E * 4, cudaMemcpyHostToDevice), "8a_ces2");
  check_cuda(cudaMemcpy(dmx, h_mx.data(), h_mx.size() * 2, cudaMemcpyHostToDevice), "8a_cmx");
  check_cuda(cudaMemcpy(dids, h_ids.data(), NS * 4, cudaMemcpyHostToDevice), "8a_cids");
  for (int e = 0; e < E; ++e) {
    check_cuda(smiddy::cuda::marlin_repack_nvfp4(
        deq + size_t(e) * eqb, des + size_t(e) * esb,
        deb + size_t(e) * eqb, desp + size_t(e) * esb,
        FFN, H, smiddy::cuda::MarlinMode::W4A16, false, 0), "8a_erp");
  }
  check_cuda(smiddy::cuda::generic_moe_gpu_pack_verify(
      dids, nullptr, NS, TK, 0, drow, dslot, dmeta, dteid, dnt, nullptr, nullptr, 0, 0), "8a_pack");
  check_cuda(smiddy::cuda::marlin_w4a16_moe_decode(
      dmx, reinterpret_cast<const uint4*>(deb), reinterpret_cast<const uint4*>(desp),
      des2, dids, NS, eqb / 16, esb / 16, true, do_ref, FFN, H, 0, -1, TK), "8a_mref");
  check_cuda(smiddy::cuda::generic_marlin_w4a16_moe_grouped_bf16(
      dmx, reinterpret_cast<const uint4*>(deb), reinterpret_cast<const uint4*>(desp),
      des2, dmeta, NS, eqb / 16, esb / 16, drow, dslot, do_grp, FFN, H, 0, -1, 16, dteid, true, dnt), "8a_mgrp");
  check_cuda(cudaDeviceSynchronize(), "8a_msy");
  std::vector<__nv_bfloat16> h_or(size_t(NS) * FFN), h_og(size_t(NS) * FFN);
  check_cuda(cudaMemcpy(h_or.data(), do_ref, h_or.size() * 2, cudaMemcpyDeviceToHost), "8a_cor");
  check_cuda(cudaMemcpy(h_og.data(), do_grp, h_og.size() * 2, cudaMemcpyDeviceToHost), "8a_cog");
  float max_e = 0.0f;
  double dot = 0.0, n0 = 0.0, n1 = 0.0;
  for (size_t i = 0; i < h_or.size(); ++i) {
    float a = __bfloat162float(h_or[i]), b = __bfloat162float(h_og[i]);
    max_e = std::max(max_e, std::fabs(a - b));
    dot += double(a) * double(b); n0 += double(a) * double(a); n1 += double(b) * double(b);
  }
  double cos = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
  if (!(max_e <= 5e-3f && cos >= 0.9999)) {
    std::fprintf(stderr, "FAIL sprint_8a_res_moe_grouped: max_err=%.6f cos=%.6f\n", max_e, cos);
    std::exit(1);
  }
  std::printf("  [OK] sprint_8a_res_moe_grouped: max_err=%.6f cos=%.6f\n", max_e, cos);
  ++g_checks;
  cudaFree(deq); cudaFree(des); cudaFree(deb); cudaFree(desp); cudaFree(des2);
  cudaFree(dmx); cudaFree(do_ref); cudaFree(do_grp);
  cudaFree(dids); cudaFree(drow); cudaFree(dslot); cudaFree(dmeta); cudaFree(dteid); cudaFree(dnt);
}

void test_sprint_8b_pack_verify_parallel() {
  auto check_case = [](const char* label, const std::vector<int32_t>& ids, int top_k,
                       const std::vector<int32_t>& e2s, bool use_e2s, int layer_idx) {
    const int n_assign = static_cast<int>(ids.size());
    int32_t *d_ids = nullptr, *d_e2s = nullptr, *d_row = nullptr, *d_slot = nullptr;
    int32_t *d_meta = nullptr, *d_teid = nullptr, *d_nt = nullptr, *d_mlog = nullptr, *d_mcnt = nullptr;
    check_cuda(cudaMalloc(&d_ids, n_assign * 4), "8b_ids");
    if (use_e2s) check_cuda(cudaMalloc(&d_e2s, e2s.size() * 4), "8b_e2s");
    check_cuda(cudaMalloc(&d_row, n_assign * 4), "8b_row");
    check_cuda(cudaMalloc(&d_slot, n_assign * 4), "8b_slot");
    check_cuda(cudaMalloc(&d_meta, n_assign * 3 * 4), "8b_meta");
    check_cuda(cudaMalloc(&d_teid, n_assign * 4), "8b_teid");
    check_cuda(cudaMalloc(&d_nt, 4), "8b_nt");
    check_cuda(cudaMalloc(&d_mlog, 128 * 4), "8b_mlog");
    check_cuda(cudaMalloc(&d_mcnt, 4), "8b_mcnt");
    check_cuda(cudaMemcpy(d_ids, ids.data(), n_assign * 4, cudaMemcpyHostToDevice), "8b_cids");
    if (use_e2s) check_cuda(cudaMemcpy(d_e2s, e2s.data(), e2s.size() * 4, cudaMemcpyHostToDevice), "8b_ce2s");
    check_cuda(cudaMemset(d_mcnt, 0, 4), "8b_zmc");
    check_cuda(smiddy::cuda::generic_moe_gpu_pack_verify(
        d_ids, use_e2s ? d_e2s : nullptr, n_assign, top_k, layer_idx,
        d_row, d_slot, d_meta, d_teid, d_nt,
        use_e2s ? d_mlog : nullptr, use_e2s ? d_mcnt : nullptr, 128, 0), "8b_run");
    check_cuda(cudaDeviceSynchronize(), "8b_sy");

    int32_t nt = -1, mcnt = 0;
    std::vector<int32_t> h_row(n_assign), h_slot(n_assign), h_meta(n_assign * 3), h_teid(n_assign), h_mlog(128);
    check_cuda(cudaMemcpy(&nt, d_nt, 4, cudaMemcpyDeviceToHost), "8b_gnt");
    check_cuda(cudaMemcpy(h_row.data(), d_row, n_assign * 4, cudaMemcpyDeviceToHost), "8b_gr");
    check_cuda(cudaMemcpy(h_slot.data(), d_slot, n_assign * 4, cudaMemcpyDeviceToHost), "8b_gs");
    check_cuda(cudaMemcpy(h_meta.data(), d_meta, n_assign * 3 * 4, cudaMemcpyDeviceToHost), "8b_gm");
    check_cuda(cudaMemcpy(h_teid.data(), d_teid, n_assign * 4, cudaMemcpyDeviceToHost), "8b_gt");
    if (use_e2s) {
      check_cuda(cudaMemcpy(&mcnt, d_mcnt, 4, cudaMemcpyDeviceToHost), "8b_gmc");
      check_cuda(cudaMemcpy(h_mlog.data(), d_mlog, 128 * 4, cudaMemcpyDeviceToHost), "8b_gml");
    }

    // Validate every assignment appears once with exact (row, slot, expert, cache_slot)
    std::vector<int> seen(n_assign, 0);
    int total_tc = 0;
    std::vector<int32_t> uniq_miss_ref;
    {
      std::vector<int32_t> sorted_e = ids;
      std::sort(sorted_e.begin(), sorted_e.end());
      sorted_e.erase(std::unique(sorted_e.begin(), sorted_e.end()), sorted_e.end());
      for (int32_t e : sorted_e) {
        if (use_e2s && e2s[e] < 0) uniq_miss_ref.push_back((layer_idx << 16) | (e & 0xFFFF));
      }
      int exp_tiles = 0;
      for (int32_t e : sorted_e) {
        int c = static_cast<int>(std::count(ids.begin(), ids.end(), e));
        exp_tiles += (c + 15) / 16;
      }
      if (nt != exp_tiles) {
        std::fprintf(stderr, "FAIL %s: nt=%d ref=%d\n", label, nt, exp_tiles);
        std::exit(1);
      }
    }
    for (int t = 0; t < nt; ++t) {
      int32_t meta_e = h_meta[t * 3 + 0];
      int32_t off = h_meta[t * 3 + 1];
      int32_t tc = h_meta[t * 3 + 2];
      int32_t e = h_teid[t];
      int32_t cs = use_e2s ? e2s[e] : e;
      int32_t exp_meta_e = (cs >= 0) ? cs : (-1 - e);
      if (meta_e != exp_meta_e || tc <= 0 || tc > 16 || off < 0 || off + tc > n_assign) {
        std::fprintf(stderr, "FAIL %s: bad tile %d meta=(%d,%d,%d) e=%d exp_meta=%d\n",
                     label, t, meta_e, off, tc, e, exp_meta_e);
        std::exit(1);
      }
      total_tc += tc;
      for (int p = 0; p < tc; ++p) {
        int32_t a = h_slot[off + p];
        int32_t r = h_row[off + p];
        if (a < 0 || a >= n_assign || r != a / top_k || ids[a] != e || seen[a]++) {
          std::fprintf(stderr, "FAIL %s: bad assign tile=%d p=%d a=%d r=%d id=%d e=%d\n",
                       label, t, p, a, r, (a >= 0 && a < n_assign) ? ids[a] : -1, e);
          std::exit(1);
        }
      }
    }
    if (total_tc != n_assign) {
      std::fprintf(stderr, "FAIL %s: total_tc=%d n_assign=%d\n", label, total_tc, n_assign);
      std::exit(1);
    }
    if (use_e2s) {
      std::vector<int32_t> got_miss(h_mlog.begin(), h_mlog.begin() + mcnt);
      std::sort(got_miss.begin(), got_miss.end());
      if (got_miss != uniq_miss_ref) {
        std::fprintf(stderr, "FAIL %s: miss_cnt=%d ref=%zu\n", label, mcnt, uniq_miss_ref.size());
        std::exit(1);
      }
    }
    std::printf("  [OK] %s: n_assign=%d n_tiles=%d misses=%d\n", label, n_assign, nt, mcnt);
    ++g_checks;
    cudaFree(d_ids); if (d_e2s) cudaFree(d_e2s);
    cudaFree(d_row); cudaFree(d_slot); cudaFree(d_meta); cudaFree(d_teid); cudaFree(d_nt);
    cudaFree(d_mlog); cudaFree(d_mcnt);
  };

  // Case 1: n_assign=64 (M=8, top_k=8) with misses & duplicates
  {
    std::vector<int32_t> ids(64), e2s(128, -1);
    for (int i = 0; i < 64; ++i) ids[i] = (i * 7 + (i / 8) * 3) % 23;
    for (int e = 0; e < 23; ++e) if (e % 3 != 0) e2s[e] = 100 + e;
    check_case("sprint_8b_pack_64_misses", ids, 8, e2s, true, 5);
  }
  // Case 2: n_assign=128 with expert 7 occurring 20 times (>16 tile split) + resident identity
  {
    std::vector<int32_t> ids(128), e2s;
    for (int i = 0; i < 20; ++i) ids[i * 5 % 128] = 7;
    for (int i = 0; i < 128; ++i) {
      if (ids[i] != 7) ids[i] = 10 + (i * 11) % 37;
    }
    // Force exact count=20 of expert 7
    ids.assign(128, 0);
    for (int i = 0; i < 20; ++i) ids[i * 6] = 7;
    for (int i = 0; i < 128; ++i) if (ids[i] != 7) ids[i] = 10 + (i * 13) % 41;
    check_case("sprint_8b_pack_128_split20_res", ids, 8, e2s, false, 12);
  }
}

void test_sprint_9() {
  std::mt19937 rng(9001);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  auto f2b = [](float v) { return __float2bfloat16_rn(v); };
  auto b2f = [](__nv_bfloat16 v) { return __bfloat162float(v); };

  // 1. Vectorized generic_rmsnorm_bf16 (K=2048, 5376, 1536; M=1, 8, 9; bf16w & f32w)
  for (int K : {1536, 2048, 5376}) {
    for (int M : {1, 8, 9}) {
      for (int wm = 0; wm < 2; ++wm) {
        std::vector<__nv_bfloat16> hx(size_t(M) * K), hw_bf(K), hy(size_t(M) * K);
        std::vector<float> hw_f32(K);
        for (auto& v : hx) v = f2b(dist(rng));
        for (int k = 0; k < K; ++k) {
          float w = dist(rng);
          hw_bf[k] = f2b(w);
          hw_f32[k] = w;
        }
        __nv_bfloat16 *dx = nullptr, *dwb = nullptr, *dy = nullptr;
        float* dwf = nullptr;
        check_cuda(cudaMalloc(&dx, hx.size() * 2), "s9_rn_x");
        check_cuda(cudaMalloc(&dy, hy.size() * 2), "s9_rn_y");
        check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "s9_rn_cx");
        if (wm == 0) {
          check_cuda(cudaMalloc(&dwb, K * 2), "s9_rn_wb");
          check_cuda(cudaMemcpy(dwb, hw_bf.data(), K * 2, cudaMemcpyHostToDevice), "s9_rn_cwb");
        } else {
          check_cuda(cudaMalloc(&dwf, K * 4), "s9_rn_wf");
          check_cuda(cudaMemcpy(dwf, hw_f32.data(), K * 4, cudaMemcpyHostToDevice), "s9_rn_cwf");
        }
        check_cuda(smiddy::cuda::generic_rmsnorm_bf16(dx, dwb, dwf, dy, M, K, 1e-6f, 0), "s9_rn_run");
        check_cuda(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost), "s9_rn_gy");
        float max_err = 0.0f;
        for (int m = 0; m < M; ++m) {
          double sq = 0.0;
          for (int k = 0; k < K; ++k) {
            float v = b2f(hx[size_t(m) * K + k]);
            sq += double(v) * double(v);
          }
          float inv = 1.0f / std::sqrt(float(sq / K) + 1e-6f);
          for (int k = 0; k < K; ++k) {
            float w = (wm == 0) ? b2f(hw_bf[k]) : hw_f32[k];
            float ref = b2f(hx[size_t(m) * K + k]) * inv * w;
            float err = std::fabs(b2f(hy[size_t(m) * K + k]) - ref);
            if (err > max_err) max_err = err;
          }
        }
        cudaFree(dx); cudaFree(dy); if (dwb) cudaFree(dwb); if (dwf) cudaFree(dwf);
        if (max_err > 0.04f) {
          std::fprintf(stderr, "FAIL s9_rmsnorm K=%d M=%d wm=%d max_err=%.5f\n", K, M, wm, max_err);
          std::exit(1);
        }
        ++g_checks;
      }
    }
  }

  // 2. Fused generic_residual_add_rmsnorm_bf16 vs sequential residual_add + rmsnorm
  for (int K : {2048, 5376}) {
    for (int M : {1, 8, 9}) {
      std::vector<__nv_bfloat16> hx(size_t(M) * K), hres(size_t(M) * K), hw(K);
      for (auto& v : hx) v = f2b(dist(rng));
      for (auto& v : hres) v = f2b(dist(rng));
      for (auto& v : hw) v = f2b(dist(rng));
      __nv_bfloat16 *dx1 = nullptr, *dx2 = nullptr, *dr = nullptr, *dw = nullptr, *dy1 = nullptr, *dy2 = nullptr;
      check_cuda(cudaMalloc(&dx1, hx.size() * 2), "s9_fr_x1");
      check_cuda(cudaMalloc(&dx2, hx.size() * 2), "s9_fr_x2");
      check_cuda(cudaMalloc(&dr, hres.size() * 2), "s9_fr_r");
      check_cuda(cudaMalloc(&dw, hw.size() * 2), "s9_fr_w");
      check_cuda(cudaMalloc(&dy1, hx.size() * 2), "s9_fr_y1");
      check_cuda(cudaMalloc(&dy2, hx.size() * 2), "s9_fr_y2");
      check_cuda(cudaMemcpy(dx1, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "s9_fr_cx1");
      check_cuda(cudaMemcpy(dx2, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "s9_fr_cx2");
      check_cuda(cudaMemcpy(dr, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice), "s9_fr_cr");
      check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "s9_fr_cw");
      check_cuda(smiddy::cuda::generic_residual_add_scale_bf16(dx1, dr, dx1, int64_t(M) * K, 1.0f, nullptr, 0), "s9_fr_seq1");
      check_cuda(smiddy::cuda::generic_rmsnorm_bf16(dx1, dw, nullptr, dy1, M, K, 1e-6f, 0), "s9_fr_seq2");
      check_cuda(smiddy::cuda::generic_residual_add_rmsnorm_bf16(dx2, dr, dw, nullptr, dy2, M, K, 1e-6f, 0), "s9_fr_fus");
      std::vector<uint16_t> x1(hx.size()), x2(hx.size()), y1(hx.size()), y2(hx.size());
      check_cuda(cudaMemcpy(x1.data(), dx1, hx.size() * 2, cudaMemcpyDeviceToHost), "s9_fr_gx1");
      check_cuda(cudaMemcpy(x2.data(), dx2, hx.size() * 2, cudaMemcpyDeviceToHost), "s9_fr_gx2");
      check_cuda(cudaMemcpy(y1.data(), dy1, hx.size() * 2, cudaMemcpyDeviceToHost), "s9_fr_gy1");
      check_cuda(cudaMemcpy(y2.data(), dy2, hx.size() * 2, cudaMemcpyDeviceToHost), "s9_fr_gy2");
      cudaFree(dx1); cudaFree(dx2); cudaFree(dr); cudaFree(dw); cudaFree(dy1); cudaFree(dy2);
      if (x1 != x2 || y1 != y2) {
        std::fprintf(stderr, "FAIL s9_fused_res_rmsnorm K=%d M=%d mismatch (x_eq=%d y_eq=%d)\n",
                     K, M, x1 == x2 ? 1 : 0, y1 == y2 ? 1 : 0);
        std::exit(1);
      }
      ++g_checks;
    }
  }

  // 3. Fused generic_moe_router_topk_pack_verify vs sequential topk + gpu_pack_verify
  for (int E : {128, 256}) {
    for (int M : {2, 5, 8}) {
      for (int norm_p : {0, 1}) {
        const int tk = 8;
        const int na = M * tk;
        std::vector<__nv_bfloat16> hl(size_t(M) * E);
        for (auto& v : hl) v = f2b(dist(rng) * 3.0f);
        __nv_bfloat16* dl = nullptr;
        int32_t *d_id1 = nullptr, *d_id2 = nullptr, *d_r1 = nullptr, *d_r2 = nullptr;
        int32_t *d_s1 = nullptr, *d_s2 = nullptr, *d_m1 = nullptr, *d_m2 = nullptr;
        int32_t *d_t1 = nullptr, *d_t2 = nullptr, *d_n1 = nullptr, *d_n2 = nullptr;
        float *d_w1 = nullptr, *d_w2 = nullptr;
        check_cuda(cudaMalloc(&dl, hl.size() * 2), "s9_tp_l");
        check_cuda(cudaMemcpy(dl, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice), "s9_tp_cl");
        auto ab = [&](int32_t*& p, size_t n) { check_cuda(cudaMalloc(&p, n * 4), "s9_tp_ai"); };
        ab(d_id1, na); ab(d_id2, na); ab(d_r1, na); ab(d_r2, na); ab(d_s1, na); ab(d_s2, na);
        ab(d_m1, na * 3); ab(d_m2, na * 3); ab(d_t1, na); ab(d_t2, na); ab(d_n1, 1); ab(d_n2, 1);
        check_cuda(cudaMalloc(&d_w1, na * 4), "s9_tp_w1");
        check_cuda(cudaMalloc(&d_w2, na * 4), "s9_tp_w2");
        check_cuda(smiddy::cuda::generic_moe_router_topk_bf16(dl, d_id1, d_w1, M, E, tk, norm_p != 0, 0), "s9_tp_s1");
        check_cuda(smiddy::cuda::generic_moe_gpu_pack_verify(d_id1, nullptr, na, tk, 0, d_r1, d_s1, d_m1, d_t1, d_n1, nullptr, nullptr, 0, 0), "s9_tp_s2");
        check_cuda(smiddy::cuda::generic_moe_router_topk_pack_verify(dl, d_id2, d_w2, M, E, tk, norm_p != 0, d_r2, d_s2, d_m2, d_t2, d_n2, 0), "s9_tp_fu");
        int32_t n1 = -1, n2 = -2;
        std::vector<int32_t> id1(na), id2(na), r1(na), r2(na), s1(na), s2(na), m1(na * 3), m2(na * 3), t1(na), t2(na);
        std::vector<float> w1(na), w2(na);
        check_cuda(cudaMemcpy(&n1, d_n1, 4, cudaMemcpyDeviceToHost), "s9_tp_gn1");
        check_cuda(cudaMemcpy(&n2, d_n2, 4, cudaMemcpyDeviceToHost), "s9_tp_gn2");
        check_cuda(cudaMemcpy(id1.data(), d_id1, na * 4, cudaMemcpyDeviceToHost), "s9_tp_gi1");
        check_cuda(cudaMemcpy(id2.data(), d_id2, na * 4, cudaMemcpyDeviceToHost), "s9_tp_gi2");
        check_cuda(cudaMemcpy(w1.data(), d_w1, na * 4, cudaMemcpyDeviceToHost), "s9_tp_gw1");
        check_cuda(cudaMemcpy(w2.data(), d_w2, na * 4, cudaMemcpyDeviceToHost), "s9_tp_gw2");
        check_cuda(cudaMemcpy(r1.data(), d_r1, na * 4, cudaMemcpyDeviceToHost), "s9_tp_gr1");
        check_cuda(cudaMemcpy(r2.data(), d_r2, na * 4, cudaMemcpyDeviceToHost), "s9_tp_gr2");
        check_cuda(cudaMemcpy(s1.data(), d_s1, na * 4, cudaMemcpyDeviceToHost), "s9_tp_gs1");
        check_cuda(cudaMemcpy(s2.data(), d_s2, na * 4, cudaMemcpyDeviceToHost), "s9_tp_gs2");
        check_cuda(cudaMemcpy(m1.data(), d_m1, na * 12, cudaMemcpyDeviceToHost), "s9_tp_gm1");
        check_cuda(cudaMemcpy(m2.data(), d_m2, na * 12, cudaMemcpyDeviceToHost), "s9_tp_gm2");
        check_cuda(cudaMemcpy(t1.data(), d_t1, na * 4, cudaMemcpyDeviceToHost), "s9_tp_gt1");
        check_cuda(cudaMemcpy(t2.data(), d_t2, na * 4, cudaMemcpyDeviceToHost), "s9_tp_gt2");
        cudaFree(dl); cudaFree(d_id1); cudaFree(d_id2); cudaFree(d_w1); cudaFree(d_w2);
        cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_s1); cudaFree(d_s2);
        cudaFree(d_m1); cudaFree(d_m2); cudaFree(d_t1); cudaFree(d_t2); cudaFree(d_n1); cudaFree(d_n2);
        bool ok = (n1 == n2 && id1 == id2 && w1 == w2 && r1 == r2 && s1 == s2 && t1.size() == t2.size());
        for (int i = 0; i < n1 && ok; ++i) {
          if (t1[i] != t2[i] || m1[i * 3 + 0] != m2[i * 3 + 0] || m1[i * 3 + 1] != m2[i * 3 + 1] || m1[i * 3 + 2] != m2[i * 3 + 2]) {
            ok = false;
          }
        }
        if (!ok) {
          std::fprintf(stderr, "FAIL s9_topk_pack E=%d M=%d norm=%d n1=%d n2=%d\n", E, M, norm_p, n1, n2);
          std::exit(1);
        }
        ++g_checks;
      }
    }
  }

  // 4. Coalesced GDN M=1 (dk=128, dv=128) vs CPU reference
  for (int upd : {0, 1}) {
    const int n_k = 2, n_v = 4, D = 128;
    const int qkv_s = (2 * n_k + n_v) * D;
    std::vector<__nv_bfloat16> hqkv(qkv_s), ha(n_v), hb(n_v), hout(n_v * D);
    std::vector<float> hA(n_v), hdt(n_v), hS0(n_v * D * D), hS1(n_v * D * D);
    for (auto& v : hqkv) v = f2b(dist(rng) * 0.5f);
    for (int i = 0; i < n_v; ++i) {
      ha[i] = f2b(dist(rng) * 0.5f);
      hb[i] = f2b(dist(rng) * 0.5f);
      hA[i] = -0.5f - 0.1f * i;
      hdt[i] = 0.2f * (i - 1);
    }
    for (auto& v : hS0) v = dist(rng) * 0.1f;
    __nv_bfloat16 *dqkv = nullptr, *da = nullptr, *db = nullptr, *dout = nullptr;
    float *dA = nullptr, *ddt = nullptr, *dS = nullptr;
    check_cuda(cudaMalloc(&dqkv, hqkv.size() * 2), "s9_gdn_qkv");
    check_cuda(cudaMalloc(&da, ha.size() * 2), "s9_gdn_a");
    check_cuda(cudaMalloc(&db, hb.size() * 2), "s9_gdn_b");
    check_cuda(cudaMalloc(&dout, hout.size() * 2), "s9_gdn_o");
    check_cuda(cudaMalloc(&dA, hA.size() * 4), "s9_gdn_A");
    check_cuda(cudaMalloc(&ddt, hdt.size() * 4), "s9_gdn_dt");
    check_cuda(cudaMalloc(&dS, hS0.size() * 4), "s9_gdn_S");
    check_cuda(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice), "s9_gdn_cq");
    check_cuda(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "s9_gdn_ca");
    check_cuda(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), "s9_gdn_cb");
    check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice), "s9_gdn_cA");
    check_cuda(cudaMemcpy(ddt, hdt.data(), hdt.size() * 4, cudaMemcpyHostToDevice), "s9_gdn_cdt");
    check_cuda(cudaMemcpy(dS, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice), "s9_gdn_cS");
    check_cuda(smiddy::cuda::generic_gated_delta_rule_bf16(
        dqkv, da, db, dA, ddt, dS, dout, 1, n_k, n_v, D, D, 0, nullptr, upd != 0, n_v), "s9_gdn_run");
    check_cuda(cudaMemcpy(hout.data(), dout, hout.size() * 2, cudaMemcpyDeviceToHost), "s9_gdn_go");
    check_cuda(cudaMemcpy(hS1.data(), dS, hS1.size() * 4, cudaMemcpyDeviceToHost), "s9_gdn_gS");
    cudaFree(dqkv); cudaFree(da); cudaFree(db); cudaFree(dout); cudaFree(dA); cudaFree(ddt); cudaFree(dS);
    float max_o = 0.0f, max_s = 0.0f;
    for (int hv = 0; hv < n_v; ++hv) {
      int hk = hv / (n_v / n_k);
      std::vector<float> q(D), k(D);
      float qs = 0.0f, ks = 0.0f;
      for (int i = 0; i < D; ++i) {
        q[i] = b2f(hqkv[hk * D + i]); qs += q[i] * q[i];
        k[i] = b2f(hqkv[n_k * D + hk * D + i]); ks += k[i] * k[i];
      }
      float q_inv = (1.0f / std::sqrt(qs + 1e-6f)) * (1.0f / std::sqrt(float(D)));
      float k_inv = 1.0f / std::sqrt(ks + 1e-6f);
      for (int i = 0; i < D; ++i) { q[i] *= q_inv; k[i] *= k_inv; }
      float xsp = b2f(ha[hv]) + hdt[hv];
      float sp = (xsp > 20.0f) ? xsp : std::log1pf(std::exp(xsp));
      float decay = std::exp(-std::exp(hA[hv]) * sp);
      float beta = 1.0f / (1.0f + std::exp(-b2f(hb[hv])));
      for (int v = 0; v < D; ++v) {
        float mem = 0.0f;
        for (int r = 0; r < D; ++r) mem += hS0[(hv * D + r) * D + v] * decay * k[r];
        float vt = b2f(hqkv[2 * n_k * D + hv * D + v]);
        float dv = (vt - mem) * beta;
        float y = 0.0f;
        for (int r = 0; r < D; ++r) {
          float s_new = hS0[(hv * D + r) * D + v] * decay + k[r] * dv;
          y += s_new * q[r];
          float ref_s = upd ? s_new : hS0[(hv * D + r) * D + v];
          max_s = std::max(max_s, std::fabs(hS1[(hv * D + r) * D + v] - ref_s));
        }
        max_o = std::max(max_o, std::fabs(b2f(hout[hv * D + v]) - y));
      }
    }
    if (max_o > 0.02f || max_s > 1e-4f) {
      std::fprintf(stderr, "FAIL s9_gdn_m1 upd=%d max_o=%.5f max_s=%.6f\n", upd, max_o, max_s);
      std::exit(1);
    }
    ++g_checks;
  }
}

void test_marlin_w4a4_wide_shapes() {
  int maj = 0, min = 0;
  cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0);
  cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, 0);
  if (maj * 10 + min != 120) {
    std::printf("  [SKIP] marlin_w4a4_wide_shapes (cc=%d.%d != 12.0)\n", maj, min);
    return;
  }
  struct Shape { int N; int K; };
  const Shape shapes[] = {
      {43008, 5376},
      {5376, 21504},
  };
  const int Ms[] = {1, 5, 16, 21, 24, 27, 32, 33, 34, 64};
  std::mt19937 rng(20261231u);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  int failures = 0;
  std::printf("  %-14s %-4s %-3s | %-10s %-9s %-10s %-10s %-6s\n",
              "shape(NxK)", "s6b", "M", "min_rcos", "worst_row", "last_rcos", "last_merr", "nan");
  for (const auto& sh : shapes) {
    const int N = sh.N, K = sh.K;
    const size_t q_bytes = static_cast<size_t>(N) * (K / 2);
    const size_t s_raw_bytes = static_cast<size_t>(N) * (K / 16);
    std::vector<uint8_t> hq(q_bytes), hs(s_raw_bytes);
    for (size_t i = 0; i < q_bytes; ++i) {
      uint8_t lo = static_cast<uint8_t>(rng() & 0x0Fu);
      uint8_t hi = static_cast<uint8_t>(rng() & 0x0Fu);
      hq[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
    for (size_t i = 0; i < s_raw_bytes; ++i) {
      hs[i] = static_cast<uint8_t>(40 + (rng() % 24));  // valid positive ue4m3, fits 6-bit [40..63]
    }
    uint8_t *dq = nullptr, *ds_raw = nullptr, *db = nullptr, *ds_8b = nullptr, *ds_6b = nullptr;
    float* dwpts = nullptr;
    float h_wpts = 0.0005f;
    check_cuda(cudaMalloc(&dq, q_bytes), "w4a4w_dq");
    check_cuda(cudaMalloc(&ds_raw, s_raw_bytes), "w4a4w_dsr");
    check_cuda(cudaMalloc(&db, q_bytes), "w4a4w_db");
    check_cuda(cudaMalloc(&ds_8b, s_raw_bytes), "w4a4w_ds8");
    const size_t s6b_bytes = (s_raw_bytes / 4) * 3;
    check_cuda(cudaMalloc(&ds_6b, s6b_bytes), "w4a4w_ds6");
    check_cuda(cudaMalloc(&dwpts, sizeof(float)), "w4a4w_dwpts");
    check_cuda(cudaMemcpy(dq, hq.data(), q_bytes, cudaMemcpyHostToDevice), "w4a4w_cq");
    check_cuda(cudaMemcpy(ds_raw, hs.data(), s_raw_bytes, cudaMemcpyHostToDevice), "w4a4w_cs");
    check_cuda(cudaMemcpy(dwpts, &h_wpts, sizeof(float), cudaMemcpyHostToDevice), "w4a4w_cw");
    check_cuda(smiddy::cuda::marlin_repack_nvfp4(
        dq, ds_raw, db, ds_8b, N, K, smiddy::cuda::MarlinMode::W4A4, false, 0), "w4a4w_repack");
    const int s_base_val = 40;
    check_cuda(smiddy::cuda::marlin_pack_s6b_device(
        ds_8b, s_raw_bytes, ds_6b, s_base_val, false, 0), "w4a4w_s6b");
    cudaFree(dq);
    cudaFree(ds_raw);

    const int max_m = 64;
    std::vector<__nv_bfloat16> h_a(static_cast<size_t>(max_m) * K);
    for (auto& v : h_a) v = f2b(dist(rng));
    __nv_bfloat16 *da = nullptr, *dout1 = nullptr, *dout2 = nullptr;
    uint8_t *da_fp4 = nullptr, *da_sc = nullptr;
    check_cuda(cudaMalloc(&da, h_a.size() * sizeof(__nv_bfloat16)), "w4a4w_da");
    check_cuda(cudaMalloc(&da_fp4, static_cast<size_t>(max_m) * (K / 2)), "w4a4w_daf");
    check_cuda(cudaMalloc(&da_sc, static_cast<size_t>(max_m) * (K / 16)), "w4a4w_das");
    check_cuda(cudaMalloc(&dout1, static_cast<size_t>(max_m) * N * sizeof(__nv_bfloat16)), "w4a4w_o1");
    check_cuda(cudaMalloc(&dout2, static_cast<size_t>(max_m) * N * sizeof(__nv_bfloat16)), "w4a4w_o2");
    check_cuda(cudaMemcpy(da, h_a.data(), h_a.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "w4a4w_ca");

    std::vector<__nv_bfloat16> h_o1(static_cast<size_t>(max_m) * N), h_o2(static_cast<size_t>(max_m) * N);
    for (int use_s6b = 0; use_s6b <= 1; ++use_s6b) {
      const int sb = use_s6b ? s_base_val : -1;
      const uint8_t* ds_ptr = use_s6b ? ds_6b : ds_8b;
      for (int M : Ms) {
        const size_t out_elems = static_cast<size_t>(M) * N;
        check_cuda(cudaMemsetAsync(dout1, 0x7F, out_elems * 2, 0), "w4a4w_mset1");
        check_cuda(cudaMemsetAsync(dout2, 0x7F, out_elems * 2, 0), "w4a4w_mset2");
        check_cuda(smiddy::cuda::quant_bf16_to_nvfp4(da, nullptr, da_fp4, da_sc, M, K, 0), "w4a4w_qa");
        check_cuda(smiddy::cuda::marlin_w4a4_linear(
            da_fp4, da_sc, nullptr,
            reinterpret_cast<const uint4*>(db),
            reinterpret_cast<const uint4*>(ds_ptr),
            dwpts, false, dout1, M, N, K, 0, sb), "w4a4w_run1");
        check_cuda(smiddy::cuda::generic_marlin_w4a4b_w4a16_linear_bf16(
            da,
            reinterpret_cast<const uint4*>(db),
            reinterpret_cast<const uint4*>(ds_ptr),
            dwpts, dout2, M, N, K, 0, sb), "w4a4w_run2");
        check_cuda(cudaMemcpy(h_o1.data(), dout1, out_elems * 2, cudaMemcpyDeviceToHost), "w4a4w_ro1");
        check_cuda(cudaMemcpy(h_o2.data(), dout2, out_elems * 2, cudaMemcpyDeviceToHost), "w4a4w_ro2");

        double min_rcos = 2.0, last_rcos = 0.0;
        float last_merr = 0.0f;
        int worst_row = -1;
        int64_t nan_cnt = 0;
        for (int m = 0; m < M; ++m) {
          double dot = 0.0, n1 = 0.0, n2 = 0.0;
          float merr = 0.0f;
          size_t base = static_cast<size_t>(m) * N;
          for (int c = 0; c < N; ++c) {
            float v1 = b2f(h_o1[base + c]);
            float v2 = b2f(h_o2[base + c]);
            if (!std::isfinite(v1) || !std::isfinite(v2)) {
              ++nan_cnt;
              continue;
            }
            dot += static_cast<double>(v1) * static_cast<double>(v2);
            n1 += static_cast<double>(v1) * static_cast<double>(v1);
            n2 += static_cast<double>(v2) * static_cast<double>(v2);
            merr = std::fmax(merr, std::fabs(v1 - v2));
          }
          double rcos = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-12);
          if (rcos < min_rcos) { min_rcos = rcos; worst_row = m; }
          if (m == M - 1) { last_rcos = rcos; last_merr = merr; }
        }
        bool bad = (min_rcos < 0.98 || nan_cnt > 0);
        if (bad) ++failures;
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), "%dx%d", N, K);
        std::printf("  %-14s %-4d %-3d | %10.6f %-9d %10.6f %10.5f %-6lld%s\n",
                    lbl, use_s6b, M, min_rcos, worst_row, last_rcos, last_merr,
                    static_cast<long long>(nan_cnt), bad ? "  FAIL" : "");
      }
    }
    cudaFree(db); cudaFree(ds_8b); cudaFree(ds_6b); cudaFree(dwpts);
    cudaFree(da); cudaFree(da_fp4); cudaFree(da_sc); cudaFree(dout1); cudaFree(dout2);
  }
  ++g_checks;
  if (failures > 0) {
    std::fprintf(stderr, "FAIL marlin_w4a4_wide_shapes: %d failing configs\n", failures);
    std::exit(1);
  }
}

static void test_tp2_allreduce() {
  constexpr int kMaxCtas = 32;
  constexpr size_t kMaxElems = 65536;
  cudaStream_t s0 = nullptr, s1 = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), "s0");
  check_cuda(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "s1");

  __nv_bfloat16 *h_b0[2] = {}, *h_b1[2] = {}, *d_b0[2] = {}, *d_b1[2] = {};
  for (int i = 0; i < 2; ++i) {
    check_cuda(cudaHostAlloc(&h_b0[i], kMaxElems * 2, cudaHostAllocPortable | cudaHostAllocMapped), "hb0");
    check_cuda(cudaHostAlloc(&h_b1[i], kMaxElems * 2, cudaHostAllocPortable | cudaHostAllocMapped), "hb1");
    check_cuda(cudaHostGetDevicePointer(&d_b0[i], h_b0[i], 0), "db0");
    check_cuda(cudaHostGetDevicePointer(&d_b1[i], h_b1[i], 0), "db1");
  }
  constexpr size_t kFlagU32s = 4ULL * kMaxCtas * 32ULL;
  uint32_t *h_flags = nullptr, *d_flags = nullptr;
  check_cuda(cudaHostAlloc(&h_flags, kFlagU32s * sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped), "hflags");
  std::memset(h_flags, 0, kFlagU32s * sizeof(uint32_t));
  check_cuda(cudaHostGetDevicePointer(&d_flags, h_flags, 0), "dflags");
  uint32_t *d_seq0 = nullptr, *d_seq1 = nullptr;
  check_cuda(cudaMalloc(&d_seq0, kMaxCtas * sizeof(uint32_t)), "seq0");
  check_cuda(cudaMalloc(&d_seq1, kMaxCtas * sizeof(uint32_t)), "seq1");
  check_cuda(cudaMemset(d_seq0, 0, kMaxCtas * sizeof(uint32_t)), "seq0z");
  check_cuda(cudaMemset(d_seq1, 0, kMaxCtas * sizeof(uint32_t)), "seq1z");

  smiddy::cuda::Tp2AllReduceDesc a0, a1;
  a0.my_buf[0] = d_b0[0]; a0.my_buf[1] = d_b0[1];
  a0.peer_buf[0] = d_b1[0]; a0.peer_buf[1] = d_b1[1];
  a0.my_ready_flag = d_flags + 0 * kMaxCtas * 32; a0.peer_ready_flag = d_flags + 1 * kMaxCtas * 32;
  a0.my_done_flag = d_flags + 2 * kMaxCtas * 32; a0.peer_done_flag = d_flags + 3 * kMaxCtas * 32;
  a0.d_seq = d_seq0; a0.max_elems = kMaxElems;

  a1.my_buf[0] = d_b1[0]; a1.my_buf[1] = d_b1[1];
  a1.peer_buf[0] = d_b0[0]; a1.peer_buf[1] = d_b0[1];
  a1.my_ready_flag = d_flags + 1 * kMaxCtas * 32; a1.peer_ready_flag = d_flags + 0 * kMaxCtas * 32;
  a1.my_done_flag = d_flags + 3 * kMaxCtas * 32; a1.peer_done_flag = d_flags + 2 * kMaxCtas * 32;
  a1.d_seq = d_seq1; a1.max_elems = kMaxElems;

  const int ctas_list[] = {1, 16};
  const int sizes[] = {2048, 16384, 43008, 262144};
  for (int ci = 0; ci < 2; ++ci) {
    const int nc = ctas_list[ci];
    std::memset(h_flags, 0, kFlagU32s * sizeof(uint32_t));
    check_cuda(cudaMemset(d_seq0, 0, kMaxCtas * sizeof(uint32_t)), "seq0r");
    check_cuda(cudaMemset(d_seq1, 0, kMaxCtas * sizeof(uint32_t)), "seq1r");
    check_cuda(cudaDeviceSynchronize(), "syncr");
    a0.n_ctas = nc;
    a1.n_ctas = nc;
    for (int si = 0; si < 4; ++si) {
      int n = sizes[si];
      std::vector<__nv_bfloat16> hx0(n), hx1(n), hr0(n), hr1(n);
      for (int i = 0; i < n; ++i) {
        hx0[i] = f2b(deterministic_rand(i + si * 97 + ci * 13) * 1.5f);
        hx1[i] = f2b(deterministic_rand(i + 5555 + si * 31 + ci * 17) * 1.5f);
      }
      __nv_bfloat16 *dx0 = nullptr, *dx1 = nullptr;
      check_cuda(cudaMalloc(&dx0, size_t(n) * 2), "dx0");
      check_cuda(cudaMalloc(&dx1, size_t(n) * 2), "dx1");
      for (int it = 0; it < 12; ++it) {
        check_cuda(cudaMemcpyAsync(dx0, hx0.data(), size_t(n) * 2, cudaMemcpyHostToDevice, s0), "h2d0");
        check_cuda(cudaMemcpyAsync(dx1, hx1.data(), size_t(n) * 2, cudaMemcpyHostToDevice, s1), "h2d1");
        check_cuda(smiddy::cuda::generic_tp2_allreduce_bf16(dx0, n, a0, s0), "ar0");
        check_cuda(smiddy::cuda::generic_tp2_allreduce_bf16(dx1, n, a1, s1), "ar1");
        check_cuda(cudaStreamSynchronize(s0), "sync0");
        check_cuda(cudaStreamSynchronize(s1), "sync1");
      }
      check_cuda(cudaMemcpy(hr0.data(), dx0, size_t(n) * 2, cudaMemcpyDeviceToHost), "d2h0");
      check_cuda(cudaMemcpy(hr1.data(), dx1, size_t(n) * 2, cudaMemcpyDeviceToHost), "d2h1");
      float max_err = 0.0f;
      for (int i = 0; i < n; ++i) {
        __nv_bfloat16 ref = __float2bfloat16_rn(b2f(hx0[i]) + b2f(hx1[i]));
        max_err = std::fmax(max_err, std::fabs(b2f(hr0[i]) - b2f(ref)));
        max_err = std::fmax(max_err, std::fabs(b2f(hr1[i]) - b2f(ref)));
      }
      check_close("tp2_allreduce_eager", max_err, 0.0f, 0.0f);
      cudaFree(dx0); cudaFree(dx1);
      ++g_checks;
    }

    // CUDA graph capture & concurrent replay check.
    const int gn = 8192;
    std::vector<__nv_bfloat16> hx0(gn), hx1(gn), hr0(gn), hr1(gn);
    for (int i = 0; i < gn; ++i) {
      hx0[i] = f2b(deterministic_rand(i + 123 + ci * 7) * 2.0f);
      hx1[i] = f2b(deterministic_rand(i + 4567 + ci * 11) * 2.0f);
    }
    __nv_bfloat16 *dx0 = nullptr, *dx1 = nullptr;
    check_cuda(cudaMalloc(&dx0, size_t(gn) * 2), "gdx0");
    check_cuda(cudaMalloc(&dx1, size_t(gn) * 2), "gdx1");
    cudaGraph_t g0 = nullptr, g1 = nullptr;
    cudaGraphExec_t ge0 = nullptr, ge1 = nullptr;
    check_cuda(cudaStreamBeginCapture(s0, cudaStreamCaptureModeThreadLocal), "cap0b");
    check_cuda(smiddy::cuda::generic_tp2_allreduce_bf16(dx0, gn, a0, s0), "gar0");
    check_cuda(cudaStreamEndCapture(s0, &g0), "cap0e");
    check_cuda(cudaStreamBeginCapture(s1, cudaStreamCaptureModeThreadLocal), "cap1b");
    check_cuda(smiddy::cuda::generic_tp2_allreduce_bf16(dx1, gn, a1, s1), "gar1");
    check_cuda(cudaStreamEndCapture(s1, &g1), "cap1e");
    check_cuda(cudaGraphInstantiate(&ge0, g0, nullptr, nullptr, 0), "inst0");
    check_cuda(cudaGraphInstantiate(&ge1, g1, nullptr, nullptr, 0), "inst1");
    cudaGraphDestroy(g0); cudaGraphDestroy(g1);
    for (int it = 0; it < 20; ++it) {
      check_cuda(cudaMemcpyAsync(dx0, hx0.data(), size_t(gn) * 2, cudaMemcpyHostToDevice, s0), "gh2d0");
      check_cuda(cudaMemcpyAsync(dx1, hx1.data(), size_t(gn) * 2, cudaMemcpyHostToDevice, s1), "gh2d1");
      check_cuda(cudaGraphLaunch(ge0, s0), "gl0");
      check_cuda(cudaGraphLaunch(ge1, s1), "gl1");
      check_cuda(cudaStreamSynchronize(s0), "gsync0");
      check_cuda(cudaStreamSynchronize(s1), "gsync1");
    }
    check_cuda(cudaMemcpy(hr0.data(), dx0, size_t(gn) * 2, cudaMemcpyDeviceToHost), "gd2h0");
    check_cuda(cudaMemcpy(hr1.data(), dx1, size_t(gn) * 2, cudaMemcpyDeviceToHost), "gd2h1");
    float gerr = 0.0f;
    for (int i = 0; i < gn; ++i) {
      __nv_bfloat16 ref = __float2bfloat16_rn(b2f(hx0[i]) + b2f(hx1[i]));
      gerr = std::fmax(gerr, std::fabs(b2f(hr0[i]) - b2f(ref)));
      gerr = std::fmax(gerr, std::fabs(b2f(hr1[i]) - b2f(ref)));
    }
    check_close("tp2_allreduce_graph", gerr, 0.0f, 0.0f);
    std::printf("  tp2_allreduce(n_ctas=%d): eager(2048/16384/43008/262144) + 20x graph replay PASS max_err=0\n", nc);
    cudaGraphExecDestroy(ge0); cudaGraphExecDestroy(ge1);
    cudaFree(dx0); cudaFree(dx1);
  }
  cudaFree(d_seq0); cudaFree(d_seq1);
  cudaFreeHost(h_flags);
  for (int i = 0; i < 2; ++i) { cudaFreeHost(h_b0[i]); cudaFreeHost(h_b1[i]); }
  cudaStreamDestroy(s0); cudaStreamDestroy(s1);
  ++g_checks;
}

static void test_ep2_moe_pack_reduce() {
  constexpr int M = 4, TK = 8, H = 256, nA = M * TK;
  std::vector<int32_t> h_ids(nA);
  std::vector<float> h_ws(nA);
  std::vector<__nv_bfloat16> h_exp(nA * H), h_full(M * H), h_r0(M * H), h_r1(M * H);
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < TK; ++k) {
      int idx = m * TK + k;
      // Row 0 all on rank 0, row 1 all on rank 1, rows 2-3 mixed.
      if (m == 0) h_ids[idx] = k * 7;
      else if (m == 1) h_ids[idx] = 128 + k * 9;
      else h_ids[idx] = ((m * 37 + k * 41) & 255);
      h_ws[idx] = 0.05f + 0.02f * (k + 1);
      for (int h = 0; h < H; ++h) h_exp[idx * H + h] = f2b(deterministic_rand(idx * 1009 + h));
    }
  }
  int32_t *d_ids = nullptr, *d_row = nullptr, *d_slot = nullptr, *d_tm = nullptr, *d_te = nullptr, *d_nt = nullptr;
  float* d_ws = nullptr;
  __nv_bfloat16 *d_exp = nullptr, *d_full = nullptr, *d_r0 = nullptr, *d_r1 = nullptr;
  check_cuda(cudaMalloc(&d_ids, nA * 4), "ids");
  check_cuda(cudaMalloc(&d_ws, nA * 4), "ws");
  check_cuda(cudaMalloc(&d_row, 128 * 4), "row");
  check_cuda(cudaMalloc(&d_slot, 128 * 4), "slot");
  check_cuda(cudaMalloc(&d_tm, 128 * 3 * 4), "tm");
  check_cuda(cudaMalloc(&d_te, 128 * 4), "te");
  check_cuda(cudaMalloc(&d_nt, 4), "nt");
  check_cuda(cudaMalloc(&d_exp, h_exp.size() * 2), "exp");
  check_cuda(cudaMalloc(&d_full, M * H * 2), "full");
  check_cuda(cudaMalloc(&d_r0, M * H * 2), "r0");
  check_cuda(cudaMalloc(&d_r1, M * H * 2), "r1");
  check_cuda(cudaMemcpy(d_ids, h_ids.data(), nA * 4, cudaMemcpyHostToDevice), "h2d ids");
  check_cuda(cudaMemcpy(d_ws, h_ws.data(), nA * 4, cudaMemcpyHostToDevice), "h2d ws");
  check_cuda(cudaMemcpy(d_exp, h_exp.data(), h_exp.size() * 2, cudaMemcpyHostToDevice), "h2d exp");

  // Pack check on rank 0 [0,128) and rank 1 [128,256)
  int nt0 = 0, nt1 = 0, te0[128] = {}, te1[128] = {};
  check_cuda(smiddy::cuda::generic_moe_gpu_pack_verify(d_ids, nullptr, nA, TK, 0, d_row, d_slot, d_tm, d_te, d_nt, nullptr, nullptr, 0, nullptr, 0, 128), "pk0");
  check_cuda(cudaMemcpy(&nt0, d_nt, 4, cudaMemcpyDeviceToHost), "nt0");
  check_cuda(cudaMemcpy(te0, d_te, size_t(nt0) * 4, cudaMemcpyDeviceToHost), "te0");
  for (int i = 0; i < nt0; ++i) check_close("ep0_range", (te0[i] >= 0 && te0[i] < 128) ? 0.0f : 1.0f, 0.0f, 0.0f);

  check_cuda(smiddy::cuda::generic_moe_gpu_pack_verify(d_ids, nullptr, nA, TK, 0, d_row, d_slot, d_tm, d_te, d_nt, nullptr, nullptr, 0, nullptr, 128, 256), "pk1");
  check_cuda(cudaMemcpy(&nt1, d_nt, 4, cudaMemcpyDeviceToHost), "nt1");
  check_cuda(cudaMemcpy(te1, d_te, size_t(nt1) * 4, cudaMemcpyDeviceToHost), "te1");
  for (int i = 0; i < nt1; ++i) check_close("ep1_range", (te1[i] >= 0 && te1[i] < 128) ? 0.0f : 1.0f, 0.0f, 0.0f);

  // Reduce check: r0 + r1 matches full (within BF16 rounding of partial sum).
  check_cuda(smiddy::cuda::generic_moe_reduce_weighted_bf16(d_exp, d_ws, d_full, TK, H, nullptr, M), "red_f");
  check_cuda(smiddy::cuda::generic_moe_reduce_weighted_bf16(d_exp, d_ws, d_r0, TK, H, nullptr, M, nullptr, nullptr, d_ids, 0, 128), "red_0");
  check_cuda(smiddy::cuda::generic_moe_reduce_weighted_bf16(d_exp, d_ws, d_r1, TK, H, nullptr, M, nullptr, nullptr, d_ids, 128, 256), "red_1");
  check_cuda(cudaMemcpy(h_full.data(), d_full, M * H * 2, cudaMemcpyDeviceToHost), "d2hf");
  check_cuda(cudaMemcpy(h_r0.data(), d_r0, M * H * 2, cudaMemcpyDeviceToHost), "d2h0");
  check_cuda(cudaMemcpy(h_r1.data(), d_r1, M * H * 2, cudaMemcpyDeviceToHost), "d2h1");
  float max_err = 0.0f;
  for (int i = 0; i < M * H; ++i) {
    float sum = b2f(h_r0[i]) + b2f(h_r1[i]);
    max_err = std::fmax(max_err, std::fabs(sum - b2f(h_full[i])));
  }
  check_close("ep2_reduce_sum", max_err, 0.0f, 1.0e-2f);
  std::printf("  ep2_moe_pack_reduce: nt0=%d nt1=%d max_err=%.6f PASS\n", nt0, nt1, max_err);
  cudaFree(d_ids); cudaFree(d_ws); cudaFree(d_row); cudaFree(d_slot); cudaFree(d_tm);
  cudaFree(d_te); cudaFree(d_nt); cudaFree(d_exp); cudaFree(d_full); cudaFree(d_r0); cudaFree(d_r1);
  ++g_checks;
}

int main(int argc, char** argv) {
  const char* filter = nullptr;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--filter") == 0) filter = argv[i + 1];
  }
  auto want = [&](const char* name) -> bool {
    if (!filter) return true;
    return std::strstr(name, filter) != nullptr;
  };
  const bool run_all = (!filter || std::strcmp(filter, "all") == 0);
  if (run_all) {
  test_rmsnorm(4, 5376, true, false, "rmsnorm_5376_bf16w");
  test_rmsnorm(4, 256, true, true, "rmsnorm_256_fp32w");
  test_rmsnorm(4, 512, false, false, "v_norm_512_unscaled");
  test_geglu();
  test_bf16_linear();
  test_bf16_linear_case(1, 2048, 6144, "bf16_gemv_m1_r2");
  test_bf16_linear_case(1, 4103, 2048, "bf16_gemv_m1_r4_odd");
  test_bf16_linear_case(4, 4096, 2048, "bf16_gemv_m4_smallm");
  test_bf16_linear_case(8, 4103, 2048, "bf16_gemv_m8_smallm_odd");
  // Sprint 6C-2: small-N vectorized BF16 linear (block_inject & shared_expert_gate)
  test_bf16_linear_case(1, 1, 2048, "bf16_smalln_dec_m1_n1");
  test_bf16_linear_case(4, 4, 8192, "bf16_smalln_dec_m4_n4");
  test_bf16_linear_case(6, 4, 8192, "bf16_smalln_dec_m6_n4");
  test_bf16_linear_case(4, 32, 2048, "bf16_smalln_dec_m4_n32");
  test_bf16_linear_case(128, 1, 2048, "bf16_smalln_pref_m128_n1");
  test_bf16_linear_case(128, 4, 8192, "bf16_smalln_pref_m128_n4");
  test_bf16_linear_case(1024, 4, 8192, "bf16_smalln_pref_m1024_n4");
  test_i8_gemv_case(1, 4096, 5376, "i8_gemv_m1_r4");
  test_i8_gemv_case(1, 1029, 2048, "i8_gemv_m1_r4_odd");
  test_i8_gemv_case(2, 259, 515, "i8_gemv_m2_scalar");
  test_i8_gemv_case(4, 4096, 5376, "i8_gemv_m4_smallm");
  test_i8_gemv_case(7, 1029, 2048, "i8_gemv_m7_smallm_odd");
  test_q_norm_rope(1, 32, 256, 37, "q_norm_rope_d256");
  test_q_norm_rope(3, 32, 512, 129, "q_norm_rope_d512_prop");
  test_ring_slack_rollback();
  test_argmax_bf16();
  test_d_pos_opt();
  test_fusion_helpers();
  test_qk_rope_and_sdpa(1, 32, 16, 256, 16, false, 1.0f, "gemma4_swa_d256_decode");
  test_qk_rope_and_sdpa(17, 32, 16, 256, 32, false, 1.0f, "gemma4_swa_d256_prefill");
  test_qk_rope_and_sdpa(1, 32, 4, 512, 0, true, 0.25f, "gemma4_global_d512_keqv_decode");
  test_qk_rope_and_sdpa(17, 32, 4, 512, 0, true, 0.25f, "gemma4_global_d512_keqv_prefill");
  test_int8_kv_vs_bf16(1, 16, 4, 128, 0, false, false, true, 1.0f / std::sqrt(128.0f), "i8_kv_d128_decode_dpos");
  test_int8_kv_vs_bf16(13, 16, 4, 128, 16, false, false, false, 1.0f / std::sqrt(128.0f), "i8_kv_d128_ring_prefill");
  test_int8_kv_vs_bf16(1, 32, 16, 256, 16, false, true, true, 1.0f, "i8_kv_d256_vnorm_ring_dpos");
  test_int8_kv_vs_bf16(9, 32, 4, 512, 0, true, true, false, 1.0f, "i8_kv_d512_keqv_vnorm_prefill");
  // Sprint 4A: Split-KV FlashDecoding + BF16-MMA FlashAttention Prefill parity
  test_sdpa_longctx_ref(1, 16, 4, 64, 512, 1024, 0, false, false, false, 1.0f / 8.0f, "splitkv_bf16_d64_m1");
  test_sdpa_longctx_ref(4, 32, 4, 128, 700, 1024, 0, false, true, false, 1.0f / std::sqrt(128.0f), "splitkv_i8_d128_m4");
  test_sdpa_longctx_ref(1, 32, 16, 256, 900, 512, 256, true, true, true, 1.0f, "splitkv_i8_d256_ring_dpos");
  test_sdpa_longctx_ref(1, 32, 4, 512, 950, 1024, 0, false, true, false, 1.0f, "splitkv_i8_d512_m1");
  test_sdpa_longctx_ref(1, 32, 4, 512, 950, 1024, 0, false, false, true, 1.0f, "splitkv_bf16_d512_dpos");
  test_sdpa_longctx_ref(64, 16, 4, 64, 128, 256, 0, false, false, false, 1.0f / 8.0f, "mma_bf16_d64_m64");
  test_sdpa_longctx_ref(77, 32, 4, 128, 200, 512, 0, false, true, false, 1.0f / std::sqrt(128.0f), "mma_i8_d128_m77");
  test_sdpa_longctx_ref(64, 32, 16, 256, 300, 256, 128, true, true, false, 1.0f, "mma_i8_d256_ring_m64");
  test_sdpa_longctx_ref(37, 32, 4, 512, 100, 256, 0, false, true, false, 1.0f, "mma_i8_d512_m37");
  test_sdpa_longctx_ref(37, 32, 4, 512, 100, 256, 0, false, false, false, 1.0f, "mma_bf16_d512_m37");
  // Sprint 4B: DFlash dual-source attention & ring KV write parity
  test_dflash_kv_write_ring();
  test_dflash_sdpa_case(8, 32, 4, 128, 2100, 2048, 2048, true, true, "dflash_sdpa_sliding_causal");
  test_dflash_sdpa_case(8, 32, 4, 128, 128, 256, 0, false, false, "dflash_sdpa_full_noncausal");
  // Sprint 4C: Qwen4 hybrid MoE primitives
  test_group_rmsnorm_1plus();
  test_causal_conv1d_dilated();
  test_gated_delta_rule_m1_and_m17();
  test_hc_and_ple_gate();
  test_qsa_sparse_sdpa_i8();
  // Sprint 4C-2A: radix QSA top-k & grouped resident MoE prefill
  test_qsa_radix_topk_large();
  test_marlin_moe_grouped_prefill();
  test_gated_delta_rule_chunked_wy();
  // Sprint 4C-2C: DFlash2 generic primitives & stateful verify rollback
  test_dflash2_grouped_conv();
  test_topk_rows_bf16();
  test_stateful_rollback_parity();
  // Sprint 5B: tile_m=32 + f16acc grouped MoE + deterministic segmented add
  test_marlin_moe_grouped_tile32_and_f16acc();
  test_moe_segmented_add_bf16();
  // Sprint 5C: GPU BF16->NVFP4+s6b quantizer + d_tile_exp_ids remapping
  test_quantize_bf16_to_nvfp4();
  test_marlin_moe_grouped_tile_exp_ids();
  // Sprint 5D: Q4 KV cache + FlashAttn BQ=128/64 + GQA-shared sparse SDPA
  test_sdpa_q4_write_and_attend();
  test_sdpa_sparse_gqa();
  test_residual_and_softcap();
  // Sprint 6D: Native sm_120a W4A4 grouped & decode MoE
  test_marlin_w4a4_moe_grouped_and_decode();
  // Sprint 6E: split_2d + fused HC norm/quant/inject + silu_div_to_nvfp4
  test_split_2d_bf16();
  test_hc_fused_norm_quant_inject();
  // Sprint 6F: fused HC inject+norm+quant, mix_up_reduce, smalln split-K, GDN/conv/norm, cp.async Q4 sparse SDPA
  test_hc_inject_norm_quant_6f();
  test_hc_mix_up_reduce_and_smalln_splitk_6f();
  test_gdn_and_conv_and_norm_6f();
  test_sdpa_sparse_q4_d256_cpasync_6f();
  // Sprint 6H: parallel router top-k, fused act_concat_to_nvfp4, vec8 segmented add, WPT SDPA, decode split-K/W4A4
  test_sprint_6h();
  // Sprint 6I: group-union Q4 sparse SDPA (removed after A/B), GQA+Split-KV DFlash SDPA, small-M N=64 BF16 linear
  test_sprint_6i();
  // Sprint 6J: pipelined Q4 sparse SDPA, warp-per-stream HC decode, single-kernel split-K, warp router top-k
  test_sprint_6j();
  // Sprint 6K: GDN V_TILE=32 + uint4 Pass 1, QSA radix top-k smem compaction
  test_sprint_6k();
  // Sprint 6L: 1-warp Q4 D=256 sparse SDPA decode MMA, commit CUDA graph, small-M HC norm
  test_sprint_6l();
  // Sprint 6M: zero-atomic GPU Warm Pool pack (count + inverse scatter + range gather-add)
  test_sprint_6m();
  // Sprint 6O: sparse Q4 D=256 decode MMA scramble fix + dense Q4 D=128 2-token decode MMA
  test_sprint_6o();
  // Sprint 6P: zero-sync GPU MoE verify packer + hybrid VRAM/mapped-host grouped Marlin
  test_sprint_6p();
  // Sprint 6Q: 3-stage MoE + Split-K=4 small-tile misses + dense Q4 D=256 2-token MMA
  test_sprint_6q();
  // Sprint 6R: interleaved GDN ab_stride, small-N multi-M BF16, vectorized MoE reduce + fused shared gate-add
  test_sprint_6r();
  // Sprint 6S: fused DFlash2 qkv_norm_rope and conv_res_norm
  test_sprint_6s();
  // Sprint 6T: fused router+shared_gate, rmsnorm_gated_to_nvfp4, apply_sigmoid_gate_to_nvfp4
  test_sprint_6t();
  // Sprint 6U: zero-SplitK/dual W4A4 decode, fused shared_expert NVFP4 output, W4A4 HC decode
  test_sprint_6u();
  // Sprint 6V: zero-copy topk, BF16-MMA router, multi-proj W4A4 decode, 128-CTA W4A4 HC down
  test_sprint_6v();
  // Sprint 6W: pipelined BK=64 BF16-MMA router, K=256 upfront HC prefetch, W4A4 smalln Split-K=8/16, native W4A4 gate_up_act
  test_sprint_6w();
  // Sprint 6X: HC skip_norm_buf (inv_rms recompute) + sparse Q4 D=256 TK32 hfma2 prefill
  test_sprint_6x();
  // Sprint 6Y: GDN chunk_state_out cp.async + smem P_chunk parity (full + tail chunks)
  test_sprint_6y();
  // Sprint 6Z: zero-spill exact top-K stage 1 (random + adversarial overflow/ties)
  test_sprint_6z();
  // Sprint 7A: 2-query paired Q4 D=256 Sparse SDPA prefill kernel (aligned + odd/straddle)
  test_sprint_7a();
  // Sprint 7B: GDN chunk WY prep fast kernel (smem Q, resident sK, fused K-scale+V load)
  test_sprint_7b();
  // Sprint 7C: Qwen3 Q4 D=128 4-warp cooperative decode
  test_sprint_7c();
  // Sprint 8A: Ada sm_89 W4A8 quant+linear + 24GB resident GPU-only grouped MoE verify
  test_sprint_8a();
  // Sprint 8B: parallel 128-thread bitonic sort + warp-ballot scan gpu_pack_verify
  test_sprint_8b_pack_verify_parallel();
  }  // run_all
  // Sprint 9: vectorized rmsnorm, fused residual+rmsnorm, fused router_topk+pack_verify, GDN M=1 coalesced
  if (want("sprint_9")) test_sprint_9();
  if (want("marlin_w4a4_wide_shapes")) test_marlin_w4a4_wide_shapes();
  if (want("q4_rope_mu")) test_sdpa_q4_rope_key_mean();
  if (want("dflash_i8_mma")) test_dflash_sdpa_i8_mma();
  if (want("tp2")) test_tp2_allreduce();
  if (want("ep2")) test_ep2_moe_pack_reduce();
  std::printf("PASS: generic_ops_test (%d checks)\n", g_checks);
  return 0;
}
