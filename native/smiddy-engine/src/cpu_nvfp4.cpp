#include "smiddy/cpu_nvfp4.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

#ifdef _MSC_VER
#define SMIDDY_RESTRICT __restrict
#else
#define SMIDDY_RESTRICT __restrict__
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#define SMIDDY_CPU_AVX2 1
#define SMIDDY_AVX2_TARGET __attribute__((target("avx2,fma")))
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define SMIDDY_CPU_AVX2 1
#define SMIDDY_AVX2_TARGET
#else
#define SMIDDY_CPU_AVX2 0
#define SMIDDY_AVX2_TARGET
#endif

namespace smiddy::cpu {
namespace {

// 2 * FP4 E2M1 values (exact integers, scaled by 0.5f at end of row).
alignas(16) constexpr int8_t kFp4X2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

struct Fp8E4M3Lut {
  float v[256];
  Fp8E4M3Lut() {
    for (int i = 0; i < 256; ++i) {
      int sign = (i >> 7) & 1;
      int exp = (i >> 3) & 0xF;
      int mant = i & 0x7;
      float val = 0.0f;
      if (exp == 0xF && mant == 0x7) {
        val = 0.0f;  // NaN in E4M3FN
      } else if (exp == 0) {
        val = std::ldexp(static_cast<float>(mant) * 0.125f, -6);
      } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
      }
      v[i] = sign ? -val : val;
    }
  }
};

const Fp8E4M3Lut& fp8_lut() {
  static const Fp8E4M3Lut lut;
  return lut;
}

inline float fp32_from_bf16_bits(uint16_t u) {
  uint32_t bits = static_cast<uint32_t>(u) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline uint16_t bf16_bits_from_fp32_rn(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, 4);
  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);  // quiet NaN
  }
  uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

inline float silu_f32(float x) {
  return x / (1.0f + std::exp(-x));
}

inline float gelu_tanh_f32(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

inline float act_f32(float g, float u, bool use_geglu) {
  return (use_geglu ? gelu_tanh_f32(g) : silu_f32(g)) * u;
}

#if SMIDDY_CPU_AVX2
static bool cpu_has_avx2_fma() {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool has =
      (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("fma") != 0);
  return has;
#else
  return true;
#endif
}

SMIDDY_AVX2_TARGET static inline float hsum_m256(__m256 v) {
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

// Computes raw dot(x_f32[0..K), row_w[0..K)) * w_pts for a single NVFP4 row.
// Requires K % 16 == 0.
SMIDDY_AVX2_TARGET static float nvfp4_dot_row_avx2(
    const float* SMIDDY_RESTRICT x,
    const uint8_t* SMIDDY_RESTRICT b_row,
    const uint8_t* SMIDDY_RESTRICT s_row,
    const float* SMIDDY_RESTRICT lut,
    float half_w_pts,
    int K) {
  const __m128i v_lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4X2));
  const __m128i v_mask = _mm_set1_epi8(0x0F);
  __m256 acc = _mm256_setzero_ps();
  const int n_blk = K >> 4;
  for (int blk = 0; blk < n_blk; ++blk) {
    float sc = lut[s_row[blk]];
    if (sc == 0.0f) continue;
    __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b_row + (blk << 3)));
    __m128i lo = _mm_and_si128(raw, v_mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask);
    __m128i nibs = _mm_unpacklo_epi8(lo, hi);  // [k0..k15] interleaved even/odd
    __m128i q8 = _mm_shuffle_epi8(v_lut, nibs);

    const float* xp = x + (blk << 4);
    __m256 x0 = _mm256_loadu_ps(xp);
    __m256 x1 = _mm256_loadu_ps(xp + 8);
    __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
    __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q8, 8)));

    __m256 p = _mm256_fmadd_ps(x0, w0, _mm256_mul_ps(x1, w1));
    acc = _mm256_fmadd_ps(p, _mm256_set1_ps(sc), acc);
  }
  return hsum_m256(acc) * half_w_pts;
}

// Paired 2-row dot for fused gate+up (reads x_f32 once per 16-block).
SMIDDY_AVX2_TARGET static void nvfp4_dot_pair_avx2(
    const float* SMIDDY_RESTRICT x,
    const uint8_t* SMIDDY_RESTRICT b0,
    const uint8_t* SMIDDY_RESTRICT s0,
    float half_pts0,
    const uint8_t* SMIDDY_RESTRICT b1,
    const uint8_t* SMIDDY_RESTRICT s1,
    float half_pts1,
    const float* SMIDDY_RESTRICT lut,
    int K,
    float* out0,
    float* out1) {
  const __m128i v_lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4X2));
  const __m128i v_mask = _mm_set1_epi8(0x0F);
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  const int n_blk = K >> 4;
  for (int blk = 0; blk < n_blk; ++blk) {
    const float* xp = x + (blk << 4);
    __m256 x0 = _mm256_loadu_ps(xp);
    __m256 x1 = _mm256_loadu_ps(xp + 8);

    float sc0 = lut[s0[blk]];
    if (sc0 != 0.0f) {
      __m128i raw0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b0 + (blk << 3)));
      __m128i lo0 = _mm_and_si128(raw0, v_mask);
      __m128i hi0 = _mm_and_si128(_mm_srli_epi16(raw0, 4), v_mask);
      __m128i q0 = _mm_shuffle_epi8(v_lut, _mm_unpacklo_epi8(lo0, hi0));
      __m256 w00 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
      __m256 w01 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
      __m256 p0 = _mm256_fmadd_ps(x0, w00, _mm256_mul_ps(x1, w01));
      acc0 = _mm256_fmadd_ps(p0, _mm256_set1_ps(sc0), acc0);
    }

    float sc1 = lut[s1[blk]];
    if (sc1 != 0.0f) {
      __m128i raw1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b1 + (blk << 3)));
      __m128i lo1 = _mm_and_si128(raw1, v_mask);
      __m128i hi1 = _mm_and_si128(_mm_srli_epi16(raw1, 4), v_mask);
      __m128i q1 = _mm_shuffle_epi8(v_lut, _mm_unpacklo_epi8(lo1, hi1));
      __m256 w10 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
      __m256 w11 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
      __m256 p1 = _mm256_fmadd_ps(x0, w10, _mm256_mul_ps(x1, w11));
      acc1 = _mm256_fmadd_ps(p1, _mm256_set1_ps(sc1), acc1);
    }
  }
  *out0 = hsum_m256(acc0) * half_pts0;
  *out1 = hsum_m256(acc1) * half_pts1;
}
#endif

inline float nvfp4_dot_row_scalar(
    const float* SMIDDY_RESTRICT x,
    const uint8_t* SMIDDY_RESTRICT b_row,
    const uint8_t* SMIDDY_RESTRICT s_row,
    const float* SMIDDY_RESTRICT lut,
    float half_w_pts,
    int K) {
  float acc = 0.0f;
  int n_blk = K >> 4;
  for (int blk = 0; blk < n_blk; ++blk) {
    float sc = lut[s_row[blk]];
    if (sc == 0.0f) continue;
    const uint8_t* bp = b_row + (blk << 3);
    const float* xp = x + (blk << 4);
    float p = 0.0f;
    for (int i = 0; i < 8; ++i) {
      uint8_t byte = bp[i];
      p += xp[2 * i] * static_cast<float>(kFp4X2[byte & 0x0F]);
      p += xp[2 * i + 1] * static_cast<float>(kFp4X2[(byte >> 4) & 0x0F]);
    }
    acc += p * sc;
  }
  int tail_start = n_blk << 4;
  for (int k = tail_start; k < K; ++k) {
    float sc = lut[s_row[k >> 4]];
    uint8_t byte = b_row[k >> 1];
    int nib = (k & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
    acc += x[k] * static_cast<float>(kFp4X2[nib]) * sc;
  }
  return acc * half_w_pts;
}

inline void nvfp4_dot_row_batch_scalar(
    const float* SMIDDY_RESTRICT x,
    int M,
    const uint8_t* SMIDDY_RESTRICT b_row,
    const uint8_t* SMIDDY_RESTRICT s_row,
    const float* SMIDDY_RESTRICT lut,
    float half_w_pts,
    int K,
    float* out_m) {
  for (int m = 0; m < M; ++m) {
    out_m[m] = nvfp4_dot_row_scalar(x + static_cast<size_t>(m) * K, b_row, s_row, lut, half_w_pts, K);
  }
}

#if SMIDDY_CPU_AVX2
SMIDDY_AVX2_TARGET static void nvfp4_dot_row_batch_avx2(
    const float* SMIDDY_RESTRICT x,
    int M,
    const uint8_t* SMIDDY_RESTRICT b_row,
    const uint8_t* SMIDDY_RESTRICT s_row,
    const float* SMIDDY_RESTRICT lut,
    float half_w_pts,
    int K,
    float* out_m) {
  const __m128i v_lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4X2));
  const __m128i v_mask = _mm_set1_epi8(0x0F);
  __m256 acc[9];
  for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();
  const int n_blk = K >> 4;
  for (int blk = 0; blk < n_blk; ++blk) {
    float sc = lut[s_row[blk]];
    if (sc == 0.0f) continue;
    __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b_row + (blk << 3)));
    __m128i lo = _mm_and_si128(raw, v_mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask);
    __m128i q8 = _mm_shuffle_epi8(v_lut, _mm_unpacklo_epi8(lo, hi));
    __m256 v_sc = _mm256_set1_ps(sc);
    __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8)), v_sc);
    __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q8, 8))), v_sc);
    const int k0 = blk << 4;
    for (int m = 0; m < M; ++m) {
      const float* xp = x + static_cast<size_t>(m) * K + k0;
      acc[m] = _mm256_fmadd_ps(_mm256_loadu_ps(xp), w0, acc[m]);
      acc[m] = _mm256_fmadd_ps(_mm256_loadu_ps(xp + 8), w1, acc[m]);
    }
  }
  for (int m = 0; m < M; ++m) {
    out_m[m] = hsum_m256(acc[m]) * half_w_pts;
  }
}

SMIDDY_AVX2_TARGET static void nvfp4_dot_pair_batch_avx2(
    const float* SMIDDY_RESTRICT x,
    int M,
    const uint8_t* SMIDDY_RESTRICT b0,
    const uint8_t* SMIDDY_RESTRICT s0,
    float half_pts0,
    const uint8_t* SMIDDY_RESTRICT b1,
    const uint8_t* SMIDDY_RESTRICT s1,
    float half_pts1,
    const float* SMIDDY_RESTRICT lut,
    int K,
    float* out0,
    float* out1) {
  const __m128i v_lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4X2));
  const __m128i v_mask = _mm_set1_epi8(0x0F);
  __m256 acc0[9];
  __m256 acc1[9];
  for (int m = 0; m < M; ++m) {
    acc0[m] = _mm256_setzero_ps();
    acc1[m] = _mm256_setzero_ps();
  }
  const int n_blk = K >> 4;
  for (int blk = 0; blk < n_blk; ++blk) {
    const int k0 = blk << 4;
    float sc0 = lut[s0[blk]];
    if (sc0 != 0.0f) {
      __m128i raw0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b0 + (blk << 3)));
      __m128i q0 = _mm_shuffle_epi8(v_lut, _mm_unpacklo_epi8(_mm_and_si128(raw0, v_mask), _mm_and_si128(_mm_srli_epi16(raw0, 4), v_mask)));
      __m256 v_sc0 = _mm256_set1_ps(sc0);
      __m256 w00 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), v_sc0);
      __m256 w01 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), v_sc0);
      for (int m = 0; m < M; ++m) {
        const float* xp = x + static_cast<size_t>(m) * K + k0;
        acc0[m] = _mm256_fmadd_ps(_mm256_loadu_ps(xp), w00, acc0[m]);
        acc0[m] = _mm256_fmadd_ps(_mm256_loadu_ps(xp + 8), w01, acc0[m]);
      }
    }
    float sc1 = lut[s1[blk]];
    if (sc1 != 0.0f) {
      __m128i raw1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b1 + (blk << 3)));
      __m128i q1 = _mm_shuffle_epi8(v_lut, _mm_unpacklo_epi8(_mm_and_si128(raw1, v_mask), _mm_and_si128(_mm_srli_epi16(raw1, 4), v_mask)));
      __m256 v_sc1 = _mm256_set1_ps(sc1);
      __m256 w10 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), v_sc1);
      __m256 w11 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), v_sc1);
      for (int m = 0; m < M; ++m) {
        const float* xp = x + static_cast<size_t>(m) * K + k0;
        acc1[m] = _mm256_fmadd_ps(_mm256_loadu_ps(xp), w10, acc1[m]);
        acc1[m] = _mm256_fmadd_ps(_mm256_loadu_ps(xp + 8), w11, acc1[m]);
      }
    }
  }
  for (int m = 0; m < M; ++m) {
    out0[m] = hsum_m256(acc0[m]) * half_pts0;
    out1[m] = hsum_m256(acc1[m]) * half_pts1;
  }
}
#endif

inline void nvfp4_dot_row_batch(
    const float* SMIDDY_RESTRICT x,
    int M,
    const uint8_t* SMIDDY_RESTRICT b_row,
    const uint8_t* SMIDDY_RESTRICT s_row,
    const float* SMIDDY_RESTRICT lut,
    float half_w_pts,
    int K,
    float* out_m) {
#if SMIDDY_CPU_AVX2
  if (cpu_has_avx2_fma() && (K & 15) == 0 && M <= 9) {
    nvfp4_dot_row_batch_avx2(x, M, b_row, s_row, lut, half_w_pts, K, out_m);
    return;
  }
#endif
  nvfp4_dot_row_batch_scalar(x, M, b_row, s_row, lut, half_w_pts, K, out_m);
}

inline void nvfp4_dot_pair_batch(
    const float* SMIDDY_RESTRICT x,
    int M,
    const uint8_t* SMIDDY_RESTRICT b0,
    const uint8_t* SMIDDY_RESTRICT s0,
    float half_pts0,
    const uint8_t* SMIDDY_RESTRICT b1,
    const uint8_t* SMIDDY_RESTRICT s1,
    float half_pts1,
    const float* SMIDDY_RESTRICT lut,
    int K,
    float* out0,
    float* out1) {
#if SMIDDY_CPU_AVX2
  if (cpu_has_avx2_fma() && (K & 15) == 0 && M <= 9) {
    nvfp4_dot_pair_batch_avx2(x, M, b0, s0, half_pts0, b1, s1, half_pts1, lut, K, out0, out1);
    return;
  }
#endif
  for (int m = 0; m < M; ++m) {
    out0[m] = nvfp4_dot_row_scalar(x + static_cast<size_t>(m) * K, b0, s0, lut, half_pts0, K);
    out1[m] = nvfp4_dot_row_scalar(x + static_cast<size_t>(m) * K, b1, s1, lut, half_pts1, K);
  }
}

inline float nvfp4_dot_row(
    const float* SMIDDY_RESTRICT x,
    const uint8_t* SMIDDY_RESTRICT b_row,
    const uint8_t* SMIDDY_RESTRICT s_row,
    const float* SMIDDY_RESTRICT lut,
    float half_w_pts,
    int K) {
#if SMIDDY_CPU_AVX2
  if (cpu_has_avx2_fma() && (K & 15) == 0) {
    return nvfp4_dot_row_avx2(x, b_row, s_row, lut, half_w_pts, K);
  }
#endif
  return nvfp4_dot_row_scalar(x, b_row, s_row, lut, half_w_pts, K);
}

inline void nvfp4_dot_pair(
    const float* SMIDDY_RESTRICT x,
    const uint8_t* SMIDDY_RESTRICT b0,
    const uint8_t* SMIDDY_RESTRICT s0,
    float half_pts0,
    const uint8_t* SMIDDY_RESTRICT b1,
    const uint8_t* SMIDDY_RESTRICT s1,
    float half_pts1,
    const float* SMIDDY_RESTRICT lut,
    int K,
    float* out0,
    float* out1) {
#if SMIDDY_CPU_AVX2
  if (cpu_has_avx2_fma() && (K & 15) == 0) {
    nvfp4_dot_pair_avx2(x, b0, s0, half_pts0, b1, s1, half_pts1, lut, K, out0, out1);
    return;
  }
#endif
  *out0 = nvfp4_dot_row_scalar(x, b0, s0, lut, half_pts0, K);
  *out1 = nvfp4_dot_row_scalar(x, b1, s1, lut, half_pts1, K);
}

}  // namespace

int default_cpu_threads() {
  if (const char* env = std::getenv("SMIDDY_CPU_THREADS")) {
    int v = std::atoi(env);
    if (v >= 1 && v <= 256) return v;
  }
  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) return 1;
  int n = static_cast<int>(hc);
  return (n <= 24) ? n : std::min<int>(32, (n * 2) / 3);
}

CpuThreadPool::CpuThreadPool(int n_threads) {
  if (n_threads <= 0) n_threads = default_cpu_threads();
  n_threads_ = std::max(1, n_threads);
  workers_.reserve(static_cast<size_t>(n_threads_ - 1));
  for (int i = 1; i < n_threads_; ++i) {
    workers_.emplace_back(&CpuThreadPool::worker_loop, this, i);
  }
}

CpuThreadPool::~CpuThreadPool() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_.store(true, std::memory_order_release);
    gen_.fetch_add(1, std::memory_order_release);
  }
  cv_work_.notify_all();
  for (auto& w : workers_) {
    if (w.joinable()) w.join();
  }
}

void CpuThreadPool::worker_loop(int tid) {
  uint64_t seen_gen = 0;
  for (;;) {
    // Brief spin-wait (~80 us) so consecutive layer dispatches avoid futex wake latency.
    auto spin_until = std::chrono::steady_clock::now() + std::chrono::microseconds(80);
    uint64_t cur = gen_.load(std::memory_order_acquire);
    while (cur == seen_gen) {
      if (stop_.load(std::memory_order_acquire)) return;
#if defined(__x86_64__) || defined(_M_X64)
      _mm_pause();
#endif
      cur = gen_.load(std::memory_order_acquire);
      if (cur == seen_gen && std::chrono::steady_clock::now() >= spin_until) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_work_.wait(lk, [&] {
          return gen_.load(std::memory_order_acquire) != seen_gen ||
                 stop_.load(std::memory_order_acquire);
        });
        cur = gen_.load(std::memory_order_acquire);
        break;
      }
    }
    if (stop_.load(std::memory_order_acquire)) return;
    seen_gen = cur;

    const int n_items = cur_n_items_;
    const int grain = cur_grain_;
    const auto* fn = cur_fn_;
    const int n_chunks = (n_items + grain - 1) / grain;
    const int begin_item = tid * ((n_chunks + n_threads_ - 1) / n_threads_) * grain;
    const int end_item = std::min(n_items, (tid + 1) * ((n_chunks + n_threads_ - 1) / n_threads_) * grain);
    if (begin_item < end_item && fn != nullptr) {
      (*fn)(begin_item, end_item);
    }
    if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_done_.notify_one();
    }
  }
}

void CpuThreadPool::parallel_for(int n_items, int grain, const std::function<void(int, int)>& fn) {
  if (n_items <= 0) return;
  grain = std::max(1, grain);
  if (n_threads_ <= 1 || n_items <= grain) {
    fn(0, n_items);
    return;
  }
  const int n_chunks = (n_items + grain - 1) / grain;
  const int per_thread = ((n_chunks + n_threads_ - 1) / n_threads_) * grain;
  {
    std::lock_guard<std::mutex> lk(mu_);
    cur_n_items_ = n_items;
    cur_grain_ = grain;
    cur_fn_ = &fn;
    remaining_.store(n_threads_ - 1, std::memory_order_release);
    gen_.fetch_add(1, std::memory_order_release);
  }
  cv_work_.notify_all();

  const int my_end = std::min(n_items, per_thread);
  if (0 < my_end) fn(0, my_end);

  // Brief spin before sleeping for workers.
  int spin = 0;
  while (remaining_.load(std::memory_order_acquire) != 0) {
    if (++spin < 4096) {
#if defined(__x86_64__) || defined(_M_X64)
      _mm_pause();
#endif
    } else {
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
      break;
    }
  }
}

void bf16_to_f32(const uint16_t* src, float* dst, int n) {
  for (int i = 0; i < n; ++i) dst[i] = fp32_from_bf16_bits(src[i]);
}

void f32_to_bf16(const float* src, uint16_t* dst, int n) {
  for (int i = 0; i < n; ++i) dst[i] = bf16_bits_from_fp32_rn(src[i]);
}

void nvfp4_gemv_f32(
    CpuThreadPool& pool,
    const float* x_f32,
    const uint8_t* b_raw,
    const uint8_t* s_raw,
    float w_pts,
    float* y_f32,
    int N,
    int K) {
  const float* lut = fp8_lut().v;
  const size_t b_stride = static_cast<size_t>(K >> 1);
  const size_t s_stride = static_cast<size_t>((K + 15) >> 4);
  const float half_pts = 0.5f * w_pts;
  const int grain = std::max(1, N / (pool.num_threads() * 4));
  pool.parallel_for(N, grain, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      y_f32[r] = nvfp4_dot_row(x_f32, b_raw + r * b_stride, s_raw + r * s_stride, lut, half_pts, K);
    }
  });
}

void nvfp4_gemv_batch_f32(
    CpuThreadPool& pool,
    const float* x_f32,
    int M,
    const uint8_t* b_raw,
    const uint8_t* s_raw,
    float w_pts,
    float* y_f32,
    int N,
    int K) {
  if (M <= 1) {
    if (M == 1) nvfp4_gemv_f32(pool, x_f32, b_raw, s_raw, w_pts, y_f32, N, K);
    return;
  }
  const float* lut = fp8_lut().v;
  const size_t b_stride = static_cast<size_t>(K >> 1);
  const size_t s_stride = static_cast<size_t>((K + 15) >> 4);
  const float half_pts = 0.5f * w_pts;
  const int grain = std::max(1, N / (pool.num_threads() * 4));
  pool.parallel_for(N, grain, [&](int r0, int r1) {
    float tmp[9];
    for (int r = r0; r < r1; ++r) {
      nvfp4_dot_row_batch(x_f32, M, b_raw + r * b_stride, s_raw + r * s_stride, lut, half_pts, K, tmp);
      for (int m = 0; m < M; ++m) {
        y_f32[static_cast<size_t>(m) * N + r] = tmp[m];
      }
    }
  });
}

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
    bool use_geglu) {
  if (M <= 1) {
    if (M == 1) {
      nvfp4_dense_mlp_f32(pool, x_f32, gate_b, gate_s, gate_pts, up_b, up_s, up_pts,
                          down_b, down_s, down_pts, mid_f32, y_f32, H, FFN, use_geglu);
    }
    return;
  }
  const float* lut = fp8_lut().v;
  const size_t h_b_stride = static_cast<size_t>(H >> 1);
  const size_t h_s_stride = static_cast<size_t>((H + 15) >> 4);
  const size_t f_b_stride = static_cast<size_t>(FFN >> 1);
  const size_t f_s_stride = static_cast<size_t>((FFN + 15) >> 4);
  const float g_half = 0.5f * gate_pts;
  const float u_half = 0.5f * up_pts;
  const float d_half = 0.5f * down_pts;

  const int g_grain = std::max(1, FFN / (pool.num_threads() * 4));
  pool.parallel_for(FFN, g_grain, [&](int r0, int r1) {
    float g[9], u[9];
    for (int r = r0; r < r1; ++r) {
      nvfp4_dot_pair_batch(
          x_f32, M,
          gate_b + r * h_b_stride, gate_s + r * h_s_stride, g_half,
          up_b + r * h_b_stride, up_s + r * h_s_stride, u_half,
          lut, H, g, u);
      for (int m = 0; m < M; ++m) {
        mid_f32[static_cast<size_t>(m) * FFN + r] = act_f32(g[m], u[m], use_geglu);
      }
    }
  });

  const int d_grain = std::max(1, H / (pool.num_threads() * 4));
  pool.parallel_for(H, d_grain, [&](int r0, int r1) {
    float tmp[9];
    for (int r = r0; r < r1; ++r) {
      nvfp4_dot_row_batch(mid_f32, M, down_b + r * f_b_stride, down_s + r * f_s_stride, lut, d_half, FFN, tmp);
      for (int m = 0; m < M; ++m) {
        y_f32[static_cast<size_t>(m) * H + r] = tmp[m];
      }
    }
  });
}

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
    bool use_geglu) {
  const float* lut = fp8_lut().v;
  const size_t h_b_stride = static_cast<size_t>(H >> 1);
  const size_t h_s_stride = static_cast<size_t>((H + 15) >> 4);
  const size_t f_b_stride = static_cast<size_t>(FFN >> 1);
  const size_t f_s_stride = static_cast<size_t>((FFN + 15) >> 4);
  const float g_half = 0.5f * gate_pts;
  const float u_half = 0.5f * up_pts;
  const float d_half = 0.5f * down_pts;

  const int g_grain = std::max(1, FFN / (pool.num_threads() * 4));
  pool.parallel_for(FFN, g_grain, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      float g = 0.0f, u = 0.0f;
      nvfp4_dot_pair(
          x_f32,
          gate_b + r * h_b_stride, gate_s + r * h_s_stride, g_half,
          up_b + r * h_b_stride, up_s + r * h_s_stride, u_half,
          lut, H, &g, &u);
      mid_f32[r] = act_f32(g, u, use_geglu);
    }
  });

  const int d_grain = std::max(1, H / (pool.num_threads() * 4));
  pool.parallel_for(H, d_grain, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      y_f32[r] = nvfp4_dot_row(mid_f32, down_b + r * f_b_stride, down_s + r * f_s_stride, lut, d_half, FFN);
    }
  });
}

void nvfp4_moe_misses_f32(
    CpuThreadPool& pool,
    const float* x_f32,
    int num_misses,
    const MoeCpuExpertDesc* descs,
    float* mid_bufs,
    float* y_f32,
    int H,
    int moe_ffn,
    bool use_geglu) {
  if (num_misses <= 0) {
    std::memset(y_f32, 0, static_cast<size_t>(H) * sizeof(float));
    return;
  }
  const float* lut = fp8_lut().v;
  const size_t h_b_stride = static_cast<size_t>(H >> 1);
  const size_t h_s_stride = static_cast<size_t>((H + 15) >> 4);
  const size_t f_b_stride = static_cast<size_t>(moe_ffn >> 1);
  const size_t f_s_stride = static_cast<size_t>((moe_ffn + 15) >> 4);

  // Pass 1: compute all missed experts' fused gate+up+act in a single parallel_for!
  const int total_gu = num_misses * moe_ffn;
  const int g_grain = std::max(1, total_gu / (pool.num_threads() * 4));
  pool.parallel_for(total_gu, g_grain, [&](int idx0, int idx1) {
    for (int idx = idx0; idx < idx1; ++idx) {
      int m = idx / moe_ffn;
      int r = idx - m * moe_ffn;
      const auto& d = descs[m];
      float g = 0.0f, u = 0.0f;
      nvfp4_dot_pair(
          x_f32,
          d.gate_b + r * h_b_stride, d.gate_s + r * h_s_stride, 0.5f * d.gate_pts,
          d.up_b + r * h_b_stride, d.up_s + r * h_s_stride, 0.5f * d.up_pts,
          lut, H, &g, &u);
      mid_bufs[idx] = act_f32(g, u, use_geglu);
    }
  });

  // Pass 2: compute weighted sum of all missed experts' down_proj in a single parallel_for!
  const int d_grain = std::max(1, H / (pool.num_threads() * 4));
  pool.parallel_for(H, d_grain, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      float acc = 0.0f;
      for (int m = 0; m < num_misses; ++m) {
        const auto& d = descs[m];
        const float* mp = mid_bufs + static_cast<size_t>(m) * moe_ffn;
        float v = nvfp4_dot_row(
            mp, d.down_b + r * f_b_stride, d.down_s + r * f_s_stride, lut, 0.5f * d.down_pts, moe_ffn);
        acc += d.router_weight * v;
      }
      y_f32[r] = acc;
    }
  });
}

}  // namespace smiddy::cpu
