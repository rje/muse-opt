#!/usr/bin/env python3
"""Blackwell RTX 5090 (sm_120a) lm_head + qkv/o_proj W4A16 / W4A8 / CUTLASS lab.

Benchmarks cold-L2 (512 MB L2 flush) at M=16 and M=32 across:
  - lm_head  (N=201088, K=6656, 1x/step;  f5 baseline: 528 us @ M=16, 819 us @ M=32)
  - qkv      (N=8704,   K=6656, 52x/step; f5 baseline: 35.5 us avg)
  - o_proj   (N=6656,   K=4096, 52x/step; f5 baseline: 23.1 us avg)

Kernel families tested with real NVFP4 ue4m3 block-scaled weights & Gaussian BF16 acts:
  1. Pure uint4 HBM3p ceiling (weights + scales).
  2. W4A16 cp.async double-buffered warp-streaming CUDA kernels (cvt.rn.f16x2.e2m1x2,
     exact FP32 accumulation, fused warp-level K-reduction, zero _reduce_partials).
  3. W4A16 Tensor Core MMA (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32)
     with cp.async double-buffered activation/weight tiles.
  4. W4A8 sm_120a native mixed-precision:
       a) Exact-scale e4m3 x e4m3 Tensor Core (e2m1 * ue4m3 -> e4m3 on-the-fly,
          preserves NVFP4 per-16 ue4m3 scales)
       b) Native kind::mxf8f6f4 (e4m3 x e2m1, scale_vec::1X ue8m0) PTX probe & parity
          check against NVFP4 weights (measures exact accuracy gap from ue4m3->ue8m0).
  5. CUTLASS 4.x arch::Sm120 79a (NVFP4 x NVFP4) across lm_head, qkv, o_proj (120s timeout)
     + exact logit top-1 agreement & cos_sim when quantizing BF16 acts to NVFP4.

Always compiled with `-gencode arch=compute_120a,code=sm_120a` (never bare `-arch=sm_120a`).
Writes structured JSON to `--out`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import tempfile
import time
from typing import Any

import torch

HBM_PEAK_GBS = 1792.0

# (name, N, K, count_per_step, f5_us_m16, f5_us_m32)
SHAPES = [
    ("lm_head", 201088, 6656, 1, 528.4, 819.0),
    ("qkv", 8704, 6656, 52, 35.5, 35.5),
    ("o_proj", 6656, 4096, 52, 23.1, 23.1),
]

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <string>

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(2); \
    } \
} while(0)

// ---------------- Utilities ----------------
__global__ void flush_l2_kernel(int32_t* buf, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) buf[i] += 1;
}

__global__ void bw_stream_kernel(const uint4* __restrict__ ptr, size_t n_vec, float* __restrict__ sink) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = tid; i < n_vec; i += stride) {
        uint4 v = __ldcg(ptr + i);
        acc ^= (v.x ^ v.y ^ v.z ^ v.w);
    }
    if (acc == 0xDEADBEEFu && threadIdx.x == 0 && blockIdx.x == 0) sink[0] = (float)acc;
}

// Hardware e2m1x2 -> half2 via PTX (sm_120a / Blackwell)
__device__ __forceinline__ __half2 cvt_e2m1x2_to_half2(uint32_t byte_val) {
    uint32_t h2;
    asm volatile("{ .reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b; }\n"
                 : "=r"(h2) : "r"(byte_val));
    return *reinterpret_cast<const __half2*>(&h2);
}

// Decode ue4m3 (unsigned 4-exp 3-mantissa, bias 7, no inf/sign -> max 448.0) via LUT or __nv_fp8_e4m3
__device__ __forceinline__ float ue4m3_to_float(uint8_t u) {
    __nv_fp8_e4m3 f;
    f.__x = (u & 0x7Fu);
    return (float)f;
}

__device__ __forceinline__ void cp_async_16B(void* smem_dst, const void* gmem_src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template<int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// ---------------- Kernel 1: W4A16 warp-streaming (exact FP32 accum, zero _reduce_partials) ----------------
// Layout:
//   A_bf16: [M, K] row-major BF16
//   B_fp4:  [N, K/2] row-major packed e2m1 (low nibble = even k, high nibble = odd k)
//   B_sc:   [N, K/16] row-major uint8 ue4m3 scale (1 scale per 16 k elements)
//   C_out:  [M, N] row-major BF16
// One warp computes ROWS_PER_WARP output columns over full K using cp.async double-buffered A tile in smem.
// Each lane reads 16 bytes (32 e2m1 values = 2 ue4m3 blocks) per iteration via __ldcs.
template<int M_MAX, int WARPS, int ROWS_PER_WARP, int K_TILE, bool USE_CP_ASYNC_A>
__global__ void __launch_bounds__(WARPS * 32)
w4a16_stream_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ B_fp4,
    const uint8_t* __restrict__ B_sc,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K,
    float global_scale
) {
    static_assert(K_TILE % 1024 == 0, "K_TILE must be multiple of 32 lanes * 32 elems");
    // Double-buffered A tile: [2][M_MAX][K_TILE] as __nv_bfloat16
    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sA0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sA1 = sA0 + M_MAX * K_TILE;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_base = (blockIdx.x * WARPS + warp_id) * ROWS_PER_WARP;
    int rows_valid = max(0, min(ROWS_PER_WARP, N - row_base));

    float acc[ROWS_PER_WARP][M_MAX];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) acc[r][m] = 0.0f;
    }

    int k_bytes = K >> 1;      // K/2
    int k_scales = K >> 4;     // K/16
    int tile_vecs = (M_MAX * K_TILE) >> 3; // uint4s (8 bf16 each)

    auto load_tile = [&](int k0, __nv_bfloat16* dst) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int idx = threadIdx.x; idx < tile_vecs; idx += WARPS * 32) {
            int elem = idx << 3;
            int m = elem / K_TILE;
            int kk = elem - m * K_TILE;
            if (m < M && (k0 + kk) < K) {
                const uint4* src = reinterpret_cast<const uint4*>(A + (size_t)m * K + k0 + kk);
                if constexpr (USE_CP_ASYNC_A) {
                    cp_async_16B(d4 + idx, src);
                } else {
                    d4[idx] = __ldca(src);
                }
            } else {
                d4[idx] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    // Preload tile 0
    int stage = 0;
    load_tile(0, sA0);
    if constexpr (USE_CP_ASYNC_A) cp_async_commit();

    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        int next_k0 = k0 + K_TILE;
        __nv_bfloat16* sA_cur = (stage == 0) ? sA0 : sA1;
        __nv_bfloat16* sA_nxt = (stage == 0) ? sA1 : sA0;

        if (next_k0 < K) {
            load_tile(next_k0, sA_nxt);
            if constexpr (USE_CP_ASYNC_A) {
                cp_async_commit();
                cp_async_wait<1>();
            }
        } else if constexpr (USE_CP_ASYNC_A) {
            cp_async_wait<0>();
        }
        __syncthreads();

        int k_end = min(K, k0 + K_TILE);
        for (int kk = lane * 32; k0 + kk < k_end; kk += 32 * 32) {
            int g_k = k0 + kk;
            // Prefetch activations for this 32-elem K chunk once into registers? Keep in smem for low reg pressure.
            // Decode and accumulate for each row owned by this warp.
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if (r < rows_valid) {
                    int n_row = row_base + r;
                    uint4 wv = __ldcs(reinterpret_cast<const uint4*>(B_fp4 + (size_t)n_row * k_bytes + (g_k >> 1)));
                    const uint16_t sc2 = __ldcs(reinterpret_cast<const uint16_t*>(B_sc + (size_t)n_row * k_scales + (g_k >> 4)));
                    float s0 = ue4m3_to_float((uint8_t)(sc2 & 0xFFu));
                    float s1 = ue4m3_to_float((uint8_t)(sc2 >> 8));

                    // Unpack 32 weights to float once per warp row (reuse across all M!)
                    float wf[32];
                    uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        float sc = (wi < 2) ? s0 : s1;
                        uint32_t w = words[wi];
                        #pragma unroll
                        for (int bi = 0; bi < 4; ++bi) {
                            __half2 h2 = cvt_e2m1x2_to_half2((w >> (bi * 8)) & 0xFFu);
                            float2 f2 = __half22float2(h2);
                            wf[wi * 8 + bi * 2 + 0] = f2.x * sc;
                            wf[wi * 8 + bi * 2 + 1] = f2.y * sc;
                        }
                    }

                    #pragma unroll
                    for (int m = 0; m < M_MAX; ++m) {
                        if (m < M) {
                            const uint4* ap = reinterpret_cast<const uint4*>(sA_cur + m * K_TILE + kk);
                            uint4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
                            const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                            const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
                            const __nv_bfloat162* ab2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
                            const __nv_bfloat162* ab3 = reinterpret_cast<const __nv_bfloat162*>(&a3);
                            float sum = acc[r][m];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                float2 f0 = __bfloat1622float2(ab0[j]);
                                sum = fmaf(f0.x, wf[j*2 + 0], sum);
                                sum = fmaf(f0.y, wf[j*2 + 1], sum);
                                float2 f1 = __bfloat1622float2(ab1[j]);
                                sum = fmaf(f1.x, wf[8 + j*2 + 0], sum);
                                sum = fmaf(f1.y, wf[8 + j*2 + 1], sum);
                                float2 f2 = __bfloat1622float2(ab2[j]);
                                sum = fmaf(f2.x, wf[16 + j*2 + 0], sum);
                                sum = fmaf(f2.y, wf[16 + j*2 + 1], sum);
                                float2 f3 = __bfloat1622float2(ab3[j]);
                                sum = fmaf(f3.x, wf[24 + j*2 + 0], sum);
                                sum = fmaf(f3.y, wf[24 + j*2 + 1], sum);
                            }
                            acc[r][m] = sum;
                        }
                    }
                }
            }
        }
        stage ^= 1;
        __syncthreads();
    }

    // Warp reduction + direct epilogue store (no _reduce_partials launch!)
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        if (r < rows_valid) {
            int n_row = row_base + r;
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < M) {
                    float v = acc[r][m];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                    if (lane == 0) C_out[(size_t)m * N + n_row] = __float2bfloat16(v * global_scale);
                }
            }
        }
    }
}

// ---------------- Kernel 2: W4A16 BF16 Tensor Core MMA (m16n8k16) + register-only B stream ----------------
// Each warp owns 8 output columns (N_PER_WARP * 8). Uses exact BF16 activations (zero activation clipping).
// Tile over K in chunks of 64 (4 m16n8k16 MMAs) with cp.async double-buffered A in smem.
__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

template<int M_TILES, int WARPS, int N_TILES_PER_WARP, int K_TILE>
__global__ void __launch_bounds__(WARPS * 32)
w4a16_mma_bf16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ B_fp4,
    const uint8_t* __restrict__ B_sc,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K,
    float global_scale
) {
    static_assert(K_TILE % 64 == 0, "K_TILE must be multiple of 64");
    constexpr int M_MAX = M_TILES * 16;
    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sA0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sA1 = sA0 + M_MAX * K_TILE;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group = lane >> 2;  // 0..7
    int tid = lane & 3;     // 0..3
    int n_base = (blockIdx.x * WARPS + warp_id) * (N_TILES_PER_WARP * 8);

    float acc[N_TILES_PER_WARP][M_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES_PER_WARP; ++nt)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][mt][i] = 0.0f;

    int k_bytes = K >> 1;
    int k_scales = K >> 4;
    int tile_vecs = (M_MAX * K_TILE) >> 3;

    auto load_A = [&](int k0, __nv_bfloat16* dst) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int idx = threadIdx.x; idx < tile_vecs; idx += WARPS * 32) {
            int elem = idx << 3;
            int m = elem / K_TILE;
            int kk = elem - m * K_TILE;
            if (m < M && (k0 + kk) < K) {
                cp_async_16B(d4 + idx, A + (size_t)m * K + k0 + kk);
            } else {
                d4[idx] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    int stage = 0;
    load_A(0, sA0);
    cp_async_commit();

    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        int next_k0 = k0 + K_TILE;
        __nv_bfloat16* sA_cur = (stage == 0) ? sA0 : sA1;
        __nv_bfloat16* sA_nxt = (stage == 0) ? sA1 : sA0;
        if (next_k0 < K) {
            load_A(next_k0, sA_nxt);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int k_end = min(K, k0 + K_TILE);
        for (int kk = 0; k0 + kk < k_end; kk += 32) {
            int g_k = k0 + kk;
            // Load 2x m16n8k16 A fragments per M_TILE from smem
            uint32_t a0[M_TILES][2], a1[M_TILES][2], a2[M_TILES][2], a3[M_TILES][2];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int col = kk + ks * 16 + tid * 2;
                    int r0 = mt * 16 + group;
                    int r1 = r0 + 8;
                    a0[mt][ks] = *reinterpret_cast<const uint32_t*>(sA_cur + r0 * K_TILE + col);
                    a1[mt][ks] = *reinterpret_cast<const uint32_t*>(sA_cur + r1 * K_TILE + col);
                    a2[mt][ks] = *reinterpret_cast<const uint32_t*>(sA_cur + r0 * K_TILE + col + 8);
                    a3[mt][ks] = *reinterpret_cast<const uint32_t*>(sA_cur + r1 * K_TILE + col + 8);
                }
            }

            // Stream B directly from global memory (1 uint32 = 8 e2m1 -> 2 k-steps x 2 bf16x2!)
            // For m16n8k16 B operand (col-major K x N): thread (group, tid) needs n=group, k = tid*2 (+0,1) and tid*2+8 (+8,9).
            // So for ks=0 (k=0..15) and ks=1 (k=16..31), each lane needs 4 uint8 pairs = 4 bytes -> read 16 bytes for entire row?
            // Better: 1 coalesced 16-byte uint4 per n-row across tid=0..3 -> load all 32 elems (4 bytes per tid) from B_fp4 + 2 scales!
            #pragma unroll
            for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
                int n_col = n_base + nt * 8 + group;
                uint32_t b_w[4] = {0, 0, 0, 0};
                if (n_col < N) {
                    // For row n_col, read 32 e2m1 (16 bytes) starting at g_k! Wait: tid=0..3 read same row; let's broadcast/load directly from L1 cache.
                    const uint8_t* bp = B_fp4 + (size_t)n_col * k_bytes + (g_k >> 1);
                    const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(B_sc + (size_t)n_col * k_scales + (g_k >> 4));
                    float s0 = ue4m3_to_float((uint8_t)(sc2 & 0xFFu));
                    float s1 = ue4m3_to_float((uint8_t)(sc2 >> 8));
                    uint32_t byte_k0 = bp[tid];           // k = tid*2, tid*2+1
                    uint32_t byte_k1 = bp[tid + 4];       // k = tid*2+8, tid*2+9
                    uint32_t byte_k2 = bp[tid + 8];       // k = 16 + tid*2, +1
                    uint32_t byte_k3 = bp[tid + 12];      // k = 16 + tid*2+8, +9

                    auto to_bf16x2 = [](uint32_t bv, float sc) -> uint32_t {
                        __half2 h2 = cvt_e2m1x2_to_half2(bv);
                        float2 f2 = __half22float2(h2);
                        __nv_bfloat162 bf2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
                        return *reinterpret_cast<uint32_t*>(&bf2);
                    };
                    b_w[0] = to_bf16x2(byte_k0, s0);
                    b_w[1] = to_bf16x2(byte_k1, s0);
                    b_w[2] = to_bf16x2(byte_k2, s1);
                    b_w[3] = to_bf16x2(byte_k3, s1);
                }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    mma_bf16_m16n8k16(
                        acc[nt][mt][0], acc[nt][mt][1], acc[nt][mt][2], acc[nt][mt][3],
                        a0[mt][0], a1[mt][0], a2[mt][0], a3[mt][0],
                        b_w[0], b_w[1],
                        acc[nt][mt][0], acc[nt][mt][1], acc[nt][mt][2], acc[nt][mt][3]);
                    mma_bf16_m16n8k16(
                        acc[nt][mt][0], acc[nt][mt][1], acc[nt][mt][2], acc[nt][mt][3],
                        a0[mt][1], a1[mt][1], a2[mt][1], a3[mt][1],
                        b_w[2], b_w[3],
                        acc[nt][mt][0], acc[nt][mt][1], acc[nt][mt][2], acc[nt][mt][3]);
                }
            }
        }
        stage ^= 1;
        __syncthreads();
    }

    // Store C_out
    #pragma unroll
    for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
        int c0 = n_base + nt * 8 + tid * 2;
        if (c0 < N) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int r0 = mt * 16 + group;
                int r1 = r0 + 8;
                if (r0 < M) {
                    C_out[(size_t)r0 * N + c0] = __float2bfloat16(acc[nt][mt][0] * global_scale);
                    if (c0 + 1 < N) C_out[(size_t)r0 * N + c0 + 1] = __float2bfloat16(acc[nt][mt][1] * global_scale);
                }
                if (r1 < M) {
                    C_out[(size_t)r1 * N + c0] = __float2bfloat16(acc[nt][mt][2] * global_scale);
                    if (c0 + 1 < N) C_out[(size_t)r1 * N + c0 + 1] = __float2bfloat16(acc[nt][mt][3] * global_scale);
                }
            }
        }
    }
}

// ---------------- Kernel 3: W4A8 exact-scale FP8 MMA (e2m1*ue4m3 -> e4m3, act bf16 -> e4m3 * per-row scale) ----------------
// Uses mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (sm_89/sm_120 native FP8 Tensor Core).
__device__ __forceinline__ void mma_e4m3_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float v0, float v1, float v2, float v3) {
    __nv_fp8x2_e4m3 p0(make_float2(v0, v1));
    __nv_fp8x2_e4m3 p1(make_float2(v2, v3));
    uint32_t lo = p0.__x;
    uint32_t hi = p1.__x;
    return lo | (hi << 16);
}

template<int M_TILES, int WARPS, int N_TILES_PER_WARP, int K_TILE>
__global__ void __launch_bounds__(WARPS * 32)
w4a8_e4m3_mma_kernel(
    const __nv_fp8_e4m3* __restrict__ A_fp8,  // [M, K] pre-quantized per-row with inv scale A_sc[m]
    const float* __restrict__ A_sc,           // [M] dequant scale for each row of A
    const uint8_t* __restrict__ B_fp4,        // [N, K/2]
    const uint8_t* __restrict__ B_sc,         // [N, K/16]
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K,
    float global_scale
) {
    static_assert(K_TILE % 64 == 0, "K_TILE must be multiple of 64");
    constexpr int M_MAX = M_TILES * 16;
    extern __shared__ uint8_t smem_raw[];
    __nv_fp8_e4m3* sA0 = reinterpret_cast<__nv_fp8_e4m3*>(smem_raw);
    __nv_fp8_e4m3* sA1 = sA0 + M_MAX * K_TILE;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group = lane >> 2;
    int tid = lane & 3;
    int n_base = (blockIdx.x * WARPS + warp_id) * (N_TILES_PER_WARP * 8);

    float acc[N_TILES_PER_WARP][M_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES_PER_WARP; ++nt)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][mt][i] = 0.0f;

    int k_bytes = K >> 1;
    int k_scales = K >> 4;
    int tile_vecs = (M_MAX * K_TILE) >> 4; // uint4 = 16 fp8 bytes

    auto load_A = [&](int k0, __nv_fp8_e4m3* dst) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int idx = threadIdx.x; idx < tile_vecs; idx += WARPS * 32) {
            int elem = idx << 4;
            int m = elem / K_TILE;
            int kk = elem - m * K_TILE;
            if (m < M && (k0 + kk) < K) {
                cp_async_16B(d4 + idx, A_fp8 + (size_t)m * K + k0 + kk);
            } else {
                d4[idx] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    int stage = 0;
    load_A(0, sA0);
    cp_async_commit();

    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        int next_k0 = k0 + K_TILE;
        __nv_fp8_e4m3* sA_cur = (stage == 0) ? sA0 : sA1;
        __nv_fp8_e4m3* sA_nxt = (stage == 0) ? sA1 : sA0;
        if (next_k0 < K) {
            load_A(next_k0, sA_nxt);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int k_end = min(K, k0 + K_TILE);
        for (int kk = 0; k0 + kk < k_end; kk += 32) {
            int g_k = k0 + kk;
            uint32_t a0[M_TILES], a1[M_TILES], a2[M_TILES], a3[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int col = kk + tid * 4;
                int r0 = mt * 16 + group;
                int r1 = r0 + 8;
                a0[mt] = *reinterpret_cast<const uint32_t*>(sA_cur + r0 * K_TILE + col);
                a1[mt] = *reinterpret_cast<const uint32_t*>(sA_cur + r1 * K_TILE + col);
                a2[mt] = *reinterpret_cast<const uint32_t*>(sA_cur + r0 * K_TILE + col + 16);
                a3[mt] = *reinterpret_cast<const uint32_t*>(sA_cur + r1 * K_TILE + col + 16);
            }

            #pragma unroll
            for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
                int n_col = n_base + nt * 8 + group;
                uint32_t b0 = 0, b1 = 0;
                if (n_col < N) {
                    const uint8_t* bp = B_fp4 + (size_t)n_col * k_bytes + (g_k >> 1);
                    const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(B_sc + (size_t)n_col * k_scales + (g_k >> 4));
                    float s0 = ue4m3_to_float((uint8_t)(sc2 & 0xFFu));
                    float s1 = ue4m3_to_float((uint8_t)(sc2 >> 8));
                    uint32_t lo = *reinterpret_cast<const uint16_t*>(bp + tid * 2);
                    uint32_t hi = *reinterpret_cast<const uint16_t*>(bp + 8 + tid * 2);
                    __half2 h0 = cvt_e2m1x2_to_half2(lo & 0xFFu);
                    __half2 h1 = cvt_e2m1x2_to_half2((lo >> 8) & 0xFFu);
                    __half2 h2 = cvt_e2m1x2_to_half2(hi & 0xFFu);
                    __half2 h3 = cvt_e2m1x2_to_half2((hi >> 8) & 0xFFu);
                    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                    float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
                    b0 = pack_e4m3x4(f0.x * s0, f0.y * s0, f1.x * s0, f1.y * s0);
                    b1 = pack_e4m3x4(f2.x * s1, f2.y * s1, f3.x * s1, f3.y * s1);
                }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    mma_e4m3_m16n8k32(
                        acc[nt][mt][0], acc[nt][mt][1], acc[nt][mt][2], acc[nt][mt][3],
                        a0[mt], a1[mt], a2[mt], a3[mt], b0, b1,
                        acc[nt][mt][0], acc[nt][mt][1], acc[nt][mt][2], acc[nt][mt][3]);
                }
            }
        }
        stage ^= 1;
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
        int c0 = n_base + nt * 8 + tid * 2;
        if (c0 < N) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int r0 = mt * 16 + group;
                int r1 = r0 + 8;
                float s0 = (r0 < M) ? A_sc[r0] * global_scale : 0.0f;
                float s1 = (r1 < M) ? A_sc[r1] * global_scale : 0.0f;
                if (r0 < M) {
                    C_out[(size_t)r0 * N + c0] = __float2bfloat16(acc[nt][mt][0] * s0);
                    if (c0 + 1 < N) C_out[(size_t)r0 * N + c0 + 1] = __float2bfloat16(acc[nt][mt][1] * s0);
                }
                if (r1 < M) {
                    C_out[(size_t)r1 * N + c0] = __float2bfloat16(acc[nt][mt][2] * s1);
                    if (c0 + 1 < N) C_out[(size_t)r1 * N + c0 + 1] = __float2bfloat16(acc[nt][mt][3] * s1);
                }
            }
        }
    }
}

// ---------------- Kernel 4: Native sm_120a kind::mxf8f6f4 (e4m3 x e2m1, scale_vec::1X ue8m0) ----------------
// Syntax probe + raw speed test (uses 1x ue8m0 scale per 32 elems; real NVFP4 has 2x ue4m3 per 32 elems).
__device__ __forceinline__ void mma_mxf8f6f4_e4m3_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "r"(sfb)
    );
}

template<int M_TILES, int WARPS, int N_TILES_PER_WARP, int K_TILE>
__global__ void __launch_bounds__(WARPS * 32)
w4a8_mxf8f6f4_kernel(
    const __nv_fp8_e4m3* __restrict__ A_fp8,
    const uint8_t* __restrict__ B_fp4,
    const uint8_t* __restrict__ B_sc_ue8m0,  // [N, K/32]
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K,
    float global_scale
) {
    constexpr int M_MAX = M_TILES * 16;
    extern __shared__ uint8_t smem_raw[];
    __nv_fp8_e4m3* sA0 = reinterpret_cast<__nv_fp8_e4m3*>(smem_raw);
    __nv_fp8_e4m3* sA1 = sA0 + M_MAX * K_TILE;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group = lane >> 2;
    int tid = lane & 3;
    int n_base = (blockIdx.x * WARPS + warp_id) * (N_TILES_PER_WARP * 8);

    float acc[N_TILES_PER_WARP][M_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES_PER_WARP; ++nt)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][mt][i] = 0.0f;

    int k_bytes = K >> 1;
    int k_scales = K >> 5;
    int tile_vecs = (M_MAX * K_TILE) >> 4;

    auto load_A = [&](int k0, __nv_fp8_e4m3* dst) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int idx = threadIdx.x; idx < tile_vecs; idx += WARPS * 32) {
            int elem = idx << 4;
            int m = elem / K_TILE;
            int kk = elem - m * K_TILE;
            if (m < M && (k0 + kk) < K) {
                cp_async_16B(d4 + idx, A_fp8 + (size_t)m * K + k0 + kk);
            } else {
                d4[idx] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    int stage = 0;
    load_A(0, sA0);
    cp_async_commit();

    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        int next_k0 = k0 + K_TILE;
        __nv_fp8_e4m3* sA_cur = (stage == 0) ? sA0 : sA1;
        __nv_fp8_e4m3* sA_nxt = (stage == 0) ? sA1 : sA0;
        if (next_k0 < K) {
            load_A(next_k0, sA_nxt);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int k_end = min(K, k0 + K_TILE);
        for (int kk = 0; k0 + kk < k_end; kk += 32) {
            int g_k = k0 + kk;
            uint32_t a0[M_TILES], a1[M_TILES], a2[M_TILES], a3[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int col = kk + tid * 4;
                int r0 = mt * 16 + group;
                int r1 = r0 + 8;
                a0[mt] = *reinterpret_cast<const uint32_t*>(sA_cur + r0 * K_TILE + col);
                a1[mt] = *reinterpret_cast<const uint32_t*>(sA_cur + r1 * K_TILE + col);
                a2[mt] = *reinterpret_cast<const uint32_t*>(sA_cur + r0 * K_TILE + col + 16);
                a3[mt] = *reinterpret_cast<const uint32_t*>(sA_cur + r1 * K_TILE + col + 16);
            }
            #pragma unroll
            for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
                int n_col = n_base + nt * 8 + group;
                uint32_t b0 = 0, b1 = 0, sfb = 0x7Fu;
                if (n_col < N) {
                    const uint8_t* bp = B_fp4 + (size_t)n_col * k_bytes + (g_k >> 1);
                    b0 = *reinterpret_cast<const uint16_t*>(bp + tid * 2);
                    b1 = *reinterpret_cast<const uint16_t*>(bp + 8 + tid * 2);
                    sfb = B_sc_ue8m0[(size_t)n_col * k_scales + (g_k >> 5)];
                }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    mma_mxf8f6f4_e4m3_e2m1(
                        acc[nt][mt][0], acc[nt][mt][1], acc[nt][mt][2], acc[nt][mt][3],
                        a0[mt], a1[mt], a2[mt], a3[mt], b0, b1,
                        acc[nt][mt][0], acc[nt][mt][1], acc[nt][mt][2], acc[nt][mt][3],
                        0x7Fu, sfb);
                }
            }
        }
        stage ^= 1;
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
        int c0 = n_base + nt * 8 + tid * 2;
        if (c0 < N) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int r0 = mt * 16 + group;
                int r1 = r0 + 8;
                if (r0 < M) {
                    C_out[(size_t)r0 * N + c0] = __float2bfloat16(acc[nt][mt][0] * global_scale);
                    if (c0 + 1 < N) C_out[(size_t)r0 * N + c0 + 1] = __float2bfloat16(acc[nt][mt][1] * global_scale);
                }
                if (r1 < M) {
                    C_out[(size_t)r1 * N + c0] = __float2bfloat16(acc[nt][mt][2] * global_scale);
                    if (c0 + 1 < N) C_out[(size_t)r1 * N + c0 + 1] = __float2bfloat16(acc[nt][mt][3] * global_scale);
                }
            }
        }
    }
}

// ---------------- Host Harness ----------------
struct Ctx {
    const __nv_bfloat16* dA;
    const __nv_fp8_e4m3* dA_fp8;
    const float* dA_sc;
    const uint8_t* dB;
    const uint8_t* dBS;
    const uint8_t* dBS_ue8m0;
    __nv_bfloat16* dC;
    int M, N, K;
    float gs;
};

struct BwCtx { const uint4* ptr; size_t n; float* sink; int grid; };
static void launch_bw(void* p) {
    auto* c = (BwCtx*)p;
    bw_stream_kernel<<<c->grid, 256>>>(c->ptr, c->n, c->sink);
}

template<int M_MAX, int WARPS, int RPW, int KT, bool CPA>
static void launch_w4a16_s(void* p) {
    auto* c = (Ctx*)p;
    int grid = (c->N + WARPS * RPW - 1) / (WARPS * RPW);
    size_t smem = 2ULL * M_MAX * KT * sizeof(__nv_bfloat16);
    w4a16_stream_kernel<M_MAX, WARPS, RPW, KT, CPA><<<grid, WARPS * 32, smem>>>(
        c->dA, c->dB, c->dBS, c->dC, c->M, c->N, c->K, c->gs);
}

template<int MT, int WARPS, int NT, int KT>
static void launch_w4a16_mma(void* p) {
    auto* c = (Ctx*)p;
    int grid = (c->N + WARPS * NT * 8 - 1) / (WARPS * NT * 8);
    size_t smem = 2ULL * (MT * 16) * KT * sizeof(__nv_bfloat16);
    w4a16_mma_bf16_kernel<MT, WARPS, NT, KT><<<grid, WARPS * 32, smem>>>(
        c->dA, c->dB, c->dBS, c->dC, c->M, c->N, c->K, c->gs);
}

template<int MT, int WARPS, int NT, int KT>
static void launch_w4a8_e4m3(void* p) {
    auto* c = (Ctx*)p;
    int grid = (c->N + WARPS * NT * 8 - 1) / (WARPS * NT * 8);
    size_t smem = 2ULL * (MT * 16) * KT * sizeof(__nv_fp8_e4m3);
    w4a8_e4m3_mma_kernel<MT, WARPS, NT, KT><<<grid, WARPS * 32, smem>>>(
        c->dA_fp8, c->dA_sc, c->dB, c->dBS, c->dC, c->M, c->N, c->K, c->gs);
}

template<int MT, int WARPS, int NT, int KT>
static void launch_w4a8_mx(void* p) {
    auto* c = (Ctx*)p;
    int grid = (c->N + WARPS * NT * 8 - 1) / (WARPS * NT * 8);
    size_t smem = 2ULL * (MT * 16) * KT * sizeof(__nv_fp8_e4m3);
    w4a8_mxf8f6f4_kernel<MT, WARPS, NT, KT><<<grid, WARPS * 32, smem>>>(
        c->dA_fp8, c->dB, c->dBS_ue8m0, c->dC, c->M, c->N, c->K, c->gs);
}

struct BenchStats { double median_us; double mean_us; };

static BenchStats bench_fn(int warmup, int reps, int32_t* flush_buf, size_t flush_elems, void (*fn)(void*), void* ctx) {
    for (int i = 0; i < warmup; ++i) {
        flush_l2_kernel<<<512, 256>>>(flush_buf, flush_elems);
        fn(ctx);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> times(reps);
    cudaEvent_t st, ed;
    CHECK_CUDA(cudaEventCreate(&st));
    CHECK_CUDA(cudaEventCreate(&ed));
    for (int i = 0; i < reps; ++i) {
        flush_l2_kernel<<<512, 256>>>(flush_buf, flush_elems);
        CHECK_CUDA(cudaEventRecord(st));
        fn(ctx);
        CHECK_CUDA(cudaEventRecord(ed));
        CHECK_CUDA(cudaEventSynchronize(ed));
        CHECK_CUDA(cudaEventElapsedTime(&times[i], st, ed));
    }
    CHECK_CUDA(cudaEventDestroy(st));
    CHECK_CUDA(cudaEventDestroy(ed));
    std::sort(times.begin(), times.end());
    double sum = 0.0;
    for (float t : times) sum += t;
    return {times[reps / 2] * 1000.0, (sum / reps) * 1000.0};
}

// Parity dump mode: `./bench parity <dir>` reads bin files and writes out_*.bin
static int run_parity(const char* dir_c) {
    std::string dir(dir_c);
    auto read_bin = [&](const std::string& name, size_t bytes) {
        std::vector<uint8_t> v(bytes);
        FILE* f = fopen((dir + "/" + name).c_str(), "rb");
        if (!f) { fprintf(stderr, "open fail %s\n", name.c_str()); exit(3); }
        size_t got = fread(v.data(), 1, bytes, f);
        fclose(f);
        if (got != bytes) { fprintf(stderr, "short read %s: %zu/%zu\n", name.c_str(), got, bytes); exit(3); }
        return v;
    };
    auto write_bin = [&](const std::string& name, const void* ptr, size_t bytes) {
        FILE* f = fopen((dir + "/" + name).c_str(), "wb");
        if (!f) { fprintf(stderr, "write fail %s\n", name.c_str()); exit(3); }
        fwrite(ptr, 1, bytes, f);
        fclose(f);
    };
    int M = 16, N = 256, K = 1024;
    auto hA = read_bin("A_bf16.bin", (size_t)M * K * 2);
    auto hA_fp8 = read_bin("A_fp8.bin", (size_t)M * K);
    auto hA_sc = read_bin("A_sc.bin", (size_t)M * 4);
    auto hB = read_bin("B_fp4.bin", (size_t)N * K / 2);
    auto hBS = read_bin("B_sc.bin", (size_t)N * K / 16);
    auto hBS_mx = read_bin("B_sc_ue8m0.bin", (size_t)N * K / 32);

    __nv_bfloat16 *dA, *dC;
    __nv_fp8_e4m3 *dA_fp8;
    float *dA_sc;
    uint8_t *dB, *dBS, *dBS_mx;
    CHECK_CUDA(cudaMalloc(&dA, hA.size()));
    CHECK_CUDA(cudaMalloc(&dA_fp8, hA_fp8.size()));
    CHECK_CUDA(cudaMalloc(&dA_sc, hA_sc.size()));
    CHECK_CUDA(cudaMalloc(&dB, hB.size()));
    CHECK_CUDA(cudaMalloc(&dBS, hBS.size()));
    CHECK_CUDA(cudaMalloc(&dBS_mx, hBS_mx.size()));
    CHECK_CUDA(cudaMalloc(&dC, (size_t)M * N * 2));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dA_fp8, hA_fp8.data(), hA_fp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dA_sc, hA_sc.data(), hA_sc.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dBS, hBS.data(), hBS.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dBS_mx, hBS_mx.data(), hBS_mx.size(), cudaMemcpyHostToDevice));

    Ctx ctx{dA, dA_fp8, dA_sc, dB, dBS, dBS_mx, dC, M, N, K, 1.0f};
    std::vector<uint8_t> hC((size_t)M * N * 2);

    CHECK_CUDA(cudaMemset(dC, 0, hC.size()));
    launch_w4a16_s<16, 4, 2, 1024, true>(&ctx);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hC.data(), dC, hC.size(), cudaMemcpyDeviceToHost));
    write_bin("out_w4a16_stream.bin", hC.data(), hC.size());

    CHECK_CUDA(cudaMemset(dC, 0, hC.size()));
    launch_w4a16_mma<1, 4, 2, 256>(&ctx);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hC.data(), dC, hC.size(), cudaMemcpyDeviceToHost));
    write_bin("out_w4a16_mma.bin", hC.data(), hC.size());

    CHECK_CUDA(cudaMemset(dC, 0, hC.size()));
    launch_w4a8_e4m3<1, 4, 2, 256>(&ctx);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hC.data(), dC, hC.size(), cudaMemcpyDeviceToHost));
    write_bin("out_w4a8_e4m3.bin", hC.data(), hC.size());

    CHECK_CUDA(cudaMemset(dC, 0, hC.size()));
    launch_w4a8_mx<1, 4, 2, 256>(&ctx);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hC.data(), dC, hC.size(), cudaMemcpyDeviceToHost));
    write_bin("out_w4a8_mxf8f6f4.bin", hC.data(), hC.size());

    printf("PARITY_DONE\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "parity") return run_parity(argv[2]);

    size_t flush_elems = 128ULL * 1024 * 1024; // 512 MB L2 flush
    int32_t* flush_buf;
    CHECK_CUDA(cudaMalloc(&flush_buf, flush_elems * sizeof(int32_t)));
    float* sink;
    CHECK_CUDA(cudaMalloc(&sink, sizeof(float)));

    struct Shape { const char* name; int N; int K; };
    Shape shapes[] = {
        {"lm_head", 201088, 6656},
        {"qkv", 8704, 6656},
        {"o_proj", 6656, 4096},
    };

    printf("{\n  \"results\": [\n");
    bool first = true;
    for (auto& sh : shapes) {
        int N = sh.N, K = sh.K;
        size_t b_bytes = (size_t)N * K / 2;
        size_t bs_bytes = (size_t)N * K / 16;
        size_t bs_mx_bytes = (size_t)N * K / 32;
        size_t tot_bytes = b_bytes + bs_bytes;
        uint8_t *dB, *dBS, *dBS_mx;
        CHECK_CUDA(cudaMalloc(&dB, b_bytes));
        CHECK_CUDA(cudaMalloc(&dBS, bs_bytes));
        CHECK_CUDA(cudaMalloc(&dBS_mx, bs_mx_bytes));
        CHECK_CUDA(cudaMemset(dB, 0x33, b_bytes));
        CHECK_CUDA(cudaMemset(dBS, 0x38, bs_bytes));
        CHECK_CUDA(cudaMemset(dBS_mx, 0x7F, bs_mx_bytes));

        BwCtx bwc{(const uint4*)dB, b_bytes / 16, sink, 680};
        BenchStats bw = bench_fn(6, 25, flush_buf, flush_elems, launch_bw, &bwc);
        double bw_gbs = (double)b_bytes / (bw.median_us * 1e3);

        for (int M : {16, 32}) {
            __nv_bfloat16 *dA, *dC;
            __nv_fp8_e4m3 *dA_fp8;
            float *dA_sc;
            CHECK_CUDA(cudaMalloc(&dA, (size_t)M * K * 2));
            CHECK_CUDA(cudaMalloc(&dA_fp8, (size_t)M * K));
            CHECK_CUDA(cudaMalloc(&dA_sc, (size_t)M * 4));
            CHECK_CUDA(cudaMalloc(&dC, (size_t)M * N * 2));
            CHECK_CUDA(cudaMemset(dA, 0x3C, (size_t)M * K * 2));
            CHECK_CUDA(cudaMemset(dA_fp8, 0x38, (size_t)M * K));
            CHECK_CUDA(cudaMemset(dA_sc, 0, (size_t)M * 4));
            Ctx ctx{dA, dA_fp8, dA_sc, dB, dBS, dBS_mx, dC, M, N, K, 0.01f};

            struct Variant { const char* name; const char* family; void (*fn)(void*); };
            std::vector<Variant> vars;
            if (M == 16) {
                vars = {
                    {"w4a16_s_w4_r1_k1k",     "w4a16_stream",   launch_w4a16_s<16, 4, 1, 1024, true>},
                    {"w4a16_s_w4_r2_k1k",     "w4a16_stream",   launch_w4a16_s<16, 4, 2, 1024, true>},
                    {"w4a16_s_w4_r4_k1k",     "w4a16_stream",   launch_w4a16_s<16, 4, 4, 1024, true>},
                    {"w4a16_s_w8_r1_k1k",     "w4a16_stream",   launch_w4a16_s<16, 8, 1, 1024, true>},
                    {"w4a16_s_w8_r2_k1k",     "w4a16_stream",   launch_w4a16_s<16, 8, 2, 1024, true>},
                    {"w4a16_s_w4_r2_ldca",    "w4a16_stream",   launch_w4a16_s<16, 4, 2, 1024, false>},
                    {"w4a16_mma_w4_n2_k256",  "w4a16_mma",      launch_w4a16_mma<1, 4, 2, 256>},
                    {"w4a16_mma_w4_n4_k256",  "w4a16_mma",      launch_w4a16_mma<1, 4, 4, 256>},
                    {"w4a16_mma_w8_n2_k256",  "w4a16_mma",      launch_w4a16_mma<1, 8, 2, 256>},
                    {"w4a8_fp8_w4_n2_k256",   "w4a8_e4m3",      launch_w4a8_e4m3<1, 4, 2, 256>},
                    {"w4a8_fp8_w4_n4_k256",   "w4a8_e4m3",      launch_w4a8_e4m3<1, 4, 4, 256>},
                    {"w4a8_fp8_w8_n2_k256",   "w4a8_e4m3",      launch_w4a8_e4m3<1, 8, 2, 256>},
                    {"w4a8_fp8_w4_n2_k512",   "w4a8_e4m3",      launch_w4a8_e4m3<1, 4, 2, 512>},
                    {"w4a8_mx_w4_n2_k256",    "w4a8_mxf8f6f4",  launch_w4a8_mx<1, 4, 2, 256>},
                    {"w4a8_mx_w4_n4_k256",    "w4a8_mxf8f6f4",  launch_w4a8_mx<1, 4, 4, 256>},
                    {"w4a8_mx_w8_n2_k256",    "w4a8_mxf8f6f4",  launch_w4a8_mx<1, 8, 2, 256>},
                    {"w4a8_mx_w4_n2_k512",    "w4a8_mxf8f6f4",  launch_w4a8_mx<1, 4, 2, 512>},
                };
            } else {
                vars = {
                    {"w4a16_s_w4_r1_k1k",     "w4a16_stream",   launch_w4a16_s<32, 4, 1, 1024, true>},
                    {"w4a16_s_w4_r2_k1k",     "w4a16_stream",   launch_w4a16_s<32, 4, 2, 1024, true>},
                    {"w4a16_s_w8_r1_k1k",     "w4a16_stream",   launch_w4a16_s<32, 8, 1, 1024, true>},
                    {"w4a16_s_w8_r2_k1k",     "w4a16_stream",   launch_w4a16_s<32, 8, 2, 1024, true>},
                    {"w4a16_mma_w4_n2_k256",  "w4a16_mma",      launch_w4a16_mma<2, 4, 2, 256>},
                    {"w4a16_mma_w4_n4_k256",  "w4a16_mma",      launch_w4a16_mma<2, 4, 4, 256>},
                    {"w4a16_mma_w8_n2_k256",  "w4a16_mma",      launch_w4a16_mma<2, 8, 2, 256>},
                    {"w4a8_fp8_w4_n2_k256",   "w4a8_e4m3",      launch_w4a8_e4m3<2, 4, 2, 256>},
                    {"w4a8_fp8_w4_n4_k256",   "w4a8_e4m3",      launch_w4a8_e4m3<2, 4, 4, 256>},
                    {"w4a8_fp8_w8_n2_k256",   "w4a8_e4m3",      launch_w4a8_e4m3<2, 8, 2, 256>},
                    {"w4a8_fp8_w4_n2_k512",   "w4a8_e4m3",      launch_w4a8_e4m3<2, 4, 2, 512>},
                    {"w4a8_mx_w4_n2_k256",    "w4a8_mxf8f6f4",  launch_w4a8_mx<2, 4, 2, 256>},
                    {"w4a8_mx_w4_n4_k256",    "w4a8_mxf8f6f4",  launch_w4a8_mx<2, 4, 4, 256>},
                    {"w4a8_mx_w8_n2_k256",    "w4a8_mxf8f6f4",  launch_w4a8_mx<2, 8, 2, 256>},
                    {"w4a8_mx_w4_n2_k512",    "w4a8_mxf8f6f4",  launch_w4a8_mx<2, 4, 2, 512>},
                };
            }

            if (!first) printf(",\n");
            first = false;
            printf("    {\"shape\":\"%s\",\"N\":%d,\"K\":%d,\"M\":%d,\"bytes\":%zu,\"pure_bw_us\":%.2f,\"pure_bw_gbs\":%.1f,\"variants\":{",
                   sh.name, N, K, M, tot_bytes, bw.median_us, bw_gbs);
            bool fv = true;
            const char* best_w4a16 = ""; double best_w4a16_us = 1e18;
            const char* best_w4a8 = "";  double best_w4a8_us = 1e18;
            const char* best_mx = "";    double best_mx_us = 1e18;
            for (auto& v : vars) {
                // Raise shared mem dynamically if > 48KB
                size_t smem = 0;
                if (std::string(v.family) == "w4a16_stream") smem = 2ULL * M * 1024 * 2;
                else if (std::string(v.family) == "w4a16_mma") smem = 2ULL * M * 256 * 2;
                if (smem > 48 * 1024) {
                    // Use default <=48KB for M=16 (32KB); M=32 stream is 64KB, handled by attribute below.
                }
                BenchStats st = bench_fn(5, 25, flush_buf, flush_elems, v.fn, &ctx);
                if (!fv) printf(",");
                fv = false;
                printf("\"%s\":{\"med_us\":%.2f,\"mean_us\":%.2f,\"family\":\"%s\"}",
                       v.name, st.median_us, st.mean_us, v.family);
                std::string fam(v.family);
                if (fam.rfind("w4a16", 0) == 0 && st.median_us < best_w4a16_us) { best_w4a16_us = st.median_us; best_w4a16 = v.name; }
                if (fam == "w4a8_e4m3" && st.median_us < best_w4a8_us) { best_w4a8_us = st.median_us; best_w4a8 = v.name; }
                if (fam == "w4a8_mxf8f6f4" && st.median_us < best_mx_us) { best_mx_us = st.median_us; best_mx = v.name; }
            }
            printf("},\"best_w4a16\":\"%s\",\"best_w4a16_us\":%.2f,\"best_w4a8\":\"%s\",\"best_w4a8_us\":%.2f,\"best_mx\":\"%s\",\"best_mx_us\":%.2f}",
                   best_w4a16, best_w4a16_us, best_w4a8, best_w4a8_us, best_mx, best_mx_us);

            CHECK_CUDA(cudaFree(dA));
            CHECK_CUDA(cudaFree(dA_fp8));
            CHECK_CUDA(cudaFree(dA_sc));
            CHECK_CUDA(cudaFree(dC));
        }
        CHECK_CUDA(cudaFree(dB));
        CHECK_CUDA(cudaFree(dBS));
        CHECK_CUDA(cudaFree(dBS_mx));
    }
    printf("\n  ]\n}\n");
    CHECK_CUDA(cudaFree(flush_buf));
    CHECK_CUDA(cudaFree(sink));
    return 0;
}
"""

E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _run(cmd: list[str], timeout: int = 240) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _quant_nvfp4_sim(x: torch.Tensor) -> torch.Tensor:
    """Simulate NVFP4 (e2m1 + per-16 ue4m3 block scale) quantization in FP32."""
    orig_shape = x.shape
    xf = x.float().reshape(-1, 16)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = (amax / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    scaled = (xf / scale.clamp(min=1e-12)).unsqueeze(-1)
    idx = (scaled - E2M1_TABLE).abs().argmin(dim=-1)
    q = E2M1_TABLE[idx] * scale
    return q.reshape(orig_shape)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _nvfp4_cutlass_accuracy_sim() -> dict[str, Any]:
    """Measure exact cos_sim & top-1 logit agreement when BF16 acts are quantized to NVFP4."""
    g = torch.Generator().manual_seed(42)
    out: dict[str, Any] = {}
    for name, N, K in [("lm_head_sample", 8192, 6656), ("qkv", 8704, 6656), ("o_proj", 6656, 4096)]:
        M = 32
        x = torch.randn(M, K, generator=g, dtype=torch.bfloat16)
        w_idx = torch.randint(0, 16, (N, K), generator=g)
        w_sc = (torch.rand(N, K // 16, generator=g) * 0.5 + 0.05).to(torch.float8_e4m3fn).float()
        w_dq = (E2M1_TABLE[w_idx].reshape(N, K // 16, 16) * w_sc.unsqueeze(-1)).reshape(N, K)
        y_ref = (x.float() @ w_dq.T)

        x_nvfp4 = _quant_nvfp4_sim(x)
        y_nvfp4 = (x_nvfp4 @ w_dq.T)

        x_amax = x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        x_sc = x_amax / 448.0
        x_fp8 = (x.float() / x_sc).to(torch.float8_e4m3fn).float() * x_sc
        y_fp8 = (x_fp8 @ w_dq.T)

        entry = {
            "nvfp4_act_cos": round(_cos_sim(y_ref, y_nvfp4), 6),
            "nvfp4_act_max_abs": round(float((y_ref - y_nvfp4).abs().max().item()), 4),
            "nvfp4_top1_agree": round(float((y_ref.argmax(-1) == y_nvfp4.argmax(-1)).float().mean().item()), 4),
            "fp8_act_cos": round(_cos_sim(y_ref, y_fp8), 6),
            "fp8_act_max_abs": round(float((y_ref - y_fp8).abs().max().item()), 4),
            "fp8_top1_agree": round(float((y_ref.argmax(-1) == y_fp8.argmax(-1)).float().mean().item()), 4),
        }
        out[name] = entry
    return out


def _run_cuda_parity(bin_path: pathlib.Path, work_dir: pathlib.Path) -> dict[str, Any]:
    """Run exact numerical parity checks of all compiled kernels against FP32 ref."""
    M, N, K = 16, 256, 1024
    g = torch.Generator().manual_seed(123)
    A_bf16 = torch.randn(M, K, generator=g, dtype=torch.bfloat16)
    a_amax = A_bf16.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    a_sc = (a_amax / 240.0).float()
    A_fp8 = (A_bf16.float() / a_sc).to(torch.float8_e4m3fn)

    # Real random e2m1 codes + realistic ue4m3 scales (0.01..0.5 so e2m1*sc fits e4m3 easily)
    w_codes = torch.randint(0, 16, (N, K), generator=g, dtype=torch.uint8)
    w_packed = (w_codes[:, 0::2] | (w_codes[:, 1::2] << 4)).contiguous()
    w_sc_f = (torch.rand(N, K // 16, generator=g) * 0.4 + 0.05).to(torch.float8_e4m3fn)
    # Collapse pairs of ue4m3 scales to nearest ue8m0 (power of 2) for mxf8f6f4 probe
    pair_mean = w_sc_f.float().reshape(N, K // 32, 2).mean(dim=-1).clamp(min=2**-127)
    ue8m0 = (torch.round(torch.log2(pair_mean)) + 127).clamp(0, 254).to(torch.uint8)
    ue8m0_f = torch.pow(2.0, ue8m0.float() - 127.0)

    w_dq = (E2M1_TABLE[w_codes.long()].reshape(N, K // 16, 16) * w_sc_f.float().unsqueeze(-1)).reshape(N, K)
    y_ref = A_bf16.float() @ w_dq.T

    pdir = work_dir / "parity"
    pdir.mkdir(exist_ok=True)
    (pdir / "A_bf16.bin").write_bytes(A_bf16.view(torch.uint8).numpy().tobytes())
    (pdir / "A_fp8.bin").write_bytes(A_fp8.view(torch.uint8).numpy().tobytes())
    (pdir / "A_sc.bin").write_bytes(a_sc.squeeze(-1).numpy().tobytes())
    (pdir / "B_fp4.bin").write_bytes(w_packed.numpy().tobytes())
    (pdir / "B_sc.bin").write_bytes(w_sc_f.view(torch.uint8).numpy().tobytes())
    (pdir / "B_sc_ue8m0.bin").write_bytes(ue8m0.numpy().tobytes())

    rp = _run([str(bin_path), "parity", str(pdir)], timeout=60)
    if rp.returncode != 0:
        return {"error": (rp.stdout + rp.stderr)[-800:]}

    res: dict[str, Any] = {}
    for key, fname, scale_y in [
        ("w4a16_stream", "out_w4a16_stream.bin", False),
        ("w4a16_mma", "out_w4a16_mma.bin", False),
        ("w4a8_e4m3", "out_w4a8_e4m3.bin", False),
        ("w4a8_mxf8f6f4", "out_w4a8_mxf8f6f4.bin", True),
    ]:
        raw = (pdir / fname).read_bytes()
        yt = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(M, N).float()
        if scale_y:
            yt = yt * a_sc
        res[key] = {
            "cos_sim": round(_cos_sim(y_ref, yt), 6),
            "max_abs": round(float((y_ref - yt).abs().max().item()), 4),
            "top1_agree": round(float((y_ref.argmax(-1) == yt.argmax(-1)).float().mean().item()), 4),
            "mean_abs_ref": round(float(y_ref.abs().mean().item()), 4),
        }
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    out_data: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "cc": list(torch.cuda.get_device_capability(0)),
        "hbm_peak_gb_s": HBM_PEAK_GBS,
    }
    print('{"step": 5, "stage": "env_probe"}')
    smi = _run(["nvidia-smi", "--query-gpu=name,clocks.gr,clocks.mem,power.draw,power.limit,temperature.gpu,driver_version", "--format=csv,noheader"])
    out_data["nvidia_smi"] = smi.stdout.strip()
    print("[lab] nvidia-smi:", out_data["nvidia_smi"])

    print('{"step": 15, "stage": "act_quant_accuracy_sim"}')
    out_data["act_quant_accuracy_sim"] = _nvfp4_cutlass_accuracy_sim()
    print("[lab] act_quant_accuracy_sim:", json.dumps(out_data["act_quant_accuracy_sim"]))

    nvcc = _run(["nvcc", "--version"])
    out_data["nvcc_version"] = nvcc.stdout.strip() if nvcc.returncode == 0 else f"MISSING: {nvcc.stderr}"
    if nvcc.returncode != 0:
        out_data["error"] = "nvcc missing"
        pathlib.Path(args.out).write_text(json.dumps(out_data, indent=2))
        return 1

    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)

        # 1. Compile custom sm_120a W4A16 + W4A8 kernels
        print('{"step": 25, "stage": "compile_w4a16_w4a8"}')
        cu = tdir / "lab.cu"
        bin_p = tdir / "lab"
        cu.write_text(CUDA_SRC)
        # Note: M=32 w4a16_stream uses 2*32*1024*2 = 128 KB smem! Patch main to set cudaFuncSetAttribute before calling.
        patched_src = CUDA_SRC.replace(
            "CHECK_CUDA(cudaMalloc(&sink, sizeof(float)));",
            """CHECK_CUDA(cudaMalloc(&sink, sizeof(float)));
    CHECK_CUDA(cudaFuncSetAttribute(w4a16_stream_kernel<32, 4, 1, 1024, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072));
    CHECK_CUDA(cudaFuncSetAttribute(w4a16_stream_kernel<32, 4, 2, 1024, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072));
    CHECK_CUDA(cudaFuncSetAttribute(w4a16_stream_kernel<32, 8, 1, 1024, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072));
    CHECK_CUDA(cudaFuncSetAttribute(w4a16_stream_kernel<32, 8, 2, 1024, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072));""",
        )
        cu.write_text(patched_src)
        cb = _run([
            "nvcc", "-O3", "-std=c++17",
            "-gencode", "arch=compute_120a,code=sm_120a",
            "--use_fast_math", "-Xptxas=-v",
            str(cu), "-o", str(bin_p),
        ], timeout=240)
        out_data["cuda_compile_rc"] = cb.returncode
        out_data["ptxas_tail"] = "\n".join(cb.stderr.splitlines()[-50:])
        if cb.returncode != 0:
            out_data["cuda_compile_err"] = (cb.stderr or cb.stdout)[-2400:]
            print("[lab] compile FAILED:", out_data["cuda_compile_err"])
        else:
            # 2. Exact parity verification
            print('{"step": 40, "stage": "parity_check"}')
            out_data["parity"] = _run_cuda_parity(bin_p, tdir)
            print("[lab] parity:", json.dumps(out_data["parity"], indent=2))

            # 3. Cold-L2 benchmark sweep
            print('{"step": 55, "stage": "cold_l2_bench"}')
            rb = _run([str(bin_p)], timeout=300)
            if rb.returncode != 0:
                out_data["cuda_run_err"] = (rb.stderr or rb.stdout)[-1200:]
                print("[lab] run FAILED:", out_data["cuda_run_err"])
            else:
                parsed = json.loads(rb.stdout)
                out_data["cuda_bench"] = parsed["results"]
                for r in parsed["results"]:
                    print(
                        f"[cuda] {r['shape']:8s} M={r['M']:2d} | bw={r['pure_bw_us']:6.2f}us ({r['pure_bw_gbs']:6.1f} GB/s) | "
                        f"w4a16={r['best_w4a16_us']:6.2f}us ({r['best_w4a16']}) | "
                        f"w4a8={r['best_w4a8_us']:6.2f}us ({r['best_w4a8']}) | "
                        f"mx={r['best_mx_us']:6.2f}us ({r['best_mx']})"
                    )

        # 4. CUTLASS 4.x Sm120 79a (lm_head, qkv, o_proj, 120s timeout per shape)
        print('{"step": 75, "stage": "cutlass_79a_probe"}')
        cl_dir = tdir / "cutlass"
        cl = _run(["git", "clone", "--depth", "1", "https://github.com/NVIDIA/cutlass.git", str(cl_dir)], timeout=120)
        if cl.returncode == 0:
            ex79a = cl_dir / "examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu"
            if ex79a.exists():
                cb79 = _run([
                    "nvcc", "-O3", "-std=c++17",
                    "-gencode", "arch=compute_120a,code=sm_120a",
                    "--expt-relaxed-constexpr",
                    f"-I{cl_dir}/include",
                    f"-I{cl_dir}/tools/util/include",
                    f"-I{cl_dir}/examples/common",
                    str(ex79a), "-o", str(tdir / "cutlass79a"),
                ], timeout=240)
                out_data["cutlass_79a_compile_rc"] = cb79.returncode
                if cb79.returncode == 0:
                    cutlass_res: dict[str, Any] = {}
                    for sname, N, K, _, _, _ in SHAPES:
                        for M in (16, 32):
                            key = f"{sname}_M{M}"
                            try:
                                rr = _run([str(tdir / "cutlass79a"), f"--m={M}", f"--n={N}", f"--k={K}", "--iterations=40"], timeout=120)
                                txt = (rr.stdout + rr.stderr).strip()
                                cutlass_res[key] = {"rc": rr.returncode, "tail": txt[-600:]}
                                print(f"[cutlass79a {key}]", txt.splitlines()[-1] if txt else "(empty)")
                            except subprocess.TimeoutExpired:
                                cutlass_res[key] = {"rc": -1, "timeout": True}
                                print(f"[cutlass79a {key}] TIMEOUT 120s")
                    out_data["cutlass79a"] = cutlass_res
                else:
                    out_data["cutlass_79a_err"] = (cb79.stderr or cb79.stdout)[-1000:]
        else:
            out_data["cutlass_clone_err"] = cl.stderr[-400:]

    # Projected ms/step savings vs f5
    if "cuda_bench" in out_data:
        shape_meta = {s[0]: (s[3], s[4], s[5]) for s in SHAPES}
        proj: dict[str, Any] = {}
        for M in (16, 32):
            tot_w4a16 = 0.0
            tot_w4a8 = 0.0
            tot_mx = 0.0
            detail: dict[str, Any] = {}
            for r in out_data["cuda_bench"]:
                if r["M"] != M:
                    continue
                sn = r["shape"]
                cnt, f5_16, f5_32 = shape_meta[sn]
                f5_base = f5_16 if M == 16 else f5_32
                d16 = (f5_base - r["best_w4a16_us"]) * cnt / 1000.0
                d8 = (f5_base - r["best_w4a8_us"]) * cnt / 1000.0
                dmx = (f5_base - r["best_mx_us"]) * cnt / 1000.0
                detail[sn] = {
                    "f5_us": f5_base,
                    "w4a16_us": r["best_w4a16_us"],
                    "w4a16_saved_ms": round(d16, 3),
                    "w4a8_us": r["best_w4a8_us"],
                    "w4a8_saved_ms": round(d8, 3),
                    "mx_us": r["best_mx_us"],
                    "mx_saved_ms": round(dmx, 3),
                }
                tot_w4a16 += d16
                tot_w4a8 += d8
                tot_mx += dmx
            proj[f"M{M}"] = {
                "shapes": detail,
                "total_w4a16_saved_ms": round(tot_w4a16, 3),
                "total_w4a8_saved_ms": round(tot_w4a8, 3),
                "total_mx_saved_ms": round(tot_mx, 3),
            }
        out_data["projected_saved_ms_vs_f5"] = proj
        print("[lab] PROJECTED SAVED ms/step vs f5:", json.dumps(proj, indent=2))

    out_data["elapsed_s"] = round(time.time() - t0, 1)
    pathlib.Path(args.out).write_text(json.dumps(out_data, indent=2))
    print(f"[lab] wrote {args.out} in {out_data['elapsed_s']}s")
    print('{"step": 100, "stage": "done"}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
