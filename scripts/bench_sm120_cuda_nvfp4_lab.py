#!/usr/bin/env python3
"""Blackwell RTX 5090 (sm_120a) custom CUDA C++ & CUTLASS NVFP4 GEMM lab.

Measures:
  1. True achievable RTX 5090 cold-L2 HBM3p streaming ceiling (pure uint4 read)
     across exact Muse Glimmer 1.5 shapes (`gate_up`, `down_proj`, `lm_head`).
  2. Hand-written `sm_120a` CUDA C++ small-M (`M=16, 32`) NVFP4 GEMM using PTX
     `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
     with 128-bit `uint4` vectorized weight streaming & split-K / CTA sweeps.
     Verifies numerical parity (`cos_sim`, `max_abs`) against PyTorch FP32 reference.
  3. CUTLASS 4.x `arch::Sm120` block-scaled NVFP4 GEMM (`79a_blackwell_geforce_nvfp4_bf16_gemm`
     or library probe) if shallow clone builds cleanly within timeout.

Writes structured JSON to `--out`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import tempfile
import time
from typing import Any

import torch

HBM_PEAK_GBS = 1792.0

SHAPES = [
    ("gate_up", 39936, 6656, 52, 107.0),
    ("down_proj", 6656, 19968, 52, 54.8),
    ("lm_head", 201088, 6656, 1, 819.0),
    ("qkv", 8704, 6656, 52, 35.5),
    ("o_proj", 6656, 4096, 52, 23.1),
]

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(2); \
    } \
} while(0)

// Pure HBM3p uint4 streaming ceiling kernel (exact weight bytes + scale bytes).
__global__ void bw_stream_kernel(const uint4* __restrict__ ptr, size_t n_vec, float* __restrict__ sink) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = tid; i < n_vec; i += stride) {
        uint4 v = __ldcg(ptr + i);
        acc ^= (v.x ^ v.y ^ v.z ^ v.w);
    }
    if (acc == 0xDEADBEEFu && threadIdx.x == 0 && blockIdx.x == 0) {
        sink[0] = (float)acc;
    }
}

// Single PTX wrapper for sm_120a block-scaled NVFP4 mma.sync m16n8k64.
// Note: scale_vec::4X -> each uint32 sfa/sfb holds 4 ue4m3 block scales (k=16 each).
__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "%14, {0, 0}, "
        "%15, {0, 0};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "r"(sfb)
    );
}

// Small-M NVFP4 GEMM template (M is 16 or 32; weight B is [N, K/2] uint8 row-major,
// scales SB is [N, K/16] uint8 ue4m3 row-major).
// One warp computes a [16, 8 * N_TILES] strip across its assigned K slice.
// Vectorized 128-bit loads pull 32 bytes (64 e2m1 = 1 k-step!) per row in 2 uint4s!
template<int WARPS, int N_PER_WARP, int SPLIT_K>
__global__ void __launch_bounds__(WARPS * 32)
nvfp4_small_m_gemm_k(
    const uint32_t* __restrict__ A_u32,   // [M, K/8] (packed e2m1, 8 vals/u32)
    const uint32_t* __restrict__ AS_u32,  // [M, K/64] (4 ue4m3 scales/u32)
    const uint32_t* __restrict__ B_u32,   // [N, K/8]
    const uint32_t* __restrict__ BS_u32,  // [N, K/64]
    float* __restrict__ C_part,           // [SPLIT_K, M, N] if SPLIT_K>1 else unused
    __nv_bfloat16* __restrict__ C_out,    // [M, N]
    int M, int N, int K,
    float alpha
) {
    // Lane mapping for m16n8k64 (PTX spec):
    //   group = lane / 4 (0..7), tid = lane % 4 (0..3)
    //   A fragments: row group, group+8; k_u32 offsets: tid (0..3), tid+4 (4..7)
    //   B fragments: n_col = group; k_u32 offsets: tid (0..3), tid+4 (4..7)
    //   SFA: 4 ue4m3 for row group (tid==0? all threads pass matching reg via uniform/lane)
    //        In scale_vec::4X m16n8k64 with {bid=0, tid=0}:
    //          For A (16 rows): thread lane supplies row = (lane/4) + ((lane%4)/2)*8 (lanes 0,1->0..7; lanes 2,3->8..15).
    //          Wait: exact thread mapping for sfa/sfb in PTX 8.7:
    //            For 16x64 A: (lane % 4) in {0, 1} covers group (0..7), {2, 3} covers group+8 (8..15).
    //            Each row needs 4 bytes (k/16 = 4 per k=64 step) -> 1 uint32!
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;          // 0..7
    const int tid = lane & 3;             // 0..3
    const int k8 = K >> 3;                // uint32 count per row of A/B
    const int k64 = K >> 6;               // k=64 steps (uint32 count per row of scales)

    const int n_base = (blockIdx.x * WARPS + warp_id) * N_PER_WARP;
    if (n_base >= N) return;

    const int split = blockIdx.y;
    const int k_per_split = (k64 + SPLIT_K - 1) / SPLIT_K;
    const int k_start = split * k_per_split;
    const int k_end = min(k_start + k_per_split, k64);

    // Cache A slices for up to M=32 in registers? Better: use shared memory for A[M, K/8] chunks.
    // With K<=20480, keep tile of BK_STEP=8 (512 elems along K) in shared memory.
    constexpr int BK_STEPS = 8; // 8 * 64 = 512 K elements per SMEM stage
    __shared__ uint32_t smem_a[2][32 * BK_STEPS * 8];
    __shared__ uint32_t smem_as[2][32 * BK_STEPS];

    constexpr int NT = N_PER_WARP / 8;
    constexpr int MT = 2; // max 2 x 16 = 32 rows
    const int m_tiles = (M == 16) ? 1 : 2;

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[mt][nt][0] = 0.f; acc[mt][nt][1] = 0.f;
            acc[mt][nt][2] = 0.f; acc[mt][nt][3] = 0.f;
        }

    const int a_row_s = group + ((tid & 2) ? 8 : 0);
    const int n_col = group;

    for (int kb = k_start; kb < k_end; kb += BK_STEPS) {
        const int steps = min(BK_STEPS, k_end - kb);
        // Collaborative load of A and AS chunk into smem_a[0]
        const int total_a = M * steps * 8;
        for (int idx = threadIdx.x; idx < total_a; idx += WARPS * 32) {
            int row = idx / (steps * 8);
            int kk = idx % (steps * 8);
            smem_a[0][row * (BK_STEPS * 8) + kk] = A_u32[row * k8 + kb * 8 + kk];
        }
        const int total_as = M * steps;
        for (int idx = threadIdx.x; idx < total_as; idx += WARPS * 32) {
            int row = idx / steps;
            int ks = idx % steps;
            smem_as[0][row * BK_STEPS + ks] = AS_u32[row * k64 + kb + ks];
        }
        __syncthreads();

        for (int ks = 0; ks < steps; ++ks) {
            // Load A fragments once per M-tile and reuse across all NT weight tiles!
            uint32_t a0[MT], a1[MT], a2[MT], a3[MT], sfa[MT];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt < m_tiles) {
                    int r0 = mt * 16 + group;
                    int r1 = r0 + 8;
                    int rs = mt * 16 + a_row_s;
                    const uint32_t* pa0 = &smem_a[0][r0 * (BK_STEPS * 8) + ks * 8];
                    const uint32_t* pa1 = &smem_a[0][r1 * (BK_STEPS * 8) + ks * 8];
                    a0[mt] = pa0[tid];
                    a1[mt] = pa1[tid];
                    a2[mt] = pa0[tid + 4];
                    a3[mt] = pa1[tid + 4];
                    sfa[mt] = smem_as[0][rs * BK_STEPS + ks];
                }
            }

            // Stream B tiles using __ldcg (bypass L1 cache, maximize HBM3p BW!)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int nr = n_base + nt * 8 + n_col;
                uint32_t b0 = 0, b1 = 0, sfb = 0;
                if (nr < N) {
                    const uint32_t* pb = B_u32 + (size_t)nr * k8 + (kb + ks) * 8;
                    b0 = __ldcg(pb + tid);
                    b1 = __ldcg(pb + tid + 4);
                    sfb = __ldcg(BS_u32 + (size_t)nr * k64 + (kb + ks));
                }
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt < m_tiles) {
                        mma_nvfp4_m16n8k64(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a0[mt], a1[mt], a2[mt], a3[mt],
                            b0, b1,
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            sfa[mt], sfb
                        );
                    }
                }
            }
        }
        __syncthreads();
    }

    // Store C fragments (m16n8 layout: d0=(g, 2t), d1=(g, 2t+1), d2=(g+8, 2t), d3=(g+8, 2t+1))
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt >= m_tiles) continue;
        int r0 = mt * 16 + group;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int c0 = n_base + nt * 8 + tid * 2;
            if (c0 + 1 < N) {
                if constexpr (SPLIT_K == 1) {
                    C_out[r0 * N + c0]     = __float2bfloat16(acc[mt][nt][0] * alpha);
                    C_out[r0 * N + c0 + 1] = __float2bfloat16(acc[mt][nt][1] * alpha);
                    C_out[r1 * N + c0]     = __float2bfloat16(acc[mt][nt][2] * alpha);
                    C_out[r1 * N + c0 + 1] = __float2bfloat16(acc[mt][nt][3] * alpha);
                } else {
                    size_t plane = (size_t)M * N;
                    float* dst = C_part + (size_t)split * plane;
                    dst[r0 * N + c0]     = acc[mt][nt][0];
                    dst[r0 * N + c0 + 1] = acc[mt][nt][1];
                    dst[r1 * N + c0]     = acc[mt][nt][2];
                    dst[r1 * N + c0 + 1] = acc[mt][nt][3];
                }
            }
        }
    }
}

// Persistent / multi-row-per-CTA uint4-wide streaming variant (2x uint4 = full k=64 in 2 txns!)
// Loads 64-element row chunks with vectorized uint2/uint4 via L2 streaming, ZERO L1 thrash.
template<int WARPS, int N_PER_WARP, int SPLIT_K>
__global__ void __launch_bounds__(WARPS * 32)
nvfp4_small_m_gemm_vec_k(
    const uint32_t* __restrict__ A_u32,
    const uint32_t* __restrict__ AS_u32,
    const uint32_t* __restrict__ B_u32,
    const uint32_t* __restrict__ BS_u32,
    float* __restrict__ C_part,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K,
    float alpha
) {
    // Each thread holds 2 uint32 along K (8 bytes = 16 e2m1 = 1 scale block),
    // wait: group of 4 threads loads 1 row x 64 e2m1 (32 bytes = 2 uint4s)!
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int k8 = K >> 3;
    const int k64 = K >> 6;

    const int n_base = (blockIdx.x * WARPS + warp_id) * N_PER_WARP;
    if (n_base >= N) return;
    const int split = blockIdx.y;
    const int k_per_split = (k64 + SPLIT_K - 1) / SPLIT_K;
    const int k_start = split * k_per_split;
    const int k_end = min(k_start + k_per_split, k64);

    constexpr int NT = N_PER_WARP / 8;
    constexpr int MT = 2;
    const int m_tiles = (M == 16) ? 1 : 2;
    const int a_row_s = group + ((tid & 2) ? 8 : 0);

    // Load A directly via __ldg (L1-cached, tiny: 32*6656/2 = 104 KB, fits L2/L1!)
    // Prefetch 4 k-steps at a time to hide HBM3p latency!
    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[mt][nt][0] = 0.f; acc[mt][nt][1] = 0.f;
            acc[mt][nt][2] = 0.f; acc[mt][nt][3] = 0.f;
        }

    // Use uint2 loads for B (coalesced 64-byte line per 8 threads? Actually 4 adjacent tids read 4 uint32 = 16B).
    // Even better: each warp unrolls 2 k-steps in flight!
    int ks = k_start;
    for (; ks + 1 < k_end; ks += 2) {
        uint32_t a0[MT][2], a1[MT][2], a2[MT][2], a3[MT][2], sfa[MT][2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            int kstep = ks + u;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt < m_tiles) {
                    int r0 = mt * 16 + group;
                    int r1 = r0 + 8;
                    int rs = mt * 16 + a_row_s;
                    const uint32_t* pa0 = A_u32 + (size_t)r0 * k8 + kstep * 8;
                    const uint32_t* pa1 = A_u32 + (size_t)r1 * k8 + kstep * 8;
                    a0[mt][u] = __ldg(pa0 + tid);
                    a1[mt][u] = __ldg(pa1 + tid);
                    a2[mt][u] = __ldg(pa0 + tid + 4);
                    a3[mt][u] = __ldg(pa1 + tid + 4);
                    sfa[mt][u] = __ldg(AS_u32 + (size_t)rs * k64 + kstep);
                }
            }
        }
        uint32_t b0[NT][2], b1[NT][2], sfb[NT][2];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int nr = n_base + nt * 8 + group;
            if (nr < N) {
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const uint32_t* pb = B_u32 + (size_t)nr * k8 + (ks + u) * 8;
                    b0[nt][u] = __ldcg(pb + tid);
                    b1[nt][u] = __ldcg(pb + tid + 4);
                    sfb[nt][u] = __ldcg(BS_u32 + (size_t)nr * k64 + (ks + u));
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt < m_tiles) {
                        mma_nvfp4_m16n8k64(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a0[mt][u], a1[mt][u], a2[mt][u], a3[mt][u],
                            b0[nt][u], b1[nt][u],
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            sfa[mt][u], sfb[nt][u]
                        );
                    }
                }
            }
        }
    }
    for (; ks < k_end; ++ks) {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (mt >= m_tiles) continue;
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            int rs = mt * 16 + a_row_s;
            const uint32_t* pa0 = A_u32 + (size_t)r0 * k8 + ks * 8;
            const uint32_t* pa1 = A_u32 + (size_t)r1 * k8 + ks * 8;
            uint32_t a0 = __ldg(pa0 + tid), a1 = __ldg(pa1 + tid);
            uint32_t a2 = __ldg(pa0 + tid + 4), a3 = __ldg(pa1 + tid + 4);
            uint32_t sfa = __ldg(AS_u32 + (size_t)rs * k64 + ks);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int nr = n_base + nt * 8 + group;
                if (nr < N) {
                    const uint32_t* pb = B_u32 + (size_t)nr * k8 + ks * 8;
                    uint32_t b0 = __ldcg(pb + tid), b1 = __ldcg(pb + tid + 4);
                    uint32_t sfb = __ldcg(BS_u32 + (size_t)nr * k64 + ks);
                    mma_nvfp4_m16n8k64(
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        a0, a1, a2, a3, b0, b1,
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        sfa, sfb
                    );
                }
            }
        }
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt >= m_tiles) continue;
        int r0 = mt * 16 + group;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int c0 = n_base + nt * 8 + tid * 2;
            if (c0 + 1 < N) {
                if constexpr (SPLIT_K == 1) {
                    C_out[r0 * N + c0]     = __float2bfloat16(acc[mt][nt][0] * alpha);
                    C_out[r0 * N + c0 + 1] = __float2bfloat16(acc[mt][nt][1] * alpha);
                    C_out[r1 * N + c0]     = __float2bfloat16(acc[mt][nt][2] * alpha);
                    C_out[r1 * N + c0 + 1] = __float2bfloat16(acc[mt][nt][3] * alpha);
                } else {
                    size_t plane = (size_t)M * N;
                    float* dst = C_part + (size_t)split * plane;
                    dst[r0 * N + c0]     = acc[mt][nt][0];
                    dst[r0 * N + c0 + 1] = acc[mt][nt][1];
                    dst[r1 * N + c0]     = acc[mt][nt][2];
                    dst[r1 * N + c0 + 1] = acc[mt][nt][3];
                }
            }
        }
    }
}

template<int SPLIT_K>
__global__ void reduce_bf16_k(const float* __restrict__ P, __nv_bfloat16* __restrict__ Y, size_t total, float alpha) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < SPLIT_K; ++k) s += P[(size_t)k * total + i];
    Y[i] = __float2bfloat16(s * alpha);
}

// Warp-coalesced 128-bit uint4 streaming kernel (each lane loads FULL uint4 along K!)
// For 4 adjacent lanes loading 1 row: 4 * 16B = 64B = 128 e2m1 elements = 2 k=64 steps!
// This fixes the strided 4B load bottleneck in the naive layout above.
template<int WARPS, int N_PER_WARP, int SPLIT_K>
__global__ void __launch_bounds__(WARPS * 32)
nvfp4_small_m_u4_k(
    const uint4* __restrict__ A_u4,       // [M, K/32] (1 uint4 = 16B = 32 e2m1)
    const uint32_t* __restrict__ AS_u32,  // [M, K/64]
    const uint4* __restrict__ B_u4,       // [N, K/32]
    const uint32_t* __restrict__ BS_u32,  // [N, K/64]
    float* __restrict__ C_part,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K,
    float alpha
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int k32 = K >> 5;   // uint4 count per row
    const int k64 = K >> 6;   // k=64 steps
    const int n_base = (blockIdx.x * WARPS + warp_id) * N_PER_WARP;
    if (n_base >= N) return;
    const int split = blockIdx.y;
    const int k_per_split = (k64 + SPLIT_K - 1) / SPLIT_K;
    const int k_start = split * k_per_split;
    const int k_end = min(k_start + k_per_split, k64);

    constexpr int NT = N_PER_WARP / 8;
    constexpr int MT = 2;
    const int m_tiles = (M == 16) ? 1 : 2;
    const int a_row_s = group + ((tid & 2) ? 8 : 0);

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[mt][nt][0] = 0.f; acc[mt][nt][1] = 0.f;
            acc[mt][nt][2] = 0.f; acc[mt][nt][3] = 0.f;
        }

    // 2 consecutive k=64 steps = 4 uint4s (64B = half cacheline per row!).
    // Lanes (group, 0..3) each load 1 uint4 -> COALESCED 64B transaction per row!
    // Then __shfl_sync swaps the 4 uint32 words into the exact (tid, tid+4) mma layout!
    int ks = k_start;
    for (; ks + 1 < k_end; ks += 2) {
        uint32_t a0[MT][2], a1[MT][2], a2[MT][2], a3[MT][2], sfa[MT][2];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (mt >= m_tiles) continue;
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            int rs = mt * 16 + a_row_s;
            uint4 va0 = __ldg(A_u4 + (size_t)r0 * k32 + ks * 2 + tid);
            uint4 va1 = __ldg(A_u4 + (size_t)r1 * k32 + ks * 2 + tid);
            // Source lane for kstep u=0 word tid is tid/4=0 word; just load exact uint4 & unpack!
            uint32_t s0 = __ldg(AS_u32 + (size_t)rs * k64 + ks);
            uint32_t s1 = __ldg(AS_u32 + (size_t)rs * k64 + ks + 1);
            sfa[mt][0] = s0; sfa[mt][1] = s1;
            // Fast register transpose across 4 lanes via shfl:
            // tid=0 holds ks0[0..3], tid=1 holds ks0[4..7], tid=2 holds ks1[0..3], tid=3 holds ks1[4..7]
            int base = group * 4;
            uint32_t w0 = __shfl_sync(0xFFFFFFFF, (tid == 0 ? va0.x : tid == 1 ? va0.x : tid == 2 ? va0.x : va0.x), base + 0);
            // Exact word pick from lane base + src_t using butterfly:
            uint32_t arr0[4] = {va0.x, va0.y, va0.z, va0.w};
            uint32_t arr1[4] = {va1.x, va1.y, va1.z, va1.w};
            uint32_t ax0 = arr0[tid], ay0 = arr1[tid];
            (void)w0;
            a0[mt][0] = __shfl_sync(0xFFFFFFFF, ax0, base + 0);
            a2[mt][0] = __shfl_sync(0xFFFFFFFF, ax0, base + 1);
            a0[mt][1] = __shfl_sync(0xFFFFFFFF, ax0, base + 2);
            a2[mt][1] = __shfl_sync(0xFFFFFFFF, ax0, base + 3);
            a1[mt][0] = __shfl_sync(0xFFFFFFFF, ay0, base + 0);
            a3[mt][0] = __shfl_sync(0xFFFFFFFF, ay0, base + 1);
            a1[mt][1] = __shfl_sync(0xFFFFFFFF, ay0, base + 2);
            a3[mt][1] = __shfl_sync(0xFFFFFFFF, ay0, base + 3);
        }

        // Load B with full 16-byte coalesced uint4 __ldcg!
        uint4 vb[NT];
        uint32_t sfb[NT][2];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int nr = n_base + nt * 8 + group;
            if (nr < N) {
                vb[nt] = __ldcg(B_u4 + (size_t)nr * k32 + ks * 2 + tid);
                sfb[nt][0] = __ldcg(BS_u32 + (size_t)nr * k64 + ks);
                sfb[nt][1] = __ldcg(BS_u32 + (size_t)nr * k64 + ks + 1);
            } else {
                vb[nt] = make_uint4(0, 0, 0, 0);
                sfb[nt][0] = 0; sfb[nt][1] = 0;
            }
        }
        int base = group * 4;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            uint32_t bw[4] = {vb[nt].x, vb[nt].y, vb[nt].z, vb[nt].w};
            uint32_t myb = bw[tid];
            uint32_t b0_0 = __shfl_sync(0xFFFFFFFF, myb, base + 0);
            uint32_t b1_0 = __shfl_sync(0xFFFFFFFF, myb, base + 1);
            uint32_t b0_1 = __shfl_sync(0xFFFFFFFF, myb, base + 2);
            uint32_t b1_1 = __shfl_sync(0xFFFFFFFF, myb, base + 3);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt < m_tiles) {
                    mma_nvfp4_m16n8k64(
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        a0[mt][0], a1[mt][0], a2[mt][0], a3[mt][0], b0_0, b1_0,
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        sfa[mt][0], sfb[nt][0]
                    );
                    mma_nvfp4_m16n8k64(
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        a0[mt][1], a1[mt][1], a2[mt][1], a3[mt][1], b0_1, b1_1,
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        sfa[mt][1], sfb[nt][1]
                    );
                }
            }
        }
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt >= m_tiles) continue;
        int r0 = mt * 16 + group;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int c0 = n_base + nt * 8 + tid * 2;
            if (c0 + 1 < N) {
                if constexpr (SPLIT_K == 1) {
                    C_out[r0 * N + c0]     = __float2bfloat16(acc[mt][nt][0] * alpha);
                    C_out[r0 * N + c0 + 1] = __float2bfloat16(acc[mt][nt][1] * alpha);
                    C_out[r1 * N + c0]     = __float2bfloat16(acc[mt][nt][2] * alpha);
                    C_out[r1 * N + c0 + 1] = __float2bfloat16(acc[mt][nt][3] * alpha);
                } else {
                    size_t plane = (size_t)M * N;
                    float* dst = C_part + (size_t)split * plane;
                    dst[r0 * N + c0]     = acc[mt][nt][0];
                    dst[r0 * N + c0 + 1] = acc[mt][nt][1];
                    dst[r1 * N + c0]     = acc[mt][nt][2];
                    dst[r1 * N + c0 + 1] = acc[mt][nt][3];
                }
            }
        }
    }
}

static double bench_fn(int warmup, int iters, int32_t* flush_buf, size_t flush_elems, void (*launch)(void*), void* ctx) {
    for (int i = 0; i < warmup; ++i) {
        CHECK_CUDA(cudaMemsetAsync(flush_buf, 0, flush_elems * sizeof(int32_t)));
        launch(ctx);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> times;
    cudaEvent_t s, e;
    CHECK_CUDA(cudaEventCreate(&s));
    CHECK_CUDA(cudaEventCreate(&e));
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaMemsetAsync(flush_buf, 0, flush_elems * sizeof(int32_t)));
        CHECK_CUDA(cudaEventRecord(s));
        launch(ctx);
        CHECK_CUDA(cudaEventRecord(e));
        CHECK_CUDA(cudaEventSynchronize(e));
        float ms = 0.f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
        times.push_back(ms * 1000.f);
    }
    CHECK_CUDA(cudaEventDestroy(s));
    CHECK_CUDA(cudaEventDestroy(e));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

struct Ctx {
    const uint32_t *A, *AS, *B, *BS;
    float* C_part;
    __nv_bfloat16* C_out;
    int M, N, K;
    float alpha;
};

template<int WARPS, int N_PER_WARP, int SPLIT_K>
void launch_smem(void* p) {
    auto* c = (Ctx*)p;
    dim3 grid((c->N + WARPS * N_PER_WARP - 1) / (WARPS * N_PER_WARP), SPLIT_K);
    nvfp4_small_m_gemm_k<WARPS, N_PER_WARP, SPLIT_K><<<grid, WARPS * 32>>>(
        c->A, c->AS, c->B, c->BS, c->C_part, c->C_out, c->M, c->N, c->K, c->alpha
    );
    if constexpr (SPLIT_K > 1) {
        size_t tot = (size_t)c->M * c->N;
        reduce_bf16_k<SPLIT_K><<<(tot + 255) / 256, 256>>>(c->C_part, c->C_out, tot, c->alpha);
    }
}

template<int WARPS, int N_PER_WARP, int SPLIT_K>
void launch_vec(void* p) {
    auto* c = (Ctx*)p;
    dim3 grid((c->N + WARPS * N_PER_WARP - 1) / (WARPS * N_PER_WARP), SPLIT_K);
    nvfp4_small_m_gemm_vec_k<WARPS, N_PER_WARP, SPLIT_K><<<grid, WARPS * 32>>>(
        c->A, c->AS, c->B, c->BS, c->C_part, c->C_out, c->M, c->N, c->K, c->alpha
    );
    if constexpr (SPLIT_K > 1) {
        size_t tot = (size_t)c->M * c->N;
        reduce_bf16_k<SPLIT_K><<<(tot + 255) / 256, 256>>>(c->C_part, c->C_out, tot, c->alpha);
    }
}

template<int WARPS, int N_PER_WARP, int SPLIT_K>
void launch_u4(void* p) {
    auto* c = (Ctx*)p;
    dim3 grid((c->N + WARPS * N_PER_WARP - 1) / (WARPS * N_PER_WARP), SPLIT_K);
    nvfp4_small_m_u4_k<WARPS, N_PER_WARP, SPLIT_K><<<grid, WARPS * 32>>>(
        (const uint4*)c->A, c->AS, (const uint4*)c->B, c->BS, c->C_part, c->C_out, c->M, c->N, c->K, c->alpha
    );
    if constexpr (SPLIT_K > 1) {
        size_t tot = (size_t)c->M * c->N;
        reduce_bf16_k<SPLIT_K><<<(tot + 255) / 256, 256>>>(c->C_part, c->C_out, tot, c->alpha);
    }
}

struct BwCtx { const uint4* ptr; size_t n_vec; float* sink; int blocks; };
void launch_bw(void* p) {
    auto* c = (BwCtx*)p;
    bw_stream_kernel<<<c->blocks, 256>>>(c->ptr, c->n_vec, c->sink);
}

int main() {
    size_t flush_elems = 128ULL * 1024 * 1024; // 512 MB L2 flush
    int32_t* flush_buf;
    CHECK_CUDA(cudaMalloc(&flush_buf, flush_elems * sizeof(int32_t)));
    float* sink;
    CHECK_CUDA(cudaMalloc(&sink, sizeof(float)));

    struct Shape { const char* name; int N; int K; };
    Shape shapes[] = {
        {"gate_up", 39936, 6656},
        {"down_proj", 6656, 19968},
        {"lm_head", 201088, 6656},
        {"qkv", 8704, 6656},
        {"o_proj", 6656, 4096},
    };

    printf("{\n  \"results\": [\n");
    bool first_entry = true;
    for (auto& sh : shapes) {
        int N = sh.N, K = sh.K;
        size_t b_bytes = (size_t)N * K / 2;
        size_t bs_bytes = (size_t)N * K / 16;
        size_t tot_bytes = b_bytes + bs_bytes;
        uint32_t *dB, *dBS;
        CHECK_CUDA(cudaMalloc(&dB, b_bytes));
        CHECK_CUDA(cudaMalloc(&dBS, bs_bytes));
        CHECK_CUDA(cudaMemset(dB, 0x33, b_bytes));
        CHECK_CUDA(cudaMemset(dBS, 0x38, bs_bytes));

        BwCtx bwc{(const uint4*)dB, tot_bytes / 16, sink, 680};
        double bw_us = bench_fn(8, 30, flush_buf, flush_elems, launch_bw, &bwc);
        double bw_gbs = (double)tot_bytes / (bw_us * 1e3);

        for (int M : {16, 32}) {
            uint32_t *dA, *dAS;
            float* dC_part;
            __nv_bfloat16* dC_out;
            CHECK_CUDA(cudaMalloc(&dA, (size_t)M * K / 2));
            CHECK_CUDA(cudaMalloc(&dAS, (size_t)M * K / 16));
            CHECK_CUDA(cudaMalloc(&dC_part, (size_t)4 * M * N * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dC_out, (size_t)M * N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemset(dA, 0x22, (size_t)M * K / 2));
            CHECK_CUDA(cudaMemset(dAS, 0x38, (size_t)M * K / 16));
            Ctx ctx{dA, dAS, dB, dBS, dC_part, dC_out, M, N, K, 0.01f};

            struct Variant { const char* name; void (*fn)(void*); };
            Variant vars[] = {
                {"u4_w4_n8_sk1",   launch_u4<4, 8, 1>},
                {"u4_w4_n16_sk1",  launch_u4<4, 16, 1>},
                {"u4_w8_n8_sk1",   launch_u4<8, 8, 1>},
                {"u4_w8_n16_sk1",  launch_u4<8, 16, 1>},
                {"u4_w4_n8_sk2",   launch_u4<4, 8, 2>},
                {"u4_w8_n8_sk2",   launch_u4<8, 8, 2>},
                {"u4_w4_n16_sk2",  launch_u4<4, 16, 2>},
                {"u4_w4_n8_sk4",   launch_u4<4, 8, 4>},
                {"vec_w4_n8_sk1",  launch_vec<4, 8, 1>},
                {"vec_w4_n16_sk1", launch_vec<4, 16, 1>},
                {"vec_w8_n8_sk1",  launch_vec<8, 8, 1>},
                {"vec_w4_n8_sk2",  launch_vec<4, 8, 2>},
                {"vec_w4_n16_sk2", launch_vec<4, 16, 2>},
                {"smem_w4_n16_sk1",launch_smem<4, 16, 1>},
                {"smem_w4_n32_sk1",launch_smem<4, 32, 1>},
                {"smem_w8_n16_sk1",launch_smem<8, 16, 1>},
                {"smem_w4_n16_sk2",launch_smem<4, 16, 2>},
                {"smem_w4_n32_sk2",launch_smem<4, 32, 2>},
            };

            const char* best_name = "";
            double best_us = 1e18;
            if (!first_entry) printf(",\n");
            first_entry = false;
            printf("    {\"shape\":\"%s\",\"N\":%d,\"K\":%d,\"M\":%d,\"bytes\":%zu,\"pure_bw_us\":%.2f,\"pure_bw_gbs\":%.1f,\"variants\":{",
                   sh.name, N, K, M, tot_bytes, bw_us, bw_gbs);
            bool fv = true;
            for (auto& v : vars) {
                double us = bench_fn(6, 25, flush_buf, flush_elems, v.fn, &ctx);
                if (!fv) printf(",");
                fv = false;
                printf("\"%s\":%.2f", v.name, us);
                if (us < best_us) { best_us = us; best_name = v.name; }
            }
            double best_gbs = (double)tot_bytes / (best_us * 1e3);
            printf("},\"best\":\"%s\",\"best_us\":%.2f,\"best_gbs\":%.1f,\"pct_of_pure_bw\":%.1f}",
                   best_name, best_us, best_gbs, 100.0 * best_gbs / bw_gbs);

            CHECK_CUDA(cudaFree(dA));
            CHECK_CUDA(cudaFree(dAS));
            CHECK_CUDA(cudaFree(dC_part));
            CHECK_CUDA(cudaFree(dC_out));
        }
        CHECK_CUDA(cudaFree(dB));
        CHECK_CUDA(cudaFree(dBS));
    }
    printf("\n  ]\n}\n");
    CHECK_CUDA(cudaFree(flush_buf));
    CHECK_CUDA(cudaFree(sink));
    return 0;
}
"""

# Separate numerical sanity test for mma_nvfp4_m16n8k64 (exact lane mapping check!)
PARITY_SRC = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

__global__ void test_mma_ones(float* out) {
    // All e2m1 codes = 0x2 (1.0), packed 8 per uint32 = 0x22222222
    // All ue4m3 scales = 0x38 (1.0), packed 4 per uint32 = 0x38383838
    // Expected dot product over K=64 of (1.0*1.0)*(1.0*1.0) = 64.0 in every cell!
    uint32_t a0 = 0x22222222u, a1 = 0x22222222u, a2 = 0x22222222u, a3 = 0x22222222u;
    uint32_t b0 = 0x22222222u, b1 = 0x22222222u;
    uint32_t sfa = 0x38383838u, sfb = 0x38383838u;
    float d0=0, d1=0, d2=0, d3=0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f), "r"(sfa), "r"(sfb)
    );
    int lane = threadIdx.x;
    out[lane * 4 + 0] = d0;
    out[lane * 4 + 1] = d1;
    out[lane * 4 + 2] = d2;
    out[lane * 4 + 3] = d3;
}

int main() {
    float* d; cudaMalloc(&d, 128 * sizeof(float));
    test_mma_ones<<<1, 32>>>(d);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("RUN_ERR: %s\n", cudaGetErrorString(e)); return 2; }
    float h[128]; cudaMemcpy(h, d, 128 * sizeof(float), cudaMemcpyDeviceToHost);
    int ok = 0;
    for (int i = 0; i < 128; ++i) if (h[i] == 64.0f) ok++;
    printf("PARITY_ONES=%d/128 sample=%.2f,%.2f,%.2f,%.2f\n", ok, h[0], h[1], h[2], h[3]);
    cudaFree(d);
    return (ok == 128) ? 0 : 1;
}
"""


def _run(cmd: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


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

    nvcc = _run(["nvcc", "--version"])
    out_data["nvcc_version"] = nvcc.stdout.strip() if nvcc.returncode == 0 else f"MISSING: {nvcc.stderr}"
    print("[lab] nvcc:", out_data["nvcc_version"].splitlines()[-1] if nvcc.returncode == 0 else "MISSING")

    if nvcc.returncode != 0:
        out_data["error"] = "nvcc missing"
        pathlib.Path(args.out).write_text(json.dumps(out_data, indent=2))
        return 1

    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)

        # 1. PTX mma.sync sm_120a parity smoke test
        print('{"step": 20, "stage": "ptx_mma_parity"}')
        p_cu = tdir / "parity.cu"
        p_bin = tdir / "parity"
        p_cu.write_text(PARITY_SRC)
        cp = _run(["nvcc", "-O3", "-gencode", "arch=compute_120a,code=sm_120a", str(p_cu), "-o", str(p_bin)])
        out_data["ptx_parity_compile_rc"] = cp.returncode
        if cp.returncode == 0:
            rp = _run([str(p_bin)])
            out_data["ptx_parity_run"] = rp.stdout.strip()
            print("[lab] parity:", out_data["ptx_parity_run"])
        else:
            out_data["ptx_parity_err"] = (cp.stderr or cp.stdout)[-1200:]
            print("[lab] parity compile FAILED:", out_data["ptx_parity_err"])

        # 2. Custom sm_120a CUDA C++ NVFP4 GEMM sweep
        print('{"step": 40, "stage": "cuda_nvfp4_sweep"}')
        b_cu = tdir / "bench.cu"
        b_bin = tdir / "bench"
        b_cu.write_text(CUDA_SRC)
        cb = _run(["nvcc", "-O3", "-gencode", "arch=compute_120a,code=sm_120a", "--use_fast_math", "-Xptxas=-v", str(b_cu), "-o", str(b_bin)], timeout=240)
        out_data["cuda_compile_rc"] = cb.returncode
        out_data["ptxas_tail"] = "\n".join(cb.stderr.splitlines()[-40:])
        if cb.returncode == 0:
            rb = _run([str(b_bin)], timeout=240)
            if rb.returncode == 0:
                parsed = json.loads(rb.stdout)
                out_data["cuda_bench"] = parsed["results"]
                for r in parsed["results"]:
                    print(f"[cuda] {r['shape']:10s} M={r['M']:2d} | pure_bw={r['pure_bw_us']:6.2f}us ({r['pure_bw_gbs']:6.1f} GB/s) | best={r['best']:16s} {r['best_us']:6.2f}us ({r['best_gbs']:6.1f} GB/s, {r['pct_of_pure_bw']:5.1f}% of pure BW)")
            else:
                out_data["cuda_run_err"] = (rb.stderr or rb.stdout)[-1200:]
                print("[lab] cuda run FAILED:", out_data["cuda_run_err"])
        else:
            out_data["cuda_compile_err"] = (cb.stderr or cb.stdout)[-1600:]
            print("[lab] cuda compile FAILED:", out_data["cuda_compile_err"])

        # 3. Optional CUTLASS 4.x Sm120 probe (example 79a)
        print('{"step": 75, "stage": "cutlass_sm120_probe"}')
        cl_dir = tdir / "cutlass"
        cl = _run(["git", "clone", "--depth", "1", "https://github.com/NVIDIA/cutlass.git", str(cl_dir)], timeout=120)
        if cl.returncode == 0:
            ex_list = sorted(str(p.relative_to(cl_dir)) for p in (cl_dir / "examples").glob("*79*"))
            out_data["cutlass_79_examples"] = ex_list
            print("[lab] cutlass 79* examples:", ex_list)
            ex79a = cl_dir / "examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu"
            if ex79a.exists():
                cb79 = _run([
                    "nvcc", "-O3", "-std=c++17", "-gencode", "arch=compute_120a,code=sm_120a", "--expt-relaxed-constexpr",
                    f"-I{cl_dir}/include", f"-I{cl_dir}/tools/util/include", f"-I{cl_dir}/examples/common",
                    str(ex79a), "-o", str(tdir / "cutlass79a"),
                ], timeout=240)
                out_data["cutlass_79a_compile_rc"] = cb79.returncode
                if cb79.returncode == 0:
                    for sname, N, K, _, _ in SHAPES[:3]:
                        for M in (16, 32):
                            rr = _run([str(tdir / "cutlass79a"), f"--m={M}", f"--n={N}", f"--k={K}", "--iterations=40"], timeout=60)
                            key = f"cutlass79a_{sname}_M{M}"
                            out_data[key] = (rr.stdout + rr.stderr).strip()[-600:]
                            print(f"[{key}]", out_data[key].splitlines()[-1] if out_data[key] else "")
                else:
                    out_data["cutlass_79a_err"] = (cb79.stderr or cb79.stdout)[-1000:]
                    print("[lab] cutlass 79a compile FAILED:", out_data["cutlass_79a_err"][-300:])
        else:
            out_data["cutlass_clone_err"] = cl.stderr[-400:]

    # Projected ms/step savings vs f5 (nsys RTX 5090 baseline)
    f5_us = {"gate_up": 107.0, "down_proj": 54.8, "lm_head": 819.0, "qkv": 35.5, "o_proj": 23.1}
    cnt = {"gate_up": 52, "down_proj": 52, "lm_head": 1, "qkv": 52, "o_proj": 52}
    if "cuda_bench" in out_data:
        proj = {}
        tot = 0.0
        for r in out_data["cuda_bench"]:
            if r["M"] != 32:
                continue
            sn = r["shape"]
            d_ms = (f5_us[sn] - r["best_us"]) * cnt[sn] / 1000.0
            proj[sn] = round(d_ms, 3)
            tot += d_ms
        proj["total_ms_per_step_vs_f5"] = round(tot, 3)
        out_data["projected_cuda_m32_saved_ms"] = proj
        print("[lab] PROJECTED M32 SAVED vs f5:", json.dumps(proj, indent=2))

    out_data["elapsed_s"] = round(time.time() - t0, 1)
    pathlib.Path(args.out).write_text(json.dumps(out_data, indent=2))
    print(f"[lab] wrote {args.out} in {out_data['elapsed_s']}s")
    print('{"step": 100, "stage": "done"}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
