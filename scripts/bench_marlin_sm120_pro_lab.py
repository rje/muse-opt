#!/usr/bin/env python3
"""Marlin-Sm120 Pro production-ABI lab (RTX 5090 / sm_120a).

Finalizes the exact kernel ABI before building workers/c21 (libaoti_cuda_shims.so):
  1. BK=64 vs BK=128 (2x fewer __syncthreads barriers) + float4 vectorized
     deterministic L2 Split-K epilogue (cache-line padded self-resetting locks).
  2. Fused Marlin-Sm120 W4A4 gate_up + SwiGLU -> NVFP4 epilogue (SPLIT_K=1):
     - Interleaved (gate[d..d+15], up[d..d+15]) warp-chunks (nr=0 gate, nr=1 up)
     - 4-lane quad __shfl_xor_sync block-16 amax, zero smem, zero intermediate BF16!
     - Strict parity check vs PyTorch silu(gate)*up -> NVFP4 ref.
  3. Multi-M via blockIdx.z (M = 1, 16, 32, 64, 4096) reading the EXACT same
     B_pack / S_pack weights (zero weight duplication) + prefill TFLOPS check.
  4. Full-cost activation quantization kernels (`bf16_to_fp8_rowwise` and
     `bf16_to_nvfp4_block16`) measured at M = 1, 16, 32, 64, 4096 and included
     in projected net ms/step savings vs v1.3 (`f5`).

Always compiled with `-gencode arch=compute_120a,code=sm_120a`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import torch

HBM_PEAK_GBS = 1792.0

# (name, N, K, count_per_step, f5_us_avg_m16, f5_us_avg_m32)
SHAPES = [
    ("gate_up", 39936, 6656, 52, 107.0, 107.0),
    ("down_proj", 6656, 19968, 52, 71.2, 71.2),
    ("qkv", 8704, 6656, 52, 35.5, 35.5),
    ("o_proj", 6656, 4096, 52, 23.1, 23.1),
    ("lm_head", 201088, 6656, 1, 528.4, 819.0),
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
#include <type_traits>

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(2); \
    } \
} while(0)

// ---------------- PTX helpers (sm_120a) ----------------
__device__ __forceinline__ uint32_t cvt_e2m1x2_to_f16x2_u32(uint32_t byte_val) {
    uint32_t h2;
    asm volatile("{ .reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b; }\n"
                 : "=r"(h2) : "r"(byte_val));
    return h2;
}
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2_u32(uint32_t two_bytes) {
    uint32_t h2;
    asm volatile("{ .reg .b16 b; cvt.u16.u32 b, %1; cvt.rn.f16x2.e4m3x2 %0, b; }\n"
                 : "=r"(h2) : "r"(two_bytes));
    return h2;
}
__device__ __forceinline__ uint16_t cvt_f16x2_to_e4m3x2(uint32_t h2) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(out) : "r"(h2));
    return out;
}
__device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float a, float b) {
    uint32_t out;
    asm volatile("{\n.reg .b8 r;\ncvt.rn.satfinite.e2m1x2.f32 r, %2, %1;\ncvt.u32.u8 %0, r;\n}\n"
                 : "=r"(out) : "f"(a), "f"(b));
    return (uint8_t)(out & 0xFFu);
}
__device__ __forceinline__ uint8_t f32_to_ue4m3(float x) {
    __nv_fp8_e4m3 f(fminf(fmaxf(x, 0.0f), 448.0f));
    return (uint8_t)(f.__x & 0x7Fu);
}
__device__ __forceinline__ float ue4m3_to_f32(uint8_t u) {
    __nv_fp8_e4m3 f;
    f.__x = (uint8_t)(u & 0x7Fu);
    return (float)f;
}
__device__ __forceinline__ __half2 h2_mul(uint32_t a, __half2 b) {
    return __hmul2(*reinterpret_cast<const __half2*>(&a), b);
}
__device__ __forceinline__ void cp_async_16B_L2(void* smem_dst, const void* gmem_src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src));
}
__device__ __forceinline__ void cp_async_16B(void* smem_dst, const void* gmem_src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template<int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void mma_e4m3_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb));
}

// ---------------- Utility kernels ----------------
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

// ---------------- Activation quantization kernels (full-cost accounting) ----------------
// One block per row: BF16 [M, K] -> FP8 e4m3 [M, K] + float scale [M]
__global__ void bf16_to_fp8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_fp8_e4m3* __restrict__ out,
    float* __restrict__ row_sc,
    int M, int K
) {
    int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* row_in = in + (size_t)m * K;
    __nv_fp8_e4m3* row_out = out + (size_t)m * K;
    int n_vec = K >> 3; // 8 bf16 per uint4
    float amax = 0.0f;
    for (int idx = threadIdx.x; idx < n_vec; idx += blockDim.x) {
        uint4 v = reinterpret_cast<const uint4*>(row_in)[idx];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    // Warp + block reduce
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    __shared__ float smem_max[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem_max[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0) smem_max[0] = fmaxf(v, 1e-12f);
    }
    __syncthreads();
    float sc = smem_max[0] / 240.0f;
    float inv_sc = 240.0f / smem_max[0];
    if (threadIdx.x == 0) row_sc[m] = sc;

    for (int idx = threadIdx.x; idx < n_vec; idx += blockDim.x) {
        uint4 v = reinterpret_cast<const uint4*>(row_in)[idx];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        uint8_t packed[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            __nv_fp8x2_e4m3 q(make_float2(f.x * inv_sc, f.y * inv_sc));
            uint16_t raw = q.__x;
            packed[j * 2 + 0] = (uint8_t)(raw & 0xFFu);
            packed[j * 2 + 1] = (uint8_t)(raw >> 8);
        }
        *reinterpret_cast<uint2*>(row_out + idx * 8) = *reinterpret_cast<const uint2*>(packed);
    }
}

// Each thread quantizes 1 block of 16 BF16 elements -> 8 packed e2m1 bytes + 1 ue4m3 scale
__global__ void bf16_to_nvfp4_block16_kernel(
    const __nv_bfloat16* __restrict__ in,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    float act_gs,
    int total_blocks
) {
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    if (bid >= total_blocks) return;
    const uint4* src = reinterpret_cast<const uint4*>(in + (size_t)bid * 16);
    uint4 v0 = src[0], v1 = src[1];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    float f[16];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 p0 = __bfloat1622float2(b0[j]);
        float2 p1 = __bfloat1622float2(b1[j]);
        f[j * 2 + 0] = p0.x; f[j * 2 + 1] = p0.y;
        f[8 + j * 2 + 0] = p1.x; f[8 + j * 2 + 1] = p1.y;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
    }
    uint8_t sc_u8 = f32_to_ue4m3((amax * (1.0f / 6.0f)) * act_gs);
    float sc_f = ue4m3_to_f32(sc_u8);
    float inv_sc = (sc_f > 0.0f) ? (act_gs / sc_f) : 0.0f;
    uint8_t p8[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p8[j] = cvt_f32x2_to_e2m1x2(f[j * 2 + 0] * inv_sc, f[j * 2 + 1] * inv_sc);
    }
    *reinterpret_cast<uint2*>(out_fp4 + (size_t)bid * 8) = *reinterpret_cast<const uint2*>(p8);
    out_sc[bid] = sc_u8;
}

// ---------------- Vectorized L2 Split-K epilogue (float4 reduction!) ----------------
template<int M_TILES, int WARPS, int N_REPS, int SPLIT_K>
__device__ __forceinline__ void marlin_epilogue_f4(
    float acc[N_REPS][2][M_TILES][4],
    const float* __restrict__ A_sc,
    float* __restrict__ workspace,  // [grid_m, grid_n, SPLIT_K, M_MAX, BN]
    int* __restrict__ locks,        // [grid_m, grid_n * 32]
    __nv_bfloat16* __restrict__ C_out,
    int m_tile_idx, int n_tile_idx, int k_split_idx,
    int M, int N, float global_scale,
    int warp_id, int lane
) {
    constexpr int M_MAX = M_TILES * 16;
    constexpr int BN = WARPS * N_REPS * 16;
    int group = lane >> 2;
    int tid = lane & 3;
    int m_base = m_tile_idx * M_MAX;
    int n_base = n_tile_idx * BN;
    int tile_linear = m_tile_idx * gridDim.x + n_tile_idx;

    if constexpr (SPLIT_K == 1) {
        #pragma unroll
        for (int nr = 0; nr < N_REPS; ++nr) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int col = n_base + (warp_id * N_REPS + nr) * 16 + nt * 8 + tid * 2;
                if (col < N) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        int r0 = m_base + mt * 16 + group;
                        int r1 = r0 + 8;
                        float s0 = (A_sc && r0 < M ? A_sc[r0] : 1.0f) * global_scale;
                        float s1 = (A_sc && r1 < M ? A_sc[r1] : 1.0f) * global_scale;
                        if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(C_out + (size_t)r0 * N + col) = __floats2bfloat162_rn(acc[nr][nt][mt][0] * s0, acc[nr][nt][mt][1] * s0);
                        if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(C_out + (size_t)r1 * N + col) = __floats2bfloat162_rn(acc[nr][nt][mt][2] * s1, acc[nr][nt][mt][3] * s1);
                    }
                }
            }
        }
    } else {
        float* ws_base = workspace + (size_t)tile_linear * SPLIT_K * M_MAX * BN;
        float* ws_slice = ws_base + (size_t)k_split_idx * M_MAX * BN;
        #pragma unroll
        for (int nr = 0; nr < N_REPS; ++nr) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int c_loc = (warp_id * N_REPS + nr) * 16 + nt * 8 + tid * 2;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int r0 = mt * 16 + group;
                    int r1 = r0 + 8;
                    *reinterpret_cast<float2*>(ws_slice + r0 * BN + c_loc) = make_float2(acc[nr][nt][mt][0], acc[nr][nt][mt][1]);
                    *reinterpret_cast<float2*>(ws_slice + r1 * BN + c_loc) = make_float2(acc[nr][nt][mt][2], acc[nr][nt][mt][3]);
                }
            }
        }
        __syncthreads();
        __threadfence();

        __shared__ int is_last;
        if (threadIdx.x == 0) {
            int old = atomicAdd(&locks[tile_linear * 32], 1);
            is_last = (old == SPLIT_K - 1) ? 1 : 0;
        }
        __syncthreads();
        if (!is_last) return;

        // Vectorized float4 reduction across SPLIT_K slices from L2
        int total_f4 = (M_MAX * BN) >> 2;
        for (int idx = threadIdx.x; idx < total_f4; idx += WARPS * 32) {
            int elem = idx << 2;
            int r_loc = elem / BN;
            int c_loc = elem - r_loc * BN;
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int sk = 0; sk < SPLIT_K; ++sk) {
                float4 p = *reinterpret_cast<const float4*>(ws_base + (size_t)sk * M_MAX * BN + elem);
                sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
            }
            int r = m_base + r_loc;
            int col = n_base + c_loc;
            if (r < M && col < N) {
                float sc = (A_sc ? A_sc[r] : 1.0f) * global_scale;
                __nv_bfloat162 v0 = __floats2bfloat162_rn(sum.x * sc, sum.y * sc);
                __nv_bfloat162 v1 = __floats2bfloat162_rn(sum.z * sc, sum.w * sc);
                uint2 packed{ *reinterpret_cast<uint32_t*>(&v0), *reinterpret_cast<uint32_t*>(&v1) };
                *reinterpret_cast<uint2*>(C_out + (size_t)r * N + col) = packed;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) locks[tile_linear * 32] = 0;
    }
}

// ---------------- Kernel 1: Marlin-Sm120 W4A4 (BK_STEPS=1 -> BK=64, BK_STEPS=2 -> BK=128) ----------------
template<int M_TILES, int WARPS, int N_REPS, int BK_STEPS, int STAGES, int SPLIT_K>
__global__ void __launch_bounds__(WARPS * 32)
marlin_w4a4_pro_kernel(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ A_sc,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    float* __restrict__ workspace,
    int* __restrict__ locks,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K,
    float global_scale
) {
    constexpr int M_MAX = M_TILES * 16;
    constexpr int BN_WARPS = WARPS * N_REPS;
    constexpr int A_VEC_PER_K64 = (M_MAX * 32) / 16;
    constexpr int AS_VEC_PER_K64 = (M_MAX * 4 + 15) / 16;
    constexpr int B_VEC_PER_K64 = BN_WARPS * 32;
    constexpr int S_VEC_PER_K64 = BN_WARPS * 4;

    constexpr int A_VEC_STG = A_VEC_PER_K64 * BK_STEPS;
    constexpr int AS_VEC_STG = AS_VEC_PER_K64 * BK_STEPS;
    constexpr int B_VEC_STG = B_VEC_PER_K64 * BK_STEPS;
    constexpr int S_VEC_STG = S_VEC_PER_K64 * BK_STEPS;

    extern __shared__ uint4 smem[];
    uint4* sA = smem;
    uint4* sAS = sA + STAGES * A_VEC_STG;
    uint4* sB = sAS + STAGES * AS_VEC_STG;
    uint4* sS = sB + STAGES * B_VEC_STG;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group = lane >> 2;
    int tid = lane & 3;
    int n_tile_idx = blockIdx.x;
    int k_split_idx = blockIdx.y;
    int m_tile_idx = blockIdx.z;
    int m_base = m_tile_idx * M_MAX;

    int k64_total = K >> 6;
    int k_groups = (k64_total + BK_STEPS - 1) / BK_STEPS;
    int kg_per_split = (k_groups + SPLIT_K - 1) / SPLIT_K;
    int kg_start = k_split_idx * kg_per_split;
    int kg_end = min(k_groups, kg_start + kg_per_split);

    const uint4* B_base = B_pack + (size_t)n_tile_idx * k64_total * B_VEC_PER_K64;
    const uint4* S_base = S_pack + (size_t)n_tile_idx * k64_total * S_VEC_PER_K64;
    int a_row_bytes = K >> 1;
    int as_row_bytes = K >> 4;

    auto issue_stage = [&](int kg, int st) {
        if (kg >= kg_end) return;
        uint4* dstA = sA + st * A_VEC_STG;
        uint4* dstAS = sAS + st * AS_VEC_STG;
        uint4* dstB = sB + st * B_VEC_STG;
        uint4* dstS = sS + st * S_VEC_STG;
        #pragma unroll
        for (int bks = 0; bks < BK_STEPS; ++bks) {
            int kt = kg * BK_STEPS + bks;
            if (kt >= k64_total) continue;
            uint4* dA = dstA + bks * A_VEC_PER_K64;
            uint32_t* dAS = reinterpret_cast<uint32_t*>(dstAS + bks * AS_VEC_PER_K64);
            uint4* dB = dstB + bks * B_VEC_PER_K64;
            uint4* dS = dstS + bks * S_VEC_PER_K64;
            #pragma unroll
            for (int idx = threadIdx.x; idx < A_VEC_PER_K64; idx += WARPS * 32) {
                int r_loc = idx >> 1;
                int half = (idx & 1) << 4;
                int r = m_base + r_loc;
                if (r < M) cp_async_16B(dA + idx, A_fp4 + (size_t)r * a_row_bytes + kt * 32 + half);
            }
            if (threadIdx.x < M_MAX) {
                int r = m_base + threadIdx.x;
                dAS[threadIdx.x] = (r < M) ? *reinterpret_cast<const uint32_t*>(A_sc + (size_t)r * as_row_bytes + kt * 4) : 0u;
            }
            const uint4* gB = B_base + (size_t)kt * B_VEC_PER_K64;
            #pragma unroll
            for (int nr = 0; nr < N_REPS; ++nr) {
                int idx = (warp_id * N_REPS + nr) * 32 + lane;
                cp_async_16B_L2(dB + idx, gB + idx);
            }
            const uint4* gS = S_base + (size_t)kt * S_VEC_PER_K64;
            if (threadIdx.x < S_VEC_PER_K64) cp_async_16B_L2(dS + threadIdx.x, gS + threadIdx.x);
        }
    };

    float acc[N_REPS][2][M_TILES][4];
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[nr][nt][mt][i] = 0.0f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue_stage(kg_start + s, s);
        cp_async_commit();
    }

    int n_iters = kg_end - kg_start;
    for (int it = 0; it < n_iters; ++it) {
        int cur_s = it % STAGES;
        issue_stage(kg_start + it + (STAGES - 1), (it + STAGES - 1) % STAGES);
        cp_async_commit();
        cp_async_wait<STAGES - 1>();
        __syncthreads();

        #pragma unroll
        for (int bks = 0; bks < BK_STEPS; ++bks) {
            int kt = (kg_start + it) * BK_STEPS + bks;
            if (kt >= k64_total) continue;
            const uint32_t* curA = reinterpret_cast<const uint32_t*>(sA + cur_s * A_VEC_STG + bks * A_VEC_PER_K64);
            const uint32_t* curAS = reinterpret_cast<const uint32_t*>(sAS + cur_s * AS_VEC_STG + bks * AS_VEC_PER_K64);
            const uint4* curB = sB + cur_s * B_VEC_STG + bks * B_VEC_PER_K64;
            const uint32_t* curS = reinterpret_cast<const uint32_t*>(sS + cur_s * S_VEC_STG + bks * S_VEC_PER_K64);

            uint32_t a_f[M_TILES][4];
            uint32_t sfa[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int r0 = mt * 16 + group;
                int r1 = r0 + 8;
                a_f[mt][0] = curA[r0 * 8 + tid];
                a_f[mt][1] = curA[r1 * 8 + tid];
                a_f[mt][2] = curA[r0 * 8 + tid + 4];
                a_f[mt][3] = curA[r1 * 8 + tid + 4];
                sfa[mt] = curAS[(tid & 1) ? r1 : r0];
            }
            #pragma unroll
            for (int nr = 0; nr < N_REPS; ++nr) {
                int wc = warp_id * N_REPS + nr;
                uint4 bv = curB[wc * 32 + lane];
                uint32_t sfb0 = curS[wc * 16 + group];
                uint32_t sfb1 = curS[wc * 16 + 8 + group];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    mma_nvfp4_m16n8k64(
                        acc[nr][0][mt][0], acc[nr][0][mt][1], acc[nr][0][mt][2], acc[nr][0][mt][3],
                        a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3], bv.x, bv.y, sfa[mt], sfb0);
                    mma_nvfp4_m16n8k64(
                        acc[nr][1][mt][0], acc[nr][1][mt][1], acc[nr][1][mt][2], acc[nr][1][mt][3],
                        a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3], bv.z, bv.w, sfa[mt], sfb1);
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    marlin_epilogue_f4<M_TILES, WARPS, N_REPS, SPLIT_K>(
        acc, nullptr, workspace, locks, C_out, m_tile_idx, n_tile_idx, k_split_idx, M, N, global_scale, warp_id, lane);
}

// ---------------- Kernel 2: Fused Marlin-Sm120 W4A4 gate_up + SwiGLU -> NVFP4! ----------------
// Weight is interleaved per warp-chunk: N_REPS = 2 -> nr=0 holds gate[d..d+15], nr=1 holds up[d..d+15]!
// Output: out_fp4 [M, N_OUT/2], out_sc [M, N_OUT/16], where N_OUT = N/2 (19968).
template<int M_TILES, int WARPS, int STAGES>
__global__ void __launch_bounds__(WARPS * 32)
marlin_w4a4_gate_up_swiglu_nvfp4_kernel(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ A_sc,
    const uint4* __restrict__ B_pack,   // interleaved [grid_n, k64, WARPS*2, 32] (gate, up per warp!)
    const uint4* __restrict__ S_pack,
    uint8_t* __restrict__ out_fp4,      // [M, N_OUT/2]
    uint8_t* __restrict__ out_sc,       // [M, N_OUT/16]
    int M, int N_OUT, int K,
    float global_scale,                 // (a_gs * w_gs_pts) applied before SwiGLU
    float act_gs                        // static NVFP4 activation scale for downstream down_proj
) {
    constexpr int N_REPS = 2;
    constexpr int M_MAX = M_TILES * 16;
    constexpr int BN_WARPS = WARPS * N_REPS;
    constexpr int A_VEC_STG = (M_MAX * 32) / 16;
    constexpr int AS_VEC_STG = (M_MAX * 4 + 15) / 16;
    constexpr int B_VEC_STG = BN_WARPS * 32;
    constexpr int S_VEC_STG = BN_WARPS * 4;

    extern __shared__ uint4 smem[];
    uint4* sA = smem;
    uint4* sAS = sA + STAGES * A_VEC_STG;
    uint4* sB = sAS + STAGES * AS_VEC_STG;
    uint4* sS = sB + STAGES * B_VEC_STG;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group = lane >> 2;
    int tid = lane & 3;
    int d_tile_idx = blockIdx.x;  // each CTA produces WARPS * 16 SwiGLU outputs!
    int m_tile_idx = blockIdx.z;
    int m_base = m_tile_idx * M_MAX;

    int k64_total = K >> 6;
    const uint4* B_base = B_pack + (size_t)d_tile_idx * k64_total * B_VEC_STG;
    const uint4* S_base = S_pack + (size_t)d_tile_idx * k64_total * S_VEC_STG;
    int a_row_bytes = K >> 1;
    int as_row_bytes = K >> 4;

    auto issue_stage = [&](int kt, int st) {
        if (kt >= k64_total) return;
        uint4* dstA = sA + st * A_VEC_STG;
        uint32_t* dstAS = reinterpret_cast<uint32_t*>(sAS + st * AS_VEC_STG);
        uint4* dstB = sB + st * B_VEC_STG;
        uint4* dstS = sS + st * S_VEC_STG;
        #pragma unroll
        for (int idx = threadIdx.x; idx < A_VEC_STG; idx += WARPS * 32) {
            int r_loc = idx >> 1;
            int half = (idx & 1) << 4;
            int r = m_base + r_loc;
            if (r < M) cp_async_16B(dstA + idx, A_fp4 + (size_t)r * a_row_bytes + kt * 32 + half);
        }
        if (threadIdx.x < M_MAX) {
            int r = m_base + threadIdx.x;
            dstAS[threadIdx.x] = (r < M) ? *reinterpret_cast<const uint32_t*>(A_sc + (size_t)r * as_row_bytes + kt * 4) : 0u;
        }
        const uint4* gB = B_base + (size_t)kt * B_VEC_STG;
        #pragma unroll
        for (int nr = 0; nr < N_REPS; ++nr) {
            int idx = (warp_id * N_REPS + nr) * 32 + lane;
            cp_async_16B_L2(dstB + idx, gB + idx);
        }
        const uint4* gS = S_base + (size_t)kt * S_VEC_STG;
        if (threadIdx.x < S_VEC_STG) cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
    };

    float acc[2][2][M_TILES][4];
    #pragma unroll
    for (int nr = 0; nr < 2; ++nr)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[nr][nt][mt][i] = 0.0f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue_stage(s, s);
        cp_async_commit();
    }
    for (int it = 0; it < k64_total; ++it) {
        int cur_s = it % STAGES;
        issue_stage(it + (STAGES - 1), (it + STAGES - 1) % STAGES);
        cp_async_commit();
        cp_async_wait<STAGES - 1>();
        __syncthreads();

        const uint32_t* curA = reinterpret_cast<const uint32_t*>(sA + cur_s * A_VEC_STG);
        const uint32_t* curAS = reinterpret_cast<const uint32_t*>(sAS + cur_s * AS_VEC_STG);
        const uint4* curB = sB + cur_s * B_VEC_STG;
        const uint32_t* curS = reinterpret_cast<const uint32_t*>(sS + cur_s * S_VEC_STG);

        uint32_t a_f[M_TILES][4];
        uint32_t sfa[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            a_f[mt][0] = curA[r0 * 8 + tid];
            a_f[mt][1] = curA[r1 * 8 + tid];
            a_f[mt][2] = curA[r0 * 8 + tid + 4];
            a_f[mt][3] = curA[r1 * 8 + tid + 4];
            sfa[mt] = curAS[(tid & 1) ? r1 : r0];
        }
        #pragma unroll
        for (int nr = 0; nr < 2; ++nr) {
            int wc = warp_id * 2 + nr;
            uint4 bv = curB[wc * 32 + lane];
            uint32_t sfb0 = curS[wc * 16 + group];
            uint32_t sfb1 = curS[wc * 16 + 8 + group];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                mma_nvfp4_m16n8k64(
                    acc[nr][0][mt][0], acc[nr][0][mt][1], acc[nr][0][mt][2], acc[nr][0][mt][3],
                    a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3], bv.x, bv.y, sfa[mt], sfb0);
                mma_nvfp4_m16n8k64(
                    acc[nr][1][mt][0], acc[nr][1][mt][1], acc[nr][1][mt][2], acc[nr][1][mt][3],
                    a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3], bv.z, bv.w, sfa[mt], sfb1);
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    // Fused SwiGLU + block-16 NVFP4 quantization in registers (zero smem, zero intermediate BF16!)
    // nr=0 is gate, nr=1 is up. Quad (tid=0..3) within each group owns exactly 16 consecutive output cols!
    int d_base = (d_tile_idx * WARPS + warp_id) * 16;
    int out_fp4_stride = N_OUT >> 1;
    int out_sc_stride = N_OUT >> 4;
    auto silu = [](float x) -> float { return x / (1.0f + __expf(-x)); };

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            int r = m_base + mt * 16 + group + rh * 8;
            float v0 = silu(acc[0][0][mt][rh * 2 + 0] * global_scale) * (acc[1][0][mt][rh * 2 + 0] * global_scale);
            float v1 = silu(acc[0][0][mt][rh * 2 + 1] * global_scale) * (acc[1][0][mt][rh * 2 + 1] * global_scale);
            float v2 = silu(acc[0][1][mt][rh * 2 + 0] * global_scale) * (acc[1][1][mt][rh * 2 + 0] * global_scale);
            float v3 = silu(acc[0][1][mt][rh * 2 + 1] * global_scale) * (acc[1][1][mt][rh * 2 + 1] * global_scale);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            uint8_t sc_u8 = f32_to_ue4m3((amax * (1.0f / 6.0f)) * act_gs);
            float sc_f = ue4m3_to_f32(sc_u8);
            float inv_sc = (sc_f > 0.0f) ? (act_gs / sc_f) : 0.0f;
            if (r < M) {
                out_fp4[(size_t)r * out_fp4_stride + (d_base >> 1) + tid]     = cvt_f32x2_to_e2m1x2(v0 * inv_sc, v1 * inv_sc);
                out_fp4[(size_t)r * out_fp4_stride + (d_base >> 1) + 4 + tid] = cvt_f32x2_to_e2m1x2(v2 * inv_sc, v3 * inv_sc);
                if (tid == 0) out_sc[(size_t)r * out_sc_stride + (d_base >> 4)] = sc_u8;
            }
        }
    }
}

// ---------------- Kernel 3: Marlin-Sm120 W4A8 (FP8 Tensor Core, multi-M + float4 Split-K) ----------------
template<int M_TILES, int WARPS, int N_REPS, int BK_STEPS, int STAGES, int SPLIT_K>
__global__ void __launch_bounds__(WARPS * 32)
marlin_w4a8_pro_kernel(
    const __nv_fp8_e4m3* __restrict__ A_fp8,
    const float* __restrict__ A_sc,
    const uint4* __restrict__ B_pack,
    const uint4* __restrict__ S_pack,
    float* __restrict__ workspace,
    int* __restrict__ locks,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K,
    float global_scale
) {
    constexpr int M_MAX = M_TILES * 16;
    constexpr int BN_WARPS = WARPS * N_REPS;
    constexpr int A_VEC_PER_K64 = (M_MAX * 64) / 16;
    constexpr int B_VEC_PER_K64 = BN_WARPS * 32;
    constexpr int S_VEC_PER_K64 = BN_WARPS * 4;
    constexpr int A_VEC_STG = A_VEC_PER_K64 * BK_STEPS;
    constexpr int B_VEC_STG = B_VEC_PER_K64 * BK_STEPS;
    constexpr int S_VEC_STG = S_VEC_PER_K64 * BK_STEPS;

    extern __shared__ uint4 smem[];
    uint4* sA = smem;
    uint4* sB = sA + STAGES * A_VEC_STG;
    uint4* sS = sB + STAGES * B_VEC_STG;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group = lane >> 2;
    int tid = lane & 3;
    int n_tile_idx = blockIdx.x;
    int k_split_idx = blockIdx.y;
    int m_tile_idx = blockIdx.z;
    int m_base = m_tile_idx * M_MAX;

    int k64_total = K >> 6;
    int k_groups = (k64_total + BK_STEPS - 1) / BK_STEPS;
    int kg_per_split = (k_groups + SPLIT_K - 1) / SPLIT_K;
    int kg_start = k_split_idx * kg_per_split;
    int kg_end = min(k_groups, kg_start + kg_per_split);

    const uint4* B_base = B_pack + (size_t)n_tile_idx * k64_total * B_VEC_PER_K64;
    const uint4* S_base = S_pack + (size_t)n_tile_idx * k64_total * S_VEC_PER_K64;

    auto issue_stage = [&](int kg, int st) {
        if (kg >= kg_end) return;
        uint4* dstA = sA + st * A_VEC_STG;
        uint4* dstB = sB + st * B_VEC_STG;
        uint4* dstS = sS + st * S_VEC_STG;
        #pragma unroll
        for (int bks = 0; bks < BK_STEPS; ++bks) {
            int kt = kg * BK_STEPS + bks;
            if (kt >= k64_total) continue;
            uint4* dA = dstA + bks * A_VEC_PER_K64;
            uint4* dB = dstB + bks * B_VEC_PER_K64;
            uint4* dS = dstS + bks * S_VEC_PER_K64;
            int k0 = kt * 64;
            #pragma unroll
            for (int idx = threadIdx.x; idx < A_VEC_PER_K64; idx += WARPS * 32) {
                int r_loc = idx >> 2;
                int c = (idx & 3) << 4;
                int r = m_base + r_loc;
                if (r < M) cp_async_16B(dA + idx, A_fp8 + (size_t)r * K + k0 + c);
            }
            const uint4* gB = B_base + (size_t)kt * B_VEC_PER_K64;
            #pragma unroll
            for (int nr = 0; nr < N_REPS; ++nr) {
                int idx = (warp_id * N_REPS + nr) * 32 + lane;
                cp_async_16B_L2(dB + idx, gB + idx);
            }
            const uint4* gS = S_base + (size_t)kt * S_VEC_PER_K64;
            if (threadIdx.x < S_VEC_PER_K64) cp_async_16B_L2(dS + threadIdx.x, gS + threadIdx.x);
        }
    };

    float acc[N_REPS][2][M_TILES][4];
    #pragma unroll
    for (int nr = 0; nr < N_REPS; ++nr)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[nr][nt][mt][i] = 0.0f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue_stage(kg_start + s, s);
        cp_async_commit();
    }
    int n_iters = kg_end - kg_start;
    for (int it = 0; it < n_iters; ++it) {
        int cur_s = it % STAGES;
        issue_stage(kg_start + it + (STAGES - 1), (it + STAGES - 1) % STAGES);
        cp_async_commit();
        cp_async_wait<STAGES - 1>();
        __syncthreads();

        #pragma unroll
        for (int bks = 0; bks < BK_STEPS; ++bks) {
            int kt = (kg_start + it) * BK_STEPS + bks;
            if (kt >= k64_total) continue;
            const __nv_fp8_e4m3* curA = reinterpret_cast<const __nv_fp8_e4m3*>(sA + cur_s * A_VEC_STG + bks * A_VEC_PER_K64);
            const uint4* curB = sB + cur_s * B_VEC_STG + bks * B_VEC_PER_K64;
            const uint8_t* curS = reinterpret_cast<const uint8_t*>(sS + cur_s * S_VEC_STG + bks * S_VEC_PER_K64);

            uint32_t a_f[M_TILES][2][4];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int r0 = mt * 16 + group;
                int r1 = r0 + 8;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int col = ks * 32 + tid * 4;
                    a_f[mt][ks][0] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + col);
                    a_f[mt][ks][1] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + col);
                    a_f[mt][ks][2] = *reinterpret_cast<const uint32_t*>(curA + r0 * 64 + col + 16);
                    a_f[mt][ks][3] = *reinterpret_cast<const uint32_t*>(curA + r1 * 64 + col + 16);
                }
            }
            #pragma unroll
            for (int nr = 0; nr < N_REPS; ++nr) {
                int wc = warp_id * N_REPS + nr;
                uint4 bv = curB[wc * 32 + lane];
                uint32_t bwords[4] = {bv.x, bv.y, bv.z, bv.w};
                const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + wc * 64);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t sc_u32 = sw[nt * 8 + group];
                    uint32_t sh01 = cvt_e4m3x2_to_f16x2_u32(sc_u32 & 0xFFFFu);
                    uint32_t sh23 = cvt_e4m3x2_to_f16x2_u32(sc_u32 >> 16);
                    __half2 hsc[4] = {
                        __low2half2(*reinterpret_cast<const __half2*>(&sh01)),
                        __high2half2(*reinterpret_cast<const __half2*>(&sh01)),
                        __low2half2(*reinterpret_cast<const __half2*>(&sh23)),
                        __high2half2(*reinterpret_cast<const __half2*>(&sh23)),
                    };
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        uint32_t w32 = bwords[nt * 2 + ks];
                        __half2 h0 = h2_mul(cvt_e2m1x2_to_f16x2_u32(w32 & 0xFFu), hsc[ks * 2 + 0]);
                        __half2 h1 = h2_mul(cvt_e2m1x2_to_f16x2_u32((w32 >> 8) & 0xFFu), hsc[ks * 2 + 0]);
                        __half2 h2 = h2_mul(cvt_e2m1x2_to_f16x2_u32((w32 >> 16) & 0xFFu), hsc[ks * 2 + 1]);
                        __half2 h3 = h2_mul(cvt_e2m1x2_to_f16x2_u32((w32 >> 24) & 0xFFu), hsc[ks * 2 + 1]);
                        uint32_t b0 = (uint32_t)cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h0))
                                    | ((uint32_t)cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h1)) << 16);
                        uint32_t b1 = (uint32_t)cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h2))
                                    | ((uint32_t)cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&h3)) << 16);
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            mma_e4m3_m16n8k32(
                                acc[nr][nt][mt][0], acc[nr][nt][mt][1], acc[nr][nt][mt][2], acc[nr][nt][mt][3],
                                a_f[mt][ks][0], a_f[mt][ks][1], a_f[mt][ks][2], a_f[mt][ks][3], b0, b1);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    marlin_epilogue_f4<M_TILES, WARPS, N_REPS, SPLIT_K>(
        acc, A_sc, workspace, locks, C_out, m_tile_idx, n_tile_idx, k_split_idx, M, N, global_scale, warp_id, lane);
}

// ---------------- Host Harness ----------------
struct BenchStats { double med_us; };
template<typename Fn>
static BenchStats bench_fn(int warmup, int reps, int32_t* fl, size_t fn_elems, Fn&& fn, bool flush_l2 = true) {
    for (int i = 0; i < warmup; ++i) {
        if (flush_l2) flush_l2_kernel<<<512, 256>>>(fl, fn_elems);
        fn();
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> t(reps);
    cudaEvent_t st, ed;
    CHECK_CUDA(cudaEventCreate(&st)); CHECK_CUDA(cudaEventCreate(&ed));
    for (int i = 0; i < reps; ++i) {
        if (flush_l2) flush_l2_kernel<<<512, 256>>>(fl, fn_elems);
        CHECK_CUDA(cudaEventRecord(st));
        fn();
        CHECK_CUDA(cudaEventRecord(ed));
        CHECK_CUDA(cudaEventSynchronize(ed));
        CHECK_CUDA(cudaEventElapsedTime(&t[i], st, ed));
    }
    CHECK_CUDA(cudaEventDestroy(st)); CHECK_CUDA(cudaEventDestroy(ed));
    std::sort(t.begin(), t.end());
    return {t[reps / 2] * 1000.0};
}

static std::vector<uint8_t> read_bin(const std::string& p, size_t n) {
    std::vector<uint8_t> v(n);
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "open fail %s\n", p.c_str()); exit(3); }
    size_t got = fread(v.data(), 1, n, f); fclose(f);
    if (got != n) { fprintf(stderr, "short read %s\n", p.c_str()); exit(3); }
    return v;
}
static void write_bin(const std::string& p, const void* ptr, size_t n) {
    FILE* f = fopen(p.c_str(), "wb");
    if (!f) { fprintf(stderr, "write fail %s\n", p.c_str()); exit(3); }
    fwrite(ptr, 1, n, f); fclose(f);
}

static int run_swiglu_parity(const std::string& dir, int M, int N_OUT, int K) {
    auto hA = read_bin(dir + "/A_fp4.bin", (size_t)M * K / 2);
    auto hAS = read_bin(dir + "/A_sc.bin", (size_t)M * K / 16);
    auto hB = read_bin(dir + "/B_gu.bin", (size_t)N_OUT * 2 * K / 2);
    auto hS = read_bin(dir + "/S_gu.bin", (size_t)N_OUT * 2 * K / 16);
    uint8_t *dA, *dAS, *dOF, *dOS; uint4 *dB, *dS;
    CHECK_CUDA(cudaMalloc(&dA, hA.size())); CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dAS, hAS.size())); CHECK_CUDA(cudaMemcpy(dAS, hAS.data(), hAS.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dB, hB.size())); CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dS, hS.size())); CHECK_CUDA(cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dOF, (size_t)M * N_OUT / 2));
    CHECK_CUDA(cudaMalloc(&dOS, (size_t)M * N_OUT / 16));
    int gn = N_OUT / (4 * 16);
    size_t smem = 4ULL * (((M * 32) / 16) + ((M * 4 + 15) / 16) + 8 * 32 + 8 * 4) * sizeof(uint4);
    if (M == 16) marlin_w4a4_gate_up_swiglu_nvfp4_kernel<1, 4, 4><<<dim3(gn, 1, 1), 128, smem>>>(dA, dAS, dB, dS, dOF, dOS, M, N_OUT, K, 1.0f, 1.0f);
    else         marlin_w4a4_gate_up_swiglu_nvfp4_kernel<2, 4, 4><<<dim3(gn, 1, 1), 128, smem>>>(dA, dAS, dB, dS, dOF, dOS, M, N_OUT, K, 1.0f, 1.0f);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> hOF((size_t)M * N_OUT / 2), hOS((size_t)M * N_OUT / 16);
    CHECK_CUDA(cudaMemcpy(hOF.data(), dOF, hOF.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hOS.data(), dOS, hOS.size(), cudaMemcpyDeviceToHost));
    write_bin(dir + "/out_fp4.bin", hOF.data(), hOF.size());
    write_bin(dir + "/out_sc.bin", hOS.data(), hOS.size());
    printf("SWIGLU_PARITY_OK\n");
    return 0;
}

template<int MT, int WARPS, int N_REPS, int BK_STEPS, int STAGES, int SK>
static BenchStats bench_a4(int32_t* fl, size_t fn, uint8_t* dA, uint8_t* dAS, uint4* dB, uint4* dS, float* dWS, int* dL, __nv_bfloat16* dC, int M, int N, int K) {
    constexpr int BN = WARPS * N_REPS * 16;
    if (N % BN != 0) return {1e18};
    int gn = N / BN, gm = (M + MT * 16 - 1) / (MT * 16);
    size_t smem = (size_t)STAGES * BK_STEPS * (((MT * 16 * 32) / 16) + ((MT * 16 * 4 + 15) / 16) + WARPS * N_REPS * 32 + WARPS * N_REPS * 4) * sizeof(uint4);
    if (smem > 49152) return {1e18};
    CHECK_CUDA(cudaMemset(dL, 0, (size_t)gm * gn * 32 * sizeof(int)));
    return bench_fn(5, 20, fl, fn, [&]() {
        marlin_w4a4_pro_kernel<MT, WARPS, N_REPS, BK_STEPS, STAGES, SK><<<dim3(gn, SK, gm), WARPS * 32, smem>>>(
            dA, dAS, dB, dS, dWS, dL, dC, M, N, K, 0.01f);
    });
}
template<int MT, int WARPS, int N_REPS, int BK_STEPS, int STAGES, int SK>
static BenchStats bench_a8(int32_t* fl, size_t fn, __nv_fp8_e4m3* dA, float* dAS, uint4* dB, uint4* dS, float* dWS, int* dL, __nv_bfloat16* dC, int M, int N, int K) {
    constexpr int BN = WARPS * N_REPS * 16;
    if (N % BN != 0) return {1e18};
    int gn = N / BN, gm = (M + MT * 16 - 1) / (MT * 16);
    size_t smem = (size_t)STAGES * BK_STEPS * (((MT * 16 * 64) / 16) + WARPS * N_REPS * 32 + WARPS * N_REPS * 4) * sizeof(uint4);
    if (smem > 49152) return {1e18};
    CHECK_CUDA(cudaMemset(dL, 0, (size_t)gm * gn * 32 * sizeof(int)));
    return bench_fn(5, 20, fl, fn, [&]() {
        marlin_w4a8_pro_kernel<MT, WARPS, N_REPS, BK_STEPS, STAGES, SK><<<dim3(gn, SK, gm), WARPS * 32, smem>>>(
            dA, dAS, dB, dS, dWS, dL, dC, M, N, K, 0.01f);
    });
}

int main(int argc, char** argv) {
    if (argc == 6 && std::string(argv[1]) == "swiglu_parity") return run_swiglu_parity(argv[2], atoi(argv[3]), atoi(argv[4]), atoi(argv[5]));

    size_t flush_elems = 128ULL * 1024 * 1024;
    int32_t* flush_buf; CHECK_CUDA(cudaMalloc(&flush_buf, flush_elems * sizeof(int32_t)));
    float* sink; CHECK_CUDA(cudaMalloc(&sink, sizeof(float)));

    printf("{\n  \"quant_bench\": [\n");
    bool fq = true;
    for (int M : {1, 16, 32, 64, 4096}) {
        for (int K : {6656, 4096, 19968}) {
            __nv_bfloat16* dIn; __nv_fp8_e4m3* dFp8; float* dSc; uint8_t *dFp4, *dSc4;
            CHECK_CUDA(cudaMalloc(&dIn, (size_t)M * K * 2));
            CHECK_CUDA(cudaMalloc(&dFp8, (size_t)M * K));
            CHECK_CUDA(cudaMalloc(&dSc, (size_t)M * 4));
            CHECK_CUDA(cudaMalloc(&dFp4, (size_t)M * K / 2));
            CHECK_CUDA(cudaMalloc(&dSc4, (size_t)M * K / 16));
            CHECK_CUDA(cudaMemset(dIn, 0x3C, (size_t)M * K * 2));
            BenchStats s8 = bench_fn(6, 25, flush_buf, flush_elems, [&]() {
                bf16_to_fp8_rowwise_kernel<<<M, 256>>>(dIn, dFp8, dSc, M, K);
            }, false);
            int tb = M * (K / 16);
            BenchStats s4 = bench_fn(6, 25, flush_buf, flush_elems, [&]() {
                bf16_to_nvfp4_block16_kernel<<<(tb + 255) / 256, 256>>>(dIn, dFp4, dSc4, 1.0f, tb);
            }, false);
            if (!fq) printf(",\n");
            fq = false;
            printf("    {\"M\":%d,\"K\":%d,\"fp8_quant_us\":%.2f,\"nvfp4_quant_us\":%.2f}", M, K, s8.med_us, s4.med_us);
            CHECK_CUDA(cudaFree(dIn)); CHECK_CUDA(cudaFree(dFp8)); CHECK_CUDA(cudaFree(dSc));
            CHECK_CUDA(cudaFree(dFp4)); CHECK_CUDA(cudaFree(dSc4));
        }
    }
    printf("\n  ],\n  \"gemm_bench\": [\n");

    struct Shape { const char* name; int N; int K; };
    Shape shapes[] = {
        {"gate_up",   39936,  6656},
        {"down_proj",  6656, 19968},
        {"qkv",        8704,  6656},
        {"o_proj",     6656,  4096},
        {"lm_head",  201088,  6656},
    };
    bool fg = true;
    for (auto& sh : shapes) {
        int N = sh.N, K = sh.K;
        size_t b_bytes = (size_t)N * K / 2, s_bytes = (size_t)N * K / 16, tot_bytes = b_bytes + s_bytes;
        uint4 *dB, *dS;
        CHECK_CUDA(cudaMalloc(&dB, b_bytes)); CHECK_CUDA(cudaMalloc(&dS, s_bytes));
        CHECK_CUDA(cudaMemset(dB, 0x33, b_bytes)); CHECK_CUDA(cudaMemset(dS, 0x38, s_bytes));
        BenchStats bw = bench_fn(6, 25, flush_buf, flush_elems, [&]() { bw_stream_kernel<<<680, 256>>>(dB, b_bytes / 16, sink); });
        double bw_gbs = (double)b_bytes / (bw.med_us * 1e3);

        std::vector<int> ms = (std::string(sh.name) == "lm_head") ? std::vector<int>{1, 16, 32} : std::vector<int>{1, 16, 32, 64, 4096};
        for (int M : ms) {
            uint8_t *dA4, *dAS4, *dOF, *dOS; __nv_fp8_e4m3* dA8; float *dAS, *dWS; int* dL; __nv_bfloat16* dC;
            CHECK_CUDA(cudaMalloc(&dA4, (size_t)M * K / 2));
            CHECK_CUDA(cudaMalloc(&dAS4, (size_t)M * K / 16));
            CHECK_CUDA(cudaMalloc(&dA8, (size_t)M * K));
            CHECK_CUDA(cudaMalloc(&dAS, (size_t)M * 4));
            size_t ws_m = (M <= 16) ? 16 : ((M <= 64) ? M : 64);
            CHECK_CUDA(cudaMalloc(&dWS, (size_t)8 * ws_m * N * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dL, (size_t)std::max(1, (int)((ws_m + 15) / 16)) * N * 32 * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&dC, (size_t)M * N * 2));
            CHECK_CUDA(cudaMalloc(&dOF, (size_t)M * (N / 2) / 2));
            CHECK_CUDA(cudaMalloc(&dOS, (size_t)M * (N / 2) / 16));
            CHECK_CUDA(cudaMemset(dA4, 0x22, (size_t)M * K / 2));
            CHECK_CUDA(cudaMemset(dAS4, 0x38, (size_t)M * K / 16));
            CHECK_CUDA(cudaMemset(dA8, 0x38, (size_t)M * K));
            CHECK_CUDA(cudaMemset(dAS, 0, (size_t)M * 4));

            if (!fg) printf(",\n");
            fg = false;
            printf("    {\"shape\":\"%s\",\"M\":%d,\"pure_bw_us\":%.2f,\"pure_bw_gbs\":%.1f,\"variants\":{",
                   sh.name, M, bw.med_us, bw_gbs);
            bool fv = true;
            std::string b4_n, b8_n; double b4_u = 1e18, b8_u = 1e18, swiglu_u = 1e18;
            auto rec = [&](const char* name, const char* fam, BenchStats st) {
                if (st.med_us > 1e17) return;
                if (!fv) printf(",");
                fv = false;
                printf("\"%s\":%.2f", name, st.med_us);
                if (std::string(fam) == "w4a4" && st.med_us < b4_u) { b4_u = st.med_us; b4_n = name; }
                if (std::string(fam) == "w4a8" && st.med_us < b8_u) { b8_u = st.med_us; b8_n = name; }
                if (std::string(fam) == "swiglu" && st.med_us < swiglu_u) { swiglu_u = st.med_us; }
            };

            if (M <= 16) {
                rec("a4_bk64_s6_sk1",  "w4a4", bench_a4<1,4,1,1,6,1>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a4_bk64_r2_s6",   "w4a4", bench_a4<1,4,2,1,6,1>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a4_bk128_s3_sk1", "w4a4", bench_a4<1,4,1,2,3,1>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a4_bk128_s3_sk4", "w4a4", bench_a4<1,4,1,2,3,4>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a4_bk128_s3_sk8", "w4a4", bench_a4<1,4,1,2,3,8>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a4_bk64_s4_sk4",  "w4a4", bench_a4<1,4,1,1,4,4>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a4_bk64_s4_sk8",  "w4a4", bench_a4<1,4,1,1,4,8>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a8_bk64_s6_sk1",  "w4a8", bench_a8<1,4,1,1,6,1>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("a8_bk64_r2_s4",   "w4a8", bench_a8<1,4,2,1,4,1>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("a8_bk128_s3_sk4", "w4a8", bench_a8<1,4,1,2,3,4>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("a8_bk128_s3_sk8", "w4a8", bench_a8<1,4,1,2,3,8>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("a8_bk64_s4_sk8",  "w4a8", bench_a8<1,4,1,1,4,8>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                if (std::string(sh.name) == "gate_up") {
                    int gn = (N / 2) / 64;
                    size_t sm = 4ULL * (((16 * 32) / 16) + ((16 * 4 + 15) / 16) + 8 * 32 + 8 * 4) * sizeof(uint4);
                    rec("fused_gu_swiglu_s4", "swiglu", bench_fn(5, 20, flush_buf, flush_elems, [&]() {
                        marlin_w4a4_gate_up_swiglu_nvfp4_kernel<1,4,4><<<dim3(gn,1,1), 128, sm>>>(dA4, dAS4, dB, dS, dOF, dOS, M, N/2, K, 0.01f, 1.0f);
                    }));
                }
            } else if (M == 32 || M == 64) {
                rec("a4_bk64_r2_s6",   "w4a4", bench_a4<2,4,2,1,6,1>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a4_bk128_s3_sk4", "w4a4", bench_a4<2,4,1,2,3,4>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a4_bk128_s3_sk8", "w4a4", bench_a4<2,4,1,2,3,8>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a4_bk64_s4_sk4",  "w4a4", bench_a4<2,4,1,1,4,4>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a4_bk64_s4_sk8",  "w4a4", bench_a4<2,4,1,1,4,8>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a8_bk64_r2_s6",   "w4a8", bench_a8<2,4,2,1,6,1>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("a8_bk128_s3_sk4", "w4a8", bench_a8<2,4,1,2,3,4>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("a8_bk128_s3_sk8", "w4a8", bench_a8<2,4,1,2,3,8>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("a8_bk64_s4_sk8",  "w4a8", bench_a8<2,4,1,1,4,8>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                if (std::string(sh.name) == "gate_up") {
                    int gn = (N / 2) / 64, gm = (M + 31) / 32;
                    size_t sm = 4ULL * (((32 * 32) / 16) + ((32 * 4 + 15) / 16) + 8 * 32 + 8 * 4) * sizeof(uint4);
                    rec("fused_gu_swiglu_s4", "swiglu", bench_fn(5, 20, flush_buf, flush_elems, [&]() {
                        marlin_w4a4_gate_up_swiglu_nvfp4_kernel<2,4,4><<<dim3(gn,1,gm), 128, sm>>>(dA4, dAS4, dB, dS, dOF, dOS, M, N/2, K, 0.01f, 1.0f);
                    }));
                }
            } else { // M == 4096 prefill
                rec("a4_m64_r2_s4", "w4a4", bench_a4<4,4,2,1,4,1>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a4_m64_r4_s3", "w4a4", bench_a4<4,4,4,1,3,1>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("a8_m64_r2_s3", "w4a8", bench_a8<4,4,2,1,3,1>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
            }

            double tflops_4 = (2.0 * (double)M * N * K) / (b4_u * 1e6);
            double tflops_8 = (2.0 * (double)M * N * K) / (b8_u * 1e6);
            printf("},\"best_w4a4\":\"%s\",\"best_w4a4_us\":%.2f,\"w4a4_tflops\":%.1f,\"best_w4a8\":\"%s\",\"best_w4a8_us\":%.2f,\"w4a8_tflops\":%.1f,\"swiglu_us\":%.2f}",
                   b4_n.c_str(), b4_u, tflops_4, b8_n.c_str(), b8_u, tflops_8, (swiglu_u > 1e17 ? -1.0 : swiglu_u));

            CHECK_CUDA(cudaFree(dA4)); CHECK_CUDA(cudaFree(dAS4)); CHECK_CUDA(cudaFree(dA8));
            CHECK_CUDA(cudaFree(dAS)); CHECK_CUDA(cudaFree(dWS)); CHECK_CUDA(cudaFree(dL));
            CHECK_CUDA(cudaFree(dC));  CHECK_CUDA(cudaFree(dOF)); CHECK_CUDA(cudaFree(dOS));
        }
        CHECK_CUDA(cudaFree(dB)); CHECK_CUDA(cudaFree(dS));
    }
    printf("\n  ]\n}\n");
    CHECK_CUDA(cudaFree(flush_buf)); CHECK_CUDA(cudaFree(sink));
    return 0;
}
"""

E2M1_TABLE = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _run(cmd: list[str], timeout: int = 240) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _pack_w4a4_interleaved_gate_up(gate_c: np.ndarray, gate_s: np.ndarray, up_c: np.ndarray, up_s: np.ndarray) -> tuple[bytes, bytes]:
    """Pack gate & up [N_OUT, K] into interleaved warp-chunks (nr=0 gate, nr=1 up)."""
    N_OUT, K = gate_c.shape
    assert N_OUT % 64 == 0 and K % 64 == 0
    gn = N_OUT // 64
    k_tiles = K // 64
    # Stack [gn, warp=4, nr=2, nt=2, group=8, k_tiles, 64]
    gc = gate_c.reshape(gn, 4, 2, 8, k_tiles, 64)
    uc = up_c.reshape(gn, 4, 2, 8, k_tiles, 64)
    wc = np.stack([gc, uc], axis=2)
    w_t = np.transpose(wc, (0, 5, 1, 2, 3, 4, 6))  # [gn, kt, warp, nr, nt, g, 64]
    gs = gate_s.reshape(gn, 4, 2, 8, k_tiles, 4)
    us = up_s.reshape(gn, 4, 2, 8, k_tiles, 4)
    sc = np.transpose(np.stack([gs, us], axis=2), (0, 5, 1, 2, 3, 4, 6))

    b4 = np.empty((gn, k_tiles, 4, 2, 32, 16), dtype=np.uint8)
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        pos = 0
        for nt in range(2):
            for base in (t * 8, 32 + t * 8):
                for j in range(0, 8, 2):
                    b4[:, :, :, :, lane, pos] = w_t[:, :, :, :, nt, g, base + j] | (w_t[:, :, :, :, nt, g, base + j + 1] << 4)
                    pos += 1
    return b4.tobytes(), sc.tobytes()


def _quant_e2m1_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    M, K = x.shape
    xb = x.reshape(M, K // 16, 16)
    amax = np.maximum(np.abs(xb).max(axis=-1, keepdims=True), 1e-12)
    sc_t = torch.from_numpy((amax / 6.0).clip(max=448.0)).to(torch.float8_e4m3fn)
    sc_u8 = sc_t.view(torch.uint8).numpy().squeeze(-1)
    scaled = xb / np.maximum(sc_t.float().numpy(), 1e-12)
    idx = np.abs(scaled[..., None] - E2M1_TABLE).argmin(axis=-1).astype(np.uint8).reshape(M, K)
    return (idx[:, 0::2] | (idx[:, 1::2] << 4)).astype(np.uint8), sc_u8


def _dequant_e2m1_np(packed: np.ndarray, sc_u8: np.ndarray) -> np.ndarray:
    M = packed.shape[0]
    K = packed.shape[1] * 2
    codes = np.empty((M, K), dtype=np.uint8)
    codes[:, 0::2] = packed & 0xF
    codes[:, 1::2] = packed >> 4
    sc_f = torch.from_numpy(sc_u8).view(torch.float8_e4m3fn).float().numpy()
    return (E2M1_TABLE[codes].reshape(M, K // 16, 16) * sc_f[:, :, None]).reshape(M, K)


def _check_swiglu_parity(bp: pathlib.Path, tdir: pathlib.Path, M: int) -> dict[str, Any]:
    N_OUT, K = 256, 512
    rng = np.random.default_rng(99 + M)
    A_fp4, AS_u8 = _quant_e2m1_np(rng.standard_normal((M, K)).astype(np.float32))
    A_dq = _dequant_e2m1_np(A_fp4, AS_u8)

    gc = rng.integers(0, 16, size=(N_OUT, K), dtype=np.uint8)
    uc = rng.integers(0, 16, size=(N_OUT, K), dtype=np.uint8)
    gs = torch.from_numpy(rng.uniform(0.05, 0.35, size=(N_OUT, K // 16)).astype(np.float32)).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    us = torch.from_numpy(rng.uniform(0.05, 0.35, size=(N_OUT, K // 16)).astype(np.float32)).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    g_dq = (E2M1_TABLE[gc].reshape(N_OUT, K // 16, 16) * torch.from_numpy(gs).view(torch.float8_e4m3fn).float().numpy()[:, :, None]).reshape(N_OUT, K)
    u_dq = (E2M1_TABLE[uc].reshape(N_OUT, K // 16, 16) * torch.from_numpy(us).view(torch.float8_e4m3fn).float().numpy()[:, :, None]).reshape(N_OUT, K)

    g_out = A_dq @ g_dq.T
    u_out = A_dq @ u_dq.T
    sw_ref = (g_out / (1.0 + np.exp(-g_out))) * u_out
    rf4, rsc = _quant_e2m1_np(sw_ref.astype(np.float32))
    sw_ref_dq = torch.from_numpy(_dequant_e2m1_np(rf4, rsc))

    b_gu, s_gu = _pack_w4a4_interleaved_gate_up(gc, gs, uc, us)
    pdir = tdir / f"sw_M{M}"
    pdir.mkdir(exist_ok=True)
    (pdir / "A_fp4.bin").write_bytes(A_fp4.tobytes())
    (pdir / "A_sc.bin").write_bytes(AS_u8.tobytes())
    (pdir / "B_gu.bin").write_bytes(b_gu)
    (pdir / "S_gu.bin").write_bytes(s_gu)
    rp = _run([str(bp), "swiglu_parity", str(pdir), str(M), str(N_OUT), str(K)], timeout=60)
    if rp.returncode != 0:
        raise RuntimeError(f"swiglu parity failed: {rp.stdout} {rp.stderr}")
    of4 = np.frombuffer((pdir / "out_fp4.bin").read_bytes(), dtype=np.uint8).reshape(M, N_OUT // 2)
    osc = np.frombuffer((pdir / "out_sc.bin").read_bytes(), dtype=np.uint8).reshape(M, N_OUT // 16)
    got_dq = torch.from_numpy(_dequant_e2m1_np(of4, osc))
    return {
        "cos_sim": round(_cos_sim(sw_ref_dq, got_dq), 6),
        "max_abs": round(float((sw_ref_dq - got_dq).abs().max().item()), 4),
        "scale_eq": round(float((rsc == osc).mean()), 4),
        "fp4_eq": round(float((rf4 == of4).mean()), 4),
    }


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
    }
    print('{"step": 5, "stage": "compile"}')
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        cu = tdir / "pro.cu"
        bp = tdir / "pro"
        cu.write_text(CUDA_SRC)
        cb = _run([
            "nvcc", "-O3", "-std=c++17",
            "-gencode", "arch=compute_120a,code=sm_120a",
            "--use_fast_math", "-Xptxas=-v",
            str(cu), "-o", str(bp),
        ], timeout=300)
        out_data["compile_rc"] = cb.returncode
        out_data["ptxas"] = "\n".join(
            ln for ln in cb.stderr.splitlines() if "Used " in ln or "spill" in ln or "entry function" in ln
        )[-2500:]
        if cb.returncode != 0:
            out_data["compile_err"] = (cb.stderr or cb.stdout)[-3000:]
            raise RuntimeError(out_data["compile_err"])

        print('{"step": 30, "stage": "swiglu_parity"}')
        out_data["swiglu_parity"] = {f"M{M}": _check_swiglu_parity(bp, tdir, M) for M in (16, 32)}
        print("[pro] swiglu_parity:", json.dumps(out_data["swiglu_parity"]))

        print('{"step": 55, "stage": "bench"}')
        rb = _run([str(bp)], timeout=360)
        if rb.returncode != 0:
            out_data["run_err"] = (rb.stderr or rb.stdout)[-1500:]
            raise RuntimeError(out_data["run_err"])
        parsed = json.loads(rb.stdout)
        out_data["quant_bench"] = parsed["quant_bench"]
        out_data["gemm_bench"] = parsed["gemm_bench"]
        smi = _run(["nvidia-smi", "--query-gpu=name,clocks.gr,clocks.mem,power.draw,power.limit,temperature.gpu,driver_version", "--format=csv,noheader"])
        out_data["nvidia_smi_post"] = smi.stdout.strip()

    # Full-cost projected ms/step vs f5 avg (INCLUDES activation quant overhead!)
    q_map = {(q["M"], q["K"]): q for q in out_data["quant_bench"]}
    g_map = {(g["shape"], g["M"]): g for g in out_data["gemm_bench"]}
    full_cost: dict[str, Any] = {}
    for M in (16, 32):
        # fp8 quant cost for qkv(K=6656) + o_proj(K=4096) + lm_head(K=6656)
        q_fp8_ms = (52 * q_map[(M, 6656)]["fp8_quant_us"] + 52 * q_map[(M, 4096)]["fp8_quant_us"] + q_map[(M, 6656)]["fp8_quant_us"]) / 1000.0
        # nvfp4 quant cost for gate_up(K=6656) ONLY (down_proj gets pre-quantized input from fused gate_up+SwiGLU!)
        q_fp4_ms = (52 * q_map[(M, 6656)]["nvfp4_quant_us"]) / 1000.0
        saved_gemm_only = 0.0
        for name, _, _, cnt, f5_16, f5_32 in SHAPES:
            f5 = f5_16 if M == 16 else f5_32
            g = g_map[(name, M)]
            if name == "gate_up" and g["swiglu_us"] > 0:
                best = g["swiglu_us"]
            elif name == "down_proj":
                best = g["best_w4a4_us"]
            else:
                best = min(g["best_w4a4_us"], g["best_w4a8_us"])
            saved_gemm_only += (f5 - best) * cnt / 1000.0
        full_cost[f"M{M}"] = {
            "saved_gemm_only_ms": round(saved_gemm_only, 3),
            "fp8_quant_cost_ms": round(q_fp8_ms, 3),
            "nvfp4_quant_cost_ms": round(q_fp4_ms, 3),
            "net_saved_after_quant_ms": round(saved_gemm_only - q_fp8_ms - q_fp4_ms, 3),
        }
    out_data["full_cost_vs_f5_avg"] = full_cost
    print("[pro] full_cost_vs_f5_avg:", json.dumps(full_cost, indent=2))
    out_data["elapsed_s"] = round(time.time() - t0, 1)
    pathlib.Path(args.out).write_text(json.dumps(out_data, indent=2))
    print(f"[pro] wrote {args.out} in {out_data['elapsed_s']}s")
    print('{"step": 100, "stage": "done"}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
