#!/usr/bin/env python3
"""World-class Marlin-Sm120 (RTX 5090 / sm_120a) NVFP4 GEMM benchmark lab.

Key architecture:
  1. 100% coalesced offline Marlin pre-packing:
       - For every (n_tile_16, k_tile_64) warp chunk, B_fp4 is packed into exact
         warp-lane MMA fragment order: 32 lanes x 16B (uint4) = 512B contiguous!
       - Scales B_sc are stored compactly without duplication: 64B = 4 x uint4
         per warp chunk, loaded via cp.async into smem and broadcast via lds.64.
  2. 3- and 4-stage `cp.async.cg.shared.global.L2::128B` software pipeline
     hiding full GDDR7 latency with minimal smem (~14-26 KB/CTA -> high occupancy).
  3. Fused deterministic L2 Split-K epilogue (zero extra kernel launches!):
       - Partials written to small L2-resident workspace (~3-6 MB inside 96 MB L2)
       - `__threadfence()` + `atomicAdd(&locks[n_tile], 1)`
       - Last arriving CTA reduces partials in-place, resets lock to 0, stores BF16.
  4. All three sm_120a Tensor Core paths:
       - Marlin-Sm120 W4A16: cvt.rn.f16x2.e4m3x2 + cvt.rn.f16x2.e2m1x2 + __hmul2
                             + mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
       - Marlin-Sm120 W4A8:  cvt -> __hmul2 -> cvt.rn.satfinite.e4m3x2.f16x2
                             + mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
       - Marlin-Sm120 W4A4:  native mma.sync.aligned.kind::mxf4nvf4.block_scale
                             .scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
                             (zero dequant instructions!)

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

# (name, N, K, count_per_step, f5_us_m16, f5_us_m32, split_ks)
SHAPES = [
    ("gate_up", 39936, 6656, 52, 107.0, 107.0, [1, 2, 4]),
    ("down_proj", 6656, 19968, 52, 54.8, 54.8, [1, 2, 4, 8]),
    ("qkv", 8704, 6656, 52, 35.5, 35.5, [1, 2, 4, 8]),
    ("o_proj", 6656, 4096, 52, 23.1, 23.1, [1, 2, 4, 8]),
    ("lm_head", 201088, 6656, 1, 528.4, 819.0, [1, 2]),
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

__device__ __forceinline__ void mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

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

// ---------------- W4A4 sfa/sfb exact lane-mapping self-probe ----------------
__global__ void probe_mxf4nvf4_scale_kernel(
    const uint32_t* A_frag, // [32][4]
    const uint32_t* B_frag, // [32][2]
    const uint32_t* SFA,    // [32]
    const uint32_t* SFB,    // [32]
    float* out              // [32][4]
) {
    int lane = threadIdx.x;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    mma_nvfp4_m16n8k64(
        d0, d1, d2, d3,
        A_frag[lane * 4 + 0], A_frag[lane * 4 + 1], A_frag[lane * 4 + 2], A_frag[lane * 4 + 3],
        B_frag[lane * 2 + 0], B_frag[lane * 2 + 1],
        SFA[lane], SFB[lane]);
    out[lane * 4 + 0] = d0;
    out[lane * 4 + 1] = d1;
    out[lane * 4 + 2] = d2;
    out[lane * 4 + 3] = d3;
}

// ---------------- Shared Epilogue: Fused deterministic L2 Split-K ----------------
template<int M_TILES, int WARPS, int N_REPS, int SPLIT_K>
__device__ __forceinline__ void marlin_epilogue(
    float acc[N_REPS][2][M_TILES][4],
    const float* __restrict__ A_sc,
    float* __restrict__ workspace,  // [grid_n, SPLIT_K, M_MAX, BN]
    int* __restrict__ locks,        // [grid_n]
    __nv_bfloat16* __restrict__ C_out,
    int n_tile_idx, int k_split_idx,
    int M, int N, float global_scale,
    int warp_id, int lane
) {
    constexpr int M_MAX = M_TILES * 16;
    constexpr int BN = WARPS * N_REPS * 16;
    int group = lane >> 2;
    int tid = lane & 3;
    int n_tile_base = n_tile_idx * BN;

    if constexpr (SPLIT_K == 1) {
        #pragma unroll
        for (int nr = 0; nr < N_REPS; ++nr) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int col = n_tile_base + (warp_id * N_REPS + nr) * 16 + nt * 8 + tid * 2;
                if (col < N) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        int r0 = mt * 16 + group;
                        int r1 = r0 + 8;
                        float s0 = (A_sc ? A_sc[r0] : 1.0f) * global_scale;
                        float s1 = (A_sc ? A_sc[r1] : 1.0f) * global_scale;
                        __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[nr][nt][mt][0] * s0, acc[nr][nt][mt][1] * s0);
                        __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[nr][nt][mt][2] * s1, acc[nr][nt][mt][3] * s1);
                        if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(C_out + (size_t)r0 * N + col) = v0;
                        if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(C_out + (size_t)r1 * N + col) = v1;
                    }
                }
            }
        }
    } else {
        // Store partials into L2 workspace [grid_n, SPLIT_K, M_MAX, BN]
        float* ws_base = workspace + (size_t)n_tile_idx * SPLIT_K * M_MAX * BN;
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
                    ws_slice[r0 * BN + c_loc + 0] = acc[nr][nt][mt][0];
                    ws_slice[r0 * BN + c_loc + 1] = acc[nr][nt][mt][1];
                    ws_slice[r1 * BN + c_loc + 0] = acc[nr][nt][mt][2];
                    ws_slice[r1 * BN + c_loc + 1] = acc[nr][nt][mt][3];
                }
            }
        }
        __syncthreads();
        __threadfence();

        __shared__ int is_last;
        if (threadIdx.x == 0) {
            int old = atomicAdd(&locks[n_tile_idx * 32], 1);
            is_last = (old == SPLIT_K - 1) ? 1 : 0;
        }
        __syncthreads();
        if (!is_last) return;

        // Last arriving CTA reduces all SPLIT_K slices from L2 and writes final BF16
        int total_pairs = (M_MAX * BN) >> 1;
        for (int idx = threadIdx.x; idx < total_pairs; idx += WARPS * 32) {
            int elem = idx << 1;
            int r = elem / BN;
            int c_loc = elem - r * BN;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int sk = 0; sk < SPLIT_K; ++sk) {
                float2 p = *reinterpret_cast<const float2*>(ws_base + (size_t)sk * M_MAX * BN + elem);
                s0 += p.x;
                s1 += p.y;
            }
            int col = n_tile_base + c_loc;
            if (r < M && col < N) {
                float sc = (A_sc ? A_sc[r] : 1.0f) * global_scale;
                __nv_bfloat162 out_v = __floats2bfloat162_rn(s0 * sc, s1 * sc);
                *reinterpret_cast<__nv_bfloat162*>(C_out + (size_t)r * N + col) = out_v;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) locks[n_tile_idx * 32] = 0;
    }
}

// ---------------- Kernel 1: Marlin-Sm120 W4A16 (FP16 Tensor Core, exact scale) ----------------
// B_pack layout: [grid_n, K_TILES, WARPS*N_REPS, 32 lanes] uint4  (512B contiguous per warp!)
// S_pack layout: [grid_n, K_TILES, WARPS*N_REPS, 4 uint4 (64B)]   (compact, no duplication!)
template<int M_TILES, int WARPS, int N_REPS, int STAGES, int SPLIT_K>
__global__ void __launch_bounds__(WARPS * 32)
marlin_w4a16_kernel(
    const __half* __restrict__ A_fp16,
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
    constexpr int BK = 64;
    constexpr int A_VEC_PER_STAGE = (M_MAX * BK) / 8;     // uint4 (8 halfs)
    constexpr int B_VEC_PER_STAGE = BN_WARPS * 32;        // uint4 (16B/lane)
    constexpr int S_VEC_PER_STAGE = BN_WARPS * 4;         // uint4 (64B/warp-chunk)

    extern __shared__ uint4 smem[];
    uint4* sA = smem;                                       // [STAGES][A_VEC_PER_STAGE]
    uint4* sB = sA + STAGES * A_VEC_PER_STAGE;              // [STAGES][B_VEC_PER_STAGE]
    uint4* sS = sB + STAGES * B_VEC_PER_STAGE;              // [STAGES][S_VEC_PER_STAGE]

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group = lane >> 2;
    int tid = lane & 3;
    int n_tile_idx = blockIdx.x;
    int k_split_idx = blockIdx.y;
    int k_tiles = K / BK;
    int kt_per_split = (k_tiles + SPLIT_K - 1) / SPLIT_K;
    int kt_start = k_split_idx * kt_per_split;
    int kt_end = min(k_tiles, kt_start + kt_per_split);

    size_t b_tile_stride = (size_t)k_tiles * B_VEC_PER_STAGE;
    size_t s_tile_stride = (size_t)k_tiles * S_VEC_PER_STAGE;
    const uint4* B_base = B_pack + (size_t)n_tile_idx * b_tile_stride;
    const uint4* S_base = S_pack + (size_t)n_tile_idx * s_tile_stride;

    auto issue_stage = [&](int kt, int st) {
        if (kt >= kt_end) return;
        uint4* dstA = sA + st * A_VEC_PER_STAGE;
        uint4* dstB = sB + st * B_VEC_PER_STAGE;
        uint4* dstS = sS + st * S_VEC_PER_STAGE;
        int k0 = kt * BK;
        // Load A [M_MAX, 64] half (8 uint4s per row)
        #pragma unroll
        for (int idx = threadIdx.x; idx < A_VEC_PER_STAGE; idx += WARPS * 32) {
            int r = idx >> 3;
            int c = (idx & 7) << 3;
            if (r < M) {
                cp_async_16B(dstA + idx, A_fp16 + (size_t)r * K + k0 + c);
            }
        }
        // Load B_pack (exact 100% coalesced uint4 per lane!)
        const uint4* gB = B_base + (size_t)kt * B_VEC_PER_STAGE;
        #pragma unroll
        for (int nr = 0; nr < N_REPS; ++nr) {
            int idx = (warp_id * N_REPS + nr) * 32 + lane;
            cp_async_16B_L2(dstB + idx, gB + idx);
        }
        // Load S_pack (compact 64B = 4 uint4s per warp chunk!)
        const uint4* gS = S_base + (size_t)kt * S_VEC_PER_STAGE;
        if (threadIdx.x < S_VEC_PER_STAGE) {
            cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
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

    // Prime pipeline
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue_stage(kt_start + s, s);
        cp_async_commit();
    }

    int n_iters = kt_end - kt_start;
    for (int it = 0; it < n_iters; ++it) {
        int cur_s = it % STAGES;
        int pf_kt = kt_start + it + (STAGES - 1);
        int pf_s = (it + STAGES - 1) % STAGES;
        issue_stage(pf_kt, pf_s);
        cp_async_commit();
        cp_async_wait<STAGES - 1>();
        __syncthreads();

        const __half* curA = reinterpret_cast<const __half*>(sA + cur_s * A_VEC_PER_STAGE);
        const uint4* curB = sB + cur_s * B_VEC_PER_STAGE;
        const uint8_t* curS = reinterpret_cast<const uint8_t*>(sS + cur_s * S_VEC_PER_STAGE);

        // Load all 4 k=16 A fragments for each M_TILE once from smem
        uint32_t a_f[M_TILES][4][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int col = ks * 16 + tid * 2;
                a_f[mt][ks][0] = *reinterpret_cast<const uint32_t*>(curA + r0 * BK + col);
                a_f[mt][ks][1] = *reinterpret_cast<const uint32_t*>(curA + r1 * BK + col);
                a_f[mt][ks][2] = *reinterpret_cast<const uint32_t*>(curA + r0 * BK + col + 8);
                a_f[mt][ks][3] = *reinterpret_cast<const uint32_t*>(curA + r1 * BK + col + 8);
            }
        }

        // Consume N_REPS pre-packed uint4s (100% coalesced lds.128!)
        #pragma unroll
        for (int nr = 0; nr < N_REPS; ++nr) {
            int wc = warp_id * N_REPS + nr;
            uint4 bv = curB[wc * 32 + lane];
            uint32_t bwords[4] = {bv.x, bv.y, bv.z, bv.w};
            const uint32_t* sw = reinterpret_cast<const uint32_t*>(curS + wc * 64);

            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                // 4 ue4m3 scales for (n_local = nt*8 + group, k=0..63) -> 2 cvt.rn.f16x2.e4m3x2!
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
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t packed16 = (bwords[nt * 2 + (ks >> 1)] >> ((ks & 1) * 16)) & 0xFFFFu;
                    __half2 h0 = h2_mul(cvt_e2m1x2_to_f16x2_u32(packed16 & 0xFFu), hsc[ks]);
                    __half2 h1 = h2_mul(cvt_e2m1x2_to_f16x2_u32(packed16 >> 8), hsc[ks]);
                    uint32_t b0 = *reinterpret_cast<uint32_t*>(&h0);
                    uint32_t b1 = *reinterpret_cast<uint32_t*>(&h1);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        mma_f16_m16n8k16(
                            acc[nr][nt][mt][0], acc[nr][nt][mt][1], acc[nr][nt][mt][2], acc[nr][nt][mt][3],
                            a_f[mt][ks][0], a_f[mt][ks][1], a_f[mt][ks][2], a_f[mt][ks][3], b0, b1);
                    }
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    marlin_epilogue<M_TILES, WARPS, N_REPS, SPLIT_K>(
        acc, A_sc, workspace, locks, C_out, n_tile_idx, k_split_idx, M, N, global_scale, warp_id, lane);
}

// ---------------- Kernel 2: Marlin-Sm120 W4A8 (E4M3 Tensor Core, exact per-16 scale) ----------------
template<int M_TILES, int WARPS, int N_REPS, int STAGES, int SPLIT_K>
__global__ void __launch_bounds__(WARPS * 32)
marlin_w4a8_kernel(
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
    constexpr int BK = 64;
    constexpr int A_VEC_PER_STAGE = (M_MAX * BK) / 16;    // uint4 (16 fp8)
    constexpr int B_VEC_PER_STAGE = BN_WARPS * 32;
    constexpr int S_VEC_PER_STAGE = BN_WARPS * 4;

    extern __shared__ uint4 smem[];
    uint4* sA = smem;
    uint4* sB = sA + STAGES * A_VEC_PER_STAGE;
    uint4* sS = sB + STAGES * B_VEC_PER_STAGE;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group = lane >> 2;
    int tid = lane & 3;
    int n_tile_idx = blockIdx.x;
    int k_split_idx = blockIdx.y;
    int k_tiles = K / BK;
    int kt_per_split = (k_tiles + SPLIT_K - 1) / SPLIT_K;
    int kt_start = k_split_idx * kt_per_split;
    int kt_end = min(k_tiles, kt_start + kt_per_split);

    const uint4* B_base = B_pack + (size_t)n_tile_idx * k_tiles * B_VEC_PER_STAGE;
    const uint4* S_base = S_pack + (size_t)n_tile_idx * k_tiles * S_VEC_PER_STAGE;

    auto issue_stage = [&](int kt, int st) {
        if (kt >= kt_end) return;
        uint4* dstA = sA + st * A_VEC_PER_STAGE;
        uint4* dstB = sB + st * B_VEC_PER_STAGE;
        uint4* dstS = sS + st * S_VEC_PER_STAGE;
        int k0 = kt * BK;
        #pragma unroll
        for (int idx = threadIdx.x; idx < A_VEC_PER_STAGE; idx += WARPS * 32) {
            int r = idx >> 2;
            int c = (idx & 3) << 4;
            if (r < M) cp_async_16B(dstA + idx, A_fp8 + (size_t)r * K + k0 + c);
        }
        const uint4* gB = B_base + (size_t)kt * B_VEC_PER_STAGE;
        #pragma unroll
        for (int nr = 0; nr < N_REPS; ++nr) {
            int idx = (warp_id * N_REPS + nr) * 32 + lane;
            cp_async_16B_L2(dstB + idx, gB + idx);
        }
        const uint4* gS = S_base + (size_t)kt * S_VEC_PER_STAGE;
        if (threadIdx.x < S_VEC_PER_STAGE) cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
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
        issue_stage(kt_start + s, s);
        cp_async_commit();
    }

    int n_iters = kt_end - kt_start;
    for (int it = 0; it < n_iters; ++it) {
        int cur_s = it % STAGES;
        issue_stage(kt_start + it + (STAGES - 1), (it + STAGES - 1) % STAGES);
        cp_async_commit();
        cp_async_wait<STAGES - 1>();
        __syncthreads();

        const __nv_fp8_e4m3* curA = reinterpret_cast<const __nv_fp8_e4m3*>(sA + cur_s * A_VEC_PER_STAGE);
        const uint4* curB = sB + cur_s * B_VEC_PER_STAGE;
        const uint8_t* curS = reinterpret_cast<const uint8_t*>(sS + cur_s * S_VEC_PER_STAGE);

        uint32_t a_f[M_TILES][2][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int col = ks * 32 + tid * 4;
                a_f[mt][ks][0] = *reinterpret_cast<const uint32_t*>(curA + r0 * BK + col);
                a_f[mt][ks][1] = *reinterpret_cast<const uint32_t*>(curA + r1 * BK + col);
                a_f[mt][ks][2] = *reinterpret_cast<const uint32_t*>(curA + r0 * BK + col + 16);
                a_f[mt][ks][3] = *reinterpret_cast<const uint32_t*>(curA + r1 * BK + col + 16);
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
        __syncthreads();
    }
    cp_async_wait<0>();

    marlin_epilogue<M_TILES, WARPS, N_REPS, SPLIT_K>(
        acc, A_sc, workspace, locks, C_out, n_tile_idx, k_split_idx, M, N, global_scale, warp_id, lane);
}

// ---------------- Kernel 3: Marlin-Sm120 W4A4 (native mxf4nvf4, ZERO dequant!) ----------------
// A_fp4: [M, K/2] row-major packed e2m1; A_sc: [M, K/16] row-major ue4m3 (4 bytes/K=64 tile).
template<int M_TILES, int WARPS, int N_REPS, int STAGES, int SPLIT_K>
__global__ void __launch_bounds__(WARPS * 32)
marlin_w4a4_kernel(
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
    constexpr int BK = 64;
    constexpr int A_VEC_PER_STAGE = (M_MAX * 32) / 16;    // uint4 (32B per row of K=64 e2m1)
    constexpr int AS_VEC_PER_STAGE = (M_MAX * 4 + 15) / 16;
    constexpr int B_VEC_PER_STAGE = BN_WARPS * 32;
    constexpr int S_VEC_PER_STAGE = BN_WARPS * 4;

    extern __shared__ uint4 smem[];
    uint4* sA = smem;
    uint4* sAS = sA + STAGES * A_VEC_PER_STAGE;
    uint4* sB = sAS + STAGES * AS_VEC_PER_STAGE;
    uint4* sS = sB + STAGES * B_VEC_PER_STAGE;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group = lane >> 2;
    int tid = lane & 3;
    int n_tile_idx = blockIdx.x;
    int k_split_idx = blockIdx.y;
    int k_tiles = K / BK;
    int kt_per_split = (k_tiles + SPLIT_K - 1) / SPLIT_K;
    int kt_start = k_split_idx * kt_per_split;
    int kt_end = min(k_tiles, kt_start + kt_per_split);

    const uint4* B_base = B_pack + (size_t)n_tile_idx * k_tiles * B_VEC_PER_STAGE;
    const uint4* S_base = S_pack + (size_t)n_tile_idx * k_tiles * S_VEC_PER_STAGE;

    int a_row_bytes = K >> 1;
    int as_row_bytes = K >> 4;

    auto issue_stage = [&](int kt, int st) {
        if (kt >= kt_end) return;
        uint4* dstA = sA + st * A_VEC_PER_STAGE;
        uint4* dstAS = sAS + st * AS_VEC_PER_STAGE;
        uint4* dstB = sB + st * B_VEC_PER_STAGE;
        uint4* dstS = sS + st * S_VEC_PER_STAGE;
        // Load A_fp4 [M_MAX, 32B]
        #pragma unroll
        for (int idx = threadIdx.x; idx < A_VEC_PER_STAGE; idx += WARPS * 32) {
            int r = idx >> 1;
            int half = (idx & 1) << 4;
            if (r < M) cp_async_16B(dstA + idx, A_fp4 + (size_t)r * a_row_bytes + kt * 32 + half);
        }
        // Load A_sc [M_MAX, 4B] -> use 4B cp.async or direct uint32 load into smem (only 16-32 rows!)
        uint32_t* dstAS_u32 = reinterpret_cast<uint32_t*>(dstAS);
        if (threadIdx.x < M_MAX) {
            dstAS_u32[threadIdx.x] = (threadIdx.x < M)
                ? *reinterpret_cast<const uint32_t*>(A_sc + (size_t)threadIdx.x * as_row_bytes + kt * 4)
                : 0u;
        }
        const uint4* gB = B_base + (size_t)kt * B_VEC_PER_STAGE;
        #pragma unroll
        for (int nr = 0; nr < N_REPS; ++nr) {
            int idx = (warp_id * N_REPS + nr) * 32 + lane;
            cp_async_16B_L2(dstB + idx, gB + idx);
        }
        const uint4* gS = S_base + (size_t)kt * S_VEC_PER_STAGE;
        if (threadIdx.x < S_VEC_PER_STAGE) cp_async_16B_L2(dstS + threadIdx.x, gS + threadIdx.x);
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
        issue_stage(kt_start + s, s);
        cp_async_commit();
    }

    int n_iters = kt_end - kt_start;
    for (int it = 0; it < n_iters; ++it) {
        int cur_s = it % STAGES;
        issue_stage(kt_start + it + (STAGES - 1), (it + STAGES - 1) % STAGES);
        cp_async_commit();
        cp_async_wait<STAGES - 1>();
        __syncthreads();

        const uint32_t* curA = reinterpret_cast<const uint32_t*>(sA + cur_s * A_VEC_PER_STAGE);
        const uint32_t* curAS = reinterpret_cast<const uint32_t*>(sAS + cur_s * AS_VEC_PER_STAGE);
        const uint4* curB = sB + cur_s * B_VEC_PER_STAGE;
        const uint32_t* curS = reinterpret_cast<const uint32_t*>(sS + cur_s * S_VEC_PER_STAGE);

        // Load A fragments + SFA (mapping confirmed by probe: row_g for tid=0/2? SFA_MODE configurable!)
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
            // PTX 8.7 scale_vec::4X {bid_a=0, tid_a=0}: lane (group, tid) with tid=0/1 -> r0/r1, tid=2/3 -> unused or r0/r1
            int sfa_row = (SFA_MODE == 0) ? ((tid & 1) ? r1 : r0) : ((tid & 2) ? r1 : r0);
            sfa[mt] = curAS[sfa_row];
        }

        #pragma unroll
        for (int nr = 0; nr < N_REPS; ++nr) {
            int wc = warp_id * N_REPS + nr;
            uint4 bv = curB[wc * 32 + lane];
            uint32_t b00 = bv.x, b01 = bv.y, b10 = bv.z, b11 = bv.w;
            uint32_t sfb0 = curS[wc * 16 + group];
            uint32_t sfb1 = curS[wc * 16 + 8 + group];

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                mma_nvfp4_m16n8k64(
                    acc[nr][0][mt][0], acc[nr][0][mt][1], acc[nr][0][mt][2], acc[nr][0][mt][3],
                    a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3], b00, b01, sfa[mt], sfb0);
                mma_nvfp4_m16n8k64(
                    acc[nr][1][mt][0], acc[nr][1][mt][1], acc[nr][1][mt][2], acc[nr][1][mt][3],
                    a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3], b10, b11, sfa[mt], sfb1);
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    marlin_epilogue<M_TILES, WARPS, N_REPS, SPLIT_K>(
        acc, nullptr, workspace, locks, C_out, n_tile_idx, k_split_idx, M, N, global_scale, warp_id, lane);
}

// ---------------- Host Harness ----------------
struct BenchStats { double med_us; double mean_us; };

template<typename LaunchFn>
static BenchStats bench_fn(int warmup, int reps, int32_t* flush_buf, size_t flush_elems, LaunchFn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        flush_l2_kernel<<<512, 256>>>(flush_buf, flush_elems);
        fn();
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> t(reps);
    cudaEvent_t st, ed;
    CHECK_CUDA(cudaEventCreate(&st));
    CHECK_CUDA(cudaEventCreate(&ed));
    for (int i = 0; i < reps; ++i) {
        flush_l2_kernel<<<512, 256>>>(flush_buf, flush_elems);
        CHECK_CUDA(cudaEventRecord(st));
        fn();
        CHECK_CUDA(cudaEventRecord(ed));
        CHECK_CUDA(cudaEventSynchronize(ed));
        CHECK_CUDA(cudaEventElapsedTime(&t[i], st, ed));
    }
    CHECK_CUDA(cudaEventDestroy(st));
    CHECK_CUDA(cudaEventDestroy(ed));
    std::sort(t.begin(), t.end());
    double sum = 0;
    for (float x : t) sum += x;
    return {t[reps / 2] * 1000.0, (sum / reps) * 1000.0};
}

static std::vector<uint8_t> read_bin(const std::string& p, size_t n) {
    std::vector<uint8_t> v(n);
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "open fail %s\n", p.c_str()); exit(3); }
    size_t got = fread(v.data(), 1, n, f);
    fclose(f);
    if (got != n) { fprintf(stderr, "short read %s: %zu/%zu\n", p.c_str(), got, n); exit(3); }
    return v;
}
static void write_bin(const std::string& p, const void* ptr, size_t n) {
    FILE* f = fopen(p.c_str(), "wb");
    if (!f) { fprintf(stderr, "write fail %s\n", p.c_str()); exit(3); }
    fwrite(ptr, 1, n, f);
    fclose(f);
}

static int run_probe(const std::string& dir) {
    auto hA = read_bin(dir + "/pA.bin", 32 * 4 * 4);
    auto hB = read_bin(dir + "/pB.bin", 32 * 2 * 4);
    auto hSFA = read_bin(dir + "/pSFA.bin", 32 * 4);
    auto hSFB = read_bin(dir + "/pSFB.bin", 32 * 4);
    uint32_t *dA, *dB, *dSFA, *dSFB; float* dOut;
    CHECK_CUDA(cudaMalloc(&dA, hA.size()));
    CHECK_CUDA(cudaMalloc(&dB, hB.size()));
    CHECK_CUDA(cudaMalloc(&dSFA, hSFA.size()));
    CHECK_CUDA(cudaMalloc(&dSFB, hSFB.size()));
    CHECK_CUDA(cudaMalloc(&dOut, 128 * 4));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dSFA, hSFA.data(), hSFA.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dSFB, hSFB.data(), hSFB.size(), cudaMemcpyHostToDevice));
    probe_mxf4nvf4_scale_kernel<<<1, 32>>>(dA, dB, dSFA, dSFB, dOut);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> hOut(128);
    CHECK_CUDA(cudaMemcpy(hOut.data(), dOut, 128 * 4, cudaMemcpyDeviceToHost));
    write_bin(dir + "/pOut.bin", hOut.data(), 128 * 4);
    return 0;
}

template<int MT, int WARPS, int N_REPS, int STAGES, int SK>
static void run_w4a16_one(const std::string& out_p, __half* dA, float* dAS, uint4* dB, uint4* dS, float* dWS, int* dL, __nv_bfloat16* dC, int M, int N, int K) {
    constexpr int BN = WARPS * N_REPS * 16;
    int gn = N / BN;
    CHECK_CUDA(cudaMemset(dL, 0, gn * 32 * sizeof(int)));
    size_t smem = (size_t)STAGES * (((MT * 16 * 64) / 8) + WARPS * N_REPS * 32 + WARPS * N_REPS * 4) * sizeof(uint4);
    marlin_w4a16_kernel<MT, WARPS, N_REPS, STAGES, SK><<<dim3(gn, SK), WARPS * 32, smem>>>(dA, dAS, dB, dS, dWS, dL, dC, M, N, K, 1.0f);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> hC((size_t)M * N * 2);
    CHECK_CUDA(cudaMemcpy(hC.data(), dC, hC.size(), cudaMemcpyDeviceToHost));
    write_bin(out_p, hC.data(), hC.size());
}

template<int MT, int WARPS, int N_REPS, int STAGES, int SK>
static void run_w4a8_one(const std::string& out_p, __nv_fp8_e4m3* dA, float* dAS, uint4* dB, uint4* dS, float* dWS, int* dL, __nv_bfloat16* dC, int M, int N, int K) {
    constexpr int BN = WARPS * N_REPS * 16;
    int gn = N / BN;
    CHECK_CUDA(cudaMemset(dL, 0, gn * 32 * sizeof(int)));
    size_t smem = (size_t)STAGES * (((MT * 16 * 64) / 16) + WARPS * N_REPS * 32 + WARPS * N_REPS * 4) * sizeof(uint4);
    marlin_w4a8_kernel<MT, WARPS, N_REPS, STAGES, SK><<<dim3(gn, SK), WARPS * 32, smem>>>(dA, dAS, dB, dS, dWS, dL, dC, M, N, K, 1.0f);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> hC((size_t)M * N * 2);
    CHECK_CUDA(cudaMemcpy(hC.data(), dC, hC.size(), cudaMemcpyDeviceToHost));
    write_bin(out_p, hC.data(), hC.size());
}

template<int MT, int WARPS, int N_REPS, int STAGES, int SK>
static void run_w4a4_one(const std::string& out_p, uint8_t* dA, uint8_t* dAS, uint4* dB, uint4* dS, float* dWS, int* dL, __nv_bfloat16* dC, int M, int N, int K) {
    constexpr int BN = WARPS * N_REPS * 16;
    int gn = N / BN;
    CHECK_CUDA(cudaMemset(dL, 0, gn * 32 * sizeof(int)));
    size_t smem = (size_t)STAGES * (((MT * 16 * 32) / 16) + ((MT * 16 * 4 + 15) / 16) + WARPS * N_REPS * 32 + WARPS * N_REPS * 4) * sizeof(uint4);
    marlin_w4a4_kernel<MT, WARPS, N_REPS, STAGES, SK><<<dim3(gn, SK), WARPS * 32, smem>>>(dA, dAS, dB, dS, dWS, dL, dC, M, N, K, 1.0f);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> hC((size_t)M * N * 2);
    CHECK_CUDA(cudaMemcpy(hC.data(), dC, hC.size(), cudaMemcpyDeviceToHost));
    write_bin(out_p, hC.data(), hC.size());
}

static int run_parity(const std::string& dir, int M, int N, int K) {
    auto hA16 = read_bin(dir + "/A_fp16.bin", (size_t)M * K * 2);
    auto hAS16 = read_bin(dir + "/A_sc16.bin", (size_t)M * 4);
    auto hA8 = read_bin(dir + "/A_fp8.bin", (size_t)M * K);
    auto hAS8 = read_bin(dir + "/A_sc8.bin", (size_t)M * 4);
    auto hA4 = read_bin(dir + "/A_fp4.bin", (size_t)M * K / 2);
    auto hAS4 = read_bin(dir + "/A_sc4.bin", (size_t)M * K / 16);
    auto hB16 = read_bin(dir + "/B_pack_w4a16.bin", (size_t)N * K / 2);
    auto hB8  = read_bin(dir + "/B_pack_w4a8.bin",  (size_t)N * K / 2);
    auto hB4  = read_bin(dir + "/B_pack_w4a4.bin",  (size_t)N * K / 2);
    auto hS   = read_bin(dir + "/S_pack.bin",       (size_t)N * K / 16);

    __half* dA16; __nv_fp8_e4m3* dA8; uint8_t *dA4, *dAS4; float *dAS16, *dAS8, *dWS; int* dL;
    uint4 *dB16, *dB8, *dB4, *dS; __nv_bfloat16* dC;
    CHECK_CUDA(cudaMalloc(&dA16, hA16.size())); CHECK_CUDA(cudaMemcpy(dA16, hA16.data(), hA16.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dAS16, hAS16.size())); CHECK_CUDA(cudaMemcpy(dAS16, hAS16.data(), hAS16.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dA8, hA8.size())); CHECK_CUDA(cudaMemcpy(dA8, hA8.data(), hA8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dAS8, hAS8.size())); CHECK_CUDA(cudaMemcpy(dAS8, hAS8.data(), hAS8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dA4, hA4.size())); CHECK_CUDA(cudaMemcpy(dA4, hA4.data(), hA4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dAS4, hAS4.size())); CHECK_CUDA(cudaMemcpy(dAS4, hAS4.data(), hAS4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dB16, hB16.size())); CHECK_CUDA(cudaMemcpy(dB16, hB16.data(), hB16.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dB8, hB8.size())); CHECK_CUDA(cudaMemcpy(dB8, hB8.data(), hB8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dB4, hB4.size())); CHECK_CUDA(cudaMemcpy(dB4, hB4.data(), hB4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dS, hS.size())); CHECK_CUDA(cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dWS, (size_t)4 * M * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dL, (size_t)N * 32 * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dC, (size_t)M * N * 2));

    if (M == 16) {
        run_w4a16_one<1, 4, 1, 4, 1>(dir + "/out_w4a16_sk1.bin", dA16, dAS16, dB16, dS, dWS, dL, dC, M, N, K);
        run_w4a16_one<1, 4, 1, 4, 4>(dir + "/out_w4a16_sk4.bin", dA16, dAS16, dB16, dS, dWS, dL, dC, M, N, K);
        run_w4a8_one<1, 4, 1, 4, 1>(dir + "/out_w4a8_sk1.bin", dA8, dAS8, dB8, dS, dWS, dL, dC, M, N, K);
        run_w4a8_one<1, 4, 1, 4, 4>(dir + "/out_w4a8_sk4.bin", dA8, dAS8, dB8, dS, dWS, dL, dC, M, N, K);
        run_w4a4_one<1, 4, 1, 4, 1>(dir + "/out_w4a4_sk1.bin", dA4, dAS4, dB4, dS, dWS, dL, dC, M, N, K);
        run_w4a4_one<1, 4, 1, 4, 4>(dir + "/out_w4a4_sk4.bin", dA4, dAS4, dB4, dS, dWS, dL, dC, M, N, K);
    } else {
        run_w4a16_one<2, 4, 1, 4, 1>(dir + "/out_w4a16_sk1.bin", dA16, dAS16, dB16, dS, dWS, dL, dC, M, N, K);
        run_w4a16_one<2, 4, 1, 4, 4>(dir + "/out_w4a16_sk4.bin", dA16, dAS16, dB16, dS, dWS, dL, dC, M, N, K);
        run_w4a8_one<2, 4, 1, 4, 1>(dir + "/out_w4a8_sk1.bin", dA8, dAS8, dB8, dS, dWS, dL, dC, M, N, K);
        run_w4a8_one<2, 4, 1, 4, 4>(dir + "/out_w4a8_sk4.bin", dA8, dAS8, dB8, dS, dWS, dL, dC, M, N, K);
        run_w4a4_one<2, 4, 1, 4, 1>(dir + "/out_w4a4_sk1.bin", dA4, dAS4, dB4, dS, dWS, dL, dC, M, N, K);
        run_w4a4_one<2, 4, 1, 4, 4>(dir + "/out_w4a4_sk4.bin", dA4, dAS4, dB4, dS, dWS, dL, dC, M, N, K);
    }
    printf("PARITY_OK\n");
    return 0;
}

template<int MT, int WARPS, int N_REPS, int STAGES, int SK>
static BenchStats bench_w4a16(int32_t* fl, size_t fn, __half* dA, float* dAS, uint4* dB, uint4* dS, float* dWS, int* dL, __nv_bfloat16* dC, int M, int N, int K) {
    constexpr int BN = WARPS * N_REPS * 16;
    if (N % BN != 0) return {1e18, 1e18};
    int gn = N / BN;
    size_t smem = (size_t)STAGES * (((MT * 16 * 64) / 8) + WARPS * N_REPS * 32 + WARPS * N_REPS * 4) * sizeof(uint4);
    CHECK_CUDA(cudaMemset(dL, 0, gn * 32 * sizeof(int)));
    return bench_fn(6, 25, fl, fn, [&]() {
        marlin_w4a16_kernel<MT, WARPS, N_REPS, STAGES, SK><<<dim3(gn, SK), WARPS * 32, smem>>>(dA, dAS, dB, dS, dWS, dL, dC, M, N, K, 0.01f);
    });
}
template<int MT, int WARPS, int N_REPS, int STAGES, int SK>
static BenchStats bench_w4a8(int32_t* fl, size_t fn, __nv_fp8_e4m3* dA, float* dAS, uint4* dB, uint4* dS, float* dWS, int* dL, __nv_bfloat16* dC, int M, int N, int K) {
    constexpr int BN = WARPS * N_REPS * 16;
    if (N % BN != 0) return {1e18, 1e18};
    int gn = N / BN;
    size_t smem = (size_t)STAGES * (((MT * 16 * 64) / 16) + WARPS * N_REPS * 32 + WARPS * N_REPS * 4) * sizeof(uint4);
    CHECK_CUDA(cudaMemset(dL, 0, gn * 32 * sizeof(int)));
    return bench_fn(6, 25, fl, fn, [&]() {
        marlin_w4a8_kernel<MT, WARPS, N_REPS, STAGES, SK><<<dim3(gn, SK), WARPS * 32, smem>>>(dA, dAS, dB, dS, dWS, dL, dC, M, N, K, 0.01f);
    });
}
template<int MT, int WARPS, int N_REPS, int STAGES, int SK>
static BenchStats bench_w4a4(int32_t* fl, size_t fn, uint8_t* dA, uint8_t* dAS, uint4* dB, uint4* dS, float* dWS, int* dL, __nv_bfloat16* dC, int M, int N, int K) {
    constexpr int BN = WARPS * N_REPS * 16;
    if (N % BN != 0) return {1e18, 1e18};
    int gn = N / BN;
    size_t smem = (size_t)STAGES * (((MT * 16 * 32) / 16) + ((MT * 16 * 4 + 15) / 16) + WARPS * N_REPS * 32 + WARPS * N_REPS * 4) * sizeof(uint4);
    CHECK_CUDA(cudaMemset(dL, 0, gn * 32 * sizeof(int)));
    return bench_fn(6, 25, fl, fn, [&]() {
        marlin_w4a4_kernel<MT, WARPS, N_REPS, STAGES, SK><<<dim3(gn, SK), WARPS * 32, smem>>>(dA, dAS, dB, dS, dWS, dL, dC, M, N, K, 0.01f);
    });
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "probe") return run_probe(argv[2]);
    if (argc == 6 && std::string(argv[1]) == "parity") return run_parity(argv[2], atoi(argv[3]), atoi(argv[4]), atoi(argv[5]));

    // Ensure max dynamic smem attribute if any config exceeds 48 KB (none should!)
    size_t flush_elems = 128ULL * 1024 * 1024;
    int32_t* flush_buf; CHECK_CUDA(cudaMalloc(&flush_buf, flush_elems * sizeof(int32_t)));
    float* sink; CHECK_CUDA(cudaMalloc(&sink, sizeof(float)));

    struct Shape { const char* name; int N; int K; };
    Shape shapes[] = {
        {"gate_up",   39936,  6656},
        {"down_proj",  6656, 19968},
        {"qkv",        8704,  6656},
        {"o_proj",     6656,  4096},
        {"lm_head",  201088,  6656},
    };

    printf("{\n  \"results\": [\n");
    bool first = true;
    for (auto& sh : shapes) {
        int N = sh.N, K = sh.K;
        size_t b_bytes = (size_t)N * K / 2;
        size_t s_bytes = (size_t)N * K / 16;
        size_t tot_bytes = b_bytes + s_bytes;
        uint4 *dB, *dS;
        CHECK_CUDA(cudaMalloc(&dB, b_bytes));
        CHECK_CUDA(cudaMalloc(&dS, s_bytes));
        CHECK_CUDA(cudaMemset(dB, 0x33, b_bytes));
        CHECK_CUDA(cudaMemset(dS, 0x38, s_bytes));

        BenchStats bw = bench_fn(8, 30, flush_buf, flush_elems, [&]() {
            bw_stream_kernel<<<680, 256>>>(dB, b_bytes / 16, sink);
        });
        double bw_gbs = (double)b_bytes / (bw.med_us * 1e3);

        for (int M : {16, 32}) {
            __half* dA16; __nv_fp8_e4m3* dA8; uint8_t *dA4, *dAS4; float *dAS, *dWS; int* dL; __nv_bfloat16* dC;
            CHECK_CUDA(cudaMalloc(&dA16, (size_t)M * K * 2));
            CHECK_CUDA(cudaMalloc(&dA8,  (size_t)M * K));
            CHECK_CUDA(cudaMalloc(&dA4,  (size_t)M * K / 2));
            CHECK_CUDA(cudaMalloc(&dAS4, (size_t)M * K / 16));
            CHECK_CUDA(cudaMalloc(&dAS,  (size_t)M * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dWS,  (size_t)8 * M * N * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dL,   (size_t)N * 32 * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&dC,   (size_t)M * N * 2));
            CHECK_CUDA(cudaMemset(dA16, 0x3C, (size_t)M * K * 2));
            CHECK_CUDA(cudaMemset(dA8,  0x38, (size_t)M * K));
            CHECK_CUDA(cudaMemset(dA4,  0x22, (size_t)M * K / 2));
            CHECK_CUDA(cudaMemset(dAS4, 0x38, (size_t)M * K / 16));
            CHECK_CUDA(cudaMemset(dAS,  0x00, (size_t)M * sizeof(float)));

            if (!first) printf(",\n");
            first = false;
            printf("    {\"shape\":\"%s\",\"N\":%d,\"K\":%d,\"M\":%d,\"tot_bytes\":%zu,\"pure_bw_us\":%.2f,\"pure_bw_gbs\":%.1f,\"variants\":{",
                   sh.name, N, K, M, tot_bytes, bw.med_us, bw_gbs);

            bool fv = true;
            std::string b16_n, b8_n, b4_n;
            double b16_u = 1e18, b8_u = 1e18, b4_u = 1e18;
            auto rec = [&](const char* name, const char* fam, BenchStats st) {
                if (st.med_us > 1e17) return;
                if (!fv) printf(",");
                fv = false;
                printf("\"%s\":%.2f", name, st.med_us);
                if (std::string(fam) == "w4a16" && st.med_us < b16_u) { b16_u = st.med_us; b16_n = name; }
                if (std::string(fam) == "w4a8"  && st.med_us < b8_u)  { b8_u  = st.med_us; b8_n  = name; }
                if (std::string(fam) == "w4a4"  && st.med_us < b4_u)  { b4_u  = st.med_us; b4_n  = name; }
            };

            auto sweep = [&](auto mt_tag) {
                constexpr int MT = decltype(mt_tag)::value;
                // W4A16 (BN=32/64/128, STAGES=4,5,6, SK=1..12)
                rec("w4a16_w2r1_s4_sk1", "w4a16", bench_w4a16<MT,2,1,4,1>(flush_buf, flush_elems, dA16, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a16_w2r1_s6_sk2", "w4a16", bench_w4a16<MT,2,1,6,2>(flush_buf, flush_elems, dA16, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a16_w4r1_s4_sk1", "w4a16", bench_w4a16<MT,4,1,4,1>(flush_buf, flush_elems, dA16, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a16_w4r1_s6_sk1", "w4a16", bench_w4a16<MT,4,1,6,1>(flush_buf, flush_elems, dA16, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a16_w4r2_s4_sk1", "w4a16", bench_w4a16<MT,4,2,4,1>(flush_buf, flush_elems, dA16, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a16_w4r1_s4_sk2", "w4a16", bench_w4a16<MT,4,1,4,2>(flush_buf, flush_elems, dA16, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a16_w4r1_s4_sk4", "w4a16", bench_w4a16<MT,4,1,4,4>(flush_buf, flush_elems, dA16, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a16_w4r1_s6_sk4", "w4a16", bench_w4a16<MT,4,1,6,4>(flush_buf, flush_elems, dA16, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a16_w4r1_s4_sk8", "w4a16", bench_w4a16<MT,4,1,4,8>(flush_buf, flush_elems, dA16, dAS, dB, dS, dWS, dL, dC, M, N, K));
                // W4A8
                rec("w4a8_w2r1_s4_sk1",  "w4a8",  bench_w4a8<MT,2,1,4,1>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a8_w2r1_s6_sk2",  "w4a8",  bench_w4a8<MT,2,1,6,2>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a8_w2r1_s6_sk4",  "w4a8",  bench_w4a8<MT,2,1,6,4>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a8_w4r1_s4_sk1",  "w4a8",  bench_w4a8<MT,4,1,4,1>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a8_w4r1_s6_sk1",  "w4a8",  bench_w4a8<MT,4,1,6,1>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a8_w4r2_s4_sk1",  "w4a8",  bench_w4a8<MT,4,2,4,1>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a8_w4r2_s6_sk1",  "w4a8",  bench_w4a8<MT,4,2,6,1>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a8_w4r1_s4_sk2",  "w4a8",  bench_w4a8<MT,4,1,4,2>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a8_w4r1_s4_sk4",  "w4a8",  bench_w4a8<MT,4,1,4,4>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a8_w4r1_s6_sk4",  "w4a8",  bench_w4a8<MT,4,1,6,4>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a8_w4r1_s4_sk8",  "w4a8",  bench_w4a8<MT,4,1,4,8>(flush_buf, flush_elems, dA8, dAS, dB, dS, dWS, dL, dC, M, N, K));
                // W4A4
                rec("w4a4_w2r1_s4_sk1",  "w4a4",  bench_w4a4<MT,2,1,4,1>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a4_w2r1_s6_sk2",  "w4a4",  bench_w4a4<MT,2,1,6,2>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a4_w2r1_s6_sk4",  "w4a4",  bench_w4a4<MT,2,1,6,4>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a4_w4r1_s4_sk1",  "w4a4",  bench_w4a4<MT,4,1,4,1>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a4_w4r1_s6_sk1",  "w4a4",  bench_w4a4<MT,4,1,6,1>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a4_w4r2_s4_sk1",  "w4a4",  bench_w4a4<MT,4,2,4,1>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a4_w4r2_s6_sk1",  "w4a4",  bench_w4a4<MT,4,2,6,1>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a4_w4r1_s4_sk2",  "w4a4",  bench_w4a4<MT,4,1,4,2>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a4_w4r1_s4_sk4",  "w4a4",  bench_w4a4<MT,4,1,4,4>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a4_w4r1_s6_sk4",  "w4a4",  bench_w4a4<MT,4,1,6,4>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a4_w4r1_s4_sk8",  "w4a4",  bench_w4a4<MT,4,1,4,8>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
                rec("w4a4_w4r1_s6_sk8",  "w4a4",  bench_w4a4<MT,4,1,6,8>(flush_buf, flush_elems, dA4, dAS4, dB, dS, dWS, dL, dC, M, N, K));
            };
            if (M == 16) sweep(std::integral_constant<int, 1>{});
            else         sweep(std::integral_constant<int, 2>{});

            double g16 = (double)tot_bytes / (b16_u * 1e3);
            double g8  = (double)tot_bytes / (b8_u  * 1e3);
            double g4  = (double)tot_bytes / (b4_u  * 1e3);
            printf("},\"best_w4a16\":\"%s\",\"best_w4a16_us\":%.2f,\"w4a16_gbs\":%.1f,\"w4a16_pct_bw\":%.1f,"
                   "\"best_w4a8\":\"%s\",\"best_w4a8_us\":%.2f,\"w4a8_gbs\":%.1f,\"w4a8_pct_bw\":%.1f,"
                   "\"best_w4a4\":\"%s\",\"best_w4a4_us\":%.2f,\"w4a4_gbs\":%.1f,\"w4a4_pct_bw\":%.1f}",
                   b16_n.c_str(), b16_u, g16, 100.0 * g16 / bw_gbs,
                   b8_n.c_str(),  b8_u,  g8,  100.0 * g8  / bw_gbs,
                   b4_n.c_str(),  b4_u,  g4,  100.0 * g4  / bw_gbs);

            CHECK_CUDA(cudaFree(dA16)); CHECK_CUDA(cudaFree(dA8)); CHECK_CUDA(cudaFree(dA4));
            CHECK_CUDA(cudaFree(dAS4)); CHECK_CUDA(cudaFree(dAS)); CHECK_CUDA(cudaFree(dWS));
            CHECK_CUDA(cudaFree(dL));   CHECK_CUDA(cudaFree(dC));
        }
        CHECK_CUDA(cudaFree(dB)); CHECK_CUDA(cudaFree(dS));
    }
    printf("\n  ]\n}\n");
    CHECK_CUDA(cudaFree(flush_buf));
    CHECK_CUDA(cudaFree(sink));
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


def _pack_weights_all(w_codes: np.ndarray, w_sc_u8: np.ndarray) -> tuple[bytes, bytes, bytes, bytes]:
    """Offline Marlin-Sm120 exact warp-lane pre-packer for N % 64 == 0, K % 64 == 0.
    Returns (B_w4a16, B_w4a8, B_w4a4, S_pack).
    """
    N, K = w_codes.shape
    assert N % 64 == 0 and K % 64 == 0
    gn = N // 64
    k_tiles = K // 64
    wc = w_codes.reshape(gn, 4, 2, 8, k_tiles, 64)   # [gn, warp=4, nt=2, group=8, kt, k=64]
    b16 = np.empty((gn, k_tiles, 4, 32, 16), dtype=np.uint8)
    b8  = np.empty((gn, k_tiles, 4, 32, 16), dtype=np.uint8)
    b4  = np.empty((gn, k_tiles, 4, 32, 16), dtype=np.uint8)
    sp  = np.empty((gn, k_tiles, 4, 2, 8, 4), dtype=np.uint8)

    w_t = np.transpose(wc, (0, 4, 1, 2, 3, 5))  # [gn, kt, warp, nt, group, k=64]
    sc_t = np.transpose(w_sc_u8.reshape(gn, 4, 2, 8, k_tiles, 4), (0, 4, 1, 2, 3, 5))
    sp[...] = sc_t

    for lane in range(32):
        g = lane >> 2
        t = lane & 3
        # W4A16: nt in {0,1}, ks in {0..3}, b0=(16*ks+2*t, +1), b1=(16*ks+2*t+8, +9)
        pos = 0
        for nt in range(2):
            for ks in range(4):
                k0 = 16 * ks + t * 2
                k1 = k0 + 8
                b16[:, :, :, lane, pos] = w_t[:, :, :, nt, g, k0] | (w_t[:, :, :, nt, g, k0 + 1] << 4)
                pos += 1
                b16[:, :, :, lane, pos] = w_t[:, :, :, nt, g, k1] | (w_t[:, :, :, nt, g, k1 + 1] << 4)
                pos += 1
        # W4A8: nt in {0,1}, ks in {0,1}, b0=(32*ks+4*t .. +3), b1=(32*ks+16+4*t .. +3)
        pos = 0
        for nt in range(2):
            for ks in range(2):
                k0 = 32 * ks + t * 4
                k1 = k0 + 16
                for off in (k0, k0 + 2, k1, k1 + 2):
                    b8[:, :, :, lane, pos] = w_t[:, :, :, nt, g, off] | (w_t[:, :, :, nt, g, off + 1] << 4)
                    pos += 1
        # W4A4: nt in {0,1}, b0=(8*t .. +7), b1=(32+8*t .. +7)
        pos = 0
        for nt in range(2):
            for base in (t * 8, 32 + t * 8):
                for j in range(0, 8, 2):
                    b4[:, :, :, lane, pos] = w_t[:, :, :, nt, g, base + j] | (w_t[:, :, :, nt, g, base + j + 1] << 4)
                    pos += 1

    return b16.tobytes(), b8.tobytes(), b4.tobytes(), sp.tobytes()


def _quant_e2m1_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float32 [M, K] -> (packed_u8 [M, K/2], ue4m3_u8 [M, K/16])."""
    M, K = x.shape
    xb = x.reshape(M, K // 16, 16)
    amax = np.maximum(np.abs(xb).max(axis=-1, keepdims=True), 1e-12)
    sc_t = torch.from_numpy((amax / 6.0).clip(max=448.0)).to(torch.float8_e4m3fn)
    sc_u8 = sc_t.view(torch.uint8).numpy().squeeze(-1)
    sc_f = sc_t.float().numpy()
    scaled = xb / np.maximum(sc_f, 1e-12)
    idx = np.abs(scaled[..., None] - E2M1_TABLE).argmin(axis=-1).astype(np.uint8)
    idx_flat = idx.reshape(M, K)
    packed = (idx_flat[:, 0::2] | (idx_flat[:, 1::2] << 4)).astype(np.uint8)
    return packed, sc_u8


def _probe_sfa_mode(bin_p: pathlib.Path, tdir: pathlib.Path) -> tuple[int, dict[str, Any]]:
    """Mathematically verify exact PTX scale_vec::4X sfa/sfb lane mapping on non-uniform random data."""
    rng = np.random.default_rng(7)
    A_c = rng.integers(0, 16, size=(16, 64), dtype=np.uint8)
    B_c = rng.integers(0, 16, size=(8, 64), dtype=np.uint8)
    AS_t = torch.from_numpy(rng.uniform(0.05, 1.5, size=(16, 4)).astype(np.float32)).to(torch.float8_e4m3fn)
    BS_t = torch.from_numpy(rng.uniform(0.05, 1.5, size=(8, 4)).astype(np.float32)).to(torch.float8_e4m3fn)
    AS_u8 = AS_t.view(torch.uint8).numpy()
    BS_u8 = BS_t.view(torch.uint8).numpy()

    A_dq = (E2M1_TABLE[A_c].reshape(16, 4, 16) * AS_t.float().numpy()[:, :, None]).reshape(16, 64)
    B_dq = (E2M1_TABLE[B_c].reshape(8, 4, 16) * BS_t.float().numpy()[:, :, None]).reshape(8, 64)
    ref = A_dq @ B_dq.T

    pA = np.zeros((32, 4), dtype=np.uint32)
    pB = np.zeros((32, 2), dtype=np.uint32)
    pSFB = np.zeros(32, dtype=np.uint32)
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        def pack4(arr):
            v = 0
            for j in range(4):
                v |= (int(arr[j * 2]) | (int(arr[j * 2 + 1]) << 4)) << (j * 8)
            return v
        pA[lane, 0] = pack4(A_c[g, t * 8:t * 8 + 8])
        pA[lane, 1] = pack4(A_c[g + 8, t * 8:t * 8 + 8])
        pA[lane, 2] = pack4(A_c[g, 32 + t * 8:32 + t * 8 + 8])
        pA[lane, 3] = pack4(A_c[g + 8, 32 + t * 8:32 + t * 8 + 8])
        pB[lane, 0] = pack4(B_c[g, t * 8:t * 8 + 8])
        pB[lane, 1] = pack4(B_c[g, 32 + t * 8:32 + t * 8 + 8])
        pSFB[lane] = int(np.frombuffer(BS_u8[g].tobytes(), dtype=np.uint32)[0])

    pdir = tdir / "probe"
    pdir.mkdir(exist_ok=True)
    (pdir / "pA.bin").write_bytes(pA.tobytes())
    (pdir / "pB.bin").write_bytes(pB.tobytes())
    (pdir / "pSFB.bin").write_bytes(pSFB.tobytes())

    info: dict[str, Any] = {}
    best_mode, best_err = 0, 1e18
    for mode in (0, 1):
        pSFA = np.zeros(32, dtype=np.uint32)
        for lane in range(32):
            g, t = lane >> 2, lane & 3
            row = (g + 8) if ((t & 1) if mode == 0 else (t & 2)) else g
            pSFA[lane] = int(np.frombuffer(AS_u8[row].tobytes(), dtype=np.uint32)[0])
        (pdir / "pSFA.bin").write_bytes(pSFA.tobytes())
        rp = _run([str(bin_p), "probe", str(pdir)], timeout=30)
        if rp.returncode != 0:
            raise RuntimeError(f"probe failed: {rp.stderr}")
        raw = np.frombuffer((pdir / "pOut.bin").read_bytes(), dtype=np.float32).reshape(32, 4)
        got = np.zeros((16, 8), dtype=np.float32)
        for lane in range(32):
            g, t = lane >> 2, lane & 3
            got[g, t * 2 + 0] = raw[lane, 0]
            got[g, t * 2 + 1] = raw[lane, 1]
            got[g + 8, t * 2 + 0] = raw[lane, 2]
            got[g + 8, t * 2 + 1] = raw[lane, 3]
        err = float(np.abs(got - ref).max())
        cos = _cos_sim(torch.from_numpy(ref), torch.from_numpy(got))
        info[f"mode_{mode}"] = {"max_abs": round(err, 6), "cos_sim": round(cos, 7)}
        if err < best_err:
            best_err = err
            best_mode = mode
    return best_mode, info


def _run_parity(bin_p: pathlib.Path, tdir: pathlib.Path, M: int, N: int = 256, K: int = 512) -> dict[str, Any]:
    rng = np.random.default_rng(42 + M)
    A_f = rng.standard_normal((M, K)).astype(np.float32)
    A_bf16 = torch.from_numpy(A_f).to(torch.bfloat16)

    # W4A16 scaled FP16 activation
    amax = np.maximum(np.abs(A_bf16.float().numpy()).max(axis=-1, keepdims=True), 1e-12)
    a_sc16 = np.maximum(1.0, amax / 16384.0).astype(np.float32)
    A_fp16 = (A_bf16.float().numpy() / a_sc16).astype(np.float16)

    # W4A8 scaled FP8 activation
    a_sc8 = (amax / 240.0).astype(np.float32)
    A_fp8 = torch.from_numpy(A_bf16.float().numpy() / a_sc8).to(torch.float8_e4m3fn)

    # W4A4 quantized NVFP4 activation
    A_fp4, AS_u8 = _quant_e2m1_np(A_bf16.float().numpy())
    A_fp4_codes = np.empty((M, K), dtype=np.uint8)
    A_fp4_codes[:, 0::2] = A_fp4 & 0xF
    A_fp4_codes[:, 1::2] = A_fp4 >> 4
    AS_f = torch.from_numpy(AS_u8).view(torch.float8_e4m3fn).float().numpy()
    A_fp4_dq = (E2M1_TABLE[A_fp4_codes].reshape(M, K // 16, 16) * AS_f[:, :, None]).reshape(M, K)

    # Real random NVFP4 weights with non-uniform ue4m3 scales (0.05..0.5)
    w_codes = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
    w_sc_t = torch.from_numpy(rng.uniform(0.05, 0.45, size=(N, K // 16)).astype(np.float32)).to(torch.float8_e4m3fn)
    w_sc_u8 = w_sc_t.view(torch.uint8).numpy()
    w_dq = (E2M1_TABLE[w_codes].reshape(N, K // 16, 16) * w_sc_t.float().numpy()[:, :, None]).reshape(N, K)

    y_ref_16 = torch.from_numpy(A_bf16.float().numpy() @ w_dq.T)
    y_ref_4  = torch.from_numpy(A_fp4_dq @ w_dq.T)

    b16, b8, b4, sp = _pack_weights_all(w_codes, w_sc_u8)
    pdir = tdir / f"par_M{M}"
    pdir.mkdir(exist_ok=True)
    (pdir / "A_fp16.bin").write_bytes(A_fp16.tobytes())
    (pdir / "A_sc16.bin").write_bytes(a_sc16.squeeze(-1).tobytes())
    (pdir / "A_fp8.bin").write_bytes(A_fp8.view(torch.uint8).numpy().tobytes())
    (pdir / "A_sc8.bin").write_bytes(a_sc8.squeeze(-1).tobytes())
    (pdir / "A_fp4.bin").write_bytes(A_fp4.tobytes())
    (pdir / "A_sc4.bin").write_bytes(AS_u8.tobytes())
    (pdir / "B_pack_w4a16.bin").write_bytes(b16)
    (pdir / "B_pack_w4a8.bin").write_bytes(b8)
    (pdir / "B_pack_w4a4.bin").write_bytes(b4)
    (pdir / "S_pack.bin").write_bytes(sp)

    rp = _run([str(bin_p), "parity", str(pdir), str(M), str(N), str(K)], timeout=60)
    if rp.returncode != 0:
        raise RuntimeError(f"parity M={M} failed: {rp.stdout} {rp.stderr}")

    out: dict[str, Any] = {}
    for fam, ref in [("w4a16", y_ref_16), ("w4a8", y_ref_16), ("w4a4", y_ref_4)]:
        for sk in (1, 4):
            raw = (pdir / f"out_{fam}_sk{sk}.bin").read_bytes()
            yt = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(M, N).float()
            out[f"{fam}_sk{sk}"] = {
                "cos_sim": round(_cos_sim(ref, yt), 6),
                "max_abs": round(float((ref - yt).abs().max().item()), 4),
                "top1_agree": round(float((ref.argmax(-1) == yt.argmax(-1)).float().mean().item()), 4),
            }
    return out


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
    print('{"step": 5, "stage": "compile_probe"}')
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)

        # First build with SFA_MODE=0, probe exact hardware mapping, rebuild only if mode 1 wins!
        def build(sfa_mode: int) -> pathlib.Path:
            cu = tdir / f"marlin_{sfa_mode}.cu"
            bp = tdir / f"marlin_{sfa_mode}"
            cu.write_text(CUDA_SRC)
            cb = _run([
                "nvcc", "-O3", "-std=c++17",
                "-gencode", "arch=compute_120a,code=sm_120a",
                "--use_fast_math", f"-DSFA_MODE={sfa_mode}", "-Xptxas=-v",
                str(cu), "-o", str(bp),
            ], timeout=300)
            out_data[f"compile_rc_m{sfa_mode}"] = cb.returncode
            out_data[f"ptxas_m{sfa_mode}"] = "\n".join(
                ln for ln in cb.stderr.splitlines() if "Used " in ln or "spill" in ln or "entry function" in ln
            )[-3000:]
            if cb.returncode != 0:
                out_data["compile_err"] = (cb.stderr or cb.stdout)[-3000:]
                raise RuntimeError(out_data["compile_err"])
            return bp

        bp0 = build(0)
        sfa_mode, probe_info = _probe_sfa_mode(bp0, tdir)
        out_data["sfa_probe"] = {"winning_mode": sfa_mode, **probe_info}
        print("[marlin] sfa_probe:", json.dumps(out_data["sfa_probe"]))
        bp = bp0 if sfa_mode == 0 else build(1)

        # Strict parity across M=16 and M=32, SPLIT_K=1 and SPLIT_K=4
        print('{"step": 30, "stage": "parity_checks"}')
        par: dict[str, Any] = {}
        for M in (16, 32):
            par[f"M{M}"] = _run_parity(bp, tdir, M)
            print(f"[marlin] parity M={M}:", json.dumps(par[f"M{M}"]))
        out_data["parity"] = par

        # Hard parity gate check (record pass/fail clearly)
        gate_ok = True
        for M_key, pm in par.items():
            for k, v in pm.items():
                thresh = 0.9999 if k.startswith(("w4a16", "w4a4")) else 0.9990
                if v["cos_sim"] < thresh:
                    print(f"[marlin] PARITY FAIL {M_key}.{k}: cos={v['cos_sim']} < {thresh}")
                    gate_ok = False
        out_data["parity_gate_ok"] = gate_ok

        # Cold-L2 full 5-shape benchmark
        print('{"step": 55, "stage": "cold_l2_bench"}')
        rb = _run([str(bp)], timeout=300)
        if rb.returncode != 0:
            out_data["run_err"] = (rb.stderr or rb.stdout)[-1500:]
            print("[marlin] bench FAILED:", out_data["run_err"])
        else:
            parsed = json.loads(rb.stdout)
            out_data["bench"] = parsed["results"]
            smi = _run(["nvidia-smi", "--query-gpu=name,clocks.gr,clocks.mem,power.draw,power.limit,temperature.gpu,driver_version", "--format=csv,noheader"])
            out_data["nvidia_smi_post"] = smi.stdout.strip()
            for r in parsed["results"]:
                print(
                    f"[marlin] {r['shape']:9s} M={r['M']:2d} | bw={r['pure_bw_us']:6.2f}us ({r['pure_bw_gbs']:6.1f} GB/s) | "
                    f"w4a16={r['best_w4a16_us']:6.2f}us ({r['w4a16_pct_bw']:5.1f}%) | "
                    f"w4a8={r['best_w4a8_us']:6.2f}us ({r['w4a8_pct_bw']:5.1f}%) | "
                    f"w4a4={r['best_w4a4_us']:6.2f}us ({r['w4a4_pct_bw']:5.1f}%)"
                )

    # Compute projected ms/step vs f5
    if "bench" in out_data:
        meta = {s[0]: (s[3], s[4], s[5]) for s in SHAPES}
        proj: dict[str, Any] = {}
        for M in (16, 32):
            tot_lossless = 0.0   # W4A4 MLPs + W4A16 qkv/o_proj/lm_head
            tot_fp8 = 0.0        # W4A4 MLPs + W4A8 qkv/o_proj/lm_head
            tot_all_w4a4 = 0.0   # W4A4 everywhere (theoretical max)
            detail = {}
            for r in out_data["bench"]:
                if r["M"] != M:
                    continue
                sn = r["shape"]
                cnt, f5_16, f5_32 = meta[sn]
                f5 = f5_16 if M == 16 else f5_32
                is_mlp = sn in ("gate_up", "down_proj")
                us_ll = r["best_w4a4_us"] if is_mlp else r["best_w4a16_us"]
                us_f8 = r["best_w4a4_us"] if is_mlp else r["best_w4a8_us"]
                us_a4 = r["best_w4a4_us"]
                tot_lossless += (f5 - us_ll) * cnt / 1000.0
                tot_fp8      += (f5 - us_f8) * cnt / 1000.0
                tot_all_w4a4 += (f5 - us_a4) * cnt / 1000.0
                detail[sn] = {
                    "f5_us": f5,
                    "w4a16_us": r["best_w4a16_us"], "w4a16_pct_bw": r["w4a16_pct_bw"],
                    "w4a8_us": r["best_w4a8_us"],   "w4a8_pct_bw": r["w4a8_pct_bw"],
                    "w4a4_us": r["best_w4a4_us"],   "w4a4_pct_bw": r["w4a4_pct_bw"],
                    "saved_ll_ms": round((f5 - us_ll) * cnt / 1000.0, 3),
                    "saved_f8_ms": round((f5 - us_f8) * cnt / 1000.0, 3),
                }
            proj[f"M{M}"] = {
                "shapes": detail,
                "lossless_mix_saved_ms": round(tot_lossless, 3),
                "fp8_act_mix_saved_ms": round(tot_fp8, 3),
                "all_w4a4_saved_ms": round(tot_all_w4a4, 3),
            }
        out_data["projected_saved_ms_vs_f5"] = proj
        print("[marlin] PROJECTED SAVED ms/step vs f5:", json.dumps(proj, indent=2))

    out_data["elapsed_s"] = round(time.time() - t0, 1)
    pathlib.Path(args.out).write_text(json.dumps(out_data, indent=2))
    print(f"[marlin] wrote {args.out} in {out_data['elapsed_s']}s")
    print('{"step": 100, "stage": "done"}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
