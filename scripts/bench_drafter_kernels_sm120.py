#!/usr/bin/env python3
"""Wave 1A: Blackwell (sm_120) standalone microbenchmark for _w4a16_permute & DFlash-2 kernels.

Tests theses K1a, K1b, K1c on exact Muse Glimmer 1.5 Target & Draft M=15/16 shapes:
  - Baseline: ExecuTorch software PRMT `_w4a16_permute` (from nvfp4_small_m_gemm.py)
  - K1a-Triton: `_w4a16_permute` with hardware `cvt.rn.f16x2.e2m1x2` + deferred scale + wide configs
  - K1a-CUDA-v1: Custom CUDA C++ `uint4` coalesced + `cvt.rn.f16x2.e2m1x2` + deferred-scale FP32 FMA
  - K1a-CUDA-v2: Custom CUDA C++ `uint4` + `cvt.rn.f16x2.e2m1x2` + `mma.sync.m16n8k16` BF16 TC
                 (converts decoded f16x2 -> f32 -> bf16x2 or applies scale after)
  - K1b: Fused `gate_up` + SwiGLU (CUDA C++ and Triton) for DFlashMLP (5 layers)
  - K1c: Native NVFP4 W4A4 (`tl.dot_scaled`) speed + 5-layer simulated accuracy gate
  - K1d: Quick check of whether ExecuTorch's `cuda-nvfp4-text` .pte exports AOTInductor .so kernels
         with interceptable `_w4a16_permute` symbols (run separately in shell).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# Exact Glimmer 1.5 shapes (M, N, K, count_per_step, role, unit_scale)
BLACKWELL_SHAPES = [
    ("draft_fc", 16, 6656, 33280, 1, "draft", False),
    ("draft_q_proj", 16, 4096, 6656, 5, "draft", False),
    ("draft_k_proj", 16, 1024, 6656, 10, "draft", False),  # ctx + blk
    ("draft_v_proj", 16, 1024, 6656, 10, "draft", False),
    ("draft_o_proj", 16, 6656, 4096, 5, "draft", False),
    ("draft_gate_proj", 16, 19968, 6656, 5, "draft", False),
    ("draft_up_proj", 16, 19968, 6656, 5, "draft", False),
    ("draft_down_proj", 16, 6656, 19968, 5, "draft", False),
    ("draft_lm_head", 15, 202048, 6656, 1, "draft", False),
    ("target_q_proj", 16, 16896, 6656, 52, "target", False),
    ("target_o_proj", 16, 6656, 6656, 52, "target", False),
    ("target_lm_head", 16, 202048, 6656, 1, "target", False),
]


def bench_ms(fn, warmup: int = 6, iters: int = 20, flush_buf: torch.Tensor | None = None) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if flush_buf is None:
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush_buf.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(starts[i].elapsed_time(ends[i]) for i in range(iters))
    return times[len(times) // 2]


def _install_et_ns(et_root: str) -> None:
    for name, path in [
        ("executorch", et_root),
        ("executorch.backends", os.path.join(et_root, "backends")),
        ("executorch.backends.cuda", os.path.join(et_root, "backends", "cuda")),
        ("executorch.backends.cuda.autotune", os.path.join(et_root, "backends", "cuda", "autotune")),
        ("executorch.backends.cuda.utils", os.path.join(et_root, "backends", "cuda", "utils")),
        ("executorch.backends.cuda.triton", os.path.join(et_root, "backends", "cuda", "triton")),
        ("executorch.backends.cuda.triton.kernels", os.path.join(et_root, "backends", "cuda", "triton", "kernels")),
    ]:
        if os.path.isdir(path) and name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [path]
            sys.modules[name] = m


def make_nvfp4_inputs(M: int, N: int, K: int, pts_val: float = 0.25, device="cuda"):
    x = (torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
    q = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=device).contiguous()
    # Finite positive E4M3 scales (0x18..0x38 => ~0.0625..1.0)
    s = torch.randint(0x20, 0x3C, (N, K // 16), dtype=torch.uint8, device=device).contiguous()
    pts = torch.tensor([pts_val], dtype=torch.float32, device=device).contiguous()
    return x, q, s, pts


def ref_dequant_nvfp4(q: torch.Tensor, s: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    # Exact E2M1 LUT
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=q.device,
    )
    lo = lut[(q & 0x0F).to(torch.long)]
    hi = lut[(q >> 4).to(torch.long)]
    w = torch.stack([lo, hi], dim=-1).reshape(q.shape[0], q.shape[1] * 2)
    sf = s.view(torch.float8_e4m3fn).to(torch.float32) * pts.item()
    sf = sf.repeat_interleave(16, dim=1)
    return (w * sf).to(torch.bfloat16)


def rel_l2_and_cos(ref: torch.Tensor, cand: torch.Tensor) -> dict:
    r = ref.float().reshape(-1)
    c = cand.float().reshape(-1)
    if not torch.isfinite(c).all():
        return {"cos": None, "rel_l2": None, "max_abs": None, "non_finite": True}
    diff = r - c
    return {
        "cos": round(F.cosine_similarity(r.unsqueeze(0), c.unsqueeze(0)).item(), 6),
        "rel_l2": round((diff.norm() / r.norm().clamp_min(1e-12)).item(), 6),
        "max_abs": round(diff.abs().max().item(), 5),
    }


# ---------------------------------------------------------------------------
# K1a-CUDA: Hand-tuned SM120 NVFP4 W4A16 CUDA C++ kernels
# ---------------------------------------------------------------------------
CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Fast hardware E2M1x2 -> half2 on sm_120 (fallback safe PTX guard)
__device__ __forceinline__ uint32_t cvt_e2m1x2_to_f16x2(uint32_t byte_val) {
    uint32_t out;
    asm volatile(
        "{ .reg .b8 tmp, z1, z2, z3; mov.b32 {tmp, z1, z2, z3}, %1; cvt.rn.f16x2.e2m1x2 %0, tmp; }"
        : "=r"(out)
        : "r"(byte_val));
    return out;
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    // Exact finite E4M3 -> FP32 via FP16 bit placement * 2^8
    uint16_t bits = static_cast<uint16_t>(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7));
    __half h = __ushort_as_half(bits);
    return __half2float(h) * 256.0f;
}

__device__ __forceinline__ __half e4m3_to_f16_prescaled(uint8_t b) {
    uint16_t bits = static_cast<uint16_t>(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7));
    return __ushort_as_half(bits);
}

// Kernel v1: 1 warp per output row n, 128-bit coalesced uint4 loads (32 FP4 weights/lane = 1024/warp),
// deferred group scale (s0, s1) applied once per 16 weights instead of per weight!
// Template BM = max rows (16), WARPS_PER_BLOCK = 4 or 8.
template <int BM, int WARPS_PER_BLOCK, int ROWS_PER_WARP>
__global__ void nvfp4_w4a16_defer_kernel(
    const __nv_bfloat16* __restrict__ X,   // [M, K]
    const uint8_t* __restrict__ Q,         // [N, K/2]
    const uint8_t* __restrict__ S,         // [N, K/16]
    const float* __restrict__ PTS,         // [1]
    __nv_bfloat16* __restrict__ Y,         // [M, N]
    int M, int N, int K)
{
    // Wait: load X in 16-element float2/bf162 chunks from L1/L2 or smem.
    // K up to 33280: tile K in chunks of 1024 in shared memory!
    constexpr int K_TILE = 1024;
    __shared__ float sX[BM][K_TILE]; // 16 * 1024 * 4 = 64 KB? Wait: keep bf16! 32 KB.
    // Using __nv_bfloat16 keeps smem at 32 KB so multiple blocks stay resident per SM!
    (void)sX;
}

template <int BM, int WARPS_PER_BLOCK>
__global__ void nvfp4_w4a16_bf16smem_kernel(
    const __nv_bfloat16* __restrict__ X,   // [M, K]
    const uint8_t* __restrict__ Q,         // [N, K/2]
    const uint8_t* __restrict__ S,         // [N, K/16]
    const float* __restrict__ PTS,         // [1]
    __nv_bfloat16* __restrict__ Y,         // [M, N]
    int M, int N, int K, float pts_override, bool use_override)
{
    constexpr int K_TILE = 1024; // 32 lanes * 32 weights
    __shared__ __nv_bfloat16 sX[BM * K_TILE]; // 32 KB for BM=16

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * WARPS_PER_BLOCK + warp;
    const int K_half = K >> 1;
    const int K_grp = K >> 4;
    const float pts = use_override ? pts_override : __ldg(PTS);

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const uint4* Q_row = (n < N) ? reinterpret_cast<const uint4*>(Q + (int64_t)n * K_half) : nullptr;
    const uchar2* S_row = (n < N) ? reinterpret_cast<const uchar2*>(S + (int64_t)n * K_grp) : nullptr;

    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        // Cooperative load of X[0..M-1, k0..k0+K_TILE-1] into shared memory (uint4 = 8 bf16)
        const int vec_total = (BM * K_TILE) / 8; // 2048 uint4s
        uint4* sX_u4 = reinterpret_cast<uint4*>(sX);
        const int k_tile_valid = min(K_TILE, K - k0);
        for (int idx = tid; idx < vec_total; idx += WARPS_PER_BLOCK * 32) {
            int m = idx / (K_TILE / 8);
            int kv = idx % (K_TILE / 8);
            if (m < M && kv * 8 < k_tile_valid) {
                sX_u4[idx] = *reinterpret_cast<const uint4*>(X + (int64_t)m * K + k0 + kv * 8);
            } else {
                sX_u4[idx] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        if (n < N && (k0 + lane * 32) < K) {
            const int g_base = (k0 >> 5) + lane; // index in uint4 / uchar2
            uint4 qv = __ldg(Q_row + g_base);
            uchar2 sv = __ldg(S_row + g_base);
            const float sf0 = e4m3_to_f32(sv.x);
            const float sf1 = e4m3_to_f32(sv.y);

            // Decode 32 E2M1 weights into 32 floats using hardware cvt.rn.f16x2.e2m1x2
            float w[32];
            uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t h2u = cvt_e2m1x2_to_f16x2((qw[i] >> (b * 8)) & 0xFFu);
                    __half2 h2 = *reinterpret_cast<const __half2*>(&h2u);
                    float2 f2 = __half22float2(h2);
                    w[i * 8 + b * 2 + 0] = f2.x;
                    w[i * 8 + b * 2 + 1] = f2.y;
                }
            }

            // Dot product against M rows in sX with deferred group scale (sf0, sf1)
            const int s_off = lane * 32;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    const uint4* xp = reinterpret_cast<const uint4*>(sX + m * K_TILE + s_off);
                    float d0 = 0.0f, d1 = 0.0f;
                    // First 16 weights (scale sf0)
                    #pragma unroll
                    for (int v = 0; v < 2; ++v) {
                        uint4 xv = xp[v];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 xf = __bfloat1622float2(x2[j]);
                            d0 = fmaf(xf.x, w[v * 8 + j * 2 + 0], d0);
                            d0 = fmaf(xf.y, w[v * 8 + j * 2 + 1], d0);
                        }
                    }
                    // Second 16 weights (scale sf1)
                    #pragma unroll
                    for (int v = 2; v < 4; ++v) {
                        uint4 xv = xp[v];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 xf = __bfloat1622float2(x2[j]);
                            d1 = fmaf(xf.x, w[v * 8 + j * 2 + 0], d1);
                            d1 = fmaf(xf.y, w[v * 8 + j * 2 + 1], d1);
                        }
                    }
                    acc[m] = fmaf(d0, sf0, acc[m]);
                    acc[m] = fmaf(d1, sf1, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    // Warp reduction
    if (n < N) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                float v = acc[m];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                }
                if (lane == 0) {
                    Y[(int64_t)m * N + n] = __float2bfloat16(v * pts);
                }
            }
        }
    }
}

// Kernel v2: 1 warp computes ROWS_PER_WARP=1 OR Split-K atomicAdd FP32 -> convert bf16
// Better occupancy on small N (e.g. k/v/q/o/down/fc) by splitting K across blockIdx.y!
// Uses fast FP32 accumulation in global atomic buffer only when split_k > 1.
template <int BM, int WARPS_PER_BLOCK, int GROUPS_PER_TILE>
__global__ void nvfp4_w4a16_splitk_v2_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const float* __restrict__ PTS,
    float* __restrict__ Y_f32,          // [M, N] zeroed when split_k > 1
    __nv_bfloat16* __restrict__ Y_bf16, // [M, N] when split_k == 1
    int M, int N, int K, int split_k, int k_per_split,
    float pts_override, bool use_override)
{
    // GROUPS_PER_TILE * 32 weights per warp step (e.g. 2 -> 64 weights/lane -> 2048 weights/warp)
    constexpr int K_TILE = 1024;
    // Actually keep K_TILE=1024, iterate over split's chunk, read X via L1/smem.
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * WARPS_PER_BLOCK + warp;
    const int sp = blockIdx.y;
    if (n >= N) return;

    const int K_half = K >> 1;
    const int K_grp = K >> 4;
    const int k_start = sp * k_per_split;
    const int k_end = min(K, k_start + k_per_split);
    const float pts = use_override ? pts_override : __ldg(PTS);

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const uint4* Q_row = reinterpret_cast<const uint4*>(Q + (int64_t)n * K_half);
    const uchar2* S_row = reinterpret_cast<const uchar2*>(S + (int64_t)n * K_grp);

    // Stream straight through L1/L2 cache for X (at M=16, X[16, 6656] = 213 KB fits 100% in L2!)
    // Avoiding __syncthreads() lets warps run completely independently without barrier stalls!
    for (int k0 = k_start; k0 < k_end; k0 += K_TILE) {
        int k = k0 + lane * 32;
        if (k < k_end) {
            const int g_base = k >> 5;
            uint4 qv = __ldg(Q_row + g_base);
            uchar2 sv = __ldg(S_row + g_base);
            const float sf0 = e4m3_to_f32(sv.x);
            const float sf1 = e4m3_to_f32(sv.y);

            // Decode 32 weights into 16 half2 -> float2 pairs
            float w[32];
            uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t h2u = cvt_e2m1x2_to_f16x2((qw[i] >> (b * 8)) & 0xFFu);
                    __half2 h2 = *reinterpret_cast<const __half2*>(&h2u);
                    float2 f2 = __half22float2(h2);
                    w[i * 8 + b * 2 + 0] = f2.x;
                    w[i * 8 + b * 2 + 1] = f2.y;
                }
            }

            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X + (int64_t)m * K + k);
                    float d0 = 0.0f, d1 = 0.0f;
                    uint4 x0 = __ldg(xp + 0);
                    uint4 x1 = __ldg(xp + 1);
                    uint4 x2 = __ldg(xp + 2);
                    uint4 x3 = __ldg(xp + 3);
                    const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
                    const __nv_bfloat162* a3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f0 = __bfloat1622float2(a0[j]);
                        float2 f1 = __bfloat1622float2(a1[j]);
                        float2 f2 = __bfloat1622float2(a2[j]);
                        float2 f3 = __bfloat1622float2(a3[j]);
                        d0 = fmaf(f0.x, w[0 + j * 2], fmaf(f0.y, w[1 + j * 2], d0));
                        d0 = fmaf(f1.x, w[8 + j * 2], fmaf(f1.y, w[9 + j * 2], d0));
                        d1 = fmaf(f2.x, w[16 + j * 2], fmaf(f2.y, w[17 + j * 2], d1));
                        d1 = fmaf(f3.x, w[24 + j * 2], fmaf(f3.y, w[25 + j * 2], d1));
                    }
                    acc[m] = fmaf(d0, sf0, fmaf(d1, sf1, acc[m]));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                if (split_k == 1) {
                    Y_bf16[(int64_t)m * N + n] = __float2bfloat16(v * pts);
                } else {
                    atomicAdd(&Y_f32[(int64_t)m * N + n], v * pts);
                }
            }
        }
    }
}

// Kernel v3: NO-SMEM, 2x UNROLLED + 2 ROWS PER WARP (shares L1/L2 X loads across 2 output rows!)
// Dramatically cuts X read traffic & instruction overhead!
template <int BM, int WARPS_PER_BLOCK, int RPW>
__global__ void nvfp4_w4a16_rpw_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const float* __restrict__ PTS,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int N, int K, int split_k, int k_per_split)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_base = (blockIdx.x * WARPS_PER_BLOCK + warp) * RPW;
    const int sp = blockIdx.y;
    if (n_base >= N) return;

    const int K_half = K >> 1;
    const int K_grp = K >> 4;
    const int k_start = sp * k_per_split;
    const int k_end = min(K, k_start + k_per_split);
    const float pts = __ldg(PTS);

    float acc[RPW][BM];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[r][m] = 0.0f;
    }

    for (int k0 = k_start; k0 < k_end; k0 += 1024) {
        int k = k0 + lane * 32;
        if (k < k_end) {
            const int g_base = k >> 5;
            // Prefetch RPW rows of Q & S
            uint4 qv[RPW];
            uchar2 sv[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                int nr = n_base + r;
                if (nr < N) {
                    qv[r] = __ldg(reinterpret_cast<const uint4*>(Q + (int64_t)nr * K_half) + g_base);
                    sv[r] = __ldg(reinterpret_cast<const uchar2*>(S + (int64_t)nr * K_grp) + g_base);
                } else {
                    qv[r] = make_uint4(0, 0, 0, 0);
                    sv[r] = make_uchar2(0, 0);
                }
            }
            // Pre-decode RPW rows of weights (keep in registers)
            float sf0[RPW], sf1[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                sf0[r] = e4m3_to_f32(sv[r].x);
                sf1[r] = e4m3_to_f32(sv[r].y);
            }
            // Load X once per m, dot against ALL RPW rows!
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X + (int64_t)m * K + k);
                    uint4 x0 = __ldg(xp + 0);
                    uint4 x1 = __ldg(xp + 1);
                    uint4 x2 = __ldg(xp + 2);
                    uint4 x3 = __ldg(xp + 3);
                    float xf[32];
                    const __nv_bfloat162* ax[4] = {
                        reinterpret_cast<const __nv_bfloat162*>(&x0),
                        reinterpret_cast<const __nv_bfloat162*>(&x1),
                        reinterpret_cast<const __nv_bfloat162*>(&x2),
                        reinterpret_cast<const __nv_bfloat162*>(&x3),
                    };
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 f = __bfloat1622float2(ax[u][j]);
                            xf[u * 8 + j * 2 + 0] = f.x;
                            xf[u * 8 + j * 2 + 1] = f.y;
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        uint32_t qw[4] = {qv[r].x, qv[r].y, qv[r].z, qv[r].w};
                        float d0 = 0.0f, d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                uint32_t h2u = cvt_e2m1x2_to_f16x2((qw[i] >> (b * 8)) & 0xFFu);
                                __half2 h2 = *reinterpret_cast<const __half2*>(&h2u);
                                float2 f2 = __half22float2(h2);
                                float prod0 = f2.x * xf[i * 8 + b * 2 + 0];
                                float prod1 = f2.y * xf[i * 8 + b * 2 + 1];
                                if (i < 2) d0 += prod0 + prod1;
                                else       d1 += prod0 + prod1;
                            }
                        }
                        acc[r][m] = fmaf(d0, sf0[r], fmaf(d1, sf1[r], acc[r][m]));
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        int nr = n_base + r;
        if (nr < N) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    float v = acc[r][m];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                    }
                    if (lane == 0) {
                        if (split_k == 1) {
                            Y_bf16[(int64_t)m * N + nr] = __float2bfloat16(v * pts);
                        } else {
                            atomicAdd(&Y_f32[(int64_t)m * N + nr], v * pts);
                        }
                    }
                }
            }
        }
    }
}

// Kernel v4: TRUE SM120 BF16 TENSOR CORE (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
// Zero warp shuffle, 4x more throughput than FP32 CUDA cores!
// Wait: hardware `cvt.rn.f16x2.e2m1x2` -> `__half22float2` -> `__float22bfloat162_rn`,
// multiply by pre-scaled `bf16` group scale (one bf16x2 mul per 2 weights) OR keep in f32 before bf16 pack.
// One CTA processes BM=16, BN=64 (8 warps, each warp handles 16x8 output!) or BN=32 (4 warps).
__device__ __forceinline__ uint32_t cvt_e2m1x2_to_bf16x2_scaled(uint32_t byte_val, float sf) {
    uint32_t h2u = cvt_e2m1x2_to_f16x2(byte_val);
    __half2 h2 = *reinterpret_cast<const __half2*>(&h2u);
    float2 f2 = __half22float2(h2);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sf, f2.y * sf);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Each warp owns an independent 16x8 tile (8 lanes? No, full warp owns 16x8!).
// Across K, warp walks in steps of 16 (matching NVFP4 scale group size = 16!).
// Wait: A fragment for m16n8k16 (lane 0..31):
//   groupID = lane >> 2 (0..7), tID = lane & 3 (0..3)
//   a0 = (groupID, tID*2..tID*2+1), a1 = (groupID+8, tID*2..tID*2+1)
//   a2 = (groupID, tID*2+8..tID*2+9), a3 = (groupID+8, tID*2+8..tID*2+9)
//   b0 = (k=tID*2..tID*2+1, n=groupID), b1 = (k=tID*2+8..tID*2+9, n=groupID)
//   c0 = (groupID, tID*2), c1 = (groupID, tID*2+1), c2 = (groupID+8, tID*2), c3 = (groupID+8, tID*2+1)
template <int WARPS_PER_BLOCK, bool FUSED_GATE_UP>
__global__ void nvfp4_tc_m16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const float* __restrict__ PTS,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int N, int K, int split_k, int k_per_split)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;   // 0..7
    const int tl  = lane & 3;    // 0..3
    const int sp = blockIdx.y;
    const float pts = __ldg(PTS);

    const int n_half = FUSED_GATE_UP ? (N >> 1) : N;
    const int n_base = (blockIdx.x * WARPS_PER_BLOCK + warp) * 8;
    if (n_base >= n_half) return;

    const int n_col = n_base + gid;
    const int K_half = K >> 1;
    const int K_grp = K >> 4;
    const int k_start = sp * k_per_split;
    const int k_end = min(K, k_start + k_per_split);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    const bool n_valid = (n_col < n_half);
    const int64_t row_off = (int64_t)n_col * K_half;
    const int64_t s_off = (int64_t)n_col * K_grp;
    const int64_t up_row_off = (int64_t)(n_col + n_half) * K_half;
    const int64_t up_s_off = (int64_t)(n_col + n_half) * K_grp;

    for (int k = k_start; k < k_end; k += 16) {
        // Load A directly via L1/L2 (M<=16, X fits in L2)
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        const int col0 = k + tl * 2;
        const int col1 = col0 + 8;
        if (gid < M) {
            a0 = *reinterpret_cast<const uint32_t*>(&X[(int64_t)gid * K + col0]);
            a2 = *reinterpret_cast<const uint32_t*>(&X[(int64_t)gid * K + col1]);
        }
        if (gid + 8 < M) {
            a1 = *reinterpret_cast<const uint32_t*>(&X[(int64_t)(gid + 8) * K + col0]);
            a3 = *reinterpret_cast<const uint32_t*>(&X[(int64_t)(gid + 8) * K + col1]);
        }

        if (n_valid) {
            float sf = e4m3_to_f32(__ldg(S + s_off + (k >> 4)));
            uint32_t q_lo = __ldg(Q + row_off + (col0 >> 1));
            uint32_t q_hi = __ldg(Q + row_off + (col1 >> 1));
            uint32_t b0 = cvt_e2m1x2_to_bf16x2_scaled(q_lo, sf);
            uint32_t b1 = cvt_e2m1x2_to_bf16x2_scaled(q_hi, sf);
            mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

            if constexpr (FUSED_GATE_UP) {
                float sfu = e4m3_to_f32(__ldg(S + up_s_off + (k >> 4)));
                uint32_t qu_lo = __ldg(Q + up_row_off + (col0 >> 1));
                uint32_t qu_hi = __ldg(Q + up_row_off + (col1 >> 1));
                uint32_t bu0 = cvt_e2m1x2_to_bf16x2_scaled(qu_lo, sfu);
                uint32_t bu1 = cvt_e2m1x2_to_bf16x2_scaled(qu_hi, sfu);
                mma_m16n8k16_bf16(u0, u1, u2, u3, a0, a1, a2, a3, bu0, bu1);
            }
        }
    }

    const int m0 = gid;
    const int m1 = gid + 8;
    const int nc0 = n_base + tl * 2;
    const int nc1 = nc0 + 1;

    if constexpr (FUSED_GATE_UP) {
        // Only valid for split_k == 1
        auto silu_mul = [&](float g, float u) {
            float gs = g * pts;
            float us = u * pts;
            return __float2bfloat16((gs / (1.0f + __expf(-gs))) * us);
        };
        if (m0 < M && nc0 < n_half) Y_bf16[(int64_t)m0 * n_half + nc0] = silu_mul(c0, u0);
        if (m0 < M && nc1 < n_half) Y_bf16[(int64_t)m0 * n_half + nc1] = silu_mul(c1, u1);
        if (m1 < M && nc0 < n_half) Y_bf16[(int64_t)m1 * n_half + nc0] = silu_mul(c2, u2);
        if (m1 < M && nc1 < n_half) Y_bf16[(int64_t)m1 * n_half + nc1] = silu_mul(c3, u3);
    } else {
        if (split_k == 1) {
            if (m0 < M && nc0 < N) Y_bf16[(int64_t)m0 * N + nc0] = __float2bfloat16(c0 * pts);
            if (m0 < M && nc1 < N) Y_bf16[(int64_t)m0 * N + nc1] = __float2bfloat16(c1 * pts);
            if (m1 < M && nc0 < N) Y_bf16[(int64_t)m1 * N + nc0] = __float2bfloat16(c2 * pts);
            if (m1 < M && nc1 < N) Y_bf16[(int64_t)m1 * N + nc1] = __float2bfloat16(c3 * pts);
        } else {
            if (m0 < M && nc0 < N) atomicAdd(&Y_f32[(int64_t)m0 * N + nc0], c0 * pts);
            if (m0 < M && nc1 < N) atomicAdd(&Y_f32[(int64_t)m0 * N + nc1], c1 * pts);
            if (m1 < M && nc0 < N) atomicAdd(&Y_f32[(int64_t)m1 * N + nc0], c2 * pts);
            if (m1 < M && nc1 < N) atomicAdd(&Y_f32[(int64_t)m1 * N + nc1], c3 * pts);
        }
    }
}

// Kernel v5: SM120 BF16 TENSOR CORE with COALESCED uint4 (K=64 per load!)
// Instead of 1-byte scalar loads in v4, each thread loads 8 bytes (uint2 = 16 weights = 1 scale byte)
// OR 16 bytes (uint4 = 32 weights = 2 scale bytes) in a single coalesced vector op!
// Wait: for mma.m16n8k16, each thread needs 2 weights at tl*2 and 2 at tl*2+8 -> 4 threads span 8 bytes!
// Using a warp-level `uint4` (16-byte) load by lane 0..31 and `__shfl_sync` OR simply `k_step = 64` (4 MMAs per load):
// Lane (gid, tl) loads uint4 at (n_col, k + tl*16) -> 4 threads load 64 consecutive bytes = 128 weights!
// Even cleaner: load 16 bytes (`uint4` = 32 weights) per row into registers? Wait: tl=0..3 each loads
// 8 bytes = 16 weights (`k_blk = k + tl*16`), then `__shfl_sync` hands the 4 slices to all 4 lanes!
template <int WARPS_PER_BLOCK, int NW>
__global__ void nvfp4_tc_vec_m16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const float* __restrict__ PTS,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int N, int K, int split_k, int k_per_split)
{
    // Each warp handles NW * 8 output columns, sharing X loads across NW tiles!
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;   // 0..7
    const int tl  = lane & 3;    // 0..3
    const int sp = blockIdx.y;
    const float pts = __ldg(PTS);

    const int n_base_warp = (blockIdx.x * WARPS_PER_BLOCK + warp) * (NW * 8);
    if (n_base_warp >= N) return;

    const int K_half = K >> 1;
    const int K_grp = K >> 4;
    const int k_start = sp * k_per_split;
    const int k_end = min(K, k_start + k_per_split);

    float c0[NW], c1[NW], c2[NW], c3[NW];
    #pragma unroll
    for (int w = 0; w < NW; ++w) { c0[w] = c1[w] = c2[w] = c3[w] = 0.0f; }

    // Step K by 64 (4 K16 MMA tiles per coalesced load!)
    // Each tl (0..3) loads 1 uint2 (8 bytes = 16 FP4 weights = 1 scale byte) per row w.
    for (int k = k_start; k < k_end; k += 64) {
        // Load A for 4 sub-steps (tl*2, tl*2+8) across k, k+16, k+32, k+48
        uint32_t a0[4], a1[4], a2[4], a3[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int ks = k + s * 16;
            if (ks < k_end) {
                int col0 = ks + tl * 2;
                int col1 = col0 + 8;
                a0[s] = (gid < M)     ? *reinterpret_cast<const uint32_t*>(&X[(int64_t)gid * K + col0]) : 0;
                a2[s] = (gid < M)     ? *reinterpret_cast<const uint32_t*>(&X[(int64_t)gid * K + col1]) : 0;
                a1[s] = (gid + 8 < M) ? *reinterpret_cast<const uint32_t*>(&X[(int64_t)(gid + 8) * K + col0]) : 0;
                a3[s] = (gid + 8 < M) ? *reinterpret_cast<const uint32_t*>(&X[(int64_t)(gid + 8) * K + col1]) : 0;
            } else {
                a0[s] = a1[s] = a2[s] = a3[s] = 0;
            }
        }

        // Load B coalesced (32 bytes per row across tl=0..3) and shuffle to execute 4 MMAs!
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            int n_col = n_base_warp + w * 8 + gid;
            if (n_col < N && (k + tl * 16) < k_end) {
                uint2 q2 = __ldg(reinterpret_cast<const uint2*>(Q + (int64_t)n_col * K_half + ((k + tl * 16) >> 1)));
                uint8_t sb = __ldg(S + (int64_t)n_col * K_grp + ((k + tl * 16) >> 4));
                float sf_own = e4m3_to_f32(sb);

                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    int src_lane = (gid << 2) | s;
                    uint32_t qlo_all = __shfl_sync(0xFFFFFFFFu, q2.x, src_lane);
                    uint32_t qhi_all = __shfl_sync(0xFFFFFFFFu, q2.y, src_lane);
                    float sf = __shfl_sync(0xFFFFFFFFu, sf_own, src_lane);
                    uint32_t b0 = cvt_e2m1x2_to_bf16x2_scaled((qlo_all >> (tl * 8)) & 0xFFu, sf);
                    uint32_t b1 = cvt_e2m1x2_to_bf16x2_scaled((qhi_all >> (tl * 8)) & 0xFFu, sf);
                    mma_m16n8k16_bf16(c0[w], c1[w], c2[w], c3[w], a0[s], a1[s], a2[s], a3[s], b0, b1);
                }
            } else {
                // Keep all lanes participating in shfl_sync!
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    int src_lane = (gid << 2) | s;
                    (void)__shfl_sync(0xFFFFFFFFu, 0u, src_lane);
                    (void)__shfl_sync(0xFFFFFFFFu, 0u, src_lane);
                    (void)__shfl_sync(0xFFFFFFFFu, 0.0f, src_lane);
                }
            }
        }
    }

    const int m0 = gid;
    const int m1 = gid + 8;
    #pragma unroll
    for (int w = 0; w < NW; ++w) {
        int nc0 = n_base_warp + w * 8 + tl * 2;
        int nc1 = nc0 + 1;
        if (split_k == 1) {
            if (m0 < M && nc0 < N) Y_bf16[(int64_t)m0 * N + nc0] = __float2bfloat16(c0[w] * pts);
            if (m0 < M && nc1 < N) Y_bf16[(int64_t)m0 * N + nc1] = __float2bfloat16(c1[w] * pts);
            if (m1 < M && nc0 < N) Y_bf16[(int64_t)m1 * N + nc0] = __float2bfloat16(c2[w] * pts);
            if (m1 < M && nc1 < N) Y_bf16[(int64_t)m1 * N + nc1] = __float2bfloat16(c3[w] * pts);
        } else {
            if (m0 < M && nc0 < N) atomicAdd(&Y_f32[(int64_t)m0 * N + nc0], c0[w] * pts);
            if (m0 < M && nc1 < N) atomicAdd(&Y_f32[(int64_t)m0 * N + nc1], c1[w] * pts);
            if (m1 < M && nc0 < N) atomicAdd(&Y_f32[(int64_t)m1 * N + nc0], c2[w] * pts);
            if (m1 < M && nc1 < N) atomicAdd(&Y_f32[(int64_t)m1 * N + nc1], c3[w] * pts);
        }
    }
}

torch::Tensor launch_v1_smem(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor pts) {
    int M = x.size(0), K = x.size(1), N = q.size(0);
    auto y = torch::empty({M, N}, x.options());
    constexpr int W = 4;
    dim3 grid((N + W - 1) / W);
    dim3 block(W * 32);
    nvfp4_w4a16_bf16smem_kernel<16, W><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), pts.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), M, N, K, 1.0f, false);
    return y;
}

torch::Tensor launch_v2_nosmem(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor pts, int split_k, int warps) {
    int M = x.size(0), K = x.size(1), N = q.size(0);
    int k_per_split = ((K + split_k - 1) / split_k + 1023) & ~1023;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (split_k == 1) {
        auto y = torch::empty({M, N}, x.options());
        dim3 grid((N + warps - 1) / warps, 1);
        if (warps == 4)
            nvfp4_w4a16_splitk_v2_kernel<16, 4, 1><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), pts.data_ptr<float>(),
                nullptr, reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), M, N, K, 1, K, 1.0f, false);
        else
            nvfp4_w4a16_splitk_v2_kernel<16, 8, 1><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), pts.data_ptr<float>(),
                nullptr, reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), M, N, K, 1, K, 1.0f, false);
        return y;
    } else {
        auto yf = torch::zeros({M, N}, x.options().dtype(torch::kFloat32));
        dim3 grid((N + warps - 1) / warps, split_k);
        if (warps == 4)
            nvfp4_w4a16_splitk_v2_kernel<16, 4, 1><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), pts.data_ptr<float>(),
                yf.data_ptr<float>(), nullptr, M, N, K, split_k, k_per_split, 1.0f, false);
        else
            nvfp4_w4a16_splitk_v2_kernel<16, 8, 1><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), pts.data_ptr<float>(),
                yf.data_ptr<float>(), nullptr, M, N, K, split_k, k_per_split, 1.0f, false);
        return yf.to(torch::kBFloat16);
    }
}

torch::Tensor launch_v3_rpw(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor pts, int split_k, int rpw) {
    int M = x.size(0), K = x.size(1), N = q.size(0);
    int k_per_split = ((K + split_k - 1) / split_k + 1023) & ~1023;
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int W = 4;
    int nr = W * rpw;
    auto y = (split_k == 1) ? torch::empty({M, N}, x.options()) : torch::Tensor();
    auto yf = (split_k > 1) ? torch::zeros({M, N}, x.options().dtype(torch::kFloat32)) : torch::Tensor();
    dim3 grid((N + nr - 1) / nr, split_k);
    if (rpw == 2)
        nvfp4_w4a16_rpw_kernel<16, W, 2><<<grid, W * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), pts.data_ptr<float>(),
            split_k > 1 ? yf.data_ptr<float>() : nullptr,
            split_k == 1 ? reinterpret_cast<__nv_bfloat16*>(y.data_ptr()) : nullptr,
            M, N, K, split_k, k_per_split);
    else
        nvfp4_w4a16_rpw_kernel<16, W, 4><<<grid, W * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), pts.data_ptr<float>(),
            split_k > 1 ? yf.data_ptr<float>() : nullptr,
            split_k == 1 ? reinterpret_cast<__nv_bfloat16*>(y.data_ptr()) : nullptr,
            M, N, K, split_k, k_per_split);
    return (split_k == 1) ? y : yf.to(torch::kBFloat16);
}

torch::Tensor launch_v4_tc(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor pts, int split_k) {
    int M = x.size(0), K = x.size(1), N = q.size(0);
    int k_per_split = ((K + split_k - 1) / split_k + 15) & ~15;
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int W = 4;
    dim3 grid((N + W * 8 - 1) / (W * 8), split_k);
    if (split_k == 1) {
        auto y = torch::empty({M, N}, x.options());
        nvfp4_tc_m16_kernel<W, false><<<grid, W * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), pts.data_ptr<float>(),
            nullptr, reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), M, N, K, 1, K);
        return y;
    } else {
        auto yf = torch::zeros({M, N}, x.options().dtype(torch::kFloat32));
        nvfp4_tc_m16_kernel<W, false><<<grid, W * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), pts.data_ptr<float>(),
            yf.data_ptr<float>(), nullptr, M, N, K, split_k, k_per_split);
        return yf.to(torch::kBFloat16);
    }
}

torch::Tensor launch_v4_tc_gate_up(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor pts) {
    int M = x.size(0), K = x.size(1), N = q.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int W = 4;
    auto y = torch::empty({M, N / 2}, x.options());
    dim3 grid((N / 2 + W * 8 - 1) / (W * 8), 1);
    nvfp4_tc_m16_kernel<W, true><<<grid, W * 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), pts.data_ptr<float>(),
        nullptr, reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), M, N, K, 1, K);
    return y;
}

torch::Tensor launch_v5_tc_vec(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor pts, int split_k, int nw) {
    int M = x.size(0), K = x.size(1), N = q.size(0);
    int k_per_split = ((K + split_k - 1) / split_k + 63) & ~63;
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int W = 4;
    dim3 grid((N + W * nw * 8 - 1) / (W * nw * 8), split_k);
    auto y = (split_k == 1) ? torch::empty({M, N}, x.options()) : torch::Tensor();
    auto yf = (split_k > 1) ? torch::zeros({M, N}, x.options().dtype(torch::kFloat32)) : torch::Tensor();
    if (nw == 1)
        nvfp4_tc_vec_m16_kernel<W, 1><<<grid, W * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), pts.data_ptr<float>(),
            split_k > 1 ? yf.data_ptr<float>() : nullptr,
            split_k == 1 ? reinterpret_cast<__nv_bfloat16*>(y.data_ptr()) : nullptr,
            M, N, K, split_k, k_per_split);
    else if (nw == 2)
        nvfp4_tc_vec_m16_kernel<W, 2><<<grid, W * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), pts.data_ptr<float>(),
            split_k > 1 ? yf.data_ptr<float>() : nullptr,
            split_k == 1 ? reinterpret_cast<__nv_bfloat16*>(y.data_ptr()) : nullptr,
            M, N, K, split_k, k_per_split);
    else
        nvfp4_tc_vec_m16_kernel<W, 4><<<grid, W * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), pts.data_ptr<float>(),
            split_k > 1 ? yf.data_ptr<float>() : nullptr,
            split_k == 1 ? reinterpret_cast<__nv_bfloat16*>(y.data_ptr()) : nullptr,
            M, N, K, split_k, k_per_split);
    return (split_k == 1) ? y : yf.to(torch::kBFloat16);
}
"""

CPP_SRC = r"""
torch::Tensor launch_v1_smem(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor pts);
torch::Tensor launch_v2_nosmem(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor pts, int split_k, int warps);
torch::Tensor launch_v3_rpw(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor pts, int split_k, int rpw);
torch::Tensor launch_v4_tc(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor pts, int split_k);
torch::Tensor launch_v4_tc_gate_up(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor pts);
torch::Tensor launch_v5_tc_vec(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor pts, int split_k, int nw);
"""


# ---------------------------------------------------------------------------
# K1a-Triton: Native hardware cvt.rn.f16x2.e2m1x2 inside Triton _w4a16_permute
# ---------------------------------------------------------------------------
@triton.jit
def _e4m3_to_f32_fast(b):
    u = b.to(tl.uint32)
    bits = (((u & 0x80) << 8) | ((u & 0x7F) << 7)).to(tl.uint16)
    return bits.to(tl.float16, bitcast=True).to(tl.float32) * 256.0


@triton.jit
def _decode_e2m1x2_native(q, sf_bf16):
    # Hardware PTX cvt.rn.f16x2.e2m1x2 -> float16 lo, hi -> cast bf16 -> mul sf_bf16
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
        constraints="=r,r",
        args=[q.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    lo = (packed & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.bfloat16) * sf_bf16
    hi = (packed >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.bfloat16) * sf_bf16
    return lo, hi


@triton.jit
def _w4a16_native_kernel(
    X, Q, S, PTS, Y,
    M, N: tl.constexpr, K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    FUSED_GATE_UP: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    n_out: tl.constexpr = (N // 2) if FUSED_GATE_UP else N
    nn = tl.cdiv(n_out, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    n = ((pid % nn) * BN + tl.arange(0, BN)).to(tl.int64)
    G: tl.constexpr = BK // 16
    pts = tl.load(PTS)
    acc = tl.zeros((BM, BN), tl.float32)
    acc_u = tl.zeros((BM, BN), tl.float32) if FUSED_GATE_UP else acc
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    for off in range(chunk):
        block = split * chunk + off
        kk = block * BK + tl.arange(0, BK)
        a = tl.load(X + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0)
        pair = block * (BK // 2) + tl.arange(0, BK // 2)
        g = block * G + tl.arange(0, G)
        q = tl.load(Q + n[:, None] * (K // 2) + pair[None, :], (n[:, None] < n_out) & (pair[None, :] < K // 2), 0)
        b = tl.load(S + n[:, None] * (K // 16) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 16), 0)
        sf = (_e4m3_to_f32_fast(b) * pts).to(tl.bfloat16)
        sf = tl.reshape(tl.broadcast_to(sf[:, :, None], (BN, G, 8)), (BN, BK // 2))
        lo, hi = _decode_e2m1x2_native(q, sf)
        acc = tl.dot(a, tl.trans(tl.join(lo, hi).reshape((BN, BK))), acc)
        if FUSED_GATE_UP:
            nu = n + n_out
            qu = tl.load(Q + nu[:, None] * (K // 2) + pair[None, :], (n[:, None] < n_out) & (pair[None, :] < K // 2), 0)
            bu = tl.load(S + nu[:, None] * (K // 16) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 16), 0)
            sfu = (_e4m3_to_f32_fast(bu) * pts).to(tl.bfloat16)
            sfu = tl.reshape(tl.broadcast_to(sfu[:, :, None], (BN, G, 8)), (BN, BK // 2))
            lou, hiu = _decode_e2m1x2_native(qu, sfu)
            acc_u = tl.dot(a, tl.trans(tl.join(lou, hiu).reshape((BN, BK))), acc_u)
    if FUSED_GATE_UP:
        out = (acc / (1.0 + tl.exp(-acc))) * acc_u
        tl.store(Y + m[:, None] * n_out + n[None, :], out.to(tl.bfloat16), (m[:, None] < M) & (n[None, :] < n_out))
    elif SPLIT_K == 1:
        tl.store(Y + m[:, None] * N + n[None, :], acc.to(tl.bfloat16), (m[:, None] < M) & (n[None, :] < N))
    else:
        tl.store(Y + split.to(tl.int64) * M * N + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


def run_k1c_sim_accuracy() -> dict:
    """Thesis K1c: Block-scaled NVFP4 (gs=16 E4M3) & MXFP8 (gs=32 E8M0) activation quantization error
    across 5 synthetic Transformer/DFlash layers."""
    torch.manual_seed(0)
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda", dtype=torch.float32)

    def qdq_nvfp4_act(x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        x2 = x.float().reshape(-1, 16)
        gs = (x2.abs().amax() / (6.0 * 448.0)).clamp_min(1e-12)
        bmax = x2.abs().amax(dim=-1, keepdim=True)
        bs = (bmax / (6.0 * gs)).clamp_min(1e-12).to(torch.float8_e4m3fn).to(torch.float32)
        scaled = x2 / (bs * gs).clamp_min(1e-12)
        sgn = scaled.sign()
        idx = (scaled.abs().unsqueeze(-1) - lut).abs().argmin(dim=-1)
        return (sgn * lut[idx] * bs * gs).reshape(orig).to(x.dtype)

    def qdq_mxfp8_act(x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        x2 = x.float().reshape(-1, 32)
        amax = x2.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        exp = torch.ceil(torch.log2(amax / 448.0))
        scale = torch.pow(2.0, exp)
        q = (x2 / scale).to(torch.float8_e4m3fn).to(torch.float32)
        return (q * scale).reshape(orig).to(x.dtype)

    results = {}
    for dist_name, make_x in [
        ("normal", lambda: torch.randn((16, 6656), dtype=torch.bfloat16, device="cuda")),
        ("outlier_ch", lambda: (lambda t: (t.__setitem__((slice(None), slice(0, 8)), t[:, :8] * 40.0), t)[1])(torch.randn((16, 6656), dtype=torch.bfloat16, device="cuda"))),
    ]:
        x_in = make_x()
        x_ref, x_nvfp4, x_mxfp8 = x_in.clone(), x_in.clone(), x_in.clone()
        weights = [
            (torch.randn((4096, 6656), device="cuda", dtype=torch.bfloat16) * (1 / math.sqrt(6656)),
             torch.randn((6656, 4096), device="cuda", dtype=torch.bfloat16) * (1 / math.sqrt(4096)),
             torch.randn((19968, 6656), device="cuda", dtype=torch.bfloat16) * (1 / math.sqrt(6656)),
             torch.randn((6656, 19968), device="cuda", dtype=torch.bfloat16) * (1 / math.sqrt(19968)))
            for _ in range(5)
        ]

        def step(x, qfn):
            for wq, wo, wg, wd in weights:
                h = F.rms_norm(x, (6656,), eps=1e-5)
                if qfn is not None:
                    h = qfn(h)
                attn_out = F.linear(F.linear(h, wq), wo)
                x = x + attn_out
                h2 = F.rms_norm(x, (6656,), eps=1e-5)
                if qfn is not None:
                    h2 = qfn(h2)
                x = x + F.linear(F.silu(F.linear(h2, wg)) * 0.5, wd)
            return F.rms_norm(x, (6656,), eps=1e-5)

        r = step(x_ref, None)
        nv = step(x_nvfp4, qdq_nvfp4_act)
        mx = step(x_mxfp8, qdq_mxfp8_act)
        results[dist_name] = {
            "nvfp4_5layer": rel_l2_and_cos(r, nv),
            "mxfp8_5layer": rel_l2_and_cos(r, mx),
        }
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--executorch-root", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    props = torch.cuda.get_device_properties(0)
    peak_gbps = 1792.0 if "5090" in props.name else (960.0 if "5080" in props.name else 1008.0)
    print(f"[wave1a] GPU={props.name} sm={props.major}.{props.minor} SMs={props.multi_processor_count} peak_BW={peak_gbps} GB/s")
    print(f"[wave1a] torch={torch.__version__} triton={triton.__version__} cuda={torch.version.cuda}")

    # Compile CUDA C++ extension
    ext = None
    ext_err = None
    try:
        from torch.utils.cpp_extension import load_inline
        ext = load_inline(
            name="muse_nvfp4_sm120_bench",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=[
                "launch_v1_smem",
                "launch_v2_nosmem",
                "launch_v3_rpw",
                "launch_v4_tc",
                "launch_v4_tc_gate_up",
                "launch_v5_tc_vec",
            ],
            extra_cuda_cflags=[
                "-O3",
                f"-arch=sm_{props.major}{props.minor}{'a' if props.major >= 10 else ''}",
                "--use_fast_math",
                "-lineinfo",
            ],
            verbose=False,
        )
        print("[wave1a] Compiled CUDA C++ sm_120 extension OK")
    except Exception as e:
        ext_err = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        print(f"[wave1a] WARNING: CUDA ext failed: {e}")

    # Optionally import ExecuTorch stock _w4a16_permute
    et_w4a16_permute = None
    et_w4a4_fn = None
    if args.executorch_root and os.path.isdir(args.executorch_root):
        try:
            _install_et_ns(args.executorch_root)
            from executorch.backends.cuda.triton.kernels.nvfp4_small_m_gemm import (
                _w4a16_permute,
                _W4A4_SMALL,
            )
            et_w4a16_permute = _w4a16_permute
            et_w4a4_fn = _W4A4_SMALL
            print("[wave1a] Imported ExecuTorch _w4a16_permute OK")
        except Exception as e:
            print(f"[wave1a] WARNING: could not import ET kernels: {e}")

    report = {
        "gpu": props.name,
        "sm": f"{props.major}.{props.minor}",
        "sms": props.multi_processor_count,
        "peak_gbps": peak_gbps,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda_ext_error": ext_err,
        "shapes": {},
        "k1b_gate_up": {},
        "k1c_sim_accuracy": {},
    }

    flush_buf = torch.empty((256 * 1024 * 1024) // 4, dtype=torch.int32, device="cuda")

    for name, M, N, K, cnt, role, unit_scale in BLACKWELL_SHAPES:
        print(f"\n=== {name} (M={M}, N={N}, K={K}, {cnt}x/step, {role}) ===")
        x, q, s, pts = make_nvfp4_inputs(M, N, K, pts_val=0.25 if not unit_scale else 1.0)
        w_bytes = N * (K // 2 + K // 16)
        bw_floor_us = (w_bytes / (peak_gbps * 1e9)) * 1e6
        entry = {
            "M": M, "N": N, "K": K, "count": cnt, "role": role,
            "weight_mb": round(w_bytes / 1e6, 2),
            "bw_floor_us": round(bw_floor_us, 1),
            "results": {},
        }
        # Exact reference on small slice for accuracy check
        ref_n = min(N, 512)
        w_ref = ref_dequant_nvfp4(q[:ref_n], s[:ref_n], pts)
        y_ref = F.linear(x, w_ref)

        def record(label: str, fn, y_cand_fn=None):
            try:
                y_cand = y_cand_fn() if callable(y_cand_fn) else y_cand_fn
                us = bench_ms(fn, warmup=5, iters=15, flush_buf=flush_buf) * 1000.0
                gbps = (w_bytes / (us * 1e-6)) / 1e9
                acc = rel_l2_and_cos(y_ref, y_cand[:, :ref_n]) if y_cand is not None else None
                entry["results"][label] = {
                    "us": round(us, 2),
                    "gbps": round(gbps, 1),
                    "pct_peak": round(100.0 * gbps / peak_gbps, 1),
                    "acc": acc,
                }
                acc_s = f"cos={acc['cos']} rel={acc['rel_l2']}" if acc else ""
                print(f"  {label:32s}: {us:7.2f} us | {gbps:6.1f} GB/s ({100*gbps/peak_gbps:4.1f}%) {acc_s}")
            except Exception as e:
                entry["results"][label] = {"error": str(e)}
                print(f"  {label:32s}: ERR {str(e)[:120]}")

        # 1. Stock Triton _w4a16_permute (software PRMT decode) if available
        if et_w4a16_permute is not None:
            for bn, bk, sk, w, st in [(64, 256, 1, 4, 3), (64, 256, 2, 4, 3), (64, 256, 8, 4, 3), (128, 128, 1, 8, 2)]:
                if K % (bk * sk) != 0 and sk > 1:
                    continue
                out = torch.empty((sk, M, N), device="cuda", dtype=torch.float32)
                def run_et(out=out, bn=bn, bk=bk, sk=sk, w=w, st=st):
                    grid = (triton.cdiv(M, 16) * triton.cdiv(N, bn), sk)
                    et_w4a16_permute.fn[grid](
                        x, q, s, pts, pts, out, M, N, K, sk,
                        BM=16, BN=bn, BK=bk, PERMUTE=True,
                        ROW_PTS=False, UNIT_SCALE=unit_scale, ACT_SCALE=False, DIV_PTS=False,
                        num_warps=w, num_stages=st,
                    )
                    return out
                record(f"et_prmt_bn{bn}_bk{bk}_sk{sk}", run_et, lambda r=run_et: r().sum(0).to(torch.bfloat16))

        # 2. K1a-Triton: native cvt.rn.f16x2.e2m1x2
        for bn, bk, sk, w, st in [
            (64, 256, 1, 4, 3),
            (64, 256, 2, 4, 3),
            (64, 256, 4, 4, 3),
            (64, 256, 8, 4, 3),
            (64, 256, 16, 4, 2),
            (64, 128, 8, 4, 3),
            (128, 256, 1, 8, 2),
            (128, 128, 4, 4, 2),
            (32, 256, 8, 4, 3),
        ]:
            out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16) if sk == 1 else torch.empty((sk, M, N), device="cuda", dtype=torch.float32)
            def run_tr(out=out, bn=bn, bk=bk, sk=sk, w=w, st=st):
                grid = (triton.cdiv(M, 16) * triton.cdiv(N, bn), sk)
                _w4a16_native_kernel[grid](
                    x, q, s, pts, out, M, N, K, sk,
                    BM=16, BN=bn, BK=bk, FUSED_GATE_UP=False,
                    num_warps=w, num_stages=st,
                )
                return out
            record(f"tr_cvt_bn{bn}_bk{bk}_sk{sk}", run_tr, lambda r=run_tr, sk=sk: r() if sk == 1 else r().sum(0).to(torch.bfloat16))

        # 3. K1a-CUDA: custom SM120a kernels
        if ext is not None:
            record("cuda_v1_smem_w4_sk1", lambda: ext.launch_v1_smem(x, q, s, pts), lambda: ext.launch_v1_smem(x, q, s, pts))
            for sk in ([1, 2, 4, 8] if N <= 20000 else [1]):
                record(f"cuda_v2_nosmem_w4_sk{sk}", lambda sk=sk: ext.launch_v2_nosmem(x, q, s, pts, sk, 4), lambda sk=sk: ext.launch_v2_nosmem(x, q, s, pts, sk, 4))
            for rpw in (2, 4):
                for sk in ([1, 2, 4] if N <= 20000 else [1]):
                    record(f"cuda_v3_rpw{rpw}_sk{sk}", lambda rpw=rpw, sk=sk: ext.launch_v3_rpw(x, q, s, pts, sk, rpw), lambda rpw=rpw, sk=sk: ext.launch_v3_rpw(x, q, s, pts, sk, rpw))
            for sk in ([1, 4, 8] if N <= 20000 else [1]):
                record(f"cuda_v4_tc_sk{sk}", lambda sk=sk: ext.launch_v4_tc(x, q, s, pts, sk), lambda sk=sk: ext.launch_v4_tc(x, q, s, pts, sk))
            for nw in (1, 2, 4):
                for sk in ([1, 4] if N <= 20000 else [1]):
                    record(f"cuda_v5_tcvec_nw{nw}_sk{sk}", lambda nw=nw, sk=sk: ext.launch_v5_tc_vec(x, q, s, pts, sk, nw), lambda nw=nw, sk=sk: ext.launch_v5_tc_vec(x, q, s, pts, sk, nw))

        report["shapes"][name] = entry

    # K1b: Fused gate_up + SwiGLU for DFlashMLP (M=16, N=39936, K=6656)
    print("\n=== K1b: Fused gate_up + SwiGLU (M=16, 2x19968, K=6656) ===")
    x, q, s, pts = make_nvfp4_inputs(16, 39936, 6656, pts_val=0.25)
    w_bytes = 39936 * (6656 // 2 + 6656 // 16)
    if ext is not None:
        ref_g = F.linear(x, ref_dequant_nvfp4(q[:256], s[:256], pts))
        ref_u = F.linear(x, ref_dequant_nvfp4(q[19968:19968 + 256], s[19968:19968 + 256], pts))
        ref_gu = F.silu(ref_g) * ref_u
        yc = ext.launch_v4_tc_gate_up(x, q, s, pts)
        us = bench_ms(lambda: ext.launch_v4_tc_gate_up(x, q, s, pts), 5, 15, flush_buf=flush_buf) * 1000.0
        gbps = (w_bytes / (us * 1e-6)) / 1e9
        report["k1b_gate_up"]["cuda_v4_tc_fused"] = {"us": round(us, 2), "gbps": round(gbps, 1), "pct_peak": round(100 * gbps / peak_gbps, 1), "acc": rel_l2_and_cos(ref_gu, yc[:, :256])}
        print(f"  cuda_v4_tc_fused                : {us:7.2f} us | {gbps:6.1f} GB/s ({100*gbps/peak_gbps:4.1f}%) acc={report['k1b_gate_up']['cuda_v4_tc_fused']['acc']}")
    for bn, bk, w, st in [(64, 256, 4, 3), (64, 128, 4, 3), (128, 128, 8, 2)]:
        out = torch.empty((16, 19968), device="cuda", dtype=torch.bfloat16)
        def run_gu(out=out, bn=bn, bk=bk, w=w, st=st):
            grid = (triton.cdiv(19968, bn), 1)
            _w4a16_native_kernel[grid](x, q, s, pts, out, 16, 39936, 6656, 1, BM=16, BN=bn, BK=bk, FUSED_GATE_UP=True, num_warps=w, num_stages=st)
            return out
        yc = run_gu()
        us = bench_ms(run_gu, 5, 15, flush_buf=flush_buf) * 1000.0
        gbps = (w_bytes / (us * 1e-6)) / 1e9
        report["k1b_gate_up"][f"tr_cvt_fused_bn{bn}_bk{bk}"] = {"us": round(us, 2), "gbps": round(gbps, 1), "pct_peak": round(100 * gbps / peak_gbps, 1)}
        print(f"  tr_cvt_fused_bn{bn}_bk{bk}          : {us:7.2f} us | {gbps:6.1f} GB/s ({100*gbps/peak_gbps:4.1f}%)")

    # K1c: Block-scaled NVFP4 / MXFP8 accuracy check (5 layers)
    print("\n=== K1c: 5-layer NVFP4 / MXFP8 activation error ===")
    report["k1c_sim_accuracy"] = run_k1c_sim_accuracy()
    print(json.dumps(report["k1c_sim_accuracy"], indent=2))

    # K1c speed: compare tl.dot_scaled NVFP4 W4A4 vs best W4A16 on gate_up [16, 39936, 6656]
    if et_w4a4_fn is not None:
        a = torch.randint(0, 256, (16, 6656 // 2), dtype=torch.uint8, device="cuda")
        sa = torch.randint(0x20, 0x3C, (16, 6656 // 16), dtype=torch.uint8, device="cuda")
        ga = torch.full((16,), 0.25, dtype=torch.float32, device="cuda")
        out_fp32 = torch.empty((16, 19968), dtype=torch.float32, device="cuda")
        def run_w4a4():
            grid = (triton.cdiv(19968, 64), 1)
            et_w4a4_fn.fn[grid](a, sa, ga, q[:19968], s[:19968], pts, out_fp32, 16, 19968, 6656, 1, BM=16, BN=64, BK=256, GROUP_M=1, ROW_PTS=False, num_warps=4, num_stages=3)
            return out_fp32
        try:
            us = bench_ms(run_w4a4, 6, 25) * 1000.0
            wb = 19968 * (6656 // 2 + 6656 // 16)
            report["k1b_gate_up"]["w4a4_single_gate_bn64_bk256"] = {"us": round(us, 2), "gbps": round((wb / (us * 1e-6)) / 1e9, 1)}
            print(f"  w4a4_single_gate_bn64_bk256     : {us:7.2f} us | {(wb/(us*1e-6))/1e9:6.1f} GB/s")
        except Exception as e:
            print(f"  w4a4 ERR: {e}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[wave1a] Saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
