#!/usr/bin/env python3
"""Wave 1B: Ampere/Ada (sm_86 / sm_89) standalone DFlash-2 drafter kernel microbenchmark lab.

Tests theses K2, K3, K4 on exact Muse Glimmer 1.5 DFlash-2 M=16 shapes:
  - Baseline: `CudaCoalescedInt4Tensor` (`scale_code=1, zero_code=1`) through `_int4_w4a16_splitk_kernel` / `_int4_w4a16_direct_kernel`
  - Baseline `draft.fc` fallback: `dequantize() + F.linear` (9x wasted BW!)
  - K2+K3 (Triton): Dedicated `fractional_q4` (gs=256, NO redundant uint8 scale_code/zero_code!) W4A16 GEMM + fused `gate_up` SwiGLU
  - K2+K3 (CUDA C++): Custom `uint4` coalesced W4A16 kernel + fused `gate_up` SwiGLU (using fast FP32 or BF16 TC!)
  - K4: Surgical W4A8 accuracy check note (`diag_drafter_w4a8.py` run separately if assistant ckpt pulled)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# DFlash-2 exact shapes (M=16, N, K, count_per_step)
DRAFTER_SHAPES = [
    ("draft_fc", 16, 6656, 33280, 1),
    ("draft_q_proj", 16, 4096, 6656, 5),
    ("draft_k_proj", 16, 1024, 6656, 10),
    ("draft_v_proj", 16, 1024, 6656, 10),
    ("draft_o_proj", 16, 6656, 4096, 5),
    ("draft_gate_proj", 16, 19968, 6656, 5),
    ("draft_up_proj", 16, 19968, 6656, 5),
    ("draft_down_proj", 16, 6656, 19968, 5),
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


def make_fq4_inputs(M: int, N: int, K: int, device="cuda"):
    x = (torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
    q = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=device).contiguous()
    scale = (torch.rand((N, K // 256), dtype=torch.float16, device=device) * 0.04 + 0.005).contiguous()
    offset = (torch.randn((N, K // 256), dtype=torch.float16, device=device) * 0.5 - 8.0).contiguous()
    # Redundant CudaCoalescedInt4Tensor wrapper arrays (scale_code=1, zero_code=1)
    s_code = torch.ones((N, K // 32), dtype=torch.uint8, device=device).contiguous()
    z_code = torch.ones((N, K // 32), dtype=torch.uint8, device=device).contiguous()
    z_step = (-offset).contiguous()
    return x, q, scale, offset, s_code, z_code, z_step


def ref_dequant_fq4(q: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    N, half_k = q.shape
    K = half_k * 2
    lo = (q & 0x0F).to(torch.float32)
    hi = (q >> 4).to(torch.float32)
    w = torch.stack([lo, hi], dim=-1).reshape(N, K // 256, 256)
    return ((w + offset.float().unsqueeze(-1)) * scale.float().unsqueeze(-1)).reshape(N, K).to(torch.bfloat16)


def rel_l2_and_cos(ref: torch.Tensor, cand: torch.Tensor) -> dict:
    r = ref.float().reshape(-1)
    c = cand.float().reshape(-1)
    if not torch.isfinite(c).all():
        return {"cos": None, "rel_l2": None, "max_abs": None}
    diff = r - c
    return {
        "cos": round(F.cosine_similarity(r.unsqueeze(0), c.unsqueeze(0)).item(), 6),
        "rel_l2": round((diff.norm() / r.norm().clamp_min(1e-12)).item(), 6),
        "max_abs": round(diff.abs().max().item(), 5),
    }


# ---------------------------------------------------------------------------
# K3-Triton: Dedicated fractional_q4 (gs=256, zero uint8 metadata!) W4A16
# ---------------------------------------------------------------------------
@triton.jit
def _fq4_w4a16_kernel(
    X, Q, S, O, Y,
    M, N: tl.constexpr, K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    FUSED_GATE_UP: tl.constexpr,
    FP32_DEQ: tl.constexpr = False,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    n_out: tl.constexpr = (N // 2) if FUSED_GATE_UP else N
    nn = tl.cdiv(n_out, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    n = ((pid % nn) * BN + tl.arange(0, BN)).to(tl.int64)
    acc = tl.zeros((BM, BN), tl.float32)
    acc_u = tl.zeros((BM, BN), tl.float32) if FUSED_GATE_UP else acc
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    G: tl.constexpr = BK // 256
    for off in range(chunk):
        block = split * chunk + off
        kk = block * BK + tl.arange(0, BK)
        a = tl.load(X + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0)
        pair = block * (BK // 2) + tl.arange(0, BK // 2)
        g = block * G + tl.arange(0, G)
        q = tl.load(Q + n[:, None] * (K // 2) + pair[None, :], (n[:, None] < n_out) & (pair[None, :] < K // 2), 0)
        s = tl.load(S + n[:, None] * (K // 256) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 256), 0).to(tl.float32)
        o = tl.load(O + n[:, None] * (K // 256) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 256), 0).to(tl.float32)
        # Dequant: (q + o) * s = q * s + (o * s) — single FMA in bf16 using trick? No, use fp32 -> bf16 or bf16 FMA!
        if FP32_DEQ:
            sb = tl.reshape(tl.broadcast_to(s[:, :, None], (BN, G, 128)), (BN, BK // 2))
            ob = tl.reshape(tl.broadcast_to(o[:, :, None], (BN, G, 128)), (BN, BK // 2))
            lo = (((q & 0x0F).to(tl.float32) + ob) * sb).to(tl.bfloat16)
            hi = (((q >> 4).to(tl.float32) + ob) * sb).to(tl.bfloat16)
        else:
            lo = (q & 0x0F).to(tl.bfloat16)
            hi = (q >> 4).to(tl.bfloat16)
            sb = tl.reshape(tl.broadcast_to(s.to(tl.bfloat16)[:, :, None], (BN, G, 128)), (BN, BK // 2))
            ob = tl.reshape(tl.broadcast_to((o * s).to(tl.bfloat16)[:, :, None], (BN, G, 128)), (BN, BK // 2))
            lo = lo * sb + ob
            hi = hi * sb + ob
        acc = tl.dot(a, tl.trans(tl.join(lo, hi).reshape((BN, BK))), acc)
        if FUSED_GATE_UP:
            nu = n + n_out
            qu = tl.load(Q + nu[:, None] * (K // 2) + pair[None, :], (n[:, None] < n_out) & (pair[None, :] < K // 2), 0)
            su = tl.load(S + nu[:, None] * (K // 256) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 256), 0).to(tl.float32)
            ou = tl.load(O + nu[:, None] * (K // 256) + g[None, :], (n[:, None] < n_out) & (g[None, :] < K // 256), 0).to(tl.float32)
            lou = (qu & 0x0F).to(tl.bfloat16)
            hiu = (qu >> 4).to(tl.bfloat16)
            sbu = tl.reshape(tl.broadcast_to(su.to(tl.bfloat16)[:, :, None], (BN, G, 128)), (BN, BK // 2))
            obu = tl.reshape(tl.broadcast_to((ou * su).to(tl.bfloat16)[:, :, None], (BN, G, 128)), (BN, BK // 2))
            lou = lou * sbu + obu
            hiu = hiu * sbu + obu
            acc_u = tl.dot(a, tl.trans(tl.join(lou, hiu).reshape((BN, BK))), acc_u)
    if FUSED_GATE_UP:
        out = (acc / (1.0 + tl.exp(-acc))) * acc_u
        tl.store(Y + m[:, None] * n_out + n[None, :], out.to(tl.bfloat16), (m[:, None] < M) & (n[None, :] < n_out))
    elif SPLIT_K == 1:
        tl.store(Y + m[:, None] * N + n[None, :], acc.to(tl.bfloat16), (m[:, None] < M) & (n[None, :] < N))
    else:
        tl.store(Y + split.to(tl.int64) * M * N + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


# ---------------------------------------------------------------------------
# K3-CUDA: Ultra-clean Ampere/Ada `uint4` coalesced gs=256 W4A16 (DEFERRED scale+offset!)
# HUGE algebraic win for gs=256:
#   sum_{i in 256} x_i * (q_i + o) * s = s * (sum_i x_i * q_i + o * sum_i x_i)
#   Notice `s` and `o` are applied ONCE per 256 weights instead of 256 times!
#   AND `q_i` is converted to float cleanly via fast magic-bias `(uint|0x4B000000) - 8388608.0f`!
# ---------------------------------------------------------------------------
CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Fast exact uint4 nibble (0..15) -> float using IEEE-754 magic float bias (zero int2float instructions!)
__device__ __forceinline__ float u4_to_f32(uint32_t v) {
    uint32_t bits = 0x4B000000u | (v & 0xFu);
    return __uint_as_float(bits) - 8388608.0f;
}

template <int BM, int WARPS, int RPW, bool FUSED_GATE_UP>
__global__ void fq4_gs256_cuda_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ Q,
    const __half* __restrict__ S,
    const __half* __restrict__ O,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M, int N, int K, int split_k, int k_per_split)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_out = FUSED_GATE_UP ? (N >> 1) : N;
    const int n_base = (blockIdx.x * WARPS + warp) * RPW;
    const int sp = blockIdx.y;
    if (n_base >= n_out) return;

    const int K_half = K >> 1;
    const int K_grp = K >> 8; // group_size = 256!
    const int k_start = sp * k_per_split;
    const int k_end = min(K, k_start + k_per_split);

    float acc[RPW][BM];
    float acc_u[RPW][BM];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            acc[r][m] = 0.0f;
            acc_u[r][m] = 0.0f;
        }
    }

    // 32 lanes * 8 weights (4 bytes = 1 uint32) = 256 weights = EXACTLY 1 group!
    // Unroll 4x -> 32 weights per lane (uint4 = 16 bytes) across 4 consecutive 256-groups?
    // NO! Better: 8 consecutive lanes = 256 weights = 1 group!
    // 32 lanes * 32 weights (uint4 = 16 bytes!) = 1024 weights = 4 exact gs=256 groups!
    // So every lane belongs to ONE exact gs=256 group: group_idx = (k >> 8)!
    for (int k0 = k_start; k0 < k_end; k0 += 1024) {
        int k = k0 + lane * 32;
        if (k < k_end) {
            int g = k >> 8;
            int q_off = k >> 1;

            uint4 qv[RPW], qu[RPW];
            float sf[RPW], of[RPW], sfu[RPW], ofu[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                int nr = n_base + r;
                if (nr < n_out) {
                    qv[r] = __ldg(reinterpret_cast<const uint4*>(Q + (int64_t)nr * K_half + q_off));
                    sf[r] = __half2float(__ldg(S + (int64_t)nr * K_grp + g));
                    of[r] = __half2float(__ldg(O + (int64_t)nr * K_grp + g));
                    if constexpr (FUSED_GATE_UP) {
                        int nu = nr + n_out;
                        qu[r] = __ldg(reinterpret_cast<const uint4*>(Q + (int64_t)nu * K_half + q_off));
                        sfu[r] = __half2float(__ldg(S + (int64_t)nu * K_grp + g));
                        ofu[r] = __half2float(__ldg(O + (int64_t)nu * K_grp + g));
                    }
                } else {
                    qv[r] = make_uint4(0, 0, 0, 0);
                    sf[r] = of[r] = 0.0f;
                    if constexpr (FUSED_GATE_UP) {
                        qu[r] = make_uint4(0, 0, 0, 0);
                        sfu[r] = ofu[r] = 0.0f;
                    }
                }
            }

            // Load 32 bf16 activations once per m, track sum(x) ONCE across all RPW rows!
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X + (int64_t)m * K + k);
                    uint4 xv[4] = {__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3)};
                    float xf[32];
                    float xsum = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv[u]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 f = __bfloat1622float2(bx[j]);
                            xf[u * 8 + j * 2 + 0] = f.x;
                            xf[u * 8 + j * 2 + 1] = f.y;
                            xsum += f.x + f.y;
                        }
                    }

                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        uint32_t qw[4] = {qv[r].x, qv[r].y, qv[r].z, qv[r].w};
                        float dot = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            uint32_t w4 = qw[i];
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                float q0 = u4_to_f32(w4 & 0xFu);
                                float q1 = u4_to_f32((w4 >> 4) & 0xFu);
                                dot = fmaf(xf[i * 8 + b * 2 + 0], q0, fmaf(xf[i * 8 + b * 2 + 1], q1, dot));
                                w4 >>= 8;
                            }
                        }
                        acc[r][m] = fmaf(sf[r], fmaf(of[r], xsum, dot), acc[r][m]);

                        if constexpr (FUSED_GATE_UP) {
                            uint32_t qwu[4] = {qu[r].x, qu[r].y, qu[r].z, qu[r].w};
                            float dotu = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                uint32_t w4 = qwu[i];
                                #pragma unroll
                                for (int b = 0; b < 4; ++b) {
                                    float q0 = u4_to_f32(w4 & 0xFu);
                                    float q1 = u4_to_f32((w4 >> 4) & 0xFu);
                                    dotu = fmaf(xf[i * 8 + b * 2 + 0], q0, fmaf(xf[i * 8 + b * 2 + 1], q1, dotu));
                                    w4 >>= 8;
                                }
                            }
                            acc_u[r][m] = fmaf(sfu[r], fmaf(ofu[r], xsum, dotu), acc_u[r][m]);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        int nr = n_base + r;
        if (nr < n_out) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    float v = acc[r][m];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                    if constexpr (FUSED_GATE_UP) {
                        float vu = acc_u[r][m];
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) vu += __shfl_down_sync(0xFFFFFFFFu, vu, off);
                        if (lane == 0) {
                            Y_bf16[(int64_t)m * n_out + nr] = __float2bfloat16((v / (1.0f + __expf(-v))) * vu);
                        }
                    } else {
                        if (lane == 0) {
                            if (split_k == 1) Y_bf16[(int64_t)m * N + nr] = __float2bfloat16(v);
                            else atomicAdd(&Y_f32[(int64_t)m * N + nr], v);
                        }
                    }
                }
            }
        }
    }
}

torch::Tensor launch_fq4_cuda(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor o, int split_k, int rpw) {
    int M = x.size(0), K = x.size(1), N = q.size(0);
    int k_per_split = ((K + split_k - 1) / split_k + 1023) & ~1023;
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int W = 4;
    int nr = W * rpw;
    auto y = (split_k == 1) ? torch::empty({M, N}, x.options()) : torch::Tensor();
    auto yf = (split_k > 1) ? torch::zeros({M, N}, x.options().dtype(torch::kFloat32)) : torch::Tensor();
    dim3 grid((N + nr - 1) / nr, split_k);
    if (rpw == 1)
        fq4_gs256_cuda_kernel<16, W, 1, false><<<grid, W * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), q.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(s.data_ptr()), reinterpret_cast<const __half*>(o.data_ptr()),
            split_k > 1 ? yf.data_ptr<float>() : nullptr,
            split_k == 1 ? reinterpret_cast<__nv_bfloat16*>(y.data_ptr()) : nullptr,
            M, N, K, split_k, k_per_split);
    else if (rpw == 2)
        fq4_gs256_cuda_kernel<16, W, 2, false><<<grid, W * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), q.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(s.data_ptr()), reinterpret_cast<const __half*>(o.data_ptr()),
            split_k > 1 ? yf.data_ptr<float>() : nullptr,
            split_k == 1 ? reinterpret_cast<__nv_bfloat16*>(y.data_ptr()) : nullptr,
            M, N, K, split_k, k_per_split);
    else
        fq4_gs256_cuda_kernel<16, W, 4, false><<<grid, W * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), q.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(s.data_ptr()), reinterpret_cast<const __half*>(o.data_ptr()),
            split_k > 1 ? yf.data_ptr<float>() : nullptr,
            split_k == 1 ? reinterpret_cast<__nv_bfloat16*>(y.data_ptr()) : nullptr,
            M, N, K, split_k, k_per_split);
    return (split_k == 1) ? y : yf.to(torch::kBFloat16);
}

torch::Tensor launch_fq4_cuda_gate_up(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor o) {
    int M = x.size(0), K = x.size(1), N = q.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int W = 4;
    auto y = torch::empty({M, N / 2}, x.options());
    dim3 grid((N / 2 + W - 1) / W, 1);
    fq4_gs256_cuda_kernel<16, W, 1, true><<<grid, W * 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), q.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(s.data_ptr()), reinterpret_cast<const __half*>(o.data_ptr()),
        nullptr, reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), M, N, K, 1, K);
    return y;
}
"""

CPP_SRC = r"""
torch::Tensor launch_fq4_cuda(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor o, int split_k, int rpw);
torch::Tensor launch_fq4_cuda_gate_up(torch::Tensor x, torch::Tensor q, torch::Tensor s, torch::Tensor o);
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--executorch-root", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    props = torch.cuda.get_device_properties(0)
    peak_gbps = 1008.0 if "4090" in props.name else (936.0 if "3090" in props.name else 1008.0)
    print(f"[wave1b] GPU={props.name} sm={props.major}.{props.minor} SMs={props.multi_processor_count} peak_BW={peak_gbps} GB/s")

    ext = None
    ext_err = None
    try:
        from torch.utils.cpp_extension import load_inline
        ext = load_inline(
            name="muse_fq4_ampere_bench",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=[
                "launch_fq4_cuda",
                "launch_fq4_cuda_gate_up",
            ],
            extra_cuda_cflags=["-O3", f"-arch=sm_{props.major}{props.minor}", "--use_fast_math", "-lineinfo"],
            verbose=False,
        )
        print("[wave1b] Compiled CUDA C++ fq4 extension OK")
    except Exception as e:
        ext_err = f"{type(e).__name__}: {e}"
        print(f"[wave1b] WARNING: CUDA ext failed: {e}")

    et_splitk = None
    et_direct = None
    if args.executorch_root and os.path.isdir(args.executorch_root):
        try:
            _install_et_ns(args.executorch_root)
            from executorch.backends.cuda.triton.kernels.int4_quantized_gemm import (
                _int4_w4a16_direct_kernel,
                _int4_w4a16_splitk_kernel,
            )
            et_direct = _int4_w4a16_direct_kernel
            et_splitk = _int4_w4a16_splitk_kernel
            print("[wave1b] Imported ExecuTorch _int4_w4a16_* OK")
        except Exception as e:
            print(f"[wave1b] WARNING: ET import failed: {e}")

    report = {
        "gpu": props.name,
        "sm": f"{props.major}.{props.minor}",
        "peak_gbps": peak_gbps,
        "cuda_ext_error": ext_err,
        "shapes": {},
        "k3_gate_up": {},
    }

    flush_buf = torch.empty((192 * 1024 * 1024) // 4, dtype=torch.int32, device="cuda")

    for name, M, N, K, cnt in DRAFTER_SHAPES:
        print(f"\n=== {name} (M={M}, N={N}, K={K}, {cnt}x/step) ===")
        x, q, scale, offset, s_code, z_code, z_step = make_fq4_inputs(M, N, K)
        fq4_bytes = N * (K // 2 + 2 * 2 * (K // 256))
        entry = {"M": M, "N": N, "K": K, "count": cnt, "fq4_mb": round(fq4_bytes / 1e6, 2), "results": {}}
        ref_n = min(N, 512)
        y_ref = F.linear(x, ref_dequant_fq4(q[:ref_n], scale[:ref_n], offset[:ref_n]))

        def record(label: str, fn, y_c_fn=None):
            try:
                y_c = y_c_fn() if callable(y_c_fn) else y_c_fn
                us = bench_ms(fn, 5, 15, flush_buf=flush_buf) * 1000.0
                gbps = (fq4_bytes / (us * 1e-6)) / 1e9
                acc = rel_l2_and_cos(y_ref, y_c[:, :ref_n]) if y_c is not None else None
                entry["results"][label] = {"us": round(us, 2), "gbps": round(gbps, 1), "pct_peak": round(100 * gbps / peak_gbps, 1), "acc": acc}
                acc_s = f"cos={acc['cos']} rel={acc['rel_l2']}" if acc else ""
                print(f"  {label:32s}: {us:7.2f} us | {gbps:6.1f} GB/s ({100*gbps/peak_gbps:4.1f}%) {acc_s}")
            except Exception as e:
                entry["results"][label] = {"error": str(e)}
                print(f"  {label:32s}: ERR {str(e)[:120]}")

        # Baseline draft.fc dequant + F.linear fallback
        if name == "draft_fc":
            record("baseline_dequant_matmul", lambda: F.linear(x, ref_dequant_fq4(q, scale, offset)))

        # Baseline ET _int4_w4a16_splitk_kernel (exact signature with redundant uint8 metadata)
        if et_splitk is not None:
            for sk in (1, 2, 4):
                out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16) if sk == 1 else torch.empty((sk, M, N), device="cuda", dtype=torch.float32)
                def run_et(out=out, sk=sk):
                    grid = (triton.cdiv(N, 64), sk)
                    kern = et_direct if sk == 1 else et_splitk
                    kern[grid](
                        x, q, s_code, scale, z_code, z_step, out,
                        M, N, K,
                        x.stride(0), x.stride(1),
                        q.stride(0), q.stride(1),
                        s_code.stride(0), s_code.stride(1),
                        scale.stride(0), scale.stride(1),
                        z_code.stride(0), z_code.stride(1),
                        z_step.stride(0), z_step.stride(1),
                        out.stride(0) if sk > 1 else 0,
                        out.stride(-2), out.stride(-1),
                        STATIC_M=True, BUCKET=16,
                        BLOCK_M=16, BLOCK_N=64, SPLIT_K=sk,
                        PIPELINE_STAGES=2,
                        num_warps=4, num_stages=2,
                    )
                    return out
                record(f"et_int4_w4a16_sk{sk}", run_et)

        # K3-Triton: dedicated gs=256 fq4 (compare fast BF16 vs exact FP32 dequant)
        for fp32_deq, tag in [(False, "bf16"), (True, "fp32")]:
            for bn, bk, sk, w, st in [(64, 256, 1, 4, 2), (64, 256, 2, 4, 2), (64, 256, 4, 4, 2), (64, 256, 8, 4, 2)]:
                if K % (bk * sk) != 0 and sk > 1:
                    continue
                if fp32_deq and sk == 4:
                    continue
                out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16) if sk == 1 else torch.empty((sk, M, N), device="cuda", dtype=torch.float32)
                def run_tr(out=out, bn=bn, bk=bk, sk=sk, w=w, st=st, fp32_deq=fp32_deq):
                    grid = (triton.cdiv(M, 16) * triton.cdiv(N, bn), sk)
                    _fq4_w4a16_kernel[grid](x, q, scale, offset, out, M, N, K, sk, BM=16, BN=bn, BK=bk, FUSED_GATE_UP=False, FP32_DEQ=fp32_deq, num_warps=w, num_stages=st)
                    return out
                record(f"tr_fq4_{tag}_bn{bn}_sk{sk}", run_tr, lambda r=run_tr, sk=sk: r() if sk == 1 else r().sum(0).to(torch.bfloat16))

        # K3-CUDA: deferred-scale+offset gs=256 uint4 kernel
        if ext is not None:
            for rpw in (1, 2, 4):
                for sk in (1, 2, 4):
                    record(f"cuda_fq4_rpw{rpw}_sk{sk}", lambda rpw=rpw, sk=sk: ext.launch_fq4_cuda(x, q, scale, offset, sk, rpw), lambda rpw=rpw, sk=sk: ext.launch_fq4_cuda(x, q, scale, offset, sk, rpw))

        report["shapes"][name] = entry

    # K3 fused gate_up + SwiGLU (M=16, 2x19968, K=6656)
    print("\n=== K3: Fused fq4 gate_up + SwiGLU (M=16, 2x19968, K=6656) ===")
    x, q, scale, offset, *_ = make_fq4_inputs(16, 39936, 6656)
    gu_bytes = 39936 * (6656 // 2 + 4 * (6656 // 256))
    ref_g = F.linear(x, ref_dequant_fq4(q[:256], scale[:256], offset[:256]))
    ref_u = F.linear(x, ref_dequant_fq4(q[19968:19968 + 256], scale[19968:19968 + 256], offset[19968:19968 + 256]))
    ref_gu = F.silu(ref_g) * ref_u
    if ext is not None:
        yc = ext.launch_fq4_cuda_gate_up(x, q, scale, offset)
        us = bench_ms(lambda: ext.launch_fq4_cuda_gate_up(x, q, scale, offset), 5, 15, flush_buf=flush_buf) * 1000.0
        gbps = (gu_bytes / (us * 1e-6)) / 1e9
        report["k3_gate_up"]["cuda_fq4_fused"] = {"us": round(us, 2), "gbps": round(gbps, 1), "pct_peak": round(100 * gbps / peak_gbps, 1), "acc": rel_l2_and_cos(ref_gu, yc[:, :256])}
        print(f"  cuda_fq4_fused                  : {us:7.2f} us | {gbps:6.1f} GB/s ({100*gbps/peak_gbps:4.1f}%) acc={report['k3_gate_up']['cuda_fq4_fused']['acc']}")
    for bn, bk, w, st in [(64, 256, 4, 2), (128, 256, 8, 2)]:
        out = torch.empty((16, 19968), device="cuda", dtype=torch.bfloat16)
        def run_gu(out=out, bn=bn, bk=bk, w=w, st=st):
            grid = (triton.cdiv(19968, bn), 1)
            _fq4_w4a16_kernel[grid](x, q, scale, offset, out, 16, 39936, 6656, 1, BM=16, BN=bn, BK=bk, FUSED_GATE_UP=True, num_warps=w, num_stages=st)
            return out
        yc = run_gu()
        us = bench_ms(run_gu, 5, 15, flush_buf=flush_buf) * 1000.0
        gbps = (gu_bytes / (us * 1e-6)) / 1e9
        report["k3_gate_up"][f"tr_fq4_fused_bn{bn}_bk{bk}"] = {"us": round(us, 2), "gbps": round(gbps, 1), "pct_peak": round(100 * gbps / peak_gbps, 1), "acc": rel_l2_and_cos(ref_gu, yc[:, :256])}
        print(f"  tr_fq4_fused_bn{bn}_bk{bk}          : {us:7.2f} us | {gbps:6.1f} GB/s ({100*gbps/peak_gbps:4.1f}%) acc={report['k3_gate_up'][f'tr_fq4_fused_bn{bn}_bk{bk}']['acc']}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[wave1b] Saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
