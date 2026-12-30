#!/usr/bin/env python3
"""Exact NVIDIA ModelOpt-compatible NVFP4 quantizer + verifier for Muse-Glimmer-30B (1.0).

Includes vectorized per-block MSE-optimal FP8 scale search and algebraically exact
SmoothQuant/AWQ-Lite per-channel scaling (absorbed into RMSNorm weights and mlp.up_proj)
with 100% identical ModelOpt NVFP4 tensor schema (zero runtime overhead in smiddy/vLLM/TRT-LLM).

Produces two HuggingFace repositories matching Meta's Glimmer 1.5 NVFP4 layout 1-for-1:
  1. Target:    meta-models/Muse-Glimmer-30B           -> rjevans/Muse-Glimmer-30B-NVFP4
       - mlp.{gate_proj,up_proj}:  NVFP4 (group_size=16, tied weight_scale_2 & input_scale)
       - mlp.down_proj:            NVFP4 (group_size=16, weight_scale_2 & input_scale)
       - self_attn.{q,k,v,gate}:   W4A16_NVFP4 (group_size=16, tied weight_scale_2)
       - self_attn.o_proj:         W4A16_NVFP4 (group_size=16)
       - embed_tokens, lm_head:    W4A16_NVFP4 (group_size=16)
       - vision tower/adapter/proj & all norms: kept in BF16
  2. Assistant: meta-models/Muse-Glimmer-30B-assistant -> rjevans/Muse-Glimmer-30B-NVFP4-assistant
       - encoder.fc, q_proj, o_proj, down_proj: W4A16_NVFP4 (group_size=16)
       - k_proj+v_proj, gate_proj+up_proj:      W4A16_NVFP4 (group_size=16, tied weight_scale_2)
       - all norms: kept in BF16

Supports:
  --self-test       Run unit tests on FP4 E2M1 rounding, packing, tied scales, MSE, and AWQ invariance.
  --target-only     Only quantize & evaluate the target model.
  --assistant-only  Only quantize & verify the assistant model.
  --upload          Upload verified artifacts to HuggingFace Hub.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

TARGET_SRC_REPO = "meta-models/Muse-Glimmer-30B"
ASSISTANT_SRC_REPO = "meta-models/Muse-Glimmer-30B-assistant"

DEFAULT_TARGET_OUT_REPO = "rjevans/Muse-Glimmer-30B-NVFP4"
DEFAULT_ASSISTANT_OUT_REPO = "rjevans/Muse-Glimmer-30B-NVFP4-assistant"

GROUP_SIZE = 16
FP4_MAX = 6.0
FP8_E4M3_MAX = 448.0
GLOBAL_SCALE_DIV = FP4_MAX * FP8_E4M3_MAX  # 2688.0

MSE_ALPHAS = (0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
MSE_ALPHAS_46 = (0.75, 0.85, 0.95, 1.00, 1.15, 1.33, 1.50)
AWQ_ALPHAS = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75)

# Exact FP4 E2M1 decode table: codes 0..7 positive, 8..15 negative.
FP4_E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

# Vision modules excluded from quantization (matching meta-models/Muse-Glimmer-1.5-30B-NVFP4).
TARGET_EXCLUDE_MODULES = [
    "model.vision_tower.patch_embedder.patch_embedding",
    "model.vision_adapter.fc1",
    "model.vision_adapter.fc2",
    "model.vision_projection",
]

EVAL_PROMPTS = [
    "Write a Python function `merge_intervals(intervals)` that merges overlapping [start, end] pairs and explain its time complexity briefly.",
    "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Show the algebra clearly.",
    "Explain the difference between sliding window attention and full global attention in a Transformer.",
    "In Rust, what is the difference between `&str`, `String`, and `Cow<'_, str>`? Give a short example.",
    "Summarize why block-16 FP8 scaling improves 4-bit floating-point quantization accuracy compared to a single per-tensor scale.",
]

CODE_CALIB_SNIPPETS = [
    '''def binary_search(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
''',
    '''pub fn parse_header(line: &str) -> Option<(&str, &str)> {
    let (k, v) = line.split_once(':')?;
    let k = k.trim();
    if k.is_empty() { return None; }
    Some((k, v.trim()))
}
''',
    '''__global__ void rmsnorm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* y, int K, float eps) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = __bfloat162float(x[i]);
        sum += v * v;
    }
    // block reduce...
}
''',
    '''SELECT d.department_name, COUNT(e.id) AS headcount, AVG(e.salary) AS avg_salary
FROM departments d
LEFT JOIN employees e ON e.department_id = d.id AND e.active = true
GROUP BY d.department_name
HAVING COUNT(e.id) >= 5
ORDER BY avg_salary DESC;
''',
    '''Explain step by step how TCP congestion control transitions from slow start to congestion avoidance, and what happens on triple duplicate ACK versus a retransmission timeout (RTO).''',
    '''{"role": "user", "content": "Review this diff and check for integer overflow, buffer bounds, and missing error handling in the safetensors header parser."}''',
]


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def quantize_fp4_e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """Quantize float32 tensor to FP4 E2M1 uint8 codes (0..15) using exact round-to-nearest-even.

    Midpoints: [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    Ties-to-even: 0.25->0, 0.75->2, 1.25->2, 1.75->4, 2.5->4, 3.5->6, 5.0->6.
    """
    mag = x.abs()
    code = (
        (mag > 0.25).to(torch.uint8)
        + (mag >= 0.75).to(torch.uint8)
        + (mag > 1.25).to(torch.uint8)
        + (mag >= 1.75).to(torch.uint8)
        + (mag > 2.5).to(torch.uint8)
        + (mag >= 3.5).to(torch.uint8)
        + (mag > 5.0).to(torch.uint8)
    )
    sign_bit = (x < 0).to(torch.uint8) << 3
    return sign_bit | code


def pack_fp4_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack uint8 FP4 codes along last dim: even index -> low nibble, odd index -> high nibble."""
    if codes.shape[-1] % 2 != 0:
        raise ValueError(f"Last dim must be even for FP4 packing, got {codes.shape[-1]}")
    lo = codes[..., 0::2] & 0x0F
    hi = (codes[..., 1::2] & 0x0F) << 4
    return (lo | hi).contiguous()


def unpack_fp4_codes(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 FP4 bytes into uint8 codes (0..15) along last dim."""
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    out = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=torch.uint8, device=packed.device)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}


def fp4_lut(device: torch.device) -> torch.Tensor:
    t = _LUT_CACHE.get(device)
    if t is None:
        t = torch.tensor(FP4_E2M1_TABLE, dtype=torch.float32, device=device)
        _LUT_CACHE[device] = t
    return t


def compute_global_scale_2(amax: float | torch.Tensor) -> float:
    if isinstance(amax, torch.Tensor):
        v = float(amax.detach().float().item())
    else:
        v = float(amax)
    if not math.isfinite(v) or v < 0.0:
        raise ValueError(f"Invalid amax for scale_2: {v}")
    return max(v / GLOBAL_SCALE_DIV, 1e-12)


def q_fp4_val_ste(x: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Fake-quant FP4 E2M1 with straight-through estimator."""
    c = quantize_fp4_e2m1_codes(x.detach())
    q = lut[c.long()]
    return x + (q - x).detach()


@torch.no_grad()
def quantize_nvfp4_tensor(
    w: torch.Tensor,
    shared_scale_2: Optional[float] = None,
    group_size: int = GROUP_SIZE,
    chunk_rows: int = 2048,
    mse_search: bool = True,
    H_blocks: Optional[torch.Tensor] = None,
    use_gptq16: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight [N, K] into ModelOpt NVFP4 format.

    When mse_search=True, evaluates candidate FP8 block scales a * (block_amax / (6 * s2)).
    If H_blocks [K//16, 16, 16] is provided, searches MSE_ALPHAS_46 minimizing exact local-Hessian
    quadratic output error sum_{i,j} d_i H_{ij} d_j. If use_gptq16=True and H_blocks is provided,
    applies guarded within-block 16x16 Cholesky GPTQ keeping the chosen FP8 block scales fixed.

    Returns (packed_u8 [N, K//2], weight_scale_e4m3 [N, K//16], weight_scale_2_f32 []).
    """
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(w.shape)}")
    n, k = w.shape
    if k % group_size != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size}")

    if shared_scale_2 is None:
        amax = w.abs().amax()
        s2_val = compute_global_scale_2(amax)
    else:
        s2_val = float(shared_scale_2)
        if not math.isfinite(s2_val) or s2_val <= 0.0:
            raise ValueError(f"Invalid shared_scale_2: {s2_val}")

    scale_2 = torch.tensor(s2_val, dtype=torch.float32, device=w.device)
    packed = torch.empty((n, k // 2), dtype=torch.uint8, device=w.device)
    w_scale = torch.empty((n, k // group_size), dtype=torch.float8_e4m3fn, device=w.device)
    inv_6_s2 = 1.0 / (FP4_MAX * s2_val)
    lut = fp4_lut(w.device)
    alphas = MSE_ALPHAS_46 if H_blocks is not None else MSE_ALPHAS
    hb = H_blocks.to(device=w.device, dtype=torch.float32) if H_blocks is not None else None

    Hinv_diag_ratio = None
    if use_gptq16 and hb is not None:
        eye = torch.eye(group_size, device=w.device, dtype=torch.float32).unsqueeze(0)
        damp = 0.01 * hb.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
        H_d = hb + damp * eye
        try:
            L = torch.linalg.cholesky(H_d)
            Hinv = torch.cholesky_inverse(L)
            Hinv_u = torch.linalg.cholesky(Hinv, upper=True)
            Hinv_diag_ratio = Hinv_u / Hinv_u.diagonal(dim1=-2, dim2=-1).clamp(min=1e-8).unsqueeze(-1)
        except Exception:
            Hinv_diag_ratio = None

    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        blk = w[r0:r1].to(torch.float32).view(r1 - r0, k // group_size, group_size)
        blk_amax = blk.abs().amax(dim=-1)
        if not mse_search:
            sc_fp8 = (blk_amax * inv_6_s2).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
            eff_u = (sc_fp8.to(torch.float32) * s2_val).unsqueeze(-1)
            scaled = torch.where(eff_u > 0.0, blk / eff_u.clamp(min=1e-30), torch.zeros_like(blk))
            codes = quantize_fp4_e2m1_codes(scaled)
            best_dq = lut[codes.long()] * eff_u
            best_sc_f = sc_fp8.to(torch.float32)
        else:
            best_err = torch.full(blk_amax.shape, float("inf"), dtype=torch.float32, device=w.device)
            best_sc = torch.zeros(blk_amax.shape, dtype=torch.uint8, device=w.device)
            best_codes = torch.zeros(blk.shape, dtype=torch.uint8, device=w.device)
            best_dq = torch.zeros_like(blk)
            for a in alphas:
                sc_fp8 = (blk_amax * (a * inv_6_s2)).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                eff_u = (sc_fp8.to(torch.float32) * s2_val).unsqueeze(-1)
                scaled = torch.where(eff_u > 0.0, blk / eff_u.clamp(min=1e-30), torch.zeros_like(blk))
                c = quantize_fp4_e2m1_codes(scaled)
                dq = lut[c.long()] * eff_u
                d = blk - dq
                if hb is not None:
                    hd = torch.einsum("rgi,gij->rgj", d, hb)
                    err = (d * hd).sum(dim=-1)
                else:
                    err = d.square().sum(dim=-1)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_sc = torch.where(better, sc_fp8.view(torch.uint8), best_sc)
                best_codes = torch.where(better.unsqueeze(-1), c, best_codes)
                best_dq = torch.where(better.unsqueeze(-1), dq, best_dq)
            sc_fp8 = best_sc.view(torch.float8_e4m3fn)
            codes = best_codes
            best_sc_f = sc_fp8.to(torch.float32)

        if Hinv_diag_ratio is not None:
            W_work = blk.clone()
            eff_b = (best_sc_f * s2_val).unsqueeze(-1)
            eff_safe = eff_b.clamp(min=1e-30)
            q_codes = torch.zeros_like(codes)
            q_vals = torch.zeros_like(blk)
            for j in range(group_size):
                wj = W_work[..., j]
                ej = eff_b[..., 0]
                scaled_j = torch.where(ej > 0.0, wj / eff_safe[..., 0], torch.zeros_like(wj))
                cj = quantize_fp4_e2m1_codes(scaled_j)
                qj = lut[cj.long()] * ej
                q_codes[..., j] = cj
                q_vals[..., j] = qj
                err_j = (wj - qj).unsqueeze(-1)
                if j < group_size - 1:
                    upd = err_j * Hinv_diag_ratio[:, j, j + 1 :].unsqueeze(0)
                    W_work[..., j + 1 :] -= upd
            d_orig = blk - best_dq
            e_orig = (d_orig * torch.einsum("rgi,gij->rgj", d_orig, hb)).sum(dim=-1)
            d_new = blk - q_vals
            e_new = (d_new * torch.einsum("rgi,gij->rgj", d_new, hb)).sum(dim=-1)
            imp = e_new < e_orig
            codes = torch.where(imp.unsqueeze(-1), q_codes, codes)

        packed[r0:r1] = pack_fp4_codes(codes.view(r1 - r0, k))
        w_scale[r0:r1] = sc_fp8

    return packed, w_scale, scale_2


@torch.no_grad()
def dequantize_nvfp4_tensor(
    packed: torch.Tensor,
    w_scale: torch.Tensor,
    scale_2: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    group_size: int = GROUP_SIZE,
    chunk_rows: int = 4096,
) -> torch.Tensor:
    """Dequantize ModelOpt NVFP4 (packed, w_scale, scale_2) back to [N, K]."""
    n, k_half = packed.shape
    k = k_half * 2
    s2 = float(scale_2.item())
    lut = fp4_lut(packed.device)
    out = torch.empty((n, k), dtype=out_dtype, device=packed.device)
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        codes = unpack_fp4_codes(packed[r0:r1])
        vals = lut[codes.long()].view(r1 - r0, k // group_size, group_size)
        eff = (w_scale[r0:r1].to(torch.float32) * s2).unsqueeze(-1)
        out[r0:r1] = (vals * eff).view(r1 - r0, k).to(out_dtype)
    return out


@torch.no_grad()
def fake_quant_nvfp4_act(
    x: torch.Tensor,
    input_scale: torch.Tensor,
    group_size: int = GROUP_SIZE,
) -> torch.Tensor:
    """Simulate exact NVFP4 activation quantization (block-16 FP8 E4M3 + FP4 E2M1)."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % group_size != 0:
        raise ValueError(f"Activation last dim K={k} not divisible by {group_size}")
    s2 = float(input_scale.item())
    inv_6_s2 = 1.0 / (FP4_MAX * s2)
    lut = fp4_lut(x.device)

    x_2d = x.reshape(-1, k)
    rows = x_2d.shape[0]
    out_2d = torch.empty_like(x_2d)
    chunk_rows = 2048
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        blk = x_2d[r0:r1].to(torch.float32).view(r1 - r0, k // group_size, group_size)
        blk_amax = blk.abs().amax(dim=-1)
        sc_fp8 = (blk_amax * inv_6_s2).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        eff = (sc_fp8.to(torch.float32) * s2).unsqueeze(-1)
        scaled = torch.where(
            eff > 0.0,
            blk / eff.clamp(min=1e-30),
            torch.zeros_like(blk),
        )
        codes = quantize_fp4_e2m1_codes(scaled)
        deq = lut[codes.long()] * eff
        out_2d[r0:r1] = deq.view(r1 - r0, k).to(x.dtype)
    return out_2d.view(orig_shape)


@torch.no_grad()
def find_best_smooth_scale(
    w_list: List[torch.Tensor],
    act_max: torch.Tensor,
    x_sample: torch.Tensor,
    quant_act: bool,
    alphas: Tuple[float, ...] = AWQ_ALPHAS,
    clamp_min: float = 0.1,
    clamp_max: float = 10.0,
    max_out_rows_per_w: int = 4096,
) -> Tuple[torch.Tensor, float, float]:
    """SmoothQuant / AWQ-Lite grid search minimizing exact layer output MSE on x_sample.

    Returns (best_s [K] float32 on device, best_alpha, error_ratio_vs_baseline).
    alpha == 0.0 uses s = ones (guaranteed best_err <= unscaled MSE baseline).
    """
    device = w_list[0].device
    x = x_sample.to(device=device, dtype=torch.bfloat16)
    am = act_max.to(device=device, dtype=torch.float32).clamp(min=1e-5)

    # Optionally slice huge matrices (e.g. lm_head [202048, 6656]) for fast, bounded-VRAM search.
    w_eval = []
    w_max = torch.zeros_like(am)
    for w in w_list:
        w_max = torch.maximum(w_max, w.abs().amax(dim=0).to(torch.float32))
        if w.shape[0] > max_out_rows_per_w:
            stride = max(1, w.shape[0] // max_out_rows_per_w)
            w_eval.append(w[::stride][:max_out_rows_per_w])
        else:
            w_eval.append(w)
    w_max = w_max.clamp(min=1e-5)

    # Reference full-precision outputs (on BF16 inputs/weights with FP32 matmul accumulation).
    ref_outs = [F.linear(x, we) for we in w_eval]

    best_err = float("inf")
    base_err = float("inf")
    best_alpha = 0.0
    best_s = torch.ones_like(am)

    for alpha in alphas:
        if alpha == 0.0:
            s = torch.ones_like(am)
        else:
            s = (am.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=1e-6)
            geo = torch.exp(torch.log(s).mean())
            s = (s / geo).clamp(min=clamp_min, max=clamp_max)

        s_bf16 = s.to(torch.bfloat16)
        x_s = (x.float() / s).to(torch.bfloat16) if alpha != 0.0 else x
        if quant_act:
            inp_s = torch.tensor(compute_global_scale_2(x_s.abs().amax()), dtype=torch.float32, device=device)
            x_q = fake_quant_nvfp4_act(x_s, inp_s)
        else:
            x_q = x_s

        # Tied weight_scale_2 across w_eval after scaling by s.
        ws_list = [(we.float() * s).to(torch.bfloat16) if alpha != 0.0 else we for we in w_eval]
        grp_amax = max(float(ws.abs().amax().item()) for ws in ws_list)
        grp_s2 = compute_global_scale_2(grp_amax)

        err = 0.0
        for ref_y, ws in zip(ref_outs, ws_list):
            p, sc, s2t = quantize_nvfp4_tensor(ws, shared_scale_2=grp_s2, mse_search=True)
            wq = dequantize_nvfp4_tensor(p, sc, s2t, out_dtype=torch.bfloat16)
            y_q = F.linear(x_q, wq)
            diff = (ref_y.float() - y_q.float())
            err += float(diff.square().sum().item())
            del p, sc, s2t, wq, y_q, diff
        del x_s, x_q, ws_list

        if alpha == 0.0:
            base_err = err
        if err < best_err:
            best_err = err
            best_alpha = alpha
            best_s = s.clone()

    ratio = best_err / max(base_err, 1e-30)
    return best_s, best_alpha, ratio


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1)
    bf = b.reshape(-1)
    n = af.numel()
    dot = 0.0
    na = 0.0
    nb = 0.0
    chunk = 8_000_000
    for i in range(0, n, chunk):
        ac = af[i : i + chunk].to(torch.float64)
        bc = bf[i : i + chunk].to(torch.float64)
        dot += float(torch.dot(ac, bc).item())
        na += float(torch.dot(ac, ac).item())
        nb += float(torch.dot(bc, bc).item())
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom == 0.0:
        return 1.0
    return dot / denom


def run_self_test() -> None:
    log("Running NVFP4 quantization + MSE + AWQ self-tests...")

    # 1. Exact FP4 E2M1 midpoint ties-to-even rounding.
    boundary_cases = [
        (0.0, 0), (-0.0, 0), (0.24, 0), (0.25, 0), (0.26, 1),
        (0.5, 1), (0.74, 1), (0.75, 2), (0.76, 2),
        (1.0, 2), (1.24, 2), (1.25, 2), (1.26, 3),
        (1.5, 3), (1.74, 3), (1.75, 4), (1.76, 4),
        (2.0, 4), (2.49, 4), (2.50, 4), (2.51, 5),
        (3.0, 5), (3.49, 5), (3.50, 6), (3.51, 6),
        (4.0, 6), (4.99, 6), (5.00, 6), (5.01, 7),
        (6.0, 7), (100.0, 7),
        (-0.25, 8), (-0.26, 9), (-0.75, 10), (-1.25, 10),
        (-1.75, 12), (-2.5, 12), (-3.5, 14), (-5.0, 14), (-100.0, 15),
    ]
    xs = torch.tensor([c[0] for c in boundary_cases], dtype=torch.float32)
    got = quantize_fp4_e2m1_codes(xs).tolist()
    exp = [c[1] for c in boundary_cases]
    assert got == exp, f"FP4 midpoint mismatch!\n  got={got}\n  exp={exp}"
    log(f"  [PASS] FP4 E2M1 midpoint ties-to-even ({len(boundary_cases)} cases)")

    # 2. Pack/unpack nibble order (even -> low nibble, odd -> high nibble).
    codes = torch.arange(16, dtype=torch.uint8).unsqueeze(0)
    packed = pack_fp4_codes(codes)
    assert packed.shape == (1, 8)
    assert int(packed[0, 0].item()) == (0 | (1 << 4))
    assert int(packed[0, 7].item()) == (14 | (15 << 4))
    assert torch.equal(unpack_fp4_codes(packed), codes)
    log("  [PASS] Nibble pack/unpack order (lo=even, hi=odd)")

    # 3. Tied weight_scale_2 concatenation equivalence with MSE search enabled (bit-exact!).
    torch.manual_seed(42)
    a = torch.randn(256, 6656, dtype=torch.bfloat16) * 0.02
    b = torch.randn(128, 6656, dtype=torch.bfloat16) * 0.05
    cat_ab = torch.cat([a, b], dim=0)
    s2 = compute_global_scale_2(cat_ab.abs().amax())
    pa, sa, s2a = quantize_nvfp4_tensor(a, shared_scale_2=s2, mse_search=True)
    pb, sb, s2b = quantize_nvfp4_tensor(b, shared_scale_2=s2, mse_search=True)
    pc, sc, s2c = quantize_nvfp4_tensor(cat_ab, shared_scale_2=s2, mse_search=True)
    assert torch.equal(torch.cat([pa, pb], dim=0), pc)
    assert torch.equal(torch.cat([sa.view(torch.uint8), sb.view(torch.uint8)], dim=0), sc.view(torch.uint8))
    assert torch.equal(s2a, s2c) and torch.equal(s2b, s2c)
    log("  [PASS] Tied weight_scale_2 concatenation (mse_search=True) is bit-for-bit identical")

    # 4. MSE search strictly beats RTN on random normal weight matrix.
    w_test = torch.randn(1024, 1024, dtype=torch.bfloat16) * 0.02
    p_rtn, s_rtn, s2_rtn = quantize_nvfp4_tensor(w_test, mse_search=False)
    dw_rtn = dequantize_nvfp4_tensor(p_rtn, s_rtn, s2_rtn)
    p_mse, s_mse, s2_mse = quantize_nvfp4_tensor(w_test, mse_search=True)
    dw_mse = dequantize_nvfp4_tensor(p_mse, s_mse, s2_mse)
    err_rtn = float((w_test.float() - dw_rtn.float()).square().sum().item())
    err_mse = float((w_test.float() - dw_mse.float()).square().sum().item())
    cs_rtn = cosine_sim(w_test, dw_rtn)
    cs_mse = cosine_sim(w_test, dw_mse)
    assert err_mse < err_rtn and cs_mse > cs_rtn, f"MSE did not beat RTN: {err_mse} vs {err_rtn}"
    log(f"  [PASS] MSE beats RTN: L2_err {err_mse:.4f} < {err_rtn:.4f}, cos {cs_mse:.6f} > {cs_rtn:.6f}")

    # 5. SmoothQuant/AWQ algebraic invariance + outlier improvement.
    x_awq = torch.randn(128, 512, dtype=torch.float32) * 0.5
    x_awq[:, 0] *= 40.0  # strong activation outlier channel
    w_awq = torch.randn(256, 512, dtype=torch.float32) * 0.02
    s_rand = torch.exp(torch.randn(512) * 0.5).clamp(0.1, 10.0)
    y_orig = F.linear(x_awq, w_awq)
    y_scaled = F.linear(x_awq / s_rand, w_awq * s_rand)
    max_diff = float((y_orig - y_scaled).abs().max().item())
    assert max_diff < 1e-4, f"AWQ scaling invariance broken: max_diff={max_diff}"
    best_s, best_a, ratio = find_best_smooth_scale(
        [w_awq.to(torch.bfloat16)],
        x_awq.abs().amax(dim=0),
        x_awq.to(torch.bfloat16),
        quant_act=True,
    )
    assert ratio < 0.7, f"AWQ failed to reduce outlier W4A4 error significantly: ratio={ratio:.4f}"
    log(f"  [PASS] AWQ invariance (max_diff={max_diff:.2e}) & outlier fix (alpha={best_a}, mse_ratio={ratio:.4f})")

    # 6. Zero-block safety.
    z = torch.zeros(32, 64, dtype=torch.bfloat16)
    z[0, :16] = 1.0
    pz, sz, s2z = quantize_nvfp4_tensor(z, mse_search=True)
    dz = dequantize_nvfp4_tensor(pz, sz, s2z)
    assert torch.isfinite(dz).all() and float(dz[1:].abs().max().item()) == 0.0
    log("  [PASS] Zero-block safety (no NaN/Inf)")

    # 7. Local-Hessian 4/6 scale pick improves Hessian-weighted output error over unweighted L2.
    torch.manual_seed(7)
    xh = torch.randn(256, 64, dtype=torch.float32)
    xh[:, 0::16] *= 25.0  # strong structured input channel within each block-16
    xh_b = xh.view(256, 4, 16)
    H_b = torch.einsum("tgi,tgj->gij", xh_b, xh_b) / xh.shape[0]
    wh = torch.randn(128, 64, dtype=torch.bfloat16) * 0.05
    p_l2, s_l2, s2_l2 = quantize_nvfp4_tensor(wh, mse_search=True)
    dw_l2 = dequantize_nvfp4_tensor(p_l2, s_l2, s2_l2)
    p_hb, s_hb, s2_hb = quantize_nvfp4_tensor(wh, mse_search=True, H_blocks=H_b)
    dw_hb = dequantize_nvfp4_tensor(p_hb, s_hb, s2_hb)
    e_l2 = float((F.linear(xh, wh.float()) - F.linear(xh, dw_l2.float())).square().sum().item())
    e_hb = float((F.linear(xh, wh.float()) - F.linear(xh, dw_hb.float())).square().sum().item())
    assert e_hb <= e_l2 + 1e-4, f"Local-Hessian 4/6 worse than L2: {e_hb:.4f} vs {e_l2:.4f}"
    p_gq, s_gq, s2_gq = quantize_nvfp4_tensor(wh, mse_search=True, H_blocks=H_b, use_gptq16=True)
    dw_gq = dequantize_nvfp4_tensor(p_gq, s_gq, s2_gq)
    e_gq = float((F.linear(xh, wh.float()) - F.linear(xh, dw_gq.float())).square().sum().item())
    assert e_gq <= e_hb + 1e-3, f"GPTQ-16 worse than LH 4/6: {e_gq:.4f} vs {e_hb:.4f}"
    log(f"  [PASS] Local-Hessian 4/6 ({e_hb:.4f}) & GPTQ-16 ({e_gq:.4f}) <= L2 ({e_l2:.4f})")

    log("ALL SELF-TESTS PASSED.")


class ShardWriter:
    """Streaming safetensors shard writer that keeps host RAM bounded."""

    def __init__(self, out_dir: Path, max_shard_bytes: int = 4_200_000_000) -> None:
        self.out_dir = out_dir
        self.max_shard_bytes = max_shard_bytes
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._buf: Dict[str, torch.Tensor] = {}
        self._buf_bytes = 0
        self._shards: List[Tuple[Path, List[str]]] = []
        self._total_bytes = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        t = tensor.detach().cpu().contiguous()
        nbytes = t.numel() * t.element_size()
        if self._buf and self._buf_bytes + nbytes > self.max_shard_bytes:
            self._flush()
        self._buf[name] = t
        self._buf_bytes += nbytes
        self._total_bytes += nbytes

    def _flush(self) -> None:
        from safetensors.torch import save_file

        if not self._buf:
            return
        idx = len(self._shards) + 1
        tmp_path = self.out_dir / f"model-{idx:05d}-of-TMP.safetensors"
        save_file(self._buf, str(tmp_path), metadata={"format": "pt"})
        self._shards.append((tmp_path, list(self._buf.keys())))
        log(f"  Wrote shard #{idx}: {len(self._buf)} tensors, {self._buf_bytes / 1e9:.2f} GB")
        self._buf.clear()
        self._buf_bytes = 0
        gc.collect()

    def finalize(self) -> Tuple[int, int]:
        self._flush()
        n_shards = len(self._shards)
        weight_map: Dict[str, str] = {}
        for i, (tmp_path, keys) in enumerate(self._shards, start=1):
            final_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
            final_path = self.out_dir / final_name
            tmp_path.rename(final_path)
            for k in keys:
                weight_map[k] = final_name
        index_obj = {
            "metadata": {"total_size": self._total_bytes},
            "weight_map": weight_map,
        }
        (self.out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n")
        return n_shards, self._total_bytes


def build_calibration_and_eval_tokens(
    tokenizer,
    num_calib: int = 128,
    num_eval: int = 64,
    seq_len: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic calibration windows and strictly held-out WikiText-2 test windows."""
    from datasets import load_dataset

    def stream_tokens(config: str, split: str, needed: int) -> List[int]:
        ds = load_dataset("Salesforce/wikitext", config, split=split, streaming=True)
        toks: List[int] = []
        buf: List[str] = []
        for row in ds:
            txt = row.get("text") or ""
            if txt.strip():
                buf.append(txt)
            if len(buf) >= 128:
                ids = tokenizer("\n\n".join(buf), add_special_tokens=False)["input_ids"]
                toks.extend(ids)
                buf.clear()
                if len(toks) >= needed:
                    break
        if buf and len(toks) < needed:
            ids = tokenizer("\n\n".join(buf), add_special_tokens=False)["input_ids"]
            toks.extend(ids)
        return toks

    log(f"Tokenizing held-out WikiText-2 test set ({num_eval} x {seq_len} = {num_eval * seq_len} tokens)...")
    eval_need = num_eval * seq_len
    eval_toks = stream_tokens("wikitext-2-raw-v1", "test", eval_need)
    if len(eval_toks) < eval_need:
        raise RuntimeError(f"Insufficient WikiText-2 test tokens: {len(eval_toks)} < {eval_need}")
    eval_tensor = torch.tensor(eval_toks[:eval_need], dtype=torch.long).view(num_eval, seq_len)

    log(f"Tokenizing calibration set ({num_calib} x {seq_len} = {num_calib * seq_len} tokens)...")
    code_windows = min(16, max(4, num_calib // 8))
    wt_windows = num_calib - code_windows
    wt_need = wt_windows * seq_len
    try:
        cal_toks = stream_tokens("wikitext-103-raw-v1", "train", wt_need)
    except Exception as e:
        log(f"  wikitext-103-raw-v1 fallback to wikitext-2-raw-v1 train: {e}")
        cal_toks = stream_tokens("wikitext-2-raw-v1", "train", wt_need)
    if len(cal_toks) < wt_need:
        reps = (wt_need + len(cal_toks) - 1) // len(cal_toks)
        cal_toks = (cal_toks * reps)[:wt_need]
    cal_list = [cal_toks[i * seq_len : (i + 1) * seq_len] for i in range(wt_windows)]

    code_blob = "\n\n---\n\n".join(CODE_CALIB_SNIPPETS * 8)
    code_ids = tokenizer(code_blob, add_special_tokens=False)["input_ids"]
    while len(code_ids) < code_windows * seq_len:
        code_ids.extend(code_ids)
    for i in range(code_windows):
        cal_list.append(code_ids[i * seq_len : (i + 1) * seq_len])

    calib_tensor = torch.tensor(cal_list[:num_calib], dtype=torch.long)
    log(f"  Ready: calib={tuple(calib_tensor.shape)} eval={tuple(eval_tensor.shape)}")
    return calib_tensor, eval_tensor


@torch.inference_mode()
def evaluate_model(
    model,
    tokenizer,
    eval_tokens: torch.Tensor,
    kl_windows: int = 4,
    kl_tokens_per_window: int = 64,
    ref_logprobs: Optional[List[torch.Tensor]] = None,
    run_generations: bool = True,
    device: str = "cuda:0",
    label: str = "model",
) -> Dict:
    """Measure WikiText-2 test PPL, optional KL/top-1 vs BF16, and chat-formatted greedy generations."""
    t0 = time.time()
    n_win, _ = eval_tokens.shape
    total_nll = 0.0
    total_toks = 0
    captured_logprobs: List[torch.Tensor] = []
    kl_sum = 0.0
    kl_count = 0
    top1_match = 0

    for i in range(n_win):
        ids = eval_tokens[i : i + 1].to(device, non_blocking=True)
        out = model(input_ids=ids, use_cache=False)
        logits = out.logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = ids[:, 1:]
        loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            reduction="sum",
        )
        total_nll += float(loss.item())
        total_toks += shift_labels.numel()

        if i < kl_windows:
            sl = shift_logits[:, :kl_tokens_per_window, :]
            lp = F.log_softmax(sl, dim=-1).squeeze(0)
            if ref_logprobs is None:
                captured_logprobs.append(lp.to(torch.bfloat16).cpu())
            else:
                ref_lp = ref_logprobs[i].to(device, dtype=torch.float32)
                ref_p = ref_lp.exp()
                kl = (ref_p * (ref_lp - lp)).sum(dim=-1)
                kl_sum += float(kl.sum().item())
                kl_count += kl.numel()
                top1_match += int((ref_lp.argmax(dim=-1) == lp.argmax(dim=-1)).sum().item())

        if (i + 1) % 16 == 0 or i + 1 == n_win:
            cur_ppl = math.exp(total_nll / max(total_toks, 1))
            log(f"  [{label}] eval {i+1}/{n_win}: ppl={cur_ppl:.4f}")

    ppl = math.exp(total_nll / max(total_toks, 1))

    generations: List[Dict[str, str]] = []
    if run_generations:
        for p_idx, prompt in enumerate(EVAL_PROMPTS):
            try:
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                formatted = prompt
            enc = tokenizer(formatted, return_tensors="pt").to(device)
            gen_ids = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )
            new_ids = gen_ids[0, enc["input_ids"].shape[1] :]
            text = tokenizer.decode(new_ids, skip_special_tokens=True)
            generations.append({"prompt": prompt, "output": text})
            log(f"  [{label}] gen[{p_idx}]: {text[:120].replace(chr(10), ' ')}")

    res: Dict = {
        "label": label,
        "wikitext2_ppl": round(ppl, 5),
        "wikitext2_nll": round(total_nll / max(total_toks, 1), 6),
        "eval_tokens": total_toks,
        "eval_seconds": round(time.time() - t0, 2),
        "generations": generations,
    }
    if ref_logprobs is not None and kl_count > 0:
        res["mean_kl_vs_bf16"] = round(kl_sum / kl_count, 6)
        res["top1_agreement_vs_bf16"] = round(top1_match / kl_count, 5)
        res["kl_positions"] = kl_count
    if ref_logprobs is None:
        res["_ref_logprobs"] = captured_logprobs
    return res


def get_lm_layers(model):
    lm = getattr(model, "language_model", None)
    if lm is None and hasattr(model, "model"):
        lm = getattr(model.model, "language_model", None)
    if lm is None:
        raise RuntimeError(f"Could not locate language_model on {type(model).__name__}")
    return lm


def quantize_target(
    work_dir: Path,
    out_repo: str,
    num_calib: int,
    num_eval: int,
    seq_len: int,
    max_ppl_degrade_pct: float,
    upload: bool,
    qad_steps: int = 48,
    qad_wins: int = 24,
    report_out: Optional[Path] = None,
) -> Dict:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration

    t_start = time.time()
    out_dir = work_dir / "Muse-Glimmer-30B-NVFP4"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"=== TARGET (AWQ-Lite + MSE): {TARGET_SRC_REPO} -> {out_repo} ===")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_SRC_REPO)
    calib_tokens, eval_tokens = build_calibration_and_eval_tokens(
        tokenizer, num_calib=num_calib, num_eval=num_eval, seq_len=seq_len
    )

    log("Loading MuseGlimmerForConditionalGeneration in BF16 on cuda:0...")
    t_load = time.time()
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        TARGET_SRC_REPO,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map={"": "cuda:0"},
        use_kernels=False,
    )
    model.eval()
    free_b, total_b = torch.cuda.mem_get_info()
    log(
        f"Loaded in {time.time() - t_load:.1f}s. VRAM used={(total_b - free_b)/1e9:.2f} GB, "
        f"free={free_b/1e9:.2f} GB"
    )

    lm = get_lm_layers(model)
    num_layers = len(lm.layers)
    log(f"Detected {num_layers} language_model layers.")

    # Step 1: Baseline BF16 evaluation (before any smoothing or quantization).
    log("Evaluating BF16 baseline (64 held-out WikiText-2 test windows)...")
    bf16_eval = evaluate_model(
        model, tokenizer, eval_tokens, run_generations=True, device="cuda:0", label="BF16"
    )
    ref_logprobs = bf16_eval.pop("_ref_logprobs")
    log(f"BF16 WikiText-2 PPL = {bf16_eval['wikitext2_ppl']:.5f}")

    # Step 2: Collect per-channel act_max and compact [2048, K] CPU samples for AWQ-Lite search.
    sample_stride = max(1, num_calib // 16)
    sample_indices = set(range(0, num_calib, sample_stride))
    tokens_per_sample_win = 128

    act_max: Dict[str, torch.Tensor] = {}
    x_samples: Dict[str, List[torch.Tensor]] = {}
    cur_win_flag = [False]
    hooks = []

    def make_stats_hook(key: str, k_dim: int):
        act_max[key] = torch.zeros(k_dim, dtype=torch.float32, device="cuda:0")
        x_samples[key] = []

        def hook(_mod, args):
            if not args or args[0] is None:
                return
            x2d = args[0].detach().reshape(-1, k_dim)
            ch_max = x2d.abs().amax(dim=0).to(torch.float32)
            torch.maximum(act_max[key], ch_max, out=act_max[key])
            if cur_win_flag[0]:
                # Take evenly spaced tokens across the sequence.
                step = max(1, x2d.shape[0] // tokens_per_sample_win)
                x_samples[key].append(x2d[::step][:tokens_per_sample_win].to(torch.bfloat16).cpu())

        return hook

    for li in range(num_layers):
        layer = lm.layers[li]
        h_dim = layer.self_attn.q_proj.in_features
        f_dim = layer.mlp.down_proj.in_features
        hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(make_stats_hook(f"L{li}.qkv", h_dim)))
        hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(make_stats_hook(f"L{li}.gu", h_dim)))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(make_stats_hook(f"L{li}.dn", f_dim)))
    lmh_k = model.lm_head.in_features
    hooks.append(model.lm_head.register_forward_pre_hook(make_stats_hook("lm_head", lmh_k)))

    log(f"Collecting per-channel activation stats & AWQ samples ({num_calib} x {seq_len})...")
    t_cal = time.time()
    with torch.inference_mode():
        for i in range(num_calib):
            cur_win_flag[0] = i in sample_indices
            ids = calib_tokens[i : i + 1].to("cuda:0", non_blocking=True)
            model(input_ids=ids, use_cache=False)
            if (i + 1) % 32 == 0 or i + 1 == num_calib:
                elapsed = time.time() - t_cal
                rate = (i + 1) / max(elapsed, 1e-6)
                log(f"  stats {i+1}/{num_calib} ({rate:.2f} seq/s)")
    for h in hooks:
        h.remove()
    hooks.clear()

    # Step 3: Per-layer SmoothQuant/AWQ-Lite grid search + exact in-place weight absorption.
    log("Running per-layer SmoothQuant/AWQ-Lite grid search & applying exact channel scaling...")
    t_awq = time.time()
    awq_summary: Dict[str, List[float]] = {"qkv": [], "gu": [], "dn": [], "lm_head": []}
    awq_ratios: Dict[str, List[float]] = {"qkv": [], "gu": [], "dn": [], "lm_head": []}

    with torch.no_grad():
        for li in range(num_layers):
            layer = lm.layers[li]
            sa = layer.self_attn
            mlp = layer.mlp

            # 3a. input_layernorm -> self_attn.{q,k,v,gate}_proj (W4A16)
            qkv_mods = [sa.q_proj, sa.k_proj, sa.v_proj, sa.gate_proj]
            x_qkv = torch.cat(x_samples.pop(f"L{li}.qkv"), dim=0)
            s_qkv, a_qkv, r_qkv = find_best_smooth_scale(
                [m.weight.data for m in qkv_mods],
                act_max[f"L{li}.qkv"],
                x_qkv,
                quant_act=False,
            )
            if a_qkv != 0.0:
                # MuseGlimmerTextCenteredRMSNorm applies (1.0 + weight), NOT weight!
                layer.input_layernorm.weight.data.copy_(
                    (((1.0 + layer.input_layernorm.weight.data.float()) / s_qkv) - 1.0).to(
                        layer.input_layernorm.weight.dtype
                    )
                )
                for m in qkv_mods:
                    m.weight.data.copy_((m.weight.data.float() * s_qkv).to(torch.bfloat16))
            awq_summary["qkv"].append(a_qkv)
            awq_ratios["qkv"].append(r_qkv)
            del x_qkv, s_qkv

            # 3b. pre_feedforward_layernorm -> mlp.{gate_proj, up_proj} (NVFP4 W4A4)
            gu_mods = [mlp.gate_proj, mlp.up_proj]
            x_gu = torch.cat(x_samples.pop(f"L{li}.gu"), dim=0)
            s_gu, a_gu, r_gu = find_best_smooth_scale(
                [m.weight.data for m in gu_mods],
                act_max[f"L{li}.gu"],
                x_gu,
                quant_act=True,
            )
            if a_gu != 0.0:
                # MuseGlimmerTextCenteredRMSNorm applies (1.0 + weight), NOT weight!
                layer.pre_feedforward_layernorm.weight.data.copy_(
                    (((1.0 + layer.pre_feedforward_layernorm.weight.data.float()) / s_gu) - 1.0).to(
                        layer.pre_feedforward_layernorm.weight.dtype
                    )
                )
                for m in gu_mods:
                    m.weight.data.copy_((m.weight.data.float() * s_gu).to(torch.bfloat16))
            awq_summary["gu"].append(a_gu)
            awq_ratios["gu"].append(r_gu)
            del x_gu, s_gu

            # 3c. mlp.up_proj -> mlp.down_proj (NVFP4 W4A4; clamp [0.25, 4.0] to protect tied gate/up weight_scale_2)
            x_dn = torch.cat(x_samples.pop(f"L{li}.dn"), dim=0)
            s_dn, a_dn, r_dn = find_best_smooth_scale(
                [mlp.down_proj.weight.data],
                act_max[f"L{li}.dn"],
                x_dn,
                quant_act=True,
                clamp_min=0.25,
                clamp_max=4.0,
            )
            if a_dn != 0.0:
                mlp.up_proj.weight.data.copy_((mlp.up_proj.weight.data.float() / s_dn.unsqueeze(1)).to(torch.bfloat16))
                mlp.down_proj.weight.data.copy_((mlp.down_proj.weight.data.float() * s_dn.unsqueeze(0)).to(torch.bfloat16))
            awq_summary["dn"].append(a_dn)
            awq_ratios["dn"].append(r_dn)
            del x_dn, s_dn

            if (li + 1) % 8 == 0 or li + 1 == num_layers:
                log(
                    f"  AWQ {li+1}/{num_layers}: "
                    f"avg_ratio qkv={sum(awq_ratios['qkv'])/len(awq_ratios['qkv']):.3f}, "
                    f"gu={sum(awq_ratios['gu'])/len(awq_ratios['gu']):.3f}, "
                    f"dn={sum(awq_ratios['dn'])/len(awq_ratios['dn']):.3f}"
                )

        # 3d. output_norm -> lm_head (W4A16)
        x_lmh = torch.cat(x_samples.pop("lm_head"), dim=0)
        s_lmh, a_lmh, r_lmh = find_best_smooth_scale(
            [model.lm_head.weight.data],
            act_max["lm_head"],
            x_lmh,
            quant_act=False,
            max_out_rows_per_w=4096,
        )
        if a_lmh != 0.0:
            lm.norm.weight.data.copy_((lm.norm.weight.data.float() / s_lmh).to(lm.norm.weight.dtype))
            model.lm_head.weight.data.copy_((model.lm_head.weight.data.float() * s_lmh).to(torch.bfloat16))
        awq_summary["lm_head"].append(a_lmh)
        awq_ratios["lm_head"].append(r_lmh)
        del x_lmh, s_lmh

    act_max.clear()
    x_samples.clear()
    gc.collect()
    log(f"AWQ-Lite complete in {time.time() - t_awq:.1f}s (lm_head alpha={a_lmh}, ratio={r_lmh:.3f}).")

    # Sanity check: verify AWQ absorption is algebraically lossless BEFORE re-calibration!
    with torch.inference_mode():
        chk_ids = eval_tokens[0:1].to("cuda:0")
        chk_logits = model(input_ids=chk_ids, use_cache=False).logits
        chk_nll = F.cross_entropy(
            chk_logits[:, :-1, :].float().reshape(-1, chk_logits.shape[-1]),
            chk_ids[:, 1:].reshape(-1),
            reduction="mean",
        )
        chk_ppl = math.exp(float(chk_nll.item()))
        log(f"Post-AWQ BF16 invariance check (window 0): PPL={chk_ppl:.5f}")
        if not math.isfinite(chk_ppl) or chk_ppl > bf16_eval["wikitext2_ppl"] * 3.0:
            raise RuntimeError(f"Post-AWQ BF16 invariance check FAILED: window-0 PPL={chk_ppl:.5f} vs baseline={bf16_eval['wikitext2_ppl']:.5f}")

    # Step 4: Re-calibrate MLP activation input_scale on the SMOOTHED BF16 model!
    log(f"Re-calibrating MLP input_scale on smoothed model ({num_calib} x {seq_len})...")
    act_amax: Dict[str, torch.Tensor] = {}

    def make_amax_hook(key: str):
        act_amax[key] = torch.zeros((), dtype=torch.float32, device="cuda:0")

        def hook(_mod, args):
            if args and args[0] is not None:
                am = args[0].detach().abs().amax().to(torch.float32)
                torch.maximum(act_amax[key], am, out=act_amax[key])

        return hook

    for li in range(num_layers):
        mlp = lm.layers[li].mlp
        for pn in ("gate_proj", "up_proj", "down_proj"):
            hooks.append(getattr(mlp, pn).register_forward_pre_hook(make_amax_hook(f"L{li}.{pn}")))

    t_rc = time.time()
    with torch.inference_mode():
        for i in range(num_calib):
            model(input_ids=calib_tokens[i : i + 1].to("cuda:0", non_blocking=True), use_cache=False)
            if (i + 1) % 32 == 0 or i + 1 == num_calib:
                log(f"  re-calib {i+1}/{num_calib} ({(i+1)/max(time.time()-t_rc,1e-6):.2f} seq/s)")
    for h in hooks:
        h.remove()
    hooks.clear()

    input_scales: Dict[str, float] = {}
    max_dn_am = (0.0, -1)
    for li in range(num_layers):
        g_am = float(act_amax[f"L{li}.gate_proj"].item())
        u_am = float(act_amax[f"L{li}.up_proj"].item())
        d_am = float(act_amax[f"L{li}.down_proj"].item())
        gu_s = compute_global_scale_2(max(g_am, u_am))
        d_s = compute_global_scale_2(d_am)
        if not (math.isfinite(gu_s) and gu_s > 0.0 and math.isfinite(d_s) and d_s > 0.0):
            raise RuntimeError(f"Invalid input_scale at layer {li}: gu={gu_s}, d={d_s}")
        input_scales[f"L{li}.gate_proj"] = gu_s
        input_scales[f"L{li}.up_proj"] = gu_s
        input_scales[f"L{li}.down_proj"] = d_s
        if d_am > max_dn_am[0]:
            max_dn_am = (d_am, li)
    log(f"Post-AWQ max down_proj amax = {max_dn_am[0]:.2f} @ L{max_dn_am[1]}")

    # Step 4b (optional, default ON): Validation-Guarded 1-Epoch Block-Wise QAD + LH 4/6 + GPTQ-16!
    prequant_layers: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    qad_min_cos = 1.0
    qad_min_cos_name = ""
    qad_elapsed_s = 0.0
    n_qad_accepted = 0
    n_qad_reverted = 0
    if qad_steps > 0:
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        t_qad = time.time()
        n_val = min(8, max(2, num_calib // 16))
        n_train = min(qad_wins, num_calib - n_val)
        n_steps_eff = min(qad_steps, n_train)  # Strictly 1 epoch -> zero multi-epoch memorization!
        log(
            f"=== Step 4b: Validation-Guarded 1-Epoch QAD ({n_steps_eff} steps, {n_train} train / {n_val} val, "
            f"lr=1e-5->1e-6, LH 4/6 + GPTQ-16 snap) ==="
        )
        lut_d = fp4_lut(torch.device("cuda:0"))
        pos_ids = torch.arange(seq_len, device="cuda:0").unsqueeze(0)

        with torch.no_grad():
            x_bf16_tr = [lm.embed_tokens(calib_tokens[i : i + 1].to("cuda:0")).cpu() for i in range(n_train)]
            x_bf16_va = [lm.embed_tokens(calib_tokens[n_train + i : n_train + i + 1].to("cuda:0")).cpu() for i in range(n_val)]
            x_q_tr = [t.clone() for t in x_bf16_tr]
            x_q_va = [t.clone() for t in x_bf16_va]
            dummy_bf16 = x_bf16_tr[0].to("cuda:0")
            rot_pe = lm.rotary_emb(dummy_bf16, pos_ids)
            mask_kw_bf16 = {
                "config": lm.config,
                "inputs_embeds": dummy_bf16,
                "attention_mask": None,
                "cache": None,
                "position_ids": pos_ids,
            }
            causal_masks_bf16 = {
                "full_attention": create_causal_mask(**mask_kw_bf16),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kw_bf16),
            }
            dummy_f32 = dummy_bf16.float()
            rot_pe_f32 = (rot_pe[0].float(), rot_pe[1].float())
            mask_kw_f32 = {
                "config": lm.config,
                "inputs_embeds": dummy_f32,
                "attention_mask": None,
                "cache": None,
                "position_ids": pos_ids,
            }
            causal_masks_f32 = {
                "full_attention": create_causal_mask(**mask_kw_f32),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kw_f32),
            }
            del dummy_bf16, dummy_f32

        # Stream 1 layer at a time to keep VRAM tiny (~7 GB on 80 GB A100).
        model.to("cpu")
        torch.cuda.empty_cache()

        for li in range(num_layers):
            layer = lm.layers[li].to("cuda:0")
            lt = lm.config.layer_types[li]
            has_rope = bool(lm.config.layer_rope_theta[li])
            pe_b = rot_pe if has_rope else None
            pe_f = rot_pe_f32 if has_rope else None
            mask_b = causal_masks_bf16[lt]
            mask_f = causal_masks_f32[lt]

            # Backup exact post-AWQ BF16 layer state on CPU RAM for clean validation-guarded rollback.
            orig_layer_sd = {k: v.detach().cpu().clone() for k, v in layer.state_dict().items()}

            # 1. Exact BF16 target outputs Y_bf16 on train & held-out val windows
            with torch.no_grad():
                x_bf16_tr = [
                    (lambda y: y[0].cpu() if isinstance(y, tuple) else y.cpu())(
                        layer(x_bf16_tr[i].to("cuda:0"), attention_mask=mask_b, position_embeddings=pe_b, position_ids=pos_ids)
                    )
                    for i in range(n_train)
                ]
                x_bf16_va = [
                    (lambda y: y[0].cpu() if isinstance(y, tuple) else y.cpu())(
                        layer(x_bf16_va[i].to("cuda:0"), attention_mask=mask_b, position_embeddings=pe_b, position_ids=pos_ids)
                    )
                    for i in range(n_val)
                ]

            lin_items = [
                ("self_attn.q_proj", layer.self_attn.q_proj),
                ("self_attn.k_proj", layer.self_attn.k_proj),
                ("self_attn.v_proj", layer.self_attn.v_proj),
                ("self_attn.gate_proj", layer.self_attn.gate_proj),
                ("self_attn.o_proj", layer.self_attn.o_proj),
                ("mlp.gate_proj", layer.mlp.gate_proj),
                ("mlp.up_proj", layer.mlp.up_proj),
                ("mlp.down_proj", layer.mlp.down_proj),
            ]
            lin_dict = dict(lin_items)
            pfx = f"model.language_model.layers.{li}"
            act_s_map = {
                "mlp.gate_proj": torch.tensor(input_scales[f"L{li}.gate_proj"], dtype=torch.float32, device="cuda:0"),
                "mlp.up_proj": torch.tensor(input_scales[f"L{li}.up_proj"], dtype=torch.float32, device="cuda:0"),
                "mlp.down_proj": torch.tensor(input_scales[f"L{li}.down_proj"], dtype=torch.float32, device="cuda:0"),
            }

            # 2. Collect per-linear 16x16 Local-Hessian H_b on X_q_train inputs
            layer_H: Dict[str, torch.Tensor] = {}
            layer_Hc: Dict[str, int] = {}
            h_hooks = []

            def mk_h_hook(sn: str, kd: int):
                layer_H[sn] = torch.zeros((kd // GROUP_SIZE, GROUP_SIZE, GROUP_SIZE), dtype=torch.float32, device="cuda:0")
                layer_Hc[sn] = 0

                def hk(_m, args):
                    if not args or args[0] is None:
                        return
                    xb = args[0].detach().reshape(-1, kd).view(-1, kd // GROUP_SIZE, GROUP_SIZE).float()
                    step = max(1, xb.shape[0] // 256)
                    xs = xb[::step]
                    layer_H[sn] += torch.einsum("tgi,tgj->gij", xs, xs)
                    layer_Hc[sn] += xs.shape[0]

                return hk

            for sn, mod in lin_items:
                h_hooks.append(mod.register_forward_pre_hook(mk_h_hook(sn, mod.in_features)))
            with torch.no_grad():
                for i in range(n_train):
                    layer(x_q_tr[i].to("cuda:0"), attention_mask=mask_b, position_embeddings=pe_b, position_ids=pos_ids)
            for hk in h_hooks:
                hk.remove()
            for sn in layer_H:
                layer_H[sn] /= max(layer_Hc[sn], 1)

            def snap_layer_lh_gptq():
                p_qkvg = compute_global_scale_2(
                    max(float(getattr(layer.self_attn, pn).weight.data.abs().amax().item()) for pn in ("q_proj", "k_proj", "v_proj", "gate_proj"))
                )
                p_o = compute_global_scale_2(layer.self_attn.o_proj.weight.data.abs().amax())
                p_gu = compute_global_scale_2(
                    max(float(getattr(layer.mlp, pn).weight.data.abs().amax().item()) for pn in ("gate_proj", "up_proj"))
                )
                p_dn = compute_global_scale_2(layer.mlp.down_proj.weight.data.abs().amax())
                s2_tab = {
                    "self_attn.q_proj": p_qkvg, "self_attn.k_proj": p_qkvg,
                    "self_attn.v_proj": p_qkvg, "self_attn.gate_proj": p_qkvg,
                    "self_attn.o_proj": p_o,
                    "mlp.gate_proj": p_gu, "mlp.up_proj": p_gu,
                    "mlp.down_proj": p_dn,
                }
                pq = {}
                mc = 1.0
                mc_name = ""
                for sn, mod in lin_items:
                    hf_name = f"{pfx}.{sn}"
                    packed, w_scale, s2 = quantize_nvfp4_tensor(
                        mod.weight.data,
                        shared_scale_2=s2_tab[sn],
                        mse_search=True,
                        H_blocks=layer_H[sn],
                        use_gptq16=True,
                    )
                    dq = dequantize_nvfp4_tensor(packed, w_scale, s2, out_dtype=torch.bfloat16)
                    if not torch.isfinite(dq).all():
                        raise RuntimeError(f"Non-finite weights for {hf_name}")
                    cs = cosine_sim(mod.weight.data, dq)
                    if cs < mc:
                        mc = cs
                        mc_name = hf_name
                    mod.weight.data.copy_(dq)
                    pq[hf_name] = (packed.cpu(), w_scale.cpu(), s2.cpu())
                    del packed, w_scale, s2, dq
                return pq, s2_tab, mc, mc_name

            def eval_val_mse() -> float:
                fq_h = [
                    lin_dict[sn].register_forward_pre_hook(
                        lambda _m, a, s=sat: (fake_quant_nvfp4_act(a[0], s),) + a[1:]
                    )
                    for sn, sat in act_s_map.items()
                ]
                tot = 0.0
                with torch.no_grad():
                    for i in range(n_val):
                        y = layer(x_q_va[i].to("cuda:0"), attention_mask=mask_b, position_embeddings=pe_b, position_ids=pos_ids)
                        if isinstance(y, tuple):
                            y = y[0]
                        tot += float((y.float() - x_bf16_va[i].to("cuda:0").float()).square().mean().item())
                for hk in fq_h:
                    hk.remove()
                return tot / n_val

            # 3. Baseline exact LH 4/6 + GPTQ-16 snap & held-out val MSE
            base_prequant, base_s2_map, base_mc, base_mc_name = snap_layer_lh_gptq()
            base_val_mse = eval_val_mse()

            # 4. Restore post-AWQ BF16 weights & run 1-epoch gentle QAD (lr 1e-5 -> 1e-6 cosine)
            layer.load_state_dict({k: v.to("cuda:0") for k, v in orig_layer_sd.items()}, strict=True)
            layer.float()
            trainable = [p for p in layer.parameters()]
            for p in trainable:
                p.requires_grad_(True)
            opt = torch.optim.AdamW(trainable, lr=1e-5, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps_eff), eta_min=1e-6)

            orig_fwds = {}
            for sn, mod in lin_items:
                orig_fwds[sn] = mod.forward
                sw = base_s2_map[sn]
                sat = act_s_map.get(sn)

                def mk_ste_fwd(m=mod, s_w=sw, s_a=sat):
                    def fwd_fn(x_):
                        if s_a is not None:
                            xa = fake_quant_nvfp4_act(x_.detach(), s_a)
                            x_ = x_ + (xa - x_).detach()
                        w_ = m.weight
                        wb = w_.view(w_.shape[0], -1, GROUP_SIZE).float()
                        bm = wb.detach().abs().amax(dim=-1)
                        sc = (bm / (FP4_MAX * s_w)).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn).float()
                        eff = (sc * s_w).unsqueeze(-1)
                        ws = torch.where(eff > 0.0, wb / eff.clamp(min=1e-30), torch.zeros_like(wb))
                        wq = (q_fp4_val_ste(ws, lut_d) * eff).view(w_.shape).to(x_.dtype)
                        return F.linear(x_, wq, m.bias)

                    return fwd_fn

                mod.forward = mk_ste_fwd()

            try:
                with torch.enable_grad():
                    for step in range(n_steps_eff):
                        opt.zero_grad(set_to_none=True)
                        xq = x_q_tr[step].to("cuda:0").float()
                        yb = x_bf16_tr[step].to("cuda:0").float()
                        yp = layer(xq, attention_mask=mask_f, position_embeddings=pe_f, position_ids=pos_ids)
                        if isinstance(yp, tuple):
                            yp = yp[0]
                        loss = (yp.float() - yb).square().mean()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        opt.step()
                        sched.step()
            finally:
                for sn, mod in lin_items:
                    mod.forward = orig_fwds[sn]

            for p in trainable:
                p.requires_grad_(False)
                p.grad = None
            del opt, sched, trainable
            layer.bfloat16()

            # 5. Snap QAD weights & evaluate on held-out val windows
            qad_prequant, _, qad_mc, qad_mc_name = snap_layer_lh_gptq()
            qad_val_mse = eval_val_mse()

            # 6. STRICT VALIDATION GUARD: keep QAD ONLY if held-out val MSE strictly improved!
            if math.isfinite(qad_val_mse) and qad_val_mse < base_val_mse:
                n_qad_accepted += 1
                chosen_pq = qad_prequant
                win_mc, win_mc_name = qad_mc, qad_mc_name
                tag = "ACCEPT"
                del base_prequant
            else:
                n_qad_reverted += 1
                chosen_pq = base_prequant
                win_mc, win_mc_name = base_mc, base_mc_name
                tag = "REVERT"
                # Restore original norms/buffers & copy exact base_dq into linears
                layer.load_state_dict({k: v.to("cuda:0") for k, v in orig_layer_sd.items()}, strict=True)
                for sn, mod in lin_items:
                    pk, ws, s2 = base_prequant[f"{pfx}.{sn}"]
                    dq = dequantize_nvfp4_tensor(pk.to("cuda:0"), ws.to("cuda:0"), s2.to("cuda:0"), out_dtype=torch.bfloat16)
                    mod.weight.data.copy_(dq)
                del qad_prequant

            prequant_layers.update(chosen_pq)
            if win_mc < qad_min_cos:
                qad_min_cos = win_mc
                qad_min_cos_name = win_mc_name
            del orig_layer_sd

            # 7. Propagate X_q_train & X_q_val through the winning snapped layer
            fq_h = [
                lin_dict[sn].register_forward_pre_hook(
                    lambda _m, a, s=sat: (fake_quant_nvfp4_act(a[0], s),) + a[1:]
                )
                for sn, sat in act_s_map.items()
            ]
            with torch.no_grad():
                x_q_tr = [
                    (lambda y: y[0].cpu() if isinstance(y, tuple) else y.cpu())(
                        layer(x_q_tr[i].to("cuda:0"), attention_mask=mask_b, position_embeddings=pe_b, position_ids=pos_ids)
                    )
                    for i in range(n_train)
                ]
                x_q_va = [
                    (lambda y: y[0].cpu() if isinstance(y, tuple) else y.cpu())(
                        layer(x_q_va[i].to("cuda:0"), attention_mask=mask_b, position_embeddings=pe_b, position_ids=pos_ids)
                    )
                    for i in range(n_val)
                ]
            for hk in fq_h:
                hk.remove()

            layer.to("cpu")
            del layer_H, layer_Hc
            if li in (0, 1) or (li + 1) % 4 == 0 or li + 1 == num_layers:
                log(
                    f"  L{li:02d} [{tag}] val_mse base={base_val_mse:.6f} qad={qad_val_mse:.6f} "
                    f"(acc={n_qad_accepted} rev={n_qad_reverted} min_cos={qad_min_cos:.5f} elapsed={time.time()-t_qad:.1f}s)"
                )

        del x_bf16_tr, x_bf16_va, x_q_tr, x_q_va, rot_pe, rot_pe_f32, causal_masks_bf16, causal_masks_f32
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None
        gc.collect()
        torch.cuda.empty_cache()
        model.to("cuda:0")
        qad_elapsed_s = time.time() - t_qad
        log(f"Validation-guarded QAD finished in {qad_elapsed_s:.1f}s (accepted={n_qad_accepted}/{num_layers}, reverted={n_qad_reverted}/{num_layers}). Recalibrating post-QAD MLP input_scale...")

        # 7. CRITICAL: Recalibrate MLP input_scale on the QAD-snapped model!
        n_recal = min(num_calib, 64)
        act_amax_q: Dict[str, torch.Tensor] = {}

        def make_amax_hook_q(key: str):
            act_amax_q[key] = torch.zeros((), dtype=torch.float32, device="cuda:0")

            def hook(_mod, args):
                if args and args[0] is not None:
                    am = args[0].detach().abs().amax().to(torch.float32)
                    torch.maximum(act_amax_q[key], am, out=act_amax_q[key])

            return hook

        for li in range(num_layers):
            mlp = lm.layers[li].mlp
            for pn in ("gate_proj", "up_proj", "down_proj"):
                hooks.append(getattr(mlp, pn).register_forward_pre_hook(make_amax_hook_q(f"L{li}.{pn}")))
        with torch.inference_mode():
            for i in range(n_recal):
                model(input_ids=calib_tokens[i : i + 1].to("cuda:0", non_blocking=True), use_cache=False)
                if (i + 1) % 32 == 0 or i + 1 == n_recal:
                    log(f"  post-QAD re-calib {i+1}/{n_recal}")
        for h in hooks:
            h.remove()
        hooks.clear()
        for li in range(num_layers):
            g_am = float(act_amax_q[f"L{li}.gate_proj"].item())
            u_am = float(act_amax_q[f"L{li}.up_proj"].item())
            d_am = float(act_amax_q[f"L{li}.down_proj"].item())
            gu_s = compute_global_scale_2(max(g_am, u_am))
            d_s = compute_global_scale_2(d_am)
            input_scales[f"L{li}.gate_proj"] = gu_s
            input_scales[f"L{li}.up_proj"] = gu_s
            input_scales[f"L{li}.down_proj"] = d_s
        del act_amax_q

    # Step 5: Quantize remaining weights (or write prequantized QAD tensors) -> streaming safetensors shards,
    #         and overwrite GPU parameter data IN-PLACE with dequantized BF16 for eval.
    log("Writing ModelOpt NVFP4 safetensors shards...")
    t_q = time.time()
    writer = ShardWriter(out_dir, max_shard_bytes=4_200_000_000)
    quantized_layers: Dict[str, Dict] = {}
    min_cos = qad_min_cos if qad_steps > 0 else 1.0
    min_cos_name = qad_min_cos_name if qad_steps > 0 else ""

    def quant_and_replace_param(
        hf_module_name: str,
        param: torch.nn.Parameter,
        quant_algo: str,
        shared_scale_2: float,
        inp_scale: Optional[float] = None,
    ) -> None:
        nonlocal min_cos, min_cos_name
        if hf_module_name in prequant_layers:
            packed, w_scale, s2 = prequant_layers.pop(hf_module_name)
            writer.add(f"{hf_module_name}.weight", packed)
            writer.add(f"{hf_module_name}.weight_scale", w_scale)
            writer.add(f"{hf_module_name}.weight_scale_2", s2)
            if inp_scale is not None:
                writer.add(
                    f"{hf_module_name}.input_scale",
                    torch.tensor(inp_scale, dtype=torch.float32),
                )
            quantized_layers[hf_module_name] = {"quant_algo": quant_algo, "group_size": GROUP_SIZE}
            del packed, w_scale, s2
            return
        packed, w_scale, s2 = quantize_nvfp4_tensor(
            param.data, shared_scale_2=shared_scale_2, mse_search=True
        )
        if not torch.isfinite(s2) or float(s2.item()) <= 0.0:
            raise RuntimeError(f"Invalid weight_scale_2 for {hf_module_name}: {s2}")
        dq = dequantize_nvfp4_tensor(packed, w_scale, s2, out_dtype=torch.bfloat16)
        if not torch.isfinite(dq).all():
            raise RuntimeError(f"Non-finite dequantized weights for {hf_module_name}")
        cs = cosine_sim(param.data, dq)
        if cs < min_cos:
            min_cos = cs
            min_cos_name = hf_module_name
        writer.add(f"{hf_module_name}.weight", packed)
        writer.add(f"{hf_module_name}.weight_scale", w_scale)
        writer.add(f"{hf_module_name}.weight_scale_2", s2)
        if inp_scale is not None:
            writer.add(
                f"{hf_module_name}.input_scale",
                torch.tensor(inp_scale, dtype=torch.float32),
            )
        param.data.copy_(dq)
        quantized_layers[hf_module_name] = {"quant_algo": quant_algo, "group_size": GROUP_SIZE}
        del packed, w_scale, s2, dq

    # embed_tokens & lm_head (W4A16_NVFP4)
    emb_param = lm.embed_tokens.weight
    emb_s2 = compute_global_scale_2(emb_param.data.abs().amax())
    quant_and_replace_param("model.language_model.embed_tokens", emb_param, "W4A16_NVFP4", emb_s2)

    lmh_param = model.lm_head.weight
    lmh_s2 = compute_global_scale_2(lmh_param.data.abs().amax())
    quant_and_replace_param("lm_head", lmh_param, "W4A16_NVFP4", lmh_s2)

    for li in range(num_layers):
        layer = lm.layers[li]
        pfx = f"model.language_model.layers.{li}"

        qkvg = [
            ("q_proj", layer.self_attn.q_proj.weight),
            ("k_proj", layer.self_attn.k_proj.weight),
            ("v_proj", layer.self_attn.v_proj.weight),
            ("gate_proj", layer.self_attn.gate_proj.weight),
        ]
        qkvg_s2 = compute_global_scale_2(max(float(p.data.abs().amax().item()) for _, p in qkvg))
        for pn, p in qkvg:
            quant_and_replace_param(f"{pfx}.self_attn.{pn}", p, "W4A16_NVFP4", qkvg_s2)

        o_p = layer.self_attn.o_proj.weight
        o_s2 = compute_global_scale_2(o_p.data.abs().amax())
        quant_and_replace_param(f"{pfx}.self_attn.o_proj", o_p, "W4A16_NVFP4", o_s2)

        gu = [
            ("gate_proj", layer.mlp.gate_proj.weight),
            ("up_proj", layer.mlp.up_proj.weight),
        ]
        gu_s2 = compute_global_scale_2(max(float(p.data.abs().amax().item()) for _, p in gu))
        gu_is = input_scales[f"L{li}.gate_proj"]
        for pn, p in gu:
            quant_and_replace_param(f"{pfx}.mlp.{pn}", p, "NVFP4", gu_s2, inp_scale=gu_is)

        d_p = layer.mlp.down_proj.weight
        d_s2 = compute_global_scale_2(d_p.data.abs().amax())
        d_is = input_scales[f"L{li}.down_proj"]
        quant_and_replace_param(f"{pfx}.mlp.down_proj", d_p, "NVFP4", d_s2, inp_scale=d_is)

        for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            nm_mod = getattr(layer, nm)
            writer.add(f"{pfx}.{nm}.weight", nm_mod.weight.data)

        if (li + 1) % 8 == 0 or li + 1 == num_layers:
            log(f"  Quantized layer {li+1}/{num_layers} (min_cos={min_cos:.5f} @ {min_cos_name})")

    writer.add("model.language_model.norm.weight", lm.norm.weight.data)

    vision_count = 0
    for name, param in model.named_parameters():
        if "vision" in name:
            writer.add(name, param.data)
            vision_count += 1
    for name, buf in model.named_buffers():
        if "vision" in name:
            writer.add(name, buf.data)
            vision_count += 1
    log(f"  Added {vision_count} untouched BF16 vision tensors.")

    n_shards, total_bytes = writer.finalize()
    log(f"Target quantization & shard write complete in {time.time() - t_q:.1f}s: {n_shards} shards, {total_bytes / 1e9:.2f} GB")

    # Step 6a: Evaluate W4A16 (RTX 30xx / 40xx quality: weights only, no activation fake-quant).
    log("Evaluating W4A16 (RTX 30xx/40xx mode: all weights NVFP4, BF16 activations)...")
    w4a16_eval = evaluate_model(
        model,
        tokenizer,
        eval_tokens,
        ref_logprobs=ref_logprobs,
        run_generations=False,
        device="cuda:0",
        label="W4A16",
    )
    bf16_ppl = bf16_eval["wikitext2_ppl"]
    w4a16_delta_pct = (w4a16_eval["wikitext2_ppl"] - bf16_ppl) / max(bf16_ppl, 1e-9) * 100.0
    log(
        f"W4A16 SUMMARY: PPL={w4a16_eval['wikitext2_ppl']:.5f} ({w4a16_delta_pct:+.2f}%), "
        f"KL={w4a16_eval.get('mean_kl_vs_bf16')}, top1={w4a16_eval.get('top1_agreement_vs_bf16')}"
    )

    # Step 6b: Attach MLP activation fake-quant hooks & evaluate W4A4 (RTX 50xx mode).
    log("Evaluating W4A4 (RTX 50xx mode: W4A4 MLP + W4A16 Attn/Embed/Head)...")
    fq_hooks = []

    def make_fq_hook(inp_s_val: float):
        inp_s_t = torch.tensor(inp_s_val, dtype=torch.float32, device="cuda:0")

        def hook(_mod, args):
            if not args or args[0] is None:
                return args
            return (fake_quant_nvfp4_act(args[0], inp_s_t),) + args[1:]

        return hook

    for li in range(num_layers):
        mlp = lm.layers[li].mlp
        for pn in ("gate_proj", "up_proj", "down_proj"):
            fq_hooks.append(getattr(mlp, pn).register_forward_pre_hook(make_fq_hook(input_scales[f"L{li}.{pn}"])))

    nvfp4_eval = evaluate_model(
        model,
        tokenizer,
        eval_tokens,
        ref_logprobs=ref_logprobs,
        run_generations=True,
        device="cuda:0",
        label="W4A4",
    )
    for h in fq_hooks:
        h.remove()
    fq_hooks.clear()
    del ref_logprobs, model
    gc.collect()
    torch.cuda.empty_cache()

    nvfp4_ppl = nvfp4_eval["wikitext2_ppl"]
    ppl_delta_pct = (nvfp4_ppl - bf16_ppl) / max(bf16_ppl, 1e-9) * 100.0
    log(
        f"W4A4  SUMMARY: BF16 PPL={bf16_ppl:.5f} -> W4A4 PPL={nvfp4_ppl:.5f} ({ppl_delta_pct:+.2f}%), "
        f"KL={nvfp4_eval.get('mean_kl_vs_bf16')}, top1={nvfp4_eval.get('top1_agreement_vs_bf16')}"
    )

    # Step 7: Write config.json, copy tokenizer/processor files, README.md, and report BEFORE quality gate
    # so artifacts and metrics are always preserved on disk even if W4A4 misses the gate!
    src_cfg_path = hf_hub_download(TARGET_SRC_REPO, "config.json")
    cfg = json.loads(Path(src_cfg_path).read_text())
    cfg["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": None,
        "exclude_modules": TARGET_EXCLUDE_MODULES,
        "quantized_layers": quantized_layers,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    for fn in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "processor_config.json", "chat_template.jinja"):
        try:
            p = hf_hub_download(TARGET_SRC_REPO, fn)
            shutil.copy2(p, out_dir / fn)
        except Exception:
            pass

    method_label = (
        f"AWQ-Lite + 16x16 Local-Hessian 4/6 + Block-Wise QAD ({qad_steps} steps/layer)"
        if qad_steps > 0
        else "AWQ-Lite + per-block MSE NVFP4"
    )
    readme = build_target_readme(
        out_repo=out_repo,
        bf16_eval=bf16_eval,
        w4a16_eval=w4a16_eval,
        nvfp4_eval=nvfp4_eval,
        w4a16_delta_pct=w4a16_delta_pct,
        ppl_delta_pct=ppl_delta_pct,
        min_cos=min_cos,
        min_cos_name=min_cos_name,
        num_calib=num_calib,
        seq_len=seq_len,
        n_shards=n_shards,
        total_bytes=total_bytes,
        method_label=method_label,
    )
    (out_dir / "README.md").write_text(readme)

    report = {
        "source_repo": TARGET_SRC_REPO,
        "output_repo": out_repo,
        "method": method_label,
        "qad_steps": qad_steps,
        "qad_wins": qad_wins if qad_steps > 0 else 0,
        "qad_accepted_layers": n_qad_accepted,
        "qad_reverted_layers": n_qad_reverted,
        "qad_seconds": round(qad_elapsed_s, 1),
        "n_shards": n_shards,
        "total_bytes": total_bytes,
        "num_quantized_layers": len(quantized_layers),
        "num_vision_tensors_bf16": vision_count,
        "min_weight_cosine_sim": round(min_cos, 6),
        "min_weight_cosine_layer": min_cos_name,
        "post_awq_max_down_amax": {"value": round(max_dn_am[0], 3), "layer": max_dn_am[1]},
        "awq_avg_mse_ratios": {
            k: round(sum(v) / max(len(v), 1), 4) for k, v in awq_ratios.items()
        },
        "bf16_eval": bf16_eval,
        "w4a16_eval": w4a16_eval,
        "w4a16_delta_pct": round(w4a16_delta_pct, 4),
        "nvfp4_eval": nvfp4_eval,
        "ppl_delta_pct": round(ppl_delta_pct, 4),
        "elapsed_seconds": round(time.time() - t_start, 1),
    }

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps({"target": report, "saved_before_gate": True}, indent=2) + "\n")
        log(f"Saved pre-gate target report to {report_out}")

    if ppl_delta_pct > max_ppl_degrade_pct:
        raise RuntimeError(
            f"QUALITY GATE FAILED: W4A4 WikiText-2 PPL degraded by {ppl_delta_pct:+.2f}% "
            f"(W4A16 was {w4a16_delta_pct:+.2f}%, limit {max_ppl_degrade_pct:.2f}%). Aborting upload!"
        )

    if upload:
        upload_dir_to_hf(out_dir, out_repo)

    return report


def quantize_assistant(
    work_dir: Path,
    out_repo: str,
    upload: bool,
) -> Dict:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file, save_file

    t_start = time.time()
    out_dir = work_dir / "Muse-Glimmer-30B-NVFP4-assistant"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"=== ASSISTANT: {ASSISTANT_SRC_REPO} -> {out_repo} ===")
    src_sf = hf_hub_download(ASSISTANT_SRC_REPO, "model.safetensors")
    src_cfg = hf_hub_download(ASSISTANT_SRC_REPO, "config.json")
    cfg = json.loads(Path(src_cfg).read_text())
    sd = load_file(src_sf, device="cpu")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    log(f"Loaded assistant checkpoint ({len(sd)} tensors), quantizing on {device}...")

    out_sd: Dict[str, torch.Tensor] = {}
    cos_sims: Dict[str, float] = {}
    min_cos = 1.0
    min_cos_name = ""

    def q_tensor(base_name: str, shared_s2: float) -> None:
        nonlocal min_cos, min_cos_name
        w = sd[f"{base_name}.weight"].to(device)
        packed, w_scale, s2 = quantize_nvfp4_tensor(w, shared_scale_2=shared_s2, mse_search=True)
        dq = dequantize_nvfp4_tensor(packed, w_scale, s2, out_dtype=torch.bfloat16)
        if not torch.isfinite(dq).all():
            raise RuntimeError(f"Non-finite dequantized weights in assistant {base_name}")
        cs = cosine_sim(w, dq)
        cos_sims[base_name] = round(cs, 6)
        if cs < min_cos:
            min_cos = cs
            min_cos_name = base_name
        if cs <= 0.99:
            raise RuntimeError(f"Assistant cosine sim too low for {base_name}: {cs:.6f}")
        out_sd[f"{base_name}.weight"] = packed.cpu()
        out_sd[f"{base_name}.weight_scale"] = w_scale.cpu()
        out_sd[f"{base_name}.weight_scale_2"] = s2.cpu()
        del w, packed, w_scale, s2, dq

    fc_s2 = compute_global_scale_2(sd["encoder.fc.weight"].abs().amax())
    q_tensor("encoder.fc", fc_s2)

    num_layers = int(cfg.get("num_hidden_layers", 5))
    for i in range(num_layers):
        p = f"layers.{i}"
        q_s2 = compute_global_scale_2(sd[f"{p}.self_attn.q_proj.weight"].abs().amax())
        q_tensor(f"{p}.self_attn.q_proj", q_s2)

        kv_amax = max(
            float(sd[f"{p}.self_attn.k_proj.weight"].abs().amax().item()),
            float(sd[f"{p}.self_attn.v_proj.weight"].abs().amax().item()),
        )
        kv_s2 = compute_global_scale_2(kv_amax)
        q_tensor(f"{p}.self_attn.k_proj", kv_s2)
        q_tensor(f"{p}.self_attn.v_proj", kv_s2)

        o_s2 = compute_global_scale_2(sd[f"{p}.self_attn.o_proj.weight"].abs().amax())
        q_tensor(f"{p}.self_attn.o_proj", o_s2)

        gu_amax = max(
            float(sd[f"{p}.mlp.gate_proj.weight"].abs().amax().item()),
            float(sd[f"{p}.mlp.up_proj.weight"].abs().amax().item()),
        )
        gu_s2 = compute_global_scale_2(gu_amax)
        q_tensor(f"{p}.mlp.gate_proj", gu_s2)
        q_tensor(f"{p}.mlp.up_proj", gu_s2)

        d_s2 = compute_global_scale_2(sd[f"{p}.mlp.down_proj.weight"].abs().amax())
        q_tensor(f"{p}.mlp.down_proj", d_s2)

    quantized_bases = set(cos_sims.keys())
    norm_keys = []
    for k, v in sd.items():
        base = k[:-7] if k.endswith(".weight") else k
        if base not in quantized_bases:
            out_sd[k] = v.contiguous()
            norm_keys.append(k)

    out_sf = out_dir / "model.safetensors"
    save_file(out_sd, str(out_sf), metadata={"format": "pt"})
    total_bytes = out_sf.stat().st_size
    log(
        f"Assistant saved: {total_bytes / 1e9:.2f} GB, {len(quantized_bases)} NVFP4 layers, "
        f"{len(norm_keys)} BF16 norm tensors, min_cos={min_cos:.6f} @ {min_cos_name}"
    )

    cfg["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "W4A16_NVFP4",
        "group_size": GROUP_SIZE,
        "kv_cache_quant_algo": None,
        "exclude_modules": ["*embed_tokens*", "*lm_head*"],
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    readme = build_assistant_readme(
        out_repo=out_repo,
        min_cos=min_cos,
        min_cos_name=min_cos_name,
        n_layers=len(quantized_bases),
        total_bytes=total_bytes,
    )
    (out_dir / "README.md").write_text(readme)

    report = {
        "source_repo": ASSISTANT_SRC_REPO,
        "output_repo": out_repo,
        "total_bytes": total_bytes,
        "num_quantized_layers": len(quantized_bases),
        "bf16_norm_tensors": norm_keys,
        "min_weight_cosine_sim": round(min_cos, 6),
        "min_weight_cosine_layer": min_cos_name,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }

    if upload:
        upload_dir_to_hf(out_dir, out_repo)

    return report


def build_target_readme(
    out_repo: str,
    bf16_eval: Dict,
    w4a16_eval: Dict,
    nvfp4_eval: Dict,
    w4a16_delta_pct: float,
    ppl_delta_pct: float,
    min_cos: float,
    min_cos_name: str,
    num_calib: int,
    seq_len: int,
    n_shards: int,
    total_bytes: int,
    method_label: str = "AWQ-Lite + 16x16 Local-Hessian 4/6 + Block-Wise QAD",
) -> str:
    return f"""---
license: apache-2.0
base_model: {TARGET_SRC_REPO}
tags:
  - nvfp4
  - modelopt
  - awq
  - qad
  - quantized
  - muse-glimmer
  - smiddy
---

# {out_repo}

NVIDIA ModelOpt-compatible **NVFP4** (`MIXED_PRECISION`) quantization of [`{TARGET_SRC_REPO}`](https://huggingface.co/{TARGET_SRC_REPO}) (Apache-2.0), matching [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)'s quantization layout 1-for-1.

Companion DFlash1 speculative drafter: [`{DEFAULT_ASSISTANT_OUT_REPO}`](https://huggingface.co/{DEFAULT_ASSISTANT_OUT_REPO}).

## Quantization Recipe
- **Method:** {method_label} — zero ModelOpt format change or runtime overhead; 100% drop-in compatible with `smiddy`, `vLLM`, and TensorRT-LLM.
- **Details:** SmoothQuant / AWQ-Lite per-channel scaling (absorbed algebraically into centered RMSNorm weights `1+w` and `mlp.up_proj`) + 1-GPU sequential error-compensated block-wise QAD (`X_q -> Y_bf16`, FP32 master weights) + 16×16 local-Hessian Four Over Six (`FP8 E4M3`) scale search + post-QAD MLP `input_scale` recalibration.
- **Calibration:** {num_calib} × {seq_len}-token sequences (WikiText-103 train + code/chat snippets).
- **`mlp.gate_proj`, `mlp.up_proj`:** `NVFP4` (`group_size=16`, tied `weight_scale_2` & `input_scale`).
- **`mlp.down_proj`:** `NVFP4` (`group_size=16`, `weight_scale_2` & `input_scale`).
- **`self_attn.{{q,k,v,gate}}_proj`:** `W4A16_NVFP4` (`group_size=16`, tied `weight_scale_2`).
- **`self_attn.o_proj`, `embed_tokens`, `lm_head`:** `W4A16_NVFP4` (`group_size=16`).
- **Vision tower / adapter / projection & all RMSNorm weights:** kept untouched in **BF16**.
- **Size:** {total_bytes / 1e9:.2f} GB across {n_shards} safetensors shards (includes BF16 vision weights).

## Verification (Held-Out WikiText-2 Test, {bf16_eval['eval_tokens']:,} tokens)

| Precision Mode | WikiText-2 PPL | Delta vs BF16 | Mean KL vs BF16 ({nvfp4_eval.get('kl_positions', 0)} tok) | Top-1 Agreement |
| :--- | ---: | ---: | ---: | ---: |
| **BF16 (reference)** | {bf16_eval['wikitext2_ppl']:.5f} | — | — | — |
| **W4A16 (RTX 30xx/40xx weights)** | {w4a16_eval['wikitext2_ppl']:.5f} | {w4a16_delta_pct:+.2f}% | {w4a16_eval.get('mean_kl_vs_bf16', 'n/a')} | {w4a16_eval.get('top1_agreement_vs_bf16', 'n/a')} |
| **W4A4 MLP + W4A16 (RTX 50xx)** | {nvfp4_eval['wikitext2_ppl']:.5f} | {ppl_delta_pct:+.2f}% | {nvfp4_eval.get('mean_kl_vs_bf16', 'n/a')} | {nvfp4_eval.get('top1_agreement_vs_bf16', 'n/a')} |

Minimum per-tensor weight cosine similarity: `{min_cos:.6f}` (`{min_cos_name}`).

Produced with `scripts/quantize_glimmer10_nvfp4.py` from [`rje/smiddy`](https://github.com/rje/smiddy).

## License & Attribution
Original model weights © Meta (`{TARGET_SRC_REPO}`), licensed under **Apache-2.0**.
"""


def build_assistant_readme(
    out_repo: str,
    min_cos: float,
    min_cos_name: str,
    n_layers: int,
    total_bytes: int,
) -> str:
    return f"""---
license: apache-2.0
base_model: {ASSISTANT_SRC_REPO}
tags:
  - nvfp4
  - modelopt
  - quantized
  - muse-glimmer
  - speculative-decoding
  - smiddy
---

# {out_repo}

NVIDIA ModelOpt-compatible **W4A16_NVFP4** quantization of [`{ASSISTANT_SRC_REPO}`](https://huggingface.co/{ASSISTANT_SRC_REPO}) (Apache-2.0), the 5-layer DFlash1 speculative drafter for [`{DEFAULT_TARGET_OUT_REPO}`](https://huggingface.co/{DEFAULT_TARGET_OUT_REPO}).

## Quantization Recipe
- **Method:** Block-16 `FP4 E2M1` (round-to-nearest-even) + `FP8 E4M3` block scale + `FP32` tensor scale (`weight_scale_2`).
- **Quantized layers ({n_layers}):** `encoder.fc`, `layers.*.self_attn.{{q,k,v,o}}_proj` (tied `k/v` `weight_scale_2`), `layers.*.mlp.{{gate,up,down}}_proj` (tied `gate/up` `weight_scale_2`).
- **Kept in BF16:** all RMSNorm / QK-Norm weights.
- **Size:** {total_bytes / 1e9:.2f} GB (`model.safetensors`).
- **Min per-tensor weight cosine similarity:** `{min_cos:.6f}` (`{min_cos_name}`).

Produced with `scripts/quantize_glimmer10_nvfp4.py` from [`rje/smiddy`](https://github.com/rje/smiddy).

## License & Attribution
Original model weights © Meta (`{ASSISTANT_SRC_REPO}`), licensed under **Apache-2.0**.
"""


def upload_dir_to_hf(local_dir: Path, repo_id: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    log(f"Creating/verifying HF repo {repo_id}...")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    log(f"Uploading {local_dir} -> https://huggingface.co/{repo_id} ...")
    t0 = time.time()
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload AWQ-Lite + MSE ModelOpt-compatible NVFP4 weights and eval report",
    )
    log(f"Uploaded {repo_id} in {time.time() - t0:.1f}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--target-only", action="store_true")
    ap.add_argument("--assistant-only", action="store_true")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=Path("/root/work"))
    ap.add_argument("--report-out", type=Path, default=Path("/root/quant_report.json"))
    ap.add_argument("--target-repo", default=DEFAULT_TARGET_OUT_REPO)
    ap.add_argument("--assistant-repo", default=DEFAULT_ASSISTANT_OUT_REPO)
    ap.add_argument("--num-calib", type=int, default=128)
    ap.add_argument("--num-eval", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--max-ppl-degrade-pct", type=float, default=2.5)
    ap.add_argument("--qad-steps", type=int, default=24, help="Block-wise QAD steps per layer (0 disables QAD)")
    ap.add_argument("--qad-wins", type=int, default=24, help="Calibration windows used for block-wise QAD")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    args.work_dir.mkdir(parents=True, exist_ok=True)
    report: Dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    do_target = not args.assistant_only
    do_assistant = not args.target_only

    if do_assistant:
        report["assistant"] = quantize_assistant(
            work_dir=args.work_dir,
            out_repo=args.assistant_repo,
            upload=args.upload,
        )
    if do_target:
        report["target"] = quantize_target(
            work_dir=args.work_dir,
            out_repo=args.target_repo,
            num_calib=args.num_calib,
            num_eval=args.num_eval,
            seq_len=args.seq_len,
            max_ppl_degrade_pct=args.max_ppl_degrade_pct,
            upload=args.upload,
            qad_steps=args.qad_steps,
            qad_wins=args.qad_wins,
            report_out=args.report_out,
        )

    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n")
    log(f"Saved report to {args.report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
