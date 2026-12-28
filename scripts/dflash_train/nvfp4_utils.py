"""Exact NVFP4 (E2M1 + UE4M3 block-16 + F32 w_pts) and row-wise INT8 utilities.

Matches native/glimmer-engine/src/engine.cpp:embed_rows_cpu and marlin_sm120.cu:
- E2M1 levels: [0, 0.5, 1, 1.5, 2, 3, 4, 6] with sign in bit 3 (code 0..15).
- Byte packing: even column in low nibble (bits 0..3), odd column in high nibble (bits 4..7).
- Block scale: unsigned FP8 E4M3 (codes 0..126, max finite 448.0), group size 16.
- Per-tensor scale: F32 scalar w_pts (dequant = e2m1 * ue4m3 * w_pts).
- Conv kernel_projection: row-wise symmetric INT8 (scale = amax(|row|)/127 in BF16, q in [-127, 127]).
"""

from __future__ import annotations

import torch

E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

_LUT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_UE4M3_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def build_ue4m3_lut_cpu() -> torch.Tensor:
    """Build exact 256-entry FP8 E4M3 float32 lookup table matching init_ue4m3_lut()."""
    vals = torch.empty(256, dtype=torch.float32)
    for i in range(256):
        sign = (i >> 7) & 1
        exp = (i >> 3) & 0x0F
        man = i & 0x07
        if exp == 0:
            v = float(man) * (2.0 ** -9)
        elif exp == 15 and man == 7:
            v = float("nan")
        else:
            v = (1.0 + man * 0.125) * (2.0 ** (exp - 7))
        vals[i] = -v if sign else v
    return vals


def _get_e2m1_lut(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (str(device), dtype)
    t = _LUT_CACHE.get(key)
    if t is None:
        t = torch.tensor(E2M1_LUT, device=device, dtype=dtype)
        _LUT_CACHE[key] = t
    return t


def _get_ue4m3_lut(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (str(device), dtype)
    t = _UE4M3_CACHE.get(key)
    if t is None:
        t = build_ue4m3_lut_cpu().to(device=device, dtype=dtype)
        _UE4M3_CACHE[key] = t
    return t


@torch.no_grad()
def dequant_nvfp4(
    qdata: torch.Tensor,
    scale_u8: torch.Tensor,
    w_pts: float | torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize packed NVFP4 tensor.

    Args:
        qdata: [N, K//2] uint8 (low nibble=even col, high nibble=odd col).
        scale_u8: [N, K//16] uint8 or float8_e4m3fn (unsigned codes 0..126).
        w_pts: scalar float32 tensor or Python float.
    Returns:
        [N, K] tensor of out_dtype.
    """
    dev = qdata.device
    N, half_k = qdata.shape
    K = half_k * 2
    s_bytes = scale_u8.view(torch.uint8) if scale_u8.dtype != torch.uint8 else scale_u8
    e2m1_lut = _get_e2m1_lut(dev, torch.float32)
    ue4m3_lut = _get_ue4m3_lut(dev, torch.float32)

    if isinstance(w_pts, torch.Tensor):
        w_pts_f = float(w_pts.reshape(-1)[0].item())
    else:
        w_pts_f = float(w_pts)

    # Process in row chunks to keep peak temporary memory small on both GPU and CPU.
    chunk = min(N, 8192) if dev.type == "cuda" else min(N, 4096)
    out = torch.empty((N, K), device=dev, dtype=out_dtype)
    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        qb = qdata[r0:r1]
        lo = (qb & 0x0F).to(torch.long)
        hi = ((qb >> 4) & 0x0F).to(torch.long)
        w = torch.empty((r1 - r0, K), device=dev, dtype=torch.float32)
        w[:, 0::2] = e2m1_lut[lo]
        w[:, 1::2] = e2m1_lut[hi]
        sc = ue4m3_lut[s_bytes[r0:r1].to(torch.long)] * w_pts_f
        w = w.view(r1 - r0, K // 16, 16) * sc.unsqueeze(-1)
        out[r0:r1] = w.view(r1 - r0, K).to(out_dtype)
    return out


def _float_to_ue4m3_u8_and_val(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize nonnegative float32 tensor to unsigned FP8 E4M3 codes (0..126) via native cast."""
    x_clamped = x.clamp(min=0.0, max=448.0)
    fp8 = x_clamped.to(torch.float8_e4m3fn)
    codes = fp8.view(torch.uint8) & 0x7F
    vals = fp8.to(torch.float32)
    return codes, vals


def _quant_e2m1_code_and_val(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Nearest-neighbor round-to-nearest E2M1 code (0..15) and exact float value."""
    sgn = (x < 0).to(torch.uint8) << 3
    ax = x.abs()
    # Midpoints matching marlin_sm120.cu:cvt_f32x2_to_e2m1x2 (ties to even).
    mag = torch.zeros_like(ax, dtype=torch.uint8)
    mag = torch.where(ax > 0.25, torch.full_like(mag, 1), mag)
    mag = torch.where(ax >= 0.75, torch.full_like(mag, 2), mag)
    mag = torch.where(ax > 1.25, torch.full_like(mag, 3), mag)
    mag = torch.where(ax >= 1.75, torch.full_like(mag, 4), mag)
    mag = torch.where(ax > 2.50, torch.full_like(mag, 5), mag)
    mag = torch.where(ax >= 3.50, torch.full_like(mag, 6), mag)
    mag = torch.where(ax > 5.00, torch.full_like(mag, 7), mag)
    code = sgn | mag
    lut = _get_e2m1_lut(x.device, torch.float32)
    val = lut[code.to(torch.long)]
    return code, val


@torch.no_grad()
def quantize_nvfp4(
    w: torch.Tensor,
    w_pts_override: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] tensor to packed NVFP4 (qdata U8, scale F8_E4M3, w_pts F32 [1])."""
    assert w.ndim == 2 and (w.shape[1] % 16) == 0, f"bad shape {tuple(w.shape)}"
    N, K = w.shape
    dev = w.device
    chunk = N if dev.type == "cuda" else min(N, 4096)

    if w_pts_override is not None:
        w_pts_f = float(w_pts_override)
    else:
        gmax = 0.0
        for r0 in range(0, N, chunk):
            r1 = min(N, r0 + chunk)
            cm = float(w[r0:r1].float().abs().amax().item())
            if cm > gmax:
                gmax = cm
        w_pts_f = gmax / (6.0 * 448.0) if gmax > 0.0 else 1.0

    inv_wpts = 1.0 / max(w_pts_f, 1e-30)
    qdata = torch.empty((N, K // 2), device=dev, dtype=torch.uint8)
    scale_u8 = torch.empty((N, K // 16), device=dev, dtype=torch.uint8)

    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        blk = w[r0:r1].float().view(r1 - r0, K // 16, 16)
        bmax = blk.abs().amax(dim=-1)  # [c, K//16]
        s_raw = (bmax / 6.0) * inv_wpts
        s_codes, s_vals = _float_to_ue4m3_u8_and_val(s_raw)
        scale_u8[r0:r1] = s_codes
        denom = (s_vals * w_pts_f).unsqueeze(-1)
        normed = torch.where(denom > 0.0, blk / denom.clamp_min(1e-30), torch.zeros_like(blk))
        c4, _ = _quant_e2m1_code_and_val(normed)
        c4_flat = c4.view(r1 - r0, K)
        qdata[r0:r1] = c4_flat[:, 0::2] | (c4_flat[:, 1::2] << 4)

    return qdata, scale_u8.view(torch.float8_e4m3fn), torch.tensor([w_pts_f], device=dev, dtype=torch.float32)


def nvfp4_fake_quant(w: torch.Tensor, chunk_rows: int = 4096) -> torch.Tensor:
    """Differentiable straight-through NVFP4 fake-quantization for QAT/STE."""
    with torch.no_grad():
        N, K = w.shape
        gmax = torch.zeros((), device=w.device, dtype=torch.float32)
        for r0 in range(0, N, chunk_rows):
            r1 = min(N, r0 + chunk_rows)
            gmax = torch.maximum(gmax, w[r0:r1].float().abs().amax())
        w_pts = (gmax / (6.0 * 448.0)).clamp_min(1e-30)
        w_q = torch.empty_like(w)
        for r0 in range(0, N, chunk_rows):
            r1 = min(N, r0 + chunk_rows)
            blk = w[r0:r1].float().view(r1 - r0, K // 16, 16)
            bmax = blk.abs().amax(dim=-1)
            s_raw = (bmax / 6.0) / w_pts
            _, s_vals = _float_to_ue4m3_u8_and_val(s_raw)
            denom = (s_vals * w_pts).unsqueeze(-1)
            normed = torch.where(denom > 0.0, blk / denom.clamp_min(1e-30), torch.zeros_like(blk))
            _, q_vals = _quant_e2m1_code_and_val(normed)
            w_q[r0:r1] = (q_vals * denom).view(r1 - r0, K).to(w.dtype)
    return w + (w_q - w).detach()


@torch.no_grad()
def dequant_conv_i8(q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return (q.float() * scale.float().unsqueeze(-1)).to(out_dtype)


@torch.no_grad()
def quantize_conv_i8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    wf = w.float()
    amax = wf.abs().amax(dim=-1)
    scale = (amax / 127.0).clamp_min(1e-30)
    q = torch.round(wf / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale.to(torch.bfloat16)
