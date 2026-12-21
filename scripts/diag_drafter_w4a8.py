#!/usr/bin/env python3
"""Diagnostic: pinpoint why `glimmer15-b2-sm86` (`q4_zpf16_a8` drafter) had ~1.05 acc/step.

Loads `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/model.safetensors` and checks:
  1. All 36 quantized matrices (`fc` + 5 layers x 7 projections) comparing:
       - Exact W4A16 reference (`F.linear(x, W_ref)`) from `packed_quant_config.json`
       - Simulated W4A8 (`quantize_per_token_int8` + exact `W_ref`)
       - Real CUDA `q4_zpf16_a8_linear` + `pack_q4_zpf16_linear` (if available)
     under both clean Gaussian `x ~ N(0, 1)` AND realistic multi-scale `fc` input
     (5 concatenated target layers scaled [1, 4, 16, 64, 256]).
  2. Full 5-layer `DFlashDraftModel` forward comparison:
       - all_w4a16 (reference)
       - all_w4a8
       - fc_w4a16_rest_w4a8
       - fc_down_w4a16_rest_w4a8
     on both unit-scale and multi-scale synthetic tapped target hidden states.

Usage:
  python3 scripts/diag_drafter_w4a8.py \
    --assistant-dir /opt/models/Muse-Glimmer-1.5-30B-INT4-assistant \
    --executorch-root /opt/executorch \
    --out /workspace/run/diag_w4a8.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F


def _install_et_ns(et_root: str) -> None:
    pkgs = [
        ("executorch", et_root),
        ("executorch.backends", os.path.join(et_root, "backends")),
        ("executorch.backends.cuda", os.path.join(et_root, "backends", "cuda")),
        ("executorch.backends.cuda.autotune", os.path.join(et_root, "backends", "cuda", "autotune")),
        ("executorch.backends.cuda.utils", os.path.join(et_root, "backends", "cuda", "utils")),
        ("executorch.backends.cuda.triton", os.path.join(et_root, "backends", "cuda", "triton")),
        ("executorch.backends.cuda.triton.kernels", os.path.join(et_root, "backends", "cuda", "triton", "kernels")),
    ]
    for mod_name, path in pkgs:
        if os.path.isdir(path) and mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = [path]
            sys.modules[mod_name] = m


def dequant_fractional_q4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    group_size: int = 256,
) -> torch.Tensor:
    """Exact dequant formula from assistant/packed_quant_config.json."""
    n, half_k = weight_packed.shape
    k = half_k * 2
    q_even = weight_packed & 0x0F
    q_odd = weight_packed >> 4
    q = torch.stack([q_even, q_odd], dim=-1).reshape(n, k).float()
    q = q.view(n, k // group_size, group_size)
    w = (q + weight_offset.float().unsqueeze(-1)) * weight_scale.float().unsqueeze(-1)
    return w.reshape(n, k).to(torch.bfloat16)


def quant_per_token_int8_sim(x: torch.Tensor) -> torch.Tensor:
    """Exact per-token INT8 round-trip from torchao_8da4w_reference.py."""
    xf = x.bfloat16().float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) * (1.0 / 127.0)).clamp_min(2.0**-24)
    scale = scale.half().float()
    q = (xf / scale).round().clamp(-127.0, 127.0)
    return (q * scale).bfloat16()


def err_metrics(ref: torch.Tensor, cand: torch.Tensor) -> dict:
    r = ref.float().reshape(-1)
    c = cand.float().reshape(-1)
    if not torch.isfinite(c).all():
        return {"cosine_sim": None, "rel_l2": None, "max_abs": None, "non_finite": True}
    cos = F.cosine_similarity(r.unsqueeze(0), c.unsqueeze(0)).item()
    diff = r - c
    rel_l2 = (diff.norm() / r.norm().clamp_min(1e-12)).item()
    max_abs = diff.abs().max().item()
    return {
        "cosine_sim": round(cos, 6),
        "rel_l2": round(rel_l2, 6),
        "max_abs": round(max_abs, 6),
        "non_finite": False,
    }


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (weight.shape[0],), weight.float(), eps).to(x.dtype)


def rotate_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x.float()[..., :half]
    x2 = x.float()[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


def load_assistant(assistant_dir: Path, device: str = "cuda"):
    from safetensors import safe_open

    cfg = json.loads((assistant_dir / "config.json").read_text())
    group_size = int(cfg["quantization_config"]["group_size"])
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(assistant_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    bases = sorted(k[: -len(".weight_packed")] for k in tensors if k.endswith(".weight_packed"))
    return cfg, group_size, tensors, bases


def run_5layer_sim(
    cfg: dict,
    weights_bf16: dict[str, torch.Tensor],
    raw: dict[str, torch.Tensor],
    noise_emb: torch.Tensor,
    target_hidden: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Minimal faithful DFlash-2 5-layer forward pass comparing W4A16 vs W4A8 activation quant.

    mode in ('all_w4a16', 'all_w4a8', 'fc_w4a16_rest_w4a8', 'fc_down_w4a16_rest_w4a8').
    """
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    eps = float(cfg["rms_norm_eps"])
    theta = float((cfg.get("rope_parameters") or {}).get("rope_theta", 500000.0))
    conv_k = int(cfg["dflash_config"]["conv_kernel_size"])
    conv_g = int(cfg["dflash_config"]["conv_group_size"])

    def lin(name: str, x: torch.Tensor) -> torch.Tensor:
        use_a8 = mode == "all_w4a8" or (
            mode == "fc_w4a16_rest_w4a8" and name != "fc"
        ) or (
            mode == "fc_down_w4a16_rest_w4a8" and name != "fc" and not name.endswith(".down_proj")
        )
        if use_a8:
            x = quant_per_token_int8_sim(x)
        return F.linear(x, weights_bf16[name])

    def dyn_conv(prefix: str, x: torch.Tensor) -> torch.Tensor:
        # Matches DFlashGroupedConv (simplified causal conv along T for block_size=16)
        base_k = raw[f"{prefix}.base_kernel"].to(x.device, x.dtype)
        kp_w = raw[f"{prefix}.kernel_projection.weight"].to(x.device, x.dtype)
        # x: [B, T, D]
        B, T, D = x.shape
        G = D // conv_g
        w_dyn = F.linear(x, kp_w).view(B, T, G, conv_k)
        w = base_k.view(1, 1, G, conv_k) + w_dyn
        padded = F.pad(x, (0, 0, conv_k - 1, 0))
        out = torch.zeros_like(x)
        for j in range(conv_k):
            seg = padded[:, j : j + T, :].view(B, T, G, conv_g)
            out = out + (seg * w[..., conv_k - 1 - j : conv_k - j]).view(B, T, D)
        return out

    ctx = rms_norm(lin("fc", target_hidden), raw["hidden_norm.weight"].to(noise_emb.device), eps)
    B, T, D = noise_emb.shape
    N_ctx = ctx.shape[1]
    total_len = N_ctx + T
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=noise_emb.device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(total_len, device=noise_emb.device, dtype=torch.float32), inv_freq)
    cos = torch.cos(freqs)[None, None]
    sin = torch.sin(freqs)[None, None]

    x = noise_emb
    for i in range(n_layers):
        p = f"layers.{i}"
        h = rms_norm(x, raw[f"{p}.input_layernorm.weight"].to(x.device), eps)
        q = lin(f"{p}.self_attn.q_proj", h).view(B, T, n_heads, head_dim)
        k_ctx = lin(f"{p}.self_attn.k_proj", ctx).view(B, N_ctx, n_kv_heads, head_dim)
        v_ctx = lin(f"{p}.self_attn.v_proj", ctx).view(B, N_ctx, n_kv_heads, head_dim)
        k_blk = lin(f"{p}.self_attn.k_proj", h).view(B, T, n_kv_heads, head_dim)
        v_blk = lin(f"{p}.self_attn.v_proj", h).view(B, T, n_kv_heads, head_dim)

        q = rms_norm(q, raw[f"{p}.self_attn.q_norm.weight"].to(x.device), eps).transpose(1, 2)
        k = rms_norm(torch.cat([k_ctx, k_blk], dim=1), raw[f"{p}.self_attn.k_norm.weight"].to(x.device), eps).transpose(1, 2)
        v = torch.cat([v_ctx, v_blk], dim=1).transpose(1, 2)

        q = rotate_half(q, cos[:, :, N_ctx : N_ctx + T], sin[:, :, N_ctx : N_ctx + T])
        k = rotate_half(k, cos[:, :, : N_ctx + T], sin[:, :, : N_ctx + T])
        k = k.repeat_interleave(n_heads // n_kv_heads, dim=1)
        v = v.repeat_interleave(n_heads // n_kv_heads, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).reshape(B, T, -1)
        attn_out = lin(f"{p}.self_attn.o_proj", attn)
        if f"{p}.attention_conv.base_kernel" in raw:
            attn_out = dyn_conv(f"{p}.attention_conv", attn_out)
        x = x + attn_out

        h2 = rms_norm(x, raw[f"{p}.post_attention_layernorm.weight"].to(x.device), eps)
        gate = lin(f"{p}.mlp.gate_proj", h2)
        up = lin(f"{p}.mlp.up_proj", h2)
        mlp_out = lin(f"{p}.mlp.down_proj", F.silu(gate) * up)
        if f"{p}.mlp_conv.base_kernel" in raw:
            mlp_out = dyn_conv(f"{p}.mlp_conv", mlp_out)
        x = x + mlp_out
    return rms_norm(x, raw["norm.weight"].to(x.device), eps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assistant-dir", required=True)
    ap.add_argument("--executorch-root", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    pack_fn = None
    cuda_a8_fn = None
    cuda_op_error = None
    if args.executorch_root and device == "cuda":
        _install_et_ns(args.executorch_root)
        try:
            from executorch.backends.cuda.q4_zpf16_a8_linear import q4_zpf16_a8_linear  # type: ignore
            from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (  # type: ignore
                pack_q4_zpf16_linear,
            )

            pack_fn = pack_q4_zpf16_linear
            cuda_a8_fn = q4_zpf16_a8_linear
        except Exception as exc:
            cuda_op_error = repr(exc)
            print(f"[diag] WARN: could not import CUDA q4_zpf16_a8_linear: {cuda_op_error}")

    cfg, group_size, raw, bases = load_assistant(Path(args.assistant_dir), device=device)
    print(f"[diag] loaded {len(bases)} quantized matrices (group_size={group_size}, device={device})")

    per_matrix: dict[str, dict] = {}
    weights_bf16: dict[str, torch.Tensor] = {}
    worst_gauss_cos = 1.0
    worst_cuda_cos = 1.0
    fc_multiscale = {}

    for name in bases:
        codes = raw[f"{name}.weight_packed"].to(device)
        scale = raw[f"{name}.weight_scale"].to(device)
        offset = raw[f"{name}.weight_offset"].to(device)
        w_ref = dequant_fractional_q4(codes, scale, offset, group_size)
        weights_bf16[name] = w_ref
        k = w_ref.shape[1]

        x_g = torch.randn((16, k), dtype=torch.bfloat16, device=device)
        y_ref = F.linear(x_g, w_ref)
        y_sim = F.linear(quant_per_token_int8_sim(x_g), w_ref)
        m_sim = err_metrics(y_ref, y_sim)
        if m_sim["cosine_sim"] is not None:
            worst_gauss_cos = min(worst_gauss_cos, m_sim["cosine_sim"])

        entry: dict = {"shape": list(w_ref.shape), "gaussian_w4a8_sim": m_sim}
        if cuda_a8_fn is not None and pack_fn is not None:
            try:
                packed = pack_fn(codes).contiguous()
                y_cuda = cuda_a8_fn(x_g, packed, scale.contiguous(), offset.contiguous())
                m_cuda = err_metrics(y_ref, y_cuda)
                entry["gaussian_cuda_q4_zpf16_a8"] = m_cuda
                entry["cuda_vs_sim"] = err_metrics(y_sim, y_cuda)
                if m_cuda["cosine_sim"] is not None:
                    worst_cuda_cos = min(worst_cuda_cos, m_cuda["cosine_sim"])
                del packed
            except Exception as exc:
                entry["gaussian_cuda_error"] = repr(exc)

        if name == "fc":
            scales = [1.0, 4.0, 16.0, 64.0, 256.0]
            dim = k // len(scales)
            parts = [torch.randn((16, dim), dtype=torch.bfloat16, device=device) * s for s in scales]
            x_ms = torch.cat(parts, dim=-1)
            y_ms_ref = F.linear(x_ms, w_ref)
            y_ms_sim = F.linear(quant_per_token_int8_sim(x_ms), w_ref)
            fc_multiscale = {
                "scales": scales,
                "w4a8_sim": err_metrics(y_ms_ref, y_ms_sim),
            }
            if cuda_a8_fn is not None and pack_fn is not None:
                try:
                    packed = pack_fn(codes).contiguous()
                    y_ms_cuda = cuda_a8_fn(x_ms, packed, scale.contiguous(), offset.contiguous())
                    fc_multiscale["cuda_q4_zpf16_a8"] = err_metrics(y_ms_ref, y_ms_cuda)
                    del packed
                except Exception as exc:
                    fc_multiscale["cuda_error"] = repr(exc)
            entry["multiscale_fc"] = fc_multiscale

        per_matrix[name] = entry
        if name == "fc" or (entry.get("gaussian_cuda_q4_zpf16_a8", {}).get("cosine_sim") or 1.0) < 0.995 or m_sim["cosine_sim"] < 0.995:
            print(f"[diag] {name:32s} shape={entry['shape']} sim_cos={m_sim['cosine_sim']} cuda_cos={entry.get('gaussian_cuda_q4_zpf16_a8', {}).get('cosine_sim')}")

    # Full 5-layer simulation
    dim = int(cfg["hidden_size"])
    noise_emb = torch.randn((1, 16, dim), dtype=torch.bfloat16, device=device)
    th_unit = torch.randn((1, 16, 5 * dim), dtype=torch.bfloat16, device=device)
    scales = [1.0, 4.0, 16.0, 64.0, 256.0]
    th_multi = torch.cat(
        [torch.randn((1, 16, dim), dtype=torch.bfloat16, device=device) * s for s in scales],
        dim=-1,
    )

    five_layer: dict[str, dict] = {}
    for label, th in (("unit_scale", th_unit), ("multi_scale_1_to_256", th_multi)):
        ref_out = run_5layer_sim(cfg, weights_bf16, raw, noise_emb, th, "all_w4a16")
        res = {}
        for mode in ("all_w4a8", "fc_w4a16_rest_w4a8", "fc_down_w4a16_rest_w4a8"):
            out = run_5layer_sim(cfg, weights_bf16, raw, noise_emb, th, mode)
            res[mode] = err_metrics(ref_out, out)
        five_layer[label] = res
        print(f"[diag] 5-layer ({label}): {res}")

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "group_size": group_size,
        "num_matrices": len(bases),
        "cuda_op_loaded": cuda_a8_fn is not None,
        "cuda_op_error": cuda_op_error,
        "worst_gaussian_sim_cos": round(worst_gauss_cos, 6),
        "worst_gaussian_cuda_cos": round(worst_cuda_cos, 6) if cuda_a8_fn is not None else None,
        "fc_multiscale": fc_multiscale,
        "five_layer_sim": five_layer,
        "per_matrix": per_matrix,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[diag] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
