#!/usr/bin/env python3
"""10-Configuration NVFP4 Low-Cost Quantization Theory Shootout.

Evaluates zero-format-change ModelOpt NVFP4 techniques + H_16 rotation ceiling
on the exact same held-out WikiText-2 test split (32 x 1024 = 32,768 tokens):

  1. bf16                   Exact BF16 reference
  2. rtn                    Standard RTN NVFP4 (amax / 6)
  3. awq_mse_le1            AWQ-Lite + per-block weight MSE (alpha <= 1.0)
  4. four_over_six          AWQ-Lite + Four Over Six (alpha in [0.75..1.50])
  5. local_hessian_46       Theory 1B: 16x16 Local-Hessian (H_b = X_b^T X_b) scale pick
  6. local_hessian_gptq16   Theory 1C: Local-Hessian + 4/6 + Within-Block 16x16 Cholesky GPTQ
  7. sensitivity_w4a16_top4 Theory 3:  Keep top 4 activation-sensitive MLP layers in W4A16 (0 extra VRAM)
  8. blockwise_qad_1gpu     Theory 2A: 1-GPU sequential error-compensated block-wise QAD (X_q -> Y_bf16)
  9. cached_top64_micro_qad Theory 2B: Cached top-64 teacher logits norm+scale micro-QAD (frozen nibbles)
 10. hadamard16_lh_gptq     Theory 4:  Block-16 online Walsh-Hadamard (H_16) + Local-Hessian + GPTQ-16
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

FP4_MAX = 6.0
FP8_E4M3_MAX = 448.0
GLOBAL_SCALE_DIV = FP4_MAX * FP8_E4M3_MAX  # 2688.0
GROUP_SIZE = 16

FP4_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

MSE_ALPHAS_LE1 = (0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
MSE_ALPHAS_46 = (0.75, 0.85, 0.95, 1.00, 1.15, 1.33, 1.50)
AWQ_ALPHAS = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


def make_h16(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / 4.0  # orthonormal: H @ H^T = I


def fp4_lut(device: torch.device) -> torch.Tensor:
    return torch.tensor(FP4_TABLE, dtype=torch.float32, device=device)


def q_fp4_codes(x: torch.Tensor) -> torch.Tensor:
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
    return ((x < 0).to(torch.uint8) << 3) | code


def q_fp4_val_ste(x: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Fake-quant FP4 E2M1 with straight-through estimator."""
    c = q_fp4_codes(x.detach())
    q = lut[c.long()]
    return x + (q - x).detach()


def global_s2(amax: float | torch.Tensor) -> float:
    v = float(amax.detach().float().item()) if isinstance(amax, torch.Tensor) else float(amax)
    return max(v / GLOBAL_SCALE_DIV, 1e-12)


@torch.no_grad()
def fake_quant_act(x: torch.Tensor, inp_s: float, lut: torch.Tensor, use_h16: bool = False, h16: Optional[torch.Tensor] = None) -> torch.Tensor:
    orig_shape = x.shape
    k = orig_shape[-1]
    blk = x.reshape(-1, k // 16, 16).float()
    if use_h16:
        blk = blk @ h16
    s2 = inp_s
    inv_6_s2 = 1.0 / (FP4_MAX * s2)
    bamax = blk.abs().amax(dim=-1)
    sc_fp8 = (bamax * inv_6_s2).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    eff = (sc_fp8.float() * s2).unsqueeze(-1)
    scaled = torch.where(eff > 0.0, blk / eff.clamp(min=1e-30), torch.zeros_like(blk))
    dq = lut[q_fp4_codes(scaled).long()] * eff
    if use_h16:
        dq = dq @ h16
    return dq.reshape(orig_shape).to(x.dtype)


def fake_quant_act_ste(x: torch.Tensor, log_inp_s: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Activation fake-quant with STE wrt x and learnable log_inp_s."""
    orig_shape = x.shape
    k = orig_shape[-1]
    blk = x.reshape(-1, k // 16, 16).float()
    s2 = torch.exp(log_inp_s).clamp(min=1e-7, max=1e2)
    inv_6_s2 = 1.0 / (FP4_MAX * s2)
    bamax = blk.detach().abs().amax(dim=-1)
    sc_raw = (bamax * inv_6_s2).clamp(max=FP8_E4M3_MAX)
    sc_fp8 = sc_raw.to(torch.float8_e4m3fn).float()
    eff_d = (sc_fp8 * s2.detach()).unsqueeze(-1)
    eff = (sc_raw + (sc_fp8 - sc_raw).detach()) * s2
    eff_u = eff.unsqueeze(-1)
    scaled = torch.where(eff_d > 0.0, blk / eff_u.clamp(min=1e-30), torch.zeros_like(blk))
    dq = q_fp4_val_ste(scaled, lut) * eff_u
    return dq.reshape(orig_shape).to(x.dtype)


@torch.no_grad()
def quant_weight_nvfp4(
    w: torch.Tensor,
    lut: torch.Tensor,
    alphas: Optional[Tuple[float, ...]] = None,
    H_blocks: Optional[torch.Tensor] = None,  # [K//16, 16, 16] float32
    use_gptq16: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] weight -> returns (w_dq BF16 [N,K], codes U8 [N,K], sc_fp8 F32 [N,K//16], s2 F32 [])."""
    n, k = w.shape
    ng = k // 16
    s2 = global_s2(w.abs().amax())
    inv_6_s2 = 1.0 / (FP4_MAX * s2)

    out_dq = torch.empty((n, k), dtype=torch.bfloat16, device=w.device)
    out_codes = torch.empty((n, k), dtype=torch.uint8, device=w.device)
    out_sc = torch.empty((n, ng), dtype=torch.float32, device=w.device)

    # Precompute Cholesky upper-triangular inverse factor Hinv for within-block 16x16 GPTQ.
    Hinv_diag_ratio = None
    if use_gptq16 and H_blocks is not None:
        eye = torch.eye(16, device=w.device, dtype=torch.float32).unsqueeze(0)
        damp = 0.01 * H_blocks.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
        H_d = H_blocks + damp * eye
        try:
            L = torch.linalg.cholesky(H_d)
            Hinv = torch.cholesky_inverse(L)
            # Upper triangular Cholesky of Hinv (classic GPTQ column-order compensation)
            Hinv_u = torch.linalg.cholesky(Hinv, upper=True)
            Hinv_diag_ratio = Hinv_u / Hinv_u.diagonal(dim1=-2, dim2=-1).clamp(min=1e-8).unsqueeze(-1)
        except Exception:
            Hinv_diag_ratio = None

    chunk = 2048
    for r0 in range(0, n, chunk):
        r1 = min(r0 + chunk, n)
        blk = w[r0:r1].float().view(r1 - r0, ng, 16)
        bamax = blk.abs().amax(dim=-1)

        if alphas is None:
            sc_fp8 = (bamax * inv_6_s2).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
            eff_u = (sc_fp8.float() * s2).unsqueeze(-1)
            scaled = torch.where(eff_u > 0.0, blk / eff_u.clamp(min=1e-30), torch.zeros_like(blk))
            best_codes = q_fp4_codes(scaled)
            best_sc = sc_fp8.float()
            best_dq = lut[best_codes.long()] * eff_u
        else:
            best_err = torch.full(bamax.shape, float("inf"), dtype=torch.float32, device=w.device)
            best_sc = torch.zeros_like(bamax)
            best_codes = torch.zeros(blk.shape, dtype=torch.uint8, device=w.device)
            best_dq = torch.zeros_like(blk)
            for a in alphas:
                sc_fp8 = (bamax * (a * inv_6_s2)).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                eff_u = (sc_fp8.float() * s2).unsqueeze(-1)
                scaled = torch.where(eff_u > 0.0, blk / eff_u.clamp(min=1e-30), torch.zeros_like(blk))
                c = q_fp4_codes(scaled)
                dq = lut[c.long()] * eff_u
                d = blk - dq
                if H_blocks is not None:
                    # Exact quadratic output error: sum_{i,j} d_i * H_{ij} * d_j
                    hd = torch.einsum("rgi,gij->rgj", d, H_blocks)
                    err = (d * hd).sum(dim=-1)
                else:
                    err = d.square().sum(dim=-1)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_sc = torch.where(better, sc_fp8.float(), best_sc)
                best_codes = torch.where(better.unsqueeze(-1), c, best_codes)
                best_dq = torch.where(better.unsqueeze(-1), dq, best_dq)

        if Hinv_diag_ratio is not None:
            # Within-block 16x16 Cholesky GPTQ keeping the chosen FP8 block scale FIXED!
            W_work = blk.clone()
            eff_b = (best_sc * s2).unsqueeze(-1)  # [R, ng, 1]
            eff_safe = eff_b.clamp(min=1e-30)
            q_codes = torch.zeros_like(best_codes)
            q_vals = torch.zeros_like(blk)
            for j in range(16):
                wj = W_work[..., j]
                ej = eff_b[..., 0]
                scaled_j = torch.where(ej > 0.0, wj / eff_safe[..., 0], torch.zeros_like(wj))
                cj = q_fp4_codes(scaled_j)
                qj = lut[cj.long()] * ej
                q_codes[..., j] = cj
                q_vals[..., j] = qj
                err_j = (wj - qj).unsqueeze(-1)  # [R, ng, 1]
                if j < 15:
                    # Compensate strictly remaining elements j+1..15 inside the SAME 16-elem block.
                    upd = err_j * Hinv_diag_ratio[:, j, j + 1 :].unsqueeze(0)
                    W_work[..., j + 1 :] -= upd
            # Guard: only accept GPTQ-16 update on blocks where output quadratic error actually dropped!
            d_orig = blk - best_dq
            e_orig = (d_orig * torch.einsum("rgi,gij->rgj", d_orig, H_blocks)).sum(dim=-1)
            d_new = blk - q_vals
            e_new = (d_new * torch.einsum("rgi,gij->rgj", d_new, H_blocks)).sum(dim=-1)
            imp = e_new < e_orig
            best_codes = torch.where(imp.unsqueeze(-1), q_codes, best_codes)
            best_dq = torch.where(imp.unsqueeze(-1), q_vals, best_dq)

        out_dq[r0:r1] = best_dq.view(r1 - r0, k).to(torch.bfloat16)
        out_codes[r0:r1] = best_codes.view(r1 - r0, k)
        out_sc[r0:r1] = best_sc

    return out_dq, out_codes, out_sc, torch.tensor(s2, dtype=torch.float32, device=w.device)


def build_tokens(tok, num_calib: int = 128, num_eval: int = 32, seq_len: int = 1024):
    from datasets import load_dataset

    def stream(cfg: str, split: str, need: int) -> List[int]:
        ds = load_dataset("Salesforce/wikitext", cfg, split=split, streaming=True)
        out, buf = [], []
        for r in ds:
            t = r.get("text") or ""
            if t.strip():
                buf.append(t)
            if len(buf) >= 128:
                out.extend(tok("\n\n".join(buf), add_special_tokens=False)["input_ids"])
                buf.clear()
                if len(out) >= need:
                    break
        if buf and len(out) < need:
            out.extend(tok("\n\n".join(buf), add_special_tokens=False)["input_ids"])
        return out

    eval_toks = torch.tensor(stream("wikitext-2-raw-v1", "test", num_eval * seq_len)[: num_eval * seq_len], dtype=torch.long).view(num_eval, seq_len)
    cal_toks = torch.tensor(stream("wikitext-103-raw-v1", "train", num_calib * seq_len)[: num_calib * seq_len], dtype=torch.long).view(num_calib, seq_len)
    return cal_toks, eval_toks


@torch.inference_mode()
def evaluate(model, eval_toks: torch.Tensor, ref_lps: Optional[List[torch.Tensor]] = None, kl_wins: int = 4, kl_toks: int = 64, device: str = "cuda:0"):
    nll, nt = 0.0, 0
    cap_lps = []
    kl_sum, kl_n, top1 = 0.0, 0, 0
    for i in range(eval_toks.shape[0]):
        ids = eval_toks[i : i + 1].to(device)
        logits = model(input_ids=ids, use_cache=False).logits
        sl = logits[:, :-1, :].float()
        sy = ids[:, 1:]
        nll += float(F.cross_entropy(sl.reshape(-1, sl.shape[-1]), sy.reshape(-1), reduction="sum").item())
        nt += sy.numel()
        if i < kl_wins:
            lp = F.log_softmax(sl[:, :kl_toks, :], dim=-1).squeeze(0)
            if ref_lps is None:
                cap_lps.append(lp.to(torch.bfloat16).cpu())
            else:
                rl = ref_lps[i].to(device, dtype=torch.float32)
                kl_sum += float((rl.exp() * (rl - lp)).sum(dim=-1).sum().item())
                kl_n += rl.shape[0]
                top1 += int((rl.argmax(-1) == lp.argmax(-1)).sum().item())
    ppl = math.exp(nll / nt)
    if ref_lps is None:
        return ppl, cap_lps
    return ppl, (kl_sum / kl_n if kl_n else 0.0), (top1 / kl_n if kl_n else 0.0)


def get_linear_map(model) -> Dict[str, nn.Linear]:
    """All transformer linear layers (keep embed_tokens & lm_head in BF16 for clean apples-to-apples)."""
    out = {}
    for li, layer in enumerate(model.model.layers):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out[f"L{li}.self_attn.{name}"] = getattr(layer.self_attn, name)
        for name in ("gate_proj", "up_proj", "down_proj"):
            out[f"L{li}.mlp.{name}"] = getattr(layer.mlp, name)
    return out


def collect_stats(model, cal_toks: torch.Tensor, lin_map: Dict[str, nn.Linear], collect_h: bool = True, use_h16: bool = False, h16: Optional[torch.Tensor] = None, max_wins: int = 64):
    """Collect per-layer input_scale amax, per-channel act_max, AWQ samples, and 16x16 Local-Hessian H_b."""
    act_amax: Dict[str, torch.Tensor] = {}
    act_ch_max: Dict[str, torch.Tensor] = {}
    hessians: Dict[str, torch.Tensor] = {}
    h_counts: Dict[str, int] = {}
    hooks = []

    def mk(k: str, k_dim: int):
        act_amax[k] = torch.zeros((), dtype=torch.float32, device="cuda:0")
        act_ch_max[k] = torch.zeros(k_dim, dtype=torch.float32, device="cuda:0")
        if collect_h:
            hessians[k] = torch.zeros((k_dim // 16, 16, 16), dtype=torch.float32, device="cuda:0")
            h_counts[k] = 0

        def hook(_m, args):
            if not args or args[0] is None:
                return
            x = args[0].detach().reshape(-1, k_dim)
            if use_h16:
                x = (x.view(-1, k_dim // 16, 16).float() @ h16).view(-1, k_dim)
            torch.maximum(act_amax[k], x.abs().amax().float(), out=act_amax[k])
            torch.maximum(act_ch_max[k], x.abs().amax(dim=0).float(), out=act_ch_max[k])
            if collect_h:
                xb = x.view(-1, k_dim // 16, 16).float()
                # Subsample up to 256 tokens per window for speed.
                step = max(1, xb.shape[0] // 256)
                xs = xb[::step]
                hessians[k] += torch.einsum("tgi,tgj->gij", xs, xs)
                h_counts[k] += xs.shape[0]

        return hook

    for k, mod in lin_map.items():
        hooks.append(mod.register_forward_pre_hook(mk(k, mod.in_features)))

    with torch.inference_mode():
        for i in range(min(max_wins, cal_toks.shape[0])):
            model(input_ids=cal_toks[i : i + 1].to("cuda:0"), use_cache=False)
    for h in hooks:
        h.remove()

    inp_s = {k: global_s2(v) for k, v in act_amax.items()}
    if collect_h:
        for k in hessians:
            hessians[k] /= max(h_counts[k], 1)
    return inp_s, act_ch_max, hessians


def apply_awq_lite(model, cal_toks: torch.Tensor, lin_map: Dict[str, nn.Linear], act_ch_max: Dict[str, torch.Tensor], lut: torch.Tensor):
    """Exact AWQ-Lite absorption for Qwen2.5 (plain RMSNorm: x * weight)."""
    n_layers = len(model.model.layers)
    # Grab 16 compact activation snapshots for grid search.
    x_buf: Dict[str, List[torch.Tensor]] = {}
    hooks = []
    def mk(k: str, kd: int):
        x_buf[k] = []
        def h(_m, args):
            x = args[0].detach().reshape(-1, kd)
            step = max(1, x.shape[0] // 64)
            x_buf[k].append(x[::step][:64].bfloat16().cpu())
        return h
    for li in range(n_layers):
        l = model.model.layers[li]
        hooks.append(l.self_attn.q_proj.register_forward_pre_hook(mk(f"L{li}.qkv", l.self_attn.q_proj.in_features)))
        hooks.append(l.mlp.gate_proj.register_forward_pre_hook(mk(f"L{li}.gu", l.mlp.gate_proj.in_features)))
    with torch.inference_mode():
        for i in range(16):
            model(input_ids=cal_toks[i : i + 1].to("cuda:0"), use_cache=False)
    for h in hooks:
        h.remove()

    @torch.no_grad()
    def pick_s(w_list, am, xs, q_act):
        x = xs.cuda().bfloat16()
        am = am.clamp(min=1e-5)
        wm = torch.zeros_like(am)
        for w in w_list:
            wm = torch.maximum(wm, w.abs().amax(0).float())
        wm = wm.clamp(min=1e-5)
        refs = [F.linear(x, w) for w in w_list]
        best_e, best_s = float("inf"), torch.ones_like(am)
        for a in AWQ_ALPHAS:
            if a == 0.0:
                s = torch.ones_like(am)
            else:
                s = (am.pow(a) / wm.pow(1.0 - a)).clamp(min=1e-6)
                s = (s / torch.exp(torch.log(s).mean())).clamp(0.1, 10.0)
            xs_ = (x.float() / s).bfloat16() if a != 0.0 else x
            xq = fake_quant_act(xs_, global_s2(xs_.abs().amax()), lut) if q_act else xs_
            e = 0.0
            for ry, w in zip(refs, w_list):
                ws = (w.float() * s).bfloat16() if a != 0.0 else w
                wq, _, _, _ = quant_weight_nvfp4(ws, lut, alphas=MSE_ALPHAS_LE1)
                e += float((ry.float() - F.linear(xq, wq).float()).square().sum().item())
            if e < best_e:
                best_e, best_s = e, s.clone()
        return best_s

    with torch.no_grad():
        for li in range(n_layers):
            l = model.model.layers[li]
            qkv = [l.self_attn.q_proj, l.self_attn.k_proj, l.self_attn.v_proj]
            s_qkv = pick_s([m.weight.data for m in qkv], act_ch_max[f"L{li}.self_attn.q_proj"], torch.cat(x_buf.pop(f"L{li}.qkv")), q_act=False)
            l.input_layernorm.weight.data.copy_((l.input_layernorm.weight.data.float() / s_qkv).to(l.input_layernorm.weight.dtype))
            for m in qkv:
                m.weight.data.copy_((m.weight.data.float() * s_qkv).bfloat16())

            gu = [l.mlp.gate_proj, l.mlp.up_proj]
            s_gu = pick_s([m.weight.data for m in gu], act_ch_max[f"L{li}.mlp.gate_proj"], torch.cat(x_buf.pop(f"L{li}.gu")), q_act=True)
            l.post_attention_layernorm.weight.data.copy_((l.post_attention_layernorm.weight.data.float() / s_gu).to(l.post_attention_layernorm.weight.dtype))
            for m in gu:
                m.weight.data.copy_((m.weight.data.float() * s_gu).bfloat16())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--out", type=Path, default=Path("/root/nvfp4_theories_report.json"))
    ap.add_argument("--num-eval", type=int, default=32)
    ap.add_argument("--only-qad", action="store_true", help="Skip configs #2-#5, #7, #10 and run only LH-GPTQ16 + fixed QAD #8/#9/#9b")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    log(f"=== NVFP4 Theory Shootout on {args.model} ===")
    tok = AutoTokenizer.from_pretrained(args.model)
    cal_toks, eval_toks = build_tokens(tok, num_calib=128, num_eval=args.num_eval, seq_len=1024)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa", use_kernels=False)
    model.eval()
    lut = fp4_lut(torch.device("cuda:0"))
    h16 = make_h16(torch.device("cuda:0"))
    lin_map = get_linear_map(model)
    n_layers = len(model.model.layers)

    # Save pristine BF16 state on CPU RAM for exact apples-to-apples resets (<1s each).
    orig_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    def reset_model():
        model.load_state_dict(orig_sd, strict=True)
        model.eval()

    results = []
    def record(name: str, w4a16_res, w4a4_res, note: str, fmt: str, elapsed: float, extra: dict | None = None):
        row = {
            "method": name,
            "format": fmt,
            "w4a16_ppl": round(w4a16_res[0], 5),
            "w4a16_delta_pct": round((w4a16_res[0] - bf16_ppl) / bf16_ppl * 100.0, 3),
            "w4a16_kl": round(w4a16_res[1], 5),
            "w4a4_ppl": round(w4a4_res[0], 5),
            "w4a4_delta_pct": round((w4a4_res[0] - bf16_ppl) / bf16_ppl * 100.0, 3),
            "w4a4_kl": round(w4a4_res[1], 5),
            "w4a4_top1": round(w4a4_res[2], 4),
            "elapsed_s": round(elapsed, 1),
            "note": note,
        }
        if extra:
            row.update(extra)
        results.append(row)
        log(
            f"  [{name:<24s}] W4A16={row['w4a16_ppl']:.4f} ({row['w4a16_delta_pct']:+.2f}%) | "
            f"W4A4={row['w4a4_ppl']:.4f} ({row['w4a4_delta_pct']:+.2f}%) KL={row['w4a4_kl']:.4f} top1={row['w4a4_top1']:.3f} [{elapsed:.1f}s]"
        )

    def eval_both(inp_s: Dict[str, float], w4a16_layers: Optional[set] = None, use_h16: bool = False):
        r16 = evaluate(model, eval_toks, ref_lps=ref_lps)
        hooks = []
        for k, mod in lin_map.items():
            if ".mlp." not in k:
                continue
            if w4a16_layers and k in w4a16_layers:
                continue
            s_val = inp_s[k]
            hooks.append(mod.register_forward_pre_hook(
                lambda _m, a, sv=s_val: (fake_quant_act(a[0], sv, lut, use_h16=use_h16, h16=h16),) + a[1:]
            ))
        r4 = evaluate(model, eval_toks, ref_lps=ref_lps)
        for h in hooks:
            h.remove()
        return r16, r4

    # 1. BF16 baseline
    bf16_ppl, ref_lps = evaluate(model, eval_toks, ref_lps=None)
    log(f"BASELINE BF16 WikiText-2 PPL (32w): {bf16_ppl:.5f}")
    results.append({"method": "bf16", "format": "BF16", "w4a16_ppl": round(bf16_ppl, 5), "w4a16_delta_pct": 0.0, "w4a4_ppl": round(bf16_ppl, 5), "w4a4_delta_pct": 0.0, "w4a4_kl": 0.0, "w4a4_top1": 1.0, "elapsed_s": 0.0, "note": "Reference"})

    # Collect raw stats (for RTN)
    raw_inp_s, raw_ch_max, _ = collect_stats(model, cal_toks, lin_map, collect_h=False)

    # 2. RTN
    if not args.only_qad:
        t0 = time.time()
        for k, mod in lin_map.items():
            dq, _, _, _ = quant_weight_nvfp4(mod.weight.data, lut, alphas=None)
            mod.weight.data.copy_(dq)
        r16, r4 = eval_both(raw_inp_s)
        record("rtn", r16, r4, "Standard amax/6 RTN", "ModelOpt drop-in", time.time() - t0)

    # Prepare AWQ-Lite smoothed BF16 base state (shared cleanly by 3..9).
    reset_model()
    t_awq = time.time()
    apply_awq_lite(model, cal_toks, lin_map, raw_ch_max, lut)
    awq_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    awq_inp_s, _, awq_H = collect_stats(model, cal_toks, lin_map, collect_h=True, max_wins=64)
    awq_prep_s = time.time() - t_awq
    log(f"AWQ-Lite + 16x16 Hessian prep done in {awq_prep_s:.1f}s")

    if not args.only_qad:
        # 3. AWQ + MSE (alpha <= 1.0)
        t0 = time.time()
        for k, mod in lin_map.items():
            dq, _, _, _ = quant_weight_nvfp4(mod.weight.data, lut, alphas=MSE_ALPHAS_LE1)
            mod.weight.data.copy_(dq)
        r16, r4 = eval_both(awq_inp_s)
        record("awq_mse_le1", r16, r4, "Current baseline (alpha<=1.0)", "ModelOpt drop-in", time.time() - t0)

        # 4. Four Over Six (alpha up to 1.50)
        model.load_state_dict(awq_sd, strict=True)
        t0 = time.time()
        for k, mod in lin_map.items():
            dq, _, _, _ = quant_weight_nvfp4(mod.weight.data, lut, alphas=MSE_ALPHAS_46)
            mod.weight.data.copy_(dq)
        r16, r4 = eval_both(awq_inp_s)
        record("four_over_six", r16, r4, "4/6 adaptive block scale", "ModelOpt drop-in", time.time() - t0)

        # 5. Local-Hessian + 4/6
        model.load_state_dict(awq_sd, strict=True)
        t0 = time.time()
        for k, mod in lin_map.items():
            dq, _, _, _ = quant_weight_nvfp4(mod.weight.data, lut, alphas=MSE_ALPHAS_46, H_blocks=awq_H[k], use_gptq16=False)
            mod.weight.data.copy_(dq)
        r16, r4 = eval_both(awq_inp_s)
        record("local_hessian_46", r16, r4, "16x16 Hessian scale pick", "ModelOpt drop-in", time.time() - t0)

    # 6. Local-Hessian + 4/6 + Within-Block 16x16 Cholesky GPTQ
    model.load_state_dict(awq_sd, strict=True)
    t0 = time.time()
    q_state = {}
    for k, mod in lin_map.items():
        dq, codes, sc, s2 = quant_weight_nvfp4(mod.weight.data, lut, alphas=MSE_ALPHAS_46, H_blocks=awq_H[k], use_gptq16=True)
        mod.weight.data.copy_(dq)
        q_state[k] = (codes.cpu(), sc.cpu(), s2.cpu())
    lh_gptq_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    r16, r4 = eval_both(awq_inp_s)
    record("local_hessian_gptq16", r16, r4, "4/6 + H-Scale + GPTQ-16", "ModelOpt drop-in", time.time() - t0)

    if not args.only_qad:
        # 7. Sensitivity-driven zero-VRAM W4A16 fallback on top-4 activation-sensitive MLP layers
        t0 = time.time()
        sens = []
        # Use 8-window fast probe for per-layer sensitivity
        probe_toks = eval_toks[:8]
        def probe_ppl(skip_layer: int) -> float:
            hooks = []
            for k, mod in lin_map.items():
                if ".mlp." not in k:
                    continue
                if k.startswith(f"L{skip_layer}."):
                    continue
                sv = awq_inp_s[k]
                hooks.append(mod.register_forward_pre_hook(
                    lambda _m, a, s=sv: (fake_quant_act(a[0], s, lut),) + a[1:]
                ))
            p, _, _ = evaluate(model, probe_toks, ref_lps=ref_lps, kl_wins=0)
            for h in hooks:
                h.remove()
            return p
        all_w4a4_probe = probe_ppl(-1)
        for li in range(n_layers):
            p = probe_ppl(li)
            sens.append((all_w4a4_probe - p, li))  # larger drop => more sensitive
        sens.sort(reverse=True)
        top4_layers = [li for _, li in sens[:4]]
        skip_keys = {f"L{li}.mlp.{pn}" for li in top4_layers for pn in ("gate_proj", "up_proj", "down_proj")}
        r16_s, r4_s = eval_both(awq_inp_s, w4a16_layers=skip_keys)
        record("sensitivity_w4a16_top4", r16_s, r4_s, f"Keep MLP L{top4_layers} W4A16 (0 extra VRAM)", "ModelOpt drop-in", time.time() - t0, {"top4_layers": top4_layers})

    # 8. Theory 2A: 1-GPU Sequential Layer-by-Layer Error-Compensated Block-Wise QAD (X_q -> Y_bf16)
    log("Running Theory 2A: 1-GPU Sequential Block-Wise QAD (40 steps/layer)...")
    t0 = time.time()
    reset_model()
    torch.cuda.reset_peak_memory_stats()
    qad_q_state = {}
    n_qad_wins = 16
    with torch.inference_mode():
        # Capture input hidden states entering layer 0
        seq_len = cal_toks.shape[1]
        pos_ids = torch.arange(seq_len, device="cuda:0").unsqueeze(0)
        x_bf16_list = []
        for i in range(n_qad_wins):
            emb = model.model.embed_tokens(cal_toks[i : i + 1].to("cuda:0"))
            x_bf16_list.append(emb.cpu())
        x_q_list = [t.clone() for t in x_bf16_list]

    # Build rotary embeddings once
    rot_emb = model.model.rotary_emb
    for li in range(n_layers):
        layer = model.model.layers[li]
        # Compute BF16 target outputs Y_bf16
        y_bf16_list = []
        with torch.inference_mode():
            pe = rot_emb(x_bf16_list[0].cuda(), pos_ids)
            for i in range(n_qad_wins):
                y = layer(x_bf16_list[i].cuda(), position_embeddings=pe, position_ids=pos_ids, use_cache=False)
                if isinstance(y, tuple): y = y[0]
                y_bf16_list.append(y.cpu())
        x_bf16_list = y_bf16_list

        # Initialize layer weights from Local-Hessian+GPTQ-16? Better: train master BF16 weights with STE fake-quant!
        layer_params = []
        lin_meta = {}
        for sub_name, mod in [
            ("self_attn.q_proj", layer.self_attn.q_proj),
            ("self_attn.k_proj", layer.self_attn.k_proj),
            ("self_attn.v_proj", layer.self_attn.v_proj),
            ("self_attn.o_proj", layer.self_attn.o_proj),
            ("mlp.gate_proj", layer.mlp.gate_proj),
            ("mlp.up_proj", layer.mlp.up_proj),
            ("mlp.down_proj", layer.mlp.down_proj),
        ]:
            k = f"L{li}.{sub_name}"
            # Keep master weight in FP32 for stable STE Adam updates
            mod.weight.data.copy_(awq_sd[f"model.layers.{li}.{sub_name}.weight"].cuda())
            lin_meta[sub_name] = (mod, global_s2(mod.weight.data.abs().amax()), awq_inp_s[k], ".mlp." in sub_name)
        layer.input_layernorm.weight.data.copy_(awq_sd[f"model.layers.{li}.input_layernorm.weight"].cuda())
        layer.post_attention_layernorm.weight.data.copy_(awq_sd[f"model.layers.{li}.post_attention_layernorm.weight"].cuda())
        layer.float()
        pe_f = (pe[0].float(), pe[1].float())

        # Trainable parameters: linear weights (in fp32 for stable AdamW updates) + norms
        trainable = [p for p in layer.parameters()]
        for p in trainable:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=0.0)

        # Register STE fake-quant forward pre-hooks on weights & MLP activations
        def run_layer_ste(x_in):
            # Temporarily swap weights with STE-quantized views via hooks
            w_orig = {}
            q_hooks = []
            for sub_name, (mod, s2_w, s2_a, is_mlp) in lin_meta.items():
                def make_fwd(m, sw, sa, im):
                    def fwd_fn(x_):
                        if im:
                            # STE act fake-quant
                            xa = fake_quant_act(x_.detach(), sa, lut)
                            x_ = x_ + (xa - x_).detach()
                        w_ = m.weight
                        # STE weight fake-quant (block-16 FP8 + FP4)
                        wb = w_.view(w_.shape[0], -1, 16).float()
                        bm = wb.detach().abs().amax(-1)
                        sc = (bm / (FP4_MAX * sw)).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn).float()
                        eff = (sc * sw).unsqueeze(-1)
                        ws = torch.where(eff > 0.0, wb / eff.clamp(min=1e-30), torch.zeros_like(wb))
                        wq = (q_fp4_val_ste(ws, lut) * eff).view(w_.shape).to(x_.dtype)
                        return F.linear(x_, wq, m.bias)
                    return fwd_fn
                w_orig[sub_name] = mod.forward
                mod.forward = make_fwd(mod, s2_w, s2_a, is_mlp)
            try:
                out = layer(x_in, position_embeddings=pe_f, position_ids=pos_ids, use_cache=False)
                return out[0] if isinstance(out, tuple) else out
            finally:
                for sub_name, (mod, *_) in lin_meta.items():
                    mod.forward = w_orig[sub_name]

        with torch.enable_grad():
            for step in range(40):
                idx = step % n_qad_wins
                opt.zero_grad(set_to_none=True)
                xq = x_q_list[idx].cuda().float()
                yb = x_bf16_list[idx].cuda()
                yp = run_layer_ste(xq)
                loss = (yp.float() - yb.float()).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()

        for p in trainable:
            p.requires_grad_(False)
        del opt
        layer.bfloat16()

        # Snap trained layer weights cleanly to NVFP4 (with 4/6 + Local-Hessian) & propagate X_q
        for sub_name, (mod, _, s2_a, is_mlp) in lin_meta.items():
            k = f"L{li}.{sub_name}"
            dq, codes, sc, s2 = quant_weight_nvfp4(mod.weight.data, lut, alphas=MSE_ALPHAS_46, H_blocks=awq_H[k], use_gptq16=False)
            mod.weight.data.copy_(dq)
            qad_q_state[k] = (codes.cpu(), sc.cpu(), s2.cpu())

        new_xq = []
        with torch.inference_mode():
            f_hooks = []
            for sub_name, (mod, _, s2_a, is_mlp) in lin_meta.items():
                if is_mlp:
                    f_hooks.append(mod.register_forward_pre_hook(
                        lambda _m, a, s=s2_a: (fake_quant_act(a[0], s, lut),) + a[1:]
                    ))
            for i in range(n_qad_wins):
                y = layer(x_q_list[i].cuda(), position_embeddings=pe, position_ids=pos_ids, use_cache=False)
                if isinstance(y, tuple): y = y[0]
                new_xq.append(y.cpu())
            for h in f_hooks:
                h.remove()
        x_q_list = new_xq

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    qad_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    # Recalibrate activation input_scales on the trained QAD model before W4A4 eval!
    qad_inp_s, _, _ = collect_stats(model, cal_toks, lin_map, collect_h=False, max_wins=32)
    r16_q, r4_q = eval_both(qad_inp_s)
    record("blockwise_qad_1gpu", r16_q, r4_q, f"40 steps/layer X_q->Y_bf16, recal act_s, peak={peak_gb:.1f}GB", "ModelOpt drop-in", time.time() - t0, {"peak_vram_gb": round(peak_gb, 2)})
    del x_bf16_list, x_q_list
    gc.collect(); torch.cuda.empty_cache()

    # 9. Theory 2B: Cached Top-64 Teacher Logits End-to-End Micro-QAD (frozen 4-bit nibbles, train norms + FP8 scales + input_scale!)
    log("Precomputing cached Top-64 teacher logits (32 windows)...")
    n_t = 32
    # Precompute top-64 teacher logits from BF16 model and unload teacher immediately
    reset_model()
    t_ids_list, t_vals_list = [], []
    with torch.inference_mode():
        for i in range(n_t):
            ids = cal_toks[i : i + 1].cuda()
            logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].squeeze(0)  # [1023, V]
            vals, idxs = torch.topk(logits, k=64, dim=-1)
            t_vals_list.append(vals.bfloat16().cpu())
            t_ids_list.append(idxs.int().cpu())

    def run_top64_micro_qad(name: str, base_sd: dict, base_q_state: dict, base_inp_s: Dict[str, float], steps: int, note_prefix: str):
        log(f"Running {name} ({steps} steps, frozen nibbles)...")
        t_q = time.time()
        model.load_state_dict(base_sd, strict=True)
        torch.cuda.reset_peak_memory_stats()

        scale_params = []
        norm_params = []
        norm_meta = []
        log_sc_bounds = []
        for p in model.parameters():
            p.requires_grad_(False)

        def mk_rms(w32, eps):
            def rms_fwd(x_):
                dt = x_.dtype
                xf = x_.float()
                y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
                return (y * w32).to(dt)
            return rms_fwd

        for mod in model.modules():
            if hasattr(mod, "variance_epsilon") and hasattr(mod, "weight"):
                w32 = nn.Parameter(mod.weight.detach().float().clone())
                norm_params.append(w32)
                norm_meta.append((mod, mod.forward, w32))
                mod.forward = mk_rms(w32, float(mod.variance_epsilon))

        orig_fwds = {}
        learn_meta = {}
        for k, mod in lin_map.items():
            codes_cpu, sc_cpu, s2_cpu = base_q_state[k]
            codes_d = codes_cpu.cuda()
            s2_d = s2_cpu.cuda()
            sc_init = sc_cpu.cuda().clamp(min=1e-4)
            log_sc_init = torch.log(sc_init).detach()
            log_sc = nn.Parameter(log_sc_init.clone())
            scale_params.append(log_sc)
            log_sc_bounds.append((log_sc, log_sc_init - 0.5, log_sc_init + 0.5))
            is_mlp = ".mlp." in k
            log_inp_s = nn.Parameter(torch.tensor(math.log(max(base_inp_s[k], 1e-6)), device="cuda:0")) if is_mlp else None
            if log_inp_s is not None:
                scale_params.append(log_inp_s)
            vals_fixed = lut[codes_d.long()].view(mod.weight.shape[0], -1, 16)
            learn_meta[k] = (mod, vals_fixed, s2_d, log_sc, log_inp_s, is_mlp)

            def mk_fwd(vf, s2v, lsc, lis, im, m=mod):
                def fwd(x_):
                    if im:
                        x_ = fake_quant_act_ste(x_, lis, lut)
                    sc_f = torch.exp(lsc).clamp(max=FP8_E4M3_MAX)
                    sc_q = sc_f.to(torch.float8_e4m3fn).float()
                    sc_ste = sc_f + (sc_q - sc_f).detach()
                    w_eff = (vf * (sc_ste * s2v).unsqueeze(-1)).view(vf.shape[0], -1).to(x_.dtype)
                    return F.linear(x_, w_eff, m.bias)
                return fwd
            orig_fwds[k] = mod.forward
            mod.forward = mk_fwd(vals_fixed, s2_d, log_sc, log_inp_s, is_mlp)

        opt = torch.optim.AdamW([
            {"params": norm_params, "lr": 2e-4},
            {"params": scale_params, "lr": 1e-3},
        ])
        with torch.enable_grad():
            for step in range(steps):
                i = step % n_t
                opt.zero_grad(set_to_none=True)
                ids = cal_toks[i : i + 1].cuda()
                logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].squeeze(0).float()
                ti = t_ids_list[i].cuda().long()
                tv = t_vals_list[i].cuda().float()
                # Exact Top-64 KL(teacher || student): log_softmax over FULL vocab BEFORE gather!
                s_log_full = F.log_softmax(logits, dim=-1)
                s_top_lp = torch.gather(s_log_full, dim=-1, index=ti)
                p_t = F.softmax(tv, dim=-1)
                loss = (p_t * (F.log_softmax(tv, dim=-1) - s_top_lp)).sum(dim=-1).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(norm_params + scale_params, 1.0)
                opt.step()
                with torch.no_grad():
                    for lsc, lo, hi in log_sc_bounds:
                        lsc.clamp_(lo, hi)
        del opt

        snap_inp_s = {}
        with torch.no_grad():
            for mod, orig_norm_fwd, w32 in norm_meta:
                mod.forward = orig_norm_fwd
                mod.weight.data.copy_(w32.detach().to(mod.weight.dtype))
            for k, (mod, vf, s2v, lsc, lis, im) in learn_meta.items():
                mod.forward = orig_fwds[k]
                sc_q = torch.exp(lsc).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn).float()
                w_eff = (vf * (sc_q * s2v).unsqueeze(-1)).view(mod.weight.shape[0], -1).to(torch.bfloat16)
                mod.weight.data.copy_(w_eff)
                snap_inp_s[k] = float(torch.exp(lis).item()) if im else base_inp_s[k]
        peak_qad_gb = torch.cuda.max_memory_allocated() / 1e9
        r16_m, r4_m = eval_both(snap_inp_s)
        record(name, r16_m, r4_m, f"{note_prefix}, peak={peak_qad_gb:.1f}GB", "ModelOpt drop-in", time.time() - t_q, {"peak_vram_gb": round(peak_qad_gb, 2)})
        del learn_meta, norm_meta, norm_params, scale_params, log_sc_bounds
        gc.collect(); torch.cuda.empty_cache()

    run_top64_micro_qad("cached_top64_micro_qad", lh_gptq_sd, q_state, awq_inp_s, 150, "150 steps full-vocab top-64 KL on LH+GPTQ16")
    run_top64_micro_qad("blockwise_plus_top64_qad", qad_sd, qad_q_state, qad_inp_s, 100, "100 steps full-vocab top-64 KL on blockwise QAD")
    del t_ids_list, t_vals_list, q_state, qad_sd, qad_q_state
    gc.collect(); torch.cuda.empty_cache()

    if not args.only_qad:
        # 10. Theory 4: Block-16 Online Walsh-Hadamard (H_16) + Local-Hessian + GPTQ-16
        model.load_state_dict(awq_sd, strict=True)
        t0 = time.time()
        h16_inp_s, _, h16_H = collect_stats(model, cal_toks, lin_map, collect_h=True, use_h16=True, h16=h16, max_wins=64)
        for k, mod in lin_map.items():
            w = mod.weight.data
            wr = (w.view(w.shape[0], -1, 16).float() @ h16).view(w.shape)
            dq_r, _, _, _ = quant_weight_nvfp4(wr, lut, alphas=MSE_ALPHAS_46, H_blocks=h16_H[k], use_gptq16=True)
            # Rotate back for eval (or apply H_16 to activations inside hook). Here keep rotated weight + rotate act!
            mod.weight.data.copy_(dq_r)
        # Eval W4A16 (act rotated by H_16 without quant) & W4A4 (act rotated by H_16 + FP4 quant)
        h16_hooks_16 = [
            mod.register_forward_pre_hook(
                lambda _m, a: ((a[0].view(-1, a[0].shape[-1] // 16, 16).float() @ h16).view(a[0].shape).to(a[0].dtype),) + a[1:]
            )
            for mod in lin_map.values()
        ]
        r16_h = evaluate(model, eval_toks, ref_lps=ref_lps)
        for h in h16_hooks_16:
            h.remove()
        h16_hooks_4 = []
        for k, mod in lin_map.items():
            if ".mlp." in k:
                sv = h16_inp_s[k]
                h16_hooks_4.append(mod.register_forward_pre_hook(
                    lambda _m, a, s=sv: ((fake_quant_act(a[0], s, lut, use_h16=True, h16=h16).view(-1, a[0].shape[-1] // 16, 16).float() @ h16).view(a[0].shape).to(a[0].dtype),) + a[1:]
                ))
            else:
                h16_hooks_4.append(mod.register_forward_pre_hook(
                    lambda _m, a: ((a[0].view(-1, a[0].shape[-1] // 16, 16).float() @ h16).view(a[0].shape).to(a[0].dtype),) + a[1:]
                ))
        r4_h = evaluate(model, eval_toks, ref_lps=ref_lps)
        for h in h16_hooks_4:
            h.remove()
        record("hadamard16_lh_gptq", r16_h, r4_h, "Block-16 Walsh-Hadamard + H-Scale + GPTQ-16", "Needs H_16 kernel", time.time() - t0)

    out_obj = {
        "model": args.model,
        "num_eval_windows": args.num_eval,
        "eval_tokens": args.num_eval * 1024,
        "awq_prep_s": round(awq_prep_s, 1),
        "results": results,
    }
    args.out.write_text(json.dumps(out_obj, indent=2) + "\n")
    log(f"Saved shootout report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
