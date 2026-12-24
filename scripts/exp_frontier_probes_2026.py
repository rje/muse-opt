#!/usr/bin/env python3
"""A100 80 GB Go/No-Go Frontier Probes on Real Glimmer 1.5 BF16 Weights.

Runs three training-free accuracy/sparsity probes matching our 16 GB RTX 5080 stack:
  Probe 1 — GRIFFIN (sequence-level flocking) & TEAL (per-token magnitude) SwiGLU
            sparsity across all 52 layers (and specifically the 18/24 offloaded MLPs).
  Probe 2 — XAttention (antidiagonal block=64 scoring) & TidalDecode (cross-layer
            top-K persistence) on Glimmer 1.5's 13 global NoPE layers (3,7,..,51).
  Probe 3 — TurboQuant (random orthogonal rotation + Lloyd-Max 2/3-bit + 1-bit QJL
            residual) vs simulated block-scaled NVFP4 (block=16) on global K/V.

Usage:
  python3 scripts/exp_frontier_probes_2026.py --target-dir /workspace/target_int4 --out-dir /workspace/run/probes
  python3 scripts/exp_frontier_probes_2026.py --dry-run --out-dir /tmp/probe_dry
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

OFFLOAD_18 = {2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47, 49, 51}
OFFLOAD_24 = set(range(2, 50, 2))
GLOBAL_LAYERS = [i for i in range(52) if (i % 4) == 3]  # 3,7,11,..,51 (13 NoPE global layers)

PROBE_TEXTS = [
    (
        "code_lru",
        "You are a senior Python engineer. Review and extend this cache implementation:\n"
        "from collections import OrderedDict\n"
        "class LRUCache:\n"
        "    def __init__(self, cap: int):\n"
        "        self.cap = cap\n        self.d = OrderedDict()\n"
        "    def get(self, k):\n"
        "        if k not in self.d: return -1\n"
        "        self.d.move_to_end(k); return self.d[k]\n"
        "    def put(self, k, v):\n"
        "        if k in self.d: self.d.move_to_end(k)\n"
        "        self.d[k] = v\n"
        "        if len(self.d) > self.cap: self.d.popitem(last=False)\n"
        "Add TTL expiration, hit/miss counters, thread safety, and a unit test suite.\n",
    ),
    (
        "code_cpp",
        "Analyze this lock-free ring buffer and identify memory-ordering bugs:\n"
        "#include <atomic>\n#include <vector>\n"
        "template <typename T> class SpscQueue {\n"
        "  std::vector<T> buf_; std::atomic<size_t> head_{0}, tail_{0};\n"
        "public:\n"
        "  explicit SpscQueue(size_t n) : buf_(n) {}\n"
        "  bool push(const T& v) {\n"
        "    auto t = tail_.load(std::memory_order_relaxed);\n"
        "    auto n = (t + 1) % buf_.size();\n"
        "    if (n == head_.load(std::memory_order_acquire)) return false;\n"
        "    buf_[t] = v;\n"
        "    tail_.store(n, std::memory_order_release);\n"
        "    return true;\n"
        "  }\n"
        "};\nExplain exact C++20 happens-before invariants and false-sharing padding.\n",
    ),
    (
        "math_proof",
        "Solve step by step: Let a_0=1, a_1=1, a_n = a_{n-1} + 2 a_{n-2}. "
        "Derive the closed form, compute a_12, and count distinct tilings of a 2x12 board "
        "using 1x2 dominoes and 2x2 squares. Double-check every arithmetic step carefully.\n",
    ),
]


def _load_sibling(name: str):
    p = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# Standard Gaussian Lloyd-Max centroids (unit variance) for 2-bit and 3-bit TurboQuant.
LLOYD_2BIT = torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104], dtype=torch.float32)
LLOYD_3BIT = torch.tensor([-2.1519, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1519], dtype=torch.float32)
FP4_E2M1 = torch.tensor([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def sim_nvfp4_quant(x: torch.Tensor, block: int = 16) -> torch.Tensor:
    """Simulate block-scaled FP4 E2M1 (NVFP4) quantization along last dim."""
    orig = x.shape
    xf = x.float().reshape(-1, block)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 6.0
    xn = xf / scale
    lut = FP4_E2M1.to(xf.device)
    idx = (xn.unsqueeze(-1) - lut).abs().argmin(dim=-1)
    xq = lut[idx] * scale
    return xq.reshape(orig).to(x.dtype)


def sim_turboquant(x: torch.Tensor, bits: int, rot: torch.Tensor, proj_qjl: torch.Tensor | None = None) -> torch.Tensor:
    """TurboQuant: orthogonal rotation + Gaussian Lloyd-Max + optional 1-bit QJL residual."""
    orig = x.shape
    d = orig[-1]
    xf = x.float().reshape(-1, d)
    norms = xf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    u = xf / norms
    r = u @ rot.T
    # Rotated unit-sphere coordinates follow ~N(0, 1/d).
    scale = 1.0 / math.sqrt(d)
    lut = (LLOYD_2BIT if bits == 2 else LLOYD_3BIT).to(xf.device) * scale
    idx = (r.unsqueeze(-1) - lut).abs().argmin(dim=-1)
    r_hat = lut[idx]
    if proj_qjl is not None:
        res = r - r_hat
        res_norm = res.norm(dim=-1, keepdim=True)
        # Unbiased 1-bit QJL sketch estimator (Zandieh et al. / TurboQuant).
        signs = torch.where((res @ proj_qjl.T) >= 0, 1.0, -1.0)
        qjl_scale = math.sqrt(math.pi / 2.0) / float(proj_qjl.shape[0])
        res_hat = res_norm * qjl_scale * (signs @ proj_qjl)
        r_hat = r_hat + res_hat
    x_hat = (r_hat @ rot) * norms
    return x_hat.reshape(orig).to(x.dtype)


def _kl_and_top1(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> dict[str, float]:
    r = ref_logits.float()
    c = cand_logits.float()
    top1 = (r.argmax(dim=-1) == c.argmax(dim=-1)).float().mean().item()
    lp_r = F.log_softmax(r, dim=-1)
    lp_c = F.log_softmax(c, dim=-1)
    kl = (lp_r.exp() * (lp_r - lp_c)).sum(dim=-1).mean().item()
    return {"top1_agree_pct": round(top1 * 100.0, 2), "mean_kl": round(kl, 5)}


def _build_synthetic_long_prompt(tokenizer, target_tokens: int) -> tuple[torch.Tensor, str]:
    needle = "CANONICAL_BUILD_KEY_94827"
    chunk = (
        "def process_record(item: dict) -> dict:\n"
        "    total = sum(v for v in item.values() if isinstance(v, int))\n"
        "    return {'id': item.get('id', 0), 'total': total, 'valid': total >= 0}\n\n"
    )
    est_chunks = max(40, target_tokens // 48)
    parts = [chunk] * est_chunks
    parts[est_chunks // 3] = f"# IMPORTANT CONSTANT: BUILD_KEY = '{needle}'\n" + parts[est_chunks // 3]
    text = "".join(parts) + "\nWhat is the exact value of BUILD_KEY mentioned earlier?"
    ids = tokenizer.encode(text, return_tensors="pt")
    if ids.shape[1] > target_tokens:
        ids = torch.cat([ids[:, : target_tokens - 64], ids[:, -64:]], dim=1)
    return ids, needle


def _eval_prefill_logits(target, ids: torch.Tensor, mlp_fn=None) -> tuple[torch.Tensor, float]:
    """Run forward_full optionally replacing layer._mlp via mlp_fn(layer, x)."""
    orig_mlps = {}
    if mlp_fn is not None:
        for i, layer in enumerate(target.layers):
            orig_mlps[i] = layer._mlp
            layer._mlp = (lambda l: lambda x: mlp_fn(l, x))(layer)
    try:
        with torch.no_grad():
            _, h_out = target.forward_teacher(ids)
            logits = target.softcap_logits(h_out)
            # Next-token NLL over the sequence
            shift_l = logits[:, :-1, :].float()
            shift_y = ids[:, 1:]
            nll = F.cross_entropy(shift_l.reshape(-1, shift_l.size(-1)), shift_y.reshape(-1)).item()
            return logits[:, -64:, :].detach().cpu(), float(math.exp(min(nll, 20.0)))
    finally:
        for i, fn in orig_mlps.items():
            target.layers[i]._mlp = fn


def probe_swiglu_sparsity(target, tokenizer, device: torch.device) -> dict[str, Any]:
    """Probe 1: GRIFFIN sequence-level flocking & TEAL per-token magnitude pruning."""
    print('[probes] {"step": 30, "stage": "probe1_swiglu_sparsity"}', flush=True)
    seqs = []
    for name, txt in PROBE_TEXTS:
        ids = tokenizer.encode(txt, return_tensors="pt").to(device)
        seqs.append((name, ids))

    ref_logits, ref_ppls = [], []
    for _, ids in seqs:
        lg, ppl = _eval_prefill_logits(target, ids)
        ref_logits.append(lg)
        ref_ppls.append(ppl)
    ref_ppl = sum(ref_ppls) / len(ref_ppls)

    results: dict[str, Any] = {"ref_ppl": round(ref_ppl, 4), "teal": {}, "griffin": {}}

    # TEAL per-token magnitude pruning (model-wide and offload-24 only)
    for scope_name, layer_set in [("all52", set(range(52))), ("offload24", OFFLOAD_24)]:
        results["teal"][scope_name] = {}
        for sparsity in (0.30, 0.40, 0.50, 0.60):
            keep_frac = 1.0 - sparsity

            def teal_mlp(layer, x):
                h = layer._rms(x, layer.pre_ffn_norm, 1e-5)
                g = layer.gate_proj(h).float()
                u = layer.up_proj(h).float()
                act = g * torch.sigmoid(g) * u
                if layer.idx in layer_set:
                    k = max(1, int(round(act.shape[-1] * keep_frac)))
                    thresh = torch.kthvalue(act.abs(), act.shape[-1] - k, dim=-1, keepdim=True).values
                    act = torch.where(act.abs() > thresh, act, torch.zeros_like(act))
                return layer.down_proj(act.to(torch.bfloat16))

            top1s, kls, ppls = [], [], []
            for (nm, ids), r_lg in zip(seqs, ref_logits):
                c_lg, ppl = _eval_prefill_logits(target, ids, mlp_fn=teal_mlp)
                m = _kl_and_top1(r_lg, c_lg)
                top1s.append(m["top1_agree_pct"])
                kls.append(m["mean_kl"])
                ppls.append(ppl)
            row = {
                "ppl": round(sum(ppls) / len(ppls), 4),
                "ppl_delta_pct": round((sum(ppls) / len(ppls) / ref_ppl - 1.0) * 100.0, 2),
                "top1_agree_pct": round(sum(top1s) / len(top1s), 2),
                "mean_kl": round(sum(kls) / len(kls), 5),
            }
            results["teal"][scope_name][f"sp{int(sparsity*100)}"] = row
            print(f"[TEAL {scope_name} sp={int(sparsity*100)}%] {row}", flush=True)

    # GRIFFIN sequence-level flocking: select top-K channels from prompt prefix ONLY (first 75% of tokens),
    # then apply fixed channel mask to the trailing 25% ("decode") tokens.
    for scope_name, layer_set in [("all52", set(range(52))), ("offload24", OFFLOAD_24)]:
        results["griffin"][scope_name] = {}
        for keep_frac in (0.70, 0.60, 0.50):
            top1s, kls, ppls = [], [], []
            for (_, ids), r_lg in zip(seqs, ref_logits):
                split = max(16, int(ids.shape[1] * 0.75))
                masks: dict[int, torch.Tensor] = {}

                def griffin_mlp(layer, x):
                    h = layer._rms(x, layer.pre_ffn_norm, 1e-5)
                    g = layer.gate_proj(h).float()
                    u = layer.up_proj(h).float()
                    act = g * torch.sigmoid(g) * u
                    if layer.idx in layer_set and act.shape[1] > split:
                        if layer.idx not in masks:
                            score = act[:, :split, :].float().norm(dim=1)[0]  # [ffn_dim]
                            k = max(1, int(round(score.shape[0] * keep_frac)))
                            top_idx = torch.topk(score, k).indices
                            m = torch.zeros_like(score)
                            m[top_idx] = 1.0
                            masks[layer.idx] = m
                        act = act.clone()
                        act[:, split:, :] = act[:, split:, :] * masks[layer.idx].view(1, 1, -1)
                    return layer.down_proj(act.to(torch.bfloat16))

                c_lg, ppl = _eval_prefill_logits(target, ids, mlp_fn=griffin_mlp)
                # Compare only the masked trailing tokens!
                tail_n = min(64, max(1, ids.shape[1] - split))
                m = _kl_and_top1(r_lg[:, -tail_n:, :], c_lg[:, -tail_n:, :])
                top1s.append(m["top1_agree_pct"])
                kls.append(m["mean_kl"])
                ppls.append(ppl)
            row = {
                "ppl": round(sum(ppls) / len(ppls), 4),
                "ppl_delta_pct": round((sum(ppls) / len(ppls) / ref_ppl - 1.0) * 100.0, 2),
                "top1_agree_pct": round(sum(top1s) / len(top1s), 2),
                "mean_kl": round(sum(kls) / len(kls), 5),
            }
            results["griffin"][scope_name][f"keep{int(keep_frac*100)}"] = row
            print(f"[GRIFFIN {scope_name} keep={int(keep_frac*100)}%] {row}", flush=True)
    return results


def probe_attention_and_turboquant(target, tokenizer, device: torch.device, seq_len: int = 8192) -> dict[str, Any]:
    """Probes 2 & 3: XAttention + TidalDecode + TurboQuant on Glimmer's 13 global NoPE layers."""
    print('[probes] {"step": 60, "stage": "probe2_3_global_attn_and_turboquant"}', flush=True)
    ids, needle = _build_synthetic_long_prompt(tokenizer, seq_len)
    ids = ids.to(device)
    t_len = ids.shape[1]

    captured: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    orig_forwards = {}
    for li in GLOBAL_LAYERS:
        attn = target.layers[li].attn
        orig_forwards[li] = attn.forward_full

        def make_hook(idx, orig_fn):
            def wrapped(h, cos, sin, mask):
                q, k, v, g = orig_fn.__self__._proj_qkvg(h)
                # Store tail Q (last 64 tokens) and full K/V on CPU float16 to avoid VRAM bloat.
                captured[idx] = (
                    q[:, :, -64:, :].detach().cpu(),
                    k.detach().cpu(),
                    v.detach().cpu(),
                )
                return orig_fn(h, cos, sin, mask)
            return wrapped

        attn.forward_full = make_hook(li, orig_forwards[li])
    try:
        with torch.no_grad():
            _ = target.forward_teacher(ids)
    finally:
        for li, fn in orig_forwards.items():
            target.layers[li].attn.forward_full = fn

    # Causal mask for the last 64 query rows (positions t_len-64 .. t_len-1).
    q_pos = torch.arange(t_len - 64, t_len, device=device)[:, None]
    k_pos = torch.arange(t_len, device=device)[None, :]
    causal_future = (k_pos > q_pos).view(1, 1, 64, t_len)

    # --- Probe 2a: TidalDecode cross-layer top-K overlap & mass coverage ---
    tidal_rows = {}
    top_sets: dict[int, dict[int, torch.Tensor]] = {}
    scale = 1.0 / math.sqrt(128)
    for k_sel in (256, 512, 1024, 2048):
        eff_k = min(k_sel, t_len)
        top_sets[k_sel] = {}
        overlaps, coverages, cos_sims = [], [], []
        prev_idx = None
        for li in GLOBAL_LAYERS:
            q, k, v = [t.to(device).float() for t in captured[li]]
            # GQA 32->2: repeat KV
            k_rep = k.repeat_interleave(16, dim=1)
            v_rep = v.repeat_interleave(16, dim=1)
            scores = (torch.matmul(q, k_rep.transpose(-1, -2)) * scale).masked_fill(causal_future, -1e9)  # [1,32,64,T]
            probs = F.softmax(scores, dim=-1)
            ref_out = torch.matmul(probs, v_rep)  # [1,32,64,128]
            # Per-KV-head importance across all 16 Q heads & 64 query rows
            imp = probs.view(1, 2, 16, 64, t_len).sum(dim=(2, 3))  # [1,2,T]
            cur_idx = torch.topk(imp, eff_k, dim=-1).indices  # [1,2,eff_k]
            top_sets[k_sel][li] = cur_idx
            if prev_idx is not None:
                # Re-use prev global layer's indices on current global layer!
                mask = torch.zeros((1, 2, 1, 1, t_len), device=device, dtype=torch.bool)
                mask.scatter_(-1, prev_idx[:, :, None, None, :], True)
                cov = (probs.view(1, 2, 16, 64, t_len) * mask).sum(dim=-1).mean().item()
                coverages.append(cov)
                # Sparse attention output using prev layer's indices
                m_flat = mask.repeat_interleave(16, dim=1).view(1, 32, 1, t_len)
                sp_scores = scores.masked_fill(~m_flat, -1e9)
                sp_out = torch.matmul(F.softmax(sp_scores, dim=-1), v_rep)
                cos = F.cosine_similarity(ref_out.reshape(-1, 128), sp_out.reshape(-1, 128), dim=-1).mean().item()
                cos_sims.append(cos)
                # Jaccard overlap
                inter = 0.0
                for hh in range(2):
                    s1 = set(prev_idx[0, hh].tolist())
                    s2 = set(cur_idx[0, hh].tolist())
                    inter += len(s1 & s2) / max(1, len(s1 | s2))
                overlaps.append(inter / 2.0)
            prev_idx = cur_idx
        tidal_rows[f"top{k_sel}"] = {
            "pct_of_ctx": round(eff_k / t_len * 100.0, 2),
            "jaccard_adj_global": round(sum(overlaps) / len(overlaps), 4),
            "mass_retained_pct": round(sum(coverages) / len(coverages) * 100.0, 2),
            "attn_out_cosine": round(sum(cos_sims) / len(cos_sims), 5),
        }
        print(f"[TidalDecode top={k_sel}] {tidal_rows[f'top{k_sel}']}", flush=True)

    # --- Probe 2b: XAttention antidiagonal block-64 scoring ---
    xattn_rows = {}
    bs = 64
    n_blocks = t_len // bs
    if n_blocks >= 8:
        for sparsity in (0.50, 0.75, 0.85):
            n_keep = max(1, int(round(n_blocks * (1.0 - sparsity))))
            mass_kept, cos_list = [], []
            for li in GLOBAL_LAYERS[::2]:
                q, k, v = [t.to(device).float() for t in captured[li]]
                k_t = k[:, :, : n_blocks * bs, :].repeat_interleave(16, dim=1)
                v_t = v[:, :, : n_blocks * bs, :].repeat_interleave(16, dim=1)
                causal_blk = causal_future[:, :, :, : n_blocks * bs]
                scores = (torch.matmul(q, k_t.transpose(-1, -2)) * scale).masked_fill(causal_blk, -1e9)  # [1,32,64,n_blocks*64]
                probs = F.softmax(scores, dim=-1)
                ref_out = torch.matmul(probs, v_t)
                # XAttention antidiagonal score per 64x64 block (stride=8 subsample inside block).
                sb = probs.view(1, 32, bs, n_blocks, bs)
                idx_r = torch.arange(0, bs, 8, device=device)
                anti = sb[:, :, idx_r, :, bs - 1 - idx_r].sum(dim=2).mean(dim=1)  # [1, n_blocks]
                keep_blk = torch.topk(anti, n_keep, dim=-1).indices[0]
                bmask = torch.zeros((n_blocks,), device=device, dtype=torch.bool)
                bmask[keep_blk] = True
                tmask = bmask.repeat_interleave(bs).view(1, 1, 1, n_blocks * bs)
                mass_kept.append((probs * tmask).sum(dim=-1).mean().item())
                sp_out = torch.matmul(F.softmax(scores.masked_fill(~tmask, -1e9), dim=-1), v_t)
                cos_list.append(F.cosine_similarity(ref_out.reshape(-1, 128), sp_out.reshape(-1, 128), dim=-1).mean().item())
            xattn_rows[f"sp{int(sparsity*100)}"] = {
                "n_keep_blocks": n_keep,
                "n_total_blocks": n_blocks,
                "mass_retained_pct": round(sum(mass_kept) / len(mass_kept) * 100.0, 2),
                "attn_out_cosine": round(sum(cos_list) / len(cos_list), 5),
            }
            print(f"[XAttention sp={int(sparsity*100)}%] {xattn_rows[f'sp{int(sparsity*100)}']}", flush=True)

    # --- Probe 3: TurboQuant 3-bit / 2-bit+QJL vs NVFP4 (block=16) on global K/V ---
    gen = torch.Generator(device=device).manual_seed(42)
    q_mat, _ = torch.linalg.qr(torch.randn((128, 128), generator=gen, device=device, dtype=torch.float32))
    proj_qjl = torch.randn((128, 128), generator=gen, device=device, dtype=torch.float32)

    tq_specs = [
        ("nvfp4_b16", lambda t: sim_nvfp4_quant(t, block=16)),
        ("turboq_3bit", lambda t: sim_turboquant(t, 3, q_mat, None)),
        ("turboq_2bit", lambda t: sim_turboquant(t, 2, q_mat, None)),
        ("turboq_2bit_qjl", lambda t: sim_turboquant(t, 2, q_mat, proj_qjl)),
    ]
    tq_rows: dict[str, Any] = {}
    for label, qfn in tq_specs:
        k_rel_errs, out_cos, out_mse = [], [], []
        for li in GLOBAL_LAYERS[::2]:
            q, k, v = [t.to(device).float() for t in captured[li]]
            kq = qfn(k.to(torch.bfloat16)).float()
            vq = qfn(v.to(torch.bfloat16)).float()
            k_rep = k.repeat_interleave(16, dim=1)
            v_rep = v.repeat_interleave(16, dim=1)
            kq_rep = kq.repeat_interleave(16, dim=1)
            vq_rep = vq.repeat_interleave(16, dim=1)
            s_ref = (torch.matmul(q, k_rep.transpose(-1, -2)) * scale).masked_fill(causal_future, -1e9)
            s_q = (torch.matmul(q, kq_rep.transpose(-1, -2)) * scale).masked_fill(causal_future, -1e9)
            rel_e = ((s_ref - s_q).norm() / s_ref.norm().clamp(min=1e-8)).item()
            o_ref = torch.matmul(F.softmax(s_ref, dim=-1), v_rep)
            o_q = torch.matmul(F.softmax(s_q, dim=-1), vq_rep)
            k_rel_errs.append(rel_e)
            out_cos.append(F.cosine_similarity(o_ref.reshape(-1, 128), o_q.reshape(-1, 128), dim=-1).mean().item())
            out_mse.append(F.mse_loss(o_ref, o_q).item())
        tq_rows[label] = {
            "qk_rel_err": round(sum(k_rel_errs) / len(k_rel_errs), 5),
            "attn_out_cosine": round(sum(out_cos) / len(out_cos), 5),
            "attn_out_mse": round(sum(out_mse) / len(out_mse), 6),
        }
        print(f"[TurboQuant {label}] {tq_rows[label]}", flush=True)

    return {
        "seq_len": t_len,
        "global_layers": GLOBAL_LAYERS,
        "needle": needle,
        "tidal_decode": tidal_rows,
        "xattention_block64": xattn_rows,
        "turboquant_vs_nvfp4": tq_rows,
    }


def run_dry_run(out_dir: pathlib.Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    x = torch.randn((1, 2, 128, 128), dtype=torch.float32)
    q, _ = torch.linalg.qr(torch.randn((128, 128)))
    p = torch.randn((128, 128))
    nv = sim_nvfp4_quant(x)
    tq3 = sim_turboquant(x, 3, q)
    tq2 = sim_turboquant(x, 2, q, p)
    res = {
        "dry_run": True,
        "nvfp4_cos": round(F.cosine_similarity(x.flatten(), nv.flatten(), dim=0).item(), 4),
        "tq3_cos": round(F.cosine_similarity(x.flatten(), tq3.flatten(), dim=0).item(), 4),
        "tq2_qjl_cos": round(F.cosine_similarity(x.flatten(), tq2.flatten(), dim=0).item(), 4),
    }
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    if args.dry_run:
        return run_dry_run(out_dir)

    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda")
    print('[probes] {"step": 20, "stage": "load_target"}', flush=True)
    pilot = _load_sibling("train_dflash_lora_pilot")
    bf16_mod = _load_sibling("exp_bf16_pass1_showdown")
    target = pilot.MuseGlimmerTargetINT4.from_hf_dir(args.target_dir, device)
    bf16_mod.unpack_target_to_bf16(target)
    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)
    vram_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[probes] loaded Glimmer 1.5 BF16 in {time.time() - t0:.1f}s | VRAM={vram_gib:.2f} GiB", flush=True)

    probe1 = probe_swiglu_sparsity(target, tokenizer, device)
    torch.cuda.empty_cache()
    probe23 = probe_attention_and_turboquant(target, tokenizer, device, seq_len=args.seq_len)

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "vram_gib": round(vram_gib, 2),
        "probe1_swiglu_sparsity": probe1,
        "probe2_3_global_attn_and_turboquant": probe23,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print('[probes] {"step": 95, "stage": "wrote_summary"}', flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
