#!/usr/bin/env python3
"""Wave 4: Surgical Sub-4-Bit `mlp.down_proj` Offload Sensitivity Audit for Glimmer 1.5.

Evaluates whether compressing ONLY the offloaded `mlp.down_proj` layers to 3-bit or 2-bit
(with optional blockwise Fast Walsh-Hadamard rotation) can break the PCIe wire-transfer
floor on 12-16 GB GPUs without hurting coding/reasoning quality.

Steps:
  1. Per-layer reconstruction error (`cos`, `rel_l2`) for all 52 `mlp.down_proj` matrices
     under `{3bit_gs64, 3bit_gs128, 2bit_gs32, 2bit_gs64}` x `{raw, hadamard}`.
  2. Per-layer end-to-end logit KL-divergence (`KL(p_4bit || p_sub4)`) on real coding
     prompts for the top schemes (`3bit_gs64_had`, `3bit_gs128_had`, `2bit_gs64_had`).
  3. Combined offload test: apply fake-quant ONLY to the `k` least-sensitive `down_proj`
     layers (`k in {36, 40}`), leaving all other `down_proj`, all `gate_up_proj`, all
     attention, `lm_head`, and `embed_tokens` untouched at 4-bit. Measure combined KL,
     top-1 agreement, and optional greedy NLL/continuation check.
  4. Project exact PCIe wire-floor step times on RTX 5080 (57.74 GB/s), RTX 5070 (50 GB/s),
     and RTX 3060 (24 GB/s).

Usage:
  python scripts/analyze_sub4bit_offload.py \
    --target-dir /path/to/Muse-Glimmer-1.5-30B-INT4 \
    --out-dir /path/to/out \
    --prompts-jsonl /path/to/livecodebench_all.jsonl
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
import torch.nn as nn
import torch.nn.functional as F


def _load_target_mod():
    p = pathlib.Path(__file__).with_name("train_dflash_lora_pilot.py")
    spec = importlib.util.spec_from_file_location("train_dflash_lora_pilot", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def fwht_last_dim(x: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    """Orthonormal blockwise Fast Walsh-Hadamard Transform along the last dimension.

    Self-inverse: fwht_last_dim(fwht_last_dim(x, B), B) == x (up to fp rounding).
    """
    orig_shape = x.shape
    d = orig_shape[-1]
    if d % block_size != 0:
        raise ValueError(f"last dim {d} not divisible by block_size {block_size}")
    if block_size & (block_size - 1) != 0:
        raise ValueError(f"block_size {block_size} must be a power of two")
    y = x.reshape(-1, block_size).float()
    h = 1
    while h < block_size:
        y = y.view(-1, block_size // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, block_size)
        h *= 2
    y = y * (1.0 / math.sqrt(block_size))
    return y.reshape(orig_shape).to(x.dtype)


def fake_quant_group_asymmetric(
    w: torch.Tensor,
    *,
    bits: int,
    group_size: int = 64,
    use_hadamard: bool = False,
    had_block: int = 64,
) -> torch.Tensor:
    """Simulate per-group asymmetric uniform quantization (`bits in {2, 3, 4}`)."""
    if bits not in (2, 3, 4):
        raise ValueError(f"unsupported bits={bits}")
    orig_dtype = w.dtype
    orig_shape = w.shape
    in_dim = orig_shape[-1]
    if in_dim % group_size != 0:
        raise ValueError(f"in_dim {in_dim} not divisible by group_size {group_size}")

    wf = w.float()
    if use_hadamard:
        wf = fwht_last_dim(wf, block_size=had_block)

    g = wf.reshape(-1, group_size)
    qmax = float((1 << bits) - 1)
    gmin = g.amin(dim=-1, keepdim=True)
    gmax = g.amax(dim=-1, keepdim=True)
    scale = (gmax - gmin).clamp_min(1e-8) / qmax
    q = torch.round((g - gmin) / scale).clamp(0.0, qmax)
    dq = (q * scale + gmin).reshape(orig_shape)

    if use_hadamard:
        dq = fwht_last_dim(dq, block_size=had_block)
    return dq.to(orig_dtype)


def recon_metrics(w_ref: torch.Tensor, w_hat: torch.Tensor) -> dict[str, float]:
    a = w_ref.float().reshape(-1)
    b = w_hat.float().reshape(-1)
    diff = a - b
    rel_l2 = float(diff.norm() / a.norm().clamp_min(1e-8))
    cos = float(F.cosine_similarity(a[None], b[None]).item())
    return {"cos": round(cos, 6), "rel_l2": round(rel_l2, 6)}


def bytes_per_weight_bits(bits: int, group_size: int, meta_bytes: float = 4.0) -> float:
    """Effective bits/weight including FP16 scale + FP16 zero/min per group."""
    return bits + (meta_bytes * 8.0) / float(group_size)


def project_pcie_wire_ms(
    n_offload: int,
    *,
    bits: int,
    group_size: int,
    base_bytes_mib: float = 71.30,
    base_eff_bits: float = 4.5,
    bw_gb_s: float = 57.74,
) -> dict[str, float]:
    eff_bits = bytes_per_weight_bits(bits, group_size, meta_bytes=4.0)
    ratio = eff_bits / base_eff_bits
    bundle_mib = base_bytes_mib * ratio
    total_gb = (n_offload * bundle_mib * (1024 ** 2)) / 1e9
    wire_ms = (total_gb / bw_gb_s) * 1000.0
    saved_vram_mib = (52 - n_offload) * (base_bytes_mib - bundle_mib)
    return {
        "eff_bits_per_param": round(eff_bits, 3),
        "ratio_vs_4bit": round(ratio, 3),
        "bundle_mib": round(bundle_mib, 2),
        "total_stream_gb": round(total_gb, 3),
        "wire_floor_ms": round(wire_ms, 2),
        "extra_vram_if_resident_mib": round(saved_vram_mib, 1),
    }


def logit_kl_and_top1(logits_ref: torch.Tensor, logits_cand: torch.Tensor) -> dict[str, float]:
    """Mean KL(ref || cand) and greedy top-1 agreement across [B, T, V]."""
    r = logits_ref.float().reshape(-1, logits_ref.shape[-1])
    c = logits_cand.float().reshape(-1, logits_cand.shape[-1])
    log_p = F.log_softmax(r, dim=-1)
    log_q = F.log_softmax(c, dim=-1)
    p = log_p.exp()
    kl = (p * (log_p - log_q)).sum(dim=-1).mean().item()
    max_kl = (p * (log_p - log_q)).sum(dim=-1).max().item()
    top1 = (r.argmax(dim=-1) == c.argmax(dim=-1)).float().mean().item()
    return {"mean_kl": round(float(kl), 6), "max_kl": round(float(max_kl), 6), "top1_agree": round(float(top1), 5)}


class _FixedWeightLinear(nn.Module):
    def __init__(self, w: torch.Tensor):
        super().__init__()
        self.register_buffer("w", w, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(self.w.dtype), self.w)


def _load_prompts(tokenizer, prompts_jsonl: str | None, n_prompts: int, seq_len: int) -> list[torch.Tensor]:
    texts: list[str] = []
    if prompts_jsonl and pathlib.Path(prompts_jsonl).is_file():
        with open(prompts_jsonl, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                txt = row.get("question_content") or row.get("prompt") or row.get("problem_statement") or ""
                if len(txt) > 200:
                    texts.append(txt[:3000])
                if len(texts) >= n_prompts:
                    break
    if not texts:
        texts = [
            "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n"
            "    return quicksort([x for x in arr if x < pivot]) + [x for x in arr if x == pivot] + quicksort([x for x in arr if x > pivot])\n",
            "Write a Python implementation of Dijkstra's shortest path algorithm using heapq with full type annotations and edge case handling.",
        ] * max(1, (n_prompts + 1) // 2)
    seqs = []
    for t in texts[:n_prompts]:
        ids = tokenizer.encode(t, add_special_tokens=True)[:seq_len]
        if len(ids) >= 32:
            seqs.append(torch.tensor([ids], dtype=torch.long))
    return seqs


def run_dry_run(out_dir: pathlib.Path) -> int:
    torch.manual_seed(0)
    w = torch.randn(256, 256, dtype=torch.bfloat16)
    res = {}
    for bits, gs, had in ((3, 64, False), (3, 64, True), (2, 64, False), (2, 64, True)):
        wh = fake_quant_group_asymmetric(w, bits=bits, group_size=gs, use_hadamard=had, had_block=64)
        res[f"b{bits}_gs{gs}_had{int(had)}"] = recon_metrics(w, wh)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dry_run": True,
        "schemes": res,
        "pcie_5080_36d_3bit_gs64": project_pcie_wire_ms(36, bits=3, group_size=64, bw_gb_s=57.74),
        "pcie_5080_36d_2bit_gs64": project_pcie_wire_ms(36, bits=2, group_size=64, bw_gb_s=57.74),
    }
    (out_dir / "sub4bit_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prompts-jsonl", default="")
    ap.add_argument("--n-prompts", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        return run_dry_run(out_dir)

    from transformers import AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[sub4bit] loading target from {args.target_dir} onto {device}...", flush=True)
    mod = _load_target_mod()
    target = mod.MuseGlimmerTargetINT4.from_hf_dir(args.target_dir, device)
    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)
    seqs = [s.to(device) for s in _load_prompts(tokenizer, args.prompts_jsonl, args.n_prompts, args.seq_len)]
    print(f"[sub4bit] loaded target + {len(seqs)} prompts in {time.time() - t0:.1f}s", flush=True)

    # 1. Baseline 4-bit logits (last 64 positions per prompt to keep VRAM tiny)
    @torch.no_grad()
    def eval_logits_tail(tail: int = 64) -> list[torch.Tensor]:
        out = []
        for s in seqs:
            _, h = target.forward_teacher(s)
            out.append(target.softcap_logits(h[:, -tail:, :]).cpu())
        return out

    ref_logits = eval_logits_tail(64)

    # 2. Per-layer reconstruction error across schemes
    schemes = [
        ("b3_gs64_raw", 3, 64, False),
        ("b3_gs64_had", 3, 64, True),
        ("b3_gs128_had", 3, 128, True),
        ("b2_gs64_raw", 2, 64, False),
        ("b2_gs64_had", 2, 64, True),
        ("b2_gs32_had", 2, 32, True),
    ]
    recon_table: dict[str, dict[str, dict[str, float]]] = {name: {} for name, *_ in schemes}
    per_layer_kl: dict[str, dict[str, dict[str, float]]] = {
        "b3_gs64_had": {},
        "b3_gs128_had": {},
        "b2_gs64_had": {},
    }

    kl_seqs = seqs[: min(4, len(seqs))]
    kl_refs = ref_logits[: len(kl_seqs)]

    @torch.no_grad()
    def eval_kl_subset() -> dict[str, float]:
        kls, max_kls, top1s = [], [], []
        for s, ref_l in zip(kl_seqs, kl_refs):
            _, h = target.forward_teacher(s)
            cand_l = target.softcap_logits(h[:, -64:, :]).cpu()
            m = logit_kl_and_top1(ref_l, cand_l)
            kls.append(m["mean_kl"])
            max_kls.append(m["max_kl"])
            top1s.append(m["top1_agree"])
        return {
            "mean_kl": round(sum(kls) / len(kls), 6),
            "max_kl": round(max(max_kls), 6),
            "top1_agree": round(sum(top1s) / len(top1s), 5),
        }

    for i in range(len(target.layers)):
        orig_mod = target.layers[i].down_proj
        w_ref = orig_mod.dequant()
        for name, bits, gs, had in schemes:
            w_hat = fake_quant_group_asymmetric(w_ref, bits=bits, group_size=gs, use_hadamard=had, had_block=gs)
            recon_table[name][str(i)] = recon_metrics(w_ref, w_hat)
            if name in per_layer_kl:
                target.layers[i].down_proj = _FixedWeightLinear(w_hat)
                per_layer_kl[name][str(i)] = eval_kl_subset()
        target.layers[i].down_proj = orig_mod
        del w_ref
        if (i + 1) % 13 == 0 or i == len(target.layers) - 1:
            print(f"[sub4bit] scanned layer {i+1}/52 ({time.time() - t0:.1f}s)", flush=True)

    # 3. Combined offload test on least-sensitive 36 & 40 `down_proj` layers (ranked by b3_gs64_had mean_kl)
    ranked_layers = sorted(range(len(target.layers)), key=lambda idx: per_layer_kl["b3_gs64_had"][str(idx)]["mean_kl"])
    combined: dict[str, Any] = {}
    orig_mods = {i: target.layers[i].down_proj for i in range(len(target.layers))}

    for scheme_name, bits, gs, had in (
        ("b3_gs64_had", 3, 64, True),
        ("b3_gs128_had", 3, 128, True),
        ("b3_gs64_raw", 3, 64, False),
        ("b2_gs64_had", 2, 64, True),
        ("b2_gs32_had", 2, 32, True),
    ):
        for k in (36, 40):
            chosen = ranked_layers[:k]
            for li in chosen:
                w_ref = orig_mods[li].dequant()
                w_hat = fake_quant_group_asymmetric(w_ref, bits=bits, group_size=gs, use_hadamard=had, had_block=gs)
                target.layers[li].down_proj = _FixedWeightLinear(w_hat)
            # Evaluate on ALL prompts
            kls, max_kls, top1s = [], [], []
            for s, ref_l in zip(seqs, ref_logits):
                with torch.no_grad():
                    _, h = target.forward_teacher(s)
                    cand_l = target.softcap_logits(h[:, -64:, :]).cpu()
                m = logit_kl_and_top1(ref_l, cand_l)
                kls.append(m["mean_kl"])
                max_kls.append(m["max_kl"])
                top1s.append(m["top1_agree"])
            for li in chosen:
                target.layers[li].down_proj = orig_mods[li]
            key = f"{scheme_name}_k{k}"
            combined[key] = {
                "layers": chosen,
                "mean_kl": round(sum(kls) / len(kls), 6),
                "max_kl": round(max(max_kls), 6),
                "top1_agree": round(sum(top1s) / len(top1s), 5),
                "gate_kl_lt_002": (sum(kls) / len(kls)) < 0.02,
                "pcie_5080": project_pcie_wire_ms(k, bits=bits, group_size=gs, bw_gb_s=57.74),
                "pcie_5070": project_pcie_wire_ms(k, bits=bits, group_size=gs, bw_gb_s=50.0),
                "pcie_3060": project_pcie_wire_ms(k, bits=bits, group_size=gs, bw_gb_s=24.0),
            }
            print(f"[sub4bit] combined {key}: KL={combined[key]['mean_kl']:.5f} top1={combined[key]['top1_agree']:.4f} 5080_wire={combined[key]['pcie_5080']['wire_floor_ms']:.2f}ms", flush=True)

    # 4. Also summarize average reconstruction error across all 52 layers
    recon_summary = {}
    for name in recon_table:
        vals = list(recon_table[name].values())
        recon_summary[name] = {
            "mean_cos": round(sum(v["cos"] for v in vals) / len(vals), 6),
            "min_cos": round(min(v["cos"] for v in vals), 6),
            "mean_rel_l2": round(sum(v["rel_l2"] for v in vals) / len(vals), 6),
            "max_rel_l2": round(max(v["rel_l2"] for v in vals), 6),
        }

    report = {
        "n_prompts": len(seqs),
        "seq_len": args.seq_len,
        "elapsed_s": round(time.time() - t0, 1),
        "ranked_least_sensitive_layers": ranked_layers,
        "recon_summary": recon_summary,
        "combined": combined,
        "per_layer_kl": per_layer_kl,
        "recon_table": recon_table,
    }
    out_path = out_dir / "sub4bit_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[sub4bit] wrote {out_path} ({time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
