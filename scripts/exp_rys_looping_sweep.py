#!/usr/bin/env python3
"""Wave 3: Zero-Shot Mid-Layer Looping ("Repeat Your Self" / RYS) + Damped Residual Sweep.

Tests whether repeating a contiguous middle block `[start, end)` of Glimmer 1.5's 52 dense
layers twice at inference time (with SEPARATE pass-1 and pass-2 virtual KV cache slots)
improves coding perplexity/accuracy before investing in LoopRes/LoopUS LoRA stabilization
or ExecuTorch unrolled export.

Features:
  - Separate pass-2 virtual KV cache (`layer_idx -> pass2_kv[layer_idx - start]`), so pass 2
    never overwrites pass 1's K/V states.
  - Damped loop residual: `x_out = x_in + alpha * (block(x_in) - x_in)` (`alpha in (0, 1]`)
    plus optional RMS norm re-anchoring (`norm_match=True`) to prevent hidden-state norm drift.
  - DFlash-2 tap-layer diagnostics (`TARGET_LAYER_IDS = (1, 13, 25, 37, 49)`): cosine similarity
    and norm ratio vs unlooped baseline.
  - Stage 3A: fast teacher-forced NLL + tap-drift screen across 12 windows + damped alphas.
  - Stage 3B: greedy generation check on real hard coding prompts for top non-collapsed configs.

Usage:
  python scripts/exp_rys_looping_sweep.py \
    --target-dir /path/to/Muse-Glimmer-1.5-30B-INT4 \
    --out-dir /path/to/out \
    --prompts-jsonl /path/to/probe.jsonl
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

DEFAULT_WINDOWS = [
    (12, 20), (16, 24), (18, 26), (20, 28),
    (22, 30), (24, 32), (26, 34), (28, 36),
    (14, 26), (16, 28), (20, 32), (24, 36),
]


def _load_target_mod():
    p = pathlib.Path(__file__).with_name("train_dflash_lora_pilot.py")
    spec = importlib.util.spec_from_file_location("train_dflash_lora_pilot", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def apply_loop_residual(
    h_in: torch.Tensor,
    h_loop: torch.Tensor,
    *,
    alpha: float = 1.0,
    norm_match: bool = False,
) -> torch.Tensor:
    """Combine pre-loop `h_in` with pass-2 output `h_loop` via damped residual + optional RMS match."""
    if alpha == 0.0:
        return h_in
    out = h_in.float() + float(alpha) * (h_loop.float() - h_in.float())
    if norm_match:
        rms_in = h_in.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        rms_out = out.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        out = out * (rms_in / rms_out)
    return out.to(h_in.dtype)


@torch.no_grad()
def forward_teacher_looped(
    target,
    tokens: torch.Tensor,
    *,
    loop_window: tuple[int, int] | None = None,
    alpha: float = 1.0,
    norm_match: bool = False,
    tap_ids: tuple[int, ...] = (1, 13, 25, 37, 49),
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Full-sequence teacher forward with optional mid-layer loop `[start, end)`."""
    t = tokens.shape[1]
    pos = torch.arange(t, device=tokens.device, dtype=torch.long)
    cos, sin = target._rope(pos)
    swa, glob = target._masks(pos, t)
    x = target.embed_text(tokens)
    taps: dict[int, torch.Tensor] = {}
    tap_set = set(tap_ids)
    n_layers = len(target.layers)
    do_loop = loop_window is not None and alpha != 0.0
    start, end = loop_window if do_loop else (-1, -1)

    for i in range(n_layers):
        x = target.layers[i].forward_full(x, cos, sin, swa, glob)
        if i in tap_set:
            taps[i] = x
        if do_loop and i == end - 1:
            h_in = x
            x_loop = h_in
            for j in range(start, end):
                x_loop = target.layers[j].forward_full(x_loop, cos, sin, swa, glob)
            x = apply_loop_residual(h_in, x_loop, alpha=alpha, norm_match=norm_match)
            # Update tap if end-1 was a tap layer (post-loop representation)
            if (end - 1) in tap_set:
                taps[end - 1] = x

    h_out = F.rms_norm(x.float(), (x.shape[-1],), target.output_norm, 1e-5).to(torch.bfloat16)
    return taps, h_out


@torch.no_grad()
def alloc_looped_kv_cache(target, max_len: int, device: torch.device, loop_window: tuple[int, int] | None):
    """Allocate pass-1 KV slots [0..N-1] plus separate pass-2 virtual KV slots."""
    base_kv = target.alloc_kv_cache(max_len, device)
    if loop_window is None:
        return base_kv, []
    start, end = loop_window
    pass2_kv = [
        (
            torch.empty((1, 2, max_len, 128), dtype=torch.bfloat16, device=device),
            torch.empty((1, 2, max_len, 128), dtype=torch.bfloat16, device=device),
        )
        for _ in range(end - start)
    ]
    return base_kv, pass2_kv


@torch.no_grad()
def forward_step_kv_looped(
    target,
    tokens: torch.Tensor,
    pos_offset: int,
    base_kv: list[tuple[torch.Tensor, torch.Tensor]],
    pass2_kv: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    loop_window: tuple[int, int] | None = None,
    alpha: float = 1.0,
    norm_match: bool = False,
) -> torch.Tensor:
    """Single prefill/decode step with isolated pass-2 virtual KV cache."""
    t = tokens.shape[1]
    pos = torch.arange(pos_offset, pos_offset + t, device=tokens.device, dtype=torch.long)
    cos, sin = target._rope(pos)
    swa, glob = target._masks(pos, pos_offset + t)
    x = target.embed_text(tokens)
    do_loop = loop_window is not None and alpha != 0.0 and len(pass2_kv) > 0
    start, end = loop_window if do_loop else (-1, -1)

    for i, layer in enumerate(target.layers):
        k_c, v_c = base_kv[i]
        x = layer.forward_kv(x, cos, sin, swa, glob, pos_offset, k_c, v_c)
        if do_loop and i == end - 1:
            h_in = x
            x_loop = h_in
            for offset, j in enumerate(range(start, end)):
                k2, v2 = pass2_kv[offset]
                x_loop = target.layers[j].forward_kv(x_loop, cos, sin, swa, glob, pos_offset, k2, v2)
            x = apply_loop_residual(h_in, x_loop, alpha=alpha, norm_match=norm_match)

    return F.rms_norm(x.float(), (x.shape[-1],), target.output_norm, 1e-5).to(torch.bfloat16)


@torch.no_grad()
def greedy_generate_looped(
    target,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 256,
    loop_window: tuple[int, int] | None = None,
    alpha: float = 1.0,
    norm_match: bool = False,
    eos_ids: tuple[int, ...] = (200001, 200008),
) -> list[int]:
    device = target.lm_head_w.device
    max_len = len(prompt_ids) + max_new_tokens + 4
    base_kv, pass2_kv = alloc_looped_kv_cache(target, max_len, device, loop_window if alpha != 0.0 else None)

    p = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    h = forward_step_kv_looped(
        target, p, 0, base_kv, pass2_kv, loop_window=loop_window, alpha=alpha, norm_match=norm_match
    )
    next_tok = int(target.softcap_logits(h[:, -1:, :]).argmax(dim=-1).item())
    out = [next_tok]
    pos = len(prompt_ids)
    for _ in range(max_new_tokens - 1):
        if next_tok in eos_ids:
            break
        t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        h = forward_step_kv_looped(
            target, t, pos, base_kv, pass2_kv, loop_window=loop_window, alpha=alpha, norm_match=norm_match
        )
        pos += 1
        next_tok = int(target.softcap_logits(h[:, -1:, :]).argmax(dim=-1).item())
        out.append(next_tok)
    return out


def compute_nll(target, seqs: list[torch.Tensor], **loop_kw) -> dict[str, Any]:
    total_nll = 0.0
    total_toks = 0
    total_top1 = 0
    all_taps: list[dict[int, torch.Tensor]] = []
    for s in seqs:
        taps, h = forward_teacher_looped(target, s, **loop_kw)
        # Shift next-token prediction over last min(T-1, 128) tokens to keep memory small
        n_eval = min(s.shape[1] - 1, 128)
        h_pred = h[:, -(n_eval + 1) : -1, :]
        y = s[:, -n_eval:]
        logits = target.softcap_logits(h_pred)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_toks += int(y.numel())
        total_top1 += int((logits.argmax(dim=-1) == y).sum().item())
        all_taps.append({k: v[:, -n_eval:, :].detach() for k, v in taps.items()})
    return {
        "nll": round(total_nll / max(total_toks, 1), 5),
        "ppl": round(math.exp(min(20.0, total_nll / max(total_toks, 1))), 4),
        "top1": round(total_top1 / max(total_toks, 1), 5),
        "taps": all_taps,
    }


def _tap_drift(ref_taps: list[dict[int, torch.Tensor]], cand_taps: list[dict[int, torch.Tensor]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    if not ref_taps:
        return out
    for tid in sorted(ref_taps[0].keys()):
        coss, ratios = [], []
        for rt, ct in zip(ref_taps, cand_taps):
            a = rt[tid].float().reshape(-1, rt[tid].shape[-1])
            b = ct[tid].float().reshape(-1, ct[tid].shape[-1])
            coss.append(float(F.cosine_similarity(a, b, dim=-1).mean().item()))
            ratios.append(float((b.norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-6)).mean().item()))
        out[str(tid)] = {
            "cos": round(sum(coss) / len(coss), 5),
            "norm_ratio": round(sum(ratios) / len(ratios), 4),
        }
    return out


def run_dry_run(out_dir: pathlib.Path) -> int:
    torch.manual_seed(0)
    h_in = torch.randn(1, 8, 32)
    h_loop = h_in + 0.5 * torch.randn_like(h_in)
    assert torch.allclose(apply_loop_residual(h_in, h_loop, alpha=0.0), h_in)
    y = apply_loop_residual(h_in, h_loop, alpha=0.5, norm_match=True)
    rms_in = h_in.pow(2).mean(dim=-1).sqrt()
    rms_y = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms_in, rms_y, atol=1e-4)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"dry_run": True, "alpha0_exact": True, "norm_match_ok": True}
    (out_dir / "rys_looping_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prompts-jsonl", default="")
    ap.add_argument("--n-prompts", type=int, default=12)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--gen-tokens", type=int, default=192)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        return run_dry_run(out_dir)

    from transformers import AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[rys] loading target from {args.target_dir} onto {device}...", flush=True)
    mod = _load_target_mod()
    target = mod.MuseGlimmerTargetINT4.from_hf_dir(args.target_dir, device)
    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)

    # Load real coding/problem texts for NLL screening
    texts: list[str] = []
    if args.prompts_jsonl and pathlib.Path(args.prompts_jsonl).is_file():
        with open(args.prompts_jsonl, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                txt = row.get("question_content") or row.get("prompt") or ""
                if len(txt) > 150:
                    texts.append(txt[:3000])
                if len(texts) >= args.n_prompts:
                    break
    if not texts:
        texts = [
            "def dijkstra(graph, start):\n    import heapq\n    dist = {start: 0}\n    pq = [(0, start)]\n"
            "    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')): continue\n"
            "        for v, w in graph.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n"
            "                dist[v] = nd; heapq.heappush(pq, (nd, v))\n    return dist\n"
        ] * args.n_prompts
    seqs = []
    for txt in texts[: args.n_prompts]:
        ids = tokenizer.encode(txt, add_special_tokens=True)[: args.seq_len]
        if len(ids) >= 64:
            seqs.append(torch.tensor([ids], dtype=torch.long, device=device))
    print(f"[rys] ready: {len(seqs)} seqs in {time.time() - t0:.1f}s", flush=True)

    # 1. Baseline (no loop)
    base_res = compute_nll(target, seqs, loop_window=None, alpha=0.0)
    ref_taps = base_res.pop("taps")
    print(f"[rys] BASELINE nll={base_res['nll']:.5f} ppl={base_res['ppl']:.4f} top1={base_res['top1']:.5f}", flush=True)

    # 2. Stage 3A: 12 windows at alpha=1.0 (full RYS)
    window_results: list[dict[str, Any]] = []
    for w in DEFAULT_WINDOWS:
        r = compute_nll(target, seqs, loop_window=w, alpha=1.0, norm_match=False)
        taps = r.pop("taps")
        drift = _tap_drift(ref_taps, taps)
        entry = {
            "window": list(w),
            "alpha": 1.0,
            "norm_match": False,
            **r,
            "delta_nll": round(r["nll"] - base_res["nll"], 5),
            "tap_drift": drift,
        }
        window_results.append(entry)
        print(f"[rys] w={w} a=1.0 nll={r['nll']:.5f} (d={entry['delta_nll']:+.5f}) top1={r['top1']:.5f} tap49_cos={drift.get('49',{}).get('cos')}", flush=True)

    # 3. Damped-residual + RMS norm-match sweep on top-4 least-degrading windows
    top4 = sorted(window_results, key=lambda e: e["nll"])[:4]
    damped_results: list[dict[str, Any]] = []
    for e in top4:
        w = tuple(e["window"])
        for alpha in (0.15, 0.25, 0.5, 0.75):
            for nm in (False, True):
                r = compute_nll(target, seqs, loop_window=w, alpha=alpha, norm_match=nm)
                taps = r.pop("taps")
                drift = _tap_drift(ref_taps, taps)
                de = {
                    "window": list(w),
                    "alpha": alpha,
                    "norm_match": nm,
                    **r,
                    "delta_nll": round(r["nll"] - base_res["nll"], 5),
                    "tap_drift": drift,
                }
                damped_results.append(de)
                print(f"[rys] w={w} a={alpha} nm={int(nm)} nll={r['nll']:.5f} (d={de['delta_nll']:+.5f}) top1={r['top1']:.5f} tap49_cos={drift.get('49',{}).get('cos')}", flush=True)

    # 4. Also test full-loop (12, 20) / (20, 28) / (24, 32) at alpha=1.0 WITH norm_match=True
    nm_full_results: list[dict[str, Any]] = []
    for w in ((12, 20), (20, 28), (24, 32), (28, 36)):
        r = compute_nll(target, seqs, loop_window=w, alpha=1.0, norm_match=True)
        taps = r.pop("taps")
        drift = _tap_drift(ref_taps, taps)
        ne = {
            "window": list(w),
            "alpha": 1.0,
            "norm_match": True,
            **r,
            "delta_nll": round(r["nll"] - base_res["nll"], 5),
            "tap_drift": drift,
        }
        nm_full_results.append(ne)
        print(f"[rys] w={w} a=1.0 nm=1 nll={r['nll']:.5f} (d={ne['delta_nll']:+.5f}) top1={r['top1']:.5f}", flush=True)

    # 5. Stage 3B: Qualitative greedy generation check on top-3 overall looped configs vs baseline
    all_cands = sorted(window_results + damped_results + nm_full_results, key=lambda e: e["nll"])
    top_gen_cands = [
        {"name": "baseline", "window": None, "alpha": 0.0, "norm_match": False},
    ]
    seen_k = set()
    for e in all_cands:
        key = (tuple(e["window"]), e["alpha"], e["norm_match"])
        if key in seen_k:
            continue
        seen_k.add(key)
        top_gen_cands.append({
            "name": f"w{e['window'][0]}_{e['window'][1]}_a{e['alpha']}_nm{int(e['norm_match'])}",
            "window": tuple(e["window"]),
            "alpha": e["alpha"],
            "norm_match": e["norm_match"],
        })
        if len(top_gen_cands) >= 4:
            break

    gen_prompts = [
        "Write a concise Python function `two_sum(nums, target)` returning indices of two numbers summing to target.\n```python\n",
        "Write a Python function `longest_palindromic_substring(s: str) -> str`.\n```python\n",
    ]
    gen_samples: dict[str, list[dict[str, Any]]] = {}
    for c in top_gen_cands:
        outs = []
        for gp in gen_prompts:
            pids = tokenizer.encode(gp, add_special_tokens=True)
            gids = greedy_generate_looped(
                target,
                pids,
                max_new_tokens=args.gen_tokens,
                loop_window=c["window"],
                alpha=c["alpha"],
                norm_match=c["norm_match"],
            )
            txt = tokenizer.decode(gids, skip_special_tokens=True)
            outs.append({"prompt": gp[:60], "n_toks": len(gids), "text": txt[:800]})
        gen_samples[c["name"]] = outs
        print(f"[rys] gen {c['name']}: lens={[o['n_toks'] for o in outs]}", flush=True)

    best = all_cands[0] if all_cands else None
    report = {
        "n_seqs": len(seqs),
        "seq_len": args.seq_len,
        "elapsed_s": round(time.time() - t0, 1),
        "baseline": base_res,
        "best_looped": best,
        "any_beats_baseline_nll": bool(best and best["nll"] < base_res["nll"]),
        "full_rys_windows": window_results,
        "damped_sweep": damped_results,
        "norm_match_full": nm_full_results,
        "greedy_samples": gen_samples,
    }
    out_path = out_dir / "rys_looping_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[rys] wrote {out_path} ({time.time() - t0:.1f}s) best_delta_nll={best['delta_nll'] if best else None}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
