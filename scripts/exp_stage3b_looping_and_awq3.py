#!/usr/bin/env python3
"""Overnight Plan v2 — Stage 3B (Damped Looping Pass@1) + Wave 4B (SwiGLU AWQ 3-Bit).

Single A100 80 GB script that runs:
  - Part A (Wave 4B): Zero-runtime-overhead SwiGLU AWQ selective 3-bit `down_proj` audit
    on least-sensitive late layers `k in {16, 20, 24, 28, 36, 40}` vs `b3_gs64_raw`.
  - Part B (Wave 3B.1): Disjoint `test6.jsonl` NLL + 24 HumanEval+ canonical-solution-only
    NLL sweep across hybrid mid-layer windows, damped alphas, norm-match, and 2-loop.
  - Part C (Wave 3B.2): Real executable greedy pass@1 on a 30-task HumanEval+ diagnostic
    slice (11 baseline HumanEval+ failures + 19 evenly-spaced baseline passes).

Usage:
  python3 scripts/exp_stage3b_looping_and_awq3.py \
    --target-dir /workspace/target_int4 \
    --out-dir /workspace/run/stage3b \
    --test6-jsonl /workspace/lcb_test6.jsonl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

RANKED_LEAST_SENSITIVE = [
    50, 45, 49, 46, 48, 44, 51, 47, 43, 42, 33, 39, 35, 34, 32, 41, 37, 25,
    30, 24, 38, 36, 3, 31, 29, 40, 16, 5, 10, 23, 12, 2, 15, 18, 4, 21, 27, 9,
    20, 8, 26, 22, 19, 28, 6, 17, 0, 13, 11, 1, 14, 7,
]

BASELINE_HE_PLUS_FAILS = [
    "HumanEval/32", "HumanEval/86", "HumanEval/91", "HumanEval/99",
    "HumanEval/116", "HumanEval/125", "HumanEval/130", "HumanEval/132",
    "HumanEval/141", "HumanEval/151", "HumanEval/163",
]

WINDOWS_3B = [
    (10, 22), (12, 24), (12, 26), (14, 24), (14, 26), (14, 28), (16, 28),
]
ALPHAS_3B = [0.25, 0.4, 0.5, 0.6]


def _load_sibling(name: str):
    p = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def fake_quant_awq_swiglu(
    w: torch.Tensor,
    act_scale: torch.Tensor | None,
    *,
    bits: int = 3,
    group_size: int = 64,
    beta: float = 0.5,
    s4_mod=None,
) -> torch.Tensor:
    """Activation-aware per-channel scaling + asymmetric group quantization.

    When `beta > 0`, scales columns of `w` by `s = (act_scale^beta) / geomean` before
    quantizing and divides back afterward (algebraically exact when `1/s` is fused into
    `up_proj` — zero runtime overhead).
    """
    if s4_mod is None:
        s4_mod = _load_sibling("analyze_sub4bit_offload")
    if beta == 0.0 or act_scale is None:
        return s4_mod.fake_quant_group_asymmetric(
            w, bits=bits, group_size=group_size, use_hadamard=False
        )
    s = act_scale.to(device=w.device, dtype=torch.float32).clamp_min(1e-4).pow(float(beta))
    gmean = s.log().mean().exp().clamp_min(1e-8)
    s = (s / gmean).clamp(1e-3, 1e3)
    w_scaled = w.float() * s[None, :]
    wq = s4_mod.fake_quant_group_asymmetric(
        w_scaled, bits=bits, group_size=group_size, use_hadamard=False
    )
    return (wq / s[None, :]).to(w.dtype)


def apply_loop_residual(
    h_in: torch.Tensor,
    h_loop: torch.Tensor,
    *,
    alpha: float = 1.0,
    norm_match: bool = False,
) -> torch.Tensor:
    if alpha == 0.0:
        return h_in
    out = h_in.float() + float(alpha) * (h_loop.float() - h_in.float())
    if norm_match:
        rms_in = h_in.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        rms_out = out.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        out = out * (rms_in / rms_out)
    return out.to(h_in.dtype)


@torch.no_grad()
def forward_teacher_multi_loop(
    target,
    tokens: torch.Tensor,
    *,
    loop_window: tuple[int, int] | None = None,
    alpha: float = 1.0,
    norm_match: bool = False,
    n_loops: int = 1,
) -> torch.Tensor:
    t = tokens.shape[1]
    pos = torch.arange(t, device=tokens.device, dtype=torch.long)
    cos, sin = target._rope(pos)
    swa, glob = target._masks(pos, t)
    x = target.embed_text(tokens)
    do_loop = loop_window is not None and alpha != 0.0 and n_loops > 0
    start, end = loop_window if do_loop else (-1, -1)
    for i, layer in enumerate(target.layers):
        x = layer.forward_full(x, cos, sin, swa, glob)
        if do_loop and i == end - 1:
            for _ in range(n_loops):
                h_in = x
                x_loop = h_in
                for j in range(start, end):
                    x_loop = target.layers[j].forward_full(x_loop, cos, sin, swa, glob)
                x = apply_loop_residual(h_in, x_loop, alpha=alpha, norm_match=norm_match)
    return F.rms_norm(x.float(), (x.shape[-1],), target.output_norm, 1e-5).to(torch.bfloat16)


@torch.no_grad()
def alloc_multi_loop_kv_cache(
    target, max_len: int, device: torch.device, loop_window: tuple[int, int] | None, n_loops: int
):
    base_kv = target.alloc_kv_cache(max_len, device)
    if loop_window is None or n_loops <= 0:
        return base_kv, []
    start, end = loop_window
    pass_kvs = [
        [
            (
                torch.empty((1, 2, max_len, 128), dtype=torch.bfloat16, device=device),
                torch.empty((1, 2, max_len, 128), dtype=torch.bfloat16, device=device),
            )
            for _ in range(end - start)
        ]
        for _ in range(n_loops)
    ]
    return base_kv, pass_kvs


@torch.no_grad()
def forward_step_kv_multi_loop(
    target,
    tokens: torch.Tensor,
    pos_offset: int,
    base_kv,
    pass_kvs,
    *,
    loop_window: tuple[int, int] | None = None,
    alpha: float = 1.0,
    norm_match: bool = False,
    n_loops: int = 1,
) -> torch.Tensor:
    t = tokens.shape[1]
    pos = torch.arange(pos_offset, pos_offset + t, device=tokens.device, dtype=torch.long)
    cos, sin = target._rope(pos)
    swa, glob = target._masks(pos, pos_offset + t)
    x = target.embed_text(tokens)
    do_loop = loop_window is not None and alpha != 0.0 and n_loops > 0 and len(pass_kvs) > 0
    start, end = loop_window if do_loop else (-1, -1)
    for i, layer in enumerate(target.layers):
        k_c, v_c = base_kv[i]
        x = layer.forward_kv(x, cos, sin, swa, glob, pos_offset, k_c, v_c)
        if do_loop and i == end - 1:
            for li in range(min(n_loops, len(pass_kvs))):
                h_in = x
                x_loop = h_in
                for offset, j in enumerate(range(start, end)):
                    k2, v2 = pass_kvs[li][offset]
                    x_loop = target.layers[j].forward_kv(x_loop, cos, sin, swa, glob, pos_offset, k2, v2)
                x = apply_loop_residual(h_in, x_loop, alpha=alpha, norm_match=norm_match)
    return F.rms_norm(x.float(), (x.shape[-1],), target.output_norm, 1e-5).to(torch.bfloat16)


def _strip_completion(text: str) -> str:
    """Truncate generated completion cleanly at non-function trailing boundaries."""
    stops = ("\n```", "\nif __name__", "\nassert ", "\nprint(", "\n# Test", "\n# Example", "\nclass ")
    cut = len(text)
    for s in stops:
        idx = text.find(s)
        if idx != -1 and idx < cut:
            cut = idx
    return text[:cut]


def _run_he_test(prompt: str, completion: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    prog = f"{prompt}{completion}\n\n{test_code}\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True, encoding="utf-8") as tf:
        tf.write(prog)
        tf.flush()
        try:
            proc = subprocess.run(
                [sys.executable, tf.name],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0:
                return True, ""
            return False, (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip().splitlines()[-1][:160]
        except subprocess.TimeoutExpired:
            return False, "timeout"


@torch.no_grad()
def greedy_generate_he(
    target,
    tokenizer,
    prompt_str: str,
    *,
    max_new_tokens: int = 384,
    loop_window: tuple[int, int] | None = None,
    alpha: float = 1.0,
    norm_match: bool = False,
    n_loops: int = 1,
    eos_ids: tuple[int, ...] = (200001, 200008),
) -> str:
    device = target.lm_head_w.device
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=True)
    max_len = len(prompt_ids) + max_new_tokens + 4
    eff_loops = n_loops if (loop_window is not None and alpha != 0.0) else 0
    base_kv, pass_kvs = alloc_multi_loop_kv_cache(target, max_len, device, loop_window, eff_loops)

    p = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    h = forward_step_kv_multi_loop(
        target, p, 0, base_kv, pass_kvs,
        loop_window=loop_window, alpha=alpha, norm_match=norm_match, n_loops=eff_loops,
    )
    next_tok = int(target.softcap_logits(h[:, -1:, :]).argmax(dim=-1).item())
    out = [next_tok]
    pos = len(prompt_ids)
    text_so_far = ""
    stop_markers = ("\n```", "\nif __name__", "\nassert ", "\nprint(", "\n# Test", "\n# Example")
    for step in range(max_new_tokens - 1):
        if next_tok in eos_ids:
            out.pop()
            break
        t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        h = forward_step_kv_multi_loop(
            target, t, pos, base_kv, pass_kvs,
            loop_window=loop_window, alpha=alpha, norm_match=norm_match, n_loops=eff_loops,
        )
        pos += 1
        next_tok = int(target.softcap_logits(h[:, -1:, :]).argmax(dim=-1).item())
        out.append(next_tok)
        if step > 16 and step % 16 == 0:
            text_so_far = tokenizer.decode(out, skip_special_tokens=True)
            if any(m in text_so_far for m in stop_markers):
                break
    return _strip_completion(tokenizer.decode(out, skip_special_tokens=True))


def select_he30_slice(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {r["task_id"]: r for r in tasks}
    fails = [by_id[tid] for tid in BASELINE_HE_PLUS_FAILS if tid in by_id]
    fail_set = {r["task_id"] for r in fails}
    passes = sorted([r for r in tasks if r["task_id"] not in fail_set], key=lambda r: int(r["task_id"].split("/")[1]))
    need = 30 - len(fails)
    step = len(passes) / float(need)
    picked_passes = [passes[min(len(passes) - 1, int(i * step))] for i in range(need)]
    return fails + picked_passes


class _FixedWeightLinear(nn.Module):
    def __init__(self, w: torch.Tensor):
        super().__init__()
        self.register_buffer("w", w, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(self.w.dtype), self.w)


def run_dry_run(out_dir: pathlib.Path) -> int:
    torch.manual_seed(0)
    w = torch.randn(128, 128)
    act = torch.ones(128)
    act[:4] = 40.0  # heavy activation outlier channels
    w_raw = fake_quant_awq_swiglu(w, act, bits=3, group_size=64, beta=0.0)
    w_awq = fake_quant_awq_swiglu(w, act, bits=3, group_size=64, beta=0.5)
    err_raw = float(((w - w_raw) * act[None]).pow(2).mean())
    err_awq = float(((w - w_awq) * act[None]).pow(2).mean())
    assert err_awq < err_raw, f"AWQ should reduce act-weighted error: {err_awq} vs {err_raw}"
    ok, _ = _run_he_test("def add(a, b):\n", "    return a + b\n", "def check(fn):\n    assert fn(2, 3) == 5\n", "add")
    assert ok
    report = {"dry_run": True, "err_raw": round(err_raw, 4), "err_awq": round(err_awq, 4), "he_harness_ok": ok}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage3b_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--test6-jsonl", default="")
    ap.add_argument("--n-awq-prompts", type=int, default=8)
    ap.add_argument("--n-nll-prompts", type=int, default=12)
    ap.add_argument("--n-he-nll", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        return run_dry_run(out_dir)

    from datasets import load_dataset
    from transformers import AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[3b] loading target from {args.target_dir} onto {device}...", flush=True)
    pilot = _load_sibling("train_dflash_lora_pilot")
    s4 = _load_sibling("analyze_sub4bit_offload")
    target = pilot.MuseGlimmerTargetINT4.from_hf_dir(args.target_dir, device)
    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)

    # Load disjoint test6 prompts
    t6_seqs: list[torch.Tensor] = []
    if args.test6_jsonl and pathlib.Path(args.test6_jsonl).is_file():
        with open(args.test6_jsonl, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                txt = row.get("question_content") or ""
                if len(txt) > 200:
                    ids = tokenizer.encode(txt[:3000], add_special_tokens=True)[: args.seq_len]
                    if len(ids) >= 64:
                        t6_seqs.append(torch.tensor([ids], dtype=torch.long, device=device))
                if len(t6_seqs) >= max(args.n_awq_prompts, args.n_nll_prompts):
                    break

    # Load HumanEval+ tasks
    he_ds = load_dataset("evalplus/humanevalplus", split="test")
    he_tasks = [dict(r) for r in he_ds]
    print(f"[3b] ready: {len(t6_seqs)} test6 seqs, {len(he_tasks)} HumanEval+ tasks ({time.time() - t0:.1f}s)", flush=True)

    # =========================================================================
    # Part A: Wave 4B — SwiGLU AWQ Selective 3-Bit `down_proj`
    # =========================================================================
    print('[3b] {"step": 35, "stage": "wave4b_awq3_selective"}', flush=True)
    awq_seqs = t6_seqs[: args.n_awq_prompts]
    act_sums: dict[int, torch.Tensor] = {}
    act_cnts: dict[int, int] = {}
    hooks = []
    for i, layer in enumerate(target.layers):
        def _make_hook(idx: int):
            def _hook(_mod, inp):
                x = inp[0].detach().float().abs().reshape(-1, inp[0].shape[-1])
                s = x.sum(dim=0)
                if idx not in act_sums:
                    act_sums[idx] = s
                    act_cnts[idx] = x.shape[0]
                else:
                    act_sums[idx] += s
                    act_cnts[idx] += x.shape[0]
            return _hook
        hooks.append(layer.down_proj.register_forward_pre_hook(_make_hook(i)))

    ref_logits = []
    with torch.no_grad():
        for s in awq_seqs:
            _, h = target.forward_teacher(s)
            ref_logits.append(target.softcap_logits(h[:, -64:, :]).cpu())
    for hk in hooks:
        hk.remove()
    act_scales = {i: (act_sums[i] / max(act_cnts[i], 1)) for i in range(len(target.layers))}

    orig_mods = {i: target.layers[i].down_proj for i in range(len(target.layers))}
    awq_results: dict[str, Any] = {}
    for scheme_name, bits, gs, beta in (
        ("b3_gs64_raw", 3, 64, 0.0),
        ("b3_gs64_awq50", 3, 64, 0.5),
        ("b3_gs64_awq75", 3, 64, 0.75),
        ("b3_gs32_awq50", 3, 32, 0.5),
    ):
        for k in (16, 20, 24, 28, 36, 40):
            chosen = RANKED_LEAST_SENSITIVE[:k]
            for li in chosen:
                w_ref = orig_mods[li].dequant()
                w_hat = fake_quant_awq_swiglu(
                    w_ref, act_scales[li], bits=bits, group_size=gs, beta=beta, s4_mod=s4
                )
                target.layers[li].down_proj = _FixedWeightLinear(w_hat)
            kls, max_kls, top1s = [], [], []
            with torch.no_grad():
                for s, ref_l in zip(awq_seqs, ref_logits):
                    _, h = target.forward_teacher(s)
                    cand_l = target.softcap_logits(h[:, -64:, :]).cpu()
                    m = s4.logit_kl_and_top1(ref_l, cand_l)
                    kls.append(m["mean_kl"])
                    max_kls.append(m["max_kl"])
                    top1s.append(m["top1_agree"])
            for li in chosen:
                target.layers[li].down_proj = orig_mods[li]
            key = f"{scheme_name}_k{k}"
            mean_kl = round(sum(kls) / len(kls), 6)
            awq_results[key] = {
                "k": k,
                "bits": bits,
                "group_size": gs,
                "beta": beta,
                "mean_kl": mean_kl,
                "max_kl": round(max(max_kls), 6),
                "top1_agree": round(sum(top1s) / len(top1s), 5),
                "gate_kl_lt_002": mean_kl < 0.02,
                "pcie_5080": s4.project_pcie_wire_ms(k, bits=bits, group_size=gs, bw_gb_s=57.74),
                "pcie_5070": s4.project_pcie_wire_ms(k, bits=bits, group_size=gs, bw_gb_s=50.0),
                "pcie_3060": s4.project_pcie_wire_ms(k, bits=bits, group_size=gs, bw_gb_s=24.0),
            }
            print(f"[4b] {key:18s} KL={mean_kl:.5f} top1={awq_results[key]['top1_agree']:.4f} gate={mean_kl < 0.02} 5080_wire={awq_results[key]['pcie_5080']['wire_floor_ms']:.2f}ms", flush=True)
    del ref_logits, act_sums, act_scales
    torch.cuda.empty_cache()

    # =========================================================================
    # Part B: Wave 3B.1 — Disjoint test6 + HumanEval Solution-Only NLL Sweep
    # =========================================================================
    print('[3b] {"step": 55, "stage": "wave3b1_nll_sweep"}', flush=True)
    nll_t6 = t6_seqs[: args.n_nll_prompts]
    he_nll_items: list[tuple[torch.Tensor, int]] = []
    for r in he_tasks[: args.n_he_nll * 2]:
        p_ids = tokenizer.encode(r["prompt"], add_special_tokens=True)
        sol_ids = tokenizer.encode(r["canonical_solution"], add_special_tokens=False)
        if len(sol_ids) >= 8 and len(p_ids) + len(sol_ids) <= 512:
            full = torch.tensor([p_ids + sol_ids], dtype=torch.long, device=device)
            he_nll_items.append((full, len(p_ids)))
        if len(he_nll_items) >= args.n_he_nll:
            break

    @torch.no_grad()
    def eval_config_nll(window, alpha, norm_match, n_loops):
        t6_loss, t6_tok, t6_top1 = 0.0, 0, 0
        for s in nll_t6:
            h = forward_teacher_multi_loop(target, s, loop_window=window, alpha=alpha, norm_match=norm_match, n_loops=n_loops)
            n_eval = min(s.shape[1] - 1, 128)
            logits = target.softcap_logits(h[:, -(n_eval + 1) : -1, :])
            y = s[:, -n_eval:]
            t6_loss += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum").item())
            t6_tok += int(y.numel())
            t6_top1 += int((logits.argmax(dim=-1) == y).sum().item())

        he_loss, he_tok, he_top1 = 0.0, 0, 0
        for full, p_len in he_nll_items:
            h = forward_teacher_multi_loop(target, full, loop_window=window, alpha=alpha, norm_match=norm_match, n_loops=n_loops)
            # Predict solution tokens [p_len .. T-1] using logits at [p_len-1 .. T-2]
            logits = target.softcap_logits(h[:, p_len - 1 : -1, :])
            y = full[:, p_len:]
            he_loss += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum").item())
            he_tok += int(y.numel())
            he_top1 += int((logits.argmax(dim=-1) == y).sum().item())

        return {
            "window": list(window) if window else None,
            "alpha": alpha,
            "norm_match": norm_match,
            "n_loops": n_loops,
            "t6_nll": round(t6_loss / max(t6_tok, 1), 5),
            "t6_top1": round(t6_top1 / max(t6_tok, 1), 5),
            "he_sol_nll": round(he_loss / max(he_tok, 1), 5),
            "he_sol_top1": round(he_top1 / max(he_tok, 1), 5),
        }

    nll_base = eval_config_nll(None, 0.0, False, 0)
    print(f"[3b1] BASE t6_nll={nll_base['t6_nll']:.5f} he_sol_nll={nll_base['he_sol_nll']:.5f} he_top1={nll_base['he_sol_top1']:.5f}", flush=True)

    grid: list[tuple[tuple[int, int], float, bool, int]] = []
    for w in WINDOWS_3B:
        for a in ALPHAS_3B:
            grid.append((w, a, False, 1))
    for w in ((14, 26), (12, 24)):
        for a in (0.25, 0.4, 0.5):
            grid.append((w, a, True, 1))
    grid.append(((14, 26), 0.25, False, 2))

    nll_sweep: list[dict[str, Any]] = []
    for w, a, nm, nl in grid:
        res = eval_config_nll(w, a, nm, nl)
        res["delta_t6_nll"] = round(res["t6_nll"] - nll_base["t6_nll"], 5)
        res["delta_he_sol_nll"] = round(res["he_sol_nll"] - nll_base["he_sol_nll"], 5)
        nll_sweep.append(res)
        print(f"[3b1] w={w} a={a} nm={int(nm)} L={nl} t6_d={res['delta_t6_nll']:+.5f} he_d={res['delta_he_sol_nll']:+.5f} he_top1={res['he_sol_top1']:.4f}", flush=True)

    # =========================================================================
    # Part C: Wave 3B.2 — Real Executable Greedy Pass@1 on 30 HumanEval+ Tasks
    # =========================================================================
    print('[3b] {"step": 75, "stage": "wave3b2_he30_pass1"}', flush=True)
    he30 = select_he30_slice(he_tasks)
    # Sanity-check canonical solutions on our local harness
    canon_ok = sum(
        1 for r in he30 if _run_he_test(r["prompt"], r["canonical_solution"], r["test"], r["entry_point"])[0]
    )
    print(f"[3b2] canonical sanity check: {canon_ok}/{len(he30)}", flush=True)

    by_he = sorted(nll_sweep, key=lambda e: (e["he_sol_nll"], e["t6_nll"]))
    best_cfg = by_he[0]
    cands = [
        {"name": "baseline", "window": None, "alpha": 0.0, "norm_match": False, "n_loops": 0},
        {
            "name": f"best_he_w{best_cfg['window'][0]}_{best_cfg['window'][1]}_a{best_cfg['alpha']}_nm{int(best_cfg['norm_match'])}_L{best_cfg['n_loops']}",
            "window": tuple(best_cfg["window"]),
            "alpha": best_cfg["alpha"],
            "norm_match": best_cfg["norm_match"],
            "n_loops": best_cfg["n_loops"],
        },
    ]
    seen = {(c["window"], c["alpha"], c["norm_match"], c["n_loops"]) for c in cands}
    for name, w, a, nm, nl in (
        ("w14_26_a0.5_nm0_L1", (14, 26), 0.5, False, 1),
        ("w14_26_a0.25_nm0_L1", (14, 26), 0.25, False, 1),
    ):
        key = (w, a, nm, nl)
        if key in seen:
            for e in by_he[1:]:
                ek = (tuple(e["window"]), e["alpha"], e["norm_match"], e["n_loops"])
                if ek not in seen:
                    cands.append({
                        "name": f"runner_w{e['window'][0]}_{e['window'][1]}_a{e['alpha']}_nm{int(e['norm_match'])}_L{e['n_loops']}",
                        "window": tuple(e["window"]),
                        "alpha": e["alpha"],
                        "norm_match": e["norm_match"],
                        "n_loops": e["n_loops"],
                    })
                    seen.add(ek)
                    break
        else:
            cands.append({"name": name, "window": w, "alpha": a, "norm_match": nm, "n_loops": nl})
            seen.add(key)

    fail11_set = set(BASELINE_HE_PLUS_FAILS)
    pass1_results: dict[str, Any] = {}
    base_passed_ids: set[str] = set()
    for c in cands:
        passed_ids, failed_items = [], []
        tc = time.time()
        for idx, r in enumerate(he30, start=1):
            comp = greedy_generate_he(
                target, tokenizer, r["prompt"],
                max_new_tokens=args.max_new_tokens,
                loop_window=c["window"], alpha=c["alpha"],
                norm_match=c["norm_match"], n_loops=c["n_loops"],
            )
            ok, err = _run_he_test(r["prompt"], comp, r["test"], r["entry_point"])
            if ok:
                passed_ids.append(r["task_id"])
            else:
                failed_items.append({"task_id": r["task_id"], "err": err})
        pset = set(passed_ids)
        if c["name"] == "baseline":
            base_passed_ids = pset
        pass1_results[c["name"]] = {
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()},
            "pass_count": len(passed_ids),
            "total": len(he30),
            "pass_rate": round(len(passed_ids) / len(he30), 4),
            "passed_on_fail11": sorted(pset & fail11_set),
            "flipped_vs_baseline": sorted(pset - base_passed_ids),
            "regressed_vs_baseline": sorted(base_passed_ids - pset),
            "failed_items": failed_items,
            "elapsed_s": round(time.time() - tc, 1),
        }
        print(
            f"[3b2] {c['name']}: {len(passed_ids)}/{len(he30)} "
            f"flips={len(pass1_results[c['name']]['flipped_vs_baseline'])} "
            f"regress={len(pass1_results[c['name']]['regressed_vs_baseline'])} "
            f"t={pass1_results[c['name']]['elapsed_s']:.1f}s",
            flush=True,
        )

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "awq3_selective": awq_results,
        "nll_baseline": nll_base,
        "nll_sweep": nll_sweep,
        "best_by_he_sol_nll": best_cfg,
        "best_by_t6_nll": min(nll_sweep, key=lambda e: e["t6_nll"]),
        "canonical_sanity": f"{canon_ok}/{len(he30)}",
        "he30_task_ids": [r["task_id"] for r in he30],
        "pass1_he30": pass1_results,
    }
    (out_dir / "stage3b_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[3b] wrote {out_dir / 'stage3b_report.json'} ({report['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
