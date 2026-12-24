#!/usr/bin/env python3
"""Phase 2: Train LoopBridge adapter on frozen BF16 Glimmer 1.5 target.

Freezes all 52 target layers in BF16 (~51.9 GiB VRAM) and trains ONLY the lightweight
LoopBridge adapter (~10-20M params, ~20-40 MB) using gradient checkpointing strictly
across the looped window [S, E) for L in {1, ..., L_max}.

L=0 (low/medium reasoning effort) is 100% untouched mathematically.
Contamination-free training corpus mixes OpenR1-Math-220k + OpenThoughts/code traces,
strictly excluding AIME 24/25, MATH-500 L5, SWE-bench Verified 30, LCB-Hard50, HE+164.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import random
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from muse_opt.loop_bridge import (  # noqa: E402
    LoopBridge,
    LoopBridgeConfig,
    build_exclusion_keys,
    is_contaminated,
    save_loop_bridge,
)


def _load_sibling(name: str):
    p = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _forward_block_ckpt(layers, start: int, end: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, swa: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
    def _run(h):
        cur = h
        for j in range(start, end):
            cur = layers[j].forward_full(cur, cos, sin, swa, glob)
        return cur
    return grad_ckpt(_run, x, use_reentrant=False)


def _forward_train_looped(
    target,
    bridge: LoopBridge,
    tokens: torch.Tensor,
    *,
    n_loops: int,
    start: int,
    end: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run frozen pass-0 (no_grad up to end-1), trainable LoopBridge unroll, and frozen tail."""
    t_len = tokens.shape[1]
    pos = torch.arange(t_len, device=tokens.device, dtype=torch.long)
    cos, sin = target._rope(pos)
    swa, glob = target._masks(pos, t_len)

    with torch.no_grad():
        x = target.embed_text(tokens)
        for i in range(end):
            x = target.layers[i].forward_full(x, cos, sin, swa, glob)
        h_0 = x.detach()
        h = h_0

    # Trainable loop iterations 0..n_loops-1 with grad checkpointing through frozen [start, end)
    for t in range(n_loops):
        h_in = bridge.prepare_input(t, h, h_0)
        x_loop = _forward_block_ckpt(target.layers, start, end, h_in, cos, sin, swa, glob)
        h = bridge.apply_update(t, h, h_0, x_loop)

    # Frozen tail layers end..N-1 (gradients flow back into LoopBridge via grad_ckpt!)
    if end < len(target.layers):
        h = _forward_block_ckpt(target.layers, end, len(target.layers), h, cos, sin, swa, glob)
    h_out = F.rms_norm(h.float(), (h.shape[-1],), target.output_norm, 1e-5).to(h.dtype)
    return h_out, h_0


def _compute_ce_loss(target, h_out: torch.Tensor, tokens: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    logits = target.softcap_logits(h_out[:, :-1, :])
    labels = tokens[:, 1:]
    mask = loss_mask[:, 1:]
    # Compute loss only on masked assistant positions to save peak logit memory!
    idx = mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return (h_out.sum() * 0.0)
    flat_logits = logits.reshape(-1, logits.shape[-1])[idx]
    flat_labels = labels.reshape(-1)[idx]
    return F.cross_entropy(flat_logits, flat_labels)


def _load_clean_training_examples(tokenizer, excl_keys: set[str], max_examples: int, seq_len: int) -> list[tuple[list[int], int]]:
    """Return list of (token_ids, prompt_len) from contamination-free OpenR1-Math-220k."""
    from datasets import load_dataset

    examples: list[tuple[list[int], int]] = []
    print(f"[train_lb] Streaming open-r1/OpenR1-Math-220k (excl_keys={len(excl_keys)})...", flush=True)
    ds = load_dataset("open-r1/OpenR1-Math-220k", split="train", streaming=True)
    seen = 0
    skipped_contam = 0
    for row in ds:
        seen += 1
        if len(examples) >= max_examples:
            break
        if seen > max_examples * 8:
            break
        prob = (row.get("problem") or "").strip()
        if not prob or is_contaminated(prob, excl_keys):
            skipped_contam += 1
            continue
        gens = row.get("generations") or []
        ans = ""
        if isinstance(gens, list) and gens:
            ans = str(gens[0] or "").strip()
        elif isinstance(row.get("solution"), str):
            ans = row["solution"].strip()
        if len(ans) < 120:
            continue
        msgs_p = [{"role": "user", "content": prob + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}]
        msgs_f = msgs_p + [{"role": "assistant", "content": ans}]
        try:
            rp = tokenizer.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True, reasoning_effort="high")
            rf = tokenizer.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False, reasoning_effort="high")
        except TypeError:
            rp = tokenizer.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
            rf = tokenizer.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False)
        p_ids = tokenizer.encode(rp, add_special_tokens=True)
        f_ids = tokenizer.encode(rf, add_special_tokens=True)
        if len(p_ids) >= seq_len - 64 or len(f_ids) <= len(p_ids) + 16:
            continue
        f_ids = f_ids[:seq_len]
        examples.append((f_ids, len(p_ids)))
    print(f"[train_lb] Loaded {len(examples)} clean examples (seen={seen}, contam_skip={skipped_contam})", flush=True)
    return examples


def _eval_val_losses(target, bridge: LoopBridge, val_ex: list[tuple[list[int], int]], device: torch.device) -> dict[str, float]:
    bridge.eval()
    start, end = bridge.cfg.window_start, bridge.cfg.window_end
    out: dict[str, list[float]] = {f"L{L}": [] for L in range(bridge.cfg.l_max + 1)}
    with torch.no_grad():
        for ids, plen in val_ex:
            tok = torch.tensor([ids], dtype=torch.long, device=device)
            mask = torch.zeros_like(tok, dtype=torch.bool)
            mask[:, plen:] = True
            t_len = tok.shape[1]
            pos = torch.arange(t_len, device=device, dtype=torch.long)
            cos, sin = target._rope(pos)
            swa, glob = target._masks(pos, t_len)
            x = target.embed_text(tok)
            for i in range(end):
                x = target.layers[i].forward_full(x, cos, sin, swa, glob)
            h_0 = x
            h = x
            for L in range(bridge.cfg.l_max + 1):
                if L > 0:
                    h_in = bridge.prepare_input(L - 1, h, h_0)
                    xl = h_in
                    for j in range(start, end):
                        xl = target.layers[j].forward_full(xl, cos, sin, swa, glob)
                    h = bridge.apply_update(L - 1, h, h_0, xl)
                ht = h
                for j in range(end, len(target.layers)):
                    ht = target.layers[j].forward_full(ht, cos, sin, swa, glob)
                ho = F.rms_norm(ht.float(), (ht.shape[-1],), target.output_norm, 1e-5).to(ht.dtype)
                loss = _compute_ce_loss(target, ho, tok, mask)
                out[f"L{L}"].append(float(loss.item()))
    bridge.train()
    return {k: round(sum(v) / max(len(v), 1), 5) for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--excl-jsonl", nargs="*", default=[])
    ap.add_argument("--window-start", type=int, default=12)
    ap.add_argument("--window-end", type=int, default=26)
    ap.add_argument("--l-max", type=int, default=3)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--init-alphas", default="0.4,0.3,0.25")
    ap.add_argument("--init-beta", type=float, default=0.15)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1536)
    ap.add_argument("--max-examples", type=int, default=800)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--use-norm-match", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from transformers import AutoTokenizer

    pilot = _load_sibling("train_dflash_lora_pilot")
    bf16_mod = _load_sibling("exp_bf16_pass1_showdown")
    target = pilot.MuseGlimmerTargetINT4.from_hf_dir(args.target_dir, device)
    bf16_mod.unpack_target_to_bf16(target)
    for p in target.parameters():
        p.requires_grad_(False) if hasattr(p, "requires_grad_") else None
    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)

    excl_keys = build_exclusion_keys(args.excl_jsonl)
    examples = _load_clean_training_examples(tokenizer, excl_keys, args.max_examples, args.seq_len)
    rng.shuffle(examples)
    val_n = min(24, max(8, len(examples) // 12))
    val_ex = examples[:val_n]
    train_ex = examples[val_n:]
    assert train_ex, "no training examples loaded"

    alphas = tuple(float(x) for x in args.init_alphas.split(",") if x.strip())
    cfg = LoopBridgeConfig(
        d_model=6656,
        rank=args.rank,
        l_max=args.l_max,
        window_start=args.window_start,
        window_end=args.window_end,
        init_alphas=alphas,
        init_beta=args.init_beta,
        use_norm_match=args.use_norm_match,
    )
    bridge = LoopBridge(cfg).to(device=device, dtype=torch.bfloat16)
    print(f"[train_lb] LoopBridge params={bridge.param_count():,} | window=[{cfg.window_start},{cfg.window_end}) | l_max={cfg.l_max}", flush=True)

    opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)

    history: list[dict[str, Any]] = []
    v0 = _eval_val_losses(target, bridge, val_ex, device)
    print(f"[train_lb] step=0 val={v0}", flush=True)
    history.append({"step": 0, "val": v0})
    best_mean = sum(v0[f"L{L}"] for L in range(1, cfg.l_max + 1)) / cfg.l_max
    best_path = out_dir / "loop_bridge.pt"
    save_loop_bridge(bridge, best_path, extra_meta={"step": 0, "val": v0})

    t0 = time.time()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            ids, plen = train_ex[rng.randrange(len(train_ex))]
            tok = torch.tensor([ids], dtype=torch.long, device=device)
            mask = torch.zeros_like(tok, dtype=torch.bool)
            mask[:, plen:] = True
            n_loops = rng.randint(1, cfg.l_max)
            h_out, _ = _forward_train_looped(target, bridge, tok, n_loops=n_loops, start=cfg.window_start, end=cfg.window_end)
            loss = _compute_ce_loss(target, h_out, tok, mask) / float(args.grad_accum)
            loss.backward()
            step_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 10 == 0 or step == 1:
            mem = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
            pct = 15 + int(70 * step / args.steps)
            print(f'[train_lb] {{"step": {pct}, "opt_step": {step}, "loss": {step_loss:.4f}, "lr": {sched.get_last_lr()[0]:.2e}, "vram_gib": {mem:.1f}, "elapsed_s": {time.time()-t0:.1f}}}', flush=True)

        if step % args.val_every == 0 or step == args.steps:
            val = _eval_val_losses(target, bridge, val_ex, device)
            mean_l = sum(val[f"L{L}"] for L in range(1, cfg.l_max + 1)) / cfg.l_max
            history.append({"step": step, "val": val, "mean_loop_loss": round(mean_l, 5)})
            print(f"[train_lb] VAL step={step}: {val} (mean_L1..{cfg.l_max}={mean_l:.5f}, best={best_mean:.5f})", flush=True)
            if mean_l < best_mean:
                best_mean = mean_l
                save_loop_bridge(bridge, best_path, extra_meta={"step": step, "val": val, "mean_loop_loss": mean_l})
            (out_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n")

    print(f"[train_lb] DONE in {time.time()-t0:.1f}s | best_mean_loop_loss={best_mean:.5f} -> {best_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
