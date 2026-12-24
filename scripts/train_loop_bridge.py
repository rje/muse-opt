#!/usr/bin/env python3
"""Phase 2: Train multi-domain difficulty-anchored LoopBridge on frozen BF16 Glimmer 1.5.

Upgrades over v1:
  - Optimal Phase 1A window [16, 28) (12 layers = 3 [SWA, SWA, SWA, Global] blocks;
    best L=1 zero-shot dNLL=-0.00194 and cos25=1.0000 leaving DFlash-2 taps 1,13,25 untouched!).
  - Multi-domain contamination-free training mix (~50% math reasoning from
    open-r1/OpenR1-Math-220k + ~50% coding/algorithm traces from open-thoughts/OpenThoughts-114k
    or fallback bigcode/commitpackft), strictly excluding all eval benchmarks.
  - Difficulty-weighted CE + easy-token KL anchor:
      * 2x CE weight on hard/uncertain tokens where p_0(y) < 0.5
      * 0.05 * KL(p_0 || p_L) on confident tokens where p_0(y) > 0.85
    Preserves Glimmer formatting, tool-calling syntax, and DFlash-2 tree=64 compatibility.
  - Fast end-of-training validation (~3 min, NO slow eager Python decode):
      * Held-out val_ex loss across L=0..3
      * Disjoint 3-domain Stage 1A corpus NLL & top-1 (L=0 vs zero-shot w16_28 vs LoopBridge)
      * Real DFlash-2 tree=64 simulated acceptance (avg_draft) for L=0..3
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


def _forward_block_ckpt(
    layers, start: int, end: int, x: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, swa: torch.Tensor, glob: torch.Tensor,
    *, chunk_layers: int = 2,
) -> torch.Tensor:
    cur = x
    for s in range(start, end, chunk_layers):
        e = min(end, s + chunk_layers)
        def _run(h, _s=s, _e=e):
            z = h
            for j in range(_s, _e):
                z = layers[j].forward_full(z, cos, sin, swa, glob)
            return z
        cur = grad_ckpt(_run, cur, use_reentrant=False)
    return cur


def _forward_train_looped(
    target, bridge: LoopBridge, tokens: torch.Tensor, *, n_loops: int, start: int, end: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Frozen pass-0 (up to end), frozen base h_out_0 (no_grad), and trainable LoopBridge unroll."""
    t_len = tokens.shape[1]
    pos = torch.arange(t_len, device=tokens.device, dtype=torch.long)
    cos, sin = target._rope(pos)
    swa, glob = target._masks(pos, t_len)

    with torch.no_grad():
        x = target.embed_text(tokens)
        for i in range(end):
            x = target.layers[i].forward_full(x, cos, sin, swa, glob)
        h_0 = x.detach()
        ht0 = h_0
        for i in range(end, len(target.layers)):
            ht0 = target.layers[i].forward_full(ht0, cos, sin, swa, glob)
        h_out_0 = F.rms_norm(ht0.float(), (ht0.shape[-1],), target.output_norm, 1e-5).to(ht0.dtype).detach()

    h = h_0
    for t in range(n_loops):
        h_in = bridge.prepare_input(t, h, h_0)
        x_loop = _forward_block_ckpt(target.layers, start, end, h_in, cos, sin, swa, glob, chunk_layers=2)
        h = bridge.apply_update(t, h, h_0, x_loop)

    if end < len(target.layers):
        h = _forward_block_ckpt(target.layers, end, len(target.layers), h, cos, sin, swa, glob, chunk_layers=4)
    h_out_l = F.rms_norm(h.float(), (h.shape[-1],), target.output_norm, 1e-5).to(h.dtype)
    return h_out_l, h_out_0


def compute_difficulty_anchored_loss(
    logits_l: torch.Tensor,
    logits_0: torch.Tensor,
    labels: torch.Tensor,
    *,
    hard_thresh: float = 0.5,
    hard_weight: float = 2.0,
    easy_thresh: float = 0.85,
    kl_weight: float = 0.05,
) -> tuple[torch.Tensor, float, float]:
    """Compute difficulty-weighted CE + easy-token KL anchor over flat [N, V] assistant tokens."""
    if labels.numel() == 0:
        z = logits_l.sum() * 0.0
        return z, 0.0, 0.0
    log_p0 = F.log_softmax(logits_0.detach().float(), dim=-1)
    p0 = log_p0.exp()
    p0_true = p0.gather(-1, labels.unsqueeze(-1)).squeeze(-1)

    log_pl = F.log_softmax(logits_l.float(), dim=-1)
    ce_tok = -log_pl.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    w = torch.where(p0_true < hard_thresh, float(hard_weight), 1.0)
    weighted_ce = (ce_tok * w).sum() / w.sum().clamp_min(1e-6)

    easy_mask = p0_true > easy_thresh
    if easy_mask.any() and kl_weight > 0.0:
        # KL(p0 || pL) = sum p0 * (log_p0 - log_pL)
        kl_tok = (p0[easy_mask] * (log_p0[easy_mask] - log_pl[easy_mask])).sum(dim=-1)
        kl_loss = kl_tok.mean()
    else:
        kl_loss = weighted_ce.new_zeros(())

    total = weighted_ce + float(kl_weight) * kl_loss
    return total, float(weighted_ce.item()), float(kl_loss.item())


def _chunked_anchored_backward(
    softcap_fn,
    h_out_l: torch.Tensor,
    h_out_0: torch.Tensor,
    tokens: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    scale: float = 1.0,
    chunk_size: int = 128,
    hard_thresh: float = 0.5,
    hard_weight: float = 2.0,
    easy_thresh: float = 0.85,
    kl_weight: float = 0.05,
) -> tuple[float, float, float]:
    """Exact chunked backward for difficulty-weighted CE + easy-token KL anchor.

    Keeps peak logit VRAM < 0.5 GiB regardless of sequence length or 202K vocab.
    """
    idx = loss_mask[:, 1:].reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        (h_out_l.sum() * 0.0).backward()
        return 0.0, 0.0, 0.0

    d = h_out_l.shape[-1]
    hl_all = h_out_l[:, :-1, :].reshape(-1, d)
    h0_all = h_out_0[:, :-1, :].reshape(-1, d)
    y_all = tokens[:, 1:].reshape(-1)

    # Pass 1 (no_grad): exact denominators total_w and total_easy
    total_w = 0.0
    total_easy = 0
    for c0 in range(0, int(idx.numel()), chunk_size):
        ci = idx[c0 : c0 + chunk_size]
        with torch.no_grad():
            log_p0 = F.log_softmax(softcap_fn(h0_all[ci]).float(), dim=-1)
            p0_true = log_p0.exp().gather(-1, y_all[ci].unsqueeze(-1)).squeeze(-1)
            w = torch.where(p0_true < hard_thresh, float(hard_weight), 1.0)
            total_w += float(w.sum().item())
            total_easy += int((p0_true > easy_thresh).sum().item())
    total_w = max(total_w, 1e-6)

    # Pass 2: stream per-chunk exact gradients into grad_h_flat, then single h_out_l.backward()
    grad_hl_flat = torch.zeros_like(hl_all)
    tot_ce = 0.0
    tot_kl = 0.0
    for c0 in range(0, int(idx.numel()), chunk_size):
        ci = idx[c0 : c0 + chunk_size]
        with torch.no_grad():
            log_p0 = F.log_softmax(softcap_fn(h0_all[ci]).float(), dim=-1)
            p0 = log_p0.exp()
            p0_true = p0.gather(-1, y_all[ci].unsqueeze(-1)).squeeze(-1)
            w = torch.where(p0_true < hard_thresh, float(hard_weight), 1.0)
            easy_mask = p0_true > easy_thresh

        hl_c = hl_all[ci].detach().requires_grad_(True)
        log_pl = F.log_softmax(softcap_fn(hl_c).float(), dim=-1)
        ce_tok = -log_pl.gather(-1, y_all[ci].unsqueeze(-1)).squeeze(-1)
        ce_term = (ce_tok * w).sum() / total_w
        if easy_mask.any() and kl_weight > 0.0 and total_easy > 0:
            kl_sum = (p0[easy_mask] * (log_p0[easy_mask] - log_pl[easy_mask])).sum(dim=-1).sum()
            kl_term = kl_sum / float(total_easy)
        else:
            kl_term = ce_term.new_zeros(())

        chunk_loss = (ce_term + float(kl_weight) * kl_term) * float(scale)
        chunk_loss.backward()
        grad_hl_flat[ci] = hl_c.grad.detach()
        tot_ce += float(ce_term.item())
        tot_kl += float(kl_term.item())

    grad_full = torch.zeros_like(h_out_l)
    grad_full[:, :-1, :] = grad_hl_flat.view(h_out_l.shape[0], h_out_l.shape[1] - 1, d)
    h_out_l.backward(grad_full)
    tot_loss = tot_ce + float(kl_weight) * tot_kl
    return tot_loss * float(scale), tot_ce * float(scale), tot_kl * float(scale)


def _compute_masked_anchored_loss(target, h_out_l, h_out_0, tokens, loss_mask, **kw):
    labels_full = tokens[:, 1:]
    mask = loss_mask[:, 1:]
    idx = mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return h_out_l.sum() * 0.0, 0.0, 0.0
    hl_flat = h_out_l[:, :-1, :].reshape(-1, h_out_l.shape[-1])[idx]
    h0_flat = h_out_0[:, :-1, :].reshape(-1, h_out_0.shape[-1])[idx]
    y_flat = labels_full.reshape(-1)[idx]
    logits_l = target.softcap_logits(hl_flat)
    with torch.no_grad():
        logits_0 = target.softcap_logits(h0_flat)
    return compute_difficulty_anchored_loss(logits_l, logits_0, y_flat, **kw)


def _format_pair(tokenizer, user_text: str, assistant_text: str, seq_len: int) -> tuple[list[int], int] | None:
    msgs_p = [{"role": "user", "content": user_text}]
    msgs_f = msgs_p + [{"role": "assistant", "content": assistant_text}]
    try:
        rp = tokenizer.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True, reasoning_effort="high")
        rf = tokenizer.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False, reasoning_effort="high")
    except TypeError:
        rp = tokenizer.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
        rf = tokenizer.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False)
    p_ids = tokenizer.encode(rp, add_special_tokens=True)
    f_ids = tokenizer.encode(rf, add_special_tokens=True)
    if len(p_ids) >= seq_len - 64 or len(f_ids) <= len(p_ids) + 24:
        return None
    return f_ids[:seq_len], len(p_ids)


def _load_math_examples(tokenizer, excl_keys: set[str], target_n: int, seq_len: int) -> list[tuple[list[int], int]]:
    from datasets import load_dataset
    out: list[tuple[list[int], int]] = []
    seen = skip_c = 0
    print(f"[train_lb] Streaming open-r1/OpenR1-Math-220k (target={target_n})...", flush=True)
    ds = load_dataset("open-r1/OpenR1-Math-220k", split="train", streaming=True)
    for row in ds:
        seen += 1
        if len(out) >= target_n or seen > target_n * 8:
            break
        prob = (row.get("problem") or "").strip()
        if not prob or is_contaminated(prob, excl_keys):
            skip_c += 1
            continue
        gens = row.get("generations") or []
        ans = str(gens[0] or "").strip() if isinstance(gens, list) and gens else str(row.get("solution") or "").strip()
        if len(ans) < 120:
            continue
        pair = _format_pair(tokenizer, prob + "\n\nPlease reason step by step, and put your final answer within \\boxed{}.", ans, seq_len)
        if pair:
            out.append(pair)
    print(f"[train_lb] Math loaded={len(out)} (seen={seen}, contam_skip={skip_c})", flush=True)
    return out


def _load_code_examples(tokenizer, excl_keys: set[str], target_n: int, seq_len: int) -> list[tuple[list[int], int]]:
    from datasets import load_dataset
    out: list[tuple[list[int], int]] = []

    # Primary: OpenThoughts-114k filtered for code/python/algorithmic reasoning
    try:
        print(f"[train_lb] Streaming open-thoughts/OpenThoughts-114k (code target={target_n})...", flush=True)
        ds = load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True)
        seen = skip_c = 0
        for row in ds:
            seen += 1
            if len(out) >= target_n or seen > target_n * 20:
                break
            convs = row.get("conversations") or []
            if len(convs) < 2:
                continue
            u = str(convs[0].get("value") or "").strip()
            a = str(convs[1].get("value") or "").strip()
            if not u or len(a) < 150:
                continue
            ul = u.lower()
            if not any(k in ul for k in ("python", "```", "function", "algorithm", "implement", "class ", "def ", "bug")):
                continue
            if is_contaminated(u, excl_keys):
                skip_c += 1
                continue
            pair = _format_pair(tokenizer, u, a, seq_len)
            if pair:
                out.append(pair)
        print(f"[train_lb] OpenThoughts code loaded={len(out)} (seen={seen}, contam_skip={skip_c})", flush=True)
    except Exception as e:
        print(f"[train_lb] OpenThoughts fallback triggered: {e}", flush=True)

    # Fallback / top-up: bigcode/commitpackft (python diffs)
    if len(out) < target_n // 2:
        try:
            need = target_n - len(out)
            print(f"[train_lb] Streaming bigcode/commitpackft python (need={need})...", flush=True)
            ds = load_dataset("bigcode/commitpackft", "python", split="train", streaming=True)
            seen = 0
            for row in ds:
                seen += 1
                if len(out) >= target_n or seen > need * 10:
                    break
                msg = str(row.get("subject") or row.get("message") or "").strip()
                old = str(row.get("old_contents") or "").strip()
                new = str(row.get("new_contents") or "").strip()
                if not msg or not old or not new or old == new or len(new) > 6000:
                    continue
                if is_contaminated(old, excl_keys) or is_contaminated(msg, excl_keys):
                    continue
                u = f"Modify the following Python code to accomplish: {msg}\n\n```python\n{old[:2500]}\n```"
                a = f"```python\n{new[:3500]}\n```"
                pair = _format_pair(tokenizer, u, a, seq_len)
                if pair:
                    out.append(pair)
            print(f"[train_lb] commitpackft total code loaded={len(out)}", flush=True)
        except Exception as e:
            print(f"[train_lb] commitpackft fallback failed: {e}", flush=True)
    return out


@torch.no_grad()
def _eval_val_losses(target, bridge: LoopBridge, val_ex: list[tuple[list[int], int]], device: torch.device) -> dict[str, float]:
    bridge.eval()
    start, end = bridge.cfg.window_start, bridge.cfg.window_end
    out: dict[str, list[float]] = {f"L{L}": [] for L in range(bridge.cfg.l_max + 1)}
    for ids, plen in val_ex:
        tok = torch.tensor([ids], dtype=torch.long, device=device)
        mask = torch.zeros_like(tok, dtype=torch.bool)
        mask[:, plen:] = True
        idx = mask[:, 1:].reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        t_len = tok.shape[1]
        pos = torch.arange(t_len, device=device, dtype=torch.long)
        cos, sin = target._rope(pos)
        swa, glob = target._masks(pos, t_len)
        x = target.embed_text(tok)
        for i in range(end):
            x = target.layers[i].forward_full(x, cos, sin, swa, glob)
        h_0 = x
        h = x
        y_flat = tok[:, 1:].reshape(-1)[idx]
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
            hl_flat = ho[:, :-1, :].reshape(-1, ho.shape[-1])[idx]
            loss = F.cross_entropy(target.softcap_logits(hl_flat).float(), y_flat)
            out[f"L{L}"].append(float(loss.item()))
    bridge.train()
    return {k: round(sum(v) / max(len(v), 1), 5) for k, v in out.items()}


@torch.no_grad()
def _eval_three_domain_and_dflash(target, bridge: LoopBridge, sci, tree_mod, pilot, tokenizer, draft_dir: str, device: torch.device) -> dict[str, Any]:
    """Compare L=0 vs zero-shot w16_28 vs trained LoopBridge on disjoint 3-domain corpus + DFlash-2."""
    bridge.eval()
    texts = sci.MATH_SAMPLE_TEXTS + sci.CODE_SAMPLE_TEXTS + sci.SWE_PATCH_TEXTS
    tf_seqs = [torch.tensor([tokenizer.encode(t, add_special_tokens=True)[:768]], dtype=torch.long, device=device) for t in texts]
    start, end = bridge.cfg.window_start, bridge.cfg.window_end

    def _run_tf(use_bridge: bool, L: int, alphas: tuple[float, ...]):
        tot_nll = 0.0
        tot_ok = 0
        tot_tok = 0
        for seq in tf_seqs:
            t_len = seq.shape[1]
            pos = torch.arange(t_len, device=device, dtype=torch.long)
            cos, sin = target._rope(pos)
            swa, glob = target._masks(pos, t_len)
            x = target.embed_text(seq)
            for i in range(end):
                x = target.layers[i].forward_full(x, cos, sin, swa, glob)
            h_0 = x
            h = x
            for lp in range(L):
                h_in = bridge.prepare_input(lp, h, h_0) if use_bridge else h
                xl = h_in
                for j in range(start, end):
                    xl = target.layers[j].forward_full(xl, cos, sin, swa, glob)
                if use_bridge:
                    h = bridge.apply_update(lp, h, h_0, xl)
                else:
                    a = alphas[min(lp, len(alphas) - 1)]
                    h = (h.float() + a * (xl.float() - h.float())).to(h.dtype)
            ht = h
            for j in range(end, len(target.layers)):
                ht = target.layers[j].forward_full(ht, cos, sin, swa, glob)
            ho = F.rms_norm(ht.float(), (ht.shape[-1],), target.output_norm, 1e-5).to(ht.dtype)
            logits = target.softcap_logits(ho[:, :-1, :])
            labels = seq[:, 1:]
            tot_nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum").item())
            tot_ok += int((logits.argmax(dim=-1) == labels).sum().item())
            tot_tok += int(labels.numel())
        nll = tot_nll / max(tot_tok, 1)
        return {"nll": round(nll, 5), "ppl": round(math.exp(min(nll, 20.0)), 4), "top1": round(tot_ok / max(tot_tok, 1), 5)}

    init_a = bridge.cfg.init_alphas
    td: dict[str, Any] = {"L0_baseline": _run_tf(False, 0, init_a)}
    b_nll = td["L0_baseline"]["nll"]
    for L in range(1, bridge.cfg.l_max + 1):
        zs = _run_tf(False, L, (init_a[min(L - 1, len(init_a) - 1)],))
        zs["delta_nll"] = round(zs["nll"] - b_nll, 5)
        td[f"L{L}_zeroshot"] = zs
        tr = _run_tf(True, L, init_a)
        tr["delta_nll"] = round(tr["nll"] - b_nll, 5)
        td[f"L{L}_bridge"] = tr

    dflash_rep: dict[str, Any] = {}
    if draft_dir and pathlib.Path(draft_dir).is_dir():
        dcfg = pilot.DraftCfg.from_hf_config(json.loads((pathlib.Path(draft_dir) / "config.json").read_text()))
        draft = pilot.TrainableDFlash2(dcfg).to(device=device, dtype=torch.bfloat16).eval()
        st_path = next(iter(sorted(pathlib.Path(draft_dir).glob("*.safetensors"))))
        pilot.load_assistant_weights(draft, st_path)
        for L in range(bridge.cfg.l_max + 1):
            lin_accs, tree_accs = [], []
            for seq in tf_seqs:
                full_ids = seq[0].tolist()
                if len(full_ids) < 64:
                    continue
                t_len = seq.shape[1]
                pos = torch.arange(t_len, device=device, dtype=torch.long)
                cos, sin = target._rope(pos)
                swa, glob = target._masks(pos, t_len)
                x = target.embed_text(seq)
                taps = {}
                for i, layer in enumerate(target.layers):
                    x = layer.forward_full(x, cos, sin, swa, glob)
                    if i in (1, 13, 25, 37, 49):
                        taps[i] = x
                    if L > 0 and i == end - 1:
                        h_0 = x
                        h = x
                        for lp in range(L):
                            h_in = bridge.prepare_input(lp, h, h_0)
                            xl = h_in
                            for j in range(start, end):
                                xl = target.layers[j].forward_full(xl, cos, sin, swa, glob)
                            h = bridge.apply_update(lp, h, h_0, xl)
                        x = h
                        if (end - 1) in (1, 13, 25, 37, 49):
                            taps[end - 1] = x
                ho = F.rms_norm(x.float(), (x.shape[-1],), target.output_norm, 1e-5).to(x.dtype)
                taps_cat = torch.cat([taps[k] for k in (1, 13, 25, 37, 49)], dim=-1)
                tgt_greedy = target.softcap_logits(ho[:, :-1, :]).argmax(dim=-1)[0].tolist()
                anchors = list(range(32, len(full_ids) - 16, 16))[:12]
                if not anchors:
                    continue
                max_ctx = max(anchors)
                draft_toks = torch.full((len(anchors), 16), dcfg.mask_token_id, dtype=torch.long, device=device)
                anchor_toks = torch.tensor([full_ids[a] for a in anchors], dtype=torch.long, device=device)
                draft_toks[:, 0] = anchor_toks
                noise_emb = target.embed_tokens(draft_toks).to(torch.bfloat16)
                h_prop = draft.forward_multiblock(
                    noise_emb, taps_cat[:, :max_ctx, :], torch.arange(max_ctx, device=device, dtype=torch.long),
                    torch.tensor(anchors, dtype=torch.long, device=device),
                )[:, 1:]
                unary = F.linear(h_prop.to(target.lm_head_w.dtype), target.lm_head_w).float()
                u_vals, cand_ids = torch.topk(unary, k=dcfg.selector_top_k, dim=-1)
                pair_scores = draft.candidate_selector.score(cand_ids, u_vals, h_prop, anchor_toks)
                lin_preds = pilot.decode_selector_greedy(cand_ids, pair_scores).cpu().tolist()
                for j, a_pos in enumerate(anchors):
                    gt = tgt_greedy[a_pos : a_pos + 15]
                    if len(gt) < 15:
                        continue
                    lin_a = 0
                    for d_i in range(15):
                        if lin_preds[j][d_i] == gt[d_i]:
                            lin_a += 1
                        else:
                            break
                    lin_accs.append(lin_a)
                    tree = tree_mod.build_beam_tree(cand_ids[j], pair_scores[j], budget=64, temp=1.0)
                    tree_accs.append(tree_mod.tree_accept_len(tree, gt))
            n = max(len(lin_accs), 1)
            dflash_rep[f"L{L}"] = {
                "n_anchors": len(lin_accs),
                "linear_M16_tokens_per_step": round(1.0 + sum(lin_accs) / n, 3),
                "tree64_tokens_per_step": round(1.0 + sum(tree_accs) / n, 3),
            }
        del draft
        torch.cuda.empty_cache()

    bridge.train()
    return {"three_domain": td, "dflash_compat": dflash_rep}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", required=True)
    ap.add_argument("--draft-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--excl-jsonl", nargs="*", default=[])
    ap.add_argument("--window-start", type=int, default=16)
    ap.add_argument("--window-end", type=int, default=28)
    ap.add_argument("--l-max", type=int, default=3)
    ap.add_argument("--rank", type=int, default=384)
    ap.add_argument("--init-alphas", default="0.30,0.20,0.15")
    ap.add_argument("--init-beta", type=float, default=0.15)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1536)
    ap.add_argument("--max-examples", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--hard-weight", type=float, default=2.0)
    ap.add_argument("--kl-weight", type=float, default=0.05)
    ap.add_argument("--val-every", type=int, default=50)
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
    sci = _load_sibling("exp_loop_science_a100")
    tree_mod = _load_sibling("exp_tree_verify_gonogo")

    target = pilot.MuseGlimmerTargetINT4.from_hf_dir(args.target_dir, device)
    bf16_mod.unpack_target_to_bf16(target)
    for p in target.parameters():
        p.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)
    print(f'[train_lb] {{"step": 12, "stage": "load_data", "vram_gib": {torch.cuda.memory_allocated()/(1024**3):.1f}}}', flush=True)

    excl_keys = build_exclusion_keys(args.excl_jsonl)
    half = args.max_examples // 2
    math_ex = _load_math_examples(tokenizer, excl_keys, half, args.seq_len)
    code_ex = _load_code_examples(tokenizer, excl_keys, args.max_examples - len(math_ex), args.seq_len)
    if len(code_ex) < args.max_examples - len(math_ex):
        math_ex += _load_math_examples(tokenizer, excl_keys, max(0, args.max_examples - len(math_ex) - len(code_ex)), args.seq_len)
    examples = math_ex + code_ex
    rng.shuffle(examples)
    val_n = min(32, max(12, len(examples) // 16))
    val_ex = examples[:val_n]
    train_ex = examples[val_n:]
    assert train_ex, "no training examples loaded"
    print(f"[train_lb] Total examples={len(examples)} (math={len(math_ex)}, code={len(code_ex)}, val={len(val_ex)}, train={len(train_ex)})", flush=True)

    alphas = tuple(float(x) for x in args.init_alphas.split(",") if x.strip())
    cfg = LoopBridgeConfig(
        d_model=6656, rank=args.rank, l_max=args.l_max,
        window_start=args.window_start, window_end=args.window_end,
        init_alphas=alphas, init_beta=args.init_beta, use_norm_match=False,
    )
    bridge = LoopBridge(cfg).to(device=device, dtype=torch.bfloat16)
    print(f"[train_lb] LoopBridge params={bridge.param_count():,} window=[{cfg.window_start},{cfg.window_end}) rank={cfg.rank} l_max={cfg.l_max}", flush=True)

    opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)

    v0 = _eval_val_losses(target, bridge, val_ex, device)
    print(f"[train_lb] step=0 val={v0}", flush=True)
    history: list[dict[str, Any]] = [{"step": 0, "val": v0}]
    best_mean = sum(v0[f"L{L}"] for L in range(1, cfg.l_max + 1)) / cfg.l_max
    best_path = out_dir / "loop_bridge.pt"
    save_loop_bridge(bridge, best_path, extra_meta={"step": 0, "val": v0})

    t0 = time.time()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        tot_loss = tot_ce = tot_kl = 0.0
        for _ in range(args.grad_accum):
            ids, plen = train_ex[rng.randrange(len(train_ex))]
            tok = torch.tensor([ids], dtype=torch.long, device=device)
            mask = torch.zeros_like(tok, dtype=torch.bool)
            mask[:, plen:] = True
            n_loops = rng.randint(1, cfg.l_max)
            h_out_l, h_out_0 = _forward_train_looped(target, bridge, tok, n_loops=n_loops, start=cfg.window_start, end=cfg.window_end)
            loss_v, ce_v, kl_v = _chunked_anchored_backward(
                target.softcap_logits, h_out_l, h_out_0, tok, mask,
                scale=1.0 / float(args.grad_accum),
                chunk_size=128,
                hard_weight=args.hard_weight,
                kl_weight=args.kl_weight,
            )
            tot_loss += loss_v
            tot_ce += ce_v
            tot_kl += kl_v
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 10 == 0 or step == 1:
            mem = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
            pct = 15 + int(72 * step / args.steps)
            print(
                f'[train_lb] {{"step": {pct}, "opt_step": {step}, "loss": {tot_loss:.4f}, '
                f'"ce": {tot_ce:.4f}, "kl": {tot_kl:.4f}, "lr": {sched.get_last_lr()[0]:.2e}, '
                f'"vram_gib": {mem:.1f}, "elapsed_s": {time.time()-t0:.1f}}}',
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            val = _eval_val_losses(target, bridge, val_ex, device)
            mean_l = sum(val[f"L{L}"] for L in range(1, cfg.l_max + 1)) / cfg.l_max
            history.append({"step": step, "val": val, "mean_loop_loss": round(mean_l, 5)})
            print(f"[train_lb] VAL step={step}: {val} (mean={mean_l:.5f}, best={best_mean:.5f})", flush=True)
            if mean_l < best_mean:
                best_mean = mean_l
                save_loop_bridge(bridge, best_path, extra_meta={"step": step, "val": val, "mean_loop_loss": mean_l})
            (out_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n")

    # Reload best checkpoint for fast 3-domain & DFlash-2 compatibility report
    from muse_opt.loop_bridge import load_loop_bridge
    best_bridge, best_meta = load_loop_bridge(best_path, map_location=device, dtype=torch.bfloat16)
    print('[train_lb] {"step": 92, "stage": "three_domain_and_dflash_val"}', flush=True)
    val_rep = _eval_three_domain_and_dflash(target, best_bridge, sci, tree_mod, pilot, tokenizer, args.draft_dir, device)

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "dataset_counts": {"math": len(math_ex), "code": len(code_ex), "val": len(val_ex), "train": len(train_ex)},
        "config": {
            "window": [cfg.window_start, cfg.window_end],
            "rank": cfg.rank, "l_max": cfg.l_max,
            "init_alphas": list(cfg.init_alphas), "init_beta": cfg.init_beta,
            "steps": args.steps, "lr": args.lr,
            "hard_weight": args.hard_weight, "kl_weight": args.kl_weight,
        },
        "best_meta": best_meta,
        "val_step0": v0,
        "val_best": best_meta.get("val"),
        **val_rep,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
