#!/usr/bin/env python3
"""Evaluate trained LoopBridge checkpoint across L=0,1,2,3 on held-out math & DFlash-2.

Runs batched greedy generation with isolated pass-k virtual KV caches and checks:
  - AIME 2025 (n=30, reasoning_effort="high", max_new_tokens=6144)
  - MATH-500 L5 (n=48, reasoning_effort="high", max_new_tokens=4096)
  - DFlash-2 tree=64 simulated acceptance (if --draft-dir is provided)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from muse_opt.loop_bridge import LoopBridge, load_loop_bridge  # noqa: E402


def _load_sibling(name: str):
    p = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def _forward_step_batched_bridge(
    target,
    bridge: LoopBridge | None,
    n_loops: int,
    tokens: torch.Tensor,
    positions: torch.Tensor,
    swa_mask: torch.Tensor,
    glob_mask: torch.Tensor,
    pos_offset: int,
    base_kv,
    pass_kvs,
    sci,
) -> torch.Tensor:
    cos, sin = sci._rope_batched(target.inv_freq, positions)
    x = target.embed_text(tokens)
    do_loop = bridge is not None and n_loops > 0
    start = bridge.cfg.window_start if do_loop else -1
    end = bridge.cfg.window_end if do_loop else -1
    for i, layer in enumerate(target.layers):
        k_c, v_c = base_kv[i]
        x = layer.forward_kv(x, cos, sin, swa_mask, glob_mask, pos_offset, k_c, v_c)
        if do_loop and i == end - 1:
            h_0 = x
            h = x
            for lp in range(n_loops):
                h_in = bridge.prepare_input(lp, h, h_0)
                x_loop = h_in
                for off, j in enumerate(range(start, end)):
                    k2, v2 = pass_kvs[lp][off]
                    x_loop = target.layers[j].forward_kv(x_loop, cos, sin, swa_mask, glob_mask, pos_offset, k2, v2)
                h = bridge.apply_update(lp, h, h_0, x_loop)
            x = h
    return F.rms_norm(x.float(), (x.shape[-1],), target.output_norm, 1e-5).to(x.dtype)


@torch.no_grad()
def batched_greedy_generate_bridge(
    target,
    bridge: LoopBridge | None,
    n_loops: int,
    prompts_ids: list[list[int]],
    sci,
    *,
    max_new_tokens: int = 4096,
    eos_ids: tuple[int, ...] = (200001, 200008),
    pad_token_id: int = 0,
) -> tuple[list[list[int]], dict[str, float]]:
    b = len(prompts_ids)
    device = target.lm_head_w.device
    kv_dtype = target.lm_head_w.dtype
    lens = [len(p) for p in prompts_ids]
    l_max = max(lens)
    max_len = l_max + max_new_tokens + 2

    toks = torch.full((b, l_max), pad_token_id, dtype=torch.long, device=device)
    valid_kv = torch.zeros((b, max_len), dtype=torch.bool, device=device)
    pos_pre = torch.zeros((b, l_max), dtype=torch.long, device=device)
    for i, p in enumerate(prompts_ids):
        pad = l_max - len(p)
        toks[i, pad:] = torch.tensor(p, dtype=torch.long, device=device)
        valid_kv[i, pad:l_max] = True
        pos_pre[i, pad:] = torch.arange(len(p), dtype=torch.long, device=device)

    base_kv = [
        (torch.empty((b, 2, max_len, 128), dtype=kv_dtype, device=device), torch.empty((b, 2, max_len, 128), dtype=kv_dtype, device=device))
        for _ in range(len(target.layers))
    ]
    pass_kvs = []
    if bridge is not None and n_loops > 0:
        w = bridge.cfg.window_end - bridge.cfg.window_start
        pass_kvs = [
            [(torch.empty((b, 2, max_len, 128), dtype=kv_dtype, device=device), torch.empty((b, 2, max_len, 128), dtype=kv_dtype, device=device)) for _ in range(w)]
            for _ in range(n_loops)
        ]

    t0 = time.time()
    swa, glob = sci._masks_prefill_batched(valid_kv[:, :l_max], target.sliding_window)
    h = _forward_step_batched_bridge(target, bridge, n_loops, toks, pos_pre, swa, glob, 0, base_kv, pass_kvs, sci)
    nxt = target.softcap_logits(h[:, -1:, :]).argmax(dim=-1).squeeze(-1)
    t_pre = time.time() - t0

    outs: list[list[int]] = [[] for _ in range(b)]
    finished = [False] * b
    eos_set = set(eos_ids)
    for i in range(b):
        tid = int(nxt[i].item())
        if tid in eos_set:
            finished[i] = True
        else:
            outs[i].append(tid)

    cur_lens = torch.tensor(lens, dtype=torch.long, device=device)
    t_dec0 = time.time()
    steps = 0
    for step in range(max_new_tokens - 1):
        if all(finished):
            break
        k_pos = l_max + step
        valid_kv[:, k_pos] = True
        pos_dec = (cur_lens + step).unsqueeze(1)
        swa_d, glob_d = sci._masks_decode_batched(valid_kv[:, : k_pos + 1], target.sliding_window)
        h = _forward_step_batched_bridge(target, bridge, n_loops, nxt.unsqueeze(1), pos_dec, swa_d, glob_d, k_pos, base_kv, pass_kvs, sci)
        nxt = target.softcap_logits(h[:, -1:, :]).argmax(dim=-1).squeeze(-1)
        steps += 1
        for i in range(b):
            if finished[i]:
                continue
            tid = int(nxt[i].item())
            if tid in eos_set:
                finished[i] = True
            else:
                outs[i].append(tid)
    t_dec = time.time() - t_dec0
    del base_kv, pass_kvs
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return outs, {"prefill_s": round(t_pre, 3), "decode_s": round(t_dec, 3), "steps": steps, "ms_per_step": round(1000.0 * t_dec / max(steps, 1), 2)}


@torch.no_grad()
def _eval_dflash_bridge(target, bridge: LoopBridge, draft, dcfg, tree_mod, pilot, tf_seqs, l_max: int, device: torch.device):
    out = {}
    start, end = bridge.cfg.window_start, bridge.cfg.window_end
    for L in range(l_max + 1):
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
            h_out = F.rms_norm(x.float(), (x.shape[-1],), target.output_norm, 1e-5).to(x.dtype)
            taps_cat = torch.cat([taps[k] for k in (1, 13, 25, 37, 49)], dim=-1)
            target_greedy = target.softcap_logits(h_out[:, :-1, :]).argmax(dim=-1)[0].tolist()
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
                gt = target_greedy[a_pos : a_pos + 15]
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
        out[f"L{L}"] = {
            "n_anchors": len(lin_accs),
            "linear_M16_tokens_per_step": round(1.0 + sum(lin_accs) / n, 3),
            "tree64_tokens_per_step": round(1.0 + sum(tree_accs) / n, 3),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", required=True)
    ap.add_argument("--bridge-ckpt", required=True)
    ap.add_argument("--draft-dir", default="")
    ap.add_argument("--math500-jsonl", default="")
    ap.add_argument("--aime-jsonl", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--math-limit", type=int, default=48)
    ap.add_argument("--aime-offset", type=int, default=30)
    ap.add_argument("--aime-limit", type=int, default=30)
    ap.add_argument("--math-max-tokens", type=int, default=4096)
    ap.add_argument("--aime-max-tokens", type=int, default=6144)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pilot = _load_sibling("train_dflash_lora_pilot")
    bf16_mod = _load_sibling("exp_bf16_pass1_showdown")
    sci = _load_sibling("exp_loop_science_a100")
    tree_mod = _load_sibling("exp_tree_verify_gonogo")
    eval_mod = _load_sibling("eval_reasoning_suite")

    target = pilot.MuseGlimmerTargetINT4.from_hf_dir(args.target_dir, device)
    bf16_mod.unpack_target_to_bf16(target)
    bridge, meta = load_loop_bridge(args.bridge_ckpt, map_location=device, dtype=torch.bfloat16)
    bridge.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)
    print(f"[eval_lb] loaded LoopBridge ckpt={args.bridge_ckpt} meta={meta} window=[{bridge.cfg.window_start},{bridge.cfg.window_end}) l_max={bridge.cfg.l_max}", flush=True)

    dflash_rep = {}
    if args.draft_dir and pathlib.Path(args.draft_dir).is_dir():
        tf_seqs = [torch.tensor([tokenizer.encode(t, add_special_tokens=True)[:768]], dtype=torch.long, device=device) for t in sci.MATH_SAMPLE_TEXTS + sci.CODE_SAMPLE_TEXTS + sci.SWE_PATCH_TEXTS]
        dcfg = pilot.DraftCfg.from_hf_config(json.loads((pathlib.Path(args.draft_dir) / "config.json").read_text()))
        draft = pilot.TrainableDFlash2(dcfg).to(device=device, dtype=torch.bfloat16).eval()
        st_path = next(iter(sorted(pathlib.Path(args.draft_dir).glob("*.safetensors"))))
        pilot.load_assistant_weights(draft, st_path)
        dflash_rep = _eval_dflash_bridge(target, bridge, draft, dcfg, tree_mod, pilot, tf_seqs, bridge.cfg.l_max, device)
        print("[eval_lb] DFlash-2:", json.dumps(dflash_rep, indent=2), flush=True)
        del draft
        torch.cuda.empty_cache()

    math_rows = [json.loads(l) for l in pathlib.Path(args.math500_jsonl).read_text().splitlines() if l.strip()][: args.math_limit] if args.math500_jsonl else []
    aime_all = [json.loads(l) for l in pathlib.Path(args.aime_jsonl).read_text().splitlines() if l.strip()] if args.aime_jsonl else []
    aime_rows = aime_all[args.aime_offset : args.aime_offset + args.aime_limit]

    def _run_split(rows, is_aime, max_new, L):
        if not rows:
            return None
        prompts = [tokenizer.encode(sci._format_math_prompt(tokenizer, r["problem"], is_aime=is_aime, reasoning_effort="high"), add_special_tokens=True) for r in rows]
        bs = min(args.batch_size, 12 if L >= 3 else 16)
        ok_ids, recs, tot_tok, tot_s, tot_steps, n_trunc = [], [], 0, 0.0, 0, 0
        for b0 in range(0, len(rows), bs):
            cr, cp = rows[b0 : b0 + bs], prompts[b0 : b0 + bs]
            outs, tm = batched_greedy_generate_bridge(target, None if L == 0 else bridge, L, cp, sci, max_new_tokens=max_new)
            tot_s += tm["decode_s"]
            tot_steps += tm["steps"]
            for r, gids in zip(cr, outs):
                raw = tokenizer.decode(gids, skip_special_tokens=False)
                ft = raw
                for mk in ("<|channel|>final<|message|>", "</think>", "<|end_thought|>"):
                    if mk in ft:
                        ft = ft.rsplit(mk, 1)[-1]
                pred = eval_mod.extract_answer(ft, is_aime=is_aime) or eval_mod.extract_answer(raw, is_aime=is_aime)
                ok = eval_mod.answers_equal(pred, str(r["answer"]), is_aime=is_aime)
                if ok:
                    ok_ids.append(str(r["id"]))
                if len(gids) >= max_new:
                    n_trunc += 1
                tot_tok += len(gids)
                recs.append({"id": str(r["id"]), "gold": str(r["answer"]), "pred": pred, "correct": bool(ok), "out_tokens": len(gids), "truncated": len(gids) >= max_new})
        return {
            "correct": len(ok_ids), "total": len(rows), "accuracy": round(len(ok_ids) / len(rows), 4),
            "passed_ids": sorted(ok_ids), "truncated": n_trunc, "avg_out_tokens": round(tot_tok / len(rows), 1),
            "decode_s": round(tot_s, 1), "ms_per_step": round(1000.0 * tot_s / max(tot_steps, 1), 2), "records": recs,
        }

    results: dict[str, Any] = {}
    base_m: set[str] = set()
    base_a: set[str] = set()
    for L in range(bridge.cfg.l_max + 1):
        tc = time.time()
        mr = _run_split(math_rows, False, args.math_max_tokens, L)
        ar = _run_split(aime_rows, True, args.aime_max_tokens, L)
        if L == 0:
            if mr: base_m = set(mr["passed_ids"])
            if ar: base_a = set(ar["passed_ids"])
        if mr:
            ms = set(mr["passed_ids"]); mr["flips"] = sorted(ms - base_m); mr["regress"] = sorted(base_m - ms)
        if ar:
            aset = set(ar["passed_ids"]); ar["flips"] = sorted(aset - base_a); ar["regress"] = sorted(base_a - aset)
        results[f"L{L}"] = {"math500_l5": mr, "aime_25": ar, "wall_s": round(time.time() - tc, 1)}
        (out_dir / "eval_progress.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"[eval_lb] L={L} | MATH={mr['correct']}/{mr['total'] if mr else 0} (+{len(mr['flips'])}/-{len(mr['regress'])}) | AIME25={ar['correct']}/{ar['total'] if ar else 0} (+{len(ar['flips'])}/-{len(ar['regress'])}) | t={results[f'L{L}']['wall_s']:.1f}s", flush=True)

    summary = {
        "bridge_meta": meta,
        "dflash_compat": dflash_rep,
        "results": {
            k: {
                "wall_s": v["wall_s"],
                "math500_l5": {kk: vv for kk, vv in v["math500_l5"].items() if kk != "records"} if v["math500_l5"] else None,
                "aime_25": {kk: vv for kk, vv in v["aime_25"].items() if kk != "records"} if v["aime_25"] else None,
            }
            for k, v in results.items()
        },
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
