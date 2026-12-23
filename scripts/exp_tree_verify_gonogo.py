#!/usr/bin/env python3
"""Track A: DFlash-2 Tree Verification Go/No-Go Simulation on Vast A100 80 GB.

Loads BF16-unpacked Glimmer 1.5 target (`~51.9 GiB`) + stock BF16 DFlash-2 assistant
(`~3.5 GiB`, total `~56 GiB / 80 GiB`), generates greedy on-policy rollouts across
3 domains (code, LiveCodeBench Hard, multi-step math), extracts exact DFlash-2
`[15, 16]` candidates + `[15, 16, 16]` pairwise transition tables at strided
anchors, and simulates exact prefix-closed beam/tree verification vs linear M=16.

Usage:
  python3 scripts/exp_tree_verify_gonogo.py \
    --target-dir /workspace/target_int4 \
    --draft-dir /workspace/draft_assistant \
    --out-dir /workspace/run/tree_verify \
    --test6-jsonl /workspace/lcb_test6.jsonl
"""

from __future__ import annotations

import argparse
import heapq
import importlib.util
import json
import pathlib
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

CODE_PROMPTS = [
    "Write a Python function `lru_cache_class(capacity)` implementing an O(1) LRU cache with `get` and `put` methods.",
    "Fix a subtle bug in a Python parser that parses nested JSON-like dictionaries with escaped quotes and trailing commas. Write the complete corrected parser function.",
    "Refactor a Django-style queryset filter helper in Python to validate field lookups, support `__in` and `__icontains`, and avoid mutating the caller's dict.",
    "Write a Python function `diff_lines(old: str, new: str) -> str` that produces a clean unified-diff-like patch using Myers or LCS DP.",
    "Implement a thread-safe token bucket rate limiter in Python with monotonic time, burst capacity, and `acquire(tokens, timeout)`.",
    "Write a Python AST visitor that finds unused local variables inside functions while properly handling comprehensions, closures, and `global`/`nonlocal`.",
]

MATH_PROMPTS = [
    "Solve step by step: A train leaves Station A at 60 mph and another leaves Station B (300 miles away) at 40 mph toward each other. A bird flies back and forth between them at 80 mph until they meet. How far does the bird fly?",
    "Solve step by step: Find the number of positive integers less than 1000 that are divisible by 3 or 5, but not by 15, and whose digits sum to an even number.",
    "Solve step by step: In a triangle with sides 13, 14, and 15, find the area, the inradius, and the circumradius.",
    "Solve step by step: How many distinct ways can you tile a 2x8 rectangle using 1x2 dominoes and 2x2 squares?",
    "Solve step by step: Compute the sum of all solutions x in [0, 100] satisfying x ≡ 3 (mod 7) and x ≡ 5 (mod 11).",
    "Solve step by step: A box contains 5 red, 4 blue, and 3 green balls. You draw 3 balls without replacement. What is the exact probability that at least 2 are the same color?",
]


def _load_sibling(name: str):
    p = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_beam_tree(
    cand_ids: torch.Tensor,
    pair_scores: torch.Tensor,
    budget: int,
    *,
    temp: float = 1.0,
) -> dict[int, dict[int, int]]:
    """Build a prefix-closed tree of at most `budget` nodes (including root).

    Args:
        cand_ids: [L, K] int tensor of candidate token IDs per draft slot.
        pair_scores: [L, K, K] float tensor; for l=0, row p=0 uses the anchor token.
        budget: total node budget M (root counts as 1 node, so up to M-1 draft nodes).
        temp: softmax temperature applied to pairwise transition rows.
    Returns:
        children: dict mapping `node_id -> {token_id: child_node_id}` with root == 0.
    """
    l_dim, k_dim = cand_ids.shape
    cids = cand_ids.detach().cpu().tolist()
    ps = pair_scores.detach().float().cpu()
    if temp <= 0:
        raise ValueError("temp must be positive")
    log_p = F.log_softmax(ps / float(temp), dim=-1)

    children: dict[int, dict[int, int]] = {0: {}}
    if budget <= 1 or l_dim == 0:
        return children

    # Max-heap via negated cumulative log-prob: (-score, depth, parent_node, k_idx)
    heap: list[tuple[float, int, int, int]] = []
    for k in range(k_dim):
        heapq.heappush(heap, (-float(log_p[0, 0, k].item()), 0, 0, k))

    next_id = 1
    while heap and next_id < budget:
        neg_sc, depth, parent_id, k_idx = heapq.heappop(heap)
        tok = int(cids[depth][k_idx])
        p_map = children[parent_id]
        if tok in p_map:
            continue
        nid = next_id
        next_id += 1
        p_map[tok] = nid
        children[nid] = {}
        nd = depth + 1
        if nd < l_dim and next_id < budget:
            row = log_p[nd, k_idx]
            # Only push top-K candidates from this node
            for nk in range(k_dim):
                n_score = -neg_sc + float(row[nk].item())
                heapq.heappush(heap, (-n_score, nd, nid, nk))
    return children


def tree_accept_len(children: dict[int, dict[int, int]], true_next_tokens: list[int]) -> int:
    """Number of draft tokens matched greedily along the exact target continuation."""
    cur = 0
    matched = 0
    for tok in true_next_tokens:
        nxt = children.get(cur, {}).get(int(tok))
        if nxt is None:
            break
        cur = nxt
        matched += 1
    return matched


def oracle_topk_prefix_len(cand_ids: torch.Tensor, true_next_tokens: list[int]) -> int:
    cids = cand_ids.detach().cpu().tolist()
    matched = 0
    for depth, tok in enumerate(true_next_tokens):
        if depth >= len(cids) or int(tok) not in cids[depth]:
            break
        matched += 1
    return matched


def run_dry_run(out_dir: pathlib.Path) -> int:
    torch.manual_seed(0)
    l_dim, k_dim = 15, 16
    cand_ids = torch.arange(k_dim).unsqueeze(0).expand(l_dim, k_dim).clone()
    pair_scores = torch.randn(l_dim, k_dim, k_dim)
    # Plant a high-probability path [2, 5, 1, 7]
    pair_scores[0, 0, 2] = 10.0
    pair_scores[1, 2, 5] = 10.0
    pair_scores[2, 5, 1] = 10.0
    pair_scores[3, 1, 7] = 10.0
    # Alternate branch at depth 1: [2, 9, 3]
    pair_scores[1, 2, 9] = 9.0
    pair_scores[2, 9, 3] = 10.0

    t16 = build_beam_tree(cand_ids, pair_scores, budget=16, temp=1.0)
    t48 = build_beam_tree(cand_ids, pair_scores, budget=48, temp=1.0)
    assert len(t16) <= 16 and len(t48) <= 48
    assert tree_accept_len(t16, [2, 5, 1, 7, 0]) == 4
    assert tree_accept_len(t48, [2, 9, 3, 0]) >= 3
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {"dry_run": True, "nodes_16": len(t16), "nodes_48": len(t48), "ok": True}
    (out_dir / "tree_verify_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    return 0


def _find_assistant_safetensors(draft_dir: str | pathlib.Path) -> pathlib.Path:
    d = pathlib.Path(draft_dir)
    cands = sorted(d.glob("*.safetensors"))
    if not cands:
        raise FileNotFoundError(f"No .safetensors found in {d}")
    return cands[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", default="")
    ap.add_argument("--draft-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--test6-jsonl", default="")
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        return run_dry_run(out_dir)

    from transformers import AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('[tree] {"step": 25, "stage": "load_target_and_draft"}', flush=True)
    pilot = _load_sibling("train_dflash_lora_pilot")
    bf16_mod = _load_sibling("exp_bf16_pass1_showdown")
    s3b = _load_sibling("exp_stage3b_looping_and_awq3")

    target = pilot.MuseGlimmerTargetINT4.from_hf_dir(args.target_dir, device)
    bf16_mod.unpack_target_to_bf16(target)
    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)

    draft_cfg_path = pathlib.Path(args.draft_dir) / "config.json"
    dcfg = pilot.DraftCfg.from_hf_config(json.loads(draft_cfg_path.read_text()))
    draft = pilot.TrainableDFlash2(dcfg).to(device=device, dtype=torch.bfloat16).eval()
    st_path = _find_assistant_safetensors(args.draft_dir)
    n_t = pilot.load_assistant_weights(draft, st_path)
    mem_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[tree] loaded BF16 target + DFlash2 ({n_t} tensors) in {time.time() - t0:.1f}s | VRAM={mem_gib:.2f} GiB", flush=True)

    # Assemble 18 prompts across 3 domains
    lcb_prompts: list[str] = []
    if args.test6_jsonl and pathlib.Path(args.test6_jsonl).is_file():
        with open(args.test6_jsonl, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("difficulty") == "hard":
                    lcb_prompts.append(
                        "Solve this competitive programming problem concisely in Python:\n\n"
                        + (r.get("question_content") or "")[:2000]
                    )
                if len(lcb_prompts) >= 6:
                    break
    if len(lcb_prompts) < 6:
        lcb_prompts.extend(CODE_PROMPTS[: 6 - len(lcb_prompts)])

    tasks: list[tuple[str, str]] = (
        [("code", p) for p in CODE_PROMPTS]
        + [("lcb_hard", p) for p in lcb_prompts]
        + [("math", p) for p in MATH_PROMPTS]
    )

    budgets = [16, 24, 32, 48, 64, 96, 128]
    temps = [0.5, 1.0, 2.0]
    stats: dict[str, dict[str, list[int]]] = {}
    for dom in ("all", "code", "lcb_hard", "math"):
        stats[dom] = {"linear_M16": [], "oracle_K16": []}
        for temp in temps:
            for b in budgets:
                stats[dom][f"t{temp}_M{b}"] = []

    depth_hits: dict[str, list[int]] = {f"linear_M16": [0] * 15, "tree_t1.0_M64": [0] * 15, "oracle_K16": [0] * 15}
    n_anchors_total = 0

    for idx, (domain, prompt_text) in enumerate(tasks, start=1):
        step_now = 30 + int(60 * idx / len(tasks))
        print(f'[tree] {{"step": {step_now}, "task": "{idx}/{len(tasks)}", "domain": "{domain}"}}', flush=True)

        msgs = [
            {"role": "system", "content": "You are a concise expert assistant."},
            {"role": "user", "content": prompt_text},
        ]
        try:
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low"
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        p_ids = tokenizer.encode(rendered, add_special_tokens=True)
        if len(p_ids) > 1024:
            p_ids = p_ids[:1024]
        p_len = len(p_ids)

        # 1. Greedy on-policy target rollout (BF16 KV cache)
        max_len = p_len + args.max_new_tokens + 4
        base_kv, pass_kvs = s3b.alloc_multi_loop_kv_cache(target, max_len, device, None, 0)
        gen_ids: list[int] = []
        with torch.no_grad():
            p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            h = s3b.forward_step_kv_multi_loop(target, p_t, 0, base_kv, pass_kvs, loop_window=None, alpha=0.0, n_loops=0)
            nxt = int(target.softcap_logits(h[:, -1:, :]).argmax(dim=-1).item())
            pos = p_len
            for _ in range(args.max_new_tokens):
                gen_ids.append(nxt)
                if nxt in (200001, 200008):
                    break
                t_in = torch.tensor([[nxt]], dtype=torch.long, device=device)
                h = s3b.forward_step_kv_multi_loop(target, t_in, pos, base_kv, pass_kvs, loop_window=None, alpha=0.0, n_loops=0)
                pos += 1
                nxt = int(target.softcap_logits(h[:, -1:, :]).argmax(dim=-1).item())

        full_ids = p_ids + gen_ids
        if len(gen_ids) < 20:
            continue

        # 2. Extract exact tapped target hidden states across full sequence once
        with torch.no_grad():
            full_t = torch.tensor([full_ids], dtype=torch.long, device=device)
            taps, _ = target.forward_teacher(full_t)  # [1, T, 5*D]

        # 3. Pick strided anchors inside generated region with full 15-token ground truth
        max_anchor = len(full_ids) - 16
        anchors = list(range(p_len, max_anchor + 1, args.stride))
        if not anchors:
            continue
        m_blk = len(anchors)
        max_ctx = max(anchors)
        with torch.no_grad():
            draft_toks = torch.full((m_blk, 16), dcfg.mask_token_id, dtype=torch.long, device=device)
            anchor_toks = torch.tensor([full_ids[a] for a in anchors], dtype=torch.long, device=device)
            draft_toks[:, 0] = anchor_toks
            noise_emb = target.embed_tokens(draft_toks).to(torch.bfloat16)
            ctx_pos = torch.arange(max_ctx, device=device, dtype=torch.long)
            blk_starts = torch.tensor(anchors, dtype=torch.long, device=device)
            # Run DFlash-2 draft across all anchors in one shared context pass (chunk by 16 to keep VRAM low)
            for c0 in range(0, m_blk, 16):
                c1 = min(m_blk, c0 + 16)
                h_prop = draft.forward_multiblock(
                    noise_emb[c0:c1], taps[:, :max_ctx, :], ctx_pos, blk_starts[c0:c1]
                )[:, 1:]  # [mb, 15, D]
                unary = F.linear(h_prop.to(target.lm_head_w.dtype), target.lm_head_w).float()
                u_vals, cand_ids = torch.topk(unary, k=dcfg.selector_top_k, dim=-1)
                pair_scores = draft.candidate_selector.score(
                    cand_ids, u_vals, h_prop, anchor_toks[c0:c1]
                )
                lin_preds = pilot.decode_selector_greedy(cand_ids, pair_scores).cpu().tolist()
                for j in range(c1 - c0):
                    a_pos = anchors[c0 + j]
                    gt = full_ids[a_pos + 1 : a_pos + 16]
                    # Linear M=16 baseline
                    lin_acc = 0
                    for d_i in range(15):
                        if lin_preds[j][d_i] == gt[d_i]:
                            lin_acc += 1
                        else:
                            break
                    for d_i in range(lin_acc):
                        depth_hits["linear_M16"][d_i] += 1
                    or_acc = oracle_topk_prefix_len(cand_ids[j], gt)
                    for d_i in range(or_acc):
                        depth_hits["oracle_K16"][d_i] += 1

                    for dom in ("all", domain):
                        stats[dom]["linear_M16"].append(lin_acc)
                        stats[dom]["oracle_K16"].append(or_acc)

                    for temp in temps:
                        for b in budgets:
                            tree = build_beam_tree(cand_ids[j], pair_scores[j], budget=b, temp=temp)
                            t_acc = tree_accept_len(tree, gt)
                            for dom in ("all", domain):
                                stats[dom][f"t{temp}_M{b}"].append(t_acc)
                            if temp == 1.0 and b == 64:
                                for d_i in range(t_acc):
                                    depth_hits["tree_t1.0_M64"][d_i] += 1
                    n_anchors_total += 1
        del taps
        torch.cuda.empty_cache()

    def _summarize(dom_stats: dict[str, list[int]]) -> dict[str, Any]:
        lin_mean = sum(dom_stats["linear_M16"]) / max(len(dom_stats["linear_M16"]), 1)
        lin_tot = 1.0 + lin_mean  # includes anchor token emitted per step
        out: dict[str, Any] = {
            "n_anchors": len(dom_stats["linear_M16"]),
            "linear_M16": {"mean_draft_match": round(lin_mean, 4), "tokens_per_step": round(lin_tot, 4), "ratio_vs_linear": 1.0},
            "oracle_K16": {
                "mean_draft_match": round(sum(dom_stats["oracle_K16"]) / max(len(dom_stats["oracle_K16"]), 1), 4),
                "tokens_per_step": round(1.0 + sum(dom_stats["oracle_K16"]) / max(len(dom_stats["oracle_K16"]), 1), 4),
                "ratio_vs_linear": round((1.0 + sum(dom_stats["oracle_K16"]) / max(len(dom_stats["oracle_K16"]), 1)) / max(lin_tot, 1e-6), 4),
            },
        }
        for key, vals in dom_stats.items():
            if key in ("linear_M16", "oracle_K16"):
                continue
            m = sum(vals) / max(len(vals), 1)
            tps = 1.0 + m
            out[key] = {
                "mean_draft_match": round(m, 4),
                "tokens_per_step": round(tps, 4),
                "ratio_vs_linear": round(tps / max(lin_tot, 1e-6), 4),
            }
        return out

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "vram_gib": round(mem_gib, 2),
        "n_tasks": len(tasks),
        "n_anchors": n_anchors_total,
        "summary": {dom: _summarize(st) for dom, st in stats.items()},
        "depth_hit_rates": {
            k: [round(v / max(n_anchors_total, 1), 4) for v in arr]
            for k, arr in depth_hits.items()
        },
    }
    (out_dir / "tree_verify_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[tree] wrote {out_dir / 'tree_verify_report.json'} ({report['elapsed_s']:.1f}s, {n_anchors_total} anchors)", flush=True)
    print(json.dumps(report["summary"]["all"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
