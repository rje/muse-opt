#!/usr/bin/env python3
"""A100 80 GB Multi-Layer End-to-End Frontier Quality Gates (Glimmer 1.5 BF16).

Evaluates all THREE frontier GO tracks simultaneously across all 52 layers:
  Gate 1 — TidalDecode (3 full-scan / 2 full-scan layers) + MOIRA/Quest (0 full-scan
           layers, exact min/max block-64 upper bound) simultaneous 13-global-layer
           sparse decode on 32K & 64K 3-needle code+haystack prompts.
  Gate 2 — XAttention prefill (real antidiagonal stride-8 block-64 scorer) applied
           simultaneously across all 13 global layers at sp in [0.50, 0.70, 0.80, 0.85]
           on 32K & 64K 3-needle prompts.
  Gate 3 — TEAL block-union & calibration-permuted BLOCK_K=128 tile sparsity (M=1, 16, 64)
           for both offload24 (even layers 2..48) and all52 at sp in [0.30, 0.40, 0.50, 0.60].

Usage:
  python3 scripts/exp_frontier_quality_v2.py --target-dir /workspace/target_int4 --out-dir /workspace/run
  python3 scripts/exp_frontier_quality_v2.py --dry-run --out-dir /tmp/qual_v2_dry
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

OFFLOAD_24 = set(range(2, 50, 2))
GLOBAL_LAYERS = [i for i in range(52) if (i % 4) == 3]  # 3,7,11,...,51 (13 NoPE global layers)
BLOCK_N = 64
SINK_BLOCKS = 4   # first 256 tokens always visible
LOCAL_BLOCKS = 8  # last 512 tokens always visible

CAL_TEXTS = [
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
        "Add TTL expiration, hit/miss counters, thread safety, and a unit test suite.\n"
        "Use a monotonic clock and make sure expired entries do not count toward capacity.\n",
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
]

EVAL_TEXTS = [
    (
        "math_proof",
        "Solve step by step: Let a_0=1, a_1=1, a_n = a_{n-1} + 2 a_{n-2}. "
        "Derive the closed form, compute a_12, and count distinct tilings of a 2x12 board "
        "using 1x2 dominoes and 2x2 squares. Double-check every arithmetic step carefully.\n",
    ),
    (
        "code_scheduler",
        "Design a fair weighted token-bucket scheduler in Python for multi-tenant RPC traffic.\n"
        "class TenantBucket:\n"
        "    def __init__(self, rate: float, burst: float, weight: float = 1.0):\n"
        "        self.rate = rate; self.burst = burst; self.weight = weight\n"
        "        self.tokens = burst; self.last_ts = 0.0\n"
        "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
        "        elapsed = max(0.0, now - self.last_ts)\n"
        "        self.tokens = min(self.burst, self.tokens + elapsed * self.rate)\n"
        "        self.last_ts = now\n"
        "        if self.tokens >= cost:\n"
        "            self.tokens -= cost; return True\n"
        "        return False\n"
        "Extend it with deficit round-robin borrowing when a tenant is idle.\n",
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


def _rotate_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    x1, x2 = xf.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


def _rope_slice(inv_freq: torch.Tensor, pos: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = torch.outer(pos.float(), inv_freq.float())
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def _build_3needle_prompt(tokenizer, target_tokens: int, seed: int) -> tuple[torch.Tensor, dict[str, str]]:
    rng = random.Random(seed)
    needles = {
        "early_grpc_port": str(rng.randint(20000, 62000)),
        "mid_retry_backoff_ms": str(rng.randint(10000, 95000)),
        "late_schema_magic_token": f"WAL_{rng.randrange(16**8):08X}",
    }
    snippet_a = (
        "def reconcile_shard(shard_id: int, records: list[dict]) -> dict:\n"
        "    checksum = 0\n"
        "    for r in records:\n"
        "        checksum = (checksum * 131 + int(r.get('seq', 0))) & 0xFFFFFFFF\n"
        "    return {'shard': shard_id, 'count': len(records), 'checksum': checksum}\n\n"
    )
    snippet_b = (
        "class RetryConfig:\n"
        "    def __init__(self, attempts: int = 4, jitter: bool = True):\n"
        "        self.attempts = attempts\n"
        "        self.jitter = jitter\n"
        "    def delay_ms(self, n: int) -> int:\n"
        "        return min(30000, 250 * (2 ** n))\n\n"
    )
    snippet_c = (
        "def verify_manifest(entries: list[str]) -> bool:\n"
        "    seen = set()\n"
        "    for name in entries:\n"
        "        if name in seen or not name.strip():\n"
        "            return False\n"
        "        seen.add(name)\n"
        "    return len(seen) > 0\n\n"
    )
    chunks = []
    for i in range(max(120, target_tokens // 48)):
        base = (snippet_a, snippet_b, snippet_c)[i % 3]
        chunks.append(f"# module_{i:04d}.py\n" + base)

    n = len(chunks)
    chunks[int(n * 0.15)] += f"# config/grpc.yaml: early_grpc_port = {needles['early_grpc_port']}\n\n"
    chunks[int(n * 0.50)] += f"# core/scheduler/retry.cpp: const int MAX_RETRY_BACKOFF_MS = {needles['mid_retry_backoff_ms']};\n\n"
    chunks[int(n * 0.85)] += f"# storage/wal_header.py: SCHEMA_MAGIC_TOKEN = \"{needles['late_schema_magic_token']}\"\n\n"

    question = (
        "\n\nReturn a single-line JSON object with exact keys "
        "early_grpc_port (int), mid_retry_backoff_ms (int), and late_schema_magic_token (str) "
        "copied verbatim from the comments above. JSON only:\n"
    )
    body_ids = tokenizer.encode("".join(chunks), add_special_tokens=False)
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    max_body = max(1024, target_tokens - len(q_ids) - 16)
    if len(body_ids) > max_body:
        # Preserve 15%, 50%, 85% needle positions proportionally via trimming tail only when needed.
        # Compute per-chunk token counts once for safe fit.
        keep = []
        total = 0
        for c in chunks:
            toks = tokenizer.encode(c, add_special_tokens=False)
            if total + len(toks) > max_body:
                break
            keep.append(c)
            total += len(toks)
        # Re-insert needles into the kept window at exact 15/50/85% positions.
        body_ids = tokenizer.encode("".join(keep), add_special_tokens=False)
        n1 = tokenizer.encode(f"\n# early_grpc_port = {needles['early_grpc_port']}\n", add_special_tokens=False)
        n2 = tokenizer.encode(f"\n# MAX_RETRY_BACKOFF_MS = {needles['mid_retry_backoff_ms']}\n", add_special_tokens=False)
        n3 = tokenizer.encode(f"\n# SCHEMA_MAGIC_TOKEN = \"{needles['late_schema_magic_token']}\"\n", add_special_tokens=False)
        p1, p2, p3 = int(len(body_ids) * 0.15), int(len(body_ids) * 0.50), int(len(body_ids) * 0.85)
        body_ids = body_ids[:p1] + n1 + body_ids[p1:p2] + n2 + body_ids[p2:p3] + n3 + body_ids[p3:]
        body_ids = body_ids[:max_body]
    ids = torch.tensor([body_ids + q_ids], dtype=torch.long)
    return ids, needles


def _kl_and_top1(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> dict[str, float]:
    r = ref_logits.float()
    c = cand_logits.float()
    top1 = (r.argmax(dim=-1) == c.argmax(dim=-1)).float().mean().item()
    lp_r = F.log_softmax(r, dim=-1)
    lp_c = F.log_softmax(c, dim=-1)
    kl = (lp_r.exp() * (lp_r - lp_c)).sum(dim=-1).mean().item()
    return {"top1_agree_pct": round(top1 * 100.0, 2), "mean_kl": round(kl, 5)}


def _score_needles(text: str, needles: dict[str, str]) -> dict[str, Any]:
    hits = {k: (v in text) for k, v in needles.items()}
    return {"needle_hits": sum(hits.values()), "needle_total": len(hits), "needle_map": hits}


def _select_antidiag_xattn_blocks(
    q: torch.Tensor,
    k_all: torch.Tensor,
    pos_start: int,
    pos_end: int,
    sparsity: float,
    scale: float,
) -> list[torch.Tensor]:
    """For each 64-token query block in [pos_start, pos_end), return selected block-64 indices."""
    t_q = pos_end - pos_start
    n_q_blk = (t_q + BLOCK_N - 1) // BLOCK_N
    n_k_blk_full = pos_end // BLOCK_N
    selected_per_qblk: list[torch.Tensor] = []
    idx_a = torch.arange(0, BLOCK_N, 8, device=q.device)
    idx_b = BLOCK_N - 1 - idx_a  # antidiagonal stride-8 indices

    for qb in range(n_q_blk):
        qs = qb * BLOCK_N
        qe = min(t_q, qs + BLOCK_N)
        q_abs_end = pos_start + qe
        n_causal_blk = (q_abs_end + BLOCK_N - 1) // BLOCK_N
        if n_causal_blk <= SINK_BLOCKS + LOCAL_BLOCKS + 2 or sparsity <= 0.0:
            selected_per_qblk.append(torch.arange(n_causal_blk, device=q.device))
            continue
        # Score only full blocks strictly before local window, after sink window.
        mid_start = SINK_BLOCKS
        mid_end = max(mid_start, n_causal_blk - LOCAL_BLOCKS)
        n_mid = mid_end - mid_start
        # Always keep sink + local + diagonal block.
        fixed = torch.cat([
            torch.arange(0, min(SINK_BLOCKS, n_causal_blk), device=q.device),
            torch.arange(mid_end, n_causal_blk, device=q.device),
        ])
        if n_mid <= 0:
            selected_per_qblk.append(fixed.unique(sorted=True))
            continue
        n_keep_mid = max(1, int(round(n_mid * (1.0 - sparsity))))
        # Use antidiagonal stride-8 query rows inside block (clamped for tail partial chunk).
        r_loc = idx_a[idx_a < (qe - qs)]
        c_loc = idx_b[: r_loc.numel()]
        q_sub = q[0, :, qs + r_loc, :].float()  # [32, A, D]
        # Gather K across [mid_start..mid_end) at the matching antidiagonal column offsets.
        blk_ids = torch.arange(mid_start, mid_end, device=q.device)  # [n_mid]
        k_pos = blk_ids[:, None] * BLOCK_N + c_loc[None, :]  # [n_mid, A]
        k_sub = k_all[0, :, k_pos.reshape(-1), :].float().view(2, n_mid, c_loc.numel(), 128)
        # Elementwise dot per antidiagonal pair (true XAttention proxy, O(n_mid * A * D)).
        q_g = q_sub.view(2, 16, r_loc.numel(), 128)  # [2, 16, A, D]
        dots = (q_g[:, :, None, :, :] * k_sub[:, None, :, :, :]).sum(dim=-1) * scale  # [2, 16, n_mid, A]
        blk_scores = torch.exp(dots - dots.max(dim=2, keepdim=True).values).sum(dim=(1, 3)).mean(dim=0)  # [n_mid]
        top_mid = mid_start + torch.topk(blk_scores, min(n_keep_mid, n_mid)).indices
        sel = torch.cat([fixed, top_mid]).unique(sorted=True)
        selected_per_qblk.append(sel)
    return selected_per_qblk


def _sparse_prefill_global_attn(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    pos_start: int,
    pos_end: int,
    sparsity: float,
    scale: float,
) -> torch.Tensor:
    """Compute global attention for query chunk [pos_start, pos_end) using XAttention block selection."""
    t_q = pos_end - pos_start
    sel_list = _select_antidiag_xattn_blocks(q, k_all, pos_start, pos_end, sparsity, scale)
    outs = []
    offs = torch.arange(BLOCK_N, device=q.device)
    for qb, blk_ids in enumerate(sel_list):
        qs = qb * BLOCK_N
        qe = min(t_q, qs + BLOCK_N)
        q_blk = q[:, :, qs:qe, :]  # [1, 32, bq, D]
        tok_idx = (blk_ids[:, None] * BLOCK_N + offs[None, :]).reshape(-1)
        tok_idx = tok_idx[tok_idx < pos_end]
        k_sel = k_all[:, :, tok_idx, :]
        v_sel = v_all[:, :, tok_idx, :]
        q_pos = torch.arange(pos_start + qs, pos_start + qe, device=q.device)[:, None]
        mask = (tok_idx[None, :] <= q_pos)[None, None, :, :]
        y = F.scaled_dot_product_attention(
            q_blk, k_sel, v_sel, attn_mask=mask, is_causal=False, enable_gqa=True, scale=scale
        )
        outs.append(y)
    return torch.cat(outs, dim=2)


def _compute_kv_block_minmax(k_all: torch.Tensor, n_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-block-64 min/max K summaries [2, n_blocks, D] for MOIRA/Quest upper bound."""
    n_blk = (n_tokens + BLOCK_N - 1) // BLOCK_N
    pad = n_blk * BLOCK_N - n_tokens
    k_g = k_all[0, :, :n_tokens, :]  # [2, n_tokens, D]
    if pad > 0:
        k_g = torch.cat([k_g, k_g[:, -1:, :].expand(-1, pad, -1)], dim=1)
    k_blk = k_g.view(2, n_blk, BLOCK_N, 128)
    return k_blk.amin(dim=2), k_blk.amax(dim=2)


def _select_blocks_from_full_scores(q: torch.Tensor, k_all: torch.Tensor, n_tokens: int, top_k: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact dense decode attention and return (y, selected_block_indices [2, n_sel_blk])."""
    k_t = k_all[:, :, :n_tokens, :]
    n_blk = (n_tokens + BLOCK_N - 1) // BLOCK_N
    n_keep_blk = max(1, min(n_blk, top_k // BLOCK_N))
    # Compute block scores per KV head via chunked matmul to keep memory bounded.
    q_g = q[0].view(2, 16, 1, 128).float()  # [2, 16, 1, D]
    # [2, 16, n_tokens]
    logits = torch.einsum("hgd,hnd->hgn", q_g.squeeze(2), k_t[0].float()) * scale
    probs = F.softmax(logits, dim=-1)  # [2, 16, n_tokens]
    # Max/sum probability mass per block-64 across all 16 Q heads.
    pad = n_blk * BLOCK_N - n_tokens
    if pad > 0:
        probs_p = F.pad(probs, (0, pad), value=0.0)
    else:
        probs_p = probs
    blk_mass = probs_p.view(2, 16, n_blk, BLOCK_N).sum(dim=(1, 3))  # [2, n_blk]
    # Always preserve sink + local blocks.
    blk_mass[:, : min(SINK_BLOCKS, n_blk)] = 1e9
    blk_mass[:, max(0, n_blk - LOCAL_BLOCKS) :] = 1e9
    sel = torch.topk(blk_mass, n_keep_blk, dim=-1).indices  # [2, n_keep_blk]
    return probs, sel


def _sparse_decode_global_attn(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    n_tokens: int,
    sel_blocks: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Apply selected block-64 indices [2, n_sel] independently per KV head."""
    offs = torch.arange(BLOCK_N, device=q.device)
    outs = []
    for h in range(2):
        idx = (sel_blocks[h, :, None] * BLOCK_N + offs[None, :]).reshape(-1)
        idx = idx[idx < n_tokens]
        qh = q[:, h * 16 : (h + 1) * 16, :, :]
        kh = k_all[:, h : h + 1, idx, :]
        vh = v_all[:, h : h + 1, idx, :]
        yh = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False, enable_gqa=True, scale=scale)
        outs.append(yh)
    return torch.cat(outs, dim=1)


def _select_moira_quest_blocks(
    q: torch.Tensor,
    k_min: torch.Tensor,
    k_max: torch.Tensor,
    n_tokens: int,
    top_k: int,
) -> torch.Tensor:
    """Exact Quest/MOIRA upper-bound block scorer: sum_d max(q_d*k_min_d, q_d*k_max_d)."""
    n_blk = k_min.shape[1]
    n_keep = max(1, min(n_blk, top_k // BLOCK_N))
    q_g = q[0].view(2, 16, 1, 128).float()  # [2, 16, 1, D]
    hi = torch.maximum(q_g * k_min[:, None, :, :].float(), q_g * k_max[:, None, :, :].float())  # [2, 16, n_blk, D]
    scores = hi.sum(dim=-1).amax(dim=1)  # [2, n_blk] max over 16 Q heads
    scores[:, : min(SINK_BLOCKS, n_blk)] = 1e9
    scores[:, max(0, n_blk - LOCAL_BLOCKS) :] = 1e9
    return torch.topk(scores, n_keep, dim=-1).indices


def _prefill_with_kv(
    target,
    ids: torch.Tensor,
    chunk_size: int = 1024,
    xattn_sparsity: float = 0.0,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float]:
    """Chunked 52-layer prefill returning per-layer KV caches, last-128 logits, and last-128 PPL."""
    device = ids.device
    total_len = ids.shape[1]
    dtype = torch.bfloat16
    k_caches: list[torch.Tensor] = []
    v_caches: list[torch.Tensor] = []
    max_cap = total_len + 64
    for layer in target.layers:
        cap = (target.sliding_window + chunk_size + 64) if layer.attn.is_sliding else max_cap
        k_caches.append(torch.empty((1, 2, cap, 128), device=device, dtype=dtype))
        v_caches.append(torch.empty((1, 2, cap, 128), device=device, dtype=dtype))

    last_h = []
    with torch.inference_mode():
        for start in range(0, total_len, chunk_size):
            end = min(total_len, start + chunk_size)
            t = end - start
            pos = torch.arange(start, end, device=device)
            cos, sin = _rope_slice(target.inv_freq, pos, dtype)
            x = target.embed_text(ids[:, start:end]).to(dtype)

            for li, layer in enumerate(target.layers):
                attn = layer.attn
                h = layer._rms(x, layer.in_norm, 1e-5)
                q, k, v, g = attn._proj_qkvg(h)
                if attn.use_rope:
                    q = _rotate_half(q, cos, sin)
                    k = _rotate_half(k, cos, sin)
                if attn.is_sliding:
                    cap = k_caches[li].shape[2]
                    slots = pos % cap
                    k_caches[li][:, :, slots, :] = k
                    v_caches[li][:, :, slots, :] = v
                    # Build exact sliding window view covering [max(0, start - W + 1), end)
                    kv_start = max(0, start - attn.sliding_window + 1)
                    k_pos = torch.arange(kv_start, end, device=device)
                    k_win = k_caches[li][:, :, k_pos % cap, :]
                    v_win = v_caches[li][:, :, k_pos % cap, :]
                    mask = ((k_pos[None, :] <= pos[:, None]) & (k_pos[None, :] > pos[:, None] - attn.sliding_window))[None, None, :, :]
                    y = F.scaled_dot_product_attention(
                        q, k_win, v_win, attn_mask=mask, is_causal=False, enable_gqa=True, scale=attn.attn_scale
                    )
                else:
                    k_caches[li][:, :, start:end, :] = k
                    v_caches[li][:, :, start:end, :] = v
                    if xattn_sparsity > 0.0 and end > (SINK_BLOCKS + LOCAL_BLOCKS + 2) * BLOCK_N:
                        y = _sparse_prefill_global_attn(
                            q, k_caches[li], v_caches[li], start, end, xattn_sparsity, attn.attn_scale
                        )
                    else:
                        k_cur = k_caches[li][:, :, :end, :]
                        v_cur = v_caches[li][:, :, :end, :]
                        k_pos = torch.arange(end, device=device)
                        mask = (k_pos[None, :] <= pos[:, None])[None, None, :, :]
                        y = F.scaled_dot_product_attention(
                            q, k_cur, v_cur, attn_mask=mask, is_causal=False, enable_gqa=True, scale=attn.attn_scale
                        )
                y = y.transpose(1, 2).contiguous()
                y = torch.sigmoid(g.float()).to(y.dtype) * y
                x = x + layer._rms(attn.o_proj(y.reshape(1, t, -1)), layer.post_attn_norm, 1e-8)
                x = x + layer._rms(layer._mlp(x), layer.post_ffn_norm, 1e-8)

            if end >= total_len - 129:
                keep_from = max(start, total_len - 129)
                last_h.append(x[:, keep_from - start :, :])

        h_tail = torch.cat(last_h, dim=1)  # [1, 129, D]
        logits_tail = target.softcap_logits(F.rms_norm(h_tail.float(), (h_tail.shape[-1],), target.output_norm, 1e-5).to(dtype))
        shift_l = logits_tail[:, :-1, :].float()
        shift_y = ids[:, -128:]
        nll = F.cross_entropy(shift_l.reshape(-1, shift_l.size(-1)), shift_y.reshape(-1)).item()
        return k_caches, v_caches, logits_tail[:, -128:, :].detach(), float(math.exp(min(nll, 20.0)))


def _decode_greedy(
    target,
    tokenizer,
    k_caches_src: list[torch.Tensor],
    v_caches_src: list[torch.Tensor],
    prompt_len: int,
    first_token: int,
    n_steps: int = 48,
    mode: str = "dense",
    top_k: int = 4096,
    moira_stats: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[list[int], torch.Tensor, str]:
    """Greedy decode reusing prefill KV caches without mutating source buffers beyond prompt_len."""
    device = k_caches_src[0].device
    dtype = torch.bfloat16
    # Save overwritten tail slots only for sliding ring buffers (tiny: 39 * 2 * 48 * 128 * 2B = 1.9 MB).
    saved_swa = {}
    for li, layer in enumerate(target.layers):
        if layer.attn.is_sliding:
            cap = k_caches_src[li].shape[2]
            slots = torch.arange(prompt_len, prompt_len + n_steps, device=device) % cap
            saved_swa[li] = (slots, k_caches_src[li][:, :, slots, :].clone(), v_caches_src[li][:, :, slots, :].clone())

    full_scan_layers = {3, 19, 35} if mode == "tidal_3L" else ({3, 27} if mode == "tidal_2L" else set())
    gen_tokens: list[int] = [first_token]
    all_logits: list[torch.Tensor] = []

    with torch.inference_mode():
        cur_tok = first_token
        for step in range(n_steps):
            pos_val = prompt_len + step
            pos = torch.tensor([pos_val], device=device)
            cos, sin = _rope_slice(target.inv_freq, pos, dtype)
            x = target.embed_text(torch.tensor([[cur_tok]], device=device)).to(dtype)
            active_blocks = None

            for li, layer in enumerate(target.layers):
                attn = layer.attn
                h = layer._rms(x, layer.in_norm, 1e-5)
                q, k, v, g = attn._proj_qkvg(h)
                if attn.use_rope:
                    q = _rotate_half(q, cos, sin)
                    k = _rotate_half(k, cos, sin)
                if attn.is_sliding:
                    cap = k_caches_src[li].shape[2]
                    slot = pos_val % cap
                    k_caches_src[li][:, :, slot : slot + 1, :] = k
                    v_caches_src[li][:, :, slot : slot + 1, :] = v
                    kv_start = max(0, pos_val - attn.sliding_window + 1)
                    k_pos = torch.arange(kv_start, pos_val + 1, device=device)
                    kw = k_caches_src[li][:, :, k_pos % cap, :]
                    vw = v_caches_src[li][:, :, k_pos % cap, :]
                    y = F.scaled_dot_product_attention(q, kw, vw, is_causal=False, enable_gqa=True, scale=attn.attn_scale)
                else:
                    k_caches_src[li][:, :, pos_val : pos_val + 1, :] = k
                    v_caches_src[li][:, :, pos_val : pos_val + 1, :] = v
                    n_tok = pos_val + 1
                    if mode == "dense":
                        y = F.scaled_dot_product_attention(
                            q,
                            k_caches_src[li][:, :, :n_tok, :],
                            v_caches_src[li][:, :, :n_tok, :],
                            is_causal=False,
                            enable_gqa=True,
                            scale=attn.attn_scale,
                        )
                    elif mode in ("tidal_3L", "tidal_2L"):
                        if li in full_scan_layers or active_blocks is None:
                            probs, active_blocks = _select_blocks_from_full_scores(q, k_caches_src[li], n_tok, top_k, attn.attn_scale)
                            y = torch.einsum("hgn,hnd->hgd", probs, v_caches_src[li][0, :, :n_tok, :].float()).reshape(1, 32, 1, 128).to(dtype)
                        else:
                            y = _sparse_decode_global_attn(q, k_caches_src[li], v_caches_src[li], n_tok, active_blocks, attn.attn_scale)
                    elif mode == "moira_quest":
                        assert moira_stats is not None
                        kmin, kmax = moira_stats[li]
                        # Include newly decoded tokens via updating the last block upper bound implicitly by keeping LOCAL_BLOCKS=8.
                        sel = _select_moira_quest_blocks(q, kmin, kmax, n_tok, top_k)
                        y = _sparse_decode_global_attn(q, k_caches_src[li], v_caches_src[li], n_tok, sel, attn.attn_scale)
                    else:
                        raise ValueError(f"Unknown mode {mode}")
                y = y.transpose(1, 2).contiguous()
                y = torch.sigmoid(g.float()).to(y.dtype) * y
                x = x + layer._rms(attn.o_proj(y.reshape(1, 1, -1)), layer.post_attn_norm, 1e-8)
                x = x + layer._rms(layer._mlp(x), layer.post_ffn_norm, 1e-8)

            h_n = F.rms_norm(x.float(), (x.shape[-1],), target.output_norm, 1e-5).to(dtype)
            lg = target.softcap_logits(h_n)  # [1, 1, V]
            all_logits.append(lg.detach().cpu())
            nxt = int(lg[0, 0].argmax().item())
            gen_tokens.append(nxt)
            cur_tok = nxt

    for li, (slots, old_k, old_v) in saved_swa.items():
        k_caches_src[li][:, :, slots, :] = old_k
        v_caches_src[li][:, :, slots, :] = old_v

    text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    return gen_tokens, torch.cat(all_logits, dim=1), text


def run_attention_gates(target, tokenizer, device: torch.device, ctx_lens: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for idx_c, ctx in enumerate(ctx_lens):
        print(f'[qual_v2] {{"step": {25 + idx_c * 25}, "stage": "attn_gates_{ctx}"}}', flush=True)
        try:
            ids, needles = _build_3needle_prompt(tokenizer, ctx, seed=42 + idx_c)
            ids = ids.to(device)
            p_len = ids.shape[1]
            print(f"[attn_gates] built prompt len={p_len} needles={needles}", flush=True)

            k_caches, v_caches, ref_tail_logits, ref_ppl = _prefill_with_kv(target, ids, chunk_size=1024, xattn_sparsity=0.0)
            first_tok = int(ref_tail_logits[0, -1].argmax().item())
            ref_gen, ref_dec_logits, ref_text = _decode_greedy(
                target, tokenizer, k_caches, v_caches, p_len, first_tok, n_steps=48, mode="dense"
            )
            ref_scores = _score_needles(ref_text, needles)
            print(f"[dense ctx={p_len}] ppl={ref_ppl:.4f} needles={ref_scores['needle_hits']}/3 text={ref_text[:120]!r}", flush=True)

            # Zero unused tail slots and precompute MOIRA/Quest min/max summaries for the 13 global layers.
            for li in GLOBAL_LAYERS:
                k_caches[li][:, :, p_len:, :].zero_()
            moira_stats = {li: _compute_kv_block_minmax(k_caches[li], p_len + 48) for li in GLOBAL_LAYERS}

            # Gate 1: TidalDecode + MOIRA simultaneous 13-global-layer decode
            gate1: dict[str, Any] = {"dense": {"ppl": round(ref_ppl, 4), "text": ref_text[:180], **ref_scores}}
            for mode in ("tidal_3L", "tidal_2L", "moira_quest"):
                gate1[mode] = {}
                for tk in (2048, 4096, 8192):
                    if tk >= p_len:
                        continue
                    c_gen, c_lg, c_text = _decode_greedy(
                        target, tokenizer, k_caches, v_caches, p_len, first_tok, n_steps=48,
                        mode=mode, top_k=tk, moira_stats=moira_stats if mode == "moira_quest" else None
                    )
                    m = _kl_and_top1(ref_dec_logits, c_lg)
                    ns = _score_needles(c_text, needles)
                    row = {
                        **ns,
                        "exact_match": (c_gen == ref_gen),
                        **m,
                        "text": c_text[:140],
                    }
                    gate1[mode][f"k{tk}"] = row
                    print(f"[Gate1 {mode} ctx={p_len} k={tk}] needles={ns['needle_hits']}/3 top1={m['top1_agree_pct']}% kl={m['mean_kl']}", flush=True)

            # Gate 2: XAttention Prefill across all 13 global layers simultaneously
            del moira_stats, k_caches, v_caches
            torch.cuda.empty_cache()

            gate2: dict[str, Any] = {"dense_ppl": round(ref_ppl, 4)}
            for sp in (0.50, 0.70, 0.80, 0.85):
                xk, xv, x_tail_lg, x_ppl = _prefill_with_kv(target, ids, chunk_size=1024, xattn_sparsity=sp)
                x_first = int(x_tail_lg[0, -1].argmax().item())
                x_gen, _, x_text = _decode_greedy(
                    target, tokenizer, xk, xv, p_len, x_first, n_steps=48, mode="dense"
                )
                m = _kl_and_top1(ref_tail_logits.cpu(), x_tail_lg.cpu())
                ns = _score_needles(x_text, needles)
                row = {
                    **ns,
                    "exact_match": (x_gen == ref_gen),
                    "ppl": round(x_ppl, 4),
                    "ppl_delta_pct": round((x_ppl / ref_ppl - 1.0) * 100.0, 2),
                    **m,
                    "text": x_text[:140],
                }
                gate2[f"sp{int(sp * 100)}"] = row
                print(f"[Gate2 XAttn ctx={p_len} sp={int(sp*100)}%] needles={ns['needle_hits']}/3 ppl_d={row['ppl_delta_pct']}% top1={m['top1_agree_pct']}% kl={m['mean_kl']}", flush=True)
                del xk, xv
                torch.cuda.empty_cache()

            out[f"ctx_{ctx}"] = {
                "prompt_tokens": p_len,
                "needles": needles,
                "gate1_tidal_moira": gate1,
                "gate2_xattention_prefill": gate2,
            }
        except torch.cuda.OutOfMemoryError as e:
            print(f"[attn_gates] WARNING: ctx={ctx} hit OOM, skipping cleanly: {e}", flush=True)
            out[f"ctx_{ctx}"] = {"error": f"OOM: {e}"}
            torch.cuda.empty_cache()
    return out


def _eval_prefill_mlp(target, ids: torch.Tensor, mlp_fn=None) -> tuple[torch.Tensor, float]:
    orig = {}
    if mlp_fn is not None:
        for i, layer in enumerate(target.layers):
            orig[i] = layer._mlp
            layer._mlp = (lambda l: lambda x: mlp_fn(l, x))(layer)
    try:
        with torch.inference_mode():
            _, h_out = target.forward_teacher(ids)
            logits = target.softcap_logits(h_out)
            shift_l = logits[:, :-1, :].float()
            shift_y = ids[:, 1:]
            nll = F.cross_entropy(shift_l.reshape(-1, shift_l.size(-1)), shift_y.reshape(-1)).item()
            return logits[:, -64:, :].detach().cpu(), float(math.exp(min(nll, 20.0)))
    finally:
        for i, fn in orig.items():
            target.layers[i]._mlp = fn


def _prune_block_union(act: torch.Tensor, sparsity: float, block_m: int) -> torch.Tensor:
    """Group tokens into blocks of block_m; score each channel by max_m |act|."""
    b, t, c = act.shape
    keep_c = max(1, int(round(c * (1.0 - sparsity))))
    out = torch.zeros_like(act)
    for s in range(0, t, block_m):
        e = min(t, s + block_m)
        blk = act[:, s:e, :]
        score = blk.abs().amax(dim=1)  # [b, c]
        idx = torch.topk(score, keep_c, dim=-1).indices
        mask = torch.zeros_like(score)
        mask.scatter_(-1, idx, 1.0)
        out[:, s:e, :] = blk * mask.unsqueeze(1)
    return out


def _prune_tile128(act: torch.Tensor, sparsity: float, block_m: int, perm: torch.Tensor | None = None) -> torch.Tensor:
    """Optional lossless channel permutation, then prune whole BLOCK_K=128 tiles per M-block."""
    b, t, c = act.shape
    tile_k = 128
    n_tiles = c // tile_k
    keep_tiles = max(1, int(round(n_tiles * (1.0 - sparsity))))
    a_p = act[:, :, perm] if perm is not None else act
    out = torch.zeros_like(a_p)
    for s in range(0, t, block_m):
        e = min(t, s + block_m)
        blk = a_p[:, s:e, :]  # [b, m, c]
        bt = blk.view(b, e - s, n_tiles, tile_k)
        # RMS energy of each 128-wide tile across all M tokens in the speculative block.
        score = bt.float().square().mean(dim=(1, 3))  # [b, n_tiles]
        idx = torch.topk(score, keep_tiles, dim=-1).indices
        tmask = torch.zeros_like(score)
        tmask.scatter_(-1, idx, 1.0)
        out[:, s:e, :] = (bt * tmask[:, None, :, None].to(bt.dtype)).reshape(b, e - s, c)
    if perm is not None:
        inv_perm = torch.argsort(perm)
        return out[:, :, inv_perm]
    return out


def run_teal_gate3(target, tokenizer, device: torch.device) -> dict[str, Any]:
    print('[qual_v2] {"step": 80, "stage": "gate3_teal_tiles"}', flush=True)
    cal_seqs = [tokenizer.encode(txt, return_tensors="pt").to(device) for _, txt in CAL_TEXTS]
    eval_seqs = [(nm, tokenizer.encode(txt, return_tensors="pt").to(device)) for nm, txt in EVAL_TEXTS]

    # Calibration pass on CAL_TEXTS: compute per-channel activation frequency -> lossless perm P.
    freq_sum: dict[int, torch.Tensor] = {}
    tok_count = 0

    def cal_mlp(layer, x):
        h = layer._rms(x, layer.pre_ffn_norm, 1e-5)
        g = layer.gate_proj(h).float()
        u = layer.up_proj(h).float()
        act = g * torch.sigmoid(g) * u
        ab = act.abs()
        med = ab.median(dim=-1, keepdim=True).values
        if layer.idx not in freq_sum:
            freq_sum[layer.idx] = torch.zeros(act.shape[-1], device=device, dtype=torch.float32)
        freq_sum[layer.idx] += (ab > med).float().sum(dim=(0, 1))
        return layer.down_proj(act.to(torch.bfloat16))

    for ids in cal_seqs:
        tok_count += ids.shape[1]
        _eval_prefill_mlp(target, ids, mlp_fn=cal_mlp)

    perms = {i: torch.argsort(freq_sum[i], descending=True) for i in range(52)}

    # Dense reference on held-out EVAL_TEXTS.
    ref_logits, ref_ppls = [], []
    for _, ids in eval_seqs:
        lg, ppl = _eval_prefill_mlp(target, ids)
        ref_logits.append(lg)
        ref_ppls.append(ppl)
    ref_ppl = sum(ref_ppls) / len(ref_ppls)

    variants = [
        ("per_token_M1", lambda a, sp, p: _prune_block_union(a, sp, 1)),
        ("union_M16", lambda a, sp, p: _prune_block_union(a, sp, 16)),
        ("union_M64", lambda a, sp, p: _prune_block_union(a, sp, 64)),
        ("tile128_unsorted_M16", lambda a, sp, p: _prune_tile128(a, sp, 16, None)),
        ("tile128_unsorted_M64", lambda a, sp, p: _prune_tile128(a, sp, 64, None)),
        ("tile128_permuted_M16", lambda a, sp, p: _prune_tile128(a, sp, 16, p)),
        ("tile128_permuted_M64", lambda a, sp, p: _prune_tile128(a, sp, 64, p)),
    ]

    results: dict[str, Any] = {"ref_ppl": round(ref_ppl, 4), "cal_tokens": tok_count}
    for scope_name, layer_set in [("offload24", OFFLOAD_24), ("all52", set(range(52)))]:
        results[scope_name] = {}
        for vname, pfn in variants:
            results[scope_name][vname] = {}
            for sp in (0.30, 0.40, 0.50, 0.60):
                def mlp_hook(layer, x, _sp=sp, _pfn=pfn, _ls=layer_set):
                    h = layer._rms(x, layer.pre_ffn_norm, 1e-5)
                    g = layer.gate_proj(h).float()
                    u = layer.up_proj(h).float()
                    act = g * torch.sigmoid(g) * u
                    if layer.idx in _ls:
                        act = _pfn(act, _sp, perms[layer.idx])
                    return layer.down_proj(act.to(torch.bfloat16))

                top1s, kls, ppls = [], [], []
                for (_, ids), r_lg in zip(eval_seqs, ref_logits):
                    c_lg, ppl = _eval_prefill_mlp(target, ids, mlp_fn=mlp_hook)
                    m = _kl_and_top1(r_lg, c_lg)
                    top1s.append(m["top1_agree_pct"])
                    kls.append(m["mean_kl"])
                    ppls.append(ppl)
                avg_ppl = sum(ppls) / len(ppls)
                row = {
                    "ppl": round(avg_ppl, 4),
                    "ppl_delta_pct": round((avg_ppl / ref_ppl - 1.0) * 100.0, 2),
                    "top1_agree_pct": round(sum(top1s) / len(top1s), 2),
                    "mean_kl": round(sum(kls) / len(kls), 5),
                }
                results[scope_name][vname][f"sp{int(sp * 100)}"] = row
                print(f"[TEAL {scope_name} {vname} sp={int(sp*100)}%] top1={row['top1_agree_pct']}% ppl_d={row['ppl_delta_pct']}% kl={row['mean_kl']}", flush=True)
    return results


def run_dry_run(out_dir: pathlib.Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Glimmer 1.5 exact intermediate_size = 19968 (156 tiles of BLOCK_K=128).
    act = torch.randn((1, 64, 19968))
    perm = torch.randperm(19968)
    u16 = _prune_block_union(act, 0.4, 16)
    t16 = _prune_tile128(act, 0.4, 16, perm)
    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
    cos, sin = _rope_slice(inv_freq, torch.arange(16), torch.bfloat16)
    q_rot = _rotate_half(torch.randn((1, 32, 16, 128), dtype=torch.bfloat16), cos, sin)
    assert q_rot.shape == (1, 32, 16, 128)
    k = torch.randn((1, 2, 256, 128))
    kmin, kmax = _compute_kv_block_minmax(k, 256)
    q = torch.randn((1, 32, 1, 128))
    sel = _select_moira_quest_blocks(q, kmin, kmax, 256, 128)
    res = {
        "dry_run": True,
        "u16_nnz_frac": round((u16 != 0).float().mean().item(), 3),
        "t16_nnz_frac": round((t16 != 0).float().mean().item(), 3),
        "quest_sel_shape": list(sel.shape),
    }
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ctx-lens", default="32768,65536")
    ap.add_argument("--skip-gate3", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    if args.dry_run:
        return run_dry_run(out_dir)

    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda")
    ctx_lens = [int(x.strip()) for x in args.ctx_lens.split(",") if x.strip()]

    print('[qual_v2] {"step": 15, "stage": "load_target"}', flush=True)
    pilot = _load_sibling("train_dflash_lora_pilot")
    bf16_mod = _load_sibling("exp_bf16_pass1_showdown")
    target = pilot.MuseGlimmerTargetINT4.from_hf_dir(args.target_dir, device)
    bf16_mod.unpack_target_to_bf16(target)
    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)
    vram_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[qual_v2] loaded Glimmer 1.5 BF16 in {time.time() - t0:.1f}s | VRAM={vram_gib:.2f} GiB", flush=True)

    attn_gates = run_attention_gates(target, tokenizer, device, ctx_lens)
    torch.cuda.empty_cache()
    if args.skip_gate3:
        teal_gate = {"skipped": True}
    else:
        teal_gate = run_teal_gate3(target, tokenizer, device)

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "vram_gib": round(vram_gib, 2),
        "ctx_lens": ctx_lens,
        "attn_gates": attn_gates,
        "gate3_teal_tiles": teal_gate,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print('[qual_v2] {"step": 100, "stage": "done"}', flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
