#!/usr/bin/env python3
"""Phase 1: Deep Multi-Iteration Latent Looping Science Sweep (Vast A100 80 GB).

Stage 1A (Teacher-Forced Recurrence, Window, KV & DFlash-2 Compatibility Sweep):
  - Loop counts L in {0, 1, 2, 3, 4} (1..5 total passes through [start, end))
  - Windows: (12, 26), (12, 24), (10, 26), (16, 28), (16, 32)
  - Recurrences:
      * const:      h <- h + alpha * (F_t(h) - h)
      * decay:      h <- h + (alpha / (t + 1)) * (F_t(h) - h)
      * sqrt_decay: h <- h + (alpha / sqrt(t + 1)) * (F_t(h) - h)
      * anchor:     h_in = (1 - beta) * h + beta * h_0; h <- h + alpha * (F_t(h_in) - h)
      * norm_match: optional RMS norm re-anchoring after each pass
  - KV ablation on top window (L=1, 2): isolated virtual KV vs shared pass-1 KV
  - DFlash-2 compatibility: tap cosines (1,13,25,37,49) + real DFlash-2 tree=64 avg_draft sim

Stage 1B (Batched End-to-End Reasoning Generation Sweep):
  - Evaluates top 6 configs spanning L = 0, 1, 2, 3 on:
      * MATH-500 L5 (n=48, reasoning_effort="high", max_new_tokens=4096)
      * AIME 2024+2025 (n=24, reasoning_effort="high", max_new_tokens=6144)
  - Uses exact left-padded batched KV cache with isolated virtual pass-k KV slots.
  - Verified bit-exact B=4 vs B=1 on CPU via --dry-run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F

MATH_SAMPLE_TEXTS = [
    (
        "Let ABC be a triangle with side lengths AB = 13, BC = 14, CA = 15. "
        "By Heron's formula, s = (13 + 14 + 15)/2 = 21, so [ABC] = sqrt(21 * 8 * 7 * 6) = 84. "
        "The inradius is r = 84 / 21 = 4, and the circumradius is R = (13 * 14 * 15) / (4 * 84) = 65/8. "
        "The altitude to BC is 2 * 84 / 14 = 12, splitting BC into segments of lengths 5 and 9. "
        "Let D be the foot of the altitude from A to BC, so BD = 5, DC = 9, AD = 12. "
        "Let I be the incenter and O the circumcenter; by Euler's formula OI^2 = R(R - 2r) = (65/8)(65/8 - 8) = 65/64. "
        "Now suppose a circle tangent to AB and AC passes through O. Using coordinates with B=(0,0), C=(14,0), A=(5,12), "
        "the circumcenter is O=(7, 33/8) since 7^2 + y^2 = (5-7)^2 + (12-y)^2 => 49 = 4 + 144 - 24y => y = 99/24 = 33/8. "
        "Check OA^2 = 4 + (63/8)^2 = (256 + 3969)/64 = 4225/64 = (65/8)^2. Exact!"
    ),
    (
        "We want to count sequences (a_1, ..., a_n) of integers in {1, 2, 3} with no two adjacent elements equal "
        "and such that the sum of all elements is divisible by 3. Let dp[i][last][mod] be the number of length-i "
        "sequences ending in `last` with sum mod 3 equal to `mod`. Base case: dp[1][1][1]=dp[1][2][2]=dp[1][3][0]=1. "
        "For transitions, when appending v != last, new_mod = (mod + v) % 3. Using eigenvalues of the 9x9 transition "
        "matrix, or tracking symmetric states directly: notice a permutation of residues shifts mod symmetrically when "
        "n is large. Let S_0 = sum dp[i][*][0], S_1 = sum dp[i][*][1], S_2 = sum dp[i][*][2]. Actually, keep track of "
        "last=3 separately because 3 == 0 (mod 3). Let f_i = dp[i][3][0], g_i = dp[i][3][1] = dp[i][3][2], "
        "p_i = dp[i][1][0] + dp[i][2][0], q_i = dp[i][1][1] + dp[i][2][2], r_i = dp[i][1][2] + dp[i][2][1]. "
        "Verify for n=2: sequences are (1,2),(2,1) [sum 0], (1,3),(3,1) [sum 1], (2,3),(3,2) [sum 2], total 6=3*2^1."
    ),
    (
        "Find all positive integers n such that n^2 + 1 divides n^3 + 3n^2 + 2n + 5. "
        "Perform polynomial division: n^3 + 3n^2 + 2n + 5 = (n + 3)(n^2 + 1) + (n + 2). "
        "Thus n^2 + 1 must divide n + 2. Since n >= 1, n + 2 > 0, so we require n^2 + 1 <= n + 2, "
        "which gives n^2 - n - 1 <= 0. The positive root is (1 + sqrt(5))/2 ≈ 1.618, so the only candidate is n = 1. "
        "Check n = 1: n^2 + 1 = 2, n + 2 = 3, and 2 does not divide 3. Wait: recheck division! "
        "(n+3)(n^2+1) = n^3 + 3n^2 + n + 3. Subtracting from n^3 + 3n^2 + 2n + 5 gives (n + 2). "
        "Indeed no positive integer works; if the constant term were 4, then n + 1 divides n^2 + 1? No, n^2 + 1 <= n + 1 => n=1, 2|2 works."
    ),
]

CODE_SAMPLE_TEXTS = [
    (
        "def min_cost_flow(n: int, edges: list[tuple[int, int, int, int]], s: int, t: int, max_f: int) -> tuple[int, int]:\n"
        "    import heapq\n"
        "    adj = [[] for _ in range(n)]\n"
        "    for u, v, cap, cost in edges:\n"
        "        adj[u].append([v, cap, cost, len(adj[v])])\n"
        "        adj[v].append([u, 0, -cost, len(adj[u]) - 1])\n"
        "    pot = [0] * n\n"
        "    flow = total_cost = 0\n"
        "    INF = 10**18\n"
        "    while flow < max_f:\n"
        "        dist = [INF] * n\n"
        "        prev = [None] * n\n"
        "        dist[s] = 0\n"
        "        pq = [(0, s)]\n"
        "        while pq:\n"
        "            d, u = heapq.heappop(pq)\n"
        "            if d != dist[u]:\n"
        "                continue\n"
        "            for ei, (v, cap, cost, rev) in enumerate(adj[u]):\n"
        "                if cap > 0:\n"
        "                    nd = d + cost + pot[u] - pot[v]\n"
        "                    if nd < dist[v]:\n"
        "                        dist[v] = nd\n"
        "                        prev[v] = (u, ei)\n"
        "                        heapq.heappush(pq, (nd, v))\n"
        "        if dist[t] == INF:\n"
        "            break\n"
        "        for i in range(n):\n"
        "            if dist[i] < INF:\n"
        "                pot[i] += dist[i]\n"
        "        add = max_f - flow\n"
        "        v = t\n"
        "        while v != s:\n"
        "            u, ei = prev[v]\n"
        "            add = min(add, adj[u][ei][1])\n"
        "            v = u\n"
        "        v = t\n"
        "        while v != s:\n"
        "            u, ei = prev[v]\n"
        "            e = adj[u][ei]\n"
        "            e[1] -= add\n"
        "            adj[v][e[3]][1] += add\n"
        "            v = u\n"
        "        flow += add\n"
        "        total_cost += add * pot[t]\n"
        "    return flow, total_cost\n"
    ),
    (
        "class FenwickTree2D:\n"
        "    def __init__(self, h: int, w: int):\n"
        "        self.h = h\n"
        "        self.w = w\n"
        "        self.bit = [[0] * (w + 1) for _ in range(h + 1)]\n"
        "    def add(self, r: int, c: int, val: int) -> None:\n"
        "        i = r + 1\n"
        "        while i <= self.h:\n"
        "            j = c + 1\n"
        "            row = self.bit[i]\n"
        "            while j <= self.w:\n"
        "                row[j] += val\n"
        "                j += j & -j\n"
        "            i += i & -i\n"
        "    def sum_prefix(self, r: int, c: int) -> int:\n"
        "        s = 0\n"
        "        i = r + 1\n"
        "        while i > 0:\n"
        "            j = c + 1\n"
        "            row = self.bit[i]\n"
        "            while j > 0:\n"
        "                s += row[j]\n"
        "                j -= j & -j\n"
        "            i -= i & -i\n"
        "        return s\n"
        "    def sum_rect(self, r1: int, c1: int, r2: int, c2: int) -> int:\n"
        "        res = self.sum_prefix(r2, c2)\n"
        "        if r1 > 0: res -= self.sum_prefix(r1 - 1, c2)\n"
        "        if c1 > 0: res -= self.sum_prefix(r2, c1 - 1)\n"
        "        if r1 > 0 and c1 > 0: res += self.sum_prefix(r1 - 1, c1 - 1)\n"
        "        return res\n"
    ),
]

SWE_PATCH_TEXTS = [
    (
        "diff --git a/django/db/models/sql/query.py b/django/db/models/sql/query.py\n"
        "index 4a2e1f9..8c3b210 100644\n"
        "--- a/django/db/models/sql/query.py\n"
        "+++ b/django/db/models/sql/query.py\n"
        "@@ -1412,7 +1412,11 @@ class Query(BaseExpression):\n"
        "         if filter_expr is None:\n"
        "             raise ValueError('Cannot filter with None expression')\n"
        "         arg, value = filter_expr\n"
        "-        if not arg:\n"
        "+        if not isinstance(arg, str) or not arg:\n"
        "             raise FieldError('Cannot parse keyword query %r' % arg)\n"
        "+        if arg.endswith('__exact') and value is None:\n"
        "+            arg = arg[:-7] + '__isnull'\n"
        "+            value = True\n"
        "         lookups, parts, reffed_expression = self.solve_lookup_type(arg)\n"
        "Analysis: Normalize exact-None lookups to isnull=True before resolving joins so "
        "outer joins emit IS NULL instead of = NULL, which evaluates to UNKNOWN in SQL three-valued logic.\n"
    ),
    (
        "diff --git a/sympy/matrices/expressions/matmul.py b/sympy/matrices/expressions/matmul.py\n"
        "--- a/sympy/matrices/expressions/matmul.py\n"
        "+++ b/sympy/matrices/expressions/matmul.py\n"
        "@@ -210,8 +210,12 @@ def canonicalize(matmul):\n"
        "     return MatMul(*args, evaluate=False)\n"
        " def _eval_transpose(self):\n"
        "-    return MatMul(*reversed([arg.T for arg in self.args]))\n"
        "+    factor, matrices = self.as_coeff_matrices()\n"
        "+    return MatMul(factor, *reversed([m.T for m in matrices]))\n"
        "Analysis: Scalar factors commute with transposition and must stay at the front rather than "
        "failing attribute lookup for .T when a Rational or Complex coefficient is present in args.\n"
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


@dataclass(frozen=True)
class LoopSpec:
    name: str
    window: tuple[int, int] | None  # [start, end)
    n_loops: int                    # 0 = baseline (1 pass total), L = L extra passes
    mode: str                       # "const" | "decay" | "sqrt_decay" | "anchor"
    alpha: float
    beta: float = 0.0               # anchor blend toward h_0 (used in mode="anchor")
    norm_match: bool = False
    shared_kv: bool = False         # if True, reuse pass-0 KV instead of isolated pass-k KV


def step_alpha(spec: LoopSpec, t: int) -> float:
    """Return effective residual damping alpha for loop iteration t in 0..n_loops-1."""
    if spec.mode == "decay":
        return spec.alpha / float(t + 1)
    if spec.mode == "sqrt_decay":
        return spec.alpha / math.sqrt(float(t + 1))
    return spec.alpha


def apply_loop_step(
    h: torch.Tensor,
    h_0: torch.Tensor,
    h_loop: torch.Tensor,
    *,
    alpha_t: float,
    norm_match: bool = False,
) -> torch.Tensor:
    out = h.float() + float(alpha_t) * (h_loop.float() - h.float())
    if norm_match:
        rms_ref = h_0.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        rms_out = out.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        out = out * (rms_ref / rms_out)
    return out.to(h.dtype)


def prepare_loop_input(h: torch.Tensor, h_0: torch.Tensor, spec: LoopSpec) -> torch.Tensor:
    if spec.mode == "anchor" and spec.beta > 0.0:
        b = float(spec.beta)
        return ((1.0 - b) * h.float() + b * h_0.float()).to(h.dtype)
    return h


def _rope_batched(inv_freq: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = positions.float().unsqueeze(-1) * inv_freq.float().view(1, 1, -1)
    return torch.cos(freqs).unsqueeze(1), torch.sin(freqs).unsqueeze(1)


def _masks_prefill_batched(valid_mask: torch.Tensor, sliding_window: int) -> tuple[torch.Tensor, torch.Tensor]:
    b, l = valid_mask.shape
    device = valid_mask.device
    idx = torch.arange(l, device=device)
    delta = idx[:, None] - idx[None, :]
    causal = (delta >= 0)[None, :, :]
    win = ((delta >= 0) & (delta < sliding_window))[None, :, :]
    kv_ok = valid_mask[:, None, :]
    glob = kv_ok & causal
    swa = kv_ok & win
    pad_q = ~valid_mask
    if pad_q.any():
        diag = torch.eye(l, dtype=torch.bool, device=device)[None, :, :]
        glob = torch.where(pad_q[:, :, None], diag, glob)
        swa = torch.where(pad_q[:, :, None], diag, swa)
    return swa.unsqueeze(1), glob.unsqueeze(1)


def _masks_decode_batched(valid_kv: torch.Tensor, sliding_window: int) -> tuple[torch.Tensor, torch.Tensor]:
    k_len = valid_kv.shape[1]
    device = valid_kv.device
    dist = (k_len - 1) - torch.arange(k_len, device=device)
    in_win = (dist < sliding_window)[None, :]
    glob = valid_kv.unsqueeze(1).unsqueeze(1)
    swa = (valid_kv & in_win).unsqueeze(1).unsqueeze(1)
    return swa, glob


@torch.no_grad()
def forward_teacher_multi_loop(
    target,
    tokens: torch.Tensor,
    spec: LoopSpec,
    *,
    tap_ids: tuple[int, ...] = (1, 13, 25, 37, 49),
    capture_kv: bool = False,
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Full-sequence teacher forward supporting multi-iteration loop recurrences & shared_kv ablation."""
    t_len = tokens.shape[1]
    pos = torch.arange(t_len, device=tokens.device, dtype=torch.long)
    cos, sin = target._rope(pos)
    swa, glob = target._masks(pos, t_len)
    x = target.embed_text(tokens)

    do_loop = spec.window is not None and spec.n_loops > 0 and spec.alpha != 0.0
    start, end = spec.window if do_loop else (-1, -1)
    tap_set = set(tap_ids)
    taps: dict[int, torch.Tensor] = {}

    pass0_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    need_shared = do_loop and spec.shared_kv

    for i, layer in enumerate(target.layers):
        if need_shared and start <= i < end:
            # Allocate temp KV slot to capture pass-0 K/V for shared_kv ablation.
            k_buf = torch.empty((1, 2, t_len, 128), dtype=x.dtype, device=x.device)
            v_buf = torch.empty((1, 2, t_len, 128), dtype=x.dtype, device=x.device)
            x = layer.forward_kv(x, cos, sin, swa, glob, 0, k_buf, v_buf)
            pass0_kv[i] = (k_buf, v_buf)
        else:
            x = layer.forward_full(x, cos, sin, swa, glob)

        if i in tap_set:
            taps[i] = x

        if do_loop and i == end - 1:
            h_0 = x
            h = x
            for lp in range(spec.n_loops):
                h_in = prepare_loop_input(h, h_0, spec)
                x_loop = h_in
                for j in range(start, end):
                    if spec.shared_kv:
                        # Reuse pass-0 KV in place (write overwrites pass-0 slot, or reads shared buffer).
                        k_buf, v_buf = pass0_kv[j]
                        x_loop = target.layers[j].forward_kv(x_loop, cos, sin, swa, glob, 0, k_buf, v_buf)
                    else:
                        x_loop = target.layers[j].forward_full(x_loop, cos, sin, swa, glob)
                h = apply_loop_step(h, h_0, x_loop, alpha_t=step_alpha(spec, lp), norm_match=spec.norm_match)
            x = h
            if (end - 1) in tap_set:
                taps[end - 1] = x

    h_out = F.rms_norm(x.float(), (x.shape[-1],), target.output_norm, 1e-5).to(x.dtype)
    return taps, h_out


@torch.no_grad()
def alloc_multi_loop_kv_batched(
    n_layers: int,
    batch: int,
    max_len: int,
    device: torch.device,
    dtype: torch.dtype,
    spec: LoopSpec,
):
    base_kv = [
        (
            torch.empty((batch, 2, max_len, 128), dtype=dtype, device=device),
            torch.empty((batch, 2, max_len, 128), dtype=dtype, device=device),
        )
        for _ in range(n_layers)
    ]
    do_loop = spec.window is not None and spec.n_loops > 0 and spec.alpha != 0.0 and not spec.shared_kv
    if not do_loop:
        return base_kv, []
    s, e = spec.window  # type: ignore[misc]
    pass_kvs = [
        [
            (
                torch.empty((batch, 2, max_len, 128), dtype=dtype, device=device),
                torch.empty((batch, 2, max_len, 128), dtype=dtype, device=device),
            )
            for _ in range(e - s)
        ]
        for _ in range(spec.n_loops)
    ]
    return base_kv, pass_kvs


@torch.no_grad()
def forward_step_batched_multi_loop(
    target,
    tokens: torch.Tensor,
    positions: torch.Tensor,
    swa_mask: torch.Tensor,
    glob_mask: torch.Tensor,
    pos_offset: int,
    base_kv,
    pass_kvs,
    spec: LoopSpec,
) -> torch.Tensor:
    cos, sin = _rope_batched(target.inv_freq, positions)
    x = target.embed_text(tokens)
    do_loop = spec.window is not None and spec.n_loops > 0 and spec.alpha != 0.0
    start, end = spec.window if do_loop else (-1, -1)
    for i, layer in enumerate(target.layers):
        k_c, v_c = base_kv[i]
        x = layer.forward_kv(x, cos, sin, swa_mask, glob_mask, pos_offset, k_c, v_c)
        if do_loop and i == end - 1:
            h_0 = x
            h = x
            for lp in range(spec.n_loops):
                h_in = prepare_loop_input(h, h_0, spec)
                x_loop = h_in
                for off, j in enumerate(range(start, end)):
                    if spec.shared_kv:
                        k_c2, v_c2 = base_kv[j]
                    else:
                        k_c2, v_c2 = pass_kvs[lp][off]
                    x_loop = target.layers[j].forward_kv(
                        x_loop, cos, sin, swa_mask, glob_mask, pos_offset, k_c2, v_c2
                    )
                h = apply_loop_step(h, h_0, x_loop, alpha_t=step_alpha(spec, lp), norm_match=spec.norm_match)
            x = h
    return F.rms_norm(x.float(), (x.shape[-1],), target.output_norm, 1e-5).to(x.dtype)


@torch.no_grad()
def batched_greedy_generate_multi_loop(
    target,
    prompts_ids: list[list[int]],
    spec: LoopSpec,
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

    t0 = time.time()
    base_kv, pass_kvs = alloc_multi_loop_kv_batched(len(target.layers), b, max_len, device, kv_dtype, spec)
    swa, glob = _masks_prefill_batched(valid_kv[:, :l_max], target.sliding_window)
    h = forward_step_batched_multi_loop(target, toks, pos_pre, swa, glob, 0, base_kv, pass_kvs, spec)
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
    steps_run = 0
    for step in range(max_new_tokens - 1):
        if all(finished):
            break
        k_pos = l_max + step
        valid_kv[:, k_pos] = True
        pos_dec = (cur_lens + step).unsqueeze(1)
        swa_d, glob_d = _masks_decode_batched(valid_kv[:, : k_pos + 1], target.sliding_window)
        h = forward_step_batched_multi_loop(
            target, nxt.unsqueeze(1), pos_dec, swa_d, glob_d, k_pos, base_kv, pass_kvs, spec
        )
        nxt = target.softcap_logits(h[:, -1:, :]).argmax(dim=-1).squeeze(-1)
        steps_run += 1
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
    timing = {
        "prefill_s": round(t_pre, 3),
        "decode_s": round(t_dec, 3),
        "steps": steps_run,
        "ms_per_step": round(1000.0 * t_dec / max(steps_run, 1), 2),
    }
    return outs, timing


def build_stage1a_specs() -> list[LoopSpec]:
    specs: list[LoopSpec] = [LoopSpec("baseline", None, 0, "const", 0.0)]
    # 1. Window sweep at L=1, const alpha=0.4 and 0.5
    for win in [(12, 26), (12, 24), (10, 26), (16, 28), (16, 32)]:
        tag = f"w{win[0]}_{win[1]}"
        for a in (0.3, 0.4, 0.5):
            specs.append(LoopSpec(f"{tag}_L1_c{a}", win, 1, "const", a))
    # 2. Multi-iteration recurrence sweep on (12, 26) and (12, 24)
    for win in [(12, 26), (12, 24)]:
        tag = f"w{win[0]}_{win[1]}"
        for L in (2, 3, 4):
            for a in (0.2, 0.3, 0.4, 0.5):
                specs.append(LoopSpec(f"{tag}_L{L}_c{a}", win, L, "const", a))
            for a in (0.4, 0.5, 0.6):
                specs.append(LoopSpec(f"{tag}_L{L}_dec{a}", win, L, "decay", a))
            for a in (0.35, 0.5):
                specs.append(LoopSpec(f"{tag}_L{L}_sqrt{a}", win, L, "sqrt_decay", a))
            for beta in (0.15, 0.30):
                for a in (0.35, 0.5):
                    specs.append(LoopSpec(f"{tag}_L{L}_anc{beta}_a{a}", win, L, "anchor", a, beta=beta))
    # 3. norm_match check on (12, 26)
    for L in (1, 2, 3):
        specs.append(LoopSpec(f"w12_26_L{L}_c0.4_nm", (12, 26), L, "const", 0.4, norm_match=True))
    # 4. KV ablation (shared_kv vs isolated_kv) on (12, 26)
    for L in (1, 2):
        specs.append(LoopSpec(f"w12_26_L{L}_c0.4_sharedkv", (12, 26), L, "const", 0.4, shared_kv=True))
    return specs


def _teacher_nll_and_top1(target, token_seqs: list[torch.Tensor], spec: LoopSpec, base_taps: list[dict[int, torch.Tensor]] | None = None):
    total_nll = 0.0
    total_ok = 0
    total_tok = 0
    tap_cos_acc: dict[int, list[float]] = {k: [] for k in (1, 13, 25, 37, 49)}
    out_taps: list[dict[int, torch.Tensor]] = []
    for idx, seq in enumerate(token_seqs):
        taps, h_out = forward_teacher_multi_loop(target, seq, spec)
        if base_taps is None:
            out_taps.append({k: v.detach().float().cpu() for k, v in taps.items()})
        else:
            bt = base_taps[idx]
            for k in tap_cos_acc:
                if k in taps and k in bt:
                    a = taps[k].detach().float().cpu().flatten(0, 1)
                    b = bt[k].flatten(0, 1)
                    cos = F.cosine_similarity(a, b, dim=-1).mean().item()
                    tap_cos_acc[k].append(float(cos))
        logits = target.softcap_logits(h_out[:, :-1, :])
        labels = seq[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum")
        preds = logits.argmax(dim=-1)
        total_nll += float(loss.item())
        total_ok += int((preds == labels).sum().item())
        total_tok += int(labels.numel())
    nll = total_nll / max(total_tok, 1)
    top1 = total_ok / max(total_tok, 1)
    tap_cos = {str(k): round(sum(v) / len(v), 5) for k, v in tap_cos_acc.items() if v}
    return nll, top1, tap_cos, out_taps


def _eval_dflash_acceptance(
    target, draft, dcfg, tree_mod, pilot, token_seqs: list[torch.Tensor], specs: list[LoopSpec], device: torch.device
) -> dict[str, Any]:
    """Measure real DFlash-2 assistant linear_M16 and tree=64 acceptance under L=0,1,2,3."""
    out: dict[str, Any] = {}
    for spec in specs:
        lin_accs: list[int] = []
        tree_accs: list[int] = []
        for seq in token_seqs:
            full_ids = seq[0].tolist()
            if len(full_ids) < 64:
                continue
            with torch.no_grad():
                taps_dict, h_out = forward_teacher_multi_loop(target, seq, spec)
                taps_cat = torch.cat([taps_dict[i] for i in (1, 13, 25, 37, 49)], dim=-1)
                # Predict target greedy tokens under this loop spec so acceptance matches on-policy
                # (we check match vs greedy argmax of h_out shifted by 1).
                target_greedy = target.softcap_logits(h_out[:, :-1, :]).argmax(dim=-1)[0].tolist()
                anchors = list(range(32, len(full_ids) - 16, 16))[:12]
                if not anchors:
                    continue
                max_ctx = max(anchors)
                m_blk = len(anchors)
                draft_toks = torch.full((m_blk, 16), dcfg.mask_token_id, dtype=torch.long, device=device)
                anchor_toks = torch.tensor([full_ids[a] for a in anchors], dtype=torch.long, device=device)
                draft_toks[:, 0] = anchor_toks
                noise_emb = target.embed_tokens(draft_toks).to(torch.bfloat16)
                ctx_pos = torch.arange(max_ctx, device=device, dtype=torch.long)
                blk_starts = torch.tensor(anchors, dtype=torch.long, device=device)
                h_prop = draft.forward_multiblock(noise_emb, taps_cat[:, :max_ctx, :], ctx_pos, blk_starts)[:, 1:]
                unary = F.linear(h_prop.to(target.lm_head_w.dtype), target.lm_head_w).float()
                u_vals, cand_ids = torch.topk(unary, k=dcfg.selector_top_k, dim=-1)
                pair_scores = draft.candidate_selector.score(cand_ids, u_vals, h_prop, anchor_toks)
                lin_preds = pilot.decode_selector_greedy(cand_ids, pair_scores).cpu().tolist()
                for j, a_pos in enumerate(anchors):
                    # Target continuation starting right after anchor a_pos (index a_pos in target_greedy)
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
        out[spec.name] = {
            "n_anchors": len(lin_accs),
            "linear_M16_tokens_per_step": round(1.0 + sum(lin_accs) / n, 3),
            "tree64_tokens_per_step": round(1.0 + sum(tree_accs) / n, 3),
        }
    return out


def _pick_stage1b_configs(stage1a_rows: list[dict[str, Any]], spec_by_name: dict[str, LoopSpec]) -> list[LoopSpec]:
    """Select baseline + best 2 L=1 + best 2 L=2 + best 1 L=3 (isolated KV only)."""
    chosen: list[LoopSpec] = [spec_by_name["baseline"]]
    seen = {"baseline"}
    for L, take in [(1, 2), (2, 2), (3, 1)]:
        cands = [
            r for r in stage1a_rows
            if r["n_loops"] == L and not r["shared_kv"] and r["name"] not in seen
        ]
        cands.sort(key=lambda r: r["nll"])
        for r in cands[:take]:
            chosen.append(spec_by_name[r["name"]])
            seen.add(r["name"])
    return chosen


def run_dry_run(out_dir: pathlib.Path) -> int:
    """CPU unit test verifying B=4 batched multi-loop (L=0,1,2,3) matches B=1 teacher exactness."""
    torch.manual_seed(0)

    class _DummyLayer(torch.nn.Module):
        def __init__(self, d: int = 32):
            super().__init__()
            self.wq = torch.nn.Linear(d, 2 * 16, bias=False)
            self.wk = torch.nn.Linear(d, 2 * 16, bias=False)
            self.wv = torch.nn.Linear(d, 2 * 16, bias=False)
            self.wo = torch.nn.Linear(2 * 16, d, bias=False)

        def _attn(self, x, cos, sin, swa, glob, k, v):
            b, t, _ = x.shape
            q = self.wq(x).view(b, t, 2, 16).transpose(1, 2)
            # simple no-RoPE attention test (cos/sin unused in dummy)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=glob)
            return x + self.wo(out.transpose(1, 2).contiguous().view(b, t, 32))

        def forward_full(self, x, cos, sin, swa, glob):
            b, t, _ = x.shape
            k = self.wk(x).view(b, t, 2, 16).transpose(1, 2)
            v = self.wv(x).view(b, t, 2, 16).transpose(1, 2)
            return self._attn(x, cos, sin, swa, glob, k, v)

        def forward_kv(self, x, cos, sin, swa, glob, pos_offset, k_c, v_c):
            b, t, _ = x.shape
            k = self.wk(x).view(b, t, 2, 16).transpose(1, 2)
            v = self.wv(x).view(b, t, 2, 16).transpose(1, 2)
            k_c[:, :, pos_offset : pos_offset + t, :] = k
            v_c[:, :, pos_offset : pos_offset + t, :] = v
            return self._attn(x, cos, sin, swa, glob, k_c[:, :, : pos_offset + t, :], v_c[:, :, : pos_offset + t, :])

    class _DummyTarget:
        def __init__(self):
            self.layers = [_DummyLayer(32) for _ in range(6)]
            self.emb = torch.nn.Embedding(64, 32)
            self.output_norm = torch.ones(32)
            self.lm_head_w = torch.randn(64, 32)
            self.inv_freq = torch.ones(8)
            self.sliding_window = 16

        def embed_text(self, tok):
            return self.emb(tok)

        def _rope(self, pos):
            return pos, pos

        def _masks(self, q_pos, k_len):
            k_pos = torch.arange(k_len)
            delta = q_pos[:, None] - k_pos[None, :]
            g = (delta >= 0)[None, None]
            return g, g

        def softcap_logits(self, h):
            return F.linear(h, self.lm_head_w)

    tgt = _DummyTarget()
    # Check dummy KV dim matches helper (16 instead of 128 in dummy)
    orig_alloc = alloc_multi_loop_kv_batched
    def _dummy_alloc(n_l, b, ml, dev, dt, sp):
        base = [(torch.empty(b, 2, ml, 16), torch.empty(b, 2, ml, 16)) for _ in range(n_l)]
        if sp.window is None or sp.n_loops == 0 or sp.alpha == 0.0 or sp.shared_kv:
            return base, []
        s, e = sp.window
        pk = [[(torch.empty(b, 2, ml, 16), torch.empty(b, 2, ml, 16)) for _ in range(e - s)] for _ in range(sp.n_loops)]
        return base, pk
    globals()["alloc_multi_loop_kv_batched"] = _dummy_alloc
    try:
        prompts = [[1, 2, 3], [4, 5, 6, 7, 8], [9, 10], [11, 12, 13, 14]]
        for sp in [
            LoopSpec("base", None, 0, "const", 0.0),
            LoopSpec("L1_c", (1, 4), 1, "const", 0.4),
            LoopSpec("L2_dec", (1, 4), 2, "decay", 0.5),
            LoopSpec("L3_anc", (1, 4), 3, "anchor", 0.4, beta=0.25, norm_match=True),
            LoopSpec("L2_sqrt", (1, 4), 2, "sqrt_decay", 0.45),
        ]:
            b_outs, _ = batched_greedy_generate_multi_loop(tgt, prompts, sp, max_new_tokens=6, eos_ids=(999,))
            s_outs = [batched_greedy_generate_multi_loop(tgt, [p], sp, max_new_tokens=6, eos_ids=(999,))[0][0] for p in prompts]
            assert b_outs == s_outs, f"B=4 vs B=1 mismatch for {sp.name}: {b_outs} != {s_outs}"
    finally:
        globals()["alloc_multi_loop_kv_batched"] = orig_alloc

    # Verify spec builder & selector
    specs = build_stage1a_specs()
    assert len(specs) >= 40
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {"dry_run": True, "n_stage1a_specs": len(specs), "parity_b4_vs_b1": "EXACT"}
    (out_dir / "loop_science_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    return 0


def _load_math_corpus(aime_path: pathlib.Path | None, math_path: pathlib.Path | None):
    aime_rows = [json.loads(l) for l in aime_path.read_text().splitlines() if l.strip()] if aime_path and aime_path.exists() else []
    math_rows = [json.loads(l) for l in math_path.read_text().splitlines() if l.strip()] if math_path and math_path.exists() else []
    return math_rows[:48], aime_rows[:24]


def _format_math_prompt(tokenizer, problem: str, *, is_aime: bool, reasoning_effort: str = "high") -> str:
    suffix = (
        "\n\nPlease reason step by step, and put your final integer answer (between 0 and 999) within \\boxed{}."
        if is_aime
        else "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
    )
    msgs = [{"role": "user", "content": problem.strip() + suffix}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", default="")
    ap.add_argument("--draft-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--math500-jsonl", default="")
    ap.add_argument("--aime-jsonl", default="")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--math-max-tokens", type=int, default=4096)
    ap.add_argument("--aime-max-tokens", type=int, default=6144)
    ap.add_argument("--skip-stage1b", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        return run_dry_run(out_dir)

    from transformers import AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print('[loop_sci] {"step": 15, "stage": "load_and_unpack_bf16"}', flush=True)
    pilot = _load_sibling("train_dflash_lora_pilot")
    bf16_mod = _load_sibling("exp_bf16_pass1_showdown")
    tree_mod = _load_sibling("exp_tree_verify_gonogo")
    eval_mod = _load_sibling("eval_reasoning_suite")

    target = pilot.MuseGlimmerTargetINT4.from_hf_dir(args.target_dir, device)
    bf16_mod.unpack_target_to_bf16(target)
    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)
    mem_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[loop_sci] unpacked BF16 target in {time.time() - t0:.1f}s | VRAM={mem_gib:.2f} GiB", flush=True)

    # Tokenize disjoint 3-domain teacher-forcing corpus
    texts = MATH_SAMPLE_TEXTS + CODE_SAMPLE_TEXTS + SWE_PATCH_TEXTS
    tf_seqs = []
    for txt in texts:
        ids = tokenizer.encode(txt, add_special_tokens=True)
        if len(ids) > 768:
            ids = ids[:768]
        tf_seqs.append(torch.tensor([ids], dtype=torch.long, device=device))

    # Stage 1A: Multi-iteration recurrence, window, norm_match, shared_kv sweep
    print('[loop_sci] {"step": 22, "stage": "stage1a_teacher_sweep"}', flush=True)
    specs = build_stage1a_specs()
    spec_by_name = {s.name: s for s in specs}
    base_nll, base_top1, _, base_taps = _teacher_nll_and_top1(target, tf_seqs, specs[0], base_taps=None)
    print(f"[loop_sci] baseline NLL={base_nll:.5f} ppl={math.exp(base_nll):.3f} top1={base_top1:.4f}", flush=True)

    stage1a_rows: list[dict[str, Any]] = []
    for idx, sp in enumerate(specs, 1):
        if idx == 1:
            nll, top1, tap_cos = base_nll, base_top1, {}
        else:
            nll, top1, tap_cos, _ = _teacher_nll_and_top1(target, tf_seqs, sp, base_taps=base_taps)
        row = {
            **asdict(sp),
            "window": list(sp.window) if sp.window else None,
            "nll": round(nll, 5),
            "delta_nll": round(nll - base_nll, 5),
            "ppl": round(math.exp(min(nll, 20.0)), 4),
            "top1": round(top1, 5),
            "tap_cos": tap_cos,
        }
        stage1a_rows.append(row)
        if idx % 10 == 0 or idx == len(specs) or sp.n_loops == 0 or sp.shared_kv or sp.norm_match:
            print(
                f"[loop_sci] 1A {idx:2d}/{len(specs)} {sp.name:28s} dNLL={row['delta_nll']:+.5f} top1={top1:.4f} cos25={tap_cos.get('25', 1.0):.4f}",
                flush=True,
            )

    # Sort best non-baseline configs
    ranked = sorted([r for r in stage1a_rows if r["n_loops"] > 0 and not r["shared_kv"]], key=lambda r: r["nll"])
    print("[loop_sci] Top 10 Stage 1A configs:", flush=True)
    for r in ranked[:10]:
        print(f"  {r['name']:28s} L={r['n_loops']} mode={r['mode']:10s} dNLL={r['delta_nll']:+.5f} top1={r['top1']:.4f}", flush=True)

    # DFlash-2 compatibility check across L=0,1,2,3
    dflash_report: dict[str, Any] = {}
    if args.draft_dir and pathlib.Path(args.draft_dir).is_dir():
        print('[loop_sci] {"step": 40, "stage": "dflash2_compat"}', flush=True)
        draft_cfg_path = pathlib.Path(args.draft_dir) / "config.json"
        dcfg = pilot.DraftCfg.from_hf_config(json.loads(draft_cfg_path.read_text()))
        draft = pilot.TrainableDFlash2(dcfg).to(device=device, dtype=torch.bfloat16).eval()
        st_path = next(iter(sorted(pathlib.Path(args.draft_dir).glob("*.safetensors"))))
        pilot.load_assistant_weights(draft, st_path)
        compat_specs = [spec_by_name["baseline"]]
        for L in (1, 2, 3):
            cs = [r for r in ranked if r["n_loops"] == L]
            if cs:
                compat_specs.append(spec_by_name[cs[0]["name"]])
        dflash_report = _eval_dflash_acceptance(target, draft, dcfg, tree_mod, pilot, tf_seqs, compat_specs, device)
        print("[loop_sci] DFlash-2 compatibility:", json.dumps(dflash_report, indent=2), flush=True)
        del draft
        torch.cuda.empty_cache()

    # Save Stage 1A early
    (out_dir / "stage1a.json").write_text(json.dumps({
        "baseline_nll": base_nll,
        "baseline_top1": base_top1,
        "rows": stage1a_rows,
        "dflash_compat": dflash_report,
    }, indent=2) + "\n")

    stage1b_results: dict[str, Any] = {}
    if not args.skip_stage1b:
        math_rows, aime_rows = _load_math_corpus(
            pathlib.Path(args.aime_jsonl) if args.aime_jsonl else None,
            pathlib.Path(args.math500_jsonl) if args.math500_jsonl else None,
        )
        chosen = _pick_stage1b_configs(stage1a_rows, spec_by_name)
        print("[loop_sci] Stage 1B selected configs:", [c.name for c in chosen], flush=True)

        def _eval_split(split_name: str, rows: list[dict[str, Any]], is_aime: bool, max_new: int, sp: LoopSpec):
            if not rows:
                return None
            prompts = [
                tokenizer.encode(_format_math_prompt(tokenizer, r["problem"], is_aime=is_aime, reasoning_effort="high"), add_special_tokens=True)
                for r in rows
            ]
            # Auto-lower batch size for L>=2 if needed to stay safely inside 80 GB
            bs = args.batch_size
            if sp.n_loops >= 3:
                bs = min(bs, 12)
            elif sp.n_loops == 2:
                bs = min(bs, 16)
            ok_ids: list[str] = []
            tot_tok = 0
            tot_dec_s = 0.0
            tot_steps = 0
            n_trunc = 0
            recs: list[dict[str, Any]] = []
            for b0 in range(0, len(rows), bs):
                chunk_r = rows[b0 : b0 + bs]
                chunk_p = prompts[b0 : b0 + bs]
                outs, tm = batched_greedy_generate_multi_loop(target, chunk_p, sp, max_new_tokens=max_new)
                tot_dec_s += tm["decode_s"]
                tot_steps += tm["steps"]
                for r, gids in zip(chunk_r, outs):
                    raw = tokenizer.decode(gids, skip_special_tokens=False)
                    # Extract after final channel marker if present
                    final_txt = raw
                    for marker in ("<|channel|>final<|message|>", "</think>", "<|end_thought|>"):
                        if marker in final_txt:
                            final_txt = final_txt.rsplit(marker, 1)[-1]
                    pred = eval_mod.extract_answer(final_txt, is_aime=is_aime)
                    if pred is None:
                        pred = eval_mod.extract_answer(raw, is_aime=is_aime)
                    ok = eval_mod.answers_equal(pred, str(r["answer"]), is_aime=is_aime)
                    if ok:
                        ok_ids.append(str(r["id"]))
                    if len(gids) >= max_new:
                        n_trunc += 1
                    tot_tok += len(gids)
                    recs.append({
                        "id": str(r["id"]),
                        "gold": str(r["answer"]),
                        "pred": pred,
                        "correct": bool(ok),
                        "out_tokens": len(gids),
                        "truncated": len(gids) >= max_new,
                    })
            return {
                "split": split_name,
                "correct": len(ok_ids),
                "total": len(rows),
                "accuracy": round(len(ok_ids) / len(rows), 4),
                "passed_ids": sorted(ok_ids),
                "truncated": n_trunc,
                "avg_out_tokens": round(tot_tok / len(rows), 1),
                "decode_s": round(tot_dec_s, 1),
                "ms_per_step": round(1000.0 * tot_dec_s / max(tot_steps, 1), 2),
                "records": recs,
            }

        base_math_set: set[str] = set()
        base_aime_set: set[str] = set()
        for ci, sp in enumerate(chosen):
            step_now = 45 + int(50 * ci / max(len(chosen), 1))
            print(f'[loop_sci] {{"step": {step_now}, "stage": "stage1b_{sp.name}"}}', flush=True)
            tc = time.time()
            m_res = _eval_split("math500_l5", math_rows, False, args.math_max_tokens, sp)
            a_res = _eval_split("aime_24_25", aime_rows, True, args.aime_max_tokens, sp)
            if sp.name == "baseline":
                if m_res:
                    base_math_set = set(m_res["passed_ids"])
                if a_res:
                    base_aime_set = set(a_res["passed_ids"])
            entry: dict[str, Any] = {
                "spec": {**asdict(sp), "window": list(sp.window) if sp.window else None},
                "math500_l5": m_res,
                "aime_24_25": a_res,
                "wall_s": round(time.time() - tc, 1),
            }
            if m_res:
                ms = set(m_res["passed_ids"])
                m_res["flips"] = sorted(ms - base_math_set)
                m_res["regress"] = sorted(base_math_set - ms)
            if a_res:
                aset = set(a_res["passed_ids"])
                a_res["flips"] = sorted(aset - base_aime_set)
                a_res["regress"] = sorted(base_aime_set - aset)
            stage1b_results[sp.name] = entry
            # Persist incrementally after every config!
            (out_dir / "stage1b_progress.json").write_text(json.dumps(stage1b_results, indent=2) + "\n")
            m_str = f"MATH={m_res['correct']}/{m_res['total']} (+{len(m_res['flips'])}/-{len(m_res['regress'])}, {m_res['avg_out_tokens']:.0f}t)" if m_res else "MATH=N/A"
            a_str = f"AIME={a_res['correct']}/{a_res['total']} (+{len(a_res['flips'])}/-{len(a_res['regress'])}, {a_res['avg_out_tokens']:.0f}t)" if a_res else "AIME=N/A"
            print(f"[loop_sci] 1B {sp.name:28s} | {m_str} | {a_str} | t={entry['wall_s']:.1f}s", flush=True)

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "vram_gib": round(mem_gib, 2),
        "baseline_nll": round(base_nll, 5),
        "baseline_top1": round(base_top1, 5),
        "stage1a_top10": ranked[:10],
        "dflash_compat": dflash_report,
        "stage1b": {
            k: {
                "spec": v["spec"],
                "wall_s": v["wall_s"],
                "math500_l5": {kk: vv for kk, vv in (v["math500_l5"] or {}).items() if kk != "records"} if v["math500_l5"] else None,
                "aime_24_25": {kk: vv for kk, vv in (v["aime_24_25"] or {}).items() if kk != "records"} if v["aime_24_25"] else None,
            }
            for k, v in stage1b_results.items()
        },
    }
    (out_dir / "loop_science_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[loop_sci] DONE in {report['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
