#!/usr/bin/env python3
"""Phase 6B: DFlash-2 Drafter LoRA + Conv/Selector Pilot Trainer (standalone PyTorch).

Implements exact `DFlash2DraftModel` and `MuseGlimmerForConditionalGeneration` (INT4)
inference semantics from ExecuTorch (`3c0b0e2`) in pure PyTorch with:
  - Exact 81-tensor `meta-models/Muse-Glimmer-1.5-30B-assistant` checkpoint loading
  - LoRA (default r=64, alpha=128) on all 36 quantized linears (fc, q/k/v/o, gate/up/down)
  - Full BF16 training on `DFlashGroupedConv` (~111M) and `CandidateSelector` (~105M)
  - Multi-block non-causal sliding-window attention (|q_pos - k_pos| < 2048) sharing one
    context K/V pass across disjoint 16-token anchor blocks per sequence
  - Exact on-policy INT4 quantized target teacher (`MuseGlimmerTargetINT4`, shards 1-3 only)
    for soft-KL distillation (top-64) + teacher-forced CandidateSelector pairwise CE
  - Zero SWE-bench_Lite repo leakage check (normalized repo names)
  - Step-0 fail-fast gate on held-out SWE-bench_Lite teacher-forced + greedy rollout eval
  - Post-training BF16 -> `fq4_w4a16` (gs=256) in-place PTQ delta evaluation
  - `--dry-run` mode for fast offline CPU verification with tiny synthetic models

Does NOT depend on ExecuTorch; saves compact trainable adapter (~512 MB BF16) for the pilot.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import pathlib
import random
import re
import sys
import time
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

MASK_TOKEN_ID = 201818
TARGET_LAYER_IDS = (1, 13, 25, 37, 49)  # 0-indexed HF decoder layer outputs
QK_SCALE = 43.7840518911 / math.sqrt(128.0)
OUTPUT_MULTIPLIER = 0.19611613513818404
LOGIT_SOFTCAP = 20.0
EOS_TOKEN_IDS = (200001, 200008)


# ---------------------------------------------------------------------------
# Config & Repo Leakage Guard
# ---------------------------------------------------------------------------


@dataclass
class DraftCfg:
    dim: int = 6656
    n_layers: int = 5
    n_heads: int = 32
    n_kv_heads: int = 8
    head_dim: int = 128
    ffn_dim: int = 19968
    vocab_size: int = 202048
    block_size: int = 16
    n_target_layers: int = 5
    sliding_window: int = 2048
    rope_theta: float = 500000.0
    norm_eps: float = 1e-5
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    mask_token_id: int = MASK_TOKEN_ID

    @classmethod
    def from_hf_config(cls, cfg: dict) -> "DraftCfg":
        dc = cfg.get("dflash_config", {})
        rope = cfg.get("rope_parameters", {})
        return cls(
            dim=cfg["hidden_size"],
            n_layers=cfg["num_hidden_layers"],
            n_heads=cfg["num_attention_heads"],
            n_kv_heads=cfg["num_key_value_heads"],
            head_dim=cfg["head_dim"],
            ffn_dim=cfg["intermediate_size"],
            vocab_size=cfg["vocab_size"],
            block_size=dc.get("block_size", 16),
            n_target_layers=len(dc.get("target_layer_ids", list(TARGET_LAYER_IDS))),
            sliding_window=cfg.get("sliding_window", 2048),
            rope_theta=rope.get("rope_theta", 500000.0),
            norm_eps=cfg.get("rms_norm_eps", 1e-5),
            conv_kernel_size=dc.get("conv_kernel_size", 2),
            conv_group_size=dc.get("conv_group_size", 16),
            selector_rank=dc.get("selector_rank", 256),
            selector_top_k=dc.get("selector_top_k", 16),
            mask_token_id=dc.get("mask_token_id", MASK_TOKEN_ID),
        )


def normalize_repo(repo: str) -> str:
    """Normalize SWE-smith / SWE-bench repo identifiers for strict overlap checks.

    Examples:
        "swesmith/astropy__astropy.deadbeef" -> "astropy/astropy"
        "astropy/astropy" -> "astropy/astropy"
    """
    r = (repo or "").strip().lower()
    if r.startswith("swesmith/"):
        r = r[len("swesmith/") :]
    if "." in r:
        r = r.split(".", 1)[0]
    r = r.replace("__", "/")
    return r


def check_no_leakage(train_repos: Iterable[str], heldout_repos: set[str]) -> list[str]:
    norm_heldout = {normalize_repo(r) for r in heldout_repos if r}
    norm_train = {normalize_repo(r) for r in train_repos if r}
    overlap = sorted(norm_train & norm_heldout)
    if overlap:
        raise ValueError(f"SWE-bench_Lite leakage detected in train repos: {overlap[:10]}")
    return overlap


# ---------------------------------------------------------------------------
# Shared Math Primitives
# ---------------------------------------------------------------------------


def rotate_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


def fractional_q4_qdq(x: torch.Tensor, group_size: int = 256) -> torch.Tensor:
    """4-bit fractional quantize-dequantize matching ExecuTorch model.py:181."""
    rows = x.float().unflatten(-1, (x.shape[-1] // group_size, group_size))
    low = rows.amin(dim=-1, keepdim=True)
    high = rows.amax(dim=-1, keepdim=True)
    span = high - low
    span = torch.where(span > 0, span, high.abs())
    scale = (span * (1.0 / 15.0)).clamp_min(2**-24).to(torch.float16).float()
    offset = (low / scale).to(torch.float16).float()
    codes = torch.round(rows / scale - offset).clamp(0, 15)
    return ((codes + offset) * scale).flatten(-2).to(x.dtype)


def _unpack_fq4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    group_size: int = 256,
) -> torch.Tensor:
    n, half_k = weight_packed.shape
    k = half_k * 2
    q_even = weight_packed & 0x0F
    q_odd = weight_packed >> 4
    q = torch.stack((q_even, q_odd), dim=-1).reshape(n, k).float()
    q = q.view(n, k // group_size, group_size)
    out = (q + weight_offset.float().unsqueeze(-1)) * weight_scale.float().unsqueeze(-1)
    return out.view(n, k).to(torch.bfloat16)


_UNPACK_FQ4_COMPILED = None
_UNPACK_FQ4_COMPILE_TRIED = False


def _unpack_fq4_maybe_compiled(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    group_size: int = 256,
) -> torch.Tensor:
    global _UNPACK_FQ4_COMPILED, _UNPACK_FQ4_COMPILE_TRIED
    if not weight_packed.is_cuda:
        return _unpack_fq4(weight_packed, weight_scale, weight_offset, group_size)
    if not _UNPACK_FQ4_COMPILE_TRIED:
        _UNPACK_FQ4_COMPILE_TRIED = True
        try:
            _UNPACK_FQ4_COMPILED = torch.compile(_unpack_fq4)
            print("[pilot] Enabled torch.compile(_unpack_fq4) for fast target dequant", flush=True)
        except Exception as exc:
            print(f"[pilot] torch.compile(_unpack_fq4) unavailable ({exc}); using eager", flush=True)
            _UNPACK_FQ4_COMPILED = None
    fn = _UNPACK_FQ4_COMPILED
    if fn is not None:
        try:
            return fn(weight_packed, weight_scale, weight_offset, group_size)
        except Exception as exc:
            print(f"[pilot] compiled _unpack_fq4 failed ({exc}); falling back to eager", flush=True)
            _UNPACK_FQ4_COMPILED = None
    return _unpack_fq4(weight_packed, weight_scale, weight_offset, group_size)


class PackedFQ4Linear(nn.Module):
    """Frozen packed fractional_q4 (gs=256) linear layer for online target forward."""

    def __init__(
        self,
        weight_packed: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_offset: torch.Tensor,
        group_size: int = 256,
    ):
        super().__init__()
        self.group_size = group_size
        self.out_features = weight_packed.shape[0]
        self.in_features = weight_packed.shape[1] * 2
        self.register_buffer("weight_packed", weight_packed, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)
        self.register_buffer("weight_offset", weight_offset, persistent=False)

    def dequant(self) -> torch.Tensor:
        return _unpack_fq4_maybe_compiled(
            self.weight_packed, self.weight_scale, self.weight_offset, self.group_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequant()
        return F.linear(x.to(w.dtype), w)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), (self.weight.shape[0],), self.weight.float(), self.eps).to(x.dtype)


# ---------------------------------------------------------------------------
# DFlash-2 Draft Model (exact 81-tensor HF schema)
# ---------------------------------------------------------------------------


class GroupedConv(nn.Module):
    def __init__(self, dim: int, taps: int, group_size: int):
        super().__init__()
        self.taps = taps
        self.group_size = group_size
        self.num_groups = dim // group_size
        base = torch.zeros(2, taps, dim)
        base[:, 0] = 1.0
        self.base_kernel = nn.Parameter(base)
        self.kernel_projection = nn.Linear(dim, 2 * taps * self.num_groups, bias=False)

    def _conv(self, x: torch.Tensor, delta: torch.Tensor, side: int) -> torch.Tensor:
        # x: [B, T, D], delta: [B, T, taps, num_groups]
        blocks = x.float().unflatten(-1, (self.num_groups, self.group_size))
        coeffs = (
            self.base_kernel[side].float().view(1, 1, self.taps, self.num_groups, self.group_size)
            + delta.float().unsqueeze(-1)
        )
        out = coeffs[:, :, 0] * blocks
        for tap in range(1, self.taps):
            shifted = F.pad(blocks, (0, 0, 0, 0, tap, 0))[:, : x.shape[1]]
            out = out + coeffs[:, :, tap] * shifted
        return out.flatten(-2).to(x.dtype)

    def prepare(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coeffs = self.kernel_projection(x).unflatten(-1, (2, self.taps, self.num_groups))
        return self._conv(x, coeffs[:, :, 0], 0), coeffs[:, :, 1]

    def finish(self, x: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
        return self._conv(x, coeffs, 1)


class CandidateSelector(nn.Module):
    def __init__(self, dim: int, vocab_size: int, rank: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.predecessor_codebook = nn.Embedding(vocab_size, rank)
        self.successor_codebook = nn.Embedding(vocab_size, rank)
        self.hidden_projection = nn.Linear(dim, rank, bias=False)

    def score(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        # candidate_ids: [B, L, K], unary_logits: [B, L, K], hidden_states: [B, L, D], anchor_token_ids: [B]
        pred_ids = torch.cat(
            (anchor_token_ids[:, None, None].expand(-1, 1, self.top_k), candidate_ids[:, :-1]),
            dim=1,
        )
        preds = self.predecessor_codebook(pred_ids).float()
        succs = self.successor_codebook(candidate_ids).float()
        h = self.hidden_projection(hidden_states).float()
        pair = torch.einsum("blpr,blcr->blpc", preds * h[:, :, None], succs)
        return unary_logits.float()[:, :, None] + pair

    def score_teacher_forced(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        prev_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        # prev_token_ids: [B, L] (teacher-forced predecessor for each slot 1..15)
        preds = self.predecessor_codebook(prev_token_ids).float()  # [B, L, R]
        succs = self.successor_codebook(candidate_ids).float()     # [B, L, K, R]
        h = self.hidden_projection(hidden_states).float()          # [B, L, R]
        pair = torch.einsum("blr,blcr->blc", preds * h, succs)
        return unary_logits.float() + pair


def decode_selector_greedy(candidate_ids: torch.Tensor, pair_scores: torch.Tensor) -> torch.Tensor:
    """Sequential greedy decoding over CandidateSelector pairwise scores.

    Args:
        candidate_ids: [B, L, K]
        pair_scores: [B, L, K, K] (for l=0, row p=0 uses the anchor token)
    Returns:
        selected_token_ids: [B, L]
    """
    b, l, _ = candidate_ids.shape
    out = torch.empty((b, l), dtype=candidate_ids.dtype, device=candidate_ids.device)
    prev_idx = pair_scores[:, 0, 0, :].argmax(dim=-1)  # [B]
    arange_b = torch.arange(b, device=candidate_ids.device)
    out[:, 0] = candidate_ids[arange_b, 0, prev_idx]
    for pos in range(1, l):
        prev_idx = pair_scores[arange_b, pos, prev_idx, :].argmax(dim=-1)
        out[:, pos] = candidate_ids[arange_b, pos, prev_idx]
    return out


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.dropout(x).float(), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)

    def merged_weight(self) -> torch.Tensor:
        w = self.base.weight.detach().float()
        w = w + (self.lora_b.detach() @ self.lora_a.detach()) * self.scale
        return w.to(self.base.weight.dtype)


class DraftSelfAttention(nn.Module):
    def __init__(self, cfg: DraftCfg):
        super().__init__()
        q_dim = cfg.n_heads * cfg.head_dim
        kv_dim = cfg.n_kv_heads * cfg.head_dim
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.attn_scale = 1.0 / math.sqrt(cfg.head_dim)
        self.q_proj = nn.Linear(cfg.dim, q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, cfg.dim, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)


class DraftMLP(nn.Module):
    def __init__(self, cfg: DraftCfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DraftLayer(nn.Module):
    def __init__(self, cfg: DraftCfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.self_attn = DraftSelfAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.mlp = DraftMLP(cfg)
        self.attention_conv = GroupedConv(cfg.dim, cfg.conv_kernel_size, cfg.conv_group_size)
        self.mlp_conv = GroupedConv(cfg.dim, cfg.conv_kernel_size, cfg.conv_group_size)

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        cos_ctx: torch.Tensor,
        sin_ctx: torch.Tensor,
        cos_blk: torch.Tensor,
        sin_blk: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        n_ctx = ctx.shape[1]
        attn = self.self_attn
        h, c_attn = self.attention_conv.prepare(self.input_layernorm(x))
        k_ctx = attn.k_norm(attn.k_proj(ctx).view(b, n_ctx, attn.n_kv_heads, attn.head_dim)).transpose(1, 2)
        v_ctx = attn.v_proj(ctx).view(b, n_ctx, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        k_ctx = rotate_half(k_ctx, cos_ctx, sin_ctx)

        k_blk = attn.k_norm(attn.k_proj(h).view(b, t, attn.n_kv_heads, attn.head_dim)).transpose(1, 2)
        v_blk = attn.v_proj(h).view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        k_blk = rotate_half(k_blk, cos_blk, sin_blk)
        q = attn.q_norm(attn.q_proj(h).view(b, t, attn.n_heads, attn.head_dim)).transpose(1, 2)
        q = rotate_half(q, cos_blk, sin_blk)

        k = torch.cat([k_ctx, k_blk], dim=2)
        v = torch.cat([v_ctx, v_blk], dim=2)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=True, scale=attn.attn_scale
        )
        y = attn.o_proj(y.transpose(1, 2).contiguous().reshape(b, t, -1))
        x = x + self.attention_conv.finish(y, c_attn)

        hm, c_mlp = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        x = x + self.mlp_conv.finish(self.mlp(hm), c_mlp)
        return x

    def forward_multiblock(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        cos_ctx: torch.Tensor,
        sin_ctx: torch.Tensor,
        cos_blk: torch.Tensor,
        sin_blk: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """x: [M, B_blk, D], ctx: [1, L, D], cos/sin_blk: [1, 1, M*B_blk, Hd/2]."""
        m, b_blk, d = x.shape
        n_ctx = ctx.shape[1]
        mt = m * b_blk
        attn = self.self_attn

        # Conv strictly within each 16-token block
        h, c_attn = self.attention_conv.prepare(self.input_layernorm(x))

        # Project context K/V ONCE across all M blocks
        k_ctx = attn.k_norm(attn.k_proj(ctx).view(1, n_ctx, attn.n_kv_heads, attn.head_dim)).transpose(1, 2)
        v_ctx = attn.v_proj(ctx).view(1, n_ctx, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        k_ctx = rotate_half(k_ctx, cos_ctx, sin_ctx)

        h_flat = h.reshape(1, mt, d)
        k_blk = attn.k_norm(attn.k_proj(h_flat).view(1, mt, attn.n_kv_heads, attn.head_dim)).transpose(1, 2)
        v_blk = attn.v_proj(h_flat).view(1, mt, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        k_blk = rotate_half(k_blk, cos_blk, sin_blk)
        q = attn.q_norm(attn.q_proj(h_flat).view(1, mt, attn.n_heads, attn.head_dim)).transpose(1, 2)
        q = rotate_half(q, cos_blk, sin_blk)

        k = torch.cat([k_ctx, k_blk], dim=2)
        v = torch.cat([v_ctx, v_blk], dim=2)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=True, scale=attn.attn_scale
        )
        y = attn.o_proj(y.transpose(1, 2).contiguous().reshape(m, b_blk, -1))
        x = x + self.attention_conv.finish(y, c_attn)

        hm, c_mlp = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        x = x + self.mlp_conv.finish(self.mlp(hm), c_mlp)
        return x


class TrainableDFlash2(nn.Module):
    def __init__(self, cfg: DraftCfg):
        super().__init__()
        self.cfg = cfg
        self.fc = nn.Linear(cfg.n_target_layers * cfg.dim, cfg.dim, bias=False)
        self.hidden_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.layers = nn.ModuleList([DraftLayer(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.candidate_selector = CandidateSelector(
            cfg.dim, cfg.vocab_size, cfg.selector_rank, cfg.selector_top_k
        )

    def _rope(self, positions: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (
            self.cfg.rope_theta
            ** (torch.arange(0, self.cfg.head_dim, 2, device=device, dtype=torch.float32) / self.cfg.head_dim)
        )
        freqs = torch.outer(positions.float(), inv_freq)
        return torch.cos(freqs).unsqueeze(0).unsqueeze(0), torch.sin(freqs).unsqueeze(0).unsqueeze(0)

    def forward(
        self,
        noise_emb: torch.Tensor,
        target_hidden: torch.Tensor,
        ctx_pos: torch.Tensor,
        blk_pos: torch.Tensor,
    ) -> torch.Tensor:
        key_pos = torch.cat([ctx_pos, blk_pos], dim=0)
        attn_mask = ((blk_pos[:, None] - key_pos[None, :]).abs() < self.cfg.sliding_window)[None, None]
        cos_ctx, sin_ctx = self._rope(ctx_pos, noise_emb.device)
        cos_blk, sin_blk = self._rope(blk_pos, noise_emb.device)
        ctx = self.hidden_norm(self.fc(target_hidden))
        x = noise_emb
        for layer in self.layers:
            x = layer(x, ctx, cos_ctx, sin_ctx, cos_blk, sin_blk, attn_mask)
        return self.norm(x)

    def forward_multiblock(
        self,
        noise_emb: torch.Tensor,
        target_hidden: torch.Tensor,
        ctx_pos: torch.Tensor,
        blk_starts: torch.Tensor,
    ) -> torch.Tensor:
        """Multi-block forward sharing one context K/V pass across M disjoint blocks.

        Args:
            noise_emb: [M, B_blk, D]
            target_hidden: [1, L, 5*D]
            ctx_pos: [L] (0..L-1)
            blk_starts: [M]
        Returns:
            hidden: [M, B_blk, D]
        """
        m, b_blk, _ = noise_emb.shape
        device = noise_emb.device
        offs = torch.arange(b_blk, device=device, dtype=torch.long)
        q_pos = (blk_starts[:, None] + offs[None, :]).reshape(-1)  # [M*B_blk]
        q_blk = torch.arange(m, device=device, dtype=torch.long).repeat_interleave(b_blk)  # [M*B_blk]
        q_start = blk_starts.repeat_interleave(b_blk)  # [M*B_blk]

        vis_ctx = (ctx_pos[None, :] < q_start[:, None]) & (
            (q_pos[:, None] - ctx_pos[None, :]).abs() < self.cfg.sliding_window
        )
        vis_blk = q_blk[:, None] == q_blk[None, :]
        attn_mask = torch.cat([vis_ctx, vis_blk], dim=1)[None, None]  # [1, 1, M*B_blk, L + M*B_blk]

        cos_ctx, sin_ctx = self._rope(ctx_pos, device)
        cos_blk, sin_blk = self._rope(q_pos, device)
        ctx = self.hidden_norm(self.fc(target_hidden))
        x = noise_emb
        for layer in self.layers:
            x = layer.forward_multiblock(x, ctx, cos_ctx, sin_ctx, cos_blk, sin_blk, attn_mask)
        return self.norm(x)


_ASSISTANT_KEY_MAP = {
    "candidate_selector.predecessor_codebook": "candidate_selector.predecessor_codebook.weight",
    "candidate_selector.successor_codebook": "candidate_selector.successor_codebook.weight",
}


def load_assistant_weights(model: TrainableDFlash2, safetensors_path: str | pathlib.Path) -> int:
    from safetensors.torch import load_file

    raw = load_file(str(safetensors_path), device="cpu")
    remapped = {_ASSISTANT_KEY_MAP.get(k, k): v for k, v in raw.items()}
    missing, unexpected = model.load_state_dict(remapped, strict=True)
    assert not missing and not unexpected, f"missing={missing} unexpected={unexpected}"
    return len(remapped)


LORA_SUFFIXES = (
    "fc",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def apply_lora(
    model: TrainableDFlash2,
    r: int = 64,
    alpha: float = 128.0,
    dropout: float = 0.0,
    train_conv: bool = True,
    train_selector: bool = True,
) -> int:
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in LORA_SUFFIXES:
            model.set_submodule(name, LoRALinear(mod, r=r, alpha=alpha, dropout=dropout))
            wrapped += 1
    for name, p in model.named_parameters():
        if train_conv and ("attention_conv." in name or "mlp_conv." in name):
            p.requires_grad_(True)
        elif train_selector and "candidate_selector." in name:
            p.requires_grad_(True)
    return wrapped


def save_trainable_adapter(model: TrainableDFlash2, out_path: pathlib.Path, meta: dict | None = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in model.named_parameters() if v.requires_grad}
    torch.save({"adapter": sd, "meta": meta or {}}, out_path)


def snapshot_trainable_cpu(model: TrainableDFlash2) -> dict[str, torch.Tensor]:
    return {k: v.detach().to(device="cpu").clone() for k, v in model.named_parameters() if v.requires_grad}


def restore_trainable_cpu(model: TrainableDFlash2, snap: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in snap.items():
            params[k].copy_(v.to(device=params[k].device, dtype=params[k].dtype))


def apply_fq4_ptq_inplace(model: TrainableDFlash2, group_size: int = 256) -> int:
    """Merge LoRA deltas and apply in-place fractional_q4 (gs=256) QDQ to all 36 linears."""
    count = 0
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, LoRALinear):
                w_merged = mod.merged_weight()
                w_q = fractional_q4_qdq(w_merged, group_size=group_size)
                mod.base.weight.copy_(w_q)
                mod.lora_b.zero_()
                count += 1
    return count


# ---------------------------------------------------------------------------
# Frozen INT4 Target Teacher (shards 1-3 only, exact ExecuTorch math)
# ---------------------------------------------------------------------------


class TargetAttention(nn.Module):
    def __init__(self, layer_idx: int, q_proj, k_proj, v_proj, gate_proj, o_proj, sliding_window: int = 2048):
        super().__init__()
        self.layer_idx = layer_idx
        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.gate_proj = gate_proj
        self.o_proj = o_proj
        self.n_heads = 32
        self.n_kv_heads = 2
        self.head_dim = 128
        self.use_rope = (layer_idx % 4) != 3
        self.is_sliding = (layer_idx % 4) != 3
        self.sliding_window = sliding_window
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)

    def _proj_qkvg(self, h: torch.Tensor):
        b, t, _ = h.shape
        q = self.q_proj(h).view(b, t, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(b, t, self.n_kv_heads, self.head_dim)
        v = self.v_proj(h).view(b, t, self.n_kv_heads, self.head_dim)
        g = self.gate_proj(h).view(b, t, self.n_heads, self.head_dim)
        q = F.rms_norm(q.float(), (self.head_dim,), None, 1e-5)
        q = (q * QK_SCALE).to(h.dtype)
        k = F.rms_norm(k.float(), (self.head_dim,), None, 1e-5).to(h.dtype)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), g

    def forward_full(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, _ = h.shape
        q, k, v, g = self._proj_qkvg(h)
        if self.use_rope:
            q = rotate_half(q, cos, sin)
            k = rotate_half(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=False, enable_gqa=True, scale=self.attn_scale
        )
        y = y.transpose(1, 2).contiguous()
        y = torch.sigmoid(g.float()).to(y.dtype) * y
        return self.o_proj(y.reshape(b, t, -1))

    def forward_kv(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
        pos_offset: int,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _ = h.shape
        q, k, v, g = self._proj_qkvg(h)
        if self.use_rope:
            q = rotate_half(q, cos, sin)
            k = rotate_half(k, cos, sin)
        end = pos_offset + t
        k_cache[:, :, pos_offset:end, :] = k
        v_cache[:, :, pos_offset:end, :] = v
        y = F.scaled_dot_product_attention(
            q,
            k_cache[:, :, :end, :],
            v_cache[:, :, :end, :],
            attn_mask=mask,
            is_causal=False,
            enable_gqa=True,
            scale=self.attn_scale,
        )
        y = y.transpose(1, 2).contiguous()
        y = torch.sigmoid(g.float()).to(y.dtype) * y
        return self.o_proj(y.reshape(b, t, -1))


class TargetLayer(nn.Module):
    def __init__(self, idx: int, attn: TargetAttention, gate_p, up_p, down_p, norms: dict[str, torch.Tensor]):
        super().__init__()
        self.idx = idx
        self.attn = attn
        self.gate_proj = gate_p
        self.up_proj = up_p
        self.down_proj = down_p
        self.register_buffer("in_norm", norms["input_layernorm"], persistent=False)
        self.register_buffer("post_attn_norm", norms["post_attention_layernorm"], persistent=False)
        self.register_buffer("pre_ffn_norm", norms["pre_feedforward_layernorm"], persistent=False)
        self.register_buffer("post_ffn_norm", norms["post_feedforward_layernorm"], persistent=False)

    @staticmethod
    def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        return F.rms_norm(x.float(), (w.shape[0],), w, eps).to(torch.bfloat16)

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        h = self._rms(x, self.pre_ffn_norm, 1e-5)
        g = self.gate_proj(h).float()
        u = self.up_proj(h).float()
        return self.down_proj((g * torch.sigmoid(g) * u).to(torch.bfloat16))

    def forward_full(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, swa_mask: torch.Tensor, glob_mask: torch.Tensor) -> torch.Tensor:
        mask = swa_mask if self.attn.is_sliding else glob_mask
        h = self._rms(x, self.in_norm, 1e-5)
        x = x + self._rms(self.attn.forward_full(h, cos, sin, mask), self.post_attn_norm, 1e-8)
        x = x + self._rms(self._mlp(x), self.post_ffn_norm, 1e-8)
        return x

    def forward_kv(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        swa_mask: torch.Tensor,
        glob_mask: torch.Tensor,
        pos_offset: int,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        mask = swa_mask if self.attn.is_sliding else glob_mask
        h = self._rms(x, self.in_norm, 1e-5)
        x = x + self._rms(self.attn.forward_kv(h, cos, sin, mask, pos_offset, k_cache, v_cache), self.post_attn_norm, 1e-8)
        x = x + self._rms(self._mlp(x), self.post_ffn_norm, 1e-8)
        return x


class MuseGlimmerTargetINT4(nn.Module):
    def __init__(
        self,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        output_norm_weight: torch.Tensor,
        layers: list[TargetLayer],
        sliding_window: int = 2048,
        rope_theta: float = 500000.0,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding.from_pretrained(embed_weight, freeze=True)
        self.lm_head_w = nn.Parameter(lm_head_weight, requires_grad=False)
        self.register_buffer("output_norm", output_norm_weight, persistent=False)
        self.layers = nn.ModuleList(layers)
        self.sliding_window = sliding_window
        self.rope_theta = rope_theta
        self.register_buffer(
            "inv_freq",
            1.0 / (rope_theta ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0)),
            persistent=False,
        )

    @classmethod
    def from_hf_dir(cls, target_dir: str | pathlib.Path, device: torch.device) -> "MuseGlimmerTargetINT4":
        from safetensors import safe_open

        tdir = pathlib.Path(target_dir)
        shards = sorted(str(p) for p in tdir.glob("model-0000[123]-of-00004.safetensors"))
        if len(shards) != 3:
            raise FileNotFoundError(f"Expected 3 language shards in {tdir}, found {shards}")
        # Map every language_model/lm_head key -> shard path
        key_to_shard: dict[str, str] = {}
        for sp in shards:
            with safe_open(sp, framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith("model.vision_"):
                        continue
                    key_to_shard[k] = sp

        handles = {sp: safe_open(sp, framework="pt", device="cpu") for sp in shards}

        def get_t(k: str) -> torch.Tensor:
            return handles[key_to_shard[k]].get_tensor(k)

        def load_fq4(prefix: str) -> PackedFQ4Linear:
            wp = get_t(f"{prefix}.weight_packed").to(device)
            ws = get_t(f"{prefix}.weight_scale").to(device)
            wo = get_t(f"{prefix}.weight_offset").to(device)
            return PackedFQ4Linear(wp, ws, wo, group_size=256)

        def load_dequant_bf16(prefix: str) -> torch.Tensor:
            wp = get_t(f"{prefix}.weight_packed").to(device)
            ws = get_t(f"{prefix}.weight_scale").to(device)
            wo = get_t(f"{prefix}.weight_offset").to(device)
            return _unpack_fq4(wp, ws, wo, group_size=256)

        embed_w = load_dequant_bf16("model.language_model.embed_tokens")
        lm_head_w = load_dequant_bf16("lm_head")
        # Final output norm has NO +1.0 shift
        out_norm = get_t("model.language_model.norm.weight").bfloat16().float().to(device)

        layers: list[TargetLayer] = []
        for i in range(52):
            p = f"model.language_model.layers.{i}"
            attn = TargetAttention(
                i,
                load_fq4(f"{p}.self_attn.q_proj"),
                load_fq4(f"{p}.self_attn.k_proj"),
                load_fq4(f"{p}.self_attn.v_proj"),
                load_fq4(f"{p}.self_attn.gate_proj"),
                load_fq4(f"{p}.self_attn.o_proj"),
            )
            # Layer norms store deltas from 1.0 -> bf16(w + 1.0) held in FP32
            norms = {
                nk: (get_t(f"{p}.{nk}.weight").bfloat16() + 1.0).float().to(device)
                for nk in (
                    "input_layernorm",
                    "post_attention_layernorm",
                    "pre_feedforward_layernorm",
                    "post_feedforward_layernorm",
                )
            }
            layers.append(
                TargetLayer(
                    i,
                    attn,
                    load_fq4(f"{p}.mlp.gate_proj"),
                    load_fq4(f"{p}.mlp.up_proj"),
                    load_fq4(f"{p}.mlp.down_proj"),
                    norms,
                )
            )
        return cls(embed_w, lm_head_w, out_norm, layers).to(device).eval()

    def embed_text(self, tokens: torch.Tensor) -> torch.Tensor:
        e = self.embed_tokens(tokens)
        return F.rms_norm(e.float(), (e.shape[-1],), None, 1e-5).to(torch.bfloat16)

    def softcap_logits(self, h_normed: torch.Tensor) -> torch.Tensor:
        raw = F.linear(h_normed.to(self.lm_head_w.dtype), self.lm_head_w).float()
        return LOGIT_SOFTCAP * torch.tanh(raw * (OUTPUT_MULTIPLIER / LOGIT_SOFTCAP))

    def _rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.outer(positions.float(), self.inv_freq)
        return torch.cos(freqs).unsqueeze(0).unsqueeze(0), torch.sin(freqs).unsqueeze(0).unsqueeze(0)

    def _masks(self, q_pos: torch.Tensor, k_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        k_pos = torch.arange(k_len, device=q_pos.device, dtype=torch.long)
        delta = q_pos[:, None] - k_pos[None, :]
        glob = (delta >= 0)[None, None]
        swa = ((delta >= 0) & (delta < self.sliding_window))[None, None]
        return swa, glob

    @torch.no_grad()
    def forward_teacher(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-sequence teacher forward (no KV cache).

        Args:
            tokens: [1, T]
        Returns:
            (tapped_hidden [1, T, 5*6656] BF16, normed_last [1, T, 6656] BF16)
        """
        t = tokens.shape[1]
        pos = torch.arange(t, device=tokens.device, dtype=torch.long)
        cos, sin = self._rope(pos)
        swa, glob = self._masks(pos, t)
        x = self.embed_text(tokens)
        taps: list[torch.Tensor] = []
        tap_set = set(TARGET_LAYER_IDS)
        for i, layer in enumerate(self.layers):
            x = layer.forward_full(x, cos, sin, swa, glob)
            if i in tap_set:
                taps.append(x)
        h_out = F.rms_norm(x.float(), (x.shape[-1],), self.output_norm, 1e-5).to(torch.bfloat16)
        return torch.cat(taps, dim=-1), h_out

    def alloc_kv_cache(self, max_len: int, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [
            (
                torch.empty((1, 2, max_len, 128), dtype=torch.bfloat16, device=device),
                torch.empty((1, 2, max_len, 128), dtype=torch.bfloat16, device=device),
            )
            for _ in range(len(self.layers))
        ]

    @torch.no_grad()
    def forward_step_kv(
        self,
        tokens: torch.Tensor,
        pos_offset: int,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = tokens.shape[1]
        pos = torch.arange(pos_offset, pos_offset + t, device=tokens.device, dtype=torch.long)
        cos, sin = self._rope(pos)
        swa, glob = self._masks(pos, pos_offset + t)
        x = self.embed_text(tokens)
        taps: list[torch.Tensor] = []
        tap_set = set(TARGET_LAYER_IDS)
        for i, layer in enumerate(self.layers):
            k_c, v_c = kv_cache[i]
            x = layer.forward_kv(x, cos, sin, swa, glob, pos_offset, k_c, v_c)
            if i in tap_set:
                taps.append(x)
        h_out = F.rms_norm(x.float(), (x.shape[-1],), self.output_norm, 1e-5).to(torch.bfloat16)
        return torch.cat(taps, dim=-1), h_out


# ---------------------------------------------------------------------------
# Losses (hard-CE for dry-run + soft-KL distill for full H100/A100 pilot)
# ---------------------------------------------------------------------------


def compute_dflash2_loss(
    model: TrainableDFlash2,
    lm_head_w: torch.Tensor,
    h_prop: torch.Tensor,
    target_tokens: torch.Tensor,
    prev_tokens: torch.Tensor,
    gamma: float = 0.92,
    lambda_pair: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits = F.linear(h_prop.float(), lm_head_w.float())
    b, l, v = logits.shape
    weights = torch.tensor([gamma ** i for i in range(l)], device=logits.device, dtype=torch.float32)
    weights = weights / weights.sum()

    ce_per_pos = F.cross_entropy(logits.reshape(-1, v), target_tokens.reshape(-1), reduction="none").reshape(b, l)
    l_unary = (ce_per_pos * weights[None, :]).mean(dim=0).sum()

    k = min(model.cfg.selector_top_k, v)
    unary_vals, cand_ids = torch.topk(logits.detach(), k=k, dim=-1)
    in_topk = (cand_ids == target_tokens.unsqueeze(-1)).any(dim=-1)
    cand_ids = cand_ids.clone()
    unary_vals = unary_vals.clone()
    miss_mask = ~in_topk
    if miss_mask.any():
        cand_ids[miss_mask, -1] = target_tokens[miss_mask]
        unary_vals[miss_mask, -1] = logits.detach().gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)[miss_mask]
    target_idx = (cand_ids == target_tokens.unsqueeze(-1)).float().argmax(dim=-1)

    pair_logits = model.candidate_selector.score_teacher_forced(cand_ids, unary_vals, h_prop, prev_tokens)
    pair_ce = F.cross_entropy(pair_logits.reshape(-1, k), target_idx.reshape(-1), reduction="none").reshape(b, l)
    l_pair = (pair_ce * weights[None, :]).mean(dim=0).sum()

    total = l_unary + lambda_pair * l_pair
    top1 = (logits.argmax(dim=-1) == target_tokens).float()
    cum_hit = torch.cumprod(top1, dim=-1).sum(dim=-1).mean()
    return total, {
        "loss": float(total.detach().item()),
        "l_unary": float(l_unary.detach().item()),
        "l_pair": float(l_pair.detach().item()),
        "top1_acc": float(top1.mean().item()),
        "est_prefix_acc": float(cum_hit.item()),
    }


def compute_dflash2_distill_loss(
    model: TrainableDFlash2,
    lm_head_w: torch.Tensor,
    h_prop: torch.Tensor,
    target_logits: torch.Tensor,
    prev_tokens: torch.Tensor,
    gamma: float = 0.92,
    lambda_pair: float = 0.5,
    top_k_kl: int = 64,
    loss_mode: str = "softcap_kl",
    train_selector: bool = True,
) -> tuple[torch.Tensor, dict]:
    """On-policy DFlash-2 distillation loss with configurable unary objective & selector freeze.

    Args:
        h_prop: [M, L, D] normalized draft hidden states for slots 1..15
        target_logits: [M, L, V] soft-capped quantized target logits predicting slots 1..15
        prev_tokens: [M, L] predecessor token IDs at slots 0..14
        loss_mode: "softcap_kl" (legacy), "hard_ce" (CE on target argmax), or "scaled_kl" (softcap-matched KL)
        train_selector: if False, CandidateSelector receives zero gradient (l_pair logged under no_grad)
    """
    draft_logits = F.linear(h_prop.to(lm_head_w.dtype), lm_head_w).float()  # raw, no softcap/mult
    m, l, v = draft_logits.shape
    weights = torch.tensor([gamma ** i for i in range(l)], device=draft_logits.device, dtype=torch.float32)
    weights = weights / weights.sum()

    y_star = target_logits.argmax(dim=-1)  # [M, L]
    if loss_mode == "hard_ce":
        ce_per_pos = F.cross_entropy(
            draft_logits.reshape(-1, v), y_star.reshape(-1), reduction="none"
        ).reshape(m, l)
        l_unary = (ce_per_pos * weights[None, :]).mean(dim=0).sum()
    elif loss_mode in ("softcap_kl", "scaled_kl"):
        k_kl = min(top_k_kl, v)
        t_vals, t_ids = torch.topk(target_logits.float(), k=k_kl, dim=-1)
        p_t = F.softmax(t_vals, dim=-1)
        d_for_kl = (
            LOGIT_SOFTCAP * torch.tanh(draft_logits * (OUTPUT_MULTIPLIER / LOGIT_SOFTCAP))
            if loss_mode == "scaled_kl"
            else draft_logits
        )
        log_p_d_all = F.log_softmax(d_for_kl, dim=-1)
        log_p_d = log_p_d_all.gather(-1, t_ids)
        kl_per_pos = (p_t * (p_t.clamp_min(1e-12).log() - log_p_d)).sum(dim=-1)  # [M, L]
        l_unary = (kl_per_pos * weights[None, :]).mean(dim=0).sum()
    else:
        raise ValueError(f"Unknown loss_mode: {loss_mode!r}")

    k_sel = min(model.cfg.selector_top_k, v)
    raw_unary_vals, raw_cand_ids = torch.topk(draft_logits.detach(), k=k_sel, dim=-1)

    if train_selector and lambda_pair > 0.0:
        cand_ids = raw_cand_ids.clone()
        unary_vals = raw_unary_vals.clone()
        in_topk = (cand_ids == y_star.unsqueeze(-1)).any(dim=-1)
        miss_mask = ~in_topk
        if miss_mask.any():
            cand_ids[miss_mask, -1] = y_star[miss_mask]
            unary_vals[miss_mask, -1] = draft_logits.detach().gather(-1, y_star.unsqueeze(-1)).squeeze(-1)[miss_mask]
        target_idx = (cand_ids == y_star.unsqueeze(-1)).float().argmax(dim=-1)
        pair_logits = model.candidate_selector.score_teacher_forced(cand_ids, unary_vals, h_prop, prev_tokens)
        pair_ce = F.cross_entropy(pair_logits.reshape(-1, k_sel), target_idx.reshape(-1), reduction="none").reshape(m, l)
        l_pair = (pair_ce * weights[None, :]).mean(dim=0).sum()
        total = l_unary + lambda_pair * l_pair
    else:
        with torch.no_grad():
            cand_ids = raw_cand_ids.clone()
            unary_vals = raw_unary_vals.clone()
            in_topk = (cand_ids == y_star.unsqueeze(-1)).any(dim=-1)
            miss_mask = ~in_topk
            if miss_mask.any():
                cand_ids[miss_mask, -1] = y_star[miss_mask]
                unary_vals[miss_mask, -1] = draft_logits.detach().gather(-1, y_star.unsqueeze(-1)).squeeze(-1)[miss_mask]
            target_idx = (cand_ids == y_star.unsqueeze(-1)).float().argmax(dim=-1)
            pair_logits = model.candidate_selector.score_teacher_forced(cand_ids, unary_vals, h_prop, prev_tokens)
            pair_ce = F.cross_entropy(pair_logits.reshape(-1, k_sel), target_idx.reshape(-1), reduction="none").reshape(m, l)
            l_pair = (pair_ce * weights[None, :]).mean(dim=0).sum()
        total = l_unary

    with torch.no_grad():
        top1_hit = (draft_logits.argmax(dim=-1) == y_star).float()
        unary_prefix_acc = torch.cumprod(top1_hit, dim=-1).sum(dim=-1).mean()
        # Deployed sequential greedy selector accuracy on UNMODIFIED top-K candidates (no y_star injection)
        full_pair = model.candidate_selector.score(raw_cand_ids, raw_unary_vals, h_prop, prev_tokens[:, 0])
        sel_ids = decode_selector_greedy(raw_cand_ids, full_pair)
        sel_hit = (sel_ids == y_star).float()
        sel_prefix_acc = torch.cumprod(sel_hit, dim=-1).sum(dim=-1).mean()
        draft_logit_std = float(draft_logits.std().item())
        slot_unary_acc = [round(float(x), 4) for x in top1_hit.mean(dim=0).tolist()]
        slot_selector_acc = [round(float(x), 4) for x in sel_hit.mean(dim=0).tolist()]

    return total, {
        "loss": float(total.detach().item()),
        "l_unary": float(l_unary.detach().item()),
        "l_pair": float(l_pair.detach().item()),
        "unary_top1_acc": float(top1_hit.mean().item()),
        "unary_prefix_acc": float(unary_prefix_acc.item()),
        "selector_prefix_acc": float(sel_prefix_acc.item()),
        "draft_logit_std": round(draft_logit_std, 4),
        "slot_unary_acc": slot_unary_acc,
        "slot_selector_acc": slot_selector_acc,
    }


# ---------------------------------------------------------------------------
# Dataset Formatting & Loading (Zero-Leakage)
# ---------------------------------------------------------------------------


def format_chat_example(prompt: str, response: str) -> tuple[str, str]:
    prefix = f"<|begin_of_text|><|start|>user<|message|>{prompt}<|eot|><|start|>assistant"
    full = f"{prefix} to=user<|message|>{response}<|eot|>"
    return prefix, full


def _encode(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False).ids


def load_pilot_datasets(
    tokenizer,
    max_seq_len: int = 1024,
    max_swe_train: int = 2500,
    n_swe_eval: int = 24,
    n_gsm_eval: int = 12,
    seed: int = 42,
) -> dict:
    from datasets import load_dataset

    rng = random.Random(seed)
    print("[data] Loading SWE-bench_Lite (dev+test) for held-out repos & eval...", flush=True)
    heldout_repos: set[str] = set()
    swe_eval: list[dict] = []
    for sp in ("dev", "test"):
        ds = load_dataset("princeton-nlp/SWE-bench_Lite", split=sp)
        for row in ds:
            heldout_repos.add(normalize_repo(row["repo"]))
            if sp == "test" and len(swe_eval) < n_swe_eval:
                stmt = (row.get("problem_statement") or "").strip()
                patch = (row.get("patch") or "").strip()
                if not stmt or not patch:
                    continue
                prompt = f"Solve the following repository issue by providing a unified git diff patch.\n\nIssue:\n{stmt[:3000]}"
                pref, full = format_chat_example(prompt, patch[:4000])
                p_ids = _encode(tokenizer, pref)
                f_ids = _encode(tokenizer, full)
                if len(f_ids) >= len(p_ids) + 48:
                    swe_eval.append({
                        "repo": row["repo"],
                        "prompt_ids": p_ids[: max_seq_len - 160],
                        "full_ids": f_ids[:max_seq_len],
                        "resp_start": min(len(p_ids), max_seq_len - 160),
                    })

    print(f"[data] Held-out repos: {len(heldout_repos)}; swe_eval={len(swe_eval)}", flush=True)

    print("[data] Loading openai/gsm8k (train+test)...", flush=True)
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    gsm_eval: list[dict] = []
    for row in gsm_test:
        if len(gsm_eval) >= n_gsm_eval:
            break
        q = (row.get("question") or "").strip()
        a = (row.get("answer") or "").strip()
        pref, full = format_chat_example(q, a)
        p_ids = _encode(tokenizer, pref)
        f_ids = _encode(tokenizer, full)
        if len(f_ids) >= len(p_ids) + 32:
            gsm_eval.append({
                "prompt_ids": p_ids[: max_seq_len - 160],
                "full_ids": f_ids[:max_seq_len],
                "resp_start": min(len(p_ids), max_seq_len - 160),
            })

    gsm_train_raw = load_dataset("openai/gsm8k", "main", split="train")
    gsm_train: list[dict] = []
    for row in gsm_train_raw:
        if len(gsm_train) >= 600:
            break
        q = (row.get("question") or "").strip()
        a = (row.get("answer") or "").strip()
        pref, full = format_chat_example(q, a)
        p_ids = _encode(tokenizer, pref)
        f_ids = _encode(tokenizer, full)
        if len(f_ids) >= len(p_ids) + 40:
            gsm_train.append({
                "full_ids": f_ids[:max_seq_len],
                "resp_start": len(p_ids),
                "source": "gsm8k",
            })

    print("[data] Streaming SWE-bench/SWE-smith (train) with strict repo filter...", flush=True)
    swe_stream = load_dataset("SWE-bench/SWE-smith", split="train", streaming=True)
    swe_stream = swe_stream.shuffle(seed=seed, buffer_size=2000)
    swe_train: list[dict] = []
    seen_repos: set[str] = set()
    skipped_leak = 0
    for row in swe_stream:
        if len(swe_train) >= max_swe_train:
            break
        raw_repo = row.get("repo") or ""
        nrepo = normalize_repo(raw_repo)
        if nrepo in heldout_repos:
            skipped_leak += 1
            continue
        stmt = (row.get("problem_statement") or "").strip()
        patch = (row.get("patch") or "").strip()
        if not stmt or not patch:
            continue
        prompt = f"Solve the following repository issue by providing a unified git diff patch.\n\nIssue:\n{stmt[:3000]}"
        pref, full = format_chat_example(prompt, patch[:4000])
        p_ids = _encode(tokenizer, pref)
        f_ids = _encode(tokenizer, full)
        if len(f_ids) < 128 or len(f_ids) < len(p_ids) + 48:
            continue
        if len(f_ids) > max_seq_len:
            f_ids = f_ids[:max_seq_len]
        if p_ids and len(p_ids) < len(f_ids) - 32:
            seen_repos.add(nrepo)
            swe_train.append({
                "repo": raw_repo,
                "full_ids": f_ids,
                "resp_start": len(p_ids),
                "source": "swe_smith",
            })

    check_no_leakage(seen_repos, heldout_repos)
    rng.shuffle(swe_train)
    rng.shuffle(gsm_train)
    print(
        f"[data] Ready: swe_train={len(swe_train)} ({len(seen_repos)} repos, skipped_leak={skipped_leak}), "
        f"gsm_train={len(gsm_train)}, swe_eval={len(swe_eval)}, gsm_eval={len(gsm_eval)}",
        flush=True,
    )
    return {
        "swe_train": swe_train,
        "gsm_train": gsm_train,
        "swe_eval": swe_eval,
        "gsm_eval": gsm_eval,
        "heldout_repos": sorted(heldout_repos),
        "train_repos": sorted(seen_repos),
        "skipped_leak": skipped_leak,
    }


def render_glimmer_chat(
    template_text: str,
    messages: list[dict],
    reasoning_effort: str = "low",
    add_generation_prompt: bool = False,
    cutoff_date: str = "2026-02-28",
) -> str:
    """Render Muse-Glimmer chat_template.jinja exactly (stripping HF generation tags)."""
    from jinja2 import Environment

    cleaned = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", template_text)

    def _raise(msg: str):
        raise ValueError(msg)

    env = Environment(trim_blocks=False, lstrip_blocks=False)
    env.globals["raise_exception"] = _raise
    tmpl = env.from_string(cleaned)
    return tmpl.render(
        messages=messages,
        bos_token="<|begin_of_text|>",
        current_date=None,
        cutoff_date=cutoff_date,
        reasoning_effort=reasoning_effort,
        add_generation_prompt=add_generation_prompt,
        tools=None,
    )


def load_onpolicy_datasets(
    jsonl_path: str | pathlib.Path,
    tokenizer,
    template_path: str | pathlib.Path,
    max_seq_len: int = 1280,
    min_resp_tokens: int = 0,
    seed: int = 42,
) -> dict:
    """Load Phase 6C/6D on-policy JSONL trajectories with exact chat_template.jinja formatting."""
    template_text = pathlib.Path(template_path).read_text(encoding="utf-8")
    swe_train: list[dict] = []
    gsm_train: list[dict] = []
    swe_eval: list[dict] = []
    gsm_eval: list[dict] = []
    train_repos: set[str] = set()
    heldout_repos: set[str] = set()

    with pathlib.Path(jsonl_path).open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            effort = rec.get("reasoning_effort") or "low"
            user_msg = {"role": "user", "content": rec["prompt"]}
            asst_msg: dict = {"role": "assistant", "content": rec.get("content") or ""}
            if rec.get("reasoning"):
                asst_msg["reasoning_content"] = rec["reasoning"]

            prompt_txt = render_glimmer_chat(
                template_text, [user_msg], reasoning_effort=effort, add_generation_prompt=True
            )
            full_txt = render_glimmer_chat(
                template_text, [user_msg, asst_msg], reasoning_effort=effort, add_generation_prompt=False
            )
            p_ids = _encode(tokenizer, prompt_txt)
            f_ids = _encode(tokenizer, full_txt)
            if len(f_ids) < len(p_ids) + 16:
                continue

            split = rec["split"]
            repo = rec.get("repo") or ""
            if split == "eval_swe":
                if repo:
                    heldout_repos.add(normalize_repo(repo))
                swe_eval.append({
                    "repo": repo,
                    "reasoning_effort": effort,
                    "prompt_ids": p_ids[: max_seq_len - 192],
                    "full_ids": f_ids[:max_seq_len],
                    "resp_start": min(len(p_ids), max_seq_len - 192),
                })
            elif split == "eval_gsm":
                gsm_eval.append({
                    "reasoning_effort": effort,
                    "prompt_ids": p_ids[: max_seq_len - 192],
                    "full_ids": f_ids[:max_seq_len],
                    "resp_start": min(len(p_ids), max_seq_len - 192),
                })
            elif split == "train":
                if len(f_ids) > max_seq_len:
                    f_ids = f_ids[:max_seq_len]
                if len(f_ids) - len(p_ids) < max(24, min_resp_tokens):
                    continue
                item = {
                    "repo": repo,
                    "reasoning_effort": effort,
                    "full_ids": f_ids,
                    "resp_start": len(p_ids),
                    "source": rec.get("source") or "swe_smith",
                }
                if item["source"] == "swe_smith":
                    if repo:
                        train_repos.add(normalize_repo(repo))
                    swe_train.append(item)
                else:
                    gsm_train.append(item)

    check_no_leakage(train_repos, heldout_repos)
    rng = random.Random(seed)
    rng.shuffle(swe_train)
    rng.shuffle(gsm_train)
    print(
        f"[data:onpolicy] min_resp_tokens={min_resp_tokens} | "
        f"swe_train={len(swe_train)} ({len(train_repos)} repos), "
        f"gsm_train={len(gsm_train)}, swe_eval={len(swe_eval)} ({len(heldout_repos)} repos), "
        f"gsm_eval={len(gsm_eval)}",
        flush=True,
    )
    return {
        "swe_train": swe_train,
        "gsm_train": gsm_train,
        "swe_eval": swe_eval,
        "gsm_eval": gsm_eval,
        "heldout_repos": sorted(heldout_repos),
        "train_repos": sorted(train_repos),
        "skipped_leak": 0,
    }


def sample_block_starts(
    seq_len: int,
    resp_start: int,
    m_blocks: int,
    block_size: int,
    rng: random.Random,
    resp_frac: float = 0.8,
    resp_only: bool = False,
) -> list[int]:
    """Sample up to M disjoint 16-token block starts.

    When resp_only=True, strictly sample within [resp_start, seq_len - block_size]
    with no fallback into prompt tokens.
    """
    max_start = seq_len - block_size
    if max_start < 16:
        return []
    min_any = min(32, max_start)
    if resp_only:
        candidates_resp = list(range(max(min_any, resp_start), max_start + 1, block_size))
        rng.shuffle(candidates_resp)
        chosen: list[int] = []
        used: set[int] = set()
        for s in candidates_resp:
            if len(chosen) >= m_blocks:
                break
            if all(abs(s - u) >= block_size for u in used):
                chosen.append(s)
                used.add(s)
        chosen.sort()
        return chosen

    candidates_resp = list(range(max(min_any, resp_start), max_start + 1, block_size))
    candidates_all = list(range(min_any, max_start + 1, block_size))
    rng.shuffle(candidates_resp)
    rng.shuffle(candidates_all)
    chosen = []
    used = set()
    n_resp_target = max(1, int(round(m_blocks * resp_frac)))
    for s in candidates_resp:
        if len(chosen) >= n_resp_target:
            break
        if all(abs(s - u) >= block_size for u in used):
            chosen.append(s)
            used.add(s)
    for s in candidates_all:
        if len(chosen) >= m_blocks:
            break
        if all(abs(s - u) >= block_size for u in used):
            chosen.append(s)
            used.add(s)
    chosen.sort()
    return chosen


def _select_stratified(examples: list[dict], max_examples: int) -> list[dict]:
    """Interleave examples round-robin across reasoning_effort values if multiple exist."""
    buckets: dict[str, list[dict]] = {}
    for ex in examples:
        eff = ex.get("reasoning_effort")
        if eff:
            buckets.setdefault(eff, []).append(ex)
    if len(buckets) <= 1:
        return examples[:max_examples]
    keys = sorted(buckets.keys())
    selected: list[dict] = []
    idx = 0
    while len(selected) < max_examples:
        added = False
        for k in keys:
            if idx < len(buckets[k]):
                selected.append(buckets[k][idx])
                added = True
                if len(selected) >= max_examples:
                    break
        if not added:
            break
        idx += 1
    return selected


# ---------------------------------------------------------------------------
# Teacher-Forced & Real Greedy Speculative Rollout Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_teacher_forced(
    model: TrainableDFlash2,
    target: MuseGlimmerTargetINT4,
    examples: list[dict],
    device: torch.device,
    m_blocks: int = 8,
    seed: int = 123,
    gamma: float = 0.92,
    loss_mode: str = "softcap_kl",
    train_selector: bool = True,
    resp_only: bool = False,
) -> dict:
    model.eval()
    rng = random.Random(seed)
    sums = {
        "loss": 0.0,
        "l_unary": 0.0,
        "l_pair": 0.0,
        "unary_top1_acc": 0.0,
        "unary_prefix_acc": 0.0,
        "selector_prefix_acc": 0.0,
        "draft_logit_std": 0.0,
    }
    blk = model.cfg.block_size
    n_prop = blk - 1
    slot_u_sums = [0.0] * n_prop
    slot_s_sums = [0.0] * n_prop
    n_ok = 0
    offs_pred = torch.arange(0, n_prop, device=device, dtype=torch.long)
    for ex in examples:
        seq_list = ex["full_ids"]
        starts = sample_block_starts(len(seq_list), ex["resp_start"], m_blocks, blk, rng, resp_only=resp_only)
        if not starts:
            continue
        seq = torch.tensor(seq_list, dtype=torch.long, device=device)
        tapped, h_last = target.forward_teacher(seq.unsqueeze(0))
        blk_starts = torch.tensor(starts, dtype=torch.long, device=device)
        draft_in = torch.full((len(starts), blk), model.cfg.mask_token_id, dtype=torch.long, device=device)
        draft_in[:, 0] = seq[blk_starts]
        noise_emb = target.embed_tokens(draft_in).to(torch.bfloat16)
        ctx_pos = torch.arange(seq.shape[0], device=device, dtype=torch.long)
        h_prop = model.forward_multiblock(noise_emb, tapped, ctx_pos, blk_starts)[:, 1:]
        pred_pos = blk_starts[:, None] + offs_pred[None, :]  # [M, 15]
        t_logits = target.softcap_logits(h_last[0, pred_pos])  # [M, 15, V]
        prev_toks = seq[pred_pos]
        _, met = compute_dflash2_distill_loss(
            model,
            target.lm_head_w,
            h_prop,
            t_logits,
            prev_toks,
            gamma=gamma,
            loss_mode=loss_mode,
            train_selector=train_selector,
        )
        for k in sums:
            sums[k] += met[k]
        for i in range(n_prop):
            slot_u_sums[i] += met["slot_unary_acc"][i]
            slot_s_sums[i] += met["slot_selector_acc"][i]
        n_ok += 1
    if n_ok == 0:
        return {k: 0.0 for k in sums} | {"slot_unary_acc": [0.0] * n_prop, "slot_selector_acc": [0.0] * n_prop, "n_examples": 0}
    return (
        {k: round(v / n_ok, 4) for k, v in sums.items()}
        | {
            "slot_unary_acc": [round(x / n_ok, 4) for x in slot_u_sums],
            "slot_selector_acc": [round(x / n_ok, 4) for x in slot_s_sums],
            "n_examples": n_ok,
        }
    )


@torch.no_grad()
def eval_greedy_rollouts(
    model: TrainableDFlash2,
    target: MuseGlimmerTargetINT4,
    examples: list[dict],
    device: torch.device,
    max_new_tokens: int = 96,
    max_examples: int = 12,
    use_selector: bool = True,
) -> dict:
    """Exact greedy speculative decoding rollout against the frozen INT4 target."""
    model.eval()
    blk = model.cfg.block_size
    n_prop = blk - 1
    total_tokens = 0
    total_steps = 0
    total_matches = 0
    n_ok = 0
    by_effort: dict[str, dict[str, int]] = {}
    chosen = _select_stratified(examples, max_examples)
    for ex in chosen:
        p_ids = ex["prompt_ids"]
        max_len = len(p_ids) + max_new_tokens + blk + 4
        kv = target.alloc_kv_cache(max_len, device)
        ctx_hidden = torch.empty((1, max_len, 5 * model.cfg.dim), dtype=torch.bfloat16, device=device)

        prompt_t = torch.tensor(p_ids, dtype=torch.long, device=device).unsqueeze(0)
        p_taps, p_last = target.forward_step_kv(prompt_t, 0, kv)
        ctx_len = len(p_ids)
        ctx_hidden[:, :ctx_len, :] = p_taps
        anchor = target.softcap_logits(p_last[:, -1:, :]).argmax(dim=-1).squeeze(0).squeeze(0)  # scalar

        gen_count = 0
        steps = 0
        matches = 0
        while gen_count < max_new_tokens:
            draft_tokens = torch.full((1, blk), model.cfg.mask_token_id, dtype=torch.long, device=device)
            draft_tokens[0, 0] = anchor
            noise_emb = target.embed_tokens(draft_tokens).to(torch.bfloat16)
            ctx_pos = torch.arange(ctx_len, device=device, dtype=torch.long)
            blk_starts = torch.tensor([ctx_len], dtype=torch.long, device=device)
            h_prop = model.forward_multiblock(noise_emb, ctx_hidden[:, :ctx_len, :], ctx_pos, blk_starts)[:, 1:]
            unary = F.linear(h_prop.to(target.lm_head_w.dtype), target.lm_head_w).float()
            if use_selector:
                u_vals, cand_ids = torch.topk(unary, k=model.cfg.selector_top_k, dim=-1)
                pair_scores = model.candidate_selector.score(cand_ids, u_vals, h_prop, anchor.unsqueeze(0))
                proposals = decode_selector_greedy(cand_ids, pair_scores)[0]  # [15]
            else:
                proposals = unary.argmax(dim=-1)[0]  # [15]

            rem = max_new_tokens - gen_count
            n_check = min(n_prop, rem - 1) if rem > 1 else 0
            verify_in = torch.cat([anchor.unsqueeze(0), proposals[:n_check]], dim=0).unsqueeze(0)  # [1, 1+n_check]
            v_taps, v_last = target.forward_step_kv(verify_in, ctx_len, kv)
            target_next = target.softcap_logits(v_last[0]).argmax(dim=-1)  # [1+n_check]

            n_match = 0
            for j in range(n_check):
                if proposals[j].item() == target_next[j].item():
                    n_match += 1
                else:
                    break
            accepted_this = n_match + 1
            new_ctx_len = ctx_len + accepted_this
            ctx_hidden[:, ctx_len:new_ctx_len, :] = v_taps[:, :accepted_this, :]
            ctx_len = new_ctx_len
            anchor = target_next[n_match]
            gen_count += accepted_this
            matches += n_match
            steps += 1
            if anchor.item() in EOS_TOKEN_IDS:
                break

        total_tokens += gen_count
        total_steps += steps
        total_matches += matches
        n_ok += 1
        eff = ex.get("reasoning_effort")
        if eff:
            b = by_effort.setdefault(eff, {"n": 0, "tokens": 0, "steps": 0})
            b["n"] += 1
            b["tokens"] += gen_count
            b["steps"] += steps

    mean_acc = total_tokens / max(total_steps, 1)
    mean_match = total_matches / max(total_steps, 1)
    res: dict = {
        "n_examples": n_ok,
        "use_selector": use_selector,
        "total_tokens": total_tokens,
        "total_steps": total_steps,
        "mean_accepted_per_step": round(mean_acc, 4),
        "mean_prefix_match": round(mean_match, 4),
    }
    if by_effort:
        res["by_effort"] = {
            k: {"n": v["n"], "mean_accepted_per_step": round(v["tokens"] / max(v["steps"], 1), 4)}
            for k, v in sorted(by_effort.items())
        }
    return res


def run_full_eval(
    model: TrainableDFlash2,
    target: MuseGlimmerTargetINT4,
    data: dict,
    device: torch.device,
    tag: str,
    rollout_max_new_tokens: int = 96,
    gamma: float = 0.92,
    loss_mode: str = "softcap_kl",
    train_selector: bool = True,
    resp_only: bool = False,
) -> dict:
    t0 = time.time()
    swe_eval = eval_teacher_forced(
        model, target, data["swe_eval"], device, m_blocks=8,
        gamma=gamma, loss_mode=loss_mode, train_selector=train_selector, resp_only=resp_only,
    )
    gsm_eval = eval_teacher_forced(
        model, target, data["gsm_eval"], device, m_blocks=8,
        gamma=gamma, loss_mode=loss_mode, train_selector=train_selector, resp_only=resp_only,
    )
    swe_roll = eval_greedy_rollouts(model, target, data["swe_eval"], device, max_new_tokens=rollout_max_new_tokens, max_examples=12, use_selector=True)
    swe_roll_unary = eval_greedy_rollouts(model, target, data["swe_eval"], device, max_new_tokens=rollout_max_new_tokens, max_examples=6, use_selector=False)
    gsm_roll = eval_greedy_rollouts(model, target, data["gsm_eval"], device, max_new_tokens=rollout_max_new_tokens, max_examples=8, use_selector=True)
    elapsed = round(time.time() - t0, 1)
    res = {
        "tag": tag,
        "elapsed_s": elapsed,
        "swe_eval": swe_eval,
        "gsm_eval": gsm_eval,
        "swe_rollout": swe_roll,
        "swe_rollout_unary": swe_roll_unary,
        "gsm_rollout": gsm_roll,
    }
    print(
        f"[eval:{tag}] ({elapsed}s) "
        f"SWE tf(top1={swe_eval['unary_top1_acc']:.3f}, u_pref={swe_eval['unary_prefix_acc']:.3f}, s_pref={swe_eval['selector_prefix_acc']:.3f}, lstd={swe_eval['draft_logit_std']:.2f}) "
        f"roll(sel={swe_roll['mean_accepted_per_step']:.3f}, un={swe_roll_unary['mean_accepted_per_step']:.3f}) | "
        f"GSM tf(top1={gsm_eval['unary_top1_acc']:.3f}, s_pref={gsm_eval['selector_prefix_acc']:.3f}) "
        f"roll(sel={gsm_roll['mean_accepted_per_step']:.3f})",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Full Pilot Orchestrator & Offline Dry-Run
# ---------------------------------------------------------------------------


def run_pilot(args: argparse.Namespace) -> dict:
    from tokenizers import Tokenizer

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    t_start = time.time()
    print(f"[pilot] device={device} target={args.target_dir} assistant={args.assistant_dir}", flush=True)
    print('[bench] {"step": 5, "stage": "load_models"}', flush=True)

    tokenizer = Tokenizer.from_file(str(pathlib.Path(args.target_dir) / "tokenizer.json"))
    cfg = DraftCfg.from_hf_config(json.loads((pathlib.Path(args.assistant_dir) / "config.json").read_text()))

    target = MuseGlimmerTargetINT4.from_hf_dir(args.target_dir, device)
    vram_target = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(f"[pilot] Target loaded: {vram_target:.2f} GB VRAM", flush=True)

    model = TrainableDFlash2(cfg).to(dtype=torch.bfloat16)
    n_loaded = load_assistant_weights(model, pathlib.Path(args.assistant_dir) / "model.safetensors")
    train_conv = not args.freeze_conv
    train_selector = not args.freeze_selector
    eff_lambda_pair = 0.0 if args.freeze_selector else args.lambda_pair
    wrapped = apply_lora(
        model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=0.0,
        train_conv=train_conv,
        train_selector=train_selector,
    )
    model = model.to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    vram_both = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(
        f"[pilot] Draft loaded ({n_loaded} tensors, wrapped={wrapped} linears, "
        f"train_conv={train_conv}, train_selector={train_selector}, "
        f"loss_mode={args.loss_mode}, trainable={n_train/1e6:.2f}M, total_vram={vram_both:.2f} GB)",
        flush=True,
    )

    print('[bench] {"step": 10, "stage": "load_data"}', flush=True)
    onpolicy_mode = bool(args.onpolicy_jsonl)
    if onpolicy_mode:
        tmpl_path = pathlib.Path(args.target_dir) / "chat_template.jinja"
        data = load_onpolicy_datasets(
            args.onpolicy_jsonl,
            tokenizer,
            tmpl_path,
            max_seq_len=args.seq_len,
            min_resp_tokens=args.min_resp_tokens,
            seed=args.seed,
        )
        resp_frac = 0.9
    else:
        data = load_pilot_datasets(
            tokenizer,
            max_seq_len=args.seq_len,
            max_swe_train=args.max_swe_train,
            n_swe_eval=args.n_swe_eval,
            n_gsm_eval=args.n_gsm_eval,
            seed=args.seed,
        )
        resp_frac = 0.8

    print('[bench] {"step": 15, "stage": "step0_eval"}', flush=True)
    step0 = run_full_eval(
        model, target, data, device, tag="step0",
        rollout_max_new_tokens=args.rollout_max_new_tokens,
        gamma=args.gamma,
        loss_mode=args.loss_mode,
        train_selector=train_selector,
        resp_only=args.resp_only,
    )
    run_mode = (
        f"onpolicy_6d_{args.loss_mode}"
        if onpolicy_mode and (args.loss_mode != "softcap_kl" or args.freeze_selector or args.resp_only)
        else ("onpolicy_6c" if onpolicy_mode else "pilot")
    )
    summary: dict = {
        "mode": run_mode,
        "config": {
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lr_lora": args.lr_lora,
            "lr_conv_sel": args.lr_conv_sel,
            "loss_mode": args.loss_mode,
            "freeze_selector": args.freeze_selector,
            "freeze_conv": args.freeze_conv,
            "resp_only": args.resp_only,
            "min_resp_tokens": args.min_resp_tokens,
            "seq_len": args.seq_len,
            "m_blocks": args.m_blocks,
            "grad_accum": args.grad_accum,
            "max_steps": args.max_steps,
            "max_train_minutes": args.max_train_minutes,
            "eval_every": args.eval_every,
            "gamma": args.gamma,
            "lambda_pair": eff_lambda_pair,
            "top_k_kl": args.top_k_kl,
            "rollout_max_new_tokens": args.rollout_max_new_tokens,
            "resp_frac": resp_frac,
            "onpolicy_jsonl": args.onpolicy_jsonl or "",
            "trainable_params": n_train,
            "wrapped_linears": wrapped,
            "loaded_tensors": n_loaded,
        },
        "data_stats": {
            "swe_train": len(data["swe_train"]),
            "gsm_train": len(data["gsm_train"]),
            "swe_eval": len(data["swe_eval"]),
            "gsm_eval": len(data["gsm_eval"]),
            "n_heldout_repos": len(data["heldout_repos"]),
            "n_train_repos": len(data["train_repos"]),
            "skipped_leak": data["skipped_leak"],
        },
        "step0": step0,
        "eval_history": [step0],
    }

    if step0["swe_eval"]["unary_top1_acc"] < 0.18 or step0["swe_rollout"]["mean_accepted_per_step"] < 2.0:
        summary["step0_gate_failed"] = True
        (out_dir / "step0_failed.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"[pilot] STEP-0 FAIL-FAST GATE TRIGGERED: top1={step0['swe_eval']['unary_top1_acc']} "
            f"alpha={step0['swe_rollout']['mean_accepted_per_step']}",
            flush=True,
        )
        sys.exit(2)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and ("lora_a" in n or "lora_b" in n)]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not ("lora_a" in n or "lora_b" in n)]
    param_groups = [{"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01}]
    if other_params:
        param_groups.append({"params": other_params, "lr": args.lr_conv_sel, "weight_decay": 0.01})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    warmup_steps = max(5, int(0.05 * args.max_steps))

    def get_lr_mult(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / max(1.0, float(args.max_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    best_score = step0["swe_eval"]["selector_prefix_acc"]
    best_step = 0
    best_snap = snapshot_trainable_cpu(model)

    swe_pool = data["swe_train"]
    gsm_pool = data["gsm_train"]
    swe_idx = 0
    gsm_idx = 0
    blk = model.cfg.block_size
    offs_pred = torch.arange(0, blk - 1, device=device, dtype=torch.long)

    t_train_start = time.time()
    max_train_s = args.max_train_minutes * 60.0
    train_log: list[dict] = []
    steps_done = 0

    for step in range(1, args.max_steps + 1):
        if time.time() - t_train_start >= max_train_s:
            print(f"[pilot] Reached max_train_minutes={args.max_train_minutes} at step {step-1}", flush=True)
            break
        model.train()
        lr_mult = get_lr_mult(step - 1)
        opt.param_groups[0]["lr"] = args.lr_lora * lr_mult
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = args.lr_conv_sel * lr_mult
        opt.zero_grad(set_to_none=True)

        step_met = {
            "loss": 0.0,
            "l_unary": 0.0,
            "l_pair": 0.0,
            "unary_top1_acc": 0.0,
            "selector_prefix_acc": 0.0,
            "draft_logit_std": 0.0,
        }
        micro_ok = 0
        for _ in range(args.grad_accum):
            if gsm_pool and rng.random() < 0.15:
                ex = gsm_pool[gsm_idx % len(gsm_pool)]
                gsm_idx += 1
            else:
                ex = swe_pool[swe_idx % len(swe_pool)]
                swe_idx += 1
            seq_list = ex["full_ids"]
            starts = sample_block_starts(
                len(seq_list), ex["resp_start"], args.m_blocks, blk, rng,
                resp_frac=resp_frac, resp_only=args.resp_only,
            )
            if not starts:
                continue
            seq = torch.tensor(seq_list, dtype=torch.long, device=device)
            with torch.no_grad():
                tapped, h_last = target.forward_teacher(seq.unsqueeze(0))
                blk_starts = torch.tensor(starts, dtype=torch.long, device=device)
                draft_in = torch.full((len(starts), blk), model.cfg.mask_token_id, dtype=torch.long, device=device)
                draft_in[:, 0] = seq[blk_starts]
                noise_emb = target.embed_tokens(draft_in).to(torch.bfloat16)
                ctx_pos = torch.arange(seq.shape[0], device=device, dtype=torch.long)
                pred_pos = blk_starts[:, None] + offs_pred[None, :]
                t_logits = target.softcap_logits(h_last[0, pred_pos])
                prev_toks = seq[pred_pos]

            h_prop = model.forward_multiblock(noise_emb, tapped, ctx_pos, blk_starts)[:, 1:]
            loss, met = compute_dflash2_distill_loss(
                model,
                target.lm_head_w,
                h_prop,
                t_logits,
                prev_toks,
                gamma=args.gamma,
                lambda_pair=eff_lambda_pair,
                top_k_kl=args.top_k_kl,
                loss_mode=args.loss_mode,
                train_selector=train_selector,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {met}")
            (loss / args.grad_accum).backward()
            for k in step_met:
                step_met[k] += met[k]
            micro_ok += 1

        if micro_ok == 0:
            continue
        grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params + other_params, 1.0).item())
        opt.step()
        steps_done = step
        avg_met = {k: round(v / micro_ok, 4) for k, v in step_met.items()}
        avg_met["step"] = step
        avg_met["grad_norm"] = round(grad_norm, 3)
        avg_met["lr_lora"] = round(opt.param_groups[0]["lr"], 7)
        train_log.append(avg_met)

        if step == 1 or step % 25 == 0:
            pct = 15 + int(65 * step / max(args.max_steps, 1))
            el_m = (time.time() - t_train_start) / 60.0
            print(
                f"[bench] {json.dumps({'step': pct, 'stage': 'train', 'opt_step': step, 'loss': avg_met['loss'], 'top1': avg_met['unary_top1_acc'], 's_pref': avg_met['selector_prefix_acc'], 'el_min': round(el_m, 2)})}",
                flush=True,
            )

        if step % args.eval_every == 0:
            t_ev = time.time()
            swe_ev = eval_teacher_forced(
                model, target, data["swe_eval"], device, m_blocks=8,
                gamma=args.gamma, loss_mode=args.loss_mode, train_selector=train_selector, resp_only=args.resp_only,
            )
            gsm_ev = eval_teacher_forced(
                model, target, data["gsm_eval"], device, m_blocks=8,
                gamma=args.gamma, loss_mode=args.loss_mode, train_selector=train_selector, resp_only=args.resp_only,
            )
            ev = {
                "tag": f"step{step}",
                "elapsed_s": round(time.time() - t_ev, 1),
                "swe_eval": swe_ev,
                "gsm_eval": gsm_ev,
            }
            print(
                f"[eval:step{step}] ({ev['elapsed_s']}s) "
                f"SWE tf(top1={swe_ev['unary_top1_acc']:.3f}, u_pref={swe_ev['unary_prefix_acc']:.3f}, s_pref={swe_ev['selector_prefix_acc']:.3f}, lstd={swe_ev['draft_logit_std']:.2f}) | "
                f"GSM tf(top1={gsm_ev['unary_top1_acc']:.3f}, s_pref={gsm_ev['selector_prefix_acc']:.3f})",
                flush=True,
            )
            summary["eval_history"].append(ev)
            score = ev["swe_eval"]["selector_prefix_acc"]
            gsm_ok = ev["gsm_eval"]["selector_prefix_acc"] >= 0.97 * step0["gsm_eval"]["selector_prefix_acc"]
            if score > best_score and (not onpolicy_mode or gsm_ok):
                best_score = score
                best_step = step
                best_snap = snapshot_trainable_cpu(model)
                print(f"[pilot] New best checkpoint at step {step}: swe selector_prefix_acc={score:.4f} (gsm_ok={gsm_ok})", flush=True)
            elif score > best_score and onpolicy_mode and not gsm_ok:
                print(f"[pilot] Skipped step {step} (swe={score:.4f}, gsm={ev['gsm_eval']['selector_prefix_acc']:.4f} < 0.97*step0)", flush=True)

    # Restore best BF16 snapshot for final BF16 eval & compact save
    restore_trainable_cpu(model, best_snap)
    print('[bench] {"step": 82, "stage": "final_bf16_eval"}', flush=True)
    best_bf16 = run_full_eval(
        model, target, data, device, tag=f"best_bf16_step{best_step}",
        rollout_max_new_tokens=args.rollout_max_new_tokens,
        gamma=args.gamma,
        loss_mode=args.loss_mode,
        train_selector=train_selector,
        resp_only=args.resp_only,
    )
    adapter_path = out_dir / "best_adapter_bf16.pt"
    save_trainable_adapter(model, adapter_path, meta={"best_step": best_step, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "mode": summary["mode"]})
    print(f"[pilot] Saved compact trainable adapter: {adapter_path} ({adapter_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # In-place fq4_w4a16 PTQ delta evaluation
    print('[bench] {"step": 90, "stage": "fq4_ptq_eval"}', flush=True)
    n_q = apply_fq4_ptq_inplace(model, group_size=256)
    best_fq4 = run_full_eval(
        model, target, data, device, tag=f"best_fq4_ptq_step{best_step}",
        rollout_max_new_tokens=args.rollout_max_new_tokens,
        gamma=args.gamma,
        loss_mode=args.loss_mode,
        train_selector=train_selector,
        resp_only=args.resp_only,
    )

    d_bf16_swe_alpha = round(best_bf16["swe_rollout"]["mean_accepted_per_step"] - step0["swe_rollout"]["mean_accepted_per_step"], 4)
    d_fq4_swe_alpha = round(best_fq4["swe_rollout"]["mean_accepted_per_step"] - step0["swe_rollout"]["mean_accepted_per_step"], 4)
    d_bf16_swe_unary_alpha = round(best_bf16["swe_rollout_unary"]["mean_accepted_per_step"] - step0["swe_rollout_unary"]["mean_accepted_per_step"], 4)
    d_fq4_swe_unary_alpha = round(best_fq4["swe_rollout_unary"]["mean_accepted_per_step"] - step0["swe_rollout_unary"]["mean_accepted_per_step"], 4)
    d_ptq_loss_swe = round(best_fq4["swe_rollout"]["mean_accepted_per_step"] - best_bf16["swe_rollout"]["mean_accepted_per_step"], 4)
    gsm_bf16_rel = (
        (best_bf16["gsm_rollout"]["mean_accepted_per_step"] - step0["gsm_rollout"]["mean_accepted_per_step"])
        / max(step0["gsm_rollout"]["mean_accepted_per_step"], 1e-6)
    )
    gsm_fq4_rel = (
        (best_fq4["gsm_rollout"]["mean_accepted_per_step"] - step0["gsm_rollout"]["mean_accepted_per_step"])
        / max(step0["gsm_rollout"]["mean_accepted_per_step"], 1e-6)
    )

    summary.update({
        "steps_done": steps_done,
        "best_step": best_step,
        "fq4_ptq_layers": n_q,
        "adapter_path": str(adapter_path),
        "adapter_bytes": adapter_path.stat().st_size,
        "train_log_tail": train_log[-20:],
        "best_bf16": best_bf16,
        "best_fq4_ptq": best_fq4,
        "deltas": {
            "bf16_swe_rollout_alpha": d_bf16_swe_alpha,
            "fq4_swe_rollout_alpha": d_fq4_swe_alpha,
            "bf16_swe_unary_rollout_alpha": d_bf16_swe_unary_alpha,
            "fq4_swe_unary_rollout_alpha": d_fq4_swe_unary_alpha,
            "ptq_vs_bf16_swe_alpha": d_ptq_loss_swe,
            "bf16_swe_selector_prefix": round(best_bf16["swe_eval"]["selector_prefix_acc"] - step0["swe_eval"]["selector_prefix_acc"], 4),
            "fq4_swe_selector_prefix": round(best_fq4["swe_eval"]["selector_prefix_acc"] - step0["swe_eval"]["selector_prefix_acc"], 4),
            "bf16_gsm_rollout_rel": round(gsm_bf16_rel, 4),
            "fq4_gsm_rollout_rel": round(gsm_fq4_rel, 4),
        },
        "gate_passed": bool(d_bf16_swe_alpha >= (0.35 if onpolicy_mode else 0.5) and gsm_bf16_rel >= -0.03),
        "gate_passed_fq4": bool(d_fq4_swe_alpha >= (0.35 if onpolicy_mode else 0.5) and gsm_fq4_rel >= -0.03),
        "total_elapsed_s": round(time.time() - t_start, 1),
    })
    (out_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[pilot] DONE in {summary['total_elapsed_s']}s | gate_passed={summary['gate_passed']} | deltas={summary['deltas']}", flush=True)
    return summary


def merge_and_save(model: TrainableDFlash2, out_dir: pathlib.Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_sd = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    adapter_path = out_dir / "lora_adapter.pt"
    torch.save(adapter_sd, adapter_path)

    merged_sd: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            merged_sd[f"{name}.weight"] = mod.merged_weight().cpu()
    for name, p in model.named_parameters():
        if ".base." in name or name.endswith(".lora_a") or name.endswith(".lora_b"):
            continue
        merged_sd[name] = p.detach().cpu()

    merged_path = out_dir / "merged_draft_bf16.pt"
    torch.save(merged_sd, merged_path)
    return {"adapter": str(adapter_path), "merged": str(merged_path)}


def run_dry_run(out_dir: pathlib.Path) -> dict:
    torch.manual_seed(0)
    cfg = DraftCfg(
        dim=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16, ffn_dim=128,
        vocab_size=256, block_size=16, n_target_layers=5, sliding_window=64,
        conv_kernel_size=2, conv_group_size=16, selector_rank=16, selector_top_k=8,
        mask_token_id=255,
    )
    model = TrainableDFlash2(cfg)
    wrapped = apply_lora(model, r=4, alpha=8.0)
    assert wrapped == 1 + cfg.n_layers * 7, f"expected {1 + cfg.n_layers * 7} wrapped linears, got {wrapped}"
    embed = nn.Embedding(cfg.vocab_size, cfg.dim)
    lm_head_w = torch.randn(cfg.vocab_size, cfg.dim) * 0.02

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    target_hidden = torch.randn(1, 24, cfg.n_target_layers * cfg.dim)
    seq = torch.randint(0, 250, (1, cfg.block_size))
    draft_in = seq.clone()
    draft_in[:, 1:] = cfg.mask_token_id
    ctx_pos = torch.arange(0, 24)
    blk_pos = torch.arange(24, 24 + cfg.block_size)

    metrics = []
    for _ in range(3):
        opt.zero_grad()
        h = model(embed(draft_in), target_hidden, ctx_pos, blk_pos)[:, 1:]
        loss, m = compute_dflash2_loss(model, lm_head_w, h, seq[:, 1:], seq[:, :-1])
        loss.backward()
        opt.step()
        metrics.append(m)

    saved = merge_and_save(model, out_dir)
    summary = {"mode": "dry_run", "wrapped_linears": wrapped, "steps": metrics, "saved": saved}
    (out_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", default="/tmp/dflash_pilot")
    ap.add_argument("--target-dir", default="/opt/models/Muse-Glimmer-1.5-30B-INT4")
    ap.add_argument("--assistant-dir", default="/opt/models/Muse-Glimmer-1.5-30B-assistant")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lr-conv-sel", type=float, default=2e-5)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--m-blocks", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--max-train-minutes", type=float, default=35.0)
    ap.add_argument("--eval-every", type=int, default=125)
    ap.add_argument("--gamma", type=float, default=0.92)
    ap.add_argument("--lambda-pair", type=float, default=0.5)
    ap.add_argument("--top-k-kl", type=int, default=64)
    ap.add_argument("--max-swe-train", type=int, default=2500)
    ap.add_argument("--n-swe-eval", type=int, default=24)
    ap.add_argument("--n-gsm-eval", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--onpolicy-jsonl", default="")
    ap.add_argument("--rollout-max-new-tokens", type=int, default=96)
    ap.add_argument("--loss-mode", choices=["softcap_kl", "hard_ce", "scaled_kl"], default="softcap_kl")
    ap.add_argument("--freeze-selector", action="store_true")
    ap.add_argument("--freeze-conv", action="store_true")
    ap.add_argument("--resp-only", action="store_true")
    ap.add_argument("--min-resp-tokens", type=int, default=0)
    args = ap.parse_args()
    if args.dry_run:
        res = run_dry_run(pathlib.Path(args.out_dir))
        print(json.dumps(res, indent=2))
        return 0
    run_pilot(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
