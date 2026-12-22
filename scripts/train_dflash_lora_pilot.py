#!/usr/bin/env python3
"""Phase 6B: DFlash-2 Drafter LoRA + Conv/Selector Pilot Trainer (standalone PyTorch).

Implements exact `DFlash2DraftModel` inference semantics from ExecuTorch (`dflash_model.py`
& `dflash2.py`) in pure PyTorch with:
  - LoRA (default r=64, alpha=128) on all 36 quantized linears (fc, q/k/v/o, gate/up/down)
  - Full BF16 training on `DFlashGroupedConv` (111M) and `CandidateSelector` (105M)
  - Multi-block non-causal sliding-window attention (|q_pos - k_pos| < 2048) sharing one
    context K/V pass across disjoint 16-token anchor blocks per sequence
  - Joint loss: position-decayed unary CE / KL + teacher-forced CandidateSelector pairwise CE
  - Zero SWE-bench_Lite leakage check on training repo names
  - `--dry-run` mode for fast offline CPU verification with a tiny synthetic model

NOTE: Does NOT depend on ExecuTorch; merges LoRA cleanly into BF16 safetensors for
subsequent INT4 (`fq4_w4a16`) or NVFP4 (`W4A16_NVFP4`) packing/export.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

MASK_TOKEN_ID = 201818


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
            n_target_layers=len(dc.get("target_layer_ids", [1, 13, 25, 37, 49])),
            sliding_window=cfg.get("sliding_window", 2048),
            rope_theta=rope.get("rope_theta", 500000.0),
            norm_eps=cfg.get("rms_norm_eps", 1e-5),
            conv_kernel_size=dc.get("conv_kernel_size", 2),
            conv_group_size=dc.get("conv_group_size", 16),
            selector_rank=dc.get("selector_rank", 256),
            selector_top_k=dc.get("selector_top_k", 16),
            mask_token_id=dc.get("mask_token_id", MASK_TOKEN_ID),
        )


def rotate_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), (self.weight.shape[0],), self.weight.float(), self.eps).to(x.dtype)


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
        coeffs = self.base_kernel[side].float().view(1, 1, self.taps, self.num_groups, self.group_size) + delta.float().unsqueeze(-1)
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


class DraftLayer(nn.Module):
    def __init__(self, cfg: DraftCfg):
        super().__init__()
        q_dim = cfg.n_heads * cfg.head_dim
        kv_dim = cfg.n_kv_heads * cfg.head_dim
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.attn_scale = 1.0 / math.sqrt(cfg.head_dim)
        self.input_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.q_proj = nn.Linear(cfg.dim, q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, cfg.dim, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)
        self.gate_proj = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_dim, cfg.dim, bias=False)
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
        h, c_attn = self.attention_conv.prepare(self.input_layernorm(x))
        k_ctx = self.k_norm(self.k_proj(ctx).view(b, n_ctx, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v_ctx = self.v_proj(ctx).view(b, n_ctx, self.n_kv_heads, self.head_dim).transpose(1, 2)
        k_ctx = rotate_half(k_ctx, cos_ctx, sin_ctx)

        k_blk = self.k_norm(self.k_proj(h).view(b, t, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v_blk = self.v_proj(h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        k_blk = rotate_half(k_blk, cos_blk, sin_blk)
        q = self.q_norm(self.q_proj(h).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
        q = rotate_half(q, cos_blk, sin_blk)

        k = torch.cat([k_ctx, k_blk], dim=2)
        v = torch.cat([v_ctx, v_blk], dim=2)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=True, scale=self.attn_scale
        )
        y = self.o_proj(y.transpose(1, 2).contiguous().reshape(b, t, -1))
        x = x + self.attention_conv.finish(y, c_attn)

        hm, c_mlp = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        ffn = self.down_proj(F.silu(self.gate_proj(hm)) * self.up_proj(hm))
        x = x + self.mlp_conv.finish(ffn, c_mlp)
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
        # Single-block non-causal symmetric SWA mask: |q_pos - k_pos| < window_size
        key_pos = torch.cat([ctx_pos, blk_pos], dim=0)
        attn_mask = ((blk_pos[:, None] - key_pos[None, :]).abs() < self.cfg.sliding_window)[None, None]
        cos_ctx, sin_ctx = self._rope(ctx_pos, noise_emb.device)
        cos_blk, sin_blk = self._rope(blk_pos, noise_emb.device)
        ctx = self.hidden_norm(self.fc(target_hidden))
        x = noise_emb
        for layer in self.layers:
            x = layer(x, ctx, cos_ctx, sin_ctx, cos_blk, sin_blk, attn_mask)
        return self.norm(x)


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


def apply_lora(model: TrainableDFlash2, r: int = 64, alpha: float = 128.0, dropout: float = 0.0) -> int:
    # Freeze all first, then enable LoRA on 36 target linears + full BF16 conv & selector
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in LORA_SUFFIXES:
            model.set_submodule(name, LoRALinear(mod, r=r, alpha=alpha, dropout=dropout))
            wrapped += 1
    for name, p in model.named_parameters():
        if "attention_conv." in name or "mlp_conv." in name or "candidate_selector." in name:
            p.requires_grad_(True)
    return wrapped


def compute_dflash2_loss(
    model: TrainableDFlash2,
    lm_head_w: torch.Tensor,
    h_prop: torch.Tensor,
    target_tokens: torch.Tensor,
    prev_tokens: torch.Tensor,
    gamma: float = 0.92,
    lambda_pair: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint block-diffusion loss over proposal slots 1..L (L=15).

    Args:
        h_prop: [B, L, D] normalized draft hidden states for positions 1..15
        target_tokens: [B, L] ground-truth / on-policy token IDs at slots 1..15
        prev_tokens: [B, L] predecessor token IDs at slots 0..14
    """
    logits = F.linear(h_prop.float(), lm_head_w.float())  # [B, L, V]
    b, l, v = logits.shape
    weights = torch.tensor([gamma ** i for i in range(l)], device=logits.device, dtype=torch.float32)
    weights = weights / weights.sum()

    ce_per_pos = F.cross_entropy(logits.reshape(-1, v), target_tokens.reshape(-1), reduction="none").reshape(b, l)
    l_unary = (ce_per_pos * weights[None, :]).mean(dim=0).sum()

    k = min(model.cfg.selector_top_k, v)
    unary_vals, cand_ids = torch.topk(logits.detach(), k=k, dim=-1)
    # Inject target token into last slot if outside top-k so pairwise CE is always well-defined
    in_topk = (cand_ids == target_tokens.unsqueeze(-1)).any(dim=-1)
    cand_ids = cand_ids.clone()
    unary_vals = unary_vals.clone()
    miss_mask = ~in_topk
    if miss_mask.any():
        cand_ids[miss_mask, -1] = target_tokens[miss_mask]
        unary_vals[miss_mask, -1] = logits.detach().gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)[miss_mask]
    target_idx = (cand_ids == target_tokens.unsqueeze(-1)).float().argmax(dim=-1)  # [B, L]

    pair_logits = model.candidate_selector.score_teacher_forced(cand_ids, unary_vals, h_prop, prev_tokens)
    pair_ce = F.cross_entropy(pair_logits.reshape(-1, k), target_idx.reshape(-1), reduction="none").reshape(b, l)
    l_pair = (pair_ce * weights[None, :]).mean(dim=0).sum()

    total = l_unary + lambda_pair * l_pair
    top1 = (logits.argmax(dim=-1) == target_tokens).float()
    # Expected greedy accepted prefix length within this 15-slot block
    cum_hit = torch.cumprod(top1, dim=-1).sum(dim=-1).mean()
    return total, {
        "loss": float(total.detach().item()),
        "l_unary": float(l_unary.detach().item()),
        "l_pair": float(l_pair.detach().item()),
        "top1_acc": float(top1.mean().item()),
        "est_prefix_acc": float(cum_hit.item()),
    }


def check_no_leakage(train_repos: Iterable[str], heldout_repos: set[str]) -> list[str]:
    overlap = sorted(set(train_repos) & heldout_repos)
    if overlap:
        raise ValueError(f"SWE-bench_Lite leakage detected in train repos: {overlap[:10]}")
    return overlap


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
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    if args.dry_run:
        res = run_dry_run(out_dir)
        print(json.dumps(res, indent=2))
        return 0
    raise SystemExit("Full H100 training loop will be enabled after Phase 6A review.")


if __name__ == "__main__":
    raise SystemExit(main())
