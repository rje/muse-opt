"""Exact PyTorch implementation of Meta's 5-layer DFlash-2 draft model for Muse Glimmer 1.5.

Matches native/glimmer-engine/src/dflash_sm120.cu and engine.cpp line-for-line:
- Hidden dim 6656, FFN dim 19968, 5 layers, 32 Q heads / 8 KV heads, head_dim 128.
- Standard RMSNorm (eps=1e-5, no w+1 shift).
- NEOX half-split RoPE (theta=500000.0).
- DFlashGroupedConv: 2 taps, 416 groups of size 16, causal left-zero-padded within each block.
- CandidateSelector: rank=256, top_k=16 pairwise transition codebooks added to unary logits.
- Supports LoRA r=64 on all 36 linears + full BF16 Conv/Norms/CandidateSelector + NVFP4 STE.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from nvfp4_utils import dequant_conv_i8, dequant_nvfp4, nvfp4_fake_quant

D = 6656
F_DIM = 19968
NUM_LAYERS = 5
H_Q = 32
H_KV = 8
HD = 128
Q_DIM = H_Q * HD   # 4096
KV_DIM = H_KV * HD # 1024
WINDOW = 2048
NORM_EPS = 1e-5
ROPE_THETA = 500000.0
MASK_ID = 201818
CONV_TAPS = 2
CONV_GROUP_SIZE = 16
CONV_GROUPS = D // CONV_GROUP_SIZE  # 416
CONV_PROJ_OUT = 2 * CONV_TAPS * CONV_GROUPS  # 1664
SEL_RANK = 256
SEL_TOPK = 16
VOCAB_SIZE = 202048
BLOCK_SIZE = 16


def compute_inv_freq(head_dim: int = HD, theta: float = ROPE_THETA, device=None) -> torch.Tensor:
    idx = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    return 1.0 / (theta ** (idx / float(head_dim)))


def apply_rope_neox(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply NEOX half-split RoPE matching dflash_sm120.cu:dflash_blk_qk_norm_rope_kernel.

    Args:
        x: [..., T, H, HD]
        positions: [..., T] integer positions
        inv_freq: [HD // 2] float32
    """
    orig_dtype = x.dtype
    xf = x.float()
    # [..., T, HD//2]
    freqs = positions.float().unsqueeze(-1) * inv_freq.float()
    cos = torch.cos(freqs).unsqueeze(-2)  # [..., T, 1, HD//2]
    sin = torch.sin(freqs).unsqueeze(-2)
    x1 = xf[..., : HD // 2]
    x2 = xf[..., HD // 2 :]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.cat([o1, o2], dim=-1).to(orig_dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = NORM_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.float()).to(x.dtype)


class LoRALinear(nn.Module):
    def __init__(self, out_features: int, in_features: int, rank: int = 0, alpha: float = 0.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.bfloat16))
        self.rank = rank
        self.scaling = (alpha / rank) if rank > 0 else 0.0
        self.use_ste = False
        if rank > 0:
            self.lora_A = nn.Parameter(torch.empty(rank, in_features, dtype=torch.bfloat16))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.bfloat16))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.lora_A = None
            self.lora_B = None

    def effective_weight(self) -> torch.Tensor:
        w = self.weight
        if self.rank > 0 and self.lora_A is not None and self.lora_B is not None:
            w = w + (self.scaling * (self.lora_B.float() @ self.lora_A.float())).to(w.dtype)
        if self.use_ste:
            w = nvfp4_fake_quant(w)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_ste and self.rank > 0 and self.lora_A is not None and self.lora_B is not None:
            base = F.linear(x, self.weight.to(x.dtype))
            lora = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scaling
            return base + lora.to(base.dtype)
        return F.linear(x, self.effective_weight().to(x.dtype))

    def enable_lora(self, rank: int = 64, alpha: float = 64.0) -> None:
        self.rank = rank
        self.scaling = alpha / rank
        dev = self.weight.device
        # FP32 master weights so AdamW updates at lr=2e-4 never underflow BF16 ULP.
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        w = self.weight.float()
        if self.rank > 0 and self.lora_A is not None and self.lora_B is not None:
            w = w + self.scaling * (self.lora_B.float() @ self.lora_A.float())
        return w.to(torch.bfloat16)


class DFlashGroupedConv(nn.Module):
    def __init__(self, dim: int = D, taps: int = CONV_TAPS, group_size: int = CONV_GROUP_SIZE):
        super().__init__()
        assert taps == 2 and dim % group_size == 0
        self.dim = dim
        self.taps = taps
        self.group_size = group_size
        self.groups = dim // group_size
        self.base_kernel = nn.Parameter(torch.zeros(2, taps, dim, dtype=torch.bfloat16))
        self.kernel_projection = nn.Parameter(torch.zeros(2 * taps * self.groups, dim, dtype=torch.bfloat16))

    def compute_coeff(self, h: torch.Tensor) -> torch.Tensor:
        # h: [..., D] -> coeff: [..., 2, 2, 416]
        c = F.linear(h, self.kernel_projection.to(h.dtype))
        return c.view(*h.shape[:-1], 2, self.taps, self.groups)

    def apply(self, x: torch.Tensor, coeff: torch.Tensor, side: int) -> torch.Tensor:
        """Apply causal left-zero-padded 2-tap grouped conv along dim=-2 (block len T).

        x: [B, T, D], coeff: [B, T, 2, 2, 416].
        """
        k0_dyn = coeff[:, :, side, 0, :].float().repeat_interleave(self.group_size, dim=-1)
        k1_dyn = coeff[:, :, side, 1, :].float().repeat_interleave(self.group_size, dim=-1)
        k0 = self.base_kernel[side, 0].float() + k0_dyn
        k1 = self.base_kernel[side, 1].float() + k1_dyn
        xf = x.float()
        x_prev = F.pad(xf[:, :-1, :], (0, 0, 1, 0))
        return (k0 * xf + k1 * x_prev).to(x.dtype)


class DFlash2Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = RMSNorm(D, NORM_EPS)
        self.post_attention_layernorm = RMSNorm(D, NORM_EPS)
        self.attention_conv = DFlashGroupedConv()
        self.mlp_conv = DFlashGroupedConv()
        self.q_proj = LoRALinear(Q_DIM, D)
        self.k_proj = LoRALinear(KV_DIM, D)
        self.v_proj = LoRALinear(KV_DIM, D)
        self.o_proj = LoRALinear(D, Q_DIM)
        self.q_norm = RMSNorm(HD, NORM_EPS)
        self.k_norm = RMSNorm(HD, NORM_EPS)
        self.gate_proj = LoRALinear(F_DIM, D)
        self.up_proj = LoRALinear(F_DIM, D)
        self.down_proj = LoRALinear(D, F_DIM)
        self.register_buffer("inv_freq", compute_inv_freq(HD, ROPE_THETA), persistent=True)

    def forward(
        self,
        x: torch.Tensor,
        ctx_h: torch.Tensor,
        ctx_pos: torch.Tensor,
        blk_pos: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        x: [B, T, D] (B blocks of T=16 tokens)
        ctx_h: [N_ctx, D] (shared context projected hidden states)
        ctx_pos: [N_ctx] int64
        blk_pos: [B, T] int64 (absolute positions of each block token)
        attn_mask: [B, 1, T, N_ctx + B*T] bool or float mask (True/0 = attend)
        """
        B, T, _ = x.shape
        N_ctx = ctx_h.shape[0]

        h = self.input_layernorm(x)
        c_attn = self.attention_conv.compute_coeff(h)
        y = self.attention_conv.apply(h, c_attn, side=0)

        # Context K/V (computed once across all B blocks)
        k_ctx = self.k_proj(ctx_h).view(N_ctx, H_KV, HD)
        k_ctx = self.k_norm(k_ctx)
        k_ctx = apply_rope_neox(k_ctx, ctx_pos, self.inv_freq)  # [N_ctx, H_KV, HD]
        v_ctx = self.v_proj(ctx_h).view(N_ctx, H_KV, HD)        # [N_ctx, H_KV, HD]

        # Block Q/K/V
        q_blk = self.q_proj(y).view(B, T, H_Q, HD)
        q_blk = self.q_norm(q_blk)
        q_blk = apply_rope_neox(q_blk, blk_pos, self.inv_freq)  # [B, T, H_Q, HD]

        k_blk = self.k_proj(y).view(B, T, H_KV, HD)
        k_blk = self.k_norm(k_blk)
        k_blk = apply_rope_neox(k_blk, blk_pos, self.inv_freq)  # [B, T, H_KV, HD]
        v_blk = self.v_proj(y).view(B, T, H_KV, HD)             # [B, T, H_KV, HD]

        # Fast per-block attention: each block attends only to ctx + its own 16 tokens.
        # Concatenate [ctx, blk_b] -> [B, N_ctx + T, H_KV, HD] (much smaller mask than N_ctx + B*T!).
        k_cat = torch.cat([k_ctx.unsqueeze(0).expand(B, -1, -1, -1), k_blk], dim=1)
        v_cat = torch.cat([v_ctx.unsqueeze(0).expand(B, -1, -1, -1), v_blk], dim=1)

        # Transpose to [B, H, L, HD] for SDPA with enable_gqa=True.
        qt = q_blk.transpose(1, 2)
        kt = k_cat.transpose(1, 2)
        vt = v_cat.transpose(1, 2)
        if attn_mask is not None and attn_mask.shape[-1] == N_ctx + T:
            ao = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=attn_mask, enable_gqa=True)
        else:
            # Fallback if caller passed flat mask
            ao = F.scaled_dot_product_attention(qt, kt, vt, enable_gqa=True)
        attn_out = ao.transpose(1, 2).contiguous().view(B, T, Q_DIM)

        o = self.o_proj(attn_out)
        x = x + self.attention_conv.apply(o, c_attn, side=1)

        h = self.post_attention_layernorm(x)
        c_mlp = self.mlp_conv.compute_coeff(h)
        y_m = self.mlp_conv.apply(h, c_mlp, side=0)
        m = self.down_proj(F.silu(self.gate_proj(y_m)) * self.up_proj(y_m))
        x = x + self.mlp_conv.apply(m, c_mlp, side=1)
        return x


class CandidateSelector(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE, rank: int = SEL_RANK, hidden: int = D):
        super().__init__()
        self.hidden_projection = nn.Parameter(torch.zeros(rank, hidden, dtype=torch.bfloat16))
        self.predecessor_codebook = nn.Parameter(torch.zeros(vocab_size, rank, dtype=torch.bfloat16))
        self.successor_codebook = nn.Parameter(torch.zeros(vocab_size, rank, dtype=torch.bfloat16))

    def project_hidden(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.hidden_projection.to(h.dtype)).float()

    def score_candidates(
        self,
        unary_scores: torch.Tensor,   # [..., K] float32
        cand_ids: torch.Tensor,       # [..., K] long
        pred_ids: torch.Tensor,       # [...] long
        h_proj: torch.Tensor,         # [..., R] float32
    ) -> torch.Tensor:
        p_vec = self.predecessor_codebook[pred_ids].float() * h_proj  # [..., R]
        s_mat = self.successor_codebook[cand_ids].float()             # [..., K, R]
        pair = (s_mat * p_vec.unsqueeze(-2)).sum(dim=-1)              # [..., K]
        return unary_scores.float() + pair

    @torch.no_grad()
    def select_chain_greedy(
        self,
        unary_logits: torch.Tensor,   # [15, V] or [B, 15, V]
        h_prop: torch.Tensor,         # [15, D] or [B, 15, D]
        anchor_tok: torch.Tensor,     # scalar or [B]
    ) -> torch.Tensor:
        """Exact match to engine.cpp:draft_select_chain_topk_cpu."""
        single = unary_logits.ndim == 2
        if single:
            unary_logits = unary_logits.unsqueeze(0)
            h_prop = h_prop.unsqueeze(0)
            anchor_tok = anchor_tok.unsqueeze(0)
        B = unary_logits.shape[0]
        top_vals, top_ids = torch.topk(unary_logits.float(), SEL_TOPK, dim=-1)  # [B, 15, 16]
        h_proj = self.project_hidden(h_prop)  # [B, 15, R]
        prev = anchor_tok.long()
        out = [prev]
        for p in range(15):
            scores = self.score_candidates(top_vals[:, p, :], top_ids[:, p, :], prev, h_proj[:, p, :])
            best_idx = scores.argmax(dim=-1)  # [B]
            prev = top_ids[torch.arange(B, device=top_ids.device), p, best_idx]
            out.append(prev)
        res = torch.stack(out, dim=-1)  # [B, 16]
        return res[0] if single else res


def build_block_attn_mask(
    ctx_len: int,
    blk_starts: torch.Tensor,   # [B] int64
    block_len: int = BLOCK_SIZE,
    window: int = WINDOW,
    device=None,
) -> torch.Tensor:
    """Boolean mask [B, 1, block_len, ctx_len + block_len] (True = allowed).

    Matches engine.cpp / dflash_sm120.cu:
    - Each block token at pos = blk_starts[b] + t attends to ctx position c iff
      c < blk_starts[b] AND |pos - c| < window.
    - All tokens inside block b attend to all block_len tokens of block b (non-causal).
    """
    B = blk_starts.shape[0]
    ctx_pos = torch.arange(ctx_len, device=device, dtype=torch.int64).view(1, 1, ctx_len)
    bs = blk_starts.to(device=device, dtype=torch.int64).view(B, 1, 1)
    q_pos = bs + torch.arange(block_len, device=device, dtype=torch.int64).view(1, block_len, 1)
    ctx_ok = (ctx_pos < bs) & ((q_pos - ctx_pos).abs() < window)
    blk_ok = torch.ones((B, block_len, block_len), device=device, dtype=torch.bool)
    return torch.cat([ctx_ok, blk_ok], dim=-1).unsqueeze(1)


class DFlash2DraftModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = LoRALinear(D, 5 * D)
        self.hidden_norm = RMSNorm(D, NORM_EPS)
        self.layers = nn.ModuleList([DFlash2Layer() for _ in range(NUM_LAYERS)])
        self.norm = RMSNorm(D, NORM_EPS)
        self.candidate_selector = CandidateSelector()

    def iter_lora_linears(self):
        yield "fc", self.fc
        for i, layer in enumerate(self.layers):
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                yield f"layers.{i}.{name}", getattr(layer, name)

    def enable_training_lora(self, rank: int = 64, alpha: float = 64.0) -> int:
        # Freeze everything first
        for p in self.parameters():
            p.requires_grad_(False)
        # Attach LoRA to all 36 linears
        for _, lin in self.iter_lora_linears():
            lin.enable_lora(rank=rank, alpha=alpha)
        # Unfreeze all norms, convs, and candidate_selector as FP32 master weights
        # (frozen base linears remain BF16 buffers).
        for p in self.hidden_norm.parameters():
            p.data = p.data.float()
            p.requires_grad_(True)
        for p in self.norm.parameters():
            p.data = p.data.float()
            p.requires_grad_(True)
        for p in self.candidate_selector.parameters():
            p.data = p.data.float()
            p.requires_grad_(True)
        for layer in self.layers:
            for mod in (
                layer.input_layernorm,
                layer.post_attention_layernorm,
                layer.q_norm,
                layer.k_norm,
                layer.attention_conv,
                layer.mlp_conv,
            ):
                for p in mod.parameters():
                    p.data = p.data.float()
                    p.requires_grad_(True)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_ste(self, enabled: bool) -> None:
        for _, lin in self.iter_lora_linears():
            lin.use_ste = enabled

    def forward_blocks(
        self,
        taps: torch.Tensor,          # [N_ctx, 5*D] BF16
        anchor_embeds: torch.Tensor, # [B, D] BF16 (unnormalized!)
        mask_embed: torch.Tensor,    # [D] BF16 (unnormalized!)
        blk_starts: torch.Tensor,    # [B] int64 (position of anchor token)
    ) -> torch.Tensor:
        """Return proposal hidden states h_prop: [B, 15, D] (after final norm)."""
        B = anchor_embeds.shape[0]
        N_ctx = taps.shape[0]
        dev = taps.device
        ctx_h = self.hidden_norm(self.fc(taps))
        ctx_pos = torch.arange(N_ctx, device=dev, dtype=torch.int64)
        blk_starts = blk_starts.to(device=dev, dtype=torch.int64)
        blk_pos = blk_starts.unsqueeze(1) + torch.arange(BLOCK_SIZE, device=dev, dtype=torch.int64).unsqueeze(0)
        attn_mask = build_block_attn_mask(N_ctx, blk_starts, BLOCK_SIZE, WINDOW, device=dev)

        x = torch.empty((B, BLOCK_SIZE, D), device=dev, dtype=anchor_embeds.dtype)
        x[:, 0, :] = anchor_embeds
        x[:, 1:, :] = mask_embed.view(1, 1, D).expand(B, BLOCK_SIZE - 1, D)

        for layer in self.layers:
            x = layer(x, ctx_h, ctx_pos, blk_pos, attn_mask)
        return self.norm(x[:, 1:, :])

    @torch.no_grad()
    def export_merged_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return flat CPU BF16/F32 state dict with LoRA merged into base weights."""
        sd: Dict[str, torch.Tensor] = {}
        sd["fc.weight"] = self.fc.merged_weight().cpu()
        sd["hidden_norm.weight"] = self.hidden_norm.weight.detach().to(torch.bfloat16).cpu()
        sd["norm.weight"] = self.norm.weight.detach().to(torch.bfloat16).cpu()
        sd["candidate_selector.hidden_projection.weight"] = self.candidate_selector.hidden_projection.detach().to(torch.bfloat16).cpu()
        sd["candidate_selector.predecessor_codebook"] = self.candidate_selector.predecessor_codebook.detach().to(torch.bfloat16).cpu()
        sd["candidate_selector.successor_codebook"] = self.candidate_selector.successor_codebook.detach().to(torch.bfloat16).cpu()
        for i, L in enumerate(self.layers):
            p = f"layers.{i}"
            sd[f"{p}.input_layernorm.weight"] = L.input_layernorm.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.post_attention_layernorm.weight"] = L.post_attention_layernorm.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.self_attn.q_norm.weight"] = L.q_norm.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.self_attn.k_norm.weight"] = L.k_norm.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.self_attn.inv_freq"] = L.inv_freq.detach().to(torch.float32).cpu()
            sd[f"{p}.attention_conv.base_kernel"] = L.attention_conv.base_kernel.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.attention_conv.kernel_projection.weight"] = L.attention_conv.kernel_projection.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.mlp_conv.base_kernel"] = L.mlp_conv.base_kernel.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.mlp_conv.kernel_projection.weight"] = L.mlp_conv.kernel_projection.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.self_attn.q_proj.weight"] = L.q_proj.merged_weight().cpu()
            sd[f"{p}.self_attn.k_proj.weight"] = L.k_proj.merged_weight().cpu()
            sd[f"{p}.self_attn.v_proj.weight"] = L.v_proj.merged_weight().cpu()
            sd[f"{p}.self_attn.o_proj.weight"] = L.o_proj.merged_weight().cpu()
            sd[f"{p}.mlp.gate_proj.weight"] = L.gate_proj.merged_weight().cpu()
            sd[f"{p}.mlp.up_proj.weight"] = L.up_proj.merged_weight().cpu()
            sd[f"{p}.mlp.down_proj.weight"] = L.down_proj.merged_weight().cpu()
        return sd

    @classmethod
    @torch.no_grad()
    def load_from_hf_bf16(cls, safetensors_path: str | Path, device: str | torch.device = "cpu") -> "DFlash2DraftModel":
        m = cls()
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            m.fc.weight.copy_(f.get_tensor("fc.weight").to(torch.bfloat16))
            m.hidden_norm.weight.copy_(f.get_tensor("hidden_norm.weight").to(torch.bfloat16))
            m.norm.weight.copy_(f.get_tensor("norm.weight").to(torch.bfloat16))
            m.candidate_selector.hidden_projection.copy_(f.get_tensor("candidate_selector.hidden_projection.weight").to(torch.bfloat16))
            m.candidate_selector.predecessor_codebook.copy_(f.get_tensor("candidate_selector.predecessor_codebook").to(torch.bfloat16))
            m.candidate_selector.successor_codebook.copy_(f.get_tensor("candidate_selector.successor_codebook").to(torch.bfloat16))
            for i in range(NUM_LAYERS):
                p = f"layers.{i}"
                L = m.layers[i]
                L.input_layernorm.weight.copy_(f.get_tensor(f"{p}.input_layernorm.weight").to(torch.bfloat16))
                L.post_attention_layernorm.weight.copy_(f.get_tensor(f"{p}.post_attention_layernorm.weight").to(torch.bfloat16))
                L.q_norm.weight.copy_(f.get_tensor(f"{p}.self_attn.q_norm.weight").to(torch.bfloat16))
                L.k_norm.weight.copy_(f.get_tensor(f"{p}.self_attn.k_norm.weight").to(torch.bfloat16))
                L.attention_conv.base_kernel.copy_(f.get_tensor(f"{p}.attention_conv.base_kernel").to(torch.bfloat16))
                L.attention_conv.kernel_projection.copy_(f.get_tensor(f"{p}.attention_conv.kernel_projection.weight").to(torch.bfloat16))
                L.mlp_conv.base_kernel.copy_(f.get_tensor(f"{p}.mlp_conv.base_kernel").to(torch.bfloat16))
                L.mlp_conv.kernel_projection.copy_(f.get_tensor(f"{p}.mlp_conv.kernel_projection.weight").to(torch.bfloat16))
                L.q_proj.weight.copy_(f.get_tensor(f"{p}.self_attn.q_proj.weight").to(torch.bfloat16))
                L.k_proj.weight.copy_(f.get_tensor(f"{p}.self_attn.k_proj.weight").to(torch.bfloat16))
                L.v_proj.weight.copy_(f.get_tensor(f"{p}.self_attn.v_proj.weight").to(torch.bfloat16))
                L.o_proj.weight.copy_(f.get_tensor(f"{p}.self_attn.o_proj.weight").to(torch.bfloat16))
                L.gate_proj.weight.copy_(f.get_tensor(f"{p}.mlp.gate_proj.weight").to(torch.bfloat16))
                L.up_proj.weight.copy_(f.get_tensor(f"{p}.mlp.up_proj.weight").to(torch.bfloat16))
                L.down_proj.weight.copy_(f.get_tensor(f"{p}.mlp.down_proj.weight").to(torch.bfloat16))
        return m.to(device)

    @classmethod
    @torch.no_grad()
    def load_from_hf_nvfp4_assistant(
        cls, safetensors_path: str | Path, device: str | torch.device = "cpu"
    ) -> Tuple["DFlash2DraftModel", Dict[str, float]]:
        """Load & dequantize meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant into DFlash2DraftModel.

        Also returns `base_wpts` keyed by glimmer-safetensors-v1 prefixes (`draft.*`) so packing
        reuses the exact original NVFP4 scale grid.
        """
        m = cls()
        base_wpts: Dict[str, float] = {}
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            assert "fc.weight_scale_2" in keys, (
                f"{safetensors_path} is missing fc.weight_scale_2 — refusing non-NVFP4 assistant checkpoint!"
            )

            def dq(hf_prefix: str, gl_prefix: str) -> torch.Tensor:
                q = f.get_tensor(f"{hf_prefix}.weight")
                s = f.get_tensor(f"{hf_prefix}.weight_scale")
                s2 = float(f.get_tensor(f"{hf_prefix}.weight_scale_2").reshape(-1)[0].item())
                base_wpts[f"{gl_prefix}.w_pts"] = s2
                return dequant_nvfp4(q, s, s2, out_dtype=torch.bfloat16)

            m.fc.weight.copy_(dq("fc", "draft.fc"))
            m.hidden_norm.weight.copy_(f.get_tensor("hidden_norm.weight").to(torch.bfloat16))
            m.norm.weight.copy_(f.get_tensor("norm.weight").to(torch.bfloat16))
            m.candidate_selector.hidden_projection.copy_(
                f.get_tensor("candidate_selector.hidden_projection.weight").to(torch.bfloat16)
            )
            m.candidate_selector.predecessor_codebook.copy_(
                f.get_tensor("candidate_selector.predecessor_codebook").to(torch.bfloat16)
            )
            m.candidate_selector.successor_codebook.copy_(
                f.get_tensor("candidate_selector.successor_codebook").to(torch.bfloat16)
            )
            for i in range(NUM_LAYERS):
                hp = f"layers.{i}"
                gp = f"draft.layers.{i}"
                L = m.layers[i]
                L.input_layernorm.weight.copy_(f.get_tensor(f"{hp}.input_layernorm.weight").to(torch.bfloat16))
                L.post_attention_layernorm.weight.copy_(f.get_tensor(f"{hp}.post_attention_layernorm.weight").to(torch.bfloat16))
                L.q_norm.weight.copy_(f.get_tensor(f"{hp}.self_attn.q_norm.weight").to(torch.bfloat16))
                L.k_norm.weight.copy_(f.get_tensor(f"{hp}.self_attn.k_norm.weight").to(torch.bfloat16))
                L.attention_conv.base_kernel.copy_(f.get_tensor(f"{hp}.attention_conv.base_kernel").to(torch.bfloat16))
                L.attention_conv.kernel_projection.copy_(
                    f.get_tensor(f"{hp}.attention_conv.kernel_projection.weight").to(torch.bfloat16)
                )
                L.mlp_conv.base_kernel.copy_(f.get_tensor(f"{hp}.mlp_conv.base_kernel").to(torch.bfloat16))
                L.mlp_conv.kernel_projection.copy_(
                    f.get_tensor(f"{hp}.mlp_conv.kernel_projection.weight").to(torch.bfloat16)
                )
                L.q_proj.weight.copy_(dq(f"{hp}.self_attn.q_proj", f"{gp}.self_attn.q_proj"))
                L.k_proj.weight.copy_(dq(f"{hp}.self_attn.k_proj", f"{gp}.self_attn.k_proj"))
                L.v_proj.weight.copy_(dq(f"{hp}.self_attn.v_proj", f"{gp}.self_attn.v_proj"))
                L.o_proj.weight.copy_(dq(f"{hp}.self_attn.o_proj", f"{gp}.self_attn.o_proj"))
                gw = dq(f"{hp}.mlp.gate_proj", f"{gp}.mlp.gate_up")
                uw = dq(f"{hp}.mlp.up_proj", f"{gp}.mlp.gate_up")
                # Gate and up share w_pts in ModelOpt NVFP4; store max to avoid clipping.
                sg = float(f.get_tensor(f"{hp}.mlp.gate_proj.weight_scale_2").reshape(-1)[0].item())
                su = float(f.get_tensor(f"{hp}.mlp.up_proj.weight_scale_2").reshape(-1)[0].item())
                base_wpts[f"{gp}.mlp.gate_up.w_pts"] = max(sg, su)
                L.gate_proj.weight.copy_(gw)
                L.up_proj.weight.copy_(uw)
                L.down_proj.weight.copy_(dq(f"{hp}.mlp.down_proj", f"{gp}.mlp.down_proj"))
        return m.to(device), base_wpts

    @classmethod
    @torch.no_grad()
    def extract_base_wpts_from_glimmer(cls, safetensors_path: str | Path) -> Dict[str, float]:
        out: Dict[str, float] = {}
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("draft.") and k.endswith(".w_pts"):
                    out[k] = float(f.get_tensor(k).reshape(-1)[0].item())
        return out

    @classmethod
    @torch.no_grad()
    def load_from_glimmer_safetensors(
        cls, safetensors_path: str | Path, device: str | torch.device = "cpu"
    ) -> "DFlash2DraftModel":
        """Load & dequantize draft.* tensors directly from glimmer-safetensors-v1 model.safetensors."""
        m = cls()
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            def dq(prefix: str) -> torch.Tensor:
                qd = f.get_tensor(f"{prefix}.qdata")
                sc = f.get_tensor(f"{prefix}.scale")
                wp = f.get_tensor(f"{prefix}.w_pts")
                return dequant_nvfp4(qd, sc, wp, out_dtype=torch.bfloat16)

            m.fc.weight.copy_(dq("draft.fc"))
            m.hidden_norm.weight.copy_(f.get_tensor("draft.hidden_norm.weight").to(torch.bfloat16))
            m.norm.weight.copy_(f.get_tensor("draft.norm.weight").to(torch.bfloat16))
            m.candidate_selector.hidden_projection.copy_(f.get_tensor("draft.candidate_selector.hidden_projection.weight").to(torch.bfloat16))
            m.candidate_selector.predecessor_codebook.copy_(f.get_tensor("draft.candidate_selector.predecessor_codebook.weight").to(torch.bfloat16))
            m.candidate_selector.successor_codebook.copy_(f.get_tensor("draft.candidate_selector.successor_codebook.weight").to(torch.bfloat16))
            for i in range(NUM_LAYERS):
                p = f"draft.layers.{i}"
                L = m.layers[i]
                L.input_layernorm.weight.copy_(f.get_tensor(f"{p}.input_layernorm.weight").to(torch.bfloat16))
                L.post_attention_layernorm.weight.copy_(f.get_tensor(f"{p}.post_attention_layernorm.weight").to(torch.bfloat16))
                L.q_norm.weight.copy_(f.get_tensor(f"{p}.self_attn.q_norm.weight").to(torch.bfloat16))
                L.k_norm.weight.copy_(f.get_tensor(f"{p}.self_attn.k_norm.weight").to(torch.bfloat16))
                L.inv_freq.copy_(f.get_tensor(f"{p}.self_attn.inv_freq").to(torch.float32))
                L.attention_conv.base_kernel.copy_(f.get_tensor(f"{p}.attention_conv.base_kernel").view(2, CONV_TAPS, D).to(torch.bfloat16))
                L.attention_conv.kernel_projection.copy_(
                    dequant_conv_i8(
                        f.get_tensor(f"{p}.attention_conv.kernel_projection.q"),
                        f.get_tensor(f"{p}.attention_conv.kernel_projection.scale"),
                    )
                )
                L.mlp_conv.base_kernel.copy_(f.get_tensor(f"{p}.mlp_conv.base_kernel").view(2, CONV_TAPS, D).to(torch.bfloat16))
                L.mlp_conv.kernel_projection.copy_(
                    dequant_conv_i8(
                        f.get_tensor(f"{p}.mlp_conv.kernel_projection.q"),
                        f.get_tensor(f"{p}.mlp_conv.kernel_projection.scale"),
                    )
                )
                L.q_proj.weight.copy_(dq(f"{p}.self_attn.q_proj"))
                L.k_proj.weight.copy_(dq(f"{p}.self_attn.k_proj"))
                L.v_proj.weight.copy_(dq(f"{p}.self_attn.v_proj"))
                L.o_proj.weight.copy_(dq(f"{p}.self_attn.o_proj"))
                gu = dq(f"{p}.mlp.gate_up")
                L.gate_proj.weight.copy_(gu[:F_DIM])
                L.up_proj.weight.copy_(gu[F_DIM:])
                L.down_proj.weight.copy_(dq(f"{p}.mlp.down_proj"))
        return m.to(device)
