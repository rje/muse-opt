"""On-policy DFlash-2 mixed-domain drafter LoRA+Conv+Selector distillation (1x H100 80 GB).

Uses `libglimmer_engine_sm90.so:glimmer_engine_extract_taps_topk` as the online quantized
target teacher (zero 665 GB hidden-state disk cache!). Trains:
- LoRA r=64, alpha=64 on all 36 draft linear projections + full FP32-master Conv + RMSNorms
  (Group 0: lr=1.5e-4, weight_decay=0.01)
- CandidateSelector codebooks + hidden_projection
  (Group 1: lr_selector=5e-5, weight_decay=0.0 to prevent decaying ~190K unseen vocab tokens)
- L2 anchor penalty on candidate_selector + conv weights to prevent catastrophic forgetting
- Top-64 teacher KL (exact full-vocab logsumexp) + 0.15x on-policy CE + 0.50x teacher-aligned selector CE
- Optional NVFP4 straight-through fake-quant (STE) for the final 25% of training steps.
- Balanced epoch-shuffled domain sampling (coding vs general, on-policy vs off-policy) + dual validation.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

from model_dflash2 import (
    BLOCK_SIZE,
    D,
    DFlash2DraftModel,
    MASK_ID,
    SEL_TOPK,
    VOCAB_SIZE,
)
from inject_draft_safetensors import save_packed_draft_safetensors
from nvfp4_utils import dequant_nvfp4

OUTPUT_MULTIPLIER = 0.19611613513818404
LOGIT_SOFTCAP = 20.0


def apply_target_softcap(raw_logits: torch.Tensor) -> torch.Tensor:
    return LOGIT_SOFTCAP * torch.tanh(raw_logits.float() * (OUTPUT_MULTIPLIER / LOGIT_SOFTCAP))


class EngineConfig(ctypes.Structure):
    _fields_ = [
        ("ptd_path", ctypes.c_char_p),
        ("max_ctx", ctypes.c_int32),
        ("offload_mlps", ctypes.c_int32),
        ("kv_dtype", ctypes.c_int32),
        ("use_tidal", ctypes.c_int32),
        ("tidal_topk", ctypes.c_int32),
        ("use_draft_graph", ctypes.c_int32),
        ("eos_token_id", ctypes.c_int32),
        ("sam_in_tree", ctypes.c_int32),
        ("tree_size", ctypes.c_int32),
        ("use_pdl", ctypes.c_int32),
        ("_reserved", ctypes.c_int32 * 1),
    ]


class GlimmerTeacher:
    def __init__(self, lib_path: str, model_path: str, max_ctx: int = 4096, offload_mlps: int = 0):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.glimmer_default_config.argtypes = [ctypes.c_char_p]
        self.lib.glimmer_default_config.restype = EngineConfig
        self.lib.glimmer_engine_create.argtypes = [
            ctypes.POINTER(EngineConfig), ctypes.c_char_p, ctypes.c_size_t
        ]
        self.lib.glimmer_engine_create.restype = ctypes.c_void_p
        self.lib.glimmer_engine_extract_taps_topk.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.glimmer_engine_extract_taps_topk.restype = ctypes.c_int32
        self.lib.glimmer_engine_destroy.argtypes = [ctypes.c_void_p]

        self._m_bytes = model_path.encode()
        cfg = self.lib.glimmer_default_config(self._m_bytes)
        cfg.ptd_path = self._m_bytes
        cfg.max_ctx = max_ctx
        cfg.offload_mlps = offload_mlps
        cfg.kv_dtype = 1
        cfg.use_tidal = 0
        cfg.use_draft_graph = 0
        cfg.tree_size = 64
        cfg.use_pdl = 0

        err = ctypes.create_string_buffer(512)
        self.eng = self.lib.glimmer_engine_create(ctypes.byref(cfg), err, len(err))
        if not self.eng:
            raise RuntimeError(f"GlimmerTeacher create failed: {err.value.decode(errors='replace')}")
        self.max_ctx = max_ctx
        self.d_taps = torch.empty((max_ctx, 5 * D), device="cuda", dtype=torch.bfloat16)
        self.d_vals = torch.empty((max_ctx, 64), device="cuda", dtype=torch.float32)
        self.d_ids = torch.empty((max_ctx, 64), device="cuda", dtype=torch.int32)

    def extract(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids_i32 = ids.detach().cpu().to(torch.int32).contiguous()
        n = int(ids_i32.numel())
        assert 1 <= n <= self.max_ctx, f"bad seq len {n}"
        err = ctypes.create_string_buffer(512)
        rc = self.lib.glimmer_engine_extract_taps_topk(
            self.eng,
            ctypes.cast(ids_i32.data_ptr(), ctypes.POINTER(ctypes.c_int32)),
            n,
            ctypes.c_void_p(self.d_taps.data_ptr()),
            ctypes.c_void_p(self.d_vals.data_ptr()),
            ctypes.c_void_p(self.d_ids.data_ptr()),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"extract_taps_topk failed: {err.value.decode(errors='replace')}")
        return self.d_taps[:n], self.d_vals[:n], self.d_ids[:n]

    def close(self) -> None:
        if getattr(self, "eng", None):
            self.lib.glimmer_engine_destroy(self.eng)
            self.eng = None


@torch.no_grad()
def load_shared_embed_and_head(
    nvfp4_shard0_path: str | Path, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load frozen BF16 embed_tokens and lm_head dequantized from model-00001-of-00005.safetensors."""
    def _direct_scale(t: torch.Tensor, name: str) -> float:
        v = float(t.reshape(-1)[0].item())
        if v > 1.0:
            print(f"[load] {name}={v:.6g} > 1.0; inverting to w_pts={1.0/v:.6g}", flush=True)
            return 1.0 / v
        return v

    with safe_open(str(nvfp4_shard0_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if "model.language_model.embed_tokens.weight" in keys:
            emb_q = f.get_tensor("model.language_model.embed_tokens.weight").to(device)
            emb_s = f.get_tensor("model.language_model.embed_tokens.weight_scale").to(device)
            emb_s2 = _direct_scale(f.get_tensor("model.language_model.embed_tokens.weight_scale_2"), "embed.weight_scale_2")
            emb = dequant_nvfp4(emb_q, emb_s, emb_s2, out_dtype=torch.bfloat16)
            del emb_q, emb_s
            lm_q = f.get_tensor("lm_head.weight").to(device)
            lm_s = f.get_tensor("lm_head.weight_scale").to(device)
            lm_s2 = _direct_scale(f.get_tensor("lm_head.weight_scale_2"), "lm_head.weight_scale_2")
            lm = dequant_nvfp4(lm_q, lm_s, lm_s2, out_dtype=torch.bfloat16)
            del lm_q, lm_s
        elif "embed_tokens.qdata" in keys:
            emb_q = f.get_tensor("embed_tokens.qdata").to(device)
            emb_s = f.get_tensor("embed_tokens.scale").to(device)
            emb_inv = float(f.get_tensor("embed_tokens.inv_scale").reshape(-1)[0].item())
            emb_wpts = 1.0 / emb_inv
            emb = dequant_nvfp4(emb_q, emb_s, emb_wpts, out_dtype=torch.bfloat16)
            del emb_q, emb_s
            raise ValueError("Use HF NVFP4 model-00001-of-00005.safetensors for un-repacked lm_head")
        else:
            raise KeyError(f"cannot find embed_tokens in {nvfp4_shard0_path}")
    return emb, lm


def sample_anchor_positions(seq_len: int, asst_ranges: List[Tuple[int, int]], n_blocks: int, rng: random.Random) -> List[int]:
    valid: List[int] = []
    for s0, s1 in asst_ranges:
        lo = max(1, s0)
        hi = min(seq_len - BLOCK_SIZE, s1 - 1)
        if hi >= lo:
            valid.extend(range(lo, hi + 1))
    if not valid:
        hi = max(1, seq_len - BLOCK_SIZE)
        valid = list(range(1, hi + 1))
    if len(valid) <= n_blocks:
        return valid
    return sorted(rng.sample(valid, n_blocks))


def compute_losses(
    model: DFlash2DraftModel,
    h_prop: torch.Tensor,         # [B, 15, D]
    lm_head_w: torch.Tensor,      # [V, D] BF16
    target_ids: torch.Tensor,     # [B, 16] long (y[P_b .. P_b+15])
    top64_vals: torch.Tensor,     # [B, 15, 64] float32 (teacher logits at P_b .. P_b+14 predicting P_b+1 .. P_b+15)
    top64_ids: torch.Tensor,      # [B, 15, 64] long
    is_onpolicy: bool,
    gamma: float = 0.92,
    lambda_ce: float = 0.15,
    lambda_pair: float = 0.50,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    B, L15, _ = h_prop.shape
    dev = h_prop.device
    w_pos = (gamma ** torch.arange(L15, device=dev, dtype=torch.float32))
    w_pos = w_pos / w_pos.mean()  # [15]

    # Compute unary logits in chunks over B to keep peak VRAM small ([B*15, 202048] FP32).
    h_flat = h_prop.reshape(B * L15, D)
    logits = F.linear(h_flat, lm_head_w).view(B, L15, VOCAB_SIZE)  # BF16

    # Exact top-64 KL against softcapped teacher distribution (output_multiplier + logit_softcap=20.0).
    # Raw teacher logits from extract_taps_topk are unscaled (mean ~109, top-1 prob 98.2%);
    # softcapping restores Glimmer 1.5's true distribution (top-1 prob ~83%) matching draft.norm rms.
    logits_f = logits.float()
    lse = torch.logsumexp(logits_f, dim=-1, keepdim=True)  # [B, 15, 1]
    t_probs = F.softmax(apply_target_softcap(top64_vals), dim=-1)  # [B, 15, 64]
    gather_ids = top64_ids.long().clamp(0, VOCAB_SIZE - 1)
    s_top_logits = torch.gather(logits_f, dim=-1, index=gather_ids)
    s_top_logp = s_top_logits - lse
    t_logp = torch.log(t_probs.clamp_min(1e-12))
    kl_tok = (t_probs * (t_logp - s_top_logp)).sum(dim=-1)  # [B, 15]
    loss_kl = (kl_tok * w_pos.unsqueeze(0)).mean()

    # Optional hard CE on pure on-policy Glimmer rollouts.
    if is_onpolicy and lambda_ce > 0.0:
        gold = target_ids[:, 1:].long().contiguous()  # [B, 15]
        ce_tok = F.cross_entropy(logits_f.reshape(-1, VOCAB_SIZE), gold.reshape(-1), reduction="none").view(B, L15)
        loss_ce = (ce_tok * w_pos.unsqueeze(0)).mean()
    else:
        loss_ce = logits_f.new_zeros(())

    # CandidateSelector pairwise conditional CE over top-16 unary candidates.
    # For off-policy sequences, align selector targets to the teacher's argmax token (top64_ids[..., 0]).
    # Detach cand_unary so loss_pair trains CandidateSelector without distorting unary logit scale
    # (matching scripts/train_dflash_lora_pilot.py:1022).
    with torch.no_grad():
        top16_vals, top16_ids = torch.topk(logits_f.detach(), SEL_TOPK, dim=-1)  # [B, 15, 16]
        if is_onpolicy:
            gold = target_ids[:, 1:].long().contiguous()  # [B, 15]
        else:
            gold = top64_ids[:, :, 0].long().clamp(0, VOCAB_SIZE - 1).contiguous()
        hit = (top16_ids == gold.unsqueeze(-1))  # [B, 15, 16]
        has_hit = hit.any(dim=-1)  # [B, 15]
        cand_ids = top16_ids.clone()
        cand_ids[:, :, -1] = torch.where(has_hit, cand_ids[:, :, -1], gold)
        tgt_idx = torch.where(
            has_hit,
            hit.float().argmax(dim=-1),
            torch.full((B, L15), SEL_TOPK - 1, device=dev, dtype=torch.long),
        )
    cand_unary = torch.gather(logits_f.detach(), dim=-1, index=cand_ids)  # [B, 15, 16] (detached!)
    h_proj = model.candidate_selector.project_hidden(h_prop)     # [B, 15, R]
    pred_ids = target_ids[:, :-1].long().contiguous()            # [B, 15]
    pair_scores = model.candidate_selector.score_candidates(cand_unary, cand_ids, pred_ids, h_proj)
    pair_ce = F.cross_entropy(pair_scores.reshape(-1, SEL_TOPK), tgt_idx.reshape(-1), reduction="none").view(B, L15)
    loss_pair = (pair_ce * w_pos.unsqueeze(0)).mean()

    total = loss_kl + lambda_ce * loss_ce + lambda_pair * loss_pair
    return total, {
        "loss": float(total.item()),
        "kl": float(loss_kl.item()),
        "ce": float(loss_ce.item()),
        "pair": float(loss_pair.item()),
        "d_std": float(logits_f.detach().std().item()),
        "t_p1": float(t_probs[:, :, 0].detach().mean().item()),
    }


def select_tree32_acc_py(
    top_vals: torch.Tensor,   # [15, 16] CPU float32
    top_ids: torch.Tensor,    # [15, 16] CPU int64
    h_proj: torch.Tensor,     # [15, R] CPU float32
    pred_cb: torch.Tensor,    # [V, R] CPU float32
    succ_cb: torch.Tensor,    # [V, R] CPU float32
    anchor_tok: int,
    tgt_toks: List[int],      # len 15: target argmax at p0 .. p0+14
    max_nodes: int = 32,
    tree_temp: float = 1.0,
) -> int:
    """Exact Python mirror of engine.cpp:build_tree_optimal_cpu (without SAM grafting)."""
    inv_temp = 1.0 / max(tree_temp, 0.05)

    def score_dist(depth_p: int, prev_tok: int) -> Tuple[List[float], List[int]]:
        tv = top_vals[depth_p]
        ti = top_ids[depth_p]
        pv = pred_cb[prev_tok] * h_proj[depth_p]
        sv = succ_cb[ti]
        scores = tv + (sv * pv.unsqueeze(0)).sum(dim=-1)
        z = (scores - scores.max()) * inv_temp
        lp = z - torch.logsumexp(z, dim=0)
        return lp.tolist(), ti.tolist()

    # Build tree nodes: list of (tok, parent, depth_p)
    nodes_tok = [anchor_tok]
    nodes_par = [-1]
    expanded = {0}
    children: Dict[int, Dict[int, int]] = {0: {}}
    # Frontier entries: (cum_lp, parent, depth_p, tok)
    pool: List[Tuple[float, int, int, int]] = []

    def expand_node(node_idx: int, depth_p: int, tok: int, node_lp: float) -> None:
        if depth_p >= 15:
            return
        lp, ids = score_dist(depth_p, tok)
        top_k = 6 if depth_p == 0 else 4
        order = sorted(range(len(lp)), key=lambda i: lp[i], reverse=True)[:top_k]
        for idx in order:
            if lp[idx] <= -6.0:
                break
            pool.append((node_lp + lp[idx], node_idx, depth_p, ids[idx]))
        if len(pool) > 1024:
            pool.sort(key=lambda x: x[0], reverse=True)
            del pool[1024:]

    expand_node(0, 0, anchor_tok, 0.0)
    while len(nodes_tok) < max_nodes and pool:
        bi = max(range(len(pool)), key=lambda i: pool[i][0])
        cum_lp, par, dp, tok = pool.pop(bi)
        ch = children.setdefault(par, {})
        existing = ch.get(tok)
        if existing is not None:
            if existing not in expanded:
                expanded.add(existing)
                expand_node(existing, dp + 1, tok, cum_lp)
            continue
        idx = len(nodes_tok)
        nodes_tok.append(tok)
        nodes_par.append(par)
        ch[tok] = idx
        children[idx] = {}
        expanded.add(idx)
        expand_node(idx, dp + 1, tok, cum_lp)

    # Walk accepted prefix matching target argmax (anchor always counted -> 1..16).
    acc = 1
    cur = 0
    for s in range(15):
        nxt = children.get(cur, {}).get(tgt_toks[s])
        if nxt is None:
            break
        acc += 1
        cur = nxt
    return acc


@torch.no_grad()
def evaluate_val_acc(
    model: DFlash2DraftModel,
    teacher: GlimmerTeacher,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    val_seqs: List[dict],
    blocks_per_seq: int = 8,
    max_seqs: int = 40,
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    rng = random.Random(12345)
    total_chain = 0.0
    total_tree32 = 0.0
    total_blks = 0
    std_sum = 0.0
    mask_emb = embed_w[MASK_ID]

    pred_cb_cpu = model.candidate_selector.predecessor_codebook.detach().float().cpu()
    succ_cb_cpu = model.candidate_selector.successor_codebook.detach().float().cpu()

    for seq in val_seqs[:max_seqs]:
        ids = seq["ids"]
        n = int(ids.numel())
        taps, _, top64_ids = teacher.extract(ids)
        t_argmax = top64_ids[:, 0].long().cpu().tolist()
        blk_starts = sample_anchor_positions(n, seq["asst_ranges"], blocks_per_seq, rng)
        if not blk_starts:
            continue
        bs_t = torch.tensor(blk_starts, device=embed_w.device, dtype=torch.long)
        anchors = ids[bs_t.cpu()].to(embed_w.device, dtype=torch.long)
        h_prop = model.forward_blocks(taps, embed_w[anchors], mask_emb, bs_t)  # [B, 15, D]
        unary = F.linear(h_prop.reshape(-1, D), lm_head_w).view(len(blk_starts), 15, VOCAB_SIZE)
        std_sum += float(unary.float().std().item()) * len(blk_starts)
        top_vals, top_ids = torch.topk(unary.float(), SEL_TOPK, dim=-1)
        h_proj = model.candidate_selector.project_hidden(h_prop)
        chain = model.candidate_selector.select_chain_greedy(unary, h_prop, anchors)  # [B, 16]

        tv_cpu = top_vals.cpu()
        ti_cpu = top_ids.long().cpu()
        hp_cpu = h_proj.cpu()
        ch_cpu = chain.cpu().tolist()
        anc_cpu = anchors.cpu().tolist()

        for bi, p0 in enumerate(blk_starts):
            tgt_toks = [int(t_argmax[p0 + s]) for s in range(15)]
            acc_c = 1
            for s in range(15):
                if ch_cpu[bi][s + 1] == tgt_toks[s]:
                    acc_c += 1
                else:
                    break
            acc_t = select_tree32_acc_py(tv_cpu[bi], ti_cpu[bi], hp_cpu[bi], pred_cb_cpu, succ_cb_cpu, int(anc_cpu[bi]), tgt_toks)
            total_chain += acc_c
            total_tree32 += acc_t
            total_blks += 1

    if was_training:
        model.train()
    denom = max(total_blks, 1)
    return {
        "chain": total_chain / denom,
        "tree32": total_tree32 / denom,
        "d_std": std_sum / denom,
    }


class RingBucket:
    """Epoch-shuffled non-repeating ring iterator over a sequence bucket."""

    def __init__(self, items: List[dict], rng: random.Random):
        self.items = list(items)
        self.rng = rng
        self.order: List[int] = []
        self.pos = 0

    def __bool__(self) -> bool:
        return bool(self.items)

    def next(self) -> dict:
        if self.pos >= len(self.order):
            self.order = list(range(len(self.items)))
            self.rng.shuffle(self.order)
            self.pos = 0
        item = self.items[self.order[self.pos]]
        self.pos += 1
        return item


def build_step_buckets(
    step_idx: int,
    grad_accum: int,
    buckets: Dict[str, RingBucket],
    coding_frac: float,
    rng: random.Random,
) -> List[str]:
    has_general = bool(buckets["general_onpol"] or buckets["general_offpol"])
    if not has_general:
        # Run 1 single-domain fallback (50/50 onpol/offpol)
        plan: List[str] = []
        for _ in range(grad_accum):
            if buckets["coding_onpol"] and (not buckets["coding_offpol"] or rng.random() < 0.5):
                plan.append("coding_onpol")
            else:
                plan.append("coding_offpol")
        return plan

    if grad_accum == 8 and abs(coding_frac - 0.5625) < 0.05:
        # 75% pure on-policy / 25% off-policy, 56.25% coding / 43.75% general across every 2 steps.
        if step_idx % 2 == 0:
            plan = ["coding_onpol"] * 3 + ["coding_offpol"] * 1 + ["general_onpol"] * 3 + ["general_offpol"] * 1
        else:
            plan = ["coding_onpol"] * 4 + ["coding_offpol"] * 1 + ["general_onpol"] * 2 + ["general_offpol"] * 1
    else:
        n_code = max(1, min(grad_accum - 1, round(grad_accum * coding_frac)))
        n_gen = grad_accum - n_code
        n_c_off = max(1 if n_code >= 3 else 0, round(n_code * 0.25))
        n_g_off = max(1 if n_gen >= 3 else 0, round(n_gen * 0.25))
        plan = (
            ["coding_onpol"] * (n_code - n_c_off)
            + ["coding_offpol"] * n_c_off
            + ["general_onpol"] * (n_gen - n_g_off)
            + ["general_offpol"] * n_g_off
        )

    # Fallback if any specific bucket is empty
    resolved: List[str] = []
    all_nonempty = [k for k, v in buckets.items() if v]
    for name in plan:
        if buckets[name]:
            resolved.append(name)
        else:
            alt = name.replace("onpol", "offpol") if "onpol" in name else name.replace("offpol", "onpol")
            if buckets.get(alt):
                resolved.append(alt)
            else:
                resolved.append(rng.choice(all_nonempty))
    rng.shuffle(resolved)
    return resolved


def load_assistant_checked(path: Path, device: torch.device, allow_bf16: bool = False) -> Tuple[DFlash2DraftModel, Dict[str, float] | None]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
    if "fc.weight_scale_2" in keys:
        print(f"[load] loading HF NVFP4-assistant from {path}", flush=True)
        return DFlash2DraftModel.load_from_hf_nvfp4_assistant(path, device=device)
    if "draft.fc.qdata" in keys:
        print(f"[load] loading glimmer-safetensors-v1 draft.* from {path}", flush=True)
        wpts = DFlash2DraftModel.extract_base_wpts_from_glimmer(path)
        return DFlash2DraftModel.load_from_glimmer_safetensors(path, device=device), wpts
    if allow_bf16:
        print(f"[load] WARNING: loading BF16-assistant override from {path}", flush=True)
        return DFlash2DraftModel.load_from_hf_bf16(path, device=device), None
    raise ValueError(
        f"Refusing non-NVFP4 assistant checkpoint {path}! "
        f"Use meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant or glimmer-safetensors-v1 model.safetensors "
        f"(pass --allow-bf16-assistant only if intentionally overriding)."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-lib", required=True)
    ap.add_argument("--teacher-model", required=True, help="glimmer-safetensors-v1 model.safetensors or aoti_cuda_blob.ptd")
    ap.add_argument("--nvfp4-shard0", required=True, help="HF NVFP4 model-00001-of-00005.safetensors")
    ap.add_argument("--assistant-nvfp4", required=True, help="HF NVFP4-assistant or glimmer-safetensors-v1 model.safetensors")
    ap.add_argument("--allow-bf16-assistant", action="store_true")
    ap.add_argument("--offload-mlps", type=int, default=0)
    ap.add_argument("--train-data", type=Path, required=True)
    ap.add_argument("--val-data", "--val-coding", dest="val_coding", type=Path, required=True)
    ap.add_argument("--val-general", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=420, help="Optimizer steps")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--blocks-per-seq", type=int, default=24)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-4, help="LR for LoRA/conv/norms")
    ap.add_argument("--lr-selector", type=float, default=5e-5, help="LR for CandidateSelector (weight_decay=0)")
    ap.add_argument("--l2-anchor", type=float, default=1.0, help="L2 anchor penalty on selector + conv params")
    ap.add_argument("--gamma", type=float, default=0.92, help="Positional decay for on-policy blocks")
    ap.add_argument("--gamma-offpol", type=float, default=0.72, help="Steeper positional decay for off-policy blocks")
    ap.add_argument("--coding-frac", type=float, default=0.5625)
    ap.add_argument("--ste-frac", type=float, default=0.25, help="Enable NVFP4 STE for final fraction of steps")
    ap.add_argument("--eval-every", type=int, default=60)
    ap.add_argument("--general-max-drop", type=float, default=0.15)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_seqs = torch.load(args.train_data, weights_only=False)
    val_coding = torch.load(args.val_coding, weights_only=False)
    val_general = torch.load(args.val_general, weights_only=False) if args.val_general else None

    buckets = {
        "coding_onpol": RingBucket([s for s in train_seqs if s.get("domain", "coding") == "coding" and s.get("is_onpolicy")], rng),
        "coding_offpol": RingBucket([s for s in train_seqs if s.get("domain", "coding") == "coding" and not s.get("is_onpolicy")], rng),
        "general_onpol": RingBucket([s for s in train_seqs if s.get("domain") == "general" and s.get("is_onpolicy")], rng),
        "general_offpol": RingBucket([s for s in train_seqs if s.get("domain") == "general" and not s.get("is_onpolicy")], rng),
    }
    print(
        f"[train] loaded train={len(train_seqs)} "
        f"(c_on={len(buckets['coding_onpol'].items)}, c_off={len(buckets['coding_offpol'].items)}, "
        f"g_on={len(buckets['general_onpol'].items)}, g_off={len(buckets['general_offpol'].items)}), "
        f"val_coding={len(val_coding)}, val_general={len(val_general) if val_general else 0}",
        flush=True,
    )

    teacher = GlimmerTeacher(args.engine_lib, args.teacher_model, max_ctx=4096, offload_mlps=args.offload_mlps)
    embed_w, lm_head_w = load_shared_embed_and_head(args.nvfp4_shard0, dev)
    model, base_wpts = load_assistant_checked(Path(args.assistant_nvfp4), dev, allow_bf16=args.allow_bf16_assistant)
    n_trainable = model.enable_training_lora(rank=args.lora_r, alpha=float(args.lora_r))

    # Split optimizer param groups: weight_decay=0.0 on CandidateSelector codebooks + h_proj
    # so ~190K unseen general-vocab tokens are never decayed.
    main_params: List[torch.nn.Parameter] = []
    sel_params: List[torch.nn.Parameter] = []
    anchor_pairs: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("candidate_selector."):
            sel_params.append(p)
            anchor_pairs.append((p, p.detach().to(torch.bfloat16).clone()))
        else:
            main_params.append(p)
            if "attention_conv." in name or "mlp_conv." in name:
                anchor_pairs.append((p, p.detach().to(torch.bfloat16).clone()))

    all_trainable = main_params + sel_params
    print(
        f"[train] DFlash2DraftModel ready: trainable={n_trainable/1e6:.2f}M "
        f"(main={sum(p.numel() for p in main_params)/1e6:.2f}M @ lr={args.lr:.2e}, "
        f"selector={sum(p.numel() for p in sel_params)/1e6:.2f}M @ lr={args.lr_selector:.2e} wd=0, "
        f"anchor_tensors={len(anchor_pairs)} @ l2={args.l2_anchor:.2e}, "
        f"base_wpts={len(base_wpts) if base_wpts else 0})",
        flush=True,
    )

    total_steps = args.smoke_steps if args.smoke_steps > 0 else args.steps
    warmup_steps = max(1, int(0.05 * total_steps))
    ste_start = int((1.0 - args.ste_frac) * total_steps)
    opt = torch.optim.AdamW([
        {"params": main_params, "lr": args.lr, "weight_decay": 0.01, "base_lr": args.lr},
        {"params": sel_params, "lr": args.lr_selector, "weight_decay": 0.0, "base_lr": args.lr_selector},
    ])

    def lr_mult(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def composite_score(va_c_tree: float, va_g_tree: float | None) -> float:
        return (0.6 * va_c_tree + 0.4 * va_g_tree) if va_g_tree is not None else va_c_tree

    vc0 = evaluate_val_acc(model, teacher, embed_w, lm_head_w, val_coding, blocks_per_seq=8, max_seqs=40)
    vg0 = (
        evaluate_val_acc(model, teacher, embed_w, lm_head_w, val_general, blocks_per_seq=8, max_seqs=40)
        if val_general
        else None
    )
    score0 = composite_score(vc0["tree32"], vg0["tree32"] if vg0 else None)
    print(
        f"[eval] step=0 "
        f"coding_chain={vc0['chain']:.4f} coding_tree32={vc0['tree32']:.4f} d_std={vc0['d_std']:.3f}"
        + (f" | general_chain={vg0['chain']:.4f} general_tree32={vg0['tree32']:.4f} d_std={vg0['d_std']:.3f}" if vg0 else "")
        + f" | score={score0:.4f}",
        flush=True,
    )
    eval_curve = [{
        "step": 0,
        "val_coding_chain": round(vc0["chain"], 4),
        "val_coding_tree32": round(vc0["tree32"], 4),
        "val_coding_d_std": round(vc0["d_std"], 3),
        "val_general_chain": round(vg0["chain"], 4) if vg0 else None,
        "val_general_tree32": round(vg0["tree32"], 4) if vg0 else None,
        "val_general_d_std": round(vg0["d_std"], 3) if vg0 else None,
        "score": round(score0, 4),
    }]
    best_score = score0
    best_coding_tree = vc0["tree32"]
    best_general_tree = vg0["tree32"] if vg0 else None
    best_step = 0
    mask_emb = embed_w[MASK_ID]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    try:
        for step in range(1, total_steps + 1):
            t_step0 = time.time()
            if step == ste_start + 1 and args.ste_frac > 0:
                model.set_ste(True)
                print(f"[train] step={step} enabled NVFP4 STE", flush=True)

            mult = lr_mult(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * mult
            opt.zero_grad(set_to_none=True)

            acc_m = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "pair": 0.0, "anchor": 0.0, "d_std": 0.0, "t_p1": 0.0}
            step_plan = build_step_buckets(step - 1, args.grad_accum, buckets, args.coding_frac, rng)
            for bname in step_plan:
                seq = buckets[bname].next()
                ids = seq["ids"]
                n = int(ids.numel())
                taps, top_vals, top_ids = teacher.extract(ids)
                blk_starts = sample_anchor_positions(n, seq["asst_ranges"], args.blocks_per_seq, rng)
                bs_t = torch.tensor(blk_starts, device=dev, dtype=torch.long)
                offs = torch.arange(BLOCK_SIZE, device=dev, dtype=torch.long).unsqueeze(0)
                ids_gpu = ids.to(dev, dtype=torch.long)
                tgt_ids = ids_gpu[bs_t.unsqueeze(1) + offs]  # [B, 16]
                t_pos = bs_t.unsqueeze(1) + torch.arange(BLOCK_SIZE - 1, device=dev, dtype=torch.long).unsqueeze(0)
                tv = top_vals[t_pos]  # [B, 15, 64]
                ti = top_ids[t_pos]   # [B, 15, 64]

                anchors = tgt_ids[:, 0]
                h_prop = model.forward_blocks(taps, embed_w[anchors], mask_emb, bs_t)
                is_onp = bool(seq["is_onpolicy"])
                loss, m = compute_losses(
                    model, h_prop, lm_head_w, tgt_ids, tv, ti,
                    is_onpolicy=is_onp,
                    gamma=(args.gamma if is_onp else args.gamma_offpol),
                )
                (loss / args.grad_accum).backward()
                for k in ("loss", "kl", "ce", "pair", "d_std", "t_p1"):
                    acc_m[k] += m[k] / args.grad_accum

            if args.l2_anchor > 0.0 and anchor_pairs:
                loss_anchor = sum((p - p0.float()).pow(2).mean() for p, p0 in anchor_pairs) * args.l2_anchor
                loss_anchor.backward()
                acc_m["anchor"] = float(loss_anchor.item())

            gn = torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            opt.step()
            step_s = time.time() - t_step0
            if step % 10 == 0 or step == 1 or step == total_steps:
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                print(
                    f"[train] step={step:4d}/{total_steps} lr={opt.param_groups[0]['lr']:.2e} "
                    f"lr_sel={opt.param_groups[1]['lr']:.2e} gn={float(gn):.2f} "
                    f"loss={acc_m['loss']:.4f} kl={acc_m['kl']:.4f} ce={acc_m['ce']:.4f} "
                    f"pair={acc_m['pair']:.4f} anch={acc_m['anchor']:.5f} "
                    f"d_std={acc_m['d_std']:.2f} t_p1={acc_m['t_p1']:.3f} "
                    f"step_s={step_s:.2f} peak_gb={peak_gb:.1f} dt={time.time()-t0:.1f}s",
                    flush=True,
                )

            if args.smoke_steps == 0 and (step % args.eval_every == 0 or step == total_steps):
                vc = evaluate_val_acc(model, teacher, embed_w, lm_head_w, val_coding, blocks_per_seq=8, max_seqs=40)
                vg = (
                    evaluate_val_acc(model, teacher, embed_w, lm_head_w, val_general, blocks_per_seq=8, max_seqs=40)
                    if val_general
                    else None
                )
                sc = composite_score(vc["tree32"], vg["tree32"] if vg else None)
                gen_ok = (vg is None) or (vg["tree32"] >= vg0["tree32"] - args.general_max_drop)
                eval_curve.append({
                    "step": step,
                    "val_coding_chain": round(vc["chain"], 4),
                    "val_coding_tree32": round(vc["tree32"], 4),
                    "val_coding_d_std": round(vc["d_std"], 3),
                    "val_general_chain": round(vg["chain"], 4) if vg else None,
                    "val_general_tree32": round(vg["tree32"], 4) if vg else None,
                    "val_general_d_std": round(vg["d_std"], 3) if vg else None,
                    "score": round(sc, 4),
                    "ste": step > ste_start,
                    "gen_ok": gen_ok,
                })
                g_str = (
                    f" | gen_chain={vg['chain']:.4f} gen_tree32={vg['tree32']:.4f} "
                    f"(d={vg['tree32']-vg0['tree32']:+.4f}, ok={gen_ok}) d_std={vg['d_std']:.2f}"
                    if vg else ""
                )
                print(
                    f"[eval] step={step:4d} code_chain={vc['chain']:.4f} code_tree32={vc['tree32']:.4f} "
                    f"(d={vc['tree32']-vc0['tree32']:+.4f}) d_std={vc['d_std']:.2f}"
                    f"{g_str} | score={sc:.4f} (best={best_score:.4f}@{best_step})",
                    flush=True,
                )
                if sc > best_score and gen_ok:
                    best_score = sc
                    best_coding_tree = vc["tree32"]
                    best_general_tree = vg["tree32"] if vg else None
                    best_step = step
                    save_packed_draft_safetensors(
                        model.export_merged_state_dict(),
                        args.out_dir / "draft_packed_best.safetensors",
                        dev,
                        base_wpts=base_wpts,
                    )

        if args.smoke_steps == 0:
            save_packed_draft_safetensors(
                model.export_merged_state_dict(),
                args.out_dir / "draft_packed_final.safetensors",
                dev,
                base_wpts=base_wpts,
            )
            if not (args.out_dir / "draft_packed_best.safetensors").exists():
                save_packed_draft_safetensors(
                    model.export_merged_state_dict(),
                    args.out_dir / "draft_packed_best.safetensors",
                    dev,
                    base_wpts=base_wpts,
                )
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        summary = {
            "assistant_source": str(args.assistant_nvfp4),
            "softcap_enabled": True,
            "output_multiplier": OUTPUT_MULTIPLIER,
            "logit_softcap": LOGIT_SOFTCAP,
            "val_coding_chain_base": round(vc0["chain"], 4),
            "val_coding_tree32_base": round(vc0["tree32"], 4),
            "val_coding_tree32_best": round(best_coding_tree, 4),
            "val_general_chain_base": round(vg0["chain"], 4) if vg0 else None,
            "val_general_tree32_base": round(vg0["tree32"], 4) if vg0 else None,
            "val_general_tree32_best": round(best_general_tree, 4) if best_general_tree is not None else None,
            "score_base": round(score0, 4),
            "score_best": round(best_score, 4),
            "best_step": best_step,
            "delta_coding_tree32": round(best_coding_tree - vc0["tree32"], 4),
            "delta_general_tree32": round(best_general_tree - vg0["tree32"], 4) if (vg0 and best_general_tree is not None) else None,
            "steps": total_steps,
            "grad_accum": args.grad_accum,
            "blocks_per_seq": args.blocks_per_seq,
            "lr": args.lr,
            "lr_selector": args.lr_selector,
            "l2_anchor": args.l2_anchor,
            "gamma": args.gamma,
            "gamma_offpol": args.gamma_offpol,
            "coding_frac": args.coding_frac,
            "peak_gb": round(peak_gb, 2),
            "elapsed_s": round(time.time() - t0, 1),
            "eval_curve": eval_curve,
        }
        (args.out_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        teacher.close()


if __name__ == "__main__":
    main()
