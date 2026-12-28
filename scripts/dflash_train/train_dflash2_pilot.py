"""On-policy DFlash-2 coding drafter LoRA+Conv+Selector distillation pilot (1x H100 80 GB).

Uses `libglimmer_engine_sm90.so:glimmer_engine_extract_taps_topk` as the online quantized
target teacher (zero 665 GB hidden-state disk cache!). Trains:
- LoRA r=64, alpha=64 on all 36 draft linear projections
- Full BF16 DFlashGroupedConv (all 10 convs) + RMSNorms + CandidateSelector (~256M trainable)
- Top-64 teacher KL (exact full-vocab logsumexp) + 0.15x on-policy CE + 0.50x pairwise selector CE
- Optional NVFP4 straight-through fake-quant (STE) for the final 25% of training steps.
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
    def __init__(self, lib_path: str, model_path: str, max_ctx: int = 4096):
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
        cfg.offload_mlps = 0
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

    # Exact top-64 KL against full-vocab log_softmax(logits).
    logits_f = logits.float()
    lse = torch.logsumexp(logits_f, dim=-1, keepdim=True)  # [B, 15, 1]
    t_probs = F.softmax(top64_vals.float(), dim=-1)        # [B, 15, 64]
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

    # CandidateSelector pairwise conditional CE over top-16 unary candidates (+ target injected if missing).
    with torch.no_grad():
        top16_vals, top16_ids = torch.topk(logits_f, SEL_TOPK, dim=-1)  # [B, 15, 16]
        gold = target_ids[:, 1:].long().contiguous()  # [B, 15]
        hit = (top16_ids == gold.unsqueeze(-1))  # [B, 15, 16]
        has_hit = hit.any(dim=-1)  # [B, 15]
        cand_ids = top16_ids.clone()
        cand_ids[:, :, -1] = torch.where(has_hit, cand_ids[:, :, -1], gold)
        tgt_idx = torch.where(
            has_hit,
            hit.float().argmax(dim=-1),
            torch.full((B, L15), SEL_TOPK - 1, device=dev, dtype=torch.long),
        )
    cand_unary = torch.gather(logits_f, dim=-1, index=cand_ids)  # [B, 15, 16] (differentiable!)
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
    }


@torch.no_grad()
def evaluate_val_acc(
    model: DFlash2DraftModel,
    teacher: GlimmerTeacher,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    val_seqs: List[dict],
    blocks_per_seq: int = 8,
    max_seqs: int = 40,
) -> float:
    was_training = model.training
    model.eval()
    rng = random.Random(12345)
    total_acc = 0.0
    total_blks = 0
    mask_emb = embed_w[MASK_ID]

    for seq in val_seqs[:max_seqs]:
        ids = seq["ids"]
        n = int(ids.numel())
        taps, _, top64_ids = teacher.extract(ids)
        t_argmax = top64_ids[:, 0].long()  # [n]: target prediction at pos p is for token p+1
        blk_starts = sample_anchor_positions(n, seq["asst_ranges"], blocks_per_seq, rng)
        if not blk_starts:
            continue
        bs_t = torch.tensor(blk_starts, device=embed_w.device, dtype=torch.long)
        anchors = ids[bs_t.cpu()].to(embed_w.device, dtype=torch.long)
        h_prop = model.forward_blocks(taps, embed_w[anchors], mask_emb, bs_t)  # [B, 15, D]
        unary = F.linear(h_prop.reshape(-1, D), lm_head_w).view(len(blk_starts), 15, VOCAB_SIZE)
        chain = model.candidate_selector.select_chain_greedy(unary, h_prop, anchors)  # [B, 16]

        for bi, p0 in enumerate(blk_starts):
            acc = 1  # anchor always accepted; count verified draft prefix matching target argmax
            for s in range(15):
                pred_tok = int(chain[bi, s + 1].item())
                tgt_tok = int(t_argmax[p0 + s].item())
                if pred_tok == tgt_tok:
                    acc += 1
                else:
                    break
            total_acc += acc
            total_blks += 1

    if was_training:
        model.train()
    return total_acc / max(total_blks, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-lib", required=True)
    ap.add_argument("--teacher-model", required=True, help="glimmer-safetensors-v1 model.safetensors")
    ap.add_argument("--nvfp4-shard0", required=True, help="HF NVFP4 model-00001-of-00005.safetensors")
    ap.add_argument("--assistant-bf16", required=True, help="HF BF16 assistant model.safetensors")
    ap.add_argument("--train-data", type=Path, required=True)
    ap.add_argument("--val-data", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=200, help="Optimizer steps")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--blocks-per-seq", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ste-frac", type=float, default=0.25, help="Enable NVFP4 STE for final fraction of steps")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_seqs = torch.load(args.train_data, weights_only=False)
    val_seqs = torch.load(args.val_data, weights_only=False)
    onpol = [s for s in train_seqs if s.get("is_onpolicy")]
    offpol = [s for s in train_seqs if not s.get("is_onpolicy")]
    print(f"[train] loaded train={len(train_seqs)} (onpol={len(onpol)}, swesmith={len(offpol)}), val={len(val_seqs)}", flush=True)

    teacher = GlimmerTeacher(args.engine_lib, args.teacher_model, max_ctx=4096)
    embed_w, lm_head_w = load_shared_embed_and_head(args.nvfp4_shard0, dev)
    model = DFlash2DraftModel.load_from_hf_bf16(args.assistant_bf16, device=dev)
    n_trainable = model.enable_training_lora(rank=args.lora_r, alpha=float(args.lora_r))
    print(f"[train] DFlash2DraftModel ready: trainable_params={n_trainable/1e6:.2f}M", flush=True)

    total_steps = args.smoke_steps if args.smoke_steps > 0 else args.steps
    warmup_steps = max(1, int(0.05 * total_steps))
    ste_start = int((1.0 - args.ste_frac) * total_steps)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    def lr_for(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    val0 = evaluate_val_acc(model, teacher, embed_w, lm_head_w, val_seqs, blocks_per_seq=8, max_seqs=40)
    print(f"[eval] step=0 val_acc={val0:.4f}", flush=True)
    eval_curve = [{"step": 0, "val_acc": round(val0, 4)}]
    best_acc = val0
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

            cur_lr = lr_for(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)

            acc_m = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "pair": 0.0}
            for _ in range(args.grad_accum):
                # 50/50 sampling between pure on-policy Glimmer rollouts and SWE-smith contexts.
                if onpol and (not offpol or rng.random() < 0.5):
                    seq = rng.choice(onpol)
                else:
                    seq = rng.choice(offpol)
                ids = seq["ids"]
                n = int(ids.numel())
                taps, top_vals, top_ids = teacher.extract(ids)
                blk_starts = sample_anchor_positions(n, seq["asst_ranges"], args.blocks_per_seq, rng)
                bs_t = torch.tensor(blk_starts, device=dev, dtype=torch.long)
                # target_ids[b, k] = ids[blk_starts[b] + k] for k=0..15
                offs = torch.arange(BLOCK_SIZE, device=dev, dtype=torch.long).unsqueeze(0)
                ids_gpu = ids.to(dev, dtype=torch.long)
                tgt_ids = ids_gpu[bs_t.unsqueeze(1) + offs]  # [B, 16]
                # top64 predictions at positions P_b .. P_b+14 predict P_b+1 .. P_b+15
                t_pos = bs_t.unsqueeze(1) + torch.arange(BLOCK_SIZE - 1, device=dev, dtype=torch.long).unsqueeze(0)
                tv = top_vals[t_pos]  # [B, 15, 64]
                ti = top_ids[t_pos]   # [B, 15, 64]

                anchors = tgt_ids[:, 0]
                h_prop = model.forward_blocks(taps, embed_w[anchors], mask_emb, bs_t)
                loss, m = compute_losses(model, h_prop, lm_head_w, tgt_ids, tv, ti, is_onpolicy=bool(seq["is_onpolicy"]))
                (loss / args.grad_accum).backward()
                for k in acc_m:
                    acc_m[k] += m[k] / args.grad_accum

            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            step_s = time.time() - t_step0
            if step % 10 == 0 or step == 1 or step == total_steps:
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                print(
                    f"[train] step={step:4d}/{total_steps} lr={cur_lr:.2e} gn={float(gn):.2f} "
                    f"loss={acc_m['loss']:.4f} kl={acc_m['kl']:.4f} ce={acc_m['ce']:.4f} pair={acc_m['pair']:.4f} "
                    f"step_s={step_s:.2f} peak_gb={peak_gb:.1f} dt={time.time()-t0:.1f}s",
                    flush=True,
                )

            if args.smoke_steps == 0 and (step % args.eval_every == 0 or step == total_steps):
                va = evaluate_val_acc(model, teacher, embed_w, lm_head_w, val_seqs, blocks_per_seq=8, max_seqs=40)
                eval_curve.append({"step": step, "val_acc": round(va, 4), "ste": step > ste_start})
                print(f"[eval] step={step:4d} val_acc={va:.4f} (best={best_acc:.4f}@{best_step}, delta={va-val0:+.4f})", flush=True)
                if va > best_acc:
                    best_acc = va
                    best_step = step
                    save_packed_draft_safetensors(
                        model.export_merged_state_dict(),
                        args.out_dir / "draft_packed_best.safetensors",
                        dev,
                    )

        # Always save final packed checkpoint if smoke_steps == 0
        if args.smoke_steps == 0:
            save_packed_draft_safetensors(
                model.export_merged_state_dict(),
                args.out_dir / "draft_packed_final.safetensors",
                dev,
            )
            if not (args.out_dir / "draft_packed_best.safetensors").exists():
                save_packed_draft_safetensors(
                    model.export_merged_state_dict(),
                    args.out_dir / "draft_packed_best.safetensors",
                    dev,
                )
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        summary = {
            "val_acc_base": round(val0, 4),
            "val_acc_best": round(best_acc, 4),
            "best_step": best_step,
            "delta": round(best_acc - val0, 4),
            "steps": total_steps,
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
