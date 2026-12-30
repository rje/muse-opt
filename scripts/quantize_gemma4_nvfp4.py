#!/usr/bin/env python3
"""Quantize google/gemma-4-31B-it -> ModelOpt drop-in NVFP4 (rjevans/Gemma-4-31B-IT-NVFP4).

Matches NVIDIA's ModelOpt MIXED_PRECISION layout while quantizing all attention & MLP
projections (unlike nvidia/Gemma-4-31B-IT-NVFP4 which left 14 GB of attention in BF16):
  - mlp.{gate_proj, up_proj}:       NVFP4 W4A4 (group_size=16, tied weight_scale_2 & input_scale)
  - mlp.down_proj:                  NVFP4 W4A4 (group_size=16, weight_scale_2 & input_scale)
  - self_attn.{q, k, v}_proj:       W4A16_NVFP4 (group_size=16, tied weight_scale_2; global layers have k_eq_v=True, no v_proj)
  - self_attn.o_proj:               W4A16_NVFP4
  - model.language_model.embed_tokens (tied lm_head): untouched BF16 (drop-in GenericEngine/vLLM/TRT-LLM compatible)
  - Vision tower, all RMSNorm weights (standard unshifted w!), & layer_scalar: untouched BF16/F32.

Shrinks text footprint from ~31.5 GB -> ~18.5 GB (fits 24/32 GB cards fully GPU-resident,
and dramatically reduces offload on 16 GB RTX 5080).

Pipeline:
  1. BF16 UltraChat-200k IT (64x512, assistant-only with <|channel>thought\n<channel|>) baseline + 5 greedy generations
  2. AWQ-Lite smooth scaling on 32 calib windows (absorbed into unshifted RMSNorm w and up_proj; invariance-checked!)
  3. Separate post-AWQ 16x16 per-block Hessians (H_attn_in, H_o, H_mlp_in, H_dn) on 128x512 calib windows
  4. Per-layer 16x16 Local-Hessian 4/6 + GPTQ-16
  5. Post-quant MLP input_scale recalibration (64x512)
  6. Pre-gate shard write (4 GB shards) + config.json + tokenizer + README.md + quant_report.json
  7. Eval W4A16 & W4A4 assistant-only PPL/KL/top-1 + 5 gens -> quality gate -> HfApi().upload_folder
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import quantize_glimmer10_nvfp4 as q  # noqa: E402

SRC_REPO = "google/gemma-4-31B-it"
DEFAULT_OUT_REPO = "rjevans/Gemma-4-31B-IT-NVFP4"
GROUP_SIZE = q.GROUP_SIZE
FP4_MAX = q.FP4_MAX
FP8_E4M3_MAX = q.FP8_E4M3_MAX


def log(msg: str) -> None:
    q.log(msg)


def get_gemma4_text_model(model):
    m = getattr(model, "model", model)
    lm = getattr(m, "language_model", None)
    if lm is None:
        lm = getattr(model, "language_model", m)
    return lm


def get_gemma4_layers(model):
    lm = get_gemma4_text_model(model)
    layers = getattr(lm, "layers", None)
    if layers is None:
        raise RuntimeError(f"Could not locate Gemma 4 layers on {type(lm)}")
    return layers


def build_H_blocks(x_flat: torch.Tensor, group_size: int = GROUP_SIZE) -> torch.Tensor:
    """Compute within-block 16x16 input Gram matrices H_blocks [K//16, 16, 16] on GPU."""
    # x_flat: [T, K] float32 or bf16
    t, k = x_flat.shape
    ng = k // group_size
    xg = x_flat.float().view(t, ng, group_size)
    return torch.einsum("tgi,tgj->gij", xg, xg) / max(t, 1)


def quantize_tied_group_nvfp4(
    weights: List[torch.Tensor],
    H_blocks: Optional[torch.Tensor] = None,
    use_gptq16: bool = True,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], float]:
    """Quantize a group of linear weights sharing K and one exact weight_scale_2."""
    amax = max(float(w.abs().amax().item()) for w in weights)
    s2 = q.compute_global_scale_2(amax)
    outs = []
    for w in weights:
        p, s, s2_t = q.quantize_nvfp4_tensor(
            w,
            shared_scale_2=s2,
            group_size=GROUP_SIZE,
            mse_search=True,
            H_blocks=H_blocks,
            use_gptq16=use_gptq16,
        )
        outs.append((p, s, s2_t))
    return outs, s2


def build_gemma4_modelopt_config(orig_cfg: dict) -> dict:
    cfg = dict(orig_cfg)
    tc = cfg.get("text_config", cfg)
    n_layers = int(tc["num_hidden_layers"])
    exclude = [
        "lm_head",
        "model.language_model.embed_tokens",
        "model.vision_tower*",
        "model.embed_vision*",
    ]
    cfg["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "group_size": GROUP_SIZE,
        "config_groups": {
            "mlp_w4a4": {
                "weights": {"num_bits": 4, "type": "float", "group_size": GROUP_SIZE, "dynamic": False},
                "input_activations": {"num_bits": 4, "type": "float", "group_size": GROUP_SIZE, "dynamic": False},
                "targets": [f"model.language_model.layers.{i}.mlp" for i in range(n_layers)],
            },
            "attn_w4a16": {
                "weights": {"num_bits": 4, "type": "float", "group_size": GROUP_SIZE, "dynamic": False},
                "input_activations": None,
                "targets": [f"model.language_model.layers.{i}.self_attn" for i in range(n_layers)],
            },
        },
        "ignore": exclude,
        "producer": {"name": "smiddy-quantize-gemma4", "version": "1.0"},
    }
    return cfg


def build_readme(out_repo: str, r: Dict) -> str:
    bf16 = r["bf16_eval"]
    w16 = r["w4a16_eval"]
    w4 = r["w4a4_eval"]
    return f"""---
license: apache-2.0
base_model: {SRC_REPO}
tags:
  - nvfp4
  - modelopt
  - awq
  - gptq
  - gemma4
  - quantized
  - smiddy
---

# {out_repo}

NVIDIA ModelOpt-compatible **NVFP4** (`MIXED_PRECISION`) quantization of [`{SRC_REPO}`](https://huggingface.co/{SRC_REPO}) (Apache-2.0).

Unlike partial checkpoints that leave 14 GB of attention projections in BF16, this checkpoint quantizes **all** Transformer attention and MLP projections (MLP `W4A4`, Attention `W4A16_NVFP4`) while keeping tied `embed_tokens` in BF16 for maximum accuracy and drop-in compatibility with `smiddy`, vLLM, and TensorRT-LLM, shrinking the text footprint from **~31.5 GB → ~{r['text_gb']:.2f} GB** (total with BF16 vision tower: **{r['total_bytes'] / 1e9:.2f} GB**).

## Quantization Recipe
- **Method:** {r['method']}
- **MLP (`gate_proj`, `up_proj`, `down_proj`):** `NVFP4` (`group_size=16`, tied `gate/up` `weight_scale_2` & `input_scale`).
- **Attention (`q_proj`, `k_proj`, `v_proj` where present, `o_proj`):** `W4A16_NVFP4` (`group_size=16`, tied `q/k/v` or `q/k` `weight_scale_2`).
- **Tied `embed_tokens` (used as `lm_head`), vision tower, all RMSNorm weights, and `layer_scalar`:** untouched BF16/FP32.
- **Calibration:** {r['num_calib']} × {r['seq_len']} sequences (`{r.get('calib_dataset', 'HuggingFaceH4/ultrachat_200k (train_sft, Gemma 4 IT template)')}`).

## Verification (Held-Out `{r.get('eval_dataset', 'HuggingFaceH4/ultrachat_200k (test_sft, Gemma 4 IT template, assistant-only)')}`, {bf16['eval_tokens']:,} assistant tokens)

| Precision Mode | Assistant PPL | Delta vs BF16 | Mean KL vs BF16 | Top-1 Agreement |
| :--- | ---: | ---: | ---: | ---: |
| **BF16 (reference)** | {bf16['heldout_asst_ppl']:.5f} | — | — | — |
| **W4A16 (RTX 30xx/40xx weights)** | {w16['heldout_asst_ppl']:.5f} | {r['w4a16_delta_pct']:+.2f}% | {w16.get('mean_kl_vs_bf16', 0):.6f} | {w16.get('top1_agreement_vs_bf16', 0):.5f} |
| **W4A4 MLP + W4A16 Attn (RTX 50xx)** | {w4['heldout_asst_ppl']:.5f} | {r['w4a4_delta_pct']:+.2f}% | {w4.get('mean_kl_vs_bf16', 0):.6f} | {w4.get('top1_agreement_vs_bf16', 0):.5f} |

Minimum per-tensor weight cosine similarity: `{r['min_weight_cosine_sim']:.6f}` (`{r['min_weight_cosine_layer']}`).
Post-AWQ BF16 invariance ratio: `{r.get('post_awq_invariance_ratio', 1.0):.5f}`.

Produced with `scripts/quantize_gemma4_nvfp4.py` from [`rje/smiddy`](https://github.com/rje/smiddy).

## License & Attribution
Original model weights © Google (`{SRC_REPO}`), licensed under **Apache-2.0**.
"""


def run_self_test() -> None:
    log("Running Gemma 4 NVFP4 self-tests...")
    q.run_self_test()
    torch.manual_seed(42)
    # Tied group quantization produces bit-identical weight_scale_2
    ws = [torch.randn(128, 256) * 0.1, torch.randn(64, 256) * 0.2, torch.randn(64, 256) * 0.05]
    x = torch.randn(128, 256) * 0.5
    hb = build_H_blocks(x)
    outs, s2 = quantize_tied_group_nvfp4(ws, H_blocks=hb, use_gptq16=True)
    for idx, (p, s, s2_t) in enumerate(outs):
        assert s2_t.item() == outs[0][2].item(), f"s2 mismatch on tensor {idx}"
        dq = q.dequantize_nvfp4_tensor(p, s, s2_t, out_dtype=torch.float32)
        cos = q.cosine_sim(ws[idx], dq)
        assert cos > 0.99, f"low cosine {cos} on tensor {idx}"
    # ModelOpt config check
    cfg = build_gemma4_modelopt_config({"text_config": {"num_hidden_layers": 2}})
    assert cfg["quantization_config"]["quant_method"] == "modelopt"
    assert len(cfg["quantization_config"]["config_groups"]["mlp_w4a4"]["targets"]) == 2
    assert len(cfg["quantization_config"]["config_groups"]["attn_w4a16"]["targets"]) == 2
    assert "model.language_model.embed_tokens" in cfg["quantization_config"]["ignore"]
    log("GEMMA 4 SELF-TESTS PASSED.")


def run_qad_layer(
    layer: nn.Module,
    x_train: List[torch.Tensor],
    y_train: List[torch.Tensor],
    x_val: List[torch.Tensor],
    y_val: List[torch.Tensor],
    kwargs_list: List[dict],
    H_in: torch.Tensor,
    H_mid: torch.Tensor,
    H_down: torch.Tensor,
    steps: int,
    lr_start: float = 1e-5,
    lr_end: float = 1e-6,
    device: str = "cuda:0",
) -> Tuple[bool, float, float, Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], Dict[str, float]]:
    """Run validation-guarded 1-epoch block-wise QAD on one Gemma 4 decoder layer."""
    attn = layer.self_attn
    mlp = layer.mlp
    has_v = hasattr(attn, "v_proj") and attn.v_proj is not None

    qkv_mods = [attn.q_proj, attn.k_proj] + ([attn.v_proj] if has_v else [])
    qkv_names = ["q_proj", "k_proj"] + (["v_proj"] if has_v else [])
    gu_mods = [mlp.gate_proj, mlp.up_proj]
    gu_names = ["gate_proj", "up_proj"]

    # Snapshot original BF16 weights on CPU
    orig_w = {
        **{n: m.weight.detach().to(torch.bfloat16).cpu().clone() for n, m in zip(qkv_names, qkv_mods)},
        "o_proj": attn.o_proj.weight.detach().to(torch.bfloat16).cpu().clone(),
        **{n: m.weight.detach().to(torch.bfloat16).cpu().clone() for n, m in zip(gu_names, gu_mods)},
        "down_proj": mlp.down_proj.weight.detach().to(torch.bfloat16).cpu().clone(),
    }

    def snap_quant(use_gptq: bool = True):
        quants: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            qkv_ws = [m.weight.detach() for m in qkv_mods]
            qkv_out, _ = quantize_tied_group_nvfp4(qkv_ws, H_blocks=H_in, use_gptq16=use_gptq)
            for n, o in zip(qkv_names, qkv_out):
                quants[n] = o
            quants["o_proj"] = q.quantize_nvfp4_tensor(
                attn.o_proj.weight.detach(), mse_search=True, H_blocks=H_mid, use_gptq16=use_gptq
            )
            gu_ws = [m.weight.detach() for m in gu_mods]
            gu_out, _ = quantize_tied_group_nvfp4(gu_ws, H_blocks=H_in, use_gptq16=use_gptq)
            for n, o in zip(gu_names, gu_out):
                quants[n] = o
            quants["down_proj"] = q.quantize_nvfp4_tensor(
                mlp.down_proj.weight.detach(), mse_search=True, H_blocks=H_down, use_gptq16=use_gptq
            )
        return quants

    def apply_quants(quants, input_scales: Optional[Dict[str, float]] = None):
        with torch.no_grad():
            for n, m in list(zip(qkv_names, qkv_mods)) + [("o_proj", attn.o_proj)] + list(zip(gu_names, gu_mods)) + [("down_proj", mlp.down_proj)]:
                p, s, s2 = quants[n]
                m.weight.copy_(q.dequantize_nvfp4_tensor(p, s, s2, out_dtype=m.weight.dtype))
        _ = input_scales

    @torch.no_grad()
    def eval_mse(quants) -> float:
        apply_quants(quants)
        tot = 0.0
        for idx, (xv, yv) in enumerate(zip(x_val, y_val)):
            out = layer(xv.to(device), **kwargs_list[len(x_train) + idx])
            if isinstance(out, tuple):
                out = out[0]
            tot += float(F.mse_loss(out.float(), yv.to(device, dtype=torch.float32)).item())
        return tot / max(len(x_val), 1)

    base_q = snap_quant(use_gptq=True)
    base_val_mse = eval_mse(base_q)

    # Restore BF16 weights for FP32 STE QAD fine-tuning
    with torch.no_grad():
        for n, m in list(zip(qkv_names, qkv_mods)) + [("o_proj", attn.o_proj)] + list(zip(gu_names, gu_mods)) + [("down_proj", mlp.down_proj)]:
            m.weight.copy_(orig_w[n].to(device, dtype=m.weight.dtype))

    if steps <= 0 or not x_train:
        return False, base_val_mse, base_val_mse, base_q, {}

    # Light QAD on MLP + attn projections using STE fake-quantized forward
    params = []
    masters = []
    all_mods = list(zip(qkv_names, qkv_mods)) + [("o_proj", attn.o_proj)] + list(zip(gu_names, gu_mods)) + [("down_proj", mlp.down_proj)]
    for _, m in all_mods:
        m.weight.requires_grad_(True)
        params.append(m.weight)
        masters.append(m.weight.detach().float().clone())

    opt = torch.optim.AdamW(params, lr=lr_start, weight_decay=0.0)
    lut = q.fp4_lut(torch.device(device))
    for step in range(steps):
        idx = step % len(x_train)
        frac = step / max(steps - 1, 1)
        lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        # Apply STE-rounded weights
        with torch.no_grad():
            for (_, m), mw in zip(all_mods, masters):
                p, s, s2 = q.quantize_nvfp4_tensor(mw, mse_search=False)
                m.weight.copy_(q.dequantize_nvfp4_tensor(p, s, s2, out_dtype=m.weight.dtype))
        out = layer(x_train[idx].to(device), **kwargs_list[idx])
        if isinstance(out, tuple):
            out = out[0]
        loss = F.mse_loss(out.float(), y_train[idx].to(device, dtype=torch.float32))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        # Transfer grads to FP32 masters
        with torch.no_grad():
            for m, mw in zip([mm for _, mm in all_mods], masters):
                if m.weight.grad is not None:
                    mw -= lr * m.weight.grad.float().clamp(-0.05, 0.05)
                    m.weight.grad = None
        del out, loss

    with torch.no_grad():
        for (_, m), mw in zip(all_mods, masters):
            m.weight.requires_grad_(False)
            m.weight.copy_(mw.to(m.weight.dtype))

    qad_q = snap_quant(use_gptq=True)
    qad_val_mse = eval_mse(qad_q)
    accepted = qad_val_mse < base_val_mse
    if not accepted:
        apply_quants(base_q)
        final_q = base_q
    else:
        final_q = qad_q

    del params, masters, opt, orig_w
    gc.collect()
    torch.cuda.empty_cache()
    return accepted, base_val_mse, qad_val_mse, final_q, {}


def build_gemma4_it_calib_and_eval(
    tokenizer,
    num_calib: int = 128,
    num_eval: int = 64,
    seq_len: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str, str]:
    """Stream HuggingFaceH4/ultrachat_200k using Gemma 4 IT's exact generation prompt template.

    Guarantees `<bos><|turn>user\\n...<turn|>\\n<|turn>model\\n<|channel>thought\\n<channel|>`
    before every assistant response, and returns boolean assistant-only loss masks.
    """
    from datasets import load_dataset

    bos = int(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else None
    turn_end = tokenizer.convert_tokens_to_ids("<turn|>")

    def _collect(split: str, n_win: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=split, streaming=True)
        wins: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        max_prompt = seq_len - 128
        for row in ds:
            msgs = row.get("messages") or []
            if len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
                continue
            try:
                p_txt = tokenizer.apply_chat_template([msgs[0]], tokenize=False, add_generation_prompt=True)
            except Exception:
                continue
            p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
            if bos is not None and (not p_ids or p_ids[0] != bos):
                p_ids = [bos] + p_ids
            a_ids = tokenizer(msgs[1]["content"], add_special_tokens=False)["input_ids"]
            if turn_end is not None:
                a_ids = a_ids + [int(turn_end)]
            if len(p_ids) > max_prompt or (len(p_ids) + len(a_ids)) < seq_len:
                continue
            full = (p_ids + a_ids)[:seq_len]
            m = torch.zeros(seq_len - 1, dtype=torch.bool)
            m[len(p_ids) - 1 :] = True
            wins.append(torch.tensor(full, dtype=torch.long))
            masks.append(m)
            if len(wins) >= n_win:
                break
        if len(wins) < n_win:
            raise RuntimeError(f"Insufficient Gemma 4 IT windows in {split}: {len(wins)} < {n_win}")
        return torch.stack(wins, dim=0), torch.stack(masks, dim=0)

    log(f"Streaming HuggingFaceH4/ultrachat_200k test_sft ({num_eval} x {seq_len}, Gemma 4 IT template)...")
    eval_tokens, eval_masks = _collect("test_sft", num_eval)
    log(f"Streaming HuggingFaceH4/ultrachat_200k train_sft ({num_calib} x {seq_len}, Gemma 4 IT template)...")
    calib_tokens, _ = _collect("train_sft", num_calib)
    return (
        calib_tokens,
        eval_tokens,
        eval_masks,
        "HuggingFaceH4/ultrachat_200k (train_sft, Gemma 4 IT template)",
        "HuggingFaceH4/ultrachat_200k (test_sft, Gemma 4 IT template, assistant-only)",
    )


@torch.inference_mode()
def evaluate_gemma4_it(
    model,
    tokenizer,
    eval_tokens: torch.Tensor,
    eval_masks: torch.Tensor,
    kl_windows: int = 16,
    ref_logprobs: Optional[List[torch.Tensor]] = None,
    run_generations: bool = True,
    device: str = "cuda:0",
    label: str = "model",
) -> Dict:
    """Measure held-out assistant-only PPL, KL/top-1 vs BF16, and Gemma 4 IT greedy generations."""
    t0 = time.time()
    n_win = eval_tokens.shape[0]
    total_nll = 0.0
    total_toks = 0
    captured_logprobs: List[torch.Tensor] = []
    kl_sum = 0.0
    kl_count = 0
    top1_match = 0

    for i in range(n_win):
        ids = eval_tokens[i : i + 1].to(device, non_blocking=True)
        am = eval_masks[i].to(device, non_blocking=True)
        logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
        lbl = ids[0, 1:]
        asst_logits = logits[am]
        asst_lbl = lbl[am]
        loss = F.cross_entropy(asst_logits, asst_lbl, reduction="sum")
        total_nll += float(loss.item())
        total_toks += int(asst_lbl.numel())

        if i < kl_windows:
            lp = F.log_softmax(asst_logits, dim=-1)
            if ref_logprobs is None:
                captured_logprobs.append(lp.to(torch.bfloat16).cpu())
            else:
                ref_lp = ref_logprobs[i].to(device, dtype=torch.float32)
                ref_p = ref_lp.exp()
                kl = (ref_p * (ref_lp - lp)).sum(dim=-1)
                kl_sum += float(kl.sum().item())
                kl_count += int(kl.numel())
                top1_match += int((ref_lp.argmax(dim=-1) == lp.argmax(dim=-1)).sum().item())

        if (i + 1) % 16 == 0 or i + 1 == n_win:
            cur_ppl = math.exp(total_nll / max(total_toks, 1))
            log(f"  [{label}] eval {i+1}/{n_win}: asst_ppl={cur_ppl:.4f}")

    ppl = math.exp(total_nll / max(total_toks, 1))

    generations: List[Dict[str, str]] = []
    bos = int(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else None
    if run_generations:
        for p_idx, prompt in enumerate(q.EVAL_PROMPTS):
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = tokenizer(formatted, add_special_tokens=False, return_tensors="pt")
            if bos is not None and (enc["input_ids"].shape[1] == 0 or int(enc["input_ids"][0, 0].item()) != bos):
                bos_t = torch.full((enc["input_ids"].shape[0], 1), bos, dtype=enc["input_ids"].dtype)
                enc["input_ids"] = torch.cat([bos_t, enc["input_ids"]], dim=1)
                if "attention_mask" in enc:
                    enc["attention_mask"] = torch.cat([torch.ones((enc["attention_mask"].shape[0], 1), dtype=enc["attention_mask"].dtype), enc["attention_mask"]], dim=1)
            enc = {k: v.to(device) for k, v in enc.items()}
            gen_ids = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )
            new_ids = gen_ids[0, enc["input_ids"].shape[1] :]
            text = tokenizer.decode(new_ids, skip_special_tokens=True)
            generations.append({"prompt": prompt, "output": text})
            log(f"  [{label}] gen[{p_idx}]: {text[:120].replace(chr(10), ' ')}")

    res: Dict = {
        "label": label,
        "heldout_asst_ppl": round(ppl, 5),
        "heldout_asst_nll": round(total_nll / max(total_toks, 1), 6),
        "eval_tokens": total_toks,
        "eval_seconds": round(time.time() - t0, 2),
        "generations": generations,
    }
    if ref_logprobs is not None and kl_count > 0:
        res["mean_kl_vs_bf16"] = round(kl_sum / kl_count, 6)
        res["top1_agreement_vs_bf16"] = round(top1_match / kl_count, 5)
        res["kl_positions"] = kl_count
    if ref_logprobs is None:
        res["_ref_logprobs"] = captured_logprobs
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--src-repo", default=SRC_REPO)
    ap.add_argument("--out-repo", default=DEFAULT_OUT_REPO)
    ap.add_argument("--work-dir", type=Path, default=Path("/root/gemma4_work"))
    ap.add_argument("--num-calib", type=int, default=128)
    ap.add_argument("--num-eval", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--awq-wins", type=int, default=32)
    ap.add_argument("--qad-steps", type=int, default=0)
    ap.add_argument("--qad-wins", type=int, default=24)
    ap.add_argument("--max-w4a16-degrade-pct", type=float, default=3.0)
    ap.add_argument("--max-w4a4-degrade-pct", type=float, default=4.5)
    ap.add_argument("--max-w4a16-kl", type=float, default=0.05)
    ap.add_argument("--max-w4a4-kl", type=float, default=0.08)
    ap.add_argument("--min-w4a16-top1", type=float, default=0.90)
    ap.add_argument("--min-w4a4-top1", type=float, default=0.88)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--report-out", type=Path, default=Path("/root/quant_report_gemma4.json"))
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    t_start = time.time()
    out_dir = args.work_dir / args.out_repo.split("/")[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    log(f"=== GEMMA 4 31B NVFP4: {args.src_repo} -> {args.out_repo} ===")
    tokenizer = AutoTokenizer.from_pretrained(args.src_repo, trust_remote_code=True)
    calib_tokens, eval_tokens, eval_masks, calib_dataset, eval_dataset = build_gemma4_it_calib_and_eval(
        tokenizer, num_calib=args.num_calib, num_eval=args.num_eval, seq_len=args.seq_len
    )
    log(
        f"  Tokens ready: calib={tuple(calib_tokens.shape)} eval={tuple(eval_tokens.shape)} "
        f"asst_eval_toks={int(eval_masks.sum().item())}"
    )

    log("Loading google/gemma-4-31B-it in BF16 on cuda:0...")
    model = AutoModelForImageTextToText.from_pretrained(
        args.src_repo,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model.eval()
    layers = get_gemma4_layers(model)
    n_layers = len(layers)
    lm = get_gemma4_text_model(model)

    # Sanity-check unshifted RMSNorm convention
    ln0_mean = float(layers[0].input_layernorm.weight.float().mean().item())
    log(f"  Loaded {n_layers} layers; L0 input_layernorm.mean={ln0_mean:.4f} (expect unshifted > 0.5)")
    if ln0_mean < 0.2:
        raise RuntimeError(f"Unexpected centered RMSNorm mean={ln0_mean:.4f} on Gemma 4!")

    # Step 1: BF16 baseline eval (assistant-only)
    log(f"Evaluating BF16 baseline on {eval_dataset}...")
    bf16_eval = evaluate_gemma4_it(
        model, tokenizer, eval_tokens, eval_masks, kl_windows=16,
        run_generations=True, device=device, label="BF16",
    )
    ref_logprobs = bf16_eval.pop("_ref_logprobs")

    @torch.inference_mode()
    def _eval_inv_ppl() -> float:
        nll = 0.0
        toks = 0
        for i in range(min(4, eval_tokens.shape[0])):
            ids = eval_tokens[i : i + 1].to(device)
            am = eval_masks[i].to(device)
            logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
            nll += float(F.cross_entropy(logits[am], ids[0, 1:][am], reduction="sum").item())
            toks += int(am.sum().item())
        return math.exp(nll / max(toks, 1))

    bf16_inv_ppl = _eval_inv_ppl()
    log(f"BF16 Held-Out Asst PPL = {bf16_eval['heldout_asst_ppl']:.5f} (win0..3={bf16_inv_ppl:.4f})")

    # Step 2A: AWQ-Lite smooth scaling FIRST on min(32, num_calib) windows
    n_awq = min(args.awq_wins, args.num_calib)
    log(f"Step 2A: Collecting AWQ-Lite activation stats ({n_awq} x {args.seq_len})...")
    amax_attn: List[Optional[torch.Tensor]] = [None] * n_layers
    amax_mlp: List[Optional[torch.Tensor]] = [None] * n_layers
    amax_dn: List[Optional[torch.Tensor]] = [None] * n_layers
    awq_in_samples: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    awq_mlp_samples: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    awq_dn_samples: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]

    def make_awq_hook(li: int, kind: str):
        def _hook(_mod, inp, _out):
            x = inp[0].detach()
            xf = x.view(-1, x.shape[-1])
            cur_max = xf.abs().amax(dim=0).float()
            arr = amax_attn if kind == "in" else (amax_mlp if kind == "gu" else amax_dn)
            arr[li] = cur_max if arr[li] is None else torch.maximum(arr[li], cur_max)
            slist = awq_in_samples if kind == "in" else (awq_mlp_samples if kind == "gu" else awq_dn_samples)
            if len(slist[li]) < 4:
                step = max(1, xf.shape[0] // 64)
                slist[li].append(xf[::step][:64].to(torch.bfloat16).cpu())
        return _hook

    ahooks = []
    for li, layer in enumerate(layers):
        ahooks.append(layer.self_attn.q_proj.register_forward_hook(make_awq_hook(li, "in")))
        ahooks.append(layer.mlp.gate_proj.register_forward_hook(make_awq_hook(li, "gu")))
        ahooks.append(layer.mlp.down_proj.register_forward_hook(make_awq_hook(li, "dn")))
    with torch.no_grad():
        for i in range(n_awq):
            _ = model(input_ids=calib_tokens[i : i + 1].to(device, non_blocking=True), use_cache=False)
    for h in ahooks:
        h.remove()

    log("Applying AWQ-Lite smooth scaling via find_best_smooth_scale (clamp=[0.25, 4.0])...")
    awq_applied = {"attn": 0, "gu": 0, "dn": 0}
    with torch.no_grad():
        for li, layer in enumerate(layers):
            attn = layer.self_attn
            mlp = layer.mlp
            has_v = hasattr(attn, "v_proj") and attn.v_proj is not None
            qkv_mods = [attn.q_proj, attn.k_proj] + ([attn.v_proj] if has_v else [])
            if awq_in_samples[li] and amax_attn[li] is not None:
                xin = torch.cat(awq_in_samples[li], dim=0).to(device)
                s_attn, a_attn, _ = q.find_best_smooth_scale(
                    [m.weight.detach() for m in qkv_mods], amax_attn[li], xin,
                    quant_act=False, clamp_min=0.25, clamp_max=4.0,
                )
                if a_attn > 0.0:
                    layer.input_layernorm.weight.copy_((layer.input_layernorm.weight.float() / s_attn).to(torch.bfloat16))
                    for m in qkv_mods:
                        m.weight.copy_((m.weight.float() * s_attn.unsqueeze(0)).to(torch.bfloat16))
                    awq_applied["attn"] += 1
            if awq_mlp_samples[li] and amax_mlp[li] is not None:
                xgu = torch.cat(awq_mlp_samples[li], dim=0).to(device)
                s_gu, a_gu, _ = q.find_best_smooth_scale(
                    [mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()], amax_mlp[li], xgu,
                    quant_act=True, clamp_min=0.25, clamp_max=4.0,
                )
                if a_gu > 0.0:
                    layer.pre_feedforward_layernorm.weight.copy_((layer.pre_feedforward_layernorm.weight.float() / s_gu).to(torch.bfloat16))
                    mlp.gate_proj.weight.copy_((mlp.gate_proj.weight.float() * s_gu.unsqueeze(0)).to(torch.bfloat16))
                    mlp.up_proj.weight.copy_((mlp.up_proj.weight.float() * s_gu.unsqueeze(0)).to(torch.bfloat16))
                    awq_applied["gu"] += 1
            if awq_dn_samples[li] and amax_dn[li] is not None:
                xdn = torch.cat(awq_dn_samples[li], dim=0).to(device)
                s_dn, a_dn, _ = q.find_best_smooth_scale(
                    [mlp.down_proj.weight.detach()], amax_dn[li], xdn,
                    quant_act=True, clamp_min=0.25, clamp_max=4.0,
                )
                if a_dn > 0.0:
                    mlp.up_proj.weight.copy_((mlp.up_proj.weight.float() / s_dn.unsqueeze(1)).to(torch.bfloat16))
                    mlp.down_proj.weight.copy_((mlp.down_proj.weight.float() * s_dn.unsqueeze(0)).to(torch.bfloat16))
                    awq_applied["dn"] += 1
            awq_in_samples[li].clear()
            awq_mlp_samples[li].clear()
            awq_dn_samples[li].clear()
            amax_attn[li] = amax_mlp[li] = amax_dn[li] = None

    post_awq_ppl = _eval_inv_ppl()
    inv_ratio = post_awq_ppl / max(bf16_inv_ppl, 1e-6)
    log(
        f"  Post-AWQ BF16 invariance check (win0..3): PPL={post_awq_ppl:.4f} vs {bf16_inv_ppl:.4f} "
        f"(ratio={inv_ratio:.5f}, applied={awq_applied})"
    )
    if not math.isfinite(inv_ratio) or inv_ratio < 0.95 or inv_ratio > 1.05:
        raise RuntimeError(f"Post-AWQ invariance check FAILED: ratio={inv_ratio:.5f} outside [0.95, 1.05]")

    # Step 2B: Collect 4 SEPARATE post-AWQ 16x16 Hessians on full calib set
    log(f"Step 2B: Collecting 4 separate post-AWQ H_16 Hessians ({args.num_calib} x {args.seq_len})...")
    attn_in_h_sum: List[Optional[torch.Tensor]] = [None] * n_layers
    o_h_sum: List[Optional[torch.Tensor]] = [None] * n_layers
    mlp_in_h_sum: List[Optional[torch.Tensor]] = [None] * n_layers
    dn_h_sum: List[Optional[torch.Tensor]] = [None] * n_layers
    h_cnt = [0] * n_layers

    def make_h_hook(li: int, kind: str):
        def _hook(_mod, inp, _out):
            x = inp[0].detach()
            xf = x.view(-1, x.shape[-1])
            step = max(1, xf.shape[0] // 256)
            xs = xf[::step].float()
            hb = build_H_blocks(xs)
            if kind == "attn_in":
                attn_in_h_sum[li] = hb if attn_in_h_sum[li] is None else (attn_in_h_sum[li] + hb)
                h_cnt[li] += 1
            elif kind == "o":
                o_h_sum[li] = hb if o_h_sum[li] is None else (o_h_sum[li] + hb)
            elif kind == "mlp_in":
                mlp_in_h_sum[li] = hb if mlp_in_h_sum[li] is None else (mlp_in_h_sum[li] + hb)
            elif kind == "dn":
                dn_h_sum[li] = hb if dn_h_sum[li] is None else (dn_h_sum[li] + hb)
        return _hook

    hooks = []
    for li, layer in enumerate(layers):
        hooks.append(layer.self_attn.q_proj.register_forward_hook(make_h_hook(li, "attn_in")))
        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_h_hook(li, "o")))
        hooks.append(layer.mlp.gate_proj.register_forward_hook(make_h_hook(li, "mlp_in")))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_h_hook(li, "dn")))

    with torch.no_grad():
        for i in range(args.num_calib):
            ids = calib_tokens[i : i + 1].to(device, non_blocking=True)
            _ = model(input_ids=ids, use_cache=False)
            if (i + 1) % 32 == 0 or i + 1 == args.num_calib:
                log(f"  post-AWQ H_16 {i+1}/{args.num_calib}")
    for h in hooks:
        h.remove()

    # Step 3: Per-layer LH 4/6 + GPTQ-16 (tied embed_tokens kept untouched in BF16!)
    log("Keeping tied embed_tokens in BF16 (drop-in GenericEngine/vLLM/TRT-LLM compatible).")
    min_cos = 1.0
    min_cos_layer = ""
    quantized_state: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    log("Running per-layer LH 4/6 + GPTQ-16 with separate post-AWQ Hessians...")

    for li, layer in enumerate(layers):
        attn = layer.self_attn
        mlp = layer.mlp
        has_v = hasattr(attn, "v_proj") and attn.v_proj is not None
        qkv_mods = [attn.q_proj, attn.k_proj] + ([attn.v_proj] if has_v else [])
        qkv_names = ["q_proj", "k_proj"] + (["v_proj"] if has_v else [])
        gu_mods = [mlp.gate_proj, mlp.up_proj]
        gu_names = ["gate_proj", "up_proj"]
        lpfx = f"model.language_model.layers.{li}"
        cnt = max(h_cnt[li], 1)
        H_attn_in = attn_in_h_sum[li] / cnt if attn_in_h_sum[li] is not None else None
        H_o = o_h_sum[li] / cnt if o_h_sum[li] is not None else None
        H_mlp_in = mlp_in_h_sum[li] / cnt if mlp_in_h_sum[li] is not None else None
        H_dn = dn_h_sum[li] / cnt if dn_h_sum[li] is not None else None

        qkv_out, _ = quantize_tied_group_nvfp4([m.weight.detach() for m in qkv_mods], H_blocks=H_attn_in, use_gptq16=True)
        for n, m, (p, s, s2) in zip(qkv_names, qkv_mods, qkv_out):
            dq = q.dequantize_nvfp4_tensor(p, s, s2, out_dtype=torch.bfloat16)
            cs = q.cosine_sim(m.weight.detach(), dq)
            if cs < min_cos:
                min_cos, min_cos_layer = cs, f"{lpfx}.self_attn.{n}"
            quantized_state[f"{lpfx}.self_attn.{n}"] = (p.cpu(), s.cpu(), s2.cpu())
            m.weight.data.copy_(dq)

        op, os_, os2 = q.quantize_nvfp4_tensor(attn.o_proj.weight.detach(), mse_search=True, H_blocks=H_o, use_gptq16=True)
        dq = q.dequantize_nvfp4_tensor(op, os_, os2, out_dtype=torch.bfloat16)
        cs = q.cosine_sim(attn.o_proj.weight.detach(), dq)
        if cs < min_cos:
            min_cos, min_cos_layer = cs, f"{lpfx}.self_attn.o_proj"
        quantized_state[f"{lpfx}.self_attn.o_proj"] = (op.cpu(), os_.cpu(), os2.cpu())
        attn.o_proj.weight.data.copy_(dq)

        gu_out, _ = quantize_tied_group_nvfp4([m.weight.detach() for m in gu_mods], H_blocks=H_mlp_in, use_gptq16=True)
        for n, m, (p, s, s2) in zip(gu_names, gu_mods, gu_out):
            dq = q.dequantize_nvfp4_tensor(p, s, s2, out_dtype=torch.bfloat16)
            cs = q.cosine_sim(m.weight.detach(), dq)
            if cs < min_cos:
                min_cos, min_cos_layer = cs, f"{lpfx}.mlp.{n}"
            quantized_state[f"{lpfx}.mlp.{n}"] = (p.cpu(), s.cpu(), s2.cpu())
            m.weight.data.copy_(dq)

        dp, ds, ds2 = q.quantize_nvfp4_tensor(mlp.down_proj.weight.detach(), mse_search=True, H_blocks=H_dn, use_gptq16=True)
        dq = q.dequantize_nvfp4_tensor(dp, ds, ds2, out_dtype=torch.bfloat16)
        cs = q.cosine_sim(mlp.down_proj.weight.detach(), dq)
        if cs < min_cos:
            min_cos, min_cos_layer = cs, f"{lpfx}.mlp.down_proj"
        quantized_state[f"{lpfx}.mlp.down_proj"] = (dp.cpu(), ds.cpu(), ds2.cpu())
        mlp.down_proj.weight.data.copy_(dq)

        if (li + 1) % 10 == 0 or li + 1 == n_layers:
            log(f"  LH 4/6 + GPTQ-16 layer {li+1}/{n_layers} (min_cos={min_cos:.5f} @ {min_cos_layer})")

        attn_in_h_sum[li] = o_h_sum[li] = mlp_in_h_sum[li] = dn_h_sum[li] = None

    # Step 4: Re-calibrate MLP input_scale on the quantized model (64 x seq_len)
    n_recal = min(64, args.num_calib)
    log(f"Re-calibrating MLP input_scale on quantized model ({n_recal} x {args.seq_len})...")
    gu_is = [0.0] * n_layers
    dn_is = [0.0] * n_layers
    rhooks = []
    for li, layer in enumerate(layers):
        def mk(idx, arr):
            def _h(_m, inp, _o):
                a = float(inp[0].detach().abs().amax().item())
                if a > arr[idx]:
                    arr[idx] = a
            return _h
        rhooks.append(layer.mlp.gate_proj.register_forward_hook(mk(li, gu_is)))
        rhooks.append(layer.mlp.down_proj.register_forward_hook(mk(li, dn_is)))
    with torch.no_grad():
        for i in range(n_recal):
            _ = model(input_ids=calib_tokens[i : i + 1].to(device), use_cache=False)
    for h in rhooks:
        h.remove()
    gu_input_scales = [max(a / q.GLOBAL_SCALE_DIV, 1e-8) for a in gu_is]
    dn_input_scales = [max(a / q.GLOBAL_SCALE_DIV, 1e-8) for a in dn_is]

    # Step 5: Write safetensors shards BEFORE quality gate
    log("Writing ModelOpt NVFP4 safetensors shards...")
    writer = q.ShardWriter(out_dir)
    # Tied embed_tokens kept untouched in BF16
    emb_w = lm.embed_tokens.weight.detach().to(torch.bfloat16).cpu()
    writer.add("model.language_model.embed_tokens.weight", emb_w)
    norm_w = lm.norm.weight.detach().to(torch.bfloat16).cpu()
    writer.add("model.language_model.norm.weight", norm_w)
    text_bytes = emb_w.numel() * 2 + norm_w.numel() * 2

    for li, layer in enumerate(layers):
        lpfx = f"model.language_model.layers.{li}"
        for name, param in layer.state_dict().items():
            full_name = f"{lpfx}.{name}"
            base = full_name.removesuffix(".weight")
            if base in quantized_state:
                p, s, s2 = quantized_state[base]
                writer.add(f"{base}.weight", p)
                writer.add(f"{base}.weight_scale", s)
                writer.add(f"{base}.weight_scale_2", s2)
                text_bytes += p.numel() + s.numel() + 4
                if ".mlp.gate_proj" in base or ".mlp.up_proj" in base:
                    is_t = torch.tensor(gu_input_scales[li], dtype=torch.float32)
                    writer.add(f"{base}.input_scale", is_t)
                    text_bytes += 4
                elif ".mlp.down_proj" in base:
                    is_t = torch.tensor(dn_input_scales[li], dtype=torch.float32)
                    writer.add(f"{base}.input_scale", is_t)
                    text_bytes += 4
            else:
                t = param.detach().cpu()
                writer.add(full_name, t)
                text_bytes += t.numel() * t.element_size()

    # Copy untouched BF16 vision tensors (state_dict preserves persistent buffers like std_bias/std_scale)
    n_vis = 0
    m_inner = getattr(model, "model", model)
    for sub_name in ("vision_tower", "embed_vision"):
        sub = getattr(m_inner, sub_name, None)
        if sub is not None:
            for name, param in sub.state_dict().items():
                t = param.detach().cpu()
                if t.is_floating_point():
                    t = t.to(torch.bfloat16)
                writer.add(f"model.{sub_name}.{name}", t)
                n_vis += 1
    n_shards, total_bytes = writer.finalize()
    log(f"Wrote {n_shards} shards, total={total_bytes / 1e9:.2f} GB (text={text_bytes / 1e9:.2f} GB, vision_tensors={n_vis})")

    # Step 6: Evaluate W4A16 & W4A4 (assistant-only)
    log("Evaluating W4A16 (RTX 30xx/40xx mode: W4A16 Attn/MLP, BF16 Embed)...")
    w4a16_eval = evaluate_gemma4_it(
        model, tokenizer, eval_tokens, eval_masks, kl_windows=16, ref_logprobs=ref_logprobs,
        run_generations=False, device=device, label="W4A16",
    )
    w4a16_delta = 100.0 * (w4a16_eval["heldout_asst_ppl"] / bf16_eval["heldout_asst_ppl"] - 1.0)
    log(
        f"W4A16 SUMMARY: asst_ppl={w4a16_eval['heldout_asst_ppl']:.5f} ({w4a16_delta:+.2f}%), "
        f"KL={w4a16_eval.get('mean_kl_vs_bf16', 0):.6f}, top1={w4a16_eval.get('top1_agreement_vs_bf16', 0):.5f}"
    )

    log("Evaluating W4A4 (RTX 50xx mode: W4A4 MLP + W4A16 Attn, BF16 Embed)...")
    aq_hooks = []
    for li, layer in enumerate(layers):
        s_gu_t = torch.tensor(gu_input_scales[li], dtype=torch.float32, device=device)
        s_dn_t = torch.tensor(dn_input_scales[li], dtype=torch.float32, device=device)
        def mk_aq(sc_t):
            def _h(_m, inp):
                return (q.fake_quant_nvfp4_act(inp[0], sc_t),)
            return _h
        aq_hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(mk_aq(s_gu_t)))
        aq_hooks.append(layer.mlp.up_proj.register_forward_pre_hook(mk_aq(s_gu_t)))
        aq_hooks.append(layer.mlp.down_proj.register_forward_pre_hook(mk_aq(s_dn_t)))
    w4a4_eval = evaluate_gemma4_it(
        model, tokenizer, eval_tokens, eval_masks, kl_windows=16, ref_logprobs=ref_logprobs,
        run_generations=True, device=device, label="W4A4",
    )
    for h in aq_hooks:
        h.remove()
    w4a4_delta = 100.0 * (w4a4_eval["heldout_asst_ppl"] / bf16_eval["heldout_asst_ppl"] - 1.0)
    log(
        f"W4A4  SUMMARY: asst_ppl={w4a4_eval['heldout_asst_ppl']:.5f} ({w4a4_delta:+.2f}%), "
        f"KL={w4a4_eval.get('mean_kl_vs_bf16', 0):.6f}, top1={w4a4_eval.get('top1_agreement_vs_bf16', 0):.5f}"
    )

    # Copy config/tokenizer/processor metadata & write README + report BEFORE gate
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    orig_cfg = json.loads(Path(hf_hub_download(args.src_repo, "config.json")).read_text())
    (out_dir / "config.json").write_text(json.dumps(build_gemma4_modelopt_config(orig_cfg), indent=2) + "\n")
    for fname in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json", "special_tokens_map.json"):
        try:
            src = Path(hf_hub_download(args.src_repo, fname))
            (out_dir / fname).write_bytes(src.read_bytes())
        except Exception:
            pass

    report = {
        "source_repo": args.src_repo,
        "output_repo": args.out_repo,
        "method": "AWQ-Lite (find_best_smooth_scale, unshifted RMSNorm) + post-AWQ 16x16 Local-Hessian 4/6 + GPTQ-16",
        "calib_dataset": calib_dataset,
        "eval_dataset": eval_dataset,
        "num_calib": args.num_calib,
        "seq_len": args.seq_len,
        "awq_applied": awq_applied,
        "post_awq_invariance_ratio": round(inv_ratio, 6),
        "n_shards": n_shards,
        "total_bytes": total_bytes,
        "text_gb": round(text_bytes / 1e9, 2),
        "num_quantized_layers": len(quantized_state),
        "embed_tokens_dtype": "BF16",
        "num_vision_tensors_bf16": n_vis,
        "min_weight_cosine_sim": round(min_cos, 6),
        "min_weight_cosine_layer": min_cos_layer,
        "bf16_eval": bf16_eval,
        "w4a16_eval": w4a16_eval,
        "w4a16_delta_pct": round(w4a16_delta, 4),
        "w4a4_eval": w4a4_eval,
        "w4a4_delta_pct": round(w4a4_delta, 4),
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    (out_dir / "README.md").write_text(build_readme(args.out_repo, report))
    (out_dir / "quant_report.json").write_text(json.dumps(report, indent=2) + "\n")
    args.report_out.write_text(json.dumps(report, indent=2) + "\n")
    log(f"Saved pre-gate report to {args.report_out}")

    w4a16_kl = float(w4a16_eval.get("mean_kl_vs_bf16", 0.0))
    w4a4_kl = float(w4a4_eval.get("mean_kl_vs_bf16", 0.0))
    w4a16_t1 = float(w4a16_eval.get("top1_agreement_vs_bf16", 0.0))
    w4a4_t1 = float(w4a4_eval.get("top1_agreement_vs_bf16", 0.0))
    if (
        w4a16_delta > args.max_w4a16_degrade_pct
        or w4a4_delta > args.max_w4a4_degrade_pct
        or w4a16_kl > args.max_w4a16_kl
        or w4a4_kl > args.max_w4a4_kl
        or w4a16_t1 < args.min_w4a16_top1
        or w4a4_t1 < args.min_w4a4_top1
    ):
        raise RuntimeError(
            f"QUALITY GATE FAILED: "
            f"W4A16 {w4a16_delta:+.2f}% KL={w4a16_kl:.5f} top1={w4a16_t1:.4f} "
            f"(lim {args.max_w4a16_degrade_pct:.2f}% / {args.max_w4a16_kl:.3f} / >= {args.min_w4a16_top1:.2f}), "
            f"W4A4 {w4a4_delta:+.2f}% KL={w4a4_kl:.5f} top1={w4a4_t1:.4f} "
            f"(lim {args.max_w4a4_degrade_pct:.2f}% / {args.max_w4a4_kl:.3f} / >= {args.min_w4a4_top1:.2f}). Aborting upload!"
        )

    if args.upload:
        log(f"Uploading {out_dir} -> {args.out_repo} via HfApi.upload_folder...")
        api.create_repo(repo_id=args.out_repo, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=args.out_repo,
            repo_type="model",
            folder_path=str(out_dir),
            commit_message=f"Upload Gemma-4-31B-IT-NVFP4 (W4A16 {w4a16_delta:+.2f}%, W4A4 {w4a4_delta:+.2f}%)",
        )
        files = sorted(api.list_repo_files(repo_id=args.out_repo, repo_type="model"))
        log(f"Uploaded {len(files)} files to {args.out_repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
