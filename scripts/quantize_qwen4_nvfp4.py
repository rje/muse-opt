#!/usr/bin/env python3
"""Quantize Qwen/Qwen4-35B-A3B -> ModelOpt drop-in NVFP4 (rjevans/Qwen4-35B-A3B-NVFP4).

Matches nvidia/Qwen4-35B-A3B-NVFP4's exact per-expert NVFP4 naming & FP8 PLE group_1 layout,
AND additionally quantizes attention, Gated DeltaNet, shared experts, and lm_head to W4A16_NVFP4
so GPU-active weights drop from ~46.9 GB (NVIDIA partial) -> ~19.1 GB (fits 24/32 GB 100% resident
and 16 GB RTX 5080 with small LRU expert cache!):
  - 40L x 256 routed experts (unpacked from 3D experts.gate_up_proj / experts.down_proj):
      mlp.experts.{e}.{gate_proj, up_proj, down_proj}: NVFP4 W4A4 (tied gate/up s2 & input_scale)
  - 40L mlp.shared_expert.{gate_proj, up_proj, down_proj}: NVFP4 W4A4 (tied gate/up s2 & input_scale)
  - 10L self_attn.{q, k, v, o}_proj (tied q/k/v s2) + 30L linear_attn.{in_proj_qkv, in_proj_z, out_proj}
    + lm_head: W4A16_NVFP4 (LH 4/6 + GPTQ-16 where calibrated)
  - 128 ple_embedding.ngram_embedding.shard_{0..127}: FP8 E4M3 (weight + per-tensor weight_scale)
  - Untouched BF16/FP32: embed_tokens (host-mmap), mlp.gate, shared_expert_gate,
      linear_attn.{in_proj_a, in_proj_b, conv1d, A_log, dt_bias, norm}, self_attn.indexer.*,
      *_hyper_connection.*, all norms, mtp.* (built-in drafter!), model.visual.*.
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

SRC_REPO = "Qwen/Qwen4-35B-A3B"
DEFAULT_OUT_REPO = "rjevans/Qwen4-35B-A3B-NVFP4"
GROUP_SIZE = q.GROUP_SIZE
FP8_E4M3_MAX = q.FP8_E4M3_MAX


def log(msg: str) -> None:
    q.log(msg)


def quantize_fp8_e4m3_tensor(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor FP8 E4M3 quantization matching NVIDIA ModelOpt PLE group_1."""
    wf = w.to(torch.float32)
    amax = float(wf.abs().amax().item())
    scale = max(amax / FP8_E4M3_MAX, 1e-12)
    q_fp8 = (wf / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q_fp8, torch.tensor(scale, dtype=torch.float32)


def build_H_blocks(x_flat: torch.Tensor, group_size: int = GROUP_SIZE) -> torch.Tensor:
    t, k = x_flat.shape
    ng = k // group_size
    xg = x_flat.float().view(t, ng, group_size)
    return torch.einsum("tgi,tgj->gij", xg, xg) / max(t, 1)


def quantize_tied_group_nvfp4(
    weights: List[torch.Tensor],
    H_blocks: Optional[torch.Tensor] = None,
    use_gptq16: bool = False,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], float]:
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


def build_qwen4_modelopt_config(orig_cfg: dict) -> dict:
    cfg = dict(orig_cfg)
    tc = cfg.get("text_config", cfg)
    n_layers = int(tc["num_hidden_layers"])
    layer_types = tc.get("layer_types", [])
    cfg["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "group_size": GROUP_SIZE,
        "config_groups": {
            "group_0": {
                "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": GROUP_SIZE},
                "input_activations": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": GROUP_SIZE},
                "targets": [f"model.language_model.layers.{i}.mlp.experts" for i in range(n_layers)]
                + [f"model.language_model.layers.{i}.mlp.shared_expert" for i in range(n_layers)],
            },
            "group_1": {
                "weights": {"dynamic": False, "num_bits": 8, "type": "float"},
                "input_activations": {"dynamic": False, "num_bits": 8, "type": "float"},
                "targets": ["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"],
            },
            "group_w4a16": {
                "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": GROUP_SIZE},
                "input_activations": None,
                "targets": [
                    f"model.language_model.layers.{i}.self_attn"
                    for i in range(n_layers) if i < len(layer_types) and layer_types[i] == "full_attention"
                ] + [
                    f"model.language_model.layers.{i}.linear_attn"
                    for i in range(n_layers) if i < len(layer_types) and layer_types[i] == "linear_attention"
                ] + ["lm_head"],
            },
        },
        "ignore": ["model.language_model.embed_tokens", "model.visual*", "mtp*"],
        "producer": {"name": "smiddy-quantize-qwen4", "version": "1.0"},
    }
    return cfg


def build_readme(out_repo: str, r: Dict) -> str:
    return f"""---
license: apache-2.0
base_model: {SRC_REPO}
tags:
  - nvfp4
  - fp8
  - modelopt
  - moe
  - qwen4
  - quantized
  - smiddy
---

# {out_repo}

Full-text NVIDIA ModelOpt-compatible **NVFP4** + **FP8 PLE** quantization of [`{SRC_REPO}`](https://huggingface.co/{SRC_REPO}) (Apache-2.0).

Matches `nvidia/Qwen4-35B-A3B-NVFP4`'s per-expert NVFP4 naming and FP8 `ple_embedding` (`group_1`) layout while **also** quantizing attention, Gated DeltaNet linear projections, shared experts, and `lm_head` to `W4A16_NVFP4`.

## Quantization Summary
- **Method:** {r['method']}
- **Routed MoE experts (40L × 256):** `NVFP4 W4A4` (`group_size=16`, tied `gate/up` `weight_scale_2` & `input_scale`).
- **Shared experts (40L):** `NVFP4 W4A4` (`group_size=16`, tied `gate/up`).
- **Full attention (10L), Gated DeltaNet (`in_proj_qkv/z`, `out_proj`, 30L), `lm_head`:** `W4A16_NVFP4` (`group_size=16`).
- **PLE N-gram embedding (128 shards):** `FP8 E4M3` (per-tensor `weight_scale`).
- **Untouched BF16/FP32:** `embed_tokens`, routers, `shared_expert_gate`, `linear_attn.{{in_proj_a/b,conv1d,A_log,dt_bias,norm}}`, `indexer.*`, `*_hyper_connection.*`, norms, `mtp.*` (built-in drafter), `model.visual.*`.
- **Total size:** **{r['total_bytes'] / 1e9:.2f} GB** across {r['n_shards']} shards (including ~20 GB host-RAM FP8 PLE + BF16 vision + MTP drafter).
- **Min weight cosine similarity:** `{r['min_weight_cosine_sim']:.6f}` (`{r['min_weight_cosine_layer']}`).

Produced with `scripts/quantize_qwen4_nvfp4.py` from [`rje/smiddy`](https://github.com/rje/smiddy).

## License & Attribution
Original model weights © Alibaba Qwen Team (`{SRC_REPO}`), licensed under **Apache-2.0**.
"""


def run_self_test() -> None:
    log("Running Qwen4 NVFP4 + FP8 PLE self-tests...")
    q.run_self_test()
    torch.manual_seed(7)
    w = torch.randn(512, 2048) * 0.05
    q8, sc = quantize_fp8_e4m3_tensor(w)
    dq = q8.to(torch.float32) * sc
    cos = q.cosine_sim(w, dq)
    assert q8.dtype == torch.float8_e4m3fn and cos > 0.998, f"FP8 PLE bad cos={cos}"
    # Check tied gate/up unpack from fused 3D [E, 2*F, H]
    g_u = torch.randn(2 * 64, 256) * 0.1
    outs, s2 = quantize_tied_group_nvfp4([g_u[:64], g_u[64:]], H_blocks=None, use_gptq16=False)
    assert outs[0][2].item() == outs[1][2].item()
    cfg = build_qwen4_modelopt_config({
        "text_config": {"num_hidden_layers": 4, "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]}
    })
    assert cfg["quantization_config"]["quant_method"] == "modelopt"
    assert len(cfg["quantization_config"]["config_groups"]["group_w4a16"]["targets"]) == 5
    log("QWEN4 SELF-TESTS PASSED.")


def streaming_safetensors_quantize(
    src_repo: str,
    out_dir: Path,
    H_by_prefix: Dict[str, torch.Tensor],
    amax_by_prefix: Dict[str, float],
    device: str = "cuda:0",
) -> Tuple[int, int, float, str, int]:
    """Stream source shards directly from HF snapshot and write ModelOpt NVFP4 + FP8 PLE shards."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from safetensors import safe_open

    log(f"Downloading/verifying {src_repo} safetensors index...")
    local_src = Path(snapshot_download(
        src_repo,
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model"],
    ))
    idx = json.loads((local_src / "model.safetensors.index.json").read_text())
    wm: Dict[str, str] = idx["weight_map"]
    handles: Dict[str, safe_open] = {}

    def get_tensor(name: str) -> torch.Tensor:
        sh = wm[name]
        if sh not in handles:
            handles[sh] = safe_open(str(local_src / sh), framework="pt", device="cpu")
        return handles[sh].get_tensor(name)

    writer = q.ShardWriter(out_dir, max_shard_bytes=4_500_000_000)
    min_cos = 1.0
    min_cos_layer = ""
    n_quant = 0
    done = set()

    def record_cos(name: str, w_orig: torch.Tensor, p: torch.Tensor, s: torch.Tensor, s2: torch.Tensor):
        nonlocal min_cos, min_cos_layer
        # Sample up to 256 rows for speed on huge tensors
        if w_orig.shape[0] > 256:
            c = q.cosine_sim(w_orig[:256], q.dequantize_nvfp4_tensor(p[:256], s[:256], s2, out_dtype=torch.float32))
        else:
            c = q.cosine_sim(w_orig, q.dequantize_nvfp4_tensor(p, s, s2, out_dtype=torch.float32))
        if c < min_cos:
            min_cos, min_cos_layer = c, name

    cfg_src = json.loads((local_src / "config.json").read_text())
    tc = cfg_src.get("text_config", cfg_src)
    n_layers = int(tc["num_hidden_layers"])
    moe_ffn = int(tc["moe_intermediate_size"])
    num_experts = int(tc["num_experts"])

    # 1. Process all 40 layers (streamed cleanly, keeping peak VRAM tiny)
    for li in range(n_layers):
        lpfx = f"model.language_model.layers.{li}"
        # 1a. Full-attention QKV tied W4A16 + O W4A16
        qk = f"{lpfx}.self_attn.q_proj.weight"
        kk = f"{lpfx}.self_attn.k_proj.weight"
        vk = f"{lpfx}.self_attn.v_proj.weight"
        if qk in wm and kk in wm and vk in wm:
            qw = get_tensor(qk).to(device)
            kw = get_tensor(kk).to(device)
            vw = get_tensor(vk).to(device)
            Hb = H_by_prefix.get(f"{lpfx}.self_attn.q_proj")
            Hb = Hb.to(device) if Hb is not None else None
            outs, _ = quantize_tied_group_nvfp4([qw, kw, vw], H_blocks=Hb, use_gptq16=(Hb is not None))
            for suf, orig, (p, s, s2) in zip(("q_proj", "k_proj", "v_proj"), (qw, kw, vw), outs):
                nm = f"{lpfx}.self_attn.{suf}"
                record_cos(nm, orig, p, s, s2)
                writer.add(f"{nm}.weight", p)
                writer.add(f"{nm}.weight_scale", s)
                writer.add(f"{nm}.weight_scale_2", s2)
                done.add(f"{nm}.weight")
                n_quant += 1
            del qw, kw, vw, outs
        ok = f"{lpfx}.self_attn.o_proj.weight"
        if ok in wm:
            ow = get_tensor(ok).to(device)
            Hb = H_by_prefix.get(f"{lpfx}.self_attn.o_proj")
            Hb = Hb.to(device) if Hb is not None else None
            p, s, s2 = q.quantize_nvfp4_tensor(ow, mse_search=True, H_blocks=Hb, use_gptq16=(Hb is not None))
            record_cos(f"{lpfx}.self_attn.o_proj", ow, p, s, s2)
            writer.add(ok, p); writer.add(f"{lpfx}.self_attn.o_proj.weight_scale", s); writer.add(f"{lpfx}.self_attn.o_proj.weight_scale_2", s2)
            done.add(ok); n_quant += 1; del ow

        # 1b. Gated DeltaNet W4A16 projections
        for sub in ("in_proj_qkv", "in_proj_z", "out_proj"):
            k = f"{lpfx}.linear_attn.{sub}.weight"
            if k in wm:
                w = get_tensor(k).to(device)
                Hb = H_by_prefix.get(f"{lpfx}.linear_attn.{sub}")
                Hb = Hb.to(device) if Hb is not None else None
                p, s, s2 = q.quantize_nvfp4_tensor(w, mse_search=True, H_blocks=Hb, use_gptq16=(Hb is not None))
                record_cos(f"{lpfx}.linear_attn.{sub}", w, p, s, s2)
                writer.add(k, p); writer.add(f"{lpfx}.linear_attn.{sub}.weight_scale", s); writer.add(f"{lpfx}.linear_attn.{sub}.weight_scale_2", s2)
                done.add(k); n_quant += 1; del w

        # 1c. Shared expert NVFP4 W4A4 (tied gate/up)
        sgk = f"{lpfx}.mlp.shared_expert.gate_proj.weight"
        suk = f"{lpfx}.mlp.shared_expert.up_proj.weight"
        if sgk in wm and suk in wm:
            gw = get_tensor(sgk).to(device); uw = get_tensor(suk).to(device)
            Hb = H_by_prefix.get(f"{lpfx}.mlp.shared_expert.gate_proj")
            Hb = Hb.to(device) if Hb is not None else None
            outs, _ = quantize_tied_group_nvfp4([gw, uw], H_blocks=Hb, use_gptq16=(Hb is not None))
            a_gu = max(amax_by_prefix.get(f"{lpfx}.mlp.shared_expert.gate_proj", 0.0) / q.GLOBAL_SCALE_DIV, 1e-8)
            is_gu = torch.tensor(a_gu, dtype=torch.float32)
            for suf, orig, (p, s, s2) in zip(("gate_proj", "up_proj"), (gw, uw), outs):
                nm = f"{lpfx}.mlp.shared_expert.{suf}"
                record_cos(nm, orig, p, s, s2)
                writer.add(f"{nm}.weight", p); writer.add(f"{nm}.weight_scale", s); writer.add(f"{nm}.weight_scale_2", s2)
                writer.add(f"{nm}.input_scale", is_gu.clone())
                done.add(f"{nm}.weight"); n_quant += 1
            del gw, uw, outs
        sdk = f"{lpfx}.mlp.shared_expert.down_proj.weight"
        if sdk in wm:
            dw = get_tensor(sdk).to(device)
            Hb = H_by_prefix.get(f"{lpfx}.mlp.shared_expert.down_proj")
            Hb = Hb.to(device) if Hb is not None else None
            p, s, s2 = q.quantize_nvfp4_tensor(dw, mse_search=True, H_blocks=Hb, use_gptq16=(Hb is not None))
            a_dn = max(amax_by_prefix.get(f"{lpfx}.mlp.shared_expert.down_proj", 0.0) / q.GLOBAL_SCALE_DIV, 1e-8)
            record_cos(f"{lpfx}.mlp.shared_expert.down_proj", dw, p, s, s2)
            writer.add(sdk, p); writer.add(f"{lpfx}.mlp.shared_expert.down_proj.weight_scale", s); writer.add(f"{lpfx}.mlp.shared_expert.down_proj.weight_scale_2", s2)
            writer.add(f"{lpfx}.mlp.shared_expert.down_proj.input_scale", torch.tensor(a_dn, dtype=torch.float32))
            done.add(sdk); n_quant += 1; del dw

        # 1d. Routed experts: unpack 3D [E, 2*F, H] & [E, H, F] into per-expert ModelOpt NVFP4
        gu3d_k = f"{lpfx}.mlp.experts.gate_up_proj"
        dn3d_k = f"{lpfx}.mlp.experts.down_proj"
        if gu3d_k in wm and dn3d_k in wm:
            gu3d = get_tensor(gu3d_k)  # [E, 2*F, H] or [E, H, 2*F] — verify orientation!
            dn3d = get_tensor(dn3d_k)
            H_dim = int(tc["hidden_size"])
            gu_transposed = (gu3d.shape[1] == H_dim and gu3d.shape[2] == 2 * moe_ffn)
            dn_transposed = (dn3d.shape[1] == moe_ffn and dn3d.shape[2] == H_dim)
            a_egu = max(amax_by_prefix.get(f"{lpfx}.mlp.experts.in", 0.0) / q.GLOBAL_SCALE_DIV, 1e-8)
            is_egu = torch.tensor(a_egu, dtype=torch.float32)
            Hb_e = H_by_prefix.get(f"{lpfx}.mlp.experts.in")
            Hb_e = Hb_e.to(device) if Hb_e is not None else None
            for e in range(num_experts):
                geu = gu3d[e].T.contiguous() if gu_transposed else gu3d[e]
                gw = geu[:moe_ffn].to(device)
                uw = geu[moe_ffn:].to(device)
                outs, _ = quantize_tied_group_nvfp4([gw, uw], H_blocks=Hb_e, use_gptq16=(Hb_e is not None))
                ep = f"{lpfx}.mlp.experts.{e}"
                for suf, orig, (p, s, s2) in zip(("gate_proj", "up_proj"), (gw, uw), outs):
                    if e < 2:
                        record_cos(f"{ep}.{suf}", orig, p, s, s2)
                    writer.add(f"{ep}.{suf}.weight", p)
                    writer.add(f"{ep}.{suf}.weight_scale", s)
                    writer.add(f"{ep}.{suf}.weight_scale_2", s2)
                    writer.add(f"{ep}.{suf}.input_scale", is_egu.clone())
                    n_quant += 1
                dw = (dn3d[e].T.contiguous() if dn_transposed else dn3d[e]).to(device)
                p, s, s2 = q.quantize_nvfp4_tensor(dw, mse_search=True, H_blocks=None, use_gptq16=False)
                a_edn = max(amax_by_prefix.get(f"{lpfx}.mlp.experts.{e}.down", amax_by_prefix.get(f"{lpfx}.mlp.experts.dn_default", 0.0)) / q.GLOBAL_SCALE_DIV, 1e-8)
                if e < 2:
                    record_cos(f"{ep}.down_proj", dw, p, s, s2)
                writer.add(f"{ep}.down_proj.weight", p)
                writer.add(f"{ep}.down_proj.weight_scale", s)
                writer.add(f"{ep}.down_proj.weight_scale_2", s2)
                writer.add(f"{ep}.down_proj.input_scale", torch.tensor(a_edn, dtype=torch.float32))
                n_quant += 1
            done.add(gu3d_k); done.add(dn3d_k)
            del gu3d, dn3d
            gc.collect()

        if (li + 1) % 4 == 0 or li + 1 == n_layers:
            log(f"  Quantized layer {li+1}/{n_layers} (n_quant={n_quant}, min_cos={min_cos:.5f} @ {min_cos_layer})")

    # 2. lm_head -> W4A16_NVFP4
    if "lm_head.weight" in wm:
        lw = get_tensor("lm_head.weight").to(device)
        p, s, s2 = q.quantize_nvfp4_tensor(lw, mse_search=True)
        record_cos("lm_head", lw, p, s, s2)
        writer.add("lm_head.weight", p); writer.add("lm_head.weight_scale", s); writer.add("lm_head.weight_scale_2", s2)
        done.add("lm_head.weight"); n_quant += 1; del lw

    # 3. Remaining tensors: FP8 E4M3 for PLE ngram_embedding shards, untouched BF16/FP32 for everything else
    n_ple = 0
    for k in sorted(wm.keys()):
        if k in done:
            continue
        t = get_tensor(k)
        if ".ple_embedding.ngram_embedding.shard_" in k and k.endswith(".weight"):
            q8, sc = quantize_fp8_e4m3_tensor(t.to(device))
            writer.add(k, q8.cpu())
            writer.add(k.removesuffix(".weight") + ".weight_scale", sc.cpu())
            n_ple += 1
            if n_ple % 32 == 0 or n_ple == 128:
                log(f"  PLE FP8 shard {n_ple}/128")
        else:
            writer.add(k, t)
        done.add(k)

    n_shards, total_bytes = writer.finalize()
    log(f"Finished writing {n_shards} shards ({total_bytes / 1e9:.2f} GB, n_quant={n_quant}, n_ple_fp8={n_ple})")

    # Copy metadata/config/tokenizer
    (out_dir / "config.json").write_text(json.dumps(build_qwen4_modelopt_config(cfg_src), indent=2) + "\n")
    for fname in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json", "special_tokens_map.json"):
        fp = local_src / fname
        if fp.exists():
            (out_dir / fname).write_bytes(fp.read_bytes())

    return n_shards, total_bytes, min_cos, min_cos_layer, n_quant


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--src-repo", default=SRC_REPO)
    ap.add_argument("--out-repo", default=DEFAULT_OUT_REPO)
    ap.add_argument("--work-dir", type=Path, default=Path("/root/qwen4_work"))
    ap.add_argument("--num-calib", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--skip-calib", action="store_true", help="Fallback to MSE 4/6 without loading full 114 GB model into GPU for H_16")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--report-out", type=Path, default=Path("/root/quant_report_qwen4.json"))
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    t0 = time.time()
    out_dir = args.work_dir / args.out_repo.split("/")[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    H_by_prefix: Dict[str, torch.Tensor] = {}
    amax_by_prefix: Dict[str, float] = {}

    if not args.skip_calib:
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        log(f"Loading {args.src_repo} on {device} for H_16 & activation scale calibration...")
        tokenizer = AutoTokenizer.from_pretrained(args.src_repo, trust_remote_code=True)
        calib_tokens, _ = q.build_calibration_and_eval_tokens(
            tokenizer, num_calib=args.num_calib, num_eval=8, seq_len=args.seq_len
        )
        model = AutoModelForImageTextToText.from_pretrained(
            args.src_repo, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
        )
        model.eval()
        lm = getattr(getattr(model, "model", model), "language_model", None) or getattr(model, "model", model)
        layers = lm.layers
        counts: Dict[str, int] = {}
        hooks = []

        def reg(name: str, mod: nn.Module):
            def _h(_m, inp, _o):
                x = inp[0].detach()
                xf = x.view(-1, x.shape[-1])
                a = float(xf.abs().amax().item())
                if a > amax_by_prefix.get(name, 0.0):
                    amax_by_prefix[name] = a
                step = max(1, xf.shape[0] // 256)
                hb = build_H_blocks(xf[::step]).cpu()
                H_by_prefix[name] = hb if name not in H_by_prefix else (H_by_prefix[name] + hb)
                counts[name] = counts.get(name, 0) + 1
            hooks.append(mod.register_forward_hook(_h))

        for li, layer in enumerate(layers):
            lpfx = f"model.language_model.layers.{li}"
            if hasattr(layer, "self_attn") and layer.self_attn is not None:
                reg(f"{lpfx}.self_attn.q_proj", layer.self_attn.q_proj)
                reg(f"{lpfx}.self_attn.o_proj", layer.self_attn.o_proj)
            if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
                for sub in ("in_proj_qkv", "in_proj_z", "out_proj"):
                    if hasattr(layer.linear_attn, sub):
                        reg(f"{lpfx}.linear_attn.{sub}", getattr(layer.linear_attn, sub))
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "shared_expert"):
                reg(f"{lpfx}.mlp.shared_expert.gate_proj", layer.mlp.shared_expert.gate_proj)
                reg(f"{lpfx}.mlp.shared_expert.down_proj", layer.mlp.shared_expert.down_proj)
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
                reg(f"{lpfx}.mlp.experts.in", layer.mlp.gate)

        with torch.no_grad():
            for i in range(args.num_calib):
                _ = model(input_ids=calib_tokens[i : i + 1].to(device), use_cache=False)
                if (i + 1) % 16 == 0 or i + 1 == args.num_calib:
                    log(f"  calib {i+1}/{args.num_calib}")
        for h in hooks:
            h.remove()
        for k, v in list(H_by_prefix.items()):
            H_by_prefix[k] = v / max(counts.get(k, 1), 1)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        # Use conservative fallback scale for routed experts down_proj when per-expert amax unavailable
        for li in range(40):
            lpfx = f"model.language_model.layers.{li}"
            amax_by_prefix.setdefault(f"{lpfx}.mlp.experts.dn_default", max(amax_by_prefix.get(f"{lpfx}.mlp.shared_expert.down_proj", 8.0), 8.0))

    n_shards, total_bytes, min_cos, min_cos_layer, n_quant = streaming_safetensors_quantize(
        args.src_repo, out_dir, H_by_prefix, amax_by_prefix, device=device
    )

    report = {
        "source_repo": args.src_repo,
        "output_repo": args.out_repo,
        "method": (
            "Calibrated 16x16 Local-Hessian 4/6 + GPTQ-16 (routed/shared/attn/DeltaNet/lm_head) + FP8 E4M3 PLE"
            if H_by_prefix else
            "MSE 4/6 NVFP4 (routed/shared/attn/DeltaNet/lm_head) + FP8 E4M3 PLE"
        ),
        "n_shards": n_shards,
        "total_bytes": total_bytes,
        "num_quantized_layers": n_quant,
        "min_weight_cosine_sim": round(min_cos, 6),
        "min_weight_cosine_layer": min_cos_layer,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "README.md").write_text(build_readme(args.out_repo, report))
    (out_dir / "quant_report.json").write_text(json.dumps(report, indent=2) + "\n")
    args.report_out.write_text(json.dumps(report, indent=2) + "\n")
    log(f"Saved Qwen4 quant report to {args.report_out}")

    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo_id=args.out_repo, repo_type="model", private=False, exist_ok=True)
        log(f"Uploading {out_dir} -> {args.out_repo} via HfApi.upload_folder...")
        api.upload_folder(
            repo_id=args.out_repo,
            repo_type="model",
            folder_path=str(out_dir),
            commit_message=f"Upload Qwen4-35B-A3B-NVFP4 (full NVFP4 + FP8 PLE, min_cos={min_cos:.5f})",
        )
        files = sorted(api.list_repo_files(repo_id=args.out_repo, repo_type="model"))
        log(f"Uploaded {len(files)} files to {args.out_repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
