#!/usr/bin/env python3
"""End-to-end multi-shard HF Gemma 4 parity test against libsmiddy_engine.so on GPU.

Builds a real 2-layer sharded HF Gemma 4 checkpoint on disk:
  - Layer 0: sliding_attention (D=256, Hq=4, Hkv=2, theta=1e4, window=16)
  - Layer 1: full_attention    (D=512, Hq=4, Hkv=1, k_eq_v=True, proportional theta=1e6, partial=0.25)
  - MLPs: ModelOpt NVFP4 (weight U8 + weight_scale F8_E4M3 + weight_scale_2 F32)
  - Attention + tied embed_tokens/lm_head: BF16
  - Non-trivial layer_scalar (0.85, 1.15), unscaled v_norm, attn_scale=1.0, softcap=30.0

Loads the directory directly through `smiddy_engine_create` + `smiddy_engine_generate`
and asserts EXACT greedy token sequence match against PyTorch FP32 reference!
"""

from __future__ import annotations

import ctypes
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantize_glimmer10_nvfp4 as q

LIB_PATH = "/mnt/data/smiddy/build-cache/build-smiddy/libsmiddy_engine.so"

HIDDEN = 256
FFN = 512
HQ = 4
SWA_HKV = 2
SWA_D = 256
GLOB_HKV = 1
GLOB_D = 512
VOCAB = 128
WINDOW = 16
EPS = 1e-6
SOFTCAP = 30.0
EMBED_SCALE = math.sqrt(HIDDEN)


class SmiddyEngineConfig(ctypes.Structure):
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


class SmiddyStats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_int32),
        ("generated_tokens", ctypes.c_int32),
        ("draft_steps", ctypes.c_int32),
        ("hit_eos", ctypes.c_int32),
        ("load_s", ctypes.c_double),
        ("prefill_s", ctypes.c_double),
        ("decode_s", ctypes.c_double),
        ("avg_accept", ctypes.c_double),
        ("avg_draft_ms", ctypes.c_double),
        ("avg_target_ms", ctypes.c_double),
        ("reused_prompt_tokens", ctypes.c_int32),
        ("_reserved", ctypes.c_int32),
    ]


TOKEN_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p)


def rmsnorm(x: torch.Tensor, w: torch.Tensor | None, eps: float = EPS) -> torch.Tensor:
    xf = x.float()
    r = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if w is not None:
        r = r * w.float()
    return r.to(torch.bfloat16)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def apply_rope(x: torch.Tensor, pos: torch.Tensor, theta: float, proportional_frac: float) -> torch.Tensor:
    d = x.shape[-1]
    angles = int(proportional_frac * d // 2)
    inv_rot = 1.0 / (theta ** (torch.arange(0, 2 * angles, 2, dtype=torch.float32) / d))
    nope = d // 2 - angles
    inv = torch.cat([inv_rot, torch.zeros(nope, dtype=torch.float32)]) if nope > 0 else inv_rot
    freqs = pos.float().unsqueeze(-1) * inv.unsqueeze(0)  # [S, D/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [S, D]
    c = emb.cos().unsqueeze(1)  # [S, 1, D]
    s = emb.sin().unsqueeze(1)
    xf = x.float()
    return (xf * c + rotate_half(xf) * s).to(torch.bfloat16)


def geglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    gf = g.float()
    gelu = 0.5 * gf * (1.0 + torch.tanh(0.7978845608028654 * (gf + 0.044715 * gf.pow(3))))
    return (gelu * u.float()).to(torch.bfloat16)


def ref_forward(weights: dict, mlp_dq: dict, token_ids: list[int]) -> int:
    s = len(token_ids)
    pos = torch.arange(s, dtype=torch.long)
    x = (weights["model.language_model.embed_tokens.weight"][token_ids].float() * EMBED_SCALE).to(torch.bfloat16)
    for li, is_global, hkv, d, theta, pfrac, win in [
        (0, False, SWA_HKV, SWA_D, 10000.0, 1.0, WINDOW),
        (1, True, GLOB_HKV, GLOB_D, 1000000.0, 0.25, 0),
    ]:
        p = f"model.language_model.layers.{li}"
        h = rmsnorm(x, weights[f"{p}.input_layernorm.weight"])
        q_ = F.linear(h.float(), weights[f"{p}.self_attn.q_proj.weight"].float()).to(torch.bfloat16).view(s, HQ, d)
        k_ = F.linear(h.float(), weights[f"{p}.self_attn.k_proj.weight"].float()).to(torch.bfloat16).view(s, hkv, d)
        v_raw = k_ if is_global else F.linear(h.float(), weights[f"{p}.self_attn.v_proj.weight"].float()).to(torch.bfloat16).view(s, hkv, d)

        q_ = apply_rope(rmsnorm(q_, weights[f"{p}.self_attn.q_norm.weight"]), pos, theta, pfrac)
        k_ = apply_rope(rmsnorm(k_, weights[f"{p}.self_attn.k_norm.weight"]), pos, theta, pfrac)
        v_ = rmsnorm(v_raw, None)

        gqa = HQ // hkv
        attn_out = torch.zeros(s, HQ, d, dtype=torch.float32)
        for ti in range(s):
            ks = max(0, ti - win + 1) if win > 0 else 0
            for hi in range(HQ):
                kvi = hi // gqa
                scores = (q_[ti, hi].float() @ k_[ks : ti + 1, kvi].float().T) * 1.0
                probs = F.softmax(scores, dim=-1)
                attn_out[ti, hi] = probs @ v_[ks : ti + 1, kvi].float()
        o_in = attn_out.to(torch.bfloat16).view(s, HQ * d)
        o_ = F.linear(o_in.float(), weights[f"{p}.self_attn.o_proj.weight"].float()).to(torch.bfloat16)
        o_ = rmsnorm(o_, weights[f"{p}.post_attention_layernorm.weight"])
        x = (x.float() + o_.float()).to(torch.bfloat16)

        h = rmsnorm(x, weights[f"{p}.pre_feedforward_layernorm.weight"])
        g_ = F.linear(h.float(), mlp_dq[f"{p}.mlp.gate_proj"].float()).to(torch.bfloat16)
        u_ = F.linear(h.float(), mlp_dq[f"{p}.mlp.up_proj"].float()).to(torch.bfloat16)
        mid = geglu(g_, u_)
        dn = F.linear(mid.float(), mlp_dq[f"{p}.mlp.down_proj"].float()).to(torch.bfloat16)
        dn = rmsnorm(dn, weights[f"{p}.post_feedforward_layernorm.weight"])
        sc = float(weights[f"{p}.layer_scalar"].item())
        x = ((x.float() + dn.float()) * sc).to(torch.bfloat16)

    last_h = rmsnorm(x[-1:], weights["model.language_model.norm.weight"])
    logits = F.linear(last_h.float(), weights["model.language_model.embed_tokens.weight"].float()).squeeze(0)
    logits = SOFTCAP * torch.tanh(logits / SOFTCAP)
    return int(logits.argmax().item())


def main() -> int:
    torch.manual_seed(1234)
    tmp = Path(tempfile.mkdtemp(prefix="smiddy_gemma4_e2e_"))
    try:
        bf16_w: dict[str, torch.Tensor] = {}
        shard0: dict[str, torch.Tensor] = {}
        shard1: dict[str, torch.Tensor] = {}
        mlp_dq: dict[str, torch.Tensor] = {}

        def add_bf16(name: str, tensor: torch.Tensor, target: dict):
            t = tensor.to(torch.bfloat16).contiguous()
            bf16_w[name] = t
            target[name] = t

        def add_nvfp4(prefix: str, tensor: torch.Tensor, target: dict):
            p, s, s2 = q.quantize_nvfp4_tensor(tensor.to(torch.bfloat16), mse_search=True)
            target[f"{prefix}.weight"] = p.contiguous()
            target[f"{prefix}.weight_scale"] = s.contiguous()
            target[f"{prefix}.weight_scale_2"] = s2.contiguous()
            mlp_dq[prefix] = q.dequantize_nvfp4_tensor(p, s, s2, out_dtype=torch.bfloat16)

        add_bf16("model.language_model.embed_tokens.weight", torch.randn(VOCAB, HIDDEN) * 0.01, shard0)
        add_bf16("model.language_model.norm.weight", 0.9 + 0.2 * torch.rand(HIDDEN), shard1)
        # Also test non-tied lm_head? Keep tied, scale post_attn/post_ffn norms higher so layers dominate!
        norm_gain = 2.5

        for li, shard, hkv, d, k_eq_v, lsc in [
            (0, shard0, SWA_HKV, SWA_D, False, 1.85),
            (1, shard1, GLOB_HKV, GLOB_D, True, 2.15),
        ]:
            p = f"model.language_model.layers.{li}"
            for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                g = norm_gain if nm.startswith("post_") else 1.0
                add_bf16(f"{p}.{nm}.weight", g * (0.85 + 0.3 * torch.rand(HIDDEN)), shard)
            add_bf16(f"{p}.self_attn.q_norm.weight", 0.85 + 0.3 * torch.rand(d), shard)
            add_bf16(f"{p}.self_attn.k_norm.weight", 0.85 + 0.3 * torch.rand(d), shard)
            ls = torch.tensor([lsc], dtype=torch.float32)
            bf16_w[f"{p}.layer_scalar"] = ls
            shard[f"{p}.layer_scalar"] = ls

            add_bf16(f"{p}.self_attn.q_proj.weight", torch.randn(HQ * d, HIDDEN) * 0.12, shard)
            add_bf16(f"{p}.self_attn.k_proj.weight", torch.randn(hkv * d, HIDDEN) * 0.12, shard)
            if not k_eq_v:
                add_bf16(f"{p}.self_attn.v_proj.weight", torch.randn(hkv * d, HIDDEN) * 0.12, shard)
            add_bf16(f"{p}.self_attn.o_proj.weight", torch.randn(HIDDEN, HQ * d) * 0.12, shard)

            add_nvfp4(f"{p}.mlp.gate_proj", torch.randn(FFN, HIDDEN) * 0.12, shard)
            add_nvfp4(f"{p}.mlp.up_proj", torch.randn(FFN, HIDDEN) * 0.12, shard)
            add_nvfp4(f"{p}.mlp.down_proj", torch.randn(HIDDEN, FFN) * 0.12, shard)

        save_file(shard0, str(tmp / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
        save_file(shard1, str(tmp / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
        wmap = {k: "model-00001-of-00002.safetensors" for k in shard0}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in shard1})
        (tmp / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}, indent=2))
        cfg = {
            "text_config": {
                "model_type": "gemma4_text",
                "num_hidden_layers": 2,
                "hidden_size": HIDDEN,
                "intermediate_size": FFN,
                "num_attention_heads": HQ,
                "num_key_value_heads": SWA_HKV,
                "num_global_key_value_heads": GLOB_HKV,
                "head_dim": SWA_D,
                "global_head_dim": GLOB_D,
                "vocab_size": VOCAB,
                "sliding_window": WINDOW,
                "attention_k_eq_v": True,
                "tie_word_embeddings": True,
                "final_logit_softcapping": SOFTCAP,
                "rms_norm_eps": EPS,
                "hidden_activation": "gelu_pytorch_tanh",
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                    "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"},
                },
            }
        }
        (tmp / "config.json").write_text(json.dumps(cfg, indent=2))

        prompt = [5, 19, 42, 7, 103, 12, 88, 3, 27, 64]
        gen_n = 12
        ref_seq = list(prompt)
        ref_out = []
        for _ in range(gen_n):
            nt = ref_forward(bf16_w, mlp_dq, ref_seq)
            ref_out.append(nt)
            ref_seq.append(nt)

        # Load & run through libsmiddy_engine.so on RTX 5080
        lib = ctypes.CDLL(LIB_PATH)
        lib.smiddy_default_config.argtypes = [ctypes.c_char_p]
        lib.smiddy_default_config.restype = SmiddyEngineConfig
        lib.smiddy_engine_create.argtypes = [ctypes.POINTER(SmiddyEngineConfig), ctypes.c_char_p, ctypes.c_size_t]
        lib.smiddy_engine_create.restype = ctypes.c_void_p
        lib.smiddy_engine_generate.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, TOKEN_CB, ctypes.c_void_p, ctypes.POINTER(SmiddyStats),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.smiddy_engine_generate.restype = ctypes.c_int32
        lib.smiddy_engine_destroy.argtypes = [ctypes.c_void_p]

        path_bytes = str(tmp).encode()
        ecfg = lib.smiddy_default_config(path_bytes)
        ecfg.max_ctx = 128
        ecfg.offload_mlps = 0
        ebuf = ctypes.create_string_buffer(1024)
        eng = lib.smiddy_engine_create(ctypes.byref(ecfg), ebuf, len(ebuf))
        if not eng:
            print("CREATE FAIL:", ebuf.value.decode("utf-8", errors="replace"))
            return 1

        got_out: list[int] = []
        def on_tok(tid: int, _ud) -> int:
            got_out.append(int(tid))
            return 0

        cb = TOKEN_CB(on_tok)
        p_arr = (ctypes.c_int32 * len(prompt))(*prompt)
        stats = SmiddyStats()
        rc = lib.smiddy_engine_generate(eng, p_arr, len(prompt), gen_n, 0, cb, None, ctypes.byref(stats), ebuf, len(ebuf))
        lib.smiddy_engine_destroy(eng)
        if rc < 0:
            print("GEN FAIL:", ebuf.value.decode("utf-8", errors="replace"))
            return 1

        print(f"PyTorch ref greedy ({gen_n} tok): {ref_out}")
        print(f"smiddy  GPU greedy ({gen_n} tok): {got_out}")
        print(f"stats: prefill={stats.prefill_s*1000:.2f}ms decode={stats.decode_s*1000:.2f}ms")
        assert got_out == ref_out, f"MISMATCH!\n  ref={ref_out}\n  got={got_out}"
        print("PASS: Gemma 4 multi-shard E2E parity (12/12 exact greedy tokens!)")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
