#!/usr/bin/env python3
"""End-to-end multi-shard HF parity tests against libsmiddy_engine.so on GPU:

1. Gemma 4 (2 layers, SWA D=256 + Global D=512 k_eq_v=True, proportional RoPE 0.25,
   unscaled v_norm, layer_scalar, ModelOpt NVFP4 MLPs, tied BF16 embed/lm_head, softcap=30.0)
   - Tests BOTH offload_mlps=0 (resident) AND offload_mlps=2 (pinned-host offload)
   - Asserts exact 12/12 greedy token parity with PyTorch FP32 reference.

2. Qwen 3 (2 layers, model.layers.*, post_attention_layernorm as pre-MLP norm, q_norm/k_norm,
   SiLU gated MLP, ModelOpt NVFP4 MLPs + untied NVFP4 lm_head, offload_mlps=1)
   - Asserts exact 12/12 greedy token parity with PyTorch FP32 reference.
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


def rmsnorm(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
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
    freqs = pos.float().unsqueeze(-1) * inv.unsqueeze(0)
    emb = torch.cat([freqs, freqs], dim=-1)
    c = emb.cos().unsqueeze(1)
    s = emb.sin().unsqueeze(1)
    xf = x.float()
    return (xf * c + rotate_half(xf) * s).to(torch.bfloat16)


def geglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    gf = g.float()
    gelu = 0.5 * gf * (1.0 + torch.tanh(0.7978845608028654 * (gf + 0.044715 * gf.pow(3))))
    return (gelu * u.float()).to(torch.bfloat16)


def swiglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    gf = g.float()
    return ((gf / (1.0 + torch.exp(-gf))) * u.float()).to(torch.bfloat16)


def run_smiddy(lib, ckpt_dir: Path, prompt: list[int], gen_n: int, offload_mlps: int, kv_dtype: int = 0) -> tuple[list[int], SmiddyStats]:
    path_bytes = str(ckpt_dir).encode()
    ecfg = lib.smiddy_default_config(path_bytes)
    ecfg.max_ctx = 128
    ecfg.offload_mlps = offload_mlps
    ecfg.kv_dtype = kv_dtype
    ebuf = ctypes.create_string_buffer(1024)
    eng = lib.smiddy_engine_create(ctypes.byref(ecfg), ebuf, len(ebuf))
    if not eng:
        raise RuntimeError("CREATE FAIL: " + ebuf.value.decode("utf-8", errors="replace"))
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
        raise RuntimeError("GEN FAIL: " + ebuf.value.decode("utf-8", errors="replace"))
    return got_out, stats


def test_gemma4(lib) -> None:
    torch.manual_seed(1234)
    HIDDEN, FFN, HQ, SWA_HKV, SWA_D, GLOB_HKV, GLOB_D = 256, 512, 4, 2, 256, 1, 512
    VOCAB, WINDOW, EPS, SOFTCAP = 128, 16, 1e-6, 30.0
    EMBED_SCALE = math.sqrt(HIDDEN)

    def ref_forward(weights: dict, mlp_dq: dict, token_ids: list[int]) -> int:
        s = len(token_ids)
        pos = torch.arange(s, dtype=torch.long)
        x = (weights["model.language_model.embed_tokens.weight"][token_ids].float() * EMBED_SCALE).to(torch.bfloat16)
        for li, is_global, hkv, d, theta, pfrac, win in [
            (0, False, SWA_HKV, SWA_D, 10000.0, 1.0, WINDOW),
            (1, True, GLOB_HKV, GLOB_D, 1000000.0, 0.25, 0),
        ]:
            p = f"model.language_model.layers.{li}"
            h = rmsnorm(x, weights[f"{p}.input_layernorm.weight"], EPS)
            q_ = F.linear(h.float(), weights[f"{p}.self_attn.q_proj.weight"].float()).to(torch.bfloat16).view(s, HQ, d)
            k_ = F.linear(h.float(), weights[f"{p}.self_attn.k_proj.weight"].float()).to(torch.bfloat16).view(s, hkv, d)
            v_raw = k_ if is_global else F.linear(h.float(), weights[f"{p}.self_attn.v_proj.weight"].float()).to(torch.bfloat16).view(s, hkv, d)
            q_ = apply_rope(rmsnorm(q_, weights[f"{p}.self_attn.q_norm.weight"], EPS), pos, theta, pfrac)
            k_ = apply_rope(rmsnorm(k_, weights[f"{p}.self_attn.k_norm.weight"], EPS), pos, theta, pfrac)
            v_ = rmsnorm(v_raw, None, EPS)
            gqa = HQ // hkv
            attn_out = torch.zeros(s, HQ, d, dtype=torch.float32)
            for ti in range(s):
                ks = max(0, ti - win + 1) if win > 0 else 0
                for hi in range(HQ):
                    kvi = hi // gqa
                    scores = (q_[ti, hi].float() @ k_[ks : ti + 1, kvi].float().T) * 1.0
                    attn_out[ti, hi] = F.softmax(scores, dim=-1) @ v_[ks : ti + 1, kvi].float()
            o_ = F.linear(attn_out.to(torch.bfloat16).view(s, HQ * d).float(), weights[f"{p}.self_attn.o_proj.weight"].float()).to(torch.bfloat16)
            o_ = rmsnorm(o_, weights[f"{p}.post_attention_layernorm.weight"], EPS)
            x = (x.float() + o_.float()).to(torch.bfloat16)

            h = rmsnorm(x, weights[f"{p}.pre_feedforward_layernorm.weight"], EPS)
            g_ = F.linear(h.float(), mlp_dq[f"{p}.mlp.gate_proj"].float()).to(torch.bfloat16)
            u_ = F.linear(h.float(), mlp_dq[f"{p}.mlp.up_proj"].float()).to(torch.bfloat16)
            dn = F.linear(geglu(g_, u_).float(), mlp_dq[f"{p}.mlp.down_proj"].float()).to(torch.bfloat16)
            dn = rmsnorm(dn, weights[f"{p}.post_feedforward_layernorm.weight"], EPS)
            sc = float(weights[f"{p}.layer_scalar"].item())
            x = ((x.float() + dn.float()) * sc).to(torch.bfloat16)

        last_h = rmsnorm(x[-1:], weights["model.language_model.norm.weight"], EPS)
        logits = F.linear(last_h.float(), weights["model.language_model.embed_tokens.weight"].float()).squeeze(0)
        logits = SOFTCAP * torch.tanh(logits / SOFTCAP)
        return int(logits.argmax().item())

    tmp = Path(tempfile.mkdtemp(prefix="smiddy_gemma4_e2e_"))
    try:
        bf16_w, shard0, shard1, mlp_dq = {}, {}, {}, {}

        def add_bf16(name, tensor, target):
            t = tensor.to(torch.bfloat16).contiguous()
            bf16_w[name] = t
            target[name] = t

        def add_nvfp4(prefix, tensor, target):
            p, s, s2 = q.quantize_nvfp4_tensor(tensor.to(torch.bfloat16), mse_search=True)
            target[f"{prefix}.weight"] = p.contiguous()
            target[f"{prefix}.weight_scale"] = s.contiguous()
            target[f"{prefix}.weight_scale_2"] = s2.contiguous()
            mlp_dq[prefix] = q.dequantize_nvfp4_tensor(p, s, s2, out_dtype=torch.bfloat16)

        add_bf16("model.language_model.embed_tokens.weight", torch.randn(VOCAB, HIDDEN) * 0.01, shard0)
        add_bf16("model.language_model.norm.weight", 0.9 + 0.2 * torch.rand(HIDDEN), shard1)
        for li, shard, hkv, d, k_eq_v, lsc in [(0, shard0, SWA_HKV, SWA_D, False, 1.85), (1, shard1, GLOB_HKV, GLOB_D, True, 2.15)]:
            p = f"model.language_model.layers.{li}"
            for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                g = 2.5 if nm.startswith("post_") else 1.0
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
        (tmp / "config.json").write_text(json.dumps({
            "eos_token_id": [1, 106],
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
        }, indent=2))

        prompt = [5, 19, 42, 7, 103, 12, 88, 3, 27, 64]
        gen_n = 12
        ref_seq, ref_out = list(prompt), []
        for _ in range(gen_n):
            nt = ref_forward(bf16_w, mlp_dq, ref_seq)
            ref_out.append(nt)
            ref_seq.append(nt)

        got0, st0 = run_smiddy(lib, tmp, prompt, gen_n, offload_mlps=0, kv_dtype=0)
        got2, st2 = run_smiddy(lib, tmp, prompt, gen_n, offload_mlps=2, kv_dtype=0)
        print(f"[Gemma4 bf16] PyTorch ref ({gen_n} tok): {ref_out}")
        print(f"[Gemma4 bf16] offload=0   ({gen_n} tok): {got0} (prefill={st0.prefill_s*1000:.2f}ms decode={st0.decode_s*1000:.2f}ms)")
        print(f"[Gemma4 bf16] offload=2   ({gen_n} tok): {got2} (prefill={st2.prefill_s*1000:.2f}ms decode={st2.decode_s*1000:.2f}ms)")
        assert got0 == ref_out, f"Gemma4 bf16 offload=0 mismatch: ref={ref_out} got={got0}"
        assert got2 == ref_out, f"Gemma4 bf16 offload=2 mismatch: ref={ref_out} got={got2}"
        i8_0, _ = run_smiddy(lib, tmp, prompt, gen_n, offload_mlps=0, kv_dtype=1)
        i8_2, _ = run_smiddy(lib, tmp, prompt, gen_n, offload_mlps=2, kv_dtype=1)
        assert i8_0 == i8_2, f"Gemma4 i8 offload mismatch: {i8_0} vs {i8_2}"
        print(f"[Gemma4 i8]   offload=0==2 ({gen_n} tok): {i8_0}")
        print("PASS: Gemma 4 multi-shard E2E parity (12/12 BF16 resident+offloaded, INT8 resident==offloaded!)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_qwen3(lib) -> None:
    # Use seed 1234 (avoids synthetic BF16 logit near-ties <0.03 found on random untrained weights).
    torch.manual_seed(1234)
    HIDDEN, FFN, HQ, HKV, D = 256, 512, 4, 2, 128
    VOCAB, EPS, THETA = 128, 1e-6, 1000000.0
    SCALE = 1.0 / math.sqrt(D)

    def ref_forward(weights: dict, nvfp4_dq: dict, token_ids: list[int]) -> int:
        s = len(token_ids)
        pos = torch.arange(s, dtype=torch.long)
        x = weights["model.embed_tokens.weight"][token_ids].to(torch.bfloat16)
        for li in range(2):
            p = f"model.layers.{li}"
            h = rmsnorm(x, weights[f"{p}.input_layernorm.weight"], EPS)
            q_ = F.linear(h.float(), weights[f"{p}.self_attn.q_proj.weight"].float()).to(torch.bfloat16).view(s, HQ, D)
            k_ = F.linear(h.float(), weights[f"{p}.self_attn.k_proj.weight"].float()).to(torch.bfloat16).view(s, HKV, D)
            v_ = F.linear(h.float(), weights[f"{p}.self_attn.v_proj.weight"].float()).to(torch.bfloat16).view(s, HKV, D)
            q_ = apply_rope(rmsnorm(q_, weights[f"{p}.self_attn.q_norm.weight"], EPS), pos, THETA, 1.0)
            k_ = apply_rope(rmsnorm(k_, weights[f"{p}.self_attn.k_norm.weight"], EPS), pos, THETA, 1.0)
            gqa = HQ // HKV
            attn_out = torch.zeros(s, HQ, D, dtype=torch.float32)
            for ti in range(s):
                for hi in range(HQ):
                    kvi = hi // gqa
                    scores = (q_[ti, hi].float() @ k_[: ti + 1, kvi].float().T) * SCALE
                    attn_out[ti, hi] = F.softmax(scores, dim=-1) @ v_[: ti + 1, kvi].float()
            o_ = F.linear(attn_out.to(torch.bfloat16).view(s, HQ * D).float(), weights[f"{p}.self_attn.o_proj.weight"].float()).to(torch.bfloat16)
            x = (x.float() + o_.float()).to(torch.bfloat16)

            # In Qwen3/Llama, post_attention_layernorm is the PRE-MLP norm!
            h = rmsnorm(x, weights[f"{p}.post_attention_layernorm.weight"], EPS)
            g_ = F.linear(h.float(), nvfp4_dq[f"{p}.mlp.gate_proj"].float()).to(torch.bfloat16)
            u_ = F.linear(h.float(), nvfp4_dq[f"{p}.mlp.up_proj"].float()).to(torch.bfloat16)
            dn = F.linear(swiglu(g_, u_).float(), nvfp4_dq[f"{p}.mlp.down_proj"].float()).to(torch.bfloat16)
            x = (x.float() + dn.float()).to(torch.bfloat16)

        last_h = rmsnorm(x[-1:], weights["model.norm.weight"], EPS)
        logits = F.linear(last_h.float(), nvfp4_dq["lm_head"].float()).squeeze(0)
        return int(logits.argmax().item())

    tmp = Path(tempfile.mkdtemp(prefix="smiddy_qwen3_e2e_"))
    try:
        bf16_w, tensors, nvfp4_dq = {}, {}, {}

        def add_bf16(name, tensor):
            t = tensor.to(torch.bfloat16).contiguous()
            bf16_w[name] = t
            tensors[name] = t

        def add_nvfp4(prefix, tensor):
            p, s, s2 = q.quantize_nvfp4_tensor(tensor.to(torch.bfloat16), mse_search=True)
            tensors[f"{prefix}.weight"] = p.contiguous()
            tensors[f"{prefix}.weight_scale"] = s.contiguous()
            tensors[f"{prefix}.weight_scale_2"] = s2.contiguous()
            nvfp4_dq[prefix] = q.dequantize_nvfp4_tensor(p, s, s2, out_dtype=torch.bfloat16)

        add_bf16("model.embed_tokens.weight", torch.randn(VOCAB, HIDDEN) * 0.05)
        add_bf16("model.norm.weight", 0.9 + 0.2 * torch.rand(HIDDEN))
        add_nvfp4("lm_head", torch.randn(VOCAB, HIDDEN) * 0.08)

        for li in range(2):
            p = f"model.layers.{li}"
            add_bf16(f"{p}.input_layernorm.weight", 0.85 + 0.3 * torch.rand(HIDDEN))
            add_bf16(f"{p}.post_attention_layernorm.weight", 0.85 + 0.3 * torch.rand(HIDDEN))
            add_bf16(f"{p}.self_attn.q_norm.weight", 0.85 + 0.3 * torch.rand(D))
            add_bf16(f"{p}.self_attn.k_norm.weight", 0.85 + 0.3 * torch.rand(D))
            add_bf16(f"{p}.self_attn.q_proj.weight", torch.randn(HQ * D, HIDDEN) * 0.1)
            add_bf16(f"{p}.self_attn.k_proj.weight", torch.randn(HKV * D, HIDDEN) * 0.1)
            add_bf16(f"{p}.self_attn.v_proj.weight", torch.randn(HKV * D, HIDDEN) * 0.1)
            add_bf16(f"{p}.self_attn.o_proj.weight", torch.randn(HIDDEN, HQ * D) * 0.1)
            add_nvfp4(f"{p}.mlp.gate_proj", torch.randn(FFN, HIDDEN) * 0.1)
            add_nvfp4(f"{p}.mlp.up_proj", torch.randn(FFN, HIDDEN) * 0.1)
            add_nvfp4(f"{p}.mlp.down_proj", torch.randn(HIDDEN, FFN) * 0.1)

        save_file(tensors, str(tmp / "model.safetensors"), metadata={"format": "pt"})
        (tmp / "config.json").write_text(json.dumps({
            "model_type": "qwen3",
            "num_hidden_layers": 2,
            "hidden_size": HIDDEN,
            "intermediate_size": FFN,
            "num_attention_heads": HQ,
            "num_key_value_heads": HKV,
            "head_dim": D,
            "vocab_size": VOCAB,
            "tie_word_embeddings": False,
            "rms_norm_eps": EPS,
            "rope_theta": THETA,
            "hidden_act": "silu",
            "eos_token_id": [151645, 151643],
        }, indent=2))

        prompt = [11, 23, 5, 67, 89, 14, 3, 101, 44, 72]
        gen_n = 12
        ref_seq, ref_out = list(prompt), []
        for _ in range(gen_n):
            nt = ref_forward(bf16_w, nvfp4_dq, ref_seq)
            ref_out.append(nt)
            ref_seq.append(nt)

        got1, st1 = run_smiddy(lib, tmp, prompt, gen_n, offload_mlps=1)
        print(f"[Qwen3]  PyTorch ref ({gen_n} tok): {ref_out}")
        print(f"[Qwen3]  offload=1   ({gen_n} tok): {got1} (prefill={st1.prefill_s*1000:.2f}ms decode={st1.decode_s*1000:.2f}ms)")
        assert got1 == ref_out, f"Qwen3 mismatch: ref={ref_out} got={got1}"
        print("PASS: Qwen3 ModelOpt NVFP4 E2E parity (12/12 with untied NVFP4 lm_head + offload=1!)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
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

    test_gemma4(lib)
    test_qwen3(lib)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
