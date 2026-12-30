#!/usr/bin/env python3
"""End-to-end ModelOpt NVFP4 MoE (`qwen3_moe`) parity test against libsmiddy_engine.so on GPU.

Builds a 2-layer synthetic `qwen3_moe` checkpoint matching `nvidia/Qwen3-30B-A3B-FP4`:
  - num_experts=8, top_k=2, hidden_size=256, moe_intermediate_size=256
  - HQ=4, HKV=2, head_dim=128, q_norm/k_norm, norm_topk_prob=True
  - Attention & experts in ModelOpt NVFP4 (W4A16 Marlin)
  - Router (`mlp.gate`), `embed_tokens`, `lm_head` in BF16

Tests BOTH `offload_mlps=0` (resident slabs) AND `offload_mlps=2` (pinned-host slabs)
across prefill (M=10) + 12 greedy decode steps and asserts EXACT 12/12 token match!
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
import verify_gemma4_e2e as v

HIDDEN = 256
MOE_FFN = 256
NUM_EXPERTS = 8
TOP_K = 2
HQ = 4
HKV = 2
D = 128
VOCAB = 128
EPS = 1e-6
THETA = 1000000.0
SCALE = 1.0 / math.sqrt(D)


def ref_forward(bf16_w: dict, dq: dict, token_ids: list[int]) -> int:
    s = len(token_ids)
    pos = torch.arange(s, dtype=torch.long)
    x = bf16_w["model.embed_tokens.weight"][token_ids].to(torch.bfloat16)
    for li in range(2):
        p = f"model.layers.{li}"
        h = v.rmsnorm(x, bf16_w[f"{p}.input_layernorm.weight"], EPS)
        q_ = F.linear(h.float(), dq[f"{p}.self_attn.q_proj"].float()).to(torch.bfloat16).view(s, HQ, D)
        k_ = F.linear(h.float(), dq[f"{p}.self_attn.k_proj"].float()).to(torch.bfloat16).view(s, HKV, D)
        v_ = F.linear(h.float(), dq[f"{p}.self_attn.v_proj"].float()).to(torch.bfloat16).view(s, HKV, D)
        q_ = v.apply_rope(v.rmsnorm(q_, bf16_w[f"{p}.self_attn.q_norm.weight"], EPS), pos, THETA, 1.0)
        k_ = v.apply_rope(v.rmsnorm(k_, bf16_w[f"{p}.self_attn.k_norm.weight"], EPS), pos, THETA, 1.0)
        gqa = HQ // HKV
        attn_out = torch.zeros(s, HQ, D, dtype=torch.float32)
        for ti in range(s):
            for hi in range(HQ):
                kvi = hi // gqa
                scores = (q_[ti, hi].float() @ k_[: ti + 1, kvi].float().T) * SCALE
                attn_out[ti, hi] = F.softmax(scores, dim=-1) @ v_[: ti + 1, kvi].float()
        o_ = F.linear(attn_out.to(torch.bfloat16).view(s, HQ * D).float(), dq[f"{p}.self_attn.o_proj"].float()).to(torch.bfloat16)
        x = (x.float() + o_.float()).to(torch.bfloat16)

        h = v.rmsnorm(x, bf16_w[f"{p}.post_attention_layernorm.weight"], EPS)
        router_logits = F.linear(h.float(), bf16_w[f"{p}.mlp.gate.weight"].float()).to(torch.bfloat16).float()
        probs = F.softmax(router_logits, dim=-1)
        topk_w, topk_i = torch.topk(probs, k=TOP_K, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

        moe_out = torch.zeros(s, HIDDEN, dtype=torch.float32)
        for ti in range(s):
            for ki in range(TOP_K):
                e = int(topk_i[ti, ki].item())
                w_e = float(topk_w[ti, ki].item())
                ep = f"{p}.mlp.experts.{e}"
                g_ = F.linear(h[ti : ti + 1].float(), dq[f"{ep}.gate_proj"].float()).to(torch.bfloat16)
                u_ = F.linear(h[ti : ti + 1].float(), dq[f"{ep}.up_proj"].float()).to(torch.bfloat16)
                dn = F.linear(v.swiglu(g_, u_).float(), dq[f"{ep}.down_proj"].float()).to(torch.bfloat16)
                moe_out[ti] += w_e * dn.squeeze(0).float()
        x = (x.float() + moe_out.to(torch.bfloat16).float()).to(torch.bfloat16)

    last_h = v.rmsnorm(x[-1:], bf16_w["model.norm.weight"], EPS)
    logits = F.linear(last_h.float(), bf16_w["lm_head.weight"].float()).squeeze(0)
    return int(logits.argmax().item())


def run_case(shared_s2: bool) -> None:
    torch.manual_seed(2026 if not shared_s2 else 2029)
    tmp = Path(tempfile.mkdtemp(prefix=f"smiddy_moe_e2e_{'fused' if shared_s2 else 'unfused'}_"))
    try:
        bf16_w, tensors, dq = {}, {}, {}

        def add_bf16(name: str, tensor: torch.Tensor):
            t = tensor.to(torch.bfloat16).contiguous()
            bf16_w[name] = t
            tensors[name] = t

        def add_nvfp4(prefix: str, tensor: torch.Tensor, forced_s2: torch.Tensor | None = None):
            p, s, s2 = q.quantize_nvfp4_tensor(tensor.to(torch.bfloat16), mse_search=(forced_s2 is None))
            if forced_s2 is not None:
                s2 = forced_s2.clone().contiguous()
            tensors[f"{prefix}.weight"] = p.contiguous()
            tensors[f"{prefix}.weight_scale"] = s.contiguous()
            tensors[f"{prefix}.weight_scale_2"] = s2.contiguous()
            dq[prefix] = q.dequantize_nvfp4_tensor(p, s, s2, out_dtype=torch.bfloat16)

        add_bf16("model.embed_tokens.weight", torch.randn(VOCAB, HIDDEN) * 0.05)
        add_bf16("model.norm.weight", 0.9 + 0.2 * torch.rand(HIDDEN))
        add_bf16("lm_head.weight", torch.randn(VOCAB, HIDDEN) * 0.08)

        for li in range(2):
            p = f"model.layers.{li}"
            add_bf16(f"{p}.input_layernorm.weight", 0.85 + 0.3 * torch.rand(HIDDEN))
            add_bf16(f"{p}.post_attention_layernorm.weight", 0.85 + 0.3 * torch.rand(HIDDEN))
            add_bf16(f"{p}.self_attn.q_norm.weight", 0.85 + 0.3 * torch.rand(D))
            add_bf16(f"{p}.self_attn.k_norm.weight", 0.85 + 0.3 * torch.rand(D))
            if shared_s2:
                q_w = torch.randn(HQ * D, HIDDEN) * 0.1
                k_w = torch.randn(HKV * D, HIDDEN) * 0.1
                v_w = torch.randn(HKV * D, HIDDEN) * 0.1
                _, _, qkv_s2 = q.quantize_nvfp4_tensor(torch.cat([q_w, k_w, v_w], dim=0).to(torch.bfloat16), mse_search=False)
                add_nvfp4(f"{p}.self_attn.q_proj", q_w, qkv_s2)
                add_nvfp4(f"{p}.self_attn.k_proj", k_w, qkv_s2)
                add_nvfp4(f"{p}.self_attn.v_proj", v_w, qkv_s2)
            else:
                add_nvfp4(f"{p}.self_attn.q_proj", torch.randn(HQ * D, HIDDEN) * 0.1)
                add_nvfp4(f"{p}.self_attn.k_proj", torch.randn(HKV * D, HIDDEN) * 0.1)
                add_nvfp4(f"{p}.self_attn.v_proj", torch.randn(HKV * D, HIDDEN) * 0.1)
            add_nvfp4(f"{p}.self_attn.o_proj", torch.randn(HIDDEN, HQ * D) * 0.1)
            add_bf16(f"{p}.mlp.gate.weight", torch.randn(NUM_EXPERTS, HIDDEN) * 0.15)
            for e in range(NUM_EXPERTS):
                ep = f"{p}.mlp.experts.{e}"
                if shared_s2:
                    g_w = torch.randn(MOE_FFN, HIDDEN) * 0.1
                    u_w = torch.randn(MOE_FFN, HIDDEN) * 0.1
                    _, _, gu_s2 = q.quantize_nvfp4_tensor(torch.cat([g_w, u_w], dim=0).to(torch.bfloat16), mse_search=False)
                    add_nvfp4(f"{ep}.gate_proj", g_w, gu_s2)
                    add_nvfp4(f"{ep}.up_proj", u_w, gu_s2)
                else:
                    add_nvfp4(f"{ep}.gate_proj", torch.randn(MOE_FFN, HIDDEN) * 0.1)
                    add_nvfp4(f"{ep}.up_proj", torch.randn(MOE_FFN, HIDDEN) * 0.1)
                add_nvfp4(f"{ep}.down_proj", torch.randn(HIDDEN, MOE_FFN) * 0.1)

        save_file(tensors, str(tmp / "model.safetensors"), metadata={"format": "pt"})
        (tmp / "config.json").write_text(json.dumps({
            "model_type": "qwen3_moe",
            "num_hidden_layers": 2,
            "hidden_size": HIDDEN,
            "intermediate_size": 1024,
            "moe_intermediate_size": MOE_FFN,
            "num_experts": NUM_EXPERTS,
            "num_experts_per_tok": TOP_K,
            "norm_topk_prob": True,
            "num_attention_heads": HQ,
            "num_key_value_heads": HKV,
            "head_dim": D,
            "vocab_size": VOCAB,
            "tie_word_embeddings": False,
            "rms_norm_eps": EPS,
            "rope_theta": THETA,
            "hidden_act": "silu",
            "eos_token_id": 151645,
        }, indent=2))

        prompt = [3, 19, 44, 7, 102, 15, 81, 29, 63, 11]
        gen_n = 12
        ref_seq, ref_out = list(prompt), []
        for _ in range(gen_n):
            nt = ref_forward(bf16_w, dq, ref_seq)
            ref_out.append(nt)
            ref_seq.append(nt)

        lib = ctypes.CDLL(v.LIB_PATH)
        lib.smiddy_default_config.argtypes = [ctypes.c_char_p]
        lib.smiddy_default_config.restype = v.SmiddyEngineConfig
        lib.smiddy_engine_create.argtypes = [ctypes.POINTER(v.SmiddyEngineConfig), ctypes.c_char_p, ctypes.c_size_t]
        lib.smiddy_engine_create.restype = ctypes.c_void_p
        lib.smiddy_engine_generate.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, v.TOKEN_CB, ctypes.c_void_p, ctypes.POINTER(v.SmiddyStats),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.smiddy_engine_generate.restype = ctypes.c_int32
        lib.smiddy_engine_destroy.argtypes = [ctypes.c_void_p]

        tag = "fused_qkv+gu" if shared_s2 else "unfused"
        got0, st0 = v.run_smiddy(lib, tmp, prompt, gen_n, offload_mlps=0)
        got2, st2 = v.run_smiddy(lib, tmp, prompt, gen_n, offload_mlps=2)
        print(f"[Qwen3-MoE {tag}] PyTorch ref ({gen_n} tok): {ref_out}")
        print(f"[Qwen3-MoE {tag}] offload=0   ({gen_n} tok): {got0} (prefill={st0.prefill_s*1000:.2f}ms decode={st0.decode_s*1000:.2f}ms)")
        print(f"[Qwen3-MoE {tag}] offload=2   ({gen_n} tok): {got2} (prefill={st2.prefill_s*1000:.2f}ms decode={st2.decode_s*1000:.2f}ms)")
        assert got0 == ref_out, f"Qwen3-MoE {tag} offload=0 mismatch: ref={ref_out} got={got0}"
        assert got2 == ref_out, f"Qwen3-MoE {tag} offload=2 mismatch: ref={ref_out} got={got2}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    run_case(shared_s2=False)
    run_case(shared_s2=True)
    print("PASS: Qwen3-MoE ModelOpt NVFP4 E2E parity (12/12 across unfused + fused, resident + offloaded!)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
