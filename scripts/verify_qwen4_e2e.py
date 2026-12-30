#!/usr/bin/env python3
"""End-to-end Qwen4 hybrid MoE (`qwen4_moe`) parity test against libsmiddy_engine.so on GPU.

Builds a 2-layer synthetic `qwen4_moe` checkpoint exercising EVERY Qwen4 primitive:
  - Layer 0: GatedDeltaNet (`n_k=2, n_v=4, dk=64, dv=64, conv_k=4, sigmoid gate`) +
             MoE (`E=8, top_k=2, moe_ffn=64`) + `shared_expert` (512->64) + `shared_expert_gate` +
             `hc_count=4, hc_lowrank=32` hyper-connections (norm_1plus)
  - Layer 1: Host-mmap FP8 E4M3 PLE hashed n-gram module (`ple_layer_ids=[2]`, 4 shards,
             `ngram_size=3, heads_per_ngram=2, conv_k=4, dilation=3`) +
             Full attention (`Hq=4, Hkv=2, D=128, partial_rotary=0.5`, output sigmoid gate,
             `QSAIndexer` with `indexer_budget=8, compress_ratio=4, n_heads=2, head_dim=64`) +
             MoE + `shared_expert` + hyper-connections
  - Final `hyper_connection_mixer` + untied NVFP4 `lm_head` + host-mmap `embed_tokens`

Tests prefill (M=12, crossing indexer_budget=8!) + 12 greedy decode steps for BOTH
`offload_mlps=0` (resident) AND `offload_mlps=2` (offloaded), asserting EXACT 12/12 match!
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

H = 256
HC = 4
HC_LR = 32
HC_H = HC * H
NK = 2
NV = 4
DK = 64
DV = 64
KD = NK * DK
VD = NV * DV
QKV_D = 2 * KD + VD
CONV_K = 4

HQ = 4
HKV = 2
D = 128
PARTIAL_ROT = 0.5
ROT_D = int(D * PARTIAL_ROT)

IDX_NH = 2
IDX_D = 64
IDX_BUDGET = 8
IDX_RATIO = 4

E = 8
TOP_K = 2
MOE_FFN = 64
SH_FFN = 64
VOCAB = 128
EOS = 127
EPS = 1e-6
THETA = 1000000.0

PLE_DIM = 128
NGRAM_SIZE = 3
HEADS_PER_NG = 2
NG_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NG  # 4
NG_HD = PLE_DIM // NG_HEADS                 # 32
PLE_SHARDS = 4
PLE_ROWS_PER_SHARD = 128


def rmsnorm_1plus(x: torch.Tensor, w: torch.Tensor, eps: float = EPS, group_size: int | None = None) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    if group_size is not None:
        xf = xf.unflatten(-1, (-1, group_size))
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (xf * inv).flatten(-2) * (1.0 + w.float())
    else:
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (xf * inv) * (1.0 + w.float())
    return out.to(dt)


def rmsnorm_plain(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(dt)


def rope_partial(x: torch.Tensor, pos: torch.Tensor, theta: float, rotary_dim: int) -> torch.Tensor:
    # x: [S, nH, D]
    half = rotary_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / float(rotary_dim)))
    ang = pos.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [S, half]
    cos = ang.cos().unsqueeze(1)
    sin = ang.sin().unsqueeze(1)
    xf = x.float()
    xr, xn = xf[..., :rotary_dim], xf[..., rotary_dim:]
    x1, x2 = xr[..., :half], xr[..., half:]
    rot = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    return torch.cat((rot, xn), dim=-1).to(x.dtype)


def hc_mix_in(x_hc, norm_w, down_w, up_w, inj_w=None):
    hn = rmsnorm_1plus(x_hc, norm_w, EPS, group_size=H)
    mw = F.silu(F.linear(hn.float(), down_w.float()) / float(HC))
    mw = torch.sigmoid(F.linear(mw, up_w.float())).unflatten(-1, (HC, H))
    mixed = (mw * hn.float().unflatten(-1, (HC, H))).mean(dim=-2).to(torch.bfloat16)
    if inj_w is None:
        return mixed
    inj = 2.0 * torch.sigmoid(F.linear(hn.float(), inj_w.float()) / float(HC))
    return mixed, inj


def hc_inject(x_hc, sub_out, inj):
    return (x_hc.float() + (sub_out.float().unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)).to(torch.bfloat16)


def ple_hash_gather(token_ids: list[int], mults, head_vs, head_offs, full_tbl_f32):
    S = len(token_ids)
    ctx = NGRAM_SIZE - 1
    hist = [EOS] * ctx + list(token_ids)
    seg_start = [0] * len(hist)
    last_eos = -1
    for i, t in enumerate(hist):
        seg_start[i] = last_eos + 1
        if t == EOS:
            last_eos = i
    out = torch.zeros(S, PLE_DIM, dtype=torch.float32)
    mask64 = (1 << 64) - 1
    for m in range(S):
        p = ctx + m
        shifted = []
        for s in range(NGRAM_SIZE):
            if (p - seg_start[p]) >= s and (p - s) >= 0:
                shifted.append(int(hist[p - s]))
            else:
                shifted.append(EOS)
        for ng in range(2, NGRAM_SIZE + 1):
            mixed = (shifted[0] * int(mults[0].item())) & mask64
            for s in range(1, ng):
                mixed ^= (shifted[s] * int(mults[s].item())) & mask64
            # Signed int64
            if mixed >= (1 << 63):
                mixed -= (1 << 64)
            h0 = (ng - 2) * HEADS_PER_NG
            for hi in range(h0, h0 + HEADS_PER_NG):
                vsz = int(head_vs[hi].item())
                rem = mixed % vsz
                gid = rem + int(head_offs[hi].item())
                out[m, hi * NG_HD : (hi + 1) * NG_HD] = full_tbl_f32[gid]
    return out.to(torch.bfloat16)


def ref_forward(bw, dq, ple_tbl_f32, token_ids: list[int]) -> int:
    S = len(token_ids)
    pos = torch.arange(S, dtype=torch.long)
    x = bw["model.language_model.embed_tokens.weight"][token_ids].to(torch.bfloat16)
    x_hc = x.repeat(1, HC)

    for li in range(2):
        p = f"model.language_model.layers.{li}"
        if li == 1:
            emb = ple_hash_gather(
                token_ids,
                bw[f"{p}.ple.ple_embedding.layer_multipliers"],
                bw[f"{p}.ple.ple_embedding.ngram_heads_vocab_sizes"],
                bw[f"{p}.ple.ple_embedding.ngram_heads_offsets"],
                ple_tbl_f32,
            )
            kn = rmsnorm_1plus(
                F.linear(emb.float(), bw[f"{p}.ple.key_proj.weight"].float()).to(torch.bfloat16),
                bw[f"{p}.ple.norm_key.weight"], EPS, group_size=H,
            ).float().unflatten(-1, (HC, H))
            val = F.linear(emb.float(), bw[f"{p}.ple.value_proj.weight"].float()).to(torch.bfloat16).float()
            qn = rmsnorm_1plus(x_hc, bw[f"{p}.ple.norm_query.weight"], EPS, group_size=H).float().unflatten(-1, (HC, H))
            g = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(H)
            gs = g.abs().clamp_min(1e-6).sqrt() * g.sign()
            gv = (torch.sigmoid(gs) * val.unsqueeze(-2)).flatten(-2).to(torch.bfloat16)
            gvn = rmsnorm_1plus(gv, bw[f"{p}.ple.norm_conv.weight"], EPS, group_size=HC_H // HC).float()
            cw = bw[f"{p}.ple.conv1d.weight"].float()  # [HC_H, 1, CONV_K]
            dil = NGRAM_SIZE
            pad = (CONV_K - 1) * dil
            cv = F.conv1d(gvn.T.unsqueeze(0), cw, padding=pad, groups=HC_H, dilation=dil)[0, :, :S].T
            cv = F.silu(cv)
            x_hc = (x_hc.float() + gv.float() + cv).to(torch.bfloat16)

        h, inj = hc_mix_in(
            x_hc,
            bw[f"{p}.attn_hyper_connection.hc_norm.weight"],
            bw[f"{p}.attn_hyper_connection.input_mix_weight_down.weight"],
            bw[f"{p}.attn_hyper_connection.input_mix_weight_up.weight"],
            bw[f"{p}.attn_hyper_connection.block_inject_weight.weight"],
        )
        if li == 0:
            lp = f"{p}.linear_attn"
            qkv = F.linear(h.float(), dq[f"{lp}.in_proj_qkv"].float()).to(torch.bfloat16).float()
            z = F.linear(h.float(), dq[f"{lp}.in_proj_z"].float()).to(torch.bfloat16).view(S, NV, DV)
            a = F.linear(h.float(), bw[f"{lp}.in_proj_a.weight"].float()).to(torch.bfloat16).float()
            b = F.linear(h.float(), bw[f"{lp}.in_proj_b.weight"].float()).to(torch.bfloat16).float()
            cw = bw[f"{lp}.conv1d.weight"].float()
            qkv = F.silu(F.conv1d(qkv.T.unsqueeze(0), cw, padding=CONV_K - 1, groups=QKV_D)[0, :, :S].T)
            q_t = qkv[:, :KD].view(S, NK, DK)
            k_t = qkv[:, KD : 2 * KD].view(S, NK, DK)
            v_t = qkv[:, 2 * KD :].view(S, NV, DV)
            q_t = q_t.repeat_interleave(NV // NK, dim=1)
            k_t = k_t.repeat_interleave(NV // NK, dim=1)
            q_t = q_t * torch.rsqrt((q_t * q_t).sum(-1, keepdim=True) + 1e-6) * (DK ** -0.5)
            k_t = k_t * torch.rsqrt((k_t * k_t).sum(-1, keepdim=True) + 1e-6)
            A_log = bw[f"{lp}.A_log"].float()
            dt_b = bw[f"{lp}.dt_bias"].float()
            S_st = torch.zeros(NV, DK, DV, dtype=torch.float32)
            out_y = torch.zeros(S, NV, DV, dtype=torch.float32)
            for t in range(S):
                g_t = -A_log.exp() * F.softplus(a[t] + dt_b)
                S_st = S_st * g_t.exp()[:, None, None]
                mem = (S_st * k_t[t, :, :, None]).sum(dim=1)
                dl = (v_t[t] - mem) * torch.sigmoid(b[t])[:, None]
                S_st = S_st + k_t[t, :, :, None] * dl[:, None, :]
                out_y[t] = (S_st * q_t[t, :, :, None]).sum(dim=1)
            yn = rmsnorm_plain(out_y.to(torch.bfloat16), bw[f"{lp}.norm.weight"], EPS).float()
            yn = (yn * torch.sigmoid(z.float())).to(torch.bfloat16).view(S, VD)
            sub = F.linear(yn.float(), dq[f"{lp}.out_proj"].float()).to(torch.bfloat16)
        else:
            sp = f"{p}.self_attn"
            qg = F.linear(h.float(), dq[f"{sp}.q_proj"].float()).to(torch.bfloat16).view(S, HQ, 2 * D)
            q_ = qg[..., :D]
            gate_ = qg[..., D:].reshape(S, HQ * D)
            k_ = F.linear(h.float(), dq[f"{sp}.k_proj"].float()).to(torch.bfloat16).view(S, HKV, D)
            v_ = F.linear(h.float(), dq[f"{sp}.v_proj"].float()).to(torch.bfloat16).view(S, HKV, D)
            q_ = rope_partial(rmsnorm_1plus(q_, bw[f"{sp}.q_norm.weight"], EPS), pos, THETA, ROT_D)
            k_ = rope_partial(rmsnorm_1plus(k_, bw[f"{sp}.k_norm.weight"], EPS), pos, THETA, ROT_D)

            ip = f"{sp}.indexer"
            iqk = F.linear(h.float(), bw[f"{ip}.index_qk_proj.weight"].float()).to(torch.bfloat16)
            iq = iqk[:, : IDX_NH * IDX_D].view(S, IDX_NH, IDX_D)
            ik = iqk[:, IDX_NH * IDX_D :].view(S, IDX_D)
            iq = rope_partial(rmsnorm_1plus(iq, bw[f"{ip}.q_layernorm.weight"], EPS), pos, THETA, ROT_D)
            n_g = S // IDX_RATIO
            if n_g > 0:
                kg = ik[: n_g * IDX_RATIO].view(n_g, IDX_RATIO, IDX_D).float().mean(dim=1).to(torch.bfloat16)
                kg = rmsnorm_1plus(kg, bw[f"{ip}.k_layernorm.weight"], EPS).unsqueeze(1)
                kg = rope_partial(kg, torch.arange(n_g) * IDX_RATIO, THETA, ROT_D).squeeze(1)

            gqa = HQ // HKV
            scale = D ** -0.5
            ao = torch.zeros(S, HQ, D, dtype=torch.float32)
            for t in range(S):
                if t + 1 > IDX_BUDGET:
                    nc = (t + 1) // IDX_RATIO
                    gb = IDX_BUDGET // IDX_RATIO
                    sc_g = (iq[t].float() @ kg[:nc].float().T).relu().sum(dim=0) / math.sqrt(IDX_D)
                    if nc > gb:
                        topg = torch.topk(sc_g, k=gb).indices.tolist()
                    else:
                        topg = list(range(nc))
                    sel = [g * IDX_RATIO + r for g in topg for r in range(IDX_RATIO)]
                    sel.extend(range(nc * IDX_RATIO, t + 1))
                else:
                    sel = list(range(t + 1))
                idx_t = torch.tensor(sel, dtype=torch.long)
                for hi in range(HQ):
                    kvi = hi // gqa
                    scores = (q_[t, hi].float() @ k_[idx_t, kvi].float().T) * scale
                    ao[t, hi] = F.softmax(scores, dim=-1) @ v_[idx_t, kvi].float()
            ao = (ao.to(torch.bfloat16).view(S, HQ * D).float() * torch.sigmoid(gate_.float())).to(torch.bfloat16)
            sub = F.linear(ao.float(), dq[f"{sp}.o_proj"].float()).to(torch.bfloat16)

        x_hc = hc_inject(x_hc, sub, inj)

        h, inj = hc_mix_in(
            x_hc,
            bw[f"{p}.mlp_hyper_connection.hc_norm.weight"],
            bw[f"{p}.mlp_hyper_connection.input_mix_weight_down.weight"],
            bw[f"{p}.mlp_hyper_connection.input_mix_weight_up.weight"],
            bw[f"{p}.mlp_hyper_connection.block_inject_weight.weight"],
        )
        rl = F.linear(h.float(), bw[f"{p}.mlp.gate.weight"].float()).to(torch.bfloat16).float()
        probs = F.softmax(rl, dim=-1)
        tw, ti = torch.topk(probs, k=TOP_K, dim=-1)
        tw = tw / tw.sum(dim=-1, keepdim=True)
        moe_out = torch.zeros(S, H, dtype=torch.float32)
        for m in range(S):
            for ki in range(TOP_K):
                ei = int(ti[m, ki].item())
                ep = f"{p}.mlp.experts.{ei}"
                g_ = F.linear(h[m : m + 1].float(), dq[f"{ep}.gate_proj"].float()).to(torch.bfloat16)
                u_ = F.linear(h[m : m + 1].float(), dq[f"{ep}.up_proj"].float()).to(torch.bfloat16)
                dn = F.linear(v.swiglu(g_, u_).float(), dq[f"{ep}.down_proj"].float()).to(torch.bfloat16)
                moe_out[m] += float(tw[m, ki].item()) * dn.squeeze(0).float()

        sep = f"{p}.mlp.shared_expert"
        sg = F.linear(h.float(), dq[f"{sep}.gate_proj"].float()).to(torch.bfloat16)
        su = F.linear(h.float(), dq[f"{sep}.up_proj"].float()).to(torch.bfloat16)
        sdn = F.linear(v.swiglu(sg, su).float(), dq[f"{sep}.down_proj"].float()).to(torch.bfloat16)
        sgate = torch.sigmoid(F.linear(h.float(), bw[f"{p}.mlp.shared_expert_gate.weight"].float()))
        mlp_tot = (moe_out + sgate * sdn.float()).to(torch.bfloat16)
        x_hc = hc_inject(x_hc, mlp_tot, inj)

    last_h = hc_mix_in(
        x_hc[-1:],
        bw["model.language_model.hyper_connection_mixer.hc_norm.weight"],
        bw["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"],
        bw["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"],
    )
    logits = F.linear(last_h.float(), dq["lm_head"].float()).squeeze(0)
    return int(logits.argmax().item())


def main() -> int:
    torch.manual_seed(2027)
    tmp = Path(tempfile.mkdtemp(prefix="smiddy_qwen4_e2e_"))
    try:
        bw, tensors, dq = {}, {}, {}

        def add_bf16(name: str, t: torch.Tensor):
            tb = t.to(torch.bfloat16).contiguous()
            bw[name] = tb
            tensors[name] = tb

        def add_nvfp4(prefix: str, t: torch.Tensor):
            p, s, s2 = q.quantize_nvfp4_tensor(t.to(torch.bfloat16), mse_search=False)
            tensors[f"{prefix}.weight"] = p.contiguous()
            tensors[f"{prefix}.weight_scale"] = s.contiguous()
            tensors[f"{prefix}.weight_scale_2"] = s2.contiguous()
            dq[prefix] = q.dequantize_nvfp4_tensor(p, s, s2, out_dtype=torch.bfloat16)

        def add_hc(prefix: str, use_combine: bool = True):
            add_bf16(f"{prefix}.hc_norm.weight", torch.randn(HC_H) * 0.1)
            add_bf16(f"{prefix}.input_mix_weight_down.weight", torch.randn(HC_LR, HC_H) * 0.05)
            add_bf16(f"{prefix}.input_mix_weight_up.weight", torch.randn(HC_H, HC_LR) * 0.05)
            if use_combine:
                add_bf16(f"{prefix}.block_inject_weight.weight", torch.randn(HC, HC_H) * 0.05)

        add_bf16("model.language_model.embed_tokens.weight", torch.randn(VOCAB, H) * 0.08)
        add_nvfp4("lm_head", torch.randn(VOCAB, H) * 0.1)
        add_hc("model.language_model.hyper_connection_mixer", use_combine=False)

        # Build PLE FP8 E4M3 sharded table.
        total_ple_rows = PLE_SHARDS * PLE_ROWS_PER_SHARD
        ple_tbl_f32 = torch.zeros(total_ple_rows, NG_HD, dtype=torch.float32)

        for li in range(2):
            p = f"model.language_model.layers.{li}"
            add_hc(f"{p}.attn_hyper_connection", True)
            add_hc(f"{p}.mlp_hyper_connection", True)
            if li == 0:
                lp = f"{p}.linear_attn"
                add_nvfp4(f"{lp}.in_proj_qkv", torch.randn(QKV_D, H) * 0.1)
                add_nvfp4(f"{lp}.in_proj_z", torch.randn(VD, H) * 0.1)
                add_nvfp4(f"{lp}.out_proj", torch.randn(H, VD) * 0.1)
                add_bf16(f"{lp}.in_proj_a.weight", torch.randn(NV, H) * 0.1)
                add_bf16(f"{lp}.in_proj_b.weight", torch.randn(NV, H) * 0.1)
                add_bf16(f"{lp}.conv1d.weight", torch.randn(QKV_D, 1, CONV_K) * 0.15)
                add_bf16(f"{lp}.norm.weight", 0.8 + 0.4 * torch.rand(DV))
                add_bf16(f"{lp}.A_log", -1.0 + 0.5 * torch.randn(NV))
                add_bf16(f"{lp}.dt_bias", 0.1 * torch.randn(NV))
            else:
                pp = f"{p}.ple"
                ep = f"{pp}.ple_embedding"
                mults = torch.tensor([1315423911, 2654435761, 40503], dtype=torch.int64)
                head_vs = torch.tensor([127, 113, 109, 107], dtype=torch.int64)
                head_offs = torch.tensor([0, 127, 240, 349], dtype=torch.int64)
                bw[f"{ep}.layer_multipliers"] = mults
                bw[f"{ep}.ngram_heads_vocab_sizes"] = head_vs
                bw[f"{ep}.ngram_heads_offsets"] = head_offs
                tensors[f"{ep}.layer_multipliers"] = mults
                tensors[f"{ep}.ngram_heads_vocab_sizes"] = head_vs
                tensors[f"{ep}.ngram_heads_offsets"] = head_offs
                for si in range(PLE_SHARDS):
                    raw = torch.randn(PLE_ROWS_PER_SHARD, NG_HD) * 0.25
                    sc = (raw.abs().max() / 448.0).clamp_min(1e-6).to(torch.float32)
                    qf = (raw / sc).to(torch.float8_e4m3fn)
                    tensors[f"{ep}.ngram_embedding.shard_{si}.weight"] = qf.contiguous()
                    tensors[f"{ep}.ngram_embedding.shard_{si}.weight_scale"] = sc.contiguous()
                    r0 = si * PLE_ROWS_PER_SHARD
                    ple_tbl_f32[r0 : r0 + PLE_ROWS_PER_SHARD] = qf.float() * sc
                add_bf16(f"{pp}.key_proj.weight", torch.randn(HC_H, PLE_DIM) * 0.08)
                add_bf16(f"{pp}.value_proj.weight", torch.randn(H, PLE_DIM) * 0.08)
                add_bf16(f"{pp}.norm_key.weight", torch.randn(HC_H) * 0.1)
                add_bf16(f"{pp}.norm_query.weight", torch.randn(HC_H) * 0.1)
                add_bf16(f"{pp}.norm_conv.weight", torch.randn(HC_H) * 0.1)
                add_bf16(f"{pp}.conv1d.weight", torch.randn(HC_H, 1, CONV_K) * 0.1)

                sp = f"{p}.self_attn"
                add_nvfp4(f"{sp}.q_proj", torch.randn(HQ * D * 2, H) * 0.1)
                add_nvfp4(f"{sp}.k_proj", torch.randn(HKV * D, H) * 0.1)
                add_nvfp4(f"{sp}.v_proj", torch.randn(HKV * D, H) * 0.1)
                add_nvfp4(f"{sp}.o_proj", torch.randn(H, HQ * D) * 0.1)
                add_bf16(f"{sp}.q_norm.weight", torch.randn(D) * 0.1)
                add_bf16(f"{sp}.k_norm.weight", torch.randn(D) * 0.1)
                ip = f"{sp}.indexer"
                add_bf16(f"{ip}.index_qk_proj.weight", torch.randn((IDX_NH + 1) * IDX_D, H) * 0.1)
                add_bf16(f"{ip}.q_layernorm.weight", torch.randn(IDX_D) * 0.1)
                add_bf16(f"{ip}.k_layernorm.weight", torch.randn(IDX_D) * 0.1)

            add_bf16(f"{p}.mlp.gate.weight", torch.randn(E, H) * 0.15)
            for ei in range(E):
                ep = f"{p}.mlp.experts.{ei}"
                add_nvfp4(f"{ep}.gate_proj", torch.randn(MOE_FFN, H) * 0.1)
                add_nvfp4(f"{ep}.up_proj", torch.randn(MOE_FFN, H) * 0.1)
                add_nvfp4(f"{ep}.down_proj", torch.randn(H, MOE_FFN) * 0.1)
            sep = f"{p}.mlp.shared_expert"
            add_nvfp4(f"{sep}.gate_proj", torch.randn(SH_FFN, H) * 0.1)
            add_nvfp4(f"{sep}.up_proj", torch.randn(SH_FFN, H) * 0.1)
            add_nvfp4(f"{sep}.down_proj", torch.randn(H, SH_FFN) * 0.1)
            add_bf16(f"{p}.mlp.shared_expert_gate.weight", torch.randn(1, H) * 0.2)

        save_file(tensors, str(tmp / "model.safetensors"), metadata={"format": "pt"})
        (tmp / "config.json").write_text(json.dumps({
            "model_type": "qwen4_moe",
            "tie_word_embeddings": False,
            "text_config": {
                "model_type": "qwen4_moe_text",
                "num_hidden_layers": 2,
                "hidden_size": H,
                "hc_count": HC,
                "hc_lowrank": HC_LR,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_conv_kernel_dim": CONV_K,
                "linear_key_head_dim": DK,
                "linear_num_key_heads": NK,
                "linear_value_head_dim": DV,
                "linear_num_value_heads": NV,
                "output_gate_type": "sigmoid",
                "num_attention_heads": HQ,
                "num_key_value_heads": HKV,
                "head_dim": D,
                "partial_rotary_factor": PARTIAL_ROT,
                "rope_parameters": {"rope_theta": THETA, "partial_rotary_factor": PARTIAL_ROT, "rope_type": "default"},
                "indexer_n_heads": IDX_NH,
                "indexer_kv_heads": 1,
                "indexer_head_dim": IDX_D,
                "indexer_budget": IDX_BUDGET,
                "indexer_compress_ratio": IDX_RATIO,
                "ple_layer_ids": [2],
                "ple_embed_dim": PLE_DIM,
                "ple_conv_kernel_size": CONV_K,
                "ngram_size": NGRAM_SIZE,
                "heads_per_ngram": HEADS_PER_NG,
                "split_ngram_parts": PLE_SHARDS,
                "num_experts": E,
                "num_experts_per_tok": TOP_K,
                "moe_intermediate_size": MOE_FFN,
                "shared_expert_intermediate_size": SH_FFN,
                "vocab_size": VOCAB,
                "eos_token_id": EOS,
                "tie_word_embeddings": False,
                "rms_norm_eps": EPS,
                "hidden_act": "silu",
            },
        }, indent=2))

        prompt = [5, 19, 44, 7, 102, 15, 81, 29, 63, 11, 52, 9]  # M=12 > IDX_BUDGET=8!
        gen_n = 12
        ref_seq, ref_out = list(prompt), []
        for _ in range(gen_n):
            nt = ref_forward(bw, dq, ple_tbl_f32, ref_seq)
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

        got0, st0 = v.run_smiddy(lib, tmp, prompt, gen_n, offload_mlps=0)
        got2, st2 = v.run_smiddy(lib, tmp, prompt, gen_n, offload_mlps=2)
        print(f"[Qwen4] PyTorch ref ({gen_n} tok): {ref_out}")
        print(f"[Qwen4] offload=0   ({gen_n} tok): {got0} (prefill={st0.prefill_s*1000:.2f}ms decode={st0.decode_s*1000:.2f}ms)")
        print(f"[Qwen4] offload=2   ({gen_n} tok): {got2} (prefill={st2.prefill_s*1000:.2f}ms decode={st2.decode_s*1000:.2f}ms)")
        assert got0 == ref_out, f"Qwen4 offload=0 mismatch: ref={ref_out} got={got0}"
        assert got2 == ref_out, f"Qwen4 offload=2 mismatch: ref={ref_out} got={got2}"

        # Sprint 4C-2C: attach a synthetic DFlash2DraftModel companion (conv + candidate selector + target lm_head)
        # and verify exact 12/12 parity across speculative verify/reject stateful rollback (GDN + PLE + QSA)!
        asst_dir = Path(str(tmp) + "-assistant")
        asst_dir.mkdir(parents=True, exist_ok=True)
        dt = {}
        def df_bf16(name, t):
            dt[name] = t.to(torch.bfloat16).contiguous()
        sel_rank = 32
        sel_topk = 8
        conv_grp = 16
        conv_out = 4 * (H // conv_grp)
        df_bf16("fc.weight", torch.randn(H, H) * 0.05)
        df_bf16("hidden_norm.weight", torch.ones(H))
        df_bf16("norm.weight", torch.ones(H))
        df_bf16("candidate_selector.hidden_projection.weight", torch.randn(sel_rank, H) * 0.05)
        df_bf16("candidate_selector.predecessor_codebook", torch.randn(VOCAB, sel_rank) * 0.05)
        df_bf16("candidate_selector.successor_codebook", torch.randn(VOCAB, sel_rank) * 0.05)
        lp = "layers.0"
        df_bf16(f"{lp}.input_layernorm.weight", torch.ones(H))
        df_bf16(f"{lp}.post_attention_layernorm.weight", torch.ones(H))
        df_bf16(f"{lp}.self_attn.q_proj.weight", torch.randn(HQ * 64, H) * 0.05)
        df_bf16(f"{lp}.self_attn.k_proj.weight", torch.randn(HKV * 64, H) * 0.05)
        df_bf16(f"{lp}.self_attn.v_proj.weight", torch.randn(HKV * 64, H) * 0.05)
        df_bf16(f"{lp}.self_attn.o_proj.weight", torch.randn(H, HQ * 64) * 0.05)
        df_bf16(f"{lp}.self_attn.q_norm.weight", torch.ones(64))
        df_bf16(f"{lp}.self_attn.k_norm.weight", torch.ones(64))
        df_bf16(f"{lp}.mlp.gate_proj.weight", torch.randn(H, H) * 0.05)
        df_bf16(f"{lp}.mlp.up_proj.weight", torch.randn(H, H) * 0.05)
        df_bf16(f"{lp}.mlp.down_proj.weight", torch.randn(H, H) * 0.05)
        base_k = torch.zeros(2, 2, H)
        base_k[:, 0] = 1.0
        df_bf16(f"{lp}.attention_conv.base_kernel", base_k)
        df_bf16(f"{lp}.attention_conv.kernel_projection.weight", torch.randn(conv_out, H) * 0.02)
        df_bf16(f"{lp}.mlp_conv.base_kernel", base_k)
        df_bf16(f"{lp}.mlp_conv.kernel_projection.weight", torch.randn(conv_out, H) * 0.02)
        save_file(dt, str(asst_dir / "model.safetensors"), metadata={"format": "pt"})
        (asst_dir / "config.json").write_text(json.dumps({
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": H,
            "intermediate_size": H,
            "num_hidden_layers": 1,
            "num_attention_heads": HQ,
            "num_key_value_heads": HKV,
            "head_dim": 64,
            "vocab_size": VOCAB,
            "rms_norm_eps": EPS,
            "is_causal": True,
            "layer_types": ["sliding_attention"],
            "sliding_window": 32,
            "rope_theta": THETA,
            "has_embed_tokens": False,
            "dflash_config": {
                "block_size": 4,
                "target_layer_ids": [0],
                "mask_token_id": 126,
                "conv_kernel_size": 2,
                "conv_group_size": conv_grp,
                "selector_rank": sel_rank,
                "selector_top_k": sel_topk,
                "output_multiplier": 1.0,
            },
        }, indent=2))
        try:
            gots0, sts0 = v.run_smiddy(lib, tmp, prompt, gen_n, offload_mlps=0)
            gots2, sts2 = v.run_smiddy(lib, tmp, prompt, gen_n, offload_mlps=2)
            print(f"[Qwen4+DFlash2] offload=0 ({gen_n} tok): {gots0} (steps={sts0.draft_steps} avg_acc={sts0.avg_accept:.2f})")
            print(f"[Qwen4+DFlash2] offload=2 ({gen_n} tok): {gots2} (steps={sts2.draft_steps} avg_acc={sts2.avg_accept:.2f})")
            assert sts0.draft_steps > 0 and sts2.draft_steps > 0, "DFlash2 drafter was not activated!"
            assert gots0 == ref_out, f"Qwen4+DFlash2 offload=0 mismatch: ref={ref_out} got={gots0}"
            assert gots2 == ref_out, f"Qwen4+DFlash2 offload=2 mismatch: ref={ref_out} got={gots2}"
        finally:
            shutil.rmtree(asst_dir, ignore_errors=True)

        print("PASS: Qwen4 hybrid MoE E2E parity (12/12 GDN + PLE FP8 + HC + QSA sparse + shared expert + DFlash2 rollback, resident + offloaded!)")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
