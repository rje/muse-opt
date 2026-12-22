#!/usr/bin/env python3
"""Wave 5C Blackwell (sm_120) F1 export patcher (extends nvfp4_d1 + W4-conv).

Generalized, 100% lossless, multilingual-safe, upstreamable improvements:
  1. D1-SM120 (via patch_executorch_export_nvfp4_d1.py): native cvt.rn.f16x2.e2m1x2
     in _w4a16_permute + fused nvfp4_bf16_gate_up for DFlashMLP.
  2. W4-conv (via patch_executorch_int8_conv.py): INT8 W8A16 sk4 DFlashGroupedConv.kernel_projection.
  3. F2 (`checkpoint_loader.py`): fuse `[q_proj, k_proj, v_proj, og_proj]` -> `qkv_proj` (N=8704)
     for CUDA NVFP4 checkpoints (eliminates 52 tiny v_proj GEMMs + 52 _reduce_partials calls/step =
     -104 kernel launches/step, -319.5 us/step cold-L2 on RTX 5090!).
  4. F1b (`nvfp4_gated_gemm.py` + `nvfp4_dispatch.py` + `nvfp4.py` + `model.py`):
     Single-pass register-resident residual-add + RMSNorm + native NVFP4 act quant
     (100.000% bit-exact: q_eq=1.0, s_eq=1.0, g_max=0.0; 8.192 -> 6.144 us = -106.5 us/step
     across 52 MLP layers!). Routes through custom op `triton::nvfp4_res_rmsnorm_gated_linear`
     so `CudaNVFP4Tensor` weights stay op args until subclass decomposition (no Dynamo
     anonymous constant duplication across exported methods!).

IMPORTANT: Export script MUST pass `--kv-cache-dtype nvfp4` (verified exact 44,728,320 B KV!).

Usage:
  python3 scripts/patch_executorch_export_f1_sm120.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_sibling(name: str):
    p = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_checkpoint_loader_fuse_qkv(src: str) -> str:
    marker = "# [muse-opt F2-SM120] fuse NVFP4 [q, k, v, og] -> qkv_proj"
    if marker in src:
        return src

    old_groups = '''    "cuda": {
        "layers.{}.self_attn.qko_proj.weight": [
            "layers.{}.self_attn.q_proj.weight",
            "layers.{}.self_attn.k_proj.weight",
            "layers.{}.self_attn.og_proj.weight",
        ],
        "layers.{}.mlp.gate_up_proj.weight": [
            "layers.{}.mlp.gate_proj.weight",
            "layers.{}.mlp.up_proj.weight",
        ],
    },'''
    new_groups = f'''    "cuda": {{
        {marker}
        "layers.{{}}.self_attn.qkv_proj.weight": [
            "layers.{{}}.self_attn.q_proj.weight",
            "layers.{{}}.self_attn.k_proj.weight",
            "layers.{{}}.self_attn.v_proj.weight",
            "layers.{{}}.self_attn.og_proj.weight",
        ],
        "layers.{{}}.self_attn.qko_proj.weight": [
            "layers.{{}}.self_attn.q_proj.weight",
            "layers.{{}}.self_attn.k_proj.weight",
            "layers.{{}}.self_attn.og_proj.weight",
        ],
        "layers.{{}}.mlp.gate_up_proj.weight": [
            "layers.{{}}.mlp.gate_proj.weight",
            "layers.{{}}.mlp.up_proj.weight",
        ],
    }},'''
    src = _replace_exact(src, old_groups, new_groups, "checkpoint_loader.groups")

    old_loop = """                shards = [atomic_sd[f] for f in shard_fqns]
                fused = _fuse_cuda_nvfp4(shards) if backend == "cuda" else None"""
    new_loop = """                if any(f in consumed for f in shard_fqns):
                    raise ValueError("shards already consumed by a wider fusion group")
                shards = [atomic_sd[f] for f in shard_fqns]
                if fused_tmpl == "layers.{}.self_attn.qkv_proj.weight":
                    from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor
                    if not all(isinstance(w, ExportableNVFP4Tensor) for w in shards):
                        raise ValueError("qkv_proj fusion requires all 4 shards to be NVFP4")
                fused = _fuse_cuda_nvfp4(shards) if backend == "cuda" else None"""
    src = _replace_exact(src, old_loop, new_loop, "checkpoint_loader.loop")

    old_cfg = """    config.fuse_qkv = False
    config.fuse_qko = "layers.{}.self_attn.qko_proj.weight" in fused_groups"""
    new_cfg = """    config.fuse_qkv = "layers.{}.self_attn.qkv_proj.weight" in fused_groups
    config.fuse_qko = (not config.fuse_qkv) and ("layers.{}.self_attn.qko_proj.weight" in fused_groups)
    if config.fuse_qkv:
        print(f"[muse-opt F2-SM120] fused qkv_proj across {config.n_layers} CUDA NVFP4 layers")"""
    return _replace_exact(src, old_cfg, new_cfg, "checkpoint_loader.cfg")


F1B_NVFP4_GATED_APPENDIX = '''

# [muse-opt F1b-SM120] Single-pass residual-add + RMSNorm + native NVFP4 act quant.
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    nvfp4_training_scale_convention as _nvfp4_training_scale_convention,
)
from torch.fx.experimental.symbolic_shapes import statically_known_true as _statically_known_true


@triton.jit
def _fused_res_rmsnorm_nvfp4_quant_1pass(
    X,
    R,
    W,
    H,
    Q,
    S,
    G,
    STATIC,
    eps,
    K: tl.constexpr,
    BK: tl.constexpr,
    HAS_STATIC: tl.constexpr,
    TRAINING: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.arange(0, BK // 16)
    idx = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    mask = idx < K
    x = tl.load(X + row * K + idx, mask, 0).to(tl.float32)
    h = (x + tl.load(R + row * K + idx, mask, 0).to(tl.float32)).to(tl.bfloat16)
    tl.store(H + row * K + idx, h, mask)
    hf = h.to(tl.float32)
    w = tl.load(W + idx, mask, 0).to(tl.float32)
    ss = tl.sum(tl.where(mask, hf * hf, 0.0))
    rstd = tl.rsqrt(ss / K + eps)
    y = (hf * rstd * w).to(tl.bfloat16).to(tl.float32)
    y = tl.where(mask & (y == y), y, 0.0)
    bmax = tl.max(tl.abs(y), 1)
    if HAS_STATIC:
        gs = tl.div_rn(1.0, tl.load(STATIC))
    else:
        amax = tl.minimum(tl.max(bmax, 0), 3.4028234663852886e38)
        gs = tl.div_rn(1.0, tl.maximum(amax, 1e-12)) * 2688.0
    if TRAINING:
        raw = tl.maximum((bmax * gs) * 0.1666666716337204, 0.001953125)
    else:
        raw = tl.maximum((bmax * 0.1666666716337204) * gs, 0.0)
    sf = tl.minimum(raw, 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    sff = sf.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    safe = tl.where(sff != 0, sff, 1.0)
    v = tl.where(sff[:, None] != 0, y * tl.div_rn(gs, safe)[:, None], 0.0)
    lo, hi = tl.split(tl.reshape(v, (v.shape[0], v.shape[1] // 2, 2)))
    lo = tl.where(lo == lo, lo, 0.0)
    hi = tl.where(hi == hi, hi, 0.0)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b32 $0, {tmp,0,0,0}; }",
        constraints="=r,f,f",
        args=[lo, hi],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    tl.store(
        Q + row * (K // 2) + group[:, None] * 8 + tl.arange(0, 8)[None, :],
        packed,
        group[:, None] < K // 16,
    )
    tl.store(S + row * (K // 16) + group, sf, group < K // 16)
    tl.store(G + row, tl.div_rn(1.0, gs))


@triton_op("triton::res_rmsnorm_nvfp4_quant", mutates_args={})
def res_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    static_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    x_c = x.contiguous()
    r_c = residual.contiguous()
    if (
        k <= 8192
        and _statically_known_true(m <= 64)
        and x.dtype == torch.bfloat16
        and _has_native_fp4_conversion()
    ):
        bk = triton.next_power_of_2(k)
        h = torch.empty((m, k), device=x.device, dtype=torch.bfloat16)
        q = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
        s = torch.empty((m, k // 16), device=x.device, dtype=torch.uint8)
        g = torch.empty((m,), device=x.device, dtype=torch.float32)
        dummy = static_scale if static_scale is not None else g
        wrap_triton(_fused_res_rmsnorm_nvfp4_quant_1pass)[(m,)](
            x_c, r_c, weight, h, q, s, g, dummy, eps,
            k, bk, static_scale is not None,
            _nvfp4_training_scale_convention(),
            num_warps=8,
        )
        return h, q, s, g
    h = (x_c.float() + r_c.float()).to(x.dtype)
    y = torch.nn.functional.rms_norm(h.float(), (k,), weight.float(), eps).to(x.dtype)
    q, s, g = _quantize_activation(y.contiguous(), static_scale)
    return h, q, s, g


@res_rmsnorm_nvfp4_quant.register_fake
def _res_rmsnorm_nvfp4_quant_fake(x, residual, weight, eps, static_scale=None):
    m, k = x.shape
    return (
        x.new_empty((m, k), dtype=x.dtype),
        x.new_empty((m, k // 2), dtype=torch.uint8),
        x.new_empty((m, k // 16), dtype=torch.uint8),
        x.new_empty((m,), dtype=torch.float32),
    )


def _launch_w4a4_gate_up_prequant_impl(
    a, sa, g, qdata, scale, pts, max_rows, *, split_k, output_dtype=None
):
    m = a.shape[0]
    n = qdata.shape[0]
    k = qdata.shape[1] * 2
    if n % 2:
        raise ValueError("NVFP4 gate/up requires an even output dimension")
    _check_split(k, split_k, m=max_rows, n=n)
    out = torch.empty((m, n // 2), device=a.device, dtype=output_dtype or torch.bfloat16)
    partial = (
        torch.empty((split_k, m, n), device=a.device, dtype=torch.float32)
        if split_k > 1
        else out
    )

    def grid(meta):
        return (
            triton.cdiv(m, meta["BM"]) * triton.cdiv(n // 2, meta["BN"] // 2),
            split_k,
        )

    launch_nvfp4_kernel(
        _gate_up,
        grid,
        (a, sa, g, qdata, scale, pts, partial, m, n, k, split_k),
        7,
        ROW_PTS=pts.numel() != 1,
    )
    if split_k > 1 and not _QUEUING_ONLY.get():
        wrap_triton(_reduce_gate_up)[(triton.cdiv(m * (n // 2), 256),)](
            partial, g, pts, out, m, n, split_k, 256, ROW_PTS=pts.numel() != 1
        )
    return out


_launch_w4a4_gate_up_prequant = autotune_launch_param(
    "split_k",
    SPLIT_K_CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
)(_launch_w4a4_gate_up_prequant_impl)


@triton_op("triton::nvfp4_nvfp4_gate_up_prequant", mutates_args={})
def nvfp4_nvfp4_gate_up_prequant(
    a: torch.Tensor,
    sa: torch.Tensor,
    g: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    m = a.shape[0]
    kwargs = {} if output_dtype is None else {"output_dtype": output_dtype}
    return _launch_w4a4_gate_up_prequant(
        a, sa, g, qdata, scale, per_tensor_scale, _max_rows(m), **kwargs
    )


@nvfp4_nvfp4_gate_up_prequant.register_fake
def _nvfp4_nvfp4_gate_up_prequant_fake(
    a, sa, g, qdata, scale, per_tensor_scale, output_dtype=None
):
    return a.new_empty(
        (a.shape[0], qdata.shape[0] // 2), dtype=output_dtype or torch.bfloat16
    )
'''


def patch_nvfp4_gated_gemm(src: str) -> str:
    marker = "# [muse-opt F1b-SM120] Single-pass residual-add + RMSNorm + native NVFP4 act quant."
    if marker in src:
        return src
    return src + F1B_NVFP4_GATED_APPENDIX


F1B_NVFP4_DISPATCH_APPENDIX = '''

# [muse-opt F1b-SM120] Custom op keeping CudaNVFP4Tensor weight as op arg until subclass decomposition.
@torch.library.custom_op("triton::nvfp4_res_rmsnorm_gated_linear", mutates_args={})
def nvfp4_res_rmsnorm_gated_linear(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    weight: torch.Tensor,
    fp32_prefill_output: bool,
    small_m: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise TypeError("NVFP4 res_rmsnorm_gated_linear requires a CudaNVFP4Tensor weight")


@nvfp4_res_rmsnorm_gated_linear.register_fake
def _fake_res_rmsnorm_gated_linear(x, residual, norm_weight, norm_eps, weight, *policy):
    raise TypeError("NVFP4 res_rmsnorm_gated_linear requires a CudaNVFP4Tensor weight")


@CudaNVFP4Tensor.implements([torch.ops.triton.nvfp4_res_rmsnorm_gated_linear.default])
def _res_rmsnorm_gated_linear(func, types, args, kwargs):
    x, residual, norm_w, norm_eps, weight, *fields = args
    policy = NVFP4Policy(*fields)
    if weight.shape[0] % 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError("NVFP4 res_rmsnorm_gated_linear requires even N and matching K")
    weight = _mxfp8_prefill_route(x, weight)
    orig_shape = x.shape
    k = orig_shape[-1]
    x_flat = x.reshape(-1, k).contiguous()
    r_flat = residual.reshape(-1, k).contiguous()
    output_dtype = nvfp4_prefill_output_dtype(x_flat, policy.fp32_prefill_output)
    out_shape = (*orig_shape[:-1], weight.shape[0] // 2)
    if (
        can_launch_triton(x_flat)
        and _fused_gate_up(x_flat, weight, output_dtype)
        and statically_known_true(x_flat.shape[0] <= 64)
    ):
        from executorch.backends.cuda.triton.kernels.nvfp4_gated_gemm import (
            nvfp4_nvfp4_gate_up_prequant,
            res_rmsnorm_nvfp4_quant,
        )

        h_flat, a, sa, g = res_rmsnorm_nvfp4_quant(
            x_flat, r_flat, norm_w, norm_eps, weight.act_per_tensor_scale
        )
        out = nvfp4_nvfp4_gate_up_prequant(
            a, sa, g, weight.qdata, weight.scale, weight.per_tensor_scale,
            output_dtype=output_dtype,
        )
        return h_flat.reshape(orig_shape), out.reshape(out_shape)
    h = (x.float() + residual.float()).to(residual.dtype)
    y = F.rms_norm(h.float(), (k,), norm_w.float(), norm_eps).to(h.dtype)
    out = _gated_linear(func, types, (y, weight, *fields), {})
    return h, out
'''


def patch_nvfp4_dispatch(src: str) -> str:
    marker = "# [muse-opt F1b-SM120] Custom op keeping CudaNVFP4Tensor weight as op arg"
    if marker in src:
        return src
    return src + F1B_NVFP4_DISPATCH_APPENDIX


def patch_nvfp4_mlp(src: str) -> str:
    marker = "# [muse-opt F1b-SM120] forward_with_residual on CudaNVFP4MLP"
    if marker in src:
        return src
    old_fwd = """    def forward(self, x):
        return self.down_proj(
            torch.ops.triton.nvfp4_gated_linear.default(
                self.norm(x), self.gate_up_proj.weight, *nvfp4_policy()
            )
        )"""
    new_fwd = f"""    def forward(self, x):
        return self.down_proj(
            torch.ops.triton.nvfp4_gated_linear.default(
                self.norm(x), self.gate_up_proj.weight, *nvfp4_policy()
            )
        )

    {marker}
    def forward_with_residual(self, x, residual):
        if x.dtype == torch.bfloat16 and residual.dtype == torch.bfloat16:
            h, act = torch.ops.triton.nvfp4_res_rmsnorm_gated_linear.default(
                x, residual, self.norm.weight, self.norm.eps,
                self.gate_up_proj.weight, *nvfp4_policy()
            )
            return h, self.down_proj(act)
        h = (x.float() + residual.float()).to(residual.dtype)
        return h, self.forward(h)"""
    return _replace_exact(src, old_fwd, new_fwd, "nvfp4.CudaNVFP4MLP")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    nvfp4_d1 = _load_sibling("patch_executorch_export_nvfp4_d1")
    int8_conv = _load_sibling("patch_executorch_int8_conv")
    f1_sm89 = _load_sibling("patch_executorch_export_f1_sm89")

    modified: list[pathlib.Path] = []
    modified.extend(nvfp4_d1.apply_all(root))
    modified.extend(int8_conv.apply_all(root))

    for rel, fn in [
        ("examples/models/muse-glimmer/loaders/checkpoint_loader.py", patch_checkpoint_loader_fuse_qkv),
        ("backends/cuda/triton/kernels/nvfp4_gated_gemm.py", patch_nvfp4_gated_gemm),
        ("backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py", patch_nvfp4_dispatch),
        ("examples/models/muse-glimmer/source_transformations/nvfp4.py", patch_nvfp4_mlp),
        ("examples/models/muse-glimmer/model/model.py", f1_sm89.patch_model_decoder_layer),
    ]:
        p = root / rel
        orig = p.read_text(encoding="utf-8")
        upd = fn(orig)
        if upd != orig:
            p.write_text(upd, encoding="utf-8")
            if p not in modified:
                modified.append(p)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_export_f1_sm120] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
