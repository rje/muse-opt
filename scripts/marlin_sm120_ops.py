#!/usr/bin/env python3
"""Marlin-Sm120 Pro PyTorch custom ops, offline weight packer, and module wrappers.

Matches the AOTInductor void-mutating C shim ABI in `scripts/marlin_sm120_shims.h`:
  - optional `Tensor?` args -> `AtenTensorHandle*` (`Tensor**`)
  - void (`-> ()`) custom ops -> trailing `AtenTensorHandle*` (`ret_unused`)
  - unified weight layout `[k_tiles, N_chunks, 32, 16]` (`b_pack`) and
    `[k_tiles, N_chunks, 64]` (`s_pack`) serving M = 1..4096 with zero duplication.
"""

from __future__ import annotations

import contextlib
from typing import Iterator

import torch
import torch.nn as nn

_NAMESPACE = "marlin_sm120"
_LIB = torch.library.Library(_NAMESPACE, "FRAGMENT")

_OP_SCHEMAS = (
    (
        "marlin_sm120_res_rmsnorm_to_nvfp4",
        "(Tensor x, Tensor? residual_opt, Tensor weight, float eps, Tensor act_gs, "
        "Tensor(a!)? out_residual_opt, Tensor(b!) out_fp4, Tensor(c!) out_sc) -> ()",
    ),
    (
        "marlin_sm120_res_rmsnorm_to_fp8",
        "(Tensor x, Tensor? residual_opt, Tensor weight, float eps, "
        "Tensor(a!)? out_residual_opt, Tensor(b!) out_fp8, Tensor(c!) out_sc) -> ()",
    ),
    (
        "marlin_sm120_w4a4_linear",
        "(Tensor a_fp4, Tensor a_sc, Tensor a_gs, Tensor b_pack, Tensor s_pack, "
        "Tensor w_pts, Tensor(a!) out) -> ()",
    ),
    (
        "marlin_sm120_w4a4_gate_up_swiglu_nvfp4",
        "(Tensor a_fp4, Tensor a_sc, Tensor a_gs, Tensor b_pack, Tensor s_pack, "
        "Tensor w_pts, Tensor act_gs, Tensor(a!) out_fp4, Tensor(b!) out_sc) -> ()",
    ),
    (
        "marlin_sm120_w4a8_linear",
        "(Tensor a_fp8, Tensor a_sc, Tensor b_pack, Tensor s_pack, "
        "Tensor w_pts, Tensor(a!) out) -> ()",
    ),
    (
        "marlin_sm120_w4a16_linear",
        "(Tensor a_bf16, Tensor b_pack, Tensor s_pack, Tensor w_pts, "
        "Tensor(a!) out) -> ()",
    ),
)


def _noop(*args, **kwargs):
    return None


def _ensure_registered() -> None:
    if hasattr(torch.ops, _NAMESPACE) and hasattr(
        getattr(torch.ops, _NAMESPACE), "marlin_sm120_w4a4_linear"
    ):
        return
    for name, schema in _OP_SCHEMAS:
        _LIB.define(f"{name}{schema}", tags=(torch.Tag.needs_exact_strides,))
        _LIB.impl(name, _noop, "CPU")
        _LIB.impl(name, _noop, "CUDA")
        torch.library.register_fake(f"{_NAMESPACE}::{name}", _noop, lib=_LIB)


_ensure_registered()

OP_RES_RMSNORM_TO_NVFP4 = torch.ops.marlin_sm120.marlin_sm120_res_rmsnorm_to_nvfp4.default
OP_RES_RMSNORM_TO_FP8 = torch.ops.marlin_sm120.marlin_sm120_res_rmsnorm_to_fp8.default
OP_W4A4_LINEAR = torch.ops.marlin_sm120.marlin_sm120_w4a4_linear.default
OP_W4A4_GATE_UP_SWIGLU_NVFP4 = (
    torch.ops.marlin_sm120.marlin_sm120_w4a4_gate_up_swiglu_nvfp4.default
)
OP_W4A8_LINEAR = torch.ops.marlin_sm120.marlin_sm120_w4a8_linear.default
OP_W4A16_LINEAR = torch.ops.marlin_sm120.marlin_sm120_w4a16_linear.default

MARLIN_SM120_C_SHIMS = {
    OP_RES_RMSNORM_TO_NVFP4: [
        "AOTITorchError aoti_torch_cuda_marlin_sm120_res_rmsnorm_to_nvfp4("
        "AtenTensorHandle x, AtenTensorHandle* residual_opt, AtenTensorHandle weight, "
        "double eps, AtenTensorHandle act_gs, AtenTensorHandle* out_residual_opt, "
        "AtenTensorHandle out_fp4, AtenTensorHandle out_sc, AtenTensorHandle* ret_unused)"
    ],
    OP_RES_RMSNORM_TO_FP8: [
        "AOTITorchError aoti_torch_cuda_marlin_sm120_res_rmsnorm_to_fp8("
        "AtenTensorHandle x, AtenTensorHandle* residual_opt, AtenTensorHandle weight, "
        "double eps, AtenTensorHandle* out_residual_opt, AtenTensorHandle out_fp8, "
        "AtenTensorHandle out_sc, AtenTensorHandle* ret_unused)"
    ],
    OP_W4A4_LINEAR: [
        "AOTITorchError aoti_torch_cuda_marlin_sm120_w4a4_linear("
        "AtenTensorHandle a_fp4, AtenTensorHandle a_sc, AtenTensorHandle a_gs, "
        "AtenTensorHandle b_pack, AtenTensorHandle s_pack, AtenTensorHandle w_pts, "
        "AtenTensorHandle out, AtenTensorHandle* ret_unused)"
    ],
    OP_W4A4_GATE_UP_SWIGLU_NVFP4: [
        "AOTITorchError aoti_torch_cuda_marlin_sm120_w4a4_gate_up_swiglu_nvfp4("
        "AtenTensorHandle a_fp4, AtenTensorHandle a_sc, AtenTensorHandle a_gs, "
        "AtenTensorHandle b_pack, AtenTensorHandle s_pack, AtenTensorHandle w_pts, "
        "AtenTensorHandle act_gs, AtenTensorHandle out_fp4, AtenTensorHandle out_sc, "
        "AtenTensorHandle* ret_unused)"
    ],
    OP_W4A8_LINEAR: [
        "AOTITorchError aoti_torch_cuda_marlin_sm120_w4a8_linear("
        "AtenTensorHandle a_fp8, AtenTensorHandle a_sc, AtenTensorHandle b_pack, "
        "AtenTensorHandle s_pack, AtenTensorHandle w_pts, AtenTensorHandle out, "
        "AtenTensorHandle* ret_unused)"
    ],
    OP_W4A16_LINEAR: [
        "AOTITorchError aoti_torch_cuda_marlin_sm120_w4a16_linear("
        "AtenTensorHandle a_bf16, AtenTensorHandle b_pack, AtenTensorHandle s_pack, "
        "AtenTensorHandle w_pts, AtenTensorHandle out, AtenTensorHandle* ret_unused)"
    ],
}

MARLIN_SM120_FALLBACK_KERNELS = {
    "marlin_sm120::marlin_sm120_res_rmsnorm_to_nvfp4": None,
    "marlin_sm120::marlin_sm120_res_rmsnorm_to_fp8": None,
    "marlin_sm120::marlin_sm120_w4a4_linear": None,
    "marlin_sm120::marlin_sm120_w4a4_gate_up_swiglu_nvfp4": None,
    "marlin_sm120::marlin_sm120_w4a8_linear": None,
    "marlin_sm120::marlin_sm120_w4a16_linear": None,
    "aoti_torch_cuda_marlin_sm120_res_rmsnorm_to_nvfp4": None,
    "aoti_torch_cuda_marlin_sm120_res_rmsnorm_to_fp8": None,
    "aoti_torch_cuda_marlin_sm120_w4a4_linear": None,
    "aoti_torch_cuda_marlin_sm120_w4a4_gate_up_swiglu_nvfp4": None,
    "aoti_torch_cuda_marlin_sm120_w4a8_linear": None,
    "aoti_torch_cuda_marlin_sm120_w4a16_linear": None,
}


@contextlib.contextmanager
def patch_aoti_c_shims() -> Iterator[None]:
    """Register Marlin-Sm120 Pro C shim declarations for the current AOTI compile."""
    shims = dict(torch._inductor.config.aot_inductor.custom_ops_to_c_shims)
    shims.update(MARLIN_SM120_C_SHIMS)
    with torch._inductor.config.patch({"aot_inductor.custom_ops_to_c_shims": shims}):
        yield


def _unpack_torchao_nibbles(qdata: torch.Tensor) -> torch.Tensor:
    """Unpack (N, K/2) uint8 (low nibble=even, high nibble=odd) -> (N, K) uint8."""
    n, half_k = qdata.shape
    out = torch.empty((n, half_k * 2), dtype=torch.uint8, device=qdata.device)
    out[:, 0::2] = qdata & 0x0F
    out[:, 1::2] = (qdata >> 4) & 0x0F
    return out


def pack_marlin_sm120_codes(
    w_codes: torch.Tensor,
    w_sc_u8: torch.Tensor,
    mode: str,
    interleave_gate_up: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized offline packer for unified `[k_tiles, n_chunks, 32, 16]` layout.

    Args:
        w_codes: uint8 tensor `(N, K)` with E2M1 codes in 0..15.
        w_sc_u8: uint8 tensor `(N, K // 16)` with E4M3 block scales.
        mode: `"w4a4"`, `"w4a8"`, or `"w4a16"`.
        interleave_gate_up: if True, expects `[gate; up]` along dim 0 (`N = 2*N_OUT`,
            `N_OUT % 64 == 0`) and interleaves each 16-row chunk `(gate_c, up_c)`.

    Returns:
        `(b_pack, s_pack)` with shapes:
          - `b_pack`: `uint8 [k_tiles, n_chunks, 32, 16]`
          - `s_pack`: `uint8 [k_tiles, n_chunks, 64]`
    """
    if mode not in ("w4a4", "w4a8", "w4a16"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    assert w_codes.dtype == torch.uint8 and w_sc_u8.dtype == torch.uint8
    N, K = w_codes.shape
    assert K % 64 == 0 and w_sc_u8.shape == (N, K // 16)

    if interleave_gate_up:
        assert N % 128 == 0
        n_out = N // 2
        g_c = w_codes[:n_out].reshape(n_out // 16, 16, K)
        u_c = w_codes[n_out:].reshape(n_out // 16, 16, K)
        w_codes = torch.stack((g_c, u_c), dim=1).reshape(N, K)
        g_s = w_sc_u8[:n_out].reshape(n_out // 16, 16, K // 16)
        u_s = w_sc_u8[n_out:].reshape(n_out // 16, 16, K // 16)
        w_sc_u8 = torch.stack((g_s, u_s), dim=1).reshape(N, K // 16)
    else:
        assert N % 64 == 0

    n_chunks = N // 16
    k_tiles = K // 64
    dev = w_codes.device

    # [k_tiles, n_chunks, nt=2, g=8, k=64]
    w_t = w_codes.reshape(n_chunks, 2, 8, k_tiles, 64).permute(3, 0, 1, 2, 4).contiguous()
    # [k_tiles, n_chunks, 64]
    s_pack = (
        w_sc_u8.reshape(n_chunks, 2, 8, k_tiles, 4)
        .permute(3, 0, 1, 2, 4)
        .contiguous()
        .reshape(k_tiles, n_chunks, 64)
    )

    lanes = torch.arange(32, device=dev, dtype=torch.long)
    g_idx = lanes >> 2  # [32] in 0..7
    t_idx = lanes & 3   # [32] in 0..3

    # Build (nt, k_lo, k_hi) index tables of length 16 per lane matching `_pack_weights_all`.
    nt_list: list[int] = []
    lo_list: list[torch.Tensor] = []
    hi_list: list[torch.Tensor] = []
    if mode == "w4a16":
        for nt in range(2):
            for ks in range(4):
                k0 = 16 * ks + t_idx * 2
                k1 = k0 + 8
                nt_list.extend((nt, nt))
                lo_list.extend((k0, k1))
                hi_list.extend((k0 + 1, k1 + 1))
    elif mode == "w4a8":
        for nt in range(2):
            for ks in range(2):
                k0 = 32 * ks + t_idx * 4
                k1 = k0 + 16
                for off in (k0, k0 + 2, k1, k1 + 2):
                    nt_list.append(nt)
                    lo_list.append(off)
                    hi_list.append(off + 1)
    else:  # w4a4
        for nt in range(2):
            for base in (t_idx * 8, 32 + t_idx * 8):
                for j in range(0, 8, 2):
                    nt_list.append(nt)
                    lo_list.append(base + j)
                    hi_list.append(base + j + 1)

    nt_t = torch.tensor(nt_list, device=dev, dtype=torch.long).view(1, 16).expand(32, 16)
    g_t = g_idx.view(32, 1).expand(32, 16)
    lo_t = torch.stack(lo_list, dim=1)  # [32, 16]
    hi_t = torch.stack(hi_list, dim=1)  # [32, 16]

    lo_vals = w_t[:, :, nt_t, g_t, lo_t]
    hi_vals = w_t[:, :, nt_t, g_t, hi_t]
    b_pack = (lo_vals | (hi_vals << 4)).contiguous()
    return b_pack, s_pack


def pack_marlin_sm120_weights(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    mode: str,
    interleave_gate_up: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack `CudaNVFP4Tensor` `(qdata, scale)` into unified Marlin-Sm120 buffers."""
    w_codes = _unpack_torchao_nibbles(qdata)
    return pack_marlin_sm120_codes(w_codes, scale, mode=mode, interleave_gate_up=interleave_gate_up)


def _normalize_w_pts(per_tensor_scale: torch.Tensor) -> torch.Tensor:
    pts = per_tensor_scale.detach().float().reshape(-1).contiguous()
    if pts.numel() == 1 or bool((pts == pts[0]).all()):
        # Use 2-D (1, 1) so Inductor never inlines 1-D <=8-element constants as fill kernels.
        return pts[:1].reshape(1, 1).contiguous()
    return pts


def _inv_act_scale_gs(act_per_tensor_scale: torch.Tensor) -> torch.Tensor:
    return (1.0 / act_per_tensor_scale.detach().float().reshape(1, 1)).contiguous()


def _quant_fp8_rowwise_eager(x2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Simple PyTorch rowwise FP8 quant (matches `res_rmsnorm_to_fp8_kernel`: amax/240)."""
    amax = x2d.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)
    sc = (amax / 240.0).reshape(-1).contiguous()
    q = (x2d.float() * (240.0 / amax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), sc


class _PackedWeightsHolder(nn.Module):
    """Holds packed Marlin buffers under the original linear's attribute name."""

    def __init__(
        self,
        b_pack: torch.Tensor,
        s_pack: torch.Tensor,
        w_pts: torch.Tensor,
        a_gs: torch.Tensor | None = None,
    ):
        super().__init__()
        self.register_buffer("b_pack", b_pack)
        self.register_buffer("s_pack", s_pack)
        self.register_buffer("w_pts", w_pts)
        if a_gs is not None:
            self.register_buffer("a_gs", a_gs)


class MarlinSm120MLP(nn.Module):
    """Fused RMSNorm + W4A4 gate_up/SwiGLU->NVFP4 + W4A4 down_proj.

    Preserves `.norm`, `.gate_up_proj.*`, `.down_proj.*` FQN prefixes for
    cross-method weight sharing and 12–16 GB DMA offload regex compatibility.
    """

    def __init__(self, mlp: nn.Module):
        super().__init__()
        gu_w = mlp.gate_up_proj.weight
        dn_w = mlp.down_proj.weight
        self.norm = mlp.norm
        self.in_features = gu_w.shape[1]
        self.hidden_features = dn_w.shape[1]
        self.out_features = dn_w.shape[0]
        self.eps = float(getattr(mlp.norm, "eps", 1e-6))

        gu_b, gu_s = pack_marlin_sm120_weights(
            gu_w.qdata, gu_w.scale, mode="w4a4", interleave_gate_up=True
        )
        dn_b, dn_s = pack_marlin_sm120_weights(
            dn_w.qdata, dn_w.scale, mode="w4a4", interleave_gate_up=False
        )
        self.gate_up_proj = _PackedWeightsHolder(
            gu_b,
            gu_s,
            _normalize_w_pts(gu_w.per_tensor_scale),
            _inv_act_scale_gs(gu_w.act_per_tensor_scale),
        )
        self.down_proj = _PackedWeightsHolder(
            dn_b,
            dn_s,
            _normalize_w_pts(dn_w.per_tensor_scale),
            _inv_act_scale_gs(dn_w.act_per_tensor_scale),
        )
        self.train(mlp.training)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features).contiguous()
        m = x2d.shape[0]
        dev = x2d.device
        a_fp4 = torch.empty((m, self.in_features // 2), dtype=torch.uint8, device=dev)
        a_sc = torch.empty((m, self.in_features // 16), dtype=torch.uint8, device=dev)
        OP_RES_RMSNORM_TO_NVFP4(
            x2d,
            None,
            self.norm.weight,
            self.eps,
            self.gate_up_proj.a_gs,
            None,
            a_fp4,
            a_sc,
        )
        mid_fp4 = torch.empty((m, self.hidden_features // 2), dtype=torch.uint8, device=dev)
        mid_sc = torch.empty((m, self.hidden_features // 16), dtype=torch.uint8, device=dev)
        OP_W4A4_GATE_UP_SWIGLU_NVFP4(
            a_fp4,
            a_sc,
            self.gate_up_proj.a_gs,
            self.gate_up_proj.b_pack,
            self.gate_up_proj.s_pack,
            self.gate_up_proj.w_pts,
            self.down_proj.a_gs,
            mid_fp4,
            mid_sc,
        )
        out = torch.empty((m, self.out_features), dtype=x2d.dtype, device=dev)
        OP_W4A4_LINEAR(
            mid_fp4,
            mid_sc,
            self.down_proj.a_gs,
            self.down_proj.b_pack,
            self.down_proj.s_pack,
            self.down_proj.w_pts,
            out,
        )
        return out.reshape(*orig_shape, self.out_features)


class MarlinSm120W4A8Linear(nn.Module):
    """W4A8 Marlin linear with optional fused `forward_from_norm(x, norm)`."""

    _marlin_w4a8 = True

    def __init__(self, linear: nn.Module):
        super().__init__()
        w = linear.weight
        self.in_features = int(w.shape[1])
        self.out_features = int(w.shape[0])
        assert self.in_features % 64 == 0 and self.out_features % 64 == 0
        pad = (128 - (self.out_features % 128)) % 128
        self.padded_out_features = self.out_features + pad
        qdata = w.qdata
        scale = w.scale
        w_pts = _normalize_w_pts(w.per_tensor_scale)
        if pad:
            qdata = torch.cat(
                [qdata, torch.zeros((pad, qdata.shape[1]), dtype=qdata.dtype, device=qdata.device)],
                dim=0,
            ).contiguous()
            scale = torch.cat(
                [scale, torch.zeros((pad, scale.shape[1]), dtype=scale.dtype, device=scale.device)],
                dim=0,
            ).contiguous()
            if w_pts.numel() > 1:
                w_pts = torch.cat(
                    [w_pts, torch.zeros((pad,), dtype=w_pts.dtype, device=w_pts.device)],
                    dim=0,
                ).contiguous()
        b_pack, s_pack = pack_marlin_sm120_weights(qdata, scale, mode="w4a8")
        self.register_buffer("b_pack", b_pack)
        self.register_buffer("s_pack", s_pack)
        self.register_buffer("w_pts", w_pts)
        self.train(linear.training)

    def forward_from_norm(self, x: torch.Tensor, norm: nn.Module) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features).contiguous()
        m = x2d.shape[0]
        dev = x2d.device
        a_fp8 = torch.empty((m, self.in_features), dtype=torch.float8_e4m3fn, device=dev)
        a_sc = torch.empty((m,), dtype=torch.float32, device=dev)
        OP_RES_RMSNORM_TO_FP8(
            x2d,
            None,
            norm.weight,
            float(getattr(norm, "eps", 1e-6)),
            None,
            a_fp8,
            a_sc,
        )
        out = torch.empty((m, self.padded_out_features), dtype=x2d.dtype, device=dev)
        OP_W4A8_LINEAR(a_fp8, a_sc, self.b_pack, self.s_pack, self.w_pts, out)
        if self.padded_out_features != self.out_features:
            out = out[:, : self.out_features]
        return out.reshape(*orig_shape, self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features).contiguous()
        m = x2d.shape[0]
        dev = x2d.device
        a_fp8, a_sc = _quant_fp8_rowwise_eager(x2d)
        out = torch.empty((m, self.padded_out_features), dtype=x2d.dtype, device=dev)
        OP_W4A8_LINEAR(a_fp8, a_sc, self.b_pack, self.s_pack, self.w_pts, out)
        if self.padded_out_features != self.out_features:
            out = out[:, : self.out_features]
        return out.reshape(*orig_shape, self.out_features)


class MarlinSm120W4A16Linear(nn.Module):
    """Lossless W4A16 Marlin linear (BF16 activations -> clamped FP16 in smem)."""

    def __init__(self, linear: nn.Module):
        super().__init__()
        w = linear.weight
        self.in_features = w.shape[1]
        self.out_features = w.shape[0]
        b_pack, s_pack = pack_marlin_sm120_weights(w.qdata, w.scale, mode="w4a16")
        self.register_buffer("b_pack", b_pack)
        self.register_buffer("s_pack", s_pack)
        self.register_buffer("w_pts", _normalize_w_pts(w.per_tensor_scale))
        self.train(linear.training)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features).contiguous()
        out = torch.empty((x2d.shape[0], self.out_features), dtype=x2d.dtype, device=x2d.device)
        OP_W4A16_LINEAR(x2d, self.b_pack, self.s_pack, self.w_pts, out)
        return out.reshape(*orig_shape, self.out_features)


def install_marlin_sm120_modules(model: nn.Module) -> dict[str, int]:
    """Replace eligible `CudaNVFP4Tensor` linears/MLPs with Marlin-Sm120 Pro wrappers."""
    from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor

    counts = {"mlp": 0, "qkv": 0, "o_proj": 0, "lm_head": 0}
    for layer in model.layers:
        mlp = layer.mlp
        if (
            not isinstance(mlp, MarlinSm120MLP)
            and hasattr(mlp, "gate_up_proj")
            and hasattr(mlp, "down_proj")
            and hasattr(mlp, "norm")
        ):
            gu_w = getattr(mlp.gate_up_proj, "weight", None)
            dn_w = getattr(mlp.down_proj, "weight", None)
            if (
                isinstance(gu_w, CudaNVFP4Tensor)
                and isinstance(dn_w, CudaNVFP4Tensor)
                and gu_w.act_per_tensor_scale is not None
                and dn_w.act_per_tensor_scale is not None
                and gu_w.shape[1] % 64 == 0
                and gu_w.shape[0] % 128 == 0
                and dn_w.shape[1] % 64 == 0
                and dn_w.shape[0] % 128 == 0
            ):
                layer.mlp = MarlinSm120MLP(mlp)
                counts["mlp"] += 1

        attn = layer.self_attn
        if (
            getattr(attn, "fuse_qkv", False)
            and hasattr(attn, "qkv_proj")
            and not isinstance(attn.qkv_proj, MarlinSm120W4A8Linear)
        ):
            qw = getattr(attn.qkv_proj, "weight", None)
            if (
                isinstance(qw, CudaNVFP4Tensor)
                and qw.shape[1] % 64 == 0
                and qw.shape[0] % 128 == 0
            ):
                attn.qkv_proj = MarlinSm120W4A8Linear(attn.qkv_proj)
                counts["qkv"] += 1

        if hasattr(attn, "o_proj") and not isinstance(attn.o_proj, MarlinSm120W4A16Linear):
            ow = getattr(attn.o_proj, "weight", None)
            if (
                isinstance(ow, CudaNVFP4Tensor)
                and ow.shape[1] % 64 == 0
                and ow.shape[0] % 64 == 0
            ):
                attn.o_proj = MarlinSm120W4A16Linear(attn.o_proj)
                counts["o_proj"] += 1

    if hasattr(model, "lm_head") and not isinstance(model.lm_head, MarlinSm120W4A8Linear):
        lw = getattr(model.lm_head, "weight", None)
        if (
            isinstance(lw, CudaNVFP4Tensor)
            and lw.shape[1] % 64 == 0
            and lw.shape[0] % 64 == 0
        ):
            model.lm_head = MarlinSm120W4A8Linear(model.lm_head)
            counts["lm_head"] += 1
        else:
            shape = tuple(lw.shape) if hasattr(lw, "shape") else None
            print(
                f"[muse-opt F7-SM120] skipped lm_head: type={type(lw).__name__} shape={shape}"
            )

    print(
        f"[muse-opt F7-SM120] installed Marlin-Sm120 Pro modules: "
        f"mlp={counts['mlp']} qkv={counts['qkv']} o_proj={counts['o_proj']} lm_head={counts['lm_head']}"
    )
    return counts
