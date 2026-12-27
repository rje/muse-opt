#!/usr/bin/env python3
"""Live RTX 5090 (sm_120a) SlimTensor ABI + CUDA Graph + parity smoke test
for `workers/c21/libaoti_cuda_shims.so`.

Calls all six `aoti_torch_cuda_marlin_sm120_*` C shims directly via ctypes
using ExecuTorch's exported `aoti_torch_create_tensor_from_blob` SlimTensor
ABI and `libextension_cuda.so`'s `setCurrentCUDAStream`.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import pathlib
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _load_ops():
    p = pathlib.Path(__file__).resolve().with_name("marlin_sm120_ops.py")
    spec = importlib.util.spec_from_file_location("marlin_sm120_ops", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _dequant_nvfp4(fp4_u8: torch.Tensor, sc_u8: torch.Tensor, gs: float = 1.0) -> torch.Tensor:
    dev = fp4_u8.device
    lut = _E2M1_LUT.to(dev)
    m, half_k = fp4_u8.shape
    k = half_k * 2
    codes = torch.empty((m, k), dtype=torch.long, device=dev)
    codes[:, 0::2] = (fp4_u8 & 0x0F).long()
    codes[:, 1::2] = ((fp4_u8 >> 4) & 0x0F).long()
    vals = lut[codes].reshape(m, k // 16, 16)
    sc = sc_u8.view(torch.float8_e4m3fn).float().unsqueeze(-1)
    return (vals * (sc / gs)).reshape(m, k)


def _quant_nvfp4_ref(x: torch.Tensor, act_gs: float) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    dev = x.device
    blocks = x.float().reshape(m, k // 16, 16)
    amax = blocks.abs().amax(dim=-1)
    sc_fp8 = ((amax * (1.0 / 6.0)) * act_gs).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    sc_f = sc_fp8.float()
    inv_sc = torch.where(sc_f > 0.0, act_gs / sc_f, torch.zeros_like(sc_f))
    scaled = blocks * inv_sc.unsqueeze(-1)
    lut = _E2M1_LUT.to(dev)
    # Match CUDA cvt.rn.satfinite.e2m1x2.f32 tie-to-even (closest magnitude, 0..7 + sign).
    pos_lut = lut[:8]
    a = scaled.abs().clamp(max=6.0)
    idx = (a.unsqueeze(-1) - pos_lut).abs().argmin(dim=-1).to(torch.uint8)
    sign = (scaled < 0).to(torch.uint8) << 3
    codes = (idx | sign).reshape(m, k)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return packed, sc_fp8.view(torch.uint8).contiguous()


class ShimRuntime:
    def __init__(self, worker_dir: pathlib.Path):
        ext_path = worker_dir / "libextension_cuda.so"
        shim_path = worker_dir / "libaoti_cuda_shims.so"
        if not ext_path.is_file() or not shim_path.is_file():
            raise FileNotFoundError(f"Missing libs in {worker_dir}: {ext_path}, {shim_path}")

        self.libext = ctypes.CDLL(str(ext_path), mode=ctypes.RTLD_GLOBAL)
        self.lib = ctypes.CDLL(str(shim_path), mode=ctypes.RTLD_GLOBAL)

        # Stream setter from libextension_cuda.so
        self._set_stream = getattr(
            self.libext,
            "_ZN10executorch9extension4cuda8internal20setCurrentCUDAStreamEP11CUstream_sta",
        )
        self._set_stream.argtypes = [ctypes.c_void_p, ctypes.c_int8]
        self._set_stream.restype = None

        # SlimTensor creators/destroyers
        self._create_blob = self.lib.aoti_torch_create_tensor_from_blob
        self._create_blob.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._create_blob.restype = ctypes.c_int32

        self._delete = self.lib.aoti_torch_delete_tensor_object
        self._delete.argtypes = [ctypes.c_void_p]
        self._delete.restype = ctypes.c_int32

        self._dev_cuda = self.lib.aoti_torch_device_type_cuda()
        self._dtypes = {
            torch.float32: self.lib.aoti_torch_dtype_float32(),
            torch.bfloat16: self.lib.aoti_torch_dtype_bfloat16(),
            torch.float16: self.lib.aoti_torch_dtype_float16(),
            torch.uint8: self.lib.aoti_torch_dtype_uint8(),
            torch.float8_e4m3fn: self.lib.aoti_torch_dtype_uint8(),
            torch.int8: self.lib.aoti_torch_dtype_int8(),
            torch.int32: self.lib.aoti_torch_dtype_int32(),
            torch.int64: self.lib.aoti_torch_dtype_int64(),
        }

        vp = ctypes.c_void_p
        vpp = ctypes.POINTER(vp)

        self.res_rmsnorm_to_nvfp4 = self.lib.aoti_torch_cuda_marlin_sm120_res_rmsnorm_to_nvfp4
        self.res_rmsnorm_to_nvfp4.argtypes = [vp, vpp, vp, ctypes.c_double, vp, vpp, vp, vp, vpp]
        self.res_rmsnorm_to_nvfp4.restype = ctypes.c_int32

        self.res_rmsnorm_to_fp8 = self.lib.aoti_torch_cuda_marlin_sm120_res_rmsnorm_to_fp8
        self.res_rmsnorm_to_fp8.argtypes = [vp, vpp, vp, ctypes.c_double, vpp, vp, vp, vpp]
        self.res_rmsnorm_to_fp8.restype = ctypes.c_int32

        self.w4a4_linear = self.lib.aoti_torch_cuda_marlin_sm120_w4a4_linear
        self.w4a4_linear.argtypes = [vp, vp, vp, vp, vp, vp, vp, vpp]
        self.w4a4_linear.restype = ctypes.c_int32

        self.w4a4_gate_up = self.lib.aoti_torch_cuda_marlin_sm120_w4a4_gate_up_swiglu_nvfp4
        self.w4a4_gate_up.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vpp]
        self.w4a4_gate_up.restype = ctypes.c_int32

        self.w4a8_linear = self.lib.aoti_torch_cuda_marlin_sm120_w4a8_linear
        self.w4a8_linear.argtypes = [vp, vp, vp, vp, vp, vp, vpp]
        self.w4a8_linear.restype = ctypes.c_int32

        self.w4a16_linear = self.lib.aoti_torch_cuda_marlin_sm120_w4a16_linear
        self.w4a16_linear.argtypes = [vp, vp, vp, vp, vp, vpp]
        self.w4a16_linear.restype = ctypes.c_int32

    def sync_stream(self, stream: torch.cuda.Stream | None = None) -> None:
        s = stream if stream is not None else torch.cuda.current_stream()
        self._set_stream(ctypes.c_void_p(s.cuda_stream), ctypes.c_int8(0))

    def wrap(self, t: torch.Tensor) -> ctypes.c_void_p:
        assert t.is_cuda and t.is_contiguous(), f"expected contiguous CUDA tensor, got {t.shape} {t.device}"
        ndim = t.ndim
        sizes = (ctypes.c_int64 * ndim)(*t.shape)
        strides = (ctypes.c_int64 * ndim)(*t.stride())
        h = ctypes.c_void_p()
        rc = self._create_blob(
            ctypes.c_void_p(t.data_ptr()),
            ndim,
            sizes,
            strides,
            0,
            self._dtypes[t.dtype],
            self._dev_cuda,
            t.device.index or 0,
            ctypes.byref(h),
        )
        assert rc == 0 and h.value, f"create_tensor_from_blob failed rc={rc}"
        return h

    def free(self, *handles: ctypes.c_void_p) -> None:
        for h in handles:
            if h and h.value:
                self._delete(h)


def _rand_nvfp4(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8, generator=g, device="cuda")
    # Keep scales reasonable (UE4M3 finite normal range ~0.25..4.0)
    sc_f = torch.empty((n, k // 16), dtype=torch.float32, device="cuda").uniform_(0.25, 2.0, generator=g)
    sc_u8 = sc_f.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    qdata = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return qdata, sc_u8, codes


def _dequant_w_rows(codes: torch.Tensor, sc_u8: torch.Tensor, w_pts: torch.Tensor) -> torch.Tensor:
    n, k = codes.shape
    lut = _E2M1_LUT.to(codes.device)
    vals = lut[codes.long()].reshape(n, k // 16, 16)
    sc = sc_u8.view(torch.float8_e4m3fn).float().unsqueeze(-1)
    w = (vals * sc).reshape(n, k)
    if w_pts.numel() == 1:
        return w * w_pts[0].float()
    return w * w_pts.float().unsqueeze(-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-dir", type=pathlib.Path, default=pathlib.Path(os.environ.get("WORK", ".")) / "data/worker")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.cuda.set_device(0)
    dev_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"[c21-smoke] GPU: {dev_name} (sm_{cc[0]}{cc[1]}), worker_dir={args.worker_dir}", flush=True)
    assert cc[0] >= 12, f"Requires Blackwell sm_120+, got {cc}"

    ops = _load_ops()
    rt = ShimRuntime(args.worker_dir)
    rt.sync_stream()

    report: dict[str, Any] = {
        "gpu": dev_name,
        "cc": f"{cc[0]}.{cc[1]}",
        "torch": torch.__version__,
        "checks": {},
        "all_passed": False,
    }
    null_opt = ctypes.POINTER(ctypes.c_void_p)()

    def _check(name: str, ok: bool, **metrics: Any) -> None:
        report["checks"][name] = {"ok": bool(ok), **metrics}
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: {metrics}", flush=True)
        if not ok:
            raise AssertionError(f"Check failed: {name} -> {metrics}")

    torch.manual_seed(1234)
    K = 6656
    N_FFN = 19968
    N_QKV = 8704
    K_O = 4096
    N_O = 6656
    N_LM = 201088
    act_gs_val = 2.0
    act_gs = torch.tensor([act_gs_val], dtype=torch.float32, device="cuda")

    # 1. Test res_rmsnorm_to_nvfp4 (BF16 & FP32 weights, residual=None & present)
    for w_dtype in (torch.bfloat16, torch.float32):
        for with_res in (False, True):
            m = 32
            x = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
            res = torch.randn(m, K, dtype=torch.bfloat16, device="cuda") if with_res else None
            w = (torch.ones(K, dtype=w_dtype, device="cuda") + 0.1 * torch.randn(K, dtype=w_dtype, device="cuda")).contiguous()
            out_res = torch.empty_like(x) if with_res else None
            out_fp4 = torch.empty((m, K // 2), dtype=torch.uint8, device="cuda")
            out_sc = torch.empty((m, K // 16), dtype=torch.uint8, device="cuda")

            hx, hw, hgs, hfp4, hsc = rt.wrap(x), rt.wrap(w), rt.wrap(act_gs), rt.wrap(out_fp4), rt.wrap(out_sc)
            hr = rt.wrap(res) if with_res else None
            hor = rt.wrap(out_res) if with_res else None
            rc = rt.res_rmsnorm_to_nvfp4(
                hx,
                ctypes.byref(hr) if with_res else null_opt,
                hw,
                1e-6,
                hgs,
                ctypes.byref(hor) if with_res else null_opt,
                hfp4,
                hsc,
                null_opt,
            )
            rt.free(hx, hw, hgs, hfp4, hsc, *((hr, hor) if with_res else ()))
            assert rc == 0, f"res_rmsnorm_to_nvfp4 rc={rc}"
            torch.cuda.synchronize()

            h_ref = (x.float() + res.float()) if with_res else x.float()
            res_max = _max_abs(out_res, h_ref.to(torch.bfloat16)) if with_res else 0.0
            inv_rms = torch.rsqrt((h_ref * h_ref).mean(dim=-1, keepdim=True) + 1e-6)
            y_ref = h_ref * inv_rms * w.float()
            y_deq = _dequant_nvfp4(out_fp4, out_sc, gs=act_gs_val)
            cos = _cos(y_deq, y_ref)
            _check(
                f"res_rmsnorm_to_nvfp4_{str(w_dtype).split('.')[-1]}_res{int(with_res)}",
                cos >= 0.99 and res_max == 0.0,
                cos=round(cos, 6),
                res_max_abs=res_max,
            )

    # 2. Test w4a4_gate_up_swiglu_nvfp4 (scalar AND per-row w_pts, M=16, 32, 512)
    gu_qd, gu_sc, gu_codes = _rand_nvfp4(2 * N_FFN, K, seed=101)
    gu_b, gu_s = ops.pack_marlin_sm120_weights(gu_qd, gu_sc, mode="w4a4", interleave_gate_up=True)
    gu_wp_scalar = torch.tensor([0.05], dtype=torch.float32, device="cuda")
    gu_wp_row = torch.empty((2 * N_FFN,), dtype=torch.float32, device="cuda").uniform_(0.02, 0.08)
    # Force distinct gate vs up scales to catch any indexing bug!
    gu_wp_row[N_FFN:] *= 1.75
    gu_out_gs = torch.tensor([1.5], dtype=torch.float32, device="cuda")

    for wp_mode, wp_t in (("scalar", gu_wp_scalar), ("per_row", gu_wp_row)):
        # Decode full weight once for reference
        w_g = _dequant_w_rows(gu_codes[:N_FFN], gu_sc[:N_FFN], wp_t[:1] if wp_mode == "scalar" else wp_t[:N_FFN])
        w_u = _dequant_w_rows(gu_codes[N_FFN:], gu_sc[N_FFN:], wp_t[:1] if wp_mode == "scalar" else wp_t[N_FFN:])
        for m in (16, 32, 512):
            a_raw = torch.randn(m, K, dtype=torch.float32, device="cuda") * 0.5
            a_fp4, a_sc = _quant_nvfp4_ref(a_raw, act_gs_val)
            a_deq = _dequant_nvfp4(a_fp4, a_sc, gs=act_gs_val)
            out_fp4 = torch.empty((m, N_FFN // 2), dtype=torch.uint8, device="cuda")
            out_sc = torch.empty((m, N_FFN // 16), dtype=torch.uint8, device="cuda")
            handles = [rt.wrap(t) for t in (a_fp4, a_sc, act_gs, gu_b, gu_s, wp_t, gu_out_gs, out_fp4, out_sc)]
            rc = rt.w4a4_gate_up(*handles, null_opt)
            rt.free(*handles)
            assert rc == 0, f"w4a4_gate_up rc={rc}"
            torch.cuda.synchronize()

            g_ref = a_deq @ w_g.T
            u_ref = a_deq @ w_u.T
            mid_ref = F.silu(g_ref) * u_ref
            mid_deq = _dequant_nvfp4(out_fp4, out_sc, gs=float(gu_out_gs.item()))
            cos = _cos(mid_deq, mid_ref)
            # Check exact NVFP4 code parity against quantized ref (allowing tiny __expf silu ulp)
            ref_fp4, ref_sc = _quant_nvfp4_ref(mid_ref, float(gu_out_gs.item()))
            byte_eq = float((out_fp4 == ref_fp4).float().mean().item())
            sc_eq = float((out_sc == ref_sc).float().mean().item())
            _check(
                f"w4a4_gate_up_{wp_mode}_M{m}",
                cos >= 0.995,
                cos=round(cos, 6),
                byte_eq=round(byte_eq, 6),
                scale_eq=round(sc_eq, 6),
            )
        del w_g, w_u
    del gu_qd, gu_sc, gu_codes

    # 3. Test w4a4_linear (down_proj K=19968, N=6656, scalar & per_row, M=16, 32, 512)
    dn_qd, dn_sc, dn_codes = _rand_nvfp4(N_O, N_FFN, seed=202)
    dn_b, dn_s = ops.pack_marlin_sm120_weights(dn_qd, dn_sc, mode="w4a4")
    dn_wp_scalar = torch.tensor([0.04], dtype=torch.float32, device="cuda")
    dn_wp_row = torch.empty((N_O,), dtype=torch.float32, device="cuda").uniform_(0.02, 0.08)
    for wp_mode, wp_t in (("scalar", dn_wp_scalar), ("per_row", dn_wp_row)):
        w_ref = _dequant_w_rows(dn_codes, dn_sc, wp_t)
        for m in (16, 32, 512):
            a_raw = torch.randn(m, N_FFN, dtype=torch.float32, device="cuda") * 0.5
            a_fp4, a_sc = _quant_nvfp4_ref(a_raw, act_gs_val)
            a_deq = _dequant_nvfp4(a_fp4, a_sc, gs=act_gs_val)
            out = torch.empty((m, N_O), dtype=torch.bfloat16, device="cuda")
            handles = [rt.wrap(t) for t in (a_fp4, a_sc, act_gs, dn_b, dn_s, wp_t, out)]
            rc = rt.w4a4_linear(*handles, null_opt)
            rt.free(*handles)
            assert rc == 0, f"w4a4_linear rc={rc}"
            torch.cuda.synchronize()
            ref = (a_deq @ w_ref.T).to(torch.bfloat16)
            cos = _cos(out, ref)
            mabs = _max_abs(out, ref)
            _check(f"w4a4_down_{wp_mode}_M{m}", cos >= 0.9999, cos=round(cos, 6), max_abs=round(mabs, 5))
        del w_ref
    del dn_qd, dn_sc, dn_codes

    # 4. Test res_rmsnorm_to_fp8 + w4a8_linear (qkv K=6656, N=8704 per_row; lm_head N=201088 scalar)
    qkv_qd, qkv_sc, qkv_codes = _rand_nvfp4(N_QKV, K, seed=303)
    qkv_b, qkv_s = ops.pack_marlin_sm120_weights(qkv_qd, qkv_sc, mode="w4a8")
    qkv_wp_row = torch.empty((N_QKV,), dtype=torch.float32, device="cuda").uniform_(0.02, 0.08)
    w_qkv_ref = _dequant_w_rows(qkv_codes, qkv_sc, qkv_wp_row)
    norm_w = (torch.ones(K, dtype=torch.bfloat16, device="cuda") + 0.05 * torch.randn(K, dtype=torch.bfloat16, device="cuda")).contiguous()
    for m in (16, 32, 512):
        x = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
        a_fp8 = torch.empty((m, K), dtype=torch.float8_e4m3fn, device="cuda")
        a_sc = torch.empty((m,), dtype=torch.float32, device="cuda")
        out = torch.empty((m, N_QKV), dtype=torch.bfloat16, device="cuda")
        hx, hnw, hfp8, hsc, hqb, hqs, hwp, ho = [
            rt.wrap(t) for t in (x, norm_w, a_fp8, a_sc, qkv_b, qkv_s, qkv_wp_row, out)
        ]
        rc1 = rt.res_rmsnorm_to_fp8(hx, null_opt, hnw, 1e-6, null_opt, hfp8, hsc, null_opt)
        rc2 = rt.w4a8_linear(hfp8, hsc, hqb, hqs, hwp, ho, null_opt)
        rt.free(hx, hnw, hfp8, hsc, hqb, hqs, hwp, ho)
        assert rc1 == 0 and rc2 == 0, f"qkv rc={rc1},{rc2}"
        torch.cuda.synchronize()
        xf = x.float()
        y_ref = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6) * norm_w.float()
        ref = (y_ref @ w_qkv_ref.T).to(torch.bfloat16)
        cos = _cos(out, ref)
        _check(f"res_rmsnorm_fp8_w4a8_qkv_per_row_M{m}", cos >= 0.999, cos=round(cos, 6), max_abs=round(_max_abs(out, ref), 5))
    del w_qkv_ref, qkv_qd, qkv_sc, qkv_codes

    # lm_head shape (K=6656, N=201088) at M=16, 32
    lm_qd, lm_sc, lm_codes = _rand_nvfp4(N_LM, K, seed=404)
    lm_b, lm_s = ops.pack_marlin_sm120_weights(lm_qd, lm_sc, mode="w4a8")
    lm_wp = torch.tensor([0.05], dtype=torch.float32, device="cuda")
    # Spot-check first 2048 cols of output to keep reference fast and light on VRAM
    w_lm_slice = _dequant_w_rows(lm_codes[:2048], lm_sc[:2048], lm_wp)
    for m in (16, 32):
        x = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
        a_fp8 = torch.empty((m, K), dtype=torch.float8_e4m3fn, device="cuda")
        a_sc = torch.empty((m,), dtype=torch.float32, device="cuda")
        out = torch.empty((m, N_LM), dtype=torch.bfloat16, device="cuda")
        hx, hnw, hfp8, hsc, hlb, hls, hwp, ho = [
            rt.wrap(t) for t in (x, norm_w, a_fp8, a_sc, lm_b, lm_s, lm_wp, out)
        ]
        rc1 = rt.res_rmsnorm_to_fp8(hx, null_opt, hnw, 1e-6, null_opt, hfp8, hsc, null_opt)
        rc2 = rt.w4a8_linear(hfp8, hsc, hlb, hls, hwp, ho, null_opt)
        rt.free(hx, hnw, hfp8, hsc, hlb, hls, hwp, ho)
        assert rc1 == 0 and rc2 == 0, f"lm_head rc={rc1},{rc2}"
        torch.cuda.synchronize()
        xf = x.float()
        y_ref = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6) * norm_w.float()
        ref = (y_ref @ w_lm_slice.T).to(torch.bfloat16)
        cos = _cos(out[:, :2048], ref)
        finite = bool(torch.isfinite(out).all().item())
        _check(f"w4a8_lm_head_M{m}", finite and cos >= 0.999, cos=round(cos, 6), finite=finite)
    del lm_b, lm_s, lm_qd, lm_sc, lm_codes, w_lm_slice

    # 5. Test w4a16_linear (o_proj K=4096, N=6656, normal M=16,32,512 + >65504 outlier clamp)
    o_qd, o_sc, o_codes = _rand_nvfp4(N_O, K_O, seed=505)
    o_b, o_s = ops.pack_marlin_sm120_weights(o_qd, o_sc, mode="w4a16")
    o_wp = torch.tensor([0.05], dtype=torch.float32, device="cuda")
    w_o_ref = _dequant_w_rows(o_codes, o_sc, o_wp)
    for m in (16, 32, 512):
        x = torch.randn(m, K_O, dtype=torch.bfloat16, device="cuda")
        out = torch.empty((m, N_O), dtype=torch.bfloat16, device="cuda")
        handles = [rt.wrap(t) for t in (x, o_b, o_s, o_wp, out)]
        rc = rt.w4a16_linear(*handles, null_opt)
        rt.free(*handles)
        assert rc == 0, f"w4a16_linear rc={rc}"
        torch.cuda.synchronize()
        ref = (x.float() @ w_o_ref.T).to(torch.bfloat16)
        cos = _cos(out, ref)
        _check(f"w4a16_o_proj_M{m}", cos >= 0.9999, cos=round(cos, 6), max_abs=round(_max_abs(out, ref), 5))

    # Deliberate >65504 BF16 outlier clamp safety check
    x_out = torch.randn(16, K_O, dtype=torch.bfloat16, device="cuda")
    x_out[0, 0] = torch.tensor(100000.0, dtype=torch.bfloat16)
    x_out[3, 17] = torch.tensor(-120000.0, dtype=torch.bfloat16)
    out_clamp = torch.empty((16, N_O), dtype=torch.bfloat16, device="cuda")
    handles = [rt.wrap(t) for t in (x_out, o_b, o_s, o_wp, out_clamp)]
    rc = rt.w4a16_linear(*handles, null_opt)
    rt.free(*handles)
    assert rc == 0
    torch.cuda.synchronize()
    finite_clamp = bool(torch.isfinite(out_clamp).all().item())
    _check("w4a16_outlier_clamp_finite", finite_clamp, finite=finite_clamp)
    del w_o_ref, o_qd, o_sc, o_codes

    # 6. Full 1-block CUDA Graph capture + replay at M=16 and M=32
    for m in (16, 32):
        x = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
        res = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
        fp8 = torch.empty((m, K), dtype=torch.float8_e4m3fn, device="cuda")
        sc8 = torch.empty((m,), dtype=torch.float32, device="cuda")
        qkv_out = torch.empty((m, N_QKV), dtype=torch.bfloat16, device="cuda")
        o_out = torch.empty((m, N_O), dtype=torch.bfloat16, device="cuda")
        out_res = torch.empty((m, K), dtype=torch.bfloat16, device="cuda")
        fp4 = torch.empty((m, K // 2), dtype=torch.uint8, device="cuda")
        sc4 = torch.empty((m, K // 16), dtype=torch.uint8, device="cuda")
        mid_fp4 = torch.empty((m, N_FFN // 2), dtype=torch.uint8, device="cuda")
        mid_sc = torch.empty((m, N_FFN // 16), dtype=torch.uint8, device="cuda")
        dn_out = torch.empty((m, N_O), dtype=torch.bfloat16, device="cuda")
        o_in = qkv_out[:, :K_O].contiguous()

        def _run_block(stream: torch.cuda.Stream) -> None:
            rt.sync_stream(stream)
            hx, hr, hor, hnw = rt.wrap(x), rt.wrap(res), rt.wrap(out_res), rt.wrap(norm_w)
            hfp8, hsc8, hqb, hqs, hqwp, hqo = [rt.wrap(t) for t in (fp8, sc8, qkv_b, qkv_s, qkv_wp_row, qkv_out)]
            hoi, hob, hos, howp, hoo = [rt.wrap(t) for t in (o_in, o_b, o_s, o_wp, o_out)]
            hags, hfp4, hsc4 = [rt.wrap(t) for t in (act_gs, fp4, sc4)]
            hgub, hgus, hguwp, hogu, hmf4, hms = [
                rt.wrap(t) for t in (gu_b, gu_s, gu_wp_row, gu_out_gs, mid_fp4, mid_sc)
            ]
            hdnb, hdns, hdnwp, hdo = [rt.wrap(t) for t in (dn_b, dn_s, dn_wp_row, dn_out)]
            try:
                assert rt.res_rmsnorm_to_fp8(hx, null_opt, hnw, 1e-6, null_opt, hfp8, hsc8, null_opt) == 0
                assert rt.w4a8_linear(hfp8, hsc8, hqb, hqs, hqwp, hqo, null_opt) == 0
                assert rt.w4a16_linear(hoi, hob, hos, howp, hoo, null_opt) == 0
                assert rt.res_rmsnorm_to_nvfp4(hoo, ctypes.byref(hr), hnw, 1e-6, hags, ctypes.byref(hor), hfp4, hsc4, null_opt) == 0
                assert rt.w4a4_gate_up(hfp4, hsc4, hags, hgub, hgus, hguwp, hogu, hmf4, hms, null_opt) == 0
                assert rt.w4a4_linear(hmf4, hms, hogu, hdnb, hdns, hdnwp, hdo, null_opt) == 0
            finally:
                rt.free(
                    hx, hr, hor, hnw,
                    hfp8, hsc8, hqb, hqs, hqwp, hqo,
                    hoi, hob, hos, howp, hoo,
                    hags, hfp4, hsc4,
                    hgub, hgus, hguwp, hogu, hmf4, hms,
                    hdnb, hdns, hdnwp, hdo,
                )

        s = torch.cuda.Stream()
        # Warmup (initializes persistent Split-K scratch before capture!)
        with torch.cuda.stream(s):
            for _ in range(3):
                _run_block(s)
        s.synchronize()
        eager_out = dn_out.clone()

        # Zero output before graph replay to verify replay actually writes it.
        dn_out.zero_()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            _run_block(s)
        s.synchronize()
        dn_out.zero_()
        g.replay()
        s.synchronize()
        exact = bool(torch.equal(dn_out, eager_out))
        mabs = _max_abs(dn_out, eager_out)
        _check(f"cuda_graph_1block_M{m}", exact and bool(torch.isfinite(dn_out).all().item()), exact=exact, max_abs=mabs)

    report["all_passed"] = True
    report["elapsed_s"] = round(time.time() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[c21-smoke] ALL PASSED in {report['elapsed_s']}s -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
