"""CPU-only unit tests for Marlin-Sm120 Pro F7 ops, packer, and patcher."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import tempfile

import numpy as np
import pytest
import torch
from torch._inductor import config as inductor_config

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ET_CACHE = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")


def _load_script(name: str):
    p = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pack_marlin_sm120_matches_reference_lab():
    ops = _load_script("marlin_sm120_ops")
    lab = _load_script("bench_marlin_sm120_lab")

    rng = np.random.default_rng(42)
    N, K = 128, 256
    w_codes_np = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
    w_sc_np = rng.integers(1, 120, size=(N, K // 16), dtype=np.uint8)

    ref_b16, ref_b8, ref_b4, ref_sp = lab._pack_weights_all(w_codes_np, w_sc_np)
    gn, kt = N // 64, K // 64
    n_chunks = N // 16

    def _to_unified_b(raw: bytes) -> np.ndarray:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(gn, kt, 4, 32, 16)
        return np.transpose(arr, (1, 0, 2, 3, 4)).reshape(kt, n_chunks, 32, 16)

    def _to_unified_s(raw: bytes) -> np.ndarray:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(gn, kt, 4, 64)
        return np.transpose(arr, (1, 0, 2, 3)).reshape(kt, n_chunks, 64)

    wc_t = torch.from_numpy(w_codes_np)
    ws_t = torch.from_numpy(w_sc_np)
    # Also verify torchao nibble pack/unpack round-trip.
    qdata = (wc_t[:, 0::2] | (wc_t[:, 1::2] << 4)).contiguous()

    for mode, ref_b in (("w4a16", ref_b16), ("w4a8", ref_b8), ("w4a4", ref_b4)):
        bp, sp = ops.pack_marlin_sm120_weights(qdata, ws_t, mode=mode)
        np.testing.assert_array_equal(bp.numpy(), _to_unified_b(ref_b))
        np.testing.assert_array_equal(sp.numpy(), _to_unified_s(ref_sp))

    # Verify interleaved gate_up puts gate in even 16-col chunks and up in odd chunks.
    g_codes = w_codes_np[:64]
    u_codes = w_codes_np[64:]
    bp_gu, sp_gu = ops.pack_marlin_sm120_weights(qdata, ws_t, mode="w4a4", interleave_gate_up=True)
    bp_g, sp_g = ops.pack_marlin_sm120_codes(torch.from_numpy(g_codes), torch.from_numpy(w_sc_np[:64]), mode="w4a4")
    bp_u, sp_u = ops.pack_marlin_sm120_codes(torch.from_numpy(u_codes), torch.from_numpy(w_sc_np[64:]), mode="w4a4")
    np.testing.assert_array_equal(bp_gu[:, 0::2].numpy(), bp_g.numpy())
    np.testing.assert_array_equal(bp_gu[:, 1::2].numpy(), bp_u.numpy())
    np.testing.assert_array_equal(sp_gu[:, 0::2].numpy(), sp_g.numpy())
    np.testing.assert_array_equal(sp_gu[:, 1::2].numpy(), sp_u.numpy())


def test_f7_patcher_idempotent_against_executorch_cache():
    if not ET_CACHE.is_dir():
        pytest.skip("ExecuTorch build cache not present")
    f7 = _load_script("patch_executorch_export_f7_frontier_sm120")

    for rel, fn in (
        ("backends/cuda/cuda_backend.py", f7.patch_cuda_backend_f7),
        ("examples/models/muse-glimmer/source_transformations/cuda.py", f7.patch_glimmer_cuda_f7),
        ("examples/models/muse-glimmer/export/export_solo.py", f7.patch_export_solo_f7),
    ):
        orig = (ET_CACHE / rel).read_text(encoding="utf-8")
        once = fn(orig)
        assert once != orig, f"{rel} patch did not modify source"
        twice = fn(once)
        assert twice == once, f"{rel} patch is not idempotent"


def test_aoti_codegen_all_six_marlin_shims():
    ops = _load_script("marlin_sm120_ops")

    # Replace cuda prefix with cpu for local CPU-only AOTInductor codegen test.
    cpu_shims = {
        op: [decl.replace("aoti_torch_cuda_", "aoti_torch_cpu_") for decl in decls]
        for op, decls in ops.MARLIN_SM120_C_SHIMS.items()
    }

    class Smoke(torch.nn.Module):
        def forward(self, x, res, w, act_gs, b4, s4, wp, wp_gu, b8, s8, b16, s16):
            m, k = x.shape
            fp4 = torch.empty((m, k // 2), dtype=torch.uint8)
            sc4 = torch.empty((m, k // 16), dtype=torch.uint8)
            out_res = torch.empty_like(x)
            ops.OP_RES_RMSNORM_TO_NVFP4(x, res, w, 1e-6, act_gs, out_res, fp4, sc4)
            fp4_m = torch.empty((m, k // 2), dtype=torch.uint8)
            sc4_m = torch.empty((m, k // 16), dtype=torch.uint8)
            ops.OP_W4A4_GATE_UP_SWIGLU_NVFP4(fp4, sc4, act_gs, b4, s4, wp_gu, act_gs, fp4_m, sc4_m)
            out4 = torch.empty((m, 128), dtype=x.dtype)
            ops.OP_W4A4_LINEAR(fp4_m, sc4_m, act_gs, b4, s4, wp, out4)
            fp8 = torch.empty((m, k), dtype=torch.float8_e4m3fn)
            sc8 = torch.empty((m,), dtype=torch.float32)
            ops.OP_RES_RMSNORM_TO_FP8(out_res, None, w, 1e-6, None, fp8, sc8)
            out8 = torch.empty((m, 128), dtype=x.dtype)
            ops.OP_W4A8_LINEAR(fp8, sc8, b8, s8, wp, out8)
            out16 = torch.empty((m, 128), dtype=x.dtype)
            ops.OP_W4A16_LINEAR(out8, b16, s16, wp, out16)
            return out4, out16

    args = (
        torch.randn(16, 128, dtype=torch.bfloat16),
        torch.randn(16, 128, dtype=torch.bfloat16),
        torch.ones(128, dtype=torch.float32),
        torch.ones(1, dtype=torch.float32),
        torch.zeros((2, 8, 32, 16), dtype=torch.uint8),
        torch.zeros((2, 8, 64), dtype=torch.uint8),
        torch.ones(1, dtype=torch.float32),
        torch.ones(256, dtype=torch.float32),
        torch.zeros((2, 8, 32, 16), dtype=torch.uint8),
        torch.zeros((2, 8, 64), dtype=torch.uint8),
        torch.zeros((2, 8, 32, 16), dtype=torch.uint8),
        torch.zeros((2, 8, 64), dtype=torch.uint8),
    )
    ep = torch.export.export(Smoke(), args)
    with tempfile.TemporaryDirectory() as d:
        with inductor_config.patch(
            {
                "aot_inductor.custom_ops_to_c_shims": cpu_shims,
                "aot_inductor.output_path": f"{d}/smoke.so",
            }
        ):
            try:
                torch._inductor.aot_compile(ep.module(), args)
            except Exception:
                pass  # Expected: link fails without CPU definitions of the CUDA shims.
        wrappers = list(pathlib.Path(d).rglob("*.wrapper.cpp"))
        assert wrappers, "expected Inductor to emit wrapper.cpp"
        txt = wrappers[0].read_text(encoding="utf-8")
        for op_name in (
            "aoti_torch_cpu_marlin_sm120_res_rmsnorm_to_nvfp4",
            "aoti_torch_cpu_marlin_sm120_res_rmsnorm_to_fp8",
            "aoti_torch_cpu_marlin_sm120_w4a4_linear",
            "aoti_torch_cpu_marlin_sm120_w4a4_gate_up_swiglu_nvfp4",
            "aoti_torch_cpu_marlin_sm120_w4a8_linear",
            "aoti_torch_cpu_marlin_sm120_w4a16_linear",
        ):
            assert f"{op_name}(" in txt, f"missing generated call to {op_name}"
        assert "nullptr, nullptr" not in txt  # res_rmsnorm_to_fp8 passes (..., nullptr, 1e-06, nullptr, ...)
        assert "1e-06, nullptr," in txt


def test_fallback_kernel_keys_and_w4a8_n64_padding():
    ops = _load_script("marlin_sm120_ops")
    base_names = [
        "marlin_sm120_res_rmsnorm_to_nvfp4",
        "marlin_sm120_res_rmsnorm_to_fp8",
        "marlin_sm120_w4a4_linear",
        "marlin_sm120_w4a4_gate_up_swiglu_nvfp4",
        "marlin_sm120_w4a8_linear",
        "marlin_sm120_w4a16_linear",
    ]
    assert len(ops.MARLIN_SM120_FALLBACK_KERNELS) == 12
    for name in base_names:
        assert f"marlin_sm120::{name}" in ops.MARLIN_SM120_FALLBACK_KERNELS
        assert f"aoti_torch_cuda_{name}" in ops.MARLIN_SM120_FALLBACK_KERNELS

    class _FakeNVFP4:
        def __init__(self, n: int, k: int):
            self.shape = (n, k)
            self.qdata = torch.zeros((n, k // 2), dtype=torch.uint8)
            self.scale = torch.ones((n, k // 16), dtype=torch.uint8)
            self.per_tensor_scale = torch.linspace(0.01, 0.1, n, dtype=torch.float32)

    class _FakeLinear(torch.nn.Module):
        def __init__(self, n: int, k: int):
            super().__init__()
            self.weight = _FakeNVFP4(n, k)

    mod = ops.MarlinSm120W4A8Linear(_FakeLinear(192, 128))
    assert mod.out_features == 192
    assert mod.padded_out_features == 256
    assert mod.b_pack.shape == (2, 16, 32, 16)
    assert mod.s_pack.shape == (2, 16, 64)
    assert mod.w_pts.shape == (256,)
    assert torch.equal(mod.w_pts[192:], torch.zeros(64))
    y = mod(torch.randn(2, 16, 128, dtype=torch.bfloat16))
    assert y.shape == (2, 16, 192)
