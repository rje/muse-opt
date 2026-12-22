"""Unit tests for Wave 3B Blackwell sm_120 NVFP4 export patcher."""

from __future__ import annotations

import importlib.util
import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[1]
PATCHER_PATH = ROOT / "scripts" / "patch_executorch_export_nvfp4_d1.py"


def _load_nvfp4_d1():
    spec = importlib.util.spec_from_file_location("patch_executorch_export_nvfp4_d1", PATCHER_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_nvfp4_gated_module_syntax():
    mod = _load_nvfp4_d1()
    compile(mod.NVFP4_BF16_GATED_MODULE, "nvfp4_bf16_gated_gemm.py", "exec")
    assert "cvt.rn.f16x2.e2m1x2" in mod.NVFP4_BF16_GATED_MODULE
    assert "triton::nvfp4_bf16_gate_up" in mod.NVFP4_BF16_GATED_MODULE


def test_patch_nvfp4_small_m_gemm_and_idempotency():
    et_file = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch/backends/cuda/triton/kernels/nvfp4_small_m_gemm.py")
    if not et_file.is_file():
        return
    mod = _load_nvfp4_d1()
    src = et_file.read_text(encoding="utf-8")
    out = mod.patch_nvfp4_small_m_gemm(src)
    assert "NATIVE_FP4: tl.constexpr = False" in out
    assert "cvt.rn.f16x2.e2m1x2" in out
    assert "NATIVE_FP4=_has_native_fp4_conversion()" in out
    assert mod.patch_nvfp4_small_m_gemm(out) == out
    compile(out, "nvfp4_small_m_gemm.py", "exec")


def test_patch_export_dflash_nvfp4_fuse_and_idempotency():
    et_file = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch/examples/models/muse-glimmer/export/export_dflash.py")
    if not et_file.is_file():
        return
    mod = _load_nvfp4_d1()
    src = et_file.read_text(encoding="utf-8")
    out = mod.patch_export_dflash_nvfp4_fuse(src)
    assert "_Nvfp4Bf16GatedDFlashMLP" in out
    assert mod.patch_export_dflash_nvfp4_fuse(out) == out
    compile(out, "export_dflash.py", "exec")
