"""Unit tests for Wave 3 Ampere/Ada DFlash-2 v7 export patcher."""

from __future__ import annotations

import importlib.util
import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[1]
PATCHER_PATH = ROOT / "scripts" / "patch_executorch_export_d1.py"


def _load_d1():
    spec = importlib.util.spec_from_file_location("patch_executorch_export_d1", PATCHER_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_fq4_module_syntax_and_ops():
    d1 = _load_d1()
    compile(d1.FQ4_KERNEL_MODULE, "fq4_w4a16_gemm.py", "exec")
    assert 'triton::fq4_w4a16_linear' in d1.FQ4_KERNEL_MODULE
    assert 'triton::fq4_w4a16_gated_linear' in d1.FQ4_KERNEL_MODULE
    assert '_fq4_splitk_reduce_kernel' in d1.FQ4_KERNEL_MODULE


def test_patch_source_transformations_cuda_d1_idempotent():
    d1 = _load_d1()
    sample = '''    quant_mode = (mode or os.environ.get("MUSE_OPT_DRAFT_QUANT", "w4a16")).strip().lower()
    if quant_mode not in ("w4a16", "w4a8"):
        raise ValueError(f"Unsupported MUSE_OPT_DRAFT_QUANT={quant_mode!r}; expected 'w4a16' or 'w4a8'")
'''
    out = d1.patch_source_transformations_cuda_d1(sample)
    assert "fq4_w4a16" in out
    assert "_Fq4GatedDFlashMLP" in out
    assert "_Fq4Linear" in out
    assert d1.patch_source_transformations_cuda_d1(out) == out
