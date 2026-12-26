"""CPU-only unit tests for scripts/patch_executorch_export_f5_frontier_sm89.py."""

from __future__ import annotations

import importlib.util
import pathlib
import py_compile
import shutil

import pytest

ET_CACHE = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")
PATCHER_PATH = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "patch_executorch_export_f5_frontier_sm89.py"

REL_FILES = [
    "backends/cuda/triton/kernels/quant_kv.py",
    "examples/models/muse-glimmer/loaders/dflash_loader.py",
    "examples/models/muse-glimmer/source_transformations/cuda.py",
    "examples/models/muse-glimmer/source_transformations/torchao_8da4w.py",
    "examples/models/muse-glimmer/model/model.py",
    "examples/models/muse-glimmer/export/export_solo.py",
    "examples/models/muse-glimmer/export/export_dflash.py",
    "extension/llm/cache/update_and_attend.py",
    "backends/cuda/triton/kernels/sdpa_varlen.py",
    "backends/cuda/passes/lower_offgraph_kv.py",
    "backends/cuda/triton/kernels/int8_act_quant.py",
    "backends/cuda/q4_zpf16_a8_linear.py",
]


def _load_patcher():
    spec = importlib.util.spec_from_file_location("patch_f5_sm89", PATCHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not ET_CACHE.is_dir(), reason="ExecuTorch cache not present")
def test_f5_frontier_sm89_patcher_applies_idempotently_and_excludes_blackwell_ptx(
    tmp_path: pathlib.Path,
) -> None:
    for rel in REL_FILES:
        src = ET_CACHE / rel
        if not src.exists():
            pytest.skip(f"Missing {src}")
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    qkv_orig = (tmp_path / "backends/cuda/triton/kernels/quant_kv.py").read_text(encoding="utf-8")

    mod = _load_patcher()
    modified1 = mod.apply_all(tmp_path)
    assert len(modified1) >= 8
    all_files = REL_FILES + [
        "backends/cuda/triton/kernels/fq4_w4a16_gemm.py",
        "backends/cuda/triton/kernels/w8a16_conv_proj.py",
    ]
    snap1 = {rel: (tmp_path / rel).read_text(encoding="utf-8") for rel in all_files}

    # Verify byte-for-byte idempotency on second run.
    mod.apply_all(tmp_path)
    snap2 = {rel: (tmp_path / rel).read_text(encoding="utf-8") for rel in all_files}
    assert snap1 == snap2

    # Verify every touched file compiles cleanly.
    for rel in all_files:
        py_compile.compile(str(tmp_path / rel), doraise=True)

    # Confirm Blackwell-only quant_kv.py PTX patch is NOT applied on sm89/sm86.
    qkv_after = (tmp_path / "backends/cuda/triton/kernels/quant_kv.py").read_text(encoding="utf-8")
    assert qkv_after == qkv_orig
    assert "cvt.rn.f16x2.e2m1x2" not in qkv_after

    # Assert key arch-agnostic F4+F5 markers.
    sdpa = (tmp_path / "backends/cuda/triton/kernels/sdpa_varlen.py").read_text(encoding="utf-8")
    assert "_TIDAL_TOP_B = 192" in sdpa
    assert "SUB_M: tl.constexpr = 8" in sdpa
    assert sdpa.count("SUB_M=8,") == 2
    assert "num_splits = (64 if tidal_mode == 1 else (32 if M <= 16 else 16)) if M <= 32 else 16" in sdpa
    assert "num_splits = (8 if M <= 32 else 4) if window > 0 else 8" in sdpa
    assert "num_stages=3," in sdpa
    assert "num_stages=2," in sdpa

    solo = (tmp_path / "examples/models/muse-glimmer/export/export_solo.py").read_text(encoding="utf-8")
    assert "torch.zeros((2, 192)" in solo
    assert "torch.zeros((2, 128)" not in solo

    # Verify run_export_b2_sm86.sh supports MUSE_OPT_F3_PREFLIGHT_TEST with q4_gs32_zpf16.
    exp_sh = (pathlib.Path(__file__).resolve().parents[1] / "scripts" / "run_export_b2_sm86.sh").read_text()
    assert "MUSE_OPT_PREFLIGHT_KV_DTYPE=q4_gs32_zpf16" in exp_sh
