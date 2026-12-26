"""CPU-only unit tests for scripts/patch_executorch_export_f5_frontier_sm120.py."""

from __future__ import annotations

import importlib.util
import pathlib
import py_compile
import shutil

import pytest

ET_CACHE = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")
PATCHER_PATH = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "patch_executorch_export_f5_frontier_sm120.py"

REL_FILES = [
    "backends/cuda/triton/kernels/quant_kv.py",
    "backends/cuda/triton/kernels/nvfp4_small_m_gemm.py",
    "backends/cuda/triton/kernels/nvfp4_gated_gemm.py",
    "backends/cuda/triton/kernels/nvfp4_quantized_gemm.py",
    "backends/cuda/triton/kernels/nvfp4_mxfp8.py",
    "backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py",
    "backends/cuda/triton/kernels/sdpa_varlen.py",
    "backends/cuda/passes/lower_offgraph_kv.py",
    "extension/llm/cache/update_and_attend.py",
    "examples/models/muse-glimmer/source_transformations/cuda.py",
    "examples/models/muse-glimmer/source_transformations/nvfp4.py",
    "examples/models/muse-glimmer/loaders/checkpoint_loader.py",
    "examples/models/muse-glimmer/model/model.py",
    "examples/models/muse-glimmer/export/export_solo.py",
    "examples/models/muse-glimmer/export/export_dflash.py",
]


def _load_patcher():
    spec = importlib.util.spec_from_file_location("patch_f5", PATCHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not ET_CACHE.is_dir(), reason="ExecuTorch cache not present")
def test_f5_frontier_patcher_applies_idempotently_and_compiles(tmp_path: pathlib.Path) -> None:
    for rel in REL_FILES:
        src = ET_CACHE / rel
        if not src.exists():
            pytest.skip(f"Missing {src}")
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    mod = _load_patcher()
    modified1 = mod.apply_all(tmp_path)
    assert len(modified1) >= 10
    all_files = REL_FILES + [
        "backends/cuda/triton/kernels/nvfp4_bf16_gated_gemm.py",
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

    # Assert key F5 markers.
    qkv = (tmp_path / "backends/cuda/triton/kernels/quant_kv.py").read_text()
    assert "_NATIVE_FP4_KV = tl.constexpr(" in qkv
    assert "tl.reduce(q[:, :, None], 2, _first).to(tl.uint32)" in qkv
    assert "cvt.rn.f16x2.e2m1x2" in qkv
    assert "mul.rn.f16x2" in qkv
    assert "cvt.rn.bf16.f16" in qkv

    sdpa = (tmp_path / "backends/cuda/triton/kernels/sdpa_varlen.py").read_text()
    assert "SUB_M: tl.constexpr = 8" in sdpa
    assert "wrap_triton(_sdpa_varlen_tree_merge_kernel)[(n_m_tiles * (block_m // 8), Hkv)](" in sdpa
    assert sdpa.count("SUB_M=8,") == 2
    assert "num_splits = (64 if tidal_mode == 1 else (32 if M <= 16 else 16)) if M <= 32 else 16" in sdpa
    assert "num_stages=3," in sdpa
    assert "num_stages=2," in sdpa

    mx = (tmp_path / "backends/cuda/triton/kernels/nvfp4_mxfp8.py").read_text()
    assert "p_half = p * 0.5" in mx
    assert "mult = c * p_half" in mx

    disp = (tmp_path / "backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py").read_text()
    assert "def _mxfp8_linear(flat, w, output_dtype, split_k: int = -1):" in disp
    assert "return _mxfp8_linear(flat, w, result_dtype or flat.dtype, split_k=1)" in disp
    assert "split_k=split_k," in disp

    # Confirm run_export_nvfp4_d1_sm120.sh resets quant_kv.py cleanly.
    exp_sh = (pathlib.Path(__file__).resolve().parents[1] / "scripts" / "run_export_nvfp4_d1_sm120.sh").read_text()
    assert "backends/cuda/triton/kernels/quant_kv.py" in exp_sh
