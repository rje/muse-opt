"""CPU-only unit tests for scripts/patch_executorch_export_f6_frontier_sm120.py."""

from __future__ import annotations

import importlib.util
import pathlib
import py_compile
import shutil

import pytest

ET_CACHE = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")
PATCHER_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "scripts"
    / "patch_executorch_export_f6_frontier_sm120.py"
)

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
    spec = importlib.util.spec_from_file_location("patch_f6", PATCHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not ET_CACHE.is_dir(), reason="ExecuTorch cache not present")
def test_f6_frontier_patcher_applies_idempotently_and_compiles(tmp_path: pathlib.Path) -> None:
    for rel in REL_FILES:
        src = ET_CACHE / rel
        if not src.exists():
            pytest.skip(f"Missing {src}")
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    mod = _load_patcher()
    modified1 = mod.apply_all(tmp_path)
    assert len(modified1) >= 12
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

    # Assert key F6 markers.
    gu = (tmp_path / "backends/cuda/triton/kernels/nvfp4_gated_gemm.py").read_text()
    assert "[muse-opt F6-SM120]" in gu
    assert '{"BM": 32, "BN": 128, "BK": 512}' in gu
    assert "if _n == 39936 and _k == 6656:" in gu

    qg = (tmp_path / "backends/cuda/triton/kernels/nvfp4_quantized_gemm.py").read_text()
    assert "[muse-opt F6-SM120]" in qg
    assert '{"BM": 32, "BN": 64, "BK": 512, "GROUP_M": 1}' in qg
    assert "split_k=2, output_dtype=output_dtype," in qg

    sm = (tmp_path / "backends/cuda/triton/kernels/nvfp4_small_m_gemm.py").read_text()
    assert "[muse-opt F6-SM120]" in sm
    assert "if _n == 8704 and _k == 6656 and _sk == 2 and _m <= 32:" in sm
    assert "_sk = 1 if bucket == 32 else 4" in sm

    mx = (tmp_path / "backends/cuda/triton/kernels/nvfp4_mxfp8.py").read_text()
    assert "[muse-opt F6-SM120]" in mx
    assert "if _n >= 150000 and _m <= 32 and _sk == 1:" in mx

    sdpa = (tmp_path / "backends/cuda/triton/kernels/sdpa_varlen.py").read_text()
    assert "[muse-opt F6-SM120]" in sdpa
    assert "block_m = (32 if M > 16 else 16) if (window > 0 and M <= 32) else 64" in sdpa
    assert "num_splits = 4 if window > 0 else 8" in sdpa
