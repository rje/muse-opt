"""CPU-only unit tests for scripts/patch_executorch_export_f4_frontier_sm120.py."""

from __future__ import annotations

import importlib.util
import pathlib
import py_compile
import shutil

import pytest

ET_CACHE = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")
PATCHER_PATH = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "patch_executorch_export_f4_frontier_sm120.py"

REL_FILES = [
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
    spec = importlib.util.spec_from_file_location("patch_f4", PATCHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not ET_CACHE.is_dir(), reason="ExecuTorch cache not present")
def test_f4_frontier_patcher_applies_idempotently_and_compiles(tmp_path: pathlib.Path) -> None:
    for rel in REL_FILES:
        src = ET_CACHE / rel
        if not src.exists():
            pytest.skip(f"Missing {src}")
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    mod = _load_patcher()
    modified1 = mod.apply_all(tmp_path)
    assert len(modified1) >= 9
    snap1 = {rel: (tmp_path / rel).read_text(encoding="utf-8") for rel in REL_FILES + ["backends/cuda/triton/kernels/nvfp4_bf16_gated_gemm.py", "backends/cuda/triton/kernels/w8a16_conv_proj.py"]}

    # Verify byte-for-byte idempotency on second run.
    mod.apply_all(tmp_path)
    snap2 = {rel: (tmp_path / rel).read_text(encoding="utf-8") for rel in snap1}
    assert snap1 == snap2

    # Verify every touched file compiles cleanly.
    for rel in REL_FILES + ["backends/cuda/triton/kernels/nvfp4_bf16_gated_gemm.py", "backends/cuda/triton/kernels/w8a16_conv_proj.py"]:
        py_compile.compile(str(tmp_path / rel), doraise=True)

    # Assert key F4 markers and TOP_B=192 consistency.
    qg = (tmp_path / "backends/cuda/triton/kernels/nvfp4_quantized_gemm.py").read_text()
    assert "def nvfp4_nvfp4_prequant_linear(" in qg
    assert '_size_hint(values["M"]) <= 64' in qg

    gg = (tmp_path / "backends/cuda/triton/kernels/nvfp4_gated_gemm.py").read_text()
    assert "def _gate_up_to_nvfp4(" in gg
    assert "def nvfp4_nvfp4_gate_up_prequant_to_nvfp4(" in gg
    assert "(a, sa, g, qdata, scale, per_tensor_scale, static_out_scale, q_out, s_out, g_out, m, n, k),\n        10," in gg

    disp = (tmp_path / "backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py").read_text()
    assert "MUSE_OPT_LM_HEAD_MXFP8" in disp
    assert "nvfp4_postnorm_res_rmsnorm_mlp_fused" in disp

    sm = (tmp_path / "backends/cuda/triton/kernels/nvfp4_small_m_gemm.py").read_text()
    assert "clamped-FP16 native cvt.rn.f16x2.e2m1x2 dot" in sm
    assert "bucket <= 64" in sm

    bf16g = (tmp_path / "backends/cuda/triton/kernels/nvfp4_bf16_gated_gemm.py").read_text()
    assert "clamped-FP16 dot in DFlashMLP gate_up" in bf16g

    mx = (tmp_path / "backends/cuda/triton/kernels/nvfp4_mxfp8.py").read_text()
    assert "(16, 64, 256, 1, 4, 2)" in mx

    sdpa = (tmp_path / "backends/cuda/triton/kernels/sdpa_varlen.py").read_text()
    assert "_TIDAL_TOP_B = 192" in sdpa
    assert "num_splits = 32 if M <= 32 else 16" in sdpa
    assert "num_splits = (8 if M <= 32 else 4) if window > 0 else 8" in sdpa
    assert "num_splits = 1 if window > 0 else 8" not in sdpa
    assert "N_M_TILES=n_m_tiles" in sdpa
    assert "if TIDAL_MODE == 1 and m_tile == 0:" not in sdpa
    assert "tl.cumsum(take.to(tl.int32), axis=0)" in sdpa

    solo = (tmp_path / "examples/models/muse-glimmer/export/export_solo.py").read_text()
    assert "torch.zeros((2, 192)" in solo
    assert "torch.zeros((2, 128)" not in solo
