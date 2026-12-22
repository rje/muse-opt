"""Unit tests for Wave 6A F2 export patchers (sm_120 split_k pin + post_attn_norm fold, sm_89 post_attn_norm fold + W4-conv)."""

from __future__ import annotations

import importlib.util
import pathlib
import py_compile
import shutil

import pytest

ET_CACHE = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")
SCRIPTS_DIR = pathlib.Path(__file__).resolve().parents[1] / "scripts"

SM89_FILES = [
    "backends/cuda/triton/kernels/int8_act_quant.py",
    "backends/cuda/q4_zpf16_a8_linear.py",
    "examples/models/muse-glimmer/source_transformations/cuda.py",
    "examples/models/muse-glimmer/source_transformations/torchao_8da4w.py",
    "examples/models/muse-glimmer/model/model.py",
    "examples/models/muse-glimmer/export/export_dflash.py",
    "examples/models/muse-glimmer/loaders/dflash_loader.py",
]

SM120_FILES = [
    "backends/cuda/triton/kernels/nvfp4_small_m_gemm.py",
    "backends/cuda/triton/kernels/nvfp4_gated_gemm.py",
    "backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py",
    "examples/models/muse-glimmer/source_transformations/nvfp4.py",
    "examples/models/muse-glimmer/loaders/checkpoint_loader.py",
    "examples/models/muse-glimmer/model/model.py",
    "examples/models/muse-glimmer/export/export_dflash.py",
]


def _load(name: str):
    p = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _copy_tree(tmp_path: pathlib.Path, files: list[str]) -> pathlib.Path:
    for rel in files:
        src = ET_CACHE / rel
        if not src.exists():
            pytest.skip(f"ExecuTorch cache file missing: {src}")
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return tmp_path


def test_patch_f2_sm120_idempotent_and_compiles(tmp_path: pathlib.Path):
    root = _copy_tree(tmp_path, SM120_FILES)
    mod = _load("patch_executorch_export_f2_sm120")

    first = mod.apply_all(root)
    assert first
    assert mod.apply_all(root) == []

    for rel in SM120_FILES + [
        "backends/cuda/triton/kernels/nvfp4_bf16_gated_gemm.py",
        "backends/cuda/triton/kernels/w8a16_conv_proj.py",
    ]:
        py_compile.compile(str(root / rel), doraise=True)

    sm_src = (root / "backends/cuda/triton/kernels/nvfp4_small_m_gemm.py").read_text()
    assert "if _n == 8704 and _k == 6656:" in sm_src
    assert "launch_w4a16(bucket, x, qdata, scale, pts, unit_scale, 2, None, gs, output_dtype)" in sm_src
    assert "if _n == 6656 and _k == 4096:" in sm_src
    assert "launch_w4a16(bucket, x, qdata, scale, pts, unit_scale, 4, None, gs, output_dtype)" in sm_src

    gated_src = (root / "backends/cuda/triton/kernels/nvfp4_gated_gemm.py").read_text()
    assert "_fused_postnorm_res_rmsnorm_nvfp4_quant_1pass" in gated_src
    assert "triton::postnorm_res_rmsnorm_nvfp4_quant" in gated_src
    assert "_nvfp4_block_scale_values" not in gated_src
    assert "_nvfp4_e2m1_round" not in gated_src

    disp_src = (root / "backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py").read_text()
    assert "triton::nvfp4_postnorm_res_rmsnorm_gated_linear" in disp_src
    assert disp_src.count("statically_known_true(x_flat.shape[0] <= 64)") == 2

    exp_src = (root / "examples/models/muse-glimmer/export/export_dflash.py").read_text()
    assert exp_src.index("w8a16_conv_proj") < exp_src.index("single_manifest = enable_dflash_offgraph_kv_cache")

    model_src = (root / "examples/models/muse-glimmer/model/model.py").read_text()
    assert "forward_with_post_norm_residual" in model_src


def test_patch_f2_sm89_idempotent_and_compiles(tmp_path: pathlib.Path):
    root = _copy_tree(tmp_path, SM89_FILES)
    mod = _load("patch_executorch_export_f2_sm89")

    first = mod.apply_all(root)
    assert first
    assert mod.apply_all(root) == []

    for rel in SM89_FILES + [
        "backends/cuda/triton/kernels/fq4_w4a16_gemm.py",
        "backends/cuda/triton/kernels/w8a16_conv_proj.py",
    ]:
        py_compile.compile(str(root / rel), doraise=True)

    int8_src = (root / "backends/cuda/triton/kernels/int8_act_quant.py").read_text()
    assert "_fused_postnorm_res_rmsnorm_int8_quant_1pass" in int8_src
    assert "triton::postnorm_res_rmsnorm_int8_act_quant" in int8_src

    lin_src = (root / "backends/cuda/q4_zpf16_a8_linear.py").read_text()
    assert "def q4_zpf16_a8_postnorm_res_norm_gated_linear(" in lin_src

    exp_src = (root / "examples/models/muse-glimmer/export/export_dflash.py").read_text()
    assert exp_src.index("w8a16_conv_proj") < exp_src.index("single_manifest = enable_dflash_offgraph_kv_cache")

    model_src = (root / "examples/models/muse-glimmer/model/model.py").read_text()
    assert "forward_with_post_norm_residual" in model_src
