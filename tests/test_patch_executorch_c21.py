"""Unit tests for scripts/patch_executorch_c21.py."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_c21():
    p = REPO_ROOT / "scripts/patch_executorch_c21.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_c21", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_patch_cuda_cmake_c21_is_idempotent():
    c21 = _load_c21()
    sample = (
        'if(_executorch_cuda_arch_numeric)\n'
        '  set(CMAKE_CUDA_ARCHITECTURES "${_executorch_cuda_arch_numeric}")\n'
        'endif()\n'
        'find_package_torch()\n'
        'if(NOT EXECUTORCH_BUILD_ROCM AND CMAKE_CUDA_COMPILER)\n'
        '  list(APPEND _aoti_cuda_shim_sources runtime/shims/index.cu\n'
        '       runtime/shims/int4mm.cu runtime/shims/sort.cu runtime/shims/rand.cu\n'
        '  )\n'
        'endif()\n'
        'add_library(aoti_cuda_shims SHARED ${_aoti_cuda_shim_sources})\n'
    )
    once = c21.patch_cuda_cmake_c21(sample)
    assert "marlin_sm120_objs" not in once
    assert 'list(TRANSFORM _executorch_cuda_arch_numeric REPLACE "^120-real$" "120a-real")' in once
    assert 'string(REPLACE "arch=compute_120,code=sm_120" "arch=compute_120a,code=sm_120a"' in once
    assert "list(APPEND _aoti_cuda_shim_sources runtime/shims/marlin_sm120_shims.cu)" in once
    assert 'PROPERTIES COMPILE_OPTIONS "--use_fast_math"' in once
    twice = c21.patch_cuda_cmake_c21(once)
    assert twice == once


def test_marlin_sm120_shims_export_all_six_symbols():
    hdr = (REPO_ROOT / "scripts/marlin_sm120_shims.h").read_text(encoding="utf-8")
    src = (REPO_ROOT / "scripts/marlin_sm120_shims.cu").read_text(encoding="utf-8")
    expected = [
        "aoti_torch_cuda_marlin_sm120_res_rmsnorm_to_nvfp4",
        "aoti_torch_cuda_marlin_sm120_res_rmsnorm_to_fp8",
        "aoti_torch_cuda_marlin_sm120_w4a4_linear",
        "aoti_torch_cuda_marlin_sm120_w4a4_gate_up_swiglu_nvfp4",
        "aoti_torch_cuda_marlin_sm120_w4a8_linear",
        "aoti_torch_cuda_marlin_sm120_w4a16_linear",
    ]
    for sym in expected:
        assert sym in hdr, f"missing {sym} in header"
        assert sym in src, f"missing {sym} in source"
    assert "cudaStreamIsCapturing" in src
    assert "locks[tile_linear * 32] = 0" in src
