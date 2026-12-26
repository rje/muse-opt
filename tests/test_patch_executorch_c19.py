"""Unit tests for scripts/patch_executorch_c19.py (idempotency & c18 chaining)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ET_CACHE = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")


def _load_c19():
    p = REPO_ROOT / "scripts" / "patch_executorch_c19.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_c19", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not ET_CACHE.is_dir(), reason="ExecuTorch build cache not present")
def test_c19_patches_apply_and_are_idempotent():
    c19 = _load_c19()

    # 1. cuda_delegate_handle.h
    dh_src = (ET_CACHE / "backends/cuda/runtime/cuda_delegate_handle.h").read_text(encoding="utf-8")
    dh_patched = c19.patch_cuda_delegate_handle_h(dh_src)
    assert "std::unique_ptr<CudaGraphState> alt;" in dh_patched
    assert "alt->release();" in dh_patched
    assert "alt->recapture();" in dh_patched
    assert c19.patch_cuda_delegate_handle_h(dh_patched) == dh_patched

    # 2. cuda_backend.cpp
    be_src = (ET_CACHE / "backends/cuda/runtime/cuda_backend.cpp").read_text(encoding="utf-8")
    be_patched = c19.patch_cuda_backend_cpp(be_src)
    assert "is_static_dflash2_draft_32" in be_patched
    assert "is_verify_32" in be_patched
    assert "cuda::CudaGraphState& gs" in be_patched
    assert c19.patch_cuda_backend_cpp(be_patched) == be_patched

    # 3. cuda_dflash_executor.h
    h_src = (ET_CACHE / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.h").read_text(
        encoding="utf-8"
    )
    h_patched = c19.patch_dflash_header_c19(h_src)
    assert "pad_to_static_context" in h_patched
    assert "cpu_draft_sample_" in h_patched
    assert "draft_graph_32_" in h_patched
    assert "sam_63_hits_" in h_patched
    assert c19.patch_dflash_header_c19(h_patched) == h_patched

    # 4. cuda_dflash_executor.cpp
    cpp_src = (ET_CACHE / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp").read_text(
        encoding="utf-8"
    )
    cpp_patched = c19.patch_dflash_cpp_c19(cpp_src)
    assert "MUSE_OPT_CPU_DRAFT_SAMPLE" in cpp_patched
    assert "MUSE_OPT_DRAFT_GRAPH_32" in cpp_patched
    assert "MUSE_OPT_GRAPH_VERIFIER" in cpp_patched
    assert "MUSE_OPT_SAM_63_MIN_MATCH" in cpp_patched
    assert "sam_63_hit" in cpp_patched
    assert "[muse-opt C19] subtiming" in cpp_patched
    assert "[muse-opt C17]" not in cpp_patched
    assert c19.patch_dflash_cpp_c19(cpp_patched) == cpp_patched


def test_c19_chains_off_c18_not_c17():
    src = (REPO_ROOT / "scripts" / "patch_executorch_c19.py").read_text(encoding="utf-8")
    assert "patch_executorch_c18.py" in src
    assert "patch_executorch_c17" not in src
