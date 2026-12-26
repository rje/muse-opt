"""Unit tests for scripts/patch_executorch_c18.py (idempotency & c16 chaining)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ET_CACHE = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")


def _load_c18():
    p = REPO_ROOT / "scripts" / "patch_executorch_c18.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_c18", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not ET_CACHE.is_dir(), reason="ExecuTorch build cache not present")
def test_c18_patches_apply_and_are_idempotent():
    c18 = _load_c18()

    # 1. text_output.h
    to_src = (ET_CACHE / "extension/llm/serving/detail/text_output.h").read_text(encoding="utf-8")
    assert "MUSE_OPT_COALESCE_TEXT" not in to_src
    to_patched = c18.patch_text_output_h(to_src)
    assert "MUSE_OPT_COALESCE_TEXT" in to_patched
    assert "FlushGuard" in to_patched
    assert "batch_.append(pending_, 0, safe);" in to_patched
    assert c18.patch_text_output_h(to_patched) == to_patched

    # 2. cuda_dflash_executor.h (cached tree already has c16 applied; verify c18 applies cleanly)
    h_src = (ET_CACHE / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.h").read_text(
        encoding="utf-8"
    )
    h_patched = c18.patch_dflash_header_c18(h_src)
    assert "sam_preempt_len_ = 8;" in h_patched
    assert "step_timing_ = false;" in h_patched
    assert "timing_tree_draft_us_" in h_patched
    assert c18.patch_dflash_header_c18(h_patched) == h_patched

    # 3. cuda_dflash_executor.cpp
    cpp_src = (ET_CACHE / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp").read_text(
        encoding="utf-8"
    )
    cpp_patched = c18.patch_dflash_cpp_c18(cpp_src)
    assert "MUSE_OPT_SAM_PREEMPT_LEN" in cpp_patched
    assert "MUSE_OPT_STEP_TIMING" in cpp_patched
    assert "++sam_preempts_;" in cpp_patched
    assert "[muse-opt C18] timing summary" in cpp_patched
    assert "[muse-opt C17]" not in cpp_patched
    assert c18.patch_dflash_cpp_c18(cpp_patched) == cpp_patched


def test_c18_chains_off_c16_not_c17():
    src = (REPO_ROOT / "scripts" / "patch_executorch_c18.py").read_text(encoding="utf-8")
    assert "patch_executorch_c16.py" in src
    assert "patch_executorch_c17" not in src
