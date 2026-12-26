"""CPU-only unit tests for scripts/patch_executorch_c20.py."""

from __future__ import annotations

import importlib.util
import pathlib

PATCHER_PATH = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "patch_executorch_c20.py"
ET_CPP = pathlib.Path(
    "/mnt/data/muse-opt/build-cache/executorch/examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp"
)


def _load_patcher():
    spec = importlib.util.spec_from_file_location("patch_c20", PATCHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_c20_patcher_applies_and_is_idempotent() -> None:
    if not ET_CPP.exists():
        return
    src = ET_CPP.read_text(encoding="utf-8")
    mod = _load_patcher()
    patched1 = mod.patch_dflash_cpp_c20(src)
    assert "// [muse-opt C20] honor MUSE_OPT_SAM_PREEMPT_LEN on linear SAM fallback" in patched1
    assert "best_len >= std::max(4, sam_preempt_len_) &&" in patched1
    assert "best_len >= 8 &&" not in patched1
    patched2 = mod.patch_dflash_cpp_c20(patched1)
    assert patched2 == patched1
