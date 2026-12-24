from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys


def _load_c17():
    p = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "patch_executorch_c17.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_c17", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_c17_patcher_applies_cleanly_and_is_idempotent(tmp_path):
    et_cache = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")
    if not et_cache.is_dir():
        return
    dst = tmp_path / "et"
    rels = [
        "backends/cuda/runtime/cuda_delegate_handle.h",
        "backends/cuda/runtime/cuda_backend.cpp",
        "backends/cuda/runtime/cuda_kv_pool.cpp",
        "backends/cuda/runtime/cuda_kv_cache.h",
        "backends/cuda/runtime/cuda_kv_cache.cpp",
        "backends/cuda/runtime/cuda_weight_cache.cpp",
        "backends/cuda/runtime/shims/memory.cpp",
        "extension/cuda/cuda_allocator.cpp",
        "backends/cuda/batching/cuda_executor.h",
        "backends/cuda/batching/cuda_executor.cpp",
        "examples/models/muse-glimmer/runtime/cuda_dflash_executor.h",
        "examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp",
        "extension/llm/batching/executor.h",
        "extension/llm/batching/runner.h",
        "extension/llm/batching/runner.cpp",
        "extension/llm/serving/serving_runtime.cpp",
    ]
    for rel in rels:
        out = subprocess.check_output(
            ["git", "-c", f"safe.directory={et_cache}", "-C", str(et_cache), "show", f"HEAD:{rel}"],
        )
        dp = dst / rel
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_bytes(out)

    c17 = _load_c17()
    mod = c17.apply_all(dst)
    assert mod
    hdr = (dst / "backends/cuda/batching/cuda_executor.h").read_text(encoding="utf-8")
    cpp = (dst / "backends/cuda/batching/cuda_executor.cpp").read_text(encoding="utf-8")
    assert "[muse-opt C17]" in hdr
    assert "c17_detect_effort_index" in cpp
    assert "forward_l" in cpp
    assert "MUSE_OPT_EFFORT_LOOP_MAP" in cpp
    assert "MUSE_OPT_LOOP_COUNT" in cpp
    # Chat template uses token 1574 (".\n\n"); standalone string uses 26 (".").
    assert "1574" in cpp
    # forward_1 -> forward_l{k}_16 fallback must pad input tensors to width 16.
    assert "exec_width = 16" in cpp
    kvp = (dst / "backends/cuda/runtime/cuda_kv_pool.cpp").read_text(encoding="utf-8")
    assert "found_layers <= layers_.size()" in kvp
    # Idempotency
    assert c17.apply_all(dst) == []
