"""CPU unit tests verifying Phase 2C workers/c16 patcher & DMA hooks."""

from __future__ import annotations

import importlib.util
import pathlib
import shutil
import sys
import tempfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ET_CACHE = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")


def _load_c16():
    p = ROOT / "scripts" / "patch_executorch_c16.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_c16", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_c16_patcher_applies_cleanly_and_is_idempotent():
    if not (ET_CACHE / "backends/cuda/runtime/cuda_kv_pool.cpp").exists():
        pytest.skip("local executorch build cache not present")

    import subprocess

    c16 = _load_c16()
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
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        for rel in rels:
            # Read pristine git HEAD version from ET_CACHE so previous builds don't affect test.
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(
                ["git", "-c", f"safe.directory={ET_CACHE}", "-C", str(ET_CACHE), "show", f"HEAD:{rel}"],
                check=True,
                capture_output=True,
            )
            dst.write_bytes(res.stdout)

        modified = c16.apply_all(tmp)
        assert len(modified) >= 4

        pool_txt = (tmp / "backends/cuda/runtime/cuda_kv_pool.cpp").read_text()
        assert "[muse-opt C16] offgraph_kv anchor-tiered host alloc" in pool_txt
        assert "c16_order" in pool_txt
        assert pool_txt.count("cudaMemcpyDefault") >= 2

        cache_txt = (tmp / "backends/cuda/runtime/cuda_kv_cache.cpp").read_text()
        assert "[muse-opt C16] UVA-safe compact_tree_slots" in cache_txt

        df_txt = (tmp / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp").read_text()
        assert "MUSE_OPT_SAM_IN_TREE" in df_txt
        assert "muse_opt_dma_prefetch_first" in df_txt
        assert "muse_opt_dma_begin_tree_verify" in df_txt
        assert "sam_tree_chain" in df_txt
        assert "expanded[static_cast<std::size_t>(nid)]" in df_txt

        # Idempotency check
        assert c16.apply_all(tmp) == []


def test_dma_stage_c16_hooks_present():
    src = (ROOT / "scripts" / "muse_dma_stage.cpp").read_text()
    for sym in (
        "MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH",
        "muse_opt_dma_prefetch_first",
        "muse_opt_dma_begin_tree_verify",
        "muse_opt_dma_end_tree_verify",
        "capture_preloaded_key",
        "draft_tree_captured",
    ):
        assert sym in src, f"missing {sym} in muse_dma_stage.cpp"
