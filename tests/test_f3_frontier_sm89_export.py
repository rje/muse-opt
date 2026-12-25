"""CPU-only unit tests for scripts/patch_executorch_export_f3_frontier_sm89.py."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ET_CACHE = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")

PATCHED_FILES = [
    "examples/models/muse-glimmer/loaders/dflash_loader.py",
    "examples/models/muse-glimmer/source_transformations/cuda.py",
    "examples/models/muse-glimmer/source_transformations/torchao_8da4w.py",
    "examples/models/muse-glimmer/model/model.py",
    "examples/models/muse-glimmer/export/export_solo.py",
    "examples/models/muse-glimmer/export/export_dflash.py",
    "backends/cuda/triton/kernels/int8_act_quant.py",
    "backends/cuda/q4_zpf16_a8_linear.py",
    "extension/llm/cache/update_and_attend.py",
    "backends/cuda/triton/kernels/sdpa_varlen.py",
    "backends/cuda/passes/lower_offgraph_kv.py",
]


def _load_patcher():
    p = REPO_ROOT / "scripts" / "patch_executorch_export_f3_frontier_sm89.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_export_f3_frontier_sm89", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _copy_clean_et(dst_root: pathlib.Path) -> None:
    for rel in PATCHED_FILES:
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw = subprocess.check_output(
            ["git", "-c", "safe.directory=*", "-C", str(ET_CACHE), "show", f"HEAD:{rel}"]
        )
        dst.write_bytes(raw)


@pytest.mark.skipif(not (ET_CACHE / ".git").exists(), reason="ExecuTorch build cache not available")
def test_f3_frontier_sm89_apply_compile_and_idempotent(tmp_path: pathlib.Path):
    _copy_clean_et(tmp_path)
    mod = _load_patcher()

    first = mod.apply_all(tmp_path)
    assert len(first) >= 10

    snapshot = {rel: (tmp_path / rel).read_text(encoding="utf-8") for rel in PATCHED_FILES}

    # Key markers from F2-SM89, TREE, and F3 must all be present.
    assert "F2-SM89" in snapshot["backends/cuda/triton/kernels/int8_act_quant.py"]
    assert "F2-SM89" in snapshot["backends/cuda/q4_zpf16_a8_linear.py"]
    assert "update_and_attend_tree_tidal" in snapshot["extension/llm/cache/update_and_attend.py"]
    assert "[muse-opt TREE]" in snapshot["backends/cuda/triton/kernels/sdpa_varlen.py"]
    assert "_xattn_score_kernel" in snapshot["backends/cuda/triton/kernels/sdpa_varlen.py"]
    assert "q4_gs32_zpf16_kv_store" in snapshot["backends/cuda/passes/lower_offgraph_kv.py"]
    assert "update_and_attend_tree_tidal" in snapshot["examples/models/muse-glimmer/source_transformations/cuda.py"]
    assert "tidal_step_forward" in snapshot["examples/models/muse-glimmer/export/export_solo.py"]
    assert "verify_max = max(block, 32)" in snapshot["examples/models/muse-glimmer/export/export_dflash.py"]

    # Every patched file must parse and compile cleanly.
    for rel, src in snapshot.items():
        compile(src, rel, "exec")

    # Second application must be a strict no-op (100% idempotent).
    second = mod.apply_all(tmp_path)
    assert second == []
    for rel in PATCHED_FILES:
        assert (tmp_path / rel).read_text(encoding="utf-8") == snapshot[rel]
