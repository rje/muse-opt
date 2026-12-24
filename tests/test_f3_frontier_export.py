"""CPU unit test verifying patch_executorch_export_f3_frontier_sm120.py anchors & syntax."""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import shutil
import sys
import tempfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ET_CACHE = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")


def _load_f3():
    p = ROOT / "scripts" / "patch_executorch_export_f3_frontier_sm120.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_export_f3_frontier_sm120", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_f3_patcher_applies_cleanly_and_parses():
    if not (ET_CACHE / "backends/cuda/triton/kernels/sdpa_varlen.py").exists():
        pytest.skip("local executorch build cache not present")

    f3 = _load_f3()
    # Patch an isolated temp copy containing only the files touched by f1/f2/f2_tree/f3.
    rels = [
        "backends/cuda/triton/kernels/nvfp4_small_m_gemm.py",
        "backends/cuda/triton/kernels/nvfp4_gated_gemm.py",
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
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        for rel in rels:
            src = ET_CACHE / rel
            if src.exists():
                dst = tmp / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        modified = f3.apply_all(tmp)
        assert len(modified) >= 6
        for p in modified:
            if p.suffix == ".py":
                ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        # Idempotency check
        assert f3.apply_all(tmp) == []
        # Tuple-unwrapping guard for TidalDecode-3L outputs in lower_offgraph_kv.py
        lo_text = (tmp / "backends/cuda/passes/lower_offgraph_kv.py").read_text(encoding="utf-8")
        assert "if isinstance(new_node, tuple):" in lo_text
        assert "user.target is _operator.getitem" in lo_text
