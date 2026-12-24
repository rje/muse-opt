from __future__ import annotations

import importlib.util
import pathlib
import shutil
import sys


def _load_patcher():
    p = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "patch_executorch_export_f4_loop_sm120.py"
    spec = importlib.util.spec_from_file_location("patch_executorch_export_f4_loop_sm120", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_f4_loop_export_patcher_full_chain_and_idempotent(tmp_path):
    et_src = pathlib.Path("/mnt/data/muse-opt/build-cache/executorch")
    if not et_src.is_dir():
        return
    rels = [
        "examples/models/muse-glimmer/loaders/checkpoint_loader.py",
        "backends/cuda/triton/kernels/nvfp4_gated_gemm.py",
        "backends/cuda/triton/kernels/nvfp4_small_m_gemm.py",
        "backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py",
        "examples/models/muse-glimmer/source_transformations/nvfp4.py",
        "examples/models/muse-glimmer/model/model.py",
        "extension/llm/cache/update_and_attend.py",
        "backends/cuda/triton/kernels/sdpa_varlen.py",
        "backends/cuda/passes/lower_offgraph_kv.py",
        "examples/models/muse-glimmer/source_transformations/cuda.py",
        "examples/models/muse-glimmer/export/export_solo.py",
        "examples/models/muse-glimmer/export/export_dflash.py",
    ]
    dst = tmp_path / "et"
    for rel in rels:
        dp = dst / rel
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(et_src / rel, dp)

    p4 = _load_patcher()
    modified = p4.apply_all(dst)
    assert len(modified) >= 10
    for rel in rels:
        txt = (dst / rel).read_text(encoding="utf-8")
        compile(txt, rel, "exec")
    for rel in (
        "examples/models/muse-glimmer/model/model.py",
        "examples/models/muse-glimmer/source_transformations/cuda.py",
        "examples/models/muse-glimmer/export/export_solo.py",
    ):
        assert "[muse-opt F4]" in (dst / rel).read_text(encoding="utf-8")

    # Guard against 5-layer draft_model indexing target loop window [16, 28)
    cuda_txt = (dst / "examples/models/muse-glimmer/source_transformations/cuda.py").read_text(encoding="utf-8")
    assert cuda_txt.count("if len(model.layers) >= _we:") == 2

    # Must be strictly idempotent on second run.
    assert p4.apply_all(dst) == []
