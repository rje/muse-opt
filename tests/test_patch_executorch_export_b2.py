"""Unit tests for scripts/patch_executorch_export_b2.py against real ExecuTorch HEAD."""

from __future__ import annotations

import ast
import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "patch_executorch_export_b2.py"
ET_CACHE = Path("/mnt/data/muse-opt/build-cache/executorch")
TARGET_RELS = [
    "examples/models/muse-glimmer/loaders/dflash_loader.py",
    "examples/models/muse-glimmer/source_transformations/cuda.py",
    "examples/models/muse-glimmer/export/export_dflash.py",
]


def _load_patcher():
    spec = importlib.util.spec_from_file_location("patch_executorch_export_b2", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_patch_executorch_export_b2_real_head_and_syntax(tmp_path):
    if not (ET_CACHE / ".git").exists():
        return
    mod = _load_patcher()
    for rel in TARGET_RELS:
        raw = subprocess.check_output(
            ["git", "-c", f"safe.directory={ET_CACHE}", "-C", str(ET_CACHE), "show", f"HEAD:{rel}"],
            text=True,
        )
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(raw, encoding="utf-8")

    mod1 = mod.apply_all(tmp_path)
    assert len(mod1) == 3
    # Second call must be a no-op (idempotent).
    assert mod.apply_all(tmp_path) == []

    # Every patched Python file must parse cleanly.
    for rel in TARGET_RELS:
        text = (tmp_path / rel).read_text(encoding="utf-8")
        ast.parse(text, filename=rel)

    assert "def load_dflash_torchao(" in (tmp_path / TARGET_RELS[0]).read_text()
    assert "def replace_dflash_8da4w_weights_for_cuda(" in (tmp_path / TARGET_RELS[1]).read_text()
    ed = (tmp_path / TARGET_RELS[2]).read_text()
    assert "--draft-torchao" in ed
    assert "replace_dflash_8da4w_weights_for_cuda" in ed
