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
    cu = (tmp_path / TARGET_RELS[1]).read_text()
    assert "def replace_dflash_8da4w_weights_for_cuda(" in cu
    assert "def _int4_8da4w_to_cuda_coalesced_w4a16(" in cu
    assert "MUSE_OPT_DRAFT_QUANT" in cu
    ed = (tmp_path / TARGET_RELS[2]).read_text()
    assert "--draft-torchao" in ed
    assert "replace_dflash_8da4w_weights_for_cuda" in ed


def test_w4a16_scale_code_1_bit_exact():
    """Verify the scale_code=1, zero_code=1 CudaCoalescedInt4Tensor formula is bit-exact
    for both negative and positive fractional offsets."""
    import torch

    n, k, gs = 4, 512, 256
    torch.manual_seed(0)
    codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    scale = (torch.rand(n, k // gs) * 0.03 + 0.001).to(torch.float16)
    offset = (torch.randn(n, k // gs) * 4.0 - 7.5).to(torch.float16)
    offset[0, 0] = torch.tensor(0.5, dtype=torch.float16)  # positive edge case

    # Reference Int4WeightInt8ActTensor._rows: ((q + offset) * scale).bfloat16()
    q_even = codes & 0x0F
    q_odd = (codes >> 4) & 0x0F
    q = torch.stack([q_even, q_odd], dim=-1).reshape(n, k).float()
    ref = ((q.view(n, k // gs, gs) + offset.float().unsqueeze(-1)) * scale.float().unsqueeze(-1)).reshape(n, k).bfloat16()

    # CudaCoalescedInt4Tensor.dequantize formula with scale_code=1, zero_code=1, gs=32, groups_per_super=8
    scale_step = scale.to(torch.float16)
    zero_step = (-offset).to(torch.float16)
    scale_codes = torch.ones((n, k // 32), dtype=torch.uint8)
    zero_codes = torch.ones((n, k // 32), dtype=torch.uint8)
    s = (scale_codes.float() * scale_step.float().repeat_interleave(8, dim=1)).repeat_interleave(32, dim=1)
    z = (zero_codes.float() * zero_step.float().repeat_interleave(8, dim=1)).repeat_interleave(32, dim=1)
    cand = ((q - z) * s).bfloat16()
    assert torch.equal(ref, cand)
