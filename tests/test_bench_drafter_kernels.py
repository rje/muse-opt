"""CPU-only unit tests for scripts/bench_drafter_kernels.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bench_drafter_kernels.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("bench_drafter_kernels", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_shapes_and_cpu_inputs():
    mod = _load_mod()
    assert mod.NUM_LAYERS == 5
    assert mod.M_BATCH == 16
    names = [n for n, _, _ in mod.DRAFTER_SHAPES]
    assert names == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    codes, a_scale, gsum, qdata, scale, offset = mod.make_q4_zpf16_inputs(16, 1024, 6656, device="cpu")
    assert codes.dtype == torch.int8
    assert a_scale.dtype == torch.float16
    assert a_scale.shape == (16,)
    assert gsum.dtype == torch.int32
    assert qdata.dtype == torch.uint8
    assert scale.dtype == torch.float16
    assert offset.dtype == torch.float16


def test_lightweight_ns_registers_utils(tmp_path):
    mod = _load_mod()
    for sub in [
        "backends/cuda/autotune",
        "backends/cuda/utils",
        "backends/cuda/triton/kernels",
    ]:
        (tmp_path / sub).mkdir(parents=True)

    # Temporarily clear any existing stub modules matching executorch.backends.cuda.utils
    saved = {}
    keys = [
        "executorch",
        "executorch.backends",
        "executorch.backends.cuda",
        "executorch.backends.cuda.autotune",
        "executorch.backends.cuda.utils",
        "executorch.backends.cuda.triton",
        "executorch.backends.cuda.triton.kernels",
    ]
    for k in keys:
        if k in sys.modules:
            saved[k] = sys.modules.pop(k)
    try:
        mod._install_lightweight_executorch_ns(str(tmp_path))
        assert "executorch.backends.cuda.utils" in sys.modules
        assert "executorch.backends.cuda.triton.kernels" in sys.modules
    finally:
        for k in keys:
            sys.modules.pop(k, None)
        sys.modules.update(saved)


def test_sanity_warning_flag():
    mod = _load_mod()
    good = mod._annotate_sanity({"five_layer_ms_per_step": 2.4}, "good")
    assert "sanity_warning" not in good
    bad = mod._annotate_sanity({"five_layer_ms_per_step": 9500.0}, "bad")
    assert "sanity_warning" in bad
