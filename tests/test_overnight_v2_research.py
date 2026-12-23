"""Offline CPU unit tests for Wave 3 (RYS/damped looping) and Wave 4 (sub-4-bit FWHT audit)."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fwht_self_inverse_and_sub4bit_monotonic():
    mod = _load("analyze_sub4bit_offload")
    torch.manual_seed(0)
    x = torch.randn(4, 128)
    y = mod.fwht_last_dim(mod.fwht_last_dim(x, 64), 64)
    assert torch.allclose(x, y, atol=1e-4)

    # Heavy outlier matrix: Hadamard 3-bit should beat raw 3-bit
    w = torch.randn(128, 128)
    w[:, 0] *= 25.0
    r_raw = mod.recon_metrics(w, mod.fake_quant_group_asymmetric(w, bits=3, group_size=64, use_hadamard=False))
    r_had = mod.recon_metrics(w, mod.fake_quant_group_asymmetric(w, bits=3, group_size=64, use_hadamard=True, had_block=64))
    assert r_had["cos"] > r_raw["cos"]

    # 3-bit should strictly beat 2-bit on clean Gaussian
    wg = torch.randn(128, 128)
    m2 = mod.recon_metrics(wg, mod.fake_quant_group_asymmetric(wg, bits=2, group_size=64, use_hadamard=True, had_block=64))
    m3 = mod.recon_metrics(wg, mod.fake_quant_group_asymmetric(wg, bits=3, group_size=64, use_hadamard=True, had_block=64))
    assert m3["cos"] > m2["cos"]
    assert m3["rel_l2"] < m2["rel_l2"]

    p3 = mod.project_pcie_wire_ms(36, bits=3, group_size=64, bw_gb_s=57.74)
    p2 = mod.project_pcie_wire_ms(36, bits=2, group_size=64, bw_gb_s=57.74)
    assert p2["wire_floor_ms"] < p3["wire_floor_ms"] < 50.0


def test_rys_loop_residual_and_syntax():
    mod = _load("exp_rys_looping_sweep")
    torch.manual_seed(0)
    h_in = torch.randn(1, 6, 32)
    h_loop = h_in + 2.0 * torch.randn_like(h_in)
    assert torch.allclose(mod.apply_loop_residual(h_in, h_loop, alpha=0.0), h_in)
    assert torch.allclose(mod.apply_loop_residual(h_in, h_loop, alpha=1.0), h_loop)
    ym = mod.apply_loop_residual(h_in, h_loop, alpha=0.5, norm_match=True)
    assert torch.allclose(
        h_in.pow(2).mean(dim=-1).sqrt(),
        ym.pow(2).mean(dim=-1).sqrt(),
        atol=1e-4,
    )
    sh = ROOT / "scripts" / "run_overnight_v2_a100.sh"
    r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_load_target_mod_dataclass_registration():
    """Regression test: Python 3.12+ @dataclass requires sys.modules registration."""
    for name in ("analyze_sub4bit_offload", "exp_rys_looping_sweep"):
        mod = _load(name)
        tmod = mod._load_target_mod()
        assert hasattr(tmod, "MuseGlimmerTargetINT4")
        assert hasattr(tmod, "DraftCfg")


def test_stage3b_awq_and_helpers():
    mod = _load("exp_stage3b_looping_and_awq3")
    torch.manual_seed(0)
    w = torch.randn(128, 128)
    act = torch.ones(128)
    act[:4] = 40.0
    w_raw = mod.fake_quant_awq_swiglu(w, act, bits=3, group_size=64, beta=0.0)
    w_awq = mod.fake_quant_awq_swiglu(w, act, bits=3, group_size=64, beta=0.5)
    err_raw = float(((w - w_raw) * act[None]).pow(2).mean())
    err_awq = float(((w - w_awq) * act[None]).pow(2).mean())
    assert err_awq < err_raw

    # Check HumanEval harness + sibling sys.modules loader
    ok, err = mod._run_he_test("def add(a, b):\n", "    return a + b\n", "def check(fn):\n    assert fn(2, 3) == 5\n", "add")
    assert ok, err
    assert hasattr(mod._load_sibling("train_dflash_lora_pilot"), "MuseGlimmerTargetINT4")
    assert len(mod.select_he30_slice([{"task_id": f"HumanEval/{i}"} for i in range(164)])) == 30

    sh = ROOT / "scripts" / "run_overnight_v2_stage3b_a100.sh"
    r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_bf16_pass1_showdown_helpers(tmp_path):
    mod = _load("exp_bf16_pass1_showdown")
    assert mod.run_dry_run(tmp_path) == 0
    sh = ROOT / "scripts" / "run_overnight_v2_bf16_pass1_a100.sh"
    r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
