from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_mod():
    p = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "exp_loop_science_a100.py"
    spec = importlib.util.spec_from_file_location("exp_loop_science_a100", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_loop_science_cpu_parity_and_specs(tmp_path):
    m = _load_mod()
    rc = m.run_dry_run(tmp_path)
    assert rc == 0
    specs = m.build_stage1a_specs()
    assert any(s.n_loops == 0 for s in specs)
    assert any(s.n_loops == 3 and s.mode == "anchor" for s in specs)
    assert any(s.n_loops == 4 and s.mode == "decay" for s in specs)
    assert any(s.shared_kv for s in specs)
    assert any(s.norm_match for s in specs)
    # Check step_alpha schedules
    dec = m.LoopSpec("d", (12, 26), 3, "decay", 0.6)
    assert abs(m.step_alpha(dec, 0) - 0.6) < 1e-6
    assert abs(m.step_alpha(dec, 1) - 0.3) < 1e-6
    assert abs(m.step_alpha(dec, 2) - 0.2) < 1e-6
