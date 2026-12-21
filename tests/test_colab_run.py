"""Unit tests for scripts/colab_run.py (shared bootstrap.sh runner, waterfall safety, zero secrets)."""

from __future__ import annotations

import base64
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "colab_run.py"


def _load_colab_run():
    spec = importlib.util.spec_from_file_location("colab_run", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_parse_usage_balance():
    mod = _load_colab_run()
    assert mod.parse_usage_balance("Current balance: 2591.18 compute units\nUsage rate: 0.00/hr") == 2591.18
    assert mod.parse_usage_balance("Current balance: 42 compute units") == 42.0
    assert mod.parse_usage_balance("no balance line here") is None


def test_parse_gpu_list():
    mod = _load_colab_run()
    assert mod.parse_gpu_list(None, None) == ["H100", "G4", "A100", "L4"]
    assert mod.parse_gpu_list("l4", None) == ["L4"]
    assert mod.parse_gpu_list(None, "h100, g4, a100, l4, g4") == ["H100", "G4", "A100", "L4"]
    with pytest.raises(ValueError, match="not both"):
        mod.parse_gpu_list("A100", "H100,L4")
    with pytest.raises(ValueError, match="Unsupported"):
        mod.parse_gpu_list("V100", None)


def test_is_allocation_failure():
    mod = _load_colab_run()
    assert mod.is_allocation_failure("Backend returned HTTP 503 while allocating A100.", False) is True
    assert mod.is_allocation_failure("TooManyAssignmentsError: limit reached", False) is True
    # NEVER treat post-READY errors as allocation failures
    assert mod.is_allocation_failure("Backend returned HTTP 503", True) is False
    assert mod.is_allocation_failure("Traceback: ValueError: bad shape", False) is False


def test_waterfall_advances_on_503_and_stops_on_success():
    mod = _load_colab_run()
    calls, stopped, active = [], [], [None]

    def fake_runner(cmd):
        gpu = cmd[cmd.index("--gpu") + 1]
        calls.append(gpu)
        if gpu in ("H100", "G4"):
            return 1, False, f"[colab] Backend returned HTTP 503 while allocating {gpu}."
        return 0, True, "[colab] Session READY\nok\n"

    rc = mod.run_waterfall(
        job_name="demo-job",
        gpus=["H100", "G4", "A100", "L4"],
        auth=None,
        high_mem=False,
        env_flags=[],
        script_path="/tmp/fake.py",
        vast_fallback=True,
        project_path="/tmp/p.toml",
        active_session=active,
        runner=fake_runner,
        stopper=lambda s, a: stopped.append(s),
        vast_launcher=lambda j, p: (_ for _ in ()).throw(AssertionError("should not fall back")),
    )
    assert rc == 0
    assert calls == ["H100", "G4", "A100"]
    assert len(stopped) == 3
    assert active[0] is None


def test_waterfall_aborts_after_session_ready_failure():
    mod = _load_colab_run()
    calls, stopped, active = [], [], [None]

    def fake_runner(cmd):
        gpu = cmd[cmd.index("--gpu") + 1]
        calls.append(gpu)
        return 2, True, "[colab] Session READY\nHTTP 503 inside script\n"

    rc = mod.run_waterfall(
        job_name="demo-job",
        gpus=["H100", "L4"],
        auth=None,
        high_mem=False,
        env_flags=[],
        script_path="/tmp/fake.py",
        vast_fallback=True,
        project_path="/tmp/p.toml",
        active_session=active,
        runner=fake_runner,
        stopper=lambda s, a: stopped.append(s),
        vast_launcher=lambda j, p: (_ for _ in ()).throw(AssertionError("should not fall back")),
    )
    assert rc == 2
    assert calls == ["H100"]
    assert len(stopped) == 1


def test_waterfall_triggers_vast_fallback_when_all_503():
    mod = _load_colab_run()
    calls, vast_called = [], []

    def fake_runner(cmd):
        gpu = cmd[cmd.index("--gpu") + 1]
        calls.append(gpu)
        return 1, False, "HTTP 503 Service Unavailable"

    rc = mod.run_waterfall(
        job_name="demo-job",
        gpus=["H100", "G4"],
        auth=None,
        high_mem=False,
        env_flags=[],
        script_path="/tmp/fake.py",
        vast_fallback=True,
        project_path="/tmp/p.toml",
        active_session=[None],
        runner=fake_runner,
        stopper=lambda s, a: None,
        vast_launcher=lambda j, p: (vast_called.append((j, p)), 0)[1],
    )
    assert rc == 0
    assert calls == ["H100", "G4"]
    assert vast_called == [("demo-job", "/tmp/p.toml")]


def test_build_remote_python_uses_shared_bootstrap_and_has_no_secrets():
    mod = _load_colab_run()
    from cloudrun import config

    proj = config.Project(
        bucket="test-bucket",
        b2_env="/nonexistent/b2.env",
        vast_env="/nonexistent/vast.env",
        repo="rje/muse-opt",
        state_dir="/tmp/state",
        root="muse-opt",
    )
    job = config.Job(
        name="demo-job",
        command="python -m jepatrain.train --auto-resume --steps 10",
        progress_regex=r'"step": (\d+)',
        machine=config.Machine(gpus=["RTX 5090"], max_price_per_gpu=0.5),
        budget=config.Budget(max_spend=1.0, max_hours=0.5),
        setup=["echo setup"],
        data=[config.Data(remote="data/c10_move_train_128", local="c10_move_train_128")],
        env={"FOO": "bar"},
    )
    src = mod._build_remote_python(proj, job, "deadbeef" * 5, sync_every=60, max_hours=0.5, episode=2)
    compile(src, "<remote_colab_launcher>", "exec")
    assert "bootstrap.sh" in src
    assert "codeload.github.com" in src
    assert "MAX_WALL_S = 1800.0" in src
    assert "os.killpg" in src
    assert "CLOUDRUN_EPISODE" in src and "'2'" in src
    assert base64.b64encode(job.command.encode()).decode() in src
    assert base64.b64encode(b"muse-opt/data/c10_move_train_128 c10_move_train_128").decode() in src
    for bad in ("CLOUDRUN_B2_KEY_ID", "CLOUDRUN_B2_APPLICATION_KEY", "AWS_SECRET"):
        assert bad not in src


def test_colab_run_dry_run_waterfall_leaves_no_temp_file(tmp_path, monkeypatch, capsys):
    mod = _load_colab_run()
    from cloudrun import config

    proj = config.Project(
        bucket="test-bucket",
        b2_env="/nonexistent/b2.env",
        vast_env="/nonexistent/vast.env",
        repo="rje/muse-opt",
        state_dir=str(tmp_path),
        root="muse-opt",
    )
    job = config.load_job(ROOT / "cloud" / "jobs" / "bench-3090-baseline.toml")
    monkeypatch.setattr(mod.config, "load_project", lambda _: proj)
    monkeypatch.setattr(mod.config, "load_job", lambda _: job)
    monkeypatch.setattr(mod, "_git_commit_and_origin_check", lambda _: "a" * 40)
    monkeypatch.setattr(mod, "_validate_b2_data", lambda p, j: None)
    monkeypatch.setattr(mod.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(
        sys,
        "argv",
        ["colab_run.py", "bench-3090-baseline", "--gpus", "H100,G4,A100,L4", "--vast-fallback", "--dry-run"],
    )

    mod.main()
    out = capsys.readouterr().out
    assert "--gpu H100" in out and "--gpu L4" in out and "[fallback]" in out
    assert list(tmp_path.glob("*_colab.py")) == []


def test_parse_accelerator_list_and_tpu_waterfall():
    mod = _load_colab_run()
    assert mod.parse_accelerator_list(tpu="v5e1") == [("tpu", "V5E1")]
    assert mod.parse_accelerator_list(tpu="v6e1, v5e1, v6e1") == [("tpu", "V6E1"), ("tpu", "V5E1")]
    assert mod.parse_accelerator_list(accelerators="v6e1, v5e1, l4") == [
        ("tpu", "V6E1"), ("tpu", "V5E1"), ("gpu", "L4"),
    ]
    assert mod.parse_accelerator_list() == [
        ("gpu", "H100"), ("gpu", "G4"), ("gpu", "A100"), ("gpu", "L4"),
    ]
    with pytest.raises(ValueError, match="at most one"):
        mod.parse_accelerator_list(gpu="L4", tpu="V5E1")
    with pytest.raises(ValueError, match="Unsupported TPU"):
        mod.parse_accelerator_list(tpu="V4")
    with pytest.raises(ValueError, match="Unsupported accelerator"):
        mod.parse_accelerator_list(accelerators="V5E1,V100")

    assert mod.is_allocation_failure("Allocation request for V6E1 timed out.", False) is True
    assert mod.is_allocation_failure("Allocation request for V6E1 timed out.", True) is False

    seen_cmds, stopped = [], []

    def fake_runner(cmd):
        seen_cmds.append(cmd)
        if "--tpu" in cmd and cmd[cmd.index("--tpu") + 1] == "V6E1":
            return 1, False, "[colab] Allocation request for V6E1 timed out."
        return 0, True, "[colab] Session READY\nok\n"

    rc = mod.run_waterfall(
        job_name="tpu-demo",
        gpus=[("tpu", "V6E1"), ("tpu", "V5E1"), ("gpu", "L4")],
        auth=None,
        high_mem=True,
        env_flags=[],
        script_path="/tmp/fake.py",
        vast_fallback=False,
        project_path="/tmp/p.toml",
        active_session=[None],
        runner=fake_runner,
        stopper=lambda s, a: stopped.append(s),
    )
    assert rc == 0
    assert len(seen_cmds) == 2
    # TPU attempts pass --tpu and omit --high-mem
    assert "--tpu" in seen_cmds[0] and "--gpu" not in seen_cmds[0] and "--high-mem" not in seen_cmds[0]
    assert "--tpu" in seen_cmds[1] and seen_cmds[1][seen_cmds[1].index("--tpu") + 1] == "V5E1"
    assert "--high-mem" not in seen_cmds[1]
    assert len(stopped) == 2
