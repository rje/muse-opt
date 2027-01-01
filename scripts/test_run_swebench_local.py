#!/usr/bin/env python3
"""Unit tests for scripts/run_swebench_local.py (zero Docker / zero GPU)."""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_swebench_local as rsl  # noqa: E402


REAL_SUBPROCESS_RUN = subprocess.run


def _git(repo: pathlib.Path, *args: str) -> str:
    res = REAL_SUBPROCESS_RUN(
        ["git", *args],
        cwd=str(repo),
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return res.stdout


class _LocalGitEnv:
    """Mimics DockerEnvironment by executing `git ...` directly inside a temp repo."""

    def __init__(self, repo: pathlib.Path) -> None:
        self.container_id = "local-test-cid"
        self.config = SimpleNamespace(executable="docker", cwd=str(repo))
        self.repo = repo

    def fake_subprocess_run(self, cmd: list[str], **kwargs):
        # cmd looks like: ['docker', 'exec', ('-i',)?, '-w', cwd, cid, 'git', ...]
        git_idx = cmd.index("git")
        real_cmd = cmd[git_idx:]
        return REAL_SUBPROCESS_RUN(real_cmd, cwd=str(self.repo), **kwargs)


class TestRunSwebenchLocal(unittest.TestCase):
    def _init_repo(self, tmp: str) -> tuple[pathlib.Path, str, _LocalGitEnv]:
        repo = pathlib.Path(tmp) / "repo"
        repo.mkdir()
        _git(repo, "init")
        _git(repo, "config", "user.email", "test@example.com")
        _git(repo, "config", "user.name", "Test User")
        (repo / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        _git(repo, "add", "app.py")
        _git(repo, "commit", "-m", "initial")
        base_commit = _git(repo, "rev-parse", "HEAD").strip()
        return repo, base_commit, _LocalGitEnv(repo)

    def test_valid_agent_submission_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, base, env = self._init_repo(tmp)
            (repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            real_diff = _git(repo, "diff", base)
            with mock.patch.object(rsl.subprocess, "run", side_effect=env.fake_subprocess_run):
                patch, source = rsl.resolve_submission_patch(real_diff, env, base, True)
            self.assertEqual(source, "agent_submission")
            self.assertEqual(patch, real_diff)

    def test_prose_and_fake_diff_repaired_from_container(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, base, env = self._init_repo(tmp)
            (repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            real_diff = _git(repo, "diff", base)
            fake_patch = (
                "Here is my fix:\n"
                "diff --git a/app.py b/app.py\n"
                "index abcdef..1234567 100644\n"
                "--- a/app.py\n"
                "+++ b/app.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def add(a, b):\n"
                "-    return a * b\n"
                "+    return a + b\n"
            )
            with mock.patch.object(rsl.subprocess, "run", side_effect=env.fake_subprocess_run):
                patch, source = rsl.resolve_submission_patch(fake_patch, env, base, True)
            self.assertEqual(source, "container_git_diff_repaired")
            self.assertEqual(patch, real_diff)

    def test_empty_submission_falls_back_to_container_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, base, env = self._init_repo(tmp)
            (repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            real_diff = _git(repo, "diff", base)
            with mock.patch.object(rsl.subprocess, "run", side_effect=env.fake_subprocess_run):
                patch, source = rsl.resolve_submission_patch("", env, base, True)
            self.assertEqual(source, "container_git_diff_fallback")
            self.assertEqual(patch, real_diff)

    def test_committed_agent_changes_captured_against_base_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, base, env = self._init_repo(tmp)
            (repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            _git(repo, "add", "app.py")
            _git(repo, "commit", "-m", "agent commit")
            expected = _git(repo, "diff", base)
            with mock.patch.object(rsl.subprocess, "run", side_effect=env.fake_subprocess_run):
                patch, source = rsl.resolve_submission_patch("", env, base, True)
            self.assertEqual(source, "container_git_diff_fallback")
            self.assertEqual(patch, expected)
            self.assertIn("+    return a + b", patch)

    def test_no_container_diff_disables_fallback(self) -> None:
        patch, source = rsl.resolve_submission_patch("", None, None, False)
        self.assertEqual(patch, "")
        self.assertEqual(source, "empty")
        patch2, source2 = rsl.resolve_submission_patch("prose", None, None, False)
        self.assertEqual(patch2, "prose")
        self.assertEqual(source2, "agent_submission")

    def test_validate_sweep_settings_rejects_mismatched_sibling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            sib = root / "model_a"
            sib.mkdir()
            (sib / "swebench_summary.json").write_text(
                json.dumps(
                    {
                        "count": 30,
                        "step_limit": 100,
                        "dataset_sha256": "aaa111",
                        "max_tokens_per_turn": 0,
                    }
                ),
                encoding="utf-8",
            )
            args = argparse.Namespace(step_limit=50, max_tokens=4096)
            errs = rsl.validate_sweep_settings(args, root / "model_b", [{}] * 30, "bbb222")
            self.assertTrue(any("step_limit=50" in e for e in errs))
            self.assertTrue(any("dataset_sha256 mismatch" in e for e in errs))
            self.assertTrue(any("max_tokens=4096" in e for e in errs))

    def test_select_instances_canary_returns_ordered_subset(self) -> None:
        all_rows = [{"instance_id": f"other-{i}"} for i in range(5)] + [
            {"instance_id": iid} for iid in reversed(rsl.CANARY_8_INSTANCE_IDS)
        ]
        chosen = rsl.select_instances(all_rows, limit=30, canary=True)
        self.assertEqual([r["instance_id"] for r in chosen], list(rsl.CANARY_8_INSTANCE_IDS))
        chosen_3 = rsl.select_instances(all_rows, limit=3, canary=True)
        self.assertEqual([r["instance_id"] for r in chosen_3], list(rsl.CANARY_8_INSTANCE_IDS[:3]))

    def test_loop_guard_aborts_on_repeated_command_and_timeout(self) -> None:
        class FakeEnv:
            def execute(self, cmd):
                return {"returncode": 1, "output": "err"}

        g = rsl.LoopGuardEnv(FakeEnv(), max_consecutive_repeats=4, instance_timeout_s=0)
        for _ in range(3):
            self.assertEqual(g.execute({"command": "sed -i bad"})["returncode"], 1)
        with self.assertRaises(rsl.LoopDetectedError):
            g.execute({"command": "sed -i bad"})

        g2 = rsl.LoopGuardEnv(FakeEnv(), max_consecutive_repeats=0, instance_timeout_s=1.0, start_time=0.0)
        with self.assertRaises(rsl.InstanceTimeoutError):
            g2.execute({"command": "ls"})


if __name__ == "__main__":
    unittest.main()
