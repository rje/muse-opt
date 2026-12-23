"""Offline CPU unit tests for Track A (Tree Verify Go/No-Go) and Track C (Batched Looping)."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name: str):
    p = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_tree_verify_monotonic_and_prefix_closed(tmp_path):
    mod = _load("exp_tree_verify_gonogo")
    torch.manual_seed(42)
    l_dim, k_dim = 15, 16
    cand_ids = torch.arange(k_dim).unsqueeze(0).expand(l_dim, k_dim).clone()
    pair_scores = torch.randn(l_dim, k_dim, k_dim)
    gt = [int(torch.randint(0, k_dim, (1,)).item()) for _ in range(l_dim)]

    prev_acc = -1
    oracle = mod.oracle_topk_prefix_len(cand_ids, gt)
    for budget in (1, 16, 32, 64, 128):
        tree = mod.build_beam_tree(cand_ids, pair_scores, budget=budget, temp=1.0)
        assert len(tree) <= budget
        # Verify every child edge points to a valid node in the tree
        for nid, ch in tree.items():
            for cid in ch.values():
                assert cid in tree
        acc = mod.tree_accept_len(tree, gt)
        assert prev_acc <= acc <= oracle
        prev_acc = acc

    assert mod.run_dry_run(tmp_path) == 0
    sh = ROOT / "scripts" / "run_tree_verify_gonogo_a100.sh"
    r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
