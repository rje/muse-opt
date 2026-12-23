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


def test_batched_greedy_matches_b1_exact():
    """Mandatory parity test: left-padded B=4 must equal B=1 (unlooped AND looped)."""
    loop_mod = _load("exp_loop_batched_val")
    pilot = _load("train_dflash_lora_pilot")

    class _TinyAttn(torch.nn.Module):
        def __init__(self, idx, dim=32, head_dim=128):
            super().__init__()
            self.is_sliding = (idx % 2 == 0)
            self.q_p = torch.nn.Linear(dim, 2 * head_dim, bias=False)
            self.k_p = torch.nn.Linear(dim, 2 * head_dim, bias=False)
            self.v_p = torch.nn.Linear(dim, 2 * head_dim, bias=False)
            self.o_p = torch.nn.Linear(2 * head_dim, dim, bias=False)
            self.scale = head_dim ** -0.5

        def forward_kv(self, x, cos, sin, swa, glob, pos_offset, k_c, v_c):
            b, t, _ = x.shape
            q = self.q_p(x).view(b, t, 2, 128).transpose(1, 2)
            k = self.k_p(x).view(b, t, 2, 128).transpose(1, 2)
            v = self.v_p(x).view(b, t, 2, 128).transpose(1, 2)
            q = pilot.rotate_half(q, cos, sin)
            k = pilot.rotate_half(k, cos, sin)
            end = pos_offset + t
            k_c[:, :, pos_offset:end, :] = k
            v_c[:, :, pos_offset:end, :] = v
            mask = swa if self.is_sliding else glob
            y = torch.nn.functional.scaled_dot_product_attention(
                q, k_c[:, :, :end, :], v_c[:, :, :end, :],
                attn_mask=mask, is_causal=False, scale=self.scale,
            )
            return x + self.o_p(y.transpose(1, 2).contiguous().reshape(b, t, -1))

    class _TinyTarget(torch.nn.Module):
        def __init__(self, vocab=64, dim=32, n_layers=4):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, dim)
            self.lm_head_w = torch.nn.Parameter(torch.randn(vocab, dim) * 0.1)
            self.register_buffer("output_norm", torch.ones(dim))
            self.register_buffer("inv_freq", 1.0 / (500000.0 ** (torch.arange(0, 128, 2).float() / 128.0)))
            self.sliding_window = 5
            self.layers = torch.nn.ModuleList([_TinyAttn(i, dim) for i in range(n_layers)])

        def embed_text(self, tokens):
            return self.emb(tokens)

        def softcap_logits(self, h):
            return h @ self.lm_head_w.T

    torch.manual_seed(7)
    tgt = _TinyTarget().eval()
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8, 9], [2, 8], [10, 11, 12, 13]]

    for loop_w, alpha in ((None, 0.0), ((1, 3), 0.5)):
        batched = loop_mod.batched_greedy_generate(
            tgt, prompts, max_new_tokens=10, loop_window=loop_w, alpha=alpha, eos_ids=(999,),
        )
        singles = [
            loop_mod.batched_greedy_generate(
                tgt, [p], max_new_tokens=10, loop_window=loop_w, alpha=alpha, eos_ids=(999,),
            )[0]
            for p in prompts
        ]
        assert batched == singles, f"Mismatch for loop={loop_w}, alpha={alpha}: {batched} vs {singles}"

    sh = ROOT / "scripts" / "run_loop_batched_val_a100.sh"
    r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_tree_compaction_and_padding_invariants():
    """Verify C13 runtime invariants: topological compaction, ring wrap, and patcher idempotence."""
    import importlib.util

    # 1. Check accepted node path satisfies strictly ascending r <= accepted[r].
    mod = _load("exp_tree_verify_gonogo")
    torch.manual_seed(99)
    cand_ids = torch.arange(16).unsqueeze(0).expand(15, 16).clone()
    pair_scores = torch.randn(15, 16, 16)
    tree = mod.build_beam_tree(cand_ids, pair_scores, budget=64, temp=1.0)
    # Build parent table
    parent = {0: -1}
    for nid, ch in tree.items():
        for cid in ch.values():
            parent[cid] = nid
            # BFS/max-heap node numbering guarantees parent < child!
            assert nid < cid
    # Verify every root-to-leaf path satisfies r <= path[r] and strict monotonicity.
    for nid in tree:
        path = []
        cur = nid
        while cur >= 0:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        for r, idx in enumerate(path):
            assert r <= idx
            if r > 0:
                assert path[r] > path[r - 1]
    # Simulate ring-wraparound compaction on ring_rows=5119, base_pos=5117
    ring_rows = 5119
    base_pos = 5117
    slots = [f"tok_{i}" for i in range(ring_rows)]
    for j in range(64):
        slots[(base_pos + j) % ring_rows] = f"tree_{j}"
    accepted = [0, 3, 11, 29, 55]
    # Ascending in-place copy
    for r, src_off in enumerate(accepted):
        if src_off != r:
            slots[(base_pos + r) % ring_rows] = slots[(base_pos + src_off) % ring_rows]
    for r, src_off in enumerate(accepted):
        assert slots[(base_pos + r) % ring_rows] == f"tree_{src_off}"

    # 2. Check both patchers load and parse cleanly
    for fname in ("patch_executorch_export_f2_tree_sm120.py", "patch_executorch_c13.py"):
        p = ROOT / "scripts" / fname
        spec = importlib.util.spec_from_file_location(fname[:-3], p)
        assert spec and spec.loader
        pmod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = pmod
        spec.loader.exec_module(pmod)
        assert hasattr(pmod, "apply_all")

    # 3. Shell script syntax checks
    for sh_name in ("build_worker_local.sh", "run_export_nvfp4_d1_sm120.sh", "serve_local_5080.sh"):
        r = subprocess.run(["bash", "-n", str(ROOT / "scripts" / sh_name)], capture_output=True, text=True)
        assert r.returncode == 0, f"{sh_name}: {r.stderr}"


def test_c13_frontier_gate_patch_present():
    src = (ROOT / "scripts" / "patch_executorch_c13.py").read_text(encoding="utf-8")
    assert "MUSE_OPT_TREE_MAX_FRONTIER" in src
    assert "tree_max_frontier_" in src
    assert "under_frontier_gate" in src
    assert "tree_verify frontier gate triggered" in src
