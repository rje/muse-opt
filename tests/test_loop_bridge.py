from __future__ import annotations

import torch

from muse_opt.loop_bridge import (
    LoopBridge,
    LoopBridgeConfig,
    build_exclusion_keys,
    is_contaminated,
    load_loop_bridge,
    save_loop_bridge,
)


def test_loop_bridge_zero_init_matches_zeroshot_anchor():
    cfg = LoopBridgeConfig(
        d_model=64, rank=16, l_max=3, window_start=2, window_end=5,
        init_alphas=(0.45, 0.30, 0.20), init_beta=0.25,
    )
    bridge = LoopBridge(cfg)
    h_0 = torch.randn(2, 5, 64)
    h = torch.randn(2, 5, 64)
    h_loop = torch.randn(2, 5, 64)

    h_in = bridge.prepare_input(0, h, h_0)
    expected_in = 0.75 * h + 0.25 * h_0
    assert torch.allclose(h_in, expected_in, atol=1e-6)

    h_next = bridge.apply_update(1, h, h_0, h_loop)
    expected_next = h + 0.30 * (h_loop - h)
    assert torch.allclose(h_next, expected_next, atol=1e-6)


def test_loop_bridge_roundtrip_and_grad(tmp_path):
    cfg = LoopBridgeConfig(d_model=32, rank=8, l_max=2, window_start=1, window_end=3, init_alphas=(0.4, 0.25), init_beta=0.1)
    bridge = LoopBridge(cfg)
    h_0 = torch.randn(1, 4, 32)
    h = torch.randn(1, 4, 32)
    h_in = bridge.prepare_input(0, h, h_0)
    h_next = bridge.apply_update(0, h, h_0, h_in * 1.1)
    loss = h_next.pow(2).mean()
    loss.backward()
    assert bridge.iters[0].alpha_vec.grad is not None
    assert bridge.iters[0].w_up.weight.grad is not None

    ckpt = tmp_path / "loop_bridge.pt"
    save_loop_bridge(bridge, ckpt, extra_meta={"step": 42})
    loaded, meta = load_loop_bridge(ckpt, map_location="cpu", dtype=torch.float32)
    assert meta["step"] == 42
    assert loaded.cfg == cfg
    for k, v in bridge.state_dict().items():
        assert torch.allclose(v, loaded.state_dict()[k], atol=1e-2)


def test_dedup_contamination_filter(tmp_path):
    eval_file = tmp_path / "eval.jsonl"
    prob = "Find the sum of all positive integers n such that n^2 + 19n + 92 is a perfect square. Show every step carefully."
    import json
    eval_file.write_text(json.dumps({"problem": prob}) + "\n")
    keys = build_exclusion_keys([eval_file])
    assert is_contaminated(prob.upper(), keys)
    assert not is_contaminated("A completely different geometry problem about cyclic quadrilaterals and altitudes.", keys)


def test_difficulty_anchored_loss():
    import importlib.util, pathlib, sys
    p = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "train_loop_bridge.py"
    spec = importlib.util.spec_from_file_location("train_loop_bridge", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    torch.manual_seed(0)
    logits_0 = torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # row 0 easy (p0>0.98), row 1 hard (p0=0.33)
    logits_l = logits_0.clone().requires_grad_(True)
    labels = torch.tensor([0, 2])
    loss, ce_v, kl_v = mod.compute_difficulty_anchored_loss(logits_l, logits_0, labels, hard_weight=2.0, kl_weight=0.05)
    assert loss.item() > 0 and ce_v > 0 and kl_v >= 0 and kl_v < 1e-5
    loss.backward()
    assert logits_l.grad is not None and logits_l.grad[1, 2].abs() > logits_l.grad[0, 0].abs()

    # Verify chunked exact-gradient backward matches unchunked backward to atol=1e-5
    proj = torch.nn.Linear(8, 5, bias=False)
    h_base = torch.randn(1, 9, 8)
    h_0 = torch.randn(1, 9, 8)
    tok = torch.randint(0, 5, (1, 9))
    mask = torch.tensor([[False, False, True, True, True, True, True, True, True]])

    h1 = h_base.clone().requires_grad_(True)
    idx = mask[:, 1:].reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    l1, ce1, kl1 = mod.compute_difficulty_anchored_loss(
        proj(h1[:, :-1, :].reshape(-1, 8)[idx]),
        proj(h_0[:, :-1, :].reshape(-1, 8)[idx]).detach(),
        tok[:, 1:].reshape(-1)[idx],
        hard_weight=2.0, kl_weight=0.05,
    )
    (l1 * 0.25).backward()

    h2 = h_base.clone().requires_grad_(True)
    l2, ce2, kl2 = mod._chunked_anchored_backward(
        proj, h2, h_0, tok, mask,
        scale=0.25, chunk_size=2, hard_weight=2.0, kl_weight=0.05,
    )
    assert abs(l2 - l1.item() * 0.25) < 1e-5
    assert abs(ce2 - ce1 * 0.25) < 1e-5
    assert abs(kl2 - kl1 * 0.25) < 1e-5
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5)
