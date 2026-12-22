"""Offline CPU unit tests for Phase 6B DFlash-2 LoRA pilot trainer."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest
import torch
import torch.nn as nn

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "train_dflash_lora_pilot.py"


def _load():
    spec = importlib.util.spec_from_file_location("train_dflash_lora_pilot", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["train_dflash_lora_pilot"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_lora_linear_merge_exact():
    mod = _load()
    base = nn.Linear(32, 16, bias=False)
    lora = mod.LoRALinear(base, r=4, alpha=8.0)
    with torch.no_grad():
        lora.lora_b.normal_(0.0, 0.05)
    x = torch.randn(2, 5, 32)
    y_lora = lora(x)
    y_merged = nn.functional.linear(x, lora.merged_weight())
    assert torch.allclose(y_lora, y_merged, atol=1e-5, rtol=1e-4)


def test_normalize_repo_and_leakage_guard():
    mod = _load()
    assert mod.normalize_repo("swesmith/astropy__astropy.deadbeef") == "astropy/astropy"
    assert mod.normalize_repo("astropy/astropy") == "astropy/astropy"
    with pytest.raises(ValueError, match="leakage"):
        mod.check_no_leakage(["swesmith/astropy__astropy.deadbeef", "foo/bar"], {"astropy/astropy"})
    assert mod.check_no_leakage(["foo/bar"], {"astropy/astropy"}) == []


def test_packed_fq4_unpack_matches_qdq():
    mod = _load()
    torch.manual_seed(0)
    n, k = 16, 512
    gs = 256
    x = torch.randn(n, k)
    rows = x.float().unflatten(-1, (k // gs, gs))
    low = rows.amin(dim=-1, keepdim=True)
    high = rows.amax(dim=-1, keepdim=True)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale_f16 = (span * (1.0 / 15.0)).clamp_min(2**-24).to(torch.float16)
    offset_f16 = (low / scale_f16.float()).to(torch.float16)
    codes = torch.round(rows / scale_f16.float() - offset_f16.float()).clamp(0, 15).to(torch.uint8).reshape(n, k)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()

    layer = mod.PackedFQ4Linear(packed, scale_f16.squeeze(-1), offset_f16.squeeze(-1), group_size=gs)
    w_qdq = mod.fractional_q4_qdq(x, group_size=gs).to(torch.bfloat16)
    assert torch.equal(layer.dequant(), w_qdq)


def test_forward_multiblock_matches_single_block():
    mod = _load()
    torch.manual_seed(7)
    cfg = mod.DraftCfg(
        dim=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16, ffn_dim=128,
        vocab_size=256, block_size=16, n_target_layers=5, sliding_window=32,
        conv_kernel_size=2, conv_group_size=16, selector_rank=16, selector_top_k=8,
        mask_token_id=255,
    )
    model = mod.TrainableDFlash2(cfg).eval()
    target_hidden = torch.randn(1, 64, cfg.n_target_layers * cfg.dim)
    blk_starts = torch.tensor([8, 24, 48], dtype=torch.long)
    noise_emb = torch.randn(3, cfg.block_size, cfg.dim)
    ctx_pos = torch.arange(64, dtype=torch.long)

    with torch.no_grad():
        h_multi = model.forward_multiblock(noise_emb, target_hidden, ctx_pos, blk_starts)
        for m, st in enumerate(blk_starts.tolist()):
            blk_pos = torch.arange(st, st + cfg.block_size, dtype=torch.long)
            # Only context positions < st are visible in single-block equivalent
            h_single = model(
                noise_emb[m : m + 1],
                target_hidden[:, :st, :],
                torch.arange(st, dtype=torch.long),
                blk_pos,
            )
            assert torch.allclose(h_multi[m : m + 1], h_single, atol=1e-5, rtol=1e-4)


def test_distill_loss_and_selector_greedy_backprop():
    mod = _load()
    torch.manual_seed(3)
    cfg = mod.DraftCfg(
        dim=32, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=8, ffn_dim=64,
        vocab_size=128, block_size=16, n_target_layers=5, sliding_window=32,
        conv_kernel_size=2, conv_group_size=16, selector_rank=16, selector_top_k=8,
        mask_token_id=127,
    )
    model = mod.TrainableDFlash2(cfg)
    mod.apply_lora(model, r=4, alpha=8.0)
    lm_head_w = torch.randn(cfg.vocab_size, cfg.dim) * 0.02
    noise_emb = torch.randn(2, cfg.block_size, cfg.dim)
    target_hidden = torch.randn(1, 48, cfg.n_target_layers * cfg.dim)
    ctx_pos = torch.arange(48)
    blk_starts = torch.tensor([16, 32])
    h_prop = model.forward_multiblock(noise_emb, target_hidden, ctx_pos, blk_starts)[:, 1:]
    t_logits = torch.randn(2, cfg.block_size - 1, cfg.vocab_size)
    prev_toks = torch.randint(0, 120, (2, cfg.block_size - 1))

    loss, met = mod.compute_dflash2_distill_loss(model, lm_head_w, h_prop, t_logits, prev_toks, top_k_kl=16)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad)
    assert 0.0 <= met["unary_top1_acc"] <= 1.0
    assert 0.0 <= met["selector_prefix_acc"] <= 15.0


def test_dry_run_and_adapter_snapshot(tmp_path: pathlib.Path):
    mod = _load()
    res = mod.run_dry_run(tmp_path / "pilot")
    assert res["wrapped_linears"] == 15  # fc + 2 * 7 linears
    assert len(res["steps"]) == 3
    assert all(torch.isfinite(torch.tensor(s["loss"])) for s in res["steps"])
    assert (tmp_path / "pilot" / "lora_adapter.pt").is_file()
    assert (tmp_path / "pilot" / "merged_draft_bf16.pt").is_file()
