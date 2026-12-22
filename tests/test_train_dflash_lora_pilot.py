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


def test_render_glimmer_chat_and_onpolicy_loader(tmp_path: pathlib.Path):
    import json

    mod = _load()
    mini_tmpl = (
        "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
        "{{- bos_token -}}"
        "{{- '<|start|>system<|message|>Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.<|eot|>' -}}"
        "{%- for m in messages -%}"
        "{%- if m['role'] == 'user' -%}"
        "{{- '<|start|>user<|message|>' ~ m['content'] ~ '<|eot|>' -}}"
        "{%- elif m['role'] == 'assistant' -%}"
        "{%- generation -%}"
        "{%- if m.get('reasoning_content') -%}{{- '<|start|>assistant to=self<|message|>' ~ m['reasoning_content'] ~ '<|eom|>' -}}{%- endif -%}"
        "{%- if m.get('content') -%}{{- '<|start|>assistant to=user<|message|>' ~ m['content'] ~ '<|eot|>' -}}{%- endif -%}"
        "{%- endgeneration -%}"
        "{%- endif -%}{%- endfor -%}"
        "{%- if add_generation_prompt -%}{{- '<|start|>assistant' -}}{%- endif -%}"
    )
    prompt_txt = mod.render_glimmer_chat(
        mini_tmpl, [{"role": "user", "content": "fix bug"}], reasoning_effort="low", add_generation_prompt=True
    )
    full_txt = mod.render_glimmer_chat(
        mini_tmpl,
        [{"role": "user", "content": "fix bug"}, {"role": "assistant", "reasoning_content": "hmm", "content": "patch"}],
        reasoning_effort="low",
        add_generation_prompt=False,
    )
    assert prompt_txt == "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 8.<|eot|><|start|>user<|message|>fix bug<|eot|><|start|>assistant"
    assert full_txt == "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 8.<|eot|><|start|>user<|message|>fix bug<|eot|><|start|>assistant to=self<|message|>hmm<|eom|><|start|>assistant to=user<|message|>patch<|eot|>"

    # Test load_onpolicy_datasets with tiny dummy tokenizer + leakage check
    tmpl_path = tmp_path / "chat_template.jinja"
    tmpl_path.write_text(mini_tmpl)

    class _DummyEnc:
        def __init__(self, ids):
            self.ids = ids

    class _DummyTok:
        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            return _DummyEnc([ord(c) % 200 for c in text])

    jpath = tmp_path / "onpolicy.jsonl"
    rows = [
        {"split": "eval_swe", "source": "swe_lite", "repo": "astropy/astropy", "prompt": "p1", "reasoning": "think", "content": "diff", "reasoning_effort": "low"},
        {"split": "eval_gsm", "source": "gsm8k", "repo": "", "prompt": "2+2?", "reasoning": "calc", "content": "4", "reasoning_effort": "low"},
        {"split": "train", "source": "swe_smith", "repo": "swesmith/foo__bar.deadbeef", "prompt": "p2", "reasoning": "plan", "content": "patch_body_here", "reasoning_effort": "medium"},
        {"split": "train", "source": "gsm8k", "repo": "", "prompt": "3+3?", "reasoning": "think3", "content": "6_answer_here", "reasoning_effort": "low"},
    ]
    jpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    ds = mod.load_onpolicy_datasets(jpath, _DummyTok(), tmpl_path, max_seq_len=1024)
    assert len(ds["swe_train"]) == 1 and len(ds["gsm_train"]) == 1
    assert len(ds["swe_eval"]) == 1 and len(ds["gsm_eval"]) == 1

    rows.append({"split": "train", "source": "swe_smith", "repo": "swesmith/astropy__astropy.abc", "prompt": "p3", "reasoning": "r", "content": "c_long_enough_body", "reasoning_effort": "low"})
    jpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(ValueError, match="leakage"):
        mod.load_onpolicy_datasets(jpath, _DummyTok(), tmpl_path, max_seq_len=1024)


def test_collect_onpolicy_sse_parser():
    col_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "collect_onpolicy_trajectories.py"
    spec = importlib.util.spec_from_file_location("collect_onpolicy_trajectories", col_path)
    col = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(col)
    r, c, u, d = col.parse_sse_line(b'data: {"choices":[{"delta":{"reasoning_content":"step 1"}}]}')
    assert r == "step 1" and c == "" and not d
    r, c, u, d = col.parse_sse_line(b'data: {"choices":[{"delta":{"content":"def f():"}}],"usage":{"prompt_tokens":10,"completion_tokens":5}}')
    assert r == "" and c == "def f():" and u["completion_tokens"] == 5 and not d
    assert col.parse_sse_line(b"data: [DONE]")[3] is True
    assert col.normalize_repo("swesmith/django__django.1234abcd") == "django/django"


def test_freeze_selector_conv_and_hard_ce_loss():
    mod = _load()
    torch.manual_seed(11)
    cfg = mod.DraftCfg(
        dim=32, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=8, ffn_dim=64,
        vocab_size=128, block_size=16, n_target_layers=5, sliding_window=32,
        conv_kernel_size=2, conv_group_size=16, selector_rank=16, selector_top_k=8,
        mask_token_id=127,
    )
    model = mod.TrainableDFlash2(cfg)
    mod.apply_lora(model, r=4, alpha=8.0, train_conv=False, train_selector=False)
    for name, p in model.named_parameters():
        if "candidate_selector." in name or "attention_conv." in name or "mlp_conv." in name:
            assert not p.requires_grad, f"{name} should be frozen"
        elif "lora_a" in name or "lora_b" in name:
            assert p.requires_grad, f"{name} should be trainable"

    lm_head_w = torch.randn(cfg.vocab_size, cfg.dim) * 0.02
    noise_emb = torch.randn(2, cfg.block_size, cfg.dim)
    target_hidden = torch.randn(1, 48, cfg.n_target_layers * cfg.dim)
    ctx_pos = torch.arange(48)
    blk_starts = torch.tensor([16, 32])
    h_prop = model.forward_multiblock(noise_emb, target_hidden, ctx_pos, blk_starts)[:, 1:]
    t_logits = torch.randn(2, cfg.block_size - 1, cfg.vocab_size)
    prev_toks = torch.randint(0, 120, (2, cfg.block_size - 1))

    loss, met = mod.compute_dflash2_distill_loss(
        model, lm_head_w, h_prop, t_logits, prev_toks,
        gamma=0.80, lambda_pair=0.0, loss_mode="hard_ce", train_selector=False,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for n, p in model.named_parameters() if "candidate_selector." in n)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in model.named_parameters() if "lora_b" in n)
    assert met["draft_logit_std"] > 0.0
    assert len(met["slot_unary_acc"]) == 15
    assert len(met["slot_selector_acc"]) == 15

    # scaled_kl should also work cleanly and produce finite loss
    model.zero_grad(set_to_none=True)
    h_prop2 = model.forward_multiblock(noise_emb, target_hidden, ctx_pos, blk_starts)[:, 1:]
    loss2, met2 = mod.compute_dflash2_distill_loss(
        model, lm_head_w, h_prop2, t_logits, prev_toks,
        gamma=0.80, lambda_pair=0.0, loss_mode="scaled_kl", train_selector=False,
    )
    assert torch.isfinite(loss2)
    assert met2["l_unary"] >= 0.0

    with pytest.raises(ValueError, match="Unknown loss_mode"):
        mod.compute_dflash2_distill_loss(model, lm_head_w, h_prop2, t_logits, prev_toks, loss_mode="bogus")


def test_resp_only_block_sampling_and_stratified_select(tmp_path: pathlib.Path):
    import json
    import random

    mod = _load()
    rng = random.Random(42)
    # Response starts at 200 and only has 36 tokens -> at most 2 blocks, NEVER < 200
    starts = mod.sample_block_starts(seq_len=240, resp_start=200, m_blocks=24, block_size=16, rng=rng, resp_only=True)
    assert len(starts) > 0
    assert all(s >= 200 for s in starts), f"prompt leak in starts: {starts}"

    # Stratified interleaving on [low*11, med, low, med*11] -> 6 low + 6 med
    eval_items = (
        [{"id": f"l{i}", "reasoning_effort": "low"} for i in range(11)]
        + [{"id": "m0", "reasoning_effort": "medium"}]
        + [{"id": "l11", "reasoning_effort": "low"}]
        + [{"id": f"m{i}", "reasoning_effort": "medium"} for i in range(1, 12)]
    )
    picked = mod._select_stratified(eval_items, 12)
    assert len(picked) == 12
    assert sum(1 for x in picked if x["reasoning_effort"] == "low") == 6
    assert sum(1 for x in picked if x["reasoning_effort"] == "medium") == 6

    # Check min_resp_tokens filtering and reasoning_effort preservation in load_onpolicy_datasets
    mini_tmpl = (
        "{{- bos_token -}}"
        "{%- for m in messages -%}"
        "{%- if m['role'] == 'user' -%}{{- 'U:' ~ m['content'] ~ '|' -}}"
        "{%- else -%}{{- 'A:' ~ (m.get('content') or '') -}}{%- endif -%}"
        "{%- endfor -%}"
    )
    tmpl_path = tmp_path / "chat_template.jinja"
    tmpl_path.write_text(mini_tmpl)

    class _DummyEnc:
        def __init__(self, ids):
            self.ids = ids

    class _DummyTok:
        def encode(self, text, add_special_tokens=False):
            return _DummyEnc([ord(c) % 200 for c in text])

    jpath = tmp_path / "onpolicy_6d.jsonl"
    rows = [
        {"split": "eval_swe", "source": "swe_lite", "repo": "astropy/astropy", "prompt": "p1", "reasoning": "", "content": "x" * 40, "reasoning_effort": "medium"},
        {"split": "train", "source": "swe_smith", "repo": "swesmith/a__b.1", "prompt": "p2", "reasoning": "", "content": "y" * 30, "reasoning_effort": "low"},
        {"split": "train", "source": "swe_smith", "repo": "swesmith/a__b.1", "prompt": "p3", "reasoning": "", "content": "z" * 80, "reasoning_effort": "medium"},
    ]
    jpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    ds = mod.load_onpolicy_datasets(jpath, _DummyTok(), tmpl_path, max_seq_len=1024, min_resp_tokens=64, seed=42)
    assert len(ds["swe_train"]) == 1
    assert ds["swe_eval"][0]["reasoning_effort"] == "medium"
