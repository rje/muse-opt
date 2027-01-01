#!/usr/bin/env python3
"""CPU-only unit tests for audit_model_spec.py, release_gate.py, and docs/index.html integrity."""

from __future__ import annotations

import html.parser
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import audit_model_spec as ams  # noqa: E402
import release_gate as rg  # noqa: E402


class _TagBalanceParser(html.parser.HTMLParser):
    VOID = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.errors: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t not in self.VOID:
            self.stack.append(t)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.VOID:
            return
        if not self.stack or self.stack[-1] != t:
            self.errors.append(f"mismatched </{t}> (stack tail={self.stack[-3:]})")
            return
        self.stack.pop()


def test_release_gate_leaks_and_preset_keys() -> None:
    assert set(rg.DEFAULT_MODELS.keys()) == {"glimmer15", "qwen4", "gemma4", "qwen3-coder"}
    assert rg.find_leaks("clean output") == []
    assert "<channel|>" in rg.find_leaks("Answer<channel|> done")
    assert "<|im_end|>" in rg.find_leaks("ok<|im_end|>")


def test_audit_model_spec_flags_high_kv_and_low_id_proto(tmp_path: pathlib.Path) -> None:
    mdir = tmp_path / "fake_gemma4"
    mdir.mkdir()
    (mdir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Gemma4ForConditionalGeneration"],
                "model_type": "gemma4",
                "num_hidden_layers": 60,
                "num_attention_heads": 32,
                "num_key_value_heads": 16,
                "head_dim": 256,
                "global_head_dim": 512,
                "max_position_embeddings": 262144,
                "sliding_window": 1024,
                "layer_types": ["sliding_attention"] * 50 + ["full_attention"] * 10,
            }
        ),
        encoding="utf-8",
    )
    (mdir / "generation_config.json").write_text(
        json.dumps({"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64}),
        encoding="utf-8",
    )
    (mdir / "tokenizer.json").write_text(
        json.dumps(
            {
                "added_tokens": [
                    {"id": 47, "content": "<tool|>"},
                    {"id": 106, "content": "<turn|>"},
                ]
            }
        ),
        encoding="utf-8",
    )
    (mdir / "chat_template.jinja").write_text(
        "{% set enable_thinking = enable_thinking | default(false) %}<|tool_call>call:x{}<tool_call|>",
        encoding="utf-8",
    )
    rep = ams.audit_model(mdir)
    warns = "\n".join(rep["warnings"])
    assert "256K Q4 KV" in warns
    assert "ID < 200,000" in warns
    assert "enable_thinking=false" in warns


def test_docs_index_html_well_formed_and_release_guide_uses_qwen3_coder() -> None:
    html_text = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    p = _TagBalanceParser()
    p.feed(html_text)
    assert not p.errors, f"HTML tag errors: {p.errors[:5]}"
    assert not p.stack, f"Unclosed HTML tags: {p.stack}"

    rg_doc = (REPO_ROOT / "docs" / "RELEASE_GUIDE.md").read_text(encoding="utf-8")
    assert "--models glimmer15,qwen4,gemma4,qwen3-coder" in rg_doc
    assert "--models glimmer15,qwen4,gemma4,qwen3 " not in rg_doc
