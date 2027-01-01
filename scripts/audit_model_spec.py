#!/usr/bin/env python3
"""Pre-flight model spec & risk auditor for smiddy.

Inspects one or more local Hugging Face model directories (stdlib-only) and reports:
  - Architecture & context window limits (config.json, rope_scaling, layer mix)
  - Estimated KV cache footprint at 32K / 64K / 128K / 256K (Q4 / FP8 / BF16)
  - Sampling defaults & warnings (generation_config.json)
  - Tokenizer special/protocol token IDs (< 200,000 check)
  - Chat template thinking/reasoning/tool-call semantics (chat_template.jinja)
  - Quantization coverage & excluded attention projections

Usage:
  python3 scripts/audit_model_spec.py /path/to/model_dir [...] [--json]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any

PROTOCOL_KEYWORDS = (
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|tool_call>",
    "<tool_call|>",
    "<|channel>",
    "<channel|>",
    "<|turn>",
    "<turn|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|eot|>",
    "<|eom|>",
    "<|think|>",
    "<|\"|>",
    "<atem:function_calls>",
    "</atem:function_calls>",
    "<|message|>",
)

CTX_LEVELS = (32_768, 65_536, 131_072, 262_144)


def _read_json(path: pathlib.Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _count_layer_mix(tc: dict[str, Any], num_layers: int) -> dict[str, int]:
    ltypes = tc.get("layer_types")
    if isinstance(ltypes, list) and ltypes:
        counts: dict[str, int] = {}
        for lt in ltypes:
            key = str(lt)
            counts[key] = counts.get(key, 0) + 1
        return counts
    # Infer common hybrid patterns if layer_types is absent.
    sw = tc.get("sliding_window")
    sw_pattern = tc.get("sliding_window_pattern") or tc.get("attn_sliding_window_pattern")
    if sw and isinstance(sw_pattern, int) and sw_pattern > 1:
        n_full = num_layers // sw_pattern
        return {"sliding_attention": num_layers - n_full, "full_attention": n_full}
    if tc.get("model_type") == "muse_glimmer_text" or tc.get("no_rope_layer_interval"):
        # Check explicit global attention interval if available.
        interval = tc.get("global_attn_interval") or tc.get("full_attention_interval")
        if isinstance(interval, int) and interval > 1:
            n_full = max(1, num_layers // interval)
            return {"sliding_attention": num_layers - n_full, "full_attention": n_full}
    return {"full_attention": num_layers} if num_layers else {}


def _estimate_kv_gb(
    tc: dict[str, Any],
    layer_mix: dict[str, int],
    ctx: int,
    bytes_per_elem: float,
) -> float:
    kv_heads = int(tc.get("num_key_value_heads") or tc.get("num_attention_heads") or 0)
    hidden = int(tc.get("hidden_size") or 0)
    n_heads = int(tc.get("num_attention_heads") or 1)
    head_dim = int(tc.get("head_dim") or (hidden // n_heads if hidden and n_heads else 0))
    global_head_dim = int(tc.get("global_head_dim") or head_dim)
    global_kv_heads = int(tc.get("num_global_key_value_heads") or kv_heads)
    sw = int(tc.get("sliding_window") or 0)
    if not (kv_heads and head_dim):
        return 0.0

    # Treat non-linear / non-conv layers as KV-bearing attention layers.
    total_elems = 0
    for lt, count in layer_mix.items():
        low = lt.lower()
        if any(k in low for k in ("linear", "deltanet", "mamba", "conv", "ssm", "recurrent")):
            continue
        if any(k in low for k in ("sliding", "local", "swa")) and sw > 0:
            eff_tokens = min(ctx, sw + 512)
            total_elems += count * 2 * eff_tokens * kv_heads * head_dim
        else:
            total_elems += count * 2 * ctx * global_kv_heads * global_head_dim

    return (total_elems * bytes_per_elem) / (1024.0 ** 3)


def _find_protocol_tokens(model_dir: pathlib.Path) -> tuple[str | None, str | None, list[dict[str, Any]]]:
    tcfg = _read_json(model_dir / "tokenizer_config.json") or {}
    bos = tcfg.get("bos_token")
    eos = tcfg.get("eos_token")
    if isinstance(bos, dict):
        bos = bos.get("content")
    if isinstance(eos, dict):
        eos = eos.get("content")

    proto: dict[str, int] = {}
    atd = tcfg.get("added_tokens_decoder")
    if isinstance(atd, dict):
        for tid_s, meta in atd.items():
            if not isinstance(meta, dict):
                continue
            content = str(meta.get("content") or "")
            if content in PROTOCOL_KEYWORDS or any(k in content for k in ("<tool", "</tool", "<think", "</think", "<|channel", "<channel|", "<|turn", "<turn|", "<|im_")):
                try:
                    proto[content] = int(tid_s)
                except ValueError:
                    pass

    added_json = model_dir / "added_tokens.json"
    if added_json.is_file():
        try:
            ad = json.loads(added_json.read_text(encoding="utf-8"))
            if isinstance(ad, dict):
                for content, tid in ad.items():
                    if isinstance(tid, int) and (
                        content in PROTOCOL_KEYWORDS
                        or any(k in content for k in ("<tool", "</tool", "<think", "</think", "<|channel", "<channel|", "<|turn", "<turn|", "<|im_"))
                    ):
                        proto.setdefault(content, tid)
        except Exception:
            pass

    tok_json = model_dir / "tokenizer.json"
    if tok_json.is_file():
        try:
            tdata = json.loads(tok_json.read_text(encoding="utf-8"))
            for item in tdata.get("added_tokens") or []:
                if not isinstance(item, dict):
                    continue
                content = str(item.get("content") or "")
                tid = item.get("id")
                if isinstance(tid, int) and (
                    content in PROTOCOL_KEYWORDS
                    or any(k in content for k in ("<tool", "</tool", "<think", "</think", "<|channel", "<channel|", "<|turn", "<turn|", "<|im_"))
                ):
                    proto.setdefault(content, tid)
        except Exception:
            pass

    items = [{"token": k, "id": v} for k, v in sorted(proto.items(), key=lambda kv: kv[1])]
    return (str(bos) if bos is not None else None, str(eos) if eos is not None else None, items)


def _audit_template(model_dir: pathlib.Path) -> dict[str, Any]:
    tp = model_dir / "chat_template.jinja"
    source = str(tp)
    if tp.is_file():
        txt = tp.read_text(encoding="utf-8", errors="replace")
    else:
        tcfg = _read_json(model_dir / "tokenizer_config.json") or {}
        raw = tcfg.get("chat_template")
        if isinstance(raw, list) and raw:
            txt = str((raw[0] or {}).get("template") or "")
            source = "tokenizer_config.json:chat_template[0]"
        elif isinstance(raw, str):
            txt = raw
            source = "tokenizer_config.json:chat_template"
        else:
            return {"present": False, "source": None}

    tool_syntax = "unknown"
    if "<function=" in txt and "<parameter=" in txt:
        tool_syntax = "xml (<function=><parameter=>)"
    elif "<|tool_call>call:" in txt:
        tool_syntax = "gemma4 (<|tool_call>call:...{...}<tool_call|>)"
    elif "<atem:function_calls>" in txt:
        tool_syntax = "glimmer_atem (<atem:function_calls>)"
    elif "<tool_call>" in txt:
        tool_syntax = "qwen_json (<tool_call>{...}</tool_call>)"

    enable_thinking_default_false = bool(
        re.search(r"enable_thinking\s*\|\s*default\(\s*false\s*\)", txt, re.IGNORECASE)
        or re.search(r"enable_thinking\s+is\s+not\s+defined", txt, re.IGNORECASE)
    )
    has_reasoning_effort = ("reasoning_effort" in txt) or ("reasoning_strength" in txt)
    strips_past_thought = bool(
        re.search(r"last_user_idx|last_query_index|preserve_thinking|reasoning_content.*loop\.index", txt, re.DOTALL)
    )
    return {
        "present": True,
        "source": source,
        "bytes": len(txt),
        "tool_syntax": tool_syntax,
        "enable_thinking_defaults_false": enable_thinking_default_false,
        "has_reasoning_effort": has_reasoning_effort,
        "mentions_thought_stripping": strips_past_thought,
        "uses_think_tags": "<think>" in txt or "<|channel>thought" in txt,
    }


def _audit_quant(model_dir: pathlib.Path, cfg: dict[str, Any]) -> dict[str, Any]:
    hq = _read_json(model_dir / "hf_quant_config.json")
    qc = cfg.get("quantization_config") if isinstance(cfg.get("quantization_config"), dict) else None
    info: dict[str, Any] = {
        "has_quant_config": bool(hq or qc),
        "algo": None,
        "group_size": None,
        "kv_cache_quant_algo": None,
        "excluded_count": 0,
        "attention_excluded": False,
        "lm_head_excluded": False,
        "excluded_sample": [],
    }
    excludes: list[str] = []
    if hq and isinstance(hq.get("quantization"), dict):
        q = hq["quantization"]
        info["algo"] = q.get("quant_algo")
        info["group_size"] = q.get("group_size")
        info["kv_cache_quant_algo"] = q.get("kv_cache_quant_algo")
        if isinstance(q.get("exclude_modules"), list):
            excludes.extend(str(x) for x in q["exclude_modules"])
    if qc:
        if not info["algo"]:
            info["algo"] = qc.get("quant_method") or qc.get("quant_algo")
        if not info["group_size"] and isinstance(qc.get("config_groups"), dict):
            g0 = next(iter(qc["config_groups"].values()), {})
            if isinstance(g0, dict):
                w = g0.get("weights") or {}
                info["group_size"] = w.get("group_size")
        for key in ("ignore", "exclude_modules"):
            if isinstance(qc.get(key), list):
                excludes.extend(str(x) for x in qc[key])

    uniq_ex = sorted(set(excludes))
    info["excluded_count"] = len(uniq_ex)
    info["excluded_sample"] = uniq_ex[:8]
    attn_hits = [e for e in uniq_ex if any(p in e for p in ("q_proj", "k_proj", "v_proj", "o_proj", "self_attn"))]
    info["attention_excluded"] = bool(attn_hits)
    info["lm_head_excluded"] = any("lm_head" in e for e in uniq_ex)

    # Also detect unquantized attention projections from safetensors index if present.
    idx = _read_json(model_dir / "model.safetensors.index.json")
    if idx and isinstance(idx.get("weight_map"), dict):
        wm = idx["weight_map"]
        has_attn_w = any(re.search(r"self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$", k) for k in wm)
        has_attn_scale = any(
            re.search(r"self_attn\.(q_proj|k_proj|v_proj|o_proj)\.(weight_scale|weight_scale_2|scale)$", k)
            for k in wm
        )
        info["safetensors_has_attn_scales"] = has_attn_scale
        if has_attn_w and not has_attn_scale:
            info["attention_excluded"] = True
    return info


def audit_model(model_dir: pathlib.Path) -> dict[str, Any]:
    cfg = _read_json(model_dir / "config.json")
    if not cfg:
        return {"path": str(model_dir), "error": "missing or invalid config.json", "warnings": ["missing config.json"]}

    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    gen = _read_json(model_dir / "generation_config.json") or {}
    num_layers = int(tc.get("num_hidden_layers") or 0)
    layer_mix = _count_layer_mix(tc, num_layers)
    max_pos = tc.get("max_position_embeddings")
    rope_scaling = tc.get("rope_scaling")
    sw = tc.get("sliding_window")

    kv_table: dict[str, dict[str, float]] = {}
    for ctx in CTX_LEVELS:
        kv_table[f"{ctx // 1024}K"] = {
            "q4_gb": round(_estimate_kv_gb(tc, layer_mix, ctx, 0.5625), 2),
            "fp8_gb": round(_estimate_kv_gb(tc, layer_mix, ctx, 1.0), 2),
            "bf16_gb": round(_estimate_kv_gb(tc, layer_mix, ctx, 2.0), 2),
        }

    bos, eos, proto_tokens = _find_protocol_tokens(model_dir)
    low_proto = [t for t in proto_tokens if t["id"] < 200_000]
    tmpl = _audit_template(model_dir)
    quant = _audit_quant(model_dir, cfg)

    warnings: list[str] = []
    if isinstance(max_pos, int) and max_pos < 131_072 and not rope_scaling:
        warnings.append(
            f"max_position_embeddings={max_pos} (<131072) with rope_scaling=None — do NOT default context above {max_pos}"
        )
    if kv_table["256K"]["q4_gb"] > 4.0:
        warnings.append(
            f"256K Q4 KV estimate is {kv_table['256K']['q4_gb']:.2f} GB (>4.0 GB) — unsafe default on 16 GB VRAM; scale default by VRAM tier"
        )
    if gen.get("do_sample") is True and float(gen.get("temperature") or 0.0) > 0.0:
        warnings.append(
            f"generation_config.json specifies do_sample=true, temperature={gen.get('temperature')}, top_p={gen.get('top_p')}, top_k={gen.get('top_k')} — verify greedy-loop safety and spec-decode sampling support"
        )
    if low_proto:
        warnings.append(
            f"{len(low_proto)} protocol token(s) have ID < 200,000 (lowest={low_proto[0]['id']} {low_proto[0]['token']!r}) — verify SpecialAwareDecoder preserves them"
        )
    if tmpl.get("present") and tmpl.get("enable_thinking_defaults_false"):
        warnings.append(
            "chat_template.jinja defaults enable_thinking=false — clients omitting reasoning_effort/enable_thinking get thinking OFF"
        )
    if not tmpl.get("present"):
        warnings.append("no chat_template.jinja found — ensure explicit sidecar template is bundled or tested")
    if quant.get("attention_excluded"):
        warnings.append(
            "attention projections appear excluded/unquantized (no NVFP4 scales found or listed in exclude_modules) — check VRAM footprint on 16-24 GB cards"
        )
    if not quant.get("has_quant_config"):
        warnings.append("no quantization_config / hf_quant_config.json found")

    return {
        "path": str(model_dir),
        "model_type": cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
        "num_layers": num_layers,
        "layer_mix": layer_mix,
        "num_attention_heads": tc.get("num_attention_heads"),
        "num_key_value_heads": tc.get("num_key_value_heads"),
        "head_dim": tc.get("head_dim"),
        "global_head_dim": tc.get("global_head_dim"),
        "num_experts": tc.get("num_experts"),
        "num_experts_per_tok": tc.get("num_experts_per_tok"),
        "max_position_embeddings": max_pos,
        "rope_scaling": rope_scaling,
        "sliding_window": sw,
        "kv_estimate_gb": kv_table,
        "generation_config": {
            "do_sample": gen.get("do_sample"),
            "temperature": gen.get("temperature"),
            "top_p": gen.get("top_p"),
            "top_k": gen.get("top_k"),
            "bos_token_id": gen.get("bos_token_id"),
            "eos_token_id": gen.get("eos_token_id"),
        },
        "tokenizer": {
            "bos_token": bos,
            "eos_token": eos,
            "protocol_token_count": len(proto_tokens),
            "low_id_protocol_tokens": low_proto[:12],
        },
        "chat_template": tmpl,
        "quantization": quant,
        "warnings": warnings,
    }


def _print_report(rep: dict[str, Any]) -> None:
    print(f"=== {rep['path']} ===")
    if rep.get("error"):
        print(f"  ERROR: {rep['error']}")
        return
    print(f"  arch:        {rep.get('architectures')} (model_type={rep.get('model_type')})")
    exp = f", experts={rep.get('num_experts')}/{rep.get('num_experts_per_tok')} active" if rep.get("num_experts") else ""
    ghd = f", global_head_dim={rep.get('global_head_dim')}" if rep.get("global_head_dim") else ""
    print(
        f"  dims:        layers={rep['num_layers']} mix={rep['layer_mix']} "
        f"heads={rep.get('num_attention_heads')}/{rep.get('num_key_value_heads')}kv "
        f"head_dim={rep.get('head_dim')}{ghd}{exp}"
    )
    print(
        f"  context:     max_position_embeddings={rep.get('max_position_embeddings')} "
        f"rope_scaling={rep.get('rope_scaling')} sliding_window={rep.get('sliding_window')}"
    )
    kv = rep["kv_estimate_gb"]
    kv_line = " | ".join(
        f"{k}: Q4={v['q4_gb']:.2f}G / FP8={v['fp8_gb']:.2f}G / BF16={v['bf16_gb']:.2f}G"
        for k, v in kv.items()
    )
    print(f"  kv est:      {kv_line}")
    gc = rep["generation_config"]
    print(
        f"  sampling:    do_sample={gc['do_sample']} temp={gc['temperature']} "
        f"top_p={gc['top_p']} top_k={gc['top_k']} eos={gc['eos_token_id']}"
    )
    tok = rep["tokenizer"]
    print(
        f"  tokenizer:   bos={tok['bos_token']!r} eos={tok['eos_token']!r} "
        f"proto_tokens={tok['protocol_token_count']} low_id(<200k)={len(tok['low_id_protocol_tokens'])}"
    )
    tmpl = rep["chat_template"]
    if tmpl.get("present"):
        print(
            f"  template:    tool={tmpl['tool_syntax']} reasoning_effort={tmpl['has_reasoning_effort']} "
            f"default_think_false={tmpl['enable_thinking_defaults_false']} strip_past_thought={tmpl['mentions_thought_stripping']}"
        )
    else:
        print("  template:    MISSING")
    q = rep["quantization"]
    print(
        f"  quant:       algo={q['algo']} group={q['group_size']} kv={q['kv_cache_quant_algo']} "
        f"excluded={q['excluded_count']} attn_excl={q['attention_excluded']} lm_head_excl={q['lm_head_excluded']}"
    )
    if rep["warnings"]:
        print(f"  WARNINGS ({len(rep['warnings'])}):")
        for w in rep["warnings"]:
            print(f"    [WARN] {w}")
    else:
        print("  WARNINGS (0): none")


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit local HF model dirs for smiddy onboarding risks.")
    ap.add_argument("model_dirs", nargs="+", help="One or more Hugging Face model directories")
    ap.add_argument("--json", action="store_true", help="Emit JSON report instead of human text")
    args = ap.parse_args()

    reports = [audit_model(pathlib.Path(d)) for d in args.model_dirs]
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for i, rep in enumerate(reports):
            if i:
                print()
            _print_report(rep)
    return 1 if any(r.get("error") for r in reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
