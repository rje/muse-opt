# Model Onboarding & Verification Playbook

Mandatory process for adding, upgrading, or benchmarking any model preset in **`smiddy`**.

## Why This Exists

During `v3.2.0` remediation, auditing our 4 shipped models uncovered regressions that all came from the same root cause — treating Glimmer 1.5 as an implicit template instead of auditing each model from its own specs:

1. **Wrong default context:** `smiddy serve <preset>` defaulted to `262,144` for every model, blowing ~9.8 GB of VRAM on Gemma-4 (`head_dim=512`) and exceeding base Qwen3's `40,960` native RoPE limit (`rope_scaling: null`).
2. **Wrong sampling defaults:** `server.rs` defaulted omitted `temperature` to `0.0`, and the SWE-bench YAML reused `temperature: 0.0` on Qwen3 — triggering Qwen3's officially documented greedy-decoding repetition loops (`94` tool calls, `18` unique on `sympy-12481`).
3. **Silent output caps:** `native_engine.rs` silently capped omitted `max_tokens` at `8,192`, and the SWE-bench YAML sent `max_tokens: 16384`, clipping coherent Qwen4 reasoning trajectories (`seaborn-3187`, `sphinx-9258`).
4. **Dropped low-ID protocol tokens:** `SpecialAwareDecoder` filtered `id >= 200_000`, silently dropping Gemma-4 tokens (`48..106`) and Qwen3 `<|im_end|>` (`151645`).
5. **Unverified multi-turn prefix caching:** Glimmer 1.5 dropped to `0%` cache hit on turns `> 512` tokens (SWA `ring_slack=512` wrap), and Gemma-4 missed cache on Turns 4 & 6.
6. **Suboptimal checkpoint choice:** `nvidia/Qwen3-30B-A3B-FP4` (April 2025 general base, `40K` ctx, ~25% SWE-bench) was picked over `Qwen3-Coder-30B-A3B-Instruct` (`256K` native ctx, ~51.6% SWE-bench, `z-lab/Qwen3-Coder-30B-A3B-DFlash`).

Every new or upgraded model **must** go through Stages 1–5 below before merging or cutting a release.

---

## Stage 1 — Research & Weight Selection (Before Downloading or Coding)

Search the official model card, Hugging Face ecosystem, and serving docs (do **not** guess from memory):

1. **Variant check:** Is there a newer date suffix (`-2507`), a **Coder** / agentic specialist, or a **QAT** base checkpoint?
2. **Quantization check:** Compare official vendor NVFP4 vs full-text NVFP4. Verify whether attention projections, DeltaNet/linear layers, shared experts, or `lm_head` are left in BF16 (which bloats VRAM on 16–24 GB cards).
3. **Speculative drafter check:** Search for compatible `DFlash`, `DFlash2`, `MTP`, or `EAGLE-3` draft weights before writing integration code.
4. **Official runtime recipe:** Record recommended `temperature`, `top_p`, `top_k`, `presence_penalty` / `repetition_penalty`, greedy-loop warnings, `reasoning_effort` / `enable_thinking` controls, and multi-turn thought-stripping rules.

Record these answers in a short spec sheet before writing code.

---

## Stage 2 — Automated Pre-Flight Audit

Once weights are downloaded locally, run the stdlib-only auditor:

```bash
python3 scripts/audit_model_spec.py /path/to/model_dir [...]
```

Every `[WARN]` printed by the auditor must be explicitly resolved or documented before proceeding:

- `max_position_embeddings < 131072 with rope_scaling=None` → cap default context at native limit in `resolve_default_context`.
- `256K Q4 KV > 4.0 GB` → scale default context by VRAM tier (12 / 16 / 24 / 32 GB) in `resolve_default_context`.
- `do_sample=true, temperature > 0` → check model card for greedy-loop warnings and verify whether `generic_engine.cpp` spec-decode supports sampling for this model.
- `protocol token(s) have ID < 200,000` → confirm `SpecialAwareDecoder::build_special_map` preserves every delimiter token.
- `enable_thinking defaults to false` → decide whether smiddy or benchmark callers should pass `reasoning_effort` / `enable_thinking: true`.
- `attention projections appear excluded/unquantized` → measure VRAM footprint on 16 GB and 24 GB targets; consider calibrating a full-text NVFP4 quant.

---

## Stage 3 — Engine & Server Integration Checklist

- **Model-aware context defaults:** Add the preset to `resolve_default_context()` in [main.rs](../native/smiddy-serve/src/main.rs) with unit tests covering 12 / 16 / 24 / 32 GB and explicit `rope_scaling` / `max_position_embeddings` handling.
- **Template parity:** Add/verify `ModelFamily` in [template.rs](../native/smiddy-serve/src/template.rs) using the model's real sidecar `chat_template.jinja` and `tokenizer_config.json` (`bos_token`, `reasoning_effort` normalization, multi-turn history rendering).
- **Streaming parser parity:** Add/verify `ParserFormat` in [parser.rs](../native/smiddy-serve/src/parser.rs) with **1-character chunk boundary** tests AND markdown code-fence escape tests (no leaked tags or corrupted fenced examples).
- **Protocol token decoder:** Verify `SpecialAwareDecoder` in [native_engine.rs](../native/smiddy-serve/src/native_engine.rs) passes every delimiter token verbatim regardless of ID range.
- **Uncapped default output:** Never hardcode output caps below remaining context (`resolve_max_new_tokens` in `native_engine.rs` defaults omitted `max_tokens` to `max_ctx - prompt_len`).
- **Sampling & spec-decode parity:** Verify whether the model runs cleanly at `T=0` or requires `T>0`. `generic_engine.cpp` supports lossless `T>0` speculative decoding (including `repetition_penalty` and `presence_penalty` scoped to the recent 256-token prompt window + generated tokens).
- **Prefix caching & ring wrap:** Verify KV + recurrent state + drafter ring snapshots survive turns `> 512` tokens and match `SMIDDY_PREFIX_CACHE=0` exactly under greedy decoding.
- **Zero-flag user smoke test:** Boot `smiddy serve <preset>` with **zero override flags** (no `--context`, `--data-path`, or `--chat-template`) on the target VRAM tier, including desktop compositor VRAM headroom.

---

## Stage 4 — Mandatory Release Gate

Run the automated release gate across **all** presets with parity enabled before merging a preset or cutting any release tag:

```bash
python3 scripts/release_gate.py --models glimmer15,qwen4,gemma4,qwen3-coder --check-parity \
  --out /mnt/data/smiddy/runs/local-5080/release_gate.json
```

Every gate must pass (`100%`, zero warnings):
1. `drafter` (active, no silent fallback)
2. `thinking_separation` (zero leaked control tags, non-empty answer, `TTFAT >= TTFT`)
3. `tool_calling` (live OpenAI `tools` → `tool_calls` → `role: tool` → final answer)
4. `prefix_cache` (~4K Turn 1 → Turn 2, `>= 70%` hit, Turn 2 TTFT `< 50%` of Turn 1)
5. `perf_and_memory` (decode floor, peak VRAM, peak RSS catching mmap regressions)
6. `prefix_cache_16k_multiturn` (16K 4-turn replay with `768`-tok Turn 3 exercising SWA `ring_slack=512` wrap, `>= 70%` hit on every Turn 2–4)
7. `prefix_cache_parity` (exact greedy output match vs `SMIDDY_PREFIX_CACHE=0` with `0` cached tokens reported)

---

## Stage 5 — Real-World Agentic Benchmarking & Reporting

- **Never copy-paste another model's YAML.** Set `temperature`, `top_p`, `top_k`, `reasoning_effort`, `--context`, and `--max-tokens 0` (uncapped) explicitly for the model under test.
- **Mechanical sweep guardrails (`scripts/run_swebench_local.py`):** Default `step_limit` is `100` (matching `configs/miniswe_glimmer_local.yaml`). Before task 1 launches, `validate_sweep_settings` compares `dataset_sha256`, `step_limit`, and `max_tokens` against sibling `*/swebench_summary.json` runs in `out_dir.parent` and **refuses to launch** (`rc=2`) on mismatches unless `--allow-mismatch` is passed intentionally. Summaries record full `sampling`, `exit_status_counts`, and flag `health_warnings` (`LimitsExceeded > 20%`, `RepeatedFormatError > 10%`, `PatchError > 10%`).
- **2-task pre-sweep smoke:** Run **1 short/easy task + 1 hard/long task** (e.g. `django__django-10914` + `sympy__sympy-12481` or `sphinx-doc__sphinx-9258`) and inspect the actual trajectories for:
  - Repetition loops (repeated identical tool calls)
  - Malformed tool calls or parser drops
  - `finish_reason == "length"` clipping
  - Cache hit rate and realistic per-task wall time
  Only launch a 30-task sweep after both smoke tasks look healthy.
- **Industry-standard reporting (`AA-AgentPerf` / SWE-bench convention):**
  - **Pure LLM multi-turn performance** (6-turn 16K replay via `scripts/bench_coding_agent.py`): report `decode tok/s`, cold/cached `TTFT`, `TTFAT`, and prefix cache hit % — **excluding external tool execution time**.
  - **End-to-end agentic evaluation** (30-task SWE-bench Verified via `scripts/run_swebench_local.py`): report **Resolve Rate**, **Non-empty Patches**, **Avg Steps**, and **Median/Mean E2E Wall Time** (including Docker/`pytest`). Never divide completion tokens by total E2E wall time and call it `tok/s`.

---

## Audited Model Fleet Reference

| Preset | Current Weights | Optimal Weights | Drafter | Native Ctx | 16 GB Default Ctx | Official Sampling | Status / Next Upgrade |
|---|---|---|---|---:|---:|---|---|
| `glimmer15` | `glimmer15-f7-safetensors` (`.safetensors`) | `rjevans/Muse-Glimmer-1.5-30B-NVFP4` (Meta QAT) | Embedded 5L DFlash-2 | `131K` / `1M` | `256K` | `T=0.0` default (`27/30` SWE) | Pure `.safetensors`, zero `.ptd` |
| `qwen4` | `rjevans/Qwen4-35B-A3B-NVFP4` | `rjevans/Qwen4-35B-A3B-NVFP4` (full attn+DeltaNet+lm_head) | `RadixArk/Qwen4-35B-A3B-Dflash2` (K=7) | `1M` | `256K` | Think: `T=1.0, p=0.95, k=20` · Non-think: `T=0.7, p=0.8, k=20, pres=1.5` (`T=0`: 27/30 SWE) | `T>0` spec-decode + `presence_penalty` live; v3.3 GPU fused sampling |
| `gemma4` | `rjevans/Gemma-4-31B-IT-NVFP4` | `rjevans/Gemma-4-31B-IT-NVFP4` (19.3 GB vs NVIDIA 31.5 GB) | `google/gemma-4-31b-it-assistant` (K=8) | `256K` | `64K` (`128K` 24G, `256K` 32G) | Official: `T=1.0, p=0.95, k=64` · SWE: `T=0.0–0.2, p=0.95` | Template defaults `enable_thinking=false`; future QAT base re-quant |
| `qwen3-coder` | `Xylolabs/Qwen3-Coder-30B-A3B-Instruct-NVFP4` (`W4A16_NVFP4`, BF16 `lm_head`) | `Xylolabs/Qwen3-Coder-30B-A3B-Instruct-NVFP4` (replaces retired `qwen3` Apr-2025 base) | `z-lab/Qwen3-Coder-30B-A3B-DFlash` (K=7) | `256K` | `64K` (`128K` 24G, `256K` 32G) | `T=0.7, p=0.8, k=20` (avoid `T=0` greedy loops) | Active curated preset; auto-honors `W4A16_NVFP4` + bare `<function=...>` tool calls |
