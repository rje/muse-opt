# AGENTS.md — Repository Engineering Standards for `smiddy`

Rules for all AI agents and contributors working in this repository.

## 1. Model Onboarding & Defaults
- **Follow [docs/MODEL_ONBOARDING.md](docs/MODEL_ONBOARDING.md)** before adding, upgrading, or benchmarking any model preset.
- **Run [scripts/audit_model_spec.py](scripts/audit_model_spec.py)** on every local model directory and resolve or document every `[WARN]` (`max_position_embeddings`, `rope_scaling`, KV cache GB at 32–256K, `generation_config.json`, low-ID protocol tokens, `chat_template.jinja` thinking defaults, excluded attention projections).
- **Never copy-paste another model's config.** Check each model's own `config.json`, `generation_config.json`, and `chat_template.jinja` before setting context limits, sampling parameters, `reasoning_effort`, or `max_tokens`.
- **Test the exact user command.** Verify `smiddy serve <preset>` with zero override flags (no `--context`, `--data-path`, `--chat-template`) on the target VRAM tier, including desktop compositor headroom.
- **Never cap `max_tokens` below remaining context** by default (`native_engine.rs` `resolve_max_new_tokens` defaults omitted `max_tokens` to `max_ctx - prompt_len`).

## 2. Zero-Guessing Rule
- Always look up official model cards, external agent docs, and local config files instead of answering from memory.
- Clearly distinguish **measured/verified facts** from **hypotheses** or **pending checks**.

## 3. Verification & Release Gate
- Before cutting any release tag or merging a new preset, **`python3 scripts/release_gate.py --check-parity` must pass 100% across all supported presets** (including `prefix_cache_16k_multiturn` with `>512`-token Turn 3 ring wrap and exact parity vs `SMIDDY_PREFIX_CACHE=0`).
- Before running any 30-task SWE-bench sweep, smoke-test **1 easy + 1 hard/long task** and inspect the actual trajectories for repetition loops, malformed tool calls, and `finish_reason=length` clipping.
- Report **pure LLM multi-turn throughput** (`decode tok/s`, `TTFT`, `TTFAT`, `cache hit %` from `scripts/bench_coding_agent.py`, excluding external tool time) separately from **E2E task wall time** (SWE-bench median/mean duration including Docker/`pytest`).

## 4. Hard Constraints
- **Protected CUDA kernels — NEVER edit** `marlin_sm120.cu`, `ops_sm120.cu`, or `dflash_sm120.cu`.
- **Git author:** `Ryan J. Evans <me@rjevans.net>`.
- **Scratch scripts — NEVER commit:** `scripts/probe_spec_stats.py`, `scripts/remote_card_bench.py`, `scripts/vast_hardware_sweep.py`.
- **Native Docker build:**
  ```bash
  docker run --rm -v "$(pwd):/workspace" -v /mnt/data/smiddy/build-cache/build-smiddy:/build muse-opt-worker-builder:cu132 ...
  ```
  Must compile with 0 warnings, ZERO `libcublas` linkage, and `weight_archive_test` passing 100%.
- **Rust tests:** `CUDA_VISIBLE_DEVICES="" cargo test --manifest-path native/smiddy-serve/Cargo.toml`.
- **External processes:** Never touch or kill processes from other repos or user sessions.
