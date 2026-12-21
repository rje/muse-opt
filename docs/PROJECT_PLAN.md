# Muse Glimmer 1.5 (`muse-inference`) Optimization Plan

## Goal
Optimize Meta's open-source **`muse-inference`** engine running **Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B`)** to cut **TTFT** (Time to First Token) and **TTIT / ITL** (Inter-Token Latency) for real consumer hardware — starting on a single **24 GB `RTX 3090`** and working up through `RTX 4090` and `RTX 5090`.

## Why This Matters & Physics Reality Check
- **Model:** Dense 30B VLM with up to 1M context, compressed to `~22 GiB` via `INT4` (Ampere/Ada) or `NVFP4` (Blackwell) weights + 4-bit KV cache.
- **Stack:** `muse-inference` builds on PyTorch, ExecuTorch, **Helion** kernels, and bundled **DFlash-2 speculative decoding** drafters.
- **Hard roofline:** A dense 30B model at 4-bit reads `~15–18 GB` of weights per non-speculative decode step:
  - `RTX 3090` (`936 GB/s` peak, `~800 GB/s` sustained): theoretical raw ceiling `~45–52 tok/s` (`~19–22 ms/tok`).
  - `RTX 4090` (`1,008 GB/s` peak): theoretical raw ceiling `~50–58 tok/s` (`~17–20 ms/tok`).
  - `RTX 5090` (`1,792 GB/s` peak): theoretical raw ceiling `~95–110 tok/s` (`~9–11 ms/tok`).
- **Therefore**, beating consumer-card sluggishness comes from two places:
  1. **Closing the gap to roofline** (eliminating Python dispatch, uncaptured graphs, suboptimal INT4 dequant/GEMV, 4-bit KV-cache overhead, and redundant prefill).
  2. **Breaking past the single-token bandwidth wall** via well-tuned **DFlash-2 speculative decoding** and **multi-turn prefix/KV-cache reuse** (the biggest TTFT win for coding agents).

---

## Hardware Ladder
1. **Tier 1 (Start Here): `RTX 3090` (24 GB, Ampere `sm_86`)**
   - Most common 24 GB local-LLM GPU, cheapest on Vast (`~$0.10–$0.22/hr`), and hardest case (no native NVFP4, tight `22/24 GB` VRAM budget, oldest tensor core generation).
2. **Tier 2: `RTX 4090` (24 GB, Ada `sm_89`)**
   - Tests FP8/Ada tensor cores and validates transfer to RTX 6000 Ada (`sm_89`).
3. **Tier 3: `RTX 5090` (32 GB, Blackwell `sm_120`)**
   - Validates Meta's flagship `NVFP4` path and ensures Ampere/Ada optimizations never regress Blackwell.

---

## Phased Plan

### Phase 0 — Baseline, Inspection & Roofline (`RTX 3090` first)
1. Provision an **on-demand `RTX 3090`** on Vast (`cloud/jobs/bench-3090-baseline.toml` or interactive SSH box).
2. Install `muse-inference`, run `muse-inference pull glimmer_1_5`, and inspect:
   - Exact installed package source (`muse-inference`, Helion kernels, ExecuTorch runtime, DFlash-2 drafter config).
   - Which checkpoint / quantization format auto-selects on `sm_86` (`RTX 3090`), and exact peak VRAM at `128 / 2k / 16k / 64k` context.
3. Run the standardized harness (`scripts/bench_muse.py`, see [BENCHMARK_SPEC.md](BENCHMARK_SPEC.md)):
   - Measure **TTFT** (p50/p95) and **ITL** (p50/p95 + effective tok/s) with **DFlash-2 ON vs OFF**.
   - Measure **multi-turn agentic prefix reuse** (turn 1 cold vs turn 2–5 warm with 90% shared prefix).
4. Capture `torch.profiler` + `nsys` traces on both prefill (`2k` and `16k` tokens) and decode (`128` tokens):
   - Produce a breakdown table: `% memory-bandwidth achieved`, `% host/Python launch overhead`, `% GEMV/dequant`, `% KV-cache attention`, `% DFlash-2 draft + verify`.
   - **Decision gate:** Only optimize what actually dominates wall time in the trace.

### Phase 1 — Serving, Graph Capture & Prefix-Reuse Wins (High ROI, Low Risk)
- **TTFT:** Ensure persistent/radix **KV-cache prefix reuse** across OpenAI-compatible multi-turn requests; tune chunked prefill size; remove redundant tokenization, JSON/SSE serialization, or vision-encoder warmups on text-only turns.
- **ITL:** Capture **CUDA Graphs** across decode (and DFlash-2 draft+verify) steps to eliminate Python/kernel-launch bubbles across 30B's layer stack; verify zero unnecessary host-device `.item()` syncs per token.

### Phase 2 — DFlash-2 Speculative Decoding Optimization
- Instrument real **acceptance length** (`mean accepted tokens / step`) and **draft vs verify latency** across workloads (Python coding, tool JSON, prose, long context).
- Fix cases where DFlash-2 hurts latency on `RTX 3090` (e.g., adaptive draft length `K`, disabling/throttling drafter when acceptance drops, reducing drafter launch overhead, or optimizing verify attention over `K+1` tokens).

### Phase 3 — Helion / INT4 / 4-bit KV-Cache Kernel Optimization (`sm_86` / `sm_89`)
- Target the top 2–3 CUDA/Helion hotspots revealed by Phase 0 profiling:
  - `INT4` weight dequant + GEMV (register tiling, warp reduction, split-K tuning for `sm_86` shared memory / L2).
  - 4-bit KV-cache FlashDecoding / split-KV attention for `16k–128k` context (where KV read starts competing with weight read).
  - Fused RMSNorm / RoPE / SiLU-gate epilogues if significant in traces.
- Every kernel optimization must pass **exact numerical tolerance tests** against the baseline reference.

### Phase 4 — Cross-GPU Validation Ladder & Writeup
- Run the exact same `scripts/bench_muse.py` suite via `cloudrun` on **`RTX 3090` → `RTX 4090` → `RTX 5090`**.
- Verify output-quality parity (greedy token match rate, logprob/perplexity check, coding/tool-call sanity prompts).
- Document before/after TTFT, ITL, tok/s, VRAM, and clean upstreamable patches/PRs for `muse-inference`.

---

## Standing Operational Rules
- **NEVER use the local RTX 6000 Ada GPU** until RMA replacement is confirmed (`CUDA_VISIBLE_DEVICES=""` for all local commands).
- **Vast budget safety:** Every job TOML must set hard `max_spend` and `max_hours` caps; always verify `python3 -m cloudrun instances` is empty after any manual or automated run; respect the user's **`$20.00` Vast credit pause floor** (`~$73.74` balance as of setup).
- **Colab quota safety:** If ever using Colab, never pass `--keep` and always verify `colab sessions` is empty + `0.00/hr` afterward.
- **Benchmark discipline:** Always report fresh, verified numbers with exact GPU model, driver/CUDA version, context length, and DFlash-2 on/off state.
