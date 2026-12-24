# Frontier Optimization Research Synthesis (2025–2026) — Muse Glimmer 1.5 on 16 GB Consumer GPUs

**Date:** 2026-12-24
**Baseline Scorecard (Verified on RTX 5080, 16 GB, PCIe Gen5 x16, `workers/c13` + `glimmer15-f2-tree-sm120-v1`):**

| Context | Profile | Cold Prefill | Cached TTFT | Decode Speed | Needles |
|---|---|---:|---:|---:|---:|
| **32K–40K** | `fast-128k` (`d44`, `tree=64`) | `7.7s` | `0.55–1.1s` | `74–76 tok/s` | — |
| **128K** | `balanced-256k` (`18mlp`, gated 160K) | `48.2s` | `0.60s` | `83–120 tok/s` | `6/6` |
| **240K** | `balanced-256k` (`18mlp`, gated 160K) | `151.9s` | `1.06s` | `65–110 tok/s` | `6/6` |
| **480K** | `deep-512k` (`24mlp`, gated 160K) | `550.5s` (`9.2m`) | `1.96s` | `48–71 tok/s` | `6/6` |
| **512K** (`497K`) | `26mlp` gated 160K | `618.6s` (`10.3m`) | `2.25s` | `45–62 tok/s` | `6/6` |

## The Three Physical Walls Left

1. **Cold prefill wall (`2.5–10.3 min` at 240K–512K):** Quadratic global attention + ~940 PCIe passes of the 18–24 offloaded MLPs at `chunk=512`.
2. **PCIe weight-DMA wall (~60% of decode step time):** Streaming `3.8–5.1 GB/step` of offloaded MLP weights over PCIe Gen5 x16 (`~51–58 GB/s`).
3. **1M KV VRAM wall:** `512K` NVFP4 KV is already `~2.1 GB`; `1M` would be `~4.1 GB`, exceeding the remaining headroom on 16 GB even with 26 MLPs offloaded.

*(Rejected: **NVMe KV prefix cache** — writing 1–2 GB per session wears SSD TBW and only helps exact-prefix continuation. Host-RAM caching avoids SSD wear.)*

---

## Bucket 1 — Breaking Long-Context Prefill & Decode

| Technique | Paper / Venue | Core Mechanism | Fit for Glimmer 1.5 (16 GB + CUDA Graphs) |
|---|---|---|---|
| **XAttention** | `arXiv:2503.16428` (ICML 2025, MIT Han Lab) | Block-sparse prefill via **antidiagonal** block sums (catches both vertical & slash patterns in one cheap pass; up to `13.5×` prefill attention speedup at 256K). | **High.** Attacks the 2.5–10 min cold prefill wall on our 13 global layers with zero training. |
| **TidalDecode** | `arXiv:2410.05076` (ICLR 2025) | Exploits **layer-wise token persistence**: run full attention on 2–3 selection global layers, reuse their top-K indices on the rest. | **Very High.** Fits our hybrid global/sliding architecture and CUDA graphs cleanly (fixed-K!). |
| **MOIRA** | `arXiv:2610.04313` (2026) | Self-planning ragged sparse attention kernel (each block computes its own range from per-head attention-mass coverage $\gamma$) — stays **100% inside CUDA graphs** (`2.7×` TPOT at 128K). | **High.** Eliminates CPU planning overhead of Quest/FlashInfer; keeps `tree=64` fast past 160K. |
| **TurboQuant** + **PolarQuant** + **QJL** | `arXiv:2504.19874` (ICLR 2026), `arXiv:2502.02617` (NeurIPS 2025), `arXiv:2406.03482` | Random rotation + polar/scalar quantization + 1-bit unbiased QJL inner-product residual sketch. **~3 bits/value**, training-free, near-Shannon-optimal. | **High.** Cuts `512K` KV from `2.1 GB → ~1.35 GB`, letting `18mlp` handle 512K and **1M fit on 16 GB**. |
| **RetroInferV2** | `arXiv:2505.02922` (VLDB 2026, Microsoft) | Host-DRAM vector-indexed KV (`wave index`) + **GPU-side parallel CLOCK cache** with full CUDA graph capture. | **Medium-High.** Strong fallback if 1M+ KV must live in host RAM instead of VRAM. |
| **KVzip** | `arXiv:2505.23416` (2025) | Query-agnostic context-reconstruction KV eviction (`3–4×` reduction up to 1M tokens). | **Medium.** Useful follow-up after quantization if multi-turn coding accuracy holds. |

---

## Bucket 2 — Next-Gen Speculative Decoding

*(Note: our `workers/c13` best-first heap beam tree on DFlash-2 already implements the core **DDTree** (2026) algorithm.)*

| Technique | Paper / Venue | Core Mechanism | Fit for Glimmer 1.5 |
|---|---|---|---|
| **SAM-Decoding** | ACL 2025 | Dual **Suffix Automatons** (static prompt/repo + dynamic output + optional cross-request host-RAM pool) finding **exact longest suffix match in `O(1)`**. Up to `2.5–5.3×` lossless speedup. | **Immediate GO (Track 1: `workers/c14`).** Replaces 4-gram lookup (`K=15`) with exact suffix matching + `15`/`31` CUDA-graph-snapped proposals (`forward_16` / `forward_32`). Zero extra VRAM, all GPUs. |
| **SuffixDecoding** | NeurIPS 2025 (Snowflake Arctic Inference) | Suffix-tree / cross-request shared pool optimized for agentic SWE-bench / edit-loop repetition. | Complements SAM-Decoding via our optional `MUSE_OPT_SAM_SHARED_POOL=1` host-RAM pool. |
| **MagicDec / TriForce** | 2024–2025 | Adaptive speculation depth vs context length + hierarchical sparse-KV target drafting. | Validates our frontier-gated `workers/c13` crossover; motivates confidence-adaptive tree shape. |
| **On-Policy DFlash-2 Distillation** | Internal / DFlash | Fine-tune DFlash-2 on real long-context coding-agent traces (diffs, tool outputs, reasoning). | Multiplies `acc/step` on **all GPUs** (`5080`, `3090`, `4090`, `5090`). |

---

## Bucket 3 — Breaking the 16 GB PCIe Offload Wall

| Technique | Paper / Venue | Core Mechanism | Fit for Glimmer 1.5 |
|---|---|---|---|
| **GRIFFIN** | `arXiv:2402.19427` (2024/2025) | Training-free **sequence-level SwiGLU "flocking"**: select active ~50% MLP intermediate channels from prefill and stream only those columns during decode. | **Very High if accurate.** Cuts **PCIe DMA volume by ~2×** on our 18–24 offloaded MLPs with no token-level predictor! |
| **TEAL** | `arXiv:2408.14690` (ICLR 2025) | Training-free magnitude-based activation sparsity model-wide (`40–50%` sparsity, `1.53–1.8×` decode speedup, AWQ/RTN-compatible). | **High.** Fallback/comparison against GRIFFIN in our A100 probe. |
| **SubSpec** | `arXiv:2509.18344` (NeurIPS 2025) | Lossless, training-free **substitute speculative decoding**: keep low-bit substitutes of offloaded layers in VRAM (sharing resident layers + KV) to draft long chains with **0 PCIe DMA** (`9.1–12.5×` reported on offloaded 8–24 GB GPUs). | **Medium-High.** Needs ~1–2 GB extra VRAM for 2-bit MLP substitutes; worth exploring if DFlash-2 plateaus. |
| **SageAttention 3 / `flash-attn-4-sm120`** | 2025–2026 | Native SM120 `mma.sync` block-scaled FP4 attention (`scale_vec::1X`) with 99 KB shared-memory warp specialization instead of dequantizing NVFP4→BF16. | **High long-term.** Cuts global attention compute/bandwidth ~2× on RTX 5080/5090. |

---

## Bucket 4 — Making Glimmer 1.5 Smarter (Agentic Test-Time Scaling)

| Technique | Paper / Venue | Core Mechanism | Fit for Glimmer 1.5 |
|---|---|---|---|
| **SWE-Replay** | Jan 2026 | Branch parallel patch attempts directly from shared repo-exploration KV checkpoints instead of restarting trajectories. | Natural fit for our in-place session KV cache. |
| **RTV / PDR** | Meta, Apr 2026 | Recursive Tournament Voting (parallel) + Parallel-Distill-Refine (sequential summaries of failed rollouts); `+6.7%` on SWE-bench Verified. | Strong zero-retraining quality lever once SWE-bench baseline is ready. |
| **TEX** | Oct 2026 | Cross-execute $K$ candidate patches against $K$ generated tests ($K \times K$ matrix) for objective filtering (`86.4%` SWE-bench Verified with frontier models). | Best-in-class coding-agent accuracy lever for local execution sandboxes. |
| **Latent Recurrent Depth** | Geiping et al., NeurIPS 2025 | Loop middle blocks in latent space for implicit reasoning. | Lower near-term ROI without targeted training vs execution-verified TTS. |

---

## Prioritized Go/No-Go Execution Plan

1. **Track 1 (`workers/c14` — SAM-Decoding + Shared RAM Pool):** Build in CPU-only Docker, benchmark parity + 32K/128K/240K speedups vs `workers/c13` on Vast RTX 5080 (`exp-5080-c14-sam`).
2. **Track 2 (XAttention + TidalDecode/MOIRA SM120 Triton Microbench):** Measure real CUDA-graph kernel ms/layer on Vast RTX 5080 (`bench_sparse_attn_sm120.py`).
3. **Track 3 (Glimmer 1.5 A100 Accuracy/Sparsity Probes):** Measure real Glimmer 1.5 sensitivity on Vast A100 80 GB (`exp-a100-frontier-probes`) for:
   - **Probe 1:** GRIFFIN & TEAL SwiGLU sparsity (PPL, top-1 logit agreement, KL).
   - **Probe 2:** TidalDecode cross-layer top-K overlap & XAttention antidiagonal block mass retention on global layers.
   - **Probe 3:** TurboQuant 3-bit / 2.5-bit KV vs simulated NVFP4 (`block=16`) on global layers.
