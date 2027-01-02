# KVBits (`arXiv:2612.40502`) Engineering Evaluation & Go/No-Go Memo (`W584`)

**Date:** 2027-01-02  
**Release:** `smiddy v3.4.0` (`W582`)  
**Decision:** **NO-GO** on integrating or deriving from the full learned cross-layer KVBits codec (`hashgrid-labs/kvbits`) in `v3.4.0`; **GO** on clean-room RoPE pre-key mean removal (`arXiv:2612.40502` §2.1, tracked in `W583`) paired with multi-session Host-RAM KV prefix caching (`W585`).

---

## 1. Summary of `arXiv:2612.40502` / `hashgrid-labs/kvbits`

`KVBits` (*"The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache"*, Lucian Bicsi, 2026) compresses post-RoPE KV tensors across **all** transformer layers into a single shared `r = 4,096` odd-level `int4` vector per token (`2,048 B/token`), retaining `4` exact sink tokens and a `128`-token exact recent window in `bf16`.

Key architectural components verified from the paper (`arXiv:2612.40502`) and public repository (`hashgrid-labs/kvbits`):
1. **RoPE pre-key mean removal (§2.1):** Estimates per-head pre-RoPE mean $\mu_{\ell,h} = \frac{1}{N}\sum_t R_{p_t}^\top k_{t,\ell,h}$ on calibration text, subtracts $R_{p_t}\mu_{\ell,h}$ before quantization, and recovers $q^\top R_{p_t}\mu_{\ell,h}$ analytically during attention using trigonometric angle recurrence. **Zero training, `<100 KB` per model, no position-horizon lock.**
2. **Cross-layer whitening & cyclic sector sharding (§2.1–2.2):** Projects whitened $(k - R_{p_t}\mu, v)$ across all layers into a shared 2 KB code (`256` global + `1,280` cyclic local coordinates per layer) and attends directly in compressed space via folded FP16 matrices $(E_{f,\ell}, W_{K,\ell}, W_{V,\ell})$.
3. **Self-distilled KL healing (§2.3):** Trains the linear encoder/decoder with frozen LLM weights for 3,600 steps (3.9–6.4 h on a 24 GB L4 for 4B–8B; 2.3 h on a 96 GiB Blackwell for 32B) up to a target position horizon $S_{\mathrm{pos}}$ (`36,864` in published checkpoints).
4. **Published codecs:** Dense models only (`Qwen3-4B`: 453.8 MB, `Llama-3.1-8B-Instruct`: 403.4 MB, `Qwen3-32B`: 806.8 MB). No MoE, hybrid GDN/SWA, or 128K–256K codecs are published.

---

## 2. Quantitative Fit Against `smiddy`'s 4-Model Preset Fleet

All KV sizes below are exact calculations from each model's `config.json` / `KvLayerCache::estimate_bytes` (`kv_mode=2`, group-32 Q4 with FP16 scales):

| Preset | Attention Architecture | `smiddy` Q4 KV / tok | Q4 KV @ 32K | Q4 KV @ 128K | KVBits 2.05 KB @ 32K (+ fixed codec VRAM) | B=1 Break-Even Context |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`glimmer15`** | Hybrid SWA + global (16 global layers, NVFP4 KV) | ~12.8 KB (global) | ~410 MB | ~1.64 GB | ~66 MB + ~300–450 MB codec | ~30K–40K |
| **`qwen4`** | 30 GDN + **10 full-attn** (2 KVh, `D=256`) | **5.76 KB** | **184 MB** | **737 MB** | 66 MB + ~200–300 MB codec (+ GDN uncomp.) | **>55K** |
| **`gemma4`** | 25 SWA (`W=1024`) + **5 global** (2 KVh, `D=512`, `k_eq_v`) | **5.44 KB** (global) | **174 MB** (+~30 MB SWA) | **696 MB** | 66 MB + ~200–250 MB codec | **>55K** |
| **`qwen3-coder`** | **48 pure full-attn** (4 KVh, `D=128`) | **27.65 KB** | **885 MB** | **3.54 GB** | **66 MB** + **~600 MB** codec | **~24K** |

### Key Takeaways from the Fleet Table
- **3 of 4 presets (`glimmer15`, `qwen4`, `gemma4`) are hybrid architectures** where full-attention KV cache is already tiny under `smiddy` Q4 (`174–410 MB` at 32K). Adding a 200–450 MB resident codec actually **increases** VRAM below 30K–55K tokens at `B=1`.
- **`qwen3-coder` (48L pure full-attention)** is the only preset with large KV growth (`885 MB @ 32K`, `3.54 GB @ 128K`, `7.08 GB @ 256K`), where KVBits' 13.5× compression over Q4 (48× over BF16) is theoretically attractive for 128K–256K or high-batch serving.

---

## 3. Four Engineering Trade-Offs for Full KVBits in `smiddy`

1. **Fixed Codec VRAM & Bandwidth Tax on 16 GB Consumer Cards (`B=1`):**
   - On a 16 GB RTX 5080 running `qwen3-coder` (30B-A3B NVFP4 with MoE expert LRU offloading and ~500 MiB free headroom), a ~600 MB folded codec directly displaces ~600 MB of resident MoE experts from the GPU LRU cache, degrading every decode step.
   - Reading `(W_K, W_V)` adds ~300 MB/step of HBM traffic (`~0.31 ms/step` at 960 GB/s on RTX 5080), which amortizes well at `B >= 8..64` (datacenter batch serving) but hurts single-user `B=1` coding-agent decode latency below ~32K context.
2. **Per-Model, Per-Horizon Training Cost & Unproven MoE / Long-CoT Fidelity:**
   - Upstream only publishes dense codecs (`Qwen3-4B`, `Llama-3.1-8B-Instruct`, `Qwen3-32B`) at 32K (`S_pos = 36,864`). Every new model preset (and every context horizon extension $S_{\mathrm{pos}} \to 128\text{K}/256\text{K}$) requires 2.3–6.4 GPU-hours of self-distilled KL healing.
   - `arXiv:2612.40502` §6 explicitly lists MoE models and long chain-of-thought reasoning traces as unverified future work, and §5.2 confirms a sharp retrieval cliff below `int4` codes (`int2` increases 32K copy slips 5.7×).
3. **DFlash / Speculative Decoding Interaction:**
   - `smiddy`'s `qwen3-coder` reaches `178–299 tok/s` via `DFlash` block-16 speculative decoding (`M=16` verify batches), where exact per-layer attention fidelity directly governs draft acceptance rate.
4. **Host-RAM Multi-Session KV Prefix Caching (`W585`) Solves the Real Multi-Agent Bottleneck Today:**
   - For multi-agent coding workflows (main agent + subagents, parallel SWE-bench workers, IDE tab switching), the real bottleneck on 16–24 GB cards is **session-switch re-prefill** (2–18 s), not holding 64 simultaneous 32K sessions in VRAM.
   - Storing full Q4 KV + stateful (`GDN`/`PLE`/`QSA`/`SWA`) + drafter snapshots in a 4 GiB Host-RAM LRU pool (`W585`) holds 4–20 concurrent 32K sessions with **100% bit-for-bit exact parity**, **0 MB extra VRAM**, **0 training hours**, and **~15–40 ms PCIe restore** (50×–500× faster than re-prefill).

*(Note: Upstream `hashgrid-labs/kvbits` is published under `MITNC-1.0`; if we revisit a learned cross-layer codec later, we can evaluate upstream directly or do a clean-room implementation.)*

---

## 4. Decision & Re-Evaluation Triggers

| Technique | Decision | Rationale |
| :--- | :--- | :--- |
| **RoPE pre-key mean removal (`arXiv:2612.40502` §2.1)** | **GO (`W583`)** | Zero training, `<100 KB` sidecar, `<1 s` built-in GPU calibration, no horizon lock. Improves Q4 KV accuracy on outlier key channels across full-attention layers. |
| **GenericEngine Host-RAM multi-session LRU KV pool** | **GO (`W585`)** | Solves multi-agent session switching across `qwen4`, `gemma4`, `qwen3-coder` with 100% exact parity and 0 MB codec VRAM. |
| **Full learned 2 KB cross-layer KVBits codec** | **NO-GO for `v3.4.0`** | Negative VRAM/bandwidth trade-off at `B=1` on 16 GB hybrid/MoE fleet (3/4 presets already hybrid with 174–410 MB Q4 @ 32K); 2.3–6.4 h per-model/horizon KL healing with unproven MoE/CoT/DFlash fidelity. |

**When to re-evaluate a clean-room cross-layer KV codec:**
- If `smiddy` expands into **high-concurrency (`B >= 16`) server deployments** on 24–96 GB GPUs serving **pure full-attention models at 128K–256K** (where `3.5–7.1 GB/session` Q4 KV becomes the primary concurrency ceiling and the ~300 MB/step codec bandwidth amortizes across `B >= 16`).
