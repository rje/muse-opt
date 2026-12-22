# DFlash-2 Drafter Fine-Tuning Design (`muse-opt`)

Design document for adapting the public BF16 5-layer DFlash-2 speculative drafter
(`meta-models/Muse-Glimmer-1.5-30B-assistant`, Apache 2.0) on public coding datasets
to increase speculative acceptance length (`α`) with zero target quality loss.

> **Why this is the single highest-leverage multiplier left:**
> After Wave 1–4 kernel/runtime optimization, the draft forward pass is only **`~17%`**
> of each verify step (`2.70 ms` of `15.34 ms` on RTX 5090; `3.69 ms` of `21.98 ms` on RTX 4090).
> Because the target verifies every draft token losslessly, raising `α` at fixed `vstep`
> scales effective decode throughput roughly linearly by `(α_new + 1) / (α_old + 1)`
> (e.g., `α: 5 → 6` gives `+16.7%` to `+20%` tok/s with zero runtime overhead).

---

## 1. Exact Drafter Architecture & Hyperparameters

Verified from `/mnt/data/muse-opt/cache/assistant/config.json` and ExecuTorch (`3c0b0e2`)
`examples/models/muse-glimmer/{model/dflash_model.py,model/dflash2.py,loaders/dflash_loader.py}`:

| Property | Value | Notes |
|---|---|---|
| Architecture | `DFlash2DraftModel` (`qwen3` base) | Non-causal block diffusion (`is_causal: false`, `use_cache: false`) |
| Layers | `5` | All `sliding_attention`, symmetric window `\|q_pos - k_pos\| < 2048` |
| Hidden / FFN dim | `6656` / `19968` | SwiGLU MLP, `bias=False` on all linears |
| Attention heads | `32 Q / 8 KV` (`head_dim=128`) | GQA 4:1 (`q_dim=4096`, `kv_dim=1024`), `q_norm`/`k_norm` `RMSNorm(128, 1e-5)` |
| RoPE | `rope_theta=500000.0`, half-split (`rotate_half`) | NEOX layout (unlike target's interleaved layout; no rotary row reorder) |
| Norms | Standard `RMSNorm(6656, 1e-5)` | Loaded directly (no target `w + 1` shift) |
| Block size | `16` | 1 anchor token + 15 proposal slots (`mask_token_id=201818`, `h[:, 1:]`) |
| Target layer taps | HF `[1, 13, 25, 37, 49]` | **Indexing trap:** 0-indexed HF outputs; ExecuTorch shifts `+1` to `[2, 14, 26, 38, 50]` inputs |
| `fc` fusion projection | `Linear(33280, 6656, bias=False)` + `hidden_norm` | Concatenates 5 tapped target hidden states (`5 × 6656`) |
| `DFlashGroupedConv` | `taps=2`, `group_size=16` (`416` groups), 2/layer | `attention_conv` + `mlp_conv`, causal left-zero-padded within 16-token block; BF16 |
| `CandidateSelector` | `rank=256`, `top_k=16`, `vocab_size=202048` | Two `202048 × 256` codebooks + `Linear(6656, 256)`; adds pairwise transition scores to unary logits |
| Shared weights | `embed_tokens`, `lm_head` (`202048 × 6656`) | **Not owned by draft** (`tie_word_embeddings: false`); shared frozen from target |
| License / Cutoff | Apache 2.0 / `2026-02-28` | Released by Meta Superintelligence Labs |

---

## 2. Exact Parameter Count Breakdown

| Component | Count | Params | Size (BF16) | Quantized in Export? |
|---|---:|---:|---:|---|
| `fc` (`33280 × 6656`) | 1 | `221,511,680` | `443.0 MB` | Yes (4-bit) |
| `hidden_norm` + final `norm` | 2 | `13,312` | `0.03 MB` | No (BF16) |
| Per-layer `self_attn` (`q/o: 6656×4096`, `k/v: 6656×1024`, norms) | 5 | `68,157,696 / L` | `136.3 MB / L` | Linears yes |
| Per-layer `mlp` (`gate/up/down: 6656×19968`) | 5 | `398,721,024 / L` | `797.4 MB / L` | Yes (4-bit) |
| Per-layer `2 × DFlashGroupedConv` (`base_kernel` + `kernel_projection`) | 5 | `44,408,832 / L` | `88.8 MB / L` | No (BF16) |
| Per-layer norms (`input_layernorm`, `post_attention_layernorm`) | 5 | `13,312 / L` | `0.03 MB / L` | No (BF16) |
| **All 5 decoder layers** | 5 | **`2,445,482,240`** | **`4,891.0 MB`** | — |
| `CandidateSelector` (2 codebooks + `hidden_projection`) | 1 | `105,152,512` | `210.3 MB` | No (BF16) |
| **Total draft-owned (trainable)** | — | **`2,772,159,744` (`2.772B`)** | **`5.544 GB`** | `36` linears Q4, rest BF16 |
| Frozen shared `embed_tokens` + `lm_head` | 2 | `2,689,662,976` (`2.690B`) | `5.379 GB` | Shared from target |

**Exported draft artifact sizes (36 quantized linears + BF16 conv/selector/norms):**
- **INT4 `gs=256` (`fq4_w4a16` for 3090/4090):** `1.750 GB`
- **NVFP4 `gs=16` (`W4A16_NVFP4` for 5090):** `1.870 GB`

---

## 3. Public Datasets & Leakage-Free Evaluation Split

All datasets are public on HuggingFace (verified HTTP 200):

| Dataset | Role | Notes |
|---|---|---|
| `SWE-bench/SWE-smith` | Train | Large real-repo Python/multi-lang SWE agent trajectories & edits |
| `bigcode/commitpackft` | Train | Clean commit-message → code-diff pairs across languages |
| `princeton-nlp/SWE-bench_Lite` | **Held-out eval only** | Strict zero-overlap repo/task check before training |
| `scripts/bench_coding_agent.py` | **E2E runtime eval** | 6-turn prefix-cached growing repo session (`16k→23k`, `32k→40k`) |

**Key on-policy vs off-policy decision:**
Speculative decoding only accepts tokens that match the **deployed quantized target**
(`Muse-Glimmer-1.5-30B-NVFP4` or `INT4`). Training with **pure ground-truth CE** on off-policy
human diffs can shift the drafter away from the target's exact phrasing/formatting/CoT style.
**Recommended recipe (Phase 1 → Phase 2):**
1. **On-policy trajectory collection (preferred):** Prompt the **deployed quantized target**
   on `SWE-smith` + `commitpackft` prompts (including multi-turn edits + `<think>` reasoning),
   collecting target-generated responses and target top-`K` (`K=64`) soft logits (`384 B/tok`,
   **`3.84 GB / 10M tokens`**).
2. **Optional mix:** Blend 70–85% on-policy target trajectories with 15–30% raw coding diffs
   for rare identifier diversity.

---

## 4. Training Formulation & Losses

*(Note: ExecuTorch contains inference/export code only — zero training code. Below is the
proposed DFlash-2 training formulation matching `dflash_model.py` and `dflash2.py` exactly.)*

### Forward Pass Structure
- Context tokens `[0..n_ctx-1]` pass through the **frozen quantized target** to produce
  tapped hidden states `target_hidden [B, n_ctx, 5×6656]` (ExecuTorch layers `[2,14,26,38,50]`
  inputs = HF `[1,13,25,37,49]` outputs).
- Sample `M` disjoint 16-token anchor blocks per sequence:
  `draft_tokens = [y_{t0}, MASK, ..., MASK]` (`MASK = 201818`).
- Run `ctx = hidden_norm(fc(target_hidden))` once per context; share `k_ctx, v_ctx` across
  blocks using a non-causal sliding-window mask (`|q_pos - k_pos| < 2048`).
- Compute `h_prop = norm(x)[:, 1:]` (`[B, 15, 6656]`) and unary logits
  `logits = lm_head(h_prop).float()`.

### Proposed Losses
1. **Unary Block-Diffusion Distillation / CE (positions `1..15`):**
   - Primary: `L_unary = sum_{l=1..15} w_l * KL(p_target(·|y_{<t0+l}) || softmax(logits[:, l]))`
     (computed over target top-`K=64` + residual tail mass, avoiding full-vocab teacher storage).
   - Fallback (offline without soft logits): hard cross-entropy `CE(logits[:, l], y_{t0+l})`.
   - Position decay weighting `w_l = γ^{l-1}` (e.g. `γ = 0.90–0.95`): earlier draft slots
     dominate expected acceptance length because a miss at slot `l` rejects slots `l+1..15`.
2. **`CandidateSelector` Pairwise Conditional Loss:**
   - Recall `_draft_output` scores:
     ```python
     scores[b, l, p, c] = unary[b, l, c] + <pred_emb(p) * h_proj[b, l], succ_emb(c)>
     ```
   - Teacher-force predecessor `p = y_{t0+l-1}` and compute conditional CE over the
     `top_k=16` unary candidates (injecting `y_{t0+l}` if outside top-16, or sampling
     negatives from top-64 so the codebooks also push down near-miss competitors):
     `L_pair = CE(scores[b, l, p, :], target_idx)`.
   - Total loss: `L = L_unary + λ_pair * L_pair` (sweep `λ_pair ∈ {0.25, 0.5, 1.0}`).

### Sampling Interaction Warning
From the model README, recommended decoding uses `temperature=1.0, top_p=0.95, top_k=64`.
In ExecuTorch, `dflash2_sample` + `verify_owners_gumbel` only couples when `top_k=0, top_p=1.0`;
otherwise runtime falls back to rejection sampling. Fine-tuning with **temperature-matched KL**
improves acceptance in *both* greedy (`T=0`) and sampled modes.

---

## 5. Storage Trap, VRAM, Compute & Cost Estimates

### A. Storage Trap — Do NOT Cache Raw Tapped Hidden States at Scale
- `5 × 6656 × 2 B (BF16) = 66,560 B/tok`
- `1M tokens = 66.6 GB` | `10M tokens = 665.6 GB` | `50M tokens = 3.33 TB`
- **Mitigation:** Run **online quantized target forward** (text-only `~27.8B` at 4-bit ≈ `14–18 GB`
  VRAM) on a single 80 GB GPU (H100/A100), keeping only compact tokenized trajectories + optional
  top-64 teacher logits (`3.84 GB / 10M tokens`) on disk.

### B. Static VRAM Breakdown (BF16 Base + Frozen Shared `embed_tokens` & `lm_head`)
Constants: `N_draft = 2.772B`, `N_shared = 2.690B` (`5.010 GiB` BF16).

| Mode | Trainable Params | Static VRAM (excl. target & acts) | Fits alongside 17 GB quantized target? |
|---|---:|---:|---|
| **Full FT** (FP32-master AdamW, `16 B/p`) | `2.772B` | `46.32 GiB` | **80 GB H100/A100 only** |
| **Full FT** (8-bit AdamW, no master, `6 B/p`) | `2.772B` | `20.50 GiB` | 80 GB (tight on 48 GB) |
| **LoRA `r=64` (36 linears) + full BF16 Conv & Selector** | `256.09M` | **`13.59 GiB`** | **Yes — 48 GB or 80 GB** (24 GB w/ offline taps) |
| **LoRA `r=32` (36 linears) only** | `19.96M` | `10.47 GiB` | Yes |

### C. Compute FLOPs & Wall-Time (10M Trained Query Tokens)
- Draft train step: `6 * 2.772B = 16.63 GFLOPs/tok` + frozen `lm_head` fwd+dL/dh bwd
  `4 * 6656 * 202048 = 5.38 GFLOPs/tok` = **`22.01 GFLOPs/tok`** (`220.1 PFLOPs / 10M tok`).
- Online target teacher forward (`~27.8B` text-only): `2 * 27.8B = 55.6 GFLOPs/tok`
  (`556 PFLOPs / 10M tok`; amortized when sampling multiple blocks per context).

| GPU | Est. Draft Train (10M tok, cached) | Est. Online Target Fwd (10M tok) | Est. Total (10M tok online) | Rough Vast Cost |
|---|---:|---:|---:|---:|
| **H100 SXM** (~350 TFLOPs eff) | `10.6 min` | `26.5 min` | **`~37 min`** | **`~$1.50–$2.50`** |
| **RTX 5090** (~126 TFLOPs eff) | `29.2 min` | *(needs offline taps)* | — | — |
| **RTX 4090** (~99 TFLOPs eff) | `37.1 min` | *(needs offline taps)* | — | — |

### D. Re-Quantization & ExecuTorch Export Path
ExecuTorch's `_quantize_ptq.py` is target-only, so we need a small packer script per format:

1. **QAT / Fake-Quant Note:** Official Meta INT4 and NVFP4 assistants were QAT-trained (`W4A16`).
   Naive PTQ after BF16 fine-tuning may lose `0.1–0.5` accepted tokens/step. Start with a
   **fake-quantized straight-through estimator (STE)** pass (or measure PTQ delta first!) using:
   - `fq4_w4a16` (`gs=256`): `((q + offset) * scale)`
   - `W4A16_NVFP4` (`gs=16`): `e2m1 * (weight_scale * weight_scale_2)`
2. **INT4 export (`sm_86` RTX 3090 / `sm_89` RTX 4090):**
   - Emit `weight_packed [N, K//2] U8`, `weight_scale [N, K//256] F16`, `weight_offset [N, K//256] F16`
     for all 36 quantized linears; keep 11 conv/selector linears + norms + codebooks BF16.
   - Run `export_dflash` via `scripts/patch_executorch_export_d1.py` (`MUSE_OPT_DRAFT_QUANT=fq4_w4a16`).
   - Measured export cost: L40S `26.5 min ($0.44)`, A40 `46.8 min ($0.59)`.
3. **NVFP4 export (`sm_120` RTX 5090):**
   - Emit `weight [N, K//2] U8`, `weight_scale [N, K//16] F8_E4M3`, `weight_scale_2 () F32`.
   - **Invariant:** `weight_scale_2` must match identically within each `(q, k, v)` and `(gate, up)` group
     (`_MODELOPT_SHARED_SCALES`); `exclude_modules` must list the exact 11 BF16 linears; no `input_scale`.
   - **Critical flag:** always pass **`--kv-cache-dtype nvfp4`** (omitting it falls back to BF16 KV).
   - Measured export cost: RTX 5090 `21.5 min ($0.38–$0.39)`.

---

## 6. Recommended Phased Experiment Plan

1. **Pilot (`~$2–$3` total, 1× H100 80 GB):** Collect `2M` on-policy coding-agent tokens from
   `Muse-Glimmer-1.5-30B-NVFP4` on `SWE-smith` (holding out all `SWE-bench_Lite` repos).
   Fine-tune **LoRA `r=64` + BF16 Conv/Selector** (`256M` trainable params), compare PTQ vs STE
   fake-quant delta directly on held-out `SWE-bench_Lite` greedy/sampled acceptance length `α`.
2. **Gate:** Proceed to full `10–20M` token run only if pilot improves held-out coding `α` by
   **`>= +0.5` tokens/step** (`~+8–10%` decode speed) with **zero regression** on GSM8K (`>= 96%`)
   and non-coding/general reasoning `α` (`<= 3%` drop).
3. **Publish:** Release adapter / merged QAT weights + packer script under Apache 2.0 so any
   `Muse-Glimmer-1.5` user on 3090/4090/5090 gets the higher acceptance rate.
