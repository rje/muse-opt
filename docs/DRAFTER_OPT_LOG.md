# Drafter & Speculation Optimization Log (`muse-opt`)

Systematic **thesis → measure → keep/reject** campaign optimizing the DFlash-2 drafter, `_w4a16_permute` / W4A16 drafter kernels, `draft ↔ target` runtime handoff, and speculative decoding strategy across Blackwell (`sm_120`: RTX 5080/5090) and Ampere/Ada (`sm_86`/`sm_89`: RTX 3090/4090).

- **Out of scope:** Host-RAM / NVMe "Repo-Spine" KV snapshots (explicitly excluded by user).
- **Guardrails:** Local RTX 6000 Ada untouched (`CUDA_VISIBLE_DEVICES=""`), Vast credit floor `$20.00`, campaign cap `$12.00`, `0` running Vast instances after every run.

---

## 1. Verified Baseline (`nsys` Decode-Only SQLite Traces)

| GPU / Trace | Decode Wall | GPU Busy | Inter-Graph Gap | Target Graph | Draft Graph | Key Bottlenecks |
|---|---:|---:|---:|---:|---:|---|
| **RTX 5090** (`exp-5090-l2-ab`, `c3`, NVFP4) | `4,881.5 ms` | **97.5%** | `1.0%` (`48.5 ms`) | `80.8%` (`3,943.3 ms`) | `16.6%` (`810.3 ms`, `4.85 ms/step`) | `_w4a16_permute` = **69.8% of Draft (`565 ms`) + 22.8% of Target (`897 ms`) = 30.0% of total decode**! Unfused `gate/up` (`127.6 µs × 10 = 1.28 ms/step`), `lm_head` (`1.14 ms/step`, `37%` BW), `fc` (`238 µs`, `29%` BW), `DFlashGroupedConv` (`379 µs/step` = `7.8%` of Draft). |
| **RTX 4090** (`exp-4090-b2-v6`, `sm_89` v6) | `4,047.9 ms` | **91.7%** | `8.1%` (`329.4 ms`) | `71.8%` (`2,904.7 ms`) | `20.0%` (`808.2 ms`, `5.15 ms/step`) | `draft.fc` fell back to `_dequant_matmul` (`615 µs` dequant + `515 µs` `mm` = **`1.13 ms/step`, 22% of Draft!**); unfused `gate/up` (`1.16 ms/step`); `8×` redundant `scale_code=1, zero_code=1` metadata loads; `1.326 ms` `cudaGraphLaunch` gap (`draft→target`). |
| **RTX 3090** (`exp-3090-b2-v6`, `sm_86` v6) | `5,510.8 ms` | **90.6%** | `9.3%` (`514.3 ms`) | `67.8%` (`3,736.7 ms`) | `22.8%` (`1,257.2 ms`, `7.48 ms/step`) | Same `draft.fc` fallback (`~1.21 ms/step`), unfused `gate/up`, redundant `uint8` codes, `2.20 ms` `draft→target` gap. |

### Phase 0 Root-Cause Discoveries (0 GPU cost)
1. **Why `draft.fc` (`Linear(33280, 6656)`) fell back on 3090/4090:**
   - `quantize_op_dispatch/int4_dispatch.py` dispatches `CudaCoalescedInt4Tensor` to `INT4_QUANTIZED_GEMM`, whose `_unsupported_reason` checks `check_rows(M, bucket)` with `bucket <= 64`.
   - `draft_forward` passes `target_hidden` with a dynamic `M` (`1..4096`) not statically bounded `<= 64`, so `select_bucket(...)` returns `None` even when steady decode runs `M=16`!
   - `_dequant_matmul` materializes `33280 × 6656 × 2 = 443 MB` of BF16 weights into HBM/GDDR6X and reads it right back (`997 MB` total traffic vs `111 MB` INT4 = **`9×` wasted BW**!).
2. **Why Blackwell `_w4a16_permute` runs at only `30–47%` of GDDR7 BW:**
   - `backends/cuda/triton/kernels/nvfp4_small_m_gemm.py` decodes E2M1 using a ~24-instruction inline PTX software `prmt.b32` + `lop3.b32` + `fma.rn.bf16x2` sequence (`_E2M1_BF16` / `_E2M1_POW2_BF16`) instead of Blackwell's hardware `cvt.rn.f16x2.e2m1x2` instruction.
   - `DFlashMLP` calls `gate_proj` and `up_proj` separately (unfused), `SPLIT_K > 1` writes FP32 partials + separate `_reduce_partials` kernel launches.
3. **Runtime handoff (`cuda_backend.cpp` + `cuda_dflash_executor.cpp`):**
   - `is_static_dflash2_draft_shape()` strictly requires `s0 == [1,16], s2 == [32], s4 == [15]`, so **Thesis S2 (`proposal_rows < 15`) would break draft CUDA graph capture** unless `s4` stays `[15]`.
   - Every `cudaGraphLaunch` in `cuda_backend.cpp` executes D2D input copy → `cudaGraphLaunch` (with `cudaGraphInstantiateFlagAutoFreeOnLaunch`) → D2D output copy → `cudaStreamSynchronize`.
   - Then `draft_forward` returns to `cuda_dflash_executor.cpp`, which executes `dflash2_sample_argmax` / `dflash2_sample` as a separate `module().execute(...)` + `copy_host` (`cudaStreamSynchronize` again!). Same for `verify()` → `verify_argmax` → `copy_host`.
   - `speculate()` also calls `DeviceRows::shrink(block_ + 1, ...)` on every steady step.

---

## 2. Thesis Ledger

| ID | Arch | Thesis | Status | Measured Result | Decision |
|---|---|---|---|---|---|
| K1a | `sm_120` | Replace software PRMT decode in `_w4a16_permute` with Blackwell native `cvt.rn.f16x2.e2m1x2` | **Done (Wave 1A-v2 + Wave 3B 5090)** | Micro: `1.10–2.01×` across all 12 shapes (`cos=0.999997`). E2E 5090 (`exp-5090-d1-v1`, same-host BG vs stock): **GSM8K `98.0%` (`49/50`)**; mixed step time (`short -2.6%`, `32k -4.6% 267.6 tok/s`, `reasoning +6.2%`, `med_code +4.2%`). Two root causes found: (1) `d1` omitted `--kv-cache-dtype` (`512` vs stock `420` B/tok/layer KV), (2) full-speed 5090 Draft is already **`2.70 ms` (`17%`)** vs Target `12.66 ms` (`78%`) + sync gap **`0.85 ms` (`5%`)**. | **Mixed/HOLD on 5090 (keep `d1` artifact; prioritize R2 async gap + KV dtype fix)** |
| K1b | `sm_120` | Fused NVFP4 W4A16 `gate_up` + SwiGLU kernel for `DFlashMLP` | **Done (Wave 1A-v2 + Wave 3B 5090)** | Micro: **`112.7 µs` (`1,327 GB/s`, `74.1%` peak)**. E2E `d1_sm120_decode.sqlite`: **`795x`, `119.5 µs` avg (`1,252 GB/s`)** — 5/5 layers fused cleanly! Bundled in `glimmer15-d1-sm120-v1` (`GSM8K 98.0%`). | **KEEP kernel (`_nvfp4_bf16_gate_up_kernel`)** |
| K1c | `sm_120` | Block-scaled NVFP4/MXFP8 activation precision gate on 5-layer DFlash-2 draft | **Done (Wave 1A-v2)** | `nvfp4_5layer`: `cos=0.9929, rel=0.119` (**FAIL `<0.995`**). `mxfp8_5layer`: **`cos=0.9994 (norm) / 0.9996 (outlier), rel=0.028–0.035` (PASS!)** | **REJECT W4A4; keep MXFP8 as Wave 4 candidate** |
| K1d | `sm_120` | Verify `LD_PRELOAD` interception of `_w4a16_permute` on stock `cuda-nvfp4-text` (vs re-export) | Pending (Wave 1A) | — | — |
| K2 | `sm_86`/`sm_89` | Eliminate `draft.fc` (`K=33280`) `_dequant_matmul` fallback (`1.13 ms/step` → fused W4A16) | **Done (Wave 1B-v2 + Wave 3A RTX 4090)** | Micro: **`1,130 → 187.4 µs` (`6.03×`)**. E2E 4090 (`exp-4090-d1-v7`): **`vstep -1.18 to -2.10 ms/step (-5.6% to -8.3%)` across all 5 cases!** `reasoning_cold 238.5→254.4 (+6.7%)`, `med_code 156.5→166.6 (+6.4%)`, `16k 183.0→195.5 (+6.8%)`, `32k 166.4→182.1 (+9.4%)`; **GSM8K `98.0%` (`49/50`)** | **KEEP (`glimmer15-d1-sm89-v7` new 4090 champion!)** |
| K3 | `sm_86`/`sm_89` | Dedicated `fractional_q4` (`gs=256`) W4A16 + fused `gate_up` SwiGLU (no 8× redundant uint8 codes) | **Done (Wave 1B-v2 + Wave 3A RTX 4090)** | Micro: `gate+up` fused **`217.1 µs` (`631.4 GB/s`)** vs ET `255.0 µs`; `down` **`120.8 µs`** (`+19.5%`). E2E 4090 bundled in `glimmer15-d1-sm89-v7` above (`GSM8K 98.0%`, `vstep 21.27→19.69 ms` reasoning, `23.61→21.78 ms` 16k, `25.27→23.17 ms` 32k). Naive CUDA FP32-FMA **rejected** (`158 GB/s`). | **KEEP `tr_fq4_fp32` + fused `gate_up`; REJECT CUDA FP32-FMA** |
| K4 | `sm_86`/`sm_89` | Surgical mixed-precision W4A8 check (`mlp_only_w4a8`, `lm_head_only_w4a8`) on real assistant weights | Pending (Wave 1B) | — | — |
| R1 | All (esp. 3090/4090) | Eliminate `draft ↔ target` host idle gap (pinned H2D/D2H, stop per-step `shrink()`, skip ptr attr check, test `NO_GRAPH_AUTOFREE`) | **Done (Wave 2-v1/v2)** | `NO_GRAPH_AUTOFREE=1` broke replay (`invalid argument`, required by CUDA async pool nodes). `SKIP_PTR_ATTR_CHECK` + `NO_PER_STEP_SHRINK` + `PINNED_IO` were **flat within noise** (`vstep` `21.68→21.80`, `21.51→21.37`, `22.63→22.57 ms`, `code_edit` `442.6→415.3`). | **REJECT as defaults** (keep opt-in) |
| R2 | All | Async CUDA graph replay (`workers/c9`, `MUSE_OPT_ASYNC_GRAPH_EXEC=1`: skip redundant trailing `cudaStreamSynchronize` in `cuda_backend.cpp`) | **Done (Wave 4A RTX 4090)** | **100% bit-exact SHA-256** (`524ffac8cf65c8b7` / `c37260d4ae2055e3`, `462.2/480.5 → 463.9/481.9 tok/s`). `r2_on_decode.sqlite`: Draft **`5.15→3.69 ms (-28.3%)`**, inter-graph gap **`329.4→258.4 ms (-21.5%, -0.48 ms/step)`**, GPU-busy **`91.7→93.4%`**; `reasoning_cold` `20.01→17.72 ms` (**`231.4→248.9 tok/s +7.6%`**), `16k` `22.15→19.85 ms (-10.4%)`. | **KEEP (`workers/c9`)** |
| S1 | All | Extended Prompt-Lookup (`K=31` into `M=32` verify bucket, bit-exact) | **Done (Wave 2-v2)** | **100% bit-exact SHA-256** (`40c45b13a262ae96` / `fd807a5ac81194b1`). On 4090 `code_edit`: `p31` (`368.3/361.9`) beat `p15` (`335.8/329.3`, **`+9.8%`**), **but** `c8_control` (`PROMPT_LOOKUP=0`, **`442.6/427.5`**) beat both because skipping draft accumulates `>16` hidden rows and breaks static draft CUDA graph! | **REJECT `PROMPT_LOOKUP=1` on full-VRAM 4090; keep `K=31` opt-in for 16 GB 5080** |
| S2 | All | Adaptive `proposal_rows` controller (note: Phase 0 found `s4==[15]` graph constraint!) | Blocked/Audit | Requires keeping static graph shape `s4==[15]` | Re-check in Wave 2 |
| S3 | All | High-confidence chained 2-block draft → `M=32` single verify | **Rejected (arch + math)** | DFlash-2 conditions on verified target hidden states `[2,14,26,38,50]`, which do not exist for unverified block-1 tokens. Even ignoring hidden-state loss, 2-block step cost (`+28.6%` on 5090) exceeds expected extra accepted tokens (`+18.8%` even at `acc=8.5`). | **REJECT** |
| W4-conv | All | `DFlashGroupedConv.kernel_projection` (`1664×6656` BF16, 10×/step = `221 MB`) | **Done (Wave 4B + Wave 5C 5090)** | Micro (4090): `INT8 W8A16 sk4` `24.58 µs` (`-174 µs/step`, `-110 MB`, `cos=0.999917–0.999948`). **E2E 5090 (`exp-5090-f1-v3b`):** `185.9 →` **`102.7 µs/step (-44.8%, -83.2 µs/step)`**, `-110 MB` `.ptd` (`16.4→16.3 GB`). | **KEEP (`patch_executorch_int8_conv.py`, default in `f1-v3`)** |
| F1 (`sm_89`) | `sm_86`/`sm_89` | Single-pass `res_rmsnorm_int8_act_quant` (`BK=8192`) + F1b `BK=8192` cap in `int8_act_quant.py` | **Done (Wave 5B + 5C `exp-4090-f1-v8`)** | Micro: `9.216→6.272 µs` (`-306 µs/step` across 104 sites; `no_res` exact `8.192→6.144 µs`; F1b `K=19968` `9.216→8.192 µs`). Same-host CZ 4090 (`v7+c9`→`f1-v8+c9`): **5/5 faster `vstep` (`-0.1% to -4.1%`) & decode (`+0.3% to +46.4%`)**, **GSM8K `98.0%`**. `nsys`: `_int8_act_quant` dropped `211.4→160.2/s`, but total launches stayed flat (`1,234.9→1,239.2/s`) because `post_attn_norm` (`5.0 µs`) stayed outside custom op. *(Note: CZ host ran ~1.9× slower clocks than IT/NJ hosts.)* | **Superseded by `f2-v9`** |
| F2 (`sm_89`) | `sm_89` | Fold `post_attn_norm` into 1-pass `postnorm_res_rmsnorm_int8_act_quant` + bundle `W4-conv` (`glimmer15-f2-sm89-v9`) | **Done (Wave 6A `exp-4090-f2-v9`)** | **GSM8K `100.0%` (`50/50`)**, `.ptd` **`16,007,363,712 B` (`-110.7 MB`)**, `nsys`: `post_attn_norm` (`52/s`) **100% gone**, `_fused_postnorm_res_rmsnorm_int8_quant_1pass` `52.0/s` (`3.95 µs/k`), `_w8a16_conv_mm_kernel` `10.0/s` (`13.90 µs/k`), decode launches **`1,234.2 → 1,188.8/step (-45.4/step, -3.7%)`**. Full-clock 4090 `vstep` vs `v7_c9`: `short -1.0%`, `16k -4.0%`, `32k -0.9%`, `agent -0.7%` (`21.36→21.20 ms`, T1/T2/T4/T5/T6 faster; wall `+4.6%` from T3 `acc=11.25` vs `6.61`). Cold prefill TTFT drifted **`+3.1% to +6.4%`** (`bench` 3/3 runs; `nsys` `16k` `3,387 ms` = `+1.9%`). | **Keep `d1-sm89-v7` conservative default** (log `f2-v9` as verified `-110.7 MB` / `100%` GSM8K artifact) |
| F1b (`sm_120`) | `sm_120` | Self-contained 1-pass `res_rmsnorm_nvfp4_quant` + `gate_up_prequant` (`M <= 64`, **100% bit-exact**) | **Done (Wave 5B + 5C `exp-5090-f1-v3b`)** | Micro: `8.192→6.144 µs` (**`q_eq=1.0, s_eq=1.0, g_max=0.0`**). **E2E 5090 `nsys`:** `triton_red_fused_11`+`_fused_activation` **`463.1 → 224.6 µs/step (-238.5 µs/step, -51.5%!)`**, **bit-exact**! | **KEEP (bundled in `f1-v3` & `f2-v4`)** |
| F2 (`sm_120`) | `sm_120` | Fuse `qko_proj (8448)` + `v_proj (256)` → `qkv_proj (8704)` in `checkpoint_loader.py` (`sm_86`/`sm_89` already fused!) | **Done (Wave 5B + 5C `exp-5090-f1-v3b`)** | Micro: `59.392→53.248 µs` (`-319.5 µs/step`). **E2E 5090 `nsys`:** **`v_proj g=(8,8)` 100% GONE**, total launches/step **`1,276.4 → 1,078.6 (-197.8, -15.5%!)`**, **`allocated_bytes=44728320`** exact KV match, **GSM8K `98.0%`**. *Autotuner catch:* `f1-v3` drifted to `sk=1, BN=32` on `qkv_proj`/`o_proj` (`+749 µs/step`). | **Superseded by `f2-v4`** |
| F2-v4 (`sm_120`) | `sm_120` | Pin `split_k=2, BN=64` (`qkv_proj`) & `split_k=4, BN=64` (`o_proj`) + fold `post_attn_norm` into 1-pass `postnorm_res_rmsnorm_nvfp4_quant` (`glimmer15-f2-sm120-v4`) | **Done (Wave 6A `exp-5090-f2-v4`)** | **GSM8K `98.0%` (`49/50`)**, **`allocated_bytes=44728320`** exact KV match, zero prefill regression (`short -1.2%`, `reasoning -1.0%`, `16k +0.9%`, `32k +0.6%`, cached Turn-2+ **`-4.2%`**). `nsys` (`f2_v4_c9_decode.sqlite`, `n=121`): `qkv_proj` **`g=(136,2) 28.12 µs (-316.1 µs/s net)`**, `o_proj` **`g=(104,4) 15.61 µs (-292.5 µs/s net)`**, `postnorm` **`52.0/s 2.92 µs (-74.2 µs/s, post_attn_norm gone)`** → **`-682.8 µs/s` net**; decode launches **`1,078.4 → 1,130.5/s`** (exact `+52`: `+104` `_reduce_partials` − `52` `post_attn_norm`), GPU decode **`16.42 → 15.22 ms/s (-7.3%)`**. Same-host `vstep`: agent **`15.82 → 15.60 ms (-1.4%)`**, `short -1.4%`, `med_code -0.2%`, `32k -0.3%`, `reasoning +0.4%`, `16k +2.6%`; agent wall **`17.50 → 14.27 s (-18.5%)`** *(caveat: T3 `acc=12.8` vs `3.29`, T2 `acc=4.97` vs `10.45`)*. | **KEEP (`glimmer15-f2-sm120-v4` new 5090 champion!)** |
| F2b (`sm_120`) | `sm_120` | Eliminate `_reduce_partials` via `sk=1` or `atomicAdd` | **Done (Wave 5B)** | `sk=1` was **2× slower** (`114.7 vs 53.2 µs` at `qkv`); `atomicAdd` tied `reduce` (`53.248 µs`) and is non-deterministic. | **REJECT** (keep deterministic `_reduce_partials`) |
| F3 | All | Generalized draft `lm_head` vocab shortlist (`analyze_vocab_shortlist.py` + indexed-row microbench) | **Done (Wave 5A + 5B)** | BPE ID `< 65,536`: **`92.9%` static / `96.8%` `+prompt`** (**FAIL `< 98.5%`**, multilingual-interleaved 200k vocab!). Pure ASCII-first `123,065`: **`99.87%` static / `99.99%` `+prompt`**, **91–94% seq BW (`exact=1.0`)** on 4090 (`534.5 vs 819.2 µs`) & 5090 (`1,327 vs 2,046 µs`), **but `55.5%` on multilingual**. | **REJECT as default** (opt-in English/code thesis only) |
| Track 2 | All | Fine-tune 5-layer DFlash-2 drafter (`2.772B` params) on public coding datasets | **Design complete (`docs/DRAFTER_FINETUNE_DESIGN.md`)** | Exact param/VRAM/FLOPs/cost breakdown + storage trap warning (`66.6 GB/1M tok` BF16 taps) + INT4/NVFP4 export schemas. | **Ready pilot (`~$2–$3` H100)** |

---

## 3. Vast Spend Ledger

| Wave | Run ID | GPU | $/hr | Wall Time | Cost ($) | Notes |
|---|---|---|---:|---:|---:|---|
| — | — | — | — | — | **$0.00** | Phase 0 local audit only |
| Wave 1A/B | `wave1a/1b` (v1+v2) | 5090 + 4090 | — | — | **$0.17** | Cold-L2 microbenches (`$0.05+$0.03+$0.03+$0.06`) |
| Wave 2 | `exp-wave2-4090` (v1+v2) | 4090 | — | — | **$0.25** | R1/S1 runtime & lookup tests (incl. killed TH host) |
| Wave 3A | `export-sm89-d1-v7` | L40S (SI) | `$0.802` | `26m32s` | **$0.44** | Native `sm_89` `fq4_w4a16` export (`glimmer15-d1-sm89-v7`) |
| Wave 3B | `export-sm120-d1-v1` | 5090 | — | — | **$0.38** | Failed `backend` NameError (fixed in `2ad8a88`) |
| Wave 3B | `export-sm120-d1-v2` | 5090 (KR) | `$0.687` | `27m33s` | **$0.38** | Failed `helion` `CuteBackendUnavailable` (compiled `fwd_1/16/32/others` w/ K1a+K1b cleanly) |
| Wave 3B | `export-sm120-d1-v3` | 5090 (SE) | `$0.616` | `22m28s` | **$0.38** | Native `sm_120` NVFP4 export w/ K1a+K1b (fused 5 `DFlashMLP`, SDPA varlen) → `glimmer15-d1-sm120-v1` |
| Wave 3A | `exp-4090-d1-v7` | 4090 (WA) | `$0.378` | `12m22s` | **$0.35** | **KEEP**: `-1.18 to -2.10 ms/step`, **`+6.4% to +9.4%` decode**, GSM8K **`98.0%`** |
| Wave 3B | `exp-5090-d1-v1` | 5090 (BG) | `$0.641` | `15m29s` | **$0.18** | GSM8K **`98.0%`**, `32k -4.6% (267.6 tok/s)`, `short -2.6%`, `reasoning +6.2%` (`512` vs `420` B/tok KV; `draft=2.70 ms`, `gap=0.85 ms`) |
| Wave 3B | `exp-5080-d1-v1` | 5080 (TW, x4) | `$0.242` | `30m34s` | **$0.22** | **REJECT `d1` on 5080**: `vstep 306.8→314.0 ms (+2.3%)`, 16k spilled managed fallback (`512` vs `420` B/tok KV). `d1_p31` (`K=31`) beat `stock` (`p15`) on `code_edit` (`35.6` vs `32.2 tok/s`, **`+10.6%`**, TTFT `-20%`)! |
| Wave 3A | `export-sm86-d1-v7` | A40 (BE) | `$0.536` | `46m45s` | **$0.59** | Native `sm_86` `fq4_w4a16` export (`glimmer15-d1-sm86-v7`, A40 smoke `208.5 tok/s`) |
| Wave 4B | `exp-wave4-conv-4090` | 4090 (WA+BG) | `$0.402` | `3m16s` | **$0.04** | `$0.01` pip fix + `$0.03` cold-L2 + 10-layer real-weight gate (`INT8 kp_w` PASS `cos=0.99994`, `-174 µs/step`; `INT4` FAIL) |
| Wave 4A | `exp-wave4-r2-4090` | 4090 (IT) | `$0.416` | `14m24s` | **$0.20** | **KEEP R2**: bit-exact SHA-256, gap **`-21.5%`**, GPU-busy `91.7→93.4%`, `reasoning +7.6%` (`17.72 ms`) |
| Wave 3A | `exp-3090-d1-v7` | 3090 (FR) | `$0.231` | `21m31s` | **$0.29** | **KEEP**: **`-2.43 to -3.16 ms/step (-6.8% to -11.4%)`**, 5/5 faster decode (`reasoning +21.2%`, `med_code +33.3%`, `16k +13.3%`, `32k +9.9%`), GSM8K **`98.0%`** |
| Wave 3B | `export-sm120-d2-v1` | 5090 (TX) | `$0.670` | `21m28s` | **$0.39** | Blackwell `d2` w/ **`--kv-cache-dtype nvfp4`** + K1a/K1b (`72.3 MB` `.pte`) |
| Wave 4 | `exp-4090-agent-ab` | 4090 (NJ) | `$0.442` | `7m18s` | **$0.08** | 6-turn coding-agent A/B (stock vs `v7+c9`): **16k wall `-14.1%`, decode `+22.7%`, edit `+23.4%`, TTIT `-18.5%`**; **32k wall `-4.8%`, decode `+9.0%`, TTIT `-8.2%`** |
| Wave 3B | `exp-5090-d2-v1` | 5090 (MI) | `$0.621` | `15m25s` | **$0.28** | **KEEP `d2+c9`**: `allocated_bytes=44728320` exact KV match, **GPU-busy `93.0→96.0%`**, gap **`-48%` (`67.3 ms`)**, agent wall **`-5.1%`**, decode **`+5.6%`**, edit **`+35.9%`**, TTFT **`-5.2%` to `-6.1%`**, GSM8K **`98.0%`** |
| Wave 3B | `exp-5080-d2-v1` | 5080 (ES, x16) | `$0.259` | `~27m` *(stopped early)* | **`~$0.14`** | **REJECT `d2` on 16 GB 5080**: `d2` hit `vstep 194 vs 166 ms` and `16k` TTFT `56–127 s` vs stock `11.8–14.8 s` (`code_edit 37 vs 51 tok/s`). Keep stock `cuda-nvfp4-text` + `workers/c9` (`ASYNC=1`) + opt-in `K=31` on 5080! |
| Wave 5B | `exp-wave5-fusions-5090` | 5090 (MI) | `$0.487` | `2m14s` | **$0.02** | Cold-L2 F1a/F1b/F2/F2b/F3 (`F2 -319.5 µs`, `F1b -106.5 µs` bit-exact, `F3 91–94%` seq BW) |
| Wave 5B | `exp-wave5-fusions-4090` | 4090 (RO) | `$0.389` | `2m45s` | **$0.02** | Cold-L2 F1/F1b/F3 (`F1 -306.2 µs`, `F1b -53.2 µs`, `F3 82–93%` seq BW) |
| Wave 5C | `export-sm120-f1-v3` | 5090 (MI) | `$0.621` | `24m31s` | **$0.38** | Failed Triton `subproc_pool` alias (`_nvfp4_block_scale_values`); fixed inline in `c627c4f` |
| Wave 5C | `export-sm89-f1-v8` | L40S (TX) | `$0.736` | `33m38s` | **$0.51** | `glimmer15-f1-sm89-v8` (F1+F1b+D1 isolated; smoke `286.1 tok/s`, `acc=8.0`) |
| Wave 5C | `exp-4090-f1-v8` *(ep0)* | 4090 (IL) | `$0.402` | `5m17s` | **$0.04** | Failed `rc=127` (uncommitted `run_wave5_ab.sh`); fixed in `1a3f16e` |
| Wave 5C | `export-sm120-f1-v3b` | 5090 (BG) | `$0.668` | `25m29s` | **$0.43** | Failed `SymInt m` in `forward_others` prepass; fixed in `397568b` |
| Wave 5C | `exp-4090-f1-v8` | 4090 (CZ) | `$0.388` | `30m36s` | **$0.32** | 5/5 faster same-host greedy (`vstep -0.1% to -4.1%`), **GSM8K `98.0%`**; `nsys` caught `post_attn_norm` outside custom op |
| Wave 5C | `export-sm120-f1-v3c` | 5090 (JP) | `$0.603` | `22m29s` | **$0.35** | **`glimmer15-f1-sm120-v3`** (F2 `52/52 qkv_proj` + F1b + W4-conv `10/10` + `nvfp4` KV; `-110 MB` `.ptd`) |
| Wave 5C | `exp-5090-f1-v3` *(cancelled)* | 5090 (BC) | `$0.669` | `~18m` | **$0.34** | Cancelled HF-throttled unused 17 GB `muse-inference pull`; fixed in `9cc0ce0` |
| Wave 5C | `exp-5090-f1-v3b` | 5090 (MI) | `$0.621` | `13m21s` | **$0.26** | **KEEP `f1-v3+c9`**: `allocated_bytes=44728320`, **`-197.8` launches/step (`1,276→1,079`)**, **agent wall `-15.3%` (`19.99→16.93 s`), decode `+21.9%`, edit `+72.5%`**, **GSM8K `98.0%`** |
| Wave 6A | `export-sm89-f2-v9` | L40S (TW) | `$0.763` | `41m42s` | **$0.98** | `glimmer15-f2-sm89-v9` (folded `post_attn_norm` + `W4-conv` `10/10`, `.ptd` `-110.7 MB`, BW `$0.454`) |
| Wave 6A | `export-sm120-f2-v4` *(ep0)* | 5090 (MI) | `$0.761` | `57m24s` | **$0.83** | Aborted slow `36 Mbps` upload host (`6.1/17.4 GB` in `24.5m`); fixed w/ multipart B2 + `min_inet_down=700` (`07df6eb`) |
| Wave 6A | `export-sm120-f2-v4` *(ep1)* | 5090 (GB) | `$0.591` | `26m30s` | **$0.39** | **`glimmer15-f2-sm120-v4`** (F2 + F1b + `postnorm` + pinned `sk=2/4` + W4-conv `10/10` + `nvfp4` KV; `$1.22` total ep0+ep1) |
| Wave 6A | `exp-4090-f2-v9` | 4090 (MI) | `$0.454` | `15m18s` | **$0.21** | Full-clock 4090: **GSM8K `100.0%`**, `-45.4` launches/step, `post_attn_norm` gone, `W4-conv` active, `vstep -0.7%` agent / `-0.9% to -4.0%` short/16k/32k; `+3–6%` cold prefill TTFT drift |
| Wave 6A | `exp-5090-f2-v4` | 5090 (FR) | `$0.749` | `11m18s` | **$0.34** | **KEEP `f2-v4+c9`**: **GSM8K `98.0%`**, exact `allocated_bytes=44728320`, pinned `sk=2/4` restored + `postnorm` (**`-682.8 µs/s` net**), GPU decode `16.42→15.22 ms/s`, agent `vstep -1.4%` (`15.82→15.60 ms`), wall `-18.5%` *(T3 acc variance)* |

**Reconciled total campaign spend:** **`$10.19`** (`$7.43` pre-Wave 6 + **`$2.76`** Wave 6A exact; `$9.64` across recorded `state/*.json` + `$0.48` manually-cancelled `exp-5080-d2-v1`/`exp-5090-f1-v3` + `$0.07` retry rounding; `$25.05` across all 76 project state files incl. pre-drafter overnight Waves 1–4; local GPU untouched).

---

## 4. End-to-End Multi-Turn Coding-Agent Summary (`scripts/bench_coding_agent.py`)

6-turn growing repository sessions with prefix caching ON (`80–82%` overall cache hit ratio, `87–97%` on turns 2–6):

| GPU / Session | Total Wall Time | Turn-1 Cold TTFT | Overall Decode | Edit-Turn Decode | Overall TTIT | Verify Step (p50) | GSM8K (`n=50`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RTX 4090 (16k→23k)** stock → **`v7+c9`** | `33.25 →` **`28.56 s (-14.1%)`** | `2.97 →` **`2.78 s (-6.3%)`** | `142.7 →` **`175.1 tok/s (+22.7%)`** | `136.8 →` **`168.8 tok/s (+23.4%)`** | `7.02 →` **`5.72 ms (-18.5%)`** | `24.48 →` **`21.98 ms (-10.2%)`** | **`98.0%`** |
| **RTX 4090 (32k→40k)** stock → **`v7+c9`** | `33.85 →` **`32.21 s (-4.8%)`** | `6.71 →` **`6.47 s (-3.5%)`** | `163.3 →` **`177.9 tok/s (+9.0%)`** | `143.9 →` **`152.9 tok/s (+6.2%)`** | `6.13 →` **`5.63 ms (-8.2%)`** | `25.52 →` **`23.38 ms (-8.4%)`** | **`98.0%`** |
| **RTX 5090 (16k→23k)** stock → **`d2+c9`** | `18.70 →` **`17.75 s (-5.1%)`** | `1.69 →` **`1.59 s (-6.1%)`** | `258.0 →` **`272.4 tok/s (+5.6%)`** | `228.4 →` **`310.4 tok/s (+35.9%)`** | `3.88 →` **`3.68 ms (-5.2%)`** | `15.79 →` **`15.34 ms (-2.8%)`** | **`98.0%`** |
| **RTX 5090 (16k→23k)** `d2+c9` → **`f1-v3+c9`** | `19.99 →` **`16.93 s (-15.3%)`** | `1.60 →` **`1.58 s (-0.9%)`** | `236.9 →` **`288.7 tok/s (+21.9%)`** | `206.3 →` **`355.9 tok/s (+72.5%)`** | `4.23 →` **`3.47 ms (-18.0%)`** | `17.40 →` **`16.38 ms (-5.9%)`** | **`98.0%`** |
| **RTX 5090 (16k→23k)** `f1-v3+c9` → **`f2-v4+c9`** | `17.50 →` **`14.27 s (-18.5%)*`** | `1.55 → 1.55 s (+0.3%)` | `270.7 →` **`346.8 tok/s (+28.1%)*`** | `244.1 →` **`446.7 tok/s (+83.0%)*`** | `3.70 →` **`2.89 ms (-21.9%)*`** | `15.82 →` **`15.60 ms (-1.4%)`** | **`98.0%`** |
| **RTX 4090 (16k→23k)** `v7+c9` → `f2-v9+c9` | `23.05 → 24.12 s (+4.6%)*` | `2.59 → 2.70 s (+4.3%)` | `215.3 → 205.3 tok/s (-4.6%)*` | `225.2 → 200.3 tok/s (-11.0%)*` | `4.65 → 4.88 ms (+4.9%)*` | `21.36 →` **`21.20 ms (-0.7%)`** | **`100.0%`** |
| **RTX 5080 (16k→23k)** `stock` baseline (`c9`) | `214.81 s` | `10.24 s` *(cached `1.84 s`)* | `20.27 tok/s` | `23.09 tok/s` | `49.42 ms` | `237.93 ms` | *(keep stock model)* |

*\*Wall/decode/TTIT swings include single-turn `code_edit` acceptance variance (`f2-v4`: T3 `acc=12.8` vs `3.29`, T2 `acc=4.97` vs `10.45`; `f2-v9`: T3 `acc=6.61` vs `11.25`). Compare `verify_step_ms_p50` and `nsys` kernel timings for variance-free kernel speedup.*

### Recommended Production Stacks
- **RTX 3090 (`sm_86`):** `glimmer15-d1-sm86-v7` + `workers/c9` (`MUSE_OPT_ASYNC_GRAPH_EXEC=1`) — Draft `-32.5%`, decode `+9.9% to +33.3%`, GSM8K `98.0%`.
- **RTX 4090 (`sm_89`):** `glimmer15-d1-sm89-v7` + `workers/c9` (`MUSE_OPT_ASYNC_GRAPH_EXEC=1`) — conservative default (Draft `-28.3%`, gap `-21.5%`, 16k agent wall `-14.1%`, GSM8K `98.0%`, bit-exact `c9`, no prefill drift). *(Verified alternative: `glimmer15-f2-sm89-v9` achieves **GSM8K `100.0%`**, `-110.7 MB` `.ptd`, `-45.4` launches/step, `vstep -0.7%` agent / `-0.9% to -4.0%` short/16k/32k, with `+3–6%` cold prefill TTFT drift.)*
- **RTX 5090 (`sm_120`):** **`glimmer15-f2-sm120-v4`** (`nvfp4` KV + F2 `qkv_proj` + pinned `sk=2/4` + folded `postnorm` + F1b bit-exact MLP + W4-conv) + `workers/c9` (`MUSE_OPT_ASYNC_GRAPH_EXEC=1`) — **exact `allocated_bytes=44728320`**, `-110 MB` `.ptd`, **`-682.8 µs/step` net** vs `f1-v3`, GPU decode **`16.42 → 15.22 ms/s`**, agent `vstep` **`15.82 → 15.60 ms (-1.4%)`**, cached Turn-2+ TTFT **`-4.2%`**, zero prefill regression, **GSM8K `98.0%`**.
- **RTX 5080 (16 GB, `sm_120`):** stock `cuda-nvfp4-text` + `workers/c9` (`MUSE_OPT_ASYNC_GRAPH_EXEC=1`) + `libmuse_dma_stage.so` (`scripts/serve_local_5080.sh`, opt-in `--lookup-proposals 31` for `code_edit`: `+10.6%` decode, `-20%` TTFT).

### Next Steps
- **Phase 6B — Drafter fine-tuning pilot (`~$2–$3` H100):** scaffolding ready in `scripts/train_dflash_lora_pilot.py`, `scripts/run_dflash_pilot.sh`, and `cloud/jobs/train-dflash-pilot-h100.toml` (see [DRAFTER_FINETUNE_DESIGN.md](DRAFTER_FINETUNE_DESIGN.md)). Highest remaining multiplier since Draft is now `~17%` of verify step and target kernels are near hardware BW. Confirm budget cap before launching H100.
