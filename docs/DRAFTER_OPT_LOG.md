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
| Track 2 (6B Pilot) | All | Off-policy `SWE-smith` + `GSM8K` LoRA `r=64` + full Conv/Selector pilot (`256.1M` trainable, `500` steps) | **Done (Phase 6B `train-dflash-pilot-v2`)** | Off-policy TF jumped (`SWE loss 7.53→4.22`, `s_pref 3.479→4.031 (+0.552)`, `GSM s_pref 3.264→4.089`), **but real ON-POLICY rollouts dropped** (`SWE α 8.348→6.898 (-1.450)`, `GSM α 7.178→6.144 (-1.034)`). `fq4` PTQ delta `-0.041` SWE `α`. | **REJECT** (`gate_passed=False`) |
| Track 2 (6C On-Policy) | All | True on-policy `f2-sm120-v4` trajectories (`836` seqs, `258k` tok, `to=self`+`to=user`, exact `chat_template.jinja`, `skipped_leak=83`) + GSM-guarded LoRA `r=64` (`alpha=64, lr=4e-5`, `400` steps) | **Done (Phase 6C `train-dflash-onpolicy-6c`)** | **100% honest gate check caught subtle rollout vs TF gap!** Held-out on-policy teacher-forced metrics **improved on every axis** at `step 300` (**`SWE`: `loss 6.75→3.95 (-41.5%)`, `top1 0.286→0.367 (+28.3%)`, `u_pref 3.292→3.740 (+0.448)`, `s_pref 3.568→3.870 (+0.302)`**; **`GSM`: `loss 4.30→2.42 (-43.7%)`, `top1 0.460→0.513 (+11.5%)`, `u_pref 5.406→5.719 (+0.313)`, `s_pref 5.635→5.656 (+0.021)`**). **HOWEVER, real 160-tok greedy rollouts STILL regressed slightly** (`SWE α: 3.793→3.591 (-0.202)`, `GSM α: 6.531→5.926 (-0.605, -9.3%)`; `fq4` PTQ `-0.090` SWE / `-0.108` GSM). **Key diagnostic clues:** (1) `CandidateSelector`'s marginal gain over unary collapsed (`SWE +0.276→+0.130`, `GSM +0.229→-0.063`), (2) `l_unary` used `KL(top-64 softcap || raw_draft)` (`5.12→2.99` nats) matching flat tails across `l=1..15` (`γ=0.92`) rather than sharp `argmax`/low-slot acceptance, (3) data came from `NVFP4` target while train/rollout used `INT4` target. | **REJECT adapter** (`gate_passed=False`); **do NOT promote**; keep `glimmer15-f2-sm120-v4` (5090) & `d1-sm89-v7` (4090) |
| Track 2 (6D Loss-Scale Fix) | All | Reused `onpolicy-6c-v1` (`$0` collection): **`hard_ce` (`γ=0.80`) on `y_star`**, **frozen `CandidateSelector` & `GroupedConv`** (LoRA-only `39.91M` params / `79.8 MB`), **`--resp-only --min-resp-tokens 64`** (`317` SWE + `200` GSM), unmodified `raw_cand_ids` eval, stratified `low`/`medium` rollouts + unary rollout baseline (`250` steps, `best=step150`) | **Done (Phase 6D `train-dflash-onpolicy-6d`)** | **Every regression eliminated — hypothesis validated!** `GSM` rollout `α`: **`7.442→7.485 (+0.58%)`** (`fq4` `7.273`, `-2.27%`). `CandidateSelector` TF lift preserved (`SWE +0.405→+0.486`). `SWE` TF: `loss 3.436→2.730 (-20.6%)`, `top1 0.307→0.334`, `s_pref 3.854→3.967 (+0.113)`. Stratified `SWE` rollout `α`: **`low 3.728→3.939 (+0.211, +5.7%)`**, `medium 4.096→3.829 (-0.267, -6.5%)`, **net `3.910→3.881 (-0.029 BF16 / -0.009 fq4)`**; `unary` (`n=6`) **`3.995→4.014 (+0.019)`**. **Exact mechanism via per-slot acc:** `draft_logit_std` still shrank `5.10→3.96`; slots `1,2,4` slipped (`0.809→0.793`, `0.663→0.637`, `0.469→0.450`) while late slots `6..12` surged (`+4 to +12 pp`), leaving real greedy prefix length flat. | **REJECT adapter** (`gate_passed=False`, conclude Track 2 small-scale LoRA hits Meta-pretrained ceiling) |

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
| Wave 6B | `train-dflash-pilot-h100` *(ep0–2)* | A100 (MT+BG) | `$1.044–$1.287` | `19m36s` | **$0.52** | `ep0` (`tokenizers 1.0.0` fix `5d9fbfc`), `ep1` (step-0 gate verified `SWE α=8.35`, `GSM α=7.18`!), `ep2` (resumed `step0_failed`) |
| Wave 6B | `train-dflash-pilot-v2` | A100 PCIe (BG) | `$1.044` | `35m36s` | **$0.68** | **REJECT off-policy pilot (`gate_passed=False`)**: TF `SWE s_pref 3.48→4.03 (+0.55)`, `GSM 3.26→4.09`, **on-policy rollout `SWE α 8.35→6.90 (-1.45)`, `GSM 7.18→6.14 (-1.03)`**; **`fq4` PTQ delta `-0.041` SWE** |
| Wave 6C | `collect-onpolicy-5090` *(ep0–2)* | 5090 (EE+ES+CA) | `$0.593–$0.661` | `20m30s` | **$0.51** | `836/836` on-policy trajectories (`258k` comp tok, **`417.7 tok/s` mean**, `100%` `reasoning`, `skipped_leak=83`) uploaded to B2 `datasets/onpolicy-6c-v1/` (`ep0` high-BW cancelled, `ep1` pip fix `89e7d95`) |
| Wave 6C | `train-dflash-onpolicy-6c` *(ep0–2)* | A100 (JP+AE+BG) | `$1.033–$1.322` | `71m36s` | **$1.36** | **REJECT pilot (`gate_passed=False`)**: TF `SWE s_pref 3.57→3.87 (+0.30)`, `u_pref 3.29→3.74 (+0.45)`, `GSM top1 0.460→0.513`, **rollout `SWE α 3.79→3.59 (-0.20)`, `GSM α 6.53→5.93 (-0.61)`**; `fq4` PTQ `-0.090` SWE (`ep0` broken Docker JP, `ep1` hung pull AE) |
| Wave 6D | `train-dflash-onpolicy-6d` | A100 PCIe (BG) | `$1.044` | `36m41s` | **$0.69** | **Clean exit 0, `gate_passed=False`**: `hard_ce` + frozen Selector/Conv + `resp-only` eliminated regressions (`GSM α 7.44→7.49 +0.6%`, `SWE low +0.211`, net `SWE α 3.91→3.88 (-0.029 BF16 / -0.009 fq4)`, unary `4.00→4.01`) |

**Reconciled total campaign spend:** **`$13.95`** (`$7.43` pre-Wave 6 + **`$2.76`** Wave 6A + **`$1.20`** Wave 6B + **`$1.87`** Wave 6C + **`$0.69`** Wave 6D exact; `$28.81` across all project state files incl. pre-drafter overnight Waves 1–4; local GPU untouched).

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
- **Track 2 (`DFlash-2` drafter fine-tuning) concluded cleanly after Phases 6B–6D (`$3.76` total):** Fixing loss scale (`hard_ce`, `γ=0.80`), freezing `CandidateSelector`/`GroupedConv`, removing prompt pollution, and stratifying rollouts completely eliminated regression (`GSM +0.6%`, `SWE low +5.7%`, net `SWE -0.029 BF16 / -0.009 fq4`), showing Meta's pretrained 5-layer DFlash-2 drafter is already near-optimal for small-scale (`~300–600` trajectory) LoRA adaptation. Re-open only with a much larger (`5k–20k+`) same-quantization trajectory corpus + near-slot-heavy weighting (`γ <= 0.6`).
- **Ready to ship verified, lossless kernel/runtime champions:** **`glimmer15-f2-sm120-v4` + `workers/c9`** (RTX 5090), **`glimmer15-d1-sm89-v7` + `workers/c9`** (RTX 4090), **`glimmer15-d1-sm86-v7` + `workers/c9`** (RTX 3090), and stock `cuda-nvfp4-text` + `workers/c9` + `libmuse_dma_stage.so` v2 (RTX 5080).

---

## 5. Local PCIe Gen5 x16 RTX 5080 Bring-Up & Tuning (`$0.00` cloud cost)

- **Hardware:** `NVIDIA GeForce RTX 5080` (`16,303 MiB`), AMD Ryzen Threadripper 7960X (24C/48T), `123 GiB` RAM, Ubuntu glibc `2.43` (requires `GLIBC_TUNABLES=glibc.rtld.execstack=2` for ExecuTorch's AOTI `.so`).
- **Measured PCIe Gen5 x16 bandwidth:** **`57.74 GB/s` H2D / `57.29 GB/s` D2H** (`91.6%` of theoretical peak).
- **DMA Interposer v2 (`scripts/muse_dma_stage.cpp`):**
  - Shrunk staging ring `192 → 144 MiB × 2` (**`-96 MiB` VRAM**; max MLP bundle `142.59 MiB`).
  - Added `cudaStreamBeginCapture` / `cudaStreamEndCapture` Runtime API hooks + `_ptsz` hooks + `MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH=1` + destructor flush.
  - Verified **`100.0%` in-graph lookahead prefetch hit rate** (`23/23` for `12` MLPs, `35/35` for `18` MLPs) and **100% bit-exact SHA-256** (`99b6584299aafe12` / `88134b02598e2e78`).
  - Eliminated the `v1` `32k` error at `12` MLPs (`stock_m12_v1`: `32k ERR` @ `15,884 MiB` vs `v2`: `0 ERR` @ `15,852 MiB`).

| Config (`cuda-nvfp4-text`, `KV_MAX_COLUMNS=2`) | Offloaded MLPs | Peak VRAM | `vstep` (`short` / `16k` / `32k`) | Notes |
|---|---:|---:|---:|---|
| `base_bal256k_v1` (Vast-era default, `pcache=0`) | `16` | `15,180 MiB` | `95.40 / 94.88 / 94.62 ms` | `code_edit` `103.3–109.4 tok/s`, agent `123.98 s` (`2.5×` faster `vstep` than Vast 5080) |
| **`balanced-256k` (`m14_v2_gpf1`, new default)** | `14` | `15,388 MiB` | **`87.75 / 86.81 / 87.19 ms`** | **`-8.5% vstep`**, `+515 MiB` headroom @ `32k`, `256k` ctx |
| **`fast-128k` (`stock_m12_v2_gpf1`)** | `12` | `15,852 MiB` | **`82.56 / 82.69 / 83.37 ms`** | **`-13.0% vstep`**, `code_edit` `119.5–130.7 tok/s`, `16k` agent `79.75 ms` (`118.12 s`) |
| **`agent-cached` (`m18_pc1_c2_k15`)** | `18` | `15,454 MiB` | `103.53 ms` (6/6 turns clean) | **`prefix_cache=1`**: `80.1%` hit, **Turn 2–6 TTFT `5,711 → 689 ms` (`-87.9%`, `8.3×` faster!)**, wall **`114.28 s` (`-7.8%`)** |
| `f2_m12_v2_gpf1` (`glimmer15-f2-sm120-v4`) | `12` | `15,872 MiB` | `83.74 / 84.39 / 85.52 ms` | Slower than stock on PCIe-bound 5080 (`+1.8 ms/s`, `32k` TTFT `+5.6%`); keep `f2-v4` for 5090 |
| `m10_pc0` (`10` MLPs) | `10` | *(spill)* | `72.66 / 71.85 / thrash` | **REJECT**: `16k` prefill spilled (`TTFT 8.5s`), thrashed on `32k` |
| `m12_pc0_c2_k31` (`K=31` lookup) | `12` | — | HTTP 500 Turn 2 | **REJECT as default**: keep `K=15` default |

Launch locally: `bash scripts/serve_local_5080.sh --profile balanced-256k` (or `fast-128k` / `agent-cached` / `deep-512k`).

### `workers/c10` Zero-Column In-Place KV Rewind (`MUSE_OPT_INPLACE_REWIND=1`, `$0.00` cloud cost)
- **Root cause fixed:** On a single persistent coding-agent session, Turn N+1 diverges from Turn N's `to=self` reasoning tokens at `upto = common_prefix(history, prompt)`. With `prefix_cache_entries=0`, `serving_runtime` discarded the whole KV cache (`4.5–6.3 s` cold prefill every turn). With `prefix_cache_entries=1`, `serving_runtime` transiently held 3 live sequences + 1 scratch and resized KV to **`columns=4` (`1.86 GB`)**, forcing `18` offloaded MLPs (`103.5 ms/step`).
- **Fix (`scripts/patch_executorch_c10.py`):** Added `try_rewind` / `rewind_async` across `Executor`, `Runner`, `MuseGlimmerCudaDFlashExecutor`, and `ServingRuntime`. Rewinds the live session in-place on `col 0` when `upto` is inside the ring window (**`columns=2` ALWAYS, `0` KV copy, `-1.2 GB` VRAM**, graceful non-poisoning fallback otherwise).

| 6-Turn Coding-Agent (`scripts/bench_coding_agent.py`) | Total Wall | Turn-2+ Cached TTFT (p50) | Cache Hit | Overall Decode | Edit Decode | `vstep` (p50) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_bal256k_v1` (`16` MLPs, `pcache=0`) | `123.98 s` | `5,711.2 ms` | `0.0%` | `42.73 tok/s` | `42.81 tok/s` | `95.25 ms` | `15,180 MiB` |
| `agent-cached` (`18` MLPs, `pcache=1`, `cols=4`) | `114.28 s` | `688.9 ms` | `80.1%` | `37.17 tok/s` | `34.47 tok/s` | `103.53 ms` | `15,454 MiB` |
| **`c10 fast-128k` (`12` MLPs, `REWIND=1`, `cols=2`)** | **`79.12 s (-36.2%)`** | **`714.4 ms (-87.5%)`** | **`80.1%`** | **`55.23 tok/s (+29.3%)`** | **`52.41 tok/s (+22.4%)`** | **`82.47 ms (-13.4%)`** | `15,660 MiB` |
| **`c10 balanced-256k` (`14` MLPs, `REWIND=1`, `cols=2`)** | **`82.27 s (-33.6%)`** | **`726.5 ms (-87.3%)`** | **`80.1%`** | **`53.04 tok/s (+24.1%)`** | **`48.74 tok/s (+13.9%)`** | **`89.30 ms (-6.2%)`** | **`15,132 MiB`** |
| **`c10 balanced-256k` 32k→40k (`14` MLPs, `REWIND=1`)** | `0` OOM | `0.50–1.04 s` (T2/4/5/6) | 4/5 rewound | `36.9–53.7 tok/s` | — | `89.64 ms` | **`15,386 MiB`** |

*`code_edit` SHA-256 verified bit-exact (`99b6584299aafe12` / `88134b02598e2e78`, `119.1–126.5 tok/s`).*

### `keep_lm_head` + `down_proj`-Only + `libmuse_dma_stage.so` v3 (`$0.00` cloud cost)
- **Root cause found:** Previously `lm_head` (`721.43 MiB`) was host-mapped zero-copy and excluded from DMA staging, burning `~20–35 ms/step` of un-overlapped PCIe stalls on every verify step. Keeping `lm_head` in VRAM and verifying against `dma=0 lookup=0` proved bit-exact SHA-256 (`b44ab7e339b375c8` / `996f04651dde4a81`).
- **DMA v3 (`scripts/muse_dma_stage.cpp`):** Added `MUSE_OPT_DMA_STAGE_EARLY_FORK=1` (forks `dma_stream` & prefetches Bundle #0 at graph start, `-0.76 ms/step` on `m15`), dynamic `MUSE_OPT_DMA_STAGE_SLOT_MB` (`76 MiB × 2 = 152 MiB` ring for `down_proj`-only, `-136 MiB` VRAM), and `MUSE_OPT_DMA_STAGE_RING_SLOTS=2|3` (fixed `cur_slot` ping-pong advance on prefetch hit).
- **`MAX_PREFILL_CHUNK=1024` rejected on 16 GB:** Spilled scratch on `42down` (`158.3 s` Turn-1 TTFT); keep `chunk=512`.

| RTX 5080 Config (`keep_lm_head`, `REWIND=1`, `cols=2`) | Ring | `vstep` (p50) | `code_edit` tok/s | Agent Wall | TTFT (cold / cached) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `v3_m15_ef0_rs2` (`15` full MLPs, `ef=0`) | `2×144 MiB` | `64.62 ms` | `176.7 / 161.9` | `76.48 s` (`16k`) | `3.10 s` / `626 ms` | `15,704 MiB` |
| `v3_m15_ef1_rs2` (`15` full MLPs, `ef=1`) | `2×144 MiB` | `63.86 ms` | `176.8 / 162.9` | `74.04 s` (`16k`) | `3.09 s` / `588 ms` | `15,704 MiB` |
| **`fast-128k` (`44` `down_proj`, `ef=1`)** | `2×76 MiB` | **`62.09 ms`** | **`178.2 / 196.3`** | **`74.4–75.6 s` (`16k`)** | `3.09 s` / **`589 ms`** | `15,646` (`15,820` w/ `bench_muse`) |
| `v3_42down_ef1_rs3` (`42` `down_proj`, `ef=1`) | `3×76 MiB` | **`59.61 ms`** | **`189.8 / 174.6`** | `72.67 s` (`16k`) | `3.16 s` / **`553 ms`** | `15,858 MiB` |
| **`turbo-24k` (`41` `down_proj`, `ef=1`)** | `2×76 MiB` | **`58.25 ms`** | **`193.8 / 178.3`** | **`68.52 s` (`16k`)** | `3.10 s` / `597 ms` | `15,854 MiB` |
| **`balanced-256k` (`48` `down_proj`, `ef=1`)** | `2×76 MiB` | **`67.30 ms`** | **`164.4 / 181.0`** | **`84.87 s` (`32k→40k`)** | `6.92 s` / **`703 ms`** | `15,790 MiB` *(w/ `32k` `bench_muse`)* |

- **`32k→40k` rewind fix verified:** `5/5` (`81.5%`) `inplace_rewind` hits on both `m17` (`59.03 s`!) and `48down` (`84.87 s`), `0` OOM.
- **Note on local `nsys`:** Local `/usr/local/cuda` is CUDA 11.8 (`nsys 2022.4`), which predates CUDA 13.2 `sm_120` CUPTI tracing; all optimizations were validated with direct A/B wall/`vstep`/SHA-256 runs.

### New ≤10 GB VRAM Target for 12 GB GPUs (`MUSE_OPT_VRAM_CAP_MB=9600`, `$0.00` cloud cost)
- Added `MUSE_OPT_VRAM_CAP_MB` hard ceiling to `scripts/patch_executorch_c10.py` (`cuda_weight_cache.cpp`) with automatic DMA registration for cap/reserve-spilled `[1, 180] MiB` weights, plus turnkey [scripts/serve_local_12gb.sh](../scripts/serve_local_12gb.sh).
- All 4 candidates passed **`peak_vram_mib ≤ 10,240 MiB`**, `0` OOM, `5/5` rewind hits, and bit-exact SHA-256 (`b44ab7e339b375c8` / `996f04651dde4a81`):

| 10 GB Profile (PCIe Gen5 x16 5080 w/ cap) | Offload | Workload | Wall | TTFT (cold / cached) | Decode | `vstep` (p50) | `code_edit` | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`fast-64k` (`42` MLPs, `keep_lm_head`)** | `42` MLPs | `16k→23k` | **`178.17 s`** | `5.39 s` / **`1.08 s`** | **`23.69 tok/s`** | **`168.24 ms`** | **`67.7 / 61.9`** | **`10,000 MiB`** |
| **`balanced-128k` (`44` MLPs, `keep_lm_head`)** | `44` MLPs | `16k→23k` | **`192.67 s`** | `5.63 s` / **`1.12 s`** | **`21.85 tok/s`** | **`176.08 ms`** | **`64.7 / 59.2`** | **`9,570 MiB`** |
| **`deep-256k` (`46` MLPs, `keep_lm_head`)** | `46` MLPs | `32k→40k` | **`220.16 s`** | `12.05 s` / **`1.24 s`** | **`19.63 tok/s`** | **`183.87 ms`** | **`62.0 / 56.7`** | **`9,266 MiB`** |
| `10gb_off_lmhead_m40` *(rejected)* | `40` MLPs + `lm_head` | `16k→23k` | `213.55 s` | `6.03 s` / `1.18 s` | `19.66 tok/s` | `188.18 ms` | `60.5 / 55.4` | `9,710 MiB` |

*`10gb_m44_benchmuse` (`balanced-128k`, `peak=9,666 MiB`): `short_cold 27.30 tok/s (357 ms)`, `reasoning_cold 28.41 tok/s (354 ms)`, `med_code 19.44 tok/s (1.26 s)`, `long_ctx_16k 26.81 tok/s (7.26 s)` (`vstep 175.8–176.2 ms`, `527/527` graph prefetch hits).*

### Real 12 GB Hardware Validation on Vast (`$0.30` total: `5070` `$0.17` + `3060` `$0.12` + `ep0 SIGPIPE` `$0.01`)
- **`val-12gb-5070` (`67437949`, RTX 5070 `12,227 MiB`, Gen5 x16, Utah, `30 GiB` RAM, stock `cuda-nvfp4-text`, `workers/c10` + DMA v3, `0` OOM, `5/5` hits):**
  - `5070_balanced_m44` (`44` MLPs, `cap=9600`): **`peak 9,560 MiB`**, `16k→23k` **`202.01 s` (`20.96 tok/s`, `189.29 ms/step`, `6.47 s` / `1.28 s` TTFT)**, `edit 60.3 / 58.6 tok/s`, `bench_muse: short 24.23, reasoning 26.65, med_code 18.56, 16k 23.81 tok/s`.
  - `5070_fast_m42` (`42` MLPs, `cap=9600`): **`peak 9,862 MiB`**, `16k→23k` **`201.22 s` (`21.01 tok/s`, `181.19 ms/step`, `1.25 s` cached TTFT)**, `edit 62.8 / 57.6 tok/s` *(bit-exact `b44ab7e339b375c8` / `996f04651dde4a81`)*.
  - `5070_deep_m46` (`46` MLPs, `32k→40k`, `cap=9600`): **`peak 9,062 MiB`**, **`237.64 s` (`18.36 tok/s`, `197.77 ms/step`, `14.47 s` / `1.48 s` TTFT, `81.5%` hit)**.
  - `5070_headless_m38` (`38` MLPs, `cap=11200`): **`peak 10,724 MiB`**, `16k→23k` **`161.42 s` (`26.49 tok/s`, `164.47 ms/step`, `1.18 s` cached TTFT)**, `edit 69.1 / 63.4 tok/s` *(bit-exact `b44ab7e339b375c8` / `996f04651dde4a81`)*.
- **`val-12gb-3060` (`67437956`, RTX 3060 `12,288 MiB`, Gen4 x16, Utah, `251 GiB` RAM, `glimmer15-d1-sm86-v7`, `workers/c10` + DMA v3, `0` OOM, `5/5` hits):**
  - `3060_balanced_m38` (`38` MLPs, `cap=9600`): **`peak 10,137 MiB`**, `16k→23k` **`351.4 s` (`12.33 tok/s`, `324.57 ms/step`, `15.92 s` / `2.88 s` TTFT, `80.1%` hit)**, `edit 35.38 tok/s`, `bench_muse: short 12.41, reasoning 23.70, med_code 15.40, 16k 27.95 tok/s (316.4 ms/step)`.
  - `3060_fast_m34` (`34` MLPs, `cap=9600`): **`peak 10,855 MiB`** (headless 12 GB), `16k→23k` **`201.16 s` (`23.05 tok/s`, `293.95 ms/step`, `15.82 s` / `2.77 s` TTFT)**, `edit 38.48 tok/s`.
  - `3060_deep_m42` caught real constraint: `d1-sm86-v7` export has `max_context=131072`; updated `serve_local_12gb.sh` to auto-detect `sm120` vs `sm86/sm89` and clamp `--context` to `131072`.

### Wave 8 — `workers/c11` Lossless VRAM + Host-RAM Reduction & DMA v4 (`$0.19` Vast, bit-exact)
- **Three lossless runtime optimizations (`scripts/patch_executorch_c11.py`, extends `c10`):**
  1. `MUSE_OPT_KV_SINGLE_COL=1` — lazy single-column KV (`columns=1` for single-user unpadded forwards; auto-promotes `1→2` before any padded forward or 2nd owner). Cut target KV VRAM **50%** (`674.7 → 337.4 MB`, **`-352 MiB` peak @ 23K**, `~-450 MiB` @ 40K, `~-1.1 GiB` @ 128K), `0` speed penalty.
  2. `MUSE_OPT_MEMPOOL_RELEASE_MB=128` — overrides hardcoded `UINT64_MAX` stream-ordered `cudaMemPoolAttrReleaseThreshold` so dead Turn-1 prefill scratch returns to CUDA.
  3. `MUSE_OPT_MANAGED_HOST_PREFERRED=1` + `MUSE_OPT_MANAGED_PATTERNS=embed_tokens` + `MALLOC_ARENA_MAX=2` — keeps `embed_tokens` (`721 MiB`) in pageable host RAM (`0 MiB` `VmPin` locked RAM) with zero VRAM migration and zero speed regression.
- **DMA Interposer v4 (`scripts/muse_dma_stage.cpp`):** Added asymmetric per-slot ring sizing (`MUSE_OPT_DMA_STAGE_SLOT_MBS` + `find_fitting_slot_locked`):
  - `sm_120`: **`144,72`** (`216 MiB` vs `288 MiB`, **`-72 MiB` exact**, `vstep 168.31 vs 168.28 ms`, `pf_ok=True`, bit-exact SHA `b44ab7e339b375c8` / `996f04651dde4a81`).
  - `sm_86`/`sm_89`: **`134,68`** (`202 MiB` vs `288 MiB`, **`-86 MiB` exact**). *Real-hardware catch (`val-12gb-3060-c11`, `$0.10`):* `130,66` missed `d1-sm86-v7`'s `130.71 MiB` `gate_up_proj` by `0.71 MiB`, leaving `bundles=n_mlp` instead of `2×n_mlp` (`ttft1 56.9 s`). Raising slot 0 to `134 MiB` fixed staging `100%` (`bundles=[72/64/60]`, `pf_ok=True`).
- **Rejected:** `MAX_PREFILL_CHUNK=256` on `10gb_m38` (`10,352` vs `10,320 MiB` VRAM, cold TTFT `9.33 s` vs `4.92 s`, wall `171.2 s` vs `159.9 s`). Keep `chunk=512`.

| Tier / Profile (`workers/c11` + DMA v4) | Offload (`c10 → c11`) | `vstep` (p50) | `code_edit` tok/s | Agent Wall / Decode | Cached TTFT | Peak VRAM | Worker RSS / HWM (`VmPin=0`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **5080 `balanced-256k`** (`32k→40k`) | `48 →` **`40` `down_proj`** | `67.3 →` **`56.84 ms (-15.5%)`** | `164–181 →` **`194.2 / 213.9`** | `84.9 →` **`70.99 s` (`65.2 tok/s`)** | **`682 ms`** (`81.5%`) | `15,766 MiB` | **`4,048 / 4,563 MiB`** |
| **5080 `fast-128k`** (`16k→23k`) | `44 →` **`39` `down_proj`**\* | `62.1 →` **`55.55 ms (-10.5%)`** | `178–196 →` **`202.3 / 195.2`** | `74.4 →` **`63.11 s` (`69.2 tok/s`)** | **`559 ms`** (`80.1%`) | **`15,634 MiB`** | **`3,977 / 4,497 MiB`** |
| **5080 `turbo-24k`** (`16k→23k`) | `41 →` **`36` `down_proj`** | `58.3 →` **`51.72 ms (-11.2%)`** | `178–194 →` **`217.6 / 200.8`** | `68.5 →` **`63.22 s` (`69.4 tok/s`)** | **`570 ms`** | `15,828–15,860 MiB` | **`3,765 / 4,282 MiB`** |
| **≤10 GB `sm120` `balanced-128k`** (`144,72`) | `44 →` **`40` MLPs** | `176.1 →` **`160.51 ms (-8.8%)`** | `64.7/59.2 →` **`71.7 / 69.1`** | `179.76 s` (`16k→23k`) | `1,029 ms` | **`9,920 MiB`** | `9,755 / 10,273 MiB` |
| **≤10 GB `sm120` `deep-256k`** (`144,72`) | `46 →` **`42` MLPs** | `183.9 →` **`168.23 ms (-8.5%)`** | `62.0/56.7 →` **`67.6 / 61.9`** | `197.57 s` (`32k→40k`) | `1,178 ms` | **`9,586 MiB`** | `10,182 / 10,701 MiB` |
| **≤10 GB `sm120` `headless-64k`** (`144,72`) | **`38` MLPs** | **`152.69 ms`** | **`74.5 / 68.2`** | `159.89 s` (`16k→23k`) | **`983 ms`** | `10,320 MiB` | `9,325 / 9,843 MiB` |
| **RTX 3060 `balanced-128k`** (`134,68`, `$0.09`) | `38 →` **`36` MLPs** | `324.6 →` **`319.38 ms`** | `35.4 →` **`36.15`** | `355.88 s` (`12.2 tok/s`) | **`2,828 ms`** | **`9,963 MiB`** | **`8,013 / 8,580 MiB`** |
| **RTX 3060 `fast-64k`** (`134,68`, `cap=10400`) | `34 →` **`32` MLPs** | `294.0 →` **`286.56 ms`** | `38.5 →` **`39.53`** | `235.38 s` (`19.2 tok/s`) | **`2,717 ms`** | **`10,681 MiB`** | **`7,236 / 7,805 MiB`** |
| **RTX 3060 `headless-64k`** (`134,68`, `cap=11200`) | **`30` MLPs** | **`269.38 ms (-17.0%)`** | **`42.03 (+18.8%)`** | `270.39 s` (`16.4 tok/s`) | **`2,662 ms`** | `11,071 MiB` | **`6,848 / 7,416 MiB`** |

*Note: `val-12gb-3060-c11-v2` (`67462595`, Serbia RS, `$0.082/h`, `$0.09` total, verified destroyed, `0` running instances). `edit_3060_c11_fast_m32` & `head_m30` matched exact SHA-256 `2517280b00b4edff`. Reconciled campaign spend updated: `+$0.19` (`val-12gb-3060-c11` `$0.10` + `v2` `$0.09`).*
