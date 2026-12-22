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
| K1a | `sm_120` | Replace software PRMT decode in `_w4a16_permute` with Blackwell native `cvt.rn.f16x2.e2m1x2` | **Done (Wave 1A-v2 cold-L2)** | **`1.10–2.01×` faster across ALL 12 shapes!** `draft_fc` `170.0 → 114.7 µs` (`1,086 GB/s`, `1.48×`), `down` `103.4 → 67.6 µs` (`1.53×`), `k/v` `20.5 → 10.2 µs` (`2.01×`), `lm_head` `644.1 → 559.1 µs` (`1,353 GB/s`, `1.15×`), `target_q` `74.8 → 66.8 µs` (`1.12×`), `target_o` `38.9 → 30.7 µs` (`1.27×`). **`cos=0.999997` across all 12!** | **KEEP (`tr_cvt`, `-1.7 to -2.7 ms/step` est. on 5090!)** |
| K1b | `sm_120` | Fused NVFP4 W4A16 `gate_up` + SwiGLU kernel for `DFlashMLP` | **Done (Wave 1A-v2 cold-L2)** | **`112.7 µs` (`1,327 GB/s`, `74.1%` peak!)** vs unfused `139.2 µs` (`+23.5%`) vs ET `153.6 µs` (**`+36.3%`** + kills 10 epilogues!) | **KEEP (`tr_cvt_fused`)** |
| K1c | `sm_120` | Block-scaled NVFP4/MXFP8 activation precision gate on 5-layer DFlash-2 draft | **Done (Wave 1A-v2)** | `nvfp4_5layer`: `cos=0.9929, rel=0.119` (**FAIL `<0.995`**). `mxfp8_5layer`: **`cos=0.9994 (norm) / 0.9996 (outlier), rel=0.028–0.035` (PASS!)** | **REJECT W4A4; keep MXFP8 as Wave 4 candidate** |
| K1d | `sm_120` | Verify `LD_PRELOAD` interception of `_w4a16_permute` on stock `cuda-nvfp4-text` (vs re-export) | Pending (Wave 1A) | — | — |
| K2 | `sm_86`/`sm_89` | Eliminate `draft.fc` (`K=33280`) `_dequant_matmul` fallback (`1.13 ms/step` → fused W4A16) | **Done (Wave 1B-v2 cold-L2)** | **`1,130 µs` (v6 real) / `213.1 µs` (`et_sk2`) → `187.4 µs` (`609.5 GB/s`, `cos=0.999997`)** — **`6.03×` vs real v6!** | **KEEP (`tr_fq4_fp32`)** |
| K3 | `sm_86`/`sm_89` | Dedicated `fractional_q4` (`gs=256`) W4A16 + fused `gate_up` SwiGLU (no 8× redundant uint8 codes) | **Done (Wave 1B-v2 cold-L2)** | `gate+up` fused **`217.1 µs` (`631.4 GB/s`)** vs unfused `231.4 µs` (+epilogue) vs ET `255.0 µs` (+epilogue); `down_proj` **`120.8 µs`** vs ET `144.4 µs` (**`+19.5%`**); FP32 deq (`cos=0.999997, rel=0.0025`) = **zero cost** vs BF16 (`cos=0.999984`). Naive CUDA C++ FP32-FMA kernel **rejected** (`158 GB/s`). | **KEEP `tr_fq4_fp32` + fused `gate_up`; REJECT CUDA FP32-FMA** |
| K4 | `sm_86`/`sm_89` | Surgical mixed-precision W4A8 check (`mlp_only_w4a8`, `lm_head_only_w4a8`) on real assistant weights | Pending (Wave 1B) | — | — |
| R1 | All (esp. 3090/4090) | Eliminate `draft ↔ target` host idle gap (pinned H2D/D2H, stop per-step `shrink()`, skip ptr attr check, test `NO_GRAPH_AUTOFREE`) | **Done (Wave 2-v1/v2)** | `NO_GRAPH_AUTOFREE=1` broke replay (`invalid argument`, required by CUDA async pool nodes). `SKIP_PTR_ATTR_CHECK` + `NO_PER_STEP_SHRINK` + `PINNED_IO` were **flat within noise** (`vstep` `21.68→21.80`, `21.51→21.37`, `22.63→22.57 ms`, `code_edit` `442.6→415.3`). | **REJECT as defaults** (keep opt-in) |
| S1 | All | Extended Prompt-Lookup (`K=31` into `M=32` verify bucket, bit-exact) | **Done (Wave 2-v2)** | **100% bit-exact SHA-256** (`40c45b13a262ae96` / `fd807a5ac81194b1`). On 4090 `code_edit`: `p31` (`368.3/361.9`) beat `p15` (`335.8/329.3`, **`+9.8%`**), **but** `c8_control` (`PROMPT_LOOKUP=0`, **`442.6/427.5`**) beat both because skipping draft accumulates `>16` hidden rows and breaks static draft CUDA graph! | **REJECT `PROMPT_LOOKUP=1` on full-VRAM 4090; keep `K=31` opt-in for 16 GB 5080** |
| S2 | All | Adaptive `proposal_rows` controller (note: Phase 0 found `s4==[15]` graph constraint!) | Blocked/Audit | Requires keeping static graph shape `s4==[15]` | Re-check in Wave 2 |
| S3 | All | High-confidence chained 2-block draft → `M=32` single verify | Pending (Wave 2) | — | — |
| W4-conv | All | Fuse `DFlashGroupedConv` (`379 µs/step` on 5090 = `7.8%` of Draft) | Pending (Wave 4) | — | — |

---

## 3. Vast Spend Ledger

| Wave | Run ID | GPU | $/hr | Wall Time | Cost ($) | Notes |
|---|---|---|---:|---:|---:|---|
| — | — | — | — | — | **$0.00** | Phase 0 local audit only |
