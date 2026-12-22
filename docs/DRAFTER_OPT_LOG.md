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
| K1a | `sm_120` | Replace software PRMT decode in `_w4a16_permute` with Blackwell native `cvt.rn.f16x2.e2m1x2` and/or custom vectorized CUDA W4A16 GEMM/GEMV | Pending (Wave 1A) | — | — |
| K1b | `sm_120` | Fused NVFP4 W4A16 `gate_up` + SwiGLU kernel for `DFlashMLP` | Pending (Wave 1A) | — | — |
| K1c | `sm_120` | Block-scaled NVFP4/MXFP8 activation precision gate on 5-layer DFlash-2 draft (`all_w4a4`, `mlp_only_w4a4`, `all_mxfp8_act`) | Pending (Wave 1A) | — | — |
| K1d | `sm_120` | Verify `LD_PRELOAD` interception of `_w4a16_permute` on stock `cuda-nvfp4-text` (vs re-export) | Pending (Wave 1A) | — | — |
| K2 | `sm_86`/`sm_89` | Eliminate `draft.fc` (`K=33280`) `_dequant_matmul` fallback (`1.13 ms/step` → fused W4A16 `~0.14–0.20 ms`) | Pending (Wave 1B) | — | — |
| K3 | `sm_86`/`sm_89` | Dedicated `fractional_q4` (`gs=256`) W4A16 + fused `gate_up` SwiGLU kernel (no 8× redundant uint8 codes) | Pending (Wave 1B) | — | — |
| K4 | `sm_86`/`sm_89` | Surgical mixed-precision W4A8 check (`mlp_only_w4a8`, `lm_head_only_w4a8`) on real assistant weights | Pending (Wave 1B) | — | — |
| R1 | All (esp. 3090/4090) | Eliminate `draft ↔ target` host idle gap (pinned H2D/D2H, stop per-step `shrink()`, diagnose `1.326 ms` `cudaGraphLaunch` stall) | Pending (Wave 2) | — | — |
| S1 | All | Extended Prompt-Lookup (`K=31` into `M=32` verify bucket, bit-exact) | Pending (Wave 2) | — | — |
| S2 | All | Adaptive `proposal_rows` controller (note: Phase 0 found `s4==[15]` graph constraint!) | Blocked/Audit | Requires keeping static graph shape `s4==[15]` | Re-check in Wave 2 |
| S3 | All | High-confidence chained 2-block draft → `M=32` single verify | Pending (Wave 2) | — | — |
| W4-conv | All | Fuse `DFlashGroupedConv` (`379 µs/step` on 5090 = `7.8%` of Draft) | Pending (Wave 4) | — | — |

---

## 3. Vast Spend Ledger

| Wave | Run ID | GPU | $/hr | Wall Time | Cost ($) | Notes |
|---|---|---|---:|---:|---:|---|
| — | — | — | — | — | **$0.00** | Phase 0 local audit only |
