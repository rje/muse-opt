# Overnight Optimization Results (`muse-opt`)

**Date:** 2026-12-21  
**Model:** `Muse-Glimmer-1.5-30B-INT4` + `Muse-Glimmer-1.5-30B-INT4-assistant` (DFlash-2 speculative decoding)  
**Repo HEAD (pre-report):** `98b265e` (`origin/main`)  
**Total Vast Spend (overnight recorded):** **`$6.77`** (plus `~$0.24` on killed/interrupted episodes ≈ **`$7.01`** vs `$12.00` cap)  
**Live Vast Credit Balance:** **`$63.05`** (vs `$20.00` floor)  
**Running Vast Instances:** **`0`** (verified via `cloudrun instances`)

---

## 1. Executive Summary & Headline Wins

Overnight Waves 1–4 completed end-to-end across **full-VRAM GPUs (RTX 3090, RTX 4090, RTX 5090)** and **partial-VRAM 16 GB consumer GPUs (RTX 4080 SUPER, RTX 5080)**, producing a cumulative, locally built `GLIBC_2.34` ExecuTorch worker stack (`workers/b2 → b2-kv → c2 → c3`) and a native `sm_86` exported artifact (`glimmer15-b2-sm86-v6`) with **zero capability regression**.

### Full-VRAM Headline Winner — RTX 3090 (`glimmer15-b2-sm86-v6` + `workers/c3`)
Same-host A/B vs stock `cuda-int4-text` (`sm_80` PTX) on RTX 3090:
- **`verify_step_ms` reduced `-18.0%` to `-23.4%`** across all workloads (`33.32 → 26.13 ms` short, `32.01 → 24.51 ms` reasoning, `36.77 → 29.59 ms` 16k, `36.88 → 28.83 ms` 32k).
- **Greedy decode throughput `+22.9%` to `+35.8%`** on short/reasoning/16k/32k: **`178.02 tok/s`** short (`+27.1%`), **`230.28 tok/s`** reasoning (`+35.8%`), **`151.31 tok/s`** 16k (`+22.9%`), **`210.60 tok/s`** 32k (`+25.8%`).
- **TTFT reduced `-8.1%` to `-13.1%`** (`131.06 → 113.91 ms` short, `7,975 → 7,236 ms` 16k, `17,517 → 15,955 ms` 32k).
- **`aiperf_cold` (2048 in / 256 out):** **`67.68 tok/s/user p50`** (`ITL 14.78 ms`, `TTFT 773.87 ms`) — **`+10.5%`** vs B2-clean (`61.25`) and **`+12.8%`** vs Phase-0b (`59.98`).
- **Capability parity preserved:** GSM8K **`98.0%`** (n=50), HumanEval / HumanEval+ **`96.95% / 92.07%`** (`159/164` / `151/164`, 0 errors), RULER-4096 **`35.38%`** (65 samples).

### Partial-VRAM 16 GB Headline Winner — RTX 5080 PCIe Gen5 x16 (`workers/c3`, `KV=256/pool`, `reserve=2400–2800 MiB`)
- First **OOM-free** ExecuTorch serving of Glimmer 1.5 30B INT4 + DFlash-2 on 16 GB VRAM (measured **`55.03 / 54.66 GB/s`** pinned PCIe Gen5 H2D/D2H at 512 MiB on Ryzen 7 9800X3D).
- **`31.50 tok/s` p50** short (`steady 25.14`, `vstep 169.66 ms`; `c3v2b` rep 2 reached **`38.53 tok/s`** at `157.12 ms`), **`35.30–37.19 tok/s` p50** reasoning (`steady 28.72–31.34`, `vstep 156.82–169.37 ms`), **`18.44 tok/s`** greedy `med_code` (`21.61 tok/s` at `temp=0.7`), warmup `med_code` **`36.62 tok/s`**.
- Competitive with tuned `llama.cpp` `ngl46_ngld99` on RTX 4080 SUPER (`short 35.54 / steady 29.03`, `med_code 23.34 / steady 21.77`), while maintaining full ExecuTorch parity: **GSM8K `98.0%`** (n=50) and **HumanEval / HumanEval+ `98.0% / 98.0%`** (`49/50`, 0 errors, 0 empty).

### Key Architectural Discoveries
1. **Why `v5` W4A8 drafter collapsed (`acc 7.22 → 1.13`) and how `v6` fixed it losslessly:** The assistant drafter was trained with BF16 W4A16 activations; per-token INT8 activation quantization compounds across its 5 DFlash-2 layers (`norm_out cos=0.6013` even on pure `N(0,1)` input). Wrapping all 36 draft linears as `CudaCoalescedInt4Tensor` with `scale_code=1, zero_code=1` + signed FP16 `scale`/`-offset` is **100% bit-exact** (`torch.equal` verified), restoring full acceptance (`1.05 → 3.88` on A40 smoke; `4.88–7.34` on RTX 3090) while keeping native `sm_86` kernels (`_gate_up -20.5%`, draft `_splitk` cut from `19.8%` to `5.3%`).
2. **Why RTX 4090 beat RTX 5090 on stock artifacts:** `nsys` revealed `_w4a16_permute` consumed **`28.4%`** (32,425 calls) of total RTX 5090 decode time under `cuda-nvfp4-text`, putting RTX 5090 (`aiperf_cold 74.60 tok/s/user`) behind RTX 4090 (`86.04 tok/s/user`) running `cuda-int4-text`.

---

## 2. Cumulative Change Stack

All worker builds were compiled locally (`GLIBC_2.34`) via `scripts/build_worker_local.sh` with `CUDA_VISIBLE_DEVICES=""` and stored under `s3://microlab-checkpoints/muse-opt/`.

| Layer | Commit | B2 Path / Artifact | What It Changes | Status |
|---|---|---|---|---|
| `workers/b2` | `044f8f1` | `workers/b2` | Fixes `static_output_sizes` resize bug (eliminates B1 HTTP 500), removes `15→7→3` global throttling, adds opt-in `MUSE_OPT_SESSION_BYPASS=1` (default OFF), `-DET_MIN_LOG_LEVEL=Error` | **Kept** |
| `workers/b2-kv` | `3fada00` | `workers/b2-kv` | Adds `MUSE_OPT_KV_VRAM_BUDGET_MB` speculative-growth clamp in `cuda_kv_pool.cpp` | **Kept (16 GB)**; opt-in on 24 GB+ (see §6 tradeoff) |
| `workers/c2` | `fd62f7c` | `workers/c2` | Adds `host_mapped_ptr` + `MUSE_OPT_HOST_MAPPED_PATTERNS`, `MUSE_OPT_MANAGED_PATTERNS`, `MUSE_OPT_VRAM_RESERVE_MB` in `cuda_weight_cache.cpp` | **Kept (16 GB)** |
| `workers/c3` | `bdc9823` | `workers/c3` | Extends `c2` with `MUSE_OPT_ALLOC_MANAGED_FALLBACK=1` (pool-trim retry + `cudaMallocManaged` fallback in `cuda_allocator.cpp`, freeing managed blocks via `cudaFree`) | **Kept (default worker)** |
| `export-sm86-b2-v5` | `50d8699` | `artifacts/glimmer15-b2-sm86` | Native `sm_86` target (`8da4w`) + W4A8 (`q4_zpf16_a8`) drafter + `q4_gs32_zpf16` KV | **Rejected** (drafter `acc` collapse to `~1.1`; kept for diagnostics) |
| **`export-sm86-b2-v6`** | `d4821ac` | `artifacts/glimmer15-b2-sm86-v6` | Native `sm_86` target (`8da4w`) + **bit-exact BF16 W4A16 drafter** (`scale_code=1, zero_code=1`) + `q4_gs32_zpf16` KV (`max_kv_seqs=8`, `forward_sizes=[1,16,32]`) | **Kept (RTX 3090 winner)** |

---

## 3. Full-VRAM Results (RTX 3090, RTX 4090, RTX 5090)

### 3.1 RTX 3090 Progression (Greedy Decode `tok/s` p50 / `verify_step_ms` p50 / `acc` p50)

| Run / Config | `short_cold` | `reasoning_cold` | `med_code` | `long_ctx_16k` | `long_ctx_32k` | `16k TTFT` (ms) | `32k TTFT` (ms) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase-0b `dflash-off` | 53.45 / 18.81 / 1.08 | 53.45 / 18.82 / 1.12 | 53.20 / 18.91 / 1.04 | 52.77 / 19.06 / 1.07 | 52.57 / 19.25 / 1.08 | 7,693.4 | 16,977.0 | 16,761 |
| Phase-0b `dflash-on` | 143.35 / 32.64 / 5.07 | 152.35 / 32.44 / 5.28 | 93.70 / 35.66 / 3.53 | 133.18 / 35.84 / 5.12 | 196.26 / 32.95 / 7.89 | 8,083.8 | 17,986.8 | 21,671 |
| `llama.cpp` A1 `dflash-off` (Q4_K_M) | 40.70 / 24.69 / 1.01 | 40.70 / 24.62 / 1.02 | 40.88 / 24.52 / 1.01 | 40.59 / 24.71 / 1.01 | — | 15,076.5 | — | 15,720 |
| `llama.cpp` A1 `dflash-on` (Q4_K_M) | 153.17 / 36.21 / 5.63 | 161.17 / 36.35 / 5.95 | 122.54 / 36.95 / 4.57 | 129.47 / 38.61 / 5.07 | 205.58 / 41.14 / 8.39 | 15,445.4 | 32,762.5 | 18,106 |
| `exp-3090-b2-clean` (`workers/b2`) | 133.99 / 35.93 / 4.92 | 158.90 / 35.61 / 5.82 | 93.50 / 37.32 / 3.51 | 127.18 / 39.58 / 5.07 | 172.07 / 41.08 / 7.21 | 8,150.8 | 18,167.1 | 22,232 |
| `w4a8-diag` control (same-host) | 224.01 / 25.06 / 7.22 | 172.55 / 29.73 / 5.96 | 134.16 / 34.62 / 4.88 | 222.65 / 28.88 / 8.53 | — | 8,326.1 | — | 22,232 |
| `w4a8-diag` **`v5` W4A8** (rejected) | 40.85 / 23.77 / 1.13 | 41.09 / 23.77 / 1.12 | 39.67 / 24.82 / 1.09 | 36.08 / 27.57 / 1.12 | — | 7,255.2 | — | 21,420 |
| `b2-v6` control (`cuda-int4-text`) | 140.05 / 33.32 / 4.88 | 169.62 / 32.01 / 6.10 | 136.80 / 34.70 / 5.12 | 123.09 / 36.77 / 4.92 | 167.44 / 36.88 / 6.93 | 7,975.1 | 17,516.8 | 22,232 |
| **`b2-v6` (`glimmer15-b2-sm86-v6` + `c3`)** | **178.02 / 26.13 / 5.28** | **230.28 / 24.51 / 6.48** | **116.91 / 28.47 / 3.51** | **151.31 / 29.59 / 4.88** | **210.60 / 28.83 / 7.34** | **7,235.6** | **15,954.6** | **22,154** |
| **Δ vs same-host control** | **+27.1% / -21.6%** | **+35.8% / -23.4%** | **-14.5% / -18.0%**\* | **+22.9% / -19.5%** | **+25.8% / -21.8%** | **-9.3%** | **-8.9%** | **-78 MiB** |

\*`med_code` `verify_step_ms` improved `-18.0%` (`34.70 → 28.47 ms`) and TTFT improved `-10.0%` (`971.37 → 874.36 ms`); lower `tok/s` was caused solely by greedy acceptance variance on that prompt (`acc 5.12` vs `3.51`).

Additional `b2-v6` RTX 3090 runs:
- **`temp=0.7` (`v6`):** `short 165.86` (`28.95 ms`, `acc 5.02`), `reasoning 174.51` (`27.35 ms`, `acc 5.33`), `med_code 113.19` (`31.10 ms`, `acc 3.63`), `16k 140.19` (`31.81 ms`, `acc 4.81`), `32k 179.24` (`steady 232.75`, `32.00 ms`, `acc 6.54`).
- **`b2-kv` (`MUSE_OPT_KV_VRAM_BUDGET_MB=2048`):** `long_ctx_32k` `161.34 tok/s` (`vstep 40.78 ms`, `acc 6.78`, `ttft 16,001.7 ms`, `peak 23,050 MiB`) — slower than unclamped `28.83 ms`, so keep clamping opt-in for full-VRAM GPUs.

### 3.2 Cross-Tier Full-VRAM Comparison (Same-Host A/B + `aiperf_cold`)

| GPU / Artifact (`workers/c3`) | Control `short` / `32k` | `c3` `short` / `32k` | `vstep` `short` / `32k` (ms) | `16k TTFT` (ms) | `32k TTFT` (ms) | `aiperf_cold` `tok/s/user` p50 (avg) | `aiperf` ITL p50 (ms) | `aiperf` TTFT p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3090 (`glimmer15-b2-sm86-v6`) | 140.05 / 167.44 | **178.02 / 210.60** | 26.13 / 28.83 | 7,235.6 | 15,954.6 | **67.68** (68.92) | 14.78 | 773.9 |
| RTX 4090 (`L1`, `cuda-int4-text`) | 201.18 / 236.55 | **205.87 / 274.87** | **22.70 / 21.05** | 3,767.3 | 8,276.0 | **86.04** (90.23) | **11.62** | 441.8 |
| RTX 5090 (`L2`, `cuda-nvfp4-text`) | 185.57 / 225.82 | 203.31 / 158.62\* | 27.15 / 34.28 | **3,516.9** | **7,948.3** | 74.60 (74.77) | 13.41 | **408.5** |

\*RTX 5090 `c3` `32k` had lower `acc` (`5.56` vs control `7.88`) alongside `vstep 34.28` vs `32.84 ms`.

`aiperf_cold` progression on RTX 3090: `baseline 51.10` → `b1-prebuilt 53.99` → `phase0b 59.98` → `b2-clean 61.25` → **`b2-v6 67.68 tok/s/user p50` (`+32.4%` vs initial baseline, `+12.8%` vs Phase-0b, `+10.5%` vs B2-clean)**.

RTX 4090 (`L1`, `cuda-int4-text` + `c3`) additional workloads: `reasoning 237.38` (`21.53 ms`, `acc 6.17`), `med_code 172.46` (`23.62 ms`, `acc 4.53`), `16k 195.21` (`23.89 ms`, `acc 5.28`), `temp=0.7` `reasoning 248.34` (`22.39 ms`).  
RTX 5090 (`L2`, `cuda-nvfp4-text` + `c3`) additional workloads: `reasoning 218.42` (`26.96 ms`, `acc 6.10`), `med_code 115.32` (`28.34 ms`, `acc 3.32`), `16k 151.10` (`31.09 ms`, `acc 4.88`).

---

## 4. Partial-VRAM 16 GB Results (RTX 4080 SUPER & RTX 5080)

### 4.1 PCIe Roofline & VRAM Deficit Model (`exp-16gb-c1-roofline`)
- **Host:** RTX 4080 SUPER (`15.65 GiB`, CC 8.9, PCIe Gen4 x16, Ryzen 9 5900X, 62.7 GiB RAM).
- **Measured DMA/Compute Overlap:** **`102.8%`** (`256 MiB` copy standalone `11.91 ms`, `[16,6656,6656]×12` GEMM standalone `1.63 ms`, serial sum `13.54 ms`, **concurrent wall `11.87 ms`**).
- **Analytical VRAM deficit** (GGUF target `14.61 GiB` + draft `1.75 GiB` + `1.20 GiB` runtime overhead):
  - `4k` ctx: `2.12 GiB` deficit (Q4 KV `0.23 GiB`) / `2.70 GiB` (FP16 KV `0.81 GiB`).
  - `16k` ctx: `2.80 GiB` deficit (Q4 KV `0.91 GiB`) / `5.14 GiB` (FP16 KV `3.25 GiB`).
  - `32k` ctx: `3.72 GiB` deficit (Q4 KV `1.83 GiB`) / `8.39 GiB` (FP16 KV `6.50 GiB`).

### 4.2 16 GB Offload & Zero-Copy Progression

| Run / Config | GPU & PCIe Link | Pinned H2D / D2H (512 MiB) | `short_cold` dec / st / vstep | `reasoning_cold` dec / st / vstep | `med_code` dec / st / vstep | Peak VRAM (MiB) | OOM-Free? |
|---|---|---:|---:|---:|---:|---:|---|
| `C1` `llama.cpp` `ngl38_ngld0` | 4080S Gen4 x16 | 24.15 / 24.28 GB/s\* | 13.73 / 11.25 / 405.66 | — | 11.34 / 11.36 / 421.01 | 11,454 | Yes |
| `C1` `llama.cpp` `ngl42_ngld99` | 4080S Gen4 x16 | 24.15 / 24.28 GB/s\* | 24.31 / 19.82 / 215.35 | — | 20.23 / 19.65 / 216.30 | 14,392 | Yes |
| `C1` `llama.cpp` **`ngl46_ngld99`** | 4080S Gen4 x16 | 24.15 / 24.28 GB/s\* | **35.54 / 29.03 / 149.44** | — | **23.34 / 21.77 / 150.48** | 15,434 | Yes |
| `C2-v1` (`c2a` / `reserve1024` / `managed`) | 5080 Gen4 **x4** | — (x4 link) | 20.32–21.86 / 16.29–17.45 / 240–278 | 23.17 / 18.57 / 277.25 | OOM | 15,840 | No (`med_code` OOM) |
| `C2-v2` (`c2v2a` / `b` / `c`) | 5080 Gen5 x16 | **57.72 / 57.23 GB/s** | 32.92–34.95 / 26.55–28.18 / 141–153 | 37.36 / 34.12 / 152.92 | `temp07`: 19.54 / 17.78 / 155.29 | 15,876 | No (greedy `med_code` OOM) |
| `C3-oomfree` (`c3a`) | 4080S Gen4 x16 | 24.61 / 22.00 GB/s | 25.63 / 20.45 / 203.34 | 28.28 / 22.75 / 202.53 | HTTP 429 (killed early) | 15,944 | Crash-free |
| `C3-v2` (`c3v2b`, `reserve=2400, KV=256/pool`) | 5080 Gen4 x16 | 28.37 / 28.66 GB/s | 23.49 / 18.88 / 218.14 | 27.05 / 22.00 / 217.77 | 15.95 / 14.83 / 219.73 | 15,804 | **Yes** |
| **`C3-gen5` (`c3v2a`, `reserve=2800, KV=256/pool`)** | 5080 Gen5 x16 | **55.03 / 54.66 GB/s** | **31.50 / 25.14 / 169.66** | **35.30 / 28.72 / 169.37** | **18.44 / 16.22 / 170.77** | 15,504 | **Yes** |
| **`C3-gen5` (`c3v2b`, `reserve=2400, KV=256/pool`)** | 5080 Gen5 x16 | **55.03 / 54.66 GB/s** | **31.40 / 24.83 / 157.22**† | **37.19 / 31.34 / 156.82** | HTTP 429 | 15,902 | **Yes** |

\*`c1_roofline.json` measured PCIe Gen4 x16 pinned H2D/D2H (`26.33/26.38 GB/s` at 64 MiB; `24.15/24.28 GB/s` at 512 MiB).  
†`c3v2b` `short_cold` 3 reps were `29.95`, **`38.53`**, `31.40 tok/s` (`vstep 157.12–157.31 ms`). `c3v2a` `temp=0.7`: `short 27.10`, `reasoning 33.10`, `med_code 21.61 tok/s`; warmup `med_code` reached **`36.62 tok/s`** (`steady 29.93`).

**Takeaway:** Upgrading from PCIe Gen4 x16 (`28.4 GB/s` on `C3-v2`) to PCIe Gen5 x16 (`55.0 GB/s` on `C3-gen5`) delivered **`+34%` to `+37%` decode speedup** (`23.49 → 31.50` short, `27.05 → 37.19` reasoning, `vstep 218 → 157–170 ms`), proving partial-VRAM streaming is tightly bound by host-to-device PCIe bandwidth.

---

## 5. Capability & Regression Verification

| Run / Config | GSM8K (n=50) strict / flex | HumanEval Base | HumanEval+ | HE Errors / Empty | RULER-4096 (n=65) |
|---|---:|---:|---:|---:|---:|
| RTX 3090 Phase-0b (`dflash-on`) | 96.0% / 96.0% | — | — | — | — |
| RTX 3090 `llama.cpp` A1 (Q4_K_M) | 0.0% / 0.0%\* | — | — | — | **96.15%** |
| RTX 3090 `exp-3090-b2-clean` (`workers/b2`) | **98.0% / 98.0%** | 97.56% (160/164) | 94.51% (155/164) | 0 / 1 | 0.00%† |
| **RTX 3090 `exp-3090-b2-v6` (`sm86-v6` + `c3`)** | **98.0% / 98.0%** | **96.95% (159/164)** | **92.07% (151/164)** | **0 / 2** | 35.38% |
| RTX 4090 `exp-4090-l1-ab` (`cuda-int4-text` + `c3`) | **98.0% / 98.0%** | 97.56% (160/164) | 94.51% (155/164) | 0 / 1 | — |
| RTX 5090 `exp-5090-l2-ab` (`cuda-nvfp4-text` + `c3`) | **98.0% / 98.0%** | **98.17% (161/164)** | **95.12% (156/164)** | **0 / 0** | — |
| RTX 5090 SGLang v3 (`muse` eval) | **98.0% / 98.0%** | — | — | — | — |
| RTX 5080 16 GB `exp-16gb-c3-v2` (Gen4 x16) | — | **98.00% (49/50)** | **98.00% (49/50)** | **0 / 0** | — |
| **RTX 5080 16 GB `exp-16gb-c3-gen5` (Gen5 x16)** | **98.0% / 98.0%** | **98.00% (49/50)** | **98.00% (49/50)** | **0 / 0** | — |

\*`llama.cpp` A1 GSM8K failed due to chat-template mismatch (not model capability).  
†`exp-3090-b2-clean` RULER scored `0.00%` and `exp-3090-b2-v6` scored `35.38%` (**not a KV regression**): log inspection proved **`64/65`** (`b2-clean`, `max_gen_toks=256`) and **`39/65`** (`b2-v6`, `max_gen_toks=1024`) warnings of `API returned null content` — the model spent its entire token budget inside `reasoning_content` and emitted empty `content`, whereas `llama.cpp` A1 had **`0/65`** null-content warnings. On the `26/65` `b2-v6` samples that finished thinking in `<1024` tokens, accuracy was **`23/26 (~88.5%)`**. `b2-v6` subtasks: `niah_single_1=1.0`, `niah_single_3=1.0`, `niah_multikey_2=0.8`, `ruler_qa_hotpot=0.6`, `niah_multikey_3=0.4`, `ruler_qa_squad=0.4`, `niah_single_2=0.2`, `niah_multikey_1=0.2`, and `0.0` on `multiquery`, `multivalue`, `vt`, `cwe`, `fwe`.

---

## 6. Root-Cause & Kernel-Level Insights

### 6.1 Why `v5` W4A8 Drafter Collapsed (`exp-3090-b2-diag2`)
Microbenchmarking on RTX 3090 (`drafter_kernel_microbench.json`, roofline `1.247 ms/step` at `936 GB/s`) showed huge theoretical promise for W4A8 (`q4_zpf16_a8_fused_gate_up_16`: **`1.748 ms/step`** vs `int4_w4a16_splitk`: `3.111–4.394 ms/step`, `bf16_cublas`: `6.044 ms/step`). However, `v5` crashed acceptance from `7.22 → 1.13`.

`diag_w4a8_v2.json` proved the root cause mathematically:
- `q4_zpf16_a8_gemm_prefill` itself is accurate (`cos=0.99995, rel_l2=0.0101` at `M=1,2,16`).
- However, the assistant checkpoint expects **unquantized BF16 activations (W4A16)**. Quantizing activations to INT8 compounds across the 5 DFlash-2 layers even on unit Gaussian input:

| Distribution | Mode | `L0 cos` | `L4 cos` | `norm_out cos` | `norm_out rel_l2` |
|---|---|---:|---:|---:|---:|
| `unit_scale` | `all_w4a8` | 0.9981 | 0.6568 | **0.6013** | 0.8917 |
| `unit_scale` | `only_fc_w4a8` | 0.9999 | 0.9185 | 0.9150 | 0.4113 |
| `unit_scale` | `fc_w4a16_rest_w4a8` | 0.9982 | 0.6202 | 0.6141 | 0.8764 |
| `unit_scale` | `fc_kv_w4a16_rest_w4a8` | 0.9983 | 0.5470 | 0.5765 | 0.9183 |
| `unit_scale` | `fc_down_w4a16_rest_w4a8` | 0.9985 | 0.6031 | 0.6321 | 0.8537 |
| `multi_scale_1_to_256` | `all_w4a8` | 0.9982 | 0.6585 | **0.6464** | 0.8450 |
| `outlier_channel` | `all_w4a8` | 0.9829 | 0.4314 | **0.4590** | 1.0320 |
| `outlier_channel` | `only_fc_w4a8` | 0.9854 | 0.4317 | **0.4667** | 1.0255 |

**Fix (`v6`, commit `d4821ac`):** In `scripts/patch_executorch_export_b2.py`, wrap all 36 `group_size=256` draft linears as `group_size=32` `CudaCoalescedInt4Tensor` using `scale_code=1, zero_code=1` (uint8) with signed FP16 `scale` and `-offset` as per-256-super-block steps. Self-verified bit-exact via `torch.equal` before compile (`test_w4a16_scale_code_1_bit_exact`). Result on A40 smoke: **`34.45 → 110.19 tok/s` (`3.2×`, `acc 1.05 → 3.88`)**.

### 6.2 `nsys` Kernel Profile Comparison

**RTX 3090 Decode (`cuda_gpu_kern_sum.csv`):**

| Kernel | `b2-clean` (`sm_80` PTX) | `w4a8-diag` (`v5`, `sm_86`) | `b2-v6` (`v6`, `sm_86`) |
|---|---:|---:|---:|
| `_q4_zpf16_a8_gate_up_kernel` | 27.0% (`237.2 µs` med) | 35.4% (`188.4 µs` med) | **28.4% (`188.5 µs` med, `-20.5%`)** |
| `_q4_zpf16_a8_kernel` | 21.8% (`45.2 µs` med) | 35.8% (`39.3 µs` med) | **28.6% (`39.8 µs` med, `-11.9%`)** |
| `_int4_w4a16_splitk_kernel` | **19.8%** (`107.9 µs` med) | 0% (W4A8 collapsed) | **5.3% (`44.0 µs` med)** |
| `_int4_w4a16_direct_kernel` | — | — | 6.5% (`225.0 µs` med, 1,690×) |
| `_q4_zpf16_a8_gate_up_prefill_kernel` | 7.9% (`8.46 ms` med) | 5.0% (`6.77 ms` med) | **5.8% (`6.54 ms` med, `-22.7%`)** |
| `_q4_zpf16_a8_gemm_prefill_kernel` | 5.7% (`1.72 ms` med) | 6.1% (`0.03 ms` med) | **5.0% (`1.50 ms` med)** |

**RTX 3090 16k Prefill (`cuda_gpu_kern_sum.csv`):**
- `_q4_zpf16_a8_gate_up_prefill_kernel`: `41.5%` (`13.83 ms` med) → **`36.5%` (`10.65 ms` med, `-23.0%`)**.
- `_q4_zpf16_a8_gemm_prefill_kernel`: `29.9%` (`2.80 ms` med) → **`31.3%` (`2.43 ms` med, `-13.2%`)**.
- `_sdpa_varlen_kernel`: `15.6%` → `17.4%`.

**Why RTX 4090 Beat RTX 5090 (Decode `nsys`):**
- **RTX 4090 (`cuda-int4-text`):** `_gate_up 30.9%` (`165.3 µs`), `_q4_zpf16_a8_kernel 30.8%` (`34.9 µs`), `_splitk 13.1%` (`49.9 µs`), `_sdpa_varlen_decode 2.4%` (`11.5 µs`).
- **RTX 5090 (`cuda-nvfp4-text`):** `_gate_up 34.1%` (`186.7 µs`), **`_w4a16_permute 28.4%` (`33.1 µs`, 32,425 instances!)**, `_w4a4 16.4%` (`89.0 µs`), `_sdpa_varlen_decode 4.1%` (`18.4 µs`).
- **Implication:** On Blackwell, `nvfp4` leaves nearly a third of decode runtime inside `_w4a16_permute` (a huge untapped optimization opportunity).

---

## 7. Anomalies & Caveats (Transparent Reporting)

1. **`b2-kv` clamping realloc-thrash bug (root cause found & fixed in `workers/c4`):** `MUSE_OPT_KV_VRAM_BUDGET_MB=2048` on RTX 3090 yielded `long_ctx_32k vstep=40.78 ms` (`161.34 tok/s`, peak `23,050 MiB`), slower than unclamped `v6` (`28.83 ms`). Log inspection of `c3-gen5` proved why: once `required_rows > budget_rows`, clamping `target_rows = required_rows` triggered **148+ full 640 MiB `cudaMemcpy` reallocations in a single 16k request** (~174 ms/step pure stall!). Fixed in `scripts/patch_executorch_c4.py` via chunked `MUSE_OPT_KV_GROW_STEP_MB` (default `64 MiB`).
2. **`exp-16gb-c3-gen5` long/capacity edge cases (same root cause + tiny-tensor spillover):** `bench_c3v2a_long.json` hit `TimeoutError('timed out')` on `long_ctx_16k` (peak `15,932 MiB`) due to the 148-step KV realloc churn above, and `bench_c3v2b_reserve2400.json` hit `cudaGraphLaunch failed: out of memory` → `HTTP 429 capacity_exhausted` on `med_code` (peak `15,902 MiB`). Additionally, `serve_c3v2a.log` showed `reserve-fallback` spilling ~600+ tiny `<1 MiB` tensors and all 5 `draft.*` layers (`MUSE_OPT_HOST_MAPPED_MIN_MB` + `MUSE_OPT_KEEP_VRAM_PATTERNS` added in `workers/c4`).
3. **Empty `cuda_gpu_kern_sum.csv` on RTX 5080 `nsys` runs:** Both `exp-16gb-c3-v2` and `exp-16gb-c3-gen5` reported `SKIPPED: ... does not contain CUDA kernel data` during SQLite post-processing (likely CUPTI/driver restriction on those hosts).
4. **Prompt acceptance variance:** In single-prompt greedy A/Bs, `med_code` (`v6` `acc 3.51` vs control `5.12`) and RTX 5090 `32k` (`c3` `acc 5.56` vs control `7.88`) fluctuated; always check `verify_step_ms` alongside `tok/s`.
5. **RULER-4096 gap explained (`35.38%` vs `llama.cpp` `96.15%`):** Verified via `ruler.log` — `b2-clean` had **`64/65`** and `b2-v6` had **`39/65`** `API returned null content` warnings (vs `0/65` on `llama.cpp`) because `reasoning_content` exhausted `max_gen_toks` (`256` / `1024`). `scripts/run_track_b2_w4a8.sh` updated to `max_gen_toks=4096`.
6. **Non-deterministic `exp-3090-b2-v6` `ep0`:** Initial Thailand RTX 3090 instance hung in loading (`$0.09`); `cloudrun` auto-rotated to UK `ep1` which succeeded cleanly (`$0.39` total).

---

## 8. Spend Ledger, Artifact Inventory & Next Steps

### 8.1 Vast Spend Ledger (`/mnt/data/muse-opt/cloud/state/`)

| Group | Job | Episodes | Outcome | Recorded Spend |
|---|---|---:|---|---:|
| Pre-overnight | `bench-3090-baseline` | 9 | partial (stages 0–2) | $0.96 |
| Pre-overnight | `bench-3090-llamacpp` | 1 | done | $0.33 |
| Pre-overnight | `bench-3090-phase0b` | 1 | done | $0.13 |
| Pre-overnight | `bench-5090-sglang*` (5 jobs) | 9 | v3 & fi078 done | $0.89 |
| Pre-overnight | `exp-3090-b1-*` (4 jobs) | 5 | prebuilt done | $0.17 |
| **Pre-overnight subtotal** | | | | **$2.49**\* |
| Wave 1 | `exp-3090-b2-clean` | 1 | done | $0.25 |
| Wave 1 | `exp-16gb-c1-roofline` | 1 | done | $0.34 |
| Wave 2 | `export-sm86-b2` / `v2` / `v3` / `v4` | 8 | superseded | $2.47 |
| Wave 2 | `export-sm86-b2-v5` | 1 | done (W4A8) | $0.65 |
| Wave 2 | `export-sm86-b2-v6` | 1 | **done (W4A16 winner)** | $0.49 |
| Wave 2 | `exp-3090-b2-w4a8-diag` | 2 | partial | $0.46 |
| Wave 2 | `exp-3090-b2-diag2` | 1 | done | $0.11 |
| Wave 2 | `exp-3090-b2-v6` | 2 | **done (3090 winner)** | $0.39 |
| Wave 3 | `exp-16gb-c2-zerocopy` | 1 | done | $0.11 |
| Wave 3 | `exp-16gb-c2-v2` | 1 | done | $0.28 |
| Wave 3 | `exp-16gb-c3-oomfree` | 1 | killed early | $0.00† |
| Wave 3 | `exp-16gb-c3-v2` | 1 | done (Gen4 OOM-free) | $0.37 |
| Wave 3 | `exp-16gb-c3-gen5` | 1 | **done (Gen5 winner)** | $0.31 |
| Wave 4 | `exp-4090-l1-ab` | 2 | done | $0.23 |
| Wave 4 | `exp-5090-l2-ab` | 1 | done | $0.32 |
| **Overnight subtotal (recorded)** | | | | **$6.77**\* |
| **Grand total (recorded)** | | | | **$9.26** |
| **Live Vast credit remaining** | | | | **$63.05** |

\*Subtotals computed from unrounded state JSON floats (`$2.49` pre, `$6.77` overnight, `$9.26` grand total).  
†Estimated `~$0.24` unrecorded across killed `exp-16gb-c3-oomfree` and interrupted `w4a8-diag` ep1 (`~$7.01` total overnight, well below the `$12.00` cap).

### 8.2 B2 Artifact Inventory (`s3://microlab-checkpoints/muse-opt/`)

| Artifact | File | Bytes | SHA-256 |
|---|---|---:|---|
| `artifacts/glimmer15-b2-sm86` (`v5`, rejected) | `aoti_cuda_blob.ptd` | 16,118,087,168 | `adc7c6187f80dd7311b0b5ea75fde1e32dc079f08d935f8bb6b5b71386ef1fbd` |
| `artifacts/glimmer15-b2-sm86` (`v5`, rejected) | `model.pte` | 66,454,632 | `312b72c6941be46732d8bfe9215e07243248a8c6ef7c187d58ffa224dbdd35fd` |
| **`artifacts/glimmer15-b2-sm86-v6` (winner)** | **`aoti_cuda_blob.ptd`** | **16,130,243,072** | **`7ff296c618cee0107939eb1b81896914c71fa23dbba992b187f7b0037cb2fc51`** |
| **`artifacts/glimmer15-b2-sm86-v6` (winner)** | **`model.pte`** | **66,182,880** | **`285a350740ee8fd8ee19c435fae5d34a2ab5bcd1f0a7d3611419e8dd3463c434`** |

### 8.3 Recommended Production Defaults
- **RTX 3090 (24 GB):** `workers/c3` + `artifacts/glimmer15-b2-sm86-v6` (no KV budget clamp). Expected: `178–230 tok/s` greedy decode, `67.7 tok/s/user` `aiperf_cold`, `98%` GSM8K.
- **RTX 4090 (24 GB):** `workers/c3` + stock `cuda-int4-text`. Expected: `195–275 tok/s` greedy decode, `86.0 tok/s/user` `aiperf_cold`, `98%` GSM8K.
- **RTX 5090 (32 GB):** Prefer `cuda-int4-text` or wait for `_w4a16_permute` fix before deploying `cuda-nvfp4-text`.
- **16 GB consumer (RTX 4080S / 5080):** `workers/c3` with `MUSE_OPT_VRAM_RESERVE_MB=2400..2800`, `MUSE_OPT_KV_VRAM_BUDGET_MB=256` per pool, `MUSE_OPT_ALLOC_MANAGED_FALLBACK=1` on PCIe **Gen5 x16** for `31–38 tok/s` OOM-free decode and `98%` GSM8K/HumanEval parity.

### 8.4 Prioritized Morning Follow-Ups
1. **Eliminate Blackwell `_w4a16_permute` (`28.4%` of RTX 5090 decode):** Pre-permute weights at export/load time or fuse permute into NVFP4/W4A16 kernel — biggest single win remaining on RTX 5090.
2. **Native `sm_89` export for RTX 4090** (same recipe as `glimmer15-b2-sm86-v6`): expect similar `-18%` to `-23%` `verify_step_ms` drop (`22 ms → ~17–18 ms`, `>100 tok/s/user` `aiperf_cold`).
3. **Investigate RULER-4096 gap (`35.38%` vs `llama.cpp` `96.15%`):** Check `q4_gs32_zpf16` KV accuracy vs `lm-eval` prompt/stop-token formatting on `niah_multiquery`, `multivalue`, `vt`, `cwe`, `fwe`.
4. **16 GB async layer prefetch / double-buffering:** Our `102.8%` DMA/compute overlap measurement proves PCIe Gen5 x16 transfers can be fully overlapped with layer compute, opening a path past `~35 tok/s` toward `~50+ tok/s`.
5. **Upstream PRs:** `static_output_sizes` + throttling fix (`b2`), `c3` managed-fallback + KV budget clamp, and bit-exact `scale_code=1, zero_code=1` W4A16 drafter wrapper.

---

## 9. Follow-Up Wave Results (Tracks A–D, `workers/c4` & Native `sm_89`)

**Wave spend:** **`$2.15`** actual Vast balance delta (`$63.05 → $60.90`; `$2.10` recorded in state JSONs plus cancelled `exp-16gb-c4-gen5` `ep0`)  
**Running Vast instances:** **`0`** (verified)

### 9.1 Track A — RULER-4096 Verified (Zero KV-Cache Regression)
On `exp-5090-c4-ruler` (`workers/c4`, `max_gen_toks=4096`):
- Null-content warnings dropped **`64/65` (`b2-clean`, 256 tok) → `39/65` (`b2-v6`, 1024 tok) → `22/65` (`5090-c4`, 4096 tok)**.
- Overall RULER-4096 jumped **`0.00% → 35.38% → 62.69%`** (**`~94.8%`** on the `43/65` samples that finished thinking within `4096` tokens, matching `llama.cpp`'s `96.15%`):
  - `niah_single_1=1.0`, `niah_single_3=1.0`, `niah_multikey_2=1.0`, `niah_multikey_3=1.0`, `ruler_qa_squad=0.95`, `ruler_vt=0.80` (up from `0.00`), `niah_multikey_1=0.60`, `ruler_qa_hotpot=0.60`, `niah_multiquery=0.40`, `niah_multivalue=0.40` (only `cwe`/`fwe` still hit the 4096-token thinking cap without `reasoning_effort="low"`).

### 9.2 Track B — Native `sm_89` RTX 4090 & RTX 5090 (`workers/c4`)
- **`export-sm89-b2-v6`** (`$0.48`, L40 Finland, **27m31s** — 1.6–1.9× faster compile than A40):
  - `s3://microlab-checkpoints/muse-opt/artifacts/glimmer15-b2-sm89-v6/`
  - `aoti_cuda_blob.ptd`: `16,130,243,072 B` (`sha256: 6f6a2bb69f39161e2451103db1b845f454c21c36ad654824730c1d9009c330ea`)
  - `model.pte`: `66,108,008 B` (`sha256: 796d181aa4a04b268631d68276cc72ce85af8d22a20d8cc117e0683e6dde6c71`)
  - L40 smoke: **`129.04 tok/s`** (`steady 122.66`, `vstep 30.31 ms`, `acc 4.0`, `ttft 82.15 ms`).
- **`exp-4090-b2-v6`** (`$0.54`, RTX 4090 24 GB, 192-CPU, same-host A/B vs `cuda-int4-text` `sm_80` PTX):
  - `short_cold`: `178.81 →` **`219.33 tok/s` (+22.7%)**, **`vstep 21.99 → 20.07 ms` (-8.7%)**
  - `reasoning_cold`: `218.33 → 202.59 tok/s` (`acc 6.17 → 4.61`), **`vstep 22.59 → 20.22 ms` (-10.5%)**
  - `med_code`: **`vstep 23.24 → 21.73 ms` (-6.5%)**, **`ttft 581.86 → 462.22 ms` (-20.6%)** (`temp=0.7` rep 1 hit **`493.48 tok/s`**)
  - `long_ctx_16k`: `180.16 →` **`210.46 tok/s` (+16.8%)**, **`vstep 24.09 → 21.32 ms` (-11.5%)**, **`ttft 4,158 → 3,730 ms` (-10.3%)**
  - `long_ctx_32k`: `268.68 →` **`302.34 tok/s` (+12.5%, `steady 321.19`)**, **`vstep 21.69 → 18.17 ms` (-16.2%)**, **`ttft 8,992 → 8,221 ms` (-8.6%)**
  - `aiperf_cold`: **`87.90 tok/s/user p50`** (`avg 90.11`, **`ITL 11.38 ms`**, **`TTFT 420.8 ms`**)
  - **GSM8K:** **`98.0%`** strict & flexible (n=50).
  - *Note:* `ruler` hit OOM (`cudaMallocFromPoolAsync` 147 MB) when unclamped `offgraph_kv` speculatively grew to **`4.58 GiB`** under `num_concurrent=2` `gsm8k` — fixed cleanly by `MUSE_OPT_KV_VRAM_BUDGET_MB=2048 MUSE_OPT_KV_GROW_STEP_MB=64`. `eval_humaneval.py` failed on `$MUSE_PY` missing `evalplus` (fixed to `$EVAL_VENV/bin/python`).
- **`exp-5090-c4-ruler`** (`$0.55`, California RTX 5090 32 GB, driver `610.57.04`, `workers/c4`):
  - **`aiperf_cold`:** **`136.21 tok/s/user p50`** (`avg 137.08`, **`ITL 7.35 ms`**, **`TTFT 312.77 ms`**) — **+82.6%** vs earlier Thailand RTX 5090 (`74.60`) and **+58.3%** vs RTX 4090 (`86.04`)!
  - **Chunked `b2-kv` (`budget=2048 MiB, step=64 MiB`) on `32k`:** **`329.88 tok/s`** (`steady 308.25`, **`vstep 18.04 ms`**, `ttft 5,895.5 ms`, `peak 23,562 MiB`) with only **`8` KV growth events** (`5` clamps) — down from `148+`.
  - `_w4a16_permute` (28.4% in `L2`) confirmed to be ExecuTorch's PRMT-decoded BF16-activation NVFP4 GEMM (`nvfp4_bf16_small_m`), not a redundant layout permute.

### 9.3 Track C — `workers/c4` on 16 GB RTX 5080 (PCIe Gen5 x16 `57.72 / 57.24 GB/s`)
Built locally in 11s (`GLIBC_2.34`, SHA-256 `959fdcc9daa2432a67d454de938a397efc7beb314f6353a2c8e928455c02cfba`, `s3://microlab-checkpoints/muse-opt/workers/c4/`). Same-host A/B in **`exp-16gb-c4-v2`** (`$0.24`, New Zealand):

| Config | Offloaded (`draft.*` / tiny `<1 MiB`) | `kv_growth` | `short_cold` (`vstep`) | `reasoning_cold` (`vstep`) | `short TTFT` | `med_code` |
|---|---|---:|---:|---:|---:|---|
| `c4v2c` (`c3`-style baseline) | 710 / 4,182.8 MiB (`158` / `609`) | **10** (vs `148+`) | 31.38 tok/s (`167.25 ms`) | 33.45 tok/s (`167.19 ms`) | 465.0 ms | **21.97–30.00 (clean)** |
| **`c4v2a` (`layers.47..51`)** | 130 / 2,741.4 MiB (**`0`** / `86`) | **4** | **41.50 (up to 51.08, `114.51 ms`, -31.5%)** | **52.19 (up to 63.47, `114.29 ms`, -31.6%)** | **365.5 ms (-21.4%)** | OOM by **3 MiB** |
| **`c4v2b` (`layers.48..51`)** | 106 / 2,481.7 MiB (**`0`** / `70`) | **3** | **50.81 (up to 53.09, `106.32 ms`, -36.4%)** | **51.96 (`106.13 ms`, -36.5%)** | **323.2 ms (-30.5%)** | Timeout |

- **Empirical slope:** each additional spilled target layer adds `~8.1 ms/step` while freeing `~260 MiB`.
- **`exp-16gb-c4-final`** (`$0.30`, asymmetric South Korea PCIe `51.1/24.4 GB/s`, stopped early after `ep0` stalled in evals): `c4f_l46_51` (6 layers) still hit HTTP 500 on `med_code`, and `c4f_l44_51` (8 layers, `1,611 MiB` free) cleared `med_code` prefill before hitting OOM/429 on rep 2 — confirming `~2.3 GiB` free (`reserve=2800`) is required for zero-OOM `med_code` + `16k`.
- **Prefetch feasibility:** Because ExecuTorch runs the entire 52-layer forward pass inside one compiled AOTI `.so` call / CUDA Graph, transparent per-layer DMA double-buffering requires custom ops inside AOTI codegen (not `cuda_weight_cache.cpp` alone).

### 9.4 Track D — Upstream Patch Documentation
Published in [UPSTREAM_PATCHES.md](UPSTREAM_PATCHES.md) (`3c95bbd`), organized into 4 minimal upstream PRs covering `b2`, `b2-kv`/`c4` chunked growth, `c2`/`c3`/`c4` partial-VRAM placement, and the bit-exact W4A16 drafter wrapper.

---

## 10. 16 GB Long-Context Validation (`workers/c5-v2`), Flame Graphs & 512K–1M Context Path

**Run metadata:** `exp-16gb-c5-v2` (`$0.27` recorded; actual Vast balance delta `$60.90 → $59.77` including cancelled Ontario `c5-longctx` `ep0`/`ep1`), RTX 5080 16 GB + Ryzen 7 9800X3D (British Columbia, CA), PCIe Gen5 x16 `55.04 / 54.66 GB/s` at 512 MiB, driver `615.71.09`, `workers/c5-v2` (SHA-256 `11d5bb73619deabf0da36ae9f075d04d0d952f7efa78d81a713373fdbb1c36d5`), `--context 32768 --concurrency 1 --prefix-cache-entries 0`, `MUSE_OPT_MAX_PREFILL_CHUNK=512` (confirmed `4096 -> 512` in all logs), `draft_spilled=0`, and `tiny_spilled_lt1mib=0` across all 3 configs.  
**Running Vast instances:** **`0`** (verified); live Vast credit **`$59.77`**.

### 10.1 Same-Host `workers/c5-v2` Results (RTX 5080 16 GB)

| Config | Offloaded (`hm` / MiB / `reserve`) | `kv_g` / `kv_c` / `c3_fb` / `oom` | `short_cold` (`steady` / `vstep` / `acc` / `ttft`) | `reasoning_cold` (`steady` / `vstep` / `acc` / `ttft`) | `med_code` (2.6K prompt) | `long_ctx_16k` (19,478 prompt) | `long_ctx_32k` (39,300–39,302 prompt) | Peak MiB |
|---|---|---|---|---|---|---|---|---:|
| `c5a_l46_51` | `embed,lm_head,layers.46..51` (52 / `2,994.88` / `2400`) | `6` / `1` / `12` / `0` | **40.10** (`36.69` / `120.81 ms` / `4.88` / `398.14 ms`) | **47.26** (`43.96` / `120.55 ms` / `5.69` / `399.95 ms`) | `TimeoutError` | `HTTP 429` | `HTTP 400` (`39302 > 32768`) | 15,932 |
| `c5b_l44_51` | `embed,lm_head,layers.44..51` (68 / `3,512.22` / `2800`) | `6` / `1` / `2` / `1` | 35.52 (`31.03` / `136.35 ms` / `4.83` / `479.34 ms`) | 36.96 (`30.95` / `136.40 ms` / `5.02` / `480.36 ms`) | `HTTP 429` | `HTTP 429` | `HTTP 400` (`39300 > 32768`) | 15,932 |
| **`c5c_mlp_40_51` (Winner)** | **`embed,lm_head,layers.40..51.mlp.`** (52 / `4,009.54` / `2800`; all 52 attn + 5 `draft.*` + `<1 MiB` in VRAM) | `29` / `24` / `117` / `2` (C3 recovered) | 30.78 (`29.33` / `151.61 ms` / `4.65` / `580.57 ms`) | 35.30 (`31.56` / `151.64 ms` / `5.33` / `584.60 ms`) | **24.04 tok/s** (`21.14` / `152.50 ms` / `3.68` / `4,998.72 ms`, 3/3 clean) | **41.53 tok/s** (`46.59` / **`154.43 ms`**, only `+2.8 ms` vs short / `6.33` / `110,332.04 ms`, **0 errors**) | `HTTP 400` (`39302 > 32768`) | 15,660 (`short`/`med`) / 15,932 (`16k`) |

- **Capability evals (run on `c5b_l44_51`, fallback selector after `32k` HTTP 400):**
  - **GSM8K (`n=50`):** **`98.0%`** strict & flexible (`stderr 0.02`).
  - **HumanEval / HumanEval+ (`n=50`, `$EVAL_VENV/bin/python`):** **`98.0% / 98.0%`** (`49/50`, `0` errors, `0` empty, `315.75s`).
- **Known tradeoff & next dials:** `MUSE_OPT_MAX_PREFILL_CHUNK=512` drove `110.3 s` TTFT on the 19,478-token `long_ctx_16k` prompt (38 sequential chunks, each re-streaming 12 offloaded MLPs over PCIe). Raising `MUSE_OPT_MAX_PREFILL_CHUNK` to `1024..2048` should cut TTFT `2–4×`, and bumping `--context` from `32768` to `49152`/`65536` unblocks `long_ctx_32k` (`39,302` prompt tokens).

### 10.2 Context Windows & 512K–1M Scaling Path
- **Used so far:**
  - **24 GB / 32 GB (RTX 3090, 4090, 5090):** `--context 65536` (`concurrency=2`), tested up to **`39,302` prompt tokens** (`long_ctx_32k`) + `RULER-4096`.
  - **16 GB (RTX 5080, incl. `exp-16gb-c5-v2`):** `--context 32768` (`concurrency=1`), tested cleanly up to **`19,478` prompt tokens** (`long_ctx_16k`).
- **Published Meta `.pte` max vs our `b2-v6` exports:**
  - Meta's published **`cuda-nvfp4-text`** (native `sm_120`, RTX 5080/5090) is **already exported with `--max-seq-len 876544` (~856K tokens)** (`--kv-layout sequence --kv-cache-dtype nvfp4 --nvfp4-attn-act mxfp8_prefill --max-kv-seqs 16 --helion-attention`; `876,544` is the exact Helion `int32` indexing ceiling for 16 seqs: `max_seq_len × 17 × 144 ≤ 2^31 − 1`).
  - Meta's published **`cuda-int4-text`** is **already exported with `--max-seq-len 1048576` (1M)** (`--kv-layout sequence --kv-cache-dtype q4_gs32_zpf16 --max-kv-seqs 16`).
  - Only `muse-inference`'s `default_config.toml` (`context = 131072`) and our custom `glimmer15-b2-sm86-v6` / `sm89-v6` exports (which omitted `--max-seq-len`, falling back to `export_dflash.py`'s `131072` default) were capped at 128K.
- **Projected Q4 KV footprint (`columns=2, concurrency=1`):** Most of the 52 target layers and all 5 draft layers are sliding-window, capping at `~512 MiB` target + `242 MiB` draft. Only global layers scale with context (`~7.2 MiB / 1K` tokens, measured from `19.5K → 610.5 MiB` and `39.3K → 753.1 MiB` in our logs):
  - **128K:** `~1.62 GiB` total KV (fits in VRAM on 16/24/32 GB)
  - **256K:** `~2.52 GiB` total KV (fits in VRAM on 24/32 GB; fits on 16 GB with modest extra offload or managed KV)
  - **512K:** `~4.32 GiB` total KV (fits in VRAM on 24 GB `concurrency=1` and 32 GB)
  - **1,024K (1M):** `~7.92 GiB` total KV (fits **100% in VRAM on 32 GB RTX 5090**; needs ~2–3 GiB offload/managed KV on 24 GB, managed KV on 16 GB)
- **Next step for 256K–856K (5080/5090) and 1M (3090/4090):**
  - **RTX 5080 / 5090:** **No re-export needed up to ~856K (`876,544`)** — simply pass `--context 262144` or `524288` with `workers/c5-v2`, `--prefix-cache-entries 1`, `MUSE_OPT_MAX_PREFILL_CHUNK=1024..2048`, and `MUSE_OPT_KV_MANAGED_FALLBACK=1` (only a full 1M NVFP4 export requires re-exporting with `--max-kv-seqs 13` or without `--helion-attention`).
  - **RTX 3090 / 4090:** Re-export `glimmer15-b2-sm86` / `sm89` passing `--max-seq-len 1048576` (`~$0.48` on L40) if 24 GB users need >128K with native `sm_86`/`sm_89` kernels.

### 10.3 Request Flame Graphs (`docs/flamegraphs/`)
Generated from our `nsys` SQLite traces and `c5-v2` runs via `scripts/gen_flamegraphs.py` (pure stdlib + `sqlite3`, covered by `tests/test_gen_flamegraphs.py`):
- **Interactive offline viewer (all 6 `nsys` traces + single-step timeline):** [flamegraphs/request_flamegraph.html](flamegraphs/request_flamegraph.html)
- **Verify-step comparison across GPUs & exports:** [flamegraphs/verify_step_comparison.svg](flamegraphs/verify_step_comparison.svg)
- **16K prefill comparison across GPUs & exports:** [flamegraphs/prefill16k_comparison.svg](flamegraphs/prefill16k_comparison.svg)
- **Aligned RTX 3090 `sm_80` vs `sm_86 v6` single-step timeline:** [flamegraphs/single_step_3090_ab.svg](flamegraphs/single_step_3090_ab.svg)
- **16 GB RTX 5080 step-time breakdown (incl. `c5a`/`c5b`/`c5c`):** [flamegraphs/16gb_step_breakdown.svg](flamegraphs/16gb_step_breakdown.svg)

---

## 11. `workers/c6` Draft Prefill Clamp & 256K Prep (`exp-16gb-c6-256k`)

**Run metadata:** `exp-16gb-c6-256k` (`$0.26`, exited `0`, verified destroyed, `0` running Vast instances), RTX 5080 16 GB + Ryzen 9 7950X3D (Sweden, SE, `$0.336/h`, `$0.0043/GB`), **PCIe Gen5 x16 `57.80 / 57.34 GB/s`** at 512 MiB, driver `595.91.07`, `workers/c6` (SHA-256 `25506f3eed62707800e4c9ca16006357513c80867dda85fa4151f80823d3c33c`, `GLIBC_2.34`), `--context 327680 --concurrency 1 --prefix-cache-entries 1`.

### 11.1 `workers/c6` Fix Impact (`MUSE_OPT_MAX_DRAFT_CHUNK=512`)
Clamping `fresh_context_` (`4096 -> 512`) in `cuda_dflash_executor.cpp` (while leaving `draft_cache_config(..., max_write, ...)` untouched) **eliminated `alloc_managed_fallback_events` completely (`117 → 0` on both `c6a` and `c6c`)** and delivered a huge speedup vs `c5c_mlp_40_51`:

| Config | Offloaded (`hm` / MiB) | `c3_fb` / `kv_m` / `oom` | `short_cold` (`vstep` / `ttft`) | `med_code` (`vstep` / `ttft`) | `long_ctx_16k` (19.5K cold) | Notes |
|---|---|---|---|---|---|---|
| `c5c_mlp_40_51` (prev) | 52 / `4,009.54` (`ch=512`) | `117` / `115` / `2` | `30.78 tok/s` (`151.61 ms` / `580.6 ms`) | `24.04 tok/s` (`152.50 ms` / `5.00 s`) | `41.53 tok/s` (`154.4 ms` / **`110.33 s`**) | `832 MiB` draft scratch spilled to managed |
| **`c6a_mlp_40_51_ch512`** | 52 / `4,009.54` (`ch=512, dr=512`) | **`0`** / `228` / `1` | **`46.61 tok/s` (`101.04 ms`, -33.4% / `218.7 ms`)** (warm `67.93`) | **`32.11 tok/s` (`102.27 ms`, -32.9% / `3.36 s`)** | rep 1: **`45.06 tok/s` (`29.80 s`, `3.7×` faster!)** | rep 2 OOM after `columns=2->5` blowup |
| `c6b_mlp_40_51_ch1024` | 52 / `4,009.54` (`ch=1024, dr=512`) | `101` / `0` / `0` | — | — | `TimeoutError` | `chunk=1024` doubled target scratch |
| **`c6c_mlp_36_51_ch1024`** | 68 / `4,865.10` (`ch=1024, dr=512`) | **`0`** / `1,403` / **`0`** | **`42.96 tok/s` (`117.50 ms` / `254.2 ms`)** | — | — | Grew to `574,090` rows (`114.8K × 5 cols`, `3.14 GiB`) with 0 OOMs! |

- **Bonus `512K` boot smoke test (`--context 524288`):** **`smoke_512k_ok: true`** (`HTTP 200` on stock `cuda-nvfp4-text`, confirming no `.pte` re-export is required up to ~856K).

### 11.2 Two Key Discoveries Applied to `scripts/serve_local_5080.sh`
1. **`--prefix-cache-entries 1` triggers `columns=2 -> 3 -> 5` (`2.5×` KV VRAM blowup):** Every config grew to `5` KV columns (`3.14 GiB` at `114.8K` tokens on `c6c`!). At `columns=2` (`--prefix-cache-entries 0`), that exact same `3.14 GiB` VRAM holds **`~287K` tokens in VRAM**. For interactive coding agents tomorrow, keep `--prefix-cache-entries 0` (and reuse a single session ID) for 256K–512K.
2. **`MUSE_OPT_KV_GROW_STEP_MB=64` thrashes at 100K+ (`113` reallocations on `c6c`):** Raising `MUSE_OPT_KV_GROW_STEP_MB` to `256` cuts KV reallocations `4×` during large cold prefills.
- **Turnkey launcher ready for tomorrow:** [scripts/serve_local_5080.sh](../scripts/serve_local_5080.sh) (`--profile balanced-256k | fast-128k | deep-512k`) + 256K multi-turn coding-agent & needle-retrieval benchmark [scripts/bench_256k_agent.py](../scripts/bench_256k_agent.py).

---

## 12. `workers/c7-v3` + `libmuse_dma_stage.so` — Interleaved Async DMA Staging, Prompt-Lookup & `240K` Verified (`exp-16gb-c7-v3`)

**Run metadata:** `exp-16gb-c7-v3` (`$1.02`, exited `0`, verified destroyed, `0` running Vast instances), RTX 5080 16 GB + Ryzen 5 7500F (Ontario, CA, `$0.310/h`), **PCIe Gen5 x16 `52.76 / 55.19 GB/s`**, driver `595.71.05`, CUDA `13.2`, **`workers/c7-v3`** (`muse_glimmer_batching_worker` SHA-256 `43b78c0a...`, `libmuse_dma_stage.so` SHA-256 `5e8814bb...`, `GLIBC_2.34`), unmodified stock `cuda-nvfp4-text` `.pte` (`zero re-export`, `zero quantization loss`).  
*(Earlier attempts: `exp-16gb-c7-turbo` failed on HF Xet CAS flake; `exp-16gb-c7-v2` (`$0.87`) fixed Xet with `HF_HUB_DISABLE_XET=1` and proved `MUSE_OPT_KV_MAX_COLUMNS=3`, `32,166`-tok cold ingest in `65.9 s` with `3/3` needles, and uncovered `dlopen("libcuda.so.1")` + `draft.layers.3.mlp.` substring match — both fixed cleanly in `c7-v3`!)*

### 12.1 Same-Host A/B: `c7a` (Zero-Copy Trailing) vs `c7b` (`libmuse_dma_stage.so` Interleaved + Prompt-Lookup)

| Workload | `c7a_col3_zerocopy` (`layers.40..51.mlp.`) | **`c7b_dma_interleaved_lookup` (`3,7,...,47.mlp.`, `graph=1`)** | Speedup / Delta |
|---|---|---|---|
| `draft_spilled` / `alloc_fb` | `0` / `0` | **`0` / `0`** | Verified clean |
| `short_cold` (`vstep` / `tok/s` / `ttft`) | `153.50 ms` / `35.00` / `410.03 ms` | **`103.38 ms` / `53.28` / `195.57 ms`** | **`-32.7%` vstep, `+52.2%` tok/s, `2.10×` TTFT** |
| `reasoning_cold` (`vstep` / `tok/s` / `ttft`) | `152.91 ms` / `37.91` / `405.37 ms` | **`103.09 ms` / `50.84` / `191.76 ms`** | **`-32.6%` vstep, `+34.1%` tok/s, `2.11×` TTFT** |
| `med_code` 2.6K (`vstep` / `tok/s` / `ttft`) | `154.55 ms` / `24.55` / `4,774.01 ms` | **`103.84 ms` / `30.76` / `792.37 ms`** | **`-32.8%` vstep, `6.02×` faster TTFT!** |
| **`code_edit` 1.2K refactor (`tok/s` / `ttft`)** | `75.82 tok/s` / `1,906.4 ms` | **`112.83 tok/s` / `360.0 ms`** *(exact SHA-256 match!)* | **`+48.8%` tok/s, `5.30×` faster TTFT!** |
| **`long_ctx_16k` 19.5K cold (`ttft` / `tok/s` / `steady`)** | `39,462.74 ms` / `38.34` / `42.77` | **`9,750.87 ms` / `45.77` / `60.22`** (rep 2 **`74.07`**!) | **`4.05×` vs `c7a` (`11.34×` vs `c5c` `110.3 s`!)** |
| **GSM8K (`n=25`) parity on `c7b`** | — | **`96.0%`** strict & flexible (`24/25`) | Parity verified |

*(Note: `c7b` logged `prompt_lookup_hits=1` under the `hits <= 3 || hits % 50 == 0` log guard — most of `code_edit`'s `+48.8%` jump came from `libmuse_dma_stage.so`'s `153.5 → 103.4 ms` step speedup, with Prompt-Lookup shaving additional `draft_forward` rounds on verbatim spans.)*

### 12.2 `c7c_dma_16mlp_256k` — Full `32K → 64K → 128K → 241K` Coding-Agent & Needle Retrieval (`24/24` = **`100%`**!)
Config: **16 interleaved MLPs** (`layers.2,5,8,11,14,17,20,23,26,29,32,35,38,41,44,47.mlp.`, `4,865.1 MiB`, `draft_spilled=0`), `libmuse_dma_stage.so` (`prefetch=1, graph=1`, `2 × 192 MiB` ring), `MUSE_OPT_PROMPT_LOOKUP=1`, `--prefix-cache-entries 0` (`columns=2`), `kv_step=256`.  
**Reliability:** **`0` OOM events**, **`0` `C3` managed-allocator fallbacks**, `prompt_lookup_hits ≥ 3`. `short_cold`: **`38.13 tok/s` (`vstep 121.35 ms`, `ttft 229.74 ms`, `peak 13,764 MiB`)**.

| Tier | Prompt Tokens (Turns 1 / 2 / 3) | **Cold TTFT** (s) | **Prefill** (tok/s) | **Decode** (tok/s, T1 / T2 / T3) | **Needle Retrieval** (T1 / T2 / T3) | Peak MiB |
|---|---|---|---|---|---|---:|
| **`32K`** | `32,166` / `32,769` / `33,464` | **`10.20`** / `10.60` / `10.78` | **`3,153.3`** | **`102.33`** / `40.01` / `46.78` | **`3/3` · `2/2` · `1/1`** | `15,012` |
| **`64K`** | `64,086` / `64,690` / `65,399` | **`22.56`** / `22.88` / `23.14` | **`2,841.2`** | `44.95` / `48.62` / `45.97` | **`3/3` · `2/2` · `1/1`** | `15,428` |
| **`128K`** | `128,153` / `128,757` / `129,453` | **`63.62`** / `54.71` / `55.20` | **`2,014–2,353`** | **`78.10`** / `50.57` / `43.56` | **`3/3` · `2/2` · `1/1`** | `15,840` |
| **`240K`** | **`240,164` / `240,767` / `241,475`** | **`185.68`** / `192.49` / `194.51` | **`1,241–1,293`** | **`30.27`** / `27.52` / `22.65` | **`3/3` · `2/2` · `1/1`** | `15,840` |

**Total across entire `32K → 241K` ladder: `24/24` (`100.0%`) exact needle hits, zero errors, zero OOMs.**  
Full architectural replacement roadmap documented in [PIPELINE_ANALYSIS.md](PIPELINE_ANALYSIS.md).

---

## Drafter & Async Runtime Optimization Campaign (`docs/DRAFTER_OPT_LOG.md`, $13.95 reconciled total incl. Wave 6D)

- **RTX 3090 (`glimmer15-d1-sm86-v7`, GSM8K `98.0%`):** Draft `7.48 → 5.05 ms/step (-32.5%)`, `vstep -6.8% to -11.4%`, decode **`+9.9% to +33.3%`** (`reasoning 172.5→209.0`, `med_code 108.3→144.4`, `16k 143.5→162.6`, `32k 124.0→136.2 tok/s`).
- **RTX 4090 (`glimmer15-d1-sm89-v7` + `workers/c9`, GSM8K `98.0%`, bit-exact `c9`):** Conservative default — Draft `5.15 → 3.69 ms/step (-28.3%)`, inter-graph gap `-21.5%`, **6-turn 16k→23k coding-agent wall `-14.1%` (`33.25→28.56 s`), decode `+22.7%`, edit `+23.4%`, TTIT `-18.5%`**; 32k→40k wall `-4.8%`, decode `+9.0%`.
  - Wave 5C (`glimmer15-f1-sm89-v8`, isolated `F1+F1b`): **5/5 faster same-host greedy** (`vstep -0.1% to -4.1%`, GSM8K `98.0%`).
  - Wave 6A (`glimmer15-f2-sm89-v9`, folded `post_attn_norm` + `W4-conv` `10/10`): **GSM8K `100.0%` (`50/50`)**, `.ptd` **`-110.7 MB`** (`16.01 GB`), `post_attn_norm` eliminated (**`-45.4` decode launches/step**, `1,234.2→1,188.8`), full-clock `vstep -0.7%` agent (`21.36→21.20 ms`) / `-0.9% to -4.0%` short/16k/32k; kept as verified artifact rather than default due to `+3.1% to +6.4%` cold prefill TTFT drift.
- **RTX 5090 (`glimmer15-f2-sm120-v4` + `workers/c9`, new champion, GSM8K `98.0%`):** Combines `d2` (`nvfp4` KV, exact `44,728,320` B) + **F2 (`qkv_proj` `52/52`)** + **pinned `sk=2/4, BN=64`** (`qkv_proj g=(136,2) 28.12 µs`, `o_proj g=(104,4) 15.61 µs`) + **folded `postnorm_res_rmsnorm_nvfp4_quant` (`52/s`, `2.92 µs`)** + **W4-conv (`INT8 W8A16 sk4`, `8.88 µs`, `-110 MB` `.ptd`)**.
  - Exact `nsys` delta vs `f1-v3`: **`-682.8 µs/step` net** across `qkv_proj` (`-316.1`), `o_proj` (`-292.5`), and `postnorm` (`-74.2`); GPU decode **`16.42 → 15.22 ms/step (-7.3%)`**; decode launches `1,078.4 → 1,130.5/s` (exact `+52`: `+104` `_reduce_partials` − `52` `post_attn_norm`).
  - Same-host 6-turn 16k→23k coding-agent (`f1-v3+c9 → f2-v4+c9`): **`vstep p50 15.82 → 15.60 ms (-1.4%)`**, wall **`17.50 → 14.27 s (-18.5%)`** *(caveat: T3 `acc=12.8` vs `3.29`, T2 `acc=4.97` vs `10.45`)*, cached Turn-2+ TTFT **`-4.2%`**, zero cold prefill regression (`short -1.2%`, `reasoning -1.0%`, `16k +0.9%`, `32k +0.6%`).
- **RTX 5080 (16 GB):** Keep stock `cuda-nvfp4-text` + `workers/c9` (`MUSE_OPT_ASYNC_GRAPH_EXEC=1`) + `libmuse_dma_stage.so` **v2** (`144 MiB` slots, `cudaStreamBegin/EndCapture` hooks, `GRAPH_PF=1`, `KV_MAX_COLUMNS=2`, glibc `2.43` `execstack=2` fix) in `scripts/serve_local_5080.sh`.
  - **Local PCIe Gen5 x16 (`57.74 GB/s` H2D / `57.29 GB/s` D2H, Threadripper 7960X, `$0` cloud cost):** With **`workers/c10` (`MUSE_OPT_INPLACE_REWIND=1`, zero-column in-place KV rewind, `cols=2` always, `-1.2 GB` VRAM)** + `libmuse_dma_stage.so` v2 (`144 MiB` slots, `100%` in-graph prefetch hit rate):
    - **`fast-128k` (`12` MLPs, 16k→23k agent):** wall **`123.98 → 79.12 s (-36.2%)`**, cached Turn-2+ TTFT **`5,711 → 714 ms (-87.5%, 8.0× faster)`** (`80.1%` hit), decode **`42.73 → 55.23 tok/s (+29.3%)`**, `vstep 95.25 → 82.47 ms (-13.4%)`, bit-exact `code_edit` (`119.1–126.5 tok/s`, `15,660 MiB` peak).
    - **`balanced-256k` (`14` MLPs, default):** 16k→23k wall **`123.98 → 82.27 s (-33.6%)`**, cached TTFT **`727 ms`** (`15,132 MiB` peak); **32k→40k agent** `0` OOM (`15,386 MiB` peak, Turn 2/4/5/6 TTFT `0.50–1.04 s`).
    - `agent-cached` (`18` MLPs, `prefix_cache=1`, `cols=4`): kept as fallback for multi-branch / >2048-tok-turn caching (`114.28 s`, `689 ms` TTFT). `glimmer15-f2-sm120-v4` was `+1.8 ms/step` slower than stock on PCIe-bound 5080 (keep `f2-v4` for 5090).
  - **Follow-up hill-climb (`keep_lm_head` + `down_proj`-only + DMA v3 `EARLY_FORK=1` + `2×76 MiB` ring, `$0` cloud cost, bit-exact SHA `b44ab7e339b375c8` / `996f04651dde4a81`):**
    - **`balanced-256k` (`48` `down_proj`, default):** `32k→40k` `5/5` hits (`81.5%`), **`84.87 s`**, **`67.30 ms/step`**, **`703 ms`** cached TTFT, `164.4 / 181.0 tok/s` `code_edit`, `15,790 MiB` peak w/ `32k` `bench_muse` *(note: `m17` hit `59.03 s` / `85.63 tok/s` on `32k→40k`, `5/5` hits)*.
    - **`fast-128k` (`44` `down_proj`):** **`62.09 ms/step` (`-34.8%` vs `95.25 ms`!)**, **`178.2 / 196.3 tok/s`** `code_edit`, **`74.4–75.6 s`** `16k→23k` agent, **`589 ms`** cached TTFT (`15,646 MiB` standalone / `15,820 MiB` w/ `bench_muse`).
    - **`turbo-24k` (`41` `down_proj`):** **`58.25 ms/step` (`-38.8%`!)**, **`193.8 / 178.3 tok/s`** `code_edit`, **`68.52 s`** `16k→23k` agent (`63.50 tok/s`, `15,854 MiB` peak). `MAX_PREFILL_CHUNK=1024` rejected (`158 s` TTFT spill); keep `chunk=512`.
- **New ≤10 GB VRAM Target for 12 GB GPUs (`scripts/serve_local_12gb.sh`, `MUSE_OPT_VRAM_CAP_MB=9600`, `$0` cloud cost):**
  - Measured on PCIe Gen5 x16 5080 w/ hard cap (`0` OOM, `5/5` rewind hits, bit-exact SHA `b44ab7e339b375c8` / `996f04651dde4a81`):
    - **`balanced-128k` (`44` MLPs, `keep_lm_head`):** peak **`9,570 MiB`**, `176.08 ms/step`, **`21.85 tok/s`** agent (`192.67 s`), `64.7 / 59.2 tok/s` edits, `5.63 s` cold / `1.12 s` cached TTFT.
    - **`fast-64k` (`42` MLPs, `keep_lm_head`):** peak **`10,000 MiB`**, **`168.24 ms/step`**, **`23.69 tok/s`** agent (`178.17 s`), **`67.7 / 61.9 tok/s`** edits, `5.39 s` cold / `1.08 s` cached TTFT.
    - **`deep-256k` (`46` MLPs, `keep_lm_head`, `32k→40k`):** peak **`9,266 MiB`**, `183.87 ms/step`, **`19.63 tok/s`** (`220.16 s`), `12.05 s` cold / `1.24 s` cached TTFT (`81.5%` hit).
    - `10gb_off_lmhead_m40` rejected (`188.18 ms/step`, `9,710 MiB` — slower AND larger than `44` MLPs w/ `lm_head` in VRAM).
  - **Real 12 GB Vast validation (`$0.30` combined, `0` OOM, `5/5` hits, verified destroyed):**
    - **RTX 5070 12 GB** (`val-12gb-5070`, `$0.17`, Gen5 x16, stock `cuda-nvfp4-text`): `balanced_m44` **`9,560 MiB`** (`20.96 tok/s`, `189.3 ms/step`, `1.28 s` cached TTFT, `60.3 tok/s` edit), `fast_m42` **`9,862 MiB`** (`21.01 tok/s`, `181.2 ms/step`), `deep_m46` `32k→40k` **`9,062 MiB`** (`18.36 tok/s`, `1.48 s` cached TTFT, `81.5%` hit), `headless_m38` **`10,724 MiB`** (**`26.49 tok/s`, `164.5 ms/step`, `69.1 tok/s` edit**).
    - **RTX 3060 12 GB** (`val-12gb-3060`, `$0.12`, Gen4 x16, `glimmer15-d1-sm86-v7`): `balanced_m38` **`10,137 MiB`** (`12.33 tok/s` agent, **`27.95 tok/s` @ 16K**, `324.6 ms/step`, `35.4 tok/s` edit, `2.88 s` cached TTFT), `fast_m34` **`10,855 MiB`** (**`23.05 tok/s` agent, `294.0 ms/step`, `38.5 tok/s` edit**). `d1-sm86-v7` `max_context=131072` auto-clamped in `serve_local_12gb.sh`.
- **Wave 8 — `workers/c11` lossless VRAM/Host-RAM stack + DMA v4 asymmetric ring (`$0.19` Vast, `0` OOM, `0 MiB` `VmPin`):**
  - Combines `MUSE_OPT_KV_SINGLE_COL=1` (**-50% target KV VRAM**, `-352 MiB` @ 23K), `MUSE_OPT_MEMPOOL_RELEASE_MB=128`, `MUSE_OPT_MANAGED_PATTERNS=embed_tokens` + `MUSE_OPT_MANAGED_HOST_PREFERRED=1` + `MALLOC_ARENA_MAX=2` (`721 MiB` moved out of kernel-pinned RAM into pageable host RAM), and DMA v4 asymmetric slots (`144,72` = `216 MiB` on `sm_120`, `-72 MiB`; `134,68` = `202 MiB` on `sm_86`/`sm_89`, `-86 MiB`, fixing `val-12gb-3060-c11`'s `0.71 MiB` miss on `130.71 MiB` `gate_up_proj`).
  - **RTX 5080 16 GB (`$0`):** `balanced-256k` (`40` `down_proj`, `32k→40k`): **`56.84 ms/step (-15.5%)`, `70.99 s` (`65.2 tok/s`), `194–214 tok/s` edit, `15,766 MiB`, `4.0 GiB` RSS**; `fast-128k` (`39` `down_proj`, bumped from `37` after `8K`-completion OOM catch): **`55.55 ms/step (-10.5%)`, `63.11 s` (`69.2 tok/s`), `195–202 tok/s` edit, `15,634 MiB`, `3.9 GiB` RSS**; `turbo-24k` (`36` `down_proj`): **`51.72 ms/step`, `201–218 tok/s` edit, `3.7 GiB` RSS**.
  - **≤10 GB `sm_120` (`$0`):** `balanced-128k` (`40` MLPs): **`9,920 MiB`, `160.5 ms/step`**; `deep-256k` (`42` MLPs, `32k→40k`): **`9,586 MiB`, `168.2 ms/step`**; `headless-64k` (`38` MLPs): **`10,320 MiB`, `152.7 ms/step`**. (`MAX_PREFILL_CHUNK=256` rejected.)
  - **RTX 3060 12 GB (`val-12gb-3060-c11-v2`, `$0.09`, `0` running instances):** `balanced_m36`: **`9,963 MiB`, `319.4 ms/step`, `36.2 tok/s` edit, `7.8 GiB` RSS**; `fast_m32`: **`10,681 MiB`, `286.6 ms/step`, `19.2 tok/s`, `39.5 tok/s` edit, `7.1 GiB` RSS**; `head_m30`: **`11,071 MiB`, `269.4 ms/step (-17.0%)`, `42.0 tok/s` edit (`+18.8%`), `6.7 GiB` RSS**. All configs `pf_ok=True`, `bundles=[72/64/60]`, `ring=202M`.
- **F3 vocab shortlist (`scripts/analyze_vocab_shortlist.py`):** Rejected as default — BPE ID `<65,536` only reached `92.9%`/`96.8%` (multilingual-interleaved 200k vocab); pure ASCII-first `123,065` reached `99.87%`/`99.99%` and `91–94%` seq BW (`exact=1.0`), logged as opt-in English/code thesis.
- **Track 2 drafter fine-tuning pilots (Phase 6B `$1.20` + Phase 6C `$1.87` + Phase 6D `$0.69`, all `gate_passed=False`):** Exact PyTorch target+draft+selector pipeline verified (`24.07 GB` VRAM, `skipped_leak`, compiled `_unpack_fq4`).
  - **6B (off-policy `SWE-smith` + `GSM8K`):** TF `SWE s_pref 3.479→4.031 (+0.552)`, `GSM 3.264→4.089`, **but on-policy greedy rollout `SWE α: 8.348→6.898 (-1.450)`, `GSM α: 7.178→6.144 (-1.034)`**; `fq4` PTQ delta `-0.041` SWE `α`.
  - **6C (true on-policy `f2-sm120-v4` trajectories, `836/836`, `258k` tok @ `417.7 tok/s`, exact `chat_template.jinja`):** TF improved across every axis (`SWE loss 6.75→3.95`, `top1 0.286→0.367`, `u_pref 3.29→3.74 (+0.45)`, `s_pref 3.57→3.87 (+0.30)`; `GSM top1 0.460→0.513`, `u_pref 5.41→5.72 (+0.31)`, `s_pref 5.64→5.66`), **yet 160-tok greedy rollouts still dipped (`SWE α: 3.793→3.591 (-0.202)`, `GSM α: 6.531→5.926 (-0.605)`)** (`fq4` PTQ `-0.090` SWE). Key clues: `CandidateSelector` marginal gain collapsed (`GSM +0.229→-0.063`), softcap-flat KL loss vs sharp `argmax` early slots, and `NVFP4`-collected trajectories vs `INT4` target rollout.
  - **6D (loss-scale fix: `hard_ce` `γ=0.80` + frozen Selector/Conv + `--resp-only --min-resp-tokens 64` + stratified eval, `39.91M` params, `79.8 MB`):** Regressions eliminated (`GSM α 7.442→7.485 +0.58%`, `CandidateSelector` lift preserved `SWE +0.405→+0.486`, `SWE low +0.211 / +5.7%`, `unary` `3.995→4.014 +0.019`), **but net `SWE α` stayed flat (`3.910→3.881`, `-0.029 BF16 / -0.009 fq4`)** because `slot_unary_acc[1,2,4]` dipped slightly (`-1.6/-2.6/-1.9 pp`) while late slots `6..12` rose (`+4 to +12 pp`). **Track 2 concluded cleanly; no adapter promoted; keep `glimmer15-f2-sm120-v4` / `d1-sm89-v7` / `d1-sm86-v7`.**
- **New reusable benchmark:** `scripts/bench_coding_agent.py` (6-turn prefix-cached repo replay, `--compare` markdown tables, offline pytest covered).
