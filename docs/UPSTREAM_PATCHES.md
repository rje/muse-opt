# Upstream Patch Series (`muse-opt` → `pytorch/executorch` & `muse-inference`)

This document packages every verified, opt-in C++/Python patch we built and benchmarked in `muse-opt`, along with exact reproduction commands, test coverage, and measured deltas.

All C++ patches are **opt-in / backward-compatible** (stock behavior preserved when env vars are unset, except `b2`'s bug fixes for `static_output_sizes` resize and global throttling removal).

---

## 1. Summary of Patches

| # | Patcher Script | Target File(s) | Summary | Key Env Var(s) |
|---|---|---|---|---|
| 1 | `scripts/patch_executorch_b2.py` | `backends/cuda/runtime/cuda_backend.cpp`, `examples/models/muse-glimmer/runtime/cuda_dflash_executor.{h,cpp}` | Fixes `static_output_sizes` resize bug (HTTP 500 on shape transitions), removes `15→7→3` global throttling, adds `-DET_MIN_LOG_LEVEL=Error`, optional session bypass | `MUSE_OPT_SESSION_BYPASS=1` (default OFF) |
| 2 | `scripts/patch_executorch_b2_kv.py` | `backends/cuda/runtime/cuda_kv_pool.cpp` | Caps speculative `rows_ * 2` KV doubling to a VRAM budget | `MUSE_OPT_KV_VRAM_BUDGET_MB` |
| 3 | `scripts/patch_executorch_c2.py` | `backends/cuda/runtime/cuda_delegate_handle.h`, `cuda_weight_cache.cpp` | Adds pinned zero-copy (`cudaHostAllocMapped`), managed (`cudaMallocManaged`), and VRAM-reserve fallback placement for FQN weights | `MUSE_OPT_HOST_MAPPED_PATTERNS`, `MUSE_OPT_MANAGED_PATTERNS`, `MUSE_OPT_VRAM_RESERVE_MB` |
| 4 | `scripts/patch_executorch_c3.py` | `extension/cuda/cuda_allocator.cpp` | On OOM in `allocate_async`, trims mempool + retries, then falls back to `cudaMallocManaged` (freed via `cudaFree` instead of `cudaFreeAsync`) | `MUSE_OPT_ALLOC_MANAGED_FALLBACK=1` |
| 5 | **`scripts/patch_executorch_c4.py`** | `cuda_kv_pool.cpp`, `cuda_weight_cache.cpp` | Fixes B2-kv single-step realloc thrash via chunked growth (`148+` → `~2–6` reallocs on 16k), and skips reserve-fallback for tiny `<min_mb` tensors + pinned patterns (`draft.`) | `MUSE_OPT_KV_GROW_STEP_MB=64`, `MUSE_OPT_HOST_MAPPED_MIN_MB=1.0`, `MUSE_OPT_KEEP_VRAM_PATTERNS=draft.` |
| 6 | **`scripts/patch_executorch_export_b2.py`** | `examples/models/muse-glimmer/{loaders/dflash_loader.py, source_transformations/cuda.py, export/export_dflash.py}` | Adds `--draft-torchao` with **lossless bit-exact BF16 W4A16 drafter wrapping** (`CudaCoalescedInt4Tensor`, `scale_code=1, zero_code=1`) for native `sm_86`/`sm_89` exports | `MUSE_OPT_DRAFT_QUANT=w4a16` (default) |
| 7 | **`scripts/patch_executorch_c5.py`** | `backends/cuda/batching/cuda_executor.cpp`, `cuda_weight_cache.cpp`, `cuda_kv_pool.cpp` | Adds `MUSE_OPT_MAX_PREFILL_CHUNK` (clamps `dynamic->max_tokens` after `cfg.max_write`), hoists `MUSE_OPT_HOST_MAPPED_MIN_MB` above explicit host-mapped patterns, and adds pool-trim + `cudaMallocManaged` fallback in `CudaKVPool` | `MUSE_OPT_MAX_PREFILL_CHUNK=512`, `MUSE_OPT_KV_MANAGED_FALLBACK=1` |
| 8 | **`scripts/patch_executorch_c6.py`** | `examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp` | Adds `MUSE_OPT_MAX_DRAFT_CHUNK` (falls back to `MUSE_OPT_MAX_PREFILL_CHUNK`) to clamp `fresh_context_` (stock `4096`) while keeping `draft_cache_config(..., max_write, ...)` intact, shrinking draft prefill scratch `8×` | `MUSE_OPT_MAX_DRAFT_CHUNK=512` |
| 9 | **`scripts/patch_executorch_c7.py` + `scripts/muse_dma_stage.cpp`** | `cuda_kv_cache.cpp`, `cuda_dflash_executor.{h,cpp}`, `shims/memory.cpp`, `cuda_weight_cache.cpp` + `libmuse_dma_stage.so` | Adds `MUSE_OPT_KV_MAX_COLUMNS`, `MUSE_OPT_KEEP_VRAM_PATTERNS` enforcement on explicit patterns, lossless `MUSE_OPT_PROMPT_LOOKUP=1` 4-gram suffix speculation, and `LD_PRELOAD` async double-buffered DMA staging interposer | `MUSE_OPT_KV_MAX_COLUMNS=3`, `MUSE_OPT_PROMPT_LOOKUP=1`, `MUSE_OPT_DMA_STAGE=1` |
| 10 | **`scripts/patch_executorch_c9.py` / `c10.py` / `c11.py` / `c12.py`** | `cuda_backend.cpp`, `cuda_kv_cache.cpp`, `cuda_kv_pool.cpp`, `cuda_weight_cache.cpp`, `serving_runtime.cpp` | `ASYNC_GRAPH_EXEC=1` (skip redundant sync), `INPLACE_REWIND=1` (zero-column KV rewind), `VRAM_CAP_MB` (12 GB ceiling), `KV_SINGLE_COL=1` + `KV_SINGLE_COL_PAD=1` (-50% target KV VRAM, `cols=1` through 65K), `MEMPOOL_RELEASE_MB=128`, pageable host-preferred `embed_tokens` | `MUSE_OPT_INPLACE_REWIND=1`, `MUSE_OPT_KV_SINGLE_COL=1`, `MUSE_OPT_KV_SINGLE_COL_PAD=1`, `MUSE_OPT_VRAM_CAP_MB` |
| 11 | **`scripts/patch_executorch_export_f3_frontier_sm120.py` + `patch_executorch_export_f3_frontier_sm89.py` + `scripts/patch_executorch_c15.py` + `scripts/patch_executorch_c16.py`** | `sdpa_varlen.py`, `update_and_attend.py`, `lower_offgraph_kv.py`, `export_solo.py`, `export_dflash.py`, `cuda_dflash_executor.cpp`, `cuda_kv_pool.cpp`, `muse_dma_stage.cpp` | **Current shipping frontier stack (`L=0`):** TidalDecode-3L sparse global decode (`7.04–9.65×`), pure-Triton XAttention prefill (`2.15×`), widened `forward_32` (`M=64` tree verify), C15 host-preferred managed KV fallback, C16 **SAM-in-Tree (`+49.5%` / `+83.1%` edit)** + `draft_prefetch=1` (`-2.53 ms` vstep) + opt-in Anchor-Pinned Host KV Tiering (**`12/12` needles @ 240K on 12 GB RTX 5070!**). Extended to `sm_89`/`sm_86` via `patch_executorch_export_f3_frontier_sm89.py` (`q4_gs32_zpf16` KV + `fq4_w4a16` draft + `f2-sm89` fusions) | `MUSE_OPT_TIDAL_DECODE=1`, `MUSE_OPT_XATTN_PREFILL=1`, `MUSE_OPT_SAM_IN_TREE=1`, `MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH=1`, `MUSE_OPT_KV_HOST_LAYERS` |
| 12 | **`scripts/patch_executorch_export_f4_loop_sm120.py` + `scripts/patch_executorch_c17.py`** | `model.py`, `source_transformations/cuda.py`, `export_solo.py`, `cuda_executor.{h,cpp}`, `cuda_kv_pool.cpp` | **Research / future on-policy loop infrastructure:** 88 virtual KV layers (`0..87`) over `[16,28)`, isolated per-pass Tidal state, `embeddings_step_forward` DFlash loop hook, effort-gated dispatch (matches chat-template token `1574` + `26`), `forward_1 → forward_l{k}_16` width-16 padding fix. Default **`L=0`** (zero-shot looping regressed accuracy) | `MUSE_OPT_LOOP_COUNT=0|1|2|3`, `MUSE_OPT_EFFORT_LOOP_MAP`, `MUSE_OPT_LOOP_BRIDGE_PT` |

---

## 2. Why Each Patch Matters (Measured Impact)

### Patch 1 + 6: Native `sm_86` Export + Bit-Exact W4A16 Drafter (`workers/c3` + `glimmer15-b2-sm86-v6`)
- **Problem:**
  - Stock `cuda-int4-text` runs portable `sm_80` PTX on RTX 3090 (leaving ~20% MLP performance on the table).
  - Naive W4A8 drafter export (`v5`) collapses speculative acceptance (`7.22 → 1.13`) because `Muse-Glimmer-1.5-30B-INT4-assistant` was trained with unquantized BF16 activations; per-token INT8 activation quantization compounds across the 5 DFlash-2 layers (`norm_out cos=0.6013` even on pure `N(0,1)` input).
- **Fix:** Wrap all 36 `group_size=256` `Int4WeightInt8ActTensor` draft linears as `group_size=32` `CudaCoalescedInt4Tensor` using `scale_code=1, zero_code=1` (uint8) with signed FP16 `scale` and `-offset` as per-256-super-block steps, self-verified with `torch.equal` before compile.
- **Result (same-host RTX 3090 A/B vs stock `cuda-int4-text`):**
  - `verify_step_ms`: **`-18.0%` to `-23.4%`** (`33.32 → 26.13 ms` short, `32.01 → 24.51 ms` reasoning, `36.77 → 29.59 ms` 16k, `36.88 → 28.83 ms` 32k).
  - Greedy decode: **`178.02 tok/s`** short (`+27.1%`), **`230.28 tok/s`** reasoning (`+35.8%`), **`151.31 tok/s`** 16k (`+22.9%`), **`210.60 tok/s`** 32k (`+25.8%`).
  - `aiperf_cold`: **`67.68 tok/s/user p50`** (`+10.5%` vs B2-clean, `+12.8%` vs Phase-0b).
  - Parity: **GSM8K `98.0%`**, **HumanEval / HumanEval+ `96.95% / 92.07%`** (164, 0 errors).

### Patches 2–5 & 7: OOM-Free 16 GB Consumer GPU Support (`workers/c3` → `workers/c4` → `workers/c5-v2`)
- **Problem:** Glimmer 1.5 30B INT4 + DFlash-2 requires `~17.6–20.4 GiB` VRAM (`14.61 GiB` target + `1.75 GiB` draft + `1.20 GiB` runtime + KV), causing immediate OOM on 16 GB cards (RTX 4080S / 5080).
- **Bugs discovered & fixed in `c4`:**
  1. `b2-kv`'s exact-`required_rows` clamp caused **148+ full 640 MiB `cudaMemcpy` reallocations** in a single 16k request (`~174 ms/step` pure stall, `40.78 ms` vs `28.83 ms` on RTX 3090 `b2-kv`, `16k` timeout & `cudaGraphLaunch out of memory` on 16 GB). Fixed with `MUSE_OPT_KV_GROW_STEP_MB=64`.
  2. `c2`/`c3` reserve-fallback spilled ~600+ tiny `<1 MiB` scalar/RoPE/norm tensors and all 5 `draft.*` layers over PCIe. Fixed with `MUSE_OPT_HOST_MAPPED_MIN_MB=1.0` and `MUSE_OPT_KEEP_VRAM_PATTERNS=draft.`.
- **Result (`c3-gen5` → `c4-v2` on RTX 5080 16 GB, PCIe Gen5 x16 `57.7 / 57.2 GB/s`):**
  - `c3-gen5` (baseline, `draft.*` spilled): `31.40–31.50 tok/s` short, `35.30–37.19 tok/s` reasoning, `vstep 157–170 ms`, GSM8K **`98.0%`**, HumanEval / HumanEval+ **`98.0% / 98.0%`** (49/50, 0 errors).
  - **`c4-v2` (`c4v2c`, `kv_growth_events` `148+ → 10`):** `31.38 tok/s` short, `33.45 tok/s` reasoning, `21.97–30.00 tok/s` `med_code` (clean), `vstep 167.25 ms`.
  - **`c4-v2` (`c4v2a` / `c4v2b`, `draft.*` 100% pinned in VRAM, `layers.47..51` / `48..51` offloaded):** **`vstep 114.51 / 106.32 ms` (-31.5% / -36.4%)**, **`41.50–53.09 tok/s` short**, **`51.96–63.47 tok/s` reasoning** (short/moderate contexts; `med_code` needs `~2.3 GiB` free).
  - **`c5-v2` (`c5c_mlp_40_51`, `embed,lm_head,layers.40..51.mlp.`, `MUSE_OPT_MAX_PREFILL_CHUNK=512`):** Keeps **all 52 attention layers, all 5 `draft.*` layers, and all `<1 MiB` tensors in VRAM** while offloading 12 trailing MLPs (`4,009.54 MiB`). Cleared `short_cold` (`30.78 tok/s`), `reasoning_cold` (`35.30 tok/s`), `med_code` (**`24.04 tok/s`**), and **`long_ctx_16k` (19,478 prompt tokens): `41.53 tok/s` (`steady 46.59`, `vstep 154.43 ms`, only `+2.8 ms` vs short, 0 errors)**. Evals on `c5b_l44_51`: **GSM8K `98.0%`**, **HumanEval / HumanEval+ `98.0% / 98.0%`** (49/50, 0 errors).
  - **`c6` (`exp-16gb-c6-256k`, `MUSE_OPT_MAX_DRAFT_CHUNK=512`):** Eliminates `alloc_managed_fallback_events` (`117 → 0` on both `c6a` and `c6c`). On `c6a_mlp_40_51_ch512`: `short_cold` **`46.61 tok/s` (`vstep 101.04 ms`, -33.4%)**, `med_code` **`32.11 tok/s` (`102.27 ms`, -32.9%)**, `long_ctx_16k` rep 1 **`45.06 tok/s` (`ttft 29.80 s`, `3.7×` faster than `c5c`'s `110.33 s`)**. On `c6c_mlp_36_51_ch1024`: `0` OOMs, `0` C3 fallbacks, grew to `574,090` rows (`114.8K × 5 cols`, `3.14 GiB`); `512K` boot smoke test passed (`HTTP 200`).
  - **`c7-v3` (`exp-16gb-c7-v3`, `libmuse_dma_stage.so` + interleaved MLPs + `PROMPT_LOOKUP=1` + `KV_MAX_COLUMNS=3`):** Same-host A/B (`c7b` vs `c7a`): `med_code` TTFT **`4,774 → 792 ms` (`6.02×`)**, `code_edit` **`75.82 → 112.83 tok/s` (`+48.8%`, `5.30×` TTFT, bit-exact SHA-256)**, `long_ctx_16k` TTFT **`39.46 → 9.75 s` (`4.05×` vs `c7a`, `11.34×` vs `c5c`)**, `short_cold` **`53.28 tok/s` (`103.38 ms`, -32.7%)**, **GSM8K (`n=25`) `96.0%`**. **`c7c` (16 interleaved MLPs, `columns=2`):** **`24/24` (`100%`) exact needles across `32K → 64K → 128K → 241K`** (`32K` in `10.2 s` / `102.3 tok/s`, `128K` in `54.7–63.6 s` / `78.1 tok/s`, `241K` in `185.7 s` / `30.3 tok/s`, **`0` OOMs, `0` C3 fallbacks**).
- **Full-VRAM `sm_89` RTX 4090 (`exp-4090-b2-v6` + `workers/c4`):** `short 219.33 tok/s (+22.7%)`, `16k 210.46 (+16.8%, ttft -10.3%)`, **`32k 302.34 (+12.5%, vstep 18.17 ms, ttft -8.6%)`**, `aiperf_cold` **`87.90 tok/s/user`**, GSM8K **`98.0%`**.
- **Full-VRAM RTX 5090 (`exp-5090-c4-ruler` + `workers/c4`):** `aiperf_cold` **`136.21 tok/s/user`** (`ITL 7.35 ms`, `TTFT 312.8 ms`), chunked `b2-kv` (`budget=2048, step=64`) `32k` **`329.88 tok/s` (`vstep 18.04 ms`, 8 KV growth events)**, RULER-4096 **`62.69%`** (`~94.8%` on the 43/65 samples completing inside `4096` thinking tokens).

---

## 3. Reproducing Locally

```bash
# 1. Verify all patchers and helpers on CPU (local GPU untouched)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q

# 2. Build portable GLIBC_2.34 worker binary on CPU-only Docker (no --gpus)
CUDA_VISIBLE_DEVICES="" bash scripts/build_worker_local.sh \
  --patcher scripts/patch_executorch_c4.py \
  --push workers/c4

# 3. Export native sm_86 / sm_89 artifact with bit-exact W4A16 drafter
B2_ARTIFACT_NAME=glimmer15-b2-sm86-v6 MUSE_OPT_DRAFT_QUANT=w4a16 \
  bash scripts/run_export_b2_sm86.sh "$RUN_DIR" export-sm86-b2-v6
```

### Recommended Upstream PR Split
1. **PR 1 (`pytorch/executorch`):** `cuda_dflash_executor` `static_output_sizes` resize fix + `cuda_kv_pool` optional chunked VRAM budget clamp (`b2` + `b2-kv` + `c4` chunked growth).
2. **PR 2 (`pytorch/executorch`):** Opt-in zero-copy/managed weight placement, `cuda_allocator` pool-trim/managed fallback, `c5` prefill-chunk clamp / min-MB hoist / KV managed fallback, and `c6` DFlash `fresh_context` clamp (`c2` + `c3` + `c4` + `c5` + `c6`).
3. **PR 3 (`pytorch/executorch`):** `--draft-torchao` loader with lossless `scale_code=1, zero_code=1` `CudaCoalescedInt4Tensor` wrapper (`export_b2`).
4. **PR 4 (`muse-inference`):** Remove global `15→7→3` throttling (or expose as configurable CLI flag).
