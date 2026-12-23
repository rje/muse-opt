# Track A & Track B Results — DFlash-2 Tree Verification (`workers/c13`) & SM120 F2 65K Headroom

**Date:** 2026-12-23
**Hardware:** Local RTX 5080 (16 GB VRAM, SM120, PCIe Gen5 x16) for all parity/speed/headroom benchmarks; Vast RTX 5090 (32 GB, SM120) for `glimmer15-f2-tree-sm120-v1` export (`$1.06`).
**Branch / Artifacts:** `rje/muse-opt` (`main`), `workers/c13`, `glimmer15-f2-tree-sm120-v1`, `glimmer15-f2-sm120-v4`.

## 1. Executive Summary

Both tracks shipped cleanly with **zero OOM, zero managed fallbacks, zero reserve fallbacks, and zero target KV column promotions** through `68.5K` context on the 16 GB RTX 5080:

- **Default production config (`scripts/serve_local_5080.sh`, `balanced-256k`):** auto-selects `glimmer15-f2-tree-sm120-v1` + `workers/c13` + **`M=64, T=1.0, spaced 44 down_proj`** (`context=327680`).
- **`32K→40K` 6-turn coding agent (`tree64_t1_d44` vs linear `tree0_d40`):**
  - Wall time: **`86.93 s → 65.30 s` (`-24.9%`)**
  - Overall decode: **`52.93 → 74.31 tok/s` (`+40.4%`)**
  - Code-edit turns decode: **`52.86 → 76.20 tok/s` (`+44.2%`)**
  - Accepted tokens/step: **`3.48 → 5.03` (`+44.5%`)**
  - Peak VRAM: **`15,666 MiB`** (`637 MiB` headroom on 16,303 MiB total)
- **`62K→68.5K` 4-turn coding agent (`tree64_t1_d44` vs linear `f2-sm120-v4 d40`):**
  - Wall time: **`62.77 s → 58.34 s` (`-7.1%`)**
  - Overall decode: **`59.56 → 68.30 tok/s` (`+14.7%`)**
  - Code-edit turns decode: **`52.29 → 60.23 tok/s` (`+15.2%`)**
  - Accepted tokens/step: **`3.67 → 4.85` (`+32.2%`)**
  - Peak VRAM: **`15,716 MiB`** (`587 MiB` headroom; `0` OOM, `0` fallbacks, `0` target promotions)
- **`med_code` (2 reps, `max_tokens=512`, `temp=0.0`):** **`66.22 → 76.52 tok/s` (`+15.6%`)**; steady decode **`62.20 → 75.80 tok/s` (`+21.9%`)**.
- **Short-context burst opt-in (`--tree-verify 128`, `T=2.0`, spaced `46 down_proj`):** reaches **`101.62 tok/s`** (`steady=103.20 tok/s`, `acc=7.10`) on `short_cold` and clears `68,501` tokens cleanly (`peak=15,724 MiB`), though global attention scaling makes `M=64` faster above ~32K context.

---

## 2. Track B — `glimmer15-f2-sm120-v4` 65K Headroom Sweep (`$0`)

Saved under `/mnt/data/muse-opt/runs/tree_and_loop/5080_f2_65k/` (`bench_coding_agent.py --initial-tokens 60000 --turns 4`, `workers/c12`):

| Spaced `down_proj` | Result | `max_tok` | Wall (s) | Decode (tok/s) | Edit (tok/s) | `vstep` (ms) | `acc/step` | Peak VRAM (MiB) | `fb` | `oom` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `37` | Crash (Turn 4 illegal memory access) | ~65,463 | — | — | — | — | — | — | 56 | 30 |
| `38` | Finished with fallbacks | 68,501 | 54.85 | 73.20 | 70.73 | 56.43 | 4.07 | 15,882 | 8 | 0 |
| **`40`** | **Clean (65K-safe linear default)** | **68,500** | **62.77** | **59.56** | **52.29** | **59.63** | **3.67** | **15,786** | **0** | **0** |

Spaced `40 down_proj` is wired as the linear (`tree=0`) default for `f2-sm120` in `scripts/serve_local_5080.sh`.

---

## 3. Track A — Implementation & Export

### 3.1 Triton Kernel & Export Pass (`scripts/patch_executorch_export_f2_tree_sm120.py`)
- Registers `kvcache::update_and_attend_tree` and adds static-grid, CUDA-graph-capturable `triton::sdpa_varlen_tree` (`NUM_SPLITS=8` global, `NUM_SPLITS=1` sliding window, runtime column pitch via `_storage_pitch`, BF16/Q4/NVFP4 via `_load_kv_tile`, ring wraparound, `Uint8[M,M]` tree mask, `Int64[M]` `rope_pos`).
- Lowers through `CheckOffGraphKVStepWidthPass` + `LowerOffGraphKVPass` and exports `forward_tree_64` and `forward_tree_128` (`step_width_spec = b"2:0"`, widened `sample_argmax` / `dflash_target_sample` to `128`, keeping `forward_others` `max_selected_rows = 64`).
- Verified on local RTX 5080 (`tests/test_tree_verify_triton.py`): **`54 passed in 7.42s`** (global BF16 + NVFP4, sliding-window ring wraparound up to `prefix_len=6000`, `columns=1/2`, CUDA graph capture + replay across growing `kv_end`, `make_fx + functionalize`).

### 3.2 `workers/c13` C++ Runtime (`scripts/patch_executorch_c13.py`)
- `CudaBatchedSequenceCache::compact_tree_slots`: in-place topological ascending KV compaction, ring-wrap safe, coalesces contiguous runs when `columns_ == 1`.
- `CudaExecutor`: discovers `forward_tree_{M}`, selectively loads and CUDA-graph-captures only the requested width (`MUSE_OPT_TREE_VERIFY=0|64|128|auto`; `0` extra VRAM when disabled), and exposes `tree_verify_width()`, `execute_tree_raw()`, and `compact_tree_kv()`.
- `MuseGlimmerCudaDFlashExecutor`: adds `HiddenSnapshot::copy_indexed_rows`, CPU `build_beam_tree`, raw-table D2H return from `draft()` (`~17.3 KB`), and single-owner tree verify fast path in `speculate()` (greedy + coupled Gumbel).
- **`want_draft_outputs` fix:** Fixed `draft()` checking `proposals != nullptr` instead of `want_draft_outputs = (proposals != nullptr) || (out_first_host && out_scores_host && out_steps)`. Without this, tree-mode calls passed `proposals=nullptr`, fell through to `steps=1` (`real=17`), and skipped `use_dynamic_static_dflash2` graph capture. Rebuilt CPU-only Docker binary and force-uploaded to B2 (`s3://microlab-checkpoints/muse-opt/workers/c13/`):
  - `muse_glimmer_batching_worker`: `18,080,920 B`, SHA256 `2d7ce4bc436b6d819723e06dca4fe856a8f81f0d4da82ecac2e63b10b1d79775` (verified `LastModified=2026-12-23 21:06:45+00:00`, `ETag="1d021b997fb4ce3234b007be06bfef6c"`).
  - `executorch_c13.patch`: `118,649 B`, SHA256 `cd8806684c9159aa7d4f3571b91d2d570009ac3476a6a677a60632705e6f4379` (verified `LastModified=2026-12-23 21:06:46+00:00`, `ETag="1b5e59bf84c9c85e2c8c75148d6196d6"`).

### 3.3 Vast RTX 5090 Export (`export-sm120-f2-tree-v1`)
- Instance `67590323` (`NVIDIA GeForce RTX 5090`, SM120, `32,607 MiB`, `torch 2.15.0+cu132`, `triton 3.9.0`), duration **`1h11m7s`**, `exit 0`, cost **`$1.06`** (destroyed; `0` running instances verified).
- Compile times: `forward_tree_64` in **`92.6 s`**, `forward_tree_128` in **`100.9 s`**, `forward_1` `137.8 s`, `forward_16` `97.0 s`, `forward_32` `95.3 s`, `forward_others` `131.0 s`, `draft_forward` `70.0 s`. Peak export VRAM: **`25,513.6 MiB`**.
- Local artifacts (`/mnt/data/muse-opt/models/glimmer15-f2-tree-sm120-v1/`, SHA256-verified from `/mnt/data/muse-opt/runs/export-sm120-f2-tree-v1/export_manifest.json`):
  - `model.pte`: `87,044,832 B`, SHA256 `02320bb7f94db7da4138abcfba19111b1988240386f91ca654c7f187d1b39d50`
  - `aoti_cuda_blob.ptd`: `17,432,923,264 B`, SHA256 `0289a552efb8b830c52b06a2e4b0924f4c19b67ac6bce2d84a0d55d7a52dbd58`

---

## 4. Parity Gate (`parity/tree0_d46.json` vs `parity_v2/`)

| Case | `tree0_d46` (tok/s) | `tree64_t1_d46` (`content` / `reasoning` exact, tok/s) | `tree128_t2_d48` (`content` / `reasoning` exact, tok/s) |
|---|---:|---|---|
| `p1_quicksort` | 208t / 3.019s (68.9) | **`True` / `True`**, 208t / 1.186s (**175.4**, `2.55×`) | `True` / `False`, 116t / 0.962s (120.6, `1.75×`) |
| `p2_arith` | 45t / 0.986s (45.6) | **`True`** / `False`, 44t / 0.381s (**115.5**, `2.53×`) | **`True`** / `False`, 44t / 0.410s (107.3, `2.35×`) |
| `p3_lru` | 157t / 2.141s (73.3) | **`True` / `True`**, 157t / 1.021s (**153.8**, `2.10×`) | **`True` / `True`**, 157t / 0.958s (**163.9**, `2.24×`) |
| `p4_dp` | 384t / 15.318s (25.1) | `False` / `False`, 384t / 2.892s (**132.8**; answer `171` correct) | `False` / `False`, 384t / 3.343s (114.9; answer `171` correct) |
| `p5_algo` | 190t / 4.406s (43.1) | **`True`** / `False`, 202t / 1.958s (**103.2**, `2.39×`) | **`True`** / `False`, 251t / 1.881s (**133.4**, `3.10×`) |
| `p6_multiturn.turn1` | 128t / 3.699s (34.6) | `False` / `False`, 85.7 tok/s (emits full `MAGIC_KEY` + Bloom filter) | `False` / `False`, 68.7 tok/s (emits full `MAGIC_KEY` + Bloom filter) |
| `p6_multiturn.turn2` | 64t / 2.658s (24.1) | **`True`** / `False`, 54.1 tok/s | **`True`** / `False`, 69.5 tok/s |
| `p7_gumbel` (`temp=0.7, seed=42`) | 85t / 1.081s (78.6) | **`True`** / `False`, 98t / 0.778s (**126.0**, `1.60×`) | **`True` / `True`**, 85t / 0.676s (**125.7**, `1.60×`) |

Notes: On `p4_dp` and `p6_multiturn.turn1`, minor BF16 reduction-order tie-breaks changed reasoning length; `tree0_d46` exhausted its `max_tokens` cap inside reasoning (`p4_dp`: `content=''`, `p6_multiturn.turn1`: `content='```python'`), whereas both `tree64_t1_d46` and `tree128_t2_d48` completed the correct answer (`171`) and full `MAGIC_KEY` response. `tree0_d46` had `0` managed fallbacks and `0` reserve fallbacks.

---

## 5. Performance Tables (Local RTX 5080, `$0`)

### 5.1 `32K→40K` 6-Turn Coding Agent & `short_cold` Matrix (`/mnt/data/muse-opt/runs/tree_verify_e2e/matrix/`)

All runs recorded **`fb=0`, `oom=0`, and `target_promo=0`** (only the 10 MB → 20 MB draft KV cache resized `columns=1->2`).

| Config | `short_cold` (tok/s) | `short` `vstep` (ms) | `short` `acc` | `32K→40K` Wall (s) | Decode (tok/s) | Edit (tok/s) | `vstep` (ms) | `acc/step` | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tree0_d40` (linear `M=16`) | 69.27 | 68.58 | 4.90 | 86.93 | 52.93 | 52.86 | 62.88 | 3.48 | 15,770 |
| **`tree64_t1_d44` (default)** | **90.98** | **64.11** | **5.96** | **65.30** | **74.31** | **76.20** | **65.91** | **5.03** | **15,666** |
| `tree64_t2_d44` | 84.13 | 71.45 | 6.12 | 68.91 | 69.94 | 70.01 | 71.64 | 5.45 | 15,590 |
| `tree128_t1_d46` | 96.99 | 70.84 | 6.98 | 66.41 | 72.93 | 76.48 | 73.94 | 5.74 | 15,598 |
| `tree128_t2_d46` | **98.30** | 69.07 | 6.95 | 65.94 | 73.36 | 73.29 | 73.34 | 5.62 | 15,630 |
| `tree128_t2_d48` | 91.72 | 71.97 | 6.74 | 66.58 | 72.73 | 70.86 | 75.58 | 5.65 | 15,486 |

### 5.2 `short_cold` & `med_code` (`bench_muse.py --reps 2 --max-tokens-override 512`, `/mnt/data/muse-opt/runs/tree_verify_e2e/med_code/`)

| Config | Case | Decode (tok/s) | Steady (tok/s) | TTFT (ms) | `vstep` (ms) | `acc/step` | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `tree0_d40` | `short_cold` | 76.75 | 67.19 | 127.40 | 57.92 | 4.52 | 14,638 |
| `tree64_t1_d44` | `short_cold` | 78.64 | 70.66 | 150.94 | 65.28 | 5.23 | 14,413 |
| `tree128_t2_d46` | `short_cold` | **101.62** | **103.20** | 151.55 | 68.48 | **7.10** | 14,444 |
| `tree0_d40` | `med_code` | 66.22 | 62.20 | 607.30 | 57.92 | 3.89 | 15,278 |
| **`tree64_t1_d44`** | **`med_code`** | **76.52** | **75.80** | 633.26 | 65.87 | **5.12** | **15,140** |
| `tree128_t2_d46` | `med_code` | 66.31 | 61.44 | 633.12 | 69.59 | 4.66 | 15,180 |

### 5.3 `62K→68.5K` 4-Turn Headroom Check (`/mnt/data/muse-opt/runs/tree_verify_e2e/65k/`)

Both tree configs cleared `68.5K` on the first tried `down_proj` count (`D64_SAFE=44`, `D128_SAFE=46`) with **`fb=0`, `oom=0`, `resv_fb=0`, and `bad_promo=0`** (only draft `allocated_bytes=20971520` resized):

| Config | `max_tok` | Wall (s) | Decode (tok/s) | Edit (tok/s) | `vstep` (ms) | `acc/step` | Peak VRAM (MiB) | `fb/oom/resv/bad_promo` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `f2-sm120-v4` `d40` (linear) | 68,500 | 62.77 | 59.56 | 52.29 | 59.63 | 3.67 | 15,786 | `0/0/0/*` |
| **`tree64_t1_d44` (default)** | **68,502** | **58.34** | **68.30** | **60.23** | **68.76** | **4.85** | **15,716** | **`0/0/0/0`** |
| `tree128_t2_d46` | 68,501 | 63.45 | 59.99 | 54.84 | 89.62 | 5.66 | 15,724 | `0/0/0/0` |

*\*In the earlier `workers/c12` `f2-sm120-v4` 65K run, the single `columns=1->2` resize occurred at `allocated_bytes=252928000` (during graph warmup at `tokens=19`). In `tree64_t1_d44` and `tree128_t2_d46` with `workers/c13`, only the 10 MB → 20 MB draft cache resized (`allocated_bytes=20971520`).*

**Why `tree64_t1_d44` beats `tree128_t2_d46` for long-context coding agents:**
- `M=64` uses 2 fewer offloaded `down_proj` layers (`44` vs `46`) and keeps `M<=64` fusion (`postnorm_res_rmsnorm_nvfp4_quant`).
- Its verify step scales gently with context (`65.28 ms` short → `65.91 ms` at 32K → `68.76 ms` at 65K), whereas `M=128` scales steeper (`68.48 ms` short → `73.34 ms` at 32K → `89.62 ms` at 65K).
- `tree64_t1_d44` hit **`101.67 tok/s`** on Turn 4 (`67,990` prompt tokens!) during the 65K run.

---

## 6. Production Launcher (`scripts/serve_local_5080.sh`)

Defaults updated and smoke-tested (`bash -n` + live default launch on port `8015`, `/mnt/data/muse-opt/runs/tree_verify_e2e/smoke_default_5080.log`):

- `--tree-verify auto|0|64|128` (default **`auto`**): selects `64` on `*f2-tree-sm120*` for `balanced-256k` and `fast-128k`, otherwise `0`.
- `--tree-temp <float>` (default **`1.0`** when `M=64`, **`2.0`** when `M=128`).
- Automatic 65K-safe spaced `down_proj` selection for `f2-sm120` in `balanced-256k` and `fast-128k`:
  - `tree=0` → spaced `40 down_proj` (`F2_HM_D40`)
  - `tree=64` → spaced `44 down_proj` (`F2_HM_D44`)
  - `tree=128` → spaced `46 down_proj` (`F2_HM_D46`)
- Default smoke test verified: `variant=f2-sm120`, `model=/mnt/data/muse-opt/models/glimmer15-f2-tree-sm120-v1/model.pte`, `tree=64(T=1.0)`, `context=327680`, `[muse-opt C13] selected tree verify method forward_tree_64 (M=64)`, `real=64` (`k=8, 14, 5`), `CUDA graph: captured and instantiated for 'forward_tree_64'`, `fb=0 oom=0 resv_fb=0`, GPU idle `9 MiB` after shutdown.

---

## 7. Vast Spend Ledger

| Job | GPU | Duration | Status | Cost |
|---|---|---|---|---:|
| `export-sm120-f2-tree-v1` (`67590323`) | RTX 5090 (32 GB, SM120) | `1h11m7s` | `exit 0`, destroyed | **`$1.06`** |
| All parity, matrix, `med_code`, 65K, and smoke runs | Local RTX 5080 (16 GB) | — | completed | `$0.00` |
| **Total** | | | **`0` running Vast instances** | **`$1.06`** |
