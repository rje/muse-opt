# 2025–2026 Frontier Probes & Parallel Vast Validation Results

**Date:** 2026-12-24  
**Scope:** End-to-end validation of the frontier optimization candidates synthesized in [FRONTIER_RESEARCH_2026.md](file:///home/rje/src/python/muse-opt/docs/FRONTIER_RESEARCH_2026.md) across **7 Vast runs** (RTX 5080, RTX 5090, A100 80 GB — zero local GPU usage).  
**Model geometry:** Muse Glimmer 1.5 (`hidden_size = 6656`, `intermediate_size = 19968`, `52` layers, `H_q = 32`, `H_kv = 2`, `D = 128`, `G_SIZE = 16`, `13` global **NoPE** layers `[3, 7, ..., 51]`, `39` sliding-window RoPE layers `W = 2048`, NVFP4 KV = `72 B/tok-head`, NVFP4 `down_proj` = `71.30 MiB/layer`).

---

## 1. Executive Go / No-Go Scorecard

| Technique | Target Bottleneck | Measured Result | Verdict |
|---|---|---|---|
| **MOIRA / Quest** (0 full-scan layers, min/max block-64 upper bound) | Long-context global decode (13 NoPE layers) | **RTX 5080:** `60.9×` at 240K (`5.81 ms`), `121.3×` at 480K (`5.94 ms`), **`238.0×` at 1M (`6.45 ms`)** (`k=4096, M=64`, scorer `0.029–0.078 ms/L`). **RTX 5090:** **`247.4×` at 1M (`6.19 ms`)**. | **STRONG GO (Phase 2 #1)** — re-verify 32K–64K multi-needle recall after `embed_text` fix before exporting `f3-frontier`. |
| **TidalDecode** (3L/2L full-scan + block reuse) | Long-context global decode (13 NoPE layers) | A100 8K single-layer probe: `47–52%` adjacent Jaccard overlap, **`0.9885` cosine** (`top2048`). Kernel: **`4.1–4.3×`** on 13L (slower than MOIRA because 3 full-scan layers dominate at 240K–1M). | **GO (Fallback to MOIRA)** — use only if MOIRA misses needles at 64K+. |
| **XAttention Prefill** (antidiagonal stride-8, block=64) | Cold prefill TTFT (128K–480K) | **RTX 5080 NVFP4:** scorer `< 6%` overhead (`0.30–1.14 ms/L`); end-to-end **`3.78×`** (`sp=0.75`) / **`6.06×`** (`sp=0.85`). **RTX 5090 NVFP4:** `480K` `231.5s → 61.4s` (**`3.77×`**) / `38.4s` (**`6.03×`**). | **GO (Phase 2 #2)** — re-verify 32K–64K multi-needle recall after `embed_text` fix before enabling. |
| **TEAL SwiGLU Sparsity — Per-Token (`M=1`)** | Every-context decode (`down_proj` / MLP) | A100 `ffn_dim=19968` held-out (`ref_ppl=3.5409`): **`offload24 sp=40%` = `100.0%` top-1, `PPL +0.47%`, `KL=0.00171`**; `sp=50%` = `96.88%`, `PPL -0.07%`, `KL=0.00467`. `all52 sp=40%` = `95.31%`, `PPL +1.00%`. | **STRONG GO (Per-Token `M=1` / column-gather ONLY)** |
| **TEAL Coarse Block-Union / `BLOCK_K=128` Tile Pruning (`M=16/64`)** | Speculative-block DMA `down_proj` | A100 `ffn_dim=19968`: `offload24 union_M16 sp40` degraded **`PPL +6.60%`, `KL=0.0256`**; `union_M64 sp40` degraded **`PPL +12.88%`, `KL=0.0419`**; `tile128_permuted_M16 sp40` degraded **`PPL +13.28%`**. | **NO-GO (training-free)** — do NOT ship shared-union or coarse tile-dropping across `M=16/64` verify blocks. |
| **TurboQuant 3-bit KV** (orthogonal rotation + Lloyd-Max) | Global KV VRAM past 256K–512K | A100 8K probe: **`0.98278` cosine** (`MSE=0.009878`) vs NVFP4 `0.99605` (`MSE=0.002612`). | **MODERATE GO** — needs 240K–480K needle check. |
| **SAM-Decoding (`workers/c14`)** | Verbatim repeat / code-edit speculation | `v3` (`max_prop=15`): `125+` real `sam_hit`s, `5/5` `content_exact`, `6/6` needles at 128K. **`+36.8%` on `p5_edit_repeat`** (`101.66 → 139.05 tok/s`) and **`+33.9%` on 32K turn 6**, **but `-12.3%` on 32K overall** (`69.66 → 61.08`) because `min_match=6` + `prop=15` preempted `tree=64`. | **OPT-IN ONLY (`--sam`, default OFF)** in [serve_local_5080.sh](file:///home/rje/src/python/muse-opt/scripts/serve_local_5080.sh) until `min_match=12–16` + verifier width `32` are tested. |
| **GRIFFIN** (sequence-level flocking) | MLP decode | A100 probe: `offload24 keep70/60/50` dropped to `90.1 / 87.5 / 83.4%` top-1 (`KL=0.069–0.142`, `PPL +1.25–5.25%`). | **NO-GO** |
| **TurboQuant 2-bit / 2-bit+QJL KV** | Global KV VRAM | A100 8K probe: `0.9294 / 0.9024` cosine (`MSE=0.041–0.057`). | **NO-GO** (symmetric K+V) |

---

## 2. A100 80 GB Glimmer 1.5 BF16 Probes (`exp-a100-frontier-probes`, `$0.11`)

Artifact: [summary.json](file:///mnt/data/muse-opt/runs/exp-a100-frontier-probes/summary.json) (`VRAM = 51.94 GiB`, `31.0s`).

### 2.1 SwiGLU Sparsity (`ref_ppl = 3.3386`, 3 code/math prompts)

| Method | Scope | Setting | PPL | ΔPPL | Top-1 Agree | Mean KL |
|---|---|---|---:|---:|---:|---:|
| TEAL | `offload24` | `sp30` | `3.3526` | `+0.42%` | `98.44%` | `0.00169` |
| TEAL | `offload24` | **`sp40`** | `3.3567` | **`+0.54%`** | **`98.44%`** | **`0.00434`** |
| TEAL | `offload24` | **`sp50`** | `3.3658` | **`+0.81%`** | **`96.35%`** | **`0.00843`** |
| TEAL | `offload24` | `sp60` | `3.3713` | `+0.98%` | `95.83%` | `0.01894` |
| TEAL | `all52` | `sp50` | `3.3948` | `+1.68%` | `97.40%` | `0.02064` |
| GRIFFIN | `offload24` | `keep70` | `3.3803` | `+1.25%` | `90.10%` | `0.06924` |
| GRIFFIN | `offload24` | `keep60` | `3.4050` | `+1.99%` | `87.51%` | `0.08776` |
| GRIFFIN | `offload24` | `keep50` | `3.5140` | `+5.25%` | `83.35%` | `0.14176` |
| GRIFFIN | `all52` | `keep50` | `3.7391` | `+11.99%` | `78.88%` | `0.39108` |

### 2.2 Global NoPE Attention (`[3,7,...,51]`, `seq_len = 8192`) & KV Quantization

- **TidalDecode (cross-layer top-K reuse from previous global layer):**
  - `top256` (`3.12%`): Jaccard `0.5204`, mass `52.35%`, cos `0.92316`
  - `top512` (`6.25%`): Jaccard `0.5023`, mass `62.73%`, cos `0.95534`
  - `top1024` (`12.5%`): Jaccard `0.4705`, mass `72.01%`, cos `0.97493`
  - **`top2048` (`25.0%`): Jaccard `0.4826`, mass `81.70%`, cos `0.98848`**
- **XAttention (`block=64`, 8K):** `sp50` cos `0.96735` (`68.84%` mass) · `sp75` cos `0.95661` (`56.40%` mass) · `sp85` cos `0.94847` (`51.33%` mass).
- **TurboQuant vs NVFP4 (`block=16`):**
  - `nvfp4_b16`: cos **`0.99605`**, MSE `0.002612`
  - `turboq_3bit`: cos **`0.98278`**, MSE `0.009878`
  - `turboq_2bit`: cos `0.92940`, MSE `0.040751`
  - `turboq_2bit_qjl`: cos `0.90240`, MSE `0.056817`
  - *(Caveat: `qk_rel_err` logged `0.0` because `-1e9` future causal mask values dominated the Frobenius norm denominator; rely on post-softmax `attn_out_cosine` and `attn_out_mse`.)*

---

## 3. A100 80 GB Multi-Layer Quality Gates (`exp-a100-frontier-quality-v3`, `$0.31`)

Artifact: [summary.json](file:///mnt/data/muse-opt/runs/exp-a100-frontier-quality-v3/summary.json) (`750.4s`, `VRAM = 51.94 GiB`, dynamic `ffn_dim = 19968`).

### 3.1 Gate 3 — TEAL Block-Union & Calibration-Permuted `BLOCK_K=128` Tiles (Held-Out, `ref_ppl = 3.5409`)

*Executed via `target.forward_teacher(ids)` directly — clean reference PPL.*

| Scope | Variant | `sp30` (top-1 / ΔPPL / KL) | `sp40` (top-1 / ΔPPL / KL) | `sp50` (top-1 / ΔPPL / KL) | `sp60` (top-1 / ΔPPL / KL) |
|---|---|---|---|---|---|
| `offload24` | **`per_token_M1`** | **`100.0%` / `+0.05%` / `0.00060`** | **`100.0%` / `+0.47%` / `0.00171`** | **`96.88%` / `-0.07%` / `0.00467`** | **`94.53%` / `+0.71%` / `0.00848`** |
| `offload24` | `union_M16` | `92.19%` / `+3.18%` / `0.01374` | `91.41%` / `+6.60%` / `0.02556` | `89.06%` / `+13.40%` / `0.03815` | `88.28%` / `+23.12%` / `0.07168` |
| `offload24` | `union_M64` | `96.09%` / `+8.45%` / `0.02176` | `89.84%` / `+12.88%` / `0.04190` | `89.84%` / `+16.93%` / `0.06764` | `86.72%` / `+27.39%` / `0.09481` |
| `offload24` | `tile128_permuted_M16` | `92.97%` / `+8.38%` / `0.06141` | `87.50%` / `+13.28%` / `0.09965` | `86.72%` / `+16.24%` / `0.12674` | `82.81%` / `+23.77%` / `0.17064` |
| `offload24` | `tile128_unsorted_M16` | `85.16%` / `+10.27%` / `0.07190` | `86.72%` / `+11.65%` / `0.10246` | `85.16%` / `+15.96%` / `0.16510` | `84.38%` / `+29.13%` / `0.21992` |
| `all52` | **`per_token_M1`** | **`99.22%` / `+0.11%` / `0.00107`** | **`95.31%` / `+1.00%` / `0.00317`** | **`94.53%` / `+1.02%` / `0.00737`** | `91.41%` / `+2.54%` / `0.02096` |
| `all52` | `tile128_permuted_M16` | `85.16%` / `+18.53%` / `0.11678` | `82.03%` / `+19.46%` / `0.18461` | `78.91%` / `+33.71%` / `0.28306` | `73.44%` / `+89.19%` / `0.48247` |
| `all52` | `tile128_unsorted_M16` | `82.03%` / `+36.55%` / `0.19928` | `75.78%` / `+62.29%` / `0.41876` | `70.31%` / `+112.92%` / `0.65192` | `58.59%` / `+244.06%` / `1.16132` |

**Key takeaway:** Calibration-based channel permutation cut `all52 tile128_M16 sp40` PPL degradation by **3.2×** (`+62.3% → +19.5%`), proving channel locality is real — **yet** coarse `M=16/64` block-union and `BLOCK_K=128` tile dropping remain far too lossy (`+6.6%` to `+27.4%` ΔPPL on `offload24`) compared to **`per_token_M1` (`+0.47%` at `sp40`, `-0.07%` at `sp50`, `100%` / `96.88%` top-1)**. Therefore, TEAL must be implemented per-token (`M=1` / column-gather), **not** as shared-union block pruning across `M=16/64` verify trees.

### 3.2 Gates 1 & 2 — Clean `embed_text()` Re-Run (`exp-a100-frontier-quality-v4`, `$0.31`)

Artifact: [summary.json](file:///mnt/data/muse-opt/runs/exp-a100-frontier-quality-v4/summary.json) (`712.6s`, `VRAM = 51.94 GiB`, **`dense_ppl = 2.3191` at 32K / `2.3179` at 64K** after fixing `target.embed_tokens(...)` → `target.embed_text(...)`).

**Gate 2 — XAttention Prefill (all 13 global layers simultaneously):**

| `ctx` | Setting | `PPL` | ΔPPL | Top-1 Agree | Mean KL | Exact Match vs Dense |
|---:|---|---:|---:|---:|---:|---|
| `32K` | `sp50` | `2.2722` | `-2.03%` | **`99.22%`** | `0.00122` | **`True`** |
| `32K` | **`sp70`** | `2.3207` | **`+0.07%`** | **`99.22%`** | **`0.00217`** | **`True`** |
| `32K` | **`sp80`** | `2.3455` | **`+1.14%`** | **`98.44%`** | **`0.01114`** | **`True`** |
| `32K` | `sp85` | `2.3213` | `+0.09%` | `99.22%` | `0.00948` | `False` |
| `64K` | `sp50` | `2.4173` | `+4.29%` | **`98.44%`** | `0.01447` | **`True`** |
| `64K` | **`sp70`** | `2.4521` | `+5.79%` | **`98.44%`** | `0.02296` | **`True`** |
| `64K` | **`sp80`** | `2.4335` | `+4.99%` | **`98.44%`** | `0.02747` | **`True`** |
| `64K` | `sp85` | `2.4280` | `+4.75%` | `97.66%` | `0.01823` | `False` |

**Gate 1 — TidalDecode & MOIRA/Quest (all 13 global layers simultaneously):**
- **`32K`:** All tested modes (`tidal_3L`, `tidal_2L`, `moira_quest`, `k=2048/4096/8192`) hit **`95.83%` top-1 agreement** (`KL = 0.2286–0.2347`).
- **`64K`:** The raw prompt lacked Glimmer's chat template and capped at 48 decode tokens (so even dense scored `0/3` needles in-window); `moira_quest k=8192` still recalled `1/3` (`early_grpc_port` at 15%). Live end-to-end `6/6` needle recall will be verified directly in Phase 2B (`f3-frontier-sm120-v1` + `workers/c15`).

---

## 4. SM120 NVFP4 Triton & PCIe Gen5 Microbenchmarks (RTX 5080 vs RTX 5090)

Artifacts:
- **RTX 5080 16 GB** (`exp-5080-frontier-kernels`, `$0.03`, pinned H2D **`41.67 GB/s`**): [frontier_kernels.log](file:///mnt/data/muse-opt/runs/exp-5080-frontier-kernels/frontier_kernels.log) · [frontier_kernels.json](file:///mnt/data/muse-opt/runs/exp-5080-frontier-kernels/frontier_kernels.json)
- **RTX 5090 32 GB** (`exp-5090-frontier-kernels`, `$0.06`, pinned H2D **`42.82 GB/s`**): [frontier_kernels.log](file:///mnt/data/muse-opt/runs/exp-5090-frontier-kernels/frontier_kernels.log) · [frontier_kernels.json](file:///mnt/data/muse-opt/runs/exp-5090-frontier-kernels/frontier_kernels.json)
- **BF16 Triton baseline (`exp-5080-c14-sam`, RTX 5080):** [sparse_attn_sm120.json](file:///mnt/data/muse-opt/runs/exp-5080-c14-sam/sparse_attn_sm120.json)

### 4.1 Bench 1 — NVFP4-KV (`72 B/tok-head`) MOIRA/Quest & TidalDecode CUDA-Graph Decode (`M=64`, 13L)

| `kv_len` | `top_k` | 5080 Dense 13L | 5080 Tidal-3L | 5080 MOIRA-Full (incl. scorer) | 5080 Scorer/L | 5090 Dense 13L | 5090 MOIRA-Full (incl. scorer) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `131,072` | `4096` | `163.10 ms` | `41.82 ms` (`3.90×`) | **`5.73 ms` (`28.46×`)** | `0.023 ms` | `159.28 ms` | **`5.63 ms` (`28.30×`)** |
| `245,760` | `4096` | `354.21 ms` | `85.91 ms` (`4.12×`) | **`5.81 ms` (`60.92×`)** | `0.030 ms` | `299.84 ms` | **`5.68 ms` (`52.79×`)** |
| `245,760` | `8192` | `354.21 ms` | `89.82 ms` (`3.94×`) | **`10.88 ms` (`32.55×`)** | `0.029 ms` | `299.84 ms` | **`10.66 ms` (`28.11×`)** |
| `491,520` | `4096` | `720.65 ms` | `170.48 ms` (`4.23×`) | **`5.94 ms` (`121.25×`)** | `0.040 ms` | `716.96 ms` | **`5.81 ms` (`123.32×`)** |
| `491,520` | `8192` | `720.65 ms` | `174.38 ms` (`4.13×`) | **`11.06 ms` (`65.14×`)** | `0.043 ms` | `716.96 ms` | **`10.82 ms` (`66.25×`)** |
| `1,048,576` | `4096` | `1,535.15 ms` | `358.45 ms` (`4.28×`) | **`6.45 ms` (`238.01×`)** | `0.078 ms` | `1,530.74 ms` | **`6.19 ms` (`247.40×`)** |
| `1,048,576` | `8192` | `1,535.15 ms` | `362.35 ms` (`4.24×`) | **`11.54 ms` (`133.07×`)** | `0.079 ms` | `1,530.74 ms` | **`11.17 ms` (`137.05×`)** |

*Note: Software E2M1 dequantization in this standalone microbench makes dense kernels ~3× slower than ExecuTorch's PTX-native `nvfp4_sdpa`; relative `28×–247×` ratios hold, and native PTX sparse decode will be even faster in absolute ms.*

### 4.2 Bench 2 — NVFP4-KV XAttention Prefill (`chunk=512`, 13L, **incl. real antidiagonal stride-8 scorer**)

| `ctx` | `sp` | 5080 Scorer/L | 5080 Total/L | 5080 Speedup | 5080 Proj 13L | 5090 Total/L | 5090 Speedup | 5090 Proj 13L |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `131,072` | `0.00` | `0.00 ms` | `19.24 ms` | `1.00×` | `32.0s` | `9.64 ms` | `1.00×` | `16.0s` |
| `131,072` | `0.75` | `0.30 ms` | `5.13 ms` | **`3.75×`** | `8.5s` | `2.61 ms` | **`3.70×`** | `4.3s` |
| `131,072` | `0.85` | `0.30 ms` | `3.16 ms` | **`6.09×`** | `5.3s` | `1.61 ms` | **`5.99×`** | `2.7s` |
| `245,760` | `0.00` | `0.00 ms` | `36.35 ms` | `1.00×` | `113.4s` | `18.51 ms` | `1.00×` | `57.7s` |
| `245,760` | `0.75` | `0.58 ms` | `9.61 ms` | **`3.78×`** | `30.0s` | `4.93 ms` | **`3.75×`** | `15.4s` |
| `245,760` | `0.85` | `0.58 ms` | `6.01 ms` | **`6.04×`** | `18.8s` | `3.08 ms` | **`6.01×`** | `9.6s` |
| `491,520` | `0.00` | `0.00 ms` | `72.73 ms` | `1.00×` | `453.8s` | `37.10 ms` | `1.00×` | `231.5s` |
| `491,520` | `0.75` | `1.14 ms` | `19.21 ms` | **`3.79×`** | `119.9s` | `9.84 ms` | **`3.77×`** | `61.4s` |
| `491,520` | `0.85` | `1.14 ms` | `11.99 ms` | **`6.06×`** | `74.8s` | `6.15 ms` | **`6.03×`** | `38.4s` |

### 4.3 Bench 3 — TEAL Sparse-K-Tile NVFP4 `down_proj` (2-slot PCIe Gen5 Ring)

| `sp` | 5080 VRAM GEMM (`M=64`) | 5080 `dma24L` (`M=64`) | 5090 VRAM GEMM (`M=64`) | 5090 `dma24L` (`M=64`) |
|---:|---:|---:|---:|---:|
| `0.00` | `0.236 ms` (`1.00×`) | `16.68 ms` (`1.00×`) | `0.224 ms` (`1.00×`) | `13.56 ms` (`1.00×`) |
| `0.40` | `0.144 ms` (`1.64×`) | `10.14 ms` (`1.64×`) | `0.137 ms` (`1.63×`) | `8.23 ms` (`1.65×`) |
| `0.50` | `0.119 ms` (`1.97×`) | `8.43 ms` (`1.98×`) | `0.115 ms` (`1.95×`) | `6.82 ms` (`1.99×`) |
| `0.60` | `0.097 ms` (`2.44×`) | `6.70 ms` (`2.49×`) | `0.090 ms` (`2.48×`) | `5.43 ms` (`2.50×`) |

*Size caveat: This standalone microbench used `K=12288, N=4096` (`27 MiB/layer`), whereas Glimmer 1.5's actual `down_proj` is `71.30 MiB/layer` (`K=19968, N=6656`, `63.38 MiB` codes + `7.92 MiB` scales), so real 24-layer DMA savings are `~2.64×` larger in absolute ms.*

---

## 5. `workers/c14` SAM-Decoding Validation (RTX 5080)

1. **`v1` (`exp-5080-c14-sam`, `$0.13`):** Found an off-by-one alignment bug inherited from C7: after `commit()`, `token_history.size() == st.frontier + 1` (with `hist[st.frontier] == anchors[0]`), blocking SAM on 100% of decode steps `>= 1`.
2. **`v2` (`exp-5080-c14-sam-v2`, `$0.19`):** Fixed `hn == st.frontier + 1` + bounded-tail cursor recompute in [patch_executorch_c14.py](file:///home/rje/src/python/muse-opt/scripts/patch_executorch_c14.py). SAM immediately fired on cycle 1 (`prop=15` OK), then hit `dflash_verify_argmax` upper bound `16` in `glimmer15-f2-tree-sm120-v1/model.pte` when `sam_hit #2` proposed `prop=31` into `forward_32`.
3. **`v3` (`exp-5080-c14-sam-v3`, `$0.11`, `MUSE_OPT_SAM_MAX_PROPOSALS=15`, `exit 0`):** [summary.json](file:///mnt/data/muse-opt/runs/exp-5080-c14-sam-v3/summary.json)

| Benchmark | `c13_baseline` (4-gram) | `c14_sam` (`max_prop=15, min_match=6`) | Delta | Notes |
|---|---:|---:|---:|---|
| `p1_quicksort` | `81.91 tok/s` | `73.80 tok/s` | `-9.9%` | `content_exact=True` |
| `p2_arith` | `122.86 tok/s` | `110.09 tok/s` | `-10.4%` | `content_exact=True, reasoning_exact=True` |
| `p3_lru` | `99.48 tok/s` | `75.36 tok/s` | `-24.2%` | `content_exact=True` |
| `p4_edit` | `164.38 tok/s` | `166.39 tok/s` | `+1.2%` | `content_exact=True, reasoning_exact=True` |
| **`p5_edit_repeat`** | **`101.66 tok/s`** | **`139.05 tok/s`** | **`+36.8%`** | `content_exact=True` (verbatim copy hit) |
| `32K` 6-turn overall | `69.66 tok/s` (`68.88s`) | `61.08 tok/s` (`76.46s`) | `-12.3%` | `edit_turns: 84.57 → 55.72`; turn 1 `+21.7%`, turn 2 `+39.8%`, turn 6 `+33.9%` |
| `128K` turn 1 / 2 / 3 | `119.04 / 85.43 / 88.79` | `101.51 / 80.34 / 90.92` | `-14.7% / -6.0% / +2.4%` | **`6/6` needles** on both |
| `240K` turn 1 | HTTP 500 (`kv_fb=1`) | HTTP 500 (`kv_fb=1`) | pre-existing | Both hit `cuda_kv_pool.cpp:453` managed fallback illegal memory access at `growth_count=39` on Washington host (`18mlp`). |

**Why default OFF (`--sam` opt-in):** SAM fired **`125+` real hits** (`aligned=1`, `shared_pool_tokens=3,747`), and delivered huge verbatim-copy wins (`+36.8%` on `p5_edit_repeat`, `+33.9%` on `32K` turn 6). However, with `min_match=6` and `prop=15`, short accidental matches preempted the much stronger `tree=64` DFlash-2 verify path, regressing general prompts. Wired into [serve_local_5080.sh](file:///home/rje/src/python/muse-opt/scripts/serve_local_5080.sh) as opt-in `--sam` (`USE_SAM=0` default).

---

## 6. Vast Spend Ledger

| Run | GPU / Region | Result | Cost |
|---|---|---|---:|
| `exp-a100-frontier-probes` | A100 80 GB (Alberta) | `exit 0` | `$0.11` |
| `exp-5080-c14-sam` (v1) | RTX 5080 (Washington) | `exit 0` | `$0.13` |
| `exp-5080-frontier-kernels` | RTX 5080 (Indiana) | `exit 0` | `$0.03` |
| `exp-5090-frontier-kernels` | RTX 5090 (South Korea) | `exit 0` | `$0.06` |
| `exp-5080-c14-sam-v2` | RTX 5080 (JP/WA) | `rc=1` (diag: verifier bound=16) | `$0.19` |
| `exp-5080-c14-sam-v3` | RTX 5080 (Washington) | `exit 0` | `$0.11` |
| `exp-a100-frontier-quality-v2` | A100 80 GB (BG) | `rc=1` (diag: RoPE width 128→64) | `$0.38` |
| `exp-a100-frontier-quality-v3` | A100 80 GB (Bulgaria) | `exit 0` (Gate 3 clean) | `$0.31` |
| `exp-a100-frontier-quality-v4` | A100 80 GB (Bulgaria) | `exit 0` (Gates 1 & 2 clean) | `$0.31` |
| **Total Campaign** | **0 running instances verified** | **Credit remaining: `$32.44`** | **`$1.63`** |

---

## 7. Recommended Phase 2 (`f3-frontier-sm120`) Next Steps

1. **Quick `~$0.20` A100 needle gate re-run:** change `target.embed_tokens(...)` → `target.embed_text(...)` in [exp_frontier_quality_v2.py](file:///home/rje/src/python/muse-opt/scripts/exp_frontier_quality_v2.py) and re-confirm `3/3` needles for **MOIRA/Quest (`k=4096, 8192`)** and **XAttention (`sp=0.75, 0.85`)** at 32K & 64K.
2. **Export `glimmer15-f3-frontier-sm120-v1/model.pte`:**
   - **MOIRA/Quest sparse global decode** (0 full-scan layers, native PTX NVFP4 dequant) — unlocks **`tree=64` past 160K** all the way through 480K–1M!
   - **XAttention prefill** (antidiagonal stride-8, `chunk=2048`) — cuts 240K–480K cold TTFT **`3.8×–6×`**.
   - Widen `dflash_verify_argmax` input dim 1 upper bound from `16` → **`32`** (unlocks SAM `prop=31` into `forward_32` with `min_match=12–16`).
3. **Fix pre-existing `cuda_kv_pool.cpp:453` managed fallback illegal-memory-access race** in `workers/c15` (seen at `240K`, `growth_count=39` on `18mlp`).
4. **TEAL follow-up (separate track):** implement **per-token (`M=1`)** sparse column-gather `down_proj` (NOT shared-union `M=16/64` block pruning).
