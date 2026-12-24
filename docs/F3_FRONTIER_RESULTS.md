# Phase 2B Results — `glimmer15-f3-frontier-sm120-v1` + `workers/c15`

End-to-end ExecuTorch Blackwell (`sm_120`) export and live multi-GPU validation of the **Phase 2B F3 Frontier stack**, run strictly on Vast (**local GPU untouched**).

## Summary

- **Export artifact:** `s3://microlab-checkpoints/muse-opt/artifacts/glimmer15-f3-frontier-sm120-v1/`
  - `model.pte`: `80,947,424` B (`77.2 MB`, `sha256: bdcf9f5bc506d24e669495b0b8e136317fb6c24b511979c9cac63fab9708a251`)
  - `aoti_cuda_blob.ptd`: `17,432,912,512` B (`16.2 GiB`, `sha256: 9187ba9474de475c7188b4c4eb509f6e6b2ff0022d9cbafd1b0c9ec1f35a4bc3`)
  - Peak export VRAM: `25,513.6 MiB` (`export-sm120-f3-frontier-v6`, `exit 0`, `46m46s`, `$0.59`)
- **What shipped in `f3-frontier`:**
  1. **TidalDecode-3L** sparse global decode (`{3, 19, 35}` exact dense anchor layers + `10` sparse global layers attending to top-`128` block-`64` = `8,192` tokens via pure-Triton vectorized `_tidal_select_topb_kernel`; exact dense `<= 16,384`; zero `torch.topk` fallback kernels; applied to `forward_tree_64`, `forward_16`, and `forward_32`).
  2. **Pure-Triton XAttention Prefill** (antidiagonal stride-8 scorer with persistent 64-CTA grid + SSA-safe branchless binary-search histogram selector + compacted block-index attend; `sp=0.75`, `sink=4`, `local=8`; exact dense `<= 16,384`).
  3. **Widened DFlash verifiers** (`verify_max = max(block, 32)`) unlocking `SAM-Decoding` `prop=31` into `forward_32`.
  4. **`workers/c15`** Host-preferred managed KV fallback (`cudaMemLocation` API for CUDA 13.2 + `cudaMemcpyDefault`).
- **Quality & stability:**
  - **Parity (`<16K`, `p1..p5`):** **`5/5` bit-exact token-for-token** on BOTH RTX 5080 and RTX 5090 (vs `c13_baseline` AND `SAM=1`).
  - **Long-context needle recall (`128K / 240K / 480K`):** **`36/36` (100%)** across every tested tier on BOTH GPUs.
  - **Stability (`workers/c15`):** **`0` illegal memory accesses, `0` OOMs, `0` `alloc_fb`** across all runs — including `21` Host-preferred managed KV fallbacks at 128K/240K (`18mlp`) and `45` at 480K (`24mlp`) on 16 GB RTX 5080.

---

## 1. Pre-Export Kernel Preflight (Vast RTX 5090, `v6`)

From `/mnt/data/muse-opt/runs/export-sm120-f3-frontier-v6/f3_preflight.log`:

| Check | Result |
|---|---|
| `sdpa_varlen_tidal` `M=64` tree @ `4096` | `max_diff anchor=0.000000`, `sparse(dense_fb)=0.000000` |
| `sdpa_varlen_tidal` `M=64` tree CUDA Graph @ `65536` | `dense=0.890 ms`, `anchor=1.069 ms`, `sparse=0.126 ms` (**`7.04×`**); `128` unique blocks + sink + local verified |
| `sdpa_varlen_tidal` `M=16` linear CUDA Graph @ `65536` | `anchor=0.625 ms`, `sparse=0.065 ms` (**`9.65×`**) |
| XAttention NVFP4 prefill @ `4096` | `max_diff=0.003906` |
| XAttention NVFP4 prefill @ `65536` (`T=512`) | `dense=4.052 ms`, `xattn=1.884 ms` (**`2.15×`**) |
| `torch.export` + `torch.compile(inductor)` | Both XAttention (`mark_dynamic(T)`, 4K & 64K) and TidalDecode (`mode=1,2`) passed |

---

## 2. RTX 5080 (16 GB, PCIe Gen5 x16) — `f3-frontier + c15` vs Baseline (`f2-tree + c13`)

Runs:
- New: `/mnt/data/muse-opt/runs/exp-5080-f3-frontier-val/` (`exit 0`, `14m`, `$0.87`, Ontario, CA, `tree_max_frontier=0`)
- Baseline 32K: `/mnt/data/muse-opt/runs/exp-5080-c14-sam-v3/` (`c13_baseline`)
- Baseline 128K/240K/480K: `/mnt/data/muse-opt/runs/exp-5080-tree-512k-vram/` (`gated_18mlp_256k` / `vram512k_24mlp_gated`)

### 2a. Long-Context Agent Benchmarks (Un-gated `tree=64`)

| Tier (Profile) | Metric | Baseline (`f2-tree + c13` gated) | `f3-frontier + c15` (un-gated) | Change |
|---|---|---:|---:|---:|
| **128K** (`18mlp`) | Cold TTFT | `48.20 s` | **`36.73 s`** | **`1.31×` faster** |
| | Prefill tok/s | `2,658.9` | **`3,488.7`** | **`+31.2%`** |
| | Turn 1 / 2 / 3 decode | `120.2 / 83.4 / 84.9` | **`124.6 / 96.5 / 106.7 tok/s`** | **`+3.7% / +15.7% / +25.7%`** |
| | Needles | `6/6` | **`6/6`** | — |
| **240K** (`18mlp`) | Cold TTFT | `151.93 s` | **`95.09 s`** | **`1.60×` faster (`-56.8s`)** |
| | Prefill tok/s | `1,580.7` | **`2,525.7`** | **`+59.8%`** |
| | Turn 1 / 2 / 3 decode | `109.9 / 65.4 / 71.3` | `92.3 /` **`93.8 / 74.8 tok/s`** | **`+43.4%` T2, `+4.9%` T3** |
| | Needles | `5/6` | **`6/6`** | **`+1` needle** |
| **480K** (`24mlp`) | Cold TTFT | `550.50 s` | **`297.03 s`** | **`1.85×` faster (`-253.5s`)** |
| | Prefill tok/s | `872.3` | **`1,616.7`** | **`+85.4%`** |
| | Turn 1 / 2 / 3 decode | `70.7 / 47.8 / 55.6` | `62.0 /` **`61.0 / 58.0 tok/s`** | **`+27.4%` T2, `+4.3%` T3** |
| | Needles | `6/6` | **`6/6`** | — |

> **Peak VRAM (5080):** `15,508 MiB` (128K), `15,828 MiB` (240K, `c15_kv_fb=21`), `15,840 MiB` (480K, `c15_kv_fb=45`). Zero illegal memory accesses, zero OOMs.

### 2b. 32K Coding Agent & SAM-Decoding (`min_match=12, max_prop=31`)

| Config | Cold TTFT | Cached TTFT p50 | Overall Decode | Edit Decode | Total Wall |
|---|---:|---:|---:|---:|---:|
| Baseline `c13` (`f2-tree`, `SAM=0`) | `7,886 ms` | `825 ms` | `69.66 tok/s` | `84.57 tok/s` | `68.88 s` |
| **`f3-frontier + c15` (`SAM=0`)** | **`7,508 ms`** | **`727 ms`** | **`77.96 tok/s` (`+11.9%`)** | **`89.52 tok/s` (`+5.9%`)** | **`61.97 s` (`-10.0%`)** |
| `f3-frontier + c15` (`SAM=1`, `min=12, max=31`) | `7,488 ms` | `652 ms` | `64.78 tok/s` (`-16.9%`) | `59.54 tok/s` (`-33.5%`) | `71.94 s` |

Parity (`<16K`, `5/5` bit-exact across all three):
- `p1_quicksort`: `80.95` (`SAM=0`) / `82.99` (`SAM=1`) / `81.91` (`c13`)
- `p2_arith`: `123.81` / `118.95` / `122.86`
- `p3_lru`: `114.01` / `83.22` / `99.48`
- `p4_edit`: `168.91` / **`221.08` (`+30.9%`)** / `164.38`
- `p5_edit_repeat`: **`133.81`** / `120.67` / `101.66`

---

## 3. RTX 5090 (32 GB, Full-VRAM, Zero Offload) — `f3-frontier + c15`

Run: `/mnt/data/muse-opt/runs/exp-5090-f3-frontier-val/` (`exit 0`, `11m20s`, `$0.25`, France, FR, `tree_max_frontier=0`).

### 3a. Long-Context Agent Benchmarks (Full-VRAM, Un-gated `tree=64`)

| Tier | Cold TTFT | Prefill tok/s | T1 / T2 / T3 Decode tok/s | vstep ms | Needles | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **128K** | **`20.25 s`** | **`6,329.7`** | **`309.1 / 256.9 / 251.9`** | `30.98–32.78` | **`6/6`** | `20.1 GB` |
| **240K** | **`47.47 s`** | **`5,059.1`** | **`258.4 / 213.7 / 194.9`** | `36.49–38.37` | **`6/6`** | `20.6 GB` |
| **480K** | **`136.21 s`** | **`3,525.5`** | **`184.4 / 182.4 / 192.8`** | `48.55–49.62` | **`6/6`** | `21.6 GB` |

### 3b. 32K Coding Agent & Parity (`5/5` bit-exact)

| Config | Cold TTFT | Cached TTFT p50 | Overall Decode | Edit Decode | Total Wall |
|---|---:|---:|---:|---:|---:|
| **`f3-frontier + c15` (`SAM=0`)** | `4,155 ms` | `374 ms` | **`240.91 tok/s`** | **`305.27 tok/s`** | **`22.44 s`** |
| `f3-frontier + c15` (`SAM=1`, `min=12, max=31`) | `4,251 ms` | `364 ms` | `191.29 tok/s` (`-20.6%`) | `188.73 tok/s` (`-38.2%`) | `26.77 s` |

Parity (`<16K`, `5/5` bit-exact vs `c13_5080` and `SAM=1`):
- `p1_quicksort`: `309.09` (`SAM=0`) / `320.68` (`SAM=1`)
- `p2_arith`: `465.73` / `371.35`
- `p3_lru`: `340.62` / `371.41`
- `p4_edit`: `649.61` / **`999.03` (`+53.8%`!)**
- `p5_edit_repeat`: `470.27` / `471.87`

---

## 4. Launcher Policy Decision

Updated [serve_local_5080.sh](file:///home/rje/src/python/muse-opt/scripts/serve_local_5080.sh):
- **Auto-select `glimmer15-f3-frontier-sm120-v1`** when present under `/mnt/data/muse-opt/models/` (falling back to `f2-tree-sm120-v1` → `f2-sm120-v4` → stock).
- **Default `TREE_MAX_FRONTIER=0` (un-gated `tree=64`)** on `f3-frontier` for `balanced-256k`, `fast-128k`, and `deep-512k`.
- **Keep `USE_SAM=0` default** — widened `forward_32` (`prop=31`) works cleanly with zero errors and crushes verbatim edits (`221 tok/s` on 5080, `999 tok/s` on 5090), but preempts `tree=64` on general 32K coding agent turns (`-16.9%` on 5080, `-20.6%` on 5090). Users can opt in via `--sam` (defaults `--sam-max-proposals 31` on `f3-frontier`, `15` on `f2-tree`).

---

## 5. Vast Spend Ledger (Phase 2B)

Starting balance after Phase 1/2A (`FRONTIER_PROBES_2026_RESULTS.md`): **`~$32.44`**

| Job | GPU / Region | Result | Cost |
|---|---|---|---:|
| `export-sm120-f3-frontier-v1` | RTX 5090 | `rc=1` (preflight `Optional` import) | `$0.08` |
| `export-sm120-f3-frontier-v2` | RTX 5090 | `rc=1` (preflight `tidal_out` alias) | `$0.09` |
| `export-sm120-f3-frontier-v3` | RTX 5090 (Romania) | `rc=1` (preflight `dynamic=True` SymInt test bug) | `$0.08` |
| `export-sm120-f3-frontier-v4` | RTX 5090 (Indiana) | `rc=1` (`LowerOffGraphKVPass` tuple unwrap) | `$0.27` |
| `export-sm120-f3-frontier-v5` | RTX 5090 (Czechia) | `rc=1` (AOTI missing `at::_ops::topk`) | `$0.46` |
| `export-sm120-f3-frontier-v6` | RTX 5090 (Quebec) | **`exit 0` (uploaded to B2)** | **`$0.59`** |
| `exp-5090-f3-frontier-val` | RTX 5090 (France) | **`exit 0` (`18/18` needles)** | **`$0.25`** |
| `exp-5080-f3-frontier-val` | RTX 5080 (Ontario) | **`exit 0` (`18/18` needles, `0` IMA)** | **`$0.87`** |
| **Phase 2B Total** | **`0` running instances** | **Est. remaining credit: `~$29.75`** | **`$2.69`** |
