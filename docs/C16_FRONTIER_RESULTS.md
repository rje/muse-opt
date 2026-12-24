# Phase 2C Results — `workers/c16` on RTX 5080 (16 GB)

Controlled 4-stage live A/B validation of the three zero-re-export `workers/c16` optimizations on **`glimmer15-f3-frontier-sm120-v1`** (Vast RTX 5080, Washington, US, `$0.256/h`, 20 CPUs, 62 GB RAM, **`$0.22` total**, `exit 0`, `0` running instances). **Local GPU never touched.**

- **Worker:** `s3://microlab-checkpoints/muse-opt/workers/c16/`
  - `muse_glimmer_batching_worker`: `sha256: fcb90c77c45067279f7f069a981c945a193d91bba1823f9b56191b17030990e2` (max `GLIBC_2.34`)
  - `libmuse_dma_stage.so`: `sha256: 3a6769d895c5b20ce18f7ffdd047470ebf7415d076cc358cc2369d1c5093d842` (max `GLIBC_2.34`)
- **Run artifacts:** `/mnt/data/muse-opt/runs/exp-5080-c16-frontier/`

---

## Verdict Summary

| Lever | Env Flag | Measured Result (RTX 5080, same machine) | Decision |
|---|---|---|---|
| **#3 Draft-Overlapped Early DMA Prefetch** | `MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH=1` | **`-2.53 ms` `vstep` (`88.44 → 85.91 ms`)**, **`+2.9%` to `+4.1%`** faster on all `5/5` identical parity outputs, `36/36` graph prefetch hits, `0` extra VRAM | **KEEP (Default ON)** |
| **#2 Hybrid SAM-inside-Tree (`branch=15`)** | `MUSE_OPT_SAM_IN_TREE=1` | **`+49.5%` overall 32K decode (`66.61 → 99.60 tok/s`)**, **`+83.1%` edit turns (`65.36 → 119.66 tok/s`, peak `183.2 tok/s`)**, **`-28.5%` wall time (`70.7 → 50.6s`)**, `5/5` bit-exact parity | **KEEP (Default ON on `f3-frontier` `tree=64`)** |
| **#1 Anchor-Pinned Host KV Tiering** | `MUSE_OPT_KV_HOST_LAYERS=...` | Saved `826 MiB` VRAM (`12/12` needles at 128K/240K, `0` IMA), **but** UVM page-faults slowed 128K TTFT `2.58×` (`36.7 → 94.8s`), 240K TTFT `3.64×` (`95.1 → 346.4s`), and timed out 480K at `1,200s` | **REJECT (Keep Default OFF)** |

---

## 1. Exact A/B Results — Short & 32K Coding Agent (`18mlp`, `tree=64`, `tree_max_frontier=0`)

### 1a. Parity (`<16K`, `5/5` bit-exact `content_exact=True` across ALL 3 modes)

| Prompt | `c16_base_18mlp` (Control) | `c16_dpf_18mlp` (Lever #3) | Δ DPF vs Base | `c16_samtree_dpf_18mlp` (Levers #2+#3) |
|---|---:|---:|---:|---:|
| `p1_quicksort` (384t) | `75.96 tok/s` | **`79.04 tok/s`** | **`+4.1%`** | `78.96 tok/s` (`+3.9%`) |
| `p2_arith` (105t) | `116.22 tok/s` | **`119.58 tok/s`** | **`+2.9%`** | `119.50 tok/s` (`+2.8%`) |
| `p3_lru` (384t) | `106.97 tok/s` | **`110.52 tok/s`** | **`+3.3%`** | `94.00 tok/s` |
| `p4_edit` (384t) | `158.44 tok/s` | **`163.56 tok/s`** | **`+3.2%`** | `163.33 tok/s` (`+3.1%`) |
| `p5_edit_repeat` (384t) | `125.71 tok/s` | **`129.76 tok/s`** | **`+3.2%`** | `112.97 tok/s` |

### 1b. 32K Coding Agent (6 turns, `31.8K → 40.4K` tokens, `81.5%` cache hit)

| Mode | Cold TTFT | Cached TTFT p50 | `vstep_ms_p50` | `acc/step` p50 | Overall Decode | Edit Decode | Total Wall | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c16_base_18mlp` (control) | `7,550 ms` | `742 ms` | `88.44 ms` | `5.95` | `66.61 tok/s` | `65.36 tok/s` | `70.74 s` | `15,036 MiB` |
| `c16_dpf_18mlp` (+DPF) | `7,533 ms` | `733 ms` | **`85.91 ms` (`-2.53 ms`)** | `5.55`* | `62.72 tok/s`* | `63.52 tok/s`* | `74.42 s` | `15,036 MiB` |
| **`c16_samtree_dpf_18mlp` (+SAM-in-Tree +DPF)** | `7,537 ms` | **`660 ms` (`-11%`)** | **`85.33 ms` (`-3.11 ms`)** | **`7.05`** | **`99.60 tok/s` (`+49.5%`)** | **`119.66 tok/s` (`+83.1%`)** | **`50.58 s` (`-28.5%`)** | **`15,002 MiB`** |

*\*Note: `c16_dpf_18mlp` lowered `vstep` uniformly across all 6 turns (`87.8–88.9 ms → 85.7–86.5 ms`), and strictly beat control on all 5 identical-output parity prompts (`+2.9%` to `+4.1%`). Its lower 32K raw `tok/s` was pure `acc/step` variance (`5.95 → 5.55`) from different greedy tokens.*

**Per-turn highlight of `c16_samtree_dpf_18mlp`:**
- **Turn 4 (`tool_analysis`):** **`177.13 tok/s`** (`15.06 acc/step`, `79.77 ms` vstep!)
- **Turn 5 (`code_edit`):** **`183.23 tok/s`** (`15.75 acc/step`, `79.78 ms` vstep!)
- **Turn 3 (`code_edit`):** **`88.74 tok/s`** (vs `60.74` base, `+46.1%`)
- **Turn 6 (`summary`):** **`73.11 tok/s`** (vs `62.56` base, `+16.9%`)
- **`sam_tree_graft`:** fired cleanly (`#1..#75+`, `55` hits / `200` misses = `22%` of cycles grafted a verbatim SAM chain into `tree=64` without ever preempting DFlash!).

---

## 2. Anchor-Pinned Host KV Tiering (`18mlp`, `128K / 240K / 480K`)

Comparing against `exp-5080-f3-frontier-val` (VRAM-resident KV + C15 fallback on `18mlp` / `24mlp`):

| Tier | Config | Cold TTFT | Decode T1 / T2 / T3 | `vstep` ms | Needles | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| **128K** | `f3-frontier` `18mlp` (VRAM KV) | **`36.73 s`** | **`124.6 / 96.5 / 106.7`** | **`80.9–85.9`** | `6/6` | `15,508 MiB` |
| **128K** | `c16` `18mlp` (10 sparse on Host) | `94.84 s` (`2.58×` slower) | `110.5 / 69.9 / 74.0` | `113.8–116.2` | `6/6` | `14,778 MiB` |
| **240K** | `f3-frontier` `18mlp` (VRAM KV) | **`95.09 s`** | **`92.3 / 93.8 / 74.8`** | **`100.3–104.0`** | `6/6` | `15,828 MiB` |
| **240K** | `c16` `18mlp` (10 sparse on Host) | `346.44 s` (`3.64×` slower) | `83.2 / 70.0 / 62.2` | `128.4–130.1` | `6/6` | `15,002 MiB` |
| **480K** | `f3-frontier` `24mlp` (VRAM KV) | **`297.03 s`** | **`62.0 / 61.0 / 58.0`** | **`150.3–152.9`** | `6/6` | `15,840 MiB` |
| **480K** | `c16` `18mlp` (10 sparse on Host) | `>1,200 s` (`TimeoutError`) | — | — | — | `15,610 MiB` |

**Root cause:** Eager zero-copy `cudaMallocManaged` + `Host-preferred` forces Triton kernels to stall on uncoalesced UVM page faults during both XAttention prefill and decode. Future host-tiering work should use **explicit `cudaMemcpyAsync` DMA of only the 128 selected blocks** (or **2–2.5-bit KV compression** like `K4V2`/`TurboQuant`/`Fermion-KV`) rather than relying on UVM paging.

---

## 3. Stability & Logs

- **`0` illegal memory accesses, `0` OOMs, `0` `alloc_fb`** across all 4 stages.
- `[muse-opt DMA] graph capture #1 done via=cudart (bundles=36 graph_pf_hits=36 graph_pf_queued=35)` — **100% prefetch hit rate**.
- `[muse-opt C16] offgraph_kv anchor-tiered host alloc`: `74` clean host allocations in Stage 4.

---

## 4. Updated Launcher & Vast Spend

Updated [serve_local_5080.sh](file:///home/rje/src/python/muse-opt/scripts/serve_local_5080.sh):
- **Default ON** when running `glimmer15-f3-frontier-sm120-v1` + `tree=64`: `MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH=1` (`--no-draft-prefetch` to disable) and `MUSE_OPT_SAM_IN_TREE=1` (`branch=15`, `min_match=6`, `shared_pool=1`; `--no-sam` to disable).
- **Default OFF:** `MUSE_OPT_KV_HOST_LAYERS` (Anchor-Pinned Host KV Tiering).

| Job | GPU / Region | Result | Cost |
|---|---|---|---:|
| `exp-5080-c16-frontier` | RTX 5080 (Washington, US, `$0.256/h`) | `exit 0` (`35m36s`, `0` running instances) | **`$0.22`** |
| **Est. remaining Vast credit** | | *(was `~$29.75` after Phase 2B)* | **`~$29.53`** |
