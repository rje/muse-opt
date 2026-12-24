# Dynamic Frontier Gating & True 512K In-VRAM Results — RTX 5080 (16 GB)

**Date:** 2026-12-24
**Job:** `exp-5080-tree-512k-vram` (commit `72e7f8d6`, Vast RTX 5080 `ep0` Japan `67625927` + auto-resumed `ep1` South Carolina `67633607`, `exit 0`, **`$0.56`** total, verified destroyed; `0` running instances). Local RTX 5080 kept completely free.
**Artifacts:** `glimmer15-f2-tree-sm120-v1` + rebuilt `workers/c13` (`sha256: 65479e0f1c38059e7aaddb5ecdd68d7ee7bcbb4ba6d56d802c3a96686c3eb19f`, max `GLIBC_2.34`), pulled to `/mnt/data/muse-opt/runs/exp-5080-tree-512k-vram/`.

## 1. Executive Summary

Both upgrades landed cleanly and smashed our previous long-context numbers on **16 GB VRAM**:

1. **Dynamic frontier-gated tree verify (`MUSE_OPT_TREE_MAX_FRONTIER=160000`) works seamlessly mid-session:**
   - Single-session crossing from **`159,672 → 164,109` tokens** (`cross_gate_160k.json`, `ok=true`): cache hit **`97.36%`**, `vstep` dropped from **`107.49 ms` (`M=64`) → `86.26 ms` (`M=16`)** with zero restart and zero errors.
   - **`gated_18mlp_256k`** (new `balanced-256k` default) delivers **`83.4–120.2 tok/s` at 128K** (`M=64`, `6/6` needles) AND **`65.4–109.9 tok/s` at 240K** (auto-gated `M=16`, `vstep=84.9–86.0 ms` vs `131–137 ms` ungated, `6/6` needles incl. reasoning) — strictly beating `d52` at both tiers (`0` `alloc_fb`, `9` graceful `kv_fb`, `0` OOM).
2. **`10.5×` faster 480K decode (`6.73 → 70.73 tok/s`) with `24mlp` (new `deep-512k` default):**
   - Previous `18mlp` at 480K: **`6.1–6.7 tok/s`** (`vstep=1,209–1,303 ms`, `404` `kv_fb`).
   - New **`24mlp` (`vram512k_24mlp_gated`)** at 480K (`480,221 → 481,771` tok): **`47.8–70.7 tok/s`** (**`7.5×`–`10.5×` faster!**), `vstep=130.6–132.4 ms`, `550.5s` cold / **`1.96s` cached TTFT**, **`6/6` needles**, `alloc_fb=0`, `kv_fb=78` (first spill pushed to `362.6K` rows / `1.60 GB`), `oom=0`.
3. **True `512K` (`495,193 → 496,773` tok) verified at `44.5–61.6 tok/s` (`26mlp`):**
   - **`vram512k_26mlp_gated`** cleared `496,773` tokens with **`6/6` needles**, **`44.5–61.6 tok/s`** (`vstep=138.4–139.4 ms`), `618.6s` cold / **`2.25s` cached TTFT**, `alloc_fb=0`, only **`26` `kv_fb`** (first spill at `424.0K` rows / `1.83 GB`), `oom=0`.

---

## 2. Before vs After — Key Wins on 16 GB RTX 5080

| Tier | Before (`exp-5080-tree-longctx`) | After (`exp-5080-tree-512k-vram`) | Change |
|---|---:|---:|---:|
| **128K** (`balanced-256k`) | `81.9–117.0 tok/s` (`d52` `tree=64`) | **`83.4–120.2 tok/s`** (`18mlp` gated) | **`+2–3%`**, `peak=15.0 GB` |
| **240K** (`balanced-256k`) | `52.6–83.1 tok/s` (`d52` `tree=64`, `132–136 ms`) | **`65.4–109.9 tok/s`** (`18mlp` gated, `85–86 ms`) | **`+24–32%`**, `6/6` incl. reasoning |
| **480K** (`deep-512k`, T1 cold) | `6.73 tok/s` (`1,209 ms`, `18mlp` `tree=0`) | **`70.73 tok/s`** (`130.6 ms`, `24mlp` gated) | **`10.5×` faster!** |
| **480K** (`deep-512k`, T2 cached) | `6.37 tok/s` (`1,253 ms`, `3.42s` TTFT) | **`47.84 tok/s`** (`131.9 ms`, **`1.96s`** TTFT) | **`7.5×` faster!** |
| **480K** (`deep-512k`, T3 cached) | `6.06 tok/s` (`1,303 ms`, `3.65s` TTFT) | **`55.59 tok/s`** (`132.4 ms`, **`2.08s`** TTFT) | **`9.2×` faster!** |
| **512K** (`495.2K → 496.8K`) | *(not yet tested)* | **`44.5–61.6 tok/s`** (`26mlp` gated, `6/6` needles) | **New record!** |

---

## 3. Full Measured Tables (`/mnt/data/muse-opt/runs/exp-5080-tree-512k-vram/summary.json`)

### 3.1 Memory & Fallback Summary

| Config | Idle VRAM (MiB) | First KV Spill (rows / MB) | Peak KV Cap (rows / MB) | `alloc_fb` | `kv_fb` | `resv_fb` | `oom` |
|---|---:|---|---:|---:|---:|---:|---:|
| **`gated_18mlp_256k`** | `12,976` | `221,220` / `1,073.6` | `245,800` / `1,165.6` | **`0`** | `9` | `0` | `0` |
| **`vram512k_24mlp_gated`** | `11,684` | `362,555` / `1,602.7` | `485,455` / `2,062.9` | **`0`** | `78` | `0` | `0` |
| **`vram512k_26mlp_gated`** | `11,252` | `424,005` / `1,832.8` | `497,745` / `2,108.9` | **`0`** | `26` | `0` | `0` |

*Exact C13 log lines verified in all three configs:*
- `[muse-opt C13] tree_verify max_frontier=160000 (0=unlimited)`
- `[muse-opt C13] tree_verify frontier gate triggered (frontier=240164 > max=160000); switching to linear forward_16`

### 3.2 Mid-Session `160K` Frontier-Crossing Smoke Test (`cross_gate_160k.json`)

| Turn | `ptok` | Cached (%) | TTFT (s) | Decode (tok/s) | `vstep` (ms) | `acc` | Active Mode |
|---|---:|---:|---:|---:|---:|---:|---|
| T1 | 159,672 | 0.0% | 71.99 | **90.70** | `107.49` | `10.00` | `forward_tree_64` (`M=64`) |
| T2 | 164,109 | **97.36%** | **3.93** | 66.39 | **`86.26`** | `5.71` | `forward_16` (`M=16`, auto-switched!) |

### 3.3 `gated_18mlp_256k` (`balanced-256k` Default)

| Tier | Turn | `ptok` | Cached (%) | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | `vstep` (ms) | `acc` | Needles (`content` / `incl_r`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 128K | T1 cold | 128,153 | 0.0% | 48.20 | 2,658.9 | **120.20** | 97.25 | 11.56 | **`3/3` / `3/3`** |
| 128K | T2 cached | 128,822 | 99.56% | **0.60** | 936.6 | **83.44** | 100.16 | 8.44 | **`2/2` / `2/2`** |
| 128K | T3 cached | 129,686 | 99.50% | 0.63 | 1,034.8 | **84.88** | 99.30 | 8.50 | **`1/1` / `1/1`** |
| 240K | T1 cold | 240,164 | 0.0% | 151.93 | 1,580.7 | **109.90** | **84.94** | 9.40 | **`3/3` / `3/3`** |
| 240K | T2 cached | 240,776 | 99.77% | **1.06** | 531.5 | **65.42** | **85.96** | 5.67 | `1/2` / **`2/2`** |
| 240K | T3 cached | 241,684 | 99.73% | 1.12 | 580.9 | **71.28** | **85.94** | 6.15 | **`1/1` / `1/1`** |

*(Peak VRAM: `15,026 MiB` at 128K, `15,770 MiB` at 240K.)*

### 3.4 `vram512k_24mlp_gated` (`deep-512k` Default)

| Tier | Turn | `ptok` | Cached (%) | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | `vstep` (ms) | `acc` | Needles (`content` / `incl_r`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 128K | T1 cold | 128,153 | 0.0% | 50.28 | 2,548.6 | 93.74 | 120.85 | 11.56 | **`3/3` / `3/3`** |
| 128K | T2 cached | 128,822 | 99.56% | 0.66 | 848.4 | 67.85 | 123.70 | 8.44 | **`2/2` / `2/2`** |
| 128K | T3 cached | 129,686 | 99.50% | 0.68 | 959.5 | 69.16 | 122.36 | 8.50 | **`1/1` / `1/1`** |
| 240K | T1 cold | 240,164 | 0.0% | 155.16 | 1,547.9 | 51.12 | 115.77 | 5.88 | **`3/3` / `3/3`** |
| 240K | T2 cached | 240,776 | 99.77% | 1.11 | 506.8 | 50.56 | 116.38 | 6.05 | **`2/2` / `2/2`** |
| 240K | T3 cached | 241,659 | 99.73% | 1.17 | 554.3 | 45.63 | 116.29 | 5.55 | **`1/1` / `1/1`** |
| **480K** | **T1 cold** | **480,221** | **0.0%** | **550.50** | **872.3** | **70.73** | **130.55** | **9.36** | **`3/3` / `3/3`** |
| **480K** | **T2 cached** | **480,889** | **99.88%** | **1.96** | **286.8** | **47.84** | **131.92** | **6.36** | **`2/2` / `2/2`** |
| **480K** | **T3 cached** | **481,771** | **99.86%** | **2.08** | **313.5** | **55.59** | **132.36** | **7.38** | **`1/1` / `1/1`** |

*(Peak VRAM: `13,988 MiB` at 128K, `14,596 MiB` at 240K [`0` `kv_fb`], `15,840 MiB` at 480K.)*

### 3.5 `vram512k_26mlp_gated` (Minimal-Spill 512K Reference)

| Tier | Turn | `ptok` | Cached (%) | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | `vstep` (ms) | `acc` | Needles (`content` / `incl_r`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 240K | T1 cold | 240,164 | 0.0% | 162.70 | 1,476.1 | 69.29 | 114.10 | 8.25 | **`3/3` / `3/3`** |
| 240K | T2 cached | 240,828 | 99.77% | 1.25 | 450.2 | 41.49 | 119.94 | 5.00 | **`2/2` / `2/2`** |
| 240K | T3 cached | 241,661 | 99.73% | 1.29 | 503.8 | 47.49 | 119.40 | 5.74 | **`1/1` / `1/1`** |
| 480K | T1 cold | 480,221 | 0.0% | 592.14 | 811.0 | 61.71 | 133.27 | 9.06 | **`3/3` / `3/3`** |
| 480K | T2 cached | 480,931 | 99.88% | 2.16 | 260.9 | 39.65 | 138.11 | 5.43 | `1/2` / **`2/2`** |
| 480K | T3 cached | 481,839 | 99.86% | 2.34 | 278.4 | 58.90 | 135.13 | 8.25 | **`1/1` / `1/1`** |
| **512K** | **T1 cold** | **495,193** | **0.0%** | **618.59** | **800.5** | **61.58** | **138.35** | **9.38** | **`3/3` / `3/3`** |
| **512K** | **T2 cached** | **495,880** | **99.89%** | **2.25** | **250.2** | **44.49** | **139.44** | **6.32** | **`2/2` / `2/2`** |
| **512K** | **T3 cached** | **496,773** | **99.87%** | **2.40** | **270.9** | **57.30** | **138.59** | **8.13** | **`1/1` / `1/1`** |

*(Peak VRAM: `13,940 MiB` at 240K [`0` `kv_fb`], `15,840 MiB` at 480K/512K.)*

---

## 4. Updated `scripts/serve_local_5080.sh` Defaults

Updated [serve_local_5080.sh](file:///home/rje/src/python/muse-opt/scripts/serve_local_5080.sh) (`bash -n` verified; local GPU kept free):

- New flag: `--tree-max-frontier <int>` (passes `MUSE_OPT_TREE_MAX_FRONTIER`; C13 defaults to `160000` for `M=64` and `80000` for `M=128`; `0` = unlimited).
- `--tree-verify auto` now enables `64` on `balanced-256k`, `fast-128k`, **and** `deep-512k` (automatically dropping to `M=16` past 160K).
- `balanced-256k` (`f2-sm120`): switched to **18 full MLPs** (`DMA_SLOT_MB=144`, `VRAM_RESERVE_MB=2400`) — `83.4–120.2 tok/s` at 128K, `65.4–109.9 tok/s` at 240K.
- `deep-512k`: switched to **24 even-spaced full MLPs** (`layers.2,4,...,48.mlp.`) — `47.8–70.7 tok/s` at 480K (`10.5×` faster than `18mlp`), `6/6` needles.

---

## 5. Vast Spend Ledger

| Episode | GPU | Location | Duration | Status | Cost |
|---|---|---|---|---|---:|
| `ep0` (`67625927`) | RTX 5080 (16 GB) | Japan, JP | `52m48s` | completed configs 1–2, stall-replaced | `~$0.35` |
| `ep1` (`67633607`) | RTX 5080 (16 GB) | South Carolina, US | `27m28s` | completed config 3, `exit 0`, destroyed | `~$0.21` |
| **Total** | | | **`1h20m16s`** | **`0` running instances** | **`$0.56`** |
| **Remaining Vast credit** | | | | | **`$33.99`** |
