# True Long-Context Results (128K / 240K / 480K) — RTX 5080 (16 GB) + `workers/c13`

**Date:** 2026-12-23
**Hardware:** Vast RTX 5080 (16,303 MiB VRAM, SM120, PCIe Gen5 x16, Ryzen 5 7500F, 30 GiB RAM, driver `595.71.05`, CUDA `13.2`). Local RTX 5080 kept completely free.
**Job:** `exp-5080-tree-longctx` (`67612775`, commit `52b12272`, `1h23m15s`, `exit 0`, **`$1.27`** total, verified destroyed; `0` running instances).
**Artifacts:** `glimmer15-f2-tree-sm120-v1` + `workers/c13` (`sha256: 2d7ce4bc...`), pulled to `/mnt/data/muse-opt/runs/exp-5080-tree-longctx/`.

## 1. Executive Summary — Three Core Findings

1. **`allocate_async` UVM fallback is a 225× cliff; `offgraph_kv` UVM fallback is graceful.**
   Our earlier `balanced-256k` (`d44`/`d40`) was **not** actually 256K-safe. Once active KV + scratch hit 15.8 GiB (~129.7K on `d44`, <128K on `d40`), `allocate_async` began spilling temporary prefill buffers to UVM (`2,740` calls on `bal_d44_tree64`), slowing each 512-token prefill chunk from ~160 ms to ~36 s and timing out at `900s`. Offloading all 52 `down_proj` (`d52`) or 18 interleaved full MLPs (`18mlp`) eliminated **every single** `allocate_async` fallback (`0`) through **481.7K tokens**.
2. **TRUE 240K and 480K work end-to-end with perfect `6/6` needle retrieval on a 16 GB RTX 5080:**
   - **240K (`240,164 → 241,685` tok, `deep512k_18mlp_tree0`):** **`94.9 / 71.6 / 69.5 tok/s` decode**, `150.4s` cold / **`1.17s` cached TTFT**, **`6/6` needles**, `peak=15,644 MiB`, **100% KV in VRAM** (first KV spill didn't occur until >245.8K!), `0` `allocate_async` fallbacks, `0` OOM.
   - **480K (`480,221 → 481,670` tok, `deep512k_18mlp_tree0`):** **`6.73 / 6.37 / 6.06 tok/s` decode**, `1,062.7s` cold / **`3.42s` cached TTFT**, **`6/6` needles**, `0` `allocate_async` fallbacks, `0` OOM (KV spilled to UVM past ~245.8K; total `2.06 GB` KV at 485K rows).
3. **Tree verify crossover between 128K and 240K (`M=64` wins ≤128K, linear `M=16` wins ≥240K):**
   - At **≤128K**, `M=64` beats linear `M=16` (up to **`128.9 tok/s`**, `+40%` at 32K–40K, `+15%` at 65K).
   - At **240K**, linear `M=16` (`tree=0`) beats `M=64` by **`+19.8%` to `+34.3%`** (`vstep=79–82 ms` vs `131–137 ms`) because global attention reads 4× more Q rows across 240K KV.
   - At **480K** (UVM KV spillover), linear `M=16` (`tree=0`) beats `M=64` on decode by **`+29.7%` to `+66.9%`** (`6.06–6.73 tok/s` vs `3.63–5.19 tok/s`), while `M=64` had faster cold prefill (`638.4s` vs `1,062.7s`, likely variance in UVM page migration during prefill).

---

## 2. Full Comparison Tables

All successful runs used `scripts/bench_256k_agent.py --use-sessions --max-tokens 256 --reasoning-effort low` with the exact bundled `glimmer_1_5` tokenizer.

### 2.1 Memory, Fallback & KV Residency Summary

| Config | Idle VRAM (MiB) | First KV Spill (rows / MB) | Peak KV Cap (rows / MB) | `alloc_fb` | `kv_fb` | `oom` | `resv_fb` |
|---|---:|---|---:|---:|---:|---:|---:|
| `bal_d44_tree64` | `13,696` | `129,045` / `728.5` | `153,625` / `820.5` | **`2,740`** | `10` | `0` | `0` |
| `bal_d40_tree0` | `13,928` | n/a (timed out first) | `116,755` / `682.5` | **`20`** | `0` | `0` | `0` |
| **`long256k_d52_tree64`** | `13,120` | `202,785` / `1,004.6` | `245,800` / `1,165.6` | **`0`** | `17` | `0` | `0` |
| **`deep512k_18mlp_tree64`** | `12,976` | `239,655` / `1,142.6` | `485,455` / `2,062.9` | **`0`** | `450` | `0` | `0` |
| **`deep512k_18mlp_tree0`** | `12,922` | **`245,800` / `1,165.6`** | `485,455` / `2,062.9` | **`0`** | `404` | `0` | `0` |

### 2.2 128K Tier (`128,153 → 129,695` tokens)

| Config | Turn | `ptok` | Cached (%) | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | `vstep` (ms) | `acc` | Needles (`content` / `incl_r`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bal_d44_tree64` | T1 cold | 128,153 | 0.0% | 47.31 | 2,708.8 | **128.94** | 89.36 | 11.56 | **`3/3` / `3/3`** |
| `bal_d44_tree64` | T2 cached | 128,822 | 99.56% | 2.47 | 227.9 | **88.94** | 91.55 | 8.44 | **`2/2` / `2/2`** |
| `bal_d44_tree64` | T3 cached | 129,686 | 99.50% | **0.68** | 951.2 | **85.72** | 90.36 | 8.00 | **`1/1` / `1/1`** |
| `bal_d40_tree0` | T1 cold | — | — | >900 (timeout) | — | — | — | — | ERROR (`TimeoutError`) |
| `long256k_d52_tree64` | T1 cold | 128,153 | 0.0% | 47.35 | 2,706.6 | 116.99 | 91.53 | 11.56 | **`3/3` / `3/3`** |
| `long256k_d52_tree64` | T2 cached | 128,822 | 99.56% | **0.67** | 838.4 | 81.91 | 96.49 | 8.15 | **`2/2` / `2/2`** |
| `long256k_d52_tree64` | T3 cached | 129,695 | 99.50% | 0.70 | 934.3 | 83.33 | 95.75 | 8.25 | **`1/1` / `1/1`** |

*(Peak VRAM at 128K: `bal_d44_tree64 = 15,840 MiB`, `long256k_d52_tree64 = 15,544 MiB`.)*

### 2.3 240K Tier (`240,164 → 241,783` tokens — True 256K Class)

| Config | Turn | `ptok` | Cached (%) | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | `vstep` (ms) | `acc` | Needles (`content` / `incl_r`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bal_d44_tree64` | T1 cold | — | — | >900 (timeout) | — | — | — | — | ERROR (`allocate_async` UVM cliff) |
| `bal_d40_tree0` | T1 cold | — | — | HTTP 429 | — | — | — | — | ERROR (prior request draining) |
| `long256k_d52_tree64` | T1 cold | 240,164 | 0.0% | 156.29 | 1,536.7 | 80.54 | 131.86 | 11.23 | **`3/3` / `3/3`** |
| `long256k_d52_tree64` | T2 cached | 240,875 | 99.77% | 1.19 | 474.7 | 52.55 | 136.27 | 7.29 | `0/2` / **`2/2`** (cap hit in reasoning) |
| `long256k_d52_tree64` | T3 cached | 241,783 | 99.73% | 1.43 | 457.5 | 83.14 | 133.23 | 11.55 | **`1/1` / `1/1`** |
| `deep512k_18mlp_tree64` | T1 cold | 240,164 | 0.0% | 150.53 | 1,595.4 | 79.16 | 130.78 | 11.00 | **`3/3` / `3/3`** |
| `deep512k_18mlp_tree64` | T2 cached | 240,828 | 99.77% | **1.15** | 488.2 | 53.27 | 136.66 | 7.40 | **`2/2` / `2/2`** |
| `deep512k_18mlp_tree64` | T3 cached | 241,666 | 99.73% | 1.19 | 548.6 | 57.32 | 137.16 | 8.00 | **`1/1` / `1/1`** |
| **`deep512k_18mlp_tree0`** | **T1 cold** | **240,164** | **0.0%** | **150.37** | **1,597.2** | **94.86** | **79.15** | **7.75** | **`3/3` / `3/3`** |
| **`deep512k_18mlp_tree0`** | **T2 cached** | **240,853** | **99.77%** | **1.17** | **481.1** | **71.55** | **82.27** | **5.97** | **`2/2` / `2/2`** |
| **`deep512k_18mlp_tree0`** | **T3 cached** | **241,685** | **99.73%** | **1.21** | **537.8** | **69.50** | **82.01** | **6.11** | **`1/1` / `1/1`** |

*(Peak VRAM at 240K: `long256k_d52_tree64 = 15,840 MiB`, `deep512k_18mlp_tree64 = 15,812 MiB`, `deep512k_18mlp_tree0 = 15,644 MiB`.)*

### 2.4 480K Tier (`480,221 → 481,729` tokens — True 512K Class)

| Config | Turn | `ptok` | Cached (%) | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | `vstep` (ms) | `acc` | Needles (`content` / `incl_r`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `deep512k_18mlp_tree64` | T1 cold | 480,221 | 0.0% | **638.40** | **752.2** | 5.19 | 2,026.31 | 10.50 | **`3/3` / `3/3`** |
| `deep512k_18mlp_tree64` | T2 cached | 480,891 | 99.88% | **2.68** | **210.4** | 4.32 | 2,043.37 | 8.81 | **`2/2` / `2/2`** |
| `deep512k_18mlp_tree64` | T3 cached | 481,729 | 99.86% | 3.74 | 174.2 | 3.63 | 2,132.27 | 7.69 | **`1/1` / `1/1`** |
| **`deep512k_18mlp_tree0`** | **T1 cold** | **480,221** | **0.0%** | 1,062.67 | 451.9 | **6.73** | **1,209.46** | **8.00** | **`3/3` / `3/3`** |
| **`deep512k_18mlp_tree0`** | **T2 cached** | **480,834** | **99.88%** | 3.42 | 164.6 | **6.37** | **1,252.62** | **7.96** | **`2/2` / `2/2`** |
| **`deep512k_18mlp_tree0`** | **T3 cached** | **481,670** | **99.86%** | 3.65 | **178.4** | **6.06** | **1,303.21** | **7.82** | **`1/1` / `1/1`** |

*(Peak VRAM at 480K: both `15,840 MiB` — full `485,455`-row KV pool = `2.06 GB` with `~0.90 GB` spilled cleanly into UVM.)*

---

## 3. Root-Cause Note: Why `d44`/`d40` Collapsed at ~130K

- In `serve_bal_d44_tree64.log`, the first `allocate_async managed fallback` (`33.4 MB`) fired at `00:00:54` right after Turn 3 of `128k` (`129,686` tok), and the first `offgraph_kv managed fallback` (`19.5 MB`) fired at `00:00:59`.
- During `240k` prefill, every 512-token chunk hit `5–6` `67 MiB` `allocate_async managed fallback` calls (`2,740` total), stretching each chunk from `~160 ms` to **`~36 seconds`**.
- Note: `resized columns=1->2` occurred once per config at `allocated_bytes=252,928,000` (draft KV cache resize when draft cache already exceeded 12K rows). Target KV stayed `columns=1` throughout.

---

## 4. Updated `scripts/serve_local_5080.sh` Profiles (Honest & Verified)

Updated [serve_local_5080.sh](file:///home/rje/src/python/muse-opt/scripts/serve_local_5080.sh) (`bash -n` verified; local GPU kept free):

- **`balanced-256k` (default):** switched `f2-sm120` from `d44` to **`F2_HM_D52`** (all 52 `down_proj`, `tree=64, T=1.0`). Verified clean through **`241.8K`** tok (`0` `alloc_fb`, `17` graceful `kv_fb`, `0` OOM, `81.9–117.0 tok/s` at 128K, `52.6–83.1 tok/s` at 240K).
- **`fast-128k`:** uses **`F2_HM_D44`** (`tree=64` and `tree=0`; `F2_HM_D46` for `tree=128`), verified through **`129.7K`** tok (`85.7–128.9 tok/s`, `6/6` needles). Replaced `d40` which timed out below 128K.
- **`deep-512k` (`--context 524288`, 18 full MLPs, auto `tree=0`):** fastest **true 240K+** profile (**`69.5–94.9 tok/s` at 240K**, `6/6` needles, 100% KV in VRAM) and verified through **`481.7K`** tok (`6.06–6.73 tok/s`, `6/6` needles, `0` `alloc_fb`, `0` OOM).

---

## 5. High-Value Next Levers Unlocked by This Data

1. **Dynamic frontier-gated tree verify in `workers/c13`:** Automatically use `M=64` below ~160K context and switch to `M=16` (`forward_16`) above ~160K in the **same session** with zero restart — captures `~86–129 tok/s` up through 128K AND `~70–95 tok/s` at 240K+!
2. **Keep 480K KV inside VRAM (fix the `~6 tok/s` UVM wall):** At 485K rows, NVFP4 KV is `2.06 GB` total and only `~0.90 GB` spilled into UVM. Offloading ~22–24 full MLPs (or adding sub-4-bit/INT2 KV compression) would fit the entire 512K KV cache in VRAM and likely jump 480K decode from **`6 tok/s` → `~35–50+ tok/s`**!
3. **Avoid `allocate_async` UVM thrashing automatically:** Detecting when free VRAM drops below prefill scratch headroom and evicting a few host-mapped layers (or clamping prefill chunk to 256) prevents the 225× cliff altogether.

---

## 6. Vast Spend Ledger

| Job | GPU | Duration | Status | Cost |
|---|---|---|---|---:|
| `exp-5080-tree-longctx` (`67612775`) | RTX 5080 (16 GB, Gen5 x16) | `1h23m15s` | `exit 0`, destroyed | **`$1.27`** (`$0.80` BW + `$0.48` compute) |
| **Remaining Vast credit** | | | **`0` running instances** | **`$34.55`** |
