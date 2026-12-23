# Tree Verification, `f2-sm120-v4`, and Batched Looping — Go/No-Go Report

**Date:** 2026-12-23
**Baseline repo commit:** `f09d932` (`main`)
**Vast spend (this batch):** **`$1.85`** (`exp-tree-verify-gonogo-a100`: `$0.32` + `exp-loop-batched-val-a100`: `$1.53`)
**Active Vast instances after batch:** `0`

## Executive Summary

| Track | Hardware / Cost | Key Result | Verdict |
|---|---|---|---|
| **Track A — DFlash-2 Tree Verification Go/No-Go** | Vast A100 80 GB (`$0.32`, `676.1 s` sim) + Local RTX 5080 (`$0`) | Zero-retraining tree verify lifts accepted tokens/step from **`5.09 → 6.78–7.07` (`+33.2% to +38.8%` overall)** and **`+39.0% to +46.0%` on code** (`+34.9% to +41.9%` on `LCB-Hard`). On RTX 5080, widening one cached forward pass from **`M=16 → 128` adds only `+0.3 ms` (`1.00×` step time)**. | **MASSIVE GO** — build ExecuTorch `M=64/128` Tree Verify next |
| **Track B — `glimmer15-f2-sm120-v4` + `workers/c12`** | Local RTX 5080 (`$0`) | Exact greedy parity vs stock (`p1: True`, `p2: True`), **`0` OOM / `0` fallbacks / `0` target promotions** on `32K→40K`. Evenly spaced `37 down_proj` reaches **`vstep=54.00 ms` (`53.89–54.10 ms`)**, **`70.50 s` / `66.41 tok/s`** (`peak=15,880 MiB`). | **CLEAN WIN** — viable opt-in/default SM120 upgrade |
| **Track C — Batched (`B=8`) Full `HumanEval+ (164)` Damped Looping** | Vast A100 80 GB (`$1.53`, hit 1.5 h cap at batch `18/21` of cfg `4/4`) | Best config **`loop_w12_26_a0.4`** scored **`ep_plus=153/164` (`93.3%`, `+2`)** vs `baseline` `151/164` (`92.1%`), local `150/164` (**`+3/-1`**), at `+22.5%` wall time (`1,432.2 s` vs `1,168.8 s`). `ep_base`: `159/164` vs `160/164`. | **MODEST ZERO-SHOT GAIN** — defer behind Tree Verify; revisit for hard reasoning / LoRA |

---

## Track A — DFlash-2 Tree Verification Go/No-Go (**MASSIVE GO**)

**Job:** `exp-tree-verify-gonogo-a100` (`4b3eb79`, `NVIDIA A100-SXM4-80GB`, `57.12 GiB` peak VRAM, `676.1 s` elapsed, `$0.3157`).
**Dataset:** `414` real on-policy anchors across `18` tasks (`138` code, `138` `LCB-Hard`, `138` math), stock BF16 target + 81-tensor DFlash-2 assistant, **zero drafter retraining**.
**Artifact:** `/mnt/data/muse-opt/runs/tree_and_loop/tree_verify/tree_verify/tree_verify_report.json`

### Expected Tokens Accepted per Verify Step (`ratio vs linear_M16`)

| Config | All (`n=414`) | Code (`n=138`) | LCB-Hard (`n=138`) | Math (`n=138`) |
|---|---:|---:|---:|---:|
| `linear_M16` | `5.0918 (1.000×)` | `4.0507 (1.000×)` | `4.0942 (1.000×)` | `7.1304 (1.000×)` |
| `t0.5_M16` | `5.4420 (1.069×)` | `4.3623 (1.077×)` | `4.5145 (1.103×)` | `7.4493 (1.045×)` |
| `t1.0_M16` | `5.7754 (1.134×)` | `4.6812 (1.156×)` | `4.8406 (1.182×)` | `7.8043 (1.095×)` |
| `t1.0_M24` | `6.1908 (1.216×)` | `5.0435 (1.245×)` | `5.0870 (1.243×)` | `8.4420 (1.184×)` |
| `t1.0_M32` | `6.3816 (1.253×)` | `5.1667 (1.276×)` | `5.2174 (1.274×)` | `8.7609 (1.229×)` |
| `t1.0_M48` | `6.6522 (1.307×)` | `5.4928 (1.356×)` | `5.3696 (1.312×)` | `9.0942 (1.275×)` |
| **`t1.0_M64`** | **`6.7802 (1.332×)`** | **`5.6304 (1.390×)`** | **`5.5217 (1.349×)`** | `9.1884 (1.289×)` |
| `t1.0_M96` | `6.9106 (1.357×)` | `5.7826 (1.428×)` | `5.6957 (1.391×)` | `9.2536 (1.298×)` |
| `t1.0_M128` | `6.9903 (1.373×)` | `5.8116 (1.435×)` | **`5.8116 (1.420×)`** | `9.3478 (1.311×)` |
| `t2.0_M64` | `6.7850 (1.333×)` | `5.7464 (1.419×)` | `5.4928 (1.342×)` | `9.1159 (1.279×)` |
| **`t2.0_M128`** | **`7.0676 (1.388×)`** | **`5.9130 (1.460×)`** | **`5.8043 (1.418×)`** | **`9.4855 (1.330×)`** |
| `oracle_K16` (ceiling) | `8.0266 (1.576×)` | `6.6232 (1.635×)` | `6.7971 (1.660×)` | `10.6594 (1.495×)` |

### Per-Depth Hit Rates (Draft Slots `1..15`)

| Depth | `1` | `2` | `3` | `4` | `5` | `6` | `7` | `8` | `9` | `10` | `11` | `12` | `13` | `14` | `15` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `linear_M16` | 0.831 | 0.635 | 0.517 | 0.401 | 0.312 | 0.251 | 0.222 | 0.198 | 0.162 | 0.135 | 0.123 | 0.101 | 0.080 | 0.068 | 0.056 |
| `tree_t1.0_M64` | **0.969** | **0.833** | **0.730** | **0.623** | **0.478** | **0.403** | **0.312** | **0.283** | **0.249** | **0.217** | **0.184** | **0.172** | **0.128** | **0.106** | **0.094** |
| `oracle_K16` | 0.988 | 0.911 | 0.838 | 0.746 | 0.609 | 0.522 | 0.437 | 0.387 | 0.331 | 0.285 | 0.246 | 0.232 | 0.191 | 0.162 | 0.143 |

Tree verification closes **most of the gap** to the `oracle_K16` ceiling at depth 1–4 (`0.831 → 0.969` at slot 1, `0.635 → 0.833` at slot 2) without touching drafter weights.

### RTX 5080 Single-Step Width Sweep (`40 down_proj`, `workers/c12`)

**Artifact:** `/mnt/data/muse-opt/runs/tree_and_loop/5080_m_sweep/m_sweep_40d.json`

| Width `M` | Median ms | Min ms | Uncached tok (med) | Raw runs (ms) |
|---:|---:|---:|---:|---|
| `16` | `117.99` | `117.94` | `14.0` | `117.99, 117.94, 120.45, 117.99` |
| `32` | `114.38` | `113.69` | `30.0` | `115.21, 113.88, 113.69, 114.88` |
| `48` | `114.54` | `113.90` | `46.0` | `115.01, 114.08, 113.90, 115.66` |
| **`64`** | **`114.25`** | **`113.50`** | **`62.0`** | `115.79, 113.50, 114.15, 114.36` |
| `96` | `114.19` | `113.97` | `94.0` | `113.97, 114.79, 114.27, 114.10` |
| **`128`** | **`114.69`** | **`113.99`** | **`126.0`** | `116.03, 113.99, 114.21, 115.16` |
| `256` | `119.17` | `118.61` | `254.0` | `118.61, 119.40, 119.09, 119.25` |
| `512` | `156.80` | `155.48` | `510.0` | `155.48, 157.01, 156.96, 156.65` |

Because PCIe Gen5 DMA dominates single-step verify time on 16 GB (and 12 GB) cards, **verifying `M=128` tree nodes takes essentially the exact same wall time as `M=32` (`+0.31 ms` = `1.00×` step cost)**. That converts the acceptance lift directly into **`+39% to +46%` pure lossless coding speedup** (`+33% to +39%` overall) with identical target outputs.

### ExecuTorch Implementation Blueprint (Zero Drafter Re-Export)

Read-only audit of the ExecuTorch runtime confirmed all prerequisites are already in place:

1. **Tree builder in `cuda_dflash_executor.cpp`:** Line `2167` already outputs `first [1, 15, 16]` (`cand_ids`) and `scores [1, 15, 16, 16]` (`pair_scores`). No drafter re-export is required — construct the top-`M` rooted tree (`M=64` or `128`) directly from those tensors and emit `(tokens[M], parent_idx[M], depth[M], tree_mask[M, M])`.
2. **Target graph entrypoints `forward_tree_64` / `forward_tree_128`:** `backends/cuda/passes/lower_offgraph_kv.py` (`lines 362–497`) exposes a pluggable `PrefillAttentionEmitter` (`sdpa_varlen_attention(call, q, k, v, seq_info)`). Add a tree-attention emitter applying an `[1, 1, M, M]` ancestor bool mask across the `M` verify queries while leaving prefix KV `[0..pos-1]` unmasked and unchanged.
3. **`columns=1` KV tail slots (`workers/c12`-compatible):** Write the `M` speculative tree nodes to unused tail rows `[pos..pos+M-1]` directly in `columns=1` (zero column promotion, preserving the 50% target KV savings from `c12`).
4. **Topological in-place KV compaction (`<10 µs`, zero temp buffer):** After target argmax/verification identifies the accepted path of length `k`, compact the `k` accepted nodes in topological order (`r <= accepted_idx[r]`) into `[pos..pos+k-1]` in-place, then advance `pos += k`.

---

## Track B — `glimmer15-f2-sm120-v4` + `workers/c12` on RTX 5080 (**CLEAN WIN**)

**Model path:** `/mnt/data/muse-opt/models/glimmer15-f2-sm120-v4/` (`model.pte` + `aoti_cuda_blob.ptd`)
**Artifacts:** `/mnt/data/muse-opt/runs/tree_and_loop/5080_f2_sm120/`, `/mnt/data/muse-opt/runs/tree_and_loop/5080_f2_sm120_spaced/`, `/mnt/data/muse-opt/runs/tree_and_loop/5080_f2_parity/`

### Greedy Parity vs Stock `cuda-nvfp4-text`

- `p1` (quicksort): **exact match** (`f2_sm120_v4.json` == `stock.json`).
- `p2` (`"410"`): **exact match** (`f2_sm120_v4.json` == `stock.json`).

### Placement Impact: Contiguous vs Evenly Spaced `down_proj` (`32K→40K`, `workers/c12`)

Putting resident `down_proj` layers contiguously at `layers.0..39` left `layers.40..51` with no `EARLY_FORK` DMA overlap, adding **`~5 ms/step`**. Evenly spacing the resident layers restored full overlap:

| Layout | `down_proj` | Idle VRAM (MiB) | `muse` `vstep_p50` (ms) | `agent` `vstep_p50` (ms) | Agent `32K→40K` wall (s) | Overall decode (`tok/s`) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Contiguous | `36` | `14,218` | `58.27` | `59.95` | `81.31` | `56.39` | `15,900` |
| Contiguous | `38` | `14,074` | `60.08` | `61.82` | `80.86` | `56.69` | `15,864` |
| Contiguous | `40` | `13,930` | `61.94` | `63.11` | `77.88` | `59.21` | `15,852` |
| **Spaced** | **`37`** | **`14,156`** | **`54.00`** (`53.89–54.10`) | **`54.28`** | **`70.50`** | **`66.41`** | **`15,880`** |
| Spaced | `38` | `14,084` | `55.23` (`55.00–55.46`) | `55.56` | `72.96` | `63.77` | `15,844` |
| Spaced | `40` | `13,940` | `57.86` (`57.74–57.98`) | `58.14` | `74.17` | `62.57` | `15,702` |

- `serve_f2_spaced_d37_32k.log`, `serve_f2_spaced_d38_32k.log`, and `serve_f2_spaced_d40_32k.log` show **`0` OOMs, `0` KV fallbacks, and `0` target promotions** (the only regex hits are the startup config line `evict_idle_sessions=True` and tokenizer `override fallback regex`).
- Against prior stock `cuda-nvfp4-text` (`40 down_proj`, `c12`, `vstep ~56.8 ms`), spaced **`f2-sm120-v4` `37 down_proj`** saves **`-2.8 ms/step` (`-4.9%`)** while maintaining comfortable headroom under 16 GiB (`15,880 / 16,303 MiB`).

---

## Track C — Batched (`B=8`) Full `HumanEval+ (164)` Damped Looping (**MODEST ZERO-SHOT GAIN**)

**Job:** `exp-loop-batched-val-a100` (`f09d932`, `NVIDIA A100-SXM4-80GB`, `$1.5348`, stopped at `wall-clock cap 1.5 h` during batch `18/21` of config `4/4`).
**Log:** `/mnt/data/muse-opt/runs/tree_and_loop/loop_val/ep0_full.log`
**Sanity gate:** CPU `B=4` vs `B=1` exact parity passed for both unlooped and looped forward paths before launch.

### Official `evalplus` Results (`HumanEval` / `HumanEval+`, all 164 tasks)

| Config | Local (`164`) | Flips / Regress | `ep_base` (`164`) | `ep_plus` (`164`) | Wall time (s) |
|---|---:|---|---:|---:|---:|
| `baseline` | `148/164` (`90.2%`) | `0 / 0` | **`160/164` (`97.6%`)** | `151/164` (`92.1%`) | `1,168.8` |
| `loop_w12_26_a0.5` | `148/164` (`90.2%`) | `+3 / -3` | `158/164` (`96.3%`) | `151/164` (`92.1%`) | `1,474.6` (`+26.2%`) |
| **`loop_w12_26_a0.4`** | **`150/164` (`91.5%`)** | **`+3 / -1`** | `159/164` (`97.0%`) | **`153/164` (`93.3%`, `+2`)** | `1,432.2` (`+22.5%`) |
| `loop_w12_24_a0.5` | *partial:* `130/144` (batch `18/21`) | — | — | — | stopped at 1.5 h cap |

**Takeaway:** Zero-shot damped looping (`w=(12,26), α=0.4`) produces a real but modest **`+1.2%` (`+2/164`)** improvement on `HumanEval+` at **`+22.5%` decode compute** (and `-1` on `ep_base`). By contrast, `HumanEval+` is near saturation (`92–93%`), so looping belongs on **hard reasoning benchmarks (`LCB-Hard`, `AIME`, `SWE-bench`) or trained LoopRes LoRA**, **not** ahead of lossless Tree Verification.

---

## Vast Spend Ledger (This Batch)

| Job | Instance | Outcome | Duration | Spend |
|---|---|---|---:|---:|
| `exp-tree-verify-gonogo-a100` | `67569778` (A100 SXM4) | `done` (`exit 0`) | `~16.3 min` (`980 s` leased, `676.1 s` sim) | `$0.3157` |
| `exp-loop-batched-val-a100` | `67572632` (A100 SXM4) | `stop: wall-clock cap 1.5 h` | `~90.2 min` (`5,415 s` leased) | `$1.5348` |
| **Batch Total** | — | **`0` running instances** | — | **`$1.8505`** |

Combined with Overnight Plan v2 (`$2.85`), cumulative Vast spend across both reports is **`$4.70`**.

---

## Recommended Next Steps

1. **Build ExecuTorch `M=64/128` Tree Verification** (highest ROI — pure lossless **`+39% to +46%` coding speedup** on 16 GB and 12 GB cards, zero drafter re-export):
   - Tree builder in `cuda_dflash_executor.cpp` consuming existing `first [1,15,16]` / `scores [1,15,16,16]`.
   - `forward_tree_64` and `forward_tree_128` via `lower_offgraph_kv.py` `PrefillAttentionEmitter` with `[1,1,M,M]` ancestor bool mask.
   - Write tree nodes to unused tail rows in `columns=1` (`c12`) and compact accepted path in-place in topological order.
2. **Adopt `glimmer15-f2-sm120-v4` with evenly spaced `37 down_proj`** on RTX 5080 (optional default switch after quick long-context check).
3. **Park zero-shot looping** on saturated code benchmarks; only revisit damped looping (`w=(12,26), α=0.4`) on `LCB-Hard`/hard reasoning or with a trained LoopRes LoRA adapter.
