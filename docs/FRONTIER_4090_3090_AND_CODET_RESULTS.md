# RTX 4090 (`sm_89`), RTX 3090 (`sm_86`) `f3-frontier + c16` & CodeT Consensus Reranking Results

**Date:** 2026-12-25  
**Scope:** Ported `f3-frontier` (`forward_tree_64` + widened `forward_32` for `SAM-in-Tree` + `TidalDecode-3L` + pure-Triton `XAttention` prefill, `max_seq_len=524288`) to **Ada (`sm_89`, RTX 4090)** and **Ampere (`sm_86`, RTX 3090)** via [scripts/patch_executorch_export_f3_frontier_sm89.py](../scripts/patch_executorch_export_f3_frontier_sm89.py), validated both live on Vast.ai with `workers/c16`, and evaluated **CodeT cross-candidate consensus tie-breaking** on saved `LCB-Hard20 fresh` `Best-of-3` solutions in isolated CPU Docker.

---

## 1. Export Artifacts (`max_seq_len=524288`, `q4_gs32_zpf16` KV, `36` `fq4_w4a16` draft linears)

| Artifact | Build GPU | Time | Est. Cost | `.ptd` / `.pte` Size | Smoke Test (`workers/c16`) | B2 Prefix |
|---|---|---|---|---|---|---|
| `glimmer15-f3-frontier-sm89-v1` | NVIDIA L40 (`sm_89`, 48 GB) | 27m32s | `~$0.48` | `16.01 GB` / `74.7 MB` | **`196.25 tok/s`**, `27.69 ms` vstep, `acc=6.1` | `muse-opt/artifacts/glimmer15-f3-frontier-sm89-v1` |
| `glimmer15-f3-frontier-sm86-v1` | NVIDIA A40 (`sm_86`, 48 GB) | 47m47s | `~$0.64` | `16.01 GB` / `74.4 MB` | **`209.42 tok/s`**, `20.88 ms` vstep, `acc=8.0` | `muse-opt/artifacts/glimmer15-f3-frontier-sm86-v1` |

Both exports passed on the first attempt (`exit 0`), confirmed `forward_16`/`forward_32` with `TidalDecode-3L`, `forward_tree_64`, `XAttention` prefill, and `36/36` `fq4_w4a16` draft linears.

SHA-256 digests:
- `sm_89`: `aoti_cuda_blob.ptd` `e41eddeddb42e154...` · `model.pte` `f0b41fc637140339...`
- `sm_86`: `aoti_cuda_blob.ptd` `3db4c1b4622d2ed0...` · `model.pte` `89a9f75901bae3c6...`

---

## 2. Live Validation — RTX 4090 (24 GB, `sm_89`) & RTX 3090 (24 GB, `sm_86`)

Run artifacts pulled to `/mnt/data/muse-opt/runs/frontier_release/vast_{4090,3090}_c16_f3/`.

### 2a. `32K → 40K` Multi-Turn Coding Agent (`SAM-in-Tree` OFF vs ON) & `bench_muse`

| GPU | Workload | `SAM=0` | **`SAM=1` (`SAM-in-Tree`)** | Δ (`SAM=1` vs `SAM=0`) | Peak VRAM |
|---|---|---|---|---|---|
| **RTX 4090** (`sm_89`, Italy, `$0.448/h`) | 32K coding agent overall | `172.07 tok/s` (`31.72s`) | **`236.32 tok/s` (`25.62s`)** | **`+37.3%` (`-19.2%` wall)** | **`17,878 MiB`** |
| **RTX 4090** | 32K coding agent edit turns | `163.74 tok/s` | **`218.90 tok/s`** | **`+33.7%`** | `17,878 MiB` |
| **RTX 4090** | `vstep` p50 / `acc` p50 | `28.64 ms` / `5.79` | **`27.31 ms` / `7.46`** | `-4.6%` / `+28.8%` | `17,878 MiB` |
| **RTX 4090** | `short_cold` / `reasoning_cold` / `med_code` | `253.2` / **`324.9`** / `181.7 tok/s` | **`263.3`** / `276.5` / `158.9 tok/s` | `+4.0%` / `-14.9%` / `-12.5%` | `17,878 MiB` |
| **RTX 3090** (`sm_86`, Ontario, `$0.234/h`) | 32K coding agent overall | `110.70 tok/s` (`53.83s`) | **`112.15 tok/s` (`53.47s`)** | `+1.3%` (`-0.7%` wall) | **`17,660 MiB`** |
| **RTX 3090** | 32K coding agent edit turns | `108.77 tok/s` | `107.73 tok/s` | `-1.0%` | `17,660 MiB` |
| **RTX 3090** | `vstep` p50 / `acc` p50 | `45.08 ms` / `5.60` | `45.52 ms` / `5.32` | `+1.0%` / `-5.0%` | `17,660 MiB` |
| **RTX 3090** | `short_cold` / `reasoning_cold` / `med_code` | **`182.0`** / **`220.6`** / `154.3 tok/s` | `178.6` / `212.4` / **`163.9 tok/s`** | `-1.9%` / `-3.7%` / `+6.2%` | `17,660 MiB` |

*(Zero CUDA errors, zero OOMs, zero managed fallbacks on both GPUs. On RTX 4090, `parity` matched `content` `5/5` with `p4_edit` exact SHA-256 and minor thinking-token drift on `p1,p2,p3,p5`; on RTX 3090, `p4_edit` & `p5_edit_repeat` matched exact SHA-256, `p2_arith` & `p3_lru` matched content (`410`), and `p1_quicksort` hit `max_tokens=384` two tokens earlier in thinking (`'def quick'` vs `''`).)*

### 2b. Long-Context Needle Recall (`128K` → `240K` → `480K`, 100% VRAM Resident!)

| GPU | Context Tier | Cold TTFT / Prefill | Cached TTFT | Decode `tok/s` (turns 1–3) | `vstep` (ms) | `acc/step` | Exact Needles | Peak VRAM |
|---|---|---|---|---|---|---|---|---|
| **RTX 4090** | **`128K`** (`128,153`) | **`26.8s` (`4,781 tok/s`)** | **`0.57–0.62s`** | **`209.8–332.5`** | `21.3–29.3` | `7.19–12.10` | **`6/6`** | `18,614 MiB` |
| **RTX 4090** | **`240K`** (`240,164`) | **`58.0s` (`4,142 tok/s`)** | **`0.98–1.01s`** | **`169.3–260.3`** | `31.1–34.4` | `6.53–9.83` | **`6/6`** | `18,614 MiB` |
| **RTX 4090** | **`480K`** (`480,221`) | **`151.1s` (`3,179 tok/s`)** | **`1.91–1.96s`** | **`179.6–274.8`** | `29.2–41.0` | `7.69–11.85` | **`6/6`** | **`19,702 MiB`** |
| **RTX 3090** | **`128K`** (`128,153`) | `62.8s` (`2,042 tok/s`) | **`0.73–0.78s`** | **`154.8–178.7`** | `50.2–50.7` | `8.60–10.00` | **`6/6`** | `18,396 MiB` |
| **RTX 3090** | **`240K`** (`240,164`) | `139.8s` (`1,718 tok/s`) | **`1.11–1.15s`** | **`106.0–163.9`** | `59.8–62.6` | `6.95–10.82` | **`6/6`** | `18,396 MiB` |
| **RTX 3090** | **`480K`** (`480,221`) | `374.7s` (`1,282 tok/s`) | **`1.89–1.97s`** | **`108.1–131.9`** | `78.8–81.9` | `9.36–11.56` | **`6/6`** | **`19,516 MiB`** |

**`36/36` (`100%`) exact needle recall through `480K` across RTX 4090 and RTX 3090, both staying under `19.7 GB` VRAM (`>4.8 GB` headroom inside 24 GB cards!).**

---

## 3. CodeT Cross-Candidate Consensus Reranking (`LCB-Hard20 fresh`, Isolated CPU Docker)

Evaluated on our already-saved `medium` `Best-of-3` solutions (`temp=0.6`, `K=3`, `6,722` avg tok/sample, `1` truncation in `60`) using [scripts/eval_tts_suite.py](../scripts/eval_tts_suite.py) (`--tie-break consensus`) and [scripts/generate_lcb_synthetic_inputs.py](../scripts/generate_lcb_synthetic_inputs.py) (`160/160` valid synthetic inputs generated on RTX 4090 with **zero access to `private_test_cases`**).

| Method (same grading vector, `N=20`) | Passed | Accuracy | Notes |
|---|---|---|---|
| Single-sample mean (`s1=12, s2=18, s3=18`) | `16.0/20` | `80.0%` | `pass@1` mean across 3 seeds |
| Public-only earliest-index (`first`) | `16/20` | `80.0%` | Missed `abc380_f`, `abc388_f`, `3701`, `3658` *(earlier loaded run: `15/20` due to transient `3692` timeout)* |
| Deterministic-only CodeT (`det-CodeT`) | `18/20` | `90.0%` | Flipped `abc388_f` & `3701` via `-median_elapsed_s` (`dis=0`); `dis=2` on `arc194_e`, `dis=1` on `3682` |
| **LLM-synthetic CodeT (`LLM-CodeT`)** | **`20/20`** | **`100.0%`** | **Caught `abc380_f` (`dis=2`) & `3701` (`dis=2`) via true `2-vs-1` output consensus**; `abc388_f` & `3658` flipped via `-median_elapsed_s` (`dis=0`); `0` regressions |
| Oracle `pass@3` | `20/20` | `100.0%` | Full ceiling captured |

### Per-Problem Breakdown of the 4 Previously Missed Tasks

| Problem | Full `[s1, s2, s3]` | `first` | `det-CodeT` | `LLM-CodeT` | `dis` (LLM) | Votes (`LLM`) | Mechanism |
|---|---|---|---|---|---|---|---|
| `abc380_f` | `[False, True, True]` | `0` (F) | `0` (F) | **`1` (T)** | **`2`** | `{'0': 12, '1': 14, '2': 14}` | **True `2-vs-1` consensus** |
| `3701` | `[False, True, True]` | `0` (F) | **`1` (T)** | **`1` (T)** | **`2`** | `{'0': 12, '1': 14, '2': 14}` | **True `2-vs-1` consensus** |
| `abc388_f` | `[False, True, True]` | `0` (F) | **`1` (T)** | **`1` (T)** | `0` | `{'0': 16, '1': 16, '2': 16}` | Faster median runtime |
| `3658` | `[False, True, True]` | `0` (F) | `0` (F) | **`1` (T)** | `0` | `{'0': 16, '1': 16, '2': 16}` | Faster median runtime |

---

## 4. Reconciled Vast.ai Spend Ledger

- **Starting credit:** `$19.09` (`0` active instances)
- `export-sm89-f3-frontier-v1` (L40, 27m32s): `~$0.48`
- `export-sm86-f3-frontier-v1` (A40, 47m47s): `~$0.64`
- `exp-4090-c16-f3-frontier` (initial typo `reasoning` → `reasoning_cold`): `~$0.21`
- `exp-4090-c16-f3-frontier-v2` (RTX 4090, 14m24s): `~$0.27`
- `exp-3090-c16-f3-frontier` (RTX 3090, 19m active): `~$0.13`
- **Ending live credit:** **`$17.35`** (`$1.74` total billed delta; **`0` active instances**; `$11.35` above `$6.00` hard floor)
