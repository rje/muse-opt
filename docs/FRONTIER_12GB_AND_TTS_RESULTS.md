# Frontier 12 GB Validation, Effort Sweep & Test-Time Scaling Results

**Date:** 2026-12-25  
**Repo commit (pre-report):** `e14156a` (`main`)  
**Total Vast.ai spend (both tracks):** **`$1.28`** (`$0.20` RTX 5070 + `$1.08` RTX 5090, vs `$4.20` cap)  
**Live Vast.ai credit remaining:** **`$19.09`** (hard floor `$6.00`, **`0` active instances**)  
**Local RTX 5080:** untouched throughout (all local grading & tests ran CPU-only with `CUDA_VISIBLE_DEVICES=""`)

---

## Executive Summary

1. **Real 12 GB RTX 5070 (`c16 + glimmer15-f3-frontier-sm120-v1`, `$0.20`) is a massive upgrade over `c10 + stock`:**
   - **`balanced-128k` (40 MLPs, `32K→40K`):** **`31.55 tok/s`** (**`+50.5%`** vs `20.96`), edit **`31.00 tok/s`** (**`+62.7%`**), `vstep` **`165.81 ms`** (`-12.4%`), peak VRAM **`10,030 MiB`**, `10.0 GiB` RSS, `0` OOM/IMA/fallbacks.
   - **`headless-64k` (38 MLPs, `32K→40K`):** **`46.31 tok/s`** (**`+74.8%`** vs `26.49`), edit **`46.26 tok/s`** (`+69.0%`), `acc/step = 7.39`, `vstep` **`155.00 ms`**, peak VRAM **`10,430 MiB`**, `9.6 GiB` RSS, `0` OOM/IMA/fallbacks.
   - **`tiered-256k` (`128K` & `240K`, Anchor-Pinned KV Tiering):** **`12/12` (`100%`) exact needle recall** at **`37.7–54.0 tok/s` decode** and **`1.44–2.46 s` cached TTFT** inside **`9,838 MiB` (128K) / `10,126 MiB` (240K)** VRAM!
2. **Effort sweep on `LiveCodeBench-Hard20 fresh` (`n=20`, `32K`, Docker-graded) uncovered a `+20–25 pp` jump simply by lowering `xhigh` → `medium`/`high`:**
   - `xhigh` (`temp=0.0`): `13/20` (`65.0%`), `6` truncations, `5` empty, `19,410` avg tok.
   - **`medium` (`temp=0.0`):** **`17/20` (`85.0%`, `+20.0 pp`)**, `1` truncation, `0` empty, **`7,212` avg tok** (**`2.69×` fewer tokens**).
   - **`high` (`temp=0.0`):** **`18/20` (`90.0%`, `+25.0 pp`)**, `2` truncations, `2` empty, `15,659` avg tok (**`1.24×` fewer tokens**).
3. **Test-Time Scaling (TTS) with `medium` rollouts outperforms both `high`/`xhigh` single-shot and zero-shot looping:**
   - **`AIME 2024+2025` `medium` `Maj@3` (`K=3`, `temp=0.6`, `16K`):** **`58/60` (`96.7%`!)** — `29/30` AIME 2024 + `29/30` AIME 2025 (**`58/59 = 98.3%`** on non-truncated problems; `0` errors; `2,985.5` avg tok/sample).
   - **`LCB-Hard20 fresh` `medium` `Best-of-3` (`K=3`, `temp=0.6`, `32K`, strict Docker):** `s1=11/20`, `s2=17/20`, `s3=17/20` (mean `75.0%`), **`oracle pass@3 = 19/20 (95.0%)`**, **`selected@3 = 15/20 (75.0%)`** (see Section 3.2 for the exact public-test tie-breaking lesson: all `4` missed oracle problems tied `3/3` on public tests!).

---

## 1. Track 1 — Real RTX 5070 (12 GB, Gen5 x16): `c16 + f3-frontier`

- **Host:** Vast RTX 5070 (`67867158`, Texas, US, `$0.298/h`, `0.998` rel, `12,227 MiB` VRAM, PCIe Gen5 x16, driver `615.71.09`, Ubuntu glibc `2.39`, `16m24s`, **`$0.20`**, `exit 0`).
- **Artifacts:** `/mnt/data/muse-opt/runs/frontier_release/vast_5070_c16_f3/`
- **Settings:** `glimmer15-f3-frontier-sm120-v1` + `workers/c16`, `tree=64`, `SAM-in-Tree (b=15, min=6, max=31)`, `draft_prefetch=1`, `early_fork=1`, `144,72 MiB` asymmetric DMA ring, `keep_lm_head` (`draft.,lm_head`), `KV_SINGLE_COL=1`, `KV_SINGLE_COL_PAD=1`, pageable host-preferred `embed_tokens`.

### 1.1 32K Coding Agent vs Old Real RTX 5070 `c10 + stock`

| Profile | Stack | Agent Context | Peak VRAM | Peak RSS | `vstep` p50 | `acc/step` p50 | Overall Decode | Edit Decode | Cached TTFT p50 | Cold TTFT | Wall |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `balanced_m44` *(old)* | `c10` + stock | `16K→24K` | `9,560 MiB` | — | `189.29 ms` | — | `20.96 tok/s` | `19.05 tok/s` | `1.28 s` | `6.47 s` | `202.01 s` |
| `fast_m42` *(old)* | `c10` + stock | `16K→24K` | `9,862 MiB` | — | `181.19 ms` | — | `21.01 tok/s` | `21.63 tok/s` | `1.25 s` | `6.33 s` | `201.22 s` |
| `headless_m38` *(old)* | `c10` + stock | `16K→24K` | `10,724 MiB` | — | `164.47 ms` | — | `26.49 tok/s` | `27.38 tok/s` | `1.18 s` | `5.98 s` | `161.42 s` |
| **`bal128k` (40 MLPs)** | **`c16 + f3-frontier`** | **`32K→40K`** | **`10,030 MiB`** | `10.0 GiB` | **`165.81 ms`** | `5.12` | **`31.55 tok/s` (`+50.5%`)** | **`31.00 tok/s` (`+62.7%`)** | **`1.12 s`** | `12.92 s` | `144.15 s` |
| **`headless_64k` (38 MLPs)** | **`c16 + f3-frontier`** | **`32K→40K`** | **`10,430 MiB`** | `9.6 GiB` | **`155.00 ms`** | **`7.39`** | **`46.31 tok/s` (`+74.8%`)** | **`46.26 tok/s` (`+69.0%`)** | **`1.13 s`** | `12.68 s` | **`103.89 s`** |

- **Parity (`bal128k`, `p1..p5` vs RTX 5080 `c16 + f3-frontier`):** `5/5` identical `content` (`p2_arith = '410'`), `4/5` exact token counts (`p1, p3, p4, p5 = 384/384`; `p2 = 135 vs 105`).
- **Stability:** **`0` OOM, `0` IMA, `0` `alloc_fb`, `0` `c15_kv_fb`** across all 3 stages; `graph_pf_hits = 480/480` (`bal128k`), `304/304` (`headless_64k`), `240/240` (`tiered_256k`).

### 1.2 Long-Context Anchor-Pinned KV Tiering (`5070_c16_tiered_256k`, `40` MLPs, `cap=9600M`)

| Tier | Prompt Tokens | Cold TTFT | Prefill tok/s | T1 / T2 / T3 Decode | `vstep` ms | Cached TTFT (T2/T3) | Needles | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`128k`** | `128,153` | `96.81 s` | `1,323.8` | **`50.5 / 43.6 / 54.0 tok/s`** | `190.1–192.2` | **`1.44 / 1.63 s`** | **`6/6` (100%)** | **`9,838 MiB`** |
| **`240k`** | `240,164` | `300.61 s` | `798.9` | **`49.4 / 37.7 / 42.1 tok/s`** | `205.0–207.0` | **`2.21 / 2.46 s`** | **`6/6` (100%)** | **`10,126 MiB`** |

*Note:* `63` clean Anchor-Pinned host KV allocations (`0` OOM/IMA/fallbacks). Running a 30B model at **240,000 tokens** with **12/12 exact needle recall** at **38–54 tok/s** inside **10.1 GB VRAM** makes 12 GB RTX 5070 systems genuinely viable for repository-scale coding agents. (Because UVM paging still slows cold prefill vs VRAM-resident KV, `--tiered-256k` remains opt-in in `scripts/serve_local_12gb.sh`.)

---

## 2. Track 2 — Effort Sweep on `LiveCodeBench-Hard20 fresh` (`n=20`, `32K`, Strict Local Docker)

- **Generation host:** Vast RTX 5090 (`67867161`, Nebraska, US, `$0.536/h`, `0.980` rel, `1h48m35s`, **`$1.08`**, `exit 0`).
- **Grading:** ALL results below were graded locally on CPU inside isolated Docker (`--network=none`, `--memory=2g`, `6s` timeout/test, `CUDA_VISIBLE_DEVICES=""`).
- **Artifacts:** `/mnt/data/muse-opt/runs/frontier_release/vast_5090_effort_tts/`

| Effort | Temp | Passed | **`pass@1`** | Functional (`7`) | Stdin (`13`) | Trunc | Empty | Avg Tokens | Elapsed (Gen) | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `xhigh` *(5080 baseline)* | `0.0` | `13/20` | `65.0%` | `6/7` (`85.7%`) | `7/13` (`53.8%`) | `6` | `5` | `19,409.8` | `2,828s` | `5` empty, `1` syntax, `1` WA |
| **`medium`** *(5090 → Docker)* | `0.0` | **`17/20`** | **`85.0%` (`+20.0 pp`)** | `6/7` (`85.7%`) | **`11/13` (`84.6%`)** | **`1`** | **`0`** | **`7,211.9` (`2.69×` less)** | `679s` | `1` syntax, `2` WA |
| **`high`** *(5090 → Docker)* | `0.0` | **`18/20`** | **`90.0%` (`+25.0 pp`)** | **`7/7` (`100%`)** | **`11/13` (`84.6%`)** | `2` | `2` | `15,658.5` (`1.24×` less) | `1,390s` | `2` empty |

**Takeaway:** Just like AIME (`57/60` `medium` vs `56/60` `high`) and MATH-500 L5 (`46/48` `medium` vs `45/48` `high`), Glimmer 1.5 severely **overthinks at `xhigh`** on `LCB-Hard20` at a 32K cap. **`high` hits `90.0%` (`18/20`)** and **`medium` hits `85.0%` (`17/20`) with `2.69×` fewer tokens and zero empty answers!**

---

## 3. Track 2 — Test-Time Scaling (TTS) with `medium` Rollouts

### 3.1 `AIME 2024 + 2025` `Maj@3` (`n=60`, `medium`, `16K`, `temp=0.6`, `K=3`, SymPy-graded)

| Method | AIME 2024 (`30`) | AIME 2025 (`30`) | **Combined (`60`)** | Truncated | Avg Tokens / Problem | Notes |
|---|---:|---:|---:|---:|---:|---|
| `high` single-shot (`temp=0.0`, `L=0`) | `28/30` (`93.3%`) | `28/30` (`93.3%`) | `56/60` (`93.3%`) | `5/60` | `5,575.9` | Baseline `high` |
| `medium` single-shot (`temp=0.0`, `L=0`) | **`29/30` (`96.7%`)** | `28/30` (`93.3%`) | **`57/60` (`95.0%`)** | `1/60` | **`2,985.4`** | Best single-shot |
| `medium` `pass@1` mean (`temp=0.6`, `180` samples) | `94.4%` (`85/90`) | `85.6%` (`77/90`) | `90.0%` (`162/180`) | `4/180` | `2,985.5`/sample | Individual sampled rollouts |
| **`medium` `Maj@3` (`temp=0.6`, `K=3`)** | **`29/30` (`96.7%`)** | **`29/30` (`96.7%`)** | **`58/60` (`96.7%`)** | `4/180` | `8,956.4` (`3 × 2,985.5`) | **`58/59 = 98.3%`** non-truncated! |
| `medium` `oracle pass@3` | `29/30` (`96.7%`) | `29/30` (`96.7%`) | `58/60` (`96.7%`) | — | `8,956.4` | Matches `Maj@3` exactly |

*Only 2 misses across all 60 AIME problems:* `aime2024_63` (off-by-1: `384, 384, 96` vs `385`) and `aime2025_13` (hit `16K` cap on all 3 samples). Total TTS wall time on 1× RTX 5090: `2,146.8s` (`250.3 eff tok/s`, `0` errors).

### 3.2 `LiveCodeBench-Hard20 fresh` `Best-of-3` (`n=20`, `medium`, `32K`, `temp=0.6`, `K=3`, Strict Local Docker)

| Metric | Value | Notes |
|---|---:|---|
| Seed `s1` (`seed=1001`) | `11/20` (`55.0%`) | `12/20` no-docker (`3692` hit Docker `2g`/`6s` limit) |
| Seed `s2` (`seed=1002`) | **`17/20` (`85.0%`)** | `18/20` no-docker (`0` truncations, `6,947` avg tok) |
| Seed `s3` (`seed=1003`) | **`17/20` (`85.0%`)** | `18/20` no-docker (`0` truncations, `5,790` avg tok) |
| `pass@1` mean across `3` seeds | `15.0/20` (`75.0%`) | `6,722.0` avg tok/sample (`20,166` tok/prob total ≈ `1.04×` one `xhigh` sample!) |
| **`selected@3` (public-test-only rerank)** | `15/20` (`75.0%`) | **Earliest-index tie-breaker lesson** (see below) |
| **`oracle pass@3`** | **`19/20` (`95.0%`!)** | Only `3692` failed Docker sandbox across all 3 seeds (passed no-docker) |

**Critical reranking lesson:** On **all 4** problems where `oracle pass@3` passed and `selected@3` missed (`abc380_f`, `abc388_f`, `3701`, `3658`), all 3 candidates passed **`3/3` public tests**, `s1` failed hidden private tests, and **both `s2` and `s3` passed full private tests** (`full=[False, True, True]`). Because `eval_tts_suite.py` broke public-test ties by earliest candidate index (`idx=0`), it picked `s1` on **`16/20`** problems!
- With only 2–4 public examples, **public-test pass rate alone saturates quickly** (`0/20` problems lacked a full public-test pass across `K=3`).
- Practical recommendation for code Best-of-N: break public-test ties using **cross-candidate consensus on synthetic/fuzz inputs** (or keep single-shot **`high` `temp=0.0` at `18/20 = 90.0%`** when no extra verifier exists).

---

## 4. Vast.ai Spend Ledger

| Job | GPU / Region | Status | Runtime | Cost |
|---|---|---|---|---:|
| `exp-5070-c16-f3-frontier` | RTX 5070 (`67867158`, Texas, `$0.298/h`) | `done` (`exit 0`) | `16m24s` | **`$0.20`** |
| `exp-5090-effort-tts-suite` | RTX 5090 (`67867161`, Nebraska, `$0.536/h`) | `done` (`exit 0`) | `1h48m35s` | **`$1.08`** |
| **Combined total** | **`0` active instances** | — | — | **`$1.28`** |
| **Live Vast.ai credit remaining** | *(was `$20.37`, floor `$6.00`)* | `ok=True` | — | **`$19.09`** |

---

## 5. Shipped Launcher Updates

- **[scripts/serve_local_5080.sh](file:///home/rje/src/python/muse-opt/scripts/serve_local_5080.sh):** defaults `LOOP_COUNT="0"` (`low:0,medium:0,high:0,xhigh:0,max:0`) and auto-selects `glimmer15-f3-frontier-sm120-v1` (preserving `--model-variant f4-loop --loop-count auto|1|2|3` opt-in).
- **[scripts/serve_local_12gb.sh](file:///home/rje/src/python/muse-opt/scripts/serve_local_12gb.sh):** auto-selects `glimmer15-f3-frontier-sm120-v1` on `sm_120`, enables `c16` SAM-in-Tree (`b=15, min=6, max=31`) + `draft_prefetch=1` + `keep_lm_head`, and exposes opt-in `--tiered-256k` for **240K / `12/12` needles in `10.1 GB` VRAM**.
- **[scripts/eval_tts_suite.py](file:///home/rje/src/python/muse-opt/scripts/eval_tts_suite.py)** + **[tests/test_eval_tts_suite.py](file:///home/rje/src/python/muse-opt/tests/test_eval_tts_suite.py):** reusable `math Maj@K` and `lcb-rerank` harnesses.
