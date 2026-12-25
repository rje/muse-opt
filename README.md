# muse-opt

Lossless performance optimization lab for Meta's **`muse-inference`** stack running **Muse Glimmer 1.5 (30B dense VLM)** with DFlash-2 speculative decoding across consumer GPUs (**RTX 5090, RTX 5080 16 GB, RTX 5070 12 GB, RTX 4090, RTX 3090, and RTX 3060 12 GB**).

Every kept optimization is **zero-regression**, **bit-exact where applicable** (runtime/DMA/SAM-in-Tree changes verified by greedy SHA-256), and evaluated on real multi-turn, prefix-cached coding-agent sessions ([scripts/bench_coding_agent.py](scripts/bench_coding_agent.py)), long-context needle recall (`128K–480K`), and standard math/coding suites (**SWE-bench Verified 30, LiveCodeBench-Hard20 fresh, AIME 2024+2025, MATH-500 L5, HumanEval+**).

---

## Verified Results Summary

| GPU | Recommended Stack | Headline Verified Performance | Quality / Recall |
|---|---|---|---|
| **RTX 5090** (32 GB, `sm_120`) | `glimmer15-f3-frontier-sm120-v1` + `workers/c16` (`L=0`) | **128K prefill `6,330 tok/s` (`20.3s`), decode `252–309 tok/s`** · **240K `47.5s` / `195–258 tok/s`** · **480K `136.2s` / `182–193 tok/s`** · 32K coding agent **`240.9 tok/s`** (`305.3` edit; `SAM=1` peak **`999 tok/s`**) · `20.1–21.6 GB` VRAM | **`36/36` needles** · **`LCB-Hard20 high: 90.0%`** · **`AIME 24+25 Maj@3: 96.7%`** |
| **RTX 5080** (16 GB, `sm_120`, PCIe Gen5 x16) | `glimmer15-f3-frontier-sm120-v1` + `workers/c16` (`SAM-in-Tree` + `draft_prefetch=1`, `L=0`, `18` MLPs) | 32K coding agent **`99.6 tok/s`** (**`+49.5%`**, edit **`119.7 tok/s` `+83.1%`**, peak **`183.2`**, `50.6s` wall, `15.0 GB` VRAM) · **128K `36.7s` / `97–125 tok/s`** · **240K `95.1s` / `75–94 tok/s`** · **480K (`24` MLPs) `297s` / `58–62 tok/s`** | **`SWE-bench Verified 30: 73.3%` (`22/30`, `88.0%` submitted)** · **`AIME 24+25 med: 95.0%`** · **`MATH-500 L5 med: 95.8%`** |
| **RTX 5070** (12 GB, `sm_120`, PCIe Gen5 x16) | `glimmer15-f3-frontier-sm120-v1` + `workers/c16` (`144,72` ring, `keep_lm_head`, `40` / `38` MLPs) | **`balanced-128k` (`32K→40K`):** **`31.55 tok/s`** (**`+50.5%`** vs `c10`), edit **`31.00` (`+62.7%`)**, `165.8 ms` vstep, **`10,030 MiB` VRAM** · **`headless-64k`:** **`46.31 tok/s`** (**`+74.8%`**), `155.0 ms`, **`10,430 MiB`** · **`tiered-256k` (`128K/240K`):** **`37.7–54.0 tok/s`**, **`9,838 / 10,126 MiB`**, `0` OOM/IMA | **`12/12` needles (`128K & 240K`)** · `5/5` parity content |
| **RTX 4090** (24 GB, `sm_89`) | `glimmer15-d1-sm89-v7` *(or `f2-sm89-v9`)* + `workers/c9` (`ASYNC=1`) | Draft **`-28.3%`**, inter-graph gap **`-21.5%`**; 16K→23K agent **`-14.1%`**, decode **`+22.7%`** (`32K 302.3 tok/s` on `b2-v6` + `c4`) | **`GSM8K 98.0%`** (`100%` on `f2-v9`) |
| **RTX 3090** (24 GB, `sm_86`) | `glimmer15-d1-sm86-v7` + `workers/c9` (`ASYNC=1`) | Draft **`-32.5%`** (`draft.fc` **`6.03×`**); decode **`+9.9% to +33.3%`** (`reasoning 209.0`, `med_code 144.4 tok/s`) | **`GSM8K 98.0%`** |
| **RTX 3060** (12 GB, `sm_86`, PCIe Gen4 x16) | `glimmer15-d1-sm86-v7` (`ctx≤131K`) + `workers/c11` (`134,68` ring) | **`balanced-128k` (36 MLPs):** **`9,963 MiB`**, `319.4 ms`, `36.2 tok/s` edits, **`7.8 GiB` RSS** · **`fast-64k` (32 MLPs):** **`10,681 MiB`**, `286.6 ms`, `19.2 tok/s` agent · **`headless-64k`:** `269.4 ms`, `42.0 tok/s` edits | **`GSM8K 98.0%`** *(model)* |

---

## Optimal `reasoning_effort` & Test-Time Scaling Guide

We tested effort levels and zero-shot latent looping across **all** frozen benchmarks (`L=0` won or tied everywhere — see [docs/LOOPING_EFFORT_RESULTS.md](docs/LOOPING_EFFORT_RESULTS.md) and [docs/FRONTIER_12GB_AND_TTS_RESULTS.md](docs/FRONTIER_12GB_AND_TTS_RESULTS.md)):

| Workload | Benchmark | Best Setting | Score | Key Finding |
|---|---|---|---|---|
| **Math (single-shot)** | AIME 2024+2025 (`n=60`, `16K`) | **`medium`, `L=0`, `temp=0.0`** | **`57/60` (`95.0%`)** | Beats `high` (`56/60`) in **46% fewer tokens (`1.77×` faster)**; `1` vs `5` truncations |
| **Math (TTS)** | AIME 2024+2025 (`n=60`, `16K`) | **`medium` `Maj@3` (`temp=0.6`)** | **`58/60` (`96.7%`)** | **`58/59 = 98.3%`** on non-truncated problems; `2,985` avg tok/sample |
| **Competition Math** | MATH-500 L5 (`n=48`, `8K`) | **`medium`, `L=0`, `temp=0.0`** | **`46/48` (`95.8%`)** | Beats `high` (`45/48`) in **51% fewer tokens (`2.23×` faster)**; `0` vs `3` truncations |
| **Competitive Coding** | LCB-Hard20 fresh (`n=20`, `32K`, Docker) | **`high`, `L=0`, `temp=0.0`** *(or `medium`)* | **`18/20` (`90.0%`)** | Crushes `xhigh` (`13/20 = 65.0%`, `6` truncs); **`medium` gets `17/20 (85.0%)` in `7.2K` tok (`2.69×` less!)** |
| **Agentic Coding** | SWE-bench Verified (`n=30`, `16K`/turn) | **`xhigh`, `L=0`** | **`22/30` (`73.3%`)** | `22/25 = 88.0%` on submitted patches; `0` errors; `129.0s/task` on local RTX 5080 |
| **Zero-shot Looping** | `f4-loop + c17` (`w16_28`, `α=0.30,0.20,0.15`) | **Keep `L=0` default** | — | Works fast in systems terms (`+10.2%` vstep for `+23%` depth on 5080, `100%+` DFlash-2 acc), but hurts accuracy zero-shot; reserved for future **on-policy RL/distilled** adapters |

---

## Quickstart

### 1. Local 16 GB RTX 5080 (PCIe Gen5 x16)

```bash
# Auto-selects glimmer15-f3-frontier-sm120-v1 + workers/c16/c17 (L=0 default, SAM-in-Tree + DPF ON)
bash scripts/serve_local_5080.sh --profile balanced-256k

# Opt-in effort-gated latent looping (for research / future on-policy loop bridges):
bash scripts/serve_local_5080.sh --model-variant f4-loop --loop-count auto --effort-loop-map low:0,medium:0,high:1,xhigh:2,max:3
```

### 2. Local 12 GB GPUs (`≤10 GB` VRAM ceiling, auto-detects `sm120` vs `sm86`/`sm89`)

```bash
# Balanced 128K (RTX 5070: c16+f3-frontier, 40 MLPs, 10,030 MiB, 31.6 tok/s; RTX 3060: 36 MLPs, 9,963 MiB)
bash scripts/serve_local_12gb.sh --profile balanced-128k

# Headless 64K max speed (RTX 5070: 38 MLPs, 10,430 MiB, 46.3 tok/s; RTX 3060: 30 MLPs, 11,071 MiB)
bash scripts/serve_local_12gb.sh --profile headless-64k

# Opt-in 240K Anchor-Pinned Host KV Tiering on 12 GB RTX 5070 (12/12 needles in 10.1 GB VRAM!)
bash scripts/serve_local_12gb.sh --profile deep-256k --tiered-256k
```

### 3. Build Patched Worker (CPU-only Docker, `GLIBC_2.34`)

```bash
bash scripts/build_worker_local.sh --patcher scripts/patch_executorch_c16.py
```

---

## Docs Index

- **[docs/FRONTIER_12GB_AND_TTS_RESULTS.md](docs/FRONTIER_12GB_AND_TTS_RESULTS.md)** — Real RTX 5070 12 GB `c16 + f3-frontier` validation (`12/12` needles @ 240K), `LCB-Hard20` effort sweep (`90%` `high`, `85%` `medium`), and Test-Time Scaling (`AIME Maj@3: 96.7%`, `LCB oracle pass@3: 95.0%`).
- **[docs/LOOPING_EFFORT_RESULTS.md](docs/LOOPING_EFFORT_RESULTS.md)** — Full overnight effort-gated latent looping campaign (`99`-config science sweep, `LoopBridge` off-policy lesson, `f4-loop` 88-KV engine, RTX 5080 vs 5090 scaling, `medium` vs `high` discovery).
- **[docs/C16_FRONTIER_RESULTS.md](docs/C16_FRONTIER_RESULTS.md)** — `SAM-in-Tree` (`+49.5%` overall / `+83.1%` edit), `draft_prefetch=1`, and Anchor-Pinned KV Tiering A/B on RTX 5080.
- **[docs/F3_FRONTIER_RESULTS.md](docs/F3_FRONTIER_RESULTS.md)** — `glimmer15-f3-frontier-sm120-v1` (TidalDecode-3L + XAttention prefill + `36/36` needles through `480K`).
- **[docs/UPSTREAM_PATCHES.md](docs/UPSTREAM_PATCHES.md)** — Full patch series registry (`b2` → `c17` + `f2/f3/f4` exports).
- **[docs/BENCHMARK_SPEC.md](docs/BENCHMARK_SPEC.md)** · **[docs/CLOUDRUN_GUIDE.md](docs/CLOUDRUN_GUIDE.md)** · **[docs/DRAFTER_OPT_LOG.md](docs/DRAFTER_OPT_LOG.md)**

## Local CPU Verification

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q
```
