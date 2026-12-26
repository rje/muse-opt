# muse-opt

**Run Meta's 30B dense Muse Glimmer 1.5 faster, longer, and on smaller consumer GPUs — with zero quality loss.**

> **New to LLM inference?** Read the plain-English visual guide at **[https://rje.github.io/muse-opt/](https://rje.github.io/muse-opt/)** (simple analogies, engine comparison charts, and 2-command setup).

`muse-opt` is an open optimization stack for Meta's `muse-inference` / ExecuTorch runtime and DFlash-2 speculative decoding, validated across **RTX 5090, RTX 5080 (16 GB), RTX 5070 (12 GB), RTX 4090 (24 GB), RTX 3090 (24 GB), and RTX 3060 (12 GB)**.

### Why you should care

- **Up to ~2× faster real coding-agent decode & long-context prefill** via `TidalDecode-3L` sparse global decode, pure-Triton `XAttention` prefill, `forward_tree_64`, `SAM-in-Tree`, and async double-buffered DMA staging (`draft_prefetch=1`).
- **`128K–480K` context with `100%` needle recall inside `<20 GB` VRAM** — `36/36` exact needles on RTX 5090, `18/18` on RTX 4090 (`19.7 GB`), and `18/18` on RTX 3090 (`19.5 GB`).
- **Fits a 30B dense model in `≤10 GB` VRAM on 12 GB GPUs** — real RTX 5070 12 GB reaches **`31.6 tok/s`** (balanced 128K), **`46.3 tok/s`** (headless 64K), and **`12/12` exact needles at `128K/240K`** inside `10.1 GB` VRAM via Anchor-Pinned Host KV Tiering.
- **Better accuracy for fewer tokens** — our effort sweep found `medium` beats `high` on both AIME 24+25 (`95.0%`, `1.77×` faster) and MATH-500 L5 (`95.8%`, `2.23×` faster), and simple test-time scaling reaches **`96.7%` AIME `Maj@3`** and **`100%` (`20/20`) `LCB-Hard20 fresh` CodeT `Best-of-3`**.

---

## Same-Host Engine Comparison (RTX 5090, 32 GB)

Honest head-to-head against **Basalt `v0.11.0`**, **`llama.cpp` `b13714`**, and **unmodified Meta `muse-inference`** ([full report](docs/ENGINE_COMPARISON_RESULTS.md)):

| Engine | Short / Reason | 32K Agent Wall | 240K / 480K Prefill | 480K Decode (t1–t3) | Peak VRAM (480K) |
|---|---|---|---|---|---|
| **Basalt `v0.11.0`** (`--kv int8`, NVFP4) | **`512` / `586 tok/s`** | **`11.4 s`** | `4,455` / `2,786 tok/s` | `63–133 tok/s` | **`20.6 GB`** |
| **`v1.3-frontier` (`f5 + c20`)** | `415` / `408 tok/s` *(`301` med)* | `17.0 s` *(`19.98 ms` vstep, `15.99` lin)* | **`6,157` / `4,518 tok/s`** | **`312–404 tok/s` (`2.4–6.4×` Basalt)** | `23.2 GB` *(`18/18` needles, `98%` GSM8K)* |
| **`v1.2-frontier` (`f4-v2 + c20`)** | `333` / `373 tok/s` *(`411` lin)* | `14.9 s` *(`430 tok/s`, `1,739` burst)* | `5,357–6,042` / `3,831–4,291 tok/s` | `245–385 tok/s` (`2.0–6.1×` Basalt) | `24.2 GB` *(`18/18` needles)* |
| **`v1.1-frontier` (`c18` / `c19`)** | `317–377` / `323–379 tok/s` | `14.1–16.5 s` *(`1,992` edit)* | **`6,468` / `4,543 tok/s`** | `195–205 tok/s` (`1.5–3.3×` Basalt) | `24.1 GB` *(`chunk=4096`)* |
| **`v1.0-frontier` (`c16`)** | `281` / `326 tok/s` | `25.2 s` | `4,702` / `3,354 tok/s` | `151–155 tok/s` | `21.0 GB` |
| **`llama.cpp` `b13714`** (`Q4_K`, `q4_1` KV) | `317` / `290 tok/s` | `39.0 s` | `2,208` / — `tok/s` | — | `19.0 GB` *(256K)* |
| **Meta stock `0.1.0rc7`** | `221` / `314 tok/s` | `51.4 s` | `3,768` / `2,423 tok/s` | `105–126 tok/s` | `25.6 GB` |

- **Short-to-32K on RTX 5090?** **Basalt** is still fastest (`512–586 tok/s`, `11.4s` 32K agent, built-in UI/Windows/vision); **`v1.2-frontier`** matches Basalt's cold TTFT (`54.1 ms` vs `54.8 ms`), reaches **`14.9s` (`430 tok/s` overall, `1,739 tok/s` burst)** on the 32K agent, and eliminates Python/IPC overhead (`itl_p50 == vstep`).
- **12–16 GB lossless 4-bit, RTX 4090/3090/3060, or 128K–480K throughput?** **This repo** wins decisively (`+38%` faster 240K prefill, `+62%` faster 480K prefill, **`2.4–6.4×` faster 480K decode** with **`18/18` (`100%`) needles** vs Basalt `v0.11.0`; runs in `≤10 GB` on RTX 5070 12 GB).
- **Apple Silicon, CPU, or AMD?** **`llama.cpp`** is the universal choice.

---

## Verified Results Across All 6 Consumer GPUs

All numbers below come directly from saved benchmark artifacts (no projections or estimates):

| GPU | Stack | Before → After (Headline Speed) | Long Context & Recall | Peak VRAM | Quality |
|---|---|---|---|---|---|
| **RTX 5090** (32 GB, `sm_120`) | `f5-frontier-sm120-v1` + `c20` (`tree=32`, `L=0`) | `short` **`415.4`**, `reason` **`408.2`**, `med_code` **`301.2 tok/s`** · 32K `vstep` **`19.98 ms`** (`lin16` **`15.99 ms`**) | **128K:** `277–456 tok/s` (`7,404` pref) · **240K:** **`349–508`** (`6,157` pref) · **480K:** **`312–404`** (`4,518` pref) · **`18/18` needles** | `23.2 GB` | **`GSM8K: 98.0%`** (`49/50`) · `AIME Maj@3: 96.7%` · `LCB CodeT@3: 100%` |
| **RTX 5080** (16 GB, `sm_120`) | `f3-frontier-sm120-v1` + `c16` (`18` MLPs, `SAM-in-Tree` + `DPF`) | 32K agent **`66.6 → 99.6 tok/s` (`+49.5%`)**, edit **`65.4 → 119.7 tok/s` (`+83.1%`)**, wall `70.7 → 50.6s` | **128K:** `36.7s / 97–125 tok/s` · **240K:** `95.1s / 75–94` · **480K (`24` MLPs):** `297s / 58–62` | `15.0 GB` | **`SWE-bench Verified 30: 73.3%`** (`22/30`, `88.0%` submitted) · `AIME med: 95.0%` · `MATH-500 L5 med: 95.8%` |
| **RTX 5070** (12 GB, `sm_120`) | `f3-frontier-sm120-v1` + `c16` (`144,72` ring, `40`/`38` MLPs) | `bal128k`: **`20.96 → 31.55 tok/s` (`+50.5%`)**, edit **`31.00` (`+62.7%`)** · `headless-64k`: **`46.31 tok/s` (`+74.8%`)** | **Tiered `128K/240K`:** `37.7–54.0 tok/s`, cached TTFT `1.44–2.46s`, **`12/12` needles** | **`9.8–10.4 GB`** | `5/5` parity content · `0` OOM/IMA |
| **RTX 4090** (24 GB, `sm_89`) | `f3-frontier-sm89-v1` + `c16` (`L=0`) | 32K agent **`172.1 → 236.3 tok/s` (`+37.3%`)**, edit **`218.9` (`+33.7%`)** · `short 263.3`, `reason 324.9 tok/s` | **128K:** `26.8s / 210–332 tok/s` · **240K:** `58.0s / 169–260` · **480K:** `151.1s / 180–275` · **`18/18` needles** | **`17.9–19.7 GB`** | `5/5` parity content · `0` OOM/errors |
| **RTX 3090** (24 GB, `sm_86`) | `f3-frontier-sm86-v1` + `c16` (`L=0`) | 32K agent `110.7 → 112.2 tok/s` · `short 182.0`, `reason 220.6`, `med_code 163.9 tok/s` | **128K:** `62.8s / 155–179 tok/s` · **240K:** `139.8s / 106–164` · **480K:** `374.7s / 108–132` · **`18/18` needles** | **`17.7–19.5 GB`** | `0` OOM/errors · `p4/p5` exact SHA-256 |
| **RTX 3060** (12 GB, `sm_86`) | `d1-sm86-v7` + `c11` (`134,68` ring, `36`/`32`/`30` MLPs) | `bal128k`: **`36.2 tok/s` edit**, `7.8 GiB` RSS · `fast-64k`: **`19.2 tok/s` agent** · `headless-64k`: **`42.0 tok/s` edit** | `ctx ≤ 131K` *(now `f3-frontier-sm86-v1` compatible via `--tiered-256k`)* | **`9.7–10.8 GB`** | `GSM8K 98.0%` *(model)* |

---

## Which Settings Should I Actually Use?

We benchmarked `reasoning_effort`, zero-shot latent looping, and test-time scaling across our frozen suites. **Keep `L=0` default** — zero-shot looping works cleanly in systems terms (`+10.2%` vstep for `+23%` depth on RTX 5080), but hurt accuracy without on-policy training ([docs/LOOPING_EFFORT_RESULTS.md](docs/LOOPING_EFFORT_RESULTS.md)).

| Workload | Benchmark | Recommended Setting | Verified Score | Why |
|---|---|---|---|---|
| **Math (fast & best)** | AIME 2024+2025 (`n=60`, `16K`) | **`medium`, `L=0`, `temp=0.0`** | **`57/60` (`95.0%`)** | Beats `high` (`56/60`) in **46% fewer tokens (`1.77×` faster)** |
| **Math (max accuracy)** | AIME 2024+2025 (`n=60`, `16K`) | **`medium`, `Maj@3` (`temp=0.6`)** | **`58/60` (`96.7%`)** | `58/59` (`98.3%`) on non-truncated problems |
| **Competition Math** | MATH-500 L5 (`n=48`, `8K`) | **`medium`, `L=0`, `temp=0.0`** | **`46/48` (`95.8%`)** | Beats `high` (`45/48`) in **51% fewer tokens (`2.23×` faster)** |
| **Competitive Coding** | LCB-Hard20 fresh (`n=20`, `32K`, Docker) | **`high`, `L=0`, `temp=0.0`** *(or `medium`)* | **`18/20` (`90.0%`)** | Crushes `xhigh` (`13/20`); `medium` hits **`17/20` (`85.0%`) in `2.69×` fewer tokens** |
| **Coding (max accuracy)** | LCB-Hard20 fresh (`n=20`, `32K`, Docker) | **`medium`, `CodeT Best-of-3` (`temp=0.6`)** | **`20/20` (`100.0%`)** | Cross-candidate consensus on public + synthetic inputs (`0` private leakage) |
| **Agentic Coding** | SWE-bench Verified (`n=30`, `16K`/turn) | **`xhigh`, `L=0`** | **`22/30` (`73.3%`)** | `22/25 = 88.0%` on submitted patches; `129.0s/task` on local RTX 5080 |

---

## Quickstart (Out of the Box)

Pre-compiled weights (`sm120/`, `sm89/`, `sm86/`) are hosted on HuggingFace at **[rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA](https://huggingface.co/rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA)** (Apache-2.0) and runtime binaries (`c20`, `GLIBC_2.34`) on **[GitHub Releases `v1.2-frontier`](https://github.com/rje/muse-opt/releases/tag/v1.2-frontier)**.

```bash
git clone https://github.com/rje/muse-opt.git && cd muse-opt
bash scripts/install.sh
```

`install.sh` auto-detects your GPU architecture, downloads **only** the matching folder (`sm120/`, `sm89/`, or `sm86/`) + runtime binaries into `${GLIMMER_OPT_HOME:-~/.cache/glimmer-opt}`, and verifies SHA-256 checksums. Then launch the script matching your GPU VRAM (`http://127.0.0.1:8000/v1`):

### 24–32 GB GPUs (RTX 5090 / RTX 4090 / RTX 3090 — 100% VRAM resident)

```bash
bash scripts/serve_local_24gb.sh --context 262144        # up to --context 524288 (--sam-63 opt-in)
```

### 16 GB GPUs (RTX 5080, PCIe Gen5 x16)

```bash
bash scripts/serve_local_5080.sh --profile balanced-256k # default: 18 MLPs, tree=64, SAM-in-Tree, DPF=1
bash scripts/serve_local_5080.sh --profile deep-512k     # 24 MLPs, 480K context
```

### 12 GB GPUs (`≤10 GB` VRAM target — RTX 5070 / RTX 3060)

```bash
bash scripts/serve_local_12gb.sh --profile balanced-128k             # RTX 5070: 31.6 tok/s @ 10.0 GB
bash scripts/serve_local_12gb.sh --profile headless-64k              # RTX 5070: 46.3 tok/s @ 10.4 GB
bash scripts/serve_local_12gb.sh --profile deep-256k --tiered-256k   # 12/12 needles @ 240K in 10.1 GB
```

### Build Worker From Source (CPU-only Docker, `GLIBC_2.34`)

```bash
bash scripts/build_worker_local.sh --patcher scripts/patch_executorch_c20.py
```

---

## Documentation Index

- **[docs/ENGINE_COMPARISON_RESULTS.md](docs/ENGINE_COMPARISON_RESULTS.md)** — Same-host RTX 5090 shootout: Basalt `v0.11.0`, `llama.cpp` `b13714`, Meta stock `muse-inference`, and `c16`.
- **[docs/FRONTIER_4090_3090_AND_CODET_RESULTS.md](docs/FRONTIER_4090_3090_AND_CODET_RESULTS.md)** — RTX 4090 (`sm_89`) & RTX 3090 (`sm_86`) `f3-frontier + c16` (`18/18` needles each through `480K`) + CodeT consensus reranking (`20/20 = 100%`).
- **[docs/FRONTIER_12GB_AND_TTS_RESULTS.md](docs/FRONTIER_12GB_AND_TTS_RESULTS.md)** — Real RTX 5070 12 GB validation (`12/12` needles @ 240K in `10.1 GB`), `LCB-Hard20` effort sweep, and `Maj@3` / `Best-of-3` TTS.
- **[docs/LOOPING_EFFORT_RESULTS.md](docs/LOOPING_EFFORT_RESULTS.md)** — Overnight effort-gated latent looping campaign (`f4-loop` + `c17`, `medium` vs `high` discovery, why `L=0` stays default).
- **[docs/C16_FRONTIER_RESULTS.md](docs/C16_FRONTIER_RESULTS.md)** — `SAM-in-Tree` (`+49.5%` / `+83.1%` edit) and `draft_prefetch=1` on RTX 5080.
- **[docs/F3_FRONTIER_RESULTS.md](docs/F3_FRONTIER_RESULTS.md)** — `TidalDecode-3L` + pure-Triton `XAttention` prefill + `36/36` needles on RTX 5090.
- **[docs/UPSTREAM_PATCHES.md](docs/UPSTREAM_PATCHES.md)** — Complete patch registry and 4-PR upstream split.
- **[docs/RELEASE_GUIDE.md](docs/RELEASE_GUIDE.md)** — Release artifacts, checksum checklist, and publishing steps.

## Local CPU Verification

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q
```
