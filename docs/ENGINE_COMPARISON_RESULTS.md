# Same-Host 4-Engine Comparison on RTX 5090 (`sm_120`, 32 GB)

**Date:** 2026-12-26  
**Goal:** Honest, reproducible head-to-head comparison of our optimized ExecuTorch CUDA build (`opt_et`, installed via public `scripts/install.sh`) against **Basalt `v0.11.0`**, **`llama.cpp` `b13714`**, and **unmodified Meta `muse-inference` (`0.1.0rc7`)** on the same workloads (`temperature=0.0`, `reasoning_effort=low` for needle recall).

---

## 1. Engines & Exact Versions / Flags

| Engine | Version | Model Artifact | Exact Serving Flags |
|---|---|---|---|
| **Basalt** (`basalt`) | `v0.11.0 (14a54d7236)` | `jesdga/Muse-Glimmer-1.5-Basalt` (`Muse-Glimmer-1.5-30B-NVFP4.basalt`, `19.3 GB`) | `bin/basalt serve ... --kv int8 --spec 16 --max-context 262144` (`--kv nvfp4 --max-context 524288` for `480K`) |
| **Optimized ExecuTorch** (`opt_et`) | `workers/c16` (`v1.0-frontier`) | `rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA` `sm120/` (NVFP4 + `TidalDecode-3L` + `XAttention` + `tree=64` + `SAM-in-Tree`) | `bash scripts/serve_local_24gb.sh --context 262144` (`524288` for `480K`) |
| **Stock `muse-inference`** (`stock_et`) | `0.1.0rc7` | `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` `cuda-nvfp4-text` (unmodified) | `serve_muse.py --dflash --context 262144 --concurrency 1 --prefix-cache-entries 0` (`524288` for `480K`) |
| **`llama.cpp`** (`llamacpp`) | `b13714-cuda-13.5` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`Q4_K` + DFlash-2 `Q4_K`) | `llama-server -m ... --model-draft ... --spec-type draft-dflash --spec-draft-n-max 15 -ngl 999 -ngld 999 -fa on -ctk q4_1 -ctv q4_1 -c 262144` |

*(Two clean same-host RTX 5090 runs were executed: `vast_5090_engine_comparison_v2` comparing `opt_et` vs `stock_et` vs `llama.cpp` on NJ RTX 5090; `vast_5090_basalt_vs_opt` comparing `opt_et` vs `basalt v0.11.0` on BC RTX 5090 with `libcublas-13-2` installed. `opt_et` matched within ~4% across both hosts.)*

---

## 2. Short & `32K → 40K` Coding-Agent Results

| Metric | **Basalt `v0.11.0`** *(BC)* | **`opt_et` (`c16`)** *(BC / NJ)* | **`stock_et`** *(NJ)* | **`llama.cpp` `b13714`** *(NJ)* |
|---|---|---|---|---|
| `short_cold` (`tok/s` / TTFT) | **`512.2`** / `54.8 ms` | `281.5` / `71.1 ms` *(NJ: `261.0`)* | `221.0` / `63.5 ms` | `316.7` / `92.4 ms` |
| `reasoning_cold` (`tok/s` / TTFT) | **`585.6`** / `55.0 ms` | `326.5` / `78.6 ms` *(NJ: `304.4`)* | `314.4` / `66.5 ms` | `290.4` / `94.6 ms` |
| `med_code` (`tok/s` / TTFT) | **`351.2`** / `234.0 ms` | `208.1` / `377.2 ms` *(NJ: `219.4`)* | `184.0` / `320.3 ms` | `221.7` / `975.5 ms` |
| **`32K` agent wall time (6 turns)** | **`11.35s`** | `25.22s` *(NJ: `29.06s`)* | `51.44s` *(0% cache hit)* | `39.02s` |
| `32K` agent overall / edit `tok/s` | **`566.9` / `1,249.2`** | `219.2` / `226.4` *(NJ: `181.0` / `178.5`)* | `192.5` / `192.7` | `158.5` / `142.1` |
| `32K` cold TTFT / cached TTFT | **`3.08s` / `0.27s`** | `4.64s` / `0.51s` *(NJ: `4.76s` / `0.49s`)* | `4.38s` / `5.40s` | `9.86s` / `0.85s` |
| `32K` peak VRAM | **`18.9 GB`** | `19.6 GB` | `22.5 GB` | `19.0 GB` |

*(Note: in an earlier Ireland RTX 5090 run with `f16/f16` KV, `llama.cpp` scored `26.52s` wall time and `303.3 / 400.9 tok/s` decode, still with `9.47s` cold TTFT vs `opt_et`'s `4.57s`.)*

---

## 3. Long-Context Prefill, Decode & Needle Recall (`128K` → `240K` → `480K`)

| Tier / Metric | **Basalt `v0.11.0`** *(BC)* | **`opt_et` (`c16`)** *(BC / NJ)* | **`stock_et`** *(NJ)* | **`llama.cpp` `b13714`** *(NJ, `q4_1`)* |
|---|---|---|---|---|
| **`128K` cold TTFT / prefill** | **`19.90s` (`6,439 tok/s`)** | `22.15s` (`5,787 tok/s`) *(NJ: `22.68s`)* | `25.22s` (`5,081 tok/s`) | `47.60s` (`2,693 tok/s`) |
| `128K` decode (`t1 / t2 / t3` `tok/s`) | `510 / 208 / 356` | `284 / 265 / 239` *(NJ: `269 / 259 / 238`)* | `406 / 245 / 240` | `249 / 252 / 164` |
| `128K` cached TTFT / needles | **`0.22–0.30s`** · **`6/6`** | `0.62–0.66s` · **`6/6`** | `0.58s` · **`6/6`** | `0.72–0.74s` · **`6/6`** |
| **`240K` cold TTFT / prefill** | `53.91s` (`4,455 tok/s`) | **`51.07s` (`4,702 tok/s`)** *(NJ: `52.11s`)* | `63.74s` (`3,768 tok/s`) | `108.75s` (`2,208 tok/s`) |
| `240K` decode (`t1 / t2 / t3` `tok/s`) | `357 / 144 / 130` | **`274 / 224 / 233`** *(NJ: `275 / 221 / 233`)* | `222 / 164 / 181` | `288 / 222 / 239` |
| `240K` cached TTFT / needles | **`0.34–0.42s`** · **`6/6`** | `1.01–1.06s` · **`6/6`** | `0.95–1.05s` · **`6/6`** | `0.94–1.01s` · **`6/6`** |
| **`480K` cold TTFT / prefill** | `172.38s` (`2,786 tok/s`) | **`143.19s` (`3,354 tok/s`, `+20.4%`)** *(NJ: `145.9s`)* | `198.16s` (`2,423 tok/s`) | — *(262K max tested)* |
| **`480K` decode (`t1 / t2 / t3` `tok/s`)** | `133 / 83 / 63` | **`151 / 153 / 155` (`1.84–2.47×` t2–t3!)** | `105 / 116 / 126` | — |
| `480K` cached TTFT / needles | **`0.61–0.86s`** · **`6/6`** | `2.03s` · **`5/6`*** | `1.86–1.90s` · **`6/6`** | — |
| **Peak VRAM (`256K` / `480K`)** | `20.2 GB` / **`20.6 GB`** | `20.3 GB` / `21.0 GB` | `24.0 GB` / `25.6 GB` | **`19.0 GB`** / — |

\* *Honest precision note:* On both `480K` comparison runs, `opt_et` got `5/6` exact needles (`early_grpc_port` returned `27000` instead of `27046` on turn 1 under sparse `XAttention` prefill; `mid_retry_backoff_ms`, `late_schema_magic_token`, and turns 2–3 were exact). Earlier `480K` runs on 5090/4090/3090 scored `6/6`. Dense engines (`basalt`, `stock_et`) scored `6/6` on `480K`.

---

## 4. Honest Takeaways — Which Engine Should You Pick?

- **Pick Basalt `v0.11.0`** if you own a **Blackwell GPU with ≥24 GB VRAM (RTX 5090 / PRO 6000)** and mostly work at **short-to-128K context**. Basalt is simply the fastest engine there (**`512–586 tok/s`** short, **`11.35s`** 32K coding agent, **`1,249 tok/s`** edits), and also ships a web UI, Windows/Arm64 builds, vision/video, multi-user batching, and smaller STQ quants.
- **Pick `opt_et` (this repo)** if you want:
  - **Lossless 4-bit Muse Glimmer 1.5 on 12–16 GB GPUs** (RTX 5070 in `≤10 GB` VRAM, RTX 5080 in `15 GB` VRAM, RTX 3060 in `≤10 GB` VRAM) without dropping to 2–3 bpw quants.
  - **RTX 4090 (`sm_89`) / RTX 3090 (`sm_86`)** native optimized support (`236 tok/s` 32K agent on 4090, `18/18` needles through `480K` inside `<19.7 GB`).
  - **Ultra-long (`240K–480K`) context throughput** on RTX 5090 (`+20.4%` faster prefill and **`1.8–2.5×` faster sustained decode** at `480K` than Basalt's dense attention — and `36%` faster prefill + `4.2 GB` lower VRAM than Meta's stock `muse-inference`).
  - **Turnkey accuracy recipes** (`medium` effort beats `high` on math in half the time; `AIME Maj@3: 96.7%`, `LCB-Hard20 CodeT@3: 100%`).
- **Pick `llama.cpp`** if you run on **Apple Silicon, CPU, AMD/Intel GPUs**, or want the broadest GGUF model ecosystem (it achieved the lowest `256K` VRAM at `19.0 GB`, though `2.1×` slower cold prefill than `opt_et`).

---

## 5. `v1.1-frontier` (`workers/c18` & `workers/c19`) Follow-Up on RTX 5090

After diagnosing the `v1.0-frontier` (`c16`) gap against Basalt `v0.11.0`, we fixed three root causes without touching the model weights or rewriting the HTTP server:
1. **Per-step text coalescing (`MUSE_OPT_COALESCE_TEXT=1` in `c18`):** Eliminated `~1.0–2.4 ms/token` Python/IPC/SSE overhead (bringing client `itl_p50_ms == verify_step_ms_p50` to `0.01 ms`, `~99%` efficiency) and fixed `worker token mailbox overflow` during 31-token SAM bursts. Host/Python overhead is now `~0.0–0.1 ms/step`, so a Rust/C++ HTTP server rewrite is unnecessary for speed.
2. **VRAM-aware prefill chunking (`4096` on 32 GB RTX 5090, `2048` on 24 GB):** Replaced the leftover `512` cap copied from the 16 GB RTX 5080 launcher.
3. **Frontier-gated tree (`TREE_MAX_FRONTIER=2048`) + Hybrid `SAM-31` preempt (`SAM_PREEMPT_LEN=8`):** Uses `forward_tree_64` at `≤2K` context and switches to linear `M=16` (`16.6 ms/step`) above `2K`, while skipping `draft_forward` on `SAM-31` hits (`forward_32`, **`1,901–1,992 tok/s`** on code-edit turns).
4. **`workers/c19` dual-shape CUDA graphs + CPU greedy draft sample (`5/5` exact SHA-256 parity vs `c18`):** Adds `MUSE_OPT_CPU_DRAFT_SAMPLE=1`, `MUSE_OPT_DRAFT_GRAPH_32=1` (`s2=[48]` `alt` slot), and `MUSE_OPT_GRAPH_VERIFIER=1` (`dflash_verify_argmax` / `dflash_verify_gumbel`), plus opt-in `--sam-63` (64-token linear causal chain on `forward_tree_64`, **`1.91×`** faster on verbatim code edit `p5_edit_repeat`: `0.810s → 0.425s`).

| Metric (RTX 5090, 32 GB) | **Basalt `v0.11.0`** *(BC)* | **`opt_et v1.0` (`c16`)** *(BC)* | **`opt_et v1.1` (`c18` `gated2k`)** *(ES)* | **`opt_et v1.1` (`c19` `fast_draft`)** *(RS)* |
|---|---|---|---|---|
| `short_cold` / `reasoning_cold` (`tok/s`) | **`512.2` / `585.6`** | `281.5` / `326.5` | `256.2` / `364.5` *(`tree64`: `377/379`)* | `317.2` / `323.1` *(`sam63`: `322/392`)* |
| `med_code` (`tok/s` / TTFT) | **`351.2`** / `234 ms` | `208.1` / `377 ms` | **`318.7`** / `310 ms` | `212.8` / `259 ms` *(`vstep 15.39 ms`)* |
| **`32K` agent wall time (6 turns)** | **`11.35s`** | `25.22s` | **`14.13s`** (`468.1 tok/s`, T5 **`1,991.8`**) | **`16.49s`** (`337.1 tok/s`, T3 **`1,900.6`**) |
| `32K` cold TTFT / cached TTFT | **`3.08s` / `0.27s`** | `4.64s` / `0.51s` | `3.57s` / `0.43s` | `3.28s` / **`0.29s`** |
| **`128K` cold TTFT / prefill** | `19.90s` (`6,439 tok/s`) | `22.15s` (`5,787 tok/s`) | `16.53s` (`7,752 tok/s`) | **`15.95s` (`8,032 tok/s`, `+24.8%` vs Basalt)** |
| `128K` decode / cached TTFT | `208–510` / **`0.22–0.30s`** | `239–284` / `0.62–0.66s` | `330–381` / `0.58–0.65s` | **`341–394`** / `0.35–0.36s` (**`6/6`**) |
| **`240K` cold TTFT / prefill** | `53.91s` (`4,455 tok/s`) | `51.07s` (`4,702 tok/s`) | `37.89s` (`6,338 tok/s`) | **`37.13s` (`6,468 tok/s`, `+45.2%` vs Basalt)** |
| `240K` decode / cached TTFT | `130–357` / **`0.34–0.42s`** | `224–274` / `1.01–1.06s` | `216–359` / `0.97–1.08s` | **`218–394`** / `0.55–0.62s` (**`6/6`**) |
| **`480K` cold TTFT / prefill** | `172.38s` (`2,786 tok/s`) | `143.19s` (`3,354 tok/s`) | `106.83s` (`4,495 tok/s`) | **`105.70s` (`4,543 tok/s`, `+63.1%` vs Basalt)** |
| **`480K` decode (`t1 / t2 / t3`)** | `133 / 83 / 63` | `151 / 153 / 155` | `193 / 195 / 196` | **`195 / 201 / 205` (`1.5–3.3×` Basalt)** |
| `480K` cached TTFT / needles | **`0.61–0.86s`** · **`6/6`** | `2.03s` · `5/6`* | `1.94–1.95s` · `5/6`* | `1.00–1.08s` · `5/6`* |
| **Peak VRAM (`256K` / `480K`)** | `20.2 / 20.6 GB` | `20.3 / 21.0 GB` | `23.4 / 24.1 GB` | `23.4 / 24.1 GB` *(`chunk=4096`)* |

**C++ phase timing floor (`MUSE_OPT_STEP_TIMING=1` at `32K–40K`):**
- `c18_equiv` vs `c19_fast_draft` steady-state linear `M=16`: `draft_forward` `~2.7–2.9 ms` + `forward_16` `~13.7–14.0 ms` + `commit` `0.02 ms` = **`16.62 ms/step`** (`0.00 ms` host/IPC gap).
- Because `dflash2_sample` and `dflash_verify_argmax` are already hidden behind `MUSE_OPT_ASYNC_GRAPH_EXEC=1`, the remaining short/32K gap vs Basalt is 100% inside the GPU kernels (ExecuTorch AOTInductor `.pte` vs Basalt's custom fused NVFP4/MoE kernels).

---

## 6. `v1.2-frontier` (`glimmer15-f4-frontier-sm120-v2` + `workers/c20`) Blackwell Kernel & 480K Upgrade

Following `v1.1-frontier`, a cold-L2 RTX 5090 roofline microbenchmark (`exp-5090-f4-roofline`, `$0.16`) identified six Blackwell (`sm_120`) and sparse-attention bottlenecks inside the `.pte` kernels — zero weight changes required:
1. **1-pass fused SwiGLU → NVFP4 quant:** `down_proj` (`fc2`) carries calibrated static FP32 `act_per_tensor_scale`, eliminating 52 `_fused_activation` kernel launches (`q_eq=1.0, s_eq=1.0`, `-215 µs/step`).
2. **Tuned `gate_up` `M=32` (`BM=16, bn128, bk256, sk1, w4, s2`):** `159.7 → 106.5 µs` (`1,404 GB/s`, `-2.77 ms/step`).
3. **Clamped-FP16 native `cvt.rn.f16x2.e2m1x2` (`cos=0.999994`):** `qkv` `43.0 → 36.9 µs` (`M=32`: `65.5 → 49.2 µs`), `o_proj` `26.6 → 24.6 µs` (`M=32`: `34.8 → 28.7 µs`).
4. **Built-in `nvfp4_mxfp8` `lm_head` (`cos=1.00000`):** `594 → 528.4 µs` (`M=16`, `1,436 GB/s`), `1,103.8 → 550.9 µs` (`M=32`, `2.0×`).
5. **Upgraded `TidalDecode-3L` & vectorized `XAttention`:** `_tidal_select` `309 → 41 µs` (`7.55×`, `TOP_B=192`, `recall=1.0`), `_xattn_select` `1,200 → 53.3 µs` (`22.54×`, `recall=0.9979`), anchor SDPA `ns8_mt0 5,340 → ns64_all 2,157 µs` (`2.48×`, scores all `m_tiles`).
6. **Parallel sliding-window split-K in `sdpa_varlen_tree` (`f4-v2`):** In `f4-v1`, `sdpa_varlen_tree` had `num_splits = 1 if window > 0` (`16` CTAs on `170` SMs = `9.4%` GPU utilization across all 39 sliding-window layers), making `tree=32` `7 ms` slower than linear `M=16` past `2K`. Setting `num_splits = (8 if M <= 32 else 4) if window > 0 else 8` cut `tree=32` `avg_verify` (`19.51 ms` at cycle 1150 → `16.61 ms` at cycle 950) and lifted `med_code` **`175.5 → 250.6 tok/s` (`+42.8%`)**. Paired with `workers/c20` (`MUSE_OPT_SAM_PREEMPT_LEN=6` honored on both `SAM-in-Tree` and linear fallback).

| Metric (RTX 5090, 32 GB) | **Basalt `v0.11.0`** *(BC)* | **`opt_et v1.1` (`f3 + c19`)** *(RS / ES)* | **`opt_et v1.2` (`f4-v1 + c19` `lin16`)** *(ES)* | **`opt_et v1.2` (`f4-v2 + c20` `tree32`)** *(CA)* |
|---|---|---|---|---|
| `short_cold` (`tok/s` / TTFT) | **`512.2`** / `54.8 ms` | `317.2` *(ES: `287.6`)* / `59.1 ms` | `244.5` / **`54.1 ms`** *(`14.88 ms`)* | **`332.6`** / `56.3 ms` *(`lin16`: `54.1 ms`)* |
| `reasoning_cold` (`tok/s` / TTFT) | **`585.6`** / `55.0 ms` | `323.1` *(ES: `377.3`)* / `60.8 ms` | **`410.7`** / **`54.4 ms`** *(`14.92 ms`)* | `372.5` / `60.6 ms` *(`lin16`: `360.7`)* |
| `med_code` (`tok/s` / TTFT) | **`351.2`** / `234 ms` | `212.8` *(ES: `205.8`)* / `273 ms` | `241.1` / `279 ms` *(`15.35 ms`)* | **`250.6`** / `321 ms` *(`+42.8%` vs `f4-v1` `tree32`)* |
| **`32K` agent wall time (6 turns)** | **`11.35s`** | `16.49s` *(ES: `21.53s`)* | `16.26s` (`350.8 tok/s`, T4 `1,210`) | **`14.87s` (`430.1 tok/s`, T2/T4 `1,739`/`1,722`)** |
| **`128K` cold TTFT / prefill** | `19.90s` (`6,439 tok/s`) | **`15.95s` (`8,032 tok/s`)** | `17.19s` (`7,457 tok/s`) | `19.41s` (`6,603 tok/s`) |
| `128K` decode (`t1 / t2 / t3`) · needles | `510 / 208 / 356` · `6/6` | `341–394` · `6/6` | **`442 / 324 / 407`** *(`17.28 ms`)* · **`6/6`** | `390 / 356 / 393` *(`17.61 ms`)* · **`6/6`** |
| **`240K` cold TTFT / prefill** | `53.91s` (`4,455 tok/s`) | **`37.13s` (`6,468 tok/s`)** | `39.75s` (`6,042 tok/s`) | `44.83s` (`5,357 tok/s`) |
| `240K` decode (`t1 / t2 / t3`) · needles | `357 / 144 / 130` · `6/6` | `218–394` · `6/6` | `400 / 392 / 422` *(`18.87 ms`)* · **`6/6`** | **`411 / 311 / 479`** *(`19.15 ms`)* · **`6/6`** |
| **`480K` cold TTFT / prefill** | `172.38s` (`2,786 tok/s`) | **`105.70s` (`4,543 tok/s`)** | `111.92s` (`4,291 tok/s`) | `125.35s` (`3,831 tok/s`) |
| **`480K` decode (`t1 / t2 / t3`)** | `133 / 83 / 63` | `195 / 201 / 205` | **`270 / 370 / 385`** *(`22.27 ms`, **`2.0–6.1×`**)* | **`300 / 245 / 245`** *(`22.65 ms`, **`2.3–3.9×`**)* |
| `480K` cached TTFT · needles | **`0.61–0.86s`** · `6/6` | `1.00–1.08s` · `5/6`* | **`0.87–0.98s`** · **`6/6`** | `1.03–1.13s` · **`6/6`** |
| **Quality (`GSM8K n=50`)** | — | — | `96.0%` (`48/50`) | **`98.0%` (`49/50`)**, `5/5` content parity |

---

## 7. `v1.3-frontier` (`glimmer15-f5-frontier-sm120-v1` + `workers/c20`) Exact-Shape Kernel Upgrade

Based on `nsys` profiling of `v1.2-frontier` (`exp-5090-v12-nsys`) and exact-shape RTX 5080 microbenchmarking (`bench_f5_exact_shapes_sm120.py`, `D=128, H_q=32, H_kv=2, lm_head N=201088`), `v1.3-frontier` ships four verified upgrades (keeping `workers/c20` unchanged and excluding dynamic-W4A4 draft `gate_up` because `cos=0.99095 < 0.992`):

1. **Bit-exact fused PTX NVFP4 KV decode (`quant_kv.py`):** `cvt.rn.f16x2.e2m1x2` + `mul.rn.f16x2` + `cvt.rn.bf16.f16` keeping `tl.reduce(q[:, :, None], 2, _first)` (`0` value / `0` bit diffs across `256 × 127` byte/scale pairs and inside `D=128` SDPA; gated on `sm >= 10`).
2. **High-occupancy `SUB_M=8` `_sdpa_varlen_tree_merge_kernel` (`sdpa_varlen.py`):** `1.62–2.29×` faster on `D=128` microbench, **`2.16×`** faster in live RTX 5090 `nsys` (`7.26 → 3.36 µs`, `max_abs=0.0`).
3. **`TidalDecode-3L` & sliding-window split/stage tuning (`sdpa_varlen.py`):** `num_splits=64` on anchor layers (`M <= 32`, `num_warps=4` — `45%` faster than `nw=8` on `D=128`), `num_splits=32` (`M <= 16`) / `16` (`M >= 32`) on sparse layers, and `num_stages=3` on sliding-window BF16 `sdpa_varlen_tree`.
4. **Folded scale multiply + pinned `split_k=1` on `nvfp4_mxfp8` `lm_head` (`nvfp4_mxfp8.py`, `nvfp4_dispatch.py`):** `mult = c * (p * 0.5)` (`max_abs=0.0`, `cos=1.0000000`, `1.27–1.32×` at `M=32`, `1.06×` at `M=16`).

### RTX 5090 (`exp-5090-f5-val`, `$0.38`) vs `v1.2-frontier` (`exp-5090-f4v2-val`)

| Metric (RTX 5090, `workers/c20`) | `v1.2-frontier` (`f4-v2`) | **`v1.3-frontier` (`f5`)** | Delta |
|---|---:|---:|---:|
| `short_cold` (`tree=32`) | `332.6 tok/s` / `18.83 ms` | **`415.4 tok/s` / `18.03 ms`** | **`+24.9%` / `-4.2% vstep`** |
| `reasoning_cold` (`tree=32`) | `372.5 tok/s` / `18.97 ms` | **`408.2 tok/s` / `18.11 ms`** | **`+9.6%` / `-4.5% vstep`** |
| `med_code` (`tree=32`) | `250.6 tok/s` / `20.08 ms` / `321 ms` | **`301.2 tok/s` / `19.10 ms` / `300 ms`** | **`+20.2%` / `-4.9% vstep`** |
| `agent_32k` `vstep` (`tree=32` / `lin16`) | `21.35 ms` / `16.87 ms` | **`19.98 ms` / `15.99 ms`** | **`-6.4%` / `-5.2% vstep`** |
| `128K` prefill / `vstep` | `6,603 tok/s` / `17.61–18.21 ms` | **`7,404 tok/s` / `16.90–17.00 ms`** | **`+12.1%` / `-6.6% vstep`** |
| `240K` prefill / decode / `vstep` | `5,357 tok/s` / `311–479` / `19.15–19.92 ms` | **`6,157 tok/s` / `349–508` / `17.21–18.16 ms`** | **`+14.9%` / `-9.0% vstep`** |
| **`480K` prefill / decode / `vstep`** | `3,831 tok/s` / `245–300` / `22.65–23.40 ms` | **`4,518 tok/s` / `312–404` / `19.94–20.25 ms`** | **`+17.9%` pref / `+35.0%` dec / `-13.5% vstep`** |
| Needles (`128K/240K/480K`) / `GSM8K n=50` | `18/18` / `98.0%` (`49/50`) | **`18/18` / `98.0%` (`49/50`)** | Exact parity (`5/5` content) |

*(In the fixed append-only `480K` `nsys` capture — `cached_tokens = 491,658 / 491,704`, GPU `97.34%` busy — `_sdpa_varlen_tidal_split_kernel` averaged `4.53 ms/step` total across all 13 global layers (`39.2 µs` median sparse), `_sdpa_varlen_tree_merge_kernel` dropped to `12.4 µs` median (`0.9%`), and `_tidal_select_topb_kernel` was `63.8 µs` median (`0.8%`). On `5090_f5_tree32_med`, `_sdpa_varlen_tidal_split_kernel` dropped from `46.6 → 28.7 µs` (`1.62×`) and `_sdpa_varlen_tree_merge_kernel` from `7.26 → 3.36 µs` (`2.16×`).)*

### Local RTX 5080 (16 GB, PCIe Gen5 x16) Validation (`$0`)

- `18mlp` (`tree=32`, default): `32K` `vstep=74.88 ms`, `128K` `vstep=76.02–76.87 ms`, **`6/6` needles**, **`0` `kv_fb` / `0` `alloc_fb` / `0` OOM**, `15,530 MiB` peak VRAM.
- `16mlp` (`tree=32`, speed probe): `32K` `vstep=66.90 ms` (`-10.7%`), `128K` `69.07–70.62 ms` (`6/6`), `240K` `83.15–83.98 ms` (`6/6`), `221` `kv_fb` fallbacks starting at `129,045` tokens (`240K` cold prefill `180s`). `18mlp` remains the `balanced-256k` default on RTX 5080 because it is ~94% PCIe wire-bound (`70.0 ms` floor).
| **Peak VRAM (`32K` / `480K`)** | `18.9 / 20.6 GB` | `23.0 / 24.1 GB` | `23.0 / 24.2 GB` | `23.0 / 24.2 GB` |

*(Host note: CA ran ~0.7–1.0 ms slower raw clocks than ES, explaining the slight prefill/480K vstep delta between `f4-v1` and `f4-v2`. Both achieved `18/18 = 100%` exact needles across `128K / 240K / 480K`, resolving `f3`'s Turn-1 `5/6` miss at `480K`.)*

---

## 8. `v2.0.1` Same-Host RTX 5090 HTTP Shootout: `smiddy v2.0.1` vs Basalt `v0.12.0`

**Date:** 2026-12-29  
**Host:** Same-host RTX 5090 (`32 GB`, `400W` power-capped host, driver `610.57.04`, Ubuntu 24.04) — both engines ran back-to-back on the exact same GPU using the identical HTTP benchmark suite (`bench_muse.py`, `bench_coding_agent.py`, `bench_256k_agent.py`, `temperature=0.0`, default `K8V4` for `smiddy v2.0.1` vs `Basalt v0.12.0 (09a63c2896)` with `--kv int8` @ 256K and `--kv nvfp4` @ 480K). Artifacts: `/mnt/data/smiddy/runs/shootout_v201_5090_full`.

### `32K` 6-Turn Coding Agent

| Metric | **`smiddy v2.0.1`** (`K8V4`) | **Basalt `v0.12.0`** (`int8`) | Lead |
|---|---:|---:|---:|
| **Total wall time (6 turns)** | **`8.62s`** (`3,968 tok`) | `14.96s` (`3,862 tok`) | **`1.74×` faster** |
| **Overall decode** | **`950.4 tok/s`** | `342.1 tok/s` | **`2.78×` faster** |
| **Code-edit turns** | **`1,985.5 tok/s`** | `291.8 tok/s` | **`6.80×` faster** |
| Cached-turn TTFT (p50) | `247.9 ms` | **`240.8 ms`** | Tied |
| **Verify step (p50)** | **`14.88 ms`** | `16.28 ms` | **`smiddy` faster** |
| **Peak VRAM** | **`18.35 GB`** (`17,496 MiB`) | `19.61 GB` (`18,702 MiB`) | **`-1.26 GB`** |

*(The `v2.0.1` `cached_prompt_len` fix eliminates spurious synchronous host-RAM KV snapshots on same-thread reasoning-strip turns, dropping cached-turn TTFT from `543 ms` to `247.9 ms`. Separate 2-thread `4.2K` switch check `ram_kv_switch.json` verified `4,212/4,221` cached tokens restored from host RAM in `107.5 ms` vs `886.1 ms` cold — **`8.2×`**.)*

### Long-Context Prefill, Sustained Decode & 18 Code-Haystack Needles (`128K` → `240K` → `480K`)

| Tier / Metric | **`smiddy v2.0.1`** (`K8V4`) | **Basalt `v0.12.0`** (`int8` / `nvfp4`) | Lead |
|---|---:|---:|---:|
| **`128K` cold prefill** | **`8,110 tok/s`** (`15.80s`) | `6,830 tok/s` (`18.76s`) | **`1.19×`** |
| `128K` decode (`t1 / t2 / t3`) | **`565 / 363 / 335 tok/s`** (`18.4 ms`) | `467 / 307 / 382 tok/s` (`20.1 ms`) | **`1.09×` step** |
| `128K` peak VRAM · needles | **`18.35 GB`** · **`6/6`** | `20.27 GB` · **`6/6`** | **`-1.92 GB`** |
| **`240K` cold prefill** | **`7,852 tok/s`** (`30.59s`) | `4,817 tok/s` (`49.85s`) | **`1.63×`** |
| `240K` decode (`t1 / t2 / t3`) | **`560 / 349 / 462 tok/s`** (`21.2 ms`) | `427 / 224 / 245 tok/s` (`24.7 ms`) | **`1.31–1.89×`** |
| `240K` peak VRAM · needles | **`18.35 GB`** · **`6/6`** | `21.07 GB` · **`6/6`** | **`-2.72 GB`** |
| **`480K` cold prefill** | **`7,511 tok/s`** (`63.94s`) | `3,105 tok/s` (`154.67s`) | **`2.42×`** |
| **`480K` decode (`t1 / t2 / t3`)** | **`369 / 271 / 310 tok/s`** (`19.9 ms`) | `200 / 163 / 145 tok/s` (`33.1 ms`) | **`1.66–2.14×`** |
| **`480K` peak VRAM · needles** | **`19.51 GB`** (`18,610 MiB`) · **`6/6`** | `21.26 GB` (`20,278 MiB`) · **`6/6`** | **`-1.75 GB`** |
| **Total needles (`128K+240K+480K`)** | **`18/18` (`100%`)** | **`18/18` (`100%`)** | Tied (`100%`) |

*(Power-cap note: on an uncapped `600W` RTX 5090 — `/mnt/data/smiddy/runs/shootout_v201_5090_longctx` — `smiddy v2.0.1` achieved **`11,492 / 10,919 / 10,690 tok/s`** cold prefill at `128K / 240K / 480K` with **`18/18`** needles in `18.36 / 19.53 GB` VRAM.)*

### Short Prompts (`bench_muse.py`, Matched `--reasoning-effort low` vs Default)

| Workload | **`smiddy v2.0.1`** (`low`) | **Basalt `v0.12.0`** (`low`) | **`smiddy v2.0.1`** (default `xhigh`) | **Basalt `v0.12.0`** (default) |
|---|---:|---:|---:|---:|
| `short_cold` (`tok/s` / TTFT) | **`572.6`** / **`27.7 ms`** | `433.8` / `51.1 ms` | `449.9` / **`27.4 ms`** | `517.0` / `51.3 ms` |
| `reasoning_cold` (`tok/s` / TTFT) | `517.8` / **`33.3 ms`** | **`584.0`** / `52.6 ms` | **`570.9`** / **`29.5 ms`** | `566.1` / `52.6 ms` |
| `med_code` (`tok/s` / vstep) | `313.5` / **`14.91 ms`** | **`322.5`** / `14.93 ms` | `281.4` / **`14.88 ms`** | `404.4` / `14.92 ms` |

*(When `reasoning_effort` is omitted, `smiddy` follows Meta's embedded `chat_template.jinja` default of `'xhigh'` and stays inside `<thought>` for all 512 tokens; with matched `--reasoning-effort low`, `smiddy` beats Basalt on `short_cold`, ties `med_code` step time & acceptance (`4.81` vs `4.80`), and achieves consistently lower TTFT via system-prompt prefix caching.)*

---

## 9. Artifacts & Vast.ai Spend

- Local pulled artifacts: `/mnt/data/muse-opt/runs/frontier_release/vast_5090_engine_comparison{,_v2}/`, `vast_5090_basalt_vs_opt/`, `vast_5090_opt_v2/` (`c18`), `vast_5090_c19/` (`c19`), `exp-5090-f4-roofline/`, `exp-5090-f4-frontier-val/`, and `exp-5090-f4v2-val/`.
- Campaign spend: `v1.0`/`v1.1` comparisons (`~$1.47`) + F4 roofline/exports/validations (`exp-5090-f4-roofline $0.16`, `f4` exports & `exp-5090-f4-frontier-val`, `export-sm120-f4-frontier-v3 $0.89`, `exp-5090-f4v2-val $0.46`; total `~$3.18` this wave); ending live credit **`$12.41`** (`0` active instances, hard floor `$6.00`).
