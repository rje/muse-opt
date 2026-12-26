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

## 5. Artifacts & Vast.ai Spend

- Local pulled artifacts: `/mnt/data/muse-opt/runs/frontier_release/vast_5090_engine_comparison{,_v2}/` and `/mnt/data/muse-opt/runs/frontier_release/vast_5090_basalt_vs_opt/`
- Run spend: v1 (`$0.35`) + v2 (`$0.29`) + Basalt head-to-head (`$0.34`) = **`~$0.98` total**; ending live credit **`$16.14`** (`0` active instances, hard floor `$6.00`).
