# Overnight Execution Plan — `muse-opt` (2026-12-21)

Detailed 4-wave autonomous execution plan for optimizing Meta's **`muse-inference`** running **Muse Glimmer 1.5 (30B dense VLM)** across consumer GPUs (**RTX 5080 / 4080 16 GB → RTX 3090 24 GB → RTX 4090 24 GB → RTX 5090 32 GB**).

---

## 1. Goal & Success Criteria

Minimize **TTFT** and **steady-state decode ITL** (measured post-echo, `max_tokens=512`, `temp=0.0` & `0.7`) with **zero capability regression** (`gsm8k`, `ruler`, `humaneval` with `reasoning_effort=low`).

Target outcomes by end of overnight run:
1. **Clean, validated `workers/b2` binary (`GLIBC_2.34`)** built locally on the 48-core CPU-only Docker builder — no `15→7→3` multi-tier throttling, per-session state only, `-DET_MIN_LOG_LEVEL=Error`, clean concurrent `gsm8k`/`ruler`/`humaneval`.
2. **W4A8 DFlash-2 drafter + `q4_gs32_zpf16` KV cache artifact (`glimmer15-b2-sm86`)** exported with `load_dflash_torchao` (`8da4w`), eliminating the un-graphed `_int4_w4a16_splitk_kernel` bottleneck (`19.3–22.3%` of decode time, `8.76–10.75 ms/step` → target `~2.1 ms/step` on RTX 3090).
3. **VRAM-budgeted `offgraph_kv` + LRU eviction (`workers/b2-kv`)** for bounded 24 GB/16 GB KV residency at 32k+ context.
4. **Track C 16 GB (`RTX 5080` / `RTX 4080`) PCIe roofline + async double-buffered streamer** (`embed_tokens` pinned CPU RAM + `q4_gs32_zpf16` KV + overlapped `lm_head` DMA on `cudaStreamNonBlocking`).
5. **Cross-tier validation** on **RTX 4090 (`sm_89`)** and **RTX 5090 (`sm_120`)** with same-host A/B comparisons.
6. **Zero leaked Vast instances** (`cloudrun instances` = **0**), all run artifacts pulled locally to `/mnt/data/muse-opt/runs/`, consolidated `docs/OVERNIGHT_RESULTS.md`, green `pytest`, committed and pushed to `origin/main`.

---

## 2. Verified Baseline Reference (as of `2026-12-21`, commit `81c7e22`)

All runs completed, pulled locally, and instances destroyed (`0` running).

### Steady-State Decode (`max_tokens=512`, post-echo, `temp=0.0` unless noted)

| Run / Host / Stack | DFlash-OFF | `short_cold` | `reasoning_cold` | `med_code` | `long_ctx_16k` (TTFT) | `long_ctx_32k` (TTFT) | `agent_multiturn` warm TTFT | Peak VRAM | Quality |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Phase-0b** RTX 3090 `muse-inference` INT4 (`sm_80` PTX fallback) | `50.7–55.5 tok/s` (`18.8–19.3 ms`) | `115.0` (`vstep 32.6 ms`, `acc 5.1`) | `131.1` (`32.4 ms`, `acc 5.3`) | `86.0` (`35.7 ms`, `acc 3.5`) | `115.6` (`35.8 ms`, `acc 5.1`, **TTFT `8.08 s`**) | `185.5` (`33.0 ms`, `acc 7.9`, **TTFT `17.99 s`**) | **`468 ms`** (`86.7%` hit) | `21,671 MiB` (`16,761` OFF) | `gsm8k`: **`96.0%`** (`48/50`) |
| **Phase-0b** (`temp=0.7, top_p=0.95`) | — | `100.4` | `119.1` | `111.8` | `99.0` | `149.9` | — | — | — |
| **Track A1** RTX 3090 `llama.cpp` `Q4_K` + DFlash-2 (FP16-KV) | `40.6–40.9 tok/s` (`24.6 ms`) | `126.7` (`36.2 ms`, `acc 5.6`) | `144.3` (`36.4 ms`, `acc 6.0`) | `123.5` (`37.0 ms`, `acc 4.6`) | `112.3` (`38.6 ms`, `acc 5.1`, TTFT `15.45 s`) | `211.6` (`41.1 ms`, `acc 8.4`, TTFT `32.76 s`) | `1,080 ms` (`124.1 tok/s`, `86.7%` hit) | `18,106 MiB` (`15,720` OFF) | `ruler` 4k: **`96.15%`** (11/13 subtasks `100%`) |
| **Track A1** RTX 3090 `llama.cpp` (`q4_1`-KV) | — | `127.5` | — | `84.8` | `116.4` | `156.4` | — | `17,478 MiB` (`-628 MiB`) | — |
| **B1-prebuilt** RTX 3090 Thailand host (`MUSE_OPT_DISABLE_DRAFT_GRAPH=0` vs `1`, same-host A/B) | — | `109.58` (`38.87 ms`, `acc 5.51`) vs `114.65` (`39.29 ms`, `acc 5.02`) | — | `74.14` (`39.87 ms`, `acc 3.37`) vs `100.67` (`40.15 ms`, `acc 4.20`) | — (`10.29 s` prefill — ~1.27× lower power cap) | — | — | — | `gsm8k` HTTP 500 (`num_concurrent=2`), `ruler` 429 |
| **Track A2 Part 1** RTX 5090 `muse-inference` NVFP4 (`sm_120`) | `90.0–91.8 tok/s` (`11.1 ms`) | `462.8` (TTFT `76.9 ms`) | `326.4` (`13.0 ms`) | `204.7` (`13.3 ms`) | `479.2` (TTFT `1.94 s`) | `300.1` (`16.4 ms`, `acc 10.1`, TTFT `4.29 s`) | `611.4` (`167.8 ms`, `85.7%` hit) | `23,759 MiB` (`18,087` OFF) | `gsm8k`: **`98.0%`** (`49/50`) |
| **Track A2 Part 1** (`temp=0.7`) | — | `470.2` | `534.8` | `194.8` | `326.2` | `261.6` | — | — | — |

### Verified `aiperf_cold` Results (`profile_export_aiperf.json`)

| Run | `output_token_throughput_per_user` (p50 / avg) | `inter_token_latency` (p50 / avg) | `time_to_first_token` (p50 / avg) | `output_token_throughput` (avg) |
| --- | --- | --- | --- | --- |
| **Phase-0b** (`bench-3090-phase0b`) | **`59.98`** / `60.44 tok/s/user` | **`16.68`** / `16.62 ms` | **`871.6`** / `873.4 ms` | `49.91 tok/s` |
| **B1-prebuilt** (`exp-3090-b1-prebuilt`, slower host) | `53.99` / `53.71 tok/s/user` | `18.52` / `18.67 ms` | `1066.7` / `1072.7 ms` | `43.77 tok/s` |

### `nsys` Bottleneck Summary & Architectural Findings

- **RTX 3090 `muse-inference` decode:**
  - 30B `forward_16` (CUDA-graphed): `22.2 ms/step` (`_q4_zpf16_a8_gate_up_kernel` `27.1%` + `_q4_zpf16_a8_kernel` `21.8%`).
  - 5-layer DFlash-2 drafter (un-graphed in Phase-0b): **`_int4_w4a16_splitk_kernel` `19.3%` (`8.76 ms/step`, `250.3 µs × 35 calls/step`)** + `25,790` eager `cuLaunchKernel` calls (`207 ms`).
  - In B1-prebuilt, graphing `draft_forward` worked (`cudaGraphLaunch: 279`, `cuLaunchKernel` dropped off top 10), **but** saved only `0.3–0.4 ms/step` because CPU launch overhead is ~85% hidden behind GPU-bound `_int4_w4a16_splitk_kernel` (`22.3%` / `307 µs × 35 = 10.75 ms/step` on Thailand host). Even unquantized `bf16_cublas` takes only `5.99–6.12 ms/step`, and 5 layers of target W4A8 `_q4_zpf16_a8_*` should take **`~2.1 ms/step`**.
  - Adaptive `15→7→3` throttling hurt `med_code` because 30B `forward_4`/`forward_8` reads the same ~15 GB weights as `forward_16`, so shrinking the draft window only caps `acc`.
- **RTX 3090 `muse-inference` 16k prefill:** **`71.0%` INT4×INT8 prefill GEMMs** (`compute_80` PTX fallback on `sm_86`), only `15.5%` SDPA attention. (`llama.cpp` is `81.9%` `mul_mat_q<Q4_K, 128>`, `9.6%` FA → `muse-inference` prefill is **`1.8–1.9×` faster**.)
- **RTX 5090 NVFP4 decode:** `_gate_up` `34.6%`, `_w4a16_permute` `27.8%`, `_w4a4` `16.3%`, `_sdpa_varlen_decode_kernel` `3.9%`.
- **SGLang `git+main` upstream bug (deprioritized):** `sglang 0.5.6.post3.dev17867` crashes loading `Muse-Glimmer-1.5-30B-NVFP4` at `sglang/srt/models/muse_glimmer.py:936` (`6656` vs `3328` dim 1 mismatch — packed 4-bit `embed_tokens` into unpacked BF16 `VocabParallelEmbedding`). Focus stays on `muse-inference`.
- **16 GB Vast.ai availability (`CUDA >= 13.0`, live check):**
  - `RTX 5080`: 8+ offers from `$0.189/h` (`pcie_bw 12.3–18.3 GB/s`, Gen3/Gen4).
  - `RTX 4080`: 8+ offers from `$0.176/h` (`11.7–21.5 GB/s`).
  - `RTX 4080S`: 8+ offers from `$0.149/h` (`10.1–11.7 GB/s`).
  - `RTX 5070 Ti`: 8+ offers from `$0.149/h` (`10.1–13.1 GB/s`).
- **ExecuTorch `3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574` facts:**
  - `packaging/build_native.py:54-62` hard-requires CUDA 13.2.
  - `export_dflash.py` lowers 30B target + 5-layer draft together into one `.pte` + `.ptd`; `load_dflash_torchao` does not exist yet (`--draft-gguf`, `--draft-mlx`, `--draft-modelopt` only).
  - `q4_zpf16_a8_small_m_gemm.py` (`SMALL_M_BUCKETS=(4,8,16,32,64)`) and `q4_zpf16_a8_gated_gemm.py` already exist.
  - `cuda_kv_cache.cpp:116-129` already supports `KVStorage::Q4_GS32_ZPF16` on CUDA (`--kv-cache-dtype q4_gs32_zpf16` at export time; unset in `models.yaml`).

### Known Unresolved Harness Issues to Fix in Wave 1
1. `scripts/bench_drafter_kernels.py`: `int4_w4a16_splitk` raised Triton `CompilationError`, and `q4_zpf16_a8_small_m_16` / `fused_gate_up_16` reported bogus `9–11 s/step` (cold compile/autotune or shape/dtype bug inside the benchmark harness). Fix in **B2-0b**.
2. `exp-3090-b1-prebuilt`: `gsm8k` hit HTTP 500 (`RuntimeError: Session is closed`) under `num_concurrent=2` due to executor-wide mutable `active_proposals_` state; `ruler` hit `429`. Fix in **B2-0a**.
3. `llama.cpp` `gsm8k` returned `0.0` in 50s (`1.02 s/it`) — response/reasoning-field parsing artifact (not a `muse-inference` issue, keep in mind if re-running `llama.cpp`).
4. Phase-0b `evalplus` HumanEval exhausted tokens inside `<think>` (`content: None`) — pass `reasoning_effort=low` in all future runs.

---

## 3. Hard Guardrails, Budget & Known Pitfalls

### Safety & Hardware Guardrails
- **Local GPU (RTX 6000 Ada, pending PNY RMA) is strictly off-limits.** Always set `CUDA_VISIBLE_DEVICES=""` locally and **never** pass `--gpus` to Docker.
- **Always build C++ workers locally** on the 48-core CPU-only Docker builder ([build_worker_local.sh](file:///home/rje/src/python/muse-opt/scripts/build_worker_local.sh)) and deploy via B2. Never compile ExecuTorch on remote Vast instances.
- **Verify `cloudrun instances` = `0`** after every run and every wave before starting the next.
- **Check early:** always set `NotificationTimeoutSeconds=300` on Vast launches so failures surface within 5 minutes instead of after 15+.

### Budget Control
- **Current Vast credit:** **`$70.16`** (started `$73.71`, spent `$3.55` across all prior runs).
- **Hard pause floor:** **`$20.00`** (stop launching new instances immediately if remaining credit drops below `$20.00`).
- **Overnight hard cap:** **`$12.00`**.
- **Expected overnight spend:** **`~$4.50–$7.50`** across Waves 1–4.

### Known Pitfalls Checklist (Check Before Every Launch)
- [ ] **S3/B2 drops `+x` permission bits:** always `[ -f "$PREBUILT_CAND" ] && chmod +x "$PREBUILT_CAND"` (already fixed in `ca15ba7`).
- [ ] **Fresh job names** for every launch (avoid colliding with cached/failed state in `cloudrun` or B2).
- [ ] **TOML `[[data]]` table** MUST be top-level (`remote = ...`, `local = ...`), NOT nested inside `[job]`.
- [ ] **`GLIBC_2.38` for Blackwell `sm_120` NVFP4 AOTI `.so`:** use `pytorch/pytorch:2.10.0-cuda13.0-cudnn9-runtime` (Ubuntu 24.04, `glibc 2.39`) for RTX 5090 / 5080 jobs. Local worker binary is `GLIBC_2.34` and runs on Ubuntu 22.04, 24.04, and 26.04.
- [ ] **No `15→7→3` multi-tier adaptive `n_draft` throttling:** 30B `forward_4`/`forward_8` reads the same ~15 GB weights as `forward_16`.
- [ ] **Per-session state only:** never store mutable draft/bypass counters on the shared executor instance.
- [ ] **Same-host A/B only** when attributing small speedups (Vast RTX 3090 hosts vary by ~1.27× in power cap!).
- [ ] **`evalplus` HumanEval:** always pass `reasoning_effort=low`.
- [ ] **`max_tokens=512` steady-state post-echo decode** (`steady_decode_tok_s` drops first 128 echo chunks), both `temp=0.0` and `temp=0.7`.

---

## 4. Detailed Wave Plan

### Wave 1 — Clean `workers/b2`, Fix Microbench, Baseline Track C (`~$0.25`)

#### `B2-0a`: Build Clean `workers/b2` (`GLIBC_2.34`, Local CPU-Only Docker)
- **Changes:**
  - Update [patch_executorch_b1.py](file:///home/rje/src/python/muse-opt/scripts/patch_executorch_b1.py) (or add `scripts/patch_executorch_b2.py` with unit tests in `tests/`):
    - **Keep** shape-gated `draft_forward` CUDA graph capture/replay in `backends/cuda/runtime/cuda_backend.cpp`.
    - **Remove** executor-wide `active_proposals_` multi-tier `15→7→3` throttling in `examples/models/muse-glimmer/runtime/cuda_dflash_executor.{h,cpp}`.
    - **Add** strictly **per-session** binary bypass state: run full `n_draft=15` normally, or bypass to `forward_1` skip when that session's `accept_ema < 0.5` (toggleable via env `MUSE_OPT_SESSION_BYPASS=1`, default off until A/B proven).
  - Change `-DET_MIN_LOG_LEVEL=Info` → `-DET_MIN_LOG_LEVEL=Error` in [build_worker_local.sh](file:///home/rje/src/python/muse-opt/scripts/build_worker_local.sh#L113) (avoid noisy runtime logs slowing decode) and pass `--reconfigure`.
  - Run `CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q` to verify patcher unit tests pass.
  - Build & upload to B2 `s3://microlab-checkpoints/muse-opt/workers/b2/`:
    ```bash
    bash scripts/build_worker_local.sh --reconfigure --push workers/b2
    ```
    *(Verifies max glibc symbol via `readelf` and uploads via `push-data`.)*
- **Acceptance gate:** Local build exits 0, `objdump`/`readelf` confirms max glibc symbol `<= GLIBC_2.35`, B2 upload verified, unit tests green.

#### `B2-0b`: Fix `bench_drafter_kernels.py` + RTX 3090 Same-Host A/B & Evals (`~$0.15`)
- **Changes:**
  - Fix [bench_drafter_kernels.py](file:///home/rje/src/python/muse-opt/scripts/bench_drafter_kernels.py):
    - Resolve Triton `CompilationError` in `int4_w4a16_splitk`.
    - Fix bogus `9–11 s/step` timing in `q4_zpf16_a8_small_m_16` / `fused_gate_up_16` (add proper warmup iterations outside CUDA events, verify tensor shapes/strides/dtypes, assert `ms_per_step < 50`).
  - Create fresh TOML `cloud/jobs/exp-3090-b2-clean.toml` (top-level `[[data]] remote = "workers/b2" local = "worker"`).
  - Run on a single RTX 3090 host:
    1. Fixed `bench_drafter_kernels.py` microbench (`bf16_cublas` vs `int4_w4a16_splitk` vs `q4_zpf16_a8_small_m_16` vs `fused_gate_up_16`).
    2. Same-host A/B: `MUSE_OPT_DISABLE_DRAFT_GRAPH=1` vs `0` (`short_cold`, `reasoning_cold`, `med_code`, `long_ctx_16k`, `long_ctx_32k`, `agent_multiturn`, both `temp=0.0` & `0.7`).
    3. `aiperf_cold`.
    4. Evals: `gsm8k` (`--limit 50`, `num_concurrent=2`), `ruler` `4k` (with lower concurrency/retry if needed to avoid `429`), `humaneval` (`reasoning_effort=low`).
- **Acceptance gate:**
  - Zero HTTP 500s on `gsm8k` (`>= 94%`), `ruler` completes cleanly (no `429`), `humaneval` outputs code (no `<think>` truncation).
  - Valid ms/step numbers for all 4 drafter kernels confirming W4A8 target speedup magnitude before investing in Wave 2 export.
  - Destroy instance & pull to `/mnt/data/muse-opt/runs/exp-3090-b2-clean/`.

#### `C1`: 16 GB Roofline & `llama.cpp` Offload Baseline (`~$0.10`)
- Launch one cheap **RTX 5080** or **RTX 4080** (`16 GB`, `CUDA >= 13.0`, `max_price_per_gpu <= 0.22`) with `cloud/jobs/exp-16gb-c1-roofline.toml`.
- Measure:
  - Actual PCIe H2D/D2H bandwidth (pinned vs pageable) and host RAM bandwidth.
  - Exact VRAM budget and deficit for Muse Glimmer 1.5 30B (target weights, drafter, KV cache at `4k`/`16k`/`32k`, activations).
  - Baseline `llama.cpp` `Q4_K` partial GPU-offload (`-ngl` sweep) + DFlash-2 throughput & TTFT at `short_cold`, `med_code`, `long_ctx_16k` (plus check whether `muse-inference` OOMs cleanly or runs with current flags).
- **Acceptance gate:** Concrete numbers for PCIe bandwidth, VRAM deficit (GB to stream/offload), and baseline 16 GB tok/s. Destroy instance & pull run.

---

### Wave 2 — W4A8 DFlash-2 Drafter + `q4_gs32_zpf16` KV Export + `offgraph_kv` (`~$1.80–$2.50`)

> Target: eliminate the **`8.76–10.75 ms/step` `_int4_w4a16_splitk_kernel` drafter bottleneck** (~22% of total decode time) and halve KV cache footprint.

#### `B2-1`: Implement `load_dflash_torchao` & Export `glimmer15-b2-sm86`
- **Code changes (against ExecuTorch `3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574`):**
  - Add `load_dflash_torchao` in `examples/models/muse-glimmer/loaders/dflash_loader.py` and wire `--draft-torchao` (or `8da4w` path) into `export_dflash.py`.
  - Quantize 5-layer DFlash-2 drafter linears to `8da4w` (W4A8, targeting `q4_zpf16_a8_small_m_gemm.py` / `q4_zpf16_a8_gated_gemm.py`).
  - Export with:
    - `--kv-cache-dtype q4_gs32_zpf16`
    - Native static DFlash-2 CUDA graph shapes
    - Native `sm_86` target arch (removes `compute_80` PTX fallback on RTX 3090 prefill GEMMs!)
  - Export on a rented **48 GB host** (e.g., A40/L40/RTX A6000, `>= 96 GB` RAM, short lease) and upload directly to B2 `s3://microlab-checkpoints/muse-opt/artifacts/glimmer15-b2-sm86/`.
  - Immediately destroy export host and verify artifact sizes & checksums in B2.
- **Fallback if `load_dflash_torchao` hits an ExecuTorch blocker (max 2 attempts):** pivot to `B2-4` (tune `_int4_w4a16_splitk_kernel` tile/split-K parameters + `ncu` prefill roofline) rather than burning hours debugging export.

#### `B2-2`: VRAM-Budgeted `offgraph_kv` + LRU Eviction (`workers/b2-kv`)
- **Code changes:**
  - Patch `cuda_kv_cache.cpp` to add a configurable VRAM budget cap for `offgraph_kv` with LRU slot eviction (env-gated so A/B compares cleanly against unmodified `workers/b2`).
  - Add focused unit check / build verification.
  - Build locally via `bash scripts/build_worker_local.sh --push workers/b2-kv` (`GLIBC_2.34`).

#### `B2-3`: Full RTX 3090 Same-Host A/B + `nsys` + Full Evals (`~$0.40`)
- Single RTX 3090 host (`cloud/jobs/exp-3090-b2-w4a8.toml`), mounting both stock `glimmer15` + `b2-sm86` artifacts and `workers/b2` + `workers/b2-kv`.
- Same-host comparison matrix:
  1. Stock INT4 artifact + `workers/b2` (control).
  2. `glimmer15-b2-sm86` (W4A8 drafter + `q4_gs32_zpf16` KV + native `sm_86`) + `workers/b2`.
  3. `glimmer15-b2-sm86` + `workers/b2-kv` (verify 32k+ VRAM headroom & latency impact).
- Capture isolated `nsys` profiles for decode (`short_cold`) and `long_ctx_16k` prefill — verify `_int4_w4a16_splitk_kernel` is gone and check native `sm_86` prefill GEMM speedup vs `8.08 s`.
- Run `aiperf_cold`, `gsm8k` (`--limit 50`), `ruler` `4k`, `humaneval` (`reasoning_effort=low`).
- **Acceptance gate:**
  - Decode `vstep` drops significantly from `32.6 ms` (Phase-0b) / `38.9 ms` (slow host) — target `24–27 ms/step` (`>= 135–160 tok/s` `short_cold`, `>= 115 tok/s` `med_code`).
  - Quality parity: `gsm8k >= 94%`, `ruler 4k >= 94%`, `humaneval` clean.
  - Destroy instance & pull run.

#### `B2-4` (Fallback / Bonus if Budget & Time Allow): Kernel Tuning & `ncu` Prefill Roofline
- Only run if `B2-1` fails twice OR after `B2-3` succeeds with budget headroom:
  - Tune `_int4_w4a16_splitk_kernel` split-K / tile sizes if still active.
  - Capture `ncu` metrics on top 2 prefill GEMMs (`compute_86` vs `compute_80` PTX fallback) to quantify remaining headroom toward theoretical RTX 3090 INT4/INT8 tensor-core roofline.

---

### Wave 3 — Track C: 16 GB Async Streaming (`RTX 5080` & `RTX 4080`, `~$1.00–$1.50`)

Goal: turn Muse Glimmer 1.5 30B into a fast, zero-thrash interactive model on 16 GB consumer GPUs by overlapping PCIe DMA with GPU compute.

#### `C2`: Memory-Diet & Overlapped `lm_head` DMA
- Prototype inside `muse-inference` / ExecuTorch worker (`workers/c2`, built locally via Docker):
  1. Keep `embed_tokens` in **pinned CPU RAM** (table lookup is tiny, frees VRAM immediately).
  2. Use `q4_gs32_zpf16` KV cache (from Wave 2).
  3. **Async double-buffered `lm_head`** on a dedicated `cudaStreamNonBlocking` copy stream, prefetched and overlapped with transformer layers `0..51`.
- Smoke-test correctness on CPU/unit checks and build `workers/c2` locally.

#### `C3`: Double-Buffered Async Streamer × DFlash-2 Placement Sweep
- Run on **RTX 5080** (`sm_120`, Ubuntu 24.04 `pytorch:2.10.0-cuda13.0-cudnn9-runtime`) and **RTX 4080** (`sm_89`).
- Sweep DFlash-2 drafter placement & streaming strategies:
  - Drafter GPU-resident vs CPU-offloaded vs streamed.
  - Double-buffered async layer streaming vs sync paging.
  - `q4_gs32_zpf16` KV at `4k`, `16k`, and `32k` context.
- Capture `nsys` timeline verifying DMA/compute overlap (no serialized stalls between layers `0..51` and `lm_head`).
- Compare directly against **C1** `llama.cpp` offload baseline on `short_cold`, `med_code`, `long_ctx_16k`, and VRAM peak (`<= 15.5 GiB`).
- Destroy instances & pull runs.

---

### Wave 4 — Cross-Tier Validation & Final Wrap-Up (`~$1.20–$1.80`)

#### `L1`: RTX 4090 (`sm_89`, 24 GB) Same-Host A/B + Evals
- Compare stock baseline vs `workers/b2` (+ `glimmer15-b2-sm86` if compatible / or `sm_89` export if fast) on a single RTX 4090 host.
- Full decode suite (`temp=0.0` & `0.7`), `aiperf_cold`, `nsys`, `gsm8k`, `ruler`, `humaneval` (`reasoning_effort=low`).
- Destroy instance & pull run.

#### `L2`: RTX 5090 (`sm_120`, 32 GB) Same-Host A/B + NVFP4 KV Check
- Image: **`pytorch/pytorch:2.10.0-cuda13.0-cudnn9-runtime`** (Ubuntu 24.04, `glibc 2.39` — required for `sm_120` NVFP4 AOTI `.so`).
- Compare Track A2 Part 1 baseline (`462.8` `short_cold`, `204.7` `med_code`, `479.2` `16k`, `611.4` `agent_multiturn`) vs `workers/b2` (`draft_forward` CUDA graph + clean per-session logic) + check `q4_gs32_zpf16` KV compatibility on NVFP4.
- Full decode suite (`temp=0.0` & `0.7`), `aiperf_cold`, `nsys`, `gsm8k` (`--limit 50`).
- Destroy instance & pull run.

#### `L3`: Final Cleanup, Report & Push
1. Verify **`cloudrun instances` returns `0` running instances** and record final Vast credit balance.
2. Confirm every run directory is pulled under `/mnt/data/muse-opt/runs/`.
3. Write `docs/OVERNIGHT_RESULTS.md` summarizing:
   - Before/after tables across `RTX 5080`, `RTX 4080`, `RTX 3090`, `RTX 4090`, `RTX 5090`.
   - Every capability eval (`gsm8k`, `ruler`, `humaneval`) verifying zero regression.
   - `nsys` kernel-time deltas and exact total Vast spend per wave.
   - Concrete recommended defaults + open next steps.
4. Run `CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q` (all green).
5. Commit and push to `origin/main`.

---

## 5. Repo Map & Quick CLI Reference

### Key Files
- Docs: [BENCHMARK_SPEC.md](file:///home/rje/src/python/muse-opt/docs/BENCHMARK_SPEC.md), [CLOUDRUN_GUIDE.md](file:///home/rje/src/python/muse-opt/docs/CLOUDRUN_GUIDE.md), [PROJECT_PLAN.md](file:///home/rje/src/python/muse-opt/docs/PROJECT_PLAN.md), [OVERNIGHT_PLAN.md](file:///home/rje/src/python/muse-opt/docs/OVERNIGHT_PLAN.md)
- Local builder: [Dockerfile.worker-builder](file:///home/rje/src/python/muse-opt/docker/Dockerfile.worker-builder), [build_worker_local.sh](file:///home/rje/src/python/muse-opt/scripts/build_worker_local.sh)
- Patcher & tests: [patch_executorch_b1.py](file:///home/rje/src/python/muse-opt/scripts/patch_executorch_b1.py), [bench_drafter_kernels.py](file:///home/rje/src/python/muse-opt/scripts/bench_drafter_kernels.py), [bench_muse.py](file:///home/rje/src/python/muse-opt/scripts/bench_muse.py)
- Remote scripts: [setup_remote.sh](file:///home/rje/src/python/muse-opt/scripts/setup_remote.sh), [run_track_b1.sh](file:///home/rje/src/python/muse-opt/scripts/run_track_b1.sh), [run_llamacpp_3090.sh](file:///home/rje/src/python/muse-opt/scripts/run_llamacpp_3090.sh), [run_sglang_5090.sh](file:///home/rje/src/python/muse-opt/scripts/run_sglang_5090.sh), [profile_nsys.sh](file:///home/rje/src/python/muse-opt/scripts/profile_nsys.sh)
- Job specs: `cloud/jobs/*.toml` (use [exp-3090-b1-prebuilt.toml](file:///home/rje/src/python/muse-opt/cloud/jobs/exp-3090-b1-prebuilt.toml) as template for prebuilt worker deploys)
- Local persistent cache & outputs: `/mnt/data/muse-opt/build-cache/`, `/mnt/data/muse-opt/artifacts/workers/`, `/mnt/data/muse-opt/runs/`

### Common Commands
```bash
# Local CPU-only test suite (NEVER touch local RTX 6000 Ada)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q

# Local 48-core CPU-only Docker worker build + B2 upload
bash scripts/build_worker_local.sh --push workers/b2

# Cloudrun lifecycle (always check early & verify 0 running after every run)
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml plan cloud/jobs/<fresh-job-name>.toml
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml launch cloud/jobs/<fresh-job-name>.toml --yes
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml status <job-name>
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml logs <job-name>
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml instances
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml pull <job-name> /mnt/data/muse-opt/runs/<job-name>
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml destroy <instance-id>
```
