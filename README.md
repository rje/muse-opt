# muse-opt

Lossless performance optimization lab for Meta's **`muse-inference`** stack running **Muse Glimmer 1.5 (30B dense VLM)** with DFlash-2 speculative decoding across consumer GPUs (**RTX 3090, RTX 4090, RTX 5080 16 GB, RTX 5090, and a new ≤10 GB VRAM target for 12 GB GPUs**).

Every kept optimization is **zero-regression** (`GSM8K 98.0%`, `100.0%` on `f2-sm89-v9`), **bit-exact where applicable** (runtime/DMA changes verified by greedy SHA-256), and evaluated on real multi-turn, prefix-cached coding-agent sessions ([scripts/bench_coding_agent.py](scripts/bench_coding_agent.py)) in addition to standard single-turn benchmarks.

---

## Verified Results Summary

| GPU | Recommended Stack | Headline Gain vs Stock / Initial Working Baseline | GSM8K (`n=50`) |
|---|---|---|---|
| **RTX 5090** (32 GB, `sm_120`) | `glimmer15-f2-sm120-v4` + `workers/c9` (`ASYNC=1`) | `-682.8 µs/step` net kernels vs `f1-v3`; GPU decode **`16.42 → 15.22 ms/s (-7.3%)`**; cached Turn-2+ TTFT **`-4.2%`**; `-110 MB` `.ptd`; exact `44.7 MB` KV | **`98.0%`** |
| **RTX 4090** (24 GB, `sm_89`) | `glimmer15-d1-sm89-v7` + `workers/c9` (`ASYNC=1`) | Draft **`-28.3%`**, inter-graph gap **`-21.5%`**; 16k→23k coding-agent wall **`33.25 → 28.56 s (-14.1%)`**, decode **`+22.7%`**, TTIT **`-18.5%`** *(alt: `f2-sm89-v9` hits `100.0%` GSM8K, `-110.7 MB` `.ptd`)* | **`98.0%`** |
| **RTX 3090** (24 GB, `sm_86`) | `glimmer15-d1-sm86-v7` + `workers/c9` (`ASYNC=1`) | Draft **`-32.5%`** (`draft.fc` `6.03×` faster); verify step **`-6.8% to -11.4%`**; decode **`+9.9% to +33.3%`** (`med_code 108.3 → 144.4`, `reasoning 172.5 → 209.0 tok/s`) | **`98.0%`** |
| **RTX 5080** (16 GB, `sm_120`, PCIe Gen5 x16) | Stock `cuda-nvfp4-text` + **`workers/c12`** (`INPLACE_REWIND=1` + `KV_SINGLE_COL=1` + **`KV_SINGLE_COL_PAD=1`** + `MEMPOOL_RELEASE_MB=128` + pageable `embed_tokens`) + `libmuse_dma_stage.so` **v4** (`keep_lm_head`, `2×76 MiB` ring, `EARLY_FORK=1`) | **40 `down_proj` (`balanced-256k`):** `32k→40k` **`5/5` hits (`81.5%`), `70.99 s` (`65.2 tok/s`), `56.8 ms/step`, `682 ms` cached TTFT, `4.0 GiB` RSS**, **`c12` stays `columns=1` through `65.5K` tok (`475.3 MiB` KV, `0` OOM/fallbacks)** · **39 `down_proj` (`fast-128k`):** `55.6 ms/step`, **`195–202 tok/s`** edits, **`63.11 s`** (`-49.1%, 1.96×`), `559 ms` cached TTFT · **36 `down_proj` (`turbo-24k`):** **`51.7 ms/step`, `201–218 tok/s`** | **`SWE-bench Verified 30`: `70.0%` (`21/30`, `21/25` submitted)** · **`LCB-Hard50`: `86.0%` (`43/50`)** · **`HE`: `98.2%`** |
| **RTX 5070** (12 GB, `sm_120`, PCIe Gen5 x16) | Stock `cuda-nvfp4-text` + **`workers/c11`** (`VRAM_CAP_MB=9600`, `KV_SINGLE_COL=1`, pageable `embed_tokens`) + `libmuse_dma_stage.so` **v4** (`keep_lm_head`, **`144,72 MiB`** asym ring) | **`balanced-128k` (40 MLPs, `c11` cap):** peak **`9,920 MiB`**, **`160.5 ms/step`**, `71.7/69.1 tok/s` edits, `9.5 GiB` RSS *(real 5070 `c10` 44 MLPs: `9,560 MiB`, `189.3 ms`, `21.0 tok/s`)* · **`deep-256k` (42 MLPs, `32k→40k`):** **`9,586 MiB`**, `168.2 ms/step` · **`headless-64k` (38 MLPs):** **`10,320 MiB`**, **`152.7 ms/step`**, `74.5/68.2 tok/s` edits | *bit-exact SHA-256* |
| **RTX 3060** (12 GB, `sm_86`, PCIe Gen4 x16) | `glimmer15-d1-sm86-v7` (`ctx≤131072`) + **`workers/c11`** (`KV_SINGLE_COL=1`, pageable `embed_tokens`) + `libmuse_dma_stage.so` **v4** (`keep_lm_head`, **`134,68 MiB`** asym ring) | **`balanced-128k` (36 MLPs):** peak **`9,963 MiB`**, **`319.4 ms/step`**, `12.2 tok/s` agent, **`36.2 tok/s`** edits, **`2.83 s`** cached TTFT, **`7.8 GiB` RSS** · **`fast-64k` (32 MLPs):** **`10,681 MiB`**, **`286.6 ms/step`**, **`19.2 tok/s`**, `39.5 tok/s` edits, **`7.1 GiB` RSS** · **`headless-64k` (30 MLPs):** **`11,071 MiB`**, **`269.4 ms/step`**, `42.0 tok/s` edits, **`6.7 GiB` RSS** | **`98.0%`** *(model)* |

---

## Quickstart: Local 16 GB RTX 5080 (PCIe Gen5 x16)

1. Build the patched worker (CPU-only Docker, glibc `2.34`) + `libmuse_dma_stage.so` v4:
   ```bash
   bash scripts/build_worker_local.sh --patcher scripts/patch_executorch_c12.py
   ```
2. Launch on **16 GB RTX 5080** with [scripts/serve_local_5080.sh](scripts/serve_local_5080.sh) (auto-detects `/mnt/data/muse-opt/venvs/muse`, sets `HF_HOME`, and applies `GLIBC_TUNABLES=glibc.rtld.execstack=2` for Ubuntu glibc `2.43+`):
   ```bash
   # Default balanced 256K (40 down_proj, keep_lm_head, 2x76 MiB ring, 56.8 ms/step, 32K->40K safe, 4.0 GiB RSS)
   bash scripts/serve_local_5080.sh --profile balanced-256k

   # Fast 128K (39 down_proj, keep_lm_head, 55.6 ms/step, 195-202 tok/s edits, 63.1s 16K agent, 559 ms cached TTFT)
   bash scripts/serve_local_5080.sh --profile fast-128k

   # Max-speed <=24K (36 down_proj, keep_lm_head, 51.7 ms/step, 201-218 tok/s edits, 63.2s 16K agent)
   bash scripts/serve_local_5080.sh --profile turbo-24k

   # Multi-branch / >2048-tok-turn prefix caching (18 full MLPs, prefix_cache=1)
   bash scripts/serve_local_5080.sh --profile agent-cached

   # 512K headroom (18 full MLPs, prefix_cache=0)
   bash scripts/serve_local_5080.sh --profile deep-512k
   ```

3. Launch on **12 GB GPUs (≤10 GB VRAM ceiling, auto-detects `sm120` vs `sm86`/`sm89`)** with [scripts/serve_local_12gb.sh](scripts/serve_local_12gb.sh) (uses `workers/c11` + asymmetric DMA v4 `144,72` on `sm120` / `134,68` on `sm86`/`sm89`; verified on real Vast **RTX 5070 Gen5 x16** and **RTX 3060 12GB Gen4 x16**; auto-clamps `--context` to `131072` for `d1-sm86/sm89-v7`):
   ```bash
   # Default balanced 128K (sm120: 40 MLPs / 9,920 MiB / 160.5 ms; 3060: 36 MLPs / 9,963 MiB / 319.4 ms / 7.8 GiB RSS)
   bash scripts/serve_local_12gb.sh --profile balanced-128k

   # Fast 64K (sm120: 40 MLPs / 9,920 MiB; 3060: 32 MLPs / 10,681 MiB / 286.6 ms / 19.2 tok/s / 7.1 GiB RSS)
   bash scripts/serve_local_12gb.sh --profile fast-64k

   # Deep 256K / 32K->40K (sm120: 42 MLPs / 9,586 MiB / 168.2 ms; clamped to 128K on sm86/sm89)
   bash scripts/serve_local_12gb.sh --profile deep-256k

   # Headless 12 GB max speed (sm120: 38 MLPs / 10,320 MiB / 152.7 ms; 3060: 30 MLPs / 11,071 MiB / 269.4 ms / 42.0 tok/s edits)
   bash scripts/serve_local_12gb.sh --profile headless-64k
   ```

---

## Key Upstreamable Deliverables

- **Runtime patch stack (`scripts/patch_executorch_c12.py`, extends `c11` → `c10`):**
  - `MUSE_OPT_KV_SINGLE_COL_PAD=1` (**C12**): extends `C11` so padded single-user target forwards (`tokens < write_length`, e.g., `forward_4`/`forward_16` tail verify) write unused contiguous tail positions `[end, end+pad)` in column 0 instead of permanently promoting target KV `1 → 2`. Bit-exact vs 2-col, **0 target promotions / 0 OOM / 0 managed fallbacks through `65.5K` tokens (`475.3 MiB` KV @ `67.6K` rows)**.
  - `MUSE_OPT_KV_SINGLE_COL=1` (**C11**): lazy single-column KV (`columns=1` for single-user unpadded forwards; auto-promotes `1 → 2` before 2nd owner) — **-50% target KV VRAM** (`-352 MiB` @ 23K, `-450+ MiB` @ 40K, `~-1.1 GiB` @ 128K), bit-exact, zero speed regression.
  - `MUSE_OPT_MEMPOOL_RELEASE_MB=128` (**C11**): overrides hardcoded `UINT64_MAX` CUDA stream-ordered mempool release threshold so dead Turn-1 prefill scratch returns to CUDA.
  - `MUSE_OPT_MANAGED_HOST_PREFERRED=1` (**C11**): advises `PreferredLocation=Host` + `AccessedBy=GPU` for `MUSE_OPT_MANAGED_PATTERNS=embed_tokens` (`721 MiB`) so it stays in pageable host RAM (`0 MiB` `VmPin` locked RAM) with zero VRAM migration.
  - `MUSE_OPT_INPLACE_REWIND=1` (**C10**): zero-column, zero-copy in-place session KV rewind on `Executor` / `Runner` / `MuseGlimmerCudaDFlashExecutor` / `ServingRuntime` — delivers `80–98.5%` multi-turn cache hits (`0.4–1.0 s` TTFT) without duplicating KV columns (`-1.2 GB` VRAM saved).
  - `MUSE_OPT_VRAM_CAP_MB=9600` (**C10**): hard VRAM usage ceiling for weight placement (`cuda_weight_cache.cpp`) that spills excess weights to host-mapped DMA-registered buffers regardless of total GPU VRAM.
  - `MUSE_OPT_ASYNC_GRAPH_EXEC=1` (**C9**): skips redundant trailing `cudaStreamSynchronize` in `CudaGraphPhase::Replay` (`-21.5%` inter-graph gap on 4090, bit-exact).
  - **C5/C6/C7/C8**: chunked prefill/draft clamps, `MUSE_OPT_KV_MAX_COLUMNS`, budget-clamped KV growth, managed-memory safety fallback, and hybrid prompt-lookup speculation (`K=15` default).
- **Double-buffered DMA staging interposer (`scripts/muse_dma_stage.cpp` v4):**
  - Zero-link-dependency `LD_PRELOAD` CUDA Driver + Runtime API interposer with dynamic `MUSE_OPT_DMA_STAGE_SLOT_MB` (`76 MiB × 2 = 152 MiB` ring for `down_proj`-only), asymmetric `MUSE_OPT_DMA_STAGE_SLOT_MBS` (`144,72` = `216 MiB` on `sm_120`, `134,68` = `202 MiB` on `sm_86`/`sm_89` for full MLPs — saves `-72` to `-86 MiB` exact VRAM!), `MUSE_OPT_DMA_STAGE_RING_SLOTS=2|3`, and `MUSE_OPT_DMA_STAGE_EARLY_FORK=1` (overlaps Layers `0..k` with Bundle #0 prefetch, `100%` in-graph prefetch hit rate, bit-exact).
- **Architecture-specific kernel & export patchers:**
  - `sm_120` (RTX 5090): `patch_executorch_export_nvfp4_d1.py`, `patch_executorch_export_f1_sm120.py`, `patch_executorch_export_f2_sm120.py` (hardware `cvt.rn.f16x2.e2m1x2`, fused `qkv_proj` + `gate_up` SwiGLU, pinned cold-L2 `split_k=2/4`, 1-pass `postnorm_res_rmsnorm_nvfp4_quant`, INT8 `W4-conv`).
  - `sm_86`/`sm_89` (RTX 3090/4090): `patch_executorch_export_d1.py`, `patch_executorch_export_f2_sm89.py` (fixes `draft.fc` `K=33280` `_dequant_matmul` fallback for `6.03×` speedup + dedicated `fractional_q4` fused `gate_up` SwiGLU).
- **Benchmarks & tooling:**
  - [scripts/pull_coding_benchmarks.py](scripts/pull_coding_benchmarks.py), [scripts/eval_livecodebench.py](scripts/eval_livecodebench.py) & [scripts/run_swebench_local.py](scripts/run_swebench_local.py) — frozen local **HumanEval+** (`164`), **LiveCodeBench-100 / Hard50** (`v5+v6`, `muse-lcb-sandbox:py312`), and **SWE-bench Verified 30** (`mini-swe-agent 3.1.0` + `swebench 5.0.2`). Baseline on local RTX 5080: **HumanEval `98.17%` / HumanEval+ `93.29%`**, **LiveCodeBench-100 `87.0%` (`med/8K`) / `96.0%` implied (`xhigh/65K`)**, **LiveCodeBench-Hard50 `86.0%` (`43/50`, `LeetCode Hard 17/17 = 100%`)**, **SWE-bench Verified 30 `70.0%` (`21/30`, `21/25 = 84.0%` submitted)**.
  - [scripts/eval_humaneval.py](scripts/eval_humaneval.py) — safe HumanEval / HumanEval+ evaluator (`reasoning_effort="low"`, never passes `None` into `evalplus.sanitize`).
  - [scripts/bench_coding_agent.py](scripts/bench_coding_agent.py) — reusable 6-turn growing-context coding-agent benchmark (`--compare` markdown diff tables).
  - [scripts/bench_muse.py](scripts/bench_muse.py) — standardized single-turn TTFT/TTIT/verify-step suite.
  - [scripts/train_dflash_lora_pilot.py](scripts/train_dflash_lora_pilot.py) — standalone PyTorch DFlash-2 LoRA distillation trainer (Track 2 pilot concluded cleanly at `gate_passed=False`; see logs).

---

## Docs
- [docs/DRAFTER_OPT_LOG.md](docs/DRAFTER_OPT_LOG.md) — full thesis ledger, `nsys` breakdowns, reconciled spend, and local RTX 5080 tuning results.
- [docs/OVERNIGHT_RESULTS_V2.md](docs/OVERNIGHT_RESULTS_V2.md) — SWE-bench Verified 30, LiveCodeBench-Hard50, `workers/c12` lossless KV fix, damped mid-layer looping pass@1 showdown, and SwiGLU AWQ selective 3-bit audit.
- [docs/OVERNIGHT_RESULTS.md](docs/OVERNIGHT_RESULTS.md) — Wave 1–4 3090/4090/5080/5090 progression and summaries.
- [docs/BENCHMARK_SPEC.md](docs/BENCHMARK_SPEC.md) — benchmark workloads, roofline math, and quality-parity gates.
- [docs/CLOUDRUN_GUIDE.md](docs/CLOUDRUN_GUIDE.md) — Vast.ai + Backblaze B2 job runner guide.

## Local CPU Verification
```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q
```
