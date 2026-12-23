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
| **RTX 5080** (16 GB, `sm_120`, PCIe Gen5 x16) | Stock `cuda-nvfp4-text` + **`workers/c10`** (`INPLACE_REWIND=1` + `ASYNC=1`) + `libmuse_dma_stage.so` **v3** (`keep_lm_head`, `2×76 MiB` ring, `EARLY_FORK=1`) | **44 `down_proj` (`fast-128k`):** `vstep` **`95.3 → 62.1 ms (-34.8%)`**, `code_edit` **`103.3 → 178.2–196.3 tok/s`**, `16k→23k` wall **`123.98 → 74.4–75.6 s (-39–40%)`**, cached TTFT **`5,711 → 589 ms (-89.7%)`** @ `80.1%` hit (`cols=2`) · **48 `down_proj` (`balanced-256k`):** `32k→40k` **`5/5` hits (`81.5%`), `84.9 s`, `67.3 ms/step`, `703 ms` cached TTFT** · **41 `down_proj` (`turbo-24k`):** **`58.3 ms/step`, `193.8 tok/s` edits, `68.5 s` agent** | **`96.0%`** *(prior 16 GB profile)* |
| **RTX 5070** (12 GB, `sm_120`, PCIe Gen5 x16) | Stock `cuda-nvfp4-text` + **`workers/c10`** (`VRAM_CAP_MB=9600`, `INPLACE_REWIND=1`) + `libmuse_dma_stage.so` **v3** (`keep_lm_head`, `2×144 MiB` ring) | **`balanced-128k` (44 MLPs):** peak **`9,560 MiB`**, `189.3 ms/step`, **`21.0 tok/s`** agent, **`60.3 tok/s`** edits, `1.28 s` cached TTFT · **`deep-256k` (46 MLPs, `32k→40k`):** peak **`9,062 MiB`**, `1.48 s` cached TTFT (`81.5%` hit) · **`headless-64k` (38 MLPs):** peak **`10,724 MiB`**, **`164.5 ms/step`, `26.5 tok/s` agent, `69.1 tok/s` edits** | *bit-exact SHA-256* |
| **RTX 3060** (12 GB, `sm_86`, PCIe Gen4 x16) | `glimmer15-d1-sm86-v7` (`ctx≤131072`) + **`workers/c10`** + `libmuse_dma_stage.so` **v3** (`keep_lm_head`, `2×144 MiB` ring) | **`balanced-128k` (38 MLPs):** peak **`10,137 MiB`**, `324.6 ms/step`, **`12.3 tok/s`** agent (**`27.95 tok/s` @ 16K!**), **`35.4 tok/s`** edits, `2.88 s` cached TTFT · **`fast/headless-64k` (34 MLPs):** peak **`10,855 MiB`**, **`294.0 ms/step`, `23.1 tok/s` agent, `38.5 tok/s` edits** | **`98.0%`** *(model)* |

---

## Quickstart: Local 16 GB RTX 5080 (PCIe Gen5 x16)

1. Build the patched worker (CPU-only Docker, glibc `2.34`) + `libmuse_dma_stage.so` v2:
   ```bash
   bash scripts/build_worker_local.sh --patcher scripts/patch_executorch_c10.py
   ```
2. Launch on **16 GB RTX 5080** with [scripts/serve_local_5080.sh](scripts/serve_local_5080.sh) (auto-detects `/mnt/data/muse-opt/venvs/muse`, sets `HF_HOME`, and applies `GLIBC_TUNABLES=glibc.rtld.execstack=2` for Ubuntu glibc `2.43+`):
   ```bash
   # Default balanced 256K (48 down_proj, keep_lm_head, 2x76 MiB ring, 67.3 ms/step, 32K->40K safe)
   bash scripts/serve_local_5080.sh --profile balanced-256k

   # Fast 128K (44 down_proj, keep_lm_head, 62.1 ms/step, 178-196 tok/s edits, 589 ms cached TTFT)
   bash scripts/serve_local_5080.sh --profile fast-128k

   # Max-speed <=24K (41 down_proj, keep_lm_head, 58.3 ms/step, 193.8 tok/s edits, 68.5s 16K agent)
   bash scripts/serve_local_5080.sh --profile turbo-24k

   # Multi-branch / >2048-tok-turn prefix caching (18 full MLPs, prefix_cache=1)
   bash scripts/serve_local_5080.sh --profile agent-cached

   # 512K headroom (18 full MLPs, prefix_cache=0)
   bash scripts/serve_local_5080.sh --profile deep-512k
   ```

3. Launch on **12 GB GPUs (≤10 GB VRAM ceiling, auto-detects `sm120` vs `sm86`/`sm89`)** with [scripts/serve_local_12gb.sh](scripts/serve_local_12gb.sh) (verified on real Vast **RTX 5070 Gen5 x16** and **RTX 3060 12GB Gen4 x16**; auto-clamps `--context` to `131072` for `d1-sm86/sm89-v7`):
   ```bash
   # Default balanced 128K (RTX 5070: 44 MLPs / 9,560 MiB / 21.0 tok/s; RTX 3060: 38 MLPs / 10,137 MiB / 12.3 tok/s)
   bash scripts/serve_local_12gb.sh --profile balanced-128k

   # Fast 64K (5070: 42 MLPs / 9,862 MiB / 181 ms; 3060: 34 MLPs / 10,855 MiB / 23.1 tok/s)
   bash scripts/serve_local_12gb.sh --profile fast-64k

   # Deep 256K / 32K->40K (5070: 46 MLPs / 9,062 MiB; clamped to 128K on sm86/sm89)
   bash scripts/serve_local_12gb.sh --profile deep-256k

   # Headless 12 GB max speed (5070: 38 MLPs / 10,724 MiB / 164.5 ms / 26.5 tok/s / 69.1 tok/s edits)
   bash scripts/serve_local_12gb.sh --profile headless-64k
   ```

---

## Key Upstreamable Deliverables

- **Runtime patch stack (`scripts/patch_executorch_c10.py`):**
  - `MUSE_OPT_INPLACE_REWIND=1` (**C10**): zero-column, zero-copy in-place session KV rewind on `Executor` / `Runner` / `MuseGlimmerCudaDFlashExecutor` / `ServingRuntime` — delivers `80–98.5%` multi-turn cache hits (`0.4–1.0 s` TTFT) without duplicating KV columns (`-1.2 GB` VRAM saved).
  - `MUSE_OPT_VRAM_CAP_MB=9600` (**C10**): hard VRAM usage ceiling for weight placement (`cuda_weight_cache.cpp`) that spills excess weights to host-mapped DMA-registered buffers regardless of total GPU VRAM.
  - `MUSE_OPT_ASYNC_GRAPH_EXEC=1` (**C9**): skips redundant trailing `cudaStreamSynchronize` in `CudaGraphPhase::Replay` (`-21.5%` inter-graph gap on 4090, bit-exact).
  - **C5/C6/C7/C8**: chunked prefill/draft clamps, `MUSE_OPT_KV_MAX_COLUMNS`, budget-clamped KV growth, managed-memory safety fallback, and hybrid prompt-lookup speculation (`K=15` default).
- **Double-buffered DMA staging interposer (`scripts/muse_dma_stage.cpp` v3):**
  - Zero-link-dependency `LD_PRELOAD` CUDA Driver + Runtime API interposer with dynamic `MUSE_OPT_DMA_STAGE_SLOT_MB` (`76 MiB × 2 = 152 MiB` ring for `down_proj`-only, `144 MiB × 2` for full MLPs), `MUSE_OPT_DMA_STAGE_RING_SLOTS=2|3`, and `MUSE_OPT_DMA_STAGE_EARLY_FORK=1` (overlaps Layers `0..k` with Bundle #0 prefetch, `100%` in-graph prefetch hit rate, bit-exact).
- **Architecture-specific kernel & export patchers:**
  - `sm_120` (RTX 5090): `patch_executorch_export_nvfp4_d1.py`, `patch_executorch_export_f1_sm120.py`, `patch_executorch_export_f2_sm120.py` (hardware `cvt.rn.f16x2.e2m1x2`, fused `qkv_proj` + `gate_up` SwiGLU, pinned cold-L2 `split_k=2/4`, 1-pass `postnorm_res_rmsnorm_nvfp4_quant`, INT8 `W4-conv`).
  - `sm_86`/`sm_89` (RTX 3090/4090): `patch_executorch_export_d1.py`, `patch_executorch_export_f2_sm89.py` (fixes `draft.fc` `K=33280` `_dequant_matmul` fallback for `6.03×` speedup + dedicated `fractional_q4` fused `gate_up` SwiGLU).
- **Benchmarks & tooling:**
  - [scripts/bench_coding_agent.py](scripts/bench_coding_agent.py) — reusable 6-turn growing-context coding-agent benchmark (`--compare` markdown diff tables).
  - [scripts/bench_muse.py](scripts/bench_muse.py) — standardized single-turn TTFT/TTIT/verify-step suite.
  - [scripts/train_dflash_lora_pilot.py](scripts/train_dflash_lora_pilot.py) — standalone PyTorch DFlash-2 LoRA distillation trainer (Track 2 pilot concluded cleanly at `gate_passed=False`; see logs).

---

## Docs
- [docs/DRAFTER_OPT_LOG.md](docs/DRAFTER_OPT_LOG.md) — full thesis ledger, `nsys` breakdowns, reconciled spend, and local RTX 5080 tuning results.
- [docs/OVERNIGHT_RESULTS.md](docs/OVERNIGHT_RESULTS.md) — Wave 1–4 3090/4090/5080/5090 progression and summaries.
- [docs/BENCHMARK_SPEC.md](docs/BENCHMARK_SPEC.md) — benchmark workloads, roofline math, and quality-parity gates.
- [docs/CLOUDRUN_GUIDE.md](docs/CLOUDRUN_GUIDE.md) — Vast.ai + Backblaze B2 job runner guide.

## Local CPU Verification
```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q
```
