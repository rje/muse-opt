# muse-opt

Lossless performance optimization lab for Meta's **`muse-inference`** stack running **Muse Glimmer 1.5 (30B dense VLM)** with DFlash-2 speculative decoding across consumer GPUs (**RTX 3090, RTX 4090, RTX 5080 16 GB, and RTX 5090**).

Every kept optimization is **zero-regression** (`GSM8K 98.0%`, `100.0%` on `f2-sm89-v9`), **bit-exact where applicable** (runtime/DMA changes verified by greedy SHA-256), and evaluated on real multi-turn, prefix-cached coding-agent sessions ([scripts/bench_coding_agent.py](scripts/bench_coding_agent.py)) in addition to standard single-turn benchmarks.

---

## Verified Results Summary

| GPU | Recommended Stack | Headline Gain vs Stock / Initial Working Baseline | GSM8K (`n=50`) |
|---|---|---|---|
| **RTX 5090** (32 GB, `sm_120`) | `glimmer15-f2-sm120-v4` + `workers/c9` (`ASYNC=1`) | `-682.8 µs/step` net kernels vs `f1-v3`; GPU decode **`16.42 → 15.22 ms/s (-7.3%)`**; cached Turn-2+ TTFT **`-4.2%`**; `-110 MB` `.ptd`; exact `44.7 MB` KV | **`98.0%`** |
| **RTX 4090** (24 GB, `sm_89`) | `glimmer15-d1-sm89-v7` + `workers/c9` (`ASYNC=1`) | Draft **`-28.3%`**, inter-graph gap **`-21.5%`**; 16k→23k coding-agent wall **`33.25 → 28.56 s (-14.1%)`**, decode **`+22.7%`**, TTIT **`-18.5%`** *(alt: `f2-sm89-v9` hits `100.0%` GSM8K, `-110.7 MB` `.ptd`)* | **`98.0%`** |
| **RTX 3090** (24 GB, `sm_86`) | `glimmer15-d1-sm86-v7` + `workers/c9` (`ASYNC=1`) | Draft **`-32.5%`** (`draft.fc` `6.03×` faster); verify step **`-6.8% to -11.4%`**; decode **`+9.9% to +33.3%`** (`med_code 108.3 → 144.4`, `reasoning 172.5 → 209.0 tok/s`) | **`98.0%`** |
| **RTX 5080** (16 GB, `sm_120`, PCIe Gen5 x16) | Stock `cuda-nvfp4-text` + **`workers/c10`** (`INPLACE_REWIND=1` + `ASYNC=1`) + `libmuse_dma_stage.so` v2 | **6-turn 16k→23k coding-agent:** wall **`123.98 → 79.12 s (-36.2%)`**, cached Turn-2+ TTFT **`5,711 → 714 ms (-87.5%, 8.0× faster)`** @ `80.1%` hit ratio & **`0` extra KV columns (`-1.2 GB` VRAM)**, decode **`42.7 → 55.2 tok/s (+29.3%)`**, `vstep 95.3 → 82.5 ms` *(and `32k→40k` agent fits in `15.4 GiB` w/ `0.50–1.04 s` cached TTFT!)* | **`96.0%`** *(prior 16 GB profile)* |

---

## Quickstart: Local 16 GB RTX 5080 (PCIe Gen5 x16)

1. Build the patched worker (CPU-only Docker, glibc `2.34`) + `libmuse_dma_stage.so` v2:
   ```bash
   bash scripts/build_worker_local.sh --patcher scripts/patch_executorch_c10.py
   ```
2. Launch with [scripts/serve_local_5080.sh](scripts/serve_local_5080.sh) (auto-detects `/mnt/data/muse-opt/venvs/muse`, sets `HF_HOME`, and applies `GLIBC_TUNABLES=glibc.rtld.execstack=2` for Ubuntu glibc `2.43+`):
   ```bash
   # Default balanced 256K (14 MLPs, 15.1 GiB @ 23K / 15.4 GiB @ 40K, 82.3s 16K agent)
   bash scripts/serve_local_5080.sh --profile balanced-256k

   # Fastest 128K (12 MLPs, 79.1s 16K agent, 714 ms cached TTFT, 119-127 tok/s code_edit)
   bash scripts/serve_local_5080.sh --profile fast-128k

   # Multi-branch / >2048-tok-turn prefix caching (18 MLPs, prefix_cache=1)
   bash scripts/serve_local_5080.sh --profile agent-cached

   # 512K headroom (18 MLPs, prefix_cache=0)
   bash scripts/serve_local_5080.sh --profile deep-512k
   ```

---

## Key Upstreamable Deliverables

- **Runtime patch stack (`scripts/patch_executorch_c10.py`):**
  - `MUSE_OPT_INPLACE_REWIND=1` (**C10**): zero-column, zero-copy in-place session KV rewind on `Executor` / `Runner` / `MuseGlimmerCudaDFlashExecutor` / `ServingRuntime` — delivers `80–98.5%` multi-turn cache hits (`0.4–1.0 s` TTFT) without duplicating KV columns (`-1.2 GB` VRAM saved).
  - `MUSE_OPT_ASYNC_GRAPH_EXEC=1` (**C9**): skips redundant trailing `cudaStreamSynchronize` in `CudaGraphPhase::Replay` (`-21.5%` inter-graph gap on 4090, bit-exact).
  - **C5/C6/C7/C8**: chunked prefill/draft clamps, `MUSE_OPT_KV_MAX_COLUMNS`, budget-clamped KV growth, managed-memory safety fallback, and hybrid prompt-lookup speculation (`K=15` default).
- **Double-buffered DMA staging interposer (`scripts/muse_dma_stage.cpp` v2):**
  - Zero-link-dependency `LD_PRELOAD` CUDA Driver + Runtime API interposer (`144 MiB × 2` staging ring, `cudaStreamBeginCapture` / `cudaStreamEndCapture` hooks, `_ptsz` hooks, `100%` in-graph lookahead prefetch hit rate, bit-exact).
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
