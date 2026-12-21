# muse-opt

Performance optimization lab for Meta's **`muse-inference`** stack running **Muse Glimmer 1.5 (30B dense VLM)** on real consumer GPUs, focused on minimizing **TTFT** (Time to First Token) and **TTIT / ITL** (Inter-Token Latency).

## Target Hardware Ladder (Bottom-Up)
We start on the hardest, most common consumer 24 GB card and climb upward so wins help average users first:
1. **`RTX 3090`** (24 GB, Ampere `sm_86`, `936 GB/s`, `~$0.10–$0.22/hr` on Vast) — **Start here.** No native NVFP4; runs INT4 right against the ~22 GiB VRAM ceiling.
2. **`RTX 4090`** (24 GB, Ada `sm_89`, `1,008 GB/s`, `~$0.25–$0.40/hr` on Vast) — validates Ada (`sm_89`), also transfers to RTX 6000 Ada.
3. **`RTX 5090`** (32 GB, Blackwell `sm_120`, `1,792 GB/s`, `~$0.45–$0.65/hr` on Vast) — validates native `NVFP4` path with zero regressions.

## Docs (Start Here)
- [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) — research & optimization roadmap (Phase 0 baseline/roofline through Phase 4 multi-GPU validation) + operational rules.
- [docs/CLOUDRUN_GUIDE.md](docs/CLOUDRUN_GUIDE.md) — how to run on Vast.ai + Backblaze B2 (and Colab) via `cloudrun`, credential reuse, on-demand vs preemptible rules, and weight caching.
- [docs/BENCHMARK_SPEC.md](docs/BENCHMARK_SPEC.md) — standardized TTFT + ITL benchmark workloads, roofline math, and quality-parity gates.

## Quick Verification (Local CPU Only)
```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml offers bench-3090-baseline
```

> **Local GPU warning:** Do **not** use the local RTX 6000 Ada GPU until RMA replacement is confirmed. Always run local tests with `CUDA_VISIBLE_DEVICES=""`.
