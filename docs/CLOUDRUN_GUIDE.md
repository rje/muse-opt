# Cloud Runs Guide (`cloudrun` on Vast.ai + Backblaze B2)

This repo carries the project-agnostic **`src/cloudrun/`** supervisor and **`scripts/colab_run.py`** runner copied cleanly from `jepamath` (`d67016e`). It rents Vast.ai GPUs with hard spend/time caps, verified instance destruction, and Backblaze B2 durable storage.

All commands run from the repo root (`/home/rje/src/python/muse-opt`) with `PYTHONPATH=src`.

## 1. One-Time Setup Before Your First `cloudrun launch`

1. **Credentials (already configured locally, reused safely):**
   - [cloud/cloudrun.toml](../cloud/cloudrun.toml) points to your existing `~/.config/microlab/vast.env` and `~/.config/microlab/b2_checkpoints.env`, isolated under B2 prefix `muse-opt/` inside bucket `microlab-checkpoints`, with local ledger state in `/mnt/data/muse-opt/cloud/state`.
2. **GitHub remote (REQUIRED for `cloudrun launch`):**
   - `cloudrun`'s `onstart` script fetches the exact pushed commit unauthenticated from:
     `https://codeload.github.com/<repo>/tar.gz/<commit>`
   - Before running `launch`, create a **public** GitHub repo `rje/muse-opt` (or update `repo = "..."` in [cloud/cloudrun.toml](../cloud/cloudrun.toml)) and push your branch.
   - **If you want `muse-opt` to stay private:** update `supervisor.py` (and `colab_run.py`) to upload `git archive HEAD | gzip` to B2 under `runs/<job>/code-<sha>.tar.gz` and download it via `cloudrun.transfer` instead of `codeload.github.com` (zero GitHub tokens needed on rented boxes).

## 2. Everyday Commands

```bash
# 1. Inspect live Vast.ai offers matching a job spec (read-only, $0)
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml offers bench-3090-baseline

# 2. Run full pre-rental dry check (B2 creds, git push check, offer ranking; rents nothing)
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml plan bench-3090-baseline

# 3. Launch supervised run (RENTS — enforces hard max_spend & max_hours caps)
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml launch bench-3090-baseline --yes

# 4. Monitor progress & shipped logs
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml status bench-3090-baseline
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml logs bench-3090-baseline

# 5. Pull results from B2 locally
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml pull bench-3090-baseline /mnt/data/muse-opt/runs/bench-3090-baseline

# 6. Safety check: verify ZERO boxes are left running
PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml instances
```

## 3. On-Demand vs Interruptible Strategy for `muse-opt`

- **Use `interruptible = false` (on-demand) for `RTX 3090` / `4090` benchmarks & profiling:**
  - `RTX 3090` on-demand on Vast is typically `~$0.14–$0.22/hr` (`RTX 4090` `~$0.28–$0.40/hr`).
  - Pulling a ~18–22 GB model + compiling/warming up Helion/CUDA graphs takes several minutes; preemptions waste more money re-pulling weights than the 3–5¢/hr bid discount saves.
  - All three starter TOMLs (`cloud/jobs/bench-{3090,4090,5090}-baseline.toml`) default to **`interruptible = false`** with tight spend caps (`$0.75` / `$1.00` / `$1.25`).
- **Interactive kernel/profiler iteration (SSH):**
  - When iterating rapidly on `nsys` traces or Helion kernels, you can rent a single on-demand `RTX 3090` via Vast CLI / `cloudrun.vast` API, iterate over SSH, and ALWAYS destroy it (and verify via `python3 -m cloudrun instances`) when done.
  - Once an optimization is ready, commit + push and run `cloudrun launch bench-3090-baseline --yes` (and `4090` / `5090`) to get clean, reproducible, B2-archived before/after benchmark JSONs.

## 4. Caching Model Weights (Save Time & Bandwidth)

Pulling `glimmer_1_5` (~18–22 GB) from Hugging Face on every box is slow on low-bandwidth hosts and can add bandwidth cost on Vast:
- **Filter hosts for cheap bandwidth & fast downlink:** Starter TOMLs set `min_inet_down_mbps = 1000`, `min_disk_gb = 80`, and `exclude_geo = ["CN", "China", "Alberta"]`. `cloudrun` automatically includes per-GB bandwidth cost in offer ranking.
- **Optional B2 weight mirror:** Once you know the exact cache directory `muse-inference pull glimmer_1_5` populates, you can push it once to B2 (`python3 -m cloudrun push-data <local_dir> data/glimmer_1_5`) and attach `[[data]]` in job TOMLs so every new box pulls weights via `cloudrun.transfer`'s fast parallel S3 downloader (note: watch Vast host `$/GB` download cost if pulling 20 GB repeatedly!).

## 5. Starter Job Specs

| Job TOML | GPU | Max Rate | Hard Spend Cap | Purpose |
| --- | --- | ---: | ---: | --- |
| [bench-3090-baseline.toml](../cloud/jobs/bench-3090-baseline.toml) | `RTX 3090` (24 GB, `sm_86`) | `$0.25/hr` | `$0.75` | Primary consumer baseline & profiling |
| [bench-4090-baseline.toml](../cloud/jobs/bench-4090-baseline.toml) | `RTX 4090` (24 GB, `sm_89`) | `$0.45/hr` | `$1.00` | Ada `sm_89` validation |
| [bench-5090-baseline.toml](../cloud/jobs/bench-5090-baseline.toml) | `RTX 5090` (32 GB, `sm_120`) | `$0.65/hr` | `$1.25` | Blackwell `NVFP4` validation |

## 6. Hard Cost & Safety Rules
- **Respect the `$20.00` Vast credit pause floor** (`credit - max_spend >= $20.00`).
- **Always check `python3 -m cloudrun instances` after every run or interruption.**
- **Never run `muse-inference` or PyTorch GPU code on the local RTX 6000 Ada** (pending PNY RMA); always pass `CUDA_VISIBLE_DEVICES=""` locally.
