# Release Guide

Checklist for publishing a clean community release of **`muse-opt`** (GitHub Release + HuggingFace artifact mirror + upstream PRs).

## 1. Release Artifacts

Published publicly:
- **GitHub Release (`v1.0-frontier`):** https://github.com/rje/muse-opt/releases/tag/v1.0-frontier (`workers/c16` binaries, `executorch_c16.patch`, `SHA256SUMS`)
- **HuggingFace Models (Apache-2.0):** https://huggingface.co/rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA (`sm120/`, `sm89/`, `sm86/`, `SHA256SUMS`, `LICENSE`, `USAGE_POLICY.md`)

| Artifact | Arch | HF Path / B2 Path | Target GPUs |
|---|---|---|---|
| `workers/c16` (`muse_glimmer_batching_worker`, `libmuse_dma_stage.so`, shims, `GLIBC_2.34`) | x86_64 Linux | GitHub Release `v1.0-frontier` · B2 `workers/c16/` | All GPUs (default `L=0`, `SAM-in-Tree`, `draft_prefetch=1`, Anchor-Pinned KV Tiering) |
| `glimmer15-f3-frontier-sm120-v1` | `sm_120` (Blackwell) | HF `sm120/` · B2 `artifacts/glimmer15-f3-frontier-sm120-v1/` | RTX 5090, RTX 5080 16 GB, RTX 5070 12 GB |
| `glimmer15-f3-frontier-sm89-v1` | `sm_89` (Ada) | HF `sm89/` · B2 `artifacts/glimmer15-f3-frontier-sm89-v1/` | RTX 4090, RTX 4070 / 4070 Ti 12 GB |
| `glimmer15-f3-frontier-sm86-v1` | `sm_86` (Ampere) | HF `sm86/` · B2 `artifacts/glimmer15-f3-frontier-sm86-v1/` | RTX 3090, RTX 3060 12 GB |

> [!NOTE]
> Exported `.pte` / `.ptd` artifacts derive from Meta's `meta-models/Muse-Glimmer-1.5-30B-INT4` and `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`. Review the upstream model license terms before mirroring derived weights publicly on HuggingFace.

## 2. Pre-Release Verification Checklist

1. Run the full CPU-only test suite:
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q
   ```
2. Verify shell launcher syntax:
   ```bash
   bash -n scripts/serve_local_24gb.sh scripts/serve_local_5080.sh scripts/serve_local_12gb.sh \
     scripts/run_export_b2_sm86.sh scripts/run_exp_c16_frontier_24gb.sh
   ```
3. Confirm SHA-256 manifests match the benchmarked artifacts:
   - `workers/c16` (`muse_glimmer_batching_worker` + `libmuse_dma_stage.so`)
   - Each `artifacts/glimmer15-f3-frontier-sm{120,89,86}-v1/export_manifest.json`
4. Verify no Vast.ai instances are left running and secrets are not tracked:
   ```bash
   python3 scripts/check_vast_budget.py --require-idle
   git status -s
   ```

## 3. Publishing Steps

1. **Tag the GitHub release** matching the verified commit:
   ```bash
   git tag -a v1.0-frontier -m "muse-opt v1.0: f3-frontier + c16 across RTX 5090/5080/5070/4090/3090/3060"
   git push origin v1.0-frontier
   ```
2. **Upload worker binaries** (`workers/c16/`) to GitHub Release assets with a `SHA256SUMS` file (`libmuse_dma_stage.so`, `muse_glimmer_batching_worker`, `libaoti_cuda_shims.so`, `libextension_cuda.so`).
3. **Publish release notes** summarizing:
   - Headline Before vs. After table from `README.md`
   - Links to `docs/F3_FRONTIER_RESULTS.md`, `docs/C16_FRONTIER_RESULTS.md`, `docs/FRONTIER_12GB_AND_TTS_RESULTS.md`, `docs/FRONTIER_4090_3090_AND_CODET_RESULTS.md`, and `docs/LOOPING_EFFORT_RESULTS.md`
   - Recommended `reasoning_effort` settings (`medium`/`high` vs `xhigh`, `L=0` default)
4. **Upstream PR packaging** (see [UPSTREAM_PATCHES.md](UPSTREAM_PATCHES.md)):
   - PR 1: ExecuTorch `sm_120`/`sm_89`/`sm_86` kernel fusions + `fq4_w4a16` draft + `INT8` conv (`f1`/`f2`)
   - PR 2: ExecuTorch `forward_tree_{M}` + `TidalDecode-3L` + `XAttention` prefill (`f2_tree`/`f3_frontier`)
   - PR 3: `muse-inference` runtime (`inplace_rewind`, single-column KV, `async_graph_exec`, `SAM-in-Tree`, Anchor-Pinned KV Tiering)
   - PR 4: `libmuse_dma_stage.so` interleaved async double-buffered DMA staging + `draft_prefetch=1`
