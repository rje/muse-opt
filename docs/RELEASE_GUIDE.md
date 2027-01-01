# Smiddy Release Guide

Checklist for publishing an attested Linux & Windows release of **`smiddy`** (`https://github.com/rje/smiddy`).

## 1. Release Artifacts (`<release_tag>`)

Built strictly via manual `workflow_dispatch` in [release-native.yml](../.github/workflows/release-native.yml) (`sm_86;89;120a`, static `cudart`, `GLIBC <= 2.35`, zero Python):

| Artifact | Platform | Contents |
|---|---|---|
| `smiddy-linux-x86_64-glibc235.tar.gz` | Linux x86_64 (`glibc >= 2.35`, AVX2) | `smiddy`, `libsmiddy_engine.so`, `SHA256SUMS` |
| `smiddy-windows-x86_64.zip` | Windows x64 (VC++ Redist 2015–2022) | `smiddy.exe`, `smiddy_engine.dll`, `SHA256SUMS` |
| `SMIDDY_SHA256SUMS` | All | Combined SHA-256 manifest + GitHub SLSA attestation |

**Model weights (auto-downloaded on first `smiddy run <preset>`):**
- Four first-class presets via `smiddy models` / `smiddy run glimmer15|qwen4|gemma4|qwen3-coder` (100% pure `.safetensors`, zero `.ptd` dependency).
- Glimmer 1.5 safetensors: https://huggingface.co/rjevans/Muse-Glimmer-1.5-30B-NVFP4 (`model.safetensors`, `17.4 GB`; optional `vision.safetensors`, `1.66 GB` with `--vision`)
- Glimmer 1.5 tokenizer: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4 (`tokenizer.json`, `28 MB`)

## 2. Pre-Release Verification Checklist

1. Rust unit & e2e tests:
   ```bash
   CUDA_VISIBLE_DEVICES="" cargo test --manifest-path native/smiddy-serve/Cargo.toml
   ```
2. Python CPU-only test suite:
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q
   ```
3. Native C++/CUDA engine build (`sm_86;89;120a`, `SMIDDY_ENABLE_PDL=ON`) — 0 warnings, ZERO `libcublas`, `weight_archive_test` 100% PASS, local smoke test (`smiddy_default_config`, `smiddy_engine_create_ex`, `S=1` vs `PP2` exactness).
4. **Model spec audit (required for any added/changed preset — see [MODEL_ONBOARDING.md](MODEL_ONBOARDING.md)):**
   ```bash
   python3 scripts/audit_model_spec.py /path/to/model_dir [...]
   ```
   Every `[WARN]` must be resolved or explicitly documented.
5. **Automated release gate — MUST pass 100% across ALL supported presets (zero failures allowed before tagging):**
   ```bash
   python3 scripts/release_gate.py --models glimmer15,qwen4,gemma4,qwen3-coder --check-parity \
     --out /mnt/data/smiddy/runs/local-5080/release_gate.json
   ```
   Includes drafter verification, thinking/TTFAT separation (incl. explicit `reasoning_effort=low` on `gemma4`), live OpenAI `tools` round-trip (non-streaming + streaming SSE), live `/v1/responses` check, 4K prefix cache, **16K multi-turn (`>512`-tok Turn 3 ring wrap) prefix cache**, VRAM/RSS/decode floors, `T>0` sampled spec-decode + penalties, and same-process exact greedy parity vs `prefix_cache=false`.
6. **Zero-flag user smoke test & installer check:** Boot `smiddy serve <preset>` with no override flags on the target VRAM tier, confirm healthy startup/context/headroom, and verify `smiddy update --check` + `install.sh` / `install.ps1` mock-HTTP CI passes.
7. Validate `docs/index.html` parses cleanly with zero unclosed tags.
8. Verify no Vast.ai instances remain active (`python3 scripts/check_vast_budget.py --require-idle`) and `git status -s` is clean.

## 3. Publishing Steps

Trigger the manual workflow on `main`:
```bash
gh workflow run release-native.yml --ref main \
  -f release_tag=v3.2.0 \
  -f publish_release=true \
  -f cuda_archs="86;89;120a"
```

Verify downloaded artifacts with GitHub SLSA provenance (`gh >= 2.49`):
```bash
gh attestation verify smiddy-linux-x86_64-glibc235.tar.gz --repo rje/smiddy
gh attestation verify smiddy-windows-x86_64.zip --repo rje/smiddy
```

*(Legacy ExecuTorch shell-script worker builds live in `.github/workflows/release-attested.yml` and are also `workflow_dispatch`-only.)*
