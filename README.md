# smiddy

**One-command, zero-Python CUDA inference for Qwen4, Gemma-4, Qwen3 & Muse Glimmer 1.5 on everyday RTX GPUs.**

> Project page: **[https://rje.github.io/smiddy/](https://rje.github.io/smiddy/)** · Version: **`v3.0.0`** · License: **Apache-2.0**

`smiddy` is a standalone C++/CUDA engine (`native/smiddy-engine/`, **zero `libcublas`**, `sm_86 / sm_89 / sm_120a`) and Rust OpenAI-compatible server (`native/smiddy-serve/`) built for fast, low-VRAM inference of 30B–35B 4-bit models across single- and dual-GPU NVIDIA RTX 30/40/50 rigs — with zero Python, PyTorch, or CUDA toolkit install required.

---

## Supported Models & Quantization Provenance

| Preset | Model | Target Weights | Quant Status | Companion Drafter / Notes | Disk | VRAM (Min / Res.) | Host RAM |
|---|---|---|---|---|---|---|---|
| **`qwen4`** | Qwen4-35B-A3B | [`rjevans/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/rjevans/Qwen4-35B-A3B-NVFP4) | **Custom NVFP4** *(upstream BF16/FP8 only)* | `RadixArk/Qwen4-35B-A3B-Dflash2` + `Qwen/Qwen4-35B-A3B` `tokenizer-compat/` | `~43 GB` | `12 GB+` / `~20.0 GiB` | **`64 GB+`** *(22 GB PLE n-gram table)* |
| **`gemma4`** | Gemma-4-31B-IT | [`rjevans/Gemma-4-31B-IT-NVFP4`](https://huggingface.co/rjevans/Gemma-4-31B-IT-NVFP4) | **Custom NVFP4** *(upstream BF16/FP8 only)* | `google/gemma-4-31b-it-assistant` (4L MTP); W4A16 on `sm_120a` | `~21 GB` | `12 GB+` / `~18.6–20.7 GiB` | `32 GB+` (`64` rec.) |
| **`qwen3`** | Qwen3-30B-A3B | [`nvidia/Qwen3-30B-A3B-FP4`](https://huggingface.co/nvidia/Qwen3-30B-A3B-FP4) | **Stock Upstream** | `RedHatAI/Qwen3-30B-A3B-speculator.dflash` (5L DFlash) | `~18 GB` | `12 GB+` / `~17.6 GiB` | `32 GB+` (`64` rec.) |
| **`glimmer15`** | Muse Glimmer 1.5 (30B) | [`rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA`](https://huggingface.co/rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA) | **Exact Meta INT4** *(repacked `.ptd`)* | `meta-models/Muse-Glimmer-1.5-30B-INT4` tokenizer; up to 480K ctx, `--vision` | `~17.4 GB` | `10 GB+` / `~17.1–18.2 GiB` | `16–32 GB` |

*Why Qwen4 uses ~43 GB on disk while needing only ~20 GiB VRAM:* its 22 GB FP8 PLE n-gram embedding table stays memory-mapped in host RAM page cache (0 VRAM). Give Qwen4 **64 GB+ system RAM** for best throughput; 32 GB is tight.

---

## Quickstart

`smiddy run` (alias for `smiddy serve`) verifies your GPU (`sm_86+`) and NVIDIA driver (`>= 580`), downloads weights and companion drafter from HuggingFace with SHA-256 verification into `~/.cache/smiddy` (or `%LOCALAPPDATA%\smiddy`), and serves an OpenAI-compatible API at `http://127.0.0.1:8000/v1`:

```bash
# List built-in presets
./smiddy models

# Run any of the 4 supported models (auto-downloads target + drafter)
./smiddy run qwen4                 # model id: qwen4-35b-a3b
./smiddy run gemma4                # model id: gemma-4-31b-it
./smiddy run qwen3                 # model id: qwen3-30b-a3b
./smiddy run glimmer15             # model id: glimmer_1_5 (supports --vision, --sam-repo)

# Common options
./smiddy run qwen4 --context 131072 --no-assistant     # disable companion drafter
./smiddy run qwen4 --gpu-split all                     # dual-GPU layer-split PP (default)
SMIDDY_TP=1 ./smiddy run qwen4 --gpu-split all         # opt-in dual-GPU TP=2 / EP=2
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "max_tokens": 4096,
    "messages": [{"role": "user", "content": "Write a thread-safe LRU cache in Rust."}]
  }'
```

**Environment knobs:**
- `SMIDDY_TP=1` — Opt-in dual-GPU TP=2 / EP=2 in `GenericEngine` (default OFF; PP remains default).
- `SMIDDY_TP_AR_CTAS=16` — `1..32` CTAs for TP=2 disjoint-slice ping-pong BF16 AllReduce.
- `SMIDDY_W4A4=0|1` — Override `sm_120a` W4A4 activations (auto-disabled on Gemma-4 to preserve outliers).
- `SMIDDY_KV_Q4=0` — Use INT8 KV cache instead of default Q4 in `GenericEngine`.
- `SMIDDY_HOME` / `--home <DIR>` — Override model cache directory; optional `HF_TOKEN` for HF rate limits.

---

## Hardware Requirements

- **GPU & Driver:** NVIDIA RTX 30/40/50 (`sm_86+`; A6000 & L40S covered), **driver `>= 580`** (`595+` recommended). RTX 20-series (`sm_75`), A100 (`sm_80`), and AMD GPUs are not supported by the prebuilt binary.
- **OS:** Linux `x86_64` (`glibc >= 2.35`, AVX2 CPU) or Windows x64 (VC++ Redistributable 2015–2022).

| Tier | Example Cards | Residency | Host RAM (Min / Rec.) | PCIe Impact |
|---|---|---|---|---|
| **12 GB** | RTX 3060, 4070, 5070, 3080 Ti | Hot-expert LRU pool / async MLP offload (32K–128K) | `32 GB / 64 GB` | **High** (Gen4 x16 > Gen3 x16 / x4) |
| **16 GB** | RTX 4060 Ti 16G, 5060 Ti 16G, 5080 | Partial offload pool (32K–128K; 256K Glimmer) | `32 GB / 64 GB` | **Moderate–High** (Gen5 x16 ≈ 2× Gen4 x16) |
| **24–32 GB** | RTX 3090, 4090, 5090 | **100% VRAM-resident** across all 4 models | `32 GB / 64 GB` | **None** for decode |
| **Dual 12 GB** | 2× RTX 3060 (24 GB total) | PP: full 32K resident (`8.7–9.6 GiB/GPU`) | `32 GB / 64 GB` | **Low** (PP) / **High** (`SMIDDY_TP=1`) |
| **Dual 24 GB+** | 2× RTX 3090 / 4090 / 5090 | **100% resident** (128K+) in PP & `SMIDDY_TP=1` | `32 GB / 64 GB` | **None** (PP) / **Moderate** (`SMIDDY_TP=1`) |

*(Desktop GPU tip: when a display/browser shares a 12–16 GB card, start with `--context 32768` or `65536` for Glimmer 1.5.)*

---

## Measured Benchmarks (`v3.0.0`)

### Single-GPU Matrix (Greedy `temp=0`, Q4 KV; All `smiddy` Runs NIAH **PASS**)

Format: `short med / bat tok/s` (`prefill` · `d@24K` or `d@96K`).

| GPU | Qwen4-35B-A3B (128K*) | Gemma-4-31B-IT (32K / 128K) | Qwen3-30B-A3B (32K) | Glimmer 1.5 (32K) |
|---|---|---|---|---|
| **RTX 5090** (32 GB, Sprint 9) | **`688.4 / 859.6`** (`14,244` · d@96K **`600.4` PASS**, `20.0 GiB`; `llama.cpp`: `202.1` / `168.0`) | **`175.4 / 219.7`** (`3,092` · d@24K **`168.2`**, d@96K `57.4` PASS; `llama.cpp`: **FAIL**) | **`545.8 / 766.7`** (`9,621` · d@24K **`349.7` PASS**, `17.6 GiB`; `llama.cpp`: `286.7` / `73.4`) | **`105.5 / 121.2`** (`9,207` · d@24K **`431.1` PASS**, `14.8 GiB`) |
| **RTX 4090** (24 GB) | **`603.4 / 627.5`** (`8,795` · d@24K `403.0`, d@96K **`444.3` PASS**; `llama.cpp`: `154.2` / `135.1`) | **`100.0 / 118.2`** (`2,229` · d@24K **`101.7`**, d@96K `45.2` PASS; `llama.cpp`: **FAIL**) | **`374.6 / 433.9`** (`6,476` · d@24K **`239.6` PASS**; `llama.cpp`: `260.5` / `138.4`) | **`62.6 / 64.9`** (`4,758` · d@24K **`259.1` PASS**, `15.0 GiB`) |
| **RTX 3090** (24 GB) | **`391.7`** (`5,193` · d@96K **`277.3` PASS**; `llama.cpp`: `132.9` / `113.1`) | **`58.5 / 68.4`** (`1,046` · d@24K **`53.6`**, d@96K `23.0` PASS; `llama.cpp`: **FAIL**) | **`238.4 / 305.1`** (`2,708` · d@24K **`148.2` PASS**; `llama.cpp`: `219.9` / `83.5`) | **`34.1 / 34.8`** (`1,528` · d@24K **`124.9` PASS**, `14.9 GiB`) |
| **RTX 5080** (16 GB, local probe*) | **`187.4`** (`3,772` · d@24K `133.2`, d@96K `114.4`) | **`60.0`** (`1,099` · d@24K `39.1`) | **`103.6`** (`3,063` · d@24K `65.8`) | **`274–743`** (`256K off=15`, `52/60` SWE-bench) |
| **RTX 3060** (12 GB, 32K*) | **`156.8`** (`2,153` · d@24K **`130.5` PASS**, `11.4 GiB`; `llama.cpp`: `8.7`, **18.0×**) | **`9.7 / 12.1`** (`340` · d@24K **`11.9` PASS**; `llama.cpp`: `1.8`, **FAIL**) | **`121.3 / 166.5`** (`1,248` · d@24K **`58.8` PASS**; `llama.cpp`: `12.4`, **9.8×**) | **`6.1 / 6.6`** (`612` · d@24K **`25.0` PASS**, `9.9 GiB`) |

*RTX 3060 ran at 32K; RTX 5080 Qwen4/Gemma-4/Qwen3 figures are direct C-API `probe_spec_stats.py` measurements.*

### Dual-GPU Matrix (`2×3060` PP & `2×3090` PP vs Opt-In `SMIDDY_TP=1`)

| Rig & Model | Engine | Short med / bat | Prefill | d@24K | d@96K | Peak VRAM (Total: G0+G1) |
|---|---|---:|---:|---:|---:|---:|
| **2×3090** Qwen4 128K | smiddy PP (default) | `373.0 / 382.3` | `4,293` | `322.4 PASS` | `306.9 PASS` | `20.2 GiB` (`9.8+10.3`) |
| **2×3090** Qwen4 128K | **smiddy TP=2 (`SMIDDY_TP=1`)** | **`442.1 / 450.8`** | `4,295` | **`318.7 PASS`** | **`312.8 PASS`** | **`20.6 GiB`** (`10.6+10.0`) |
| **2×3090** Qwen4 128K | QEngine TP=2 | `523.6 / 523.6` | `5,693` | `276.9 PASS` | `299.1 PASS` | `45.0 GiB` (`22.5+22.5`) |
| **2×3090** Qwen4 128K | `llama.cpp` (`-sm layer`) | `125.7 / 125.9` | `4,636` | `116.6 PASS` | `106.5 PASS` | `24.0 GiB` (`11.8+12.2`) |
| **2×3090** Gemma-4 32K/128K | smiddy PP (default) | `64.7 / 72.1` | `1,620` | `47.6 PASS` | `16.5 PASS` | `20.8 GiB` (`9.9+10.9`) |
| **2×3090** Gemma-4 32K/128K | **smiddy TP=2 (`SMIDDY_TP=1`)** | **`82.0 / 105.7`** | `1,044` | **`88.2 PASS`** | **`36.2 PASS`** | **`21.6 GiB`** (`11.5+10.1`) |
| **2×3090** Gemma-4 32K/128K | `llama.cpp` (`-sm layer`) | `39.5 / 39.5` | `1,672` | `32.0 FAIL` | `21.2 FAIL` | `24.2 GiB` (`12.0+12.2`) |
| **2×3090** Qwen3 32K | smiddy PP (default) | `264.5 / 344.9` | `2,844` | `162.5 PASS` | — | `17.7 GiB` (`8.6+9.0`) |
| **2×3090** Qwen3 32K | **smiddy TP=2 (`SMIDDY_TP=1`)** | **`301.0 / 380.2`** | **`3,367`** | **`200.5 PASS`** | — | **`17.8 GiB`** (`9.1+8.7`) |
| **2×3090** Qwen3 32K | `llama.cpp` (`-sm layer`) | `207.6 / 209.6` | `5,338` | `80.7 PASS` | — | `19.1 GiB` (`9.8+9.3`) |
| **2×3060** Qwen4 32K | smiddy PP *(vs `llama.cpp` `67.3`)* | **`156.1`** | `1,666` | **`132.4 PASS`** | — | `18.9 GiB` (`9.6+9.2`) |
| **2×3060** Gemma-4 32K | smiddy PP *(vs `llama.cpp` `17.1` FAIL)* | **`26.4 / 43.2`** | `651` | **`22.1 PASS`** | — | `18.1 GiB` (`8.8+9.3`) |
| **2×3060** Qwen3 32K | smiddy PP *(`llama.cpp` OOM)* | **`138.9 / 168.7`** | `1,161` | **`67.3 PASS`** | — | `17.1 GiB` (`8.7+8.4`) |
| **2×3060** Glimmer 1.5 32K | smiddy PP | **`15.1`** | `604` | **`60.1 PASS`** | — | `15.3 GiB` (`7.5+7.7`) |

*(Note: `2×3090` TP=2 ran on an `x8/x8` PCIe host over mapped pinned host buffers; Qwen4 TP=2 beats QEngine TP=2 at 24K and 96K depth while using under half the VRAM.)*

### Glimmer 1.5 RTX 5090 Reference Comparison (HTTP Suite, Decimal GB)

| Engine (RTX 5090, 32 GB) | 32K Agent Wall / Edit | 480K Prefill | 480K Decode | Peak VRAM | Needles |
|---|---|---|---|---|---|
| **`smiddy`** (`K8V4`, `400W`, HTTP) | **`8.62s`** (`1,986 tok/s` edit) | **`7,511 tok/s`** (`63.9s`; `600W`: `10,690`) | **`271–369 tok/s`** (`19.9 ms/step`) | **`19.5 GB`** (`18.2 GiB`) | **`18/18`** |
| **Basalt `v0.12.0`** (`int8`/`nvfp4`, `400W`) | `14.96s` (`292 tok/s` edit) | `3,105 tok/s` (`154.7s`) | `145–200 tok/s` (`33.1 ms/step`) | `21.3 GB` (`19.8 GiB`) | `18/18` |
| **`llama.cpp` `b13714`** (`Q4_K`, `q4_1` KV) | `39.02s` (`142 tok/s` edit) | `2,208 tok/s` (`240K`) | — | `19.0 GB` (`256K`) | `12/12` (`240K`) |
| **Meta stock `0.1.0rc7`** (`muse-inference`) | `51.44s` (`193 tok/s` edit) | `2,423 tok/s` | `105–126 tok/s` | `25.6 GB` | `18/18` |

---

## Build From Source

Requires CMake `>= 3.22`, Ninja, CUDA Toolkit `13.2`, C++20 compiler, and Rust stable:

```bash
git clone https://github.com/rje/smiddy.git && cd smiddy
cmake -S native/smiddy-engine -B build-engine -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89;120a" \
  -DSMIDDY_ENABLE_PDL=ON
cmake --build build-engine --target smiddy_engine -j
cargo build --release --manifest-path native/smiddy-serve/Cargo.toml
# Copy build-engine/libsmiddy_engine.so (or smiddy_engine.dll) next to target/release/smiddy
```

*(Verification: `CUDA_VISIBLE_DEVICES="" cargo test --manifest-path native/smiddy-serve/Cargo.toml && CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q`)*

---

## Documentation

- **[docs/ENGINE_COMPARISON_RESULTS.md](docs/ENGINE_COMPARISON_RESULTS.md)** — RTX 5090 shootout vs Basalt, `llama.cpp`, and Meta stock.
- **[docs/HARDWARE_MATRIX_V13.md](docs/HARDWARE_MATRIX_V13.md)** — Full 14-card Glimmer 1.5 PCIe bandwidth reference.
- **[docs/LOOPING_EFFORT_RESULTS.md](docs/LOOPING_EFFORT_RESULTS.md)** — Effort sweep & latent looping study (legacy ExecuTorch stack).
- **[docs/UPSTREAM_PATCHES.md](docs/UPSTREAM_PATCHES.md)** — Legacy ExecuTorch / `muse-inference` patch registry.
- **[docs/RELEASE_GUIDE.md](docs/RELEASE_GUIDE.md)** — Release build and SLSA verification guide.

## License

Apache-2.0. Meta, Muse, Glimmer, Qwen, and Gemma are trademarks of their respective owners; no affiliation implied.
