# smiddy

**Hand-tuned, zero-Python CUDA inference for everyday RTX GPUs.**

> Project page: **[https://rje.github.io/smiddy/](https://rje.github.io/smiddy/)** · Latest release: **[`v2.0.1`](https://github.com/rje/smiddy/releases/tag/v2.0.1)**

`smiddy` is a standalone C++/CUDA engine (`native/smiddy-engine/`) and Rust OpenAI-compatible server (`native/smiddy-serve/`) built for fast, low-VRAM inference of Meta's **Muse Glimmer 1.5 (30B)** across single and multi-GPU NVIDIA RTX 30/40/50 rigs — up to **480K context**, with zero Python, PyTorch, or CUDA toolkit install required.

---

## Highlights

- **Compact native bundle (`v2.0.1`):** `~13.2 MiB` Linux tarball (`glibc >= 2.35`, AVX2 CPU) or `~12.3 MiB` Windows zip (`~37 MB` unpacked: `smiddy` + `libsmiddy_engine`, static `cudart`, GitHub SLSA provenance). Auto-downloads `17.4 GB` model weights on first run.
- **Exact Meta INT4 target weights:** We do not shrink Meta's INT4 target weights. Long-context speed uses quantized KV cache (`K8V4` / `NVFP4`), `TidalDecode-3L` sparse global attention above `16K`, and 2-bit Lloyd-Max draft MLPs (with tradeoffs noted below).
- **Strong coding-agent throughput:** **`52/60` (`86.7%`) SWE-bench Verified** (60-task subset @ `256K`) on a 16 GB RTX 5080 in **`87.2s/task` inf** (`2.06×` faster than our earlier `v32+v33` native prototype).
- **Zero-NCCL Multi-GPU (`--gpu-split auto`):** Layer-split pipeline parallelism across 2+ RTX 30/40/50 GPUs with **no NVLink required** (PCIe P2P or pinned host-RAM bounce, asymmetric VRAM splits like `0:34,1:18`, `0 GiB` offload RAM).
- **Instant thread switching & code suffix bursts:** Lazy host-RAM LRU KV prefix cache (`--kv-cache-ram-mb 4096`, `0` VRAM) + CPU Suffix Automaton (`--sam-repo`, `POST /v1/sam/ingest`, `DELETE /v1/sam`).

---

## Quickstart

**Linux (`x86_64`, `glibc >= 2.35`, AVX2 CPU):**
```bash
curl -LO https://github.com/rje/smiddy/releases/download/v2.0.1/smiddy-linux-x86_64-glibc235.tar.gz
tar -xzf smiddy-linux-x86_64-glibc235.tar.gz
./smiddy-linux-x86_64/smiddy serve
```

**Windows x64 (PowerShell, VC++ Redistributable 2015–2022):**
```powershell
Invoke-WebRequest -Uri https://github.com/rje/smiddy/releases/download/v2.0.1/smiddy-windows-x86_64.zip -OutFile smiddy-windows-x86_64.zip
Expand-Archive smiddy-windows-x86_64.zip -DestinationPath .
.\smiddy-windows-x86_64\smiddy.exe serve
```

**Test with `curl` (default model ID: `glimmer_1_5`):**
```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glimmer_1_5",
    "max_tokens": 4096,
    "reasoning_effort": "medium",
    "messages": [{"role": "user", "content": "Write a thread-safe LRU cache in Rust."}]
  }'
```

**Optional flags:**
```bash
# Multi-GPU layer split (auto-enabled when >=2 GPUs and GPU 0 < 22 GB)
./smiddy-linux-x86_64/smiddy serve --gpu-split auto
./smiddy-linux-x86_64/smiddy serve --gpu-split 0:34,1:18    # sums to 52 layers
./smiddy-linux-x86_64/smiddy serve --gpu-split single

# Repo-SAM index, host-RAM KV cache budget, Vision, desktop VRAM reduction
./smiddy-linux-x86_64/smiddy serve --sam-repo /path/to/repo --kv-cache-ram-mb 8192 --vision --context 65536
```

**Verify GitHub SLSA provenance (`gh >= 2.49`):**
```bash
gh attestation verify smiddy-linux-x86_64-glibc235.tar.gz --repo rje/smiddy
gh attestation verify smiddy-windows-x86_64.zip --repo rje/smiddy
```

### Prerequisites & Client Notes

- **GPU & Driver:** NVIDIA RTX 30/40/50 (`sm_86+`; A6000 & L40S covered), **driver `>= 580`** (`595+` recommended; verified automatically before download, `--skip-driver-check` to override).
- **Disk & Cache:** Auto-downloads **`17.4 GB`** (`sm120/aoti_cuda_blob.ptd` + `28 MB` `tokenizer.json`, SHA-256 verified) to `~/.cache/smiddy` (Linux) or `%LOCALAPPDATA%\smiddy` (Windows). Override with `--home <DIR>` or `SMIDDY_HOME`. `--vision` downloads a separate **`19.1 GB`** vision-enabled `.ptd` (+ `6 MB` `pos_embed.bin`). Locally converted `.safetensors` / `vision.safetensors` are also supported via `--data-path` / `--vision-path` (with `--no-auto-pull` if mixing custom files).
- **System RAM:** **16 GB min** (`24–32 GB` GPUs & dual-GPU), **32 GB recommended** (`10–12 GB` cards, `--vision`, or `--kv-cache-ram-mb 8192`).
- **OpenAI Clients (OpenCode, Cline, Continue, SDKs):** Base URL `http://127.0.0.1:8000/v1`, model `glimmer_1_5`, API key `dummy`. `reasoning_effort` accepts `low | medium | high | xhigh` (`medium` recommended); reasoning streams in `reasoning_content`; `temperature` defaults to `0.0`; omitted `max_tokens` defaults to `8192` (clamped to remaining context).
- **Desktop GPU VRAM tip:** 16 GB defaults (`256K`) leave only `~70–400 MiB` free (`68 MiB` alloc free on RTX 5080). If your display/browser/IDE shares the GPU, use `--context 65536` or raise `--offload-mlps`.
- **Vision & SAM endpoints:** `--vision` accepts `data:<mime>;base64,...` PNG/JPEG/WebP URIs (no HTTP URLs). `--sam-repo` indexes up to `4 MiB` total / `512 KiB` per file at startup; update live via `POST /v1/sam/ingest` and `DELETE /v1/sam`.

---

## Expected Performance & VRAM (`v2.0.1`)

All metrics below are greedy decode (`temp=0`) for **`Edit / Code / Prose / Reason`**, where `off=N` means `N` of 104 target MLP tensors offloaded to pinned host RAM. Needle recall is scored **strictly before the first `<|eot|>` token (`200008`)**.

### Single-GPU Matrix (9 Cards)

| GPU (Power / H2D) | Default Config | VRAM Used (Free) | Offload RAM | Edit / Code / Prose / Reason (tok/s) | Prefill & 4K Switch | Pre-EOT Needles |
|---|---|---|---|---|---|---|
| **RTX 5090** (32 GB, 500W, 49.7 GB/s) | `256K / K8V4 / tree32 / off=0` | **`17.1 GiB`** (`14.3` free; `480K`: `18.2` / `13.2` free) | `0 GiB` | **`1,091 / 515 / 318 / 530`** *(32K; NVFP4: `943 / 372 / 300 / 608`)* | `9,034–9,725` (`3.5–4.1×`) | **`9/9 PASS`** |
| **RTX 5080** (16 GB, 360W, 57.4 GB/s) | `256K / NVFP4 / tree32 / off=15` | **`15.3 GiB`** (`198 MiB` / `68` alloc free) | `~1.0 GiB` | **`743 / 274 / 188 / 382`** *(`16K off=0`: `789 / 309 / 210 / 406`)* | `6,109–6,421` (`6.6×`) | **`2/2 PASS`** |
| **RTX 4090** (24 GB, 350W, 26.3 GB/s) | `256K / K8V4 / tree32 / off=0` | **`17.2 GiB`** (`6.3 GiB` free @ `240K`) | `0 GiB` | **`640 / 247 / 175 / 278`** *(32K; NVFP4: `639 / 293 / 210 / 277`)* | `3,891–4,031` (`5.5–5.6×`) | **`7/7 PASS`** |
| **RTX 4080** (225W modded 32G host, 25.9 GB/s) | `256K / NVFP4 / tree32 / off=16` | **`~15.3 GiB`** *(16G profile)* | `~1.1 GiB` | **`361 / 144 / — / —`** *(`64K off=5`: `467 / 180 / 104 / 177`)* | `2,072–2,127` (`12.7×`) | `0/2` exact *(pre-fix `v2.0.0` run)* |
| **RTX 5060 Ti 16 GB** (180W, 14.3 GB/s x8) | `256K / NVFP4 / tree32 / off=15` | **`15.3 GiB`** (`229 MiB` free) | `~1.0 GiB` | **`198 / 81 / — / —`** *(`64K`: `351/132/90/167`; `16K`: `382/140`)* | `2,908–3,055` (`8.4×`) | **`2/2 PASS`** |
| **RTX 4060 Ti 16 GB** (165W, 12.7 GB/s) | `256K / NVFP4 / tree32 / off=16` | **`~15.2 GiB`** (`386–434 MiB`, `16K–128K`) | `~1.1 GiB` | `248 / 92 / 53 / 94` *(`64K off=5`; `256K` unmeasured)* | `1,440` (`20.6×`) | **`1/1 PASS`** (`128K`) |
| **RTX 3090** (24 GB, 336W, 13.4 GB/s) | `256K / K8V4 / tree32 / off=0` | **`17.1 GiB`** (`6.4 GiB` free @ `240K`) | `0 GiB` | `106 / 138 / 85 / 131` *(32K; NVFP4: **`317 / 157 / 85 / 141`**)* | `1,635–1,685` (`9.1×`) | **`7/7 PASS`** |
| **RTX 3060 12 GB** (170W, 12.3 GB/s) | `128K / NVFP4 / tree16 / off=62` | **`11.2 GiB`** (`476 MiB` free) | `~4.9 GiB` | **`31.5 / 14.6 / 8.1 / 9.8`** *(`64K off=60`: `33.3 / 15.5 / 8.6 / 10.4`)* | `633` (`12.8×`) | **`1/1 PASS`** |
| **RTX 3080 10 GB** (300W, 20.1 GB/s) | `128K / NVFP4 / tree16 / off=76` | **`9.4 GiB`** (`514 MiB` free) | `~6.8 GiB` | **`42.2 / 19.2 / — / —`** *(`64K off=74`: `41.4 / 18.6 / 10.6 / 12.9`)* | `1,375–1,395` (`6.9×`) | **`2/2 PASS`** |

*(On RTX 3090, default `K8V4` drops `EDIT` acceptance 3× vs `NVFP4`; pass `--kv-dtype nvfp4` for edit-heavy work on 3090 while we investigate.)*

### Multi-GPU Matrix (`--gpu-split auto`, `0 GiB` Offload RAM)

| Dual-GPU Rig | Default Config | VRAM Used / GPU (Free) | Edit / Code / Prose / Reason (tok/s) | Prefill & 4K Switch | Pre-EOT Needles |
|---|---|---|---|---|---|
| **2× RTX 5060 Ti 16 GB** (`PHB` bounce) | `auto L0..24/L25..51 / 256K / K8V4 / tree32` | **`9.1 + 7.9 GiB`** (`6.5 / 7.7` free; `480K`: `9.6+8.5`) | **`379 / 150 / 97 / 176`** *(`240K K8V4` `379/150`; `128K`: `379/139/97/176`)* | `2,713–3,049` (`9.1×`) | **`4/4 PASS`** *(`v2.0.1` verified)* |
| **2× RTX 3080 10 GB** (`280W` ea, `PIX` bounce) | `auto L0..23/L24..51 / 128K / NVFP4 / tree16` | **`8.9 + 8.1 GiB`** (`0.8 / 1.6` free) | `318 / 138 / 75 / 103` *(`64K tree16`, `7.1–8.0×`; `128K tree32`: `298/134`)* | `1,426` (`9.9×`) | `128K` early EOT *(pre-fix `v2.0.0`)* |
| **2× RTX 3060 12 GB** (`PHB` bounce) | `auto L0..23/L24..51 / 128K / K8V4 / tree32` | **`8.8 + 8.0 GiB`** (`2.8 / 3.6` free) | `150 / 66 / 45 / 60` *(`64K NVFP4`, `4.3–5.8×`; `128K K8V4` unmeasured)* | `653` (`19.1×`) | `128K` early EOT *(pre-fix `v2.0.0`)* |

*(Asymmetric split test on `2× RTX 5060 Ti` with `--gpu-split 0:34,1:18`: `11.1 + 5.1 GiB` used, `380 / 140 tok/s`, zero slowdown vs `auto`, `PASS` on `v2.0.1`. Note: `v2.0.1` fixes the SWA ring-buffer overwrite bug `PM > ring_slack`, verified `5/5` on RTX 5080 and `4/4` on `2× RTX 5060 Ti`; `2× 3080`, `2× 3060`, and `4080` rows still show pre-fix `v2.0.0` runs.)*

### RTX 5090 Reference Comparison (Consistent HTTP Suite, Decimal GB)

All 4 engines below were measured using the exact same HTTP suite (`bench_muse.py` + `bench_coding_agent.py` + `bench_256k_agent.py`; full details in [docs/ENGINE_COMPARISON_RESULTS.md](docs/ENGINE_COMPARISON_RESULTS.md)). `smiddy v2.0.1` and `Basalt v0.12.0` ran back-to-back on the same `400W`-capped RTX 5090; `llama.cpp` and `Meta stock` are from our earlier uncapped 5090 HTTP suite.

| Engine (RTX 5090, 32 GB) | 32K Agent Wall / Edit | 480K Prefill | 480K Decode | Peak VRAM | Needles |
|---|---|---|---|---|---|
| **`smiddy v2.0.1`** (`K8V4`, `400W`, HTTP) | **`8.62s`** (`1,986 tok/s` edit) | **`7,511 tok/s`** (`63.9s`; `600W`: `10,690`) | **`271–369 tok/s`** (`19.9 ms/step`) | **`19.5 GB`** (`18.2 GiB`) | **`18/18`** |
| **Basalt `v0.12.0`** (`int8`/`nvfp4`, `400W`, HTTP) | `14.96s` (`292 tok/s` edit) | `3,105 tok/s` (`154.7s`) | `145–200 tok/s` (`33.1 ms/step`) | `21.3 GB` (`19.8 GiB`) | `18/18` |
| **`llama.cpp` `b13714`** (`Q4_K`, `q4_1` KV, HTTP) | `39.02s` (`142 tok/s` edit) | `2,208 tok/s` (`240K`) | — | `19.0 GB` (`256K`) | `12/12` (`240K`) |
| **Meta stock `0.1.0rc7`** (`muse-inference`, HTTP) | `51.44s` (`193 tok/s` edit) | `2,423 tok/s` | `105–126 tok/s` | `25.6 GB` | `18/18` |

*Short prompts with matched `--reasoning-effort low` (`400W` same-host): `short_cold` **`573` vs `434 tok/s`** (TTFT `27.7` vs `51.1 ms`), `med_code` `314` vs `323` (`14.91` vs `14.93 ms/step`), `reasoning_cold` `518` vs `584` (TTFT `33.3` vs `52.6 ms`).*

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

*(Local CPU verification: `CUDA_VISIBLE_DEVICES="" cargo test --manifest-path native/smiddy-serve/Cargo.toml && CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q`)*

---

## Documentation

- **[docs/ENGINE_COMPARISON_RESULTS.md](docs/ENGINE_COMPARISON_RESULTS.md)** — RTX 5090 shootout vs Basalt, `llama.cpp`, and Meta stock.
- **[docs/HARDWARE_MATRIX_V13.md](docs/HARDWARE_MATRIX_V13.md)** — Full 14-card PCIe bandwidth reference.
- **[docs/LOOPING_EFFORT_RESULTS.md](docs/LOOPING_EFFORT_RESULTS.md)** — Effort sweep & latent looping study (legacy ExecuTorch stack).
- **[docs/UPSTREAM_PATCHES.md](docs/UPSTREAM_PATCHES.md)** — Legacy ExecuTorch / `muse-inference` patch registry.
- **[docs/RELEASE_GUIDE.md](docs/RELEASE_GUIDE.md)** — Release build and SLSA verification guide.

## License

Apache-2.0. Meta, Muse, and Glimmer are trademarks of Meta Platforms, Inc.; no affiliation with Meta.
