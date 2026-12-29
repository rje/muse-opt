# muse-opt

**Run Meta's 30B Muse Glimmer 1.5 fast on any RTX 30/40/50 GPU — zero Python, zero quality loss.**

> Visual overview: **[https://rje.github.io/muse-opt/](https://rje.github.io/muse-opt/)**

---

## 1. What is this project?

Meta's **Muse Glimmer 1.5 (30B)** is a strong open-weight model for coding and reasoning, but its stock runtime is heavy to install, needs a 24–32 GB GPU, and slows down sharply on long contexts. `muse-opt` replaces the slow parts with a standalone C++/CUDA engine (`native/glimmer-engine/`) and Rust OpenAI-compatible server (`native/glimmer-serve/`) so the exact same 4-bit model runs faster, remembers up to **480K tokens**, and fits comfortably on **12 GB and 16 GB gaming GPUs**.

## 2. What's special?

- **One tiny binary, zero Python (`v1.7-frontier`):** `12 MB` Linux (`glibc <= 2.35`) or `11 MB` Windows zip with static CUDA runtime, SLSA GitHub provenance, and direct `.safetensors` mmap (~2s startup).
- **2× faster real coding agents:** **`52/60` (`86.7%`) SWE-bench Verified @ `256K` context** in **`87.2s/task`** (`5,233.3s` total inf, `0` errors) on a single 16 GB RTX 5080 — **`2.06×` faster** than `v32+v33` (`179.3s/task`).
- **Fits `12 GB` up to `480K` context:** Runs down to **`5.9 GB` VRAM** with `gate_up` offloading, fits `256K` on 16 GB cards, and holds `480K` on RTX 5090 with **`13.2–13.9 GiB` still free**.
- **Host-RAM multi-slot KV cache (`--kv-cache-ram-mb 4096`) + Repo-SAM (`--sam-repo`):** Instant thread switching with zero VRAM (`10.5–12.2×` faster TTFT @ `8K`, bit-exact across `NVFP4`/`K8V4`/ring-wrapped SWA, `99.2%` hit rate on alternating OpenAI chat threads), plus CPU-RAM suffix speculation for exact multi-line code matches (`sam64` on `tree64`).
- **Built-in native CUDA Vision (`--vision`):** 50-layer ViT in pure CUDA (`62.6 ms` resident / `114.8 ms` streaming in `240 MiB` on 16 GB cards), beating PyTorch BF16 cosine vs FP32.
- **Verified reasoning recipes:** `medium` effort beats `high` on AIME 24+25 (`95.0%`, `1.77×` faster) and MATH-500 L5 (`95.8%`, `2.23×` faster); CodeT `Best-of-3` hits `20/20` on LCB-Hard20 fresh ([details](docs/LOOPING_EFFORT_RESULTS.md)).

---

## 3. How does it compare to alternatives?

### Same-Class Comparison (RTX 5090, 32 GB)

Honest comparison against **Basalt `v0.11.0`**, **`llama.cpp` `b13714`**, and **unmodified Meta `muse-inference`** ([full report](docs/ENGINE_COMPARISON_RESULTS.md)):

| Engine | Code / Reason | Edit Burst | 480K Read Speed | 480K Decode | Peak VRAM (480K) | Needles |
|---|---|---|---|---|---|---|
| **`muse-opt v1.7`** (`v41` native, zero Python) | **`498` / `600 tok/s`** *(400W)* | **`1,209 tok/s`** | **`8,285–11,215 tok/s`** *(42.8s)* | **`95–1,302 tok/s`**\* | **`17.5–18.2 GiB`** | **`13/13` (100%)** |
| **Basalt `v0.11.0`** (`--kv int8`, NVFP4) | `512` / `586 tok/s` | — | `2,786 tok/s` | `63–133 tok/s` | `20.6 GB` | `18/18` (100%) |
| **`llama.cpp` `b13714`** (`Q4_K`, `q4_1` KV) | `317` / `290 tok/s` | — | `2,208 tok/s` *(240K)* | — | `19.0 GB` *(256K)* | `12/12` *(240K)* |
| **Meta stock `0.1.0rc7`** | `221` / `314 tok/s` | — | `2,423 tok/s` | `105–126 tok/s` | `25.6 GB` | `18/18` (100%) |

*\*On the `v40b` repeated-filler needle suite, decode ranges from `95–97 tok/s` (no SAM hit) to `298–1,302 tok/s` (SAM burst). Prior `v1.4-frontier` ExecuTorch sustained `427–485 tok/s` @ `480K`.*

- **Basalt** is a great fit if you want a built-in web UI, multi-user batching, video input, or ultra-small STQ quants.
- **`llama.cpp`** is the best universal choice for Apple Silicon, CPUs, AMD/Intel GPUs, and general GGUF models.
- **`muse-opt`** wins on **NVIDIA RTX 30/40/50 (12–32 GB)** when you want full 4-bit Muse Glimmer 1.5 with top coding-agent speed, ultra-long `128K–480K` context, minimal VRAM, or zero-Python deployment.

### Fresh 5-Card Hardware Sweep (`v1.6-frontier` / `v40b`)

Measured on real consumer GPUs (commit `bffea7b` verified on `5090 480K NVFP4` and `3090`). Full 14-card PCIe reference: **[docs/HARDWARE_MATRIX_V13.md](docs/HARDWARE_MATRIX_V13.md)**.

| GPU (Power / PCIe H2D) | Defaults (`KV` / `Tree` / `Offload`) | Short Speed (`Edit / Code / Prose / Reason`) | Long Context & Recall | Free VRAM |
|---|---|---|---|---|
| **RTX 5090** (32 GB, `400W` / `600W`) | `K8V4` / `tree32` / `0` | **`1,081 / 498 / 305 / 502`** *(NVFP4: `1,209 / 600`)* | `480K`: **`8,269`** *(400W)* / **`11,215 tok/s`** *(600W)* · **`13/13 PASS`** | **`13.2–13.9 GiB`** @ `480K` |
| **RTX 5080** (16 GB, `360W`, `57.6 GB/s`) | `NVFP4` / `tree32` / `0–15` | **`790 / 308 / 210 / 407`** *(256K: `743 / 275`)* | `128K–240K`: **`6,073–6,364 tok/s`** · **`2/2 PASS`** · `52/60` SWE-bench | `158–198 MiB` |
| **RTX 4080** (16 GB, `300W`, `23.3 GB/s`) | `NVFP4` / `tree32` / `2–15` | **`516 / 202 / 112 / 196`** *(64K `off=5`)* | `128K`: **`3,065 tok/s`** · **`PASS`** · `256K` (`off=15`): `339 edit / 132 code` | `190–246 MiB` |
| **RTX 3090** (24 GB, `350W`, `13.2 GB/s`) | `K8V4` / `tree16` / `0` | **`348 / 148 / 82 / 100`** *(tree32: `159 / 157`)* | `128K–240K`: **`1,684–1,725 tok/s`** · **`8/8 PASS`** *(NVFP4+K8V4)* | **`6.4 GiB`** @ `240K` |
| **RTX 3060** (12 GB, `170W`, `11.3 GB/s`) | `NVFP4` / `tree16` / `59–61` | **`31.2 / 14.5 / 8.0 / 9.7`** *(64K `off=59`)* | `128K` (`off=61`): `29.5 edit / 13.7 code` · **`621 tok/s · PASS`** | `321–339 MiB` |

> **PCIe rule of thumb:** On 24–32 GB cards, the model fits 100% in VRAM so PCIe speed doesn't matter. On 12–16 GB cards, overflow layers stream over PCIe every step: **Gen5 x16 (`~58 GB/s`)** ≈ `2×` **Gen4 x16 (`~23–28 GB/s`)** ≈ `2×` **Gen3 x16 / Gen4 x8 (`~11–13 GB/s`)**.

---

## 4. How can I use it?

Download the attested **`v1.7-frontier`** bundle from **[GitHub Releases `v1.7-frontier`](https://github.com/rje/muse-opt/releases/tag/v1.7-frontier)** (`sm_86;89;120a`, all RTX 30/40/50 GPUs):

**Linux (`12 MB`, Ubuntu 22.04+ / `GLIBC_2.35`):**
```bash
curl -LO https://github.com/rje/muse-opt/releases/download/v1.7-frontier/glimmer-native-linux-x86_64-glibc235.tar.gz
tar -xzf glimmer-native-linux-x86_64-glibc235.tar.gz
./glimmer-native-linux-x86_64/glimmer-serve serve
```

**Windows x64 (`11 MB`, PowerShell):**
```powershell
Invoke-WebRequest -Uri https://github.com/rje/muse-opt/releases/download/v1.7-frontier/glimmer-native-windows-x86_64.zip -OutFile glimmer-native-windows-x86_64.zip
Expand-Archive glimmer-native-windows-x86_64.zip -DestinationPath .
.\glimmer-native-windows-x86_64\glimmer-serve.exe serve
```

Optional flags (`--sam-repo`, `--kv-cache-ram-mb`, `--vision`, `--context`):
```bash
./glimmer-native-linux-x86_64/glimmer-serve serve --sam-repo /path/to/your/repo --kv-cache-ram-mb 8192 --vision --context 262144
```

Verify GitHub SLSA build provenance (`gh >= 2.49`):
```bash
gh attestation verify glimmer-native-linux-x86_64-glibc235.tar.gz --repo rje/muse-opt
gh attestation verify glimmer-native-windows-x86_64.zip --repo rje/muse-opt
```

`glimmer-serve` auto-detects your GPU, downloads universal weights from **[rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA](https://huggingface.co/rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA)** (Apache-2.0), verifies SHA-256 checksums, and serves an OpenAI-compatible API at `http://127.0.0.1:8000/v1`.

<details>
<summary>Legacy Python / ExecuTorch shell scripts</summary>

```bash
git clone https://github.com/rje/muse-opt.git && cd muse-opt
bash scripts/install.sh

bash scripts/serve_local_24gb.sh                              # 24–32 GB (5090 / 4090 / 3090)
bash scripts/serve_local_16gb.sh --profile balanced-256k      # 16 GB (5080 / 5070 Ti / 5060 Ti / 4080 / 4070 Ti S / 4060 Ti 16G)
bash scripts/serve_local_12gb.sh --profile balanced-128k      # 12 GB (5070 / 4070 / 4070 S / 3080 Ti / 3060)
```
</details>

---

## Changes Over Meta's `muse-inference`

- **Standalone Native Engine (`native/glimmer-engine/`, `v1`–`v41`):** Cross-platform `.safetensors` + composable `vision.safetensors` mmap (`v32`), custom Marlin `sm_86/89/120a` kernels (XOR swizzle, `ldmatrix.x4`, branchless `e4m3x2`/`e2m1x8`, bounded FP16-accum prefill, hoisted 6-bit scale unpack, tuned decode SDPA `n_splits`, 1-stage `cp.async` NVFP4 prefill prefetch + `bffea7b` block-order fix, `WARPS=16` parallel K/V dequant in `NVFP4` Tidal prefill, AVX2+FMA `embed_rows_cpu`), lossless 6-bit `s_pack`, 2-bit Lloyd-Max draft MLPs, split `lm_head` shortlist, DFlash-2 `tree16/32/64` + `DScale` + `sam64`, 52L target CUDA graphs (auto `off<=8`), host-RAM multi-slot LRU KV prefix cache (`--kv-cache-ram-mb 4096`), two-tier flat Repo-SAM, O(1) streaming decoder, `K8V4`/`NVFP4` KV caches, `TidalDecode-3L`, async `down_proj`/`gate_up_proj` offload (down to `5.9 GB`), and native CUDA FA2 Vision.
- **Earlier ExecuTorch / `muse-inference` Patches (`b2`, `c2`–`c22`, `f2`–`f7`):** Complete patcher registry, env vars, and upstream PR split in **[docs/UPSTREAM_PATCHES.md](docs/UPSTREAM_PATCHES.md)**.

## Documentation Index

- **[docs/HARDWARE_MATRIX_V13.md](docs/HARDWARE_MATRIX_V13.md)** — Full 14-card `RTX 3060+` hardware matrix & PCIe wire-speed math.
- **[docs/ENGINE_COMPARISON_RESULTS.md](docs/ENGINE_COMPARISON_RESULTS.md)** — Same-host RTX 5090 shootout vs Basalt, `llama.cpp`, and Meta stock.
- **[docs/FRONTIER_4090_3090_AND_CODET_RESULTS.md](docs/FRONTIER_4090_3090_AND_CODET_RESULTS.md)** — RTX 4090/3090 results & CodeT `20/20` consensus reranking.
- **[docs/FRONTIER_12GB_AND_TTS_RESULTS.md](docs/FRONTIER_12GB_AND_TTS_RESULTS.md)** — RTX 5070 12 GB validation (`12/12` @ 240K in `10.1 GB`) & TTS sweeps.
- **[docs/LOOPING_EFFORT_RESULTS.md](docs/LOOPING_EFFORT_RESULTS.md)** — Effort sweep (`medium` vs `high`) & latent looping study.
- **[docs/C16_FRONTIER_RESULTS.md](docs/C16_FRONTIER_RESULTS.md)** — `SAM-in-Tree` and `draft_prefetch=1` on RTX 5080.
- **[docs/F3_FRONTIER_RESULTS.md](docs/F3_FRONTIER_RESULTS.md)** — `TidalDecode-3L` & pure-Triton `XAttention` prefill.
- **[docs/UPSTREAM_PATCHES.md](docs/UPSTREAM_PATCHES.md)** — Complete ExecuTorch / `muse-inference` patch registry.
- **[docs/RELEASE_GUIDE.md](docs/RELEASE_GUIDE.md)** — Release artifacts and publishing checklist.

## Local CPU Verification

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q
```
