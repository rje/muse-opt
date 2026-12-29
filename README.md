# muse-opt

**Run Meta's 30B Muse Glimmer 1.5 fast on any RTX 30/40/50 GPU — zero Python, zero quality loss.**

> Visual overview: **[https://rje.github.io/muse-opt/](https://rje.github.io/muse-opt/)**

---

## 1. What is this project?

Meta's **Muse Glimmer 1.5 (30B)** is a strong open-weight model for coding and reasoning, but its stock runtime is heavy to install, needs a 24–32 GB GPU, and slows down sharply on long contexts. `muse-opt` replaces the slow parts with a standalone C++/CUDA engine (`native/glimmer-engine/`) and Rust OpenAI-compatible server (`native/glimmer-serve/`) so the exact same 4-bit model runs faster, remembers up to **480K tokens**, and fits comfortably on **12 GB and 16 GB gaming GPUs**.

## 2. What's special?

- **One tiny binary, zero Python (`v1.8-frontier`):** `12 MB` Linux (`glibc <= 2.35`) or `11 MB` Windows zip with static CUDA runtime, SLSA GitHub provenance, and direct `.safetensors` mmap (~2s startup).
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
| **`muse-opt v1.8`** (`v41` + multi-GPU PP, zero Python) | **`498` / `600 tok/s`** *(400W)* | **`1,209 tok/s`** | **`8,285–11,215 tok/s`** *(42.8s)* | **`95–1,302 tok/s`**\* | **`17.5–18.2 GiB`** | **`13/13` (100%)** |
| **Basalt `v0.11.0`** (`--kv int8`, NVFP4) | `512` / `586 tok/s` | — | `2,786 tok/s` | `63–133 tok/s` | `20.6 GB` | `18/18` (100%) |
| **`llama.cpp` `b13714`** (`Q4_K`, `q4_1` KV) | `317` / `290 tok/s` | — | `2,208 tok/s` *(240K)* | — | `19.0 GB` *(256K)* | `12/12` *(240K)* |
| **Meta stock `0.1.0rc7`** | `221` / `314 tok/s` | — | `2,423 tok/s` | `105–126 tok/s` | `25.6 GB` | `18/18` (100%) |

*\*On the `v40b` repeated-filler needle suite, decode ranges from `95–97 tok/s` (no SAM hit) to `298–1,302 tok/s` (SAM burst). Prior `v1.4-frontier` ExecuTorch sustained `427–485 tok/s` @ `480K`.*

- **Basalt** is a great fit if you want a built-in web UI, multi-user batching, video input, or ultra-small STQ quants.
- **`llama.cpp`** is the best universal choice for Apple Silicon, CPUs, AMD/Intel GPUs, and general GGUF models.
- **`muse-opt`** wins on **NVIDIA RTX 30/40/50 (12–32 GB)** when you want full 4-bit Muse Glimmer 1.5 with top coding-agent speed, ultra-long `128K–480K` context, minimal VRAM, or zero-Python deployment.

### Default Settings Selected Automatically by `glimmer-serve serve`

Run `glimmer-serve serve` with zero flags (`sm_86` RTX 30-series+ minimum):
- **Multi-GPU auto-split:** Automatically enables `--gpu-split auto` when 2+ GPUs are visible and GPU 0 alone has `<22 GB` VRAM.
- **Context length:** **`256K`** on `16–32 GB` GPUs (`480K` via `--context 491520` on `32 GB` or `2× 16 GB`); **`128K`** on `10–12 GB` GPUs (`64K`/`16K` via `--context`).
- **KV cache & tree width:** **`K8V4`** on `>=22 GB` effective VRAM, **`NVFP4`** on `10–21 GB`. **`tree32`** on `sm_120`/`sm_89` and `>=22 GB sm_86`; **`tree16`** on `<22 GB sm_86`. `TidalDecode-3L` turns on automatically above `16K`.
- **Host RAM:** **`4 GiB`** (`--kv-cache-ram-mb 4096`) for instant multi-thread KV prefix switching (`0` VRAM), plus **`0–7.5 GiB`** pinned host RAM only when layers are offloaded on single 10–16 GB cards (`0 GiB` offload RAM on 24–32 GB or dual-GPU rigs).
- **Benchmarking:** All numbers below are greedy decode (`temp=0`) for **`EDIT / CODE / PROSE / REASON`** (`tok/s`).

### Unified 9-Card Single-GPU Expected Performance & VRAM (`v1.8-frontier`)

Measured on real consumer GPUs. Full 14-card PCIe reference: **[docs/HARDWARE_MATRIX_V13.md](docs/HARDWARE_MATRIX_V13.md)**.

| GPU (Power / PCIe H2D) | Default Settings (`Ctx / KV / Tree / Off`) | Expected VRAM Used (+ Free) & Offload RAM | Decode @ Default (`Edit / Code / Prose / Reason`) | Prefill & `kv_ram_4k` | Long-Context Recall |
|---|---|---|---|---|---|
| **RTX 5090** (`32 GB`, `500W`, `49.7 GB/s`) | `256K / K8V4 / tree32 / off=0` | **`17.1 GiB / 32 GB`** (`14.3 GiB` free; `480K`: `18.2 GiB`, `13.2 GiB` free; `0` RAM) | **`1,091 / 515 / 318 / 530`** *(NVFP4: `943 / 372 / 300 / 608`)* | **`9,030–9,908 tok/s`** (`3.5–4.1×`) | **`9/9 PASS`** through `480K` *(NVFP4+K8V4)* |
| **RTX 5080** (`16 GB`, `360W`, `57.4 GB/s`) | `256K / NVFP4 / tree32 / off=15` | **`15.3 GiB / 16 GB`** (`198 MiB` free; `~1.1 GiB` RAM) | **`743 / 274 / 188 / 382`** *(`16K off=0`: `789 / 309 / 210 / 406`; `64K off=4`: `777 / 279`)* | **`6,109–6,421 tok/s`** (`6.6×`) | **`2/2 PASS`** (`128K`/`240K`) · `52/60` SWE-bench |
| **RTX 4090** (`24 GB`, `350W`, `26.3 GB/s`) | `256K / K8V4 / tree32 / off=0` | **`17.2 GiB / 24 GB`** (`6.3 GiB` free; `0` RAM) | **`640 / 247 / 175 / 278`** *(NVFP4: `639 / 293 / 210 / 277`)* | **`3,891–4,031 tok/s`** (`5.5–5.6×`) | **`7/7 PASS`** (`128K`/`240K`, NVFP4+K8V4) |
| **RTX 4080** (`16 GB` profile, `225W`, `25.9 GB/s`)\* | `256K / NVFP4 / tree32 / off=16` | **`~15.6 GiB / 16 GB`** (`~1.2 GiB` RAM; `15,994 MiB` on 32 GB host) | **`361 / 144`** @ `256K` *(`64K off=5`: `467 / 180 / 104 / 177`)* | **`2,072–2,127 tok/s`** (`12.7×`) | `128K` **PASS** *(240K NVFP4: 1-digit drift `7392` vs `7394`)* |
| **RTX 5060 Ti 16 GB** (`180W`, `14.3 GB/s` x8) | `256K / NVFP4 / tree32 / off=15` | **`15.3 GiB / 16 GB`** (`229 MiB` free; `~1.1 GiB` RAM) | **`198 / 81`** @ `256K` *(`64K off=4`: `351 / 132 / 90 / 167`; `16K off=0`: `382 / 140 / 96 / 178`)* | **`2,908–3,055 tok/s`** (`8.4×`) | **`2/2 PASS`** (`128K`/`240K`) |
| **RTX 4060 Ti 16 GB** (`165W`, `12.7 GB/s`) | `256K / NVFP4 / tree32 / off=16`† | **`15.2 GiB / 16 GB`** (`386–434 MiB` free; `~0.7–1.2 GiB` RAM) | **`248 / 92 / 53 / 94`** @ `64K off=5` *(`16K off=2`: `252 / 98 / 54 / 95`)* | **`1,440 tok/s`** (`20.6×`) | `128K` (`off=9`) **PASS** |
| **RTX 3090** (`24 GB`, `336W`, `13.4 GB/s`) | `256K / K8V4 / tree32 / off=0` | **`17.1 GiB / 24 GB`** (`6.4 GiB` free; `0` RAM) | **`106 / 138 / 85 / 131`** *(NVFP4 `tree32`: `317 / 157 / 85 / 141`)* | **`1,635–1,685 tok/s`** (`9.1×`) | **`7/7 PASS`** (`128K`/`240K`, NVFP4+K8V4) |
| **RTX 3060 12 GB** (`170W`, `12.3 GB/s`) | `128K / NVFP4 / tree16 / off=62` | **`11.2 GiB / 12 GB`** (`476 MiB` free; `~5.4 GiB` RAM) | **`31.5 / 14.6 / 8.1 / 9.8`** @ `128K` *(`64K off=60`: `33.3 / 15.5 / 8.6 / 10.4`)* | **`633 tok/s`** (`12.8×`) | `128K` **PASS** |
| **RTX 3080 10 GB** (`300W`, `20.1 GB/s`) | `128K / NVFP4 / tree16 / off=76` | **`9.4 GiB / 10 GB`** (`514 MiB` free; `~7.5 GiB` RAM) | **`42.2 / 19.2`** @ `128K` *(`64K off=74`: `41.4 / 18.6 / 10.6 / 12.9`)* | **`1,375–1,395 tok/s`** (`6.9×`) | **`2/2 PASS`** (`64K`/`128K`) |

*\*RTX 4080 numbers were measured with the 16 GB offload profile (`off=2/5/9/16`) on a 225W power-limited modded 32 GB Vast host; at `240K NVFP4`, needle output drifted by one digit (`7392-OMEGA` vs `7394-OMEGA`). †RTX 4060 Ti 16 GB was benchmarked up to `128K` (`off=2/5/9`); `256K` default selects `off=16`.*

> **PCIe rule of thumb:** On 24–32 GB cards (and dual-GPU rigs), 100% of the model sits in VRAM so PCIe speed doesn't matter. On single 10–16 GB cards, overflow layers stream over PCIe every step: **Gen5 x16 (`~58 GB/s`)** ≈ `2×` **Gen4 x16 (`~23–28 GB/s`)** ≈ `2×` **Gen3 x16 / Gen4 x8 (`~11–14 GB/s`)**.

### Multi-GPU Layer-Split Pipeline Parallelism (`--gpu-split auto`, `v1.8-frontier`)

Combine two or more RTX 30/40/50 GPUs with **zero NCCL and zero NVLink** (works over PCIe P2P or pinned host-RAM bounce, supports asymmetric VRAM splits and mixed architectures). Eliminating PCIe layer offloading delivers **`4.3×–9.6×` speedups** on budget dual-GPU rigs with **`0 GiB` offload RAM**:

| Dual-GPU Rig (Total VRAM / Topo) | Default Settings (`Split / Ctx / KV / Tree / Off`) | Expected VRAM per GPU (+ Free) | Decode @ Default (`Edit / Code / Prose / Reason`) | Prefill & `kv_ram_4k` | Recall |
|---|---|---|---|---|---|
| **2× RTX 5060 Ti 16 GB** (`32 GB`, `PHB` bounce) | `auto L0..24/L25..51 / 256K / K8V4 / tree32 / off=0` | **`9.1 + 7.9 GiB`** (`6.5 / 7.7 GiB` free; `480K`: `9.6 + 8.5 GiB`, `6.0 / 7.1 GiB` free) | **`378 / 150`** @ `240K K8V4` *(`128K`: `378 / 139 / 97 / 176`; **`1.9×`** vs `1× @ 256K`)* | **`2,810–3,023 tok/s`** (`10.2×`) | **`4/4 PASS`** (`128K`/`240K`/`480K K8V4` + `0:34,1:18`: `11.1+5.1 GiB`, `379/139`) |
| **2× RTX 3080 10 GB** (`20 GB`, `PIX` bounce) | `auto L0..23/L24..51 / 128K / NVFP4 / tree16 / off=0` | **`8.9 + 8.1 GiB`** (`0.8 / 1.6 GiB` free) | **`318 / 138 / 75 / 103`** *(`--tree-verify 32`: `306 / 134 / 92 / 124`)* · **`7.2–9.6×` vs `1×`** | **`1,426 tok/s`** (`9.9×`) | `128K` `"7394"` exact *(early EOT)* |
| **2× RTX 3060 12 GB** (`24 GB`, `PHB` bounce) | `auto L0..23/L24..51 / 128K / K8V4 / tree32 / off=0` | **`8.8 + 8.0 GiB`** (`2.8 / 3.6 GiB` free) | **`150 / 66 / 45 / 60`** *(`tree16`: `155 / 67 / 36 / 50`)* · **`4.3–5.8×` vs `1×`** | **`653 tok/s`** (`19.1×`) | `128K K8V4` **PASS** *(NVFP4: `"7394"` early EOT)* |

### Other RTX 30/40/50 Cards (Expected Tier Mapping)

| Tier | Cards | Expected Default Settings & VRAM |
|---|---|---|
| **24–48 GB** | RTX 3090 Ti, 4090 D, 5090 D, A6000, L40S | `256K / K8V4 / tree32 / off=0` · **`17.1–18.2 GiB`** VRAM (`0` offload RAM) |
| **16 GB** | RTX 5070 Ti 16 GB, RTX 4070 Ti Super 16 GB | `256K / NVFP4 / tree32 / off=15–16` · **`15.3–15.6 GiB`** VRAM (`~1.1–1.2 GiB` offload RAM) |
| **12 GB** | RTX 5070 12 GB, RTX 4070 / 4070 Super 12 GB, RTX 3080 Ti 12 GB | `128K / NVFP4 / tree16–32 / off=60–62` · **`~11.2 GiB`** VRAM (`~5.4 GiB` offload RAM) |

*(Full bandwidth-scaled projections: **[docs/HARDWARE_MATRIX_V13.md](docs/HARDWARE_MATRIX_V13.md)**.)*

---

## 4. How can I use it?

Download the attested **`v1.8-frontier`** bundle from **[GitHub Releases `v1.8-frontier`](https://github.com/rje/muse-opt/releases/tag/v1.8-frontier)** (`sm_86;89;120a`, all RTX 30/40/50 GPUs):

**Linux (`12 MB`, Ubuntu 22.04+ / `GLIBC_2.35`):**
```bash
curl -LO https://github.com/rje/muse-opt/releases/download/v1.8-frontier/glimmer-native-linux-x86_64-glibc235.tar.gz
tar -xzf glimmer-native-linux-x86_64-glibc235.tar.gz
./glimmer-native-linux-x86_64/glimmer-serve serve
```

**Windows x64 (`11 MB`, PowerShell):**
```powershell
Invoke-WebRequest -Uri https://github.com/rje/muse-opt/releases/download/v1.8-frontier/glimmer-native-windows-x86_64.zip -OutFile glimmer-native-windows-x86_64.zip
Expand-Archive glimmer-native-windows-x86_64.zip -DestinationPath .
.\glimmer-native-windows-x86_64\glimmer-serve.exe serve
```

Optional flags (`--sam-repo`, `--kv-cache-ram-mb`, `--vision`, `--context`, `--gpu-split`):
```bash
./glimmer-native-linux-x86_64/glimmer-serve serve --sam-repo /path/to/your/repo --kv-cache-ram-mb 8192 --vision --context 262144

# Multi-GPU Layer-Split Pipeline Parallelism (enabled automatically when >=2 GPUs and GPU 0 < 22 GB)
./glimmer-native-linux-x86_64/glimmer-serve serve --gpu-split auto
./glimmer-native-linux-x86_64/glimmer-serve serve --gpu-split 0:34,1:18         # Asymmetric split for mixed-VRAM rigs
./glimmer-native-linux-x86_64/glimmer-serve serve --gpu-split single            # Force single-GPU mode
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

- **Standalone Native Engine (`native/glimmer-engine/`, `v1`–`v1.8-frontier`):** Cross-platform `.safetensors` + composable `vision.safetensors` mmap (`v32`), custom Marlin `sm_86/89/120a` kernels (XOR swizzle, `ldmatrix.x4`, branchless `e4m3x2`/`e2m1x8`, bounded FP16-accum prefill, hoisted 6-bit scale unpack, tuned decode SDPA `n_splits`, 1-stage `cp.async` NVFP4 prefill prefetch + `bffea7b` block-order fix, `WARPS=16` parallel K/V dequant in `NVFP4` Tidal prefill, shared-memory WAR-race fixes in `marlin_sm120.cu`/`ops_sm120.cu`, AVX2+FMA `embed_rows_cpu`), lossless 6-bit `s_pack`, 2-bit Lloyd-Max draft MLPs, split `lm_head` shortlist, DFlash-2 `tree16/32/64` + `DScale` + `sam64`, 52L target CUDA graphs (auto `off<=8`), host-RAM multi-slot LRU KV prefix cache (`--kv-cache-ram-mb 4096`), two-tier flat Repo-SAM, O(1) streaming decoder, `K8V4`/`NVFP4` KV caches, `TidalDecode-3L`, async `down_proj`/`gate_up_proj` offload (calibrated 10 GB tier for `RTX 3080 10 GB`, down to `5.9 GB`), **zero-NCCL / zero-NVLink multi-GPU layer-split pipeline parallelism (`--gpu-split`, fused bit-exact FP8 boundary handoff with per-stage norm copy, cross-stage TidalDecode-3L, P2P + pinned host-RAM bounce, per-stage CUDA graphs)**, and native CUDA FA2 Vision.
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
