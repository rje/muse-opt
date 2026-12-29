# muse-opt

**Run Meta's 30B dense Muse Glimmer 1.5 faster, longer, and on smaller consumer GPUs — with zero quality loss.**

> **New to LLM inference?** Read the plain-English visual guide at **[https://rje.github.io/muse-opt/](https://rje.github.io/muse-opt/)** (simple analogies, engine comparison charts, and 2-command setup).

`muse-opt` is an open optimization stack for Meta's `muse-inference` / ExecuTorch runtime and DFlash-2 speculative decoding, validated on **`RTX 3060+` GPUs (`12–32 GB`)** across Blackwell (`sm_120`), Ada (`sm_89`), and Ampere (`sm_86`) — including **RTX 5090, 5080, 5070 Ti, 5060 Ti 16 GB, 5070, 4090, 4080, 4070 Ti SUPER, 4060 Ti 16 GB, 4070/SUPER, 3090, 3080 Ti, and 3060 12 GB** ([full per-card guide & PCIe scaling](docs/HARDWARE_MATRIX_V13.md)).

### Why you should care

- **Up to ~2× faster real coding-agent decode & long-context prefill** via `TidalDecode-3L` sparse global decode, pure-Triton `XAttention` prefill, `forward_tree_64`, `SAM-in-Tree`, and async double-buffered DMA staging (`draft_prefetch=1`).
- **`128K–480K` context with `100%` needle recall inside `<20 GB` VRAM** — `36/36` exact needles on RTX 5090, `18/18` on RTX 4090 (`19.7 GB`), and `18/18` on RTX 3090 (`19.5 GB`).
- **Fits a 30B dense model in `≤10 GB` VRAM on 12 GB GPUs** — real RTX 5070 12 GB reaches **`31.6 tok/s`** (balanced 128K), **`46.3 tok/s`** (headless 64K), and **`12/12` exact needles at `128K/240K`** inside `10.1 GB` VRAM via Anchor-Pinned Host KV Tiering.
- **Better accuracy for fewer tokens** — our effort sweep found `medium` beats `high` on both AIME 24+25 (`95.0%`, `1.77×` faster) and MATH-500 L5 (`95.8%`, `2.23×` faster), and simple test-time scaling reaches **`96.7%` AIME `Maj@3`** and **`100%` (`20/20`) `LCB-Hard20 fresh` CodeT `Best-of-3`**.

---

## Same-Host Engine Comparison (RTX 5090, 32 GB)

Honest head-to-head against **Basalt `v0.11.0`**, **`llama.cpp` `b13714`**, and **unmodified Meta `muse-inference`** ([full report](docs/ENGINE_COMPARISON_RESULTS.md)):

| Engine | Short / Reason | 32K Agent Wall | 240K / 480K Prefill | 480K Decode (t1–t3) | Peak VRAM (480K) |
|---|---|---|---|---|---|
| **Basalt `v0.11.0`** (`--kv int8`, NVFP4) | **`512` / `586 tok/s`** | **`11.4 s`** | `4,455` / `2,786 tok/s` | `63–133 tok/s` | **`20.6 GB`** |
| **`v1.4-frontier` (`f7 + c22`, `sm120`)** | **`427` / `512 tok/s`** *(`437` med, `502` steady)* | `14.9–17.0 s` *(`464` lin, **`582` edit**)* | `4,115–6,083 tok/s` *(128K/480K)* | **`427–485 tok/s` (`3.6–6.8×` Basalt)** | `23.8 GB` *(`18/18` needles, `98%` GSM8K)* |
| **`v1.3-frontier` (`f5 + c20`)** | `415` / `408 tok/s` *(`301` med)* | `17.0 s` *(`19.98 ms` vstep, `15.99` lin)* | **`6,157` / `4,518 tok/s`** | **`312–404 tok/s` (`2.4–6.4×` Basalt)** | `23.2 GB` *(`18/18` needles, `98%` GSM8K)* |
| **`v1.2-frontier` (`f4-v2 + c20`)** | `333` / `373 tok/s` *(`411` lin)* | `14.9 s` *(`430 tok/s`, `1,739` burst)* | `5,357–6,042` / `3,831–4,291 tok/s` | `245–385 tok/s` (`2.0–6.1×` Basalt) | `24.2 GB` *(`18/18` needles)* |
| **`v1.1-frontier` (`c18` / `c19`)** | `317–377` / `323–379 tok/s` | `14.1–16.5 s` *(`1,992` edit)* | **`6,468` / `4,543 tok/s`** | `195–205 tok/s` (`1.5–3.3×` Basalt) | `24.1 GB` *(`chunk=4096`)* |
| **`v1.0-frontier` (`c16`)** | `281` / `326 tok/s` | `25.2 s` | `4,702` / `3,354 tok/s` | `151–155 tok/s` | `21.0 GB` |
| **`llama.cpp` `b13714`** (`Q4_K`, `q4_1` KV) | `317` / `290 tok/s` | `39.0 s` | `2,208` / — `tok/s` | — | `19.0 GB` *(256K)* |
| **Meta stock `0.1.0rc7`** | `221` / `314 tok/s` | `51.4 s` | `3,768` / `2,423 tok/s` | `105–126 tok/s` | `25.6 GB` |

- **Short-to-32K on RTX 5090?** **Basalt** is still slightly ahead on raw short-window prose/chat (`512–586 tok/s`, `11.4s` 32K agent, built-in UI/Windows/vision); **`v1.4-frontier` (`f7 + c22`)** closes the reasoning gap dramatically (**`511.9 tok/s` reasoning / `502.5` steady, `436.7 tok/s` med code, `582.4 tok/s` 32K edit, `18/18` needles, `98.0%` GSM8K**).
- **12–16 GB lossless 4-bit, RTX 4090/3090/3060, or 128K–480K throughput?** **This repo** wins decisively (**`427–485 tok/s` at `128K–480K`**, **`18/18` needles**, **`23.8 GB` peak VRAM** on RTX 5090; runs in `≤10 GB` on RTX 5070 12 GB).
- **Universal zero-Python cross-platform native engine (`native/glimmer-engine/`, Linux + Windows, `sm_86;89;120a`):** Single `16 MB` `libglimmer_engine.so`/`.dll` (`libcudart_static`, `GLIBC <= 2.34`, zero PyTorch/ExecuTorch/cuBLAS deps) directly mmaps **self-describing `.safetensors` + composable `vision.safetensors`** (`v32`–`v37`, zero `.pte` or hardcoded model config; legacy `.ptd` still supported) across RTX 30/40/50 series in **`1.6–3.8s`** — with **lossless 6-bit `s_pack` (`v35`), zero-precision-loss VRAM scratch compaction + workspace aliasing (`v36`), mixed-precision `K8V4` KV cache (`v37`, auto-enabled on 24–32 GB GPUs)**, and **built-in native CUDA Vision** (`62.6 ms` resident / `114.8 ms` in `240 MiB` host-stream mode):
  - **RTX 5090 (32 GB, `sm_120`, `v37`, `500W`):** `K8V4` (`--kv-dtype auto`, `tree32`, `off=0`) hits **`974 tok/s` edit**, **`481` code**, **`285` prose**, **`551` reason** (`506` long reason), **`9,642 / 9,467 / 9,147 tok/s` prefill** at `128K/240K/480K` (`12.9s / 25.3s / 52.5s`, within `0.4%` of `NVFP4`), **`18/18` (`100%`)** exact needles (`9/9` `K8V4` + `9/9` `NVFP4` through `480K`), and **`12.2 GiB` (`12.5 GB`) free** at `480K` (`19.1 GiB` used; prior `v27` `600W` peak: `1,104` edit, `12,564 / 12,264 / 11,720 tok/s` prefill = **`4.2×` Basalt `2,786`**, **`2.6×` ExecuTorch `4,518`**).
  - **RTX 5080 (16 GB, `sm_120`, `v40b`):** 2-bit Lloyd-Max draft MLPs (`v38b`), 52L target CUDA graphs (`v38c`–`v40b`, auto `off<=8`), flat two-tier Repo-SAM (`--sam-repo`, `POST /v1/sam/ingest`), $O(1)$ streaming decoder, `DScale`, tuned SDPA `n_splits`, `cp.async` prefill SDPA, and AVX2 `embed_rows_cpu` cut `auto_offload` to **`0 / 4 / 8 / 15`** (`16K / 64K / 128K / 256K`, `NVFP4`, `tree32`): **`7,602 t/s` prefill @ 16K** (**`7,031–7,069 t/s`** @ 64K–256K), **`19.33–19.98 ms` target verify** (sub-20 ms @ 256K!), and **`52/60 (86.7%)` SWE-bench Verified @ `256K`** in **`87.2s/task`** (`5,233.3s` inf total — **`2.06×` faster** than `v32+v33`'s `179.3s/task`; `first30` `2.50×` faster at `70.8s/task`, `next30` `1.75×` faster at `103.6s/task`). Sub-`10 GB` `L.gate_up` offloading (`off=53..104`) also runs `128K` in `9.91 GB` and `4K` in `5.94 GB`.
  - **RTX 4090 (24 GB, `sm_89`, `v31`, `350W`):** **`654 tok/s` edit**, **`272` code**, **`216` reason** (`v25 450W`), **`3,767 tok/s` `128K` prefill** (`34.51s` vs `v29` `3,515` / `36.98s` on the same GPU, **`+7.2%`**, **`PASS`**, `18.58 GB`; `v25` @ `450W` pre-`v31`: `4,562`, `v23` @ `400W`: `4,706`).
  - **RTX 4080 (`sm_89`, `v37`, `225W`, `26.2 GB/s` H2D):** `tree32` beats `tree16` (`+6.5%` code, `+18.7%` reason) → **`364 tok/s` edit**, **`171` code**, **`96` prose**, **`172` reason** at `64K` (`off=11`), and **`227` edit / `123` code** at `256K` (`off=21`). Calibrated 16 GB `sm_89`/`sm_86` `auto_offload` adds `+2` layers (**`10 / 13 / 17 / 23`**) to account for non-aliased `!has_w4a4` workspace.
  - **RTX 3090 (24 GB, `sm_86`, `v37`, `350W`, `26.2 GB/s` H2D):** `tree16` is optimal on Ampere (`tree32` raises target step latency `+47%`) → **`330 tok/s` edit**, **`133` code**, **`76` prose**, **`130` reason** (`off=0`, `NVFP4`); **`8/8` (`100%`)** exact needles across `128K` (`d15/d50/d85`) and `240K` (`d50`) for both `NVFP4` and `K8V4` (`1,448–1,542 tok/s` prefill, **`5.8 GiB` (`5.9 GB`) free** at `240K` with `K8V4`; prior `v30` `128K` prefill: `1,661 tok/s` @ `320W`, `PASS`).
  - **RTX 3060 (12 GB, `sm_86`, `v37`, `170W`, `24.9 GB/s` H2D):** `v36` compaction drops `auto_offload` by 7–11 layers (`71/77` → **`64/66`** desktop-safe default; `62` verified headless): **`60.7 tok/s` edit**, **`26.6` code**, **`15.3` prose**, **`26.1` reason** at `64K` (`off=62`, `124 MiB` alloc free), **`54.7` edit / `24.0` code** at `128K` (`off=66`, `424 MiB` alloc free) with **`128K` needle `PASS`** (`601 tok/s` prefill).
  - **Native Zero-Python Vision (`v29`, `glimmer-serve --backend native --vision`):** Universal `sm_86;89;120a` `Q4_1`/`Q8_0` + `m16n8k16` BF16 FlashAttention-2 Vision Encoder (`0.9970` global cosine vs FP32 — closer than PyTorch BF16's `0.9958`, bit-exact resident vs host-stream): **`62.6 ms`** (`32x32` resident, `+1.62 GiB`) or **`114.8 ms`** (`240 MiB` host-streaming on 16 GB RTX 5080); verified end-to-end over OpenAI `/v1/chat/completions` (`base64` PNG/JPEG/WebP, OCR + color/shape recognition, `supports_image: true`).
  - **Manual cross-platform release workflow:** `.github/workflows/release-native.yml` (`workflow_dispatch` only — verified green on both Linux `ubuntu-22.04` `glibc <= 2.35` and Windows `windows-2022` MSVC+Ninja with CUDA 13.2 `sm_86;89;120a` + SLSA attestation; no automatic CI).
- **Apple Silicon, CPU, or AMD?** **`llama.cpp`** is the universal choice.

---

## Verified `v1.4-frontier` (`sm120`) / `v1.3-frontier` (`sm89`, `sm86`) Results Across RTX 3060+ GPUs

`sm120/` ships **`f7-frontier-v1` (`Marlin-Sm120 Pro`) + `workers/c22`**; `sm89/` and `sm86/` continue on verified **`f5-frontier-v1`**. On 12–16 GB cards, decode speed tracks **PCIe H2D bandwidth** — see **[docs/HARDWARE_MATRIX_V13.md](docs/HARDWARE_MATRIX_V13.md)** for the full 14-card table, `x8` vs `x16` notes, and desktop Gen4/Gen5 expectations.

| GPU | Arch | Stack / Host PCIe | Headline Speed (`short` / `32K` agent) | Long Context & Recall | Peak VRAM | Quality |
|---|---|---|---|---|---|---|
| **RTX 5090** (32 GB) | `sm_120` | `f7` + `c22` (VRAM-resident) | **`426.8` / `511.9` reason / `464.0` agent** (`582.4` edit, `15.69 ms` `vstep`, `14.12` lin) | `128K`: **`427`** · `240K`: **`444`** · `480K`: **`485`** · **`18/18`** | `23.8 GB` | **`GSM8K: 98.0%`** · `5/5` parity |
| **RTX 4090** (24 GB) | `sm_89` | `f5` + `c20` (VRAM-resident) | **`286.6` / `217.9 tok/s`** (edit **`225.7`**, `25.1 ms` `vstep`) | `128K`: `212–379` · `240K`: **`249–339`** · `480K`: **`197–285`** · **`18/18`** | `20.0 GB` | **`GSM8K: 98.0%`** · `5/5` parity |
| **RTX 3090** (24 GB) | `sm_86` | `f5` + `c20` (VRAM-resident) | **`223.4` / `189.9 tok/s`** (**`+69.2%`**, edit **`226.5`**) | `128K`: `184–279` · `240K`: **`170–215`** · `480K`: **`151–234`** · **`18/18`** | `19.9 GB` | **`GSM8K: 98.0%`** · `5/5` parity |
| **RTX 5080** (16 GB) | `sm_120` | `18mlp` (Gen5 x16, `57.7 GB/s`) | **`68.8 tok/s`** (`74.9 ms` `vstep`; `16mlp`: `161.5` / `66.9 ms`) | `128K`: `33.9s / 69–106 tok/s` · **`6/6`** (`16mlp`: `240K 6/6`) | `15.5 GB` | `0` OOM/fb · SWE-bench 60 (256K native): **`52/60` (`86.7%`)** |
| **RTX 5070 Ti** (16 GB) | `sm_120` | `18mlp` (Gen3 x16 Xeon, `13.1 GB/s`) | `21.2` / `18.6 tok/s` (`313 ms`; **Gen5 ~65–120**) | `128K`: `81.8s / 16–26 tok/s` · **`6/6`** | `15.8 GB` | `0` OOM (`10 kv_fb` tail of T3) |
| **RTX 5060 Ti 16G** | `sm_120` | `18mlp` (Gen4 x8, `13.7 GB/s`) | `23.4` / **`35.8 tok/s`** (`47.0` edit, `294 ms`; Gen5 x8 ~2×) | `128K`: `81.6s / 17–27 tok/s` · **`6/6`** | `15.8 GB` | `0` OOM / `0` fb |
| **RTX 4080** (16 GB) | `sm_89` | `14mlp` (Gen3 x16, `13.1 GB/s`) | `31.9` / **`28.0 tok/s`** (`225 ms`; **Gen4 ~50–90+**) | `128K`: `57.9s / 23–36 tok/s` · **`6/6`** | `15.3 GB` | `0` OOM / `0` fb |
| **RTX 4070 Ti S** (16 GB) | `sm_89` | `14mlp` (Gen3 x16 Xeon, `10.9 GB/s`) | `25.0` / `17.3 tok/s` (`271 ms`; **Gen4 ~45–85+**) | `128K`: `71.0s / 19–30 tok/s` · **`6/6`** | `15.3 GB` | `0` OOM / `0` fb |
| **RTX 4060 Ti 16G** | `sm_89` | `14mlp` (Gen4 x8, `13.3 GB/s`) | `27.2` / **`25.4 tok/s`** (`224 ms`, T4 `75.5`) | `128K`: `88.1s / 22–35 tok/s` · **`6/6`** | `15.2 GB` | `0` OOM / `0` fb |
| **RTX 5070** (12 GB) | `sm_120` | `40mlp` (Gen4 x16, `28.4 GB/s`) | `20.1` / **`32.9 tok/s`** (**`57.5` edit**, `321 ms`) | `128K`: **`6/6`** · `240K`: **`6/6` incl_r** (`14–27 tok/s`) | `9.8–10.7 GB` | `0` OOM / `0` fb |
| **RTX 4070** (12 GB) | `sm_89` | `36mlp` (Gen4 x8, `13.4 GB/s`) | `10.3` / `12.1 tok/s` (`562 ms`; **Gen4 x16 ~25–50**) | `128K`: `350s / 9–13 tok/s` · **`6/6`** | `9.4–10.4 GB` | `0` OOM / `0` fb |
| **RTX 4070 SUPER** (12 GB) | `sm_89` | `36mlp` (Gen3 x8 riser, `5.9 GB/s`) | `5.3` / `3–6 tok/s` (`1,299 ms`; **Gen4 x16 ~25–55**) | *(partial — slow x8 riser)* | — | PCIe wire-law verified |
| **RTX 3080 Ti** (12 GB) | `sm_86` | `36mlp` (Gen3 x16 Xeon, `12.0 GB/s`) | `9.5` / `9.1 tok/s` (`644 ms`; **Gen4 x16 ~20–45**) | `128K`: `534s / 7–11 tok/s` · **`6/6`** | `9.5–10.2 GB` | `0` OOM / `0` fb |
| **RTX 3060** (12 GB) | `sm_86` | `36mlp` (Gen3 x16 Xeon, `11.8 GB/s`) | `9.7` / `7.1 tok/s` (`721 ms`; **Gen4 x16 ~12–42 edit**) | `128K`: `575s / 7–11 tok/s` · **`6/6`** | `9.3–10.0 GB` | `0` OOM / `0` fb |

---

## Which Settings Should I Actually Use?

We benchmarked `reasoning_effort`, zero-shot latent looping, and test-time scaling across our frozen suites. **Keep `L=0` default** — zero-shot looping works cleanly in systems terms (`+10.2%` vstep for `+23%` depth on RTX 5080), but hurt accuracy without on-policy training ([docs/LOOPING_EFFORT_RESULTS.md](docs/LOOPING_EFFORT_RESULTS.md)).

| Workload | Benchmark | Recommended Setting | Verified Score | Why |
|---|---|---|---|---|
| **Math (fast & best)** | AIME 2024+2025 (`n=60`, `16K`) | **`medium`, `L=0`, `temp=0.0`** | **`57/60` (`95.0%`)** | Beats `high` (`56/60`) in **46% fewer tokens (`1.77×` faster)** |
| **Math (max accuracy)** | AIME 2024+2025 (`n=60`, `16K`) | **`medium`, `Maj@3` (`temp=0.6`)** | **`58/60` (`96.7%`)** | `58/59` (`98.3%`) on non-truncated problems |
| **Competition Math** | MATH-500 L5 (`n=48`, `8K`) | **`medium`, `L=0`, `temp=0.0`** | **`46/48` (`95.8%`)** | Beats `high` (`45/48`) in **51% fewer tokens (`2.23×` faster)** |
| **Competitive Coding** | LCB-Hard20 fresh (`n=20`, `32K`, Docker) | **`high`, `L=0`, `temp=0.0`** *(or `medium`)* | **`18/20` (`90.0%`)** | Crushes `xhigh` (`13/20`); `medium` hits **`17/20` (`85.0%`) in `2.69×` fewer tokens** |
| **Coding (max accuracy)** | LCB-Hard20 fresh (`n=20`, `32K`, Docker) | **`medium`, `CodeT Best-of-3` (`temp=0.6`)** | **`20/20` (`100.0%`)** | Cross-candidate consensus on public + synthetic inputs (`0` private leakage) |
| **Agentic Coding** | SWE-bench Verified (`n=60`, `256K` ctx, native `v40b`) | **`xhigh`, `L=0`** | **`52/60` (`86.7%`)** | `59/60` submitted (`0` errors); **`87.2s/task`** (`5,233.3s` inf — **`2.06×` faster** than `v32+v33`'s `179.3s/task` on 16 GB RTX 5080) |

---

## Quickstart (One Download — Zero Python, Zero CUDA Toolkit, Linux + Windows)

Download the attested **`v1.6-frontier`** universal native bundle (`sm_86;89;120a`, RTX 30/40/50) from **[GitHub Releases `v1.6-frontier`](https://github.com/rje/muse-opt/releases/tag/v1.6-frontier)**:

**Linux (`12 MB`, Ubuntu 22.04+ / `GLIBC_2.35`):**
```bash
curl -LO https://github.com/rje/muse-opt/releases/download/v1.6-frontier/glimmer-native-linux-x86_64-glibc235.tar.gz
tar -xzf glimmer-native-linux-x86_64-glibc235.tar.gz
./glimmer-native-linux-x86_64/glimmer-serve serve
```

**Windows x64 (`11 MB`, PowerShell):**
```powershell
Invoke-WebRequest -Uri https://github.com/rje/muse-opt/releases/download/v1.6-frontier/glimmer-native-windows-x86_64.zip -OutFile glimmer-native-windows-x86_64.zip
Expand-Archive glimmer-native-windows-x86_64.zip -DestinationPath .
.\glimmer-native-windows-x86_64\glimmer-serve.exe serve
```

`glimmer-serve` auto-detects your GPU, auto-selects the native zero-Python engine (`libglimmer_engine.so` / `glimmer_engine.dll`), auto-picks `K8V4` (`>= 22 GB`) or `NVFP4` (`< 22 GB`) and the optimal tree width (`tree32` on Blackwell/Ada, `tree16` on Ampere), downloads the universal `f7` weights from **[rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA](https://huggingface.co/rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA)** (Apache-2.0), verifies SHA-256 checksums, and starts an OpenAI-compatible server at `http://127.0.0.1:8000/v1`.

To verify SLSA build provenance (requires GitHub CLI `gh >= 2.49`):

```bash
gh attestation verify glimmer-native-linux-x86_64-glibc235.tar.gz --repo rje/muse-opt
gh attestation verify glimmer-native-windows-x86_64.zip --repo rje/muse-opt
```

### Opt-In Vision (`--vision`)

Vision builds live in separate **`<arch>-vision/`** HuggingFace folders (`+1.6 GB` VRAM loaded eagerly at startup) so text-only 12–16 GB GPUs stay as lean as possible by default.

- **`sm120-vision/` (RTX 5090 / 5080 / 5070 Ti):** **LIVE** — verified with **both** ExecuTorch `glimmer-serve --vision` and **zero-Python native `glimmer-serve --backend native --vision`** (`62.6 ms` resident / `114.8 ms` in `240 MiB` host-streaming on 16 GB RTX 5080, OpenAI `image_url` PNG/JPEG/WebP, `supports_image: true`).
- **`sm89-vision/` (RTX 4090 / 4080 / 4070 Ti S):** **LIVE** — verified on RTX 4090 (`supports_image: true`, `279.4 tok/s` cold / `202.3 tok/s` med code).
- **`sm86-vision/` (RTX 3090 / 3080 Ti):** **LIVE** — verified on RTX 3090 (`supports_image: true`, zero fallbacks/OOMs).

*(Note: `v1.3-frontier` `glimmer-serve` supports `--vision` directly when pointed at `--home` containing `model.pte`, `aoti_cuda_blob.ptd`, and `pos_embed.bin`; automatic `<arch>-vision/` download routing is on `main` and ships in the next attested release.)*

### Alternative: Shell Scripts (with Python venv)

```bash
git clone https://github.com/rje/muse-opt.git && cd muse-opt
bash scripts/install.sh
```

`install.sh` auto-detects your GPU architecture, downloads **only** the matching folder (`sm120/`, `sm89/`, or `sm86/`) + `v1.4-frontier` runtime binaries into `${GLIMMER_OPT_HOME:-~/.cache/glimmer-opt}`, and verifies SHA-256 checksums. Then launch the script matching your GPU VRAM (`http://127.0.0.1:8000/v1`):

### 24–32 GB GPUs (RTX 5090 / RTX 4090 / RTX 3090 — 100% VRAM resident)

```bash
bash scripts/serve_local_24gb.sh --context 262144        # up to --context 524288 (--sam-63 opt-in)
```

### 16 GB GPUs (RTX 5080, 5070 Ti, 5060 Ti 16G, 4080/S, 4070 Ti S, 4060 Ti 16G)

```bash
bash scripts/serve_local_16gb.sh --profile balanced-256k # auto-detects sm120 (18mlp) / sm89 & sm86 (14mlp)
bash scripts/serve_local_16gb.sh --profile deep-512k     # 24 MLPs, 480K context
```

### 12 GB GPUs (`≤10.7 GB` VRAM — RTX 5070, 4070/S, 3080 Ti, 3060)

```bash
bash scripts/serve_local_12gb.sh --profile balanced-128k             # RTX 5070: 31.6 tok/s @ 10.0 GB
bash scripts/serve_local_12gb.sh --profile headless-64k              # RTX 5070: 46.3 tok/s @ 10.4 GB
bash scripts/serve_local_12gb.sh --profile deep-256k --tiered-256k   # 12/12 needles @ 240K in 10.1 GB
```

### Build Worker From Source (CPU-only Docker, `GLIBC_2.34`)

```bash
bash scripts/build_worker_local.sh --patcher scripts/patch_executorch_c20.py
```

---

## Documentation Index

- **[docs/HARDWARE_MATRIX_V13.md](docs/HARDWARE_MATRIX_V13.md)** — Complete `v1.3-frontier` hardware matrix across **14 consumer GPUs (`RTX 3060+`)**, PCIe Gen3/4/5 × `x8`/`x16` wire-speed law, and per-card expectations.
- **[docs/ENGINE_COMPARISON_RESULTS.md](docs/ENGINE_COMPARISON_RESULTS.md)** — Same-host RTX 5090 shootout: Basalt `v0.11.0`, `llama.cpp` `b13714`, Meta stock `muse-inference`, and `c16`.
- **[docs/FRONTIER_4090_3090_AND_CODET_RESULTS.md](docs/FRONTIER_4090_3090_AND_CODET_RESULTS.md)** — RTX 4090 (`sm_89`) & RTX 3090 (`sm_86`) `f3-frontier + c16` (`18/18` needles each through `480K`) + CodeT consensus reranking (`20/20 = 100%`).
- **[docs/FRONTIER_12GB_AND_TTS_RESULTS.md](docs/FRONTIER_12GB_AND_TTS_RESULTS.md)** — Real RTX 5070 12 GB validation (`12/12` needles @ 240K in `10.1 GB`), `LCB-Hard20` effort sweep, and `Maj@3` / `Best-of-3` TTS.
- **[docs/LOOPING_EFFORT_RESULTS.md](docs/LOOPING_EFFORT_RESULTS.md)** — Overnight effort-gated latent looping campaign (`f4-loop` + `c17`, `medium` vs `high` discovery, why `L=0` stays default).
- **[docs/C16_FRONTIER_RESULTS.md](docs/C16_FRONTIER_RESULTS.md)** — `SAM-in-Tree` (`+49.5%` / `+83.1%` edit) and `draft_prefetch=1` on RTX 5080.
- **[docs/F3_FRONTIER_RESULTS.md](docs/F3_FRONTIER_RESULTS.md)** — `TidalDecode-3L` + pure-Triton `XAttention` prefill + `36/36` needles on RTX 5090.
- **[docs/UPSTREAM_PATCHES.md](docs/UPSTREAM_PATCHES.md)** — Complete patch registry and 4-PR upstream split.
- **[docs/RELEASE_GUIDE.md](docs/RELEASE_GUIDE.md)** — Release artifacts, checksum checklist, and publishing steps.

## Local CPU Verification

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q
```
