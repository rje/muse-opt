# smiddy

**Simple, fast, zero-Python CUDA inference for Qwen4, Gemma-4, Qwen3 & Muse Glimmer 1.5 on everyday RTX GPUs.**

> Project page: **[https://rje.github.io/smiddy/](https://rje.github.io/smiddy/)** · Version: **`v3.0.0`** · License: **Apache-2.0**

`smiddy` is a standalone C++/CUDA engine (`native/smiddy-engine/`, **zero `libcublas`**, `sm_86 / sm_89 / sm_120a`) and Rust OpenAI-compatible server (`native/smiddy-serve/`). Pick a model, run one command — weights, tokenizer, and speculative drafter download automatically with zero Python, PyTorch, or CUDA toolkit required.

---

## Supported Models

| Preset | Model | Target Weights | Quant | Disk | VRAM (Min / Res.) | Host RAM | Command |
|---|---|---|---|---|---|---|---|
| **`qwen4`** | Qwen4-35B-A3B | [`rjevans/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/rjevans/Qwen4-35B-A3B-NVFP4) | **Custom NVFP4** *(upstream BF16/FP8 only)* | `~43 GB` | `12G+` / `20.0 GiB` | `32–64 GB`* | `smiddy run qwen4` |
| **`gemma4`** | Gemma-4-31B-IT | [`rjevans/Gemma-4-31B-IT-NVFP4`](https://huggingface.co/rjevans/Gemma-4-31B-IT-NVFP4) | **Custom NVFP4** *(upstream BF16/FP8 only)* | `~21 GB` | `12G+` / `18.6–22.6 GiB` | `16 GB` (`32 GB` offload) | `smiddy run gemma4` |
| **`qwen3`** | Qwen3-30B-A3B | [`nvidia/Qwen3-30B-A3B-FP4`](https://huggingface.co/nvidia/Qwen3-30B-A3B-FP4) | **Stock FP4** | `~18 GB` | `12G+` / `17.6–18.1 GiB` | `16 GB` (`32 GB` offload) | `smiddy run qwen3` |
| **`glimmer15`** | Muse Glimmer 1.5 (30B) | [`rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA`](https://huggingface.co/rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA) | **Exact Meta INT4** *(repacked `.ptd`)* | `~17.4 GB` | `10G+` / `14.9–18.2 GiB` | `16 GB` (`16–32 GB` off.) | `smiddy run glimmer15` |

*\*Qwen4's 22 GB FP8 PLE n-gram table stays memory-mapped in host RAM page cache (0 VRAM). 32 GB RAM is tight; **64 GB+ RAM** is strongly recommended. Companion drafters auto-pull: `RadixArk/Qwen4-35B-A3B-Dflash2`, `google/gemma-4-31b-it-assistant` (4L MTP), and `RedHatAI/Qwen3-30B-A3B-speculator.dflash` (5L DFlash).*

---

## What to Expect on Your GPU

Memory and speed vary significantly by model (greedy `temp=0`, Q4 KV cache). Every **smiddy** run scored **100% NIAH PASS**. On dual GPUs, weights split across both cards (**~8–11 GiB per GPU**, leaving the rest free); **PP** is default (`--gpu-split all`) and **TP=2** is opt-in (`SMIDDY_TP=1`).

### Qwen4-35B-A3B (`qwen4` — Custom NVFP4)

*Why Qwen4 needs **32–64 GB System RAM** even on `1×`/`2× 5090`: its **22 GB FP8 PLE n-gram table** stays memory-mapped in host RAM page cache (0 VRAM) on every GPU setup. Transformer weights + KV fit in **~20 GiB total VRAM** (`~10.1 + 10.6 GiB/GPU` on `2×5090`).*

| GPU Setup | Mode | VRAM Used | System RAM | Decode | Prefill |
|---|---|---|---|---|---|
| **1× RTX 3060** (12 GB) | Offload (32K) | `11.4 GiB` | `64 GB rec.` *(22 GB PLE + ~9 GB off.)* | **`157 tok/s`** *(24K: 131)* | `2,153 tok/s` |
| **1× RTX 5080** (16 GB) | Offload (128K probe*) | `15.3 GiB` | `64 GB rec.` *(22 GB PLE + ~5 GB off.)* | **`187 tok/s`** *(96K: 114)* | `3,772 tok/s` |
| **1× RTX 3090** (24 GB) | Resident (128K) | `20.1 GiB` *(19.5 @ 32K)* | `32–64 GB` *(22 GB PLE in RAM)* | **`392–468 tok/s`** *(96K: 277)* | `5,192 tok/s` |
| **1× RTX 4090** (24 GB) | Resident (128K) | `20.0 GiB` *(19.4 @ 32K)* | `32–64 GB` *(22 GB PLE in RAM)* | **`569–627 tok/s`** *(96K: 444)* | `8,696 tok/s` |
| **1× RTX 5090** (32 GB) | Resident (128K) | `20.0 GiB` *(19.5 @ 32K)* | `32–64 GB` *(22 GB PLE in RAM)* | **`688–860 tok/s`** *(96K: 600)* | `14,244 tok/s` |
| **2× RTX 3060** (24 GB) | PP resident (32K) | `18.9 GiB` *(`9.6 + 9.2`/GPU)* | `32–64 GB` *(22 GB PLE in RAM)* | **`156–172 tok/s`** *(24K: 132)* | `1,666 tok/s` |
| **2× RTX 3090** (48 GB) | TP=2 (`SMIDDY_TP=1`, 128K) | `20.6 GiB` *(`10.6 + 10.0`/GPU)* | `32–64 GB` *(22 GB PLE in RAM)* | **`442–451 tok/s`** *(96K: 313 · PP: 373)* | `4,295 tok/s` |
| **2× RTX 4090** (48 GB) | TP=2 (`SMIDDY_TP=1`, 128K) | `20.9 GiB` *(`10.7 + 10.2`/GPU)* | `32–64 GB` *(22 GB PLE in RAM)* | **`606 tok/s`** *(24K: 499 · 96K: 445)* | `6,198 tok/s` *(PP: 8,081)* |
| **2× RTX 5090** (64 GB) | PP default (128K**) | `20.7 GiB` *(`10.1 + 10.6`/GPU)* | `32–64 GB` *(22 GB PLE in RAM)* | **`649–819 tok/s`** *(96K: 558)* | `12,493 tok/s` |

### Gemma-4-31B-IT (`gemma4` — Custom NVFP4)

*No PLE table — **16 GB System RAM** is plenty when resident (`~2–3 GB` used). Weights + KV fit in **~18.6–22.6 GiB total VRAM** (`~9–11.6 GiB/GPU` on dual rigs). **32 GB RAM** is only needed when offloading on 12–16 GB single GPUs.*

| GPU Setup | Mode | VRAM Used | System RAM | Decode | Prefill |
|---|---|---|---|---|---|
| **1× RTX 3060** (12 GB) | Offload (32K) | `11.5 GiB` | `32 GB` *(~10 GB offloaded)* | `10–12 tok/s` *(24K: 12)* | `340 tok/s` |
| **1× RTX 5080** (16 GB) | Offload (32K probe*) | `15.3 GiB` | `32 GB` *(~6 GB offloaded)* | `60 tok/s` *(24K: 39)* | `1,099 tok/s` |
| **1× RTX 3090** (24 GB) | Resident (32K / 128K) | `20.4 / 22.6 GiB` | `16 GB` *(~2–3 GB used)* | `59–68 tok/s` *(24K: 54 · 96K: 23)* | `1,046 tok/s` |
| **1× RTX 4090** (24 GB) | Resident (32K / 128K) | `20.3 / 22.5 GiB` | `16 GB` *(~2–3 GB used)* | `100–118 tok/s` *(24K: 102 · 96K: 45)* | `2,229 tok/s` |
| **1× RTX 5090** (32 GB) | Resident (32K / 128K) | `18.6 / 20.7 GiB` | `16 GB` *(~2–3 GB used)* | **`175–220 tok/s`** *(24K: 168 · 96K: 57)* | `3,092 tok/s` |
| **2× RTX 3060** (24 GB) | PP resident (32K) | `18.1 GiB` *(`8.8 + 9.3`/GPU)* | `16 GB` *(~2–3 GB used)* | `26–43 tok/s` *(24K: 22)* | `651 tok/s` |
| **2× RTX 3090** (48 GB) | TP=2 (`SMIDDY_TP=1`, 128K) | `21.6 GiB` *(`11.5 + 10.1`/GPU)* | `16 GB` *(~2–3 GB used)* | **`82–106 tok/s`** *(24K: 88 · 96K: 36)* | `1,044 tok/s` *(PP: 1,620)* |
| **2× RTX 4090** (48 GB) | TP=2 (`SMIDDY_TP=1`, 128K) | `21.9 GiB` *(`11.6 + 10.3`/GPU)* | `16 GB` *(~2–3 GB used)* | **`142–165 tok/s`** *(24K: 149 · 96K: 70)* | `1,759 tok/s` *(PP: 4,131)* |
| **2× RTX 5090** (64 GB) | PP default (128K**) | `21.3 GiB` *(`10.2 + 11.2`/GPU)* | `16 GB` *(~2–3 GB used)* | **`174–218 tok/s`** *(24K: 169 · TP=2 96K: 78)* | `5,375 tok/s` |

### Qwen3-30B-A3B (`qwen3` — Stock FP4)

*No PLE table — **16 GB System RAM** is plenty when resident (`~1–2 GB` used). Weights + KV fit in **~17.1–18.2 GiB total VRAM** (`~8.4–9.3 GiB/GPU` on dual rigs). **32 GB RAM** is only needed when offloading experts on 12–16 GB single GPUs.*

| GPU Setup | Mode | VRAM Used | System RAM | Decode | Prefill |
|---|---|---|---|---|---|
| **1× RTX 3060** (12 GB) | Offload (32K) | `11.4 GiB` | `32 GB` *(~7 GB experts off.)* | **`121–167 tok/s`** *(24K: 59)* | `1,248 tok/s` |
| **1× RTX 5080** (16 GB) | Offload (32K probe*) | `15.3 GiB` | `32 GB` *(~3 GB experts off.)* | `104–111 tok/s` *(24K: 66)* | `3,063 tok/s` |
| **1× RTX 3090** (24 GB) | Resident (32K) | `17.8 GiB` | `16 GB` *(~1–2 GB used)* | **`238–305 tok/s`** *(24K: 148)* | `2,708 tok/s` |
| **1× RTX 4090** (24 GB) | Resident (32K) | `18.0 GiB` | `16 GB` *(~1–2 GB used)* | **`375–434 tok/s`** *(24K: 240)* | `6,476 tok/s` |
| **1× RTX 5090** (32 GB) | Resident (32K) | `17.6 GiB` | `16 GB` *(~1–2 GB used)* | **`546–767 tok/s`** *(24K: 350)* | `9,621 tok/s` |
| **2× RTX 3060** (24 GB) | PP resident (32K) | `17.1 GiB` *(`8.7 + 8.4`/GPU)* | `16 GB` *(~1–2 GB used)* | **`139–169 tok/s`** *(24K: 67)* | `1,161 tok/s` |
| **2× RTX 3090** (48 GB) | TP=2 (`SMIDDY_TP=1`, 32K) | `17.8 GiB` *(`9.1 + 8.7`/GPU)* | `16 GB` *(~1–2 GB used)* | **`301–380 tok/s`** *(24K: 201)* | `3,367 tok/s` |
| **2× RTX 4090** (48 GB) | TP=2 (`SMIDDY_TP=1`, 32K) | `18.1 GiB` *(`9.3 + 8.8`/GPU)* | `16 GB` *(~1–2 GB used)* | **`402–558 tok/s`** *(24K: 316)* | `5,020 tok/s` *(PP: 6,113)* |
| **2× RTX 5090** (64 GB) | PP default (32K**) | `18.2 GiB` *(`8.9 + 9.3`/GPU)* | `16 GB` *(~1–2 GB used)* | **`540–737 tok/s`** *(24K: 333)* | `8,442 tok/s` |

### Muse Glimmer 1.5 (`glimmer15` — Exact Meta INT4)

*Smallest VRAM footprint — **16 GB System RAM** is plenty when resident (`~1–2 GB` used). Fits in **~14.8–16.2 GiB total VRAM** at 32K–128K (`18.2 GiB` at 480K on `1×5090`), splitting to **`~7.5–8.3 GiB/GPU`** on dual rigs. `2×3090` was not separately benchmarked (fits resident in `~8 GiB/GPU` PP or on a single 3090).*

| GPU Setup | Mode | VRAM Used | System RAM | Decode | Prefill |
|---|---|---|---|---|---|
| **1× RTX 3060** (12 GB) | Offload (32K) | `9.9 GiB` | `16–32 GB` *(~7 GB offloaded)* | `6–25 tok/s` *(32K edit: 31.5)* | `612 tok/s` |
| **1× RTX 5080** (16 GB) | Offload (32K–128K) | `15.3 GiB` | `16–32 GB` *(~3 GB offloaded)* | **`274–743 tok/s`** *(52/60 SWE-bench)* | — |
| **1× RTX 3090** (24 GB) | Resident (32K) | `14.9 GiB` | `16 GB` *(~1–2 GB used)* | `34–125 tok/s` *(edit: 317)* | `1,528 tok/s` |
| **1× RTX 4090** (24 GB) | Resident (32K) | `15.0 GiB` | `16 GB` *(~1–2 GB used)* | `63–259 tok/s` *(edit: 640)* | `4,758 tok/s` |
| **1× RTX 5090** (32 GB) | Resident (32K / 480K) | `14.8 / 18.2 GiB` | `16 GB` *(~1–2 GB used)* | **`106–431 tok/s`** *(480K: 271–369)* | `9,207 tok/s` *(480K: 7,511)* |
| **2× RTX 3060** (24 GB) | PP resident (32K) | `15.3 GiB` *(`7.5 + 7.7`/GPU)* | `16 GB` *(~1–2 GB used)* | `15–60 tok/s` *(24K: 60)* | `604 tok/s` |
| **2× RTX 4090** (48 GB) | PP resident (128K) | `16.2 GiB` *(`8.3 + 8.0`/GPU)* | `16 GB` *(~1–2 GB used)* | `65–256 tok/s` *(96K: 86)* | `4,414 tok/s` |
| **2× RTX 5090** (64 GB) | PP resident (128K) | `16.0 GiB` *(`8.1 + 7.8`/GPU)* | `16 GB` *(~1–2 GB used)* | **`104–419 tok/s`** *(96K: 134)* | `10,755 tok/s` |

*\*RTX 5080 Qwen4/Gemma-4/Qwen3 numbers use the direct C-API `probe_spec_stats.py` harness. \*\*On `2×5090` over PCIe without NVLink, default PP beats `SMIDDY_TP=1` because each 5090 step is already ~5 ms; on `2×3090` and `2×4090`, opt-in `SMIDDY_TP=1` wins across all 3 models.*

**System requirements:** NVIDIA RTX 30/40/50 (`sm_86+`; A6000/L40S covered), **driver `>= 580`** (`595+` rec.), AVX2 CPU, Linux `glibc >= 2.35` or Windows x64 (VC++ Redist 2015–2022). PCIe lanes matter on 12–16 GB offload cards and `SMIDDY_TP=1` (mapped pinned host bounce); no impact on 24–32 GB resident single-card or PP.

---

## Quickstart

```bash
./smiddy models                                  # list presets & hardware requirements
./smiddy run qwen4                               # model id: qwen4-35b-a3b
./smiddy run gemma4                              # model id: gemma-4-31b-it
./smiddy run qwen3                               # model id: qwen3-30b-a3b
./smiddy run glimmer15                           # model id: glimmer_1_5 (--vision, --sam-repo)

./smiddy run qwen4 --gpu-split all               # dual-GPU PP (default, best on 2×5090)
SMIDDY_TP=1 ./smiddy run qwen4 --gpu-split all   # opt-in dual-GPU TP=2 (best on 2×3090 & 2×4090)
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","max_tokens":4096,"messages":[{"role":"user","content":"Write a Rust LRU cache."}]}'
```

**Useful knobs:** `--context <N>` · `--no-assistant` · `--home <DIR>` / `SMIDDY_HOME` · `HF_TOKEN` · `SMIDDY_TP=1` (`SMIDDY_TP_AR_CTAS=16`) · `SMIDDY_KV_Q4=0` (INT8 KV) · `SMIDDY_W4A4=0|1` (auto-off on Gemma-4 `sm_120a`).

---

<details>
<summary><b>Full Dual-GPU Comparison (PP vs TP=2 vs QEngine TP=2 vs llama.cpp)</b></summary>

| Rig & Model | Engine | Short med / bat | Prefill | d@24K | d@96K | Peak VRAM (Total: G0+G1) |
|---|---|---:|---:|---:|---:|---:|
| **2×5090** Qwen4 128K | **smiddy PP** | **`648.8 / 819.4`** | **`12,493`** | **`581.4 PASS`** | **`557.5 PASS`** | **`20.7 GiB`** (`10.1+10.6`) |
| **2×5090** Qwen4 128K | smiddy TP=2 | `572.9 / 572.9` | `2,826` | `469.3 PASS` | `399.4 PASS` | `21.0 GiB` (`10.8+10.2`) |
| **2×5090** Qwen4 128K | QEngine TP=2 | `572.1 / 572.1` | `11,944` | `320.9 PASS` | `302.7 PASS` | `60.3 GiB` (`30.2+30.2`) |
| **2×5090** Qwen4 128K | `llama.cpp` | `198.1 / 205.6` | `10,050` | `188.2 PASS` | `171.1 PASS` | `24.5 GiB` (`12.1+12.5`) |
| **2×5090** Gemma-4 32K/128K | **smiddy PP** | **`174.2 / 217.7`** | **`5,375`** | **`169.4 PASS`** | `59.8 PASS` | `21.3 GiB` (`10.2+11.2`) |
| **2×5090** Gemma-4 32K/128K | smiddy TP=2 | `126.1 / 211.8` | `714` | `147.2 PASS` | **`77.9 PASS`** | `22.1 GiB` (`11.7+10.4`) |
| **2×5090** Gemma-4 32K/128K | `llama.cpp` | `72.1 / 72.0` | `5,271` | `59.1 FAIL` | `38.6 FAIL` | `24.7 GiB` (`12.3+12.5`) |
| **2×5090** Qwen3 32K | **smiddy PP** | **`540.0 / 737.3`** | `8,442` | **`333.2 PASS`** | — | `18.2 GiB` (`8.9+9.3`) |
| **2×5090** Qwen3 32K | smiddy TP=2 | `349.4 / 444.9` | `2,278` | `277.6 PASS` | — | `18.3 GiB` (`9.4+9.0`) |
| **2×5090** Qwen3 32K | `llama.cpp` | `338.3 / 338.3` | `16,847` | `176.9 PASS` | — | `19.7 GiB` (`10.1+9.6`) |
| **2×5090** Glimmer 1.5 32K/128K | smiddy PP | **`104.5 / 126.0`** | `10,755` | **`419.1 PASS`** | **`134.3 PASS`** | `16.0 GiB` (`8.1+7.8`) |
| **2×4090** Qwen4 128K | smiddy PP | `575.2 / 575.2` | `8,081` | `383.0 PASS` | `427.7 PASS` | `20.5 GiB` (`10.0+10.5`) |
| **2×4090** Qwen4 128K | **smiddy TP=2** | **`605.6 / 606.9`** | `6,198` | **`498.6 PASS`** | **`445.0 PASS`** | **`20.9 GiB`** (`10.7+10.2`) |
| **2×4090** Qwen4 128K | QEngine TP=2 | `690.5 / 690.5` | `15,180` | `348.8 PASS` | `412.1 PASS` | `44.9 GiB` (`22.5+22.5`) |
| **2×4090** Qwen4 128K | `llama.cpp` | `150.5 / 150.5` | `9,202` | `140.2 PASS` | `129.4 PASS` | `24.3 GiB` (`11.9+12.3`) |
| **2×4090** Gemma-4 32K/128K | smiddy PP | `115.5 / 152.3` | `4,131` | `100.8 PASS` | `47.2 PASS` | `21.1 GiB` (`10.0+11.1`) |
| **2×4090** Gemma-4 32K/128K | **smiddy TP=2** | **`141.8 / 165.0`** | `1,759` | **`149.3 PASS`** | **`69.5 PASS`** | `21.9 GiB` (`11.6+10.3`) |
| **2×4090** Gemma-4 32K/128K | `llama.cpp` | `44.7 / 44.7` | `3,968` | `36.5 FAIL` | `23.9 FAIL` | `24.5 GiB` (`12.1+12.4`) |
| **2×4090** Qwen3 32K | smiddy PP | `370.8 / 449.1` | `6,113` | `244.9 PASS` | — | `18.0 GiB` (`8.8+9.2`) |
| **2×4090** Qwen3 32K | **smiddy TP=2** | **`402.4 / 557.6`** | `5,020` | **`315.6 PASS`** | — | `18.1 GiB` (`9.3+8.8`) |
| **2×4090** Qwen3 32K | `llama.cpp` | `251.5 / 251.5` | `12,880` | `136.3 PASS` | — | `19.4 GiB` (`9.9+9.5`) |
| **2×4090** Glimmer 1.5 32K/128K | smiddy PP | **`64.8 / 64.8`** | `4,414` | **`255.8 PASS`** | **`85.7 PASS`** | `16.2 GiB` (`8.3+8.0`) |
| **2×3090** Qwen4 128K | smiddy PP | `373.0 / 382.3` | `4,293` | `322.4 PASS` | `306.9 PASS` | `20.2 GiB` (`9.8+10.3`) |
| **2×3090** Qwen4 128K | **smiddy TP=2** | **`442.1 / 450.8`** | `4,295` | **`318.7 PASS`** | **`312.8 PASS`** | **`20.6 GiB`** (`10.6+10.0`) |
| **2×3090** Qwen4 128K | QEngine TP=2 | `523.6 / 523.6` | `5,693` | `276.9 PASS` | `299.1 PASS` | `45.0 GiB` (`22.5+22.5`) |
| **2×3090** Qwen4 128K | `llama.cpp` | `125.7 / 125.9` | `4,636` | `116.6 PASS` | `106.5 PASS` | `24.0 GiB` (`11.8+12.2`) |
| **2×3090** Gemma-4 32K/128K | smiddy PP | `64.7 / 72.1` | `1,620` | `47.6 PASS` | `16.5 PASS` | `20.8 GiB` (`9.9+10.9`) |
| **2×3090** Gemma-4 32K/128K | **smiddy TP=2** | **`82.0 / 105.7`** | `1,044` | **`88.2 PASS`** | **`36.2 PASS`** | `21.6 GiB` (`11.5+10.1`) |
| **2×3090** Gemma-4 32K/128K | `llama.cpp` | `39.5 / 39.5` | `1,672` | `32.0 FAIL` | `21.2 FAIL` | `24.2 GiB` (`12.0+12.2`) |
| **2×3090** Qwen3 32K | smiddy PP | `264.5 / 344.9` | `2,844` | `162.5 PASS` | — | `17.7 GiB` (`8.6+9.0`) |
| **2×3090** Qwen3 32K | **smiddy TP=2** | **`301.0 / 380.2`** | **`3,367`** | **`200.5 PASS`** | — | `17.8 GiB` (`9.1+8.7`) |
| **2×3090** Qwen3 32K | `llama.cpp` | `207.6 / 209.6` | `5,338` | `80.7 PASS` | — | `19.1 GiB` (`9.8+9.3`) |
| **2×3060** Qwen4 32K | smiddy PP *(vs `llama.cpp` `67.3`)* | **`156.1`** | `1,666` | **`132.4 PASS`** | — | `18.9 GiB` (`9.6+9.2`) |
| **2×3060** Gemma-4 32K | smiddy PP *(vs `llama.cpp` `17.1` FAIL)* | **`26.4 / 43.2`** | `651` | **`22.1 PASS`** | — | `18.1 GiB` (`8.8+9.3`) |
| **2×3060** Qwen3 32K | smiddy PP *(`llama.cpp` OOM)* | **`138.9 / 168.7`** | `1,161` | **`67.3 PASS`** | — | `17.1 GiB` (`8.7+8.4`) |
| **2×3060** Glimmer 1.5 32K | smiddy PP | **`15.1`** | `604` | **`60.1 PASS`** | — | `15.3 GiB` (`7.5+7.7`) |

</details>

<details>
<summary><b>Glimmer 1.5 RTX 5090 Shootout (vs Basalt v0.12.0, llama.cpp & Meta Stock)</b></summary>

| Engine (RTX 5090, 32 GB) | 32K Agent Wall / Edit | 480K Prefill | 480K Decode | Peak VRAM | Needles |
|---|---|---|---|---|---|
| **`smiddy`** (`K8V4`, 400W, HTTP) | **`8.62s`** (`1,986` edit) | **`7,511 tok/s`** (`600W`: `10,690`) | **`271–369 tok/s`** | **`19.5 GB`** (`18.2 GiB`) | **`18/18`** |
| **Basalt `v0.12.0`** (`int8`/`nvfp4`, 400W) | `14.96s` (`292` edit) | `3,105 tok/s` | `145–200 tok/s` | `21.3 GB` (`19.8 GiB`) | `18/18` |
| **`llama.cpp` `b13714`** (`Q4_K`, `q4_1` KV) | `39.02s` (`142` edit) | `2,208 tok/s` (`240K`) | — | `19.0 GB` (`256K`) | `12/12` (`240K`) |
| **Meta stock `0.1.0rc7`** | `51.44s` (`193` edit) | `2,423 tok/s` | `105–126 tok/s` | `25.6 GB` | `18/18` |

</details>

## Build From Source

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

## Documentation & License

- [docs/ENGINE_COMPARISON_RESULTS.md](docs/ENGINE_COMPARISON_RESULTS.md) · [docs/HARDWARE_MATRIX_V13.md](docs/HARDWARE_MATRIX_V13.md) · [docs/LOOPING_EFFORT_RESULTS.md](docs/LOOPING_EFFORT_RESULTS.md) · [docs/UPSTREAM_PATCHES.md](docs/UPSTREAM_PATCHES.md) · [docs/RELEASE_GUIDE.md](docs/RELEASE_GUIDE.md)
- **Apache-2.0.** Meta, Muse, Glimmer, Qwen, and Gemma are trademarks of their respective owners; no affiliation implied.
