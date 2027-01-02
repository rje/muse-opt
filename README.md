# smiddy

**Simple, fast, zero-Python CUDA inference for Muse Glimmer 1.5, Qwen4, Gemma-4 & Qwen3-Coder on everyday RTX GPUs.**

> Project page: **[https://rje.github.io/smiddy/](https://rje.github.io/smiddy/)** · Version: **`v3.4.0`** · License: **Apache-2.0**

`smiddy` is a standalone C++/CUDA engine (`native/smiddy-engine/`, **zero `libcublas`**, `sm_86 / sm_89 / sm_120a`) and Rust OpenAI-compatible server (`native/smiddy-serve/`). Pick a model, run one command — weights, tokenizer, and speculative drafter download automatically with zero Python, PyTorch, or CUDA toolkit required.

---

## Supported Models

| Preset | Model | Target Weights | Quant | Disk | VRAM (Min / Res.) | Host RAM | Command |
|---|---|---|---|---|---|---|---|
| **`glimmer15`** | Muse Glimmer 1.5 (30B) | [`rjevans/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/rjevans/Muse-Glimmer-1.5-30B-NVFP4) | **Exact Meta INT4** *(standard `.safetensors`)* | `~17.4 GB` | `8G+` / `15.9–18.2 GiB` | **`2.3–2.7 GiB` res./4-off. (`v3.1.2+`) · `12.0 GiB` @ 8G** *(Rec: `16 GB`)* | `smiddy run glimmer15` |
| **`qwen4`** | Qwen4-35B-A3B | [`rjevans/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/rjevans/Qwen4-35B-A3B-NVFP4) | **Custom NVFP4** *(upstream BF16/FP8 only)* | `~43 GB` | `8G+` / `20.0 GiB` | **`~18 GB` (`--ple-stream on`) / `24+ GB` mmap** *(Rec: `32 GB` SSD · `64 GB` mmap)* | `smiddy run qwen4` |
| **`gemma4`** | Gemma-4-31B-IT | [`rjevans/Gemma-4-31B-IT-NVFP4`](https://huggingface.co/rjevans/Gemma-4-31B-IT-NVFP4) | **Custom NVFP4** *(upstream BF16/FP8 only)* | `~21 GB` | `8G+` / `18.6–22.6 GiB` | **`~2–3 GB` res. / `21–29 GB` off.** *(Rec: `16 GB` / `32 GB`)* | `smiddy run gemma4` |
| **`qwen3-coder`** | Qwen3-Coder-30B-A3B-Instruct | [`Xylolabs/Qwen3-Coder-30B-A3B-Instruct-NVFP4`](https://huggingface.co/Xylolabs/Qwen3-Coder-30B-A3B-Instruct-NVFP4) | **`W4A16_NVFP4`** *(BF16 `lm_head`)* | `~19 GB` | `8G+` / `17.6–18.1 GiB` | **`~2–3 GB` res. / `18–20 GiB` off.** *(Rec: `16 GB` / `32 GB`)* | `smiddy run qwen3-coder` |

*\*Qwen4's 22 GB FP8 PLE n-gram table stays off VRAM (0 VRAM). In `v3.1.0+`, `--ple-stream auto` (default) streams it from NVMe SSD (`~18 GiB` RAM on 8–16 GB offload cards w/ ~16.5 GiB pinned buffers; `~3–4 GB` on 24 GB+ resident cards) or uses full host RAM mmap on 64 GB+ hosts (`~24–38 GiB` total RSS after the load-spike fix). Companion drafters auto-pull: `RadixArk/Qwen4-35B-A3B-Dflash2`, `google/gemma-4-31b-it-assistant` (4L MTP), and `z-lab/Qwen3-Coder-30B-A3B-DFlash` (`K=7`). `qwen3-coder` replaces the retired April-2025 `qwen3` preset in `v3.2.0`.*

---

## v3.4.0 Verified Benchmarks (RTX 5080, 16 GB)

All 4 presets (100% pure `.safetensors`, zero `.ptd` dependency) pass **`scripts/release_gate.py --check-parity` (40/40, 100%)** including streaming tool calls, live `/v1/responses`, sampled `T=0.7 + rep=1.05 + pres=0.5`, 16K multi-turn SWA ring wrap, same-process exact greedy parity vs `prefix_cache=false`, and `multisession_host_ram_parity` (alternating Session A/B Host-RAM KV swap with exact greedy parity), plus **4/4 zero-flag `smiddy serve <preset>`** smokes. Pure LLM replay speed (excluding tool time) and SWE-bench E2E wall time (including Docker/`pytest`) are reported separately:

### Pure LLM 16K 6-Turn Coding-Agent Replay (`scripts/bench_coding_agent.py`)

| Preset | Wall | Cache Hit | Cold / Cached TTFT p50 | Overall Decode | Edit Decode | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **`glimmer15`** *(v3.3.0)* | **`18.99s`** | `80.2%` | `2,640 / 372 ms` | **`273.0 tok/s`** | `226.2 tok/s` | `15,600 MiB` |
| **`qwen4`** *(v3.3.0)* | `20.04s` | `80.3%` | `2,894 / 178 ms` | **`244.9 tok/s`** | `273.9 tok/s` | `15,636 MiB` |
| **`qwen3-coder`** *(v3.4.0)* | **`19.66s`** | **`83.0%`** *(T5 `99.8%`)* | `2,868 / 289 ms` | **`243.0 tok/s`** | **`373.0 tok/s`** *(T5 `394.7`)* | `15,654 MiB` |
| **`gemma4`** *(v3.3.0)* | `88.99s` | `80.4%` | `11,308 / 1,836 ms` | `55.3 tok/s` | `74.0 tok/s` | `15,736 MiB` |

**v3.4.0 highlights (measured on RTX 5080):**
- **DFlash Tensor-Core (`m16n8k16`) Split-KV INT8 SDPA:** cuts `qwen3-coder` 30K drafting **6.32×** (`15.77 → 2.50 ms`), lifting 30K decode **+82.9%** (`59.7 → 109.2 tok/s`, exact greedy match) and 16K coding-agent decode **+45.7%** vs scalar (**+36.3%** vs `v3.3.0`'s `178.2 tok/s`, wall `25.33s → 19.66s`).
- **Multi-Session Host-RAM KV Prefix Cache (`--kv-cache-ram-mb` / `SMIDDY_KV_RAM_MB`, default 4 GiB):** speeds up alternating 18–20.6K Session A/B TTFT **6.2×–7.9×** on `qwen4` (`1,098 → 139–177 ms`), **11.4×–13.4×** on `gemma4` (`11,594 → 863–1,020 ms`), and **5.6×–5.8×** on `qwen3-coder` (`2,647 → 452–471 ms`) with 100% exact parity.
- **Opt-in RoPE Pre-Key Mean Removal (`SMIDDY_CALIBRATE_KV_MU` / `SMIDDY_KV_KEY_MEAN`):** `<100 KB` GPU-calibrated sidecar (`0%` overhead when off; `+4.1%` decode / `+6.9%` 30K prefill when enabled on `qwen3-coder`; fixes stock-Q4 key-outlier drift). See also the KVBits engineering evaluation in [docs/KVBITS_EVALUATION.md](docs/KVBITS_EVALUATION.md).

### SWE-bench Verified 30-Task E2E (`mini-swe-agent` 3.1.0, incl. Docker/`pytest`)

| Preset | Config | Resolved | Non-Empty Patches | Avg Steps | Median / Mean E2E Wall |
|---|---|---:|---:|---:|---:|
| **`glimmer15`** | `131K`, `re=xhigh`, `T=0.0` (`v3.2.0`) | **`27/30 (90.0%)`** | `30/30` | `33.2` | `61.5s / 73.5s` |
| **`qwen4`** | `256K`, `re=high`, `T=0.0` (`v3.2.0`) | **`27/30 (90.0%)`** | `30/30` | `26.3` | **`44.7s / 142.8s`** |
| **`gemma4`** | `64K`, `re=high`, `T=0.0` (`v3.2.0`; `v3.3.0` canary `5/8`, `0` `<channel\|>` leaks) | `23/30 (76.7%)` | `29/30` | `31.5` | `172.6s / 209.3s` |
| **`qwen3-coder`** | `64K`, `T=0.7`, `p=0.8`, `k=20`, `rep=1.05`, `step=100` (`v3.3.0`) | **`12/30 (40.0%)`** | `29/30*` | `53.4` | `74.8s / 78.0s` |

*\*All 4 models ran at `step_limit=100`, uncapped `max_tokens=0`. In `v3.3.0`, container `git diff` extraction (`W561`), GPU fused top-64 sampling + `repetition_penalty=1.05`, and `Qwen3Coder` parser/template fixes lifted `qwen3-coder` from `7/30 (23.3%)` to **`12/30 (40.0%)`** (`30/30` submitted, `0` format errors, `0` step-limit hits, `PatchError` halved `10/30 → 5/30`; `13/30` excluding the known `psf__requests-1766` Docker harness flake).*

---

## What Can My GPU Run?

Find your card below for what fits, exact **VRAM used**, **Model RAM needed** *(with recommended total system RAM in italics)*, and approximate **short-prompt decode / long-context depth** across `smiddy` `v3.0.0–v3.1.2` (greedy `temp=0`, Q4 KV cache on Qwen/Gemma, auto `nvfp4`/`k8v4` KV on Glimmer, **100% NIAH PASS**). Qwen4 RAM shows `v3.1.0` `--ple-stream auto` SSD streaming vs full RAM mmap (throughput reflects warm-RAM mmap unless labeled `SSD`). For real coding-agent feel, see the `v2.0.1` shootout below (`8.62s` 6-turn replay, `247.9 ms` cached TTFT p50 on 5090; `52/60` SWE-bench Verified subset on 5080).

| GPU Setup | Model | Mode | VRAM Used | Model RAM *(Rec. System)* | Decode | Prefill |
|---|---|---|---|---|---|---|
| **1× RTX 3060 (12 GB)** | `qwen4` | Offload 32K | `11.4 GiB` | **`~18 GiB*`** *(Rec 32 GB (SSD) · 64 GB (mmap, ~38 GiB*))* | **`157 tok/s`** *(24K: 113)* | `2,162` |
|  | `gemma4` | Offload 32K | `11.5 GiB` | **`~25 GB*`** *(Rec 32 GB (~7 GB pinned + ~18 GB mmap))* | **`10–12 tok/s`** *(24K: 12)* | `340` |
|  | `qwen3` | Offload 32K | `11.4 GiB` | **`~31 GB*`** *(Rec 48–64 GB (~15 GB pinned + ~16 GB mmap))* | **`120–164 tok/s`** *(24K: 59)* | `1,248` |
|  | `glimmer15` | Offload 32K (`v3.1.1`) | `11.0 GiB` | **`20.5 GiB peak`** *(Rec 24–32 GB; shmem 4.7 GiB)* | **`8.6–11.2 tok/s`** *(24K: 23)* | `499` |
| **1× RTX 3070 (8 GB)** | `qwen4` | Offload 32K | `7.4 GiB` | **`~18 GiB*`** *(Rec 32 GB (SSD) · 64 GB (mmap, ~38 GiB*))* | **`92–93 tok/s`** *(24K: 53)* | `845` |
|  | `gemma4` | Offload 32K | `7.4 GiB` | **`28.6 GiB`** *(Rec 32–48 GB (10.9 pinned + 17.9 mmap))* | **`2.8–3.4 tok/s`** *(24K: 4.5)* | `183` |
|  | `qwen3` | Offload 32K | `7.4 GiB` | **`31.3 GiB`** *(Rec 48–64 GB (14.9 pinned + 16.4 mmap))* | **`38–41 tok/s`** *(24K: 24)* | `1,031` |
|  | `glimmer15` | Offload 32K (`v3.1.2`) | `5.0 GiB` | **`12.0 GiB peak`** *(Rec 16 GB; shmem 10.6 GiB, file 245 MiB)* | **`4.1–5.4 tok/s`** *(24K: 4.6)* | `241` |
| **1× RTX 3080 Ti (12 GB)** | `qwen4` | Offload 32K | `11.4 GiB` | **`~18 GiB*`** *(Rec 32 GB (SSD) · 64 GB (mmap, ~38 GiB*))* | **`167–194 tok/s`** *(24K: 110)* | `1,564` |
|  | `gemma4` | Offload 32K | `11.5 GiB` | **`24.7 GiB`** *(Rec 32 GB (~6.8 pinned + 17.9 mmap))* | **`5.7–6.4 tok/s`** *(24K: 7.8)* | `369` |
|  | `qwen3` | Offload 32K | `11.4 GiB` | **`31.4 GiB`** *(Rec 48–64 GB (~15.0 pinned + 16.4 mmap))* | **`162–169 tok/s`** *(24K: 96)* | `1,727` |
|  | `glimmer15` | Offload 32K (`v3.1.1`) | `11.1 GiB` | **`20.4 GiB peak`** *(Rec 24–32 GB; shmem 4.6 GiB)* | **`9.4–12.3 tok/s`** *(24K: 25)* | `549` |
| **1× RTX 3090 (24 GB)** | `qwen4` | Resident 128K | `20.1 GiB` | **`~3–4 / 24 GB*`** *(Rec 16 GB (SSD) · 32–64 GB (mmap))* | **`392–468 tok/s`** *(96K: 277)* | `5,192` |
|  | `gemma4` | Resident 128K | `22.6 GiB` | **`~2–3 GB*`** *(Rec 16 GB (fully in VRAM; 20.4 @ 32K))* | **`58–68 tok/s`** *(24K: 54 · 96K: 23)* | `1,046` |
|  | `qwen3` | Resident 32K | `17.8 GiB` | **`~2–3 GB*`** *(Rec 16 GB (fully in VRAM))* | **`238–305 tok/s`** *(24K: 148)* | `2,708` |
|  | `glimmer15` | Resident 32K (`v3.1.1`) | `15.9 GiB` | **`15.9 GiB peak`** *(Rec 16 GB; 128K: 16.3 GiB, 96K: 151)* | **`113–149 tok/s`** *(24K: 157)* | `1,846` |
| **1× RTX 4060 Ti (16 GB)** | `qwen4` | Offload 32K | `15.5 GiB` | **`~18 GiB*`** *(Rec 32 GB (SSD) · 64 GB (mmap, ~38 GiB*))* | **`197–207 tok/s`** *(24K: 125)* | `4,031` |
|  | `gemma4` | Offload 32K | `15.5 GiB` | **`21.3 GiB`** *(Rec 32 GB (3.4 pinned + 18.0 mmap))* | **`11.7–14 tok/s`** *(24K: 14)* | `596` |
|  | `qwen3` | Offload 32K | `15.4 GiB` | **`31.4 GiB`** *(Rec 48–64 GB (15.0 pinned + 16.4 mmap))* | **`134–167 tok/s`** *(24K: 88)* | `2,300` |
|  | `glimmer15` | Offload 32K (`v3.1.1`) | `15.1 GiB` | **`16.2 GiB peak`** *(Rec 16 GB; shmem 0.4 GiB)* | **`69–92 tok/s`** *(24K: 183)* | `1,475` |
| **1× RTX 4080 (16 GB)** | `qwen4` | Offload 32K | `~15.5 GiB*` | **`~18 GiB*`** *(Rec 32 GB (SSD) · 64 GB (mmap, ~38 GiB*))* | **`~250–320*`** *(est. between 4060Ti & 5080)* | — |
|  | `gemma4` | Offload 32K | `15.5 GiB` | **`21.3 GiB`** *(Rec 32 GB (3.6 pinned + 17.9 mmap))* | **`13–15.5 tok/s`** *(24K: 17)* | `1,229` |
|  | `qwen3` | Offload 32K | `15.4 GiB` | **`26.7 GiB`** *(Rec 32–48 GB (15.0 pinned + 13.7 mmap))* | **`212–323 tok/s`** *(24K: 176)* | `5,248` |
|  | `glimmer15` | Offload 32K (`v3.1.1`) | `15.2 GiB` | **`16.2 GiB peak`** *(Rec 16 GB; shmem 0.4 GiB)* | **`77–123 tok/s`** *(24K: 336)* | `3,055` |
| **1× RTX 4090 (24 GB)** | `qwen4` | Resident 128K | `20.0 GiB` | **`4.4 GiB (SSD) / ~24 GB* (mmap)`** *(Rec 16 GB (SSD) · 32–64 GB (mmap))* | **`569–627 tok/s`** *(96K: 444 · SSD 32K: 320–391)* | `8,696` |
|  | `gemma4` | Resident 32K (`v3.3.0`) | `18.5 GiB` | **`~2–3 GB*`** *(Rec 16 GB; 128K v3.0: 22.5 GiB)* | **`195–243 tok/s`** *(24K: 125 · 128K 96K: 45)* | `2,232` |
|  | `qwen3-coder` | Resident 32K (`v3.3.0`) | `18.4 GiB` | **`3.1 GiB peak`** *(Rec 16 GB (fully in VRAM))* | **`265–565 tok/s`** *(24K: 207)* | `6,139` |
|  | `glimmer15` | Resident 32K (`v3.1.1`) | `16.1 GiB` | **`15.9 GiB*`** *(Rec 16 GB; shmem 0.1 GiB)* | **`252–298 tok/s`** *(24K: 565)* | `5,398` |
| **1× RTX 5060 Ti (16 GB)** | `qwen4` | Offload 32K | `15.2 GiB` | **`~18 GiB*`** *(Rec 32 GB (SSD) · 64 GB (mmap, ~38 GiB*))* | **`267–314 tok/s`** *(24K: 235)* | `8,516` |
|  | `gemma4` | Offload 32K | `15.3 GiB` | **`21.5 GiB`** *(Rec 32 GB (3.6 pinned + 18.0 mmap))* | **`18–22 tok/s`** *(24K: 24)* | `717` |
|  | `qwen3` | Offload 32K | `15.2 GiB` | **`31.3 GiB`** *(Rec 48–64 GB (15.0 pinned + 16.4 mmap))* | **`206–244 tok/s`** *(24K: 114)* | `3,644` |
|  | `glimmer15` | Offload 32K (`v3.1.1`) | `15.1 GiB` | **`16.1 GiB peak`** *(Rec 16 GB; shmem 0.3 GiB)* | **`90–135 tok/s`** *(24K: 233)* | `2,800` |
| **1× RTX 5070 (12 GB)** | `qwen4` | Offload 32K | `11.3 GiB` | **`~18 GiB*`** *(Rec 32 GB (SSD) · 64 GB (mmap, ~38 GiB*))* | **`229–240 tok/s`** *(24K: 178)* | `1,738` |
|  | `gemma4` | Offload 32K | `11.4 GiB` | **`25.1 GiB`** *(Rec 32 GB (7.2 pinned + 18.0 mmap))* | **`7.2–8.1 tok/s`** *(24K: 9.7)* | `414` |
|  | `qwen3` | Offload 32K | `11.3 GiB` | **`31.4 GiB`** *(Rec 48–64 GB (15.1 pinned + 16.4 mmap))* | **`219–225 tok/s`** *(24K: 111)* | `1,977` |
|  | `glimmer15` | Offload 32K (`v3.1.1`) | `11.0 GiB` | **`20.5 GiB peak`** *(Rec 24–32 GB; shmem 4.7 GiB)* | **`28–41 tok/s`** *(24K: 80)* | `1,432` |
| **1× RTX 5070 Ti (16 GB)** | `qwen4` | Offload 32K | `15.2 GiB` | **`17.6–20.8 GiB`** *(Rec 32 GB (SSD) · 64 GB (mmap))* | **`356–410 tok/s`** *(24K: 381 · SSD: 204–371)* | `13,124 (10.2K SSD)` |
|  | `gemma4` | Offload 32K | `15.3 GiB` | **`21.5 GiB`** *(Rec 32 GB (3.7 pinned + 18.0 mmap))* | **`18–24 tok/s`** *(24K: 7.4)* | `1,125` |
|  | `qwen3` | Offload 32K | `15.2 GiB` | **`31.4 GiB`** *(Rec 48–64 GB (15.1 pinned + 16.4 mmap))* | **`288–399 tok/s`** *(24K: 191)* | `6,336` |
|  | `glimmer15` | Offload 32K (`v3.1.1`) | `15.2 GiB` | **`16.1 GiB peak`** *(Rec 16 GB; shmem 0.3 GiB)* | **`211–319 tok/s`** *(24K: 500)* | `5,687` |
| **1× RTX 5080 (16 GB)** | `qwen4` | Offload 32K | `15.2 GiB` | **`18.1 GiB`** *(Rec 32 GB (SSD) · 64 GB (mmap, ~38 GiB))* | **`446–547 tok/s`** *(24K: 384 · SSD: 153–235)* | `16,891 (16.3K SSD)` |
|  | `gemma4` | Offload 32K | `15.3 GiB` | **`21.5 GiB`** *(Rec 32 GB (3.7 pinned + 18.0 mmap))* | **`20–26 tok/s`** *(24K: 31)* | `1,662` |
|  | `qwen3` | Offload 32K | `15.2 GiB` | **`31.3 GiB`** *(Rec 48–64 GB (15.0 pinned + 16.4 mmap))* | **`359–480 tok/s`** *(24K: 205)* | `7,950` |
|  | `glimmer15` | Offload 32K (`v3.1.1`) | `15.2 GiB` | **`16.1 GiB peak`** *(v3.1.2 local: 2.7 GiB, 244 MiB file)* | **`231–308 tok/s`** *(24K: 541 · 52/60 SWE v2.0.1)* | `6,462` |
| **1× RTX 5090 (32 GB)** | `qwen4` | Resident 128K | `20.0 GiB` | **`~3–4 / 24 GB*`** *(Rec 16 GB (SSD) · 32–64 GB (mmap))* | **`688–860 tok/s`** *(96K: 600)* | `14,244` |
|  | `gemma4` | Resident 128K | `20.7 GiB` | **`~2–3 GB*`** *(Rec 16 GB (fully in VRAM; 18.6 @ 32K))* | **`175–220 tok/s`** *(24K: 168 · 96K: 57)* | `3,092` |
|  | `qwen3` | Resident 32K | `17.6 GiB` | **`~2–3 GB*`** *(Rec 16 GB (fully in VRAM))* | **`546–767 tok/s`** *(24K: 350)* | `9,621` |
|  | `glimmer15` | Resident 32K (`v3.1.1`) | `15.9 GiB` | **`15.9 GiB*`** *(Rec 16 GB; 480K v2.0.1: 18.2 GiB)* | **`337–619 tok/s`** *(24K: 890 · 480K v2.0.1: 271–369)* | `8,528` |
| **2× RTX 3060 (24 GB total)** | `qwen4` | PP res. 32K | `18.9 GiB (9.6+9.2)` | **`~3–4 / 24 GB*`** *(Rec 16 GB (SSD) · 32–64 GB (mmap))* | **`156–172 tok/s`** *(24K: 132)* | `1,666` |
|  | `gemma4` | PP res. 32K | `18.1 GiB (8.8+9.3)` | **`~2–3 GB*`** *(Rec 16 GB (fully in VRAM))* | **`26–43 tok/s`** *(24K: 22)* | `651` |
|  | `qwen3` | PP res. 32K | `17.1 GiB (8.7+8.4)` | **`~2–3 GB*`** *(Rec 16 GB (fully in VRAM))* | **`139–169 tok/s`** *(24K: 67)* | `1,161` |
|  | `glimmer15` | PP res. 32K (`v3.1.2`) | `16.3 GiB (8.6+7.8)` | **`2.3 GiB peak`** *(Rec 16 GB; end_file 313 MiB)* | **`52–61 tok/s`** *(24K: 69)* | `589` |
| **2× RTX 3090 (48 GB total)** | `qwen4` | TP=2 128K | `20.6 GiB (10.6+10.0)` | **`~3–4 / 24 GB*`** *(Rec 16 GB (SSD) · 32–64 GB (mmap))* | **`442–451 tok/s`** *(96K: 313 · PP: 373)* | `4,295` |
|  | `gemma4` | TP=2 128K | `21.6 GiB (11.5+10.1)` | **`~2–3 GB*`** *(Rec 16 GB (fully in VRAM))* | **`82–106 tok/s`** *(24K: 88 · 96K: 36)* | `1,044` |
|  | `qwen3` | TP=2 32K | `17.8 GiB (9.1+8.7)` | **`~2–3 GB*`** *(Rec 16 GB (fully in VRAM))* | **`301–380 tok/s`** *(24K: 201)* | `3,367` |
|  | `glimmer15` | PP res. 128K (`v3.1.2`) | `17.1 GiB (9.2+7.9)` | **`2.5 GiB peak`** *(Rec 16 GB; 32K: 16.7 GiB, 24K: 140)* | **`128–137 tok/s`** *(96K: 128)* | `1,649` |
| **2× RTX 4090 (48 GB total)** | `qwen4` | TP=2 128K | `20.9 GiB (10.7+10.2)` | **`~3–4 / 24 GB*`** *(Rec 16 GB (SSD) · 32–64 GB (mmap))* | **`606 tok/s`** *(24K: 499 · 96K: 445)* | `6,198 (PP: 8,081)` |
|  | `gemma4` | TP=2 128K | `21.9 GiB (11.6+10.3)` | **`~2–3 GB*`** *(Rec 16 GB (fully in VRAM))* | **`142–165 tok/s`** *(24K: 149 · 96K: 70)* | `1,759 (PP: 4,131)` |
|  | `qwen3` | TP=2 32K | `18.1 GiB (9.3+8.8)` | **`~2–3 GB*`** *(Rec 16 GB (fully in VRAM))* | **`402–558 tok/s`** *(24K: 316)* | `5,020 (PP: 6,113)` |
|  | `glimmer15` | PP res. 128K (`v3.1.2`) | `17.4 GiB (9.4+8.0)` | **`2.3 GiB peak`** *(Rec 16 GB; 32K: 16.9 GiB, 24K: 248)* | **`212–297 tok/s`** *(96K: 253)* | `4,252` |
| **2× RTX 5090 (64 GB total)** | `qwen4` | PP def. 128K | `20.7 GiB (10.1+10.6)` | **`~3–4 / 24 GB*`** *(Rec 16 GB (SSD) · 32–64 GB (mmap))* | **`649–819 tok/s`** *(96K: 558)* | `12,493` |
|  | `gemma4` | PP def. 128K | `21.3 GiB (10.2+11.2)` | **`~2–3 GB*`** *(Rec 16 GB (fully in VRAM))* | **`174–218 tok/s`** *(24K: 169 · TP=2 96K: 78)* | `5,375` |
|  | `qwen3` | PP def. 32K | `18.2 GiB (8.9+9.3)` | **`~2–3 GB*`** *(Rec 16 GB (fully in VRAM))* | **`540–737 tok/s`** *(24K: 333)* | `8,442` |
|  | `glimmer15` | PP res. 128K (`v3.3.0`) | `17.2 GiB (9.2+7.9)` | **`2.4 GiB peak`** *(Rec 16 GB; 32K: 16.7 GiB, 24K: 937)* | **`429–475 tok/s`** *(96K: 607)* | `11,357 (32K: 11,426)` |

*\*`v3.1.1` restored embedded DFlash-2 on Glimmer 1.5 (`draft.fc.parametrizations.weight.original0`), `v3.1.2` added `MADV_DONTNEED` eviction of source mmap page cache (RTX 5080 peak RSS `16.5 → 2.7 GiB`, steady `RssFile` `244 MiB`, `0.0 MiB` VRAM Δ) plus `nvfp4` auto KV default on `sm_86`, and `v3.3.0` migrated Glimmer 1.5 onto pure `.safetensors` (`rjevans/Muse-Glimmer-1.5-30B-NVFP4`) and completed the `2×5090` PP sweep. Glimmer 1.5 rows above show exact `v3.1.1`, `v3.1.2`, or `v3.3.0` runs (`v3.1.1` peak RSS retains ~15.6 GiB evictable mmap `RssFile`). RAM values marked `*` are estimates. `RTX 3080 (10 GB)` and `RTX 4070 Super (12 GB)` fall between adjacent tested cards. On dual GPUs, **PP** (`--gpu-split all`) is default and **TP=2** (`SMIDDY_TP=1`) is opt-in (wins on `2×3090`/`2×4090`, default PP wins on `2×5090`).*

**System requirements:** NVIDIA RTX 30/40/50 (`sm_86+`; A6000/L40S covered), **driver `>= 580`** (`595+` rec.), AVX2 CPU, Linux `glibc >= 2.35` or Windows x64 (VC++ Redist 2015–2022). PCIe lanes matter on 8–16 GB offload cards and `SMIDDY_TP=1` (mapped pinned host bounce); no impact on 24–32 GB resident single-card or PP.

---

## Quickstart

```bash
./smiddy models                                  # list presets & hardware requirements
./smiddy run glimmer15                           # flagship · model id: glimmer_1_5 (--vision, --sam-repo)
./smiddy run qwen4                               # auto PLE streaming (SSD on 32 GB, mmap on 64 GB+)
./smiddy run qwen4 --ple-stream on               # force Direct-SSD PLE streaming (512 MB hot cache)
./smiddy run qwen4 --ple-stream off              # force full host RAM mmap
./smiddy run gemma4                              # model id: gemma-4-31b-it
./smiddy run qwen3-coder                         # model id: qwen3-coder-30b-a3b (replaces qwen3)

./smiddy run glimmer15 --gpu-split all           # dual-GPU PP (default, best on 2×5090)
SMIDDY_TP=1 ./smiddy run qwen4 --gpu-split all   # opt-in dual-GPU TP=2 (best on 2×3090 & 2×4090)
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"glimmer_1_5","max_tokens":4096,"messages":[{"role":"user","content":"Write a Rust LRU cache."}]}'
```

**Useful knobs:** `--context <N>` · `--kv-cache-ram-mb <N>` (`SMIDDY_KV_RAM_MB`, default `4096`) · `--ple-stream auto|on|off` (Qwen4 SSD PLE streaming, default `auto`) · `--ple-cache-mb <N>` (default `512`) · `--no-assistant` · `--home <DIR>` / `SMIDDY_HOME` · `HF_TOKEN` · `SMIDDY_TP=1` (`SMIDDY_TP_AR_CTAS=16`) · `SMIDDY_KV_Q4=0` (INT8 KV) · `SMIDDY_CALIBRATE_KV_MU=<path>` / `SMIDDY_KV_KEY_MEAN=<path|auto>` · `SMIDDY_DFLASH_MMA=0` · `SMIDDY_W4A4=0|1` (auto-off on Gemma-4 `sm_120a`).

### Low-RAM Qwen4 (`--ple-stream`, `v3.1.0`)

Verified on real `16 GB` GPUs over HTTP (`O_DIRECT` 16-thread `pread` + `512 MB` hot n-gram cache + per-layer interior `MADV_DONTNEED` during load):

| Host & Mode | Peak `VmRSS` | Steady `VmRSS` (`RssFile`) | Short Decode | Long Prefill / Decode | Parity / NIAH |
|---|---:|---:|---:|---:|---|
| **RTX 5080 / 30 GB RAM** `--ple-stream auto` | **`18.1 GiB`** *(was `54.7`)* | **`17.4 GiB`** (`89 MiB`) | `153–235 tok/s` | `16,342` / `171 tok/s` (`10.5K`) | **PASS** |
| **RTX 5070 Ti / 63 GB RAM** `--ple-stream off` | `20.8 GiB` *(was `54.8`)* | `18.7 GiB` (`2.0 GiB`) | `149–266 tok/s` | `9,289` / `186 tok/s` (`24K`) | **PASS** |
| **RTX 5070 Ti / 63 GB RAM** `--ple-stream on` | `20.8 GiB` | **`17.6 GiB`** (`342 MiB`) | **`204–371 tok/s`** | **`10,150`** / **`210 tok/s`** (`24K`) | **775/775 exact** · PASS |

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
| **2×5090** Glimmer 1.5 32K/128K | **smiddy PP** (`v3.3.0`) | **`429.4 / 475.5`** | **`11,426`** | **`937.1 PASS`** | **`607.3 PASS`** | **`17.2 GiB`** (`9.2+7.9`) |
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
| **2×4090** Glimmer 1.5 32K | **smiddy PP (`v3.1.2`)** | **`242.8 / 298.0`** | `4,291` | **`248.2 PASS`** | — | `16.9 GiB` (`9.1+7.8`) |
| **2×4090** Glimmer 1.5 128K | **smiddy PP (`v3.1.2`)** | **`260.0 / 297.3`** | `4,252` | — | **`253.2 PASS`** | `17.4 GiB` (`9.4+8.0`) |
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
| **2×3090** Glimmer 1.5 32K | **smiddy PP (`v3.1.2`)** | **`135.6 / 139.1`** | `1,695` | **`139.6 PASS`** | — | `16.7 GiB` (`9.0+7.7`) |
| **2×3090** Glimmer 1.5 128K | **smiddy PP (`v3.1.2`)** | **`134.0 / 136.6`** | `1,649` | — | **`128.3 PASS`** | `17.1 GiB` (`9.2+7.9`) |
| **2×3060** Glimmer 1.5 32K | **smiddy PP (`v3.1.2`)** | **`51.8 / 60.8`** | `589` | **`69.1 PASS`** | — | `16.3 GiB` (`8.6+7.8`) |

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
