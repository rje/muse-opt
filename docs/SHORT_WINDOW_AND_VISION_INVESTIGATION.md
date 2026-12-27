# Short-Window Kernel Levers, Vision Readiness & Native Serving (`glimmer-serve`)

**Date:** 2026-12-26  
**Scope:** Parallel investigation following the `v1.3-frontier` 14-GPU hardware sweep:
1. **Track B1 (`exp-5090-short-levers`):** Live RTX 5090 (`sm_120`) microbenchmark testing Blackwell `torch._scaled_mm` (`cuBLASLt`) NVFP4/FP8 vs our tuned `v1.3` Triton kernels, plus fused `RMSNorm+NVFP4 quant` and `lm_head+argmax`.
2. **Track B2 (Vision & `.ptn` audit):** Read-only audit of upstream ExecuTorch `--mmproj` vision export and Meta's `native-int4` (`.ptn`) backend.
3. **Track A (`native/glimmer-serve/`):** Zero-Python, zero-CUDA-toolkit native Rust OpenAI-compatible serving binary (`14 MB` executable, **`16 MB` total bundle** with `workers/c20` + `libcudart.so.13`).

---

## 1. Track B1 — RTX 5090 (`sm_120`) Short-Window Kernel Levers (`$0.09`, 2m45s)

Raw artifact: `/mnt/data/muse-opt/runs/exp-5090-short-levers/short_levers_sm120.json`  
Environment: `torch 2.10.0+cu130`, `CUDA 13.0`, RTX 5090 (`32,607 MiB`, `1,792 GB/s` HBM3p), 128 MiB L2 flush between every iteration.

### Exact Shape Comparison (`M=16` & `M=32`, Cold-L2)

| Op (`K × N`) | `M` | Layers | BF16 cuBLAS | FP8 `_scaled_mm` | **`NVFP4` `_scaled_mm` (`cuBLASLt`)** | Effective BW (`cuBLASLt`) | HBM Floor (`1,792 GB/s`) | `v1.3` Triton (`nsys`) | `sim_w4a4_cos` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gate_up`** (`6656 × 39936`) | 16 | 52 | `346.1 µs` | `186.4 µs` | `122.9 µs` | `1,217 GB/s` | **`83.4 µs`** | — | `0.99096` |
| **`gate_up`** (`6656 × 39936`) | 32 | 52 | `350.2 µs` | `188.4 µs` | `116.7 µs` | `1,281 GB/s` | **`83.4 µs`** | **`107.0 µs`** *(Triton wins!)* | `0.99096` |
| **`down_proj`** (`19968 × 6656`) | 16 | 52 | `215.0 µs` | `94.2 µs` | `84.0 µs` | `890 GB/s` | **`41.7 µs`** | — | `0.99098` |
| **`down_proj`** (`19968 × 6656`) | 32 | 52 | `180.2 µs` | `147.5 µs` | `84.0 µs` | `890 GB/s` | **`41.7 µs`** | **`54.9 med / 71.2 avg µs`** *(Triton wins!)* | `0.99098` |
| **`qkv`** (`6656 × 5120`) | 16 | 52 | `71.7 µs` | `47.1 µs` | `34.8 µs` | `551 GB/s` | **`10.7 µs`** | — | `0.99102` |
| **`qkv`** (`6656 × 5120`) | 32 | 52 | `51.2 µs` | `49.2 µs` | `34.8 µs` | `551 GB/s` | **`10.7 µs`** | `23.1 med / 35.5 avg µs` (`w4a16`) | `0.99093` |
| **`o_proj`** (`4096 × 6656`) | 16 | 52 | `47.1 µs` | `32.8 µs` | `24.6 µs` | `624 GB/s` | **`8.6 µs`** | — | `0.99100` |
| **`o_proj`** (`4096 × 6656`) | 32 | 52 | `43.0 µs` | `34.8 µs` | `24.6 µs` | `624 GB/s` | **`8.6 µs`** | `23.1 med / 35.5 avg µs` (`w4a16`) | `0.99097` |
| **`lm_head`** (`6656 × 201088`) | 16 | 1 | `1,640.5 µs` | `989.2 µs` | `645.1 µs` | `1,167 GB/s` | **`420.1 µs`** | **`528.4 µs`** (`mxfp8`) | `0.99095` |
| **`lm_head`** (`6656 × 201088`) | 32 | 1 | `1,749.0 µs` | `888.8 µs` | **`618.5 µs`** | `1,217 GB/s` | **`420.1 µs`** | `819.8 µs` (`mxfp8`) | `0.99096` |
| **`draft_gate_up`** (`6656 × 39936`) | 16 | 5 | `352.3 µs` | `186.4 µs` | `122.9 µs` | `1,217 GB/s` | **`83.4 µs`** | — | `0.99099` |
| **`draft_qkv`** (`6656 × 5120`) | 16 | 5 | `71.7 µs` | `45.1 µs` | `34.8 µs` | `551 GB/s` | **`10.7 µs`** | — | `0.99101` |

*(Accuracy note: `cos_vs_deq = 0.999993–0.999996` confirms the cuBLASLt NVFP4 numerics match the reference quantized math identically; `max_abs_vs_bf16` in the raw JSON reflects unapplied scalar `ga * gb` global factor since PyTorch's `nvfp4_scale_ab` variant does not accept `scale_result`.)*

### Fused RMSNorm + NVFP4 Quant & `lm_head` Argmax

- **Fused `RMSNorm + NVFP4 quant` (`K=6656`, `M=16/32`):**
  - Unfused PyTorch RMSNorm: `24.6–25.6 µs`
  - Triton RMSNorm alone: **`6.14 µs`**
  - **Fused Triton `RMSNorm + NVFP4 quant`: `6.14 µs`** (**`0.00 µs` extra for NVFP4 quantization** — saves **`~0.32 ms/step`** across `104` calls/step with **zero quality loss**!)
- **`lm_head` `argmax` (`N=201,088`):** `12.3 µs` (`M=15/16`, `524 GB/s`), `20.5 µs` (`M=32`, `628 GB/s`) — small enough to fold into `lm_head` epilogue as a bonus (`~0.02 ms/step`), not a headline lever.

### Key Takeaway & `v1.4` Go/No-Go Roadmap

**Do NOT switch MLPs to PyTorch `torch._scaled_mm` NVFP4 (`cuBLASLt`)!** At `M=16/32`, generic `cuBLASLt` hits only `551–1,281 GB/s` (`30–70%` of HBM3p left unused) and would **regress** `gate_up` (`+0.51 ms/step`) and `down_proj` (`+0.66 ms/step`) vs our tuned Triton `f5` kernels!

| Candidate `v1.4` Lever | Decision | Expected Win / Step (RTX 5090) | Notes |
|---|---|---|---|
| **1. Generic `cuBLASLt` `torch._scaled_mm` NVFP4 swap** | **NO-GO** | `-1.17 ms` *(slower)* on MLPs | Slower than `f5` Triton at `M=16/32`; `qkv`/`o_proj` `cos=0.991 < 0.992` |
| **2. Fused `RMSNorm + NVFP4 quant` (Triton/CUDA)** | **GO (low risk)** | **`-0.32 ms/step`** | Zero extra latency over RMSNorm alone (`6.14 µs`), lossless |
| **3. Custom Blackwell `tcgen05` persistent TMA NVFP4 GEMM (CUTLASS 3.x / PTX)** | **GO (headline lever)** | **`-2.0 to -2.5 ms/step`** | Target `≥1,600 GB/s` (vs `890–1,281` `cuBLASLt` / `1,400` Triton): `gate_up 107→93 µs`, `down 71→47 µs`, `lm_head 820→470 µs` |
| **4. Fused `W4A16` persistent `qkv`/`o_proj` (eliminate `_reduce_partials`)** | **GO** | **`-0.8 to -1.2 ms/step`** | Keeps BF16 activations (`cos >= 0.999`), removes 6,472 split-K epilogue launches |
| **5. Blind W4A4 swap on `qkv`, `o_proj`, `lm_head`** | **NO-GO** *(without eval)* | — | `sim_w4a4_cos = 0.9909–0.9910 < 0.992` threshold |

**Total realistic `v1.4` short-window gain:** **`-3.1 to -4.0 ms/step`**, moving RTX 5090 from `15.0–18.0 ms` → **`~11.0–14.2 ms/step` (`~480–560 tok/s`)** — closing nearly the entire short-window gap vs Basalt `v0.11.0` while preserving our **`2.4–6.4×` `480K` lead** and **12–16 GB support**.

---

## 2. Track B2 — Vision Export Audit & `.ptn` Backend Finding

### Vision (`--mmproj`) Compatibility
- **Upstream artifact exists:** `meta-models/Muse-Glimmer-1.5-30B-GGUF` ships `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`.
- **Clean export path:** `examples/models/muse-glimmer/export/export_dflash.py` accepts `--mmproj <gguf> --vision-pos-emb-ij` directly and passes `vision_model` + `pos_embed_table` into `export_cuda_batching`, emitting `vision_encoder`, `embed_text`, and `pos_embed.bin` alongside all existing text + DFlash methods.
- **Zero conflict with `f5` patchers:** Neither `patch_executorch_export_f5_frontier_sm120.py` nor `patch_executorch_export_f5_frontier_sm89.py` modifies `vision_encoder`, `embed_text`, or `mmproj` paths.
- **VRAM impact:** Adds `~0.6–1.0 GB` for the vision encoder (negligible on 24–32 GB GPUs; zero impact on text-only decode speed). On 12–16 GB cards, vision weights can be host-mapped/DMA-streamed since the vision encoder executes only once per image during prefill.
- **Draft job ready (not launched):** [cloud/jobs/export-sm120-f5-vision-v1.toml](../cloud/jobs/export-sm120-f5-vision-v1.toml).

### Meta's `.ptn` ("Native") Backend
- Inspected `examples/models/muse-glimmer/runtime/runners/batching_bootstrap.cpp`: the `.ptn` backend is **`ggml`** (`dflash_n_draft=7`, `q4_1` KV, ROCm/CPU portable format), **not** Blackwell NVFP4. It is useful for CPU/ROCm portability, not for closing the RTX 5090 short-window gap against Basalt.

---

## 3. Track A — Native Zero-Python Serving Binary (`glimmer-serve`)

Built under [native/glimmer-serve/](../native/glimmer-serve/) (`cargo 1.99.0`):
- **Single `14 MB` Rust executable** linking only `libc.so.6`, `libm.so.6`, `libgcc_s.so.1` (**zero Python, zero OpenSSL**; current host build uses `GLIBC_2.39` / Ubuntu 24.04+, can be built in Ubuntu 22.04 Docker if `GLIBC_2.34` is needed).
- **Packaged with `workers/c20` + `libcudart.so.13` (`2.1 MB`)** via [scripts/package_native_release.sh](../scripts/package_native_release.sh) → **`16 MB` total tarball (`glimmer-serve-c20-linux-x86_64-glibc234.tar.gz`)**, requiring **no Python venv and no CUDA toolkit install**.
- **Modules:**
  - `src/hw.rs` — `nvidia-smi` detection, exact `v1.3-frontier` profiles for all 3 arches (`sm120`, `sm89`, `sm86`) and 3 VRAM tiers (`24gb`, `16gb`, `12gb`), `LD_PRELOAD=libmuse_dma_stage.so`, `tree=32, gate=65536`, `SAM-in-Tree`, `MUSE_OPT_COALESCE_TEXT=1`, `--tiered-256k`.
  - `src/pull.rs` — Native HTTPS (`rustls`) downloader & SHA-256 verifier for HuggingFace model weights (`SHA256SUMS`), `tokenizer.json`, optional `pos_embed.bin`, and worker tarball.
  - `src/worker.rs` — Async multiplexed JSONL stdio client (`ready`, `generate`, `cancel`, `open`/`close`/`reset`).
  - `src/template.rs` — Official embedded `chat_template.jinja` rendered via `minijinja` (with Python-compatible `.get()`/`.items()`/`.keys()`/`.values()`/`.append()` and `raise_exception`), historical tool call JSON parsing, and multimodal `image_url` data URI splitting into exact `prompt_segments`.
  - `src/parser.rs` — Streaming `to=self` / `to=user` / Markdown code-fence / ATEM `<atem:function_calls>` parser with JSON schema type coercion, safe across 1-char chunk boundaries.
  - `src/server.rs` — Axum HTTP server: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (SSE + non-streaming, `stream_options.include_usage`, `session_id` / `X-ExecuTorch-Session-ID`, `Semaphore` queueing, synchronous `try_lock` LRU idle-session eviction, cancel-on-drop), `DELETE /v1/sessions/:id`.
- **CLI:**
  ```bash
  ./glimmer-serve info
  ./glimmer-serve pull
  ./glimmer-serve serve --port 8000 --concurrency 1
  ```
- **Tests:** `cargo test` **`11/11` passing** (`10` unit tests + `1` full `e2e_mock_worker` Axum SSE/non-stream/session-reuse/LRU-eviction/tool-call test).
- **Live Vast.ai zero-Python OOB test (`test-native-serve-oob`, RTX 4060 Ti 16 GB, `$0.17`):**
  - `glimmer-serve pull` downloaded and SHA-256 verified the full `16.1 GB` `sm89/` model + `tokenizer.json` with **zero Python** (`b41fb97253c1` / `3ed47328d375`).
  - `glimmer-serve serve` booted in **9s** with **zero Python and zero CUDA toolkit** (bundled `libcudart.so.13`), auto-selected `sm89 / 16gb / 14mlp / 134,134 MiB DMA / tree=32 / SAM-in-Tree`, passed `/health`, `/v1/models`, `nonstream_t1` (`"391"` for `17 * 23`), and `nonstream_t2` (**`cached_tokens=60`**, `inplace_rewind hit #1`).
  - Caught one real bug: anonymous requests (`session_id=None`) following a named session at `max_sessions=1` didn't trigger LRU idle-session eviction, causing `session_capacity_exhausted` on `stream.sse` and `tool_call`. Fixed in `src/server.rs` (`evict_idle_for_anonymous`) and covered by `e2e_mock_worker.rs`.


## 4. Follow-Up Verification: Zero-Python OOB, SLSA-Attested Builds & `f6` RTX 5090 Loop

### A. Live Zero-Python `glimmer-serve` OOB Verification (`test-native-serve-oob`, `$0.07`, RTX 4060 Ti)
After fixing `evict_idle_for_anonymous` (`a6deae4`), `test-native-serve-oob` passed **100%** on a clean Vast.ai RTX 4060 Ti (`3m54s`, `exit 0`, zero Python and zero CUDA toolkit installed):
- `/health`: `{"arch":"sm89","context":262144,"max_sessions":1,"model":"glimmer_1_5","sessions":0,"status":"ok","supports_image":false,"tier":"16gb"}`
- `/v1/models`: `glimmer_1_5` (`owned_by: glimmer-serve`, `context_length: 262144`)
- `nonstream_t1`: exact answer `" 391"` (`finish_reason: stop`)
- `nonstream_t2`: `cached_tokens: 60 / 76` (multi-turn session prefix reuse)
- `stream.sse`: valid SSE chunks + `usage` + `data: [DONE]`
- `tool_call.json`: `finish_reason: tool_calls`, ATEM `get_weather({"city":"Seattle"})` parsed into OpenAI `tool_calls`

### B. GitHub Actions CI & SLSA-Attested Release Builds
Added `.github/workflows/ci.yml` and `.github/workflows/release-attested.yml` (commits `b1e7584`, `64632a4`, `887366f`):
- **CI run `52026824069`**: `python-tests` and `rust-tests` (`cargo clippy -- -D warnings`, `cargo test`, `cargo build --release`) both **passed**.
- **Attested Release Build run `52027435374`**: built `glimmer-serve` and `workers/c20` + `libcudart.so.13` cleanly on `ubuntu-22.04` (CUDA 13.2 CPU-only toolchain + CPU PyTorch headers), verified:
  - `glimmer-serve-c20-linux-x86_64-glibc234.tar.gz` (`16 MB`, `sha256: 3861b2b7358600541518ad839fb6d1df5be0005858e40e7e03e2b96c63311718`)
  - `glimmer-opt-worker-c20-linux-x86_64-glibc234.tar.gz` (`11 MB`, `sha256: b1ed7087fb4eceabe4ea90e68a20b1f690074624b94eac4e0d86bfc1f262d8bd`)
  - Max `GLIBC` version via `readelf -V`: **`GLIBC_2.34`** on both `glimmer-serve` and `muse_glimmer_batching_worker`
  - `sha256sum -c SHA256SUMS`: **OK**
  - GitHub Attestations API returned valid Sigstore bundle (`application/vnd.dev.sigstore.bundle.v0.3+json`) covering both tarballs and `SHA256SUMS`.

### C. RTX 5090 `f6` Short-Window Profiling & Optimization Loop
1. **Cold-L2 Kernel Lab (`exp-5090-f6-kernel-lab`, `$0.03`, Triton `3.6.0`, `500 MB` L2 flush):**
   - `qkv` `_w4a16_permute` (`8704×6656`, `M=32`): `63.49 → 45.06 µs` (`BM32_BN64_BK128_w4_s3_sk2`, `cos=1.0`, `-0.958 ms/step`)
   - `sdpa_varlen_tree` `W=2048` BF16 (`36` layers, `M=32`): `28.67 → 16.38 µs` (`BM32_BN64_sp4_w4_s3`, `1.75x`, `-0.442 ms/step`); `M=16`: `28.67 → 14.34 µs` (`2.00x`)
   - `down_proj` `_w4a4` (`6656×19968`, `M=32`): `67.58 → 59.39 µs` (`BM32_BN64_BK512_w4_s2_sk2`, `cos=1.0`, `-0.426 ms/step`)
   - `lm_head` `_mxfp8_gemm` (`201088×6656`, `M=32`): `819.0 → 526.34 µs` (`BM32_BN64_BK256_w4_s3_sk1`, `1.56x`, `-0.293 ms/step`)
   - `_gate_up_to_nvfp4` (`39936×6656`, `M=32`): `106.5 → 102.4 µs` (`BM32_BN128_BK512_w4_s2`, `exact_eq=1.0`, `-0.213 ms/step`)
   - `o_proj` `_w4a16_permute` (`6656×4096`, `M=32`): `32.77 → 30.72 µs` (`BM32_BN64_BK256_w8_s3_sk1`, `cos=1.0`, `-0.107 ms/step`)
   - Note: `MXFP8` on `qkv`/`o_proj` did **not** beat lossless `w4a16` `BM32` (`49.15` vs `45.06 µs`).

2. **Full `f6` Export & Validation (`export-sm120-f6-frontier-v1`, `$0.90`, Triton `3.9` AOTI; `exp-5090-f6-val`, `$0.41`):**
   - Quality gates passed: **`18/18` needles (`128K/240K/480K`)**, **`GSM8K n=50 = 100.0% (50/50)`** vs `f5`'s `98.0%`, `5/5` `lin16` & `4/5` `tree32` parity.
   - `nsys` `mid80` confirmed sliding-window `W=2048` (`BM=32/16, sp=4`) won sharply even on a throttled host (`68233578`, driver `615.71.09`, `1.17–1.38x` slower on untouched kernels): `_sdpa_varlen_tree_split_kernel` `55.05 ms (37.3 µs med) → 35.35 ms (23.8 µs med)` (`-19.70 ms`, `1.57x`), `_sdpa_varlen_tree_merge_kernel` `10.28 → 9.78 ms` (`-0.50 ms`).

3. **Same-Host Locked-Clock A/B (`exp-5090-f5-vs-f6-ab`, `$0.07`, `400W / ~2515 MHz / 13801 MHz`, PCIe `5.0 x16`):**

   | Mode | Case | `f5` `vstep_ms` | `f6` `vstep_ms` | Delta | `f5` `tok/s` | `f6` `tok/s` |
   |---|---|---:|---:|---:|---:|---:|
   | `tree32` | `short_cold` | `18.25 ms` | **`17.81 ms`** | **`-0.44 ms` (`-2.4%`)** | `303.2` | **`373.1`** |
   | `tree32` | `reasoning_cold` | `18.31 ms` | **`17.94 ms`** | **`-0.37 ms` (`-2.0%`)** | `376.1` | `374.9` |
   | `tree32` | `med_code` | `19.23 ms` | **`18.68 ms`** | **`-0.55 ms` (`-2.9%`)** | `255.5` | **`264.0`** |
   | `lin16` | `short_cold` | **`15.28 ms`** | `15.81 ms` | `+0.53 ms` (`+3.5%`) | **`305.5`** | `280.3` |
   | `lin16` | `reasoning_cold` | **`15.31 ms`** | `15.88 ms` | `+0.57 ms` (`+3.7%`) | **`391.6`** | `317.5` |

4. **Decision:**
   - Reverted the Triton 3.6 GEMM tile overrides (`M=16` pins caused the `+0.55 ms` `lin16` regression under Triton 3.9) and kept **only** the verified sliding-window `W=2048` (`BM=32/16, sp=4`) win in [patch_executorch_export_f6_frontier_sm120.py](file:///home/rje/src/python/muse-opt/scripts/patch_executorch_export_f6_frontier_sm120.py) for the next major release (`v1.4` / custom CUTLASS `tcgen05` + Vision `--mmproj`).
   - Kept `v1.3-frontier` (`f5`) live on HuggingFace; pure Triton tile-pinning has hit diminishing returns (~`-0.5 ms/step`) on RTX 5090.


## 5. Attested `v1.3-frontier` Release, Live Vision Support & `sm_120a` CUDA/CUTLASS Lab

### A. Official SLSA-Attested Release `v1.3-frontier`
- Published at `https://github.com/rje/muse-opt/releases/tag/v1.3-frontier` (GitHub Actions run `52045069349`, all 3 jobs passed on `ubuntu-22.04`, `GLIBC_2.34` max):
  - `glimmer-serve-c20-linux-x86_64-glibc234.tar.gz` (`16.07 MB`, `sha256:17a5e52df43b3d0facfe0cab21807a2cec11a53a8f9068bbd910dfad530e116f`) — **1 Sigstore SLSA v0.3 attestation**
  - `glimmer-opt-worker-c20-linux-x86_64-glibc234.tar.gz` (`11.49 MB`, `sha256:8e163a6f4420fc85e4dfc6a9141ca815fb79d8f2c86c67d70cad8e112cc375a1`) — **1 Sigstore SLSA v0.3 attestation**
  - Plus `.sha256` sidecars and `SHA256SUMS`.

### B. Blackwell Vision Export & Live Zero-Python `glimmer-serve` Multimodal Test
- **Export (`export-sm120-f5-vision-v1`, `$1.05`, `46m52s`):**
  - Built `muse-opt/artifacts/glimmer15-f6-vision-sm120-v1/` (`--mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --vision-pos-emb-ij --max-vision-patches 4096` on top of `patch_executorch_export_f6_frontier_sm120.py`):
    - `aoti_cuda_blob.ptd`: `19,085,125,504` bytes (`sha256: 64f4ed0f03be65db3e77931bc900f1e0addd2ec1e02d93df545d10dea459aede`)
    - `model.pte`: `107,917,416` bytes (`sha256: 53cf12cdb04c73e6b47cc668f794896b35dc1131b0cc4ee3826c1aa1d0f7a743`)
    - `pos_embed.bin`: `6,291,456` bytes (`sha256: 271ebba764adc9076a3ff1afcf04c8d53aecc38ee7484efaa3f13425f8a7f828`)
    - Total: **`17.9 GB`** (`+1.6 GB` vs text-only `f6`).
- **Live Smoke Test (`test-5090-vision-smoke`, `$0.04`, `3m53s`, RTX 5090):**
  - Pulled the **attested `v1.3-frontier` `glimmer-serve` release tarball** directly from GitHub Releases and ran with `--home /opt/glimmer-home --vision --no-auto-pull` (zero Python, zero CUDA toolkit).
  - `/health`: `supports_image: true`, `arch: "sm120"`, `tier: "24gb"`, `context: 262144`.
  - `solid_red` (`0.637s`): correctly identified *"Image is red. Solid red."*
  - `blue_white_cross` (`0.721s`): correctly identified *"blue background... white diagonal cross. It's like X shape. Background is blue (royal blue)."*
  - Text decode speed (**zero regression vs `f5`**):
    - `short_cold`: `vstep_ms = 17.94 ms`, `ttft_ms = 57.28 ms`, `312.4 tok/s`
    - `med_code`: `vstep_ms = 18.80 ms`, `ttft_ms = 261.01 ms`, `233.7 tok/s`
  - (Note: `max_tokens: 192` capped reasoning before final `content` emitted; normal higher token budgets or `reasoning_effort: low` emit the final answer directly.)

### C. Blackwell `sm_120a` Custom CUDA C++ & CUTLASS 4.x `Sm120` NVFP4 GEMM Lab
- **PTX verified:** `-gencode arch=compute_120a,code=sm_120a` compiled `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` cleanly with **`PARITY_ONES=128/128 sample=64.00,64.00,64.00,64.00`** (`0` spills, `80` registers).
- **Measured RTX 5090 Cold-L2 (`512 MB` flush) Comparison:**

  | Shape | Pure `uint4` HBM3p Ceiling | `f5` Triton (`nsys`) | % of Real Ceiling | CUTLASS `Sm120` `79a` | Naive `u4` `mma.sync` |
  |---|---:|---:|---:|---:|---:|
  | **`gate_up`** (`39936×6656`) | `88.06 µs` (`1,509 GB/s`) | **`107.0 µs`** | **`82.3%`** | `131.9 µs` (`M=32`) | `163.8 / 190.4 µs` |
  | **`down_proj`** (`6656×19968`) | `45.06 µs` (`1,475 GB/s`) | **`54.8 µs`** | **`82.2%`** | `64.1 / 64.8 µs` | `100.4 / 122.9 µs` |
  | **`lm_head`** (`201088×6656`) | **`415.74 µs` (`1,610 GB/s`)** | `819.0 µs` (`M=32`) | **`50.8%`** | **`627.2 µs` (`-192 µs`!)** | `729.1 / 802.8 µs` |
  | **`qkv`** (`8704×6656`) | `22.53 µs` (`1,286 GB/s`) | `35.5 µs` | `63.5%` | — | `47.1 / 61.4 µs` |
  | **`o_proj`** (`6656×4096`) | `12.29 µs` (`1,109 GB/s`) | `23.1 µs` | `53.2%` | — | `24.6 / 34.8 µs` |

- **Key Takeaway for `v1.4`:**
  - `f5` Triton is already at **`82%` of the real measured GDDR7 ceiling** on `gate_up` and `down_proj`.
  - The highest-leverage remaining short-window target is **`lm_head` (`50.8%` of ceiling — default CUTLASS `Sm120` `79a` already saves `-192 µs/call` over Triton)**, followed by **`qkv`/`o_proj` (`53–64%`)**. Wiring a `cp.async`/CUTLASS `Sm120` `lm_head` + attention-proj op into `libaoti_cuda_shims.so` is the clean path to the next meaningful short-window jump.


---

## 6. Follow-Up `sm_120a` `W4A16` / `W4A8` / CUTLASS `79a` Lab (`exp-5090-sm120-w4a16-lab` & `-v2`, `$0.20`)

Artifacts: `/mnt/data/muse-opt/runs/exp-5090-sm120-w4a16-lab/w4a16_w4a8_lab.json` and `/mnt/data/muse-opt/runs/exp-5090-sm120-w4a16-lab-v2/w4a16_w4a8_lab.json`  
Goal: Test whether hand-written `cp.async` `W4A16` / `W4A8` CUDA kernels or CUTLASS `79a` (`NVFP4 × NVFP4`) clear the Go/No-Go gate (**`>= +1.0 ms/step`** saved across `lm_head` + `qkv` + `o_proj` with **`cos >= 0.999`**).

### A. Activation Quantization Accuracy (vs FP32 Reference)

| Shape | `FP8` act `cos_sim` | `FP8` top-1 agree | `NVFP4` act `cos_sim` | `NVFP4` top-1 agree |
|---|---:|---:|---:|---:|
| **`lm_head_sample`** (`8192×6656`) | **`0.99965`** | **`96.9%`** | `0.99546` | `84.4%` |
| **`qkv`** (`8704×6656`) | **`0.99965`** | `90.6%` | `0.99544` | `90.6%` |
| **`o_proj`** (`6656×4096`) | **`0.99965`** | **`100.0%`** | `0.99541` | `84.4%` |

### B. Parity & Cold-L2 Speed Results (Healthy `500W` RTX 5090, `512 MB` L2 Flush)

- **Kernel parity:** `w4a16_mma` (`m16n8k16` BF16 Tensor Core): **`cos = 0.999999`, `top1 = 1.0`** · `w4a8_e4m3` (`m16n8k32` FP8 Tensor Core with exact per-16 `ue4m3` weight scales): **`cos = 0.999382`, `top1 = 1.0`**. (`w4a16_stream` and `w4a8_mxf8f6f4` failed parity due to nibble/scale layout mismatch and were dropped from v2.)

| Shape | Pure `uint4` Ceiling | `f5` Triton (`M=16 / 32`) | `w4a16_mma` (`M=16 / 32`) | `w4a8_e4m3` (`M=16 / 32`) | CUTLASS `79a` (`M=16 / 32`, v1 host) |
|---|---:|---:|---:|---:|---:|
| **`lm_head`** (`201088×6656`) | `413.66 µs` (`1,618 GB/s`) | **`528.4 / 819.0 µs`** | `1,361.9 / 1,474.6 µs` | `1,343.5 / 1,364.0 µs` | `1,839.8 / 1,652.7 µs` |
| **`qkv`** (`8704×6656`) | `22.53 µs` (`1,286 GB/s`) | **`35.5 µs`** | `100.4 / 122.9 µs` | `81.9 / 98.3 µs` | `118.2 / 117.6 µs` |
| **`o_proj`** (`6656×4096`) | `12.29 µs` (`1,109 GB/s`) | **`23.1 µs`** | `63.5 / 77.8 µs` | `49.2 / 61.4 µs` | `79.1 / 79.7 µs` |

### C. Go/No-Go Verdict: **NO-GO** for Un-swizzled CUDA / Default CUTLASS `79a`
- **Projected `ms/step` delta vs `f5`:** `w4a16_mma` = **`-6.31 / -8.05 ms/step` (slower)**; `w4a8_e4m3` = **`-4.58 / -5.80 ms/step` (slower)**.
- **Root cause:** Byte-level un-coalesced weight reads (`bp[tid]`) inside the inner K-loop cannot saturate GDDR7 (`~3–5×` slower than `f5`'s coalesced Triton kernels), and `NVFP4` activation quantization on `lm_head` only reaches `84.4%` top-1 agreement (`FP8` is much safer at `96.9%–100%`).
- **Practical takeaway:** Do **not** integrate these naive CUDA kernels or default CUTLASS `79a` into `libaoti_cuda_shims.so`. On `M=16`, `f5`'s `lm_head` (`528.4 µs`) is already at **`78.3%`** of the real RTX 5090 GDDR7 ceiling; any future `v1.4` short-window work should target **Triton `M=32` `lm_head` (`819 → ~526 µs`, `-0.29 ms/step`)** or **swizzled/TMA-coalesced `uint4`/`cp.async.bulk` kernels** (plus fused `RMSNorm + NVFP4 quant` at **`-0.32 ms/step`**).


---

## 7. World-Class `Marlin-Sm120` Lab (`exp-5090-marlin-sm120-lab`, `-v2`, `-v3`, `$0.07` total)

Artifacts:
- `/mnt/data/muse-opt/runs/exp-5090-marlin-sm120-lab/marlin_sm120_lab.json` (`$0.03`, `2865 MHz`, `1,626 GB/s` pure `uint4`)
- `/mnt/data/muse-opt/runs/exp-5090-marlin-sm120-lab-v2/marlin_sm120_lab.json` (`$0.02`, fixed packer reshape, `12/12` parity pass, throttled `1762 MHz`)
- `/mnt/data/muse-opt/runs/exp-5090-marlin-sm120-lab-v3/marlin_sm120_lab.json` (`$0.02`, **`2940 MHz / 13801 MHz / 402.8 W`**, **`12/12` parity pass**, full-speed timings)

### Architecture
1. **100% coalesced offline Marlin pre-packing:** exact warp-lane MMA fragment order (`32 lanes × 16B uint4 = 512B` contiguous bursts per warp), zero-duplication scales (`64B` per warp-chunk broadcast via `lds.64`).
2. **4- and 6-stage `cp.async.cg.shared.global.L2::128B` software pipeline** (`14–39 KB` dynamic smem/CTA, **`45–46` registers/thread, `0` spills**).
3. **Fused deterministic L2 Split-K epilogue** with cache-line padded locks (`locks[n_tile * 32]`, zero extra kernel launch).
4. **Hardware `sm_120a` math:** `cvt.rn.f16x2.e4m3x2` + `cvt.rn.f16x2.e2m1x2` + `__hmul2` (`W4A16`/`W4A8`) and native zero-dequant `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (`W4A4`).

### Verification & Parity (`v2` & `v3`, `parity_gate_ok: True`)
- **`mxf4nvf4` `sfa` hardware probe (`mode_0`):** **`max_abs = 0.0`, `cos_sim = 1.0000001`**.
- **`W4A16` (`SK=1, 4`, `M=16, 32`):** **`cos_sim = 0.999999–1.000000`, `top1_agree = 1.0`**.
- **`W4A8` (`SK=1, 4`, `M=16, 32`):** **`cos_sim = 0.999353–0.999364`, `top1_agree = 1.0`**.
- **`W4A4` (`SK=1, 4`, `M=16, 32`):** **`cos_sim = 0.999999–1.000000`, `top1_agree = 1.0`** (vs NVFP4 ref).

### Full-Speed RTX 5090 Cold-L2 Results (`v3`, `2940 MHz`, `512 MB` L2 Flush)

| Shape (×/step) | Pure `uint4` Ceiling | `v1.3` (`f5` avg) | `Marlin` `W4A16` (`M=16 / 32`) | `Marlin` `W4A8` (`M=16 / 32`) | `Marlin` `W4A4` (`M=16 / 32`) | Best `%` Ceiling | Saved vs `f5` avg (`M=16 / 32`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`gate_up`** (×52) | `86.0 µs` (`1,545 GB/s`) | `107.0 µs` | `99.7 / 120.8 µs` | **`98.3`** / `102.4 µs` | `98.8` / **`100.4 µs`** | **`98.5% / 96.4%`** | **`-0.45 / -0.35 ms`** |
| **`down_proj`** (×52) | `45.1 µs` (`1,475 GB/s`) | `71.2 µs` | `65.5 / 90.9 µs` | `61.4 / 67.6 µs` | **`61.4 / 67.6 µs`** | **`82.5% / 75.0%`** | **`-0.51 / -0.19 ms`** |
| **`qkv`** (×52) | `20.5 µs` (`1,414 GB/s`) | `35.5 µs` | `34.8 / 48.7 µs` | **`30.7`** / `36.7 µs` | `30.7` / **`34.9 µs`** | **`75.1% / 65.9%`** | **`-0.25 / -0.03 ms`** |
| **`o_proj`** (×52) | `12.3 µs` (`1,109 GB/s`) | `23.1 µs` | `18.4 / 28.7 µs` | **`18.4`** / `22.5 µs` | `18.4` / **`20.5 µs`** | **`75.1% / 67.5%`** | **`-0.24 / -0.14 ms`** |
| **`lm_head`** (×1) | `411.7 µs` (`1,626 GB/s`) | `528.4 / 819.0 µs` | `501.8 / 552.7 µs` | `479.2 / 491.5 µs` | **`473.1 / 477.2 µs`** | **`97.9% / 97.0%`** | **`-0.05 / -0.34 ms`** |
| **TOTAL vs `f5` avg** | — | — | — | — | — | — | **`-1.48 ms` / `-1.04 ms`** |

- **`lossless_mix` (`W4A4` MLPs + `W4A16` attn/`lm_head`):** **`-1.24 ms/step` at `M=16`** (already clears the Gate!).
- **`fp8_act_mix` (`W4A4` MLPs + `W4A8` attn/`lm_head`):** **`-1.48 ms/step` at `M=16`, `-0.83 ms/step` at `M=32`** (`cos >= 0.9994–1.0`, `top1 = 100%`).
- **`all_w4a4`:** **`-1.49 ms/step` at `M=16`, `-1.04 ms/step` at `M=32`** — beating `v1.3` `f5` on **all 5 shapes** at both batch sizes!
- **Combined `v1.4` stack potential** (`Marlin-Sm120` `-1.24 to -1.49 ms` + verified `W=2048 split=4` `-0.44 to -0.55 ms` + fused `RMSNorm+quant` `-0.32 ms`): **`-2.0 to -2.4 ms/step`** on RTX 5090 & RTX 5080 (before further Split-K epilogue optimization on `down_proj`/`qkv`/`o_proj`).


---

## 8. `Marlin-Sm120 Pro` Full-Cost Lab (`exp-5090-marlin-sm120-pro-lab-v2`, `$0.05`)

Artifact: `/mnt/data/muse-opt/runs/exp-5090-marlin-sm120-pro-lab-v2/marlin_sm120_pro_lab.json`  
Environment: healthy RTX 5090 (`2910 MHz / 13801 MHz / 397.4 W`, driver `610.57.04`), `512 MB` L2 flush.

### Key Wins
- **Bit-exact fused `gate_up + SwiGLU → NVFP4` (zero smem, zero intermediate BF16):**
  - `M=16` & `M=32` parity: **`cos_sim = 1.0`, `max_abs = 0.0`, `scale_eq = 1.0`** (`56` regs, `0` spills).
  - Speed: `96.26 µs` (`M=1`), `106.50 µs` (`M=16`, `STAGES=4`), `110.59 µs` (`M=32`), **`106.46 µs` (`M=64`, `1.79×` faster than unfused `190.46 µs`)**.
- **Prefill (`M=4096`, `a4_m64_r4_s3`, zero weight duplication!):**
  - **`down_proj`:** **`1,012.6 TFLOPS`** (`1.075 ms`) — **>1 PFLOP on a single RTX 5090!**
  - **`qkv`:** **`965.6 TFLOPS`** (`0.492 ms`)
  - **`o_proj`:** **`948.3 TFLOPS`** (`0.236 ms`)
  - *(Note: `gate_up` `M=4096` reached `419.4 TFLOPS` / `5.19 ms` — likely L2/grid-tail contention on `N=39936` without `M`-tile swizzling; needs quick tune or keep `f5` prefill on `gate_up`.)*
- **Full-Cost Activation Quantization Accounting (`M=16 / 32`):**
  - Standalone `bf16_to_fp8_rowwise`: `4.06–4.26 µs`/call (`0.437 ms/step` across `qkv + o_proj + lm_head`).
  - Standalone `bf16_to_nvfp4_block16`: `2.91 µs`/call (`0.151 ms/step` across `52 × gate_up`; `down_proj` is `0 µs` via fused SwiGLU).
  - **Raw `saved_gemm_only_ms` vs `f5` avg:** **`+1.072 ms` (`M=16`) / `+0.609 ms` (`M=32`)**.
  - **If paying standalone unfused quant:** **`+0.484 ms` (`M=16`) / `+0.021 ms` (`M=32`)** *(below `1.0 ms` trigger — **must** fuse `RMSNorm + quant` to keep net win intact, plus note `f5` already pays its own unfused `RMSNorm`/`nvfp4_quant`/`SwiGLU`!).*
- **True Apples-to-Apples `v1.4` Projected Gain** (`Marlin-Sm120 Pro` + **fused `RMSNorm + quant`** + verified `W=2048 split=4`): **`~1.5–1.9 ms/step`** net on RTX 5090 (plus **>1 PFLOP** `M=4096` prefill on `down_proj`/`qkv`/`o_proj`).
