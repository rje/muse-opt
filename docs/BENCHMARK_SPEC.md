# Benchmark & Profiling Spec (TTFT & TTIT/ITL)

Every optimization claim in `muse-opt` must be backed by the exact same workload matrix, measured on the same hardware tier, with output-quality parity verified.

## Core Metrics
1. **TTFT (Time to First Token, ms):** Wall time from sending the HTTP request to receiving the first non-empty streamed token delta. Report `p50`, `p95`, and `min` across repetitions.
2. **TTIT / ITL (Inter-Token Latency, ms/tok):** Time deltas between consecutive streamed token chunks (excluding TTFT). Report `p50`, `p95`, `mean`, and **effective decode throughput (`tok/s = (n_out - 1) / (t_last - t_first)`)**.
3. **End-to-End Latency (ms):** Total request time (`t_last - t_req`).
4. **Peak VRAM (GiB):** `nvidia-smi` / `torch.cuda.max_memory_allocated()` across the full run (critical on 24 GB cards!).
5. **Roofline Efficiency (%):**
   - `raw_decode_bw_gb_s = model_active_weight_bytes_gb / (itl_p50_ms / 1000.0)`
   - Compare against card spec (`RTX 3090`: `936 GB/s`, `RTX 4090`: `1,008 GB/s`, `RTX 5090`: `1,792 GB/s`).
   - With DFlash-2 enabled, also log **effective speedup over non-speculative baseline** and **mean accepted tokens / verify step** (once instrumented).

## Standardized Workload Matrix (`scripts/bench_muse.py`)

| Case | Prompt Tokens (approx) | Max Output Tokens | Pattern | What It Isolates |
| --- | ---: | ---: | --- | --- |
| `short_cold` | `~128` | `128` | Unique prompt | Serving/launch overhead + pure decode ITL |
| `med_code` | `~2,048` | `256` | Realistic coding prompt | Short-context prefill TTFT + code DFlash-2 acceptance |
| `long_ctx_16k` | `~16,384` | `128` | Large codebase context | Long prefill TTFT + 4-bit KV-cache bandwidth |
| `long_ctx_64k` | `~65,536` | `64` | Very long context (opt-in if fits 24 GB) | Extreme prefill + KV-cache scaling |
| `agent_multiturn` | `~4,096` shared prefix + 4 turns (`+256` each) | `128`/turn | 90% shared prefix | Prefix / KV-cache reuse TTFT speedup |

Run each case with:
- **1 warmup request** (excluded from metrics, warms JIT/Helion/CUDA graphs),
- **3–5 timed repetitions** (`temperature=0.0` for deterministic comparison),
- Both **DFlash-2 ON** (default) and **DFlash-2 OFF** (to separate raw kernel speed from speculative-decoding speedup).

## Quality Parity Gate (Required Before Keeping Any Optimization)
Before merging any kernel, quantization, KV-cache, or drafter optimization:
1. **Greedy match check:** Run `temperature=0.0` on a fixed set of 10 coding + reasoning + JSON tool-call prompts; record exact token match length and verify no degradation/loops/garbling.
2. **Numerical tolerance (for kernel changes):** Compare optimized kernel outputs against the unmodified PyTorch/Helion reference (`max_abs_err`, `rel_l2_err`, cosine similarity `>= 0.9999` on logits).
3. **Zero OOM regression:** Must still run cleanly inside `24 GB` VRAM on `RTX 3090`.
