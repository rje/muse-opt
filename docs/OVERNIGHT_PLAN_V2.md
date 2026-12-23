# Overnight Plan v2 — Agentic Baselines, Layer Looping & Sub-4-Bit Audit (`muse-opt`)

Comprehensive overnight execution plan building on `workers/c11` + DMA v4 (`53976f9`), our frozen coding suite (`HumanEval+ 98.17% / 93.29%`, `LiveCodeBench-100 87.0% med/8K → 96.0% implied xhigh/65K`), and the frozen 30-task `SWE-bench Verified` slice.

---

## Guardrails (Strict)

- **Local RTX 5080 (`16,303 MiB`, PCIe Gen5 x16):** Used for Waves 0–2 (`$0` cloud cost).
  - Always run `pytest` with `CUDA_VISIBLE_DEVICES=""` and `PYTHONPATH=src`.
  - Never pass `--gpus` to Docker builds.
  - Never use `pkill -f muse_glimmer_batching_worker` (matches `bash -c` wrappers); always stop via `kill -TERM`/`KILL` + `pkill -P "$SERVER_PID"` + `pkill -x muse_glimmer_ba`.
- **Cloud Budget (Optional Vast A100 80 GB for Waves 3–4):**
  - Overnight cap: **`$8.00`** total spend.
  - Vast credit floor: **`$20.00`**.
  - Always pass `NotificationTimeoutSeconds=300` on Vast launches.
  - Verify `PYTHONPATH=src python3 -m cloudrun --project cloud/cloudrun.toml instances` shows **`0` running instances** after every job.
- **Persistence & Checkpointing:**
  - Store all raw run outputs under `/mnt/data/muse-opt/runs/overnight_v2/`.
  - Update `docs/OVERNIGHT_RESULTS_V2.md`, pass `pytest`, and `git commit` + `git push origin main` after each completed wave.
- **Time-Box & Stop Conditions:**
  - Keep `serve_local_5080.sh --profile balanced-256k` (`40 down_proj`) as the default for heavy 8K–65K reasoning workloads (zero managed fallbacks verified through `42.8K` single-turn tokens).
  - Clean stopped Docker containers after SWE-bench grading so `/` stays well above `200 GB` free.

---

## Wave 0 — Pre-Flight Verification (`~2 min`, `$0`)

1. Verify clean git tree (`git status -sb`), idle local RTX 5080 (`nvidia-smi` `< 200 MiB`), and `0` running Vast instances.
2. Confirm frozen datasets & SHA-256s in `/mnt/data/muse-opt/datasets/manifest.json`:
   - `humanevalplus_164.jsonl` (`164` tasks, `00ff6022...`)
   - `livecodebench_all.jsonl` (`342` `v5+v6` problems, `d311b165...`)
   - `livecodebench_100.jsonl` (`100` stratified problems, `18d1d13a...`)
   - `swebench_verified_30.jsonl` (`30` repo-stratified tasks across 12 repos)
3. Confirm Docker image `muse-lcb-sandbox:py312` (`numpy`+`scipy`) is present and `/mnt/data/muse-opt/venvs/{muse,eval,swebench}` are healthy.
4. Confirm `df -h / /mnt/data` shows ample free disk (`> 250 GB` on `/`, `> 1 TB` on `/mnt/data`).

---

## Wave 1 — Official `SWE-bench Verified` 30-Task Agentic Baseline (`~2–3.5 hr`, `$0` local RTX 5080)

Uses official `mini-swe-agent 3.1.0` (`benchmarks/swebench.yaml` prompts/tool schema) + `configs/miniswe_glimmer_local.yaml` + `scripts/run_swebench_local.py` with per-instance `extra_body={"session_id": f"swe-{instance_id}"}` so **`MUSE_OPT_INPLACE_REWIND=1`** accelerates every turn `2..N`.

- **Wave 1A — 3-Instance Smoke Gate (`django__django-10914`, `sympy__sympy-12481`, `matplotlib__matplotlib-24637`):**
  ```bash
  bash scripts/serve_local_5080.sh --profile balanced-256k --port 8000 --skip-deploy \
    > /mnt/data/muse-opt/runs/overnight_v2/swebench_c11/serve.log 2>&1 &
  /mnt/data/muse-opt/venvs/swebench/bin/python scripts/run_swebench_local.py \
    --dataset /mnt/data/muse-opt/datasets/swebench_verified_30.jsonl \
    --config configs/miniswe_glimmer_local.yaml \
    --base-url http://127.0.0.1:8000/v1 \
    --out-dir /mnt/data/muse-opt/runs/overnight_v2/swebench_c11 \
    --limit 3 --reasoning-effort xhigh --max-tokens 16384 --step-limit 50 \
    --run-id c11_smoke3
  ```
  - **Gates before Wave 1B:**
    - `0` LiteLLM/API errors, `0` OOM, `0` `managed fallback` lines in `serve.log`.
    - `serve.log` shows `inplace_rewind hit` across multi-turn steps.
    - Official `swebench.harness.run_evaluation` pulls images, applies patches, and emits a valid report JSON.
    - Check avg wall time/instance: if **`> 15 min/instance`**, switch Wave 1B to `--reasoning-effort high --step-limit 40` and record the reason.
- **Wave 1B — Full Frozen 30-Instance `SWE-bench Verified` Baseline:**
  - Run `--limit 30 --resume --run-id c11_30` against the same `balanced-256k` server.
  - Save `swebench_summary.json` (resolve rate, per-repo breakdown, avg steps, avg wall time/issue, `inplace_rewind` hits, peak VRAM, non-empty patches).
  - Run `docker container prune -f` after grading, stop server cleanly, verify idle GPU, commit & push Wave 1 results.

*(Optional follow-up note: if the user accepts HuggingFace's gated license on `datacurve/deep-swe`, add `LocalLLaMA/deepswe-mini`'s 16-task subset later.)*

---

## Wave 2 — Frozen `LiveCodeBench-Hard50` Quality Yardstick (`~1–1.5 hr`, `$0` local RTX 5080)

1. Build deterministic `/mnt/data/muse-opt/datasets/livecodebench_hard50.jsonl` (`seed=42`, from `livecodebench_all.jsonl`'s `154` Hard `v5+v6` problems: include the `30` already in `livecodebench_100.jsonl` + `20` fresh unseen Hard problems) and update `manifest.json`.
2. Run `scripts/eval_livecodebench.py` (`--reasoning-effort xhigh --max-tokens 65536 --request-timeout 1200 --log-every 1`, `muse-lcb-sandbox:py312`, `balanced-256k`) on the **20 fresh Hard problems** (plus optionally 10 random Medium from `livecodebench_100` to measure single-pass `xhigh` vs `medium` variance).
3. Grade cleanly in isolated Docker (`OPENBLAS_NUM_THREADS=1`), record per-problem token stats (`p50/p90/max`), verify `0` OOM / `0` managed fallbacks, stop server, commit & push Wave 2 results.

---

## Wave 3 — Zero-Shot Mid-Layer Looping ("Repeat Your Self" / RYS) PyTorch Sweep (`~1.5–2 hr`, `~$1.50–$2.50` Vast A100 80 GB)

Goal: Test whether repeating a contiguous middle block `(i..j)` of Glimmer 1.5's 52 dense layers twice at inference time (with **separate pass-1 / pass-2 virtual KV slots**) improves hard coding/reasoning quality *before* investing in ExecuTorch unrolled export or LoRA stabilization.

1. **Build locally (CPU-only) + unit-test:** `scripts/exp_rys_looping_sweep.py`
   - Reuses the PyTorch Glimmer 1.5 loader from `scripts/train_dflash_lora_pilot.py`.
   - Routes pass 2 of layers `i..j` to virtual KV cache indices `>= 52` so pass 2 never overwrites pass 1's K/V states.
   - Logs hidden-state norm ratio & cosine similarity at DFlash-2 tap layers `[2, 14, 26, 38, 50]` to detect drift or drafter distribution shift early.
2. **Launch single Vast A100 80 GB job (`cloud/jobs/exp-rys-looping-a100.toml`, `max_spend = 4.00`, `NotificationTimeoutSeconds=300`):**
   - **Stage 3A — Fast Diagnostic Sweep:** Evaluate baseline (no loop) + **12 middle-layer windows `(i, j)`**:
     - Width 8: `(12,20)`, `(16,24)`, `(18,26)`, `(20,28)`, `(22,30)`, `(24,32)`, `(26,34)`, `(28,36)`
     - Width 12: `(14,26)`, `(16,28)`, `(20,32)`, `(24,36)`
     - Probe set: **16 Hard coding problems** (the `4` remaining `xhigh/65K` LCB misses + `8` `medium`-missed Hards + `4` fresh Hard problems from `livecodebench_hard50.jsonl`).
   - **Stage 3B — Confirmation (gated on Stage 3A finding ≥ `+2` net solves with zero collapse):**
     - Score top-2 `(i, j)` windows vs baseline on `livecodebench_hard50.jsonl` (or 30-Hard slice) + HumanEval+ (`n=50` regression check).
     - If zero-shot RYS is flat or collapses across all 12 windows, record the exact per-window diagnostics cleanly and document **LoopRes/LoopUS tiny-LoRA stabilization** as the follow-up design (do **not** export a broken `.pte`).
3. Pull results to `/mnt/data/muse-opt/runs/overnight_v2/rys_looping/` and **immediately verify `0` running Vast instances**.

---

## Wave 4 — Sub-4-Bit `down_proj` Offload Sensitivity Audit (`~15–20 min`, piggybacked on Wave 3 A100 `~$0.30` or standalone `max_spend = 1.50`)

Goal: Measure whether surgical **2–3 bit + Hadamard rotation** on *only* the `36–40` offloaded `down_proj` layers can break the PCIe Gen5/Gen4 wire floor (`51.7 ms` on 5080 → `~33–40 ms` target) without hurting quality.

1. **Build locally (CPU-only) + unit-test:** `scripts/analyze_sub4bit_offload.py`
   - Evaluates per-layer `mlp.down_proj` reconstruction error (`cos`, `rel_l2`) and end-to-end logit KL-divergence on real coding prompts for:
     - **3-bit (`gs=64` / `gs=128`)** raw vs **fast Walsh-Hadamard rotated**
     - **2-bit (`gs=32` / `gs=64`)** raw vs **fast Walsh-Hadamard rotated**
   - Ranks all 52 layers by sensitivity, picks the `36–40` least-sensitive `down_proj` layers, and computes exact projected PCIe wire-floor step times on **RTX 5080 (16 GB)** and **RTX 5070 / 3060 (12 GB)**.
   - **Recommendation gate:** Hadamard-3bit on `36` `down_proj` layers with mean logit **`KL < 0.02`** and **`cos > 0.998`** → green-light as next export target.
2. Pull results to `/mnt/data/muse-opt/runs/overnight_v2/sub4bit_audit/` and **immediately verify `0` running Vast instances**.

---

## Wave 5 — Final Report, Verification & Push

1. Write `docs/OVERNIGHT_RESULTS_V2.md` summarizing Waves 1–4 with exact tables, spend ledger, pass/reject verdicts, and next-step recommendation (sub-4-bit export vs LoopRes/LoopUS vs upstream PR packaging).
2. Update `docs/BENCHMARK_SPEC.md` and `README.md` with `SWE-bench Verified (30)` and `LiveCodeBench-Hard50` baseline scores.
3. Run `CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q` (must pass 100%).
4. Verify local RTX 5080 idle (`< 200 MiB`), **`0` running Vast instances**, clean temporary Docker containers, and `git commit` + `git push origin main`.
