#!/usr/bin/env bash
# Track C4 (16 GB consumer GPU, PCIe Gen5 x16, workers/c4):
#   Tests two targeted fixes discovered from C3-gen5 logs:
#     1. MUSE_OPT_KV_GROW_STEP_MB=64 (fixes 148x 640 MiB KV realloc thrash per 16k req!)
#     2. MUSE_OPT_HOST_MAPPED_MIN_MB=1 + MUSE_OPT_KEEP_VRAM_PATTERNS="draft."
#        (keeps ~600+ tiny <1 MiB scalars/norms/RoPE + all 5 draft.* layers in VRAM!)
#
# Usage:
#   bash scripts/run_track_c4_16gb.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-16gb-c4-gen5}"
PORT="${MUSE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"

COMMON_SERVE_FLAGS=(--context 32768 --concurrency 1 --prefix-cache-entries 0)

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/eval"

if [ ! -f "$RUN_DIR/env_info.txt" ]; then
  {
    echo "=== TIMESTAMP ==="
    date -u +%FT%TZ
    echo "=== TAG ==="
    echo "$TAG"
    echo "=== GPU ==="
    nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,driver_version --format=csv,noheader || true
    nvidia-smi | grep -i "CUDA Version" || true
    echo "=== CPU/RAM ==="
    lscpu | grep -E "Model name|CPU\(s\):" | head -n 4 || true
    free -h || true
    echo "=== GLIBC ==="
    python -c "import os; print(os.confstr('CS_GNU_LIBC_VERSION'))" || true
  } > "$RUN_DIR/env_info.txt" 2>&1
  cat "$RUN_DIR/env_info.txt"
fi

if [ ! -f "$RUN_DIR/pcie_bw_check.txt" ]; then
  echo '[bench] {"step": 5, "stage": "pcie_bw_check"}'
  python - <<'PY' > "$RUN_DIR/pcie_bw_check.txt" 2>&1 || echo "pcie_bw_check failed" >> "$RUN_DIR/pcie_bw_check.txt"
import time, torch
assert torch.cuda.is_available(), "CUDA unavailable"
print("GPU:", torch.cuda.get_device_name(0))
print("Pinned PCIe H2D/D2H (GB/s):")
for mb in (1, 16, 64, 256, 512):
    n = (mb * 1024 * 1024) // 4
    h = torch.empty(n, dtype=torch.float32, pin_memory=True)
    d = torch.empty(n, dtype=torch.float32, device="cuda")
    iters = 40 if mb <= 64 else 10
    for _ in range(3):
        d.copy_(h, non_blocking=False)
        h.copy_(d, non_blocking=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        d.copy_(h, non_blocking=False)
    torch.cuda.synchronize()
    h2d = (mb * 1024**2 * iters) / (time.perf_counter() - t0) / 1e9
    t0 = time.perf_counter()
    for _ in range(iters):
        h.copy_(d, non_blocking=False)
    torch.cuda.synchronize()
    d2h = (mb * 1024**2 * iters) / (time.perf_counter() - t0) / 1e9
    print(f"  {mb:4d} MiB: H2D={h2d:6.2f} GB/s  D2H={d2h:6.2f} GB/s")
PY
  cat "$RUN_DIR/pcie_bw_check.txt" || true
fi

# Deploy prebuilt workers/c4
PREBUILT_CAND="${PREBUILT_WORKER:-${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker}"
if [ ! -f "$PREBUILT_CAND" ]; then
  echo "[c4_16gb] ERROR: prebuilt worker not found at $PREBUILT_CAND" >&2
  exit 1
fi
chmod +x "$PREBUILT_CAND"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
[ -f "$PREBUILT_DIR/executorch_c4.patch" ] && cp -p "$PREBUILT_DIR/executorch_c4.patch" "$RUN_DIR/" || true

"$MUSE_BIN" pull glimmer_1_5
TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
cp -p "$PREBUILT_CAND" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so; do
  [ -f "$PREBUILT_DIR/$so" ] && cp -p "$PREBUILT_DIR/$so" "$WORKER_DIR/$so" || true
done
export LD_LIBRARY_PATH="$WORKER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find /opt/venvs/muse -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | head -n1 || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
if ldd "$INSTALLED_BIN" 2>&1 | grep -q "libcudart.so.13 => not found"; then
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
  [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
fi
ldd "$INSTALLED_BIN" > "$RUN_DIR/worker_c4_ldd.txt" 2>&1 || true

SERVER_PID=""
stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap stop_server EXIT INT TERM

start_server() {
  local log_file="$1"
  shift
  stop_server
  "$MUSE_PY" scripts/serve_muse.py --port "$PORT" "$@" > "$log_file" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 180); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[c4_16gb] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[c4_16gb] server ready in ${i}s (pid=$SERVER_PID)"
      return 0
    fi
    sleep 1
  done
  echo "[c4_16gb] ERROR: server timed out waiting for /v1/models" >&2
  return 1
}

run_cfg() {
  local cfg="$1"
  local reserve_mb="$2"
  local keep_pat="$3"
  local hm_min="$4"
  local out_prefix="$RUN_DIR/bench_${cfg}"

  echo "[bench] {\"step\": 20, \"stage\": \"c4_${cfg}_start\"}"
  MUSE_OPT_HOST_MAPPED_PATTERNS="embed_tokens,lm_head" \
  MUSE_OPT_VRAM_RESERVE_MB="$reserve_mb" \
  MUSE_OPT_KEEP_VRAM_PATTERNS="$keep_pat" \
  MUSE_OPT_HOST_MAPPED_MIN_MB="$hm_min" \
  MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
  MUSE_OPT_KV_GROW_STEP_MB=64 \
  MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
    start_server "$RUN_DIR/serve_${cfg}.log" --dflash "${COMMON_SERVE_FLAGS[@]}" || return 1

  # Warmup
  "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-${cfg}-warm" --model glimmer_1_5 \
    --base-url "http://127.0.0.1:$PORT" --source builtin --cases "short_cold" \
    --reps 1 --max-tokens 64 --temperature 0.0 --out "$RUN_DIR/profiles/${cfg}_warm.json" || true

  if [ ! -f "${out_prefix}_greedy.json" ]; then
    "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-${cfg}-greedy" --model glimmer_1_5 \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,reasoning_cold,med_code" \
      --reps 3 --max-tokens 512 --temperature 0.0 \
      --out "${out_prefix}_greedy.json"
  fi
  if [ ! -f "${out_prefix}_long.json" ]; then
    "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-${cfg}-long" --model glimmer_1_5 \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "long_ctx_16k,agent_multiturn" \
      --reps 2 --max-tokens 256 --temperature 0.0 \
      --out "${out_prefix}_long.json"
  fi
  stop_server
}

# c4a: smart reserve (keep draft.* + skip <1 MiB), reserve=2800, KV=256 step=64
run_cfg "c4a_smart_r2800" 2800 "draft." "1.0" || echo "[c4_16gb] c4a failed"
# c4b: same smart reserve, tighter reserve=2400 (keep more target layers in VRAM)
run_cfg "c4b_smart_r2400" 2400 "draft." "1.0" || echo "[c4_16gb] c4b failed"
# c4c: control on same host (C3-like behavior: keep_pat="", hm_min=0, KV step=64) to isolate smart placement delta!
run_cfg "c4c_nostrip_r2800" 2800 "" "0" || echo "[c4_16gb] c4c failed"

# Evals on winning config (c4a_smart_r2800)
echo '[bench] {"step": 75, "stage": "c4_evals"}'
MUSE_OPT_HOST_MAPPED_PATTERNS="embed_tokens,lm_head" \
MUSE_OPT_VRAM_RESERVE_MB=2800 \
MUSE_OPT_KEEP_VRAM_PATTERNS="draft." \
MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
MUSE_OPT_KV_GROW_STEP_MB=64 \
MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
  start_server "$RUN_DIR/serve_c4_eval.log" --dflash "${COMMON_SERVE_FLAGS[@]}"

if [ ! -f "$RUN_DIR/eval/gsm8k_done" ]; then
  mkdir -p "$RUN_DIR/eval/gsm8k"
  "$LMEVAL_BIN" \
    --model local-chat-completions --tasks gsm8k --limit 50 \
    --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=1,max_retries=2" \
    --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
    --output_path "$RUN_DIR/eval/gsm8k" > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
    && touch "$RUN_DIR/eval/gsm8k_done" || echo "[c4_16gb] WARNING: gsm8k failed"
fi

if [ ! -f "$RUN_DIR/eval/humaneval/humaneval_summary.json" ]; then
  mkdir -p "$RUN_DIR/eval/humaneval"
  "$EVAL_VENV/bin/python" scripts/eval_humaneval.py --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
    --limit 50 --out-dir "$RUN_DIR/eval/humaneval" > "$RUN_DIR/eval/humaneval.log" 2>&1 \
    || echo "[c4_16gb] WARNING: humaneval failed"
fi
stop_server

# Summarize everything into bench.json including exact KV growth_count & spilled counts
echo '[bench] {"step": 95, "stage": "c4_summarize"}'
RUN_DIR="$RUN_DIR" TAG="$TAG" python - <<'PY'
import json, os, re
from pathlib import Path

rd = Path(os.environ["RUN_DIR"])
out = {"tag": os.environ["TAG"], "configs": {}}
for cfg in ("c4a_smart_r2800", "c4b_smart_r2400", "c4c_nostrip_r2800"):
    entry = {}
    for sfx in ("greedy", "long"):
        p = rd / f"bench_{cfg}_{sfx}.json"
        if p.exists():
            entry[sfx] = json.loads(p.read_text())
    lp = rd / f"serve_{cfg}.log"
    if lp.exists():
        txt = lp.read_text(errors="replace")
        hm_lines = re.findall(r"\[muse-opt C2\].*host-mapped '([^']+)' \(([0-9.]+) MiB", txt)
        entry["host_mapped_count"] = len(hm_lines)
        entry["host_mapped_mib"] = round(sum(float(m) for _, m in hm_lines), 2)
        entry["draft_spilled"] = sum(1 for n, _ in hm_lines if n.startswith("draft."))
        entry["tiny_spilled_lt1mib"] = sum(1 for _, m in hm_lines if float(m) < 1.0)
        entry["kv_growth_events"] = len(re.findall(r"offgraph_kv: grew ", txt))
        entry["kv_clamp_events"] = len(re.findall(r"offgraph_kv: clamping ", txt))
        entry["managed_fallback_events"] = len(re.findall(r"allocate_async managed fallback", txt))
        entry["oom_events"] = len(re.findall(r"out of memory", txt, re.I))
    out["configs"][cfg] = entry
(rd / "bench.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("greedy", "long")} for k, v in out["configs"].items()}, indent=2))
PY
echo '[bench] {"step": 100, "stage": "done"}'
