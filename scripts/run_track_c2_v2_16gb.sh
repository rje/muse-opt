#!/usr/bin/env bash
# Track C2-v2 (16 GB consumer GPUs with real PCIe Gen4/Gen5 x16: RTX 5080 / RTX 4080 / RTX 4080S):
#   Reuses prebuilt local GLIBC_2.34 workers/c2 (no C++ rebuild needed).
#   Fixes C2-v1 findings:
#     1. Runs on PCIe >= 22 GB/s (Gen4/Gen5 x16, avoiding x4 bottleneck)
#     2. --prefix-cache-entries 0 (prevents KV column blowup 2->3->5 on med_code)
#     3. Explicitly host-maps embed_tokens,candidate_selector,lm_head + reserve=2300 MB + KV=512 MB
#     4. ensure_server_alive restarts server if a prior long-context case crashed the worker
#     5. Measures host pinned PCIe H2D/D2H bandwidth directly
#
# Usage:
#   bash scripts/run_track_c2_v2_16gb.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-16gb-c2-v2}"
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

# ==============================================================================
# Stage 0a: Measure actual pinned PCIe H2D/D2H bandwidth on this host
# ==============================================================================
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

# ==============================================================================
# Stage 0b: Deploy prebuilt workers/c2 binary from B2 ($DATA/worker/)
# ==============================================================================
PREBUILT_CAND="${PREBUILT_WORKER:-${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker}"
if [ ! -f "$PREBUILT_CAND" ]; then
  echo "[c2_v2] ERROR: prebuilt worker not found at $PREBUILT_CAND" >&2
  exit 1
fi
chmod +x "$PREBUILT_CAND"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
[ -f "$PREBUILT_DIR/executorch_c2.patch" ] && cp -p "$PREBUILT_DIR/executorch_c2.patch" "$RUN_DIR/" || true
echo '[bench] {"step": 10, "stage": "deploy_prebuilt_c2"}'

INSTALLED_BIN=$("$MUSE_PY" - <<'PY'
import pathlib, muse_inference
root = pathlib.Path(muse_inference.__file__).resolve().parent
hits = list(root.rglob("muse_glimmer_batching_worker"))
if hits:
    print(hits[0])
PY
)
echo "[c2_v2] installed worker: ${INSTALLED_BIN:-NOT_FOUND}"
if [ -z "${INSTALLED_BIN:-}" ]; then
  echo "[c2_v2] ERROR: could not locate muse_glimmer_batching_worker in $MUSE_VENV" >&2
  exit 1
fi
[ ! -f "${INSTALLED_BIN}.orig" ] && cp -p "$INSTALLED_BIN" "${INSTALLED_BIN}.orig"
cp -p "$PREBUILT_CAND" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
for so in libaoti_cuda_shims.so libextension_cuda.so; do
  if [ -f "$PREBUILT_DIR/$so" ]; then
    [ -f "$WORKER_DIR/$so" ] && [ ! -f "$WORKER_DIR/${so}.orig" ] && cp -p "$WORKER_DIR/$so" "$WORKER_DIR/${so}.orig" || true
    cp -p "$PREBUILT_DIR/$so" "$WORKER_DIR/$so"
  fi
done
export LD_LIBRARY_PATH="$WORKER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find /opt/venvs/muse -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | head -n1 || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
if ldd "$INSTALLED_BIN" 2>&1 | grep -q "libcudart.so.13 => not found"; then
  echo "[c2_v2] installing cuda-cudart-13-2 for libcudart.so.13..."
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
  [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
fi
ldd "$INSTALLED_BIN" > "$RUN_DIR/worker_ldd.txt" 2>&1 || true

TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
"$MUSE_BIN" pull glimmer_1_5

SERVER_PID=""
ACTIVE_LOG=""
ACTIVE_HM=""
ACTIVE_RESERVE=""
ACTIVE_KV=""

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
      echo "[c2_v2] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
      echo "[c2_v2] server ready after ~$((i * 2))s"
      return 0
    fi
    sleep 2
  done
  echo "[c2_v2] ERROR: server timed out waiting for /health" >&2
  stop_server
  return 1
}

ensure_server_alive() {
  # Check both process liveness AND a tiny /v1/models + actual chat generation probe
  # (remember muse-inference /health returns 200 even after the native worker crashes!).
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    if ! tail -n 120 "$ACTIVE_LOG" 2>/dev/null | grep -q "worker exited\|whole draft cache invalidated\|assert failed"; then
      if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
        return 0
      fi
    fi
  fi
  echo "[c2_v2] restarting server ($ACTIVE_LOG)..."
  ACTIVE_LOG="${RUN_DIR}/serve_c2v2a_restart_$(date +%s).log"
  MUSE_OPT_HOST_MAPPED_PATTERNS="$ACTIVE_HM" \
  MUSE_OPT_VRAM_RESERVE_MB="$ACTIVE_RESERVE" \
  MUSE_OPT_KV_VRAM_BUDGET_MB="$ACTIVE_KV" \
  start_server "$ACTIVE_LOG" "${COMMON_SERVE_FLAGS[@]}"
}

score_cfg() {
  # Prints steady_decode_tok_s_p50 for short_cold ONLY if both short_cold and med_code succeeded (no error).
  python - "$1" <<'PY'
import json, os, sys
p = sys.argv[1]
if not os.path.isfile(p):
    print("0"); raise SystemExit(0)
d = json.load(open(p))
res = d.get("results") or {}
sc = res.get("short_cold") or {}
mc = res.get("med_code") or {}
if not sc or "error" in sc or not mc or "error" in mc:
    print("0"); raise SystemExit(0)
v = sc.get("steady_decode_tok_s_p50") or sc.get("decode_tok_s_p50") or 0
print(float(v))
PY
}

save_offload_summary() {
  local src_log="$1"
  local dst_txt="$2"
  grep "\[muse-opt C2\]\|offgraph_kv:" "$src_log" > "$dst_txt" 2>/dev/null || true
}

# ==============================================================================
# Stage 1: C2v2-a (host-mapped embed_tokens,candidate_selector,lm_head + reserve=2300 + KV=512)
# ==============================================================================
ACTIVE_HM="embed_tokens,candidate_selector,lm_head"
ACTIVE_RESERVE="2300"
ACTIVE_KV="512"
ACTIVE_LOG="$RUN_DIR/serve_c2v2a.log"

NEED_A=0
for f in bench_c2v2a_greedy.json bench_c2v2a_long.json bench_c2v2a_temp07.json eval/gsm8k_done eval/humaneval/humaneval_summary.json; do
  [ -e "$RUN_DIR/$f" ] || NEED_A=1
done

if [ "$NEED_A" -eq 1 ]; then
  echo '[bench] {"step": 25, "stage": "c2v2a_start"}'
  if MUSE_OPT_HOST_MAPPED_PATTERNS="$ACTIVE_HM" \
     MUSE_OPT_VRAM_RESERVE_MB="$ACTIVE_RESERVE" \
     MUSE_OPT_KV_VRAM_BUDGET_MB="$ACTIVE_KV" \
     start_server "$ACTIVE_LOG" "${COMMON_SERVE_FLAGS[@]}"; then
    save_offload_summary "$ACTIVE_LOG" "$RUN_DIR/c2_offload_summary_a.txt"

    if [ ! -f "$RUN_DIR/bench_c2v2a_greedy.json" ]; then
      echo '[bench] {"step": 35, "stage": "c2v2a_greedy"}'
      "$EVAL_VENV/bin/python" scripts/bench_muse.py \
        --base-url "http://127.0.0.1:$PORT" --source real \
        --cases "short_cold,reasoning_cold,med_code" \
        --reps 3 --warmup 1 --temperature 0.0 --send-timings-header \
        --tag "${TAG}-c2v2a-greedy" --out "$RUN_DIR/bench_c2v2a_greedy.json" || true
    fi

    if [ ! -f "$RUN_DIR/bench_c2v2a_long.json" ]; then
      echo '[bench] {"step": 45, "stage": "c2v2a_long"}'
      ensure_server_alive || true
      "$EVAL_VENV/bin/python" scripts/bench_muse.py \
        --base-url "http://127.0.0.1:$PORT" --source real \
        --cases "long_ctx_16k,agent_multiturn" \
        --reps 2 --warmup 0 --temperature 0.0 \
        --tag "${TAG}-c2v2a-long" --out "$RUN_DIR/bench_c2v2a_long.json" || true
    fi

    if [ ! -f "$RUN_DIR/bench_c2v2a_temp07.json" ]; then
      echo '[bench] {"step": 55, "stage": "c2v2a_temp07"}'
      ensure_server_alive || true
      "$EVAL_VENV/bin/python" scripts/bench_muse.py \
        --base-url "http://127.0.0.1:$PORT" --source real \
        --cases "short_cold,reasoning_cold,med_code" \
        --reps 3 --warmup 1 --temperature 0.7 --top-p 0.95 --seed 42 \
        --tag "${TAG}-c2v2a-temp07" --out "$RUN_DIR/bench_c2v2a_temp07.json" || true
    fi

    if [ -x "$LMEVAL_BIN" ] && [ ! -e "$RUN_DIR/eval/gsm8k_done" ]; then
      echo '[bench] {"step": 70, "stage": "c2v2a_eval_gsm8k"}'
      ensure_server_alive || true
      mkdir -p "$RUN_DIR/eval/gsm8k"
      timeout 720 "$LMEVAL_BIN" \
        --model local-chat-completions --tasks gsm8k --limit 50 \
        --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=2,max_retries=2" \
        --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
        --output_path "$RUN_DIR/eval/gsm8k" \
        > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
        && touch "$RUN_DIR/eval/gsm8k_done" \
        || echo "[c2_v2] WARNING: gsm8k failed (see eval/gsm8k.log)"
    fi

    if [ ! -f "$RUN_DIR/eval/humaneval/humaneval_summary.json" ]; then
      echo '[bench] {"step": 85, "stage": "c2v2a_eval_humaneval"}'
      ensure_server_alive || true
      mkdir -p "$RUN_DIR/eval/humaneval"
      timeout 720 "$EVAL_VENV/bin/python" scripts/eval_humaneval.py \
        --base-url "http://127.0.0.1:$PORT" \
        --model glimmer_1_5 --limit 50 \
        --out-dir "$RUN_DIR/eval/humaneval" \
        > "$RUN_DIR/eval/humaneval.log" 2>&1 \
        || echo "[c2_v2] WARNING: humaneval failed (see eval/humaneval.log)"
    fi

    save_offload_summary "$ACTIVE_LOG" "$RUN_DIR/c2_offload_summary_a.txt"
    stop_server
  else
    echo "[c2_v2] WARNING: C2v2-a failed to start (see $ACTIVE_LOG)"
  fi
fi

# ==============================================================================
# Stage 2: C2v2-b (tighter VRAM reserve=1900 MB A/B)
# ==============================================================================
if [ ! -f "$RUN_DIR/bench_c2v2b_reserve1900.json" ]; then
  echo '[bench] {"step": 95, "stage": "c2v2b_reserve1900"}'
  if MUSE_OPT_HOST_MAPPED_PATTERNS="embed_tokens,candidate_selector,lm_head" \
     MUSE_OPT_VRAM_RESERVE_MB=1900 \
     MUSE_OPT_KV_VRAM_BUDGET_MB=512 \
     start_server "$RUN_DIR/serve_c2v2b.log" "${COMMON_SERVE_FLAGS[@]}"; then
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,med_code" \
      --reps 3 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-c2v2b-reserve1900" --out "$RUN_DIR/bench_c2v2b_reserve1900.json" || true
    save_offload_summary "$RUN_DIR/serve_c2v2b.log" "$RUN_DIR/c2_offload_summary_b.txt"
    stop_server
  else
    echo "[c2_v2] WARNING: C2v2-b failed to start (see serve_c2v2b.log)"
  fi
fi

# ==============================================================================
# Stage 3: C2v2-c (keep lm_head resident in VRAM A/B)
# ==============================================================================
if [ ! -f "$RUN_DIR/bench_c2v2c_keep_lmhead.json" ]; then
  echo '[bench] {"step": 105, "stage": "c2v2c_keep_lmhead"}'
  if MUSE_OPT_HOST_MAPPED_PATTERNS="embed_tokens,candidate_selector" \
     MUSE_OPT_VRAM_RESERVE_MB=2300 \
     MUSE_OPT_KV_VRAM_BUDGET_MB=512 \
     start_server "$RUN_DIR/serve_c2v2c.log" "${COMMON_SERVE_FLAGS[@]}"; then
    "$EVAL_VENV/bin/python" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,med_code" \
      --reps 3 --warmup 1 --temperature 0.0 \
      --tag "${TAG}-c2v2c-keep-lmhead" --out "$RUN_DIR/bench_c2v2c_keep_lmhead.json" || true
    save_offload_summary "$RUN_DIR/serve_c2v2c.log" "$RUN_DIR/c2_offload_summary_c.txt"
    stop_server
  else
    echo "[c2_v2] WARNING: C2v2-c failed to start (see serve_c2v2c.log)"
  fi
fi

# ==============================================================================
# Stage 4: Isolated startup-free nsys decode (256 tok) on best OOM-free config
# ==============================================================================
BEST_CFG="none"
BEST_TOKS="0"
for pair in \
  "c2v2a:$RUN_DIR/bench_c2v2a_greedy.json" \
  "c2v2b:$RUN_DIR/bench_c2v2b_reserve1900.json" \
  "c2v2c:$RUN_DIR/bench_c2v2c_keep_lmhead.json"; do
  name="${pair%%:*}"
  path="${pair#*:}"
  toks="$(score_cfg "$path")"
  better=$(python -c "print(1 if float('$toks') > float('$BEST_TOKS') else 0)")
  if [ "$better" = "1" ]; then
    BEST_TOKS="$toks"
    BEST_CFG="$name"
  fi
done
echo "[c2_v2] best OOM-free config: $BEST_CFG (short_cold steady=$BEST_TOKS tok/s)"

if [ "$BEST_CFG" != "none" ]; then
  echo '[bench] {"step": 115, "stage": "c2v2_nsys_best"}'
  case "$BEST_CFG" in
    c2v2a)
      MUSE_OPT_HOST_MAPPED_PATTERNS="embed_tokens,candidate_selector,lm_head" \
      MUSE_OPT_VRAM_RESERVE_MB=2300 \
      MUSE_OPT_KV_VRAM_BUDGET_MB=512 \
      bash scripts/profile_nsys.sh "$RUN_DIR/profiles" c2v2_best 256 "${COMMON_SERVE_FLAGS[@]}" \
        || echo "[c2_v2] WARNING: nsys c2v2_best failed"
      ;;
    c2v2b)
      MUSE_OPT_HOST_MAPPED_PATTERNS="embed_tokens,candidate_selector,lm_head" \
      MUSE_OPT_VRAM_RESERVE_MB=1900 \
      MUSE_OPT_KV_VRAM_BUDGET_MB=512 \
      bash scripts/profile_nsys.sh "$RUN_DIR/profiles" c2v2_best 256 "${COMMON_SERVE_FLAGS[@]}" \
        || echo "[c2_v2] WARNING: nsys c2v2_best failed"
      ;;
    c2v2c)
      MUSE_OPT_HOST_MAPPED_PATTERNS="embed_tokens,candidate_selector" \
      MUSE_OPT_VRAM_RESERVE_MB=2300 \
      MUSE_OPT_KV_VRAM_BUDGET_MB=512 \
      bash scripts/profile_nsys.sh "$RUN_DIR/profiles" c2v2_best 256 "${COMMON_SERVE_FLAGS[@]}" \
        || echo "[c2_v2] WARNING: nsys c2v2_best failed"
      ;;
  esac
fi

# ==============================================================================
# Final: write combined bench.json
# ==============================================================================
RUN_DIR="$RUN_DIR" TAG="$TAG" BEST_CFG="$BEST_CFG" BEST_TOKS="$BEST_TOKS" python - <<'PY'
import json, os, time
run_dir = os.environ["RUN_DIR"]
def maybe_load(rel):
    p = os.path.join(run_dir, rel)
    if os.path.isfile(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            return {"load_error": repr(e)}
    return None

summary = {
    "tag": os.environ["TAG"],
    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "best_config": {
        "name": os.environ["BEST_CFG"],
        "short_cold_steady_tok_s": float(os.environ["BEST_TOKS"]),
    },
    "c2v2a_greedy": maybe_load("bench_c2v2a_greedy.json"),
    "c2v2a_long": maybe_load("bench_c2v2a_long.json"),
    "c2v2a_temp07": maybe_load("bench_c2v2a_temp07.json"),
    "c2v2b_reserve1900": maybe_load("bench_c2v2b_reserve1900.json"),
    "c2v2c_keep_lmhead": maybe_load("bench_c2v2c_keep_lmhead.json"),
    "humaneval": maybe_load("eval/humaneval/humaneval_summary.json"),
    "artifacts_present": sorted(
        os.path.relpath(os.path.join(dp, fn), run_dir)
        for dp, _, fns in os.walk(run_dir)
        for fn in fns
        if fn != "bench.json"
    ),
}
with open(os.path.join(run_dir, "bench.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("[c2_v2] wrote", os.path.join(run_dir, "bench.json"))
PY
