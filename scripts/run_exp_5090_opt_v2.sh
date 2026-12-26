#!/usr/bin/env bash
# Same-host RTX 5090 (32 GB) A/B validation of workers/c18:
#   - Arm 1 (tree64_sam31_preempt): tree=64, max_frontier=0, SAM-in-Tree + SAM-31 preempt (len>=8)
#   - Arm 2 (linear16_sam31):       tree=0 (M=16), linear SAM-31 (min_match=4, max_prop=31)
#   - Arm 3 (gated2k_sam31_preempt): tree=64, max_frontier=2048, SAM-in-Tree + SAM-31 preempt (len>=8)
#   - Coalesce A/B on winning arm:  MUSE_OPT_COALESCE_TEXT=0 vs 1 (parity + speed)
#   - Long-context (128K, 240K, 480K) on winning arm at chunk=4096
#   - All arms run with MUSE_OPT_STEP_TIMING=1 for exact C++ phase breakdown.
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${BENCH_PORT:-8000}"
WORK_DIR="${WORK:-/work}"
WORKER_SRC="$WORK_DIR/data/worker"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$RUN_DIR"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl ca-certificates tar || true

nvidia-smi --query-gpu=name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader > "$RUN_DIR/env_info.txt" 2>&1 || true
cat "$RUN_DIR/env_info.txt"

SERVER_PID=""
VRAM_PID=""
stop_server() {
  if [ -n "$VRAM_PID" ] && kill -0 "$VRAM_PID" 2>/dev/null; then
    kill "$VRAM_PID" 2>/dev/null || true
    wait "$VRAM_PID" 2>/dev/null || true
  fi
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 25); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  pkill -TERM -x muse_glimmer_batching_worker 2>/dev/null || true
  SERVER_PID=""
  VRAM_PID=""
  sleep 3
}
trap stop_server EXIT INT TERM

start_vram_logger() {
  local csv="$1"
  (
    echo "ts,mem_used_mib,mem_free_mib"
    while true; do
      nvidia-smi --query-gpu=timestamp,memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null || echo ",,"
      sleep 1
    done
  ) > "$csv" 2>/dev/null &
  VRAM_PID=$!
}

wait_ready_and_model() {
  local name="$1" log_file="$2" max_wait="${3:-240}"
  for i in $(seq 1 "$max_wait"); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[optv2] ERROR: $name exited early!" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      local mid hcode
      mid=$(python3 - "$PORT" <<'PY'
import json, sys, urllib.request
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/v1/models", timeout=5) as r:
        d = json.loads(r.read().decode())
    items = d.get("data") or []
    print(items[0]["id"] if items else "")
except Exception:
    print("")
PY
)
      hcode=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null || echo "000")
      if [ -n "$mid" ] && { [ "$hcode" = "200" ] || [ "$hcode" = "404" ]; }; then
        echo "[optv2] $name ready in ${i}s (model_id=$mid)" >&2
        echo "$mid"
        return 0
      fi
    fi
    sleep 1
  done
  echo "[optv2] ERROR: $name timed out" >&2
  tail -n 60 "$log_file" >&2 || true
  return 1
}

warmup_model() {
  local model_id="$1"
  python3 - "$PORT" "$model_id" <<'PY'
import json, sys, urllib.request
url = f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
body = json.dumps({"model": sys.argv[2], "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 16, "temperature": 0.0}).encode()
req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=180) as r:
    r.read()
PY
}

# 1. Install venv + public HF sm120 model via install.sh (skipping c16 worker download),
#    then install workers/c18 from B2 ($WORK/data/worker).
echo '[bench] {"step": 5, "stage": "install_sm120_and_c18"}'
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
bash scripts/install.sh --arch sm120 --skip-worker > "$RUN_DIR/install.log" 2>&1
OPT_HOME="${GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt}"
OPT_PY="$OPT_HOME/venv/bin/python"
MODEL_PATH="$OPT_HOME/models/sm120/model.pte"
TOK_DIR=$("$OPT_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
INSTALLED_BIN=$("$OPT_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
INSTALLED_DIR="$(dirname "$INSTALLED_BIN")"

if [ ! -f "$WORKER_SRC/muse_glimmer_batching_worker" ]; then
  echo "[optv2] ERROR: c18 worker missing at $WORKER_SRC" >&2
  ls -la "$WORKER_SRC" >&2 || true
  exit 1
fi
cp -p "$WORKER_SRC/muse_glimmer_batching_worker" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  [ -f "$WORKER_SRC/$so" ] && cp -p "$WORKER_SRC/$so" "$INSTALLED_DIR/$so" || true
done
sha256sum "$INSTALLED_BIN" "$INSTALLED_DIR/libmuse_dma_stage.so" | tee "$RUN_DIR/worker_sha256.txt"

export LD_LIBRARY_PATH="$INSTALLED_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$OPT_HOME/venv" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | sed -n '1p' || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
for _cuda_dir in /usr/local/cuda-13.2/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda/lib64; do
  [ -d "$_cuda_dir" ] && export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$_cuda_dir"
done
export GLIBC_TUNABLES="glibc.rtld.execstack=2"

launch_arm() {
  local arm="$1" ctx="$2" tree="$3" max_fr="$4" sam_in_tree="$5" sam_dec="$6" sam_min="$7" preempt="$8" coalesce="$9"
  local log_file="$RUN_DIR/serve_${arm}.log"
  local vram_csv="$RUN_DIR/vram_${arm}.csv"
  start_vram_logger "$vram_csv"
  env \
    MUSE_OPT_TREE_VERIFY="$tree" \
    MUSE_OPT_TREE_TEMP=1.0 \
    MUSE_OPT_TREE_MAX_FRONTIER="$max_fr" \
    MUSE_OPT_SAM_IN_TREE="$sam_in_tree" \
    MUSE_OPT_SAM_DECODING="$sam_dec" \
    MUSE_OPT_SAM_SHARED_POOL=1 \
    MUSE_OPT_SAM_TREE_BRANCH=15 \
    MUSE_OPT_SAM_MIN_MATCH="$sam_min" \
    MUSE_OPT_SAM_MAX_PROPOSALS=31 \
    MUSE_OPT_SAM_PREEMPT_LEN="$preempt" \
    MUSE_OPT_COALESCE_TEXT="$coalesce" \
    MUSE_OPT_STEP_TIMING=1 \
    MUSE_OPT_ASYNC_GRAPH_EXEC=1 \
    MUSE_OPT_INPLACE_REWIND=1 \
    MUSE_OPT_PROMPT_LOOKUP=1 \
    MUSE_OPT_LOOKUP_PROPOSALS=15 \
    MUSE_OPT_MAX_PREFILL_CHUNK=4096 \
    MUSE_OPT_MAX_DRAFT_CHUNK=4096 \
    MUSE_OPT_KV_MAX_COLUMNS=2 \
    MUSE_OPT_KV_SINGLE_COL=1 \
    MUSE_OPT_KV_SINGLE_COL_PAD=1 \
    MUSE_OPT_MEMPOOL_RELEASE_MB=128 \
    MALLOC_ARENA_MAX=2 \
    "$OPT_PY" "$REPO_ROOT/scripts/serve_muse.py" \
      --model "$MODEL_PATH" \
      --port "$PORT" \
      --dflash \
      --context "$ctx" \
      --concurrency 1 \
      --prefix-cache-entries 0 \
      > "$log_file" 2>&1 &
  SERVER_PID=$!
}

run_core_bench() {
  local arm="$1" reps="$2"
  local out_dir="$RUN_DIR/$arm"
  mkdir -p "$out_dir"
  local mid
  mid=$(wait_ready_and_model "$arm" "$RUN_DIR/serve_${arm}.log" 240)
  warmup_model "$mid" || echo "[optv2] WARNING: $arm warmup failed"
  "$OPT_PY" scripts/bench_muse.py \
    --base-url "http://127.0.0.1:$PORT" --model "$mid" \
    --cases "short_cold,reasoning_cold,med_code" --reps "$reps" --warmup 1 --temperature 0.0 \
    --tag "${arm}_bench" --out "$out_dir/bench_muse.json" || echo "[optv2] WARNING: $arm bench_muse failed"
  "$OPT_PY" scripts/bench_coding_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model "$mid" \
    --tag "${arm}_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
    --out "$out_dir/agent_32k.json" || echo "[optv2] WARNING: $arm agent_32k failed"
}

# 2. Arm 1: tree=64, max_frontier=0, SAM-in-Tree + SAM-31 preempt (len>=8)
echo '[bench] {"step": 20, "stage": "arm1_tree64_sam31_preempt"}'
stop_server
launch_arm "tree64_sam31_preempt" 262144 64 0 1 0 6 8 1
run_core_bench "tree64_sam31_preempt" 2
stop_server

# 3. Arm 2: tree=0 (M=16), linear SAM-31 (min_match=4, max_prop=31)
echo '[bench] {"step": 40, "stage": "arm2_linear16_sam31"}'
launch_arm "linear16_sam31" 262144 0 0 0 1 4 0 1
run_core_bench "linear16_sam31" 2
stop_server

# 4. Arm 3: tree=64, max_frontier=2048, SAM-in-Tree + SAM-31 preempt (len>=8)
echo '[bench] {"step": 60, "stage": "arm3_gated2k_sam31_preempt"}'
launch_arm "gated2k_sam31_preempt" 262144 64 2048 1 0 6 8 1
run_core_bench "gated2k_sam31_preempt" 2
stop_server

# 5. Select winning arm by lowest agent_32k total_wall_s
WINNER=$(RUN_DIR="$RUN_DIR" python3 - <<'PY'
import json, os, pathlib
rd = pathlib.Path(os.environ["RUN_DIR"])
best = None
for arm in ("tree64_sam31_preempt", "linear16_sam31", "gated2k_sam31_preempt"):
    p = rd / arm / "agent_32k.json"
    if p.exists():
        w = (json.loads(p.read_text()).get("summary") or {}).get("total_wall_s")
        if isinstance(w, (int, float)) and (best is None or w < best[0]):
            best = (w, arm)
print(best[1] if best else "linear16_sam31")
PY
)
echo "[optv2] Winning arm (by agent_32k wall_s): $WINNER"
echo "$WINNER" > "$RUN_DIR/winner_arm.txt"

winner_flags() {
  case "$1" in
    tree64_sam31_preempt)  echo "64 0 1 0 6 8" ;;
    linear16_sam31)        echo "0 0 0 1 4 0" ;;
    gated2k_sam31_preempt) echo "64 2048 1 0 6 8" ;;
  esac
}
read -r W_TREE W_FR W_SIT W_SD W_MIN W_PRE <<< "$(winner_flags "$WINNER")"

# 6. Coalesce A/B sanity check on winning arm (COALESCE=0 vs 1 + parity)
echo '[bench] {"step": 72, "stage": "coalesce0_ab"}'
launch_arm "winner_coalesce0" 262144 "$W_TREE" "$W_FR" "$W_SIT" "$W_SD" "$W_MIN" "$W_PRE" 0
run_core_bench "winner_coalesce0" 1
stop_server

# 7. Long-context (128K, 240K) on winning arm at chunk=4096
echo '[bench] {"step": 82, "stage": "winner_longctx_256k"}'
launch_arm "winner_256k" 262144 "$W_TREE" "$W_FR" "$W_SIT" "$W_SD" "$W_MIN" "$W_PRE" 1
if MID=$(wait_ready_and_model "winner_256k" "$RUN_DIR/serve_winner_256k.log" 240); then
  warmup_model "$MID" || true
  mkdir -p "$RUN_DIR/winner_longctx"
  "$OPT_PY" scripts/bench_256k_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model "$MID" --use-sessions \
    --tiers "128k,240k" --tokenizer "$TOK_DIR" \
    --max-tokens 256 --reasoning-effort low --timeout 1200 \
    --out "$RUN_DIR/winner_longctx/longctx_256k.json" || echo "[optv2] WARNING: longctx_256k failed"
fi
stop_server

# 8. Long-context (480K) on winning arm at chunk=4096
echo '[bench] {"step": 92, "stage": "winner_longctx_480k"}'
launch_arm "winner_480k" 524288 "$W_TREE" "$W_FR" "$W_SIT" "$W_SD" "$W_MIN" "$W_PRE" 1
if MID=$(wait_ready_and_model "winner_480k" "$RUN_DIR/serve_winner_480k.log" 240); then
  warmup_model "$MID" || true
  mkdir -p "$RUN_DIR/winner_longctx"
  "$OPT_PY" scripts/bench_256k_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model "$MID" --use-sessions \
    --tiers "480k" --tokenizer "$TOK_DIR" \
    --max-tokens 256 --reasoning-effort low --timeout 1500 \
    --out "$RUN_DIR/winner_longctx/longctx_480k.json" || echo "[optv2] WARNING: longctx_480k failed"
fi
stop_server

# 9. Summary JSON
echo '[bench] {"step": 98, "stage": "summarize"}'
RUN_DIR="$RUN_DIR" python3 - <<'PY'
import csv, json, os, pathlib, re
rd = pathlib.Path(os.environ["RUN_DIR"])

def peak_vram(name):
    cp = rd / f"vram_{name}.csv"
    if not cp.exists():
        return None
    mx = 0.0
    with cp.open() as f:
        for row in csv.DictReader(f):
            try:
                mx = max(mx, float(row.get("mem_used_mib") or 0))
            except ValueError:
                pass
    return mx or None

def timing_summary(name):
    lp = rd / f"serve_{name}.log"
    if not lp.exists():
        return None
    lines = []
    for line in lp.read_text(errors="replace").splitlines():
        if "[muse-opt C18] timing summary" in line or "[muse-opt C16] sam_in_tree summary" in line or "[muse-opt C14] sam_decoding summary" in line:
            lines.append(line.strip())
    return lines

winner = (rd / "winner_arm.txt").read_text().strip() if (rd / "winner_arm.txt").exists() else None
out = {
    "env": (rd / "env_info.txt").read_text().strip() if (rd / "env_info.txt").exists() else "",
    "worker_sha256": (rd / "worker_sha256.txt").read_text().strip() if (rd / "worker_sha256.txt").exists() else "",
    "winner_arm": winner,
    "arms": {},
    "winner_longctx": {},
}

for arm in ("tree64_sam31_preempt", "linear16_sam31", "gated2k_sam31_preempt", "winner_coalesce0"):
    ad = rd / arm
    rec = {
        "peak_vram_mib": peak_vram(arm),
        "bench_muse": None,
        "agent_32k": None,
        "agent_32k_sha256s": None,
        "log_summaries": timing_summary(arm),
    }
    bm = ad / "bench_muse.json"
    if bm.exists():
        d = json.loads(bm.read_text())
        rec["bench_muse"] = {
            cn: {
                "decode_tok_s": (cv.get("runs") or [{}])[0].get("decode_tok_s"),
                "steady_decode_tok_s": (cv.get("runs") or [{}])[0].get("steady_decode_tok_s"),
                "ttft_ms": (cv.get("runs") or [{}])[0].get("ttft_ms"),
                "itl_p50_ms": (cv.get("runs") or [{}])[0].get("itl_p50_ms"),
                "vstep_ms": (cv.get("runs") or [{}])[0].get("verify_step_ms_p50"),
                "acc": (cv.get("runs") or [{}])[0].get("est_accepted_per_step"),
            }
            for cn, cv in (d.get("results") or {}).items()
        }
    ag = ad / "agent_32k.json"
    if ag.exists():
        agd = json.loads(ag.read_text())
        rec["agent_32k"] = agd.get("summary")
        rec["agent_32k_sha256s"] = [t.get("output_sha256") for t in (agd.get("turns") or [])]
        rec["agent_32k_turns"] = [
            {
                "turn": t.get("turn"),
                "kind": t.get("kind"),
                "ttft_ms": t.get("ttft_ms"),
                "decode_tok_s": t.get("decode_tok_s"),
                "vstep_ms": t.get("verify_step_ms_p50"),
                "acc": t.get("est_accepted_per_step"),
                "itl_p50_ms": t.get("itl_p50_ms"),
            }
            for t in (agd.get("turns") or [])
        ]
    out["arms"][arm] = rec

# Coalesce parity check
if winner and winner in out["arms"] and out["arms"]["winner_coalesce0"]["agent_32k_sha256s"]:
    a = out["arms"][winner]["agent_32k_sha256s"]
    b = out["arms"]["winner_coalesce0"]["agent_32k_sha256s"]
    out["coalesce_parity_exact"] = (a == b)

for fn, key, vname in (("longctx_256k.json", "longctx_256k", "winner_256k"), ("longctx_480k.json", "longctx_480k", "winner_480k")):
    fp = rd / "winner_longctx" / fn
    if fp.exists():
        d = json.loads(fp.read_text())
        out["winner_longctx"][key] = {
            "peak_vram_mib": peak_vram(vname),
            "tiers": {
                tier: {
                    "hits": sum(t.get("needle_hits", 0) for t in (td.get("turns") or [])),
                    "total": sum(t.get("needle_total", 0) for t in (td.get("turns") or [])),
                    "cold_ttft_s": (td.get("turns") or [{}])[0].get("ttft_s"),
                    "cold_prefill_tok_s": (td.get("turns") or [{}])[0].get("prefill_tok_s"),
                    "decode_tok_s": [t.get("decode_tok_s") for t in (td.get("turns") or [])],
                    "cached_ttft_s": [t.get("ttft_s") for t in (td.get("turns") or [])[1:]],
                }
                for tier, td in (d.get("results") or {}).items()
            },
        }

(rd / "comparison_summary.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2)[:5000], flush=True)
PY
