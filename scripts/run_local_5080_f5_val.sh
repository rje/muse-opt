#!/usr/bin/env bash
# Local RTX 5080 (16 GB, PCIe Gen5 x16) validation of glimmer15-f5-frontier-sm120-v1 + workers/c20 ($0 Vast spend).
# Compares 18mlp vs 16mlp at tree=32 (gate=65536, SAM min=6, preempt=6):
#   - 18mlp: agent_32k + 128K needles (6/6)
#   - 16mlp: agent_32k + 128K needles (6/6) + 240K needles (6/6)
set -euo pipefail

RUN_DIR="${1:-/mnt/data/muse-opt/runs/local-5080/f5-val}"
PORT="${BENCH_PORT:-8000}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MUSE_VENV="/mnt/data/muse-opt/venvs/muse"
MUSE_PY="$MUSE_VENV/bin/python"
MODEL_PATH="/mnt/data/muse-opt/models/glimmer15-f5-frontier-sm120-v1/model.pte"
WORKER_SRC="/mnt/data/muse-opt/artifacts/workers_c20"

mkdir -p "$RUN_DIR/18mlp" "$RUN_DIR/16mlp"

TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
INSTALLED_DIR="$(dirname "$INSTALLED_BIN")"
cp -p "$WORKER_SRC/muse_glimmer_batching_worker" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  [ -f "$WORKER_SRC/$so" ] && cp -p "$WORKER_SRC/$so" "$INSTALLED_DIR/$so" || true
done
DMA_SO="$INSTALLED_DIR/libmuse_dma_stage.so"

export LD_LIBRARY_PATH="$INSTALLED_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$MUSE_VENV" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | sed -n '1p' || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
for _cuda_dir in /usr/local/cuda-13.2/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda/lib64; do
  [ -d "$_cuda_dir" ] && export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$_cuda_dir"
done
export GLIBC_TUNABLES="glibc.rtld.execstack=2"
if [ -z "${HF_HOME:-}" ] && [ -d /mnt/data/muse-opt/cache/hf ]; then
  export HF_HOME="/mnt/data/muse-opt/cache/hf"
fi

PAT_18MLP="layers.2.mlp.,layers.5.mlp.,layers.8.mlp.,layers.11.mlp.,layers.14.mlp.,layers.17.mlp.,layers.20.mlp.,layers.23.mlp.,layers.26.mlp.,layers.29.mlp.,layers.32.mlp.,layers.35.mlp.,layers.38.mlp.,layers.41.mlp.,layers.44.mlp.,layers.47.mlp.,layers.49.mlp.,layers.51.mlp."
PAT_16MLP="layers.2.mlp.,layers.5.mlp.,layers.8.mlp.,layers.11.mlp.,layers.14.mlp.,layers.18.mlp.,layers.21.mlp.,layers.24.mlp.,layers.27.mlp.,layers.30.mlp.,layers.34.mlp.,layers.37.mlp.,layers.40.mlp.,layers.43.mlp.,layers.47.mlp.,layers.50.mlp."

SERVER_PID=""
VRAM_PID=""
cleanup() {
  if [ -n "$VRAM_PID" ] && kill -0 "$VRAM_PID" 2>/dev/null; then
    kill "$VRAM_PID" 2>/dev/null || true
    wait "$VRAM_PID" 2>/dev/null || true
  fi
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  pkill -TERM -x muse_glimmer_batching_worker 2>/dev/null || true
  sleep 2
  SERVER_PID=""
  VRAM_PID=""
}
trap cleanup EXIT INT TERM

wait_ready() {
  local name="$1" log="$2"
  for i in $(seq 1 240); do
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "[5080-f5] ERROR: $name exited early" >&2; tail -n 40 "$log" >&2 || true; return 1; }
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[5080-f5] $name ready in ${i}s" >&2
      return 0
    fi
    sleep 1
  done
  echo "[5080-f5] ERROR: $name timed out" >&2
  return 1
}

warmup() {
  python3 - "$PORT" <<'PY'
import json, sys, urllib.request
url = f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
body = json.dumps({"model": "glimmer_1_5", "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 16, "temperature": 0.0}).encode()
req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=180) as r:
    r.read()
PY
}

launch() {
  local arm="$1" hm="$2" ctx="$3"
  local log="$RUN_DIR/serve_${arm}.log"
  local csv="$RUN_DIR/vram_${arm}.csv"
  (
    echo "ts,mem_used_mib,mem_free_mib"
    while true; do
      nvidia-smi --query-gpu=timestamp,memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null || echo ",,"
      sleep 1
    done
  ) > "$csv" 2>/dev/null &
  VRAM_PID=$!

  env \
    LD_PRELOAD="$DMA_SO" \
    MUSE_OPT_DMA_STAGE=1 \
    MUSE_OPT_DMA_STAGE_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_GRAPH=1 \
    MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_EARLY_FORK=1 \
    MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_SLOT_MB=144 \
    MUSE_OPT_DMA_STAGE_RING_SLOTS=2 \
    MUSE_OPT_TREE_VERIFY=32 \
    MUSE_OPT_TREE_TEMP=1.0 \
    MUSE_OPT_TREE_MAX_FRONTIER=65536 \
    MUSE_OPT_SAM_IN_TREE=1 \
    MUSE_OPT_SAM_DECODING=0 \
    MUSE_OPT_SAM_SHARED_POOL=1 \
    MUSE_OPT_SAM_TREE_BRANCH=15 \
    MUSE_OPT_SAM_MIN_MATCH=6 \
    MUSE_OPT_SAM_MAX_PROPOSALS=31 \
    MUSE_OPT_SAM_PREEMPT_LEN=6 \
    MUSE_OPT_COALESCE_TEXT=1 \
    MUSE_OPT_ASYNC_GRAPH_EXEC=1 \
    MUSE_OPT_INPLACE_REWIND=1 \
    MUSE_OPT_PROMPT_LOOKUP=1 \
    MUSE_OPT_LOOKUP_PROPOSALS=15 \
    MUSE_OPT_MAX_PREFILL_CHUNK=512 \
    MUSE_OPT_MAX_DRAFT_CHUNK=512 \
    MUSE_OPT_HOST_MAPPED_PATTERNS="$hm" \
    MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
    MUSE_OPT_MANAGED_PATTERNS="embed_tokens" \
    MUSE_OPT_MANAGED_HOST_PREFERRED=1 \
    MUSE_OPT_KEEP_VRAM_PATTERNS="draft." \
    MUSE_OPT_VRAM_RESERVE_MB=2400 \
    MUSE_OPT_KV_MAX_COLUMNS=2 \
    MUSE_OPT_KV_SINGLE_COL=1 \
    MUSE_OPT_KV_SINGLE_COL_PAD=1 \
    MUSE_OPT_MEMPOOL_RELEASE_MB=128 \
    MALLOC_ARENA_MAX=2 \
    MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
    MUSE_OPT_KV_GROW_STEP_MB=256 \
    MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
    MUSE_OPT_KV_MANAGED_FALLBACK=1 \
    "$MUSE_PY" "$REPO_ROOT/scripts/serve_muse.py" \
      --model "$MODEL_PATH" --port "$PORT" --dflash --context "$ctx" \
      --concurrency 1 --prefix-cache-entries 0 \
      > "$log" 2>&1 &
  SERVER_PID=$!
}

# --- Arm A: 18mlp (agent_32k + 128K needles) ---
echo "[5080-f5] === Arm A: 18mlp ==="
launch "18mlp" "$PAT_18MLP" 327680
wait_ready "18mlp" "$RUN_DIR/serve_18mlp.log"
warmup
"$MUSE_PY" "$REPO_ROOT/scripts/bench_coding_agent.py" \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --tag "5080_f5_18mlp_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
  --out "$RUN_DIR/18mlp/agent_32k.json"
"$MUSE_PY" "$REPO_ROOT/scripts/bench_256k_agent.py" \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --use-sessions \
  --tiers "128k" --tokenizer "$TOK_DIR" \
  --max-tokens 256 --reasoning-effort low --timeout 900 \
  --out "$RUN_DIR/18mlp/longctx_128k.json"
cleanup

# --- Arm B: 16mlp (agent_32k + 128K + 240K needles) ---
echo "[5080-f5] === Arm B: 16mlp ==="
launch "16mlp" "$PAT_16MLP" 327680
wait_ready "16mlp" "$RUN_DIR/serve_16mlp.log"
warmup
"$MUSE_PY" "$REPO_ROOT/scripts/bench_coding_agent.py" \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
  --tag "5080_f5_16mlp_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
  --out "$RUN_DIR/16mlp/agent_32k.json"
"$MUSE_PY" "$REPO_ROOT/scripts/bench_256k_agent.py" \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --use-sessions \
  --tiers "128k,240k" --tokenizer "$TOK_DIR" \
  --max-tokens 256 --reasoning-effort low --timeout 1200 \
  --out "$RUN_DIR/16mlp/longctx_128k_240k.json"
cleanup

RUN_DIR="$RUN_DIR" python3 - <<'PY'
import csv, json, os, pathlib
rd = pathlib.Path(os.environ["RUN_DIR"])

def peak_vram(name):
    cp = rd / f"vram_{name}.csv"
    if not cp.exists():
        return None
    mx = 0.0
    with cp.open() as f:
        for row in csv.DictReader(f):
            try: mx = max(mx, float(row.get("mem_used_mib") or 0))
            except ValueError: pass
    return mx or None

def fb_counts(name):
    lp = rd / f"serve_{name}.log"
    if not lp.exists():
        return {}
    txt = lp.read_text(errors="replace")
    return {
        "kv_fb": txt.count("managed fallback") if "kv" in txt.lower() else 0,
        "kv_fb_exact": sum(1 for ln in txt.splitlines() if "kv_managed_fallback" in ln.lower() or "kv_fb" in ln.lower() or "kv fallback" in ln.lower() or "falling back to managed" in ln.lower()),
        "alloc_fb": sum(1 for ln in txt.splitlines() if "alloc_managed_fallback" in ln.lower() or "alloc fallback" in ln.lower()),
        "oom": sum(1 for ln in txt.splitlines() if "out of memory" in ln.lower()),
    }

out = {}
for arm, lfile in [("18mlp", "longctx_128k.json"), ("16mlp", "longctx_128k_240k.json")]:
    ad = rd / arm
    rec = {"peak_vram_mib": peak_vram(arm), "fallbacks": fb_counts(arm)}
    ag = ad / "agent_32k.json"
    if ag.exists():
        d = json.loads(ag.read_text())
        rec["agent_32k"] = d.get("summary")
        rec["agent_32k_turns"] = [
            {"turn": t.get("turn"), "kind": t.get("kind"), "decode_tok_s": t.get("decode_tok_s"), "vstep_ms": t.get("verify_step_ms_p50"), "acc": t.get("est_accepted_per_step")}
            for t in (d.get("turns") or [])
        ]
    lc = ad / lfile
    if lc.exists():
        d = json.loads(lc.read_text())
        rec["longctx"] = {
            tier: {
                "hits": sum(t.get("needle_hits", 0) for t in (td.get("turns") or [])),
                "total": sum(t.get("needle_total", 0) for t in (td.get("turns") or [])),
                "cold_ttft_s": (td.get("turns") or [{}])[0].get("ttft_s"),
                "decode_tok_s": [t.get("decode_tok_s") for t in (td.get("turns") or [])],
                "vstep_ms": [t.get("vstep_ms") for t in (td.get("turns") or [])],
            }
            for tier, td in (d.get("results") or {}).items()
        }
    out[arm] = rec
(rd / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
PY
echo "[5080-f5] DONE"
