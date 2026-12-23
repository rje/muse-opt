#!/usr/bin/env bash
# Vast RTX 5080 (16 GB, SM120, PCIe Gen5 x16) real long-context sweep:
#   128K -> 240K (256K) -> 480K (512K) stress, needle-retrieval accuracy, and throughput
#   comparing workers/c13 + glimmer15-f2-tree-sm120-v1 (tree=64 vs tree=0).
#
# Usage:
#   bash scripts/run_exp_5080_tree_longctx.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-5080-tree-longctx}"
PORT="${MUSE_PORT:-8000}"
DATA_DIR="${DATA:-/workspace/data}"

MUSE_VENV="/opt/venvs/muse"
MUSE_PY="$MUSE_VENV/bin/python"

mkdir -p "$RUN_DIR/agent"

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
    df -h || true
  } > "$RUN_DIR/env_info.txt" 2>&1
  cat "$RUN_DIR/env_info.txt"
fi

if [ ! -f "$RUN_DIR/pcie_bw_check.txt" ]; then
  echo '[bench] {"step": 5, "stage": "pcie_bw_check"}'
  "$MUSE_PY" - <<'PY' > "$RUN_DIR/pcie_bw_check.txt" 2>&1 || echo "pcie_bw_check failed" >> "$RUN_DIR/pcie_bw_check.txt"
import time, torch
print("GPU:", torch.cuda.get_device_name(0))
print("Pinned PCIe H2D/D2H (GB/s):")
for mb in (1, 16, 64, 256, 512):
    n = (mb * 1024 * 1024) // 4
    h = torch.empty(n, dtype=torch.float32, pin_memory=True)
    d = torch.empty(n, dtype=torch.float32, device="cuda")
    iters = 30 if mb <= 64 else 10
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

# Verify model artifact downloaded from B2 (glimmer15-f2-tree-sm120-v1).
MODEL_PATH="$DATA_DIR/model/model.pte"
if [ ! -f "$MODEL_PATH" ]; then
  echo "[longctx] ERROR: model.pte not found at $MODEL_PATH" >&2
  ls -la "$DATA_DIR" "$DATA_DIR/model" 2>&1 || true
  exit 1
fi
ls -lh "$DATA_DIR/model"

# Deploy prebuilt workers/c13 into /opt/venvs/muse.
PREBUILT_CAND="${PREBUILT_WORKER:-$DATA_DIR/worker/muse_glimmer_batching_worker}"
if [ ! -f "$PREBUILT_CAND" ]; then
  echo "[longctx] ERROR: prebuilt worker not found at $PREBUILT_CAND" >&2
  exit 1
fi
chmod +x "$PREBUILT_CAND"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
[ -f "$PREBUILT_DIR/executorch_c13.patch" ] && cp -p "$PREBUILT_DIR/executorch_c13.patch" "$RUN_DIR/" || true

TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
cp -p "$PREBUILT_CAND" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  [ -f "$PREBUILT_DIR/$so" ] && cp -p "$PREBUILT_DIR/$so" "$WORKER_DIR/$so" || true
done
export LD_LIBRARY_PATH="$WORKER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$MUSE_VENV" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | head -n1 || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
if ldd "$INSTALLED_BIN" 2>&1 | grep -q "libcudart.so.13 => not found"; then
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
  [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
fi
ldd "$INSTALLED_BIN" > "$RUN_DIR/worker_c13_ldd.txt" 2>&1 || true
sha256sum "$INSTALLED_BIN" "$WORKER_DIR/libmuse_dma_stage.so" > "$RUN_DIR/worker_sha256.txt" 2>&1 || true
cat "$RUN_DIR/worker_sha256.txt" || true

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
  sleep 2
}
trap stop_server EXIT INT TERM

launch_cfg() {
  local name="$1"
  local ctx="$2"
  local tree_verify="$3"
  local tree_temp="$4"
  local hm_pat="$5"
  local dma_slot_mb="$6"
  local reserve_mb="$7"
  local log_file="$RUN_DIR/serve_${name}.log"

  stop_server
  local tree_env=("MUSE_OPT_TREE_VERIFY=$tree_verify")
  if [ -n "$tree_temp" ]; then
    tree_env+=("MUSE_OPT_TREE_TEMP=$tree_temp")
  fi
  env \
    GLIBC_TUNABLES="glibc.rtld.execstack=2" \
    LD_PRELOAD="$WORKER_DIR/libmuse_dma_stage.so" \
    MUSE_OPT_DMA_STAGE=1 \
    MUSE_OPT_DMA_STAGE_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_GRAPH=1 \
    MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_EARLY_FORK=1 \
    MUSE_OPT_DMA_STAGE_SLOT_MB="$dma_slot_mb" \
    MUSE_OPT_DMA_STAGE_RING_SLOTS=2 \
    "${tree_env[@]}" \
    MUSE_OPT_ASYNC_GRAPH_EXEC=1 \
    MUSE_OPT_INPLACE_REWIND=1 \
    MUSE_OPT_PROMPT_LOOKUP=1 \
    MUSE_OPT_LOOKUP_PROPOSALS=15 \
    MUSE_OPT_MAX_PREFILL_CHUNK=512 \
    MUSE_OPT_MAX_DRAFT_CHUNK=512 \
    MUSE_OPT_HOST_MAPPED_PATTERNS="$hm_pat" \
    MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
    MUSE_OPT_MANAGED_PATTERNS="embed_tokens" \
    MUSE_OPT_MANAGED_HOST_PREFERRED=1 \
    MUSE_OPT_KEEP_VRAM_PATTERNS="draft." \
    MUSE_OPT_VRAM_RESERVE_MB="$reserve_mb" \
    MUSE_OPT_KV_MAX_COLUMNS=2 \
    MUSE_OPT_KV_SINGLE_COL=1 \
    MUSE_OPT_KV_SINGLE_COL_PAD=1 \
    MUSE_OPT_MEMPOOL_RELEASE_MB=128 \
    MALLOC_ARENA_MAX=2 \
    MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
    MUSE_OPT_KV_GROW_STEP_MB=256 \
    MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
    MUSE_OPT_KV_MANAGED_FALLBACK=1 \
    "$MUSE_PY" scripts/serve_muse.py \
      --model "$MODEL_PATH" \
      --port "$PORT" \
      --dflash \
      --context "$ctx" \
      --concurrency 1 \
      --prefix-cache-entries 0 \
      > "$log_file" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 180); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[longctx] ERROR: server ($name) exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      local idle_vram
      idle_vram=$(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader 2>/dev/null || echo "unknown")
      echo "$idle_vram" > "$RUN_DIR/idle_vram_${name}.txt"
      echo "[longctx] $name ready in ${i}s (idle VRAM: $idle_vram)"
      return 0
    fi
    sleep 1
  done
  echo "[longctx] ERROR: server ($name) timed out waiting for /v1/models" >&2
  return 1
}

run_case() {
  local step="$1"
  local name="$2"
  local ctx="$3"
  local tree_verify="$4"
  local tree_temp="$5"
  local hm_pat="$6"
  local dma_slot_mb="$7"
  local reserve_mb="$8"
  local tiers="$9"
  local timeout="${10}"
  local out_json="$RUN_DIR/agent/${name}.json"

  if [ -f "$out_json" ]; then
    echo "[longctx] skipping $name (already has $out_json)"
    return 0
  fi

  echo "[bench] {\"step\": ${step}, \"stage\": \"${name}_start\"}"
  if launch_cfg "$name" "$ctx" "$tree_verify" "$tree_temp" "$hm_pat" "$dma_slot_mb" "$reserve_mb"; then
    "$MUSE_PY" scripts/bench_256k_agent.py \
      --base-url "http://127.0.0.1:$PORT" \
      --model glimmer_1_5 \
      --use-sessions \
      --tiers "$tiers" \
      --tokenizer "$TOK_DIR" \
      --max-tokens 256 \
      --reasoning-effort low \
      --timeout "$timeout" \
      --out "$out_json" || echo "[longctx] WARNING: bench_256k_agent returned nonzero for $name"
    stop_server
  else
    echo "{\"error\": \"server_launch_failed\"}" > "$out_json"
    stop_server
  fi
}

# Exact spaced patterns matching scripts/serve_local_5080.sh
F2_HM_D40="layers.1.mlp.down_proj.,layers.2.mlp.down_proj.,layers.4.mlp.down_proj.,layers.5.mlp.down_proj.,layers.6.mlp.down_proj.,layers.7.mlp.down_proj.,layers.9.mlp.down_proj.,layers.10.mlp.down_proj.,layers.11.mlp.down_proj.,layers.12.mlp.down_proj.,layers.14.mlp.down_proj.,layers.15.mlp.down_proj.,layers.16.mlp.down_proj.,layers.17.mlp.down_proj.,layers.19.mlp.down_proj.,layers.20.mlp.down_proj.,layers.21.mlp.down_proj.,layers.22.mlp.down_proj.,layers.24.mlp.down_proj.,layers.25.mlp.down_proj.,layers.26.mlp.down_proj.,layers.27.mlp.down_proj.,layers.29.mlp.down_proj.,layers.30.mlp.down_proj.,layers.31.mlp.down_proj.,layers.32.mlp.down_proj.,layers.34.mlp.down_proj.,layers.35.mlp.down_proj.,layers.36.mlp.down_proj.,layers.37.mlp.down_proj.,layers.39.mlp.down_proj.,layers.40.mlp.down_proj.,layers.41.mlp.down_proj.,layers.42.mlp.down_proj.,layers.44.mlp.down_proj.,layers.45.mlp.down_proj.,layers.46.mlp.down_proj.,layers.47.mlp.down_proj.,layers.49.mlp.down_proj.,layers.50.mlp.down_proj."
F2_HM_D44="layers.1.mlp.down_proj.,layers.2.mlp.down_proj.,layers.3.mlp.down_proj.,layers.4.mlp.down_proj.,layers.6.mlp.down_proj.,layers.7.mlp.down_proj.,layers.8.mlp.down_proj.,layers.9.mlp.down_proj.,layers.10.mlp.down_proj.,layers.11.mlp.down_proj.,layers.12.mlp.down_proj.,layers.14.mlp.down_proj.,layers.15.mlp.down_proj.,layers.16.mlp.down_proj.,layers.17.mlp.down_proj.,layers.18.mlp.down_proj.,layers.19.mlp.down_proj.,layers.20.mlp.down_proj.,layers.22.mlp.down_proj.,layers.23.mlp.down_proj.,layers.24.mlp.down_proj.,layers.25.mlp.down_proj.,layers.26.mlp.down_proj.,layers.27.mlp.down_proj.,layers.28.mlp.down_proj.,layers.29.mlp.down_proj.,layers.31.mlp.down_proj.,layers.32.mlp.down_proj.,layers.33.mlp.down_proj.,layers.34.mlp.down_proj.,layers.35.mlp.down_proj.,layers.36.mlp.down_proj.,layers.37.mlp.down_proj.,layers.39.mlp.down_proj.,layers.40.mlp.down_proj.,layers.41.mlp.down_proj.,layers.42.mlp.down_proj.,layers.43.mlp.down_proj.,layers.44.mlp.down_proj.,layers.45.mlp.down_proj.,layers.47.mlp.down_proj.,layers.48.mlp.down_proj.,layers.49.mlp.down_proj.,layers.50.mlp.down_proj."
PAT_D52="$(python3 -c 'print(",".join(f"layers.{i}.mlp.down_proj." for i in range(52)))')"
PAT_18MLP="layers.2.mlp.,layers.5.mlp.,layers.8.mlp.,layers.11.mlp.,layers.14.mlp.,layers.17.mlp.,layers.20.mlp.,layers.23.mlp.,layers.26.mlp.,layers.29.mlp.,layers.32.mlp.,layers.35.mlp.,layers.38.mlp.,layers.41.mlp.,layers.44.mlp.,layers.47.mlp.,layers.49.mlp.,layers.51.mlp."

run_case 15 "bal_d44_tree64"        327680 "64" "1.0" "$F2_HM_D44" 76  1200 "128k,240k" 900
run_case 32 "bal_d40_tree0"         327680 "0"  ""    "$F2_HM_D40" 76  1200 "128k,240k" 900
run_case 48 "long256k_d52_tree64"   327680 "64" "1.0" "$PAT_D52"   76  1200 "128k,240k" 900
run_case 65 "deep512k_18mlp_tree64" 524288 "64" "1.0" "$PAT_18MLP" 144 2400 "240k,480k" 1800
run_case 82 "deep512k_18mlp_tree0"  524288 "0"  ""    "$PAT_18MLP" 144 2400 "240k,480k" 1800

echo '[bench] {"step": 95, "stage": "summarize"}'
RUN_DIR="$RUN_DIR" TAG="$TAG" python3 - <<'PY'
import json, os, re
from pathlib import Path

rd = Path(os.environ["RUN_DIR"])
cfgs = [
    "bal_d44_tree64",
    "bal_d40_tree0",
    "long256k_d52_tree64",
    "deep512k_18mlp_tree64",
    "deep512k_18mlp_tree0",
]
summary = {"tag": os.environ["TAG"], "configs": {}}
for name in cfgs:
    entry = {}
    iv = rd / f"idle_vram_{name}.txt"
    if iv.exists():
        entry["idle_vram"] = iv.read_text(errors="replace").strip()
    ap = rd / "agent" / f"{name}.json"
    if ap.exists():
        d = json.loads(ap.read_text())
        if "error" in d and "results" not in d:
            entry["error"] = d["error"]
        else:
            entry["results"] = d.get("results", {})
    lp = rd / f"serve_{name}.log"
    if lp.exists():
        txt = lp.read_text(errors="replace")
        resized = [l for l in txt.splitlines() if "resized columns=" in l]
        entry["kv_managed_fallback_events"] = len(re.findall(r"\[muse-opt C5\] offgraph_kv managed fallback", txt))
        entry["alloc_managed_fallback_events"] = len(re.findall(r"\[muse-opt C3\] allocate_async managed fallback", txt))
        entry["reserve_fallback_events"] = len(re.findall(r"reserve fallback", txt, re.I))
        entry["oom_events"] = len(re.findall(r"out of memory|illegal memory", txt, re.I))
        entry["target_col_promotions"] = sum(1 for l in resized if "allocated_bytes=20971520" not in l)
        entry["total_col_resizes"] = len(resized)
        entry["tree_verify_tail"] = re.findall(r"\[muse-opt C13\] tree_verify .*", txt)[-3:]
        entry["selected_tree_line"] = re.findall(r"\[muse-opt C13\] selected tree verify .*", txt)[:2]
    summary["configs"][name] = entry

(rd / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2)[:6000])
PY
echo '[bench] {"step": 100, "stage": "done"}'
