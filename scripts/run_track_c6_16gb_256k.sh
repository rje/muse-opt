#!/usr/bin/env bash
# Track C6 (16 GB consumer GPU, PCIe Gen5 x16, workers/c6 — 256K coding-agent validation):
#   Validates C6's draft fresh_context clamp (fixes the 832 MiB draft prefill scratch spike
#   and ~10 s C3 managed-fallback stalls seen in exp-16gb-c5-v2) and sweeps 32K -> 64K -> 128K -> 240K
#   with a strictly append-only 3-turn coding-agent + needle-retrieval benchmark.
#
#   Configs (same host, --context 327680 --concurrency 1 --prefix-cache-entries 1):
#     - c6a_mlp_40_51_ch512:  layers.40..51.mlp., reserve=2800, prefill_chunk=512,  draft_chunk=512
#     - c6b_mlp_40_51_ch1024: layers.40..51.mlp., reserve=2800, prefill_chunk=1024, draft_chunk=512
#     - c6c_mlp_36_51_ch1024: layers.36..51.mlp., reserve=2800, prefill_chunk=1024, draft_chunk=512
#   Bonus 30s smoke test: boot winner with --context 524288 and verify HTTP 200 on a short prompt.
#
# Usage:
#   bash scripts/run_track_c6_16gb_256k.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-16gb-c6-256k}"
PORT="${MUSE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"

COMMON_SERVE_FLAGS=(--context 327680 --concurrency 1 --prefix-cache-entries 1)

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/agent"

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
  } > "$RUN_DIR/env_info.txt" 2>&1
  cat "$RUN_DIR/env_info.txt"
fi

if [ ! -f "$RUN_DIR/pcie_bw_check.txt" ]; then
  echo '[bench] {"step": 5, "stage": "pcie_bw_check"}'
  python - <<'PY' > "$RUN_DIR/pcie_bw_check.txt" 2>&1 || echo "pcie_bw_check failed" >> "$RUN_DIR/pcie_bw_check.txt"
import time, torch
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

# Deploy prebuilt workers/c6
PREBUILT_CAND="${PREBUILT_WORKER:-${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker}"
if [ ! -f "$PREBUILT_CAND" ]; then
  echo "[c6_256k] ERROR: prebuilt worker not found at $PREBUILT_CAND" >&2
  exit 1
fi
chmod +x "$PREBUILT_CAND"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
[ -f "$PREBUILT_DIR/executorch_c6.patch" ] && cp -p "$PREBUILT_DIR/executorch_c6.patch" "$RUN_DIR/" || true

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
ldd "$INSTALLED_BIN" > "$RUN_DIR/worker_c6_ldd.txt" 2>&1 || true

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
      echo "[c6_256k] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[c6_256k] server ready in ${i}s"
      return 0
    fi
    sleep 1
  done
  return 1
}

launch_c6() {
  local log_file="$1"
  local hm_pat="$2"
  local reserve_mb="$3"
  local prefill_chunk="$4"
  local draft_chunk="$5"
  local ctx="${6:-327680}"
  MUSE_OPT_MAX_PREFILL_CHUNK="$prefill_chunk" \
  MUSE_OPT_MAX_DRAFT_CHUNK="$draft_chunk" \
  MUSE_OPT_HOST_MAPPED_PATTERNS="$hm_pat" \
  MUSE_OPT_VRAM_RESERVE_MB="$reserve_mb" \
  MUSE_OPT_KEEP_VRAM_PATTERNS="draft." \
  MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
  MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
  MUSE_OPT_KV_GROW_STEP_MB=64 \
  MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
  MUSE_OPT_KV_MANAGED_FALLBACK=1 \
    start_server "$log_file" --dflash --context "$ctx" --concurrency 1 --prefix-cache-entries 1
}

PAT_MLP_40_51="embed_tokens,lm_head,layers.40.mlp.,layers.41.mlp.,layers.42.mlp.,layers.43.mlp.,layers.44.mlp.,layers.45.mlp.,layers.46.mlp.,layers.47.mlp.,layers.48.mlp.,layers.49.mlp.,layers.50.mlp.,layers.51.mlp."
PAT_MLP_36_51="embed_tokens,lm_head,layers.36.mlp.,layers.37.mlp.,layers.38.mlp.,layers.39.mlp.,layers.40.mlp.,layers.41.mlp.,layers.42.mlp.,layers.43.mlp.,layers.44.mlp.,layers.45.mlp.,layers.46.mlp.,layers.47.mlp.,layers.48.mlp.,layers.49.mlp.,layers.50.mlp.,layers.51.mlp."

# --- Config A: c6a_mlp_40_51_ch512 (direct apples-to-apples vs c5c 16k + full 32K..240K ladder) ---
echo '[bench] {"step": 15, "stage": "c6a_mlp_40_51_ch512_start"}'
if launch_c6 "$RUN_DIR/serve_c6a_mlp_40_51_ch512.log" "$PAT_MLP_40_51" 2800 512 512; then
  grep -E "clamped prefill chunk|clamped draft fresh_context|host-mapped" "$RUN_DIR/serve_c6a_mlp_40_51_ch512.log" | head -n 10 || true
  "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-c6a-warm" --model glimmer_1_5 \
    --base-url "http://127.0.0.1:$PORT" --source builtin --cases "short_cold" \
    --reps 1 --max-tokens 64 --temperature 0.0 --out "$RUN_DIR/profiles/c6a_warm.json" || true
  if [ ! -f "$RUN_DIR/bench_c6a_greedy.json" ]; then
    "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-c6a-greedy" --model glimmer_1_5 \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold,reasoning_cold,med_code" \
      --reps 2 --max-tokens 512 --temperature 0.0 \
      --out "$RUN_DIR/bench_c6a_greedy.json" || true
  fi
  if [ ! -f "$RUN_DIR/bench_c6a_16k.json" ]; then
    "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-c6a-16k" --model glimmer_1_5 \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "long_ctx_16k" \
      --reps 2 --max-tokens 256 --temperature 0.0 \
      --out "$RUN_DIR/bench_c6a_16k.json" || true
  fi
  if [ ! -f "$RUN_DIR/bench_c6a_32k.json" ]; then
    "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-c6a-32k" --model glimmer_1_5 \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "long_ctx_32k" \
      --reps 2 --max-tokens 256 --temperature 0.0 \
      --out "$RUN_DIR/bench_c6a_32k.json" || true
  fi
  echo '[bench] {"step": 30, "stage": "c6a_agent_256k"}'
  if [ ! -f "$RUN_DIR/agent/c6a_mlp_40_51_ch512.json" ]; then
    "$MUSE_PY" scripts/bench_256k_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --tiers "32k,64k,128k,240k" --tokenizer "$TOK_DIR" \
      --max-tokens 256 --reasoning-effort low --timeout 600 \
      --out "$RUN_DIR/agent/c6a_mlp_40_51_ch512.json" || true
  fi
  stop_server
fi

# --- Config B: c6b_mlp_40_51_ch1024 ---
echo '[bench] {"step": 50, "stage": "c6b_mlp_40_51_ch1024_start"}'
if launch_c6 "$RUN_DIR/serve_c6b_mlp_40_51_ch1024.log" "$PAT_MLP_40_51" 2800 1024 512; then
  grep -E "clamped prefill chunk|clamped draft fresh_context|host-mapped" "$RUN_DIR/serve_c6b_mlp_40_51_ch1024.log" | head -n 10 || true
  if [ ! -f "$RUN_DIR/bench_c6b_16k.json" ]; then
    "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-c6b-16k" --model glimmer_1_5 \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "long_ctx_16k" \
      --reps 2 --max-tokens 256 --temperature 0.0 \
      --out "$RUN_DIR/bench_c6b_16k.json" || true
  fi
  echo '[bench] {"step": 60, "stage": "c6b_agent_256k"}'
  if [ ! -f "$RUN_DIR/agent/c6b_mlp_40_51_ch1024.json" ]; then
    "$MUSE_PY" scripts/bench_256k_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --tiers "64k,128k,240k" --tokenizer "$TOK_DIR" \
      --max-tokens 256 --reasoning-effort low --timeout 600 \
      --out "$RUN_DIR/agent/c6b_mlp_40_51_ch1024.json" || true
  fi
  stop_server
fi

# --- Config C: c6c_mlp_36_51_ch1024 (16 trailing MLPs offloaded for maximum 256K VRAM headroom) ---
echo '[bench] {"step": 72, "stage": "c6c_mlp_36_51_ch1024_start"}'
if launch_c6 "$RUN_DIR/serve_c6c_mlp_36_51_ch1024.log" "$PAT_MLP_36_51" 2800 1024 512; then
  grep -E "clamped prefill chunk|clamped draft fresh_context|host-mapped" "$RUN_DIR/serve_c6c_mlp_36_51_ch1024.log" | head -n 10 || true
  if [ ! -f "$RUN_DIR/bench_c6c_short.json" ]; then
    "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-c6c-short" --model glimmer_1_5 \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "short_cold" \
      --reps 2 --max-tokens 512 --temperature 0.0 \
      --out "$RUN_DIR/bench_c6c_short.json" || true
  fi
  echo '[bench] {"step": 80, "stage": "c6c_agent_256k"}'
  if [ ! -f "$RUN_DIR/agent/c6c_mlp_36_51_ch1024.json" ]; then
    "$MUSE_PY" scripts/bench_256k_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
      --tiers "128k,240k" --tokenizer "$TOK_DIR" \
      --max-tokens 256 --reasoning-effort low --timeout 600 \
      --out "$RUN_DIR/agent/c6c_mlp_36_51_ch1024.json" || true
  fi
  stop_server
fi

# --- Pick winning config (passed 240k cleanly, fastest cold 240k TTFT) ---
WINNER=$(RUN_DIR="$RUN_DIR" python - <<'PY'
import json, os
from pathlib import Path
rd = Path(os.environ["RUN_DIR"])
cands = []
for cfg in ("c6a_mlp_40_51_ch512", "c6b_mlp_40_51_ch1024", "c6c_mlp_36_51_ch1024"):
    p = rd / "agent" / f"{cfg}.json"
    if not p.exists():
        continue
    d = json.loads(p.read_text())
    r240 = d.get("results", {}).get("240k", {})
    if "error" in r240 or not r240.get("turns"):
        continue
    t1 = r240["turns"][0]
    if "error" in t1 or t1.get("ttft_s") is None:
        continue
    cands.append((t1["ttft_s"], cfg))
cands.sort()
print(cands[0][1] if cands else "c6a_mlp_40_51_ch512")
PY
)
echo "[c6_256k] selected winner: $WINNER"
case "$WINNER" in
  c6a_mlp_40_51_ch512)  W_PAT="$PAT_MLP_40_51"; W_PRE=512;  W_DRF=512 ;;
  c6b_mlp_40_51_ch1024) W_PAT="$PAT_MLP_40_51"; W_PRE=1024; W_DRF=512 ;;
  c6c_mlp_36_51_ch1024) W_PAT="$PAT_MLP_36_51"; W_PRE=1024; W_DRF=512 ;;
  *)                    W_PAT="$PAT_MLP_40_51"; W_PRE=512;  W_DRF=512 ;;
esac

# --- Bonus 30s 512K boot smoke test ---
echo '[bench] {"step": 90, "stage": "smoke_512k"}'
SMOKE_OK=0
if launch_c6 "$RUN_DIR/serve_smoke_512k.log" "$W_PAT" 2800 "$W_PRE" "$W_DRF" 524288; then
  HTTP_CODE=$(curl -sS -o "$RUN_DIR/smoke_512k_resp.json" -w "%{http_code}" \
    -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"glimmer_1_5","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":16,"temperature":0.0}' \
    --max-time 60 || echo "000")
  echo "[c6_256k] 512K smoke HTTP status: $HTTP_CODE"
  [ "$HTTP_CODE" = "200" ] && SMOKE_OK=1
  stop_server
fi

echo '[bench] {"step": 95, "stage": "c6_summarize"}'
RUN_DIR="$RUN_DIR" TAG="$TAG" WINNER="$WINNER" SMOKE_OK="$SMOKE_OK" python - <<'PY'
import json, os, re
from pathlib import Path

rd = Path(os.environ["RUN_DIR"])
out = {
    "tag": os.environ["TAG"],
    "winner": os.environ["WINNER"],
    "smoke_512k_ok": os.environ["SMOKE_OK"] == "1",
    "configs": {},
}

cfg_meta = [
    ("c6a_mlp_40_51_ch512", ["c6a_greedy", "c6a_16k", "c6a_32k"]),
    ("c6b_mlp_40_51_ch1024", ["c6b_16k"]),
    ("c6c_mlp_36_51_ch1024", ["c6c_short"]),
]

for cfg, bench_keys in cfg_meta:
    entry = {"workloads": {}}
    for bk in bench_keys:
        p = rd / f"bench_{bk}.json"
        if p.exists():
            d = json.loads(p.read_text())
            pk = d.get("peak_vram_mib")
            for k, r in d.get("results", {}).items():
                if "error" in r:
                    entry["workloads"][k] = {"error": r["error"], "peak_vram_mib": pk}
                else:
                    entry["workloads"][k] = {
                        "tok_s": r.get("decode_tok_s_p50"),
                        "steady": r.get("steady_decode_tok_s_p50"),
                        "vstep_ms": r.get("verify_step_ms_p50"),
                        "acc": r.get("est_accepted_per_step_p50"),
                        "ttft_ms": r.get("ttft_p50_ms"),
                        "peak_vram_mib": pk,
                    }
    ap = rd / "agent" / f"{cfg}.json"
    if ap.exists():
        entry["agent"] = json.loads(ap.read_text()).get("results", {})
    lp = rd / f"serve_{cfg}.log"
    if lp.exists():
        txt = lp.read_text(errors="replace")
        hm = re.findall(r"\[muse-opt C2\].*host-mapped '([^']+)' \(([0-9.]+) MiB", txt)
        entry["prefill_chunk_clamped"] = re.findall(r"\[muse-opt C5\] clamped prefill chunk (\d+ -> \d+)", txt)
        entry["draft_chunk_clamped"] = re.findall(r"\[muse-opt C6\] clamped draft fresh_context (\d+ -> \d+)", txt)
        entry["host_mapped_count"] = len(hm)
        entry["host_mapped_mib"] = round(sum(float(m) for _, m in hm), 2)
        entry["draft_spilled"] = sum(1 for n, _ in hm if n.startswith("draft."))
        entry["tiny_spilled_lt1mib"] = sum(1 for _, m in hm if float(m) < 1.0)
        entry["kv_growth_events"] = len(re.findall(r"offgraph_kv: grew ", txt))
        entry["kv_clamp_events"] = len(re.findall(r"offgraph_kv: clamping ", txt))
        entry["kv_managed_fallback_events"] = len(re.findall(r"\[muse-opt C5\] offgraph_kv managed fallback", txt))
        entry["alloc_managed_fallback_events"] = len(re.findall(r"\[muse-opt C3\] allocate_async managed fallback", txt))
        entry["oom_events"] = len(re.findall(r"out of memory", txt, re.I))
    out["configs"][cfg] = entry

(rd / "bench.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2)[:4000])
PY
echo '[bench] {"step": 100, "stage": "done"}'
