#!/usr/bin/env bash
# Track C7 (16 GB RTX 5080, PCIe Gen5 x16, workers/c7 — Breakthroughs 1-3 A/B):
#   Tests on the SAME host (--context 327680 --concurrency 1 --prefix-cache-entries 1):
#     - c7a_col3_zerocopy:          layers.40..51.mlp., KV_MAX_COLUMNS=3, NO DMA stage, NO lookup
#     - c7b_dma_interleaved_lookup: INTERLEAVED layers.3,7,11,...,47.mlp.,
#                                   LD_PRELOAD=libmuse_dma_stage.so (MUSE_OPT_DMA_STAGE=1, PREFETCH=1),
#                                   MUSE_OPT_PROMPT_LOOKUP=1, KV_MAX_COLUMNS=3
#       (auto-falls back to MUSE_OPT_DMA_STAGE_GRAPH=0 if graph capture hits an issue)
#   Also runs quick GSM8K (limit=25) parity check on c7b!
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-16gb-c7-turbo}"
PORT="${MUSE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"

mkdir -p "$RUN_DIR/profiles" "$RUN_DIR/agent" "$RUN_DIR/eval"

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

# Deploy prebuilt workers/c7 + libmuse_dma_stage.so
PREBUILT_CAND="${PREBUILT_WORKER:-${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker}"
if [ ! -f "$PREBUILT_CAND" ]; then
  echo "[c7_turbo] ERROR: prebuilt worker not found at $PREBUILT_CAND" >&2
  exit 1
fi
chmod +x "$PREBUILT_CAND"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
[ -f "$PREBUILT_DIR/executorch_c7.patch" ] && cp -p "$PREBUILT_DIR/executorch_c7.patch" "$RUN_DIR/" || true

PULL_OK=0
for attempt in 1 2 3; do
  if HF_HUB_DISABLE_XET=1 "$MUSE_BIN" pull glimmer_1_5; then
    PULL_OK=1
    break
  fi
  echo "[c7_turbo] WARNING: muse-inference pull failed on attempt $attempt; retrying in 10s..." >&2
  sleep 10
done
[ "$PULL_OK" = "1" ] || { echo "[c7_turbo] ERROR: pull failed after 3 attempts" >&2; exit 1; }
TOK_DIR=$("$MUSE_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")
INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
cp -p "$PREBUILT_CAND" "$INSTALLED_BIN"
chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  [ -f "$PREBUILT_DIR/$so" ] && cp -p "$PREBUILT_DIR/$so" "$WORKER_DIR/$so" || true
done
DMA_SO="$WORKER_DIR/libmuse_dma_stage.so"
export LD_LIBRARY_PATH="$WORKER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find /opt/venvs/muse -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | head -n1 || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
if ldd "$INSTALLED_BIN" 2>&1 | grep -q "libcudart.so.13 => not found"; then
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
  [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
fi
ldd "$INSTALLED_BIN" > "$RUN_DIR/worker_c7_ldd.txt" 2>&1 || true
ls -lh "$WORKER_DIR/libmuse_dma_stage.so" >> "$RUN_DIR/worker_c7_ldd.txt" 2>&1 || true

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
      echo "[c7_turbo] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[c7_turbo] server ready in ${i}s"
      return 0
    fi
    sleep 1
  done
  return 1
}

launch_c7() {
  local log_file="$1"
  local hm_pat="$2"
  local use_dma="$3"
  local dma_graph="$4"
  local use_lookup="$5"
  local prefill_chunk="${6:-512}"
  local ctx="${7:-327680}"
  local pc_entries="${8:-1}"

  if [ "$use_dma" = "1" ] && [ -f "$DMA_SO" ]; then
    LD_PRELOAD="$DMA_SO" \
    MUSE_OPT_DMA_STAGE=1 \
    MUSE_OPT_DMA_STAGE_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_GRAPH="$dma_graph" \
    MUSE_OPT_PROMPT_LOOKUP="$use_lookup" \
    MUSE_OPT_KV_MAX_COLUMNS=3 \
    MUSE_OPT_KV_GROW_STEP_MB=256 \
    MUSE_OPT_MAX_PREFILL_CHUNK="$prefill_chunk" \
    MUSE_OPT_MAX_DRAFT_CHUNK=512 \
    MUSE_OPT_HOST_MAPPED_PATTERNS="$hm_pat" \
    MUSE_OPT_VRAM_RESERVE_MB=2800 \
    MUSE_OPT_KEEP_VRAM_PATTERNS="draft." \
    MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
    MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
    MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
    MUSE_OPT_KV_MANAGED_FALLBACK=1 \
      start_server "$log_file" --dflash --context "$ctx" --concurrency 1 --prefix-cache-entries "$pc_entries"
  else
    MUSE_OPT_DMA_STAGE=0 \
    MUSE_OPT_PROMPT_LOOKUP="$use_lookup" \
    MUSE_OPT_KV_MAX_COLUMNS=3 \
    MUSE_OPT_KV_GROW_STEP_MB=256 \
    MUSE_OPT_MAX_PREFILL_CHUNK="$prefill_chunk" \
    MUSE_OPT_MAX_DRAFT_CHUNK=512 \
    MUSE_OPT_HOST_MAPPED_PATTERNS="$hm_pat" \
    MUSE_OPT_VRAM_RESERVE_MB=2800 \
    MUSE_OPT_KEEP_VRAM_PATTERNS="draft." \
    MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
    MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
    MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
    MUSE_OPT_KV_MANAGED_FALLBACK=1 \
      start_server "$log_file" --dflash --context "$ctx" --concurrency 1 --prefix-cache-entries "$pc_entries"
  fi
}

PAT_TRAILING="embed_tokens,lm_head,layers.40.mlp.,layers.41.mlp.,layers.42.mlp.,layers.43.mlp.,layers.44.mlp.,layers.45.mlp.,layers.46.mlp.,layers.47.mlp.,layers.48.mlp.,layers.49.mlp.,layers.50.mlp.,layers.51.mlp."
PAT_INTERLEAVED="embed_tokens,lm_head,layers.3.mlp.,layers.7.mlp.,layers.11.mlp.,layers.15.mlp.,layers.19.mlp.,layers.23.mlp.,layers.27.mlp.,layers.31.mlp.,layers.35.mlp.,layers.39.mlp.,layers.43.mlp.,layers.47.mlp."
PAT_INTERLEAVED_16="embed_tokens,lm_head,layers.2.mlp.,layers.5.mlp.,layers.8.mlp.,layers.11.mlp.,layers.14.mlp.,layers.17.mlp.,layers.20.mlp.,layers.23.mlp.,layers.26.mlp.,layers.29.mlp.,layers.32.mlp.,layers.35.mlp.,layers.38.mlp.,layers.41.mlp.,layers.44.mlp.,layers.47.mlp."

# --- Config A: c7a_col3_zerocopy (fast ~3 min A/B baseline: short/med/16k + code_edit) ---
echo '[bench] {"step": 15, "stage": "c7a_col3_zerocopy_start"}'
if launch_c7 "$RUN_DIR/serve_c7a_col3_zerocopy.log" "$PAT_TRAILING" 0 0 0 512 327680 1; then
  "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-c7a-warm" --model glimmer_1_5 \
    --base-url "http://127.0.0.1:$PORT" --source builtin --cases "short_cold" \
    --reps 1 --max-tokens 64 --temperature 0.0 --out "$RUN_DIR/profiles/c7a_warm.json" || true
  "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-c7a-greedy" --model glimmer_1_5 \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "short_cold,reasoning_cold,med_code" \
    --reps 2 --max-tokens 512 --temperature 0.0 \
    --out "$RUN_DIR/bench_c7a_greedy.json" || true
  "$MUSE_PY" scripts/bench_code_edit_lookup.py \
    --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --reps 2 \
    --out "$RUN_DIR/code_edit_c7a.json" || true
  "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-c7a-16k" --model glimmer_1_5 \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "long_ctx_16k" --reps 2 --max-tokens 256 --temperature 0.0 \
    --out "$RUN_DIR/bench_c7a_16k.json" || true
  stop_server
fi

# --- Config B: c7b_dma_interleaved_lookup (12 interleaved MLPs + DMA + Prompt-Lookup) ---
echo '[bench] {"step": 35, "stage": "c7b_dma_interleaved_lookup_start"}'
C7B_GRAPH_MODE=1
if ! launch_c7 "$RUN_DIR/serve_c7b_dma_interleaved_lookup.log" "$PAT_INTERLEAVED" 1 1 1 512 327680 1; then
  echo "[c7_turbo] WARNING: c7b graph=1 failed startup, retrying graph=0"
  C7B_GRAPH_MODE=0
  launch_c7 "$RUN_DIR/serve_c7b_dma_interleaved_lookup.log" "$PAT_INTERLEAVED" 1 0 1 512 327680 1 || true
fi

# Probe one short request; if graph=1 fails at capture time, fall back to graph=0 cleanly.
if [ "$C7B_GRAPH_MODE" = "1" ]; then
  PROBE_RC=$(curl -sS -o "$RUN_DIR/profiles/c7b_probe.json" -w "%{http_code}" \
    -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"glimmer_1_5","messages":[{"role":"user","content":"Reply OK."}],"max_tokens":16,"temperature":0.0}' \
    --max-time 60 || echo "000")
  if [ "$PROBE_RC" != "200" ] || grep -q "cudaGraphLaunch failed\|StreamCapture" "$RUN_DIR/serve_c7b_dma_interleaved_lookup.log"; then
    echo "[c7_turbo] WARNING: c7b graph=1 failed probe (HTTP $PROBE_RC); falling back to graph=0 (prefill-only DMA)"
    stop_server
    C7B_GRAPH_MODE=0
    mv "$RUN_DIR/serve_c7b_dma_interleaved_lookup.log" "$RUN_DIR/serve_c7b_graph1_failed.log" || true
    launch_c7 "$RUN_DIR/serve_c7b_dma_interleaved_lookup.log" "$PAT_INTERLEAVED" 1 0 1 512 327680 1 || true
  fi
fi

"$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-c7b-greedy" --model glimmer_1_5 \
  --base-url "http://127.0.0.1:$PORT" --source real \
  --cases "short_cold,reasoning_cold,med_code" \
  --reps 2 --max-tokens 512 --temperature 0.0 \
  --out "$RUN_DIR/bench_c7b_greedy.json" || true
"$MUSE_PY" scripts/bench_code_edit_lookup.py \
  --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 --reps 2 \
  --out "$RUN_DIR/code_edit_c7b.json" || true
"$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-c7b-16k" --model glimmer_1_5 \
  --base-url "http://127.0.0.1:$PORT" --source real \
  --cases "long_ctx_16k" --reps 2 --max-tokens 256 --temperature 0.0 \
  --out "$RUN_DIR/bench_c7b_16k.json" || true

# Quick GSM8K parity sanity (limit=25) on c7b
echo '[bench] {"step": 55, "stage": "c7b_gsm8k_sanity"}'
"$LMEVAL_BIN" \
  --model local-chat-completions --tasks gsm8k --limit 25 \
  --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=1,max_retries=2" \
  --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
  --output_path "$RUN_DIR/eval/gsm8k" > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
  || echo "[c7_turbo] WARNING: gsm8k failed"
stop_server

# --- Config C: c7c_dma_16mlp_256k (16 interleaved MLPs + DMA + Lookup, prefix_cache=0 -> columns=2!) ---
echo '[bench] {"step": 70, "stage": "c7c_dma_16mlp_256k_start"}'
if launch_c7 "$RUN_DIR/serve_c7c_dma_16mlp_256k.log" "$PAT_INTERLEAVED_16" 1 "$C7B_GRAPH_MODE" 1 512 327680 0; then
  "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-c7c-short" --model glimmer_1_5 \
    --base-url "http://127.0.0.1:$PORT" --source real \
    --cases "short_cold" --reps 2 --max-tokens 512 --temperature 0.0 \
    --out "$RUN_DIR/bench_c7c_short.json" || true
  echo '[bench] {"step": 78, "stage": "c7c_agent_256k"}'
  "$MUSE_PY" scripts/bench_256k_agent.py \
    --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
    --tiers "32k,64k,128k,240k" --tokenizer "$TOK_DIR" \
    --max-tokens 256 --reasoning-effort low --timeout 600 \
    --out "$RUN_DIR/agent/c7c_dma_16mlp_256k.json" || true
  stop_server
fi

echo '[bench] {"step": 95, "stage": "c7_summarize"}'
RUN_DIR="$RUN_DIR" TAG="$TAG" C7B_GRAPH_MODE="$C7B_GRAPH_MODE" python - <<'PY'
import json, os, re
from pathlib import Path

rd = Path(os.environ["RUN_DIR"])
out = {
    "tag": os.environ["TAG"],
    "c7b_dma_graph_mode": int(os.environ["C7B_GRAPH_MODE"]),
    "configs": {},
}
for cfg, bk_list, ce_name in [
    ("c7a_col3_zerocopy", ["c7a_greedy", "c7a_16k"], "code_edit_c7a.json"),
    ("c7b_dma_interleaved_lookup", ["c7b_greedy", "c7b_16k"], "code_edit_c7b.json"),
    ("c7c_dma_16mlp_256k", ["c7c_short"], None),
]:
    entry = {"workloads": {}}
    for bk in bk_list:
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
    cep = (rd / ce_name) if ce_name else None
    if cep and cep.exists():
        entry["code_edit"] = json.loads(cep.read_text())
    ap = rd / "agent" / f"{cfg}.json"
    if ap.exists():
        entry["agent"] = json.loads(ap.read_text()).get("results", {})
    lp = rd / f"serve_{cfg}.log"
    if lp.exists():
        txt = lp.read_text(errors="replace")
        hm = re.findall(r"\[muse-opt C2\].*host-mapped '([^']+)' \(([0-9.]+) MiB", txt)
        entry["kv_max_cols_log"] = re.findall(r"\[muse-opt C7\] capping offgraph_kv max_growth_columns -> (\d+)", txt)
        entry["resized_cols"] = re.findall(r"offgraph_kv: resized columns=(\d+->\d+)", txt)
        entry["prompt_lookup_hits"] = len(re.findall(r"\[muse-opt C7\] prompt_lookup hit", txt))
        entry["prompt_lookup_summary"] = re.findall(r"\[muse-opt C7\] prompt_lookup summary [^\n]+", txt)
        entry["dma_log"] = re.findall(r"\[muse-opt DMA\] [^\n]+", txt)[:15]
        entry["dma_summary"] = re.findall(r"\[muse-opt DMA\] summary [^\n]+", txt)
        entry["host_mapped_count"] = len(hm)
        entry["host_mapped_mib"] = round(sum(float(m) for _, m in hm), 2)
        entry["kv_growth_events"] = len(re.findall(r"offgraph_kv: grew ", txt))
        entry["kv_managed_fallback_events"] = len(re.findall(r"\[muse-opt C5\] offgraph_kv managed fallback", txt))
        entry["alloc_managed_fallback_events"] = len(re.findall(r"\[muse-opt C3\] allocate_async managed fallback", txt))
        entry["oom_events"] = len(re.findall(r"out of memory", txt, re.I))
    out["configs"][cfg] = entry

# GSM8K score if present
gfiles = list((rd / "eval" / "gsm8k").rglob("*.json")) if (rd / "eval" / "gsm8k").exists() else []
if gfiles:
    try:
        out["c7b_gsm8k"] = json.loads(gfiles[0].read_text()).get("results", {})
    except Exception:
        pass

(rd / "bench.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2)[:4000])
PY
echo '[bench] {"step": 100, "stage": "done"}'
