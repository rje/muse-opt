#!/usr/bin/env bash
# Track C5 (16 GB consumer GPU, PCIe Gen5 x16, workers/c5 — full long-context support):
#   Validates the 3 fixes from exp-16gb-c4-v2 logs:
#     1. MUSE_OPT_MAX_PREFILL_CHUNK=512 (clamps forward_others 4096 -> 512, shrinking prefill scratch 4x-8x)
#     2. MUSE_OPT_HOST_MAPPED_MIN_MB=1.0 hoisted to explicit patterns too (tiny_spilled_lt1mib == 0!)
#     3. MUSE_OPT_KV_MANAGED_FALLBACK=1 (pool-trim + managed fallback in CudaKVPool::allocate_storage)
#   Same-host sweep across 3 configs, each running short_cold/reasoning_cold/med_code + long_ctx_16k + long_ctx_32k:
#     - c5a_l46_51:    embed_tokens,lm_head + layers.46..51 (6 layers), reserve=2400
#     - c5b_l44_51:    embed_tokens,lm_head + layers.44..51 (8 layers), reserve=2800
#     - c5c_mlp_40_51: embed_tokens,lm_head + layers.40..51.mlp. (12 MLP-only blocks; ALL 52 attn in VRAM), reserve=2800
#   Runs gsm8k(50) + humaneval(50) (via $EVAL_VENV/bin/python) on the fastest config passing med_code + 16k + 32k.
#
# Usage:
#   bash scripts/run_track_c5_16gb_longctx.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-16gb-c5-longctx}"
PORT="${MUSE_PORT:-8000}"

MUSE_VENV="/opt/venvs/muse"
EVAL_VENV="/opt/venvs/eval"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"
LMEVAL_BIN="$EVAL_VENV/bin/lm-eval"
EVAL_PY="$EVAL_VENV/bin/python"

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

# Deploy prebuilt workers/c5
PREBUILT_CAND="${PREBUILT_WORKER:-${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker}"
if [ ! -f "$PREBUILT_CAND" ]; then
  echo "[c5_longctx] ERROR: prebuilt worker not found at $PREBUILT_CAND" >&2
  exit 1
fi
chmod +x "$PREBUILT_CAND"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
[ -f "$PREBUILT_DIR/executorch_c5.patch" ] && cp -p "$PREBUILT_DIR/executorch_c5.patch" "$RUN_DIR/" || true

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
ldd "$INSTALLED_BIN" > "$RUN_DIR/worker_c5_ldd.txt" 2>&1 || true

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
      echo "[c5_longctx] ERROR: server exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "[c5_longctx] server ready in ${i}s"
      return 0
    fi
    sleep 1
  done
  return 1
}

launch_c5() {
  local log_file="$1"
  local hm_pat="$2"
  local reserve_mb="$3"
  MUSE_OPT_MAX_PREFILL_CHUNK=512 \
  MUSE_OPT_HOST_MAPPED_PATTERNS="$hm_pat" \
  MUSE_OPT_VRAM_RESERVE_MB="$reserve_mb" \
  MUSE_OPT_KEEP_VRAM_PATTERNS="draft." \
  MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
  MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
  MUSE_OPT_KV_GROW_STEP_MB=64 \
  MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
  MUSE_OPT_KV_MANAGED_FALLBACK=1 \
    start_server "$log_file" --dflash "${COMMON_SERVE_FLAGS[@]}"
}

run_cfg() {
  local cfg="$1"
  local hm_pat="$2"
  local reserve_mb="$3"
  local step_num="$4"
  local out_prefix="$RUN_DIR/bench_${cfg}"

  echo "[bench] {\"step\": $step_num, \"stage\": \"${cfg}_start\"}"
  launch_c5 "$RUN_DIR/serve_${cfg}.log" "$hm_pat" "$reserve_mb" || return 1
  grep -E "clamped prefill chunk|reserve-fallback|host-mapped" "$RUN_DIR/serve_${cfg}.log" | head -n 10 || true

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
  if [ ! -f "${out_prefix}_16k.json" ]; then
    "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-${cfg}-16k" --model glimmer_1_5 \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "long_ctx_16k" \
      --reps 2 --max-tokens 256 --temperature 0.0 \
      --out "${out_prefix}_16k.json"
  fi
  if [ ! -f "${out_prefix}_32k.json" ]; then
    "$MUSE_PY" scripts/bench_muse.py --tag "${TAG}-${cfg}-32k" --model glimmer_1_5 \
      --base-url "http://127.0.0.1:$PORT" --source real \
      --cases "long_ctx_32k" \
      --reps 2 --max-tokens 256 --temperature 0.0 \
      --out "${out_prefix}_32k.json"
  fi
  stop_server
}

PAT_L46_51="embed_tokens,lm_head,layers.46.,layers.47.,layers.48.,layers.49.,layers.50.,layers.51."
PAT_L44_51="embed_tokens,lm_head,layers.44.,layers.45.,layers.46.,layers.47.,layers.48.,layers.49.,layers.50.,layers.51."
PAT_MLP_40_51="embed_tokens,lm_head,layers.40.mlp.,layers.41.mlp.,layers.42.mlp.,layers.43.mlp.,layers.44.mlp.,layers.45.mlp.,layers.46.mlp.,layers.47.mlp.,layers.48.mlp.,layers.49.mlp.,layers.50.mlp.,layers.51.mlp."

run_cfg "c5a_l46_51" "$PAT_L46_51" 2400 20 || echo "[c5_longctx] c5a_l46_51 failed"
run_cfg "c5b_l44_51" "$PAT_L44_51" 2800 35 || echo "[c5_longctx] c5b_l44_51 failed"
run_cfg "c5c_mlp_40_51" "$PAT_MLP_40_51" 2800 50 || echo "[c5_longctx] c5c_mlp_40_51 failed"

# Pick fastest config that passed med_code + long_ctx_16k + long_ctx_32k with zero errors
WINNER=$(RUN_DIR="$RUN_DIR" python - <<'PY'
import json, os
from pathlib import Path
rd = Path(os.environ["RUN_DIR"])
cands = []
for cfg in ("c5a_l46_51", "c5b_l44_51", "c5c_mlp_40_51"):
    pg, p16, p32 = rd / f"bench_{cfg}_greedy.json", rd / f"bench_{cfg}_16k.json", rd / f"bench_{cfg}_32k.json"
    if not (pg.exists() and p16.exists() and p32.exists()):
        continue
    dg, d16, d32 = json.loads(pg.read_text()), json.loads(p16.read_text()), json.loads(p32.read_text())
    med = dg.get("results", {}).get("med_code", {})
    r16 = d16.get("results", {}).get("long_ctx_16k", {})
    r32 = d32.get("results", {}).get("long_ctx_32k", {})
    ok = (
        "error" not in med and med.get("verify_step_ms_p50") is not None
        and "error" not in r16 and r16.get("verify_step_ms_p50") is not None
        and "error" not in r32 and r32.get("verify_step_ms_p50") is not None
    )
    if ok:
        vs = dg["results"]["short_cold"]["verify_step_ms_p50"]
        cands.append((vs, cfg))
cands.sort()
print(cands[0][1] if cands else "c5b_l44_51")
PY
)
echo "[c5_longctx] selected eval winner: $WINNER"
case "$WINNER" in
  c5a_l46_51)    W_PAT="$PAT_L46_51";    W_RES=2400 ;;
  c5b_l44_51)    W_PAT="$PAT_L44_51";    W_RES=2800 ;;
  c5c_mlp_40_51) W_PAT="$PAT_MLP_40_51"; W_RES=2800 ;;
  *)             W_PAT="$PAT_L44_51";    W_RES=2800 ;;
esac

echo "[bench] {\"step\": 70, \"stage\": \"c5_evals_${WINNER}\"}"
launch_c5 "$RUN_DIR/serve_eval.log" "$W_PAT" "$W_RES"

if [ ! -f "$RUN_DIR/eval/gsm8k_done" ]; then
  mkdir -p "$RUN_DIR/eval/gsm8k"
  "$LMEVAL_BIN" \
    --model local-chat-completions --tasks gsm8k --limit 50 \
    --model_args "model=glimmer_1_5,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$TOK_DIR,num_concurrent=1,max_retries=2" \
    --apply_chat_template --gen_kwargs "max_gen_toks=2048,temperature=0.0" \
    --output_path "$RUN_DIR/eval/gsm8k" > "$RUN_DIR/eval/gsm8k.log" 2>&1 \
    && touch "$RUN_DIR/eval/gsm8k_done" || echo "[c5_longctx] WARNING: gsm8k failed"
fi

if [ ! -f "$RUN_DIR/eval/humaneval/humaneval_summary.json" ]; then
  mkdir -p "$RUN_DIR/eval/humaneval"
  "$EVAL_PY" scripts/eval_humaneval.py --base-url "http://127.0.0.1:$PORT" --model glimmer_1_5 \
    --limit 50 --out-dir "$RUN_DIR/eval/humaneval" > "$RUN_DIR/eval/humaneval.log" 2>&1 \
    || echo "[c5_longctx] WARNING: humaneval failed"
fi
stop_server

echo '[bench] {"step": 95, "stage": "c5_summarize"}'
RUN_DIR="$RUN_DIR" TAG="$TAG" WINNER="$WINNER" python - <<'PY'
import json, os, re
from pathlib import Path

rd = Path(os.environ["RUN_DIR"])
out = {"tag": os.environ["TAG"], "eval_winner": os.environ["WINNER"], "configs": {}}
for cfg in ("c5a_l46_51", "c5b_l44_51", "c5c_mlp_40_51"):
    entry = {"workloads": {}}
    for sfx in ("greedy", "16k", "32k"):
        p = rd / f"bench_{cfg}_{sfx}.json"
        if p.exists():
            d = json.loads(p.read_text())
            entry[sfx] = d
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
    lp = rd / f"serve_{cfg}.log"
    if lp.exists():
        txt = lp.read_text(errors="replace")
        clamps = re.findall(r"\[muse-opt C5\] clamped prefill chunk (\d+ -> \d+)", txt)
        hm = re.findall(r"\[muse-opt C2\].*host-mapped '([^']+)' \(([0-9.]+) MiB", txt)
        entry["prefill_chunk_clamped"] = clamps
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
summary = {
    k: {kk: vv for kk, vv in v.items() if kk not in ("greedy", "16k", "32k")}
    for k, v in out["configs"].items()
}
print(json.dumps({"eval_winner": out["eval_winner"], "configs": summary}, indent=2))
PY
echo '[bench] {"step": 100, "stage": "done"}'
