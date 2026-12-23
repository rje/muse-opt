#!/usr/bin/env bash
# Vast RTX 5080 (16 GB, SM120, PCIe Gen5 x16) validation:
#   1. Dynamic frontier-gated tree verify (MUSE_OPT_TREE_MAX_FRONTIER=160000):
#      M=64 below 160K -> linear M=16 above 160K inside the same session.
#   2. In-VRAM 480K/512K profiles: 24mlp and 26mlp zero-adjacent interleaved full MLPs.
#
# Usage:
#   bash scripts/run_exp_5080_tree_512k_vram.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-5080-tree-512k-vram}"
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
  if python3 -c "import torch" >/dev/null 2>&1; then
    python3 - <<'PY' > "$RUN_DIR/pcie_bw_check.txt" 2>&1 || echo "pcie_bw_check failed" >> "$RUN_DIR/pcie_bw_check.txt"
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
  else
    echo "skipped: system python3 has no torch" > "$RUN_DIR/pcie_bw_check.txt"
  fi
fi

# Verify model artifact downloaded from B2 (glimmer15-f2-tree-sm120-v1).
MODEL_PATH="$DATA_DIR/model/model.pte"
if [ ! -f "$MODEL_PATH" ]; then
  echo "[512k_vram] ERROR: model.pte not found at $MODEL_PATH" >&2
  ls -la "$DATA_DIR" "$DATA_DIR/model" 2>&1 || true
  exit 1
fi
ls -lh "$DATA_DIR/model"

# Deploy prebuilt workers/c13 into /opt/venvs/muse.
PREBUILT_CAND="${PREBUILT_WORKER:-$DATA_DIR/worker/muse_glimmer_batching_worker}"
if [ ! -f "$PREBUILT_CAND" ]; then
  echo "[512k_vram] ERROR: prebuilt worker not found at $PREBUILT_CAND" >&2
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
  local max_frontier="$5"
  local hm_pat="$6"
  local log_file="$RUN_DIR/serve_${name}.log"

  stop_server
  env \
    GLIBC_TUNABLES="glibc.rtld.execstack=2" \
    LD_PRELOAD="$WORKER_DIR/libmuse_dma_stage.so" \
    MUSE_OPT_DMA_STAGE=1 \
    MUSE_OPT_DMA_STAGE_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_GRAPH=1 \
    MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_EARLY_FORK=1 \
    MUSE_OPT_DMA_STAGE_SLOT_MB=144 \
    MUSE_OPT_DMA_STAGE_RING_SLOTS=2 \
    MUSE_OPT_TREE_VERIFY="$tree_verify" \
    MUSE_OPT_TREE_TEMP="$tree_temp" \
    MUSE_OPT_TREE_MAX_FRONTIER="$max_frontier" \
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
      echo "[512k_vram] ERROR: server ($name) exited early; tail of $log_file:" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      local idle_vram
      idle_vram=$(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader 2>/dev/null || echo "unknown")
      echo "$idle_vram" > "$RUN_DIR/idle_vram_${name}.txt"
      echo "[512k_vram] $name ready in ${i}s (idle VRAM: $idle_vram)"
      return 0
    fi
    sleep 1
  done
  echo "[512k_vram] ERROR: server ($name) timed out waiting for /v1/models" >&2
  return 1
}

run_cross_gate_smoke() {
  local out_json="$RUN_DIR/agent/cross_gate_160k.json"
  echo "[512k_vram] running mid-session 160K frontier-crossing smoke test..."
  TOK_DIR="$TOK_DIR" PORT="$PORT" OUT_JSON="$out_json" "$MUSE_PY" - <<'PY'
import http.client, json, os, sys, time
from pathlib import Path

sys.path.insert(0, "scripts")
import bench_256k_agent as b

tok = b._try_load_tokenizer(os.environ["TOK_DIR"])
corpus, needles, est = b.build_corpus("cross160k", 159_500, tokenizer=tok)
extra_corpus, _, _ = b.build_corpus("cross160k-ext", 1_400, tokenizer=tok)
base_url = f"http://127.0.0.1:{os.environ['PORT']}"
sid = "cross-gate-1"

hist = b.append_turn_messages(
    [],
    f"{corpus}\nReport DEFAULT_GRPC_PORT, MAX_RETRY_BACKOFF_MS, and SCHEMA_MAGIC_TOKEN verbatim.",
)
res = {"est_turn1_tokens": est, "needles": needles, "turns": []}
try:
    t1 = b._post_chat_sse(base_url, "glimmer_1_5", hist, max_tokens=128, reasoning_effort="low", timeout=600, session_id=sid)
    res["turns"].append({k: t1[k] for k in ("prompt_tokens", "cached_tokens", "cache_hit_ratio", "completion_tokens", "ttft_s", "decode_tok_s", "vstep_ms", "acc_per_step")})
    print(f"[cross_gate T1] ptok={t1['prompt_tokens']} cached={t1['cached_tokens']} ttft={t1['ttft_s']:.2f}s dec={t1['decode_tok_s']} vstep={t1['vstep_ms']}ms", flush=True)

    hist2 = b.append_turn_messages(
        hist,
        f"Additional code context:\n{extra_corpus}\nNow repeat DEFAULT_GRPC_PORT and MAX_RETRY_BACKOFF_MS verbatim.",
        prev_assistant_text=t1["content"] or "Noted.",
    )
    t2 = b._post_chat_sse(base_url, "glimmer_1_5", hist2, max_tokens=128, reasoning_effort="low", timeout=600, session_id=sid)
    combined = f"{t2['content']}\n{t2['reasoning']}"
    hits, total, hmap = b.score_needles(combined, needles, ("early_grpc_port", "mid_retry_backoff_ms"))
    row2 = {k: t2[k] for k in ("prompt_tokens", "cached_tokens", "cache_hit_ratio", "completion_tokens", "ttft_s", "decode_tok_s", "vstep_ms", "acc_per_step")}
    row2.update({"needle_hits_incl_r": hits, "needle_total": total, "needle_map": hmap})
    res["turns"].append(row2)
    print(f"[cross_gate T2] ptok={t2['prompt_tokens']} cached={t2['cached_tokens']} hit={t2['cache_hit_ratio']} ttft={t2['ttft_s']:.2f}s dec={t2['decode_tok_s']} vstep={t2['vstep_ms']}ms needles={hits}/{total}", flush=True)
    res["ok"] = bool(t1["prompt_tokens"] < 160_000 and t2["prompt_tokens"] > 160_000 and (t2["cache_hit_ratio"] or 0) > 0.97)
except Exception as exc:
    res["error"] = f"{type(exc).__name__}: {exc}"
    res["ok"] = False
    print(f"[cross_gate] ERROR: {res['error']}", flush=True)
finally:
    b._close_session(base_url, sid)

Path(os.environ["OUT_JSON"]).write_text(json.dumps(res, indent=2))
PY
}

run_case() {
  local step="$1"
  local name="$2"
  local ctx="$3"
  local hm_pat="$4"
  local tiers="$5"
  local timeout="$6"
  local do_cross="$7"
  local out_json="$RUN_DIR/agent/${name}.json"

  if [ -f "$out_json" ]; then
    echo "[512k_vram] skipping $name (already has $out_json)"
    return 0
  fi

  echo "[bench] {\"step\": ${step}, \"stage\": \"${name}_start\"}"
  if launch_cfg "$name" "$ctx" "64" "1.0" "160000" "$hm_pat"; then
    "$MUSE_PY" scripts/bench_256k_agent.py \
      --base-url "http://127.0.0.1:$PORT" \
      --model glimmer_1_5 \
      --use-sessions \
      --tiers "$tiers" \
      --tokenizer "$TOK_DIR" \
      --max-tokens 256 \
      --reasoning-effort low \
      --timeout "$timeout" \
      --out "$out_json" || echo "[512k_vram] WARNING: bench_256k_agent returned nonzero for $name"
    if [ "$do_cross" = "1" ]; then
      run_cross_gate_smoke || echo "[512k_vram] WARNING: cross_gate smoke failed"
    fi
    stop_server
  else
    echo "{\"error\": \"server_launch_failed\"}" > "$out_json"
    stop_server
  fi
}

# Zero-adjacent interleaved full MLP patterns (213.89 MiB each).
PAT_18MLP="layers.2.mlp.,layers.5.mlp.,layers.8.mlp.,layers.11.mlp.,layers.14.mlp.,layers.17.mlp.,layers.20.mlp.,layers.23.mlp.,layers.26.mlp.,layers.29.mlp.,layers.32.mlp.,layers.35.mlp.,layers.38.mlp.,layers.41.mlp.,layers.44.mlp.,layers.47.mlp.,layers.49.mlp.,layers.51.mlp."
PAT_24MLP="layers.2.mlp.,layers.4.mlp.,layers.6.mlp.,layers.8.mlp.,layers.10.mlp.,layers.12.mlp.,layers.14.mlp.,layers.16.mlp.,layers.18.mlp.,layers.20.mlp.,layers.22.mlp.,layers.24.mlp.,layers.26.mlp.,layers.28.mlp.,layers.30.mlp.,layers.32.mlp.,layers.34.mlp.,layers.36.mlp.,layers.38.mlp.,layers.40.mlp.,layers.42.mlp.,layers.44.mlp.,layers.46.mlp.,layers.48.mlp."
PAT_26MLP="layers.0.mlp.,layers.2.mlp.,layers.4.mlp.,layers.6.mlp.,layers.8.mlp.,layers.10.mlp.,layers.12.mlp.,layers.14.mlp.,layers.16.mlp.,layers.18.mlp.,layers.20.mlp.,layers.22.mlp.,layers.24.mlp.,layers.26.mlp.,layers.28.mlp.,layers.30.mlp.,layers.32.mlp.,layers.34.mlp.,layers.36.mlp.,layers.38.mlp.,layers.40.mlp.,layers.42.mlp.,layers.44.mlp.,layers.46.mlp.,layers.48.mlp.,layers.50.mlp."

run_case 15 "gated_18mlp_256k"    327680 "$PAT_18MLP" "128k,240k"      900  1
run_case 45 "vram512k_24mlp_gated" 524288 "$PAT_24MLP" "128k,240k,480k" 1200 0
run_case 75 "vram512k_26mlp_gated" 524288 "$PAT_26MLP" "240k,480k,512k" 1200 0

echo '[bench] {"step": 95, "stage": "summarize"}'
RUN_DIR="$RUN_DIR" TAG="$TAG" python3 - <<'PY'
import json, os, re
from pathlib import Path

rd = Path(os.environ["RUN_DIR"])
cfgs = ["gated_18mlp_256k", "vram512k_24mlp_gated", "vram512k_26mlp_gated"]
summary = {"tag": os.environ["TAG"], "configs": {}}
cg = rd / "agent" / "cross_gate_160k.json"
if cg.exists():
    summary["cross_gate_160k"] = json.loads(cg.read_text())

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
        grew = [l for l in txt.splitlines() if "offgraph_kv: grew" in l]
        entry["kv_managed_fallback_events"] = len(re.findall(r"\[muse-opt C5\] offgraph_kv managed fallback", txt))
        entry["alloc_managed_fallback_events"] = len(re.findall(r"\[muse-opt C3\] allocate_async managed fallback", txt))
        entry["reserve_fallback_events"] = len(re.findall(r"reserve fallback", txt, re.I))
        entry["oom_events"] = len(re.findall(r"out of memory|illegal memory", txt, re.I))
        entry["target_col_promotions"] = sum(1 for l in resized if "allocated_bytes=20971520" not in l)
        entry["last_kv_grew"] = grew[-1].split("offgraph_kv: ")[-1] if grew else None
        entry["max_frontier_lines"] = re.findall(r"\[muse-opt C13\] tree_verify max_frontier=.*", txt)
        entry["gate_triggered_lines"] = re.findall(r"\[muse-opt C13\] tree_verify frontier gate triggered.*", txt)
        entry["tree_verify_tail"] = re.findall(r"\[muse-opt C13\] tree_verify M=.*", txt)[-3:]
    summary["configs"][name] = entry

(rd / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2)[:6000])
PY
echo '[bench] {"step": 100, "stage": "done"}'
