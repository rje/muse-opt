#!/usr/bin/env bash
# Real 12 GB hardware validation on Vast (RTX 5070 Gen5 x16 & RTX 3060 12GB Gen4 x16).
# Uses workers/c10 (MUSE_OPT_INPLACE_REWIND=1, MUSE_OPT_VRAM_CAP_MB) + libmuse_dma_stage.so v3.
#
# Usage:
#   bash scripts/run_val_12gb.sh <run_dir> <5070|3060|3060-c11>
set -euo pipefail

RUN_DIR="${1:?RUN_DIR required}"
MODE="${2:?mode required (5070|3060|3060-c11)}"
PORT="${MUSE_PORT:-8000}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

MUSE_VENV="/opt/venvs/muse"
MUSE_BIN="$MUSE_VENV/bin/muse-inference"
MUSE_PY="$MUSE_VENV/bin/python"

mkdir -p "$RUN_DIR"

echo "=== ENV INFO ($MODE) ===" | tee "$RUN_DIR/env_info.txt"
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,driver_version --format=csv,noheader | tee -a "$RUN_DIR/env_info.txt"
free -h | tee -a "$RUN_DIR/env_info.txt"
LDD_FIRST="$(ldd --version | sed -n '1p')"
echo "$LDD_FIRST" | tee -a "$RUN_DIR/env_info.txt"

# Enable execstack tunable on glibc >= 2.41 hosts for ExecuTorch AOTI .so
GLIBC_VER=$(printf '%s\n' "$LDD_FIRST" | grep -oE '[0-9]+\.[0-9]+' | tail -n1 || echo "0.0")
if python3 -c "import sys; v=tuple(map(int, sys.argv[1].split('.'))); sys.exit(0 if v>=(2,41) else 1)" "$GLIBC_VER" 2>/dev/null; then
  export GLIBC_TUNABLES="glibc.rtld.execstack=2"
  echo "GLIBC_TUNABLES=$GLIBC_TUNABLES (glibc $GLIBC_VER)" | tee -a "$RUN_DIR/env_info.txt"
fi

# Quick pinned PCIe H2D/D2H bandwidth check (best-effort if torch is present)
"$MUSE_PY" - <<'PY' > "$RUN_DIR/pcie_bw.txt" 2>&1 || true
import time
try:
    import torch
    print("GPU:", torch.cuda.get_device_name(0))
    for mb in (16, 64, 256):
        n = (mb * 1024 * 1024) // 4
        h = torch.empty(n, dtype=torch.float32, pin_memory=True)
        d = torch.empty(n, dtype=torch.float32, device="cuda")
        for _ in range(3):
            d.copy_(h, non_blocking=False)
            h.copy_(d, non_blocking=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 20 if mb <= 64 else 10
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
except Exception as e:
    print("pcie_bw check skipped:", repr(e))
PY
cat "$RUN_DIR/pcie_bw.txt"

# Deploy workers/c10 + libmuse_dma_stage.so v3
DATA_DIR="${DATA:-/workspace/data}"
PREBUILT_CAND="$DATA_DIR/worker/muse_glimmer_batching_worker"
PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
[ -f "$PREBUILT_CAND" ] || { echo "ERROR: missing $PREBUILT_CAND" >&2; exit 1; }

INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
WORKER_DIR="$(dirname "$INSTALLED_BIN")"
cp -p "$PREBUILT_CAND" "$INSTALLED_BIN" && chmod +x "$INSTALLED_BIN"
for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  [ -f "$PREBUILT_DIR/$so" ] && cp -p "$PREBUILT_DIR/$so" "$WORKER_DIR/$so" || true
done
DMA_SO="$WORKER_DIR/libmuse_dma_stage.so"
export LD_LIBRARY_PATH="$WORKER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDART_DIR=$(find "$MUSE_VENV" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | sed -n '1p' || true)
[ -n "${CUDART_DIR:-}" ] && export LD_LIBRARY_PATH="$CUDART_DIR:$LD_LIBRARY_PATH"
if ldd "$INSTALLED_BIN" 2>&1 | grep -q "libcudart.so.13 => not found"; then
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cuda-cudart-13-2
  [ -d /usr/local/cuda-13.2/lib64 ] && export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64:$LD_LIBRARY_PATH"
fi

MODEL_ARGS=()
case "$MODE" in
  5070)
    echo '[bench] {"step": 5, "stage": "pull_nvfp4"}'
    for attempt in 1 2 3; do
      HF_HUB_DISABLE_XET=1 "$MUSE_BIN" pull glimmer_1_5 && break
      sleep 10
    done
    ;;
  3060|3060-c11)
    echo '[bench] {"step": 5, "stage": "load_d1_sm86"}'
    D1_PTE=$(ls "$DATA_DIR/d1_sm86"/*.pte | sed -n '1p')
    [ -f "$D1_PTE" ] || { echo "ERROR: missing d1_sm86 .pte in $DATA_DIR/d1_sm86" >&2; exit 1; }
    MODEL_ARGS=(--model "$D1_PTE")
    ;;
  *)
    echo "ERROR: unknown mode '$MODE' (expected 5070|3060|3060-c11)" >&2
    exit 2
    ;;
esac

make_mlp_pat() {
  python3 - "$1" "${2:-1}" <<'PY'
import sys
n = int(sys.argv[1])
include_emb = sys.argv[2] == "1"
idxs = sorted(set(round(i * 51 / (n - 1)) for i in range(n)))
assert len(idxs) == n, (n, len(idxs))
prefix = "embed_tokens," if include_emb else ""
print(prefix + ",".join(f"layers.{i}.mlp." for i in idxs))
PY
}

SERVER_PID=""
VRAM_PID=""
stop_server() {
  if [ -n "$VRAM_PID" ] && kill -0 "$VRAM_PID" 2>/dev/null; then
    kill "$VRAM_PID" 2>/dev/null || true
    wait "$VRAM_PID" 2>/dev/null || true
  fi
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    pkill -P "$SERVER_PID" 2>/dev/null || true
  fi
  pkill -x muse_glimmer_ba 2>/dev/null || true
  SERVER_PID=""
  VRAM_PID=""
}
trap stop_server EXIT

run_cfg() {
  local tag="$1" n_mlp="$2" ctx="$3" cap_mb="$4" do_bench="$5" bench_max="$6" edit_reps="$7" agent_init="$8"
  local pat log vram_log
  local -a extra_env=()
  if [ "$MODE" = "3060-c11" ]; then
    pat="$(make_mlp_pat "$n_mlp" 0)"
    extra_env=(
      MUSE_OPT_DMA_STAGE_SLOT_MBS=134,68
      MUSE_OPT_KV_SINGLE_COL=1
      MUSE_OPT_MEMPOOL_RELEASE_MB=128
      MUSE_OPT_MANAGED_PATTERNS=embed_tokens
      MUSE_OPT_MANAGED_HOST_PREFERRED=1
      MALLOC_ARENA_MAX=2
    )
  else
    pat="$(make_mlp_pat "$n_mlp" 1)"
  fi
  log="$RUN_DIR/serve_${tag}.log"
  vram_log="$RUN_DIR/vram_${tag}.csv"

  stop_server
  echo "[val-12gb] === $tag (n_mlp=$n_mlp ctx=$ctx cap=${cap_mb}M agent=$agent_init mode=$MODE) ==="
  env \
    LD_PRELOAD="$DMA_SO" \
    MUSE_OPT_DMA_STAGE=1 \
    MUSE_OPT_DMA_STAGE_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_GRAPH=1 \
    MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH=1 \
    MUSE_OPT_DMA_STAGE_EARLY_FORK=1 \
    MUSE_OPT_DMA_STAGE_SLOT_MB=144 \
    MUSE_OPT_DMA_STAGE_RING_SLOTS=2 \
    MUSE_OPT_ASYNC_GRAPH_EXEC=1 \
    MUSE_OPT_INPLACE_REWIND=1 \
    MUSE_OPT_PROMPT_LOOKUP=1 \
    MUSE_OPT_LOOKUP_PROPOSALS=15 \
    MUSE_OPT_MAX_PREFILL_CHUNK=512 \
    MUSE_OPT_MAX_DRAFT_CHUNK=512 \
    MUSE_OPT_HOST_MAPPED_PATTERNS="$pat" \
    MUSE_OPT_HOST_MAPPED_MIN_MB="1.0" \
    MUSE_OPT_KEEP_VRAM_PATTERNS="draft." \
    MUSE_OPT_VRAM_RESERVE_MB=0 \
    MUSE_OPT_VRAM_CAP_MB="$cap_mb" \
    MUSE_OPT_KV_MAX_COLUMNS=2 \
    MUSE_OPT_KV_VRAM_BUDGET_MB=256 \
    MUSE_OPT_KV_GROW_STEP_MB=128 \
    MUSE_OPT_ALLOC_MANAGED_FALLBACK=1 \
    MUSE_OPT_KV_MANAGED_FALLBACK=1 \
    "${extra_env[@]}" \
    "$MUSE_PY" "$REPO_ROOT/scripts/serve_muse.py" \
      "${MODEL_ARGS[@]}" \
      --dflash --port "$PORT" --context "$ctx" --concurrency 1 --prefix-cache-entries 0 \
      > "$log" 2>&1 &
  SERVER_PID=$!

  (
    echo "ts,mem_used_mib,mem_free_mib,pcie_gen,pcie_width,vm_rss_mib,vm_hwm_mib,vm_pin_mib,vm_lck_mib"
    while true; do
      g=$(nvidia-smi --query-gpu=timestamp,memory.used,memory.free,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits 2>/dev/null || echo ",,,,")
      wpid=$(pgrep -x muse_glimmer_ba 2>/dev/null | sed -n '1p' || true)
      rss=""; hwm=""; pin=""; lck=""
      if [ -n "$wpid" ] && [ -r "/proc/$wpid/status" ]; then
        rss=$(awk '/^VmRSS:/{printf "%.0f", $2/1024}' "/proc/$wpid/status" 2>/dev/null || true)
        hwm=$(awk '/^VmHWM:/{printf "%.0f", $2/1024}' "/proc/$wpid/status" 2>/dev/null || true)
        pin=$(awk '/^VmPin:/{printf "%.0f", $2/1024}' "/proc/$wpid/status" 2>/dev/null || true)
        lck=$(awk '/^VmLck:/{printf "%.0f", $2/1024}' "/proc/$wpid/status" 2>/dev/null || true)
      fi
      echo "$g,$rss,$hwm,$pin,$lck"
      sleep 1
    done
  ) > "$vram_log" 2>/dev/null &
  VRAM_PID=$!

  local ready=0
  for i in $(seq 1 240); do
    if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      echo "[val-12gb] $tag ready in ${i}s"
      ready=1
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[val-12gb] ERROR: $tag died during startup" >&2
      tail -n 60 "$log" >&2 || true
      stop_server
      return 1
    fi
    sleep 1
  done
  if [ "$ready" != "1" ]; then
    echo "[val-12gb] ERROR: $tag timed out" >&2
    tail -n 60 "$log" >&2 || true
    stop_server
    return 1
  fi

  if [ "$do_bench" = "1" ]; then
    "$MUSE_PY" "$REPO_ROOT/scripts/bench_muse.py" \
      --tag "$tag" --model glimmer_1_5 --base-url "http://127.0.0.1:${PORT}" \
      --source real --cases "short_cold,reasoning_cold,med_code,long_ctx_16k" \
      --reps 1 --max-tokens-override "$bench_max" --temperature 0.0 \
      --out "$RUN_DIR/bench_${tag}.json" || echo "[val-12gb] WARNING: bench_muse failed for $tag"
  fi

  if [ "$edit_reps" -gt 0 ]; then
    "$MUSE_PY" "$REPO_ROOT/scripts/bench_code_edit_lookup.py" \
      --base-url "http://127.0.0.1:${PORT}" --model glimmer_1_5 --reps "$edit_reps" \
      --out "$RUN_DIR/edit_${tag}.json" || echo "[val-12gb] WARNING: edit failed for $tag"
  fi

  if [ "$agent_init" -gt 0 ]; then
    "$MUSE_PY" "$REPO_ROOT/scripts/bench_coding_agent.py" \
      --tag "$tag" --model glimmer_1_5 --base-url "http://127.0.0.1:${PORT}" \
      --repo-dir "$REPO_ROOT" --initial-tokens "$agent_init" \
      --out "$RUN_DIR/agent_${tag}.json" || echo "[val-12gb] WARNING: agent failed for $tag"
  fi

  stop_server
  grep -E "muse-opt DMA|muse-opt C10|muse-opt C11|offgraph_kv:|host-mapped|fallback|OOM|ERROR" "$log" | tail -n 25 || true
}

if [ "$MODE" = "5070" ]; then
  echo '[bench] {"step": 15, "stage": "5070_balanced_m44"}'
  run_cfg 5070_balanced_m44 44 131072 9600 1 512 2 16000 || echo "5070_balanced_m44 FAILED"

  echo '[bench] {"step": 40, "stage": "5070_fast_m42"}'
  run_cfg 5070_fast_m42 42 65536 9600 0 0 2 16000 || echo "5070_fast_m42 FAILED"

  echo '[bench] {"step": 65, "stage": "5070_deep_m46"}'
  run_cfg 5070_deep_m46 46 262144 9600 0 0 0 32000 || echo "5070_deep_m46 FAILED"

  echo '[bench] {"step": 85, "stage": "5070_headless_m38"}'
  run_cfg 5070_headless_m38 38 65536 11200 0 0 2 16000 || echo "5070_headless_m38 FAILED"
elif [ "$MODE" = "3060-c11" ]; then
  echo '[bench] {"step": 15, "stage": "3060_c11_bal_m36"}'
  run_cfg 3060_c11_bal_m36 36 131072 9600 1 256 1 16000 || echo "3060_c11_bal_m36 FAILED"

  echo '[bench] {"step": 48, "stage": "3060_c11_fast_m32"}'
  run_cfg 3060_c11_fast_m32 32 65536 10400 0 0 1 16000 || echo "3060_c11_fast_m32 FAILED"

  echo '[bench] {"step": 78, "stage": "3060_c11_head_m30"}'
  run_cfg 3060_c11_head_m30 30 65536 11200 0 0 1 16000 || echo "3060_c11_head_m30 FAILED"
else
  echo '[bench] {"step": 15, "stage": "3060_balanced_m38"}'
  run_cfg 3060_balanced_m38 38 131072 9600 1 256 1 16000 || echo "3060_balanced_m38 FAILED"

  echo '[bench] {"step": 45, "stage": "3060_fast_m34"}'
  run_cfg 3060_fast_m34 34 65536 9600 0 0 1 16000 || echo "3060_fast_m34 FAILED"

  echo '[bench] {"step": 75, "stage": "3060_deep_m42"}'
  run_cfg 3060_deep_m42 42 262144 9600 0 0 0 32000 || echo "3060_deep_m42 FAILED"
fi

echo '[bench] {"step": 98, "stage": "summarize"}'
python3 - "$RUN_DIR" "$MODE" <<'PY'
import csv, glob, json, pathlib, sys

run_dir = pathlib.Path(sys.argv[1])
mode = sys.argv[2]

configs = {}
for vp in sorted(run_dir.glob("vram_*.csv")):
    tag = vp.stem[len("vram_"):]
    peak = 0
    rss_max = 0
    hwm_max = 0
    pin_max = 0
    gens = set()
    with vp.open() as f:
        for row in csv.DictReader(f):
            mu = (row.get("mem_used_mib") or "").strip()
            pg = (row.get("pcie_gen") or "").strip()
            rs = (row.get("vm_rss_mib") or "").strip()
            hw = (row.get("vm_hwm_mib") or "").strip()
            pn = (row.get("vm_pin_mib") or "").strip()
            if mu.isdigit():
                peak = max(peak, int(mu))
            if pg.isdigit():
                gens.add(int(pg))
            if rs.isdigit():
                rss_max = max(rss_max, int(rs))
            if hw.isdigit():
                hwm_max = max(hwm_max, int(hw))
            if pn.isdigit():
                pin_max = max(pin_max, int(pn))
    entry = {
        "peak_vram_mib": peak,
        "vm_rss_mib": rss_max,
        "vm_hwm_mib": hwm_max,
        "vm_pin_mib": pin_max,
        "pcie_gens": sorted(gens),
    }
    ap = run_dir / f"agent_{tag}.json"
    ep = run_dir / f"edit_{tag}.json"
    bp = run_dir / f"bench_{tag}.json"
    if ap.exists():
        entry["agent"] = json.loads(ap.read_text()).get("summary")
    if ep.exists():
        ed = json.loads(ep.read_text())
        entry["edit"] = {
            "decode_tok_s_median": ed.get("decode_tok_s_median"),
            "ttft_ms_median": ed.get("ttft_ms_median"),
            "runs": [{"decode_tok_s": r.get("decode_tok_s"), "ttft_ms": r.get("ttft_ms"), "sha": r.get("output_sha256")} for r in ed.get("runs", [])],
        }
    if bp.exists():
        entry["bench"] = json.loads(bp.read_text())
    configs[tag] = entry

summary = {
    "mode": mode,
    "env_info": (run_dir / "env_info.txt").read_text() if (run_dir / "env_info.txt").exists() else "",
    "pcie_bw": (run_dir / "pcie_bw.txt").read_text() if (run_dir / "pcie_bw.txt").exists() else "",
    "configs": configs,
}
(run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
print(f"=== SUMMARY ({mode}) ===")
for tag, e in configs.items():
    ag = e.get("agent") or {}
    ed = e.get("edit") or {}
    print(f"  {tag:20s} peak={e['peak_vram_mib']:5d}MiB wall={ag.get('total_wall_s','-')}s ttft1={ag.get('turn1_cold_ttft_ms','-')} ttft_c={ag.get('cached_turns_ttft_p50_ms','-')} hit={ag.get('overall_cache_hit_ratio','-')} dec={ag.get('overall_decode_tok_s','-')} vstep={ag.get('vstep_ms_p50','-')} edit={ed.get('decode_tok_s_median','-')}")
PY
echo '[bench] {"step": 100, "stage": "done"}'
