#!/usr/bin/env bash
# Focused same-host head-to-head on RTX 5090 (32 GB):
#   1. opt_et -- our public HF sm120 + GitHub Release v1.0-frontier c16
#   2. basalt -- Basalt v0.11.0 + jesdga/Muse-Glimmer-1.5-Basalt (NVFP4 + DFlash-2, --kv int8 --spec 16)
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${BENCH_PORT:-8000}"
mkdir -p "$RUN_DIR" /opt/models/basalt /opt/basalt

unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
unset CLOUDRUN_B2_KEY_ID CLOUDRUN_B2_APPLICATION_KEY CLOUDRUN_B2_ENDPOINT

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl ca-certificates tar || true
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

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
  pkill -TERM -x basalt 2>/dev/null || true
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
  local name="$1" log_file="$2" max_wait="${3:-300}"
  for i in $(seq 1 "$max_wait"); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[bvo] ERROR: $name exited early!" >&2
      tail -n 60 "$log_file" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      local mid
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
      local hcode
      hcode=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null || echo "000")
      if [ -n "$mid" ] && { [ "$hcode" = "200" ] || [ "$hcode" = "404" ]; }; then
        echo "[bvo] $name ready in ${i}s (model_id=$mid)" >&2
        echo "$mid"
        return 0
      fi
    fi
    sleep 1
  done
  echo "[bvo] ERROR: $name timed out" >&2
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

# 1. Install opt_et via public install.sh
echo '[bench] {"step": 5, "stage": "install_opt_et"}'
bash scripts/install.sh --arch sm120 > "$RUN_DIR/opt_et_install.log" 2>&1
OPT_PY="$HOME/.cache/glimmer-opt/venv/bin/python"
TOK_DIR=$("$OPT_PY" -c "from muse_inference.resources import resource_path; print(resource_path('tokenizers/glimmer_1_5'))")

# 2. Install Basalt v0.11.0 + explicitly install NVIDIA CUDA 13 cuBLAS!
echo '[bench] {"step": 20, "stage": "install_basalt_and_cublas13"}'
curl -fL --retry 3 -o /tmp/basalt.tar.gz \
  "https://github.com/jesdga95/basalt/releases/download/v0.11.0/basalt-v0.11.0-linux-x64.tar.gz"
tar -C /opt/basalt --strip-components=1 -xzf /tmp/basalt.tar.gz
rm -f /tmp/basalt.tar.gz
(cd /opt/basalt && uv sync) > "$RUN_DIR/basalt_uv_sync.log" 2>&1

# Install libcublas-13-2 cleanly from NVIDIA apt repo (with fallback to nvidia-cublas wheel)
UBU_VER=$(. /etc/os-release && echo "${VERSION_ID:-24.04}" | tr -d '.')
if [ ! -f /usr/local/cuda-13.2/lib64/libcublasLt.so.13 ]; then
  echo "[bvo] Installing libcublas-13-2 for Ubuntu ${UBU_VER}..."
  curl -fL -o /tmp/cuda-keyring.deb \
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${UBU_VER}/x86_64/cuda-keyring_1.1-1_all.deb"
  dpkg -i /tmp/cuda-keyring.deb >/dev/null 2>&1
  rm -f /tmp/cuda-keyring.deb
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends libcublas-13-2 || apt-get install -y -qq --no-install-recommends libcublas-13-0 || true
fi
CUBLAS13_FILE=$(find /usr/local /usr/lib -name "libcublasLt.so.13*" 2>/dev/null | sed -n '1p' || true)
echo "[bvo] Found libcublasLt.so.13: ${CUBLAS13_FILE:-NONE}"
CUBLAS13_DIR=""
if [ -n "$CUBLAS13_FILE" ]; then
  CUBLAS13_DIR="$(dirname "$CUBLAS13_FILE")"
  echo "$CUBLAS13_DIR" > /etc/ld.so.conf.d/cuda13-cublas.conf
  ldconfig
else
  # Absolute fallback: NVIDIA pip wheel (explicitly show output so we know!)
  uv pip install --python "$OPT_PY" "nvidia-cublas"
  CUBLAS13_DIR=$(find "$HOME/.cache/glimmer-opt/venv" -name "libcublasLt.so.13*" -printf "%h\n" 2>/dev/null | sed -n '1p' || true)
  echo "[bvo] Fallback pip wheel dir: ${CUBLAS13_DIR:-NONE}"
fi
export BASALT_LD="${CUBLAS13_DIR:+$CUBLAS13_DIR:}${LD_LIBRARY_PATH:-}"
LD_LIBRARY_PATH="$BASALT_LD" /opt/basalt/bin/basalt --version | tee "$RUN_DIR/basalt_version.txt"
LD_LIBRARY_PATH="$BASALT_LD" /opt/basalt/bin/basalt doctor | tee "$RUN_DIR/basalt_doctor.txt" || true

# Download Basalt model pack
BASALT_MODEL="/opt/models/basalt/Muse-Glimmer-1.5-30B-NVFP4.basalt"
echo '[bench] {"step": 35, "stage": "download_basalt_model"}'
"$OPT_PY" - <<'PY'
from huggingface_hub import hf_hub_download
p = hf_hub_download(
    repo_id="jesdga/Muse-Glimmer-1.5-Basalt",
    filename="Muse-Glimmer-1.5-30B-NVFP4.basalt",
    local_dir="/opt/models/basalt",
)
print("Downloaded:", p, flush=True)
PY

run_suite() {
  local eng="$1" model_id="$2" no_sess="$3" do_480k="$4"
  local out_dir="$RUN_DIR/$eng"
  mkdir -p "$out_dir"
  local sess_flag=() agent256_sess_flag=()
  [ "$no_sess" = "1" ] && sess_flag=(--no-session-id) || agent256_sess_flag=(--use-sessions)
  warmup_model "$model_id" || echo "[bvo] WARNING: $eng warmup failed"
  if [ "$do_480k" = "0" ]; then
    "$OPT_PY" scripts/bench_muse.py \
      --base-url "http://127.0.0.1:$PORT" --model "$model_id" "${sess_flag[@]}" \
      --cases "short_cold,reasoning_cold,med_code" --reps 2 --warmup 1 --temperature 0.0 \
      --tag "${eng}_bench" --out "$out_dir/bench_muse.json" || echo "[bvo] WARNING: $eng bench_muse failed"
    "$OPT_PY" scripts/bench_coding_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model "$model_id" "${sess_flag[@]}" \
      --tag "${eng}_agent32k" --initial-tokens 32768 --turns 6 --temperature 0.0 --timeout 600 \
      --out "$out_dir/agent_32k.json" || echo "[bvo] WARNING: $eng agent_32k failed"
    "$OPT_PY" scripts/bench_256k_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model "$model_id" "${agent256_sess_flag[@]}" \
      --tiers "128k,240k" --tokenizer "$TOK_DIR" \
      --max-tokens 256 --reasoning-effort low --timeout 1200 \
      --out "$out_dir/longctx_256k.json" || echo "[bvo] WARNING: $eng longctx_256k failed"
  else
    "$OPT_PY" scripts/bench_256k_agent.py \
      --base-url "http://127.0.0.1:$PORT" --model "$model_id" "${agent256_sess_flag[@]}" \
      --tiers "480k" --tokenizer "$TOK_DIR" \
      --max-tokens 256 --reasoning-effort low --timeout 1500 \
      --out "$out_dir/longctx_480k.json" || echo "[bvo] NOTE: $eng 480k failed/OOM"
  fi
}

# 3. Run Basalt v0.11.0 (256K int8 KV + optional 480K nvfp4 KV)
echo '[bench] {"step": 50, "stage": "run_basalt_256k"}'
stop_server
start_vram_logger "$RUN_DIR/vram_basalt_256k.csv"
(cd /opt/basalt && LD_LIBRARY_PATH="$BASALT_LD" bin/basalt serve "$BASALT_MODEL" --port "$PORT" --kv int8 --spec 16 --max-context 262144) \
  > "$RUN_DIR/serve_basalt_256k.log" 2>&1 &
SERVER_PID=$!
if MID=$(wait_ready_and_model "basalt_256k" "$RUN_DIR/serve_basalt_256k.log" 300); then
  run_suite "basalt" "$MID" 1 0
fi
stop_server

echo '[bench] {"step": 68, "stage": "run_basalt_480k"}'
start_vram_logger "$RUN_DIR/vram_basalt_480k.csv"
(cd /opt/basalt && LD_LIBRARY_PATH="$BASALT_LD" bin/basalt serve "$BASALT_MODEL" --port "$PORT" --kv nvfp4 --spec 16 --max-context 524288) \
  > "$RUN_DIR/serve_basalt_480k.log" 2>&1 &
SERVER_PID=$!
if MID=$(wait_ready_and_model "basalt_480k" "$RUN_DIR/serve_basalt_480k.log" 300); then
  run_suite "basalt" "$MID" 1 1
fi
stop_server

# 4. Run opt_et on the exact same host
echo '[bench] {"step": 78, "stage": "run_opt_et_256k"}'
start_vram_logger "$RUN_DIR/vram_opt_et_256k.csv"
bash scripts/serve_local_24gb.sh --port "$PORT" --context 262144 > "$RUN_DIR/serve_opt_et_256k.log" 2>&1 &
SERVER_PID=$!
if MID=$(wait_ready_and_model "opt_et_256k" "$RUN_DIR/serve_opt_et_256k.log" 240); then
  run_suite "opt_et" "$MID" 0 0
fi
stop_server

echo '[bench] {"step": 88, "stage": "run_opt_et_480k"}'
start_vram_logger "$RUN_DIR/vram_opt_et_480k.csv"
bash scripts/serve_local_24gb.sh --port "$PORT" --context 524288 > "$RUN_DIR/serve_opt_et_480k.log" 2>&1 &
SERVER_PID=$!
if MID=$(wait_ready_and_model "opt_et_480k" "$RUN_DIR/serve_opt_et_480k.log" 240); then
  run_suite "opt_et" "$MID" 0 1
fi
stop_server

echo '[bench] {"step": 95, "stage": "summarize"}'
RUN_DIR="$RUN_DIR" python3 - <<'PY'
import csv, json, os, pathlib
rd = pathlib.Path(os.environ["RUN_DIR"])

def peak_vram(pattern):
    mx = 0.0
    for cp in rd.glob(pattern):
        with cp.open() as f:
            for row in csv.DictReader(f):
                try:
                    mx = max(mx, float(row.get("mem_used_mib") or 0))
                except ValueError:
                    pass
    return mx or None

out = {
    "env": (rd / "env_info.txt").read_text().strip() if (rd / "env_info.txt").exists() else "",
    "basalt_version": (rd / "basalt_version.txt").read_text().strip() if (rd / "basalt_version.txt").exists() else "",
    "engines": {},
}
for eng in ("opt_et", "basalt"):
    ed = rd / eng
    rec = {
        "peak_vram_256k_mib": peak_vram(f"vram_{eng}_256k*.csv"),
        "peak_vram_480k_mib": peak_vram(f"vram_{eng}_480k*.csv"),
        "bench_muse": None,
        "agent_32k": None,
        "longctx_256k": None,
        "longctx_480k": None,
    }
    bm = ed / "bench_muse.json"
    if bm.exists():
        d = json.loads(bm.read_text())
        rec["bench_muse"] = {
            cn: {
                "decode_tok_s": (cv.get("runs") or [{}])[0].get("decode_tok_s"),
                "steady_decode_tok_s": (cv.get("runs") or [{}])[0].get("steady_decode_tok_s"),
                "ttft_ms": (cv.get("runs") or [{}])[0].get("ttft_ms"),
                "vstep_ms": (cv.get("runs") or [{}])[0].get("verify_step_ms_p50"),
                "acc": (cv.get("runs") or [{}])[0].get("est_accepted_per_step"),
            }
            for cn, cv in (d.get("results") or {}).items()
        }
    ag = ed / "agent_32k.json"
    if ag.exists():
        rec["agent_32k"] = json.loads(ag.read_text()).get("summary")
    for fn, key in (("longctx_256k.json", "longctx_256k"), ("longctx_480k.json", "longctx_480k")):
        fp = ed / fn
        if fp.exists():
            d = json.loads(fp.read_text())
            rec[key] = {
                tier: {
                    "hits": sum(t.get("needle_hits", 0) for t in (td.get("turns") or [])),
                    "total": sum(t.get("needle_total", 0) for t in (td.get("turns") or [])),
                    "cold_ttft_s": (td.get("turns") or [{}])[0].get("ttft_s"),
                    "cold_prefill_tok_s": (td.get("turns") or [{}])[0].get("prefill_tok_s"),
                    "decode_tok_s": [t.get("decode_tok_s") for t in (td.get("turns") or [])],
                    "cached_ttft_s": [t.get("ttft_s") for t in (td.get("turns") or [])[1:]],
                }
                for tier, td in (d.get("results") or {}).items()
            }
    out["engines"][eng] = rec
(rd / "comparison_summary.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2)[:4000], flush=True)
PY
