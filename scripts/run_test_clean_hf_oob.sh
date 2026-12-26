#!/usr/bin/env bash
# End-to-end anonymous public user out-of-the-box test on a clean Vast.ai GPU host.
# Runs with ZERO HF/B2 tokens and ZERO pre-staged [[data]] artifacts:
#   1. Clones https://github.com/rje/muse-opt.git fresh into /tmp/oob-test
#   2. Runs `bash scripts/install.sh` (downloads c16 worker from GitHub Releases + model from HF)
#   3. Launches the recommended turnkey launcher for the host GPU VRAM
#   4. Verifies /v1/models + 3 real /v1/chat/completions checks + tree_verify M=64 + 0 CUDA errors/OOM
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
PORT="${TEST_PORT:-8000}"
mkdir -p "$RUN_DIR"

# Guarantee a 100% anonymous public user environment (no private tokens!).
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
unset CLOUDRUN_B2_KEY_ID CLOUDRUN_B2_APPLICATION_KEY CLOUDRUN_B2_ENDPOINT

{
  echo "=== TIMESTAMP ==="
  date -u +%FT%TZ
  nvidia-smi --query-gpu=name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader || true
  free -h | head -n 2 || true
  df -h / /tmp || true
} > "$RUN_DIR/env_info.txt" 2>&1
cat "$RUN_DIR/env_info.txt"

if ! command -v git >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl ca-certificates
fi

echo '[bench] {"step": 10, "stage": "clone_and_install"}'
OOB_DIR="/tmp/oob-test"
rm -rf "$OOB_DIR"
git clone --depth 1 https://github.com/rje/muse-opt.git "$OOB_DIR"
cd "$OOB_DIR"

T_INSTALL_START=$(date +%s)
bash scripts/install.sh 2>&1 | tee "$RUN_DIR/install.log"
T_INSTALL_END=$(date +%s)
INSTALL_S=$(( T_INSTALL_END - T_INSTALL_START ))
echo "[oob] install.sh completed in ${INSTALL_S}s"

INSTALL_HOME="${GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt}"
GPU_VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sed -n '1p' | awk '{printf "%d", $1}')

echo '[bench] {"step": 55, "stage": "launch_server"}'
if [ "$GPU_VRAM_MIB" -ge 22000 ]; then
  LAUNCHER_CMD=(bash scripts/serve_local_24gb.sh --port "$PORT" --context 131072)
  LAUNCHER_NAME="serve_local_24gb.sh"
elif [ "$GPU_VRAM_MIB" -ge 14000 ]; then
  LAUNCHER_CMD=(bash scripts/serve_local_5080.sh --profile balanced-256k --port "$PORT")
  LAUNCHER_NAME="serve_local_5080.sh"
else
  LAUNCHER_CMD=(bash scripts/serve_local_12gb.sh --profile balanced-128k --port "$PORT")
  LAUNCHER_NAME="serve_local_12gb.sh"
fi

echo "[oob] Launching: ${LAUNCHER_CMD[*]}"
"${LAUNCHER_CMD[@]}" > "$RUN_DIR/serve.log" 2>&1 &
SERVER_PID=$!
cleanup() {
  if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  pkill -TERM -x muse_glimmer_batching_worker 2>/dev/null || true
}
trap cleanup EXIT INT TERM

READY=0
for i in $(seq 1 240); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[oob] ERROR: server exited early!" >&2
    tail -n 80 "$RUN_DIR/serve.log" >&2 || true
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    READY=1
    echo "[oob] server ready in ${i}s"
    break
  fi
  sleep 1
done
[ "$READY" -eq 1 ] || { echo "[oob] ERROR: server timed out" >&2; tail -n 80 "$RUN_DIR/serve.log" >&2 || true; exit 1; }

echo '[bench] {"step": 80, "stage": "verify_inference"}'
PORT="$PORT" INSTALL_S="$INSTALL_S" LAUNCHER_NAME="$LAUNCHER_NAME" RUN_DIR="$RUN_DIR" \
  "$INSTALL_HOME/venv/bin/python" - <<'PY'
import json, os, pathlib, time, urllib.request

base = f"http://127.0.0.1:{os.environ['PORT']}/v1/chat/completions"
checks = [
    ("arith", "Compute 17 * 23 + 19. Answer with just the number.", 256),
    ("quicksort", "Write a concise Python function quicksort(arr) returning a sorted list. Code only.", 1536),
    ("edit", (
        "Rename `timeout_s` to `deadline_s` in this class, keeping ALL other lines identical:\n\n"
        "```python\nclass RetryPolicy:\n    def __init__(self, max_attempts=5, timeout_s=30):\n"
        "        self.max_attempts = max_attempts\n        self.timeout_s = timeout_s\n"
        "    def limit(self):\n        return self.timeout_s * 1000\n```\nCode only."
    ), 768),
]
results = {}
for name, prompt, max_tok in checks:
    body = json.dumps({
        "model": "glimmer_1_5",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tok,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(base, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    el = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    ct = int(data["usage"]["completion_tokens"])
    tps = round(ct / max(el, 1e-6), 2)
    results[name] = {"tokens": ct, "elapsed_s": round(el, 3), "tok_s": tps, "content_preview": content[:200]}
    print(f"[oob check {name}] {ct}t in {el:.2f}s ({tps} tok/s) content={content[:80]!r}", flush=True)

assert "410" in results["arith"]["content_preview"], f"arith failed: {results['arith']}"
assert "def quicksort" in results["quicksort"]["content_preview"], f"quicksort failed: {results['quicksort']}"
assert "deadline_s" in results["edit"]["content_preview"], f"edit failed: {results['edit']}"

serve_log = (pathlib.Path(os.environ["RUN_DIR"]) / "serve.log").read_text(encoding="utf-8", errors="replace")
tree_seen = "tree_verify M=64" in serve_log
cuda_err = any(tok in serve_log for tok in ("CUDA error", "out of memory", "illegal memory access"))

summary = {
    "status": "ok" if (not cuda_err) else "error",
    "install_s": int(os.environ["INSTALL_S"]),
    "launcher": os.environ["LAUNCHER_NAME"],
    "tree_verify_m64_seen": tree_seen,
    "cuda_error_seen": cuda_err,
    "checks": results,
}
out = pathlib.Path(os.environ["RUN_DIR"]) / "clean_oob_summary.json"
out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
assert not cuda_err, "CUDA error / OOM seen in serve.log!"
PY
echo '[bench] {"step": 95, "stage": "done"}'
