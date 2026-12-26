#!/usr/bin/env bash
# Zero-Python out-of-the-box smoke test for glimmer-serve on a clean Vast.ai GPU.
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR required}}"
WORK_DIR="${WORK:-/work}"
mkdir -p "$RUN_DIR"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq --no-install-recommends curl ca-certificates tar jq >/dev/null

echo '[oob] {"step": 5, "stage": "unpack_bundle"}'
mkdir -p /opt/glimmer-serve
tar -xzf "$WORK_DIR/data/native/glimmer-serve-c20-linux-x86_64-glibc234.tar.gz" -C /opt/glimmer-serve --strip-components=1
ls -lh /opt/glimmer-serve /opt/glimmer-serve/workers
ldd /opt/glimmer-serve/glimmer-serve

echo '[oob] {"step": 15, "stage": "info"}'
/opt/glimmer-serve/glimmer-serve info | tee "$RUN_DIR/info.json"

echo '[oob] {"step": 20, "stage": "pull"}'
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
/opt/glimmer-serve/glimmer-serve pull --skip-worker

echo '[oob] {"step": 50, "stage": "serve"}'
/opt/glimmer-serve/glimmer-serve serve --port 8000 --concurrency 1 > "$RUN_DIR/serve.log" 2>&1 &
PID=$!
trap 'kill -TERM "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true' EXIT

for i in $(seq 1 180); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "[oob] ERROR: glimmer-serve exited early!" >&2
    cat "$RUN_DIR/serve.log" >&2
    exit 1
  fi
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "[oob] ready in ${i}s"
    break
  fi
  sleep 1
done

echo '[oob] {"step": 65, "stage": "test_health_models"}'
curl -fsS http://127.0.0.1:8000/health | tee "$RUN_DIR/health.json"
echo ""
curl -fsS http://127.0.0.1:8000/v1/models | tee "$RUN_DIR/models.json"
echo ""

echo '[oob] {"step": 75, "stage": "test_nonstream_and_session"}'
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"glimmer_1_5","session_id":"oob1","temperature":0.0,"max_tokens":128,"messages":[{"role":"user","content":"What is 17 * 23? Answer with just the number."}]}' \
  | tee "$RUN_DIR/nonstream_t1.json"
echo ""
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"glimmer_1_5","session_id":"oob1","temperature":0.0,"max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23? Answer with just the number."},{"role":"assistant","content":"391"},{"role":"user","content":"Add 19 to that."}]}' \
  | tee "$RUN_DIR/nonstream_t2.json"
echo ""

echo '[oob] {"step": 85, "stage": "test_stream_sse"}'
curl -fsS -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"glimmer_1_5","stream":true,"stream_options":{"include_usage":true},"temperature":0.0,"max_tokens":96,"messages":[{"role":"user","content":"Say hello in one sentence."}]}' \
  > "$RUN_DIR/stream.sse"
grep -q "\[DONE\]" "$RUN_DIR/stream.sse"
tail -n 6 "$RUN_DIR/stream.sse"

echo '[oob] {"step": 92, "stage": "test_tool_call"}'
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"glimmer_1_5","temperature":0.0,"max_tokens":256,"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"messages":[{"role":"user","content":"Call get_weather for Seattle."}]}' \
  | tee "$RUN_DIR/tool_call.json"
echo ""

echo '[oob] {"step": 98, "stage": "verify_assertions"}'
jq -e '.status == "ok"' "$RUN_DIR/health.json" >/dev/null
jq -e '.usage.prompt_tokens_details.cached_tokens > 0' "$RUN_DIR/nonstream_t2.json" >/dev/null
echo '[oob] {"step": 100, "stage": "done"}'
