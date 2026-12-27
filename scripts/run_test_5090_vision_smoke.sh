#!/usr/bin/env bash
# Zero-Python glimmer-serve live vision + text smoke test on RTX 5090
# against artifacts/glimmer15-f6-vision-sm120-v1.
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR required}}"
WORK_DIR="${WORK:-/work}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ARCH="${MUSE_OPT_VISION_ARCH:-sm120}"
ARTIFACT_NAME="${MUSE_OPT_VISION_ARTIFACT:-glimmer15-f6-vision-sm120-v1}"
MODEL_DIR="/opt/glimmer-home/models/${ARCH}"
mkdir -p "$RUN_DIR" "$MODEL_DIR"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq --no-install-recommends curl ca-certificates tar jq >/dev/null

echo '[vis] {"step": 5, "stage": "download_attested_v13_release"}'
mkdir -p /opt/glimmer-serve
curl -fsSL "https://github.com/rje/muse-opt/releases/download/v1.3-frontier/glimmer-serve-c20-linux-x86_64-glibc234.tar.gz" -o /tmp/glimmer-serve.tar.gz
tar -xzf /tmp/glimmer-serve.tar.gz -C /opt/glimmer-serve --strip-components=1
rm -f /tmp/glimmer-serve.tar.gz
ls -lh /opt/glimmer-serve /opt/glimmer-serve/workers

echo '[vis] {"step": 10, "stage": "pull_tokenizer"}'
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
/opt/glimmer-serve/glimmer-serve pull --skip-model --skip-worker --home /opt/glimmer-home

echo '[vis] {"step": 15, "stage": "download_vision_model"}'
python3 -c "import boto3" >/dev/null 2>&1 || python3 -m pip install -q --break-system-packages boto3 || python3 -m pip install -q boto3
MODEL_DIR="$MODEL_DIR" ARTIFACT_NAME="$ARTIFACT_NAME" PYTHONPATH="$REPO_ROOT/src" python3 - <<'PY'
import os, pathlib
from cloudrun import b2
from cloudrun.creds import B2Creds

dst = pathlib.Path(os.environ["MODEL_DIR"])
art = os.environ["ARTIFACT_NAME"]
root = os.environ.get("CLOUDRUN_ROOT", "").strip("/")
prefix = f"{root}/artifacts/{art}" if root else f"artifacts/{art}"
bucket = os.environ["CLOUDRUN_BUCKET"]
creds = B2Creds(
    key_id=os.environ["CLOUDRUN_B2_KEY_ID"],
    app_key=os.environ["CLOUDRUN_B2_APPLICATION_KEY"],
    endpoint=os.environ["CLOUDRUN_B2_ENDPOINT"],
)
s3 = b2.client(creds)
resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix + "/")
for obj in resp.get("Contents", []):
    key = obj["Key"]
    fname = key.rsplit("/", 1)[-1]
    out = dst / fname
    if out.exists() and out.stat().st_size == obj["Size"]:
        print(f"Already present: {fname}", flush=True)
        continue
    print(f"Downloading {fname} ({obj['Size']/1e9:.2f} GB)...", flush=True)
    s3.download_file(bucket, key, str(out), Config=b2._transfer_config())
PY
ls -lh "$MODEL_DIR" | tee "$RUN_DIR/model_files.txt"

echo '[vis] {"step": 40, "stage": "start_glimmer_serve"}'
/opt/glimmer-serve/glimmer-serve serve \
  --home /opt/glimmer-home \
  --arch "$ARCH" \
  --vision \
  --no-auto-pull \
  --port 8000 \
  --concurrency 1 \
  > "$RUN_DIR/serve.log" 2>&1 &
PID=$!
trap 'kill -TERM "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true' EXIT

for i in $(seq 1 240); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "[vis] ERROR: glimmer-serve exited early!" >&2
    cat "$RUN_DIR/serve.log" >&2
    exit 1
  fi
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "[vis] ready in ${i}s"
    break
  fi
  sleep 1
done

curl -fsS http://127.0.0.1:8000/health | tee "$RUN_DIR/health.json"
echo ""

echo '[vis] {"step": 60, "stage": "test_vision_and_text"}'
OUT_JSON="$RUN_DIR/vision_summary.json" REPO_ROOT="$REPO_ROOT" python3 - <<'PY'
import base64, json, os, struct, time, urllib.request, zlib
import sys

def make_png_rgb(w: int, h: int, pixel_fn) -> bytes:
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            r, g, b = pixel_fn(x, y)
            raw.extend((r, g, b))
    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")

red_png = make_png_rgb(64, 64, lambda x, y: (240, 20, 20))
blue_x_png = make_png_rgb(
    64, 64,
    lambda x, y: (255, 255, 255) if (abs(x - y) <= 3 or abs(x + y - 63) <= 3) else (20, 40, 235),
)

def post_chat(payload: dict, timeout: int = 180) -> tuple[dict, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode()), time.perf_counter() - t0

def b64_uri(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()

health = json.loads(urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=10).read().decode())
out = {"health": health, "vision_tests": {}}

for name, png, prompt in [
    ("solid_red", red_png, "What single color fills this image? Reply in one short sentence."),
    ("blue_white_cross", blue_x_png, "Describe the background color and the shape drawn on it in one short sentence."),
]:
    resp, dt = post_chat({
        "model": "glimmer_1_5",
        "temperature": 0.0,
        "max_tokens": 192,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": b64_uri(png)}},
                {"type": "text", "text": prompt},
            ],
        }],
    })
    msg = resp["choices"][0]["message"]
    out["vision_tests"][name] = {
        "elapsed_s": round(dt, 3),
        "content": msg.get("content", ""),
        "reasoning": msg.get("reasoning_content", "")[:240],
        "usage": resp.get("usage", {}),
    }
    print(f"[{name}] {dt:.2f}s content={msg.get('content', '')!r}", flush=True)

# Text speed regression check via bench_muse.py
sys.path.insert(0, os.path.join(os.environ["REPO_ROOT"], "scripts"))
import subprocess
bp = os.path.join(os.environ["REPO_ROOT"], "scripts/bench_muse.py")
bench_out = os.path.join(os.path.dirname(os.environ["OUT_JSON"]), "text_bench.json")
subprocess.run(
    [sys.executable, bp, "--base-url", "http://127.0.0.1:8000", "--model", "glimmer_1_5",
     "--cases", "short_cold,med_code", "--reps", "1", "--warmup", "1", "--temperature", "0.0",
     "--tag", "f6_vision_text", "--out", bench_out],
    check=False,
)
if os.path.exists(bench_out):
    bd = json.loads(open(bench_out).read())
    out["text_bench"] = {
        k: {
            "decode_tok_s": v.get("decode_tok_s_p50"),
            "vstep_ms": v.get("verify_step_ms_p50"),
            "ttft_ms": v.get("ttft_p50_ms"),
        }
        for k, v in bd.get("results", {}).items()
    }

with open(os.environ["OUT_JSON"], "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2), flush=True)
PY

jq -e '.health.supports_image == true' "$RUN_DIR/vision_summary.json" >/dev/null
echo '[vis] {"step": 100, "stage": "done"}'
