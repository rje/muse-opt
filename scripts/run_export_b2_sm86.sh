#!/usr/bin/env bash
# Wave 2 B2-1: Export native sm_86 Muse Glimmer 1.5 with:
#   - QAT fractional_q4 target (meta-models/Muse-Glimmer-1.5-30B-INT4 -> 8da4w)
#   - QAT fractional_q4 DFlash-2 drafter (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant -> q4_zpf16_a8!)
#   - --kv-cache-dtype q4_gs32_zpf16 (sequence layout, max-kv-seqs=8)
#   - Native sm_86 AOTI SASS + Triton autotune (removes compute_80 PTX fallback on RTX 3090!)
#   - Uploads to B2 artifacts/glimmer15-b2-sm86/ BEFORE running smoke test with workers/b2 --dflash
#
# Usage:
#   bash scripts/run_export_b2_sm86.sh <run_dir> <tag>
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-export-sm86-b2}"
PORT="${MUSE_PORT:-8000}"

ET_SHA="3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574"
ET_DIR="/opt/executorch"
EXP_VENV="/opt/venvs/export"
EXP_PY="$EXP_VENV/bin/python"
MUSE_VENV="/opt/venvs/muse"
MUSE_PY="$MUSE_VENV/bin/python"
EVAL_VENV="/opt/venvs/eval"
FLATC_BUILD="/opt/flatc-build"
SRC_TARGET="/opt/models/Muse-Glimmer-1.5-30B-INT4"
SRC_DRAFT="/opt/models/Muse-Glimmer-1.5-30B-INT4-assistant"
ARTIFACT_NAME="${B2_ARTIFACT_NAME:-glimmer15-b2-sm86-v6}"
DRAFT_QUANT="${MUSE_OPT_DRAFT_QUANT:-w4a16}"
MAX_SEQ_LEN="${MUSE_OPT_MAX_SEQ_LEN:-131072}"
export MUSE_OPT_DRAFT_QUANT="$DRAFT_QUANT"
CONVERTED_TARGET="/opt/models/glimmer-1.5-8da4w"
EXPORT_DIR="/opt/export/$ARTIFACT_NAME"

mkdir -p "$RUN_DIR" /opt/models /opt/export

{
  echo "=== TIMESTAMP ==="
  date -u +%FT%TZ
  echo "=== TAG ==="
  echo "$TAG"
  echo "=== GPU ==="
  nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader || true
  nvidia-smi | grep -i "CUDA Version" || true
  echo "=== CPU/RAM/DISK ==="
  nproc
  free -h | head -n 2
  df -h / /opt /workspace 2>/dev/null || true
} > "$RUN_DIR/env_info.txt" 2>&1
cat "$RUN_DIR/env_info.txt"

# ==============================================================================
# Stage 0: CUDA 13.2 toolkit + build tools
# ==============================================================================
echo '[bench] {"step": 5, "stage": "install_cuda132"}'
export DEBIAN_FRONTEND=noninteractive
for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list; do
  [ -f "$f" ] && sed -i 's|http://mirror\.rabisu\.com/ubuntu|http://archive.ubuntu.com/ubuntu|g' "$f" || true
done
UBU_VER=$(. /etc/os-release && echo "${VERSION_ID:-24.04}" | tr -d '.')
if ! dpkg -s cuda-keyring >/dev/null 2>&1; then
  python -c "import urllib.request; urllib.request.urlretrieve('https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${UBU_VER}/x86_64/cuda-keyring_1.1-1_all.deb', '/tmp/cuda-keyring.deb')" \
    && dpkg -i /tmp/cuda-keyring.deb >/dev/null 2>&1 \
    && rm -f /tmp/cuda-keyring.deb
fi
if [ ! -x /usr/local/cuda-13.2/bin/nvcc ]; then
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    git cmake ninja-build build-essential pkg-config \
    cuda-nvcc-13-2 cuda-cudart-dev-13-2 libcublas-dev-13-2 cuda-cccl-13-2 cuda-nvml-dev-13-2
fi
export CUDA_HOME="/usr/local/cuda-13.2"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version | tail -n 2

# ==============================================================================
# Stage 1: Isolated /opt/venvs/export with torch 2.15 + cu132
# ==============================================================================
echo '[bench] {"step": 15, "stage": "setup_export_venv"}'
if ! command -v uv >/dev/null 2>&1; then
  python -m pip install -q --break-system-packages uv || python -m pip install -q uv
fi
if [ ! -x "$EXP_PY" ]; then
  uv venv --python 3.12 "$EXP_VENV" || uv venv --python ">=3.11" "$EXP_VENV"
fi
if ! "$EXP_PY" -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda)" >/dev/null 2>&1; then
  uv pip install --python "$EXP_PY" "torch==2.15.0" --index-url https://download.pytorch.org/whl/cu132 \
    || uv pip install --python "$EXP_PY" --pre "torch==2.15.0.dev20261129" --index-url https://download.pytorch.org/whl/nightly/cu132 \
    || uv pip install --python "$EXP_PY" --pre torch --index-url https://download.pytorch.org/whl/nightly/cu132
fi
uv pip install --python "$EXP_PY" \
  torchao safetensors huggingface_hub gguf flatbuffers "numpy>=2.0.0" \
  pyyaml ruamel.yaml sympy tabulate "typing-extensions>=4.10.0" \
  packaging setuptools "cmake>=3.28" ninja boto3
"$EXP_PY" -c "import torch, torchao, boto3; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'torchao', torchao.__version__, 'boto3', boto3.__version__, 'cc', torch.cuda.get_device_capability(0))" \
  | tee "$RUN_DIR/export_torch_info.txt"

# ==============================================================================
# Stage 1b: B2 upload preflight (prove SDK + write/delete auth BEFORE 58m compile)
# ==============================================================================
echo '[bench] {"step": 20, "stage": "b2_upload_preflight"}'
ARTIFACT_NAME="$ARTIFACT_NAME" PYTHONPATH="/workspace/code/src" "$EXP_PY" - <<'PY'
import os
from cloudrun import b2
from cloudrun.creds import B2Creds

root = os.environ.get("CLOUDRUN_ROOT", "").strip("/")
prefix = f"{root}/artifacts/{os.environ['ARTIFACT_NAME']}" if root else f"artifacts/{os.environ['ARTIFACT_NAME']}"
bucket = os.environ["CLOUDRUN_BUCKET"]
creds = B2Creds(
    key_id=os.environ["CLOUDRUN_B2_KEY_ID"],
    app_key=os.environ["CLOUDRUN_B2_APPLICATION_KEY"],
    endpoint=os.environ["CLOUDRUN_B2_ENDPOINT"],
)
s3 = b2.client(creds)
sentinel = f"{prefix}/.preflight"
s3.put_object(Bucket=bucket, Key=sentinel, Body=b"ok")
s3.delete_object(Bucket=bucket, Key=sentinel)
print(f"B2 upload preflight passed -> s3://{bucket}/{prefix}/", flush=True)
PY

# ==============================================================================
# Stage 2: Clone ExecuTorch @ pinned SHA, patch --draft-torchao, build flatc + minimal SDK
# ==============================================================================
echo '[bench] {"step": 25, "stage": "prepare_executorch"}'
if [ ! -d "$ET_DIR/.git" ]; then
  git init "$ET_DIR"
  git -C "$ET_DIR" remote add origin https://github.com/pytorch/executorch.git
  git -C "$ET_DIR" fetch --depth 1 origin "$ET_SHA"
  git -C "$ET_DIR" checkout FETCH_HEAD
fi
if [ ! -f "$ET_DIR/third-party/flatbuffers/CMakeLists.txt" ]; then
  git -C "$ET_DIR" submodule update --init --depth 1 third-party/flatbuffers
fi

# Reset and apply export patch (default: Wave 2 b2; override via MUSE_OPT_EXPORT_PATCHER)
EXPORT_PATCHER="${MUSE_OPT_EXPORT_PATCHER:-scripts/patch_executorch_export_b2.py}"
git -C "$ET_DIR" checkout -- \
  examples/models/muse-glimmer/loaders/dflash_loader.py \
  examples/models/muse-glimmer/source_transformations/cuda.py \
  examples/models/muse-glimmer/source_transformations/torchao_8da4w.py \
  examples/models/muse-glimmer/model/model.py \
  examples/models/muse-glimmer/export/export_solo.py \
  examples/models/muse-glimmer/export/export_dflash.py \
  extension/llm/cache/update_and_attend.py \
  backends/cuda/triton/kernels/sdpa_varlen.py \
  backends/cuda/passes/lower_offgraph_kv.py \
  backends/cuda/triton/kernels/int8_act_quant.py \
  backends/cuda/q4_zpf16_a8_linear.py
rm -f "$ET_DIR/backends/cuda/triton/kernels/fq4_w4a16_gemm.py" \
  "$ET_DIR/backends/cuda/triton/kernels/w8a16_conv_proj.py"
echo "[export] applying patcher: $EXPORT_PATCHER (MUSE_OPT_DRAFT_QUANT=$DRAFT_QUANT)"
python "$EXPORT_PATCHER" "$ET_DIR"
git -C "$ET_DIR" diff > "$RUN_DIR/executorch_export_b2.patch"

export PATH="$EXP_VENV/bin:$PATH"
if [ ! -x "$FLATC_BUILD/flatc" ]; then
  cmake -S "$ET_DIR/third-party/flatbuffers" -B "$FLATC_BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DFLATBUFFERS_BUILD_TESTS=OFF -DFLATBUFFERS_BUILD_FLATC=ON
  cmake --build "$FLATC_BUILD" --target flatc --parallel "$(nproc)"
fi
export FLATC_EXECUTABLE="$FLATC_BUILD/flatc"

SDK_PY="/opt/export-python"
SDK_EGG="/opt/export-egg"
mkdir -p "$SDK_PY" "$SDK_EGG"
(
  cd "$ET_DIR"
  EXECUTORCH_BUILD_MINIMAL=ON "$EXP_PY" setup.py egg_info --egg-base "$SDK_EGG" build_py --build-lib "$SDK_PY" \
    > "$RUN_DIR/sdk_build.log" 2>&1
)
export PYTHONPATH="$SDK_PY:$ET_DIR/src"
"$EXP_PY" -c "import torch; from executorch.exir import to_edge; p = to_edge(torch.export.export(torch.nn.ReLU(), (torch.randn(2, 3),))).to_executorch(); assert len(p.buffer) > 8; print('ExecuTorch serialization preflight passed')"

echo '[bench] {"step": 30, "stage": "f3_triton_preflight"}'
if [ "${MUSE_OPT_F3_PREFLIGHT_TEST:-0}" = "1" ]; then
  MUSE_OPT_PREFLIGHT_KV_DTYPE=q4_gs32_zpf16 "$EXP_PY" scripts/test_f3_triton_kernels_gpu.py > "$RUN_DIR/f3_preflight.log" 2>&1 || {
    echo "[export_b2] ERROR: f3_triton_preflight failed:" >&2
    cat "$RUN_DIR/f3_preflight.log" >&2 || true
    exit 1
  }
  cat "$RUN_DIR/f3_preflight.log"
fi

# ==============================================================================
# Stage 3: Download official QAT fractional_q4 target + assistant
# ==============================================================================
echo '[bench] {"step": 35, "stage": "download_hf_checkpoints"}'
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
"$EXP_PY" - <<PY
from huggingface_hub import snapshot_download
for repo, dst in [
    ("meta-models/Muse-Glimmer-1.5-30B-INT4", "${SRC_TARGET}"),
    ("meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", "${SRC_DRAFT}"),
]:
    print(f"Downloading {repo} -> {dst} ...", flush=True)
    snapshot_download(repo_id=repo, local_dir=dst)
print("Downloads complete.", flush=True)
PY

# ==============================================================================
# Stage 4: Convert target checkpoint -> /opt/models/glimmer-1.5-8da4w
# ==============================================================================
if [ ! -f "$CONVERTED_TARGET/model.pt" ]; then
  echo '[bench] {"step": 45, "stage": "convert_target_checkpoint"}'
  (
    cd "$ET_DIR"
    "$EXP_PY" -u -m executorch.examples.models.muse_glimmer.loaders.convert_hf_checkpoint \
      --checkpoint-dir "$SRC_TARGET" \
      --output-dir "$CONVERTED_TARGET" \
      > "$RUN_DIR/convert_target.log" 2>&1
  ) || { echo "[export_b2] ERROR: convert_hf_checkpoint failed; tail:"; tail -n 60 "$RUN_DIR/convert_target.log"; exit 1; }
  tail -n 15 "$RUN_DIR/convert_target.log"
fi

# Stage 4b: Optional Vision projector (--mmproj)
MMPROJ_FLAG=""
if [ -n "${MUSE_OPT_MMPROJ_REPO:-}" ] && [ -n "${MUSE_OPT_MMPROJ_FILE:-}" ]; then
  MMPROJ_DIR="/opt/models/src-mmproj"
  mkdir -p "$MMPROJ_DIR"
  echo "[export_b2] downloading vision projector ${MUSE_OPT_MMPROJ_REPO}/${MUSE_OPT_MMPROJ_FILE}..."
  MMPROJ_PATH=$(HF_HUB_DISABLE_XET=1 "$EXP_PY" - <<PY
from huggingface_hub import hf_hub_download
p = hf_hub_download(
    repo_id="${MUSE_OPT_MMPROJ_REPO}",
    filename="${MUSE_OPT_MMPROJ_FILE}",
    local_dir="${MMPROJ_DIR}",
)
print(p)
PY
)
  echo "[export_b2] mmproj=${MMPROJ_PATH}"
  MMPROJ_FLAG="--mmproj ${MMPROJ_PATH} --max-vision-patches ${MUSE_OPT_MAX_VISION_PATCHES:-4096}"
  if [ "${MUSE_OPT_VISION_POS_EMB_IJ:-0}" = "1" ]; then
    MMPROJ_FLAG="${MMPROJ_FLAG} --vision-pos-emb-ij"
  fi
fi

# ==============================================================================
# Stage 5: Run export_dflash (target 8da4w + draft q4_zpf16_a8 + q4_gs32_zpf16 KV, native sm_86)
# ==============================================================================
EP_NUM="${CLOUDRUN_EPISODE:-0}"
EXP_LOG="$RUN_DIR/export_dflash_ep${EP_NUM}.log"
if [ ! -f "$EXPORT_DIR/model.pte" ] || [ ! -f "$EXPORT_DIR/aoti_cuda_blob.ptd" ]; then
  echo '[bench] {"step": 60, "stage": "export_dflash_sm86"}'
  rm -rf "$EXPORT_DIR" && mkdir -p "$EXPORT_DIR"
  T0=$(date +%s)
  (
    cd "$ET_DIR"
    PYTHONUNBUFFERED=1 "$EXP_PY" -u -m executorch.examples.models.muse_glimmer.export.export_dflash \
      --target-torchao "$CONVERTED_TARGET" \
      --draft-torchao "$SRC_DRAFT" \
      --backend cuda \
      --activation-dtype bfloat16 \
      --use-offgraph-kv-cache \
      --kv-layout sequence \
      --max-kv-seqs 8 \
      --kv-cache-dtype q4_gs32_zpf16 \
      --max-step-tokens 4096 \
      --max-draft-owners 2 \
      ${MMPROJ_FLAG} \
      --forward-sizes 1,16,32 \
      --max-seq-len "$MAX_SEQ_LEN" \
      --output-dir "$EXPORT_DIR"
  ) > "$EXP_LOG" 2>&1 &
  EXP_PID=$!

  PREV_BYTES=-1
  PREV_CPU=-1
  STALL_COUNT=0
  HB_STEP=60
  while kill -0 "$EXP_PID" 2>/dev/null; do
    sleep 120
    if ! kill -0 "$EXP_PID" 2>/dev/null; then
      break
    fi
    NOW=$(date +%s)
    ELAPSED=$(( NOW - T0 ))
    CUR_BYTES=$(wc -c < "$EXP_LOG" 2>/dev/null || echo 0)
    CUR_CPU=$(python - "$EXP_PID" <<'PY'
import os, sys
root_pid = int(sys.argv[1])
children = {}
for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    pid = int(entry)
    try:
        with open(f"/proc/{pid}/stat", "r") as f:
            raw = f.read()
        rp = raw.rfind(")")
        parts = raw[rp + 2:].split()
        ppid = int(parts[1])
        ticks = int(parts[11]) + int(parts[12])
        children.setdefault(ppid, []).append((pid, ticks))
    except OSError:
        continue
ticks_by_pid = {}
for ppid, items in children.items():
    for pid, ticks in items:
        ticks_by_pid[pid] = ticks
stack = [root_pid]
seen = set()
total = 0
while stack:
    p = stack.pop()
    if p in seen:
        continue
    seen.add(p)
    total += ticks_by_pid.get(p, 0)
    for cpid, _ in children.get(p, []):
        stack.append(cpid)
print(total)
PY
)
    GPU_LINE=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 || echo "0, 0")
    GPU_UTIL=$(echo "$GPU_LINE" | cut -d',' -f1 | tr -d ' ')
    GPU_MEM=$(echo "$GPU_LINE" | cut -d',' -f2 | tr -d ' ')
    CLK_TCK=$(getconf CLK_TCK 2>/dev/null || echo 100)
    CPU_S=$(( CUR_CPU / CLK_TCK ))

    PROGRESS=0
    if [ "$CUR_BYTES" != "$PREV_BYTES" ] || [ "$CUR_CPU" != "$PREV_CPU" ]; then
      PROGRESS=1
    elif [ "${GPU_UTIL:-0}" -gt 0 ] 2>/dev/null; then
      PROGRESS=1
    fi
    PREV_BYTES="$CUR_BYTES"
    PREV_CPU="$CUR_CPU"

    if [ "$PROGRESS" -eq 1 ]; then
      STALL_COUNT=0
      HB_STEP=$(( 60 + ELAPSED / 180 ))
      [ "$HB_STEP" -gt 83 ] && HB_STEP=83
      echo "[bench] {\"step\": $HB_STEP, \"stage\": \"export_dflash_alive\", \"elapsed_s\": $ELAPSED, \"log_bytes\": $CUR_BYTES, \"cpu_s\": $CPU_S, \"gpu_util\": ${GPU_UTIL:-0}, \"gpu_mem_mb\": ${GPU_MEM:-0}}"
      tail -n 3 "$EXP_LOG" | sed 's/^/[export_tail] /' || true
    else
      STALL_COUNT=$(( STALL_COUNT + 1 ))
      echo "[export_b2] WARNING: no progress detected (${STALL_COUNT}/8 x 120s); log_bytes=$CUR_BYTES cpu_s=$CPU_S gpu_util=${GPU_UTIL:-0}"
      if [ "$STALL_COUNT" -ge 8 ]; then
        echo "[export_b2] ERROR: export_dflash genuinely stalled for 16 min; killing PID $EXP_PID" >&2
        kill -TERM "$EXP_PID" 2>/dev/null || true
        sleep 5
        kill -KILL "$EXP_PID" 2>/dev/null || true
        wait "$EXP_PID" 2>/dev/null || true
        tail -n 120 "$EXP_LOG" >&2 || true
        exit 1
      fi
    fi
  done

  set +e
  wait "$EXP_PID"
  EXP_RC=$?
  set -e
  if [ "$EXP_RC" -ne 0 ]; then
    echo "[export_b2] ERROR: export_dflash failed (rc=$EXP_RC); tail:"
    tail -n 120 "$EXP_LOG" || true
    exit "$EXP_RC"
  fi
  EXPORT_SEC=$(( $(date +%s) - T0 ))
  echo "[export_b2] export_dflash completed in ${EXPORT_SEC}s"
  grep -E "replaced .* 8da4w draft linears|Exported|Saved|q4_gs32" "$EXP_LOG" | tail -n 20 || true
  ls -lh "$EXPORT_DIR"
fi

if [ -n "$MMPROJ_FLAG" ] && [ ! -f "$EXPORT_DIR/pos_embed.bin" ]; then
  echo "[export_b2] ERROR: vision export requested but pos_embed.bin is missing in $EXPORT_DIR!" >&2
  exit 1
fi

# Verify all 36 drafter linears were replaced with the requested mode
if ! cat "$RUN_DIR"/export_dflash_ep*.log 2>/dev/null | grep -qE "replaced 36 8da4w draft linears with (${DRAFT_QUANT}|q4_zpf16_a8)"; then
  echo "[export_b2] ERROR: expected 'replaced 36 8da4w draft linears with ${DRAFT_QUANT}' in export_dflash_ep*.log!" >&2
  grep -i "replaced\|draft linear" "$RUN_DIR"/export_dflash_ep*.log 2>/dev/null | tail -n 20 || true
  exit 1
fi

# ==============================================================================
# Stage 6: Upload artifact to B2 artifacts/${ARTIFACT_NAME} BEFORE smoke test
# ==============================================================================
echo '[bench] {"step": 85, "stage": "upload_artifact_b2"}'
EXPORT_DIR="$EXPORT_DIR" RUN_DIR="$RUN_DIR" TAG="$TAG" ARTIFACT_NAME="$ARTIFACT_NAME" DRAFT_QUANT="$DRAFT_QUANT" MAX_SEQ_LEN="$MAX_SEQ_LEN" PYTHONPATH="/workspace/code/src" "$EXP_PY" - <<'PY'
import hashlib, json, os, pathlib, subprocess, time
from cloudrun import b2
from cloudrun.creds import B2Creds

export_dir = pathlib.Path(os.environ["EXPORT_DIR"])
run_dir = pathlib.Path(os.environ["RUN_DIR"])
root = os.environ.get("CLOUDRUN_ROOT", "").strip("/")
prefix = f"{root}/artifacts/{os.environ['ARTIFACT_NAME']}" if root else f"artifacts/{os.environ['ARTIFACT_NAME']}"
bucket = os.environ["CLOUDRUN_BUCKET"]
creds = B2Creds(
    key_id=os.environ["CLOUDRUN_B2_KEY_ID"],
    app_key=os.environ["CLOUDRUN_B2_APPLICATION_KEY"],
    endpoint=os.environ["CLOUDRUN_B2_ENDPOINT"],
)
s3 = b2.client(creds)

artifacts = []
for f in sorted(export_dir.iterdir()):
    if f.is_file():
        with f.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        artifacts.append({"file": f.name, "bytes": f.stat().st_size, "sha256": digest})

print(f"Uploading {export_dir} -> s3://{bucket}/{prefix}/", flush=True)
b2.upload_dir(s3, export_dir, bucket, prefix)

gpu_info = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
    text=True,
).strip()

manifest = {
    "tag": os.environ["TAG"],
    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "b2_bucket": bucket,
    "b2_prefix": prefix,
    "gpu": gpu_info,
    "source_target": "meta-models/Muse-Glimmer-1.5-30B-INT4",
    "source_draft": "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant",
    "draft_quant": os.environ["DRAFT_QUANT"],
    "kv_cache_dtype": "q4_gs32_zpf16",
    "kv_layout": "sequence",
    "max_kv_seqs": 8,
    "max_step_tokens": 4096,
    "max_draft_owners": 2,
    "forward_sizes": [1, 16, 32],
    "max_seq_len": int(os.environ.get("MAX_SEQ_LEN", "131072")),
    "tree_sizes": [int(x) for x in os.environ.get("MUSE_OPT_TREE_SIZES", "").split(",") if x.strip()],
    "tidal_decode": os.environ.get("MUSE_OPT_TIDAL_DECODE") == "1",
    "xattn_prefill": os.environ.get("MUSE_OPT_XATTN_PREFILL") == "1",
    "artifacts": artifacts,
}
out = run_dir / "export_manifest.json"
out.write_text(json.dumps(manifest, indent=2) + "\n")
print("Wrote", out, flush=True)
PY

# ==============================================================================
# Stage 7: Smoke test exported artifact with prebuilt workers/b2 (--dflash)
# ==============================================================================
echo '[bench] {"step": 95, "stage": "smoke_test_export"}'
PREBUILT_CAND="${DATA:-/workspace/data}/worker/muse_glimmer_batching_worker"
if [ -f "$PREBUILT_CAND" ]; then
  chmod +x "$PREBUILT_CAND"
  INSTALLED_BIN=$("$MUSE_PY" -c "import pathlib, muse_inference; print(next(pathlib.Path(muse_inference.__file__).resolve().parent.rglob('muse_glimmer_batching_worker')))")
  [ ! -f "${INSTALLED_BIN}.orig" ] && cp -p "$INSTALLED_BIN" "${INSTALLED_BIN}.orig"
  cp -p "$PREBUILT_CAND" "$INSTALLED_BIN"
  chmod +x "$INSTALLED_BIN"
  WORKER_DIR="$(dirname "$INSTALLED_BIN")"
  PREBUILT_DIR="$(dirname "$PREBUILT_CAND")"
  for so in libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
    if [ -f "$PREBUILT_DIR/$so" ]; then
      [ -f "$WORKER_DIR/$so" ] && [ ! -f "$WORKER_DIR/${so}.orig" ] && cp -p "$WORKER_DIR/$so" "$WORKER_DIR/${so}.orig" || true
      cp -p "$PREBUILT_DIR/$so" "$WORKER_DIR/$so"
    fi
  done
  export LD_LIBRARY_PATH="$WORKER_DIR:/usr/local/cuda-13.2/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

"$MUSE_PY" scripts/serve_muse.py --port "$PORT" \
  --model "$EXPORT_DIR/model.pte" --dflash \
  --context 65536 --concurrency 2 --prefix-cache-entries 2 \
  > "$RUN_DIR/export_smoke_serve.log" 2>&1 &
SERVER_PID=$!
cleanup_server() {
  if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup_server EXIT INT TERM

READY=0
for i in $(seq 1 120); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[export_b2] ERROR: smoke test server exited early:" >&2
    tail -n 60 "$RUN_DIR/export_smoke_serve.log" >&2 || true
    exit 1
  fi
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" >/dev/null 2>&1; then
    READY=1
    echo "[export_b2] smoke test server ready after ~$((i * 2))s"
    break
  fi
  sleep 2
done
[ "$READY" -eq 1 ] || { echo "[export_b2] ERROR: smoke test timed out" >&2; exit 1; }

"$EVAL_VENV/bin/python" scripts/bench_muse.py \
  --base-url "http://127.0.0.1:$PORT" \
  --cases "short_cold" --reps 1 --warmup 1 --max-tokens-override 128 --temperature 0.0 \
  --tag "${TAG}-smoke" --out "$RUN_DIR/export_smoke.json"
cleanup_server
SERVER_PID=""

RUN_DIR="$RUN_DIR" python - <<'PY'
import json, os, pathlib
run_dir = pathlib.Path(os.environ["RUN_DIR"])
d = json.loads((run_dir / "export_smoke.json").read_text())
r = d["results"]["short_cold"]["runs"][0]
assert r["completion_tokens"] >= 16, f"too few tokens: {r}"
print(f"[export_b2] smoke OK: tok_s={r['decode_tok_s']} steady={r['steady_decode_tok_s']} vstep={r['verify_step_ms_p50']}ms acc={r['est_accepted_per_step']}")
print(f"[export_b2] preview: {r['output_preview'][:200]!r}")
manifest_path = run_dir / "export_manifest.json"
if manifest_path.is_file():
    m = json.loads(manifest_path.read_text())
    m["smoke"] = {
        "decode_tok_s": r.get("decode_tok_s"),
        "steady_decode_tok_s": r.get("steady_decode_tok_s"),
        "verify_step_ms_p50": r.get("verify_step_ms_p50"),
        "est_accepted_per_step": r.get("est_accepted_per_step"),
        "completion_tokens": r.get("completion_tokens"),
    }
    manifest_path.write_text(json.dumps(m, indent=2) + "\n")
    print(f"[export_b2] updated {manifest_path} with smoke metrics")
PY
