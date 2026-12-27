#!/usr/bin/env bash
# Wave 3B: Native sm_120 Blackwell NVFP4 export with D1 kernels (K1a + K1b):
#   - meta-models/Muse-Glimmer-1.5-30B-NVFP4 target + Muse-Glimmer-1.5-30B-NVFP4-assistant draft
#   - K1a: hardware cvt.rn.f16x2.e2m1x2 in _w4a16_permute (1.10-2.01x across ALL 12 shapes!)
#   - K1b: fused nvfp4_bf16_gate_up + FP32 SwiGLU for DFlashMLP (112.7 us = 1,327 GB/s!)
#   - --nvfp4-attn-act mxfp8_prefill --kv-layout sequence --max-kv-seqs 8 --forward-sizes 1,16,32
#   - Uploads to B2 artifacts/glimmer15-d1-sm120-v1/
set -euo pipefail

RUN_DIR="${1:-${RUN_DIR:?RUN_DIR must be set}}"
TAG="${2:-export-sm120-d1-v1}"

ET_SHA="3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574"
ET_DIR="/opt/executorch"
EXP_VENV="/opt/venvs/export"
EXP_PY="$EXP_VENV/bin/python"
FLATC_BUILD="/opt/flatc-build"
SRC_TARGET="/opt/models/Muse-Glimmer-1.5-30B-NVFP4"
SRC_DRAFT="/opt/models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
CONVERTED_TARGET="/opt/models/glimmer-1.5-nvfp4"
ARTIFACT_NAME="${B2_ARTIFACT_NAME:-glimmer15-d1-sm120-v1}"
EXPORT_DIR="/opt/export/$ARTIFACT_NAME"

mkdir -p "$RUN_DIR" /opt/models /opt/export

{
  echo "=== TIMESTAMP ==="
  date -u +%FT%TZ
  echo "=== GPU ==="
  nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader || true
  nproc
  free -h | head -n 2
  df -h / /opt /workspace 2>/dev/null || true
} > "$RUN_DIR/env_info.txt" 2>&1
cat "$RUN_DIR/env_info.txt"

echo '[bench] {"step": 5, "stage": "install_cuda132"}'
export DEBIAN_FRONTEND=noninteractive
UBU_VER=$(. /etc/os-release && echo "${VERSION_ID:-24.04}" | tr -d '.')
if ! dpkg -s cuda-keyring >/dev/null 2>&1; then
  python -c "import urllib.request; urllib.request.urlretrieve('https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${UBU_VER}/x86_64/cuda-keyring_1.1-1_all.deb', '/tmp/cuda-keyring.deb')" \
    && dpkg -i /tmp/cuda-keyring.deb >/dev/null 2>&1 && rm -f /tmp/cuda-keyring.deb
fi
if [ ! -x /usr/local/cuda-13.2/bin/nvcc ]; then
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    git cmake ninja-build build-essential pkg-config \
    cuda-nvcc-13-2 cuda-cudart-dev-13-2 libcublas-dev-13-2 cuda-cccl-13-2 cuda-nvml-dev-13-2
fi
export CUDA_HOME="/usr/local/cuda-13.2"
export PATH="$CUDA_HOME/bin:$PATH"

echo '[bench] {"step": 15, "stage": "setup_export_venv"}'
command -v uv >/dev/null 2>&1 || python -m pip install -q --break-system-packages uv || python -m pip install -q uv
[ -x "$EXP_PY" ] || uv venv --python 3.12 "$EXP_VENV" || uv venv --python ">=3.11" "$EXP_VENV"
if ! "$EXP_PY" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  uv pip install --python "$EXP_PY" "torch==2.15.0" --index-url https://download.pytorch.org/whl/cu132 \
    || uv pip install --python "$EXP_PY" --pre "torch==2.15.0.dev20261129" --index-url https://download.pytorch.org/whl/nightly/cu132 \
    || uv pip install --python "$EXP_PY" --pre torch --index-url https://download.pytorch.org/whl/nightly/cu132
fi
uv pip install --python "$EXP_PY" \
  torchao safetensors huggingface_hub gguf flatbuffers "numpy>=2.0.0" \
  pyyaml ruamel.yaml sympy tabulate "typing-extensions>=4.10.0" \
  packaging setuptools "cmake>=3.28" ninja boto3
"$EXP_PY" -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__, 'cc', torch.cuda.get_device_capability(0))" | tee "$RUN_DIR/export_torch_info.txt"

echo '[bench] {"step": 20, "stage": "b2_preflight"}'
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
s3.put_object(Bucket=bucket, Key=f"{prefix}/.preflight", Body=b"ok")
s3.delete_object(Bucket=bucket, Key=f"{prefix}/.preflight")
print(f"B2 preflight OK -> s3://{bucket}/{prefix}/", flush=True)
PY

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

EXPORT_PATCHER="${MUSE_OPT_EXPORT_PATCHER:-scripts/patch_executorch_export_nvfp4_d1.py}"
git -C "$ET_DIR" checkout -- \
  backends/cuda/triton/kernels/quant_kv.py \
  backends/cuda/triton/kernels/nvfp4_small_m_gemm.py \
  backends/cuda/triton/kernels/nvfp4_gated_gemm.py \
  backends/cuda/triton/kernels/nvfp4_quantized_gemm.py \
  backends/cuda/triton/kernels/nvfp4_mxfp8.py \
  backends/cuda/quantize_op_dispatch/nvfp4_dispatch.py \
  backends/cuda/triton/kernels/sdpa_varlen.py \
  backends/cuda/cuda_backend.py \
  backends/cuda/passes/lower_offgraph_kv.py \
  extension/llm/cache/update_and_attend.py \
  examples/models/muse-glimmer/source_transformations/cuda.py \
  examples/models/muse-glimmer/source_transformations/nvfp4.py \
  examples/models/muse-glimmer/loaders/checkpoint_loader.py \
  examples/models/muse-glimmer/model/model.py \
  examples/models/muse-glimmer/export/export_solo.py \
  examples/models/muse-glimmer/export/export_dflash.py
rm -f "$ET_DIR/backends/cuda/triton/kernels/nvfp4_bf16_gated_gemm.py" \
  "$ET_DIR/backends/cuda/triton/kernels/w8a16_conv_proj.py" \
  "$ET_DIR/backends/cuda/marlin_sm120_ops.py"
echo "[export_nvfp4] applying patcher: $EXPORT_PATCHER"
python "$PWD/$EXPORT_PATCHER" "$ET_DIR"
git -C "$ET_DIR" diff > "$RUN_DIR/executorch_export_nvfp4_d1.patch"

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

if [ "${MUSE_OPT_F3_PREFLIGHT_TEST:-0}" = "1" ]; then
  echo '[bench] {"step": 30, "stage": "f3_triton_preflight"}'
  "$EXP_PY" scripts/test_f3_triton_kernels_gpu.py > "$RUN_DIR/f3_preflight.log" 2>&1 || {
    echo "[export_nvfp4] ERROR: f3_triton_preflight failed:" >&2
    cat "$RUN_DIR/f3_preflight.log" >&2 || true
    exit 1
  }
  cat "$RUN_DIR/f3_preflight.log"
fi

# Disable --helion-attention by default (requires nvidia-cutlass-dsl >= 4.8.1 + apache-tvm-ffi).
HELION_FLAG=""
if [ "${MUSE_OPT_USE_HELION:-0}" = "1" ]; then
  if uv pip install --python "$EXP_PY" helion >/dev/null 2>&1 && "$EXP_PY" -c "import helion" >/dev/null 2>&1; then
    echo "[export_nvfp4] MUSE_OPT_USE_HELION=1 — enabling --helion-attention"
    HELION_FLAG="--helion-attention"
  else
    echo "[export_nvfp4] helion unavailable — proceeding without --helion-attention"
  fi
else
  echo "[export_nvfp4] proceeding without --helion-attention (SDPA varlen path)"
fi

echo '[bench] {"step": 35, "stage": "download_hf_nvfp4"}'
HF_HUB_DISABLE_XET=1 "$EXP_PY" - <<PY
from huggingface_hub import snapshot_download
for repo, dst in [
    ("meta-models/Muse-Glimmer-1.5-30B-NVFP4", "${SRC_TARGET}"),
    ("meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", "${SRC_DRAFT}"),
]:
    print(f"Downloading {repo} -> {dst} ...", flush=True)
    snapshot_download(repo_id=repo, local_dir=dst)
print("Downloads complete.", flush=True)
PY

if [ ! -f "$CONVERTED_TARGET/model.pt" ]; then
  echo '[bench] {"step": 45, "stage": "convert_nvfp4_target"}'
  (
    cd "$ET_DIR"
    "$EXP_PY" -u -m executorch.examples.models.muse_glimmer.loaders.convert_hf_checkpoint \
      --checkpoint-dir "$SRC_TARGET" \
      --output-dir "$CONVERTED_TARGET" \
      > "$RUN_DIR/convert_target.log" 2>&1
  ) || { echo "[export_nvfp4] ERROR: convert_hf_checkpoint failed:"; tail -n 60 "$RUN_DIR/convert_target.log"; exit 1; }
  tail -n 15 "$RUN_DIR/convert_target.log"
fi

MMPROJ_FLAG=""
if [ -n "${MUSE_OPT_MMPROJ_REPO:-}" ] && [ -n "${MUSE_OPT_MMPROJ_FILE:-}" ]; then
  MMPROJ_DIR="/opt/models/src-mmproj"
  mkdir -p "$MMPROJ_DIR"
  echo "[export_nvfp4] downloading vision projector ${MUSE_OPT_MMPROJ_REPO}/${MUSE_OPT_MMPROJ_FILE}..."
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
  echo "[export_nvfp4] mmproj=${MMPROJ_PATH}"
  MMPROJ_FLAG="--mmproj ${MMPROJ_PATH} --max-vision-patches ${MUSE_OPT_MAX_VISION_PATCHES:-4096}"
  if [ "${MUSE_OPT_VISION_POS_EMB_IJ:-0}" = "1" ]; then
    MMPROJ_FLAG="${MMPROJ_FLAG} --vision-pos-emb-ij"
  fi
fi

KV_CACHE_DTYPE="${MUSE_OPT_KV_CACHE_DTYPE:-nvfp4}"
echo "[export_nvfp4] kv_cache_dtype=${KV_CACHE_DTYPE}"
echo '[bench] {"step": 60, "stage": "export_dflash_sm120"}'
rm -rf "$EXPORT_DIR" && mkdir -p "$EXPORT_DIR"
(
  cd "$ET_DIR"
  PYTHONUNBUFFERED=1 "$EXP_PY" -u -m executorch.examples.models.muse_glimmer.export.export_dflash \
    --target-torchao "$CONVERTED_TARGET" \
    --draft-modelopt "$SRC_DRAFT" \
    --backend cuda \
    --activation-dtype bfloat16 \
    --use-offgraph-kv-cache \
    --kv-layout sequence \
    --kv-cache-dtype "$KV_CACHE_DTYPE" \
    --max-kv-seqs 8 \
    --max-step-tokens 4096 \
    --max-draft-owners 2 \
    --nvfp4-attn-act mxfp8_prefill \
    ${HELION_FLAG} \
    ${MMPROJ_FLAG} \
    --forward-sizes 1,16,32 \
    --max-seq-len "${MUSE_OPT_MAX_SEQ_LEN:-876544}" \
    --output-dir "$EXPORT_DIR"
) > "$RUN_DIR/export_dflash_sm120.log" 2>&1 &
EXPORT_PID=$!
LAST_STEP=60
while kill -0 "$EXPORT_PID" 2>/dev/null; do
  sleep 30
  N_COMPILED=$(grep -c "CUDA compiled " "$RUN_DIR/export_dflash_sm120.log" 2>/dev/null || true)
  N_COMPILED="${N_COMPILED:-0}"
  NEW_STEP=$((60 + (N_COMPILED > 25 ? 25 : N_COMPILED)))
  if [ "$NEW_STEP" -gt "$LAST_STEP" ]; then
    echo "[bench] {\"step\": ${NEW_STEP}, \"stage\": \"compile_${N_COMPILED}\"}"
    LAST_STEP="$NEW_STEP"
  fi
done
wait "$EXPORT_PID" || {
  echo "[export_nvfp4] ERROR: export_dflash failed; tail:" >&2
  tail -n 80 "$RUN_DIR/export_dflash_sm120.log" >&2 || true
  exit 1
}

[ -f "$EXPORT_DIR/model.pte" ] && [ -f "$EXPORT_DIR/aoti_cuda_blob.ptd" ] || {
  echo "[export_nvfp4] ERROR: missing model.pte / aoti_cuda_blob.ptd" >&2; exit 1;
}

echo '[bench] {"step": 88, "stage": "upload_b2"}'
EXPORT_DIR="$EXPORT_DIR" ARTIFACT_NAME="$ARTIFACT_NAME" RUN_DIR="$RUN_DIR" PYTHONPATH="/workspace/code/src" "$EXP_PY" - <<'PY'
import hashlib, json, os, pathlib
from cloudrun import b2
from cloudrun.creds import B2Creds

exp_dir = pathlib.Path(os.environ["EXPORT_DIR"])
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
manifest = {"artifact": os.environ["ARTIFACT_NAME"], "b2_prefix": f"s3://{bucket}/{prefix}/", "files": {}}
for f in sorted(exp_dir.iterdir()):
    if f.is_file():
        h = hashlib.sha256()
        with open(f, "rb") as fp:
            for chunk in iter(lambda: fp.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        key = f"{prefix}/{f.name}"
        print(f"Uploading {f.name} ({f.stat().st_size / 1e9:.2f} GB) -> {key}", flush=True)
        s3.upload_file(str(f), bucket, key, Config=b2._transfer_config())
        manifest["files"][f.name] = {"bytes": f.stat().st_size, "sha256": h.hexdigest()}
(run_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2), flush=True)
PY

echo '[bench] {"step": 100, "stage": "done"}'
