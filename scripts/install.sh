#!/usr/bin/env bash
# Out-of-the-box installer for optimized Muse Glimmer 1.5 (30B) ExecuTorch CUDA runtime.
# Auto-detects GPU compute capability, installs the Python runtime venv, downloads the
# verified c20 runtime binaries from GitHub Releases, and downloads ONLY the matching
# architecture folder (sm120/ | sm89/ | sm86/) from HuggingFace.
#
# Usage:
#   bash scripts/install.sh [options]
#
# Options:
#   --arch auto|sm120|sm89|sm86|all   Architecture to download (default: auto)
#   --home <dir>                      Install prefix (default: ${GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt})
#   --hf-repo <repo_id>               HuggingFace model repo (default: rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA)
#   --release-tag <tag>               GitHub Release tag for worker binaries (default: v1.2-frontier)
#   --skip-model                      Skip downloading model weights from HuggingFace
#   --skip-worker                     Skip downloading runtime binaries from GitHub Releases
#   -h, --help                        Show this help message
set -euo pipefail

ARCH="auto"
INSTALL_HOME="${GLIMMER_OPT_HOME:-$HOME/.cache/glimmer-opt}"
HF_REPO="rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA"
RELEASE_TAG="v1.2-frontier"
GH_REPO="rje/muse-opt"
WORKER_TARBALL="glimmer-opt-worker-c20-linux-x86_64-glibc234.tar.gz"
SKIP_MODEL=0
SKIP_WORKER=0

while [ $# -gt 0 ]; do
  case "$1" in
    --arch) ARCH="${2:?--arch requires auto|sm120|sm89|sm86|all}"; shift 2 ;;
    --home) INSTALL_HOME="${2:?--home requires a directory}"; shift 2 ;;
    --hf-repo) HF_REPO="${2:?--hf-repo requires a repo id}"; shift 2 ;;
    --release-tag) RELEASE_TAG="${2:?--release-tag requires a tag}"; shift 2 ;;
    --skip-model) SKIP_MODEL=1; shift ;;
    --skip-worker) SKIP_WORKER=1; shift ;;
    -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "[install] ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

echo "[install] Install prefix: $INSTALL_HOME"
mkdir -p "$INSTALL_HOME/workers" "$INSTALL_HOME/models"

# 1. Check glibc >= 2.34
if command -v python3 >/dev/null 2>&1; then
  python3 - <<'PY'
import os, re, sys
s = os.confstr("CS_GNU_LIBC_VERSION") or ""
m = re.search(r"(\d+)\.(\d+)", s)
if not m:
    print(f"[install] WARNING: could not parse glibc version from {s!r}", file=sys.stderr)
else:
    v = (int(m.group(1)), int(m.group(2)))
    if v < (2, 34):
        print(f"[install] ERROR: glibc {v[0]}.{v[1]} < 2.34 required by the worker binary.", file=sys.stderr)
        sys.exit(1)
    print(f"[install] glibc OK: {v[0]}.{v[1]}")
PY
fi

# 2. Detect GPU compute capability & VRAM
GPU_CC=""
GPU_VRAM_MIB=0
GPU_NAME=""
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE=$(nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader,nounits 2>/dev/null | sed -n '1p' || true)
  if [ -n "$GPU_LINE" ]; then
    GPU_NAME=$(echo "$GPU_LINE" | awk -F',' '{gsub(/^ +| +$/, "", $1); print $1}')
    GPU_CC=$(echo "$GPU_LINE" | awk -F',' '{gsub(/^ +| +$/, "", $2); print $2}')
    GPU_VRAM_MIB=$(echo "$GPU_LINE" | awk -F',' '{gsub(/^ +| +$/, "", $3); printf "%d", $3}')
    echo "[install] Detected GPU: $GPU_NAME (cc=$GPU_CC, ${GPU_VRAM_MIB} MiB)"
  fi
fi

if [ "$ARCH" = "auto" ]; then
  if [ -z "$GPU_CC" ]; then
    echo "[install] ERROR: could not detect GPU compute capability via nvidia-smi. Pass --arch sm120|sm89|sm86." >&2
    exit 1
  fi
  ARCH=$(python3 - "$GPU_CC" <<'PY'
import sys
v = float(sys.argv[1])
if v >= 10.0:
    print("sm120")
elif v >= 8.9:
    print("sm89")
elif v >= 8.0:
    print("sm86")
else:
    raise SystemExit(f"Unsupported compute capability {v} (need >= 8.0)")
PY
)
fi
case "$ARCH" in
  sm120|sm89|sm86|all) ;;
  *) echo "[install] ERROR: invalid --arch '$ARCH' (expected auto|sm120|sm89|sm86|all)" >&2; exit 2 ;;
esac
echo "[install] Target architecture: $ARCH"

# 3. Ensure uv is installed
if ! command -v uv >/dev/null 2>&1; then
  for cand in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
    [ -x "$cand" ] && export PATH="$(dirname "$cand"):$PATH" && break
  done
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "[install] Installing uv..."
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -m pip install -q --user uv || python3 -m pip install -q --break-system-packages uv
    export PATH="$HOME/.local/bin:$PATH"
  else
    echo "[install] ERROR: neither curl nor python3 pip available to install uv." >&2
    exit 1
  fi
fi
echo "[install] uv: $(uv --version)"

# 4. Create isolated venv & install runtime + huggingface_hub (+ optional hf_xet)
VENV_DIR="$INSTALL_HOME/venv"
VENV_PY="$VENV_DIR/bin/python"
if [ ! -x "$VENV_PY" ]; then
  echo "[install] Creating Python environment at $VENV_DIR..."
  uv venv --python ">=3.11" "$VENV_DIR"
fi
if ! "$VENV_PY" -c "import muse_inference, huggingface_hub" >/dev/null 2>&1; then
  echo "[install] Installing muse-inference and huggingface_hub into $VENV_DIR..."
  uv pip install --python "$VENV_PY" muse-inference huggingface_hub
fi
if ! "$VENV_PY" -c "import hf_xet" >/dev/null 2>&1; then
  uv pip install --python "$VENV_PY" hf_xet >/dev/null 2>&1 || true
fi

# 5. Download & verify worker binaries from GitHub Releases
if [ "$SKIP_WORKER" != "1" ]; then
  BASE_URL="https://github.com/${GH_REPO}/releases/download/${RELEASE_TAG}"
  TMP_DIR=$(mktemp -d)
  trap 'rm -rf "$TMP_DIR"' EXIT
  echo "[install] Downloading runtime binaries from $BASE_URL..."
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 -o "$TMP_DIR/$WORKER_TARBALL" "$BASE_URL/$WORKER_TARBALL"
    curl -fL --retry 3 -o "$TMP_DIR/SHA256SUMS" "$BASE_URL/SHA256SUMS"
  else
    "$VENV_PY" - "$BASE_URL" "$WORKER_TARBALL" "$TMP_DIR" <<'PY'
import pathlib, sys, urllib.request
base, tar_name, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
for fn in (tar_name, "SHA256SUMS"):
    urllib.request.urlretrieve(f"{base}/{fn}", out / fn)
PY
  fi
  echo "[install] Verifying worker archive SHA-256..."
  (cd "$TMP_DIR" && grep "  ${WORKER_TARBALL}\$" SHA256SUMS | sha256sum -c -)
  tar -C "$INSTALL_HOME/workers" -xzf "$TMP_DIR/$WORKER_TARBALL"
  chmod +x "$INSTALL_HOME/workers/muse_glimmer_batching_worker" \
           "$INSTALL_HOME/workers/libmuse_dma_stage.so" \
           "$INSTALL_HOME/workers/libaoti_cuda_shims.so" \
           "$INSTALL_HOME/workers/libextension_cuda.so"
  rm -rf "$TMP_DIR"
  trap - EXIT
  echo "[install] Worker binaries installed in $INSTALL_HOME/workers"
fi

# 6. Download & verify ONLY matching architecture folder from HuggingFace
if [ "$SKIP_MODEL" != "1" ]; then
  echo "[install] Downloading $ARCH model artifacts from https://huggingface.co/$HF_REPO ..."
  HF_REPO="$HF_REPO" ARCH="$ARCH" MODELS_DIR="$INSTALL_HOME/models" "$VENV_PY" - <<'PY'
import hashlib, os, pathlib
from huggingface_hub import snapshot_download

repo_id = os.environ["HF_REPO"]
arch = os.environ["ARCH"]
models_dir = pathlib.Path(os.environ["MODELS_DIR"])

if arch == "all":
    patterns = ["sm120/*", "sm89/*", "sm86/*", "SHA256SUMS"]
    check_arches = ["sm120", "sm89", "sm86"]
else:
    patterns = [f"{arch}/*", "SHA256SUMS"]
    check_arches = [arch]

snapshot_download(
    repo_id=repo_id,
    repo_type="model",
    local_dir=str(models_dir),
    allow_patterns=patterns,
)

sums_path = models_dir / "SHA256SUMS"
expected = {}
for line in sums_path.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    digest, rel = line.split(None, 1)
    expected[rel.strip()] = digest.strip()

for a in check_arches:
    for fn in ("model.pte", "aoti_cuda_blob.ptd"):
        rel = f"{a}/{fn}"
        p = models_dir / rel
        if not p.is_file():
            raise SystemExit(f"[install] ERROR: missing downloaded file {p}")
        want = expected.get(rel)
        if want:
            print(f"[install] Verifying SHA-256 for {rel}...", flush=True)
            with p.open("rb") as fh:
                got = hashlib.file_digest(fh, "sha256").hexdigest()
            if got != want:
                raise SystemExit(f"[install] ERROR: SHA-256 mismatch for {rel}: got {got}, expected {want}")
            print(f"[install]   OK: {rel}", flush=True)
PY
fi

# 7. Check libcudart.so.13 availability
WORKER_BIN="$INSTALL_HOME/workers/muse_glimmer_batching_worker"
if [ -x "$WORKER_BIN" ]; then
  CUDART_DIR=$(find "$VENV_DIR" -name "libcudart.so.13*" -printf "%h\n" 2>/dev/null | sed -n '1p' || true)
  CHECK_LD="$INSTALL_HOME/workers"
  [ -n "${CUDART_DIR:-}" ] && CHECK_LD="$CUDART_DIR:$CHECK_LD"
  for d in /usr/local/cuda-13.2/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda/lib64; do
    [ -d "$d" ] && CHECK_LD="$CHECK_LD:$d"
  done
  if LD_LIBRARY_PATH="$CHECK_LD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd "$WORKER_BIN" 2>&1 | grep -q "libcudart.so.13 => not found"; then
    echo "[install] WARNING: libcudart.so.13 not found in venv or /usr/local/cuda*/lib64." >&2
    echo "[install]          Install NVIDIA CUDA 13 runtime (e.g. 'apt-get install cuda-cudart-13-2' or 'uv pip install --python $VENV_PY nvidia-cuda-runtime-cu13')." >&2
  else
    echo "[install] libcudart.so.13 check OK"
  fi
fi

# 8. Print recommended launch command
echo ""
echo "[install] DONE! Recommended launch command:"
if [ "$GPU_VRAM_MIB" -ge 22000 ] 2>/dev/null; then
  echo "  bash scripts/serve_local_24gb.sh --context 262144"
elif [ "$GPU_VRAM_MIB" -ge 14000 ] 2>/dev/null; then
  echo "  bash scripts/serve_local_5080.sh --profile balanced-256k"
else
  echo "  bash scripts/serve_local_12gb.sh --profile balanced-128k"
fi
