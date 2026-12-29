#!/usr/bin/env bash
# Package zero-Python smiddy release bundle:
#   - smiddy (release binary)
#   - workers/<tag> (muse_glimmer_batching_worker + shared libraries)
#   - SHA256SUMS
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$REPO_ROOT/native/smiddy-serve/target/release/smiddy"
WORKER_TAG="${WORKER_TAG:-c22}"
WORKER_DIR="${WORKER_DIR:-/mnt/data/muse-opt/artifacts/workers_${WORKER_TAG}}"
OUT_DIR="${1:-$REPO_ROOT/dist}"
TAR_NAME="smiddy-${WORKER_TAG}-linux-x86_64-glibc234.tar.gz"

[ -x "$BIN" ] || { echo "ERROR: release binary missing at $BIN (run cargo build --release first)" >&2; exit 1; }
[ -x "$WORKER_DIR/muse_glimmer_batching_worker" ] || { echo "ERROR: worker missing in $WORKER_DIR" >&2; exit 1; }

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/smiddy/workers" "$OUT_DIR"

cp -p "$BIN" "$STAGE/smiddy/smiddy"
chmod 755 "$STAGE/smiddy/smiddy"
for f in muse_glimmer_batching_worker libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  if [ -f "$WORKER_DIR/$f" ]; then
    cp -p "$WORKER_DIR/$f" "$STAGE/smiddy/workers/$f"
  fi
done
# Bundle libcudart.so.13 (2.1 MB) so users need zero CUDA toolkit installed!
CUDART_SRC="${CUDART_SRC:-}"
if [ -z "$CUDART_SRC" ]; then
  for cand in \
    "$WORKER_DIR/libcudart.so.13" \
    /mnt/data/muse-opt/venvs/muse/lib/python*/site-packages/muse_inference/_native/libcudart.so.13 \
    /usr/local/cuda-13.2/lib64/libcudart.so.13 \
    /usr/local/cuda-13.0/lib64/libcudart.so.13; do
    if [ -f "$cand" ]; then
      CUDART_SRC="$cand"
      break
    fi
  done
fi
if [ -n "$CUDART_SRC" ]; then
  cp -L "$CUDART_SRC" "$STAGE/smiddy/workers/libcudart.so.13"
  chmod 755 "$STAGE/smiddy/workers/libcudart.so.13"
  echo "[package] bundled libcudart.so.13 from $CUDART_SRC"
else
  echo "[package] WARNING: libcudart.so.13 not found; target host must provide CUDA 13 runtime" >&2
fi
chmod 755 "$STAGE/smiddy/workers/muse_glimmer_batching_worker"

(cd "$STAGE/smiddy" && sha256sum smiddy workers/* > SHA256SUMS)
tar -C "$STAGE" -czf "$OUT_DIR/$TAR_NAME" smiddy
(cd "$OUT_DIR" && sha256sum "$TAR_NAME" > "${TAR_NAME}.sha256")
ls -lh "$OUT_DIR/$TAR_NAME" "$OUT_DIR/${TAR_NAME}.sha256"
