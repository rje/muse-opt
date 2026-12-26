#!/usr/bin/env bash
# Package zero-Python glimmer-serve release bundle:
#   - glimmer-serve (release binary)
#   - workers/c20 (muse_glimmer_batching_worker + shared libraries)
#   - SHA256SUMS
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$REPO_ROOT/native/glimmer-serve/target/release/glimmer-serve"
WORKER_DIR="${WORKER_DIR:-/mnt/data/muse-opt/artifacts/workers_c20}"
OUT_DIR="${1:-$REPO_ROOT/dist}"
TAR_NAME="glimmer-serve-c20-linux-x86_64-glibc234.tar.gz"

[ -x "$BIN" ] || { echo "ERROR: release binary missing at $BIN (run cargo build --release first)" >&2; exit 1; }
[ -x "$WORKER_DIR/muse_glimmer_batching_worker" ] || { echo "ERROR: worker missing in $WORKER_DIR" >&2; exit 1; }

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/glimmer-serve/workers" "$OUT_DIR"

cp -p "$BIN" "$STAGE/glimmer-serve/glimmer-serve"
chmod 755 "$STAGE/glimmer-serve/glimmer-serve"
for f in muse_glimmer_batching_worker libaoti_cuda_shims.so libextension_cuda.so libmuse_dma_stage.so; do
  if [ -f "$WORKER_DIR/$f" ]; then
    cp -p "$WORKER_DIR/$f" "$STAGE/glimmer-serve/workers/$f"
  fi
done
chmod 755 "$STAGE/glimmer-serve/workers/muse_glimmer_batching_worker"

(cd "$STAGE/glimmer-serve" && sha256sum glimmer-serve workers/* > SHA256SUMS)
tar -C "$STAGE" -czf "$OUT_DIR/$TAR_NAME" glimmer-serve
(cd "$OUT_DIR" && sha256sum "$TAR_NAME" > "${TAR_NAME}.sha256")
ls -lh "$OUT_DIR/$TAR_NAME" "$OUT_DIR/${TAR_NAME}.sha256"
