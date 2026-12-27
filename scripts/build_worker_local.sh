#!/usr/bin/env bash
# Local 48-core CPU-only Docker builder for glibc-2.35 muse_glimmer_batching_worker binaries.
# STRICTLY NEVER passes --gpus to Docker (local RTX 6000 Ada stays 100% untouched).
#
# Usage:
#   bash scripts/build_worker_local.sh [--push <b2-subdir>] [--patcher <rel-path>] [--reconfigure]
set -euo pipefail

IMAGE="muse-opt-worker-builder:cu132"
ET_SHA="3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574"
CACHE_DIR="${CACHE_DIR:-/mnt/data/muse-opt/build-cache}"
OUT_DIR="${OUT_DIR:-/mnt/data/muse-opt/artifacts/workers}"
PUSH_SUBDIR=""
PATCHER_REL="scripts/patch_executorch_b2.py"
RECONFIGURE=0

while [ $# -gt 0 ]; do
  case "$1" in
    --push)
      PUSH_SUBDIR="${2:?--push requires a b2 subdir}"
      shift 2
      ;;
    --patcher)
      PATCHER_REL="${2:?--patcher requires a repo-relative path}"
      shift 2
      ;;
    --reconfigure)
      RECONFIGURE=1
      shift
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

PATCH_NAME="executorch_$(basename "$PATCHER_REL" .py | sed 's/^patch_executorch_//').patch"

mkdir -p "$CACHE_DIR" "$OUT_DIR"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "[build_worker_local] building Docker image $IMAGE (CPU-only, cached)..."
docker build -f "$REPO_ROOT/docker/Dockerfile.worker-builder" -t "$IMAGE" "$REPO_ROOT/docker"

echo "[build_worker_local] compiling muse_glimmer_batching_worker on $(nproc) CPU cores (NO --gpus)..."
docker run --rm \
  -e CUDA_VISIBLE_DEVICES="" \
  -e TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 12.0" \
  -e ET_SHA="$ET_SHA" \
  -e PATCHER_REL="$PATCHER_REL" \
  -e PATCH_NAME="$PATCH_NAME" \
  -e RECONFIGURE="$RECONFIGURE" \
  -e HOST_UID="$(id -u)" \
  -e HOST_GID="$(id -g)" \
  -v "$REPO_ROOT:/repo:ro" \
  -v "$CACHE_DIR:/cache" \
  -v "$OUT_DIR:/out" \
  "$IMAGE" bash -euo pipefail -c '
    ET_DIR=/cache/executorch
    MUSE_SRC=/cache/muse-inference-src
    BUILD_DIR=/cache/build

    if [ ! -d "$ET_DIR/.git" ]; then
      echo "[docker] cloning pytorch/executorch @ $ET_SHA..."
      git init "$ET_DIR"
      git -C "$ET_DIR" remote add origin https://github.com/pytorch/executorch.git
      git -C "$ET_DIR" fetch --depth 1 origin "$ET_SHA"
      git -C "$ET_DIR" checkout FETCH_HEAD
    fi

    REQ_SUBMODULES=(
      third-party/flatbuffers
      third-party/flatcc
      third-party/gflags
      third-party/json
      third-party/pocketfft
      extension/llm/tokenizers
      kernels/optimized/third-party/eigen
      backends/xnnpack/third-party/FP16
      backends/xnnpack/third-party/FXdiv
      backends/xnnpack/third-party/cpuinfo
      backends/xnnpack/third-party/pthreadpool
    )
    if [ ! -f "$ET_DIR/third-party/flatbuffers/CMakeLists.txt" ] || [ ! -f "$ET_DIR/third-party/pocketfft/pocketfft_hdronly.h" ] || [ ! -f "$ET_DIR/extension/llm/tokenizers/CMakeLists.txt" ]; then
      echo "[docker] initializing targeted submodules (--jobs 8)..."
      git -C "$ET_DIR" submodule update --init --depth 1 --jobs 8 "${REQ_SUBMODULES[@]}"
      git -C "$ET_DIR/extension/llm/tokenizers" submodule update --init --depth 1 --recursive --jobs 8
    fi

    if [ ! -d "$MUSE_SRC/.git" ]; then
      echo "[docker] cloning meta-models/muse-inference..."
      git clone --depth 1 https://github.com/meta-models/muse-inference.git "$MUSE_SRC"
    fi

    # Reset tracked files cleanly & apply latest patch from /repo.
    git -C "$ET_DIR" checkout -- backends/cuda/CMakeLists.txt \
      backends/cuda/runtime/cuda_delegate_handle.h \
      backends/cuda/runtime/cuda_backend.cpp \
      backends/cuda/runtime/cuda_kv_pool.cpp \
      backends/cuda/runtime/cuda_kv_cache.h \
      backends/cuda/runtime/cuda_kv_cache.cpp \
      backends/cuda/runtime/cuda_weight_cache.cpp \
      backends/cuda/runtime/shims/memory.cpp \
      extension/cuda/cuda_allocator.cpp \
      backends/cuda/batching/cuda_executor.h \
      backends/cuda/batching/cuda_executor.cpp \
      examples/models/muse-glimmer/runtime/cuda_dflash_executor.h \
      examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp \
      extension/llm/batching/executor.h \
      extension/llm/batching/runner.h \
      extension/llm/batching/runner.cpp \
      extension/llm/serving/serving_runtime.cpp \
      extension/llm/serving/detail/text_output.h
    python "/repo/$PATCHER_REL" "$ET_DIR"
    git -C "$ET_DIR" diff > "/out/$PATCH_NAME"

    if [ "$RECONFIGURE" = "1" ] || [ ! -f "$BUILD_DIR/build.ninja" ]; then
      echo "[docker] configuring CMake (Ninja, CUDA 13.2)..."
      cmake -S "$MUSE_SRC/packaging/native" -B "$BUILD_DIR" -G Ninja \
        -DEXECUTORCH_SOURCE_DIR="$ET_DIR" \
        -DEXECUTORCH_BUILD_PRESET_FILE="$ET_DIR/tools/cmake/preset/linux.cmake" \
        -DEXECUTORCH_BUILD_CUDA=ON \
        -DEXECUTORCH_BUILD_MLX=OFF \
        -DEXECUTORCH_BUILD_XNNPACK=OFF \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc \
        -DCUDAToolkit_ROOT=/usr/local/cuda-13.2 \
        -DEXECUTORCH_BUILD_PYBIND=OFF \
        -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF \
        -DEXECUTORCH_BUILD_EXTENSION_ASR_RUNNER=OFF \
        -DEXECUTORCH_BUILD_KERNELS_LLM=ON \
        -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
        -DEXECUTORCH_ENABLE_LOGGING=ON \
        -DET_MLX_ENABLE_OP_LOGGING=OFF \
        -DET_MIN_LOG_LEVEL=Error \
        -DBUILD_TESTING=OFF \
        -DMUSE_GLIMMER_BUILD_BATCHING=ON \
        -DMUSE_GLIMMER_BUILD_BATCHING_TESTS=OFF \
        -DPython3_EXECUTABLE="$(command -v python)"
    fi

    echo "[docker] building muse_glimmer_batching_worker (-j$(nproc))..."
    cmake --build "$BUILD_DIR" --target muse_glimmer_batching_worker --parallel "$(nproc)"

    BIN="$BUILD_DIR/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker"
    cp -p "$BIN" /out/muse_glimmer_batching_worker
    cp -p "$BUILD_DIR/executorch/backends/cuda/libaoti_cuda_shims.so" /out/libaoti_cuda_shims.so
    cp -p "$BUILD_DIR/executorch/extension/cuda/libextension_cuda.so" /out/libextension_cuda.so
    if [ -f /repo/scripts/muse_dma_stage.cpp ]; then
      echo "[docker] compiling libmuse_dma_stage.so (pure Driver API interposer)..."
      g++ -O3 -std=c++17 -shared -fPIC -I/usr/local/cuda-13.2/include \
        /repo/scripts/muse_dma_stage.cpp -o /out/libmuse_dma_stage.so -ldl
      ls -lh /out/libmuse_dma_stage.so
      sha256sum /out/libmuse_dma_stage.so
      readelf -V /out/libmuse_dma_stage.so | grep -oE "GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?" | sort -uV | tail -n 5
    fi
    chown -R "$HOST_UID:$HOST_GID" /out

    echo "=== ARTIFACT INFO ==="
    ls -lh /out/muse_glimmer_batching_worker
    sha256sum /out/muse_glimmer_batching_worker
    echo "=== MAX GLIBC SYMBOL ==="
    readelf -V /out/muse_glimmer_batching_worker | grep -oE "GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?" | sort -uV | tail -n 5
    echo "=== LDD ==="
    ldd /out/muse_glimmer_batching_worker | head -n 30
  '

if [ -n "$PUSH_SUBDIR" ]; then
  echo "[build_worker_local] uploading $OUT_DIR -> B2 $PUSH_SUBDIR..."
  PYTHONPATH="$REPO_ROOT/src" python3 -m cloudrun --project "$REPO_ROOT/cloud/cloudrun.toml" push-data "$OUT_DIR" "$PUSH_SUBDIR"
fi

echo "[build_worker_local] DONE"
