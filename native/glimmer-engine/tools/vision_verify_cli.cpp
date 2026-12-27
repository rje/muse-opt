#include "glimmer/weight_archive.h"
#include "glimmer/vision_encoder.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace glimmer;
using namespace glimmer::cuda;

int main(int argc, char** argv) {
  if (argc < 6) {
    std::fprintf(stderr, "Usage: %s <vision.ptd> <pos_embed.bin> <grid_h> <grid_w> <patches.f32> [out.bf16] [keep_on_host=0|1]\n", argv[0]);
    return 2;
  }
  const std::string ptd_path = argv[1];
  const std::string pos_path = (std::string(argv[2]) == "-") ? std::string() : std::string(argv[2]);
  const int gh = std::atoi(argv[3]);
  const int gw = std::atoi(argv[4]);
  const std::string patches_path = argv[5];
  const std::string out_path = (argc >= 7) ? argv[6] : "";
  const bool keep_on_host = (argc >= 8) && (std::atoi(argv[7]) != 0);

  const int P = gh * gw;
  std::vector<float> patches(static_cast<size_t>(P) * kVisPatchDim);
  {
    std::ifstream f(patches_path, std::ios::binary | std::ios::ate);
    if (!f) {
      std::fprintf(stderr, "Failed to open patches: %s\n", patches_path.c_str());
      return 1;
    }
    size_t sz = static_cast<size_t>(f.tellg());
    if (sz != patches.size() * sizeof(float)) {
      std::fprintf(stderr, "Patches size mismatch: got %zu expected %zu\n", sz, patches.size() * sizeof(float));
      return 1;
    }
    f.seekg(0);
    f.read(reinterpret_cast<char*>(patches.data()), static_cast<std::streamsize>(sz));
  }

  WeightArchive ar;
  std::string err;
  if (!ar.open(ptd_path, &err)) {
    std::fprintf(stderr, "Archive open failed: %s\n", err.c_str());
    return 1;
  }
  if (!archive_has_vision(ar)) {
    std::fprintf(stderr, "Archive does not contain vision tower weights\n");
    return 1;
  }

  cudaStream_t stream = nullptr;
  cudaStreamCreate(&stream);
  VisionEncoder enc;
  auto t0 = std::chrono::steady_clock::now();
  if (!enc.load(ar, pos_path, /*pos_emb_ij_override=*/-1, keep_on_host, stream, &err)) {
    std::fprintf(stderr, "Vision load failed: %s\n", err.c_str());
    return 1;
  }
  double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const int N = P / (kVisDownsample * kVisDownsample);
  __nv_bfloat16* d_out = nullptr;
  if (cudaMalloc(&d_out, static_cast<size_t>(N) * kVisTextDim * 2) != cudaSuccess) {
    std::fprintf(stderr, "cudaMalloc d_out failed\n");
    return 1;
  }
  int out_n = 0;
  // Warmup
  cudaError_t ce = enc.encode_patches(patches.data(), gh, gw, d_out, N, &out_n, stream);
  if (ce != cudaSuccess) {
    std::fprintf(stderr, "encode_patches warmup failed: %s\n", cudaGetErrorString(ce));
    return 1;
  }
  cudaStreamSynchronize(stream);

  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventRecord(ev0, stream);
  ce = enc.encode_patches(patches.data(), gh, gw, d_out, N, &out_n, stream);
  cudaEventRecord(ev1, stream);
  cudaEventSynchronize(ev1);
  if (ce != cudaSuccess) {
    std::fprintf(stderr, "encode_patches failed: %s\n", cudaGetErrorString(ce));
    return 1;
  }
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, ev0, ev1);

  std::vector<uint16_t> out_h(static_cast<size_t>(out_n) * kVisTextDim);
  cudaMemcpy(out_h.data(), d_out, out_h.size() * 2, cudaMemcpyDeviceToHost);
  std::printf("VISION OK: grid=%dx%d (P=%d -> N=%d) keep_on_host=%d load=%.3fs vram=%.1f MiB encode=%.2f ms\n",
              gh, gw, P, out_n, keep_on_host ? 1 : 0, load_s,
              static_cast<double>(enc.vram_bytes()) / (1024.0 * 1024.0), ms);

  if (!out_path.empty()) {
    std::ofstream of(out_path, std::ios::binary);
    of.write(reinterpret_cast<const char*>(out_h.data()), static_cast<std::streamsize>(out_h.size() * 2));
  }
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  cudaFree(d_out);
  enc.destroy();
  cudaStreamDestroy(stream);
  return 0;
}
