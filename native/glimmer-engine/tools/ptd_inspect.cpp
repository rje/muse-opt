#include "glimmer/weight_archive.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <model.safetensors|aoti_cuda_blob.ptd> [--dump-all | --filter <substr>]\n", argv[0]);
    return 2;
  }
  std::string path = argv[1];
  bool dump_all = false;
  std::string filter;
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--dump-all") {
      dump_all = true;
    } else if (arg == "--filter" && i + 1 < argc) {
      filter = argv[++i];
    }
  }

  glimmer::WeightArchive ar;
  std::string err;
  if (!ar.open(path, &err)) {
    std::fprintf(stderr, "ERROR: %s\n", err.c_str());
    return 1;
  }

  uint64_t total_bytes = 0;
  uint64_t min_align = 4096;
  for (const auto& e : ar.entries()) {
    total_bytes += e.nbytes;
    if (e.file_offset != 0) {
      uint64_t a = e.file_offset & (~e.file_offset + 1);
      min_align = std::min(min_align, a);
    }
  }
  std::printf("ARCHIVE [%s]: %s (%.2f GiB)\n",
              ar.format_name(), path.c_str(),
              static_cast<double>(ar.file_size()) / (1024.0 * 1024.0 * 1024.0));
  std::printf("Tensors: %zu, sum payload=%.2f GiB, min_align=%llu B, metadata=%zu keys\n",
              ar.entries().size(),
              static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0),
              static_cast<unsigned long long>(min_align),
              ar.metadata_map().size());
  if (!ar.metadata_map().empty()) {
    std::vector<std::string> keys;
    keys.reserve(ar.metadata_map().size());
    for (const auto& kv : ar.metadata_map()) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    std::printf("Metadata:\n");
    for (const auto& k : keys) {
      std::printf("  %s = %s\n", k.c_str(), ar.metadata_map().at(k).c_str());
    }
  }

  if (dump_all || !filter.empty()) {
    size_t shown = 0;
    for (const auto& e : ar.entries()) {
      if (!filter.empty() && e.name.find(filter) == std::string::npos) {
        continue;
      }
      std::string shape_str = "[";
      for (size_t i = 0; i < e.shape.size(); ++i) {
        if (i > 0) shape_str += ",";
        shape_str += std::to_string(e.shape[i]);
      }
      shape_str += "]";
      std::printf("  [off=%12llu size=%12llu %-7s %-16s] %s\n",
                  static_cast<unsigned long long>(e.file_offset),
                  static_cast<unsigned long long>(e.nbytes),
                  e.dtype.empty() ? "-" : e.dtype.c_str(),
                  shape_str.c_str(),
                  e.name.c_str());
      ++shown;
    }
    std::printf("Shown: %zu entries\n", shown);
  }
  return 0;
}
