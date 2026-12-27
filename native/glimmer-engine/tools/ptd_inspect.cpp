#include "glimmer/ptd_loader.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <path/to/aoti_cuda_blob.ptd> [--dump-all | --filter <substr>]\n", argv[0]);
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

  glimmer::PtdArchive ptd;
  std::string err;
  if (!ptd.open(path, &err)) {
    std::fprintf(stderr, "ERROR: %s\n", err.c_str());
    return 1;
  }

  const auto& h = ptd.header();
  uint64_t total_seg_bytes = 0;
  uint64_t min_align = 4096;
  for (const auto& s : ptd.segments()) {
    total_seg_bytes += s.size;
    if (s.file_offset != 0) {
      uint64_t a = s.file_offset & (~s.file_offset + 1);
      min_align = std::min(min_align, a);
    }
  }
  std::printf("PTD: %s (%.2f GiB)\n", path.c_str(), static_cast<double>(ptd.file_size()) / (1024.0 * 1024.0 * 1024.0));
  std::printf("Header: version=%u root=%u fb_off=%llu fb_size=%llu seg_base=%llu seg_data=%llu\n",
              h.version, h.root_offset,
              static_cast<unsigned long long>(h.flatbuffer_offset),
              static_cast<unsigned long long>(h.flatbuffer_size),
              static_cast<unsigned long long>(h.segment_base_offset),
              static_cast<unsigned long long>(h.segment_data_size));
  std::printf("Entries: %zu named_data, %zu unique segments, %.2f GiB unique payload, min_align=%llu B\n",
              ptd.entries().size(), ptd.segments().size(),
              static_cast<double>(total_seg_bytes) / (1024.0 * 1024.0 * 1024.0),
              static_cast<unsigned long long>(min_align));

  if (dump_all || !filter.empty()) {
    size_t shown = 0;
    for (const auto& e : ptd.entries()) {
      if (!filter.empty() && e.fqn.find(filter) == std::string::npos &&
          e.key.find(filter) == std::string::npos) {
        continue;
      }
      std::printf("  [seg=%4u off=%12llu size=%12llu] %s\n",
                  e.segment_index,
                  static_cast<unsigned long long>(e.file_offset),
                  static_cast<unsigned long long>(e.size),
                  e.fqn.c_str());
      ++shown;
    }
    std::printf("Shown: %zu entries\n", shown);
  }
  return 0;
}
