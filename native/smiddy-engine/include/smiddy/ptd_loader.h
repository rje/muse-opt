#pragma once

#include "smiddy/platform_fs.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace smiddy {

struct PtdSegment {
  uint64_t file_offset = 0;  // Absolute byte offset from start of .ptd file.
  uint64_t size = 0;
};

struct PtdEntry {
  std::string key;           // Raw FlatTensor key (e.g. "cuda_fqn_weight:cuda:<fqn>:<sha256>").
  std::string fqn;           // Canonicalized FQN (prefix/hash stripped when present).
  uint32_t segment_index = 0;
  uint64_t file_offset = 0;
  uint64_t size = 0;
};

struct PtdHeader {
  uint32_t root_offset = 0;
  uint64_t flatbuffer_offset = 0;
  uint64_t flatbuffer_size = 0;
  uint64_t segment_base_offset = 0;
  uint64_t segment_data_size = 0;
  uint32_t version = 0;
};

// Zero-dependency mmap reader for ExecuTorch FlatTensor ("FT01" / "FH01") `.ptd` files.
// Reads weights directly from existing HuggingFace `aoti_cuda_blob.ptd` artifacts with
// zero ExecuTorch/flatbuffers/Python dependencies.
class PtdArchive {
 public:
  bool open(const std::string& path, std::string* err = nullptr);
  void close() noexcept;

  bool is_open() const noexcept { return file_.is_open(); }
  uint64_t file_size() const noexcept { return file_.size(); }
  const uint8_t* raw_data() const noexcept { return file_.is_open() ? file_.data() : nullptr; }
  const PtdHeader& header() const noexcept { return header_; }
  const std::vector<PtdSegment>& segments() const noexcept { return segments_; }
  const std::vector<PtdEntry>& entries() const noexcept { return entries_; }

  // Look up by canonical FQN (e.g. "model.layers.0.mlp.gate_up.original0") or raw key.
  const PtdEntry* find(std::string_view key_or_fqn) const noexcept;

  // Returns direct mmap pointer for an entry, or nullptr if out of bounds.
  const uint8_t* data_ptr(const PtdEntry& entry) const noexcept {
    if (!file_.is_open() || entry.file_offset + entry.size > file_.size()) {
      return nullptr;
    }
    return file_.data() + entry.file_offset;
  }

  // Validates entry existence and exact byte size against static model schema.
  const uint8_t* require_tensor(
      std::string_view fqn, uint64_t expected_bytes, std::string* err = nullptr) const noexcept;

  // Strips "cuda_fqn_weight:cuda:<fqn>:<hexhash>" -> "<fqn>" (returns input if unmatched).
  static std::string canonicalize_fqn(std::string_view raw_key);

 private:
  MappedFile file_;
  PtdHeader header_{};
  std::vector<PtdSegment> segments_;
  std::vector<PtdEntry> entries_;
  std::unordered_map<std::string, size_t> by_key_;
  std::unordered_map<std::string, size_t> by_fqn_;
};

}  // namespace smiddy
