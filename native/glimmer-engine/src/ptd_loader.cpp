#include "glimmer/ptd_loader.h"

#include <cstring>
#include <limits>

namespace glimmer {

namespace {

inline bool read_u16_le(const uint8_t* buf, size_t len, size_t off, uint16_t* out) {
  if (off > len || len - off < 2) return false;
  *out = static_cast<uint16_t>(buf[off]) | (static_cast<uint16_t>(buf[off + 1]) << 8);
  return true;
}

inline bool read_i32_le(const uint8_t* buf, size_t len, size_t off, int32_t* out) {
  if (off > len || len - off < 4) return false;
  uint32_t v = static_cast<uint32_t>(buf[off]) | (static_cast<uint32_t>(buf[off + 1]) << 8) |
               (static_cast<uint32_t>(buf[off + 2]) << 16) |
               (static_cast<uint32_t>(buf[off + 3]) << 24);
  *out = static_cast<int32_t>(v);
  return true;
}

inline bool read_u32_le(const uint8_t* buf, size_t len, size_t off, uint32_t* out) {
  if (off > len || len - off < 4) return false;
  *out = static_cast<uint32_t>(buf[off]) | (static_cast<uint32_t>(buf[off + 1]) << 8) |
         (static_cast<uint32_t>(buf[off + 2]) << 16) | (static_cast<uint32_t>(buf[off + 3]) << 24);
  return true;
}

inline bool read_u64_le(const uint8_t* buf, size_t len, size_t off, uint64_t* out) {
  if (off > len || len - off < 8) return false;
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(buf[off + i]) << (i * 8);
  }
  *out = v;
  return true;
}

// Minimal bounds-checked FlatBuffer table accessor (little-endian).
struct FbTable {
  const uint8_t* buf = nullptr;
  size_t len = 0;
  size_t pos = 0;       // Byte offset of table start (contains soffset_t to vtable).
  size_t vtable = 0;    // Byte offset of vtable.
  uint16_t vtable_len = 0;

  bool init(const uint8_t* b, size_t l, size_t p) {
    buf = b;
    len = l;
    pos = p;
    int32_t voff = 0;
    if (!read_i32_le(buf, len, pos, &voff)) return false;
    int64_t vt = static_cast<int64_t>(pos) - static_cast<int64_t>(voff);
    if (vt < 0 || static_cast<size_t>(vt) >= len) return false;
    vtable = static_cast<size_t>(vt);
    if (!read_u16_le(buf, len, vtable, &vtable_len)) return false;
    if (vtable_len < 4 || vtable + vtable_len > len) return false;
    return true;
  }

  // Returns absolute field offset inside buf, or 0 if field is absent.
  size_t field_pos(uint16_t vtable_slot_bytes) const {
    if (vtable_slot_bytes + 2 > vtable_len) return 0;
    uint16_t rel = 0;
    if (!read_u16_le(buf, len, vtable + vtable_slot_bytes, &rel) || rel == 0) return 0;
    size_t abs = pos + rel;
    return abs < len ? abs : 0;
  }

  bool get_u32(uint16_t slot, uint32_t def, uint32_t* out) const {
    size_t fp = field_pos(slot);
    if (!fp) {
      *out = def;
      return true;
    }
    return read_u32_le(buf, len, fp, out);
  }

  bool get_u64(uint16_t slot, uint64_t def, uint64_t* out) const {
    size_t fp = field_pos(slot);
    if (!fp) {
      *out = def;
      return true;
    }
    return read_u64_le(buf, len, fp, out);
  }

  bool get_string(uint16_t slot, std::string* out) const {
    out->clear();
    size_t fp = field_pos(slot);
    if (!fp) return true;
    uint32_t rel = 0;
    if (!read_u32_le(buf, len, fp, &rel)) return false;
    size_t sp = fp + rel;
    uint32_t slen = 0;
    if (!read_u32_le(buf, len, sp, &slen)) return false;
    if (sp + 4 > len || slen > len - (sp + 4)) return false;
    out->assign(reinterpret_cast<const char*>(buf + sp + 4), slen);
    return true;
  }

  bool get_vector_header(uint16_t slot, size_t* vec_data_pos, uint32_t* count) const {
    *vec_data_pos = 0;
    *count = 0;
    size_t fp = field_pos(slot);
    if (!fp) return true;
    uint32_t rel = 0;
    if (!read_u32_le(buf, len, fp, &rel)) return false;
    size_t vp = fp + rel;
    if (!read_u32_le(buf, len, vp, count)) return false;
    *vec_data_pos = vp + 4;
    if (*count > (len - *vec_data_pos) / 4) return false;
    return true;
  }
};

bool is_hex_str(std::string_view sv) {
  if (sv.empty()) return false;
  for (char c : sv) {
    bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    if (!ok) return false;
  }
  return true;
}

}  // namespace

std::string PtdArchive::canonicalize_fqn(std::string_view raw_key) {
  constexpr std::string_view kPrefix = "cuda_fqn_weight:cuda:";
  if (raw_key.size() <= kPrefix.size() || raw_key.substr(0, kPrefix.size()) != kPrefix) {
    return std::string(raw_key);
  }
  std::string_view rest = raw_key.substr(kPrefix.size());
  size_t last_colon = rest.rfind(':');
  if (last_colon != std::string_view::npos && last_colon > 0) {
    std::string_view suffix = rest.substr(last_colon + 1);
    if (suffix.size() >= 8 && is_hex_str(suffix)) {
      return std::string(rest.substr(0, last_colon));
    }
  }
  return std::string(rest);
}

void PtdArchive::close() noexcept {
  file_.close();
  header_ = {};
  segments_.clear();
  entries_.clear();
  by_key_.clear();
  by_fqn_.clear();
}

bool PtdArchive::open(const std::string& path, std::string* err) {
  close();
  if (!file_.open(path, err)) {
    return false;
  }
  const uint8_t* buf = file_.data();
  const size_t fsize = file_.size();
  if (fsize < 64) {
    if (err) *err = "file too small for FlatTensor header (<64 B)";
    close();
    return false;
  }

  // FlatBuffer file identifier ("FT01") at bytes 4..7, root offset at 0..3.
  if (std::memcmp(buf + 4, "FT01", 4) != 0) {
    if (err) *err = "invalid FlatTensor file identifier (expected FT01)";
    close();
    return false;
  }
  // Extended FlatTensorHeader ("FH01") at bytes 8..47.
  if (std::memcmp(buf + 8, "FH01", 4) != 0) {
    if (err) *err = "invalid FlatTensorHeader magic (expected FH01)";
    close();
    return false;
  }
  uint32_t hdr_len = 0;
  if (!read_u32_le(buf, fsize, 12, &hdr_len) || hdr_len < 40) {
    if (err) *err = "invalid FlatTensorHeader length (<40)";
    close();
    return false;
  }

  PtdHeader h{};
  if (!read_u32_le(buf, fsize, 0, &h.root_offset) ||
      !read_u64_le(buf, fsize, 16, &h.flatbuffer_offset) ||
      !read_u64_le(buf, fsize, 24, &h.flatbuffer_size) ||
      !read_u64_le(buf, fsize, 32, &h.segment_base_offset) ||
      !read_u64_le(buf, fsize, 40, &h.segment_data_size)) {
    if (err) *err = "failed reading FlatTensorHeader fields";
    close();
    return false;
  }

  if (h.segment_base_offset > fsize ||
      h.segment_data_size > fsize - h.segment_base_offset) {
    if (err) *err = "FlatTensor segment region extends past EOF";
    close();
    return false;
  }

  // FlatBuffer offsets in `.ptd` are relative to file byte 0.
  const size_t fb_limit =
      std::min<size_t>(fsize, static_cast<size_t>(h.flatbuffer_offset + h.flatbuffer_size));
  FbTable root{};
  if (!root.init(buf, fb_limit > h.root_offset ? fb_limit : fsize, h.root_offset)) {
    if (err) *err = "failed parsing FlatTensor root table";
    close();
    return false;
  }
  if (!root.get_u32(/*slot=*/4, 0, &h.version)) {
    if (err) *err = "failed reading FlatTensor.version";
    close();
    return false;
  }

  // FlatTensor.segments: [DataSegment] at vtable slot 6.
  size_t seg_vec = 0;
  uint32_t seg_count = 0;
  if (!root.get_vector_header(/*slot=*/6, &seg_vec, &seg_count)) {
    if (err) *err = "failed reading FlatTensor.segments";
    close();
    return false;
  }
  segments_.reserve(seg_count);
  for (uint32_t i = 0; i < seg_count; ++i) {
    size_t elem_slot = seg_vec + static_cast<size_t>(i) * 4;
    uint32_t rel = 0;
    if (!read_u32_le(root.buf, root.len, elem_slot, &rel)) {
      if (err) *err = "corrupt DataSegment offset";
      close();
      return false;
    }
    FbTable seg{};
    if (!seg.init(root.buf, root.len, elem_slot + rel)) {
      if (err) *err = "corrupt DataSegment table";
      close();
      return false;
    }
    uint64_t off = 0, sz = 0;
    if (!seg.get_u64(/*slot=*/4, 0, &off) || !seg.get_u64(/*slot=*/6, 0, &sz)) {
      if (err) *err = "corrupt DataSegment fields";
      close();
      return false;
    }
    if (off > std::numeric_limits<uint64_t>::max() - h.segment_base_offset) {
      if (err) *err = "DataSegment offset overflow";
      close();
      return false;
    }
    uint64_t abs_off = h.segment_base_offset + off;
    if (abs_off > fsize || sz > fsize - abs_off) {
      if (err) *err = "DataSegment extends past EOF";
      close();
      return false;
    }
    segments_.push_back(PtdSegment{abs_off, sz});
  }

  // FlatTensor.named_data: [NamedData] at vtable slot 8.
  size_t nd_vec = 0;
  uint32_t nd_count = 0;
  if (!root.get_vector_header(/*slot=*/8, &nd_vec, &nd_count)) {
    if (err) *err = "failed reading FlatTensor.named_data";
    close();
    return false;
  }
  entries_.reserve(nd_count);
  by_key_.reserve(nd_count);
  by_fqn_.reserve(nd_count);

  for (uint32_t i = 0; i < nd_count; ++i) {
    size_t elem_slot = nd_vec + static_cast<size_t>(i) * 4;
    uint32_t rel = 0;
    if (!read_u32_le(root.buf, root.len, elem_slot, &rel)) {
      if (err) *err = "corrupt NamedData offset";
      close();
      return false;
    }
    FbTable nd{};
    if (!nd.init(root.buf, root.len, elem_slot + rel)) {
      if (err) *err = "corrupt NamedData table";
      close();
      return false;
    }
    PtdEntry e{};
    if (!nd.get_string(/*slot=*/4, &e.key) || !nd.get_u32(/*slot=*/6, 0, &e.segment_index)) {
      if (err) *err = "corrupt NamedData fields";
      close();
      return false;
    }
    if (e.segment_index >= segments_.size()) {
      if (err) *err = "NamedData.segment_index out of range for key: " + e.key;
      close();
      return false;
    }
    e.fqn = canonicalize_fqn(e.key);
    e.file_offset = segments_[e.segment_index].file_offset;
    e.size = segments_[e.segment_index].size;

    const size_t idx = entries_.size();
    by_key_.emplace(e.key, idx);
    // Keep first occurrence if duplicate FQN exists; callers can query raw key if needed.
    by_fqn_.emplace(e.fqn, idx);
    entries_.push_back(std::move(e));
  }

  header_ = h;
  return true;
}

const PtdEntry* PtdArchive::find(std::string_view key_or_fqn) const noexcept {
  std::string k(key_or_fqn);
  if (auto it = by_fqn_.find(k); it != by_fqn_.end()) {
    return &entries_[it->second];
  }
  if (auto it = by_key_.find(k); it != by_key_.end()) {
    return &entries_[it->second];
  }
  return nullptr;
}

const uint8_t* PtdArchive::require_tensor(
    std::string_view fqn, uint64_t expected_bytes, std::string* err) const noexcept {
  const PtdEntry* e = find(fqn);
  if (!e) {
    if (err) *err = "missing tensor in .ptd: " + std::string(fqn);
    return nullptr;
  }
  if (e->size != expected_bytes) {
    if (err) {
      *err = "size mismatch for " + std::string(fqn) + ": expected " +
             std::to_string(expected_bytes) + " B, got " + std::to_string(e->size) + " B";
    }
    return nullptr;
  }
  return data_ptr(*e);
}

}  // namespace glimmer
