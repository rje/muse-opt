#include "smiddy/weight_archive.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

namespace smiddy {

namespace {

constexpr uint64_t kMaxHeaderLen = 64ULL * 1024ULL * 1024ULL;

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(p[i]) << (i * 8);
  }
  return v;
}

inline void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0x10FFFFu) {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

// Strict, zero-dependency, bounds-checked JSON cursor for safetensors headers.
struct JsonCursor {
  const char* p = nullptr;
  const char* end = nullptr;
  std::string err;

  void skip_ws() noexcept {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) {
      ++p;
    }
  }

  bool fail(std::string msg) {
    if (err.empty()) err = std::move(msg);
    return false;
  }

  bool expect(char c) {
    skip_ws();
    if (p >= end || *p != c) {
      return fail(std::string("expected '") + c + "' in safetensors JSON header");
    }
    ++p;
    return true;
  }

  bool parse_hex4(uint32_t* out) {
    if (end - p < 4) return fail("truncated \\u escape in safetensors JSON header");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = *p++;
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else return fail("invalid hex digit in \\u escape");
    }
    *out = v;
    return true;
  }

  bool parse_string(std::string* out) {
    out->clear();
    skip_ws();
    if (p >= end || *p != '"') return fail("expected string in safetensors JSON header");
    ++p;
    while (p < end) {
      char c = *p++;
      if (c == '"') return true;
      if (c == '\\') {
        if (p >= end) return fail("truncated escape in safetensors JSON header");
        char e = *p++;
        switch (e) {
          case '"': out->push_back('"'); break;
          case '\\': out->push_back('\\'); break;
          case '/': out->push_back('/'); break;
          case 'b': out->push_back('\b'); break;
          case 'f': out->push_back('\f'); break;
          case 'n': out->push_back('\n'); break;
          case 'r': out->push_back('\r'); break;
          case 't': out->push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0;
            if (!parse_hex4(&cp)) return false;
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (end - p >= 2 && p[0] == '\\' && p[1] == 'u') {
                p += 2;
                uint32_t low = 0;
                if (!parse_hex4(&low)) return false;
                if (low >= 0xDC00u && low <= 0xDFFFu) {
                  cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                }
              }
            }
            append_utf8(*out, cp);
            break;
          }
          default: return fail("invalid escape sequence in safetensors JSON header");
        }
      } else if (static_cast<unsigned char>(c) < 0x20u) {
        return fail("unescaped control character in safetensors JSON header");
      } else {
        out->push_back(c);
      }
    }
    return fail("unterminated string in safetensors JSON header");
  }

  bool parse_i64(int64_t* out) {
    skip_ws();
    if (p >= end) return fail("expected integer in safetensors JSON header");
    const char* start = p;
    if (*p == '-') ++p;
    if (p >= end || !(*p >= '0' && *p <= '9')) {
      return fail("invalid integer in safetensors JSON header");
    }
    while (p < end && *p >= '0' && *p <= '9') ++p;
    int64_t v = 0;
    auto res = std::from_chars(start, p, v);
    if (res.ec != std::errc() || res.ptr != p) {
      return fail("integer overflow in safetensors JSON header");
    }
    *out = v;
    return true;
  }

  bool parse_u64(uint64_t* out) {
    skip_ws();
    if (p >= end || !(*p >= '0' && *p <= '9')) {
      return fail("expected unsigned integer in safetensors JSON header");
    }
    const char* start = p;
    while (p < end && *p >= '0' && *p <= '9') ++p;
    uint64_t v = 0;
    auto res = std::from_chars(start, p, v);
    if (res.ec != std::errc() || res.ptr != p) {
      return fail("unsigned integer overflow in safetensors JSON header");
    }
    *out = v;
    return true;
  }

  bool parse_double(double* out) {
    skip_ws();
    if (p >= end) return fail("expected number in JSON");
    const char* start = p;
    if (*p == '-') ++p;
    if (p >= end || !(*p >= '0' && *p <= '9')) return fail("invalid number in JSON");
    while (p < end && *p >= '0' && *p <= '9') ++p;
    if (p < end && *p == '.') { ++p; while (p < end && *p >= '0' && *p <= '9') ++p; }
    if (p < end && (*p == 'e' || *p == 'E')) {
      ++p;
      if (p < end && (*p == '+' || *p == '-')) ++p;
      while (p < end && *p >= '0' && *p <= '9') ++p;
    }
    std::string tmp(start, static_cast<size_t>(p - start));
    char* endp = nullptr;
    double v = std::strtod(tmp.c_str(), &endp);
    if (endp == tmp.c_str() || *endp != '\0') return fail("failed parsing number in JSON");
    *out = v;
    return true;
  }

  bool parse_bool(bool* out) {
    skip_ws();
    if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; *out = true; return true; }
    if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; *out = false; return true; }
    return fail("expected boolean in JSON");
  }

  bool skip_value(int depth = 0) {
    if (depth > 32) return fail("JSON nesting too deep");
    skip_ws();
    if (p >= end) return fail("unexpected end of JSON");
    char c = *p;
    if (c == '"') {
      std::string dummy;
      return parse_string(&dummy);
    }
    if (c == '{') {
      ++p;
      skip_ws();
      if (p < end && *p == '}') { ++p; return true; }
      for (;;) {
        std::string k;
        if (!parse_string(&k) || !expect(':') || !skip_value(depth + 1)) return false;
        skip_ws();
        if (p < end && *p == ',') { ++p; continue; }
        return expect('}');
      }
    }
    if (c == '[') {
      ++p;
      skip_ws();
      if (p < end && *p == ']') { ++p; return true; }
      for (;;) {
        if (!skip_value(depth + 1)) return false;
        skip_ws();
        if (p < end && *p == ',') { ++p; continue; }
        return expect(']');
      }
    }
    if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; return true; }
    if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; return true; }
    if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) { p += 4; return true; }
    if (c == '-' || (c >= '0' && c <= '9')) {
      if (*p == '-') ++p;
      while (p < end && *p >= '0' && *p <= '9') ++p;
      if (p < end && *p == '.') { ++p; while (p < end && *p >= '0' && *p <= '9') ++p; }
      if (p < end && (*p == 'e' || *p == 'E')) {
        ++p;
        if (p < end && (*p == '+' || *p == '-')) ++p;
        while (p < end && *p >= '0' && *p <= '9') ++p;
      }
      return true;
    }
    return fail("unexpected token in safetensors JSON header");
  }
};

int parse_marlin_mode(std::string_view s, int def) {
  if (s.empty()) return def;
  std::string low(s);
  std::transform(low.begin(), low.end(), low.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (low == "w4a16" || low == "0") return 0;
  if (low == "w4a8" || low == "1") return 1;
  if (low == "w4a4" || low == "2") return 2;
  return def;
}

}  // namespace

size_t WeightArchive::dtype_item_size(std::string_view dtype) noexcept {
  if (dtype == "U8" || dtype == "I8" || dtype == "BOOL" ||
      dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1;
  if (dtype == "BF16" || dtype == "F16" || dtype == "I16" || dtype == "U16") return 2;
  if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
  if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
  return 0;
}

const char* WeightArchive::format_name() const noexcept {
  switch (format_) {
    case ArchiveFormat::Ptd: return "ptd";
    case ArchiveFormat::Safetensors: return "safetensors";
    case ArchiveFormat::SafetensorsDir: return "safetensors_dir";
    default: return "none";
  }
}

uint64_t WeightArchive::file_size() const noexcept {
  if (format_ == ArchiveFormat::Ptd) return ptd_.file_size();
  if (format_ == ArchiveFormat::Safetensors || format_ == ArchiveFormat::SafetensorsDir) {
    uint64_t total = 0;
    for (const auto& s : st_shards_) total += s.size();
    return total;
  }
  return 0;
}

void WeightArchive::close() noexcept {
  format_ = ArchiveFormat::None;
  ptd_.close();
  st_shards_.clear();
  config_json_.clear();
  entries_.clear();
  by_name_.clear();
  metadata_.clear();
}

void WeightArchive::advise_dontneed(
    const std::vector<std::pair<const void*, size_t>>& keep_ranges) const noexcept {
#ifdef __linux__
  auto drop = [&keep_ranges](const uint8_t* p, size_t n) {
    if (!p || n == 0) return;
    long pg_l = sysconf(_SC_PAGESIZE);
    if (pg_l <= 0) return;
    const uintptr_t pg = static_cast<uintptr_t>(pg_l);
    const uintptr_t base = reinterpret_cast<uintptr_t>(p);
    const uintptr_t end = base + n;
    const uintptr_t pg_mask = pg - uintptr_t{1};
    const uintptr_t base_al = base & ~pg_mask;
    const uintptr_t end_al = end & ~pg_mask;
    if (end_al <= base_al) return;

    std::vector<std::pair<uintptr_t, uintptr_t>> keeps;
    for (const auto& kr : keep_ranges) {
      if (!kr.first || kr.second == 0) continue;
      const uintptr_t ka = reinterpret_cast<uintptr_t>(kr.first);
      const uintptr_t kb = ka + kr.second;
      if (kb <= base || ka >= end) continue;
      const uintptr_t ks = std::max(base_al, std::max(ka, base) & ~pg_mask);
      const uintptr_t ke = std::min(end_al, (std::min(kb, end) + pg_mask) & ~pg_mask);
      if (ke > ks) keeps.emplace_back(ks, ke);
    }
    std::sort(keeps.begin(), keeps.end());
    std::vector<std::pair<uintptr_t, uintptr_t>> merged;
    for (const auto& iv : keeps) {
      if (!merged.empty() && iv.first <= merged.back().second) {
        merged.back().second = std::max(merged.back().second, iv.second);
      } else {
        merged.push_back(iv);
      }
    }
    uintptr_t cur = base_al;
    for (const auto& iv : merged) {
      if (iv.first > cur) {
        madvise(reinterpret_cast<void*>(cur), iv.first - cur, MADV_DONTNEED);
      }
      cur = std::max(cur, iv.second);
    }
    if (end_al > cur) {
      madvise(reinterpret_cast<void*>(cur), end_al - cur, MADV_DONTNEED);
    }
  };
  if (format_ == ArchiveFormat::Ptd) {
    drop(ptd_.raw_data(), static_cast<size_t>(ptd_.file_size()));
  } else if (format_ == ArchiveFormat::Safetensors || format_ == ArchiveFormat::SafetensorsDir) {
    for (const auto& s : st_shards_) {
      drop(s.data(), s.size());
    }
  }
#else
  (void)keep_ranges;
#endif
}

const std::string& WeightArchive::shard_path(size_t shard_idx) const noexcept {
  static const std::string kEmpty;
  if (shard_idx >= st_shards_.size()) return kEmpty;
  return st_shards_[shard_idx].path();
}

void WeightArchive::advise_dontneed_range(const void* ptr, size_t bytes) const noexcept {
#ifdef __linux__
  if (!ptr || bytes == 0) return;
  long pg_l = sysconf(_SC_PAGESIZE);
  if (pg_l <= 0) return;
  const uintptr_t pg = static_cast<uintptr_t>(pg_l);
  const uintptr_t pg_mask = pg - uintptr_t{1};
  const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t end = base + bytes;
  const uintptr_t base_al = (base + pg_mask) & ~pg_mask;
  const uintptr_t end_al = end & ~pg_mask;
  if (end_al > base_al) {
    madvise(reinterpret_cast<void*>(base_al), end_al - base_al, MADV_DONTNEED);
  }
#else
  (void)ptr;
  (void)bytes;
#endif
}

static std::string read_text_file_opt(const std::filesystem::path& p) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(p, ec)) return {};
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return {};
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

bool WeightArchive::open(const std::string& path, std::string* err) {
  close();

  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path fp(path);
  if (fs::is_directory(fp, ec)) {
    return open_safetensors_dir(path, err);
  }
  const std::string fname = fp.filename().string();
  if (fname == "model.safetensors.index.json" || fname == "config.json") {
    return open_safetensors_dir(fp.parent_path().empty() ? "." : fp.parent_path().string(), err);
  }

  // Sniff magic bytes without relying on file extension.
  // Legacy ExecuTorch FlatTensor `.ptd` has "FT01" at offset 4 and "FH01" at offset 8.
  MappedFile probe;
  if (!probe.open(path, err)) {
    return false;
  }
  if (probe.size() < 12) {
    if (err) *err = "weight archive too small (<12 B): " + path;
    return false;
  }
  const uint8_t* p = probe.data();
  const bool is_ptd = (std::memcmp(p + 4, "FT01", 4) == 0 && std::memcmp(p + 8, "FH01", 4) == 0);
  probe.close();

  if (is_ptd) {
    if (!ptd_.open(path, err)) {
      return false;
    }
    entries_.reserve(ptd_.entries().size());
    by_name_.reserve(ptd_.entries().size() * 2);
    for (const auto& e : ptd_.entries()) {
      size_t idx = entries_.size();
      TensorInfo ti{};
      ti.name = e.fqn;
      ti.file_offset = e.file_offset;
      ti.nbytes = e.size;
      by_name_.emplace(e.fqn, idx);
      if (e.key != e.fqn) {
        by_name_.emplace(e.key, idx);
      }
      entries_.push_back(std::move(ti));
    }
    format_ = ArchiveFormat::Ptd;
    return true;
  }

  return open_safetensors(path, err);
}

bool WeightArchive::open_safetensors_dir(const std::string& dir_path, std::string* err) {
  namespace fs = std::filesystem;
  fs::path dir(dir_path);
  std::vector<fs::path> shard_paths;

  const fs::path idx_path = dir / "model.safetensors.index.json";
  const std::string idx_text = read_text_file_opt(idx_path);
  if (!idx_text.empty()) {
    std::set<std::string> uniq_shards;
    JsonCursor jc{idx_text.data(), idx_text.data() + idx_text.size(), ""};
    if (!jc.expect('{')) {
      if (err) *err = "invalid index.json: " + jc.err;
      close();
      return false;
    }
    jc.skip_ws();
    if (jc.p < jc.end && *jc.p != '}') {
      for (;;) {
        std::string key;
        if (!jc.parse_string(&key) || !jc.expect(':')) {
          if (err) *err = "invalid index.json: " + jc.err;
          close();
          return false;
        }
        if (key == "weight_map") {
          if (!jc.expect('{')) {
            if (err) *err = "invalid weight_map in index.json: " + jc.err;
            close();
            return false;
          }
          jc.skip_ws();
          if (jc.p < jc.end && *jc.p != '}') {
            for (;;) {
              std::string tname, sname;
              if (!jc.parse_string(&tname) || !jc.expect(':') || !jc.parse_string(&sname)) {
                if (err) *err = "invalid weight_map entry in index.json: " + jc.err;
                close();
                return false;
              }
              uniq_shards.insert(std::move(sname));
              jc.skip_ws();
              if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
              if (!jc.expect('}')) {
                if (err) *err = "invalid weight_map closing brace: " + jc.err;
                close();
                return false;
              }
              break;
            }
          } else {
            if (!jc.expect('}')) { close(); return false; }
          }
        } else if (!jc.skip_value()) {
          if (err) *err = "invalid index.json value: " + jc.err;
          close();
          return false;
        }
        jc.skip_ws();
        if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
        if (!jc.expect('}')) {
          if (err) *err = "invalid index.json closing brace: " + jc.err;
          close();
          return false;
        }
        break;
      }
    }
    for (const auto& s : uniq_shards) shard_paths.push_back(dir / s);
  } else {
    std::error_code ec;
    std::vector<fs::path> all_st;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
      if (ent.is_regular_file(ec) && ent.path().extension() == ".safetensors") {
        all_st.push_back(ent.path());
      }
    }
    std::sort(all_st.begin(), all_st.end());
    for (const auto& p : all_st) {
      if (all_st.size() > 1 && p.filename() == "vision.safetensors") continue;
      shard_paths.push_back(p);
    }
  }

  if (shard_paths.empty()) {
    if (err) *err = "no .safetensors shards found in directory: " + dir_path;
    close();
    return false;
  }

  st_shards_.reserve(shard_paths.size());
  for (size_t s = 0; s < shard_paths.size(); ++s) {
    if (!load_safetensors_shard(shard_paths[s].string(), s, err)) {
      close();
      return false;
    }
  }
  config_json_ = read_text_file_opt(dir / "config.json");
  format_ = ArchiveFormat::SafetensorsDir;
  return true;
}

bool WeightArchive::open_safetensors(const std::string& path, std::string* err) {
  if (!load_safetensors_shard(path, 0, err)) {
    close();
    return false;
  }
  if (metadata_.find("num_layers") == metadata_.end()) {
    namespace fs = std::filesystem;
    fs::path parent = fs::path(path).parent_path();
    config_json_ = read_text_file_opt((parent.empty() ? fs::path(".") : parent) / "config.json");
  }
  format_ = ArchiveFormat::Safetensors;
  return true;
}

bool WeightArchive::load_safetensors_shard(const std::string& path, size_t shard_idx, std::string* err) {
  MappedFile mf;
  if (!mf.open(path, err)) {
    return false;
  }
  const uint8_t* buf = mf.data();
  const uint64_t fsize = mf.size();
  if (fsize < 10) {
    if (err) *err = "safetensors file too small (<10 B): " + path;
    return false;
  }
  const uint64_t header_len = read_u64_le(buf);
  if (header_len == 0 || header_len > kMaxHeaderLen || header_len > fsize - 8) {
    if (err) {
      *err = "invalid safetensors header length (" + std::to_string(header_len) + ") in " + path;
    }
    return false;
  }
  const uint64_t data_base = 8 + header_len;
  const uint64_t data_span = fsize - data_base;

  JsonCursor jc{};
  jc.p = reinterpret_cast<const char*>(buf + 8);
  jc.end = jc.p + header_len;

  if (!jc.expect('{')) {
    if (err) *err = jc.err;
    return false;
  }
  jc.skip_ws();
  if (jc.p < jc.end && *jc.p == '}') {
    ++jc.p;
  } else {
    for (;;) {
      std::string key;
      if (!jc.parse_string(&key) || !jc.expect(':')) {
        if (err) *err = jc.err;
        return false;
      }
      if (key == "__metadata__") {
        if (!jc.expect('{')) {
          if (err) *err = jc.err;
          return false;
        }
        jc.skip_ws();
        if (jc.p < jc.end && *jc.p == '}') {
          ++jc.p;
        } else {
          for (;;) {
            std::string mk, mv;
            if (!jc.parse_string(&mk) || !jc.expect(':') || !jc.parse_string(&mv)) {
              if (err) *err = jc.err;
              return false;
            }
            if (metadata_.find(mk) == metadata_.end()) {
              metadata_[std::move(mk)] = std::move(mv);
            }
            jc.skip_ws();
            if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
            if (!jc.expect('}')) {
              if (err) *err = jc.err;
              return false;
            }
            break;
          }
        }
      } else {
        TensorInfo ti{};
        ti.name = std::move(key);
        ti.shard_idx = shard_idx;
        bool has_dtype = false, has_shape = false, has_offsets = false;
        uint64_t off_begin = 0, off_end = 0;

        if (!jc.expect('{')) {
          if (err) *err = jc.err;
          return false;
        }
        jc.skip_ws();
        if (jc.p < jc.end && *jc.p == '}') {
          ++jc.p;
        } else {
          for (;;) {
            std::string fk;
            if (!jc.parse_string(&fk) || !jc.expect(':')) {
              if (err) *err = jc.err;
              return false;
            }
            if (fk == "dtype") {
              if (!jc.parse_string(&ti.dtype)) {
                if (err) *err = jc.err;
                return false;
              }
              has_dtype = true;
            } else if (fk == "shape") {
              if (!jc.expect('[')) {
                if (err) *err = jc.err;
                return false;
              }
              jc.skip_ws();
              if (jc.p < jc.end && *jc.p == ']') {
                ++jc.p;
              } else {
                for (;;) {
                  int64_t d = 0;
                  if (!jc.parse_i64(&d) || d < 0) {
                    if (err) *err = jc.err.empty() ? "negative dimension in safetensors shape" : jc.err;
                    return false;
                  }
                  ti.shape.push_back(d);
                  jc.skip_ws();
                  if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
                  if (!jc.expect(']')) {
                    if (err) *err = jc.err;
                    return false;
                  }
                  break;
                }
              }
              has_shape = true;
            } else if (fk == "data_offsets") {
              if (!jc.expect('[') || !jc.parse_u64(&off_begin) ||
                  !jc.expect(',') || !jc.parse_u64(&off_end) || !jc.expect(']')) {
                if (err) *err = jc.err;
                return false;
              }
              has_offsets = true;
            } else {
              if (!jc.skip_value()) {
                if (err) *err = jc.err;
                return false;
              }
            }
            jc.skip_ws();
            if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
            if (!jc.expect('}')) {
              if (err) *err = jc.err;
              return false;
            }
            break;
          }
        }

        if (!has_dtype || !has_shape || !has_offsets) {
          if (err) *err = "incomplete tensor metadata for " + ti.name;
          return false;
        }
        if (off_begin > off_end || off_end > data_span) {
          if (err) *err = "data_offsets out of bounds for " + ti.name;
          return false;
        }
        const uint64_t nbytes = off_end - off_begin;
        const size_t item_sz = dtype_item_size(ti.dtype);
        if (item_sz > 0) {
          uint64_t elems = 1;
          for (int64_t d : ti.shape) {
            uint64_t ud = static_cast<uint64_t>(d);
            if (ud != 0 && elems > std::numeric_limits<uint64_t>::max() / ud) {
              if (err) *err = "shape element overflow for " + ti.name;
              return false;
            }
            elems *= ud;
          }
          if (elems > std::numeric_limits<uint64_t>::max() / item_sz ||
              elems * item_sz != nbytes) {
            if (err) {
              *err = "shape*dtype byte size mismatch for " + ti.name + ": got " +
                     std::to_string(nbytes) + " B, expected " + std::to_string(elems * item_sz) + " B";
            }
            return false;
          }
        }
        ti.file_offset = data_base + off_begin;
        ti.nbytes = nbytes;
        const size_t idx = entries_.size();
        if (!by_name_.emplace(ti.name, idx).second) {
          if (err) *err = "duplicate tensor key in safetensors: " + ti.name;
          return false;
        }
        entries_.push_back(std::move(ti));
      }

      jc.skip_ws();
      if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
      if (!jc.expect('}')) {
        if (err) *err = jc.err;
        return false;
      }
      break;
    }
  }

  jc.skip_ws();
  if (jc.p != jc.end) {
    if (err) *err = "unexpected trailing bytes in safetensors JSON header";
    return false;
  }

  st_shards_.push_back(std::move(mf));
  return true;
}

const TensorInfo* WeightArchive::find(std::string_view name) const noexcept {
  auto it = by_name_.find(std::string(name));
  if (it == by_name_.end()) return nullptr;
  return &entries_[it->second];
}

const TensorInfo* WeightArchive::find_any(
    std::initializer_list<std::string_view> names) const noexcept {
  for (std::string_view n : names) {
    if (const TensorInfo* ti = find(n)) return ti;
  }
  return nullptr;
}

const uint8_t* WeightArchive::data_ptr(const TensorInfo& info) const noexcept {
  if (format_ == ArchiveFormat::Ptd) {
    const PtdEntry* e = ptd_.find(info.name);
    return e ? ptd_.data_ptr(*e) : nullptr;
  }
  if (format_ == ArchiveFormat::Safetensors || format_ == ArchiveFormat::SafetensorsDir) {
    if (info.shard_idx >= st_shards_.size()) return nullptr;
    const MappedFile& mf = st_shards_[info.shard_idx];
    if (!mf.is_open() || info.file_offset > mf.size() ||
        info.nbytes > mf.size() - info.file_offset) {
      return nullptr;
    }
    return mf.data() + info.file_offset;
  }
  return nullptr;
}

const uint8_t* WeightArchive::require_tensor(
    std::string_view name, uint64_t expected_bytes, std::string* err) const noexcept {
  const TensorInfo* ti = find(name);
  if (!ti) {
    if (err) *err = std::string("missing tensor in ") + format_name() + ": " + std::string(name);
    return nullptr;
  }
  if (ti->nbytes != expected_bytes) {
    if (err) {
      *err = "size mismatch for " + std::string(name) + ": expected " +
             std::to_string(expected_bytes) + " B, got " + std::to_string(ti->nbytes) + " B";
    }
    return nullptr;
  }
  return data_ptr(*ti);
}

const uint8_t* WeightArchive::require_tensor_any(
    std::initializer_list<std::string_view> names,
    uint64_t expected_bytes,
    std::string* err) const noexcept {
  const TensorInfo* ti = find_any(names);
  if (!ti) {
    if (err) {
      std::string msg = std::string("missing tensor in ") + format_name() + " (tried: ";
      bool first = true;
      for (std::string_view n : names) {
        if (!first) msg += ", ";
        msg += n;
        first = false;
      }
      msg += ")";
      *err = std::move(msg);
    }
    return nullptr;
  }
  if (ti->nbytes != expected_bytes) {
    if (err) {
      *err = "size mismatch for " + ti->name + ": expected " +
             std::to_string(expected_bytes) + " B, got " + std::to_string(ti->nbytes) + " B";
    }
    return nullptr;
  }
  return data_ptr(*ti);
}

std::string WeightArchive::meta_str(std::string_view key, const std::string& def) const {
  auto it = metadata_.find(std::string(key));
  return it != metadata_.end() ? it->second : def;
}

int64_t WeightArchive::meta_int(std::string_view key, int64_t def) const {
  auto it = metadata_.find(std::string(key));
  if (it == metadata_.end()) return def;
  const std::string& s = it->second;
  int64_t v = def;
  auto res = std::from_chars(s.data(), s.data() + s.size(), v);
  if (res.ec != std::errc() || res.ptr != s.data() + s.size()) return def;
  return v;
}

float WeightArchive::meta_float(std::string_view key, float def) const {
  auto it = metadata_.find(std::string(key));
  if (it == metadata_.end()) return def;
  char* endp = nullptr;
  float v = std::strtof(it->second.c_str(), &endp);
  if (endp == it->second.c_str() || *endp != '\0') return def;
  return v;
}

bool WeightArchive::meta_bool(std::string_view key, bool def) const {
  auto it = metadata_.find(std::string(key));
  if (it == metadata_.end()) return def;
  std::string low = it->second;
  std::transform(low.begin(), low.end(), low.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (low == "true" || low == "1" || low == "yes") return true;
  if (low == "false" || low == "0" || low == "no") return false;
  return def;
}

std::vector<int> WeightArchive::meta_int_list(
    std::string_view key, const std::vector<int>& def) const {
  auto it = metadata_.find(std::string(key));
  if (it == metadata_.end()) return def;
  std::vector<int> out;
  std::istringstream iss(it->second);
  std::string tok;
  while (std::getline(iss, tok, ',')) {
    size_t b = tok.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) continue;
    size_t e = tok.find_last_not_of(" \t\r\n");
    int v = 0;
    auto res = std::from_chars(tok.data() + b, tok.data() + e + 1, v);
    if (res.ec != std::errc() || res.ptr != tok.data() + e + 1) return def;
    out.push_back(v);
  }
  return out.empty() ? def : out;
}

static bool parse_hf_config_object(JsonCursor& jc, ModelConfig& c, bool is_text_sub, bool* has_head_dim, std::string* err) {
  auto apply_model_type_defaults = [&](const std::string& mt) {
    c.model_type = mt;
    if (mt == "gemma4_text" || mt == "gemma4") {
      c.has_og = false;
      c.has_post_norm = true;
      c.use_v_norm = true;
      c.use_layer_scalar = true;
      c.attn_scale = 1.0f;
      c.output_multiplier = 1.0f;
      c.qk_scale_factor = 0.0f;
      c.global_rope_theta = 1000000.0f;
      c.rope_theta = 10000.0f;
    } else if (mt == "qwen3_5_text" || mt == "qwen3_5") {
      c.has_og = true;
      c.has_post_norm = false;
      c.output_multiplier = 1.0f;
      c.logit_softcap = 0.0f;
      c.qk_scale_factor = 0.0f;
      c.global_rope_theta = 10000000.0f;
    } else if (mt == "qwen3" || mt == "llama" || mt == "qwen2" || mt == "qwen3_moe") {
      c.has_og = false;
      c.has_post_norm = false;
      c.sliding_window = 0;
      c.global_layer_period = 1;
      c.use_v_norm = false;
      c.use_layer_scalar = false;
      c.k_eq_v = false;
      c.proportional_rope = false;
      c.attn_scale = 0.0f;
      c.embed_scale = 1.0f;
      c.output_multiplier = 1.0f;
      c.logit_softcap = 0.0f;
      c.qk_scale_factor = 0.0f;
      c.hidden_act = "silu";
    } else if (mt == "muse_glimmer_text" || mt == "muse_glimmer") {
      c.has_og = true;
      c.has_post_norm = true;
      c.global_rope_theta = 0.0f;
    }
  };

  if (!jc.expect('{')) {
    if (err) *err = jc.err;
    return false;
  }
  jc.skip_ws();
  if (jc.p < jc.end && *jc.p == '}') { ++jc.p; return true; }
  for (;;) {
    std::string k;
    if (!jc.parse_string(&k) || !jc.expect(':')) {
      if (err) *err = jc.err;
      return false;
    }
    jc.skip_ws();
    if (!is_text_sub && k == "text_config" && jc.p < jc.end && *jc.p == '{') {
      if (!parse_hf_config_object(jc, c, true, has_head_dim, err)) return false;
    } else if (k == "model_type" && jc.p < jc.end && *jc.p == '"') {
      std::string mt;
      if (!jc.parse_string(&mt)) { if (err) *err = jc.err; return false; }
      if (is_text_sub || c.model_type == "muse_glimmer_text") apply_model_type_defaults(mt);
    } else if (k == "hidden_activation" || k == "hidden_act") {
      if (!jc.parse_string(&c.hidden_act)) { if (err) *err = jc.err; return false; }
    } else if (k == "num_hidden_layers") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.num_layers = static_cast<int>(v);
    } else if (k == "hidden_size") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.hidden_size = static_cast<int>(v);
    } else if (k == "intermediate_size") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.ffn_dim = static_cast<int>(v);
    } else if (k == "moe_intermediate_size" || k == "expert_intermediate_size") {
      if (jc.p < jc.end && *jc.p != 'n') {
        int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
        c.moe_intermediate_size = static_cast<int>(v);
      } else {
        if (!jc.skip_value()) { if (err) *err = jc.err; return false; }
      }
    } else if (k == "num_experts" || k == "num_local_experts") {
      if (jc.p < jc.end && *jc.p != 'n') {
        int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
        c.num_experts = static_cast<int>(v);
      } else {
        if (!jc.skip_value()) { if (err) *err = jc.err; return false; }
      }
    } else if (k == "num_experts_per_tok" || k == "top_k_experts") {
      if (jc.p < jc.end && *jc.p != 'n') {
        int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
        c.num_experts_per_tok = static_cast<int>(v);
      } else {
        if (!jc.skip_value()) { if (err) *err = jc.err; return false; }
      }
    } else if (k == "norm_topk_prob") {
      if (jc.p < jc.end && *jc.p != 'n') {
        if (!jc.parse_bool(&c.norm_topk_prob)) { if (err) *err = jc.err; return false; }
      } else {
        if (!jc.skip_value()) { if (err) *err = jc.err; return false; }
      }
    } else if (k == "hc_count") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.hc_count = static_cast<int>(v);
    } else if (k == "hc_lowrank") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.hc_lowrank = static_cast<int>(v);
    } else if (k == "shared_expert_intermediate_size" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.shared_expert_intermediate_size = static_cast<int>(v);
    } else if (k == "linear_conv_kernel_dim" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.linear_conv_kernel_dim = static_cast<int>(v);
    } else if (k == "linear_key_head_dim" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.linear_key_head_dim = static_cast<int>(v);
    } else if (k == "linear_num_key_heads" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.linear_num_key_heads = static_cast<int>(v);
    } else if (k == "linear_value_head_dim" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.linear_value_head_dim = static_cast<int>(v);
    } else if (k == "linear_num_value_heads" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.linear_num_value_heads = static_cast<int>(v);
    } else if (k == "output_gate_type" && jc.p < jc.end && *jc.p != 'n') {
      if (!jc.parse_string(&c.output_gate_type)) { if (err) *err = jc.err; return false; }
    } else if (k == "ple_embed_dim" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.ple_embed_dim = static_cast<int>(v);
    } else if (k == "ple_conv_kernel_size" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.ple_conv_kernel_size = static_cast<int>(v);
    } else if (k == "ngram_size" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.ngram_size = static_cast<int>(v);
    } else if (k == "heads_per_ngram" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.heads_per_ngram = static_cast<int>(v);
    } else if (k == "split_ngram_parts" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.split_ngram_parts = static_cast<int>(v);
    } else if (k == "indexer_n_heads" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.indexer_n_heads = static_cast<int>(v);
    } else if (k == "indexer_kv_heads" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.indexer_kv_heads = static_cast<int>(v);
    } else if (k == "indexer_head_dim" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.indexer_head_dim = static_cast<int>(v);
    } else if (k == "indexer_budget" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.indexer_budget = static_cast<int>(v);
    } else if (k == "indexer_compress_ratio" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.indexer_compress_ratio = static_cast<int>(v);
    } else if (k == "ple_layer_ids" && jc.p < jc.end && *jc.p == '[') {
      c.ple_layer_ids.clear();
      ++jc.p;
      jc.skip_ws();
      if (jc.p < jc.end && *jc.p == ']') {
        ++jc.p;
      } else {
        for (;;) {
          int64_t lid = 0;
          if (!jc.parse_i64(&lid)) { if (err) *err = jc.err; return false; }
          c.ple_layer_ids.push_back(static_cast<int>(lid));
          jc.skip_ws();
          if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
          if (!jc.expect(']')) { if (err) *err = jc.err; return false; }
          break;
        }
      }
    } else if (k == "num_attention_heads") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.num_heads = static_cast<int>(v);
    } else if (k == "num_key_value_heads") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.num_kv_heads = static_cast<int>(v);
    } else if (k == "head_dim") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.head_dim = static_cast<int>(v);
      if (has_head_dim) *has_head_dim = true;
    } else if (k == "global_head_dim") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.global_head_dim = static_cast<int>(v);
    } else if (k == "num_global_key_value_heads") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.num_global_kv_heads = static_cast<int>(v);
    } else if (k == "vocab_size") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.vocab_size = static_cast<int>(v);
    } else if (k == "sliding_window" && jc.p < jc.end && *jc.p != 'n') {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.sliding_window = static_cast<int>(v);
    } else if (k == "max_position_embeddings") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      c.max_position_embeddings = static_cast<int>(v);
    } else if (k == "rms_norm_eps") {
      double v = 0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
      c.norm_eps = static_cast<float>(v);
    } else if (k == "post_norm_eps") {
      double v = 0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
      c.post_norm_eps = static_cast<float>(v);
    } else if (k == "output_multiplier") {
      double v = 0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
      c.output_multiplier = static_cast<float>(v);
    } else if (k == "final_logit_softcapping" && jc.p < jc.end && *jc.p != 'n') {
      double v = 0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
      c.logit_softcap = static_cast<float>(v);
    } else if (k == "qk_scale_factor" && jc.p < jc.end && *jc.p != 'n') {
      double v = 0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
      c.qk_scale_factor = static_cast<float>(v);
    } else if (k == "rope_theta") {
      double v = 0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
      c.rope_theta = static_cast<float>(v);
    } else if (k == "partial_rotary_factor") {
      double v = 0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
      c.partial_rotary_factor = static_cast<float>(v);
    } else if (k == "attn_output_gate") {
      if (!jc.parse_bool(&c.has_og)) { if (err) *err = jc.err; return false; }
    } else if (k == "attention_k_eq_v") {
      if (!jc.parse_bool(&c.k_eq_v)) { if (err) *err = jc.err; return false; }
    } else if (k == "tie_word_embeddings") {
      if (!jc.parse_bool(&c.tie_word_embeddings)) { if (err) *err = jc.err; return false; }
    } else if (k == "eos_token_id") {
      auto add_eos_id = [&](int id) {
        for (int existing : c.eos_token_ids) {
          if (existing == id) return;
        }
        c.eos_token_ids.push_back(id);
      };
      if (jc.p < jc.end && *jc.p == '[') {
        ++jc.p;
        jc.skip_ws();
        if (jc.p < jc.end && *jc.p == ']') {
          ++jc.p;
        } else {
          for (;;) {
            int64_t eid = 0;
            if (!jc.parse_i64(&eid)) { if (err) *err = jc.err; return false; }
            add_eos_id(static_cast<int>(eid));
            jc.skip_ws();
            if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
            if (!jc.expect(']')) { if (err) *err = jc.err; return false; }
            break;
          }
        }
        if (!c.eos_token_ids.empty()) {
          c.eos_token_id = c.eos_token_ids[0];
        }
      } else if (jc.p < jc.end && *jc.p != 'n') {
        int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
        add_eos_id(static_cast<int>(v));
        c.eos_token_id = c.eos_token_ids[0];
      } else {
        if (!jc.skip_value()) { if (err) *err = jc.err; return false; }
      }
    } else if (k == "layer_types" && jc.p < jc.end && *jc.p == '[') {
      c.layer_types.clear();
      ++jc.p;
      jc.skip_ws();
      if (jc.p < jc.end && *jc.p == ']') {
        ++jc.p;
      } else {
        for (;;) {
          std::string lt;
          if (!jc.parse_string(&lt)) { if (err) *err = jc.err; return false; }
          c.layer_types.push_back(std::move(lt));
          jc.skip_ws();
          if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
          if (!jc.expect(']')) { if (err) *err = jc.err; return false; }
          break;
        }
      }
    } else if (k == "rope_parameters" && jc.p < jc.end && *jc.p == '{') {
      ++jc.p;
      jc.skip_ws();
      if (jc.p < jc.end && *jc.p == '}') {
        ++jc.p;
      } else {
        for (;;) {
          std::string rk;
          if (!jc.parse_string(&rk) || !jc.expect(':')) { if (err) *err = jc.err; return false; }
          jc.skip_ws();
          if (rk == "rope_theta") {
            double v = 0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
            c.rope_theta = static_cast<float>(v);
          } else if (rk == "partial_rotary_factor") {
            double v = 0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
            c.partial_rotary_factor = static_cast<float>(v);
          } else if ((rk == "full_attention" || rk == "sliding_attention") && jc.p < jc.end && *jc.p == '{') {
            ++jc.p;
            jc.skip_ws();
            if (jc.p < jc.end && *jc.p == '}') {
              ++jc.p;
            } else {
              for (;;) {
                std::string sk;
                if (!jc.parse_string(&sk) || !jc.expect(':')) { if (err) *err = jc.err; return false; }
                if (sk == "rope_theta") {
                  double v = 0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
                  if (rk == "full_attention") c.global_rope_theta = static_cast<float>(v);
                  else c.rope_theta = static_cast<float>(v);
                } else if (sk == "partial_rotary_factor") {
                  double v = 0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
                  if (rk == "full_attention") c.partial_rotary_factor = static_cast<float>(v);
                } else if (sk == "rope_type") {
                  std::string rt; if (!jc.parse_string(&rt)) { if (err) *err = jc.err; return false; }
                  if (rk == "full_attention" && rt == "proportional") c.proportional_rope = true;
                } else {
                  if (!jc.skip_value()) { if (err) *err = jc.err; return false; }
                }
                jc.skip_ws();
                if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
                if (!jc.expect('}')) { if (err) *err = jc.err; return false; }
                break;
              }
            }
          } else {
            if (!jc.skip_value()) { if (err) *err = jc.err; return false; }
          }
          jc.skip_ws();
          if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
          if (!jc.expect('}')) { if (err) *err = jc.err; return false; }
          break;
        }
      }
    } else {
      if (!jc.skip_value()) { if (err) *err = jc.err; return false; }
    }
    jc.skip_ws();
    if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
    if (!jc.expect('}')) { if (err) *err = jc.err; return false; }
    break;
  }
  return true;
}

bool ModelConfig::from_hf_config_json(const std::string& json_text, ModelConfig* out, std::string* err) {
  if (!out) return false;
  ModelConfig c{};
  bool has_head_dim = false;
  JsonCursor jc{json_text.data(), json_text.data() + json_text.size(), ""};
  if (!parse_hf_config_object(jc, c, false, &has_head_dim, err)) return false;
  bool is_std_dense =
      (c.model_type == "qwen2" || c.model_type == "qwen3" ||
       c.model_type == "llama" || c.model_type == "qwen3_moe");
  if (!has_head_dim && c.num_heads > 0 && is_std_dense) {
    c.head_dim = c.hidden_size / c.num_heads;
  }
  if (c.global_rope_theta == 0.0f && is_std_dense) {
    c.global_rope_theta = c.rope_theta;
  }
  if (c.model_type == "gemma4_text" || c.model_type == "gemma4") {
    c.embed_scale = std::sqrt(static_cast<float>(c.hidden_size));
  }
  const bool is_qwen4 = (c.model_type == "qwen4_moe_text" || c.model_type == "qwen4_moe");
  if (is_qwen4) {
    c.norm_1plus = true;
    c.has_attn_output_gate = true;
    c.has_post_norm = false;
    c.logit_softcap = 0.0f;
    c.has_og = false;
    if (c.global_rope_theta == 0.0f) c.global_rope_theta = c.rope_theta;
    if (c.ffn_dim == 19968 && c.moe_intermediate_size > 0) c.ffn_dim = c.moe_intermediate_size;
    if (c.ple_embed_dim <= 0) c.ple_embed_dim = c.hidden_size;
    if (c.hc_count <= 1) c.hc_count = 4;
  }
  c.vocab_padded = ((c.vocab_size + 127) / 128) * 128;
  *out = std::move(c);
  return true;
}

bool ModelConfig::from_archive(const WeightArchive& ar, ModelConfig* out, std::string* err) {
  if (!out) return false;
  ModelConfig c{};
  if (ar.has_config_json() && ar.meta_str("weight_layout").empty()) {
    if (!from_hf_config_json(ar.config_json(), &c, err)) return false;
  }
  c.num_layers = static_cast<int>(ar.meta_int("num_layers", c.num_layers));
  c.hidden_size = static_cast<int>(ar.meta_int("hidden_size", c.hidden_size));
  c.ffn_dim = static_cast<int>(ar.meta_int("ffn_dim", c.ffn_dim));
  c.num_heads = static_cast<int>(ar.meta_int("num_heads", c.num_heads));
  c.num_kv_heads = static_cast<int>(ar.meta_int("num_kv_heads", c.num_kv_heads));
  c.head_dim = static_cast<int>(ar.meta_int("head_dim", c.head_dim));
  c.vocab_size = static_cast<int>(ar.meta_int("vocab_size", c.vocab_size));
  int default_vp = ((c.vocab_size + 127) / 128) * 128;
  c.vocab_padded = static_cast<int>(ar.meta_int("vocab_padded", default_vp));
  c.sliding_window = static_cast<int>(ar.meta_int("sliding_window", c.sliding_window));
  c.global_layer_period = static_cast<int>(ar.meta_int("global_layer_period", c.global_layer_period));
  c.norm_eps = ar.meta_float("norm_eps", c.norm_eps);
  c.post_norm_eps = ar.meta_float("post_norm_eps", c.post_norm_eps);
  c.rope_theta = ar.meta_float("rope_theta", c.rope_theta);
  c.output_multiplier = ar.meta_float("output_multiplier", c.output_multiplier);
  c.logit_softcap = ar.meta_float("logit_softcap", c.logit_softcap);
  c.eos_token_id = static_cast<int>(ar.meta_int("eos_token_id", c.eos_token_id));
  c.eot_token_id = static_cast<int>(ar.meta_int("eot_token_id", c.eot_token_id));
  c.image_start_token_id = static_cast<int>(ar.meta_int("image_start_token_id", c.image_start_token_id));
  c.image_end_token_id = static_cast<int>(ar.meta_int("image_end_token_id", c.image_end_token_id));
  c.patch_token_id = static_cast<int>(ar.meta_int("patch_token_id", c.patch_token_id));

  c.qkv_marlin_mode = parse_marlin_mode(ar.meta_str("qkv_marlin_mode"), c.qkv_marlin_mode);
  c.o_marlin_mode = parse_marlin_mode(ar.meta_str("o_marlin_mode"), c.o_marlin_mode);
  c.mlp_marlin_mode = parse_marlin_mode(ar.meta_str("mlp_marlin_mode"), c.mlp_marlin_mode);
  c.lm_head_marlin_mode = parse_marlin_mode(ar.meta_str("lm_head_marlin_mode"), c.lm_head_marlin_mode);
  c.draft_down_marlin_mode = parse_marlin_mode(ar.meta_str("draft_down_marlin_mode"), c.draft_down_marlin_mode);

  c.draft_layers = static_cast<int>(ar.meta_int("draft_layers", c.draft_layers));
  c.draft_hidden_size = static_cast<int>(ar.meta_int("draft_hidden_size", c.draft_hidden_size));
  c.draft_ffn_dim = static_cast<int>(ar.meta_int("draft_ffn_dim", c.draft_ffn_dim));
  c.draft_heads = static_cast<int>(ar.meta_int("draft_heads", c.draft_heads));
  c.draft_kv_heads = static_cast<int>(ar.meta_int("draft_kv_heads", c.draft_kv_heads));
  c.draft_head_dim = static_cast<int>(ar.meta_int("draft_head_dim", c.draft_head_dim));
  c.draft_window = static_cast<int>(ar.meta_int("draft_window", c.draft_window));
  c.draft_mask_token_id = static_cast<int>(ar.meta_int("draft_mask_token_id", c.draft_mask_token_id));
  c.draft_selector_rank = static_cast<int>(ar.meta_int("draft_selector_rank", c.draft_selector_rank));
  c.draft_norm_eps = ar.meta_float("draft_norm_eps", c.draft_norm_eps);
  c.draft_tap_layers = ar.meta_int_list("draft_tap_layers", c.draft_tap_layers);
  c.weight_layout = ar.meta_str("weight_layout", "");

  if (c.num_layers <= 0 || c.num_layers > 256 ||
      c.hidden_size <= 0 || (c.hidden_size % 64) != 0 ||
      (c.num_experts > 0 && c.moe_intermediate_size > 0
           ? (c.ffn_dim < 0 || (c.moe_intermediate_size % 64) != 0)
           : (c.ffn_dim <= 0 || (c.ffn_dim % 64) != 0)) ||
      c.num_heads <= 0 || c.num_kv_heads <= 0 || (c.num_heads % c.num_kv_heads) != 0 ||
      (c.head_dim != 64 && c.head_dim != 128 && c.head_dim != 256 && c.head_dim != 512) ||
      c.vocab_size <= 0 || c.vocab_padded < c.vocab_size || (c.vocab_padded % 128) != 0) {
    if (err) {
      *err = "invalid model geometry in archive metadata / config.json";
    }
    return false;
  }
  *out = std::move(c);
  return true;
}

bool parse_draft_config(const WeightArchive& draft_ar, ModelConfig* out, std::string* err) {
  if (!out) return false;
  const std::string& json_text = draft_ar.config_json();
  if (json_text.empty()) return true;

  JsonCursor jc{json_text.data(), json_text.data() + json_text.size(), ""};
  if (!jc.expect('{')) {
    if (err) *err = "invalid draft config.json: " + jc.err;
    return false;
  }
  jc.skip_ws();
  if (jc.p < jc.end && *jc.p == '}') {
    ++jc.p;
    return true;
  }
  for (;;) {
    std::string k;
    if (!jc.parse_string(&k) || !jc.expect(':')) {
      if (err) *err = "invalid draft config.json: " + jc.err;
      return false;
    }
    jc.skip_ws();
    if (k == "num_hidden_layers") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      out->draft_layers = static_cast<int>(v);
    } else if (k == "hidden_size") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      out->draft_hidden_size = static_cast<int>(v);
    } else if (k == "intermediate_size") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      out->draft_ffn_dim = static_cast<int>(v);
    } else if (k == "num_attention_heads") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      out->draft_heads = static_cast<int>(v);
    } else if (k == "num_key_value_heads") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      out->draft_kv_heads = static_cast<int>(v);
    } else if (k == "head_dim") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      out->draft_head_dim = static_cast<int>(v);
    } else if (k == "sliding_window") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      out->draft_window = static_cast<int>(v);
    } else if (k == "mask_token_id") {
      int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
      out->draft_mask_token_id = static_cast<int>(v);
    } else if (k == "rms_norm_eps") {
      double v = 0.0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
      out->draft_norm_eps = static_cast<float>(v);
    } else if (k == "rope_theta") {
      double v = 0.0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
      out->draft_rope_theta = static_cast<float>(v);
    } else if (k == "rope_parameters" && jc.p < jc.end && *jc.p == '{') {
      ++jc.p;
      jc.skip_ws();
      if (jc.p < jc.end && *jc.p == '}') {
        ++jc.p;
      } else {
        for (;;) {
          std::string rk;
          if (!jc.parse_string(&rk) || !jc.expect(':')) { if (err) *err = jc.err; return false; }
          if (rk == "rope_theta") {
            double v = 0.0; if (!jc.parse_double(&v)) { if (err) *err = jc.err; return false; }
            out->draft_rope_theta = static_cast<float>(v);
          } else if (!jc.skip_value()) {
            if (err) *err = jc.err;
            return false;
          }
          jc.skip_ws();
          if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
          if (!jc.expect('}')) { if (err) *err = jc.err; return false; }
          break;
        }
      }
    } else if (k == "target_layer_ids" && jc.p < jc.end && *jc.p == '[') {
      ++jc.p;
      std::vector<int> taps;
      jc.skip_ws();
      if (jc.p < jc.end && *jc.p == ']') {
        ++jc.p;
      } else {
        for (;;) {
          int64_t v = 0; if (!jc.parse_i64(&v)) { if (err) *err = jc.err; return false; }
          taps.push_back(static_cast<int>(v) + 1);
          jc.skip_ws();
          if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
          if (!jc.expect(']')) { if (err) *err = jc.err; return false; }
          break;
        }
      }
      if (!taps.empty()) out->draft_tap_layers = std::move(taps);
    } else if (!jc.skip_value()) {
      if (err) *err = jc.err;
      return false;
    }
    jc.skip_ws();
    if (jc.p < jc.end && *jc.p == ',') { ++jc.p; continue; }
    if (!jc.expect('}')) {
      if (err) *err = "invalid draft config.json closing brace: " + jc.err;
      return false;
    }
    break;
  }
  return true;
}

bool VisionConfig::from_archive(const WeightArchive& ar, VisionConfig* out, std::string* err) {
  if (!out) return false;
  VisionConfig c{};
  c.num_layers = static_cast<int>(ar.meta_int("vision_num_layers", c.num_layers));
  c.hidden_size = static_cast<int>(ar.meta_int("vision_hidden_size", c.hidden_size));
  c.num_heads = static_cast<int>(ar.meta_int("vision_num_heads", c.num_heads));
  c.mlp_hidden = static_cast<int>(ar.meta_int("vision_mlp_hidden", c.mlp_hidden));
  c.adapter_dim = static_cast<int>(ar.meta_int("vision_adapter_dim", c.adapter_dim));
  c.text_dim = static_cast<int>(ar.meta_int("vision_text_dim", c.text_dim));
  c.patch_size = static_cast<int>(ar.meta_int("vision_patch_size", c.patch_size));
  c.patch_temporal = static_cast<int>(ar.meta_int("vision_patch_temporal", c.patch_temporal));
  c.downsample = static_cast<int>(ar.meta_int("vision_downsample", c.downsample));
  c.sparse_factor = static_cast<int>(ar.meta_int("vision_sparse_factor", c.sparse_factor));
  c.pos_grid_h = static_cast<int>(ar.meta_int("vision_pos_grid_h", c.pos_grid_h));
  c.pos_grid_w = static_cast<int>(ar.meta_int("vision_pos_grid_w", c.pos_grid_w));
  c.eps = ar.meta_float("vision_eps", c.eps);
  c.rope_theta = ar.meta_float("vision_rope_theta", c.rope_theta);
  c.pos_emb_ij = ar.meta_bool("pos_emb_ij", c.pos_emb_ij);

  if (c.num_layers != 50 || c.hidden_size != 1536 || c.num_heads != 16 ||
      c.mlp_hidden != 8960 || c.adapter_dim != 4096 || c.text_dim != 6656 ||
      c.patch_size != 14 || c.patch_temporal != 2 || c.downsample != 2 ||
      c.pos_grid_h != 32 || c.pos_grid_w != 32 || c.sparse_factor <= 0) {
    if (err) {
      *err = "unsupported vision geometry in archive metadata (only Glimmer 1.5 ViT kernel dims supported)";
    }
    return false;
  }
  *out = c;
  return true;
}

}  // namespace smiddy
