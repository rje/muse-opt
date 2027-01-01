#include "runtime/ple.h"

#include "runtime/context.h"
#include "runtime/weights.h"
#include "smiddy/generic_ops.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace smiddy::runtime {

namespace {

inline void smiddy_prefetch_nta(const void* p) {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 0, 0);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_NTA);
#else
  (void)p;
#endif
}

inline uint64_t read_mem_available_bytes() {
#ifdef _WIN32
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) {
    return static_cast<uint64_t>(ms.ullAvailPhys);
  }
  return 0;
#elif defined(__linux__)
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  uint64_t kb = 0;
  while (std::fgets(line, sizeof(line), f)) {
    if (std::sscanf(line, "MemAvailable: %lu kB", &kb) == 1) break;
  }
  std::fclose(f);
  return kb * 1024ULL;
#else
  return 0;
#endif
}

inline void* alloc_aligned_4k(size_t bytes) {
#ifdef _WIN32
  return _aligned_malloc(bytes, 4096);
#else
  void* p = nullptr;
  if (posix_memalign(&p, 4096, bytes) != 0) return nullptr;
  return p;
#endif
}

inline void free_aligned_4k(void* p) {
  if (!p) return;
#ifdef _WIN32
  _aligned_free(p);
#else
  std::free(p);
#endif
}

inline std::string lower_ascii(const char* s) {
  std::string out;
  if (!s) return out;
  for (; *s; ++s) {
    char c = *s;
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    out.push_back(c);
  }
  return out;
}

inline void advise_random_mmap(const void* ptr, size_t bytes) {
#ifdef __linux__
  if (!ptr || bytes == 0) return;
  long pg = sysconf(_SC_PAGESIZE);
  if (pg <= 0) return;
  uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  uintptr_t aligned = addr & ~(static_cast<uintptr_t>(pg) - 1ULL);
  size_t len = (addr - aligned) + bytes;
  madvise(reinterpret_cast<void*>(aligned), len, MADV_RANDOM);
#else
  (void)ptr; (void)bytes;
#endif
}

void init_fp8_e4m3_lut(float lut[256]) {
  for (int b = 0; b < 256; ++b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xF;
    int mant = b & 0x7;
    float v = 0.0f;
    if (exp == 0xF && mant == 0x7) {
      v = 0.0f;  // NaN in E4M3FN
    } else if (exp == 0) {
      v = std::ldexp(static_cast<float>(mant), -9);
    } else {
      v = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
    }
    lut[b] = sign ? -v : v;
  }
}

bool read_i64_tensor(
    const WeightArchive& ar,
    const std::string& name,
    std::vector<int64_t>& out,
    char* err_buf,
    size_t err_cap) {
  const TensorInfo* ti = ar.find(name);
  const uint8_t* ptr = ti ? ar.data_ptr(*ti) : nullptr;
  if (!ptr || ti->dtype != "I64" || (ti->nbytes % 8) != 0) {
    set_err(err_buf, err_cap, "PLE: missing/bad I64 tensor " + name);
    return false;
  }
  out.resize(ti->nbytes / 8);
  std::memcpy(out.data(), ptr, ti->nbytes);
  return true;
}

}  // namespace

struct PleNgramModule::DiskStreamer {
  struct MissReq {
    uint64_t gid = 0;
    uint32_t shard_idx = 0;
    int64_t lrow = 0;
  };
  struct SlotRef {
    int32_t m = 0;
    int32_t hi = 0;
    uint32_t miss_idx = 0;
    uint32_t shard_idx = 0;
    uint64_t gid = 0;
  };

#ifdef _WIN32
  std::vector<HANDLE> fds;
#else
  std::vector<int> fds;
#endif
  bool used_direct = false;
  int head_dim = 128;
  size_t slot_stride = 128;
  size_t bounce_cap = 8192;
  int cache_mb = 512;
  int io_threads = 16;

  // Direct-mapped hot n-gram RAM cache (single-threaded lookup/update in prepare_host_cpu).
  size_t cache_mask = 0;
  std::vector<uint64_t> cache_tags;
  std::vector<uint8_t> cache_data;

  // Reusable per-step scratch buffers (avoid heap churn in decode loop).
  std::vector<MissReq> miss_reqs;
  std::vector<SlotRef> miss_refs;
  std::vector<uint8_t> miss_buf;
  std::unordered_map<uint64_t, uint32_t> dedup_map;

  // Persistent async I/O worker pool (each worker owns a 4 KB-aligned bounce buffer).
  const std::vector<ShardView>* cur_shards = nullptr;
  std::mutex mu;
  std::condition_variable cv_work;
  std::condition_variable cv_done;
  uint64_t gen = 0;
  int remaining = 0;
  bool stop = false;
  std::vector<std::thread> workers;
  std::vector<void*> bounces;

  ~DiskStreamer() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
      ++gen;
    }
    cv_work.notify_all();
    for (auto& th : workers) {
      if (th.joinable()) th.join();
    }
    for (void* b : bounces) free_aligned_4k(b);
#ifdef _WIN32
    for (HANDLE h : fds) {
      if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    }
#else
    for (int fd : fds) {
      if (fd >= 0) ::close(fd);
    }
#endif
  }

  bool init(
      const WeightArchive& ar,
      const std::vector<ShardView>& sh,
      int hd,
      int req_cache_mb,
      int req_threads) {
    head_dim = hd;
    size_t max_row_b = 128;
    size_t max_ar_idx = 0;
    for (const auto& sv : sh) {
      size_t rb = static_cast<size_t>(head_dim) * (sv.is_fp8 ? 1ULL : 2ULL);
      if (rb > max_row_b) max_row_b = rb;
      if (sv.archive_shard_idx > max_ar_idx) max_ar_idx = sv.archive_shard_idx;
    }
    slot_stride = max_row_b;
    bounce_cap = std::max<size_t>(8192, ((max_row_b + 4095ULL) + 4095ULL) & ~4095ULL);
    io_threads = std::clamp(req_threads, 1, 64);
    cache_mb = std::max(0, req_cache_mb);

#ifdef _WIN32
    fds.assign(max_ar_idx + 1, INVALID_HANDLE_VALUE);
#else
    fds.assign(max_ar_idx + 1, -1);
#endif
    bool any_direct = false;
    bool all_direct = true;
    for (const auto& sv : sh) {
      size_t ai = sv.archive_shard_idx;
#ifdef _WIN32
      if (fds[ai] != INVALID_HANDLE_VALUE) continue;
      const std::string& p = ar.shard_path(ai);
      if (p.empty()) return false;
      int wlen = MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, nullptr, 0);
      if (wlen <= 0) return false;
      std::wstring wpath(static_cast<size_t>(wlen), L'\0');
      MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, wpath.data(), wlen);
      HANDLE h = CreateFileW(
          wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
          FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_NO_BUFFERING, nullptr);
      if (h != INVALID_HANDLE_VALUE) {
        any_direct = true;
      } else {
        all_direct = false;
        h = CreateFileW(
            wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
      }
      if (h == INVALID_HANDLE_VALUE) return false;
      fds[ai] = h;
#else
      if (fds[ai] >= 0) continue;
      const std::string& p = ar.shard_path(ai);
      if (p.empty()) return false;
      int fd = -1;
#ifdef O_DIRECT
      fd = ::open(p.c_str(), O_RDONLY | O_DIRECT);
      if (fd >= 0) {
        any_direct = true;
      } else {
        all_direct = false;
        fd = ::open(p.c_str(), O_RDONLY);
      }
#else
      all_direct = false;
      fd = ::open(p.c_str(), O_RDONLY);
#endif
      if (fd < 0) return false;
      fds[ai] = fd;
#endif
    }
    used_direct = any_direct && all_direct;

    // Initialize direct-mapped hot n-gram cache (power-of-two slots).
    if (cache_mb > 0 && slot_stride > 0) {
      size_t budget = static_cast<size_t>(cache_mb) << 20;
      size_t max_slots = budget / slot_stride;
      size_t n_slots = 1;
      while ((n_slots << 1) <= max_slots && n_slots < (1ULL << 26)) n_slots <<= 1;
      if (n_slots >= 1024) {
        try {
          cache_tags.assign(n_slots, UINT64_MAX);
          cache_data.resize(n_slots * slot_stride);
          cache_mask = n_slots - 1;
        } catch (...) {
          cache_tags.clear();
          cache_data.clear();
          cache_mask = 0;
          cache_mb = 0;
        }
      } else {
        cache_mb = 0;
      }
    }

    bounces.assign(io_threads, nullptr);
    for (int t = 0; t < io_threads; ++t) {
      bounces[t] = alloc_aligned_4k(bounce_cap);
      if (!bounces[t]) return false;
    }
    workers.reserve(io_threads);
    for (int t = 0; t < io_threads; ++t) {
      workers.emplace_back([this, t]() { worker_loop(t); });
    }
    return true;
  }

  void read_row(const ShardView& sv, int64_t lrow, uint8_t* dst, uint8_t* bounce) const {
    const uint64_t row_bytes = static_cast<uint64_t>(head_dim) * (sv.is_fp8 ? 1ULL : 2ULL);
    const uint64_t abs_off = sv.file_offset + static_cast<uint64_t>(lrow) * row_bytes;
    const uint64_t aligned_off = abs_off & ~4095ULL;
    const uint64_t intra = abs_off - aligned_off;
    const uint64_t read_len = (intra + row_bytes + 4095ULL) & ~4095ULL;
    bool ok = false;
    if (read_len <= bounce_cap && sv.archive_shard_idx < fds.size()) {
#ifdef _WIN32
      HANDLE h = fds[sv.archive_shard_idx];
      OVERLAPPED ov{};
      ov.Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
      ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
      DWORD got = 0;
      if (ReadFile(h, bounce, static_cast<DWORD>(read_len), &got, &ov) &&
          static_cast<uint64_t>(got) >= intra + row_bytes) {
        std::memcpy(dst, bounce + intra, static_cast<size_t>(row_bytes));
        ok = true;
      }
#else
      int fd = fds[sv.archive_shard_idx];
      uint64_t got = 0;
      while (got < read_len) {
        ssize_t n = ::pread(
            fd, bounce + got, static_cast<size_t>(read_len - got),
            static_cast<off_t>(aligned_off + got));
        if (n > 0) {
          got += static_cast<uint64_t>(n);
        } else if (n < 0 && errno == EINTR) {
          continue;
        } else {
          break;
        }
      }
      if (got >= intra + row_bytes) {
        std::memcpy(dst, bounce + intra, static_cast<size_t>(row_bytes));
        ok = true;
      }
#endif
    }
    if (!ok && sv.data != nullptr) {
      std::memcpy(dst, sv.data + static_cast<size_t>(lrow) * row_bytes, static_cast<size_t>(row_bytes));
    }
  }

  void worker_loop(int tid) {
    uint64_t my_gen = 0;
    uint8_t* bounce = static_cast<uint8_t*>(bounces[tid]);
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_work.wait(lk, [&]() { return gen != my_gen; });
        my_gen = gen;
        if (stop) return;
      }
      const size_t n = miss_reqs.size();
      const auto& sh = *cur_shards;
      for (size_t i = static_cast<size_t>(tid); i < n; i += static_cast<size_t>(io_threads)) {
        const MissReq& req = miss_reqs[i];
        read_row(sh[req.shard_idx], req.lrow, miss_buf.data() + i * slot_stride, bounce);
      }
      {
        std::lock_guard<std::mutex> lk(mu);
        if (--remaining == 0) cv_done.notify_one();
      }
    }
  }

  void dispatch_misses(const std::vector<ShardView>& sh) {
    if (miss_reqs.empty()) return;
    const size_t n = miss_reqs.size();
    cur_shards = &sh;
    if (n <= 2) {
      uint8_t* bounce = static_cast<uint8_t*>(bounces[0]);
      for (size_t i = 0; i < n; ++i) {
        const MissReq& req = miss_reqs[i];
        read_row(sh[req.shard_idx], req.lrow, miss_buf.data() + i * slot_stride, bounce);
      }
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      remaining = io_threads;
      ++gen;
    }
    cv_work.notify_all();
    {
      std::unique_lock<std::mutex> lk(mu);
      cv_done.wait(lk, [&]() { return remaining == 0; });
    }
  }

  inline const uint8_t* cache_lookup(uint64_t gid) const {
    if (cache_tags.empty()) return nullptr;
    size_t s = static_cast<size_t>((gid * 11400714819323198485ULL) & cache_mask);
    if (cache_tags[s] == gid) {
      return cache_data.data() + s * slot_stride;
    }
    return nullptr;
  }

  inline void cache_insert(uint64_t gid, const uint8_t* row, size_t row_bytes) {
    if (cache_tags.empty()) return;
    size_t s = static_cast<size_t>((gid * 11400714819323198485ULL) & cache_mask);
    cache_tags[s] = gid;
    std::memcpy(cache_data.data() + s * slot_stride, row, row_bytes);
  }
};

bool PleNgramModule::load(
    const WeightArchive& ar,
    const std::string& layer_pfx,
    const ModelConfig& mc,
    int chunk_m,
    uint64_t reserve_bytes,
    uint64_t* resident_bytes,
    uint64_t* offloaded_bytes,
    uint64_t* max_stage_b,
    uint64_t* max_stage_s,
    uint64_t* max_stage_bf16,
    cudaStream_t st,
    char* err_buf,
    size_t err_cap) {
  init_fp8_e4m3_lut(fp8_lut);
  hc_count = mc.hc_count;
  H = mc.hidden_size;
  ple_embed_dim = (mc.ple_embed_dim > 0) ? mc.ple_embed_dim : H;
  ngram_size = mc.ngram_size;
  context_len = ngram_size - 1;
  heads_per_ngram = mc.heads_per_ngram;
  ngram_heads = context_len * heads_per_ngram;
  if (ngram_heads <= 0 || (ple_embed_dim % ngram_heads) != 0) {
    set_err(err_buf, err_cap, "PLE: invalid ple_embed_dim / ngram_heads");
    return false;
  }
  head_dim = ple_embed_dim / ngram_heads;
  conv_k = mc.ple_conv_kernel_size;
  conv_dilation = ngram_size;
  conv_state_len = (conv_k - 1) * conv_dilation;
  eos_token_id = mc.eos_token_id;
  const int hcH = hc_count * H;
  const std::string pp = layer_pfx + ".ple";
  const std::string ep = pp + ".ple_embedding";

  if (!read_i64_tensor(ar, ep + ".layer_multipliers", multipliers, err_buf, err_cap) ||
      !read_i64_tensor(ar, ep + ".ngram_heads_vocab_sizes", head_vocab_sizes, err_buf, err_cap) ||
      !read_i64_tensor(ar, ep + ".ngram_heads_offsets", head_offsets, err_buf, err_cap)) {
    return false;
  }
  if (static_cast<int>(multipliers.size()) < ngram_size ||
      static_cast<int>(head_vocab_sizes.size()) < ngram_heads ||
      static_cast<int>(head_offsets.size()) < ngram_heads) {
    set_err(err_buf, err_cap, "PLE: metadata tensor size mismatch");
    return false;
  }

  // Discover sharded (shard_0..shard_N-1) or unsharded ngram_embedding table (strictly host-mmap!).
  shards.clear();
  int64_t row_cursor = 0;
  for (int si = 0;; ++si) {
    std::string wn = ep + ".ngram_embedding.shard_" + std::to_string(si) + ".weight";
    const TensorInfo* ti = ar.find(wn);
    if (!ti) break;
    const uint8_t* ptr = ar.data_ptr(*ti);
    if (!ptr || ti->shape.size() != 2 || ti->shape[1] != head_dim) {
      set_err(err_buf, err_cap, "PLE: bad shard tensor " + wn);
      return false;
    }
    ShardView sv;
    sv.data = ptr;
    sv.rows = ti->shape[0];
    sv.row_start = row_cursor;
    sv.archive_shard_idx = ti->shard_idx;
    sv.file_offset = ti->file_offset;
    if (ti->dtype == "F8_E4M3") {
      sv.is_fp8 = true;
      const TensorInfo* sti = ar.find(ep + ".ngram_embedding.shard_" + std::to_string(si) + ".weight_scale");
      if (sti && ar.data_ptr(*sti) && sti->dtype == "F32" && sti->nbytes == 4) {
        std::memcpy(&sv.scale, ar.data_ptr(*sti), 4);
      } else {
        sv.scale = 1.0f;
      }
      for (int b = 0; b < 256; ++b) {
        sv.bf16_lut[b] = __bfloat16_as_ushort(__float2bfloat16_rn(fp8_lut[b] * sv.scale));
      }
    } else if (ti->dtype == "BF16") {
      sv.is_fp8 = false;
      sv.scale = 1.0f;
    } else {
      set_err(err_buf, err_cap, "PLE: unsupported shard dtype " + ti->dtype);
      return false;
    }
    row_cursor += sv.rows;
    shards.push_back(sv);
  }
  if (shards.empty()) {
    std::string wn = ep + ".ngram_embedding.weight";
    const TensorInfo* ti = ar.find(wn);
    const uint8_t* ptr = ti ? ar.data_ptr(*ti) : nullptr;
    if (!ptr || ti->shape.size() != 2 || ti->shape[1] != head_dim) {
      set_err(err_buf, err_cap, "PLE: missing ngram_embedding shards/weight");
      return false;
    }
    ShardView sv;
    sv.data = ptr;
    sv.rows = ti->shape[0];
    sv.row_start = 0;
    sv.archive_shard_idx = ti->shard_idx;
    sv.file_offset = ti->file_offset;
    if (ti->dtype == "F8_E4M3") {
      sv.is_fp8 = true;
      const TensorInfo* sti = ar.find(ep + ".ngram_embedding.weight_scale");
      if (sti && ar.data_ptr(*sti) && sti->dtype == "F32" && sti->nbytes == 4) {
        std::memcpy(&sv.scale, ar.data_ptr(*sti), 4);
      }
      for (int b = 0; b < 256; ++b) {
        sv.bf16_lut[b] = __bfloat16_as_ushort(__float2bfloat16_rn(fp8_lut[b] * sv.scale));
      }
    } else if (ti->dtype == "BF16") {
      sv.is_fp8 = false;
    } else {
      set_err(err_buf, err_cap, "PLE: unsupported unsharded dtype " + ti->dtype);
      return false;
    }
    shards.push_back(sv);
  }
  for (const auto& sv : shards) {
    size_t sbytes = static_cast<size_t>(sv.rows) * head_dim * (sv.is_fp8 ? 1ULL : 2ULL);
    advise_random_mmap(sv.data, sbytes);
  }

  // GPU projections, norms, conv1d weight, and conv state.
  if (!load_linear_proj(
          ar, pp + ".key_proj", hcH, ple_embed_dim,
          false, reserve_bytes, resident_bytes, offloaded_bytes,
          max_stage_b, max_stage_s, max_stage_bf16, st, key_proj, err_buf, err_cap) ||
      !load_linear_proj(
          ar, pp + ".value_proj", H, ple_embed_dim,
          false, reserve_bytes, resident_bytes, offloaded_bytes,
          max_stage_b, max_stage_s, max_stage_bf16, st, value_proj, err_buf, err_cap)) {
    return false;
  }
  norm_key = load_bf16_tensor(ar, pp + ".norm_key.weight", hcH, st, err_buf, err_cap);
  norm_query = load_bf16_tensor(ar, pp + ".norm_query.weight", hcH, st, err_buf, err_cap);
  norm_conv = load_bf16_tensor(ar, pp + ".norm_conv.weight", hcH, st, err_buf, err_cap);
  conv1d_w = load_bf16_tensor(ar, pp + ".conv1d.weight", size_t(hcH) * conv_k, st, err_buf, err_cap);
  if (!norm_key || !norm_query || !norm_conv || !conv1d_w) return false;
  if (resident_bytes) {
    *resident_bytes += uint64_t(3 * hcH + size_t(hcH) * conv_k) * sizeof(__nv_bfloat16);
  }

  size_t st_bytes = static_cast<size_t>(conv_state_len) * hcH * sizeof(__nv_bfloat16);
  if (cudaMalloc(&conv_state, st_bytes) != cudaSuccess ||
      cudaMemsetAsync(conv_state, 0, st_bytes, st) != cudaSuccess) {
    set_err(err_buf, err_cap, "PLE: OOM allocating conv_state");
    return false;
  }
  if (resident_bytes) *resident_bytes += st_bytes;

  if (cudaMallocHost(&h_ple_pin, static_cast<size_t>(chunk_m) * ple_embed_dim * sizeof(__nv_bfloat16)) != cudaSuccess) {
    set_err(err_buf, err_cap, "PLE: OOM allocating pinned host gather buffer");
    return false;
  }
  prev_tokens.assign(context_len, eos_token_id);
  enabled = true;
  return true;
}

void PleNgramModule::finalize_storage_mode(const WeightArchive& ar) {
  if (!enabled || shards.empty()) return;
  uint64_t total_ple_bytes = 0;
  std::vector<std::pair<const uint8_t*, size_t>> ranges;
  ranges.reserve(shards.size());
  for (const auto& sv : shards) {
    size_t sbytes = static_cast<size_t>(sv.rows) * head_dim * (sv.is_fp8 ? 1ULL : 2ULL);
    total_ple_bytes += sbytes;
    ranges.emplace_back(sv.data, sbytes);
  }
  const uint64_t mem_avail = read_mem_available_bytes();
  const std::string mode = lower_ascii(std::getenv("SMIDDY_PLE_STREAM"));
  bool want_stream = false;
  const char* mode_label = "auto";
  if (mode == "1" || mode == "on" || mode == "true") {
    want_stream = true;
    mode_label = "on";
  } else if (mode == "0" || mode == "off" || mode == "false") {
    want_stream = false;
    mode_label = "off";
  } else {
    want_stream = (mem_avail > 0 && mem_avail < total_ple_bytes + (4ULL << 30));
    mode_label = "auto";
  }

  if (want_stream) {
    int cache_mb = 512;
    if (const char* cm = std::getenv("SMIDDY_PLE_CACHE_MB")) {
      cache_mb = std::max(0, std::atoi(cm));
    }
    int io_threads = 16;
    if (const char* it = std::getenv("SMIDDY_PLE_IO_THREADS")) {
      io_threads = std::clamp(std::atoi(it), 1, 64);
    }
    auto ds = std::make_unique<DiskStreamer>();
    if (ds->init(ar, shards, head_dim, cache_mb, io_threads)) {
      disk_streamer = std::move(ds);
      streaming = true;
      std::fprintf(stderr,
                   "[smiddy] PLE: streaming from SSD (mode=%s, direct=%d, io_threads=%d, cache=%d MB, MemAvail=%.1f GiB, table=%.1f GiB)\n",
                   mode_label, disk_streamer->used_direct ? 1 : 0,
                   disk_streamer->io_threads, disk_streamer->cache_mb,
                   double(mem_avail) / (1024.0 * 1024.0 * 1024.0),
                   double(total_ple_bytes) / (1024.0 * 1024.0 * 1024.0));
      return;
    }
    std::fprintf(stderr, "[smiddy] warn: PLE SSD streaming init failed; falling back to host RAM mmap\n");
  }

  streaming = false;
  disk_streamer.reset();
  std::fprintf(stderr,
               "[smiddy] PLE: host RAM mmap (mode=%s, MemAvail=%.1f GiB, table=%.1f GiB)\n",
               mode_label,
               double(mem_avail) / (1024.0 * 1024.0 * 1024.0),
               double(total_ple_bytes) / (1024.0 * 1024.0 * 1024.0));
  const bool allow_prewarm =
      !(std::getenv("SMIDDY_PLE_PREWARM") && std::string(std::getenv("SMIDDY_PLE_PREWARM")) == "0");
  int nt = 2;
  if (const char* pwt = std::getenv("SMIDDY_PLE_PREWARM_THREADS")) {
    nt = std::max(0, std::atoi(pwt));
  }
  nt = std::min<int>(nt, static_cast<int>(ranges.size()));
  if (allow_prewarm && nt > 0 && mem_avail > total_ple_bytes + (4ULL << 30)) {
    prefault_worker = std::make_unique<PrefaultWorker>();
    PrefaultWorker* pw = prefault_worker.get();
    pw->ths.reserve(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) {
      pw->ths.emplace_back([pw, ranges, t, nt]() {
#ifdef __linux__
        setpriority(PRIO_PROCESS, 0, 10);
        long pg = sysconf(_SC_PAGESIZE);
        if (pg <= 0) pg = 4096;
        const size_t pg_mask = static_cast<size_t>(pg) - 1ULL;
        constexpr size_t kChunkBytes = 16ULL * 1024ULL * 1024ULL;
#ifdef MADV_POPULATE_READ
        for (size_t idx = static_cast<size_t>(t); idx < ranges.size(); idx += static_cast<size_t>(nt)) {
          if (pw->stop.load(std::memory_order_relaxed)) return;
          const auto& [base, len] = ranges[idx];
          uintptr_t addr = reinterpret_cast<uintptr_t>(base);
          uintptr_t aligned = addr & ~static_cast<uintptr_t>(pg_mask);
          size_t full_len = (addr - aligned) + len;
          for (size_t off = 0; off < full_len; off += kChunkBytes) {
            if (pw->stop.load(std::memory_order_relaxed)) return;
            size_t clen = std::min<size_t>(kChunkBytes, full_len - off);
            if (madvise(reinterpret_cast<void*>(aligned + off), clen, MADV_POPULATE_READ) != 0) {
              madvise(reinterpret_cast<void*>(aligned + off), clen, MADV_WILLNEED);
            }
          }
        }
#else
        (void)pg_mask;
        (void)kChunkBytes;
        volatile uint8_t sink = 0;
        size_t pages = 0;
        for (size_t idx = static_cast<size_t>(t); idx < ranges.size(); idx += static_cast<size_t>(nt)) {
          const auto& [base, len] = ranges[idx];
          for (size_t off = 0; off < len; off += 4096ULL) {
            if ((pages & 1023u) == 0 && pw->stop.load(std::memory_order_relaxed)) return;
            sink = static_cast<uint8_t>(sink + base[off]);
            ++pages;
          }
        }
#endif
#else
        (void)pw;
        (void)ranges;
        (void)t;
        (void)nt;
#endif
      });
    }
  }
}

PleNgramModule::PleNgramModule() = default;
PleNgramModule::~PleNgramModule() = default;
PleNgramModule::PleNgramModule(PleNgramModule&&) noexcept = default;
PleNgramModule& PleNgramModule::operator=(PleNgramModule&&) noexcept = default;

void PleNgramModule::free_all() {
  prefault_worker.reset();
  disk_streamer.reset();
  streaming = false;
  auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  key_proj.free_all();
  value_proj.free_all();
  f(norm_key);
  f(norm_query);
  f(norm_conv);
  f(conv1d_w);
  f(conv_state);
  f(verify_conv_in);
  if (h_ple_pin) {
    cudaFreeHost(h_ple_pin);
    h_ple_pin = nullptr;
  }
  shards.clear();
  verify_toks.clear();
  enabled = false;
}

void PleNgramModule::reset_state(cudaStream_t st) {
  if (!enabled) return;
  prev_tokens.assign(context_len, eos_token_id);
  verify_toks.clear();
  if (conv_state) {
    size_t st_bytes = static_cast<size_t>(conv_state_len) * hc_count * H * sizeof(__nv_bfloat16);
    cudaMemsetAsync(conv_state, 0, st_bytes, st);
  }
}

size_t PleNgramModule::state_bytes() const {
  if (!enabled || !conv_state) return 0;
  return static_cast<size_t>(conv_state_len) * hc_count * H * sizeof(__nv_bfloat16);
}

cudaError_t PleNgramModule::save_state_to_host(
    void* dst, std::vector<int32_t>& out_prev, cudaStream_t st) const {
  if (!enabled) return cudaSuccess;
  out_prev = prev_tokens;
  size_t nb = state_bytes();
  if (nb == 0 || !dst) return cudaSuccess;
  return cudaMemcpyAsync(dst, conv_state, nb, cudaMemcpyDeviceToHost, st);
}

cudaError_t PleNgramModule::load_state_from_host(
    const void* src, const std::vector<int32_t>& in_prev, cudaStream_t st) {
  if (!enabled) return cudaSuccess;
  prev_tokens = in_prev;
  verify_toks.clear();
  size_t nb = state_bytes();
  if (nb == 0 || !src) return cudaSuccess;
  return cudaMemcpyAsync(conv_state, src, nb, cudaMemcpyHostToDevice, st);
}

cudaError_t PleNgramModule::prepare_host_cpu(
    RuntimeContext& ctx,
    const int32_t* host_toks,
    int M) {
  if (!enabled || !host_toks || M <= 0) return cudaErrorInvalidValue;

  // Build token history = [prev_tokens; host_toks] and compute exact hashed n-gram gather on host.
  const int hist_len = context_len + M;
  int32_t hist_stack[32];
  int seg_stack[32];
  std::vector<int32_t> hist_vec;
  std::vector<int> seg_vec;
  int32_t* hist = hist_stack;
  int* seg_start = seg_stack;
  if (hist_len > 32) {
    hist_vec.resize(hist_len);
    seg_vec.resize(hist_len);
    hist = hist_vec.data();
    seg_start = seg_vec.data();
  }
  for (int i = 0; i < context_len; ++i) hist[i] = prev_tokens[i];
  for (int m = 0; m < M; ++m) hist[context_len + m] = host_toks[m];

  // Track last EOS position before each index (matching _shift_right_ignore_eos).
  int last_eos = -1;
  for (int i = 0; i < hist_len; ++i) {
    seg_start[i] = last_eos + 1;
    if (hist[i] == eos_token_id) last_eos = i;
  }

  if (streaming && disk_streamer) {
    DiskStreamer& ds = *disk_streamer;
    ds.miss_reqs.clear();
    ds.miss_refs.clear();
    const bool use_dedup = (M >= 16);
    if (use_dedup) {
      ds.dedup_map.clear();
      ds.dedup_map.reserve(static_cast<size_t>(M) * ngram_heads);
    }
    const size_t n_shards = shards.size();
    for (int m = 0; m < M; ++m) {
      int p = context_len + m;
      int64_t shifted[8];
      for (int s = 0; s < ngram_size && s < 8; ++s) {
        int pos_in_seg = p - seg_start[p];
        if (pos_in_seg >= s && p - s >= 0) shifted[s] = static_cast<int64_t>(hist[p - s]);
        else shifted[s] = static_cast<int64_t>(eos_token_id);
      }
      __nv_bfloat16* row_dst = h_ple_pin + static_cast<size_t>(m) * ple_embed_dim;
      int n_issued = 0;
      for (int ng = 2; ng <= ngram_size; ++ng) {
        uint64_t mixed = static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(multipliers[0]);
        for (int s = 1; s < ng; ++s) {
          mixed ^= static_cast<uint64_t>(shifted[s]) * static_cast<uint64_t>(multipliers[s]);
        }
        int64_t smixed = static_cast<int64_t>(mixed);
        int h0 = (ng - 2) * heads_per_ngram;
        for (int hi = h0; hi < h0 + heads_per_ngram; ++hi) {
          int64_t vsz = head_vocab_sizes[hi];
          int64_t rem = smixed % vsz;
          if (rem < 0) rem += vsz;
          int64_t gid = rem + head_offsets[hi];
          size_t sidx = 0;
          if (n_shards > 1) {
            size_t est = static_cast<size_t>(gid / std::max<int64_t>(1, shards[0].rows));
            if (est >= n_shards) est = n_shards - 1;
            while (est > 0 && gid < shards[est].row_start) --est;
            while (est + 1 < n_shards && gid >= shards[est].row_start + shards[est].rows) ++est;
            sidx = est;
          }
          const ShardView& sv = shards[sidx];
          int64_t lrow = gid - sv.row_start;
          if (lrow < 0 || lrow >= sv.rows) lrow = 0;
          if (hi < ngram_heads) {
            uint64_t ugid = static_cast<uint64_t>(gid);
            if (const uint8_t* cached = ds.cache_lookup(ugid)) {
              __nv_bfloat16* hd_dst = row_dst + static_cast<size_t>(hi) * head_dim;
              if (sv.is_fp8) {
                uint16_t* hd16 = reinterpret_cast<uint16_t*>(hd_dst);
                const uint16_t* lut = sv.bf16_lut;
                for (int d = 0; d < head_dim; ++d) hd16[d] = lut[cached[d]];
              } else {
                std::memcpy(hd_dst, cached, static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));
              }
            } else {
              uint32_t midx = 0;
              if (use_dedup) {
                auto [it, inserted] = ds.dedup_map.emplace(ugid, static_cast<uint32_t>(ds.miss_reqs.size()));
                if (inserted) {
                  ds.miss_reqs.push_back({ugid, static_cast<uint32_t>(sidx), lrow});
                }
                midx = it->second;
              } else {
                midx = static_cast<uint32_t>(ds.miss_reqs.size());
                ds.miss_reqs.push_back({ugid, static_cast<uint32_t>(sidx), lrow});
              }
              ds.miss_refs.push_back({m, hi, midx, static_cast<uint32_t>(sidx), ugid});
            }
            ++n_issued;
          }
        }
      }
      for (int hi = std::min(ngram_heads, n_issued); hi < ngram_heads; ++hi) {
        std::memset(row_dst + static_cast<size_t>(hi) * head_dim, 0,
                    static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));
      }
    }
    if (!ds.miss_reqs.empty()) {
      const size_t need_bytes = ds.miss_reqs.size() * ds.slot_stride;
      if (ds.miss_buf.size() < need_bytes) ds.miss_buf.resize(need_bytes);
      ds.dispatch_misses(shards);
      for (size_t i = 0; i < ds.miss_reqs.size(); ++i) {
        const auto& req = ds.miss_reqs[i];
        const ShardView& sv = shards[req.shard_idx];
        size_t rb = static_cast<size_t>(head_dim) * (sv.is_fp8 ? 1ULL : 2ULL);
        ds.cache_insert(req.gid, ds.miss_buf.data() + i * ds.slot_stride, rb);
      }
      for (const auto& ref : ds.miss_refs) {
        const ShardView& sv = shards[ref.shard_idx];
        const uint8_t* src = ds.miss_buf.data() + static_cast<size_t>(ref.miss_idx) * ds.slot_stride;
        __nv_bfloat16* hd_dst = h_ple_pin + static_cast<size_t>(ref.m) * ple_embed_dim +
                                static_cast<size_t>(ref.hi) * head_dim;
        if (sv.is_fp8) {
          uint16_t* hd16 = reinterpret_cast<uint16_t*>(hd_dst);
          const uint16_t* lut = sv.bf16_lut;
          for (int d = 0; d < head_dim; ++d) hd16[d] = lut[src[d]];
        } else {
          std::memcpy(hd_dst, src, static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));
        }
      }
    }
  } else {
    auto gather_range = [&](int m0, int m1) {
    constexpr int kMaxHeads = 32;
    const uint8_t* src_ptrs[kMaxHeads];
    bool src_fp8[kMaxHeads];
    const uint16_t* src_luts[kMaxHeads];
    for (int m = m0; m < m1; ++m) {
      int p = context_len + m;
      int64_t shifted[8];
      for (int s = 0; s < ngram_size && s < 8; ++s) {
        int pos_in_seg = p - seg_start[p];
        if (pos_in_seg >= s && p - s >= 0) shifted[s] = static_cast<int64_t>(hist[p - s]);
        else shifted[s] = static_cast<int64_t>(eos_token_id);
      }
      int n_issued = 0;
      for (int ng = 2; ng <= ngram_size; ++ng) {
        uint64_t mixed = static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(multipliers[0]);
        for (int s = 1; s < ng; ++s) {
          mixed ^= static_cast<uint64_t>(shifted[s]) * static_cast<uint64_t>(multipliers[s]);
        }
        int64_t smixed = static_cast<int64_t>(mixed);
        int h0 = (ng - 2) * heads_per_ngram;
        for (int hi = h0; hi < h0 + heads_per_ngram; ++hi) {
          int64_t vsz = head_vocab_sizes[hi];
          int64_t rem = smixed % vsz;
          if (rem < 0) rem += vsz;
          int64_t gid = rem + head_offsets[hi];
          // Locate shard holding gid (fast O(1) for equal-size shards with linear fallback).
          const ShardView* sv = &shards[0];
          if (shards.size() > 1) {
            size_t est = static_cast<size_t>(gid / std::max<int64_t>(1, shards[0].rows));
            if (est >= shards.size()) est = shards.size() - 1;
            while (est > 0 && gid < shards[est].row_start) --est;
            while (est + 1 < shards.size() && gid >= shards[est].row_start + shards[est].rows) ++est;
            sv = &shards[est];
          }
          int64_t lrow = gid - sv->row_start;
          if (lrow < 0 || lrow >= sv->rows) lrow = 0;
          const uint8_t* src = sv->is_fp8
              ? (sv->data + static_cast<size_t>(lrow) * head_dim)
              : (sv->data + static_cast<size_t>(lrow) * head_dim * sizeof(__nv_bfloat16));
          if (hi < kMaxHeads) {
            src_ptrs[hi] = src;
            src_fp8[hi] = sv->is_fp8;
            src_luts[hi] = sv->bf16_lut;
            smiddy_prefetch_nta(src);
            if (head_dim > 64) smiddy_prefetch_nta(src + 64);
            ++n_issued;
          }
        }
      }
      __nv_bfloat16* row_dst = h_ple_pin + static_cast<size_t>(m) * ple_embed_dim;
      const int nh = std::min(ngram_heads, n_issued);
      for (int hi = 0; hi < nh; ++hi) {
        __nv_bfloat16* hd_dst = row_dst + static_cast<size_t>(hi) * head_dim;
        if (src_fp8[hi]) {
          const uint8_t* src = src_ptrs[hi];
          uint16_t* hd16 = reinterpret_cast<uint16_t*>(hd_dst);
          const uint16_t* lut = src_luts[hi];
          for (int d = 0; d < head_dim; ++d) hd16[d] = lut[src[d]];
        } else {
          std::memcpy(hd_dst, src_ptrs[hi], static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));
        }
      }
      for (int hi = nh; hi < ngram_heads; ++hi) {
        std::memset(row_dst + static_cast<size_t>(hi) * head_dim, 0,
                    static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));
      }
    }
  };
  if (M >= 64) {
    int nt = std::min(8, M / 16);
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int t = 0; t < nt; ++t) {
      int m0 = (t * M) / nt;
      int m1 = ((t + 1) * M) / nt;
      workers.emplace_back(gather_range, m0, m1);
    }
    for (auto& w : workers) w.join();
  } else {
    gather_range(0, M);
  }
  }

  // Persist last context_len tokens unless inside speculative verify (committed later).
  if (ctx.in_spec_verify) {
    verify_toks.assign(host_toks, host_toks + M);
  } else {
    for (int i = 0; i < context_len; ++i) {
      prev_tokens[i] = hist[hist_len - context_len + i];
    }
  }
  return cudaSuccess;
}

cudaError_t PleNgramModule::upload_host_async(
    RuntimeContext& ctx,
    int M) {
  if (!enabled || M <= 0) return cudaErrorInvalidValue;
  return cudaMemcpyAsync(
      ctx.ple_emb_buf, h_ple_pin,
      static_cast<size_t>(M) * ple_embed_dim * sizeof(__nv_bfloat16),
      cudaMemcpyHostToDevice, ctx.stream);
}

cudaError_t PleNgramModule::prepare_host(
    RuntimeContext& ctx,
    const int32_t* host_toks,
    int M) {
  cudaError_t ce = prepare_host_cpu(ctx, host_toks, M);
  if (ce != cudaSuccess) return ce;
  return upload_host_async(ctx, M);
}

cudaError_t PleNgramModule::run_gpu(
    RuntimeContext& ctx,
    int M,
    __nv_bfloat16* x_hc) {
  if (!enabled || M <= 0) return cudaErrorInvalidValue;
  const int hcH = hc_count * H;
  cudaError_t ce = run_linear(ctx, key_proj, ctx.ple_emb_buf, ctx.ple_k_buf, M);
  if (ce == cudaSuccess) {
    ce = cuda::generic_group_rmsnorm_bf16(
        ctx.ple_k_buf, norm_key, ctx.ple_k_buf, M, hcH, H, ctx.mc.norm_eps, true, ctx.stream);
  }
  if (ce == cudaSuccess) ce = run_linear(ctx, value_proj, ctx.ple_emb_buf, ctx.ple_v_buf, M);
  if (ce == cudaSuccess) {
    ce = cuda::generic_group_rmsnorm_bf16(
        x_hc, norm_query, ctx.ple_q_buf, M, hcH, H, ctx.mc.norm_eps, true, ctx.stream);
  }
  if (ce == cudaSuccess) {
    ce = cuda::generic_ple_gate_bf16(
        ctx.ple_k_buf, ctx.ple_q_buf, ctx.ple_v_buf, ctx.ple_gv_buf, M, hc_count, H, ctx.stream);
  }
  if (ce == cudaSuccess) {
    ce = cuda::generic_group_rmsnorm_bf16(
        ctx.ple_gv_buf, norm_conv, ctx.ple_k_buf, M, hcH, H, ctx.mc.norm_eps, true, ctx.stream);
  }
  if (ce == cudaSuccess && ctx.in_spec_verify && verify_conv_in != nullptr) {
    ce = cudaMemcpyAsync(
        verify_conv_in, ctx.ple_k_buf,
        static_cast<size_t>(M) * hcH * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, ctx.stream);
  }
  if (ce == cudaSuccess) {
    ce = cuda::generic_causal_conv1d_bf16(
        ctx.ple_k_buf, conv1d_w, conv_state, ctx.ple_q_buf,
        M, hcH, conv_k, conv_dilation, /*apply_silu=*/true, ctx.stream,
        /*update_state=*/!ctx.in_spec_verify);
  }
  if (ce == cudaSuccess) {
    ce = cuda::generic_residual_add_scale_bf16(
        ctx.ple_gv_buf, ctx.ple_q_buf, ctx.ple_gv_buf, int64_t(M) * hcH, 1.0f, nullptr, ctx.stream);
  }
  if (ce == cudaSuccess) {
    ce = cuda::generic_residual_add_scale_bf16(
        x_hc, ctx.ple_gv_buf, x_hc, int64_t(M) * hcH, 1.0f, nullptr, ctx.stream);
  }
  return ce;
}

cudaError_t PleNgramModule::run(
    RuntimeContext& ctx,
    const int32_t* host_toks,
    int M,
    __nv_bfloat16* x_hc) {
  cudaError_t ce = prepare_host(ctx, host_toks, M);
  if (ce != cudaSuccess) return ce;
  return run_gpu(ctx, M, x_hc);
}

cudaError_t PleNgramModule::commit_verify_host(int n_commit) {
  if (!enabled || n_commit <= 0) return cudaSuccess;
  if (!verify_conv_in || static_cast<int>(verify_toks.size()) < n_commit) {
    return cudaErrorInvalidValue;
  }
  const int hist_len = context_len + n_commit;
  int32_t hist_stack[32];
  std::vector<int32_t> hist_vec;
  int32_t* hist = hist_stack;
  if (hist_len > 32) {
    hist_vec.resize(hist_len);
    hist = hist_vec.data();
  }
  for (int i = 0; i < context_len; ++i) hist[i] = prev_tokens[i];
  for (int m = 0; m < n_commit; ++m) hist[context_len + m] = verify_toks[m];
  for (int i = 0; i < context_len; ++i) {
    prev_tokens[i] = hist[hist_len - context_len + i];
  }
  return cudaSuccess;
}

cudaError_t PleNgramModule::commit_verify_gpu(
    RuntimeContext& ctx,
    int n_commit) {
  if (!enabled || n_commit <= 0) return cudaSuccess;
  if (!verify_conv_in) return cudaErrorInvalidValue;
  return cuda::generic_causal_conv1d_state_update_bf16(
      verify_conv_in, conv_state, n_commit, hc_count * H, conv_state_len, ctx.stream);
}

cudaError_t PleNgramModule::commit_verify(
    RuntimeContext& ctx,
    int n_commit) {
  cudaError_t ce = commit_verify_host(n_commit);
  if (ce != cudaSuccess) return ce;
  return commit_verify_gpu(ctx, n_commit);
}

}  // namespace smiddy::runtime
