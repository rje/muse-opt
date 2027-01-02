#pragma once

#include "smiddy/weight_archive.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace smiddy::runtime {

constexpr size_t align256(size_t x) {
  return (x + 255ULL) & ~255ULL;
}

inline void set_err(char* buf, size_t cap, const std::string& msg) {
  if (!buf || cap == 0) return;
  std::snprintf(buf, cap, "%s", msg.c_str());
}

inline void scan_s_minmax(const uint8_t* p, size_t n, uint8_t* mn, uint8_t* mx) {
  uint8_t lo = *mn;
  uint8_t hi = *mx;
  for (size_t i = 0; i < n; ++i) {
    uint8_t v = p[i];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  *mn = lo;
  *mx = hi;
}

inline int finalize_s6b_base(uint8_t mn, uint8_t mx, uint64_t raw_s_bytes) {
  if (raw_s_bytes == 0 || (raw_s_bytes % 64) != 0) return -1;
  if (mn > mx || (static_cast<int>(mx) - static_cast<int>(mn)) >= 64) return -1;
  return std::min<int>(static_cast<int>(mn), 192);
}

// ---------- Minimal JSON helpers for companion assistant config.json ----------
inline std::string j_find_obj(const std::string& s, const std::string& key) {
  std::string pat = "\"" + key + "\"";
  size_t p = s.find(pat);
  if (p == std::string::npos) return "";
  p = s.find(':', p + pat.size());
  if (p == std::string::npos) return "";
  p = s.find('{', p + 1);
  if (p == std::string::npos) return "";
  int depth = 0;
  for (size_t i = p; i < s.size(); ++i) {
    if (s[i] == '{') ++depth;
    else if (s[i] == '}') {
      --depth;
      if (depth == 0) return s.substr(p, i - p + 1);
    }
  }
  return "";
}

inline std::string j_get_str(const std::string& s, const std::string& key, const std::string& def = "") {
  std::string pat = "\"" + key + "\"";
  size_t p = s.find(pat);
  if (p == std::string::npos) return def;
  p = s.find(':', p + pat.size());
  if (p == std::string::npos) return def;
  p = s.find_first_not_of(" \t\r\n", p + 1);
  if (p == std::string::npos || s[p] != '"') return def;
  size_t e = s.find('"', p + 1);
  if (e == std::string::npos) return def;
  return s.substr(p + 1, e - p - 1);
}

inline double j_get_num(const std::string& s, const std::string& key, double def) {
  std::string pat = "\"" + key + "\"";
  size_t p = s.find(pat);
  if (p == std::string::npos) return def;
  p = s.find(':', p + pat.size());
  if (p == std::string::npos) return def;
  p = s.find_first_not_of(" \t\r\n", p + 1);
  if (p == std::string::npos) return def;
  char* endp = nullptr;
  double v = std::strtod(s.c_str() + p, &endp);
  return (endp != s.c_str() + p) ? v : def;
}

inline bool j_get_bool(const std::string& s, const std::string& key, bool def) {
  std::string pat = "\"" + key + "\"";
  size_t p = s.find(pat);
  if (p == std::string::npos) return def;
  p = s.find(':', p + pat.size());
  if (p == std::string::npos) return def;
  p = s.find_first_not_of(" \t\r\n", p + 1);
  if (p == std::string::npos) return def;
  if (s.compare(p, 4, "true") == 0) return true;
  if (s.compare(p, 5, "false") == 0) return false;
  return def;
}

inline std::vector<int> j_get_int_list(const std::string& s, const std::string& key) {
  std::vector<int> out;
  std::string pat = "\"" + key + "\"";
  size_t p = s.find(pat);
  if (p == std::string::npos) return out;
  p = s.find(':', p + pat.size());
  if (p == std::string::npos) return out;
  p = s.find('[', p + 1);
  if (p == std::string::npos) return out;
  size_t e = s.find(']', p + 1);
  if (e == std::string::npos) return out;
  const char* cur = s.c_str() + p + 1;
  const char* end = s.c_str() + e;
  while (cur < end) {
    while (cur < end && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n' || *cur == ',')) {
      ++cur;
    }
    if (cur >= end) break;
    char* nextp = nullptr;
    long v = std::strtol(cur, &nextp, 10);
    if (nextp == cur) break;
    out.push_back(static_cast<int>(v));
    cur = nextp;
  }
  return out;
}

inline std::vector<std::string> j_get_str_list(const std::string& s, const std::string& key) {
  std::vector<std::string> out;
  std::string pat = "\"" + key + "\"";
  size_t p = s.find(pat);
  if (p == std::string::npos) return out;
  p = s.find(':', p + pat.size());
  if (p == std::string::npos) return out;
  p = s.find('[', p + 1);
  if (p == std::string::npos) return out;
  size_t e = s.find(']', p + 1);
  if (e == std::string::npos) return out;
  size_t cur = p + 1;
  while (cur < e) {
    size_t q0 = s.find('"', cur);
    if (q0 == std::string::npos || q0 >= e) break;
    size_t q1 = s.find('"', q0 + 1);
    if (q1 == std::string::npos || q1 >= e) break;
    out.push_back(s.substr(q0 + 1, q1 - q0 - 1));
    cur = q1 + 1;
  }
  return out;
}

inline std::string find_companion_assistant_dir(const char* model_path_c) {
  if (const char* nd = std::getenv("SMIDDY_NO_DRAFT")) {
    if (std::string(nd) == "1") return "";
  }
  if (const char* dm = std::getenv("SMIDDY_DRAFT_MODEL")) {
    if (dm[0] != '\0') return std::string(dm);
  }
  if (!model_path_c || model_path_c[0] == '\0') return "";
  std::string mp(model_path_c);
  while (mp.size() > 1 && mp.back() == '/') mp.pop_back();
  namespace fs = std::filesystem;
  std::error_code ec;
  for (const std::string& cand : {mp + "-assistant", mp + "/assistant"}) {
    if (fs::exists(cand + "/config.json", ec) && fs::exists(cand + "/model.safetensors", ec)) {
      return cand;
    }
  }
  return "";
}

struct LinearProj {
  bool is_nvfp4 = false;
  bool offloaded = false;
  int N = 0;
  int K = 0;
  int s_base = -1;
  bool is_w4a4 = false;
  bool is_w4a8 = false;
  uint64_t b_bytes = 0;
  uint64_t s_bytes = 0;
  uint64_t bf16_bytes = 0;

  // Device-resident storage (used when !offloaded; w_pts & bias stay resident even if offloaded).
  __nv_bfloat16* w_bf16 = nullptr;
  uint8_t* b = nullptr;
  uint8_t* s = nullptr;
  float* w_pts = nullptr;
  __nv_bfloat16* bias = nullptr;

  // Pinned host storage (used when offloaded == true).
  __nv_bfloat16* h_bf16 = nullptr;
  uint8_t* h_b = nullptr;
  uint8_t* h_s = nullptr;

  // Zero-copy raw mmap pointers (for CPU AVX2 NVFP4 GEMV when offloaded && is_nvfp4).
  const uint8_t* h_raw_b[2] = {nullptr, nullptr};
  const uint8_t* h_raw_s[2] = {nullptr, nullptr};
  float h_raw_pts[2] = {0.0f, 0.0f};
  int h_raw_n[2] = {0, 0};
  int h_raw_parts = 0;

  void free_all() {
    if (w_bf16) cudaFree(w_bf16);
    if (b) cudaFree(b);
    if (s) cudaFree(s);
    if (w_pts) cudaFree(w_pts);
    if (bias) cudaFree(bias);
    if (h_bf16) cudaFreeHost(h_bf16);
    if (h_b) cudaFreeHost(h_b);
    if (h_s) cudaFreeHost(h_s);
    w_bf16 = nullptr;
    b = s = nullptr;
    w_pts = nullptr;
    bias = nullptr;
    h_bf16 = nullptr;
    h_b = h_s = nullptr;
  }
};

struct MoEBlock {
  bool enabled = false;
  bool is_nvfp4 = false;
  bool offloaded = false;
  bool fused_gate_up = false;
  bool is_w4a4 = false;
  int E = 0;
  int E_global = 0;
  int ep_begin = 0;
  int ep_end = 0;
  int top_k = 0;
  int H = 0;
  int moe_ffn = 0;
  bool is_ep() const { return ep_end > ep_begin && E_global > 0 && (ep_begin > 0 || ep_end < E_global); }
  int router_E() const { return (E_global > 0) ? E_global : E; }
  int g_s_base = -1;
  int u_s_base = -1;
  int gu_s_base = -1;
  int dn_s_base = -1;

  uint64_t gu_b_bytes = 0;
  uint64_t gu_s_bytes = 0;
  uint64_t dn_b_bytes = 0;
  uint64_t dn_s_bytes = 0;
  uint64_t gu_bf16_bytes = 0;
  uint64_t dn_bf16_bytes = 0;

  // Packed 1-copy per-expert offload layout (used when is_nvfp4 && fused_gate_up && offloaded).
  size_t off_gu_b = 0;
  size_t off_gu_s = 0;
  size_t off_dn_b = 0;
  size_t off_dn_s = 0;
  size_t exp_packed_stride = 0;

  // Router weight [E, H] always resident on GPU.
  __nv_bfloat16* router_w = nullptr;

  // Per-expert tensor scale_2 [E] always resident on GPU when is_nvfp4.
  float* gate_s2 = nullptr;
  float* up_s2 = nullptr;
  float* gate_up_s2 = nullptr;
  float* down_s2 = nullptr;

  // Device-resident contiguous expert slabs (used when !offloaded).
  uint8_t* gate_b = nullptr;
  uint8_t* gate_s = nullptr;
  uint8_t* up_b = nullptr;
  uint8_t* up_s = nullptr;
  uint8_t* gate_up_b = nullptr;
  uint8_t* gate_up_s = nullptr;
  uint8_t* down_b = nullptr;
  uint8_t* down_s = nullptr;
  __nv_bfloat16* gate_bf16 = nullptr;
  __nv_bfloat16* up_bf16 = nullptr;
  __nv_bfloat16* down_bf16 = nullptr;

  // Pinned-host contiguous expert slabs (used when offloaded).
  uint8_t* h_gate_b = nullptr;
  uint8_t* h_gate_s = nullptr;
  uint8_t* h_up_b = nullptr;
  uint8_t* h_up_s = nullptr;
  uint8_t* h_down_b = nullptr;
  uint8_t* h_down_s = nullptr;
  uint8_t* h_exp_packed = nullptr;
  uint8_t* d_exp_packed_host = nullptr;  // mapped device alias of h_exp_packed (never cudaFree)
  __nv_bfloat16* h_gate_bf16 = nullptr;
  __nv_bfloat16* h_up_bf16 = nullptr;
  __nv_bfloat16* h_down_bf16 = nullptr;

  // Zero-copy raw mmap pointers per expert (for CPU AVX2 NVFP4 MoE miss execution).
  std::vector<const uint8_t*> h_raw_gate_b;
  std::vector<const uint8_t*> h_raw_gate_s;
  std::vector<const uint8_t*> h_raw_up_b;
  std::vector<const uint8_t*> h_raw_up_s;
  std::vector<const uint8_t*> h_raw_down_b;
  std::vector<const uint8_t*> h_raw_down_s;
  std::vector<float> h_raw_gate_pts;
  std::vector<float> h_raw_up_pts;
  std::vector<float> h_raw_down_pts;

  void free_all() {
    auto fd = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto fh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    fd(router_w);
    fd(gate_s2); fd(up_s2); fd(gate_up_s2); fd(down_s2);
    fd(gate_b); fd(gate_s); fd(up_b); fd(up_s);
    fd(gate_up_b); fd(gate_up_s); fd(down_b); fd(down_s);
    fd(gate_bf16); fd(up_bf16); fd(down_bf16);
    fh(h_gate_b); fh(h_gate_s); fh(h_up_b); fh(h_up_s); fh(h_down_b); fh(h_down_s);
    fh(h_exp_packed);
    d_exp_packed_host = nullptr;
    fh(h_gate_bf16); fh(h_up_bf16); fh(h_down_bf16);
  }
};

struct LayerNorms {
  __nv_bfloat16* input_ln = nullptr;
  __nv_bfloat16* post_attn_ln = nullptr;
  __nv_bfloat16* pre_ffn_ln = nullptr;
  __nv_bfloat16* post_ffn_ln = nullptr;
  float* layer_scalar = nullptr;

  void free_all() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(input_ln);
    f(post_attn_ln);
    f(pre_ffn_ln);
    f(post_ffn_ln);
    f(layer_scalar);
  }
};

// Read-only view of one target layer's KV cache for drafters.
struct KvLayerView {
  bool is_global = false;
  bool use_i8_kv = false;
  int kv_mode = 0;  // 0=bf16, 1=i8, 2=q4
  bool ring_mode = false;
  bool k_eq_v = false;
  int kv_heads = 0;
  int head_dim = 0;
  int cache_cap = 0;
  int window_size = 0;
  const __nv_bfloat16* k_cache = nullptr;
  const __nv_bfloat16* v_cache = nullptr;
  const int8_t* k_cache_i8 = nullptr;
  const int8_t* v_cache_i8 = nullptr;
  const float* k_scale = nullptr;
  const float* v_scale = nullptr;
  const uint8_t* k_cache_q4 = nullptr;
  const uint8_t* v_cache_q4 = nullptr;
  const uint16_t* k_scale_q4 = nullptr;
  const uint16_t* v_scale_q4 = nullptr;
  const float* k_key_mean = nullptr;
  const float* inv_freq = nullptr;
  int rotary_dim = 0;
};

struct DensePrefetchState {
  bool enabled = false;
  const LinearProj* pf_proj = nullptr;
  int pf_slot = 0;
};

}  // namespace smiddy::runtime
