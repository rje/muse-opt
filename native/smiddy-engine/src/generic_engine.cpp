#include "smiddy/generic_engine.h"

#include "smiddy/cpu_nvfp4.h"
#include "smiddy/generic_ops.h"
#include "smiddy/marlin_sm120.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace smiddy {

namespace {

using cuda::MarlinMode;

void set_err(char* buf, size_t cap, const std::string& msg) {
  if (!buf || cap == 0) return;
  std::snprintf(buf, cap, "%s", msg.c_str());
}

// ---------- Minimal JSON helpers for companion assistant config.json ----------
std::string j_find_obj(const std::string& s, const std::string& key) {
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

std::string j_get_str(const std::string& s, const std::string& key, const std::string& def = "") {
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

double j_get_num(const std::string& s, const std::string& key, double def) {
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

std::vector<std::string> j_get_str_list(const std::string& s, const std::string& key) {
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

std::string find_companion_assistant_dir(const char* model_path_c) {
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

struct AsstProj {
  bool is_i8 = false;
  int N = 0;
  int K = 0;
  __nv_bfloat16* w_bf16 = nullptr;
  int8_t* w_i8 = nullptr;
  float* scale_i8 = nullptr;

  void free_all() {
    if (w_bf16) cudaFree(w_bf16);
    if (w_i8) cudaFree(w_i8);
    if (scale_i8) cudaFree(scale_i8);
    w_bf16 = nullptr;
    w_i8 = nullptr;
    scale_i8 = nullptr;
  }
};

struct AsstLayer {
  bool is_global = false;
  int head_dim = 256;
  int src_kv_layer = -1;
  __nv_bfloat16* input_ln = nullptr;
  __nv_bfloat16* q_norm = nullptr;
  __nv_bfloat16* post_attn_ln = nullptr;
  __nv_bfloat16* pre_ffn_ln = nullptr;
  __nv_bfloat16* post_ffn_ln = nullptr;
  float layer_scalar = 1.0f;
  float* inv_freq = nullptr;
  AsstProj q_proj;
  AsstProj o_proj;
  AsstProj gate_proj;
  AsstProj up_proj;
  AsstProj down_proj;

  void free_all() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(input_ln); f(q_norm); f(post_attn_ln); f(pre_ffn_ln); f(post_ffn_ln); f(inv_freq);
    q_proj.free_all(); o_proj.free_all(); gate_proj.free_all(); up_proj.free_all(); down_proj.free_all();
  }
};

struct Gemma4Assistant {
  bool enabled = false;
  bool use_i8 = true;
  int draft_k = 4;
  int hidden_size = 0;
  int ffn_size = 0;
  int num_heads = 0;
  int head_dim = 256;
  int global_head_dim = 512;
  int vocab_size = 0;
  int backbone_hidden_size = 0;
  float norm_eps = 1e-6f;
  float rope_theta = 10000.0f;
  float global_rope_theta = 1000000.0f;
  float partial_rotary_factor = 0.25f;
  uint64_t vram_bytes = 0;

  WeightArchive archive;
  AsstProj pre_proj;
  AsstProj post_proj;
  AsstProj lm_head;
  __nv_bfloat16* norm = nullptr;
  std::vector<AsstLayer> layers;

  __nv_bfloat16* in_2h = nullptr;
  __nv_bfloat16* x = nullptr;
  __nv_bfloat16* h = nullptr;
  __nv_bfloat16* q = nullptr;
  __nv_bfloat16* q_rope = nullptr;
  __nv_bfloat16* attn_out = nullptr;
  __nv_bfloat16* o_out = nullptr;
  __nv_bfloat16* gate = nullptr;
  __nv_bfloat16* up = nullptr;
  __nv_bfloat16* mid = nullptr;
  __nv_bfloat16* mlp_out = nullptr;
  __nv_bfloat16* logits = nullptr;
  __nv_bfloat16* last_hidden = nullptr;
  __nv_bfloat16* h_embed_pin = nullptr;
  int32_t* d_argmax = nullptr;

  void free_all() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    pre_proj.free_all();
    post_proj.free_all();
    lm_head.free_all();
    f(norm);
    for (auto& L : layers) L.free_all();
    layers.clear();
    f(in_2h); f(x); f(h); f(q); f(q_rope); f(attn_out); f(o_out);
    f(gate); f(up); f(mid); f(mlp_out); f(logits); f(last_hidden); f(d_argmax);
    if (h_embed_pin) { cudaFreeHost(h_embed_pin); h_embed_pin = nullptr; }
    archive.close();
    enabled = false;
  }
};

bool load_asst_proj(
    const WeightArchive& ar,
    const std::string& name,
    int N,
    int K,
    bool use_i8,
    cudaStream_t st,
    AsstProj& out,
    uint64_t* vram_bytes,
    char* err_buf,
    size_t err_cap) {
  out.N = N;
  out.K = K;
  const TensorInfo* ti = ar.find(name);
  const uint8_t* raw = ti ? ar.data_ptr(*ti) : nullptr;
  const size_t elems = static_cast<size_t>(N) * K;
  const bool is_bf16 = (ti && ti->dtype == "BF16" && ti->nbytes == elems * 2);
  const bool is_f32 = (ti && ti->dtype == "F32" && ti->nbytes == elems * 4);
  if (!raw || (!is_bf16 && !is_f32)) {
    set_err(err_buf, err_cap, "Gemma4Assistant: missing/bad tensor " + name);
    return false;
  }
  if (use_i8 && (K & 15) == 0) {
    out.is_i8 = true;
    std::vector<int8_t> hq(elems);
    std::vector<float> hsc(N);
    const __nv_bfloat16* bf = is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(raw) : nullptr;
    const float* ff = is_f32 ? reinterpret_cast<const float*>(raw) : nullptr;
    const int nt = std::max(1, std::min<int>(16, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> ths;
    ths.reserve(nt);
    for (int t = 0; t < nt; ++t) {
      ths.emplace_back([&, t]() {
        int r0 = static_cast<int>((static_cast<int64_t>(t) * N) / nt);
        int r1 = static_cast<int>((static_cast<int64_t>(t + 1) * N) / nt);
        for (int r = r0; r < r1; ++r) {
          size_t off = static_cast<size_t>(r) * K;
          float amax = 0.0f;
          for (int k = 0; k < K; ++k) {
            float v = is_bf16 ? __bfloat162float(bf[off + k]) : ff[off + k];
            float av = std::fabs(v);
            if (av > amax) amax = av;
          }
          float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
          float inv = 1.0f / sc;
          hsc[r] = sc;
          for (int k = 0; k < K; ++k) {
            float v = is_bf16 ? __bfloat162float(bf[off + k]) : ff[off + k];
            hq[off + k] = static_cast<int8_t>(std::lrintf(std::clamp(v * inv, -127.0f, 127.0f)));
          }
        }
      });
    }
    for (auto& th : ths) th.join();
    if (cudaMalloc(&out.w_i8, elems) != cudaSuccess ||
        cudaMalloc(&out.scale_i8, size_t(N) * 4) != cudaSuccess ||
        cudaMemcpyAsync(out.w_i8, hq.data(), elems, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(out.scale_i8, hsc.data(), size_t(N) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "Gemma4Assistant: OOM uploading INT8 " + name);
      return false;
    }
    *vram_bytes += elems + uint64_t(N) * 4ULL;
    return true;
  }
  out.is_i8 = false;
  if (cudaMalloc(&out.w_bf16, elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
    set_err(err_buf, err_cap, "Gemma4Assistant: OOM allocating BF16 " + name);
    return false;
  }
  if (is_bf16) {
    if (cudaMemcpyAsync(out.w_bf16, raw, elems * 2, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "Gemma4Assistant: H2D failed for " + name);
      return false;
    }
  } else {
    const float* ff = reinterpret_cast<const float*>(raw);
    std::vector<__nv_bfloat16> hb(elems);
    for (size_t i = 0; i < elems; ++i) hb[i] = __float2bfloat16_rn(ff[i]);
    if (cudaMemcpyAsync(out.w_bf16, hb.data(), elems * 2, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "Gemma4Assistant: H2D failed for " + name);
      return false;
    }
  }
  *vram_bytes += elems * 2ULL;
  return true;
}

inline cudaError_t run_asst_proj(
    const AsstProj& p, const __nv_bfloat16* in, __nv_bfloat16* out, int M, cudaStream_t st) {
  if (p.is_i8) return cuda::generic_i8_gemv_bf16(in, p.w_i8, p.scale_i8, out, M, p.N, p.K, st);
  return cuda::generic_bf16_linear(in, p.w_bf16, out, M, p.N, p.K, st);
}

struct LinearProj {
  bool is_nvfp4 = false;
  bool offloaded = false;
  int N = 0;
  int K = 0;
  int s_base = -1;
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

constexpr size_t align256(size_t x) {
  return (x + 255ULL) & ~255ULL;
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

struct MoEBlock {
  bool enabled = false;
  bool is_nvfp4 = false;
  bool offloaded = false;
  bool fused_gate_up = false;
  int E = 0;
  int top_k = 0;
  int H = 0;
  int moe_ffn = 0;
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
  __nv_bfloat16* h_gate_bf16 = nullptr;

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
  __nv_bfloat16* h_up_bf16 = nullptr;
  __nv_bfloat16* h_down_bf16 = nullptr;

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
    fh(h_gate_bf16); fh(h_up_bf16); fh(h_down_bf16);
  }
};

struct LayerWeights {
  bool is_global = false;
  int head_dim = 256;
  int kv_heads = 16;
  int cache_cap = 0;
  int window_size = 0;
  bool ring_mode = false;
  bool k_eq_v = false;
  bool has_fused_qkv = false;
  bool has_fused_gate_up = false;

  __nv_bfloat16* input_ln = nullptr;
  __nv_bfloat16* post_attn_ln = nullptr;
  __nv_bfloat16* pre_ffn_ln = nullptr;
  __nv_bfloat16* post_ffn_ln = nullptr;
  __nv_bfloat16* q_norm = nullptr;
  __nv_bfloat16* k_norm = nullptr;
  float* layer_scalar = nullptr;
  float* inv_freq = nullptr;

  LinearProj q_proj;
  LinearProj k_proj;
  LinearProj v_proj;
  LinearProj qkv_proj;
  LinearProj o_proj;
  LinearProj gate_proj;
  LinearProj up_proj;
  LinearProj gate_up_proj;
  LinearProj down_proj;
  MoEBlock moe;

  __nv_bfloat16* k_cache = nullptr;
  __nv_bfloat16* v_cache = nullptr;
  int8_t* k_cache_i8 = nullptr;
  int8_t* v_cache_i8 = nullptr;
  float* k_scale = nullptr;
  float* v_scale = nullptr;

  void free_all() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(input_ln); f(post_attn_ln); f(pre_ffn_ln); f(post_ffn_ln);
    f(q_norm); f(k_norm); f(layer_scalar); f(inv_freq);
    q_proj.free_all();
    k_proj.free_all();
    v_proj.free_all();
    qkv_proj.free_all();
    o_proj.free_all();
    gate_proj.free_all();
    up_proj.free_all();
    gate_up_proj.free_all();
    down_proj.free_all();
    moe.free_all();
    f(k_cache); f(v_cache);
    f(k_cache_i8); f(v_cache_i8); f(k_scale); f(v_scale);
  }
};

__nv_bfloat16* load_bf16_tensor(
    const WeightArchive& ar,
    const std::string& name,
    size_t expected_elems,
    cudaStream_t st,
    char* err_buf,
    size_t err_cap) {
  const TensorInfo* ti = ar.find(name);
  if (!ti) {
    set_err(err_buf, err_cap, "missing BF16 tensor: " + name);
    return nullptr;
  }
  const uint8_t* raw = ar.data_ptr(*ti);
  if (!raw) {
    set_err(err_buf, err_cap, "null data_ptr for: " + name);
    return nullptr;
  }
  size_t out_bytes = expected_elems * sizeof(__nv_bfloat16);
  __nv_bfloat16* d = nullptr;
  if (cudaMalloc(&d, out_bytes) != cudaSuccess) {
    set_err(err_buf, err_cap, "OOM allocating BF16 tensor: " + name);
    return nullptr;
  }
  if (ti->dtype == "F32") {
    if (ti->nbytes != expected_elems * 4) {
      cudaFree(d);
      set_err(err_buf, err_cap, "size mismatch for F32->BF16 tensor: " + name);
      return nullptr;
    }
    std::vector<__nv_bfloat16> tmp(expected_elems);
    const float* fp = reinterpret_cast<const float*>(raw);
    for (size_t i = 0; i < expected_elems; ++i) tmp[i] = __float2bfloat16_rn(fp[i]);
    if (cudaMemcpyAsync(d, tmp.data(), out_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      cudaFree(d);
      set_err(err_buf, err_cap, "H2D copy failed for F32->BF16 tensor: " + name);
      return nullptr;
    }
    return d;
  }
  if (ti->nbytes != out_bytes) {
    cudaFree(d);
    set_err(err_buf, err_cap, "size mismatch for BF16 tensor: " + name);
    return nullptr;
  }
  if (cudaMemcpyAsync(d, raw, out_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
    cudaFree(d);
    set_err(err_buf, err_cap, "H2D copy failed for BF16 tensor: " + name);
    return nullptr;
  }
  return d;
}

__nv_bfloat16* load_bf16_tensor_opt(
    const WeightArchive& ar,
    const std::string& name,
    size_t expected_elems,
    cudaStream_t st,
    bool* ok,
    char* err_buf,
    size_t err_cap) {
  if (!ar.find(name)) {
    *ok = true;
    return nullptr;
  }
  __nv_bfloat16* p = load_bf16_tensor(ar, name, expected_elems, st, err_buf, err_cap);
  *ok = (p != nullptr);
  return p;
}

float* load_scalar_f32_opt(
    const WeightArchive& ar,
    const std::string& name,
    cudaStream_t st,
    bool* ok,
    char* err_buf,
    size_t err_cap) {
  const TensorInfo* ti = ar.find(name);
  if (!ti) {
    *ok = true;
    return nullptr;
  }
  float v = 1.0f;
  const uint8_t* raw = ar.data_ptr(*ti);
  if (raw) {
    if (ti->dtype == "F32" && ti->nbytes == 4) {
      std::memcpy(&v, raw, 4);
    } else if (ti->dtype == "BF16" && ti->nbytes == 2) {
      __nv_bfloat16 b;
      std::memcpy(&b, raw, 2);
      v = __bfloat162float(b);
    }
  }
  float* d = nullptr;
  if (cudaMalloc(&d, sizeof(float)) != cudaSuccess ||
      cudaMemcpyAsync(d, &v, sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
    if (d) cudaFree(d);
    set_err(err_buf, err_cap, "CUDA alloc/copy failed for scalar: " + name);
    *ok = false;
    return nullptr;
  }
  *ok = true;
  return d;
}

uint64_t estimate_proj_bytes(const WeightArchive& ar, const std::string& prefix, int N, int K) {
  if (ar.find(prefix + ".weight_scale_2") != nullptr) {
    return static_cast<uint64_t>(N) * (K / 2) + static_cast<uint64_t>(N) * (K / 16) + 4;
  }
  return static_cast<uint64_t>(N) * K * sizeof(__nv_bfloat16);
}

bool load_linear_proj(
    const WeightArchive& ar,
    const std::string& prefix,
    int N,
    int K,
    bool force_offload,
    uint64_t reserve_bytes,
    uint64_t* resident_bytes,
    uint64_t* offloaded_bytes,
    uint64_t* max_stage_b,
    uint64_t* max_stage_s,
    uint64_t* max_stage_bf16,
    cudaStream_t st,
    LinearProj& out,
    char* err_buf,
    size_t err_cap) {
  out.N = N;
  out.K = K;
  uint64_t est = estimate_proj_bytes(ar, prefix, N, K);
  size_t cur_free = 0, cur_total = 0;
  bool auto_offload = false;
  if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
    if (cur_free < est + reserve_bytes) {
      auto_offload = true;
    }
  }
  out.offloaded = force_offload || auto_offload;

  // Optional 1D bias (kept resident on GPU).
  bool bias_ok = true;
  out.bias = load_bf16_tensor_opt(ar, prefix + ".bias", static_cast<size_t>(N), st, &bias_ok, err_buf, err_cap);
  if (!bias_ok) {
    out.free_all();
    return false;
  }

  std::string err;
  if (ar.find(prefix + ".weight_scale_2") != nullptr) {
    out.is_nvfp4 = true;
    uint64_t q_bytes = static_cast<uint64_t>(N) * (K / 2);
    uint64_t s_raw_bytes = static_cast<uint64_t>(N) * (K / 16);
    const uint8_t* qh = ar.require_tensor(prefix + ".weight", q_bytes, &err);
    const uint8_t* sh = ar.require_tensor(prefix + ".weight_scale", s_raw_bytes, &err);
    const uint8_t* s2h = ar.require_tensor(prefix + ".weight_scale_2", 4, &err);
    if (!qh || !sh || !s2h) {
      out.free_all();
      set_err(err_buf, err_cap, "missing ModelOpt NVFP4 tensor for " + prefix + ": " + err);
      return false;
    }
    int s_base = -1;
    if ((s_raw_bytes % 64) == 0 && cuda::marlin_can_pack_s6b_raw(sh, s_raw_bytes, &s_base, false)) {
      s_base = std::min<int>(s_base, 192);
    } else {
      s_base = -1;
    }
    uint64_t s_store_bytes = (s_base >= 0) ? ((s_raw_bytes / 4) * 3) : s_raw_bytes;
    out.s_base = s_base;
    out.b_bytes = q_bytes;
    out.s_bytes = s_store_bytes;
    uint8_t *sq = nullptr, *ss = nullptr, *db = nullptr, *ds_raw = nullptr, *ds = nullptr;
    if (cudaMalloc(&sq, q_bytes) != cudaSuccess ||
        cudaMalloc(&ss, s_raw_bytes) != cudaSuccess ||
        cudaMalloc(&db, q_bytes) != cudaSuccess ||
        cudaMalloc(&ds_raw, s_raw_bytes) != cudaSuccess ||
        (s_base >= 0 && cudaMalloc(&ds, s_store_bytes) != cudaSuccess) ||
        cudaMalloc(&out.w_pts, 4) != cudaSuccess) {
      if (sq) cudaFree(sq);
      if (ss) cudaFree(ss);
      if (db) cudaFree(db);
      if (ds_raw) cudaFree(ds_raw);
      if (ds) cudaFree(ds);
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating NVFP4 LinearProj: " + prefix);
      return false;
    }
    cudaError_t ce = cudaMemcpyAsync(sq, qh, q_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, sh, s_raw_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.w_pts, s2h, 4, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) {
      ce = cuda::marlin_repack_nvfp4(sq, ss, db, ds_raw, N, K, MarlinMode::W4A16, false, st);
    }
    if (ce == cudaSuccess && s_base >= 0) {
      ce = cuda::marlin_pack_s6b_device(ds_raw, s_raw_bytes, ds, s_base, false, st);
    }
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
    cudaFree(sq);
    cudaFree(ss);
    uint8_t* ds_final = (s_base >= 0) ? ds : ds_raw;
    if (s_base >= 0) cudaFree(ds_raw);
    if (ce != cudaSuccess) {
      cudaFree(db);
      cudaFree(ds_final);
      out.free_all();
      set_err(err_buf, err_cap, std::string("CUDA error repacking ") + prefix + ": " + cudaGetErrorString(ce));
      return false;
    }
    if (out.offloaded) {
      if (cudaMallocHost(&out.h_b, q_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_s, s_store_bytes) != cudaSuccess) {
        cudaFree(db);
        cudaFree(ds_final);
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating pinned host RAM for " + prefix);
        return false;
      }
      ce = cudaMemcpyAsync(out.h_b, db, q_bytes, cudaMemcpyDeviceToHost, st);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.h_s, ds_final, s_store_bytes, cudaMemcpyDeviceToHost, st);
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
      cudaFree(db);
      cudaFree(ds_final);
      if (ce != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, std::string("CUDA D2H offload failed for ") + prefix + ": " + cudaGetErrorString(ce));
        return false;
      }
      *offloaded_bytes += q_bytes + s_store_bytes;
      *max_stage_b = std::max(*max_stage_b, q_bytes);
      *max_stage_s = std::max(*max_stage_s, s_store_bytes);
      out.h_raw_parts = 1;
      out.h_raw_b[0] = qh;
      out.h_raw_s[0] = sh;
      std::memcpy(&out.h_raw_pts[0], s2h, 4);
      out.h_raw_n[0] = N;
    } else {
      out.b = db;
      out.s = ds_final;
      *resident_bytes += q_bytes + s_store_bytes;
    }
    return true;
  }

  // BF16 linear projection.
  out.is_nvfp4 = false;
  size_t elems = static_cast<size_t>(N) * K;
  uint64_t bytes = static_cast<uint64_t>(elems) * sizeof(__nv_bfloat16);
  out.bf16_bytes = bytes;
  if (out.offloaded) {
    const TensorInfo* ti = ar.find(prefix + ".weight");
    if (!ti) {
      out.free_all();
      set_err(err_buf, err_cap, "missing BF16 weight: " + prefix + ".weight");
      return false;
    }
    const uint8_t* raw = ar.data_ptr(*ti);
    if (!raw) {
      out.free_all();
      set_err(err_buf, err_cap, "null data_ptr for: " + prefix + ".weight");
      return false;
    }
    if (cudaMallocHost(&out.h_bf16, bytes) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating pinned host BF16 for " + prefix);
      return false;
    }
    if (ti->dtype == "F32" && ti->nbytes == elems * 4) {
      const float* fp = reinterpret_cast<const float*>(raw);
      for (size_t i = 0; i < elems; ++i) out.h_bf16[i] = __float2bfloat16_rn(fp[i]);
    } else if (ti->nbytes == bytes) {
      std::memcpy(out.h_bf16, raw, bytes);
    } else {
      out.free_all();
      set_err(err_buf, err_cap, "size mismatch for offloaded BF16 weight: " + prefix + ".weight");
      return false;
    }
    *offloaded_bytes += bytes;
    *max_stage_bf16 = std::max(*max_stage_bf16, bytes);
    return true;
  }

  out.w_bf16 = load_bf16_tensor(ar, prefix + ".weight", elems, st, err_buf, err_cap);
  if (!out.w_bf16) {
    out.free_all();
    return false;
  }
  *resident_bytes += bytes;
  return true;
}

// Attempts to fuse 2 or 3 vertically stacked LinearProjs (e.g. gate+up or q+k+v)
// into a single projection. Returns:
//   1  = loaded fused
//   0  = not fusible (caller falls back cleanly to individual projections)
//  -1  = hard error (err_buf populated)
int load_fused_linear_proj(
    const WeightArchive& ar,
    const std::vector<std::string>& prefixes,
    const std::vector<int>& Ns,
    int K,
    bool force_offload,
    bool allow_offload,
    uint64_t reserve_bytes,
    uint64_t* resident_bytes,
    uint64_t* offloaded_bytes,
    uint64_t* max_stage_b,
    uint64_t* max_stage_s,
    uint64_t* max_stage_bf16,
    cudaStream_t st,
    LinearProj& out,
    char* err_buf,
    size_t err_cap) {
  if (prefixes.size() < 2 || prefixes.size() != Ns.size()) return 0;
  int N_total = 0;
  bool any_nvfp4 = false;
  bool all_nvfp4 = true;
  for (size_t i = 0; i < prefixes.size(); ++i) {
    if (ar.find(prefixes[i] + ".bias") != nullptr) return 0;
    bool is_fp4 = (ar.find(prefixes[i] + ".weight_scale_2") != nullptr);
    any_nvfp4 = any_nvfp4 || is_fp4;
    all_nvfp4 = all_nvfp4 && is_fp4;
    N_total += Ns[i];
  }
  if (any_nvfp4 && !all_nvfp4) return 0;

  if (all_nvfp4) {
    if ((N_total % 64) != 0 || (K % 64) != 0) return 0;
    std::string err;
    const uint8_t* ref_s2 = ar.require_tensor(prefixes[0] + ".weight_scale_2", 4, &err);
    if (!ref_s2) return 0;
    for (size_t i = 1; i < prefixes.size(); ++i) {
      const uint8_t* s2i = ar.require_tensor(prefixes[i] + ".weight_scale_2", 4, &err);
      if (!s2i || std::memcmp(ref_s2, s2i, 4) != 0) return 0;
    }
    uint64_t q_bytes = uint64_t(N_total) * (K / 2);
    uint64_t s_raw_bytes = uint64_t(N_total) * (K / 16);
    std::vector<uint8_t> q_cat(q_bytes);
    std::vector<uint8_t> s_cat(s_raw_bytes);
    size_t q_off = 0, s_off = 0;
    for (size_t i = 0; i < prefixes.size(); ++i) {
      uint64_t qi = uint64_t(Ns[i]) * (K / 2);
      uint64_t si = uint64_t(Ns[i]) * (K / 16);
      const uint8_t* qh = ar.require_tensor(prefixes[i] + ".weight", qi, &err);
      const uint8_t* sh = ar.require_tensor(prefixes[i] + ".weight_scale", si, &err);
      if (!qh || !sh) return 0;
      std::memcpy(q_cat.data() + q_off, qh, qi);
      std::memcpy(s_cat.data() + s_off, sh, si);
      q_off += qi;
      s_off += si;
    }
    int s_base = -1;
    if ((s_raw_bytes % 64) == 0 && cuda::marlin_can_pack_s6b_raw(s_cat.data(), s_raw_bytes, &s_base, false)) {
      s_base = std::min<int>(s_base, 192);
    } else {
      s_base = -1;
    }
    uint64_t s_store_bytes = (s_base >= 0) ? ((s_raw_bytes / 4) * 3) : s_raw_bytes;
    uint64_t est = q_bytes + s_store_bytes + 4;
    size_t cur_free = 0, cur_total = 0;
    bool auto_offload = false;
    if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
      if (cur_free < est + reserve_bytes) auto_offload = true;
    }
    bool offloaded = force_offload || auto_offload;
    if (offloaded && (!allow_offload || est > 256ULL * 1024 * 1024)) return 0;

    out.is_nvfp4 = true;
    out.offloaded = offloaded;
    out.N = N_total;
    out.K = K;
    out.s_base = s_base;
    out.b_bytes = q_bytes;
    out.s_bytes = s_store_bytes;
    uint8_t *sq = nullptr, *ss = nullptr, *db = nullptr, *ds_raw = nullptr, *ds = nullptr;
    if (cudaMalloc(&sq, q_bytes) != cudaSuccess ||
        cudaMalloc(&ss, s_raw_bytes) != cudaSuccess ||
        cudaMalloc(&db, q_bytes) != cudaSuccess ||
        cudaMalloc(&ds_raw, s_raw_bytes) != cudaSuccess ||
        (s_base >= 0 && cudaMalloc(&ds, s_store_bytes) != cudaSuccess) ||
        cudaMalloc(&out.w_pts, 4) != cudaSuccess) {
      if (sq) cudaFree(sq);
      if (ss) cudaFree(ss);
      if (db) cudaFree(db);
      if (ds_raw) cudaFree(ds_raw);
      if (ds) cudaFree(ds);
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating fused NVFP4 LinearProj: " + prefixes[0]);
      return -1;
    }
    cudaError_t ce = cudaMemcpyAsync(sq, q_cat.data(), q_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, s_cat.data(), s_raw_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.w_pts, ref_s2, 4, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) {
      ce = cuda::marlin_repack_nvfp4(sq, ss, db, ds_raw, N_total, K, MarlinMode::W4A16, false, st);
    }
    if (ce == cudaSuccess && s_base >= 0) {
      ce = cuda::marlin_pack_s6b_device(ds_raw, s_raw_bytes, ds, s_base, false, st);
    }
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
    cudaFree(sq);
    cudaFree(ss);
    uint8_t* ds_final = (s_base >= 0) ? ds : ds_raw;
    if (s_base >= 0) cudaFree(ds_raw);
    if (ce != cudaSuccess) {
      cudaFree(db);
      cudaFree(ds_final);
      out.free_all();
      set_err(err_buf, err_cap, std::string("CUDA error repacking fused ") + prefixes[0] + ": " + cudaGetErrorString(ce));
      return -1;
    }
    if (offloaded) {
      if (cudaMallocHost(&out.h_b, q_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_s, s_store_bytes) != cudaSuccess) {
        cudaFree(db);
        cudaFree(ds_final);
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating pinned host RAM for fused " + prefixes[0]);
        return -1;
      }
      ce = cudaMemcpyAsync(out.h_b, db, q_bytes, cudaMemcpyDeviceToHost, st);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(out.h_s, ds_final, s_store_bytes, cudaMemcpyDeviceToHost, st);
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
      cudaFree(db);
      cudaFree(ds_final);
      if (ce != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, std::string("CUDA D2H failed for fused ") + prefixes[0] + ": " + cudaGetErrorString(ce));
        return -1;
      }
      *offloaded_bytes += q_bytes + s_store_bytes;
      *max_stage_b = std::max(*max_stage_b, q_bytes);
      *max_stage_s = std::max(*max_stage_s, s_store_bytes);
      if (prefixes.size() == 2) {
        out.h_raw_parts = 2;
        for (int i = 0; i < 2; ++i) {
          uint64_t qi = uint64_t(Ns[i]) * (K / 2);
          uint64_t si = uint64_t(Ns[i]) * (K / 16);
          out.h_raw_b[i] = ar.require_tensor(prefixes[i] + ".weight", qi, &err);
          out.h_raw_s[i] = ar.require_tensor(prefixes[i] + ".weight_scale", si, &err);
          std::memcpy(&out.h_raw_pts[i], ref_s2, 4);
          out.h_raw_n[i] = Ns[i];
        }
      }
    } else {
      out.b = db;
      out.s = ds_final;
      *resident_bytes += q_bytes + s_store_bytes;
    }
    return 1;
  }

  // BF16 fusion path.
  uint64_t total_bytes = uint64_t(N_total) * K * sizeof(__nv_bfloat16);
  size_t cur_free = 0, cur_total = 0;
  bool auto_offload = false;
  if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
    if (cur_free < total_bytes + reserve_bytes) auto_offload = true;
  }
  bool offloaded = force_offload || auto_offload;
  if (offloaded && (!allow_offload || total_bytes > 256ULL * 1024 * 1024)) return 0;

  for (size_t i = 0; i < prefixes.size(); ++i) {
    const TensorInfo* ti = ar.find(prefixes[i] + ".weight");
    if (!ti || !ar.data_ptr(*ti)) return 0;
    size_t elems = size_t(Ns[i]) * K;
    if (!((ti->dtype == "BF16" && ti->nbytes == elems * 2) ||
          (ti->dtype == "F32" && ti->nbytes == elems * 4))) {
      return 0;
    }
  }
  out.is_nvfp4 = false;
  out.offloaded = offloaded;
  out.N = N_total;
  out.K = K;
  out.bf16_bytes = total_bytes;
  if (offloaded) {
    if (cudaMallocHost(&out.h_bf16, total_bytes) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating pinned host BF16 for fused " + prefixes[0]);
      return -1;
    }
    size_t elem_off = 0;
    for (size_t i = 0; i < prefixes.size(); ++i) {
      const TensorInfo* ti = ar.find(prefixes[i] + ".weight");
      const uint8_t* raw = ar.data_ptr(*ti);
      size_t elems = size_t(Ns[i]) * K;
      if (ti->dtype == "F32") {
        const float* fp = reinterpret_cast<const float*>(raw);
        for (size_t j = 0; j < elems; ++j) out.h_bf16[elem_off + j] = __float2bfloat16_rn(fp[j]);
      } else {
        std::memcpy(out.h_bf16 + elem_off, raw, elems * 2);
      }
      elem_off += elems;
    }
    *offloaded_bytes += total_bytes;
    *max_stage_bf16 = std::max(*max_stage_bf16, total_bytes);
    return 1;
  }

  std::vector<__nv_bfloat16> cat(size_t(N_total) * K);
  size_t elem_off = 0;
  for (size_t i = 0; i < prefixes.size(); ++i) {
    const TensorInfo* ti = ar.find(prefixes[i] + ".weight");
    const uint8_t* raw = ar.data_ptr(*ti);
    size_t elems = size_t(Ns[i]) * K;
    if (ti->dtype == "F32") {
      const float* fp = reinterpret_cast<const float*>(raw);
      for (size_t j = 0; j < elems; ++j) cat[elem_off + j] = __float2bfloat16_rn(fp[j]);
    } else {
      std::memcpy(cat.data() + elem_off, raw, elems * 2);
    }
    elem_off += elems;
  }
  if (cudaMalloc(&out.w_bf16, total_bytes) != cudaSuccess ||
      cudaMemcpyAsync(out.w_bf16, cat.data(), total_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    out.free_all();
    set_err(err_buf, err_cap, "OOM/H2D failed for fused BF16 " + prefixes[0]);
    return -1;
  }
  *resident_bytes += total_bytes;
  return 1;
}

bool load_moe_block(
    const WeightArchive& ar,
    const std::string& layer_pfx,
    int E,
    int top_k,
    int H,
    int moe_ffn,
    bool force_offload,
    uint64_t reserve_bytes,
    uint64_t* resident_bytes,
    uint64_t* offloaded_bytes,
    uint64_t* max_stage_b,
    uint64_t* max_stage_s,
    uint64_t* max_stage_bf16,
    uint64_t* max_exp_packed_stride,
    bool* need_unfused_dma,
    cudaStream_t st,
    MoEBlock& out,
    char* err_buf,
    size_t err_cap) {
  out.enabled = true;
  out.E = E;
  out.top_k = top_k;
  out.H = H;
  out.moe_ffn = moe_ffn;

  if (!out.router_w) {
    out.router_w = load_bf16_tensor(ar, layer_pfx + ".mlp.gate.weight", size_t(E) * H, st, err_buf, err_cap);
    if (!out.router_w) {
      out.free_all();
      return false;
    }
    *resident_bytes += uint64_t(E) * H * sizeof(__nv_bfloat16);
  }

  const std::string e0_pfx = layer_pfx + ".mlp.experts.0";
  out.is_nvfp4 = (ar.find(e0_pfx + ".gate_proj.weight_scale_2") != nullptr);

  if (out.is_nvfp4) {
    // Check if every expert's gate_proj and up_proj share bit-identical weight_scale_2.
    bool can_fuse = ((moe_ffn % 64) == 0) && ((H % 64) == 0);
    std::string serr;
    uint8_t g_mn = 255, g_mx = 0, u_mn = 255, u_mx = 0, d_mn = 255, d_mx = 0;
    uint64_t single_gu_b = uint64_t(moe_ffn) * (H / 2);
    uint64_t single_gu_s_raw = uint64_t(moe_ffn) * (H / 16);
    uint64_t dn_b = uint64_t(H) * (moe_ffn / 2);
    uint64_t dn_s_raw = uint64_t(H) * (moe_ffn / 16);

    for (int e = 0; e < E; ++e) {
      std::string ep = layer_pfx + ".mlp.experts." + std::to_string(e);
      if (can_fuse) {
        const uint8_t* sg2 = ar.require_tensor(ep + ".gate_proj.weight_scale_2", 4, &serr);
        const uint8_t* su2 = ar.require_tensor(ep + ".up_proj.weight_scale_2", 4, &serr);
        if (!sg2 || !su2 || std::memcmp(sg2, su2, 4) != 0) can_fuse = false;
      }
      const uint8_t* gs = ar.require_tensor(ep + ".gate_proj.weight_scale", single_gu_s_raw, &serr);
      const uint8_t* us = ar.require_tensor(ep + ".up_proj.weight_scale", single_gu_s_raw, &serr);
      const uint8_t* ds = ar.require_tensor(ep + ".down_proj.weight_scale", dn_s_raw, &serr);
      if (gs) scan_s_minmax(gs, single_gu_s_raw, &g_mn, &g_mx); else { g_mn = 0; g_mx = 255; }
      if (us) scan_s_minmax(us, single_gu_s_raw, &u_mn, &u_mx); else { u_mn = 0; u_mx = 255; }
      if (ds) scan_s_minmax(ds, dn_s_raw, &d_mn, &d_mx); else { d_mn = 0; d_mx = 255; }
    }
    out.fused_gate_up = can_fuse;

    uint64_t gu_s_raw = out.fused_gate_up ? (2ULL * single_gu_s_raw) : single_gu_s_raw;
    out.dn_s_base = finalize_s6b_base(d_mn, d_mx, dn_s_raw);
    if (out.fused_gate_up) {
      out.gu_s_base = finalize_s6b_base(std::min(g_mn, u_mn), std::max(g_mx, u_mx), gu_s_raw);
      out.g_s_base = out.u_s_base = out.gu_s_base;
    } else {
      int gb = finalize_s6b_base(g_mn, g_mx, single_gu_s_raw);
      int ub = finalize_s6b_base(u_mn, u_mx, single_gu_s_raw);
      if (gb >= 0 && ub >= 0) {
        out.g_s_base = gb;
        out.u_s_base = ub;
      } else {
        out.g_s_base = out.u_s_base = -1;
      }
      out.gu_s_base = -1;
    }

    bool gu_is_s6b = out.fused_gate_up ? (out.gu_s_base >= 0) : (out.g_s_base >= 0 && out.u_s_base >= 0);
    uint64_t gu_s_store = gu_is_s6b ? ((gu_s_raw / 4) * 3) : gu_s_raw;
    uint64_t dn_s_store = (out.dn_s_base >= 0) ? ((dn_s_raw / 4) * 3) : dn_s_raw;

    out.gu_b_bytes = out.fused_gate_up ? (2ULL * single_gu_b) : single_gu_b;
    out.gu_s_bytes = gu_s_store;
    out.dn_b_bytes = dn_b;
    out.dn_s_bytes = dn_s_store;
    uint64_t total_slab = out.fused_gate_up
        ? uint64_t(E) * (out.gu_b_bytes + out.gu_s_bytes + out.dn_b_bytes + out.dn_s_bytes)
        : uint64_t(E) * (2ULL * (out.gu_b_bytes + out.gu_s_bytes) + out.dn_b_bytes + out.dn_s_bytes);
    size_t cur_free = 0, cur_total = 0;
    bool auto_offload = false;
    if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
      if (cur_free < total_slab + reserve_bytes) auto_offload = true;
    }
    out.offloaded = force_offload || auto_offload;

    if (out.fused_gate_up) {
      if (cudaMalloc(&out.gate_up_s2, size_t(E) * 4) != cudaSuccess ||
          cudaMalloc(&out.down_s2, size_t(E) * 4) != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating fused MoE scale_2 vectors for " + layer_pfx);
        return false;
      }
      if (out.offloaded) {
        out.off_gu_b = 0;
        out.off_gu_s = align256(out.gu_b_bytes);
        out.off_dn_b = align256(out.off_gu_s + out.gu_s_bytes);
        out.off_dn_s = align256(out.off_dn_b + out.dn_b_bytes);
        out.exp_packed_stride = align256(out.off_dn_s + out.dn_s_bytes);
        if (cudaMallocHost(&out.h_exp_packed, uint64_t(E) * out.exp_packed_stride) != cudaSuccess) {
          out.free_all();
          set_err(err_buf, err_cap, "OOM allocating packed pinned host MoE slab for " + layer_pfx);
          return false;
        }
      } else {
        if (cudaMalloc(&out.gate_up_b, uint64_t(E) * out.gu_b_bytes) != cudaSuccess ||
            cudaMalloc(&out.gate_up_s, uint64_t(E) * out.gu_s_bytes) != cudaSuccess ||
            cudaMalloc(&out.down_b, uint64_t(E) * out.dn_b_bytes) != cudaSuccess ||
            cudaMalloc(&out.down_s, uint64_t(E) * out.dn_s_bytes) != cudaSuccess) {
          out.free_all();
          set_err(err_buf, err_cap, "OOM allocating fused GPU MoE slabs for " + layer_pfx);
          return false;
        }
      }

      uint64_t max_q = std::max(out.gu_b_bytes, out.dn_b_bytes);
      uint64_t max_s_raw = std::max(gu_s_raw, dn_s_raw);
      uint64_t max_s_store = std::max(out.gu_s_bytes, out.dn_s_bytes);
      bool need_ds_raw = (out.gu_s_base >= 0 || out.dn_s_base >= 0);
      uint8_t *sq = nullptr, *ss = nullptr, *db = nullptr, *ds = nullptr, *ds_raw = nullptr;
      if (cudaMalloc(&sq, max_q) != cudaSuccess || cudaMalloc(&ss, max_s_raw) != cudaSuccess ||
          (need_ds_raw && cudaMalloc(&ds_raw, max_s_raw) != cudaSuccess) ||
          (out.offloaded && (cudaMalloc(&db, max_q) != cudaSuccess || cudaMalloc(&ds, max_s_store) != cudaSuccess))) {
        if (sq) cudaFree(sq);
        if (ss) cudaFree(ss);
        if (db) cudaFree(db);
        if (ds) cudaFree(ds);
        if (ds_raw) cudaFree(ds_raw);
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating transient MoE repack scratch for " + layer_pfx);
        return false;
      }
      std::vector<uint8_t> gu_q_cat(out.gu_b_bytes), gu_s_cat(gu_s_raw);
      std::vector<float> s2_gu(E), s2_d(E);
      if (out.offloaded) {
        out.h_raw_gate_b.assign(E, nullptr);
        out.h_raw_gate_s.assign(E, nullptr);
        out.h_raw_up_b.assign(E, nullptr);
        out.h_raw_up_s.assign(E, nullptr);
        out.h_raw_down_b.assign(E, nullptr);
        out.h_raw_down_s.assign(E, nullptr);
        out.h_raw_gate_pts.assign(E, 0.0f);
        out.h_raw_up_pts.assign(E, 0.0f);
        out.h_raw_down_pts.assign(E, 0.0f);
      }
      std::string err;
      bool ok = true;
      for (int e = 0; e < E && ok; ++e) {
        std::string ep = layer_pfx + ".mlp.experts." + std::to_string(e);
        size_t es = static_cast<size_t>(e);
        const uint8_t* gq = ar.require_tensor(ep + ".gate_proj.weight", single_gu_b, &err);
        const uint8_t* gs = ar.require_tensor(ep + ".gate_proj.weight_scale", single_gu_s_raw, &err);
        const uint8_t* gs2 = ar.require_tensor(ep + ".gate_proj.weight_scale_2", 4, &err);
        const uint8_t* uq = ar.require_tensor(ep + ".up_proj.weight", single_gu_b, &err);
        const uint8_t* us = ar.require_tensor(ep + ".up_proj.weight_scale", single_gu_s_raw, &err);
        const uint8_t* dq = ar.require_tensor(ep + ".down_proj.weight", out.dn_b_bytes, &err);
        const uint8_t* ds_h = ar.require_tensor(ep + ".down_proj.weight_scale", dn_s_raw, &err);
        const uint8_t* ds2 = ar.require_tensor(ep + ".down_proj.weight_scale_2", 4, &err);
        if (!gq || !gs || !gs2 || !uq || !us || !dq || !ds_h || !ds2) {
          set_err(err_buf, err_cap, "missing fused MoE NVFP4 tensor for " + ep + ": " + err);
          ok = false;
          break;
        }
        std::memcpy(&s2_gu[e], gs2, 4);
        std::memcpy(&s2_d[e], ds2, 4);
        if (out.offloaded) {
          out.h_raw_gate_b[e] = gq;
          out.h_raw_gate_s[e] = gs;
          out.h_raw_up_b[e] = uq;
          out.h_raw_up_s[e] = us;
          out.h_raw_down_b[e] = dq;
          out.h_raw_down_s[e] = ds_h;
          out.h_raw_gate_pts[e] = s2_gu[e];
          out.h_raw_up_pts[e] = s2_gu[e];
          out.h_raw_down_pts[e] = s2_d[e];
        }
        std::memcpy(gu_q_cat.data(), gq, single_gu_b);
        std::memcpy(gu_q_cat.data() + single_gu_b, uq, single_gu_b);
        std::memcpy(gu_s_cat.data(), gs, single_gu_s_raw);
        std::memcpy(gu_s_cat.data() + single_gu_s_raw, us, single_gu_s_raw);

        cudaError_t ce = cudaMemcpyAsync(sq, gu_q_cat.data(), out.gu_b_bytes, cudaMemcpyHostToDevice, st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, gu_s_cat.data(), gu_s_raw, cudaMemcpyHostToDevice, st);
        uint8_t* rb = out.offloaded ? db : (out.gate_up_b + es * out.gu_b_bytes);
        uint8_t* rs = out.offloaded ? ds : (out.gate_up_s + es * out.gu_s_bytes);
        uint8_t* rs_repack = (out.gu_s_base >= 0) ? ds_raw : rs;
        if (ce == cudaSuccess) ce = cuda::marlin_repack_nvfp4(sq, ss, rb, rs_repack, 2 * moe_ffn, H, MarlinMode::W4A16, false, st);
        if (ce == cudaSuccess && out.gu_s_base >= 0) {
          ce = cuda::marlin_pack_s6b_device(ds_raw, gu_s_raw, rs, out.gu_s_base, false, st);
        }
        if (ce == cudaSuccess && out.offloaded) {
          uint8_t* rec = out.h_exp_packed + es * out.exp_packed_stride;
          ce = cudaMemcpyAsync(rec + out.off_gu_b, rb, out.gu_b_bytes, cudaMemcpyDeviceToHost, st);
          if (ce == cudaSuccess) ce = cudaMemcpyAsync(rec + out.off_gu_s, rs, out.gu_s_bytes, cudaMemcpyDeviceToHost, st);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);

        if (ce == cudaSuccess) ce = cudaMemcpyAsync(sq, dq, out.dn_b_bytes, cudaMemcpyHostToDevice, st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, ds_h, dn_s_raw, cudaMemcpyHostToDevice, st);
        rb = out.offloaded ? db : (out.down_b + es * out.dn_b_bytes);
        rs = out.offloaded ? ds : (out.down_s + es * out.dn_s_bytes);
        rs_repack = (out.dn_s_base >= 0) ? ds_raw : rs;
        if (ce == cudaSuccess) ce = cuda::marlin_repack_nvfp4(sq, ss, rb, rs_repack, H, moe_ffn, MarlinMode::W4A16, false, st);
        if (ce == cudaSuccess && out.dn_s_base >= 0) {
          ce = cuda::marlin_pack_s6b_device(ds_raw, dn_s_raw, rs, out.dn_s_base, false, st);
        }
        if (ce == cudaSuccess && out.offloaded) {
          uint8_t* rec = out.h_exp_packed + es * out.exp_packed_stride;
          ce = cudaMemcpyAsync(rec + out.off_dn_b, rb, out.dn_b_bytes, cudaMemcpyDeviceToHost, st);
          if (ce == cudaSuccess) ce = cudaMemcpyAsync(rec + out.off_dn_s, rs, out.dn_s_bytes, cudaMemcpyDeviceToHost, st);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
        if (ce != cudaSuccess) {
          set_err(err_buf, err_cap, std::string("CUDA error repacking fused MoE ") + ep + ": " + cudaGetErrorString(ce));
          ok = false;
        }
      }
      cudaFree(sq);
      cudaFree(ss);
      if (db) cudaFree(db);
      if (ds) cudaFree(ds);
      if (ds_raw) cudaFree(ds_raw);
      if (!ok) {
        out.free_all();
        return false;
      }
      if (cudaMemcpyAsync(out.gate_up_s2, s2_gu.data(), size_t(E) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(out.down_s2, s2_d.data(), size_t(E) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, "CUDA error uploading fused MoE scale_2 vectors for " + layer_pfx);
        return false;
      }
      if (out.offloaded) {
        *offloaded_bytes += total_slab;
        *max_stage_b = std::max(*max_stage_b, max_q);
        *max_stage_s = std::max(*max_stage_s, max_s_store);
        *max_exp_packed_stride = std::max(*max_exp_packed_stride, uint64_t(out.exp_packed_stride));
      } else {
        *resident_bytes += total_slab;
      }
      return true;
    }

    // Unfused fallback path.
    if (cudaMalloc(&out.gate_s2, size_t(E) * 4) != cudaSuccess ||
        cudaMalloc(&out.up_s2, size_t(E) * 4) != cudaSuccess ||
        cudaMalloc(&out.down_s2, size_t(E) * 4) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating MoE scale_2 vectors for " + layer_pfx);
      return false;
    }
    if (out.offloaded) {
      *need_unfused_dma = true;
      if (cudaMallocHost(&out.h_gate_b, uint64_t(E) * out.gu_b_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_gate_s, uint64_t(E) * out.gu_s_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_up_b, uint64_t(E) * out.gu_b_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_up_s, uint64_t(E) * out.gu_s_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_down_b, uint64_t(E) * out.dn_b_bytes) != cudaSuccess ||
          cudaMallocHost(&out.h_down_s, uint64_t(E) * out.dn_s_bytes) != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating pinned host MoE slabs for " + layer_pfx);
        return false;
      }
    } else {
      if (cudaMalloc(&out.gate_b, uint64_t(E) * out.gu_b_bytes) != cudaSuccess ||
          cudaMalloc(&out.gate_s, uint64_t(E) * out.gu_s_bytes) != cudaSuccess ||
          cudaMalloc(&out.up_b, uint64_t(E) * out.gu_b_bytes) != cudaSuccess ||
          cudaMalloc(&out.up_s, uint64_t(E) * out.gu_s_bytes) != cudaSuccess ||
          cudaMalloc(&out.down_b, uint64_t(E) * out.dn_b_bytes) != cudaSuccess ||
          cudaMalloc(&out.down_s, uint64_t(E) * out.dn_s_bytes) != cudaSuccess) {
        out.free_all();
        set_err(err_buf, err_cap, "OOM allocating GPU MoE slabs for " + layer_pfx);
        return false;
      }
    }

    // Reuse a single transient GPU scratch set across all experts in this layer.
    uint64_t max_q = std::max(out.gu_b_bytes, out.dn_b_bytes);
    uint64_t max_s_raw = std::max(single_gu_s_raw, dn_s_raw);
    uint64_t max_s_store = std::max(out.gu_s_bytes, out.dn_s_bytes);
    bool need_ds_raw = (out.g_s_base >= 0 || out.u_s_base >= 0 || out.dn_s_base >= 0);
    uint8_t *sq = nullptr, *ss = nullptr, *db = nullptr, *ds = nullptr, *ds_raw = nullptr;
    if (cudaMalloc(&sq, max_q) != cudaSuccess || cudaMalloc(&ss, max_s_raw) != cudaSuccess ||
        (need_ds_raw && cudaMalloc(&ds_raw, max_s_raw) != cudaSuccess) ||
        (out.offloaded && (cudaMalloc(&db, max_q) != cudaSuccess || cudaMalloc(&ds, max_s_store) != cudaSuccess))) {
      if (sq) cudaFree(sq);
      if (ss) cudaFree(ss);
      if (db) cudaFree(db);
      if (ds) cudaFree(ds);
      if (ds_raw) cudaFree(ds_raw);
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating transient MoE repack scratch for " + layer_pfx);
      return false;
    }

    std::vector<float> s2_g(E), s2_u(E), s2_d(E);
    if (out.offloaded) {
      out.h_raw_gate_b.assign(E, nullptr);
      out.h_raw_gate_s.assign(E, nullptr);
      out.h_raw_up_b.assign(E, nullptr);
      out.h_raw_up_s.assign(E, nullptr);
      out.h_raw_down_b.assign(E, nullptr);
      out.h_raw_down_s.assign(E, nullptr);
      out.h_raw_gate_pts.assign(E, 0.0f);
      out.h_raw_up_pts.assign(E, 0.0f);
      out.h_raw_down_pts.assign(E, 0.0f);
    }
    std::string err;
    cudaError_t ce = cudaSuccess;
    auto repack_one = [&](const std::string& pfx, int N, int K, uint64_t qb, uint64_t sb_raw, uint64_t sb_store,
                          int s_base,
                          uint8_t* dst_dev, uint8_t* dst_s_dev, uint8_t* dst_host, uint8_t* dst_s_host,
                          float* out_s2,
                          const uint8_t** raw_b_out, const uint8_t** raw_s_out, float* raw_pts_out) -> bool {
      const uint8_t* qh = ar.require_tensor(pfx + ".weight", qb, &err);
      const uint8_t* sh = ar.require_tensor(pfx + ".weight_scale", sb_raw, &err);
      const uint8_t* s2h = ar.require_tensor(pfx + ".weight_scale_2", 4, &err);
      if (!qh || !sh || !s2h) {
        set_err(err_buf, err_cap, "missing MoE NVFP4 tensor for " + pfx + ": " + err);
        return false;
      }
      std::memcpy(out_s2, s2h, 4);
      if (raw_b_out) *raw_b_out = qh;
      if (raw_s_out) *raw_s_out = sh;
      if (raw_pts_out) *raw_pts_out = *out_s2;
      ce = cudaMemcpyAsync(sq, qh, qb, cudaMemcpyHostToDevice, st);
      if (ce == cudaSuccess) ce = cudaMemcpyAsync(ss, sh, sb_raw, cudaMemcpyHostToDevice, st);
      uint8_t* rep_b = out.offloaded ? db : dst_dev;
      uint8_t* rep_s = out.offloaded ? ds : dst_s_dev;
      uint8_t* rep_s_raw = (s_base >= 0) ? ds_raw : rep_s;
      if (ce == cudaSuccess) ce = cuda::marlin_repack_nvfp4(sq, ss, rep_b, rep_s_raw, N, K, MarlinMode::W4A16, false, st);
      if (ce == cudaSuccess && s_base >= 0) {
        ce = cuda::marlin_pack_s6b_device(ds_raw, sb_raw, rep_s, s_base, false, st);
      }
      if (ce == cudaSuccess && out.offloaded) {
        ce = cudaMemcpyAsync(dst_host, rep_b, qb, cudaMemcpyDeviceToHost, st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(dst_s_host, rep_s, sb_store, cudaMemcpyDeviceToHost, st);
      }
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
      if (ce != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("CUDA error repacking MoE ") + pfx + ": " + cudaGetErrorString(ce));
        return false;
      }
      return true;
    };

    bool ok = true;
    for (int e = 0; e < E && ok; ++e) {
      std::string ep = layer_pfx + ".mlp.experts." + std::to_string(e);
      size_t e_sz = static_cast<size_t>(e);
      ok = repack_one(ep + ".gate_proj", moe_ffn, H, out.gu_b_bytes, single_gu_s_raw, out.gu_s_bytes,
                      out.g_s_base,
                      out.gate_b ? out.gate_b + e_sz * out.gu_b_bytes : nullptr,
                      out.gate_s ? out.gate_s + e_sz * out.gu_s_bytes : nullptr,
                      out.h_gate_b ? out.h_gate_b + e_sz * out.gu_b_bytes : nullptr,
                      out.h_gate_s ? out.h_gate_s + e_sz * out.gu_s_bytes : nullptr,
                      &s2_g[e],
                      out.offloaded ? &out.h_raw_gate_b[e] : nullptr,
                      out.offloaded ? &out.h_raw_gate_s[e] : nullptr,
                      out.offloaded ? &out.h_raw_gate_pts[e] : nullptr) &&
           repack_one(ep + ".up_proj", moe_ffn, H, out.gu_b_bytes, single_gu_s_raw, out.gu_s_bytes,
                      out.u_s_base,
                      out.up_b ? out.up_b + e_sz * out.gu_b_bytes : nullptr,
                      out.up_s ? out.up_s + e_sz * out.gu_s_bytes : nullptr,
                      out.h_up_b ? out.h_up_b + e_sz * out.gu_b_bytes : nullptr,
                      out.h_up_s ? out.h_up_s + e_sz * out.gu_s_bytes : nullptr,
                      &s2_u[e],
                      out.offloaded ? &out.h_raw_up_b[e] : nullptr,
                      out.offloaded ? &out.h_raw_up_s[e] : nullptr,
                      out.offloaded ? &out.h_raw_up_pts[e] : nullptr) &&
           repack_one(ep + ".down_proj", H, moe_ffn, out.dn_b_bytes, dn_s_raw, out.dn_s_bytes,
                      out.dn_s_base,
                      out.down_b ? out.down_b + e_sz * out.dn_b_bytes : nullptr,
                      out.down_s ? out.down_s + e_sz * out.dn_s_bytes : nullptr,
                      out.h_down_b ? out.h_down_b + e_sz * out.dn_b_bytes : nullptr,
                      out.h_down_s ? out.h_down_s + e_sz * out.dn_s_bytes : nullptr,
                      &s2_d[e],
                      out.offloaded ? &out.h_raw_down_b[e] : nullptr,
                      out.offloaded ? &out.h_raw_down_s[e] : nullptr,
                      out.offloaded ? &out.h_raw_down_pts[e] : nullptr);
    }
    cudaFree(sq);
    cudaFree(ss);
    if (db) cudaFree(db);
    if (ds) cudaFree(ds);
    if (ds_raw) cudaFree(ds_raw);
    if (!ok) {
      out.free_all();
      return false;
    }
    if (cudaMemcpyAsync(out.gate_s2, s2_g.data(), size_t(E) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(out.up_s2, s2_u.data(), size_t(E) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(out.down_s2, s2_d.data(), size_t(E) * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "CUDA error uploading MoE scale_2 vectors for " + layer_pfx);
      return false;
    }
    if (out.offloaded) {
      *offloaded_bytes += total_slab;
      *max_stage_b = std::max(*max_stage_b, max_q);
      *max_stage_s = std::max(*max_stage_s, max_s_store);
    } else {
      *resident_bytes += total_slab;
    }
    return true;
  }

  // BF16 MoE expert slabs.
  out.gu_bf16_bytes = uint64_t(moe_ffn) * H * sizeof(__nv_bfloat16);
  out.dn_bf16_bytes = uint64_t(H) * moe_ffn * sizeof(__nv_bfloat16);
  uint64_t total_slab = uint64_t(E) * (2ULL * out.gu_bf16_bytes + out.dn_bf16_bytes);
  size_t cur_free = 0, cur_total = 0;
  bool auto_offload = false;
  if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
    if (cur_free < total_slab + reserve_bytes) auto_offload = true;
  }
  out.offloaded = force_offload || auto_offload;

  if (out.offloaded) {
    if (cudaMallocHost(&out.h_gate_bf16, uint64_t(E) * out.gu_bf16_bytes) != cudaSuccess ||
        cudaMallocHost(&out.h_up_bf16, uint64_t(E) * out.gu_bf16_bytes) != cudaSuccess ||
        cudaMallocHost(&out.h_down_bf16, uint64_t(E) * out.dn_bf16_bytes) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating pinned host BF16 MoE slabs for " + layer_pfx);
      return false;
    }
  } else {
    if (cudaMalloc(&out.gate_bf16, uint64_t(E) * out.gu_bf16_bytes) != cudaSuccess ||
        cudaMalloc(&out.up_bf16, uint64_t(E) * out.gu_bf16_bytes) != cudaSuccess ||
        cudaMalloc(&out.down_bf16, uint64_t(E) * out.dn_bf16_bytes) != cudaSuccess) {
      out.free_all();
      set_err(err_buf, err_cap, "OOM allocating GPU BF16 MoE slabs for " + layer_pfx);
      return false;
    }
  }
  std::string err;
  auto copy_bf16 = [&](const std::string& name, uint64_t bytes, __nv_bfloat16* d_dst, __nv_bfloat16* h_dst) -> bool {
    const uint8_t* raw = ar.require_tensor(name, bytes, &err);
    if (!raw) {
      set_err(err_buf, err_cap, "missing BF16 MoE tensor " + name + ": " + err);
      return false;
    }
    if (out.offloaded) {
      std::memcpy(h_dst, raw, bytes);
    } else if (cudaMemcpyAsync(d_dst, raw, bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
      set_err(err_buf, err_cap, "CUDA H2D failed for BF16 MoE tensor " + name);
      return false;
    }
    return true;
  };
  bool ok = true;
  for (int e = 0; e < E && ok; ++e) {
    std::string ep = layer_pfx + ".mlp.experts." + std::to_string(e);
    size_t gu_off = static_cast<size_t>(e) * (size_t(moe_ffn) * H);
    size_t dn_off = static_cast<size_t>(e) * (size_t(H) * moe_ffn);
    ok = copy_bf16(ep + ".gate_proj.weight", out.gu_bf16_bytes, out.gate_bf16 ? out.gate_bf16 + gu_off : nullptr, out.h_gate_bf16 ? out.h_gate_bf16 + gu_off : nullptr) &&
         copy_bf16(ep + ".up_proj.weight", out.gu_bf16_bytes, out.up_bf16 ? out.up_bf16 + gu_off : nullptr, out.h_up_bf16 ? out.h_up_bf16 + gu_off : nullptr) &&
         copy_bf16(ep + ".down_proj.weight", out.dn_bf16_bytes, out.down_bf16 ? out.down_bf16 + dn_off : nullptr, out.h_down_bf16 ? out.h_down_bf16 + dn_off : nullptr);
  }
  if (!ok || (!out.offloaded && cudaStreamSynchronize(st) != cudaSuccess)) {
    out.free_all();
    return false;
  }
  if (out.offloaded) {
    *offloaded_bytes += total_slab;
    *max_stage_bf16 = std::max(*max_stage_bf16, std::max(out.gu_bf16_bytes, out.dn_bf16_bytes));
  } else {
    *resident_bytes += total_slab;
  }
  return true;
}

int32_t sample_logits_host(
    std::vector<float>& logits,
    const SmiddySampleParams& sp,
    std::mt19937_64& rng) {
  int V = static_cast<int>(logits.size());
  float inv_t = 1.0f / sp.temperature;
  for (int i = 0; i < V; ++i) logits[i] *= inv_t;

  int k = (sp.top_k > 0) ? std::min(std::min(sp.top_k, 64), V) : std::min(256, V);
  std::vector<int> idx(V);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return logits[a] > logits[b]; });

  float max_l = logits[idx[0]];
  std::vector<double> probs(k);
  double sum = 0.0;
  for (int i = 0; i < k; ++i) {
    double p = std::exp(static_cast<double>(logits[idx[i]] - max_l));
    probs[i] = p;
    sum += p;
  }
  double inv_s = (sum > 0.0) ? (1.0 / sum) : 0.0;
  for (int i = 0; i < k; ++i) probs[i] *= inv_s;

  int keep = k;
  if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
    double cum = 0.0;
    for (int i = 0; i < k; ++i) {
      cum += probs[i];
      if (cum >= static_cast<double>(sp.top_p)) {
        keep = i + 1;
        break;
      }
    }
  }
  double keep_sum = 0.0;
  for (int i = 0; i < keep; ++i) keep_sum += probs[i];
  std::uniform_real_distribution<double> dist(0.0, keep_sum);
  double r = dist(rng);
  double acc = 0.0;
  for (int i = 0; i < keep; ++i) {
    acc += probs[i];
    if (acc >= r) return idx[i];
  }
  return idx[keep - 1];
}

}  // namespace

struct GenericEngine::Impl {
  WeightArchive archive;
  ModelConfig mc;
  SmiddyEngineConfig cfg{};
  cudaStream_t stream = nullptr;

  bool use_geglu = false;
  bool use_i8_kv = false;
  bool dense_async_dma = false;
  bool cpu_offload_gemv = false;
  bool cpu_offload_moe = false;
  bool use_tied_i8_lm_head = false;
  bool in_graph_capture = false;
  std::unique_ptr<cpu::CpuThreadPool> cpu_pool;
  uint16_t* h_cpu_in = nullptr;
  uint16_t* h_cpu_out = nullptr;
  std::vector<float> cpu_x_f32;
  std::vector<float> cpu_mid_f32;
  std::vector<float> cpu_y_f32;
  std::vector<cpu::MoeCpuExpertDesc> cpu_moe_descs;
  __nv_bfloat16* embed_tokens = nullptr;
  const __nv_bfloat16* h_embed_mmap = nullptr;
  const float* h_embed_mmap_f32 = nullptr;
  __nv_bfloat16* h_embed_pin = nullptr;
  int8_t* lm_head_i8 = nullptr;
  float* lm_head_i8_scale = nullptr;
  LinearProj lm_head_proj;
  bool has_untied_head = false;
  __nv_bfloat16* final_norm = nullptr;
  std::vector<LayerWeights> layers;

  // Persistent M=1 greedy decode CUDA graph state.
  cudaGraphExec_t decode_graph = nullptr;
  cudaGraphExec_t res_prefix_graph = nullptr;
  int first_offload_layer = 0;
  bool use_full_decode_graph = false;
  bool use_prefix_decode_graph = false;
  bool decode_warmed_up = false;
  int32_t* h_decode_meta_pin = nullptr;  // [tok_id, pos]

  // Reusable device staging buffers for offloaded projections (d_stage_b/s alias slot 0).
  uint8_t* d_stage_b = nullptr;
  uint8_t* d_stage_s = nullptr;
  uint8_t* d_lin_b[2] = {nullptr, nullptr};
  uint8_t* d_lin_s[2] = {nullptr, nullptr};
  __nv_bfloat16* d_stage_bf16 = nullptr;

  // Double-buffered async DMA stream & staging slots for offloaded NVFP4 MoE experts.
  cudaStream_t dma_stream = nullptr;
  cudaEvent_t dma_ready_ev[2] = {nullptr, nullptr};
  cudaEvent_t dma_done_ev[2] = {nullptr, nullptr};
  uint8_t* d_exp_packed[2] = {nullptr, nullptr};
  uint8_t* d_exp_b[2][3] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
  uint8_t* d_exp_s[2][3] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};

  // Hot-Expert LRU GPU cache for offloaded fused NVFP4 MoE layers.
  uint8_t* d_exp_cache = nullptr;
  size_t exp_cache_stride = 0;
  int exp_cache_slots = 0;
  std::vector<int32_t> exp_to_slot;
  std::vector<int32_t> slot_layer;
  std::vector<int32_t> slot_exp;
  std::vector<uint64_t> slot_last_use;
  std::vector<int32_t> lru_use_slot;
  std::vector<uint8_t> lru_need_dma;
  std::vector<uint8_t> lru_slot_pin;
  uint64_t lru_clock = 0;
  uint64_t lru_hits = 0;
  uint64_t lru_misses = 0;
  cudaEvent_t cache_evict_ev = nullptr;
  std::vector<cudaEvent_t> exp_dma_ev;

  // Scratch buffers sized for kChunkM
  static constexpr int kChunkM = 256;
  static constexpr int kMaxVerifyM = 9;
  __nv_bfloat16* x = nullptr;
  __nv_bfloat16* h = nullptr;
  __nv_bfloat16* qkv_buf = nullptr;
  __nv_bfloat16* q_buf = nullptr;
  __nv_bfloat16* q_rope = nullptr;
  __nv_bfloat16* k_buf = nullptr;
  __nv_bfloat16* v_buf = nullptr;
  __nv_bfloat16* attn_out = nullptr;
  __nv_bfloat16* o_out = nullptr;
  __nv_bfloat16* gate_buf = nullptr;
  __nv_bfloat16* up_buf = nullptr;
  __nv_bfloat16* mid_buf = nullptr;
  __nv_bfloat16* mlp_out = nullptr;
  __nv_bfloat16* logits_bf16 = nullptr;
  __nv_bfloat16* logits_bf16_batch = nullptr;
  float* logits_f32 = nullptr;
  int32_t* d_toks = nullptr;
  int32_t* d_argmax = nullptr;
  int32_t* d_argmax_batch = nullptr;
  std::vector<float> h_logits;
  Gemma4Assistant asst;

  // MoE scratch buffers (allocated only when mc.num_experts > 0).
  int max_E = 0;
  int max_top_k = 0;
  __nv_bfloat16* router_logits_bf16 = nullptr;
  int32_t* d_topk_ids = nullptr;
  float* d_topk_weights = nullptr;
  int32_t* d_exp_row_ids = nullptr;
  float* d_exp_weights = nullptr;
  __nv_bfloat16* exp_in_buf = nullptr;
  __nv_bfloat16* exp_out_buf = nullptr;
  int32_t* h_topk_ids_pin = nullptr;
  float* h_topk_weights_pin = nullptr;
  std::vector<int32_t> h_topk_ids;
  std::vector<float> h_topk_weights;

  int max_q_dim = 0;
  int max_kv_dim = 0;
  int max_ffn = 0;

  ~Impl() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    if (decode_graph) { cudaGraphExecDestroy(decode_graph); decode_graph = nullptr; }
    if (res_prefix_graph) { cudaGraphExecDestroy(res_prefix_graph); res_prefix_graph = nullptr; }
    if (lru_hits + lru_misses > 0) {
      std::fprintf(stderr, "[smiddy] MoE LRU cache stats: hits=%llu misses=%llu (hit_rate=%.1f%%, slots=%d)\n",
                   static_cast<unsigned long long>(lru_hits),
                   static_cast<unsigned long long>(lru_misses),
                   100.0 * static_cast<double>(lru_hits) / static_cast<double>(lru_hits + lru_misses),
                   exp_cache_slots);
    }
    f(d_exp_cache);
    if (cache_evict_ev) { cudaEventDestroy(cache_evict_ev); cache_evict_ev = nullptr; }
    for (auto ev : exp_dma_ev) { if (ev) cudaEventDestroy(ev); }
    exp_dma_ev.clear();
    if (h_embed_pin) { cudaFreeHost(h_embed_pin); h_embed_pin = nullptr; }
    if (h_cpu_in) { cudaFreeHost(h_cpu_in); h_cpu_in = nullptr; }
    if (h_cpu_out) { cudaFreeHost(h_cpu_out); h_cpu_out = nullptr; }
    if (h_decode_meta_pin) { cudaFreeHost(h_decode_meta_pin); h_decode_meta_pin = nullptr; }
    f(embed_tokens);
    f(lm_head_i8);
    f(lm_head_i8_scale);
    lm_head_proj.free_all();
    asst.free_all();
    f(final_norm);
    for (auto& L : layers) L.free_all();
    f(d_lin_b[0]); f(d_lin_b[1]); f(d_lin_s[0]); f(d_lin_s[1]);
    d_stage_b = nullptr; d_stage_s = nullptr;
    f(d_stage_bf16);
    for (int s = 0; s < 2; ++s) {
      f(d_exp_packed[s]);
      for (int k = 0; k < 3; ++k) {
        f(d_exp_b[s][k]);
        f(d_exp_s[s][k]);
      }
      if (dma_ready_ev[s]) cudaEventDestroy(dma_ready_ev[s]);
      if (dma_done_ev[s]) cudaEventDestroy(dma_done_ev[s]);
    }
    if (dma_stream) cudaStreamDestroy(dma_stream);
    if (h_topk_ids_pin) cudaFreeHost(h_topk_ids_pin);
    if (h_topk_weights_pin) cudaFreeHost(h_topk_weights_pin);
    f(x); f(h); f(qkv_buf); f(q_buf); f(q_rope); f(k_buf); f(v_buf);
    f(attn_out); f(o_out); f(gate_buf); f(up_buf); f(mid_buf); f(mlp_out);
    f(logits_bf16); f(logits_bf16_batch); f(logits_f32); f(d_toks); f(d_argmax); f(d_argmax_batch);
    f(router_logits_bf16); f(d_topk_ids); f(d_topk_weights);
    f(d_exp_row_ids); f(d_exp_weights); f(exp_in_buf); f(exp_out_buf);
    if (stream) cudaStreamDestroy(stream);
  }

  cudaError_t run_expert_proj(
      const MoEBlock& moe,
      int e,
      int kind,  // 0=gate, 1=up, 2=down, 3=fused gate_up
      const __nv_bfloat16* in,
      __nv_bfloat16* out,
      int M) {
    int N = (kind == 2) ? moe.H : (kind == 3 ? 2 * moe.moe_ffn : moe.moe_ffn);
    int K = (kind == 2) ? moe.moe_ffn : moe.H;
    size_t e_sz = static_cast<size_t>(e);
    if (moe.is_nvfp4) {
      uint64_t qb = (kind == 2) ? moe.dn_b_bytes : moe.gu_b_bytes;
      uint64_t sb = (kind == 2) ? moe.dn_s_bytes : moe.gu_s_bytes;
      const float* w_pts = (kind == 3 ? moe.gate_up_s2 : ((kind == 0) ? moe.gate_s2 : (kind == 1) ? moe.up_s2 : moe.down_s2)) + e_sz;
      const uint8_t* b_ptr = nullptr;
      const uint8_t* s_ptr = nullptr;
      if (moe.offloaded) {
        const uint8_t* hb = nullptr;
        const uint8_t* hs = nullptr;
        if (moe.fused_gate_up) {
          const uint8_t* rec = moe.h_exp_packed + e_sz * moe.exp_packed_stride;
          hb = rec + ((kind == 2) ? moe.off_dn_b : moe.off_gu_b);
          hs = rec + ((kind == 2) ? moe.off_dn_s : moe.off_gu_s);
        } else {
          hb = ((kind == 0) ? moe.h_gate_b : (kind == 1) ? moe.h_up_b : moe.h_down_b) + e_sz * qb;
          hs = ((kind == 0) ? moe.h_gate_s : (kind == 1) ? moe.h_up_s : moe.h_down_s) + e_sz * sb;
        }
        cudaError_t ce = cudaMemcpyAsync(d_stage_b, hb, qb, cudaMemcpyHostToDevice, stream);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_stage_s, hs, sb, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) return ce;
        b_ptr = d_stage_b;
        s_ptr = d_stage_s;
      } else {
        b_ptr = (kind == 3 ? moe.gate_up_b : ((kind == 0) ? moe.gate_b : (kind == 1) ? moe.up_b : moe.down_b)) + e_sz * qb;
        s_ptr = (kind == 3 ? moe.gate_up_s : ((kind == 0) ? moe.gate_s : (kind == 1) ? moe.up_s : moe.down_s)) + e_sz * sb;
      }
      return cuda::marlin_w4a16_linear(
          in, reinterpret_cast<const uint4*>(b_ptr), reinterpret_cast<const uint4*>(s_ptr),
          w_pts, false, out, M, N, K, stream,
          (kind == 3) ? moe.gu_s_base : ((kind == 0) ? moe.g_s_base : (kind == 1) ? moe.u_s_base : moe.dn_s_base));
    }
    uint64_t bytes = (kind == 2) ? moe.dn_bf16_bytes : moe.gu_bf16_bytes;
    size_t elem_off = e_sz * (static_cast<size_t>(N) * K);
    const __nv_bfloat16* w_ptr = nullptr;
    if (moe.offloaded) {
      const __nv_bfloat16* hw = ((kind == 0) ? moe.h_gate_bf16 : (kind == 1) ? moe.h_up_bf16 : moe.h_down_bf16) + elem_off;
      cudaError_t ce = cudaMemcpyAsync(d_stage_bf16, hw, bytes, cudaMemcpyHostToDevice, stream);
      if (ce != cudaSuccess) return ce;
      w_ptr = d_stage_bf16;
    } else {
      w_ptr = ((kind == 0) ? moe.gate_bf16 : (kind == 1) ? moe.up_bf16 : moe.down_bf16) + elem_off;
    }
    return cuda::generic_bf16_linear(in, w_ptr, out, M, N, K, stream);
  }

  cudaError_t run_linear(const LinearProj& proj, const __nv_bfloat16* in, __nv_bfloat16* out, int M) {
    cudaError_t ce = cudaSuccess;
    if (proj.is_nvfp4 && proj.offloaded && M >= 1 && M <= kMaxVerifyM && !in_graph_capture &&
        cpu_offload_gemv && cpu_pool != nullptr && proj.h_raw_parts > 0 && h_cpu_in != nullptr && h_cpu_out != nullptr) {
      ce = cudaMemcpyAsync(h_cpu_in, in, static_cast<size_t>(M) * proj.K * 2, cudaMemcpyDeviceToHost, stream);
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
      if (ce != cudaSuccess) return ce;
      cpu::bf16_to_f32(h_cpu_in, cpu_x_f32.data(), M * proj.K);
      int n_off = 0;
      for (int part = 0; part < proj.h_raw_parts; ++part) {
        if (M == 1) {
          cpu::nvfp4_gemv_f32(
              *cpu_pool, cpu_x_f32.data(),
              proj.h_raw_b[part], proj.h_raw_s[part], proj.h_raw_pts[part],
              cpu_y_f32.data() + n_off, proj.h_raw_n[part], proj.K);
        } else {
          std::vector<float> tmp_part(static_cast<size_t>(M) * proj.h_raw_n[part]);
          cpu::nvfp4_gemv_batch_f32(
              *cpu_pool, cpu_x_f32.data(), M,
              proj.h_raw_b[part], proj.h_raw_s[part], proj.h_raw_pts[part],
              tmp_part.data(), proj.h_raw_n[part], proj.K);
          for (int m = 0; m < M; ++m) {
            std::memcpy(cpu_y_f32.data() + static_cast<size_t>(m) * proj.N + n_off,
                        tmp_part.data() + static_cast<size_t>(m) * proj.h_raw_n[part],
                        static_cast<size_t>(proj.h_raw_n[part]) * sizeof(float));
          }
        }
        n_off += proj.h_raw_n[part];
      }
      cpu::f32_to_bf16(cpu_y_f32.data(), h_cpu_out, M * proj.N);
      ce = cudaMemcpyAsync(out, h_cpu_out, static_cast<size_t>(M) * proj.N * 2, cudaMemcpyHostToDevice, stream);
      if (ce == cudaSuccess && proj.bias != nullptr) {
        ce = cuda::generic_add_bias_bf16(out, proj.bias, M, proj.N, stream);
      }
      return ce;
    }
    if (proj.is_nvfp4) {
      const uint8_t* b_ptr = proj.b;
      const uint8_t* s_ptr = proj.s;
      if (proj.offloaded) {
        ce = cudaMemcpyAsync(d_stage_b, proj.h_b, proj.b_bytes, cudaMemcpyHostToDevice, stream);
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(d_stage_s, proj.h_s, proj.s_bytes, cudaMemcpyHostToDevice, stream);
        }
        if (ce != cudaSuccess) return ce;
        b_ptr = d_stage_b;
        s_ptr = d_stage_s;
      }
      ce = cuda::marlin_w4a16_linear(
          in,
          reinterpret_cast<const uint4*>(b_ptr),
          reinterpret_cast<const uint4*>(s_ptr),
          proj.w_pts,
          false,
          out,
          M,
          proj.N,
          proj.K,
          stream,
          proj.s_base);
    } else {
      const __nv_bfloat16* w_ptr = proj.w_bf16;
      if (proj.offloaded) {
        ce = cudaMemcpyAsync(d_stage_bf16, proj.h_bf16, proj.bf16_bytes, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) return ce;
        w_ptr = d_stage_bf16;
      }
      ce = cuda::generic_bf16_linear(in, w_ptr, out, M, proj.N, proj.K, stream);
    }
    if (ce == cudaSuccess && proj.bias != nullptr) {
      ce = cuda::generic_add_bias_bf16(out, proj.bias, M, proj.N, stream);
    }
    return ce;
  }

  cudaError_t gather_embed_host(const int32_t* host_toks, int M) {
    const int H = mc.hidden_size;
    const float sc = mc.embed_scale;
    const bool apply_scale = (sc != 1.0f);
    for (int m = 0; m < M; ++m) {
      int tid = host_toks[m];
      if (tid < 0 || tid >= mc.vocab_size) tid = 0;
      __nv_bfloat16* dst = h_embed_pin + static_cast<size_t>(m) * H;
      if (h_embed_mmap != nullptr) {
        const __nv_bfloat16* src = h_embed_mmap + static_cast<size_t>(tid) * H;
        if (!apply_scale) {
          std::memcpy(dst, src, static_cast<size_t>(H) * sizeof(__nv_bfloat16));
        } else {
          for (int i = 0; i < H; ++i) dst[i] = __float2bfloat16_rn(__bfloat162float(src[i]) * sc);
        }
      } else {
        const float* src = h_embed_mmap_f32 + static_cast<size_t>(tid) * H;
        for (int i = 0; i < H; ++i) dst[i] = __float2bfloat16_rn(src[i] * sc);
      }
    }
    return cudaMemcpyAsync(x, h_embed_pin, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16),
                           cudaMemcpyHostToDevice, stream);
  }

  cudaError_t run_embed_if_gpu(int M) {
    if (embed_tokens == nullptr) return cudaSuccess;
    return cuda::generic_embed_bf16(embed_tokens, d_toks, x, M, mc.vocab_size, mc.hidden_size, mc.embed_scale, stream);
  }

  cudaError_t prefetch_dense_nvfp4(const LinearProj& p, int slot) {
    cudaError_t ce = cudaStreamWaitEvent(dma_stream, dma_done_ev[slot], 0);
    if (ce == cudaSuccess) {
      ce = cudaMemcpyAsync(d_lin_b[slot], p.h_b, p.b_bytes, cudaMemcpyHostToDevice, dma_stream);
    }
    if (ce == cudaSuccess) {
      ce = cudaMemcpyAsync(d_lin_s[slot], p.h_s, p.s_bytes, cudaMemcpyHostToDevice, dma_stream);
    }
    if (ce == cudaSuccess) {
      ce = cudaEventRecord(dma_ready_ev[slot], dma_stream);
    }
    return ce;
  }

  cudaError_t run_prefetched_nvfp4(const LinearProj& p, int slot, const __nv_bfloat16* in, __nv_bfloat16* out) {
    cudaError_t ce = cudaStreamWaitEvent(stream, dma_ready_ev[slot], 0);
    if (ce == cudaSuccess) {
      ce = cuda::marlin_w4a16_linear(
          in,
          reinterpret_cast<const uint4*>(d_lin_b[slot]),
          reinterpret_cast<const uint4*>(d_lin_s[slot]),
          p.w_pts, false, out, 1, p.N, p.K, stream, p.s_base);
    }
    if (ce == cudaSuccess) {
      ce = cudaEventRecord(dma_done_ev[slot], stream);
    }
    if (ce == cudaSuccess && p.bias != nullptr) {
      ce = cuda::generic_add_bias_bf16(out, p.bias, 1, p.N, stream);
    }
    return ce;
  }

  const LinearProj* first_offloaded_dense_nvfp4(int li) const {
    if (li < 0 || li >= mc.num_layers) return nullptr;
    const auto& L = layers[li];
    if (L.moe.enabled) return nullptr;
    if (L.has_fused_gate_up) {
      if (L.gate_up_proj.offloaded && L.gate_up_proj.is_nvfp4) return &L.gate_up_proj;
      if (L.down_proj.offloaded && L.down_proj.is_nvfp4) return &L.down_proj;
    } else {
      if (L.gate_proj.offloaded && L.gate_proj.is_nvfp4) return &L.gate_proj;
      if (L.up_proj.offloaded && L.up_proj.is_nvfp4) return &L.up_proj;
      if (L.down_proj.offloaded && L.down_proj.is_nvfp4) return &L.down_proj;
    }
    return nullptr;
  }

  cudaError_t run_layers(int li_begin, int li_end, int M, int start_pos, const int32_t* d_pos_opt) {
    cudaError_t ce = cudaSuccess;
    const bool use_dp =
        (M == 1 && dense_async_dma && d_lin_b[1] != nullptr && d_lin_s[1] != nullptr &&
         dma_stream != nullptr && d_pos_opt == nullptr);
    const LinearProj* pf_proj = nullptr;
    int pf_slot = 0;
    if (use_dp) {
      int first_pf_li = li_begin;
      while (first_pf_li < li_end && !layers[first_pf_li].moe.enabled &&
             first_offloaded_dense_nvfp4(first_pf_li) == nullptr) {
        ++first_pf_li;
      }
      const LinearProj* p0 = (first_pf_li < li_end) ? first_offloaded_dense_nvfp4(first_pf_li) : nullptr;
      if (p0 != nullptr) {
        ce = prefetch_dense_nvfp4(*p0, 0);
        if (ce != cudaSuccess) return ce;
        pf_proj = p0;
        pf_slot = 0;
      }
    }
    for (int li = li_begin; li < li_end; ++li) {
      const auto& L = layers[li];
      int q_dim = mc.num_heads * L.head_dim;
      float scale = (mc.attn_scale > 0.0f) ? mc.attn_scale : (1.0f / std::sqrt(static_cast<float>(L.head_dim)));

      ce = cuda::generic_rmsnorm_bf16(x, L.input_ln, nullptr, h, M, mc.hidden_size, mc.norm_eps, stream);
      const __nv_bfloat16* q_in_ptr = q_buf;
      const __nv_bfloat16* k_in_ptr = k_buf;
      const __nv_bfloat16* v_in_ptr = L.k_eq_v ? nullptr : v_buf;
      if (ce == cudaSuccess && L.has_fused_qkv) {
        int kv_dim = L.kv_heads * L.head_dim;
        ce = run_linear(L.qkv_proj, h, qkv_buf, M);
        if (ce == cudaSuccess) {
          if (M == 1) {
            q_in_ptr = qkv_buf;
            k_in_ptr = qkv_buf + q_dim;
            v_in_ptr = qkv_buf + q_dim + kv_dim;
          } else {
            ce = cuda::generic_split_qkv_bf16(qkv_buf, q_buf, k_buf, v_buf, M, q_dim, kv_dim, stream);
          }
        }
      } else {
        if (ce == cudaSuccess) ce = run_linear(L.q_proj, h, q_buf, M);
        if (ce == cudaSuccess) ce = run_linear(L.k_proj, h, k_buf, M);
        if (ce == cudaSuccess && !L.k_eq_v) ce = run_linear(L.v_proj, h, v_buf, M);
      }
      if (ce == cudaSuccess) {
        if (use_i8_kv) {
          ce = cuda::generic_qk_norm_rope_kv_write_i8(
              q_in_ptr, k_in_ptr, v_in_ptr,
              L.q_norm, nullptr, L.k_norm, nullptr, L.inv_freq,
              q_rope, L.k_cache_i8, L.v_cache_i8, L.k_scale, L.v_scale,
              M, mc.num_heads, L.kv_heads, L.head_dim,
              start_pos, L.cache_cap, L.window_size, L.ring_mode,
              mc.use_v_norm, L.k_eq_v, mc.norm_eps, stream, d_pos_opt);
        } else {
          ce = cuda::generic_qk_norm_rope_kv_write(
              q_in_ptr, k_in_ptr, v_in_ptr,
              L.q_norm, nullptr, L.k_norm, nullptr, L.inv_freq,
              q_rope, L.k_cache, L.v_cache,
              M, mc.num_heads, L.kv_heads, L.head_dim,
              start_pos, L.cache_cap, L.window_size, L.ring_mode,
              mc.use_v_norm, L.k_eq_v, mc.norm_eps, stream, d_pos_opt);
        }
      }
      if (ce == cudaSuccess) {
        if (use_i8_kv) {
          ce = cuda::generic_sdpa_i8(
              q_rope, L.k_cache_i8, L.v_cache_i8, L.k_scale, L.v_scale, attn_out,
              M, mc.num_heads, L.kv_heads, L.head_dim,
              start_pos, L.cache_cap, L.window_size, L.ring_mode,
              scale, stream, d_pos_opt);
        } else {
          ce = cuda::generic_sdpa_bf16(
              q_rope, L.k_cache, L.v_cache, attn_out,
              M, mc.num_heads, L.kv_heads, L.head_dim,
              start_pos, L.cache_cap, L.window_size, L.ring_mode,
              scale, stream, d_pos_opt);
        }
      }
      if (ce == cudaSuccess) ce = run_linear(L.o_proj, attn_out, o_out, M);
      if (ce == cudaSuccess && L.post_attn_ln != nullptr) {
        ce = cuda::generic_rmsnorm_bf16(o_out, L.post_attn_ln, nullptr, o_out, M, mc.hidden_size, mc.norm_eps, stream);
      }
      if (ce == cudaSuccess) ce = cuda::generic_residual_add_scale_bf16(x, o_out, x, int64_t(M) * mc.hidden_size, 1.0f, nullptr, stream);

      if (ce == cudaSuccess) ce = cuda::generic_rmsnorm_bf16(x, L.pre_ffn_ln, nullptr, h, M, mc.hidden_size, mc.norm_eps, stream);
      if (ce == cudaSuccess && L.moe.enabled) {
        int E = L.moe.E;
        int tk = L.moe.top_k;
        int n_assign = M * tk;
        ce = cuda::generic_bf16_linear(h, L.moe.router_w, router_logits_bf16, M, E, mc.hidden_size, stream);
        if (ce == cudaSuccess) ce = cuda::generic_moe_router_topk_bf16(router_logits_bf16, d_topk_ids, d_topk_weights, M, E, tk, mc.norm_topk_prob, stream);
        if (M == 1 && L.moe.is_nvfp4 && !L.moe.offloaded && ce == cudaSuccess) {
          // ZERO-SYNC batched device-indexed resident MoE decode fast path!
          if (L.moe.fused_gate_up) {
            ce = cuda::marlin_w4a16_moe_decode(
                h,
                reinterpret_cast<const uint4*>(L.moe.gate_up_b),
                reinterpret_cast<const uint4*>(L.moe.gate_up_s),
                L.moe.gate_up_s2,
                d_topk_ids,
                tk,
                L.moe.gu_b_bytes / 16,
                L.moe.gu_s_bytes / 16,
                false,
                gate_buf,
                2 * L.moe.moe_ffn,
                L.moe.H,
                stream,
                L.moe.gu_s_base);
            if (ce == cudaSuccess) {
              ce = use_geglu
                  ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, tk, L.moe.moe_ffn, stream)
                  : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, tk, L.moe.moe_ffn, stream);
            }
          } else {
            ce = cuda::marlin_w4a16_moe_decode(
                h,
                reinterpret_cast<const uint4*>(L.moe.gate_b),
                reinterpret_cast<const uint4*>(L.moe.gate_s),
                L.moe.gate_s2,
                d_topk_ids,
                tk,
                L.moe.gu_b_bytes / 16,
                L.moe.gu_s_bytes / 16,
                false,
                gate_buf,
                L.moe.moe_ffn,
                L.moe.H,
                stream,
                L.moe.g_s_base);
            if (ce == cudaSuccess) {
              ce = cuda::marlin_w4a16_moe_decode(
                  h,
                  reinterpret_cast<const uint4*>(L.moe.up_b),
                  reinterpret_cast<const uint4*>(L.moe.up_s),
                  L.moe.up_s2,
                  d_topk_ids,
                  tk,
                  L.moe.gu_b_bytes / 16,
                  L.moe.gu_s_bytes / 16,
                  false,
                  up_buf,
                  L.moe.moe_ffn,
                  L.moe.H,
                  stream,
                  L.moe.u_s_base);
            }
            if (ce == cudaSuccess) {
              ce = use_geglu
                  ? cuda::generic_geglu_bf16(gate_buf, up_buf, mid_buf, tk, L.moe.moe_ffn, stream)
                  : cuda::generic_swiglu_bf16(gate_buf, up_buf, mid_buf, tk, L.moe.moe_ffn, stream);
            }
          }
          if (ce == cudaSuccess) {
            ce = cuda::marlin_w4a16_moe_decode(
                mid_buf,
                reinterpret_cast<const uint4*>(L.moe.down_b),
                reinterpret_cast<const uint4*>(L.moe.down_s),
                L.moe.down_s2,
                d_topk_ids,
                tk,
                L.moe.dn_b_bytes / 16,
                L.moe.dn_s_bytes / 16,
                true,
                exp_out_buf,
                L.moe.H,
                L.moe.moe_ffn,
                stream,
                L.moe.dn_s_base);
          }
          if (ce == cudaSuccess) {
            ce = cuda::generic_moe_reduce_weighted_bf16(exp_out_buf, d_topk_weights, mlp_out, tk, mc.hidden_size, stream);
          }
        } else {
          if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_topk_ids_pin, d_topk_ids, size_t(n_assign) * 4, cudaMemcpyDeviceToHost, stream);
          if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_topk_weights_pin, d_topk_weights, size_t(n_assign) * 4, cudaMemcpyDeviceToHost, stream);
          if (M == 1 && ce == cudaSuccess) {
            // Fast zero-alloc single-token decode path with double-buffered async expert DMA.
            ce = cudaStreamSynchronize(stream);
            if (ce == cudaSuccess && L.moe.is_nvfp4 && L.moe.offloaded && !in_graph_capture &&
                cpu_offload_moe && cpu_pool != nullptr && !L.moe.h_raw_gate_b.empty() &&
                h_cpu_in != nullptr && h_cpu_out != nullptr) {
              // Hybrid GPU-LRU + CPU AVX2 NVFP4 MoE miss execution (zero PCIe eviction thrash!).
              const bool has_lru = (dma_stream != nullptr && L.moe.fused_gate_up &&
                                    exp_cache_slots >= tk && !exp_dma_ev.empty());
              const int base_e = li * L.moe.E;
              int action[64];  // 0=gpu_hit, 1=dma_warm_empty, 2=cpu_miss
              bool any_cpu = false;
              bool any_dma_warm = false;
              cpu_moe_descs.clear();
              for (int k = 0; k < tk; ++k) {
                int e_id = h_topk_ids_pin[k];
                if (has_lru) {
                  int s = exp_to_slot[base_e + e_id];
                  if (s >= 0) {
                    slot_last_use[s] = ++lru_clock;
                    lru_use_slot[k] = s;
                    lru_slot_pin[s] = 1;
                    action[k] = 0;
                    ++lru_hits;
                    continue;
                  }
                  int empty_s = -1;
                  for (int sc = 0; sc < exp_cache_slots; ++sc) {
                    if (slot_layer[sc] < 0 && !lru_slot_pin[sc]) { empty_s = sc; break; }
                  }
                  if (empty_s >= 0) {
                    slot_layer[empty_s] = li;
                    slot_exp[empty_s] = e_id;
                    slot_last_use[empty_s] = ++lru_clock;
                    exp_to_slot[base_e + e_id] = empty_s;
                    lru_use_slot[k] = empty_s;
                    lru_slot_pin[empty_s] = 1;
                    action[k] = 1;
                    any_dma_warm = true;
                    ++lru_misses;
                    continue;
                  }
                }
                action[k] = 2;
                any_cpu = true;
                ++lru_misses;
                cpu::MoeCpuExpertDesc d;
                d.gate_b = L.moe.h_raw_gate_b[e_id];
                d.gate_s = L.moe.h_raw_gate_s[e_id];
                d.gate_pts = L.moe.h_raw_gate_pts[e_id];
                d.up_b = L.moe.h_raw_up_b[e_id];
                d.up_s = L.moe.h_raw_up_s[e_id];
                d.up_pts = L.moe.h_raw_up_pts[e_id];
                d.down_b = L.moe.h_raw_down_b[e_id];
                d.down_s = L.moe.h_raw_down_s[e_id];
                d.down_pts = L.moe.h_raw_down_pts[e_id];
                d.router_weight = h_topk_weights_pin[k];
                cpu_moe_descs.push_back(d);
              }
              if (any_cpu) {
                ce = cudaMemcpyAsync(h_cpu_in, h, static_cast<size_t>(mc.hidden_size) * 2, cudaMemcpyDeviceToHost, stream);
                if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
              }
              if (any_dma_warm && ce == cudaSuccess) {
                ce = cudaEventRecord(cache_evict_ev, stream);
                if (ce == cudaSuccess) ce = cudaStreamWaitEvent(dma_stream, cache_evict_ev, 0);
                for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
                  if (action[k] != 1) continue;
                  size_t es = static_cast<size_t>(h_topk_ids_pin[k]);
                  uint8_t* dst = d_exp_cache + static_cast<size_t>(lru_use_slot[k]) * exp_cache_stride;
                  ce = cudaMemcpyAsync(
                      dst,
                      L.moe.h_exp_packed + es * L.moe.exp_packed_stride,
                      L.moe.exp_packed_stride,
                      cudaMemcpyHostToDevice,
                      dma_stream);
                  if (ce == cudaSuccess) ce = cudaEventRecord(exp_dma_ev[k], dma_stream);
                }
              }
              auto run_cached_exp = [&](int k, bool overwrite) -> cudaError_t {
                size_t es = static_cast<size_t>(h_topk_ids_pin[k]);
                const uint8_t* rec = d_exp_cache + static_cast<size_t>(lru_use_slot[k]) * exp_cache_stride;
                cudaError_t re = cuda::marlin_w4a16_linear(
                    h,
                    reinterpret_cast<const uint4*>(rec + L.moe.off_gu_b),
                    reinterpret_cast<const uint4*>(rec + L.moe.off_gu_s),
                    L.moe.gate_up_s2 + es, false, gate_buf, 1, 2 * L.moe.moe_ffn, L.moe.H, stream, L.moe.gu_s_base);
                if (re == cudaSuccess) {
                  re = use_geglu
                      ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, 1, L.moe.moe_ffn, stream)
                      : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, 1, L.moe.moe_ffn, stream);
                }
                if (re == cudaSuccess) {
                  re = cuda::marlin_w4a16_linear(
                      mid_buf,
                      reinterpret_cast<const uint4*>(rec + L.moe.off_dn_b),
                      reinterpret_cast<const uint4*>(rec + L.moe.off_dn_s),
                      L.moe.down_s2 + es, false, exp_out_buf, 1, L.moe.H, L.moe.moe_ffn, stream, L.moe.dn_s_base);
                }
                if (re == cudaSuccess) {
                  re = cuda::generic_weighted_add_bf16(exp_out_buf, h_topk_weights_pin[k], mlp_out, mc.hidden_size, overwrite, stream);
                }
                return re;
              };
              // Queue GPU hits first (overlaps BOTH DMA warms AND CPU miss execution!).
              bool first_accum = true;
              for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
                if (action[k] != 0) continue;
                ce = run_cached_exp(k, first_accum);
                first_accum = false;
              }
              if (any_cpu && ce == cudaSuccess) {
                cpu::bf16_to_f32(h_cpu_in, cpu_x_f32.data(), mc.hidden_size);
                cpu::nvfp4_moe_misses_f32(
                    *cpu_pool, cpu_x_f32.data(), static_cast<int>(cpu_moe_descs.size()),
                    cpu_moe_descs.data(), cpu_mid_f32.data(), cpu_y_f32.data(),
                    L.moe.H, L.moe.moe_ffn, use_geglu);
                cpu::f32_to_bf16(cpu_y_f32.data(), h_cpu_out, mc.hidden_size);
              }
              for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
                if (action[k] != 1) continue;
                ce = cudaStreamWaitEvent(stream, exp_dma_ev[k], 0);
                if (ce == cudaSuccess) ce = run_cached_exp(k, first_accum);
                first_accum = false;
              }
              if (any_cpu && ce == cudaSuccess) {
                if (first_accum) {
                  ce = cudaMemcpyAsync(mlp_out, h_cpu_out, static_cast<size_t>(mc.hidden_size) * 2, cudaMemcpyHostToDevice, stream);
                  first_accum = false;
                } else {
                  ce = cudaMemcpyAsync(exp_out_buf, h_cpu_out, static_cast<size_t>(mc.hidden_size) * 2, cudaMemcpyHostToDevice, stream);
                  if (ce == cudaSuccess) {
                    ce = cuda::generic_weighted_add_bf16(exp_out_buf, 1.0f, mlp_out, mc.hidden_size, false, stream);
                  }
                }
              }
              if (has_lru) {
                for (int k = 0; k < tk; ++k) {
                  if (action[k] == 0 || action[k] == 1) lru_slot_pin[lru_use_slot[k]] = 0;
                }
              }
            } else if (ce == cudaSuccess && L.moe.is_nvfp4 && L.moe.offloaded && dma_stream != nullptr && L.moe.fused_gate_up) {
              if (exp_cache_slots >= tk && !exp_dma_ev.empty()) {
                // Hot-Expert LRU GPU cache: touch all hits first, overlap miss DMAs behind hit compute!
                const int base_e = li * L.moe.E;
                bool any_miss = false;
                for (int k = 0; k < tk; ++k) {
                  int e_id = h_topk_ids_pin[k];
                  int s = exp_to_slot[base_e + e_id];
                  if (s >= 0) {
                    slot_last_use[s] = ++lru_clock;
                    lru_use_slot[k] = s;
                    lru_need_dma[k] = 0;
                    lru_slot_pin[s] = 1;
                    ++lru_hits;
                  } else {
                    lru_use_slot[k] = -1;
                    lru_need_dma[k] = 1;
                    any_miss = true;
                    ++lru_misses;
                  }
                }
                if (any_miss) {
                  for (int k = 0; k < tk; ++k) {
                    if (!lru_need_dma[k]) continue;
                    int victim = -1;
                    uint64_t best_ts = UINT64_MAX;
                    for (int s = 0; s < exp_cache_slots; ++s) {
                      if (lru_slot_pin[s]) continue;
                      if (slot_last_use[s] < best_ts) {
                        best_ts = slot_last_use[s];
                        victim = s;
                      }
                    }
                    int old_l = slot_layer[victim];
                    int old_e = slot_exp[victim];
                    if (old_l >= 0 && old_e >= 0) {
                      exp_to_slot[old_l * L.moe.E + old_e] = -1;
                    }
                    int e_id = h_topk_ids_pin[k];
                    slot_layer[victim] = li;
                    slot_exp[victim] = e_id;
                    slot_last_use[victim] = ++lru_clock;
                    exp_to_slot[base_e + e_id] = victim;
                    lru_use_slot[k] = victim;
                    lru_slot_pin[victim] = 1;
                  }
                  // Ensure all prior GPU reads on `stream` finish before overwriting evicted slots.
                  ce = cudaEventRecord(cache_evict_ev, stream);
                  if (ce == cudaSuccess) ce = cudaStreamWaitEvent(dma_stream, cache_evict_ev, 0);
                  for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
                    if (!lru_need_dma[k]) continue;
                    size_t es = static_cast<size_t>(h_topk_ids_pin[k]);
                    uint8_t* dst = d_exp_cache + static_cast<size_t>(lru_use_slot[k]) * exp_cache_stride;
                    ce = cudaMemcpyAsync(
                        dst,
                        L.moe.h_exp_packed + es * L.moe.exp_packed_stride,
                        L.moe.exp_packed_stride,
                        cudaMemcpyHostToDevice,
                        dma_stream);
                    if (ce == cudaSuccess) ce = cudaEventRecord(exp_dma_ev[k], dma_stream);
                  }
                }
                auto run_cached_exp = [&](int k, bool overwrite) -> cudaError_t {
                  size_t es = static_cast<size_t>(h_topk_ids_pin[k]);
                  const uint8_t* rec = d_exp_cache + static_cast<size_t>(lru_use_slot[k]) * exp_cache_stride;
                  cudaError_t re = cuda::marlin_w4a16_linear(
                      h,
                      reinterpret_cast<const uint4*>(rec + L.moe.off_gu_b),
                      reinterpret_cast<const uint4*>(rec + L.moe.off_gu_s),
                      L.moe.gate_up_s2 + es, false, gate_buf, 1, 2 * L.moe.moe_ffn, L.moe.H, stream, L.moe.gu_s_base);
                  if (re == cudaSuccess) {
                    re = use_geglu
                        ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, 1, L.moe.moe_ffn, stream)
                        : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, 1, L.moe.moe_ffn, stream);
                  }
                  if (re == cudaSuccess) {
                    re = cuda::marlin_w4a16_linear(
                        mid_buf,
                        reinterpret_cast<const uint4*>(rec + L.moe.off_dn_b),
                        reinterpret_cast<const uint4*>(rec + L.moe.off_dn_s),
                        L.moe.down_s2 + es, false, exp_out_buf, 1, L.moe.H, L.moe.moe_ffn, stream, L.moe.dn_s_base);
                  }
                  if (re == cudaSuccess) {
                    re = cuda::generic_weighted_add_bf16(exp_out_buf, h_topk_weights_pin[k], mlp_out, mc.hidden_size, overwrite, stream);
                  }
                  return re;
                };
                // Execute hits first (overlapping miss DMAs behind hit compute!), then misses.
                bool first_accum = true;
                for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
                  if (lru_need_dma[k]) continue;
                  ce = run_cached_exp(k, first_accum);
                  first_accum = false;
                }
                for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
                  if (!lru_need_dma[k]) continue;
                  ce = cudaStreamWaitEvent(stream, exp_dma_ev[k], 0);
                  if (ce == cudaSuccess) ce = run_cached_exp(k, first_accum);
                  first_accum = false;
                }
                for (int k = 0; k < tk; ++k) {
                  lru_slot_pin[lru_use_slot[k]] = 0;
                }
              } else {
                // 1-copy packed per-expert DMA + fused gate_up GEMV!
                auto prefetch_packed = [&](int e_id, int slot) -> cudaError_t {
                  size_t es = static_cast<size_t>(e_id);
                  cudaError_t pe = cudaStreamWaitEvent(dma_stream, dma_done_ev[slot], 0);
                  if (pe == cudaSuccess) {
                    pe = cudaMemcpyAsync(
                        d_exp_packed[slot],
                        L.moe.h_exp_packed + es * L.moe.exp_packed_stride,
                        L.moe.exp_packed_stride,
                        cudaMemcpyHostToDevice,
                        dma_stream);
                  }
                  if (pe == cudaSuccess) pe = cudaEventRecord(dma_ready_ev[slot], dma_stream);
                  return pe;
                };
                ce = prefetch_packed(h_topk_ids_pin[0], 0);
                for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
                  int slot = k & 1;
                  if (k + 1 < tk) {
                    ce = prefetch_packed(h_topk_ids_pin[k + 1], (k + 1) & 1);
                  }
                  if (ce == cudaSuccess) ce = cudaStreamWaitEvent(stream, dma_ready_ev[slot], 0);
                  size_t es = static_cast<size_t>(h_topk_ids_pin[k]);
                  const uint8_t* rec = d_exp_packed[slot];
                  if (ce == cudaSuccess) {
                    ce = cuda::marlin_w4a16_linear(
                        h,
                        reinterpret_cast<const uint4*>(rec + L.moe.off_gu_b),
                        reinterpret_cast<const uint4*>(rec + L.moe.off_gu_s),
                        L.moe.gate_up_s2 + es, false, gate_buf, 1, 2 * L.moe.moe_ffn, L.moe.H, stream, L.moe.gu_s_base);
                  }
                  if (ce == cudaSuccess) {
                    ce = use_geglu
                        ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, 1, L.moe.moe_ffn, stream)
                        : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, 1, L.moe.moe_ffn, stream);
                  }
                  if (ce == cudaSuccess) {
                    ce = cuda::marlin_w4a16_linear(
                        mid_buf,
                        reinterpret_cast<const uint4*>(rec + L.moe.off_dn_b),
                        reinterpret_cast<const uint4*>(rec + L.moe.off_dn_s),
                        L.moe.down_s2 + es, false, exp_out_buf, 1, L.moe.H, L.moe.moe_ffn, stream, L.moe.dn_s_base);
                  }
                  if (ce == cudaSuccess) ce = cudaEventRecord(dma_done_ev[slot], stream);
                  if (ce == cudaSuccess) {
                    ce = cuda::generic_weighted_add_bf16(exp_out_buf, h_topk_weights_pin[k], mlp_out, mc.hidden_size, k == 0, stream);
                  }
                }
              }
            } else if (ce == cudaSuccess && L.moe.is_nvfp4 && L.moe.offloaded && dma_stream != nullptr && d_exp_b[0][0] != nullptr) {
              auto prefetch_exp = [&](int e_id, int slot) -> cudaError_t {
                size_t es = static_cast<size_t>(e_id);
                cudaError_t pe = cudaStreamWaitEvent(dma_stream, dma_done_ev[slot], 0);
                if (pe == cudaSuccess) pe = cudaMemcpyAsync(d_exp_b[slot][0], L.moe.h_gate_b + es * L.moe.gu_b_bytes, L.moe.gu_b_bytes, cudaMemcpyHostToDevice, dma_stream);
                if (pe == cudaSuccess) pe = cudaMemcpyAsync(d_exp_s[slot][0], L.moe.h_gate_s + es * L.moe.gu_s_bytes, L.moe.gu_s_bytes, cudaMemcpyHostToDevice, dma_stream);
                if (pe == cudaSuccess) pe = cudaMemcpyAsync(d_exp_b[slot][1], L.moe.h_up_b + es * L.moe.gu_b_bytes, L.moe.gu_b_bytes, cudaMemcpyHostToDevice, dma_stream);
                if (pe == cudaSuccess) pe = cudaMemcpyAsync(d_exp_s[slot][1], L.moe.h_up_s + es * L.moe.gu_s_bytes, L.moe.gu_s_bytes, cudaMemcpyHostToDevice, dma_stream);
                if (pe == cudaSuccess) pe = cudaMemcpyAsync(d_exp_b[slot][2], L.moe.h_down_b + es * L.moe.dn_b_bytes, L.moe.dn_b_bytes, cudaMemcpyHostToDevice, dma_stream);
                if (pe == cudaSuccess) pe = cudaMemcpyAsync(d_exp_s[slot][2], L.moe.h_down_s + es * L.moe.dn_s_bytes, L.moe.dn_s_bytes, cudaMemcpyHostToDevice, dma_stream);
                if (pe == cudaSuccess) pe = cudaEventRecord(dma_ready_ev[slot], dma_stream);
                return pe;
              };
              ce = prefetch_exp(h_topk_ids_pin[0], 0);
              for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
                int slot = k & 1;
                if (k + 1 < tk) {
                  ce = prefetch_exp(h_topk_ids_pin[k + 1], (k + 1) & 1);
                }
                if (ce == cudaSuccess) ce = cudaStreamWaitEvent(stream, dma_ready_ev[slot], 0);
                size_t es = static_cast<size_t>(h_topk_ids_pin[k]);
                if (ce == cudaSuccess) {
                  ce = cuda::marlin_w4a16_linear(
                      h, reinterpret_cast<const uint4*>(d_exp_b[slot][0]), reinterpret_cast<const uint4*>(d_exp_s[slot][0]),
                      L.moe.gate_s2 + es, false, gate_buf, 1, L.moe.moe_ffn, L.moe.H, stream, L.moe.g_s_base);
                }
                if (ce == cudaSuccess) {
                  ce = cuda::marlin_w4a16_linear(
                      h, reinterpret_cast<const uint4*>(d_exp_b[slot][1]), reinterpret_cast<const uint4*>(d_exp_s[slot][1]),
                      L.moe.up_s2 + es, false, up_buf, 1, L.moe.moe_ffn, L.moe.H, stream, L.moe.u_s_base);
                }
                if (ce == cudaSuccess) {
                  ce = use_geglu
                      ? cuda::generic_geglu_bf16(gate_buf, up_buf, mid_buf, 1, L.moe.moe_ffn, stream)
                      : cuda::generic_swiglu_bf16(gate_buf, up_buf, mid_buf, 1, L.moe.moe_ffn, stream);
                }
                if (ce == cudaSuccess) {
                  ce = cuda::marlin_w4a16_linear(
                      mid_buf, reinterpret_cast<const uint4*>(d_exp_b[slot][2]), reinterpret_cast<const uint4*>(d_exp_s[slot][2]),
                      L.moe.down_s2 + es, false, exp_out_buf, 1, L.moe.H, L.moe.moe_ffn, stream, L.moe.dn_s_base);
                }
                if (ce == cudaSuccess) ce = cudaEventRecord(dma_done_ev[slot], stream);
                if (ce == cudaSuccess) {
                  ce = cuda::generic_weighted_add_bf16(exp_out_buf, h_topk_weights_pin[k], mlp_out, mc.hidden_size, k == 0, stream);
                }
              }
            } else if (ce == cudaSuccess) {
              for (int k = 0; k < tk && ce == cudaSuccess; ++k) {
                int e = h_topk_ids_pin[k];
                if (L.moe.fused_gate_up) {
                  ce = run_expert_proj(L.moe, e, 3, h, gate_buf, 1);
                  if (ce == cudaSuccess) {
                    ce = use_geglu
                        ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, 1, L.moe.moe_ffn, stream)
                        : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, 1, L.moe.moe_ffn, stream);
                  }
                } else {
                  ce = run_expert_proj(L.moe, e, 0, h, gate_buf, 1);
                  if (ce == cudaSuccess) ce = run_expert_proj(L.moe, e, 1, h, up_buf, 1);
                  if (ce == cudaSuccess) {
                    ce = use_geglu
                        ? cuda::generic_geglu_bf16(gate_buf, up_buf, mid_buf, 1, L.moe.moe_ffn, stream)
                        : cuda::generic_swiglu_bf16(gate_buf, up_buf, mid_buf, 1, L.moe.moe_ffn, stream);
                  }
                }
                if (ce == cudaSuccess) ce = run_expert_proj(L.moe, e, 2, mid_buf, exp_out_buf, 1);
                if (ce == cudaSuccess) {
                  ce = cuda::generic_weighted_add_bf16(exp_out_buf, h_topk_weights_pin[k], mlp_out, mc.hidden_size, k == 0, stream);
                }
              }
            }
          } else {
            if (ce == cudaSuccess) ce = cudaMemsetAsync(mlp_out, 0, size_t(M) * mc.hidden_size * sizeof(__nv_bfloat16), stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
            if (ce == cudaSuccess) {
              struct Assign { int32_t e; int32_t m; float w; };
              std::vector<Assign> assigns(n_assign);
              for (int m = 0; m < M; ++m) {
                for (int k = 0; k < tk; ++k) {
                  int idx = m * tk + k;
                  assigns[idx] = {h_topk_ids_pin[idx], m, h_topk_weights_pin[idx]};
                }
              }
              std::sort(assigns.begin(), assigns.end(), [](const Assign& a, const Assign& b) {
                return (a.e != b.e) ? (a.e < b.e) : (a.m < b.m);
              });
              std::vector<int32_t> all_rids(n_assign);
              std::vector<float> all_ws(n_assign);
              for (int i = 0; i < n_assign; ++i) {
                all_rids[i] = assigns[i].m;
                all_ws[i] = assigns[i].w;
              }
              ce = cudaMemcpyAsync(d_exp_row_ids, all_rids.data(), size_t(n_assign) * 4, cudaMemcpyHostToDevice, stream);
              if (ce == cudaSuccess) ce = cudaMemcpyAsync(d_exp_weights, all_ws.data(), size_t(n_assign) * 4, cudaMemcpyHostToDevice, stream);

              int pos = 0;
              while (pos < n_assign && ce == cudaSuccess) {
                int e = assigns[pos].e;
                int end = pos + 1;
                while (end < n_assign && assigns[end].e == e) ++end;
                int n_tok = end - pos;
                const __nv_bfloat16* ein = h;
                if (!(M == 1 && n_tok == 1)) {
                  ce = cuda::generic_gather_rows_bf16(h, d_exp_row_ids + pos, exp_in_buf, n_tok, mc.hidden_size, stream);
                  ein = exp_in_buf;
                }
                if (L.moe.fused_gate_up) {
                  if (ce == cudaSuccess) ce = run_expert_proj(L.moe, e, 3, ein, gate_buf, n_tok);
                  if (ce == cudaSuccess) {
                    ce = use_geglu
                        ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, n_tok, L.moe.moe_ffn, stream)
                        : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, n_tok, L.moe.moe_ffn, stream);
                  }
                } else {
                  if (ce == cudaSuccess) ce = run_expert_proj(L.moe, e, 0, ein, gate_buf, n_tok);
                  if (ce == cudaSuccess) ce = run_expert_proj(L.moe, e, 1, ein, up_buf, n_tok);
                  if (ce == cudaSuccess) {
                    ce = use_geglu
                        ? cuda::generic_geglu_bf16(gate_buf, up_buf, mid_buf, n_tok, L.moe.moe_ffn, stream)
                        : cuda::generic_swiglu_bf16(gate_buf, up_buf, mid_buf, n_tok, L.moe.moe_ffn, stream);
                  }
                }
                if (ce == cudaSuccess) ce = run_expert_proj(L.moe, e, 2, mid_buf, exp_out_buf, n_tok);
                if (ce == cudaSuccess) {
                  ce = cuda::generic_scatter_weighted_add_bf16(
                      exp_out_buf, d_exp_row_ids + pos, d_exp_weights + pos, mlp_out, n_tok, mc.hidden_size, stream);
                }
                pos = end;
              }
            }
          }
        }
      } else if (ce == cudaSuccess) {
        bool cpu_fused_mlp =
            (M >= 1 && M <= kMaxVerifyM && !in_graph_capture && cpu_offload_gemv && cpu_pool != nullptr &&
             h_cpu_in != nullptr && h_cpu_out != nullptr &&
             L.down_proj.offloaded && L.down_proj.is_nvfp4 && L.down_proj.h_raw_parts == 1 &&
             ((L.has_fused_gate_up && L.gate_up_proj.offloaded && L.gate_up_proj.is_nvfp4 && L.gate_up_proj.h_raw_parts == 2) ||
              (!L.has_fused_gate_up && L.gate_proj.offloaded && L.gate_proj.is_nvfp4 && L.gate_proj.h_raw_parts == 1 &&
               L.up_proj.offloaded && L.up_proj.is_nvfp4 && L.up_proj.h_raw_parts == 1)));
        if (cpu_fused_mlp) {
          ce = cudaMemcpyAsync(h_cpu_in, h, static_cast<size_t>(M) * mc.hidden_size * 2, cudaMemcpyDeviceToHost, stream);
          if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
          if (ce == cudaSuccess) {
            cpu::bf16_to_f32(h_cpu_in, cpu_x_f32.data(), M * mc.hidden_size);
            const uint8_t* gb = L.has_fused_gate_up ? L.gate_up_proj.h_raw_b[0] : L.gate_proj.h_raw_b[0];
            const uint8_t* gs = L.has_fused_gate_up ? L.gate_up_proj.h_raw_s[0] : L.gate_proj.h_raw_s[0];
            float gpts = L.has_fused_gate_up ? L.gate_up_proj.h_raw_pts[0] : L.gate_proj.h_raw_pts[0];
            const uint8_t* ub = L.has_fused_gate_up ? L.gate_up_proj.h_raw_b[1] : L.up_proj.h_raw_b[0];
            const uint8_t* us = L.has_fused_gate_up ? L.gate_up_proj.h_raw_s[1] : L.up_proj.h_raw_s[0];
            float upts = L.has_fused_gate_up ? L.gate_up_proj.h_raw_pts[1] : L.up_proj.h_raw_pts[0];
            if (M == 1) {
              cpu::nvfp4_dense_mlp_f32(
                  *cpu_pool, cpu_x_f32.data(),
                  gb, gs, gpts, ub, us, upts,
                  L.down_proj.h_raw_b[0], L.down_proj.h_raw_s[0], L.down_proj.h_raw_pts[0],
                  cpu_mid_f32.data(), cpu_y_f32.data(),
                  mc.hidden_size, mc.ffn_dim, use_geglu);
            } else {
              cpu::nvfp4_dense_mlp_batch_f32(
                  *cpu_pool, cpu_x_f32.data(), M,
                  gb, gs, gpts, ub, us, upts,
                  L.down_proj.h_raw_b[0], L.down_proj.h_raw_s[0], L.down_proj.h_raw_pts[0],
                  cpu_mid_f32.data(), cpu_y_f32.data(),
                  mc.hidden_size, mc.ffn_dim, use_geglu);
            }
            cpu::f32_to_bf16(cpu_y_f32.data(), h_cpu_out, M * mc.hidden_size);
            ce = cudaMemcpyAsync(mlp_out, h_cpu_out, static_cast<size_t>(M) * mc.hidden_size * 2, cudaMemcpyHostToDevice, stream);
          }
        } else if (use_dp && L.has_fused_gate_up) {
          bool gu_off = L.gate_up_proj.offloaded && L.gate_up_proj.is_nvfp4;
          bool dn_off = L.down_proj.offloaded && L.down_proj.is_nvfp4;
          const LinearProj* next_p = nullptr;
          for (int nj = li + 1; nj < li_end; ++nj) {
            if (layers[nj].moe.enabled) break;
            next_p = first_offloaded_dense_nvfp4(nj);
            if (next_p != nullptr) break;
          }
          if (gu_off && pf_proj == &L.gate_up_proj) {
            int gu_slot = pf_slot;
            int dn_slot = gu_slot ^ 1;
            pf_proj = nullptr;
            if (dn_off) {
              ce = prefetch_dense_nvfp4(L.down_proj, dn_slot);
            } else if (next_p != nullptr) {
              ce = prefetch_dense_nvfp4(*next_p, dn_slot);
              if (ce == cudaSuccess) { pf_proj = next_p; pf_slot = dn_slot; }
            }
            if (ce == cudaSuccess) ce = run_prefetched_nvfp4(L.gate_up_proj, gu_slot, h, gate_buf);
            if (ce == cudaSuccess) {
              ce = use_geglu
                  ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, M, mc.ffn_dim, stream)
                  : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, M, mc.ffn_dim, stream);
            }
            if (dn_off) {
              if (ce == cudaSuccess && next_p != nullptr) {
                ce = prefetch_dense_nvfp4(*next_p, gu_slot);
                if (ce == cudaSuccess) { pf_proj = next_p; pf_slot = gu_slot; }
              }
              if (ce == cudaSuccess) ce = run_prefetched_nvfp4(L.down_proj, dn_slot, mid_buf, mlp_out);
            } else if (ce == cudaSuccess) {
              ce = run_linear(L.down_proj, mid_buf, mlp_out, M);
            }
          } else if (!gu_off && dn_off && pf_proj == &L.down_proj) {
            int dn_slot = pf_slot;
            int next_slot = dn_slot ^ 1;
            pf_proj = nullptr;
            ce = run_linear(L.gate_up_proj, h, gate_buf, M);
            if (ce == cudaSuccess) {
              ce = use_geglu
                  ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, M, mc.ffn_dim, stream)
                  : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, M, mc.ffn_dim, stream);
            }
            if (ce == cudaSuccess && next_p != nullptr) {
              ce = prefetch_dense_nvfp4(*next_p, next_slot);
              if (ce == cudaSuccess) { pf_proj = next_p; pf_slot = next_slot; }
            }
            if (ce == cudaSuccess) ce = run_prefetched_nvfp4(L.down_proj, dn_slot, mid_buf, mlp_out);
          } else {
            ce = run_linear(L.gate_up_proj, h, gate_buf, M);
            if (ce == cudaSuccess) {
              ce = use_geglu
                  ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, M, mc.ffn_dim, stream)
                  : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, M, mc.ffn_dim, stream);
            }
            if (ce == cudaSuccess) ce = run_linear(L.down_proj, mid_buf, mlp_out, M);
          }
        } else {
          if (L.has_fused_gate_up) {
            ce = run_linear(L.gate_up_proj, h, gate_buf, M);
            if (ce == cudaSuccess) {
              ce = use_geglu
                  ? cuda::generic_geglu_concat_bf16(gate_buf, mid_buf, M, mc.ffn_dim, stream)
                  : cuda::generic_swiglu_concat_bf16(gate_buf, mid_buf, M, mc.ffn_dim, stream);
            }
          } else {
            ce = run_linear(L.gate_proj, h, gate_buf, M);
            if (ce == cudaSuccess) ce = run_linear(L.up_proj, h, up_buf, M);
            if (ce == cudaSuccess) {
              ce = use_geglu
                  ? cuda::generic_geglu_bf16(gate_buf, up_buf, mid_buf, M, mc.ffn_dim, stream)
                  : cuda::generic_swiglu_bf16(gate_buf, up_buf, mid_buf, M, mc.ffn_dim, stream);
            }
          }
          if (ce == cudaSuccess) ce = run_linear(L.down_proj, mid_buf, mlp_out, M);
        }
      }
      if (ce == cudaSuccess && L.post_ffn_ln != nullptr) {
        ce = cuda::generic_rmsnorm_bf16(mlp_out, L.post_ffn_ln, nullptr, mlp_out, M, mc.hidden_size, mc.norm_eps, stream);
      }
      if (ce == cudaSuccess) ce = cuda::generic_residual_add_scale_bf16(x, mlp_out, x, int64_t(M) * mc.hidden_size, 1.0f, L.layer_scalar, stream);
      if (ce != cudaSuccess) return ce;
    }
    return cudaSuccess;
  }

  cudaError_t run_head(int M, bool greedy_fast) {
    const __nv_bfloat16* last_x = x + size_t(M - 1) * mc.hidden_size;
    cudaError_t ce = cuda::generic_rmsnorm_bf16(last_x, final_norm, nullptr, h, 1, mc.hidden_size, mc.norm_eps, stream);
    if (ce == cudaSuccess) {
      if (has_untied_head) {
        ce = run_linear(lm_head_proj, h, logits_bf16, 1);
      } else if (lm_head_i8 != nullptr) {
        ce = cuda::generic_i8_gemv_bf16(h, lm_head_i8, lm_head_i8_scale, logits_bf16, 1, mc.vocab_size, mc.hidden_size, stream);
      } else {
        ce = cuda::generic_bf16_linear(h, embed_tokens, logits_bf16, 1, mc.vocab_size, mc.hidden_size, stream);
      }
    }
    if (ce == cudaSuccess && greedy_fast && mc.logit_softcap <= 0.0f) {
      return cuda::generic_argmax_bf16(logits_bf16, mc.vocab_size, d_argmax, stream);
    }
    if (ce == cudaSuccess) {
      ce = cuda::generic_bf16_to_f32(logits_bf16, logits_f32, mc.vocab_size, stream);
    }
    if (ce == cudaSuccess && mc.logit_softcap > 0.0f) {
      ce = cuda::generic_logit_softcap_f32(logits_f32, mc.vocab_size, mc.logit_softcap, stream);
    }
    if (ce == cudaSuccess) {
      ce = cuda::generic_argmax_f32(logits_f32, mc.vocab_size, d_argmax, stream);
    }
    return ce;
  }

  cudaError_t run_head_batch(int M, int32_t* h_preds_out) {
    // Runs final_norm for all M rows into `h` (reused as Gemma4Assistant last_hidden_state!),
    // computes [M, V] logits in ONE pass, and argmaxes each row (softcap is monotonic).
    cudaError_t ce = cuda::generic_rmsnorm_bf16(x, final_norm, nullptr, h, M, mc.hidden_size, mc.norm_eps, stream);
    if (ce == cudaSuccess) {
      if (has_untied_head) {
        ce = run_linear(lm_head_proj, h, logits_bf16_batch, M);
      } else if (lm_head_i8 != nullptr) {
        ce = cuda::generic_i8_gemv_bf16(h, lm_head_i8, lm_head_i8_scale, logits_bf16_batch, M, mc.vocab_size, mc.hidden_size, stream);
      } else {
        ce = cuda::generic_bf16_linear(h, embed_tokens, logits_bf16_batch, M, mc.vocab_size, mc.hidden_size, stream);
      }
    }
    for (int m = 0; m < M && ce == cudaSuccess; ++m) {
      ce = cuda::generic_argmax_bf16(logits_bf16_batch + static_cast<size_t>(m) * mc.vocab_size,
                                     mc.vocab_size, d_argmax_batch + m, stream);
    }
    if (ce == cudaSuccess) {
      ce = cudaMemcpyAsync(h_preds_out, d_argmax_batch, static_cast<size_t>(M) * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, stream);
    }
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    return ce;
  }

  cudaError_t forward_verify_batch(const int32_t* host_toks, int M, int start_pos, int32_t* h_preds_out) {
    cudaError_t ce = cudaSuccess;
    if (embed_tokens != nullptr) {
      ce = cudaMemcpyAsync(d_toks, host_toks, size_t(M) * 4, cudaMemcpyHostToDevice, stream);
      if (ce == cudaSuccess) ce = run_embed_if_gpu(M);
    } else {
      ce = gather_embed_host(host_toks, M);
    }
    if (ce != cudaSuccess) return ce;
    ce = run_layers(0, mc.num_layers, M, start_pos, nullptr);
    if (ce != cudaSuccess) return ce;
    return run_head_batch(M, h_preds_out);
  }

  cudaError_t run_assistant_draft(int32_t last_tok, int kv_len, int k_step, int32_t* draft_toks_out) {
    // Matches official transformers Gemma4AssistantForCausalLM + candidate_generator.py:
    // position_ids = kv_len - 1 (last valid target KV slot), attends to [0 .. kv_len - 1].
    const int bH = asst.backbone_hidden_size;
    const int aH = asst.hidden_size;
    const int rope_pos = std::max(0, kv_len - 1);
    const int sdpa_pos = std::max(0, kv_len - 1);
    const float sc = mc.embed_scale;
    const bool apply_sc = (sc != 1.0f);
    cudaError_t ce = cudaSuccess;
    for (int s = 0; s < k_step && ce == cudaSuccess; ++s) {
      // 1. Gather target_embed_scaled(last_tok) into asst.in_2h[0..bH)
      int tid = (last_tok >= 0 && last_tok < mc.vocab_size) ? last_tok : 0;
      if (h_embed_mmap != nullptr) {
        const __nv_bfloat16* src = h_embed_mmap + static_cast<size_t>(tid) * bH;
        if (!apply_sc) {
          std::memcpy(asst.h_embed_pin, src, static_cast<size_t>(bH) * 2);
        } else {
          for (int i = 0; i < bH; ++i) asst.h_embed_pin[i] = __float2bfloat16_rn(__bfloat162float(src[i]) * sc);
        }
        ce = cudaMemcpyAsync(asst.in_2h, asst.h_embed_pin, static_cast<size_t>(bH) * 2, cudaMemcpyHostToDevice, stream);
      } else if (h_embed_mmap_f32 != nullptr) {
        const float* src = h_embed_mmap_f32 + static_cast<size_t>(tid) * bH;
        for (int i = 0; i < bH; ++i) asst.h_embed_pin[i] = __float2bfloat16_rn(src[i] * sc);
        ce = cudaMemcpyAsync(asst.in_2h, asst.h_embed_pin, static_cast<size_t>(bH) * 2, cudaMemcpyHostToDevice, stream);
      } else {
        ce = cudaMemcpyAsync(d_toks, &tid, 4, cudaMemcpyHostToDevice, stream);
        if (ce == cudaSuccess) {
          ce = cuda::generic_embed_bf16(embed_tokens, d_toks, asst.in_2h, 1, mc.vocab_size, bH, sc, stream);
        }
      }
      // 2. Copy last_hidden into asst.in_2h[bH..2*bH)
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(asst.in_2h + bH, asst.last_hidden, static_cast<size_t>(bH) * 2,
                             cudaMemcpyDeviceToDevice, stream);
      }
      // 3. pre_projection -> assistant backbone layers
      if (ce == cudaSuccess) ce = run_asst_proj(asst.pre_proj, asst.in_2h, asst.x, 1, stream);
      for (size_t li = 0; li < asst.layers.size() && ce == cudaSuccess; ++li) {
        const auto& AL = asst.layers[li];
        const auto& TL = layers[AL.src_kv_layer];
        const int D = AL.head_dim;
        const float attn_scale = (mc.attn_scale > 0.0f) ? mc.attn_scale : (1.0f / std::sqrt(static_cast<float>(D)));
        ce = cuda::generic_rmsnorm_bf16(asst.x, AL.input_ln, nullptr, asst.h, 1, aH, asst.norm_eps, stream);
        if (ce == cudaSuccess) ce = run_asst_proj(AL.q_proj, asst.h, asst.q, 1, stream);
        if (ce == cudaSuccess) {
          ce = cuda::generic_q_norm_rope_bf16(
              asst.q, AL.q_norm, AL.inv_freq, asst.q_rope, 1, asst.num_heads, D, rope_pos, asst.norm_eps, stream);
        }
        if (ce == cudaSuccess) {
          if (use_i8_kv) {
            ce = cuda::generic_sdpa_i8(
                asst.q_rope, TL.k_cache_i8, TL.v_cache_i8, TL.k_scale, TL.v_scale, asst.attn_out,
                1, asst.num_heads, TL.kv_heads, D, sdpa_pos, TL.cache_cap, TL.window_size, TL.ring_mode,
                attn_scale, stream, nullptr);
          } else {
            ce = cuda::generic_sdpa_bf16(
                asst.q_rope, TL.k_cache, TL.v_cache, asst.attn_out,
                1, asst.num_heads, TL.kv_heads, D, sdpa_pos, TL.cache_cap, TL.window_size, TL.ring_mode,
                attn_scale, stream, nullptr);
          }
        }
        if (ce == cudaSuccess) ce = run_asst_proj(AL.o_proj, asst.attn_out, asst.o_out, 1, stream);
        if (ce == cudaSuccess && AL.post_attn_ln != nullptr) {
          ce = cuda::generic_rmsnorm_bf16(asst.o_out, AL.post_attn_ln, nullptr, asst.o_out, 1, aH, asst.norm_eps, stream);
        }
        if (ce == cudaSuccess) {
          ce = cuda::generic_residual_add_scale_bf16(asst.x, asst.o_out, asst.x, aH, 1.0f, nullptr, stream);
        }
        if (ce == cudaSuccess) {
          ce = cuda::generic_rmsnorm_bf16(asst.x, AL.pre_ffn_ln, nullptr, asst.h, 1, aH, asst.norm_eps, stream);
        }
        if (ce == cudaSuccess) ce = run_asst_proj(AL.gate_proj, asst.h, asst.gate, 1, stream);
        if (ce == cudaSuccess) ce = run_asst_proj(AL.up_proj, asst.h, asst.up, 1, stream);
        if (ce == cudaSuccess) ce = cuda::generic_geglu_bf16(asst.gate, asst.up, asst.mid, 1, asst.ffn_size, stream);
        if (ce == cudaSuccess) ce = run_asst_proj(AL.down_proj, asst.mid, asst.mlp_out, 1, stream);
        if (ce == cudaSuccess && AL.post_ffn_ln != nullptr) {
          ce = cuda::generic_rmsnorm_bf16(asst.mlp_out, AL.post_ffn_ln, nullptr, asst.mlp_out, 1, aH, asst.norm_eps, stream);
        }
        if (ce == cudaSuccess) {
          ce = cuda::generic_residual_add_scale_bf16(asst.x, asst.mlp_out, asst.x, aH, AL.layer_scalar, nullptr, stream);
        }
      }
      // 4. final norm + lm_head + argmax
      if (ce == cudaSuccess) ce = cuda::generic_rmsnorm_bf16(asst.x, asst.norm, nullptr, asst.h, 1, aH, asst.norm_eps, stream);
      if (ce == cudaSuccess) ce = run_asst_proj(asst.lm_head, asst.h, asst.logits, 1, stream);
      if (ce == cudaSuccess) ce = cuda::generic_argmax_bf16(asst.logits, asst.vocab_size, asst.d_argmax, stream);
      if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(&draft_toks_out[s], asst.d_argmax, 4, cudaMemcpyDeviceToHost, stream);
      }
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
      if (ce != cudaSuccess) return ce;
      if (s + 1 < k_step) {
        ce = run_asst_proj(asst.post_proj, asst.h, asst.last_hidden, 1, stream);
        last_tok = draft_toks_out[s];
      }
    }
    return ce;
  }

  cudaError_t forward_chunk(const int32_t* host_toks, int M, int start_pos, bool need_logits, bool greedy_fast = false) {
    cudaError_t ce = cudaSuccess;
    if (embed_tokens != nullptr) {
      ce = cudaMemcpyAsync(d_toks, host_toks, size_t(M) * 4, cudaMemcpyHostToDevice, stream);
      if (ce == cudaSuccess) ce = run_embed_if_gpu(M);
    } else {
      ce = gather_embed_host(host_toks, M);
    }
    if (ce != cudaSuccess) return ce;
    ce = run_layers(0, mc.num_layers, M, start_pos, nullptr);
    if (ce != cudaSuccess || !need_logits) return ce;
    return run_head(M, greedy_fast);
  }

  cudaError_t forward_decode_fast(int32_t tok, int32_t pos) {
    if (!decode_warmed_up || (!use_full_decode_graph && !use_prefix_decode_graph)) {
      cudaError_t ce = forward_chunk(&tok, 1, pos, true, /*greedy_fast=*/true);
      if (ce == cudaSuccess) decode_warmed_up = true;
      return ce;
    }
    h_decode_meta_pin[0] = tok;
    h_decode_meta_pin[1] = pos;
    cudaError_t ce = cudaMemcpyAsync(d_toks, h_decode_meta_pin, 8, cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess && embed_tokens == nullptr) {
      ce = gather_embed_host(&tok, 1);
    }
    if (ce != cudaSuccess) return ce;

    const int32_t* d_pos = d_toks + 1;
    if (use_full_decode_graph) {
      if (!decode_graph) {
        cudaGraph_t g = nullptr;
        in_graph_capture = true;
        ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) ce = run_embed_if_gpu(1);
        if (ce == cudaSuccess) ce = run_layers(0, mc.num_layers, 1, pos, d_pos);
        if (ce == cudaSuccess) ce = run_head(1, /*greedy_fast=*/true);
        cudaError_t ec = cudaStreamEndCapture(stream, &g);
        in_graph_capture = false;
        if (ce == cudaSuccess) ce = ec;
        if (ce == cudaSuccess && g != nullptr) {
          ce = cudaGraphInstantiate(&decode_graph, g, nullptr, nullptr, 0);
          cudaGraphDestroy(g);
        } else if (g != nullptr) {
          cudaGraphDestroy(g);
        }
        if (ce != cudaSuccess || !decode_graph) {
          std::fprintf(stderr, "[smiddy] warn: full decode CUDA graph capture failed (%s); falling back to eager\n",
                       cudaGetErrorString(ce));
          cudaGetLastError();
          decode_graph = nullptr;
          use_full_decode_graph = false;
          return forward_chunk(&tok, 1, pos, true, /*greedy_fast=*/true);
        }
      }
      return cudaGraphLaunch(decode_graph, stream);
    }

    // Resident-prefix CUDA graph covering [0 .. first_offload_layer), then eager tail.
    if (!res_prefix_graph) {
      cudaGraph_t g = nullptr;
      in_graph_capture = true;
      ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
      if (ce == cudaSuccess) ce = run_embed_if_gpu(1);
      if (ce == cudaSuccess) ce = run_layers(0, first_offload_layer, 1, pos, d_pos);
      cudaError_t ec = cudaStreamEndCapture(stream, &g);
      in_graph_capture = false;
      if (ce == cudaSuccess) ce = ec;
      if (ce == cudaSuccess && g != nullptr) {
        ce = cudaGraphInstantiate(&res_prefix_graph, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
      } else if (g != nullptr) {
        cudaGraphDestroy(g);
      }
      if (ce != cudaSuccess || !res_prefix_graph) {
        std::fprintf(stderr, "[smiddy] warn: prefix decode CUDA graph capture failed (%s); falling back to eager\n",
                     cudaGetErrorString(ce));
        cudaGetLastError();
        res_prefix_graph = nullptr;
        use_prefix_decode_graph = false;
        return forward_chunk(&tok, 1, pos, true, /*greedy_fast=*/true);
      }
    }
    ce = cudaGraphLaunch(res_prefix_graph, stream);
    if (ce == cudaSuccess) ce = run_layers(first_offload_layer, mc.num_layers, 1, pos, nullptr);
    if (ce == cudaSuccess) ce = run_head(1, /*greedy_fast=*/true);
    return ce;
  }

  cudaError_t pick_next_token(const SmiddySampleParams* sample, std::mt19937_64& rng, int32_t* out_tok) {
    if (sample && sample->temperature > 0.0f) {
      h_logits.resize(mc.vocab_size);
      cudaError_t ce = cudaMemcpyAsync(h_logits.data(), logits_f32, size_t(mc.vocab_size) * 4, cudaMemcpyDeviceToHost, stream);
      if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
      if (ce != cudaSuccess) return ce;
      *out_tok = sample_logits_host(h_logits, *sample, rng);
      return cudaSuccess;
    }
    cudaError_t ce = cudaMemcpyAsync(out_tok, d_argmax, 4, cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    return ce;
  }
};

GenericEngine::~GenericEngine() {
  delete impl_;
}

GenericEngine* GenericEngine::create(
    WeightArchive&& archive,
    const ModelConfig& mc,
    const SmiddyEngineConfig* cfg,
    char* err_buf,
    size_t err_cap) {
  auto* ge = new GenericEngine();
  auto* I = new Impl();
  ge->impl_ = I;
  I->archive = std::move(archive);
  I->mc = mc;
  I->cfg = *cfg;
  I->use_geglu = (mc.hidden_act.find("gelu") != std::string::npos);
  I->use_i8_kv = (cfg->kv_dtype != 0);
  {
    const char* cpu_env = std::getenv("SMIDDY_CPU_OFFLOAD_GEMV");
    if (cpu_env && std::string(cpu_env) == "0") {
      I->cpu_offload_gemv = false;
    } else if (cpu_env && std::string(cpu_env) == "1") {
      I->cpu_offload_gemv = true;
    } else {
      I->cpu_offload_gemv = (std::thread::hardware_concurrency() >= 8);
    }
  }
  I->dense_async_dma =
      !I->cpu_offload_gemv &&
      !(std::getenv("SMIDDY_DENSE_ASYNC_DMA") && std::string(std::getenv("SMIDDY_DENSE_ASYNC_DMA")) == "0");

  if (cudaStreamCreate(&I->stream) != cudaSuccess ||
      cuda::init_marlin_scratch(0, I->stream) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: CUDA stream / Marlin scratch init failed");
    delete ge;
    return nullptr;
  }

  // Auto-detect HF prefix ("model.language_model" for Gemma 4 multimodal checkpoints, else "model").
  const std::string base_pfx =
      I->archive.find("model.language_model.embed_tokens.weight") != nullptr
          ? "model.language_model"
          : "model";

  int max_ctx = std::max(64, cfg->max_ctx);
  I->layers.resize(mc.num_layers);

  // Precompute KV cache & scratch reservation so auto-offload leaves safe VRAM headroom.
  uint64_t total_kv_bytes = 0;
  for (int li = 0; li < mc.num_layers; ++li) {
    auto& L = I->layers[li];
    L.is_global = mc.is_global_layer(li);
    L.head_dim = mc.layer_head_dim(li);
    L.kv_heads = mc.layer_kv_heads(li);
    L.k_eq_v = L.is_global && mc.k_eq_v;
    L.window_size = L.is_global ? 0 : mc.sliding_window;
    L.ring_mode = (!L.is_global && mc.sliding_window > 0 && mc.sliding_window < max_ctx);
    L.cache_cap = L.ring_mode ? (mc.sliding_window + Impl::kChunkM) : max_ctx;
    int kv_dim = L.kv_heads * L.head_dim;
    uint64_t kv_plane_b = I->use_i8_kv
        ? (static_cast<uint64_t>(L.cache_cap) * kv_dim * sizeof(int8_t) +
           static_cast<uint64_t>(L.cache_cap) * L.kv_heads * sizeof(float))
        : (static_cast<uint64_t>(L.cache_cap) * kv_dim * sizeof(__nv_bfloat16));
    total_kv_bytes += 2ULL * kv_plane_b;
    I->max_q_dim = std::max(I->max_q_dim, mc.num_heads * L.head_dim);
    I->max_kv_dim = std::max(I->max_kv_dim, kv_dim);
  }
  I->max_ffn = std::max(mc.ffn_dim, mc.moe_intermediate_size);
  if (mc.num_experts > 0) {
    I->max_E = mc.num_experts;
    I->max_top_k = std::max(1, mc.num_experts_per_tok);
  }
  size_t init_free = 0, init_total = 0;
  uint64_t headroom_bytes = 512ULL * 1024 * 1024;
  if (cudaMemGetInfo(&init_free, &init_total) == cudaSuccess && init_total > 0) {
    headroom_bytes = std::clamp<uint64_t>(init_total / 24ULL, 384ULL * 1024 * 1024, 512ULL * 1024 * 1024);
  }
  if (const char* hr_env = std::getenv("SMIDDY_VRAM_HEADROOM_MB")) {
    long mb = std::atol(hr_env);
    if (mb > 0) headroom_bytes = static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
  }
  // Exact scratch buffer reservation (matches allocations below) + Marlin split-K (21 MiB) + 64 MiB margin.
  const uint64_t cm_u64 = Impl::kChunkM;
  const uint64_t tk_u64 = static_cast<uint64_t>(std::max(1, I->max_top_k));
  uint64_t exact_scratch_bytes =
      2ULL * (cm_u64 * mc.hidden_size * 4ULL +                         // x, h, o_out, mlp_out
              cm_u64 * (I->max_q_dim + 2ULL * I->max_kv_dim) +         // qkv_buf
              cm_u64 * I->max_q_dim * 3ULL +                           // q_buf, q_rope, attn_out
              cm_u64 * I->max_kv_dim * 2ULL +                          // k_buf, v_buf
              std::max(cm_u64, tk_u64) * 2ULL * I->max_ffn +           // gate_buf
              std::max(cm_u64, tk_u64) * I->max_ffn * 2ULL +           // up_buf, mid_buf
              static_cast<uint64_t>(mc.vocab_size)) +                  // logits_bf16
      static_cast<uint64_t>(mc.vocab_size) * 4ULL +                    // logits_f32
      (cm_u64 + 1ULL) * 4ULL + 4ULL;                                   // d_toks (+pos), d_argmax
  if (I->max_E > 0) {
    uint64_t n_assign_u64 = cm_u64 * tk_u64;
    int moe_ffn_est = (mc.moe_intermediate_size > 0) ? mc.moe_intermediate_size : mc.ffn_dim;
    uint64_t exp_packed_est = align256(uint64_t(moe_ffn_est) * mc.hidden_size) +
                              align256(uint64_t(moe_ffn_est) * (mc.hidden_size / 8)) +
                              align256(uint64_t(mc.hidden_size) * (moe_ffn_est / 2)) +
                              align256(uint64_t(mc.hidden_size) * (moe_ffn_est / 16)) + 1024ULL;
    exact_scratch_bytes +=
        cm_u64 * I->max_E * 2ULL +
        n_assign_u64 * 16ULL +
        2ULL * (cm_u64 * mc.hidden_size + std::max(cm_u64, tk_u64) * mc.hidden_size) +
        2ULL * exp_packed_est;                                         // d_exp_packed[2]
  }
  uint64_t dense_stage_reserve = 0;
  if (I->max_E == 0 && I->dense_async_dma) {
    uint64_t est_gu = 2ULL * static_cast<uint64_t>(mc.ffn_dim) *
                      (static_cast<uint64_t>(mc.hidden_size / 2) + static_cast<uint64_t>(mc.hidden_size / 16));
    dense_stage_reserve = 2ULL * est_gu;
  }
  const uint64_t base_reserve_bytes =
      exact_scratch_bytes + dense_stage_reserve + 21ULL * 1024 * 1024 + 64ULL * 1024 * 1024 + headroom_bytes;
  uint64_t remaining_kv_bytes = total_kv_bytes;

  uint64_t resident_bytes = 0;
  uint64_t offloaded_bytes = 0;
  uint64_t max_stage_b = 0;
  uint64_t max_stage_s = 0;
  uint64_t max_stage_bf16 = 0;
  uint64_t max_exp_packed_stride = 0;
  bool need_unfused_dma = false;
  int fused_qkv_layers = 0;
  int fused_dense_gu_layers = 0;
  int fused_moe_gu_layers = 0;
  int resident_moe_layers = 0;
  int offloaded_moe_layers = 0;
  int s6b_lin = 0;
  int s6b_moe_gu = 0;
  int s6b_moe_dn = 0;
  bool embed_mmap = false;

  // ==================== PASS A: non-MLP weights, router weights, norms, KV caches ====================
  const std::string embed_name = base_pfx + ".embed_tokens.weight";
  if (!mc.tie_word_embeddings) {
    const TensorInfo* eti = I->archive.find(embed_name);
    if (!eti || !I->archive.data_ptr(*eti)) {
      set_err(err_buf, err_cap, "missing untied embed_tokens: " + embed_name);
      delete ge;
      return nullptr;
    }
    size_t elems = size_t(mc.vocab_size) * mc.hidden_size;
    if (eti->dtype == "BF16" && eti->nbytes == elems * 2) {
      I->h_embed_mmap = reinterpret_cast<const __nv_bfloat16*>(I->archive.data_ptr(*eti));
    } else if (eti->dtype == "F32" && eti->nbytes == elems * 4) {
      I->h_embed_mmap_f32 = reinterpret_cast<const float*>(I->archive.data_ptr(*eti));
    } else {
      set_err(err_buf, err_cap, "unexpected dtype/size for untied embed_tokens: " + embed_name);
      delete ge;
      return nullptr;
    }
    if (cudaMallocHost(&I->h_embed_pin, Impl::kChunkM * size_t(mc.hidden_size) * sizeof(__nv_bfloat16)) != cudaSuccess) {
      set_err(err_buf, err_cap, "GenericEngine: OOM allocating pinned host embed gather buffer");
      delete ge;
      return nullptr;
    }
    embed_mmap = true;
  } else {
    const uint64_t embed_bf16_bytes = uint64_t(mc.vocab_size) * uint64_t(mc.hidden_size) * 2ULL;
    std::string lm_mode = "auto";
    if (const char* le = std::getenv("SMIDDY_TIED_LM_HEAD_DTYPE")) {
      lm_mode = le;
    }
    bool want_i8_tied = false;
    if (lm_mode == "i8") {
      want_i8_tied = true;
    } else if (lm_mode != "bf16" && embed_bf16_bytes >= (1ULL << 30)) {
      uint64_t text_bytes = 0;
      for (const auto& te : I->archive.entries()) {
        if (te.name.find("vision") != std::string::npos) continue;
        text_bytes += te.nbytes;
      }
      size_t cur_free = 0, cur_total = 0;
      if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
        uint64_t budget = (cur_free > base_reserve_bytes + total_kv_bytes)
                              ? (uint64_t(cur_free) - base_reserve_bytes - total_kv_bytes)
                              : 0ULL;
        if (text_bytes > budget) want_i8_tied = true;
      }
    }
    if (want_i8_tied) {
      const TensorInfo* eti = I->archive.find(embed_name);
      const uint8_t* raw_ptr = eti ? I->archive.data_ptr(*eti) : nullptr;
      const size_t elems = size_t(mc.vocab_size) * mc.hidden_size;
      const bool is_bf16 = (eti && eti->dtype == "BF16" && eti->nbytes == elems * 2);
      const bool is_f32 = (eti && eti->dtype == "F32" && eti->nbytes == elems * 4);
      if (!raw_ptr || (!is_bf16 && !is_f32)) {
        set_err(err_buf, err_cap, "unexpected dtype/size for tied INT8 embed_tokens: " + embed_name);
        delete ge;
        return nullptr;
      }
      if (is_bf16) I->h_embed_mmap = reinterpret_cast<const __nv_bfloat16*>(raw_ptr);
      else I->h_embed_mmap_f32 = reinterpret_cast<const float*>(raw_ptr);
      if (cudaMallocHost(&I->h_embed_pin, Impl::kChunkM * size_t(mc.hidden_size) * sizeof(__nv_bfloat16)) != cudaSuccess) {
        set_err(err_buf, err_cap, "GenericEngine: OOM allocating pinned host embed gather buffer");
        delete ge;
        return nullptr;
      }
      embed_mmap = true;

      std::vector<int8_t> hq(elems);
      std::vector<float> hsc(mc.vocab_size);
      const int V = mc.vocab_size;
      const int H = mc.hidden_size;
      const int nt = std::max(1, std::min<int>(16, static_cast<int>(std::thread::hardware_concurrency())));
      std::vector<std::thread> threads;
      threads.reserve(nt);
      for (int t = 0; t < nt; ++t) {
        threads.emplace_back([&, t]() {
          int v0 = static_cast<int>((static_cast<int64_t>(t) * V) / nt);
          int v1 = static_cast<int>((static_cast<int64_t>(t + 1) * V) / nt);
          const __nv_bfloat16* bf = is_bf16 ? I->h_embed_mmap : nullptr;
          const float* ff = is_f32 ? I->h_embed_mmap_f32 : nullptr;
          for (int v = v0; v < v1; ++v) {
            size_t row = size_t(v) * H;
            float amax = 0.0f;
            for (int k = 0; k < H; ++k) {
              float val = is_bf16 ? __bfloat162float(bf[row + k]) : ff[row + k];
              float av = std::fabs(val);
              if (av > amax) amax = av;
            }
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            float inv = 1.0f / sc;
            hsc[v] = sc;
            for (int k = 0; k < H; ++k) {
              float val = is_bf16 ? __bfloat162float(bf[row + k]) : ff[row + k];
              float qf = std::clamp(val * inv, -127.0f, 127.0f);
              hq[row + k] = static_cast<int8_t>(std::lrintf(qf));
            }
          }
        });
      }
      for (auto& th : threads) th.join();
      if (cudaMalloc(&I->lm_head_i8, elems) != cudaSuccess ||
          cudaMalloc(&I->lm_head_i8_scale, size_t(V) * 4) != cudaSuccess ||
          cudaMemcpyAsync(I->lm_head_i8, hq.data(), elems, cudaMemcpyHostToDevice, I->stream) != cudaSuccess ||
          cudaMemcpyAsync(I->lm_head_i8_scale, hsc.data(), size_t(V) * 4, cudaMemcpyHostToDevice, I->stream) != cudaSuccess ||
          cudaStreamSynchronize(I->stream) != cudaSuccess) {
        set_err(err_buf, err_cap, "GenericEngine: OOM/error uploading tied INT8 lm_head");
        delete ge;
        return nullptr;
      }
      I->use_tied_i8_lm_head = true;
      resident_bytes += elems + uint64_t(V) * 4ULL;
    } else {
      I->embed_tokens = load_bf16_tensor(
          I->archive, embed_name,
          size_t(mc.vocab_size) * mc.hidden_size, I->stream, err_buf, err_cap);
      if (!I->embed_tokens) { delete ge; return nullptr; }
      resident_bytes += embed_bf16_bytes;
    }
  }

  if (!mc.tie_word_embeddings &&
      (I->archive.find("lm_head.weight") != nullptr || I->archive.find("lm_head.weight_scale_2") != nullptr)) {
    I->has_untied_head = true;
    if (!load_linear_proj(
            I->archive, "lm_head", mc.vocab_size, mc.hidden_size, false, base_reserve_bytes + remaining_kv_bytes,
            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
            I->stream, I->lm_head_proj, err_buf, err_cap)) {
      delete ge;
      return nullptr;
    }
    if (I->lm_head_proj.is_nvfp4 && I->lm_head_proj.s_base >= 0) ++s6b_lin;
  }

  I->final_norm = load_bf16_tensor(
      I->archive, base_pfx + ".norm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
  if (!I->final_norm) { delete ge; return nullptr; }

  const int req_offload_layers = std::max(0, std::min(cfg->offload_mlps, mc.num_layers));
  const int offload_start_layer = mc.num_layers - req_offload_layers;

  for (int li = 0; li < mc.num_layers; ++li) {
    auto& L = I->layers[li];
    std::string p = base_pfx + ".layers." + std::to_string(li);
    int q_dim = mc.num_heads * L.head_dim;
    int kv_dim = L.kv_heads * L.head_dim;

    L.input_ln = load_bf16_tensor(I->archive, p + ".input_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
    if (!L.input_ln) { delete ge; return nullptr; }

    if (mc.has_post_norm) {
      L.post_attn_ln = load_bf16_tensor(I->archive, p + ".post_attention_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      L.pre_ffn_ln = load_bf16_tensor(I->archive, p + ".pre_feedforward_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      L.post_ffn_ln = load_bf16_tensor(I->archive, p + ".post_feedforward_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      if (!L.post_attn_ln || !L.pre_ffn_ln || !L.post_ffn_ln) { delete ge; return nullptr; }
    } else {
      L.post_attn_ln = nullptr;
      L.post_ffn_ln = nullptr;
      L.pre_ffn_ln = load_bf16_tensor(I->archive, p + ".post_attention_layernorm.weight", mc.hidden_size, I->stream, err_buf, err_cap);
      if (!L.pre_ffn_ln) { delete ge; return nullptr; }
    }

    bool ok = true;
    L.q_norm = load_bf16_tensor_opt(I->archive, p + ".self_attn.q_norm.weight", L.head_dim, I->stream, &ok, err_buf, err_cap);
    if (!ok) { delete ge; return nullptr; }
    L.k_norm = load_bf16_tensor_opt(I->archive, p + ".self_attn.k_norm.weight", L.head_dim, I->stream, &ok, err_buf, err_cap);
    if (!ok) { delete ge; return nullptr; }
    L.layer_scalar = load_scalar_f32_opt(I->archive, p + ".layer_scalar", I->stream, &ok, err_buf, err_cap);
    if (!ok) { delete ge; return nullptr; }

    const uint64_t pass_a_res = base_reserve_bytes + remaining_kv_bytes;
    if (!L.k_eq_v) {
      int fr = load_fused_linear_proj(
          I->archive,
          {p + ".self_attn.q_proj", p + ".self_attn.k_proj", p + ".self_attn.v_proj"},
          {q_dim, kv_dim, kv_dim}, mc.hidden_size,
          false, false, pass_a_res,
          &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
          I->stream, L.qkv_proj, err_buf, err_cap);
      if (fr < 0) { delete ge; return nullptr; }
      if (fr == 1) {
        L.has_fused_qkv = true;
        ++fused_qkv_layers;
        if (L.qkv_proj.is_nvfp4 && L.qkv_proj.s_base >= 0) ++s6b_lin;
      }
    }
    if (!L.has_fused_qkv) {
      if (!load_linear_proj(
              I->archive, p + ".self_attn.q_proj", q_dim, mc.hidden_size, false, pass_a_res,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, L.q_proj, err_buf, err_cap) ||
          !load_linear_proj(
              I->archive, p + ".self_attn.k_proj", kv_dim, mc.hidden_size, false, pass_a_res,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, L.k_proj, err_buf, err_cap) ||
          (!L.k_eq_v && !load_linear_proj(
              I->archive, p + ".self_attn.v_proj", kv_dim, mc.hidden_size, false, pass_a_res,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, L.v_proj, err_buf, err_cap))) {
        delete ge;
        return nullptr;
      }
      if (L.q_proj.is_nvfp4 && L.q_proj.s_base >= 0) ++s6b_lin;
      if (L.k_proj.is_nvfp4 && L.k_proj.s_base >= 0) ++s6b_lin;
      if (!L.k_eq_v && L.v_proj.is_nvfp4 && L.v_proj.s_base >= 0) ++s6b_lin;
    }
    if (!load_linear_proj(
            I->archive, p + ".self_attn.o_proj", mc.hidden_size, q_dim, false, pass_a_res,
            &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
            I->stream, L.o_proj, err_buf, err_cap)) {
      delete ge;
      return nullptr;
    }
    if (L.o_proj.is_nvfp4 && L.o_proj.s_base >= 0) ++s6b_lin;

    // Pre-load MoE router weights in Pass A so they are always GPU-resident.
    if (mc.num_experts > 0 && I->archive.find(p + ".mlp.gate.weight") != nullptr) {
      L.moe.router_w = load_bf16_tensor(
          I->archive, p + ".mlp.gate.weight", size_t(mc.num_experts) * mc.hidden_size,
          I->stream, err_buf, err_cap);
      if (!L.moe.router_w) { delete ge; return nullptr; }
      resident_bytes += uint64_t(mc.num_experts) * mc.hidden_size * sizeof(__nv_bfloat16);
    }

    // Precompute inv_freq for this layer (proportional tail-zero RoPE on global layers when configured).
    int half_d = L.head_dim / 2;
    std::vector<float> hinv(half_d, 0.0f);
    float theta = L.is_global ? mc.global_rope_theta : mc.rope_theta;
    float frac = (L.is_global && mc.proportional_rope) ? mc.partial_rotary_factor : 1.0f;
    if (theta > 0.0f) {
      int rope_angles = static_cast<int>(frac * static_cast<float>(L.head_dim) / 2.0f);
      for (int j = 0; j < rope_angles; ++j) {
        hinv[j] = 1.0f / std::pow(theta, (2.0f * j) / static_cast<float>(L.head_dim));
      }
    }
    if (cudaMalloc(&L.inv_freq, size_t(half_d) * 4) != cudaSuccess ||
        cudaMemcpyAsync(L.inv_freq, hinv.data(), size_t(half_d) * 4, cudaMemcpyHostToDevice, I->stream) != cudaSuccess) {
      set_err(err_buf, err_cap, "OOM allocating inv_freq for layer " + std::to_string(li));
      delete ge;
      return nullptr;
    }

    if (I->use_i8_kv) {
      size_t kv_i8_b = size_t(L.cache_cap) * kv_dim * sizeof(int8_t);
      size_t kv_sc_b = size_t(L.cache_cap) * L.kv_heads * sizeof(float);
      if (cudaMalloc(&L.k_cache_i8, kv_i8_b) != cudaSuccess ||
          cudaMalloc(&L.v_cache_i8, kv_i8_b) != cudaSuccess ||
          cudaMalloc(&L.k_scale, kv_sc_b) != cudaSuccess ||
          cudaMalloc(&L.v_scale, kv_sc_b) != cudaSuccess) {
        set_err(err_buf, err_cap, "OOM allocating INT8 KV cache for layer " + std::to_string(li));
        delete ge;
        return nullptr;
      }
      uint64_t dec = 2ULL * (kv_i8_b + kv_sc_b);
      remaining_kv_bytes = (remaining_kv_bytes > dec) ? (remaining_kv_bytes - dec) : 0ULL;
    } else {
      size_t kv_bytes = size_t(L.cache_cap) * kv_dim * sizeof(__nv_bfloat16);
      if (cudaMalloc(&L.k_cache, kv_bytes) != cudaSuccess ||
          cudaMalloc(&L.v_cache, kv_bytes) != cudaSuccess) {
        set_err(err_buf, err_cap, "OOM allocating KV cache for layer " + std::to_string(li));
        delete ge;
        return nullptr;
      }
      uint64_t dec = 2ULL * kv_bytes;
      remaining_kv_bytes = (remaining_kv_bytes > dec) ? (remaining_kv_bytes - dec) : 0ULL;
    }
  }

  // ==================== COMPANION ASSISTANT (Gemma4Assistant MTP, reserved before Pass B) ====================
  {
    std::string asst_dir = find_companion_assistant_dir(cfg->ptd_path);
    if (!asst_dir.empty()) {
      std::string aerr;
      if (I->asst.archive.open(asst_dir, &aerr) && I->asst.archive.has_config_json()) {
        const std::string& acfg = I->asst.archive.config_json();
        std::string amt = j_get_str(acfg, "model_type", "");
        int bH = static_cast<int>(j_get_num(acfg, "backbone_hidden_size", 0));
        std::string tc = j_find_obj(acfg, "text_config");
        if (tc.empty()) tc = acfg;
        int aV = static_cast<int>(j_get_num(tc, "vocab_size", 0));
        if (amt == "gemma4_assistant" && bH == mc.hidden_size && aV == mc.vocab_size) {
          auto& A = I->asst;
          A.hidden_size = static_cast<int>(j_get_num(tc, "hidden_size", 1024));
          A.ffn_size = static_cast<int>(j_get_num(tc, "intermediate_size", 8192));
          A.num_heads = static_cast<int>(j_get_num(tc, "num_attention_heads", 32));
          A.head_dim = static_cast<int>(j_get_num(tc, "head_dim", 256));
          A.global_head_dim = static_cast<int>(j_get_num(tc, "global_head_dim", A.head_dim));
          A.vocab_size = aV;
          A.backbone_hidden_size = bH;
          A.norm_eps = static_cast<float>(j_get_num(tc, "rms_norm_eps", 1e-6));
          std::string rp = j_find_obj(tc, "rope_parameters");
          std::string rp_full = j_find_obj(rp, "full_attention");
          std::string rp_swa = j_find_obj(rp, "sliding_attention");
          A.rope_theta = static_cast<float>(j_get_num(rp_swa, "rope_theta", 10000.0));
          A.global_rope_theta = static_cast<float>(j_get_num(rp_full, "rope_theta", 1000000.0));
          A.partial_rotary_factor = static_cast<float>(j_get_num(rp_full, "partial_rotary_factor", 0.25));
          int num_al = static_cast<int>(j_get_num(tc, "num_hidden_layers", 4));
          auto ltypes = j_get_str_list(tc, "layer_types");
          A.draft_k = 3;
          if (const char* dk = std::getenv("SMIDDY_DRAFT_K")) {
            int kv = std::atoi(dk);
            if (kv >= 1 && kv <= Impl::kMaxVerifyM - 1) A.draft_k = kv;
          }
          A.use_i8 = true;
          if (const char* dd = std::getenv("SMIDDY_DRAFT_DTYPE")) {
            if (std::string(dd) == "bf16") A.use_i8 = false;
          }
          int last_swa = -1, last_full = -1;
          for (int li = 0; li < mc.num_layers; ++li) {
            if (I->layers[li].is_global) last_full = li;
            else last_swa = li;
          }
          if (last_swa >= 0 && last_full >= 0) {
            bool ok = true;
            uint64_t avram = 0;
            ok = ok && load_asst_proj(A.archive, "pre_projection.weight", A.hidden_size, 2 * bH, A.use_i8, I->stream, A.pre_proj, &avram, err_buf, err_cap);
            ok = ok && load_asst_proj(A.archive, "post_projection.weight", bH, A.hidden_size, A.use_i8, I->stream, A.post_proj, &avram, err_buf, err_cap);
            ok = ok && load_asst_proj(A.archive, "model.embed_tokens.weight", A.vocab_size, A.hidden_size, A.use_i8, I->stream, A.lm_head, &avram, err_buf, err_cap);
            if (ok) {
              A.norm = load_bf16_tensor(A.archive, "model.norm.weight", A.hidden_size, I->stream, err_buf, err_cap);
              ok = (A.norm != nullptr);
              avram += uint64_t(A.hidden_size) * 2ULL;
            }
            A.layers.resize(num_al);
            int max_aq = 0;
            for (int li = 0; li < num_al && ok; ++li) {
              auto& AL = A.layers[li];
              std::string lp = "model.layers." + std::to_string(li);
              bool is_glob = (li < static_cast<int>(ltypes.size())) ? (ltypes[li].find("full") != std::string::npos) : (li == num_al - 1);
              AL.is_global = is_glob;
              AL.head_dim = is_glob ? A.global_head_dim : A.head_dim;
              AL.src_kv_layer = is_glob ? last_full : last_swa;
              int q_dim = A.num_heads * AL.head_dim;
              max_aq = std::max(max_aq, q_dim);
              AL.input_ln = load_bf16_tensor(A.archive, lp + ".input_layernorm.weight", A.hidden_size, I->stream, err_buf, err_cap);
              AL.q_norm = load_bf16_tensor(A.archive, lp + ".self_attn.q_norm.weight", AL.head_dim, I->stream, err_buf, err_cap);
              AL.post_attn_ln = load_bf16_tensor_opt(A.archive, lp + ".post_attention_layernorm.weight", A.hidden_size, I->stream, &ok, err_buf, err_cap);
              AL.pre_ffn_ln = load_bf16_tensor_opt(A.archive, lp + ".pre_feedforward_layernorm.weight", A.hidden_size, I->stream, &ok, err_buf, err_cap);
              AL.post_ffn_ln = load_bf16_tensor_opt(A.archive, lp + ".post_feedforward_layernorm.weight", A.hidden_size, I->stream, &ok, err_buf, err_cap);
              if (!AL.input_ln || !AL.q_norm) ok = false;
              const TensorInfo* ls_ti = A.archive.find(lp + ".layer_scalar");
              if (ls_ti && A.archive.data_ptr(*ls_ti)) {
                if (ls_ti->dtype == "BF16" && ls_ti->nbytes == 2) {
                  AL.layer_scalar = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(A.archive.data_ptr(*ls_ti)));
                } else if (ls_ti->dtype == "F32" && ls_ti->nbytes == 4) {
                  std::memcpy(&AL.layer_scalar, A.archive.data_ptr(*ls_ti), 4);
                }
              }
              int half_d = AL.head_dim / 2;
              std::vector<float> hinv(half_d, 0.0f);
              float theta = is_glob ? A.global_rope_theta : A.rope_theta;
              float frac = is_glob ? A.partial_rotary_factor : 1.0f;
              int rope_angles = static_cast<int>(frac * static_cast<float>(AL.head_dim) / 2.0f);
              for (int j = 0; j < rope_angles; ++j) {
                hinv[j] = 1.0f / std::pow(theta, (2.0f * j) / static_cast<float>(AL.head_dim));
              }
              if (cudaMalloc(&AL.inv_freq, size_t(half_d) * 4) != cudaSuccess ||
                  cudaMemcpyAsync(AL.inv_freq, hinv.data(), size_t(half_d) * 4, cudaMemcpyHostToDevice, I->stream) != cudaSuccess) {
                ok = false;
              }
              ok = ok && load_asst_proj(A.archive, lp + ".self_attn.q_proj.weight", q_dim, A.hidden_size, A.use_i8, I->stream, AL.q_proj, &avram, err_buf, err_cap);
              ok = ok && load_asst_proj(A.archive, lp + ".self_attn.o_proj.weight", A.hidden_size, q_dim, A.use_i8, I->stream, AL.o_proj, &avram, err_buf, err_cap);
              ok = ok && load_asst_proj(A.archive, lp + ".mlp.gate_proj.weight", A.ffn_size, A.hidden_size, A.use_i8, I->stream, AL.gate_proj, &avram, err_buf, err_cap);
              ok = ok && load_asst_proj(A.archive, lp + ".mlp.up_proj.weight", A.ffn_size, A.hidden_size, A.use_i8, I->stream, AL.up_proj, &avram, err_buf, err_cap);
              ok = ok && load_asst_proj(A.archive, lp + ".mlp.down_proj.weight", A.hidden_size, A.ffn_size, A.use_i8, I->stream, AL.down_proj, &avram, err_buf, err_cap);
            }
            auto ab = [&](__nv_bfloat16*& p, size_t n) -> bool {
              avram += n * 2ULL;
              return cudaMalloc(&p, n * 2ULL) == cudaSuccess;
            };
            if (ok &&
                ab(A.in_2h, 2ULL * bH) && ab(A.x, A.hidden_size) && ab(A.h, A.hidden_size) &&
                ab(A.q, max_aq) && ab(A.q_rope, max_aq) && ab(A.attn_out, max_aq) &&
                ab(A.o_out, A.hidden_size) && ab(A.gate, A.ffn_size) && ab(A.up, A.ffn_size) &&
                ab(A.mid, A.ffn_size) && ab(A.mlp_out, A.hidden_size) && ab(A.logits, A.vocab_size) &&
                ab(A.last_hidden, bH) &&
                cudaMalloc(&A.d_argmax, 4) == cudaSuccess &&
                cudaMallocHost(&A.h_embed_pin, static_cast<size_t>(bH) * 2) == cudaSuccess) {
              A.vram_bytes = avram;
              A.enabled = true;
              resident_bytes += avram;
              if (err_buf && err_cap) err_buf[0] = '\0';
            } else {
              std::fprintf(stderr, "[smiddy] warn: failed loading companion assistant %s: %s\n",
                           asst_dir.c_str(), (err_buf && err_buf[0]) ? err_buf : "OOM");
              if (err_buf && err_cap) err_buf[0] = '\0';
              cudaGetLastError();
              A.free_all();
            }
          }
        }
      }
      if (!I->asst.enabled) I->asst.archive.close();
    }
  }

  // ==================== PASS B: MoE expert slabs & dense MLPs ====================
  // All KV caches are already allocated in Pass A, so Pass B reserves only `base_reserve_bytes`.
  for (int li = 0; li < mc.num_layers; ++li) {
    auto& L = I->layers[li];
    std::string p = base_pfx + ".layers." + std::to_string(li);
    bool force_mlp_offload = (req_offload_layers > 0 && li >= offload_start_layer);

    if (mc.num_experts > 0 && I->archive.find(p + ".mlp.gate.weight") != nullptr) {
      int moe_ffn = (mc.moe_intermediate_size > 0) ? mc.moe_intermediate_size : mc.ffn_dim;
      if (!load_moe_block(
              I->archive, p, mc.num_experts, std::max(1, mc.num_experts_per_tok),
              mc.hidden_size, moe_ffn, force_mlp_offload, base_reserve_bytes,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              &max_exp_packed_stride, &need_unfused_dma,
              I->stream, L.moe, err_buf, err_cap)) {
        delete ge;
        return nullptr;
      }
      if (L.moe.fused_gate_up) ++fused_moe_gu_layers;
      if (L.moe.is_nvfp4 && (L.moe.fused_gate_up ? (L.moe.gu_s_base >= 0) : (L.moe.g_s_base >= 0 && L.moe.u_s_base >= 0))) ++s6b_moe_gu;
      if (L.moe.is_nvfp4 && L.moe.dn_s_base >= 0) ++s6b_moe_dn;
      if (L.moe.offloaded) ++offloaded_moe_layers;
      else ++resident_moe_layers;
    } else {
      int fr = load_fused_linear_proj(
          I->archive,
          {p + ".mlp.gate_proj", p + ".mlp.up_proj"},
          {mc.ffn_dim, mc.ffn_dim}, mc.hidden_size,
          force_mlp_offload, true, base_reserve_bytes,
          &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
          I->stream, L.gate_up_proj, err_buf, err_cap);
      if (fr < 0) { delete ge; return nullptr; }
      if (fr == 1) {
        L.has_fused_gate_up = true;
        ++fused_dense_gu_layers;
        if (L.gate_up_proj.is_nvfp4 && L.gate_up_proj.s_base >= 0) ++s6b_lin;
      } else {
        if (!load_linear_proj(
                I->archive, p + ".mlp.gate_proj", mc.ffn_dim, mc.hidden_size, force_mlp_offload, base_reserve_bytes,
                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                I->stream, L.gate_proj, err_buf, err_cap) ||
            !load_linear_proj(
                I->archive, p + ".mlp.up_proj", mc.ffn_dim, mc.hidden_size, force_mlp_offload, base_reserve_bytes,
                &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
                I->stream, L.up_proj, err_buf, err_cap)) {
          delete ge;
          return nullptr;
        }
        if (L.gate_proj.is_nvfp4 && L.gate_proj.s_base >= 0) ++s6b_lin;
        if (L.up_proj.is_nvfp4 && L.up_proj.s_base >= 0) ++s6b_lin;
      }
      if (!load_linear_proj(
              I->archive, p + ".mlp.down_proj", mc.hidden_size, mc.ffn_dim, force_mlp_offload, base_reserve_bytes,
              &resident_bytes, &offloaded_bytes, &max_stage_b, &max_stage_s, &max_stage_bf16,
              I->stream, L.down_proj, err_buf, err_cap)) {
        delete ge;
        return nullptr;
      }
      if (L.down_proj.is_nvfp4 && L.down_proj.s_base >= 0) ++s6b_lin;
    }
  }

  // Allocate reusable staging buffers for offloaded projections (slot 1 enables dense async DMA).
  if (max_stage_b > 0 && cudaMalloc(&I->d_lin_b[0], max_stage_b) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating NVFP4 offload staging buffer (b)");
    delete ge;
    return nullptr;
  }
  if (max_stage_s > 0 && cudaMalloc(&I->d_lin_s[0], max_stage_s) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating NVFP4 offload staging buffer (s)");
    delete ge;
    return nullptr;
  }
  I->d_stage_b = I->d_lin_b[0];
  I->d_stage_s = I->d_lin_s[0];
  if (max_stage_bf16 > 0 && cudaMalloc(&I->d_stage_bf16, max_stage_bf16) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating BF16 offload staging buffer");
    delete ge;
    return nullptr;
  }
  bool all_attn_res = true;
  for (int li = 0; li < mc.num_layers; ++li) {
    const auto& L = I->layers[li];
    if (L.q_proj.offloaded || L.k_proj.offloaded || L.v_proj.offloaded ||
        L.qkv_proj.offloaded || L.o_proj.offloaded) {
      all_attn_res = false;
      break;
    }
  }
  if (!all_attn_res) I->dense_async_dma = false;
  if (I->dense_async_dma && I->max_E == 0 && max_stage_b > 0 && max_stage_s > 0) {
    size_t free_dp = 0, total_dp = 0;
    if (cudaMemGetInfo(&free_dp, &total_dp) == cudaSuccess &&
        free_dp > max_stage_b + max_stage_s + headroom_bytes) {
      if (cudaMalloc(&I->d_lin_b[1], max_stage_b) == cudaSuccess &&
          cudaMalloc(&I->d_lin_s[1], max_stage_s) == cudaSuccess) {
        if (cudaStreamCreateWithFlags(&I->dma_stream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&I->dma_ready_ev[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&I->dma_ready_ev[1], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&I->dma_done_ev[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&I->dma_done_ev[1], cudaEventDisableTiming) == cudaSuccess) {
          cudaEventRecord(I->dma_done_ev[0], I->stream);
          cudaEventRecord(I->dma_done_ev[1], I->stream);
        } else {
          if (I->d_lin_b[1]) { cudaFree(I->d_lin_b[1]); I->d_lin_b[1] = nullptr; }
          if (I->d_lin_s[1]) { cudaFree(I->d_lin_s[1]); I->d_lin_s[1] = nullptr; }
          I->dense_async_dma = false;
        }
      } else {
        if (I->d_lin_b[1]) { cudaFree(I->d_lin_b[1]); I->d_lin_b[1] = nullptr; }
        if (I->d_lin_s[1]) { cudaFree(I->d_lin_s[1]); I->d_lin_s[1] = nullptr; }
        cudaGetLastError();
        I->dense_async_dma = false;
      }
    } else {
      I->dense_async_dma = false;
    }
  } else if (I->max_E > 0 || max_stage_b == 0) {
    I->dense_async_dma = false;
  }

  const size_t cm = Impl::kChunkM;
  const size_t tk_sz = static_cast<size_t>(std::max(1, I->max_top_k));
  auto alloc_b = [&](__nv_bfloat16*& p, size_t elems) -> bool {
    return cudaMalloc(&p, elems * sizeof(__nv_bfloat16)) == cudaSuccess;
  };
  if (!alloc_b(I->x, cm * mc.hidden_size) ||
      !alloc_b(I->h, cm * mc.hidden_size) ||
      !alloc_b(I->qkv_buf, cm * (I->max_q_dim + 2 * I->max_kv_dim)) ||
      !alloc_b(I->q_buf, cm * I->max_q_dim) ||
      !alloc_b(I->q_rope, cm * I->max_q_dim) ||
      !alloc_b(I->k_buf, cm * I->max_kv_dim) ||
      !alloc_b(I->v_buf, cm * I->max_kv_dim) ||
      !alloc_b(I->attn_out, cm * I->max_q_dim) ||
      !alloc_b(I->o_out, cm * mc.hidden_size) ||
      !alloc_b(I->gate_buf, std::max<size_t>(cm * 2 * I->max_ffn, tk_sz * 2 * I->max_ffn)) ||
      !alloc_b(I->up_buf, std::max<size_t>(cm * I->max_ffn, tk_sz * I->max_ffn)) ||
      !alloc_b(I->mid_buf, std::max<size_t>(cm * I->max_ffn, tk_sz * I->max_ffn)) ||
      !alloc_b(I->mlp_out, cm * mc.hidden_size) ||
      !alloc_b(I->logits_bf16, mc.vocab_size) ||
      (I->asst.enabled && !alloc_b(I->logits_bf16_batch, static_cast<size_t>(Impl::kMaxVerifyM) * mc.vocab_size)) ||
      cudaMalloc(&I->logits_f32, size_t(mc.vocab_size) * 4) != cudaSuccess ||
      cudaMalloc(&I->d_toks, (cm + 1) * 4) != cudaSuccess ||
      cudaMalloc(&I->d_argmax, 4) != cudaSuccess ||
      (I->asst.enabled && cudaMalloc(&I->d_argmax_batch, Impl::kMaxVerifyM * 4) != cudaSuccess) ||
      cudaMallocHost(&I->h_decode_meta_pin, 2 * sizeof(int32_t)) != cudaSuccess) {
    set_err(err_buf, err_cap, "GenericEngine: OOM allocating scratch buffers");
    delete ge;
    return nullptr;
  }
  if (I->max_E > 0) {
    size_t n_assign = cm * static_cast<size_t>(I->max_top_k);
    if (!alloc_b(I->router_logits_bf16, cm * I->max_E) ||
        cudaMalloc(&I->d_topk_ids, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_topk_weights, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_exp_row_ids, n_assign * 4) != cudaSuccess ||
        cudaMalloc(&I->d_exp_weights, n_assign * 4) != cudaSuccess ||
        cudaMallocHost(&I->h_topk_ids_pin, n_assign * 4) != cudaSuccess ||
        cudaMallocHost(&I->h_topk_weights_pin, n_assign * 4) != cudaSuccess ||
        !alloc_b(I->exp_in_buf, cm * mc.hidden_size) ||
        !alloc_b(I->exp_out_buf, std::max<size_t>(cm * mc.hidden_size, tk_sz * mc.hidden_size))) {
      set_err(err_buf, err_cap, "GenericEngine: OOM allocating MoE scratch buffers");
      delete ge;
      return nullptr;
    }
    if (max_exp_packed_stride > 0 || (need_unfused_dma && max_stage_b > 0 && max_stage_s > 0)) {
      if (cudaStreamCreateWithFlags(&I->dma_stream, cudaStreamNonBlocking) != cudaSuccess ||
          cudaEventCreateWithFlags(&I->dma_ready_ev[0], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&I->dma_ready_ev[1], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&I->dma_done_ev[0], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&I->dma_done_ev[1], cudaEventDisableTiming) != cudaSuccess) {
        set_err(err_buf, err_cap, "GenericEngine: failed creating MoE async DMA stream/events");
        delete ge;
        return nullptr;
      }
      for (int s = 0; s < 2; ++s) {
        if (max_exp_packed_stride > 0 &&
            cudaMalloc(&I->d_exp_packed[s], max_exp_packed_stride) != cudaSuccess) {
          set_err(err_buf, err_cap, "GenericEngine: OOM allocating packed double-buffered MoE DMA staging");
          delete ge;
          return nullptr;
        }
        if (need_unfused_dma) {
          for (int k = 0; k < 3; ++k) {
            if (cudaMalloc(&I->d_exp_b[s][k], max_stage_b) != cudaSuccess ||
                cudaMalloc(&I->d_exp_s[s][k], max_stage_s) != cudaSuccess) {
              set_err(err_buf, err_cap, "GenericEngine: OOM allocating double-buffered MoE DMA staging");
              delete ge;
              return nullptr;
            }
          }
        }
        cudaEventRecord(I->dma_done_ev[s], I->stream);
      }
    }
  }

  // Compute CUDA graph coverage boundary (first layer with any offload or non-NVFP4 MoE).
  I->first_offload_layer = mc.num_layers;
  for (int li = 0; li < mc.num_layers; ++li) {
    const auto& L = I->layers[li];
    bool any_off = L.q_proj.offloaded || L.k_proj.offloaded || L.v_proj.offloaded ||
                   L.qkv_proj.offloaded || L.o_proj.offloaded ||
                   L.gate_proj.offloaded || L.up_proj.offloaded || L.gate_up_proj.offloaded ||
                   L.down_proj.offloaded || L.moe.offloaded;
    bool sync_moe = (L.moe.enabled && !L.moe.is_nvfp4);
    if (any_off || sync_moe) {
      I->first_offload_layer = li;
      break;
    }
  }
  if (I->first_offload_layer == mc.num_layers && !I->lm_head_proj.offloaded) {
    I->use_full_decode_graph = true;
  } else if (I->first_offload_layer >= 4) {
    I->use_prefix_decode_graph = true;
  }

  // Optional Hot-Expert LRU GPU cache for offloaded fused NVFP4 MoE layers (uses spare VRAM above headroom).
  if (offloaded_moe_layers > 0 && max_exp_packed_stride > 0 && I->dma_stream != nullptr) {
    size_t free_now = 0, total_now = 0;
    if (cudaMemGetInfo(&free_now, &total_now) == cudaSuccess) {
      uint64_t guard = headroom_bytes + 64ULL * 1024 * 1024;
      uint64_t cache_budget = (free_now > guard) ? (static_cast<uint64_t>(free_now) - guard) : 0ULL;
      size_t total_off_exp = static_cast<size_t>(offloaded_moe_layers) * static_cast<size_t>(I->max_E);
      size_t slots = std::min<size_t>(cache_budget / max_exp_packed_stride, total_off_exp);
      if (slots >= 16 && slots >= static_cast<size_t>(I->max_top_k)) {
        size_t cache_bytes = slots * static_cast<size_t>(max_exp_packed_stride);
        if (cudaMalloc(&I->d_exp_cache, cache_bytes) == cudaSuccess &&
            cudaEventCreateWithFlags(&I->cache_evict_ev, cudaEventDisableTiming) == cudaSuccess) {
          I->exp_dma_ev.assign(I->max_top_k, nullptr);
          bool ev_ok = true;
          for (int k = 0; k < I->max_top_k; ++k) {
            if (cudaEventCreateWithFlags(&I->exp_dma_ev[k], cudaEventDisableTiming) != cudaSuccess) {
              ev_ok = false;
              break;
            }
          }
          if (ev_ok) {
            I->exp_cache_stride = static_cast<size_t>(max_exp_packed_stride);
            I->exp_cache_slots = static_cast<int>(slots);
            I->exp_to_slot.assign(static_cast<size_t>(mc.num_layers) * I->max_E, -1);
            I->slot_layer.assign(slots, -1);
            I->slot_exp.assign(slots, -1);
            I->slot_last_use.assign(slots, 0);
            I->lru_use_slot.assign(I->max_top_k, -1);
            I->lru_need_dma.assign(I->max_top_k, 0);
            I->lru_slot_pin.assign(slots, 0);
          } else {
            cudaFree(I->d_exp_cache);
            I->d_exp_cache = nullptr;
            cudaEventDestroy(I->cache_evict_ev);
            I->cache_evict_ev = nullptr;
            for (auto ev : I->exp_dma_ev) { if (ev) cudaEventDestroy(ev); }
            I->exp_dma_ev.clear();
          }
        } else {
          if (I->d_exp_cache) { cudaFree(I->d_exp_cache); I->d_exp_cache = nullptr; }
          if (I->cache_evict_ev) { cudaEventDestroy(I->cache_evict_ev); I->cache_evict_ev = nullptr; }
          cudaGetLastError();
        }
      }
    }
  }

  {
    const char* moe_cpu_env = std::getenv("SMIDDY_CPU_OFFLOAD_MOE");
    if (moe_cpu_env && std::string(moe_cpu_env) == "1") {
      I->cpu_offload_moe = true;
    } else if (moe_cpu_env && std::string(moe_cpu_env) == "0") {
      I->cpu_offload_moe = false;
    } else {
      I->cpu_offload_moe = I->cpu_offload_gemv && (I->exp_cache_slots < I->max_top_k);
    }
  }
  bool has_offloaded_dense = I->lm_head_proj.offloaded;
  for (int li = 0; li < mc.num_layers && !has_offloaded_dense; ++li) {
    const auto& L = I->layers[li];
    if (L.q_proj.offloaded || L.k_proj.offloaded || L.v_proj.offloaded ||
        L.qkv_proj.offloaded || L.o_proj.offloaded ||
        L.gate_proj.offloaded || L.up_proj.offloaded || L.gate_up_proj.offloaded ||
        L.down_proj.offloaded) {
      has_offloaded_dense = true;
    }
  }
  if ((I->cpu_offload_gemv && has_offloaded_dense) ||
      (I->cpu_offload_moe && offloaded_moe_layers > 0)) {
    const size_t cpu_m = I->asst.enabled ? static_cast<size_t>(Impl::kMaxVerifyM) : 1ULL;
    size_t max_cpu_vec = cpu_m * std::max<size_t>(
        static_cast<size_t>(mc.hidden_size),
        std::max<size_t>(2ULL * static_cast<size_t>(I->max_ffn),
                         static_cast<size_t>(I->max_q_dim + 2 * I->max_kv_dim)));
    size_t max_cpu_mid = std::max<size_t>(
        cpu_m * static_cast<size_t>(I->max_ffn),
        static_cast<size_t>(std::max(1, I->max_top_k)) * static_cast<size_t>(I->max_ffn));
    if (cudaMallocHost(&I->h_cpu_in, max_cpu_vec * sizeof(uint16_t)) != cudaSuccess ||
        cudaMallocHost(&I->h_cpu_out, max_cpu_vec * sizeof(uint16_t)) != cudaSuccess) {
      set_err(err_buf, err_cap, "GenericEngine: OOM allocating pinned CPU offload bounce buffers");
      delete ge;
      return nullptr;
    }
    I->cpu_x_f32.assign(max_cpu_vec, 0.0f);
    I->cpu_y_f32.assign(max_cpu_vec, 0.0f);
    I->cpu_mid_f32.assign(max_cpu_mid, 0.0f);
    I->cpu_pool = std::make_unique<cpu::CpuThreadPool>(cpu::default_cpu_threads());
  }

  cudaStreamSynchronize(I->stream);
  std::fprintf(stderr,
               "[smiddy] GenericEngine loaded model_type=%s (%dL, prefix=%s, act=%s, kv_dtype=%s, tied_lm_head=%s): "
               "resident=%.2f GB, offloaded=%.2f GB, kv=%.2f GB, headroom=%.0f MiB, "
               "fused_qkv=%d, fused_dense_gu=%d, fused_moe_gu=%d, moe_res=%d, moe_off=%d, "
               "s6b_lin=%d, s6b_moe_gu=%d, s6b_moe_dn=%d, embed_mmap=%d, dense_async_dma=%d, "
               "cpu_offload_gemv=%d cpu_offload_moe=%d (threads=%d), decode_graph=%s(%d/%d), "
               "exp_lru_slots=%d (%.0f MiB), draft=%s(K=%d, dtype=%s, vram=%.2fGB)\n",
               mc.model_type.c_str(), mc.num_layers, base_pfx.c_str(), mc.hidden_act.c_str(),
               I->use_i8_kv ? "i8" : "bf16",
               I->use_tied_i8_lm_head ? "i8" : "bf16",
               static_cast<double>(resident_bytes) / 1e9,
               static_cast<double>(offloaded_bytes) / 1e9,
               static_cast<double>(total_kv_bytes) / 1e9,
               static_cast<double>(headroom_bytes) / (1024.0 * 1024.0),
               fused_qkv_layers, fused_dense_gu_layers, fused_moe_gu_layers,
               resident_moe_layers, offloaded_moe_layers,
               s6b_lin, s6b_moe_gu, s6b_moe_dn,
               embed_mmap ? 1 : 0,
               I->dense_async_dma ? 1 : 0,
               I->cpu_pool ? 1 : 0,
               I->cpu_offload_moe ? 1 : 0,
               I->cpu_pool ? I->cpu_pool->num_threads() : 0,
               I->use_full_decode_graph ? "full" : (I->use_prefix_decode_graph ? "prefix" : "off"),
               I->first_offload_layer, mc.num_layers,
               I->exp_cache_slots,
               static_cast<double>(I->exp_cache_slots) * static_cast<double>(I->exp_cache_stride) / (1024.0 * 1024.0),
               I->asst.enabled ? "gemma4_assistant" : "off",
               I->asst.enabled ? I->asst.draft_k : 0,
               I->asst.enabled ? (I->asst.use_i8 ? "i8" : "bf16") : "-",
               static_cast<double>(I->asst.vram_bytes) / 1e9);
  return ge;
}

int32_t GenericEngine::generate(
    const int32_t* prompt_ids,
    int32_t n_prompt,
    int32_t max_new_tokens,
    int32_t stop_eos,
    const SmiddySampleParams* sample,
    SmiddyTokenCb on_token,
    void* user_data,
    SmiddyStats* out_stats,
    char* err_buf,
    size_t err_cap) {
  auto* I = impl_;
  if (!I || !prompt_ids || n_prompt <= 0 || max_new_tokens < 0) {
    set_err(err_buf, err_cap, "GenericEngine::generate: invalid arguments");
    return -1;
  }
  auto t0 = std::chrono::steady_clock::now();
  std::mt19937_64 rng((sample && sample->seed != 0) ? sample->seed : 0x9e3779b97f4a7c15ULL);

  const bool is_sampling = (sample && sample->temperature > 0.0f);
  int pos = 0;
  while (pos < n_prompt) {
    int ch = std::min(Impl::kChunkM, n_prompt - pos);
    bool last = (pos + ch == n_prompt);
    cudaError_t ce = I->forward_chunk(prompt_ids + pos, ch, pos, last, /*greedy_fast=*/!is_sampling);
    if (ce != cudaSuccess) {
      set_err(err_buf, err_cap, std::string("GenericEngine prefill error: ") + cudaGetErrorString(ce));
      return -1;
    }
    pos += ch;
  }
  cudaStreamSynchronize(I->stream);
  auto t1 = std::chrono::steady_clock::now();

  int generated = 0;
  int hit_eos = 0;
  int draft_steps = 0;
  int total_accepted = 0;
  double draft_ms_sum = 0.0;
  double target_ms_sum = 0.0;
  int32_t next_tok = 0;
  if (max_new_tokens > 0) {
    cudaError_t ce = I->pick_next_token(sample, rng, &next_tok);
    if (ce != cudaSuccess) {
      set_err(err_buf, err_cap, std::string("GenericEngine sampling error: ") + cudaGetErrorString(ce));
      return -1;
    }
  }
  const bool use_spec = (I->asst.enabled && !is_sampling && pos >= 1 && max_new_tokens > 1);
  if (use_spec) {
    // Emit first token from prefill and seed assistant last_hidden with post-final_norm `h`.
    cudaError_t ce = cudaMemcpyAsync(I->asst.last_hidden, I->h, static_cast<size_t>(I->mc.hidden_size) * 2,
                                     cudaMemcpyDeviceToDevice, I->stream);
    if (ce != cudaSuccess) {
      set_err(err_buf, err_cap, std::string("GenericEngine assistant init error: ") + cudaGetErrorString(ce));
      return -1;
    }
    if (on_token && on_token(next_tok, user_data) != 0) {
      generated = 1;
    } else {
      generated = 1;
      if (stop_eos && I->mc.is_eos(next_tok)) hit_eos = 1;
    }
    int32_t draft_toks[Impl::kMaxVerifyM];
    int32_t v_toks[Impl::kMaxVerifyM];
    int32_t v_preds[Impl::kMaxVerifyM];
    while (!hit_eos && generated < max_new_tokens && pos < I->cfg.max_ctx - 1) {
      int k_step = std::min({I->asst.draft_k, max_new_tokens - generated - 1, I->cfg.max_ctx - 1 - pos});
      if (k_step <= 0) {
        ce = I->forward_decode_fast(next_tok, pos);
        if (ce == cudaSuccess) ce = I->pick_next_token(sample, rng, &next_tok);
        if (ce != cudaSuccess) {
          set_err(err_buf, err_cap, std::string("GenericEngine decode error: ") + cudaGetErrorString(ce));
          return -1;
        }
        if (on_token && on_token(next_tok, user_data) != 0) break;
        ++generated;
        ++pos;
        if (stop_eos && I->mc.is_eos(next_tok)) hit_eos = 1;
        break;
      }
      auto td0 = std::chrono::steady_clock::now();
      ce = I->run_assistant_draft(next_tok, pos, k_step, draft_toks);
      auto td1 = std::chrono::steady_clock::now();
      if (ce != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("GenericEngine assistant draft error: ") + cudaGetErrorString(ce));
        return -1;
      }
      v_toks[0] = next_tok;
      for (int i = 0; i < k_step; ++i) v_toks[1 + i] = draft_toks[i];
      const int M = 1 + k_step;
      auto tt0 = std::chrono::steady_clock::now();
      ce = I->forward_verify_batch(v_toks, M, pos, v_preds);
      auto tt1 = std::chrono::steady_clock::now();
      if (ce != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("GenericEngine verify error: ") + cudaGetErrorString(ce));
        return -1;
      }
      draft_ms_sum += std::chrono::duration<double, std::milli>(td1 - td0).count();
      target_ms_sum += std::chrono::duration<double, std::milli>(tt1 - tt0).count();
      ++draft_steps;

      int n_acc = 0;
      while (n_acc < k_step && v_preds[n_acc] == draft_toks[n_acc]) ++n_acc;
      total_accepted += (n_acc + 1);

      bool stopped = false;
      for (int i = 0; i < n_acc; ++i) {
        if (on_token && on_token(draft_toks[i], user_data) != 0) { stopped = true; break; }
        ++generated;
        if (stop_eos && I->mc.is_eos(draft_toks[i])) { hit_eos = 1; stopped = true; break; }
        if (generated >= max_new_tokens) { stopped = true; break; }
      }
      if (!stopped) {
        int32_t bonus = v_preds[n_acc];
        if (on_token && on_token(bonus, user_data) != 0) {
          stopped = true;
        } else {
          ++generated;
          if (stop_eos && I->mc.is_eos(bonus)) { hit_eos = 1; stopped = true; }
        }
        next_tok = bonus;
      }
      pos += (n_acc + 1);
      if (stopped) break;
      ce = cudaMemcpyAsync(I->asst.last_hidden,
                           I->h + static_cast<size_t>(n_acc) * I->mc.hidden_size,
                           static_cast<size_t>(I->mc.hidden_size) * 2,
                           cudaMemcpyDeviceToDevice, I->stream);
      if (ce != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("GenericEngine hidden copy error: ") + cudaGetErrorString(ce));
        return -1;
      }
    }
  } else {
    while (generated < max_new_tokens && pos < I->cfg.max_ctx) {
      if (on_token && on_token(next_tok, user_data) != 0) break;
      ++generated;
      if (stop_eos && I->mc.is_eos(next_tok)) {
        hit_eos = 1;
        break;
      }
      if (generated >= max_new_tokens) break;
      cudaError_t ce = is_sampling
          ? I->forward_chunk(&next_tok, 1, pos, true, /*greedy_fast=*/false)
          : I->forward_decode_fast(next_tok, pos);
      if (ce == cudaSuccess) ce = I->pick_next_token(sample, rng, &next_tok);
      if (ce != cudaSuccess) {
        set_err(err_buf, err_cap, std::string("GenericEngine decode error: ") + cudaGetErrorString(ce));
        return -1;
      }
      ++pos;
    }
  }
  auto t2 = std::chrono::steady_clock::now();
  if (out_stats) {
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->prompt_tokens = n_prompt;
    out_stats->generated_tokens = generated;
    out_stats->draft_steps = draft_steps;
    out_stats->hit_eos = hit_eos;
    out_stats->prefill_s = std::chrono::duration<double>(t1 - t0).count();
    out_stats->decode_s = std::chrono::duration<double>(t2 - t1).count();
    if (draft_steps > 0) {
      out_stats->avg_accept = static_cast<double>(total_accepted) / static_cast<double>(draft_steps);
      out_stats->avg_draft_ms = draft_ms_sum / static_cast<double>(draft_steps);
      out_stats->avg_target_ms = target_ms_sum / static_cast<double>(draft_steps);
    }
  }
  return 0;
}

}  // namespace smiddy
