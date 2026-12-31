#pragma once

#include "smiddy/platform_fs.h"
#include "smiddy/ptd_loader.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace smiddy {

enum class ArchiveFormat {
  None,
  Ptd,
  Safetensors,
  SafetensorsDir,
};

struct TensorInfo {
  std::string name;
  std::string dtype;  // "F32", "BF16", "F16", "U8", "I8", "F8_E4M3", "I32", etc. ("" for legacy .ptd)
  std::vector<int64_t> shape;
  uint64_t file_offset = 0;  // Absolute byte offset from start of shard file.
  uint64_t nbytes = 0;
  size_t shard_idx = 0;
};

// Unified zero-dependency mmap reader supporting single-file `.safetensors`,
// sharded HuggingFace `.safetensors` directories (`model.safetensors.index.json` +
// `config.json`), and legacy ExecuTorch `.ptd` files.
class WeightArchive {
 public:
  bool open(const std::string& path, std::string* err = nullptr);
  void close() noexcept;
  void advise_dontneed(
      const std::vector<std::pair<const void*, size_t>>& keep_ranges = {}) const noexcept;
  void advise_dontneed_range(const void* ptr, size_t bytes) const noexcept;

  bool is_open() const noexcept { return format_ != ArchiveFormat::None; }
  ArchiveFormat format() const noexcept { return format_; }
  const char* format_name() const noexcept;
  uint64_t file_size() const noexcept;
  size_t num_shards() const noexcept { return st_shards_.size(); }
  const std::string& shard_path(size_t shard_idx) const noexcept;
  bool has_config_json() const noexcept { return !config_json_.empty(); }
  const std::string& config_json() const noexcept { return config_json_; }

  const std::vector<TensorInfo>& entries() const noexcept { return entries_; }
  const std::unordered_map<std::string, std::string>& metadata_map() const noexcept {
    return metadata_;
  }

  const TensorInfo* find(std::string_view name) const noexcept;
  const TensorInfo* find_any(std::initializer_list<std::string_view> names) const noexcept;

  const uint8_t* data_ptr(const TensorInfo& info) const noexcept;
  const uint8_t* require_tensor(
      std::string_view name, uint64_t expected_bytes, std::string* err = nullptr) const noexcept;
  const uint8_t* require_tensor_any(
      std::initializer_list<std::string_view> names,
      uint64_t expected_bytes,
      std::string* err = nullptr) const noexcept;

  // Typed __metadata__ accessors (return default when absent or unparseable).
  std::string meta_str(std::string_view key, const std::string& def = "") const;
  int64_t meta_int(std::string_view key, int64_t def) const;
  float meta_float(std::string_view key, float def) const;
  bool meta_bool(std::string_view key, bool def) const;
  std::vector<int> meta_int_list(std::string_view key, const std::vector<int>& def) const;

  static size_t dtype_item_size(std::string_view dtype) noexcept;

 private:
  bool open_safetensors(const std::string& path, std::string* err);
  bool open_safetensors_dir(const std::string& dir_path, std::string* err);
  bool load_safetensors_shard(const std::string& path, size_t shard_idx, std::string* err);

  ArchiveFormat format_ = ArchiveFormat::None;
  PtdArchive ptd_;
  std::vector<MappedFile> st_shards_;
  std::string config_json_;
  std::vector<TensorInfo> entries_;
  std::unordered_map<std::string, size_t> by_name_;
  std::unordered_map<std::string, std::string> metadata_;
};

// Structured model hyperparameters parsed from `.safetensors` `__metadata__` or HF `config.json`
// (with Glimmer 1.5 defaults when opening legacy `.ptd` files).
struct ModelConfig {
  std::string model_type = "muse_glimmer_text";
  int num_layers = 52;
  int hidden_size = 6656;
  int ffn_dim = 19968;
  int num_heads = 32;
  int num_kv_heads = 2;
  int head_dim = 128;
  int global_head_dim = 0;          // 0 => same as head_dim (Gemma 4 = 512)
  int num_global_kv_heads = 0;      // 0 => same as num_kv_heads (Gemma 4 = 4)
  int vocab_size = 202048;
  int vocab_padded = 202112;
  int sliding_window = 2048;
  int max_position_embeddings = 1048576;
  int global_layer_period = 4;
  float norm_eps = 1e-5f;
  float post_norm_eps = 1e-8f;
  float rope_theta = 500000.0f;
  float global_rope_theta = 0.0f;   // 0 => NoPE on global layers (Gemma 4 = 1e6, Qwen3.8 = 1e7)
  float partial_rotary_factor = 1.0f;
  float qk_scale_factor = 3.87f;
  float attn_scale = 0.0f;          // 0 => 1/sqrt(head_dim), Gemma 4 = 1.0f
  float embed_scale = 1.0f;         // Gemma 4 = sqrt(hidden_size)
  float output_multiplier = 0.19611613513f;
  float logit_softcap = 20.0f;
  std::string hidden_act = "silu";
  bool has_og = true;
  bool has_post_norm = true;
  bool k_eq_v = false;
  bool use_v_norm = false;
  bool use_layer_scalar = false;
  bool proportional_rope = false;
  bool tie_word_embeddings = false;
  int num_experts = 0;
  int num_experts_per_tok = 0;
  int moe_intermediate_size = 0;
  bool norm_topk_prob = true;
  // Qwen4 hybrid MoE fields (zero/false defaults leave existing models untouched).
  bool norm_1plus = false;
  bool has_attn_output_gate = false;
  int hc_count = 1;
  int hc_lowrank = 0;
  int shared_expert_intermediate_size = 0;
  int linear_conv_kernel_dim = 4;
  int linear_key_head_dim = 0;
  int linear_num_key_heads = 0;
  int linear_value_head_dim = 0;
  int linear_num_value_heads = 0;
  std::string output_gate_type;
  std::vector<int> ple_layer_ids;
  int ple_embed_dim = 0;
  int ple_conv_kernel_size = 4;
  int ngram_size = 3;
  int heads_per_ngram = 8;
  int split_ngram_parts = 128;
  int indexer_n_heads = 0;
  int indexer_kv_heads = 0;
  int indexer_head_dim = 0;
  int indexer_budget = 0;
  int indexer_compress_ratio = 0;
  std::vector<std::string> layer_types;
  int eos_token_id = 200001;
  std::vector<int> eos_token_ids;
  int eot_token_id = 200008;
  int image_start_token_id = 200080;
  int image_end_token_id = 200081;
  int patch_token_id = 200092;

  // Source packing modes for pre-packed Marlin weights (0=W4A16, 1=W4A8, 2=W4A4).
  int qkv_marlin_mode = 1;
  int o_marlin_mode = 0;
  int mlp_marlin_mode = 2;
  int lm_head_marlin_mode = 1;
  int draft_down_marlin_mode = 0;

  // DFlash2 drafter hyperparameters.
  int draft_layers = 5;
  int draft_hidden_size = 6656;
  int draft_ffn_dim = 19968;
  int draft_heads = 32;
  int draft_kv_heads = 8;
  int draft_head_dim = 128;
  int draft_window = 2048;
  int draft_mask_token_id = 201818;
  int draft_selector_rank = 256;
  float draft_norm_eps = 1e-5f;
  float draft_rope_theta = 500000.0f;
  std::vector<int> draft_tap_layers = {2, 14, 26, 38, 50};

  std::string weight_layout;

  int q_dim() const noexcept { return num_heads * head_dim; }
  int kv_dim() const noexcept { return num_kv_heads * head_dim; }
  int qkv_out_dim() const noexcept { return q_dim() + 2 * kv_dim() + (has_og ? q_dim() : 0); }

  bool is_eos(int tok) const noexcept {
    if (!eos_token_ids.empty()) {
      for (int id : eos_token_ids) {
        if (id == tok) return true;
      }
      return false;
    }
    return tok == eos_token_id;
  }

  bool is_linear_layer(int layer_idx) const noexcept {
    return layer_idx >= 0 && layer_idx < static_cast<int>(layer_types.size()) &&
           layer_types[layer_idx] == "linear_attention";
  }

  bool is_global_layer(int layer_idx) const noexcept {
    if (!layer_types.empty() && layer_idx >= 0 && layer_idx < static_cast<int>(layer_types.size())) {
      return layer_types[layer_idx] == "full_attention";
    }
    if (global_layer_period <= 0) return false;
    return ((num_layers - layer_idx - 1) % global_layer_period) == 0;
  }

  int layer_head_dim(int layer_idx) const noexcept {
    return (is_global_layer(layer_idx) && global_head_dim > 0) ? global_head_dim : head_dim;
  }

  int layer_kv_heads(int layer_idx) const noexcept {
    return (is_global_layer(layer_idx) && num_global_kv_heads > 0) ? num_global_kv_heads : num_kv_heads;
  }

  static bool from_hf_config_json(const std::string& json_text, ModelConfig* out, std::string* err = nullptr);
  static bool from_archive(const WeightArchive& ar, ModelConfig* out, std::string* err = nullptr);
};

// Parses optional companion drafter `config.json` hyperparameters into `out->draft_*`.
// Maps 0-indexed `target_layer_ids` to 1-indexed hidden-state tap slots (`id + 1`).
bool parse_draft_config(const WeightArchive& draft_ar, ModelConfig* out, std::string* err = nullptr);

// Returns true when an archive contains an embedded DFlash/DFlash2 draft head in any
// supported serialization layout (pre-packed Marlin, raw qdata, PyTorch parametrized, or dense).
inline bool archive_has_embedded_draft(const WeightArchive& ar) noexcept {
  return ar.find_any({
             "draft.fc.b_pack",
             "draft.fc.qdata",
             "draft.fc.parametrizations.weight.original0",
             "draft.fc.weight",
         }) != nullptr;
}

// Structured vision encoder hyperparameters parsed from `.safetensors` `__metadata__`
// (with Glimmer 1.5 ViT defaults for legacy `.ptd` files).
struct VisionConfig {
  int num_layers = 50;
  int hidden_size = 1536;
  int num_heads = 16;
  int mlp_hidden = 8960;
  int adapter_dim = 4096;
  int text_dim = 6656;
  int patch_size = 14;
  int patch_temporal = 2;
  int downsample = 2;
  int sparse_factor = 4;
  int pos_grid_h = 32;
  int pos_grid_w = 32;
  float eps = 1e-5f;
  float rope_theta = 10000.0f;
  bool pos_emb_ij = true;

  static bool from_archive(const WeightArchive& ar, VisionConfig* out, std::string* err = nullptr);
};

}  // namespace smiddy
