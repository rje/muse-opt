#include "smiddy/weight_archive.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int g_checks = 0;

static void check(bool cond, const char* msg) {
  ++g_checks;
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static bool approx(float a, float b, float tol = 1e-4f) {
  return std::fabs(a - b) <= tol;
}

static void write_safetensors(
    const fs::path& path,
    const std::string& header_json,
    const std::vector<uint8_t>& payload) {
  uint64_t hlen = header_json.size();
  std::ofstream ofs(path, std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(&hlen), 8);
  ofs.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
  ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

static void write_text(const fs::path& path, const std::string& txt) {
  std::ofstream ofs(path, std::ios::binary);
  ofs.write(txt.data(), static_cast<std::streamsize>(txt.size()));
}

int main() {
  fs::path tmp = fs::temp_directory_path() / "smiddy_weight_archive_test";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp, ec);

  // Test 1: Single-file .safetensors with __metadata__ (Glimmer 1.0 custom tap layers)
  {
    fs::path f1 = tmp / "glimmer10.safetensors";
    std::vector<uint8_t> data = {1, 2, 3, 4, 5, 6, 7, 8};
    std::string hdr = R"({"__metadata__":{"weight_layout":"smiddy_v1","num_layers":"52","hidden_size":"6656","ffn_dim":"19968","num_heads":"32","num_kv_heads":"2","head_dim":"128","vocab_size":"202048","draft_tap_layers":"1,13,25,37,49"},"t0":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}})";
    write_safetensors(f1, hdr, data);
    smiddy::WeightArchive ar;
    std::string err;
    check(ar.open(f1.string(), &err), "open single safetensors");
    check(ar.num_shards() == 1, "single shard count");
    smiddy::ModelConfig mc;
    check(smiddy::ModelConfig::from_archive(ar, &mc, &err), "ModelConfig from single safetensors");
    check(mc.draft_tap_layers.size() == 5 && mc.draft_tap_layers[0] == 1 && mc.draft_tap_layers[4] == 49, "Glimmer 1.0 tap layers");
    check(mc.vocab_padded == 202112, "vocab_padded rounded up to 128");
  }

  // Test 2: Sharded 2-file safetensors directory + index.json + config.json
  {
    fs::path dir = tmp / "sharded_gemma4";
    fs::create_directories(dir, ec);
    std::vector<uint8_t> p0 = {10, 20, 30, 40};
    std::vector<uint8_t> p1 = {50, 60, 70, 80, 90, 100};
    write_safetensors(dir / "model-00001-of-00002.safetensors",
                      R"({"a.weight":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})", p0);
    write_safetensors(dir / "model-00002-of-00002.safetensors",
                      R"({"b.weight":{"dtype":"U8","shape":[6],"data_offsets":[0,6]}})", p1);
    write_text(dir / "model.safetensors.index.json",
               R"({"metadata":{"total_size":10},"weight_map":{"a.weight":"model-00001-of-00002.safetensors","b.weight":"model-00002-of-00002.safetensors"}})");
    write_text(dir / "config.json", R"({
      "text_config": {
        "model_type": "gemma4_text",
        "num_hidden_layers": 60,
        "hidden_size": 5376,
        "intermediate_size": 21504,
        "num_attention_heads": 32,
        "num_key_value_heads": 16,
        "num_global_key_value_heads": 4,
        "head_dim": 256,
        "global_head_dim": 512,
        "vocab_size": 262144,
        "sliding_window": 1024,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "hidden_activation": "gelu_pytorch_tanh",
        "attention_k_eq_v": true,
        "tie_word_embeddings": true,
        "eos_token_id": [1, 106],
        "max_position_embeddings": 262144,
        "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
        "rope_parameters": {
          "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
          "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}
        }
      }
    })");

    for (const auto& open_path : {dir, dir / "model.safetensors.index.json"}) {
      smiddy::WeightArchive ar;
      std::string err;
      check(ar.open(open_path.string(), &err), "open sharded dir/index");
      check(ar.format() == smiddy::ArchiveFormat::SafetensorsDir, "format SafetensorsDir");
      check(ar.num_shards() == 2, "two shards");
      check(ar.has_config_json(), "loaded config.json");
      const uint8_t* a = ar.require_tensor("a.weight", 4, &err);
      const uint8_t* b = ar.require_tensor("b.weight", 6, &err);
      check(a && std::memcmp(a, p0.data(), 4) == 0, "shard 0 bytes exact");
      check(b && std::memcmp(b, p1.data(), 6) == 0, "shard 1 bytes exact");
      smiddy::ModelConfig mc;
      check(smiddy::ModelConfig::from_archive(ar, &mc, &err), "ModelConfig from Gemma 4 config.json");
      check(mc.model_type == "gemma4_text", "gemma4 model_type");
      check(mc.num_layers == 60 && mc.hidden_size == 5376 && mc.ffn_dim == 21504, "gemma4 dims");
      check(mc.head_dim == 256 && mc.layer_head_dim(0) == 256 && mc.layer_head_dim(5) == 512, "gemma4 head dims");
      check(mc.num_kv_heads == 16 && mc.layer_kv_heads(0) == 16 && mc.layer_kv_heads(5) == 4, "gemma4 kv heads");
      check(!mc.is_global_layer(0) && mc.is_global_layer(5), "gemma4 layer_types");
      check(mc.k_eq_v && mc.tie_word_embeddings && !mc.has_og, "gemma4 flags");
      check(mc.hidden_act == "gelu_pytorch_tanh", "gemma4 gelu");
      check(approx(mc.logit_softcap, 30.0f) && approx(mc.rope_theta, 10000.0f) && approx(mc.global_rope_theta, 1000000.0f), "gemma4 scalars");
      check(approx(mc.partial_rotary_factor, 0.25f), "gemma4 partial_rotary_factor");
      check(mc.eos_token_id == 1, "eos_token_id array first elem");
    }
  }

  // Test 3: Direct from_hf_config_json for Glimmer 1.0 and Qwen3.8-27B
  {
    smiddy::ModelConfig g10;
    std::string err;
    std::string j10 = R"({
      "text_config": {
        "model_type": "muse_glimmer_text",
        "num_hidden_layers": 52,
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 202048,
        "sliding_window": 2048,
        "max_position_embeddings": 131072,
        "final_logit_softcapping": 20.0,
        "output_multiplier": 0.19611613513818404,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}
      }
    })";
    check(smiddy::ModelConfig::from_hf_config_json(j10, &g10, &err), "parse Glimmer 1.0 config");
    check(g10.max_position_embeddings == 131072 && g10.sliding_window == 2048 && g10.global_rope_theta == 0.0f, "Glimmer 1.0 ctx/NoPE");
    check(g10.has_og && g10.qkv_out_dim() == 8704, "Glimmer 1.0 qkv_out_dim");

    smiddy::ModelConfig q38;
    std::string j38 = R"({
      "text_config": {
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 64,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "vocab_size": 248320,
        "attn_output_gate": true,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 262144,
        "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention"],
        "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}
      }
    })";
    check(smiddy::ModelConfig::from_hf_config_json(j38, &q38, &err), "parse Qwen3.8-27B config");
    check(q38.num_layers == 64 && q38.hidden_size == 5120 && q38.head_dim == 256, "Qwen3.8 dims");
    check(q38.is_linear_layer(0) && !q38.is_global_layer(0) && q38.is_global_layer(3), "Qwen3.8 hybrid layer_types");
    check(q38.has_og && !q38.has_post_norm && approx(q38.partial_rotary_factor, 0.25f) && approx(q38.rope_theta, 10000000.0f), "Qwen3.8 flags");
    check(q38.vocab_padded == 248320, "Qwen3.8 vocab_padded");

    smiddy::ModelConfig g4;
    std::string j4 = R"({
      "text_config": {
        "model_type": "gemma4_text",
        "num_hidden_layers": 60,
        "hidden_size": 5376,
        "intermediate_size": 21504,
        "num_attention_heads": 32,
        "num_key_value_heads": 16,
        "num_global_key_value_heads": 4,
        "head_dim": 256,
        "global_head_dim": 512,
        "vocab_size": 262144,
        "sliding_window": 1024,
        "expert_intermediate_size": null,
        "num_experts": null,
        "top_k_experts": null,
        "attention_k_eq_v": true,
        "tie_word_embeddings": true,
        "final_logit_softcapping": 30.0,
        "hidden_activation": "gelu_pytorch_tanh",
        "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
        "rope_parameters": {
          "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
          "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}
        }
      }
    })";
    check(smiddy::ModelConfig::from_hf_config_json(j4, &g4, &err), "parse Gemma 4 31B config");
    check(g4.num_experts == 0 && g4.num_experts_per_tok == 0 && g4.moe_intermediate_size == 0, "Gemma 4 null MoE fields");
    check(g4.layer_head_dim(0) == 256 && g4.layer_head_dim(5) == 512, "Gemma 4 dual head_dim");
    check(g4.layer_kv_heads(0) == 16 && g4.layer_kv_heads(5) == 4, "Gemma 4 dual kv_heads");
    check(g4.k_eq_v && g4.tie_word_embeddings && g4.use_v_norm && g4.use_layer_scalar && g4.proportional_rope, "Gemma 4 flags");
    check(approx(g4.attn_scale, 1.0f) && approx(g4.logit_softcap, 30.0f) && approx(g4.embed_scale, std::sqrt(5376.0f)), "Gemma 4 scales");
  }

  // Test 4: Companion DFlash1 assistant config.json parsing
  {
    fs::path ddir = tmp / "glimmer10_assistant";
    fs::create_directories(ddir, ec);
    std::vector<uint8_t> d0 = {1, 2, 3, 4};
    write_safetensors(ddir / "model.safetensors",
                      R"({"encoder.fc.weight_scale_2":{"dtype":"F32","shape":[],"data_offsets":[0,4]}})", d0);
    write_text(ddir / "config.json", R"({
      "model_type": "muse_glimmer_assistant",
      "num_hidden_layers": 5,
      "hidden_size": 6656,
      "intermediate_size": 19968,
      "num_attention_heads": 32,
      "num_key_value_heads": 8,
      "head_dim": 128,
      "sliding_window": 2048,
      "mask_token_id": 201818,
      "rms_norm_eps": 1e-5,
      "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
      "target_layer_ids": [1, 13, 25, 37, 49]
    })");
    smiddy::WeightArchive dar;
    std::string err;
    check(dar.open(ddir.string(), &err), "open assistant dir");
    smiddy::ModelConfig mc;
    mc.draft_rope_theta = 10000.0f;
    mc.draft_tap_layers = {0};
    check(smiddy::parse_draft_config(dar, &mc, &err), "parse_draft_config");
    check(mc.draft_layers == 5 && mc.draft_hidden_size == 6656 && mc.draft_ffn_dim == 19968, "draft dims");
    check(mc.draft_heads == 32 && mc.draft_kv_heads == 8 && mc.draft_head_dim == 128, "draft attn dims");
    check(mc.draft_window == 2048 && mc.draft_mask_token_id == 201818, "draft window/mask");
    check(approx(mc.draft_norm_eps, 1e-5f, 1e-7f) && approx(mc.draft_rope_theta, 500000.0f, 1.0f), "draft eps/rope_theta");
    check(mc.draft_tap_layers.size() == 5 &&
          mc.draft_tap_layers[0] == 2 && mc.draft_tap_layers[1] == 14 &&
          mc.draft_tap_layers[2] == 26 && mc.draft_tap_layers[3] == 38 &&
          mc.draft_tap_layers[4] == 50, "draft target_layer_ids mapped to +1");
    check(dar.shard_path(0) == (ddir / "model.safetensors").string(), "shard_path(0) matches");
    check(dar.shard_path(99).empty(), "shard_path(oob) empty");
    const auto* ti = dar.find("encoder.fc.weight_scale_2");
    check(ti != nullptr && ti->shard_idx == 0, "tensor shard_idx populated");
    dar.advise_dontneed_range(dar.data_ptr(*ti), ti->nbytes);
    check(!smiddy::archive_has_embedded_draft(dar), "archive_has_embedded_draft false without draft.fc");
  }

  // Test 5: Embedded draft detection for PyTorch-parametrized Glimmer 1.5 .ptd / safetensors layout
  {
    fs::path eddir = tmp / "glimmer15_embedded_draft";
    fs::create_directories(eddir, ec);
    std::vector<uint8_t> d0 = {1, 2, 3, 4};
    write_safetensors(
        eddir / "model.safetensors",
        R"({"draft.fc.parametrizations.weight.original0":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})", d0);
    smiddy::WeightArchive ear;
    std::string err;
    check(ear.open(eddir.string(), &err), "open embedded draft dir");
    check(smiddy::archive_has_embedded_draft(ear), "archive_has_embedded_draft true for parametrized draft.fc");
  }

  fs::remove_all(tmp, ec);
  std::printf("PASS: weight_archive_test (%d checks)\n", g_checks);
  return 0;
}
