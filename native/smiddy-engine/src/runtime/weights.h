#pragma once

#include "runtime/types.h"
#include "smiddy/smiddy_engine_c.h"

#include <random>
#include <string>
#include <vector>

namespace smiddy::runtime {

struct RuntimeContext;

void set_w4a4_build_mode(bool enabled);
bool get_w4a4_build_mode();
void set_w4a8_build_mode(bool enabled);
bool get_w4a8_build_mode();

__nv_bfloat16* load_bf16_tensor(
    const WeightArchive& ar,
    const std::string& name,
    size_t expected_elems,
    cudaStream_t st,
    char* err_buf,
    size_t err_cap);

__nv_bfloat16* load_bf16_tensor_opt(
    const WeightArchive& ar,
    const std::string& name,
    size_t expected_elems,
    cudaStream_t st,
    bool* ok,
    char* err_buf,
    size_t err_cap);

float* load_scalar_f32_opt(
    const WeightArchive& ar,
    const std::string& name,
    cudaStream_t st,
    bool* ok,
    char* err_buf,
    size_t err_cap);

uint64_t estimate_proj_bytes(
    const WeightArchive& ar, const std::string& prefix, int N, int K);

bool load_quantized_nvfp4_proj_raw(
    const uint8_t* raw_data,
    bool is_f32,
    int N,
    int K,
    cudaStream_t st,
    LinearProj& out,
    uint64_t* resident_bytes,
    char* err_buf,
    size_t err_cap);

bool load_quantized_nvfp4_fused_proj_raw(
    const uint8_t* raw0,
    bool is_f32_0,
    int N0,
    const uint8_t* raw1,
    bool is_f32_1,
    int N1,
    int K,
    cudaStream_t st,
    LinearProj& out,
    uint64_t* resident_bytes,
    char* err_buf,
    size_t err_cap);

struct WeightSlice {
  int full_N = 0;
  int full_K = 0;
  std::vector<std::pair<int, int>> row_ranges;  // list of (n_off, n_len); empty => [0, full_N)
  int k_off = 0;
  int k_len = 0;  // 0 => [0, full_K)
  bool load_bias = true;
};

bool load_linear_proj_sliced(
    const WeightArchive& ar,
    const std::string& prefix,
    const WeightSlice& slice,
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
    size_t err_cap);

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
    size_t err_cap);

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
    size_t err_cap);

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
    size_t err_cap,
    int ep_begin = 0,
    int ep_end = -1);

cudaError_t run_linear(
    RuntimeContext& ctx,
    const LinearProj& proj,
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int M);

bool can_w4a4_linear(
    const RuntimeContext& ctx,
    const LinearProj& proj,
    int M);

cudaError_t quant_w4a4_input(
    RuntimeContext& ctx,
    const __nv_bfloat16* in,
    int M,
    int K);

cudaError_t run_linear_w4a4_prequant(
    RuntimeContext& ctx,
    const LinearProj& proj,
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int M,
    bool input_is_quantized);

cudaError_t run_expert_proj(
    RuntimeContext& ctx,
    const MoEBlock& moe,
    int e,
    int kind,  // 0=gate, 1=up, 2=down, 3=fused gate_up
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int M);

cudaError_t prefetch_dense_nvfp4(
    RuntimeContext& ctx, const LinearProj& p, int slot);

cudaError_t run_prefetched_nvfp4(
    RuntimeContext& ctx,
    const LinearProj& p,
    int slot,
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int M);

int32_t sample_logits_host(
    std::vector<float>& logits,
    const SmiddySampleParams& sp,
    std::mt19937_64& rng,
    const std::vector<uint8_t>* seen_tokens = nullptr);

}  // namespace smiddy::runtime
