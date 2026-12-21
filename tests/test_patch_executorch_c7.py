"""Unit tests for scripts/patch_executorch_c7.py and scripts/muse_dma_stage.cpp."""

from __future__ import annotations

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
PATCHER_PATH = ROOT / "scripts" / "patch_executorch_c7.py"
DMA_CPP_PATH = ROOT / "scripts" / "muse_dma_stage.cpp"


def _load_c7():
    spec = importlib.util.spec_from_file_location("patch_executorch_c7", PATCHER_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_patch_kv_cache_max_columns_and_idempotency():
    c7 = _load_c7()
    sample = "#include <algorithm>\n    if (live + 1 > columns_) {\n      target = std::max(live + 1, std::min(target, max_growth_columns_));\n    }\n"
    out = c7.patch_cuda_kv_cache_max_columns(sample)
    assert "MUSE_OPT_KV_MAX_COLUMNS" in out
    assert "eff_max_cols = std::min(eff_max_cols, env_max_cols);" in out
    assert "#include <cstdlib>" in out
    assert c7.patch_cuda_kv_cache_max_columns(out) == out


def test_patch_dflash_prompt_lookup_and_idempotency():
    c7 = _load_c7()
    hdr = """    // [muse-opt B2] per-session binary bypass state (default disabled)
    float accept_ema = 4.0f;
    int bypass_steps = 0;
  };
  bool enable_draft_graph_ = true;
  bool session_bypass_ = false;
"""
    hdr_out = c7.patch_dflash_header_prompt_lookup(hdr)
    assert "token_history" in hdr_out
    assert "ngram_index" in hdr_out
    assert "prompt_lookup_hits_" in hdr_out
    assert c7.patch_dflash_header_prompt_lookup(hdr_out) == hdr_out

    cpp = """namespace {
// The Gumbel samplers serve every temperature; artifacts exported before them
  const char* sb = std::getenv("MUSE_OPT_SESSION_BYPASS");
  session_bypass_ = (sb && sb[0] == '1');
  if (call_event_) {
    (void)cudaEventDestroy(static_cast<cudaEvent_t>(call_event_));
  }
  state.hidden.truncate(*kept);
  state.frontier = position;
      std::vector<Token> predictions;
      if (!run_target(step, token_owners, predictions)) {
        return fail_batch(batch, out);
      }
    const auto status =
        draft(owners, anchors, fresh_context_, &proposals, hidden);
    if (status != DraftStatus::Ok) {
      return status;
    }
    for (const auto owner : owners) {
      sessions_.at(owner).hidden.truncate(0);
    }
    for (const auto owner : owners) {
      if (!sessions_.at(owner).hidden.shrink(
              block_ + 1,
              ::executorch::extension::cuda::getCallerStream().value_or(
                  cudaStreamPerThread))) {
        return DraftStatus::Failed;
      }
    }
      state.frontier = committed;
      // Pending decode consumes Input's already-emitted token; preamble mode
"""
    cpp_out = c7.patch_dflash_cpp_prompt_lookup(cpp)
    assert "pack_4gram_key" in cpp_out
    assert "record_history_tokens" in cpp_out
    assert "MUSE_OPT_PROMPT_LOOKUP" in cpp_out
    assert "if (!used_lookup)" in cpp_out
    assert c7.patch_dflash_cpp_prompt_lookup(cpp_out) == cpp_out


def test_patch_dma_registry_and_interposer_file():
    c7 = _load_c7()
    mem = """#include <executorch/backends/cuda/runtime/shims/memory.h>
} // extern "C"

} // namespace executorch::backends::cuda
"""
    mem_out = c7.patch_shims_memory_dma_registry(mem)
    assert "muse_opt_dma_register_weight" in mem_out
    assert "muse_opt_dma_get_weights" in mem_out
    assert "muse_opt_dma_clear_weights" in mem_out
    assert c7.patch_shims_memory_dma_registry(mem_out) == mem_out

    wc = """#include <executorch/backends/cuda/runtime/cuda_weight_cache.h>
    const bool want_host_mapped =
        matches_csv_patterns(host_mapped_env, entry.fqn) && !too_small_for_hm;
      ET_LOG(
          Error,
          "[muse-opt C2] host-mapped '%s' (%.2f MiB)",
          entry.fqn.c_str(),
          size_mb);
"""
    wc_out = c7.patch_weight_cache_dma_register(wc)
    assert "muse_opt_dma_register_weight(" in wc_out
    assert "embed_tokens" in wc_out
    assert "lm_head" in wc_out
    assert "keep_vram_explicit" in wc_out
    assert "MUSE_OPT_KEEP_VRAM_PATTERNS" in wc_out
    assert c7.patch_weight_cache_dma_register(wc_out) == wc_out

    dma = DMA_CPP_PATH.read_text(encoding="utf-8")
    assert "cuLaunchKernel" in dma
    assert "cuGetProcAddress_v2" in dma
    assert "cuStreamEndCapture" in dma
    assert "cuFuncGetParamInfo" in dma
    assert "num_params" in dma
    assert "dlopen(\"libcuda.so.1\"" in dma
    assert "muse_opt_dma_get_weights" in dma
