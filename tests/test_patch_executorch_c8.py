"""Unit tests for Wave 2 runtime patcher (scripts/patch_executorch_c8.py)."""

from __future__ import annotations

import importlib.util
import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[1]
PATCHER_PATH = ROOT / "scripts" / "patch_executorch_c8.py"


def _load_c8():
    spec = importlib.util.spec_from_file_location("patch_executorch_c8", PATCHER_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_patch_cuda_backend_c8_and_idempotency():
    c8 = _load_c8()
    src = """#include <cstdio>
      // device_type above is only metadata. Also verify the storage actually
      // lives in CUDA device memory, so a CUDA-typed tensor that is secretly
      // backed by host memory is caught here instead of corrupting the run.
      cudaPointerAttributes attributes{};
      const cudaError_t attr_err =
          cudaPointerGetAttributes(&attributes, data_ptr);
      gerr = cudaGraphInstantiate(
          &handle->cuda_graph_state.graph_exec,
          handle->cuda_graph_state.graph,
          cudaGraphInstantiateFlagAutoFreeOnLaunch);
"""
    out = c8.patch_cuda_backend_c8(src)
    assert "#include <cstdlib>" in out
    assert "MUSE_OPT_NO_GRAPH_AUTOFREE" in out
    assert "MUSE_OPT_SKIP_PTR_ATTR_CHECK" in out
    assert "no_graph_autofree ? 0 : cudaGraphInstantiateFlagAutoFreeOnLaunch" in out
    assert c8.patch_cuda_backend_c8(out) == out


def test_patch_dflash_header_c8_and_idempotency():
    c8 = _load_c8()
    hdr = """  bool verify(
      const RawStep& step,
      const std::vector<batching::SessionId>& owners,
      const std::vector<std::int64_t>& candidates,
      std::vector<std::int64_t>& results);
  bool prompt_lookup_ = false;
  std::uint64_t prompt_lookup_hits_ = 0;
  std::uint64_t prompt_lookup_misses_ = 0;
 private:
  void* device_ = nullptr;
  std::size_t capacity_ = 0;
};
"""
    out = c8.patch_dflash_header_c8(hdr)
    assert "int step_proposals = 0" in out
    assert "no_per_step_shrink_" in out
    assert "lookup_max_proposals_" in out
    assert "pinned_host_" in out
    assert c8.patch_dflash_header_c8(out) == out


def test_patch_dflash_cpp_c8_and_idempotency():
    c8 = _load_c8()
    cpp = """DeviceStaging::~DeviceStaging() {
  if (device_) {
    free_on(caller_stream(), device_);
  }
}
  std::vector<void*> pointers;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    auto* destination = static_cast<std::uint8_t*>(device_) + offsets[i];
    if (cudaMemcpyAsync(
            destination,
            parts[i].first,
            parts[i].second,
            cudaMemcpyHostToDevice,
            static_cast<cudaStream_t>(stream)) != cudaSuccess) {
      return std::nullopt;
    }
    pointers.push_back(destination);
  }
  const auto stream = ::executorch::extension::cuda::getCallerStream().value_or(
      cudaStreamPerThread);
  return cudaMemcpyAsync(
             destination,
             tensor.const_data_ptr(),
             bytes,
             cudaMemcpyDeviceToHost,
             stream) == cudaSuccess &&
      cudaStreamSynchronize(stream) == cudaSuccess;
  if (prompt_lookup_) {
    ET_LOG(Error, "[muse-opt C7] hybrid prompt-lookup speculation ENABLED");
  }
bool MuseGlimmerCudaDFlashExecutor::verify(
    const RawStep& step,
    const std::vector<SessionId>& owners,
    const std::vector<std::int64_t>& candidates,
    std::vector<std::int64_t>& results) {
  const int width = proposals_ + 1;
          if (m_end >= 3 && m_end + 4 < hn &&
              m_end + 1 + static_cast<std::size_t>(proposals_) <= hn &&
              hist[m_end - 3] == hist[hn - 3] &&
              hist[m_end - 2] == hist[hn - 2] &&
              hist[m_end - 1] == hist[hn - 1] &&
              hist[m_end] == anchors[0]) {
            std::vector<Token> prop;
            prop.reserve(static_cast<std::size_t>(proposals_));
            for (int pj = 0; pj < proposals_; ++pj) {
              prop.push_back(hist[m_end + 1 + static_cast<std::size_t>(pj)]);
            }
            proposals.push_back(std::move(prop));
            used_lookup = true;
    const int width = proposals_ + 1;
    for (std::size_t i = 0; i < owners.size(); ++i) {
      const auto& state = sessions_.at(owners[i]);
      starts.push_back(state.frontier);
      for (int j = 0; j < width; ++j) {
        verification.tokens.push_back(
            j == 0 ? anchors[i] : proposals[i][j - 1]);
        verification.positions.push_back(state.frontier + j);
        verification.seq_ids.push_back(state.target_id);
        verification.logit_indices.push_back(verification.tokens.size() - 1);
        candidates.push_back(verification.tokens.back());
      }
    }
    std::vector<std::int64_t> verdicts;
    if (!verify(verification, owners, candidates, verdicts)) {
      return DraftStatus::Failed;
    }
    if (!used_lookup) {
      for (const auto owner : owners) {
      stats_.proposed += proposals_;
"""
    out = c8.patch_dflash_cpp_c8(cpp)
    assert "MUSE_OPT_PINNED_IO" in out
    assert "cudaHostAlloc" in out
    assert "MUSE_OPT_NO_PER_STEP_SHRINK" in out
    assert "MUSE_OPT_LOOKUP_PROPOSALS" in out
    assert "stats_.proposed += proposals[i].size();" in out
    assert c8.patch_dflash_cpp_c8(out) == out
