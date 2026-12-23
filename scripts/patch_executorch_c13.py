#!/usr/bin/env python3
"""workers/c13 — Track A DFlash-2 Tree Verification runtime support.

Extends `scripts/patch_executorch_c12.py` with:
  1. `backends/cuda/runtime/cuda_kv_cache.h` & `cuda_kv_cache.cpp`:
     Add `compact_tree_slots(seq_id, base_pos, src_offsets, stream)` to
     `CudaKVCache` / `CudaBatchedSequenceCache` — in-place topological KV
     compaction (`r <= src_offsets[r]`, ring-wrap safe, coalesces contiguous
     runs when `columns_ == 1`).
  2. `backends/cuda/batching/cuda_executor.h` & `cuda_executor.cpp`:
     Discover optional `forward_tree_{M}` methods (`MUSE_OPT_TREE_VERIFY=0|64|128|auto`),
     load & CUDA-graph-capture ONLY the selected tree method (0 extra VRAM when
     disabled or on non-tree `.pte`), expose `tree_verify_width()`,
     `execute_tree_raw(...)`, and `compact_tree_kv(...)`. Also chunk
     `argmax_rows` when `rows > 64` if the exported `sample_argmax` is capped at 64.
  3. `examples/models/muse-glimmer/runtime/cuda_dflash_executor.h` & `.cpp`:
     - Add `HiddenSnapshot::copy_indexed_rows(...)` (coalesced D2D async copy).
     - Add CPU `build_beam_tree(...)` matching `exp_tree_verify_gonogo.py`
       (reads existing `first [1,steps,K]` / `scores [1,steps,K,K]`, no drafter re-export).
     - Add `draft_raw_tables(...)` copying ~17.3 KB D2H and skipping `dflash2_sample`.
     - In `speculate(...)`, when `owners.size()==1 && !used_lookup && selector_top_k_>0
       && tree_verify_width()>0 && frontier+tree_width<=max_context_` and greedy or
       coupled Gumbel, run full tree verify + in-place KV compaction + rewind.
     - Env knobs: `MUSE_OPT_TREE_VERIFY` (`0`/`off`/`64`/`128`/`auto`, default `auto`),
       `MUSE_OPT_TREE_TEMP` (default `1.0` for `M<=64`, `2.0` for `M>64`).

Usage:
  python3 scripts/patch_executorch_c13.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c12():
    p = pathlib.Path(__file__).with_name("patch_executorch_c12.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c12", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_cuda_kv_cache_h(src: str) -> str:
    marker = "// [muse-opt C13] compact_tree_slots"
    if marker in src:
        return src
    src = _replace_exact(
        src,
        """  virtual void set_max_growth_columns(int /*max_columns*/) {}""",
        f"""  virtual void set_max_growth_columns(int /*max_columns*/) {{}}

  {marker}
  // Compacts accepted speculative tree KV rows in-place at [base_pos, base_pos+M).
  // src_offsets must be strictly ascending with r <= src_offsets[r].
  virtual runtime::Error compact_tree_slots(
      int32_t /*seq_id*/,
      int /*base_pos*/,
      const std::vector<int>& /*src_offsets*/,
      cudaStream_t /*stream*/) {{
    return runtime::Error::NotSupported;
  }}""",
        "cuda_kv_cache.h.compact_tree_slots",
    )
    if "#include <vector>" not in src:
        src = _replace_exact(
            src,
            "#include <string_view>",
            "#include <string_view>\n#include <vector>",
            "cuda_kv_cache.h.include_vector",
        )
    return src


def patch_cuda_kv_cache_cpp(src: str) -> str:
    marker = "// [muse-opt C13] compact_tree_slots"
    if marker in src:
        return src
    src = _replace_exact(
        src,
        """  void set_max_growth_columns(int max_columns) override {
    std::lock_guard<std::mutex> guard(mutex_);
    max_growth_columns_ = max_columns;
  }""",
        f"""  void set_max_growth_columns(int max_columns) override {{
    std::lock_guard<std::mutex> guard(mutex_);
    max_growth_columns_ = max_columns;
  }}

  {marker}
  Error compact_tree_slots(
      int32_t seq_id,
      int base_pos,
      const std::vector<int>& src_offsets,
      cudaStream_t stream) override {{
    std::lock_guard<std::mutex> guard(mutex_);
    ET_CHECK_OR_RETURN_ERROR(
        !poisoned_ && !inflight_width_,
        InvalidState,
        "offgraph_kv: compact_tree_slots requires idle cache");
    const auto it = seqs_.find(seq_id);
    ET_CHECK_OR_RETURN_ERROR(
        it != seqs_.end() && !it->second.invalid,
        InvalidArgument,
        "offgraph_kv: compact_tree_slots unknown or invalid sequence");
    if (src_offsets.empty()) {{
      return Error::Ok;
    }}
    bool identity = true;
    for (size_t r = 0; r < src_offsets.size(); ++r) {{
      if (src_offsets[r] < static_cast<int>(r) ||
          src_offsets[r] >= max_write_ ||
          (r > 0 && src_offsets[r] <= src_offsets[r - 1])) {{
        return Error::InvalidArgument;
      }}
      if (src_offsets[r] != static_cast<int>(r)) {{
        identity = false;
      }}
    }}
    if (identity || !pool_.allocated()) {{
      return Error::Ok;
    }}
    const int col = it->second.column;
    const auto device = CUDAGuard::create(pool_.device());
    ET_CHECK_OK_OR_RETURN_ERROR(device.error());
    ET_CHECK_OK_OR_RETURN_ERROR(pool_.follow_previous_step(stream));
    const int64_t cap_rows = pool_.rows() / columns_;
    const size_t k_count = src_offsets.size();
    for (size_t index = 0; index < geometry_.layers.size(); ++index) {{
      const cache::LayerGeometry& layer = geometry_.layers[index];
      const bool ring = is_ring(layer);
      const int64_t ring_rows = std::min(layer_rows_[index], cap_rows);
      if (ring_rows <= 0) {{
        continue;
      }}
      const size_t slot = pool_.layer_row_bytes(index);
      const size_t pitch = slot * static_cast<size_t>(columns_);
      for (const bool value : {{false, true}}) {{
        auto* base = static_cast<uint8_t*>(pool_.layer_data(index, value));
        for (size_t r = 0; r < k_count; ) {{
          if (src_offsets[r] == static_cast<int>(r)) {{
            ++r;
            continue;
          }}
          const int64_t dst_row =
              ring ? ((static_cast<int64_t>(base_pos) + static_cast<int64_t>(r)) % ring_rows)
                   : (static_cast<int64_t>(base_pos) + static_cast<int64_t>(r));
          const int64_t src_row =
              ring ? ((static_cast<int64_t>(base_pos) + static_cast<int64_t>(src_offsets[r])) % ring_rows)
                   : (static_cast<int64_t>(base_pos) + static_cast<int64_t>(src_offsets[r]));
          size_t run = 1;
          if (columns_ == 1) {{
            while (r + run < k_count &&
                   src_offsets[r + run] == src_offsets[r] + static_cast<int>(run) &&
                   (!ring || (dst_row + static_cast<int64_t>(run) < ring_rows &&
                              src_row + static_cast<int64_t>(run) < ring_rows))) {{
              ++run;
            }}
          }}
          const cudaError_t err = cudaMemcpyAsync(
              base + static_cast<size_t>(dst_row) * pitch + static_cast<size_t>(col) * slot,
              base + static_cast<size_t>(src_row) * pitch + static_cast<size_t>(col) * slot,
              run * slot,
              cudaMemcpyDeviceToDevice,
              stream);
          if (err != cudaSuccess) {{
            (void)cudaStreamSynchronize(stream);
            ET_LOG(
                Error,
                "offgraph_kv: compact_tree_slots copy failed: %s",
                cudaGetErrorString(err));
            return Error::Internal;
          }}
          r += run;
        }}
      }}
    }}
    return pool_.mark_step_done(stream);
  }}""",
        "cuda_kv_cache.cpp.compact_tree_slots",
    )
    return src


def patch_cuda_executor_h(src: str) -> str:
    marker = "// [muse-opt C13] forward_tree_{M}"
    if marker in src:
        return src
    src = _replace_exact(
        src,
        """inline constexpr char kStaticMethodPrefix[] = "forward_";""",
        f"""inline constexpr char kStaticMethodPrefix[] = "forward_";
{marker}
inline constexpr char kTreeMethodPrefix[] = "forward_tree_";""",
        "cuda_executor.h.prefix",
    )
    src = _replace_exact(
        src,
        """  // Whether tokens are sampled on the device rather than on the host.
  bool samples_on_device() const {
    return has_sampler_;
  }""",
        """  // Whether tokens are sampled on the device rather than on the host.
  bool samples_on_device() const {
    return has_sampler_;
  }

  // [muse-opt C13] Speculative tree verification support.
  int tree_verify_width() const {
    return tree_method_ ? tree_method_->max_tokens : 0;
  }
  bool execute_tree_raw(
      std::int32_t seq_id,
      const std::vector<std::int64_t>& tokens,
      const std::vector<std::int64_t>& rope_pos,
      const std::vector<std::int64_t>& kv_pos,
      const std::vector<std::uint8_t>& tree_mask,
      const std::function<bool(const RawTargetOutput&)>& consume);
  ::executorch::runtime::Error compact_tree_kv(
      std::int32_t seq_id,
      int base_pos,
      const std::vector<int>& src_offsets,
      cudaStream_t stream) {
    return kv_->compact_tree_slots(seq_id, base_pos, src_offsets, stream);
  }""",
        "cuda_executor.h.methods",
    )
    src = _replace_exact(
        src,
        """  std::optional<EmbeddingsMethod> embeddings_method_;""",
        """  std::optional<EmbeddingsMethod> embeddings_method_;
  // [muse-opt C13] Optional selected forward_tree_{M} method.
  std::optional<ForwardMethod> tree_method_;
  std::uint64_t tree_calls_ = 0;""",
        "cuda_executor.h.fields",
    )
    return src


def patch_cuda_executor_cpp(src: str) -> str:
    marker = "// [muse-opt C13] forward_tree_{M}"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        """// The token count a static method's name carries: N for forward_{N}.
std::optional<int> static_method_width(std::string_view name) {""",
        f"""{marker}
std::optional<int> tree_method_width(std::string_view name) {{
  const std::string_view prefix = kTreeMethodPrefix;
  if (name.size() <= prefix.size() || name.substr(0, prefix.size()) != prefix) {{
    return std::nullopt;
  }}
  int width = 0;
  for (const char c : name.substr(prefix.size())) {{
    if (!std::isdigit(static_cast<unsigned char>(c)) ||
        width > (std::numeric_limits<int>::max() - 9) / 10) {{
      return std::nullopt;
    }}
    width = width * 10 + (c - '0');
  }}
  return width > 0 ? std::optional<int>(width) : std::nullopt;
}}

Result<int> validate_tree_method(const MethodMeta& meta, const char* method) {{
  using ScalarType = ::executorch::aten::ScalarType;
  ET_CHECK_OR_RETURN_ERROR(
      meta.num_inputs() == 5,
      InvalidProgram,
      "CudaExecutor: %s must take tokens, rope_pos, kv_pos, tree_mask, selector",
      method);
  const auto tokens = meta.input_tensor_meta(0);
  const auto rope = meta.input_tensor_meta(1);
  const auto kvp = meta.input_tensor_meta(2);
  const auto tmask = meta.input_tensor_meta(3);
  const auto sel = meta.input_tensor_meta(4);
  ET_CHECK_OR_RETURN_ERROR(
      tokens.ok() && rope.ok() && kvp.ok() && tmask.ok() && sel.ok(),
      InvalidProgram,
      "CudaExecutor: %s inputs must be tensors",
      method);
  const int m = static_cast<int>(tokens->sizes()[1]);
  ET_CHECK_OR_RETURN_ERROR(
      tokens->scalar_type() == ScalarType::Long && tokens->sizes().size() == 2 &&
          tokens->sizes()[0] == 1 && m > 0 &&
          rope->scalar_type() == ScalarType::Long && rope->sizes().size() == 1 &&
          rope->sizes()[0] == m &&
          kvp->scalar_type() == ScalarType::Long && kvp->sizes().size() == 1 &&
          kvp->sizes()[0] == m &&
          tmask->scalar_type() == ScalarType::Byte && tmask->sizes().size() == 2 &&
          tmask->sizes()[0] == m && tmask->sizes()[1] == m &&
          sel->scalar_type() == ScalarType::Long && sel->sizes().size() == 1 &&
          sel->sizes()[0] == m,
      InvalidProgram,
      "CudaExecutor: %s has invalid tree input shapes/dtypes",
      method);
  return m;
}}

// The token count a static method's name carries: N for forward_{{N}}.
std::optional<int> static_method_width(std::string_view name) {{""",
        "cuda_executor.cpp.helpers",
    )

    src = _replace_exact(
        src,
        """  // [muse-opt C5] MUSE_OPT_MAX_PREFILL_CHUNK dynamic forward_others clamp""",
        """  // [muse-opt C13] Discover and select optional forward_tree_{M}.
  std::optional<ForwardMethod> selected_tree;
  const char* tv_env = std::getenv("MUSE_OPT_TREE_VERIFY");
  std::string tv_mode = tv_env ? std::string(tv_env) : "auto";
  for (char& c : tv_mode) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  if (tv_mode != "0" && tv_mode != "off" && tv_mode != "false") {
    std::vector<ForwardMethod> tree_cands;
    for (const std::string& name : names) {
      const auto tw = tree_method_width(name);
      if (!tw) {
        continue;
      }
      auto meta_r = module->method_meta(name.c_str());
      if (!meta_r.ok()) {
        continue;
      }
      auto mw = validate_tree_method(*meta_r, name.c_str());
      auto mv = logits_width(*meta_r, name.c_str());
      auto mb = backend_of(*meta_r, name.c_str());
      if (!mw.ok() || !mv.ok() || !mb.ok() || *mw != *tw || *mv != method_vocab) {
        ET_LOG(Error, "[muse-opt C13] ignoring invalid %s", name.c_str());
        continue;
      }
      if (*tw > max_step_tokens) {
        ET_LOG(Error, "[muse-opt C13] %s exceeds max_step_tokens=%d", name.c_str(), max_step_tokens);
        continue;
      }
      tree_cands.push_back({name, *tw, true});
    }
    std::sort(
        tree_cands.begin(),
        tree_cands.end(),
        [](const ForwardMethod& a, const ForwardMethod& b) {
          return a.max_tokens < b.max_tokens;
        });
    if (!tree_cands.empty()) {
      if (tv_mode == "auto" || tv_mode.empty()) {
        for (const auto& c : tree_cands) {
          if (c.max_tokens == 64) {
            selected_tree = c;
            break;
          }
        }
        if (!selected_tree) {
          selected_tree = tree_cands.front();
        }
      } else {
        const int want = std::atoi(tv_mode.c_str());
        for (const auto& c : tree_cands) {
          if (c.max_tokens == want) {
            selected_tree = c;
            break;
          }
        }
        if (!selected_tree) {
          ET_LOG(
              Error,
              "[muse-opt C13] requested MUSE_OPT_TREE_VERIFY=%s not exported; tree verify disabled",
              tv_mode.c_str());
        }
      }
    }
  }
  auto opts_with_tree = options;
  if (selected_tree) {
    opts_with_tree.additional_cuda_graph_methods.push_back(selected_tree->name);
    ET_LOG(
        Error,
        "[muse-opt C13] selected tree verify method %s (M=%d)",
        selected_tree->name.c_str(),
        selected_tree->max_tokens);
  }

  // [muse-opt C5] MUSE_OPT_MAX_PREFILL_CHUNK dynamic forward_others clamp""",
        "cuda_executor.cpp.select_tree",
    )

    src = _replace_exact(
        src,
        """  ET_CHECK_OK_OR_RETURN_ERROR(set_backend_options(options, methods));""",
        """  ET_CHECK_OK_OR_RETURN_ERROR(set_backend_options(opts_with_tree, methods));""",
        "cuda_executor.cpp.set_opts",
    )

    src = _replace_exact(
        src,
        """  executor->helion_wanted_ = helion_wanted;
  executor->helion_capability_ = helion_capability;
  return executor;""",
        """  executor->helion_wanted_ = helion_wanted;
  executor->helion_capability_ = helion_capability;
  executor->tree_method_ = std::move(selected_tree);
  return executor;""",
        "cuda_executor.cpp.assign_tree",
    )

    src = _replace_exact(
        src,
        """  if (embeddings_method_ &&
      module_->load_method(
          kEmbeddingsMethod,
          /*planned_memory=*/nullptr,
          /*event_tracer=*/nullptr,
          &options_map) != Error::Ok) {
    ET_LOG(Error, "CudaExecutor: could not load %s", kEmbeddingsMethod);
    return false;
  }""",
        """  if (embeddings_method_ &&
      module_->load_method(
          kEmbeddingsMethod,
          /*planned_memory=*/nullptr,
          /*event_tracer=*/nullptr,
          &options_map) != Error::Ok) {
    ET_LOG(Error, "CudaExecutor: could not load %s", kEmbeddingsMethod);
    return false;
  }
  if (tree_method_ &&
      module_->load_method(
          tree_method_->name,
          /*planned_memory=*/nullptr,
          /*event_tracer=*/nullptr,
          &options_map) != Error::Ok) {
    ET_LOG(Error, "CudaExecutor: could not load %s", tree_method_->name.c_str());
    return false;
  }""",
        "cuda_executor.cpp.load_tree",
    )

    src = _replace_exact(
        src,
        """  if (!consume({off, n, logits, taps ? &*taps : nullptr, indices})) {
      return false;
    }
  }
  return true;
}

} // namespace executorch::backends::cuda::batching""",
        """  if (!consume({off, n, logits, taps ? &*taps : nullptr, indices})) {
      return false;
    }
  }
  return true;
}

bool CudaExecutor::execute_tree_raw(
    std::int32_t seq_id,
    const std::vector<std::int64_t>& tokens,
    const std::vector<std::int64_t>& rope_pos,
    const std::vector<std::int64_t>& kv_pos,
    const std::vector<std::uint8_t>& tree_mask,
    const std::function<bool(const RawTargetOutput&)>& consume) {
  if (!initialized_ || raw_executing_ || !tree_method_ || !consume) {
    return false;
  }
  const int m = tree_method_->max_tokens;
  if (tokens.size() != static_cast<std::size_t>(m) ||
      rope_pos.size() != static_cast<std::size_t>(m) ||
      kv_pos.size() != static_cast<std::size_t>(m) ||
      tree_mask.size() != static_cast<std::size_t>(m) * static_cast<std::size_t>(m)) {
    return false;
  }
  for (int i = 0; i < m; ++i) {
    if (tokens[i] < 0 || tokens[i] >= vocab_size_ ||
        rope_pos[i] < 0 || rope_pos[i] >= max_session_tokens_ ||
        kv_pos[i] < 0 || kv_pos[i] >= max_session_tokens_) {
      return false;
    }
  }
  struct Reset {
    explicit Reset(bool& target) : flag(target) { flag = true; }
    ~Reset() { flag = false; }
    bool& flag;
  } reset(raw_executing_);
  std::vector<std::int32_t> sids(static_cast<std::size_t>(m), seq_id);
  if (!ctl_->declare_step(sids)) {
    return false;
  }
  std::vector<std::int64_t> sel(static_cast<std::size_t>(m));
  std::vector<std::size_t> indices(static_cast<std::size_t>(m));
  for (int i = 0; i < m; ++i) {
    sel[i] = i;
    indices[i] = static_cast<std::size_t>(i);
  }
  auto t_tok = make_tensor_ptr({1, m}, tokens);
  auto t_rope = make_tensor_ptr({m}, rope_pos);
  auto t_kv = make_tensor_ptr({m}, kv_pos);
  auto t_mask = make_tensor_ptr(
      {m, m},
      const_cast<std::uint8_t*>(tree_mask.data()),
      ::executorch::aten::ScalarType::Byte);
  auto t_sel = make_tensor_ptr({m}, sel);
  auto result =
      module_->execute(tree_method_->name, {t_tok, t_rope, t_kv, t_mask, t_sel});
  if (!result.ok() || result->empty() || !result->at(0).isTensor()) {
    ET_LOG(Error, "CudaExecutor: %s failed", tree_method_->name.c_str());
    return false;
  }
  ++tree_calls_;
  const auto logits = result->at(0).toTensor();
  if (logits.dim() < 2 || logits.size(logits.dim() - 1) != vocab_size_ ||
      logits.numel() != static_cast<std::int64_t>(m) * vocab_size_ ||
      !is_supported_logits_type(logits.scalar_type()) || !is_dense(logits)) {
    return false;
  }
  std::optional<::executorch::aten::Tensor> taps;
  if (result->size() > 1) {
    if (!result->at(1).isTensor()) {
      return false;
    }
    taps = result->at(1).toTensor();
    if (taps->dim() != 3 || taps->size(0) != 1 || taps->size(1) != m ||
        taps->size(2) <= 0 || !is_supported_logits_type(taps->scalar_type()) ||
        !is_dense(*taps)) {
      return false;
    }
  }
  return consume({0, m, logits, taps ? &*taps : nullptr, indices});
}

} // namespace executorch::backends::cuda::batching""",
        "cuda_executor.cpp.execute_tree_raw",
    )
    return src


def patch_cuda_dflash_executor_h(src: str) -> str:
    marker = "// [muse-opt C13] tree verify helpers"
    if marker in src:
        return src
    src = _replace_exact(
        src,
        """  bool copy_rows(DeviceRows& destination, std::size_t offset, std::size_t rows);""",
        f"""  bool copy_rows(DeviceRows& destination, std::size_t offset, std::size_t rows);
  {marker}
  bool copy_indexed_rows(DeviceRows& destination, const std::vector<int>& indices);""",
        "cuda_dflash_executor.h.copy_indexed",
    )
    src = _replace_exact(
        src,
        """  DraftStatus draft(
      const std::vector<batching::SessionId>& owners,
      const std::vector<batching::Token>& anchors,
      int context_limit,
      std::vector<std::vector<batching::Token>>* proposals,
      const std::vector<std::pair<const std::uint8_t*, int>>& hidden);""",
        """  DraftStatus draft(
      const std::vector<batching::SessionId>& owners,
      const std::vector<batching::Token>& anchors,
      int context_limit,
      std::vector<std::vector<batching::Token>>* proposals,
      const std::vector<std::pair<const std::uint8_t*, int>>& hidden,
      std::vector<std::int64_t>* out_first_host = nullptr,
      std::vector<float>* out_scores_host = nullptr,
      int* out_steps = nullptr);""",
        "cuda_dflash_executor.h.draft_sig",
    )
    src = _replace_exact(
        src,
        """  // [muse-opt C8] opt-in handoff & extended lookup controls
  bool no_per_step_shrink_ = false;
  int lookup_max_proposals_ = 0;""",
        """  // [muse-opt C8] opt-in handoff & extended lookup controls
  bool no_per_step_shrink_ = false;
  int lookup_max_proposals_ = 0;
  // [muse-opt C13] tree verify telemetry & temp
  float tree_temp_ = 0.0f;
  int tree_max_frontier_ = -1;
  bool tree_frontier_gated_logged_ = false;
  std::uint64_t tree_verify_cycles_ = 0;
  std::uint64_t tree_verify_accepted_ = 0;""",
        "cuda_dflash_executor.h.fields",
    )
    return src


TREE_BUILDER_CPP = """
// [muse-opt C13] Prefix-closed beam tree builder matching exp_tree_verify_gonogo.py.
namespace {
struct TreePlan {
  int budget = 0;
  int real_nodes = 0;
  std::vector<std::int64_t> tokens;
  std::vector<int> depths;
  std::vector<int> parents;
  std::vector<std::uint8_t> mask;  // [budget * budget]
  std::vector<std::unordered_map<std::int64_t, int>> children;
};

struct BeamCand {
  float score;
  int depth;
  int parent;
  int k_idx;
  bool operator<(const BeamCand& o) const {
    if (score != o.score) {
      return score < o.score;  // std::priority_queue is max-heap
    }
    if (depth != o.depth) {
      return depth > o.depth;
    }
    return k_idx > o.k_idx;
  }
};

bool build_beam_tree(
    std::int64_t anchor,
    const std::vector<std::int64_t>& first_host,
    const std::vector<float>& scores_host,
    int steps,
    int k_dim,
    int budget,
    float temp,
    std::int32_t vocab_size,
    TreePlan& out) {
  if (budget <= 1 || steps <= 0 || k_dim <= 0 || temp <= 0.0f) {
    return false;
  }
  const std::size_t need_first = static_cast<std::size_t>(steps) * static_cast<std::size_t>(k_dim);
  const std::size_t need_scores = need_first * static_cast<std::size_t>(k_dim);
  if (first_host.size() < need_first || scores_host.size() < need_scores) {
    return false;
  }
  // Compute log_softmax per (step, prev_k) row, checking finiteness.
  std::vector<float> log_p(need_scores, 0.0f);
  const float inv_t = 1.0f / temp;
  for (int l = 0; l < steps; ++l) {
    for (int p = 0; p < k_dim; ++p) {
      // Only row p=0 is used at l=0.
      if (l == 0 && p > 0) {
        continue;
      }
      const std::size_t off = (static_cast<std::size_t>(l) * k_dim + p) * k_dim;
      float mx = -std::numeric_limits<float>::infinity();
      for (int k = 0; k < k_dim; ++k) {
        const float v = scores_host[off + k];
        if (!std::isfinite(v)) {
          return false;
        }
        const float sv = v * inv_t;
        if (sv > mx) {
          mx = sv;
        }
      }
      double sum = 0.0;
      for (int k = 0; k < k_dim; ++k) {
        sum += std::exp(static_cast<double>(scores_host[off + k] * inv_t - mx));
      }
      const float lse = mx + static_cast<float>(std::log(sum));
      for (int k = 0; k < k_dim; ++k) {
        log_p[off + k] = scores_host[off + k] * inv_t - lse;
      }
    }
  }

  out = TreePlan{};
  out.budget = budget;
  out.tokens.assign(static_cast<std::size_t>(budget), anchor);
  out.depths.assign(static_cast<std::size_t>(budget), 0);
  out.parents.assign(static_cast<std::size_t>(budget), 0);
  out.parents[0] = -1;
  out.children.resize(static_cast<std::size_t>(budget));

  std::priority_queue<BeamCand> pq;
  for (int k = 0; k < k_dim; ++k) {
    pq.push({log_p[k], 0, 0, k});
  }
  int next_id = 1;
  while (!pq.empty() && next_id < budget) {
    const BeamCand c = pq.top();
    pq.pop();
    const std::int64_t tok =
        first_host[static_cast<std::size_t>(c.depth) * k_dim + c.k_idx];
    if (tok < 0 || tok >= vocab_size) {
      continue;
    }
    auto& cmap = out.children[static_cast<std::size_t>(c.parent)];
    if (cmap.find(tok) != cmap.end()) {
      continue;
    }
    const int nid = next_id++;
    cmap.emplace(tok, nid);
    out.tokens[static_cast<std::size_t>(nid)] = tok;
    out.depths[static_cast<std::size_t>(nid)] = c.depth + 1;
    out.parents[static_cast<std::size_t>(nid)] = c.parent;
    const int nd = c.depth + 1;
    if (nd < steps && next_id < budget) {
      const std::size_t roff = (static_cast<std::size_t>(nd) * k_dim + c.k_idx) * k_dim;
      for (int nk = 0; nk < k_dim; ++nk) {
        pq.push({c.score + log_p[roff + nk], nd, nid, nk});
      }
    }
  }
  out.real_nodes = next_id;
  out.mask.assign(static_cast<std::size_t>(budget) * static_cast<std::size_t>(budget), 0);
  for (int i = 0; i < out.real_nodes; ++i) {
    int cur = i;
    while (cur >= 0) {
      out.mask[static_cast<std::size_t>(i) * budget + cur] = 1;
      cur = out.parents[static_cast<std::size_t>(cur)];
    }
  }
  for (int i = out.real_nodes; i < budget; ++i) {
    out.mask[static_cast<std::size_t>(i) * budget + i] = 1;
  }
  return true;
}
}  // namespace
"""


def patch_cuda_dflash_executor_cpp(src: str) -> str:
    marker = "// [muse-opt C13] Prefix-closed beam tree builder"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        "#include <numeric>",
        "#include <numeric>\n#include <queue>",
        "cuda_dflash_executor.cpp.include_queue",
    )

    src = _replace_exact(
        src,
        """namespace cuda_dflash_detail {
std::optional<Burst> make_burst(""",
        TREE_BUILDER_CPP + "\nnamespace cuda_dflash_detail {\nstd::optional<Burst> make_burst(",
        "cuda_dflash_executor.cpp.tree_builder",
    )

    src = _replace_exact(
        src,
        """  return destination.append(source + offset * row_bytes_, rows, stream_);
}
} // namespace cuda_dflash_detail""",
        """  return destination.append(source + offset * row_bytes_, rows, stream_);
}

bool HiddenSnapshot::copy_indexed_rows(
    DeviceRows& destination,
    const std::vector<int>& indices) {
  if (indices.empty()) {
    return true;
  }
  if (row_bytes_ == 0 || destination.row_bytes() != row_bytes_) {
    return false;
  }
  for (const int idx : indices) {
    if (idx < 0 || static_cast<std::size_t>(idx) >= captured_) {
      return false;
    }
  }
  if (!stream_set_) {
    stream_ = caller_stream();
  }
  stream_set_ = true;
  const auto* source =
      on_device() ? static_cast<const std::uint8_t*>(device_) : host_.data();
  for (std::size_t i = 0; i < indices.size(); ) {
    std::size_t run = 1;
    while (i + run < indices.size() && indices[i + run] == indices[i] + static_cast<int>(run)) {
      ++run;
    }
    if (!destination.append(
            source + static_cast<std::size_t>(indices[i]) * row_bytes_, run, stream_)) {
      return false;
    }
    i += run;
  }
  return true;
}
} // namespace cuda_dflash_detail""",
        "cuda_dflash_executor.cpp.copy_indexed",
    )

    src = _replace_exact(
        src,
        """MuseGlimmerCudaDFlashExecutor::DraftStatus MuseGlimmerCudaDFlashExecutor::draft(
    const std::vector<SessionId>& owners,
    const std::vector<Token>& anchors,
    int context_limit,
    std::vector<std::vector<Token>>* proposals,
    const std::vector<std::pair<const std::uint8_t*, int>>& hidden) {""",
        """MuseGlimmerCudaDFlashExecutor::DraftStatus MuseGlimmerCudaDFlashExecutor::draft(
    const std::vector<SessionId>& owners,
    const std::vector<Token>& anchors,
    int context_limit,
    std::vector<std::vector<Token>>* proposals,
    const std::vector<std::pair<const std::uint8_t*, int>>& hidden,
    std::vector<std::int64_t>* out_first_host,
    std::vector<float>* out_scores_host,
    int* out_steps) {
  const bool want_draft_outputs =
      (proposals != nullptr) ||
      (out_first_host != nullptr && out_scores_host != nullptr &&
       out_steps != nullptr);""",
        "cuda_dflash_executor.cpp.draft_sig",
    )

    src = _replace_exact(
        src,
        """    if (proposals && rows != count) {
      return DraftStatus::Failed;
    }""",
        """    if (want_draft_outputs && rows != count) {
      return DraftStatus::Failed;
    }""",
        "cuda_dflash_executor.cpp.draft_rows_check",
    )

    src = _replace_exact(
        src,
        """  const bool use_static = proposals && static_drafts_[owners.size()] &&
      std::all_of(plan->counts.begin(), plan->counts.end(), [this](int n) {
                            return n <= block_;
                          });
  const bool use_dynamic_static_dflash2 = proposals && selector_top_k_ > 0 &&
      !use_static && enable_draft_graph_ && owners.size() == 1 &&
      std::all_of(plan->counts.begin(), plan->counts.end(), [this](int n) {
        return n <= block_;
      });
  if ((use_static || use_dynamic_static_dflash2) &&
      !df::pad_to_static(*plan, static_cast<int>(owners.size()), block_)) {
    return DraftStatus::Failed;
  }
  const int padded = plan->context + plan->padding;
  const int kv_rows = padded + q;
  const int steps = proposals
      ? (use_dynamic_static_dflash2 ? block_ - 1 : proposals_)
      : 1;""",
        """  const bool use_static = want_draft_outputs && static_drafts_[owners.size()] &&
      std::all_of(plan->counts.begin(), plan->counts.end(), [this](int n) {
                            return n <= block_;
                          });
  const bool use_dynamic_static_dflash2 = want_draft_outputs && selector_top_k_ > 0 &&
      !use_static && enable_draft_graph_ && owners.size() == 1 &&
      std::all_of(plan->counts.begin(), plan->counts.end(), [this](int n) {
        return n <= block_;
      });
  if ((use_static || use_dynamic_static_dflash2) &&
      !df::pad_to_static(*plan, static_cast<int>(owners.size()), block_)) {
    return DraftStatus::Failed;
  }
  const int padded = plan->context + plan->padding;
  const int kv_rows = padded + q;
  const int steps = want_draft_outputs
      ? (use_dynamic_static_dflash2 ? block_ - 1 : proposals_)
      : 1;""",
        "cuda_dflash_executor.cpp.draft_want_outputs",
    )

    src = _replace_exact(
        src,
        """    if (proposals) {
      if (first.device_type() != aten::DeviceType::CUDA ||
          scores.device_type() != aten::DeviceType::CUDA) {
        return DraftStatus::Failed;
      }""",
        """    if (out_first_host && out_scores_host && out_steps) {
      if (owners.size() != 1) {
        return DraftStatus::Failed;
      }
      out_first_host->resize(static_cast<std::size_t>(first.numel()));
      out_scores_host->resize(static_cast<std::size_t>(scores.numel()));
      if (!copy_host(out_first_host->data(), first, first.nbytes()) ||
          !copy_host(out_scores_host->data(), scores, scores.nbytes())) {
        return DraftStatus::Failed;
      }
      *out_steps = steps;
      stats_.warmed_context_tokens += c;
      return DraftStatus::Ok;
    }
    if (proposals) {
      if (first.device_type() != aten::DeviceType::CUDA ||
          scores.device_type() != aten::DeviceType::CUDA) {
        return DraftStatus::Failed;
      }""",
        "cuda_dflash_executor.cpp.draft_raw_tables",
    )

    src = _replace_exact(
        src,
        """    if (!used_lookup) {
      const auto status =
          draft(owners, anchors, fresh_context_, &proposals, hidden);
      if (status != DraftStatus::Ok) {
        return status;
      }
      for (const auto owner : owners) {
        sessions_.at(owner).hidden.truncate(0);
      }
    }""",
        """    // [muse-opt C13] Single-owner DFlash-2 Tree Verification fast path.
    const int tree_w = target_->tree_verify_width();
    if (tree_w > 1 && tree_max_frontier_ < 0) {
      const char* mf = std::getenv("MUSE_OPT_TREE_MAX_FRONTIER");
      if (mf && mf[0] != '\\0') {
        tree_max_frontier_ = std::max(0, std::atoi(mf));
      } else {
        tree_max_frontier_ = (tree_w <= 64) ? 160000 : 80000;
      }
      ET_LOG(
          Error,
          "[muse-opt C13] tree_verify max_frontier=%d (0=unlimited)",
          tree_max_frontier_);
    }
    const bool under_frontier_gate =
        (tree_max_frontier_ == 0) ||
        (owners.size() == 1 &&
         sessions_.at(owners[0]).frontier <= tree_max_frontier_);
    if (!used_lookup && tree_w > 1 && owners.size() == 1 &&
        !under_frontier_gate && !tree_frontier_gated_logged_) {
      tree_frontier_gated_logged_ = true;
      ET_LOG(
          Error,
          "[muse-opt C13] tree_verify frontier gate triggered (frontier=%d > max=%d); switching to linear forward_16",
          sessions_.at(owners[0]).frontier,
          tree_max_frontier_);
    }
    const bool tree_eligible = !used_lookup && tree_w > 1 && owners.size() == 1 &&
        under_frontier_gate &&
        selector_top_k_ > 0 &&
        sessions_.at(owners[0]).frontier + tree_w <= max_context_ &&
        sessions_.at(owners[0]).sampling &&
        (sessions_.at(owners[0]).sampling->temperature == 0.0f ||
         coupled_temperature(sessions_.at(owners[0])) > 0.0f);
    if (tree_eligible) {
      std::vector<std::int64_t> first_host;
      std::vector<float> scores_host;
      int steps_out = 0;
      const auto dstatus = draft(
          owners, anchors, fresh_context_, nullptr, hidden,
          &first_host, &scores_host, &steps_out);
      if (dstatus != DraftStatus::Ok) {
        return dstatus;
      }
      auto& state = sessions_.at(owners[0]);
      state.hidden.truncate(0);
      if (tree_temp_ <= 0.0f) {
        const char* te = std::getenv("MUSE_OPT_TREE_TEMP");
        if (te && te[0] != '\\0') {
          tree_temp_ = static_cast<float>(std::atof(te));
        }
        if (tree_temp_ <= 0.0f) {
          tree_temp_ = (tree_w <= 64) ? 1.0f : 2.0f;
        }
      }
      TreePlan plan;
      if (!build_beam_tree(
              anchors[0], first_host, scores_host, steps_out,
              selector_top_k_, tree_w, tree_temp_,
              target_->vocab_size(), plan)) {
        return DraftStatus::NonFiniteScore;
      }
      const int start_pos = state.frontier;
      std::vector<std::int64_t> rope_pos(static_cast<std::size_t>(tree_w));
      std::vector<std::int64_t> kv_pos(static_cast<std::size_t>(tree_w));
      for (int j = 0; j < tree_w; ++j) {
        rope_pos[static_cast<std::size_t>(j)] = start_pos + plan.depths[static_cast<std::size_t>(j)];
        kv_pos[static_cast<std::size_t>(j)] = start_pos + j;
      }
      if (!verification_hidden_.begin(static_cast<std::size_t>(tree_w), row_bytes_)) {
        return DraftStatus::Failed;
      }
      const float ctemp = coupled_temperature(state);
      std::vector<Token> target_preds;
      ++stats_.target_verify_calls;
      const bool ok_tree = target_->execute_tree_raw(
          state.target_id,
          plan.tokens,
          rope_pos,
          kv_pos,
          plan.mask,
          [&](const cb::RawTargetOutput& output) {
            ++stats_.target_verify_forwards;
            if (!output.taps || output.taps->dim() != 3 ||
                output.taps->scalar_type() != aten::ScalarType::BFloat16 ||
                output.taps->size(2) != hidden_width_ ||
                !verification_hidden_.capture(
                    *output.taps, output.offset, output.length)) {
              return false;
            }
            if (verification_hidden_.on_device()) {
              stats_.hidden_rows_d2d += output.length;
              stats_.hidden_bytes_d2d += output.length * row_bytes_;
            }
            if (ctemp > 0.0f) {
              std::vector<float> temps(static_cast<std::size_t>(tree_w), ctemp);
              std::vector<std::int64_t> keys;
              keys.reserve(static_cast<std::size_t>(tree_w) * 2);
              for (int j = 0; j < tree_w; ++j) {
                keys.push_back(static_cast<std::int64_t>(state.seed.value_or(0)));
                keys.push_back(start_pos + 1 + plan.depths[static_cast<std::size_t>(j)]);
              }
              auto sampled = sample_gumbel(output.logits, temps, keys);
              if (!sampled) {
                return false;
              }
              target_preds = std::move(*sampled);
            } else {
              auto arg = target_->argmax_rows(output.logits, static_cast<std::size_t>(tree_w));
              if (!arg) {
                return false;
              }
              target_preds = std::move(*arg);
            }
            return true;
          });
      if (!ok_tree || target_preds.size() != static_cast<std::size_t>(tree_w)) {
        (void)verification_hidden_.fence();
        return DraftStatus::Failed;
      }
      // Walk tree greedily along target predictions.
      std::vector<int> accepted_nodes;
      std::vector<Token> accepted_tokens;
      accepted_nodes.push_back(0);
      int cur = 0;
      bool is_leaf = false;
      while (true) {
        const Token pred = target_preds[static_cast<std::size_t>(cur)];
        const auto& cmap = plan.children[static_cast<std::size_t>(cur)];
        auto it = cmap.find(static_cast<std::int64_t>(pred));
        if (it == cmap.end() || it->second >= plan.real_nodes) {
          is_leaf = cmap.empty();
          accepted_tokens.push_back(pred);
          break;
        }
        cur = it->second;
        accepted_tokens.push_back(pred);
        accepted_nodes.push_back(cur);
      }
      const int k_committed = static_cast<int>(accepted_nodes.size());
      if (!no_per_step_shrink_) {
        if (!state.hidden.shrink(
                block_ + 1,
                ::executorch::extension::cuda::getCallerStream().value_or(
                    cudaStreamPerThread))) {
          (void)verification_hidden_.fence();
          return DraftStatus::Failed;
        }
      }
      if (!verification_hidden_.copy_indexed_rows(state.hidden, accepted_nodes) ||
          !verification_hidden_.fence()) {
        return DraftStatus::Failed;
      }
      count_rows(verification_hidden_.on_device(), true, static_cast<std::size_t>(k_committed));
      const auto stream = ::executorch::extension::cuda::getCallerStream().value_or(
          cudaStreamPerThread);
      if (target_->compact_tree_kv(state.target_id, start_pos, accepted_nodes, stream) != Error::Ok ||
          !target_->cache_control().rewind(state.target_id, start_pos + k_committed)) {
        return DraftStatus::Failed;
      }
      state.frontier = start_pos + k_committed;
      if (prompt_lookup_) {
        const auto s_pos = static_cast<std::size_t>(start_pos);
        record_history_tokens(
            state.token_history, state.ngram_index, s_pos, &anchors[0], 1);
        record_history_tokens(
            state.token_history, state.ngram_index, s_pos + 1,
            accepted_tokens.data(), accepted_tokens.size());
      }
      auto& output_tokens = out.outputs[indices[0]]->tokens;
      output_tokens.insert(
          output_tokens.end(), accepted_tokens.begin(), accepted_tokens.end());
      ++stats_.cycles;
      stats_.proposed += proposals_;
      stats_.accepted += static_cast<std::uint64_t>(k_committed - 1);
      stats_.bonuses += is_leaf;
      stats_.rejected += !is_leaf;
      ++tree_verify_cycles_;
      tree_verify_accepted_ += static_cast<std::uint64_t>(k_committed - 1);
      if (tree_verify_cycles_ <= 3 || (tree_verify_cycles_ % 50) == 0) {
        ET_LOG(
            Error,
            "[muse-opt C13] tree_verify M=%d T=%.2f real=%d cycle=%llu k=%d avg_draft=%.2f frontier=%d",
            tree_w,
            tree_temp_,
            plan.real_nodes,
            static_cast<unsigned long long>(tree_verify_cycles_),
            k_committed,
            static_cast<double>(tree_verify_accepted_) /
                static_cast<double>(tree_verify_cycles_),
            state.frontier);
      }
      continue;
    }
    if (!used_lookup) {
      const auto status =
          draft(owners, anchors, fresh_context_, &proposals, hidden);
      if (status != DraftStatus::Ok) {
        return status;
      }
      for (const auto owner : owners) {
        sessions_.at(owner).hidden.truncate(0);
      }
    }""",
        "cuda_dflash_executor.cpp.speculate_tree",
    )
    return src


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c12 = _load_c12()
    modified = list(c12.apply_all(root))

    patches = [
        ("backends/cuda/runtime/cuda_kv_cache.h", patch_cuda_kv_cache_h),
        ("backends/cuda/runtime/cuda_kv_cache.cpp", patch_cuda_kv_cache_cpp),
        ("backends/cuda/batching/cuda_executor.h", patch_cuda_executor_h),
        ("backends/cuda/batching/cuda_executor.cpp", patch_cuda_executor_cpp),
        ("examples/models/muse-glimmer/runtime/cuda_dflash_executor.h", patch_cuda_dflash_executor_h),
        ("examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp", patch_cuda_dflash_executor_cpp),
    ]
    for rel, fn in patches:
        p = root / rel
        orig = p.read_text(encoding="utf-8")
        upd = fn(orig)
        if upd != orig:
            p.write_text(upd, encoding="utf-8")
            if p not in modified:
                modified.append(p)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c13] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
