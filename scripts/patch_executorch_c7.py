#!/usr/bin/env python3
"""Track C7 patcher (Breakthroughs 1-3 for 16 GB RTX 5080 256K+ coding agent):
Extends patch_executorch_c6 with three surgical, opt-in C++ additions:

1. `backends/cuda/runtime/cuda_kv_cache.cpp` — `MUSE_OPT_KV_MAX_COLUMNS`:
   Caps `max_growth_columns_` inside `ensure_columns` (e.g. `3` for
   `--prefix-cache-entries 1`: 1 active + 1 cached prefix + 1 padding),
   eliminating the `columns=2 -> 3 -> 5` 2.5x KV VRAM blowup seen in
   `exp-16gb-c6-256k` (`-40%` prefix-cached KV VRAM).

2. `examples/models/muse-glimmer/runtime/cuda_dflash_executor.{h,cpp}` —
   `MUSE_OPT_PROMPT_LOOKUP=1` (Hybrid Prompt-Lookup + DFlash-2 Speculation):
   Maintains a lightweight per-session token history + 4-gram hash index on CPU.
   When single-owner decode matches a prior 4-gram span (copying code, diffs,
   imports, identifiers, stack traces), proposes `proposals_` exact continuation
   tokens directly to `target.verify`, skipping `draft_forward` completely while
   preserving `draft_pos + state.hidden.rows() == state.frontier` exactly.
   100% lossless, zero extra VRAM.

3. `backends/cuda/runtime/shims/memory.cpp` + `cuda_weight_cache.cpp` —
   DMA staging weight registry for `libmuse_dma_stage.so` (`MUSE_OPT_DMA_STAGE=1`):
   Exports `muse_opt_dma_register_weight`, `muse_opt_dma_get_weights`, and
   `muse_opt_dma_clear_weights`, and registers host-mapped MLP weights in
   `[1 MiB, 180 MiB]` (skipping `embed_tokens` and `lm_head`).

Usage:
  python3 scripts/patch_executorch_c7.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c6():
    p = pathlib.Path(__file__).with_name("patch_executorch_c6.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c6", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] expected exact anchor count 1, got {count}")
    return text.replace(old, new, 1)


def patch_cuda_kv_cache_max_columns(src: str) -> str:
    marker = "// [muse-opt C7] MUSE_OPT_KV_MAX_COLUMNS column growth cap"
    if marker in src:
        return src

    if "#include <cstdlib>" not in src:
        src = _replace_exact(
            src,
            "#include <algorithm>\n",
            "#include <algorithm>\n#include <cstdlib>\n",
            "cuda_kv_cache.include_cstdlib",
        )

    old_anchor = """    if (live + 1 > columns_) {
      target = std::max(live + 1, std::min(target, max_growth_columns_));
    }"""

    new_anchor = f"""    {marker}
    if (live + 1 > columns_) {{
      static const int env_max_cols = []() {{
        const char* e = std::getenv("MUSE_OPT_KV_MAX_COLUMNS");
        if (e != nullptr && e[0] != '\\0') {{
          const long long v = std::strtoll(e, nullptr, 10);
          if (v >= 2 && v <= 64) {{
            ET_LOG(
                Error,
                "[muse-opt C7] capping offgraph_kv max_growth_columns -> %d",
                static_cast<int>(v));
            return static_cast<int>(v);
          }}
        }}
        return 0;
      }}();
      int eff_max_cols = max_growth_columns_;
      if (env_max_cols >= 2) {{
        eff_max_cols = std::min(eff_max_cols, env_max_cols);
      }}
      target = std::max(live + 1, std::min(target, eff_max_cols));
    }}"""

    return _replace_exact(src, old_anchor, new_anchor, "cuda_kv_cache.c7_max_columns")


def patch_dflash_header_prompt_lookup(src: str) -> str:
    marker = "// [muse-opt C7] MUSE_OPT_PROMPT_LOOKUP hybrid suffix speculation"
    if marker in src:
        return src

    old_state = """    // [muse-opt B2] per-session binary bypass state (default disabled)
    float accept_ema = 4.0f;
    int bypass_steps = 0;
  };"""

    new_state = f"""    // [muse-opt B2] per-session binary bypass state (default disabled)
    float accept_ema = 4.0f;
    int bypass_steps = 0;
    {marker}
    std::vector<batching::Token> token_history;
    std::unordered_map<std::uint64_t, std::size_t> ngram_index;
  }};"""

    src = _replace_exact(src, old_state, new_state, "dflash_header.c7_state")

    old_fields = """  bool enable_draft_graph_ = true;
  bool session_bypass_ = false;"""

    new_fields = f"""  bool enable_draft_graph_ = true;
  bool session_bypass_ = false;
  {marker}
  bool prompt_lookup_ = false;
  std::uint64_t prompt_lookup_hits_ = 0;
  std::uint64_t prompt_lookup_misses_ = 0;"""

    return _replace_exact(src, old_fields, new_fields, "dflash_header.c7_fields")


def patch_dflash_cpp_prompt_lookup(src: str) -> str:
    marker = "// [muse-opt C7] MUSE_OPT_PROMPT_LOOKUP hybrid suffix speculation"
    if marker in src:
        return src

    # 1. File-local 4-gram hash & history update helpers
    old_ns = """namespace {
// The Gumbel samplers serve every temperature; artifacts exported before them"""

    new_ns = f"""namespace {{
{marker}
inline std::uint64_t pack_4gram_key(
    batching::Token t0,
    batching::Token t1,
    batching::Token t2,
    batching::Token t3) {{
  std::uint64_t h = 14695981039346656037ULL;
  const std::uint64_t vals[4] = {{t0, t1, t2, t3}};
  for (int i = 0; i < 4; ++i) {{
    h ^= vals[i];
    h *= 1099511628211ULL;
  }}
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return h;
}}

inline void record_history_tokens(
    std::vector<batching::Token>& hist,
    std::unordered_map<std::uint64_t, std::size_t>& idx,
    std::size_t pos,
    const batching::Token* toks,
    std::size_t n) {{
  if (n == 0 || pos > hist.size()) {{
    return;
  }}
  if (pos < hist.size()) {{
    hist.resize(pos);
  }}
  const std::size_t start = hist.size();
  hist.reserve(start + n);
  for (std::size_t i = 0; i < n; ++i) {{
    hist.push_back(toks[i]);
  }}
  if (hist.size() < 4) {{
    return;
  }}
  const std::size_t first_end = std::max<std::size_t>(3, start);
  for (std::size_t end = first_end; end < hist.size(); ++end) {{
    const std::uint64_t k = pack_4gram_key(
        hist[end - 3], hist[end - 2], hist[end - 1], hist[end]);
    idx[k] = end;
  }}
}}

// The Gumbel samplers serve every temperature; artifacts exported before them"""

    src = _replace_exact(src, old_ns, new_ns, "dflash_cpp.c7_helpers")

    # 2. Constructor flag read
    old_ctor = """  const char* sb = std::getenv("MUSE_OPT_SESSION_BYPASS");
  session_bypass_ = (sb && sb[0] == '1');"""

    new_ctor = f"""  const char* sb = std::getenv("MUSE_OPT_SESSION_BYPASS");
  session_bypass_ = (sb && sb[0] == '1');
  {marker}
  const char* pl = std::getenv("MUSE_OPT_PROMPT_LOOKUP");
  prompt_lookup_ = (pl && pl[0] == '1');
  if (prompt_lookup_) {{
    ET_LOG(Error, "[muse-opt C7] hybrid prompt-lookup speculation ENABLED");
  }}"""

    src = _replace_exact(src, old_ctor, new_ctor, "dflash_cpp.c7_ctor")

    # 3. Destructor summary log
    old_dtor = """  if (call_event_) {
    (void)cudaEventDestroy(static_cast<cudaEvent_t>(call_event_));
  }"""

    new_dtor = """  if (prompt_lookup_) {
    ET_LOG(
        Error,
        "[muse-opt C7] prompt_lookup summary hits=%llu misses=%llu",
        static_cast<unsigned long long>(prompt_lookup_hits_),
        static_cast<unsigned long long>(prompt_lookup_misses_));
  }
  if (call_event_) {
    (void)cudaEventDestroy(static_cast<cudaEvent_t>(call_event_));
  }"""

    src = _replace_exact(src, old_dtor, new_dtor, "dflash_cpp.c7_dtor")

    # 4. Rewind shrinks token_history safely
    old_rewind = """  state.hidden.truncate(*kept);
  state.frontier = position;"""

    new_rewind = """  state.hidden.truncate(*kept);
  if (prompt_lookup_ && static_cast<std::size_t>(position) < state.token_history.size()) {
    state.token_history.resize(static_cast<std::size_t>(position));
  }
  state.frontier = position;"""

    src = _replace_exact(src, old_rewind, new_rewind, "dflash_cpp.c7_rewind")

    # 5. Record prefill/input tokens in execute() when !pending_decode
    old_exec_after_target = """      std::vector<Token> predictions;
      if (!run_target(step, token_owners, predictions)) {
        return fail_batch(batch, out);
      }"""

    new_exec_after_target = """      std::vector<Token> predictions;
      if (!run_target(step, token_owners, predictions)) {
        return fail_batch(batch, out);
      }
      if (prompt_lookup_) {
        for (const auto& input : batch.inputs) {
          const auto* payload =
              std::get_if<batching::TokenInputPtr>(&input.payload);
          if (payload && *payload && input.size > 0) {
            auto& st = sessions_.at(input.sid);
            const auto start_pos =
                static_cast<std::size_t>(input.position) + input.offset;
            record_history_tokens(
                st.token_history,
                st.ngram_index,
                start_pos,
                (*payload)->data() + input.offset,
                input.size);
          }
        }
      }"""

    src = _replace_exact(src, old_exec_after_target, new_exec_after_target, "dflash_cpp.c7_exec_record")

    # 6. Speculate: hybrid prompt-lookup before draft_forward (100% lossless!)
    old_spec_draft = """    const auto status =
        draft(owners, anchors, fresh_context_, &proposals, hidden);
    if (status != DraftStatus::Ok) {
      return status;
    }
    for (const auto owner : owners) {
      sessions_.at(owner).hidden.truncate(0);
    }"""

    new_spec_draft = """    bool used_lookup = false;
    if (prompt_lookup_ && owners.size() == 1) {
      auto& st = sessions_.at(owners[0]);
      const std::size_t max_h = static_cast<std::size_t>(fresh_context_);
      const bool hidden_fits =
          st.hidden.rows() + static_cast<std::size_t>(proposals_ + 1) <= max_h;
      const auto& hist = st.token_history;
      const std::size_t hn = hist.size();
      if (hidden_fits && hn >= 4 &&
          static_cast<std::size_t>(st.frontier) == hn) {
        const std::uint64_t key =
            pack_4gram_key(hist[hn - 3], hist[hn - 2], hist[hn - 1], anchors[0]);
        const auto it_ng = st.ngram_index.find(key);
        if (it_ng != st.ngram_index.end()) {
          const std::size_t m_end = it_ng->second;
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
            ++prompt_lookup_hits_;
            if ((prompt_lookup_hits_ % 50) == 0 || prompt_lookup_hits_ <= 3) {
              ET_LOG(
                  Error,
                  "[muse-opt C7] prompt_lookup hit #%llu (misses=%llu, m_end=%zu, frontier=%d)",
                  static_cast<unsigned long long>(prompt_lookup_hits_),
                  static_cast<unsigned long long>(prompt_lookup_misses_),
                  m_end,
                  st.frontier);
            }
          }
        }
      }
      if (!used_lookup) {
        ++prompt_lookup_misses_;
      }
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
    }"""

    src = _replace_exact(src, old_spec_draft, new_spec_draft, "dflash_cpp.c7_spec_lookup")

    # 7. Skip hidden.shrink when used_lookup kept rows for next draft_forward
    old_shrink = """    for (const auto owner : owners) {
      if (!sessions_.at(owner).hidden.shrink(
              block_ + 1,
              ::executorch::extension::cuda::getCallerStream().value_or(
                  cudaStreamPerThread))) {
        return DraftStatus::Failed;
      }
    }"""

    new_shrink = """    if (!used_lookup) {
      for (const auto owner : owners) {
        if (!sessions_.at(owner).hidden.shrink(
                block_ + 1,
                ::executorch::extension::cuda::getCallerStream().value_or(
                    cudaStreamPerThread))) {
          return DraftStatus::Failed;
        }
      }
    }"""

    src = _replace_exact(src, old_shrink, new_shrink, "dflash_cpp.c7_skip_shrink")

    # 8. Record anchor + accepted burst tokens after commit
    old_commit = """      state.frontier = committed;
      // Pending decode consumes Input's already-emitted token; preamble mode"""

    new_commit = """      state.frontier = committed;
      if (prompt_lookup_) {
        const auto s_pos = static_cast<std::size_t>(starts[i]);
        record_history_tokens(
            state.token_history, state.ngram_index, s_pos, &anchors[i], 1);
        record_history_tokens(
            state.token_history,
            state.ngram_index,
            s_pos + 1,
            burst.tokens.data(),
            burst.tokens.size());
      }
      // Pending decode consumes Input's already-emitted token; preamble mode"""

    return _replace_exact(src, old_commit, new_commit, "dflash_cpp.c7_record_commit")


def patch_shims_memory_dma_registry(src: str) -> str:
    marker = "// [muse-opt C7] DMA staging weight registry"
    if marker in src:
        return src

    if "#include <vector>" not in src:
        src = _replace_exact(
            src,
            "#include <executorch/backends/cuda/runtime/shims/memory.h>\n",
            "#include <executorch/backends/cuda/runtime/shims/memory.h>\n#include <cstdint>\n#include <mutex>\n#include <string>\n#include <vector>\n",
            "shims_memory.include",
        )

    old_tail = """} // extern "C"

} // namespace executorch::backends::cuda"""

    new_tail = f"""{marker}
struct MuseOptHostMappedEntry {{
  uint64_t dev_ptr;
  const void* host_ptr;
  size_t nbytes;
  const char* fqn;
}};

static std::mutex& muse_opt_dma_mutex() {{
  static std::mutex m;
  return m;
}}
static std::vector<MuseOptHostMappedEntry>& muse_opt_dma_entries() {{
  static std::vector<MuseOptHostMappedEntry> v;
  return v;
}}
static std::vector<std::string>& muse_opt_dma_fqns() {{
  static std::vector<std::string> v;
  return v;
}}

__attribute__((visibility("default")))
void muse_opt_dma_register_weight(
    uint64_t dev_ptr,
    const void* host_ptr,
    size_t nbytes,
    const char* fqn) {{
  std::lock_guard<std::mutex> lock(muse_opt_dma_mutex());
  auto& fqns = muse_opt_dma_fqns();
  auto& entries = muse_opt_dma_entries();
  fqns.emplace_back(fqn ? fqn : "");
  entries.push_back(MuseOptHostMappedEntry{{dev_ptr, host_ptr, nbytes, nullptr}});
  for (size_t i = 0; i < entries.size(); ++i) {{
    entries[i].fqn = fqns[i].c_str();
  }}
}}

__attribute__((visibility("default")))
size_t muse_opt_dma_get_weights(const MuseOptHostMappedEntry** out_entries) {{
  std::lock_guard<std::mutex> lock(muse_opt_dma_mutex());
  auto& entries = muse_opt_dma_entries();
  if (out_entries != nullptr) {{
    *out_entries = entries.empty() ? nullptr : entries.data();
  }}
  return entries.size();
}}

__attribute__((visibility("default")))
void muse_opt_dma_clear_weights() {{
  std::lock_guard<std::mutex> lock(muse_opt_dma_mutex());
  muse_opt_dma_entries().clear();
  muse_opt_dma_fqns().clear();
}}

}} // extern "C"

}} // namespace executorch::backends::cuda"""

    return _replace_exact(src, old_tail, new_tail, "shims_memory.c7_dma_registry")


def patch_weight_cache_dma_register(src: str) -> str:
    marker = "// [muse-opt C7] DMA staging weight registry"
    if marker in src:
        return src

    old_incl = """#include <executorch/backends/cuda/runtime/cuda_weight_cache.h>"""
    new_incl = f"""#include <executorch/backends/cuda/runtime/cuda_weight_cache.h>
{marker}
extern "C" void muse_opt_dma_register_weight(
    uint64_t dev_ptr,
    const void* host_ptr,
    size_t nbytes,
    const char* fqn);"""
    src = _replace_exact(src, old_incl, new_incl, "cuda_weight_cache.c7_extern")

    old_log = """      ET_LOG(
          Error,
          "[muse-opt C2] host-mapped '%s' (%.2f MiB)",
          entry.fqn.c_str(),
          size_mb);"""

    new_log = """      ET_LOG(
          Error,
          "[muse-opt C2] host-mapped '%s' (%.2f MiB)",
          entry.fqn.c_str(),
          size_mb);
      // Register [1 MiB, 180 MiB] non-embedding/non-lm_head tensors for async DMA staging.
      if (allocation_size >= (1ULL << 20) &&
          allocation_size <= (180ULL << 20) &&
          entry.fqn.find("embed_tokens") == std::string::npos &&
          entry.fqn.find("lm_head") == std::string::npos) {
        muse_opt_dma_register_weight(
            reinterpret_cast<uint64_t>(storage_data),
            host_mapped_ptr,
            allocation_size,
            entry.fqn.c_str());
      }"""

    src = _replace_exact(src, old_log, new_log, "cuda_weight_cache.c7_register")

    old_want = """    const bool want_host_mapped =
        matches_csv_patterns(host_mapped_env, entry.fqn) && !too_small_for_hm;"""

    new_want = """    // [muse-opt C7] respect MUSE_OPT_KEEP_VRAM_PATTERNS for explicit host-mapped patterns too
    const bool keep_vram_explicit = matches_csv_patterns(
        std::getenv("MUSE_OPT_KEEP_VRAM_PATTERNS"), entry.fqn);
    const bool want_host_mapped =
        matches_csv_patterns(host_mapped_env, entry.fqn) && !too_small_for_hm &&
        !keep_vram_explicit;"""

    return _replace_exact(src, old_want, new_want, "cuda_weight_cache.c7_keep_vram")


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    modified = list(_load_c6().apply_all(root))
    targets = [
        (root / "backends/cuda/runtime/cuda_kv_cache.cpp", patch_cuda_kv_cache_max_columns),
        (root / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.h", patch_dflash_header_prompt_lookup),
        (root / "examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp", patch_dflash_cpp_prompt_lookup),
        (root / "backends/cuda/runtime/shims/memory.cpp", patch_shims_memory_dma_registry),
        (root / "backends/cuda/runtime/cuda_weight_cache.cpp", patch_weight_cache_dma_register),
    ]
    for path, fn in targets:
        if not path.is_file():
            raise FileNotFoundError(f"Missing target file: {path}")
        orig = path.read_text(encoding="utf-8")
        upd = fn(orig)
        if upd != orig:
            path.write_text(upd, encoding="utf-8")
            if path not in modified:
                modified.append(path)
    return modified


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <executorch_root>", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    modified = apply_all(root)
    print(f"[patch_executorch_c7] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
