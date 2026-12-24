#!/usr/bin/env python3
"""Phase 3 runtime patcher (workers/c17): Effort-Gated Latent Looping Dispatch.

Extends `scripts/patch_executorch_c16.py` (keeping SAM-in-Tree, draft_prefetch,
c15 Host-preferred KV fallback, c12 single-col KV) with:
  1. Discovers optional exported loop methods at startup:
     - `forward_l{k}_16`, `forward_l{k}_512`, `forward_l{k}_others`, `forward_l{k}_tree_64`
     for `k` in `1..3` (`max_loop_count_`).
     Registers `forward_l{k}_16` and `forward_l{k}_tree_64` for CUDA Graph capture.
  2. Runtime env controls (100% safe when running legacy f3-frontier models):
     - `MUSE_OPT_LOOP_COUNT=<0|1|2|3>`: explicit global override (for clean A/B evals)
     - `MUSE_OPT_EFFORT_LOOP_MAP="low:0,medium:0,high:1,xhigh:2,max:3"`:
       auto effort-gating by detecting exact Glimmer `Reasoning strength: {8|32|256|512|1024}.`
       token sequence inside the prompt during `positions[off] == 0` prefill!
  3. Per-`seq_id` loop tracking (`session_loop_count_`):
     - Routes every `execute_raw` chunk (`forward_16` / `forward_512` / `forward_others`)
       and `execute_tree_raw` (`forward_tree_64`) to `forward_l{L}_...` when `L > 0`
       and exported, otherwise falls back cleanly to the `L=0` base method.
     - Automatically resets `L=0` when a prompt has `low`/`medium` effort (bit-exact!).

Usage:
  python3 scripts/patch_executorch_c17.py /opt/executorch
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _load_c16():
    p = pathlib.Path(__file__).with_name("patch_executorch_c16.py")
    spec = importlib.util.spec_from_file_location("patch_executorch_c16", p)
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


C17_HELPERS = """
// [muse-opt C17] Effort-gated latent looping dispatch helpers.
static int c17_parse_loop_override() {
  const char* e = std::getenv("MUSE_OPT_LOOP_COUNT");
  if (e == nullptr || e[0] == '\\0') {
    return -1; // auto effort-gating
  }
  const int v = std::atoi(e);
  return (v >= 0 && v <= 3) ? v : -1;
}

static std::array<int, 5> c17_parse_effort_map() {
  // Index: 0=low(8), 1=medium(32), 2=high(256), 3=xhigh(512), 4=max(1024)
  std::array<int, 5> m = {0, 0, 0, 0, 0};
  const char* e = std::getenv("MUSE_OPT_EFFORT_LOOP_MAP");
  if (e == nullptr || e[0] == '\\0') {
    return m;
  }
  std::string s(e);
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
    size_t colon = tok.find(':');
    if (colon != std::string::npos) {
      std::string key = tok.substr(0, colon);
      int val = std::max(0, std::min(3, std::atoi(tok.substr(colon + 1).c_str())));
      while (!key.empty() && std::isspace(static_cast<unsigned char>(key.front()))) key.erase(key.begin());
      while (!key.empty() && std::isspace(static_cast<unsigned char>(key.back()))) key.pop_back();
      if (key == "low") m[0] = val;
      else if (key == "medium") m[1] = val;
      else if (key == "high") m[2] = val;
      else if (key == "xhigh") m[3] = val;
      else if (key == "max") m[4] = val;
    }
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return m;
}

static bool c17_match_seq(
    const std::vector<std::int64_t>& toks,
    size_t start,
    size_t limit,
    std::initializer_list<std::int64_t> pat) {
  if (start + pat.size() > limit) return false;
  size_t i = 0;
  for (std::int64_t v : pat) {
    if (toks[start + i] != v) return false;
    ++i;
  }
  return true;
}

static int c17_detect_effort_index(
    const std::vector<std::int64_t>& toks,
    size_t off,
    size_t len) {
  // Exact Glimmer 1.5 tokens for "Reasoning strength: {8|32|256|512|1024}."
  // Trailing token is 26 (".") standalone or 1574 (".\\n\\n") inside chat template.
  const size_t limit = std::min(toks.size(), off + std::min<size_t>(len, 512));
  for (size_t i = off; i + 7 <= limit; ++i) {
    if (toks[i] != 34956) continue;
    if (c17_match_seq(toks, i, limit, {34956, 300, 9762, 38, 220, 36}) && (toks[i + 6] == 26 || toks[i + 6] == 1574)) return 0; // low (8)
    if (c17_match_seq(toks, i, limit, {34956, 300, 9762, 38, 220, 1271}) && (toks[i + 6] == 26 || toks[i + 6] == 1574)) return 1; // medium (32)
    if (c17_match_seq(toks, i, limit, {34956, 300, 9762, 38, 220, 6506}) && (toks[i + 6] == 26 || toks[i + 6] == 1574)) return 2; // high (256)
    if (c17_match_seq(toks, i, limit, {34956, 300, 9762, 38, 220, 14274}) && (toks[i + 6] == 26 || toks[i + 6] == 1574)) return 3; // xhigh (512)
    if (c17_match_seq(toks, i, limit, {34956, 300, 9762, 38, 220, 6368, 32}) && i + 7 < limit && (toks[i + 7] == 26 || toks[i + 7] == 1574)) return 4; // max (1024)
  }
  return -1;
}

static std::string c17_loop_method_name(const std::string& base_name, int loop_count) {
  if (loop_count <= 0) return base_name;
  const std::string prefix = "forward_";
  if (base_name.rfind(prefix, 0) != 0) return base_name;
  return "forward_l" + std::to_string(loop_count) + "_" + base_name.substr(prefix.size());
}
"""


def patch_cuda_executor_h(src: str) -> str:
    marker = "// [muse-opt C17] Effort-gated latent looping state"
    if marker in src:
        return src
    if "#include <array>" not in src:
        src = _replace_exact(src, "#include <memory>", "#include <array>\n#include <memory>\n#include <unordered_map>\n#include <unordered_set>", "cuda_executor.h.includes")
    return _replace_exact(
        src,
        "  std::uint64_t tree_calls_ = 0;",
        f"""  std::uint64_t tree_calls_ = 0;
  {marker}
  std::unordered_set<std::string> loop_methods_;
  int max_loop_count_ = 0;
  int loop_override_ = -1;
  std::array<int, 5> effort_loop_map_ = {{0, 0, 0, 0, 0}};
  std::unordered_map<std::int32_t, int> session_loop_count_;""",
        "cuda_executor.h.c17_fields",
    )


def patch_cuda_executor_cpp(src: str) -> str:
    marker = "// [muse-opt C17] Discover optional forward_l{k}_*"
    if marker in src:
        return src

    src = _replace_exact(
        src,
        "// [muse-opt C13] forward_tree_{M}",
        C17_HELPERS + "\n// [muse-opt C13] forward_tree_{M}",
        "cuda_executor.cpp.c17_helpers",
    )

    src = _replace_exact(
        src,
        """  auto opts_with_tree = options;
  if (selected_tree) {
    opts_with_tree.additional_cuda_graph_methods.push_back(selected_tree->name);
    ET_LOG(
        Error,
        "[muse-opt C13] selected tree verify method %s (M=%d)",
        selected_tree->name.c_str(),
        selected_tree->max_tokens);
  }""",
        f"""  auto opts_with_tree = options;
  if (selected_tree) {{
    opts_with_tree.additional_cuda_graph_methods.push_back(selected_tree->name);
    ET_LOG(
        Error,
        "[muse-opt C13] selected tree verify method %s (M=%d)",
        selected_tree->name.c_str(),
        selected_tree->max_tokens);
  }}
  {marker}
  std::unordered_set<std::string> loop_methods;
  int max_loop_count = 0;
  const int loop_override = c17_parse_loop_override();
  const auto effort_loop_map = c17_parse_effort_map();
  for (int k = 1; k <= 3; ++k) {{
    for (const char* suffix : {{"16", "512", "others", "tree_64"}}) {{
      const std::string lname = "forward_l" + std::to_string(k) + "_" + suffix;
      if (std::find(names.begin(), names.end(), lname) != names.end()) {{
        loop_methods.insert(lname);
        if (k > max_loop_count) max_loop_count = k;
        if (std::string(suffix) == "16" || std::string(suffix) == "tree_64") {{
          opts_with_tree.additional_cuda_graph_methods.push_back(lname);
        }}
      }}
    }}
  }}
  if (max_loop_count > 0) {{
    ET_LOG(
        Error,
        "[muse-opt C17] discovered %zu loop methods (max_L=%d, override=%d, map=low:%d,med:%d,high:%d,xhigh:%d,max:%d)",
        loop_methods.size(),
        max_loop_count,
        loop_override,
        effort_loop_map[0],
        effort_loop_map[1],
        effort_loop_map[2],
        effort_loop_map[3],
        effort_loop_map[4]);
  }}""",
        "cuda_executor.cpp.c17_discover",
    )

    src = _replace_exact(
        src,
        "  executor->tree_method_ = std::move(selected_tree);",
        """  executor->tree_method_ = std::move(selected_tree);
  executor->loop_methods_ = std::move(loop_methods);
  executor->max_loop_count_ = max_loop_count;
  executor->loop_override_ = loop_override;
  executor->effort_loop_map_ = effort_loop_map;""",
        "cuda_executor.cpp.c17_assign",
    )

    src = _replace_exact(
        src,
        """  if (tree_method_ &&
      module_->load_method(
          tree_method_->name,
          /*planned_memory=*/nullptr,
          /*event_tracer=*/nullptr,
          &options_map) != Error::Ok) {
    ET_LOG(Error, "CudaExecutor: could not load %s", tree_method_->name.c_str());
    return false;
  }""",
        """  if (tree_method_ &&
      module_->load_method(
          tree_method_->name,
          /*planned_memory=*/nullptr,
          /*event_tracer=*/nullptr,
          &options_map) != Error::Ok) {
    ET_LOG(Error, "CudaExecutor: could not load %s", tree_method_->name.c_str());
    return false;
  }
  for (const std::string& lname : loop_methods_) {
    if (module_->load_method(
            lname,
            /*planned_memory=*/nullptr,
            /*event_tracer=*/nullptr,
            &options_map) != Error::Ok) {
      ET_LOG(Error, "[muse-opt C17] could not load loop method %s", lname.c_str());
      return false;
    }
  }""",
        "cuda_executor.cpp.c17_load",
    )

    # Route execute_raw slice method selection through per-session loop count
    # (BEFORE sizing/padding tensors so forward_1 -> forward_l{k}_16 pads width 1 -> 16).
    src = _replace_exact(
        src,
        """    // Static selector widths are fixed; dynamic selectors have an independent
    // axis but are still bounded by the exported maximum step.
    const auto row_limit = static_cast<std::size_t>(
        method.is_static ? slice.width : method.max_tokens);
    if (selected.size() > row_limit) {
      ET_LOG(
          Error,
          "CudaExecutor: too many raw selectors for %s",
          method.name.c_str());
      return false;
    }
    const std::size_t rows = method.is_static
        ? slice.width
        : std::max<std::size_t>(selected.size(), min_selected_rows_);
    selected.resize(rows, selected.empty() ? 0 : selected.back());
    if (!ctl_->declare_step(std::vector<std::int32_t>(
            step.seq_ids.begin() + off, step.seq_ids.begin() + off + n))) {
      return false;
    }
    std::vector<std::int64_t> token_values(
        step.tokens.begin() + off, step.tokens.begin() + off + n);
    std::vector<std::int64_t> position_values(
        step.positions.begin() + off, step.positions.begin() + off + n);
    token_values.resize(slice.width, 0);
    pad_positions_for_static_step(
        position_values, step, off, n, slice.width, max_session_tokens_);
    auto tokens = make_tensor_ptr({1, slice.width}, std::move(token_values));
    auto positions = make_tensor_ptr({slice.width}, std::move(position_values));
    auto selector = make_tensor_ptr(
        {static_cast<::executorch::aten::SizesType>(rows)},
        std::move(selected));
    auto result = module_->execute(method.name, {tokens, positions, selector});""",
        """    int active_l = 0;
    if (max_loop_count_ > 0 && n > 0) {
      const std::int32_t sid = step.seq_ids[off];
      if (step.positions[off] == 0) {
        int chosen = 0;
        if (loop_override_ >= 0) {
          chosen = std::min(loop_override_, max_loop_count_);
        } else {
          const int eidx = c17_detect_effort_index(step.tokens, static_cast<size_t>(off), static_cast<size_t>(n));
          if (eidx >= 0) {
            chosen = std::min(effort_loop_map_[static_cast<size_t>(eidx)], max_loop_count_);
          }
          if (eidx >= 0 || chosen > 0) {
            ET_LOG(Error, "[muse-opt C17] session_loop seq=%d effort_idx=%d L=%d", sid, eidx, chosen);
          }
        }
        session_loop_count_[sid] = chosen;
        active_l = chosen;
      } else {
        auto it_l = session_loop_count_.find(sid);
        if (it_l != session_loop_count_.end()) {
          active_l = it_l->second;
        } else if (loop_override_ >= 0) {
          active_l = std::min(loop_override_, max_loop_count_);
        }
      }
    }
    std::string exec_name = method.name;
    auto exec_width = slice.width;
    bool exec_static = method.is_static;
    if (active_l > 0) {
      const std::string cand = c17_loop_method_name(method.name, active_l);
      if (loop_methods_.count(cand) > 0) {
        exec_name = cand;
      } else if (method.is_static && method.max_tokens <= 16) {
        const std::string cand16 = "forward_l" + std::to_string(active_l) + "_16";
        if (loop_methods_.count(cand16) > 0) {
          exec_name = cand16;
          exec_width = 16;
          exec_static = true;
        }
      } else if (method.is_static && method.max_tokens <= 512) {
        const std::string cand512 = "forward_l" + std::to_string(active_l) + "_others";
        if (loop_methods_.count(cand512) > 0) {
          exec_name = cand512;
          exec_static = false;
        }
      }
    }
    // Static selector widths are fixed; dynamic selectors have an independent
    // axis but are still bounded by the exported maximum step.
    const auto row_limit = static_cast<std::size_t>(
        exec_static ? exec_width : method.max_tokens);
    if (selected.size() > row_limit) {
      ET_LOG(
          Error,
          "CudaExecutor: too many raw selectors for %s",
          exec_name.c_str());
      return false;
    }
    const std::size_t rows = exec_static
        ? exec_width
        : std::max<std::size_t>(selected.size(), min_selected_rows_);
    selected.resize(rows, selected.empty() ? 0 : selected.back());
    if (!ctl_->declare_step(std::vector<std::int32_t>(
            step.seq_ids.begin() + off, step.seq_ids.begin() + off + n))) {
      return false;
    }
    std::vector<std::int64_t> token_values(
        step.tokens.begin() + off, step.tokens.begin() + off + n);
    std::vector<std::int64_t> position_values(
        step.positions.begin() + off, step.positions.begin() + off + n);
    token_values.resize(exec_width, 0);
    pad_positions_for_static_step(
        position_values, step, off, n, exec_width, max_session_tokens_);
    auto tokens = make_tensor_ptr({1, exec_width}, std::move(token_values));
    auto positions = make_tensor_ptr({exec_width}, std::move(position_values));
    auto selector = make_tensor_ptr(
        {static_cast<::executorch::aten::SizesType>(rows)},
        std::move(selected));
    auto result = module_->execute(exec_name, {tokens, positions, selector});""",
        "cuda_executor.cpp.c17_exec_raw",
    )

    # Route execute_tree_raw through per-session loop count
    src = _replace_exact(
        src,
        """  auto result =
      module_->execute(tree_method_->name, {t_tok, t_rope, t_kv, t_mask, t_sel});""",
        """  std::string tree_exec_name = tree_method_->name;
  if (max_loop_count_ > 0) {
    int active_l = 0;
    auto it_l = session_loop_count_.find(seq_id);
    if (it_l != session_loop_count_.end()) {
      active_l = it_l->second;
    } else if (loop_override_ >= 0) {
      active_l = std::min(loop_override_, max_loop_count_);
    }
    if (active_l > 0) {
      const std::string cand = c17_loop_method_name(tree_method_->name, active_l);
      if (loop_methods_.count(cand) > 0) {
        tree_exec_name = cand;
      }
    }
  }
  auto result =
      module_->execute(tree_exec_name, {t_tok, t_rope, t_kv, t_mask, t_sel});""",
        "cuda_executor.cpp.c17_exec_tree",
    )
    return src


def patch_cuda_kv_pool_cpp(src: str) -> str:
    marker = "// [muse-opt C17] Allow subset virtual KV layers"
    if marker in src:
        return src
    return _replace_exact(
        src,
        """  ET_CHECK_OR_RETURN_ERROR(
      found_layers == 0 || found_layers == layers_.size(),
      InvalidProgram,
      "offgraph_kv: program carries %zu of %zu layers' storage",
      found_layers,
      layers_.size());
  ET_CHECK_OR_RETURN_ERROR(
      found_side == (found_layers == 0 ? 0 : side_specs_.size()),
      InvalidProgram,
      "offgraph_kv: program carries %zu of %zu side buffers",
      found_side,
      side_specs_.size());""",
        f"""  {marker} (e.g. L=0 carries 52 of 88 layers)
  ET_CHECK_OR_RETURN_ERROR(
      found_layers == 0 || found_layers <= layers_.size(),
      InvalidProgram,
      "offgraph_kv: program carries %zu of %zu layers' storage",
      found_layers,
      layers_.size());
  ET_CHECK_OR_RETURN_ERROR(
      found_side <= (found_layers == 0 ? 0 : side_specs_.size()),
      InvalidProgram,
      "offgraph_kv: program carries %zu of %zu side buffers",
      found_side,
      side_specs_.size());""",
        "cuda_kv_pool.cpp.c17_subset_layers",
    )


def apply_all(root: pathlib.Path) -> list[pathlib.Path]:
    c16 = _load_c16()
    modified: list[pathlib.Path] = list(c16.apply_all(root))

    for rel, fn in [
        ("backends/cuda/runtime/cuda_kv_pool.cpp", patch_cuda_kv_pool_cpp),
        ("backends/cuda/batching/cuda_executor.h", patch_cuda_executor_h),
        ("backends/cuda/batching/cuda_executor.cpp", patch_cuda_executor_cpp),
    ]:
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
    print(f"[patch_executorch_c17] patched {len(modified)} files under {root}:")
    for p in modified:
        print(f"  - {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
