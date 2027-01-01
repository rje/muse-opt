use clap::{Parser, Subcommand};
use smiddy::hw::{
    build_launch_plan, default_home, resolve_worker_dir, Arch, GpuInfo, PlanOptions, Tier,
};
use smiddy::pull::{
    preset_paths, pull_preset, pull_subdir_for_backend, ModelPreset, DEFAULT_GH_REPO,
};
use smiddy::update::{run_update, UpdateOptions, UpdateOutcome};
use smiddy::server::{build_router, AppState, SessionTable};
use smiddy::template::ChatRenderer;
use smiddy::worker::WorkerClient;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::{Mutex, Semaphore};
use tracing::info;

#[derive(Parser)]
#[command(
    name = "smiddy",
    version,
    about = "Hand-tuned zero-Python CUDA inference engine & OpenAI-compatible server for everyday RTX GPUs"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the OpenAI-compatible HTTP server (downloads model/worker automatically if missing)
    #[command(visible_alias = "run")]
    Serve(ServeArgs),
    /// Download and SHA-256 verify model weights, tokenizer, and worker binary
    Pull(PullArgs),
    /// List built-in model presets, HuggingFace sources, requirements, and local cache status
    Models(ModelsArgs),
    /// Print detected GPU, architecture, VRAM tier, and launch plan without starting the worker
    Info(InfoArgs),
    /// Check for and install updated smiddy + native engine releases from GitHub
    Update(UpdateArgs),
}

#[derive(Parser, Clone)]
struct UpdateArgs {
    /// Only check whether a newer release is available without downloading
    #[arg(long)]
    check: bool,
    /// Install a specific release tag (e.g. `v3.2.0` or `3.2.0`)
    #[arg(long)]
    version: Option<String>,
    /// Reinstall even if the target version matches or is older than the current binary
    #[arg(long)]
    force: bool,
    /// Override installation directory (defaults to the directory containing this binary)
    #[arg(long)]
    install_dir: Option<PathBuf>,
    /// GitHub repository to check for releases
    #[arg(long, default_value = DEFAULT_GH_REPO)]
    repo: String,
}

#[derive(Parser, Clone)]
struct ModelsArgs {
    #[arg(long)]
    home: Option<PathBuf>,
}

#[derive(Parser, Clone)]
struct PullArgs {
    /// Model preset (`glimmer15`, `qwen4`, `gemma4`, `qwen3-coder`; defaults to `glimmer15`)
    preset: Option<String>,
    #[arg(long, default_value = "auto")]
    arch: String,
    /// Override HuggingFace repository ID for the selected preset
    #[arg(long)]
    hf_repo: Option<String>,
    #[arg(long)]
    home: Option<PathBuf>,
    #[arg(long)]
    worker_dir: Option<PathBuf>,
    #[arg(long)]
    vision: bool,
    #[arg(long)]
    skip_worker: bool,
    #[arg(long)]
    skip_model: bool,
    /// Skip downloading the companion speculative draft/assistant model
    #[arg(long)]
    no_assistant: bool,
    /// Inference backend: `auto` (native if libsmiddy_engine is present or on Windows), `native`, or `executorch`
    #[arg(long, default_value = "auto")]
    backend: String,
    /// Path to `libsmiddy_engine.so` / `smiddy_engine.dll` when checking `--backend auto`
    #[arg(long)]
    engine_lib: Option<PathBuf>,
    /// Skip pre-download NVIDIA GPU architecture / driver version check
    #[arg(long)]
    skip_driver_check: bool,
}

#[derive(Parser, Clone)]
struct InfoArgs {
    /// Optional model preset (`glimmer15`, `qwen4`, `gemma4`, `qwen3-coder`; defaults to `glimmer15`)
    preset: Option<String>,
    #[arg(long, default_value = "auto")]
    arch: String,
    #[arg(long, default_value = "auto")]
    tier: String,
    #[arg(long)]
    context: Option<u32>,
    #[arg(long)]
    tiered_256k: bool,
    #[arg(long)]
    sam_63: bool,
    #[arg(long)]
    vision: bool,
    #[arg(long)]
    home: Option<PathBuf>,
    #[arg(long)]
    worker_dir: Option<PathBuf>,
    /// Inference backend: `auto` (native if libsmiddy_engine is present or on Windows), `native`, or `executorch`
    #[arg(long, default_value = "auto")]
    backend: String,
    /// Path to `libsmiddy_engine.so` / `smiddy_engine.dll` when `--backend native`
    #[arg(long)]
    engine_lib: Option<PathBuf>,
    /// Target down_proj layers offloaded to pinned host RAM for `--backend native` (auto if omitted)
    #[arg(long)]
    offload_mlps: Option<i32>,
    /// Enable TidalDecode-3L sparse global attention above 16K context for `--backend native` (default: on when ctx > 16K)
    #[arg(long)]
    tidal: bool,
    /// Force dense global attention above 16K context for `--backend native`
    #[arg(long)]
    no_tidal: bool,
    /// Multi-GPU layer-split pipeline parallelism: `auto`, `all`, `single`, or explicit counts like `26,26` / `0:24,1:28`
    #[arg(long, default_value = "auto")]
    gpu_split: String,
    /// Skip pre-download NVIDIA GPU architecture / driver version check
    #[arg(long)]
    skip_driver_check: bool,
}

#[derive(Parser, Clone)]
struct ServeArgs {
    /// Model preset (`glimmer15`, `qwen4`, `gemma4`, `qwen3-coder`; defaults to `glimmer15` when --data-path is omitted)
    preset: Option<String>,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// Override served OpenAI model ID (defaults to preset model ID, or `glimmer_1_5`)
    #[arg(long)]
    model_id: Option<String>,
    #[arg(long, default_value = "auto")]
    arch: String,
    #[arg(long, default_value = "auto")]
    tier: String,
    #[arg(long)]
    context: Option<u32>,
    #[arg(long, default_value_t = 1)]
    concurrency: u32,
    #[arg(long)]
    tiered_256k: bool,
    #[arg(long)]
    sam_63: bool,
    #[arg(long)]
    tree_verify: Option<u32>,
    #[arg(long)]
    vision: bool,
    #[arg(long)]
    no_auto_pull: bool,
    /// Skip downloading the companion speculative draft/assistant model
    #[arg(long)]
    no_assistant: bool,
    /// Override HuggingFace repository ID for the selected preset
    #[arg(long)]
    hf_repo: Option<String>,
    #[arg(long)]
    home: Option<PathBuf>,
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long)]
    data_path: Option<PathBuf>,
    /// Standalone `vision.safetensors` addon path for `--backend native --vision` (auto-discovered beside `--data-path` if omitted)
    #[arg(long)]
    vision_path: Option<PathBuf>,
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// Optional Jinja chat template override file (defaults to tokenizer sidecar or embedded template by model ID)
    #[arg(long)]
    chat_template: Option<PathBuf>,
    #[arg(long)]
    worker_dir: Option<PathBuf>,
    /// Inference backend: `auto` (native if libsmiddy_engine is present or on Windows), `native`, or `executorch`
    #[arg(long, default_value = "auto")]
    backend: String,
    /// Path to `libsmiddy_engine.so` / `smiddy_engine.dll` when `--backend native`
    #[arg(long)]
    engine_lib: Option<PathBuf>,
    /// Target down_proj layers offloaded to pinned host RAM for `--backend native` (auto if omitted)
    #[arg(long)]
    offload_mlps: Option<i32>,
    /// Enable TidalDecode-3L sparse global attention above 16K context for `--backend native` (default: on when ctx > 16K)
    #[arg(long)]
    tidal: bool,
    /// Force dense global attention above 16K context for `--backend native`
    #[arg(long)]
    no_tidal: bool,
    /// KV cache dtype for `--backend native`: `auto` (k8v4 on >=22 GB Ada/Blackwell, nvfp4 on Ampere/sm_86 or <22 GB), `nvfp4`, `k8v4`, or `bf16`
    #[arg(long, default_value = "auto")]
    kv_dtype: String,
    /// Optional repo/directory to pre-index into persistent Repo-SAM (0 VRAM, lossless coding acceleration)
    #[arg(long)]
    sam_repo: Option<PathBuf>,
    /// Host-RAM multi-slot LRU KV prefix cache budget in MiB for `--backend native` (0 disables)
    #[arg(long, default_value_t = 4096)]
    kv_cache_ram_mb: usize,
    /// Stream Qwen4's 22 GB PLE n-gram table from SSD instead of RAM: `auto`, `on`, or `off`
    #[arg(long, default_value = "auto")]
    ple_stream: String,
    /// Hot n-gram RAM cache budget in MiB when `--ple-stream` is active (default: 512)
    #[arg(long)]
    ple_cache_mb: Option<u32>,
    /// Multi-GPU layer-split pipeline parallelism: `auto`, `all`, `single`, or explicit counts like `26,26` / `0:24,1:28`
    #[arg(long, default_value = "auto")]
    gpu_split: String,
    /// Skip pre-download NVIDIA GPU architecture / driver version check
    #[arg(long)]
    skip_driver_check: bool,
}

fn collect_sam_repo_texts(root: &std::path::Path, max_bytes: usize) -> Vec<String> {
    let mut stack = vec![root.to_path_buf()];
    let mut out = Vec::new();
    let mut total = 0usize;
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if path.is_dir() {
                if matches!(name.as_str(), ".git" | "target" | "node_modules" | "__pycache__" | "build" | ".venv" | "dist") {
                    continue;
                }
                stack.push(path);
                continue;
            }
            let Ok(meta) = entry.metadata() else { continue };
            let sz = meta.len() as usize;
            if sz == 0 || sz > 512 * 1024 || total + sz > max_bytes {
                continue;
            }
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            let ok_ext = matches!(
                ext.as_str(),
                "rs" | "py" | "c" | "cc" | "cpp" | "h" | "hpp" | "cu" | "cuh"
                    | "js" | "ts" | "tsx" | "jsx" | "go" | "java" | "kt" | "swift"
                    | "md" | "txt" | "toml" | "yaml" | "yml" | "json" | "sh" | "cmake"
            ) || name == "CMakeLists.txt" || name == "Makefile";
            if !ok_ext {
                continue;
            }
            if let Ok(content) = std::fs::read_to_string(&path) {
                if !content.is_empty() && !content.contains('\0') {
                    total += content.len();
                    out.push(content);
                }
            }
        }
    }
    out
}

fn validate_native_gpu_and_driver(gpus: &[GpuInfo], devices: &[i32]) -> Result<(), String> {
    for &dev in devices {
        let g = gpus
            .get(dev as usize)
            .ok_or_else(|| format!("device index {dev} out of range"))?;
        if g.compute_cap < 8.59 {
            return Err(format!(
                "smiddy native CUDA engine requires NVIDIA RTX 30/40/50 (sm_86+, compute capability >= 8.6); detected GPU {dev} `{}` (sm_{}). Pass --skip-driver-check to override.",
                g.name,
                (g.compute_cap * 10.0).round() as i32
            ));
        }
        let drv = g.driver_version.trim();
        if !drv.is_empty() {
            if let Some(major) = drv.split('.').next().and_then(|s| s.parse::<u32>().ok()) {
                if major < 580 {
                    return Err(format!(
                        "smiddy native CUDA 13.2 engine requires NVIDIA driver >= 580 (595+ recommended); detected `{drv}` on GPU {dev} `{}`. Please update your driver, or pass --skip-driver-check to override.",
                        g.name
                    ));
                }
            }
        }
    }
    Ok(())
}

fn is_hf_model_dir(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    if path.join("model.safetensors").is_file() {
        return true;
    }
    path.join("config.json").is_file() && path.join("model.safetensors.index.json").is_file()
}

fn resolve_tokenizer_path(explicit: Option<PathBuf>, data_path: &Path, fallback: PathBuf) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }
    if data_path.is_dir() {
        let dir_tok = data_path.join("tokenizer.json");
        if dir_tok.is_file() {
            return dir_tok;
        }
    } else if let Some(parent) = data_path.parent() {
        let side_tok = parent.join("tokenizer.json");
        if side_tok.is_file() {
            return side_tok;
        }
    }
    fallback
}

fn resolve_use_native(spec: &str, engine_lib_exists: bool) -> Result<bool, String> {
    match spec.to_ascii_lowercase().as_str() {
        "native" => Ok(true),
        "executorch" => Ok(false),
        "auto" => Ok(cfg!(windows) || engine_lib_exists),
        other => Err(format!(
            "invalid --backend `{other}` (expected auto, native, or executorch)"
        )),
    }
}

#[cfg(test)]
fn resolve_native_kv_dtype(
    spec: &str,
    arch: Arch,
    vram_total_mib: u64,
) -> Result<(i32, &'static str), String> {
    resolve_native_kv_dtype_for_preset(spec, arch, vram_total_mib, ModelPreset::Glimmer15)
}

fn resolve_native_kv_dtype_for_preset(
    spec: &str,
    arch: Arch,
    vram_total_mib: u64,
    preset: ModelPreset,
) -> Result<(i32, &'static str), String> {
    match spec.to_ascii_lowercase().as_str() {
        "auto" => {
            // High-KV-cost models (Gemma-4 global head_dim=512, Qwen3-Coder 48 full-attn layers)
            // overflow 24 GB VRAM at 128K default context under k8v4; keep them on nvfp4 until 28 GB+.
            let k8v4_min_mib = match preset {
                ModelPreset::Gemma4 | ModelPreset::Qwen3Coder => 28_000,
                ModelPreset::Glimmer15 | ModelPreset::Qwen4 => 22_000,
            };
            if vram_total_mib >= k8v4_min_mib && arch != Arch::Sm86 {
                Ok((2, "k8v4"))
            } else {
                Ok((1, "nvfp4"))
            }
        }
        "bf16" => Ok((0, "bf16")),
        "nvfp4" => Ok((1, "nvfp4")),
        "k8v4" => Ok((2, "k8v4")),
        other => Err(format!(
            "invalid --kv-dtype `{other}` (expected auto, nvfp4, k8v4, or bf16)"
        )),
    }
}

fn infer_preset_from_config(data_path: &Path) -> Option<ModelPreset> {
    let cfg_path = if data_path.is_dir() {
        data_path.join("config.json")
    } else {
        data_path.parent()?.join("config.json")
    };
    let raw = match std::fs::read_to_string(&cfg_path) {
        Ok(s) => s,
        Err(_) => {
            // Glimmer 1.5 safetensors embeds architecture metadata inside model.safetensors
            // without a separate HF config.json.
            let has_glimmer_st = (data_path.is_dir() && data_path.join("model.safetensors").is_file())
                || (data_path.is_file()
                    && data_path.extension().and_then(|e| e.to_str()) == Some("safetensors"));
            return has_glimmer_st.then_some(ModelPreset::Glimmer15);
        }
    };
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let mtype = val
        .get("model_type")
        .or_else(|| val.get("text_config").and_then(|tc| tc.get("model_type")))
        .and_then(|v| v.as_str())?
        .to_ascii_lowercase();
    if mtype.starts_with("gemma4") || mtype.starts_with("gemma_4") {
        Some(ModelPreset::Gemma4)
    } else if mtype.starts_with("qwen4") || mtype.starts_with("qwen_4") {
        Some(ModelPreset::Qwen4)
    } else if mtype.starts_with("qwen3_moe") || mtype.starts_with("qwen3") {
        Some(ModelPreset::Qwen3Coder)
    } else if mtype.starts_with("muse_glimmer") {
        Some(ModelPreset::Glimmer15)
    } else {
        None
    }
}

fn parser_format_for_preset(preset: ModelPreset) -> smiddy::parser::ParserFormat {
    match preset {
        ModelPreset::Glimmer15 => smiddy::parser::ParserFormat::Glimmer,
        ModelPreset::Qwen4 => smiddy::parser::ParserFormat::Qwen4,
        ModelPreset::Gemma4 => smiddy::parser::ParserFormat::Gemma4,
        ModelPreset::Qwen3Coder => smiddy::parser::ParserFormat::Qwen3Coder,
    }
}

fn resolve_native_auto_offload(
    arch: Arch,
    vram_total_mib: u64,
    max_ctx: i32,
    want_vis: bool,
    kv_dtype: i32,
) -> i32 {
    let mut off = if vram_total_mib >= 22_000 {
        0
    } else if vram_total_mib >= 15_000 {
        let base = if max_ctx >= 196_608 {
            15 // verified on RTX 5080 16 GB (v38b: 100 MiB alloc free, 243.0 tok/s coding20)
        } else if max_ctx >= 98_304 {
            8  // verified on RTX 5080 16 GB (v38b: 80 MiB alloc free, 248.5 tok/s coding20)
        } else if max_ctx >= 24_576 {
            4  // verified on RTX 5080 16 GB (v38b: 64 MiB alloc free, 250.8 tok/s coding20)
        } else {
            0  // verified on RTX 5080 16 GB (v38b: 128 MiB alloc free, 253.7 tok/s coding20)
        };
        match arch {
            Arch::Sm120 => base,
            Arch::Sm89 | Arch::Sm86 => std::cmp::max(2, base + 1), // 2 / 5 / 9 / 16 (calibrated on RTX 4080 16 GB v40b)
        }
    } else if vram_total_mib >= 11_000 {
        if max_ctx >= 196_608 {
            66
        } else if max_ctx >= 98_304 {
            62 // calibrated on RTX 3060 12 GB v40b (off=61 had 336 MiB alloc free, 128K needle PASS)
        } else {
            60 // calibrated on RTX 3060 12 GB v40b (off=59 had 316 MiB alloc free; desktop-safe)
        }
    } else if vram_total_mib >= 9_500 {
        if max_ctx >= 196_608 {
            80
        } else if max_ctx >= 98_304 {
            76 // calibrated on RTX 3080 10 GB v41 (512 MiB alloc free, 128K needle PASS)
        } else {
            74 // calibrated on RTX 3080 10 GB v41 (492 MiB alloc free, 64K needle PASS)
        }
    } else {
        104
    };
    if vram_total_mib < 22_000 && kv_dtype == 2 {
        let kv_bump = if max_ctx >= 196_608 {
            5
        } else if max_ctx >= 98_304 {
            3
        } else if max_ctx >= 24_576 {
            2
        } else {
            1
        };
        off = (off + kv_bump).min(104);
    }
    if want_vis && vram_total_mib < 22_000 {
        off = (off + 4).min(104);
    }
    off
}

fn read_config_native_max_ctx(data_path: &Path) -> Option<u32> {
    let cfg_path = if data_path.is_dir() {
        data_path.join("config.json")
    } else {
        data_path.parent()?.join("config.json")
    };
    let raw = std::fs::read_to_string(cfg_path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let tc = val.get("text_config").unwrap_or(&val);
    if tc.get("rope_scaling").is_some_and(|rs| !rs.is_null()) {
        return None;
    }
    let max_pos = tc.get("max_position_embeddings")?.as_u64()?;
    let clamped = max_pos.min(u32::MAX as u64) as u32;
    (clamped >= 2048).then_some(clamped)
}

fn resolve_default_context(
    preset: ModelPreset,
    eff_vram_mib: u64,
    tiered_256k: bool,
    native_max_pos: Option<u32>,
) -> u32 {
    let base = match preset {
        ModelPreset::Glimmer15 | ModelPreset::Qwen4 => {
            if eff_vram_mib >= 14_000 || tiered_256k {
                262_144
            } else {
                131_072
            }
        }
        ModelPreset::Gemma4 | ModelPreset::Qwen3Coder => {
            if eff_vram_mib >= 28_000 {
                262_144
            } else if eff_vram_mib >= 22_000 {
                131_072
            } else if eff_vram_mib >= 14_000 {
                65_536
            } else {
                32_768
            }
        }
    };
    if let Some(max_pos) = native_max_pos {
        base.min(max_pos)
    } else {
        base
    }
}

fn extra_offload_for_used_vram(vram_total_mib: u64, vram_used_mib: u64) -> i32 {
    if vram_total_mib >= 22_000 || vram_used_mib <= 100 {
        0
    } else {
        ((vram_used_mib.saturating_sub(64) + 95) / 96) as i32
    }
}

fn query_primary_gpu_used_mib(device_idx: usize) -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "-i",
            &device_idx.to_string(),
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    s.lines().next()?.trim().parse::<u64>().ok()
}

fn is_generic_hf_model(data_path: &std::path::Path) -> bool {
    let cfg_path = if data_path.is_dir() {
        data_path.join("config.json")
    } else if let Some(parent) = data_path.parent() {
        parent.join("config.json")
    } else {
        return false;
    };
    let Ok(txt) = std::fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return false;
    };
    let mt = v
        .get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .and_then(|m| m.as_str())
        .or_else(|| v.get("model_type").and_then(|m| m.as_str()))
        .unwrap_or("");
    matches!(
        mt,
        "gemma4_text"
            | "gemma4"
            | "qwen3"
            | "qwen2"
            | "llama"
            | "qwen3_moe"
            | "qwen4_moe_text"
            | "qwen4_moe"
    )
}

fn has_companion_glimmer_assistant(data_path: &std::path::Path) -> bool {
    if std::env::var("SMIDDY_NO_DRAFT").ok().as_deref() == Some("1") {
        return false;
    }
    let base_str = data_path.to_string_lossy();
    let trimmed = base_str.trim_end_matches('/');
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(dm) = std::env::var("SMIDDY_DRAFT_MODEL") {
        if !dm.is_empty() {
            cands.push(std::path::PathBuf::from(dm));
        }
    }
    cands.push(std::path::PathBuf::from(format!("{trimmed}-assistant")));
    cands.push(std::path::PathBuf::from(trimmed).join("assistant"));
    for cand in cands {
        if let Ok(cfg) = std::fs::read_to_string(cand.join("config.json")) {
            if cfg.contains("\"muse_glimmer_assistant\"") {
                return true;
            }
        }
    }
    false
}

fn apply_companion_assistant_offload_bump(
    base_offload: i32,
    vram_total_mib: u64,
    has_companion_assistant: bool,
) -> i32 {
    if has_companion_assistant && vram_total_mib < 22_000 {
        (base_offload + 6).min(104)
    } else {
        base_offload
    }
}

fn resolve_native_default_tree(arch: Arch, vram_total_mib: u64) -> u32 {
    match arch {
        Arch::Sm120 | Arch::Sm89 => 32, // verified faster on RTX 5090, 5080, and 4080
        Arch::Sm86 if vram_total_mib >= 22_000 => 32, // verified faster on 350W RTX 3090 v40b (CODE 159 vs 148, REASON 143 vs 100)
        Arch::Sm86 => 16,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct GpuSplitPlan {
    devices: Vec<i32>,
    layer_counts: Vec<i32>, // empty => auto VRAM-balanced inside C++ engine
    effective_vram_mib: u64,
}

#[cfg(test)]
fn resolve_gpu_split(spec: &str, gpus: &[GpuInfo]) -> Result<GpuSplitPlan, String> {
    resolve_gpu_split_for(spec, gpus, Some(52))
}

fn resolve_gpu_split_for(
    spec: &str,
    gpus: &[GpuInfo],
    expected_layers: Option<i32>,
) -> Result<GpuSplitPlan, String> {
    if gpus.is_empty() {
        return Err("no GPUs detected".into());
    }
    let s = spec.trim().to_ascii_lowercase();
    if s == "single" || s == "none" || s == "0" {
        return Ok(GpuSplitPlan {
            devices: vec![0],
            layer_counts: Vec::new(),
            effective_vram_mib: gpus[0].vram_total_mib,
        });
    }
    if s == "auto" {
        // Auto-enable PP when >=2 GPUs are present and primary GPU alone cannot hold Glimmer resident (<22 GB).
        if gpus.len() >= 2 && gpus[0].vram_total_mib < 22_000 {
            let total: u64 = gpus.iter().map(|g| g.vram_total_mib).sum();
            return Ok(GpuSplitPlan {
                devices: (0..gpus.len() as i32).collect(),
                layer_counts: Vec::new(),
                effective_vram_mib: total,
            });
        }
        return Ok(GpuSplitPlan {
            devices: vec![0],
            layer_counts: Vec::new(),
            effective_vram_mib: gpus[0].vram_total_mib,
        });
    }
    if s == "all" {
        let total: u64 = gpus.iter().map(|g| g.vram_total_mib).sum();
        return Ok(GpuSplitPlan {
            devices: (0..gpus.len() as i32).collect(),
            layer_counts: Vec::new(),
            effective_vram_mib: total,
        });
    }
    // Explicit counts: "26,26" or "0:24,1:28"
    let mut devices = Vec::new();
    let mut counts = Vec::new();
    let mut total_vram = 0u64;
    let mut seen = std::collections::HashSet::new();
    for (idx, part) in spec.split(',').enumerate() {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (dev, cnt) = if let Some((d_str, c_str)) = p.split_once(':') {
            let d = d_str
                .trim()
                .parse::<i32>()
                .map_err(|_| format!("invalid device index in --gpu-split `{spec}`"))?;
            let c = c_str
                .trim()
                .parse::<i32>()
                .map_err(|_| format!("invalid layer count in --gpu-split `{spec}`"))?;
            (d, c)
        } else {
            let c = p
                .parse::<i32>()
                .map_err(|_| format!("invalid layer count in --gpu-split `{spec}`"))?;
            (idx as i32, c)
        };
        if dev < 0 || (dev as usize) >= gpus.len() {
            return Err(format!(
                "device index {dev} out of range (detected {} GPU(s)) in --gpu-split `{spec}`",
                gpus.len()
            ));
        }
        if cnt <= 0 {
            return Err(format!(
                "layer counts must be positive in --gpu-split `{spec}`"
            ));
        }
        devices.push(dev);
        counts.push(cnt);
        if seen.insert(dev) {
            total_vram += gpus[dev as usize].vram_total_mib;
        }
    }
    let sum: i32 = counts.iter().sum();
    if devices.is_empty() {
        return Err(format!(
            "--gpu-split `{spec}` must specify at least one device/layer count"
        ));
    }
    if let Some(exp) = expected_layers {
        if sum != exp {
            return Err(format!(
                "--gpu-split `{spec}` must specify positive layer counts summing to {exp} (got {sum})"
            ));
        }
    }
    Ok(GpuSplitPlan {
        devices,
        layer_counts: counts,
        effective_vram_mib: total_vram,
    })
}

fn resolve_arch(spec: &str, gpu: &GpuInfo) -> Result<Arch, Box<dyn std::error::Error>> {
    if spec.eq_ignore_ascii_case("auto") {
        Ok(Arch::from_compute_cap(gpu.compute_cap))
    } else {
        Ok(Arch::parse(spec)?)
    }
}

fn resolve_tier(spec: &str, gpu: &GpuInfo) -> Result<Tier, Box<dyn std::error::Error>> {
    if spec.eq_ignore_ascii_case("auto") {
        Ok(Tier::from_vram_mib(gpu.vram_total_mib))
    } else {
        Ok(Tier::parse(spec)?)
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let cmd = cli.command.unwrap_or_else(|| Commands::Serve(ServeArgs::parse_from(["serve"])));

    match cmd {
        Commands::Update(args) => {
            let outcome = run_update(UpdateOptions {
                check_only: args.check,
                version: args.version,
                force: args.force,
                install_dir: args.install_dir,
                repo: args.repo,
            })
            .await?;
            match outcome {
                UpdateOutcome::UpToDate {
                    current,
                    target,
                    release_url,
                } => {
                    println!("smiddy {current} is up to date (latest: {target}).");
                    if !release_url.is_empty() {
                        println!("Release: {release_url}");
                    }
                }
                UpdateOutcome::UpdateAvailable {
                    current,
                    target,
                    release_url,
                } => {
                    println!("Update available: {current} -> {target}");
                    if !release_url.is_empty() {
                        println!("Release: {release_url}");
                    }
                    println!("Run `smiddy update` to install.");
                }
                UpdateOutcome::Updated {
                    previous,
                    installed,
                    install_dir,
                    bin_path,
                    lib_path,
                    release_url,
                } => {
                    println!("Updated smiddy: {previous} -> {installed}");
                    println!("Install dir: {}", install_dir.display());
                    println!("  binary: {}", bin_path.display());
                    println!("  engine: {}", lib_path.display());
                    if !release_url.is_empty() {
                        println!("Release: {release_url}");
                    }
                }
            }
            Ok(())
        }
        Commands::Models(args) => {
            let home = args.home.unwrap_or_else(default_home);
            println!(
                "{:<12} {:<20} {:<6} {:<9} {:<44} {}",
                "PRESET", "MODEL_ID", "QUANT", "DISK", "HF_REPO", "STATUS"
            );
            for &preset in ModelPreset::all() {
                let spec = preset.spec();
                let (dp, tp, asst) = preset_paths(&home, preset, Arch::Sm120, false, true);
                let have_main = if preset == ModelPreset::Glimmer15 {
                    dp.is_file()
                        || dp.parent().is_some_and(|p| p.join("model.safetensors").is_file())
                        || is_hf_model_dir(&dp)
                } else {
                    is_hf_model_dir(&dp)
                };
                let have_tok = tp.is_file();
                let have_asst = asst
                    .as_ref()
                    .map(|p| p.join("config.json").is_file() && p.join("model.safetensors").is_file())
                    .unwrap_or(true);
                let status = if have_main && have_tok && have_asst {
                    "cached"
                } else if have_main {
                    "partial"
                } else {
                    "not pulled"
                };
                let qtag = if spec.custom_quant { "custom" } else { "vendor" };
                println!(
                    "{:<12} {:<20} {:<6} {:<9} {:<44} {}",
                    spec.slug, spec.model_id, qtag, spec.disk, spec.hf_repo, status
                );
                if let Some(ar) = spec.assistant_repo {
                    println!("             drafter: {ar}");
                }
                println!("             reqs:    VRAM {} | RAM {}", spec.vram, spec.ram);
            }
            Ok(())
        }
        Commands::Info(args) => {
            let preset = match args.preset.as_deref() {
                Some(p) => ModelPreset::parse(p)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?,
                None => ModelPreset::Glimmer15,
            };
            let gpus = GpuInfo::detect_all()?;
            let gpu = gpus[0].clone();
            let expected_layers = match preset {
                ModelPreset::Glimmer15 => Some(52),
                _ => None,
            };
            let split = resolve_gpu_split_for(&args.gpu_split, &gpus, expected_layers)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
            let arch = resolve_arch(&args.arch, &gpu)?;
            let eff_vram = if split.devices.len() > 1 { split.effective_vram_mib } else { gpu.vram_total_mib };
            let eff_gpu_for_tier = GpuInfo {
                vram_total_mib: eff_vram,
                ..gpu.clone()
            };
            let tier = resolve_tier(&args.tier, &eff_gpu_for_tier)?;
            let home = args.home.unwrap_or_else(default_home);
            let worker_dir = resolve_worker_dir(args.worker_dir.as_deref(), &home);
            let resolved_engine_lib = smiddy::native_engine::resolve_engine_lib(
                args.engine_lib.as_deref(),
                &worker_dir,
            );
            let use_native = if preset != ModelPreset::Glimmer15 && args.backend.eq_ignore_ascii_case("auto") {
                true
            } else {
                resolve_use_native(&args.backend, resolved_engine_lib.is_file())?
            };
            let (preset_data_path, preset_tok_path, _) =
                preset_paths(&home, preset, arch, args.vision, use_native);
            let model_dir = home
                .join("models")
                .join(pull_subdir_for_backend(arch, args.vision, use_native));
            let native_max_pos = read_config_native_max_ctx(&preset_data_path);
            let effective_ctx = args.context.or_else(|| {
                Some(resolve_default_context(
                    preset,
                    eff_vram,
                    args.tiered_256k,
                    native_max_pos,
                ))
            });
            let plan = build_launch_plan(PlanOptions {
                gpu: &gpu,
                arch,
                tier,
                context_override: effective_ctx,
                max_sessions: 1,
                tiered_256k: args.tiered_256k,
                sam_63: args.sam_63,
                tree_verify_override: None,
                model_path: &model_dir.join("model.pte"),
                data_path: &preset_data_path,
                tokenizer_path: &preset_tok_path,
                worker_dir: &worker_dir,
                pos_embed_path: Some(&model_dir.join("pos_embed.bin")),
            });
            let (kv_dtype, kv_label) = resolve_native_kv_dtype_for_preset("auto", arch, eff_vram, preset)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
            let native_offload = if preset != ModelPreset::Glimmer15
                || (split.devices.len() > 1 && split.effective_vram_mib >= 19_500)
            {
                0
            } else {
                let base = resolve_native_auto_offload(arch, eff_vram, plan.context as i32, args.vision, kv_dtype);
                let has_comp_asst = has_companion_glimmer_assistant(&preset_data_path);
                apply_companion_assistant_offload_bump(base, eff_vram, has_comp_asst)
            };
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                "preset": preset.spec().slug,
                "model_id": preset.spec().model_id,
                "gpu": gpu,
                "gpus": gpus,
                "gpu_split": {
                    "devices": split.devices,
                    "layer_counts": split.layer_counts,
                    "effective_vram_mib": split.effective_vram_mib,
                    "native_kv_dtype": kv_label,
                    "native_offload_mlps": args.offload_mlps.unwrap_or(native_offload),
                },
                "plan": plan,
            }))?);
            Ok(())
        }
        Commands::Pull(args) => {
            let preset = match args.preset.as_deref() {
                Some(s) => ModelPreset::parse(s)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?,
                None => ModelPreset::Glimmer15,
            };
            let home = args.home.unwrap_or_else(default_home);
            let worker_dir = resolve_worker_dir(args.worker_dir.as_deref(), &home);
            let resolved_engine_lib = smiddy::native_engine::resolve_engine_lib(
                args.engine_lib.as_deref(),
                &worker_dir,
            );
            let use_native = if preset != ModelPreset::Glimmer15 && args.backend.eq_ignore_ascii_case("auto") {
                true
            } else {
                resolve_use_native(&args.backend, resolved_engine_lib.is_file())?
            };
            if preset != ModelPreset::Glimmer15 && !use_native {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "preset `{}` requires --backend native (ExecuTorch only supports glimmer15)",
                        preset.spec().slug
                    ),
                )
                .into());
            }
            let gpus = GpuInfo::detect_all()?;
            if use_native && !args.skip_driver_check {
                validate_native_gpu_and_driver(&gpus, &[0])
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Unsupported, e))?;
            }
            let arch = if args.arch.eq_ignore_ascii_case("auto") {
                Arch::from_compute_cap(gpus[0].compute_cap)
            } else {
                Arch::parse(&args.arch)?
            };
            let res = pull_preset(
                &home,
                preset,
                arch,
                args.hf_repo.as_deref(),
                args.vision,
                Some(&worker_dir),
                args.skip_worker,
                args.skip_model,
                args.no_assistant,
                use_native,
            )
            .await?;
            info!("Preset `{}` ready at {}", preset.spec().slug, res.data_path.display());
            info!("Tokenizer ready at {}", res.tokenizer_path.display());
            if preset == ModelPreset::Glimmer15 {
                info!("Worker ready at {}", res.worker_dir.display());
            }
            Ok(())
        }
        Commands::Serve(args) => {
            let inferred_from_path = args
                .data_path
                .as_deref()
                .and_then(infer_preset_from_config);
            let active_preset: Option<ModelPreset> = if let Some(ref p) = args.preset {
                Some(
                    ModelPreset::parse(p)
                        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?,
                )
            } else if let Some(inferred) = inferred_from_path {
                Some(inferred)
            } else if let Some(ref mid) = args.model_id {
                ModelPreset::parse(mid).ok()
            } else if args.data_path.is_some() {
                None
            } else {
                Some(ModelPreset::Glimmer15)
            };
            let resolved_model_id = args
                .model_id
                .clone()
                .or_else(|| active_preset.map(|p| p.spec().model_id.to_string()))
                .unwrap_or_else(|| "glimmer_1_5".to_string());
            let expected_layers = match active_preset {
                Some(ModelPreset::Glimmer15) => Some(52),
                _ => None,
            };

            let gpus = GpuInfo::detect_all()?;
            let gpu = gpus[0].clone();
            let split = resolve_gpu_split_for(&args.gpu_split, &gpus, expected_layers)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
            let arch = resolve_arch(&args.arch, &gpu)?;
            let eff_vram_for_ctx = if split.devices.len() > 1 {
                split.effective_vram_mib
            } else {
                gpu.vram_total_mib
            };
            let eff_gpu_for_tier = GpuInfo {
                vram_total_mib: eff_vram_for_ctx,
                ..gpu.clone()
            };
            let tier = resolve_tier(&args.tier, &eff_gpu_for_tier)?;
            let home = args.home.unwrap_or_else(default_home);
            let mut worker_dir = resolve_worker_dir(args.worker_dir.as_deref(), &home);

            let resolved_engine_lib = smiddy::native_engine::resolve_engine_lib(
                args.engine_lib.as_deref(),
                &worker_dir,
            );
            let use_native = if active_preset.is_some_and(|p| p != ModelPreset::Glimmer15)
                && args.backend.eq_ignore_ascii_case("auto")
            {
                true
            } else {
                resolve_use_native(&args.backend, resolved_engine_lib.is_file())?
            };
            if let Some(preset) = active_preset {
                if preset != ModelPreset::Glimmer15 && !use_native {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!(
                            "preset `{}` requires --backend native (ExecuTorch only supports glimmer15)",
                            preset.spec().slug
                        ),
                    )
                    .into());
                }
            }
            if use_native && !args.skip_driver_check {
                validate_native_gpu_and_driver(&gpus, &split.devices)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Unsupported, e))?;
            }
            let default_preset = active_preset.unwrap_or(ModelPreset::Glimmer15);
            let (preset_data_path, preset_tok_path, preset_asst_dir) =
                preset_paths(&home, default_preset, arch, args.vision, use_native);
            let model_dir = home
                .join("models")
                .join(pull_subdir_for_backend(arch, args.vision, use_native));
            let mut model_path = args.model.unwrap_or_else(|| model_dir.join("model.pte"));
            let custom_data_path = args.data_path.is_some();
            let mut data_path = args.data_path.unwrap_or_else(|| {
                if use_native || default_preset != ModelPreset::Glimmer15 {
                    return preset_data_path.clone();
                }
                let parent = model_path.parent().unwrap_or(model_dir.as_path());
                parent.join("aoti_cuda_blob.ptd")
            });
            let mut tokenizer_path = resolve_tokenizer_path(
                args.tokenizer,
                &data_path,
                preset_tok_path,
            );
            let mut pos_embed_path = data_path
                .parent()
                .map(|p| p.join("pos_embed.bin"))
                .filter(|p| p.is_file())
                .or_else(|| model_path.parent().map(|p| p.join("pos_embed.bin")));
            let find_vision_safetensors = |dp: &Path| -> Option<PathBuf> {
                if dp.is_dir() {
                    let v = dp.join("vision.safetensors");
                    if v.is_file() {
                        return Some(v);
                    }
                }
                dp.parent()
                    .map(|p| p.join("vision.safetensors"))
                    .filter(|p| p.is_file())
            };
            let mut resolved_vision_path = if use_native && (args.vision || args.vision_path.is_some()) {
                args.vision_path
                    .clone()
                    .or_else(|| find_vision_safetensors(&data_path))
            } else {
                None
            };

            let need_pos_embed = args.vision
                && resolved_vision_path.is_none()
                && !pos_embed_path.as_ref().is_some_and(|p| p.is_file());
            let need_model = if use_native {
                let have_weights = data_path.is_file() || is_hf_model_dir(&data_path);
                !have_weights || (args.vision && resolved_vision_path.is_none())
            } else {
                !model_path.is_file() || !data_path.is_file() || need_pos_embed
            };
            let need_tok = !tokenizer_path.is_file();
            let need_assistant = !args.no_assistant
                && !custom_data_path
                && active_preset
                    .filter(|&p| p != ModelPreset::Glimmer15)
                    .and_then(|_| preset_asst_dir.as_ref())
                    .is_some_and(|ad| {
                        !(ad.join("config.json").is_file()
                            && ad.join("model.safetensors").is_file())
                    });
            let need_worker = !use_native && !worker_dir.join("muse_glimmer_batching_worker").is_file();

            if !args.no_auto_pull && (need_model || need_tok || need_assistant || need_worker) {
                let pull_target = active_preset.unwrap_or(ModelPreset::Glimmer15);
                info!(
                    "Missing artifacts for `{}` (model={need_model}, tok={need_tok}, assistant={need_assistant}, worker={need_worker}); pulling...",
                    pull_target.spec().slug
                );
                let hf_override = args.hf_repo.as_deref();
                // For safetensors presets, tokenizer.json may live inside the main HF repo (or
                // extra_files), so don't skip the main repo sync when `need_model || need_tok` is
                // true for non-Glimmer presets. For Glimmer15, tokenizer.json comes via extra_files
                // so we can skip the 17 GB weight check when only tokenizer is missing.
                let skip_model_repo = if pull_target != ModelPreset::Glimmer15 {
                    !(need_model || need_tok)
                } else {
                    !need_model
                };
                let res = pull_preset(
                    &home,
                    pull_target,
                    arch,
                    hf_override,
                    args.vision,
                    Some(&worker_dir),
                    !need_worker,
                    skip_model_repo,
                    !need_assistant,
                    use_native,
                )
                .await?;
                if need_model {
                    model_path = res.model_path;
                    data_path = res.data_path;
                    pos_embed_path = res.pos_embed_path.or(pos_embed_path);
                    if use_native && (args.vision || args.vision_path.is_some()) && resolved_vision_path.is_none() {
                        resolved_vision_path = args
                            .vision_path
                            .clone()
                            .or_else(|| find_vision_safetensors(&data_path));
                    }
                }
                if need_tok {
                    tokenizer_path = res.tokenizer_path;
                }
                worker_dir = res.worker_dir;
            }

            let worker_bin = worker_dir.join("muse_glimmer_batching_worker");
            let effective_context_override = args.context.or_else(|| {
                let native_max_pos = read_config_native_max_ctx(&data_path);
                Some(resolve_default_context(
                    default_preset,
                    eff_vram_for_ctx,
                    args.tiered_256k,
                    native_max_pos,
                ))
            });
            let plan = build_launch_plan(PlanOptions {
                gpu: &gpu,
                arch,
                tier,
                context_override: effective_context_override,
                max_sessions: args.concurrency.max(1),
                tiered_256k: args.tiered_256k,
                sam_63: args.sam_63,
                tree_verify_override: args.tree_verify,
                model_path: &model_path,
                data_path: &data_path,
                tokenizer_path: &tokenizer_path,
                worker_dir: &worker_dir,
                pos_embed_path: pos_embed_path.as_deref(),
            });

            info!(
                "Launching {} ({}, {}, {} MiB, ctx={}, chunk={}, tree={}, mlps={}, dma={:?})",
                gpu.name,
                plan.arch.as_str(),
                plan.tier.as_str(),
                gpu.vram_total_mib,
                plan.context,
                plan.prefill_chunk,
                plan.tree_verify,
                plan.host_mapped_mlps,
                plan.dma_slot_mbs
            );

            let worker = if use_native {
                let lib_path = smiddy::native_engine::resolve_engine_lib(
                    args.engine_lib.as_deref(),
                    &worker_dir,
                );
                let max_ctx = plan.context as i32;
                let want_vis = args.vision || args.vision_path.is_some();
                let multi_gpu = split.devices.len() > 1;
                let eff_vram = if multi_gpu { split.effective_vram_mib } else { gpu.vram_total_mib };
                let (kv_dtype, kv_label) = resolve_native_kv_dtype_for_preset(
                    &args.kv_dtype,
                    arch,
                    eff_vram,
                    default_preset,
                )?;
                let auto_offload = if is_generic_hf_model(&data_path)
                    || (multi_gpu && split.effective_vram_mib >= 19_500)
                {
                    0
                } else {
                    let base = resolve_native_auto_offload(arch, eff_vram, max_ctx, want_vis, kv_dtype);
                    let has_comp_asst = has_companion_glimmer_assistant(&data_path);
                    let bumped = apply_companion_assistant_offload_bump(base, eff_vram, has_comp_asst);
                    let used_mib = if !multi_gpu && eff_vram < 22_000 {
                        let dev = split.devices.first().copied().unwrap_or(0) as usize;
                        query_primary_gpu_used_mib(dev).unwrap_or(0)
                    } else {
                        0
                    };
                    let extra = extra_offload_for_used_vram(eff_vram, used_mib);
                    if extra > 0 {
                        info!("Primary GPU has {} MiB VRAM in use; bumping auto offload_mlps {} -> {}", used_mib, bumped, (bumped + extra).min(104));
                    }
                    (bumped + extra).min(104)
                };
                let offload = args.offload_mlps.unwrap_or(auto_offload);
                let default_tree = resolve_native_default_tree(arch, eff_vram);
                let req_tree = args.tree_verify.unwrap_or(default_tree);
                let tree_size = if req_tree >= 64 { 64 } else if req_tree >= 32 { 32 } else { 16 };
                let sam_in_tree = true;
                let ple_mode = args.ple_stream.trim().to_ascii_lowercase();
                if !matches!(ple_mode.as_str(), "auto" | "on" | "off") {
                    return Err(format!(
                        "invalid --ple-stream `{}` (expected: auto, on, or off)",
                        args.ple_stream
                    )
                    .into());
                }
                if ple_mode != "auto" || std::env::var_os("SMIDDY_PLE_STREAM").is_none() {
                    std::env::set_var("SMIDDY_PLE_STREAM", &ple_mode);
                }
                if let Some(mb) = args.ple_cache_mb {
                    std::env::set_var("SMIDDY_PLE_CACHE_MB", mb.to_string());
                }
                let use_tidal = !args.no_tidal && (args.tidal || max_ctx > 16_384);
                let vis_pos = if want_vis && resolved_vision_path.is_none() {
                    pos_embed_path.clone().filter(|p| p.is_file())
                } else {
                    None
                };
                info!(
                    "Loading native engine {} (weights={}, vision={}, max_ctx={}, offload_mlps={}, kv={}, kv_ram_mb={}, tidal={}, tree={}, sam={}, pdl=true, gpus={:?}, split={:?})",
                    lib_path.display(),
                    data_path.display(),
                    resolved_vision_path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .or_else(|| vis_pos.as_ref().map(|p| p.display().to_string()))
                        .unwrap_or_else(|| "off".to_string()),
                    max_ctx,
                    offload,
                    kv_label,
                    args.kv_cache_ram_mb,
                    use_tidal,
                    tree_size,
                    sam_in_tree,
                    split.devices,
                    split.layer_counts
                );
                let opts = smiddy::native_engine::NativeEngineOptions {
                    lib_path,
                    ptd_path: data_path.clone(),
                    tokenizer_path: tokenizer_path.clone(),
                    vision_path: resolved_vision_path.clone(),
                    pos_embed_path: vis_pos,
                    vision_keep_on_host: eff_vram < 22_000,
                    max_ctx,
                    offload_mlps: offload,
                    kv_dtype,
                    use_tidal,
                    tidal_topk: 128,
                    tree_size,
                    sam_in_tree,
                    use_pdl: true,
                    kv_cache_ram_mb: args.kv_cache_ram_mb,
                    gpu_devices: split.devices.clone(),
                    gpu_layer_counts: split.layer_counts.clone(),
                };
                let eng = tokio::task::spawn_blocking(move || {
                    smiddy::native_engine::NativeEngine::load(opts)
                })
                .await??;
                WorkerClient::from_native(eng)
            } else {
                WorkerClient::spawn(&worker_bin, &plan.args, &plan.env).await?
            };
            info!(
                "Worker ready (supports_image={}, supports_video={})",
                worker.capabilities().supports_image,
                worker.capabilities().supports_video
            );

            if let Some(repo_dir) = args.sam_repo.as_deref() {
                let texts = collect_sam_repo_texts(repo_dir, 4 * 1024 * 1024);
                match worker.sam_ingest(&texts, true).await {
                    Ok(n) => info!("Repo-SAM indexed {} files ({} tokens) from {}", texts.len(), n, repo_dir.display()),
                    Err(e) => tracing::warn!("Repo-SAM ingest failed for {}: {e}", repo_dir.display()),
                }
            }

            let renderer = ChatRenderer::from_model_or_path(
                &resolved_model_id,
                args.chat_template.as_deref(),
                Some(&tokenizer_path),
            )?;
            let default_sampling = smiddy::server::DefaultSampling::from_model_dir(&data_path);
            info!(
                "Default sampling (when omitted by client): temp={}, top_p={:?}, top_k={:?}, rep_pen={:?}, pres_pen={:?}",
                default_sampling.temperature,
                default_sampling.top_p,
                default_sampling.top_k,
                default_sampling.repetition_penalty,
                default_sampling.presence_penalty
            );
            let parser_format = active_preset
                .map(parser_format_for_preset)
                .unwrap_or_else(|| smiddy::parser::ParserFormat::from_model_id(&resolved_model_id));
            let state = AppState {
                worker: worker.clone(),
                renderer: Arc::new(renderer),
                model_id: resolved_model_id,
                parser_format,
                plan: plan.clone(),
                slots: Arc::new(Semaphore::new(args.concurrency.max(1) as usize)),
                sessions: Arc::new(Mutex::new(SessionTable::new(args.concurrency.max(1) as usize))),
                responses: Arc::new(Mutex::new(smiddy::responses::ResponseStore::new(256))),
                default_sampling,
            };

            let app = build_router(state);
            let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
            let listener = TcpListener::bind(addr).await?;
            info!("smiddy listening on http://{addr}/v1");

            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                    info!("Shutting down smiddy...");
                })
                .await?;
            worker.shutdown().await;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_dtype_auto_and_explicit() {
        assert_eq!(resolve_native_kv_dtype("auto", Arch::Sm120, 32_607).unwrap(), (2, "k8v4"));
        assert_eq!(resolve_native_kv_dtype("auto", Arch::Sm89, 24_576).unwrap(), (2, "k8v4"));
        assert_eq!(resolve_native_kv_dtype("auto", Arch::Sm86, 24_576).unwrap(), (1, "nvfp4"));
        assert_eq!(resolve_native_kv_dtype("auto", Arch::Sm120, 16_303).unwrap(), (1, "nvfp4"));
        assert_eq!(resolve_native_kv_dtype("auto", Arch::Sm86, 12_288).unwrap(), (1, "nvfp4"));
        // High-KV presets (Gemma4 / Qwen3Coder) stay on nvfp4 at 24 GB to avoid overflowing 4090 VRAM at 128K.
        assert_eq!(
            resolve_native_kv_dtype_for_preset("auto", Arch::Sm89, 24_576, ModelPreset::Gemma4).unwrap(),
            (1, "nvfp4")
        );
        assert_eq!(
            resolve_native_kv_dtype_for_preset("auto", Arch::Sm89, 24_576, ModelPreset::Qwen3Coder).unwrap(),
            (1, "nvfp4")
        );
        assert_eq!(
            resolve_native_kv_dtype_for_preset("auto", Arch::Sm120, 32_607, ModelPreset::Gemma4).unwrap(),
            (2, "k8v4")
        );
        assert_eq!(
            resolve_native_kv_dtype_for_preset("auto", Arch::Sm89, 24_576, ModelPreset::Qwen4).unwrap(),
            (2, "k8v4")
        );
        assert_eq!(resolve_native_kv_dtype("nvfp4", Arch::Sm120, 32_607).unwrap(), (1, "nvfp4"));
        assert_eq!(resolve_native_kv_dtype("k8v4", Arch::Sm86, 24_576).unwrap(), (2, "k8v4"));
        assert_eq!(resolve_native_kv_dtype("k8v4", Arch::Sm120, 16_303).unwrap(), (2, "k8v4"));
        assert_eq!(resolve_native_kv_dtype("bf16", Arch::Sm89, 24_576).unwrap(), (0, "bf16"));
        assert!(resolve_native_kv_dtype("int8", Arch::Sm120, 24_576).is_err());
    }

    #[test]
    fn infers_preset_from_config_json() {
        let dir = std::env::temp_dir().join(format!("smiddy_infer_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"gemma4"}"#).unwrap();
        assert_eq!(infer_preset_from_config(&dir), Some(ModelPreset::Gemma4));
        std::fs::write(dir.join("config.json"), r#"{"text_config":{"model_type":"qwen4_moe"}}"#).unwrap();
        assert_eq!(infer_preset_from_config(&dir), Some(ModelPreset::Qwen4));
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3_moe"}"#).unwrap();
        assert_eq!(infer_preset_from_config(&dir), Some(ModelPreset::Qwen3Coder));
        std::fs::write(dir.join("config.json"), r#"{"model_type":"muse_glimmer"}"#).unwrap();
        assert_eq!(infer_preset_from_config(&dir), Some(ModelPreset::Glimmer15));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn info_accepts_optional_preset() {
        let ci = Cli::try_parse_from(["smiddy", "info", "gemma4"]).unwrap();
        match ci.command {
            Some(Commands::Info(a)) => assert_eq!(a.preset.as_deref(), Some("gemma4")),
            _ => panic!("expected info"),
        }
    }

    #[test]
    fn auto_offload_tiers_calibrated() {
        // 24-32 GB VRAM-resident
        assert_eq!(resolve_native_auto_offload(Arch::Sm120, 32_607, 491_520, false, 2), 0);
        assert_eq!(resolve_native_auto_offload(Arch::Sm86, 24_576, 262_144, false, 2), 0);

        // 16 GB Blackwell (Sm120, v38b 2-bit Draft MLPs)
        assert_eq!(resolve_native_auto_offload(Arch::Sm120, 16_303, 16_384, false, 1), 0);
        assert_eq!(resolve_native_auto_offload(Arch::Sm120, 16_303, 65_536, false, 1), 4);
        assert_eq!(resolve_native_auto_offload(Arch::Sm120, 16_303, 131_072, false, 1), 8);
        assert_eq!(resolve_native_auto_offload(Arch::Sm120, 16_303, 262_144, false, 1), 15);
        assert_eq!(resolve_native_auto_offload(Arch::Sm120, 16_303, 262_144, false, 2), 20);
        assert_eq!(resolve_native_auto_offload(Arch::Sm120, 16_303, 65_536, true, 1), 8);

        // 16 GB Ada / Ampere (Sm89 / Sm86, v40b RTX 4080 calibrated)
        assert_eq!(resolve_native_auto_offload(Arch::Sm89, 16_376, 16_384, false, 1), 2);
        assert_eq!(resolve_native_auto_offload(Arch::Sm89, 16_376, 65_536, false, 1), 5);
        assert_eq!(resolve_native_auto_offload(Arch::Sm89, 16_376, 131_072, false, 1), 9);
        assert_eq!(resolve_native_auto_offload(Arch::Sm86, 16_384, 262_144, false, 1), 16);

        // 12 GB Ampere (RTX 3060, v40b calibrated)
        assert_eq!(resolve_native_auto_offload(Arch::Sm86, 12_288, 65_536, false, 1), 60);

        // Desktop VRAM-in-use bump (< 22 GB only)
        assert_eq!(extra_offload_for_used_vram(32_607, 600), 0);
        assert_eq!(extra_offload_for_used_vram(16_303, 0), 0);
        assert_eq!(extra_offload_for_used_vram(16_303, 100), 0);
        assert_eq!(extra_offload_for_used_vram(16_303, 270), 3);
        assert_eq!(extra_offload_for_used_vram(16_303, 500), 5);
        assert_eq!(resolve_native_auto_offload(Arch::Sm86, 12_288, 131_072, false, 1), 62);
        assert_eq!(resolve_native_auto_offload(Arch::Sm86, 12_288, 262_144, false, 1), 66);
        assert_eq!(resolve_native_auto_offload(Arch::Sm86, 12_288, 65_536, true, 1), 64);

        // 10 GB Ampere (RTX 3080 10 GB, v41 calibrated)
        assert_eq!(resolve_native_auto_offload(Arch::Sm86, 10_240, 65_536, false, 1), 74);
        assert_eq!(resolve_native_auto_offload(Arch::Sm86, 10_240, 131_072, false, 1), 76);
        assert_eq!(resolve_native_auto_offload(Arch::Sm86, 10_240, 262_144, false, 1), 80);

        // 4-bit companion DFlash assistant bump (<22 GB GPUs only; Glimmer 1.5 unchanged)
        assert_eq!(apply_companion_assistant_offload_bump(4, 16_303, true), 10);
        assert_eq!(apply_companion_assistant_offload_bump(8, 16_303, true), 14);
        assert_eq!(apply_companion_assistant_offload_bump(0, 32_607, true), 0);
        assert_eq!(apply_companion_assistant_offload_bump(8, 16_303, false), 8);
    }

    #[test]
    fn default_tree_by_arch() {
        assert_eq!(resolve_native_default_tree(Arch::Sm120, 16_303), 32);
        assert_eq!(resolve_native_default_tree(Arch::Sm89, 16_376), 32);
        assert_eq!(resolve_native_default_tree(Arch::Sm86, 24_576), 32);
        assert_eq!(resolve_native_default_tree(Arch::Sm86, 12_288), 16);
    }

    #[test]
    fn resolve_backend_auto_and_explicit() {
        assert_eq!(resolve_use_native("native", false).unwrap(), true);
        assert_eq!(resolve_use_native("executorch", true).unwrap(), false);
        assert_eq!(resolve_use_native("auto", true).unwrap(), true);
        assert_eq!(resolve_use_native("auto", false).unwrap(), cfg!(windows));
        assert!(resolve_use_native("bogus", false).is_err());
    }

    #[test]
    fn resolve_gpu_split_cases() {
        let mk = |name: &str, vram: u64| GpuInfo {
            name: name.into(),
            compute_cap: 8.6,
            vram_total_mib: vram,
            pcie_gen_current: Some(4),
            pcie_width_current: Some(16),
            pcie_gen_max: Some(4),
            pcie_width_max: Some(16),
            driver_version: "595.0".into(),
        };
        // 2x 3060 12 GB => auto-enables PP, effective VRAM 24576 (>=19500 => off=0)
        let two_3060 = vec![mk("RTX 3060", 12_288), mk("RTX 3060", 12_288)];
        let sp = resolve_gpu_split("auto", &two_3060).unwrap();
        assert_eq!(sp.devices, vec![0, 1]);
        assert!(sp.layer_counts.is_empty());
        assert_eq!(sp.effective_vram_mib, 24_576);

        // 2x 3090 24 GB => stays single GPU on auto
        let two_3090 = vec![mk("RTX 3090", 24_576), mk("RTX 3090", 24_576)];
        let sp2 = resolve_gpu_split("auto", &two_3090).unwrap();
        assert_eq!(sp2.devices, vec![0]);
        assert_eq!(sp2.effective_vram_mib, 24_576);

        // Asymmetric 16 GB + 12 GB => auto-enables PP, effective VRAM 28672
        let mixed = vec![mk("RTX 4080", 16_384), mk("RTX 3060", 12_288)];
        let sp3 = resolve_gpu_split("auto", &mixed).unwrap();
        assert_eq!(sp3.devices, vec![0, 1]);
        assert_eq!(sp3.effective_vram_mib, 28_672);

        // 2x 3080 10 GB => auto-enables PP, effective VRAM 20480 (>=19500 => off=0)
        let two_3080 = vec![mk("RTX 3080", 10_240), mk("RTX 3080", 10_240)];
        let sp4 = resolve_gpu_split("auto", &two_3080).unwrap();
        assert_eq!(sp4.devices, vec![0, 1]);
        assert_eq!(sp4.effective_vram_mib, 20_480);

        // Explicit split & validation
        let sp5 = resolve_gpu_split("0:34,1:18", &mixed).unwrap();
        assert_eq!(sp5.devices, vec![0, 1]);
        assert_eq!(sp5.layer_counts, vec![34, 18]);
        assert_eq!(sp5.effective_vram_mib, 28_672);
        assert!(resolve_gpu_split("20,20", &two_3060).is_err());
        assert!(resolve_gpu_split("0:26,2:26", &two_3060).is_err());
        assert_eq!(resolve_gpu_split("single", &two_3060).unwrap().devices, vec![0]);
    }

    #[test]
    fn validate_gpu_and_driver_checks() {
        let mk = |name: &str, cc: f64, drv: &str| GpuInfo {
            name: name.into(),
            compute_cap: cc,
            vram_total_mib: 16_384,
            pcie_gen_current: Some(4),
            pcie_width_current: Some(16),
            pcie_gen_max: Some(4),
            pcie_width_max: Some(16),
            driver_version: drv.into(),
        };
        assert!(validate_native_gpu_and_driver(&[mk("RTX 5080", 12.0, "595.45")], &[0]).is_ok());
        assert!(validate_native_gpu_and_driver(&[mk("RTX 3060", 8.6, "580.12.01")], &[0]).is_ok());
        assert!(validate_native_gpu_and_driver(&[mk("RTX 3060", 8.6, "570.86.10")], &[0]).is_err());
        assert!(validate_native_gpu_and_driver(&[mk("RTX 2080", 7.5, "595.45")], &[0]).is_err());
        assert!(validate_native_gpu_and_driver(&[mk("A100", 8.0, "595.45")], &[0]).is_err());
        assert!(validate_native_gpu_and_driver(&[mk("RTX 4090", 8.9, "")], &[0]).is_ok());
    }

    #[test]
    fn detects_hf_model_dir_and_sidecar_tokenizer() {
        let base = std::env::temp_dir().join(format!("smiddy_hfdir_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        assert!(!is_hf_model_dir(&base));
        std::fs::write(base.join("config.json"), "{}").unwrap();
        std::fs::write(base.join("model.safetensors.index.json"), "{}").unwrap();
        assert!(is_hf_model_dir(&base));
        let fb = PathBuf::from("/fallback/tokenizer.json");
        assert_eq!(resolve_tokenizer_path(None, &base, fb.clone()), fb);
        std::fs::write(base.join("tokenizer.json"), "{}").unwrap();
        assert_eq!(
            resolve_tokenizer_path(None, &base, fb.clone()),
            base.join("tokenizer.json")
        );
        let explicit = PathBuf::from("/explicit/tokenizer.json");
        assert_eq!(
            resolve_tokenizer_path(Some(explicit.clone()), &base, fb),
            explicit
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn cli_parses_presets_run_alias_models_and_legacy_flags() {
        let c1 = Cli::try_parse_from(["smiddy", "serve", "qwen4"]).unwrap();
        match c1.command {
            Some(Commands::Serve(a)) => assert_eq!(a.preset.as_deref(), Some("qwen4")),
            _ => panic!("expected serve"),
        }
        let c2 = Cli::try_parse_from(["smiddy", "run", "gemma4", "--port", "8081"]).unwrap();
        match c2.command {
            Some(Commands::Serve(a)) => {
                assert_eq!(a.preset.as_deref(), Some("gemma4"));
                assert_eq!(a.port, 8081);
                assert_eq!(a.ple_stream, "auto");
                assert_eq!(a.ple_cache_mb, None);
            }
            _ => panic!("expected serve via run alias"),
        }
        let c_ple = Cli::try_parse_from([
            "smiddy", "serve", "qwen4", "--ple-stream", "on", "--ple-cache-mb", "256",
        ])
        .unwrap();
        match c_ple.command {
            Some(Commands::Serve(a)) => {
                assert_eq!(a.ple_stream, "on");
                assert_eq!(a.ple_cache_mb, Some(256));
            }
            _ => panic!("expected serve"),
        }
        assert!(!matches!("invalid", "auto" | "on" | "off"));
        let c3 = Cli::try_parse_from(["smiddy", "pull", "qwen3-coder", "--no-assistant"]).unwrap();
        match c3.command {
            Some(Commands::Pull(a)) => {
                assert_eq!(a.preset.as_deref(), Some("qwen3-coder"));
                assert!(a.no_assistant);
            }
            _ => panic!("expected pull"),
        }
        let c4 = Cli::try_parse_from(["smiddy", "models"]).unwrap();
        assert!(matches!(c4.command, Some(Commands::Models(_))));
        let cu1 = Cli::try_parse_from(["smiddy", "update"]).unwrap();
        match cu1.command {
            Some(Commands::Update(a)) => {
                assert!(!a.check);
                assert!(!a.force);
                assert!(a.version.is_none());
                assert!(a.install_dir.is_none());
                assert_eq!(a.repo, DEFAULT_GH_REPO);
            }
            _ => panic!("expected update"),
        }
        let cu2 = Cli::try_parse_from(["smiddy", "update", "--check"]).unwrap();
        match cu2.command {
            Some(Commands::Update(a)) => assert!(a.check),
            _ => panic!("expected update --check"),
        }
        let cu3 = Cli::try_parse_from([
            "smiddy",
            "update",
            "--version",
            "3.2.0",
            "--force",
            "--install-dir",
            "/tmp/bin",
        ])
        .unwrap();
        match cu3.command {
            Some(Commands::Update(a)) => {
                assert_eq!(a.version.as_deref(), Some("3.2.0"));
                assert!(a.force);
                assert_eq!(a.install_dir, Some(PathBuf::from("/tmp/bin")));
            }
            _ => panic!("expected update with flags"),
        }
        let c5 = Cli::try_parse_from([
            "smiddy",
            "serve",
            "--data-path",
            "/tmp/m",
            "--model-id",
            "custom-id",
            "--no-auto-pull",
        ])
        .unwrap();
        match c5.command {
            Some(Commands::Serve(a)) => {
                assert!(a.preset.is_none());
                assert_eq!(a.model_id.as_deref(), Some("custom-id"));
                assert!(a.no_auto_pull);
            }
            _ => panic!("expected legacy serve"),
        }
    }

    #[test]
    fn resolve_gpu_split_allows_non_52_layer_models_when_unspecified() {
        let mk = |name: &str, vram: u64| GpuInfo {
            name: name.into(),
            compute_cap: 8.6,
            vram_total_mib: vram,
            pcie_gen_current: Some(4),
            pcie_width_current: Some(16),
            pcie_gen_max: Some(4),
            pcie_width_max: Some(16),
            driver_version: "595.0".into(),
        };
        let gpus = vec![mk("RTX 3060", 12_288), mk("RTX 3060", 12_288)];
        let sp = resolve_gpu_split_for("20,20", &gpus, None).unwrap();
        assert_eq!(sp.layer_counts, vec![20, 20]);
        assert!(resolve_gpu_split_for("20,20", &gpus, Some(52)).is_err());
    }

    #[test]
    fn model_aware_default_context_cases() {
        // Glimmer 1.5 & Qwen4: 256K on >=14 GB, 128K on 12 GB (or 256K with tiered_256k).
        for preset in [ModelPreset::Glimmer15, ModelPreset::Qwen4] {
            assert_eq!(resolve_default_context(preset, 12_288, false, None), 131_072);
            assert_eq!(resolve_default_context(preset, 12_288, true, None), 262_144);
            assert_eq!(resolve_default_context(preset, 16_303, false, Some(1_048_576)), 262_144);
            assert_eq!(resolve_default_context(preset, 24_576, false, None), 262_144);
            assert_eq!(resolve_default_context(preset, 32_607, false, None), 262_144);
        }

        // Gemma-4 & Qwen3-Coder: VRAM-scaled to keep KV cache balanced on 16-32 GB cards.
        for preset in [ModelPreset::Gemma4, ModelPreset::Qwen3Coder] {
            assert_eq!(resolve_default_context(preset, 12_288, false, Some(262_144)), 32_768);
            assert_eq!(resolve_default_context(preset, 16_303, false, Some(262_144)), 65_536);
            assert_eq!(resolve_default_context(preset, 24_576, false, Some(262_144)), 131_072);
            assert_eq!(resolve_default_context(preset, 32_607, false, Some(262_144)), 262_144);
        }

        // DefaultSampling reads generation_config.json and honors explicit temperature=0.0 override.
        let sbase = std::env::temp_dir().join(format!("smiddy_samp_cfg_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&sbase);
        std::fs::create_dir_all(&sbase).unwrap();
        std::fs::write(
            sbase.join("generation_config.json"),
            r#"{"do_sample": true, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05}"#,
        )
        .unwrap();
        let ds = smiddy::server::DefaultSampling::from_model_dir(&sbase);
        assert_eq!(ds.temperature, 0.7);
        assert_eq!(ds.top_p, Some(0.8));
        assert_eq!(ds.top_k, Some(20));
        assert_eq!(ds.repetition_penalty, Some(1.05));
        assert_eq!(ds.resolve(None, None, None, None, None), (0.7, Some(0.8), Some(20), Some(1.05), None));
        assert_eq!(ds.resolve(None, None, None, Some(1.1), None), (0.7, Some(0.8), Some(20), Some(1.1), None));
        assert_eq!(ds.resolve(Some(0.0), None, None, None, None), (0.0, None, None, None, None));
        let _ = std::fs::remove_dir_all(&sbase);

        // Explicit native_max_pos clamps lower; rope_scaling skips clamp in config reader.
        assert_eq!(resolve_default_context(ModelPreset::Glimmer15, 32_607, false, Some(131_072)), 131_072);

        let base = std::env::temp_dir().join(format!("smiddy_ctx_cfg_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(
            base.join("config.json"),
            r#"{"text_config": {"max_position_embeddings": 40960, "rope_scaling": null}}"#,
        )
        .unwrap();
        assert_eq!(read_config_native_max_ctx(&base), Some(40_960));
        std::fs::write(
            base.join("config.json"),
            r#"{"max_position_embeddings": 40960, "rope_scaling": {"type": "yarn", "factor": 4.0}}"#,
        )
        .unwrap();
        assert_eq!(read_config_native_max_ctx(&base), None);
        let _ = std::fs::remove_dir_all(&base);
    }
}
