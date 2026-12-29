use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum HwError {
    #[error("failed to execute nvidia-smi: {0}")]
    NvidiaSmiExec(#[from] std::io::Error),
    #[error("nvidia-smi returned no GPU info: {0}")]
    NvidiaSmiParse(String),
    #[error("unknown architecture '{0}' (expected auto|sm120|sm89|sm86)")]
    UnknownArch(String),
    #[error("unknown tier '{0}' (expected auto|24gb|16gb|12gb)")]
    UnknownTier(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Arch {
    Sm120,
    Sm89,
    Sm86,
}

impl Arch {
    pub fn as_str(self) -> &'static str {
        match self {
            Arch::Sm120 => "sm120",
            Arch::Sm89 => "sm89",
            Arch::Sm86 => "sm86",
        }
    }

    pub fn from_compute_cap(cc: f64) -> Self {
        if cc >= 10.0 {
            Arch::Sm120
        } else if cc >= 8.9 {
            Arch::Sm89
        } else {
            Arch::Sm86
        }
    }

    pub fn parse(s: &str) -> Result<Self, HwError> {
        match s.to_ascii_lowercase().as_str() {
            "sm120" | "sm_120" => Ok(Arch::Sm120),
            "sm89" | "sm_89" => Ok(Arch::Sm89),
            "sm86" | "sm_86" => Ok(Arch::Sm86),
            _ => Err(HwError::UnknownArch(s.to_string())),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    Vram24Gb,
    Vram16Gb,
    Vram12Gb,
}

impl Tier {
    pub fn as_str(self) -> &'static str {
        match self {
            Tier::Vram24Gb => "24gb",
            Tier::Vram16Gb => "16gb",
            Tier::Vram12Gb => "12gb",
        }
    }

    pub fn from_vram_mib(vram_mib: u64) -> Self {
        if vram_mib >= 20000 {
            Tier::Vram24Gb
        } else if vram_mib >= 14000 {
            Tier::Vram16Gb
        } else {
            Tier::Vram12Gb
        }
    }

    pub fn parse(s: &str) -> Result<Self, HwError> {
        match s.to_ascii_lowercase().as_str() {
            "24gb" | "32gb" => Ok(Tier::Vram24Gb),
            "16gb" => Ok(Tier::Vram16Gb),
            "12gb" => Ok(Tier::Vram12Gb),
            _ => Err(HwError::UnknownTier(s.to_string())),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub compute_cap: f64,
    pub vram_total_mib: u64,
    pub pcie_gen_current: Option<u32>,
    pub pcie_width_current: Option<u32>,
    pub pcie_gen_max: Option<u32>,
    pub pcie_width_max: Option<u32>,
    pub driver_version: String,
}

impl GpuInfo {
    pub fn detect() -> Result<Self, HwError> {
        let mut all = Self::detect_all()?;
        Ok(all.remove(0))
    }

    pub fn detect_all() -> Result<Vec<Self>, HwError> {
        let args = [
            "--query-gpu=name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,driver_version",
            "--format=csv,noheader,nounits",
        ];
        let out = match Command::new("nvidia-smi").args(args).output() {
            Ok(o) => o,
            #[cfg(windows)]
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                Command::new(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe")
                    .args(args)
                    .output()?
            }
            Err(e) => return Err(e.into()),
        };
        if !out.status.success() {
            return Err(HwError::NvidiaSmiParse(
                String::from_utf8_lossy(&out.stderr).trim().to_string(),
            ));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let vis = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        Self::parse_csv_all_filtered(&stdout, vis.as_deref())
    }

    pub fn parse_csv_all_filtered(
        stdout: &str,
        cuda_visible_devices: Option<&str>,
    ) -> Result<Vec<Self>, HwError> {
        let mut all = Vec::new();
        for line in stdout.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                all.push(Self::parse_csv_line(trimmed)?);
            }
        }
        if all.is_empty() {
            return Err(HwError::NvidiaSmiParse("empty output".into()));
        }
        if let Some(vis) = cuda_visible_devices {
            let v = vis.trim();
            if !v.is_empty() && !v.eq_ignore_ascii_case("all") {
                if v == "-1" || v.eq_ignore_ascii_case("none") {
                    return Err(HwError::NvidiaSmiParse(
                        "CUDA_VISIBLE_DEVICES hides all GPUs".into(),
                    ));
                }
                let idxs: Result<Vec<usize>, _> = v
                    .split(',')
                    .map(|s| s.trim().parse::<usize>())
                    .collect();
                if let Ok(idxs) = idxs {
                    let filtered: Vec<GpuInfo> = idxs
                        .into_iter()
                        .filter_map(|i| all.get(i).cloned())
                        .collect();
                    if !filtered.is_empty() {
                        return Ok(filtered);
                    }
                }
            }
        }
        Ok(all)
    }

    pub fn parse_csv_line(stdout: &str) -> Result<Self, HwError> {
        let line = stdout
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .ok_or_else(|| HwError::NvidiaSmiParse("empty output".into()))?;
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() < 3 {
            return Err(HwError::NvidiaSmiParse(line.to_string()));
        }
        let name = parts[0].to_string();
        let compute_cap = parts[1]
            .parse::<f64>()
            .map_err(|e| HwError::NvidiaSmiParse(format!("compute_cap '{0}': {e}", parts[1])))?;
        let vram_total_mib = parts[2]
            .parse::<f64>()
            .map(|v| v.round() as u64)
            .map_err(|e| HwError::NvidiaSmiParse(format!("memory.total '{0}': {e}", parts[2])))?;
        let opt_u32 = |idx: usize| -> Option<u32> { parts.get(idx).and_then(|s| s.parse::<u32>().ok()) };
        let driver_version = parts.get(7).copied().unwrap_or("").to_string();
        Ok(Self {
            name,
            compute_cap,
            vram_total_mib,
            pcie_gen_current: opt_u32(3),
            pcie_width_current: opt_u32(4),
            pcie_gen_max: opt_u32(5),
            pcie_width_max: opt_u32(6),
            driver_version,
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerLaunchPlan {
    pub arch: Arch,
    pub tier: Tier,
    pub context: u32,
    pub max_sessions: u32,
    pub prefill_chunk: u32,
    pub tree_verify: u32,
    pub tree_max_frontier: u32,
    pub host_mapped_mlps: usize,
    pub dma_slot_mbs: Option<String>,
    pub vram_cap_mb: Option<u32>,
    pub tiered_256k: bool,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
}

/// 18 interleaved MLPs for Blackwell (sm_120) 16 GB balanced-256k (matches serve_local_5080.sh).
const HM_16GB_SM120_18: &str = "layers.0.mlp.,layers.3.mlp.,layers.6.mlp.,layers.9.mlp.,layers.12.mlp.,layers.15.mlp.,layers.18.mlp.,layers.21.mlp.,layers.24.mlp.,layers.27.mlp.,layers.30.mlp.,layers.33.mlp.,layers.36.mlp.,layers.39.mlp.,layers.42.mlp.,layers.45.mlp.,layers.48.mlp.,layers.51.mlp.";

/// 14 interleaved MLPs for Ada/Ampere (sm_89/sm_86) 16 GB balanced-256k (matches serve_local_5080.sh).
const HM_16GB_SM89_14: &str = "layers.0.mlp.,layers.4.mlp.,layers.8.mlp.,layers.12.mlp.,layers.16.mlp.,layers.20.mlp.,layers.24.mlp.,layers.28.mlp.,layers.32.mlp.,layers.36.mlp.,layers.40.mlp.,layers.44.mlp.,layers.48.mlp.,layers.51.mlp.";

/// 40 interleaved MLPs for Blackwell (sm_120) 12 GB balanced-128k (matches serve_local_12gb.sh).
const HM_12GB_SM120_40: &str = "layers.0.mlp.,layers.1.mlp.,layers.3.mlp.,layers.4.mlp.,layers.5.mlp.,layers.7.mlp.,layers.8.mlp.,layers.9.mlp.,layers.10.mlp.,layers.12.mlp.,layers.13.mlp.,layers.14.mlp.,layers.16.mlp.,layers.17.mlp.,layers.18.mlp.,layers.20.mlp.,layers.21.mlp.,layers.22.mlp.,layers.24.mlp.,layers.25.mlp.,layers.26.mlp.,layers.27.mlp.,layers.29.mlp.,layers.30.mlp.,layers.31.mlp.,layers.33.mlp.,layers.34.mlp.,layers.35.mlp.,layers.37.mlp.,layers.38.mlp.,layers.39.mlp.,layers.41.mlp.,layers.42.mlp.,layers.43.mlp.,layers.44.mlp.,layers.46.mlp.,layers.47.mlp.,layers.48.mlp.,layers.50.mlp.,layers.51.mlp.";

/// 42 interleaved MLPs for Blackwell (sm_120) 12 GB deep-256k (matches serve_local_12gb.sh).
const HM_12GB_SM120_42: &str = "layers.0.mlp.,layers.1.mlp.,layers.2.mlp.,layers.4.mlp.,layers.5.mlp.,layers.6.mlp.,layers.7.mlp.,layers.9.mlp.,layers.10.mlp.,layers.11.mlp.,layers.12.mlp.,layers.14.mlp.,layers.15.mlp.,layers.16.mlp.,layers.17.mlp.,layers.19.mlp.,layers.20.mlp.,layers.21.mlp.,layers.22.mlp.,layers.24.mlp.,layers.25.mlp.,layers.26.mlp.,layers.27.mlp.,layers.29.mlp.,layers.30.mlp.,layers.31.mlp.,layers.32.mlp.,layers.34.mlp.,layers.35.mlp.,layers.36.mlp.,layers.37.mlp.,layers.39.mlp.,layers.40.mlp.,layers.41.mlp.,layers.42.mlp.,layers.44.mlp.,layers.45.mlp.,layers.46.mlp.,layers.47.mlp.,layers.49.mlp.,layers.50.mlp.,layers.51.mlp.";

/// 36 interleaved MLPs for Ada/Ampere (sm_89/sm_86) 12 GB balanced-128k (matches serve_local_12gb.sh).
const HM_12GB_SM86_36: &str = "layers.0.mlp.,layers.1.mlp.,layers.3.mlp.,layers.4.mlp.,layers.6.mlp.,layers.7.mlp.,layers.9.mlp.,layers.10.mlp.,layers.12.mlp.,layers.13.mlp.,layers.15.mlp.,layers.16.mlp.,layers.17.mlp.,layers.19.mlp.,layers.20.mlp.,layers.22.mlp.,layers.23.mlp.,layers.25.mlp.,layers.26.mlp.,layers.28.mlp.,layers.29.mlp.,layers.31.mlp.,layers.32.mlp.,layers.34.mlp.,layers.35.mlp.,layers.36.mlp.,layers.38.mlp.,layers.39.mlp.,layers.41.mlp.,layers.42.mlp.,layers.44.mlp.,layers.45.mlp.,layers.47.mlp.,layers.48.mlp.,layers.50.mlp.,layers.51.mlp.";

/// 37 interleaved MLPs for Ada/Ampere (sm_89/sm_86) 12 GB deep-256k (matches serve_local_12gb.sh).
const HM_12GB_SM86_37: &str = "layers.0.mlp.,layers.1.mlp.,layers.3.mlp.,layers.4.mlp.,layers.6.mlp.,layers.7.mlp.,layers.8.mlp.,layers.10.mlp.,layers.11.mlp.,layers.12.mlp.,layers.14.mlp.,layers.15.mlp.,layers.17.mlp.,layers.18.mlp.,layers.19.mlp.,layers.21.mlp.,layers.22.mlp.,layers.23.mlp.,layers.25.mlp.,layers.26.mlp.,layers.28.mlp.,layers.29.mlp.,layers.30.mlp.,layers.32.mlp.,layers.33.mlp.,layers.34.mlp.,layers.36.mlp.,layers.37.mlp.,layers.39.mlp.,layers.40.mlp.,layers.41.mlp.,layers.43.mlp.,layers.44.mlp.,layers.45.mlp.,layers.47.mlp.,layers.48.mlp.,layers.50.mlp.,layers.51.mlp.";

pub struct PlanOptions<'a> {
    pub gpu: &'a GpuInfo,
    pub arch: Arch,
    pub tier: Tier,
    pub context_override: Option<u32>,
    pub max_sessions: u32,
    pub tiered_256k: bool,
    pub sam_63: bool,
    pub tree_verify_override: Option<u32>,
    pub model_path: &'a Path,
    pub data_path: &'a Path,
    pub tokenizer_path: &'a Path,
    pub worker_dir: &'a Path,
    pub pos_embed_path: Option<&'a Path>,
}

fn count_patterns(p: &str) -> usize {
    p.split(',').filter(|s| !s.is_empty()).count()
}

pub fn build_launch_plan(opts: PlanOptions<'_>) -> WorkerLaunchPlan {
    let mut env = BTreeMap::new();
    env.insert("GLIBC_TUNABLES".into(), "glibc.rtld.execstack=2".into());
    env.insert("MALLOC_ARENA_MAX".into(), "2".into());
    env.insert("MUSE_OPT_COALESCE_TEXT".into(), "1".into());
    env.insert("MUSE_OPT_CPU_DRAFT_SAMPLE".into(), "1".into());
    env.insert("MUSE_OPT_DRAFT_GRAPH_32".into(), "1".into());
    env.insert("MUSE_OPT_GRAPH_VERIFIER".into(), "1".into());
    env.insert("MUSE_OPT_PINNED_IO".into(), "1".into());
    env.insert("MUSE_OPT_ASYNC_GRAPH_EXEC".into(), "1".into());
    env.insert("MUSE_OPT_INPLACE_REWIND".into(), "1".into());
    env.insert("MUSE_OPT_PROMPT_LOOKUP".into(), "1".into());
    env.insert("MUSE_OPT_LOOKUP_PROPOSALS".into(), "15".into());
    env.insert("MUSE_OPT_KV_MAX_COLUMNS".into(), "2".into());
    env.insert("MUSE_OPT_KV_SINGLE_COL".into(), "1".into());
    env.insert("MUSE_OPT_KV_SINGLE_COL_PAD".into(), "1".into());
    env.insert("MUSE_OPT_MEMPOOL_RELEASE_MB".into(), "128".into());

    // Build LD_LIBRARY_PATH with worker dir + common CUDA 13 lib directories.
    let mut ld_parts = vec![opts.worker_dir.to_string_lossy().to_string()];
    for d in [
        "/usr/local/cuda-13.2/lib64",
        "/usr/local/cuda-13.0/lib64",
        "/usr/local/cuda/lib64",
    ] {
        if Path::new(d).is_dir() {
            ld_parts.push(d.to_string());
        }
    }
    if let Ok(existing) = std::env::var("LD_LIBRARY_PATH") {
        if !existing.is_empty() {
            ld_parts.push(existing);
        }
    }
    env.insert("LD_LIBRARY_PATH".into(), ld_parts.join(":"));

    let sam_max_proposals = if opts.sam_63 { 63 } else { 31 };
    let tree_verify = opts.tree_verify_override.unwrap_or(32);
    let tree_max_frontier = if tree_verify == 32 { 65536 } else { 0 };

    env.insert("MUSE_OPT_TREE_VERIFY".into(), tree_verify.to_string());
    env.insert("MUSE_OPT_TREE_TEMP".into(), "1.0".into());
    env.insert("MUSE_OPT_TREE_MAX_FRONTIER".into(), tree_max_frontier.to_string());
    if tree_verify > 1 {
        env.insert("MUSE_OPT_SAM_IN_TREE".into(), "1".into());
        env.insert("MUSE_OPT_SAM_DECODING".into(), "0".into());
        env.insert("MUSE_OPT_SAM_TREE_BRANCH".into(), "15".into());
    } else {
        env.insert("MUSE_OPT_SAM_IN_TREE".into(), "0".into());
        env.insert("MUSE_OPT_SAM_DECODING".into(), "1".into());
    }
    env.insert("MUSE_OPT_SAM_SHARED_POOL".into(), "1".into());
    env.insert("MUSE_OPT_SAM_MIN_MATCH".into(), "6".into());
    env.insert("MUSE_OPT_SAM_PREEMPT_LEN".into(), "6".into());
    env.insert("MUSE_OPT_SAM_MAX_PROPOSALS".into(), sam_max_proposals.to_string());

    let dma_so = opts.worker_dir.join("libmuse_dma_stage.so");
    let (context, prefill_chunk, host_mapped_mlps, dma_slot_mbs, vram_cap_mb) = match opts.tier {
        Tier::Vram24Gb => {
            let chunk = if opts.gpu.vram_total_mib >= 28000 { 4096 } else { 2048 };
            let ctx = opts.context_override.unwrap_or(262144);
            (ctx, chunk, 0, None, None)
        }
        Tier::Vram16Gb => {
            let (hm, slots) = match opts.arch {
                Arch::Sm120 => (HM_16GB_SM120_18, "144,144"),
                Arch::Sm89 | Arch::Sm86 => (HM_16GB_SM89_14, "134,134"),
            };
            let ctx = opts.context_override.unwrap_or(262144);
            env.insert("LD_PRELOAD".into(), dma_so.to_string_lossy().to_string());
            env.insert("MUSE_OPT_DMA_STAGE".into(), "1".into());
            env.insert("MUSE_OPT_DMA_STAGE_PREFETCH".into(), "1".into());
            env.insert("MUSE_OPT_DMA_STAGE_GRAPH".into(), "1".into());
            env.insert("MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH".into(), "1".into());
            env.insert("MUSE_OPT_DMA_STAGE_EARLY_FORK".into(), "1".into());
            env.insert("MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH".into(), "1".into());
            env.insert("MUSE_OPT_DMA_STAGE_SLOT_MB".into(), "144".into());
            env.insert("MUSE_OPT_DMA_STAGE_SLOT_MBS".into(), slots.into());
            env.insert("MUSE_OPT_DMA_STAGE_RING_SLOTS".into(), "2".into());
            env.insert("MUSE_OPT_HOST_MAPPED_PATTERNS".into(), hm.into());
            env.insert("MUSE_OPT_HOST_MAPPED_MIN_MB".into(), "1.0".into());
            env.insert("MUSE_OPT_MANAGED_PATTERNS".into(), "embed_tokens".into());
            env.insert("MUSE_OPT_MANAGED_HOST_PREFERRED".into(), "1".into());
            env.insert("MUSE_OPT_KEEP_VRAM_PATTERNS".into(), "draft.,lm_head".into());
            env.insert("MUSE_OPT_KV_VRAM_BUDGET_MB".into(), "256".into());
            env.insert("MUSE_OPT_KV_GROW_STEP_MB".into(), "128".into());
            env.insert("MUSE_OPT_ALLOC_MANAGED_FALLBACK".into(), "1".into());
            env.insert("MUSE_OPT_KV_MANAGED_FALLBACK".into(), "1".into());
            (ctx, 512, count_patterns(hm), Some(slots.to_string()), None)
        }
        Tier::Vram12Gb => {
            let (hm, slots, default_ctx) = match (opts.arch, opts.tiered_256k) {
                (Arch::Sm120, true) => (HM_12GB_SM120_42, "144,72", 262144),
                (Arch::Sm120, false) => (HM_12GB_SM120_40, "144,72", 131072),
                (Arch::Sm89 | Arch::Sm86, true) => (HM_12GB_SM86_37, "134,68", 262144),
                (Arch::Sm89 | Arch::Sm86, false) => (HM_12GB_SM86_36, "134,68", 131072),
            };
            let ctx = opts.context_override.unwrap_or(default_ctx);
            env.insert("LD_PRELOAD".into(), dma_so.to_string_lossy().to_string());
            env.insert("MUSE_OPT_DMA_STAGE".into(), "1".into());
            env.insert("MUSE_OPT_DMA_STAGE_PREFETCH".into(), "1".into());
            env.insert("MUSE_OPT_DMA_STAGE_GRAPH".into(), "1".into());
            env.insert("MUSE_OPT_DMA_STAGE_GRAPH_PREFETCH".into(), "1".into());
            env.insert("MUSE_OPT_DMA_STAGE_EARLY_FORK".into(), "1".into());
            env.insert("MUSE_OPT_DMA_STAGE_DRAFT_PREFETCH".into(), "1".into());
            env.insert("MUSE_OPT_DMA_STAGE_SLOT_MB".into(), "144".into());
            env.insert("MUSE_OPT_DMA_STAGE_SLOT_MBS".into(), slots.into());
            env.insert("MUSE_OPT_DMA_STAGE_RING_SLOTS".into(), "2".into());
            env.insert("MUSE_OPT_HOST_MAPPED_PATTERNS".into(), hm.into());
            env.insert("MUSE_OPT_HOST_MAPPED_MIN_MB".into(), "1.0".into());
            env.insert("MUSE_OPT_MANAGED_PATTERNS".into(), "embed_tokens".into());
            env.insert("MUSE_OPT_MANAGED_HOST_PREFERRED".into(), "1".into());
            env.insert("MUSE_OPT_KEEP_VRAM_PATTERNS".into(), "draft.,lm_head".into());
            env.insert("MUSE_OPT_VRAM_RESERVE_MB".into(), "0".into());
            env.insert("MUSE_OPT_VRAM_CAP_MB".into(), "9600".into());
            env.insert("MUSE_OPT_KV_VRAM_BUDGET_MB".into(), "256".into());
            env.insert("MUSE_OPT_KV_GROW_STEP_MB".into(), "128".into());
            env.insert("MUSE_OPT_ALLOC_MANAGED_FALLBACK".into(), "1".into());
            env.insert("MUSE_OPT_KV_MANAGED_FALLBACK".into(), "1".into());
            if opts.tiered_256k {
                env.insert("MUSE_OPT_KV_HOST_LAYERS".into(), "7,11,15,23,27,31,39,43,47,51".into());
                env.insert("MUSE_OPT_KV_ANCHOR_LAYERS".into(), "3,19,35".into());
                env.insert("MUSE_OPT_KV_HOST_MIN_ROWS".into(), "65536".into());
            }
            (ctx, 512, count_patterns(hm), Some(slots.to_string()), Some(9600))
        }
    };

    env.insert("MUSE_OPT_MAX_PREFILL_CHUNK".into(), prefill_chunk.to_string());
    env.insert("MUSE_OPT_MAX_DRAFT_CHUNK".into(), prefill_chunk.to_string());

    let mut args = vec![
        format!("--pte={}", opts.model_path.display()),
        format!("--data_path={}", opts.data_path.display()),
        format!("--tokenizer={}", opts.tokenizer_path.display()),
        "--backend=cuda".into(),
        "--dflash".into(),
        "--dflash_n_draft=15".into(),
        format!("--max_session_tokens={}", context),
        format!("--max_sessions={}", opts.max_sessions),
        format!("--max_decode_sequences={}", opts.max_sessions),
        format!("--max_inflight_requests={}", opts.max_sessions),
        "--prefix_cache_entries=0".into(),
        "--max_vision_patches=4096".into(),
    ];
    if let Some(pe) = opts.pos_embed_path {
        if pe.is_file() {
            args.push(format!("--pos_embed_path={}", pe.display()));
        }
    }

    WorkerLaunchPlan {
        arch: opts.arch,
        tier: opts.tier,
        context,
        max_sessions: opts.max_sessions,
        prefill_chunk,
        tree_verify,
        tree_max_frontier,
        host_mapped_mlps,
        dma_slot_mbs,
        vram_cap_mb,
        tiered_256k: opts.tiered_256k,
        args,
        env,
    }
}

pub fn default_home() -> PathBuf {
    if let Ok(v) = std::env::var("SMIDDY_HOME").or_else(|_| std::env::var("GLIMMER_OPT_HOME")) {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join("smiddy")
}

pub fn resolve_worker_dir(explicit: Option<&Path>, home: &Path) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            for cand in [parent.to_path_buf(), parent.join("workers")] {
                if cand.join("muse_glimmer_batching_worker").is_file() {
                    return cand;
                }
            }
        }
    }
    home.join("workers")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_gpu(name: &str, cc: f64, vram_mib: u64) -> GpuInfo {
        GpuInfo {
            name: name.into(),
            compute_cap: cc,
            vram_total_mib: vram_mib,
            pcie_gen_current: Some(4),
            pcie_width_current: Some(16),
            pcie_gen_max: Some(4),
            pcie_width_max: Some(16),
            driver_version: "595.91.07".into(),
        }
    }

    #[test]
    fn parses_nvidia_smi_csv() {
        let g = GpuInfo::parse_csv_line("NVIDIA GeForce RTX 4090, 8.9, 24564, 3, 16, 4, 16, 595.91.07\n").unwrap();
        assert_eq!(g.name, "NVIDIA GeForce RTX 4090");
        assert_eq!(g.compute_cap, 8.9);
        assert_eq!(g.vram_total_mib, 24564);
        assert_eq!(g.pcie_gen_current, Some(3));
        assert_eq!(Arch::from_compute_cap(g.compute_cap), Arch::Sm89);
        assert_eq!(Tier::from_vram_mib(g.vram_total_mib), Tier::Vram24Gb);
    }

    #[test]
    fn profiles_across_all_arches_and_tiers() {
        let cases = [
            ("RTX 5090", 12.0, 32607, Arch::Sm120, Tier::Vram24Gb, 4096, 0, None),
            ("RTX 4090", 8.9, 24564, Arch::Sm89, Tier::Vram24Gb, 2048, 0, None),
            ("RTX 3090", 8.6, 24576, Arch::Sm86, Tier::Vram24Gb, 2048, 0, None),
            ("RTX 5080", 12.0, 16303, Arch::Sm120, Tier::Vram16Gb, 512, 18, Some("144,144")),
            ("RTX 4080", 8.9, 16376, Arch::Sm89, Tier::Vram16Gb, 512, 14, Some("134,134")),
            ("RTX 5070", 12.0, 12227, Arch::Sm120, Tier::Vram12Gb, 512, 40, Some("144,72")),
            ("RTX 4070", 8.9, 12282, Arch::Sm89, Tier::Vram12Gb, 512, 36, Some("134,68")),
            ("RTX 3060", 8.6, 12288, Arch::Sm86, Tier::Vram12Gb, 512, 36, Some("134,68")),
        ];
        for (name, cc, vram, exp_arch, exp_tier, exp_chunk, exp_mlps, exp_slots) in cases {
            let gpu = mk_gpu(name, cc, vram);
            let arch = Arch::from_compute_cap(gpu.compute_cap);
            let tier = Tier::from_vram_mib(gpu.vram_total_mib);
            assert_eq!(arch, exp_arch, "{name}");
            assert_eq!(tier, exp_tier, "{name}");
            let plan = build_launch_plan(PlanOptions {
                gpu: &gpu,
                arch,
                tier,
                context_override: None,
                max_sessions: 1,
                tiered_256k: false,
                sam_63: false,
                tree_verify_override: None,
                model_path: Path::new("/m/model.pte"),
                data_path: Path::new("/m/aoti_cuda_blob.ptd"),
                tokenizer_path: Path::new("/t/tokenizer.json"),
                worker_dir: Path::new("/w"),
                pos_embed_path: None,
            });
            assert_eq!(plan.prefill_chunk, exp_chunk, "{name}");
            assert_eq!(plan.tree_verify, 32, "{name}");
            assert_eq!(plan.tree_max_frontier, 65536, "{name}");
            assert_eq!(plan.host_mapped_mlps, exp_mlps, "{name}");
            assert_eq!(plan.dma_slot_mbs.as_deref(), exp_slots, "{name}");
            assert_eq!(plan.env.get("MUSE_OPT_COALESCE_TEXT").map(String::as_str), Some("1"));
            assert_eq!(plan.env.get("MUSE_OPT_SAM_PREEMPT_LEN").map(String::as_str), Some("6"));
        }
    }

    #[test]
    fn tiered_12gb_enables_host_kv_layers() {
        let gpu = mk_gpu("RTX 5070", 12.0, 12227);
        let plan = build_launch_plan(PlanOptions {
            gpu: &gpu,
            arch: Arch::Sm120,
            tier: Tier::Vram12Gb,
            context_override: None,
            max_sessions: 1,
            tiered_256k: true,
            sam_63: false,
            tree_verify_override: None,
            model_path: Path::new("/m/model.pte"),
            data_path: Path::new("/m/aoti_cuda_blob.ptd"),
            tokenizer_path: Path::new("/t/tokenizer.json"),
            worker_dir: Path::new("/w"),
            pos_embed_path: None,
        });
        assert_eq!(plan.context, 262144);
        assert_eq!(plan.host_mapped_mlps, 42);
        assert_eq!(plan.vram_cap_mb, Some(9600));
        assert!(plan.env.contains_key("MUSE_OPT_KV_HOST_LAYERS"));
        assert!(plan.env.contains_key("MUSE_OPT_KV_ANCHOR_LAYERS"));
    }

    #[test]
    fn parses_multi_gpu_and_visible_devices() {
        let raw = "NVIDIA GeForce RTX 4080, 8.9, 16376, 4, 16, 4, 16, 595.91.07\n\
                   NVIDIA GeForce RTX 3060, 8.6, 12288, 3, 16, 4, 16, 595.91.07\n\
                   NVIDIA GeForce RTX 3090, 8.6, 24576, 4, 16, 4, 16, 595.91.07\n";
        let all = GpuInfo::parse_csv_all_filtered(raw, None).unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].name, "NVIDIA GeForce RTX 4080");
        assert_eq!(all[1].vram_total_mib, 12288);
        let sub = GpuInfo::parse_csv_all_filtered(raw, Some("2,1")).unwrap();
        assert_eq!(sub.len(), 2);
        assert_eq!(sub[0].name, "NVIDIA GeForce RTX 3090");
        assert_eq!(sub[1].name, "NVIDIA GeForce RTX 3060");
        assert!(GpuInfo::parse_csv_all_filtered(raw, Some("-1")).is_err());
    }
}
