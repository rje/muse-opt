use clap::{Parser, Subcommand};
use glimmer_serve::hw::{
    build_launch_plan, default_home, resolve_worker_dir, Arch, GpuInfo, PlanOptions, Tier,
};
use glimmer_serve::pull::{model_subdir, pull_all, DEFAULT_HF_REPO};
use glimmer_serve::server::{build_router, AppState, SessionTable};
use glimmer_serve::template::ChatRenderer;
use glimmer_serve::worker::WorkerClient;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::{Mutex, Semaphore};
use tracing::info;

#[derive(Parser)]
#[command(
    name = "glimmer-serve",
    version,
    about = "Zero-Python native OpenAI-compatible server for Muse Glimmer 1.5 (30B) ExecuTorch CUDA builds"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the OpenAI-compatible HTTP server (downloads model/worker automatically if missing)
    Serve(ServeArgs),
    /// Download and SHA-256 verify model weights, tokenizer, and worker binary
    Pull(PullArgs),
    /// Print detected GPU, architecture, VRAM tier, and launch plan without starting the worker
    Info(InfoArgs),
}

#[derive(Parser, Clone)]
struct PullArgs {
    #[arg(long, default_value = "auto")]
    arch: String,
    #[arg(long, default_value = DEFAULT_HF_REPO)]
    hf_repo: String,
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
}

#[derive(Parser, Clone)]
struct InfoArgs {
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
    /// Inference backend: `executorch` (default subprocess worker) or `native` (in-process libglimmer_engine, Linux+Windows)
    #[arg(long, default_value = "executorch")]
    backend: String,
    /// Path to `libglimmer_engine.so` / `glimmer_engine.dll` when `--backend native`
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
}

#[derive(Parser, Clone)]
struct ServeArgs {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    #[arg(long, default_value = "glimmer_1_5")]
    model_id: String,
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
    #[arg(long, default_value = DEFAULT_HF_REPO)]
    hf_repo: String,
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
    #[arg(long)]
    worker_dir: Option<PathBuf>,
    /// Inference backend: `executorch` (default subprocess worker) or `native` (in-process libglimmer_engine, Linux+Windows)
    #[arg(long, default_value = "executorch")]
    backend: String,
    /// Path to `libglimmer_engine.so` / `glimmer_engine.dll` when `--backend native`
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
    /// KV cache dtype for `--backend native`: `nvfp4` (default), `k8v4`, or `bf16`
    #[arg(long, default_value = "nvfp4")]
    kv_dtype: String,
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
        Commands::Info(args) => {
            let gpu = GpuInfo::detect()?;
            let arch = resolve_arch(&args.arch, &gpu)?;
            let tier = resolve_tier(&args.tier, &gpu)?;
            let home = args.home.unwrap_or_else(default_home);
            let worker_dir = resolve_worker_dir(args.worker_dir.as_deref(), &home);
            let model_dir = home.join("models").join(model_subdir(arch, args.vision));
            let plan = build_launch_plan(PlanOptions {
                gpu: &gpu,
                arch,
                tier,
                context_override: args.context,
                max_sessions: 1,
                tiered_256k: args.tiered_256k,
                sam_63: args.sam_63,
                tree_verify_override: None,
                model_path: &model_dir.join("model.pte"),
                data_path: &model_dir.join("aoti_cuda_blob.ptd"),
                tokenizer_path: &home.join("tokenizer").join("tokenizer.json"),
                worker_dir: &worker_dir,
                pos_embed_path: Some(&model_dir.join("pos_embed.bin")),
            });
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({"gpu": gpu, "plan": plan}))?);
            Ok(())
        }
        Commands::Pull(args) => {
            let home = args.home.unwrap_or_else(default_home);
            let arch = if args.arch.eq_ignore_ascii_case("auto") {
                Arch::from_compute_cap(GpuInfo::detect()?.compute_cap)
            } else {
                Arch::parse(&args.arch)?
            };
            let res = pull_all(
                &home,
                arch,
                &args.hf_repo,
                args.vision,
                args.worker_dir.as_deref(),
                args.skip_worker,
                args.skip_model,
            )
            .await?;
            info!("Model ready at {}", res.model_path.display());
            info!("Tokenizer ready at {}", res.tokenizer_path.display());
            info!("Worker ready at {}", res.worker_dir.display());
            Ok(())
        }
        Commands::Serve(args) => {
            let gpu = GpuInfo::detect()?;
            let arch = resolve_arch(&args.arch, &gpu)?;
            let tier = resolve_tier(&args.tier, &gpu)?;
            let home = args.home.unwrap_or_else(default_home);
            let mut worker_dir = resolve_worker_dir(args.worker_dir.as_deref(), &home);

            let use_native = args.backend.eq_ignore_ascii_case("native");
            let model_dir = home.join("models").join(model_subdir(arch, args.vision));
            let mut model_path = args.model.unwrap_or_else(|| model_dir.join("model.pte"));
            let mut data_path = args.data_path.unwrap_or_else(|| {
                let parent = model_path.parent().unwrap_or(model_dir.as_path());
                if use_native {
                    let st = parent.join("model.safetensors");
                    if st.is_file() {
                        return st;
                    }
                }
                parent.join("aoti_cuda_blob.ptd")
            });
            let mut tokenizer_path = args
                .tokenizer
                .unwrap_or_else(|| home.join("tokenizer").join("tokenizer.json"));
            let mut pos_embed_path = data_path
                .parent()
                .map(|p| p.join("pos_embed.bin"))
                .filter(|p| p.is_file())
                .or_else(|| model_path.parent().map(|p| p.join("pos_embed.bin")));
            let resolved_vision_path = if use_native && (args.vision || args.vision_path.is_some()) {
                args.vision_path.clone().or_else(|| {
                    data_path
                        .parent()
                        .map(|p| p.join("vision.safetensors"))
                        .filter(|p| p.is_file())
                })
            } else {
                None
            };

            let need_pos_embed = args.vision
                && resolved_vision_path.is_none()
                && !pos_embed_path.as_ref().is_some_and(|p| p.is_file());
            let need_model = if use_native {
                !data_path.is_file() || (args.vision && resolved_vision_path.is_none() && need_pos_embed)
            } else {
                !model_path.is_file() || !data_path.is_file() || need_pos_embed
            };
            let need_tok = !tokenizer_path.is_file();
            let need_worker = !use_native && !worker_dir.join("muse_glimmer_batching_worker").is_file();

            if !args.no_auto_pull && (need_model || need_tok || need_worker) {
                info!("Missing artifacts detected (model={need_model}, tok={need_tok}, worker={need_worker}); pulling...");
                let res = pull_all(
                    &home,
                    arch,
                    &args.hf_repo,
                    args.vision,
                    Some(&worker_dir),
                    !need_worker,
                    !need_model,
                )
                .await?;
                if need_model {
                    model_path = res.model_path;
                    data_path = res.data_path;
                    pos_embed_path = res.pos_embed_path.or(pos_embed_path);
                }
                if need_tok {
                    tokenizer_path = res.tokenizer_path;
                }
                worker_dir = res.worker_dir;
            }

            let worker_bin = worker_dir.join("muse_glimmer_batching_worker");
            let plan = build_launch_plan(PlanOptions {
                gpu: &gpu,
                arch,
                tier,
                context_override: args.context,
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
                let lib_path = glimmer_serve::native_engine::resolve_engine_lib(
                    args.engine_lib.as_deref(),
                    &worker_dir,
                );
                let max_ctx = plan.context as i32;
                let want_vis = args.vision || args.vision_path.is_some();
                let mut auto_offload = if gpu.vram_total_mib >= 24_000 {
                    0
                } else if gpu.vram_total_mib >= 15_000 {
                    if max_ctx >= 196_608 {
                        21
                    } else if max_ctx >= 98_304 {
                        15
                    } else if max_ctx >= 24_576 {
                        11
                    } else {
                        8
                    }
                } else if gpu.vram_total_mib >= 11_000 {
                    if max_ctx >= 98_304 {
                        77
                    } else {
                        71
                    }
                } else {
                    104
                };
                if want_vis && gpu.vram_total_mib < 22_000 {
                    auto_offload = (auto_offload + 4).min(104);
                }
                let offload = args.offload_mlps.unwrap_or(auto_offload);
                let default_tree = match arch {
                    glimmer_serve::hw::Arch::Sm120 => 32,
                    glimmer_serve::hw::Arch::Sm89 | glimmer_serve::hw::Arch::Sm86 => 16,
                };
                let req_tree = args.tree_verify.unwrap_or(default_tree);
                let tree_size = if req_tree >= 64 { 64 } else if req_tree >= 32 { 32 } else { 16 };
                let sam_in_tree = true;
                let use_tidal = !args.no_tidal && (args.tidal || max_ctx > 16_384);
                let vis_pos = if want_vis && resolved_vision_path.is_none() {
                    pos_embed_path.clone().filter(|p| p.is_file())
                } else {
                    None
                };
                let (kv_dtype, kv_label) = match args.kv_dtype.to_ascii_lowercase().as_str() {
                    "bf16" => (0, "bf16"),
                    "nvfp4" => (1, "nvfp4"),
                    "k8v4" => (2, "k8v4"),
                    other => {
                        return Err(format!(
                            "invalid --kv-dtype `{other}` (expected nvfp4, k8v4, or bf16)"
                        )
                        .into());
                    }
                };
                info!(
                    "Loading native engine {} (weights={}, vision={}, max_ctx={}, offload_mlps={}, kv={}, tidal={}, tree={}, sam={}, pdl=true)",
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
                    use_tidal,
                    tree_size,
                    sam_in_tree
                );
                let opts = glimmer_serve::native_engine::NativeEngineOptions {
                    lib_path,
                    ptd_path: data_path.clone(),
                    tokenizer_path: tokenizer_path.clone(),
                    vision_path: resolved_vision_path.clone(),
                    pos_embed_path: vis_pos,
                    vision_keep_on_host: gpu.vram_total_mib < 22_000,
                    max_ctx,
                    offload_mlps: offload,
                    kv_dtype,
                    use_tidal,
                    tidal_topk: 128,
                    tree_size,
                    sam_in_tree,
                    use_pdl: true,
                };
                let eng = tokio::task::spawn_blocking(move || {
                    glimmer_serve::native_engine::NativeEngine::load(opts)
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

            let state = AppState {
                worker: worker.clone(),
                renderer: Arc::new(ChatRenderer::new()),
                model_id: args.model_id,
                plan: plan.clone(),
                slots: Arc::new(Semaphore::new(args.concurrency.max(1) as usize)),
                sessions: Arc::new(Mutex::new(SessionTable::new(args.concurrency.max(1) as usize))),
            };

            let app = build_router(state);
            let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
            let listener = TcpListener::bind(addr).await?;
            info!("glimmer-serve listening on http://{addr}/v1");

            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                    info!("Shutting down glimmer-serve...");
                })
                .await?;
            worker.shutdown().await;
            Ok(())
        }
    }
}
