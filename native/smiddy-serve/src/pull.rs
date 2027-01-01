use crate::hw::Arch;
use flate2::read::GzDecoder;
use futures_util::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use tar::Archive;
use thiserror::Error;
use tracing::info;

pub const DEFAULT_HF_REPO: &str = "rjevans/Muse-Glimmer-1.5-30B-NVFP4";
pub const DEFAULT_LEGACY_EXECUTORCH_REPO: &str = "rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA";
pub const DEFAULT_TOKENIZER_REPO: &str = "meta-models/Muse-Glimmer-1.5-30B-INT4";
pub const DEFAULT_RELEASE_TAG: &str = "v1.4-frontier";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelPreset {
    Glimmer15,
    Qwen4,
    Gemma4,
    Qwen3Coder,
}

#[derive(Debug, Clone, Copy)]
pub struct ExtraHfFile {
    pub repo_id: &'static str,
    pub remote_path: &'static str,
    pub local_name: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct PresetSpec {
    pub preset: ModelPreset,
    pub slug: &'static str,
    pub model_id: &'static str,
    pub local_dir: &'static str,
    pub hf_repo: &'static str,
    pub assistant_repo: Option<&'static str>,
    pub extra_files: &'static [ExtraHfFile],
    pub custom_quant: bool,
    pub disk: &'static str,
    pub vram: &'static str,
    pub ram: &'static str,
}

const GLIMMER15_EXTRA_FILES: &[ExtraHfFile] = &[ExtraHfFile {
    repo_id: DEFAULT_TOKENIZER_REPO,
    remote_path: "tokenizer.json",
    local_name: "tokenizer.json",
}];

const QWEN4_EXTRA_FILES: &[ExtraHfFile] = &[
    ExtraHfFile {
        repo_id: "Qwen/Qwen4-35B-A3B",
        remote_path: "tokenizer-compat/tokenizer.json",
        local_name: "tokenizer.json",
    },
    ExtraHfFile {
        repo_id: "Qwen/Qwen4-35B-A3B",
        remote_path: "tokenizer-compat/chat_template.jinja",
        local_name: "chat_template.jinja",
    },
];

const ALL_PRESETS: &[ModelPreset] = &[
    ModelPreset::Glimmer15,
    ModelPreset::Qwen4,
    ModelPreset::Gemma4,
    ModelPreset::Qwen3Coder,
];

impl ModelPreset {
    pub fn all() -> &'static [Self] {
        ALL_PRESETS
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        let norm = raw.trim().to_ascii_lowercase();
        match norm.as_str() {
            "glimmer15" | "glimmer" | "glimmer-1.5" | "glimmer_1_5" | "muse-glimmer-1.5" => {
                Ok(Self::Glimmer15)
            }
            "qwen4" | "qwen4-35b" | "qwen4-35b-a3b" | "qwen4-35b-a3b-nvfp4" => Ok(Self::Qwen4),
            "gemma4" | "gemma-4" | "gemma4-31b" | "gemma-4-31b" | "gemma-4-31b-it"
            | "gemma-4-31b-it-nvfp4" => Ok(Self::Gemma4),
            "qwen3-coder" | "qwen3_coder" | "qwen3-coder-30b" | "qwen3-coder-30b-a3b"
            | "qwen3-coder-30b-a3b-instruct" => Ok(Self::Qwen3Coder),
            other => Err(format!(
                "unknown model preset `{other}` (expected: glimmer15, qwen4, gemma4, qwen3-coder)"
            )),
        }
    }

    pub fn spec(self) -> PresetSpec {
        match self {
            Self::Glimmer15 => PresetSpec {
                preset: Self::Glimmer15,
                slug: "glimmer15",
                model_id: "glimmer_1_5",
                local_dir: "Muse-Glimmer-1.5-30B-NVFP4",
                hf_repo: DEFAULT_HF_REPO,
                assistant_repo: None,
                extra_files: GLIMMER15_EXTRA_FILES,
                custom_quant: true,
                disk: "~17 GB",
                vram: "8 GB+ (offload) / 24 GB+ resident",
                ram: "16 GB+ res. / 24–32 GB off.",
            },
            Self::Qwen4 => PresetSpec {
                preset: Self::Qwen4,
                slug: "qwen4",
                model_id: "qwen4-35b-a3b",
                local_dir: "Qwen4-35B-A3B-NVFP4",
                hf_repo: "rjevans/Qwen4-35B-A3B-NVFP4",
                assistant_repo: Some("RadixArk/Qwen4-35B-A3B-Dflash2"),
                extra_files: QWEN4_EXTRA_FILES,
                custom_quant: true,
                disk: "~43 GB",
                vram: "8 GB+ (offload) / 24 GB+ resident",
                ram: "32 GB+ (SSD --ple-stream auto) / 64 GB+ (RAM mmap)",
            },
            Self::Gemma4 => PresetSpec {
                preset: Self::Gemma4,
                slug: "gemma4",
                model_id: "gemma-4-31b-it",
                local_dir: "Gemma-4-31B-IT-NVFP4",
                hf_repo: "rjevans/Gemma-4-31B-IT-NVFP4",
                assistant_repo: Some("google/gemma-4-31b-it-assistant"),
                extra_files: &[],
                custom_quant: true,
                disk: "~21 GB",
                vram: "8 GB+ (offload) / 24 GB+ resident",
                ram: "16 GB+ res. / 32 GB off.",
            },
            Self::Qwen3Coder => PresetSpec {
                preset: Self::Qwen3Coder,
                slug: "qwen3-coder",
                model_id: "qwen3-coder-30b-a3b",
                local_dir: "Qwen3-Coder-30B-A3B-Instruct-NVFP4",
                hf_repo: "Xylolabs/Qwen3-Coder-30B-A3B-Instruct-NVFP4",
                assistant_repo: Some("z-lab/Qwen3-Coder-30B-A3B-DFlash"),
                extra_files: &[],
                custom_quant: false,
                disk: "~19 GB",
                vram: "8 GB+ (offload) / 24 GB+ resident",
                ram: "16 GB+ res. / 48–64 GB off.",
            },
        }
    }
}

/// Returns `(data_path, tokenizer_path, assistant_dir)` for a preset using the shared cache layout.
pub fn preset_paths(
    home: &Path,
    preset: ModelPreset,
    arch: Arch,
    vision: bool,
    native_only: bool,
) -> (PathBuf, PathBuf, Option<PathBuf>) {
    if preset == ModelPreset::Glimmer15 && !native_only {
        let subdir = pull_subdir_for_backend(arch, vision, false);
        let data_path = home.join("models").join(subdir).join("aoti_cuda_blob.ptd");
        let tok_path = home.join("tokenizer").join("tokenizer.json");
        return (data_path, tok_path, None);
    }
    let spec = preset.spec();
    let model_dir = home.join("models").join(spec.local_dir);
    let tok_path = model_dir.join("tokenizer.json");
    let assistant_dir = spec
        .assistant_repo
        .map(|_| home.join("models").join(format!("{}-assistant", spec.local_dir)));
    (model_dir, tok_path, assistant_dir)
}

/// Filter top-level HuggingFace repo files to keep downloads minimal (skips `plots/*`, READMEs, etc.).
pub fn should_pull_hf_file(path: &str) -> bool {
    should_pull_hf_file_for_vision(path, false)
}

pub fn should_pull_hf_file_for_vision(path: &str, include_vision: bool) -> bool {
    if path.is_empty() || path.contains('/') {
        return false;
    }
    if path == "vision.safetensors" {
        return include_vision;
    }
    if path.ends_with(".safetensors") {
        return true;
    }
    matches!(
        path,
        "config.json"
            | "generation_config.json"
            | "model.safetensors.index.json"
            | "tokenizer.json"
            | "tokenizer_config.json"
            | "chat_template.jinja"
            | "special_tokens_map.json"
            | "added_tokens.json"
            | "vocab.json"
            | "merges.txt"
            | "tokenizer.model"
            | "hf_quant_config.json"
            | "processor_config.json"
    )
}

#[derive(Debug, Deserialize)]
struct HfLfsInfo {
    oid: String,
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    lfs: Option<HfLfsInfo>,
}

pub(crate) fn build_http_client() -> Result<reqwest::Client, PullError> {
    let mut headers = reqwest::header::HeaderMap::new();
    let tok = std::env::var("HF_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("HUGGING_FACE_HUB_TOKEN")
                .ok()
                .filter(|s| !s.trim().is_empty())
        });
    if let Some(t) = tok {
        let val = format!("Bearer {}", t.trim());
        if let Ok(hv) = reqwest::header::HeaderValue::from_str(&val) {
            headers.insert(reqwest::header::AUTHORIZATION, hv);
        }
    }
    Ok(reqwest::Client::builder()
        .user_agent(concat!("smiddy/", env!("CARGO_PKG_VERSION")))
        .default_headers(headers)
        .build()?)
}

async fn pull_hf_safetensors_repo(
    client: &reqwest::Client,
    repo_id: &str,
    dest_dir: &Path,
    include_vision: bool,
) -> Result<(), PullError> {
    fs::create_dir_all(dest_dir)?;
    let tree_url = format!("https://huggingface.co/api/models/{repo_id}/tree/main");
    let entries: Vec<HfTreeEntry> = client
        .get(&tree_url)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    for entry in entries {
        if entry.entry_type != "file" || !should_pull_hf_file_for_vision(&entry.path, include_vision)
        {
            continue;
        }
        let dest = dest_dir.join(&entry.path);
        if dest.is_file() && entry.size > 0 {
            if let Ok(meta) = dest.metadata() {
                if meta.len() == entry.size {
                    info!("{repo_id}/{}: already present ({} bytes)", entry.path, entry.size);
                    continue;
                }
            }
        }
        let url = format!("https://huggingface.co/{repo_id}/resolve/main/{}", entry.path);
        let label = format!("{repo_id}/{}", entry.path);
        info!("Downloading {label} from {url}");
        download_to_file(client, &url, &dest, &label).await?;
        if let Some(lfs) = entry.lfs {
            let expected = lfs.oid.to_ascii_lowercase();
            let got = sha256_file(&dest)?;
            if got != expected {
                return Err(PullError::ShaMismatch {
                    file: label,
                    expected,
                    actual: got,
                });
            }
            info!("{label}: SHA-256 verified ({})", &got[..12]);
        }
    }
    Ok(())
}

/// Returns the HuggingFace/local model subdirectory for an architecture.
/// Vision weights live in `<arch>-vision` so text-only 12-16 GB downloads stay lean.
pub fn model_subdir(arch: Arch, vision: bool) -> String {
    if vision {
        format!("{}-vision", arch.as_str())
    } else {
        arch.as_str().to_string()
    }
}
pub const DEFAULT_WORKER_TARBALL: &str = "glimmer-opt-worker-c22-linux-x86_64-glibc234.tar.gz";
pub const DEFAULT_GH_REPO: &str = "rje/smiddy";

#[derive(Debug, Error)]
pub enum PullError {
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("SHA-256 mismatch for {file}: expected {expected}, got {actual}")]
    ShaMismatch {
        file: String,
        expected: String,
        actual: String,
    },
    #[error("missing expected SHA-256 entry for {0} in SHA256SUMS")]
    MissingChecksum(String),
    #[error("download failed ({status}) for {url}")]
    BadStatus { status: u16, url: String },
}

pub struct PullResult {
    pub model_path: PathBuf,
    pub data_path: PathBuf,
    pub pos_embed_path: Option<PathBuf>,
    pub tokenizer_path: PathBuf,
    pub worker_dir: PathBuf,
}

pub(crate) fn sha256_file(path: &Path) -> Result<String, std::io::Error> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub(crate) fn parse_sha256sums(text: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        if let (Some(hash), Some(name)) = (parts.next(), parts.next()) {
            let clean = name.trim_start_matches('*');
            out.insert(clean.to_string(), hash.to_ascii_lowercase());
        }
    }
    out
}

pub(crate) async fn download_to_file(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    label: &str,
) -> Result<(), PullError> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = dest.with_extension(format!(
        "{}.part",
        dest.extension().and_then(|e| e.to_str()).unwrap_or("dl")
    ));
    let resp = client.get(url).send().await?;
    if !resp.status().is_success() {
        return Err(PullError::BadStatus {
            status: resp.status().as_u16(),
            url: url.to_string(),
        });
    }
    let total = resp.content_length().unwrap_or(0);
    let pb = if total > 1024 * 1024 {
        let bar = ProgressBar::new(total);
        bar.set_style(
            ProgressStyle::with_template(
                "{msg} [{bar:32.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, eta {eta})",
            )
            .unwrap_or_else(|_| ProgressStyle::default_bar())
            .progress_chars("#>-"),
        );
        bar.set_message(label.to_string());
        Some(bar)
    } else {
        None
    };

    let mut file = File::create(&tmp)?;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        file.write_all(&chunk)?;
        if let Some(bar) = &pb {
            bar.inc(chunk.len() as u64);
        }
    }
    file.flush()?;
    drop(file);
    if let Some(bar) = pb {
        bar.finish_with_message(format!("{label} done"));
    }
    fs::rename(&tmp, dest)?;
    Ok(())
}

async fn ensure_verified_file(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    expected_sha: Option<&str>,
    label: &str,
) -> Result<(), PullError> {
    if dest.is_file() {
        if let Some(exp) = expected_sha {
            let got = sha256_file(dest)?;
            if got == exp {
                info!("{label}: already verified ({})", &exp[..12]);
                return Ok(());
            }
            info!("{label}: checksum mismatch on existing file, re-downloading");
        } else if dest.metadata()?.len() > 0 {
            info!("{label}: already present");
            return Ok(());
        }
    }
    info!("Downloading {label} from {url}");
    download_to_file(client, url, dest, label).await?;
    if let Some(exp) = expected_sha {
        let got = sha256_file(dest)?;
        if got != exp {
            return Err(PullError::ShaMismatch {
                file: label.to_string(),
                expected: exp.to_string(),
                actual: got,
            });
        }
        info!("{label}: SHA-256 verified ({})", &got[..12]);
    }
    Ok(())
}

fn extract_worker_tarball(tarball: &Path, worker_dir: &Path) -> Result<(), PullError> {
    fs::create_dir_all(worker_dir)?;
    let f = File::open(tarball)?;
    let gz = GzDecoder::new(f);
    let mut archive = Archive::new(gz);
    for entry in archive.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.to_path_buf();
        let Some(fname) = path.file_name() else {
            continue;
        };
        let out_path = worker_dir.join(fname);
        if entry.header().entry_type().is_file() {
            entry.unpack(&out_path)?;
            #[cfg(unix)]
            if fname == "muse_glimmer_batching_worker" {
                let mut perms = fs::metadata(&out_path)?.permissions();
                perms.set_mode(0o755);
                fs::set_permissions(&out_path, perms)?;
            }
        }
    }
    Ok(())
}

/// Returns the HuggingFace/local model subdirectory for a backend + architecture.
/// Native `libsmiddy_engine` uses the universal NVFP4 `f7` `sm120` archive on all RTX 30/40/50 GPUs.
pub fn pull_subdir_for_backend(arch: Arch, vision: bool, native_only: bool) -> String {
    let target_arch = if native_only { Arch::Sm120 } else { arch };
    model_subdir(target_arch, vision)
}

pub async fn pull_all(
    home: &Path,
    arch: Arch,
    hf_repo: &str,
    vision: bool,
    worker_dir_override: Option<&Path>,
    skip_worker: bool,
    skip_model: bool,
    native_only: bool,
) -> Result<PullResult, PullError> {
    let client = build_http_client()?;

    let subdir = pull_subdir_for_backend(arch, vision, native_only);
    let model_dir = home.join("models").join(&subdir);
    let model_path = model_dir.join("model.pte");
    let data_path = model_dir.join("aoti_cuda_blob.ptd");
    let pos_embed_path = if vision {
        Some(model_dir.join("pos_embed.bin"))
    } else {
        None
    };

    if !skip_model {
        fs::create_dir_all(&model_dir)?;
        let sha_url = format!("https://huggingface.co/{hf_repo}/resolve/main/SHA256SUMS");
        let sha_text = client.get(&sha_url).send().await?.error_for_status()?.text().await?;
        let checksums = parse_sha256sums(&sha_text);
        fs::write(home.join("models").join("SHA256SUMS"), &sha_text)?;

        let files: &[&str] = if native_only {
            &["aoti_cuda_blob.ptd"]
        } else {
            &["model.pte", "aoti_cuda_blob.ptd"]
        };
        for fname in files {
            let key = format!("{subdir}/{fname}");
            let expected = checksums
                .get(&key)
                .map(String::as_str)
                .ok_or_else(|| PullError::MissingChecksum(key.clone()))?;
            let url = format!("https://huggingface.co/{hf_repo}/resolve/main/{key}");
            ensure_verified_file(&client, &url, &model_dir.join(fname), Some(expected), &key).await?;
        }
        if let Some(pe_path) = &pos_embed_path {
            let key = format!("{subdir}/pos_embed.bin");
            let url = format!("https://huggingface.co/{hf_repo}/resolve/main/{key}");
            ensure_verified_file(&client, &url, pe_path, checksums.get(&key).map(String::as_str), &key).await?;
        }
    }

    let tok_path = home.join("tokenizer").join("tokenizer.json");
    let tok_url = format!("https://huggingface.co/{DEFAULT_TOKENIZER_REPO}/resolve/main/tokenizer.json");
    ensure_verified_file(&client, &tok_url, &tok_path, None, "tokenizer.json").await?;

    let worker_dir = worker_dir_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| home.join("workers"));
    let worker_bin = worker_dir.join("muse_glimmer_batching_worker");
    if !native_only && !skip_worker && !worker_bin.is_file() {
        let tar_path = home.join("downloads").join(DEFAULT_WORKER_TARBALL);
        let tar_url = format!(
            "https://github.com/{DEFAULT_GH_REPO}/releases/download/{DEFAULT_RELEASE_TAG}/{DEFAULT_WORKER_TARBALL}"
        );
        ensure_verified_file(&client, &tar_url, &tar_path, None, DEFAULT_WORKER_TARBALL).await?;
        info!("Extracting worker binary into {}", worker_dir.display());
        extract_worker_tarball(&tar_path, &worker_dir)?;
    }

    Ok(PullResult {
        model_path,
        data_path,
        pos_embed_path,
        tokenizer_path: tok_path,
        worker_dir,
    })
}

pub async fn pull_preset(
    home: &Path,
    preset: ModelPreset,
    arch: Arch,
    hf_repo_override: Option<&str>,
    vision: bool,
    worker_dir_override: Option<&Path>,
    skip_worker: bool,
    skip_model: bool,
    skip_assistant: bool,
    native_only: bool,
) -> Result<PullResult, PullError> {
    let spec = preset.spec();
    let hf_repo = hf_repo_override.unwrap_or(if preset == ModelPreset::Glimmer15 && !native_only {
        DEFAULT_LEGACY_EXECUTORCH_REPO
    } else {
        spec.hf_repo
    });
    if preset == ModelPreset::Glimmer15 && !native_only {
        return pull_all(
            home,
            arch,
            hf_repo,
            vision,
            worker_dir_override,
            skip_worker,
            skip_model,
            false,
        )
        .await;
    }

    let client = build_http_client()?;
    let (model_dir, tok_path, assistant_dir) =
        preset_paths(home, preset, arch, vision, native_only);

    if !skip_model {
        pull_hf_safetensors_repo(&client, hf_repo, &model_dir, vision).await?;
    } else {
        fs::create_dir_all(&model_dir)?;
    }

    for extra in spec.extra_files {
        let dest = model_dir.join(extra.local_name);
        if dest.is_file() && dest.metadata().map(|m| m.len() > 0).unwrap_or(false) {
            info!("{}/{}: already present", spec.local_dir, extra.local_name);
            continue;
        }
        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            extra.repo_id, extra.remote_path
        );
        let label = format!("{}/{}", extra.repo_id, extra.remote_path);
        ensure_verified_file(&client, &url, &dest, None, &label).await?;
    }

    if !skip_assistant {
        if let (Some(asst_repo), Some(asst_dir)) = (spec.assistant_repo, assistant_dir.as_deref()) {
            pull_hf_safetensors_repo(&client, asst_repo, asst_dir, false).await?;
        }
    }

    let worker_dir = worker_dir_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| home.join("workers"));

    Ok(PullResult {
        model_path: model_dir.join("config.json"),
        data_path: model_dir,
        pos_embed_path: None,
        tokenizer_path: tok_path,
        worker_dir,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sha256sums_correctly() {
        let sample = "\
92542166de6a53fecda6960294f66c5fec42830c411b3fbc66b23dc29eaceec0  sm120/model.pte
64a94b5b957de296dc382c6c524e01c95d5fa0e29fd733b2ac83838bf2d39cf4 *sm120/aoti_cuda_blob.ptd
# comment line
";
        let map = parse_sha256sums(sample);
        assert_eq!(map.len(), 2);
        assert_eq!(
            map.get("sm120/model.pte").map(String::as_str),
            Some("92542166de6a53fecda6960294f66c5fec42830c411b3fbc66b23dc29eaceec0")
        );
        assert_eq!(
            map.get("sm120/aoti_cuda_blob.ptd").map(String::as_str),
            Some("64a94b5b957de296dc382c6c524e01c95d5fa0e29fd733b2ac83838bf2d39cf4")
        );
    }

    #[test]
    fn model_subdir_separates_vision() {
        assert_eq!(model_subdir(Arch::Sm120, false), "sm120");
        assert_eq!(model_subdir(Arch::Sm120, true), "sm120-vision");
        assert_eq!(model_subdir(Arch::Sm89, true), "sm89-vision");
        assert_eq!(model_subdir(Arch::Sm86, true), "sm86-vision");
    }

    #[test]
    fn pull_subdir_uses_universal_sm120_for_native() {
        assert_eq!(pull_subdir_for_backend(Arch::Sm86, false, true), "sm120");
        assert_eq!(pull_subdir_for_backend(Arch::Sm89, true, true), "sm120-vision");
        assert_eq!(pull_subdir_for_backend(Arch::Sm86, false, false), "sm86");
        assert_eq!(pull_subdir_for_backend(Arch::Sm89, true, false), "sm89-vision");
    }

    #[test]
    fn model_preset_aliases_and_specs() {
        assert_eq!(ModelPreset::parse("glimmer15").unwrap(), ModelPreset::Glimmer15);
        assert_eq!(ModelPreset::parse("glimmer_1_5").unwrap(), ModelPreset::Glimmer15);
        assert_eq!(ModelPreset::parse("Muse-Glimmer-1.5").unwrap(), ModelPreset::Glimmer15);
        assert_eq!(ModelPreset::parse("qwen4").unwrap(), ModelPreset::Qwen4);
        assert_eq!(ModelPreset::parse("Qwen4-35B-A3B-NVFP4").unwrap(), ModelPreset::Qwen4);
        assert_eq!(ModelPreset::parse("gemma4").unwrap(), ModelPreset::Gemma4);
        assert_eq!(ModelPreset::parse("gemma-4-31b-it").unwrap(), ModelPreset::Gemma4);
        assert_eq!(ModelPreset::parse("qwen3-coder").unwrap(), ModelPreset::Qwen3Coder);
        assert_eq!(ModelPreset::parse("qwen3_coder").unwrap(), ModelPreset::Qwen3Coder);
        assert_eq!(
            ModelPreset::parse("qwen3-coder-30b-a3b-instruct").unwrap(),
            ModelPreset::Qwen3Coder
        );
        assert!(ModelPreset::parse("qwen3").is_err());
        assert!(ModelPreset::parse("llama99").is_err());

        let q3c = ModelPreset::Qwen3Coder.spec();
        assert_eq!(q3c.hf_repo, "Xylolabs/Qwen3-Coder-30B-A3B-Instruct-NVFP4");
        assert_eq!(q3c.local_dir, "Qwen3-Coder-30B-A3B-Instruct-NVFP4");
        assert_eq!(q3c.assistant_repo, Some("z-lab/Qwen3-Coder-30B-A3B-DFlash"));
        assert!(!q3c.custom_quant);

        let q4 = ModelPreset::Qwen4.spec();
        assert_eq!(q4.extra_files.len(), 2);
        assert_eq!(q4.extra_files[0].repo_id, "Qwen/Qwen4-35B-A3B");
        assert_eq!(q4.extra_files[0].remote_path, "tokenizer-compat/tokenizer.json");
        assert_eq!(q4.extra_files[1].local_name, "chat_template.jinja");
        assert_eq!(q4.assistant_repo, Some("RadixArk/Qwen4-35B-A3B-Dflash2"));
        assert!(q4.custom_quant);
    }

    #[test]
    fn hf_file_filter_keeps_runtime_files_only() {
        assert!(should_pull_hf_file("model-00001-of-00010.safetensors"));
        assert!(should_pull_hf_file("model.safetensors"));
        assert!(!should_pull_hf_file("vision.safetensors"));
        assert!(should_pull_hf_file_for_vision("vision.safetensors", true));
        assert!(should_pull_hf_file("config.json"));
        assert!(should_pull_hf_file("model.safetensors.index.json"));
        assert!(should_pull_hf_file("tokenizer.json"));
        assert!(should_pull_hf_file("chat_template.jinja"));
        assert!(should_pull_hf_file("hf_quant_config.json"));
        assert!(should_pull_hf_file("processor_config.json"));
        assert!(!should_pull_hf_file("README.md"));
        assert!(!should_pull_hf_file("plots/speedup_HumanEval_latency.png"));
        assert!(!should_pull_hf_file("subdir/model.safetensors"));
        assert!(!should_pull_hf_file(""));
    }

    #[test]
    fn preset_paths_resolve_native_sm120_and_hf_dirs() {
        let home = Path::new("/tmp/smiddy-test-home");
        for arch in [Arch::Sm86, Arch::Sm89, Arch::Sm120] {
            let (dp, tp, asst) = preset_paths(home, ModelPreset::Glimmer15, arch, false, true);
            assert_eq!(dp, home.join("models/Muse-Glimmer-1.5-30B-NVFP4"));
            assert_eq!(tp, home.join("models/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json"));
            assert!(asst.is_none());
        }
        let (dp, tp, asst) = preset_paths(home, ModelPreset::Qwen4, Arch::Sm86, false, true);
        assert_eq!(dp, home.join("models/Qwen4-35B-A3B-NVFP4"));
        assert_eq!(tp, home.join("models/Qwen4-35B-A3B-NVFP4/tokenizer.json"));
        assert_eq!(asst, Some(home.join("models/Qwen4-35B-A3B-NVFP4-assistant")));
    }
}
