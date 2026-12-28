use crate::hw::Arch;
use flate2::read::GzDecoder;
use futures_util::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};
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

pub const DEFAULT_HF_REPO: &str = "rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA";
pub const DEFAULT_TOKENIZER_REPO: &str = "meta-models/Muse-Glimmer-1.5-30B-INT4";
pub const DEFAULT_RELEASE_TAG: &str = "v1.4-frontier";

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
pub const DEFAULT_GH_REPO: &str = "rje/muse-opt";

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

fn sha256_file(path: &Path) -> Result<String, std::io::Error> {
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

fn parse_sha256sums(text: &str) -> HashMap<String, String> {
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

async fn download_to_file(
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
/// Native `libglimmer_engine` uses the universal NVFP4 `f7` `sm120` archive on all RTX 30/40/50 GPUs.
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
    let client = reqwest::Client::builder()
        .user_agent("glimmer-serve/0.1.0")
        .build()?;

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
}
