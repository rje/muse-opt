use crate::pull::{download_to_file, parse_sha256sums, sha256_file, PullError, DEFAULT_GH_REPO};
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::cmp::Ordering;
use std::fs::{self, File};
use std::io;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tar::Archive;
use thiserror::Error;
use tracing::info;

pub const CHECKSUMS_ASSET_NAME: &str = "SMIDDY_SHA256SUMS";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchiveFormat {
    TarGz,
    Zip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssetSpec {
    pub archive_name: &'static str,
    pub bin_name: &'static str,
    pub lib_name: &'static str,
    pub format: ArchiveFormat,
}

#[derive(Debug, Clone)]
pub struct UpdateOptions {
    pub check_only: bool,
    pub version: Option<String>,
    pub force: bool,
    pub install_dir: Option<PathBuf>,
    pub repo: String,
}

impl Default for UpdateOptions {
    fn default() -> Self {
        Self {
            check_only: false,
            version: None,
            force: false,
            install_dir: None,
            repo: DEFAULT_GH_REPO.to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateOutcome {
    UpToDate {
        current: String,
        target: String,
        release_url: String,
    },
    UpdateAvailable {
        current: String,
        target: String,
        release_url: String,
    },
    Updated {
        previous: String,
        installed: String,
        install_dir: PathBuf,
        bin_path: PathBuf,
        lib_path: PathBuf,
        release_url: String,
    },
}

#[derive(Debug, Error)]
pub enum UpdateError {
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("download error: {0}")]
    Pull(#[from] PullError),
    #[error("ZIP archive error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("unsupported platform for self-update: {os}/{arch} (supported: linux/x86_64, windows/x86_64)")]
    UnsupportedPlatform { os: &'static str, arch: &'static str },
    #[error("invalid version string `{0}` (expected semver like `3.2.0` or `v3.2.0`)")]
    InvalidVersion(String),
    #[error("GitHub release API returned HTTP {status} for {url}")]
    GitHubStatus { status: u16, url: String },
    #[error("release `{tag}` is missing expected asset `{asset}`")]
    MissingAsset { tag: String, asset: String },
    #[error("missing expected SHA-256 entry for `{0}` in {CHECKSUMS_ASSET_NAME}")]
    MissingChecksum(String),
    #[error("SHA-256 mismatch for `{file}`: expected {expected}, got {actual}")]
    ShaMismatch {
        file: String,
        expected: String,
        actual: String,
    },
    #[error("malformed archive: {0}")]
    Archive(String),
    #[error("permission denied writing to `{dir}`: {source}. Re-run with `--install-dir <writable-dir>` or adjust permissions.")]
    PermissionDenied { dir: String, source: io::Error },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Option<String>,
}

impl SemVer {
    fn cmp_pre(a: Option<&str>, b: Option<&str>) -> Ordering {
        match (a, b) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) => Ordering::Greater,
            (Some(_), None) => Ordering::Less,
            (Some(pa), Some(pb)) => {
                let mut ia = pa.split('.');
                let mut ib = pb.split('.');
                loop {
                    match (ia.next(), ib.next()) {
                        (None, None) => return Ordering::Equal,
                        (None, Some(_)) => return Ordering::Less,
                        (Some(_), None) => return Ordering::Greater,
                        (Some(xa), Some(xb)) => {
                            let na = xa.parse::<u64>().ok();
                            let nb = xb.parse::<u64>().ok();
                            let ord = match (na, nb) {
                                (Some(va), Some(vb)) => va.cmp(&vb),
                                (Some(_), None) => Ordering::Less,
                                (None, Some(_)) => Ordering::Greater,
                                (None, None) => xa.cmp(xb),
                            };
                            if ord != Ordering::Equal {
                                return ord;
                            }
                        }
                    }
                }
            }
        }
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| Self::cmp_pre(self.pre.as_deref(), other.pre.as_deref()))
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub fn parse_semver(raw: &str) -> Option<SemVer> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let no_build = stripped.split('+').next()?;
    let (core, pre) = match no_build.split_once('-') {
        Some((c, p)) => {
            if p.is_empty()
                || p.split('.')
                    .any(|id| id.is_empty() || !id.chars().all(|ch| ch.is_ascii_alphanumeric()))
            {
                return None;
            }
            (c, Some(p.to_string()))
        }
        None => (no_build, None),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next()?.parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(SemVer {
        major,
        minor,
        patch,
        pre,
    })
}

pub fn normalize_release_tag(raw: &str) -> Result<String, UpdateError> {
    let trimmed = raw.trim();
    if parse_semver(trimmed).is_none() {
        return Err(UpdateError::InvalidVersion(raw.to_string()));
    }
    let stripped = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    Ok(format!("v{stripped}"))
}

pub fn platform_asset_spec() -> Result<AssetSpec, UpdateError> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        return Ok(AssetSpec {
            archive_name: "smiddy-linux-x86_64-glibc235.tar.gz",
            bin_name: "smiddy",
            lib_name: "libsmiddy_engine.so",
            format: ArchiveFormat::TarGz,
        });
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        return Ok(AssetSpec {
            archive_name: "smiddy-windows-x86_64.zip",
            bin_name: "smiddy.exe",
            lib_name: "smiddy_engine.dll",
            format: ArchiveFormat::Zip,
        });
    }
    #[allow(unreachable_code)]
    Err(UpdateError::UnsupportedPlatform {
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
    })
}

#[derive(Debug, Deserialize)]
struct ReleaseAsset {
    name: String,
    browser_download_url: String,
}

#[derive(Debug, Deserialize)]
struct GitHubRelease {
    tag_name: String,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    assets: Vec<ReleaseAsset>,
}

fn build_github_client() -> Result<reqwest::Client, UpdateError> {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::ACCEPT,
        reqwest::header::HeaderValue::from_static("application/vnd.github+json"),
    );
    let tok = std::env::var("GITHUB_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("GH_TOKEN").ok().filter(|s| !s.trim().is_empty()));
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

async fn fetch_release(
    client: &reqwest::Client,
    repo: &str,
    version: Option<&str>,
) -> Result<GitHubRelease, UpdateError> {
    let url = match version {
        Some(raw) => {
            let tag = normalize_release_tag(raw)?;
            format!("https://api.github.com/repos/{repo}/releases/tags/{tag}")
        }
        None => format!("https://api.github.com/repos/{repo}/releases/latest"),
    };
    let resp = client.get(&url).send().await?;
    if !resp.status().is_success() {
        return Err(UpdateError::GitHubStatus {
            status: resp.status().as_u16(),
            url,
        });
    }
    Ok(resp.json::<GitHubRelease>().await?)
}

fn find_asset<'a>(release: &'a GitHubRelease, name: &str) -> Result<&'a ReleaseAsset, UpdateError> {
    release
        .assets
        .iter()
        .find(|a| a.name == name)
        .ok_or_else(|| UpdateError::MissingAsset {
            tag: release.tag_name.clone(),
            asset: name.to_string(),
        })
}

fn verify_sha256(path: &Path, expected: &str, label: &str) -> Result<(), UpdateError> {
    let expected_lc = expected.to_ascii_lowercase();
    let actual = sha256_file(path)?;
    if actual != expected_lc {
        return Err(UpdateError::ShaMismatch {
            file: label.to_string(),
            expected: expected_lc,
            actual,
        });
    }
    Ok(())
}

/// Validates an archive entry path, rejects traversal (`..` / absolute), strips a single
/// optional top-level directory prefix, and returns the flat filename if allowed.
fn safe_archive_entry_name(entry_path: &Path, allowed: &[&str]) -> Result<Option<String>, UpdateError> {
    let mut normals = Vec::new();
    for comp in entry_path.components() {
        match comp {
            Component::Normal(os) => {
                let s = os
                    .to_str()
                    .ok_or_else(|| UpdateError::Archive("non-UTF8 archive entry path".into()))?;
                normals.push(s);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(UpdateError::Archive(format!(
                    "unsafe archive entry path `{}`",
                    entry_path.display()
                )));
            }
        }
    }
    let fname = match normals.as_slice() {
        [f] => *f,
        [_top_dir, f] => *f,
        _ => return Ok(None),
    };
    if allowed.contains(&fname) {
        Ok(Some(fname.to_string()))
    } else {
        Ok(None)
    }
}

fn extract_tar_gz(archive_path: &Path, out_dir: &Path, spec: AssetSpec) -> Result<(), UpdateError> {
    fs::create_dir_all(out_dir)?;
    let allowed = [spec.bin_name, spec.lib_name, "SHA256SUMS"];
    let f = File::open(archive_path)?;
    let gz = GzDecoder::new(f);
    let mut archive = Archive::new(gz);
    for entry in archive.entries()? {
        let mut entry = entry?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry.path()?.to_path_buf();
        let Some(fname) = safe_archive_entry_name(&path, &allowed)? else {
            continue;
        };
        let dest = out_dir.join(&fname);
        let mut out = File::create(&dest)?;
        io::copy(&mut entry, &mut out)?;
    }
    Ok(())
}

fn extract_zip(archive_path: &Path, out_dir: &Path, spec: AssetSpec) -> Result<(), UpdateError> {
    fs::create_dir_all(out_dir)?;
    let allowed = [spec.bin_name, spec.lib_name, "SHA256SUMS"];
    let f = File::open(archive_path)?;
    let mut archive = zip::ZipArchive::new(f)?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let Some(raw_path) = entry.enclosed_name() else {
            return Err(UpdateError::Archive(format!(
                "unsafe ZIP entry path `{}`",
                entry.name()
            )));
        };
        let Some(fname) = safe_archive_entry_name(&raw_path, &allowed)? else {
            continue;
        };
        let dest = out_dir.join(&fname);
        let mut out = File::create(&dest)?;
        io::copy(&mut entry, &mut out)?;
    }
    Ok(())
}

fn extract_and_verify_inner(
    archive_path: &Path,
    out_dir: &Path,
    spec: AssetSpec,
) -> Result<(PathBuf, PathBuf), UpdateError> {
    match spec.format {
        ArchiveFormat::TarGz => extract_tar_gz(archive_path, out_dir, spec)?,
        ArchiveFormat::Zip => extract_zip(archive_path, out_dir, spec)?,
    }
    let staged_bin = out_dir.join(spec.bin_name);
    let staged_lib = out_dir.join(spec.lib_name);
    if !staged_bin.is_file() {
        return Err(UpdateError::Archive(format!(
            "archive did not contain expected binary `{}`",
            spec.bin_name
        )));
    }
    if !staged_lib.is_file() {
        return Err(UpdateError::Archive(format!(
            "archive did not contain expected engine library `{}`",
            spec.lib_name
        )));
    }
    let inner_sums_path = out_dir.join("SHA256SUMS");
    if inner_sums_path.is_file() {
        let text = fs::read_to_string(&inner_sums_path)?;
        let sums = parse_sha256sums(&text);
        if let Some(exp) = sums.get(spec.bin_name) {
            verify_sha256(&staged_bin, exp, spec.bin_name)?;
        }
        if let Some(exp) = sums.get(spec.lib_name) {
            verify_sha256(&staged_lib, exp, spec.lib_name)?;
        }
    }
    Ok((staged_bin, staged_lib))
}

fn map_perm_err(dir: &Path, err: io::Error) -> UpdateError {
    if err.kind() == io::ErrorKind::PermissionDenied {
        UpdateError::PermissionDenied {
            dir: dir.display().to_string(),
            source: err,
        }
    } else {
        UpdateError::Io(err)
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create_in(parent: &Path) -> Result<Self, UpdateError> {
        fs::create_dir_all(parent).map_err(|e| map_perm_err(parent, e))?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = parent.join(format!(".smiddy-update-{}-{nonce}", std::process::id()));
        fs::create_dir(&path).map_err(|e| map_perm_err(parent, e))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn install_staged_files(
    install_dir: &Path,
    staged_bin: &Path,
    staged_lib: &Path,
    bin_name: &str,
    lib_name: &str,
) -> Result<(PathBuf, PathBuf), UpdateError> {
    let dest_bin = install_dir.join(bin_name);
    let dest_lib = install_dir.join(lib_name);

    #[cfg(unix)]
    {
        for p in [staged_lib, staged_bin] {
            let mut perms = fs::metadata(p)?.permissions();
            perms.set_mode(0o755);
            fs::set_permissions(p, perms)?;
        }
        fs::rename(staged_lib, &dest_lib).map_err(|e| map_perm_err(install_dir, e))?;
        fs::rename(staged_bin, &dest_bin).map_err(|e| map_perm_err(install_dir, e))?;
        return Ok((dest_bin, dest_lib));
    }

    #[cfg(windows)]
    {
        let replace_one = |staged: &Path, dest: &Path| -> Result<Option<PathBuf>, UpdateError> {
            let old = dest.with_extension(format!(
                "{}.old",
                dest.extension().and_then(|e| e.to_str()).unwrap_or("bak")
            ));
            let _ = fs::remove_file(&old);
            let backup = if dest.exists() {
                fs::rename(dest, &old).map_err(|e| map_perm_err(install_dir, e))?;
                Some(old)
            } else {
                None
            };
            if let Err(e) = fs::rename(staged, dest) {
                if let Some(ref b) = backup {
                    let _ = fs::rename(b, dest);
                }
                return Err(map_perm_err(install_dir, e));
            }
            Ok(backup)
        };

        let old_lib = replace_one(staged_lib, &dest_lib)?;
        if let Err(e) = replace_one(staged_bin, &dest_bin) {
            if let Some(ref b) = old_lib {
                let _ = fs::rename(b, &dest_lib);
            }
            return Err(e);
        }
        if let Some(b) = old_lib {
            let _ = fs::remove_file(b);
        }
        let old_bin = dest_bin.with_extension(format!(
            "{}.old",
            dest_bin
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("bak")
        ));
        let _ = fs::remove_file(old_bin);
        return Ok((dest_bin, dest_lib));
    }

    #[allow(unreachable_code)]
    Err(UpdateError::UnsupportedPlatform {
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
    })
}

fn default_install_dir() -> Result<PathBuf, UpdateError> {
    let exe = std::env::current_exe()?;
    exe.parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "cannot determine install dir").into())
}

pub async fn run_update(opts: UpdateOptions) -> Result<UpdateOutcome, UpdateError> {
    let current_str = format!("v{}", env!("CARGO_PKG_VERSION"));
    let current_ver = parse_semver(&current_str)
        .ok_or_else(|| UpdateError::InvalidVersion(current_str.clone()))?;

    let client = build_github_client()?;
    let release = fetch_release(&client, &opts.repo, opts.version.as_deref()).await?;
    let target_tag = release.tag_name.clone();
    let release_url = release.html_url.clone();

    let target_ver = parse_semver(&target_tag);
    let is_newer = target_ver.as_ref().is_some_and(|tv| tv > &current_ver);
    let is_same_or_older = target_ver.as_ref().is_some_and(|tv| tv <= &current_ver);

    if opts.check_only {
        if is_newer {
            return Ok(UpdateOutcome::UpdateAvailable {
                current: current_str,
                target: target_tag,
                release_url,
            });
        }
        return Ok(UpdateOutcome::UpToDate {
            current: current_str,
            target: target_tag,
            release_url,
        });
    }

    if opts.version.is_none() && !opts.force && is_same_or_older {
        return Ok(UpdateOutcome::UpToDate {
            current: current_str,
            target: target_tag,
            release_url,
        });
    }

    let spec = platform_asset_spec()?;
    let sums_asset = find_asset(&release, CHECKSUMS_ASSET_NAME)?;
    let archive_asset = find_asset(&release, spec.archive_name)?;

    let install_dir = match opts.install_dir {
        Some(dir) => dir,
        None => default_install_dir()?,
    };
    let staging = TempDirGuard::create_in(&install_dir)?;

    let sums_path = staging.path().join(CHECKSUMS_ASSET_NAME);
    info!("Downloading {CHECKSUMS_ASSET_NAME} for {target_tag}");
    download_to_file(
        &client,
        &sums_asset.browser_download_url,
        &sums_path,
        CHECKSUMS_ASSET_NAME,
    )
    .await?;
    let sums_text = fs::read_to_string(&sums_path)?;
    let sums = parse_sha256sums(&sums_text);
    let expected_sha = sums
        .get(spec.archive_name)
        .ok_or_else(|| UpdateError::MissingChecksum(spec.archive_name.to_string()))?;

    let archive_path = staging.path().join(spec.archive_name);
    info!("Downloading {} ({target_tag})", spec.archive_name);
    download_to_file(
        &client,
        &archive_asset.browser_download_url,
        &archive_path,
        spec.archive_name,
    )
    .await?;
    verify_sha256(&archive_path, expected_sha, spec.archive_name)?;
    info!("Verified SHA-256 for {} ({})", spec.archive_name, &expected_sha[..12.min(expected_sha.len())]);

    let extract_dir = staging.path().join("extracted");
    let (staged_bin, staged_lib) = extract_and_verify_inner(&archive_path, &extract_dir, spec)?;
    let (bin_path, lib_path) = install_staged_files(
        &install_dir,
        &staged_bin,
        &staged_lib,
        spec.bin_name,
        spec.lib_name,
    )?;

    Ok(UpdateOutcome::Updated {
        previous: current_str,
        installed: target_tag,
        install_dir,
        bin_path,
        lib_path,
        release_url,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use sha2::{Digest, Sha256};
    use std::io::Write;
    use zip::write::SimpleFileOptions;

    fn sha256_bytes(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        hex::encode(h.finalize())
    }

    fn unique_test_dir(prefix: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("{prefix}_{}_{nonce}", std::process::id()));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn semver_ordering_and_prerelease() {
        assert_eq!(parse_semver("v3.2.0"), parse_semver("3.2.0"));
        assert!(parse_semver("3.3.0") > parse_semver("3.2.0"));
        assert!(parse_semver("3.3.0-rc1") < parse_semver("3.3.0"));
        assert!(parse_semver("3.3.0-rc.2") < parse_semver("3.3.0-rc.10"));
        assert!(parse_semver("3.10.0") > parse_semver("3.2.0"));
        assert!(parse_semver("3.2").is_none());
        assert!(parse_semver("not-a-version").is_none());
        assert!(parse_semver("3.2.0-").is_none());
    }

    #[test]
    fn normalize_release_tag_cases() {
        assert_eq!(normalize_release_tag("3.2.0").unwrap(), "v3.2.0");
        assert_eq!(normalize_release_tag("v3.2.0").unwrap(), "v3.2.0");
        assert_eq!(normalize_release_tag("V3.3.0-rc1").unwrap(), "v3.3.0-rc1");
        assert!(normalize_release_tag("bad").is_err());
    }

    #[test]
    fn safe_archive_entry_rejects_traversal() {
        let allowed = ["smiddy", "libsmiddy_engine.so", "SHA256SUMS"];
        assert_eq!(
            safe_archive_entry_name(Path::new("smiddy-linux-x86_64/smiddy"), &allowed).unwrap(),
            Some("smiddy".to_string())
        );
        assert_eq!(
            safe_archive_entry_name(Path::new("smiddy"), &allowed).unwrap(),
            Some("smiddy".to_string())
        );
        assert_eq!(
            safe_archive_entry_name(Path::new("smiddy-linux-x86_64/README.md"), &allowed).unwrap(),
            None
        );
        assert!(safe_archive_entry_name(Path::new("../evil/smiddy"), &allowed).is_err());
        assert!(safe_archive_entry_name(Path::new("/etc/passwd"), &allowed).is_err());
    }

    #[test]
    fn tar_gz_extract_verify_and_atomic_swap() {
        let base = unique_test_dir("smiddy_upd_tar");
        let install_dir = base.join("install");
        fs::create_dir_all(&install_dir).unwrap();
        fs::write(install_dir.join("smiddy"), b"old-bin").unwrap();
        fs::write(install_dir.join("libsmiddy_engine.so"), b"old-lib").unwrap();

        let new_bin = b"new-smiddy-binary";
        let new_lib = b"new-smiddy-engine-so";
        let sums = format!(
            "{}  smiddy\n{}  libsmiddy_engine.so\n",
            sha256_bytes(new_bin),
            sha256_bytes(new_lib)
        );
        let tar_path = base.join("smiddy-linux-x86_64-glibc235.tar.gz");
        {
            let f = File::create(&tar_path).unwrap();
            let enc = GzEncoder::new(f, Compression::default());
            let mut tar = tar::Builder::new(enc);
            for (name, data) in [
                ("smiddy-linux-x86_64/smiddy", new_bin.as_slice()),
                ("smiddy-linux-x86_64/libsmiddy_engine.so", new_lib.as_slice()),
                ("smiddy-linux-x86_64/SHA256SUMS", sums.as_bytes()),
            ] {
                let mut hdr = tar::Header::new_gnu();
                hdr.set_size(data.len() as u64);
                hdr.set_mode(0o644);
                hdr.set_cksum();
                tar.append_data(&mut hdr, name, data).unwrap();
            }
            tar.into_inner().unwrap().finish().unwrap();
        }

        let spec = AssetSpec {
            archive_name: "smiddy-linux-x86_64-glibc235.tar.gz",
            bin_name: "smiddy",
            lib_name: "libsmiddy_engine.so",
            format: ArchiveFormat::TarGz,
        };
        let staging = TempDirGuard::create_in(&install_dir).unwrap();
        let staging_path = staging.path().to_path_buf();
        let (sb, sl) = extract_and_verify_inner(&tar_path, &staging_path.join("out"), spec).unwrap();
        let (db, dl) = install_staged_files(&install_dir, &sb, &sl, spec.bin_name, spec.lib_name).unwrap();
        drop(staging);

        assert_eq!(fs::read(&db).unwrap(), new_bin);
        assert_eq!(fs::read(&dl).unwrap(), new_lib);
        #[cfg(unix)]
        {
            assert_eq!(fs::metadata(&db).unwrap().permissions().mode() & 0o111, 0o111);
            assert_eq!(fs::metadata(&dl).unwrap().permissions().mode() & 0o111, 0o111);
        }
        assert!(!staging_path.exists());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn zip_extract_verify_and_sha_mismatch_rejected() {
        let base = unique_test_dir("smiddy_upd_zip");
        let new_bin = b"new-win-exe";
        let new_lib = b"new-win-dll";
        let good_sums = format!(
            "{}  smiddy.exe\n{}  smiddy_engine.dll\n",
            sha256_bytes(new_bin),
            sha256_bytes(new_lib)
        );
        let zip_path = base.join("smiddy-windows-x86_64.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
            for (name, data) in [
                ("smiddy-windows-x86_64/smiddy.exe", new_bin.as_slice()),
                ("smiddy-windows-x86_64/smiddy_engine.dll", new_lib.as_slice()),
                ("smiddy-windows-x86_64/SHA256SUMS", good_sums.as_bytes()),
            ] {
                zw.start_file(name, opts).unwrap();
                zw.write_all(data).unwrap();
            }
            zw.finish().unwrap();
        }

        let spec = AssetSpec {
            archive_name: "smiddy-windows-x86_64.zip",
            bin_name: "smiddy.exe",
            lib_name: "smiddy_engine.dll",
            format: ArchiveFormat::Zip,
        };
        let (sb, sl) = extract_and_verify_inner(&zip_path, &base.join("good"), spec).unwrap();
        assert_eq!(fs::read(&sb).unwrap(), new_bin);
        assert_eq!(fs::read(&sl).unwrap(), new_lib);

        let bad_zip = base.join("bad.zip");
        let bad_sums = format!(
            "{}  smiddy.exe\n{}  smiddy_engine.dll\n",
            "0".repeat(64),
            sha256_bytes(new_lib)
        );
        {
            let f = File::create(&bad_zip).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
            for (name, data) in [
                ("smiddy-windows-x86_64/smiddy.exe", new_bin.as_slice()),
                ("smiddy-windows-x86_64/smiddy_engine.dll", new_lib.as_slice()),
                ("smiddy-windows-x86_64/SHA256SUMS", bad_sums.as_bytes()),
            ] {
                zw.start_file(name, opts).unwrap();
                zw.write_all(data).unwrap();
            }
            zw.finish().unwrap();
        }
        let err = extract_and_verify_inner(&bad_zip, &base.join("bad"), spec).unwrap_err();
        assert!(matches!(err, UpdateError::ShaMismatch { .. }));
        let _ = fs::remove_dir_all(&base);
    }
}
