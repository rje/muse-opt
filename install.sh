#!/usr/bin/env bash
set -euo pipefail

# Smiddy Linux x86_64 installer
# Downloads the requested (or latest) GitHub Release, verifies SHA-256 against
# SMIDDY_SHA256SUMS, and installs `smiddy` + `libsmiddy_engine.so`.
#
# Environment variables (overridden by flags):
#   SMIDDY_VERSION      Release tag (e.g. v3.2.0 or 3.2.0; default: latest)
#   SMIDDY_INSTALL_DIR  Target directory (default: $HOME/.local/bin)
#   SMIDDY_REPO         GitHub repo owner/name (default: rje/smiddy)

VERSION="${SMIDDY_VERSION:-latest}"
INSTALL_DIR="${SMIDDY_INSTALL_DIR:-$HOME/.local/bin}"
REPO="${SMIDDY_REPO:-rje/smiddy}"
ASSET_NAME="smiddy-linux-x86_64-glibc235.tar.gz"
SUMS_NAME="SMIDDY_SHA256SUMS"

usage() {
  cat <<EOF
Usage: install.sh [--version TAG] [--install-dir DIR] [--repo OWNER/REPO]

Installs smiddy + libsmiddy_engine.so from GitHub Releases with SHA-256 verification.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      VERSION="${2:?--version requires a value}"
      shift 2
      ;;
    --install-dir)
      INSTALL_DIR="${2:?--install-dir requires a value}"
      shift 2
      ;;
    --repo)
      REPO="${2:?--repo requires a value}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"
if [[ "$OS" != "Linux" ]]; then
  echo "error: install.sh only supports Linux (detected: $OS)." >&2
  case "$OS" in
    MINGW*|MSYS*|CYGWIN*)
      echo "Use install.ps1 on Windows." >&2
      ;;
  esac
  exit 1
fi
if [[ "$ARCH" != "x86_64" ]]; then
  echo "error: unsupported architecture '$ARCH' (smiddy Linux releases target x86_64)." >&2
  exit 1
fi

# Pre-flight glibc >= 2.35 check so we never overwrite an existing binary on an incompatible host.
if [[ -z "${SMIDDY_SKIP_GLIBC_CHECK:-}" ]]; then
  GLIBC_VER="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}' || ldd --version 2>&1 | head -n 1 | grep -oE '[0-9]+\.[0-9]+$' || true)"
  if [[ -n "$GLIBC_VER" ]]; then
    GLIBC_MAJ="${GLIBC_VER%%.*}"
    GLIBC_MIN="${GLIBC_VER#*.}"
    GLIBC_MIN="${GLIBC_MIN%%.*}"
    if [[ "$GLIBC_MAJ" =~ ^[0-9]+$ && "$GLIBC_MIN" =~ ^[0-9]+$ ]]; then
      if (( GLIBC_MAJ < 2 || (GLIBC_MAJ == 2 && GLIBC_MIN < 35) )); then
        echo "error: smiddy Linux releases require glibc >= 2.35 (detected: ${GLIBC_VER})." >&2
        exit 1
      fi
    fi
  fi
fi

for cmd in curl tar; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "error: required command '$cmd' not found in PATH" >&2
    exit 1
  fi
done

if command -v sha256sum >/dev/null 2>&1; then
  SHA_TOOL="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
  SHA_TOOL="shasum -a 256"
else
  echo "error: neither 'sha256sum' nor 'shasum' found in PATH" >&2
  exit 1
fi

AUTH_ARGS=()
if [[ -n "${GITHUB_TOKEN:-}" ]]; then
  AUTH_ARGS=(-H "Authorization: Bearer ${GITHUB_TOKEN}")
elif [[ -n "${GH_TOKEN:-}" ]]; then
  AUTH_ARGS=(-H "Authorization: Bearer ${GH_TOKEN}")
fi

if [[ -n "${SMIDDY_API_URL:-}" ]]; then
  API_URL="${SMIDDY_API_URL}"
elif [[ "$VERSION" == "latest" || -z "$VERSION" ]]; then
  API_URL="https://api.github.com/repos/${REPO}/releases/latest"
else
  if [[ "$VERSION" != v* && "$VERSION" != V* ]]; then
    VERSION="v${VERSION}"
  fi
  API_URL="https://api.github.com/repos/${REPO}/releases/tags/${VERSION}"
fi

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

echo "Fetching release metadata from ${API_URL}..."
RELEASE_JSON="$(curl -fsSL \
  -H "Accept: application/vnd.github+json" \
  -H "User-Agent: smiddy-installer" \
  "${AUTH_ARGS[@]}" \
  "$API_URL")"

TAG="$(python3 -c 'import json,sys; print(json.load(sys.stdin)["tag_name"])' <<<"$RELEASE_JSON" 2>/dev/null || \
  sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' <<<"$RELEASE_JSON" | head -n 1)"

if [[ -z "$TAG" ]]; then
  echo "error: failed to parse tag_name from GitHub release response" >&2
  exit 1
fi

BASE_URL="${SMIDDY_RELEASE_BASE_URL:-https://github.com/${REPO}/releases/download/${TAG}}"
echo "Installing smiddy ${TAG} into ${INSTALL_DIR}..."

curl -fsSL -H "User-Agent: smiddy-installer" "${AUTH_ARGS[@]}" \
  -o "${TMP_DIR}/${SUMS_NAME}" "${BASE_URL}/${SUMS_NAME}"
curl -fsSL -H "User-Agent: smiddy-installer" "${AUTH_ARGS[@]}" \
  -o "${TMP_DIR}/${ASSET_NAME}" "${BASE_URL}/${ASSET_NAME}"

EXPECTED_SHA="$(awk -v name="$ASSET_NAME" '{f=$2; sub(/^\*/, "", f); if (f == name) {print tolower($1); exit}}' "${TMP_DIR}/${SUMS_NAME}")"
if [[ -z "$EXPECTED_SHA" ]]; then
  echo "error: missing SHA-256 entry for '${ASSET_NAME}' in ${SUMS_NAME}" >&2
  exit 1
fi

ACTUAL_SHA="$($SHA_TOOL "${TMP_DIR}/${ASSET_NAME}" | awk '{print tolower($1)}')"
if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
  echo "error: SHA-256 mismatch for ${ASSET_NAME}: expected ${EXPECTED_SHA}, got ${ACTUAL_SHA}" >&2
  exit 1
fi
echo "Verified SHA-256 for ${ASSET_NAME} (${ACTUAL_SHA:0:12}...)"

EXTRACT_DIR="${TMP_DIR}/extracted"
mkdir -p "$EXTRACT_DIR"
tar -xzf "${TMP_DIR}/${ASSET_NAME}" -C "$EXTRACT_DIR"

BIN_SRC="$(find "$EXTRACT_DIR" -maxdepth 2 -type f -name smiddy | head -n 1)"
LIB_SRC="$(find "$EXTRACT_DIR" -maxdepth 2 -type f -name libsmiddy_engine.so | head -n 1)"
if [[ -z "$BIN_SRC" || -z "$LIB_SRC" ]]; then
  echo "error: archive did not contain expected smiddy and libsmiddy_engine.so" >&2
  exit 1
fi

mkdir -p "$INSTALL_DIR"
STAGING_LIB="${INSTALL_DIR}/.libsmiddy_engine.so.tmp.$$"
STAGING_BIN="${INSTALL_DIR}/.smiddy.tmp.$$"
cp -f "$LIB_SRC" "$STAGING_LIB"
cp -f "$BIN_SRC" "$STAGING_BIN"
chmod 755 "$STAGING_LIB" "$STAGING_BIN"
mv -f "$STAGING_LIB" "${INSTALL_DIR}/libsmiddy_engine.so"
mv -f "$STAGING_BIN" "${INSTALL_DIR}/smiddy"

INSTALLED_VER="$("${INSTALL_DIR}/smiddy" --version)"
echo "Installed: ${INSTALLED_VER}"
echo "  binary: ${INSTALL_DIR}/smiddy"
echo "  engine: ${INSTALL_DIR}/libsmiddy_engine.so"

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac

echo ""
echo "Quickstart:"
echo "  smiddy serve glimmer15"
