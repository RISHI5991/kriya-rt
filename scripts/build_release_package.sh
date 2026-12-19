#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_VERSION="$(awk -F'"' '/^version[[:space:]]*=/{print $2; exit}' "${WORKSPACE_ROOT}/Cargo.toml")"
RAW_VERSION="${1:-${DEFAULT_VERSION}}"
VERSION="${RAW_VERSION#v}"
DIST_DIR="${WORKSPACE_ROOT}/dist"
PKG_NAME="vyom-v${VERSION}-aarch64-apple-darwin"
STAGING_DIR="${DIST_DIR}/${PKG_NAME}"
MAX_BINARY_BYTES=$((25 * 1024 * 1024))

echo "=========================================================================="
echo " Building Vyom v${VERSION} Release Package for aarch64-apple-darwin"
echo "=========================================================================="

cd "${WORKSPACE_ROOT}"

echo "==> Compiling release binary with --locked..."
cargo build --release --locked --target aarch64-apple-darwin -p vyom-server --bin vyom

rm -rf "${STAGING_DIR}"
mkdir -p "${STAGING_DIR}"

cp "${WORKSPACE_ROOT}/target/aarch64-apple-darwin/release/vyom" "${STAGING_DIR}/vyom"
cp "${WORKSPACE_ROOT}/README.md" "${STAGING_DIR}/README.md"
cp "${WORKSPACE_ROOT}/LICENSE" "${STAGING_DIR}/LICENSE"

echo "==> Stripping symbols and applying ad-hoc macOS code signature..."
strip "${STAGING_DIR}/vyom"
chmod 0755 "${STAGING_DIR}/vyom"
codesign --force --sign - "${STAGING_DIR}/vyom"

echo "==> Validating architecture, signature, size, and --version..."
file "${STAGING_DIR}/vyom" | grep -E "arm64|aarch64" >/dev/null || {
    echo "ERROR: vyom binary is not arm64 architecture" >&2
    exit 1
}
codesign -v --strict "${STAGING_DIR}/vyom" || {
    echo "ERROR: ad-hoc codesign verification failed" >&2
    exit 1
}

BIN_BYTES="$(wc -c < "${STAGING_DIR}/vyom" | tr -d '[:space:]')"
echo "    Binary size: ${BIN_BYTES} bytes (limit: ${MAX_BINARY_BYTES} bytes)"
if [ "${BIN_BYTES}" -ge "${MAX_BINARY_BYTES}" ]; then
    echo "ERROR: stripped binary (${BIN_BYTES} bytes) exceeds 25 MB budget" >&2
    exit 1
fi

BIN_VERSION="$("${STAGING_DIR}/vyom" --version)"
EXPECTED_VERSION="vyom ${VERSION}"
if [ "${BIN_VERSION}" != "${EXPECTED_VERSION}" ]; then
    echo "ERROR: expected '${EXPECTED_VERSION}', got '${BIN_VERSION}'" >&2
    exit 1
fi
echo "    Version check: ${BIN_VERSION}"

mkdir -p "${DIST_DIR}"
echo "==> Creating flat tarball ${PKG_NAME}.tar.gz..."
tar -C "${STAGING_DIR}" -czf "${DIST_DIR}/${PKG_NAME}.tar.gz" vyom README.md LICENSE

(
    cd "${DIST_DIR}"
    shasum -a 256 "${PKG_NAME}.tar.gz" > "${PKG_NAME}.tar.gz.sha256"
    shasum -a 256 -c "${PKG_NAME}.tar.gz.sha256"
    echo "==> Tarball contents:"
    tar -tzf "${PKG_NAME}.tar.gz"
)

rm -rf "${STAGING_DIR}"

echo "=========================================================================="
echo " Package successfully built at:"
echo "   ${DIST_DIR}/${PKG_NAME}.tar.gz"
echo " SHA256 Checksum:"
cat "${DIST_DIR}/${PKG_NAME}.tar.gz.sha256"
echo "=========================================================================="
