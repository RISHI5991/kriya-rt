#!/bin/sh
set -eu

REPO="RISHI5991/vyom-rt"
API_LATEST_URL="https://api.github.com/repos/${REPO}/releases/latest"

die() {
    printf 'Error: %s\n' "$1" >&2
    exit 1
}

# 1. Platform check: Apple Silicon macOS only.
OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" != "Darwin" ] || [ "$ARCH" != "arm64" ]; then
    die "Vyom requires macOS on Apple Silicon (Darwin arm64); detected '${OS} ${ARCH}'."
fi

# 2. Required tools check.
for cmd in curl shasum tar install; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        die "Required command '${cmd}' not found on PATH."
    fi
done

# 3. Resolve version (supports VYOM_VERSION=v0.4.0 or 0.4.0 override).
if [ -n "${VYOM_VERSION:-}" ]; then
    VERSION="${VYOM_VERSION#v}"
else
    TAG_NAME="$(
        curl -fsSL -H "Accept: application/vnd.github+json" "$API_LATEST_URL" \
            | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
            | head -n 1
    )"
    if [ -z "$TAG_NAME" ]; then
        die "Could not determine the latest release from ${API_LATEST_URL}. Set VYOM_VERSION=v0.4.0 and retry."
    fi
    VERSION="${TAG_NAME#v}"
fi

case "$VERSION" in
    *[!0-9A-Za-z._-]*)
        die "Invalid release version '${VERSION}'."
        ;;
esac

ARCHIVE="vyom-v${VERSION}-aarch64-apple-darwin.tar.gz"
CHECKSUM="${ARCHIVE}.sha256"
BASE_URL="https://github.com/${REPO}/releases/download/v${VERSION}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/vyom-install.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT HUP INT TERM

printf 'Downloading Vyom v%s (%s)...\n' "$VERSION" "$ARCHIVE"
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMP_DIR}/${ARCHIVE}" \
    || die "Failed to download ${BASE_URL}/${ARCHIVE}."
curl -fsSL "${BASE_URL}/${CHECKSUM}" -o "${TMP_DIR}/${CHECKSUM}" \
    || die "Failed to download ${BASE_URL}/${CHECKSUM}."

# 4. Fail-closed SHA-256 verification.
printf 'Verifying SHA-256 checksum...\n'
(cd "$TMP_DIR" && shasum -a 256 -c "$CHECKSUM") \
    || die "SHA-256 verification failed for ${ARCHIVE}; aborting installation."

# 5. Extract and locate binary.
tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "$TMP_DIR" \
    || die "Failed to extract ${ARCHIVE}."
if [ ! -f "${TMP_DIR}/vyom" ]; then
    die "Expected 'vyom' binary not found in ${ARCHIVE}."
fi

# 6. Choose install directory.
USED_FALLBACK=0
if [ -n "${VYOM_INSTALL_DIR:-}" ]; then
    INSTALL_DIR="$VYOM_INSTALL_DIR"
    mkdir -p "$INSTALL_DIR" || die "Could not create install directory '${INSTALL_DIR}'."
    if [ ! -w "$INSTALL_DIR" ]; then
        die "Install directory '${INSTALL_DIR}' is not writable."
    fi
elif [ -d "/usr/local/bin" ] && [ -w "/usr/local/bin" ]; then
    INSTALL_DIR="/usr/local/bin"
elif [ ! -e "/usr/local/bin" ] && [ -w "/usr/local" ]; then
    mkdir -p "/usr/local/bin"
    INSTALL_DIR="/usr/local/bin"
else
    INSTALL_DIR="${HOME}/.local/bin"
    mkdir -p "$INSTALL_DIR" || die "Could not create fallback install directory '${INSTALL_DIR}'."
    USED_FALLBACK=1
fi

install -m 0755 "${TMP_DIR}/vyom" "${INSTALL_DIR}/vyom"
chmod +x "${INSTALL_DIR}/vyom"

INSTALLED_VERSION="$("${INSTALL_DIR}/vyom" --version)" \
    || die "Installed binary failed to execute: ${INSTALL_DIR}/vyom --version"

printf '\nInstalled %s to %s/vyom\n' "$INSTALLED_VERSION" "$INSTALL_DIR"
if [ "$USED_FALLBACK" -eq 1 ]; then
    case ":${PATH}:" in
        *":${INSTALL_DIR}:"*) ;;
        *)
            printf 'Note: add %s to your PATH, e.g. export PATH="%s:$PATH"\n' "$INSTALL_DIR" "$INSTALL_DIR"
            ;;
    esac
fi

printf '\nQuick start:\n'
printf '  1. vyom serve --model mlx-community/Qwen2.5-3B-Instruct-4bit\n'
printf '  2. vyom claude\n'
printf '  3. Open http://127.0.0.1:8080/\n'
