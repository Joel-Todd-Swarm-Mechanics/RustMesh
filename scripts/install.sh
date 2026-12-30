#!/usr/bin/env sh
# RustMesh Single-Command Linux & macOS Installer / Uninstaller.
# Supports both zero-compile 1-line installation directly from GitHub Releases
# (with SHA-256 verification against SHA256SUMS.txt) and local source builds.
# Installs rustmesh-daemon, rustmesh-node, rustmesh-studio, and rustmesh-tray
# into ~/.local/bin (or --prefix <dir>).
set -eu

INSTALL_DIR="${HOME}/.local/bin"
SOURCE_DIR=""
REPO="${RUSTMESH_REPO:-joel-todd/RustMesh}"
VERSION="${RUSTMESH_VERSION:-latest}"
FROM_RELEASE=0
UNINSTALL=0
DRY_RUN=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --prefix)
            INSTALL_DIR="$2"
            shift 2
            ;;
        --source-dir)
            SOURCE_DIR="$2"
            shift 2
            ;;
        --repo)
            REPO="$2"
            shift 2
            ;;
        --version)
            VERSION="$2"
            shift 2
            ;;
        --from-release)
            FROM_RELEASE=1
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            cat <<'EOF'
Usage: install.sh [OPTIONS]
  --source-dir <dir>  Install locally built binaries instead of downloading a release
  --from-release      Force downloading prebuilt binaries from GitHub Releases
  --repo <owner/repo> GitHub repository (default: joel-todd/RustMesh)
  --version <tag>     Release tag to install (default: latest)
  --prefix <dir>      Target bin directory (default: ~/.local/bin)
  --dry-run           Print planned actions without writing files
  --uninstall         Remove installed RustMesh binaries from --prefix
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

BINARIES="rustmesh-daemon rustmesh-node rustmesh-studio rustmesh-tray"

if [ "$UNINSTALL" -eq 1 ]; then
    echo "[RustMesh] Uninstalling from ${INSTALL_DIR}..."
    if [ "$DRY_RUN" -eq 1 ]; then
        echo "[DRY-RUN] Would remove ${BINARIES} from ${INSTALL_DIR}"
        exit 0
    fi
    for b in $BINARIES; do
        rm -f "${INSTALL_DIR}/${b}" "${INSTALL_DIR}/${b}.staged"
    done
    echo "[RustMesh] Clean uninstall complete."
    exit 0
fi

# 1. Use local Cargo release binaries if run from a cloned checkout (unless --from-release)
if [ "$FROM_RELEASE" -eq 0 ] && [ -z "$SOURCE_DIR" ]; then
    if [ -f "$0" ]; then
        SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
        for cand in "${SCRIPT_DIR}/../target/release" "${SCRIPT_DIR}/bin" "${SCRIPT_DIR}"; do
            if [ -f "${cand}/rustmesh-node" ]; then
                SOURCE_DIR="$cand"
                break
            fi
        done
    fi
fi

TEMP_STAGE=""
cleanup() {
    if [ -n "$TEMP_STAGE" ] && [ -d "$TEMP_STAGE" ]; then
        rm -rf "$TEMP_STAGE"
    fi
}
trap cleanup EXIT

# 2. Download SHA-256 verified prebuilt archive from GitHub Releases
if [ -z "$SOURCE_DIR" ]; then
    OS_RAW="$(uname -s 2>/dev/null || echo unknown)"
    ARCH_RAW="$(uname -m 2>/dev/null || echo unknown)"
    case "${OS_RAW}:${ARCH_RAW}" in
        Linux:x86_64|Linux:amd64)
            TARGET="linux-x86_64"
            ;;
        Linux:aarch64|Linux:arm64)
            TARGET="linux-aarch64"
            ;;
        Darwin:arm64|Darwin:aarch64)
            TARGET="macos-aarch64"
            ;;
        *)
            echo "[RustMesh] No prebuilt binary target for ${OS_RAW}/${ARCH_RAW}. Build from source with: cargo build --release --workspace" >&2
            exit 1
            ;;
    esac

    TAG="$VERSION"
    if [ "$TAG" = "latest" ]; then
        echo "[RustMesh] Resolving latest release from ${REPO}..."
        TAG="$(curl -fsSL -H "User-Agent: RustMesh-Installer" "https://api.github.com/repos/${REPO}/releases/latest" \
            | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
        if [ -z "$TAG" ]; then
            echo "[RustMesh] Could not resolve latest release tag from GitHub." >&2
            exit 1
        fi
    else
        case "$TAG" in
            v*) ;;
            *) TAG="v${TAG}" ;;
        esac
    fi

    ARCHIVE="rustmesh-${TAG}-${TARGET}.tar.gz"
    BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
    ARCHIVE_URL="${BASE_URL}/${ARCHIVE}"
    SUMS_URL="${BASE_URL}/SHA256SUMS.txt"

    if [ "$DRY_RUN" -eq 1 ]; then
        echo "[DRY-RUN] Would download ${ARCHIVE_URL}"
        echo "[DRY-RUN] Would verify SHA-256 against ${SUMS_URL}"
        echo "[DRY-RUN] Would install binaries into ${INSTALL_DIR}"
        exit 0
    fi

    TEMP_STAGE="$(mktemp -d)"
    echo "[RustMesh] Downloading ${ARCHIVE} (${TAG})..."
    if ! curl -fsSL -H "User-Agent: RustMesh-Installer" "$ARCHIVE_URL" -o "${TEMP_STAGE}/${ARCHIVE}"; then
        echo "[RustMesh] Prebuilt archive '${ARCHIVE}' is not attached to ${TAG} yet." >&2
        echo "  Install from source in 2 minutes: git clone https://github.com/${REPO}.git && cd RustMesh && cargo build --release --workspace && ./scripts/install.sh" >&2
        exit 1
    fi
    curl -fsSL -H "User-Agent: RustMesh-Installer" "$SUMS_URL" -o "${TEMP_STAGE}/SHA256SUMS.txt"

    EXPECTED_HASH="$(awk -v f="$ARCHIVE" '$2 == f || $2 == ("*" f) { print tolower($1); exit }' "${TEMP_STAGE}/SHA256SUMS.txt")"
    if [ -z "$EXPECTED_HASH" ]; then
        echo "[RustMesh] SHA256SUMS.txt does not list '${ARCHIVE}'." >&2
        exit 1
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        ACTUAL_HASH="$(sha256sum "${TEMP_STAGE}/${ARCHIVE}" | awk '{ print tolower($1) }')"
    else
        ACTUAL_HASH="$(shasum -a 256 "${TEMP_STAGE}/${ARCHIVE}" | awk '{ print tolower($1) }')"
    fi
    if [ "$ACTUAL_HASH" != "$EXPECTED_HASH" ]; then
        echo "[RustMesh] SHA-256 mismatch for ${ARCHIVE}! Expected ${EXPECTED_HASH}, got ${ACTUAL_HASH}." >&2
        exit 1
    fi
    echo "[RustMesh] SHA-256 verified."

    mkdir -p "${TEMP_STAGE}/extracted"
    tar -xzf "${TEMP_STAGE}/${ARCHIVE}" -C "${TEMP_STAGE}/extracted"
    NODE_PATH="$(find "${TEMP_STAGE}/extracted" -type f -name 'rustmesh-node' | head -n 1)"
    if [ -z "$NODE_PATH" ]; then
        echo "[RustMesh] Archive '${ARCHIVE}' did not contain rustmesh-node." >&2
        exit 1
    fi
    SOURCE_DIR="$(dirname "$NODE_PATH")"
fi

FOUND=""
for b in $BINARIES; do
    if [ -f "${SOURCE_DIR}/${b}" ]; then
        FOUND="${FOUND} ${b}"
    fi
done

if [ -z "$FOUND" ]; then
    echo "No rustmesh-* binaries found in ${SOURCE_DIR}." >&2
    exit 1
fi

echo "[RustMesh] Installing:${FOUND} -> ${INSTALL_DIR}"
if [ "$DRY_RUN" -eq 1 ]; then
    echo "[DRY-RUN] Would create ${INSTALL_DIR} and install${FOUND}"
    exit 0
fi

mkdir -p "${INSTALL_DIR}"
IS_MACOS=0
if [ "$(uname -s 2>/dev/null || echo unknown)" = "Darwin" ]; then
    IS_MACOS=1
fi
for b in $FOUND; do
    # Remove destination file before copying so macOS Apple Silicon never hits vnode signature cache SIGKILL
    rm -f "${INSTALL_DIR}/${b}"
    cp "${SOURCE_DIR}/${b}" "${INSTALL_DIR}/${b}"
    chmod 0755 "${INSTALL_DIR}/${b}"
    if [ "$IS_MACOS" -eq 1 ]; then
        xattr -dr com.apple.quarantine "${INSTALL_DIR}/${b}" >/dev/null 2>&1 || true
        codesign --force --sign - "${INSTALL_DIR}/${b}" >/dev/null 2>&1 || true
    fi
done

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        echo "[RustMesh] Note: add '${INSTALL_DIR}' to your PATH (e.g. export PATH=\"${INSTALL_DIR}:\$PATH\")."
        ;;
esac

echo "[RustMesh] Installed cleanly to ${INSTALL_DIR}."
echo "  Next: run 'rustmesh-node doctor' or 'rustmesh-studio'."
