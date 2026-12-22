#!/usr/bin/env sh
# RustMesh Single-Command Linux & macOS Installer / Uninstaller.
# Installs rustmesh-daemon, rustmesh-node, rustmesh-studio, and rustmesh-tray
# into ~/.local/bin (or --prefix <dir>), with --dry-run and --uninstall support.
set -eu

INSTALL_DIR="${HOME}/.local/bin"
SOURCE_DIR=""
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
Usage: install.sh [--source-dir <dir>] [--prefix <dir>] [--dry-run] [--uninstall]
  --source-dir <dir>  Directory containing built rustmesh-* binaries (default: ../target/release)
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

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
if [ -z "$SOURCE_DIR" ]; then
    for cand in "${SCRIPT_DIR}/../target/release" "${SCRIPT_DIR}/bin" "${SCRIPT_DIR}"; do
        if [ -f "${cand}/rustmesh-node" ]; then
            SOURCE_DIR="$cand"
            break
        fi
    done
fi

if [ -z "$SOURCE_DIR" ] || [ ! -d "$SOURCE_DIR" ]; then
    echo "Could not locate built RustMesh release binaries. Run 'cargo build --release --workspace' first or pass --source-dir <dir>." >&2
    exit 1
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
