#!/usr/bin/env bash
# RustMesh v2.3.0 One-Click Persistent macOS Apple Silicon USB Setup (Finder Double-Clickable)
# Stages rustmesh-node + multi-route ticket into ~/Library/Application Support/RustMesh,
# installs ~/Library/LaunchAgents/com.rustmesh.node.plist (RunAtLoad + KeepAlive + ThrottleInterval=2),
# and starts contributing Metal / TB5 RDMA compute immediately across every reboot.

set -euo pipefail

USB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOIN_SH="${USB_ROOT}/join-rustmesh.sh"

if [[ ! -f "$JOIN_SH" ]]; then
  echo "ERROR: Missing ${JOIN_SH}"
  exit 1
fi

chmod +x "$JOIN_SH" 2>/dev/null || true
bash "$JOIN_SH" --install-autostart "$@"
echo ""
echo "[OK] RustMesh macOS LaunchAgent is active and persists across reboots."
echo "     You may safely eject the USB drive and close this window."
