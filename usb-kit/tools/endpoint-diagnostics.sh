#!/usr/bin/env bash
# RustMesh v2.3.0 Full Endpoint Management Diagnostics & OOB Profile Generator (Linux / macOS)
set -euo pipefail

export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/Applications/Tailscale.app/Contents/MacOS:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

HOST_NAME="$(hostname)"
OS_NAME="$(uname -s | tr '[:upper:]' '[:lower:]')"
TAILSCALE_BIN=""
if command -v tailscale >/dev/null 2>&1; then
  TAILSCALE_BIN="$(command -v tailscale)"
elif [[ -x "/Applications/Tailscale.app/Contents/MacOS/Tailscale" ]]; then
  TAILSCALE_BIN="/Applications/Tailscale.app/Contents/MacOS/Tailscale"
fi
TAILSCALE_IP=""
if [[ -n "$TAILSCALE_BIN" ]]; then
  TAILSCALE_IP="$("$TAILSCALE_BIN" ip -4 2>/dev/null | head -n 1 || true)"
fi

LAN_IP=""
if command -v ip >/dev/null 2>&1; then
  LAN_IP="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") {print $(i+1); exit}}' || true)"
elif command -v ipconfig >/dev/null 2>&1; then
  DEFAULT_IF=""
  if command -v route >/dev/null 2>&1; then
    DEFAULT_IF="$(route -n get default 2>/dev/null | awk '/interface:/{print $2; exit}' || true)"
  fi
  for iface in ${DEFAULT_IF:+"$DEFAULT_IF"} en0 en1 en2 en3 en4 en5 en6 en7 en8 bridge0; do
    cand_ip="$(ipconfig getifaddr "$iface" 2>/dev/null || true)"
    if [[ -n "$cand_ip" ]]; then
      LAN_IP="$cand_ip"
      break
    fi
  done
fi

SSH_LISTENING="false"
if (ss -lnt 2>/dev/null | grep -q ':22 ') || (netstat -an 2>/dev/null | grep -E '[.:]22[[:space:]]+.*LISTEN' >/dev/null 2>&1); then
  SSH_LISTENING="true"
fi

echo "========================================================================"
echo "  RUSTMESH v2.3.0 ENDPOINT DIAGNOSTICS (${HOST_NAME} / ${OS_NAME})"
echo "========================================================================"
echo "LAN IP          : ${LAN_IP:-unknown}"
echo "Tailscale IP    : ${TAILSCALE_IP:-not_connected}"
echo "SSH 22 Open     : ${SSH_LISTENING}"
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU      : $(nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,temperature.gpu --format=csv,noheader 2>/dev/null | head -n 1)"
elif [[ "$OS_NAME" == "darwin" ]]; then
  echo "Apple Silicon   : $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo macOS)"
fi
echo ""
OS_FAMILY="$OS_NAME"
if [[ "$OS_FAMILY" == "darwin" ]]; then OS_FAMILY="macos"; fi
echo "Ready-to-import RustMesh Studio OOB Recovery Profile JSON:"
cat <<EOF
{
  "node_id": "$(echo "$HOST_NAME" | tr '[:upper:]' '[:lower:]')",
  "host_ip": "${LAN_IP}",
  "tailscale_ip": "${TAILSCALE_IP}",
  "os_family": "${OS_FAMILY}",
  "ssh_user": "$(whoami)",
  "ssh_port": 22,
  "allow_auto_rejoin": true
}
EOF

USB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for cand in \
  "${USB_ROOT}/linux/rustmesh-node" \
  "${USB_ROOT}/macos/rustmesh-node" \
  "${XDG_DATA_HOME:-${HOME}/.local/share}/rustmesh/bin/rustmesh-node" \
  "${HOME}/Library/Application Support/RustMesh/node/rustmesh-node" \
  "${HOME}/.local/bin/rustmesh-node" \
  "/opt/homebrew/bin/rustmesh-node" \
  "/usr/local/bin/rustmesh-node"; do
  if [[ -x "$cand" ]]; then
    echo ""
    "$cand" doctor || true
    break
  fi
done
