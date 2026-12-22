#!/usr/bin/env bash
# RustMesh v2.3.0 One-Click Persistent Linux USB Setup (99.9% Uptime Boot Persistence)
# Automatically installs a persistent systemd compute node service that starts on PC boot
# and auto-restarts forever on crash (Restart=always, StartLimitIntervalSec=0).
# Uses system systemd (/etc/systemd/system) when root or sudo is available, otherwise
# falls back cleanly to rootless systemd --user + loginctl enable-linger.

set -euo pipefail

USB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOIN_SH="${USB_ROOT}/join-rustmesh.sh"

if [[ ! -f "$JOIN_SH" ]]; then
  echo "ERROR: Missing ${JOIN_SH}"
  exit 1
fi

chmod +x "$JOIN_SH" "${USB_ROOT}/tools/endpoint-diagnostics.sh" 2>/dev/null || true

# Optional: pass --enable-remote-admin to enable OpenSSH (22) and allow QUIC 11436/udp on UFW/firewalld
ENABLE_ADMIN="false"
FORWARD_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--enable-remote-admin" ]]; then
    ENABLE_ADMIN="true"
  else
    FORWARD_ARGS+=("$arg")
  fi
done

if [[ "$ENABLE_ADMIN" == "true" ]]; then
  echo "[Linux One-Click] Enabling optional OpenSSH & LAN/Tailscale QUIC firewall rules..."
  if command -v systemctl >/dev/null 2>&1; then
    for ssh_unit in ssh.service sshd.service; do
      if systemctl cat "$ssh_unit" >/dev/null 2>&1; then
        sudo systemctl enable --now "$ssh_unit" 2>/dev/null || true
        break
      fi
    done
  fi
  if command -v ufw >/dev/null 2>&1; then
    for cidr in 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 169.254.0.0/16 100.64.0.0/10; do
      sudo ufw allow from "$cidr" to any port 22 proto tcp 2>/dev/null || true
      sudo ufw allow from "$cidr" to any port 11436 proto udp 2>/dev/null || true
    done
  elif command -v firewall-cmd >/dev/null 2>&1; then
    for cidr in 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 169.254.0.0/16 100.64.0.0/10; do
      sudo firewall-cmd --permanent --add-rich-rule="rule family='ipv4' source address='${cidr}' port port='22' protocol='tcp' accept" 2>/dev/null || true
      sudo firewall-cmd --permanent --add-rich-rule="rule family='ipv4' source address='${cidr}' port port='11436' protocol='udp' accept" 2>/dev/null || true
    done
    sudo firewall-cmd --reload 2>/dev/null || true
  fi
fi

if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
  exec bash "$JOIN_SH" --install-autostart ${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}
elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
  exec bash "$JOIN_SH" --install-autostart ${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}
elif command -v systemctl >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1; then
  echo "[Linux One-Click] Installing rootless persistent systemd --user service (+ linger on boot)..."
  exec bash "$JOIN_SH" --install-user-service ${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}
else
  echo "[Linux One-Click] Installing persistent system systemd service (may prompt for sudo once)..."
  exec bash "$JOIN_SH" --install-autostart ${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}
fi
