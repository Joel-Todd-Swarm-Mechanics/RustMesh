#!/usr/bin/env bash
# Universal Plug-and-Play Linux & macOS (Apple Silicon) USB Launcher for RustMesh
# Supports:
#   - Any local subnet (10.x, 172.16-31.x, 192.168.x, 169.254.x) AND Tailscale WAN (MTU 1200 + PMTUD)
#   - All 14 cross-vendor GPU families via `rustmesh-node tune --json`:
#       NVIDIA Blackwell -> Pascal + CMP compute cards (CUDA / MIT nvdriver nvidia_rs / gpu-unlock / BAR1 P2P),
#       AMD RDNA 2-4 / Strix Halo 128 GB UMA / CDNA 3-4 (ROCm / RADV Vulkan),
#       Intel Arc Battlemage & Alchemist (xe / SYCL / ReBAR),
#       macOS Apple Silicon M1-M5 (Metal / MLX / Thunderbolt 5 RDMA JACCL)
#   - Permanent Auto-Start:
#       ./join-rustmesh.sh --install-autostart       (system systemd on Linux / LaunchAgent on macOS)
#       ./join-rustmesh.sh --install-user-service    (rootless user systemd on Linux, no sudo required)

set -euo pipefail

export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/Applications/Tailscale.app/Contents/MacOS:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

USB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OS_TYPE="$(uname -s)"
MAX_VRAM_PCT="${RUSTMESH_MAX_VRAM_PCT:-0}"
RPC_PORT="${RUSTMESH_RPC_PORT:-50052}"
TICKET_FILE=""
NODE_NAME=""
INSTALL_AUTOSTART=0
INSTALL_USER_SERVICE=0
PROBE_ONLY=0
TUNE_ONLY=0
DRY_RUN=0

usage() {
  cat <<'EOF'
RustMesh Universal Linux & macOS Compute Node Launcher

Usage:
  ./join-rustmesh.sh [options]

Options:
  --ticket-file <path>      Path to join-ticket.txt or rustmesh-ticket.txt
  --max-vram-pct <30-95>    Override auto-tuned VRAM/UMA safety cap
  --rpc-port <port>         Loopback rpc-server port (default: 50052)
  --name <alias>            Friendly node alias shown in RustMesh Studio
  --install-autostart       Install persistent auto-start (systemd on Linux, LaunchAgent on macOS)
  --install-user-service    Install rootless user systemd service on Linux (~/.config/systemd/user + linger)
  --no-persist              Run portable foreground session only (do not install boot service)
  --probe-only              Run hardware tune + bottleneck audit and exit
  --tune-only               Print matched GPU driver/firmware & performance estimate and exit
  --dry-run                 Validate environment & print exact launch/service plan without executing
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ticket-file) TICKET_FILE="$2"; shift 2 ;;
    --max-vram-pct) MAX_VRAM_PCT="$2"; shift 2 ;;
    --rpc-port) RPC_PORT="$2"; shift 2 ;;
    --name) NODE_NAME="$2"; shift 2 ;;
    --install-systemd|--install-autostart|--persist) INSTALL_AUTOSTART=1; shift ;;
    --install-user-service) INSTALL_USER_SERVICE=1; shift ;;
    --no-persist) INSTALL_AUTOSTART=0; INSTALL_USER_SERVICE=0; shift ;;
    --probe-only) PROBE_ONLY=1; shift ;;
    --tune-only) TUNE_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown flag: $1"; usage; exit 1 ;;
  esac
done

echo "============================================================"
echo "  RUSTMESH COMPUTE NODE - UNIVERSAL UNIX LAUNCHER"
echo "============================================================"

local_usb_stage_dir() {
  if [[ "$OS_TYPE" == "Darwin" ]]; then
    echo "${HOME}/Library/Application Support/RustMesh/node"
  else
    echo "${XDG_DATA_HOME:-${HOME}/.local/share}/rustmesh/bin"
  fi
}

xml_escape() {
  printf '%s' "$1" | sed \
    -e 's/&/\&amp;/g' \
    -e 's/</\&lt;/g' \
    -e 's/>/\&gt;/g' \
    -e 's/"/\&quot;/g' \
    -e "s/'/\&apos;/g"
}

stage_exec_atomic() {
  local src="$1"
  local dst="$2"
  local dst_dir DEST_TMP
  dst_dir="$(dirname "$dst")"
  mkdir -p "$dst_dir"
  DEST_TMP="${dst}.tmp.$$"
  rm -f "$DEST_TMP"
  cp "$src" "$DEST_TMP"
  chmod 0755 "$DEST_TMP" 2>/dev/null || true
  if [[ "$OS_TYPE" == "Darwin" ]]; then
    xattr -dr com.apple.quarantine "$DEST_TMP" 2>/dev/null || true
    (codesign --verify --strict "$DEST_TMP" >/dev/null 2>&1 || codesign --force --sign - "$DEST_TMP" >/dev/null 2>&1 || true)
    rm -f "$dst"
  fi
  mv -f "$DEST_TMP" "$dst"
}

stage_sibling_shared_libs() {
  local src_dir="$1"
  local dst_dir="$2"
  [[ -d "$src_dir" ]] || return 0
  mkdir -p "$dst_dir"
  local f base dst
  for f in "$src_dir"/*.so "$src_dir"/*.so.* "$src_dir"/*.dylib "$src_dir"/*.metallib; do
    [[ -e "$f" || -L "$f" ]] || continue
    base="$(basename "$f")"
    dst="${dst_dir}/${base}"
    if [[ "$f" != "$dst" ]]; then
      rm -f "$dst"
      if [[ -L "$f" ]]; then
        cp -P "$f" "$dst"
      else
        cp "$f" "$dst"
        chmod 0755 "$dst" 2>/dev/null || true
      fi
    elif [[ ! -L "$dst" ]]; then
      chmod 0755 "$dst" 2>/dev/null || true
    fi
  done
  if [[ "$OS_TYPE" == "Darwin" ]]; then
    xattr -dr com.apple.quarantine "$dst_dir" 2>/dev/null || true
    for dylib in "$dst_dir"/*.dylib; do
      [[ -f "$dylib" && ! -L "$dylib" ]] || continue
      (codesign --verify --strict "$dylib" >/dev/null 2>&1 || codesign --force --sign - "$dylib" >/dev/null 2>&1 || true)
    done
  fi
}

find_node_bin() {
  local sub="linux"
  [[ "$OS_TYPE" == "Darwin" ]] && sub="macos"
  local arch_raw arch_norm
  arch_raw="$(uname -m)"
  case "$arch_raw" in
    arm64|aarch64) arch_norm="aarch64" ;;
    amd64|x86_64)  arch_norm="x86_64" ;;
    *)             arch_norm="$arch_raw" ;;
  esac
  local stage_dir
  stage_dir="$(local_usb_stage_dir)"
  # 1. USB-bundled node binary (prefers arch-matched binary; handles FAT32/exFAT `noexec` and `0644` mounts automatically)
  for cand in \
    "${USB_ROOT}/${sub}/rustmesh-node-${arch_norm}" \
    "${USB_ROOT}/${sub}/rustmesh-node-${arch_raw}" \
    "${USB_ROOT}/${sub}/rustmesh-node" \
    "${USB_ROOT}/rustmesh-node"; do
    if [[ -n "$cand" && -f "$cand" ]]; then
      if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "$cand"
        return 0
      fi
      local staged="${stage_dir}/rustmesh-node"
      stage_exec_atomic "$cand" "$staged"
      echo "$staged"
      return 0
    fi
  done
  # 2. Locally staged or system-installed node binary
  for cand in \
    "${stage_dir}/rustmesh-node" \
    "${HOME}/.local/bin/rustmesh-node" \
    "/opt/homebrew/bin/rustmesh-node" \
    "/usr/local/bin/rustmesh-node" \
    "$(command -v rustmesh-node 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

find_rpc_bin() {
  local sub="linux"
  [[ "$OS_TYPE" == "Darwin" ]] && sub="macos"
  local stage_dir
  stage_dir="$(local_usb_stage_dir)"
  # 1. USB-bundled rpc-server + shared libs (handles FAT32/exFAT `noexec` / `0644` mounts)
  for cand in \
    "${USB_ROOT}/${sub}/cuda/ggml-rpc-server" \
    "${USB_ROOT}/${sub}/engine/ggml-rpc-server" \
    "${USB_ROOT}/${sub}/ggml-rpc-server" \
    "${USB_ROOT}/${sub}/vulkan/ggml-rpc-server" \
    "${USB_ROOT}/${sub}/cuda/rpc-server" \
    "${USB_ROOT}/${sub}/engine/rpc-server" \
    "${USB_ROOT}/${sub}/rpc-server" \
    "${USB_ROOT}/${sub}/vulkan/rpc-server"; do
    if [[ -n "$cand" && -f "$cand" ]]; then
      if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "$cand"
        return 0
      fi
      local base_name staged_rpc
      base_name="$(basename "$cand")"
      staged_rpc="${stage_dir}/${base_name}"
      stage_exec_atomic "$cand" "$staged_rpc"
      stage_sibling_shared_libs "$(dirname "$cand")" "$stage_dir"
      echo "$staged_rpc"
      return 0
    fi
  done
  # 2. Locally staged or system/Homebrew rpc-server
  for cand in \
    "${stage_dir}/ggml-rpc-server" \
    "${stage_dir}/rpc-server" \
    "${HOME}/Library/Application Support/RustMesh/engine/ggml-rpc-server" \
    "${HOME}/Library/Application Support/RustMesh/engine/rpc-server" \
    "${XDG_DATA_HOME:-${HOME}/.local/share}/rustmesh/engine/ggml-rpc-server" \
    "${XDG_DATA_HOME:-${HOME}/.local/share}/rustmesh/engine/rpc-server" \
    "/opt/homebrew/bin/ggml-rpc-server" \
    "/opt/homebrew/bin/rpc-server" \
    "/usr/local/bin/ggml-rpc-server" \
    "/usr/local/bin/rpc-server" \
    "$(command -v ggml-rpc-server 2>/dev/null || true)" \
    "$(command -v rpc-server 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

resolve_ticket_file() {
  if [[ -n "$TICKET_FILE" && -f "$TICKET_FILE" ]]; then
    echo "$TICKET_FILE"
    return 0
  fi
  for cand in "${USB_ROOT}/join-ticket.txt" "${USB_ROOT}/rustmesh-ticket.txt"; do
    if [[ -f "$cand" ]]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

NODE_BIN="$(find_node_bin || true)"
if [[ -z "$NODE_BIN" ]]; then
  if command -v cargo >/dev/null 2>&1 && [[ -f "${USB_ROOT}/Cargo.toml" ]]; then
    echo "[1/5] Building rustmesh-node locally via Cargo..."
    if [[ "$DRY_RUN" -eq 0 ]]; then
      (cd "$USB_ROOT" && cargo build --release -p rustmesh_node)
    fi
    NODE_BIN="${USB_ROOT}/target/release/rustmesh-node"
  else
    echo "ERROR: Native binary '${USB_ROOT}/linux/rustmesh-node' (or macos/rustmesh-node) not found."
    echo "Build once with: cargo build --release -p rustmesh_node"
    exit 1
  fi
fi

if [[ "$TUNE_ONLY" -eq 1 ]]; then
  exec "$NODE_BIN" tune
fi

# [1/5] Single-source-of-truth 14-family hardware auto-tuning via `rustmesh-node tune --json`
AUTO_ENV_LINES=()
TUNE_JSON="$("$NODE_BIN" tune --json 2>/dev/null || true)"
if [[ -n "$TUNE_JSON" ]]; then
  if [[ "$MAX_VRAM_PCT" -eq 0 ]]; then
    PARSED_CAP="$(printf '%s\n' "$TUNE_JSON" | sed -n 's/.*"max_safe_vram_pct":[[:space:]]*\([0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
    if [[ -n "$PARSED_CAP" ]]; then
      MAX_VRAM_PCT="$PARSED_CAP"
    fi
  fi
  # Extract env_vars key/value pairs without requiring jq or python3
  IN_ENV=0
  while IFS= read -r line; do
    if [[ "$line" == *'"env_vars": {'* ]]; then
      IN_ENV=1
      continue
    fi
    if [[ "$IN_ENV" -eq 1 ]]; then
      if [[ "$line" == *'}'* ]]; then
        IN_ENV=0
        continue
      fi
      k="$(printf '%s\n' "$line" | sed -n 's/^[[:space:]]*"\([^"]*\)"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')"
      v="$(printf '%s\n' "$line" | sed -n 's/^[[:space:]]*"\([^"]*\)"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\2/p')"
      if [[ -n "$k" ]]; then
        export "${k}=${v}"
        AUTO_ENV_LINES+=("${k}=${v}")
      fi
    fi
  done <<< "$TUNE_JSON"
fi

if [[ "$MAX_VRAM_PCT" -eq 0 ]]; then
  if [[ "$OS_TYPE" == "Darwin" ]]; then
    MAX_VRAM_PCT=75
  else
    MAX_VRAM_PCT=90
  fi
fi

RPC_BIN="$(find_rpc_bin || true)"
echo "[1/5] Node binary : ${NODE_BIN} (Auto VRAM/UMA cap: ${MAX_VRAM_PCT}%)"
if [[ -n "$RPC_BIN" ]]; then
  export RUSTMESH_RPC_SERVER_BIN="$RPC_BIN"
  AUTO_ENV_LINES+=("RUSTMESH_RPC_SERVER_BIN=${RPC_BIN}")
  echo "[1/5] RPC backend : ${RPC_BIN} (loopback-only 127.0.0.1, tunneled via QUIC TLS 1.3)"
else
  echo "[1/5] RPC backend : not bundled (joins cleanly in OpenAI/telemetry peer mode unless rpc-server is on PATH)"
fi

echo "[2/5] Checking Network, Tailscale Remote Mesh & External GPU Driver Telemetry..."
if [[ "$OS_TYPE" == "Linux" ]]; then
  for nic in /sys/class/net/*; do
    [[ -e "$nic" ]] || continue
    iface="$(basename "$nic")"
    [[ "$iface" == "lo" || "$iface" == docker* || "$iface" == veth* || "$iface" == tailscale* ]] && continue
    state="$(cat "$nic/operstate" 2>/dev/null || echo down)"
    if [[ "$state" == "up" ]]; then
      speed="$(cat "$nic/speed" 2>/dev/null || echo unknown)"
      echo "      - ${iface}: ${speed} Mbps"
      if [[ "$speed" == "100" ]]; then
        echo "        WARNING: 100 Mbps legacy Cat 5 detected. Swap to Cat 5e/6 for 10x faster loads."
      fi
    fi
  done
fi

TAILSCALE_BIN=""
if command -v tailscale >/dev/null 2>&1; then
  TAILSCALE_BIN="$(command -v tailscale)"
elif [[ -x "/Applications/Tailscale.app/Contents/MacOS/Tailscale" ]]; then
  TAILSCALE_BIN="/Applications/Tailscale.app/Contents/MacOS/Tailscale"
fi
if [[ -n "$TAILSCALE_BIN" ]]; then
  TS_IP="$("$TAILSCALE_BIN" ip -4 2>/dev/null | head -n 1 || true)"
  if [[ "$TS_IP" == 100.* ]]; then
    echo "      - Tailscale Remote Mesh: CONNECTED (${TS_IP}, outside-LAN QUIC MTU 1200 + PMTUD safe)"
  else
    echo "      - Tailscale installed (signed out; run 'sudo tailscale up' only if joining across external networks)"
  fi
else
  echo "      - Tailscale not installed (optional for remote WAN join: https://tailscale.com/download)"
fi

if [[ "$OS_TYPE" == "Linux" ]]; then
  if [[ -d /sys/module/nvidia_rs ]]; then
    NV_UNLOCK_ADA="$(cat /sys/module/nvidia_rs/parameters/unlock_ada_tensor 2>/dev/null || echo 0)"
    NV_UNLOCK_ALIAS="$(cat /sys/module/nvidia_rs/parameters/unlock_tensor_fp32_acc 2>/dev/null || echo 0)"
    NV_UNLOCK="$NV_UNLOCK_ADA"
    if [[ "$NV_UNLOCK" == "0" || "$NV_UNLOCK" == "N" || -z "$NV_UNLOCK" ]]; then
      NV_UNLOCK="$NV_UNLOCK_ALIAS"
    fi
    NV_V100="$(cat /sys/module/nvidia_rs/parameters/v100_hbm_ndiv 2>/dev/null || echo 0)"
    if [[ "$NV_V100" == "0" || -z "$NV_V100" ]]; then
      NV_V100="$(cat /sys/module/nvidia_rs/parameters/v100_hbm_ndiv_map 2>/dev/null || echo n/a)"
    fi
    NV_P2P="$(cat /sys/module/nvidia_rs/parameters/dyn_bar1_p2p 2>/dev/null || cat /sys/module/nvidia_rs/parameters/RMDynBar1P2PEnable 2>/dev/null || echo 0)"
    NV_FORCE_P2P="$(cat /sys/module/nvidia_rs/parameters/force_p2p 2>/dev/null || echo n/a)"
    NV_HWMON="no"
    for h in /sys/class/hwmon/hwmon*; do
      if [[ "$(cat "$h/name" 2>/dev/null || true)" == "nvdriver" ]]; then
        NV_HWMON="yes"
        break
      fi
    done
    echo "      - External MIT nvdriver (nvidia_rs.ko): ACTIVE (tensor_unlock=${NV_UNLOCK}, v100_hbm_ndiv=${NV_V100}, dyn_bar1_p2p=${NV_P2P}, force_p2p=${NV_FORCE_P2P}, hwmon=${NV_HWMON})"
  elif [[ -d /sys/module/gpu_unlock ]] || grep -q '^gpu_unlock ' /proc/modules 2>/dev/null; then
    echo "      - External GPL-2.0 gpu_unlock: ACTIVE (full-rate FP16/BF16 Tensor prefill detected)"
  fi
  if [[ -d /sys/module/nvidia_rs_peermem ]]; then
    echo "      - External nvidia_rs_peermem RDMA: ACTIVE"
  fi
elif [[ "$OS_TYPE" == "Darwin" ]]; then
  WIRED_LIM="$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo default)"
  echo "      - macOS Apple Silicon Metal UMA (iogpu.wired_limit_mb=${WIRED_LIM}, safe cap=${MAX_VRAM_PCT}%)"
fi

echo "[3/5] Running RustMesh Hardware Tuning & Bottleneck Audit..."
if [[ -x "$NODE_BIN" ]]; then
  "$NODE_BIN" tune || true
  "$NODE_BIN" audit --max-vram-pct "$MAX_VRAM_PCT" || true
elif [[ "$DRY_RUN" -eq 1 ]]; then
  echo "      [DRY-RUN] Skipping direct execution of un-staged '${NODE_BIN}' on non-executable USB mount."
else
  "$NODE_BIN" tune
  "$NODE_BIN" audit --max-vram-pct "$MAX_VRAM_PCT"
fi
echo "      Deep chassis/BIOS/CPU/RAM/SSD inventory syncs automatically over Encrypted QUIC (11436)."
[[ "$PROBE_ONLY" -eq 1 ]] && exit 0

RESOLVED_TICKET="$(resolve_ticket_file || true)"

if [[ "$INSTALL_AUTOSTART" -eq 1 || "$INSTALL_USER_SERVICE" -eq 1 ]]; then
  if [[ -z "$RESOLVED_TICKET" ]]; then
    echo "ERROR: Auto-start installation requires join-ticket.txt or rustmesh-ticket.txt in ${USB_ROOT} (or pass --ticket-file)."
    exit 1
  fi
  if [[ "$OS_TYPE" == "Darwin" ]]; then
    CUR_UID="$(id -u)"
    if [[ "$CUR_UID" -eq 0 ]]; then
      INSTALL_DIR="/Library/Application Support/RustMesh/node"
      PLIST_DIR="/Library/LaunchDaemons"
      PLIST="${PLIST_DIR}/com.rustmesh.node.plist"
    else
      INSTALL_DIR="${HOME}/Library/Application Support/RustMesh/node"
      PLIST_DIR="${HOME}/Library/LaunchAgents"
      PLIST="${PLIST_DIR}/com.rustmesh.node.plist"
    fi
    echo "[launchd] Installing macOS Apple Silicon Auto-Start service to ${INSTALL_DIR}..."
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[DRY-RUN] Would stage binary, ticket, and write ${PLIST} (MaxVramPct=${MAX_VRAM_PCT}, Name=${NODE_NAME:-auto})"
      exit 0
    fi
    mkdir -p "$INSTALL_DIR" "$PLIST_DIR"
    stage_exec_atomic "$NODE_BIN" "${INSTALL_DIR}/rustmesh-node"
    RPC_XML=""
    RPC_FALLBACK_ARGS=()
    if [[ -n "$RPC_BIN" ]]; then
      stage_exec_atomic "$RPC_BIN" "${INSTALL_DIR}/rpc-server"
      stage_sibling_shared_libs "$(dirname "$RPC_BIN")" "$INSTALL_DIR"
      RPC_XML="    <string>--rpc-port</string><string>$(xml_escape "$RPC_PORT")</string>
    <string>--start-rpc</string>"
      RPC_FALLBACK_ARGS=(--rpc-port "$RPC_PORT" --start-rpc)
    fi
    if [[ "$RESOLVED_TICKET" != "${INSTALL_DIR}/join-ticket.txt" ]]; then
      rm -f "${INSTALL_DIR}/join-ticket.txt"
      cp "$RESOLVED_TICKET" "${INSTALL_DIR}/join-ticket.txt"
    fi
    chmod 600 "${INSTALL_DIR}/join-ticket.txt" 2>/dev/null || true
    xattr -dr com.apple.quarantine "$INSTALL_DIR" 2>/dev/null || true
    NAME_XML=""
    NAME_FALLBACK_ARGS=()
    if [[ -n "$NODE_NAME" ]]; then
      NAME_XML="    <string>--name</string><string>$(xml_escape "$NODE_NAME")</string>"
      NAME_FALLBACK_ARGS=(--name "$NODE_NAME")
    fi
    LAUNCHD_PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/Applications/Tailscale.app/Contents/MacOS:/usr/bin:/bin:/usr/sbin:/sbin"
    ENV_XML="  <key>EnvironmentVariables</key>
  <dict>
    <key>RUSTMESH_SUPERVISED</key><string>1</string>
    <key>PATH</key><string>$(xml_escape "$LAUNCHD_PATH")</string>"
    if [[ -n "${AUTO_ENV_LINES[0]+x}" ]]; then
      for kv in ${AUTO_ENV_LINES[@]+"${AUTO_ENV_LINES[@]}"}; do
        ek="${kv%%=*}"
        ev="${kv#*=}"
        [[ "$ek" == "RUSTMESH_SUPERVISED" || "$ek" == "PATH" ]] && continue
        [[ "$ek" == "RUSTMESH_RPC_SERVER_BIN" ]] && ev="${INSTALL_DIR}/rpc-server"
        ENV_XML="${ENV_XML}
    <key>$(xml_escape "$ek")</key><string>$(xml_escape "$ev")</string>"
      done
    fi
    ENV_XML="${ENV_XML}
  </dict>"
    ESC_INSTALL_DIR="$(xml_escape "$INSTALL_DIR")"
    cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.rustmesh.node</string>
  <key>ProgramArguments</key>
  <array>
    <string>${ESC_INSTALL_DIR}/rustmesh-node</string>
    <string>join</string>
    <string>--ticket-file</string><string>${ESC_INSTALL_DIR}/join-ticket.txt</string>
    <string>--max-vram-pct</string><string>$(xml_escape "$MAX_VRAM_PCT")</string>
${RPC_XML}
    <string>--auto-openai</string>
    <string>--reconnect</string>
${NAME_XML}
  </array>
${ENV_XML}
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>2</integer>
  <key>StandardOutPath</key><string>${ESC_INSTALL_DIR}/rustmesh-node.log</string>
  <key>StandardErrorPath</key><string>${ESC_INSTALL_DIR}/rustmesh-node.err</string>
</dict>
</plist>
EOF
    chmod 0644 "$PLIST" 2>/dev/null || true
    LAUNCHD_OK=0
    if [[ "$CUR_UID" -eq 0 ]]; then
      launchctl bootout system/com.rustmesh.node >/dev/null 2>&1 || true
      launchctl unload "$PLIST" >/dev/null 2>&1 || true
      if launchctl bootstrap system "$PLIST" >/dev/null 2>&1; then
        LAUNCHD_OK=1
        echo "[OK] macOS LaunchDaemon (system) installed and running."
      elif launchctl load -w "$PLIST" >/dev/null 2>&1; then
        LAUNCHD_OK=1
        echo "[OK] macOS LaunchDaemon (load -w) installed and running."
      fi
    else
      launchctl bootout "gui/${CUR_UID}/com.rustmesh.node" >/dev/null 2>&1 || true
      launchctl bootout "user/${CUR_UID}/com.rustmesh.node" >/dev/null 2>&1 || true
      launchctl unload "$PLIST" >/dev/null 2>&1 || true
      if launchctl bootstrap "gui/${CUR_UID}" "$PLIST" >/dev/null 2>&1; then
        LAUNCHD_OK=1
        echo "[OK] macOS LaunchAgent (gui/${CUR_UID}) installed and running."
      elif launchctl bootstrap "user/${CUR_UID}" "$PLIST" >/dev/null 2>&1; then
        LAUNCHD_OK=1
        echo "[OK] macOS headless LaunchAgent (user/${CUR_UID}) installed and running."
      elif launchctl load -w "$PLIST" >/dev/null 2>&1; then
        LAUNCHD_OK=1
        echo "[OK] macOS LaunchAgent (load -w) installed and running."
      fi
    fi
    if [[ "$LAUNCHD_OK" -eq 0 ]]; then
      echo "[WARN] Headless launchctl domain unavailable; falling back to unsupervised nohup background daemon..."
      env -u RUSTMESH_SUPERVISED PATH="$LAUNCHD_PATH" nohup "${INSTALL_DIR}/rustmesh-node" join \
        --ticket-file "${INSTALL_DIR}/join-ticket.txt" \
        --max-vram-pct "$MAX_VRAM_PCT" \
        ${RPC_FALLBACK_ARGS[@]+"${RPC_FALLBACK_ARGS[@]}"} \
        --auto-openai --reconnect \
        ${NAME_FALLBACK_ARGS[@]+"${NAME_FALLBACK_ARGS[@]}"} \
        >>"${INSTALL_DIR}/rustmesh-node.log" 2>>"${INSTALL_DIR}/rustmesh-node.err" </dev/null &
      echo "[OK] macOS background rustmesh-node started (PID $!)."
    fi
    exit 0
  elif [[ "$INSTALL_USER_SERVICE" -eq 1 ]]; then
    INSTALL_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/rustmesh"
    UNIT_DIR="${HOME}/.config/systemd/user"
    UNIT_FILE="${UNIT_DIR}/rustmesh-node.service"
    echo "[systemd --user] Installing rootless Linux RustMesh service to ${INSTALL_DIR}..."
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[DRY-RUN] Would stage binary, rustmesh-node.env, ticket, and write ${UNIT_FILE} (MaxVramPct=${MAX_VRAM_PCT})"
      exit 0
    fi
    mkdir -p "$INSTALL_DIR" "${INSTALL_DIR}/bin" "$UNIT_DIR"
    stage_exec_atomic "$NODE_BIN" "${INSTALL_DIR}/bin/rustmesh-node"
    RPC_ARGS=""
    if [[ -n "$RPC_BIN" ]]; then
      stage_exec_atomic "$RPC_BIN" "${INSTALL_DIR}/bin/rpc-server"
      stage_sibling_shared_libs "$(dirname "$RPC_BIN")" "${INSTALL_DIR}/bin"
      RPC_ARGS="--rpc-port ${RPC_PORT} --start-rpc"
    fi
    if [[ "$RESOLVED_TICKET" != "${INSTALL_DIR}/join-ticket.txt" ]]; then
      rm -f "${INSTALL_DIR}/join-ticket.txt"
      cp "$RESOLVED_TICKET" "${INSTALL_DIR}/join-ticket.txt"
    fi
    chmod 600 "${INSTALL_DIR}/join-ticket.txt" 2>/dev/null || true
    {
      echo "# Auto-generated RustMesh hardware env"
      echo "RUSTMESH_SUPERVISED=1"
      if [[ -n "${AUTO_ENV_LINES[0]+x}" ]]; then
        for kv in ${AUTO_ENV_LINES[@]+"${AUTO_ENV_LINES[@]}"}; do
          if [[ "$kv" == RUSTMESH_RPC_SERVER_BIN=* ]]; then
            echo "RUSTMESH_RPC_SERVER_BIN=${INSTALL_DIR}/bin/rpc-server"
          else
            echo "$kv"
          fi
        done
      fi
    } > "${INSTALL_DIR}/rustmesh-node.env"
    NAME_FLAG=""
    [[ -n "$NODE_NAME" ]] && NAME_FLAG="--name \"${NODE_NAME}\""
    cat > "$UNIT_FILE" <<EOF
[Unit]
Description=RustMesh Encrypted QUIC & Tailscale Compute Node (User Service)
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
Environment="RUSTMESH_SUPERVISED=1"
Environment="PATH=%h/.local/bin:/usr/local/cuda/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin"
EnvironmentFile=-${INSTALL_DIR}/rustmesh-node.env
ExecStart="${INSTALL_DIR}/bin/rustmesh-node" join --ticket-file "${INSTALL_DIR}/join-ticket.txt" --max-vram-pct ${MAX_VRAM_PCT} ${RPC_ARGS} --auto-openai --reconnect ${NAME_FLAG}
Restart=always
RestartSec=2

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload
    systemctl --user enable --now rustmesh-node.service
    if command -v loginctl >/dev/null 2>&1; then
      loginctl enable-linger "${USER:-$(id -un)}" 2>/dev/null || true
    fi
    systemctl --user status rustmesh-node.service --no-pager || true
    exit 0
  else
    INSTALL_DIR="/opt/rustmesh"
    echo "[systemd] Installing persistent Linux RustMesh compute service to ${INSTALL_DIR}..."
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[DRY-RUN] Would install /etc/systemd/system/rustmesh-node.service (MaxVramPct=${MAX_VRAM_PCT}, Name=${NODE_NAME:-auto})"
      exit 0
    fi
    sudo mkdir -p "$INSTALL_DIR"
    sudo rm -f "$INSTALL_DIR/rustmesh-node"
    sudo cp "$NODE_BIN" "$INSTALL_DIR/rustmesh-node"
    sudo chmod 0755 "$INSTALL_DIR/rustmesh-node"
    RPC_ARGS=""
    if [[ -n "$RPC_BIN" ]]; then
      sudo rm -f "$INSTALL_DIR/rpc-server"
      sudo cp "$RPC_BIN" "$INSTALL_DIR/rpc-server"
      sudo chmod 0755 "$INSTALL_DIR/rpc-server"
      RPC_DIR="$(dirname "$RPC_BIN")"
      for slib in "$RPC_DIR"/*.so "$RPC_DIR"/*.so.*; do
        [[ -e "$slib" || -L "$slib" ]] || continue
        sbase="$(basename "$slib")"
        sudo rm -f "${INSTALL_DIR}/${sbase}"
        if [[ -L "$slib" ]]; then
          sudo cp -P "$slib" "${INSTALL_DIR}/${sbase}"
        else
          sudo cp "$slib" "${INSTALL_DIR}/${sbase}"
          sudo chmod 0755 "${INSTALL_DIR}/${sbase}"
        fi
      done
      RPC_ARGS="--rpc-port ${RPC_PORT} --start-rpc"
    fi
    sudo cp "$RESOLVED_TICKET" "$INSTALL_DIR/join-ticket.txt"
    sudo chmod 600 "$INSTALL_DIR/join-ticket.txt"
    {
      echo "# Auto-generated RustMesh hardware env"
      echo "RUSTMESH_SUPERVISED=1"
      if [[ -n "${AUTO_ENV_LINES[0]+x}" ]]; then
        for kv in ${AUTO_ENV_LINES[@]+"${AUTO_ENV_LINES[@]}"}; do
          if [[ "$kv" == RUSTMESH_RPC_SERVER_BIN=* ]]; then
            echo "RUSTMESH_RPC_SERVER_BIN=${INSTALL_DIR}/rpc-server"
          else
            echo "$kv"
          fi
        done
      fi
    } | sudo tee "$INSTALL_DIR/rustmesh-node.env" >/dev/null
    NAME_FLAG=""
    [[ -n "$NODE_NAME" ]] && NAME_FLAG="--name \"${NODE_NAME}\""
    sudo tee /etc/systemd/system/rustmesh-node.service >/dev/null <<EOF
[Unit]
Description=RustMesh Encrypted QUIC & Tailscale Compute Node
After=network-online.target tailscaled.service
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
Environment="PATH=/usr/local/cuda/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin"
EnvironmentFile=-${INSTALL_DIR}/rustmesh-node.env
ExecStart="${INSTALL_DIR}/rustmesh-node" join --ticket-file "${INSTALL_DIR}/join-ticket.txt" --max-vram-pct ${MAX_VRAM_PCT} ${RPC_ARGS} --auto-openai --reconnect ${NAME_FLAG}
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF
    sudo systemctl daemon-reload
    sudo systemctl enable --now rustmesh-node.service
    sudo systemctl status rustmesh-node.service --no-pager || true
    exit 0
  fi
fi

JOIN_ARGS=(join)
if [[ -n "$RESOLVED_TICKET" ]]; then
  echo "[4/5] Joining RustMesh hub using multi-route ${RESOLVED_TICKET} (LAN + Direct Ethernet + Tailscale)..."
  JOIN_ARGS+=(--ticket-file "$RESOLVED_TICKET")
else
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] No join-ticket.txt / rustmesh-ticket.txt found; would discover hubs and prompt."
    exit 0
  fi
  echo "[4/5] No join-ticket.txt / rustmesh-ticket.txt found. Discovering local LAN hubs..."
  "$NODE_BIN" discover --timeout-secs 4
  read -r -p "Paste rustmesh1:... join ticket (LAN or Tailscale): " MANUAL_TICKET
  JOIN_ARGS+=("$MANUAL_TICKET")
fi
JOIN_ARGS+=(--max-vram-pct "$MAX_VRAM_PCT" --rpc-port "$RPC_PORT" --auto-openai --reconnect)

[[ -n "$RPC_BIN" ]] && JOIN_ARGS+=(--start-rpc)
[[ -n "$NODE_NAME" ]] && JOIN_ARGS+=(--name "$NODE_NAME")

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] Exec: ${NODE_BIN} ${JOIN_ARGS[*]}"
  exit 0
fi

echo "[5/5] Starting RustMesh Compute Node..."
exec "$NODE_BIN" ${JOIN_ARGS[@]+"${JOIN_ARGS[@]}"}
