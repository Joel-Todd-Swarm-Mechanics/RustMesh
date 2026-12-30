//! Cross-OS Deterministic Open-Source Release Exporter (`rustmesh-node export-cleanroom`).
//!
//! Replaces OS-specific `robocopy` / PowerShell scripts with compiled, cross-platform Rust that
//! runs identically on Windows, Linux, and macOS:
//! 1. Copies strictly the Apache-2.0 public allowlist (7 crates, USB kit, visual assets, public docs,
//!    and single-command cross-OS installers).
//! 2. Generates clean public `.gitignore` and manual-safe `.github/workflows/{ci.yml, release.yml}`.
//! 3. Runs in-process `run_cleanroom_repo_audit` (0 production panics, 0 PII/paths), Unicode em-dash
//!    hygiene check, and relative Markdown link verification across all exported `.md` files.
//! 4. Supports optional `--init-git` or `--sync-existing` with `<= 65` char commit subject checks.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

use super::{flag_value, has_flag};

const PUBLIC_ROOT_FILES: &[&str] = &[
    "Cargo.toml",
    "Cargo.lock",
    "README.md",
    "server.json",
    "glama.json",
    "Dockerfile",
    "AUTHORS.md",
    "CITATION.cff",
    "LICENSE",
    "NOTICE",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "GOVERNANCE.md",
    "CODE_OF_CONDUCT.md",
    "DCO.md",
    "SUPPORT.md",
    "STATUS.md",
    ".gitattributes",
    ".editorconfig",
];

const USB_KIT_PUBLIC_ALLOWLIST: &[&str] = &[
    "usb-kit/Join-RustMesh.cmd",
    "usb-kit/Join-RustMesh.ps1",
    "usb-kit/SETUP-ALL-ONE-CLICK.cmd",
    "usb-kit/Setup-Host-Admin-And-RustMesh.ps1",
    "usb-kit/SETUP-LINUX-ONE-CLICK.sh",
    "usb-kit/SETUP-MACOS-ONE-CLICK.command",
    "usb-kit/join-rustmesh.sh",
    "usb-kit/README_USB.txt",
    "usb-kit/tools/Install-RustMeshAutoStart.ps1",
    "usb-kit/tools/RustMesh-Endpoint-Watchdog.ps1",
    "usb-kit/tools/Endpoint-Diagnostics.ps1",
    "usb-kit/tools/endpoint-diagnostics.sh",
];

const PUBLIC_ALLOWLIST_FILES: &[&str] = &[
    "docs/STUDIO_GUI_USER_MANUAL.md",
    "docs/BENCHMARKS.md",
    "docs/RELEASE_CRITERIA.md",
    "docs/QUICKSTART.md",
    "docs/MODEL_AND_FIXER_SETUP.md",
    "docs/HARDWARE_TUNING_GUIDE.md",
    "docs/PROVEN_COMPATIBILITY_MATRIX.md",
    "docs/ARCHITECTURE.md",
    "docs/GOOD_FIRST_ISSUES.md",
    "docs/RUSTMESH_UNIVERSAL_CLIENT_STANDARD.md",
    "packaging/homebrew/rustmesh.rb",
    "packaging/winget/Joel-Todd.RustMesh.yaml",
    "packaging/linux/DEBIAN/control",
    "packaging/linux/rustmesh-studio.desktop",
    "packaging/linux/README.md",
    "deploy/observability/prometheus-alerts.yml",
    "deploy/observability/grafana-rustmesh-dashboard.json",
    "deploy/packaging/README.md",
    "deploy/packaging/systemd/rustmesh-daemon.service",
    "deploy/packaging/systemd/rustmesh-node.service",
    "deploy/packaging/homebrew/rustmesh.rb",
    ".github/PULL_REQUEST_TEMPLATE.md",
    "scripts/install.ps1",
    "scripts/install.sh",
];

const PUBLIC_GITIGNORE: &str = "\
# Rust build outputs
/target/
**/*.rs.bk
*.pdb

# Local runtime state, keys, OOB profiles, audit trails, and billing/sensitive files
/runtime/
.rustmesh/
logs/
*.log
*.pem
*.key
*.seed
*.pfx
*.p12
*.kdbx
*.csv
*oob*.xml
*oob*.json
*audit*.jsonl
*secret*
*credential*
!/crates/**/*.rs
.env
.env.*
secrets/

# Models, LoRA adapters, and training datasets
models/
weights/
training_data/
datasets/
operator_training/
lora*/
adapters/
checkpoints/
*.gguf
*.ftw
*.safetensors
*.onnx
*.pt
*.pth
*.bin
*.ckpt
*.bak
*.jsonl
*.parquet
*.arrow

# Agent instructions, orders, handoffs, internal governance, and stamped USB secrets/binaries
AGENTS.md
AGENTS.override.md
CLAUDE.md
.agent/
agent/
decisions/
authority/
tasks/
qualification/
evidence/
foundation/
*HANDOFF*
*handover*
*AGENT_PROMPT*
vision/
docs/private/
*VISION_PRIVATE*
*VISION_NOTES*
*FOUNDER_NOTES*
PRE_RELEASE_AUDIT_TRACKER.md
usb-kit/join-ticket.txt
usb-kit/rustmesh-ticket.txt
usb-kit/hub-oob.pub
usb-kit/windows/
usb-kit/linux/
usb-kit/macos/

# OS and editor noise
.DS_Store
Thumbs.db
.vscode/
.idea/
";

const PUBLIC_CI_YAML: &str = r#"name: RustMesh CI

on:
  push:
    branches: [main]
  pull_request:
  workflow_dispatch:

permissions:
  contents: read

jobs:
  rust-check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4
        with:
          fetch-depth: 0
          persist-credentials: false
      - name: Verify DCO sign-off and exclude Claude or MITNC provenance
        if: github.event_name == 'pull_request'
        shell: bash
        run: |
          set -euo pipefail
          RANGE="${{ github.event.pull_request.base.sha }}..${{ github.event.pull_request.head.sha }}"
          COMMITS="$(git rev-list "$RANGE" 2>/dev/null || git rev-list -n 1 HEAD)"
          for sha in $COMMITS; do
            MSG="$(git show -s --format=%B "$sha")"
            EMAILS="$(git show -s --format='%ae %ce' "$sha")"
            if ! printf '%s\n' "$MSG" | grep -qi '^Signed-off-by:'; then
              echo "ERROR: Commit $sha is missing a DCO Signed-off-by trailer (git commit -s)." >&2
              exit 1
            fi
            if printf '%s\n%s\n' "$EMAILS" "$MSG" | grep -Eqi '@anthropic\.com|Co-Authored-By:.*Claude|Generated with Claude Code|Generated by Claude|LicenseRef-MITNC|MITNC-1\.'; then
              echo "ERROR: Commit $sha contains prohibited Anthropic Claude provenance or non-OSI MITNC licence markers (see CONTRIBUTING.md)." >&2
              exit 1
            fi
          done
      - name: Install Linux GUI dev libraries
        run: sudo apt-get update && sudo apt-get install -y pkg-config libxkbcommon-dev libwayland-dev libx11-dev libgl1-mesa-dev
      - uses: dtolnay/rust-toolchain@e3de266d830a87de7ef0d2a8fd0427848d6e58f1 # stable
        with:
          components: clippy
      - run: cargo clippy --workspace --all-targets -- -D warnings
      - run: cargo test --workspace
      - name: Verify clean-room repository audit, hardware probe, and auto-tuner CLI
        run: |
          cargo run -p rustmesh_node -- repo-audit .
          cargo run -p rustmesh_node -- doctor --json
          cargo run -p rustmesh_node -- tune --json
"#;

const PUBLIC_DEPENDABOT_YAML: &str = r#"version: 2
updates:
  - package-ecosystem: "cargo"
    directory: "/"
    schedule:
      interval: "weekly"
  - package-ecosystem: "github-actions"
    directory: "/"
    schedule:
      interval: "weekly"
"#;

const PUBLIC_SCORECARD_YAML: &str = r#"name: OpenSSF Scorecard

on:
  branch_protection_rule:
  schedule:
    - cron: "30 2 * * 1"
  push:
    branches: [main]
  workflow_dispatch:

permissions: read-all

jobs:
  analysis:
    name: Scorecard analysis
    runs-on: ubuntu-latest
    permissions:
      security-events: write
      id-token: write
      contents: read
    steps:
      - name: Checkout code
        uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4
        with:
          persist-credentials: false
      - name: Run analysis
        uses: ossf/scorecard-action@23f22cd43608bae7a1f1fa2603d7314dee9538a5 # v2.6.0
        with:
          results_file: results.sarif
          results_format: sarif
          publish_results: true
      - name: Upload artifact
        uses: actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02 # v4
        with:
          name: SARIF file
          path: results.sarif
          retention-days: 5
      - name: Upload to code-scanning
        uses: github/codeql-action/upload-sarif@536ab0cf61cdc964bbc218ac93b5274e7c297b2c # v4
        with:
          sarif_file: results.sarif
"#;

const PUBLIC_CODEQL_YAML: &str = r#"name: CodeQL SAST

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
  schedule:
    - cron: "15 3 * * 2"
  workflow_dispatch:

permissions:
  contents: read

jobs:
  analyze:
    name: Analyze Rust workspace
    runs-on: ubuntu-latest
    permissions:
      actions: read
      contents: read
      security-events: write
    steps:
      - name: Checkout repository
        uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4
        with:
          persist-credentials: false
      - name: Install Linux GUI dev libraries
        run: sudo apt-get update && sudo apt-get install -y pkg-config libxkbcommon-dev libwayland-dev libx11-dev libgl1-mesa-dev
      - uses: dtolnay/rust-toolchain@e3de266d830a87de7ef0d2a8fd0427848d6e58f1 # stable
      - name: Initialize CodeQL
        uses: github/codeql-action/init@536ab0cf61cdc964bbc218ac93b5274e7c297b2c # v4
        with:
          languages: rust
          build-mode: manual
      - name: Build Rust workspace for analysis
        run: cargo build --workspace
      - name: Perform CodeQL Analysis
        uses: github/codeql-action/analyze@536ab0cf61cdc964bbc218ac93b5274e7c297b2c # v4
"#;

const PUBLIC_RELEASE_YAML_TEMPLATE: &str = r#"name: RustMesh Release Artifacts

on:
  workflow_dispatch:
    inputs:
      tag:
        description: "Release tag (e.g. v__VERSION__)"
        required: true
        default: "v__VERSION__"
      platforms:
        description: "Target platforms (linux-windows, all, macos-only)"
        required: false
        default: "linux-windows"
        type: choice
        options:
          - linux-windows
          - all
          - macos-only
      macos_runner:
        description: "GitHub macOS runner label (arm64 native or intel universal-SDK arm64 cross-compile)"
        required: false
        default: "macos-latest"
        type: choice
        options:
          - macos-latest
          - macos-15-intel
          - macos-26-intel
          - macos-26
          - macos-15

permissions:
  contents: read

jobs:
  prepare:
    runs-on: ubuntu-latest
    outputs:
      matrix: ${{ steps.set-matrix.outputs.matrix }}
    steps:
      - id: set-matrix
        shell: bash
        run: |
          MAC_OS="${{ inputs.macos_runner }}"
          [ -n "$MAC_OS" ] || MAC_OS="macos-latest"
          case "${{ inputs.platforms }}" in
            macos-only)
              echo "matrix={\"include\":[{\"os\":\"${MAC_OS}\",\"target\":\"macos-aarch64\",\"ext\":\"\",\"archive_ext\":\"tar.gz\"}]}" >> "$GITHUB_OUTPUT"
              ;;
            linux-windows)
              echo 'matrix={"include":[{"os":"ubuntu-latest","target":"linux-x86_64","ext":"","archive_ext":"tar.gz"},{"os":"ubuntu-24.04-arm","target":"linux-aarch64","ext":"","archive_ext":"tar.gz"},{"os":"windows-latest","target":"windows-x86_64","ext":".exe","archive_ext":"zip"}]}' >> "$GITHUB_OUTPUT"
              ;;
            *)
              echo "matrix={\"include\":[{\"os\":\"ubuntu-latest","target":"linux-x86_64","ext":"","archive_ext":"tar.gz"},{"os":"ubuntu-24.04-arm","target":"linux-aarch64","ext":"","archive_ext":"tar.gz"},{"os":"windows-latest","target":"windows-x86_64","ext":".exe","archive_ext":"zip"},{"os":"${MAC_OS}","target":"macos-aarch64","ext":"","archive_ext":"tar.gz"}]}" >> "$GITHUB_OUTPUT"
              ;;
          esac
  build:
    needs: prepare
    permissions:
      contents: read
      id-token: write
      attestations: write
    strategy:
      fail-fast: false
      matrix: ${{ fromJson(needs.prepare.outputs.matrix) }}
    runs-on: ${{ matrix.os }}
    steps:
      - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4
        with:
          persist-credentials: false
      - name: Install Linux GUI dev libraries
        if: runner.os == 'Linux'
        run: sudo apt-get update && sudo apt-get install -y pkg-config libxkbcommon-dev libwayland-dev libx11-dev libgl1-mesa-dev
      - uses: dtolnay/rust-toolchain@e3de266d830a87de7ef0d2a8fd0427848d6e58f1 # stable
      - name: Build release binaries
        shell: bash
        run: |
          set -euo pipefail
          if [ "${{ matrix.target }}" = "macos-aarch64" ] && [ "$(uname -m)" != "arm64" ]; then
            rustup target add aarch64-apple-darwin
            cargo build --release --workspace
            cargo build --release --workspace --target aarch64-apple-darwin
            for bin in rustmesh-daemon rustmesh-node rustmesh-studio rustmesh-tray; do
              file "target/aarch64-apple-darwin/release/$bin" | grep -q 'arm64'
            done
          else
            cargo build --release --workspace
          fi
      - name: Run workspace unit tests and host silicon CLI smoke check
        shell: bash
        run: |
          cargo test --workspace
          "./target/release/rustmesh-node${{ matrix.ext }}" doctor --json
          "./target/release/rustmesh-node${{ matrix.ext }}" tune --json
      - name: Package archive, SBOM, and SHA-256 checksum
        shell: bash
        env:
          RUSTMESH_REPO_URL: "https://github.com/${{ github.repository }}"
        run: |
          set -euo pipefail
          BIN_SRC="target/release"
          if [ "${{ matrix.target }}" = "macos-aarch64" ] && [ "$(uname -m)" != "arm64" ]; then
            BIN_SRC="target/aarch64-apple-darwin/release"
          fi
          STAGE="dist/rustmesh-${{ inputs.tag }}-${{ matrix.target }}"
          mkdir -p "$STAGE"
          for bin in rustmesh-daemon rustmesh-node rustmesh-studio; do
            cp "$BIN_SRC/${bin}${{ matrix.ext }}" "$STAGE/"
          done
          if [ -f "$BIN_SRC/rustmesh-tray${{ matrix.ext }}" ]; then
            cp "$BIN_SRC/rustmesh-tray${{ matrix.ext }}" "$STAGE/"
          fi
          cp LICENSE NOTICE AUTHORS.md CITATION.cff README.md server.json "$STAGE/"
          cp -r usb-kit "$STAGE/"
          if [ "${{ matrix.target }}" = "macos-aarch64" ] && [ "$(uname -m)" = "arm64" ]; then
            "./target/release/rustmesh-node" package-macos-app --source-dir "$BIN_SRC" --out "$STAGE" --json
          fi
          "./target/release/rustmesh-node${{ matrix.ext }}" sbom --cargo-lock Cargo.lock --artifacts-dir "$BIN_SRC" --out "dist/rustmesh-${{ inputs.tag }}-${{ matrix.target }}.cdx.json"
          if [ "${{ matrix.target }}" = "windows-x86_64" ]; then
            ARCHIVE="rustmesh-${{ inputs.tag }}-windows-x86_64.zip"
            (cd "$STAGE" && powershell.exe -NoProfile -Command "Compress-Archive -Path * -DestinationPath '../$ARCHIVE' -Force")
            cd dist
          else
            ARCHIVE="rustmesh-${{ inputs.tag }}-${{ matrix.target }}.tar.gz"
            cd dist
            tar -czf "$ARCHIVE" "rustmesh-${{ inputs.tag }}-${{ matrix.target }}"
          fi
          if command -v sha256sum >/dev/null 2>&1; then
            sha256sum "$ARCHIVE" > "${ARCHIVE}.sha256"
          else
            shasum -a 256 "$ARCHIVE" > "${ARCHIVE}.sha256"
          fi
      - name: Live packaged-archive smoke test (checksum, daemon boot, 50-req storm, tray, zero orphans)
        shell: bash
        run: |
          set -euo pipefail
          ARCHIVE="rustmesh-${{ inputs.tag }}-${{ matrix.target }}.${{ matrix.archive_ext }}"
          VERIFY_DIR="$(mktemp -d)"
          RUNTIME_DIR="$(mktemp -d)"
          cleanup() {
            if [ -n "${DAEMON_PID:-}" ]; then
              kill "$DAEMON_PID" 2>/dev/null || true
              wait "$DAEMON_PID" 2>/dev/null || true
            fi
            rm -rf "$VERIFY_DIR" "$RUNTIME_DIR"
          }
          trap cleanup EXIT
          if command -v sha256sum >/dev/null 2>&1; then
            (cd dist && sha256sum -c "${ARCHIVE}.sha256")
          else
            (cd dist && shasum -a 256 -c "${ARCHIVE}.sha256")
          fi
          if [ "${{ matrix.target }}" = "windows-x86_64" ]; then
            WIN_VERIFY="$(cygpath -w "$VERIFY_DIR")"
            WIN_RUNTIME="$(cygpath -w "$RUNTIME_DIR")"
            powershell.exe -NoProfile -Command "Expand-Archive -Path 'dist/$ARCHIVE' -DestinationPath '$WIN_VERIFY' -Force"
            BIN_DIR="$VERIFY_DIR"
            NATIVE_RUNTIME="$WIN_RUNTIME"
          else
            tar -xzf "dist/$ARCHIVE" -C "$VERIFY_DIR"
            BIN_DIR="$VERIFY_DIR/rustmesh-${{ inputs.tag }}-${{ matrix.target }}"
            NATIVE_RUNTIME="$RUNTIME_DIR"
          fi
          if [ "${{ matrix.target }}" = "macos-aarch64" ] && [ "$(uname -m)" != "arm64" ]; then
            for bin in rustmesh-daemon rustmesh-node rustmesh-studio rustmesh-tray; do
              file "$BIN_DIR/$bin" | grep -q 'Mach-O 64-bit executable arm64'
            done
            RUN_DIR="$PWD/target/release"
          else
            RUN_DIR="$BIN_DIR"
          fi
          "$RUN_DIR/rustmesh-node${{ matrix.ext }}" doctor --json > /dev/null
          "$RUN_DIR/rustmesh-node${{ matrix.ext }}" tune --json > /dev/null
          RUSTMESH_RUNTIME_DIR="$NATIVE_RUNTIME" RUSTMESH_BIND="127.0.0.1:19435" RUSTMESH_MESH_QUIC_BIND="127.0.0.1:0" RUSTMESH_AUTO_BOOTSTRAP_ENGINE="0" \
            "$RUN_DIR/rustmesh-daemon${{ matrix.ext }}" > "$RUNTIME_DIR/daemon.log" 2>&1 &
          DAEMON_PID=$!
          READY=0
          for _ in $(seq 1 40); do
            if curl -fsS http://127.0.0.1:19435/health >/dev/null 2>&1; then
              READY=1
              break
            fi
            sleep 0.5
          done
          if [ "$READY" -ne 1 ]; then
            echo "ERROR: packaged rustmesh-daemon did not become healthy on 127.0.0.1:19435" >&2
            cat "$RUNTIME_DIR/daemon.log" >&2 || true
            exit 1
          fi
          curl -fsS http://127.0.0.1:19435/livez | grep -q '"ok":true'
          curl -fsS http://127.0.0.1:19435/v1/rustmesh/compute-state | grep -q '"ok":true'
          curl -fsS http://127.0.0.1:19435/v1/rustmesh/openapi.json | grep -q '"openapi":"3.1.0"'
          curl -fsS http://127.0.0.1:19435/v1/rustmesh/mesh/multipath | grep -q '"ok":true'
          curl -fsS http://127.0.0.1:19435/v1/rustmesh/kv-sessions | grep -q '"ok":true'
          curl -fsS http://127.0.0.1:19435/v1/rustmesh/speculative/candidates | grep -q '"ok":true'
          SMOKE_ID="ci-smoke"
          printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"%s","version":"1.0"}}}\n' "$SMOKE_ID" \
            | "$RUN_DIR/rustmesh-node${{ matrix.ext }}" mcp-server --url http://127.0.0.1:19999 | grep -q '"rustmesh-mcp"'
          "$RUN_DIR/rustmesh-node${{ matrix.ext }}" bench --concurrency 50 --daemon 127.0.0.1:19435 --control-plane
          if [ -f "$RUN_DIR/rustmesh-tray${{ matrix.ext }}" ]; then
            RUSTMESH_DAEMON_URL="http://127.0.0.1:19435" "$RUN_DIR/rustmesh-tray${{ matrix.ext }}" --status --json | grep -q '"online":true'
          fi
          kill "$DAEMON_PID" 2>/dev/null || true
          wait "$DAEMON_PID" 2>/dev/null || true
          DAEMON_PID=""
      - uses: actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02 # v4
        with:
          name: rustmesh-${{ matrix.target }}
          path: |
            dist/*.zip
            dist/*.tar.gz
            dist/*.sha256
            dist/*.cdx.json
      - name: Attest immutable Sigstore Rekor build provenance
        uses: actions/attest-build-provenance@e8998f949152b193b063cb0ec769d69d929409be # v2
        with:
          subject-path: "dist/rustmesh-${{ inputs.tag }}-${{ matrix.target }}.${{ matrix.archive_ext }}"
  publish-release:
    needs: build
    if: ${{ !cancelled() && needs.build.result == 'success' }}
    runs-on: ubuntu-latest
    permissions:
      contents: write
    steps:
      - name: Download all platform release artifacts
        uses: actions/download-artifact@d3f86a106a0bac45b974a628896c90dbdf5c8093 # v4
        with:
          path: release-assets
          merge-multiple: true
      - name: Build sorted combined SHA256SUMS.txt and publish GitHub Release
        shell: bash
        env:
          GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          GH_REPO: ${{ github.repository }}
        run: |
          set -euo pipefail
          shopt -s nullglob
          cd release-assets
          ARCHIVES=( *.zip *.tar.gz )
          if [ "${#ARCHIVES[@]}" -eq 0 ]; then
            echo "ERROR: no platform release archives were produced." >&2
            exit 1
          fi
          if [ "${{ inputs.platforms }}" = "all" ]; then
            for REQ in \
              "rustmesh-${{ inputs.tag }}-windows-x86_64.zip" \
              "rustmesh-${{ inputs.tag }}-linux-x86_64.tar.gz" \
              "rustmesh-${{ inputs.tag }}-linux-aarch64.tar.gz" \
              "rustmesh-${{ inputs.tag }}-macos-aarch64.tar.gz"; do
              if [ ! -f "$REQ" ]; then
                echo "ERROR: refusing incomplete release publish: missing required archive '$REQ'." >&2
                exit 1
              fi
            done
          fi
          if ! gh release view "${{ inputs.tag }}" >/dev/null 2>&1; then
            gh release create "${{ inputs.tag }}" --target "${{ github.sha }}" --title "RustMesh ${{ inputs.tag }}" --generate-notes
          fi
          sha256sum "${ARCHIVES[@]}" > NEW_SHA256SUMS.txt
          if gh release download "${{ inputs.tag }}" --pattern "SHA256SUMS.txt" --output EXISTING_SHA256SUMS.txt >/dev/null 2>&1; then
            awk 'NR==FNR { seen[$2]=1; next } !($2 in seen)' NEW_SHA256SUMS.txt EXISTING_SHA256SUMS.txt > MERGED_SHA256SUMS.txt
            cat NEW_SHA256SUMS.txt >> MERGED_SHA256SUMS.txt
            mv MERGED_SHA256SUMS.txt SHA256SUMS.txt
            rm -f EXISTING_SHA256SUMS.txt NEW_SHA256SUMS.txt
          else
            mv NEW_SHA256SUMS.txt SHA256SUMS.txt
          fi
          LC_ALL=C sort -k2 -o SHA256SUMS.txt SHA256SUMS.txt
          UPLOAD_FILES=( *.zip *.tar.gz *.cdx.json SHA256SUMS.txt )
          gh release upload "${{ inputs.tag }}" "${UPLOAD_FILES[@]}" --clobber
  publish-oci:
    needs: build
    if: ${{ !cancelled() && needs.build.result == 'success' && inputs.platforms != 'macos-only' }}
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4
        with:
          persist-credentials: false
      - name: Download Linux release artifacts for multi-arch MCP OCI image
        uses: actions/download-artifact@d3f86a106a0bac45b974a628896c90dbdf5c8093 # v4
        with:
          path: oci-assets
          merge-multiple: true
      - name: Stage prebuilt Linux amd64 and arm64 rustmesh-node binaries
        shell: bash
        run: |
          set -euo pipefail
          mkdir -p prebuilt/amd64 prebuilt/arm64
          tar -xzf "oci-assets/rustmesh-${{ inputs.tag }}-linux-x86_64.tar.gz" --strip-components=1 -C prebuilt/amd64 "rustmesh-${{ inputs.tag }}-linux-x86_64/rustmesh-node"
          tar -xzf "oci-assets/rustmesh-${{ inputs.tag }}-linux-aarch64.tar.gz" --strip-components=1 -C prebuilt/arm64 "rustmesh-${{ inputs.tag }}-linux-aarch64/rustmesh-node"
          chmod +x prebuilt/amd64/rustmesh-node prebuilt/arm64/rustmesh-node
      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@8d2750c68a42422c14e847fe6c8ac0403b4cbd6f # v3
      - name: Smoke-test local OCI MCP stdio initialize and tools/list
        shell: bash
        run: |
          set -euo pipefail
          docker buildx build --target runtime-prebuilt --platform linux/amd64 --load -t rustmesh-mcp-smoke:local .
          SMOKE_ID="oci-smoke"
          OUT="$(printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"%s","version":"1.0"}}}\n{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n' "$SMOKE_ID" | docker run --rm -i rustmesh-mcp-smoke:local mcp-server)"
          printf '%s\n' "$OUT" | grep -q '"rustmesh-mcp"'
          printf '%s\n' "$OUT" | grep -q '"cluster_status"'
      - name: Log in to GitHub Container Registry (GHCR)
        uses: docker/login-action@c94ce9fb468520275223c153574b00df6fe4bcc9 # v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - name: Push multi-arch GHCR OCI image matching server.json
        shell: bash
        run: |
          set -euo pipefail
          OWNER_LOWER="$(printf '%s' "${{ github.repository_owner }}" | tr '[:upper:]' '[:lower:]')"
          VER="${{ inputs.tag }}"
          VER="${VER#v}"
          IMAGE="ghcr.io/${OWNER_LOWER}/rustmesh"
          docker buildx build --target runtime-prebuilt --platform linux/amd64,linux/arm64 --push \
            -t "${IMAGE}:${VER}" -t "${IMAGE}:latest" .
  publish-mcp-registry:
    needs: publish-oci
    if: ${{ !cancelled() && needs.publish-oci.result == 'success' && inputs.platforms != 'macos-only' }}
    continue-on-error: true
    runs-on: ubuntu-latest
    permissions:
      contents: read
      id-token: write
    steps:
      - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4
        with:
          persist-credentials: false
      - name: Publish server.json to Official MCP Registry via GitHub OIDC
        shell: bash
        run: |
          set -euo pipefail
          curl -fsSL https://github.com/modelcontextprotocol/registry/releases/latest/download/mcp-publisher_linux_amd64.tar.gz \
            | tar -xz -C /usr/local/bin mcp-publisher
          mcp-publisher login github-oidc
          mcp-publisher publish server.json
"#;

fn rendered_public_release_yaml() -> String {
    PUBLIC_RELEASE_YAML_TEMPLATE.replace("__VERSION__", env!("CARGO_PKG_VERSION"))
}

pub struct CleanroomExportOptions {
    pub repo_root: PathBuf,
    pub destination: PathBuf,
    pub repo_url: Option<String>,
    pub copyright_holder: Option<String>,
    pub author_name: String,
    pub author_email: String,
    pub commit_message: String,
    pub init_git: bool,
    pub sync_existing: bool,
}

pub fn run_export_cleanroom_cli(args: &[String]) -> Result<(), String> {
    let cwd = std::env::current_dir().map_err(|e| format!("current_dir error: {e}"))?;
    let repo_root = flag_value(args, "--source")
        .map(PathBuf::from)
        .unwrap_or(cwd);
    let dest = flag_value(args, "--dest")
        .or_else(|| flag_value(args, "--destination"))
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("rustmesh-public-export"));
    let init_git = has_flag(args, "--init-git");
    let sync_existing = has_flag(args, "--sync-existing");
    let as_json = has_flag(args, "--json");

    let copyright_holder = flag_value(args, "--copyright-holder");
    let default_author = copyright_holder
        .clone()
        .unwrap_or_else(|| "RustMesh Maintainers".to_string());
    let opts = CleanroomExportOptions {
        repo_root,
        destination: dest,
        repo_url: flag_value(args, "--repo-url"),
        copyright_holder,
        author_name: flag_value(args, "--author-name").unwrap_or(default_author),
        author_email: flag_value(args, "--author-email")
            .unwrap_or_else(|| "maintainers@rustmesh.dev".to_string()),
        commit_message: flag_value(args, "--commit-message")
            .unwrap_or_else(|| format!("Release RustMesh v{}", env!("CARGO_PKG_VERSION"))),
        init_git,
        sync_existing,
    };

    let report = export_public_cleanroom(&opts)?;
    if as_json {
        let pretty = serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string());
        println!("{pretty}");
    } else {
        let files = report.get("exported_files").and_then(Value::as_u64).unwrap_or(0);
        let dst = report
            .get("destination")
            .and_then(Value::as_str)
            .unwrap_or("");
        println!("EXPORT_PUBLIC_CLEANROOM_OK: files={files} destination='{dst}'");
    }
    Ok(())
}

pub fn export_public_cleanroom(opts: &CleanroomExportOptions) -> Result<Value, String> {
    if opts.init_git && opts.sync_existing {
        return Err("Use either --init-git or --sync-existing, not both.".to_string());
    }
    let msg = opts.commit_message.trim();
    let subject = msg.lines().next().unwrap_or("").trim();
    if subject.is_empty() || subject.chars().count() > 65 {
        return Err(format!(
            "Commit subject line must be 1..=65 characters (got {} chars).",
            subject.chars().count()
        ));
    }
    let root_canon = std::fs::canonicalize(&opts.repo_root)
        .map_err(|e| format!("Invalid repo_root '{}': {e}", opts.repo_root.display()))?;
    if !root_canon.join("Cargo.toml").is_file() {
        return Err(format!(
            "Source directory '{}' does not contain workspace Cargo.toml.",
            root_canon.display()
        ));
    }

    let dest_abs = if opts.destination.is_absolute() {
        opts.destination.clone()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(&opts.destination)
    };
    let root_norm = root_canon.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    let dest_norm = dest_abs.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    if dest_norm.trim_end_matches('/').starts_with(root_norm.trim_end_matches('/')) {
        return Err("Destination must be OUTSIDE the repository root.".to_string());
    }

    if opts.sync_existing {
        if !dest_abs.join(".git").exists() {
            return Err(format!(
                "--sync-existing requires an existing Git repository at '{}'.",
                dest_abs.display()
            ));
        }
        if let Ok(entries) = std::fs::read_dir(&dest_abs) {
            for ent in entries.flatten() {
                if ent.file_name().to_str() != Some(".git") {
                    let p = ent.path();
                    let _ = if p.is_dir() {
                        std::fs::remove_dir_all(&p)
                    } else {
                        std::fs::remove_file(&p)
                    };
                }
            }
        }
    } else {
        if dest_abs.exists() {
            std::fs::remove_dir_all(&dest_abs)
                .map_err(|e| format!("Failed cleaning destination '{}': {e}", dest_abs.display()))?;
        }
        std::fs::create_dir_all(&dest_abs)
            .map_err(|e| format!("Failed creating destination '{}': {e}", dest_abs.display()))?;
    }

    for f in PUBLIC_ROOT_FILES {
        let src = root_canon.join(f);
        if src.is_file() {
            std::fs::copy(&src, dest_abs.join(f))
                .map_err(|e| format!("Failed copying '{f}': {e}"))?;
        }
    }
    std::fs::write(dest_abs.join(".gitignore"), PUBLIC_GITIGNORE)
        .map_err(|e| format!("Failed writing public .gitignore: {e}"))?;

    for dir_rel in ["crates", "docs/assets"] {
        let src_dir = root_canon.join(dir_rel);
        if src_dir.is_dir() {
            copy_dir_filtered(&src_dir, &dest_abs.join(dir_rel), &[])?;
        }
    }
    for usb_rel in USB_KIT_PUBLIC_ALLOWLIST {
        let src = root_canon.join(usb_rel);
        if src.is_file() {
            let dst = dest_abs.join(usb_rel);
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir '{}' failed: {e}", parent.display()))?;
            }
            std::fs::copy(&src, &dst)
                .map_err(|e| format!("Failed copying '{usb_rel}': {e}"))?;
        }
    }
    let src_tpl = root_canon.join(".github").join("ISSUE_TEMPLATE");
    if src_tpl.is_dir() {
        copy_dir_filtered(
            &src_tpl,
            &dest_abs.join(".github").join("ISSUE_TEMPLATE"),
            &["donor-update.yml"],
        )?;
    }
    for rel_file in PUBLIC_ALLOWLIST_FILES {
        let src = root_canon.join(rel_file);
        if src.is_file() {
            let dst = dest_abs.join(rel_file);
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir '{}' failed: {e}", parent.display()))?;
            }
            std::fs::copy(&src, &dst)
                .map_err(|e| format!("Failed copying '{rel_file}': {e}"))?;
        }
    }

    let wf_dir = dest_abs.join(".github").join("workflows");
    std::fs::create_dir_all(&wf_dir)
        .map_err(|e| format!("Failed creating workflows dir: {e}"))?;
    std::fs::write(dest_abs.join(".github").join("dependabot.yml"), PUBLIC_DEPENDABOT_YAML)
        .map_err(|e| format!("Failed writing dependabot.yml: {e}"))?;
    std::fs::write(wf_dir.join("ci.yml"), PUBLIC_CI_YAML)
        .map_err(|e| format!("Failed writing ci.yml: {e}"))?;
    std::fs::write(wf_dir.join("release.yml"), rendered_public_release_yaml())
        .map_err(|e| format!("Failed writing release.yml: {e}"))?;
    std::fs::write(wf_dir.join("scorecard.yml"), PUBLIC_SCORECARD_YAML)
        .map_err(|e| format!("Failed writing scorecard.yml: {e}"))?;
    std::fs::write(wf_dir.join("codeql.yml"), PUBLIC_CODEQL_YAML)
        .map_err(|e| format!("Failed writing codeql.yml: {e}"))?;

    // Emit deterministic pure-Rust CycloneDX 1.5 SBOM (`sbom.cdx.json`) into the clean-room root.
    if let Ok(lock_txt) = std::fs::read_to_string(dest_abs.join("Cargo.lock")) {
        let sbom = super::sbom::build_cyclonedx_15_sbom_with_repo_url(
            &lock_txt,
            None,
            opts.repo_url.as_deref(),
        );
        if let Ok(pretty_sbom) = serde_json::to_string_pretty(&sbom) {
            std::fs::write(dest_abs.join("sbom.cdx.json"), pretty_sbom)
                .map_err(|e| format!("Failed writing sbom.cdx.json: {e}"))?;
        }
    }

    if let Some(ref url) = opts.repo_url {
        rewrite_exported_repo_urls(&dest_abs, url);
    }

    if let Some(ref holder) = opts.copyright_holder {
        let clean_holder = holder.trim();
        if !clean_holder.is_empty() {
            for rel in [
                "LICENSE",
                "NOTICE",
                "AUTHORS.md",
                "CITATION.cff",
                "deploy/packaging/README.md",
            ] {
                let fp = dest_abs.join(rel);
                if let Ok(txt) = std::fs::read_to_string(&fp) {
                    let replaced = txt
                        .replace("RustMesh Contributors", clean_holder)
                        .replace("Joel Todd (Swarm Mechanics)", clean_holder);
                    if replaced != txt {
                        let _ = std::fs::write(&fp, replaced);
                    }
                }
            }
        }
    }

    // 1. Run pure-Rust clean-room panic & PII auditor (honoring configured `--repo-url` owner slug)
    let audit = crate::cleanroom::run_cleanroom_repo_audit_with_allowed_repo(
        &dest_abs,
        opts.repo_url.as_deref(),
    );
    if audit.get("passed").and_then(Value::as_bool) != Some(true) {
        return Err(format!("Clean-room repo-audit failed: {audit}"));
    }

    // 2. Verify zero Unicode em-dashes (0x2014) and zero broken relative Markdown links
    let (file_count, em_dash_hits, broken_links) = verify_markdown_links_and_typography(&dest_abs);
    if !em_dash_hits.is_empty() {
        return Err(format!(
            "Export blocked: found {} Unicode em-dash (0x2014) hit(s): {}",
            em_dash_hits.len(),
            em_dash_hits.into_iter().take(10).collect::<Vec<_>>().join("; ")
        ));
    }
    if !broken_links.is_empty() {
        return Err(format!(
            "Export blocked: found {} broken relative Markdown link(s): {}",
            broken_links.len(),
            broken_links.into_iter().take(15).collect::<Vec<_>>().join("; ")
        ));
    }

    // 3. Optional Git initialization or squashed commit (with sanitized repo-local identity)
    if opts.init_git {
        run_git(&dest_abs, &["init", "-b", "main"])?;
        run_git(&dest_abs, &["config", "user.name", &opts.author_name])?;
        run_git(&dest_abs, &["config", "user.email", &opts.author_email])?;
        if let Some(ref url) = opts.repo_url {
            let clean_remote = url.trim();
            if !clean_remote.is_empty() {
                run_git(&dest_abs, &["remote", "add", "origin", clean_remote])?;
            }
        }
        run_git(&dest_abs, &["add", "-A"])?;
        run_git(
            &dest_abs,
            &[
                "-c",
                &format!("user.name={}", opts.author_name),
                "-c",
                &format!("user.email={}", opts.author_email),
                "commit",
                "-m",
                msg,
            ],
        )?;
    } else if opts.sync_existing {
        run_git(&dest_abs, &["config", "user.name", &opts.author_name])?;
        run_git(&dest_abs, &["config", "user.email", &opts.author_email])?;
        if let Some(ref url) = opts.repo_url {
            let clean_remote = url.trim();
            if !clean_remote.is_empty() {
                let _ = run_git(&dest_abs, &["remote", "set-url", "origin", clean_remote])
                    .or_else(|_| run_git(&dest_abs, &["remote", "add", "origin", clean_remote]));
            }
        }
        run_git(&dest_abs, &["add", "-A"])?;
        let mut diff_cmd = Command::new("git");
        diff_cmd.current_dir(&dest_abs).args(["diff", "--cached", "--name-only"]);
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            diff_cmd.creation_flags(0x0800_0000);
        }
        let diff = diff_cmd
            .output()
            .map_err(|e| format!("git diff failed: {e}"))?;
        if !String::from_utf8_lossy(&diff.stdout).trim().is_empty() {
            run_git(
                &dest_abs,
                &[
                    "-c",
                    &format!("user.name={}", opts.author_name),
                    "-c",
                    &format!("user.email={}", opts.author_email),
                    "commit",
                    "-m",
                    msg,
                ],
            )?;
        }
    }

    Ok(json!({
        "ok": true,
        "destination": dest_abs.display().to_string(),
        "exported_files": file_count,
        "repo_audit": audit,
        "em_dash_hits": 0,
        "broken_markdown_links": 0,
    }))
}

fn copy_dir_filtered(src: &Path, dst: &Path, exclude_files: &[&str]) -> Result<(), String> {
    std::fs::create_dir_all(dst)
        .map_err(|e| format!("mkdir '{}' failed: {e}", dst.display()))?;
    let entries = std::fs::read_dir(src)
        .map_err(|e| format!("read_dir '{}' failed: {e}", src.display()))?;
    for ent in entries.flatten() {
        let p = ent.path();
        let name = ent.file_name();
        let name_str = name.to_str().unwrap_or("");
        if matches!(name_str, "target" | ".git" | "__pycache__" | "node_modules")
            || exclude_files.contains(&name_str)
        {
            continue;
        }
        let target = dst.join(&name);
        if p.is_dir() {
            copy_dir_filtered(&p, &target, exclude_files)?;
        } else if p.is_file() {
            std::fs::copy(&p, &target)
                .map_err(|e| format!("copy '{}' failed: {e}", p.display()))?;
        }
    }
    Ok(())
}

fn rewrite_exported_repo_urls(dest_abs: &Path, raw_url: &str) {
    let clean = raw_url.trim().trim_end_matches('/').trim_end_matches(".git");
    if clean.is_empty() {
        return;
    }
    let mut exported_files = Vec::new();
    collect_non_git_files(dest_abs, &mut exported_files);
    for fp in exported_files {
        let norm = fp.to_string_lossy().replace('\\', "/");
        if norm.ends_with("rustmesh-node/src/cleanroom.rs")
            || norm.ends_with("rustmesh-node/src/script_ops/cleanroom_export.rs")
        {
            continue;
        }
        let ext = fp.extension().and_then(|e| e.to_str()).unwrap_or("");
        let fname = fp.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let is_text = matches!(
            ext,
            "rs" | "toml"
                | "md"
                | "txt"
                | "ps1"
                | "sh"
                | "cmd"
                | "command"
                | "yml"
                | "yaml"
                | "rb"
                | "json"
                | "cff"
                | "service"
        ) || matches!(fname, "NOTICE" | "LICENSE");
        if !is_text {
            continue;
        }
        if let Ok(txt) = std::fs::read_to_string(&fp) {
            let replaced = txt
                .replace("https://github.com/rustmesh/rustmesh", clean)
                .replace("https://github.com/joel-todd/RustMesh", clean)
                .replace("https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh", clean)
                .replace("https://github.com/JT5555/RustMesh", clean);
            if replaced != txt {
                let _ = std::fs::write(&fp, replaced);
            }
        }
    }
}

fn verify_markdown_links_and_typography(root: &Path) -> (usize, Vec<String>, Vec<String>) {
    let mut all_files = Vec::new();
    collect_non_git_files(root, &mut all_files);
    let count = all_files.len();
    let mut em_hits = Vec::new();
    let mut broken = Vec::new();
    let em_char = char::from_u32(0x2014).unwrap_or('-');

    for path in all_files {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let is_text = matches!(
            ext,
            "rs" | "toml"
                | "md"
                | "txt"
                | "ps1"
                | "sh"
                | "cmd"
                | "command"
                | "yml"
                | "yaml"
                | "html"
                | "svg"
                | "json"
                | "service"
                | "rb"
                | "cff"
        );
        if !is_text {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let rel = path.strip_prefix(root).unwrap_or(&path).display().to_string();
        for (idx, line) in raw.lines().enumerate() {
            if line.contains(em_char) {
                em_hits.push(format!("{rel}:{}", idx + 1));
            }
        }
        if ext == "md" {
            if let Some(parent) = path.parent() {
                for link in extract_markdown_targets(&raw) {
                    let clean = link.split('#').next().unwrap_or("").trim();
                    if clean.is_empty()
                        || clean.starts_with("http://")
                        || clean.starts_with("https://")
                        || clean.starts_with("mailto:")
                        || clean.starts_with("file://")
                    {
                        continue;
                    }
                    if !parent.join(clean).exists() {
                        broken.push(format!("{rel} -> {clean}"));
                    }
                }
            }
        }
    }
    (count, em_hits, broken)
}

fn collect_non_git_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for ent in entries.flatten() {
        if ent.file_name().to_str() == Some(".git") {
            continue;
        }
        let p = ent.path();
        if p.is_dir() {
            collect_non_git_files(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

fn extract_markdown_targets(md: &str) -> Vec<String> {
    let mut targets = Vec::new();
    let bytes = md.as_bytes();
    let mut i = 0;
    let mut in_fence = false;
    while i < bytes.len() {
        if i + 3 <= bytes.len() && &bytes[i..i + 3] == b"```" {
            in_fence = !in_fence;
            i += 3;
            continue;
        }
        if !in_fence {
            if i + 2 <= bytes.len() && &bytes[i..i + 2] == b"](" {
                let start = i + 2;
                let mut end = start;
                while end < bytes.len() && bytes[end] != b')' && bytes[end] != b'\n' {
                    end += 1;
                }
                if end < bytes.len() && bytes[end] == b')' {
                    let inner = md[start..end].trim();
                    let tok = inner.split_whitespace().next().unwrap_or("");
                    if !tok.is_empty() {
                        targets.push(tok.to_string());
                    }
                    i = end + 1;
                    continue;
                }
            }
            if i + 5 <= bytes.len() && &bytes[i..i + 5] == b"src=\"" {
                let start = i + 5;
                let mut end = start;
                while end < bytes.len() && bytes[end] != b'"' && bytes[end] != b'\n' {
                    end += 1;
                }
                if end < bytes.len() && bytes[end] == b'"' {
                    targets.push(md[start..end].trim().to_string());
                    i = end + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    targets
}

fn run_git(dir: &Path, args: &[&str]) -> Result<(), String> {
    let mut cmd = Command::new("git");
    cmd.current_dir(dir).args(args);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("git {:?} failed: {e}", args))?;
    if !out.status.success() {
        return Err(format!(
            "git {:?} exited with {}: {}",
            args,
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_workflows_have_valid_yaml_indentation_and_package_names() {
        assert!(PUBLIC_CI_YAML.contains("fetch-depth: 0"));
        assert!(PUBLIC_GITIGNORE.contains(".agent/\n"));
        assert!(PUBLIC_GITIGNORE.contains("\nagent/\n"));
        assert!(PUBLIC_GITIGNORE.contains("\ndecisions/\n"));
        assert!(PUBLIC_GITIGNORE.contains("\n!/crates/**/*.rs\n"));
        assert!(!PUBLIC_CI_YAML.contains("fetch-depth: 50"));
        assert!(PUBLIC_CI_YAML.contains("cargo run -p rustmesh_node -- repo-audit ."));
        assert!(!PUBLIC_CI_YAML.contains("cargo run -p rustmesh-node"));
        assert!(PUBLIC_CI_YAML.contains("permissions:\n  contents: read"));
        assert!(PUBLIC_DEPENDABOT_YAML.contains("package-ecosystem: \"cargo\""));
        assert!(PUBLIC_SCORECARD_YAML.contains("ossf/scorecard-action@"));
        assert!(PUBLIC_SCORECARD_YAML.contains("publish_results: true"));
        assert!(PUBLIC_CODEQL_YAML.contains("languages: rust"));

        let rel = rendered_public_release_yaml();
        assert!(rel.contains("SMOKE_ID=\"oci-smoke\""));
        assert!(rel.contains("SMOKE_ID=\"ci-smoke\""));
        assert!(rel.contains("permissions:\n  contents: read"));
        assert!(rel.contains("on:\n  workflow_dispatch:\n    inputs:\n      tag:\n"));
        assert!(rel.contains(&format!("default: \"v{}\"", env!("CARGO_PKG_VERSION"))));
        assert!(!rel.contains("__VERSION__"));
        assert!(rel.contains("\"target\":\"linux-x86_64\""));
        assert!(rel.contains("\"target\":\"linux-aarch64\""));
        assert!(rel.contains("\"target\":\"windows-x86_64\""));
        assert!(rel.contains("\\\"target\\\":\\\"macos-aarch64\\\""));
        assert!(rel.contains("default: \"macos-latest\""));
        assert!(rel.contains("Live packaged-archive smoke test"));
        assert!(rel.contains("refusing incomplete release publish"));
        assert!(rel.contains("matrix: ${{ fromJson(needs.prepare.outputs.matrix) }}"));
        assert!(!rel.contains("if: ${{ inputs.platforms"));
        assert!(rel.contains("windows-x86_64.zip"));
        assert!(rel.contains("Compress-Archive -Path *"));
        assert!(rel.contains("RUSTMESH_REPO_URL: \"https://github.com/${{ github.repository }}\""));
        assert!(rel.contains("publish-release:\n    needs: build\n    if: ${{ !cancelled() && needs.build.result == 'success' }}\n    runs-on: ubuntu-latest"));
        assert!(rel.contains("merge-multiple: true"));
        assert!(rel.contains("sha256sum \"${ARCHIVES[@]}\" > NEW_SHA256SUMS.txt"));
        assert!(rel.contains("gh release view"));
        assert!(rel.contains("gh release create"));
        assert!(rel.contains("gh release upload"));
        assert!(rel.contains("SHA256SUMS.txt"));
        for (idx, line) in rel.lines().enumerate() {
            assert!(
                !line.starts_with('\t'),
                "tab indentation in release.yml line {}",
                idx + 1
            );
        }
    }

    #[test]
    fn url_rewriter_and_typography_verifier_cover_service_rb_cff_and_command() {
        let tmp = std::env::temp_dir().join(format!("rm_cleanroom_rewrite_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create temp dir");

        let svc = tmp.join("rustmesh-daemon.service");
        let rb = tmp.join("rustmesh.rb");
        let cff = tmp.join("CITATION.cff");
        let cmd = tmp.join("SETUP-MACOS-ONE-CLICK.command");

        std::fs::write(&svc, "Documentation=https://github.com/rustmesh/rustmesh\n").unwrap();
        std::fs::write(&rb, "homepage \"https://github.com/joel-todd/RustMesh\"\n").unwrap();
        std::fs::write(&cff, "repository-code: https://github.com/rustmesh/rustmesh\n").unwrap();
        std::fs::write(&cmd, "REPO=https://github.com/rustmesh/rustmesh\n").unwrap();

        rewrite_exported_repo_urls(&tmp, "https://github.com/ExampleOrg/RustMesh/");

        for f in [&svc, &rb, &cff, &cmd] {
            let txt = std::fs::read_to_string(f).unwrap();
            assert!(
                txt.contains("https://github.com/ExampleOrg/RustMesh"),
                "expected rewritten URL in '{}', got: {txt}",
                f.display()
            );
            assert!(!txt.contains("github.com/rustmesh/rustmesh"));
        }

        // Verify typography checker inspects `.service`, `.rb`, `.cff`, and `.command`
        let em_dash = char::from_u32(0x2014).unwrap();
        std::fs::write(&svc, format!("Description=RustMesh {em_dash} daemon\n")).unwrap();
        let (_count, em_hits, broken) = verify_markdown_links_and_typography(&tmp);
        assert!(broken.is_empty());
        assert!(
            em_hits.iter().any(|h| h.contains("rustmesh-daemon.service")),
            "expected em-dash hit in .service file, got {em_hits:?}"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
