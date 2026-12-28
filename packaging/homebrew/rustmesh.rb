class Rustmesh < Formula
  desc "Pure-Rust distributed local AI cluster with encrypted QUIC GPU pooling and HorizonKV"
  homepage "https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh"
  url "https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh/archive/refs/tags/v2.6.0.tar.gz"
  license "Apache-2.0"
  head "https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh.git", branch: "main"

  depends_on "rust" => :build

  def install
    system "cargo", "build", "--release", "--workspace", "--locked"
    bin.install "target/release/rustmesh-daemon"
    bin.install "target/release/rustmesh-node"
    bin.install "target/release/rustmesh-studio"
    bin.install "target/release/rustmesh-tray"
  end

  def caveats
    <<~EOS
      Start the local OpenAI-compatible Hub daemon:
        rustmesh-daemon

      Launch the desktop control console:
        rustmesh-studio

      Build a double-clickable macOS .app bundle:
        rustmesh-node package-macos-app --source-dir #{bin} --out ~/Applications
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/rustmesh-node --version")
    json_out = shell_output("printf '{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\\n' | #{bin}/rustmesh-node mcp-server")
    assert_match "2025-03-26", json_out
  end
end
