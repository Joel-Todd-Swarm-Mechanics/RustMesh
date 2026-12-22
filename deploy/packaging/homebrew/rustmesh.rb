class Rustmesh < Formula
  desc "Zero-trust pure-Rust distributed GPU compute mesh and native desktop control plane"
  homepage "https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh"
  license "Apache-2.0"
  head "https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh.git", branch: "main"

  # For tagged stable releases, uncomment and populate the release tarball SHA-256:
  # url "https://github.com/Joel-Todd-Swarm-Mechanics/RustMesh/archive/refs/tags/v2.3.0.tar.gz"
  # sha256 "<release-tarball-sha256>"

  depends_on "rust" => :build

  on_linux do
    depends_on "pkg-config" => :build
    depends_on "libxkbcommon"
    depends_on "wayland"
    depends_on "libx11"
    depends_on "mesa"
  end

  def install
    system "cargo", "install", *std_cargo_args(path: "crates/rustmesh-daemon")
    system "cargo", "install", *std_cargo_args(path: "crates/rustmesh-node")
    system "cargo", "install", *std_cargo_args(path: "crates/rustmesh-studio")
    system "cargo", "install", *std_cargo_args(path: "crates/rustmesh-tray")
  end

  test do
    output = shell_output("#{bin}/rustmesh-node doctor --json")
    assert_match "\"ok\": true", output
  end
end
