# Linux `.deb` & AppImage Packaging (`RustMesh v2.7.0`)

Build a native `.deb` package from a local `--release --workspace` build:

```bash
mkdir -p build/deb/DEBIAN build/deb/usr/local/bin build/deb/usr/share/applications
cp packaging/linux/DEBIAN/control build/deb/DEBIAN/control
cp packaging/linux/rustmesh-studio.desktop build/deb/usr/share/applications/
cp target/release/rustmesh-daemon target/release/rustmesh-node \
   target/release/rustmesh-studio target/release/rustmesh-tray build/deb/usr/local/bin/
chmod 0755 build/deb/usr/local/bin/rustmesh-*
dpkg-deb --build build/deb rustmesh_2.7.0_amd64.deb
```

Or install directly into `~/.local/bin` without root via the built-in pure-Rust installer:

```bash
./target/release/rustmesh-node install
```
