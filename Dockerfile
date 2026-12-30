# syntax=docker/dockerfile:1
# SPDX-License-Identifier: Apache-2.0
# Minimal, hardened non-root OCI image for RustMesh MCP (`rustmesh-node mcp-server`).
#
# Default stage (`runtime`) builds cleanly from source via plain `docker build .`
# so automated MCP sandboxes (M8ven, Glama, local Docker) can build and execute
# `rustmesh-node mcp-server` with zero pre-staged host artifacts.
#
# Fast CI multi-arch build from pre-built release binaries:
#   docker build --target runtime-prebuilt --platform linux/amd64,linux/arm64 -t ghcr.io/<owner>/rustmesh:<ver> .

FROM gcr.io/distroless/cc-debian12:nonroot@sha256:9dac0a79194e45a7da0158a9c6da57b217585af0786db3845d1f0ec1a0dd182f AS runtime-prebuilt
ARG TARGETARCH
LABEL org.opencontainers.image.title="RustMesh MCP Server"
LABEL org.opencontainers.image.description="Pure-Rust MCP server for distributed local GPU pooling over Mutual-Ed25519 QUIC TLS 1.3"
LABEL org.opencontainers.image.source="https://github.com/joel-todd/RustMesh"
LABEL io.modelcontextprotocol.server.name="io.github.joel-todd/rustmesh"
LABEL org.opencontainers.image.licenses="Apache-2.0"
COPY prebuilt/${TARGETARCH}/rustmesh-node /usr/local/bin/rustmesh-node
ENTRYPOINT ["/usr/local/bin/rustmesh-node"]
CMD ["mcp-server"]

FROM rust:1-bookworm@sha256:2c873f08f668851095c2df73442a1a3097ba696d5a3ad46b05b52b69cf6b2e19 AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN cargo build --release -p rustmesh_node --bin rustmesh-node

FROM gcr.io/distroless/cc-debian12:nonroot@sha256:9dac0a79194e45a7da0158a9c6da57b217585af0786db3845d1f0ec1a0dd182f AS runtime
LABEL org.opencontainers.image.title="RustMesh MCP Server"
LABEL org.opencontainers.image.description="Pure-Rust MCP server for distributed local GPU pooling over Mutual-Ed25519 QUIC TLS 1.3"
LABEL org.opencontainers.image.source="https://github.com/joel-todd/RustMesh"
LABEL io.modelcontextprotocol.server.name="io.github.joel-todd/rustmesh"
LABEL org.opencontainers.image.licenses="Apache-2.0"
COPY --from=builder /src/target/release/rustmesh-node /usr/local/bin/rustmesh-node
ENTRYPOINT ["/usr/local/bin/rustmesh-node"]
CMD ["mcp-server"]
