# syntax=docker/dockerfile:1
# SPDX-License-Identifier: Apache-2.0
# Minimal, hardened non-root OCI image for RustMesh MCP (`rustmesh-node mcp-server`).
#
# Local full source build:
#   docker build -t rustmesh-mcp .
#
# Fast CI multi-arch build from pre-built release binaries:
#   docker build --target runtime-prebuilt --platform linux/amd64,linux/arm64 -t ghcr.io/<owner>/rustmesh:<ver> .

FROM rust:1-bookworm AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN cargo build --release -p rustmesh_node --bin rustmesh-node

FROM gcr.io/distroless/cc-debian12:nonroot AS runtime
LABEL org.opencontainers.image.title="RustMesh MCP Server"
LABEL org.opencontainers.image.description="Pure-Rust MCP server for distributed local GPU pooling over Mutual-Ed25519 QUIC TLS 1.3"
LABEL org.opencontainers.image.source="https://github.com/joel-todd/RustMesh"
LABEL io.modelcontextprotocol.server.name="io.github.joel-todd/rustmesh"
LABEL org.opencontainers.image.licenses="Apache-2.0"
COPY --from=builder /src/target/release/rustmesh-node /usr/local/bin/rustmesh-node
ENTRYPOINT ["/usr/local/bin/rustmesh-node"]
CMD ["mcp-server"]

FROM gcr.io/distroless/cc-debian12:nonroot AS runtime-prebuilt
ARG TARGETARCH
LABEL org.opencontainers.image.title="RustMesh MCP Server"
LABEL org.opencontainers.image.description="Pure-Rust MCP server for distributed local GPU pooling over Mutual-Ed25519 QUIC TLS 1.3"
LABEL org.opencontainers.image.source="https://github.com/joel-todd/RustMesh"
LABEL io.modelcontextprotocol.server.name="io.github.joel-todd/rustmesh"
LABEL org.opencontainers.image.licenses="Apache-2.0"
COPY prebuilt/${TARGETARCH}/rustmesh-node /usr/local/bin/rustmesh-node
ENTRYPOINT ["/usr/local/bin/rustmesh-node"]
CMD ["mcp-server"]
