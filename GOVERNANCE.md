# Governance

## Maintainer Model

RustMesh is maintainer-led to preserve architectural coherence, pure-Rust performance discipline, zero-trust security invariants, and Apache-2.0 licence clarity as the community grows.

## Roles

- **Project Maintainers:** steward architectural direction, release signing, security response, and merge decisions.
- **Area Maintainers:** review and guide contributions within specific crates (`rustmesh-core`, `rustmesh-hw`, `rustmesh-net`, `rustmesh-daemon`, `rustmesh-node`, `rustmesh-studio`, `rustmesh-tray`).
- **Security Maintainers:** triage confidential vulnerability reports and coordinate patches before public disclosure.
- **Contributors:** submit bug fixes, hardware qualification profiles, benchmarks, documentation improvements, and feature pull requests.

## Decision Process

- Routine bug fixes, hardware tuning profiles, and modular improvements merge via pull-request review with passing `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and `rustmesh-node repo-audit .`.
- Changes affecting wire protocols, security boundaries, or core scheduling contracts should open a brief proposal stating alternatives, benchmarks, risks, and rollback strategy.

## Licence & Clean-Room Provenance

- RustMesh is licensed strictly under the **Apache License 2.0** to preserve OSI open-source status, corporate and Linux-distribution compatibility, and Section 3 patent protection for all users.
- Maintainers reject contributions generated or co-authored by Anthropic Claude / Claude Code and quarantine any upstream dependency or reference repository that switches to non-OSI or discriminatory licences (including `MITNC-1.0` / `LicenseRef-MITNC-1.0`) via `rustmesh-node repo-audit` and `rustmesh-node upstream-check`.
