## Summary

- Issue or goal:
- Concise summary of changes:

## OS & Hardware Verification

- Tested OS(es) (`Windows` / `Linux` / `macOS`):
- Tested GPU(s) or CPU fallback:
- Exact verification commands and exit codes:

## Licence & Clean-Room Provenance

- Third-party crates or upstream references touched (`none` or list with SPDX licence):
- Confirm Apache-2.0 compatibility:

## Mandatory Checklist

- [ ] Every commit includes a DCO sign-off (`git commit -s` / `Signed-off-by:`) under `DCO.md`.
- [ ] **No Claude / Anthropic generation:** No part of this PR was generated, co-authored, refactored, or translated using Anthropic Claude models or Claude Code.
- [ ] **No `MITNC` or non-OSI contamination:** No code, kernel, config, dataset, or dependency derives from `MITNC-1.0` (`LicenseRef-MITNC-1.0`), `GPL`/`AGPL`, `SSPL`, `BUSL`, or any non-OSI licence.
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes with 0 warnings.
- [ ] `cargo test --workspace` passes across all workspace crates.
- [ ] `./target/release/rustmesh-node repo-audit .` passes with 0 panics, 0 hardcodes, 0 PII hits, and 0 provenance violations.
