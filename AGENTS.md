# AGENTS.md

Workspace rules for `ifcr` — pure-Rust streaming ISO 10303-21 STEP, IFC4/IFC4.3, and buildingSMART IDS library.

## Architectural Invariants

- **Zero `unsafe`**: `unsafe_code = "forbid"` across the workspace. Use buffered chunked file reads (`pread` / `std::io::Seek` + `Read`), never `memmap2` (`SIGBUS` UB on external truncation).
- **Zero-DOM two-pass streaming**: Pass 1 indexes entity byte offsets and inverse CSR adjacency lists in parallel with `rayon`. Pass 2 hydrates requested spatial containers on demand.
- **No panics on hostile input**: All STEP/IFC/IDS files are untrusted. Enforce explicit depth, entity-count, and allocation caps. Return structured `thiserror` errors.
- **Oracle verification**: Validate round-trip IFC4 and IFC4.3 ADD2 files against an independent schema oracle in tests, never against our own writer alone.
- **Small modules**: Keep source files focused (~200–500 LOC). Never accumulate monolithic parser or schema files.

## Public Repo Hygiene

- Never put internal plans, research notes, strategic direction, or dev logs in `README.md`, `docs/`, code comments, or commits. Keep them in gitignored `research/`, `plans/`, or `devlog/`.
- Commit `Cargo.lock` only when resolved against published crates.io versions. Never commit a `Cargo.lock` generated with local `.cargo/config.toml` `[patch.crates-io]` overrides, `.cargo/config.toml`, machine-local paths, or downstream deployment details.

## Build & Test

- Check before committing:
  - `cargo fmt --all --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo doc --workspace --no-deps` (with `RUSTDOCFLAGS="-D warnings"`)
  - `cargo nextest run --workspace --all-targets`
  - `cargo test --workspace --doc`
