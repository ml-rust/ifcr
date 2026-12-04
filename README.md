# ifcr

Pure-Rust streaming ISO 10303-21 STEP, IFC4 / IFC4.3 ADD2, and buildingSMART IDS library for the `ml-rust` ecosystem.

## Workspace Layout

- `crates/ifcr-step`: Two-pass parallel STEP Part 21 lexer, offset indexer, and inverse CSR adjacency graph.
- `crates/ifcr-schema`: Typed IFC4 and IFC4.3 ADD2 entity codecs and CRS georeferencing (`IfcMapConversion`).
- `crates/ifcr-geom`: Fast extrusion/mesh tessellation and lazy B-Rep hydration cache.
- `crates/ifcr-ids`: Native buildingSMART Information Delivery Specification (IDS) validator.

## Build & Test

```sh
cargo nextest run --workspace --all-targets
cargo test --workspace --doc
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
