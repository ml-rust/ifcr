# Changelog

All notable changes to `ifcr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`ifcr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2026-12-09

### Added

- `ifcr-schema`: add `IfcSchemaVersion::Ifc2x3` (`IFC2X3`, `IFC2X3_TC1`) detection and metadata support alongside IFC4 and IFC4.3. Handle the new enum variant in exhaustive matches.
- `ifcr`: add 100-model multi-schema IFC corpus integration harness (`tests/ifc_corpus_100.rs`) covering 10 archetypes across IFC2x3, IFC4, and IFC4.3 with zero silent drops, deterministic GUIDs, and bounded reader streaming parity.

## [0.5.0] - 2026-12-08

### Added

- `ifcr-step`: add zero-copy `StepByteIndex` with O(N) type-grouped CSR and `BorrowedRecord` / `RawArg` attribute slicing for large STEP files.
- `ifcr-schema`: add `IfcRelDefinesByType` type inheritance and merged property extraction (`types`), `IfcPresentationLayerAssignment` / `IfcPresentationLayerWithStyle` (`layers`), `ElementMetadata` (`metadata`), and IFC 4.3 `IfcAlignment` horizontal/vertical decoding, exact `f64` evaluation, `IfcLinearPlacement` resolution, and sub-micrometer vertical profile export (`alignment`, `placement`).
- `ifcr-geom`: add `IfcMappedItem` prototype caching and instanced scene output (`instancing`), structured copyable `ImportDiagnosticReport` with zero silent drops (`diagnostics`), `IfcTrimmedCurve` / `IfcCompositeCurve` / `IfcCircle` rebar curves (`curve`), `I`/`L`/`T`/`U` steel profiles (`profile`), open-shell BFS winding orientation + upward roof normalization (`brep`), boolean void openings, and `'Axis'` wall fallback (`mesh`).

## [0.4.0] - 2026-12-06

### Added

- `ifcr-geom`: add IFC4.3 tessellation for `IFCFACETEDBREP`, `IFCPOLYGONALFACESET`, `IFCSWEPTDISKSOLID` (Rotation-Minimizing Frame), `IFCREVOLVEDAREASOLID`, and `IFCBOOLEANRESULT`/`IFCBOOLEANCLIPPINGRESULT` (half-space caps and solid CSG).
- `ifcr-geom`: add `f64` geodetic `origin_shift_m` subtraction before `f32` vertex emission across `TessellationConfig`, `MeshBuffer`, and `ArchivedMeshCache`.
- `ifcr::zip`: add pure-Rust `flate2` Deflate (`method 8`) and `Stored` (`method 0`) ZIP streaming (`ZipArchiveReader`, `ZipArchiveWriter`, `.ifcZIP` helpers) with IEEE CRC-32 and zip-bomb limits.

## [0.3.0] - 2026-12-06

### Added

- `ifcr`: add zero-`unsafe` streaming `.aecr-cache` binary archive (`AecrCacheWriter`, `AecrCacheReader`) with IEEE CRC-32 and `rkyv` bytecheck validation, plus `fluxbench` 50k-element benchmark suite.

## [0.2.0] - 2026-12-05

### Added

- `workspace`: streaming ISO 10303-21 STEP reader/writer, IFC4/IFC4.3 ADD2 schema and `IfcMapConversion`, fast preview mesh extraction, and buildingSMART IDS 1.0 validator.

[Unreleased]: https://github.com/ml-rust/ifcr/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/ml-rust/ifcr/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/ml-rust/ifcr/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/ml-rust/ifcr/releases/tag/v0.3.0
