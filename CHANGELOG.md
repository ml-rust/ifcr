# Changelog

All notable changes to `ifcr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`ifcr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-06

### Added

- `ifcr`: add zero-`unsafe` streaming `.aecr-cache` binary archive (`AecrCacheWriter`, `AecrCacheReader`) with IEEE CRC-32 and `rkyv` bytecheck validation, plus `fluxbench` 50k-element benchmark suite.

## [0.2.0] - 2026-12-05

### Added

- `workspace`: streaming ISO 10303-21 STEP reader/writer, IFC4/IFC4.3 ADD2 schema and `IfcMapConversion`, fast preview mesh extraction, and buildingSMART IDS 1.0 validator.

[Unreleased]: https://github.com/ml-rust/ifcr/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/ml-rust/ifcr/releases/tag/v0.3.0
