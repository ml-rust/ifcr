<div align="center">

# ifcr

<h3>IFC4, IFC4.3, and buildingSMART IDS 1.0 in pure Rust. Zero C++. Multi-backend.</h3>

<p>
Streaming ISO 10303-21 STEP parser, typed IFC schema graph and georeferencing, GPU-native transform and tessellation pipelines on <a href="https://github.com/ml-rust/numr">numr</a>, and ReDoS-safe IDS 1.0 validation.
</p>

<p>
  <a href="#crates"><strong>Crates</strong></a>
  ·
  <a href="#what-works"><strong>What works</strong></a>
  ·
  <a href="#backends"><strong>Backends</strong></a>
  ·
  <a href="#quick-start"><strong>Quick Start</strong></a>
  ·
  <a href="#building-from-source"><strong>Build</strong></a>
</p>

<p>
  <a href="https://discord.gg/jBhFk9kHPg">
    <img src="https://img.shields.io/discord/1453357769720594543?label=Discord&logo=discord&logoColor=white&color=5865F2" alt="Join the Discord">
  </a>
</p>

<p>
  <a href="https://github.com/ml-rust/ifcr/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/ml-rust/ifcr/ci.yml?branch=main&label=ci" alt="CI status">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/github/license/ml-rust/ifcr" alt="License">
  </a>
  <a href="https://github.com/ml-rust/ifcr/stargazers">
    <img src="https://img.shields.io/github/stars/ml-rust/ifcr?style=social" alt="GitHub stars">
  </a>
</p>

</div>

`ifcr` is a pure-Rust (`#![forbid(unsafe_code)]`) openBIM library for reading, writing, transforming, and validating IFC4 and IFC4.3 ADD2 models without C++, Python, or LGPL dependencies.

It forms the openBIM interchange layer of the `ml-rust` AEC stack. [aecr](https://github.com/ml-rust/aecr) uses `ifcr` for lossless IFC4.3 import/export and IDS validation, while [numr](https://github.com/ml-rust/numr) powers multi-backend world-matrix and geometry evaluation across CPU, CUDA, WebGPU, and WASM.

```text
.ifc file → ifcr-step (SWAR index + CSR) → ifcr-schema (spatial + CRS) → ifcr-geom (numr GPU) → mesh / .aecr-cache
                                                                       ↘ ifcr-ids (IDS 1.0 XML) → compliance report
```

## No C++, no memory-map UB

- **Safe streaming I/O**: Reads from `&[u8]` or any `Read + Seek` with chunked buffering. No `unsafe` and no `mmap` `SIGBUS` risk.
- **Flat SoA and CSR layout**: Entity offsets, inverse references, spatial trees, and placement chains live in flat `u32` arrays with zero pointer chasing.
- **Geodetic precision**: Depth-leveled `4x4` placement chains apply double-precision relative-to-center (`origin_shift_m`) offsets before narrowing to `F32` for WebGPU viewports.
- **Hardened XML & regex**: `ifcr-ids` rejects `<!DOCTYPE` and `<!ENTITY` (XXE-safe) and compiles XSD `pattern` restrictions with a Thompson NFA (no catastrophic backtracking).

## Crates

| Crate | What it does |
| --- | --- |
| [`ifcr-step`](crates/ifcr-step) | 64-byte SWAR structural scanner, zero-alloc lexer, `HEADER` parser, flat `EntityIndex`, ISO 10303-21 escape decoder, `u32` CSR `InverseGraph`, and deterministic STEP writer |
| [`ifcr-schema`](crates/ifcr-schema) | IFC4 / IFC4.3 version detection, 22-char base64 `IfcGuid`, `UnitContext`, flat CSR `SpatialTree`, `PropertyCache`, depth-leveled `PlacementTable`, and `IfcProjectedCRS` / `IfcMapConversion` |
| [`ifcr-geom`](crates/ifcr-geom) | `numr::Runtime`-generic world-matrix evaluation (`F64`/`F32`), `IfcTriangulatedFaceSet` & `IfcExtrudedAreaSolid` tessellators, on-device `scatter_reduce` normals and AABBs, and `rkyv` `.aecr-cache` |
| [`ifcr-ids`](crates/ifcr-ids) | Bounded XML pull reader, buildingSMART IDS 1.0 AST, Thompson-NFA XSD pattern matcher, and `Entity`, `Attribute`, `Property`, and `PartOf` facet validation |

## What works

| Capability | Module | Status |
| --- | --- | --- |
| Streaming STEP Part 21 index, parse, inverse CSR, write | `ifcr::step` | Works (CPU, optional `rayon`) |
| IFC4 / IFC4.3 spatial tree, property sets, `IfcMapConversion` | `ifcr::schema` | Works (`EPSG:3375` tested) |
| Batched world transforms, tessellation, normals, AABBs, `.aecr-cache` | `ifcr::geom` | Works (`CpuRuntime`, `CudaRuntime`, `WgpuRuntime`) |
| buildingSMART IDS 1.0 XML validation | `ifcr::ids` | Works (`Entity`, `Attribute`, `Property`, `PartOf`) |

### Not supported yet

- `IfcBooleanClippingResult` and NURBS `IfcBSplineSurface` tessellation inside `ifcr-geom` (use [cadr](https://github.com/ml-rust/cadr) for exact B-Rep and NURBS evaluation).
- IDS 1.0 `Classification` and `Material` facets.
- Compressed `.ifczip` archive unpacking (pass the extracted `.ifc` stream).

## Backends

`ifcr` compiles cleanly with `--no-default-features` for `wasm32` targets.

| Runtime | Feature | `F64` | `F32` | Notes |
| --- | --- | --- | --- | --- |
| `CpuRuntime` | `default` (`rayon`) or `--no-default-features` | Yes | Yes | Reference backend; single-threaded when `rayon` is off |
| `CudaRuntime` | `cuda` | Yes | Yes | NVIDIA GPUs via `numr/cuda` |
| `WgpuRuntime` | `wgpu` | Rejected cleanly | Yes | WebGPU (`Vulkan`, `Metal`, `DX12`) with 65,535-instance chunking |

## Quick Start

Requires Rust 1.95 or newer.

Index a STEP file, read its spatial tree, and validate it against an IDS 1.0 specification:

```rust,no_run
use std::fs::File;
use std::io::BufReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut ifc = BufReader::new(File::open("building.ifc")?);
    let header = ifcr::step::parse_header(&mut ifc)?;
    println!("schemas: {:?}", header.schemas);

    let index = ifcr::step::index_reader(&mut ifc)?;
    let tree = ifcr::schema::build_spatial_tree_reader(&mut ifc, &index)?;
    println!("entities: {}, spatial nodes: {}", index.len(), tree.node_count());

    let mut ids_file = BufReader::new(File::open("requirements.ids")?);
    let ids = ifcr::ids::parse_ids_reader(&mut ids_file)?;
    let report = ifcr::ids::validate_ids_reader(&mut ifc, &index, &ids)?;
    println!("IDS pass: {}", report.all_passed());
    Ok(())
}
```

Evaluate world placement matrices on any `numr::Runtime` (`CpuRuntime`, `CudaRuntime`, or `WgpuRuntime`):

```rust,no_run
use ifcr::geom::eval_world_matrices_shifted;
use ifcr::schema::PlacementTable;
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

fn run(table: &PlacementTable) -> Result<(), Box<dyn std::error::Error>> {
    let client = CpuClient::new(CpuDevice::new());
    let origin_shift_m = [400_000.0, 350_000.0, 0.0];
    let world = eval_world_matrices_shifted::<CpuRuntime>(&client, table, origin_shift_m, DType::F64)?;
    println!("evaluated {} matrices", world.matrices.shape()[0]);
    Ok(())
}
```

## Building from Source

```bash
git clone https://github.com/ml-rust/ifcr.git
cd ifcr
cargo nextest run --workspace
cargo nextest run --workspace --no-default-features
cargo clippy --workspace --all-targets -- -D warnings
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
