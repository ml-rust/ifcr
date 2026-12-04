<div align="center">

# ifcr

<h3>Read, write, and validate IFC building models in pure Rust.</h3>

<p>
Open-source IFC4, IFC4.3, and IDS 1.0 library with no C++ or Python dependencies, built on <a href="https://github.com/ml-rust/numr">numr</a> for CPU and GPU execution.
</p>

<p>
  <a href="#crates"><strong>Crates</strong></a>
  ·
  <a href="#backends"><strong>Backends</strong></a>
  ·
  <a href="#quick-start"><strong>Example</strong></a>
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

`ifcr` is a pure-Rust library for working with openBIM files (`.ifc` and `.ids`). It lets you parse IFC4 and IFC4.3 models, inspect building hierarchy and properties, compute world transforms and meshes on CPU or GPU, and check models against buildingSMART IDS 1.0 rules.

- Pure Rust with no C++ bindings, no LGPL runtime, and no Python required.
- Runs on CPU by default, with optional CUDA and WebGPU backends via [numr](https://github.com/ml-rust/numr), and builds without threads for WebAssembly (`--no-default-features`).
- Used by [aecr](https://github.com/ml-rust/aecr) as its openBIM import, export, and validation layer.

Not supported yet:

- Complex boolean clipping and NURBS surface tessellation inside `ifcr-geom` (handled by [cadr](https://github.com/ml-rust/cadr)).
- IDS 1.0 `Classification` and `Material` facets.
- Unpacking `.ifczip` archives directly (pass the extracted `.ifc` stream).

## Crates

| Crate | What it does |
| --- | --- |
| [`ifcr-step`](crates/ifcr-step) | Read, index, and write ISO 10303-21 STEP files |
| [`ifcr-schema`](crates/ifcr-schema) | Building spatial tree, GUIDs, units, properties, placements, and map coordinates |
| [`ifcr-geom`](crates/ifcr-geom) | World transforms, mesh tessellation, normals, bounding boxes, and disk caching |
| [`ifcr-ids`](crates/ifcr-ids) | Check IFC models against buildingSMART IDS 1.0 XML rules |

## Backends

| Runtime | Feature | Precision | Notes |
| --- | --- | --- | --- |
| `CpuRuntime` | Default (`rayon`) or `--no-default-features` | `F64`, `F32` | Default backend; works on WebAssembly without `rayon` |
| `CudaRuntime` | `cuda` | `F64`, `F32` | NVIDIA GPUs via `numr/cuda` |
| `WgpuRuntime` | `wgpu` | `F32` | Vulkan, Metal, and DirectX 12 via `numr/wgpu` |

## Quick Start

Requires Rust 1.95 or newer.

Read an IFC file, inspect its spatial structure, and check it against an IDS file:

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

## Building from Source

```bash
git clone https://github.com/ml-rust/ifcr.git
cd ifcr
cargo nextest run --workspace
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
