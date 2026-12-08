//! Fast IFC extrusion/mesh tessellation, `numr` GPU transforms, and `.ifcr-cache` storage.

mod boolean;
mod brep;
mod cache;
mod config;
mod csg;
mod curve;
mod diagnostics;
mod error;
mod instancing;
mod mesh;
mod polygon;
mod profile;
mod step_io;
mod sweep;
mod transforms;
mod trimesh;

pub use brep::orient_open_shell_consistent;
pub use cache::{
    ArchivedMeshCache, CACHE_FORMAT_VERSION, CACHE_MAGIC, MeshCache, access_mesh_cache,
    align_cache_bytes, load_mesh_buffer, read_cache_bytes,
};
pub use config::{MeshLod, TessellationConfig};
pub use diagnostics::{DiagnosticReason, ImportDiagnosticEntry, ImportDiagnosticReport};
pub use error::GeomError;
pub use instancing::{InstancedScene, MappedInstance, MappedMeshProto};
pub use mesh::{
    HostMeshChunk, MeshBuffer, tessellate_products_bytes, tessellate_products_instanced_bytes,
    tessellate_products_instanced_reader, tessellate_products_reader,
    tessellate_products_with_report_bytes, tessellate_products_with_report_reader,
};
pub use transforms::{eval_product_matrices, eval_world_matrices, eval_world_matrices_shifted};
pub use trimesh::TriMesh;
