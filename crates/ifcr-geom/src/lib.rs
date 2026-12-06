//! Fast IFC extrusion/mesh tessellation, `numr` GPU transforms, and `.aecr-cache` storage.

mod boolean;
mod brep;
mod cache;
mod config;
mod csg;
mod curve;
mod error;
mod mesh;
mod polygon;
mod profile;
mod step_io;
mod sweep;
mod transforms;
mod trimesh;

pub use cache::{
    ArchivedMeshCache, CACHE_FORMAT_VERSION, CACHE_MAGIC, MeshCache, access_mesh_cache,
    align_cache_bytes, load_mesh_buffer, read_cache_bytes,
};
pub use config::{MeshLod, TessellationConfig};
pub use error::GeomError;
pub use mesh::{HostMeshChunk, MeshBuffer, tessellate_products_bytes, tessellate_products_reader};
pub use transforms::{eval_product_matrices, eval_world_matrices, eval_world_matrices_shifted};
