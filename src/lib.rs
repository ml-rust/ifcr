//! Pure-Rust streaming ISO 10303-21 STEP, IFC4 / IFC4.3 ADD2, and IDS library.

pub mod cache;
pub mod error;

pub use cache::{
    AecrCacheReader, AecrCacheWriter, CacheBuildReport, CachedElementIndex, CachedElementPayload,
    CachedProperty, CachedPropertySet, CachedPropertyValue, STREAMING_CACHE_MAGIC,
    STREAMING_CACHE_VERSION,
};
pub use error::IfcError;
pub use ifcr_geom as geom;
pub use ifcr_ids as ids;
pub use ifcr_schema as schema;
pub use ifcr_step as step;
