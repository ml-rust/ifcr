//! Pure-Rust streaming ISO 10303-21 STEP, IFC4 / IFC4.3 ADD2, and IDS library.

pub mod cache;
pub mod error;
pub mod zip;

pub use cache::{
    CacheBuildReport, CachedElementIndex, CachedElementPayload, CachedProperty, CachedPropertySet,
    CachedPropertyValue, IfcrCacheReader, IfcrCacheWriter, STREAMING_CACHE_MAGIC,
    STREAMING_CACHE_VERSION,
};
pub use error::IfcError;
pub use ifcr_geom as geom;
pub use ifcr_ids as ids;
pub use ifcr_schema as schema;
pub use ifcr_step as step;
pub use zip::{
    ZipArchiveReader, ZipArchiveWriter, ZipCompression, ZipEntryInfo, ZipLimits, crc32_ieee,
    read_ifczip_bytes, read_zip_bytes, read_zip_reader, stream_ifczip_to, write_ifczip_bytes,
    write_ifczip_writer, write_zip_bytes, write_zip_writer,
};
