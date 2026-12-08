//! Unified error type for top-level `ifcr` operations and `.ifcr-cache` streaming I/O.

use thiserror::Error;

/// Errors returned by top-level `ifcr` streaming cache and IFC processing APIs.
#[derive(Debug, Error)]
pub enum IfcError {
    /// Underlying STEP Part 21 lexing, indexing, or value parsing error.
    #[error("STEP error: {0}")]
    Step(#[from] ifcr_step::StepError),
    /// Underlying IFC schema decoding, placement, or property extraction error.
    #[error("schema error: {0}")]
    Schema(#[from] ifcr_schema::SchemaError),
    /// Underlying geometry tessellation or mesh cache error.
    #[error("geometry error: {0}")]
    Geom(#[from] ifcr_geom::GeomError),
    /// Underlying buildingSMART IDS parsing or validation error.
    #[error("IDS error: {0}")]
    Ids(#[from] ifcr_ids::IdsError),
    /// Standard I/O error while reading, seeking, or writing cache files.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Malformed, corrupted, truncated, or unsupported `.ifcr-cache` archive.
    #[error("cache error: {detail}")]
    Cache {
        /// Explanation of the cache error.
        detail: String,
    },
    /// Malformed, corrupted, truncated, or unsupported ZIP / `.ifcZIP` archive.
    #[error("ZIP archive error: {detail}")]
    Zip {
        /// Explanation of the ZIP archive error.
        detail: String,
    },
    /// Requested `GlobalId` does not exist in the opened `.ifcr-cache` index.
    #[error("element not found in cache: {global_id}")]
    NotFound {
        /// Missing IFC `GlobalId`.
        global_id: String,
    },
}
