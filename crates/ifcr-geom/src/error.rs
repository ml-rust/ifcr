use ifcr_schema::SchemaError;
use ifcr_step::StepError;
use numr::dtype::DType;
use thiserror::Error;

/// Errors returned while evaluating placements, tessellating IFC geometry, or accessing caches.
#[derive(Debug, Error)]
pub enum GeomError {
    /// Underlying STEP Part 21 lexing, indexing, or value parsing error.
    #[error("STEP error: {0}")]
    Step(#[from] StepError),
    /// Underlying IFC schema decoding or placement hierarchy error.
    #[error("schema error: {0}")]
    Schema(#[from] SchemaError),
    /// Tensor backend allocation, arithmetic, or transfer error.
    #[error("tensor error: {0}")]
    Tensor(#[from] numr::error::Error),
    /// Requested compute dtype is unsupported or not floating-point on the active runtime.
    #[error("unsupported tensor dtype {dtype} for runtime {runtime}: use F32 or F64")]
    UnsupportedDType {
        /// Requested tensor dtype.
        dtype: DType,
        /// Target runtime name.
        runtime: &'static str,
    },
    /// Malformed, degenerate, or self-intersecting IFC geometric representation.
    #[error("invalid geometry on #{entity_id} ({entity_type}): {detail}")]
    InvalidGeometry {
        /// STEP entity identifier `#id` (or `0` when not bound to a single entity).
        entity_id: u64,
        /// Uppercase STEP entity type name or geometry domain.
        entity_type: String,
        /// Explanation of the geometry error.
        detail: &'static str,
    },
    /// Mesh face or placement index is out of bounds.
    #[error("index {index} out of bounds on #{entity_id} (length {len})")]
    IndexOutOfBounds {
        /// STEP entity identifier `#id` (or `0` when table-wide).
        entity_id: u64,
        /// Observed out-of-bounds index.
        index: i64,
        /// Valid target element or vertex count.
        len: usize,
    },
    /// Mesh buffer, polygon, or representation recursion exceeded a configured limit.
    #[error("geometry limit exceeded for {kind}: {actual} > {limit}")]
    LimitExceeded {
        /// Name of the exceeded limit.
        kind: &'static str,
        /// Observed count or depth.
        actual: u64,
        /// Configured upper bound.
        limit: u64,
    },
    /// Mesh cache header validation or archive decoding failed.
    #[error("mesh cache error: {detail}")]
    Cache {
        /// Explanation of the cache error.
        detail: String,
    },
    /// Standard I/O error while reading or writing geometry caches.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
