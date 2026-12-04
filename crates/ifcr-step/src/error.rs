use thiserror::Error;

/// Errors returned while lexing, parsing, or indexing a STEP Part 21 stream.
#[derive(Debug, Error)]
pub enum StepError {
    /// I/O error encountered while reading from the underlying stream.
    #[error("I/O error at byte {offset}: {source}")]
    Io {
        /// Byte offset in the stream where the operation failed.
        offset: u64,
        /// Underlying standard library I/O error.
        #[source]
        source: std::io::Error,
    },
    /// Input exceeded a configured safety or resource limit.
    #[error("STEP limit exceeded for {kind}: {actual} > {limit}")]
    LimitExceeded {
        /// Name of the exceeded limit field.
        kind: &'static str,
        /// Observed value.
        actual: u64,
        /// Configured upper limit.
        limit: u64,
    },
    /// Malformed ISO 10303-21 syntax at a byte offset.
    #[error("invalid STEP syntax at byte {offset}: {detail}")]
    Syntax {
        /// Byte offset from the start of the stream.
        offset: u64,
        /// Static description of the syntax error.
        detail: &'static str,
    },
    /// Duplicate entity identifier encountered under strict duplicate policy.
    #[error("duplicate entity #{id} at byte {offset} (first seen at byte {first_offset})")]
    DuplicateEntityId {
        /// Numeric STEP entity identifier.
        id: u64,
        /// Byte offset of the duplicate record.
        offset: u64,
        /// Byte offset of the first record with this identifier.
        first_offset: u64,
    },
    /// Required STEP Part 21 section or header entity is absent.
    #[error("missing required STEP section: {section}")]
    MissingSection {
        /// Name of the missing section or mandatory header entity.
        section: &'static str,
    },
    /// Stream ended unexpectedly before completing a STEP construct.
    #[error("unexpected end of STEP stream at byte {offset}: {context}")]
    Truncated {
        /// Byte offset where truncation was detected.
        offset: u64,
        /// Construct being scanned when EOF occurred.
        context: &'static str,
    },
}
