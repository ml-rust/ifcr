//! Two-pass parallel ISO 10303-21 STEP Part 21 lexer and offset indexer.

use thiserror::Error;

/// Errors returned while scanning or indexing a STEP Part 21 stream.
#[derive(Debug, Error)]
pub enum StepError {
    /// Input exceeded a configured safety limit.
    #[error("step limit exceeded: {kind} ({actual} > {limit})")]
    LimitExceeded {
        /// Name of the exceeded limit.
        kind: &'static str,
        /// Observed value.
        actual: usize,
        /// Configured cap.
        limit: usize,
    },
    /// Malformed STEP syntax at a byte offset.
    #[error("invalid STEP syntax at byte {offset}: {detail}")]
    Syntax {
        /// Byte offset from the start of the stream.
        offset: u64,
        /// Human-readable error detail.
        detail: String,
    },
}

/// Byte-range index entry for one STEP entity (`#id = TYPE(...);`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntitySpan {
    /// Numeric STEP entity identifier without the `#` prefix.
    pub id: u64,
    /// Byte offset of the entity record in the source stream.
    pub offset: u64,
    /// Byte length of the entity record.
    pub len: u32,
}

#[cfg(test)]
mod tests {
    use super::EntitySpan;

    #[test]
    fn entity_span_preserves_fields() {
        let span = EntitySpan {
            id: 42,
            offset: 1024,
            len: 64,
        };
        assert_eq!(span.id, 42);
        assert_eq!(span.offset, 1024);
        assert_eq!(span.len, 64);
    }
}
