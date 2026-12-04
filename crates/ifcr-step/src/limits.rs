use crate::StepError;

/// Policy applied when duplicate entity `#id` values appear in `DATA` sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DuplicateIdPolicy {
    /// Reject duplicate entity identifiers with `StepError::DuplicateEntityId`.
    #[default]
    Error,
    /// Retain the first occurrence in stream order and discard later duplicates.
    KeepFirst,
    /// Retain the last occurrence in stream order and overwrite earlier ones.
    KeepLast,
}

/// Resource and safety limits enforced while scanning STEP Part 21 inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanLimits {
    /// Maximum allowed total stream length in bytes (default: 4 GiB).
    pub max_file_bytes: u64,
    /// Maximum allowed size of the `HEADER` section in bytes (default: 1 MiB).
    pub max_header_bytes: usize,
    /// Maximum allowed number of entities in `DATA` sections (default: 50,000,000).
    pub max_entities: usize,
    /// Maximum allowed byte length of a single entity record (default: 16 MiB).
    pub max_entity_bytes: usize,
    /// Maximum allowed raw byte length of a single string literal (default: 1 MiB).
    pub max_string_bytes: usize,
    /// Maximum allowed parenthesis nesting depth (default: 256).
    pub max_nesting_depth: usize,
    /// Chunk size in bytes for streaming I/O and parallel `rayon` scanning (default: 4 MiB).
    pub chunk_bytes: usize,
    /// Policy applied when duplicate `#id` definitions occur (default: `Error`).
    pub duplicate_id_policy: DuplicateIdPolicy,
}

impl Default for ScanLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: 4_u64 * 1024 * 1024 * 1024,
            max_header_bytes: 1024 * 1024,
            max_entities: 50_000_000,
            max_entity_bytes: 16 * 1024 * 1024,
            max_string_bytes: 1024 * 1024,
            max_nesting_depth: 256,
            chunk_bytes: 4 * 1024 * 1024,
            duplicate_id_policy: DuplicateIdPolicy::Error,
        }
    }
}

impl ScanLimits {
    pub(crate) fn validate(&self) -> Result<(), StepError> {
        if self.chunk_bytes == 0 {
            return Err(StepError::Syntax {
                offset: 0,
                detail: "chunk_bytes must be greater than zero",
            });
        }
        Ok(())
    }
}
