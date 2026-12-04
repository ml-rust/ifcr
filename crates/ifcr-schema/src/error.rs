use ifcr_step::StepError;
use thiserror::Error;

/// Errors returned while decoding, validating, or traversing IFC4 and IFC4.3 schemas.
#[derive(Debug, Error)]
pub enum SchemaError {
    /// Underlying STEP Part 21 lexing, indexing, or value parsing error.
    #[error("STEP error: {0}")]
    Step(#[from] StepError),
    /// Invalid buildingSMART 22-character compressed `IfcGloballyUniqueId`.
    #[error("invalid IFC GlobalId: {detail}")]
    InvalidGuid {
        /// Reason the GlobalId failed validation.
        detail: &'static str,
    },
    /// `FILE_SCHEMA` identifier is missing or not a supported IFC4 / IFC4.3 ADD2 version.
    #[error("unsupported IFC schema: {schema}")]
    UnsupportedSchema {
        /// Observed schema identifier string(s).
        schema: String,
    },
    /// Entity attribute is missing, has an unexpected STEP value kind, or fails domain checks.
    #[error("invalid attribute on #{entity_id} ({entity_type}) at index {attr_index}: {detail}")]
    InvalidAttribute {
        /// STEP entity identifier `#id`.
        entity_id: u64,
        /// Uppercase STEP entity type name.
        entity_type: String,
        /// Zero-based attribute index within the entity record.
        attr_index: usize,
        /// Explanation of the attribute error.
        detail: &'static str,
    },
    /// Reference `#target_id` from `#source_id` does not exist in the STEP entity index.
    #[error("dangling entity reference from #{source_id} to missing #{target_id}")]
    DanglingRef {
        /// Referring STEP entity identifier (or `0` for a top-level query).
        source_id: u64,
        /// Missing referenced STEP entity identifier.
        target_id: u64,
    },
    /// Cycle detected while traversing a hierarchical IFC relation.
    #[error("cycle detected in {kind} hierarchy involving entity #{entity_id}")]
    CycleDetected {
        /// Hierarchy domain where the cycle occurred (for example, `"spatial"` or `"placement"`).
        kind: &'static str,
        /// STEP entity identifier where the cycle closed.
        entity_id: u64,
    },
    /// Invalid or unsupported unit definition encountered in `IfcUnitAssignment` or `MapUnit`.
    #[error("invalid IFC unit on #{entity_id}: {detail}")]
    InvalidUnit {
        /// Entity identifier of the unit definition (or `0` when global).
        entity_id: u64,
        /// Explanation of the unit error.
        detail: &'static str,
    },
    /// Invalid or inconsistent georeferencing definition (`IfcProjectedCRS` / `IfcMapConversion`).
    #[error("invalid IFC CRS on #{entity_id}: {detail}")]
    InvalidCrs {
        /// Entity identifier of the CRS or conversion entity (or `0` when global).
        entity_id: u64,
        /// Explanation of the CRS error.
        detail: &'static str,
    },
    /// Schema table or CSR structure exceeded a safety or `u32` capacity limit.
    #[error("schema limit exceeded for {kind}: {actual} > {limit}")]
    LimitExceeded {
        /// Name of the exceeded limit.
        kind: &'static str,
        /// Observed value.
        actual: u64,
        /// Configured upper bound.
        limit: u64,
    },
}

#[cfg(test)]
mod tests {
    use super::SchemaError;
    use ifcr_step::StepError;

    #[test]
    fn converts_step_error_and_formats_variants() {
        let step_err = StepError::MissingSection { section: "HEADER" };
        let schema_err: SchemaError = step_err.into();
        assert!(schema_err.to_string().contains("HEADER"));

        let cycle = SchemaError::CycleDetected {
            kind: "spatial",
            entity_id: 42,
        };
        assert!(cycle.to_string().contains("#42"));
    }
}
