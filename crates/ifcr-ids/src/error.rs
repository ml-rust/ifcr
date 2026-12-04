use ifcr_schema::SchemaError;
use ifcr_step::StepError;
use thiserror::Error;

/// Errors returned while parsing an IDS specification or validating an IFC model against it.
#[derive(Debug, Error)]
pub enum IdsError {
    /// Underlying STEP Part 21 lexing, indexing, or value parsing error.
    #[error("STEP error: {0}")]
    Step(#[from] StepError),
    /// Underlying IFC schema decoding or relation traversal error.
    #[error("schema error: {0}")]
    Schema(#[from] SchemaError),
    /// Malformed XML syntax encountered at a byte offset in the IDS document.
    #[error("XML syntax error at byte {offset}: {detail}")]
    XmlSyntax {
        /// Byte offset from the start of the XML input.
        offset: usize,
        /// Static description of the XML syntax error.
        detail: &'static str,
    },
    /// Invalid or structurally malformed IDS 1.0 specification or restriction bound.
    #[error("invalid IDS specification: {detail}")]
    InvalidSpec {
        /// Explanation of the specification error.
        detail: String,
    },
    /// Valid XML, XSD pattern, or IDS construct not supported by this validator.
    #[error("unsupported IDS {kind}: {name}")]
    UnsupportedFeature {
        /// Category of unsupported construct (for example `"facet"` or `"pattern_escape"`).
        kind: &'static str,
        /// Name or token of the unsupported construct.
        name: String,
    },
    /// Input exceeded a configured safety or resource limit.
    #[error("IDS limit exceeded for {kind}: {actual} > {limit}")]
    LimitExceeded {
        /// Name of the exceeded limit field.
        kind: &'static str,
        /// Observed value.
        actual: u64,
        /// Configured upper bound.
        limit: u64,
    },
    /// Underlying I/O error while reading an IDS or STEP stream.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[cfg(test)]
mod tests {
    use super::IdsError;
    use ifcr_schema::SchemaError;
    use ifcr_step::StepError;

    #[test]
    fn converts_step_and_schema_errors() {
        let step_err = StepError::MissingSection { section: "DATA" };
        let ids_from_step: IdsError = step_err.into();
        assert!(ids_from_step.to_string().contains("DATA"));

        let schema_err = SchemaError::DanglingRef {
            source_id: 1,
            target_id: 2,
        };
        let ids_from_schema: IdsError = schema_err.into();
        assert!(ids_from_schema.to_string().contains("#2"));
    }
}
