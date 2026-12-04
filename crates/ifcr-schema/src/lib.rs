//! Typed IFC4 and IFC4.3 ADD2 schema definitions and codecs.

/// Supported IFC schema versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IfcSchemaVersion {
    /// IFC4 ADD2 TC1 (ISO 16739-1:2018).
    Ifc4Add2Tc1,
    /// IFC4.3 ADD2 (ISO 16739-1:2024).
    Ifc4x3Add2,
}

#[cfg(test)]
mod tests {
    use super::IfcSchemaVersion;

    #[test]
    fn schema_versions_are_distinct() {
        assert_ne!(IfcSchemaVersion::Ifc4Add2Tc1, IfcSchemaVersion::Ifc4x3Add2);
    }
}
