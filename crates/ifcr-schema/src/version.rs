use ifcr_step::Header;

use crate::error::SchemaError;

/// Supported IFC schema versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IfcSchemaVersion {
    /// IFC2x3 TC1 (ISO/PAS 16739:2005).
    Ifc2x3,
    /// IFC4 ADD2 TC1 (ISO 16739-1:2018).
    Ifc4Add2Tc1,
    /// IFC4.3 ADD2 (ISO 16739-1:2024).
    Ifc4x3Add2,
}

impl IfcSchemaVersion {
    /// Parses the supported IFC schema version from a STEP Part 21 `HEADER` section.
    ///
    /// Matches `FILE_SCHEMA` identifiers case-insensitively against IFC2x3, IFC4, and IFC4.3
    /// tokens and rejects unsupported or conflicting schema identifiers.
    pub fn from_header(header: &Header) -> Result<Self, SchemaError> {
        let ids = &header.file_schema.schema_identifiers;
        if ids.is_empty() {
            return Err(SchemaError::UnsupportedSchema {
                schema: String::new(),
            });
        }

        let mut detected: Option<Self> = None;
        for raw in ids {
            let Some(ver) = classify_schema_id(raw) else {
                return Err(SchemaError::UnsupportedSchema {
                    schema: ids.join(", "),
                });
            };
            if let Some(prev) = detected
                && prev != ver
            {
                return Err(SchemaError::UnsupportedSchema {
                    schema: ids.join(", "),
                });
            }
            detected = Some(ver);
        }

        detected.ok_or_else(|| SchemaError::UnsupportedSchema {
            schema: ids.join(", "),
        })
    }

    /// Returns the canonical `FILE_SCHEMA` identifier string for this version.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ifc2x3 => "IFC2X3",
            Self::Ifc4Add2Tc1 => "IFC4",
            Self::Ifc4x3Add2 => "IFC4X3_ADD2",
        }
    }
}

fn classify_schema_id(raw: &str) -> Option<IfcSchemaVersion> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("IFC2X3") || trimmed.eq_ignore_ascii_case("IFC2X3_TC1") {
        Some(IfcSchemaVersion::Ifc2x3)
    } else if trimmed.eq_ignore_ascii_case("IFC4")
        || trimmed.eq_ignore_ascii_case("IFC4_ADD1")
        || trimmed.eq_ignore_ascii_case("IFC4_ADD2")
        || trimmed.eq_ignore_ascii_case("IFC4_ADD2_TC1")
        || trimmed.eq_ignore_ascii_case("IFC4ADD2")
        || trimmed.eq_ignore_ascii_case("IFC4ADD2TC1")
    {
        Some(IfcSchemaVersion::Ifc4Add2Tc1)
    } else if trimmed.eq_ignore_ascii_case("IFC4X3")
        || trimmed.eq_ignore_ascii_case("IFC4X3_ADD1")
        || trimmed.eq_ignore_ascii_case("IFC4X3_ADD2")
        || trimmed.eq_ignore_ascii_case("IFC4X3ADD2")
    {
        Some(IfcSchemaVersion::Ifc4x3Add2)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use ifcr_step::{FileDescription, FileName, FileSchema, Header};

    use super::IfcSchemaVersion;
    use crate::error::SchemaError;

    fn make_header(schemas: &[&str]) -> Header {
        Header {
            file_description: FileDescription::default(),
            file_name: FileName::default(),
            file_schema: FileSchema {
                schema_identifiers: schemas.iter().map(|s| (*s).to_owned()).collect(),
            },
        }
    }

    #[test]
    fn detects_ifc2x3_ifc4_and_ifc4x3_case_insensitively() -> Result<(), Box<dyn std::error::Error>>
    {
        assert_eq!(
            IfcSchemaVersion::from_header(&make_header(&["IFC2X3"]))?,
            IfcSchemaVersion::Ifc2x3
        );
        assert_eq!(
            IfcSchemaVersion::from_header(&make_header(&["ifc2x3_tc1"]))?,
            IfcSchemaVersion::Ifc2x3
        );
        assert_eq!(IfcSchemaVersion::Ifc2x3.as_str(), "IFC2X3");
        assert_eq!(
            IfcSchemaVersion::from_header(&make_header(&["IFC4"]))?,
            IfcSchemaVersion::Ifc4Add2Tc1
        );
        assert_eq!(
            IfcSchemaVersion::from_header(&make_header(&["ifc4_add2_tc1"]))?,
            IfcSchemaVersion::Ifc4Add2Tc1
        );
        assert_eq!(
            IfcSchemaVersion::from_header(&make_header(&["IFC4X3"]))?,
            IfcSchemaVersion::Ifc4x3Add2
        );
        assert_eq!(
            IfcSchemaVersion::from_header(&make_header(&["ifc4x3_add2"]))?,
            IfcSchemaVersion::Ifc4x3Add2
        );
        assert_ne!(IfcSchemaVersion::Ifc2x3, IfcSchemaVersion::Ifc4Add2Tc1);
        assert_ne!(IfcSchemaVersion::Ifc4Add2Tc1, IfcSchemaVersion::Ifc4x3Add2);
        Ok(())
    }

    #[test]
    fn rejects_unsupported_and_empty_schemas() {
        for bad in [
            &[][..],
            &["IFC1X0"][..],
            &["IFC4X1"][..],
            &["IFC2X3", "IFC4"][..],
            &["IFC4", "IFC4X3"][..],
        ] {
            assert!(matches!(
                IfcSchemaVersion::from_header(&make_header(bad)),
                Err(SchemaError::UnsupportedSchema { .. })
            ));
        }
    }
}
