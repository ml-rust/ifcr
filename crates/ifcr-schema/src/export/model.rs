use std::io::Write;

use ifcr_step::{FileDescription, FileName, FileSchema, Header, StepDocument, StepValue};

use crate::error::SchemaError;
use crate::guid::IfcGuid;
use crate::version::IfcSchemaVersion;

/// SI length unit scale options initialized in `IfcUnitAssignment`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum IfcLengthUnit {
    /// Base SI metre (`1.0` m).
    #[default]
    Metre,
    /// Millimetre (`1e-3` m, `.MILLI.`).
    Millimetre,
    /// Centimetre (`1e-2` m, `.CENTI.`).
    Centimetre,
    /// Decimetre (`1e-1` m, `.DECI.`).
    Decimetre,
    /// Kilometre (`1e3` m, `.KILO.`).
    Kilometre,
}

impl IfcLengthUnit {
    /// Returns the optional `IfcSIPrefix` enumeration literal for this length unit.
    #[must_use]
    pub const fn si_prefix(self) -> Option<&'static str> {
        match self {
            Self::Metre => None,
            Self::Millimetre => Some("MILLI"),
            Self::Centimetre => Some("CENTI"),
            Self::Decimetre => Some("DECI"),
            Self::Kilometre => Some("KILO"),
        }
    }
}

/// Configuration for [`IfcModelBuilder`] header metadata, schema version, units, and GUID seed.
#[derive(Debug, Clone, PartialEq)]
pub struct IfcModelConfig {
    /// Target IFC schema version emitted in `FILE_SCHEMA` (default: `Ifc4x3Add2`).
    pub schema: IfcSchemaVersion,
    /// SI length unit emitted in `IfcUnitAssignment` (default: `Metre`).
    pub length_unit: IfcLengthUnit,
    /// Logical file name emitted in `FILE_NAME`.
    pub file_name: String,
    /// Creation timestamp string emitted in `FILE_NAME`.
    pub time_stamp: String,
    /// Author list emitted in `FILE_NAME`.
    pub author: Vec<String>,
    /// Organization list emitted in `FILE_NAME`.
    pub organization: Vec<String>,
    /// Preprocessor version string emitted in `FILE_NAME`.
    pub preprocessor_version: String,
    /// Originating system identifier emitted in `FILE_NAME`.
    pub originating_system: String,
    /// Authorization string emitted in `FILE_NAME`.
    pub authorization: String,
    /// Model view description strings emitted in `FILE_DESCRIPTION`.
    pub description: Vec<String>,
    /// STEP Part 21 implementation level string emitted in `FILE_DESCRIPTION`.
    pub implementation_level: String,
    /// Geometric representation precision for `IfcGeometricRepresentationContext` (default: `1e-5`).
    pub precision: f64,
    /// Seed for deterministic 128-bit `IfcGuid` derivation.
    pub guid_seed: u64,
}

impl Default for IfcModelConfig {
    fn default() -> Self {
        Self {
            schema: IfcSchemaVersion::Ifc4x3Add2,
            length_unit: IfcLengthUnit::Metre,
            file_name: "model.ifc".to_owned(),
            time_stamp: "2026-01-01T00:00:00".to_owned(),
            author: vec!["ifcr".to_owned()],
            organization: vec!["ml-rust".to_owned()],
            preprocessor_version: "ifcr".to_owned(),
            originating_system: "ifcr-schema".to_owned(),
            authorization: "none".to_owned(),
            description: vec!["ViewDefinition [ReferenceView]".to_owned()],
            implementation_level: "2;1".to_owned(),
            precision: 1e-5,
            guid_seed: 0x4946_4352_3458_335F,
        }
    }
}

/// Ergonomic IFC4 / IFC4.3 ADD2 model builder backed by a [`StepDocument`].
///
/// Automatically initializes SI units (`IfcUnitAssignment`), a 3D
/// `IfcGeometricRepresentationContext` with WCS origin `(0, 0, 0)`, and a `'Body'`
/// `IfcGeometricRepresentationSubContext`.
#[derive(Debug, Clone)]
pub struct IfcModelBuilder {
    pub(crate) doc: StepDocument,
    pub(crate) schema: IfcSchemaVersion,
    unit_assignment_id: u64,
    geometric_context_id: u64,
    body_subcontext_id: u64,
    guid_seed: u64,
    guid_counter: u64,
}

impl IfcModelBuilder {
    /// Creates a new [`IfcModelBuilder`] and emits the shared unit and geometric context entities.
    pub fn new(config: IfcModelConfig) -> Result<Self, SchemaError> {
        if !config.precision.is_finite() || config.precision <= 0.0 {
            return Err(SchemaError::InvalidAttribute {
                entity_id: 0,
                entity_type: "IFCGEOMETRICREPRESENTATIONCONTEXT".to_owned(),
                attr_index: 3,
                detail: "Precision must be finite and positive",
            });
        }

        let header = Header {
            file_description: FileDescription {
                description: config.description,
                implementation_level: config.implementation_level,
            },
            file_name: FileName {
                name: config.file_name,
                time_stamp: config.time_stamp,
                author: config.author,
                organization: config.organization,
                preprocessor_version: config.preprocessor_version,
                originating_system: config.originating_system,
                authorization: config.authorization,
            },
            file_schema: FileSchema {
                schema_identifiers: vec![config.schema.as_str().to_owned()],
            },
        };

        let mut doc = StepDocument::new(header).with_ref_validation(true);

        let len_prefix = match config.length_unit.si_prefix() {
            Some(prefix) => StepValue::Enum(prefix.to_owned()),
            None => StepValue::Null,
        };
        let len_unit_id = doc.add_simple(
            "IFCSIUNIT",
            vec![
                StepValue::Derived,
                StepValue::Enum("LENGTHUNIT".to_owned()),
                len_prefix,
                StepValue::Enum("METRE".to_owned()),
            ],
        )?;
        let area_unit_id = doc.add_simple(
            "IFCSIUNIT",
            vec![
                StepValue::Derived,
                StepValue::Enum("AREAUNIT".to_owned()),
                StepValue::Null,
                StepValue::Enum("SQUARE_METRE".to_owned()),
            ],
        )?;
        let volume_unit_id = doc.add_simple(
            "IFCSIUNIT",
            vec![
                StepValue::Derived,
                StepValue::Enum("VOLUMEUNIT".to_owned()),
                StepValue::Null,
                StepValue::Enum("CUBIC_METRE".to_owned()),
            ],
        )?;
        let angle_unit_id = doc.add_simple(
            "IFCSIUNIT",
            vec![
                StepValue::Derived,
                StepValue::Enum("PLANEANGLEUNIT".to_owned()),
                StepValue::Null,
                StepValue::Enum("RADIAN".to_owned()),
            ],
        )?;
        let unit_assignment_id = doc.add_simple(
            "IFCUNITASSIGNMENT",
            vec![StepValue::List(vec![
                StepValue::EntityRef(len_unit_id),
                StepValue::EntityRef(area_unit_id),
                StepValue::EntityRef(volume_unit_id),
                StepValue::EntityRef(angle_unit_id),
            ])],
        )?;

        let wcs_id = doc.intern_axis2_placement_3d([0.0, 0.0, 0.0], None, None)?;
        let geometric_context_id = doc.add_simple(
            "IFCGEOMETRICREPRESENTATIONCONTEXT",
            vec![
                StepValue::Null,
                StepValue::String("Model".to_owned()),
                StepValue::Integer(3),
                StepValue::Real(config.precision),
                StepValue::EntityRef(wcs_id),
                StepValue::Null,
            ],
        )?;
        let body_subcontext_id = doc.add_simple(
            "IFCGEOMETRICREPRESENTATIONSUBCONTEXT",
            vec![
                StepValue::String("Body".to_owned()),
                StepValue::String("Model".to_owned()),
                StepValue::Derived,
                StepValue::Derived,
                StepValue::Derived,
                StepValue::Derived,
                StepValue::EntityRef(geometric_context_id),
                StepValue::Null,
                StepValue::Enum("MODEL_VIEW".to_owned()),
                StepValue::Null,
            ],
        )?;

        Ok(Self {
            doc,
            schema: config.schema,
            unit_assignment_id,
            geometric_context_id,
            body_subcontext_id,
            guid_seed: config.guid_seed,
            guid_counter: 0,
        })
    }

    /// Returns the configured [`IfcSchemaVersion`].
    #[must_use]
    pub const fn schema(&self) -> IfcSchemaVersion {
        self.schema
    }

    /// Returns the STEP `#id` of the initialized `IfcUnitAssignment`.
    #[must_use]
    pub const fn unit_assignment_id(&self) -> u64 {
        self.unit_assignment_id
    }

    /// Returns the STEP `#id` of the initialized 3D `IfcGeometricRepresentationContext`.
    #[must_use]
    pub const fn geometric_context_id(&self) -> u64 {
        self.geometric_context_id
    }

    /// Returns the STEP `#id` of the initialized `'Body'` `IfcGeometricRepresentationSubContext`.
    #[must_use]
    pub const fn body_subcontext_id(&self) -> u64 {
        self.body_subcontext_id
    }

    /// Returns an immutable view of the underlying [`StepDocument`].
    #[must_use]
    pub const fn document(&self) -> &StepDocument {
        &self.doc
    }

    /// Returns a mutable view of the underlying [`StepDocument`].
    pub fn document_mut(&mut self) -> &mut StepDocument {
        &mut self.doc
    }

    /// Derives the next deterministic [`IfcGuid`] from the seed, counter, and `tag`.
    pub fn next_guid(&mut self, tag: &str) -> IfcGuid {
        let counter = self.guid_counter;
        self.guid_counter = self.guid_counter.wrapping_add(1);
        derive_guid(self.guid_seed, counter, tag)
    }

    /// Validates references and serializes the entire IFC model to a STEP Part 21 string.
    pub fn to_step_string(&self) -> Result<String, SchemaError> {
        Ok(self.doc.to_step_string()?)
    }

    /// Validates references and streams the entire IFC model into any [`Write`] sink.
    pub fn write_step_to<W: Write>(&self, writer: W) -> Result<(), SchemaError> {
        Ok(self.doc.write_to(writer)?)
    }

    pub(crate) fn add_entity(
        &mut self,
        type_name: &str,
        args: Vec<StepValue>,
    ) -> Result<u64, SchemaError> {
        Ok(self.doc.add_simple(type_name, args)?)
    }

    pub(crate) fn add_rel(
        &mut self,
        type_name: &str,
        arg4: StepValue,
        arg5: StepValue,
    ) -> Result<u64, SchemaError> {
        let guid = self.next_guid_val(type_name);
        self.add_entity(
            type_name,
            vec![
                guid,
                StepValue::Null,
                StepValue::Null,
                StepValue::Null,
                arg4,
                arg5,
            ],
        )
    }

    pub(crate) fn next_guid_val(&mut self, tag: &str) -> StepValue {
        StepValue::String(self.next_guid(tag).to_string_22())
    }

    pub(crate) fn check_entity_exists(&self, target_id: u64) -> Result<u64, SchemaError> {
        if target_id == 0 || !self.doc.contains_id(target_id) {
            return Err(SchemaError::DanglingRef {
                source_id: 0,
                target_id,
            });
        }
        Ok(target_id)
    }

    pub(crate) fn opt_ref(&self, target: Option<u64>) -> Result<StepValue, SchemaError> {
        match target {
            Some(id) => Ok(StepValue::EntityRef(self.check_entity_exists(id)?)),
            None => Ok(StepValue::Null),
        }
    }

    pub(crate) fn check_ref_list(
        &self,
        entity_type: &str,
        attr_index: usize,
        ids: &[u64],
        empty_detail: &'static str,
    ) -> Result<StepValue, SchemaError> {
        if ids.is_empty() {
            return Err(SchemaError::InvalidAttribute {
                entity_id: 0,
                entity_type: entity_type.to_owned(),
                attr_index,
                detail: empty_detail,
            });
        }
        let mut refs = Vec::with_capacity(ids.len());
        for &id in ids {
            refs.push(StepValue::EntityRef(self.check_entity_exists(id)?));
        }
        Ok(StepValue::List(refs))
    }

    pub(crate) fn opt_real(
        entity_type: &str,
        attr_index: usize,
        val: Option<f64>,
    ) -> Result<StepValue, SchemaError> {
        match val {
            Some(v) => {
                if !v.is_finite() {
                    return Err(SchemaError::InvalidAttribute {
                        entity_id: 0,
                        entity_type: entity_type.to_owned(),
                        attr_index,
                        detail: "numeric attribute must be finite",
                    });
                }
                Ok(StepValue::Real(v))
            }
            None => Ok(StepValue::Null),
        }
    }

    pub(crate) fn req_positive_real(
        entity_type: &str,
        attr_index: usize,
        val: f64,
    ) -> Result<f64, SchemaError> {
        if !val.is_finite() || val <= 0.0 {
            return Err(SchemaError::InvalidAttribute {
                entity_id: 0,
                entity_type: entity_type.to_owned(),
                attr_index,
                detail: "dimension must be finite and positive",
            });
        }
        Ok(val)
    }

    pub(crate) fn opt_positive_real(
        entity_type: &str,
        attr_index: usize,
        val: Option<f64>,
    ) -> Result<StepValue, SchemaError> {
        match val {
            Some(v) => Ok(StepValue::Real(Self::req_positive_real(
                entity_type,
                attr_index,
                v,
            )?)),
            None => Ok(StepValue::Null),
        }
    }

    pub(crate) fn opt_str(s: Option<&str>) -> StepValue {
        match s {
            Some(text) => StepValue::String(text.to_owned()),
            None => StepValue::Null,
        }
    }

    pub(crate) fn opt_enum(name: Option<&str>) -> StepValue {
        match name {
            Some(lit) => StepValue::Enum(lit.to_ascii_uppercase()),
            None => StepValue::Null,
        }
    }
}

fn derive_guid(seed: u64, counter: u64, tag: &str) -> IfcGuid {
    const FNV_OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    const FNV_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

    let mut h = FNV_OFFSET;
    for b in seed.to_le_bytes() {
        h ^= u128::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    for b in counter.to_le_bytes() {
        h ^= u128::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    for &b in tag.as_bytes() {
        h ^= u128::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h ^= u128::from(tag.len() as u64);
    h = h.wrapping_mul(FNV_PRIME);

    let hi = splitmix64((h >> 64) as u64 ^ 0x9e37_79b9_7f4a_7c15);
    let lo = splitmix64((h as u64) ^ 0xbf58_476d_1ce4_e5b9);
    let mut bytes = [0_u8; 16];
    bytes[..8].copy_from_slice(&hi.to_be_bytes());
    bytes[8..].copy_from_slice(&lo.to_be_bytes());
    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    IfcGuid::from_bytes(bytes)
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use ifcr_step::{ParsedEntity, ScanLimits, index_bytes};

    use super::{IfcLengthUnit, IfcModelBuilder, IfcModelConfig};
    use crate::error::SchemaError;
    use crate::export::{ElementArgs, OpeningFillArgs, PropertySpec, QuantitySpec};
    use crate::guid::IfcGuid;
    use crate::version::IfcSchemaVersion;

    fn arg_count(
        model: &IfcModelBuilder,
        id: u64,
    ) -> Result<(String, usize), Box<dyn std::error::Error>> {
        let ent = model.document().get(id).ok_or("missing entity")?;
        let ParsedEntity::Simple(rec) = ent else {
            return Err("expected simple entity".into());
        };
        Ok((rec.type_name.clone(), rec.args.len()))
    }

    #[test]
    fn deterministic_guids_and_exact_ifc4x3_attribute_counts()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut m1 = IfcModelBuilder::new(IfcModelConfig::default())?;
        let mut m2 = IfcModelBuilder::new(IfcModelConfig::default())?;
        assert_eq!(m1.next_guid("WALL"), m2.next_guid("WALL"));
        assert_eq!(m1.next_guid("DOOR"), m2.next_guid("DOOR"));
        let g1 = m1.next_guid("CHECK");
        assert_eq!(IfcGuid::parse(&g1.to_string_22())?, g1);

        let other = IfcModelConfig {
            guid_seed: 99,
            length_unit: IfcLengthUnit::Millimetre,
            ..IfcModelConfig::default()
        };
        let mut m3 = IfcModelBuilder::new(other)?;
        assert_ne!(m3.next_guid("WALL"), m2.next_guid("WALL"));

        let proj = m1.add_project("Proj", Some("Long"))?;
        let pl = m1.add_local_placement(None, [0.0, 0.0, 0.0], None, None)?;
        let site = m1.add_site("Site", None, Some(pl), None, Some(1.0))?;
        let bldg = m1.add_building("Bldg", None, Some(pl), None, None)?;
        let storey = m1.add_storey("L1", None, Some(pl), Some(0.0))?;
        let rel_agg = m1.add_rel_aggregates(proj, &[site])?;

        let wall = m1.add_wall(
            ElementArgs::new("W1")
                .with_placement(pl)
                .with_predefined_type("SOLIDWALL"),
        )?;
        let opening = m1.add_opening(ElementArgs::new("O1").with_placement(pl))?;
        let rel_void = m1.add_rel_voids_element(wall, opening)?;
        let door = m1.add_door(
            OpeningFillArgs::new(ElementArgs::new("D1").with_placement(pl))
                .with_dimensions(2.1, 0.9)
                .with_style_type("SINGLE_SWING_LEFT"),
        )?;
        let window = m1.add_window(
            OpeningFillArgs::new(ElementArgs::new("Win1").with_placement(pl))
                .with_dimensions(1.2, 1.5)
                .with_style_type("SINGLE_PANEL"),
        )?;
        let rel_fill = m1.add_rel_fills_element(opening, door)?;
        let slab = m1.add_slab(ElementArgs::new("S1"))?;
        let stair = m1.add_stair(ElementArgs::new("St1"))?;
        let roof = m1.add_roof(ElementArgs::new("R1"))?;
        let beam = m1.add_beam(ElementArgs::new("B1"))?;
        let col = m1.add_column(ElementArgs::new("C1"))?;
        let align = m1.add_alignment(ElementArgs::new("A1").with_predefined_type("USERDEFINED"))?;
        let rel_cont = m1.add_rel_contained_in_spatial_structure(storey, &[wall, slab])?;
        let _pset = m1.add_property_set(
            Some("Pset_WallCommon"),
            None,
            &[wall],
            &[PropertySpec::bool("IsExternal", true)],
        )?;
        let _qto = m1.add_element_quantity(
            Some("Qto_WallBaseQuantities"),
            None,
            &[wall],
            &[QuantitySpec::length("Length", 5.0)],
        )?;

        assert_eq!(arg_count(&m1, proj)?, ("IFCPROJECT".to_owned(), 9));
        assert_eq!(arg_count(&m1, site)?, ("IFCSITE".to_owned(), 14));
        assert_eq!(arg_count(&m1, bldg)?, ("IFCBUILDING".to_owned(), 12));
        assert_eq!(
            arg_count(&m1, storey)?,
            ("IFCBUILDINGSTOREY".to_owned(), 10)
        );
        assert_eq!(arg_count(&m1, rel_agg)?, ("IFCRELAGGREGATES".to_owned(), 6));
        assert_eq!(
            arg_count(&m1, rel_cont)?,
            ("IFCRELCONTAINEDINSPATIALSTRUCTURE".to_owned(), 6)
        );
        assert_eq!(arg_count(&m1, wall)?, ("IFCWALL".to_owned(), 9));
        assert_eq!(
            arg_count(&m1, opening)?,
            ("IFCOPENINGELEMENT".to_owned(), 9)
        );
        assert_eq!(
            arg_count(&m1, rel_void)?,
            ("IFCRELVOIDSELEMENT".to_owned(), 6)
        );
        assert_eq!(arg_count(&m1, door)?, ("IFCDOOR".to_owned(), 13));
        assert_eq!(arg_count(&m1, window)?, ("IFCWINDOW".to_owned(), 13));
        assert_eq!(
            arg_count(&m1, rel_fill)?,
            ("IFCRELFILLSELEMENT".to_owned(), 6)
        );
        assert_eq!(arg_count(&m1, slab)?, ("IFCSLAB".to_owned(), 9));
        assert_eq!(arg_count(&m1, stair)?, ("IFCSTAIR".to_owned(), 9));
        assert_eq!(arg_count(&m1, roof)?, ("IFCROOF".to_owned(), 9));
        assert_eq!(arg_count(&m1, beam)?, ("IFCBEAM".to_owned(), 9));
        assert_eq!(arg_count(&m1, col)?, ("IFCCOLUMN".to_owned(), 9));
        assert_eq!(arg_count(&m1, align)?, ("IFCALIGNMENT".to_owned(), 8));

        let step = m1.to_step_string()?;
        let mut streamed = Vec::new();
        m1.write_step_to(&mut streamed)?;
        assert_eq!(step.as_bytes(), streamed.as_slice());

        let idx = index_bytes(step.as_bytes(), &ScanLimits::default())?;
        assert_eq!(
            IfcSchemaVersion::from_header(&idx.header)?,
            IfcSchemaVersion::Ifc4x3Add2
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_export_inputs() -> Result<(), Box<dyn std::error::Error>> {
        let bad_cfg = IfcModelConfig {
            precision: 0.0,
            ..IfcModelConfig::default()
        };
        assert!(matches!(
            IfcModelBuilder::new(bad_cfg),
            Err(SchemaError::InvalidAttribute { .. })
        ));

        let mut model = IfcModelBuilder::new(IfcModelConfig::default())?;
        assert!(matches!(
            model.add_rectangle_profile(None, None, -1.0, 2.0),
            Err(SchemaError::InvalidAttribute { .. })
        ));
        assert!(matches!(
            model.add_triangulated_face_set(
                &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                &[[0, 1, 3]],
                None,
            ),
            Err(SchemaError::InvalidAttribute { .. })
        ));
        assert!(matches!(
            model.add_alignment(ElementArgs::new("A").with_tag("BAD")),
            Err(SchemaError::InvalidAttribute { .. })
        ));

        let mut ifc4 = IfcModelBuilder::new(IfcModelConfig {
            schema: IfcSchemaVersion::Ifc4Add2Tc1,
            ..IfcModelConfig::default()
        })?;
        assert!(matches!(
            ifc4.add_alignment(ElementArgs::new("A")),
            Err(SchemaError::UnsupportedSchema { .. })
        ));
        Ok(())
    }
}
