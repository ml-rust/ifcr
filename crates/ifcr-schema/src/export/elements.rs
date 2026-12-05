use ifcr_step::StepValue;

use super::model::IfcModelBuilder;
use crate::error::SchemaError;
use crate::version::IfcSchemaVersion;

/// Common identification, placement, representation, and classification fields for IFC products.
#[derive(Debug, Clone, Copy, Default)]
pub struct ElementArgs<'a> {
    /// Optional `Name` attribute (index 2).
    pub name: Option<&'a str>,
    /// Optional `Description` attribute (index 3).
    pub description: Option<&'a str>,
    /// Optional `ObjectType` attribute (index 4).
    pub object_type: Option<&'a str>,
    /// Optional `ObjectPlacement` (`IfcLocalPlacement` `#id`, index 5).
    pub placement_id: Option<u64>,
    /// Optional `Representation` (`IfcProductDefinitionShape` `#id`, index 6).
    pub representation_id: Option<u64>,
    /// Optional `Tag` attribute (index 7; rejected on `IfcAlignment`).
    pub tag: Option<&'a str>,
    /// Optional `PredefinedType` enumeration literal (index 8, 10, or 7).
    pub predefined_type: Option<&'a str>,
}

impl<'a> ElementArgs<'a> {
    /// Creates [`ElementArgs`] initialized with `Name = Some(name)`.
    #[must_use]
    pub const fn new(name: &'a str) -> Self {
        Self {
            name: Some(name),
            description: None,
            object_type: None,
            placement_id: None,
            representation_id: None,
            tag: None,
            predefined_type: None,
        }
    }

    /// Sets `Description`.
    #[must_use]
    pub const fn with_description(mut self, description: &'a str) -> Self {
        self.description = Some(description);
        self
    }

    /// Sets `ObjectType`.
    #[must_use]
    pub const fn with_object_type(mut self, object_type: &'a str) -> Self {
        self.object_type = Some(object_type);
        self
    }

    /// Sets `ObjectPlacement`.
    #[must_use]
    pub const fn with_placement(mut self, placement_id: u64) -> Self {
        self.placement_id = Some(placement_id);
        self
    }

    /// Sets `Representation`.
    #[must_use]
    pub const fn with_representation(mut self, representation_id: u64) -> Self {
        self.representation_id = Some(representation_id);
        self
    }

    /// Sets `Tag`.
    #[must_use]
    pub const fn with_tag(mut self, tag: &'a str) -> Self {
        self.tag = Some(tag);
        self
    }

    /// Sets `PredefinedType`.
    #[must_use]
    pub const fn with_predefined_type(mut self, predefined_type: &'a str) -> Self {
        self.predefined_type = Some(predefined_type);
        self
    }
}

/// Parameters for `IFCDoor` and `IFCWindow` (13 attributes in IFC4 / IFC4.3 ADD2).
#[derive(Debug, Clone, Copy, Default)]
pub struct OpeningFillArgs<'a> {
    /// Common product attributes.
    pub element: ElementArgs<'a>,
    /// Optional `OverallHeight` (index 8).
    pub overall_height: Option<f64>,
    /// Optional `OverallWidth` (index 9).
    pub overall_width: Option<f64>,
    /// Optional `OperationType` (`IfcDoor`) or `PartitioningType` (`IfcWindow`) enum (index 11).
    pub style_type: Option<&'a str>,
    /// Optional `UserDefinedOperationType` or `UserDefinedPartitioningType` (index 12).
    pub user_defined_style_type: Option<&'a str>,
}

impl<'a> OpeningFillArgs<'a> {
    /// Wraps [`ElementArgs`] into [`OpeningFillArgs`].
    #[must_use]
    pub const fn new(element: ElementArgs<'a>) -> Self {
        Self {
            element,
            overall_height: None,
            overall_width: None,
            style_type: None,
            user_defined_style_type: None,
        }
    }

    /// Sets `OverallHeight` and `OverallWidth`.
    #[must_use]
    pub const fn with_dimensions(mut self, height: f64, width: f64) -> Self {
        self.overall_height = Some(height);
        self.overall_width = Some(width);
        self
    }

    /// Sets `OperationType` (`IfcDoor`) or `PartitioningType` (`IfcWindow`).
    #[must_use]
    pub const fn with_style_type(mut self, style_type: &'a str) -> Self {
        self.style_type = Some(style_type);
        self
    }

    /// Sets `UserDefinedOperationType` (`IfcDoor`) or `UserDefinedPartitioningType` (`IfcWindow`).
    #[must_use]
    pub const fn with_user_defined_style_type(mut self, user_defined: &'a str) -> Self {
        self.user_defined_style_type = Some(user_defined);
        self
    }
}

impl IfcModelBuilder {
    /// Emits `IFCWALL` (9 positional attributes).
    pub fn add_wall(&mut self, args: ElementArgs<'_>) -> Result<u64, SchemaError> {
        self.add_element_predefined("IFCWALL", args)
    }

    /// Emits `IFCOPENINGELEMENT` (9 positional attributes).
    pub fn add_opening(&mut self, args: ElementArgs<'_>) -> Result<u64, SchemaError> {
        self.add_element_predefined("IFCOPENINGELEMENT", args)
    }

    /// Emits `IFCRELVOIDSELEMENT` (6 attributes) linking `building_element_id` to `opening_element_id`.
    pub fn add_rel_voids_element(
        &mut self,
        building_element_id: u64,
        opening_element_id: u64,
    ) -> Result<u64, SchemaError> {
        self.add_rel_pair(
            "IFCRELVOIDSELEMENT",
            building_element_id,
            opening_element_id,
        )
    }

    /// Emits `IFCDOOR` (13 positional attributes).
    pub fn add_door(&mut self, args: OpeningFillArgs<'_>) -> Result<u64, SchemaError> {
        self.add_door_or_window("IFCDOOR", args)
    }

    /// Emits `IFCWINDOW` (13 positional attributes).
    pub fn add_window(&mut self, args: OpeningFillArgs<'_>) -> Result<u64, SchemaError> {
        self.add_door_or_window("IFCWINDOW", args)
    }

    /// Emits `IFCRELFILLSELEMENT` (6 attributes) linking `opening_element_id` to `filling_element_id`.
    pub fn add_rel_fills_element(
        &mut self,
        opening_element_id: u64,
        filling_element_id: u64,
    ) -> Result<u64, SchemaError> {
        self.add_rel_pair("IFCRELFILLSELEMENT", opening_element_id, filling_element_id)
    }

    /// Emits `IFCSLAB` (9 positional attributes).
    pub fn add_slab(&mut self, args: ElementArgs<'_>) -> Result<u64, SchemaError> {
        self.add_element_predefined("IFCSLAB", args)
    }

    /// Emits `IFCSTAIR` (9 positional attributes).
    pub fn add_stair(&mut self, args: ElementArgs<'_>) -> Result<u64, SchemaError> {
        self.add_element_predefined("IFCSTAIR", args)
    }

    /// Emits `IFCROOF` (9 positional attributes).
    pub fn add_roof(&mut self, args: ElementArgs<'_>) -> Result<u64, SchemaError> {
        self.add_element_predefined("IFCROOF", args)
    }

    /// Emits `IFCBEAM` (9 positional attributes).
    pub fn add_beam(&mut self, args: ElementArgs<'_>) -> Result<u64, SchemaError> {
        self.add_element_predefined("IFCBEAM", args)
    }

    /// Emits `IFCCOLUMN` (9 positional attributes).
    pub fn add_column(&mut self, args: ElementArgs<'_>) -> Result<u64, SchemaError> {
        self.add_element_predefined("IFCCOLUMN", args)
    }

    /// Emits IFC4.3 `IFCALIGNMENT` (8 positional attributes).
    ///
    /// Rejects schemas older than IFC4.3 ADD2 and non-`None` `args.tag` because `IfcAlignment`
    /// is not an `IfcElement`.
    pub fn add_alignment(&mut self, args: ElementArgs<'_>) -> Result<u64, SchemaError> {
        if self.schema != IfcSchemaVersion::Ifc4x3Add2 {
            return Err(SchemaError::UnsupportedSchema {
                schema: format!(
                    "{} (IFCALIGNMENT requires IFC4X3_ADD2)",
                    self.schema.as_str()
                ),
            });
        }
        if args.tag.is_some() {
            return Err(SchemaError::InvalidAttribute {
                entity_id: 0,
                entity_type: "IFCALIGNMENT".to_owned(),
                attr_index: 7,
                detail: "IfcAlignment has no Tag attribute",
            });
        }
        let guid = self.next_guid_val("IFCALIGNMENT");
        let placement = self.opt_ref(args.placement_id)?;
        let repr = self.opt_ref(args.representation_id)?;
        self.add_entity(
            "IFCALIGNMENT",
            vec![
                guid,
                StepValue::Null,
                Self::opt_str(args.name),
                Self::opt_str(args.description),
                Self::opt_str(args.object_type),
                placement,
                repr,
                Self::opt_enum(args.predefined_type),
            ],
        )
    }

    fn add_rel_pair(
        &mut self,
        type_name: &str,
        first_id: u64,
        second_id: u64,
    ) -> Result<u64, SchemaError> {
        let first = self.check_entity_exists(first_id)?;
        let second = self.check_entity_exists(second_id)?;
        self.add_rel(
            type_name,
            StepValue::EntityRef(first),
            StepValue::EntityRef(second),
        )
    }

    fn add_element_predefined(
        &mut self,
        type_name: &str,
        args: ElementArgs<'_>,
    ) -> Result<u64, SchemaError> {
        let guid = self.next_guid_val(type_name);
        let placement = self.opt_ref(args.placement_id)?;
        let repr = self.opt_ref(args.representation_id)?;
        self.add_entity(
            type_name,
            vec![
                guid,
                StepValue::Null,
                Self::opt_str(args.name),
                Self::opt_str(args.description),
                Self::opt_str(args.object_type),
                placement,
                repr,
                Self::opt_str(args.tag),
                Self::opt_enum(args.predefined_type),
            ],
        )
    }

    fn add_door_or_window(
        &mut self,
        type_name: &str,
        args: OpeningFillArgs<'_>,
    ) -> Result<u64, SchemaError> {
        let guid = self.next_guid_val(type_name);
        let placement = self.opt_ref(args.element.placement_id)?;
        let repr = self.opt_ref(args.element.representation_id)?;
        let height = Self::opt_positive_real(type_name, 8, args.overall_height)?;
        let width = Self::opt_positive_real(type_name, 9, args.overall_width)?;
        self.add_entity(
            type_name,
            vec![
                guid,
                StepValue::Null,
                Self::opt_str(args.element.name),
                Self::opt_str(args.element.description),
                Self::opt_str(args.element.object_type),
                placement,
                repr,
                Self::opt_str(args.element.tag),
                height,
                width,
                Self::opt_enum(args.element.predefined_type),
                Self::opt_enum(args.style_type),
                Self::opt_str(args.user_defined_style_type),
            ],
        )
    }
}
