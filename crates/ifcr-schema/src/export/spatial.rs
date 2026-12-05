use ifcr_step::{ParsedEntity, StepValue};

use super::model::IfcModelBuilder;
use crate::error::SchemaError;

impl IfcModelBuilder {
    /// Emits `IFCPROJECT` (9 attributes) wired to the initialized context and unit assignment.
    pub fn add_project(&mut self, name: &str, long_name: Option<&str>) -> Result<u64, SchemaError> {
        let guid = self.next_guid_val("IFCPROJECT");
        let ctx_id = self.geometric_context_id();
        let unit_id = self.unit_assignment_id();
        self.add_entity(
            "IFCPROJECT",
            vec![
                guid,
                StepValue::Null,
                StepValue::String(name.to_owned()),
                StepValue::Null,
                StepValue::Null,
                Self::opt_str(long_name),
                StepValue::Null,
                StepValue::List(vec![StepValue::EntityRef(ctx_id)]),
                StepValue::EntityRef(unit_id),
            ],
        )
    }

    /// Emits `IFCSITE` (14 attributes) with optional placement, representation, and reference elevation.
    pub fn add_site(
        &mut self,
        name: &str,
        long_name: Option<&str>,
        placement_id: Option<u64>,
        representation_id: Option<u64>,
        ref_elevation: Option<f64>,
    ) -> Result<u64, SchemaError> {
        let guid = self.next_guid_val("IFCSITE");
        let placement = self.opt_ref(placement_id)?;
        let repr = self.opt_ref(representation_id)?;
        let elev = Self::opt_real("IFCSITE", 11, ref_elevation)?;
        self.add_entity(
            "IFCSITE",
            vec![
                guid,
                StepValue::Null,
                StepValue::String(name.to_owned()),
                StepValue::Null,
                StepValue::Null,
                placement,
                repr,
                Self::opt_str(long_name),
                StepValue::Enum("ELEMENT".to_owned()),
                StepValue::Null,
                StepValue::Null,
                elev,
                StepValue::Null,
                StepValue::Null,
            ],
        )
    }

    /// Emits `IFCBUILDING` (12 attributes) with optional placement and elevation attributes.
    pub fn add_building(
        &mut self,
        name: &str,
        long_name: Option<&str>,
        placement_id: Option<u64>,
        elevation_of_ref_height: Option<f64>,
        elevation_of_terrain: Option<f64>,
    ) -> Result<u64, SchemaError> {
        let guid = self.next_guid_val("IFCBUILDING");
        let placement = self.opt_ref(placement_id)?;
        let ref_height = Self::opt_real("IFCBUILDING", 9, elevation_of_ref_height)?;
        let terrain = Self::opt_real("IFCBUILDING", 10, elevation_of_terrain)?;
        self.add_entity(
            "IFCBUILDING",
            vec![
                guid,
                StepValue::Null,
                StepValue::String(name.to_owned()),
                StepValue::Null,
                StepValue::Null,
                placement,
                StepValue::Null,
                Self::opt_str(long_name),
                StepValue::Enum("ELEMENT".to_owned()),
                ref_height,
                terrain,
                StepValue::Null,
            ],
        )
    }

    /// Emits `IFCBUILDINGSTOREY` (10 attributes) with optional placement and storey elevation.
    pub fn add_storey(
        &mut self,
        name: &str,
        long_name: Option<&str>,
        placement_id: Option<u64>,
        elevation: Option<f64>,
    ) -> Result<u64, SchemaError> {
        let guid = self.next_guid_val("IFCBUILDINGSTOREY");
        let placement = self.opt_ref(placement_id)?;
        let elev = Self::opt_real("IFCBUILDINGSTOREY", 9, elevation)?;
        self.add_entity(
            "IFCBUILDINGSTOREY",
            vec![
                guid,
                StepValue::Null,
                StepValue::String(name.to_owned()),
                StepValue::Null,
                StepValue::Null,
                placement,
                StepValue::Null,
                Self::opt_str(long_name),
                StepValue::Enum("ELEMENT".to_owned()),
                elev,
            ],
        )
    }

    /// Interns an `IfcLocalPlacement` relative to `parent_placement_id` using 3D `location`,
    /// optional Z `axis`, and optional X `ref_dir`.
    pub fn add_local_placement(
        &mut self,
        parent_placement_id: Option<u64>,
        location: [f64; 3],
        axis: Option<[f64; 3]>,
        ref_dir: Option<[f64; 3]>,
    ) -> Result<u64, SchemaError> {
        if let Some(pid) = parent_placement_id {
            let _ = self.check_entity_exists(pid)?;
            let is_local_placement = matches!(
                self.doc.get(pid),
                Some(ParsedEntity::Simple(rec)) if rec.type_name == "IFCLOCALPLACEMENT"
            );
            if !is_local_placement {
                return Err(SchemaError::InvalidAttribute {
                    entity_id: 0,
                    entity_type: "IFCLOCALPLACEMENT".to_owned(),
                    attr_index: 0,
                    detail: "PlacementRelTo must reference an IfcLocalPlacement",
                });
            }
        }
        if let (Some(z), Some(x)) = (axis, ref_dir) {
            let cx = z[1] * x[2] - z[2] * x[1];
            let cy = z[2] * x[0] - z[0] * x[2];
            let cz = z[0] * x[1] - z[1] * x[0];
            if !cx.is_finite()
                || !cy.is_finite()
                || !cz.is_finite()
                || (cx * cx + cy * cy + cz * cz).sqrt() <= 1e-12
            {
                return Err(SchemaError::InvalidAttribute {
                    entity_id: 0,
                    entity_type: "IFCAXIS2PLACEMENT3D".to_owned(),
                    attr_index: 2,
                    detail: "Axis and RefDirection must not be collinear",
                });
            }
        }
        let axis_id = self
            .doc
            .intern_axis2_placement_3d(location, axis, ref_dir)?;
        Ok(self
            .doc
            .intern_local_placement(parent_placement_id, axis_id)?)
    }

    /// Emits `IFCRELAGGREGATES` (6 attributes) linking `relating_object_id` to `related_object_ids`.
    pub fn add_rel_aggregates(
        &mut self,
        relating_object_id: u64,
        related_object_ids: &[u64],
    ) -> Result<u64, SchemaError> {
        let relating = self.check_entity_exists(relating_object_id)?;
        let related = self.check_ref_list(
            "IFCRELAGGREGATES",
            5,
            related_object_ids,
            "RelatedObjects must not be empty",
        )?;
        self.add_rel("IFCRELAGGREGATES", StepValue::EntityRef(relating), related)
    }

    /// Emits `IFCRELCONTAINEDINSPATIALSTRUCTURE` (6 attributes) linking `related_element_ids`
    /// (index 4) to `relating_structure_id` (index 5).
    pub fn add_rel_contained_in_spatial_structure(
        &mut self,
        relating_structure_id: u64,
        related_element_ids: &[u64],
    ) -> Result<u64, SchemaError> {
        let structure = self.check_entity_exists(relating_structure_id)?;
        let elements = self.check_ref_list(
            "IFCRELCONTAINEDINSPATIALSTRUCTURE",
            4,
            related_element_ids,
            "RelatedElements must not be empty",
        )?;
        self.add_rel(
            "IFCRELCONTAINEDINSPATIALSTRUCTURE",
            elements,
            StepValue::EntityRef(structure),
        )
    }
}
