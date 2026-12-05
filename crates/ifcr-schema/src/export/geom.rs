use ifcr_step::StepValue;

use super::model::IfcModelBuilder;
use crate::error::SchemaError;

impl IfcModelBuilder {
    /// Emits `IFCRECTANGLEPROFILEDEF(.AREA., name, position_2d_id, x_dim, y_dim)` (5 attributes).
    pub fn add_rectangle_profile(
        &mut self,
        name: Option<&str>,
        position_2d_id: Option<u64>,
        x_dim: f64,
        y_dim: f64,
    ) -> Result<u64, SchemaError> {
        let pos = self.opt_ref(position_2d_id)?;
        let x = Self::req_positive_real("IFCRECTANGLEPROFILEDEF", 3, x_dim)?;
        let y = Self::req_positive_real("IFCRECTANGLEPROFILEDEF", 4, y_dim)?;
        self.add_entity(
            "IFCRECTANGLEPROFILEDEF",
            vec![
                StepValue::Enum("AREA".to_owned()),
                Self::opt_str(name),
                pos,
                StepValue::Real(x),
                StepValue::Real(y),
            ],
        )
    }

    /// Emits a closed 2D `IFCPOLYLINE` and wraps it in `IFCARBITRARYCLOSEDPROFILEDEF` (3 attributes).
    pub fn add_arbitrary_closed_profile(
        &mut self,
        name: Option<&str>,
        points_2d: &[[f64; 2]],
    ) -> Result<u64, SchemaError> {
        if points_2d.len() < 3 {
            return Err(SchemaError::InvalidAttribute {
                entity_id: 0,
                entity_type: "IFCARBITRARYCLOSEDPROFILEDEF".to_owned(),
                attr_index: 2,
                detail: "closed profile requires at least 3 vertices",
            });
        }
        let mut refs = Vec::with_capacity(points_2d.len() + 1);
        let mut first_id = None;
        let mut last_id = None;
        for &pt in points_2d {
            let pt_id = self.doc.intern_point2(pt)?;
            if last_id != Some(pt_id) {
                if first_id.is_none() {
                    first_id = Some(pt_id);
                }
                last_id = Some(pt_id);
                refs.push(StepValue::EntityRef(pt_id));
            }
        }
        if let (Some(first), Some(last)) = (first_id, last_id)
            && first != last
        {
            refs.push(StepValue::EntityRef(first));
        }
        if refs.len() < 4 {
            return Err(SchemaError::InvalidAttribute {
                entity_id: 0,
                entity_type: "IFCARBITRARYCLOSEDPROFILEDEF".to_owned(),
                attr_index: 2,
                detail: "closed profile requires at least 3 distinct vertices",
            });
        }
        let polyline_id = self.add_entity("IFCPOLYLINE", vec![StepValue::List(refs)])?;
        self.add_entity(
            "IFCARBITRARYCLOSEDPROFILEDEF",
            vec![
                StepValue::Enum("AREA".to_owned()),
                Self::opt_str(name),
                StepValue::EntityRef(polyline_id),
            ],
        )
    }

    /// Emits `IFCEXTRUDEDAREASOLID(profile_id, position_3d_id, #dir, depth)` (4 attributes).
    pub fn add_extruded_area_solid(
        &mut self,
        profile_id: u64,
        position_3d_id: Option<u64>,
        direction: [f64; 3],
        depth: f64,
    ) -> Result<u64, SchemaError> {
        let profile = self.check_entity_exists(profile_id)?;
        let pos = self.opt_ref(position_3d_id)?;
        let clean_depth = Self::req_positive_real("IFCEXTRUDEDAREASOLID", 3, depth)?;
        let dir_id = self.doc.intern_direction3(direction)?;
        self.add_entity(
            "IFCEXTRUDEDAREASOLID",
            vec![
                StepValue::EntityRef(profile),
                pos,
                StepValue::EntityRef(dir_id),
                StepValue::Real(clean_depth),
            ],
        )
    }

    /// Emits `IFCCARTESIANPOINTLIST3D` and `IFCTRIANGULATEDFACESET` (5 attributes) with 1-based
    /// `CoordIndex` triples converted from 0-based `triangles`.
    pub fn add_triangulated_face_set(
        &mut self,
        vertices: &[[f64; 3]],
        triangles: &[[u32; 3]],
        closed: Option<bool>,
    ) -> Result<u64, SchemaError> {
        if vertices.is_empty() {
            return Err(SchemaError::InvalidAttribute {
                entity_id: 0,
                entity_type: "IFCTRIANGULATEDFACESET".to_owned(),
                attr_index: 0,
                detail: "TriangulatedFaceSet vertices must not be empty",
            });
        }
        if triangles.is_empty() {
            return Err(SchemaError::InvalidAttribute {
                entity_id: 0,
                entity_type: "IFCTRIANGULATEDFACESET".to_owned(),
                attr_index: 3,
                detail: "TriangulatedFaceSet triangles must not be empty",
            });
        }

        let mut coord_list = Vec::with_capacity(vertices.len());
        for &[x, y, z] in vertices {
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(SchemaError::InvalidAttribute {
                    entity_id: 0,
                    entity_type: "IFCCARTESIANPOINTLIST3D".to_owned(),
                    attr_index: 0,
                    detail: "vertex coordinates must be finite",
                });
            }
            coord_list.push(StepValue::List(vec![
                StepValue::Real(if x == 0.0 { 0.0 } else { x }),
                StepValue::Real(if y == 0.0 { 0.0 } else { y }),
                StepValue::Real(if z == 0.0 { 0.0 } else { z }),
            ]));
        }

        let mut coord_index = Vec::with_capacity(triangles.len());
        let v_len = vertices.len();
        for &[a, b, c] in triangles {
            for idx in [a, b, c] {
                if (idx as usize) >= v_len {
                    return Err(SchemaError::InvalidAttribute {
                        entity_id: 0,
                        entity_type: "IFCTRIANGULATEDFACESET".to_owned(),
                        attr_index: 3,
                        detail: "triangle vertex index out of bounds",
                    });
                }
            }
            coord_index.push(StepValue::List(vec![
                StepValue::Integer(i64::from(a) + 1),
                StepValue::Integer(i64::from(b) + 1),
                StepValue::Integer(i64::from(c) + 1),
            ]));
        }

        let pts_id =
            self.add_entity("IFCCARTESIANPOINTLIST3D", vec![StepValue::List(coord_list)])?;
        let closed_val = match closed {
            Some(true) => StepValue::Enum("T".to_owned()),
            Some(false) => StepValue::Enum("F".to_owned()),
            None => StepValue::Null,
        };
        self.add_entity(
            "IFCTRIANGULATEDFACESET",
            vec![
                StepValue::EntityRef(pts_id),
                StepValue::Null,
                closed_val,
                StepValue::List(coord_index),
                StepValue::Null,
            ],
        )
    }

    /// Emits `IFCSHAPEREPRESENTATION` inside the builder's `'Body'` subcontext and wraps it in
    /// `IFCPRODUCTDEFINITIONSHAPE` (3 attributes).
    pub fn add_product_definition_shape(
        &mut self,
        representation_identifier: &str,
        representation_type: &str,
        items: &[u64],
    ) -> Result<u64, SchemaError> {
        let item_refs = self.check_ref_list(
            "IFCSHAPEREPRESENTATION",
            3,
            items,
            "ShapeRepresentation Items must not be empty",
        )?;
        let ctx_id = self.body_subcontext_id();
        let repr_id = self.add_entity(
            "IFCSHAPEREPRESENTATION",
            vec![
                StepValue::EntityRef(ctx_id),
                StepValue::String(representation_identifier.to_owned()),
                StepValue::String(representation_type.to_owned()),
                item_refs,
            ],
        )?;
        self.add_entity(
            "IFCPRODUCTDEFINITIONSHAPE",
            vec![
                StepValue::Null,
                StepValue::Null,
                StepValue::List(vec![StepValue::EntityRef(repr_id)]),
            ],
        )
    }
}
