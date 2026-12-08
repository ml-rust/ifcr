use std::collections::HashMap;
use std::io::{Read, Seek};

use ifcr_step::{
    EntityIndex, EntitySpan, InverseGraph, ScanLimits, StepValue, build_inverse_graph,
    build_inverse_graph_reader,
};

use crate::alignment::{DecodedAlignments, extract_alignments_for_placement};
use crate::error::SchemaError;
use crate::step_access::{
    EntityReader, check_ref_exists, check_u32_limit, collect_slots_of_type, opt_entity_ref,
    opt_real, req_entity_ref, req_list, req_real, span_at, value_as_real,
};
use crate::units::{UnitContext, from_entity_reader};

/// Sentinel parent slot indicating a root `IfcLocalPlacement` with `PlacementRelTo = $`.
pub const NO_PARENT: u32 = u32::MAX;

const DIR_EPS: f64 = 1e-12;

const IDENTITY_MAT4: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

/// Depth-leveled Structure-of-Arrays placement hierarchy for IFC products.
///
/// Matrices are stored in column-major order with translations scaled to meters so downstream
/// CPU and GPU evaluators can dispatch one parallel pass per depth level using
/// `level_offsets` and `topo_order`.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacementTable {
    /// Sorted ascending STEP `#id` of each `IfcLocalPlacement`.
    pub entity_ids: Vec<u64>,
    /// Parent placement slot in `0..len`, or [`NO_PARENT`] for root placements.
    pub parent_slot: Vec<u32>,
    /// Column-major 4x4 local transform matrix (`[f64; 16]`) per placement, scaled to meters.
    pub local_matrices: Vec<[f64; 16]>,
    /// Placement slots grouped by depth level (roots first) for lock-free level-synchronous
    /// evaluation.
    pub topo_order: Vec<u32>,
    /// CSR-style depth-level partition offsets into `topo_order` (length `num_levels + 1`, or
    /// `[0]` when empty).
    pub level_offsets: Vec<u32>,
    /// Sorted `(product_entity_id, placement_slot)` pairs linking `IfcProduct` instances to
    /// their `ObjectPlacement` slot.
    pub product_placements: Vec<(u64, u32)>,
    /// Length conversion factor to meters used when scaling local translations.
    pub length_to_meters: f64,
}

impl PlacementTable {
    /// Returns the number of `IfcLocalPlacement` records in the table.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entity_ids.len()
    }

    /// Returns `true` when the table contains zero placements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entity_ids.is_empty()
    }

    /// Looks up the dense slot for `placement_entity_id` in `O(log N)` time.
    #[must_use]
    pub fn slot_of(&self, placement_entity_id: u64) -> Option<u32> {
        let idx = self.entity_ids.binary_search(&placement_entity_id).ok()?;
        u32::try_from(idx).ok()
    }

    /// Looks up the dense placement slot assigned to `product_entity_id` in `O(log P)` time.
    #[must_use]
    pub fn product_placement_slot(&self, product_entity_id: u64) -> Option<u32> {
        let idx = self
            .product_placements
            .binary_search_by_key(&product_entity_id, |&(id, _)| id)
            .ok()?;
        self.product_placements.get(idx).map(|&(_, slot)| slot)
    }

    /// Evaluates column-major world 4x4 matrices in meters on CPU, iterating depth-by-depth
    /// along `level_offsets` and `topo_order`.
    #[must_use]
    pub fn eval_world_matrices_cpu(&self) -> Vec<[f64; 16]> {
        let mut world = vec![IDENTITY_MAT4; self.entity_ids.len()];
        for window in self.level_offsets.windows(2) {
            let start = window[0] as usize;
            let end = window[1] as usize;
            let Some(level_slots) = self.topo_order.get(start..end) else {
                continue;
            };
            for &slot_u32 in level_slots {
                let slot = slot_u32 as usize;
                let Some(&local) = self.local_matrices.get(slot) else {
                    continue;
                };
                let parent = self.parent_slot.get(slot).copied().unwrap_or(NO_PARENT);
                let resolved = if parent == NO_PARENT {
                    local
                } else if let Some(&parent_world) = world.get(parent as usize) {
                    mul_mat4(parent_world, local)
                } else {
                    local
                };
                if let Some(dst) = world.get_mut(slot) {
                    *dst = resolved;
                }
            }
        }
        world
    }
}

/// Builds a [`PlacementTable`] from an in-memory STEP byte slice and its [`EntityIndex`],
/// resolving `UnitContext` internally.
pub fn build_placement_table_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    limits: &ScanLimits,
) -> Result<PlacementTable, SchemaError> {
    let units = UnitContext::from_bytes(bytes, index, limits)?;
    let inverse = build_inverse_graph(bytes, index, limits)?;
    build_placement_table_with_scale_bytes(bytes, index, &inverse, units.length_to_meters, limits)
}

/// Builds a [`PlacementTable`] from a seekable STEP stream and its [`EntityIndex`], resolving
/// `UnitContext` internally.
pub fn build_placement_table_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    limits: &ScanLimits,
) -> Result<PlacementTable, SchemaError> {
    let units = UnitContext::from_reader(reader, index, limits)?;
    let inverse = build_inverse_graph_reader(reader, index, limits)?;
    build_placement_table_with_scale_reader(reader, index, &inverse, units.length_to_meters, limits)
}

/// Builds a [`PlacementTable`] from an in-memory STEP byte slice using a pre-built
/// [`InverseGraph`] and explicit `length_to_meters` scale factor.
pub fn build_placement_table_with_scale_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    inverse: &InverseGraph,
    length_to_meters: f64,
    limits: &ScanLimits,
) -> Result<PlacementTable, SchemaError> {
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    build_placement_table_impl(&mut reader, inverse, length_to_meters)
}

/// Builds a [`PlacementTable`] from a seekable STEP stream using a pre-built [`InverseGraph`]
/// and explicit `length_to_meters` scale factor.
pub fn build_placement_table_with_scale_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    inverse: &InverseGraph,
    length_to_meters: f64,
    limits: &ScanLimits,
) -> Result<PlacementTable, SchemaError> {
    let mut ent_reader = EntityReader::from_reader(reader, index, limits);
    build_placement_table_impl(&mut ent_reader, inverse, length_to_meters)
}

#[derive(Debug, Clone)]
struct RawPlacement {
    entity_id: u64,
    entity_type: String,
    parent_id: Option<u64>,
    axis_id: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AxisKind {
    Axis3D,
    Axis2D,
    Linear,
}

#[derive(Debug, Clone, Copy)]
struct AxisDef {
    entity_id: u64,
    kind: AxisKind,
    location_id: u64,
    axis_id: Option<u64>,
    ref_dir_id: Option<u64>,
}

fn build_placement_table_impl<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    inverse: &InverseGraph,
    length_to_meters: f64,
) -> Result<PlacementTable, SchemaError> {
    if !length_to_meters.is_finite() || length_to_meters <= 0.0 {
        return Err(SchemaError::InvalidUnit {
            entity_id: 0,
            detail: "length_to_meters must be finite and positive",
        });
    }

    let index = reader.index;
    reject_unsupported_placement_types(index)?;

    let local_tid = index.types.id_of("IFCLOCALPLACEMENT");
    let linear_tid = index.types.id_of("IFCLINEARPLACEMENT");
    let axis_linear_slots = collect_slots_of_type(index, "IFCAXIS2PLACEMENTLINEAR");

    if local_tid.is_none() && linear_tid.is_none() && axis_linear_slots.is_empty() {
        return Ok(PlacementTable {
            entity_ids: Vec::new(),
            parent_slot: Vec::new(),
            local_matrices: Vec::new(),
            topo_order: Vec::new(),
            level_offsets: vec![0],
            product_placements: Vec::new(),
            length_to_meters,
        });
    }

    let decoded_alignments = if linear_tid.is_some() || !axis_linear_slots.is_empty() {
        let mut units = from_entity_reader(reader)?;
        units.length_to_meters = length_to_meters;
        Some(extract_alignments_for_placement(reader, units)?)
    } else {
        None
    };

    let mut placement_index_slots: Vec<u32> = Vec::new();
    for (slot_usize, &tid) in index.type_ids().iter().enumerate() {
        if Some(tid) == local_tid || Some(tid) == linear_tid {
            placement_index_slots.push(slot_usize as u32);
        }
    }

    let n = placement_index_slots.len();
    let _ = check_u32_limit(n, "placement_nodes")?;

    let mut entity_ids = Vec::with_capacity(n);
    for &idx_slot in &placement_index_slots {
        entity_ids.push(span_at(index, idx_slot)?.id);
    }

    let raw_placements = hydrate_placements(reader, &placement_index_slots)?;
    let mut parent_slot = vec![NO_PARENT; n];
    let mut axis_ids = Vec::with_capacity(n + axis_linear_slots.len());

    for (p_slot, raw) in raw_placements.iter().enumerate() {
        if let Some(parent_id) = raw.parent_id {
            check_ref_exists(index, raw.entity_id, parent_id)?;
            let Ok(ps) = entity_ids.binary_search(&parent_id) else {
                return Err(SchemaError::InvalidAttribute {
                    entity_id: raw.entity_id,
                    entity_type: raw.entity_type.clone(),
                    attr_index: 0,
                    detail: "PlacementRelTo must reference an IfcLocalPlacement or IfcLinearPlacement",
                });
            };
            if let Some(dst) = parent_slot.get_mut(p_slot) {
                *dst = ps as u32;
            }
        }
        axis_ids.push(raw.axis_id);
    }
    for &slot in &axis_linear_slots {
        axis_ids.push(span_at(index, slot)?.id);
    }

    let (topo_order, level_offsets) = compute_topo_levels(&entity_ids, &parent_slot)?;

    axis_ids.sort_unstable();
    axis_ids.dedup();
    let axis_map = hydrate_axes(reader, &axis_ids)?;

    let mut point_ids: Vec<u64> = Vec::with_capacity(axis_map.len());
    let mut linear_point_ids: Vec<u64> = Vec::new();
    let mut dir_ids: Vec<u64> = Vec::with_capacity(axis_map.len() * 2);
    for axis_def in axis_map.values() {
        match axis_def.kind {
            AxisKind::Axis3D | AxisKind::Axis2D => point_ids.push(axis_def.location_id),
            AxisKind::Linear => linear_point_ids.push(axis_def.location_id),
        }
        if let Some(id) = axis_def.axis_id {
            dir_ids.push(id);
        }
        if let Some(id) = axis_def.ref_dir_id {
            dir_ids.push(id);
        }
    }
    point_ids.sort_unstable();
    point_ids.dedup();
    linear_point_ids.sort_unstable();
    linear_point_ids.dedup();
    dir_ids.sort_unstable();
    dir_ids.dedup();

    let point_map = hydrate_cartesian_points(reader, &point_ids)?;
    let linear_point_map = if linear_point_ids.is_empty() {
        HashMap::new()
    } else {
        let empty_alignments = DecodedAlignments {
            alignments: Vec::new(),
            curve_to_alignment: HashMap::new(),
        };
        let alignments_ref = decoded_alignments.as_ref().unwrap_or(&empty_alignments);
        hydrate_linear_points(reader, &linear_point_ids, alignments_ref, length_to_meters)?
    };
    let dir_map = hydrate_directions(reader, &dir_ids)?;

    let mut local_matrices = Vec::with_capacity(n);
    for raw in &raw_placements {
        let Some(axis_def) = axis_map.get(&raw.axis_id) else {
            return Err(SchemaError::DanglingRef {
                source_id: raw.entity_id,
                target_id: raw.axis_id,
            });
        };
        let mat = assemble_axis_matrix(
            axis_def,
            &point_map,
            &linear_point_map,
            &dir_map,
            length_to_meters,
        )?;
        local_matrices.push(mat);
    }

    let product_placements = collect_product_placements(
        reader,
        inverse,
        local_tid,
        linear_tid,
        &placement_index_slots,
        &entity_ids,
    )?;

    Ok(PlacementTable {
        entity_ids,
        parent_slot,
        local_matrices,
        topo_order,
        level_offsets,
        product_placements,
        length_to_meters,
    })
}

fn reject_unsupported_placement_types(index: &EntityIndex) -> Result<(), SchemaError> {
    let Some(bad_tid) = index.types.id_of("IFCGRIDPLACEMENT") else {
        return Ok(());
    };
    for (slot, &tid) in index.type_ids().iter().enumerate() {
        if tid == bad_tid {
            let entity_id = index.ids().get(slot).copied().unwrap_or(0);
            return Err(SchemaError::InvalidAttribute {
                entity_id,
                entity_type: "IFCGRIDPLACEMENT".to_owned(),
                attr_index: 0,
                detail: "unsupported placement subtype",
            });
        }
    }
    Ok(())
}

fn hydrate_placements<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    placement_index_slots: &[u32],
) -> Result<Vec<RawPlacement>, SchemaError> {
    let n = placement_index_slots.len();
    let ordered = reader.spans_for_slots(placement_index_slots)?;

    let mut out = vec![
        RawPlacement {
            entity_id: 0,
            entity_type: String::new(),
            parent_id: None,
            axis_id: 0,
        };
        n
    ];

    for (p_slot, span) in ordered {
        let rec = reader.read_simple_span(span)?;
        let parent_id = opt_entity_ref(&rec, 0)?;
        let axis_id = req_entity_ref(&rec, 1)?;
        check_ref_exists(reader.index, rec.id, axis_id)?;
        if let Some(dst) = out.get_mut(p_slot) {
            *dst = RawPlacement {
                entity_id: rec.id,
                entity_type: rec.type_name,
                parent_id,
                axis_id,
            };
        }
    }
    Ok(out)
}

fn hydrate_axes<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    axis_ids: &[u64],
) -> Result<HashMap<u64, AxisDef>, SchemaError> {
    let spans = reader.spans_for_ids(axis_ids)?;
    let mut map = HashMap::with_capacity(spans.len());

    for span in spans {
        let rec = reader.read_simple_span(span)?;
        let kind = match rec.type_name.as_str() {
            "IFCAXIS2PLACEMENT3D" => AxisKind::Axis3D,
            "IFCAXIS2PLACEMENT2D" => AxisKind::Axis2D,
            "IFCAXIS2PLACEMENTLINEAR" => AxisKind::Linear,
            _ => {
                return Err(SchemaError::InvalidAttribute {
                    entity_id: rec.id,
                    entity_type: rec.type_name,
                    attr_index: 0,
                    detail: "unsupported RelativePlacement subtype",
                });
            }
        };

        let location_id = req_entity_ref(&rec, 0)?;
        check_ref_exists(reader.index, rec.id, location_id)?;

        let (axis_id, ref_dir_id) = match kind {
            AxisKind::Axis3D | AxisKind::Linear => {
                let a = opt_entity_ref(&rec, 1)?;
                let r = opt_entity_ref(&rec, 2)?;
                (a, r)
            }
            AxisKind::Axis2D => {
                let r = opt_entity_ref(&rec, 1)?;
                (None, r)
            }
        };
        if let Some(id) = axis_id {
            check_ref_exists(reader.index, rec.id, id)?;
        }
        if let Some(id) = ref_dir_id {
            check_ref_exists(reader.index, rec.id, id)?;
        }

        map.insert(
            rec.id,
            AxisDef {
                entity_id: rec.id,
                kind,
                location_id,
                axis_id,
                ref_dir_id,
            },
        );
    }

    Ok(map)
}

type LinearPointMap = HashMap<u64, ([f64; 3], [f64; 3])>;

fn hydrate_linear_points<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    linear_point_ids: &[u64],
    decoded: &DecodedAlignments,
    length_to_meters: f64,
) -> Result<LinearPointMap, SchemaError> {
    let spans = reader.spans_for_ids(linear_point_ids)?;
    let mut map = HashMap::with_capacity(spans.len());

    for span in spans {
        let rec = reader.read_simple_span(span)?;
        if rec.type_name != "IFCPOINTBYDISTANCEEXPRESSION" {
            return Err(SchemaError::InvalidAttribute {
                entity_id: rec.id,
                entity_type: rec.type_name,
                attr_index: 0,
                detail: "IfcAxis2PlacementLinear Location must reference an IfcPointByDistanceExpression",
            });
        }
        let station_m = req_real(&rec, 0)? * length_to_meters;
        let offset_lateral_m = opt_real(&rec, 1)?.unwrap_or(0.0) * length_to_meters;
        let offset_vertical_m = opt_real(&rec, 2)?.unwrap_or(0.0) * length_to_meters;
        let offset_longitudinal_m = opt_real(&rec, 3)?.unwrap_or(0.0) * length_to_meters;
        let basis_curve_id = req_entity_ref(&rec, 4)?;
        check_ref_exists(reader.index, rec.id, basis_curve_id)?;

        let Some(&align_idx) = decoded.curve_to_alignment.get(&basis_curve_id) else {
            return Err(SchemaError::InvalidAttribute {
                entity_id: rec.id,
                entity_type: rec.type_name,
                attr_index: 4,
                detail: "missing Alignment3D or curve for IfcPointByDistanceExpression BasisCurve",
            });
        };
        let Some(alignment) = decoded.alignments.get(align_idx) else {
            return Err(SchemaError::InvalidAttribute {
                entity_id: rec.id,
                entity_type: rec.type_name,
                attr_index: 4,
                detail: "Alignment3D index out of bounds",
            });
        };
        let Some(sample) = alignment.evaluate_at_station(station_m) else {
            return Err(SchemaError::InvalidAttribute {
                entity_id: rec.id,
                entity_type: rec.type_name,
                attr_index: 0,
                detail: "DistanceAlong is outside Alignment3D station range",
            });
        };

        let tx = sample.tangent_xy.cos();
        let ty = sample.tangent_xy.sin();
        let t_norm = (1.0 + sample.grade * sample.grade).sqrt();
        let t3 = [tx / t_norm, ty / t_norm, sample.grade / t_norm];
        let lat_n = [-ty, tx, 0.0];

        let loc_m = [
            sample.x + offset_longitudinal_m * t3[0] + offset_lateral_m * lat_n[0],
            sample.y + offset_longitudinal_m * t3[1] + offset_lateral_m * lat_n[1],
            sample.z + offset_longitudinal_m * t3[2] + offset_vertical_m,
        ];
        map.insert(rec.id, (loc_m, t3));
    }

    Ok(map)
}

fn hydrate_cartesian_points<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    point_ids: &[u64],
) -> Result<HashMap<u64, [f64; 3]>, SchemaError> {
    hydrate_vec3_map(
        reader,
        point_ids,
        "IFCCARTESIANPOINT",
        "expected IfcCartesianPoint for Location",
        1,
        "IfcCartesianPoint Coordinates must have 1 to 3 elements",
    )
}

fn hydrate_directions<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    dir_ids: &[u64],
) -> Result<HashMap<u64, [f64; 3]>, SchemaError> {
    hydrate_vec3_map(
        reader,
        dir_ids,
        "IFCDIRECTION",
        "expected IfcDirection",
        2,
        "IfcDirection DirectionRatios must have 2 or 3 elements",
    )
}

fn hydrate_vec3_map<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    ids: &[u64],
    expected_type: &str,
    type_err_detail: &'static str,
    min_len: usize,
    len_err_detail: &'static str,
) -> Result<HashMap<u64, [f64; 3]>, SchemaError> {
    let spans = reader.spans_for_ids(ids)?;
    let mut map = HashMap::with_capacity(spans.len());

    for span in spans {
        let rec = reader.read_simple_span(span)?;
        if rec.type_name != expected_type {
            return Err(SchemaError::InvalidAttribute {
                entity_id: rec.id,
                entity_type: rec.type_name,
                attr_index: 0,
                detail: type_err_detail,
            });
        }
        let items = req_list(&rec, 0)?;
        let mut vec3 = [0.0_f64; 3];
        for (i, item) in items.iter().enumerate() {
            let v = value_as_real(item, rec.id, &rec.type_name, 0)?;
            if let Some(dst) = vec3.get_mut(i) {
                *dst = v;
            }
        }
        if items.len() < min_len || items.len() > 3 {
            return Err(SchemaError::InvalidAttribute {
                entity_id: rec.id,
                entity_type: rec.type_name,
                attr_index: 0,
                detail: len_err_detail,
            });
        }
        map.insert(rec.id, vec3);
    }
    Ok(map)
}

fn assemble_axis_matrix(
    axis_def: &AxisDef,
    point_map: &HashMap<u64, [f64; 3]>,
    linear_point_map: &HashMap<u64, ([f64; 3], [f64; 3])>,
    dir_map: &HashMap<u64, [f64; 3]>,
    length_to_meters: f64,
) -> Result<[f64; 16], SchemaError> {
    match axis_def.kind {
        AxisKind::Axis3D => {
            let Some(&raw_loc) = point_map.get(&axis_def.location_id) else {
                return Err(SchemaError::DanglingRef {
                    source_id: axis_def.entity_id,
                    target_id: axis_def.location_id,
                });
            };
            let loc_m = [
                raw_loc[0] * length_to_meters,
                raw_loc[1] * length_to_meters,
                raw_loc[2] * length_to_meters,
            ];
            assemble_3d_or_linear_matrix(axis_def, "IFCAXIS2PLACEMENT3D", loc_m, None, dir_map)
        }
        AxisKind::Linear => {
            let Some(&(loc_m, default_tangent)) = linear_point_map.get(&axis_def.location_id)
            else {
                return Err(SchemaError::DanglingRef {
                    source_id: axis_def.entity_id,
                    target_id: axis_def.location_id,
                });
            };
            assemble_3d_or_linear_matrix(
                axis_def,
                "IFCAXIS2PLACEMENTLINEAR",
                loc_m,
                Some(default_tangent),
                dir_map,
            )
        }
        AxisKind::Axis2D => {
            let Some(&raw_loc) = point_map.get(&axis_def.location_id) else {
                return Err(SchemaError::DanglingRef {
                    source_id: axis_def.entity_id,
                    target_id: axis_def.location_id,
                });
            };
            let loc_m = [
                raw_loc[0] * length_to_meters,
                raw_loc[1] * length_to_meters,
                raw_loc[2] * length_to_meters,
            ];
            let raw_r = match axis_def.ref_dir_id {
                Some(id) => dir_map.get(&id).copied().ok_or(SchemaError::DanglingRef {
                    source_id: axis_def.entity_id,
                    target_id: id,
                })?,
                None => [1.0, 0.0, 0.0],
            };
            let norm = raw_r[0].hypot(raw_r[1]);
            if !norm.is_finite() || norm <= DIR_EPS {
                return Err(SchemaError::InvalidAttribute {
                    entity_id: axis_def.entity_id,
                    entity_type: "IFCAXIS2PLACEMENT2D".to_owned(),
                    attr_index: 1,
                    detail: "2D RefDirection must be non-zero",
                });
            }
            let ux = raw_r[0] / norm;
            let uy = raw_r[1] / norm;

            Ok([
                ux, uy, 0.0, 0.0, //
                -uy, ux, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                loc_m[0], loc_m[1], loc_m[2], 1.0,
            ])
        }
    }
}

fn assemble_3d_or_linear_matrix(
    axis_def: &AxisDef,
    entity_type: &str,
    loc_m: [f64; 3],
    default_ref_dir: Option<[f64; 3]>,
    dir_map: &HashMap<u64, [f64; 3]>,
) -> Result<[f64; 16], SchemaError> {
    let raw_z = match axis_def.axis_id {
        Some(id) => dir_map.get(&id).copied().ok_or(SchemaError::DanglingRef {
            source_id: axis_def.entity_id,
            target_id: id,
        })?,
        None => [0.0, 0.0, 1.0],
    };
    let Some(z) = normalize3(raw_z) else {
        return Err(SchemaError::InvalidAttribute {
            entity_id: axis_def.entity_id,
            entity_type: entity_type.to_owned(),
            attr_index: 1,
            detail: "Axis direction must be non-zero",
        });
    };

    let r_unit = match axis_def.ref_dir_id {
        Some(id) => {
            let raw_r = dir_map.get(&id).copied().ok_or(SchemaError::DanglingRef {
                source_id: axis_def.entity_id,
                target_id: id,
            })?;
            let Some(unit) = normalize3(raw_r) else {
                return Err(SchemaError::InvalidAttribute {
                    entity_id: axis_def.entity_id,
                    entity_type: entity_type.to_owned(),
                    attr_index: 2,
                    detail: "RefDirection must be non-zero",
                });
            };
            unit
        }
        None => match default_ref_dir {
            Some(tangent) => normalize3(tangent).unwrap_or([1.0, 0.0, 0.0]),
            None => {
                // IFC4 IfcFirstProjAxis default: (1,0,0), falling back to (0,1,0) when Axis is +-X.
                if z[0].abs() > 1.0 - 1e-9 && z[1].abs() < 1e-9 && z[2].abs() < 1e-9 {
                    [0.0, 1.0, 0.0]
                } else {
                    [1.0, 0.0, 0.0]
                }
            }
        },
    };

    let dot = r_unit[0] * z[0] + r_unit[1] * z[1] + r_unit[2] * z[2];
    let x_raw = [
        r_unit[0] - dot * z[0],
        r_unit[1] - dot * z[1],
        r_unit[2] - dot * z[2],
    ];
    let Some(x) = normalize3(x_raw) else {
        return Err(SchemaError::InvalidAttribute {
            entity_id: axis_def.entity_id,
            entity_type: entity_type.to_owned(),
            attr_index: 2,
            detail: "Axis and RefDirection must not be collinear",
        });
    };
    let y_raw = cross3(z, x);
    let y = normalize3(y_raw).unwrap_or(y_raw);

    Ok([
        x[0], x[1], x[2], 0.0, //
        y[0], y[1], y[2], 0.0, //
        z[0], z[1], z[2], 0.0, //
        loc_m[0], loc_m[1], loc_m[2], 1.0,
    ])
}

fn compute_topo_levels(
    entity_ids: &[u64],
    parent_slot: &[u32],
) -> Result<(Vec<u32>, Vec<u32>), SchemaError> {
    let n = entity_ids.len();
    if n == 0 {
        return Ok((Vec::new(), vec![0]));
    }

    let mut color = vec![0_u8; n];
    let mut depth = vec![0_u32; n];
    let mut path: Vec<usize> = Vec::new();

    for start in 0..n {
        if color.get(start).copied().unwrap_or(2) != 0 {
            continue;
        }
        path.clear();
        let mut cur = start;
        loop {
            match color.get(cur).copied().unwrap_or(2) {
                1 => {
                    let entity_id = entity_ids.get(cur).copied().unwrap_or(0);
                    return Err(SchemaError::CycleDetected {
                        kind: "placement",
                        entity_id,
                    });
                }
                2 => break,
                _ => {}
            }
            if let Some(c) = color.get_mut(cur) {
                *c = 1;
            }
            path.push(cur);
            let p = parent_slot.get(cur).copied().unwrap_or(NO_PARENT);
            if p == NO_PARENT {
                break;
            }
            cur = p as usize;
        }

        while let Some(node) = path.pop() {
            if let Some(c) = color.get_mut(node) {
                *c = 2;
            }
            let p = parent_slot.get(node).copied().unwrap_or(NO_PARENT);
            let node_depth = if p == NO_PARENT {
                0
            } else {
                depth.get(p as usize).copied().unwrap_or(0) + 1
            };
            if let Some(d) = depth.get_mut(node) {
                *d = node_depth;
            }
        }
    }

    let max_depth = depth.iter().copied().max().unwrap_or(0) as usize;
    let num_levels = max_depth + 1;
    let mut level_counts = vec![0_u32; num_levels];
    for &d in &depth {
        if let Some(c) = level_counts.get_mut(d as usize) {
            *c += 1;
        }
    }

    let mut level_offsets = Vec::with_capacity(num_levels + 1);
    level_offsets.push(0_u32);
    let mut acc = 0_u32;
    for &count in &level_counts {
        acc += count;
        level_offsets.push(acc);
    }

    let mut write_cursors = level_offsets.get(..num_levels).unwrap_or_default().to_vec();
    let mut topo_order = vec![0_u32; n];
    for (slot, &d) in depth.iter().enumerate() {
        let Some(cursor) = write_cursors.get_mut(d as usize) else {
            continue;
        };
        let pos = *cursor as usize;
        *cursor += 1;
        if let Some(dst) = topo_order.get_mut(pos) {
            *dst = slot as u32;
        }
    }

    Ok((topo_order, level_offsets))
}

fn collect_product_placements<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    inverse: &InverseGraph,
    local_tid: Option<u32>,
    linear_tid: Option<u32>,
    placement_index_slots: &[u32],
    placement_ids: &[u64],
) -> Result<Vec<(u64, u32)>, SchemaError> {
    let mut candidates: Vec<(EntitySpan, u32)> = Vec::new();
    for (p_slot, &idx_slot) in placement_index_slots.iter().enumerate() {
        for &ref_slot in inverse.referrers(idx_slot as usize) {
            let Some(span) = reader.index.at(ref_slot as usize) else {
                continue;
            };
            if Some(span.type_id) == local_tid || Some(span.type_id) == linear_tid {
                continue;
            }
            candidates.push((span, p_slot as u32));
        }
    }

    if reader.is_reader() {
        candidates.sort_unstable_by_key(|&(span, _)| span.offset);
    }

    let mut out = Vec::new();
    for (span, p_slot) in candidates {
        let Some(&expected_placement_id) = placement_ids.get(p_slot as usize) else {
            continue;
        };
        let rec = reader.read_simple_span(span)?;
        if rec.args.get(5) == Some(&StepValue::EntityRef(expected_placement_id)) {
            out.push((rec.id, p_slot));
        }
    }
    out.sort_unstable_by_key(|&(prod_id, _)| prod_id);
    out.dedup();
    Ok(out)
}

#[inline]
fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !len.is_finite() || len <= DIR_EPS {
        return None;
    }
    Some([v[0] / len, v[1] / len, v[2] / len])
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn mul_mat4(a: [f64; 16], b: [f64; 16]) -> [f64; 16] {
    let mut c = [0.0_f64; 16];
    for col in 0..4 {
        let b0 = b[col * 4];
        let b1 = b[col * 4 + 1];
        let b2 = b[col * 4 + 2];
        let b3 = b[col * 4 + 3];
        for row in 0..4 {
            c[col * 4 + row] = a[row] * b0 + a[4 + row] * b1 + a[8 + row] * b2 + a[12 + row] * b3;
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use ifcr_step::{ScanLimits, index_bytes};

    use super::{NO_PARENT, build_placement_table_bytes, build_placement_table_reader};
    use crate::error::SchemaError;

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('pl.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
             FILE_SCHEMA(('IFC4'));\n\
             ENDSEC;\n\
             DATA;\n\
             {data}\
             ENDSEC;\n\
             END-ISO-10303-21;\n"
        )
        .into_bytes()
    }

    #[test]
    fn evaluates_three_level_nesting_gram_schmidt_2d_mm_scaling_and_level_offsets()
    -> Result<(), Box<dyn std::error::Error>> {
        // Units in MILLI -> 0.001 m/mm.
        // #200: level 0 root at (1000, 0, 0) mm = (1, 0, 0) m, rotated 90 deg CCW around Z
        //       via non-orthogonal RefDirection (0, 2, 1) -> Gram-Schmidt gives X = (0, 1, 0).
        // #201: level 1 child relative to #200 at (2000, 0, 500) mm = (2, 0, 0.5) m, default axes.
        //       World translation = (1, 0, 0) + R_z(90) * (2, 0, 0.5) = (1, 2, 0.5) m.
        // #202: level 2 child relative to #201 via 2D placement at (0, 1000) mm = (0, 1, 0) m,
        //       RefDirection = (0, 1) (+90 deg CCW in local XY -> total 180 deg around Z).
        //       World translation = (1, 2, 0.5) + R_z(90) * (0, 1, 0) = (0, 2, 0.5) m.
        let step = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'P', $, $, $, $, $, #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., .MILLI., .METRE.);\n",
            "#10 = IFCCARTESIANPOINT((1000., 0., 0.));\n",
            "#11 = IFCDIRECTION((0., 0., 1.));\n",
            "#12 = IFCDIRECTION((0., 2., 1.));\n",
            "#13 = IFCAXIS2PLACEMENT3D(#10, #11, #12);\n",
            "#20 = IFCCARTESIANPOINT((2000., 0., 500.));\n",
            "#21 = IFCAXIS2PLACEMENT3D(#20, $, $);\n",
            "#30 = IFCCARTESIANPOINT((0., 1000.));\n",
            "#31 = IFCDIRECTION((0., 1.));\n",
            "#32 = IFCAXIS2PLACEMENT2D(#30, #31);\n",
            "#200 = IFCLOCALPLACEMENT($, #13);\n",
            "#201 = IFCLOCALPLACEMENT(#200, #21);\n",
            "#202 = IFCLOCALPLACEMENT(#201, #32);\n",
            "#300 = IFCWALL('0000000000000000000300', $, 'Wall', $, $, #202, $);\n",
        ));

        let limits = ScanLimits::default();
        let index = index_bytes(&step, &limits)?;
        let table_b = build_placement_table_bytes(&step, &index, &limits)?;
        let table_r = build_placement_table_reader(&mut Cursor::new(&step), &index, &limits)?;
        assert_eq!(table_b, table_r);
        assert_eq!(table_b.len(), 3);
        assert!(!table_b.is_empty());
        assert!((table_b.length_to_meters - 0.001).abs() < 1e-15);

        let s0 = table_b.slot_of(200).ok_or("slot 200")?;
        let s1 = table_b.slot_of(201).ok_or("slot 201")?;
        let s2 = table_b.slot_of(202).ok_or("slot 202")?;
        assert_eq!(table_b.parent_slot[s0 as usize], NO_PARENT);
        assert_eq!(table_b.parent_slot[s1 as usize], s0);
        assert_eq!(table_b.parent_slot[s2 as usize], s1);

        assert_eq!(table_b.level_offsets, vec![0, 1, 2, 3]);
        assert_eq!(table_b.topo_order, vec![s0, s1, s2]);
        assert_eq!(table_b.product_placement_slot(300), Some(s2));
        assert_eq!(table_b.product_placement_slot(999), None);

        let world = table_b.eval_world_matrices_cpu();
        let w2 = world[s2 as usize];
        // Total rotation is 180 deg around Z: X=(-1,0,0), Y=(0,-1,0), Z=(0,0,1), T=(0,2,0.5).
        let expected = [
            -1.0, 0.0, 0.0, 0.0, //
            0.0, -1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 2.0, 0.5, 1.0,
        ];
        for (actual, exp) in w2.iter().zip(expected.iter()) {
            assert!((actual - exp).abs() < 1e-12, "{actual} != {exp}");
        }
        Ok(())
    }

    #[test]
    fn rejects_placement_cycles_collinear_basis_and_unsupported_subtypes()
    -> Result<(), Box<dyn std::error::Error>> {
        let limits = ScanLimits::default();

        // Cycle #200 <-> #201.
        let step_cycle = wrap_step(concat!(
            "#10 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#11 = IFCAXIS2PLACEMENT3D(#10, $, $);\n",
            "#200 = IFCLOCALPLACEMENT(#201, #11);\n",
            "#201 = IFCLOCALPLACEMENT(#200, #11);\n",
        ));
        let idx_cycle = index_bytes(&step_cycle, &limits)?;
        assert!(matches!(
            build_placement_table_bytes(&step_cycle, &idx_cycle, &limits),
            Err(SchemaError::CycleDetected {
                kind: "placement",
                ..
            })
        ));

        // Collinear Axis and RefDirection.
        let step_collinear = wrap_step(concat!(
            "#10 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#11 = IFCDIRECTION((0., 0., 1.));\n",
            "#12 = IFCDIRECTION((0., 0., 5.));\n",
            "#13 = IFCAXIS2PLACEMENT3D(#10, #11, #12);\n",
            "#200 = IFCLOCALPLACEMENT($, #13);\n",
        ));
        let idx_collinear = index_bytes(&step_collinear, &limits)?;
        assert!(matches!(
            build_placement_table_bytes(&step_collinear, &idx_collinear, &limits),
            Err(SchemaError::InvalidAttribute { .. })
        ));

        // Unsupported placement subtype (IfcGridPlacement).
        let step_grid = wrap_step(concat!(
            "#200 = IFCGRIDPLACEMENT(#1, $, $);\n",
            "#300 = IFCWALL('0000000000000000000300', $, 'Wall', $, $, #200, $);\n",
        ));
        let idx_grid = index_bytes(&step_grid, &limits)?;
        assert!(matches!(
            build_placement_table_bytes(&step_grid, &idx_grid, &limits),
            Err(SchemaError::InvalidAttribute { .. })
        ));

        // Zero Axis direction and non-placement PlacementRelTo target.
        let step_zero_axis = wrap_step(concat!(
            "#10 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#11 = IFCDIRECTION((0., 0., 0.));\n",
            "#12 = IFCAXIS2PLACEMENT3D(#10, #11, $);\n",
            "#200 = IFCLOCALPLACEMENT($, #12);\n",
        ));
        let idx_zero_axis = index_bytes(&step_zero_axis, &limits)?;
        assert!(matches!(
            build_placement_table_bytes(&step_zero_axis, &idx_zero_axis, &limits),
            Err(SchemaError::InvalidAttribute { .. })
        ));

        let step_bad_rel_to = wrap_step(concat!(
            "#10 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#11 = IFCAXIS2PLACEMENT3D(#10, $, $);\n",
            "#200 = IFCLOCALPLACEMENT(#10, #11);\n",
        ));
        let idx_bad_rel_to = index_bytes(&step_bad_rel_to, &limits)?;
        assert!(matches!(
            build_placement_table_bytes(&step_bad_rel_to, &idx_bad_rel_to, &limits),
            Err(SchemaError::InvalidAttribute { .. })
        ));

        Ok(())
    }

    #[test]
    fn evaluates_linear_placement_against_decoded_alignment3d()
    -> Result<(), Box<dyn std::error::Error>> {
        let step = concat!(
            "ISO-10303-21;\n",
            "HEADER;\n",
            "FILE_DESCRIPTION(('ViewDefinition [ReferenceView]'),'2;1');\n",
            "FILE_NAME('lin.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n",
            "FILE_SCHEMA(('IFC4X3_ADD2'));\n",
            "ENDSEC;\n",
            "DATA;\n",
            "#1 = IFCPROJECT('0000000000000000000001', $, 'P', $, $, $, $, $, #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3, #4));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n",
            "#4 = IFCSIUNIT(*, .PLANEANGLEUNIT., $, .RADIAN.);\n",
            "#5 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.E-5, $, $);\n",
            "#6 = IFCCOMPOSITECURVE((), .F.);\n",
            "#7 = IFCGRADIENTCURVE((), .F., #6, $);\n",
            "#8 = IFCSHAPEREPRESENTATION(#5, 'Axis', 'Curve3D', (#7));\n",
            "#9 = IFCPRODUCTDEFINITIONSHAPE($, $, (#8));\n",
            "#10 = IFCALIGNMENT('0000000000000000000010', $, 'Road', $, $, $, #9, .USERDEFINED.);\n",
            "#11 = IFCALIGNMENTHORIZONTAL('0000000000000000000011', $, 'H', $, $, $, $);\n",
            "#12 = IFCALIGNMENTVERTICAL('0000000000000000000012', $, 'V', $, $, $, $);\n",
            "#13 = IFCRELNESTS('0000000000000000000013', $, $, $, #10, (#11, #12));\n",
            "#20 = IFCCARTESIANPOINT((0.0, 0.0));\n",
            "#21 = IFCALIGNMENTHORIZONTALSEGMENT($, $, #20, 0.0, 0.0, 0.0, 100.0, $, .LINE.);\n",
            "#22 = IFCALIGNMENTSEGMENT('0000000000000000000022', $, 'H1', $, $, $, $, #21);\n",
            "#23 = IFCRELNESTS('0000000000000000000023', $, $, $, #11, (#22));\n",
            "#30 = IFCALIGNMENTVERTICALSEGMENT($, $, 0.0, 100.0, 10.0, 0.02, 0.02, $, .CONSTANTGRADIENT.);\n",
            "#31 = IFCALIGNMENTSEGMENT('0000000000000000000031', $, 'V1', $, $, $, $, #30);\n",
            "#32 = IFCRELNESTS('0000000000000000000032', $, $, $, #12, (#31));\n",
            "#100 = IFCPOINTBYDISTANCEEXPRESSION(IFCLENGTHMEASURE(50.0), -2.0, 1.5, $, #7);\n",
            "#101 = IFCAXIS2PLACEMENTLINEAR(#100, $, $);\n",
            "#200 = IFCLINEARPLACEMENT($, #101, $);\n",
            "#201 = IFCCARTESIANPOINT((0.0, 0.0, 0.5));\n",
            "#202 = IFCAXIS2PLACEMENT3D(#201, $, $);\n",
            "#203 = IFCLOCALPLACEMENT(#200, #202);\n",
            "#300 = IFCBEAM('0000000000000000000300', $, 'PierCap', $, $, #203, $);\n",
            "ENDSEC;\n",
            "END-ISO-10303-21;\n",
        )
        .as_bytes();

        let limits = ScanLimits::default();
        let index = index_bytes(step, &limits)?;
        let table_b = build_placement_table_bytes(step, &index, &limits)?;
        let table_r = build_placement_table_reader(&mut Cursor::new(step), &index, &limits)?;
        assert_eq!(table_b, table_r);
        assert_eq!(table_b.len(), 2);

        let s_lin = table_b.slot_of(200).ok_or("slot 200")?;
        let s_child = table_b.slot_of(203).ok_or("slot 203")?;
        assert_eq!(table_b.product_placement_slot(300), Some(s_child));

        let world = table_b.eval_world_matrices_cpu();
        let w_lin = world[s_lin as usize];
        let w_child = world[s_child as usize];

        // At station 50 m: x = 50, y = 0 - 2.0 = -2.0, z = 10 + 0.02*50 + 1.5 = 12.5.
        assert!((w_lin[12] - 50.0).abs() < 1e-12);
        assert!((w_lin[13] - (-2.0)).abs() < 1e-12);
        assert!((w_lin[14] - 12.5).abs() < 1e-12);

        // Child local placement adds +0.5 m along Z -> 13.0 m.
        assert!((w_child[12] - 50.0).abs() < 1e-12);
        assert!((w_child[13] - (-2.0)).abs() < 1e-12);
        assert!((w_child[14] - 13.0).abs() < 1e-12);

        Ok(())
    }

    #[test]
    fn rejects_linear_placement_with_missing_alignment_or_curve()
    -> Result<(), Box<dyn std::error::Error>> {
        let limits = ScanLimits::default();

        let missing_align = wrap_step(concat!(
            "#10 = IFCCOMPOSITECURVE((), .F.);\n",
            "#100 = IFCPOINTBYDISTANCEEXPRESSION(10.0, $, $, $, #10);\n",
            "#101 = IFCAXIS2PLACEMENTLINEAR(#100, $, $);\n",
            "#200 = IFCLINEARPLACEMENT($, #101, $);\n",
        ));
        let idx_missing = index_bytes(&missing_align, &limits)?;
        assert!(matches!(
            build_placement_table_bytes(&missing_align, &idx_missing, &limits),
            Err(SchemaError::InvalidAttribute { .. })
        ));

        let dangling_curve = wrap_step(concat!(
            "#100 = IFCPOINTBYDISTANCEEXPRESSION(10.0, $, $, $, #999);\n",
            "#101 = IFCAXIS2PLACEMENTLINEAR(#100, $, $);\n",
        ));
        let idx_dangling = index_bytes(&dangling_curve, &limits)?;
        assert!(matches!(
            build_placement_table_bytes(&dangling_curve, &idx_dangling, &limits),
            Err(SchemaError::DanglingRef { target_id: 999, .. })
        ));

        Ok(())
    }
}
