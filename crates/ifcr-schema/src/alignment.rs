use std::collections::HashMap;
use std::io::{Read, Seek};

use ifcr_step::{EntityIndex, EntityRecord, ScanLimits, StepValue};

use crate::error::SchemaError;
use crate::export::{ElementArgs, IfcModelBuilder, IfcModelConfig};
use crate::step_access::{
    EntityReader, collect_slots_of_type, opt_entity_ref, opt_real, opt_string, req_entity_ref,
    req_entity_ref_slice, req_enum, req_list, req_real, span_at, value_as_real,
};
use crate::units::UnitContext;

const STATION_EPS: f64 = 1e-9;

/// Geometry kind of an IFC 4.3 horizontal alignment segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HorizontalSegmentKind {
    /// Straight line segment (`LINE`).
    Line,
    /// Circular arc segment (`CIRCULARARC`) with signed radius in meters (`> 0` curves left/CCW).
    CircularArc {
        /// Signed radius of curvature in meters (`> 0` CCW/left, `< 0` CW/right).
        radius_m: f64,
    },
    /// Linear-curvature Euler spiral (`CLOTHOID`).
    Clothoid {
        /// Signed start radius of curvature in meters (`0.0` indicates straight / infinite).
        start_radius_m: f64,
        /// Signed end radius of curvature in meters (`0.0` indicates straight / infinite).
        end_radius_m: f64,
    },
}

/// Decoded IFC 4.3 horizontal alignment segment in meters and radians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HorizontalSegment {
    /// Cumulative station distance along the horizontal alignment at segment start in meters.
    pub start_dist_along_m: f64,
    /// Planimetric start coordinates `[x, y]` in meters.
    pub start_point_m: [f64; 2],
    /// Start tangent bearing angle in radians (counter-clockwise from `+X`).
    pub start_direction_rad: f64,
    /// Horizontal arc length of this segment in meters.
    pub segment_length_m: f64,
    /// Horizontal curve geometry classification and curvature parameters.
    pub kind: HorizontalSegmentKind,
}

impl HorizontalSegment {
    /// Evaluates `[x, y, tangent_xy_rad]` at local arc-length offset `u_m` in `[0, segment_length_m]`.
    #[must_use]
    pub fn evaluate_at_offset(&self, u_m: f64) -> Option<(f64, f64, f64)> {
        if !u_m.is_finite() || u_m < -STATION_EPS || u_m > self.segment_length_m + STATION_EPS {
            return None;
        }
        let u = u_m.clamp(0.0, self.segment_length_m);
        let x0 = self.start_point_m[0];
        let y0 = self.start_point_m[1];
        let dir0 = self.start_direction_rad;

        match self.kind {
            HorizontalSegmentKind::Line => {
                let x = x0 + u * dir0.cos();
                let y = y0 + u * dir0.sin();
                Some((x, y, dir0))
            }
            HorizontalSegmentKind::CircularArc { radius_m } => {
                if !radius_m.is_finite() || radius_m == 0.0 {
                    return None;
                }
                let delta = u / radius_m;
                let half = 0.5 * delta;
                let chord = 2.0 * radius_m * half.sin();
                let mid = dir0 + half;
                let x = x0 + chord * mid.cos();
                let y = y0 + chord * mid.sin();
                Some((x, y, dir0 + delta))
            }
            HorizontalSegmentKind::Clothoid {
                start_radius_m,
                end_radius_m,
            } => {
                if u == 0.0 || self.segment_length_m == 0.0 {
                    return Some((x0, y0, dir0));
                }
                let kappa0 = radius_to_curvature(start_radius_m)?;
                let kappa1 = radius_to_curvature(end_radius_m)?;
                let a = (kappa1 - kappa0) / self.segment_length_m;
                let tangent_xy = dir0 + kappa0 * u + 0.5 * a * u * u;

                let max_sweep = (kappa0.abs().max(kappa1.abs()) * u).max((0.5 * a * u * u).abs());
                let n_panels = ((max_sweep / 0.1).ceil() as usize).clamp(4, 256);
                let h = u / (n_panels as f64);
                let half_h = 0.5 * h;

                let s30 = 30.0_f64.sqrt();
                let t1 = ((15.0 - 2.0 * s30) / 35.0).sqrt();
                let t2 = ((15.0 + 2.0 * s30) / 35.0).sqrt();
                let w1 = (18.0 + s30) / 36.0;
                let w2 = (18.0 - s30) / 36.0;
                let quad = [(-t2, w2), (-t1, w1), (t1, w1), (t2, w2)];

                let mut dx = 0.0_f64;
                let mut dy = 0.0_f64;
                for panel in 0..n_panels {
                    let mid = (panel as f64 + 0.5) * h;
                    let mut px = 0.0_f64;
                    let mut py = 0.0_f64;
                    for &(node, weight) in &quad {
                        let s = mid + half_h * node;
                        let theta = dir0 + kappa0 * s + 0.5 * a * s * s;
                        px += weight * theta.cos();
                        py += weight * theta.sin();
                    }
                    dx += half_h * px;
                    dy += half_h * py;
                }
                Some((x0 + dx, y0 + dy, tangent_xy))
            }
        }
    }
}

/// Geometry kind of an IFC 4.3 vertical alignment segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VerticalSegmentKind {
    /// Constant slope straight grade (`CONSTANTGRADIENT`).
    ConstantGradient,
    /// Vertical circular arc (`CIRCULARARC`) with signed radius in meters (`> 0` sag, `< 0` crest).
    CircularArc {
        /// Signed radius of curvature in meters (`> 0` concave upward/sag, `< 0` crest).
        radius_m: f64,
    },
    /// Vertical parabolic arc (`PARABOLICARC`) with vertical curve parameter `k_m`.
    ParabolicArc {
        /// Vertical curve parameter `K = L / (g1 - g0)` in meters.
        k_m: f64,
    },
}

/// Decoded IFC 4.3 vertical alignment segment in meters and dimensionless slope (`dz/ds`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerticalSegment {
    /// Station distance along the horizontal alignment at segment start in meters.
    pub start_dist_along_m: f64,
    /// Horizontal projection length of this segment in meters.
    pub horizontal_length_m: f64,
    /// Elevation at `start_dist_along_m` in meters.
    pub start_height_m: f64,
    /// Longitudinal gradient `dz / ds` at segment start (dimensionless).
    pub start_gradient: f64,
    /// Longitudinal gradient `dz / ds` at segment end (dimensionless).
    pub end_gradient: f64,
    /// Vertical curve geometry classification and curvature parameter.
    pub kind: VerticalSegmentKind,
}

impl VerticalSegment {
    /// Evaluates `(z_m, grade)` at local horizontal offset `u_m` in `[0, horizontal_length_m]`.
    #[must_use]
    pub fn evaluate_at_offset(&self, u_m: f64) -> Option<(f64, f64)> {
        if !u_m.is_finite() || u_m < -STATION_EPS || u_m > self.horizontal_length_m + STATION_EPS {
            return None;
        }
        let u = u_m.clamp(0.0, self.horizontal_length_m);
        let z0 = self.start_height_m;
        let g0 = self.start_gradient;
        let g1 = self.end_gradient;
        let len = self.horizontal_length_m;

        match self.kind {
            VerticalSegmentKind::ConstantGradient => Some((z0 + g0 * u, g0)),
            VerticalSegmentKind::ParabolicArc { .. } => {
                if len == 0.0 {
                    return Some((z0, g0));
                }
                let dg = g1 - g0;
                let z = z0 + g0 * u + (dg / (2.0 * len)) * u * u;
                let grade = g0 + (dg / len) * u;
                Some((z, grade))
            }
            VerticalSegmentKind::CircularArc { radius_m } => {
                if !radius_m.is_finite() || radius_m == 0.0 {
                    return None;
                }
                let r_signed = signed_vertical_radius(radius_m, g0, g1);
                let theta0 = g0.atan();
                let sin0 = theta0.sin();
                let cos0 = theta0.cos();
                let sin_t_raw = sin0 + u / r_signed;
                if sin_t_raw.abs() > 1.0 + 1e-9 {
                    return None;
                }
                let sin_t = sin_t_raw.clamp(-1.0, 1.0);
                let cos_t = (1.0 - sin_t * sin_t).max(0.0).sqrt();
                // Identical to `z0 + r_signed * (cos0 - cos_t)` without small-angle cancellation.
                let z = z0 + u * (sin_t + sin0) / (cos0 + cos_t);
                let grade = if cos_t > 0.0 {
                    sin_t / cos_t
                } else {
                    sin_t.signum() * f64::INFINITY
                };
                Some((z, grade))
            }
        }
    }
}

/// Sampled 3D alignment position, horizontal tangent angle, and vertical grade at a station.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlignmentSample {
    /// Planimetric X coordinate in meters.
    pub x: f64,
    /// Planimetric Y coordinate in meters.
    pub y: f64,
    /// Vertical elevation Z coordinate in meters.
    pub z: f64,
    /// Horizontal tangent direction angle in radians (counter-clockwise from `+X`).
    pub tangent_xy: f64,
    /// Longitudinal vertical grade `dz / ds` (dimensionless).
    pub grade: f64,
}

/// Decoded IFC 4.3 3D alignment composed of horizontal and vertical segments in meters.
#[derive(Debug, Clone, PartialEq)]
pub struct Alignment3D {
    /// STEP `#id` of the `IfcAlignment` entity.
    pub alignment_id: u64,
    /// Optional alignment `Name` attribute.
    pub name: Option<String>,
    /// Ordered horizontal alignment segments in meters and radians.
    pub horizontal: Vec<HorizontalSegment>,
    /// Ordered vertical alignment segments in meters and dimensionless slope.
    pub vertical: Vec<VerticalSegment>,
}

impl Alignment3D {
    /// Evaluates exact `f64` vertical elevation `z` in meters at `station_m`.
    #[must_use]
    pub fn evaluate_vertical_z(&self, station_m: f64) -> Option<f64> {
        self.evaluate_vertical(station_m).map(|(z, _)| z)
    }

    /// Evaluates exact `f64` vertical `(z_m, grade)` at `station_m`.
    #[must_use]
    pub fn evaluate_vertical(&self, station_m: f64) -> Option<(f64, f64)> {
        if !station_m.is_finite() || self.vertical.is_empty() {
            return None;
        }
        let seg = find_segment_by_range(&self.vertical, station_m, |s| {
            (s.start_dist_along_m, s.horizontal_length_m)
        })?;
        seg.evaluate_at_offset(station_m - seg.start_dist_along_m)
    }

    /// Evaluates exact `f64` horizontal `(x_m, y_m, tangent_xy_rad)` at `station_m`.
    #[must_use]
    pub fn evaluate_xy(&self, station_m: f64) -> Option<(f64, f64, f64)> {
        if !station_m.is_finite() || self.horizontal.is_empty() {
            return None;
        }
        let seg = find_segment_by_range(&self.horizontal, station_m, |s| {
            (s.start_dist_along_m, s.segment_length_m)
        })?;
        seg.evaluate_at_offset(station_m - seg.start_dist_along_m)
    }

    /// Evaluates the full 3D [`AlignmentSample`] `(x, y, z, tangent_xy, grade)` at `station_m`.
    ///
    /// When `vertical` is empty, defaults `(z, grade)` to `(0.0, 0.0)`.
    #[must_use]
    pub fn evaluate_at_station(&self, station_m: f64) -> Option<AlignmentSample> {
        let (x, y, tangent_xy) = self.evaluate_xy(station_m)?;
        let (z, grade) = if self.vertical.is_empty() {
            (0.0, 0.0)
        } else {
            self.evaluate_vertical(station_m)?
        };
        Some(AlignmentSample {
            x,
            y,
            z,
            tangent_xy,
            grade,
        })
    }
}

pub(crate) struct DecodedAlignments {
    pub alignments: Vec<Alignment3D>,
    pub curve_to_alignment: HashMap<u64, usize>,
}

/// Decodes all IFC 4.3 `IFCALIGNMENT` entities and their horizontal/vertical segment hierarchies
/// into meter-scaled [`Alignment3D`] models.
pub fn extract_alignments(
    bytes: &[u8],
    index: &EntityIndex,
) -> Result<Vec<Alignment3D>, SchemaError> {
    extract_alignments_with_limits(bytes, index, &ScanLimits::default())
}

/// Decodes all IFC 4.3 alignments using explicit [`ScanLimits`].
pub fn extract_alignments_with_limits(
    bytes: &[u8],
    index: &EntityIndex,
    limits: &ScanLimits,
) -> Result<Vec<Alignment3D>, SchemaError> {
    let units = UnitContext::from_bytes(bytes, index, limits)?;
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    Ok(extract_alignments_for_placement(&mut reader, units)?.alignments)
}

pub(crate) fn extract_alignments_for_placement<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    units: UnitContext,
) -> Result<DecodedAlignments, SchemaError> {
    let index = reader.index;
    let align_slots = collect_slots_of_type(index, "IFCALIGNMENT");
    if align_slots.is_empty() {
        return Ok(DecodedAlignments {
            alignments: Vec::new(),
            curve_to_alignment: HashMap::new(),
        });
    }

    let align_tid = index.types.id_of("IFCALIGNMENT");
    let horiz_tid = index.types.id_of("IFCALIGNMENTHORIZONTAL");
    let vert_tid = index.types.id_of("IFCALIGNMENTVERTICAL");

    let children_by_parent = collect_alignment_nesting(reader, align_tid, horiz_tid, vert_tid)?;

    let ordered = reader.spans_for_slots(&align_slots)?;
    let mut alignments = vec![
        Alignment3D {
            alignment_id: 0,
            name: None,
            horizontal: Vec::new(),
            vertical: Vec::new(),
        };
        align_slots.len()
    ];
    let mut curve_to_alignment: HashMap<u64, usize> = HashMap::new();

    for (align_idx, span) in ordered {
        let align_rec = reader.read_simple_span(span)?;
        let name = opt_string(&align_rec, 2)?.map(str::to_owned);
        curve_to_alignment.insert(align_rec.id, align_idx);
        register_product_rep_curves(reader, &align_rec, align_idx, &mut curve_to_alignment)?;

        let mut horizontal = Vec::new();
        let mut vertical = Vec::new();
        let mut direct_cum_s = 0.0_f64;

        if let Some(child_ids) = children_by_parent.get(&align_rec.id) {
            for &child_id in child_ids {
                let child_rec = reader.read_simple(align_rec.id, child_id)?;
                match child_rec.type_name.as_str() {
                    "IFCALIGNMENTHORIZONTAL" | "IFCALIGNMENTVERTICAL" => {
                        curve_to_alignment.insert(child_rec.id, align_idx);
                        register_product_rep_curves(
                            reader,
                            &child_rec,
                            align_idx,
                            &mut curve_to_alignment,
                        )?;
                        if child_rec.type_name == "IFCALIGNMENTHORIZONTAL" {
                            let mut cum_s =
                                opt_real(&child_rec, 7)?.unwrap_or(0.0) * units.length_to_meters;
                            decode_child_segments(
                                reader,
                                child_rec.id,
                                &children_by_parent,
                                units,
                                &mut cum_s,
                                &mut horizontal,
                                &mut vertical,
                            )?;
                        } else {
                            decode_child_segments(
                                reader,
                                child_rec.id,
                                &children_by_parent,
                                units,
                                &mut direct_cum_s,
                                &mut horizontal,
                                &mut vertical,
                            )?;
                        }
                    }
                    "IFCALIGNMENTSEGMENT" => {
                        decode_alignment_segment(
                            reader,
                            &child_rec,
                            units,
                            &mut direct_cum_s,
                            &mut horizontal,
                            &mut vertical,
                        )?;
                    }
                    _ => {}
                }
            }
        }

        vertical.sort_by(|a, b| a.start_dist_along_m.total_cmp(&b.start_dist_along_m));

        if let Some(dst) = alignments.get_mut(align_idx) {
            *dst = Alignment3D {
                alignment_id: align_rec.id,
                name,
                horizontal,
                vertical,
            };
        }
    }

    Ok(DecodedAlignments {
        alignments,
        curve_to_alignment,
    })
}

fn decode_child_segments<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    parent_id: u64,
    children_by_parent: &HashMap<u64, Vec<u64>>,
    units: UnitContext,
    cum_horiz_s: &mut f64,
    horizontal: &mut Vec<HorizontalSegment>,
    vertical: &mut Vec<VerticalSegment>,
) -> Result<(), SchemaError> {
    if let Some(seg_ids) = children_by_parent.get(&parent_id) {
        for &seg_id in seg_ids {
            let seg_rec = reader.read_simple(parent_id, seg_id)?;
            decode_alignment_segment(reader, &seg_rec, units, cum_horiz_s, horizontal, vertical)?;
        }
    }
    Ok(())
}

/// Exports a vertical alignment profile to a self-contained IFC 4.3 ADD2 STEP Part 21 string.
pub fn export_vertical_segments_step(
    alignment_name: &str,
    segments: &[VerticalSegment],
) -> Result<String, SchemaError> {
    let mut builder = IfcModelBuilder::new(IfcModelConfig::default())?;
    let project_id = builder.add_project("AlignmentProject", None)?;
    let align_id = builder.add_alignment(ElementArgs::new(alignment_name))?;
    builder.add_rel_aggregates(project_id, &[align_id])?;

    let vert_guid = builder.next_guid_val("IFCALIGNMENTVERTICAL");
    let vert_id = builder.add_entity(
        "IFCALIGNMENTVERTICAL",
        vec![
            vert_guid,
            StepValue::Null,
            StepValue::String(format!("{alignment_name}-Vertical")),
            StepValue::Null,
            StepValue::Null,
            StepValue::Null,
            StepValue::Null,
        ],
    )?;

    let nest_align_guid = builder.next_guid_val("IFCRELNESTS");
    builder.add_entity(
        "IFCRELNESTS",
        vec![
            nest_align_guid,
            StepValue::Null,
            StepValue::Null,
            StepValue::Null,
            StepValue::EntityRef(align_id),
            StepValue::List(vec![StepValue::EntityRef(vert_id)]),
        ],
    )?;

    let mut seg_refs = Vec::with_capacity(segments.len());
    for (idx, seg) in segments.iter().enumerate() {
        validate_vertical_segment(seg, idx)?;
        let (radius_val, predefined) = match seg.kind {
            VerticalSegmentKind::ConstantGradient => (StepValue::Null, "CONSTANTGRADIENT"),
            VerticalSegmentKind::CircularArc { radius_m } => {
                if !radius_m.is_finite() || radius_m == 0.0 {
                    return Err(SchemaError::InvalidAttribute {
                        entity_id: 0,
                        entity_type: "IFCALIGNMENTVERTICALSEGMENT".to_owned(),
                        attr_index: 7,
                        detail: "CircularArc radius_m must be finite and non-zero",
                    });
                }
                (StepValue::Real(radius_m), "CIRCULARARC")
            }
            VerticalSegmentKind::ParabolicArc { k_m } => {
                if !k_m.is_finite() {
                    return Err(SchemaError::InvalidAttribute {
                        entity_id: 0,
                        entity_type: "IFCALIGNMENTVERTICALSEGMENT".to_owned(),
                        attr_index: 7,
                        detail: "ParabolicArc k_m must be finite",
                    });
                }
                (StepValue::Real(k_m), "PARABOLICARC")
            }
        };

        let param_id = builder.add_entity(
            "IFCALIGNMENTVERTICALSEGMENT",
            vec![
                StepValue::Null,
                StepValue::Null,
                StepValue::Real(seg.start_dist_along_m),
                StepValue::Real(seg.horizontal_length_m),
                StepValue::Real(seg.start_height_m),
                StepValue::Real(seg.start_gradient),
                StepValue::Real(seg.end_gradient),
                radius_val,
                StepValue::Enum(predefined.to_owned()),
            ],
        )?;

        let seg_guid = builder.next_guid_val("IFCALIGNMENTSEGMENT");
        let seg_id = builder.add_entity(
            "IFCALIGNMENTSEGMENT",
            vec![
                seg_guid,
                StepValue::Null,
                StepValue::String(format!("VSeg-{}", idx + 1)),
                StepValue::Null,
                StepValue::Null,
                StepValue::Null,
                StepValue::Null,
                StepValue::EntityRef(param_id),
            ],
        )?;
        seg_refs.push(StepValue::EntityRef(seg_id));
    }

    if !seg_refs.is_empty() {
        let nest_seg_guid = builder.next_guid_val("IFCRELNESTS");
        builder.add_entity(
            "IFCRELNESTS",
            vec![
                nest_seg_guid,
                StepValue::Null,
                StepValue::Null,
                StepValue::Null,
                StepValue::EntityRef(vert_id),
                StepValue::List(seg_refs),
            ],
        )?;
    }

    builder.to_step_string()
}

fn validate_vertical_segment(seg: &VerticalSegment, idx: usize) -> Result<(), SchemaError> {
    if !seg.start_dist_along_m.is_finite()
        || !seg.horizontal_length_m.is_finite()
        || seg.horizontal_length_m < 0.0
        || !seg.start_height_m.is_finite()
        || !seg.start_gradient.is_finite()
        || !seg.end_gradient.is_finite()
    {
        return Err(SchemaError::InvalidAttribute {
            entity_id: 0,
            entity_type: "IFCALIGNMENTVERTICALSEGMENT".to_owned(),
            attr_index: idx,
            detail: "vertical segment numeric parameters must be finite with non-negative length",
        });
    }
    Ok(())
}

fn collect_alignment_nesting<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    align_tid: Option<u32>,
    horiz_tid: Option<u32>,
    vert_tid: Option<u32>,
) -> Result<HashMap<u64, Vec<u64>>, SchemaError> {
    let index = reader.index;
    let mut rel_slots = collect_slots_of_type(index, "IFCRELNESTS");
    rel_slots.extend(collect_slots_of_type(index, "IFCRELAGGREGATES"));
    rel_slots.sort_unstable();

    let mut map: HashMap<u64, Vec<u64>> = HashMap::new();
    for slot in rel_slots {
        let span = span_at(index, slot)?;
        let rec = reader.read_simple_span(span)?;
        let parent_id = req_entity_ref(&rec, 4)?;
        let Some(parent_span) = index.get(parent_id) else {
            continue;
        };
        let ptid = Some(parent_span.type_id);
        if ptid != align_tid && ptid != horiz_tid && ptid != vert_tid {
            continue;
        }
        let children = req_entity_ref_slice(&rec, 5)?;
        map.entry(parent_id).or_default().extend(children);
    }
    Ok(map)
}

fn register_product_rep_curves<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    prod_rec: &EntityRecord,
    align_idx: usize,
    curve_to_alignment: &mut HashMap<u64, usize>,
) -> Result<(), SchemaError> {
    let Some(pds_id) = opt_entity_ref(prod_rec, 6)? else {
        return Ok(());
    };
    let pds_rec = reader.read_simple(prod_rec.id, pds_id)?;
    if !matches!(
        pds_rec.type_name.as_str(),
        "IFCPRODUCTDEFINITIONSHAPE" | "IFCPRODUCTREPRESENTATION"
    ) {
        return Ok(());
    }
    for rep_id in req_entity_ref_slice(&pds_rec, 2)? {
        let rep_rec = reader.read_simple(pds_rec.id, rep_id)?;
        if !rep_rec.type_name.ends_with("REPRESENTATION") {
            continue;
        }
        for item_id in req_entity_ref_slice(&rep_rec, 3)? {
            register_curve_chain(reader, rep_rec.id, item_id, align_idx, curve_to_alignment)?;
        }
    }
    Ok(())
}

fn register_curve_chain<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    start_curve_id: u64,
    align_idx: usize,
    curve_to_alignment: &mut HashMap<u64, usize>,
) -> Result<(), SchemaError> {
    let mut cur_id = start_curve_id;
    let mut src = source_id;
    for _ in 0..16 {
        curve_to_alignment.insert(cur_id, align_idx);
        let rec = reader.read_simple(src, cur_id)?;
        let next_id = match rec.type_name.as_str() {
            "IFCGRADIENTCURVE" | "IFCSEGMENTEDREFERENCECURVE" => opt_entity_ref(&rec, 2)?,
            "IFCOFFSETCURVEBYDISTANCES" => opt_entity_ref(&rec, 0)?,
            _ => None,
        };
        let Some(next) = next_id else {
            break;
        };
        if curve_to_alignment.contains_key(&next) {
            break;
        }
        src = rec.id;
        cur_id = next;
    }
    Ok(())
}

fn decode_alignment_segment<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    seg_rec: &EntityRecord,
    units: UnitContext,
    cum_horiz_s: &mut f64,
    horizontal: &mut Vec<HorizontalSegment>,
    vertical: &mut Vec<VerticalSegment>,
) -> Result<(), SchemaError> {
    if seg_rec.type_name != "IFCALIGNMENTSEGMENT" {
        return Ok(());
    }
    let design_id = req_entity_ref(seg_rec, 7)?;
    let design_rec = reader.read_simple(seg_rec.id, design_id)?;
    match design_rec.type_name.as_str() {
        "IFCALIGNMENTHORIZONTALSEGMENT" => {
            let hseg = decode_horizontal_segment(reader, &design_rec, units, *cum_horiz_s)?;
            *cum_horiz_s += hseg.segment_length_m;
            horizontal.push(hseg);
        }
        "IFCALIGNMENTVERTICALSEGMENT" => {
            vertical.push(decode_vertical_segment(&design_rec, units)?);
        }
        "IFCALIGNMENTCANTSEGMENT" => {}
        _ => {
            return Err(SchemaError::InvalidAttribute {
                entity_id: design_rec.id,
                entity_type: design_rec.type_name,
                attr_index: 0,
                detail: "unsupported IfcAlignmentParameterSegment subtype",
            });
        }
    }
    Ok(())
}

fn decode_horizontal_segment<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    units: UnitContext,
    start_dist_along_m: f64,
) -> Result<HorizontalSegment, SchemaError> {
    let pt_id = req_entity_ref(rec, 2)?;
    let pt_rec = reader.read_simple(rec.id, pt_id)?;
    if pt_rec.type_name != "IFCCARTESIANPOINT" {
        return Err(SchemaError::InvalidAttribute {
            entity_id: pt_rec.id,
            entity_type: pt_rec.type_name,
            attr_index: 0,
            detail: "StartPoint must reference an IfcCartesianPoint",
        });
    }
    let coords = req_list(&pt_rec, 0)?;
    let ([x_val, y_val] | [x_val, y_val, _]) = coords else {
        return Err(SchemaError::InvalidAttribute {
            entity_id: pt_rec.id,
            entity_type: pt_rec.type_name,
            attr_index: 0,
            detail: "IfcCartesianPoint Coordinates must have 2 or 3 elements",
        });
    };
    let x = value_as_real(x_val, pt_rec.id, &pt_rec.type_name, 0)? * units.length_to_meters;
    let y = value_as_real(y_val, pt_rec.id, &pt_rec.type_name, 0)? * units.length_to_meters;

    let start_direction_rad = req_real(rec, 3)? * units.angle_to_radians;
    let start_radius_m = req_real(rec, 4)? * units.length_to_meters;
    let end_radius_m = req_real(rec, 5)? * units.length_to_meters;
    let segment_length_m = req_real(rec, 6)? * units.length_to_meters;
    if segment_length_m < 0.0 {
        return Err(SchemaError::InvalidAttribute {
            entity_id: rec.id,
            entity_type: rec.type_name.clone(),
            attr_index: 6,
            detail: "SegmentLength must be non-negative",
        });
    }

    let predefined = req_enum(rec, 8)?;
    let kind = match predefined {
        "LINE" => HorizontalSegmentKind::Line,
        "CIRCULARARC" => {
            let radius_m = if start_radius_m != 0.0 {
                start_radius_m
            } else {
                end_radius_m
            };
            if radius_m == 0.0 {
                return Err(SchemaError::InvalidAttribute {
                    entity_id: rec.id,
                    entity_type: rec.type_name.clone(),
                    attr_index: 4,
                    detail: "CIRCULARARC requires non-zero RadiusOfCurvature",
                });
            }
            HorizontalSegmentKind::CircularArc { radius_m }
        }
        "CLOTHOID" => HorizontalSegmentKind::Clothoid {
            start_radius_m,
            end_radius_m,
        },
        _ => {
            return Err(SchemaError::InvalidAttribute {
                entity_id: rec.id,
                entity_type: rec.type_name.clone(),
                attr_index: 8,
                detail: "unsupported IfcAlignmentHorizontalSegment PredefinedType",
            });
        }
    };

    Ok(HorizontalSegment {
        start_dist_along_m,
        start_point_m: [x, y],
        start_direction_rad,
        segment_length_m,
        kind,
    })
}

fn decode_vertical_segment(
    rec: &EntityRecord,
    units: UnitContext,
) -> Result<VerticalSegment, SchemaError> {
    let start_dist_along_m = req_real(rec, 2)? * units.length_to_meters;
    let horizontal_length_m = req_real(rec, 3)? * units.length_to_meters;
    if horizontal_length_m < 0.0 {
        return Err(SchemaError::InvalidAttribute {
            entity_id: rec.id,
            entity_type: rec.type_name.clone(),
            attr_index: 3,
            detail: "HorizontalLength must be non-negative",
        });
    }
    let start_height_m = req_real(rec, 4)? * units.length_to_meters;
    let start_gradient = req_real(rec, 5)?;
    let end_gradient = req_real(rec, 6)?;
    let opt_radius_m = opt_real(rec, 7)?.map(|r| r * units.length_to_meters);
    let predefined = req_enum(rec, 8)?;

    let kind = match predefined {
        "CONSTANTGRADIENT" => VerticalSegmentKind::ConstantGradient,
        "CIRCULARARC" => {
            let raw_r = match opt_radius_m {
                Some(r) if r != 0.0 => r,
                _ => {
                    let sin_diff = end_gradient.atan().sin() - start_gradient.atan().sin();
                    if sin_diff.abs() <= 1e-15 {
                        return Err(SchemaError::InvalidAttribute {
                            entity_id: rec.id,
                            entity_type: rec.type_name.clone(),
                            attr_index: 7,
                            detail: "CIRCULARARC vertical segment requires non-zero RadiusOfCurvature",
                        });
                    }
                    horizontal_length_m / sin_diff
                }
            };
            let radius_m = signed_vertical_radius(raw_r, start_gradient, end_gradient);
            VerticalSegmentKind::CircularArc { radius_m }
        }
        "PARABOLICARC" => {
            let k_m = match opt_radius_m {
                Some(r) if r != 0.0 => r,
                _ => {
                    let dg = end_gradient - start_gradient;
                    if dg.abs() <= 1e-15 {
                        0.0
                    } else {
                        horizontal_length_m / dg
                    }
                }
            };
            VerticalSegmentKind::ParabolicArc { k_m }
        }
        _ => {
            return Err(SchemaError::InvalidAttribute {
                entity_id: rec.id,
                entity_type: rec.type_name.clone(),
                attr_index: 8,
                detail: "unsupported IfcAlignmentVerticalSegment PredefinedType",
            });
        }
    };

    Ok(VerticalSegment {
        start_dist_along_m,
        horizontal_length_m,
        start_height_m,
        start_gradient,
        end_gradient,
        kind,
    })
}

fn radius_to_curvature(radius_m: f64) -> Option<f64> {
    if !radius_m.is_finite() {
        return None;
    }
    if radius_m == 0.0 {
        Some(0.0)
    } else {
        Some(1.0 / radius_m)
    }
}

fn signed_vertical_radius(radius_m: f64, g0: f64, g1: f64) -> f64 {
    if g1 > g0 {
        radius_m.abs()
    } else if g1 < g0 {
        -radius_m.abs()
    } else {
        radius_m
    }
}

fn find_segment_by_range<T>(
    segments: &[T],
    station_m: f64,
    range: impl Fn(&T) -> (f64, f64),
) -> Option<&T> {
    for seg in segments {
        let (s0, len) = range(seg);
        if station_m >= s0 && station_m <= s0 + len {
            return Some(seg);
        }
    }
    for seg in segments {
        let (s0, len) = range(seg);
        if station_m >= s0 - STATION_EPS && station_m <= s0 + len + STATION_EPS {
            return Some(seg);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use ifcr_step::{ScanLimits, index_bytes};

    use super::{
        Alignment3D, HorizontalSegment, HorizontalSegmentKind, VerticalSegment,
        VerticalSegmentKind, export_vertical_segments_step, extract_alignments,
    };

    #[test]
    fn evaluates_horizontal_line_circular_clothoid_and_vertical_profiles()
    -> Result<(), Box<dyn std::error::Error>> {
        // Horizontal:
        // 1) Line: 100 m along +X from (0, 0). Ends at (100, 0), tangent 0.
        // 2) CircularArc: R = +50 m (left turn), L = 25 * pi (quarter circle).
        //    Ends at (150, 50), tangent pi/2.
        // 3) Clothoid: start R = 0 (inf), end R = +100 m, L = 40 m.
        let arc_len = 50.0 * FRAC_PI_2;
        let alignment = Alignment3D {
            alignment_id: 1,
            name: Some("TestAlign".to_owned()),
            horizontal: vec![
                HorizontalSegment {
                    start_dist_along_m: 0.0,
                    start_point_m: [0.0, 0.0],
                    start_direction_rad: 0.0,
                    segment_length_m: 100.0,
                    kind: HorizontalSegmentKind::Line,
                },
                HorizontalSegment {
                    start_dist_along_m: 100.0,
                    start_point_m: [100.0, 0.0],
                    start_direction_rad: 0.0,
                    segment_length_m: arc_len,
                    kind: HorizontalSegmentKind::CircularArc { radius_m: 50.0 },
                },
                HorizontalSegment {
                    start_dist_along_m: 100.0 + arc_len,
                    start_point_m: [150.0, 50.0],
                    start_direction_rad: FRAC_PI_2,
                    segment_length_m: 40.0,
                    kind: HorizontalSegmentKind::Clothoid {
                        start_radius_m: 0.0,
                        end_radius_m: 100.0,
                    },
                },
            ],
            vertical: vec![
                VerticalSegment {
                    start_dist_along_m: 0.0,
                    horizontal_length_m: 100.0,
                    start_height_m: 10.0,
                    start_gradient: 0.02,
                    end_gradient: 0.02,
                    kind: VerticalSegmentKind::ConstantGradient,
                },
                VerticalSegment {
                    start_dist_along_m: 100.0,
                    horizontal_length_m: 100.0,
                    start_height_m: 12.0,
                    start_gradient: 0.02,
                    end_gradient: -0.02,
                    kind: VerticalSegmentKind::ParabolicArc { k_m: -2500.0 },
                },
            ],
        };

        let s50 = alignment.evaluate_at_station(50.0).ok_or("station 50")?;
        assert!((s50.x - 50.0).abs() < 1e-12);
        assert!(s50.y.abs() < 1e-12);
        assert!((s50.z - 11.0).abs() < 1e-12);
        assert!(s50.tangent_xy.abs() < 1e-12);
        assert!((s50.grade - 0.02).abs() < 1e-12);

        let s_arc_end = alignment
            .evaluate_at_station(100.0 + arc_len)
            .ok_or("arc end")?;
        assert!((s_arc_end.x - 150.0).abs() < 1e-10);
        assert!((s_arc_end.y - 50.0).abs() < 1e-10);
        assert!((s_arc_end.tangent_xy - FRAC_PI_2).abs() < 1e-12);

        // Peak of symmetric crest parabola at u = 50 -> z = 12 + 0.02*50 + (-0.04/200)*2500 = 12.5 m, grade = 0.
        let s_peak = alignment.evaluate_at_station(150.0).ok_or("peak")?;
        assert!((s_peak.z - 12.5).abs() < 1e-12);
        assert!(s_peak.grade.abs() < 1e-12);

        // Clothoid midpoint at u = 20: tangent = pi/2 + 0.5 * (1/100 / 40) * 400 = pi/2 + 0.05 rad.
        let s_cloth = alignment
            .evaluate_at_station(100.0 + arc_len + 20.0)
            .ok_or("clothoid mid")?;
        assert!((s_cloth.tangent_xy - (FRAC_PI_2 + 0.05)).abs() < 1e-12);
        assert!(s_cloth.x < 150.0);
        assert!(s_cloth.y > 69.9 && s_cloth.y < 70.05);

        assert_eq!(alignment.evaluate_at_station(-1.0), None);
        assert_eq!(alignment.evaluate_at_station(300.0), None);

        Ok(())
    }

    #[test]
    fn roundtrips_vertical_profile_with_sub_micrometer_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1) CONSTANTGRADIENT: s = 0..100, z0 = 50.0, g = +0.02 -> ends at z = 52.0.
        // 2) PARABOLICARC (crest): s = 100..200, z0 = 52.0, g0 = +0.02, g1 = -0.02, K = -2500.
        //    Ends at z = 52.0.
        // 3) CIRCULARARC (sag): s = 200..(200 + L_circ), z0 = 52.0, g0 = -0.02, g1 = +0.04, R = 1000.
        let g0_c: f64 = -0.02;
        let g1_c: f64 = 0.04;
        let r_c: f64 = 1000.0;
        let theta0 = g0_c.atan();
        let theta1 = g1_c.atan();
        let len_c = r_c * (theta1.sin() - theta0.sin());

        let segments = vec![
            VerticalSegment {
                start_dist_along_m: 0.0,
                horizontal_length_m: 100.0,
                start_height_m: 50.0,
                start_gradient: 0.02,
                end_gradient: 0.02,
                kind: VerticalSegmentKind::ConstantGradient,
            },
            VerticalSegment {
                start_dist_along_m: 100.0,
                horizontal_length_m: 100.0,
                start_height_m: 52.0,
                start_gradient: 0.02,
                end_gradient: -0.02,
                kind: VerticalSegmentKind::ParabolicArc { k_m: -2500.0 },
            },
            VerticalSegment {
                start_dist_along_m: 200.0,
                horizontal_length_m: len_c,
                start_height_m: 52.0,
                start_gradient: g0_c,
                end_gradient: g1_c,
                kind: VerticalSegmentKind::CircularArc { radius_m: r_c },
            },
        ];

        let expected = Alignment3D {
            alignment_id: 0,
            name: Some("HighwayV".to_owned()),
            horizontal: Vec::new(),
            vertical: segments.clone(),
        };

        let step = export_vertical_segments_step("HighwayV", &segments)?;
        let index = index_bytes(step.as_bytes(), &ScanLimits::default())?;
        let decoded = extract_alignments(step.as_bytes(), &index)?;
        assert_eq!(decoded.len(), 1);
        let roundtrip = &decoded[0];
        assert_eq!(roundtrip.name.as_deref(), Some("HighwayV"));
        assert_eq!(roundtrip.vertical.len(), 3);

        let sample_stations = [
            0.0,
            37.5,
            100.0,
            125.0,
            150.0,
            175.0,
            200.0,
            200.0 + 0.25 * len_c,
            200.0 + 0.5 * len_c,
            200.0 + len_c,
        ];
        for station in sample_stations {
            let z_exp = expected.evaluate_vertical_z(station).ok_or("expected z")?;
            let z_act = roundtrip
                .evaluate_vertical_z(station)
                .ok_or("roundtrip z")?;
            assert!(
                (z_exp - z_act).abs() < 1e-6,
                "station {station}: expected {z_exp}, got {z_act}"
            );
        }

        // Check exact circular arc endpoint against analytical circle equation.
        let z_circ_end = roundtrip
            .evaluate_vertical_z(200.0 + len_c)
            .ok_or("circ end")?;
        let z_exact = 52.0 + r_c * (theta0.cos() - theta1.cos());
        assert!((z_circ_end - z_exact).abs() < 1e-12);

        Ok(())
    }

    #[test]
    fn decodes_full_horizontal_and_vertical_ifc4x3_hierarchy()
    -> Result<(), Box<dyn std::error::Error>> {
        let step = concat!(
            "ISO-10303-21;\n",
            "HEADER;\n",
            "FILE_DESCRIPTION(('ViewDefinition [ReferenceView]'),'2;1');\n",
            "FILE_NAME('a.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n",
            "FILE_SCHEMA(('IFC4X3_ADD2'));\n",
            "ENDSEC;\n",
            "DATA;\n",
            "#1 = IFCPROJECT('0000000000000000000001', $, 'P', $, $, $, $, $, #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3, #4));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n",
            "#4 = IFCSIUNIT(*, .PLANEANGLEUNIT., $, .RADIAN.);\n",
            "#10 = IFCALIGNMENT('0000000000000000000010', $, 'MainRoad', $, $, $, $, .USERDEFINED.);\n",
            "#11 = IFCALIGNMENTHORIZONTAL('0000000000000000000011', $, 'Horiz', $, $, $, $);\n",
            "#12 = IFCALIGNMENTVERTICAL('0000000000000000000012', $, 'Vert', $, $, $, $);\n",
            "#13 = IFCRELNESTS('0000000000000000000013', $, $, $, #10, (#11, #12));\n",
            "#20 = IFCCARTESIANPOINT((100.0, 200.0));\n",
            "#21 = IFCALIGNMENTHORIZONTALSEGMENT($, $, #20, 0.0, 0.0, 0.0, 50.0, $, .LINE.);\n",
            "#22 = IFCALIGNMENTSEGMENT('0000000000000000000022', $, 'H1', $, $, $, $, #21);\n",
            "#23 = IFCCARTESIANPOINT((150.0, 200.0));\n",
            "#24 = IFCALIGNMENTHORIZONTALSEGMENT($, $, #23, 0.0, -50.0, -50.0, 50.0, $, .CIRCULARARC.);\n",
            "#25 = IFCALIGNMENTSEGMENT('0000000000000000000025', $, 'H2', $, $, $, $, #24);\n",
            "#26 = IFCRELNESTS('0000000000000000000026', $, $, $, #11, (#22, #25));\n",
            "#30 = IFCALIGNMENTVERTICALSEGMENT($, $, 0.0, 100.0, 5.0, 0.01, 0.01, $, .CONSTANTGRADIENT.);\n",
            "#31 = IFCALIGNMENTSEGMENT('0000000000000000000031', $, 'V1', $, $, $, $, #30);\n",
            "#32 = IFCRELNESTS('0000000000000000000032', $, $, $, #12, (#31));\n",
            "ENDSEC;\n",
            "END-ISO-10303-21;\n",
        )
        .as_bytes();

        let index = index_bytes(step, &ScanLimits::default())?;
        let alignments = extract_alignments(step, &index)?;
        assert_eq!(alignments.len(), 1);

        let a = &alignments[0];
        assert_eq!(a.alignment_id, 10);
        assert_eq!(a.name.as_deref(), Some("MainRoad"));
        assert_eq!(a.horizontal.len(), 2);
        assert_eq!(a.vertical.len(), 1);

        let s0 = a.evaluate_at_station(25.0).ok_or("s25")?;
        assert!((s0.x - 125.0).abs() < 1e-12);
        assert!((s0.y - 200.0).abs() < 1e-12);
        assert!((s0.z - 5.25).abs() < 1e-12);

        assert!((a.horizontal[1].evaluate_at_offset(0.0).ok_or("h1")?.0 - 150.0).abs() < 1e-12);
        let s_curve = a.evaluate_at_station(50.0 + 25.0).ok_or("s75")?;
        assert!(s_curve.y < 200.0);
        assert!((s_curve.tangent_xy - (-0.5)).abs() < 1e-12);

        Ok(())
    }
}
