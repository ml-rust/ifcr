use std::io::{Read, Seek};

use ifcr_step::{EntityRecord, StepValue};

use crate::error::GeomError;
use crate::step_io::{
    DIR_EPS, EntityReader, add3, cross3, dist3, dot3, invalid_geom, normalize3,
    read_axis2_placement_3d, read_cartesian_point, read_direction, read_point_list_3d_m, req_bool,
    req_entity_ref, req_entity_ref_list, req_list, req_real, scale3, sub3, value_as_i64,
    value_as_real,
};

const MAX_CURVE_DEPTH: usize = 32;

#[derive(Debug, Clone, Copy)]
pub(crate) struct CurveSegment3D {
    pub(crate) p0: [f64; 3],
    pub(crate) p1: [f64; 3],
    pub(crate) u0: f64,
    pub(crate) u1: f64,
}

pub(crate) fn read_curve_segments_3d<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    curve_id: u64,
    length_to_meters: f64,
    angle_to_radians: f64,
    circle_segments: usize,
    max_points: usize,
) -> Result<(Vec<CurveSegment3D>, f64), GeomError> {
    read_curve_segments_3d_depth(
        reader,
        source_id,
        curve_id,
        length_to_meters,
        angle_to_radians,
        circle_segments,
        max_points,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn read_curve_segments_3d_depth<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    curve_id: u64,
    length_to_meters: f64,
    angle_to_radians: f64,
    circle_segments: usize,
    max_points: usize,
    depth: usize,
) -> Result<(Vec<CurveSegment3D>, f64), GeomError> {
    if depth >= MAX_CURVE_DEPTH {
        return Err(GeomError::LimitExceeded {
            kind: "curve_depth",
            actual: (depth + 1) as u64,
            limit: MAX_CURVE_DEPTH as u64,
        });
    }

    let rec = reader.read_simple(source_id, curve_id)?;
    match rec.type_name.as_str() {
        "IFCPOLYLINE" => read_polyline_segments(reader, &rec, length_to_meters, max_points),
        "IFCINDEXEDPOLYCURVE" => read_indexed_polycurve_segments(
            reader,
            &rec,
            length_to_meters,
            circle_segments,
            max_points,
        ),
        "IFCCIRCLE" => {
            let (center, ux, uy, radius) = read_circle_params(reader, &rec, length_to_meters)?;
            let steps = circle_segments.max(3);
            if steps > max_points {
                return Err(GeomError::LimitExceeded {
                    kind: "max_vertices_per_mesh",
                    actual: steps as u64,
                    limit: max_points as u64,
                });
            }
            let tau = std::f64::consts::TAU;
            let mut out = Vec::with_capacity(steps);
            append_circle_arc_segments(
                center, ux, uy, radius, 0.0, tau, 0.0, tau, steps, None, None, &mut out,
            );
            Ok((out, tau))
        }
        "IFCLINE" => {
            let (origin, vel) = read_line_params(reader, &rec, length_to_meters)?;
            Ok((
                vec![CurveSegment3D {
                    p0: origin,
                    p1: add3(origin, vel),
                    u0: 0.0,
                    u1: 1.0,
                }],
                1.0,
            ))
        }
        "IFCTRIMMEDCURVE" => read_trimmed_curve_segments(
            reader,
            &rec,
            length_to_meters,
            angle_to_radians,
            circle_segments,
            max_points,
            depth,
        ),
        "IFCCOMPOSITECURVE" => read_composite_curve_segments(
            reader,
            &rec,
            length_to_meters,
            angle_to_radians,
            circle_segments,
            max_points,
            depth,
        ),
        "IFCCOMPOSITECURVESEGMENT" => read_composite_segment(
            reader,
            &rec,
            length_to_meters,
            angle_to_radians,
            circle_segments,
            max_points,
            depth,
        ),
        _ => Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "unsupported curve type (expected IfcPolyline, IfcIndexedPolyCurve, IfcCircle, IfcLine, IfcTrimmedCurve, or IfcCompositeCurve)",
        )),
    }
}

fn read_polyline_segments<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    max_points: usize,
) -> Result<(Vec<CurveSegment3D>, f64), GeomError> {
    let pt_ids = req_entity_ref_list(rec, 0)?;
    if pt_ids.len() < 2 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcPolyline must contain at least 2 points",
        ));
    }
    if pt_ids.len() > max_points {
        return Err(GeomError::LimitExceeded {
            kind: "max_vertices_per_mesh",
            actual: pt_ids.len() as u64,
            limit: max_points as u64,
        });
    }
    let mut pt_iter = pt_ids.into_iter();
    let Some(first_id) = pt_iter.next() else {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcPolyline must contain at least 2 points",
        ));
    };
    let mut prev = scale3(
        read_cartesian_point(reader, rec.id, first_id)?,
        length_to_meters,
    );
    let mut segs = Vec::with_capacity(pt_iter.len());
    for (i, pt_id) in pt_iter.enumerate() {
        let cur = scale3(
            read_cartesian_point(reader, rec.id, pt_id)?,
            length_to_meters,
        );
        segs.push(CurveSegment3D {
            p0: prev,
            p1: cur,
            u0: i as f64,
            u1: (i + 1) as f64,
        });
        prev = cur;
    }
    let max_param = segs.len() as f64;
    Ok((segs, max_param))
}

fn read_indexed_polycurve_segments<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    circle_segments: usize,
    max_points: usize,
) -> Result<(Vec<CurveSegment3D>, f64), GeomError> {
    let pts_id = req_entity_ref(rec, 0)?;
    let base_pts = read_point_list_3d_m(reader, rec.id, pts_id, length_to_meters, max_points)?;
    if base_pts.len() < 2 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcIndexedPolyCurve Points must contain at least 2 points",
        ));
    }

    let Some(segs_val) = rec.args.get(1) else {
        return Ok(polyline_segments_from_pts(&base_pts));
    };
    if matches!(segs_val, StepValue::Null) {
        return Ok(polyline_segments_from_pts(&base_pts));
    }
    let StepValue::List(segs) = segs_val else {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcIndexedPolyCurve Segments must be a list",
        ));
    };
    if segs.is_empty() {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcIndexedPolyCurve Segments must not be empty when specified",
        ));
    }

    let mut out = Vec::new();
    let mut u_cursor = 0.0_f64;

    for seg in segs {
        let StepValue::Typed { type_name, value } = seg else {
            return Err(invalid_geom(
                rec.id,
                &rec.type_name,
                "expected typed segment index in IfcIndexedPolyCurve",
            ));
        };
        let StepValue::List(idx_list) = &**value else {
            return Err(invalid_geom(
                rec.id,
                &rec.type_name,
                "segment index must wrap an integer list",
            ));
        };
        match type_name.as_str() {
            "IFCLINEINDEX" => {
                if idx_list.len() < 2 {
                    return Err(invalid_geom(
                        rec.id,
                        &rec.type_name,
                        "IfcLineIndex must contain at least 2 point indices",
                    ));
                }
                let mut prev_pt = lookup_1based(
                    &base_pts,
                    value_as_i64(&idx_list[0], rec.id, &rec.type_name)?,
                    rec.id,
                )?;
                for idx_val in &idx_list[1..] {
                    let cur_pt = lookup_1based(
                        &base_pts,
                        value_as_i64(idx_val, rec.id, &rec.type_name)?,
                        rec.id,
                    )?;
                    out.push(CurveSegment3D {
                        p0: prev_pt,
                        p1: cur_pt,
                        u0: u_cursor,
                        u1: u_cursor + 1.0,
                    });
                    u_cursor += 1.0;
                    prev_pt = cur_pt;
                }
            }
            "IFCARCINDEX" => {
                if idx_list.len() != 3 {
                    return Err(invalid_geom(
                        rec.id,
                        &rec.type_name,
                        "IfcArcIndex must contain exactly 3 point indices",
                    ));
                }
                let pa = lookup_1based(
                    &base_pts,
                    value_as_i64(&idx_list[0], rec.id, &rec.type_name)?,
                    rec.id,
                )?;
                let pm = lookup_1based(
                    &base_pts,
                    value_as_i64(&idx_list[1], rec.id, &rec.type_name)?,
                    rec.id,
                )?;
                let pb = lookup_1based(
                    &base_pts,
                    value_as_i64(&idx_list[2], rec.id, &rec.type_name)?,
                    rec.id,
                )?;
                append_arc_segments(pa, pm, pb, u_cursor, circle_segments, &mut out);
                u_cursor += 1.0;
            }
            _ => {
                return Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "unsupported segment type in IfcIndexedPolyCurve",
                ));
            }
        }
    }
    Ok((out, u_cursor))
}

#[derive(Debug, Clone, Copy)]
struct TrimSelection {
    point: Option<[f64; 3]>,
    param: Option<f64>,
}

fn parse_trim_selection<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    attr_idx: usize,
    length_to_meters: f64,
) -> Result<TrimSelection, GeomError> {
    let items = req_list(rec, attr_idx)?;
    if items.is_empty() || items.len() > 2 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcTrimmedCurve trim list must have 1 or 2 entries",
        ));
    }
    let mut point = None;
    let mut param = None;
    for item in items {
        match item {
            StepValue::EntityRef(pt_id) => {
                let p = read_cartesian_point(reader, rec.id, *pt_id)?;
                point = Some(scale3(p, length_to_meters));
            }
            StepValue::Typed { type_name, value } if type_name == "IFCPARAMETERVALUE" => {
                param = Some(value_as_real(value, rec.id, &rec.type_name)?);
            }
            StepValue::Real(_) | StepValue::Integer(_) => {
                param = Some(value_as_real(item, rec.id, &rec.type_name)?);
            }
            _ => {
                return Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "expected IfcCartesianPoint or IfcParameterValue in trim list",
                ));
            }
        }
    }
    if point.is_none() && param.is_none() {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "trim selection must contain a point or parameter",
        ));
    }
    Ok(TrimSelection { point, param })
}

type CircleParams = ([f64; 3], [f64; 3], [f64; 3], f64);

fn read_circle_params<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
) -> Result<CircleParams, GeomError> {
    let pos_id = req_entity_ref(rec, 0)?;
    let radius = req_real(rec, 1)? * length_to_meters;
    if !radius.is_finite() || radius <= 0.0 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcCircle Radius must be finite and positive",
        ));
    }
    let mat = read_axis2_placement_3d(reader, rec.id, pos_id, length_to_meters)?;
    let center = [mat[12], mat[13], mat[14]];
    let ux = [mat[0], mat[1], mat[2]];
    let uy = [mat[4], mat[5], mat[6]];
    Ok((center, ux, uy, radius))
}

fn read_line_params<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
) -> Result<([f64; 3], [f64; 3]), GeomError> {
    let pnt_id = req_entity_ref(rec, 0)?;
    let vec_id = req_entity_ref(rec, 1)?;
    let origin = scale3(
        read_cartesian_point(reader, rec.id, pnt_id)?,
        length_to_meters,
    );
    let vec_rec = reader.read_simple(rec.id, vec_id)?;
    if vec_rec.type_name != "IFCVECTOR" {
        return Err(invalid_geom(
            vec_rec.id,
            &vec_rec.type_name,
            "IfcLine Dir must reference IfcVector",
        ));
    }
    let dir_id = req_entity_ref(&vec_rec, 0)?;
    let dir_unit = read_direction(reader, vec_rec.id, dir_id)?;
    let mag_m = req_real(&vec_rec, 1)? * length_to_meters;
    if !mag_m.is_finite() || mag_m <= 0.0 {
        return Err(invalid_geom(
            vec_rec.id,
            &vec_rec.type_name,
            "IfcVector Magnitude must be finite and positive",
        ));
    }
    Ok((origin, scale3(dir_unit, mag_m)))
}

#[allow(clippy::too_many_arguments)]
fn read_trimmed_curve_segments<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    angle_to_radians: f64,
    circle_segments: usize,
    max_points: usize,
    depth: usize,
) -> Result<(Vec<CurveSegment3D>, f64), GeomError> {
    let basis_id = req_entity_ref(rec, 0)?;
    let trim1 = parse_trim_selection(reader, rec, 1, length_to_meters)?;
    let trim2 = parse_trim_selection(reader, rec, 2, length_to_meters)?;
    let sense = req_bool(rec, 3)?;
    let master = match rec.args.get(4) {
        Some(StepValue::Enum(s)) => s.as_str(),
        _ => "UNSPECIFIED",
    };

    let basis_rec = reader.read_simple(rec.id, basis_id)?;
    match basis_rec.type_name.as_str() {
        "IFCCIRCLE" => {
            let (center, ux, uy, radius) =
                read_circle_params(reader, &basis_rec, length_to_meters)?;
            let resolve_angle = |sel: TrimSelection| -> Result<(f64, Option<[f64; 3]>), GeomError> {
                if let Some(pt) = prefer_cartesian_trim(sel, master) {
                    let d = sub3(pt, center);
                    let ang = dot3(d, uy).atan2(dot3(d, ux));
                    let exact = if (dist3(pt, center) - radius).abs() <= 1e-3 * radius.max(1.0) {
                        Some(pt)
                    } else {
                        None
                    };
                    return Ok((ang, exact));
                }
                if let Some(p) = sel.param {
                    return Ok((p * angle_to_radians, None));
                }
                Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "missing valid trim selection for IfcCircle",
                ))
            };
            let (a1, exact1) = resolve_angle(trim1)?;
            let (a2, exact2) = resolve_angle(trim2)?;

            let tau = std::f64::consts::TAU;
            let param_full_circle = match (trim1.param, trim2.param) {
                (Some(p1), Some(p2)) => ((p2 - p1) * angle_to_radians).abs() >= tau - 1e-6,
                _ => false,
            };
            let sweep = if param_full_circle {
                if sense { tau } else { -tau }
            } else if sense {
                let d = (a2 - a1).rem_euclid(tau);
                if d <= 1e-9 { tau } else { d }
            } else {
                let d = (a1 - a2).rem_euclid(tau);
                if d <= 1e-9 { -tau } else { -d }
            };

            let steps = ((circle_segments.max(3) as f64) * sweep.abs() / tau)
                .ceil()
                .max(2.0) as usize;
            if steps > max_points {
                return Err(GeomError::LimitExceeded {
                    kind: "max_vertices_per_mesh",
                    actual: steps as u64,
                    limit: max_points as u64,
                });
            }
            let mut out = Vec::with_capacity(steps);
            append_circle_arc_segments(
                center, ux, uy, radius, a1, sweep, 0.0, 1.0, steps, exact1, exact2, &mut out,
            );
            Ok((out, 1.0))
        }
        "IFCLINE" => {
            let (origin, vel) = read_line_params(reader, &basis_rec, length_to_meters)?;
            let vel2 = dot3(vel, vel).max(DIR_EPS);
            let resolve_line_pt =
                |sel: TrimSelection| -> Result<([f64; 3], Option<f64>), GeomError> {
                    if let Some(pt) = prefer_cartesian_trim(sel, master) {
                        let u = dot3(sub3(pt, origin), vel) / vel2;
                        return Ok((pt, Some(u)));
                    }
                    if let Some(u) = sel.param {
                        return Ok((add3(origin, scale3(vel, u)), Some(u)));
                    }
                    Err(invalid_geom(
                        rec.id,
                        &rec.type_name,
                        "missing valid trim selection for IfcLine",
                    ))
                };
            let (mut p1, u1) = resolve_line_pt(trim1)?;
            let (mut p2, u2) = resolve_line_pt(trim2)?;
            if !sense
                && let (Some(a), Some(b)) = (u1, u2)
                && a < b
            {
                std::mem::swap(&mut p1, &mut p2);
            }
            if dist3(p1, p2) <= 1e-12 {
                return Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "trimmed IfcLine has zero length",
                ));
            }
            Ok((
                vec![CurveSegment3D {
                    p0: p1,
                    p1: p2,
                    u0: 0.0,
                    u1: 1.0,
                }],
                1.0,
            ))
        }
        _ => {
            let (segs, max_u) = read_curve_segments_3d_depth(
                reader,
                rec.id,
                basis_id,
                length_to_meters,
                angle_to_radians,
                circle_segments,
                max_points,
                depth + 1,
            )?;
            let resolve_u = |sel: TrimSelection| -> Result<f64, GeomError> {
                if let Some(pt) = prefer_cartesian_trim(sel, master) {
                    return Ok(project_point_onto_segments(&segs, pt));
                }
                if let Some(u) = sel.param {
                    return Ok(u.clamp(0.0, max_u));
                }
                Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "missing trim selection for basis curve",
                ))
            };
            let u1 = resolve_u(trim1)?;
            let u2 = resolve_u(trim2)?;
            let u_lo = u1.min(u2);
            let u_hi = u1.max(u2);
            let (mut pts, _) =
                trim_curve_segments(&segs, max_u, Some(u_lo), Some(u_hi), rec.id, &rec.type_name)?;
            if u1 > u2 || !sense {
                pts.reverse();
            }
            Ok(polyline_segments_from_pts(&pts))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn read_composite_curve_segments<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    angle_to_radians: f64,
    circle_segments: usize,
    max_points: usize,
    depth: usize,
) -> Result<(Vec<CurveSegment3D>, f64), GeomError> {
    let seg_ids = req_entity_ref_list(rec, 0)?;
    if seg_ids.is_empty() {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcCompositeCurve Segments must not be empty",
        ));
    }
    let mut out = Vec::new();
    let mut u_cursor = 0.0_f64;
    for seg_id in seg_ids {
        let seg_rec = reader.read_simple(rec.id, seg_id)?;
        let (sub_segs, _) = read_composite_segment(
            reader,
            &seg_rec,
            length_to_meters,
            angle_to_radians,
            circle_segments,
            max_points,
            depth + 1,
        )?;
        let count = sub_segs.len().max(1) as f64;
        for (i, s) in sub_segs.into_iter().enumerate() {
            let f0 = (i as f64) / count;
            let f1 = ((i + 1) as f64) / count;
            out.push(CurveSegment3D {
                p0: s.p0,
                p1: s.p1,
                u0: u_cursor + f0,
                u1: u_cursor + f1,
            });
            if out.len() > max_points {
                return Err(GeomError::LimitExceeded {
                    kind: "max_vertices_per_mesh",
                    actual: out.len() as u64,
                    limit: max_points as u64,
                });
            }
        }
        u_cursor += 1.0;
    }
    Ok((out, u_cursor))
}

#[allow(clippy::too_many_arguments)]
fn read_composite_segment<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    seg_rec: &EntityRecord,
    length_to_meters: f64,
    angle_to_radians: f64,
    circle_segments: usize,
    max_points: usize,
    depth: usize,
) -> Result<(Vec<CurveSegment3D>, f64), GeomError> {
    if seg_rec.type_name != "IFCCOMPOSITECURVESEGMENT" {
        return Err(invalid_geom(
            seg_rec.id,
            &seg_rec.type_name,
            "expected IfcCompositeCurveSegment",
        ));
    }
    let same_sense = req_bool(seg_rec, 1)?;
    let parent_id = req_entity_ref(seg_rec, 2)?;
    let (mut segs, max_u) = read_curve_segments_3d_depth(
        reader,
        seg_rec.id,
        parent_id,
        length_to_meters,
        angle_to_radians,
        circle_segments,
        max_points,
        depth + 1,
    )?;
    if !same_sense {
        segs.reverse();
        for s in &mut segs {
            std::mem::swap(&mut s.p0, &mut s.p1);
        }
    }
    Ok((segs, max_u))
}

#[allow(clippy::too_many_arguments)]
fn append_circle_arc_segments(
    center: [f64; 3],
    ux: [f64; 3],
    uy: [f64; 3],
    radius: f64,
    a0: f64,
    sweep: f64,
    u_base: f64,
    u_span: f64,
    steps: usize,
    exact_start: Option<[f64; 3]>,
    exact_end: Option<[f64; 3]>,
    out: &mut Vec<CurveSegment3D>,
) {
    let eval_pt = |theta: f64| -> [f64; 3] {
        add3(
            center,
            add3(
                scale3(ux, radius * theta.cos()),
                scale3(uy, radius * theta.sin()),
            ),
        )
    };
    let mut prev = exact_start.unwrap_or_else(|| eval_pt(a0));
    for s in 1..=steps {
        let frac = (s as f64) / (steps as f64);
        let prev_frac = ((s - 1) as f64) / (steps as f64);
        let p = if s == steps {
            exact_end.unwrap_or_else(|| eval_pt(a0 + sweep))
        } else {
            eval_pt(a0 + sweep * frac)
        };
        out.push(CurveSegment3D {
            p0: prev,
            p1: p,
            u0: u_base + prev_frac * u_span,
            u1: u_base + frac * u_span,
        });
        prev = p;
    }
}

fn project_point_onto_segments(segs: &[CurveSegment3D], target: [f64; 3]) -> f64 {
    let mut best_u = 0.0_f64;
    let mut best_d2 = f64::INFINITY;
    for seg in segs {
        let d = sub3(seg.p1, seg.p0);
        let len2 = dot3(d, d);
        let t = if len2 <= 1e-24 {
            0.0
        } else {
            (dot3(sub3(target, seg.p0), d) / len2).clamp(0.0, 1.0)
        };
        let proj = lerp3(seg.p0, seg.p1, t);
        let diff = sub3(proj, target);
        let d2 = dot3(diff, diff);
        if d2 < best_d2 {
            best_d2 = d2;
            best_u = seg.u0 + t * (seg.u1 - seg.u0);
        }
    }
    best_u
}

pub(crate) fn read_curve_points_2d<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    curve_id: u64,
    length_to_meters: f64,
    angle_to_radians: f64,
    circle_segments: usize,
    max_points: usize,
) -> Result<Vec<[f64; 2]>, GeomError> {
    let (segs, _) = read_curve_segments_3d(
        reader,
        source_id,
        curve_id,
        length_to_meters,
        angle_to_radians,
        circle_segments,
        max_points,
    )?;
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(segs.len() + 1);
    for seg in &segs {
        push_distinct_2d(&mut pts, [seg.p0[0], seg.p0[1]]);
        push_distinct_2d(&mut pts, [seg.p1[0], seg.p1[1]]);
    }
    Ok(pts)
}

pub(crate) fn trim_curve_segments(
    segments: &[CurveSegment3D],
    max_param: f64,
    start_param: Option<f64>,
    end_param: Option<f64>,
    entity_id: u64,
    entity_type: &str,
) -> Result<(Vec<[f64; 3]>, bool), GeomError> {
    let raw_start = start_param.unwrap_or(0.0);
    let raw_end = end_param.unwrap_or(max_param);
    if !raw_start.is_finite() || !raw_end.is_finite() {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "StartParam and EndParam must be finite",
        ));
    }
    if raw_start < -1e-9 || raw_end > max_param + 1e-9 || raw_end <= raw_start + 1e-12 {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "StartParam/EndParam out of directrix range or inverted",
        ));
    }
    let u_start = raw_start.max(0.0);
    let u_end = raw_end.min(max_param);
    let is_trimmed =
        start_param.is_some_and(|s| s > 1e-9) || end_param.is_some_and(|e| e < max_param - 1e-9);

    let mut pts: Vec<[f64; 3]> = Vec::with_capacity(segments.len() + 1);
    for seg in segments {
        let span = seg.u1 - seg.u0;
        if span <= 1e-15 || seg.u1 <= u_start + 1e-12 || seg.u0 >= u_end - 1e-12 {
            continue;
        }
        let a_u = seg.u0.max(u_start);
        let b_u = seg.u1.min(u_end);
        if b_u <= a_u + 1e-12 {
            continue;
        }
        let ta = ((a_u - seg.u0) / span).clamp(0.0, 1.0);
        let tb = ((b_u - seg.u0) / span).clamp(0.0, 1.0);
        let pa = lerp3(seg.p0, seg.p1, ta);
        let pb = lerp3(seg.p0, seg.p1, tb);
        push_distinct_3d(&mut pts, pa);
        push_distinct_3d(&mut pts, pb);
    }

    if pts.len() < 2 {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "trimmed directrix has fewer than 2 distinct points",
        ));
    }
    Ok((pts, is_trimmed))
}

fn polyline_segments_from_pts(pts: &[[f64; 3]]) -> (Vec<CurveSegment3D>, f64) {
    let mut segs = Vec::with_capacity(pts.len().saturating_sub(1));
    for (i, w) in pts.windows(2).enumerate() {
        segs.push(CurveSegment3D {
            p0: w[0],
            p1: w[1],
            u0: i as f64,
            u1: (i + 1) as f64,
        });
    }
    let max_param = segs.len() as f64;
    (segs, max_param)
}

fn lookup_1based(pts: &[[f64; 3]], raw: i64, entity_id: u64) -> Result<[f64; 3], GeomError> {
    if raw < 1 || (raw as usize) > pts.len() {
        return Err(GeomError::IndexOutOfBounds {
            entity_id,
            index: raw,
            len: pts.len(),
        });
    }
    Ok(pts[(raw - 1) as usize])
}

fn append_arc_segments(
    pa: [f64; 3],
    pm: [f64; 3],
    pb: [f64; 3],
    u_base: f64,
    circle_segments: usize,
    out: &mut Vec<CurveSegment3D>,
) {
    let v1 = sub3(pm, pa);
    let v2 = sub3(pb, pa);
    let Some(normal) = normalize3(cross3(v1, v2)) else {
        out.push(CurveSegment3D {
            p0: pa,
            p1: pm,
            u0: u_base,
            u1: u_base + 0.5,
        });
        out.push(CurveSegment3D {
            p0: pm,
            p1: pb,
            u0: u_base + 0.5,
            u1: u_base + 1.0,
        });
        return;
    };

    let Some(u_axis) = normalize3(v1) else {
        out.push(CurveSegment3D {
            p0: pa,
            p1: pb,
            u0: u_base,
            u1: u_base + 1.0,
        });
        return;
    };
    let v_axis = cross3(normal, u_axis);

    let mx = dot3(v1, u_axis);
    let my = dot3(v1, v_axis);
    let bx = dot3(v2, u_axis);
    let by = dot3(v2, v_axis);
    let det = 4.0 * (mx * by - my * bx);
    if det.abs() <= DIR_EPS * (mx * mx + my * my + bx * bx + by * by).max(1.0) {
        out.push(CurveSegment3D {
            p0: pa,
            p1: pm,
            u0: u_base,
            u1: u_base + 0.5,
        });
        out.push(CurveSegment3D {
            p0: pm,
            p1: pb,
            u0: u_base + 0.5,
            u1: u_base + 1.0,
        });
        return;
    }

    let m2 = mx * mx + my * my;
    let b2 = bx * bx + by * by;
    let cx = (2.0 * by * m2 - 2.0 * my * b2) / det;
    let cy = (2.0 * mx * b2 - 2.0 * bx * m2) / det;
    let center = add3(pa, add3(scale3(u_axis, cx), scale3(v_axis, cy)));
    let radius = dist3(pa, center);
    if !radius.is_finite() || radius <= DIR_EPS {
        out.push(CurveSegment3D {
            p0: pa,
            p1: pb,
            u0: u_base,
            u1: u_base + 1.0,
        });
        return;
    }

    let ang = |pt: [f64; 3]| -> f64 {
        let d = sub3(pt, center);
        dot3(d, v_axis).atan2(dot3(d, u_axis))
    };
    let a0 = ang(pa);
    let am = ang(pm);
    let a1 = ang(pb);

    let tau = std::f64::consts::TAU;
    let wrap = |x: f64| -> f64 { x.rem_euclid(tau) };
    let dm = wrap(am - a0);
    let db = wrap(a1 - a0);
    let sweep = if dm <= db { db } else { -(tau - db) };

    let steps = ((circle_segments as f64) * sweep.abs() / tau)
        .ceil()
        .max(2.0) as usize;
    append_circle_arc_segments(
        center,
        u_axis,
        v_axis,
        radius,
        a0,
        sweep,
        u_base,
        1.0,
        steps,
        Some(pa),
        Some(pb),
        out,
    );
}

#[inline]
fn prefer_cartesian_trim(sel: TrimSelection, master: &str) -> Option<[f64; 3]> {
    if master != "PARAMETER" || sel.param.is_none() {
        sel.point
    } else {
        None
    }
}

#[inline]
fn push_distinct_2d(pts: &mut Vec<[f64; 2]>, p: [f64; 2]) {
    if pts
        .last()
        .is_none_or(|&prev| (prev[0] - p[0]).hypot(prev[1] - p[1]) > 1e-12)
    {
        pts.push(p);
    }
}

#[inline]
fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn push_distinct_3d(pts: &mut Vec<[f64; 3]>, p: [f64; 3]) {
    if pts.last().is_none_or(|&prev| dist3(prev, p) > 1e-12) {
        pts.push(p);
    }
}
