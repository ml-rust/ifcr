use std::io::{Read, Seek};

use ifcr_step::StepValue;

use crate::error::GeomError;
use crate::step_io::{
    DIR_EPS, EntityReader, add3, cross3, dist3, dot3, invalid_geom, normalize3,
    read_cartesian_point, read_point_list_3d_m, req_entity_ref, req_entity_ref_list, scale3, sub3,
    value_as_i64,
};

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
    circle_segments: usize,
    max_points: usize,
) -> Result<(Vec<CurveSegment3D>, f64), GeomError> {
    let rec = reader.read_simple(source_id, curve_id)?;
    match rec.type_name.as_str() {
        "IFCPOLYLINE" => {
            let pt_ids = req_entity_ref_list(&rec, 0)?;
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
            let mut pts = Vec::with_capacity(pt_ids.len());
            for pt_id in pt_ids {
                let p = read_cartesian_point(reader, rec.id, pt_id)?;
                pts.push(scale3(p, length_to_meters));
            }
            let mut segs = Vec::with_capacity(pts.len() - 1);
            for (i, w) in pts.windows(2).enumerate() {
                segs.push(CurveSegment3D {
                    p0: w[0],
                    p1: w[1],
                    u0: i as f64,
                    u1: (i + 1) as f64,
                });
            }
            let max_param = segs.len() as f64;
            Ok((segs, max_param))
        }
        "IFCINDEXEDPOLYCURVE" => {
            let pts_id = req_entity_ref(&rec, 0)?;
            let base_pts =
                read_point_list_3d_m(reader, rec.id, pts_id, length_to_meters, max_points)?;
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
        _ => Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "curve must be IfcPolyline or IfcIndexedPolyCurve",
        )),
    }
}

pub(crate) fn read_curve_points_2d<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    curve_id: u64,
    length_to_meters: f64,
    circle_segments: usize,
    max_points: usize,
) -> Result<Vec<[f64; 2]>, GeomError> {
    let (segs, _) = read_curve_segments_3d(
        reader,
        source_id,
        curve_id,
        length_to_meters,
        circle_segments,
        max_points,
    )?;
    let mut pts = Vec::with_capacity(segs.len() + 1);
    for (i, seg) in segs.iter().enumerate() {
        if i == 0 {
            pts.push([seg.p0[0], seg.p0[1]]);
        }
        pts.push([seg.p1[0], seg.p1[1]]);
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
    let mut prev = pa;
    for s in 1..=steps {
        let frac = (s as f64) / (steps as f64);
        let p = if s == steps {
            pb
        } else {
            let theta = a0 + sweep * frac;
            add3(
                center,
                add3(
                    scale3(u_axis, radius * theta.cos()),
                    scale3(v_axis, radius * theta.sin()),
                ),
            )
        };
        let prev_frac = ((s - 1) as f64) / (steps as f64);
        out.push(CurveSegment3D {
            p0: prev,
            p1: p,
            u0: u_base + prev_frac,
            u1: u_base + frac,
        });
        prev = p;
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
