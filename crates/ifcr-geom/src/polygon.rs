use crate::error::GeomError;
use crate::step_io::invalid_geom;

const COORD_EPS: f64 = 1e-12;

/// Normalized 2D CCW ring and ear-clipped triangle index triples.
pub(crate) type TriangulatedPolygon = (Vec<[f64; 2]>, Vec<[usize; 3]>);

/// Normalizes a closed 2D polygon boundary to counter-clockwise winding, rejects degenerate or
/// self-intersecting rings, and triangulates via bounded ear-clipping (`<= n * (n + 1)` checks).
pub(crate) fn normalize_and_triangulate_polygon(
    raw: &[[f64; 2]],
    entity_id: u64,
    entity_type: &str,
) -> Result<TriangulatedPolygon, GeomError> {
    let mut pts = dedup_ring(raw, entity_id, entity_type)?;
    if pts.len() < 3 {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "closed polygon must contain at least 3 distinct vertices",
        ));
    }

    let diag = bounding_diag(&pts);
    if !diag.is_finite() || diag <= COORD_EPS {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "degenerate zero-extent polygon",
        ));
    }

    let area2 = signed_area2(&pts);
    let area_eps = 1e-12 * diag * diag;
    if !area2.is_finite() || area2.abs() <= area_eps {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "degenerate zero-area polygon",
        ));
    }

    if area2 < 0.0 {
        pts.reverse();
    }

    if has_self_intersection(&pts, diag) {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "self-intersecting polygon boundary is rejected",
        ));
    }

    let tris = ear_clip_ccw(&pts, diag, entity_id, entity_type)?;
    Ok((pts, tris))
}

fn dedup_ring(
    raw: &[[f64; 2]],
    entity_id: u64,
    entity_type: &str,
) -> Result<Vec<[f64; 2]>, GeomError> {
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(raw.len());
    for &p in raw {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(invalid_geom(
                entity_id,
                entity_type,
                "polygon coordinates must be finite",
            ));
        }
        let is_dup = pts
            .last()
            .is_some_and(|prev| (p[0] - prev[0]).hypot(p[1] - prev[1]) <= COORD_EPS);
        if !is_dup {
            pts.push(p);
        }
    }
    while pts.len() >= 2 {
        let first = pts[0];
        let last = pts[pts.len() - 1];
        if (first[0] - last[0]).hypot(first[1] - last[1]) <= COORD_EPS {
            pts.pop();
        } else {
            break;
        }
    }
    Ok(pts)
}

fn bounding_diag(pts: &[[f64; 2]]) -> f64 {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in pts {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    (max_x - min_x).hypot(max_y - min_y)
}

fn signed_area2(pts: &[[f64; 2]]) -> f64 {
    let origin = pts[0];
    let n = pts.len();
    let mut sum = 0.0_f64;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let ax = a[0] - origin[0];
        let ay = a[1] - origin[1];
        let bx = b[0] - origin[0];
        let by = b[1] - origin[1];
        sum += ax * by - bx * ay;
    }
    sum
}

#[inline]
fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn has_self_intersection(pts: &[[f64; 2]], diag: f64) -> bool {
    let n = pts.len();
    let eps_len = 1e-11 * diag;

    for i in 0..n {
        let i1 = (i + 1) % n;
        let a = pts[i];
        let b = pts[i1];
        let len_ab = (b[0] - a[0]).hypot(b[1] - a[1]);

        for j in (i + 1)..n {
            let j1 = (j + 1) % n;
            let c = pts[j];
            let d = pts[j1];

            // Adjacent edges share one endpoint: reject only 180-degree foldbacks.
            if i1 == j {
                let len_bc = (d[0] - b[0]).hypot(d[1] - b[1]);
                let cross = orient2d(a, b, d);
                let dot = (b[0] - a[0]) * (d[0] - b[0]) + (b[1] - a[1]) * (d[1] - b[1]);
                if cross.abs() <= 1e-12 * len_ab * len_bc && dot < 0.0 {
                    return true;
                }
                continue;
            }
            if j1 == i {
                let len_da = (a[0] - c[0]).hypot(a[1] - c[1]);
                let cross = orient2d(c, a, b);
                let dot = (a[0] - c[0]) * (b[0] - a[0]) + (a[1] - c[1]) * (b[1] - a[1]);
                if cross.abs() <= 1e-12 * len_da * len_ab && dot < 0.0 {
                    return true;
                }
                continue;
            }

            if segments_intersect(a, b, c, d, eps_len) {
                return true;
            }
        }
    }
    false
}

fn segments_intersect(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2], eps_len: f64) -> bool {
    if a[0].max(b[0]) + eps_len < c[0].min(d[0])
        || c[0].max(d[0]) + eps_len < a[0].min(b[0])
        || a[1].max(b[1]) + eps_len < c[1].min(d[1])
        || c[1].max(d[1]) + eps_len < a[1].min(b[1])
    {
        return false;
    }

    let len_ab = (b[0] - a[0]).hypot(b[1] - a[1]);
    let len_cd = (d[0] - c[0]).hypot(d[1] - c[1]);
    let tol = 1e-12 * len_ab * len_cd;

    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);

    if ((o1 > tol && o2 < -tol) || (o1 < -tol && o2 > tol))
        && ((o3 > tol && o4 < -tol) || (o3 < -tol && o4 > tol))
    {
        return true;
    }

    (o1.abs() <= tol && on_segment_bbox(a, b, c, eps_len))
        || (o2.abs() <= tol && on_segment_bbox(a, b, d, eps_len))
        || (o3.abs() <= tol && on_segment_bbox(c, d, a, eps_len))
        || (o4.abs() <= tol && on_segment_bbox(c, d, b, eps_len))
}

#[inline]
fn on_segment_bbox(a: [f64; 2], b: [f64; 2], p: [f64; 2], eps_len: f64) -> bool {
    p[0] >= a[0].min(b[0]) - eps_len
        && p[0] <= a[0].max(b[0]) + eps_len
        && p[1] >= a[1].min(b[1]) - eps_len
        && p[1] <= a[1].max(b[1]) + eps_len
}

fn ear_clip_ccw(
    pts: &[[f64; 2]],
    diag: f64,
    entity_id: u64,
    entity_type: &str,
) -> Result<Vec<[usize; 3]>, GeomError> {
    let n = pts.len();
    let max_iters = n.saturating_mul(n + 1);
    let area_eps = 1e-13 * diag * diag;

    let mut active: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n - 2);
    let mut iters = 0usize;
    let mut cursor = 0usize;

    while active.len() > 3 {
        let m = active.len();
        let mut clipped = false;
        for step in 0..m {
            iters += 1;
            if iters > max_iters {
                return Err(invalid_geom(
                    entity_id,
                    entity_type,
                    "ear-clipping exceeded iteration limit on polygon",
                ));
            }
            let idx = (cursor + step) % m;
            let prev_pos = if idx == 0 { m - 1 } else { idx - 1 };
            let next_pos = if idx + 1 == m { 0 } else { idx + 1 };

            let ia = active[prev_pos];
            let ib = active[idx];
            let ic = active[next_pos];
            let a = pts[ia];
            let b = pts[ib];
            let c = pts[ic];

            if orient2d(a, b, c) <= area_eps {
                continue;
            }

            let mut contains_other = false;
            for (k_pos, &ik) in active.iter().enumerate() {
                if k_pos == prev_pos || k_pos == idx || k_pos == next_pos {
                    continue;
                }
                if point_in_triangle_inclusive(pts[ik], a, b, c, area_eps) {
                    contains_other = true;
                    break;
                }
            }

            if !contains_other {
                tris.push([ia, ib, ic]);
                active.remove(idx);
                cursor = if idx >= active.len() { 0 } else { idx };
                clipped = true;
                break;
            }
        }

        if !clipped {
            return Err(invalid_geom(
                entity_id,
                entity_type,
                "polygon could not be triangulated by ear clipping",
            ));
        }
    }

    tris.push([active[0], active[1], active[2]]);
    Ok(tris)
}

#[inline]
fn point_in_triangle_inclusive(
    p: [f64; 2],
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    area_eps: f64,
) -> bool {
    orient2d(a, b, p) >= -area_eps
        && orient2d(b, c, p) >= -area_eps
        && orient2d(c, a, p) >= -area_eps
}
