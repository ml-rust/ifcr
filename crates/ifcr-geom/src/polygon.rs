use crate::error::GeomError;
use crate::step_io::{
    cross3, dist3, dot3, invalid_geom, normalize3, orthonormal_basis_from_normal, sub3,
};

const COORD_EPS: f64 = 1e-12;

/// Normalized 2D CCW ring and ear-clipped triangle index triples.
pub(crate) type TriangulatedPolygon = (Vec<[f64; 2]>, Vec<[usize; 3]>);

/// Triangulated 3D planar face vertices and triangle index triples.
pub(crate) type TriangulatedFace3D = (Vec<[f64; 3]>, Vec<[u32; 3]>);

/// Triangulated 2D polygon with optional inner hole rings.
///
/// `points` stores all deduplicated boundary vertices (`outer` followed by each `hole`),
/// `outer_len` is the vertex count of the CCW outer ring at `points[..outer_len]`,
/// `hole_ranges` gives `(start, len)` for each CW hole ring inside `points`, and
/// `tris` contains CCW triangle index triples into `points`.
pub(crate) struct TriangulatedPolygonWithHoles {
    pub(crate) points: Vec<[f64; 2]>,
    pub(crate) outer_len: usize,
    pub(crate) hole_ranges: Vec<(usize, usize)>,
    pub(crate) tris: Vec<[usize; 3]>,
}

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

    let shifted = shift_pts(&pts, pts[0]);
    if has_self_intersection(&shifted, diag) {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "self-intersecting polygon boundary is rejected",
        ));
    }

    let active: Vec<usize> = (0..shifted.len()).collect();
    let tris = ear_clip_ccw_indices(&shifted, &active, diag, entity_id, entity_type)?;
    Ok((pts, tris))
}

/// Normalizes a 2D outer boundary (CCW) and inner hole loops (CW), bridges holes into the outer
/// boundary, and triangulates via bounded ear-clipping.
pub(crate) fn normalize_and_triangulate_polygon_with_holes(
    outer_raw: &[[f64; 2]],
    holes_raw: &[Vec<[f64; 2]>],
    entity_id: u64,
    entity_type: &str,
) -> Result<TriangulatedPolygonWithHoles, GeomError> {
    if holes_raw.is_empty() {
        let (pts, tris) = normalize_and_triangulate_polygon(outer_raw, entity_id, entity_type)?;
        let outer_len = pts.len();
        return Ok(TriangulatedPolygonWithHoles {
            points: pts,
            outer_len,
            hole_ranges: Vec::new(),
            tris,
        });
    }

    let mut outer = dedup_ring(outer_raw, entity_id, entity_type)?;
    if outer.len() < 3 {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "outer polygon boundary must contain at least 3 distinct vertices",
        ));
    }
    let diag = bounding_diag(&outer);
    if !diag.is_finite() || diag <= COORD_EPS {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "degenerate zero-extent outer polygon",
        ));
    }
    let area2 = signed_area2(&outer);
    let area_eps = 1e-12 * diag * diag;
    if !area2.is_finite() || area2.abs() <= area_eps {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "degenerate zero-area outer polygon",
        ));
    }
    if area2 < 0.0 {
        outer.reverse();
    }

    let origin = outer[0];
    let outer_shifted = shift_pts(&outer, origin);
    if has_self_intersection(&outer_shifted, diag) {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "self-intersecting outer polygon boundary is rejected",
        ));
    }

    let mut points = outer;
    let outer_len = points.len();
    let mut hole_ranges = Vec::with_capacity(holes_raw.len());
    let mut holes_for_bridge: Vec<(usize, usize, usize, f64, f64)> =
        Vec::with_capacity(holes_raw.len());

    for raw_hole in holes_raw {
        let mut hole = dedup_ring(raw_hole, entity_id, entity_type)?;
        if hole.len() < 3 {
            return Err(invalid_geom(
                entity_id,
                entity_type,
                "inner hole boundary must contain at least 3 distinct vertices",
            ));
        }
        let h_diag = bounding_diag(&hole);
        let h_area2 = signed_area2(&hole);
        if !h_diag.is_finite()
            || h_diag <= COORD_EPS
            || !h_area2.is_finite()
            || h_area2.abs() <= 1e-12 * h_diag * h_diag
        {
            return Err(invalid_geom(
                entity_id,
                entity_type,
                "degenerate zero-area inner hole boundary",
            ));
        }
        // Holes must be clockwise (negative signed area) for bridge insertion.
        if h_area2 > 0.0 {
            hole.reverse();
        }
        let hole_shifted = shift_pts(&hole, origin);
        if has_self_intersection(&hole_shifted, h_diag) {
            return Err(invalid_geom(
                entity_id,
                entity_type,
                "self-intersecting inner hole boundary is rejected",
            ));
        }

        let start = points.len();
        let len = hole.len();
        let mut max_rel = 0_usize;
        for (i, &p) in hole_shifted.iter().enumerate() {
            let best = hole_shifted[max_rel];
            if p[0] > best[0] || ((p[0] - best[0]).abs() <= COORD_EPS && p[1] > best[1]) {
                max_rel = i;
            }
        }
        let mx = hole_shifted[max_rel][0];
        let my = hole_shifted[max_rel][1];
        points.extend(hole);
        hole_ranges.push((start, len));
        holes_for_bridge.push((start, len, max_rel, mx, my));
    }

    let shifted_all = shift_pts(&points, origin);
    holes_for_bridge.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| b.4.total_cmp(&a.4)));

    let mut poly: Vec<usize> = (0..outer_len).collect();
    for (hole_start, hole_len, max_rel, _, _) in holes_for_bridge {
        bridge_hole_into_poly(
            &shifted_all,
            &mut poly,
            hole_start,
            hole_len,
            max_rel,
            diag,
            entity_id,
            entity_type,
        )?;
    }

    let tris = ear_clip_ccw_indices(&shifted_all, &poly, diag, entity_id, entity_type)?;
    Ok(TriangulatedPolygonWithHoles {
        points,
        outer_len,
        hole_ranges,
        tris,
    })
}

/// Triangulates a planar 3D polygon face with optional inner hole loops, preserving the oriented
/// 3D outward normal implied by `outer_3d` (Newell's method).
///
/// Returns `Ok(None)` when a face collapses to zero area after deduplication.
pub(crate) fn triangulate_3d_face_with_holes(
    outer_3d: &[[f64; 3]],
    holes_3d: &[Vec<[f64; 3]>],
    entity_id: u64,
    entity_type: &str,
) -> Result<Option<TriangulatedFace3D>, GeomError> {
    let outer = dedup_ring_3d(outer_3d, entity_id, entity_type)?;
    if outer.len() < 3 {
        return Ok(None);
    }

    if holes_3d.is_empty() && outer.len() == 3 {
        let e1 = sub3(outer[1], outer[0]);
        let e2 = sub3(outer[2], outer[0]);
        if dot3(cross3(e1, e2), cross3(e1, e2)) <= 1e-24 {
            return Ok(None);
        }
        return Ok(Some((outer, vec![[0, 1, 2]])));
    }

    let origin = outer[0];
    let mut newell = [0.0_f64; 3];
    for i in 0..outer.len() {
        let a = sub3(outer[i], origin);
        let b = sub3(outer[(i + 1) % outer.len()], origin);
        newell[0] += (a[1] - b[1]) * (a[2] + b[2]);
        newell[1] += (a[2] - b[2]) * (a[0] + b[0]);
        newell[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let Some(normal) = normalize3(newell) else {
        return Ok(None);
    };

    let (u_axis, v_axis) = orthonormal_basis_from_normal(normal);
    let project = |p: [f64; 3]| -> [f64; 2] {
        let rel = sub3(p, origin);
        [dot3(rel, u_axis), dot3(rel, v_axis)]
    };

    let mut outer_2d: Vec<[f64; 2]> = outer.iter().copied().map(project).collect();
    let diag = bounding_diag(&outer_2d);
    let area2 = signed_area2(&outer_2d);
    if !diag.is_finite()
        || diag <= COORD_EPS
        || !area2.is_finite()
        || area2.abs() <= 1e-12 * diag * diag
    {
        return Ok(None);
    }

    // Track exact 3D points alongside projected 2D vertices so no 3D position is re-projected.
    let mut all_3d = outer;
    let mut flipped_outer = false;
    if area2 < 0.0 {
        outer_2d.reverse();
        all_3d.reverse();
        flipped_outer = true;
    }

    if has_self_intersection(&outer_2d, diag) {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "self-intersecting 3D face outer boundary is rejected",
        ));
    }

    let outer_len = all_3d.len();
    let tris_2d = if holes_3d.is_empty() {
        let active: Vec<usize> = (0..outer_2d.len()).collect();
        ear_clip_ccw_indices(&outer_2d, &active, diag, entity_id, entity_type)?
    } else {
        let mut points_2d = outer_2d;
        let mut holes_for_bridge: Vec<(usize, usize, usize, f64, f64)> =
            Vec::with_capacity(holes_3d.len());

        for raw_hole in holes_3d {
            let mut hole_3d = dedup_ring_3d(raw_hole, entity_id, entity_type)?;
            if hole_3d.len() < 3 {
                continue;
            }
            let mut hole_2d: Vec<[f64; 2]> = hole_3d.iter().copied().map(project).collect();
            let h_diag = bounding_diag(&hole_2d);
            let h_area2 = signed_area2(&hole_2d);
            if !h_diag.is_finite()
                || h_diag <= COORD_EPS
                || !h_area2.is_finite()
                || h_area2.abs() <= 1e-12 * h_diag * h_diag
            {
                continue;
            }
            if h_area2 > 0.0 {
                hole_2d.reverse();
                hole_3d.reverse();
            }
            if has_self_intersection(&hole_2d, h_diag) {
                return Err(invalid_geom(
                    entity_id,
                    entity_type,
                    "self-intersecting 3D face hole boundary is rejected",
                ));
            }
            let start = points_2d.len();
            let len = hole_2d.len();
            let mut max_rel = 0_usize;
            for (i, &p) in hole_2d.iter().enumerate() {
                let best = hole_2d[max_rel];
                if p[0] > best[0] || ((p[0] - best[0]).abs() <= COORD_EPS && p[1] > best[1]) {
                    max_rel = i;
                }
            }
            let mx = hole_2d[max_rel][0];
            let my = hole_2d[max_rel][1];
            points_2d.extend(hole_2d);
            all_3d.extend(hole_3d);
            holes_for_bridge.push((start, len, max_rel, mx, my));
        }

        if holes_for_bridge.is_empty() {
            let active: Vec<usize> = (0..points_2d.len()).collect();
            ear_clip_ccw_indices(&points_2d, &active, diag, entity_id, entity_type)?
        } else {
            holes_for_bridge.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| b.4.total_cmp(&a.4)));
            let mut poly: Vec<usize> = (0..outer_len).collect();
            for (hole_start, hole_len, max_rel, _, _) in holes_for_bridge {
                bridge_hole_into_poly(
                    &points_2d,
                    &mut poly,
                    hole_start,
                    hole_len,
                    max_rel,
                    diag,
                    entity_id,
                    entity_type,
                )?;
            }
            ear_clip_ccw_indices(&points_2d, &poly, diag, entity_id, entity_type)?
        }
    };

    let mut tris = Vec::with_capacity(tris_2d.len());
    for [a, b, c] in tris_2d {
        let tri = if flipped_outer {
            [a as u32, c as u32, b as u32]
        } else {
            [a as u32, b as u32, c as u32]
        };
        tris.push(tri);
    }
    Ok(Some((all_3d, tris)))
}

/// Returns `true` when `pt` lies inside or on the boundary of the 2D closed ring.
pub(crate) fn point_in_polygon_2d(pt: [f64; 2], ring: &[[f64; 2]]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let diag = bounding_diag(ring).max(1.0);
    let eps = 1e-10 * diag;
    let mut inside = false;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        // Boundary check.
        let cross = (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0]);
        let seg_len = (b[0] - a[0]).hypot(b[1] - a[1]);
        if cross.abs() <= eps * seg_len.max(1e-12) && on_segment_bbox(a, b, pt, eps) {
            return true;
        }
        let cond_y = (a[1] > pt[1]) != (b[1] > pt[1]);
        if cond_y {
            let x_int = a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if pt[0] < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

/// Computes signed area * 2 of a 2D polygon ring.
pub(crate) fn signed_area2(pts: &[[f64; 2]]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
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

#[allow(clippy::too_many_arguments)]
fn bridge_hole_into_poly(
    pts: &[[f64; 2]],
    poly: &mut Vec<usize>,
    hole_start: usize,
    hole_len: usize,
    max_rel: usize,
    diag: f64,
    entity_id: u64,
    entity_type: &str,
) -> Result<(), GeomError> {
    let m_idx = hole_start + max_rel;
    let m = pts[m_idx];
    let eps = 1e-11 * diag.max(1.0);
    let m_len = poly.len();

    let mut best_x = f64::INFINITY;
    let mut best_edge: Option<(usize, usize, [f64; 2])> = None;

    for pos in 0..m_len {
        let next_pos = (pos + 1) % m_len;
        let ia = poly[pos];
        let ib = poly[next_pos];
        let a = pts[ia];
        let b = pts[ib];

        // Only edges where M lies on or to the interior (left) side can be hit exiting the interior.
        if orient2d(a, b, m) < -eps * (b[0] - a[0]).hypot(b[1] - a[1]).max(1.0) {
            continue;
        }

        let min_y = a[1].min(b[1]);
        let max_y = a[1].max(b[1]);
        if m[1] < min_y - eps || m[1] > max_y + eps {
            continue;
        }

        let (x_int, int_pt) = if (b[1] - a[1]).abs() <= eps {
            // Horizontal edge collinear with M's ray: pick closest endpoint >= M.x.
            let x_cand = if a[0] <= b[0] { a[0] } else { b[0] };
            let x_max = a[0].max(b[0]);
            if x_max < m[0] - eps {
                continue;
            }
            let x_hit = x_cand.max(m[0]);
            (x_hit, [x_hit, m[1]])
        } else {
            let t = ((m[1] - a[1]) / (b[1] - a[1])).clamp(0.0, 1.0);
            let x_hit = a[0] + t * (b[0] - a[0]);
            if x_hit < m[0] - eps {
                continue;
            }
            (x_hit, [x_hit, m[1]])
        };

        if x_int < best_x - eps {
            best_x = x_int;
            best_edge = Some((pos, next_pos, int_pt));
        }
    }

    let Some((edge_a_pos, edge_b_pos, int_pt)) = best_edge else {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "hole boundary lies outside or crosses outer polygon boundary",
        ));
    };

    let ia = poly[edge_a_pos];
    let ib = poly[edge_b_pos];
    let a = pts[ia];
    let b = pts[ib];

    let p_pos = if (int_pt[0] - a[0]).hypot(int_pt[1] - a[1]) <= eps {
        edge_a_pos
    } else if (int_pt[0] - b[0]).hypot(int_pt[1] - b[1]) <= eps {
        edge_b_pos
    } else if a[0] >= b[0] {
        edge_a_pos
    } else {
        edge_b_pos
    };

    let p_idx = poly[p_pos];
    let p_pt = pts[p_idx];

    // Check if any reflex vertex of `poly` lies inside triangle (M, I, P).
    let mut visible_pos = p_pos;
    let tri_area = orient2d(m, int_pt, p_pt);
    if tri_area.abs() > eps * diag {
        let mut best_ang = f64::INFINITY;
        let mut best_dist = f64::INFINITY;
        let mut best_r_idx = None;

        for (r_pos, &r_idx) in poly.iter().enumerate() {
            if r_idx == p_idx || r_idx == m_idx {
                continue;
            }
            let r_pt = pts[r_idx];
            if r_pt[0] < m[0] - eps {
                continue;
            }
            let prev_r = pts[poly[(r_pos + m_len - 1) % m_len]];
            let next_r = pts[poly[(r_pos + 1) % m_len]];
            if orient2d(prev_r, r_pt, next_r) > eps * diag {
                // Strictly convex outer vertex cannot block visibility inside (M, I, P).
                continue;
            }
            let inside = if tri_area > 0.0 {
                point_in_triangle_inclusive(r_pt, m, int_pt, p_pt, eps * diag)
            } else {
                point_in_triangle_inclusive(r_pt, m, p_pt, int_pt, eps * diag)
            };
            if !inside {
                continue;
            }
            let dx = r_pt[0] - m[0];
            let dy = r_pt[1] - m[1];
            let dist = dx.hypot(dy);
            if dist <= eps {
                continue;
            }
            let ang = dy.atan2(dx).abs();
            if ang < best_ang - 1e-12 || ((ang - best_ang).abs() <= 1e-12 && dist < best_dist) {
                best_ang = ang;
                best_dist = dist;
                best_r_idx = Some(r_pos);
            }
        }
        if let Some(r_pos) = best_r_idx {
            visible_pos = r_pos;
        }
    }

    let v_idx = poly[visible_pos];
    // If `v_idx` appears multiple times due to prior bridges, pick the occurrence whose local
    // interior angular cone faces `M`.
    let chosen_pos = find_best_vertex_occurrence(pts, poly, v_idx, m, visible_pos, diag);

    let mut spliced = Vec::with_capacity(m_len + hole_len + 2);
    spliced.extend_from_slice(&poly[..=chosen_pos]);
    for step in 0..=hole_len {
        let rel = (max_rel + step) % hole_len;
        spliced.push(hole_start + rel);
    }
    spliced.extend_from_slice(&poly[chosen_pos..]);
    *poly = spliced;
    Ok(())
}

fn find_best_vertex_occurrence(
    pts: &[[f64; 2]],
    poly: &[usize],
    v_idx: usize,
    target: [f64; 2],
    fallback_pos: usize,
    diag: f64,
) -> usize {
    let m = poly.len();
    let eps = 1e-12 * diag * diag;
    for (pos, &idx) in poly.iter().enumerate() {
        if idx != v_idx {
            continue;
        }
        let prev = pts[poly[(pos + m - 1) % m]];
        let curr = pts[idx];
        let next = pts[poly[(pos + 1) % m]];
        let corner = orient2d(prev, curr, next);
        let o1 = orient2d(prev, curr, target);
        let o2 = orient2d(curr, next, target);
        let in_cone = if corner > eps {
            o1 >= -eps && o2 >= -eps
        } else {
            o1 >= -eps || o2 >= -eps
        };
        if in_cone {
            return pos;
        }
    }
    fallback_pos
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

fn dedup_ring_3d(
    raw: &[[f64; 3]],
    entity_id: u64,
    entity_type: &str,
) -> Result<Vec<[f64; 3]>, GeomError> {
    let mut pts: Vec<[f64; 3]> = Vec::with_capacity(raw.len());
    for &p in raw {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(invalid_geom(
                entity_id,
                entity_type,
                "3D face coordinates must be finite",
            ));
        }
        let is_dup = pts.last().is_some_and(|&prev| dist3(p, prev) <= COORD_EPS);
        if !is_dup {
            pts.push(p);
        }
    }
    while pts.len() >= 2 {
        if dist3(pts[0], pts[pts.len() - 1]) <= COORD_EPS {
            pts.pop();
        } else {
            break;
        }
    }
    Ok(pts)
}

fn shift_pts(pts: &[[f64; 2]], origin: [f64; 2]) -> Vec<[f64; 2]> {
    pts.iter()
        .map(|&p| [p[0] - origin[0], p[1] - origin[1]])
        .collect()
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

#[inline]
pub(crate) fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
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

pub(crate) fn ear_clip_ccw_indices(
    pts: &[[f64; 2]],
    initial_active: &[usize],
    diag: f64,
    entity_id: u64,
    entity_type: &str,
) -> Result<Vec<[usize; 3]>, GeomError> {
    let n = initial_active.len();
    if n < 3 {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "polygon loop must have at least 3 vertices",
        ));
    }
    if n == 3 {
        return Ok(vec![[
            initial_active[0],
            initial_active[1],
            initial_active[2],
        ]]);
    }

    let max_iters = n.saturating_mul(n + 2);
    let strict_eps = 1e-13 * diag * diag;

    let mut active: Vec<usize> = initial_active.to_vec();
    let mut tris = Vec::with_capacity(n - 2);
    let mut iters = 0usize;
    let mut cursor = 0usize;

    while active.len() > 3 {
        let m = active.len();
        let mut clipped = false;

        for area_thresh in [strict_eps, 0.0] {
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
                if ia == ib || ib == ic || ic == ia {
                    // Zero-length bridge pinch: collapse directly.
                    active.remove(idx);
                    cursor = if idx >= active.len() { 0 } else { idx };
                    clipped = true;
                    break;
                }

                let a = pts[ia];
                let b = pts[ib];
                let c = pts[ic];

                if orient2d(a, b, c) <= area_thresh {
                    continue;
                }

                let mut contains_other = false;
                for (k_pos, &ik) in active.iter().enumerate() {
                    if k_pos == prev_pos
                        || k_pos == idx
                        || k_pos == next_pos
                        || ik == ia
                        || ik == ib
                        || ik == ic
                    {
                        continue;
                    }
                    if point_in_triangle_inclusive(pts[ik], a, b, c, strict_eps) {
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
            if clipped {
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

    if active.len() == 3 {
        let ia = active[0];
        let ib = active[1];
        let ic = active[2];
        if ia != ib && ib != ic && ic != ia && orient2d(pts[ia], pts[ib], pts[ic]) > 0.0 {
            tris.push([ia, ib, ic]);
        }
    }
    Ok(tris)
}

#[inline]
pub(crate) fn point_in_triangle_inclusive(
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
