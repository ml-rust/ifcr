use crate::config::TessellationConfig;
use crate::error::GeomError;
use crate::step_io::{
    add3, cross3, dist3, dot3, normalize3, orthonormal_basis_from_normal, scale3, sub3,
};
use crate::trimesh::TriMesh;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BooleanOp {
    Union,
    Intersection,
    Difference,
}

const MAX_SUBPOLYS_PER_TRI: usize = 512;

pub(crate) fn boolean_csg(
    mesh_a: &TriMesh,
    mesh_b: &TriMesh,
    op: BooleanOp,
    config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
    if mesh_a.is_empty() {
        return match op {
            BooleanOp::Union => Ok(mesh_b.clone()),
            BooleanOp::Intersection | BooleanOp::Difference => Ok(TriMesh::new()),
        };
    }
    if mesh_b.is_empty() {
        return match op {
            BooleanOp::Union | BooleanOp::Difference => Ok(mesh_a.clone()),
            BooleanOp::Intersection => Ok(TriMesh::new()),
        };
    }

    let Some((min_a, max_a)) = mesh_a.aabb() else {
        return Ok(TriMesh::new());
    };
    let Some((min_b, max_b)) = mesh_b.aabb() else {
        return Ok(TriMesh::new());
    };

    let diag_a = dist3(min_a, max_a);
    let diag_b = dist3(min_b, max_b);
    let diag = diag_a.max(diag_b).max(1.0);
    let tol = 1e-7 * diag;

    if !aabbs_overlap(min_a, max_a, min_b, max_b, tol) {
        return match op {
            BooleanOp::Difference => Ok(mesh_a.clone()),
            BooleanOp::Intersection => Ok(TriMesh::new()),
            BooleanOp::Union => {
                let mut out = mesh_a.clone();
                out.merge(mesh_b, config)?;
                Ok(out)
            }
        };
    }

    // Shift both operands near origin in f64 for high-precision plane intersections & solid angles.
    let center = [
        0.5 * (min_a[0].min(min_b[0]) + max_a[0].max(max_b[0])),
        0.5 * (min_a[1].min(min_b[1]) + max_a[1].max(max_b[1])),
        0.5 * (min_a[2].min(min_b[2]) + max_a[2].max(max_b[2])),
    ];
    let local_a = shift_mesh(mesh_a, scale3(center, -1.0));
    let local_b = shift_mesh(mesh_b, scale3(center, -1.0));

    let aabbs_a = compute_tri_aabbs(&local_a);
    let aabbs_b = compute_tri_aabbs(&local_b);

    let split_a = split_mesh_against(&local_a, &aabbs_a, &local_b, &aabbs_b, diag);
    let split_b = split_mesh_against(&local_b, &aabbs_b, &local_a, &aabbs_a, diag);

    let mut out = TriMesh::new();
    let coplanar_eps = 1e-6 * diag.max(1e-3);

    for tri in &split_a {
        let centroid = tri_centroid(tri);
        let normal_a = tri_normal(tri);
        let class =
            classify_point_against_mesh(centroid, normal_a, &local_b, &aabbs_b, coplanar_eps);
        let keep = matches!(
            (op, class),
            (
                BooleanOp::Union,
                PointClass::Outside | PointClass::CoplanarSame
            ) | (
                BooleanOp::Intersection,
                PointClass::Inside | PointClass::CoplanarSame
            ) | (
                BooleanOp::Difference,
                PointClass::Outside | PointClass::CoplanarOpposite
            )
        );
        if keep {
            push_world_tri(&mut out, *tri, center, false, config)?;
        }
    }

    for tri in &split_b {
        let centroid = tri_centroid(tri);
        let normal_b = tri_normal(tri);
        let class =
            classify_point_against_mesh(centroid, normal_b, &local_a, &aabbs_a, coplanar_eps);
        match (op, class) {
            (BooleanOp::Union, PointClass::Outside) => {
                push_world_tri(&mut out, *tri, center, false, config)?;
            }
            (BooleanOp::Intersection, PointClass::Inside) => {
                push_world_tri(&mut out, *tri, center, false, config)?;
            }
            (BooleanOp::Difference, PointClass::Inside) => {
                push_world_tri(&mut out, *tri, center, true, config)?;
            }
            _ => {}
        }
    }

    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PointClass {
    Inside,
    Outside,
    CoplanarSame,
    CoplanarOpposite,
}

fn classify_point_against_mesh(
    pt: [f64; 3],
    tri_n: Option<[f64; 3]>,
    mesh: &TriMesh,
    tri_aabbs: &[([f64; 3], [f64; 3])],
    coplanar_eps: f64,
) -> PointClass {
    for (idx, &[i0, i1, i2]) in mesh.tris.iter().enumerate() {
        let (bmin, bmax) = tri_aabbs[idx];
        if pt[0] < bmin[0] - coplanar_eps
            || pt[0] > bmax[0] + coplanar_eps
            || pt[1] < bmin[1] - coplanar_eps
            || pt[1] > bmax[1] + coplanar_eps
            || pt[2] < bmin[2] - coplanar_eps
            || pt[2] > bmax[2] + coplanar_eps
        {
            continue;
        }
        let a = mesh.verts[i0 as usize];
        let b = mesh.verts[i1 as usize];
        let c = mesh.verts[i2 as usize];
        if point_on_triangle_3d(pt, a, b, c, coplanar_eps) {
            let other_n = normalize3(cross3(sub3(b, a), sub3(c, a)));
            if let (Some(na), Some(nb)) = (tri_n, other_n) {
                return if dot3(na, nb) >= 0.0 {
                    PointClass::CoplanarSame
                } else {
                    PointClass::CoplanarOpposite
                };
            }
            return PointClass::CoplanarSame;
        }
    }

    let w = generalized_winding_number(pt, mesh);
    if w > 0.5 {
        PointClass::Inside
    } else {
        PointClass::Outside
    }
}

/// Van Oosterom & Strackee exact solid-angle generalized winding number.
fn generalized_winding_number(pt: [f64; 3], mesh: &TriMesh) -> f64 {
    let mut sum = 0.0_f64;
    for &[i0, i1, i2] in &mesh.tris {
        let a = sub3(mesh.verts[i0 as usize], pt);
        let b = sub3(mesh.verts[i1 as usize], pt);
        let c = sub3(mesh.verts[i2 as usize], pt);
        let la = dot3(a, a).sqrt();
        let lb = dot3(b, b).sqrt();
        let lc = dot3(c, c).sqrt();
        if la <= 1e-15 || lb <= 1e-15 || lc <= 1e-15 {
            continue;
        }
        let det = dot3(a, cross3(b, c));
        let denom = la * lb * lc + dot3(a, b) * lc + dot3(b, c) * la + dot3(c, a) * lb;
        sum += 2.0 * det.atan2(denom);
    }
    sum / (4.0 * std::f64::consts::PI)
}

fn point_on_triangle_3d(pt: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3], eps: f64) -> bool {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let Some(n) = normalize3(cross3(ab, ac)) else {
        return false;
    };
    let d_plane = dot3(sub3(pt, a), n).abs();
    if d_plane > eps {
        return false;
    }
    let edges = [(a, b), (b, c), (c, a)];
    for (p, q) in edges {
        let edge = sub3(q, p);
        let inward = cross3(n, edge);
        let edge_len = dot3(edge, edge).sqrt();
        if edge_len <= 1e-15 {
            continue;
        }
        let signed = dot3(sub3(pt, p), inward) / edge_len;
        if signed < -eps {
            return false;
        }
    }
    true
}

fn split_mesh_against(
    src: &TriMesh,
    src_aabbs: &[([f64; 3], [f64; 3])],
    other: &TriMesh,
    other_aabbs: &[([f64; 3], [f64; 3])],
    diag: f64,
) -> Vec<[[f64; 3]; 3]> {
    let mut out = Vec::with_capacity(src.tris.len());
    let tol = 1e-7 * diag;

    for (s_idx, &[i0, i1, i2]) in src.tris.iter().enumerate() {
        let p0 = src.verts[i0 as usize];
        let p1 = src.verts[i1 as usize];
        let p2 = src.verts[i2 as usize];
        let (s_min, s_max) = src_aabbs[s_idx];

        let Some(normal_s) = normalize3(cross3(sub3(p1, p0), sub3(p2, p0))) else {
            continue;
        };
        let (u_ax, v_ax) = orthonormal_basis_from_normal(normal_s);
        let to_2d = |p: [f64; 3]| -> [f64; 2] {
            let r = sub3(p, p0);
            [dot3(r, u_ax), dot3(r, v_ax)]
        };
        let to_3d =
            |q: [f64; 2]| -> [f64; 3] { add3(p0, add3(scale3(u_ax, q[0]), scale3(v_ax, q[1]))) };

        let t_s_2d = [to_2d(p0), to_2d(p1), to_2d(p2)];
        let mut split_lines_2d: Vec<([f64; 2], [f64; 2])> = Vec::new();

        for (o_idx, &[j0, j1, j2]) in other.tris.iter().enumerate() {
            let (o_min, o_max) = other_aabbs[o_idx];
            if !aabbs_overlap(s_min, s_max, o_min, o_max, tol) {
                continue;
            }
            let q0 = other.verts[j0 as usize];
            let q1 = other.verts[j1 as usize];
            let q2 = other.verts[j2 as usize];
            collect_tri_plane_segments(
                [q0, q1, q2],
                p0,
                normal_s,
                &to_2d,
                &t_s_2d,
                tol,
                &mut split_lines_2d,
            );
        }

        if split_lines_2d.is_empty() {
            out.push([p0, p1, p2]);
            continue;
        }

        let mut polys: Vec<Vec<[f64; 2]>> = vec![t_s_2d.to_vec()];
        for (sa, sb) in split_lines_2d {
            if polys.len() >= MAX_SUBPOLYS_PER_TRI {
                break;
            }
            let mut next_polys = Vec::with_capacity(polys.len() + 2);
            for poly in polys {
                if next_polys.len() < MAX_SUBPOLYS_PER_TRI {
                    split_convex_poly_by_segment(&poly, sa, sb, tol, &mut next_polys);
                } else {
                    next_polys.push(poly);
                }
            }
            polys = next_polys;
        }

        for poly in polys {
            if poly.len() < 3 {
                continue;
            }
            for k in 1..(poly.len() - 1) {
                let a = to_3d(poly[0]);
                let b = to_3d(poly[k]);
                let c = to_3d(poly[k + 1]);
                let cr = cross3(sub3(b, a), sub3(c, a));
                if dot3(cr, cr) > 1e-22 {
                    out.push([a, b, c]);
                }
            }
        }
    }

    out
}

fn collect_tri_plane_segments(
    other_tri: [[f64; 3]; 3],
    plane_o: [f64; 3],
    plane_n: [f64; 3],
    to_2d: &impl Fn([f64; 3]) -> [f64; 2],
    t_s_2d: &[[f64; 2]; 3],
    tol: f64,
    out_segs: &mut Vec<([f64; 2], [f64; 2])>,
) {
    let d = [
        dot3(sub3(other_tri[0], plane_o), plane_n),
        dot3(sub3(other_tri[1], plane_o), plane_n),
        dot3(sub3(other_tri[2], plane_o), plane_n),
    ];

    if d[0].abs() <= tol && d[1].abs() <= tol && d[2].abs() <= tol {
        // Coplanar triangle: split along its 3 edges that overlap `t_s_2d`.
        for e in 0..3 {
            let a = to_2d(other_tri[e]);
            let b = to_2d(other_tri[(e + 1) % 3]);
            if clip_segment_to_tri_2d(a, b, t_s_2d, tol).is_some() {
                out_segs.push((a, b));
            }
        }
        return;
    }

    let mut hits: Vec<[f64; 2]> = Vec::with_capacity(3);
    for e in 0..3 {
        let i = e;
        let j = (e + 1) % 3;
        let di = d[i];
        let dj = d[j];
        if di.abs() <= tol {
            hits.push(to_2d(other_tri[i]));
        } else if (di > tol && dj < -tol) || (di < -tol && dj > tol) {
            let t = di / (di - dj);
            let p = add3(other_tri[i], scale3(sub3(other_tri[j], other_tri[i]), t));
            hits.push(to_2d(p));
        }
    }

    if hits.len() < 2 {
        return;
    }

    // Deduplicate hits and take furthest pair.
    let mut best_pair = None;
    let mut best_d2 = tol * tol;
    for i in 0..hits.len() {
        for j in (i + 1)..hits.len() {
            let dx = hits[j][0] - hits[i][0];
            let dy = hits[j][1] - hits[i][1];
            let d2 = dx * dx + dy * dy;
            if d2 > best_d2 {
                best_d2 = d2;
                best_pair = Some((hits[i], hits[j]));
            }
        }
    }
    if let Some((a, b)) = best_pair
        && let Some((ca, cb)) = clip_segment_to_tri_2d(a, b, t_s_2d, tol)
    {
        out_segs.push((ca, cb));
    }
}

fn clip_segment_to_tri_2d(
    mut a: [f64; 2],
    mut b: [f64; 2],
    tri: &[[f64; 2]; 3],
    tol: f64,
) -> Option<([f64; 2], [f64; 2])> {
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];

    for e in 0..3 {
        let p = tri[e];
        let q = tri[(e + 1) % 3];
        let ex = q[0] - p[0];
        let ey = q[1] - p[1];
        let elen = ex.hypot(ey);
        if elen <= 1e-15 {
            continue;
        }
        // Inward edge normal: (-ey, ex) / elen for CCW triangle.
        let nx = -ey / elen;
        let ny = ex / elen;
        let num = (a[0] - p[0]) * nx + (a[1] - p[1]) * ny + tol;
        let denom = dx * nx + dy * ny;
        if denom.abs() <= 1e-15 {
            if num < 0.0 {
                return None;
            }
        } else {
            let t = -num / denom;
            if denom > 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
            if t0 > t1 {
                return None;
            }
        }
    }

    let ca = [a[0] + t0 * dx, a[1] + t0 * dy];
    let cb = [a[0] + t1 * dx, a[1] + t1 * dy];
    a = ca;
    b = cb;
    if (b[0] - a[0]).hypot(b[1] - a[1]) <= tol {
        return None;
    }
    Some((a, b))
}

fn split_convex_poly_by_segment(
    poly: &[[f64; 2]],
    sa: [f64; 2],
    sb: [f64; 2],
    tol: f64,
    out: &mut Vec<Vec<[f64; 2]>>,
) {
    let dx = sb[0] - sa[0];
    let dy = sb[1] - sa[1];
    let len = dx.hypot(dy);
    if len <= tol {
        out.push(poly.to_vec());
        return;
    }
    let nx = -dy / len;
    let ny = dx / len;
    let tx = dx / len;
    let ty = dy / len;

    let mut pos_cnt = 0_usize;
    let mut neg_cnt = 0_usize;
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;

    let dists: Vec<f64> = poly
        .iter()
        .map(|p| (p[0] - sa[0]) * nx + (p[1] - sa[1]) * ny)
        .collect();

    for (i, &di) in dists.iter().enumerate() {
        if di > tol {
            pos_cnt += 1;
        } else if di < -tol {
            neg_cnt += 1;
        }
        let dj = dists[(i + 1) % poly.len()];
        if (di > tol && dj < -tol) || (di < -tol && dj > tol) || di.abs() <= tol {
            let pt = if di.abs() <= tol {
                poly[i]
            } else {
                let frac = di / (di - dj);
                let pi = poly[i];
                let pj = poly[(i + 1) % poly.len()];
                [
                    pi[0] + frac * (pj[0] - pi[0]),
                    pi[1] + frac * (pj[1] - pi[1]),
                ]
            };
            let s_proj = (pt[0] - sa[0]) * tx + (pt[1] - sa[1]) * ty;
            t_min = t_min.min(s_proj);
            t_max = t_max.max(s_proj);
        }
    }

    if pos_cnt == 0 || neg_cnt == 0 || t_max < -tol || t_min > len + tol {
        out.push(poly.to_vec());
        return;
    }

    let mut left = Vec::with_capacity(poly.len() + 2);
    let mut right = Vec::with_capacity(poly.len() + 2);
    let n = poly.len();
    for i in 0..n {
        let j = (i + 1) % n;
        let a = poly[i];
        let b = poly[j];
        let da = dists[i];
        let db = dists[j];

        if da >= -tol {
            left.push(a);
        }
        if da <= tol {
            right.push(a);
        }
        if (da > tol && db < -tol) || (da < -tol && db > tol) {
            let frac = da / (da - db);
            let inter = [a[0] + frac * (b[0] - a[0]), a[1] + frac * (b[1] - a[1])];
            left.push(inter);
            right.push(inter);
        }
    }

    if left.len() >= 3 {
        out.push(left);
    }
    if right.len() >= 3 {
        out.push(right);
    }
}

fn compute_tri_aabbs(mesh: &TriMesh) -> Vec<([f64; 3], [f64; 3])> {
    let mut aabbs = Vec::with_capacity(mesh.tris.len());
    for &[i0, i1, i2] in &mesh.tris {
        let p0 = mesh.verts[i0 as usize];
        let p1 = mesh.verts[i1 as usize];
        let p2 = mesh.verts[i2 as usize];
        let bmin = [
            p0[0].min(p1[0]).min(p2[0]),
            p0[1].min(p1[1]).min(p2[1]),
            p0[2].min(p1[2]).min(p2[2]),
        ];
        let bmax = [
            p0[0].max(p1[0]).max(p2[0]),
            p0[1].max(p1[1]).max(p2[1]),
            p0[2].max(p1[2]).max(p2[2]),
        ];
        aabbs.push((bmin, bmax));
    }
    aabbs
}

#[inline]
fn aabbs_overlap(
    min_a: [f64; 3],
    max_a: [f64; 3],
    min_b: [f64; 3],
    max_b: [f64; 3],
    tol: f64,
) -> bool {
    min_a[0] <= max_b[0] + tol
        && max_a[0] >= min_b[0] - tol
        && min_a[1] <= max_b[1] + tol
        && max_a[1] >= min_b[1] - tol
        && min_a[2] <= max_b[2] + tol
        && max_a[2] >= min_b[2] - tol
}

fn shift_mesh(mesh: &TriMesh, offset: [f64; 3]) -> TriMesh {
    TriMesh {
        verts: mesh.verts.iter().map(|&v| add3(v, offset)).collect(),
        tris: mesh.tris.clone(),
    }
}

#[inline]
fn tri_centroid(tri: &[[f64; 3]; 3]) -> [f64; 3] {
    [
        (tri[0][0] + tri[1][0] + tri[2][0]) / 3.0,
        (tri[0][1] + tri[1][1] + tri[2][1]) / 3.0,
        (tri[0][2] + tri[1][2] + tri[2][2]) / 3.0,
    ]
}

#[inline]
fn tri_normal(tri: &[[f64; 3]; 3]) -> Option<[f64; 3]> {
    normalize3(cross3(sub3(tri[1], tri[0]), sub3(tri[2], tri[0])))
}

fn push_world_tri(
    out: &mut TriMesh,
    tri: [[f64; 3]; 3],
    center: [f64; 3],
    flip: bool,
    config: &TessellationConfig,
) -> Result<(), GeomError> {
    let verts = [
        add3(tri[0], center),
        add3(tri[1], center),
        add3(tri[2], center),
    ];
    let idx = if flip { [[0, 2, 1]] } else { [[0, 1, 2]] };
    out.append_face(&verts, &idx, config)
}
