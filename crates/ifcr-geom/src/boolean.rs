use std::collections::HashMap;
use std::io::{Read, Seek};

use ifcr_step::EntityRecord;

use crate::config::TessellationConfig;
use crate::csg::{BooleanOp, boolean_csg};
use crate::curve::read_curve_points_2d;
use crate::error::GeomError;
use crate::mesh::eval_local_item;
use crate::polygon::{
    normalize_and_triangulate_polygon, normalize_and_triangulate_polygon_with_holes,
    point_in_polygon_2d, signed_area2,
};
use crate::step_io::{
    EntityReader, IDENTITY_MAT4, add3, cross3, dist3, dot3, invalid_geom, inverse_rigid_mat4,
    opt_entity_ref, orthonormal_basis_from_normal, read_axis2_placement_3d, read_cartesian_point,
    read_plane, req_bool, req_entity_ref, req_enum, req_real, scale3, sub3, transform_point3,
};
use crate::trimesh::TriMesh;

const MAX_BOOLEAN_DEPTH: usize = 32;

pub(crate) enum BooleanOperand {
    Solid(TriMesh),
    HalfSpace(HalfSpace),
}

pub(crate) struct HalfSpace {
    pub(crate) origin: [f64; 3],
    pub(crate) material_outward: [f64; 3],
    pub(crate) bound: HalfSpaceBound,
}

pub(crate) enum HalfSpaceBound {
    Unbounded,
    Polygonal {
        pos_mat: [f64; 16],
        boundary_2d: Vec<[f64; 2]>,
    },
    Boxed {
        min_p: [f64; 3],
        max_p: [f64; 3],
    },
}

pub(crate) fn tessellate_boolean_result<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    bool_depth: usize,
    length_to_meters: f64,
    angle_to_radians: f64,
    config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
    if bool_depth >= MAX_BOOLEAN_DEPTH {
        return Err(GeomError::LimitExceeded {
            kind: "boolean_depth",
            actual: (bool_depth + 1) as u64,
            limit: MAX_BOOLEAN_DEPTH as u64,
        });
    }

    let op_str = req_enum(rec, 0)?;
    let op = match op_str {
        "UNION" => BooleanOp::Union,
        "INTERSECTION" => BooleanOp::Intersection,
        "DIFFERENCE" => BooleanOp::Difference,
        _ => {
            return Err(invalid_geom(
                rec.id,
                &rec.type_name,
                "unsupported IfcBooleanOperator",
            ));
        }
    };

    let first_id = req_entity_ref(rec, 1)?;
    let second_id = req_entity_ref(rec, 2)?;

    let first = eval_boolean_operand(
        reader,
        rec.id,
        first_id,
        bool_depth + 1,
        length_to_meters,
        angle_to_radians,
        config,
    )?;
    let second = eval_boolean_operand(
        reader,
        rec.id,
        second_id,
        bool_depth + 1,
        length_to_meters,
        angle_to_radians,
        config,
    )?;

    match (first, second) {
        (BooleanOperand::Solid(base), BooleanOperand::HalfSpace(hs)) => {
            apply_half_space_op(&base, &hs, op, rec.id, &rec.type_name, config)
        }
        (BooleanOperand::Solid(a), BooleanOperand::Solid(b)) => boolean_csg(&a, &b, op, config),
        (BooleanOperand::HalfSpace(_), _) => Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "FirstOperand of boolean result cannot be an unbounded half-space",
        )),
    }
}

fn eval_boolean_operand<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    operand_id: u64,
    bool_depth: usize,
    length_to_meters: f64,
    angle_to_radians: f64,
    config: &TessellationConfig,
) -> Result<BooleanOperand, GeomError> {
    let rec = reader.read_simple(source_id, operand_id)?;
    match rec.type_name.as_str() {
        "IFCHALFSPACESOLID" => {
            let (origin, material_outward) = read_half_space_base(reader, &rec, length_to_meters)?;
            Ok(BooleanOperand::HalfSpace(HalfSpace {
                origin,
                material_outward,
                bound: HalfSpaceBound::Unbounded,
            }))
        }
        "IFCPOLYGONALBOUNDEDHALFSPACE" => {
            let (origin, material_outward) = read_half_space_base(reader, &rec, length_to_meters)?;
            let pos_id = req_entity_ref(&rec, 2)?;
            let curve_id = req_entity_ref(&rec, 3)?;
            let pos_mat = read_axis2_placement_3d(reader, rec.id, pos_id, length_to_meters)?;
            let raw_2d = read_curve_points_2d(
                reader,
                rec.id,
                curve_id,
                length_to_meters,
                angle_to_radians,
                config.circle_segments,
                config.max_vertices_per_mesh,
            )?;
            let (boundary_2d, _) =
                normalize_and_triangulate_polygon(&raw_2d, rec.id, &rec.type_name)?;
            Ok(BooleanOperand::HalfSpace(HalfSpace {
                origin,
                material_outward,
                bound: HalfSpaceBound::Polygonal {
                    pos_mat,
                    boundary_2d,
                },
            }))
        }
        "IFCBOXEDHALFSPACE" => {
            let (origin, material_outward) = read_half_space_base(reader, &rec, length_to_meters)?;
            let box_id = req_entity_ref(&rec, 2)?;
            let (min_p, max_p) = read_bounding_box(reader, rec.id, box_id, length_to_meters)?;
            Ok(BooleanOperand::HalfSpace(HalfSpace {
                origin,
                material_outward,
                bound: HalfSpaceBound::Boxed { min_p, max_p },
            }))
        }
        "IFCBLOCK" => {
            let mesh = tessellate_ifc_block(reader, &rec, length_to_meters, config)?;
            Ok(BooleanOperand::Solid(mesh))
        }
        "IFCRIGHTCIRCULARCYLINDER" => {
            let mesh = tessellate_ifc_cylinder(reader, &rec, length_to_meters, config)?;
            Ok(BooleanOperand::Solid(mesh))
        }
        _ => {
            let mesh = eval_local_item(
                reader,
                &rec,
                bool_depth,
                length_to_meters,
                angle_to_radians,
                config,
            )?;
            Ok(BooleanOperand::Solid(mesh))
        }
    }
}

fn read_half_space_base<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
) -> Result<([f64; 3], [f64; 3]), GeomError> {
    let surf_id = req_entity_ref(rec, 0)?;
    let agreement = req_bool(rec, 1)?;
    let (origin, plane_normal) = read_plane(reader, rec.id, surf_id, length_to_meters)?;
    // IFC4 IfcHalfSpaceSolid: AgreementFlag = .T. means plane normal points away from half-space
    // material; AgreementFlag = .F. means plane normal points into half-space material.
    let material_outward = if agreement {
        plane_normal
    } else {
        scale3(plane_normal, -1.0)
    };
    Ok((origin, material_outward))
}

pub(crate) fn read_bounding_box<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    box_id: u64,
    length_to_meters: f64,
) -> Result<([f64; 3], [f64; 3]), GeomError> {
    let rec = reader.read_simple(source_id, box_id)?;
    if rec.type_name != "IFCBOUNDINGBOX" {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected IfcBoundingBox",
        ));
    }
    let corner_id = req_entity_ref(&rec, 0)?;
    let corner = scale3(
        read_cartesian_point(reader, rec.id, corner_id)?,
        length_to_meters,
    );
    let dx = req_real(&rec, 1)? * length_to_meters;
    let dy = req_real(&rec, 2)? * length_to_meters;
    let dz = req_real(&rec, 3)? * length_to_meters;
    if !dx.is_finite() || !dy.is_finite() || !dz.is_finite() || dx <= 0.0 || dy <= 0.0 || dz <= 0.0
    {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcBoundingBox dimensions must be finite and positive",
        ));
    }
    Ok((corner, [corner[0] + dx, corner[1] + dy, corner[2] + dz]))
}

fn apply_half_space_op(
    base: &TriMesh,
    hs: &HalfSpace,
    op: BooleanOp,
    entity_id: u64,
    entity_type: &str,
    config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
    if base.is_empty() {
        return Ok(TriMesh::new());
    }
    match &hs.bound {
        HalfSpaceBound::Unbounded => match op {
            BooleanOp::Difference => {
                clip_mesh_with_plane(base, hs.origin, scale3(hs.material_outward, -1.0), config)
            }
            BooleanOp::Intersection => {
                clip_mesh_with_plane(base, hs.origin, hs.material_outward, config)
            }
            BooleanOp::Union => Err(invalid_geom(
                entity_id,
                entity_type,
                "UNION with unbounded IfcHalfSpaceSolid is infinite",
            )),
        },
        HalfSpaceBound::Boxed { min_p, max_p } => {
            let box_mesh = build_axis_box_mesh(*min_p, *max_p);
            let clipped_box =
                clip_mesh_with_plane(&box_mesh, hs.origin, hs.material_outward, config)?;
            boolean_csg(base, &clipped_box, op, config)
        }
        HalfSpaceBound::Polygonal {
            pos_mat,
            boundary_2d,
        } => {
            let inv_pos = inverse_rigid_mat4(*pos_mat);
            let mut z_min = f64::INFINITY;
            let mut z_max = f64::NEG_INFINITY;
            let mut all_inside = true;
            let mut b_min_xy = [f64::INFINITY; 2];
            let mut b_max_xy = [f64::NEG_INFINITY; 2];
            for &p in boundary_2d {
                b_min_xy[0] = b_min_xy[0].min(p[0]);
                b_min_xy[1] = b_min_xy[1].min(p[1]);
                b_max_xy[0] = b_max_xy[0].max(p[0]);
                b_max_xy[1] = b_max_xy[1].max(p[1]);
            }

            let mut a_min_xy = [f64::INFINITY; 2];
            let mut a_max_xy = [f64::NEG_INFINITY; 2];
            for &v in &base.verts {
                let lv = transform_point3(inv_pos, v);
                z_min = z_min.min(lv[2]);
                z_max = z_max.max(lv[2]);
                a_min_xy[0] = a_min_xy[0].min(lv[0]);
                a_min_xy[1] = a_min_xy[1].min(lv[1]);
                a_max_xy[0] = a_max_xy[0].max(lv[0]);
                a_max_xy[1] = a_max_xy[1].max(lv[1]);
                if all_inside && !point_in_polygon_2d([lv[0], lv[1]], boundary_2d) {
                    all_inside = false;
                }
            }

            let margin = (z_max - z_min).max(10.0);
            if a_max_xy[0] < b_min_xy[0] - 1e-7
                || a_min_xy[0] > b_max_xy[0] + 1e-7
                || a_max_xy[1] < b_min_xy[1] - 1e-7
                || a_min_xy[1] > b_max_xy[1] + 1e-7
            {
                return match op {
                    BooleanOp::Difference | BooleanOp::Union => Ok(base.clone()),
                    BooleanOp::Intersection => Ok(TriMesh::new()),
                };
            }

            if all_inside && is_convex_ccw(boundary_2d) && op != BooleanOp::Union {
                let keep_n = match op {
                    BooleanOp::Difference => scale3(hs.material_outward, -1.0),
                    BooleanOp::Intersection => hs.material_outward,
                    BooleanOp::Union => hs.material_outward,
                };
                return clip_mesh_with_plane(base, hs.origin, keep_n, config);
            }

            let (_, cap_tris) =
                normalize_and_triangulate_polygon(boundary_2d, entity_id, entity_type)?;
            let mut prism =
                build_prism_mesh(boundary_2d, &cap_tris, z_min - margin, z_max + margin);
            prism.transform(*pos_mat);
            let clipped_prism =
                clip_mesh_with_plane(&prism, hs.origin, hs.material_outward, config)?;
            boolean_csg(base, &clipped_prism, op, config)
        }
    }
}

fn is_convex_ccw(pts: &[[f64; 2]]) -> bool {
    let n = pts.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let c = pts[(i + 2) % n];
        let cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        if cross < -1e-12 {
            return false;
        }
    }
    true
}

/// Exact plane-mesh clipper keeping `{ x : (x - origin) · keep_outward_normal <= 0 }` with
/// watertight half-edge loop cap triangulation (supporting concave faces and holes).
pub(crate) fn clip_mesh_with_plane(
    mesh: &TriMesh,
    origin: [f64; 3],
    keep_outward_normal: [f64; 3],
    config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
    let Some((min_p, max_p)) = mesh.aabb() else {
        return Ok(TriMesh::new());
    };
    let diag = dist3(min_p, max_p).max(1.0);
    let eps = 1e-9 * diag;

    let dists: Vec<f64> = mesh
        .verts
        .iter()
        .map(|&v| dot3(sub3(v, origin), keep_outward_normal))
        .collect();

    if dists.iter().all(|&d| d <= eps) {
        return Ok(mesh.clone());
    }
    if !dists.iter().any(|&d| d < -eps) {
        return Ok(TriMesh::new());
    }

    let mut out = TriMesh::new();
    let mut kept_tris: Vec<[[f64; 3]; 3]> = Vec::with_capacity(mesh.tris.len());
    let mut kept_on_plane: Vec<[bool; 3]> = Vec::with_capacity(mesh.tris.len());

    let snap = |p: [f64; 3], d: f64| -> [f64; 3] {
        if d.abs() <= eps {
            sub3(p, scale3(keep_outward_normal, d))
        } else {
            p
        }
    };

    for &[i0, i1, i2] in &mesh.tris {
        let raw_pts = [
            mesh.verts[i0 as usize],
            mesh.verts[i1 as usize],
            mesh.verts[i2 as usize],
        ];
        let raw_d = [dists[i0 as usize], dists[i1 as usize], dists[i2 as usize]];
        let pts = [
            snap(raw_pts[0], raw_d[0]),
            snap(raw_pts[1], raw_d[1]),
            snap(raw_pts[2], raw_d[2]),
        ];
        let cls = raw_d.map(|d| {
            if d < -eps {
                -1_i8
            } else if d > eps {
                1_i8
            } else {
                0_i8
            }
        });

        let in_cnt = cls.iter().filter(|&&c| c < 0).count();
        let out_cnt = cls.iter().filter(|&&c| c > 0).count();

        if out_cnt == 0 {
            if in_cnt == 0 {
                // Coplanar triangle lying on the cut plane: keep only if facing outward.
                let fn_v = cross3(sub3(pts[1], pts[0]), sub3(pts[2], pts[0]));
                if dot3(fn_v, keep_outward_normal) > 0.0 {
                    kept_tris.push(pts);
                    kept_on_plane.push([true, true, true]);
                }
            } else {
                kept_tris.push(pts);
                kept_on_plane.push([cls[0] == 0, cls[1] == 0, cls[2] == 0]);
            }
            continue;
        }
        if in_cnt == 0 {
            continue;
        }

        if in_cnt == 1 {
            let start = if cls[0] < 0 {
                0
            } else if cls[1] < 0 {
                1
            } else {
                2
            };
            let a = pts[start];
            let b = pts[(start + 1) % 3];
            let c = pts[(start + 2) % 3];
            let da = raw_d[start];
            let db = raw_d[(start + 1) % 3];
            let dc = raw_d[(start + 2) % 3];
            let cb = cls[(start + 1) % 3];
            let cc = cls[(start + 2) % 3];

            let pb = if cb == 0 { b } else { lerp_plane(a, b, da, db) };
            let pc = if cc == 0 { c } else { lerp_plane(a, c, da, dc) };
            kept_tris.push([a, pb, pc]);
            kept_on_plane.push([false, true, true]);
        } else {
            // in_cnt == 2, out_cnt == 1.
            let out_idx = if cls[0] > 0 {
                0
            } else if cls[1] > 0 {
                1
            } else {
                2
            };
            let a = pts[(out_idx + 1) % 3];
            let b = pts[(out_idx + 2) % 3];
            let c = pts[out_idx];
            let da = raw_d[(out_idx + 1) % 3];
            let db = raw_d[(out_idx + 2) % 3];
            let dc = raw_d[out_idx];

            let pac = lerp_plane(a, c, da, dc);
            let pbc = lerp_plane(b, c, db, dc);
            kept_tris.push([a, b, pbc]);
            kept_on_plane.push([false, false, true]);
            kept_tris.push([a, pbc, pac]);
            kept_on_plane.push([false, true, true]);
        }
    }

    for tri in &kept_tris {
        let cr = cross3(sub3(tri[1], tri[0]), sub3(tri[2], tri[0]));
        if dot3(cr, cr) > 1e-24 {
            out.append_face(tri, &[[0, 1, 2]], config)?;
        }
    }

    // Reconstruct and triangulate the cut cross-section cap via unpaired half-edges on the plane.
    append_plane_cap(
        &kept_tris,
        &kept_on_plane,
        origin,
        keep_outward_normal,
        diag,
        config,
        &mut out,
    )?;
    Ok(out)
}

#[inline]
fn lerp_plane(a: [f64; 3], b: [f64; 3], da: f64, db: f64) -> [f64; 3] {
    let t = (da / (da - db)).clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn append_plane_cap(
    kept_tris: &[[[f64; 3]; 3]],
    kept_on_plane: &[[bool; 3]],
    origin: [f64; 3],
    keep_outward_normal: [f64; 3],
    diag: f64,
    config: &TessellationConfig,
    out: &mut TriMesh,
) -> Result<(), GeomError> {
    let (u_ax, v_ax) = orthonormal_basis_from_normal(keep_outward_normal);
    let snap_tol = 1e-6 * diag.max(1e-3);

    let mut nodes_2d: Vec<[f64; 2]> = Vec::new();
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();

    let mut intern_node = |p3: [f64; 3]| -> usize {
        let rel = sub3(p3, origin);
        let p2 = [dot3(rel, u_ax), dot3(rel, v_ax)];
        let gx = (p2[0] / snap_tol).round() as i64;
        let gy = (p2[1] / snap_tol).round() as i64;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(bucket) = grid.get(&(gx + dx, gy + dy)) {
                    for &nid in bucket {
                        let q = nodes_2d[nid];
                        if (q[0] - p2[0]).hypot(q[1] - p2[1]) <= snap_tol {
                            return nid;
                        }
                    }
                }
            }
        }
        let nid = nodes_2d.len();
        nodes_2d.push(p2);
        grid.entry((gx, gy)).or_default().push(nid);
        nid
    };

    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
    for (tri, on_plane) in kept_tris.iter().zip(kept_on_plane.iter()) {
        for e in 0..3 {
            let e_next = (e + 1) % 3;
            if on_plane[e] && on_plane[e_next] {
                let na = intern_node(tri[e]);
                let nb = intern_node(tri[e_next]);
                if na != nb {
                    *edge_counts.entry((na, nb)).or_insert(0) += 1;
                }
            }
        }
    }

    let mut cap_adj: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut total_cap_edges = 0_usize;
    for (&(na, nb), &cnt_ab) in &edge_counts {
        let cnt_ba = edge_counts.get(&(nb, na)).copied().unwrap_or(0);
        if cnt_ab > cnt_ba {
            let missing = cnt_ab - cnt_ba;
            for _ in 0..missing {
                // Opposite half-edge closes the cut boundary with outward normal `+keep_outward_normal`.
                cap_adj.entry(nb).or_default().push(na);
                total_cap_edges += 1;
            }
        }
    }

    if total_cap_edges < 3 {
        return Ok(());
    }

    let mut loops: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut guard = 0_usize;
    while guard < total_cap_edges + 4 {
        guard += 1;
        let Some(&start) = cap_adj
            .iter()
            .filter(|(_, dsts)| !dsts.is_empty())
            .map(|(k, _)| k)
            .min()
        else {
            break;
        };

        let Some(first_next) = cap_adj.get_mut(&start).and_then(|v| {
            if v.is_empty() {
                None
            } else {
                Some(v.swap_remove(0))
            }
        }) else {
            continue;
        };

        let mut ring_ids = vec![start, first_next];
        let mut prev = start;
        let mut curr = first_next;
        let mut closed = first_next == start;
        let mut step_guard = 0_usize;
        while !closed && step_guard <= total_cap_edges {
            step_guard += 1;
            let Some(next) = pop_next_loop_edge(&mut cap_adj, prev, curr, &nodes_2d) else {
                break;
            };
            if next == start {
                closed = true;
                break;
            }
            ring_ids.push(next);
            prev = curr;
            curr = next;
        }

        if closed && ring_ids.len() >= 3 {
            let ring_2d: Vec<[f64; 2]> = ring_ids.into_iter().map(|id| nodes_2d[id]).collect();
            let area2 = signed_area2(&ring_2d);
            if area2.abs() > 1e-12 * diag * diag {
                loops.push(ring_2d);
            }
        }
    }

    let mut outer_loops: Vec<(Vec<[f64; 2]>, f64)> = Vec::new();
    let mut hole_loops: Vec<Vec<[f64; 2]>> = Vec::new();
    for ring in loops {
        let a2 = signed_area2(&ring);
        if a2 > 0.0 {
            outer_loops.push((ring, a2));
        } else {
            hole_loops.push(ring);
        }
    }

    if outer_loops.is_empty() {
        return Ok(());
    }

    let mut assigned_holes: Vec<Vec<Vec<[f64; 2]>>> = vec![Vec::new(); outer_loops.len()];
    for hole in hole_loops {
        let test_pt = hole[0];
        let mut best_outer = None;
        let mut best_area = f64::INFINITY;
        for (idx, (outer, area)) in outer_loops.iter().enumerate() {
            if *area < best_area && point_in_polygon_2d(test_pt, outer) {
                best_area = *area;
                best_outer = Some(idx);
            }
        }
        if let Some(idx) = best_outer {
            assigned_holes[idx].push(hole);
        }
    }

    for ((outer, _), holes) in outer_loops.into_iter().zip(assigned_holes) {
        let tri_poly = normalize_and_triangulate_polygon_with_holes(
            &outer,
            &holes,
            0,
            "IFCBOOLEANCLIPPINGRESULT",
        )?;
        let cap_3d: Vec<[f64; 3]> = tri_poly
            .points
            .iter()
            .map(|&p2| add3(origin, add3(scale3(u_ax, p2[0]), scale3(v_ax, p2[1]))))
            .collect();
        let cap_tris: Vec<[u32; 3]> = tri_poly
            .tris
            .iter()
            .map(|&[a, b, c]| [a as u32, b as u32, c as u32])
            .collect();
        out.append_face(&cap_3d, &cap_tris, config)?;
    }

    Ok(())
}

fn pop_next_loop_edge(
    cap_adj: &mut HashMap<usize, Vec<usize>>,
    prev: usize,
    curr: usize,
    nodes_2d: &[[f64; 2]],
) -> Option<usize> {
    let dsts = cap_adj.get_mut(&curr)?;
    if dsts.is_empty() {
        return None;
    }
    if dsts.len() == 1 {
        return Some(dsts.swap_remove(0));
    }

    let p_prev = nodes_2d[prev];
    let p_curr = nodes_2d[curr];
    let in_ang = (p_curr[1] - p_prev[1]).atan2(p_curr[0] - p_prev[0]);

    let mut best_pos = 0_usize;
    let mut best_turn = f64::INFINITY;
    for (pos, &cand) in dsts.iter().enumerate() {
        let p_cand = nodes_2d[cand];
        let out_ang = (p_cand[1] - p_curr[1]).atan2(p_cand[0] - p_curr[0]);
        let mut turn = (out_ang - in_ang).rem_euclid(std::f64::consts::TAU);
        if turn < 1e-12 {
            turn = std::f64::consts::TAU;
        }
        if turn < best_turn {
            best_turn = turn;
            best_pos = pos;
        }
    }
    Some(dsts.swap_remove(best_pos))
}

pub(crate) fn build_axis_box_mesh(min_p: [f64; 3], max_p: [f64; 3]) -> TriMesh {
    let [x0, y0, z0] = min_p;
    let [x1, y1, z1] = max_p;
    let verts = vec![
        // -Z bottom
        [x0, y0, z0],
        [x0, y1, z0],
        [x1, y1, z0],
        [x1, y0, z0],
        // +Z top
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
        // -Y front
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y0, z1],
        [x0, y0, z1],
        // +Y back
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y1, z1],
        [x1, y1, z1],
        // -X left
        [x0, y1, z0],
        [x0, y0, z0],
        [x0, y0, z1],
        [x0, y1, z1],
        // +X right
        [x1, y0, z0],
        [x1, y1, z0],
        [x1, y1, z1],
        [x1, y0, z1],
    ];
    let mut tris = Vec::with_capacity(12);
    for f in 0..6_u32 {
        let b = f * 4;
        tris.push([b, b + 1, b + 2]);
        tris.push([b, b + 2, b + 3]);
    }
    TriMesh { verts, tris }
}

fn build_prism_mesh(
    outer: &[[f64; 2]],
    cap_tris: &[[usize; 3]],
    z_min: f64,
    z_max: f64,
) -> TriMesh {
    let n = outer.len();
    let mut verts = Vec::with_capacity(2 * n + 4 * n);
    let mut tris = Vec::with_capacity(2 * cap_tris.len() + 2 * n);

    for &[x, y] in outer {
        verts.push([x, y, z_min]);
    }
    for &[x, y] in outer {
        verts.push([x, y, z_max]);
    }
    for &[a, b, c] in cap_tris {
        let (a, b, c) = (a as u32, b as u32, c as u32);
        tris.push([a, c, b]);
        tris.push([n as u32 + a, n as u32 + b, n as u32 + c]);
    }
    for i in 0..n {
        let j = (i + 1) % n;
        let [xi, yi] = outer[i];
        let [xj, yj] = outer[j];
        let base = verts.len() as u32;
        verts.push([xi, yi, z_min]);
        verts.push([xj, yj, z_min]);
        verts.push([xj, yj, z_max]);
        verts.push([xi, yi, z_max]);
        tris.push([base, base + 1, base + 2]);
        tris.push([base, base + 2, base + 3]);
    }
    TriMesh { verts, tris }
}

fn tessellate_ifc_block<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    _config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
    let pos_id = opt_entity_ref(rec, 0)?;
    let x_len = req_real(rec, 1)? * length_to_meters;
    let y_len = req_real(rec, 2)? * length_to_meters;
    let z_len = req_real(rec, 3)? * length_to_meters;
    if !x_len.is_finite()
        || !y_len.is_finite()
        || !z_len.is_finite()
        || x_len <= 0.0
        || y_len <= 0.0
        || z_len <= 0.0
    {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcBlock dimensions must be finite and positive",
        ));
    }
    let pos = match pos_id {
        Some(id) => read_axis2_placement_3d(reader, rec.id, id, length_to_meters)?,
        None => IDENTITY_MAT4,
    };
    let mut mesh = build_axis_box_mesh([0.0, 0.0, 0.0], [x_len, y_len, z_len]);
    mesh.transform(pos);
    Ok(mesh)
}

fn tessellate_ifc_cylinder<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
    let pos_id = opt_entity_ref(rec, 0)?;
    let height = req_real(rec, 1)? * length_to_meters;
    let radius = req_real(rec, 2)? * length_to_meters;
    if !height.is_finite() || height <= 0.0 || !radius.is_finite() || radius <= 0.0 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcRightCircularCylinder Height and Radius must be finite and positive",
        ));
    }
    let pos = match pos_id {
        Some(id) => read_axis2_placement_3d(reader, rec.id, id, length_to_meters)?,
        None => IDENTITY_MAT4,
    };
    let n = config.circle_segments;
    let step = std::f64::consts::TAU / (n as f64);
    let mut verts = Vec::with_capacity(4 * n);
    let mut tris = Vec::with_capacity(4 * n);

    for i in 0..n {
        let a = step * (i as f64);
        verts.push([radius * a.cos(), radius * a.sin(), 0.0]);
    }
    for i in 0..n {
        let a = step * (i as f64);
        verts.push([radius * a.cos(), radius * a.sin(), height]);
    }
    for i in 1..(n - 1) {
        tris.push([0, (i + 1) as u32, i as u32]);
        tris.push([n as u32, (n + i) as u32, (n + i + 1) as u32]);
    }

    let sb = (2 * n) as u32;
    let st = (3 * n) as u32;
    for i in 0..n {
        let a = step * (i as f64);
        verts.push([radius * a.cos(), radius * a.sin(), 0.0]);
    }
    for i in 0..n {
        let a = step * (i as f64);
        verts.push([radius * a.cos(), radius * a.sin(), height]);
    }
    for i in 0..n {
        let j = (i + 1) % n;
        let bi = sb + i as u32;
        let bj = sb + j as u32;
        let ti = st + i as u32;
        let tj = st + j as u32;
        tris.push([bi, bj, tj]);
        tris.push([bi, tj, ti]);
    }

    let mut mesh = TriMesh { verts, tris };
    mesh.transform(pos);
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use ifcr_schema::build_placement_table_bytes;
    use ifcr_step::{ScanLimits, build_inverse_graph, index_bytes};

    use crate::config::TessellationConfig;
    use crate::mesh::tessellate_products_bytes;
    use crate::step_io::{cross3, dot3};
    use crate::trimesh::TriMesh;

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('bool.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
             FILE_SCHEMA(('IFC4X3_ADD2'));\n\
             ENDSEC;\n\
             DATA;\n\
             {data}\
             ENDSEC;\n\
             END-ISO-10303-21;\n"
        )
        .into_bytes()
    }

    fn chunk_signed_volume(positions: &[f32], indices: &[i32]) -> f64 {
        let mut vol6 = 0.0_f64;
        for tri in indices.as_chunks::<3>().0 {
            let p = |idx: i32| -> [f64; 3] {
                let i = idx as usize * 3;
                [
                    f64::from(positions[i]),
                    f64::from(positions[i + 1]),
                    f64::from(positions[i + 2]),
                ]
            };
            vol6 += dot3(p(tri[0]), cross3(p(tri[1]), p(tri[2])));
        }
        vol6 / 6.0
    }

    fn chunk_to_trimesh(positions: &[f32], indices: &[i32]) -> TriMesh {
        let verts = positions
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| [f64::from(c[0]), f64::from(c[1]), f64::from(c[2])])
            .collect();
        let tris = indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| [c[0] as u32, c[1] as u32, c[2] as u32])
            .collect();
        TriMesh { verts, tris }
    }

    #[test]
    fn half_space_clipping_sloped_wall_and_hollow_pipe_cap_with_hole()
    -> Result<(), Box<dyn std::error::Error>> {
        let limits = ScanLimits::default();
        let config = TessellationConfig {
            circle_segments: 32,
            ..TessellationConfig::default()
        };

        // 1. Wall 4m x 0.4m x 5m clipped by sloped roof plane passing through (0, 0, 3) with
        // normal (-1, 0, 2) and AgreementFlag = .F. (half-space material is on +normal side ->
        // removes z > 3 + 0.5*x -> keeps x in [-2, 2], z in [0, 3 + 0.5*x]).
        // Average height at x=0 is 3.0 -> volume = 4.0 * 0.4 * 3.0 = 4.8 m^3, max_z = 4.0 m.
        let step_wall = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#11 = IFCDIRECTION((0., 0., 1.));\n",
            "#20 = IFCRECTANGLEPROFILEDEF(.AREA., $, $, 4., 0.4);\n",
            "#21 = IFCEXTRUDEDAREASOLID(#20, $, #11, 5.);\n",
            "#30 = IFCCARTESIANPOINT((0., 0., 3.));\n",
            "#31 = IFCDIRECTION((-1., 0., 2.));\n",
            "#32 = IFCDIRECTION((2., 0., 1.));\n",
            "#33 = IFCAXIS2PLACEMENT3D(#30, #31, #32);\n",
            "#34 = IFCPLANE(#33);\n",
            "#35 = IFCHALFSPACESOLID(#34, .F.);\n",
            "#36 = IFCBOOLEANCLIPPINGRESULT(.DIFFERENCE., #21, #35);\n",
            "#37 = IFCSHAPEREPRESENTATION(#10, 'Body', 'Clipping', (#36));\n",
            "#38 = IFCPRODUCTDEFINITIONSHAPE($, $, (#37));\n",
            "#39 = IFCWALL('0000000000000000000039', $, 'SlopedWall', $, $, $, #38, $);\n",
        ));

        let idx = index_bytes(&step_wall, &limits)?;
        let inv = build_inverse_graph(&step_wall, &idx, &limits)?;
        let pl = build_placement_table_bytes(&step_wall, &idx, &limits)?;
        let chunk = tessellate_products_bytes(&step_wall, &idx, &inv, &pl, &config, &limits)?;
        assert_eq!(chunk.element_ids, vec![39]);

        let vol = chunk_signed_volume(&chunk.positions_f32, &chunk.indices_i32);
        assert!((vol - 4.8).abs() < 1e-4, "clipped wall vol={vol}");
        assert!((chunk.aabbs_f32[2] - 0.0).abs() < 1e-5);
        assert!((chunk.aabbs_f32[5] - 4.0).abs() < 1e-5);
        let tm = chunk_to_trimesh(&chunk.positions_f32, &chunk.indices_i32);
        assert!(tm.is_watertight_closed(), "clipped wall must be watertight");

        // 2. Verify AgreementFlag = .T. + INTERSECTION: plane at z=3 with normal +Z and .T.
        // keeps z <= 3 -> volume = 4.0 * 0.4 * 3.0 = 4.8 m^3, max_z = 3.0 m.
        let step_agree_t = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#11 = IFCDIRECTION((0., 0., 1.));\n",
            "#20 = IFCRECTANGLEPROFILEDEF(.AREA., $, $, 4., 0.4);\n",
            "#21 = IFCEXTRUDEDAREASOLID(#20, $, #11, 5.);\n",
            "#30 = IFCCARTESIANPOINT((0., 0., 3.));\n",
            "#33 = IFCAXIS2PLACEMENT3D(#30, #11, $);\n",
            "#34 = IFCPLANE(#33);\n",
            "#35 = IFCHALFSPACESOLID(#34, .T.);\n",
            "#36 = IFCBOOLEANCLIPPINGRESULT(.INTERSECTION., #21, #35);\n",
            "#37 = IFCSHAPEREPRESENTATION(#10, 'Body', 'Clipping', (#36));\n",
            "#38 = IFCPRODUCTDEFINITIONSHAPE($, $, (#37));\n",
            "#39 = IFCWALL('0000000000000000000039', $, 'IntersectWall', $, $, $, #38, $);\n",
        ));
        let t_idx = index_bytes(&step_agree_t, &limits)?;
        let t_inv = build_inverse_graph(&step_agree_t, &t_idx, &limits)?;
        let t_pl = build_placement_table_bytes(&step_agree_t, &t_idx, &limits)?;
        let t_chunk =
            tessellate_products_bytes(&step_agree_t, &t_idx, &t_inv, &t_pl, &config, &limits)?;
        assert!(
            (chunk_signed_volume(&t_chunk.positions_f32, &t_chunk.indices_i32) - 4.8).abs() < 1e-4
        );
        assert!((t_chunk.aabbs_f32[5] - 3.0).abs() < 1e-5);

        // 3. Hollow pipe (R=0.5, r=0.3, z in [0, 4]) clipped diagonally at z=2 by 45-deg plane!
        // Exercises cap triangulation with an inner elliptical hole.
        let step_pipe = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#20 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#21 = IFCCARTESIANPOINT((0., 0., 4.));\n",
            "#22 = IFCPOLYLINE((#20, #21));\n",
            "#23 = IFCSWEPTDISKSOLID(#22, 0.5, 0.3, $, $);\n",
            "#30 = IFCCARTESIANPOINT((0., 0., 2.));\n",
            "#31 = IFCDIRECTION((1., 0., 1.));\n",
            "#32 = IFCDIRECTION((1., 0., -1.));\n",
            "#33 = IFCAXIS2PLACEMENT3D(#30, #31, #32);\n",
            "#34 = IFCPLANE(#33);\n",
            "#35 = IFCHALFSPACESOLID(#34, .F.);\n",
            "#36 = IFCBOOLEANCLIPPINGRESULT(.DIFFERENCE., #23, #35);\n",
            "#37 = IFCSHAPEREPRESENTATION(#10, 'Body', 'Clipping', (#36));\n",
            "#38 = IFCPRODUCTDEFINITIONSHAPE($, $, (#37));\n",
            "#39 = IFCPIPESEGMENT('0000000000000000000039', $, 'CutPipe', $, $, $, #38, $, $);\n",
        ));
        let p_idx = index_bytes(&step_pipe, &limits)?;
        let p_inv = build_inverse_graph(&step_pipe, &p_idx, &limits)?;
        let p_pl = build_placement_table_bytes(&step_pipe, &p_idx, &limits)?;
        let p_chunk =
            tessellate_products_bytes(&step_pipe, &p_idx, &p_inv, &p_pl, &config, &limits)?;
        // Cut plane z + x = 2 is symmetric around z = 2 -> exact half volume of length 4 pipe!
        let expected_half_vol = std::f64::consts::PI * (0.25 - 0.09) * 2.0;
        let actual_pipe_vol = chunk_signed_volume(&p_chunk.positions_f32, &p_chunk.indices_i32);
        assert!(
            (actual_pipe_vol - expected_half_vol).abs() / expected_half_vol < 0.02,
            "clipped hollow pipe vol={actual_pipe_vol} vs {expected_half_vol}"
        );
        let pipe_tm = chunk_to_trimesh(&p_chunk.positions_f32, &p_chunk.indices_i32);
        assert!(
            pipe_tm.is_watertight_closed(),
            "clipped hollow pipe cap with hole must be watertight"
        );

        Ok(())
    }

    #[test]
    fn polygonal_bounded_half_space_and_solid_csg_union_intersection_difference()
    -> Result<(), Box<dyn std::error::Error>> {
        let limits = ScanLimits::default();
        let config = TessellationConfig::default();

        // 1. PolygonalBoundedHalfSpace: notch middle [3..7] of a [0..10] x [0..1] x [0..4] wall down to z=2.5.
        // Full wall vol = 40.0; removed notch = 4 * 1 * 1.5 = 6.0 -> expected vol = 34.0, max_z = 4.0!
        let step_pbhs = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#11 = IFCDIRECTION((0., 0., 1.));\n",
            "#12 = IFCCARTESIANPOINT((5., 0.5, 0.));\n",
            "#13 = IFCAXIS2PLACEMENT3D(#12, $, $);\n",
            "#20 = IFCRECTANGLEPROFILEDEF(.AREA., $, $, 10., 1.);\n",
            "#21 = IFCEXTRUDEDAREASOLID(#20, #13, #11, 4.);\n",
            "#30 = IFCCARTESIANPOINT((0., 0., 2.5));\n",
            "#31 = IFCAXIS2PLACEMENT3D(#30, #11, $);\n",
            "#32 = IFCPLANE(#31);\n",
            "#40 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#41 = IFCAXIS2PLACEMENT3D(#40, $, $);\n",
            "#42 = IFCCARTESIANPOINT((3., -2.));\n",
            "#43 = IFCCARTESIANPOINT((7., -2.));\n",
            "#44 = IFCCARTESIANPOINT((7., 2.));\n",
            "#45 = IFCCARTESIANPOINT((3., 2.));\n",
            "#46 = IFCPOLYLINE((#42, #43, #44, #45, #42));\n",
            "#50 = IFCPOLYGONALBOUNDEDHALFSPACE(#32, .F., #41, #46);\n",
            "#51 = IFCBOOLEANCLIPPINGRESULT(.DIFFERENCE., #21, #50);\n",
            "#52 = IFCSHAPEREPRESENTATION(#10, 'Body', 'Clipping', (#51));\n",
            "#53 = IFCPRODUCTDEFINITIONSHAPE($, $, (#52));\n",
            "#54 = IFCWALL('0000000000000000000054', $, 'NotchedWall', $, $, $, #53, $);\n",
        ));
        let idx = index_bytes(&step_pbhs, &limits)?;
        let inv = build_inverse_graph(&step_pbhs, &idx, &limits)?;
        let pl = build_placement_table_bytes(&step_pbhs, &idx, &limits)?;
        let chunk = tessellate_products_bytes(&step_pbhs, &idx, &inv, &pl, &config, &limits)?;
        let vol = chunk_signed_volume(&chunk.positions_f32, &chunk.indices_i32);
        assert!((vol - 34.0).abs() < 1e-3, "notched wall vol={vol}");
        assert!((chunk.aabbs_f32[5] - 4.0).abs() < 1e-5);

        // 2. Solid-solid CSG: Block A [0..2]^3 (vol 8) and Block B [1..3]^3 (vol 8), overlap [1..2]^3 (vol 1).
        for (op, expected_vol, exp_max_x) in [
            ("UNION", 15.0_f64, 3.0_f32),
            ("INTERSECTION", 1.0_f64, 2.0_f32),
            ("DIFFERENCE", 7.0_f64, 2.0_f32),
        ] {
            let step_csg = wrap_step(&format!(
                "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n\
                 #20 = IFCCARTESIANPOINT((0., 0., 0.));\n\
                 #21 = IFCAXIS2PLACEMENT3D(#20, $, $);\n\
                 #22 = IFCBLOCK(#21, 2., 2., 2.);\n\
                 #23 = IFCCARTESIANPOINT((1., 1., 1.));\n\
                 #24 = IFCAXIS2PLACEMENT3D(#23, $, $);\n\
                 #25 = IFCBLOCK(#24, 2., 2., 2.);\n\
                 #26 = IFCBOOLEANRESULT(.{op}., #22, #25);\n\
                 #27 = IFCSHAPEREPRESENTATION(#10, 'Body', 'CSG', (#26));\n\
                 #28 = IFCPRODUCTDEFINITIONSHAPE($, $, (#27));\n\
                 #29 = IFCBUILDINGELEMENTPROXY('0000000000000000000029', $, 'CSG', $, $, $, #28, $, $);\n"
            ));
            let c_idx = index_bytes(&step_csg, &limits)?;
            let c_inv = build_inverse_graph(&step_csg, &c_idx, &limits)?;
            let c_pl = build_placement_table_bytes(&step_csg, &c_idx, &limits)?;
            let c_chunk =
                tessellate_products_bytes(&step_csg, &c_idx, &c_inv, &c_pl, &config, &limits)?;
            let actual_vol = chunk_signed_volume(&c_chunk.positions_f32, &c_chunk.indices_i32);
            assert!(
                (actual_vol - expected_vol).abs() < 1e-3,
                "CSG {op} vol={actual_vol} vs {expected_vol}"
            );
            assert!((c_chunk.aabbs_f32[3] - exp_max_x).abs() < 1e-4);
        }

        Ok(())
    }
}
