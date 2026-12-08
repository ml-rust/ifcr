use std::collections::{HashMap, VecDeque};
use std::io::{Read, Seek};

use ifcr_step::{EntityRecord, StepValue};

use crate::config::TessellationConfig;
use crate::error::GeomError;
use crate::polygon::triangulate_3d_face_with_holes;
use crate::step_io::{
    EntityReader, cross3, dist3, dot3, invalid_geom, opt_bool, parse_pn_index_at,
    read_cartesian_point, read_point_list_3d_m, req_bool, req_entity_ref, req_entity_ref_list,
    req_list, resolve_face_index, scale3, sub3, value_as_i64,
};
use crate::trimesh::TriMesh;

pub(crate) fn tessellate_faceted_brep<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
    let outer_id = req_entity_ref(rec, 0)?;
    let (mut mesh, _) =
        tessellate_connected_face_set(reader, rec.id, outer_id, length_to_meters, config)?;
    if mesh.is_watertight_closed() && mesh.signed_volume() < 0.0 {
        mesh.flip_winding();
    }

    if rec.type_name == "IFCFACETEDBREPWITHVOIDS" {
        let void_ids = req_entity_ref_list(rec, 1)?;
        for void_id in void_ids {
            let (mut void_mesh, _) =
                tessellate_connected_face_set(reader, rec.id, void_id, length_to_meters, config)?;
            // Void shell normals point into the cavity (negative signed volume).
            if void_mesh.is_watertight_closed() && void_mesh.signed_volume() > 0.0 {
                void_mesh.flip_winding();
            }
            mesh.merge(&void_mesh, config)?;
        }
    }

    Ok(mesh)
}

pub(crate) fn tessellate_surface_model_oriented<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    config: &TessellationConfig,
    prefer_upward_z: bool,
) -> Result<(TriMesh, bool), GeomError> {
    let shell_ids = req_entity_ref_list(rec, 0)?;
    let mut mesh = TriMesh::new();
    let mut open_mesh = TriMesh::new();
    for shell_id in shell_ids {
        let (mut sub, is_closed_type) =
            tessellate_connected_face_set(reader, rec.id, shell_id, length_to_meters, config)?;
        if is_closed_type && sub.is_watertight_closed() {
            if sub.signed_volume() < 0.0 {
                sub.flip_winding();
            }
            mesh.merge(&sub, config)?;
        } else {
            open_mesh.merge(&sub, config)?;
        }
    }
    let normalized = if open_mesh.is_empty() {
        false
    } else {
        let flipped = orient_open_shell_consistent(&mut open_mesh, prefer_upward_z);
        mesh.merge(&open_mesh, config)?;
        flipped
    };
    Ok((mesh, normalized))
}

fn resolve_face_ring(
    vals: &[StepValue],
    entity_id: u64,
    entity_type: &str,
    coords: &[[f64; 3]],
    pn_map: Option<&[usize]>,
) -> Result<Vec<[f64; 3]>, GeomError> {
    let mut ring = Vec::with_capacity(vals.len());
    for val in vals {
        let raw = value_as_i64(val, entity_id, entity_type)?;
        let idx = resolve_face_index(entity_id, raw, coords.len(), pn_map)?;
        ring.push(coords[idx as usize]);
    }
    Ok(ring)
}

fn tessellate_connected_face_set<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    shell_id: u64,
    length_to_meters: f64,
    config: &TessellationConfig,
) -> Result<(TriMesh, bool), GeomError> {
    let shell_rec = reader.read_simple(source_id, shell_id)?;
    let is_closed_type = match shell_rec.type_name.as_str() {
        "IFCCLOSEDSHELL" => true,
        "IFCOPENSHELL" | "IFCCONNECTEDFACESET" => false,
        _ => {
            return Err(invalid_geom(
                shell_rec.id,
                &shell_rec.type_name,
                "expected IfcClosedShell, IfcOpenShell, or IfcConnectedFaceSet",
            ));
        }
    };

    let face_ids = req_entity_ref_list(&shell_rec, 0)?;
    let mut mesh = TriMesh::new();

    for face_id in face_ids {
        let face_rec = reader.read_simple(shell_rec.id, face_id)?;
        if face_rec.type_name != "IFCFACE" && face_rec.type_name != "IFCFACESURFACE" {
            return Err(invalid_geom(
                face_rec.id,
                &face_rec.type_name,
                "expected IfcFace",
            ));
        }

        let bound_ids = req_entity_ref_list(&face_rec, 0)?;
        if bound_ids.is_empty() {
            continue;
        }

        let mut parsed_bounds: Vec<(bool, Vec<[f64; 3]>)> = Vec::with_capacity(bound_ids.len());
        for bound_id in bound_ids {
            let bound_rec = reader.read_simple(face_rec.id, bound_id)?;
            let is_explicit_outer = match bound_rec.type_name.as_str() {
                "IFCFACEOUTERBOUND" => true,
                "IFCFACEBOUND" => false,
                _ => {
                    return Err(invalid_geom(
                        bound_rec.id,
                        &bound_rec.type_name,
                        "expected IfcFaceOuterBound or IfcFaceBound",
                    ));
                }
            };
            let loop_id = req_entity_ref(&bound_rec, 0)?;
            let orientation = req_bool(&bound_rec, 1)?;
            let loop_rec = reader.read_simple(bound_rec.id, loop_id)?;
            if loop_rec.type_name != "IFCPOLYLOOP" {
                continue;
            }
            let pt_ids = req_entity_ref_list(&loop_rec, 0)?;
            if pt_ids.len() < 3 {
                return Err(invalid_geom(
                    loop_rec.id,
                    &loop_rec.type_name,
                    "IfcPolyLoop must contain at least 3 vertices",
                ));
            }
            let mut pts = Vec::with_capacity(pt_ids.len());
            for pt_id in pt_ids {
                let p = read_cartesian_point(reader, loop_rec.id, pt_id)?;
                pts.push(scale3(p, length_to_meters));
            }
            if !orientation {
                pts.reverse();
            }
            parsed_bounds.push((is_explicit_outer, pts));
        }

        if parsed_bounds.is_empty() {
            continue;
        }

        let outer_idx = select_outer_bound(&parsed_bounds);
        let mut outer_3d = Vec::new();
        let mut holes_3d = Vec::with_capacity(parsed_bounds.len().saturating_sub(1));
        for (i, (_, pts)) in parsed_bounds.into_iter().enumerate() {
            if i == outer_idx {
                outer_3d = pts;
            } else {
                holes_3d.push(pts);
            }
        }

        if let Some((face_verts, face_tris)) =
            triangulate_3d_face_with_holes(&outer_3d, &holes_3d, face_rec.id, &face_rec.type_name)?
        {
            mesh.append_face(&face_verts, &face_tris, config)?;
        }
    }

    Ok((mesh, is_closed_type))
}

fn select_outer_bound(bounds: &[(bool, Vec<[f64; 3]>)]) -> usize {
    if let Some(pos) = bounds.iter().position(|(is_outer, _)| *is_outer) {
        return pos;
    }
    let mut best_idx = 0_usize;
    let mut best_area2 = -1.0_f64;
    for (idx, (_, pts)) in bounds.iter().enumerate() {
        let area2 = polygon_area_3d_sq(pts);
        if area2 > best_area2 {
            best_area2 = area2;
            best_idx = idx;
        }
    }
    best_idx
}

fn polygon_area_3d_sq(pts: &[[f64; 3]]) -> f64 {
    let Some(&origin) = pts.first() else {
        return 0.0;
    };
    let mut sum = [0.0_f64; 3];
    for i in 0..pts.len() {
        let a = sub3(pts[i], origin);
        let b = sub3(pts[(i + 1) % pts.len()], origin);
        let c = cross3(a, b);
        sum[0] += c[0];
        sum[1] += c[1];
        sum[2] += c[2];
    }
    dot3(sum, sum)
}

pub(crate) fn tessellate_polygonal_face_set_oriented<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    config: &TessellationConfig,
    prefer_upward_z: bool,
) -> Result<(TriMesh, bool), GeomError> {
    let coords_id = req_entity_ref(rec, 0)?;
    let coords = read_point_list_3d_m(
        reader,
        rec.id,
        coords_id,
        length_to_meters,
        config.max_vertices_per_mesh,
    )?;
    let closed = opt_bool(rec, 1)?;
    let face_ids = req_entity_ref_list(rec, 2)?;
    let pn_map = parse_pn_index_at(rec, 3, coords.len())?;

    let mut mesh = TriMesh::new();

    for face_id in face_ids {
        let face_rec = reader.read_simple(rec.id, face_id)?;
        let (outer_vals, void_lists): (&[StepValue], &[StepValue]) =
            match face_rec.type_name.as_str() {
                "IFCINDEXEDPOLYGONALFACE" => (req_list(&face_rec, 0)?, &[]),
                "IFCINDEXEDPOLYGONALFACEWITHVOIDS" => {
                    (req_list(&face_rec, 0)?, req_list(&face_rec, 1)?)
                }
                _ => {
                    return Err(invalid_geom(
                        face_rec.id,
                        &face_rec.type_name,
                        "expected IfcIndexedPolygonalFace or IfcIndexedPolygonalFaceWithVoids",
                    ));
                }
            };

        if outer_vals.len() < 3 {
            return Err(invalid_geom(
                face_rec.id,
                &face_rec.type_name,
                "CoordIndex face boundary must contain at least 3 indices",
            ));
        }

        let outer_3d = resolve_face_ring(
            outer_vals,
            face_rec.id,
            &face_rec.type_name,
            &coords,
            pn_map.as_deref(),
        )?;

        let mut holes_3d = Vec::with_capacity(void_lists.len());
        for void_item in void_lists {
            let StepValue::List(hole_vals) = void_item else {
                return Err(invalid_geom(
                    face_rec.id,
                    &face_rec.type_name,
                    "InnerCoordIndices entry must be an index list",
                ));
            };
            if hole_vals.len() < 3 {
                return Err(invalid_geom(
                    face_rec.id,
                    &face_rec.type_name,
                    "InnerCoordIndices loop must contain at least 3 indices",
                ));
            }
            holes_3d.push(resolve_face_ring(
                hole_vals,
                face_rec.id,
                &face_rec.type_name,
                &coords,
                pn_map.as_deref(),
            )?);
        }

        if let Some((face_verts, face_tris)) =
            triangulate_3d_face_with_holes(&outer_3d, &holes_3d, face_rec.id, &face_rec.type_name)?
        {
            mesh.append_face(&face_verts, &face_tris, config)?;
        }
    }

    let normalized = if closed == Some(true) {
        if mesh.is_watertight_closed() && mesh.signed_volume() < 0.0 {
            mesh.flip_winding();
        }
        false
    } else {
        orient_open_shell_consistent(&mut mesh, prefer_upward_z)
    };

    Ok((mesh, normalized))
}

/// Normalizes triangle winding on an open-shell [`TriMesh`] using edge-adjacency BFS across
/// manifold edges so every connected component shares consistent orientation.
///
/// When `prefer_upward_z` is `true` (e.g. for `IfcRoof` or `IfcSlab` open shells), components
/// whose area-weighted average normal points downward (`z < 0`) are flipped upward (`+Z`).
/// Returns `true` if any triangle winding was modified.
pub fn orient_open_shell_consistent(mesh: &mut TriMesh, prefer_upward_z: bool) -> bool {
    if mesh.tris.is_empty() || mesh.verts.is_empty() {
        return false;
    }
    let flipped = bfs_orient_manifold_edges(mesh, prefer_upward_z);
    let mut changed = false;
    for (tri, do_flip) in mesh.tris.iter_mut().zip(flipped) {
        if do_flip {
            tri.swap(1, 2);
            changed = true;
        }
    }
    changed
}

#[derive(Clone, Copy)]
enum EdgeIncident {
    One((usize, bool)),
    Two((usize, bool), (usize, bool)),
    NonManifold,
}

fn bfs_orient_manifold_edges(mesh: &TriMesh, prefer_upward_z: bool) -> Vec<bool> {
    let n_tris = mesh.tris.len();
    let mut flipped = vec![false; n_tris];
    let Some((min_p, max_p)) = mesh.aabb() else {
        return flipped;
    };
    let diag = dist3(min_p, max_p).max(1.0);
    let snap_tol = 1e-6 * diag;
    let canon = canonicalize_vertices(&mesh.verts, snap_tol);

    let mut tri_edges: Vec<[((usize, usize), bool); 3]> = Vec::with_capacity(n_tris);
    let mut degenerate = vec![false; n_tris];
    let mut edge_tris: HashMap<(usize, usize), EdgeIncident> = HashMap::with_capacity(n_tris * 2);

    for (t_idx, &[i0, i1, i2]) in mesh.tris.iter().enumerate() {
        let Some(&c0) = canon.get(i0 as usize) else {
            degenerate[t_idx] = true;
            tri_edges.push([((0, 0), false); 3]);
            continue;
        };
        let Some(&c1) = canon.get(i1 as usize) else {
            degenerate[t_idx] = true;
            tri_edges.push([((0, 0), false); 3]);
            continue;
        };
        let Some(&c2) = canon.get(i2 as usize) else {
            degenerate[t_idx] = true;
            tri_edges.push([((0, 0), false); 3]);
            continue;
        };
        if c0 == c1 || c1 == c2 || c2 == c0 {
            degenerate[t_idx] = true;
            tri_edges.push([((0, 0), false); 3]);
            continue;
        }
        let pairs = [(c0, c1), (c1, c2), (c2, c0)];
        let mut edges = [((0, 0), false); 3];
        for (e, &(a, b)) in pairs.iter().enumerate() {
            let (key, forward) = if a < b {
                ((a, b), true)
            } else {
                ((b, a), false)
            };
            edges[e] = (key, forward);
            edge_tris
                .entry(key)
                .and_modify(|slot| {
                    *slot = match *slot {
                        EdgeIncident::One(first) => EdgeIncident::Two(first, (t_idx, forward)),
                        EdgeIncident::Two(..) | EdgeIncident::NonManifold => {
                            EdgeIncident::NonManifold
                        }
                    };
                })
                .or_insert(EdgeIncident::One((t_idx, forward)));
        }
        tri_edges.push(edges);
    }

    let mut visited = vec![false; n_tris];
    let mut queue = VecDeque::new();

    for seed in 0..n_tris {
        if visited[seed] || degenerate[seed] {
            continue;
        }
        visited[seed] = true;
        flipped[seed] = false;
        queue.push_back(seed);
        let mut comp = vec![seed];

        while let Some(u) = queue.pop_front() {
            let u_flip = flipped[u];
            for &(key, u_forward) in &tri_edges[u] {
                let u_eff = u_forward ^ u_flip;
                let Some(&EdgeIncident::Two(e0, e1)) = edge_tris.get(&key) else {
                    continue;
                };
                for (v, v_forward) in [e0, e1] {
                    if v == u || visited[v] || degenerate[v] {
                        continue;
                    }
                    visited[v] = true;
                    flipped[v] = v_forward == u_eff;
                    queue.push_back(v);
                    comp.push(v);
                }
            }
        }

        let mut area_vec_sum = [0.0_f64; 3];
        let mut total_area2 = 0.0_f64;
        let mut flipped_area2 = 0.0_f64;
        let mut unflipped_area2 = 0.0_f64;

        for &t in &comp {
            let [i0, i1, i2] = mesh.tris[t];
            let p0 = mesh.verts[i0 as usize];
            let p1 = mesh.verts[i1 as usize];
            let p2 = mesh.verts[i2 as usize];
            let mut cr = cross3(sub3(p1, p0), sub3(p2, p0));
            let mag = dot3(cr, cr).sqrt();
            total_area2 += mag;
            if flipped[t] {
                cr = [-cr[0], -cr[1], -cr[2]];
                flipped_area2 += mag;
            } else {
                unflipped_area2 += mag;
            }
            area_vec_sum[0] += cr[0];
            area_vec_sum[1] += cr[1];
            area_vec_sum[2] += cr[2];
        }

        let invert_comp =
            if prefer_upward_z && area_vec_sum[2].abs() > 1e-12 * total_area2.max(1e-24) {
                area_vec_sum[2] < 0.0
            } else {
                flipped_area2 > unflipped_area2 + 1e-15 * total_area2
            };

        if invert_comp {
            for &t in &comp {
                flipped[t] = !flipped[t];
            }
        }
    }

    flipped
}

fn canonicalize_vertices(verts: &[[f64; 3]], snap_tol: f64) -> Vec<usize> {
    let cell = snap_tol.max(1e-12);
    let mut reps: Vec<[f64; 3]> = Vec::with_capacity(verts.len());
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::with_capacity(verts.len());
    let mut canon = Vec::with_capacity(verts.len());

    for &p in verts {
        let gx = (p[0] / cell).round() as i64;
        let gy = (p[1] / cell).round() as i64;
        let gz = (p[2] / cell).round() as i64;
        let mut found = None;
        'search: for dx in -1..=1 {
            let Some(nx) = gx.checked_add(dx) else {
                continue;
            };
            for dy in -1..=1 {
                let Some(ny) = gy.checked_add(dy) else {
                    continue;
                };
                for dz in -1..=1 {
                    let Some(nz) = gz.checked_add(dz) else {
                        continue;
                    };
                    if let Some(bucket) = grid.get(&(nx, ny, nz)) {
                        for &cid in bucket {
                            if dist3(reps[cid], p) <= cell {
                                found = Some(cid);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let cid = match found {
            Some(id) => id,
            None => {
                let id = reps.len();
                reps.push(p);
                grid.entry((gx, gy, gz)).or_default().push(id);
                id
            }
        };
        canon.push(cid);
    }

    canon
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use ifcr_schema::build_placement_table_bytes;
    use ifcr_step::{ScanLimits, build_inverse_graph, index_bytes};

    use crate::config::TessellationConfig;
    use crate::error::GeomError;
    use crate::mesh::{tessellate_products_bytes, tessellate_products_reader};
    use crate::step_io::{cross3, dot3, sub3};

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('brep.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
             FILE_SCHEMA(('IFC4X3_ADD2'));\n\
             ENDSEC;\n\
             DATA;\n\
             {data}\
             ENDSEC;\n\
             END-ISO-10303-21;\n"
        )
        .into_bytes()
    }

    fn signed_volume_from_chunk(positions: &[f32], indices: &[i32]) -> f64 {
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
            let a = p(tri[0]);
            let b = p(tri[1]);
            let c = p(tri[2]);
            vol6 += dot3(a, cross3(b, c));
        }
        vol6 / 6.0
    }

    fn total_surface_area(positions: &[f32], indices: &[i32]) -> f64 {
        let mut area2 = 0.0_f64;
        for tri in indices.as_chunks::<3>().0 {
            let p = |idx: i32| -> [f64; 3] {
                let i = idx as usize * 3;
                [
                    f64::from(positions[i]),
                    f64::from(positions[i + 1]),
                    f64::from(positions[i + 2]),
                ]
            };
            let a = p(tri[0]);
            let b = p(tri[1]);
            let c = p(tri[2]);
            let cr = cross3(sub3(b, a), sub3(c, a));
            area2 += dot3(cr, cr).sqrt();
        }
        0.5 * area2
    }

    #[test]
    fn tessellates_faceted_brep_box_with_orientation_and_face_holes()
    -> Result<(), Box<dyn std::error::Error>> {
        // 2m x 3m x 4m box via IfcFacetedBrep (including one reversed Orientation = .F. face
        // and one face with an inner rectangular hole).
        let step = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'Brep', $, $, $, $, (#10), #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n",
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            // Cube vertices (0,0,0)..(2,3,4).
            "#20 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#21 = IFCCARTESIANPOINT((2., 0., 0.));\n",
            "#22 = IFCCARTESIANPOINT((2., 3., 0.));\n",
            "#23 = IFCCARTESIANPOINT((0., 3., 0.));\n",
            "#24 = IFCCARTESIANPOINT((0., 0., 4.));\n",
            "#25 = IFCCARTESIANPOINT((2., 0., 4.));\n",
            "#26 = IFCCARTESIANPOINT((2., 3., 4.));\n",
            "#27 = IFCCARTESIANPOINT((0., 3., 4.));\n",
            // Bottom (-Z) given CCW (+Z) with Orientation=.F. -> flips to outward -Z!
            "#30 = IFCPOLYLOOP((#20, #21, #22, #23));\n",
            "#31 = IFCFACEOUTERBOUND(#30, .F.);\n",
            "#32 = IFCFACE((#31));\n",
            // Top (+Z)
            "#33 = IFCPOLYLOOP((#24, #25, #26, #27));\n",
            "#34 = IFCFACEOUTERBOUND(#33, .T.);\n",
            "#35 = IFCFACE((#34));\n",
            // Front (-Y)
            "#36 = IFCPOLYLOOP((#20, #21, #25, #24));\n",
            "#37 = IFCFACEOUTERBOUND(#36, .T.);\n",
            "#38 = IFCFACE((#37));\n",
            // Back (+Y)
            "#39 = IFCPOLYLOOP((#22, #23, #27, #26));\n",
            "#40 = IFCFACEOUTERBOUND(#39, .T.);\n",
            "#41 = IFCFACE((#40));\n",
            // Left (-X)
            "#42 = IFCPOLYLOOP((#23, #20, #24, #27));\n",
            "#43 = IFCFACEOUTERBOUND(#42, .T.);\n",
            "#44 = IFCFACE((#43));\n",
            // Right (+X)
            "#45 = IFCPOLYLOOP((#21, #22, #26, #25));\n",
            "#46 = IFCFACEOUTERBOUND(#45, .T.);\n",
            "#47 = IFCFACE((#46));\n",
            "#50 = IFCCLOSEDSHELL((#32, #35, #38, #41, #44, #47));\n",
            "#51 = IFCFACETEDBREP(#50);\n",
            "#52 = IFCSHAPEREPRESENTATION(#10, 'Body', 'Brep', (#51));\n",
            "#53 = IFCPRODUCTDEFINITIONSHAPE($, $, (#52));\n",
            "#54 = IFCBUILDINGELEMENTPROXY('0000000000000000000054', $, 'Cube', $, $, $, #53, $, $);\n",
            // Single planar face 4m x 4m with 2m x 1m inner hole -> area = 16 - 2 = 14 m^2.
            "#60 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#61 = IFCCARTESIANPOINT((4., 0., 0.));\n",
            "#62 = IFCCARTESIANPOINT((4., 4., 0.));\n",
            "#63 = IFCCARTESIANPOINT((0., 4., 0.));\n",
            "#64 = IFCCARTESIANPOINT((1., 1., 0.));\n",
            "#65 = IFCCARTESIANPOINT((3., 1., 0.));\n",
            "#66 = IFCCARTESIANPOINT((3., 2., 0.));\n",
            "#67 = IFCCARTESIANPOINT((1., 2., 0.));\n",
            "#70 = IFCPOLYLOOP((#60, #61, #62, #63));\n",
            "#71 = IFCPOLYLOOP((#64, #65, #66, #67));\n",
            "#72 = IFCFACEOUTERBOUND(#70, .T.);\n",
            "#73 = IFCFACEBOUND(#71, .T.);\n",
            "#74 = IFCFACE((#72, #73));\n",
            "#75 = IFCCLOSEDSHELL((#74));\n",
            "#76 = IFCFACETEDBREP(#75);\n",
            "#77 = IFCSHAPEREPRESENTATION(#10, 'Body', 'Brep', (#76));\n",
            "#78 = IFCPRODUCTDEFINITIONSHAPE($, $, (#77));\n",
            "#79 = IFCWALL('0000000000000000000079', $, 'HoledFace', $, $, $, #78, $);\n",
        ));

        let limits = ScanLimits::default();
        let index = index_bytes(&step, &limits)?;
        let inverse = build_inverse_graph(&step, &index, &limits)?;
        let placements = build_placement_table_bytes(&step, &index, &limits)?;
        let config = TessellationConfig::default();

        let chunk_b =
            tessellate_products_bytes(&step, &index, &inverse, &placements, &config, &limits)?;
        let chunk_r = tessellate_products_reader(
            &mut Cursor::new(&step),
            &index,
            &inverse,
            &placements,
            &config,
            &limits,
        )?;
        assert_eq!(chunk_b, chunk_r);
        assert_eq!(chunk_b.element_ids, vec![54, 79]);

        // Cube: 6 faces * 4 verts = 24 verts, 12 tris.
        // Holed face: 4 outer + 4 inner = 8 verts, 8 tris.
        assert_eq!(chunk_b.vertex_count(), 24 + 8);
        assert_eq!(chunk_b.triangle_count(), 12 + 8);

        // Cube signed volume must equal +24.0 m^3 (verifies outward normal winding).
        let cube_vol = signed_volume_from_chunk(&chunk_b.positions_f32, &chunk_b.indices_i32[..36]);
        assert!((cube_vol - 24.0).abs() < 1e-4, "cube_vol={cube_vol}");

        // Holed face area must equal 14.0 m^2.
        let holed_area = total_surface_area(&chunk_b.positions_f32, &chunk_b.indices_i32[36..]);
        assert!((holed_area - 14.0).abs() < 1e-4, "holed_area={holed_area}");

        // Cube AABB = [0,0,0]..[2,3,4].
        assert!((chunk_b.aabbs_f32[0] - 0.0).abs() < 1e-6);
        assert!((chunk_b.aabbs_f32[3] - 2.0).abs() < 1e-6);
        assert!((chunk_b.aabbs_f32[4] - 3.0).abs() < 1e-6);
        assert!((chunk_b.aabbs_f32[5] - 4.0).abs() < 1e-6);

        Ok(())
    }

    #[test]
    fn tessellates_polygonal_face_set_with_voids_pn_index_and_bounds_check()
    -> Result<(), Box<dyn std::error::Error>> {
        // 10m x 10m square in Z=0 with 4m x 4m void, plus PnIndex remapping and unused point #1.
        let step = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#20 = IFCCARTESIANPOINTLIST3D((\n",
            "  (999., 999., 999.),\n",
            "  (0., 0., 0.), (10., 0., 0.), (10., 10., 0.), (0., 10., 0.),\n",
            "  (3., 3., 0.), (7., 3., 0.), (7., 7., 0.), (3., 7., 0.)\n",
            "));\n",
            "#21 = IFCINDEXEDPOLYGONALFACEWITHVOIDS((1, 2, 3, 4), ((5, 6, 7, 8)));\n",
            "#22 = IFCPOLYGONALFACESET(#20, .F., (#21), (2, 3, 4, 5, 6, 7, 8, 9));\n",
            "#23 = IFCSHAPEREPRESENTATION(#10, 'Body', 'Tessellation', (#22));\n",
            "#24 = IFCPRODUCTDEFINITIONSHAPE($, $, (#23));\n",
            "#25 = IFCSLAB('0000000000000000000025', $, 'PFS', $, $, $, #24, $);\n",
        ));

        let limits = ScanLimits::default();
        let index = index_bytes(&step, &limits)?;
        let inverse = build_inverse_graph(&step, &index, &limits)?;
        let placements = build_placement_table_bytes(&step, &index, &limits)?;
        let config = TessellationConfig::default();

        let chunk =
            tessellate_products_bytes(&step, &index, &inverse, &placements, &config, &limits)?;
        assert_eq!(chunk.element_ids, vec![25]);
        // Area = 100 - 16 = 84 m^2; unused point (999, 999, 999) must NOT enter AABB.
        let area = total_surface_area(&chunk.positions_f32, &chunk.indices_i32);
        assert!((area - 84.0).abs() < 1e-4, "area={area}");
        assert!((chunk.aabbs_f32[0] - 0.0).abs() < 1e-6);
        assert!((chunk.aabbs_f32[3] - 10.0).abs() < 1e-6);
        assert!((chunk.aabbs_f32[4] - 10.0).abs() < 1e-6);
        assert!((chunk.aabbs_f32[5] - 0.0).abs() < 1e-6);

        // Out-of-bounds index in IFCINDEXEDPOLYGONALFACE must error cleanly.
        let bad_step = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#20 = IFCCARTESIANPOINTLIST3D(((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)));\n",
            "#21 = IFCINDEXEDPOLYGONALFACE((1, 2, 5));\n",
            "#22 = IFCPOLYGONALFACESET(#20, .F., (#21), $);\n",
            "#23 = IFCSHAPEREPRESENTATION(#10, 'Body', 'Tessellation', (#22));\n",
            "#24 = IFCPRODUCTDEFINITIONSHAPE($, $, (#23));\n",
            "#25 = IFCSLAB('0000000000000000000025', $, 'BadPFS', $, $, $, #24, $);\n",
        ));
        let b_idx = index_bytes(&bad_step, &limits)?;
        let b_inv = build_inverse_graph(&bad_step, &b_idx, &limits)?;
        let b_pl = build_placement_table_bytes(&bad_step, &b_idx, &limits)?;
        assert!(matches!(
            tessellate_products_bytes(&bad_step, &b_idx, &b_inv, &b_pl, &config, &limits),
            Err(GeomError::IndexOutOfBounds {
                entity_id: 21,
                index: 5,
                len: 3
            })
        ));

        Ok(())
    }

    #[test]
    fn inverted_winding_open_shell_roof_normalizes_upward_z()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::orient_open_shell_consistent;
        use crate::diagnostics::DiagnosticReason;
        use crate::mesh::tessellate_products_with_report_bytes;
        use crate::trimesh::TriMesh;

        // Direct unit test: gable roof with one downward (-Z) slope and one inverted slope.
        let mut roof_mesh = TriMesh {
            verts: vec![
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 1.0],
                [2.0, 4.0, 1.0],
                [0.0, 4.0, 0.0],
                [4.0, 0.0, 0.0],
                [4.0, 4.0, 0.0],
            ],
            tris: vec![
                // Left slope pointing downward (-Z)
                [0, 2, 1],
                [0, 3, 2],
                // Right slope: one downward, one upward (mixed winding)
                [1, 2, 5],
                [1, 4, 5],
            ],
        };
        assert!(orient_open_shell_consistent(&mut roof_mesh, true));
        let mut avg_nz = 0.0_f64;
        for &[i0, i1, i2] in &roof_mesh.tris {
            let cr = cross3(
                sub3(roof_mesh.verts[i1 as usize], roof_mesh.verts[i0 as usize]),
                sub3(roof_mesh.verts[i2 as usize], roof_mesh.verts[i0 as usize]),
            );
            assert!(
                cr[2] > 0.0,
                "every roof triangle normal must point +Z, got {cr:?}"
            );
            avg_nz += cr[2];
        }
        avg_nz /= roof_mesh.tris.len() as f64;
        assert!(avg_nz > 0.0);
        // Second call must report no further modification.
        assert!(!orient_open_shell_consistent(&mut roof_mesh, true));

        // End-to-end IfcRoof with inverted IfcPolygonalFaceSet (Closed=.F.) and
        // inverted IfcFaceBasedSurfaceModel.
        let step = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            // Roof 1: IfcPolygonalFaceSet with CW (downward -Z) winding and Closed=.F.
            "#20 = IFCCARTESIANPOINTLIST3D(((0., 0., 3.), (0., 4., 3.), (4., 4., 3.), (4., 0., 3.)));\n",
            "#21 = IFCINDEXEDPOLYGONALFACE((1, 2, 3, 4));\n",
            "#22 = IFCPOLYGONALFACESET(#20, .F., (#21), $);\n",
            "#23 = IFCSHAPEREPRESENTATION(#10, 'Body', 'Tessellation', (#22));\n",
            "#24 = IFCPRODUCTDEFINITIONSHAPE($, $, (#23));\n",
            "#25 = IFCROOF('0000000000000000000025', $, 'InvertedRoofPFS', $, $, $, #24, $, $);\n",
            // Roof 2: IfcFaceBasedSurfaceModel with downward (-Z) winding.
            "#30 = IFCCARTESIANPOINT((10., 0., 3.));\n",
            "#31 = IFCCARTESIANPOINT((10., 4., 3.));\n",
            "#32 = IFCCARTESIANPOINT((14., 4., 3.));\n",
            "#33 = IFCCARTESIANPOINT((14., 0., 3.));\n",
            "#34 = IFCPOLYLOOP((#30, #31, #32, #33));\n",
            "#35 = IFCFACEOUTERBOUND(#34, .T.);\n",
            "#36 = IFCFACE((#35));\n",
            "#37 = IFCCONNECTEDFACESET((#36));\n",
            "#38 = IFCFACEBASEDSURFACEMODEL((#37));\n",
            "#39 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SurfaceModel', (#38));\n",
            "#40 = IFCPRODUCTDEFINITIONSHAPE($, $, (#39));\n",
            "#41 = IFCROOF('0000000000000000000041', $, 'InvertedRoofFBSM', $, $, $, #40, $, $);\n",
        ));

        let limits = ScanLimits::default();
        let idx = index_bytes(&step, &limits)?;
        let inv = build_inverse_graph(&step, &idx, &limits)?;
        let pl = build_placement_table_bytes(&step, &idx, &limits)?;
        let (chunk, report) = tessellate_products_with_report_bytes(
            &step,
            &idx,
            &inv,
            &pl,
            &TessellationConfig::default(),
            &limits,
        )?;

        assert_eq!(chunk.element_ids, vec![25, 41]);
        let avg_normal_z: f64 = chunk
            .normals_f32
            .as_chunks::<3>()
            .0
            .iter()
            .map(|n| f64::from(n[2]))
            .sum::<f64>()
            / (chunk.vertex_count() as f64);
        assert!(avg_normal_z > 0.9, "average_normal_z={avg_normal_z}");
        assert_eq!(
            report
                .entries
                .iter()
                .filter(|e| e.reason == DiagnosticReason::WindingNormalized)
                .count(),
            2
        );

        Ok(())
    }
}
