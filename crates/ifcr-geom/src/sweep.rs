use std::io::{Read, Seek};

use ifcr_step::EntityRecord;

use crate::config::TessellationConfig;
use crate::curve::{read_curve_segments_3d, trim_curve_segments};
use crate::error::GeomError;
use crate::profile::{SweptProfile2D, read_swept_profile_2d};
use crate::step_io::{
    DIR_EPS, EntityReader, IDENTITY_MAT4, add3, cross3, dist3, dot3, invalid_geom, normalize3,
    opt_entity_ref, opt_real, orthonormal_basis_from_normal, read_axis1_placement,
    read_axis2_placement_3d, req_entity_ref, req_real, rodrigues_rotate, scale3, sub3,
};
use crate::trimesh::TriMesh;

pub(crate) fn tessellate_swept_disk_solid<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    angle_to_radians: f64,
    config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
    let curve_id = req_entity_ref(rec, 0)?;
    let radius_raw = req_real(rec, 1)?;
    let inner_raw = opt_real(rec, 2)?;
    let start_param = opt_real(rec, 3)?;
    let end_param = opt_real(rec, 4)?;
    let fillet_raw = if rec.type_name == "IFCSWEPTDISKSOLIDPOLYGONAL" {
        opt_real(rec, 5)?
    } else {
        None
    };

    if !radius_raw.is_finite() || radius_raw <= 0.0 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcSweptDiskSolid Radius must be finite and positive",
        ));
    }
    let outer_r = radius_raw * length_to_meters;
    let inner_r = match inner_raw {
        Some(r) => {
            if !r.is_finite() || r <= 0.0 || r >= radius_raw {
                return Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "IfcSweptDiskSolid InnerRadius must satisfy 0 < InnerRadius < Radius",
                ));
            }
            Some(r * length_to_meters)
        }
        None => None,
    };

    let (segments, max_param) = read_curve_segments_3d(
        reader,
        rec.id,
        curve_id,
        length_to_meters,
        angle_to_radians,
        config.circle_segments,
        config.max_vertices_per_mesh,
    )?;
    let (mut pts, is_trimmed) = trim_curve_segments(
        &segments,
        max_param,
        start_param,
        end_param,
        rec.id,
        &rec.type_name,
    )?;

    if let Some(fr_raw) = fillet_raw {
        if !fr_raw.is_finite() || fr_raw < 0.0 {
            return Err(invalid_geom(
                rec.id,
                &rec.type_name,
                "IfcSweptDiskSolidPolygonal FilletRadius must be finite and non-negative",
            ));
        }
        if fr_raw > 0.0 && pts.len() >= 3 {
            pts = apply_polyline_fillets(&pts, fr_raw * length_to_meters, config.circle_segments);
        }
    }

    let closed_loop = !is_trimmed && pts.len() >= 3 && dist3(pts[0], pts[pts.len() - 1]) <= 1e-9;
    sweep_disk_along_polyline(
        &pts,
        outer_r,
        inner_r,
        closed_loop,
        config,
        rec.id,
        &rec.type_name,
    )
}

fn apply_polyline_fillets(
    pts: &[[f64; 3]],
    fillet_r: f64,
    circle_segments: usize,
) -> Vec<[f64; 3]> {
    if pts.len() < 3 || fillet_r <= DIR_EPS {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len() * 2);
    out.push(pts[0]);

    for i in 1..(pts.len() - 1) {
        let prev = pts[i - 1];
        let curr = pts[i];
        let next = pts[i + 1];
        let len_in = dist3(curr, prev);
        let len_out = dist3(next, curr);
        let Some(u_in) = normalize3(sub3(prev, curr)) else {
            continue;
        };
        let Some(u_out) = normalize3(sub3(next, curr)) else {
            continue;
        };
        let cos_ang = dot3(u_in, u_out).clamp(-1.0, 1.0);
        if cos_ang <= -0.9999 || cos_ang >= 0.9999 {
            out.push(curr);
            continue;
        }
        let half_ang = 0.5 * cos_ang.acos();
        let tan_half = half_ang.tan();
        if tan_half <= 1e-6 {
            out.push(curr);
            continue;
        }
        let max_trim = 0.45 * len_in.min(len_out);
        let trim = (fillet_r / tan_half).min(max_trim);
        let eff_r = trim * tan_half;
        if eff_r <= DIR_EPS {
            out.push(curr);
            continue;
        }
        let t_start = add3(curr, scale3(u_in, trim));
        let t_end = add3(curr, scale3(u_out, trim));
        let Some(bisector) = normalize3(add3(u_in, u_out)) else {
            out.push(curr);
            continue;
        };
        let center_dist = eff_r / half_ang.sin().max(1e-6);
        let center = add3(curr, scale3(bisector, center_dist));

        let Some(n_plane) = normalize3(cross3(sub3(t_start, center), sub3(t_end, center))) else {
            out.push(curr);
            continue;
        };
        let r0 = sub3(t_start, center);
        let r1 = sub3(t_end, center);
        let Some(u_ax) = normalize3(r0) else {
            out.push(curr);
            continue;
        };
        let v_ax = cross3(n_plane, u_ax);
        let sweep_ang = dot3(r1, v_ax).atan2(dot3(r1, u_ax));
        let steps = ((circle_segments as f64) * sweep_ang.abs() / std::f64::consts::TAU)
            .ceil()
            .max(2.0) as usize;
        for s in 0..=steps {
            let theta = sweep_ang * (s as f64) / (steps as f64);
            let p = add3(
                center,
                add3(
                    scale3(u_ax, eff_r * theta.cos()),
                    scale3(v_ax, eff_r * theta.sin()),
                ),
            );
            if out.last().is_none_or(|&last| dist3(last, p) > 1e-12) {
                out.push(p);
            }
        }
    }

    let last = pts[pts.len() - 1];
    if out.last().is_none_or(|&prev| dist3(prev, last) > 1e-12) {
        out.push(last);
    }
    out
}

fn sweep_disk_along_polyline(
    pts: &[[f64; 3]],
    outer_r: f64,
    inner_r: Option<f64>,
    closed_loop: bool,
    config: &TessellationConfig,
    entity_id: u64,
    entity_type: &str,
) -> Result<TriMesh, GeomError> {
    let n_seg = config.circle_segments;
    let m = pts.len();
    if m < 2 {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "swept polyline requires at least 2 points",
        ));
    }

    let mut clean_pts = Vec::with_capacity(m);
    clean_pts.push(pts[0]);
    for &p in &pts[1..] {
        if dist3(*clean_pts.last().unwrap_or(&p), p) > 1e-12 {
            clean_pts.push(p);
        }
    }
    if clean_pts.len() < 2 {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "swept polyline has zero length",
        ));
    }

    let dirs: Vec<[f64; 3]> = clean_pts
        .windows(2)
        .filter_map(|w| normalize3(sub3(w[1], w[0])))
        .collect();
    if dirs.is_empty() {
        return Err(invalid_geom(
            entity_id,
            entity_type,
            "swept polyline segments have zero direction",
        ));
    }

    // Split at sharp hairpin bends (angle >= 120 deg) so miter projection stays <= 2x.
    let mut subchains: Vec<(usize, usize)> = Vec::new();
    let mut chain_start = 0_usize;
    for i in 1..dirs.len() {
        if dot3(dirs[i - 1], dirs[i]) <= -0.5 {
            subchains.push((chain_start, i));
            chain_start = i;
        }
    }
    subchains.push((chain_start, dirs.len()));

    let mut mesh = TriMesh::new();
    let single_chain = subchains.len() == 1;

    for (seg_start, seg_end) in subchains {
        let chain_pts = &clean_pts[seg_start..=seg_end];
        let chain_dirs = &dirs[seg_start..seg_end];
        let is_closed_chain = single_chain && closed_loop;
        sweep_mitered_chain(
            chain_pts,
            chain_dirs,
            outer_r,
            inner_r,
            !is_closed_chain,
            is_closed_chain,
            n_seg,
            config,
            &mut mesh,
        )?;
    }

    Ok(mesh)
}

#[allow(clippy::too_many_arguments)]
fn sweep_mitered_chain(
    pts: &[[f64; 3]],
    dirs: &[[f64; 3]],
    outer_r: f64,
    inner_r: Option<f64>,
    emit_caps: bool,
    closed_loop: bool,
    n_seg: usize,
    config: &TessellationConfig,
    mesh: &mut TriMesh,
) -> Result<(), GeomError> {
    let num_segs = dirs.len();
    let num_rings = pts.len();
    let mut frames = Vec::with_capacity(num_segs);

    let (r0, s0) = orthonormal_basis_from_normal(dirs[0]);
    frames.push((r0, s0, dirs[0]));
    for k in 1..num_segs {
        let (rk_prev, _, tk_prev) = frames[k - 1];
        let tk = dirs[k];
        let (rk, sk) = transport_rmf(rk_prev, tk_prev, tk);
        frames.push((rk, sk, tk));
    }

    let step = std::f64::consts::TAU / (n_seg as f64);
    let ring_count = num_rings;
    let wall_layers = if inner_r.is_some() { 2 } else { 1 };
    let cap_verts_est = if emit_caps {
        2 * n_seg * wall_layers
    } else {
        0
    };
    let est_verts = ring_count * n_seg * wall_layers + cap_verts_est;
    let est_tris = num_segs * 2 * n_seg * wall_layers
        + if emit_caps {
            if inner_r.is_some() {
                4 * n_seg
            } else {
                2 * n_seg.saturating_sub(2)
            }
        } else {
            0
        };

    if mesh.verts.len().saturating_add(est_verts) > config.max_vertices_per_mesh {
        return Err(GeomError::LimitExceeded {
            kind: "max_vertices_per_mesh",
            actual: mesh.verts.len().saturating_add(est_verts) as u64,
            limit: config.max_vertices_per_mesh as u64,
        });
    }
    if mesh.tris.len().saturating_add(est_tris) > config.max_triangles_per_mesh {
        return Err(GeomError::LimitExceeded {
            kind: "max_triangles_per_mesh",
            actual: mesh.tris.len().saturating_add(est_tris) as u64,
            limit: config.max_triangles_per_mesh as u64,
        });
    }

    let closed_miter = if closed_loop && dot3(dirs[num_segs - 1], dirs[0]) > -0.5 {
        normalize3(add3(dirs[num_segs - 1], dirs[0]))
    } else {
        None
    };

    let build_rings = |radius: f64| -> Vec<[f64; 3]> {
        let mut verts = Vec::with_capacity(num_rings * n_seg);
        for i in 0..num_rings {
            let center = pts[i];
            let (r_ax, s_ax, dir_proj, miter_n) = if i == 0 {
                let (r, s, d) = frames[0];
                (r, s, d, closed_miter.unwrap_or(d))
            } else if i == num_rings - 1 {
                let (r, s, d) = frames[num_segs - 1];
                (r, s, d, closed_miter.unwrap_or(d))
            } else {
                let (r, s, d_in) = frames[i - 1];
                let d_out = dirs[i];
                let mn = normalize3(add3(d_in, d_out)).unwrap_or(d_in);
                (r, s, d_in, mn)
            };
            let denom = dot3(dir_proj, miter_n);

            for j in 0..n_seg {
                let theta = step * (j as f64);
                let q = add3(
                    scale3(r_ax, radius * theta.cos()),
                    scale3(s_ax, radius * theta.sin()),
                );
                let proj = if denom.abs() > 0.25 {
                    sub3(q, scale3(dir_proj, dot3(q, miter_n) / denom))
                } else {
                    q
                };
                verts.push(add3(center, proj));
            }
        }
        verts
    };

    let outer_verts = build_rings(outer_r);
    let outer_base = mesh.verts.len() as u32;
    mesh.verts.extend_from_slice(&outer_verts);
    for seg in 0..num_segs {
        let r0_idx = outer_base + (seg * n_seg) as u32;
        let r1_idx = outer_base + ((seg + 1) * n_seg) as u32;
        for j in 0..n_seg {
            let jn = (j + 1) % n_seg;
            let a = r0_idx + j as u32;
            let b = r0_idx + jn as u32;
            let c = r1_idx + jn as u32;
            let d = r1_idx + j as u32;
            mesh.tris.push([a, b, c]);
            mesh.tris.push([a, c, d]);
        }
    }

    if let Some(r_in) = inner_r {
        let inner_verts = build_rings(r_in);
        let inner_base = mesh.verts.len() as u32;
        mesh.verts.extend_from_slice(&inner_verts);
        for seg in 0..num_segs {
            let r0_idx = inner_base + (seg * n_seg) as u32;
            let r1_idx = inner_base + ((seg + 1) * n_seg) as u32;
            for j in 0..n_seg {
                let jn = (j + 1) % n_seg;
                let a = r0_idx + j as u32;
                let b = r0_idx + jn as u32;
                let c = r1_idx + jn as u32;
                let d = r1_idx + j as u32;
                // Inward-facing bore surface.
                mesh.tris.push([a, c, b]);
                mesh.tris.push([a, d, c]);
            }
        }

        if emit_caps {
            // Start annular cap (normal -dirs[0]).
            let cap_start_outer = mesh.verts.len() as u32;
            mesh.verts.extend_from_slice(&outer_verts[..n_seg]);
            let cap_start_inner = mesh.verts.len() as u32;
            mesh.verts.extend_from_slice(&inner_verts[..n_seg]);
            for j in 0..n_seg {
                let jn = (j + 1) % n_seg;
                let o0 = cap_start_outer + j as u32;
                let o1 = cap_start_outer + jn as u32;
                let i0 = cap_start_inner + j as u32;
                let i1 = cap_start_inner + jn as u32;
                mesh.tris.push([o0, i0, i1]);
                mesh.tris.push([o0, i1, o1]);
            }

            // End annular cap (normal +dirs[last]).
            let last_off = (num_rings - 1) * n_seg;
            let cap_end_outer = mesh.verts.len() as u32;
            mesh.verts
                .extend_from_slice(&outer_verts[last_off..last_off + n_seg]);
            let cap_end_inner = mesh.verts.len() as u32;
            mesh.verts
                .extend_from_slice(&inner_verts[last_off..last_off + n_seg]);
            for j in 0..n_seg {
                let jn = (j + 1) % n_seg;
                let o0 = cap_end_outer + j as u32;
                let o1 = cap_end_outer + jn as u32;
                let i0 = cap_end_inner + j as u32;
                let i1 = cap_end_inner + jn as u32;
                mesh.tris.push([o0, o1, i1]);
                mesh.tris.push([o0, i1, i0]);
            }
        }
    } else if emit_caps {
        // Start solid circular cap (normal -dirs[0]).
        let cap_start = mesh.verts.len() as u32;
        mesh.verts.extend_from_slice(&outer_verts[..n_seg]);
        for j in 1..(n_seg - 1) {
            mesh.tris
                .push([cap_start, cap_start + (j as u32) + 1, cap_start + j as u32]);
        }

        // End solid circular cap (normal +dirs[last]).
        let last_off = (num_rings - 1) * n_seg;
        let cap_end = mesh.verts.len() as u32;
        mesh.verts
            .extend_from_slice(&outer_verts[last_off..last_off + n_seg]);
        for j in 1..(n_seg - 1) {
            mesh.tris
                .push([cap_end, cap_end + j as u32, cap_end + (j as u32) + 1]);
        }
    }

    Ok(())
}

#[inline]
fn transport_rmf(r: [f64; 3], t_prev: [f64; 3], t_next: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let r1 = sub3(r, scale3(t_prev, 2.0 * dot3(r, t_prev)));
    let h = add3(t_prev, t_next);
    let c = dot3(h, h);
    let r_next = if c > 1e-20 {
        sub3(r1, scale3(h, 2.0 * dot3(r1, h) / c))
    } else {
        r1
    };
    let r_ortho = normalize3(sub3(r_next, scale3(t_next, dot3(r_next, t_next))))
        .unwrap_or_else(|| orthonormal_basis_from_normal(t_next).0);
    let s_ortho = normalize3(cross3(t_next, r_ortho))
        .unwrap_or_else(|| orthonormal_basis_from_normal(t_next).1);
    (r_ortho, s_ortho)
}

pub(crate) fn tessellate_revolved_area_solid<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    angle_to_radians: f64,
    config: &TessellationConfig,
) -> Result<(TriMesh, Option<(u64, String)>), GeomError> {
    let profile_id = req_entity_ref(rec, 0)?;
    let pos_id = opt_entity_ref(rec, 1)?;
    let axis_id = req_entity_ref(rec, 2)?;
    let angle_raw = req_real(rec, 3)?;

    let angle_rad = angle_raw * angle_to_radians;
    if !angle_rad.is_finite() || angle_rad.abs() <= 1e-9 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcRevolvedAreaSolid Angle must be finite and non-zero",
        ));
    }

    let tau = std::f64::consts::TAU;
    if angle_rad.abs() > tau + 1e-4 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcRevolvedAreaSolid |Angle| must not exceed 2*PI radians",
        ));
    }
    let is_full = angle_rad.abs() >= tau - 1e-6;
    let effective_angle = if is_full {
        tau.copysign(angle_rad)
    } else {
        angle_rad
    };

    let (axis_origin, axis_dir) = read_axis1_placement(reader, rec.id, axis_id, length_to_meters)?;
    let solid_pos = match pos_id {
        Some(id) => read_axis2_placement_3d(reader, rec.id, id, length_to_meters)?,
        None => IDENTITY_MAT4,
    };

    let profile = read_swept_profile_2d(
        reader,
        rec.id,
        profile_id,
        length_to_meters,
        angle_to_radians,
        config,
    )?;
    let SweptProfile2D::Triangulated {
        outer,
        holes,
        cap_verts,
        cap_tris,
        smooth_side_walls,
    } = profile
    else {
        let SweptProfile2D::Unsupported {
            entity_id,
            type_name,
        } = profile
        else {
            return Ok((TriMesh::new(), None));
        };
        return Ok((TriMesh::new(), Some((entity_id, type_name))));
    };

    if cap_tris.is_empty() {
        return Ok((TriMesh::new(), None));
    }

    // Pick an interior point of the first non-degenerate cap triangle to determine sweep normal sign.
    let tri0 = cap_tris[0];
    let pa = cap_verts[tri0[0]];
    let pb = cap_verts[tri0[1]];
    let pc = cap_verts[tri0[2]];
    let centroid = [
        (pa[0] + pb[0] + pc[0]) / 3.0,
        (pa[1] + pb[1] + pc[1]) / 3.0,
        0.0,
    ];
    let vel = cross3(axis_dir, sub3(centroid, axis_origin));
    let sweep_z = effective_angle.signum() * vel[2];
    if sweep_z.abs() <= 1e-9 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcRevolvedAreaSolid axis produces zero swept volume for XY profile",
        ));
    }
    let flip = sweep_z < 0.0;

    let steps = ((config.circle_segments as f64) * effective_angle.abs() / tau)
        .ceil()
        .max(3.0) as usize;
    let slice_count = if is_full { steps } else { steps + 1 };

    let revolve_pt = |p2: [f64; 2], theta: f64| -> [f64; 3] {
        let p3 = [p2[0], p2[1], 0.0];
        let rel = sub3(p3, axis_origin);
        add3(axis_origin, rodrigues_rotate(rel, axis_dir, theta))
    };

    let mut mesh = TriMesh::new();

    // Start & end caps for partial revolutions.
    if !is_full {
        let n_cap = cap_verts.len() as u32;
        let base_start = mesh.verts.len() as u32;
        for &p2 in &cap_verts {
            mesh.verts.push([p2[0], p2[1], 0.0]);
        }
        let base_end = mesh.verts.len() as u32;
        for &p2 in &cap_verts {
            mesh.verts.push(revolve_pt(p2, effective_angle));
        }
        for &[a, b, c] in &cap_tris {
            let (a, b, c) = (a as u32, b as u32, c as u32);
            if flip {
                mesh.tris
                    .push([base_start + a, base_start + b, base_start + c]);
                mesh.tris.push([base_end + a, base_end + c, base_end + b]);
            } else {
                mesh.tris
                    .push([base_start + a, base_start + c, base_start + b]);
                mesh.tris.push([base_end + a, base_end + b, base_end + c]);
            }
        }
        let _ = n_cap;
    }

    // Revolved boundary loops (`outer` CCW + each `hole` CW).
    let mut rings: Vec<&[[f64; 2]]> = Vec::with_capacity(1 + holes.len());
    rings.push(&outer);
    for h in &holes {
        rings.push(h);
    }

    for ring in rings {
        let n_ring = ring.len();
        if smooth_side_walls {
            let base = mesh.verts.len() as u32;
            for s in 0..slice_count {
                let theta = effective_angle * (s as f64) / (steps as f64);
                for &p2 in ring {
                    mesh.verts.push(revolve_pt(p2, theta));
                }
            }
            for s in 0..steps {
                let s_next = if is_full && s + 1 == steps { 0 } else { s + 1 };
                let r0 = base + (s * n_ring) as u32;
                let r1 = base + (s_next * n_ring) as u32;
                for i in 0..n_ring {
                    let j = (i + 1) % n_ring;
                    let bi = r0 + i as u32;
                    let bj = r0 + j as u32;
                    let ti = r1 + i as u32;
                    let tj = r1 + j as u32;
                    push_non_degenerate_quad(&mut mesh, bi, bj, tj, ti, flip);
                }
            }
        } else {
            for s in 0..steps {
                let th0 = effective_angle * (s as f64) / (steps as f64);
                let th1 = effective_angle * ((s + 1) as f64) / (steps as f64);
                for i in 0..n_ring {
                    let j = (i + 1) % n_ring;
                    let p00 = revolve_pt(ring[i], th0);
                    let p10 = revolve_pt(ring[j], th0);
                    let p11 = revolve_pt(ring[j], th1);
                    let p01 = revolve_pt(ring[i], th1);
                    let base = mesh.verts.len() as u32;
                    mesh.verts.extend_from_slice(&[p00, p10, p11, p01]);
                    push_non_degenerate_quad(&mut mesh, base, base + 1, base + 2, base + 3, flip);
                }
            }
        }
    }

    mesh.check_limits(config)?;
    mesh.transform(solid_pos);
    Ok((mesh, None))
}

fn push_non_degenerate_quad(mesh: &mut TriMesh, bi: u32, bj: u32, tj: u32, ti: u32, flip: bool) {
    let tris = if flip {
        [[bi, tj, bj], [bi, ti, tj]]
    } else {
        [[bi, bj, tj], [bi, tj, ti]]
    };
    for tri in tris {
        let p0 = mesh.verts[tri[0] as usize];
        let p1 = mesh.verts[tri[1] as usize];
        let p2 = mesh.verts[tri[2] as usize];
        let c = cross3(sub3(p1, p0), sub3(p2, p0));
        if dot3(c, c) > 1e-24 {
            mesh.tris.push(tri);
        }
    }
}

#[cfg(test)]
mod tests {
    use ifcr_schema::build_placement_table_bytes;
    use ifcr_step::{ScanLimits, build_inverse_graph, index_bytes};

    use crate::config::TessellationConfig;
    use crate::error::GeomError;
    use crate::mesh::tessellate_products_bytes;
    use crate::step_io::{cross3, dot3};

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('sweep.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
             FILE_SCHEMA(('IFC4X3_ADD2'));\n\
             ENDSEC;\n\
             DATA;\n\
             {data}\
             ENDSEC;\n\
             END-ISO-10303-21;\n"
        )
        .into_bytes()
    }

    fn signed_volume(positions: &[f32], indices: &[i32]) -> f64 {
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

    #[test]
    fn swept_disk_solid_rebar_3d_polyline_trimmed_and_hollow_arc_pipe()
    -> Result<(), Box<dyn std::error::Error>> {
        let limits = ScanLimits::default();
        let config = TessellationConfig {
            circle_segments: 32,
            ..TessellationConfig::default()
        };

        // 1. Solid 3D L+Z reinforcing bar: (0,0,0) -> (2,0,0) -> (2,2,0) -> (2,2,2), r=0.02 m.
        // Total centerline length = 6.0 m.
        let step_rebar = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#20 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#21 = IFCCARTESIANPOINT((2., 0., 0.));\n",
            "#22 = IFCCARTESIANPOINT((2., 2., 0.));\n",
            "#23 = IFCCARTESIANPOINT((2., 2., 2.));\n",
            "#24 = IFCPOLYLINE((#20, #21, #22, #23));\n",
            "#25 = IFCSWEPTDISKSOLID(#24, 0.02, $, $, $);\n",
            "#26 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#25));\n",
            "#27 = IFCPRODUCTDEFINITIONSHAPE($, $, (#26));\n",
            "#28 = IFCREINFORCINGBAR('0000000000000000000028', $, 'Bar1', $, $, $, #27, $, $, $, $, $, .MAIN., .TEXTURED.);\n",
        ));
        let idx = index_bytes(&step_rebar, &limits)?;
        let inv = build_inverse_graph(&step_rebar, &idx, &limits)?;
        let pl = build_placement_table_bytes(&step_rebar, &idx, &limits)?;
        let chunk = tessellate_products_bytes(&step_rebar, &idx, &inv, &pl, &config, &limits)?;
        assert_eq!(chunk.element_ids, vec![28]);

        let expected_vol = std::f64::consts::PI * 0.02 * 0.02 * 6.0;
        let actual_vol = signed_volume(&chunk.positions_f32, &chunk.indices_i32);
        assert!(
            (actual_vol - expected_vol).abs() / expected_vol < 0.02,
            "rebar vol mismatch: {actual_vol} vs {expected_vol}"
        );
        for n in chunk.normals_f32.as_chunks::<3>().0 {
            let mag = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((mag - 1.0).abs() < 1e-4, "non-unit normal {mag}");
        }
        assert!((chunk.aabbs_f32[0] - 0.0).abs() < 1e-4);
        assert!((chunk.aabbs_f32[2] - (-0.02)).abs() < 1e-3);
        assert!((chunk.aabbs_f32[3] - 2.02).abs() < 1e-3);
        assert!((chunk.aabbs_f32[4] - 2.02).abs() < 1e-3);
        assert!((chunk.aabbs_f32[5] - 2.0).abs() < 1e-4);

        // Also exercise IFCSWEPTDISKSOLIDPOLYGONAL with FilletRadius.
        let step_poly = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#20 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#21 = IFCCARTESIANPOINT((1., 0., 0.));\n",
            "#22 = IFCCARTESIANPOINT((1., 1., 0.));\n",
            "#23 = IFCPOLYLINE((#20, #21, #22));\n",
            "#24 = IFCSWEPTDISKSOLIDPOLYGONAL(#23, 0.03, $, $, $, 0.2);\n",
            "#25 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#24));\n",
            "#26 = IFCPRODUCTDEFINITIONSHAPE($, $, (#25));\n",
            "#27 = IFCREINFORCINGBAR('0000000000000000000027', $, 'FilletBar', $, $, $, #26, $, $, $, $, $, .MAIN., .PLAIN.);\n",
        ));
        let f_idx = index_bytes(&step_poly, &limits)?;
        let f_inv = build_inverse_graph(&step_poly, &f_idx, &limits)?;
        let f_pl = build_placement_table_bytes(&step_poly, &f_idx, &limits)?;
        let f_chunk =
            tessellate_products_bytes(&step_poly, &f_idx, &f_inv, &f_pl, &config, &limits)?;
        assert_eq!(f_chunk.element_ids, vec![27]);
        assert!(signed_volume(&f_chunk.positions_f32, &f_chunk.indices_i32) > 0.0);

        // 2. Hollow pipe along IfcIndexedPolyCurve (line + 90-deg arc) with InnerRadius.
        let s45 = std::f64::consts::FRAC_1_SQRT_2;
        let step_pipe = format!(
            concat!(
                "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
                "#20 = IFCCARTESIANPOINTLIST3D((\n",
                "  (0., 0., 0.), (2., 0., 0.), ({m_x:.12}, {m_y:.12}, 0.), (3., 1., 0.), (3., 3., 0.)\n",
                "));\n",
                "#21 = IFCINDEXEDPOLYCURVE(#20, (IFCLINEINDEX((1, 2)), IFCARCINDEX((2, 3, 4)), IFCLINEINDEX((4, 5))), .F.);\n",
                "#22 = IFCSWEPTDISKSOLID(#21, 0.10, 0.06, $, $);\n",
                "#23 = IFCSHAPEREPRESENTATION(#10, 'Body', 'AdvancedSweptSolid', (#22));\n",
                "#24 = IFCPRODUCTDEFINITIONSHAPE($, $, (#23));\n",
                "#25 = IFCPIPESEGMENT('0000000000000000000025', $, 'Pipe', $, $, $, #24, $, $);\n",
            ),
            m_x = 2.0 + s45,
            m_y = 1.0 - s45,
        );
        let pipe_bytes = wrap_step(&step_pipe);
        let p_idx = index_bytes(&pipe_bytes, &limits)?;
        let p_inv = build_inverse_graph(&pipe_bytes, &p_idx, &limits)?;
        let p_pl = build_placement_table_bytes(&pipe_bytes, &p_idx, &limits)?;
        let p_chunk =
            tessellate_products_bytes(&pipe_bytes, &p_idx, &p_inv, &p_pl, &config, &limits)?;
        let pipe_len = 2.0 + 0.5 * std::f64::consts::PI + 2.0;
        let expected_pipe_vol = std::f64::consts::PI * (0.10_f64 * 0.10 - 0.06 * 0.06) * pipe_len;
        let actual_pipe_vol = signed_volume(&p_chunk.positions_f32, &p_chunk.indices_i32);
        assert!(
            (actual_pipe_vol - expected_pipe_vol).abs() / expected_pipe_vol < 0.025,
            "hollow pipe vol mismatch: {actual_pipe_vol} vs {expected_pipe_vol}"
        );

        // 3. StartParam / EndParam trimming: 2-seg polyline (0..4, 4..8) trimmed to [0.5, 1.5]
        // spans x in [2.0, 4.0], y in [0.0, 2.0].
        let step_trim = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#20 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#21 = IFCCARTESIANPOINT((4., 0., 0.));\n",
            "#22 = IFCCARTESIANPOINT((4., 4., 0.));\n",
            "#23 = IFCPOLYLINE((#20, #21, #22));\n",
            "#24 = IFCSWEPTDISKSOLID(#23, 0.05, $, 0.5, 1.5);\n",
            "#25 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#24));\n",
            "#26 = IFCPRODUCTDEFINITIONSHAPE($, $, (#25));\n",
            "#27 = IFCREINFORCINGBAR('0000000000000000000027', $, 'Trim', $, $, $, #26, $, $, $, $, $, .MAIN., .PLAIN.);\n",
        ));
        let t_idx = index_bytes(&step_trim, &limits)?;
        let t_inv = build_inverse_graph(&step_trim, &t_idx, &limits)?;
        let t_pl = build_placement_table_bytes(&step_trim, &t_idx, &limits)?;
        let t_chunk =
            tessellate_products_bytes(&step_trim, &t_idx, &t_inv, &t_pl, &config, &limits)?;
        assert!((t_chunk.aabbs_f32[0] - 2.0).abs() < 1e-4);
        assert!((t_chunk.aabbs_f32[1] - (-0.05)).abs() < 1e-3);
        assert!((t_chunk.aabbs_f32[3] - 4.05).abs() < 1e-3);
        assert!((t_chunk.aabbs_f32[4] - 2.0).abs() < 1e-4);

        // 4. Invalid InnerRadius >= Radius must error cleanly.
        let bad_inner = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#20 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#21 = IFCCARTESIANPOINT((1., 0., 0.));\n",
            "#22 = IFCPOLYLINE((#20, #21));\n",
            "#23 = IFCSWEPTDISKSOLID(#22, 0.05, 0.06, $, $);\n",
            "#24 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#23));\n",
            "#25 = IFCPRODUCTDEFINITIONSHAPE($, $, (#24));\n",
            "#26 = IFCPIPESEGMENT('0000000000000000000026', $, 'Bad', $, $, $, #25, $, $);\n",
        ));
        let b_idx = index_bytes(&bad_inner, &limits)?;
        let b_inv = build_inverse_graph(&bad_inner, &b_idx, &limits)?;
        let b_pl = build_placement_table_bytes(&bad_inner, &b_idx, &limits)?;
        assert!(matches!(
            tessellate_products_bytes(&bad_inner, &b_idx, &b_inv, &b_pl, &config, &limits),
            Err(GeomError::InvalidGeometry { entity_id: 23, .. })
        ));

        Ok(())
    }

    #[test]
    fn revolved_area_solid_elbow_full_torus_with_degree_units_and_on_axis_cylinder()
    -> Result<(), Box<dyn std::error::Error>> {
        let limits = ScanLimits::default();
        let config = TessellationConfig {
            circle_segments: 32,
            ..TessellationConfig::default()
        };

        // 1. 90-deg torus elbow (Angle = 90 deg) around Y axis at x=0, circle center at (2, 0), r=0.5.
        // Uses DEGREE plane-angle unit in IfcUnitAssignment!
        let step_deg = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'Rev', $, $, $, $, (#10), #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3, #6));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n",
            "#4 = IFCSIUNIT(*, .PLANEANGLEUNIT., $, .RADIAN.);\n",
            "#5 = IFCMEASUREWITHUNIT(IFCPLANEANGLEMEASURE(0.017453292519943295), #4);\n",
            "#6 = IFCCONVERSIONBASEDUNIT(#7, .PLANEANGLEUNIT., 'DEGREE', #5);\n",
            "#7 = IFCDIMENSIONALEXPONENTS(0, 0, 0, 0, 0, 0, 0);\n",
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#11 = IFCCARTESIANPOINT((2., 0.));\n",
            "#12 = IFCAXIS2PLACEMENT2D(#11, $);\n",
            "#13 = IFCCIRCLEPROFILEDEF(.AREA., $, #12, 0.5);\n",
            "#14 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#15 = IFCDIRECTION((0., 1., 0.));\n",
            "#16 = IFCAXIS1PLACEMENT(#14, #15);\n",
            "#17 = IFCREVOLVEDAREASOLID(#13, $, #16, 90.);\n",
            "#18 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#17));\n",
            "#19 = IFCPRODUCTDEFINITIONSHAPE($, $, (#18));\n",
            "#20 = IFCPIPEFITTING('0000000000000000000020', $, 'Elbow90', $, $, $, #19, $, $);\n",
            // 2. Full 360-deg closed torus at same circle profile.
            "#21 = IFCREVOLVEDAREASOLID(#13, $, #16, 360.);\n",
            "#22 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#21));\n",
            "#23 = IFCPRODUCTDEFINITIONSHAPE($, $, (#22));\n",
            "#24 = IFCPIPEFITTING('0000000000000000000024', $, 'Torus360', $, $, $, #23, $, $);\n",
            // 3. On-axis cylinder: rectangle [0..1, 0..2] revolved -360 deg around Y axis -> R=1, H=2!
            "#30 = IFCCARTESIANPOINT((0.5, 1.));\n",
            "#31 = IFCAXIS2PLACEMENT2D(#30, $);\n",
            "#32 = IFCRECTANGLEPROFILEDEF(.AREA., $, #31, 1., 2.);\n",
            "#33 = IFCREVOLVEDAREASOLID(#32, $, #16, -360.);\n",
            "#34 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#33));\n",
            "#35 = IFCPRODUCTDEFINITIONSHAPE($, $, (#34));\n",
            "#36 = IFCCOLUMN('0000000000000000000036', $, 'RevCyl', $, $, $, #35, $);\n",
        ));

        let idx = index_bytes(&step_deg, &limits)?;
        let inv = build_inverse_graph(&step_deg, &idx, &limits)?;
        let pl = build_placement_table_bytes(&step_deg, &idx, &limits)?;
        let chunk = tessellate_products_bytes(&step_deg, &idx, &inv, &pl, &config, &limits)?;
        assert_eq!(chunk.element_ids, vec![20, 24, 36]);

        // Split index slices per element.
        let mut counts = [0_usize; 3];
        for tri in chunk.indices_i32.as_chunks::<3>().0 {
            let elem = chunk.vertex_element[tri[0] as usize] as usize;
            counts[elem] += 3;
        }
        let i0_end = counts[0];
        let i1_end = i0_end + counts[1];

        // Pappus volume: 90-deg torus = (PI/2 * 2) * (PI * 0.5^2) = PI^2 / 4 ~ 2.4674
        let v_elbow = signed_volume(&chunk.positions_f32, &chunk.indices_i32[..i0_end]);
        let exp_elbow = 0.25 * 2.0 * std::f64::consts::TAU * (std::f64::consts::PI * 0.25);
        assert!(
            (v_elbow - exp_elbow).abs() / exp_elbow < 0.03,
            "elbow vol={v_elbow} vs {exp_elbow}"
        );

        // Full 360-deg torus = 4 * elbow = PI^2 ~ 9.8696
        let v_torus = signed_volume(&chunk.positions_f32, &chunk.indices_i32[i0_end..i1_end]);
        let exp_torus = 4.0 * exp_elbow;
        assert!(
            (v_torus - exp_torus).abs() / exp_torus < 0.03,
            "torus vol={v_torus} vs {exp_torus}"
        );

        // On-axis cylinder: R=1, H=2 -> V = 2 * PI ~ 6.2832
        let v_cyl = signed_volume(&chunk.positions_f32, &chunk.indices_i32[i1_end..]);
        let exp_cyl = std::f64::consts::PI * 1.0 * 1.0 * 2.0;
        assert!(
            (v_cyl - exp_cyl).abs() / exp_cyl < 0.03,
            "cyl vol={v_cyl} vs {exp_cyl}"
        );

        // Every vertex normal must be finite (no NaN on axis vertices).
        assert!(chunk.normals_f32.iter().all(|v| v.is_finite()));

        Ok(())
    }

    #[test]
    fn reinforcing_bar_over_composite_curve_trimmed_curve_and_circle()
    -> Result<(), Box<dyn std::error::Error>> {
        let limits = ScanLimits::default();
        let config = TessellationConfig {
            circle_segments: 16,
            ..TessellationConfig::default()
        };

        // L-shaped rebar: straight line (0,0,0)->(1,0,0), 90-deg circular bend R=0.2 around (1,0.2,0)
        // using DEGREE units in IfcTrimmedCurve(IfcCircle), then straight line (1.2,0.2,0)->(1.2,1.0,0).
        let step = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'Rebar', $, $, $, $, (#10), #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3, #6));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n",
            "#4 = IFCSIUNIT(*, .PLANEANGLEUNIT., $, .RADIAN.);\n",
            "#5 = IFCMEASUREWITHUNIT(IFCPLANEANGLEMEASURE(0.017453292519943295), #4);\n",
            "#6 = IFCCONVERSIONBASEDUNIT(#7, .PLANEANGLEUNIT., 'DEGREE', #5);\n",
            "#7 = IFCDIMENSIONALEXPONENTS(0, 0, 0, 0, 0, 0, 0);\n",
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            // Straight 1 via IfcTrimmedCurve(IfcLine)
            "#11 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#12 = IFCDIRECTION((1., 0., 0.));\n",
            "#13 = IFCVECTOR(#12, 1.);\n",
            "#14 = IFCLINE(#11, #13);\n",
            "#15 = IFCTRIMMEDCURVE(#14, (IFCPARAMETERVALUE(0.)), (IFCPARAMETERVALUE(1.)), .T., .PARAMETER.);\n",
            "#16 = IFCCOMPOSITECURVESEGMENT(.CONTINUOUS., .T., #15);\n",
            // 90-deg circular arc via IfcTrimmedCurve(IfcCircle) from -90 deg to 0 deg
            "#20 = IFCCARTESIANPOINT((1., 0.2, 0.));\n",
            "#21 = IFCAXIS2PLACEMENT3D(#20, $, $);\n",
            "#22 = IFCCIRCLE(#21, 0.2);\n",
            "#23 = IFCTRIMMEDCURVE(#22, (IFCPARAMETERVALUE(-90.)), (IFCPARAMETERVALUE(0.)), .T., .PARAMETER.);\n",
            "#24 = IFCCOMPOSITECURVESEGMENT(.CONTINUOUS., .T., #23);\n",
            // Straight 2 via IfcPolyline
            "#30 = IFCCARTESIANPOINT((1.2, 0.2, 0.));\n",
            "#31 = IFCCARTESIANPOINT((1.2, 1.0, 0.));\n",
            "#32 = IFCPOLYLINE((#30, #31));\n",
            "#33 = IFCCOMPOSITECURVESEGMENT(.CONTINUOUS., .T., #32);\n",
            "#35 = IFCCOMPOSITECURVE((#16, #24, #33), .F.);\n",
            "#36 = IFCSWEPTDISKSOLID(#35, 0.015, $, $, $);\n",
            "#37 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#36));\n",
            "#38 = IFCPRODUCTDEFINITIONSHAPE($, $, (#37));\n",
            "#40 = IFCREINFORCINGBAR('0000000000000000000040', $, 'RebarComp', $, $, $, #38, $, $, $, $, $, .MAIN., .PLAIN.);\n",
            // Circular stirrup directly over IfcCircle
            "#50 = IFCCARTESIANPOINT((0., 0., 2.));\n",
            "#51 = IFCAXIS2PLACEMENT3D(#50, $, $);\n",
            "#52 = IFCCIRCLE(#51, 0.25);\n",
            "#53 = IFCSWEPTDISKSOLID(#52, 0.01, $, $, $);\n",
            "#54 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#53));\n",
            "#55 = IFCPRODUCTDEFINITIONSHAPE($, $, (#54));\n",
            "#56 = IFCREINFORCINGBAR('0000000000000000000056', $, 'Stirrup', $, $, $, #55, $, $, $, $, $, .SHEAR., .PLAIN.);\n",
        ));

        let idx = index_bytes(&step, &limits)?;
        let inv = build_inverse_graph(&step, &idx, &limits)?;
        let pl = build_placement_table_bytes(&step, &idx, &limits)?;
        let chunk = tessellate_products_bytes(&step, &idx, &inv, &pl, &config, &limits)?;

        assert_eq!(chunk.element_ids, vec![40, 56]);
        assert!(chunk.triangle_count() > 50);
        assert!(chunk.normals_f32.iter().all(|v| v.is_finite()));

        // Composite bar spans X in [0.0, 1.215], Y in [-0.015, 1.0], Z in [-0.015, 0.015].
        assert!((chunk.aabbs_f32[0] - 0.0).abs() < 1e-5);
        assert!((chunk.aabbs_f32[1] - (-0.015)).abs() < 1e-5);
        assert!((chunk.aabbs_f32[2] - (-0.015)).abs() < 1e-5);
        assert!((chunk.aabbs_f32[3] - 1.215).abs() < 1e-4);
        assert!((chunk.aabbs_f32[4] - 1.0).abs() < 1e-5);
        assert!((chunk.aabbs_f32[5] - 0.015).abs() < 1e-5);

        // Circular stirrup at Z=2.0 spans X/Y in [-0.26, 0.26].
        assert!((chunk.aabbs_f32[6] - (-0.26)).abs() < 0.02);
        assert!((chunk.aabbs_f32[9] - 0.26).abs() < 0.02);
        assert!((chunk.aabbs_f32[8] - 1.99).abs() < 0.01);
        assert!((chunk.aabbs_f32[11] - 2.01).abs() < 0.01);

        Ok(())
    }
}
