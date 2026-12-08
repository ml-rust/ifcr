use std::io::{Read, Seek};

use ifcr_step::EntityRecord;

use crate::config::TessellationConfig;
use crate::curve::read_curve_points_2d;
use crate::error::GeomError;
use crate::polygon::{
    normalize_and_triangulate_polygon, normalize_and_triangulate_polygon_with_holes,
};
use crate::step_io::{
    EntityReader, invalid_geom, opt_entity_ref, opt_real, read_axis2_placement_2d, req_entity_ref,
    req_entity_ref_list, req_real,
};

/// Triangulated 2D cross-section profile with optional CW inner hole boundaries.
pub(crate) enum SweptProfile2D {
    Triangulated {
        /// Outer CCW boundary ring in meters.
        outer: Vec<[f64; 2]>,
        /// Inner CW hole boundary rings in meters.
        holes: Vec<Vec<[f64; 2]>>,
        /// All cap vertices (`outer` followed by each `hole` in order).
        cap_verts: Vec<[f64; 2]>,
        /// CCW triangle index triples into `cap_verts`.
        cap_tris: Vec<[usize; 3]>,
        /// Whether side walls should use smooth shared circumferential normals.
        smooth_side_walls: bool,
    },
    Unsupported {
        entity_id: u64,
        type_name: String,
    },
}

pub(crate) fn read_swept_profile_2d<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    profile_id: u64,
    length_to_meters: f64,
    angle_to_radians: f64,
    config: &TessellationConfig,
) -> Result<SweptProfile2D, GeomError> {
    let rec = reader.read_simple(source_id, profile_id)?;
    let circle_segments = config.circle_segments;
    match rec.type_name.as_str() {
        "IFCRECTANGLEPROFILEDEF" => {
            let pos2_id = opt_entity_ref(&rec, 2)?;
            let x_dim = req_real(&rec, 3)?;
            let y_dim = req_real(&rec, 4)?;
            if !x_dim.is_finite() || x_dim <= 0.0 || !y_dim.is_finite() || y_dim <= 0.0 {
                return Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "IfcRectangleProfileDef dimensions must be finite and positive",
                ));
            }
            let hx = 0.5 * x_dim * length_to_meters;
            let hy = 0.5 * y_dim * length_to_meters;
            let mut outer = vec![[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]];
            if let Some(pid) = pos2_id {
                let (origin, ux) = read_axis2_placement_2d(reader, rec.id, pid, length_to_meters)?;
                apply_2d_placement(&mut outer, origin, ux);
            }
            let cap_tris = vec![[0, 1, 2], [0, 2, 3]];
            Ok(SweptProfile2D::Triangulated {
                cap_verts: outer.clone(),
                outer,
                holes: Vec::new(),
                cap_tris,
                smooth_side_walls: false,
            })
        }
        "IFCRECTANGLEHOLLOWPROFILEDEF" => {
            let pos2_id = opt_entity_ref(&rec, 2)?;
            let x_dim = req_real(&rec, 3)?;
            let y_dim = req_real(&rec, 4)?;
            let wall = req_real(&rec, 5)?;
            if !x_dim.is_finite()
                || x_dim <= 0.0
                || !y_dim.is_finite()
                || y_dim <= 0.0
                || !wall.is_finite()
                || wall <= 0.0
                || wall >= 0.5 * x_dim.min(y_dim)
            {
                return Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "IfcRectangleHollowProfileDef dimensions and WallThickness are invalid",
                ));
            }
            let hx = 0.5 * x_dim * length_to_meters;
            let hy = 0.5 * y_dim * length_to_meters;
            let t = wall * length_to_meters;
            let ix = hx - t;
            let iy = hy - t;
            let mut outer = vec![[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]];
            let mut inner = vec![[-ix, -iy], [-ix, iy], [ix, iy], [ix, -iy]];
            if let Some(pid) = pos2_id {
                let (origin, ux) = read_axis2_placement_2d(reader, rec.id, pid, length_to_meters)?;
                apply_2d_placement(&mut outer, origin, ux);
                apply_2d_placement(&mut inner, origin, ux);
            }
            let mut cap_verts = Vec::with_capacity(8);
            cap_verts.extend_from_slice(&outer);
            cap_verts.extend_from_slice(&inner);
            // Outer CCW: 0=(-hx,-hy),1=(hx,-hy),2=(hx,hy),3=(-hx,hy)
            // Inner CW:  4=(-ix,-iy),5=(-ix,iy),6=(ix,iy),7=(ix,-iy)
            let cap_tris = vec![
                [0, 1, 7],
                [0, 7, 4],
                [1, 2, 6],
                [1, 6, 7],
                [2, 3, 5],
                [2, 5, 6],
                [3, 0, 4],
                [3, 4, 5],
            ];
            Ok(SweptProfile2D::Triangulated {
                outer,
                holes: vec![inner],
                cap_verts,
                cap_tris,
                smooth_side_walls: false,
            })
        }
        "IFCCIRCLEPROFILEDEF" => {
            let pos2_id = opt_entity_ref(&rec, 2)?;
            let radius = req_real(&rec, 3)?;
            if !radius.is_finite() || radius <= 0.0 {
                return Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "IfcCircleProfileDef Radius must be finite and positive",
                ));
            }
            let r_m = radius * length_to_meters;
            let mut outer = Vec::with_capacity(circle_segments);
            let step = std::f64::consts::TAU / (circle_segments as f64);
            for i in 0..circle_segments {
                let angle = step * (i as f64);
                outer.push([r_m * angle.cos(), r_m * angle.sin()]);
            }
            if let Some(pid) = pos2_id {
                let (origin, ux) = read_axis2_placement_2d(reader, rec.id, pid, length_to_meters)?;
                apply_2d_placement(&mut outer, origin, ux);
            }
            let mut cap_tris = Vec::with_capacity(circle_segments.saturating_sub(2));
            for i in 1..circle_segments.saturating_sub(1) {
                cap_tris.push([0, i, i + 1]);
            }
            Ok(SweptProfile2D::Triangulated {
                cap_verts: outer.clone(),
                outer,
                holes: Vec::new(),
                cap_tris,
                smooth_side_walls: true,
            })
        }
        "IFCCIRCLEHOLLOWPROFILEDEF" => {
            let pos2_id = opt_entity_ref(&rec, 2)?;
            let radius = req_real(&rec, 3)?;
            let wall = req_real(&rec, 4)?;
            if !radius.is_finite()
                || radius <= 0.0
                || !wall.is_finite()
                || wall <= 0.0
                || wall >= radius
            {
                return Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "IfcCircleHollowProfileDef Radius and WallThickness are invalid",
                ));
            }
            let r_out = radius * length_to_meters;
            let r_in = (radius - wall) * length_to_meters;
            let step = std::f64::consts::TAU / (circle_segments as f64);
            let mut outer = Vec::with_capacity(circle_segments);
            let mut inner = Vec::with_capacity(circle_segments);
            for i in 0..circle_segments {
                let a_out = step * (i as f64);
                let a_in = if i == 0 {
                    0.0
                } else {
                    std::f64::consts::TAU - step * (i as f64)
                };
                outer.push([r_out * a_out.cos(), r_out * a_out.sin()]);
                inner.push([r_in * a_in.cos(), r_in * a_in.sin()]);
            }
            if let Some(pid) = pos2_id {
                let (origin, ux) = read_axis2_placement_2d(reader, rec.id, pid, length_to_meters)?;
                apply_2d_placement(&mut outer, origin, ux);
                apply_2d_placement(&mut inner, origin, ux);
            }
            let mut cap_verts = Vec::with_capacity(2 * circle_segments);
            cap_verts.extend_from_slice(&outer);
            cap_verts.extend_from_slice(&inner);
            let mut cap_tris = Vec::with_capacity(2 * circle_segments);
            for j in 0..circle_segments {
                let j_next = (j + 1) % circle_segments;
                let i0 = circle_segments + if j == 0 { 0 } else { circle_segments - j };
                let i1 = circle_segments
                    + if j_next == 0 {
                        0
                    } else {
                        circle_segments - j_next
                    };
                cap_tris.push([j, j_next, i1]);
                cap_tris.push([j, i1, i0]);
            }
            Ok(SweptProfile2D::Triangulated {
                outer,
                holes: vec![inner],
                cap_verts,
                cap_tris,
                smooth_side_walls: true,
            })
        }
        "IFCISHAPEPROFILEDEF" => {
            read_i_shape_profile(reader, &rec, length_to_meters, circle_segments)
        }
        "IFCLSHAPEPROFILEDEF" => {
            read_l_shape_profile(reader, &rec, length_to_meters, circle_segments)
        }
        "IFCTSHAPEPROFILEDEF" => {
            read_t_shape_profile(reader, &rec, length_to_meters, circle_segments)
        }
        "IFCUSHAPEPROFILEDEF" => {
            read_u_shape_profile(reader, &rec, length_to_meters, circle_segments)
        }
        "IFCARBITRARYCLOSEDPROFILEDEF" => {
            let curve_id = req_entity_ref(&rec, 2)?;
            let raw_pts = read_curve_points_2d(
                reader,
                rec.id,
                curve_id,
                length_to_meters,
                angle_to_radians,
                circle_segments,
                config.max_vertices_per_mesh,
            )?;
            let (outer, cap_tris) =
                normalize_and_triangulate_polygon(&raw_pts, rec.id, &rec.type_name)?;
            Ok(SweptProfile2D::Triangulated {
                cap_verts: outer.clone(),
                outer,
                holes: Vec::new(),
                cap_tris,
                smooth_side_walls: false,
            })
        }
        "IFCARBITRARYPROFILEDEFWITHVOIDS" => {
            let outer_id = req_entity_ref(&rec, 2)?;
            let inner_ids = req_entity_ref_list(&rec, 3)?;
            let outer_raw = read_curve_points_2d(
                reader,
                rec.id,
                outer_id,
                length_to_meters,
                angle_to_radians,
                circle_segments,
                config.max_vertices_per_mesh,
            )?;
            let mut holes_raw = Vec::with_capacity(inner_ids.len());
            for inner_id in inner_ids {
                holes_raw.push(read_curve_points_2d(
                    reader,
                    rec.id,
                    inner_id,
                    length_to_meters,
                    angle_to_radians,
                    circle_segments,
                    config.max_vertices_per_mesh,
                )?);
            }
            let tri = normalize_and_triangulate_polygon_with_holes(
                &outer_raw,
                &holes_raw,
                rec.id,
                &rec.type_name,
            )?;
            let outer = tri.points[..tri.outer_len].to_vec();
            let holes: Vec<Vec<[f64; 2]>> = tri
                .hole_ranges
                .iter()
                .map(|&(s, l)| tri.points[s..s + l].to_vec())
                .collect();
            Ok(SweptProfile2D::Triangulated {
                outer,
                holes,
                cap_verts: tri.points,
                cap_tris: tri.tris,
                smooth_side_walls: false,
            })
        }
        _ => Ok(SweptProfile2D::Unsupported {
            entity_id: rec.id,
            type_name: rec.type_name,
        }),
    }
}

fn read_i_shape_profile<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    circle_segments: usize,
) -> Result<SweptProfile2D, GeomError> {
    let pos2_id = opt_entity_ref(rec, 2)?;
    let width = req_real(rec, 3)? * length_to_meters;
    let depth = req_real(rec, 4)? * length_to_meters;
    let web_t = req_real(rec, 5)? * length_to_meters;
    let flange_t = req_real(rec, 6)? * length_to_meters;
    let fillet = read_optional_fillet(rec, 7, length_to_meters)?;

    if !width.is_finite()
        || !depth.is_finite()
        || !web_t.is_finite()
        || !flange_t.is_finite()
        || width <= 0.0
        || depth <= 0.0
        || web_t <= 0.0
        || flange_t <= 0.0
        || web_t >= width
        || 2.0 * flange_t >= depth
    {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcIShapeProfileDef dimensions are invalid",
        ));
    }

    let hx = 0.5 * width;
    let hy = 0.5 * depth;
    let hw = 0.5 * web_t;
    let iy = hy - flange_t;
    let max_fillet = (hx - hw).min(iy);
    let r = clamp_fillet(fillet, max_fillet);

    let mut pts = Vec::with_capacity(16);
    pts.push([-hx, -hy]);
    pts.push([hx, -hy]);
    pts.push([hx, -iy]);
    push_concave_fillet_arc(
        &mut pts,
        [hw, -iy],
        [1.0, 0.0],
        [0.0, 1.0],
        r,
        circle_segments,
    );
    push_concave_fillet_arc(
        &mut pts,
        [hw, iy],
        [0.0, -1.0],
        [1.0, 0.0],
        r,
        circle_segments,
    );
    pts.push([hx, iy]);
    pts.push([hx, hy]);
    pts.push([-hx, hy]);
    pts.push([-hx, iy]);
    push_concave_fillet_arc(
        &mut pts,
        [-hw, iy],
        [-1.0, 0.0],
        [0.0, -1.0],
        r,
        circle_segments,
    );
    push_concave_fillet_arc(
        &mut pts,
        [-hw, -iy],
        [0.0, 1.0],
        [-1.0, 0.0],
        r,
        circle_segments,
    );
    pts.push([-hx, -iy]);

    finish_parameterized_profile(reader, rec, pos2_id, length_to_meters, pts)
}

fn read_l_shape_profile<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    circle_segments: usize,
) -> Result<SweptProfile2D, GeomError> {
    let pos2_id = opt_entity_ref(rec, 2)?;
    let depth_raw = req_real(rec, 3)?;
    let width_raw = opt_real(rec, 4)?.unwrap_or(depth_raw);
    let thickness_raw = req_real(rec, 5)?;
    let fillet = read_optional_fillet(rec, 6, length_to_meters)?;

    let depth = depth_raw * length_to_meters;
    let width = width_raw * length_to_meters;
    let thickness = thickness_raw * length_to_meters;

    if !depth.is_finite()
        || !width.is_finite()
        || !thickness.is_finite()
        || depth <= 0.0
        || width <= 0.0
        || thickness <= 0.0
        || thickness >= width
        || thickness >= depth
    {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcLShapeProfileDef dimensions are invalid",
        ));
    }

    let hx = 0.5 * width;
    let hy = 0.5 * depth;
    let ix = -hx + thickness;
    let iy = -hy + thickness;
    let max_fillet = (width - thickness).min(depth - thickness);
    let r = clamp_fillet(fillet, max_fillet);

    let mut pts = Vec::with_capacity(12);
    pts.push([-hx, -hy]);
    pts.push([hx, -hy]);
    pts.push([hx, iy]);
    push_concave_fillet_arc(
        &mut pts,
        [ix, iy],
        [1.0, 0.0],
        [0.0, 1.0],
        r,
        circle_segments,
    );
    pts.push([ix, hy]);
    pts.push([-hx, hy]);

    finish_parameterized_profile(reader, rec, pos2_id, length_to_meters, pts)
}

fn read_t_shape_profile<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    circle_segments: usize,
) -> Result<SweptProfile2D, GeomError> {
    let pos2_id = opt_entity_ref(rec, 2)?;
    let depth = req_real(rec, 3)? * length_to_meters;
    let flange_w = req_real(rec, 4)? * length_to_meters;
    let web_t = req_real(rec, 5)? * length_to_meters;
    let flange_t = req_real(rec, 6)? * length_to_meters;
    let fillet = read_optional_fillet(rec, 7, length_to_meters)?;

    if !depth.is_finite()
        || !flange_w.is_finite()
        || !web_t.is_finite()
        || !flange_t.is_finite()
        || depth <= 0.0
        || flange_w <= 0.0
        || web_t <= 0.0
        || flange_t <= 0.0
        || web_t >= flange_w
        || flange_t >= depth
    {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcTShapeProfileDef dimensions are invalid",
        ));
    }

    let hx = 0.5 * flange_w;
    let hy = 0.5 * depth;
    let hw = 0.5 * web_t;
    let yf = hy - flange_t;
    let max_fillet = (hx - hw).min(depth - flange_t);
    let r = clamp_fillet(fillet, max_fillet);

    let mut pts = Vec::with_capacity(14);
    pts.push([-hw, -hy]);
    pts.push([hw, -hy]);
    push_concave_fillet_arc(
        &mut pts,
        [hw, yf],
        [0.0, -1.0],
        [1.0, 0.0],
        r,
        circle_segments,
    );
    pts.push([hx, yf]);
    pts.push([hx, hy]);
    pts.push([-hx, hy]);
    pts.push([-hx, yf]);
    push_concave_fillet_arc(
        &mut pts,
        [-hw, yf],
        [-1.0, 0.0],
        [0.0, -1.0],
        r,
        circle_segments,
    );

    finish_parameterized_profile(reader, rec, pos2_id, length_to_meters, pts)
}

fn read_u_shape_profile<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    circle_segments: usize,
) -> Result<SweptProfile2D, GeomError> {
    let pos2_id = opt_entity_ref(rec, 2)?;
    let depth = req_real(rec, 3)? * length_to_meters;
    let flange_w = req_real(rec, 4)? * length_to_meters;
    let web_t = req_real(rec, 5)? * length_to_meters;
    let flange_t = req_real(rec, 6)? * length_to_meters;
    let fillet = read_optional_fillet(rec, 7, length_to_meters)?;

    if !depth.is_finite()
        || !flange_w.is_finite()
        || !web_t.is_finite()
        || !flange_t.is_finite()
        || depth <= 0.0
        || flange_w <= 0.0
        || web_t <= 0.0
        || flange_t <= 0.0
        || web_t >= flange_w
        || 2.0 * flange_t >= depth
    {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcUShapeProfileDef dimensions are invalid",
        ));
    }

    let hx = 0.5 * flange_w;
    let hy = 0.5 * depth;
    let xw = -hx + web_t;
    let yb = -hy + flange_t;
    let yt = hy - flange_t;
    let max_fillet = (flange_w - web_t).min(0.5 * (depth - 2.0 * flange_t));
    let r = clamp_fillet(fillet, max_fillet);

    let mut pts = Vec::with_capacity(14);
    pts.push([-hx, -hy]);
    pts.push([hx, -hy]);
    pts.push([hx, yb]);
    push_concave_fillet_arc(
        &mut pts,
        [xw, yb],
        [1.0, 0.0],
        [0.0, 1.0],
        r,
        circle_segments,
    );
    push_concave_fillet_arc(
        &mut pts,
        [xw, yt],
        [0.0, -1.0],
        [1.0, 0.0],
        r,
        circle_segments,
    );
    pts.push([hx, yt]);
    pts.push([hx, hy]);
    pts.push([-hx, hy]);

    finish_parameterized_profile(reader, rec, pos2_id, length_to_meters, pts)
}

fn finish_parameterized_profile<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    pos2_id: Option<u64>,
    length_to_meters: f64,
    mut pts: Vec<[f64; 2]>,
) -> Result<SweptProfile2D, GeomError> {
    if let Some(pid) = pos2_id {
        let (origin, ux) = read_axis2_placement_2d(reader, rec.id, pid, length_to_meters)?;
        apply_2d_placement(&mut pts, origin, ux);
    }
    let (outer, cap_tris) = normalize_and_triangulate_polygon(&pts, rec.id, &rec.type_name)?;
    Ok(SweptProfile2D::Triangulated {
        cap_verts: outer.clone(),
        outer,
        holes: Vec::new(),
        cap_tris,
        smooth_side_walls: false,
    })
}

fn read_optional_fillet(
    rec: &EntityRecord,
    attr_idx: usize,
    length_to_meters: f64,
) -> Result<f64, GeomError> {
    match opt_real(rec, attr_idx)? {
        Some(r) => {
            let r_m = r * length_to_meters;
            if !r_m.is_finite() || r_m < 0.0 {
                return Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "FilletRadius must be finite and non-negative",
                ));
            }
            Ok(r_m)
        }
        None => Ok(0.0),
    }
}

#[inline]
fn clamp_fillet(r: f64, max_clearance: f64) -> f64 {
    if r <= 1e-9 || max_clearance <= 1e-9 {
        0.0
    } else {
        r.min(0.95 * max_clearance)
    }
}

fn push_concave_fillet_arc(
    pts: &mut Vec<[f64; 2]>,
    corner: [f64; 2],
    dir_in: [f64; 2],
    dir_out: [f64; 2],
    radius: f64,
    circle_segments: usize,
) {
    if radius <= 1e-9 {
        pts.push(corner);
        return;
    }
    let center = [
        corner[0] + radius * (dir_in[0] + dir_out[0]),
        corner[1] + radius * (dir_in[1] + dir_out[1]),
    ];
    let steps = (circle_segments / 4).max(2);
    for s in 0..=steps {
        let theta = std::f64::consts::FRAC_PI_2 * (s as f64) / (steps as f64);
        let (st, ct) = theta.sin_cos();
        pts.push([
            center[0] - radius * (ct * dir_out[0] + st * dir_in[0]),
            center[1] - radius * (ct * dir_out[1] + st * dir_in[1]),
        ]);
    }
}

fn apply_2d_placement(pts: &mut [[f64; 2]], origin: [f64; 2], ux: [f64; 2]) {
    let uy = [-ux[1], ux[0]];
    for p in pts {
        let lx = p[0];
        let ly = p[1];
        p[0] = origin[0] + ux[0] * lx + uy[0] * ly;
        p[1] = origin[1] + ux[1] * lx + uy[1] * ly;
    }
}

#[cfg(test)]
mod tests {
    use ifcr_schema::build_placement_table_bytes;
    use ifcr_step::{ScanLimits, build_inverse_graph, index_bytes};

    use crate::config::TessellationConfig;
    use crate::mesh::tessellate_products_bytes;
    use crate::step_io::{cross3, dot3};

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('profile.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
             FILE_SCHEMA(('IFC4'));\n\
             ENDSEC;\n\
             DATA;\n\
             {data}\
             ENDSEC;\n\
             END-ISO-10303-21;\n"
        )
        .into_bytes()
    }

    fn element_signed_volume(
        positions: &[f32],
        indices: &[i32],
        vertex_element: &[i32],
        target_elem: i32,
    ) -> f64 {
        let mut vol6 = 0.0_f64;
        for tri in indices.as_chunks::<3>().0 {
            if vertex_element[tri[0] as usize] != target_elem {
                continue;
            }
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
    fn tessellates_structural_i_l_t_u_steel_profiles() -> Result<(), Box<dyn std::error::Error>> {
        let step = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'Steel', $, $, $, $, (#10), #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n",
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#11 = IFCDIRECTION((0., 0., 1.));\n",
            // I-shape: W=0.2, D=0.4, tw=0.01, tf=0.02, L=3.0 => V = 0.0348
            "#20 = IFCISHAPEPROFILEDEF(.AREA., 'IPE', $, 0.2, 0.4, 0.01, 0.02, $, $, $);\n",
            "#21 = IFCEXTRUDEDAREASOLID(#20, $, #11, 3.0);\n",
            "#22 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#21));\n",
            "#23 = IFCPRODUCTDEFINITIONSHAPE($, $, (#22));\n",
            "#24 = IFCBEAM('0000000000000000000024', $, 'IBeam', $, $, $, #23, $, $);\n",
            // L-shape equal leg (Width=$): D=0.2, W=$, t=0.02, L=2.0 => V = 0.0152
            "#30 = IFCLSHAPEPROFILEDEF(.AREA., 'L200', $, 0.2, $, 0.02, $, $, $);\n",
            "#31 = IFCEXTRUDEDAREASOLID(#30, $, #11, 2.0);\n",
            "#32 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#31));\n",
            "#33 = IFCPRODUCTDEFINITIONSHAPE($, $, (#32));\n",
            "#34 = IFCMEMBER('0000000000000000000034', $, 'LAngle', $, $, $, #33, $, $);\n",
            // T-shape: D=0.3, W=0.2, tw=0.015, tf=0.02, L=4.0 => V = 0.0328
            "#40 = IFCTSHAPEPROFILEDEF(.AREA., 'T300', $, 0.3, 0.2, 0.015, 0.02, $, $, $, $, $);\n",
            "#41 = IFCEXTRUDEDAREASOLID(#40, $, #11, 4.0);\n",
            "#42 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#41));\n",
            "#43 = IFCPRODUCTDEFINITIONSHAPE($, $, (#42));\n",
            "#44 = IFCBEAM('0000000000000000000044', $, 'TBeam', $, $, $, #43, $, $);\n",
            // U-shape: D=0.3, W=0.15, tw=0.01, tf=0.015, L=5.0 => V = 0.0360
            "#50 = IFCUSHAPEPROFILEDEF(.AREA., 'U300', $, 0.3, 0.15, 0.01, 0.015, $, $, $);\n",
            "#51 = IFCEXTRUDEDAREASOLID(#50, $, #11, 5.0);\n",
            "#52 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#51));\n",
            "#53 = IFCPRODUCTDEFINITIONSHAPE($, $, (#52));\n",
            "#54 = IFCBEAM('0000000000000000000054', $, 'UBeam', $, $, $, #53, $, $);\n",
            // Filleted I-shape: FilletRadius=0.015 => larger volume than 0.0348
            "#60 = IFCISHAPEPROFILEDEF(.AREA., 'IPE-F', $, 0.2, 0.4, 0.01, 0.02, 0.015, $, $);\n",
            "#61 = IFCEXTRUDEDAREASOLID(#60, $, #11, 3.0);\n",
            "#62 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#61));\n",
            "#63 = IFCPRODUCTDEFINITIONSHAPE($, $, (#62));\n",
            "#64 = IFCBEAM('0000000000000000000064', $, 'IBeamF', $, $, $, #63, $, $);\n",
        ));

        let limits = ScanLimits::default();
        let index = index_bytes(&step, &limits)?;
        let inverse = build_inverse_graph(&step, &index, &limits)?;
        let placements = build_placement_table_bytes(&step, &index, &limits)?;
        let config = TessellationConfig::default();

        let chunk =
            tessellate_products_bytes(&step, &index, &inverse, &placements, &config, &limits)?;
        assert_eq!(chunk.element_ids, vec![24, 34, 44, 54, 64]);

        let v_i = element_signed_volume(
            &chunk.positions_f32,
            &chunk.indices_i32,
            &chunk.vertex_element,
            0,
        );
        let v_l = element_signed_volume(
            &chunk.positions_f32,
            &chunk.indices_i32,
            &chunk.vertex_element,
            1,
        );
        let v_t = element_signed_volume(
            &chunk.positions_f32,
            &chunk.indices_i32,
            &chunk.vertex_element,
            2,
        );
        let v_u = element_signed_volume(
            &chunk.positions_f32,
            &chunk.indices_i32,
            &chunk.vertex_element,
            3,
        );
        let v_if = element_signed_volume(
            &chunk.positions_f32,
            &chunk.indices_i32,
            &chunk.vertex_element,
            4,
        );

        assert!((v_i - 0.0348).abs() < 1e-5, "v_i={v_i}");
        assert!((v_l - 0.0152).abs() < 1e-5, "v_l={v_l}");
        assert!((v_t - 0.0328).abs() < 1e-5, "v_t={v_t}");
        assert!((v_u - 0.0360).abs() < 1e-5, "v_u={v_u}");
        assert!(
            v_if > v_i + 1e-4,
            "filleted volume {v_if} should exceed sharp {v_i}"
        );

        Ok(())
    }
}
