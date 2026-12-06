use std::io::{Read, Seek};

use crate::config::TessellationConfig;
use crate::curve::read_curve_points_2d;
use crate::error::GeomError;
use crate::polygon::{
    normalize_and_triangulate_polygon, normalize_and_triangulate_polygon_with_holes,
};
use crate::step_io::{
    EntityReader, invalid_geom, opt_entity_ref, read_axis2_placement_2d, req_entity_ref,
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
    Unsupported,
}

pub(crate) fn read_swept_profile_2d<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    profile_id: u64,
    length_to_meters: f64,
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
            for i in 1..(circle_segments - 1) {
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
        "IFCARBITRARYCLOSEDPROFILEDEF" => {
            let curve_id = req_entity_ref(&rec, 2)?;
            let raw_pts = read_curve_points_2d(
                reader,
                rec.id,
                curve_id,
                length_to_meters,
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
        _ => Ok(SweptProfile2D::Unsupported),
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
