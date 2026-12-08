use std::collections::HashMap;

use crate::config::TessellationConfig;
use crate::error::GeomError;
use crate::step_io::{cross3, det3_mat4, dot3, sub3, transform_point3};

/// Intermediate double-precision triangle mesh in meters before `f32` narrowing.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TriMesh {
    /// Vertex positions `[x, y, z]` in meters.
    pub verts: Vec<[f64; 3]>,
    /// 0-based triangle vertex index triples.
    pub tris: Vec<[u32; 3]>,
}

impl TriMesh {
    /// Creates an empty [`TriMesh`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when the mesh contains zero vertices or zero triangles.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.verts.is_empty() || self.tris.is_empty()
    }

    /// Returns the number of vertices in this mesh.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.verts.len()
    }

    /// Returns the number of triangles in this mesh.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    pub(crate) fn check_limits(&self, config: &TessellationConfig) -> Result<(), GeomError> {
        if self.verts.len() > config.max_vertices_per_mesh
            || i32::try_from(self.verts.len()).is_err()
        {
            return Err(GeomError::LimitExceeded {
                kind: "max_vertices_per_mesh",
                actual: self.verts.len() as u64,
                limit: config.max_vertices_per_mesh.min(i32::MAX as usize) as u64,
            });
        }
        if self.tris.len() > config.max_triangles_per_mesh {
            return Err(GeomError::LimitExceeded {
                kind: "max_triangles_per_mesh",
                actual: self.tris.len() as u64,
                limit: config.max_triangles_per_mesh as u64,
            });
        }
        Ok(())
    }

    pub(crate) fn append_face(
        &mut self,
        face_verts: &[[f64; 3]],
        face_tris: &[[u32; 3]],
        config: &TessellationConfig,
    ) -> Result<(), GeomError> {
        let next_v = self.verts.len().saturating_add(face_verts.len());
        if next_v > config.max_vertices_per_mesh || i32::try_from(next_v).is_err() {
            return Err(GeomError::LimitExceeded {
                kind: "max_vertices_per_mesh",
                actual: next_v as u64,
                limit: config.max_vertices_per_mesh.min(i32::MAX as usize) as u64,
            });
        }
        let next_t = self.tris.len().saturating_add(face_tris.len());
        if next_t > config.max_triangles_per_mesh {
            return Err(GeomError::LimitExceeded {
                kind: "max_triangles_per_mesh",
                actual: next_t as u64,
                limit: config.max_triangles_per_mesh as u64,
            });
        }
        let base = self.verts.len() as u32;
        self.verts.extend_from_slice(face_verts);
        for &[a, b, c] in face_tris {
            self.tris.push([base + a, base + b, base + c]);
        }
        Ok(())
    }

    pub(crate) fn merge(
        &mut self,
        other: &TriMesh,
        config: &TessellationConfig,
    ) -> Result<(), GeomError> {
        self.append_face(&other.verts, &other.tris, config)
    }

    pub(crate) fn transform(&mut self, mat: [f64; 16]) {
        for v in &mut self.verts {
            *v = transform_point3(mat, *v);
        }
        if det3_mat4(mat) < 0.0 {
            self.flip_winding();
        }
    }

    pub(crate) fn flip_winding(&mut self) {
        for tri in &mut self.tris {
            tri.swap(1, 2);
        }
    }

    /// Computes the axis-aligned bounding box `([min_x, min_y, min_z], [max_x, max_y, max_z])`.
    #[must_use]
    pub fn aabb(&self) -> Option<([f64; 3], [f64; 3])> {
        if self.verts.is_empty() {
            return None;
        }
        let mut min_p = [f64::INFINITY; 3];
        let mut max_p = [f64::NEG_INFINITY; 3];
        for v in &self.verts {
            for axis in 0..3 {
                min_p[axis] = min_p[axis].min(v[axis]);
                max_p[axis] = max_p[axis].max(v[axis]);
            }
        }
        Some((min_p, max_p))
    }

    /// Computes the signed volume of the mesh relative to its first vertex.
    #[must_use]
    pub fn signed_volume(&self) -> f64 {
        let Some(&origin) = self.verts.first() else {
            return 0.0;
        };
        let mut vol6 = 0.0_f64;
        for &[i0, i1, i2] in &self.tris {
            let a = sub3(self.verts[i0 as usize], origin);
            let b = sub3(self.verts[i1 as usize], origin);
            let c = sub3(self.verts[i2 as usize], origin);
            vol6 += dot3(a, cross3(b, c));
        }
        vol6 / 6.0
    }

    pub(crate) fn is_watertight_closed(&self) -> bool {
        if self.tris.len() < 4 {
            return false;
        }
        let Some((min_p, max_p)) = self.aabb() else {
            return false;
        };
        let diag = ((max_p[0] - min_p[0]).powi(2)
            + (max_p[1] - min_p[1]).powi(2)
            + (max_p[2] - min_p[2]).powi(2))
        .sqrt()
        .max(1.0);
        let cell = 1e-6 * diag;
        let quant = |p: [f64; 3]| -> [i64; 3] {
            [
                ((p[0] - min_p[0]) / cell).round() as i64,
                ((p[1] - min_p[1]) / cell).round() as i64,
                ((p[2] - min_p[2]) / cell).round() as i64,
            ]
        };

        let mut undirected: HashMap<([i64; 3], [i64; 3]), usize> =
            HashMap::with_capacity(self.tris.len() * 3);
        for &[i0, i1, i2] in &self.tris {
            let q = [
                quant(self.verts[i0 as usize]),
                quant(self.verts[i1 as usize]),
                quant(self.verts[i2 as usize]),
            ];
            for e in 0..3 {
                let a = q[e];
                let b = q[(e + 1) % 3];
                if a == b {
                    continue;
                }
                let key = if a <= b { (a, b) } else { (b, a) };
                *undirected.entry(key).or_insert(0) += 1;
            }
        }
        !undirected.is_empty() && undirected.values().all(|&cnt| cnt % 2 == 0)
    }
}
