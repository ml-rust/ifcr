use crate::error::GeomError;

/// Level-of-detail tier for streamed IFC geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MeshLod {
    /// Coarse bounding proxy for distant frustum tiles.
    Lod0,
    /// Fast pure-Rust extrusion and triangulated face set preview.
    #[default]
    Lod1,
    /// Full curved and boolean-evaluated B-Rep tessellation.
    Lod2,
}

/// Resource limits and tessellation fidelity parameters for IFC geometry extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TessellationConfig {
    /// Number of segments used to discretize circular profiles (`>= 3`, default: `24`).
    pub circle_segments: usize,
    /// Maximum vertices allowed in a single [`crate::HostMeshChunk`] (default: `4_000_000`).
    pub max_vertices_per_mesh: usize,
    /// Maximum triangles allowed in a single [`crate::HostMeshChunk`] (default: `8_000_000`).
    pub max_triangles_per_mesh: usize,
    /// Maximum nested `IfcMappedItem` traversal depth (default: `16`).
    pub max_repr_depth: usize,
    /// Relative-to-center (RTC) origin shift in meters subtracted in `f64` before `F32` narrowing.
    pub origin_shift_m: [f64; 3],
    /// Skip emitting `IfcOpeningElement` products into output meshes (default: `false`).
    pub skip_opening_elements: bool,
    /// Subtract voiding `IfcOpeningElement` geometry from host elements via `IfcRelVoidsElement`
    /// using boolean CSG difference (default: `false`).
    pub apply_void_openings: bool,
    /// Extrude a fallback wall prism along `'Axis'` when an `IfcWall` or `IfcWallStandardCase`
    /// has an `'Axis'` representation and no `'Body'` representation (default: `true`).
    pub axis_wall_fallback: bool,
}

impl Default for TessellationConfig {
    fn default() -> Self {
        Self {
            circle_segments: 24,
            max_vertices_per_mesh: 4_000_000,
            max_triangles_per_mesh: 8_000_000,
            max_repr_depth: 16,
            origin_shift_m: [0.0; 3],
            skip_opening_elements: false,
            apply_void_openings: false,
            axis_wall_fallback: true,
        }
    }
}

impl TessellationConfig {
    /// Validates that segment counts and origin shift coordinates are well-formed.
    pub fn validate(&self) -> Result<(), GeomError> {
        if self.circle_segments < 3 {
            return Err(GeomError::InvalidGeometry {
                entity_id: 0,
                entity_type: "TESSELLATION_CONFIG".to_owned(),
                detail: "circle_segments must be at least 3",
            });
        }
        if !self.origin_shift_m.iter().all(|v| v.is_finite()) {
            return Err(GeomError::InvalidGeometry {
                entity_id: 0,
                entity_type: "TESSELLATION_CONFIG".to_owned(),
                detail: "origin_shift_m components must be finite",
            });
        }
        Ok(())
    }
}
