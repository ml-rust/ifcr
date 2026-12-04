//! Fast IFC extrusion/mesh tessellation and lazy B-Rep hydration cache.

/// Level-of-detail tier for streamed IFC geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshLod {
    /// Coarse bounding proxy for distant frustum tiles.
    Lod0,
    /// Fast pure-Rust extrusion and triangulated face set preview.
    Lod1,
    /// Full curved and boolean-evaluated B-Rep tessellation.
    Lod2,
}

#[cfg(test)]
mod tests {
    use super::MeshLod;

    #[test]
    fn lod_variants_are_distinct() {
        assert_ne!(MeshLod::Lod0, MeshLod::Lod2);
    }
}
