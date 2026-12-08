use std::collections::HashMap;

use crate::diagnostics::{DiagnosticReason, ImportDiagnosticReport};
use crate::trimesh::TriMesh;

/// Cached local-space prototype mesh referenced by one or more `IfcMappedItem` instances.
#[derive(Debug, Clone, PartialEq)]
pub struct MappedMeshProto {
    /// STEP `#id` of the shared mapped `IfcShapeRepresentation`.
    pub proto_id: u64,
    /// Local-space triangle mesh in meters.
    pub mesh: TriMesh,
}

/// Single instanced occurrence of a [`MappedMeshProto`] in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MappedInstance {
    /// Prototype identifier matching [`MappedMeshProto::proto_id`].
    pub proto_id: u64,
    /// STEP `#id` of the owning `IfcProduct`.
    pub entity_id: u64,
    /// Column-major 4x4 world transformation matrix in meters (shifted by `origin_shift_m`).
    pub world_transform: [f64; 16],
}

/// Tessellated scene separating instanced `IfcMappedItem` prototypes from unique product meshes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InstancedScene {
    /// Deduplicated prototype meshes referenced by [`Self::instances`].
    pub protos: Vec<MappedMeshProto>,
    /// Per-instance transforms referencing [`Self::protos`] by `proto_id`.
    pub instances: Vec<MappedInstance>,
    /// World-space meshes `(entity_id, mesh)` for non-instanced or boolean-modified products.
    pub unique_meshes: Vec<(u64, TriMesh)>,
    /// Structured import diagnostic counts and per-entity notes.
    pub diagnostics: ImportDiagnosticReport,
}

impl InstancedScene {
    /// Creates an empty [`InstancedScene`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of unique mapped prototypes.
    #[must_use]
    pub fn proto_count(&self) -> usize {
        self.protos.len()
    }

    /// Returns the number of mapped instances.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    /// Looks up a prototype mesh by its `proto_id`.
    #[must_use]
    pub fn proto(&self, proto_id: u64) -> Option<&MappedMeshProto> {
        self.protos.iter().find(|p| p.proto_id == proto_id)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ProtoNote {
    pub(crate) entity_id: u64,
    pub(crate) entity_type: String,
    pub(crate) reason: DiagnosticReason,
    pub(crate) detail: String,
}

#[derive(Debug, Clone)]
pub(crate) struct CachedProto {
    pub(crate) mesh: TriMesh,
    pub(crate) sub_depth: usize,
    pub(crate) notes: Vec<ProtoNote>,
}

#[derive(Debug, Default)]
pub(crate) struct ProtoCache {
    entries: HashMap<u64, CachedProto>,
}

impl ProtoCache {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn get(&self, mapped_repr_id: u64) -> Option<&CachedProto> {
        self.entries.get(&mapped_repr_id)
    }

    pub(crate) fn insert(&mut self, mapped_repr_id: u64, entry: CachedProto) {
        self.entries.insert(mapped_repr_id, entry);
    }
}
