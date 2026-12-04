use std::io::{Read, Seek};

use ifcr_step::{EntityIndex, ScanLimits};

use crate::error::SchemaError;
use crate::guid::IfcGuid;
use crate::step_access::{
    EntityReader, check_ref_exists, check_u32_limit, opt_string, req_entity_ref,
    req_entity_ref_slice, req_guid, resolve_slot, span_at,
};

/// Sentinel spatial node index indicating the absence of an aggregate parent.
pub const NO_NODE: u32 = u32::MAX;

/// Classification of an IFC4 / IFC4.3 spatial structure element or project root.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpatialNodeKind {
    /// `IfcProject` root context.
    Project,
    /// `IfcSite`.
    Site,
    /// `IfcBuilding`.
    Building,
    /// `IfcBuildingStorey`.
    BuildingStorey,
    /// `IfcSpace`.
    Space,
    /// `IfcSpatialZone`.
    SpatialZone,
    /// IFC4.3 `IfcFacility`.
    Facility,
    /// IFC4.3 `IfcFacilityPart` / `IfcFacilityPartCommon`.
    FacilityPart,
    /// IFC4.3 `IfcBridge`.
    Bridge,
    /// IFC4.3 `IfcBridgePart`.
    BridgePart,
    /// IFC4.3 `IfcRoad`.
    Road,
    /// IFC4.3 `IfcRoadPart`.
    RoadPart,
    /// IFC4.3 `IfcRailway`.
    Railway,
    /// IFC4.3 `IfcRailwayPart`.
    RailwayPart,
    /// IFC4.3 `IfcMarineFacility`.
    MarineFacility,
    /// IFC4.3 `IfcMarinePart`.
    MarinePart,
    /// `IfcExternalSpatialElement`.
    ExternalSpatialElement,
}

impl SpatialNodeKind {
    /// Maps an uppercase STEP entity type name to its [`SpatialNodeKind`], or `None` for
    /// non-spatial entities.
    #[must_use]
    pub fn from_type_name(name: &str) -> Option<Self> {
        match name {
            "IFCPROJECT" => Some(Self::Project),
            "IFCSITE" => Some(Self::Site),
            "IFCBUILDING" => Some(Self::Building),
            "IFCBUILDINGSTOREY" => Some(Self::BuildingStorey),
            "IFCSPACE" => Some(Self::Space),
            "IFCSPATIALZONE" => Some(Self::SpatialZone),
            "IFCFACILITY" => Some(Self::Facility),
            "IFCFACILITYPART" | "IFCFACILITYPARTCOMMON" => Some(Self::FacilityPart),
            "IFCBRIDGE" => Some(Self::Bridge),
            "IFCBRIDGEPART" => Some(Self::BridgePart),
            "IFCROAD" => Some(Self::Road),
            "IFCROADPART" => Some(Self::RoadPart),
            "IFCRAILWAY" => Some(Self::Railway),
            "IFCRAILWAYPART" => Some(Self::RailwayPart),
            "IFCMARINEFACILITY" => Some(Self::MarineFacility),
            "IFCMARINEPART" => Some(Self::MarinePart),
            "IFCEXTERNALSPATIALELEMENT" => Some(Self::ExternalSpatialElement),
            _ => None,
        }
    }
}

/// Flat Structure-of-Arrays and dense `u32` CSR hierarchy of IFC spatial containers, contained
/// products, and voiding openings.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SpatialTree {
    /// Dense node indices of root spatial nodes (`parent_node[n] == NO_NODE`).
    pub root_nodes: Vec<u32>,
    /// Sorted ascending STEP `#id` of each spatial node.
    pub entity_ids: Vec<u64>,
    /// Dense `EntityIndex` slot of each spatial node, aligned with `entity_ids`.
    pub entity_slots: Vec<u32>,
    /// Decoded `GlobalId` of each spatial node.
    pub guids: Vec<IfcGuid>,
    /// IFC spatial classification of each spatial node.
    pub kinds: Vec<SpatialNodeKind>,
    /// Optional `Name` attribute of each spatial node.
    pub names: Vec<Option<String>>,
    /// Optional `LongName` attribute of each spatial node.
    pub long_names: Vec<Option<String>>,
    /// Dense parent spatial node index (`NO_NODE` for root nodes).
    pub parent_node: Vec<u32>,
    /// CSR row pointer array (length `num_nodes + 1`) for child spatial nodes (`IfcRelAggregates`).
    pub child_row_ptr: Vec<u32>,
    /// Flattened child spatial node indices.
    pub child_col_idx: Vec<u32>,
    /// CSR row pointer array (length `num_nodes + 1`) for contained elements
    /// (`IfcRelContainedInSpatialStructure`).
    pub contained_row_ptr: Vec<u32>,
    /// Flattened dense `EntityIndex` slots of contained `IfcProduct` elements.
    pub contained_col_idx: Vec<u32>,
    /// CSR row pointer array (length `index.len() + 1`) indexed by `EntityIndex` slot for
    /// voiding `IfcOpeningElement` relations (`IfcRelVoidsElement`).
    pub opening_row_ptr: Vec<u32>,
    /// Flattened dense `EntityIndex` slots of `IfcOpeningElement` entities.
    pub opening_col_idx: Vec<u32>,
}

impl SpatialTree {
    /// Returns the number of spatial nodes in the tree.
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.entity_ids.len()
    }

    /// Returns `true` when the tree contains zero spatial nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entity_ids.is_empty()
    }

    /// Looks up the dense spatial node index for STEP `entity_id` in `O(log N)` time.
    #[must_use]
    pub fn node_by_entity_id(&self, entity_id: u64) -> Option<u32> {
        let idx = self.entity_ids.binary_search(&entity_id).ok()?;
        u32::try_from(idx).ok()
    }

    /// Returns the dense spatial node indices of direct aggregate children of `node`.
    #[must_use]
    pub fn children(&self, node: u32) -> &[u32] {
        csr_slice(&self.child_row_ptr, &self.child_col_idx, node)
    }

    /// Returns the dense `EntityIndex` slots of products directly contained in spatial `node`.
    #[must_use]
    pub fn contained(&self, node: u32) -> &[u32] {
        csr_slice(&self.contained_row_ptr, &self.contained_col_idx, node)
    }

    /// Returns the dense `EntityIndex` slots of opening elements voiding `element_slot`.
    #[must_use]
    pub fn openings(&self, element_slot: u32) -> &[u32] {
        csr_slice(&self.opening_row_ptr, &self.opening_col_idx, element_slot)
    }

    /// Looks up `entity_id` in `index` and returns the dense `EntityIndex` slots of its voiding
    /// opening elements.
    #[must_use]
    pub fn openings_by_id(&self, index: &EntityIndex, entity_id: u64) -> &[u32] {
        let Ok(slot) = index.ids().binary_search(&entity_id) else {
            return &[];
        };
        let Ok(slot_u32) = u32::try_from(slot) else {
            return &[];
        };
        self.openings(slot_u32)
    }
}

/// Builds a [`SpatialTree`] from an in-memory STEP byte slice and its [`EntityIndex`].
pub fn build_spatial_tree_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    limits: &ScanLimits,
) -> Result<SpatialTree, SchemaError> {
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    build_spatial_tree_impl(&mut reader)
}

/// Builds a [`SpatialTree`] from a seekable STEP stream and its [`EntityIndex`].
pub fn build_spatial_tree_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    limits: &ScanLimits,
) -> Result<SpatialTree, SchemaError> {
    let mut ent_reader = EntityReader::from_reader(reader, index, limits);
    build_spatial_tree_impl(&mut ent_reader)
}

fn build_spatial_tree_impl<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
) -> Result<SpatialTree, SchemaError> {
    let index = reader.index;
    let total_entities = index.len();
    let _ = check_u32_limit(total_entities, "spatial_index_entities")?;

    let type_kinds = classify_type_table(index);
    let agg_tid = index.types.id_of("IFCRELAGGREGATES");
    let contained_tid = index.types.id_of("IFCRELCONTAINEDINSPATIALSTRUCTURE");
    let void_tid = index.types.id_of("IFCRELVOIDSELEMENT");

    let mut spatial_slots: Vec<(u32, SpatialNodeKind)> = Vec::new();
    let mut agg_slots: Vec<u32> = Vec::new();
    let mut contained_slots: Vec<u32> = Vec::new();
    let mut void_slots: Vec<u32> = Vec::new();

    for (slot_usize, &tid) in index.type_ids().iter().enumerate() {
        let slot = slot_usize as u32;
        if let Some(kind) = type_kinds.get(tid as usize).copied().flatten() {
            spatial_slots.push((slot, kind));
        } else if Some(tid) == agg_tid {
            agg_slots.push(slot);
        } else if Some(tid) == contained_tid {
            contained_slots.push(slot);
        } else if Some(tid) == void_tid {
            void_slots.push(slot);
        }
    }

    let num_nodes = spatial_slots.len();
    let _ = check_u32_limit(num_nodes, "spatial_nodes")?;

    let mut entity_ids = Vec::with_capacity(num_nodes);
    let mut entity_slots = Vec::with_capacity(num_nodes);
    let mut kinds = Vec::with_capacity(num_nodes);
    for &(slot, kind) in &spatial_slots {
        let span = span_at(index, slot)?;
        entity_ids.push(span.id);
        entity_slots.push(slot);
        kinds.push(kind);
    }

    let mut guids = vec![IfcGuid::from_bytes([0_u8; 16]); num_nodes];
    let mut names: Vec<Option<String>> = vec![None; num_nodes];
    let mut long_names: Vec<Option<String>> = vec![None; num_nodes];

    hydrate_spatial_nodes(
        reader,
        &entity_slots,
        &kinds,
        &mut guids,
        &mut names,
        &mut long_names,
    )?;

    let mut child_edges: Vec<(u32, u32)> = Vec::new();
    hydrate_aggregates(reader, &agg_slots, &entity_ids, &mut child_edges)?;

    let mut contained_edges: Vec<(u32, u32)> = Vec::new();
    hydrate_contained(reader, &contained_slots, &entity_ids, &mut contained_edges)?;

    let mut opening_edges: Vec<(u32, u32)> = Vec::new();
    hydrate_voids(reader, &void_slots, &mut opening_edges)?;

    child_edges.sort_unstable();
    child_edges.dedup();

    let mut parent_node = vec![NO_NODE; num_nodes];
    for &(parent, child) in &child_edges {
        let Some(slot) = parent_node.get_mut(child as usize) else {
            continue;
        };
        if *slot != NO_NODE {
            let child_id = entity_ids.get(child as usize).copied().unwrap_or(0);
            return Err(SchemaError::InvalidAttribute {
                entity_id: child_id,
                entity_type: "SPATIAL".to_owned(),
                attr_index: 0,
                detail: "spatial node has multiple aggregate parents",
            });
        }
        *slot = parent;
    }

    let (child_row_ptr, child_col_idx) =
        edges_to_csr(num_nodes, child_edges, "spatial_child_edges")?;
    detect_spatial_cycles(&entity_ids, &child_row_ptr, &child_col_idx)?;

    let mut root_nodes = Vec::new();
    for (node_idx, &p) in parent_node.iter().enumerate() {
        if p == NO_NODE {
            root_nodes.push(node_idx as u32);
        }
    }

    let (contained_row_ptr, contained_col_idx) =
        edges_to_csr(num_nodes, contained_edges, "spatial_contained_edges")?;
    let (opening_row_ptr, opening_col_idx) =
        edges_to_csr(total_entities, opening_edges, "spatial_opening_edges")?;

    Ok(SpatialTree {
        root_nodes,
        entity_ids,
        entity_slots,
        guids,
        kinds,
        names,
        long_names,
        parent_node,
        child_row_ptr,
        child_col_idx,
        contained_row_ptr,
        contained_col_idx,
        opening_row_ptr,
        opening_col_idx,
    })
}

fn classify_type_table(index: &EntityIndex) -> Vec<Option<SpatialNodeKind>> {
    let mut kinds = Vec::with_capacity(index.types.len());
    for tid in 0..index.types.len() {
        let kind = index
            .types
            .resolve(tid as u32)
            .and_then(SpatialNodeKind::from_type_name);
        kinds.push(kind);
    }
    kinds
}

fn hydrate_spatial_nodes<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    entity_slots: &[u32],
    kinds: &[SpatialNodeKind],
    guids: &mut [IfcGuid],
    names: &mut [Option<String>],
    long_names: &mut [Option<String>],
) -> Result<(), SchemaError> {
    let ordered = reader.spans_for_slots(entity_slots)?;

    for (node_idx, span) in ordered {
        let rec = reader.read_simple_span(span)?;
        let guid = req_guid(&rec, 0)?;
        let name = opt_string(&rec, 2)?.map(str::to_owned);
        let kind = kinds.get(node_idx).copied();
        let long_idx = match kind {
            Some(SpatialNodeKind::Project) => 5,
            _ => 7,
        };
        let long_name = opt_string(&rec, long_idx)?.map(str::to_owned);
        if let Some(dst) = guids.get_mut(node_idx) {
            *dst = guid;
        }
        if let Some(dst) = names.get_mut(node_idx) {
            *dst = name;
        }
        if let Some(dst) = long_names.get_mut(node_idx) {
            *dst = long_name;
        }
    }
    Ok(())
}

fn hydrate_aggregates<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    agg_slots: &[u32],
    spatial_ids: &[u64],
    child_edges: &mut Vec<(u32, u32)>,
) -> Result<(), SchemaError> {
    let ordered = reader.spans_for_slots(agg_slots)?;
    for (_, span) in ordered {
        let rec = reader.read_simple_span(span)?;
        let relating_id = req_entity_ref(&rec, 4)?;
        check_ref_exists(reader.index, rec.id, relating_id)?;
        let related_ids = req_entity_ref_slice(&rec, 5)?;
        let parent_node = spatial_ids
            .binary_search(&relating_id)
            .ok()
            .map(|i| i as u32);
        for child_id in related_ids {
            check_ref_exists(reader.index, rec.id, child_id)?;
            if let Some(parent) = parent_node
                && let Ok(child_idx) = spatial_ids.binary_search(&child_id)
            {
                child_edges.push((parent, child_idx as u32));
            }
        }
    }
    Ok(())
}

fn hydrate_contained<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    contained_slots: &[u32],
    spatial_ids: &[u64],
    contained_edges: &mut Vec<(u32, u32)>,
) -> Result<(), SchemaError> {
    let ordered = reader.spans_for_slots(contained_slots)?;
    for (_, span) in ordered {
        let rec = reader.read_simple_span(span)?;
        let related_ids = req_entity_ref_slice(&rec, 4)?;
        let relating_id = req_entity_ref(&rec, 5)?;
        check_ref_exists(reader.index, rec.id, relating_id)?;
        let Ok(structure_idx) = spatial_ids.binary_search(&relating_id) else {
            return Err(SchemaError::InvalidAttribute {
                entity_id: rec.id,
                entity_type: rec.type_name,
                attr_index: 5,
                detail: "RelatingStructure is not a spatial structure element",
            });
        };
        let structure_node = structure_idx as u32;
        for elem_id in related_ids {
            let elem_slot = resolve_slot(reader.index, rec.id, elem_id)?;
            contained_edges.push((structure_node, elem_slot));
        }
    }
    Ok(())
}

fn hydrate_voids<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    void_slots: &[u32],
    opening_edges: &mut Vec<(u32, u32)>,
) -> Result<(), SchemaError> {
    let ordered = reader.spans_for_slots(void_slots)?;
    for (_, span) in ordered {
        let rec = reader.read_simple_span(span)?;
        let building_elem_id = req_entity_ref(&rec, 4)?;
        let opening_elem_id = req_entity_ref(&rec, 5)?;
        let elem_slot = resolve_slot(reader.index, rec.id, building_elem_id)?;
        let opening_slot = resolve_slot(reader.index, rec.id, opening_elem_id)?;
        opening_edges.push((elem_slot, opening_slot));
    }
    Ok(())
}

fn detect_spatial_cycles(
    entity_ids: &[u64],
    child_row_ptr: &[u32],
    child_col_idx: &[u32],
) -> Result<(), SchemaError> {
    let n = entity_ids.len();
    let mut color = vec![0_u8; n];
    let mut stack: Vec<(u32, usize)> = Vec::new();

    for start in 0..n {
        if color.get(start).copied().unwrap_or(2) != 0 {
            continue;
        }
        if let Some(c) = color.get_mut(start) {
            *c = 1;
        }
        let start_cursor = child_row_ptr.get(start).copied().unwrap_or(0) as usize;
        stack.push((start as u32, start_cursor));

        while let Some(&(u, cursor)) = stack.last() {
            let end = child_row_ptr.get(u as usize + 1).copied().unwrap_or(0) as usize;
            if cursor < end {
                if let Some(frame) = stack.last_mut() {
                    frame.1 += 1;
                }
                let Some(&v) = child_col_idx.get(cursor) else {
                    continue;
                };
                let v_usize = v as usize;
                match color.get(v_usize).copied().unwrap_or(2) {
                    1 => {
                        let entity_id = entity_ids.get(v_usize).copied().unwrap_or(0);
                        return Err(SchemaError::CycleDetected {
                            kind: "spatial",
                            entity_id,
                        });
                    }
                    0 => {
                        if let Some(c) = color.get_mut(v_usize) {
                            *c = 1;
                        }
                        let v_cursor = child_row_ptr.get(v_usize).copied().unwrap_or(0) as usize;
                        stack.push((v, v_cursor));
                    }
                    _ => {}
                }
            } else {
                if let Some(c) = color.get_mut(u as usize) {
                    *c = 2;
                }
                stack.pop();
            }
        }
    }

    Ok(())
}

fn edges_to_csr(
    num_rows: usize,
    mut edges: Vec<(u32, u32)>,
    limit_kind: &'static str,
) -> Result<(Vec<u32>, Vec<u32>), SchemaError> {
    let _ = check_u32_limit(edges.len(), limit_kind)?;
    edges.sort_unstable();
    edges.dedup();

    let mut row_ptr = vec![0_u32; num_rows + 1];
    let mut col_idx = Vec::with_capacity(edges.len());
    for &(row, col) in &edges {
        if let Some(slot) = row_ptr.get_mut(row as usize + 1) {
            *slot += 1;
        }
        col_idx.push(col);
    }

    let mut acc = 0_u32;
    for slot in &mut row_ptr {
        acc += *slot;
        *slot = acc;
    }
    Ok((row_ptr, col_idx))
}

fn csr_slice<'a>(row_ptr: &[u32], col_idx: &'a [u32], row: u32) -> &'a [u32] {
    let idx = row as usize;
    let Some(&start) = row_ptr.get(idx) else {
        return &[];
    };
    let Some(&end) = row_ptr.get(idx + 1) else {
        return &[];
    };
    col_idx
        .get(start as usize..end as usize)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use ifcr_step::{ScanLimits, index_bytes};

    use super::{NO_NODE, SpatialNodeKind, build_spatial_tree_bytes, build_spatial_tree_reader};
    use crate::error::SchemaError;

    fn wrap_step(schema: &str, data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('s.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
             FILE_SCHEMA(('{schema}'));\n\
             ENDSEC;\n\
             DATA;\n\
             {data}\
             ENDSEC;\n\
             END-ISO-10303-21;\n"
        )
        .into_bytes()
    }

    #[test]
    fn builds_ifc4_hierarchy_contained_voids_and_reader_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        let step = wrap_step(
            "IFC4",
            concat!(
                "#1 = IFCPROJECT('0000000000000000000001', $, 'Proj', $, $, 'LongProj', $, $, $);\n",
                "#2 = IFCSITE('0000000000000000000002', $, 'Site', $, $, $, $, 'SiteLong');\n",
                "#3 = IFCBUILDING('0000000000000000000003', $, 'Bldg', $, $, $, $, 'BldgLong');\n",
                "#4 = IFCBUILDINGSTOREY('0000000000000000000004', $, 'L1', $, $, $, $, 'Level 1', .ELEMENT., 0.);\n",
                "#5 = IFCSPACE('0000000000000000000005', $, 'Room 101', $, $, $, $, 'Office');\n",
                "#10 = IFCRELAGGREGATES('0000000000000000000010', $, $, $, #1, (#2));\n",
                "#11 = IFCRELAGGREGATES('0000000000000000000011', $, $, $, #2, (#3));\n",
                "#12 = IFCRELAGGREGATES('0000000000000000000012', $, $, $, #3, (#4));\n",
                "#13 = IFCRELAGGREGATES('0000000000000000000013', $, $, $, #4, (#5));\n",
                "#20 = IFCWALL('0000000000000000000020', $, 'W1', $, $, $, $);\n",
                "#21 = IFCOPENINGELEMENT('0000000000000000000021', $, 'Op1', $, $, $, $);\n",
                "#30 = IFCRELCONTAINEDINSPATIALSTRUCTURE('0000000000000000000030', $, $, $, (#20), #4);\n",
                "#31 = IFCRELVOIDSELEMENT('0000000000000000000031', $, $, $, #20, #21);\n",
            ),
        );

        let limits = ScanLimits::default();
        let index = index_bytes(&step, &limits)?;
        let tree_bytes = build_spatial_tree_bytes(&step, &index, &limits)?;
        let tree_reader = build_spatial_tree_reader(&mut Cursor::new(&step), &index, &limits)?;
        assert_eq!(tree_bytes, tree_reader);

        assert_eq!(tree_bytes.num_nodes(), 5);
        assert!(!tree_bytes.is_empty());

        let n_proj = tree_bytes.node_by_entity_id(1).ok_or("missing project")?;
        let n_site = tree_bytes.node_by_entity_id(2).ok_or("missing site")?;
        let n_bldg = tree_bytes.node_by_entity_id(3).ok_or("missing building")?;
        let n_storey = tree_bytes.node_by_entity_id(4).ok_or("missing storey")?;
        let n_space = tree_bytes.node_by_entity_id(5).ok_or("missing space")?;

        assert_eq!(tree_bytes.root_nodes, vec![n_proj]);
        assert_eq!(tree_bytes.parent_node[n_proj as usize], NO_NODE);
        assert_eq!(tree_bytes.parent_node[n_site as usize], n_proj);
        assert_eq!(tree_bytes.kinds[n_proj as usize], SpatialNodeKind::Project);
        assert_eq!(
            tree_bytes.kinds[n_storey as usize],
            SpatialNodeKind::BuildingStorey
        );
        assert_eq!(tree_bytes.names[n_proj as usize].as_deref(), Some("Proj"));
        assert_eq!(
            tree_bytes.long_names[n_proj as usize].as_deref(),
            Some("LongProj")
        );
        assert_eq!(
            tree_bytes.long_names[n_space as usize].as_deref(),
            Some("Office")
        );

        assert_eq!(tree_bytes.children(n_proj), &[n_site]);
        assert_eq!(tree_bytes.children(n_site), &[n_bldg]);
        assert_eq!(tree_bytes.children(n_bldg), &[n_storey]);
        assert_eq!(tree_bytes.children(n_storey), &[n_space]);
        assert_eq!(tree_bytes.children(n_space), &[] as &[u32]);

        let wall_slot = index.ids().binary_search(&20).map_err(|_| "wall slot")? as u32;
        let opening_slot = index.ids().binary_search(&21).map_err(|_| "opening slot")? as u32;
        assert_eq!(tree_bytes.contained(n_storey), &[wall_slot]);
        assert_eq!(tree_bytes.contained(n_bldg), &[] as &[u32]);
        assert_eq!(tree_bytes.openings(wall_slot), &[opening_slot]);
        assert_eq!(tree_bytes.openings_by_id(&index, 20), &[opening_slot]);
        assert_eq!(tree_bytes.openings_by_id(&index, 9999), &[] as &[u32]);
        Ok(())
    }

    #[test]
    fn builds_ifc4x3_facility_and_facility_part() -> Result<(), Box<dyn std::error::Error>> {
        let step = wrap_step(
            "IFC4X3_ADD2",
            concat!(
                "#100 = IFCPROJECT('0000000000000000000001', $, 'Infra', $, $, $, $, $, $);\n",
                "#200 = IFCFACILITY('0000000000000000000002', $, 'MainLine', $, $, $, $, 'Line 1');\n",
                "#300 = IFCFACILITYPART('0000000000000000000003', $, 'Span1', $, $, $, $, 'Viaduct Span');\n",
                "#400 = IFCROAD('0000000000000000000004', $, 'Highway', $, $, $, $, $);\n",
                "#500 = IFCROADPART('0000000000000000000005', $, 'Deck', $, $, $, $, $);\n",
                "#600 = IFCRELAGGREGATES('0000000000000000000010', $, $, $, #100, (#200, #400));\n",
                "#601 = IFCRELAGGREGATES('0000000000000000000011', $, $, $, #200, (#300));\n",
                "#602 = IFCRELAGGREGATES('0000000000000000000012', $, $, $, #400, (#500));\n",
            ),
        );

        let limits = ScanLimits::default();
        let index = index_bytes(&step, &limits)?;
        let tree = build_spatial_tree_bytes(&step, &index, &limits)?;
        let n_proj = tree.node_by_entity_id(100).ok_or("proj")?;
        let n_fac = tree.node_by_entity_id(200).ok_or("facility")?;
        let n_part = tree.node_by_entity_id(300).ok_or("part")?;
        let n_road = tree.node_by_entity_id(400).ok_or("road")?;
        let n_rpart = tree.node_by_entity_id(500).ok_or("roadpart")?;

        assert_eq!(tree.kinds[n_fac as usize], SpatialNodeKind::Facility);
        assert_eq!(tree.kinds[n_part as usize], SpatialNodeKind::FacilityPart);
        assert_eq!(tree.kinds[n_road as usize], SpatialNodeKind::Road);
        assert_eq!(tree.kinds[n_rpart as usize], SpatialNodeKind::RoadPart);
        assert_eq!(tree.children(n_proj), &[n_fac, n_road]);
        assert_eq!(tree.children(n_fac), &[n_part]);
        assert_eq!(tree.children(n_road), &[n_rpart]);
        Ok(())
    }

    #[test]
    fn rejects_spatial_cycles() -> Result<(), Box<dyn std::error::Error>> {
        // Pure 2-node rootless cycle (#1 -> #2 -> #1).
        let step_cycle = wrap_step(
            "IFC4",
            concat!(
                "#1 = IFCSITE('0000000000000000000001', $, 'S1', $, $, $, $, $);\n",
                "#2 = IFCBUILDING('0000000000000000000002', $, 'B1', $, $, $, $, $);\n",
                "#10 = IFCRELAGGREGATES('0000000000000000000010', $, $, $, #1, (#2));\n",
                "#11 = IFCRELAGGREGATES('0000000000000000000011', $, $, $, #2, (#1));\n",
            ),
        );
        let limits = ScanLimits::default();
        let index = index_bytes(&step_cycle, &limits)?;
        assert!(matches!(
            build_spatial_tree_bytes(&step_cycle, &index, &limits),
            Err(SchemaError::CycleDetected {
                kind: "spatial",
                ..
            })
        ));

        // Self-cycle (#1 -> #1).
        let step_self = wrap_step(
            "IFC4",
            concat!(
                "#1 = IFCSITE('0000000000000000000001', $, 'S1', $, $, $, $, $);\n",
                "#10 = IFCRELAGGREGATES('0000000000000000000010', $, $, $, #1, (#1));\n",
            ),
        );
        let idx_self = index_bytes(&step_self, &limits)?;
        assert!(matches!(
            build_spatial_tree_bytes(&step_self, &idx_self, &limits),
            Err(SchemaError::CycleDetected {
                kind: "spatial",
                entity_id: 1
            })
        ));

        Ok(())
    }
}
