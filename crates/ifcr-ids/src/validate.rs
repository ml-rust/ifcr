use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque, hash_map::Entry};
use std::io::{Cursor, Read, Seek};

use ifcr_schema::{
    ElementProperties, IfcSchemaVersion, PropertyCache, PropertyEntry, PropertyScalar,
    PropertyValue, QuantityEntry, QuantityKind, SchemaError, SpatialTree, build_spatial_tree_bytes,
    build_spatial_tree_reader, extract_element_properties_cached_bytes,
    extract_element_properties_cached_reader,
};
use ifcr_step::{
    COMPLEX_TYPE_NAME, EntityIndex, EntityRecord, EntitySpan, InverseGraph, ParsedEntity,
    ScanLimits, StepError, StepValue, build_inverse_graph, build_inverse_graph_reader, index_bytes,
    index_reader, parse_entity,
};

use crate::IdsError;
use crate::spec::{Cardinality, Facet, IdsDocument, IdsValue, Specification};

const NO_PARENT_NODE: u32 = ifcr_schema::NO_NODE;

/// Outcome of evaluating an IDS document or individual specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IdsStatus {
    /// All required entities and cardinalities satisfy the specification.
    Pass,
    /// One or more entities or cardinality rules fail the specification.
    Fail,
}

/// Category of IDS facet or cardinality check that produced a [`FacetFailure`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FacetKind {
    /// `<entity>` facet failure.
    Entity,
    /// `<attribute>` facet failure.
    Attribute,
    /// `<property>` facet failure.
    Property,
    /// `<partOf>` facet failure.
    PartOf,
    /// Specification-level `minOccurs` / `maxOccurs` cardinality failure.
    SpecificationCardinality,
}

/// Detailed failure record produced during IDS validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FacetFailure {
    /// STEP `#id` of the failing entity, or `None` when a required specification matched zero entities.
    pub entity_id: Option<u64>,
    /// Uppercase STEP entity type name, if associated with a concrete entity.
    pub entity_type: Option<String>,
    /// Category of facet or cardinality rule that failed.
    pub kind: FacetKind,
    /// Human-readable reason explaining why validation failed.
    pub reason: String,
}

/// Validation report for a single IDS `<specification>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecReport {
    /// Specification name from `<specification name="...">`.
    pub name: String,
    /// Optional specification identifier from `<specification identifier="...">`.
    pub identifier: Option<String>,
    /// Overall specification outcome (`Pass` or `Fail`).
    pub status: IdsStatus,
    /// Number of IFC entities matching this specification's `<applicability>`.
    pub applicable_count: usize,
    /// Number of applicable entities satisfying all `<requirements>`.
    pub passed_count: usize,
    /// Number of applicable entities failing requirements or specification prohibition.
    pub failed_count: usize,
    /// Failures ordered deterministically by ascending STEP `#id`.
    pub failures: Vec<FacetFailure>,
}

/// Aggregated validation report for an entire [`IdsDocument`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdsReport {
    /// Overall outcome (`Pass` only when every specification passes).
    pub status: IdsStatus,
    /// Per-specification validation reports in document order.
    pub specifications: Vec<SpecReport>,
}

/// Configuration controlling numeric evaluation tolerances during IDS validation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdsEvalConfig {
    /// Relative tolerance applied to finite `Real` comparisons and bounds (default: `1e-6`).
    pub real_tolerance: f64,
}

impl Default for IdsEvalConfig {
    fn default() -> Self {
        Self {
            real_tolerance: 1e-6,
        }
    }
}

/// Validates an in-memory STEP Part 21 IFC stream against `doc`.
pub fn validate_ids_bytes(
    bytes: &[u8],
    doc: &IdsDocument,
    limits: &ScanLimits,
    config: &IdsEvalConfig,
) -> Result<IdsReport, IdsError> {
    validate_doc_and_config(doc, config)?;
    let index = index_bytes(bytes, limits)?;
    let inverse = build_inverse_graph(bytes, &index, limits)?;
    let spatial = if doc_uses_part_of(doc) {
        Some(build_spatial_tree_bytes(bytes, &index, limits)?)
    } else {
        None
    };
    let mut reader = EntityReader::from_bytes(bytes, &index, limits);
    evaluate_document(&mut reader, &inverse, spatial.as_ref(), doc, config)
}

/// Validates a seekable STEP Part 21 IFC stream against `doc`.
pub fn validate_ids_reader<R: Read + Seek>(
    reader: &mut R,
    doc: &IdsDocument,
    limits: &ScanLimits,
    config: &IdsEvalConfig,
) -> Result<IdsReport, IdsError> {
    validate_doc_and_config(doc, config)?;
    let index = index_reader(reader, limits)?;
    let inverse = build_inverse_graph_reader(reader, &index, limits)?;
    let spatial = if doc_uses_part_of(doc) {
        Some(build_spatial_tree_reader(reader, &index, limits)?)
    } else {
        None
    };
    let mut ent_reader = EntityReader::from_reader(reader, &index, limits);
    evaluate_document(&mut ent_reader, &inverse, spatial.as_ref(), doc, config)
}

/// Validates an in-memory STEP Part 21 IFC stream using a caller-supplied [`EntityIndex`],
/// [`InverseGraph`], and optional [`SpatialTree`].
pub fn validate_ids_indexed_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    inverse: &InverseGraph,
    spatial: Option<&SpatialTree>,
    doc: &IdsDocument,
    limits: &ScanLimits,
    config: &IdsEvalConfig,
) -> Result<IdsReport, IdsError> {
    validate_doc_and_config(doc, config)?;
    let owned_spatial = if spatial.is_none() && doc_uses_part_of(doc) {
        Some(build_spatial_tree_bytes(bytes, index, limits)?)
    } else {
        None
    };
    let spatial_ref = spatial.or(owned_spatial.as_ref());
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    evaluate_document(&mut reader, inverse, spatial_ref, doc, config)
}

/// Validates a seekable STEP Part 21 IFC stream using a caller-supplied [`EntityIndex`],
/// [`InverseGraph`], and optional [`SpatialTree`].
pub fn validate_ids_indexed_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    inverse: &InverseGraph,
    spatial: Option<&SpatialTree>,
    doc: &IdsDocument,
    limits: &ScanLimits,
    config: &IdsEvalConfig,
) -> Result<IdsReport, IdsError> {
    validate_doc_and_config(doc, config)?;
    let owned_spatial = if spatial.is_none() && doc_uses_part_of(doc) {
        Some(build_spatial_tree_reader(reader, index, limits)?)
    } else {
        None
    };
    let spatial_ref = spatial.or(owned_spatial.as_ref());
    let mut ent_reader = EntityReader::from_reader(reader, index, limits);
    evaluate_document(&mut ent_reader, inverse, spatial_ref, doc, config)
}

// ============================================================================
// EntityReader (Bytes + Reader parity)
// ============================================================================

enum EntitySource<'a, R: Read + Seek> {
    Bytes(&'a [u8]),
    Reader(&'a mut R),
}

struct EntityReader<'a, R: Read + Seek> {
    source: EntitySource<'a, R>,
    index: &'a EntityIndex,
    limits: &'a ScanLimits,
    scratch: Vec<u8>,
}

impl<'a> EntityReader<'a, Cursor<&'a [u8]>> {
    fn from_bytes(bytes: &'a [u8], index: &'a EntityIndex, limits: &'a ScanLimits) -> Self {
        Self {
            source: EntitySource::Bytes(bytes),
            index,
            limits,
            scratch: Vec::new(),
        }
    }
}

impl<'a, R: Read + Seek> EntityReader<'a, R> {
    fn from_reader(reader: &'a mut R, index: &'a EntityIndex, limits: &'a ScanLimits) -> Self {
        Self {
            source: EntitySource::Reader(reader),
            index,
            limits,
            scratch: Vec::new(),
        }
    }

    fn read_simple(&mut self, source_id: u64, target_id: u64) -> Result<EntityRecord, IdsError> {
        let Some(span) = self.index.get(target_id) else {
            return Err(SchemaError::DanglingRef {
                source_id,
                target_id,
            }
            .into());
        };
        self.read_simple_span(span)
    }

    fn read_simple_span(&mut self, span: EntitySpan) -> Result<EntityRecord, IdsError> {
        if span.len as usize > self.limits.max_entity_bytes {
            return Err(StepError::LimitExceeded {
                kind: "max_entity_bytes",
                actual: u64::from(span.len),
                limit: self.limits.max_entity_bytes as u64,
            }
            .into());
        }
        if self.index.type_name(span.type_id) == Some(COMPLEX_TYPE_NAME) {
            return Err(SchemaError::InvalidAttribute {
                entity_id: span.id,
                entity_type: COMPLEX_TYPE_NAME.to_owned(),
                attr_index: 0,
                detail: "expected simple STEP entity, found complex entity",
            }
            .into());
        }

        let parsed = match &mut self.source {
            EntitySource::Bytes(bytes) => {
                let start = usize::try_from(span.offset).map_err(|_| StepError::Truncated {
                    offset: span.offset,
                    context: "entity record slice",
                })?;
                let end = start
                    .checked_add(span.len as usize)
                    .ok_or(StepError::Truncated {
                        offset: span.offset,
                        context: "entity record slice",
                    })?;
                let raw = bytes.get(start..end).ok_or(StepError::Truncated {
                    offset: span.offset,
                    context: "entity record slice",
                })?;
                parse_entity(raw, self.limits)?
            }
            EntitySource::Reader(reader) => {
                let raw = self
                    .index
                    .read_entity_bytes(*reader, span.id, &mut self.scratch)?
                    .ok_or(SchemaError::DanglingRef {
                        source_id: 0,
                        target_id: span.id,
                    })?;
                parse_entity(raw, self.limits)?
            }
        };

        match parsed {
            ParsedEntity::Simple(rec) => Ok(rec),
            ParsedEntity::Complex(_) => Err(SchemaError::InvalidAttribute {
                entity_id: span.id,
                entity_type: COMPLEX_TYPE_NAME.to_owned(),
                attr_index: 0,
                detail: "expected simple STEP entity, found complex entity",
            }
            .into()),
        }
    }

    fn extract_properties(
        &mut self,
        inverse: &InverseGraph,
        element_id: u64,
        cache: &mut PropertyCache,
    ) -> Result<ElementProperties, IdsError> {
        let props = match &mut self.source {
            EntitySource::Bytes(bytes) => extract_element_properties_cached_bytes(
                bytes,
                self.index,
                inverse,
                element_id,
                self.limits,
                cache,
            )?,
            EntitySource::Reader(reader) => extract_element_properties_cached_reader(
                *reader,
                self.index,
                inverse,
                element_id,
                self.limits,
                cache,
            )?,
        };
        Ok(props)
    }
}

// ============================================================================
// Validation Document / Config Checks
// ============================================================================

fn validate_doc_and_config(doc: &IdsDocument, config: &IdsEvalConfig) -> Result<(), IdsError> {
    if !config.real_tolerance.is_finite() || config.real_tolerance < 0.0 {
        return Err(IdsError::InvalidSpec {
            detail: "IdsEvalConfig.real_tolerance must be finite and non-negative".to_owned(),
        });
    }
    for spec in &doc.specifications {
        for facet in &spec.applicability {
            validate_facet(facet)?;
        }
        for req in &spec.requirements {
            validate_facet(&req.facet)?;
        }
    }
    Ok(())
}

fn validate_facet(facet: &Facet) -> Result<(), IdsError> {
    match facet {
        Facet::Entity {
            name,
            predefined_type,
        } => {
            validate_ids_value(name)?;
            if let Some(pt) = predefined_type {
                validate_ids_value(pt)?;
            }
        }
        Facet::Attribute { name, value } => {
            validate_ids_value(name)?;
            if let Some(v) = value {
                validate_ids_value(v)?;
            }
        }
        Facet::Property {
            property_set,
            base_name,
            value,
            ..
        } => {
            validate_ids_value(property_set)?;
            validate_ids_value(base_name)?;
            if let Some(v) = value {
                validate_ids_value(v)?;
            }
        }
        Facet::PartOf { entity, .. } => {
            if !matches!(entity.as_ref(), Facet::Entity { .. }) {
                return Err(IdsError::InvalidSpec {
                    detail: "Facet::PartOf.entity must be a Facet::Entity".to_owned(),
                });
            }
            validate_facet(entity)?;
        }
    }
    Ok(())
}

fn validate_ids_value(val: &IdsValue) -> Result<(), IdsError> {
    if let IdsValue::Restriction {
        min_inclusive,
        max_inclusive,
        min_exclusive,
        max_exclusive,
        ..
    } = val
    {
        for bound in [
            *min_inclusive,
            *max_inclusive,
            *min_exclusive,
            *max_exclusive,
        ]
        .into_iter()
        .flatten()
        {
            if !bound.is_finite() {
                return Err(IdsError::InvalidSpec {
                    detail: "IDS restriction numeric bound must be finite (NaN/Inf rejected)"
                        .to_owned(),
                });
            }
        }
    }
    Ok(())
}

fn doc_uses_part_of(doc: &IdsDocument) -> bool {
    doc.specifications.iter().any(|spec| {
        spec.applicability
            .iter()
            .any(|f| matches!(f, Facet::PartOf { .. }))
            || spec
                .requirements
                .iter()
                .any(|r| matches!(r.facet, Facet::PartOf { .. }))
    })
}

// ============================================================================
// Evaluation State & Caches
// ============================================================================

struct CachedTypeObject {
    predefined_type: Option<String>,
    element_type: Option<String>,
}

enum CachedRelEdge {
    ManyToOne {
        sorted_children: Vec<u64>,
        parent: u64,
    },
    OneToOne {
        child: u64,
        parent: u64,
    },
}

struct EvalContext<'a, 'b, R: Read + Seek> {
    reader: &'a mut EntityReader<'b, R>,
    inverse: &'a InverseGraph,
    spatial: Option<&'a SpatialTree>,
    schema_version: Option<IfcSchemaVersion>,
    config: &'a IdsEvalConfig,
    prop_cache: PropertyCache,
    type_rel_cache: HashMap<u64, (Vec<u64>, u64)>,
    type_obj_cache: HashMap<u64, CachedTypeObject>,
    prop_datatype_cache: HashMap<u64, HashMap<String, Option<String>>>,
    rel_edge_cache: HashMap<u64, CachedRelEdge>,
    contained_reverse: Vec<(u32, u32)>,
    voids_reverse: Vec<(u32, u32)>,
}

impl<'a, 'b, R: Read + Seek> EvalContext<'a, 'b, R> {
    fn new(
        reader: &'a mut EntityReader<'b, R>,
        inverse: &'a InverseGraph,
        spatial: Option<&'a SpatialTree>,
        config: &'a IdsEvalConfig,
    ) -> Self {
        let mut contained_reverse = Vec::new();
        let mut voids_reverse = Vec::new();
        if let Some(tree) = spatial {
            for node in 0..tree.num_nodes() {
                let node_u32 = node as u32;
                for &elem_slot in tree.contained(node_u32) {
                    contained_reverse.push((elem_slot, node_u32));
                }
            }
            contained_reverse.sort_unstable();
            contained_reverse.dedup();

            for elem_slot in 0..reader.index.len() {
                let elem_u32 = elem_slot as u32;
                for &opening_slot in tree.openings(elem_u32) {
                    voids_reverse.push((opening_slot, elem_u32));
                }
            }
            voids_reverse.sort_unstable();
            voids_reverse.dedup();
        }
        let schema_version = IfcSchemaVersion::from_header(&reader.index.header).ok();

        Self {
            reader,
            inverse,
            spatial,
            schema_version,
            config,
            prop_cache: PropertyCache::new(),
            type_rel_cache: HashMap::new(),
            type_obj_cache: HashMap::new(),
            prop_datatype_cache: HashMap::new(),
            rel_edge_cache: HashMap::new(),
            contained_reverse,
            voids_reverse,
        }
    }

    fn resolve_type_object_id(
        &mut self,
        elem_id: u64,
        elem_slot: usize,
    ) -> Result<Option<u64>, IdsError> {
        let Some(rel_tid) = self.reader.index.types.id_of("IFCRELDEFINESBYTYPE") else {
            return Ok(None);
        };
        for &ref_slot in self.inverse.referrers(elem_slot) {
            let Some(span) = self.reader.index.at(ref_slot as usize) else {
                continue;
            };
            if span.type_id != rel_tid {
                continue;
            }
            let (sorted_related, relating_type) = match self.type_rel_cache.entry(span.id) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let rec = self.reader.read_simple_span(span)?;
                    let mut related = extract_ref_list(&rec, 4)?;
                    related.sort_unstable();
                    related.dedup();
                    let relating = extract_req_ref(&rec, 5)?;
                    entry.insert((related, relating))
                }
            };
            if sorted_related.binary_search(&elem_id).is_ok() {
                return Ok(Some(*relating_type));
            }
        }
        Ok(None)
    }

    fn get_type_object(&mut self, type_id: u64) -> Result<&CachedTypeObject, IdsError> {
        if !self.type_obj_cache.contains_key(&type_id) {
            let rec = self.reader.read_simple(0, type_id)?;
            let predefined_type =
                extract_named_enum_or_str(&rec, "PredefinedType", self.schema_version)?;
            let element_type = extract_named_str(&rec, "ElementType", self.schema_version);
            self.type_obj_cache.insert(
                type_id,
                CachedTypeObject {
                    predefined_type,
                    element_type,
                },
            );
        }
        self.type_obj_cache
            .get(&type_id)
            .ok_or_else(|| IdsError::InvalidSpec {
                detail: "internal type object cache error".to_owned(),
            })
    }

    fn effective_predefined_type(
        &mut self,
        rec: &EntityRecord,
        elem_slot: usize,
    ) -> Result<(Option<String>, Option<String>), IdsError> {
        let mut enum_val = extract_named_enum_or_str(rec, "PredefinedType", self.schema_version)?;
        let mut user_val = extract_named_str(rec, "ObjectType", self.schema_version)
            .or_else(|| extract_named_str(rec, "ElementType", self.schema_version));

        if let Some(type_id) = self.resolve_type_object_id(rec.id, elem_slot)? {
            let type_obj = self.get_type_object(type_id)?;
            if enum_val.is_none() {
                enum_val = type_obj.predefined_type.clone();
            } else if enum_val.as_deref() == Some("NOTDEFINED")
                && let Some(ref tp) = type_obj.predefined_type
                && tp != "NOTDEFINED"
            {
                enum_val = Some(tp.clone());
            }
            if user_val.is_none() {
                user_val = type_obj.element_type.clone();
            }
        }
        Ok((enum_val, user_val))
    }

    fn get_pset_datatype(
        &mut self,
        pset_id: u64,
        prop_name: &str,
    ) -> Result<Option<&str>, IdsError> {
        if !self.prop_datatype_cache.contains_key(&pset_id) {
            let pset_rec = self.reader.read_simple(0, pset_id)?;
            let mut map = HashMap::new();
            if pset_rec.type_name == "IFCPROPERTYSET" {
                let prop_ids = extract_ref_list(&pset_rec, 4)?;
                for prop_id in prop_ids {
                    let prop_rec = self.reader.read_simple(pset_rec.id, prop_id)?;
                    if let Some(StepValue::String(name)) = prop_rec.args.first() {
                        let dtype = extract_property_record_datatype(&prop_rec);
                        map.insert(name.clone(), dtype);
                    }
                }
            }
            self.prop_datatype_cache.insert(pset_id, map);
        }
        Ok(self
            .prop_datatype_cache
            .get(&pset_id)
            .and_then(|m| m.get(prop_name))
            .and_then(|opt| opt.as_deref()))
    }

    fn collect_direct_parents(
        &mut self,
        elem_id: u64,
        elem_slot: u32,
        relation: Option<&str>,
        out: &mut Vec<(u64, u32)>,
    ) -> Result<(), IdsError> {
        out.clear();

        // 1. IFCRELCONTAINEDINSPATIALSTRUCTURE via SpatialTree CSR
        if (relation.is_none() || relation == Some("IFCRELCONTAINEDINSPATIALSTRUCTURE"))
            && let Some(tree) = self.spatial
        {
            let pos = self
                .contained_reverse
                .partition_point(|&(slot, _)| slot < elem_slot);
            for &(slot, node_idx) in self.contained_reverse.get(pos..).unwrap_or_default() {
                if slot != elem_slot {
                    break;
                }
                if let (Some(&pid), Some(&pslot)) = (
                    tree.entity_ids.get(node_idx as usize),
                    tree.entity_slots.get(node_idx as usize),
                ) {
                    out.push((pid, pslot));
                }
            }
        }

        // 2. IFCRELVOIDSELEMENT via SpatialTree CSR
        if relation.is_none() || relation == Some("IFCRELVOIDSELEMENT") {
            let pos = self
                .voids_reverse
                .partition_point(|&(slot, _)| slot < elem_slot);
            for &(opening_slot, building_slot) in self.voids_reverse.get(pos..).unwrap_or_default()
            {
                if opening_slot != elem_slot {
                    break;
                }
                if let Some(span) = self.reader.index.at(building_slot as usize) {
                    out.push((span.id, building_slot));
                }
            }
        }

        // 3. IFCRELAGGREGATES (SpatialTree parent_node fast path + InverseGraph fallback for assemblies)
        if relation.is_none() || relation == Some("IFCRELAGGREGATES") {
            let mut handled_spatial = false;
            if let Some(tree) = self.spatial
                && let Some(node_idx) = tree.node_by_entity_id(elem_id)
            {
                handled_spatial = true;
                let parent_node = tree
                    .parent_node
                    .get(node_idx as usize)
                    .copied()
                    .unwrap_or(NO_PARENT_NODE);
                if parent_node != NO_PARENT_NODE
                    && let (Some(&pid), Some(&pslot)) = (
                        tree.entity_ids.get(parent_node as usize),
                        tree.entity_slots.get(parent_node as usize),
                    )
                {
                    out.push((pid, pslot));
                }
            }
            if !handled_spatial {
                self.collect_rel_parents_via_inverse(
                    elem_id,
                    elem_slot,
                    "IFCRELAGGREGATES",
                    RelLayout::ManyToOne {
                        parent_idx: 4,
                        children_idx: 5,
                    },
                    out,
                )?;
            }
        }

        // 4. IFCRELNESTS via InverseGraph
        if relation.is_none() || relation == Some("IFCRELNESTS") {
            self.collect_rel_parents_via_inverse(
                elem_id,
                elem_slot,
                "IFCRELNESTS",
                RelLayout::ManyToOne {
                    parent_idx: 4,
                    children_idx: 5,
                },
                out,
            )?;
        }

        // 5. IFCRELFILLSELEMENT via InverseGraph (RelatingOpeningElement = #4, RelatedBuildingElement = #5)
        if relation.is_none() || relation == Some("IFCRELFILLSELEMENT") {
            self.collect_rel_parents_via_inverse(
                elem_id,
                elem_slot,
                "IFCRELFILLSELEMENT",
                RelLayout::OneToOne {
                    parent_idx: 4,
                    child_idx: 5,
                },
                out,
            )?;
        }

        // 6. IFCRELASSIGNSTOGROUP / IFCRELASSIGNSTOGROUPBYFACTOR via InverseGraph
        if relation.is_none() || relation == Some("IFCRELASSIGNSTOGROUP") {
            for rel_type in ["IFCRELASSIGNSTOGROUP", "IFCRELASSIGNSTOGROUPBYFACTOR"] {
                self.collect_rel_parents_via_inverse(
                    elem_id,
                    elem_slot,
                    rel_type,
                    RelLayout::ManyToOne {
                        parent_idx: 6,
                        children_idx: 4,
                    },
                    out,
                )?;
            }
        }

        Ok(())
    }

    fn collect_rel_parents_via_inverse(
        &mut self,
        elem_id: u64,
        elem_slot: u32,
        rel_type: &'static str,
        layout: RelLayout,
        out: &mut Vec<(u64, u32)>,
    ) -> Result<(), IdsError> {
        let Some(rel_tid) = self.reader.index.types.id_of(rel_type) else {
            return Ok(());
        };
        for &ref_slot in self.inverse.referrers(elem_slot as usize) {
            let Some(span) = self.reader.index.at(ref_slot as usize) else {
                continue;
            };
            if span.type_id != rel_tid {
                continue;
            }
            if !self.rel_edge_cache.contains_key(&span.id) {
                let rec = self.reader.read_simple_span(span)?;
                let parsed = match layout {
                    RelLayout::ManyToOne {
                        parent_idx,
                        children_idx,
                    } => {
                        let parent = extract_req_ref(&rec, parent_idx)?;
                        let mut sorted_children = extract_ref_list(&rec, children_idx)?;
                        sorted_children.sort_unstable();
                        sorted_children.dedup();
                        CachedRelEdge::ManyToOne {
                            sorted_children,
                            parent,
                        }
                    }
                    RelLayout::OneToOne {
                        parent_idx,
                        child_idx,
                    } => {
                        let parent = extract_req_ref(&rec, parent_idx)?;
                        let child = extract_req_ref(&rec, child_idx)?;
                        CachedRelEdge::OneToOne { child, parent }
                    }
                };
                self.rel_edge_cache.insert(span.id, parsed);
            }

            let parent_id = match self.rel_edge_cache.get(&span.id) {
                Some(CachedRelEdge::ManyToOne {
                    sorted_children,
                    parent,
                }) if sorted_children.binary_search(&elem_id).is_ok() => Some(*parent),
                Some(CachedRelEdge::OneToOne { child, parent }) if *child == elem_id => {
                    Some(*parent)
                }
                _ => None,
            };

            if let Some(pid) = parent_id
                && let Ok(pslot) = self.reader.index.ids().binary_search(&pid)
            {
                out.push((pid, pslot as u32));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum RelLayout {
    ManyToOne {
        parent_idx: usize,
        children_idx: usize,
    },
    OneToOne {
        parent_idx: usize,
        child_idx: usize,
    },
}

// ============================================================================
// Core Evaluator
// ============================================================================

fn evaluate_document<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    inverse: &InverseGraph,
    spatial: Option<&SpatialTree>,
    doc: &IdsDocument,
    config: &IdsEvalConfig,
) -> Result<IdsReport, IdsError> {
    let part_of_spatial = if doc_uses_part_of(doc) { spatial } else { None };
    let mut ctx = EvalContext::new(reader, inverse, part_of_spatial, config);
    let mut spec_reports = Vec::with_capacity(doc.specifications.len());

    for spec in &doc.specifications {
        spec_reports.push(evaluate_specification(&mut ctx, spec)?);
    }

    let status = if spec_reports.iter().all(|s| s.status == IdsStatus::Pass) {
        IdsStatus::Pass
    } else {
        IdsStatus::Fail
    };

    Ok(IdsReport {
        status,
        specifications: spec_reports,
    })
}

fn evaluate_specification<R: Read + Seek>(
    ctx: &mut EvalContext<'_, '_, R>,
    spec: &Specification,
) -> Result<SpecReport, IdsError> {
    let candidate_slots =
        prefilter_candidate_slots(ctx.reader.index, &spec.applicability, ctx.config)?;

    let mut applicable: Vec<(u64, u32)> = Vec::new();
    for slot in candidate_slots {
        let Some(span) = ctx.reader.index.at(slot as usize) else {
            continue;
        };
        if entity_matches_all(ctx, span, slot, &spec.applicability)? {
            applicable.push((span.id, slot));
        }
    }

    let applicable_count = applicable.len();
    let mut failures = Vec::new();
    let mut passed_count = 0usize;
    let mut failed_count = 0usize;

    match spec.cardinality {
        Cardinality::Prohibited => {
            if applicable_count > 0 {
                failed_count = applicable_count;
                for (entity_id, slot) in applicable {
                    let entity_type = ctx
                        .reader
                        .index
                        .at(slot as usize)
                        .and_then(|span| ctx.reader.index.type_name(span.type_id))
                        .unwrap_or_default()
                        .to_owned();
                    failures.push(FacetFailure {
                        entity_id: Some(entity_id),
                        entity_type: Some(entity_type),
                        kind: FacetKind::SpecificationCardinality,
                        reason: format!(
                            "entity #{entity_id} matches prohibited specification '{}'",
                            spec.name
                        ),
                    });
                }
            }
        }
        Cardinality::Required | Cardinality::Optional => {
            if spec.cardinality == Cardinality::Required && applicable_count == 0 {
                failures.push(FacetFailure {
                    entity_id: None,
                    entity_type: None,
                    kind: FacetKind::SpecificationCardinality,
                    reason: format!(
                        "required specification '{}' matched zero IFC entities",
                        spec.name
                    ),
                });
            } else {
                for (entity_id, slot) in applicable {
                    let Some(span) = ctx.reader.index.at(slot as usize) else {
                        continue;
                    };
                    let mut ent_failed = false;
                    let mut rec_cache: Option<EntityRecord> = None;

                    for req in &spec.requirements {
                        if let Some(reason) = eval_requirement_facet(
                            ctx,
                            span,
                            slot,
                            &mut rec_cache,
                            &req.facet,
                            req.cardinality,
                        )? {
                            ent_failed = true;
                            let entity_type = ctx
                                .reader
                                .index
                                .type_name(span.type_id)
                                .unwrap_or_default()
                                .to_owned();
                            failures.push(FacetFailure {
                                entity_id: Some(entity_id),
                                entity_type: Some(entity_type),
                                kind: facet_kind(&req.facet),
                                reason,
                            });
                        }
                    }

                    if ent_failed {
                        failed_count += 1;
                    } else {
                        passed_count += 1;
                    }
                }
            }
        }
    }

    let status = if failures.is_empty() {
        IdsStatus::Pass
    } else {
        IdsStatus::Fail
    };

    Ok(SpecReport {
        name: spec.name.clone(),
        identifier: spec.identifier.clone(),
        status,
        applicable_count,
        passed_count,
        failed_count,
        failures,
    })
}

fn prefilter_candidate_slots(
    index: &EntityIndex,
    applicability: &[Facet],
    config: &IdsEvalConfig,
) -> Result<Vec<u32>, IdsError> {
    let entity_name_filters: Vec<&IdsValue> = applicability
        .iter()
        .filter_map(|f| match f {
            Facet::Entity { name, .. } => Some(name),
            _ => None,
        })
        .collect();

    let num_types = index.types.len();
    let mut type_allowed = vec![false; num_types];
    for (tid, allowed) in type_allowed.iter_mut().enumerate() {
        let Some(tname) = index.types.resolve(tid as u32) else {
            continue;
        };
        if tname == COMPLEX_TYPE_NAME {
            continue;
        }
        if entity_name_filters.is_empty() {
            *allowed = !is_step_helper_type(tname);
        } else {
            let scalar = EvalScalar::String(Cow::Borrowed(tname));
            let mut all_ok = true;
            for filter in &entity_name_filters {
                if !matches_ids_value(&scalar, filter, config)? {
                    all_ok = false;
                    break;
                }
            }
            *allowed = all_ok;
        }
    }

    let mut slots = Vec::new();
    for (slot_idx, &tid) in index.type_ids().iter().enumerate() {
        if type_allowed.get(tid as usize).copied().unwrap_or(false) {
            slots.push(slot_idx as u32);
        }
    }
    Ok(slots)
}

fn is_step_helper_type(type_name: &str) -> bool {
    type_name.starts_with("IFCREL")
        || type_name.starts_with("IFCPROPERTY")
        || type_name.starts_with("IFCQUANTITY")
        || matches!(
            type_name,
            "IFCELEMENTQUANTITY"
                | "IFCOWNERHISTORY"
                | "IFCAPPLICATION"
                | "IFCPERSON"
                | "IFCORGANIZATION"
                | "IFCPERSONANDORGANIZATION"
                | "IFCSIUNIT"
                | "IFCCONVERSIONBASEDUNIT"
                | "IFCCONVERSIONBASEDUNITWITHOFFSET"
                | "IFCDERIVEDUNIT"
                | "IFCUNITASSIGNMENT"
                | "IFCDIMENSIONALEXPONENTS"
                | "IFCMEASUREWITHUNIT"
                | "IFCCARTESIANPOINT"
                | "IFCDIRECTION"
                | "IFCAXIS2PLACEMENT2D"
                | "IFCAXIS2PLACEMENT3D"
                | "IFCLOCALPLACEMENT"
                | "IFCSHAPEREPRESENTATION"
                | "IFCPRODUCTDEFINITIONSHAPE"
                | "IFCGEOMETRICREPRESENTATIONCONTEXT"
                | "IFCGEOMETRICREPRESENTATIONSUBCONTEXT"
                | "IFCREPRESENTATIONMAP"
                | "IFCEXTRUDEDAREASOLID"
                | "IFCPOLYLINE"
        )
}

fn entity_matches_all<R: Read + Seek>(
    ctx: &mut EvalContext<'_, '_, R>,
    span: EntitySpan,
    slot: u32,
    facets: &[Facet],
) -> Result<bool, IdsError> {
    let mut rec_cache: Option<EntityRecord> = None;
    for facet in facets {
        if eval_requirement_facet(
            ctx,
            span,
            slot,
            &mut rec_cache,
            facet,
            Cardinality::Required,
        )?
        .is_some()
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn ensure_record<'a, R: Read + Seek>(
    ctx: &mut EvalContext<'_, '_, R>,
    span: EntitySpan,
    rec_cache: &'a mut Option<EntityRecord>,
) -> Result<&'a EntityRecord, IdsError> {
    if rec_cache.is_none() {
        *rec_cache = Some(ctx.reader.read_simple_span(span)?);
    }
    rec_cache.as_ref().ok_or_else(|| IdsError::InvalidSpec {
        detail: "internal entity cache failure".to_owned(),
    })
}

fn eval_requirement_facet<R: Read + Seek>(
    ctx: &mut EvalContext<'_, '_, R>,
    span: EntitySpan,
    slot: u32,
    rec_cache: &mut Option<EntityRecord>,
    facet: &Facet,
    cardinality: Cardinality,
) -> Result<Option<String>, IdsError> {
    match facet {
        Facet::Entity {
            name,
            predefined_type,
        } => eval_entity_facet(
            ctx,
            span,
            slot,
            rec_cache,
            name,
            predefined_type.as_ref(),
            cardinality,
        ),
        Facet::Attribute { name, value } => {
            let rec = ensure_record(ctx, span, rec_cache)?;
            eval_attribute_facet(
                rec,
                name,
                value.as_ref(),
                cardinality,
                ctx.schema_version,
                ctx.config,
            )
        }
        Facet::Property {
            property_set,
            base_name,
            value,
            data_type,
        } => {
            let query = PropertyQuery {
                property_set,
                base_name,
                value: value.as_ref(),
                data_type: data_type.as_deref(),
            };
            eval_property_facet(ctx, span.id, slot, &query, cardinality)
        }
        Facet::PartOf { entity, relation } => {
            eval_part_of_facet(ctx, span.id, slot, entity, relation.as_deref(), cardinality)
        }
    }
}

fn eval_entity_facet<R: Read + Seek>(
    ctx: &mut EvalContext<'_, '_, R>,
    span: EntitySpan,
    slot: u32,
    rec_cache: &mut Option<EntityRecord>,
    name: &IdsValue,
    predefined_type: Option<&IdsValue>,
    cardinality: Cardinality,
) -> Result<Option<String>, IdsError> {
    let name_ok = {
        let type_name = ctx.reader.index.type_name(span.type_id).unwrap_or_default();
        matches_ids_value(
            &EvalScalar::String(Cow::Borrowed(type_name)),
            name,
            ctx.config,
        )?
    };

    let mut pt_present = false;
    let pt_ok = if let Some(pt_constraint) = predefined_type {
        let rec = ensure_record(ctx, span, rec_cache)?;
        let (enum_val, user_val) = ctx.effective_predefined_type(rec, slot as usize)?;
        pt_present = enum_val.is_some();
        match enum_val {
            Some(ref ev) => {
                let direct_match = matches_ids_value(
                    &EvalScalar::String(Cow::Borrowed(ev)),
                    pt_constraint,
                    ctx.config,
                )?;
                if direct_match {
                    true
                } else if ev == "USERDEFINED"
                    && let Some(ref uv) = user_val
                {
                    matches_ids_value(
                        &EvalScalar::String(Cow::Borrowed(uv)),
                        pt_constraint,
                        ctx.config,
                    )?
                } else {
                    false
                }
            }
            None => false,
        }
    } else {
        true
    };

    let passed = match cardinality {
        Cardinality::Required => name_ok && pt_ok,
        Cardinality::Optional => !name_ok || predefined_type.is_none() || !pt_present || pt_ok,
        Cardinality::Prohibited => !(name_ok && pt_ok),
    };

    if passed {
        Ok(None)
    } else {
        let type_name = ctx.reader.index.type_name(span.type_id).unwrap_or_default();
        Ok(Some(format!(
            "entity #{id} ({type_name}) failed <entity> facet check",
            id = span.id
        )))
    }
}

fn eval_attribute_facet(
    rec: &EntityRecord,
    name: &IdsValue,
    value: Option<&IdsValue>,
    cardinality: Cardinality,
    schema_version: Option<IfcSchemaVersion>,
    config: &IdsEvalConfig,
) -> Result<Option<String>, IdsError> {
    let attrs = entity_attributes(&rec.type_name, schema_version);
    let mut matched_any_attr = false;
    for &(attr_name, attr_idx) in attrs {
        if !matches_ids_value(&EvalScalar::String(Cow::Borrowed(attr_name)), name, config)? {
            continue;
        }
        matched_any_attr = true;
        let scalar = rec
            .args
            .get(attr_idx)
            .map(step_value_to_scalar)
            .transpose()?
            .flatten();

        match cardinality {
            Cardinality::Required => {
                if let Some(sc) = scalar
                    && value_matches_opt(&sc, value, config)?
                {
                    return Ok(None);
                }
            }
            Cardinality::Optional => {
                if let Some(sc) = scalar
                    && !value_matches_opt(&sc, value, config)?
                {
                    return Ok(Some(format!(
                        "entity #{} attribute '{attr_name}' failed optional value constraint",
                        rec.id
                    )));
                }
            }
            Cardinality::Prohibited => {
                if let Some(sc) = scalar
                    && value_matches_opt(&sc, value, config)?
                {
                    return Ok(Some(format!(
                        "entity #{} attribute '{attr_name}' violates prohibited constraint",
                        rec.id
                    )));
                }
            }
        }
    }

    match cardinality {
        Cardinality::Required if !matched_any_attr => Ok(Some(format!(
            "entity #{} ({}) has no attribute matching constraint",
            rec.id, rec.type_name
        ))),
        Cardinality::Required => Ok(Some(format!(
            "entity #{} ({}) failed required <attribute> constraint",
            rec.id, rec.type_name
        ))),
        Cardinality::Optional | Cardinality::Prohibited => Ok(None),
    }
}

struct PropertyQuery<'a> {
    property_set: &'a IdsValue,
    base_name: &'a IdsValue,
    value: Option<&'a IdsValue>,
    data_type: Option<&'a str>,
}

fn value_matches_opt(
    scalar: &EvalScalar<'_>,
    expected: Option<&IdsValue>,
    config: &IdsEvalConfig,
) -> Result<bool, IdsError> {
    match expected {
        Some(v) => matches_ids_value(scalar, v, config),
        None => Ok(true),
    }
}

fn eval_property_facet<R: Read + Seek>(
    ctx: &mut EvalContext<'_, '_, R>,
    entity_id: u64,
    slot: u32,
    query: &PropertyQuery<'_>,
    cardinality: Cardinality,
) -> Result<Option<String>, IdsError> {
    let direct_props =
        ctx.reader
            .extract_properties(ctx.inverse, entity_id, &mut ctx.prop_cache)?;

    let mut inherited_props: Option<ElementProperties> = None;
    if let Some(type_id) = ctx.resolve_type_object_id(entity_id, slot as usize)? {
        inherited_props = Some(ctx.reader.extract_properties(
            ctx.inverse,
            type_id,
            &mut ctx.prop_cache,
        )?);
    }

    let need_datatype = query.data_type.is_some();
    let mut matches = collect_matching_properties(
        ctx,
        &direct_props,
        query.property_set,
        query.base_name,
        need_datatype,
    )?;

    if let Some(ref inh) = inherited_props {
        let inh_matches = collect_matching_properties(
            ctx,
            inh,
            query.property_set,
            query.base_name,
            need_datatype,
        )?;
        if !inh_matches.is_empty() {
            let mut seen_direct: HashSet<(&str, &str)> = HashSet::new();
            for pset in &direct_props.property_sets {
                if let Some(ref sname) = pset.name {
                    for prop in &pset.properties {
                        seen_direct.insert((sname.as_str(), prop.name.as_str()));
                    }
                }
            }
            for qto in &direct_props.quantities {
                if let Some(ref qname) = qto.name {
                    for qty in &qto.quantities {
                        seen_direct.insert((qname.as_str(), qty.name.as_str()));
                    }
                }
            }
            for m in inh_matches {
                if !seen_direct.contains(&(m.set_name, m.prop_name)) {
                    matches.push(m);
                }
            }
        }
    }

    match cardinality {
        Cardinality::Required => {
            if matches.is_empty() {
                return Ok(Some(format!(
                    "entity #{entity_id} is missing required property"
                )));
            }
            for candidate in &matches {
                if property_candidate_matches(candidate, query.value, query.data_type, ctx.config)?
                {
                    return Ok(None);
                }
            }
            Ok(Some(format!(
                "entity #{entity_id} property value or dataType failed requirement"
            )))
        }
        Cardinality::Optional => {
            for candidate in &matches {
                if candidate.scalars.is_empty() {
                    continue;
                }
                if !property_candidate_matches(candidate, query.value, query.data_type, ctx.config)?
                {
                    return Ok(Some(format!(
                        "entity #{entity_id} optional property '{}.{}' failed constraint",
                        candidate.set_name, candidate.prop_name
                    )));
                }
            }
            Ok(None)
        }
        Cardinality::Prohibited => {
            for candidate in &matches {
                if query.value.is_none() && query.data_type.is_none() {
                    return Ok(Some(format!(
                        "entity #{entity_id} contains prohibited property '{}.{}'",
                        candidate.set_name, candidate.prop_name
                    )));
                }
                if !candidate.scalars.is_empty()
                    && property_candidate_matches(
                        candidate,
                        query.value,
                        query.data_type,
                        ctx.config,
                    )?
                {
                    return Ok(Some(format!(
                        "entity #{entity_id} property '{}.{}' matches prohibited value",
                        candidate.set_name, candidate.prop_name
                    )));
                }
            }
            Ok(None)
        }
    }
}

struct MatchedProp<'a> {
    set_name: &'a str,
    prop_name: &'a str,
    scalars: Vec<EvalScalar<'a>>,
    actual_data_type: Option<Cow<'static, str>>,
    alt_data_type: Option<&'static str>,
}

fn collect_matching_properties<'p, R: Read + Seek>(
    ctx: &mut EvalContext<'_, '_, R>,
    props: &'p ElementProperties,
    property_set: &IdsValue,
    base_name: &IdsValue,
    need_datatype: bool,
) -> Result<Vec<MatchedProp<'p>>, IdsError> {
    let mut out = Vec::new();
    for pset in &props.property_sets {
        let Some(ref set_name) = pset.name else {
            continue;
        };
        if !matches_ids_value(
            &EvalScalar::String(Cow::Borrowed(set_name)),
            property_set,
            ctx.config,
        )? {
            continue;
        }
        for prop in &pset.properties {
            if !matches_ids_value(
                &EvalScalar::String(Cow::Borrowed(&prop.name)),
                base_name,
                ctx.config,
            )? {
                continue;
            }
            let actual_data_type = if need_datatype {
                ctx.get_pset_datatype(pset.entity_id, &prop.name)?
                    .map(|dt| Cow::Owned(dt.to_owned()))
            } else {
                None
            };
            out.push(MatchedProp {
                set_name: set_name.as_str(),
                prop_name: prop.name.as_str(),
                scalars: property_entry_scalars(prop)?,
                actual_data_type,
                alt_data_type: None,
            });
        }
    }

    for qto in &props.quantities {
        let Some(ref set_name) = qto.name else {
            continue;
        };
        if !matches_ids_value(
            &EvalScalar::String(Cow::Borrowed(set_name)),
            property_set,
            ctx.config,
        )? {
            continue;
        }
        for qty in &qto.quantities {
            if !matches_ids_value(
                &EvalScalar::String(Cow::Borrowed(&qty.name)),
                base_name,
                ctx.config,
            )? {
                continue;
            }
            if !qty.value.is_finite() {
                return Err(IdsError::InvalidSpec {
                    detail: "non-finite real value in IFC quantity".to_owned(),
                });
            }
            let (dt, alt_dt) = quantity_data_type(qty);
            out.push(MatchedProp {
                set_name: set_name.as_str(),
                prop_name: qty.name.as_str(),
                scalars: vec![EvalScalar::Real(qty.value)],
                actual_data_type: Some(Cow::Borrowed(dt)),
                alt_data_type: alt_dt,
            });
        }
    }

    Ok(out)
}

fn quantity_data_type(qty: &QuantityEntry) -> (&'static str, Option<&'static str>) {
    match qty.kind {
        QuantityKind::Length => ("IFCLENGTHMEASURE", None),
        QuantityKind::Area => ("IFCAREAMEASURE", None),
        QuantityKind::Volume => ("IFCVOLUMEMEASURE", None),
        QuantityKind::Weight => ("IFCMASSMEASURE", Some("IFCWEIGHTMEASURE")),
        QuantityKind::Count => ("IFCCOUNTMEASURE", Some("IFCINTEGER")),
    }
}

fn property_entry_scalars(prop: &PropertyEntry) -> Result<Vec<EvalScalar<'_>>, IdsError> {
    let mut out = Vec::new();
    match &prop.value {
        PropertyValue::Single(Some(sc)) => out.push(property_scalar_to_eval(sc)?),
        PropertyValue::Single(None) => {}
        PropertyValue::Enumerated { values, .. } | PropertyValue::List(values) => {
            for sc in values {
                out.push(property_scalar_to_eval(sc)?);
            }
        }
        PropertyValue::Bounded {
            upper,
            lower,
            set_point,
        } => {
            for sc in [set_point.as_ref(), lower.as_ref(), upper.as_ref()]
                .into_iter()
                .flatten()
            {
                out.push(property_scalar_to_eval(sc)?);
            }
        }
    }
    Ok(out)
}

fn property_candidate_matches(
    candidate: &MatchedProp<'_>,
    value: Option<&IdsValue>,
    data_type: Option<&str>,
    config: &IdsEvalConfig,
) -> Result<bool, IdsError> {
    if candidate.scalars.is_empty() {
        return Ok(false);
    }
    if let Some(expected_dt) = data_type {
        let dt_match = if let Some(ref actual_dt) = candidate.actual_data_type {
            actual_dt.eq_ignore_ascii_case(expected_dt)
                || candidate
                    .alt_data_type
                    .is_some_and(|alt| alt.eq_ignore_ascii_case(expected_dt))
        } else {
            candidate
                .scalars
                .iter()
                .all(|sc| scalar_matches_fallback_datatype(sc, expected_dt))
        };
        if !dt_match {
            return Ok(false);
        }
    }
    if let Some(expected_val) = value {
        for sc in &candidate.scalars {
            if !matches_ids_value(sc, expected_val, config)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn scalar_matches_fallback_datatype(scalar: &EvalScalar<'_>, dt: &str) -> bool {
    match scalar {
        EvalScalar::Bool(_) => dt.eq_ignore_ascii_case("IFCBOOLEAN"),
        EvalScalar::Logical(_) => dt.eq_ignore_ascii_case("IFCLOGICAL"),
        EvalScalar::Integer(_) => {
            dt.eq_ignore_ascii_case("IFCINTEGER") || dt.eq_ignore_ascii_case("IFCCOUNTMEASURE")
        }
        EvalScalar::Real(_) => {
            dt.eq_ignore_ascii_case("IFCREAL")
                || dt
                    .len()
                    .checked_sub(7)
                    .and_then(|start| dt.as_bytes().get(start..))
                    .is_some_and(|tail| tail.eq_ignore_ascii_case(b"MEASURE"))
        }
        EvalScalar::String(_) => {
            dt.eq_ignore_ascii_case("IFCLABEL")
                || dt.eq_ignore_ascii_case("IFCTEXT")
                || dt.eq_ignore_ascii_case("IFCIDENTIFIER")
                || dt.eq_ignore_ascii_case("IFCDESCRIPTIVEMEASURE")
        }
    }
}

fn eval_part_of_facet<R: Read + Seek>(
    ctx: &mut EvalContext<'_, '_, R>,
    entity_id: u64,
    slot: u32,
    entity_facet: &Facet,
    relation: Option<&str>,
    cardinality: Cardinality,
) -> Result<Option<String>, IdsError> {
    let Facet::Entity {
        name,
        predefined_type,
    } = entity_facet
    else {
        return Err(IdsError::InvalidSpec {
            detail: "Facet::PartOf.entity must be a Facet::Entity".to_owned(),
        });
    };

    let transitive = !matches!(
        relation,
        Some("IFCRELCONTAINEDINSPATIALSTRUCTURE" | "IFCRELVOIDSELEMENT" | "IFCRELFILLSELEMENT")
    );

    let mut visited: HashSet<u64> = HashSet::new();
    visited.insert(entity_id);
    let mut queue: VecDeque<(u64, u32)> = VecDeque::new();
    let mut direct_buf = Vec::new();

    ctx.collect_direct_parents(entity_id, slot, relation, &mut direct_buf)?;
    for (pid, pslot) in direct_buf.drain(..) {
        if visited.insert(pid) {
            queue.push_back((pid, pslot));
        }
    }

    let has_any_parent = !queue.is_empty();
    let mut matched_parent = false;

    while let Some((anc_id, anc_slot)) = queue.pop_front() {
        let Some(anc_span) = ctx.reader.index.at(anc_slot as usize) else {
            continue;
        };
        let mut anc_rec = None;
        if eval_entity_facet(
            ctx,
            anc_span,
            anc_slot,
            &mut anc_rec,
            name,
            predefined_type.as_ref(),
            Cardinality::Required,
        )?
        .is_none()
        {
            matched_parent = true;
            if cardinality != Cardinality::Prohibited {
                break;
            }
        }

        if transitive {
            ctx.collect_direct_parents(anc_id, anc_slot, relation, &mut direct_buf)?;
            for (pid, pslot) in direct_buf.drain(..) {
                if visited.insert(pid) {
                    queue.push_back((pid, pslot));
                }
            }
        }
    }

    let passed = match cardinality {
        Cardinality::Required => matched_parent,
        Cardinality::Optional => !has_any_parent || matched_parent,
        Cardinality::Prohibited => !matched_parent,
    };

    if passed {
        Ok(None)
    } else {
        Ok(Some(format!(
            "entity #{entity_id} failed <partOf> relation check"
        )))
    }
}

fn facet_kind(facet: &Facet) -> FacetKind {
    match facet {
        Facet::Entity { .. } => FacetKind::Entity,
        Facet::Attribute { .. } => FacetKind::Attribute,
        Facet::Property { .. } => FacetKind::Property,
        Facet::PartOf { .. } => FacetKind::PartOf,
    }
}

// ============================================================================
// Scalar / IdsValue / Real Tolerance Matching
// ============================================================================

#[derive(Debug, Clone)]
enum EvalScalar<'a> {
    Bool(bool),
    Logical(Option<bool>),
    Integer(i64),
    Real(f64),
    String(Cow<'a, str>),
}

fn property_scalar_to_eval(sc: &PropertyScalar) -> Result<EvalScalar<'_>, IdsError> {
    match sc {
        PropertyScalar::Bool(b) => Ok(EvalScalar::Bool(*b)),
        PropertyScalar::Logical(l) => Ok(EvalScalar::Logical(*l)),
        PropertyScalar::Integer(n) => Ok(EvalScalar::Integer(*n)),
        PropertyScalar::Real(v) => {
            if !v.is_finite() {
                return Err(IdsError::InvalidSpec {
                    detail: "non-finite IFC property Real value (NaN/Inf rejected)".to_owned(),
                });
            }
            Ok(EvalScalar::Real(*v))
        }
        PropertyScalar::String(s) => Ok(EvalScalar::String(Cow::Borrowed(s.as_str()))),
    }
}

fn step_value_to_scalar(val: &StepValue) -> Result<Option<EvalScalar<'_>>, IdsError> {
    let mut cur = val;
    for _ in 0..4 {
        match cur {
            StepValue::Null | StepValue::Derived => return Ok(None),
            StepValue::String(s) => {
                return if s.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(EvalScalar::String(Cow::Borrowed(s.as_str()))))
                };
            }
            StepValue::Integer(n) => return Ok(Some(EvalScalar::Integer(*n))),
            StepValue::Real(v) => {
                if !v.is_finite() {
                    return Err(IdsError::InvalidSpec {
                        detail: "non-finite IFC Real attribute value (NaN/Inf rejected)".to_owned(),
                    });
                }
                return Ok(Some(EvalScalar::Real(*v)));
            }
            StepValue::Enum(name) => {
                return Ok(Some(EvalScalar::String(Cow::Borrowed(name.as_str()))));
            }
            StepValue::Typed { type_name, value } => {
                if type_name == "IFCBOOLEAN"
                    && let Some(b) = value.as_bool()
                {
                    return Ok(Some(EvalScalar::Bool(b)));
                }
                if type_name == "IFCLOGICAL"
                    && let Some(l) = value.as_logical()
                {
                    return Ok(Some(EvalScalar::Logical(l)));
                }
                cur = value;
            }
            StepValue::EntityRef(id) => {
                return Ok(Some(EvalScalar::String(Cow::Owned(format!("#{id}")))));
            }
            StepValue::List(items) => {
                return if items.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(EvalScalar::String(Cow::Owned(format!(
                        "[{} items]",
                        items.len()
                    )))))
                };
            }
            StepValue::Binary { .. } => {
                return Ok(Some(EvalScalar::String(Cow::Borrowed("<binary>"))));
            }
        }
    }
    Ok(None)
}

fn matches_ids_value(
    actual: &EvalScalar<'_>,
    expected: &IdsValue,
    config: &IdsEvalConfig,
) -> Result<bool, IdsError> {
    if let EvalScalar::Real(v) = actual
        && !v.is_finite()
    {
        return Err(IdsError::InvalidSpec {
            detail: "non-finite IFC Real value (NaN/Inf rejected)".to_owned(),
        });
    }

    match expected {
        IdsValue::Simple(lit) => match_simple_literal(actual, lit, config.real_tolerance),
        IdsValue::Restriction {
            base,
            enumeration,
            min_inclusive,
            max_inclusive,
            min_exclusive,
            max_exclusive,
            min_length,
            max_length,
            pattern,
        } => {
            let local_base = base
                .split_once(':')
                .map_or(base.as_str(), |(_, local)| local);

            if !check_base_type_compat(actual, local_base, config.real_tolerance) {
                return Ok(false);
            }

            if !enumeration.is_empty() {
                let mut enum_hit = false;
                for item in enumeration {
                    if match_simple_literal(actual, item, config.real_tolerance)? {
                        enum_hit = true;
                        break;
                    }
                }
                if !enum_hit {
                    return Ok(false);
                }
            }

            let has_numeric_bound = min_inclusive.is_some()
                || max_inclusive.is_some()
                || min_exclusive.is_some()
                || max_exclusive.is_some();

            if has_numeric_bound {
                let Some(num) = scalar_as_f64(actual)? else {
                    return Ok(false);
                };
                if !check_numeric_bounds(
                    num,
                    *min_inclusive,
                    *max_inclusive,
                    *min_exclusive,
                    *max_exclusive,
                    config.real_tolerance,
                )? {
                    return Ok(false);
                }
            }

            if min_length.is_some() || max_length.is_some() {
                let EvalScalar::String(s) = actual else {
                    return Ok(false);
                };
                let char_len = s.chars().count();
                if min_length.is_some_and(|m| char_len < m) {
                    return Ok(false);
                }
                if max_length.is_some_and(|m| char_len > m) {
                    return Ok(false);
                }
            }

            if let Some(pat) = pattern {
                let text = scalar_to_lexical(actual);
                if !pat.matches(&text) {
                    return Ok(false);
                }
            }

            Ok(true)
        }
    }
}

fn check_base_type_compat(actual: &EvalScalar<'_>, local_base: &str, tol: f64) -> bool {
    match local_base {
        "string" | "normalizedString" | "token" => matches!(actual, EvalScalar::String(_)),
        "boolean" => matches!(actual, EvalScalar::Bool(_) | EvalScalar::Logical(Some(_))),
        "double" | "float" | "decimal" => {
            matches!(actual, EvalScalar::Real(_) | EvalScalar::Integer(_))
        }
        "integer" | "int" | "long" | "short" | "byte" | "nonNegativeInteger"
        | "positiveInteger" | "negativeInteger" | "nonPositiveInteger" | "unsignedLong"
        | "unsignedInt" | "unsignedShort" | "unsignedByte" => match actual {
            EvalScalar::Integer(_) => true,
            EvalScalar::Real(v) => {
                let rounded = v.round();
                let eps = tol * rounded.abs().max(1.0);
                (*v - rounded).abs() <= eps
            }
            _ => false,
        },
        _ => true,
    }
}

fn match_simple_literal(actual: &EvalScalar<'_>, lit: &str, tol: f64) -> Result<bool, IdsError> {
    match actual {
        EvalScalar::String(s) => Ok(s.as_ref() == lit),
        EvalScalar::Bool(b) => Ok(parse_bool_literal(lit) == Some(*b)),
        EvalScalar::Logical(Some(b)) => Ok(parse_bool_literal(lit) == Some(*b)),
        EvalScalar::Logical(None) => {
            Ok(lit.eq_ignore_ascii_case("UNKNOWN") || lit.eq_ignore_ascii_case("U"))
        }
        EvalScalar::Integer(n) => {
            let trimmed = lit.trim();
            if let Ok(parsed) = trimmed.parse::<i64>() {
                return Ok(*n == parsed);
            }
            let Ok(expected_f) = trimmed.parse::<f64>() else {
                return Ok(false);
            };
            if !expected_f.is_finite() {
                return Err(IdsError::InvalidSpec {
                    detail: format!("non-finite numeric literal '{lit}' (NaN/Inf rejected)"),
                });
            }
            Ok(real_approx_eq(*n as f64, expected_f, tol))
        }
        EvalScalar::Real(v) => {
            if !v.is_finite() {
                return Err(IdsError::InvalidSpec {
                    detail: "non-finite IFC Real value (NaN/Inf rejected)".to_owned(),
                });
            }
            let Ok(expected_f) = lit.trim().parse::<f64>() else {
                return Ok(false);
            };
            if !expected_f.is_finite() {
                return Err(IdsError::InvalidSpec {
                    detail: format!("non-finite numeric literal '{lit}' (NaN/Inf rejected)"),
                });
            }
            Ok(real_approx_eq(*v, expected_f, tol))
        }
    }
}

fn parse_bool_literal(lit: &str) -> Option<bool> {
    let t = lit.trim();
    if t.eq_ignore_ascii_case("true") || t == "1" {
        Some(true)
    } else if t.eq_ignore_ascii_case("false") || t == "0" {
        Some(false)
    } else {
        None
    }
}

fn scalar_as_f64(actual: &EvalScalar<'_>) -> Result<Option<f64>, IdsError> {
    match actual {
        EvalScalar::Integer(n) => Ok(Some(*n as f64)),
        EvalScalar::Real(v) => {
            if !v.is_finite() {
                return Err(IdsError::InvalidSpec {
                    detail: "non-finite IFC Real value (NaN/Inf rejected)".to_owned(),
                });
            }
            Ok(Some(*v))
        }
        _ => Ok(None),
    }
}

fn scalar_to_lexical<'a>(actual: &'a EvalScalar<'_>) -> Cow<'a, str> {
    match actual {
        EvalScalar::String(s) => Cow::Borrowed(s.as_ref()),
        EvalScalar::Integer(n) => Cow::Owned(n.to_string()),
        EvalScalar::Real(v) => Cow::Owned(v.to_string()),
        EvalScalar::Bool(true) | EvalScalar::Logical(Some(true)) => Cow::Borrowed("true"),
        EvalScalar::Bool(false) | EvalScalar::Logical(Some(false)) => Cow::Borrowed("false"),
        EvalScalar::Logical(None) => Cow::Borrowed("UNKNOWN"),
    }
}

fn real_approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    if expected == 0.0 {
        actual.abs() <= tol * 1e-6
    } else {
        let margin = tol * actual.abs().max(expected.abs());
        (actual - expected).abs() <= margin
    }
}

fn check_numeric_bounds(
    actual: f64,
    min_inclusive: Option<f64>,
    max_inclusive: Option<f64>,
    min_exclusive: Option<f64>,
    max_exclusive: Option<f64>,
    tol: f64,
) -> Result<bool, IdsError> {
    if !actual.is_finite() {
        return Err(IdsError::InvalidSpec {
            detail: "non-finite IFC Real value (NaN/Inf rejected)".to_owned(),
        });
    }
    if let Some(b) = min_inclusive {
        if !b.is_finite() {
            return Err(IdsError::InvalidSpec {
                detail: "non-finite minInclusive bound".to_owned(),
            });
        }
        if actual < b - tol * b.abs() {
            return Ok(false);
        }
    }
    if let Some(b) = max_inclusive {
        if !b.is_finite() {
            return Err(IdsError::InvalidSpec {
                detail: "non-finite maxInclusive bound".to_owned(),
            });
        }
        if actual > b + tol * b.abs() {
            return Ok(false);
        }
    }
    if let Some(b) = min_exclusive {
        if !b.is_finite() {
            return Err(IdsError::InvalidSpec {
                detail: "non-finite minExclusive bound".to_owned(),
            });
        }
        if actual <= b + tol * b.abs() {
            return Ok(false);
        }
    }
    if let Some(b) = max_exclusive {
        if !b.is_finite() {
            return Err(IdsError::InvalidSpec {
                detail: "non-finite maxExclusive bound".to_owned(),
            });
        }
        if actual >= b - tol * b.abs() {
            return Ok(false);
        }
    }
    Ok(true)
}

// ============================================================================
// STEP Entity Attribute Schema Table (IFC4 & IFC4.3 ADD2)
// ============================================================================

const ATTRS_ROOT: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
];

const ATTRS_OBJECT: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
];

const ATTRS_PRODUCT: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
];

const ATTRS_ELEMENT: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("Tag", 7),
];

const ATTRS_ELEMENT_PREDEFINED: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("Tag", 7),
    ("PredefinedType", 8),
];

const ATTRS_DOOR_OR_WINDOW_DOOR: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("Tag", 7),
    ("OverallHeight", 8),
    ("OverallWidth", 9),
    ("PredefinedType", 10),
    ("OperationType", 11),
    ("UserDefinedOperationType", 12),
];

const ATTRS_WINDOW: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("Tag", 7),
    ("OverallHeight", 8),
    ("OverallWidth", 9),
    ("PredefinedType", 10),
    ("PartitioningType", 11),
    ("UserDefinedPartitioningType", 12),
];

const ATTRS_STAIR_FLIGHT: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("Tag", 7),
    ("NumberOfRisers", 8),
    ("NumberOfTreads", 9),
    ("RiserHeight", 10),
    ("TreadLength", 11),
    ("PredefinedType", 12),
];

const ATTRS_ELEMENT_ASSEMBLY: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("Tag", 7),
    ("AssemblyPlace", 8),
    ("PredefinedType", 9),
];

const ATTRS_PILE: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("Tag", 7),
    ("PredefinedType", 8),
    ("ConstructionType", 9),
];

const ATTRS_MECHANICAL_FASTENER: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("Tag", 7),
    ("NominalDiameter", 8),
    ("NominalLength", 9),
    ("PredefinedType", 10),
];

const ATTRS_REINFORCING_BAR: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("Tag", 7),
    ("SteelGrade", 8),
    ("NominalDiameter", 9),
    ("CrossSectionArea", 10),
    ("BarLength", 11),
    ("PredefinedType", 12),
    ("BarSurface", 13),
];

const ATTRS_TRANSPORT_IFC4: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("Tag", 7),
    ("OperationType", 8),
    ("CapacityByWeight", 9),
    ("CapacityPeople", 10),
];

const ATTRS_TRANSPORT_IFC4X3: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("Tag", 7),
    ("PredefinedType", 8),
    ("CapacityByWeight", 9),
    ("CapacityPeople", 10),
];

const ATTRS_DISTRIBUTION_PORT: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("FlowDirection", 7),
    ("PredefinedType", 8),
    ("SystemType", 9),
];

const ATTRS_PROJECT: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("LongName", 5),
    ("Phase", 6),
    ("RepresentationContexts", 7),
    ("UnitsInContext", 8),
];

const ATTRS_SPATIAL_STRUCT: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("LongName", 7),
    ("CompositionType", 8),
];

const ATTRS_SPATIAL_ZONE: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("LongName", 7),
    ("PredefinedType", 8),
];

const ATTRS_SITE: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("LongName", 7),
    ("CompositionType", 8),
    ("RefLatitude", 9),
    ("RefLongitude", 10),
    ("RefElevation", 11),
    ("LandTitleNumber", 12),
    ("SiteAddress", 13),
];

const ATTRS_BUILDING: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("LongName", 7),
    ("CompositionType", 8),
    ("ElevationOfRefHeight", 9),
    ("ElevationOfTerrain", 10),
    ("BuildingAddress", 11),
];

const ATTRS_STOREY: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("LongName", 7),
    ("CompositionType", 8),
    ("Elevation", 9),
];

const ATTRS_SPACE: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("LongName", 7),
    ("CompositionType", 8),
    ("PredefinedType", 9),
    ("ElevationWithFlooring", 10),
];

const ATTRS_FACILITY_PREDEFINED: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("LongName", 7),
    ("CompositionType", 8),
    ("PredefinedType", 9),
];

const ATTRS_FACILITY_PART: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("LongName", 7),
    ("CompositionType", 8),
    ("UsageType", 9),
];

const ATTRS_FACILITY_PART_PREDEFINED: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("ObjectPlacement", 5),
    ("Representation", 6),
    ("LongName", 7),
    ("CompositionType", 8),
    ("UsageType", 9),
    ("PredefinedType", 10),
];

const ATTRS_ZONE: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("LongName", 5),
];

const ATTRS_SYSTEM_PREDEFINED: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ObjectType", 4),
    ("PredefinedType", 5),
    ("LongName", 6),
];

const ATTRS_TYPE_OBJECT: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ApplicableOccurrence", 4),
    ("HasPropertySets", 5),
];

const ATTRS_ELEMENT_TYPE_PREDEFINED: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ApplicableOccurrence", 4),
    ("HasPropertySets", 5),
    ("RepresentationMaps", 6),
    ("Tag", 7),
    ("ElementType", 8),
    ("PredefinedType", 9),
];

const ATTRS_FURNITURE_TYPE: &[(&str, usize)] = &[
    ("GlobalId", 0),
    ("OwnerHistory", 1),
    ("Name", 2),
    ("Description", 3),
    ("ApplicableOccurrence", 4),
    ("HasPropertySets", 5),
    ("RepresentationMaps", 6),
    ("Tag", 7),
    ("ElementType", 8),
    ("AssemblyPlace", 9),
    ("PredefinedType", 10),
];

const ATTRS_MATERIAL: &[(&str, usize)] = &[("Name", 0), ("Description", 1), ("Category", 2)];

fn entity_attributes(
    type_name: &str,
    schema_version: Option<IfcSchemaVersion>,
) -> &'static [(&'static str, usize)] {
    match type_name {
        "IFCPROJECT" => ATTRS_PROJECT,
        "IFCSITE" => ATTRS_SITE,
        "IFCBUILDING" => ATTRS_BUILDING,
        "IFCBUILDINGSTOREY" => ATTRS_STOREY,
        "IFCSPACE" => ATTRS_SPACE,
        "IFCSPATIALZONE" | "IFCEXTERNALSPATIALELEMENT" => ATTRS_SPATIAL_ZONE,
        "IFCFACILITY" => ATTRS_SPATIAL_STRUCT,
        "IFCBRIDGE" | "IFCROAD" | "IFCRAILWAY" | "IFCMARINEFACILITY" => ATTRS_FACILITY_PREDEFINED,
        "IFCFACILITYPART" => ATTRS_FACILITY_PART,
        "IFCFACILITYPARTCOMMON"
        | "IFCBRIDGEPART"
        | "IFCROADPART"
        | "IFCRAILWAYPART"
        | "IFCMARINEPART" => ATTRS_FACILITY_PART_PREDEFINED,
        "IFCDOOR" | "IFCDOORSTANDARDCASE" => ATTRS_DOOR_OR_WINDOW_DOOR,
        "IFCWINDOW" | "IFCWINDOWSTANDARDCASE" => ATTRS_WINDOW,
        "IFCSTAIRFLIGHT" => ATTRS_STAIR_FLIGHT,
        "IFCELEMENTASSEMBLY" => ATTRS_ELEMENT_ASSEMBLY,
        "IFCPILE" => ATTRS_PILE,
        "IFCMECHANICALFASTENER" => ATTRS_MECHANICAL_FASTENER,
        "IFCREINFORCINGBAR" => ATTRS_REINFORCING_BAR,
        "IFCTRANSPORTELEMENT" => match schema_version {
            Some(IfcSchemaVersion::Ifc4x3Add2) => ATTRS_TRANSPORT_IFC4X3,
            _ => ATTRS_TRANSPORT_IFC4,
        },
        "IFCDISTRIBUTIONPORT" => ATTRS_DISTRIBUTION_PORT,
        "IFCGROUP" | "IFCSYSTEM" => ATTRS_OBJECT,
        "IFCZONE" => ATTRS_ZONE,
        "IFCBUILDINGSYSTEM" | "IFCDISTRIBUTIONSYSTEM" => ATTRS_SYSTEM_PREDEFINED,
        "IFCFURNITURETYPE" => ATTRS_FURNITURE_TYPE,
        "IFCTYPEOBJECT" => ATTRS_TYPE_OBJECT,
        "IFCELEMENT"
        | "IFCBUILDINGELEMENT"
        | "IFCBUILTELEMENT"
        | "IFCDISTRIBUTIONELEMENT"
        | "IFCDISTRIBUTIONFLOWELEMENT"
        | "IFCFURNISHINGELEMENT" => ATTRS_ELEMENT,
        "IFCPRODUCT" | "IFCANNOTATION" | "IFCPROXY" => ATTRS_PRODUCT,
        "IFCOBJECT" => ATTRS_OBJECT,
        "IFCMATERIAL" => ATTRS_MATERIAL,
        t if t.ends_with("TYPE") && !t.starts_with("IFCREL") => ATTRS_ELEMENT_TYPE_PREDEFINED,
        t if t.starts_with("IFCREL") => ATTRS_ROOT,
        _ => ATTRS_ELEMENT_PREDEFINED,
    }
}

fn extract_named_enum_or_str(
    rec: &EntityRecord,
    attr_name: &str,
    schema_version: Option<IfcSchemaVersion>,
) -> Result<Option<String>, IdsError> {
    let Some((_, idx)) = entity_attributes(&rec.type_name, schema_version)
        .iter()
        .find(|&&(name, _)| name == attr_name)
    else {
        return Ok(None);
    };
    let Some(val) = rec.args.get(*idx) else {
        return Ok(None);
    };
    match val {
        StepValue::Null | StepValue::Derived => Ok(None),
        StepValue::Enum(s) | StepValue::String(s) => Ok(Some(s.clone())),
        _ => Ok(None),
    }
}

fn extract_named_str(
    rec: &EntityRecord,
    attr_name: &str,
    schema_version: Option<IfcSchemaVersion>,
) -> Option<String> {
    let (_, idx) = entity_attributes(&rec.type_name, schema_version)
        .iter()
        .find(|&&(name, _)| name == attr_name)?;
    match rec.args.get(*idx)? {
        StepValue::String(s) if !s.is_empty() => Some(s.clone()),
        _ => None,
    }
}

fn extract_req_ref(rec: &EntityRecord, idx: usize) -> Result<u64, IdsError> {
    match rec.args.get(idx) {
        Some(StepValue::EntityRef(id)) => Ok(*id),
        _ => Err(SchemaError::InvalidAttribute {
            entity_id: rec.id,
            entity_type: rec.type_name.clone(),
            attr_index: idx,
            detail: "expected entity reference '#id'",
        }
        .into()),
    }
}

fn extract_ref_list(rec: &EntityRecord, idx: usize) -> Result<Vec<u64>, IdsError> {
    let Some(StepValue::List(items)) = rec.args.get(idx) else {
        return Err(SchemaError::InvalidAttribute {
            entity_id: rec.id,
            entity_type: rec.type_name.clone(),
            attr_index: idx,
            detail: "expected entity reference list",
        }
        .into());
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let StepValue::EntityRef(id) = item else {
            return Err(SchemaError::InvalidAttribute {
                entity_id: rec.id,
                entity_type: rec.type_name.clone(),
                attr_index: idx,
                detail: "expected entity reference inside list",
            }
            .into());
        };
        out.push(*id);
    }
    Ok(out)
}

fn extract_property_record_datatype(rec: &EntityRecord) -> Option<String> {
    for idx in [2usize, 3, 5] {
        let Some(val) = rec.args.get(idx) else {
            continue;
        };
        match val {
            StepValue::Typed { type_name, .. } => return Some(type_name.clone()),
            StepValue::List(items) => {
                for item in items {
                    if let StepValue::Typed { type_name, .. } = item {
                        return Some(type_name.clone());
                    }
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use ifcr_step::ScanLimits;

    use super::{
        FacetKind, IdsEvalConfig, IdsStatus, validate_ids_bytes, validate_ids_indexed_bytes,
        validate_ids_indexed_reader, validate_ids_reader,
    };
    use crate::spec::{Facet, IdsDocument, IdsInfo, IdsValue, RequirementFacet, Specification};
    use crate::{Cardinality, IdsError, IdsLimits, parse_ids_bytes};

    fn wrap_step(schema: &str, data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('ids.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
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
    fn ids_status_variants_are_distinct() {
        assert_ne!(IdsStatus::Pass, IdsStatus::Fail);
    }

    #[test]
    fn validates_entity_predefined_type_inheritance_and_attributes_with_reader_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        let ids_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<ids xmlns="http://standards.buildingsmart.org/IDS" xmlns:xs="http://www.w3.org/2001/XMLSchema">
  <specifications>
    <specification name="SolidWalls" ifcVersion="IFC4">
      <applicability minOccurs="1" maxOccurs="unbounded">
        <entity>
          <name><simpleValue>IFCWALL</simpleValue></name>
          <predefinedType><simpleValue>SOLIDWALL</simpleValue></predefinedType>
        </entity>
      </applicability>
      <requirements>
        <attribute cardinality="required">
          <name><simpleValue>Name</simpleValue></name>
          <value>
            <xs:restriction base="xs:string">
              <xs:pattern value="W-[0-9]{2}"/>
            </xs:restriction>
          </value>
        </attribute>
        <attribute cardinality="prohibited">
          <name><simpleValue>Tag</simpleValue></name>
        </attribute>
      </requirements>
    </specification>
  </specifications>
</ids>"#;

        // #200 inherits PredefinedType .SOLIDWALL. from #10 via #11 IFCRELDEFINESBYTYPE.
        // #100 has direct .SOLIDWALL. but fails Name pattern and prohibited Tag.
        // #300 has .PARTITIONING. so it is filtered out of applicability.
        let step = wrap_step(
            "IFC4",
            concat!(
                "#10 = IFCWALLTYPE('0000000000000000000010', $, 'WT', $, $, $, $, $, $, .SOLIDWALL.);\n",
                "#11 = IFCRELDEFINESBYTYPE('0000000000000000000011', $, $, $, (#200), #10);\n",
                "#300 = IFCWALL('0000000000000000000300', $, 'Partition', $, $, $, $, $, .PARTITIONING.);\n",
                "#200 = IFCWALL('0000000000000000000200', $, 'W-02', $, $, $, $, $, .NOTDEFINED.);\n",
                "#100 = IFCWALL('0000000000000000000100', $, 'Bad', $, $, $, $, 'T1', .SOLIDWALL.);\n",
            ),
        );

        let doc = parse_ids_bytes(ids_xml, &IdsLimits::default())?;
        let limits = ScanLimits::default();
        let cfg = IdsEvalConfig::default();

        let rep_bytes = validate_ids_bytes(&step, &doc, &limits, &cfg)?;
        let rep_reader = validate_ids_reader(&mut Cursor::new(&step), &doc, &limits, &cfg)?;
        assert_eq!(rep_bytes, rep_reader);

        assert_eq!(rep_bytes.status, IdsStatus::Fail);
        let spec = &rep_bytes.specifications[0];
        assert_eq!(spec.applicable_count, 2);
        assert_eq!(spec.passed_count, 1);
        assert_eq!(spec.failed_count, 1);
        // Ascending #id ordering: #100 appears cleanly and fails both Name and prohibited Tag.
        assert_eq!(spec.failures.len(), 2);
        assert_eq!(spec.failures[0].entity_id, Some(100));
        assert_eq!(spec.failures[0].kind, FacetKind::Attribute);
        assert_eq!(spec.failures[1].entity_id, Some(100));
        assert_eq!(spec.failures[1].kind, FacetKind::Attribute);

        Ok(())
    }

    #[test]
    fn validates_properties_datatypes_quantities_and_real_tolerance_bounds()
    -> Result<(), Box<dyn std::error::Error>> {
        let ids_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<ids xmlns="http://standards.buildingsmart.org/IDS" xmlns:xs="http://www.w3.org/2001/XMLSchema">
  <specifications>
    <specification name="WallProps" ifcVersion="IFC4">
      <applicability minOccurs="1" maxOccurs="unbounded">
        <entity><name><simpleValue>IFCWALL</simpleValue></name></entity>
      </applicability>
      <requirements>
        <property dataType="IFCREAL" cardinality="required">
          <propertySet><simpleValue>Pset_WallCommon</simpleValue></propertySet>
          <baseName><simpleValue>ThermalTransmittance</simpleValue></baseName>
          <value>
            <xs:restriction base="xs:double">
              <xs:minInclusive value="1.0"/>
              <xs:maxExclusive value="2.0"/>
            </xs:restriction>
          </value>
        </property>
        <property dataType="IFCAREAMEASURE" cardinality="required">
          <propertySet><simpleValue>Qto_WallBaseQuantities</simpleValue></propertySet>
          <baseName><simpleValue>NetSideArea</simpleValue></baseName>
          <value>
            <xs:restriction base="xs:double">
              <xs:minExclusive value="0.0"/>
            </xs:restriction>
          </value>
        </property>
        <property dataType="IFCLABEL" cardinality="optional">
          <propertySet><simpleValue>Pset_WallCommon</simpleValue></propertySet>
          <baseName><simpleValue>Reference</simpleValue></baseName>
        </property>
      </requirements>
    </specification>
  </specifications>
</ids>"#;

        // #1: ThermalTransmittance = 1.0 - 5e-7 (passes 1e-6 relative tolerance), NetSideArea = 10.0, Reference = IFCLABEL -> PASS.
        // #2: ThermalTransmittance = 2.0 - 5e-7 (within 1e-6 of maxExclusive 2.0 -> FAILS maxExclusive!), Reference = IFCTEXT (fails IFCLABEL dataType!).
        let step = wrap_step(
            "IFC4",
            concat!(
                "#1 = IFCWALL('0000000000000000000001', $, 'W1', $, $, $, $, $);\n",
                "#2 = IFCWALL('0000000000000000000002', $, 'W2', $, $, $, $, $);\n",
                "#10 = IFCPROPERTYSINGLEVALUE('ThermalTransmittance', $, IFCREAL(0.9999995), $);\n",
                "#11 = IFCPROPERTYSINGLEVALUE('Reference', $, IFCLABEL('EXT-01'), $);\n",
                "#12 = IFCPROPERTYSET('0000000000000000000012', $, 'Pset_WallCommon', $, (#10, #11));\n",
                "#20 = IFCPROPERTYSINGLEVALUE('ThermalTransmittance', $, IFCREAL(1.9999995), $);\n",
                "#21 = IFCPROPERTYSINGLEVALUE('Reference', $, IFCTEXT('WrongType'), $);\n",
                "#22 = IFCPROPERTYSET('0000000000000000000022', $, 'Pset_WallCommon', $, (#20, #21));\n",
                "#30 = IFCQUANTITYAREA('NetSideArea', $, $, 10.0, $);\n",
                "#31 = IFCELEMENTQUANTITY('0000000000000000000031', $, 'Qto_WallBaseQuantities', $, $, (#30));\n",
                "#40 = IFCRELDEFINESBYPROPERTIES('0000000000000000000040', $, $, $, (#1), #12);\n",
                "#41 = IFCRELDEFINESBYPROPERTIES('0000000000000000000041', $, $, $, (#2), #22);\n",
                "#42 = IFCRELDEFINESBYPROPERTIES('0000000000000000000042', $, $, $, (#1, #2), #31);\n",
            ),
        );

        let doc = parse_ids_bytes(ids_xml, &IdsLimits::default())?;
        let limits = ScanLimits::default();
        let cfg = IdsEvalConfig::default();

        let rep = validate_ids_bytes(&step, &doc, &limits, &cfg)?;
        let rep_r = validate_ids_reader(&mut Cursor::new(&step), &doc, &limits, &cfg)?;
        assert_eq!(rep, rep_r);
        assert_eq!(rep.status, IdsStatus::Fail);
        let spec = &rep.specifications[0];
        assert_eq!(spec.applicable_count, 2);
        assert_eq!(spec.passed_count, 1);
        assert_eq!(spec.failed_count, 1);
        assert_eq!(spec.failures.len(), 2);
        assert!(spec.failures.iter().all(|f| f.entity_id == Some(2)));
        assert!(spec.failures.iter().all(|f| f.kind == FacetKind::Property));

        Ok(())
    }

    #[test]
    fn validates_part_of_spatial_nests_fills_and_groups() -> Result<(), Box<dyn std::error::Error>>
    {
        let ids_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<ids xmlns="http://standards.buildingsmart.org/IDS">
  <specifications>
    <specification name="DoorsInStorey" ifcVersion="IFC4">
      <applicability minOccurs="1" maxOccurs="unbounded">
        <entity><name><simpleValue>IFCDOOR</simpleValue></name></entity>
      </applicability>
      <requirements>
        <partOf relation="IFCRELFILLSELEMENT" cardinality="required">
          <entity><name><simpleValue>IFCOPENINGELEMENT</simpleValue></name></entity>
        </partOf>
        <partOf relation="IFCRELCONTAINEDINSPATIALSTRUCTURE" cardinality="required">
          <entity><name><simpleValue>IFCBUILDINGSTOREY</simpleValue></name></entity>
        </partOf>
        <partOf relation="IFCRELASSIGNSTOGROUP" cardinality="required">
          <entity><name><simpleValue>IFCSYSTEM</simpleValue></name></entity>
        </partOf>
        <partOf cardinality="required">
          <entity><name><simpleValue>IFCPROJECT</simpleValue></name></entity>
        </partOf>
      </requirements>
    </specification>
    <specification name="PortInDevice" ifcVersion="IFC4">
      <applicability minOccurs="1" maxOccurs="unbounded">
        <entity><name><simpleValue>IFCDISTRIBUTIONPORT</simpleValue></name></entity>
      </applicability>
      <requirements>
        <partOf relation="IFCRELNESTS" cardinality="required">
          <entity><name><simpleValue>IFCPUMP</simpleValue></name></entity>
        </partOf>
      </requirements>
    </specification>
  </specifications>
</ids>"#;

        let step = wrap_step(
            "IFC4",
            concat!(
                "#1 = IFCPROJECT('0000000000000000000001', $, 'P', $, $, $, $, $, $);\n",
                "#2 = IFCBUILDINGSTOREY('0000000000000000000002', $, 'L1', $, $, $, $, $, .ELEMENT., 0.);\n",
                "#3 = IFCRELAGGREGATES('0000000000000000000003', $, $, $, #1, (#2));\n",
                "#10 = IFCWALL('0000000000000000000010', $, 'W1', $, $, $, $, $);\n",
                "#11 = IFCOPENINGELEMENT('0000000000000000000011', $, 'O1', $, $, $, $, $);\n",
                "#12 = IFCDOOR('0000000000000000000012', $, 'D1', $, $, $, $, $);\n",
                "#13 = IFCSYSTEM('0000000000000000000013', $, 'SecurityDoors', $, $);\n",
                "#14 = IFCRELVOIDSELEMENT('0000000000000000000014', $, $, $, #10, #11);\n",
                "#15 = IFCRELFILLSELEMENT('0000000000000000000015', $, $, $, #11, #12);\n",
                "#16 = IFCRELCONTAINEDINSPATIALSTRUCTURE('0000000000000000000016', $, $, $, (#10, #12), #2);\n",
                "#17 = IFCRELASSIGNSTOGROUP('0000000000000000000017', $, $, $, (#12), $, #13);\n",
                "#20 = IFCPUMP('0000000000000000000020', $, 'Pump1', $, $, $, $, $);\n",
                "#21 = IFCDISTRIBUTIONPORT('0000000000000000000021', $, 'Inlet', $, $, $, $, .SINK., $, $);\n",
                "#22 = IFCRELNESTS('0000000000000000000022', $, $, $, #20, (#21));\n",
            ),
        );

        let doc = parse_ids_bytes(ids_xml, &IdsLimits::default())?;
        let limits = ScanLimits::default();
        let cfg = IdsEvalConfig::default();

        let index = ifcr_step::index_bytes(&step, &limits)?;
        let inverse = ifcr_step::build_inverse_graph(&step, &index, &limits)?;
        let spatial = ifcr_schema::build_spatial_tree_bytes(&step, &index, &limits)?;

        let rep_direct = validate_ids_bytes(&step, &doc, &limits, &cfg)?;
        let rep_indexed = validate_ids_indexed_bytes(
            &step,
            &index,
            &inverse,
            Some(&spatial),
            &doc,
            &limits,
            &cfg,
        )?;
        let rep_reader = validate_ids_indexed_reader(
            &mut Cursor::new(&step),
            &index,
            &inverse,
            Some(&spatial),
            &doc,
            &limits,
            &cfg,
        )?;
        assert_eq!(rep_direct, rep_indexed);
        assert_eq!(rep_direct, rep_reader);
        assert_eq!(rep_direct.status, IdsStatus::Pass);
        assert_eq!(rep_direct.specifications[0].passed_count, 1);
        assert_eq!(rep_direct.specifications[1].passed_count, 1);

        Ok(())
    }

    #[test]
    fn enforces_specification_cardinalities_and_rejects_nan_inf()
    -> Result<(), Box<dyn std::error::Error>> {
        let ids_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<ids xmlns="http://standards.buildingsmart.org/IDS">
  <specifications>
    <specification name="MustHaveBeams" ifcVersion="IFC4">
      <applicability minOccurs="1" maxOccurs="unbounded">
        <entity><name><simpleValue>IFCBEAM</simpleValue></name></entity>
      </applicability>
    </specification>
    <specification name="OptionalColumns" ifcVersion="IFC4">
      <applicability minOccurs="0" maxOccurs="unbounded">
        <entity><name><simpleValue>IFCCOLUMN</simpleValue></name></entity>
      </applicability>
      <requirements>
        <attribute cardinality="required">
          <name><simpleValue>Name</simpleValue></name>
        </attribute>
      </requirements>
    </specification>
    <specification name="NoSlabs" ifcVersion="IFC4">
      <applicability minOccurs="0" maxOccurs="0">
        <entity><name><simpleValue>IFCSLAB</simpleValue></name></entity>
      </applicability>
    </specification>
  </specifications>
</ids>"#;

        let step = wrap_step(
            "IFC4",
            "#50 = IFCSLAB('0000000000000000000050', $, 'S1', $, $, $, $, $);\n",
        );

        let doc = parse_ids_bytes(ids_xml, &IdsLimits::default())?;
        let rep = validate_ids_bytes(
            &step,
            &doc,
            &ScanLimits::default(),
            &IdsEvalConfig::default(),
        )?;
        assert_eq!(rep.status, IdsStatus::Fail);
        // Spec 0 (Required, 0 beams): Fail
        assert_eq!(rep.specifications[0].status, IdsStatus::Fail);
        assert_eq!(
            rep.specifications[0].failures[0].kind,
            FacetKind::SpecificationCardinality
        );
        assert_eq!(rep.specifications[0].failures[0].entity_id, None);
        // Spec 1 (Optional, 0 columns): Pass
        assert_eq!(rep.specifications[1].status, IdsStatus::Pass);
        // Spec 2 (Prohibited, 1 slab): Fail
        assert_eq!(rep.specifications[2].status, IdsStatus::Fail);
        assert_eq!(
            rep.specifications[2].failures[0].kind,
            FacetKind::SpecificationCardinality
        );
        assert_eq!(rep.specifications[2].failures[0].entity_id, Some(50));

        // Reject NaN / Inf in manually constructed IdsDocument or IdsEvalConfig.
        let bad_doc = IdsDocument {
            info: IdsInfo::default(),
            specifications: vec![Specification {
                name: "bad".to_owned(),
                ifc_versions: vec!["IFC4".to_owned()],
                identifier: None,
                description: None,
                instructions: None,
                cardinality: Cardinality::Optional,
                applicability: vec![Facet::Entity {
                    name: IdsValue::Simple("IFCWALL".to_owned()),
                    predefined_type: None,
                }],
                requirements: vec![RequirementFacet {
                    facet: Facet::Attribute {
                        name: IdsValue::Simple("Name".to_owned()),
                        value: Some(IdsValue::Restriction {
                            base: "double".to_owned(),
                            enumeration: Vec::new(),
                            min_inclusive: Some(f64::NAN),
                            max_inclusive: None,
                            min_exclusive: None,
                            max_exclusive: None,
                            min_length: None,
                            max_length: None,
                            pattern: None,
                        }),
                    },
                    cardinality: Cardinality::Required,
                }],
            }],
        };
        assert!(matches!(
            validate_ids_bytes(
                &step,
                &bad_doc,
                &ScanLimits::default(),
                &IdsEvalConfig::default()
            ),
            Err(IdsError::InvalidSpec { .. })
        ));
        assert!(matches!(
            validate_ids_bytes(
                &step,
                &doc,
                &ScanLimits::default(),
                &IdsEvalConfig {
                    real_tolerance: f64::INFINITY,
                }
            ),
            Err(IdsError::InvalidSpec { .. })
        ));

        Ok(())
    }

    #[test]
    fn validates_userdefined_predefined_type_and_prohibited_property_and_real_boundaries()
    -> Result<(), Box<dyn std::error::Error>> {
        let ids_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<ids xmlns="http://standards.buildingsmart.org/IDS" xmlns:xs="http://www.w3.org/2001/XMLSchema">
  <specifications>
    <specification name="AcousticWalls" ifcVersion="IFC4">
      <applicability minOccurs="1" maxOccurs="unbounded">
        <entity>
          <name><simpleValue>IFCWALL</simpleValue></name>
          <predefinedType><simpleValue>Acoustic</simpleValue></predefinedType>
        </entity>
      </applicability>
      <requirements>
        <property cardinality="prohibited">
          <propertySet><simpleValue>Pset_WallCommon</simpleValue></propertySet>
          <baseName><simpleValue>LegacyCode</simpleValue></baseName>
        </property>
        <property cardinality="required">
          <propertySet><simpleValue>Pset_WallCommon</simpleValue></propertySet>
          <baseName><simpleValue>Status</simpleValue></baseName>
          <value>
            <xs:restriction base="xs:string">
              <xs:enumeration value="NEW"/>
              <xs:enumeration value="EXISTING"/>
            </xs:restriction>
          </value>
        </property>
        <property cardinality="required">
          <propertySet><simpleValue>Pset_WallCommon</simpleValue></propertySet>
          <baseName><simpleValue>Thickness</simpleValue></baseName>
          <value>
            <xs:restriction base="xs:double">
              <xs:minInclusive value="10.0"/>
              <xs:maxInclusive value="20.0"/>
            </xs:restriction>
          </value>
        </property>
      </requirements>
    </specification>
  </specifications>
</ids>"#;

        // #1: USERDEFINED + ObjectType='Acoustic', Thickness = 10.0 - 5e-6 (inside 1e-5 = 10 * 1e-6), Status=NEW -> PASS
        // #2: USERDEFINED + ObjectType='Acoustic', LegacyCode present (fails prohibited), Thickness = 20.0 + 3e-5 (outside 2e-5) -> FAIL
        let step = wrap_step(
            "IFC4",
            concat!(
                "#1 = IFCWALL('0000000000000000000001', $, 'W1', $, 'Acoustic', $, $, $, .USERDEFINED.);\n",
                "#2 = IFCWALL('0000000000000000000002', $, 'W2', $, 'Acoustic', $, $, $, .USERDEFINED.);\n",
                "#10 = IFCPROPERTYENUMERATION('PEnum_Status', (IFCLABEL('NEW'), IFCLABEL('EXISTING')), $);\n",
                "#11 = IFCPROPERTYENUMERATEDVALUE('Status', $, (IFCLABEL('NEW')), #10);\n",
                "#12 = IFCPROPERTYSINGLEVALUE('Thickness', $, IFCREAL(9.999995), $);\n",
                "#13 = IFCPROPERTYSET('0000000000000000000013', $, 'Pset_WallCommon', $, (#11, #12));\n",
                "#20 = IFCPROPERTYSINGLEVALUE('LegacyCode', $, IFCLABEL('OLD'), $);\n",
                "#21 = IFCPROPERTYSINGLEVALUE('Thickness', $, IFCREAL(20.00003), $);\n",
                "#22 = IFCPROPERTYSET('0000000000000000000022', $, 'Pset_WallCommon', $, (#11, #20, #21));\n",
                "#30 = IFCRELDEFINESBYPROPERTIES('0000000000000000000030', $, $, $, (#1), #13);\n",
                "#31 = IFCRELDEFINESBYPROPERTIES('0000000000000000000031', $, $, $, (#2), #22);\n",
            ),
        );

        let doc = parse_ids_bytes(ids_xml, &IdsLimits::default())?;
        let rep = validate_ids_bytes(
            &step,
            &doc,
            &ScanLimits::default(),
            &IdsEvalConfig::default(),
        )?;
        assert_eq!(rep.status, IdsStatus::Fail);
        let spec = &rep.specifications[0];
        assert_eq!(spec.applicable_count, 2);
        assert_eq!(spec.passed_count, 1);
        assert_eq!(spec.failed_count, 1);
        assert_eq!(spec.failures.len(), 2);
        assert!(spec.failures.iter().all(|f| f.entity_id == Some(2)));
        Ok(())
    }
}
