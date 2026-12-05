use std::collections::{BTreeMap, HashMap, btree_map::Entry};
use std::io::Write;

use crate::StepError;
use crate::header::Header;
use crate::value::{ComplexEntityRecord, EntityComponent, EntityRecord, ParsedEntity, StepValue};
use crate::writer::{StepWriter, validate_header, write_entity, write_step_preamble};

/// Monotonic STEP entity instance `#id` allocator starting at `#1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdAllocator {
    next: Option<u64>,
}

impl Default for IdAllocator {
    fn default() -> Self {
        Self::new()
    }
}

impl IdAllocator {
    /// Creates a new allocator starting at `#1`.
    #[must_use]
    pub const fn new() -> Self {
        Self { next: Some(1) }
    }

    /// Creates an allocator starting at `first_id`, rejecting `#0`.
    pub fn starting_at(first_id: u64) -> Result<Self, StepError> {
        if first_id == 0 {
            return Err(StepError::Syntax {
                offset: 0,
                detail: "entity instance ID #0 is not valid in STEP",
            });
        }
        Ok(Self {
            next: Some(first_id),
        })
    }

    /// Allocates and returns the next strictly increasing entity identifier.
    pub fn next_id(&mut self) -> Result<u64, StepError> {
        let Some(id) = self.next else {
            return Err(StepError::LimitExceeded {
                kind: "entity_id",
                actual: u64::MAX,
                limit: u64::MAX,
            });
        };
        self.next = id.checked_add(1);
        Ok(id)
    }

    /// Returns the next identifier that will be allocated without consuming it.
    #[must_use]
    pub const fn peek(&self) -> Option<u64> {
        self.next
    }

    /// Advances the allocator past `used_id` so future allocations never collide with it.
    pub fn reserve_used(&mut self, used_id: u64) {
        if let Some(cur) = self.next
            && used_id >= cur
        {
            self.next = used_id.checked_add(1);
        }
    }
}

/// In-memory STEP Part 21 exchange document builder.
///
/// Stores entities sorted by ascending `#id`, rejects `#0` and duplicate identifiers, provides
/// optional dangling `EntityRef` checks, and deterministically interns points, directions, and
/// placements by exact normalized IEEE-754 bit keys.
#[derive(Debug, Clone)]
pub struct StepDocument {
    header: Header,
    allocator: IdAllocator,
    entities: BTreeMap<u64, ParsedEntity>,
    validate_refs_on_write: bool,
    points_2d: HashMap<[u64; 2], u64>,
    points_3d: HashMap<[u64; 3], u64>,
    dirs_2d: HashMap<[u64; 2], u64>,
    dirs_3d: HashMap<[u64; 3], u64>,
    axis_2d: HashMap<(u64, Option<u64>), u64>,
    axis_3d: HashMap<(u64, Option<u64>, Option<u64>), u64>,
    local_placements: HashMap<(Option<u64>, u64), u64>,
}

impl StepDocument {
    /// Creates an empty [`StepDocument`] with `header` and ref validation disabled by default.
    #[must_use]
    pub fn new(header: Header) -> Self {
        Self {
            header,
            allocator: IdAllocator::new(),
            entities: BTreeMap::new(),
            validate_refs_on_write: false,
            points_2d: HashMap::new(),
            points_3d: HashMap::new(),
            dirs_2d: HashMap::new(),
            dirs_3d: HashMap::new(),
            axis_2d: HashMap::new(),
            axis_3d: HashMap::new(),
            local_placements: HashMap::new(),
        }
    }

    /// Enables or disables dangling `EntityRef` checks during [`Self::to_step_string`] and
    /// [`Self::write_to`].
    #[must_use]
    pub const fn with_ref_validation(mut self, enabled: bool) -> Self {
        self.validate_refs_on_write = enabled;
        self
    }

    /// Sets whether serialization methods run [`Self::validate_refs`] automatically.
    pub fn set_ref_validation(&mut self, enabled: bool) {
        self.validate_refs_on_write = enabled;
    }

    /// Returns an immutable reference to the STEP `HEADER` metadata.
    #[must_use]
    pub const fn header(&self) -> &Header {
        &self.header
    }

    /// Returns a mutable reference to the STEP `HEADER` metadata.
    pub fn header_mut(&mut self) -> &mut Header {
        &mut self.header
    }

    /// Returns the number of entity records in the document.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entities.len()
    }

    /// Returns `true` when the document contains zero entity records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    /// Returns `true` if entity `#id` is present in the document.
    #[must_use]
    pub fn contains_id(&self, id: u64) -> bool {
        self.entities.contains_key(&id)
    }

    /// Looks up entity `#id` in `O(log N)` time.
    #[must_use]
    pub fn get(&self, id: u64) -> Option<&ParsedEntity> {
        self.entities.get(&id)
    }

    /// Iterates over all entity records in ascending `#id` order.
    pub fn iter(&self) -> impl Iterator<Item = &ParsedEntity> {
        self.entities.values()
    }

    /// Reserves and returns the next monotonic `#id` without inserting an entity yet.
    pub fn alloc_id(&mut self) -> Result<u64, StepError> {
        alloc_fresh_id(&mut self.allocator, &self.entities)
    }

    /// Inserts a pre-built [`ParsedEntity`], rejecting `#0` and duplicate identifiers.
    pub fn insert(&mut self, entity: ParsedEntity) -> Result<u64, StepError> {
        let id = entity.id();
        if id == 0 {
            return Err(StepError::Syntax {
                offset: 0,
                detail: "entity instance ID #0 is not valid in STEP",
            });
        }
        match self.entities.entry(id) {
            Entry::Occupied(_) => Err(StepError::DuplicateEntityId {
                id,
                offset: 0,
                first_offset: 0,
            }),
            Entry::Vacant(slot) => {
                slot.insert(entity);
                self.allocator.reserve_used(id);
                Ok(id)
            }
        }
    }

    /// Inserts a simple STEP entity with explicit `id`, rejecting `#0` and duplicates.
    pub fn insert_simple(
        &mut self,
        id: u64,
        type_name: impl Into<String>,
        args: Vec<StepValue>,
    ) -> Result<u64, StepError> {
        let mut type_name = type_name.into();
        type_name.make_ascii_uppercase();
        self.insert(ParsedEntity::Simple(EntityRecord {
            id,
            type_name,
            args,
        }))
    }

    /// Allocates the next monotonic `#id` and inserts a simple STEP entity record.
    pub fn add_simple(
        &mut self,
        type_name: impl Into<String>,
        args: Vec<StepValue>,
    ) -> Result<u64, StepError> {
        let id = self.alloc_id()?;
        self.insert_simple(id, type_name, args)
    }

    /// Allocates the next monotonic `#id` and inserts a complex STEP entity record.
    pub fn add_complex(&mut self, components: Vec<EntityComponent>) -> Result<u64, StepError> {
        let id = self.alloc_id()?;
        self.insert(ParsedEntity::Complex(ComplexEntityRecord {
            id,
            components,
        }))
    }

    /// Checks that every `StepValue::EntityRef` in the document points to a non-zero existing `#id`.
    pub fn validate_refs(&self) -> Result<(), StepError> {
        let mut stack = Vec::new();
        for entity in self.entities.values() {
            match entity {
                ParsedEntity::Simple(rec) => self.check_arg_refs(&rec.args, &mut stack)?,
                ParsedEntity::Complex(rec) => {
                    for comp in &rec.components {
                        self.check_arg_refs(&comp.args, &mut stack)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn check_arg_refs<'a>(
        &self,
        args: &'a [StepValue],
        stack: &mut Vec<&'a StepValue>,
    ) -> Result<(), StepError> {
        stack.clear();
        stack.extend(args);
        while let Some(val) = stack.pop() {
            match val {
                StepValue::EntityRef(target) => {
                    if *target == 0 || !self.entities.contains_key(target) {
                        return Err(StepError::Syntax {
                            offset: 0,
                            detail: "dangling or zero entity reference in STEP document",
                        });
                    }
                }
                StepValue::Typed { value, .. } => stack.push(value),
                StepValue::List(items) => stack.extend(items),
                _ => {}
            }
        }
        Ok(())
    }

    /// Interns a 2D `IFCCARTESIANPOINT((x, y))` by exact normalized IEEE-754 bit key.
    pub fn intern_point2(&mut self, coords: [f64; 2]) -> Result<u64, StepError> {
        intern_coord_list(
            &mut self.points_2d,
            &mut self.allocator,
            &mut self.entities,
            "IFCCARTESIANPOINT",
            coords,
            false,
        )
    }

    /// Interns a 3D `IFCCARTESIANPOINT((x, y, z))` by exact normalized IEEE-754 bit key.
    pub fn intern_point3(&mut self, coords: [f64; 3]) -> Result<u64, StepError> {
        intern_coord_list(
            &mut self.points_3d,
            &mut self.allocator,
            &mut self.entities,
            "IFCCARTESIANPOINT",
            coords,
            false,
        )
    }

    /// Interns a 2D `IFCDIRECTION((dx, dy))` by exact normalized IEEE-754 bit key.
    pub fn intern_direction2(&mut self, ratios: [f64; 2]) -> Result<u64, StepError> {
        intern_coord_list(
            &mut self.dirs_2d,
            &mut self.allocator,
            &mut self.entities,
            "IFCDIRECTION",
            ratios,
            true,
        )
    }

    /// Interns a 3D `IFCDIRECTION((dx, dy, dz))` by exact normalized IEEE-754 bit key.
    pub fn intern_direction3(&mut self, ratios: [f64; 3]) -> Result<u64, StepError> {
        intern_coord_list(
            &mut self.dirs_3d,
            &mut self.allocator,
            &mut self.entities,
            "IFCDIRECTION",
            ratios,
            true,
        )
    }

    /// Interns an `IFCAXIS2PLACEMENT2D` from `location` and optional 2D `ref_dir`.
    pub fn intern_axis2_placement_2d(
        &mut self,
        location: [f64; 2],
        ref_dir: Option<[f64; 2]>,
    ) -> Result<u64, StepError> {
        let loc_id = self.intern_point2(location)?;
        let ref_id = ref_dir.map(|d| self.intern_direction2(d)).transpose()?;
        let key = (loc_id, ref_id);
        if let Some(&id) = self.axis_2d.get(&key) {
            return Ok(id);
        }
        let id = self.add_simple(
            "IFCAXIS2PLACEMENT2D",
            vec![StepValue::EntityRef(loc_id), opt_ref_value(ref_id)],
        )?;
        self.axis_2d.insert(key, id);
        Ok(id)
    }

    /// Interns an `IFCAXIS2PLACEMENT3D` from `location`, optional `axis`, and optional `ref_dir`.
    pub fn intern_axis2_placement_3d(
        &mut self,
        location: [f64; 3],
        axis: Option<[f64; 3]>,
        ref_dir: Option<[f64; 3]>,
    ) -> Result<u64, StepError> {
        let loc_id = self.intern_point3(location)?;
        let axis_id = axis.map(|a| self.intern_direction3(a)).transpose()?;
        let ref_id = ref_dir.map(|r| self.intern_direction3(r)).transpose()?;
        let key = (loc_id, axis_id, ref_id);
        if let Some(&id) = self.axis_3d.get(&key) {
            return Ok(id);
        }
        let id = self.add_simple(
            "IFCAXIS2PLACEMENT3D",
            vec![
                StepValue::EntityRef(loc_id),
                opt_ref_value(axis_id),
                opt_ref_value(ref_id),
            ],
        )?;
        self.axis_3d.insert(key, id);
        Ok(id)
    }

    /// Interns an `IFCLOCALPLACEMENT(placement_rel_to, relative_placement_id)`.
    pub fn intern_local_placement(
        &mut self,
        placement_rel_to: Option<u64>,
        relative_placement_id: u64,
    ) -> Result<u64, StepError> {
        if placement_rel_to == Some(0) || relative_placement_id == 0 {
            return Err(StepError::Syntax {
                offset: 0,
                detail: "entity reference #0 is not valid in STEP",
            });
        }
        let key = (placement_rel_to, relative_placement_id);
        if let Some(&id) = self.local_placements.get(&key) {
            return Ok(id);
        }
        let id = self.add_simple(
            "IFCLOCALPLACEMENT",
            vec![
                opt_ref_value(placement_rel_to),
                StepValue::EntityRef(relative_placement_id),
            ],
        )?;
        self.local_placements.insert(key, id);
        Ok(id)
    }

    /// Serializes the document in ascending `#id` order into a STEP Part 21 [`String`].
    pub fn to_step_string(&self) -> Result<String, StepError> {
        validate_header(&self.header)?;
        if self.validate_refs_on_write {
            self.validate_refs()?;
        }
        let mut out = String::with_capacity(256 + self.entities.len().saturating_mul(64));
        write_step_preamble(&self.header, &mut out);
        for entity in self.entities.values() {
            write_entity(entity, &mut out)?;
            out.push('\n');
        }
        out.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
        Ok(out)
    }

    /// Streams the document in ascending `#id` order into any [`Write`] sink.
    pub fn write_to<W: Write>(&self, writer: W) -> Result<(), StepError> {
        if self.validate_refs_on_write {
            self.validate_refs()?;
        }
        let mut sw = StepWriter::new(writer, &self.header)?;
        for entity in self.entities.values() {
            sw.write_entity(entity)?;
        }
        let _inner = sw.finish()?;
        Ok(())
    }
}

fn alloc_fresh_id(
    allocator: &mut IdAllocator,
    entities: &BTreeMap<u64, ParsedEntity>,
) -> Result<u64, StepError> {
    loop {
        let id = allocator.next_id()?;
        if !entities.contains_key(&id) {
            return Ok(id);
        }
    }
}

fn intern_coord_list<const N: usize>(
    cache: &mut HashMap<[u64; N], u64>,
    allocator: &mut IdAllocator,
    entities: &mut BTreeMap<u64, ParsedEntity>,
    type_name: &'static str,
    vals: [f64; N],
    reject_zero: bool,
) -> Result<u64, StepError> {
    let (key, norm) = canonical_bits(vals)?;
    if reject_zero && norm.iter().all(|&v| v == 0.0) {
        return Err(StepError::Syntax {
            offset: 0,
            detail: "IfcDirection ratios must not all be zero",
        });
    }
    if let Some(&id) = cache.get(&key) {
        return Ok(id);
    }
    let id = alloc_fresh_id(allocator, entities)?;
    let args = vec![StepValue::List(
        norm.into_iter().map(StepValue::Real).collect(),
    )];
    entities.insert(
        id,
        ParsedEntity::Simple(EntityRecord {
            id,
            type_name: type_name.to_owned(),
            args,
        }),
    );
    cache.insert(key, id);
    Ok(id)
}

fn canonical_bits<const N: usize>(vals: [f64; N]) -> Result<([u64; N], [f64; N]), StepError> {
    let mut keys = [0_u64; N];
    let mut norm = [0.0_f64; N];
    for ((dst_key, dst_norm), v) in keys.iter_mut().zip(norm.iter_mut()).zip(vals) {
        if !v.is_finite() {
            return Err(StepError::Syntax {
                offset: 0,
                detail: "non-finite real literal (NaN/Infinity) is not valid in STEP",
            });
        }
        let clean = if v == 0.0 { 0.0 } else { v };
        *dst_key = clean.to_bits();
        *dst_norm = clean;
    }
    Ok((keys, norm))
}

#[inline]
fn opt_ref_value(id: Option<u64>) -> StepValue {
    match id {
        Some(target) => StepValue::EntityRef(target),
        None => StepValue::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::{IdAllocator, StepDocument};
    use crate::header::{FileDescription, FileName, FileSchema, Header};
    use crate::value::{EntityRecord, ParsedEntity, StepValue};
    use crate::{ScanLimits, StepError, index_bytes};

    fn test_header() -> Header {
        Header {
            file_description: FileDescription {
                description: vec!["ViewDefinition [ReferenceView]".to_owned()],
                implementation_level: "2;1".to_owned(),
            },
            file_name: FileName {
                name: "test.ifc".to_owned(),
                time_stamp: "2026-01-01T00:00:00".to_owned(),
                author: vec!["ifcr".to_owned()],
                organization: vec!["ml-rust".to_owned()],
                preprocessor_version: "ifcr".to_owned(),
                originating_system: "ifcr-step".to_owned(),
                authorization: "none".to_owned(),
            },
            file_schema: FileSchema {
                schema_identifiers: vec!["IFC4X3_ADD2".to_owned()],
            },
        }
    }

    #[test]
    fn id_allocator_starts_at_one_rejects_zero_and_handles_max()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut alloc = IdAllocator::new();
        assert_eq!(alloc.peek(), Some(1));
        assert_eq!(alloc.next_id()?, 1);
        assert_eq!(alloc.next_id()?, 2);
        alloc.reserve_used(10);
        assert_eq!(alloc.next_id()?, 11);

        assert!(matches!(
            IdAllocator::starting_at(0),
            Err(StepError::Syntax { .. })
        ));

        let mut at_max = IdAllocator::starting_at(u64::MAX)?;
        assert_eq!(at_max.next_id()?, u64::MAX);
        assert_eq!(at_max.peek(), None);
        assert!(matches!(
            at_max.next_id(),
            Err(StepError::LimitExceeded { .. })
        ));
        Ok(())
    }

    #[test]
    fn document_sorts_entities_rejects_duplicates_and_validates_refs()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut doc = StepDocument::new(test_header());

        doc.insert_simple(30, "IFCDIRECTION", vec![StepValue::List(vec![])])?;
        doc.insert_simple(10, "IFCCARTESIANPOINT", vec![StepValue::List(vec![])])?;
        let auto_id = doc.add_simple(
            "IFCAXIS2PLACEMENT3D",
            vec![
                StepValue::EntityRef(10),
                StepValue::EntityRef(30),
                StepValue::Null,
            ],
        )?;
        assert_eq!(auto_id, 31);

        // Reject #0 and duplicate IDs.
        assert!(matches!(
            doc.insert_simple(0, "IFCWALL", Vec::new()),
            Err(StepError::Syntax { .. })
        ));
        assert!(matches!(
            doc.insert_simple(10, "IFCWALL", Vec::new()),
            Err(StepError::DuplicateEntityId { id: 10, .. })
        ));

        // Sorted ascending order + stream/string parity.
        let ids: Vec<u64> = doc.iter().map(ParsedEntity::id).collect();
        assert_eq!(ids, vec![10, 30, 31]);
        doc.validate_refs()?;

        let text = doc.to_step_string()?;
        let mut streamed = Vec::new();
        doc.write_to(&mut streamed)?;
        assert_eq!(text.as_bytes(), streamed.as_slice());

        let index = index_bytes(text.as_bytes(), &ScanLimits::default())?;
        assert_eq!(index.ids(), &[10, 30, 31]);

        // Dangling reference rejected when validated.
        doc.insert(ParsedEntity::Simple(EntityRecord {
            id: 40,
            type_name: "IFCLOCALPLACEMENT".to_owned(),
            args: vec![StepValue::Null, StepValue::EntityRef(999)],
        }))?;
        assert!(matches!(doc.validate_refs(), Err(StepError::Syntax { .. })));
        assert!(doc.to_step_string().is_ok());
        doc.set_ref_validation(true);
        assert!(matches!(
            doc.to_step_string(),
            Err(StepError::Syntax { .. })
        ));
        assert!(matches!(
            doc.write_to(Vec::new()),
            Err(StepError::Syntax { .. })
        ));

        Ok(())
    }

    #[test]
    fn interns_points_directions_and_placements_by_normalized_bits()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut doc = StepDocument::new(test_header());

        let p3_a = doc.intern_point3([0.0, -0.0, 1.5])?;
        let p3_b = doc.intern_point3([-0.0, 0.0, 1.5])?;
        assert_eq!(p3_a, p3_b);

        // 2D point (0, 0) must not collide with 3D point (0, 0, 0).
        let p2_a = doc.intern_point2([0.0, 0.0])?;
        let p2_b = doc.intern_point2([-0.0, -0.0])?;
        assert_eq!(p2_a, p2_b);
        assert_ne!(p2_a, p3_a);

        let d3_a = doc.intern_direction3([0.0, 0.0, 1.0])?;
        let d3_b = doc.intern_direction3([-0.0, -0.0, 1.0])?;
        assert_eq!(d3_a, d3_b);

        let ax1 = doc.intern_axis2_placement_3d([1.0, 2.0, 3.0], Some([0.0, 0.0, 1.0]), None)?;
        let ax2 = doc.intern_axis2_placement_3d([1.0, 2.0, 3.0], Some([-0.0, 0.0, 1.0]), None)?;
        assert_eq!(ax1, ax2);

        let lp1 = doc.intern_local_placement(None, ax1)?;
        let lp2 = doc.intern_local_placement(None, ax2)?;
        assert_eq!(lp1, lp2);

        assert!(matches!(
            doc.intern_point3([f64::NAN, 0.0, 0.0]),
            Err(StepError::Syntax { .. })
        ));
        assert!(matches!(
            doc.intern_direction3([0.0, -0.0, 0.0]),
            Err(StepError::Syntax { .. })
        ));
        assert!(matches!(
            doc.intern_local_placement(None, 0),
            Err(StepError::Syntax { .. })
        ));

        Ok(())
    }
}
