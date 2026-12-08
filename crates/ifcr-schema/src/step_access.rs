use std::io::{Cursor, Read, Seek};

use ifcr_step::{
    COMPLEX_TYPE_NAME, EntityIndex, EntityRecord, EntitySpan, ParsedEntity, ScanLimits, StepError,
    StepValue, parse_entity,
};

use crate::error::SchemaError;
use crate::guid::IfcGuid;

pub(crate) enum EntitySource<'a, R: Read + Seek> {
    Bytes(&'a [u8]),
    Reader(&'a mut R),
}

pub(crate) struct EntityReader<'a, R: Read + Seek> {
    source: EntitySource<'a, R>,
    pub(crate) index: &'a EntityIndex,
    limits: &'a ScanLimits,
    scratch: Vec<u8>,
}

impl<'a> EntityReader<'a, Cursor<&'a [u8]>> {
    pub(crate) fn from_bytes(
        bytes: &'a [u8],
        index: &'a EntityIndex,
        limits: &'a ScanLimits,
    ) -> Self {
        Self {
            source: EntitySource::Bytes(bytes),
            index,
            limits,
            scratch: Vec::new(),
        }
    }
}

impl<'a, R: Read + Seek> EntityReader<'a, R> {
    pub(crate) fn from_reader(
        reader: &'a mut R,
        index: &'a EntityIndex,
        limits: &'a ScanLimits,
    ) -> Self {
        Self {
            source: EntitySource::Reader(reader),
            index,
            limits,
            scratch: Vec::new(),
        }
    }

    pub(crate) fn is_reader(&self) -> bool {
        matches!(self.source, EntitySource::Reader(_))
    }

    pub(crate) fn spans_for_slots(
        &self,
        slots: &[u32],
    ) -> Result<Vec<(usize, EntitySpan)>, SchemaError> {
        let mut ordered = Vec::with_capacity(slots.len());
        for (idx, &slot) in slots.iter().enumerate() {
            ordered.push((idx, span_at(self.index, slot)?));
        }
        if self.is_reader() {
            ordered.sort_unstable_by_key(|&(_, span)| span.offset);
        }
        Ok(ordered)
    }

    pub(crate) fn spans_for_ids(&self, ids: &[u64]) -> Result<Vec<EntitySpan>, SchemaError> {
        let mut spans = Vec::with_capacity(ids.len());
        for &id in ids {
            let span = self.index.get(id).ok_or(SchemaError::DanglingRef {
                source_id: 0,
                target_id: id,
            })?;
            spans.push(span);
        }
        if self.is_reader() {
            spans.sort_unstable_by_key(|s| s.offset);
        }
        Ok(spans)
    }

    pub(crate) fn read_simple(
        &mut self,
        source_id: u64,
        target_id: u64,
    ) -> Result<EntityRecord, SchemaError> {
        let Some(span) = self.index.get(target_id) else {
            return Err(SchemaError::DanglingRef {
                source_id,
                target_id,
            });
        };
        self.read_simple_span(span)
    }

    pub(crate) fn read_simple_slot(&mut self, slot: usize) -> Result<EntityRecord, SchemaError> {
        let Some(span) = self.index.at(slot) else {
            return Err(SchemaError::DanglingRef {
                source_id: 0,
                target_id: 0,
            });
        };
        self.read_simple_span(span)
    }

    pub(crate) fn read_simple_span(
        &mut self,
        span: EntitySpan,
    ) -> Result<EntityRecord, SchemaError> {
        if span.len as usize > self.limits.max_entity_bytes {
            return Err(StepError::LimitExceeded {
                kind: "max_entity_bytes",
                actual: u64::from(span.len),
                limit: self.limits.max_entity_bytes as u64,
            }
            .into());
        }
        if self.index.type_name(span.type_id) == Some(COMPLEX_TYPE_NAME) {
            return Err(complex_entity_err(span.id));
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
                    .read_entity_bytes(reader, span.id, &mut self.scratch)?
                    .ok_or(SchemaError::DanglingRef {
                        source_id: 0,
                        target_id: span.id,
                    })?;
                parse_entity(raw, self.limits)?
            }
        };

        match parsed {
            ParsedEntity::Simple(rec) => Ok(rec),
            ParsedEntity::Complex(_) => Err(complex_entity_err(span.id)),
        }
    }
}

fn complex_entity_err(entity_id: u64) -> SchemaError {
    SchemaError::InvalidAttribute {
        entity_id,
        entity_type: COMPLEX_TYPE_NAME.to_owned(),
        attr_index: 0,
        detail: "expected simple STEP entity, found complex entity",
    }
}

fn invalid_attr(rec: &EntityRecord, attr_index: usize, detail: &'static str) -> SchemaError {
    SchemaError::InvalidAttribute {
        entity_id: rec.id,
        entity_type: rec.type_name.clone(),
        attr_index,
        detail,
    }
}

pub(crate) fn span_at(index: &EntityIndex, slot: u32) -> Result<EntitySpan, SchemaError> {
    index.at(slot as usize).ok_or(SchemaError::DanglingRef {
        source_id: 0,
        target_id: 0,
    })
}

pub(crate) fn check_ref_exists(
    index: &EntityIndex,
    source_id: u64,
    target_id: u64,
) -> Result<(), SchemaError> {
    if index.get(target_id).is_none() {
        return Err(SchemaError::DanglingRef {
            source_id,
            target_id,
        });
    }
    Ok(())
}

pub(crate) fn resolve_slot(
    index: &EntityIndex,
    source_id: u64,
    target_id: u64,
) -> Result<u32, SchemaError> {
    index
        .ids()
        .binary_search(&target_id)
        .map(|slot| slot as u32)
        .map_err(|_| SchemaError::DanglingRef {
            source_id,
            target_id,
        })
}

pub(crate) fn attr(rec: &EntityRecord, idx: usize) -> Result<&StepValue, SchemaError> {
    rec.args
        .get(idx)
        .ok_or_else(|| invalid_attr(rec, idx, "missing required attribute"))
}

pub(crate) fn req_string(rec: &EntityRecord, idx: usize) -> Result<&str, SchemaError> {
    match attr(rec, idx)? {
        StepValue::String(s) => Ok(s.as_str()),
        _ => Err(invalid_attr(rec, idx, "expected string attribute")),
    }
}

pub(crate) fn opt_string(rec: &EntityRecord, idx: usize) -> Result<Option<&str>, SchemaError> {
    let Some(val) = rec.args.get(idx) else {
        return Ok(None);
    };
    match val {
        StepValue::Null => Ok(None),
        StepValue::String(s) => Ok(Some(s.as_str())),
        _ => Err(invalid_attr(rec, idx, "expected optional string attribute")),
    }
}

pub(crate) fn req_guid(rec: &EntityRecord, idx: usize) -> Result<IfcGuid, SchemaError> {
    let raw = req_string(rec, idx)?;
    IfcGuid::parse(raw)
}

pub(crate) fn req_entity_ref(rec: &EntityRecord, idx: usize) -> Result<u64, SchemaError> {
    match attr(rec, idx)? {
        StepValue::EntityRef(id) => Ok(*id),
        _ => Err(invalid_attr(rec, idx, "expected entity reference '#id'")),
    }
}

pub(crate) fn opt_entity_ref(rec: &EntityRecord, idx: usize) -> Result<Option<u64>, SchemaError> {
    let Some(val) = rec.args.get(idx) else {
        return Ok(None);
    };
    match val {
        StepValue::Null => Ok(None),
        StepValue::EntityRef(id) => Ok(Some(*id)),
        _ => Err(invalid_attr(
            rec,
            idx,
            "expected optional entity reference '#id'",
        )),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct EntityRefList<'a>(&'a [StepValue]);

impl EntityRefList<'_> {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn to_vec(self) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.0.len());
        out.extend(self);
        out
    }
}

impl<'a> IntoIterator for EntityRefList<'a> {
    type Item = u64;
    type IntoIter =
        std::iter::FilterMap<std::slice::Iter<'a, StepValue>, fn(&'a StepValue) -> Option<u64>>;

    fn into_iter(self) -> Self::IntoIter {
        fn extract(val: &StepValue) -> Option<u64> {
            match val {
                StepValue::EntityRef(id) => Some(*id),
                _ => None,
            }
        }
        self.0.iter().filter_map(extract)
    }
}

pub(crate) fn req_entity_ref_slice(
    rec: &EntityRecord,
    idx: usize,
) -> Result<EntityRefList<'_>, SchemaError> {
    let StepValue::List(items) = attr(rec, idx)? else {
        return Err(invalid_attr(rec, idx, "expected list of entity references"));
    };
    for item in items {
        if !matches!(item, StepValue::EntityRef(_)) {
            return Err(invalid_attr(
                rec,
                idx,
                "expected entity reference inside list",
            ));
        }
    }
    Ok(EntityRefList(items))
}

pub(crate) fn opt_entity_ref_list(rec: &EntityRecord, idx: usize) -> Result<Vec<u64>, SchemaError> {
    let Some(val) = rec.args.get(idx) else {
        return Ok(Vec::new());
    };
    match val {
        StepValue::Null => Ok(Vec::new()),
        StepValue::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let StepValue::EntityRef(id) = item else {
                    return Err(invalid_attr(
                        rec,
                        idx,
                        "expected entity reference inside list",
                    ));
                };
                out.push(*id);
            }
            Ok(out)
        }
        _ => Err(invalid_attr(
            rec,
            idx,
            "expected optional list of entity references",
        )),
    }
}

pub(crate) fn collect_slots_of_type(index: &EntityIndex, type_name: &str) -> Vec<u32> {
    let Some(target_tid) = index.types.id_of(type_name) else {
        return Vec::new();
    };
    let mut slots = Vec::new();
    for (slot, &tid) in index.type_ids().iter().enumerate() {
        if tid == target_tid {
            slots.push(slot as u32);
        }
    }
    slots
}

pub(crate) fn req_enum(rec: &EntityRecord, idx: usize) -> Result<&str, SchemaError> {
    match attr(rec, idx)? {
        StepValue::Enum(name) => Ok(name.as_str()),
        _ => Err(invalid_attr(rec, idx, "expected enumeration literal")),
    }
}

pub(crate) fn opt_enum(rec: &EntityRecord, idx: usize) -> Result<Option<&str>, SchemaError> {
    let Some(val) = rec.args.get(idx) else {
        return Ok(None);
    };
    match val {
        StepValue::Null => Ok(None),
        StepValue::Enum(name) => Ok(Some(name.as_str())),
        _ => Err(invalid_attr(
            rec,
            idx,
            "expected optional enumeration literal",
        )),
    }
}

pub(crate) fn opt_enum_or_str(rec: &EntityRecord, idx: usize) -> Result<Option<&str>, SchemaError> {
    let Some(val) = rec.args.get(idx) else {
        return Ok(None);
    };
    match val {
        StepValue::Null | StepValue::Derived => Ok(None),
        StepValue::Enum(s) | StepValue::String(s) => Ok(Some(s.as_str())),
        _ => Err(invalid_attr(
            rec,
            idx,
            "expected optional enumeration or string literal",
        )),
    }
}

pub(crate) fn req_real(rec: &EntityRecord, idx: usize) -> Result<f64, SchemaError> {
    let val = attr(rec, idx)?;
    value_as_real(val, rec.id, &rec.type_name, idx)
}

pub(crate) fn opt_real(rec: &EntityRecord, idx: usize) -> Result<Option<f64>, SchemaError> {
    let Some(val) = rec.args.get(idx) else {
        return Ok(None);
    };
    if matches!(val, StepValue::Null) {
        return Ok(None);
    }
    value_as_real(val, rec.id, &rec.type_name, idx).map(Some)
}

pub(crate) fn req_list(rec: &EntityRecord, idx: usize) -> Result<&[StepValue], SchemaError> {
    match attr(rec, idx)? {
        StepValue::List(items) => Ok(items.as_slice()),
        _ => Err(invalid_attr(rec, idx, "expected list attribute")),
    }
}

pub(crate) fn value_as_real(
    val: &StepValue,
    entity_id: u64,
    entity_type: &str,
    attr_index: usize,
) -> Result<f64, SchemaError> {
    let mut cur = val;
    for _ in 0..4 {
        match cur {
            StepValue::Real(v) => {
                if !v.is_finite() {
                    return Err(SchemaError::InvalidAttribute {
                        entity_id,
                        entity_type: entity_type.to_owned(),
                        attr_index,
                        detail: "real value must be finite",
                    });
                }
                return Ok(*v);
            }
            StepValue::Integer(n) => return Ok(*n as f64),
            StepValue::Typed { value, .. } => cur = value,
            _ => break,
        }
    }
    Err(SchemaError::InvalidAttribute {
        entity_id,
        entity_type: entity_type.to_owned(),
        attr_index,
        detail: "expected numeric value",
    })
}

pub(crate) fn check_u32_limit(val: usize, kind: &'static str) -> Result<u32, SchemaError> {
    u32::try_from(val).map_err(|_| SchemaError::LimitExceeded {
        kind,
        actual: val as u64,
        limit: u64::from(u32::MAX),
    })
}
