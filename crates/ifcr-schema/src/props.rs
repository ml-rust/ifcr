use std::collections::{HashMap, hash_map::Entry};
use std::io::{Read, Seek};

use ifcr_step::{EntityIndex, EntityRecord, InverseGraph, ScanLimits, StepValue};

use crate::error::SchemaError;
use crate::guid::IfcGuid;
use crate::step_access::{
    EntityReader, attr, check_ref_exists, opt_entity_ref, opt_string, req_entity_ref_slice,
    req_guid, req_real, req_string,
};

/// Scalar value decoded from an IFC `IfcValue` select parameter.
#[derive(Debug, Clone, PartialEq)]
pub enum PropertyScalar {
    /// Boolean value (`IFCBOOLEAN`, `.T.` / `.F.`).
    Bool(bool),
    /// Tri-state logical value (`IFCLOGICAL`, `.T.` / `.F.` / `.U.`).
    Logical(Option<bool>),
    /// Signed 64-bit integer value (`IFCINTEGER` or integer `IFCCOUNTMEASURE`).
    Integer(i64),
    /// Double-precision floating-point value (`IFCREAL` or `*MEASURE`).
    Real(f64),
    /// String value (`IFCLABEL`, `IFCTEXT`, `IFCIDENTIFIER`).
    String(String),
}

/// Typed value payload of an `IfcSimpleProperty`.
#[derive(Debug, Clone, PartialEq)]
pub enum PropertyValue {
    /// `IfcPropertySingleValue`: optional nominal scalar value.
    Single(Option<PropertyScalar>),
    /// `IfcPropertyEnumeratedValue`: selected enumeration values and optional enumeration name.
    Enumerated {
        /// Selected values for this property.
        values: Vec<PropertyScalar>,
        /// Optional `Name` of the referenced `IfcPropertyEnumeration`.
        enumeration_name: Option<String>,
    },
    /// `IfcPropertyBoundedValue`: optional upper bound, lower bound, and set point.
    Bounded {
        /// Optional upper bound (`UpperBoundValue`).
        upper: Option<PropertyScalar>,
        /// Optional lower bound (`LowerBoundValue`).
        lower: Option<PropertyScalar>,
        /// Optional target set point (`SetPointValue`).
        set_point: Option<PropertyScalar>,
    },
    /// `IfcPropertyListValue`: ordered list of scalar values.
    List(Vec<PropertyScalar>),
}

/// Single named property inside a [`PropertySet`].
#[derive(Debug, Clone, PartialEq)]
pub struct PropertyEntry {
    /// Property identifier (`IfcProperty.Name`).
    pub name: String,
    /// Optional human-readable description (`IfcProperty.Description`).
    pub description: Option<String>,
    /// Typed property value (`Single`, `Enumerated`, `Bounded`, or `List`).
    pub value: PropertyValue,
}

/// Parsed `IfcPropertySet` attached to an IFC object.
#[derive(Debug, Clone, PartialEq)]
pub struct PropertySet {
    /// STEP `#id` of the `IfcPropertySet`.
    pub entity_id: u64,
    /// Decoded `GlobalId` of the property set.
    pub guid: IfcGuid,
    /// Optional property set name (for example, `"Pset_WallCommon"`).
    pub name: Option<String>,
    /// Properties contained in this set in declaration order.
    pub properties: Vec<PropertyEntry>,
}

/// Classification of an `IfcPhysicalSimpleQuantity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantityKind {
    /// `IfcQuantityLength`.
    Length,
    /// `IfcQuantityArea`.
    Area,
    /// `IfcQuantityVolume`.
    Volume,
    /// `IfcQuantityWeight`.
    Weight,
    /// `IfcQuantityCount`.
    Count,
}

/// Single named simple physical quantity inside an [`ElementQuantity`].
#[derive(Debug, Clone, PartialEq)]
pub struct QuantityEntry {
    /// Quantity name (`IfcPhysicalQuantity.Name`).
    pub name: String,
    /// Optional description (`IfcPhysicalQuantity.Description`).
    pub description: Option<String>,
    /// Quantity category (`Length`, `Area`, `Volume`, `Weight`, or `Count`).
    pub kind: QuantityKind,
    /// Numeric value in model units.
    pub value: f64,
    /// Optional IFC4 calculation formula expression.
    pub formula: Option<String>,
}

/// Parsed `IfcElementQuantity` set attached to an IFC object.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementQuantity {
    /// STEP `#id` of the `IfcElementQuantity`.
    pub entity_id: u64,
    /// Decoded `GlobalId` of the quantity set.
    pub guid: IfcGuid,
    /// Optional quantity set name (for example, `"Qto_WallBaseQuantities"`).
    pub name: Option<String>,
    /// Optional method of measurement string.
    pub method_of_measurement: Option<String>,
    /// Simple quantities contained in this set in declaration order.
    pub quantities: Vec<QuantityEntry>,
}

/// Property sets and quantity sets linked to a single IFC object via
/// `IfcRelDefinesByProperties`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ElementProperties {
    /// STEP `#id` of the queried element.
    pub element_id: u64,
    /// Attached `IfcPropertySet` definitions.
    pub property_sets: Vec<PropertySet>,
    /// Attached `IfcElementQuantity` definitions.
    pub quantities: Vec<ElementQuantity>,
}

#[derive(Debug, Clone)]
struct CachedRelDefines {
    sorted_related_objects: Vec<u64>,
    definition_ids: Vec<u64>,
}

#[derive(Debug, Clone)]
enum CachedPsetDef {
    PropertySet(PropertySet),
    ElementQuantity(ElementQuantity),
    Ignored,
}

/// Shared cache of parsed `IfcRelDefinesByProperties`, `IfcPropertySet`, and
/// `IfcElementQuantity` records for fast batch extraction across elements sharing definitions.
#[derive(Debug, Clone, Default)]
pub struct PropertyCache {
    rels: HashMap<u64, CachedRelDefines>,
    defs: HashMap<u64, CachedPsetDef>,
}

impl PropertyCache {
    /// Creates an empty [`PropertyCache`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of cached property set / quantity definitions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.defs.len()
    }

    /// Returns `true` when no property set or quantity definitions are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.defs.is_empty()
    }

    /// Clears all cached relation and definition entries.
    pub fn clear(&mut self) {
        self.rels.clear();
        self.defs.clear();
    }
}

/// Extracts all property sets and element quantities for `element_id` from an in-memory STEP
/// slice using `inverse` (`InverseGraph`).
pub fn extract_element_properties_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    inverse: &InverseGraph,
    element_id: u64,
    limits: &ScanLimits,
) -> Result<ElementProperties, SchemaError> {
    let mut cache = PropertyCache::new();
    extract_element_properties_cached_bytes(bytes, index, inverse, element_id, limits, &mut cache)
}

/// Extracts all property sets and element quantities for `element_id` from a seekable STEP
/// reader using `inverse` (`InverseGraph`).
pub fn extract_element_properties_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    inverse: &InverseGraph,
    element_id: u64,
    limits: &ScanLimits,
) -> Result<ElementProperties, SchemaError> {
    let mut cache = PropertyCache::new();
    extract_element_properties_cached_reader(reader, index, inverse, element_id, limits, &mut cache)
}

/// Extracts property sets and element quantities for `element_id` from an in-memory STEP slice,
/// reusing parsed definitions in `cache`.
pub fn extract_element_properties_cached_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    inverse: &InverseGraph,
    element_id: u64,
    limits: &ScanLimits,
    cache: &mut PropertyCache,
) -> Result<ElementProperties, SchemaError> {
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    extract_one_impl(&mut reader, inverse, element_id, cache)
}

/// Extracts property sets and element quantities for `element_id` from a seekable STEP reader,
/// reusing parsed definitions in `cache`.
pub fn extract_element_properties_cached_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    inverse: &InverseGraph,
    element_id: u64,
    limits: &ScanLimits,
    cache: &mut PropertyCache,
) -> Result<ElementProperties, SchemaError> {
    let mut ent_reader = EntityReader::from_reader(reader, index, limits);
    extract_one_impl(&mut ent_reader, inverse, element_id, cache)
}

/// Batch-extracts properties for all `element_ids` from an in-memory STEP slice using a single
/// shared [`PropertyCache`].
pub fn extract_elements_properties_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    inverse: &InverseGraph,
    element_ids: &[u64],
    limits: &ScanLimits,
) -> Result<Vec<ElementProperties>, SchemaError> {
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    extract_batch_impl(&mut reader, inverse, element_ids)
}

/// Batch-extracts properties for all `element_ids` from a seekable STEP reader using a single
/// shared [`PropertyCache`].
pub fn extract_elements_properties_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    inverse: &InverseGraph,
    element_ids: &[u64],
    limits: &ScanLimits,
) -> Result<Vec<ElementProperties>, SchemaError> {
    let mut ent_reader = EntityReader::from_reader(reader, index, limits);
    extract_batch_impl(&mut ent_reader, inverse, element_ids)
}

fn extract_batch_impl<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    inverse: &InverseGraph,
    element_ids: &[u64],
) -> Result<Vec<ElementProperties>, SchemaError> {
    let mut cache = PropertyCache::new();
    let mut out = Vec::with_capacity(element_ids.len());
    for &element_id in element_ids {
        out.push(extract_one_impl(reader, inverse, element_id, &mut cache)?);
    }
    Ok(out)
}

fn extract_one_impl<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    inverse: &InverseGraph,
    element_id: u64,
    cache: &mut PropertyCache,
) -> Result<ElementProperties, SchemaError> {
    let index = reader.index;
    let Ok(elem_slot) = index.ids().binary_search(&element_id) else {
        return Err(SchemaError::DanglingRef {
            source_id: 0,
            target_id: element_id,
        });
    };

    let mut out = ElementProperties {
        element_id,
        property_sets: Vec::new(),
        quantities: Vec::new(),
    };

    let Some(rel_tid) = index.types.id_of("IFCRELDEFINESBYPROPERTIES") else {
        return Ok(out);
    };

    for &ref_slot in inverse.referrers(elem_slot) {
        let Some(span) = index.at(ref_slot as usize) else {
            continue;
        };
        if span.type_id != rel_tid {
            continue;
        }

        let cached_rel = match cache.rels.entry(span.id) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let rel_rec = reader.read_simple_span(span)?;
                let parsed_rel = parse_rel_defines_by_properties(index, &rel_rec)?;
                entry.insert(parsed_rel)
            }
        };
        if cached_rel
            .sorted_related_objects
            .binary_search(&element_id)
            .is_err()
        {
            continue;
        }

        push_pset_definitions(
            reader,
            span.id,
            &cached_rel.definition_ids,
            &mut cache.defs,
            &mut out,
        )?;
    }

    Ok(out)
}

pub(crate) fn extract_pset_definitions_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    source_id: u64,
    definition_ids: &[u64],
    limits: &ScanLimits,
    cache: &mut PropertyCache,
) -> Result<ElementProperties, SchemaError> {
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    let mut out = ElementProperties {
        element_id: source_id,
        property_sets: Vec::new(),
        quantities: Vec::new(),
    };
    push_pset_definitions(
        &mut reader,
        source_id,
        definition_ids,
        &mut cache.defs,
        &mut out,
    )?;
    Ok(out)
}

fn push_pset_definitions<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    definition_ids: &[u64],
    defs: &mut HashMap<u64, CachedPsetDef>,
    out: &mut ElementProperties,
) -> Result<(), SchemaError> {
    for &def_id in definition_ids {
        let cached_def = match defs.entry(def_id) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let def_rec = reader.read_simple(source_id, def_id)?;
                let parsed_def = parse_pset_definition(reader, &def_rec)?;
                entry.insert(parsed_def)
            }
        };
        match cached_def {
            CachedPsetDef::PropertySet(pset) => out.property_sets.push(pset.clone()),
            CachedPsetDef::ElementQuantity(qto) => out.quantities.push(qto.clone()),
            CachedPsetDef::Ignored => {}
        }
    }
    Ok(())
}

fn parse_rel_defines_by_properties(
    index: &EntityIndex,
    rec: &EntityRecord,
) -> Result<CachedRelDefines, SchemaError> {
    let mut related_objects = req_entity_ref_slice(rec, 4)?.to_vec();
    for &id in &related_objects {
        check_ref_exists(index, rec.id, id)?;
    }
    related_objects.sort_unstable();
    related_objects.dedup();

    let def_attr = attr(rec, 5)?;
    let definition_ids = extract_property_definition_select(def_attr, rec)?;
    for &def_id in &definition_ids {
        check_ref_exists(index, rec.id, def_id)?;
    }

    Ok(CachedRelDefines {
        sorted_related_objects: related_objects,
        definition_ids,
    })
}

fn extract_property_definition_select(
    val: &StepValue,
    rec: &EntityRecord,
) -> Result<Vec<u64>, SchemaError> {
    match val {
        StepValue::EntityRef(id) => Ok(vec![*id]),
        StepValue::List(items) => collect_ref_list(items, rec, 5),
        StepValue::Typed { type_name, value } => {
            if type_name != "IFCPROPERTYSETDEFINITIONSET" {
                return Err(SchemaError::InvalidAttribute {
                    entity_id: rec.id,
                    entity_type: rec.type_name.clone(),
                    attr_index: 5,
                    detail: "expected IfcPropertySetDefinitionSelect reference or list",
                });
            }
            match &**value {
                StepValue::List(items) => collect_ref_list(items, rec, 5),
                StepValue::EntityRef(id) => Ok(vec![*id]),
                _ => Err(SchemaError::InvalidAttribute {
                    entity_id: rec.id,
                    entity_type: rec.type_name.clone(),
                    attr_index: 5,
                    detail: "invalid IfcPropertySetDefinitionSet payload",
                }),
            }
        }
        _ => Err(SchemaError::InvalidAttribute {
            entity_id: rec.id,
            entity_type: rec.type_name.clone(),
            attr_index: 5,
            detail: "expected IfcPropertySetDefinitionSelect reference or list",
        }),
    }
}

fn collect_ref_list(
    items: &[StepValue],
    rec: &EntityRecord,
    attr_index: usize,
) -> Result<Vec<u64>, SchemaError> {
    let mut ids = Vec::with_capacity(items.len());
    for item in items {
        let StepValue::EntityRef(id) = item else {
            return Err(SchemaError::InvalidAttribute {
                entity_id: rec.id,
                entity_type: rec.type_name.clone(),
                attr_index,
                detail: "expected entity reference in property definition set",
            });
        };
        ids.push(*id);
    }
    Ok(ids)
}

fn parse_pset_definition<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
) -> Result<CachedPsetDef, SchemaError> {
    match rec.type_name.as_str() {
        "IFCPROPERTYSET" => {
            let guid = req_guid(rec, 0)?;
            let name = opt_string(rec, 2)?.map(str::to_owned);
            let prop_ids = req_entity_ref_slice(rec, 4)?;
            let mut properties = Vec::with_capacity(prop_ids.len());
            for prop_id in prop_ids {
                let prop_rec = reader.read_simple(rec.id, prop_id)?;
                if let Some(entry) = parse_property_entry(reader, &prop_rec)? {
                    properties.push(entry);
                }
            }
            Ok(CachedPsetDef::PropertySet(PropertySet {
                entity_id: rec.id,
                guid,
                name,
                properties,
            }))
        }
        "IFCELEMENTQUANTITY" => {
            let guid = req_guid(rec, 0)?;
            let name = opt_string(rec, 2)?.map(str::to_owned);
            let method_of_measurement = opt_string(rec, 4)?.map(str::to_owned);
            let qty_ids = req_entity_ref_slice(rec, 5)?;
            let mut quantities = Vec::with_capacity(qty_ids.len());
            for qty_id in qty_ids {
                let qty_rec = reader.read_simple(rec.id, qty_id)?;
                if let Some(entry) = parse_quantity_entry(&qty_rec)? {
                    quantities.push(entry);
                }
            }
            Ok(CachedPsetDef::ElementQuantity(ElementQuantity {
                entity_id: rec.id,
                guid,
                name,
                method_of_measurement,
                quantities,
            }))
        }
        _ => Ok(CachedPsetDef::Ignored),
    }
}

fn parse_property_entry<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
) -> Result<Option<PropertyEntry>, SchemaError> {
    let name = req_string(rec, 0)?.to_owned();
    let description = opt_string(rec, 1)?.map(str::to_owned);

    let value = match rec.type_name.as_str() {
        "IFCPROPERTYSINGLEVALUE" => {
            let nominal = parse_opt_ifc_value(rec, 2)?;
            PropertyValue::Single(nominal)
        }
        "IFCPROPERTYENUMERATEDVALUE" => {
            let values = parse_opt_ifc_value_list(rec, 2)?;
            let enumeration_name = if let Some(enum_id) = opt_entity_ref(rec, 3)? {
                let enum_rec = reader.read_simple(rec.id, enum_id)?;
                if enum_rec.type_name != "IFCPROPERTYENUMERATION" {
                    return Err(SchemaError::InvalidAttribute {
                        entity_id: enum_rec.id,
                        entity_type: enum_rec.type_name,
                        attr_index: 0,
                        detail: "expected IfcPropertyEnumeration",
                    });
                }
                Some(req_string(&enum_rec, 0)?.to_owned())
            } else {
                None
            };
            PropertyValue::Enumerated {
                values,
                enumeration_name,
            }
        }
        "IFCPROPERTYBOUNDEDVALUE" => {
            let upper = parse_opt_ifc_value(rec, 2)?;
            let lower = parse_opt_ifc_value(rec, 3)?;
            let set_point = parse_opt_ifc_value(rec, 5)?;
            PropertyValue::Bounded {
                upper,
                lower,
                set_point,
            }
        }
        "IFCPROPERTYLISTVALUE" => {
            let values = parse_opt_ifc_value_list(rec, 2)?;
            PropertyValue::List(values)
        }
        "IFCCOMPLEXPROPERTY" | "IFCPROPERTYTABLEVALUE" | "IFCPROPERTYREFERENCEVALUE" => {
            return Ok(None);
        }
        _ => {
            return Err(SchemaError::InvalidAttribute {
                entity_id: rec.id,
                entity_type: rec.type_name.clone(),
                attr_index: 0,
                detail: "unexpected entity type in IfcPropertySet.HasProperties",
            });
        }
    };

    Ok(Some(PropertyEntry {
        name,
        description,
        value,
    }))
}

fn parse_quantity_entry(rec: &EntityRecord) -> Result<Option<QuantityEntry>, SchemaError> {
    let kind = match rec.type_name.as_str() {
        "IFCQUANTITYLENGTH" => QuantityKind::Length,
        "IFCQUANTITYAREA" => QuantityKind::Area,
        "IFCQUANTITYVOLUME" => QuantityKind::Volume,
        "IFCQUANTITYWEIGHT" => QuantityKind::Weight,
        "IFCQUANTITYCOUNT" => QuantityKind::Count,
        "IFCQUANTITYTIME" | "IFCPHYSICALCOMPLEXQUANTITY" => return Ok(None),
        _ => {
            return Err(SchemaError::InvalidAttribute {
                entity_id: rec.id,
                entity_type: rec.type_name.clone(),
                attr_index: 0,
                detail: "unexpected entity type in IfcElementQuantity.Quantities",
            });
        }
    };

    let name = req_string(rec, 0)?.to_owned();
    let description = opt_string(rec, 1)?.map(str::to_owned);
    let value = req_real(rec, 3)?;
    let formula = opt_string(rec, 4)?.map(str::to_owned);

    Ok(Some(QuantityEntry {
        name,
        description,
        kind,
        value,
        formula,
    }))
}

fn parse_opt_ifc_value(
    rec: &EntityRecord,
    idx: usize,
) -> Result<Option<PropertyScalar>, SchemaError> {
    let Some(val) = rec.args.get(idx) else {
        return Ok(None);
    };
    if matches!(val, StepValue::Null) {
        return Ok(None);
    }
    decode_ifc_value(val, rec.id, &rec.type_name, idx, 0).map(Some)
}

fn parse_opt_ifc_value_list(
    rec: &EntityRecord,
    idx: usize,
) -> Result<Vec<PropertyScalar>, SchemaError> {
    let Some(val) = rec.args.get(idx) else {
        return Ok(Vec::new());
    };
    match val {
        StepValue::Null => Ok(Vec::new()),
        StepValue::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(decode_ifc_value(item, rec.id, &rec.type_name, idx, 0)?);
            }
            Ok(out)
        }
        _ => Err(SchemaError::InvalidAttribute {
            entity_id: rec.id,
            entity_type: rec.type_name.clone(),
            attr_index: idx,
            detail: "expected list of IfcValue items",
        }),
    }
}

fn decode_ifc_value(
    val: &StepValue,
    entity_id: u64,
    entity_type: &str,
    attr_idx: usize,
    depth: usize,
) -> Result<PropertyScalar, SchemaError> {
    let invalid = |detail| SchemaError::InvalidAttribute {
        entity_id,
        entity_type: entity_type.to_owned(),
        attr_index: attr_idx,
        detail,
    };

    if depth > 4 {
        return Err(invalid("IfcValue typed nesting exceeded limit"));
    }

    match val {
        StepValue::Typed { type_name, value } => match type_name.as_str() {
            "IFCBOOLEAN" => value
                .as_bool()
                .map(PropertyScalar::Bool)
                .ok_or_else(|| invalid("invalid IFCBOOLEAN literal")),
            "IFCLOGICAL" => value
                .as_logical()
                .map(PropertyScalar::Logical)
                .ok_or_else(|| invalid("invalid IFCLOGICAL literal")),
            "IFCINTEGER" => match &**value {
                StepValue::Integer(n) => Ok(PropertyScalar::Integer(*n)),
                _ => Err(invalid("expected integer inside IFCINTEGER")),
            },
            "IFCCOUNTMEASURE" => match &**value {
                StepValue::Integer(n) => Ok(PropertyScalar::Integer(*n)),
                StepValue::Real(v) if v.is_finite() => Ok(PropertyScalar::Real(*v)),
                _ => Err(invalid(
                    "expected finite numeric value inside IFCCOUNTMEASURE",
                )),
            },
            "IFCLABEL" | "IFCTEXT" | "IFCIDENTIFIER" | "IFCDESCRIPTIVEMEASURE" => match &**value {
                StepValue::String(s) => Ok(PropertyScalar::String(s.clone())),
                _ => Err(invalid("expected string inside IFC string type")),
            },
            "IFCREAL" => match &**value {
                StepValue::Real(v) if v.is_finite() => Ok(PropertyScalar::Real(*v)),
                StepValue::Integer(n) => Ok(PropertyScalar::Real(*n as f64)),
                _ => Err(invalid("expected finite number inside IFCREAL")),
            },
            _ if type_name.ends_with("MEASURE") => match &**value {
                StepValue::Real(v) if v.is_finite() => Ok(PropertyScalar::Real(*v)),
                StepValue::Integer(n) => Ok(PropertyScalar::Real(*n as f64)),
                _ => decode_ifc_value(value, entity_id, entity_type, attr_idx, depth + 1),
            },
            _ => decode_ifc_value(value, entity_id, entity_type, attr_idx, depth + 1),
        },
        StepValue::String(s) => Ok(PropertyScalar::String(s.clone())),
        StepValue::Integer(n) => Ok(PropertyScalar::Integer(*n)),
        StepValue::Real(v) if v.is_finite() => Ok(PropertyScalar::Real(*v)),
        StepValue::Enum(name) => {
            if let Some(b) = val.as_bool() {
                Ok(PropertyScalar::Bool(b))
            } else if let Some(l) = val.as_logical() {
                Ok(PropertyScalar::Logical(l))
            } else {
                Ok(PropertyScalar::String(name.clone()))
            }
        }
        _ => Err(invalid("unsupported IfcValue representation")),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use ifcr_step::{ScanLimits, build_inverse_graph, index_bytes};

    use super::{
        PropertyCache, PropertyScalar, PropertyValue, QuantityKind,
        extract_element_properties_bytes, extract_element_properties_cached_bytes,
        extract_element_properties_reader, extract_elements_properties_bytes,
        extract_elements_properties_reader,
    };

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('p.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
             FILE_SCHEMA(('IFC4'));\n\
             ENDSEC;\n\
             DATA;\n\
             {data}\
             ENDSEC;\n\
             END-ISO-10303-21;\n"
        )
        .into_bytes()
    }

    #[test]
    fn extracts_all_property_and_quantity_kinds_with_shared_cache_and_reader_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        let step = wrap_step(concat!(
            "#1 = IFCWALL('0000000000000000000001', $, 'W1', $, $, $, $);\n",
            "#2 = IFCWALL('0000000000000000000002', $, 'W2', $, $, $, $);\n",
            "#3 = IFCWALL('0000000000000000000003', $, 'W3', $, $, $, $);\n",
            "#10 = IFCPROPERTYSINGLEVALUE('IsExternal', 'Ext flag', IFCBOOLEAN(.T.), $);\n",
            "#11 = IFCPROPERTYENUMERATION('PEnum_Status', (IFCLABEL('NEW'), IFCLABEL('EXISTING')), $);\n",
            "#12 = IFCPROPERTYENUMERATEDVALUE('Status', $, (IFCLABEL('NEW')), #11);\n",
            "#13 = IFCPROPERTYBOUNDEDVALUE('LoadRange', $, IFCREAL(100.0), IFCREAL(10.0), $, IFCREAL(50.0));\n",
            "#14 = IFCPROPERTYLISTVALUE('Layers', $, (IFCLABEL('Brick'), IFCLABEL('Insulation')), $);\n",
            "#15 = IFCPROPERTYSINGLEVALUE('Count', $, IFCINTEGER(3), $);\n",
            "#16 = IFCPROPERTYSINGLEVALUE('FireCheck', $, IFCLOGICAL(.U.), $);\n",
            "#20 = IFCPROPERTYSET('0000000000000000000020', $, 'Pset_WallCommon', $, (#10, #12, #13, #14, #15, #16));\n",
            "#30 = IFCQUANTITYLENGTH('Length', $, $, 4500.0, $);\n",
            "#31 = IFCQUANTITYAREA('NetSideArea', $, $, 12.5, 'L*H');\n",
            "#32 = IFCQUANTITYVOLUME('NetVolume', $, $, 2.5, $);\n",
            "#33 = IFCQUANTITYWEIGHT('GrossWeight', $, $, 3100.0, $);\n",
            "#34 = IFCQUANTITYCOUNT('LayerCount', $, $, 2, $);\n",
            "#35 = IFCELEMENTQUANTITY('0000000000000000000035', $, 'Qto_WallBaseQuantities', $, 'BaseQuantities', (#30, #31, #32, #33, #34));\n",
            "#40 = IFCRELDEFINESBYPROPERTIES('0000000000000000000040', $, $, $, (#1, #2), #20);\n",
            "#41 = IFCRELDEFINESBYPROPERTIES('0000000000000000000041', $, $, $, (#1, #2), #35);\n",
        ));

        let limits = ScanLimits::default();
        let index = index_bytes(&step, &limits)?;
        let inverse = build_inverse_graph(&step, &index, &limits)?;

        let p1_bytes = extract_element_properties_bytes(&step, &index, &inverse, 1, &limits)?;
        let p1_reader = extract_element_properties_reader(
            &mut Cursor::new(&step),
            &index,
            &inverse,
            1,
            &limits,
        )?;
        assert_eq!(p1_bytes, p1_reader);
        assert_eq!(p1_bytes.element_id, 1);
        assert_eq!(p1_bytes.property_sets.len(), 1);
        assert_eq!(p1_bytes.quantities.len(), 1);

        let pset = &p1_bytes.property_sets[0];
        assert_eq!(pset.name.as_deref(), Some("Pset_WallCommon"));
        assert_eq!(pset.properties.len(), 6);
        assert_eq!(
            pset.properties[0].value,
            PropertyValue::Single(Some(PropertyScalar::Bool(true)))
        );
        assert_eq!(
            pset.properties[1].value,
            PropertyValue::Enumerated {
                values: vec![PropertyScalar::String("NEW".to_owned())],
                enumeration_name: Some("PEnum_Status".to_owned()),
            }
        );
        assert_eq!(
            pset.properties[2].value,
            PropertyValue::Bounded {
                upper: Some(PropertyScalar::Real(100.0)),
                lower: Some(PropertyScalar::Real(10.0)),
                set_point: Some(PropertyScalar::Real(50.0)),
            }
        );
        assert_eq!(
            pset.properties[3].value,
            PropertyValue::List(vec![
                PropertyScalar::String("Brick".to_owned()),
                PropertyScalar::String("Insulation".to_owned()),
            ])
        );
        assert_eq!(
            pset.properties[4].value,
            PropertyValue::Single(Some(PropertyScalar::Integer(3)))
        );
        assert_eq!(
            pset.properties[5].value,
            PropertyValue::Single(Some(PropertyScalar::Logical(None)))
        );

        let qto = &p1_bytes.quantities[0];
        assert_eq!(qto.name.as_deref(), Some("Qto_WallBaseQuantities"));
        assert_eq!(qto.method_of_measurement.as_deref(), Some("BaseQuantities"));
        assert_eq!(qto.quantities.len(), 5);
        assert_eq!(qto.quantities[0].kind, QuantityKind::Length);
        assert!((qto.quantities[0].value - 4500.0).abs() < 1e-12);
        assert_eq!(qto.quantities[1].kind, QuantityKind::Area);
        assert_eq!(qto.quantities[1].formula.as_deref(), Some("L*H"));
        assert_eq!(qto.quantities[2].kind, QuantityKind::Volume);
        assert_eq!(qto.quantities[3].kind, QuantityKind::Weight);
        assert_eq!(qto.quantities[4].kind, QuantityKind::Count);
        assert!((qto.quantities[4].value - 2.0).abs() < 1e-12);

        // Batch extraction sharing parsed pset cache across #1, #2, and empty #3.
        let batch_b =
            extract_elements_properties_bytes(&step, &index, &inverse, &[1, 2, 3], &limits)?;
        let batch_r = extract_elements_properties_reader(
            &mut Cursor::new(&step),
            &index,
            &inverse,
            &[1, 2, 3],
            &limits,
        )?;
        assert_eq!(batch_b, batch_r);
        assert_eq!(batch_b[0].property_sets, batch_b[1].property_sets);
        assert_eq!(batch_b[0].quantities, batch_b[1].quantities);
        assert!(batch_b[2].property_sets.is_empty());
        assert!(batch_b[2].quantities.is_empty());

        // Explicit cache reuse checks cache population.
        let mut cache = PropertyCache::new();
        assert!(cache.is_empty());
        let _ = extract_element_properties_cached_bytes(
            &step, &index, &inverse, 1, &limits, &mut cache,
        )?;
        assert_eq!(cache.len(), 2);
        let c2 = extract_element_properties_cached_bytes(
            &step, &index, &inverse, 2, &limits, &mut cache,
        )?;
        assert_eq!(c2.property_sets, p1_bytes.property_sets);
        cache.clear();
        assert!(cache.is_empty());
        Ok(())
    }
}
