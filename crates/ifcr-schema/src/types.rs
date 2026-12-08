use std::collections::{HashMap, hash_map::Entry};
use std::io::{Read, Seek};

use ifcr_step::{EntityIndex, EntityRecord, InverseGraph, ScanLimits, build_inverse_graph};

use crate::error::SchemaError;
use crate::props::{
    ElementProperties, PropertyCache, extract_element_properties_cached_bytes,
    extract_pset_definitions_bytes,
};
use crate::step_access::{
    EntityReader, check_ref_exists, collect_slots_of_type, opt_entity_ref_list, opt_enum_or_str,
    opt_string, req_entity_ref, req_entity_ref_slice, span_at,
};

/// Decoded IFC type object metadata (`IfcTypeObject` / `IfcTypeProduct` / `IfcElementType`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeObjectInfo {
    /// STEP `#id` of the type object entity.
    pub type_id: u64,
    /// Uppercase STEP entity type name (for example, `"IFCWALLTYPE"`).
    pub entity_type: String,
    /// Optional `Name` attribute (index 2).
    pub name: Option<String>,
    /// Optional `PredefinedType` enumeration or string value.
    pub predefined_type: Option<String>,
    /// Optional `ElementType` string attribute (index 8 on `IfcElementType`).
    pub element_type: Option<String>,
    /// STEP `#id` list of property set definitions (`HasPropertySets`, index 5).
    pub property_set_ids: Vec<u64>,
}

/// Extracts `IFCRELDEFINESBYTYPE` relations mapping each element STEP `#id` to its
/// [`TypeObjectInfo`].
pub fn extract_type_relations(
    bytes: &[u8],
    index: &EntityIndex,
) -> Result<HashMap<u64, TypeObjectInfo>, SchemaError> {
    extract_type_relations_with_limits(bytes, index, &ScanLimits::default())
}

/// Extracts `IFCRELDEFINESBYTYPE` relations using explicit [`ScanLimits`].
pub fn extract_type_relations_with_limits(
    bytes: &[u8],
    index: &EntityIndex,
    limits: &ScanLimits,
) -> Result<HashMap<u64, TypeObjectInfo>, SchemaError> {
    let rel_slots = collect_slots_of_type(index, "IFCRELDEFINESBYTYPE");
    if rel_slots.is_empty() {
        return Ok(HashMap::new());
    }

    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    let mut type_cache: HashMap<u64, TypeObjectInfo> = HashMap::new();
    let mut result: HashMap<u64, TypeObjectInfo> = HashMap::new();

    for slot in rel_slots {
        let span = span_at(index, slot)?;
        let rel_rec = reader.read_simple_span(span)?;
        let related_ids = req_entity_ref_slice(&rel_rec, 4)?;
        let relating_type_id = req_entity_ref(&rel_rec, 5)?;
        check_ref_exists(index, rel_rec.id, relating_type_id)?;

        let type_info: &TypeObjectInfo = match type_cache.entry(relating_type_id) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let type_rec = reader.read_simple(rel_rec.id, relating_type_id)?;
                let parsed = parse_type_object_record(index, &type_rec)?;
                entry.insert(parsed)
            }
        };

        for elem_id in related_ids {
            check_ref_exists(index, rel_rec.id, elem_id)?;
            result.insert(elem_id, type_info.clone());
        }
    }

    Ok(result)
}

/// Extracts element properties for `elem_id` with inherited type-level property sets merged
/// underneath element-level property sets (element properties override type properties by
/// property-set name and property name).
pub fn extract_merged_element_properties(
    bytes: &[u8],
    index: &EntityIndex,
    elem_id: u64,
) -> Result<ElementProperties, SchemaError> {
    extract_merged_element_properties_with_limits(bytes, index, elem_id, &ScanLimits::default())
}

/// Extracts merged type + element properties for `elem_id` using explicit [`ScanLimits`].
pub fn extract_merged_element_properties_with_limits(
    bytes: &[u8],
    index: &EntityIndex,
    elem_id: u64,
    limits: &ScanLimits,
) -> Result<ElementProperties, SchemaError> {
    let inverse = build_inverse_graph(bytes, index, limits)?;
    extract_merged_element_properties_with_inverse(bytes, index, &inverse, elem_id, limits)
}

pub(crate) fn extract_merged_element_properties_with_inverse(
    bytes: &[u8],
    index: &EntityIndex,
    inverse: &InverseGraph,
    elem_id: u64,
    limits: &ScanLimits,
) -> Result<ElementProperties, SchemaError> {
    let mut cache = PropertyCache::new();
    let elem_props = extract_element_properties_cached_bytes(
        bytes, index, inverse, elem_id, limits, &mut cache,
    )?;

    let Some(type_info) = find_type_object_for_element(bytes, index, inverse, elem_id, limits)?
    else {
        return Ok(elem_props);
    };
    if type_info.property_set_ids.is_empty() {
        return Ok(elem_props);
    }

    let type_props = extract_pset_definitions_bytes(
        bytes,
        index,
        type_info.type_id,
        &type_info.property_set_ids,
        limits,
        &mut cache,
    )?;

    Ok(merge_element_properties(elem_id, type_props, elem_props))
}

pub(crate) fn find_type_object_for_element(
    bytes: &[u8],
    index: &EntityIndex,
    inverse: &InverseGraph,
    elem_id: u64,
    limits: &ScanLimits,
) -> Result<Option<TypeObjectInfo>, SchemaError> {
    let Ok(elem_slot) = index.ids().binary_search(&elem_id) else {
        return Err(SchemaError::DanglingRef {
            source_id: 0,
            target_id: elem_id,
        });
    };

    let Some(rel_tid) = index.types.id_of("IFCRELDEFINESBYTYPE") else {
        return Ok(None);
    };

    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    find_type_object_with_reader(&mut reader, inverse, elem_id, elem_slot, rel_tid)
}

pub(crate) fn find_type_object_with_reader<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    inverse: &InverseGraph,
    elem_id: u64,
    elem_slot: usize,
    rel_tid: u32,
) -> Result<Option<TypeObjectInfo>, SchemaError> {
    let index = reader.index;
    for &ref_slot in inverse.referrers(elem_slot) {
        let Some(span) = index.at(ref_slot as usize) else {
            continue;
        };
        if span.type_id != rel_tid {
            continue;
        }
        let rel_rec = reader.read_simple_span(span)?;
        let related = req_entity_ref_slice(&rel_rec, 4)?;
        if !related.into_iter().any(|id| id == elem_id) {
            continue;
        }
        let relating_type_id = req_entity_ref(&rel_rec, 5)?;
        let type_rec = reader.read_simple(rel_rec.id, relating_type_id)?;
        return parse_type_object_record(index, &type_rec).map(Some);
    }
    Ok(None)
}

fn parse_type_object_record(
    index: &EntityIndex,
    rec: &EntityRecord,
) -> Result<TypeObjectInfo, SchemaError> {
    let name = opt_string(rec, 2)?.map(str::to_owned);
    let property_set_ids = opt_entity_ref_list(rec, 5)?;
    for &pset_id in &property_set_ids {
        check_ref_exists(index, rec.id, pset_id)?;
    }

    let has_element_type = !matches!(
        rec.type_name.as_str(),
        "IFCTYPEOBJECT"
            | "IFCTYPEPRODUCT"
            | "IFCDOORSTYLE"
            | "IFCWINDOWSTYLE"
            | "IFCTYPEPROCESS"
            | "IFCTASKTYPE"
            | "IFCPROCEDURETYPE"
            | "IFCEVENTTYPE"
    );
    let element_type = if has_element_type {
        opt_string(rec, 8)?.map(str::to_owned)
    } else {
        None
    };

    let predefined_idx = match rec.type_name.as_str() {
        "IFCFURNITURETYPE" => Some(10),
        "IFCTYPEOBJECT"
        | "IFCTYPEPRODUCT"
        | "IFCELEMENTTYPE"
        | "IFCSPATIALELEMENTTYPE"
        | "IFCDISTRIBUTIONELEMENTTYPE"
        | "IFCDOORSTYLE"
        | "IFCWINDOWSTYLE" => None,
        _ => Some(9),
    };
    let predefined_type = match predefined_idx {
        Some(idx) => opt_enum_or_str(rec, idx)?.map(str::to_owned),
        None => None,
    };

    Ok(TypeObjectInfo {
        type_id: rec.id,
        entity_type: rec.type_name.clone(),
        name,
        predefined_type,
        element_type,
        property_set_ids,
    })
}

fn merge_element_properties(
    elem_id: u64,
    type_props: ElementProperties,
    elem_props: ElementProperties,
) -> ElementProperties {
    let mut property_sets = type_props.property_sets;
    for elem_pset in elem_props.property_sets {
        let matched = elem_pset.name.as_deref().and_then(|ename| {
            property_sets
                .iter_mut()
                .find(|pset| pset.name.as_deref() == Some(ename))
        });
        if let Some(target) = matched {
            target.entity_id = elem_pset.entity_id;
            target.guid = elem_pset.guid;
            for elem_prop in elem_pset.properties {
                if let Some(existing) = target
                    .properties
                    .iter_mut()
                    .find(|prop| prop.name == elem_prop.name)
                {
                    *existing = elem_prop;
                } else {
                    target.properties.push(elem_prop);
                }
            }
        } else {
            property_sets.push(elem_pset);
        }
    }

    let mut quantities = type_props.quantities;
    for elem_qto in elem_props.quantities {
        let matched = elem_qto.name.as_deref().and_then(|ename| {
            quantities
                .iter_mut()
                .find(|qto| qto.name.as_deref() == Some(ename))
        });
        if let Some(target) = matched {
            target.entity_id = elem_qto.entity_id;
            target.guid = elem_qto.guid;
            if elem_qto.method_of_measurement.is_some() {
                target.method_of_measurement = elem_qto.method_of_measurement;
            }
            for elem_qty in elem_qto.quantities {
                if let Some(existing) = target
                    .quantities
                    .iter_mut()
                    .find(|qty| qty.name == elem_qty.name)
                {
                    *existing = elem_qty;
                } else {
                    target.quantities.push(elem_qty);
                }
            }
        } else {
            quantities.push(elem_qto);
        }
    }

    ElementProperties {
        element_id: elem_id,
        property_sets,
        quantities,
    }
}

#[cfg(test)]
mod tests {
    use ifcr_step::{ScanLimits, index_bytes};

    use super::{extract_merged_element_properties, extract_type_relations};
    use crate::props::{PropertyScalar, PropertyValue};

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('t.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
             FILE_SCHEMA(('IFC4X3_ADD2'));\n\
             ENDSEC;\n\
             DATA;\n\
             {data}\
             ENDSEC;\n\
             END-ISO-10303-21;\n"
        )
        .into_bytes()
    }

    #[test]
    fn extracts_type_relations_and_merges_type_and_element_properties()
    -> Result<(), Box<dyn std::error::Error>> {
        let step = wrap_step(concat!(
            "#1 = IFCWALLTYPE('0000000000000000000001', $, 'ExtBrick200', 'Exterior brick', $, (#10, #11), $, 'WT-200', 'Brick', .SOLIDWALL.);\n",
            "#2 = IFCWALL('0000000000000000000002', $, 'Wall-A', $, $, $, $, 'W-A', .NOTDEFINED.);\n",
            "#3 = IFCWALL('0000000000000000000003', $, 'Wall-B', $, $, $, $, 'W-B', .SOLIDWALL.);\n",
            "#4 = IFCWALL('0000000000000000000004', $, 'UntypedWall', $, $, $, $, 'W-U', .POLYGONAL.);\n",
            "#10 = IFCPROPERTYSET('0000000000000000000010', $, 'Pset_WallCommon', $, (#20, #21));\n",
            "#11 = IFCPROPERTYSET('0000000000000000000011', $, 'Pset_ManufacturerTypeInformation', $, (#22));\n",
            "#12 = IFCPROPERTYSET('0000000000000000000012', $, 'Pset_WallCommon', $, (#23, #24));\n",
            "#20 = IFCPROPERTYSINGLEVALUE('IsExternal', $, IFCBOOLEAN(.T.), $);\n",
            "#21 = IFCPROPERTYSINGLEVALUE('FireRating', $, IFCLABEL('REI 60'), $);\n",
            "#22 = IFCPROPERTYSINGLEVALUE('Manufacturer', $, IFCLABEL('AcmeBrick'), $);\n",
            "#23 = IFCPROPERTYSINGLEVALUE('FireRating', $, IFCLABEL('REI 120'), $);\n",
            "#24 = IFCPROPERTYSINGLEVALUE('Reference', $, IFCLABEL('EW-A'), $);\n",
            "#30 = IFCRELDEFINESBYTYPE('0000000000000000000030', $, $, $, (#2, #3), #1);\n",
            "#31 = IFCRELDEFINESBYPROPERTIES('0000000000000000000031', $, $, $, (#2), #12);\n",
        ));

        let limits = ScanLimits::default();
        let index = index_bytes(&step, &limits)?;

        let rels = extract_type_relations(&step, &index)?;
        assert_eq!(rels.len(), 2);
        assert!(!rels.contains_key(&4));

        let t2 = rels.get(&2).ok_or("missing type relation for #2")?;
        assert_eq!(t2.type_id, 1);
        assert_eq!(t2.entity_type, "IFCWALLTYPE");
        assert_eq!(t2.name.as_deref(), Some("ExtBrick200"));
        assert_eq!(t2.element_type.as_deref(), Some("Brick"));
        assert_eq!(t2.predefined_type.as_deref(), Some("SOLIDWALL"));
        assert_eq!(t2.property_set_ids, vec![10, 11]);
        assert_eq!(rels.get(&3), Some(t2));

        // #2 overrides FireRating in Pset_WallCommon, inherits IsExternal + Manufacturer, adds Reference.
        let props2 = extract_merged_element_properties(&step, &index, 2)?;
        assert_eq!(props2.element_id, 2);
        assert_eq!(props2.property_sets.len(), 2);
        let common2 = props2
            .property_sets
            .iter()
            .find(|p| p.name.as_deref() == Some("Pset_WallCommon"))
            .ok_or("missing Pset_WallCommon")?;
        assert_eq!(common2.entity_id, 12);
        assert_eq!(common2.properties.len(), 3);
        assert_eq!(
            common2
                .properties
                .iter()
                .find(|p| p.name == "IsExternal")
                .map(|p| &p.value),
            Some(&PropertyValue::Single(Some(PropertyScalar::Bool(true))))
        );
        assert_eq!(
            common2
                .properties
                .iter()
                .find(|p| p.name == "FireRating")
                .map(|p| &p.value),
            Some(&PropertyValue::Single(Some(PropertyScalar::String(
                "REI 120".to_owned()
            ))))
        );
        assert_eq!(
            common2
                .properties
                .iter()
                .find(|p| p.name == "Reference")
                .map(|p| &p.value),
            Some(&PropertyValue::Single(Some(PropertyScalar::String(
                "EW-A".to_owned()
            ))))
        );

        let mfg2 = props2
            .property_sets
            .iter()
            .find(|p| p.name.as_deref() == Some("Pset_ManufacturerTypeInformation"))
            .ok_or("missing Pset_ManufacturerTypeInformation")?;
        assert_eq!(mfg2.entity_id, 11);
        assert_eq!(mfg2.properties.len(), 1);

        // #3 has no element Psets -> inherits all type Psets unmodified.
        let props3 = extract_merged_element_properties(&step, &index, 3)?;
        assert_eq!(props3.property_sets.len(), 2);
        let common3 = props3
            .property_sets
            .iter()
            .find(|p| p.name.as_deref() == Some("Pset_WallCommon"))
            .ok_or("missing Pset_WallCommon on #3")?;
        assert_eq!(
            common3
                .properties
                .iter()
                .find(|p| p.name == "FireRating")
                .map(|p| &p.value),
            Some(&PropertyValue::Single(Some(PropertyScalar::String(
                "REI 60".to_owned()
            ))))
        );

        // #4 has neither type nor element Psets.
        let props4 = extract_merged_element_properties(&step, &index, 4)?;
        assert!(props4.property_sets.is_empty());
        assert!(props4.quantities.is_empty());

        Ok(())
    }
}
