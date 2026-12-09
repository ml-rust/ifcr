use ifcr_step::{EntityIndex, InverseGraph, ScanLimits, build_inverse_graph};

use crate::error::SchemaError;
use crate::step_access::{
    EntityReader, opt_entity_ref, opt_entity_ref_list, opt_enum_or_str, opt_string,
    req_entity_ref_slice, req_string, span_at,
};
use crate::types::find_type_object_with_reader;
use crate::version::IfcSchemaVersion;

/// Summary metadata extracted for a single IFC element or product.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementMetadata {
    /// STEP `#id` of the queried entity.
    pub entity_id: u64,
    /// Optional `GlobalId` string (`IfcRoot.GlobalId`, index 0).
    pub global_id: Option<String>,
    /// Uppercase STEP entity type name (for example, `"IFCWALL"`).
    pub entity_type: String,
    /// Optional `Name` string (`IfcRoot.Name`, index 2).
    pub name: Option<String>,
    /// Optional `Tag` string on `IfcElement` / `IfcTypeProduct` entities.
    pub tag: Option<String>,
    /// Optional `ObjectType` string (`IfcObject.ObjectType`, index 4).
    pub object_type: Option<String>,
    /// Effective `PredefinedType` (element's own value, or inherited from its type object when
    /// unset or `"NOTDEFINED"`).
    pub predefined_type: Option<String>,
    /// STEP `#id` of the assigned `IfcTypeObject` via `IfcRelDefinesByType`, if any.
    pub type_object_id: Option<u64>,
    /// Names of presentation layers referencing this element, its representations, or its items.
    pub layer_names: Vec<String>,
}

/// Extracts [`ElementMetadata`] for `elem_id` from an in-memory STEP slice and its
/// [`EntityIndex`].
pub fn extract_element_metadata(
    bytes: &[u8],
    index: &EntityIndex,
    elem_id: u64,
) -> Result<ElementMetadata, SchemaError> {
    extract_element_metadata_with_limits(bytes, index, elem_id, &ScanLimits::default())
}

/// Extracts [`ElementMetadata`] for `elem_id` using explicit [`ScanLimits`].
pub fn extract_element_metadata_with_limits(
    bytes: &[u8],
    index: &EntityIndex,
    elem_id: u64,
    limits: &ScanLimits,
) -> Result<ElementMetadata, SchemaError> {
    let inverse = build_inverse_graph(bytes, index, limits)?;
    extract_element_metadata_with_inverse(bytes, index, &inverse, elem_id, limits)
}

pub(crate) fn extract_element_metadata_with_inverse(
    bytes: &[u8],
    index: &EntityIndex,
    inverse: &InverseGraph,
    elem_id: u64,
    limits: &ScanLimits,
) -> Result<ElementMetadata, SchemaError> {
    let Ok(elem_slot) = index.ids().binary_search(&elem_id) else {
        return Err(SchemaError::DanglingRef {
            source_id: 0,
            target_id: elem_id,
        });
    };

    let schema_version = IfcSchemaVersion::from_header(&index.header).ok();
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    let rec = reader.read_simple(0, elem_id)?;
    let entity_type = rec.type_name.clone();

    let is_root = !is_non_root_entity(&entity_type);
    let global_id = if is_root {
        opt_string(&rec, 0)?.map(str::to_owned)
    } else {
        None
    };
    let name = if is_root {
        opt_string(&rec, 2)?.map(str::to_owned)
    } else {
        None
    };

    let is_rel = entity_type.starts_with("IFCREL");
    let is_type = is_type_entity(&entity_type);
    let object_type = if is_root && !is_rel && !is_type {
        opt_string(&rec, 4)?.map(str::to_owned)
    } else {
        None
    };

    let (tag_idx, predefined_idx) = metadata_attr_indices(&entity_type, schema_version);
    let tag = match tag_idx {
        Some(idx) => opt_string(&rec, idx)?.map(str::to_owned),
        None => None,
    };
    let mut predefined_type = match predefined_idx {
        Some(idx) => opt_enum_or_str(&rec, idx)?.map(str::to_owned),
        None => None,
    };

    let type_info = if let Some(rel_tid) = index.types.id_of("IFCRELDEFINESBYTYPE") {
        find_type_object_with_reader(&mut reader, inverse, elem_id, elem_slot, rel_tid)?
    } else {
        None
    };
    let type_object_id = type_info.as_ref().map(|t| t.type_id);

    if let Some(ref tinfo) = type_info
        && let Some(ref type_predef) = tinfo.predefined_type
        && type_predef != "NOTDEFINED"
        && (predefined_type.is_none() || predefined_type.as_deref() == Some("NOTDEFINED"))
    {
        predefined_type = Some(type_predef.clone());
    }

    let mut layered_target_ids = vec![elem_id];
    if is_root
        && !is_rel
        && !is_type
        && let Some(pds_id) = opt_entity_ref(&rec, 6)?
    {
        let pds_rec = reader.read_simple(elem_id, pds_id)?;
        if matches!(
            pds_rec.type_name.as_str(),
            "IFCPRODUCTDEFINITIONSHAPE" | "IFCPRODUCTREPRESENTATION"
        ) {
            for rep_id in opt_entity_ref_list(&pds_rec, 2)? {
                layered_target_ids.push(rep_id);
                let rep_rec = reader.read_simple(pds_rec.id, rep_id)?;
                if rep_rec.type_name.ends_with("REPRESENTATION") {
                    layered_target_ids.extend(opt_entity_ref_list(&rep_rec, 3)?);
                }
            }
        }
    }

    let layer_names = collect_layer_names_for_targets(&mut reader, inverse, &layered_target_ids)?;

    Ok(ElementMetadata {
        entity_id: rec.id,
        global_id,
        entity_type,
        name,
        tag,
        object_type,
        predefined_type,
        type_object_id,
        layer_names,
    })
}

fn collect_layer_names_for_targets<R: std::io::Read + std::io::Seek>(
    reader: &mut EntityReader<'_, R>,
    inverse: &InverseGraph,
    target_ids: &[u64],
) -> Result<Vec<String>, SchemaError> {
    let index = reader.index;
    let assign_tid = index.types.id_of("IFCPRESENTATIONLAYERASSIGNMENT");
    let style_tid = index.types.id_of("IFCPRESENTATIONLAYERWITHSTYLE");
    if assign_tid.is_none() && style_tid.is_none() {
        return Ok(Vec::new());
    }

    let mut sorted_targets = target_ids.to_vec();
    sorted_targets.sort_unstable();
    sorted_targets.dedup();

    let mut candidate_layer_slots: Vec<u32> = Vec::new();
    for &target_id in &sorted_targets {
        let Ok(slot) = index.ids().binary_search(&target_id) else {
            continue;
        };
        for &ref_slot in inverse.referrers(slot) {
            let Some(span) = index.at(ref_slot as usize) else {
                continue;
            };
            if Some(span.type_id) == assign_tid || Some(span.type_id) == style_tid {
                candidate_layer_slots.push(ref_slot);
            }
        }
    }

    if candidate_layer_slots.is_empty() {
        return Ok(Vec::new());
    }
    candidate_layer_slots.sort_unstable();
    candidate_layer_slots.dedup();

    let mut layer_names = Vec::new();
    for layer_slot in candidate_layer_slots {
        let span = span_at(index, layer_slot)?;
        let layer_rec = reader.read_simple_span(span)?;
        let assigned = req_entity_ref_slice(&layer_rec, 2)?;
        if assigned
            .into_iter()
            .any(|id| sorted_targets.binary_search(&id).is_ok())
        {
            let layer_name = req_string(&layer_rec, 0)?;
            if !layer_names.iter().any(|existing| existing == layer_name) {
                layer_names.push(layer_name.to_owned());
            }
        }
    }

    Ok(layer_names)
}

fn is_non_root_entity(type_name: &str) -> bool {
    type_name.starts_with("IFCCARTESIANPOINT")
        || type_name.starts_with("IFCDIRECTION")
        || type_name.starts_with("IFCAXIS2PLACEMENT")
        || type_name.starts_with("IFCLOCALPLACEMENT")
        || type_name.starts_with("IFCLINEARPLACEMENT")
        || type_name.starts_with("IFCPRESENTATIONLAYER")
        || type_name.starts_with("IFCPROPERTYSINGLEVALUE")
        || type_name.starts_with("IFCPROPERTYENUMERATEDVALUE")
        || type_name.starts_with("IFCPROPERTYBOUNDEDVALUE")
        || type_name.starts_with("IFCPROPERTYLISTVALUE")
        || type_name.starts_with("IFCQUANTITY")
        || matches!(
            type_name,
            "IFCMATERIAL"
                | "IFCPRODUCTDEFINITIONSHAPE"
                | "IFCSHAPEREPRESENTATION"
                | "IFCEXTRUDEDAREASOLID"
                | "IFCPOLYLINE"
        )
}

fn is_type_entity(type_name: &str) -> bool {
    (type_name.ends_with("TYPE") && !type_name.starts_with("IFCREL"))
        || matches!(
            type_name,
            "IFCTYPEOBJECT" | "IFCTYPEPRODUCT" | "IFCDOORSTYLE" | "IFCWINDOWSTYLE"
        )
}

fn metadata_attr_indices(
    type_name: &str,
    schema_version: Option<IfcSchemaVersion>,
) -> (Option<usize>, Option<usize>) {
    match type_name {
        "IFCPROJECT"
        | "IFCSITE"
        | "IFCBUILDING"
        | "IFCBUILDINGSTOREY"
        | "IFCFACILITY"
        | "IFCFACILITYPART"
        | "IFCALIGNMENTHORIZONTAL"
        | "IFCALIGNMENTVERTICAL"
        | "IFCALIGNMENTCANT"
        | "IFCALIGNMENTSEGMENT"
        | "IFCGROUP"
        | "IFCSYSTEM"
        | "IFCZONE"
        | "IFCPRODUCT"
        | "IFCANNOTATION"
        | "IFCPROXY"
        | "IFCOBJECT"
        | "IFCELEMENT"
        | "IFCBUILDINGELEMENT"
        | "IFCBUILTELEMENT"
        | "IFCDISTRIBUTIONELEMENT"
        | "IFCDISTRIBUTIONFLOWELEMENT"
        | "IFCFURNISHINGELEMENT"
        | "IFCTYPEOBJECT"
        | "IFCDOORSTYLE"
        | "IFCWINDOWSTYLE" => {
            let tag = matches!(
                type_name,
                "IFCELEMENT"
                    | "IFCBUILDINGELEMENT"
                    | "IFCBUILTELEMENT"
                    | "IFCDISTRIBUTIONELEMENT"
                    | "IFCDISTRIBUTIONFLOWELEMENT"
                    | "IFCFURNISHINGELEMENT"
            )
            .then_some(7);
            (tag, None)
        }
        "IFCSPACE" | "IFCBRIDGE" | "IFCROAD" | "IFCRAILWAY" | "IFCMARINEFACILITY" => {
            (None, Some(9))
        }
        "IFCSPATIALZONE" | "IFCEXTERNALSPATIALELEMENT" => (None, Some(8)),
        "IFCFACILITYPARTCOMMON"
        | "IFCBRIDGEPART"
        | "IFCROADPART"
        | "IFCRAILWAYPART"
        | "IFCMARINEPART" => (None, Some(10)),
        "IFCALIGNMENT" => (None, Some(7)),
        "IFCBUILDINGSYSTEM" | "IFCDISTRIBUTIONSYSTEM" => (None, Some(5)),
        "IFCDISTRIBUTIONPORT" => (None, Some(8)),
        "IFCDOOR"
        | "IFCDOORSTANDARDCASE"
        | "IFCWINDOW"
        | "IFCWINDOWSTANDARDCASE"
        | "IFCMECHANICALFASTENER" => (Some(7), Some(10)),
        "IFCSTAIRFLIGHT" | "IFCREINFORCINGBAR" => (Some(7), Some(12)),
        "IFCELEMENTASSEMBLY" => (Some(7), Some(9)),
        "IFCPILE" => (Some(7), Some(8)),
        "IFCTRANSPORTELEMENT" => match schema_version {
            Some(IfcSchemaVersion::Ifc4x3Add2) => (Some(7), Some(8)),
            _ => (Some(7), None),
        },
        "IFCFURNITURETYPE" => (Some(7), Some(10)),
        "IFCTYPEPRODUCT"
        | "IFCELEMENTTYPE"
        | "IFCSPATIALELEMENTTYPE"
        | "IFCDISTRIBUTIONELEMENTTYPE" => (Some(7), None),
        t if t.ends_with("TYPE") && !t.starts_with("IFCREL") => (Some(7), Some(9)),
        t if t.starts_with("IFCREL") => (None, None),
        _ => (Some(7), Some(8)),
    }
}

#[cfg(test)]
mod tests {
    use ifcr_step::{ScanLimits, index_bytes};

    use super::extract_element_metadata;
    use crate::SchemaError;

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('m.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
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
    fn extracts_element_metadata_with_type_inheritance_and_layers()
    -> Result<(), Box<dyn std::error::Error>> {
        let step = wrap_step(concat!(
            "#1 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#2 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.E-5, $, $);\n",
            "#3 = IFCEXTRUDEDAREASOLID(#1, $, $, 3.0);\n",
            "#4 = IFCSHAPEREPRESENTATION(#2, 'Body', 'SweptSolid', (#3));\n",
            "#5 = IFCPRODUCTDEFINITIONSHAPE($, $, (#4));\n",
            "#10 = IFCWALLTYPE('0000000000000000000010', $, 'WallTypeA', $, $, $, $, 'WT-1', $, .PARTITIONING.);\n",
            "#20 = IFCWALL('2O2Fr$t4X7Zf8NOew3FLOH', $, 'Partition-01', $, 'InteriorPartition', $, #5, 'W-101', .NOTDEFINED.);\n",
            "#21 = IFCRELDEFINESBYTYPE('0000000000000000000021', $, $, $, (#20), #10);\n",
            "#30 = IFCPRESENTATIONLAYERASSIGNMENT('A-WALL-INT', $, (#4), 'L1');\n",
            "#31 = IFCPRESENTATIONLAYERWITHSTYLE('A-FIRE-RATED', $, (#3), $, .T., .F., .F., ());\n",
            "#40 = IFCALIGNMENT('0000000000000000000040', $, 'MainRoad', $, 'Centerline', $, $, .USERDEFINED.);\n",
        ));

        let index = index_bytes(&step, &ScanLimits::default())?;
        let meta = extract_element_metadata(&step, &index, 20)?;

        assert_eq!(meta.entity_id, 20);
        assert_eq!(meta.global_id.as_deref(), Some("2O2Fr$t4X7Zf8NOew3FLOH"));
        assert_eq!(meta.entity_type, "IFCWALL");
        assert_eq!(meta.name.as_deref(), Some("Partition-01"));
        assert_eq!(meta.tag.as_deref(), Some("W-101"));
        assert_eq!(meta.object_type.as_deref(), Some("InteriorPartition"));
        assert_eq!(meta.predefined_type.as_deref(), Some("PARTITIONING"));
        assert_eq!(meta.type_object_id, Some(10));
        assert_eq!(meta.layer_names, vec!["A-WALL-INT", "A-FIRE-RATED"]);

        // IfcAlignment has no Tag and PredefinedType at index 7.
        let align_meta = extract_element_metadata(&step, &index, 40)?;
        assert_eq!(align_meta.entity_type, "IFCALIGNMENT");
        assert_eq!(align_meta.tag, None);
        assert_eq!(align_meta.predefined_type.as_deref(), Some("USERDEFINED"));
        assert_eq!(align_meta.type_object_id, None);
        assert!(align_meta.layer_names.is_empty());

        // Missing entity returns DanglingRef.
        assert!(matches!(
            extract_element_metadata(&step, &index, 999),
            Err(SchemaError::DanglingRef { target_id: 999, .. })
        ));

        Ok(())
    }

    #[test]
    fn extracts_ifc2x3_wall_and_transport_metadata() -> Result<(), Box<dyn std::error::Error>> {
        let step = concat!(
            "ISO-10303-21;\n",
            "HEADER;\n",
            "FILE_DESCRIPTION(('ViewDefinition [CoordinationView_V2.0]'),'2;1');\n",
            "FILE_NAME('legacy.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n",
            "FILE_SCHEMA(('IFC2X3'));\n",
            "ENDSEC;\n",
            "DATA;\n",
            "#10 = IFCWALLSTANDARDCASE('0000000000000000000010', $, 'LegacyWall', $, 'Partition', $, $, 'W-2X3');\n",
            "#11 = IFCTRANSPORTELEMENT('0000000000000000000011', $, 'Lift-1', $, $, $, $, 'T-01', .ELEVATOR.);\n",
            "ENDSEC;\n",
            "END-ISO-10303-21;\n",
        )
        .as_bytes();

        let index = index_bytes(step, &ScanLimits::default())?;
        assert_eq!(
            crate::IfcSchemaVersion::from_header(&index.header)?,
            crate::IfcSchemaVersion::Ifc2x3
        );
        let wall_meta = extract_element_metadata(step, &index, 10)?;
        assert_eq!(wall_meta.entity_type, "IFCWALLSTANDARDCASE");
        assert_eq!(wall_meta.tag.as_deref(), Some("W-2X3"));
        assert_eq!(wall_meta.predefined_type, None);

        let lift_meta = extract_element_metadata(step, &index, 11)?;
        assert_eq!(lift_meta.entity_type, "IFCTRANSPORTELEMENT");
        assert_eq!(lift_meta.tag.as_deref(), Some("T-01"));
        assert_eq!(lift_meta.predefined_type, None);

        Ok(())
    }
}
