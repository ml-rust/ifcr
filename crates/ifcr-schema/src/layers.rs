use std::io::{Read, Seek};

use ifcr_step::{EntityIndex, ScanLimits};

use crate::error::SchemaError;
use crate::step_access::{
    EntityReader, check_ref_exists, collect_slots_of_type, opt_string, req_entity_ref_slice,
    req_string,
};

/// Decoded IFC presentation layer from `IfcPresentationLayerAssignment` or
/// `IfcPresentationLayerWithStyle`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresentationLayerInfo {
    /// Required layer name (`Name`, index 0).
    pub name: String,
    /// Optional human-readable description (`Description`, index 1).
    pub description: Option<String>,
    /// Optional CAD layer identifier (`Identifier`, index 3).
    pub identifier: Option<String>,
    /// STEP `#id` list of assigned representations or items (`AssignedItems`, index 2).
    pub assigned_item_ids: Vec<u64>,
}

/// Extracts all `IFCPRESENTATIONLAYERASSIGNMENT` and `IFCPRESENTATIONLAYERWITHSTYLE` records
/// in ascending entity ID order.
pub fn extract_presentation_layers(
    bytes: &[u8],
    index: &EntityIndex,
) -> Result<Vec<PresentationLayerInfo>, SchemaError> {
    extract_presentation_layers_with_limits(bytes, index, &ScanLimits::default())
}

/// Extracts all presentation layer records using explicit [`ScanLimits`].
pub fn extract_presentation_layers_with_limits(
    bytes: &[u8],
    index: &EntityIndex,
    limits: &ScanLimits,
) -> Result<Vec<PresentationLayerInfo>, SchemaError> {
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    extract_presentation_layers_reader(&mut reader)
}

pub(crate) fn extract_presentation_layers_reader<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
) -> Result<Vec<PresentationLayerInfo>, SchemaError> {
    let index = reader.index;
    let mut slots = collect_slots_of_type(index, "IFCPRESENTATIONLAYERASSIGNMENT");
    slots.extend(collect_slots_of_type(
        index,
        "IFCPRESENTATIONLAYERWITHSTYLE",
    ));
    if slots.is_empty() {
        return Ok(Vec::new());
    }
    slots.sort_unstable();

    let ordered = reader.spans_for_slots(&slots)?;
    let mut layers = vec![
        PresentationLayerInfo {
            name: String::new(),
            description: None,
            identifier: None,
            assigned_item_ids: Vec::new(),
        };
        slots.len()
    ];

    for (out_idx, span) in ordered {
        let rec = reader.read_simple_span(span)?;
        let name = req_string(&rec, 0)?.to_owned();
        let description = opt_string(&rec, 1)?.map(str::to_owned);
        let assigned_item_ids = req_entity_ref_slice(&rec, 2)?.to_vec();
        for &item_id in &assigned_item_ids {
            check_ref_exists(index, rec.id, item_id)?;
        }
        let identifier = opt_string(&rec, 3)?.map(str::to_owned);

        if let Some(dst) = layers.get_mut(out_idx) {
            *dst = PresentationLayerInfo {
                name,
                description,
                identifier,
                assigned_item_ids,
            };
        }
    }

    Ok(layers)
}

#[cfg(test)]
mod tests {
    use ifcr_step::{ScanLimits, index_bytes};

    use super::extract_presentation_layers;

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('l.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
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
    fn extracts_assignment_and_styled_layers() -> Result<(), Box<dyn std::error::Error>> {
        let step = wrap_step(concat!(
            "#1 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#2 = IFCCARTESIANPOINT((1., 0., 0.));\n",
            "#10 = IFCPRESENTATIONLAYERASSIGNMENT('A-WALL', 'Exterior walls', (#1), 'L01');\n",
            "#20 = IFCPRESENTATIONLAYERWITHSTYLE('S-BEAM', $, (#1, #2), $, .T., .F., .F., ());\n",
        ));

        let index = index_bytes(&step, &ScanLimits::default())?;
        let layers = extract_presentation_layers(&step, &index)?;
        assert_eq!(layers.len(), 2);

        assert_eq!(layers[0].name, "A-WALL");
        assert_eq!(layers[0].description.as_deref(), Some("Exterior walls"));
        assert_eq!(layers[0].identifier.as_deref(), Some("L01"));
        assert_eq!(layers[0].assigned_item_ids, vec![1]);

        assert_eq!(layers[1].name, "S-BEAM");
        assert_eq!(layers[1].description, None);
        assert_eq!(layers[1].identifier, None);
        assert_eq!(layers[1].assigned_item_ids, vec![1, 2]);

        Ok(())
    }
}
