use std::io::{Read, Seek};

use ifcr_step::{EntityIndex, EntityRecord, ScanLimits};

use crate::error::SchemaError;
use crate::step_access::{
    EntityReader, attr, opt_entity_ref, opt_enum, req_entity_ref, req_entity_ref_slice, req_enum,
    value_as_real,
};

const MAX_UNIT_CONVERSION_DEPTH: usize = 16;

/// Model-wide length and plane-angle conversion factors to SI base units (meters and radians).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnitContext {
    /// Multiplier converting model length coordinates into meters (`m`).
    pub length_to_meters: f64,
    /// Multiplier converting model plane angles into radians (`rad`).
    pub angle_to_radians: f64,
}

impl Default for UnitContext {
    fn default() -> Self {
        Self {
            length_to_meters: 1.0,
            angle_to_radians: 1.0,
        }
    }
}

impl UnitContext {
    /// Extracts project length and plane-angle unit conversion factors from an in-memory STEP
    /// byte slice and its [`EntityIndex`].
    pub fn from_bytes(
        bytes: &[u8],
        index: &EntityIndex,
        limits: &ScanLimits,
    ) -> Result<Self, SchemaError> {
        let mut reader = EntityReader::from_bytes(bytes, index, limits);
        from_entity_reader(&mut reader)
    }

    /// Extracts project length and plane-angle unit conversion factors from a seekable STEP
    /// reader and its [`EntityIndex`].
    pub fn from_reader<R: Read + Seek>(
        reader: &mut R,
        index: &EntityIndex,
        limits: &ScanLimits,
    ) -> Result<Self, SchemaError> {
        let mut ent_reader = EntityReader::from_reader(reader, index, limits);
        from_entity_reader(&mut ent_reader)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnitDimension {
    Length,
    PlaneAngle,
}

pub(crate) fn from_entity_reader<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
) -> Result<UnitContext, SchemaError> {
    let unit_assignment_id = find_unit_assignment_id(reader)?;
    let Some(ua_id) = unit_assignment_id else {
        return Ok(UnitContext::default());
    };

    let ua = reader.read_simple(0, ua_id)?;
    if ua.type_name != "IFCUNITASSIGNMENT" {
        return Err(SchemaError::InvalidUnit {
            entity_id: ua.id,
            detail: "expected IfcUnitAssignment entity",
        });
    }

    let unit_ids = req_entity_ref_slice(&ua, 0)?;
    let mut ctx = UnitContext::default();
    let mut visited = Vec::new();

    for unit_id in unit_ids {
        let unit = reader.read_simple(ua.id, unit_id)?;
        match unit.type_name.as_str() {
            "IFCSIUNIT" => {
                let unit_type = req_enum(&unit, 1)?;
                match unit_type {
                    "LENGTHUNIT" => {
                        ctx.length_to_meters = resolve_si_length_unit(&unit)?;
                    }
                    "PLANEANGLEUNIT" => {
                        ctx.angle_to_radians = resolve_si_angle_unit(&unit)?;
                    }
                    _ => {}
                }
            }
            "IFCCONVERSIONBASEDUNIT" | "IFCCONVERSIONBASEDUNITWITHOFFSET" => {
                let unit_type = req_enum(&unit, 1)?;
                match unit_type {
                    "LENGTHUNIT" => {
                        visited.clear();
                        ctx.length_to_meters = resolve_conversion_unit(
                            reader,
                            &unit,
                            UnitDimension::Length,
                            &mut visited,
                        )?;
                    }
                    "PLANEANGLEUNIT" => {
                        visited.clear();
                        ctx.angle_to_radians = resolve_conversion_unit(
                            reader,
                            &unit,
                            UnitDimension::PlaneAngle,
                            &mut visited,
                        )?;
                    }
                    _ => {}
                }
            }
            "IFCDERIVEDUNIT" | "IFCMONETARYUNIT" | "IFCCONTEXTDEPENDENTUNIT" => {}
            _ => {
                return Err(SchemaError::InvalidUnit {
                    entity_id: unit.id,
                    detail: "unexpected unit entity type in IfcUnitAssignment",
                });
            }
        }
    }

    Ok(ctx)
}

fn find_unit_assignment_id<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
) -> Result<Option<u64>, SchemaError> {
    if let Some(proj_tid) = reader.index.types.id_of("IFCPROJECT") {
        for (slot, &tid) in reader.index.type_ids().iter().enumerate() {
            if tid == proj_tid {
                let proj = reader.read_simple_slot(slot)?;
                if let Some(ua_id) = opt_entity_ref(&proj, 8)? {
                    return Ok(Some(ua_id));
                }
            }
        }
    }

    if let Some(ua_tid) = reader.index.types.id_of("IFCUNITASSIGNMENT") {
        for (slot, &tid) in reader.index.type_ids().iter().enumerate() {
            if tid == ua_tid {
                return Ok(reader.index.ids().get(slot).copied());
            }
        }
    }

    Ok(None)
}

pub(crate) fn resolve_length_unit_entity<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    unit_id: u64,
) -> Result<f64, SchemaError> {
    let unit = reader.read_simple(source_id, unit_id)?;
    let mut visited = Vec::new();
    resolve_unit_record(reader, &unit, UnitDimension::Length, &mut visited)
}

fn resolve_unit_record<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    unit: &EntityRecord,
    dim: UnitDimension,
    visited: &mut Vec<u64>,
) -> Result<f64, SchemaError> {
    match unit.type_name.as_str() {
        "IFCSIUNIT" => {
            let unit_type = req_enum(unit, 1)?;
            match dim {
                UnitDimension::Length => {
                    if unit_type != "LENGTHUNIT" {
                        return Err(SchemaError::InvalidUnit {
                            entity_id: unit.id,
                            detail: "expected .LENGTHUNIT. for length unit",
                        });
                    }
                    resolve_si_length_unit(unit)
                }
                UnitDimension::PlaneAngle => {
                    if unit_type != "PLANEANGLEUNIT" {
                        return Err(SchemaError::InvalidUnit {
                            entity_id: unit.id,
                            detail: "expected .PLANEANGLEUNIT. for plane-angle unit",
                        });
                    }
                    resolve_si_angle_unit(unit)
                }
            }
        }
        "IFCCONVERSIONBASEDUNIT" | "IFCCONVERSIONBASEDUNITWITHOFFSET" => {
            let unit_type = req_enum(unit, 1)?;
            let expected = match dim {
                UnitDimension::Length => "LENGTHUNIT",
                UnitDimension::PlaneAngle => "PLANEANGLEUNIT",
            };
            if unit_type != expected {
                return Err(SchemaError::InvalidUnit {
                    entity_id: unit.id,
                    detail: "conversion unit type mismatch",
                });
            }
            resolve_conversion_unit(reader, unit, dim, visited)
        }
        _ => Err(SchemaError::InvalidUnit {
            entity_id: unit.id,
            detail: "unsupported unit entity type",
        }),
    }
}

fn resolve_conversion_unit<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    unit: &EntityRecord,
    dim: UnitDimension,
    visited: &mut Vec<u64>,
) -> Result<f64, SchemaError> {
    if visited.contains(&unit.id) {
        return Err(SchemaError::CycleDetected {
            kind: "unit",
            entity_id: unit.id,
        });
    }
    if visited.len() >= MAX_UNIT_CONVERSION_DEPTH {
        return Err(SchemaError::InvalidUnit {
            entity_id: unit.id,
            detail: "unit conversion chain exceeded maximum depth",
        });
    }
    visited.push(unit.id);

    let mwu_id = req_entity_ref(unit, 3)?;
    let mwu = reader.read_simple(unit.id, mwu_id)?;
    if mwu.type_name != "IFCMEASUREWITHUNIT" {
        return Err(SchemaError::InvalidUnit {
            entity_id: mwu.id,
            detail: "ConversionFactor must reference an IfcMeasureWithUnit",
        });
    }

    let value_comp = attr(&mwu, 0)?;
    let factor = value_as_real(value_comp, mwu.id, &mwu.type_name, 0)?;
    if !factor.is_finite() || factor <= 0.0 {
        return Err(SchemaError::InvalidUnit {
            entity_id: mwu.id,
            detail: "IfcMeasureWithUnit value factor must be finite and positive",
        });
    }

    let base_id = req_entity_ref(&mwu, 1)?;
    let base_rec = reader.read_simple(mwu.id, base_id)?;
    let base_scale = resolve_unit_record(reader, &base_rec, dim, visited)?;
    let combined = factor * base_scale;
    if !combined.is_finite() || combined <= 0.0 {
        return Err(SchemaError::InvalidUnit {
            entity_id: unit.id,
            detail: "resolved unit conversion factor must be finite and positive",
        });
    }

    visited.pop();
    Ok(combined)
}

fn resolve_si_length_unit(unit: &EntityRecord) -> Result<f64, SchemaError> {
    let prefix = opt_enum(unit, 2)?;
    let scale = si_prefix_factor(prefix, unit.id)?;
    let name = req_enum(unit, 3)?;
    if name != "METRE" {
        return Err(SchemaError::InvalidUnit {
            entity_id: unit.id,
            detail: "SI length unit name must be .METRE.",
        });
    }
    Ok(scale)
}

fn resolve_si_angle_unit(unit: &EntityRecord) -> Result<f64, SchemaError> {
    let prefix = opt_enum(unit, 2)?;
    let scale = si_prefix_factor(prefix, unit.id)?;
    let name = req_enum(unit, 3)?;
    match name {
        "RADIAN" => Ok(scale),
        "DEGREE" => Ok((std::f64::consts::PI / 180.0) * scale),
        _ => Err(SchemaError::InvalidUnit {
            entity_id: unit.id,
            detail: "unsupported SI plane-angle unit name",
        }),
    }
}

fn si_prefix_factor(prefix: Option<&str>, entity_id: u64) -> Result<f64, SchemaError> {
    let Some(p) = prefix else {
        return Ok(1.0);
    };
    match p {
        "EXA" => Ok(1e18),
        "PETA" => Ok(1e15),
        "TERA" => Ok(1e12),
        "GIGA" => Ok(1e9),
        "MEGA" => Ok(1e6),
        "KILO" => Ok(1e3),
        "HECTO" => Ok(1e2),
        "DECA" => Ok(1e1),
        "DECI" => Ok(1e-1),
        "CENTI" => Ok(1e-2),
        "MILLI" => Ok(1e-3),
        "MICRO" => Ok(1e-6),
        "NANO" => Ok(1e-9),
        "PICO" => Ok(1e-12),
        "FEMTO" => Ok(1e-15),
        "ATTO" => Ok(1e-18),
        _ => Err(SchemaError::InvalidUnit {
            entity_id,
            detail: "unknown IfcSIPrefix",
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use ifcr_step::{ScanLimits, index_bytes};

    use super::UnitContext;
    use crate::error::SchemaError;

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('u.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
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
    fn resolves_si_prefixes_and_degrees_with_reader_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        let cases = [
            ("MILLI", ".METRE.", 1e-3),
            ("CENTI", ".METRE.", 1e-2),
            ("DECI", ".METRE.", 1e-1),
            ("KILO", ".METRE.", 1e3),
        ];

        for (prefix, name, expected) in cases {
            let step = wrap_step(&format!(
                "#1 = IFCPROJECT('0000000000000000000001', $, 'P', $, $, $, $, $, #2);\n\
                 #2 = IFCUNITASSIGNMENT((#3, #4, #5));\n\
                 #3 = IFCSIUNIT(*, .LENGTHUNIT., .{prefix}., {name});\n\
                 #4 = IFCSIUNIT(*, .AREAUNIT., $, .SQUARE_METRE.);\n\
                 #5 = IFCSIUNIT(*, .PLANEANGLEUNIT., $, .RADIAN.);\n"
            ));
            let limits = ScanLimits::default();
            let index = index_bytes(&step, &limits)?;
            let u_bytes = UnitContext::from_bytes(&step, &index, &limits)?;
            let u_reader = UnitContext::from_reader(&mut Cursor::new(&step), &index, &limits)?;
            assert!((u_bytes.length_to_meters - expected).abs() < 1e-15);
            assert!((u_bytes.angle_to_radians - 1.0).abs() < 1e-15);
            assert!((u_bytes.length_to_meters - u_reader.length_to_meters).abs() < 1e-15);
            assert!((u_bytes.angle_to_radians - u_reader.angle_to_radians).abs() < 1e-15);
        }

        // Unprefixed meters + degree conversion unit.
        let step_deg = wrap_step(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'P', $, $, $, $, $, #2);\n\
             #2 = IFCUNITASSIGNMENT((#3, #6));\n\
             #3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n\
             #4 = IFCSIUNIT(*, .PLANEANGLEUNIT., $, .RADIAN.);\n\
             #5 = IFCMEASUREWITHUNIT(IFCPLANEANGLEMEASURE(0.017453292519943295), #4);\n\
             #6 = IFCCONVERSIONBASEDUNIT(#7, .PLANEANGLEUNIT., 'DEGREE', #5);\n\
             #7 = IFCDIMENSIONALEXPONENTS(0, 0, 0, 0, 0, 0, 0);\n",
        );
        let limits = ScanLimits::default();
        let index = index_bytes(&step_deg, &limits)?;
        let u = UnitContext::from_bytes(&step_deg, &index, &limits)?;
        assert!((u.length_to_meters - 1.0).abs() < 1e-15);
        assert!((u.angle_to_radians - (std::f64::consts::PI / 180.0)).abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn resolves_conversion_based_foot_and_inch() -> Result<(), Box<dyn std::error::Error>> {
        let step_foot = wrap_step(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'P', $, $, $, $, $, #2);\n\
             #2 = IFCUNITASSIGNMENT((#5));\n\
             #3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n\
             #4 = IFCMEASUREWITHUNIT(IFCLENGTHMEASURE(0.3048), #3);\n\
             #5 = IFCCONVERSIONBASEDUNIT(#6, .LENGTHUNIT., 'FOOT', #4);\n\
             #6 = IFCDIMENSIONALEXPONENTS(1, 0, 0, 0, 0, 0, 0);\n",
        );
        let limits = ScanLimits::default();
        let index = index_bytes(&step_foot, &limits)?;
        let u = UnitContext::from_bytes(&step_foot, &index, &limits)?;
        assert!((u.length_to_meters - 0.3048).abs() < 1e-15);

        // Chained inch -> mm -> m.
        let step_inch = wrap_step(
            "#1 = IFCUNITASSIGNMENT((#5));\n\
             #3 = IFCSIUNIT(*, .LENGTHUNIT., .MILLI., .METRE.);\n\
             #4 = IFCMEASUREWITHUNIT(IFCLENGTHMEASURE(25.4), #3);\n\
             #5 = IFCCONVERSIONBASEDUNIT(#6, .LENGTHUNIT., 'INCH', #4);\n\
             #6 = IFCDIMENSIONALEXPONENTS(1, 0, 0, 0, 0, 0, 0);\n",
        );
        let idx2 = index_bytes(&step_inch, &limits)?;
        let u2 = UnitContext::from_bytes(&step_inch, &idx2, &limits)?;
        assert!((u2.length_to_meters - 0.0254).abs() < 1e-15);

        // Empty defaults to (1.0, 1.0).
        let empty = wrap_step("");
        let idx_empty = index_bytes(&empty, &limits)?;
        let u_def = UnitContext::from_bytes(&empty, &idx_empty, &limits)?;
        assert!((u_def.length_to_meters - 1.0).abs() < 1e-15);
        assert!((u_def.angle_to_radians - 1.0).abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn rejects_invalid_or_cyclic_units() -> Result<(), Box<dyn std::error::Error>> {
        let step_cycle = wrap_step(
            "#2 = IFCUNITASSIGNMENT((#5));\n\
             #4 = IFCMEASUREWITHUNIT(IFCLENGTHMEASURE(12.), #5);\n\
             #5 = IFCCONVERSIONBASEDUNIT(#6, .LENGTHUNIT., 'SELF', #4);\n\
             #6 = IFCDIMENSIONALEXPONENTS(1, 0, 0, 0, 0, 0, 0);\n",
        );
        let limits = ScanLimits::default();
        let index = index_bytes(&step_cycle, &limits)?;
        assert!(matches!(
            UnitContext::from_bytes(&step_cycle, &index, &limits),
            Err(SchemaError::CycleDetected { kind: "unit", .. })
        ));
        Ok(())
    }
}
