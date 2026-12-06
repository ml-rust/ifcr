use std::io::{Cursor, Read, Seek};

use ifcr_schema::SchemaError;
use ifcr_step::{
    COMPLEX_TYPE_NAME, EntityIndex, EntityRecord, EntitySpan, ParsedEntity, ScanLimits, StepError,
    StepValue, parse_entity,
};

use crate::error::GeomError;

pub(crate) const DIR_EPS: f64 = 1e-12;

pub(crate) const IDENTITY_MAT4: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

enum EntitySource<'a, R: Read + Seek> {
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

    pub(crate) fn read_simple(
        &mut self,
        source_id: u64,
        target_id: u64,
    ) -> Result<EntityRecord, GeomError> {
        let Some(span) = self.index.get(target_id) else {
            return Err(SchemaError::DanglingRef {
                source_id,
                target_id,
            }
            .into());
        };
        self.read_simple_span(span)
    }

    pub(crate) fn read_simple_span(&mut self, span: EntitySpan) -> Result<EntityRecord, GeomError> {
        if span.len as usize > self.limits.max_entity_bytes {
            return Err(StepError::LimitExceeded {
                kind: "max_entity_bytes",
                actual: u64::from(span.len),
                limit: self.limits.max_entity_bytes as u64,
            }
            .into());
        }
        if self.index.type_name(span.type_id) == Some(COMPLEX_TYPE_NAME) {
            return Err(invalid_geom(
                span.id,
                COMPLEX_TYPE_NAME,
                "expected simple STEP entity, found complex entity",
            ));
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
            ParsedEntity::Complex(_) => Err(invalid_geom(
                span.id,
                COMPLEX_TYPE_NAME,
                "expected simple STEP entity, found complex entity",
            )),
        }
    }
}

pub(crate) fn invalid_geom(entity_id: u64, entity_type: &str, detail: &'static str) -> GeomError {
    GeomError::InvalidGeometry {
        entity_id,
        entity_type: entity_type.to_owned(),
        detail,
    }
}

pub(crate) fn attr(rec: &EntityRecord, idx: usize) -> Result<&StepValue, GeomError> {
    rec.args
        .get(idx)
        .ok_or_else(|| invalid_geom(rec.id, &rec.type_name, "missing required attribute"))
}

pub(crate) fn opt_string(rec: &EntityRecord, idx: usize) -> Result<Option<&str>, GeomError> {
    let Some(val) = rec.args.get(idx) else {
        return Ok(None);
    };
    match val {
        StepValue::Null => Ok(None),
        StepValue::String(s) => Ok(Some(s.as_str())),
        _ => Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected optional string attribute",
        )),
    }
}

pub(crate) fn req_bool(rec: &EntityRecord, idx: usize) -> Result<bool, GeomError> {
    match attr(rec, idx)? {
        StepValue::Enum(s) if s == "T" => Ok(true),
        StepValue::Enum(s) if s == "F" => Ok(false),
        _ => Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected boolean enum (.T. or .F.)",
        )),
    }
}

pub(crate) fn opt_bool(rec: &EntityRecord, idx: usize) -> Result<Option<bool>, GeomError> {
    let Some(val) = rec.args.get(idx) else {
        return Ok(None);
    };
    match val {
        StepValue::Null => Ok(None),
        StepValue::Enum(s) if s == "T" => Ok(Some(true)),
        StepValue::Enum(s) if s == "F" => Ok(Some(false)),
        StepValue::Enum(s) if s == "U" => Ok(None),
        _ => Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected optional boolean enum (.T., .F., or $)",
        )),
    }
}

pub(crate) fn req_enum(rec: &EntityRecord, idx: usize) -> Result<&str, GeomError> {
    match attr(rec, idx)? {
        StepValue::Enum(s) => Ok(s.as_str()),
        _ => Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected enumeration attribute",
        )),
    }
}

pub(crate) fn req_entity_ref(rec: &EntityRecord, idx: usize) -> Result<u64, GeomError> {
    match attr(rec, idx)? {
        StepValue::EntityRef(id) => Ok(*id),
        _ => Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected entity reference '#id'",
        )),
    }
}

pub(crate) fn opt_entity_ref(rec: &EntityRecord, idx: usize) -> Result<Option<u64>, GeomError> {
    let Some(val) = rec.args.get(idx) else {
        return Ok(None);
    };
    match val {
        StepValue::Null => Ok(None),
        StepValue::EntityRef(id) => Ok(Some(*id)),
        _ => Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected optional entity reference '#id'",
        )),
    }
}

pub(crate) fn req_entity_ref_list(rec: &EntityRecord, idx: usize) -> Result<Vec<u64>, GeomError> {
    let items = req_list(rec, idx)?;
    let mut ids = Vec::with_capacity(items.len());
    for item in items {
        let StepValue::EntityRef(id) = item else {
            return Err(invalid_geom(
                rec.id,
                &rec.type_name,
                "expected entity reference inside list",
            ));
        };
        ids.push(*id);
    }
    Ok(ids)
}

pub(crate) fn req_list(rec: &EntityRecord, idx: usize) -> Result<&[StepValue], GeomError> {
    match attr(rec, idx)? {
        StepValue::List(items) => Ok(items.as_slice()),
        _ => Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected list attribute",
        )),
    }
}

pub(crate) fn req_real(rec: &EntityRecord, idx: usize) -> Result<f64, GeomError> {
    let val = attr(rec, idx)?;
    value_as_real(val, rec.id, &rec.type_name)
}

pub(crate) fn opt_real(rec: &EntityRecord, idx: usize) -> Result<Option<f64>, GeomError> {
    let Some(val) = rec.args.get(idx) else {
        return Ok(None);
    };
    if matches!(val, StepValue::Null) {
        return Ok(None);
    }
    value_as_real(val, rec.id, &rec.type_name).map(Some)
}

pub(crate) fn value_as_real(
    val: &StepValue,
    entity_id: u64,
    entity_type: &str,
) -> Result<f64, GeomError> {
    let mut cur = val;
    for _ in 0..4 {
        match cur {
            StepValue::Real(v) => {
                if !v.is_finite() {
                    return Err(invalid_geom(
                        entity_id,
                        entity_type,
                        "real value must be finite",
                    ));
                }
                return Ok(*v);
            }
            StepValue::Integer(n) => return Ok(*n as f64),
            StepValue::Typed { value, .. } => cur = value,
            _ => break,
        }
    }
    Err(invalid_geom(
        entity_id,
        entity_type,
        "expected numeric value",
    ))
}

pub(crate) fn value_as_i64(
    val: &StepValue,
    entity_id: u64,
    entity_type: &str,
) -> Result<i64, GeomError> {
    let mut cur = val;
    for _ in 0..4 {
        match cur {
            StepValue::Integer(n) => return Ok(*n),
            StepValue::Typed { value, .. } => cur = value,
            _ => break,
        }
    }
    Err(invalid_geom(
        entity_id,
        entity_type,
        "expected integer value",
    ))
}

pub(crate) fn read_cartesian_point<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    point_id: u64,
) -> Result<[f64; 3], GeomError> {
    let rec = reader.read_simple(source_id, point_id)?;
    if rec.type_name != "IFCCARTESIANPOINT" {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected IfcCartesianPoint",
        ));
    }
    let coords = req_list(&rec, 0)?;
    if coords.is_empty() || coords.len() > 3 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcCartesianPoint Coordinates must have 1 to 3 elements",
        ));
    }
    let mut out = [0.0_f64; 3];
    for (i, item) in coords.iter().enumerate() {
        out[i] = value_as_real(item, rec.id, &rec.type_name)?;
    }
    Ok(out)
}

pub(crate) fn read_cartesian_point_2d<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    point_id: u64,
) -> Result<[f64; 2], GeomError> {
    let rec = reader.read_simple(source_id, point_id)?;
    if rec.type_name != "IFCCARTESIANPOINT" {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected IfcCartesianPoint",
        ));
    }
    let coords = req_list(&rec, 0)?;
    if coords.len() < 2 || coords.len() > 3 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "2D IfcCartesianPoint Coordinates must have 2 or 3 elements",
        ));
    }
    let x = value_as_real(&coords[0], rec.id, &rec.type_name)?;
    let y = value_as_real(&coords[1], rec.id, &rec.type_name)?;
    Ok([x, y])
}

pub(crate) fn read_direction<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    dir_id: u64,
) -> Result<[f64; 3], GeomError> {
    let rec = reader.read_simple(source_id, dir_id)?;
    if rec.type_name != "IFCDIRECTION" {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected IfcDirection",
        ));
    }
    let ratios = req_list(&rec, 0)?;
    if ratios.len() < 2 || ratios.len() > 3 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcDirection DirectionRatios must have 2 or 3 elements",
        ));
    }
    let mut raw = [0.0_f64; 3];
    for (i, item) in ratios.iter().enumerate() {
        raw[i] = value_as_real(item, rec.id, &rec.type_name)?;
    }
    normalize3(raw).ok_or_else(|| {
        invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcDirection must have non-zero finite magnitude",
        )
    })
}

pub(crate) fn read_axis2_placement_3d<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    axis_id: u64,
    length_to_meters: f64,
) -> Result<[f64; 16], GeomError> {
    let rec = reader.read_simple(source_id, axis_id)?;
    match rec.type_name.as_str() {
        "IFCAXIS2PLACEMENT3D" => {
            let loc_id = req_entity_ref(&rec, 0)?;
            let axis_dir_id = opt_entity_ref(&rec, 1)?;
            let ref_dir_id = opt_entity_ref(&rec, 2)?;

            let raw_loc = read_cartesian_point(reader, rec.id, loc_id)?;
            let loc_m = [
                raw_loc[0] * length_to_meters,
                raw_loc[1] * length_to_meters,
                raw_loc[2] * length_to_meters,
            ];

            let z = match axis_dir_id {
                Some(id) => read_direction(reader, rec.id, id)?,
                None => [0.0, 0.0, 1.0],
            };
            let r_unit = match ref_dir_id {
                Some(id) => read_direction(reader, rec.id, id)?,
                None => default_ref_dir(z),
            };

            let dot = dot3(r_unit, z);
            let x = normalize3([
                r_unit[0] - dot * z[0],
                r_unit[1] - dot * z[1],
                r_unit[2] - dot * z[2],
            ])
            .ok_or_else(|| {
                invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "Axis and RefDirection must not be collinear",
                )
            })?;
            let y_raw = cross3(z, x);
            let y = normalize3(y_raw).unwrap_or(y_raw);

            Ok([
                x[0], x[1], x[2], 0.0, //
                y[0], y[1], y[2], 0.0, //
                z[0], z[1], z[2], 0.0, //
                loc_m[0], loc_m[1], loc_m[2], 1.0,
            ])
        }
        "IFCAXIS2PLACEMENT2D" => {
            let (loc_m, ux) = read_axis2_placement_2d_rec(reader, &rec, length_to_meters)?;
            Ok([
                ux[0], ux[1], 0.0, 0.0, //
                -ux[1], ux[0], 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                loc_m[0], loc_m[1], 0.0, 1.0,
            ])
        }
        _ => Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected IfcAxis2Placement3D or IfcAxis2Placement2D",
        )),
    }
}

pub(crate) fn read_axis2_placement_2d<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    axis_id: u64,
    length_to_meters: f64,
) -> Result<([f64; 2], [f64; 2]), GeomError> {
    let rec = reader.read_simple(source_id, axis_id)?;
    read_axis2_placement_2d_rec(reader, &rec, length_to_meters)
}

fn read_axis2_placement_2d_rec<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
) -> Result<([f64; 2], [f64; 2]), GeomError> {
    if rec.type_name != "IFCAXIS2PLACEMENT2D" {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected IfcAxis2Placement2D",
        ));
    }
    let loc_id = req_entity_ref(rec, 0)?;
    let ref_dir_id = opt_entity_ref(rec, 1)?;
    let raw_loc = read_cartesian_point_2d(reader, rec.id, loc_id)?;
    let loc_m = [raw_loc[0] * length_to_meters, raw_loc[1] * length_to_meters];

    let ux = match ref_dir_id {
        Some(id) => {
            let d = read_direction(reader, rec.id, id)?;
            let norm = d[0].hypot(d[1]);
            if !norm.is_finite() || norm <= DIR_EPS {
                return Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "2D RefDirection must have non-zero XY projection",
                ));
            }
            [d[0] / norm, d[1] / norm]
        }
        None => [1.0, 0.0],
    };

    Ok((loc_m, ux))
}

#[inline]
fn default_ref_dir(axis: [f64; 3]) -> [f64; 3] {
    if axis[0].abs() > 1.0 - 1e-9 && axis[1].abs() < 1e-9 && axis[2].abs() < 1e-9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    }
}

pub(crate) fn read_cartesian_transform_op<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    op_id: u64,
    length_to_meters: f64,
) -> Result<[f64; 16], GeomError> {
    let rec = reader.read_simple(source_id, op_id)?;
    match rec.type_name.as_str() {
        "IFCCARTESIANTRANSFORMATIONOPERATOR3D"
        | "IFCCARTESIANTRANSFORMATIONOPERATOR3DNONUNIFORM" => {
            let axis1_id = opt_entity_ref(&rec, 0)?;
            let axis2_id = opt_entity_ref(&rec, 1)?;
            let origin_id = req_entity_ref(&rec, 2)?;
            let scale1 = opt_real(&rec, 3)?.unwrap_or(1.0);
            let axis3_id = opt_entity_ref(&rec, 4)?;
            let is_nonuniform = rec.type_name == "IFCCARTESIANTRANSFORMATIONOPERATOR3DNONUNIFORM";
            let (scale2, scale3) = if is_nonuniform {
                (
                    opt_real(&rec, 5)?.unwrap_or(scale1),
                    opt_real(&rec, 6)?.unwrap_or(scale1),
                )
            } else {
                (scale1, scale1)
            };
            validate_transform_scales(rec.id, &rec.type_name, [scale1, scale2, scale3])?;

            let raw_origin = read_cartesian_point(reader, rec.id, origin_id)?;
            let origin_m = [
                raw_origin[0] * length_to_meters,
                raw_origin[1] * length_to_meters,
                raw_origin[2] * length_to_meters,
            ];

            let u3 = match axis3_id {
                Some(id) => read_direction(reader, rec.id, id)?,
                None => [0.0, 0.0, 1.0],
            };
            let d1 = match axis1_id {
                Some(id) => read_direction(reader, rec.id, id)?,
                None => default_ref_dir(u3),
            };
            let dot13 = dot3(d1, u3);
            let u1 = normalize3([
                d1[0] - dot13 * u3[0],
                d1[1] - dot13 * u3[1],
                d1[2] - dot13 * u3[2],
            ])
            .ok_or_else(|| {
                invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "Axis1 and Axis3 must not be collinear",
                )
            })?;

            let u2 = match axis2_id {
                Some(id) => {
                    let d2 = read_direction(reader, rec.id, id)?;
                    let dot23 = dot3(d2, u3);
                    let dot21 = dot3(d2, u1);
                    normalize3([
                        d2[0] - dot23 * u3[0] - dot21 * u1[0],
                        d2[1] - dot23 * u3[1] - dot21 * u1[1],
                        d2[2] - dot23 * u3[2] - dot21 * u1[2],
                    ])
                    .ok_or_else(|| {
                        invalid_geom(
                            rec.id,
                            &rec.type_name,
                            "Axis2 is linearly dependent on Axis1 and Axis3",
                        )
                    })?
                }
                None => {
                    let c = cross3(u3, u1);
                    normalize3(c).unwrap_or(c)
                }
            };

            Ok([
                u1[0] * scale1,
                u1[1] * scale1,
                u1[2] * scale1,
                0.0,
                u2[0] * scale2,
                u2[1] * scale2,
                u2[2] * scale2,
                0.0,
                u3[0] * scale3,
                u3[1] * scale3,
                u3[2] * scale3,
                0.0,
                origin_m[0],
                origin_m[1],
                origin_m[2],
                1.0,
            ])
        }
        "IFCCARTESIANTRANSFORMATIONOPERATOR2D"
        | "IFCCARTESIANTRANSFORMATIONOPERATOR2DNONUNIFORM" => {
            let axis1_id = opt_entity_ref(&rec, 0)?;
            let axis2_id = opt_entity_ref(&rec, 1)?;
            let origin_id = req_entity_ref(&rec, 2)?;
            let scale1 = opt_real(&rec, 3)?.unwrap_or(1.0);
            let scale2 = if rec.type_name == "IFCCARTESIANTRANSFORMATIONOPERATOR2DNONUNIFORM" {
                opt_real(&rec, 4)?.unwrap_or(scale1)
            } else {
                scale1
            };
            validate_transform_scales(rec.id, &rec.type_name, [scale1, scale2, 1.0])?;

            let raw_origin = read_cartesian_point_2d(reader, rec.id, origin_id)?;
            let origin_m = [
                raw_origin[0] * length_to_meters,
                raw_origin[1] * length_to_meters,
            ];

            let u1 = match axis1_id {
                Some(id) => {
                    let d = read_direction(reader, rec.id, id)?;
                    let n = d[0].hypot(d[1]);
                    if !n.is_finite() || n <= DIR_EPS {
                        return Err(invalid_geom(rec.id, &rec.type_name, "zero 2D Axis1"));
                    }
                    [d[0] / n, d[1] / n]
                }
                None => [1.0, 0.0],
            };
            let u2 = match axis2_id {
                Some(id) => {
                    let d = read_direction(reader, rec.id, id)?;
                    let dot = d[0] * u1[0] + d[1] * u1[1];
                    let perp = [d[0] - dot * u1[0], d[1] - dot * u1[1]];
                    let n = perp[0].hypot(perp[1]);
                    if !n.is_finite() || n <= DIR_EPS {
                        return Err(invalid_geom(
                            rec.id,
                            &rec.type_name,
                            "2D Axis2 is collinear with Axis1",
                        ));
                    }
                    [perp[0] / n, perp[1] / n]
                }
                None => [-u1[1], u1[0]],
            };

            Ok([
                u1[0] * scale1,
                u1[1] * scale1,
                0.0,
                0.0,
                u2[0] * scale2,
                u2[1] * scale2,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                origin_m[0],
                origin_m[1],
                0.0,
                1.0,
            ])
        }
        _ => Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected IfcCartesianTransformationOperator",
        )),
    }
}

fn validate_transform_scales(
    entity_id: u64,
    entity_type: &str,
    scales: [f64; 3],
) -> Result<(), GeomError> {
    for s in scales {
        if !s.is_finite() || s.abs() <= DIR_EPS {
            return Err(invalid_geom(
                entity_id,
                entity_type,
                "transformation scale must be finite and non-zero",
            ));
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !len.is_finite() || len <= DIR_EPS {
        return None;
    }
    Some([v[0] / len, v[1] / len, v[2] / len])
}

#[inline]
pub(crate) fn mul_mat4(a: [f64; 16], b: [f64; 16]) -> [f64; 16] {
    let mut c = [0.0_f64; 16];
    for col in 0..4 {
        let b0 = b[col * 4];
        let b1 = b[col * 4 + 1];
        let b2 = b[col * 4 + 2];
        let b3 = b[col * 4 + 3];
        for row in 0..4 {
            c[col * 4 + row] = a[row] * b0 + a[4 + row] * b1 + a[8 + row] * b2 + a[12 + row] * b3;
        }
    }
    c
}

#[inline]
pub(crate) fn inverse_rigid_mat4(m: [f64; 16]) -> [f64; 16] {
    let x = [m[0], m[1], m[2]];
    let y = [m[4], m[5], m[6]];
    let z = [m[8], m[9], m[10]];
    let t = [m[12], m[13], m[14]];
    let tx = -dot3(x, t);
    let ty = -dot3(y, t);
    let tz = -dot3(z, t);
    [
        x[0], y[0], z[0], 0.0, //
        x[1], y[1], z[1], 0.0, //
        x[2], y[2], z[2], 0.0, //
        tx, ty, tz, 1.0,
    ]
}

#[inline]
pub(crate) fn transform_point3(m: [f64; 16], p: [f64; 3]) -> [f64; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

#[inline]
pub(crate) fn det3_mat4(m: [f64; 16]) -> f64 {
    let c0 = [m[0], m[1], m[2]];
    let c1 = [m[4], m[5], m[6]];
    let c2 = [m[8], m[9], m[10]];
    dot3(c0, cross3(c1, c2))
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
pub(crate) fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d).sqrt()
}

#[inline]
pub(crate) fn orthonormal_basis_from_normal(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_vec = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalize3(cross3(ref_vec, n)).unwrap_or([1.0, 0.0, 0.0]);
    let v = normalize3(cross3(n, u)).unwrap_or([0.0, 1.0, 0.0]);
    (u, v)
}

#[inline]
pub(crate) fn rodrigues_rotate(v: [f64; 3], unit_axis: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let k_cross_v = cross3(unit_axis, v);
    let k_dot_v = dot3(unit_axis, v);
    [
        v[0] * c + k_cross_v[0] * s + unit_axis[0] * k_dot_v * (1.0 - c),
        v[1] * c + k_cross_v[1] * s + unit_axis[1] * k_dot_v * (1.0 - c),
        v[2] * c + k_cross_v[2] * s + unit_axis[2] * k_dot_v * (1.0 - c),
    ]
}

pub(crate) fn read_axis1_placement<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    axis1_id: u64,
    length_to_meters: f64,
) -> Result<([f64; 3], [f64; 3]), GeomError> {
    let rec = reader.read_simple(source_id, axis1_id)?;
    if rec.type_name != "IFCAXIS1PLACEMENT" {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "expected IfcAxis1Placement",
        ));
    }
    let loc_id = req_entity_ref(&rec, 0)?;
    let axis_dir_id = opt_entity_ref(&rec, 1)?;
    let raw_loc = read_cartesian_point(reader, rec.id, loc_id)?;
    let origin_m = scale3(raw_loc, length_to_meters);
    let dir = match axis_dir_id {
        Some(id) => read_direction(reader, rec.id, id)?,
        None => [0.0, 0.0, 1.0],
    };
    Ok((origin_m, dir))
}

pub(crate) fn read_plane<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    plane_id: u64,
    length_to_meters: f64,
) -> Result<([f64; 3], [f64; 3]), GeomError> {
    let rec = reader.read_simple(source_id, plane_id)?;
    if rec.type_name != "IFCPLANE" {
        return Err(invalid_geom(rec.id, &rec.type_name, "expected IfcPlane"));
    }
    let pos_id = req_entity_ref(&rec, 0)?;
    let mat = read_axis2_placement_3d(reader, rec.id, pos_id, length_to_meters)?;
    Ok(([mat[12], mat[13], mat[14]], [mat[8], mat[9], mat[10]]))
}

pub(crate) fn read_point_list_3d_m<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    pts_id: u64,
    length_to_meters: f64,
    max_points: usize,
) -> Result<Vec<[f64; 3]>, GeomError> {
    let coords_rec = reader.read_simple(source_id, pts_id)?;
    let coord_list = match coords_rec.type_name.as_str() {
        "IFCCARTESIANPOINTLIST3D" | "IFCCARTESIANPOINTLIST2D" => req_list(&coords_rec, 0)?,
        _ => {
            return Err(invalid_geom(
                coords_rec.id,
                &coords_rec.type_name,
                "expected IfcCartesianPointList3D or IfcCartesianPointList2D",
            ));
        }
    };
    let is_2d = coords_rec.type_name == "IFCCARTESIANPOINTLIST2D";
    if coord_list.len() > max_points {
        return Err(GeomError::LimitExceeded {
            kind: "max_vertices_per_mesh",
            actual: coord_list.len() as u64,
            limit: max_points as u64,
        });
    }

    let mut pts = Vec::with_capacity(coord_list.len());
    for item in coord_list {
        let StepValue::List(coords) = item else {
            return Err(invalid_geom(
                coords_rec.id,
                &coords_rec.type_name,
                "expected coordinate tuple inside CoordList",
            ));
        };
        let expected_len = if is_2d { 2 } else { 3 };
        if coords.len() != expected_len {
            return Err(invalid_geom(
                coords_rec.id,
                &coords_rec.type_name,
                "unexpected coordinate tuple length in CoordList",
            ));
        }
        let x = value_as_real(&coords[0], coords_rec.id, &coords_rec.type_name)? * length_to_meters;
        let y = value_as_real(&coords[1], coords_rec.id, &coords_rec.type_name)? * length_to_meters;
        let z = if is_2d {
            0.0
        } else {
            value_as_real(&coords[2], coords_rec.id, &coords_rec.type_name)? * length_to_meters
        };
        pts.push([x, y, z]);
    }
    Ok(pts)
}

pub(crate) fn parse_pn_index_at(
    rec: &EntityRecord,
    attr_idx: usize,
    num_coords: usize,
) -> Result<Option<Vec<usize>>, GeomError> {
    let Some(val) = rec.args.get(attr_idx) else {
        return Ok(None);
    };
    if matches!(val, StepValue::Null) {
        return Ok(None);
    }
    let StepValue::List(items) = val else {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "PnIndex must be a list of 1-based positive integers",
        ));
    };
    let mut map = Vec::with_capacity(items.len());
    for item in items {
        let raw = value_as_i64(item, rec.id, &rec.type_name)?;
        if raw < 1 || (raw as usize) > num_coords {
            return Err(GeomError::IndexOutOfBounds {
                entity_id: rec.id,
                index: raw,
                len: num_coords,
            });
        }
        map.push((raw - 1) as usize);
    }
    Ok(Some(map))
}

pub(crate) fn resolve_face_index(
    entity_id: u64,
    raw_1based: i64,
    num_coords: usize,
    pn_map: Option<&[usize]>,
) -> Result<u32, GeomError> {
    if let Some(map) = pn_map {
        if raw_1based < 1 || (raw_1based as usize) > map.len() {
            return Err(GeomError::IndexOutOfBounds {
                entity_id,
                index: raw_1based,
                len: map.len(),
            });
        }
        let resolved = map[(raw_1based - 1) as usize];
        return u32::try_from(resolved).map_err(|_| GeomError::IndexOutOfBounds {
            entity_id,
            index: resolved as i64,
            len: num_coords,
        });
    }

    if raw_1based < 1 || (raw_1based as usize) > num_coords {
        return Err(GeomError::IndexOutOfBounds {
            entity_id,
            index: raw_1based,
            len: num_coords,
        });
    }
    u32::try_from(raw_1based - 1).map_err(|_| GeomError::IndexOutOfBounds {
        entity_id,
        index: raw_1based,
        len: num_coords,
    })
}
