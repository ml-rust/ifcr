use std::io::{Read, Seek};

use ifcr_step::{EntityIndex, ScanLimits};

use crate::error::SchemaError;
use crate::step_access::{
    EntityReader, check_ref_exists, opt_entity_ref, opt_real, opt_string, req_entity_ref, req_real,
};
use crate::units::{UnitContext, resolve_length_unit_entity};

const AXIS_EPS: f64 = 1e-12;

/// Target projected coordinate reference system extracted from `IfcProjectedCRS`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedCrs {
    /// STEP `#id` of the `IfcProjectedCRS` entity.
    pub entity_id: u64,
    /// Optional CRS name (for example, `"EPSG:3375"`).
    pub name: Option<String>,
    /// Optional CRS description.
    pub description: Option<String>,
    /// Optional geodetic datum identifier (for example, `"GDM2000"`).
    pub geodetic_datum: Option<String>,
    /// Optional vertical datum identifier.
    pub vertical_datum: Option<String>,
    /// Optional map projection name (for example, `"RSO"`).
    pub map_projection: Option<String>,
    /// Optional map zone identifier.
    pub map_zone: Option<String>,
    /// Conversion factor from `MapUnit` into meters (`1.0` when `MapUnit` is omitted).
    pub map_unit_to_meters: f64,
}

/// 2D Helmert transformation and vertical offset extracted from `IfcMapConversion`.
#[derive(Debug, Clone, PartialEq)]
pub struct MapConversion {
    /// STEP `#id` of the `IfcMapConversion` entity.
    pub entity_id: u64,
    /// STEP `#id` of `SourceCRS` (typically `IfcGeometricRepresentationContext`).
    pub source_crs_id: u64,
    /// STEP `#id` of `TargetCRS` (`IfcProjectedCRS`).
    pub target_crs_id: u64,
    /// Easting of the local origin in `MapUnit`.
    pub eastings: f64,
    /// Northing of the local origin in `MapUnit`.
    pub northings: f64,
    /// Additive vertical offset of the local origin in `MapUnit` (not scaled by `scale`).
    pub orthogonal_height: f64,
    /// Local X-axis abscissa in the map CRS (`XAxisAbscissa`).
    pub x_axis_abscissa: f64,
    /// Local X-axis ordinate in the map CRS (`XAxisOrdinate`).
    pub x_axis_ordinate: f64,
    /// Combined planimetric scale factor applied to `(X, Y)` only (`Scale`).
    pub scale: f64,
}

/// IFC4 / IFC4.3 georeferencing context supporting exact `f64` 2D Helmert forward
/// (`local_to_map`) and inverse (`map_to_local`) coordinate transforms.
#[derive(Debug, Clone, PartialEq)]
pub struct Georeferencing {
    /// Target projected coordinate reference system (`IfcProjectedCRS`).
    pub projected_crs: ProjectedCrs,
    /// Planimetric Helmert and vertical offset parameters (`IfcMapConversion`).
    pub map_conversion: MapConversion,
    /// Conversion factor from local engineering model units into meters.
    pub local_to_meters: f64,
}

impl Georeferencing {
    /// Validates parameters and constructs a [`Georeferencing`] transform.
    pub fn new(
        projected_crs: ProjectedCrs,
        map_conversion: MapConversion,
        local_to_meters: f64,
    ) -> Result<Self, SchemaError> {
        if !local_to_meters.is_finite() || local_to_meters <= 0.0 {
            return Err(SchemaError::InvalidCrs {
                entity_id: map_conversion.entity_id,
                detail: "local_to_meters must be finite and positive",
            });
        }
        if !projected_crs.map_unit_to_meters.is_finite() || projected_crs.map_unit_to_meters <= 0.0
        {
            return Err(SchemaError::InvalidCrs {
                entity_id: projected_crs.entity_id,
                detail: "map_unit_to_meters must be finite and positive",
            });
        }
        if !map_conversion.eastings.is_finite()
            || !map_conversion.northings.is_finite()
            || !map_conversion.orthogonal_height.is_finite()
        {
            return Err(SchemaError::InvalidCrs {
                entity_id: map_conversion.entity_id,
                detail: "map conversion translation offsets must be finite",
            });
        }
        if !map_conversion.scale.is_finite() || map_conversion.scale <= 0.0 {
            return Err(SchemaError::InvalidCrs {
                entity_id: map_conversion.entity_id,
                detail: "IfcMapConversion Scale must be finite and positive",
            });
        }
        let norm = map_conversion
            .x_axis_abscissa
            .hypot(map_conversion.x_axis_ordinate);
        if !norm.is_finite() || norm <= AXIS_EPS {
            return Err(SchemaError::InvalidCrs {
                entity_id: map_conversion.entity_id,
                detail: "IfcMapConversion (XAxisAbscissa, XAxisOrdinate) must be non-zero",
            });
        }
        Ok(Self {
            projected_crs,
            map_conversion,
            local_to_meters,
        })
    }

    #[inline]
    fn helmert_params(&self) -> (f64, f64, f64, f64) {
        let mc = &self.map_conversion;
        let unit_ratio = self.local_to_meters / self.projected_crs.map_unit_to_meters;
        let norm = mc.x_axis_abscissa.hypot(mc.x_axis_ordinate);
        let u = mc.x_axis_abscissa / norm;
        let v = mc.x_axis_ordinate / norm;
        let k = mc.scale * unit_ratio;
        (unit_ratio, u, v, k)
    }

    /// Transforms local engineering coordinates `[x, y, z]` (in model length units) into
    /// projected map coordinates `[easting, northing, elevation]` (in `MapUnit`).
    ///
    /// Applies unit scaling `local_to_meters / map_unit_to_meters`, planimetric 2D Helmert
    /// rotation and `Scale` to `(x, y)`, and additive `OrthogonalHeight` (unscaled by
    /// planimetric `Scale`) to `z`.
    #[must_use]
    pub fn local_to_map(&self, local: [f64; 3]) -> [f64; 3] {
        let mc = &self.map_conversion;
        let (unit_ratio, u, v, k) = self.helmert_params();

        let e = mc.eastings + k * (u * local[0] - v * local[1]);
        let n = mc.northings + k * (v * local[0] + u * local[1]);
        let h = mc.orthogonal_height + unit_ratio * local[2];
        [e, n, h]
    }

    /// Transforms projected map coordinates `[easting, northing, elevation]` (in `MapUnit`)
    /// back into local engineering coordinates `[x, y, z]` (in model length units).
    #[must_use]
    pub fn map_to_local(&self, map: [f64; 3]) -> [f64; 3] {
        let mc = &self.map_conversion;
        let (unit_ratio, u, v, k) = self.helmert_params();

        let de = map[0] - mc.eastings;
        let dn = map[1] - mc.northings;
        let dh = map[2] - mc.orthogonal_height;

        let x = (u * de + v * dn) / k;
        let y = (-v * de + u * dn) / k;
        let z = dh / unit_ratio;
        [x, y, z]
    }
}

/// Extracts [`Georeferencing`] (`IfcMapConversion` + `IfcProjectedCRS`) from an in-memory STEP
/// byte slice and its [`EntityIndex`], resolving `UnitContext` internally.
///
/// Returns `Ok(None)` when the model contains no `IfcMapConversion`.
pub fn extract_georeferencing_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    limits: &ScanLimits,
) -> Result<Option<Georeferencing>, SchemaError> {
    let units = UnitContext::from_bytes(bytes, index, limits)?;
    extract_georeferencing_with_units_bytes(bytes, index, &units, limits)
}

/// Extracts [`Georeferencing`] (`IfcMapConversion` + `IfcProjectedCRS`) from a seekable STEP
/// stream and its [`EntityIndex`], resolving `UnitContext` internally.
///
/// Returns `Ok(None)` when the model contains no `IfcMapConversion`.
pub fn extract_georeferencing_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    limits: &ScanLimits,
) -> Result<Option<Georeferencing>, SchemaError> {
    let units = UnitContext::from_reader(reader, index, limits)?;
    extract_georeferencing_with_units_reader(reader, index, &units, limits)
}

/// Extracts [`Georeferencing`] from an in-memory STEP byte slice using a pre-resolved
/// [`UnitContext`].
pub fn extract_georeferencing_with_units_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    units: &UnitContext,
    limits: &ScanLimits,
) -> Result<Option<Georeferencing>, SchemaError> {
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    extract_georeferencing_impl(&mut reader, units.length_to_meters)
}

/// Extracts [`Georeferencing`] from a seekable STEP stream using a pre-resolved [`UnitContext`].
pub fn extract_georeferencing_with_units_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    units: &UnitContext,
    limits: &ScanLimits,
) -> Result<Option<Georeferencing>, SchemaError> {
    let mut ent_reader = EntityReader::from_reader(reader, index, limits);
    extract_georeferencing_impl(&mut ent_reader, units.length_to_meters)
}

fn extract_georeferencing_impl<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    local_to_meters: f64,
) -> Result<Option<Georeferencing>, SchemaError> {
    let Some(mc_tid) = reader.index.types.id_of("IFCMAPCONVERSION") else {
        return Ok(None);
    };

    let mc_slot = reader
        .index
        .type_ids()
        .iter()
        .position(|&tid| tid == mc_tid);
    let Some(slot) = mc_slot else {
        return Ok(None);
    };

    let mc_rec = reader.read_simple_slot(slot)?;
    let source_crs_id = req_entity_ref(&mc_rec, 0)?;
    check_ref_exists(reader.index, mc_rec.id, source_crs_id)?;

    let target_crs_id = req_entity_ref(&mc_rec, 1)?;
    let crs_rec = reader.read_simple(mc_rec.id, target_crs_id)?;
    if crs_rec.type_name != "IFCPROJECTEDCRS" {
        return Err(SchemaError::InvalidCrs {
            entity_id: crs_rec.id,
            detail: "IfcMapConversion TargetCRS must reference an IfcProjectedCRS",
        });
    }

    let eastings = req_real(&mc_rec, 2)?;
    let northings = req_real(&mc_rec, 3)?;
    let orthogonal_height = req_real(&mc_rec, 4)?;
    let opt_abscissa = opt_real(&mc_rec, 5)?;
    let opt_ordinate = opt_real(&mc_rec, 6)?;
    let (x_axis_abscissa, x_axis_ordinate) = match (opt_abscissa, opt_ordinate) {
        (None, None) => (1.0, 0.0),
        (Some(a), None) => (a, 0.0),
        (None, Some(b)) => (0.0, b),
        (Some(a), Some(b)) => (a, b),
    };
    let scale = opt_real(&mc_rec, 7)?.unwrap_or(1.0);

    let map_conversion = MapConversion {
        entity_id: mc_rec.id,
        source_crs_id,
        target_crs_id,
        eastings,
        northings,
        orthogonal_height,
        x_axis_abscissa,
        x_axis_ordinate,
        scale,
    };

    let map_unit_to_meters = match opt_entity_ref(&crs_rec, 6)? {
        Some(unit_id) => resolve_length_unit_entity(reader, crs_rec.id, unit_id)?,
        None => 1.0,
    };

    let projected_crs = ProjectedCrs {
        entity_id: crs_rec.id,
        name: opt_string(&crs_rec, 0)?.map(str::to_owned),
        description: opt_string(&crs_rec, 1)?.map(str::to_owned),
        geodetic_datum: opt_string(&crs_rec, 2)?.map(str::to_owned),
        vertical_datum: opt_string(&crs_rec, 3)?.map(str::to_owned),
        map_projection: opt_string(&crs_rec, 4)?.map(str::to_owned),
        map_zone: opt_string(&crs_rec, 5)?.map(str::to_owned),
        map_unit_to_meters,
    };

    Georeferencing::new(projected_crs, map_conversion, local_to_meters).map(Some)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use ifcr_step::{ScanLimits, index_bytes};

    use super::{extract_georeferencing_bytes, extract_georeferencing_reader};
    use crate::error::SchemaError;

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('crs.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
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
    fn resolves_malaysian_gdm2000_rso_epsg3375_mm_to_meters_round_trip()
    -> Result<(), Box<dyn std::error::Error>> {
        // Local coordinates in millimeters, EPSG:3375 map coordinates in meters.
        let step = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'KL Tower Site', $, $, $, $, (#10), #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., .MILLI., .METRE.);\n",
            "#4 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n",
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, #11, $);\n",
            "#11 = IFCAXIS2PLACEMENT3D(#12, $, $);\n",
            "#12 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#20 = IFCPROJECTEDCRS('EPSG:3375', 'GDM2000 / Peninsula RSO', 'GDM2000', 'NGVD', 'RSO', 'Peninsular Malaysia', #4);\n",
            "#21 = IFCMAPCONVERSION(#10, #20, 415230.5, 348910.25, 42.125, 0.8660254037844386, 0.5, 0.99984);\n",
        ));

        let limits = ScanLimits::default();
        let index = index_bytes(&step, &limits)?;
        let geo_b = extract_georeferencing_bytes(&step, &index, &limits)?.ok_or("missing geo")?;
        let geo_r = extract_georeferencing_reader(&mut Cursor::new(&step), &index, &limits)?
            .ok_or("missing geo reader")?;
        assert_eq!(geo_b, geo_r);

        assert_eq!(geo_b.projected_crs.name.as_deref(), Some("EPSG:3375"));
        assert_eq!(
            geo_b.projected_crs.geodetic_datum.as_deref(),
            Some("GDM2000")
        );
        assert_eq!(geo_b.projected_crs.map_projection.as_deref(), Some("RSO"));
        assert!((geo_b.local_to_meters - 0.001).abs() < 1e-15);
        assert!((geo_b.projected_crs.map_unit_to_meters - 1.0).abs() < 1e-15);

        // Local origin (0, 0, 0) maps directly to (Eastings, Northings, OrthogonalHeight).
        let origin_map = geo_b.local_to_map([0.0, 0.0, 0.0]);
        assert!((origin_map[0] - 415_230.5).abs() < 1e-12);
        assert!((origin_map[1] - 348_910.25).abs() < 1e-12);
        assert!((origin_map[2] - 42.125).abs() < 1e-12);

        // Analytical check on OrthogonalHeight NOT scaled by planimetric Scale (0.99984):
        // local = (10_000 mm, 0 mm, 5_000 mm) = (10 m, 0 m, 5 m).
        let pt_local = [10_000.0, -4_000.0, 5_000.0];
        let mapped = geo_b.local_to_map(pt_local);
        let expected_h = 42.125 + 5.0; // NOT 42.125 + 5.0 * 0.99984!
        assert!((mapped[2] - expected_h).abs() < 1e-12);

        let cos_30 = 3.0_f64.sqrt() * 0.5;
        let sin_30 = 0.5_f64;
        let k = 0.99984 * 0.001;
        let expected_e = 415_230.5 + k * (cos_30 * pt_local[0] - sin_30 * pt_local[1]);
        let expected_n = 348_910.25 + k * (sin_30 * pt_local[0] + cos_30 * pt_local[1]);
        assert!((mapped[0] - expected_e).abs() < 1e-9);
        assert!((mapped[1] - expected_n).abs() < 1e-9);

        // Forward -> inverse -> forward round-trip < 1e-9 m in map units and < 1e-9 m in local units.
        let back_local = geo_b.map_to_local(mapped);
        for (a, b) in back_local.iter().zip(pt_local.iter()) {
            let err_meters = (a - b).abs() * geo_b.local_to_meters;
            assert!(err_meters < 1e-9, "local round-trip error {err_meters} m");
        }
        let round_trip_map = geo_b.local_to_map(back_local);
        for (a, b) in round_trip_map.iter().zip(mapped.iter()) {
            let err = (a - b).abs();
            assert!(err < 1e-9, "map round-trip error {err} m");
        }

        Ok(())
    }

    #[test]
    fn rejects_zero_axis_vector_and_returns_none_when_absent()
    -> Result<(), Box<dyn std::error::Error>> {
        let limits = ScanLimits::default();

        // No IfcMapConversion -> Ok(None).
        let step_none =
            wrap_step("#1 = IFCPROJECT('0000000000000000000001', $, 'Plain', $, $, $, $, $, $);\n");
        let idx_none = index_bytes(&step_none, &limits)?;
        assert_eq!(
            extract_georeferencing_bytes(&step_none, &idx_none, &limits)?,
            None
        );

        // Zero (XAxisAbscissa, XAxisOrdinate) vector -> Err(InvalidCrs).
        let step_zero = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#20 = IFCPROJECTEDCRS('EPSG:3375', $, 'GDM2000', $, 'RSO', $, $);\n",
            "#21 = IFCMAPCONVERSION(#10, #20, 415000., 348000., 10., 0., 0., 1.);\n",
        ));
        let idx_zero = index_bytes(&step_zero, &limits)?;
        assert!(matches!(
            extract_georeferencing_bytes(&step_zero, &idx_zero, &limits),
            Err(SchemaError::InvalidCrs { .. })
        ));

        Ok(())
    }
}
