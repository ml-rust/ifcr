use ifcr_schema::{NO_PARENT, PlacementTable};
use numr::dtype::DType;
use numr::ops::{IndexingOps, MatmulOps, ScalarOps, ShapeOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::error::GeomError;
use crate::step_io::IDENTITY_MAT4;

/// WebGPU limits `dispatch_workgroups(..., z)` to 65,535 workgroups along Z.
const WGPU_MAX_BATCH_Z: usize = 65_535;

const IDENTITY_MAT4_F32: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

/// Evaluates column-major world 4x4 placement matrices in meters on `R`.
///
/// Equivalent to [`eval_world_matrices_shifted`] with `origin_shift_m = [0.0; 3]`.
pub fn eval_world_matrices<R: Runtime<DType = DType>>(
    client: &R::Client,
    table: &PlacementTable,
    dtype: DType,
) -> Result<Tensor<R>, GeomError>
where
    R::Client: TensorOps<R> + ScalarOps<R>,
{
    eval_world_matrices_shifted(client, table, [0.0; 3], dtype)
}

/// Evaluates column-major world 4x4 placement matrices in meters on `R`, subtracting
/// `origin_shift_m` from root translations in `f64` before narrowing to `dtype`.
///
/// Each column-major `[f64; 16]` matrix `M` stored row-major as a `[4, 4]` tensor equals `M^T`,
/// so `Tensor(local) @ Tensor(parent) == (parent * local)^T == Tensor(parent * local)` with zero
/// transposes. Batched 4x4 matmuls are chunked at `65_535` along dim 0 for WebGPU compatibility.
pub fn eval_world_matrices_shifted<R: Runtime<DType = DType>>(
    client: &R::Client,
    table: &PlacementTable,
    origin_shift_m: [f64; 3],
    dtype: DType,
) -> Result<Tensor<R>, GeomError>
where
    R::Client: TensorOps<R> + ScalarOps<R>,
{
    if !origin_shift_m.iter().all(|v| v.is_finite()) {
        return Err(GeomError::InvalidGeometry {
            entity_id: 0,
            entity_type: "PLACEMENT".to_owned(),
            detail: "origin_shift_m components must be finite",
        });
    }
    validate_float_compute_dtype::<R>(dtype)?;

    let n = table.len();
    if table.parent_slot.len() != n || table.local_matrices.len() != n {
        return Err(GeomError::InvalidGeometry {
            entity_id: 0,
            entity_type: "PLACEMENT".to_owned(),
            detail: "PlacementTable column lengths do not match",
        });
    }
    if n == 0 {
        return Ok(Tensor::<R>::empty(&[0, 4, 4], dtype, client.device())?);
    }
    if i32::try_from(n).is_err() {
        return Err(GeomError::LimitExceeded {
            kind: "placement_nodes",
            actual: n as u64,
            limit: i32::MAX as u64,
        });
    }

    let local_tensor = upload_shifted_locals::<R>(client, table, origin_shift_m, dtype)?;
    let mut world = local_tensor.clone();

    for window in table.level_offsets.windows(2).skip(1) {
        let start = window[0] as usize;
        let end = window[1] as usize;
        if start >= end {
            continue;
        }
        let Some(level_slots) = table.topo_order.get(start..end) else {
            continue;
        };
        if level_slots.is_empty() {
            continue;
        }

        let mut child_indices = Vec::with_capacity(level_slots.len());
        let mut parent_indices = Vec::with_capacity(level_slots.len());
        for &slot_u32 in level_slots {
            let slot = slot_u32 as usize;
            if slot >= n {
                return Err(GeomError::IndexOutOfBounds {
                    entity_id: 0,
                    index: i64::from(slot_u32),
                    len: n,
                });
            }
            let parent = table.parent_slot[slot];
            if parent == NO_PARENT {
                continue;
            }
            if (parent as usize) >= n {
                return Err(GeomError::IndexOutOfBounds {
                    entity_id: table.entity_ids.get(slot).copied().unwrap_or(0),
                    index: i64::from(parent),
                    len: n,
                });
            }
            child_indices.push(slot as i32);
            parent_indices.push(parent as i32);
        }

        if child_indices.is_empty() {
            continue;
        }

        let len = child_indices.len();
        let child_idx = Tensor::<R>::from_slice(&child_indices, &[len], client.device())?;
        let parent_idx = Tensor::<R>::from_slice(&parent_indices, &[len], client.device())?;

        let locals = client.index_select(&local_tensor, 0, &child_idx)?;
        let parents = client.index_select(&world, 0, &parent_idx)?;
        let updated = chunked_batched_matmul(client, &locals, &parents)?;
        world = client.index_put(&world, 0, &child_idx, &updated)?;
    }

    Ok(world)
}

/// Gathers per-element `[K, 4, 4]` world matrices from `[P, 4, 4]` `world_matrices` using
/// `placement_slots`, substituting identity matrices for [`NO_PARENT`] entries.
pub fn eval_product_matrices<R: Runtime<DType = DType>>(
    client: &R::Client,
    world_matrices: &Tensor<R>,
    placement_slots: &[u32],
) -> Result<Tensor<R>, GeomError>
where
    R::Client: TensorOps<R> + ScalarOps<R>,
{
    let shape = world_matrices.shape();
    if shape.len() != 3 || shape[1] != 4 || shape[2] != 4 {
        return Err(GeomError::InvalidGeometry {
            entity_id: 0,
            entity_type: "PLACEMENT".to_owned(),
            detail: "world_matrices must have shape [P, 4, 4]",
        });
    }
    let dtype = world_matrices.dtype();
    validate_float_compute_dtype::<R>(dtype)?;

    let k = placement_slots.len();
    if k == 0 {
        return Ok(Tensor::<R>::empty(&[0, 4, 4], dtype, client.device())?);
    }

    let p = shape[0];
    let p_i32 = i32::try_from(p).map_err(|_| GeomError::LimitExceeded {
        kind: "placement_nodes",
        actual: p as u64,
        limit: i32::MAX as u64,
    })?;

    let mut has_unplaced = false;
    let mut has_placed = false;
    let mut indices = Vec::with_capacity(k);
    for &slot in placement_slots {
        if slot == NO_PARENT {
            has_unplaced = true;
            indices.push(p_i32);
        } else {
            let slot_usize = slot as usize;
            if slot_usize >= p {
                return Err(GeomError::IndexOutOfBounds {
                    entity_id: 0,
                    index: i64::from(slot),
                    len: p,
                });
            }
            has_placed = true;
            indices.push(slot as i32);
        }
    }

    if !has_unplaced {
        let idx_t = Tensor::<R>::from_slice(&indices, &[k], client.device())?;
        return Ok(client.index_select(world_matrices, 0, &idx_t)?);
    }

    let identity = upload_identity_mat4::<R>(client, dtype)?;
    if !has_placed {
        indices.fill(0);
        let idx_t = Tensor::<R>::from_slice(&indices, &[k], client.device())?;
        return Ok(client.index_select(&identity, 0, &idx_t)?);
    }

    let extended = client.cat(&[world_matrices, &identity], 0)?;
    let idx_t = Tensor::<R>::from_slice(&indices, &[k], client.device())?;
    Ok(client.index_select(&extended, 0, &idx_t)?)
}

pub(crate) fn validate_float_compute_dtype<R: Runtime<DType = DType>>(
    dtype: DType,
) -> Result<(), GeomError> {
    if !matches!(dtype, DType::F32 | DType::F64) || !R::computes_float_dtype(dtype) {
        return Err(GeomError::UnsupportedDType {
            dtype,
            runtime: R::name(),
        });
    }
    Ok(())
}

#[inline]
fn shifted_local_mat(raw: &[f64; 16], is_root: bool, origin_shift_m: [f64; 3]) -> [f64; 16] {
    let mut mat = *raw;
    if is_root {
        mat[12] -= origin_shift_m[0];
        mat[13] -= origin_shift_m[1];
        mat[14] -= origin_shift_m[2];
    }
    mat
}

fn upload_shifted_locals<R: Runtime<DType = DType>>(
    client: &R::Client,
    table: &PlacementTable,
    origin_shift_m: [f64; 3],
    dtype: DType,
) -> Result<Tensor<R>, GeomError>
where
    R::Client: TensorOps<R>,
{
    let n = table.len();
    match dtype {
        DType::F64 => {
            let mut flat = Vec::with_capacity(n * 16);
            for (slot, raw) in table.local_matrices.iter().enumerate() {
                let mat =
                    shifted_local_mat(raw, table.parent_slot[slot] == NO_PARENT, origin_shift_m);
                flat.extend_from_slice(&mat);
            }
            Ok(Tensor::<R>::from_slice(&flat, &[n, 4, 4], client.device())?)
        }
        DType::F32 => {
            let mut flat = Vec::with_capacity(n * 16);
            for (slot, raw) in table.local_matrices.iter().enumerate() {
                let mat =
                    shifted_local_mat(raw, table.parent_slot[slot] == NO_PARENT, origin_shift_m);
                for &v in &mat {
                    flat.push(v as f32);
                }
            }
            Ok(Tensor::<R>::from_slice(&flat, &[n, 4, 4], client.device())?)
        }
        _ => Err(GeomError::UnsupportedDType {
            dtype,
            runtime: R::name(),
        }),
    }
}

fn upload_identity_mat4<R: Runtime<DType = DType>>(
    client: &R::Client,
    dtype: DType,
) -> Result<Tensor<R>, GeomError>
where
    R::Client: TensorOps<R>,
{
    match dtype {
        DType::F64 => Ok(Tensor::<R>::from_slice(
            &IDENTITY_MAT4,
            &[1, 4, 4],
            client.device(),
        )?),
        DType::F32 => Ok(Tensor::<R>::from_slice(
            &IDENTITY_MAT4_F32,
            &[1, 4, 4],
            client.device(),
        )?),
        _ => Err(GeomError::UnsupportedDType {
            dtype,
            runtime: R::name(),
        }),
    }
}

fn chunked_batched_matmul<R: Runtime<DType = DType>>(
    client: &R::Client,
    a: &Tensor<R>,
    b: &Tensor<R>,
) -> Result<Tensor<R>, GeomError>
where
    R::Client: TensorOps<R>,
{
    let batch = a.shape().first().copied().unwrap_or(0);
    if batch <= WGPU_MAX_BATCH_Z {
        return Ok(client.matmul(a, b)?);
    }

    let mut chunks = Vec::with_capacity(batch.div_ceil(WGPU_MAX_BATCH_Z));
    let mut start = 0usize;
    while start < batch {
        let len = (batch - start).min(WGPU_MAX_BATCH_Z);
        let a_chunk = a.narrow(0, start, len)?;
        let b_chunk = b.narrow(0, start, len)?;
        chunks.push(client.matmul(&a_chunk, &b_chunk)?);
        start += len;
    }
    let refs: Vec<&Tensor<R>> = chunks.iter().collect();
    Ok(client.cat(&refs, 0)?)
}

#[cfg(test)]
mod tests {
    use ifcr_schema::{NO_PARENT, PlacementTable, build_placement_table_bytes};
    use ifcr_step::{ScanLimits, index_bytes};
    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    use super::{eval_product_matrices, eval_world_matrices, eval_world_matrices_shifted};
    use crate::error::GeomError;

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('tr.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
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
    fn empty_and_single_level_parity_f64_f32() -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let limits = ScanLimits::default();

        // Empty table.
        let empty_step = wrap_step("");
        let empty_idx = index_bytes(&empty_step, &limits)?;
        let empty_table = build_placement_table_bytes(&empty_step, &empty_idx, &limits)?;
        assert!(empty_table.is_empty());

        let w64_empty = eval_world_matrices::<CpuRuntime>(&client, &empty_table, DType::F64)?;
        let w32_empty = eval_world_matrices::<CpuRuntime>(&client, &empty_table, DType::F32)?;
        assert_eq!(w64_empty.shape(), &[0, 4, 4]);
        assert_eq!(w32_empty.shape(), &[0, 4, 4]);

        // Single-level roots in millimeters.
        let single_step = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'P', $, $, $, $, $, #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., .MILLI., .METRE.);\n",
            "#10 = IFCCARTESIANPOINT((1000., 2000., 3000.));\n",
            "#11 = IFCDIRECTION((0., 1., 0.));\n",
            "#12 = IFCAXIS2PLACEMENT3D(#10, $, #11);\n",
            "#13 = IFCLOCALPLACEMENT($, #12);\n",
            "#14 = IFCCARTESIANPOINT((-500., 0., 250.));\n",
            "#15 = IFCAXIS2PLACEMENT3D(#14, $, $);\n",
            "#16 = IFCLOCALPLACEMENT($, #15);\n",
        ));
        let single_idx = index_bytes(&single_step, &limits)?;
        let single_table = build_placement_table_bytes(&single_step, &single_idx, &limits)?;
        let cpu_ref = single_table.eval_world_matrices_cpu();

        let t64 = eval_world_matrices::<CpuRuntime>(&client, &single_table, DType::F64)?;
        let got64: Vec<f64> = t64.try_to_vec()?;
        assert_eq!(got64.len(), cpu_ref.len() * 16);
        for (slot, expected) in cpu_ref.iter().enumerate() {
            for c in 0..16 {
                assert!((got64[slot * 16 + c] - expected[c]).abs() < 1e-12);
            }
        }

        let t32 = eval_world_matrices::<CpuRuntime>(&client, &single_table, DType::F32)?;
        let got32: Vec<f32> = t32.try_to_vec()?;
        for (slot, expected) in cpu_ref.iter().enumerate() {
            for c in 0..16 {
                assert!((f64::from(got32[slot * 16 + c]) - expected[c]).abs() < 1e-6);
            }
        }

        Ok(())
    }

    #[test]
    fn three_level_nesting_and_geodetic_origin_shift_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let limits = ScanLimits::default();

        // Geodetic root at (380_000.0 m, 5_600_000.0 m, 120.0 m) in mm, plus 2 child levels.
        let step = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'Geo', $, $, $, $, $, #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., .MILLI., .METRE.);\n",
            "#10 = IFCCARTESIANPOINT((380000000., 5600000000., 120000.));\n",
            "#11 = IFCAXIS2PLACEMENT3D(#10, $, $);\n",
            "#12 = IFCLOCALPLACEMENT($, #11);\n",
            "#20 = IFCCARTESIANPOINT((1250., -750., 500.));\n",
            "#21 = IFCDIRECTION((0., 1., 0.));\n",
            "#22 = IFCAXIS2PLACEMENT3D(#20, $, #21);\n",
            "#23 = IFCLOCALPLACEMENT(#12, #22);\n",
            "#30 = IFCCARTESIANPOINT((3.5, 4.25, 0.));\n",
            "#31 = IFCDIRECTION((0., 0., 1.));\n",
            "#32 = IFCDIRECTION((1., 1., 0.));\n",
            "#33 = IFCAXIS2PLACEMENT3D(#30, #31, #32);\n",
            "#34 = IFCLOCALPLACEMENT(#23, #33);\n",
            "#40 = IFCWALL('0000000000000000000040', $, 'W1', $, $, #34, $);\n",
        ));

        let index = index_bytes(&step, &limits)?;
        let table = build_placement_table_bytes(&step, &index, &limits)?;
        let cpu_world = table.eval_world_matrices_cpu();

        // Exact unshifted F64 parity.
        let t64 = eval_world_matrices::<CpuRuntime>(&client, &table, DType::F64)?;
        let got64: Vec<f64> = t64.try_to_vec()?;
        for (slot, expected) in cpu_world.iter().enumerate() {
            for c in 0..16 {
                assert!((got64[slot * 16 + c] - expected[c]).abs() < 1e-9);
            }
        }

        // Shifted F32 preserves sub-millimeter precision on geodetic coordinates!
        let shift = [380_000.0, 5_600_000.0, 120.0];
        let t32_shifted =
            eval_world_matrices_shifted::<CpuRuntime>(&client, &table, shift, DType::F32)?;
        let got32_shifted: Vec<f32> = t32_shifted.try_to_vec()?;
        for (slot, expected) in cpu_world.iter().enumerate() {
            let mut expected_shifted = *expected;
            expected_shifted[12] -= shift[0];
            expected_shifted[13] -= shift[1];
            expected_shifted[14] -= shift[2];
            for c in 0..16 {
                let err = (f64::from(got32_shifted[slot * 16 + c]) - expected_shifted[c]).abs();
                assert!(err < 1e-6, "slot {slot} col {c}: err={err}");
            }
        }

        // Product matrix gathering including an unplaced NO_PARENT slot.
        let wall_slot = table
            .product_placement_slot(40)
            .ok_or("missing wall slot")?;
        let prod_mats =
            eval_product_matrices::<CpuRuntime>(&client, &t32_shifted, &[wall_slot, NO_PARENT])?;
        assert_eq!(prod_mats.shape(), &[2, 4, 4]);
        let prod_vals: Vec<f32> = prod_mats.try_to_vec()?;
        for c in 0..16 {
            assert!(
                (prod_vals[c] - got32_shifted[wall_slot as usize * 16 + c]).abs() < 1e-7,
                "placed matrix mismatch at {c}"
            );
            let expected_id = if c.is_multiple_of(5) { 1.0 } else { 0.0 };
            assert!((prod_vals[16 + c] - expected_id).abs() < 1e-7);
        }

        Ok(())
    }

    #[test]
    fn rejects_unsupported_dtype_and_skips_empty_levels() -> Result<(), Box<dyn std::error::Error>>
    {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let table = PlacementTable {
            entity_ids: vec![1],
            parent_slot: vec![NO_PARENT],
            local_matrices: vec![[
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                2.0, 3.0, 4.0, 1.0,
            ]],
            topo_order: vec![0],
            level_offsets: vec![0, 1, 1],
            product_placements: Vec::new(),
            length_to_meters: 1.0,
        };

        assert!(matches!(
            eval_world_matrices::<CpuRuntime>(&client, &table, DType::I32),
            Err(GeomError::UnsupportedDType {
                dtype: DType::I32,
                ..
            })
        ));
        assert!(matches!(
            eval_world_matrices::<CpuRuntime>(&client, &table, DType::F16),
            Err(GeomError::UnsupportedDType {
                dtype: DType::F16,
                ..
            })
        ));

        let ok = eval_world_matrices::<CpuRuntime>(&client, &table, DType::F32)?;
        let vals: Vec<f32> = ok.try_to_vec()?;
        assert!((vals[12] - 2.0).abs() < 1e-6);
        assert!((vals[13] - 3.0).abs() < 1e-6);
        assert!((vals[14] - 4.0).abs() < 1e-6);

        Ok(())
    }
}
