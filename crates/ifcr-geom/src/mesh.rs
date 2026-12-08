use std::io::{Read, Seek};

use ifcr_schema::{NO_PARENT, PlacementTable, UnitContext};
use ifcr_step::{
    COMPLEX_TYPE_NAME, EntityIndex, EntityRecord, InverseGraph, ScanLimits, StepValue,
};
use numr::dtype::DType;
use numr::ops::{
    BinaryOps, IndexingOps, ReduceOps, ScalarOps, ScatterReduceOp, ShapeOps, TensorOps,
    TypeConversionOps, UnaryOps, UtilityOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::config::TessellationConfig;
use crate::error::GeomError;
use crate::profile::{SweptProfile2D, read_swept_profile_2d};
use crate::step_io::{
    EntityReader, IDENTITY_MAT4, cross3, invalid_geom, inverse_rigid_mat4, mul_mat4, normalize3,
    opt_entity_ref, opt_string, parse_pn_index_at, read_axis2_placement_3d,
    read_cartesian_transform_op, read_direction, read_point_list_3d_m, req_entity_ref,
    req_entity_ref_list, req_list, req_real, resolve_face_index, value_as_i64,
};
use crate::transforms::validate_float_compute_dtype;
use crate::trimesh::TriMesh;

/// Device-resident triangulated mesh batch across `K` IFC elements on runtime `R`.
#[derive(Debug, Clone)]
pub struct MeshBuffer<R: Runtime> {
    /// Vertex positions `[N, 3]` in meters (`F32` or `F64`).
    pub positions: Tensor<R>,
    /// Outward unit vertex normals `[N, 3]` (`F32` or `F64`).
    pub normals: Tensor<R>,
    /// Triangle vertex indices `[M, 3]` (`I32`).
    pub indices: Tensor<R>,
    /// Per-element axis-aligned bounding boxes `[K, 6]` (`[min_xyz, max_xyz]`).
    pub aabbs: Tensor<R>,
    /// STEP `#id` of each tessellated product (`K`).
    pub element_ids: Vec<u64>,
    /// Element index in `0..K` owning each vertex (`[N]`, `I32`).
    pub vertex_element: Tensor<R>,
    /// Dense [`PlacementTable`] slot for each element (`K`), or [`NO_PARENT`] when unplaced.
    pub placement_slots: Vec<u32>,
    /// Relative-to-center (RTC) origin shift in meters subtracted in `f64` before `F32` narrowing.
    pub origin_shift_m: [f64; 3],
}

impl<R: Runtime> MeshBuffer<R> {
    /// Returns the total number of vertices `N`.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions.shape().first().copied().unwrap_or(0)
    }

    /// Returns the total number of triangles `M`.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.shape().first().copied().unwrap_or(0)
    }

    /// Returns the number of tessellated IFC elements `K`.
    #[must_use]
    pub fn element_count(&self) -> usize {
        self.element_ids.len()
    }

    /// Returns `true` when the mesh buffer contains zero vertices.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vertex_count() == 0
    }
}

impl<R: Runtime<DType = DType>> MeshBuffer<R> {
    /// Creates an empty [`MeshBuffer`] on `device` with float `dtype`.
    pub fn empty(device: &R::Device, dtype: DType) -> Result<Self, GeomError> {
        validate_float_compute_dtype::<R>(dtype)?;
        Ok(Self {
            positions: Tensor::<R>::empty(&[0, 3], dtype, device)?,
            normals: Tensor::<R>::empty(&[0, 3], dtype, device)?,
            indices: Tensor::<R>::empty(&[0, 3], DType::I32, device)?,
            aabbs: Tensor::<R>::empty(&[0, 6], dtype, device)?,
            element_ids: Vec::new(),
            vertex_element: Tensor::<R>::empty(&[0], DType::I32, device)?,
            placement_slots: Vec::new(),
            origin_shift_m: [0.0; 3],
        })
    }

    /// Tags this [`MeshBuffer`] with a relative-to-center `origin_shift_m` metadata offset.
    pub fn with_origin_shift(mut self, origin_shift_m: [f64; 3]) -> Result<Self, GeomError> {
        if !origin_shift_m.iter().all(|v| v.is_finite()) {
            return Err(GeomError::InvalidGeometry {
                entity_id: 0,
                entity_type: "MESH_BUFFER".to_owned(),
                detail: "origin_shift_m components must be finite",
            });
        }
        self.origin_shift_m = origin_shift_m;
        Ok(self)
    }

    /// Applies `[K, 4, 4]` per-element transforms to local positions, subtracts `origin_shift_m`
    /// in the buffer's active compute dtype (`F64` preserves sub-millimeter precision on geodetic
    /// coordinates), recomputes area-weighted unit vertex normals, and computes `[K, 6]` AABBs.
    pub fn apply_world_transforms_shifted(
        &self,
        client: &R::Client,
        element_matrices: &Tensor<R>,
        origin_shift_m: [f64; 3],
    ) -> Result<MeshBuffer<R>, GeomError>
    where
        R::Client: TensorOps<R> + ScalarOps<R>,
    {
        if !origin_shift_m.iter().all(|v| v.is_finite()) {
            return Err(GeomError::InvalidGeometry {
                entity_id: 0,
                entity_type: "MESH_BUFFER".to_owned(),
                detail: "origin_shift_m components must be finite",
            });
        }
        let transformed = self.apply_world_transforms(client, element_matrices)?;
        if origin_shift_m == [0.0; 3] {
            return Ok(transformed);
        }
        transformed.subtract_origin_shift(client, origin_shift_m)
    }

    /// Subtracts `origin_shift_m` in `F64` (when the buffer holds `F64` positions) and narrows
    /// `positions`, `normals`, and `aabbs` to `F32` on device with zero geodetic jitter.
    pub fn narrow_to_f32_shifted(
        &self,
        client: &R::Client,
        origin_shift_m: [f64; 3],
    ) -> Result<MeshBuffer<R>, GeomError>
    where
        R::Client: TensorOps<R> + ScalarOps<R>,
    {
        if !origin_shift_m.iter().all(|v| v.is_finite()) {
            return Err(GeomError::InvalidGeometry {
                entity_id: 0,
                entity_type: "MESH_BUFFER".to_owned(),
                detail: "origin_shift_m components must be finite",
            });
        }
        validate_float_compute_dtype::<R>(DType::F32)?;
        let shifted = if origin_shift_m == [0.0; 3] {
            self.clone()
        } else {
            self.subtract_origin_shift(client, origin_shift_m)?
        };
        if shifted.positions.dtype() == DType::F32 {
            return Ok(shifted);
        }
        let positions = if shifted.is_empty() {
            Tensor::<R>::empty(&[0, 3], DType::F32, client.device())?
        } else {
            client.cast(&shifted.positions, DType::F32)?
        };
        let normals = if shifted.is_empty() {
            Tensor::<R>::empty(&[0, 3], DType::F32, client.device())?
        } else {
            client.cast(&shifted.normals, DType::F32)?
        };
        let aabbs = if shifted.element_ids.is_empty() {
            Tensor::<R>::empty(&[0, 6], DType::F32, client.device())?
        } else {
            client.cast(&shifted.aabbs, DType::F32)?
        };
        Ok(MeshBuffer {
            positions,
            normals,
            indices: shifted.indices,
            aabbs,
            element_ids: shifted.element_ids,
            vertex_element: shifted.vertex_element,
            placement_slots: shifted.placement_slots,
            origin_shift_m: shifted.origin_shift_m,
        })
    }

    fn subtract_origin_shift(
        &self,
        client: &R::Client,
        origin_shift_m: [f64; 3],
    ) -> Result<MeshBuffer<R>, GeomError>
    where
        R::Client: TensorOps<R> + ScalarOps<R>,
    {
        let dtype = self.positions.dtype();
        validate_float_compute_dtype::<R>(dtype)?;
        let total_shift = [
            self.origin_shift_m[0] + origin_shift_m[0],
            self.origin_shift_m[1] + origin_shift_m[1],
            self.origin_shift_m[2] + origin_shift_m[2],
        ];
        if self.is_empty() {
            let aabbs = if self.element_ids.is_empty() {
                self.aabbs.clone()
            } else {
                subtract_shift_6(client, &self.aabbs, origin_shift_m, dtype)?
            };
            return Ok(MeshBuffer {
                positions: self.positions.clone(),
                normals: self.normals.clone(),
                indices: self.indices.clone(),
                aabbs,
                element_ids: self.element_ids.clone(),
                vertex_element: self.vertex_element.clone(),
                placement_slots: self.placement_slots.clone(),
                origin_shift_m: total_shift,
            });
        }

        let shift_3 = match dtype {
            DType::F64 => Tensor::<R>::from_slice(&origin_shift_m, &[1, 3], client.device())?,
            DType::F32 => {
                let s32 = [
                    origin_shift_m[0] as f32,
                    origin_shift_m[1] as f32,
                    origin_shift_m[2] as f32,
                ];
                Tensor::<R>::from_slice(&s32, &[1, 3], client.device())?
            }
            _ => {
                return Err(GeomError::UnsupportedDType {
                    dtype,
                    runtime: R::name(),
                });
            }
        };
        let positions = client.sub(&self.positions, &shift_3)?;
        let aabbs = if self.element_ids.is_empty() {
            self.aabbs.clone()
        } else {
            subtract_shift_6(client, &self.aabbs, origin_shift_m, dtype)?
        };
        Ok(MeshBuffer {
            positions,
            normals: self.normals.clone(),
            indices: self.indices.clone(),
            aabbs,
            element_ids: self.element_ids.clone(),
            vertex_element: self.vertex_element.clone(),
            placement_slots: self.placement_slots.clone(),
            origin_shift_m: total_shift,
        })
    }

    /// Applies `[K, 4, 4]` per-element transforms to local positions, recomputes area-weighted
    /// unit vertex normals via `scatter_reduce(Sum)`, and computes `[K, 6]` world AABBs via
    /// `scatter_reduce(Min/Max)` entirely on device.
    pub fn apply_world_transforms(
        &self,
        client: &R::Client,
        element_matrices: &Tensor<R>,
    ) -> Result<MeshBuffer<R>, GeomError>
    where
        R::Client: TensorOps<R> + ScalarOps<R>,
    {
        let dtype = self.positions.dtype();
        validate_float_compute_dtype::<R>(dtype)?;

        let n = self.vertex_count();
        let m = self.triangle_count();
        let k = self.element_ids.len();

        if self.positions.shape() != [n, 3] || self.normals.shape() != [n, 3] {
            return Err(GeomError::InvalidGeometry {
                entity_id: 0,
                entity_type: "MESH_BUFFER".to_owned(),
                detail: "positions and normals must have shape [N, 3]",
            });
        }
        if self.indices.shape() != [m, 3] || self.indices.dtype() != DType::I32 {
            return Err(GeomError::InvalidGeometry {
                entity_id: 0,
                entity_type: "MESH_BUFFER".to_owned(),
                detail: "indices must have shape [M, 3] and dtype I32",
            });
        }
        if self.vertex_element.shape() != [n] || self.vertex_element.dtype() != DType::I32 {
            return Err(GeomError::InvalidGeometry {
                entity_id: 0,
                entity_type: "MESH_BUFFER".to_owned(),
                detail: "vertex_element must have shape [N] and dtype I32",
            });
        }
        if element_matrices.shape() != [k, 4, 4] {
            return Err(GeomError::InvalidGeometry {
                entity_id: 0,
                entity_type: "MESH_BUFFER".to_owned(),
                detail: "element_matrices must have shape [K, 4, 4]",
            });
        }
        if element_matrices.dtype() != dtype || self.normals.dtype() != dtype {
            return Err(GeomError::UnsupportedDType {
                dtype: element_matrices.dtype(),
                runtime: R::name(),
            });
        }

        if n == 0 {
            if m > 0 {
                return Err(GeomError::IndexOutOfBounds {
                    entity_id: 0,
                    index: 0,
                    len: 0,
                });
            }
            return Ok(MeshBuffer {
                positions: Tensor::<R>::empty(&[0, 3], dtype, client.device())?,
                normals: Tensor::<R>::empty(&[0, 3], dtype, client.device())?,
                indices: self.indices.clone(),
                aabbs: Tensor::<R>::zeros(&[k, 6], dtype, client.device())?,
                element_ids: self.element_ids.clone(),
                vertex_element: self.vertex_element.clone(),
                placement_slots: self.placement_slots.clone(),
                origin_shift_m: self.origin_shift_m,
            });
        }

        let v_mats = client.index_select(element_matrices, 0, &self.vertex_element)?;
        let v_rot = v_mats.narrow(1, 0, 3)?.narrow(2, 0, 3)?;
        let v_trans = v_mats.narrow(1, 3, 1)?.narrow(2, 0, 3)?.squeeze(Some(1));

        let p_col = self.positions.unsqueeze(2)?;
        let rotated = client.mul(&p_col, &v_rot)?;
        let rot_sum = client.sum(&rotated, &[1], false)?;
        let world_positions = client.add(&rot_sum, &v_trans)?;

        let world_normals = if m == 0 {
            Tensor::<R>::zeros(&[n, 3], dtype, client.device())?
        } else {
            recompute_world_normals(client, &world_positions, &self.indices, n, dtype)?
        };

        let aabbs =
            compute_element_aabbs(client, &world_positions, &self.vertex_element, k, dtype)?;

        Ok(MeshBuffer {
            positions: world_positions,
            normals: world_normals,
            indices: self.indices.clone(),
            aabbs,
            element_ids: self.element_ids.clone(),
            vertex_element: self.vertex_element.clone(),
            placement_slots: self.placement_slots.clone(),
            origin_shift_m: self.origin_shift_m,
        })
    }
}

fn subtract_shift_6<R: Runtime<DType = DType>>(
    client: &R::Client,
    aabbs: &Tensor<R>,
    shift: [f64; 3],
    dtype: DType,
) -> Result<Tensor<R>, GeomError>
where
    R::Client: TensorOps<R>,
{
    let shift6_f64 = [shift[0], shift[1], shift[2], shift[0], shift[1], shift[2]];
    let shift6_t = match dtype {
        DType::F64 => Tensor::<R>::from_slice(&shift6_f64, &[1, 6], client.device())?,
        DType::F32 => {
            let s32 = shift6_f64.map(|v| v as f32);
            Tensor::<R>::from_slice(&s32, &[1, 6], client.device())?
        }
        _ => {
            return Err(GeomError::UnsupportedDType {
                dtype,
                runtime: R::name(),
            });
        }
    };
    Ok(client.sub(aabbs, &shift6_t)?)
}

fn recompute_world_normals<R: Runtime<DType = DType>>(
    client: &R::Client,
    positions: &Tensor<R>,
    indices: &Tensor<R>,
    n: usize,
    dtype: DType,
) -> Result<Tensor<R>, GeomError>
where
    R::Client: TensorOps<R> + ScalarOps<R>,
{
    let i0 = indices.narrow(1, 0, 1)?.squeeze(Some(1));
    let i1 = indices.narrow(1, 1, 1)?.squeeze(Some(1));
    let i2 = indices.narrow(1, 2, 1)?.squeeze(Some(1));

    let p0 = client.index_select(positions, 0, &i0)?;
    let p1 = client.index_select(positions, 0, &i1)?;
    let p2 = client.index_select(positions, 0, &i2)?;

    let e1 = client.sub(&p1, &p0)?;
    let e2 = client.sub(&p2, &p0)?;

    let perm_yzx = Tensor::<R>::from_slice(&[1_i32, 2, 0], &[3], client.device())?;
    let perm_zxy = Tensor::<R>::from_slice(&[2_i32, 0, 1], &[3], client.device())?;

    let e1_yzx = client.index_select(&e1, 1, &perm_yzx)?;
    let e2_zxy = client.index_select(&e2, 1, &perm_zxy)?;
    let e1_zxy = client.index_select(&e1, 1, &perm_zxy)?;
    let e2_yzx = client.index_select(&e2, 1, &perm_yzx)?;

    let term_a = client.mul(&e1_yzx, &e2_zxy)?;
    let term_b = client.mul(&e1_zxy, &e2_yzx)?;
    let face_n = client.sub(&term_a, &term_b)?;

    let tri_idx = client.cat(&[&i0, &i1, &i2], 0)?;
    let tri_idx_3 = client.repeat(&tri_idx.unsqueeze(1)?, &[1, 3])?;
    let src_normals = client.cat(&[&face_n, &face_n, &face_n], 0)?;

    let zeros = Tensor::<R>::zeros(&[n, 3], dtype, client.device())?;
    let acc_normals = client.scatter_reduce(
        &zeros,
        0,
        &tri_idx_3,
        &src_normals,
        ScatterReduceOp::Sum,
        false,
    )?;

    let sq = client.mul(&acc_normals, &acc_normals)?;
    let sq_sum = client.sum(&sq, &[1], true)?;
    let norm = client.sqrt(&sq_sum)?;
    let max_bound = if dtype == DType::F32 {
        f64::from(f32::MAX)
    } else {
        f64::MAX
    };
    let safe_norm = client.clamp(&norm, 1e-12, max_bound)?;
    Ok(client.div(&acc_normals, &safe_norm)?)
}

fn compute_element_aabbs<R: Runtime<DType = DType>>(
    client: &R::Client,
    positions: &Tensor<R>,
    vertex_element: &Tensor<R>,
    k: usize,
    dtype: DType,
) -> Result<Tensor<R>, GeomError>
where
    R::Client: TensorOps<R> + ScalarOps<R>,
{
    let dst_init = Tensor::<R>::zeros(&[k, 3], dtype, client.device())?;
    let v_elem_3 = client.repeat(&vertex_element.unsqueeze(1)?, &[1, 3])?;
    let min_xyz = client.scatter_reduce(
        &dst_init,
        0,
        &v_elem_3,
        positions,
        ScatterReduceOp::Min,
        false,
    )?;
    let max_xyz = client.scatter_reduce(
        &dst_init,
        0,
        &v_elem_3,
        positions,
        ScatterReduceOp::Max,
        false,
    )?;
    Ok(client.cat(&[&min_xyz, &max_xyz], 1)?)
}

/// CPU-staged flat tessellation output ready for GPU upload or `.ifcr-cache` serialization.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HostMeshChunk {
    /// Flat `f32` vertex positions `[x0, y0, z0, ...]` in meters (`3 * N`).
    pub positions_f32: Vec<f32>,
    /// Flat `f32` vertex normals `[nx0, ny0, nz0, ...]` (`3 * N`).
    pub normals_f32: Vec<f32>,
    /// Flat 0-based triangle indices `[i0, i1, i2, ...]` (`3 * M`).
    pub indices_i32: Vec<i32>,
    /// Flat per-element AABBs `[min_x, min_y, min_z, max_x, max_y, max_z, ...]` (`6 * K`).
    pub aabbs_f32: Vec<f32>,
    /// STEP `#id` of each tessellated element (`K`).
    pub element_ids: Vec<u64>,
    /// Element index in `0..K` owning each vertex (`N`).
    pub vertex_element: Vec<i32>,
    /// Dense [`PlacementTable`] slot for each element (`K`), or [`NO_PARENT`] when unplaced.
    pub placement_slots: Vec<u32>,
}

impl HostMeshChunk {
    /// Creates an empty [`HostMeshChunk`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the total vertex count `N`.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions_f32.len() / 3
    }

    /// Returns the total triangle count `M`.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices_i32.len() / 3
    }

    /// Returns the number of tessellated elements `K`.
    #[must_use]
    pub fn element_count(&self) -> usize {
        self.element_ids.len()
    }

    /// Returns `true` when the chunk contains zero vertices.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.positions_f32.is_empty()
    }

    /// Uploads this host chunk to `device` as `F32` tensors inside a [`MeshBuffer`].
    pub fn upload<R: Runtime<DType = DType>>(
        &self,
        device: &R::Device,
    ) -> Result<MeshBuffer<R>, GeomError> {
        self.upload_with_dtype(device, DType::F32)
    }

    /// Uploads this host chunk to `device` as `F32` tensors tagged with `origin_shift_m`.
    pub fn upload_shifted<R: Runtime<DType = DType>>(
        &self,
        device: &R::Device,
        origin_shift_m: [f64; 3],
    ) -> Result<MeshBuffer<R>, GeomError> {
        self.upload_with_dtype_and_shift(device, DType::F32, origin_shift_m)
    }

    /// Uploads this host chunk to `device` with float `dtype` (`F32` or `F64`).
    pub fn upload_with_dtype<R: Runtime<DType = DType>>(
        &self,
        device: &R::Device,
        dtype: DType,
    ) -> Result<MeshBuffer<R>, GeomError> {
        self.upload_with_dtype_and_shift(device, dtype, [0.0; 3])
    }

    /// Uploads this host chunk to `device` with float `dtype` and RTC `origin_shift_m`.
    pub fn upload_with_dtype_and_shift<R: Runtime<DType = DType>>(
        &self,
        device: &R::Device,
        dtype: DType,
        origin_shift_m: [f64; 3],
    ) -> Result<MeshBuffer<R>, GeomError> {
        if !origin_shift_m.iter().all(|v| v.is_finite()) {
            return Err(GeomError::InvalidGeometry {
                entity_id: 0,
                entity_type: "MESH_BUFFER".to_owned(),
                detail: "origin_shift_m components must be finite",
            });
        }
        validate_float_compute_dtype::<R>(dtype)?;
        validate_host_chunk_shapes(self)?;

        let n = self.vertex_count();
        let m = self.triangle_count();
        let k = self.element_count();

        if n == 0 {
            return Ok(MeshBuffer {
                positions: Tensor::<R>::empty(&[0, 3], dtype, device)?,
                normals: Tensor::<R>::empty(&[0, 3], dtype, device)?,
                indices: Tensor::<R>::empty(&[0, 3], DType::I32, device)?,
                aabbs: Tensor::<R>::zeros(&[k, 6], dtype, device)?,
                element_ids: self.element_ids.clone(),
                vertex_element: Tensor::<R>::empty(&[0], DType::I32, device)?,
                placement_slots: self.placement_slots.clone(),
                origin_shift_m,
            });
        }

        let (positions, normals, aabbs) = match dtype {
            DType::F32 => (
                Tensor::<R>::from_slice(&self.positions_f32, &[n, 3], device)?,
                Tensor::<R>::from_slice(&self.normals_f32, &[n, 3], device)?,
                Tensor::<R>::from_slice(&self.aabbs_f32, &[k, 6], device)?,
            ),
            DType::F64 => {
                let positions = {
                    let pos64: Vec<f64> =
                        self.positions_f32.iter().map(|&v| f64::from(v)).collect();
                    Tensor::<R>::from_slice(&pos64, &[n, 3], device)?
                };
                let normals = {
                    let nrm64: Vec<f64> = self.normals_f32.iter().map(|&v| f64::from(v)).collect();
                    Tensor::<R>::from_slice(&nrm64, &[n, 3], device)?
                };
                let aabbs = {
                    let aabb64: Vec<f64> = self.aabbs_f32.iter().map(|&v| f64::from(v)).collect();
                    Tensor::<R>::from_slice(&aabb64, &[k, 6], device)?
                };
                (positions, normals, aabbs)
            }
            _ => {
                return Err(GeomError::UnsupportedDType {
                    dtype,
                    runtime: R::name(),
                });
            }
        };

        let indices = Tensor::<R>::from_slice(&self.indices_i32, &[m, 3], device)?;
        let vertex_element = Tensor::<R>::from_slice(&self.vertex_element, &[n], device)?;

        Ok(MeshBuffer {
            positions,
            normals,
            indices,
            aabbs,
            element_ids: self.element_ids.clone(),
            vertex_element,
            placement_slots: self.placement_slots.clone(),
            origin_shift_m,
        })
    }
}

fn validate_host_chunk_shapes(chunk: &HostMeshChunk) -> Result<(), GeomError> {
    if !chunk.positions_f32.len().is_multiple_of(3)
        || chunk.normals_f32.len() != chunk.positions_f32.len()
    {
        return Err(GeomError::InvalidGeometry {
            entity_id: 0,
            entity_type: "HOST_MESH_CHUNK".to_owned(),
            detail: "positions_f32 and normals_f32 must have equal length divisible by 3",
        });
    }
    if !chunk.indices_i32.len().is_multiple_of(3) {
        return Err(GeomError::InvalidGeometry {
            entity_id: 0,
            entity_type: "HOST_MESH_CHUNK".to_owned(),
            detail: "indices_i32 length must be divisible by 3",
        });
    }
    let n = chunk.vertex_count();
    let k = chunk.element_count();
    if chunk.vertex_element.len() != n {
        return Err(GeomError::InvalidGeometry {
            entity_id: 0,
            entity_type: "HOST_MESH_CHUNK".to_owned(),
            detail: "vertex_element length must equal vertex count",
        });
    }
    if chunk.aabbs_f32.len() != k * 6 || chunk.placement_slots.len() != k {
        return Err(GeomError::InvalidGeometry {
            entity_id: 0,
            entity_type: "HOST_MESH_CHUNK".to_owned(),
            detail: "aabbs_f32 and placement_slots must align with element_ids",
        });
    }
    Ok(())
}

/// Tessellates all `IfcProduct` shapes from an in-memory STEP byte slice into a [`HostMeshChunk`].
pub fn tessellate_products_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    inverse: &InverseGraph,
    placements: &PlacementTable,
    config: &TessellationConfig,
    limits: &ScanLimits,
) -> Result<HostMeshChunk, GeomError> {
    let angle_to_radians = if index.types.id_of("IFCREVOLVEDAREASOLID").is_some() {
        UnitContext::from_bytes(bytes, index, limits)?.angle_to_radians
    } else {
        1.0
    };
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    tessellate_products_impl(&mut reader, inverse, placements, angle_to_radians, config)
}

/// Tessellates all `IfcProduct` shapes from a seekable STEP stream into a [`HostMeshChunk`].
pub fn tessellate_products_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    inverse: &InverseGraph,
    placements: &PlacementTable,
    config: &TessellationConfig,
    limits: &ScanLimits,
) -> Result<HostMeshChunk, GeomError> {
    let angle_to_radians = if index.types.id_of("IFCREVOLVEDAREASOLID").is_some() {
        UnitContext::from_reader(reader, index, limits)?.angle_to_radians
    } else {
        1.0
    };
    let mut ent_reader = EntityReader::from_reader(reader, index, limits);
    tessellate_products_impl(
        &mut ent_reader,
        inverse,
        placements,
        angle_to_radians,
        config,
    )
}

#[derive(Default)]
struct ElementGeomBuilder {
    positions: Vec<[f64; 3]>,
    normals: Vec<[f64; 3]>,
    indices: Vec<[u32; 3]>,
}

impl ElementGeomBuilder {
    fn clear(&mut self) {
        self.positions.clear();
        self.normals.clear();
        self.indices.clear();
    }
}

fn tessellate_products_impl<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    inverse: &InverseGraph,
    placements: &PlacementTable,
    angle_to_radians: f64,
    config: &TessellationConfig,
) -> Result<HostMeshChunk, GeomError> {
    config.validate()?;
    let scale = placements.length_to_meters;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(GeomError::InvalidGeometry {
            entity_id: 0,
            entity_type: "UNIT".to_owned(),
            detail: "length_to_meters must be finite and positive",
        });
    }
    if !angle_to_radians.is_finite() || angle_to_radians <= 0.0 {
        return Err(GeomError::InvalidGeometry {
            entity_id: 0,
            entity_type: "UNIT".to_owned(),
            detail: "angle_to_radians must be finite and positive",
        });
    }

    let product_pairs = collect_product_shapes(reader, inverse)?;
    let mut chunk = HostMeshChunk::new();
    let mut elem = ElementGeomBuilder::default();
    let shift = config.origin_shift_m;

    for (product_id, pds_id) in product_pairs {
        elem.clear();
        let pds_rec = reader.read_simple(product_id, pds_id)?;
        if pds_rec.type_name != "IFCPRODUCTDEFINITIONSHAPE" {
            continue;
        }
        let repr_ids = req_entity_ref_list(&pds_rec, 2)?;
        for repr_id in repr_ids {
            traverse_representation(
                reader,
                pds_rec.id,
                repr_id,
                IDENTITY_MAT4,
                0,
                scale,
                angle_to_radians,
                config,
                &mut elem,
            )?;
        }

        if elem.positions.is_empty() || elem.indices.is_empty() {
            continue;
        }

        let elem_idx_usize = chunk.element_ids.len();
        let elem_idx = i32::try_from(elem_idx_usize).map_err(|_| GeomError::LimitExceeded {
            kind: "element_count",
            actual: elem_idx_usize as u64,
            limit: i32::MAX as u64,
        })?;

        let base_v_usize = chunk.vertex_count();
        let next_verts = base_v_usize.saturating_add(elem.positions.len());
        if next_verts > config.max_vertices_per_mesh || i32::try_from(next_verts).is_err() {
            return Err(GeomError::LimitExceeded {
                kind: "max_vertices_per_mesh",
                actual: next_verts as u64,
                limit: config.max_vertices_per_mesh.min(i32::MAX as usize) as u64,
            });
        }
        let next_tris = chunk.triangle_count().saturating_add(elem.indices.len());
        if next_tris > config.max_triangles_per_mesh {
            return Err(GeomError::LimitExceeded {
                kind: "max_triangles_per_mesh",
                actual: next_tris as u64,
                limit: config.max_triangles_per_mesh as u64,
            });
        }

        let base_v = base_v_usize as i32;
        let mut min_pt = [f64::INFINITY; 3];
        let mut max_pt = [f64::NEG_INFINITY; 3];

        for (p, nrm) in elem.positions.iter().zip(elem.normals.iter()) {
            for axis in 0..3 {
                let shifted = p[axis] - shift[axis];
                min_pt[axis] = min_pt[axis].min(shifted);
                max_pt[axis] = max_pt[axis].max(shifted);
                chunk.positions_f32.push(shifted as f32);
                chunk.normals_f32.push(nrm[axis] as f32);
            }
            chunk.vertex_element.push(elem_idx);
        }

        for &[i0, i1, i2] in &elem.indices {
            chunk.indices_i32.push(base_v + i0 as i32);
            chunk.indices_i32.push(base_v + i1 as i32);
            chunk.indices_i32.push(base_v + i2 as i32);
        }

        for v in min_pt {
            chunk.aabbs_f32.push(v as f32);
        }
        for v in max_pt {
            chunk.aabbs_f32.push(v as f32);
        }

        chunk.element_ids.push(product_id);
        chunk.placement_slots.push(
            placements
                .product_placement_slot(product_id)
                .unwrap_or(NO_PARENT),
        );
    }

    Ok(chunk)
}

fn collect_product_shapes<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    inverse: &InverseGraph,
) -> Result<Vec<(u64, u64)>, GeomError> {
    let Some(pds_tid) = reader.index.types.id_of("IFCPRODUCTDEFINITIONSHAPE") else {
        return Ok(Vec::new());
    };

    let mut pairs = Vec::new();
    for (pds_slot, &tid) in reader.index.type_ids().iter().enumerate() {
        if tid != pds_tid {
            continue;
        }
        let Some(&pds_id) = reader.index.ids().get(pds_slot) else {
            continue;
        };
        for &ref_slot in inverse.referrers(pds_slot) {
            let Some(span) = reader.index.at(ref_slot as usize) else {
                continue;
            };
            if reader.index.type_name(span.type_id) == Some(COMPLEX_TYPE_NAME) {
                continue;
            }
            let rec = reader.read_simple_span(span)?;
            if rec.type_name == "IFCSHAPEASPECT" {
                continue;
            }
            if rec.args.get(6) == Some(&StepValue::EntityRef(pds_id)) {
                pairs.push((rec.id, pds_id));
            }
        }
    }

    pairs.sort_unstable();
    pairs.dedup();
    Ok(pairs)
}

#[allow(clippy::too_many_arguments)]
fn traverse_representation<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    repr_id: u64,
    xform: [f64; 16],
    depth: usize,
    length_to_meters: f64,
    angle_to_radians: f64,
    config: &TessellationConfig,
    out: &mut ElementGeomBuilder,
) -> Result<(), GeomError> {
    let rec = reader.read_simple(source_id, repr_id)?;
    if rec.type_name != "IFCSHAPEREPRESENTATION" {
        return Ok(());
    }
    if let Some(ident) = opt_string(&rec, 1)?
        && is_ignored_repr_identifier(ident)
    {
        return Ok(());
    }

    let item_ids = req_entity_ref_list(&rec, 3)?;
    for item_id in item_ids {
        traverse_item(
            reader,
            rec.id,
            item_id,
            xform,
            depth,
            length_to_meters,
            angle_to_radians,
            config,
            out,
        )?;
    }
    Ok(())
}

fn is_ignored_repr_identifier(ident: &str) -> bool {
    ident.eq_ignore_ascii_case("Axis")
        || ident.eq_ignore_ascii_case("Box")
        || ident.eq_ignore_ascii_case("FootPrint")
        || ident.eq_ignore_ascii_case("Annotation")
        || ident.eq_ignore_ascii_case("Profile")
        || ident.eq_ignore_ascii_case("CoG")
        || ident.eq_ignore_ascii_case("Clearance")
        || ident.eq_ignore_ascii_case("Reference")
        || ident.eq_ignore_ascii_case("Lighting")
        || ident.eq_ignore_ascii_case("SurveyPoints")
}

#[allow(clippy::too_many_arguments)]
fn traverse_item<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    item_id: u64,
    xform: [f64; 16],
    depth: usize,
    length_to_meters: f64,
    angle_to_radians: f64,
    config: &TessellationConfig,
    out: &mut ElementGeomBuilder,
) -> Result<(), GeomError> {
    let rec = reader.read_simple(source_id, item_id)?;
    if rec.type_name == "IFCMAPPEDITEM" {
        let next_depth = depth + 1;
        if next_depth > config.max_repr_depth {
            return Err(GeomError::LimitExceeded {
                kind: "max_repr_depth",
                actual: next_depth as u64,
                limit: config.max_repr_depth as u64,
            });
        }
        let map_id = req_entity_ref(&rec, 0)?;
        let target_id = opt_entity_ref(&rec, 1)?;
        let map_rec = reader.read_simple(rec.id, map_id)?;
        if map_rec.type_name != "IFCREPRESENTATIONMAP" {
            return Err(invalid_geom(
                map_rec.id,
                &map_rec.type_name,
                "MappingSource must reference IfcRepresentationMap",
            ));
        }
        let origin_id = req_entity_ref(&map_rec, 0)?;
        let mapped_repr_id = req_entity_ref(&map_rec, 1)?;
        let m_origin = read_axis2_placement_3d(reader, map_rec.id, origin_id, length_to_meters)?;
        let m_target = match target_id {
            Some(id) => read_cartesian_transform_op(reader, rec.id, id, length_to_meters)?,
            None => IDENTITY_MAT4,
        };
        let m_item = mul_mat4(m_target, inverse_rigid_mat4(m_origin));
        let next_xform = mul_mat4(xform, m_item);
        return traverse_representation(
            reader,
            map_rec.id,
            mapped_repr_id,
            next_xform,
            next_depth,
            length_to_meters,
            angle_to_radians,
            config,
            out,
        );
    }

    let mut mesh = eval_local_item(reader, &rec, 0, length_to_meters, angle_to_radians, config)?;
    if mesh.is_empty() {
        return Ok(());
    }
    mesh.transform(xform);
    append_chunk_with_normals(&mesh.verts, &mesh.tris, config, out)
}

pub(crate) fn eval_local_item<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    bool_depth: usize,
    length_to_meters: f64,
    angle_to_radians: f64,
    config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
    match rec.type_name.as_str() {
        "IFCTRIANGULATEDFACESET" => {
            tessellate_triangulated_face_set_mesh(reader, rec, length_to_meters, config)
        }
        "IFCPOLYGONALFACESET" => {
            crate::brep::tessellate_polygonal_face_set(reader, rec, length_to_meters, config)
        }
        "IFCFACETEDBREP" | "IFCFACETEDBREPWITHVOIDS" => {
            crate::brep::tessellate_faceted_brep(reader, rec, length_to_meters, config)
        }
        "IFCFACEBASEDSURFACEMODEL" | "IFCSHELLBASEDSURFACEMODEL" => {
            crate::brep::tessellate_surface_model(reader, rec, length_to_meters, config)
        }
        "IFCEXTRUDEDAREASOLID" => {
            tessellate_extruded_area_solid_mesh(reader, rec, length_to_meters, config)
        }
        "IFCSWEPTDISKSOLID" | "IFCSWEPTDISKSOLIDPOLYGONAL" => {
            crate::sweep::tessellate_swept_disk_solid(reader, rec, length_to_meters, config)
        }
        "IFCREVOLVEDAREASOLID" => crate::sweep::tessellate_revolved_area_solid(
            reader,
            rec,
            length_to_meters,
            angle_to_radians,
            config,
        ),
        "IFCBOOLEANRESULT" | "IFCBOOLEANCLIPPINGRESULT" => {
            crate::boolean::tessellate_boolean_result(
                reader,
                rec,
                bool_depth,
                length_to_meters,
                angle_to_radians,
                config,
            )
        }
        _ => Ok(TriMesh::new()),
    }
}

fn tessellate_triangulated_face_set_mesh<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
    let coords_id = req_entity_ref(rec, 0)?;
    let verts = read_point_list_3d_m(
        reader,
        rec.id,
        coords_id,
        length_to_meters,
        config.max_vertices_per_mesh,
    )?;

    let coord_index_list = req_list(rec, 3)?;
    if coord_index_list.len() > config.max_triangles_per_mesh {
        return Err(GeomError::LimitExceeded {
            kind: "max_triangles_per_mesh",
            actual: coord_index_list.len() as u64,
            limit: config.max_triangles_per_mesh as u64,
        });
    }

    let pn_map = parse_pn_index_at(rec, 4, verts.len())?;

    let mut tris = Vec::with_capacity(coord_index_list.len());
    for item in coord_index_list {
        let StepValue::List(tri) = item else {
            return Err(invalid_geom(
                rec.id,
                &rec.type_name,
                "expected 3-element face index tuple inside CoordIndex",
            ));
        };
        if tri.len() != 3 {
            return Err(invalid_geom(
                rec.id,
                &rec.type_name,
                "CoordIndex face tuple must contain exactly 3 indices",
            ));
        }
        let mut idx = [0_u32; 3];
        for (k, val) in tri.iter().enumerate() {
            let raw = value_as_i64(val, rec.id, &rec.type_name)?;
            idx[k] = resolve_face_index(rec.id, raw, verts.len(), pn_map.as_deref())?;
        }
        tris.push(idx);
    }

    if tris.is_empty() {
        return Ok(TriMesh::new());
    }
    Ok(TriMesh { verts, tris })
}

fn tessellate_extruded_area_solid_mesh<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
    let profile_id = req_entity_ref(rec, 0)?;
    let pos_id = opt_entity_ref(rec, 1)?;
    let dir_id = req_entity_ref(rec, 2)?;
    let depth_raw = req_real(rec, 3)?;

    if !depth_raw.is_finite() || depth_raw <= 0.0 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "IfcExtrudedAreaSolid Depth must be finite and positive",
        ));
    }

    let dir = read_direction(reader, rec.id, dir_id)?;
    if dir[2].abs() <= 1e-9 {
        return Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "ExtrudedDirection must not lie in the profile plane",
        ));
    }

    let profile = read_swept_profile_2d(reader, rec.id, profile_id, length_to_meters, config)?;
    let SweptProfile2D::Triangulated {
        outer,
        holes,
        cap_verts,
        cap_tris,
        smooth_side_walls,
    } = profile
    else {
        return Ok(TriMesh::new());
    };

    let n_cap = cap_verts.len();
    let total_boundary: usize = outer.len() + holes.iter().map(Vec::len).sum::<usize>();
    let side_verts = if smooth_side_walls {
        2 * total_boundary
    } else {
        4 * total_boundary
    };
    let total_verts = 2 * n_cap + side_verts;
    let total_tris = 2 * cap_tris.len() + 2 * total_boundary;

    if total_verts > config.max_vertices_per_mesh {
        return Err(GeomError::LimitExceeded {
            kind: "max_vertices_per_mesh",
            actual: total_verts as u64,
            limit: config.max_vertices_per_mesh as u64,
        });
    }
    if total_tris > config.max_triangles_per_mesh {
        return Err(GeomError::LimitExceeded {
            kind: "max_triangles_per_mesh",
            actual: total_tris as u64,
            limit: config.max_triangles_per_mesh as u64,
        });
    }

    let solid_pos = match pos_id {
        Some(id) => read_axis2_placement_3d(reader, rec.id, id, length_to_meters)?,
        None => IDENTITY_MAT4,
    };
    let flip = dir[2] < 0.0;

    let depth_m = depth_raw * length_to_meters;
    let ext = [dir[0] * depth_m, dir[1] * depth_m, dir[2] * depth_m];

    let mut verts = Vec::with_capacity(total_verts);
    let mut tris = Vec::with_capacity(total_tris);

    for &[x, y] in &cap_verts {
        verts.push([x, y, 0.0]);
    }
    for &[x, y] in &cap_verts {
        verts.push([x + ext[0], y + ext[1], ext[2]]);
    }

    for &[a, b, c] in &cap_tris {
        let a = a as u32;
        let b = b as u32;
        let c = c as u32;
        if flip {
            tris.push([a, b, c]);
            tris.push([n_cap as u32 + a, n_cap as u32 + c, n_cap as u32 + b]);
        } else {
            tris.push([a, c, b]);
            tris.push([n_cap as u32 + a, n_cap as u32 + b, n_cap as u32 + c]);
        }
    }

    let mut rings: Vec<&[[f64; 2]]> = Vec::with_capacity(1 + holes.len());
    rings.push(&outer);
    for h in &holes {
        rings.push(h);
    }

    for ring in rings {
        let n = ring.len();
        if smooth_side_walls {
            let side_bot = verts.len() as u32;
            for &[x, y] in ring {
                verts.push([x, y, 0.0]);
            }
            let side_top = verts.len() as u32;
            for &[x, y] in ring {
                verts.push([x + ext[0], y + ext[1], ext[2]]);
            }
            for i in 0..n {
                let j = (i + 1) % n;
                let bi = side_bot + i as u32;
                let bj = side_bot + j as u32;
                let ti = side_top + i as u32;
                let tj = side_top + j as u32;
                push_side_quad(&mut tris, bi, bj, tj, ti, flip);
            }
        } else {
            for i in 0..n {
                let j = (i + 1) % n;
                let [xi, yi] = ring[i];
                let [xj, yj] = ring[j];
                let base = verts.len() as u32;
                verts.push([xi, yi, 0.0]);
                verts.push([xj, yj, 0.0]);
                verts.push([xj + ext[0], yj + ext[1], ext[2]]);
                verts.push([xi + ext[0], yi + ext[1], ext[2]]);
                push_side_quad(&mut tris, base, base + 1, base + 2, base + 3, flip);
            }
        }
    }

    let mut mesh = TriMesh { verts, tris };
    mesh.transform(solid_pos);
    Ok(mesh)
}

#[inline]
fn push_side_quad(tris: &mut Vec<[u32; 3]>, bi: u32, bj: u32, tj: u32, ti: u32, flip: bool) {
    if flip {
        tris.push([bi, tj, bj]);
        tris.push([bi, ti, tj]);
    } else {
        tris.push([bi, bj, tj]);
        tris.push([bi, tj, ti]);
    }
}

fn append_chunk_with_normals(
    verts: &[[f64; 3]],
    tris: &[[u32; 3]],
    config: &TessellationConfig,
    out: &mut ElementGeomBuilder,
) -> Result<(), GeomError> {
    let next_verts = out.positions.len().saturating_add(verts.len());
    if next_verts > config.max_vertices_per_mesh || i32::try_from(next_verts).is_err() {
        return Err(GeomError::LimitExceeded {
            kind: "max_vertices_per_mesh",
            actual: next_verts as u64,
            limit: config.max_vertices_per_mesh.min(i32::MAX as usize) as u64,
        });
    }
    let next_tris = out.indices.len().saturating_add(tris.len());
    if next_tris > config.max_triangles_per_mesh {
        return Err(GeomError::LimitExceeded {
            kind: "max_triangles_per_mesh",
            actual: next_tris as u64,
            limit: config.max_triangles_per_mesh as u64,
        });
    }

    let base_v = u32::try_from(out.positions.len()).map_err(|_| GeomError::LimitExceeded {
        kind: "max_vertices_per_mesh",
        actual: out.positions.len() as u64,
        limit: u64::from(u32::MAX),
    })?;

    let mut acc_normals = vec![[0.0_f64; 3]; verts.len()];
    for &[i0, i1, i2] in tris {
        let p0 = verts[i0 as usize];
        let p1 = verts[i1 as usize];
        let p2 = verts[i2 as usize];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let fn_vec = cross3(e1, e2);
        for idx in [i0, i1, i2] {
            let n = &mut acc_normals[idx as usize];
            n[0] += fn_vec[0];
            n[1] += fn_vec[1];
            n[2] += fn_vec[2];
        }
    }

    out.positions.extend_from_slice(verts);
    for n in acc_normals {
        out.normals.push(normalize3(n).unwrap_or([0.0, 0.0, 0.0]));
    }
    for &[i0, i1, i2] in tris {
        out.indices.push([base_v + i0, base_v + i1, base_v + i2]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use ifcr_schema::build_placement_table_bytes;
    use ifcr_step::{ScanLimits, build_inverse_graph, index_bytes};
    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};
    use numr::tensor::Tensor;

    use super::{HostMeshChunk, MeshBuffer, tessellate_products_bytes, tessellate_products_reader};
    use crate::config::TessellationConfig;
    use crate::error::GeomError;
    use crate::transforms::{eval_product_matrices, eval_world_matrices_shifted};

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('mesh.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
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
    fn triangulated_face_set_mm_units_reader_parity_and_bounds_check()
    -> Result<(), Box<dyn std::error::Error>> {
        let step = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'P', $, $, $, $, (#10), #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., .MILLI., .METRE.);\n",
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, #11, $);\n",
            "#11 = IFCAXIS2PLACEMENT3D(#12, $, $);\n",
            "#12 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#20 = IFCCARTESIANPOINTLIST3D(((0., 0., 0.), (1000., 0., 0.), (0., 2000., 0.), (0., 0., 3000.)));\n",
            "#21 = IFCTRIANGULATEDFACESET(#20, $, .T., ((1, 2, 3), (1, 2, 4)), $);\n",
            "#22 = IFCSHAPEREPRESENTATION(#10, 'Body', 'Tessellation', (#21));\n",
            "#23 = IFCPRODUCTDEFINITIONSHAPE($, $, (#22));\n",
            "#30 = IFCBUILDINGELEMENTPROXY('0000000000000000000030', $, 'T1', $, $, $, #23, $, $);\n",
        ));

        let limits = ScanLimits::default();
        let index = index_bytes(&step, &limits)?;
        let inverse = build_inverse_graph(&step, &index, &limits)?;
        let placements = build_placement_table_bytes(&step, &index, &limits)?;
        let config = TessellationConfig::default();

        let chunk_b =
            tessellate_products_bytes(&step, &index, &inverse, &placements, &config, &limits)?;
        let chunk_r = tessellate_products_reader(
            &mut Cursor::new(&step),
            &index,
            &inverse,
            &placements,
            &config,
            &limits,
        )?;
        assert_eq!(chunk_b, chunk_r);
        assert_eq!(chunk_b.vertex_count(), 4);
        assert_eq!(chunk_b.triangle_count(), 2);
        assert_eq!(chunk_b.element_ids, vec![30]);
        assert_eq!(chunk_b.indices_i32, vec![0, 1, 2, 0, 1, 3]);
        assert!((chunk_b.positions_f32[3] - 1.0).abs() < 1e-6);
        assert!((chunk_b.positions_f32[7] - 2.0).abs() < 1e-6);
        assert!((chunk_b.positions_f32[11] - 3.0).abs() < 1e-6);

        // Out-of-bounds 1-based CoordIndex must return IndexOutOfBounds.
        let bad_step = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#20 = IFCCARTESIANPOINTLIST3D(((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)));\n",
            "#21 = IFCTRIANGULATEDFACESET(#20, $, .T., ((1, 2, 4)), $);\n",
            "#22 = IFCSHAPEREPRESENTATION(#10, 'Body', 'Tessellation', (#21));\n",
            "#23 = IFCPRODUCTDEFINITIONSHAPE($, $, (#22));\n",
            "#30 = IFCWALL('0000000000000000000030', $, 'Bad', $, $, $, #23, $);\n",
        ));
        let bad_idx = index_bytes(&bad_step, &limits)?;
        let bad_inv = build_inverse_graph(&bad_step, &bad_idx, &limits)?;
        let bad_pl = build_placement_table_bytes(&bad_step, &bad_idx, &limits)?;
        assert!(matches!(
            tessellate_products_bytes(&bad_step, &bad_idx, &bad_inv, &bad_pl, &config, &limits),
            Err(GeomError::IndexOutOfBounds {
                entity_id: 21,
                index: 4,
                len: 3
            })
        ));
        Ok(())
    }

    #[test]
    fn extrusions_rectangle_circle_l_shape_and_invalid_polygons()
    -> Result<(), Box<dyn std::error::Error>> {
        let limits = ScanLimits::default();
        let config = TessellationConfig {
            circle_segments: 16,
            ..TessellationConfig::default()
        };

        // Rectangle + Circle + clockwise non-convex L-shaped polygon + MappedItem.
        let step = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'P', $, $, $, $, (#10), #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n",
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#11 = IFCDIRECTION((0., 0., 1.));\n",
            // #20: Rectangle 2 x 4 x 3 -> 24 verts, 12 tris.
            "#20 = IFCRECTANGLEPROFILEDEF(.AREA., $, $, 2., 4.);\n",
            "#21 = IFCEXTRUDEDAREASOLID(#20, $, #11, 3.);\n",
            "#22 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#21));\n",
            "#23 = IFCPRODUCTDEFINITIONSHAPE($, $, (#22));\n",
            "#24 = IFCWALL('0000000000000000000024', $, 'Box', $, $, $, #23, $);\n",
            // #30: Circle radius 1.5, depth 2.0 -> 4 * 16 = 64 verts, 2*(16-2) + 2*16 = 60 tris.
            "#30 = IFCCIRCLEPROFILEDEF(.AREA., $, $, 1.5);\n",
            "#31 = IFCEXTRUDEDAREASOLID(#30, $, #11, 2.);\n",
            "#32 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#31));\n",
            "#33 = IFCPRODUCTDEFINITIONSHAPE($, $, (#32));\n",
            "#34 = IFCCOLUMN('0000000000000000000034', $, 'Cyl', $, $, $, #33, $);\n",
            // #40: Clockwise non-convex L-shape -> normalized CCW -> 6*6 = 36 verts, 2*4 + 2*6 = 20 tris.
            "#41 = IFCCARTESIANPOINT((0., 0.));\n",
            "#42 = IFCCARTESIANPOINT((0., 2.));\n",
            "#43 = IFCCARTESIANPOINT((1., 2.));\n",
            "#44 = IFCCARTESIANPOINT((1., 1.));\n",
            "#45 = IFCCARTESIANPOINT((2., 1.));\n",
            "#46 = IFCCARTESIANPOINT((2., 0.));\n",
            "#47 = IFCPOLYLINE((#41, #42, #43, #44, #45, #46, #41));\n",
            "#48 = IFCARBITRARYCLOSEDPROFILEDEF(.AREA., $, #47);\n",
            "#49 = IFCEXTRUDEDAREASOLID(#48, $, #11, 1.5);\n",
            "#50 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#49));\n",
            "#51 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#52 = IFCAXIS2PLACEMENT3D(#51, $, $);\n",
            "#53 = IFCREPRESENTATIONMAP(#52, #50);\n",
            "#54 = IFCCARTESIANPOINT((10., 0., 0.));\n",
            "#55 = IFCCARTESIANTRANSFORMATIONOPERATOR3D($, $, #54, 1., $);\n",
            "#56 = IFCMAPPEDITEM(#53, #55);\n",
            "#57 = IFCSHAPEREPRESENTATION(#10, 'Body', 'MappedRepresentation', (#56));\n",
            "#58 = IFCPRODUCTDEFINITIONSHAPE($, $, (#57));\n",
            "#59 = IFCSLAB('0000000000000000000059', $, 'LSlab', $, $, $, #58, $);\n",
        ));

        let idx = index_bytes(&step, &limits)?;
        let inv = build_inverse_graph(&step, &idx, &limits)?;
        let pl = build_placement_table_bytes(&step, &idx, &limits)?;
        let chunk = tessellate_products_bytes(&step, &idx, &inv, &pl, &config, &limits)?;

        assert_eq!(chunk.element_ids, vec![24, 34, 59]);
        assert_eq!(chunk.vertex_count(), 24 + 64 + 36);
        assert_eq!(chunk.triangle_count(), 12 + 60 + 20);

        // Verify mapped L-slab AABB is shifted to x in [10, 12], y in [0, 2], z in [0, 1.5].
        let l_aabb = &chunk.aabbs_f32[12..18];
        assert!((l_aabb[0] - 10.0).abs() < 1e-6);
        assert!((l_aabb[1] - 0.0).abs() < 1e-6);
        assert!((l_aabb[2] - 0.0).abs() < 1e-6);
        assert!((l_aabb[3] - 12.0).abs() < 1e-6);
        assert!((l_aabb[4] - 2.0).abs() < 1e-6);
        assert!((l_aabb[5] - 1.5).abs() < 1e-6);

        // Self-intersecting bowtie polygon must be rejected.
        let bowtie = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#11 = IFCDIRECTION((0., 0., 1.));\n",
            "#41 = IFCCARTESIANPOINT((0., 0.));\n",
            "#42 = IFCCARTESIANPOINT((2., 2.));\n",
            "#43 = IFCCARTESIANPOINT((2., 0.));\n",
            "#44 = IFCCARTESIANPOINT((0., 2.));\n",
            "#47 = IFCPOLYLINE((#41, #42, #43, #44, #41));\n",
            "#48 = IFCARBITRARYCLOSEDPROFILEDEF(.AREA., $, #47);\n",
            "#49 = IFCEXTRUDEDAREASOLID(#48, $, #11, 1.0);\n",
            "#50 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#49));\n",
            "#58 = IFCPRODUCTDEFINITIONSHAPE($, $, (#50));\n",
            "#59 = IFCWALL('0000000000000000000059', $, 'Bowtie', $, $, $, #58, $);\n",
        ));
        let b_idx = index_bytes(&bowtie, &limits)?;
        let b_inv = build_inverse_graph(&bowtie, &b_idx, &limits)?;
        let b_pl = build_placement_table_bytes(&bowtie, &b_idx, &limits)?;
        assert!(matches!(
            tessellate_products_bytes(&bowtie, &b_idx, &b_inv, &b_pl, &config, &limits),
            Err(GeomError::InvalidGeometry { .. })
        ));

        // Collinear degenerate polygon must be rejected.
        let degenerate = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#11 = IFCDIRECTION((0., 0., 1.));\n",
            "#41 = IFCCARTESIANPOINT((0., 0.));\n",
            "#42 = IFCCARTESIANPOINT((1., 0.));\n",
            "#43 = IFCCARTESIANPOINT((2., 0.));\n",
            "#47 = IFCPOLYLINE((#41, #42, #43, #41));\n",
            "#48 = IFCARBITRARYCLOSEDPROFILEDEF(.AREA., $, #47);\n",
            "#49 = IFCEXTRUDEDAREASOLID(#48, $, #11, 1.0);\n",
            "#50 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#49));\n",
            "#58 = IFCPRODUCTDEFINITIONSHAPE($, $, (#50));\n",
            "#59 = IFCWALL('0000000000000000000059', $, 'Line', $, $, $, #58, $);\n",
        ));
        let d_idx = index_bytes(&degenerate, &limits)?;
        let d_inv = build_inverse_graph(&degenerate, &d_idx, &limits)?;
        let d_pl = build_placement_table_bytes(&degenerate, &d_idx, &limits)?;
        assert!(matches!(
            tessellate_products_bytes(&degenerate, &d_idx, &d_inv, &d_pl, &config, &limits),
            Err(GeomError::InvalidGeometry { .. })
        ));

        Ok(())
    }

    #[test]
    fn apply_world_transforms_computes_unit_normals_exact_aabbs_and_zero_area_stability()
    -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let limits = ScanLimits::default();

        // 1m x 2m x 3m box rotated 90 deg around Z and translated to (3, 0, 0).
        let step = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'P', $, $, $, $, (#10), #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n",
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#11 = IFCDIRECTION((0., 0., 1.));\n",
            "#12 = IFCCARTESIANPOINT((3., 0., 0.));\n",
            "#13 = IFCDIRECTION((0., 1., 0.));\n",
            "#14 = IFCAXIS2PLACEMENT3D(#12, #11, #13);\n",
            "#15 = IFCLOCALPLACEMENT($, #14);\n",
            "#20 = IFCRECTANGLEPROFILEDEF(.AREA., $, $, 1., 2.);\n",
            "#21 = IFCEXTRUDEDAREASOLID(#20, $, #11, 3.);\n",
            "#22 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#21));\n",
            "#23 = IFCPRODUCTDEFINITIONSHAPE($, $, (#22));\n",
            "#24 = IFCWALL('0000000000000000000024', $, 'Box', $, $, #15, #23, $);\n",
        ));

        let idx = index_bytes(&step, &limits)?;
        let inv = build_inverse_graph(&step, &idx, &limits)?;
        let pl = build_placement_table_bytes(&step, &idx, &limits)?;
        let config = TessellationConfig::default();

        let chunk = tessellate_products_bytes(&step, &idx, &inv, &pl, &config, &limits)?;
        let local_buf = chunk.upload::<CpuRuntime>(&device)?;

        let world_mats =
            eval_world_matrices_shifted::<CpuRuntime>(&client, &pl, [0.0; 3], DType::F32)?;
        let elem_mats =
            eval_product_matrices::<CpuRuntime>(&client, &world_mats, &local_buf.placement_slots)?;
        let world_buf = local_buf.apply_world_transforms(&client, &elem_mats)?;

        let normals: Vec<f32> = world_buf.normals.try_to_vec()?;
        for n in normals.as_chunks::<3>().0 {
            let mag = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((mag - 1.0).abs() < 1e-5, "non-unit normal mag {mag}");
        }

        let aabbs: Vec<f32> = world_buf.aabbs.try_to_vec()?;
        assert_eq!(aabbs.len(), 6);
        assert!((aabbs[0] - 2.0).abs() < 1e-5);
        assert!((aabbs[1] - (-0.5)).abs() < 1e-5);
        assert!((aabbs[2] - 0.0).abs() < 1e-5);
        assert!((aabbs[3] - 4.0).abs() < 1e-5);
        assert!((aabbs[4] - 0.5).abs() < 1e-5);
        assert!((aabbs[5] - 3.0).abs() < 1e-5);

        // Zero-area degenerate triangle must produce finite zero normals without NaN/Inf.
        let deg_chunk = HostMeshChunk {
            positions_f32: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            normals_f32: vec![0.0; 9],
            indices_i32: vec![0, 1, 2],
            aabbs_f32: vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            element_ids: vec![1],
            vertex_element: vec![0, 0, 0],
            placement_slots: vec![ifcr_schema::NO_PARENT],
        };
        let deg_buf = deg_chunk.upload::<CpuRuntime>(&device)?;
        let id_mat = Tensor::<CpuRuntime>::from_slice(
            &[
                1.0_f32, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                0.0, 0.0, 0.0, 1.0,
            ],
            &[1, 4, 4],
            &device,
        )?;
        let deg_world = deg_buf.apply_world_transforms(&client, &id_mat)?;
        let deg_normals: Vec<f32> = deg_world.normals.try_to_vec()?;
        assert!(deg_normals.iter().all(|v| v.is_finite() && *v == 0.0));

        // Short-circuit empty MeshBuffer.
        let empty = MeshBuffer::<CpuRuntime>::empty(&device, DType::F32)?;
        let empty_mats = Tensor::<CpuRuntime>::empty(&[0, 4, 4], DType::F32, &device)?;
        let empty_out = empty.apply_world_transforms(&client, &empty_mats)?;
        assert!(empty_out.is_empty());
        assert_eq!(empty_out.origin_shift_m, [0.0; 3]);

        Ok(())
    }

    #[test]
    fn geodetic_origin_shift_gdm2000_preserves_submillimeter_f32_precision()
    -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let limits = ScanLimits::default();

        // Malaysian GDM2000 coordinates (X = 400,000 m, Y = 4,500,000 m) with 0.25 mm details.
        let shift = [400_000.0, 4_500_000.0, 0.0];
        let step = wrap_step(concat!(
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#20 = IFCCARTESIANPOINTLIST3D((\n",
            "  (400000.00025, 4500000.00025, 1.00025),\n",
            "  (400000.00125, 4500000.00025, 1.00025),\n",
            "  (400000.00125, 4500000.00125, 1.00025),\n",
            "  (400000.00025, 4500000.00125, 1.00025)\n",
            "));\n",
            "#21 = IFCINDEXEDPOLYGONALFACE((1, 2, 3, 4));\n",
            "#22 = IFCPOLYGONALFACESET(#20, .F., (#21), $);\n",
            "#23 = IFCSHAPEREPRESENTATION(#10, 'Body', 'Tessellation', (#22));\n",
            "#24 = IFCPRODUCTDEFINITIONSHAPE($, $, (#23));\n",
            "#25 = IFCSLAB('0000000000000000000025', $, 'GeoSlab', $, $, $, #24, $);\n",
        ));

        let idx = index_bytes(&step, &limits)?;
        let inv = build_inverse_graph(&step, &idx, &limits)?;
        let pl = build_placement_table_bytes(&step, &idx, &limits)?;

        // Without origin shift, 4,500,000.00125 - 4,500,000.00025 collapses completely in f32!
        let unshifted = tessellate_products_bytes(
            &step,
            &idx,
            &inv,
            &pl,
            &TessellationConfig::default(),
            &limits,
        )?;
        assert_eq!(unshifted.positions_f32[1], unshifted.positions_f32[7]);

        // With f64 origin_shift_m in TessellationConfig, f32 output preserves 0.25 mm features!
        let cfg_shifted = TessellationConfig {
            origin_shift_m: shift,
            ..TessellationConfig::default()
        };
        let shifted = tessellate_products_bytes(&step, &idx, &inv, &pl, &cfg_shifted, &limits)?;
        assert!((shifted.positions_f32[0] - 0.00025).abs() < 1e-6);
        assert!((shifted.positions_f32[1] - 0.00025).abs() < 1e-6);
        assert!((shifted.positions_f32[2] - 1.00025).abs() < 1e-6);
        assert!((shifted.positions_f32[3] - 0.00125).abs() < 1e-6);
        assert!((shifted.positions_f32[7] - 0.00125).abs() < 1e-6);
        assert!((shifted.aabbs_f32[0] - 0.00025).abs() < 1e-6);
        assert!((shifted.aabbs_f32[4] - 0.00125).abs() < 1e-6);

        let mb_tagged = shifted.upload_shifted::<CpuRuntime>(&device, shift)?;
        assert_eq!(mb_tagged.origin_shift_m, shift);

        // Also test F64 MeshBuffer -> narrow_to_f32_shifted on device!
        let pos64 = Tensor::<CpuRuntime>::from_slice(
            &[
                400_000.000_25_f64,
                4_500_000.000_25,
                1.000_25,
                400_000.001_25,
                4_500_000.000_25,
                1.000_25,
                400_000.000_25,
                4_500_000.001_25,
                1.000_25,
            ],
            &[3, 3],
            &device,
        )?;
        let nrm64 = Tensor::<CpuRuntime>::from_slice(
            &[0.0_f64, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            &[3, 3],
            &device,
        )?;
        let idx_t = Tensor::<CpuRuntime>::from_slice(&[0_i32, 1, 2], &[1, 3], &device)?;
        let v_elem = Tensor::<CpuRuntime>::from_slice(&[0_i32, 0, 0], &[3], &device)?;
        let aabbs64 = Tensor::<CpuRuntime>::from_slice(
            &[
                400_000.000_25_f64,
                4_500_000.000_25,
                1.000_25,
                400_000.001_25,
                4_500_000.001_25,
                1.000_25,
            ],
            &[1, 6],
            &device,
        )?;
        let mb64 = MeshBuffer {
            positions: pos64,
            normals: nrm64,
            indices: idx_t,
            aabbs: aabbs64,
            element_ids: vec![25],
            vertex_element: v_elem,
            placement_slots: vec![ifcr_schema::NO_PARENT],
            origin_shift_m: [0.0; 3],
        };
        let mb32 = mb64.narrow_to_f32_shifted(&client, shift)?;
        assert_eq!(mb32.positions.dtype(), DType::F32);
        assert_eq!(mb32.origin_shift_m, shift);
        let p32: Vec<f32> = mb32.positions.try_to_vec()?;
        assert!((p32[0] - 0.00025).abs() < 1e-6);
        assert!((p32[1] - 0.00025).abs() < 1e-6);
        assert!((p32[3] - 0.00125).abs() < 1e-6);
        assert!((p32[7] - 0.00125).abs() < 1e-6);

        Ok(())
    }
}
