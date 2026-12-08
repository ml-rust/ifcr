use std::collections::{HashMap, HashSet};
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

use crate::boolean::{build_axis_box_mesh, read_bounding_box};
use crate::brep::{
    orient_open_shell_consistent, tessellate_polygonal_face_set_oriented,
    tessellate_surface_model_oriented,
};
use crate::config::TessellationConfig;
use crate::csg::{BooleanOp, boolean_csg};
use crate::curve::read_curve_segments_3d;
use crate::diagnostics::{DiagnosticReason, ImportDiagnosticReport};
use crate::error::GeomError;
use crate::instancing::{
    CachedProto, InstancedScene, MappedInstance, MappedMeshProto, ProtoCache, ProtoNote,
};
use crate::polygon::normalize_and_triangulate_polygon;
use crate::profile::{SweptProfile2D, read_swept_profile_2d};
use crate::step_io::{
    EntityReader, IDENTITY_MAT4, cross3, det3_mat4, dist3, invalid_geom, inverse_rigid_mat4,
    mul_mat4, normalize3, opt_bool, opt_entity_ref, opt_real, opt_string, parse_pn_index_at,
    read_axis2_placement_3d, read_cartesian_transform_op, read_direction, read_point_list_3d_m,
    req_entity_ref, req_entity_ref_list, req_list, req_real, resolve_face_index, transform_point3,
    value_as_i64,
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

const DEFAULT_AXIS_WALL_THICKNESS_M: f64 = 0.2;
const DEFAULT_AXIS_WALL_HEIGHT_M: f64 = 3.0;

fn resolve_angle_to_radians_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    limits: &ScanLimits,
) -> Result<f64, GeomError> {
    if index.types.id_of("IFCREVOLVEDAREASOLID").is_some()
        || index.types.id_of("IFCTRIMMEDCURVE").is_some()
    {
        Ok(UnitContext::from_bytes(bytes, index, limits)?.angle_to_radians)
    } else {
        Ok(1.0)
    }
}

fn resolve_angle_to_radians_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    limits: &ScanLimits,
) -> Result<f64, GeomError> {
    if index.types.id_of("IFCREVOLVEDAREASOLID").is_some()
        || index.types.id_of("IFCTRIMMEDCURVE").is_some()
    {
        Ok(UnitContext::from_reader(reader, index, limits)?.angle_to_radians)
    } else {
        Ok(1.0)
    }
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
    let (chunk, _) =
        tessellate_products_with_report_bytes(bytes, index, inverse, placements, config, limits)?;
    Ok(chunk)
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
    let (chunk, _) =
        tessellate_products_with_report_reader(reader, index, inverse, placements, config, limits)?;
    Ok(chunk)
}

/// Tessellates all `IfcProduct` shapes from an in-memory STEP byte slice, returning both the
/// [`HostMeshChunk`] and a structured [`ImportDiagnosticReport`] with zero silent drops.
pub fn tessellate_products_with_report_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    inverse: &InverseGraph,
    placements: &PlacementTable,
    config: &TessellationConfig,
    limits: &ScanLimits,
) -> Result<(HostMeshChunk, ImportDiagnosticReport), GeomError> {
    let angle_to_radians = resolve_angle_to_radians_bytes(bytes, index, limits)?;
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    tessellate_products_impl(&mut reader, inverse, placements, angle_to_radians, config)
}

/// Tessellates all `IfcProduct` shapes from a seekable STEP stream, returning both the
/// [`HostMeshChunk`] and a structured [`ImportDiagnosticReport`] with zero silent drops.
pub fn tessellate_products_with_report_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    inverse: &InverseGraph,
    placements: &PlacementTable,
    config: &TessellationConfig,
    limits: &ScanLimits,
) -> Result<(HostMeshChunk, ImportDiagnosticReport), GeomError> {
    let angle_to_radians = resolve_angle_to_radians_reader(reader, index, limits)?;
    let mut ent_reader = EntityReader::from_reader(reader, index, limits);
    tessellate_products_impl(
        &mut ent_reader,
        inverse,
        placements,
        angle_to_radians,
        config,
    )
}

/// Tessellates all `IfcProduct` shapes from an in-memory STEP byte slice into an [`InstancedScene`]
/// that separates shared `IfcMappedItem` prototypes from unique world-space meshes.
pub fn tessellate_products_instanced_bytes(
    bytes: &[u8],
    index: &EntityIndex,
    inverse: &InverseGraph,
    placements: &PlacementTable,
    config: &TessellationConfig,
    limits: &ScanLimits,
) -> Result<InstancedScene, GeomError> {
    let angle_to_radians = resolve_angle_to_radians_bytes(bytes, index, limits)?;
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    tessellate_products_instanced_impl(&mut reader, inverse, placements, angle_to_radians, config)
}

/// Tessellates all `IfcProduct` shapes from a seekable STEP stream into an [`InstancedScene`]
/// that separates shared `IfcMappedItem` prototypes from unique world-space meshes.
pub fn tessellate_products_instanced_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    inverse: &InverseGraph,
    placements: &PlacementTable,
    config: &TessellationConfig,
    limits: &ScanLimits,
) -> Result<InstancedScene, GeomError> {
    let angle_to_radians = resolve_angle_to_radians_reader(reader, index, limits)?;
    let mut ent_reader = EntityReader::from_reader(reader, index, limits);
    tessellate_products_instanced_impl(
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

struct TessContext<'a, 'r, R: Read + Seek> {
    reader: &'a mut EntityReader<'r, R>,
    inverse: &'a InverseGraph,
    length_to_meters: f64,
    angle_to_radians: f64,
    config: &'a TessellationConfig,
    proto_cache: &'a mut ProtoCache,
    visiting_reprs: &'a mut Vec<u64>,
    emitted_proto_notes: HashSet<u64>,
}

#[derive(Default)]
struct ProductEval {
    mapped: Vec<(u64, [f64; 16])>,
    direct: TriMesh,
    notes: Vec<ProtoNote>,
    had_body_repr: bool,
    axis_repr_ids: Vec<u64>,
    box_repr_ids: Vec<u64>,
    ignored_idents: Vec<String>,
}

impl ProductEval {
    fn is_empty(&self) -> bool {
        self.mapped.is_empty() && self.direct.is_empty()
    }
}

fn validate_units_and_config(
    placements: &PlacementTable,
    angle_to_radians: f64,
    config: &TessellationConfig,
) -> Result<f64, GeomError> {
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
    Ok(scale)
}

fn tessellate_products_impl<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    inverse: &InverseGraph,
    placements: &PlacementTable,
    angle_to_radians: f64,
    config: &TessellationConfig,
) -> Result<(HostMeshChunk, ImportDiagnosticReport), GeomError> {
    let scale = validate_units_and_config(placements, angle_to_radians, config)?;
    let product_triples = collect_product_shapes(reader, inverse)?;

    let mut proto_cache = ProtoCache::new();
    let mut visiting = Vec::new();
    let mut ctx = TessContext {
        reader,
        inverse,
        length_to_meters: scale,
        angle_to_radians,
        config,
        proto_cache: &mut proto_cache,
        visiting_reprs: &mut visiting,
        emitted_proto_notes: HashSet::new(),
    };

    let mut report = ImportDiagnosticReport::new();
    let (host_to_openings, opening_meshes, world_mats) =
        prepare_void_openings(&mut ctx, placements, &product_triples, &mut report)?;

    let mut chunk = HostMeshChunk::new();
    let mut elem = ElementGeomBuilder::default();
    let shift = config.origin_shift_m;

    for (product_id, product_type, pds_id) in product_triples {
        if config.skip_opening_elements && product_type == "IFCOPENINGELEMENT" {
            continue;
        }
        report.total_products += 1;
        elem.clear();

        let mut eval = evaluate_product(&mut ctx, product_id, &product_type, pds_id)?;
        let mapped_count = eval.mapped.len();

        if let Some(opening_ids) = host_to_openings.get(&product_id)
            && !eval.is_empty()
        {
            materialize_mapped_into_direct(&mut eval, ctx.proto_cache, config)?;
            apply_openings_to_mesh(
                product_id,
                &product_type,
                opening_ids,
                &opening_meshes,
                placements,
                &world_mats,
                config,
                &mut eval.direct,
                &mut eval.notes,
            )?;
        }

        push_product_notes(&mut eval, &mut report, product_id, &product_type);

        if eval.is_empty() {
            report.skipped_count += 1;
            continue;
        }

        if !eval.direct.is_empty() {
            append_chunk_with_normals(&eval.direct.verts, &eval.direct.tris, config, &mut elem)?;
        }
        for &(proto_id, xform) in &eval.mapped {
            if let Some(cached) = ctx.proto_cache.get(proto_id) {
                append_transformed_mesh_with_normals(&cached.mesh, xform, config, &mut elem)?;
            }
        }

        if elem.positions.is_empty() || elem.indices.is_empty() {
            report.skipped_count += 1;
            report.push(
                product_id,
                product_type,
                DiagnosticReason::EmptyGeometry,
                "product produced zero triangles after tessellation",
            );
            continue;
        }

        report.tessellated_count += 1;
        report.instanced_count += mapped_count;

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

    Ok((chunk, report))
}

fn tessellate_products_instanced_impl<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    inverse: &InverseGraph,
    placements: &PlacementTable,
    angle_to_radians: f64,
    config: &TessellationConfig,
) -> Result<InstancedScene, GeomError> {
    let scale = validate_units_and_config(placements, angle_to_radians, config)?;
    let product_triples = collect_product_shapes(reader, inverse)?;

    let mut proto_cache = ProtoCache::new();
    let mut visiting = Vec::new();
    let mut ctx = TessContext {
        reader,
        inverse,
        length_to_meters: scale,
        angle_to_radians,
        config,
        proto_cache: &mut proto_cache,
        visiting_reprs: &mut visiting,
        emitted_proto_notes: HashSet::new(),
    };

    let mut scene = InstancedScene::new();
    let (host_to_openings, opening_meshes, mut world_mats) = prepare_void_openings(
        &mut ctx,
        placements,
        &product_triples,
        &mut scene.diagnostics,
    )?;
    if world_mats.is_empty() && !placements.is_empty() {
        world_mats = placements.eval_world_matrices_cpu();
    }

    let mut inserted_protos: HashSet<u64> = HashSet::new();
    let shift = config.origin_shift_m;

    for (product_id, product_type, pds_id) in product_triples {
        if config.skip_opening_elements && product_type == "IFCOPENINGELEMENT" {
            continue;
        }
        scene.diagnostics.total_products += 1;

        let mut eval = evaluate_product(&mut ctx, product_id, &product_type, pds_id)?;

        if let Some(opening_ids) = host_to_openings.get(&product_id)
            && !eval.is_empty()
        {
            materialize_mapped_into_direct(&mut eval, ctx.proto_cache, config)?;
            apply_openings_to_mesh(
                product_id,
                &product_type,
                opening_ids,
                &opening_meshes,
                placements,
                &world_mats,
                config,
                &mut eval.direct,
                &mut eval.notes,
            )?;
        }

        push_product_notes(&mut eval, &mut scene.diagnostics, product_id, &product_type);

        if eval.is_empty() {
            scene.diagnostics.skipped_count += 1;
            continue;
        }

        let product_world_mat = lookup_product_world_mat(placements, &world_mats, product_id);
        let mut emitted_any = false;

        for (proto_id, item_xform) in eval.mapped {
            let Some(cached) = ctx.proto_cache.get(proto_id) else {
                continue;
            };
            if cached.mesh.is_empty() {
                continue;
            }
            if inserted_protos.insert(proto_id) {
                scene.protos.push(MappedMeshProto {
                    proto_id,
                    mesh: cached.mesh.clone(),
                });
            }
            let mut world_transform = mul_mat4(product_world_mat, item_xform);
            world_transform[12] -= shift[0];
            world_transform[13] -= shift[1];
            world_transform[14] -= shift[2];
            scene.instances.push(MappedInstance {
                proto_id,
                entity_id: product_id,
                world_transform,
            });
            scene.diagnostics.instanced_count += 1;
            emitted_any = true;
        }

        if !eval.direct.is_empty() {
            let mut world_mesh = eval.direct;
            world_mesh.transform(product_world_mat);
            if shift != [0.0; 3] {
                for v in &mut world_mesh.verts {
                    v[0] -= shift[0];
                    v[1] -= shift[1];
                    v[2] -= shift[2];
                }
            }
            scene.unique_meshes.push((product_id, world_mesh));
            emitted_any = true;
        }

        if emitted_any {
            scene.diagnostics.tessellated_count += 1;
        } else {
            scene.diagnostics.skipped_count += 1;
            scene.diagnostics.push(
                product_id,
                product_type,
                DiagnosticReason::EmptyGeometry,
                "product produced zero triangles",
            );
        }
    }

    Ok(scene)
}

fn push_product_notes(
    eval: &mut ProductEval,
    report: &mut ImportDiagnosticReport,
    product_id: u64,
    product_type: &str,
) {
    let has_skip_reason = eval.notes.iter().any(|n| {
        matches!(
            n.reason,
            DiagnosticReason::UnsupportedRepresentation
                | DiagnosticReason::UnsupportedProfile
                | DiagnosticReason::EmptyGeometry
        )
    });
    for note in eval.notes.drain(..) {
        report.push(note.entity_id, note.entity_type, note.reason, note.detail);
    }
    if eval.is_empty() && !has_skip_reason {
        if !eval.ignored_idents.is_empty() || !eval.axis_repr_ids.is_empty() {
            report.push(
                product_id,
                product_type,
                DiagnosticReason::UnsupportedRepresentation,
                format!(
                    "product has no supported 'Body' representation (only: {})",
                    eval.ignored_idents.join(", ")
                ),
            );
        } else {
            report.push(
                product_id,
                product_type,
                DiagnosticReason::EmptyGeometry,
                "product shape representations yielded zero triangles",
            );
        }
    }
}

type VoidOpeningPrep = (
    HashMap<u64, Vec<u64>>,
    HashMap<u64, TriMesh>,
    Vec<[f64; 16]>,
);

fn prepare_void_openings<R: Read + Seek>(
    ctx: &mut TessContext<'_, '_, R>,
    placements: &PlacementTable,
    product_triples: &[(u64, String, u64)],
    report: &mut ImportDiagnosticReport,
) -> Result<VoidOpeningPrep, GeomError> {
    if !ctx.config.apply_void_openings {
        return Ok((HashMap::new(), HashMap::new(), Vec::new()));
    }
    let index = ctx.reader.index;
    let Some(void_tid) = index.types.id_of("IFCRELVOIDSELEMENT") else {
        return Ok((HashMap::new(), HashMap::new(), Vec::new()));
    };

    let product_map: HashMap<u64, (&str, u64)> = product_triples
        .iter()
        .map(|(id, ty, pds)| (*id, (ty.as_str(), *pds)))
        .collect();

    let mut host_to_openings: HashMap<u64, Vec<u64>> = HashMap::new();
    let mut opening_ids_needed: Vec<u64> = Vec::new();
    let mut missing_records: Vec<(u64, String, String)> = Vec::new();

    for (slot, &tid) in index.type_ids().iter().enumerate() {
        if tid != void_tid {
            continue;
        }
        let Some(span) = index.at(slot) else {
            continue;
        };
        if index.type_name(span.type_id) == Some(COMPLEX_TYPE_NAME) {
            continue;
        }
        let rel_rec = ctx.reader.read_simple_span(span)?;
        let host_id = req_entity_ref(&rel_rec, 4)?;
        let opening_id = req_entity_ref(&rel_rec, 5)?;
        if !product_map.contains_key(&host_id) {
            missing_records.push((
                host_id,
                "IFCPRODUCT".to_owned(),
                format!(
                    "IfcRelVoidsElement #{} references host #{} without tessellatable shape",
                    rel_rec.id, host_id
                ),
            ));
            continue;
        }
        if !product_map.contains_key(&opening_id) {
            missing_records.push((
                host_id,
                product_map
                    .get(&host_id)
                    .map(|(t, _)| (*t).to_owned())
                    .unwrap_or_else(|| "IFCPRODUCT".to_owned()),
                format!(
                    "IfcRelVoidsElement #{} references opening #{} without tessellatable shape",
                    rel_rec.id, opening_id
                ),
            ));
            continue;
        }
        host_to_openings
            .entry(host_id)
            .or_default()
            .push(opening_id);
        opening_ids_needed.push(opening_id);
    }

    for (eid, ety, detail) in missing_records {
        report.push(eid, ety, DiagnosticReason::MissingHostOpening, detail);
    }

    for openings in host_to_openings.values_mut() {
        openings.sort_unstable();
        openings.dedup();
    }
    opening_ids_needed.sort_unstable();
    opening_ids_needed.dedup();

    let mut opening_meshes = HashMap::with_capacity(opening_ids_needed.len());
    for opening_id in opening_ids_needed {
        if let Some(&(op_type, op_pds)) = product_map.get(&opening_id) {
            let mut op_eval = evaluate_product(ctx, opening_id, op_type, op_pds)?;
            materialize_mapped_into_direct(&mut op_eval, ctx.proto_cache, ctx.config)?;
            if !op_eval.direct.is_empty() {
                opening_meshes.insert(opening_id, op_eval.direct);
            }
        }
    }

    let world_mats = placements.eval_world_matrices_cpu();
    Ok((host_to_openings, opening_meshes, world_mats))
}

fn lookup_product_world_mat(
    placements: &PlacementTable,
    world_mats: &[[f64; 16]],
    product_id: u64,
) -> [f64; 16] {
    match placements.product_placement_slot(product_id) {
        Some(slot) if slot != NO_PARENT => world_mats
            .get(slot as usize)
            .copied()
            .unwrap_or(IDENTITY_MAT4),
        _ => IDENTITY_MAT4,
    }
}

fn materialize_mapped_into_direct(
    eval: &mut ProductEval,
    proto_cache: &ProtoCache,
    config: &TessellationConfig,
) -> Result<(), GeomError> {
    if eval.mapped.is_empty() {
        return Ok(());
    }
    for (proto_id, xform) in eval.mapped.drain(..) {
        if let Some(cached) = proto_cache.get(proto_id)
            && !cached.mesh.is_empty()
        {
            let mut m = cached.mesh.clone();
            m.transform(xform);
            eval.direct.merge(&m, config)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_openings_to_mesh(
    host_id: u64,
    host_type: &str,
    opening_ids: &[u64],
    opening_meshes: &HashMap<u64, TriMesh>,
    placements: &PlacementTable,
    world_mats: &[[f64; 16]],
    config: &TessellationConfig,
    host_mesh: &mut TriMesh,
    notes: &mut Vec<ProtoNote>,
) -> Result<(), GeomError> {
    let m_host = lookup_product_world_mat(placements, world_mats, host_id);
    let m_host_inv = inverse_rigid_mat4(m_host);

    for &opening_id in opening_ids {
        let Some(op_local) = opening_meshes.get(&opening_id) else {
            notes.push(ProtoNote {
                entity_id: host_id,
                entity_type: host_type.to_owned(),
                reason: DiagnosticReason::MissingHostOpening,
                detail: format!("opening #{opening_id} yielded empty geometry for host #{host_id}"),
            });
            continue;
        };
        let m_op = lookup_product_world_mat(placements, world_mats, opening_id);
        let m_rel = mul_mat4(m_host_inv, m_op);
        let mut op_in_host = op_local.clone();
        op_in_host.transform(m_rel);
        *host_mesh = boolean_csg(host_mesh, &op_in_host, BooleanOp::Difference, config)?;
    }
    Ok(())
}

fn collect_product_shapes<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    inverse: &InverseGraph,
) -> Result<Vec<(u64, String, u64)>, GeomError> {
    let index = reader.index;
    let Some(pds_tid) = index.types.id_of("IFCPRODUCTDEFINITIONSHAPE") else {
        return Ok(Vec::new());
    };

    let mut triples: Vec<(u64, String, u64)> = Vec::new();
    for (pds_slot, &tid) in index.type_ids().iter().enumerate() {
        if tid != pds_tid {
            continue;
        }
        let Some(&pds_id) = index.ids().get(pds_slot) else {
            continue;
        };
        for &ref_slot in inverse.referrers(pds_slot) {
            let Some(span) = index.at(ref_slot as usize) else {
                continue;
            };
            if index.type_name(span.type_id) == Some(COMPLEX_TYPE_NAME) {
                continue;
            }
            let rec = reader.read_simple_span(span)?;
            if rec.type_name == "IFCSHAPEASPECT" {
                continue;
            }
            if rec.args.get(6) == Some(&StepValue::EntityRef(pds_id)) {
                triples.push((rec.id, rec.type_name, pds_id));
            }
        }
    }

    triples.sort_unstable_by_key(|(id, _, pds)| (*id, *pds));
    triples.dedup_by_key(|(id, _, pds)| (*id, *pds));
    Ok(triples)
}

fn evaluate_product<R: Read + Seek>(
    ctx: &mut TessContext<'_, '_, R>,
    product_id: u64,
    product_type: &str,
    pds_id: u64,
) -> Result<ProductEval, GeomError> {
    let mut eval = ProductEval::default();
    let pds_rec = ctx.reader.read_simple(product_id, pds_id)?;
    if pds_rec.type_name != "IFCPRODUCTDEFINITIONSHAPE" {
        eval.notes.push(ProtoNote {
            entity_id: product_id,
            entity_type: product_type.to_owned(),
            reason: DiagnosticReason::UnsupportedRepresentation,
            detail: format!(
                "expected IFCPRODUCTDEFINITIONSHAPE, found {}",
                pds_rec.type_name
            ),
        });
        return Ok(eval);
    }

    let prefer_upward_z = is_upward_shell_type(product_type);
    let repr_ids = req_entity_ref_list(&pds_rec, 2)?;

    for repr_id in repr_ids {
        let repr_rec = ctx.reader.read_simple(pds_rec.id, repr_id)?;
        if repr_rec.type_name != "IFCSHAPEREPRESENTATION" {
            eval.notes.push(ProtoNote {
                entity_id: repr_rec.id,
                entity_type: repr_rec.type_name,
                reason: DiagnosticReason::UnsupportedRepresentation,
                detail: "non-IfcShapeRepresentation entry skipped".to_owned(),
            });
            continue;
        }
        let ident = opt_string(&repr_rec, 1)?.map(str::to_owned);
        if let Some(ref id_str) = ident {
            if id_str.eq_ignore_ascii_case("Axis") {
                eval.axis_repr_ids.push(repr_id);
                eval.ignored_idents.push(id_str.clone());
                continue;
            }
            if id_str.eq_ignore_ascii_case("Box") {
                eval.box_repr_ids.push(repr_id);
                eval.ignored_idents.push(id_str.clone());
                continue;
            }
            if is_ignored_repr_identifier(id_str) {
                eval.ignored_idents.push(id_str.clone());
                continue;
            }
            if id_str.eq_ignore_ascii_case("Body") {
                eval.had_body_repr = true;
            }
        }

        let item_ids = req_entity_ref_list(&repr_rec, 3)?;
        for item_id in item_ids {
            traverse_top_item(
                ctx,
                repr_rec.id,
                item_id,
                IDENTITY_MAT4,
                0,
                prefer_upward_z,
                &mut eval,
            )?;
        }
    }

    if eval.is_empty()
        && !eval.had_body_repr
        && ctx.config.axis_wall_fallback
        && is_wall_type(product_type)
        && !eval.axis_repr_ids.is_empty()
    {
        let mut fallback_mesh = TriMesh::new();
        for &axis_repr_id in &eval.axis_repr_ids {
            let sub = extrude_axis_wall_representation(ctx, product_id, axis_repr_id)?;
            fallback_mesh.merge(&sub, ctx.config)?;
        }
        if !fallback_mesh.is_empty() {
            eval.direct = fallback_mesh;
            eval.notes.push(ProtoNote {
                entity_id: product_id,
                entity_type: product_type.to_owned(),
                reason: DiagnosticReason::AxisFallbackExtrusion,
                detail:
                    "wall has 'Axis' representation without 'Body'; extruded fallback wall prism"
                        .to_owned(),
            });
        }
    }

    if eval.is_empty() && !eval.had_body_repr && !eval.box_repr_ids.is_empty() {
        let mut proxy_mesh = TriMesh::new();
        for &box_repr_id in &eval.box_repr_ids {
            let sub = tessellate_box_proxy_representation(ctx, box_repr_id)?;
            proxy_mesh.merge(&sub, ctx.config)?;
        }
        if !proxy_mesh.is_empty() {
            eval.direct = proxy_mesh;
            eval.notes.push(ProtoNote {
                entity_id: product_id,
                entity_type: product_type.to_owned(),
                reason: DiagnosticReason::ProxyFallback,
                detail: "element has no 'Body' representation; using 'Box' proxy geometry"
                    .to_owned(),
            });
        }
    }

    Ok(eval)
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

#[inline]
fn is_upward_shell_type(product_type: &str) -> bool {
    matches!(product_type, "IFCROOF" | "IFCSLAB")
}

#[inline]
fn is_wall_type(product_type: &str) -> bool {
    matches!(
        product_type,
        "IFCWALL" | "IFCWALLSTANDARDCASE" | "IFCWALLELEMENTEDCASE"
    )
}

fn traverse_top_item<R: Read + Seek>(
    ctx: &mut TessContext<'_, '_, R>,
    source_id: u64,
    item_id: u64,
    xform: [f64; 16],
    depth: usize,
    prefer_upward_z: bool,
    eval: &mut ProductEval,
) -> Result<(), GeomError> {
    let rec = ctx.reader.read_simple(source_id, item_id)?;
    if rec.type_name == "IFCMAPPEDITEM" {
        let (mapped_repr_id, m_item, next_depth) = resolve_mapped_item(ctx, &rec, depth)?;
        let next_xform = mul_mat4(xform, m_item);
        ensure_proto_cached(ctx, mapped_repr_id, next_depth, prefer_upward_z)?;
        let Some(cached) = ctx.proto_cache.get(mapped_repr_id) else {
            return Ok(());
        };
        let is_empty = cached.mesh.is_empty();
        let notes_clone = cached.notes.clone();
        if is_empty {
            eval.notes.extend(notes_clone);
            return Ok(());
        }
        if ctx.emitted_proto_notes.insert(mapped_repr_id) {
            eval.notes.extend(notes_clone);
        }
        eval.mapped.push((mapped_repr_id, next_xform));
        return Ok(());
    }

    let mut mesh = eval_local_item_with_diag(
        ctx.reader,
        &rec,
        0,
        ctx.length_to_meters,
        ctx.angle_to_radians,
        ctx.config,
        prefer_upward_z,
        &mut eval.notes,
    )?;
    if mesh.is_empty() {
        return Ok(());
    }
    mesh.transform(xform);
    eval.direct.merge(&mesh, ctx.config)
}

fn resolve_mapped_item<R: Read + Seek>(
    ctx: &mut TessContext<'_, '_, R>,
    rec: &EntityRecord,
    depth: usize,
) -> Result<(u64, [f64; 16], usize), GeomError> {
    let next_depth = depth + 1;
    if next_depth > ctx.config.max_repr_depth {
        return Err(GeomError::LimitExceeded {
            kind: "max_repr_depth",
            actual: next_depth as u64,
            limit: ctx.config.max_repr_depth as u64,
        });
    }
    let map_id = req_entity_ref(rec, 0)?;
    let target_id = opt_entity_ref(rec, 1)?;
    let map_rec = ctx.reader.read_simple(rec.id, map_id)?;
    if map_rec.type_name != "IFCREPRESENTATIONMAP" {
        return Err(invalid_geom(
            map_rec.id,
            &map_rec.type_name,
            "MappingSource must reference IfcRepresentationMap",
        ));
    }
    let origin_id = req_entity_ref(&map_rec, 0)?;
    let mapped_repr_id = req_entity_ref(&map_rec, 1)?;
    let m_origin =
        read_axis2_placement_3d(ctx.reader, map_rec.id, origin_id, ctx.length_to_meters)?;
    let m_target = match target_id {
        Some(id) => read_cartesian_transform_op(ctx.reader, rec.id, id, ctx.length_to_meters)?,
        None => IDENTITY_MAT4,
    };
    let m_item = mul_mat4(m_target, inverse_rigid_mat4(m_origin));
    Ok((mapped_repr_id, m_item, next_depth))
}

fn ensure_proto_cached<R: Read + Seek>(
    ctx: &mut TessContext<'_, '_, R>,
    mapped_repr_id: u64,
    current_depth: usize,
    prefer_upward_z: bool,
) -> Result<(), GeomError> {
    if ctx.visiting_reprs.contains(&mapped_repr_id) {
        return Err(invalid_geom(
            mapped_repr_id,
            "IFCSHAPEREPRESENTATION",
            "cyclic IfcMappedItem representation reference",
        ));
    }
    if let Some(cached) = ctx.proto_cache.get(mapped_repr_id) {
        let total_depth = current_depth.saturating_add(cached.sub_depth);
        if total_depth > ctx.config.max_repr_depth {
            return Err(GeomError::LimitExceeded {
                kind: "max_repr_depth",
                actual: total_depth as u64,
                limit: ctx.config.max_repr_depth as u64,
            });
        }
        return Ok(());
    }

    ctx.visiting_reprs.push(mapped_repr_id);
    let built = build_proto_uncached(ctx, mapped_repr_id, current_depth, prefer_upward_z);
    ctx.visiting_reprs.pop();
    let entry = built?;
    ctx.proto_cache.insert(mapped_repr_id, entry);
    Ok(())
}

fn build_proto_uncached<R: Read + Seek>(
    ctx: &mut TessContext<'_, '_, R>,
    mapped_repr_id: u64,
    current_depth: usize,
    prefer_upward_z: bool,
) -> Result<CachedProto, GeomError> {
    let mut mesh = TriMesh::new();
    let mut notes = Vec::new();
    let mut max_sub_depth = 0_usize;

    eval_repr_into_trimesh(
        ctx,
        mapped_repr_id,
        mapped_repr_id,
        IDENTITY_MAT4,
        current_depth,
        0,
        prefer_upward_z,
        &mut max_sub_depth,
        &mut mesh,
        &mut notes,
    )?;

    Ok(CachedProto {
        mesh,
        sub_depth: max_sub_depth,
        notes,
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_repr_into_trimesh<R: Read + Seek>(
    ctx: &mut TessContext<'_, '_, R>,
    source_id: u64,
    repr_id: u64,
    xform: [f64; 16],
    abs_depth: usize,
    rel_depth: usize,
    prefer_upward_z: bool,
    max_sub_depth: &mut usize,
    out_mesh: &mut TriMesh,
    notes: &mut Vec<ProtoNote>,
) -> Result<(), GeomError> {
    let rec = ctx.reader.read_simple(source_id, repr_id)?;
    if rec.type_name != "IFCSHAPEREPRESENTATION" {
        notes.push(ProtoNote {
            entity_id: rec.id,
            entity_type: rec.type_name,
            reason: DiagnosticReason::UnsupportedRepresentation,
            detail: "mapped representation is not IfcShapeRepresentation".to_owned(),
        });
        return Ok(());
    }
    if let Some(ident) = opt_string(&rec, 1)?
        && is_ignored_repr_identifier(ident)
    {
        return Ok(());
    }

    let item_ids = req_entity_ref_list(&rec, 3)?;
    for item_id in item_ids {
        let item_rec = ctx.reader.read_simple(rec.id, item_id)?;
        if item_rec.type_name == "IFCMAPPEDITEM" {
            let (nested_repr_id, m_item, next_abs) =
                resolve_mapped_item(ctx, &item_rec, abs_depth)?;
            let next_rel = rel_depth + 1;
            let next_xform = mul_mat4(xform, m_item);
            ensure_proto_cached(ctx, nested_repr_id, next_abs, prefer_upward_z)?;
            let nested_opt = ctx.proto_cache.get(nested_repr_id).map(|nested| {
                (
                    nested.sub_depth,
                    nested.notes.clone(),
                    if nested.mesh.is_empty() {
                        None
                    } else {
                        Some(nested.mesh.clone())
                    },
                )
            });
            if let Some((sub_depth, nested_notes, mesh_opt)) = nested_opt {
                *max_sub_depth = (*max_sub_depth).max(next_rel + sub_depth);
                notes.extend(nested_notes);
                if let Some(mut sub) = mesh_opt {
                    sub.transform(next_xform);
                    out_mesh.merge(&sub, ctx.config)?;
                }
            }
        } else {
            let mut sub = eval_local_item_with_diag(
                ctx.reader,
                &item_rec,
                0,
                ctx.length_to_meters,
                ctx.angle_to_radians,
                ctx.config,
                prefer_upward_z,
                notes,
            )?;
            if !sub.is_empty() {
                sub.transform(xform);
                out_mesh.merge(&sub, ctx.config)?;
            }
        }
    }
    Ok(())
}

pub(crate) fn eval_local_item<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    bool_depth: usize,
    length_to_meters: f64,
    angle_to_radians: f64,
    config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
    let mut notes = Vec::new();
    eval_local_item_with_diag(
        reader,
        rec,
        bool_depth,
        length_to_meters,
        angle_to_radians,
        config,
        false,
        &mut notes,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_local_item_with_diag<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    bool_depth: usize,
    length_to_meters: f64,
    angle_to_radians: f64,
    config: &TessellationConfig,
    prefer_upward_z: bool,
    notes: &mut Vec<ProtoNote>,
) -> Result<TriMesh, GeomError> {
    match rec.type_name.as_str() {
        "IFCTRIANGULATEDFACESET" => {
            let (mesh, normalized) = tessellate_triangulated_face_set_mesh(
                reader,
                rec,
                length_to_meters,
                config,
                prefer_upward_z,
            )?;
            if normalized {
                notes.push(ProtoNote {
                    entity_id: rec.id,
                    entity_type: rec.type_name.clone(),
                    reason: DiagnosticReason::WindingNormalized,
                    detail: "normalized open-shell IfcTriangulatedFaceSet winding".to_owned(),
                });
            }
            Ok(mesh)
        }
        "IFCPOLYGONALFACESET" => {
            let (mesh, normalized) = tessellate_polygonal_face_set_oriented(
                reader,
                rec,
                length_to_meters,
                config,
                prefer_upward_z,
            )?;
            if normalized {
                notes.push(ProtoNote {
                    entity_id: rec.id,
                    entity_type: rec.type_name.clone(),
                    reason: DiagnosticReason::WindingNormalized,
                    detail: "normalized open-shell IfcPolygonalFaceSet winding".to_owned(),
                });
            }
            Ok(mesh)
        }
        "IFCFACETEDBREP" | "IFCFACETEDBREPWITHVOIDS" => {
            crate::brep::tessellate_faceted_brep(reader, rec, length_to_meters, config)
        }
        "IFCFACEBASEDSURFACEMODEL" | "IFCSHELLBASEDSURFACEMODEL" => {
            let (mesh, normalized) = tessellate_surface_model_oriented(
                reader,
                rec,
                length_to_meters,
                config,
                prefer_upward_z,
            )?;
            if normalized {
                notes.push(ProtoNote {
                    entity_id: rec.id,
                    entity_type: rec.type_name.clone(),
                    reason: DiagnosticReason::WindingNormalized,
                    detail: format!("normalized open-shell {} winding", rec.type_name),
                });
            }
            Ok(mesh)
        }
        "IFCEXTRUDEDAREASOLID" => tessellate_extruded_area_solid_mesh(
            reader,
            rec,
            length_to_meters,
            angle_to_radians,
            config,
            notes,
        ),
        "IFCSWEPTDISKSOLID" | "IFCSWEPTDISKSOLIDPOLYGONAL" => {
            crate::sweep::tessellate_swept_disk_solid(
                reader,
                rec,
                length_to_meters,
                angle_to_radians,
                config,
            )
        }
        "IFCREVOLVEDAREASOLID" => {
            let (mesh, unsupported_prof) = crate::sweep::tessellate_revolved_area_solid(
                reader,
                rec,
                length_to_meters,
                angle_to_radians,
                config,
            )?;
            if let Some((prof_id, prof_type)) = unsupported_prof {
                notes.push(ProtoNote {
                    entity_id: prof_id,
                    entity_type: prof_type.clone(),
                    reason: DiagnosticReason::UnsupportedProfile,
                    detail: format!(
                        "unsupported revolved profile {prof_type} on #{} ({})",
                        rec.id, rec.type_name
                    ),
                });
            }
            Ok(mesh)
        }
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
        _ => {
            notes.push(ProtoNote {
                entity_id: rec.id,
                entity_type: rec.type_name.clone(),
                reason: DiagnosticReason::UnsupportedRepresentation,
                detail: format!("unsupported representation item {}", rec.type_name),
            });
            Ok(TriMesh::new())
        }
    }
}

fn tessellate_triangulated_face_set_mesh<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    config: &TessellationConfig,
    prefer_upward_z: bool,
) -> Result<(TriMesh, bool), GeomError> {
    let coords_id = req_entity_ref(rec, 0)?;
    let verts = read_point_list_3d_m(
        reader,
        rec.id,
        coords_id,
        length_to_meters,
        config.max_vertices_per_mesh,
    )?;
    let closed = opt_bool(rec, 2)?;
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
        return Ok((TriMesh::new(), false));
    }
    let mut mesh = TriMesh { verts, tris };
    let normalized = if closed == Some(true) {
        if mesh.is_watertight_closed() && mesh.signed_volume() < 0.0 {
            mesh.flip_winding();
        }
        false
    } else {
        orient_open_shell_consistent(&mut mesh, prefer_upward_z)
    };
    Ok((mesh, normalized))
}

fn tessellate_extruded_area_solid_mesh<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    length_to_meters: f64,
    angle_to_radians: f64,
    config: &TessellationConfig,
    notes: &mut Vec<ProtoNote>,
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

    let profile = read_swept_profile_2d(
        reader,
        rec.id,
        profile_id,
        length_to_meters,
        angle_to_radians,
        config,
    )?;
    let SweptProfile2D::Triangulated {
        outer,
        holes,
        cap_verts,
        cap_tris,
        smooth_side_walls,
    } = profile
    else {
        if let SweptProfile2D::Unsupported {
            entity_id,
            type_name,
        } = profile
        {
            notes.push(ProtoNote {
                entity_id,
                entity_type: type_name.clone(),
                reason: DiagnosticReason::UnsupportedProfile,
                detail: format!(
                    "unsupported extruded profile {type_name} on #{} ({})",
                    rec.id, rec.type_name
                ),
            });
        }
        return Ok(TriMesh::new());
    };

    let solid_pos = match pos_id {
        Some(id) => read_axis2_placement_3d(reader, rec.id, id, length_to_meters)?,
        None => IDENTITY_MAT4,
    };
    let depth_m = depth_raw * length_to_meters;
    let ext = [dir[0] * depth_m, dir[1] * depth_m, dir[2] * depth_m];
    build_extruded_prism_mesh(
        &outer,
        &holes,
        &cap_verts,
        &cap_tris,
        smooth_side_walls,
        0.0,
        ext,
        solid_pos,
        config,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_extruded_prism_mesh(
    outer: &[[f64; 2]],
    holes: &[Vec<[f64; 2]>],
    cap_verts: &[[f64; 2]],
    cap_tris: &[[usize; 3]],
    smooth_side_walls: bool,
    base_z: f64,
    ext: [f64; 3],
    solid_pos: [f64; 16],
    config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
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

    let flip = ext[2] < 0.0;
    let mut verts = Vec::with_capacity(total_verts);
    let mut tris = Vec::with_capacity(total_tris);

    for &[x, y] in cap_verts {
        verts.push([x, y, base_z]);
    }
    for &[x, y] in cap_verts {
        verts.push([x + ext[0], y + ext[1], base_z + ext[2]]);
    }

    for &[a, b, c] in cap_tris {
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
    rings.push(outer);
    for h in holes {
        rings.push(h);
    }

    for ring in rings {
        let n = ring.len();
        if smooth_side_walls {
            let side_bot = verts.len() as u32;
            for &[x, y] in ring {
                verts.push([x, y, base_z]);
            }
            let side_top = verts.len() as u32;
            for &[x, y] in ring {
                verts.push([x + ext[0], y + ext[1], base_z + ext[2]]);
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
                verts.push([xi, yi, base_z]);
                verts.push([xj, yj, base_z]);
                verts.push([xj + ext[0], yj + ext[1], base_z + ext[2]]);
                verts.push([xi + ext[0], yi + ext[1], base_z + ext[2]]);
                push_side_quad(&mut tris, base, base + 1, base + 2, base + 3, flip);
            }
        }
    }

    let mut mesh = TriMesh { verts, tris };
    mesh.transform(solid_pos);
    Ok(mesh)
}

fn tessellate_box_proxy_representation<R: Read + Seek>(
    ctx: &mut TessContext<'_, '_, R>,
    repr_id: u64,
) -> Result<TriMesh, GeomError> {
    let rec = ctx.reader.read_simple(0, repr_id)?;
    let item_ids = req_entity_ref_list(&rec, 3)?;
    let mut mesh = TriMesh::new();
    for item_id in item_ids {
        let item_rec = ctx.reader.read_simple(rec.id, item_id)?;
        if item_rec.type_name == "IFCBOUNDINGBOX" {
            let (min_p, max_p) =
                read_bounding_box(ctx.reader, rec.id, item_rec.id, ctx.length_to_meters)?;
            let box_mesh = build_axis_box_mesh(min_p, max_p);
            mesh.merge(&box_mesh, ctx.config)?;
        }
    }
    Ok(mesh)
}

fn extrude_axis_wall_representation<R: Read + Seek>(
    ctx: &mut TessContext<'_, '_, R>,
    wall_id: u64,
    repr_id: u64,
) -> Result<TriMesh, GeomError> {
    let (thickness_m, center_offset_m, height_m) =
        resolve_axis_wall_dims(ctx.reader, ctx.inverse, wall_id, ctx.length_to_meters)?;
    let repr_rec = ctx.reader.read_simple(wall_id, repr_id)?;
    let item_ids = req_entity_ref_list(&repr_rec, 3)?;
    let mut mesh = TriMesh::new();
    for item_id in item_ids {
        let item_rec = ctx.reader.read_simple(repr_rec.id, item_id)?;
        if item_rec.type_name == "IFCMAPPEDITEM" {
            continue;
        }
        let Ok((segs, _)) = read_curve_segments_3d(
            ctx.reader,
            repr_rec.id,
            item_id,
            ctx.length_to_meters,
            ctx.angle_to_radians,
            ctx.config.circle_segments,
            ctx.config.max_vertices_per_mesh,
        ) else {
            continue;
        };
        let mut pts_3d: Vec<[f64; 3]> = Vec::with_capacity(segs.len() + 1);
        for seg in &segs {
            if pts_3d.last().is_none_or(|&prev| dist3(prev, seg.p0) > 1e-9) {
                pts_3d.push(seg.p0);
            }
            if pts_3d.last().is_none_or(|&prev| dist3(prev, seg.p1) > 1e-9) {
                pts_3d.push(seg.p1);
            }
        }
        if pts_3d.len() < 2 {
            continue;
        }
        let sub = build_wall_prism_from_polyline(
            &pts_3d,
            thickness_m,
            center_offset_m,
            height_m,
            wall_id,
            ctx.config,
        )?;
        mesh.merge(&sub, ctx.config)?;
    }
    Ok(mesh)
}

fn build_wall_prism_from_polyline(
    pts_3d: &[[f64; 3]],
    thickness_m: f64,
    center_offset_m: f64,
    height_m: f64,
    wall_id: u64,
    config: &TessellationConfig,
) -> Result<TriMesh, GeomError> {
    let base_z = pts_3d[0][2];
    let pts_2d: Vec<[f64; 2]> = pts_3d.iter().map(|p| [p[0], p[1]]).collect();
    let hw = 0.5 * thickness_m;

    let mut seg_normals: Vec<[f64; 2]> = Vec::with_capacity(pts_2d.len().saturating_sub(1));
    for w in pts_2d.windows(2) {
        let dx = w[1][0] - w[0][0];
        let dy = w[1][1] - w[0][1];
        let len = dx.hypot(dy);
        if len > 1e-12 {
            seg_normals.push([-dy / len, dx / len]);
        }
    }
    if seg_normals.is_empty() {
        return Ok(TriMesh::new());
    }

    let m = pts_2d.len();
    let mut left_pts = Vec::with_capacity(m);
    let mut right_pts = Vec::with_capacity(m);
    for i in 0..m {
        let p = pts_2d[i];
        let (off_l, off_r) = if i == 0 {
            let n = seg_normals[0];
            let l = [n[0] * (center_offset_m + hw), n[1] * (center_offset_m + hw)];
            let r = [n[0] * (center_offset_m - hw), n[1] * (center_offset_m - hw)];
            (l, r)
        } else if i + 1 >= m {
            let n = seg_normals[seg_normals.len() - 1];
            let l = [n[0] * (center_offset_m + hw), n[1] * (center_offset_m + hw)];
            let r = [n[0] * (center_offset_m - hw), n[1] * (center_offset_m - hw)];
            (l, r)
        } else {
            let n0 = seg_normals[(i - 1).min(seg_normals.len() - 1)];
            let n1 = seg_normals[i.min(seg_normals.len() - 1)];
            let sx = n0[0] + n1[0];
            let sy = n0[1] + n1[1];
            let slen = sx.hypot(sy);
            if slen > 1e-6 {
                let na = [sx / slen, sy / slen];
                let denom = (na[0] * n1[0] + na[1] * n1[1]).max(0.25);
                let l_scale = (center_offset_m + hw) / denom;
                let r_scale = (center_offset_m - hw) / denom;
                (
                    [na[0] * l_scale, na[1] * l_scale],
                    [na[0] * r_scale, na[1] * r_scale],
                )
            } else {
                let l = [
                    n1[0] * (center_offset_m + hw),
                    n1[1] * (center_offset_m + hw),
                ];
                let r = [
                    n1[0] * (center_offset_m - hw),
                    n1[1] * (center_offset_m - hw),
                ];
                (l, r)
            }
        };
        left_pts.push([p[0] + off_l[0], p[1] + off_l[1]]);
        right_pts.push([p[0] + off_r[0], p[1] + off_r[1]]);
    }

    let mut ring = Vec::with_capacity(2 * m);
    ring.extend_from_slice(&right_pts);
    ring.extend(left_pts.iter().rev().copied());

    if let Ok((outer, cap_tris)) = normalize_and_triangulate_polygon(&ring, wall_id, "IFCWALL") {
        return build_extruded_prism_mesh(
            &outer,
            &[],
            &outer,
            &cap_tris,
            false,
            base_z,
            [0.0, 0.0, height_m],
            IDENTITY_MAT4,
            config,
        );
    }

    // Fallback for self-intersecting U-bend polylines: extrude individual segments.
    let mut mesh = TriMesh::new();
    for w in pts_2d.windows(2) {
        let dx = w[1][0] - w[0][0];
        let dy = w[1][1] - w[0][1];
        let len = dx.hypot(dy);
        if len <= 1e-9 {
            continue;
        }
        let n = [-dy / len, dx / len];
        let l_off = [n[0] * (center_offset_m + hw), n[1] * (center_offset_m + hw)];
        let r_off = [n[0] * (center_offset_m - hw), n[1] * (center_offset_m - hw)];
        let seg_ring = [
            [w[0][0] + r_off[0], w[0][1] + r_off[1]],
            [w[1][0] + r_off[0], w[1][1] + r_off[1]],
            [w[1][0] + l_off[0], w[1][1] + l_off[1]],
            [w[0][0] + l_off[0], w[0][1] + l_off[1]],
        ];
        if let Ok((outer, cap_tris)) =
            normalize_and_triangulate_polygon(&seg_ring, wall_id, "IFCWALL")
        {
            let sub = build_extruded_prism_mesh(
                &outer,
                &[],
                &outer,
                &cap_tris,
                false,
                base_z,
                [0.0, 0.0, height_m],
                IDENTITY_MAT4,
                config,
            )?;
            mesh.merge(&sub, config)?;
        }
    }
    Ok(mesh)
}

fn resolve_axis_wall_dims<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    inverse: &InverseGraph,
    wall_id: u64,
    length_to_meters: f64,
) -> Result<(f64, f64, f64), GeomError> {
    let mut thickness_m = DEFAULT_AXIS_WALL_THICKNESS_M;
    let mut center_offset_m = 0.0_f64;
    let mut height_m = DEFAULT_AXIS_WALL_HEIGHT_M;

    let index = reader.index;
    let Ok(wall_slot) = index.ids().binary_search(&wall_id) else {
        return Ok((thickness_m, center_offset_m, height_m));
    };

    let mut type_ids: Vec<u64> = Vec::new();
    let mut found_mat = false;

    for &ref_slot in inverse.referrers(wall_slot) {
        let Some(span) = index.at(ref_slot as usize) else {
            continue;
        };
        if index.type_name(span.type_id) == Some(COMPLEX_TYPE_NAME) {
            continue;
        }
        let rec = reader.read_simple_span(span)?;
        match rec.type_name.as_str() {
            "IFCRELASSOCIATESMATERIAL" => {
                if let Ok(objs) = req_entity_ref_list(&rec, 4)
                    && objs.contains(&wall_id)
                    && let Ok(mat_id) = req_entity_ref(&rec, 5)
                    && let Some((t, off)) =
                        read_material_layer_thickness(reader, rec.id, mat_id, length_to_meters)?
                {
                    thickness_m = t;
                    center_offset_m = off;
                    found_mat = true;
                }
            }
            "IFCRELDEFINESBYTYPE" => {
                if let Ok(objs) = req_entity_ref_list(&rec, 4)
                    && objs.contains(&wall_id)
                    && let Ok(type_id) = req_entity_ref(&rec, 5)
                {
                    type_ids.push(type_id);
                }
            }
            "IFCRELDEFINESBYPROPERTIES" => {
                if let Ok(objs) = req_entity_ref_list(&rec, 4)
                    && objs.contains(&wall_id)
                    && let Ok(prop_id) = req_entity_ref(&rec, 5)
                    && let Some(h) =
                        read_wall_height_quantity(reader, rec.id, prop_id, length_to_meters)?
                {
                    height_m = h;
                }
            }
            _ => {}
        }
    }

    if !found_mat {
        for type_id in type_ids {
            if let Ok(type_slot) = index.ids().binary_search(&type_id) {
                for &ref_slot in inverse.referrers(type_slot) {
                    let Some(span) = index.at(ref_slot as usize) else {
                        continue;
                    };
                    if index.type_name(span.type_id) == Some(COMPLEX_TYPE_NAME) {
                        continue;
                    }
                    let rec = reader.read_simple_span(span)?;
                    if rec.type_name == "IFCRELASSOCIATESMATERIAL"
                        && let Ok(objs) = req_entity_ref_list(&rec, 4)
                        && objs.contains(&type_id)
                        && let Ok(mat_id) = req_entity_ref(&rec, 5)
                        && let Some((t, off)) =
                            read_material_layer_thickness(reader, rec.id, mat_id, length_to_meters)?
                    {
                        thickness_m = t;
                        center_offset_m = off;
                        break;
                    }
                }
            }
        }
    }

    Ok((thickness_m, center_offset_m, height_m))
}

fn read_material_layer_thickness<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    mat_id: u64,
    length_to_meters: f64,
) -> Result<Option<(f64, f64)>, GeomError> {
    let rec = reader.read_simple(source_id, mat_id)?;
    match rec.type_name.as_str() {
        "IFCMATERIALLAYERSETUSAGE" => {
            let set_id = req_entity_ref(&rec, 0)?;
            let total_t = read_layer_set_thickness(reader, rec.id, set_id, length_to_meters)?;
            let Some(t) = total_t else {
                return Ok(None);
            };
            let sense_sign = match rec.args.get(2) {
                Some(StepValue::Enum(s)) if s == "NEGATIVE" => -1.0,
                _ => 1.0,
            };
            let center_off = match opt_real(&rec, 3)? {
                Some(off_raw) if off_raw.is_finite() => {
                    off_raw * length_to_meters + sense_sign * 0.5 * t
                }
                _ => 0.0,
            };
            Ok(Some((t, center_off)))
        }
        "IFCMATERIALLAYERSET" => {
            let total_t = read_layer_set_thickness(reader, source_id, mat_id, length_to_meters)?;
            Ok(total_t.map(|t| (t, 0.0)))
        }
        "IFCMATERIALLAYER" => {
            let t = req_real(&rec, 1)? * length_to_meters;
            if t.is_finite() && t > 1e-6 {
                Ok(Some((t, 0.0)))
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}

fn read_layer_set_thickness<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    set_id: u64,
    length_to_meters: f64,
) -> Result<Option<f64>, GeomError> {
    let rec = reader.read_simple(source_id, set_id)?;
    if rec.type_name != "IFCMATERIALLAYERSET" {
        return Ok(None);
    }
    let layer_ids = req_entity_ref_list(&rec, 0)?;
    let mut sum = 0.0_f64;
    for layer_id in layer_ids {
        let l_rec = reader.read_simple(rec.id, layer_id)?;
        if l_rec.type_name == "IFCMATERIALLAYER"
            && let Some(t_raw) = opt_real(&l_rec, 1)?
            && t_raw.is_finite()
            && t_raw > 0.0
        {
            sum += t_raw * length_to_meters;
        }
    }
    if sum > 1e-6 { Ok(Some(sum)) } else { Ok(None) }
}

fn read_wall_height_quantity<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    prop_id: u64,
    length_to_meters: f64,
) -> Result<Option<f64>, GeomError> {
    let rec = reader.read_simple(source_id, prop_id)?;
    if rec.type_name != "IFCELEMENTQUANTITY" {
        return Ok(None);
    }
    let q_ids = req_entity_ref_list(&rec, 5)?;
    for q_id in q_ids {
        let q_rec = reader.read_simple(rec.id, q_id)?;
        if q_rec.type_name == "IFCQUANTITYLENGTH"
            && let Some(name) = opt_string(&q_rec, 0)?
            && (name.eq_ignore_ascii_case("Height") || name.eq_ignore_ascii_case("NominalHeight"))
            && let Some(val) = opt_real(&q_rec, 3)?
            && val.is_finite()
            && val > 1e-6
        {
            return Ok(Some(val * length_to_meters));
        }
    }
    Ok(None)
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

fn append_transformed_mesh_with_normals(
    mesh: &TriMesh,
    xform: [f64; 16],
    config: &TessellationConfig,
    out: &mut ElementGeomBuilder,
) -> Result<(), GeomError> {
    if mesh.is_empty() {
        return Ok(());
    }
    let transformed_verts: Vec<[f64; 3]> = mesh
        .verts
        .iter()
        .map(|&v| transform_point3(xform, v))
        .collect();
    if det3_mat4(xform) < 0.0 {
        let flipped_tris: Vec<[u32; 3]> = mesh.tris.iter().map(|&[a, b, c]| [a, c, b]).collect();
        append_chunk_with_normals(&transformed_verts, &flipped_tris, config, out)
    } else {
        append_chunk_with_normals(&transformed_verts, &mesh.tris, config, out)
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
    use std::fmt::Write as _;
    use std::io::Cursor;

    use ifcr_schema::build_placement_table_bytes;
    use ifcr_step::{ScanLimits, build_inverse_graph, index_bytes};
    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};
    use numr::tensor::Tensor;

    use super::{
        HostMeshChunk, MeshBuffer, tessellate_products_bytes, tessellate_products_instanced_bytes,
        tessellate_products_instanced_reader, tessellate_products_reader,
        tessellate_products_with_report_bytes,
    };
    use crate::config::TessellationConfig;
    use crate::diagnostics::DiagnosticReason;
    use crate::error::GeomError;
    use crate::step_io::{cross3, dot3};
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

    fn chunk_signed_volume(positions: &[f32], indices: &[i32]) -> f64 {
        let mut vol6 = 0.0_f64;
        for tri in indices.as_chunks::<3>().0 {
            let p = |idx: i32| -> [f64; 3] {
                let i = idx as usize * 3;
                [
                    f64::from(positions[i]),
                    f64::from(positions[i + 1]),
                    f64::from(positions[i + 2]),
                ]
            };
            vol6 += dot3(p(tri[0]), cross3(p(tri[1]), p(tri[2])));
        }
        vol6 / 6.0
    }

    #[test]
    fn ten_thousand_mapped_item_instances_share_single_prototype()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut data = String::with_capacity(2 * 1024 * 1024);
        let _ = writeln!(
            data,
            "#1 = IFCPROJECT('0000000000000000000001', $, 'Bolts', $, $, $, $, (#10), #2);"
        );
        let _ = writeln!(data, "#2 = IFCUNITASSIGNMENT((#3));");
        let _ = writeln!(data, "#3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);");
        let _ = writeln!(
            data,
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);"
        );
        let _ = writeln!(data, "#11 = IFCDIRECTION((0., 0., 1.));");
        let _ = writeln!(data, "#12 = IFCCIRCLEPROFILEDEF(.AREA., 'Bolt', $, 0.012);");
        let _ = writeln!(data, "#13 = IFCEXTRUDEDAREASOLID(#12, $, #11, 0.06);");
        let _ = writeln!(
            data,
            "#14 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#13));"
        );
        let _ = writeln!(data, "#15 = IFCCARTESIANPOINT((0., 0., 0.));");
        let _ = writeln!(data, "#16 = IFCAXIS2PLACEMENT3D(#15, $, $);");
        let _ = writeln!(data, "#17 = IFCREPRESENTATIONMAP(#16, #14);");

        const COUNT: usize = 10_000;
        let mut eid = 100_u64;
        for i in 0..COUNT {
            let x = (i % 100) as f64 * 0.5;
            let y = (i / 100) as f64 * 0.5;
            let pt_id = eid;
            let tf_id = eid + 1;
            let mi_id = eid + 2;
            let sr_id = eid + 3;
            let pds_id = eid + 4;
            let prod_id = eid + 5;
            eid += 6;
            let _ = writeln!(data, "#{pt_id} = IFCCARTESIANPOINT(({x:.3}, {y:.3}, 1.5));");
            let _ = writeln!(
                data,
                "#{tf_id} = IFCCARTESIANTRANSFORMATIONOPERATOR3D($, $, #{pt_id}, 1., $);"
            );
            let _ = writeln!(data, "#{mi_id} = IFCMAPPEDITEM(#17, #{tf_id});");
            let _ = writeln!(
                data,
                "#{sr_id} = IFCSHAPEREPRESENTATION(#10, 'Body', 'MappedRepresentation', (#{mi_id}));"
            );
            let _ = writeln!(
                data,
                "#{pds_id} = IFCPRODUCTDEFINITIONSHAPE($, $, (#{sr_id}));"
            );
            let _ = writeln!(
                data,
                "#{prod_id} = IFCMECHANICALFASTENER('0000000000000000{prod_id:06}', $, 'Bolt', $, $, $, #{pds_id}, $, $, $);"
            );
        }

        let step = wrap_step(&data);
        let limits = ScanLimits::default();
        let index = index_bytes(&step, &limits)?;
        let inverse = build_inverse_graph(&step, &index, &limits)?;
        let placements = build_placement_table_bytes(&step, &index, &limits)?;
        let config = TessellationConfig {
            circle_segments: 12,
            ..TessellationConfig::default()
        };

        let scene = tessellate_products_instanced_bytes(
            &step,
            &index,
            &inverse,
            &placements,
            &config,
            &limits,
        )?;
        let scene_r = tessellate_products_instanced_reader(
            &mut Cursor::new(&step),
            &index,
            &inverse,
            &placements,
            &config,
            &limits,
        )?;
        assert_eq!(scene, scene_r);

        assert_eq!(scene.protos.len(), 1);
        assert_eq!(scene.protos[0].proto_id, 14);
        assert!(!scene.protos[0].mesh.is_empty());
        assert_eq!(scene.instances.len(), COUNT);
        assert!(scene.unique_meshes.is_empty());
        assert_eq!(scene.diagnostics.total_products, COUNT);
        assert_eq!(scene.diagnostics.tessellated_count, COUNT);
        assert_eq!(scene.diagnostics.instanced_count, COUNT);
        assert_eq!(scene.diagnostics.skipped_count, 0);
        assert!(scene.diagnostics.entries.is_empty());

        // Verify first and last instance transforms.
        assert!((scene.instances[0].world_transform[12] - 0.0).abs() < 1e-9);
        assert!((scene.instances[0].world_transform[13] - 0.0).abs() < 1e-9);
        assert!((scene.instances[0].world_transform[14] - 1.5).abs() < 1e-9);

        let last = &scene.instances[COUNT - 1];
        assert!((last.world_transform[12] - 49.5).abs() < 1e-9);
        assert!((last.world_transform[13] - 49.5).abs() < 1e-9);
        assert!((last.world_transform[14] - 1.5).abs() < 1e-9);

        Ok(())
    }

    #[test]
    fn import_diagnostic_report_captures_unsupported_entities_with_zero_silent_drops()
    -> Result<(), Box<dyn std::error::Error>> {
        let step = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'Diag', $, $, $, $, (#10), #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n",
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#11 = IFCDIRECTION((0., 0., 1.));\n",
            // #24: valid wall
            "#20 = IFCRECTANGLEPROFILEDEF(.AREA., $, $, 2., 0.3);\n",
            "#21 = IFCEXTRUDEDAREASOLID(#20, $, #11, 3.);\n",
            "#22 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#21));\n",
            "#23 = IFCPRODUCTDEFINITIONSHAPE($, $, (#22));\n",
            "#24 = IFCWALL('0000000000000000000024', $, 'ValidWall', $, $, $, #23, $);\n",
            // #34: unsupported profile (IfcCShapeProfileDef)
            "#30 = IFCCSHAPEPROFILEDEF(.AREA., 'C100', $, 0.1, 0.05, 0.005, 0.015, $);\n",
            "#31 = IFCEXTRUDEDAREASOLID(#30, $, #11, 2.0);\n",
            "#32 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#31));\n",
            "#33 = IFCPRODUCTDEFINITIONSHAPE($, $, (#32));\n",
            "#34 = IFCBEAM('0000000000000000000034', $, 'BadProfileBeam', $, $, $, #33, $, $);\n",
            // #44: unsupported representation item (IfcSphere)
            "#40 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#41 = IFCAXIS2PLACEMENT3D(#40, $, $);\n",
            "#42 = IFCSPHERE(#41, 1.0);\n",
            "#43 = IFCSHAPEREPRESENTATION(#10, 'Body', 'CSG', (#42));\n",
            "#44 = IFCPRODUCTDEFINITIONSHAPE($, $, (#43));\n",
            "#45 = IFCBUILDINGELEMENTPROXY('0000000000000000000045', $, 'SphereProxy', $, $, $, #44, $, $);\n",
            // #54: FootPrint-only representation (no Body)
            "#50 = IFCCARTESIANPOINT((0., 0.));\n",
            "#51 = IFCCARTESIANPOINT((1., 0.));\n",
            "#52 = IFCPOLYLINE((#50, #51));\n",
            "#53 = IFCSHAPEREPRESENTATION(#10, 'FootPrint', 'Curve2D', (#52));\n",
            "#54 = IFCPRODUCTDEFINITIONSHAPE($, $, (#53));\n",
            "#55 = IFCSLAB('0000000000000000000055', $, 'FootprintOnly', $, $, $, #54, $);\n",
            // #64: Empty triangulated face set (0 triangles)
            "#60 = IFCCARTESIANPOINTLIST3D(((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)));\n",
            "#61 = IFCTRIANGULATEDFACESET(#60, $, .F., (), $);\n",
            "#62 = IFCSHAPEREPRESENTATION(#10, 'Body', 'Tessellation', (#61));\n",
            "#63 = IFCPRODUCTDEFINITIONSHAPE($, $, (#62));\n",
            "#64 = IFCPLATE('0000000000000000000064', $, 'EmptyPlate', $, $, $, #63, $, $);\n",
        ));

        let limits = ScanLimits::default();
        let index = index_bytes(&step, &limits)?;
        let inverse = build_inverse_graph(&step, &index, &limits)?;
        let placements = build_placement_table_bytes(&step, &index, &limits)?;
        let config = TessellationConfig::default();

        let (chunk, report) = tessellate_products_with_report_bytes(
            &step,
            &index,
            &inverse,
            &placements,
            &config,
            &limits,
        )?;

        assert_eq!(chunk.element_ids, vec![24]);
        assert_eq!(report.total_products, 5);
        assert_eq!(report.tessellated_count, 1);
        assert_eq!(report.skipped_count, 4);
        assert_eq!(report.instanced_count, 0);
        assert_eq!(report.entries.len(), 4);

        assert!(
            report
                .entries
                .iter()
                .any(|e| e.entity_id == 30 && e.reason == DiagnosticReason::UnsupportedProfile)
        );
        assert!(
            report
                .entries
                .iter()
                .any(|e| e.entity_id == 42
                    && e.reason == DiagnosticReason::UnsupportedRepresentation)
        );
        assert!(
            report
                .entries
                .iter()
                .any(|e| e.entity_id == 55
                    && e.reason == DiagnosticReason::UnsupportedRepresentation)
        );
        assert!(
            report
                .entries
                .iter()
                .any(|e| e.entity_id == 64 && e.reason == DiagnosticReason::EmptyGeometry)
        );

        let summary = report.to_copyable_summary();
        assert!(summary.contains("total_products: 5"));
        assert!(summary.contains("tessellated_count: 1"));
        assert!(summary.contains("skipped_count: 4"));
        assert!(summary.contains("IFCCSHAPEPROFILEDEF"));
        assert!(summary.contains("IFCSPHERE"));
        assert!(summary.contains("IFCSLAB"));
        assert!(summary.contains("IFCPLATE"));

        Ok(())
    }

    #[test]
    fn boolean_void_openings_subtract_door_and_report_missing_openings()
    -> Result<(), Box<dyn std::error::Error>> {
        // Wall 6m x 0.3m x 3m (V = 5.4 m^3), Door Opening 1.0m x 0.3m x 2.0m (V = 0.6 m^3).
        // Subtracted wall volume = 4.8 m^3.
        let step = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'Openings', $, $, $, $, (#10), #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n",
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            "#11 = IFCDIRECTION((0., 0., 1.));\n",
            // Wall placement at (10, 0, 0)
            "#12 = IFCCARTESIANPOINT((10., 0., 0.));\n",
            "#13 = IFCAXIS2PLACEMENT3D(#12, $, $);\n",
            "#14 = IFCLOCALPLACEMENT($, #13);\n",
            "#20 = IFCRECTANGLEPROFILEDEF(.AREA., $, $, 6.0, 0.3);\n",
            "#21 = IFCEXTRUDEDAREASOLID(#20, $, #11, 3.0);\n",
            "#22 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#21));\n",
            "#23 = IFCPRODUCTDEFINITIONSHAPE($, $, (#22));\n",
            "#24 = IFCWALL('0000000000000000000024', $, 'HostWall', $, $, #14, #23, $);\n",
            // Opening placement relative to wall at (-1.0, 0.0, 0.0)
            "#30 = IFCCARTESIANPOINT((-1.0, 0.0, 0.0));\n",
            "#31 = IFCAXIS2PLACEMENT3D(#30, $, $);\n",
            "#32 = IFCLOCALPLACEMENT(#14, #31);\n",
            "#33 = IFCRECTANGLEPROFILEDEF(.AREA., $, $, 1.0, 0.3);\n",
            "#34 = IFCEXTRUDEDAREASOLID(#33, $, #11, 2.0);\n",
            "#35 = IFCSHAPEREPRESENTATION(#10, 'Body', 'SweptSolid', (#34));\n",
            "#36 = IFCPRODUCTDEFINITIONSHAPE($, $, (#35));\n",
            "#37 = IFCOPENINGELEMENT('0000000000000000000037', $, 'DoorOpening', $, $, #32, #36, $, $);\n",
            "#38 = IFCRELVOIDSELEMENT('0000000000000000000038', $, $, $, #24, #37);\n",
            // Second void relation referencing an opening without geometry -> MissingHostOpening
            "#39 = IFCOPENINGELEMENT('0000000000000000000039', $, 'NoShapeOpening', $, $, #32, $, $, $);\n",
            "#40 = IFCRELVOIDSELEMENT('0000000000000000000040', $, $, $, #24, #39);\n",
        ));

        let limits = ScanLimits::default();
        let idx = index_bytes(&step, &limits)?;
        let inv = build_inverse_graph(&step, &idx, &limits)?;
        let pl = build_placement_table_bytes(&step, &idx, &limits)?;

        // Default config preserves opening element and does NOT subtract.
        let default_chunk = tessellate_products_bytes(
            &step,
            &idx,
            &inv,
            &pl,
            &TessellationConfig::default(),
            &limits,
        )?;
        assert_eq!(default_chunk.element_ids, vec![24, 37]);

        // Opt-in void subtraction + skip_opening_elements.
        let cfg = TessellationConfig {
            apply_void_openings: true,
            skip_opening_elements: true,
            ..TessellationConfig::default()
        };
        let (chunk, report) =
            tessellate_products_with_report_bytes(&step, &idx, &inv, &pl, &cfg, &limits)?;
        assert_eq!(chunk.element_ids, vec![24]);
        let vol = chunk_signed_volume(&chunk.positions_f32, &chunk.indices_i32);
        assert!((vol - 4.8).abs() < 1e-3, "voided wall vol={vol}");
        assert!(
            report
                .entries
                .iter()
                .any(|e| e.entity_id == 24 && e.reason == DiagnosticReason::MissingHostOpening)
        );

        Ok(())
    }

    #[test]
    fn axis_only_wall_fallback_extrudes_layer_and_default_prisms()
    -> Result<(), Box<dyn std::error::Error>> {
        let step = wrap_step(concat!(
            "#1 = IFCPROJECT('0000000000000000000001', $, 'AxisWalls', $, $, $, $, (#10), #2);\n",
            "#2 = IFCUNITASSIGNMENT((#3));\n",
            "#3 = IFCSIUNIT(*, .LENGTHUNIT., $, .METRE.);\n",
            "#10 = IFCGEOMETRICREPRESENTATIONCONTEXT($, 'Model', 3, 1.0E-5, $, $);\n",
            // Wall 1: straight 5m axis with layer thickness 0.25m and Qto height 3.2m => V = 4.0 m^3.
            "#20 = IFCCARTESIANPOINT((0., 0., 0.));\n",
            "#21 = IFCCARTESIANPOINT((5., 0., 0.));\n",
            "#22 = IFCPOLYLINE((#20, #21));\n",
            "#23 = IFCSHAPEREPRESENTATION(#10, 'Axis', 'Curve2D', (#22));\n",
            "#24 = IFCPRODUCTDEFINITIONSHAPE($, $, (#23));\n",
            "#25 = IFCWALL('0000000000000000000025', $, 'AxisWallLayer', $, $, $, #24, $);\n",
            "#26 = IFCMATERIALLAYER($, 0.25, .F., $, $, $, $);\n",
            "#27 = IFCMATERIALLAYERSET((#26), 'W250', $);\n",
            "#28 = IFCMATERIALLAYERSETUSAGE(#27, .AXIS2., .POSITIVE., -0.125, $);\n",
            "#29 = IFCRELASSOCIATESMATERIAL('0000000000000000000029', $, $, $, (#25), #28);\n",
            "#120 = IFCQUANTITYLENGTH('Height', $, $, 3.2, $);\n",
            "#121 = IFCELEMENTQUANTITY('0000000000000000000121', $, 'Qto_WallBaseQuantities', $, $, (#120));\n",
            "#122 = IFCRELDEFINESBYPROPERTIES('0000000000000000000122', $, $, $, (#25), #121);\n",
            // Wall 2: IfcWallStandardCase with L-axis and default 0.2m x 3.0m prism.
            "#30 = IFCCARTESIANPOINT((10., 0., 0.));\n",
            "#31 = IFCCARTESIANPOINT((14., 0., 0.));\n",
            "#32 = IFCCARTESIANPOINT((14., 3., 0.));\n",
            "#33 = IFCPOLYLINE((#30, #31, #32));\n",
            "#34 = IFCSHAPEREPRESENTATION(#10, 'Axis', 'Curve2D', (#33));\n",
            "#35 = IFCPRODUCTDEFINITIONSHAPE($, $, (#34));\n",
            "#36 = IFCWALLSTANDARDCASE('0000000000000000000036', $, 'AxisWallDefault', $, $, $, #35, $);\n",
        ));

        let limits = ScanLimits::default();
        let idx = index_bytes(&step, &limits)?;
        let inv = build_inverse_graph(&step, &idx, &limits)?;
        let pl = build_placement_table_bytes(&step, &idx, &limits)?;

        // Default config has axis_wall_fallback: true.
        let (chunk, report) = tessellate_products_with_report_bytes(
            &step,
            &idx,
            &inv,
            &pl,
            &TessellationConfig::default(),
            &limits,
        )?;
        assert_eq!(chunk.element_ids, vec![25, 36]);
        assert_eq!(report.total_products, 2);
        assert_eq!(report.tessellated_count, 2);
        assert_eq!(report.skipped_count, 0);
        assert_eq!(
            report
                .entries
                .iter()
                .filter(|e| e.reason == DiagnosticReason::AxisFallbackExtrusion)
                .count(),
            2
        );

        // Wall 1 AABB: x in [0, 5], y in [-0.125, 0.125], z in [0, 3.2].
        assert!((chunk.aabbs_f32[0] - 0.0).abs() < 1e-5);
        assert!((chunk.aabbs_f32[1] - (-0.125)).abs() < 1e-5);
        assert!((chunk.aabbs_f32[2] - 0.0).abs() < 1e-5);
        assert!((chunk.aabbs_f32[3] - 5.0).abs() < 1e-5);
        assert!((chunk.aabbs_f32[4] - 0.125).abs() < 1e-5);
        assert!((chunk.aabbs_f32[5] - 3.2).abs() < 1e-5);

        // Wall 2 AABB: x in [10.0, 14.1], y in [-0.1, 3.0], z in [0, 3.0].
        assert!((chunk.aabbs_f32[6] - 10.0).abs() < 1e-5);
        assert!((chunk.aabbs_f32[7] - (-0.1)).abs() < 1e-5);
        assert!((chunk.aabbs_f32[8] - 0.0).abs() < 1e-5);
        assert!((chunk.aabbs_f32[9] - 14.1).abs() < 1e-5);
        assert!((chunk.aabbs_f32[10] - 3.0).abs() < 1e-5);
        assert!((chunk.aabbs_f32[11] - 3.0).abs() < 1e-5);

        // Disabling axis_wall_fallback skips both walls and reports UnsupportedRepresentation.
        let disabled_cfg = TessellationConfig {
            axis_wall_fallback: false,
            ..TessellationConfig::default()
        };
        let (empty_chunk, disabled_report) =
            tessellate_products_with_report_bytes(&step, &idx, &inv, &pl, &disabled_cfg, &limits)?;
        assert!(empty_chunk.is_empty());
        assert_eq!(disabled_report.skipped_count, 2);
        assert_eq!(
            disabled_report
                .entries
                .iter()
                .filter(|e| e.reason == DiagnosticReason::UnsupportedRepresentation)
                .count(),
            2
        );

        Ok(())
    }
}
