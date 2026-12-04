use std::io::{Read, Seek};

use ifcr_schema::{NO_PARENT, PlacementTable};
use ifcr_step::{
    COMPLEX_TYPE_NAME, EntityIndex, EntityRecord, InverseGraph, ScanLimits, StepValue,
};
use numr::dtype::DType;
use numr::ops::{
    BinaryOps, IndexingOps, ReduceOps, ScalarOps, ScatterReduceOp, ShapeOps, TensorOps, UnaryOps,
    UtilityOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::config::TessellationConfig;
use crate::error::GeomError;
use crate::polygon::normalize_and_triangulate_polygon;
use crate::step_io::{
    EntityReader, IDENTITY_MAT4, cross3, det3_mat4, invalid_geom, inverse_rigid_mat4, mul_mat4,
    normalize3, opt_entity_ref, opt_string, read_axis2_placement_2d, read_axis2_placement_3d,
    read_cartesian_point_2d, read_cartesian_transform_op, read_direction, req_entity_ref,
    req_entity_ref_list, req_list, req_real, transform_point3, value_as_i64, value_as_real,
};
use crate::transforms::validate_float_compute_dtype;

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
        })
    }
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

/// CPU-staged flat tessellation output ready for GPU upload or `.aecr-cache` serialization.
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

    /// Uploads this host chunk to `device` with float `dtype` (`F32` or `F64`).
    pub fn upload_with_dtype<R: Runtime<DType = DType>>(
        &self,
        device: &R::Device,
        dtype: DType,
    ) -> Result<MeshBuffer<R>, GeomError> {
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
    let mut reader = EntityReader::from_bytes(bytes, index, limits);
    tessellate_products_impl(&mut reader, inverse, placements, config)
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
    let mut ent_reader = EntityReader::from_reader(reader, index, limits);
    tessellate_products_impl(&mut ent_reader, inverse, placements, config)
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

    let product_pairs = collect_product_shapes(reader, inverse)?;
    let mut chunk = HostMeshChunk::new();
    let mut elem = ElementGeomBuilder::default();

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
                min_pt[axis] = min_pt[axis].min(p[axis]);
                max_pt[axis] = max_pt[axis].max(p[axis]);
                chunk.positions_f32.push(p[axis] as f32);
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
    config: &TessellationConfig,
    out: &mut ElementGeomBuilder,
) -> Result<(), GeomError> {
    let rec = reader.read_simple(source_id, item_id)?;
    match rec.type_name.as_str() {
        "IFCMAPPEDITEM" => {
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
            let m_origin =
                read_axis2_placement_3d(reader, map_rec.id, origin_id, length_to_meters)?;
            let m_target = match target_id {
                Some(id) => read_cartesian_transform_op(reader, rec.id, id, length_to_meters)?,
                None => IDENTITY_MAT4,
            };
            let m_item = mul_mat4(m_target, inverse_rigid_mat4(m_origin));
            let next_xform = mul_mat4(xform, m_item);
            traverse_representation(
                reader,
                map_rec.id,
                mapped_repr_id,
                next_xform,
                next_depth,
                length_to_meters,
                config,
                out,
            )
        }
        "IFCTRIANGULATEDFACESET" => {
            tessellate_triangulated_face_set(reader, &rec, xform, length_to_meters, config, out)
        }
        "IFCEXTRUDEDAREASOLID" => {
            tessellate_extruded_area_solid(reader, &rec, xform, length_to_meters, config, out)
        }
        _ => Ok(()),
    }
}

fn tessellate_triangulated_face_set<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    xform: [f64; 16],
    length_to_meters: f64,
    config: &TessellationConfig,
    out: &mut ElementGeomBuilder,
) -> Result<(), GeomError> {
    let coords_id = req_entity_ref(rec, 0)?;
    let coords_rec = reader.read_simple(rec.id, coords_id)?;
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

    if coord_list.len() > config.max_vertices_per_mesh {
        return Err(GeomError::LimitExceeded {
            kind: "max_vertices_per_mesh",
            actual: coord_list.len() as u64,
            limit: config.max_vertices_per_mesh as u64,
        });
    }

    let coord_index_list = req_list(rec, 3)?;
    if coord_index_list.len() > config.max_triangles_per_mesh {
        return Err(GeomError::LimitExceeded {
            kind: "max_triangles_per_mesh",
            actual: coord_index_list.len() as u64,
            limit: config.max_triangles_per_mesh as u64,
        });
    }

    let mut local_verts = Vec::with_capacity(coord_list.len());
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
        local_verts.push(transform_point3(xform, [x, y, z]));
    }

    let pn_map = parse_pn_index(rec, local_verts.len())?;
    let flipped = det3_mat4(xform) < 0.0;

    let mut local_tris = Vec::with_capacity(coord_index_list.len());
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
            idx[k] = resolve_face_index(rec.id, raw, local_verts.len(), pn_map.as_deref())?;
        }
        if flipped {
            idx.swap(1, 2);
        }
        local_tris.push(idx);
    }

    if local_tris.is_empty() {
        return Ok(());
    }

    append_chunk_with_normals(&local_verts, &local_tris, config, out)
}

fn parse_pn_index(rec: &EntityRecord, num_coords: usize) -> Result<Option<Vec<usize>>, GeomError> {
    let Some(val) = rec.args.get(4) else {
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

fn resolve_face_index(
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

enum ExtrusionProfile {
    Triangulated {
        pts: Vec<[f64; 2]>,
        cap_tris: Vec<[usize; 3]>,
        smooth_side_walls: bool,
    },
    Unsupported,
}

fn tessellate_extruded_area_solid<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    rec: &EntityRecord,
    xform: [f64; 16],
    length_to_meters: f64,
    config: &TessellationConfig,
    out: &mut ElementGeomBuilder,
) -> Result<(), GeomError> {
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

    let profile = read_extrusion_profile(
        reader,
        rec.id,
        profile_id,
        length_to_meters,
        config.circle_segments,
    )?;
    let ExtrusionProfile::Triangulated {
        pts,
        cap_tris,
        smooth_side_walls,
    } = profile
    else {
        return Ok(());
    };

    let n = pts.len();
    let side_verts = if smooth_side_walls { 2 * n } else { 4 * n };
    let total_verts = 2 * n + side_verts;
    let total_tris = 2 * cap_tris.len() + 2 * n;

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
    let total_xform = mul_mat4(xform, solid_pos);
    let flip = (dir[2] < 0.0) ^ (det3_mat4(total_xform) < 0.0);

    let depth_m = depth_raw * length_to_meters;
    let ext = [dir[0] * depth_m, dir[1] * depth_m, dir[2] * depth_m];

    let mut local_verts = Vec::with_capacity(total_verts);
    let mut local_tris = Vec::with_capacity(total_tris);

    // Bottom cap vertices [0..n] and top cap vertices [n..2*n].
    for &[x, y] in &pts {
        local_verts.push(transform_point3(total_xform, [x, y, 0.0]));
    }
    for &[x, y] in &pts {
        local_verts.push(transform_point3(
            total_xform,
            [x + ext[0], y + ext[1], ext[2]],
        ));
    }

    for &[a, b, c] in &cap_tris {
        let a = a as u32;
        let b = b as u32;
        let c = c as u32;
        if flip {
            local_tris.push([a, b, c]);
            local_tris.push([n as u32 + a, n as u32 + c, n as u32 + b]);
        } else {
            local_tris.push([a, c, b]);
            local_tris.push([n as u32 + a, n as u32 + b, n as u32 + c]);
        }
    }

    if smooth_side_walls {
        let side_bot = (2 * n) as u32;
        let side_top = (3 * n) as u32;
        for &[x, y] in &pts {
            local_verts.push(transform_point3(total_xform, [x, y, 0.0]));
        }
        for &[x, y] in &pts {
            local_verts.push(transform_point3(
                total_xform,
                [x + ext[0], y + ext[1], ext[2]],
            ));
        }
        for i in 0..n {
            let j = (i + 1) % n;
            let bi = side_bot + i as u32;
            let bj = side_bot + j as u32;
            let ti = side_top + i as u32;
            let tj = side_top + j as u32;
            push_side_quad(&mut local_tris, bi, bj, tj, ti, flip);
        }
    } else {
        for i in 0..n {
            let j = (i + 1) % n;
            let [xi, yi] = pts[i];
            let [xj, yj] = pts[j];
            let base = local_verts.len() as u32;
            local_verts.push(transform_point3(total_xform, [xi, yi, 0.0]));
            local_verts.push(transform_point3(total_xform, [xj, yj, 0.0]));
            local_verts.push(transform_point3(
                total_xform,
                [xj + ext[0], yj + ext[1], ext[2]],
            ));
            local_verts.push(transform_point3(
                total_xform,
                [xi + ext[0], yi + ext[1], ext[2]],
            ));
            push_side_quad(&mut local_tris, base, base + 1, base + 2, base + 3, flip);
        }
    }

    append_chunk_with_normals(&local_verts, &local_tris, config, out)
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

fn read_extrusion_profile<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    profile_id: u64,
    length_to_meters: f64,
    circle_segments: usize,
) -> Result<ExtrusionProfile, GeomError> {
    let rec = reader.read_simple(source_id, profile_id)?;
    match rec.type_name.as_str() {
        "IFCRECTANGLEPROFILEDEF" => {
            let pos2_id = opt_entity_ref(&rec, 2)?;
            let x_dim = req_real(&rec, 3)?;
            let y_dim = req_real(&rec, 4)?;
            if !x_dim.is_finite() || x_dim <= 0.0 || !y_dim.is_finite() || y_dim <= 0.0 {
                return Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "IfcRectangleProfileDef dimensions must be finite and positive",
                ));
            }
            let hx = 0.5 * x_dim * length_to_meters;
            let hy = 0.5 * y_dim * length_to_meters;
            let mut pts = vec![[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]];
            if let Some(pid) = pos2_id {
                let (origin, ux) = read_axis2_placement_2d(reader, rec.id, pid, length_to_meters)?;
                apply_2d_placement(&mut pts, origin, ux);
            }
            let cap_tris = vec![[0, 1, 2], [0, 2, 3]];
            Ok(ExtrusionProfile::Triangulated {
                pts,
                cap_tris,
                smooth_side_walls: false,
            })
        }
        "IFCCIRCLEPROFILEDEF" => {
            let pos2_id = opt_entity_ref(&rec, 2)?;
            let radius = req_real(&rec, 3)?;
            if !radius.is_finite() || radius <= 0.0 {
                return Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "IfcCircleProfileDef Radius must be finite and positive",
                ));
            }
            let r_m = radius * length_to_meters;
            let mut pts = Vec::with_capacity(circle_segments);
            let step = std::f64::consts::TAU / (circle_segments as f64);
            for i in 0..circle_segments {
                let angle = step * (i as f64);
                pts.push([r_m * angle.cos(), r_m * angle.sin()]);
            }
            if let Some(pid) = pos2_id {
                let (origin, ux) = read_axis2_placement_2d(reader, rec.id, pid, length_to_meters)?;
                apply_2d_placement(&mut pts, origin, ux);
            }
            let mut cap_tris = Vec::with_capacity(circle_segments.saturating_sub(2));
            for i in 1..(circle_segments - 1) {
                cap_tris.push([0, i, i + 1]);
            }
            Ok(ExtrusionProfile::Triangulated {
                pts,
                cap_tris,
                smooth_side_walls: true,
            })
        }
        "IFCARBITRARYCLOSEDPROFILEDEF" => {
            let curve_id = req_entity_ref(&rec, 2)?;
            let raw_pts = read_closed_profile_curve(reader, rec.id, curve_id, length_to_meters)?;
            let (pts, cap_tris) =
                normalize_and_triangulate_polygon(&raw_pts, rec.id, &rec.type_name)?;
            Ok(ExtrusionProfile::Triangulated {
                pts,
                cap_tris,
                smooth_side_walls: false,
            })
        }
        _ => Ok(ExtrusionProfile::Unsupported),
    }
}

fn apply_2d_placement(pts: &mut [[f64; 2]], origin: [f64; 2], ux: [f64; 2]) {
    let uy = [-ux[1], ux[0]];
    for p in pts {
        let lx = p[0];
        let ly = p[1];
        p[0] = origin[0] + ux[0] * lx + uy[0] * ly;
        p[1] = origin[1] + ux[1] * lx + uy[1] * ly;
    }
}

fn read_closed_profile_curve<R: Read + Seek>(
    reader: &mut EntityReader<'_, R>,
    source_id: u64,
    curve_id: u64,
    length_to_meters: f64,
) -> Result<Vec<[f64; 2]>, GeomError> {
    let rec = reader.read_simple(source_id, curve_id)?;
    match rec.type_name.as_str() {
        "IFCPOLYLINE" => {
            let pt_ids = req_entity_ref_list(&rec, 0)?;
            let mut pts = Vec::with_capacity(pt_ids.len());
            for pt_id in pt_ids {
                let p = read_cartesian_point_2d(reader, rec.id, pt_id)?;
                pts.push([p[0] * length_to_meters, p[1] * length_to_meters]);
            }
            Ok(pts)
        }
        "IFCINDEXEDPOLYCURVE" => {
            let pts_id = req_entity_ref(&rec, 0)?;
            let pts_rec = reader.read_simple(rec.id, pts_id)?;
            let is_2d = match pts_rec.type_name.as_str() {
                "IFCCARTESIANPOINTLIST2D" => true,
                "IFCCARTESIANPOINTLIST3D" => false,
                _ => {
                    return Err(invalid_geom(
                        pts_rec.id,
                        &pts_rec.type_name,
                        "expected IfcCartesianPointList2D or IfcCartesianPointList3D",
                    ));
                }
            };
            let coord_list = req_list(&pts_rec, 0)?;
            let mut base_pts = Vec::with_capacity(coord_list.len());
            for item in coord_list {
                let StepValue::List(coords) = item else {
                    return Err(invalid_geom(
                        pts_rec.id,
                        &pts_rec.type_name,
                        "expected coordinate tuple inside CoordList",
                    ));
                };
                let expected = if is_2d { 2 } else { 3 };
                if coords.len() != expected {
                    return Err(invalid_geom(
                        pts_rec.id,
                        &pts_rec.type_name,
                        "unexpected coordinate tuple length in CoordList",
                    ));
                }
                let x =
                    value_as_real(&coords[0], pts_rec.id, &pts_rec.type_name)? * length_to_meters;
                let y =
                    value_as_real(&coords[1], pts_rec.id, &pts_rec.type_name)? * length_to_meters;
                base_pts.push([x, y]);
            }

            let Some(segs_val) = rec.args.get(1) else {
                return Ok(base_pts);
            };
            if matches!(segs_val, StepValue::Null) {
                return Ok(base_pts);
            }
            let StepValue::List(segs) = segs_val else {
                return Err(invalid_geom(
                    rec.id,
                    &rec.type_name,
                    "IfcIndexedPolyCurve Segments must be a list",
                ));
            };

            let mut out = Vec::new();
            for seg in segs {
                let StepValue::Typed { type_name, value } = seg else {
                    return Err(invalid_geom(
                        rec.id,
                        &rec.type_name,
                        "expected typed segment index in IfcIndexedPolyCurve",
                    ));
                };
                if type_name != "IFCLINEINDEX" {
                    return Err(invalid_geom(
                        rec.id,
                        &rec.type_name,
                        "only IfcLineIndex segments are supported in IfcIndexedPolyCurve",
                    ));
                }
                let StepValue::List(idx_list) = &**value else {
                    return Err(invalid_geom(
                        rec.id,
                        &rec.type_name,
                        "IfcLineIndex must wrap an integer list",
                    ));
                };
                for idx_val in idx_list {
                    let raw = value_as_i64(idx_val, rec.id, &rec.type_name)?;
                    if raw < 1 || (raw as usize) > base_pts.len() {
                        return Err(GeomError::IndexOutOfBounds {
                            entity_id: rec.id,
                            index: raw,
                            len: base_pts.len(),
                        });
                    }
                    out.push(base_pts[(raw - 1) as usize]);
                }
            }
            Ok(out)
        }
        _ => Err(invalid_geom(
            rec.id,
            &rec.type_name,
            "OuterCurve must be IfcPolyline or IfcIndexedPolyCurve",
        )),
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

        Ok(())
    }
}
