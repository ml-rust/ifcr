use std::io::{Read, Write};

use ifcr_schema::NO_PARENT;
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

use crate::error::GeomError;
use crate::mesh::{HostMeshChunk, MeshBuffer};
use crate::transforms::validate_float_compute_dtype;

/// Magic header bytes identifying `.aecr-cache` mesh archive files.
pub const CACHE_MAGIC: [u8; 4] = *b"AECR";

/// Current binary format version for [`MeshCache`].
pub const CACHE_FORMAT_VERSION: u32 = 1;

/// Zero-copy `rkyv 0.8` serializable geometry cache for `.aecr-cache` files.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct MeshCache {
    /// Archive magic bytes (`*b"AECR"`).
    pub magic: [u8; 4],
    /// Archive format version (`1`).
    pub format_version: u32,
    /// Flat `f32` vertex positions `[x0, y0, z0, ...]` in meters (`3 * N`).
    pub positions_f32: Vec<f32>,
    /// Flat `f32` vertex normals `[nx0, ny0, nz0, ...]` (`3 * N`).
    pub normals_f32: Vec<f32>,
    /// Flat 0-based triangle indices `[i0, i1, i2, ...]` (`3 * M`).
    pub indices_i32: Vec<i32>,
    /// Flat per-element AABBs `[min_x, min_y, min_z, max_x, max_y, max_z, ...]` (`6 * K`).
    pub aabbs_f32: Vec<f32>,
    /// Element index in `0..K` owning each vertex (`N`).
    pub vertex_element: Vec<i32>,
    /// STEP `#id` of each cached element (`K`).
    pub element_ids: Vec<u64>,
    /// Geodetic origin shift in meters subtracted in `f64` before `F32` narrowing.
    pub origin_shift_m: [f64; 3],
}

impl MeshCache {
    /// Builds a [`MeshCache`] directly from a CPU-staged [`HostMeshChunk`].
    pub fn from_host_chunk(
        chunk: &HostMeshChunk,
        origin_shift_m: [f64; 3],
    ) -> Result<Self, GeomError> {
        let cache = Self {
            magic: CACHE_MAGIC,
            format_version: CACHE_FORMAT_VERSION,
            positions_f32: chunk.positions_f32.clone(),
            normals_f32: chunk.normals_f32.clone(),
            indices_i32: chunk.indices_i32.clone(),
            aabbs_f32: chunk.aabbs_f32.clone(),
            vertex_element: chunk.vertex_element.clone(),
            element_ids: chunk.element_ids.clone(),
            origin_shift_m,
        };
        cache.validate()?;
        Ok(cache)
    }

    /// Reads back a device-resident [`MeshBuffer`] into a host [`MeshCache`], narrowing `F64`
    /// coordinates to `f32` when required.
    pub fn from_buffer<R: Runtime<DType = DType>>(
        buffer: &MeshBuffer<R>,
        origin_shift_m: [f64; 3],
    ) -> Result<Self, GeomError> {
        let n = buffer.vertex_count();
        let m = buffer.triangle_count();
        let k = buffer.element_ids.len();

        if buffer.positions.shape() != [n, 3] || buffer.normals.shape() != [n, 3] {
            return Err(GeomError::Cache {
                detail: "MeshBuffer positions and normals must have shape [N, 3]".to_owned(),
            });
        }
        if buffer.indices.shape() != [m, 3] || buffer.indices.dtype() != DType::I32 {
            return Err(GeomError::Cache {
                detail: "MeshBuffer indices must have shape [M, 3] and dtype I32".to_owned(),
            });
        }
        if buffer.aabbs.shape() != [k, 6] {
            return Err(GeomError::Cache {
                detail: "MeshBuffer aabbs must have shape [K, 6]".to_owned(),
            });
        }
        if buffer.vertex_element.shape() != [n] || buffer.vertex_element.dtype() != DType::I32 {
            return Err(GeomError::Cache {
                detail: "MeshBuffer vertex_element must have shape [N] and dtype I32".to_owned(),
            });
        }

        let positions_f32 = read_float_tensor_as_f32(&buffer.positions)?;
        let normals_f32 = read_float_tensor_as_f32(&buffer.normals)?;
        let aabbs_f32 = read_float_tensor_as_f32(&buffer.aabbs)?;

        let indices_i32 = if m == 0 {
            Vec::new()
        } else {
            buffer.indices.contiguous()?.try_to_vec::<i32>()?
        };
        let vertex_element = if n == 0 {
            Vec::new()
        } else {
            buffer.vertex_element.contiguous()?.try_to_vec::<i32>()?
        };

        let cache = Self {
            magic: CACHE_MAGIC,
            format_version: CACHE_FORMAT_VERSION,
            positions_f32,
            normals_f32,
            indices_i32,
            aabbs_f32,
            vertex_element,
            element_ids: buffer.element_ids.clone(),
            origin_shift_m,
        };
        cache.validate()?;
        Ok(cache)
    }

    /// Validates archive header fields, array shapes, and index bounds.
    pub fn validate(&self) -> Result<(), GeomError> {
        validate_fields(
            self.magic,
            self.format_version,
            self.positions_f32.len(),
            self.normals_f32.len(),
            self.indices_i32.len(),
            self.aabbs_f32.len(),
            self.vertex_element.len(),
            self.element_ids.len(),
            self.origin_shift_m,
            self.indices_i32.iter().copied(),
            self.vertex_element.iter().copied(),
        )
    }

    /// Serializes this cache into validated `rkyv 0.8` archive bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, GeomError> {
        Ok(self.serialize_aligned()?.to_vec())
    }

    /// Serializes and writes this cache to `writer`.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<(), GeomError> {
        let aligned = self.serialize_aligned()?;
        writer.write_all(aligned.as_slice())?;
        Ok(())
    }

    fn serialize_aligned(&self) -> Result<rkyv::util::AlignedVec, GeomError> {
        self.validate()?;
        rkyv::to_bytes::<rkyv::rancor::Error>(self).map_err(|err| GeomError::Cache {
            detail: format!("failed to serialize MeshCache: {err}"),
        })
    }

    /// Deserializes and validates an owned [`MeshCache`] from raw `rkyv` archive bytes using zero
    /// `unsafe` code.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GeomError> {
        let aligned = align_cache_bytes(bytes);
        let archived = access_mesh_cache(&aligned)?;
        rkyv::deserialize::<MeshCache, rkyv::rancor::Error>(archived).map_err(|err| {
            GeomError::Cache {
                detail: format!("failed to deserialize MeshCache: {err}"),
            }
        })
    }
}

impl ArchivedMeshCache {
    /// Validates archived magic bytes, format version, array dimensions, and index bounds.
    pub fn validate(&self) -> Result<(), GeomError> {
        validate_fields(
            self.magic,
            self.format_version.to_native(),
            self.positions_f32.len(),
            self.normals_f32.len(),
            self.indices_i32.len(),
            self.aabbs_f32.len(),
            self.vertex_element.len(),
            self.element_ids.len(),
            self.origin_shift_m(),
            self.indices_i32.iter().map(|v| v.to_native()),
            self.vertex_element.iter().map(|v| v.to_native()),
        )
    }

    /// Returns the archived geodetic origin shift in meters.
    #[must_use]
    pub fn origin_shift_m(&self) -> [f64; 3] {
        [
            self.origin_shift_m[0].to_native(),
            self.origin_shift_m[1].to_native(),
            self.origin_shift_m[2].to_native(),
        ]
    }

    /// Validates this archived cache and uploads its geometry to `device` as an `F32`
    /// [`MeshBuffer`].
    pub fn upload<R: Runtime<DType = DType>>(
        &self,
        device: &R::Device,
    ) -> Result<MeshBuffer<R>, GeomError> {
        validate_float_compute_dtype::<R>(DType::F32)?;
        self.validate()?;

        let n = self.positions_f32.len() / 3;
        let m = self.indices_i32.len() / 3;
        let k = self.element_ids.len();

        let element_ids: Vec<u64> = self.element_ids.iter().map(|v| v.to_native()).collect();
        let placement_slots = vec![NO_PARENT; k];

        let origin_shift_m = self.origin_shift_m();

        if n == 0 {
            return Ok(MeshBuffer {
                positions: Tensor::<R>::empty(&[0, 3], DType::F32, device)?,
                normals: Tensor::<R>::empty(&[0, 3], DType::F32, device)?,
                indices: Tensor::<R>::empty(&[0, 3], DType::I32, device)?,
                aabbs: Tensor::<R>::zeros(&[k, 6], DType::F32, device)?,
                element_ids,
                vertex_element: Tensor::<R>::empty(&[0], DType::I32, device)?,
                placement_slots,
                origin_shift_m,
            });
        }

        let positions = {
            let pos: Vec<f32> = self.positions_f32.iter().map(|v| v.to_native()).collect();
            Tensor::<R>::from_slice(&pos, &[n, 3], device)?
        };
        let normals = {
            let nrm: Vec<f32> = self.normals_f32.iter().map(|v| v.to_native()).collect();
            Tensor::<R>::from_slice(&nrm, &[n, 3], device)?
        };
        let vertex_element = {
            let v_elem: Vec<i32> = self.vertex_element.iter().map(|v| v.to_native()).collect();
            Tensor::<R>::from_slice(&v_elem, &[n], device)?
        };

        let indices = if m == 0 {
            Tensor::<R>::empty(&[0, 3], DType::I32, device)?
        } else {
            let idx: Vec<i32> = self.indices_i32.iter().map(|v| v.to_native()).collect();
            Tensor::<R>::from_slice(&idx, &[m, 3], device)?
        };

        let aabbs = if k == 0 {
            Tensor::<R>::empty(&[0, 6], DType::F32, device)?
        } else {
            let aabb: Vec<f32> = self.aabbs_f32.iter().map(|v| v.to_native()).collect();
            Tensor::<R>::from_slice(&aabb, &[k, 6], device)?
        };

        Ok(MeshBuffer {
            positions,
            normals,
            indices,
            aabbs,
            element_ids,
            vertex_element,
            placement_slots,
            origin_shift_m,
        })
    }
}

/// Copies arbitrary bytes into a 16-byte aligned buffer for safe zero-copy `rkyv` validation.
#[must_use]
pub fn align_cache_bytes(bytes: &[u8]) -> rkyv::util::AlignedVec {
    let mut aligned: rkyv::util::AlignedVec = rkyv::util::AlignedVec::with_capacity(bytes.len());
    aligned.extend_from_slice(bytes);
    aligned
}

/// Reads up to `max_bytes` from `reader` into an aligned buffer for safe `rkyv` verification.
pub fn read_cache_bytes<R: Read>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<rkyv::util::AlignedVec, GeomError> {
    let mut aligned: rkyv::util::AlignedVec = rkyv::util::AlignedVec::new();
    let mut chunk = [0_u8; 64 * 1024];
    loop {
        let n = reader.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        let next_len = aligned.len().saturating_add(n);
        if next_len > max_bytes {
            return Err(GeomError::LimitExceeded {
                kind: "max_cache_bytes",
                actual: next_len as u64,
                limit: max_bytes as u64,
            });
        }
        aligned.extend_from_slice(&chunk[..n]);
    }
    Ok(aligned)
}

/// Validates and borrows an [`ArchivedMeshCache`] from aligned `rkyv` bytes without `unsafe`.
pub fn access_mesh_cache(
    aligned: &rkyv::util::AlignedVec,
) -> Result<&ArchivedMeshCache, GeomError> {
    let archived = rkyv::access::<ArchivedMeshCache, rkyv::rancor::Error>(aligned.as_slice())
        .map_err(|err| GeomError::Cache {
            detail: format!("invalid rkyv MeshCache archive: {err}"),
        })?;
    archived.validate()?;
    Ok(archived)
}

/// Validates `bytes` as an `.aecr-cache` archive and uploads it to `device` as a [`MeshBuffer`],
/// returning `(buffer, origin_shift_m)`.
pub fn load_mesh_buffer<R: Runtime<DType = DType>>(
    bytes: &[u8],
    device: &R::Device,
) -> Result<(MeshBuffer<R>, [f64; 3]), GeomError> {
    let aligned = align_cache_bytes(bytes);
    let archived = access_mesh_cache(&aligned)?;
    let shift = archived.origin_shift_m();
    let buffer = archived.upload::<R>(device)?;
    Ok((buffer, shift))
}

fn read_float_tensor_as_f32<R: Runtime<DType = DType>>(
    tensor: &Tensor<R>,
) -> Result<Vec<f32>, GeomError> {
    if tensor.is_empty() {
        return Ok(Vec::new());
    }
    let contig = tensor.contiguous()?;
    match contig.dtype() {
        DType::F32 => Ok(contig.try_to_vec::<f32>()?),
        DType::F64 => Ok(contig
            .try_to_vec::<f64>()?
            .into_iter()
            .map(|v| v as f32)
            .collect()),
        other => Err(GeomError::UnsupportedDType {
            dtype: other,
            runtime: R::name(),
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_fields(
    magic: [u8; 4],
    format_version: u32,
    positions_len: usize,
    normals_len: usize,
    indices_len: usize,
    aabbs_len: usize,
    vertex_element_len: usize,
    element_count: usize,
    origin_shift_m: [f64; 3],
    indices: impl Iterator<Item = i32>,
    vertex_elements: impl Iterator<Item = i32>,
) -> Result<(), GeomError> {
    if magic != CACHE_MAGIC {
        return Err(GeomError::Cache {
            detail: format!("invalid cache magic {magic:?}: expected {CACHE_MAGIC:?}"),
        });
    }
    if format_version != CACHE_FORMAT_VERSION {
        return Err(GeomError::Cache {
            detail: format!(
                "unsupported cache format_version {format_version}: expected {CACHE_FORMAT_VERSION}"
            ),
        });
    }
    if !positions_len.is_multiple_of(3) || normals_len != positions_len {
        return Err(GeomError::Cache {
            detail: "positions_f32 and normals_f32 must have equal length divisible by 3"
                .to_owned(),
        });
    }
    if !indices_len.is_multiple_of(3) {
        return Err(GeomError::Cache {
            detail: "indices_i32 length must be divisible by 3".to_owned(),
        });
    }
    let vertex_count = positions_len / 3;
    if vertex_element_len != vertex_count {
        return Err(GeomError::Cache {
            detail: "vertex_element length must equal vertex count".to_owned(),
        });
    }
    if aabbs_len != element_count.saturating_mul(6) {
        return Err(GeomError::Cache {
            detail: "aabbs_f32 length must equal 6 * element_ids.len()".to_owned(),
        });
    }
    if !origin_shift_m.iter().all(|v| v.is_finite()) {
        return Err(GeomError::Cache {
            detail: "origin_shift_m coordinates must be finite".to_owned(),
        });
    }
    for idx in indices {
        if idx < 0 || (idx as usize) >= vertex_count {
            return Err(GeomError::IndexOutOfBounds {
                entity_id: 0,
                index: i64::from(idx),
                len: vertex_count,
            });
        }
    }
    for elem_idx in vertex_elements {
        if elem_idx < 0 || (elem_idx as usize) >= element_count {
            return Err(GeomError::IndexOutOfBounds {
                entity_id: 0,
                index: i64::from(elem_idx),
                len: element_count,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use numr::dtype::DType;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    use super::{
        CACHE_FORMAT_VERSION, CACHE_MAGIC, MeshCache, access_mesh_cache, align_cache_bytes,
        load_mesh_buffer, read_cache_bytes,
    };
    use crate::error::GeomError;
    use crate::mesh::{HostMeshChunk, MeshBuffer};

    #[test]
    fn round_trips_mesh_buffer_through_rkyv_cache() -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();

        let chunk = HostMeshChunk {
            positions_f32: vec![
                0.0, 0.0, 0.0, //
                1.0, 0.0, 0.0, //
                0.0, 2.0, 0.0, //
            ],
            normals_f32: vec![
                0.0, 0.0, 1.0, //
                0.0, 0.0, 1.0, //
                0.0, 0.0, 1.0, //
            ],
            indices_i32: vec![0, 1, 2],
            aabbs_f32: vec![0.0, 0.0, 0.0, 1.0, 2.0, 0.0],
            element_ids: vec![42],
            vertex_element: vec![0, 0, 0],
            placement_slots: vec![0],
        };
        let original = chunk.upload::<CpuRuntime>(&device)?;
        let shift = [380_000.0, 5_600_000.0, 120.0];

        let cache = MeshCache::from_buffer(&original, shift)?;
        assert_eq!(cache.magic, CACHE_MAGIC);
        assert_eq!(cache.format_version, CACHE_FORMAT_VERSION);

        let mut encoded = Vec::new();
        cache.write_to(&mut encoded)?;

        let mut cursor = Cursor::new(&encoded);
        let aligned = read_cache_bytes(&mut cursor, 1024 * 1024)?;
        let archived = access_mesh_cache(&aligned)?;
        assert_eq!(archived.origin_shift_m(), shift);

        let restored = archived.upload::<CpuRuntime>(&device)?;
        let (restored_convenience, restored_shift) =
            load_mesh_buffer::<CpuRuntime>(&encoded, &device)?;
        assert_eq!(restored_shift, shift);
        assert_eq!(restored.element_ids, original.element_ids);
        assert_eq!(
            restored.positions.try_to_vec::<f32>()?,
            original.positions.try_to_vec::<f32>()?
        );
        assert_eq!(
            restored.normals.try_to_vec::<f32>()?,
            original.normals.try_to_vec::<f32>()?
        );
        assert_eq!(
            restored.indices.try_to_vec::<i32>()?,
            original.indices.try_to_vec::<i32>()?
        );
        assert_eq!(
            restored.aabbs.try_to_vec::<f32>()?,
            original.aabbs.try_to_vec::<f32>()?
        );
        assert_eq!(
            restored.vertex_element.try_to_vec::<i32>()?,
            original.vertex_element.try_to_vec::<i32>()?
        );
        assert_eq!(
            restored_convenience.positions.try_to_vec::<f32>()?,
            original.positions.try_to_vec::<f32>()?
        );

        // Also test empty MeshBuffer round-trip.
        let empty = MeshBuffer::<CpuRuntime>::empty(&device, DType::F32)?;
        let empty_cache = MeshCache::from_buffer(&empty, [0.0; 3])?;
        let empty_bytes = empty_cache.to_bytes()?;
        let (empty_restored, _) = load_mesh_buffer::<CpuRuntime>(&empty_bytes, &device)?;
        assert!(empty_restored.is_empty());

        Ok(())
    }

    #[test]
    fn rejects_bad_magic_version_and_truncated_buffers() -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();
        let valid_cache = MeshCache {
            magic: CACHE_MAGIC,
            format_version: CACHE_FORMAT_VERSION,
            positions_f32: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            normals_f32: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            indices_i32: vec![0, 1, 2],
            aabbs_f32: vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            vertex_element: vec![0, 0, 0],
            element_ids: vec![1],
            origin_shift_m: [0.0; 3],
        };
        let valid_bytes = valid_cache.to_bytes()?;

        // Truncated buffer rejected by rkyv::access.
        for trunc_len in [0usize, 4, valid_bytes.len() / 2, valid_bytes.len() - 1] {
            let truncated = align_cache_bytes(&valid_bytes[..trunc_len]);
            assert!(matches!(
                access_mesh_cache(&truncated),
                Err(GeomError::Cache { .. })
            ));
        }

        // Bad magic rejected.
        let mut bad_magic = valid_cache.clone();
        bad_magic.magic = *b"NOPE";
        assert!(matches!(bad_magic.validate(), Err(GeomError::Cache { .. })));
        let raw_bad_magic = rkyv::to_bytes::<rkyv::rancor::Error>(&bad_magic)?;
        assert!(matches!(
            load_mesh_buffer::<CpuRuntime>(raw_bad_magic.as_slice(), &device),
            Err(GeomError::Cache { .. })
        ));

        // Bad format version rejected.
        let mut bad_ver = valid_cache;
        bad_ver.format_version = 99;
        assert!(matches!(bad_ver.validate(), Err(GeomError::Cache { .. })));
        let raw_bad_ver = rkyv::to_bytes::<rkyv::rancor::Error>(&bad_ver)?;
        assert!(matches!(
            load_mesh_buffer::<CpuRuntime>(raw_bad_ver.as_slice(), &device),
            Err(GeomError::Cache { .. })
        ));

        Ok(())
    }
}
