//! Streaming `.aecr-cache` binary archive with fast preview index and lazy per-element hydration.
//!
//! Uses buffered `std::fs::File` with `Seek`/`Read` random access and zero `unsafe` code.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use ifcr_schema::{
    ElementProperties, PropertyScalar, PropertyValue, SpatialNodeKind, build_placement_table_bytes,
    extract_elements_properties_bytes,
};
use ifcr_step::{
    EntityIndex, EntitySpan, ParsedEntity, ScanLimits, StepValue, build_inverse_graph, index_bytes,
    parse_entity,
};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::error::IfcError;

/// Eight-byte magic header identifying a streaming `.aecr-cache` archive.
pub const STREAMING_CACHE_MAGIC: [u8; 8] = *b"AECRCACH";

/// Current binary format version for the streaming `.aecr-cache` archive.
pub const STREAMING_CACHE_VERSION: u32 = 1;

const HEADER_SIZE: usize = 40;
const PAYLOAD_CRC_SIZE: usize = 4;
const MAX_ELEMENTS: u32 = 10_000_000;
const MAX_INDEX_BYTES: u64 = 256 * 1024 * 1024;
const MAX_PAYLOAD_BYTES: u32 = 64 * 1024 * 1024;

const IDENTITY_MAT4: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

/// Compact per-element index record stored in the `.aecr-cache` preview index section.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct CachedElementIndex {
    /// Compressed 22-character IFC `GlobalId`.
    pub global_id: String,
    /// Numeric STEP `#id` of the element.
    pub step_id: u64,
    /// Uppercase IFC entity type name (for example, `"IFCWALL"`).
    pub entity_type: String,
    /// World-space preview AABB minimum corner `[x, y, z]` in meters.
    pub aabb_min: [f32; 3],
    /// World-space preview AABB maximum corner `[x, y, z]` in meters.
    pub aabb_max: [f32; 3],
    /// Byte offset of the element payload record from the start of the cache file.
    pub payload_offset: u64,
    /// Total byte length of the framed element payload record.
    pub payload_len: u32,
}

/// Scalar property value stored inside a [`CachedProperty`].
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub enum CachedPropertyValue {
    /// Boolean value (`IFCBOOLEAN`).
    Bool(bool),
    /// Tri-state logical value (`IFCLOGICAL`).
    Logical(Option<bool>),
    /// Signed 64-bit integer value (`IFCINTEGER`).
    Integer(i64),
    /// Double-precision floating-point value (`IFCREAL` or measure).
    Real(f64),
    /// String value (`IFCLABEL`, `IFCTEXT`, `IFCIDENTIFIER`).
    String(String),
    /// Absent or empty property value.
    Null,
}

/// Single named property inside a [`CachedPropertySet`].
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct CachedProperty {
    /// Property name (`IfcProperty.Name`).
    pub name: String,
    /// Property scalar value.
    pub value: CachedPropertyValue,
}

/// Property set attached to a cached IFC element.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct CachedPropertySet {
    /// Property set name (for example, `"Pset_WallCommon"`).
    pub name: String,
    /// Properties in declaration order.
    pub properties: Vec<CachedProperty>,
}

/// Full per-element geometry, placement, and property payload hydrated on demand.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct CachedElementPayload {
    /// Compressed 22-character IFC `GlobalId`.
    pub global_id: String,
    /// Numeric STEP `#id` of the element.
    pub step_id: u64,
    /// Uppercase IFC entity type name.
    pub entity_type: String,
    /// Optional `IfcRoot.Name`.
    pub name: Option<String>,
    /// Optional `IfcElement.Tag`.
    pub tag: Option<String>,
    /// Column-major 4x4 world transform matrix in meters.
    pub world_matrix: [f64; 16],
    /// World-space preview AABB minimum corner `[x, y, z]` in meters.
    pub aabb_min: [f32; 3],
    /// World-space preview AABB maximum corner `[x, y, z]` in meters.
    pub aabb_max: [f32; 3],
    /// Attached IFC property sets.
    pub property_sets: Vec<CachedPropertySet>,
    /// Raw STEP Part 21 record bytes for on-demand B-Rep or attribute re-hydration.
    pub raw_step_record: Vec<u8>,
}

/// Summary statistics returned after writing a streaming `.aecr-cache` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheBuildReport {
    /// Number of indexed IFC elements written to the cache.
    pub element_count: usize,
    /// Total file size in bytes (header + payloads + index).
    pub total_bytes: u64,
    /// Byte size of the serialized preview index section.
    pub index_bytes: u64,
    /// Total byte size of all framed per-element payloads.
    pub payload_bytes: u64,
}

/// Streaming writer that builds `.aecr-cache` archives from ISO 10303-21 STEP bytes.
pub struct AecrCacheWriter;

impl AecrCacheWriter {
    /// Parses `step_bytes`, extracts preview AABBs, world placements, and properties in parallel,
    /// and writes a checksummed `.aecr-cache` archive to `out_path`.
    pub fn write_from_step_bytes(
        step_bytes: &[u8],
        out_path: &Path,
    ) -> Result<CacheBuildReport, IfcError> {
        let limits = ScanLimits::default();
        let index = index_bytes(step_bytes, &limits)?;
        let inverse = build_inverse_graph(step_bytes, &index, &limits)?;
        let placements = build_placement_table_bytes(step_bytes, &index, &limits)?;
        let world_matrices = placements.eval_world_matrices_cpu();

        let element_spans = collect_cacheable_elements(&index, &placements.product_placements);
        let element_count_u32 =
            u32::try_from(element_spans.len()).map_err(|_| IfcError::Cache {
                detail: format!("element count {} exceeds u32::MAX", element_spans.len()),
            })?;
        if element_count_u32 > MAX_ELEMENTS {
            return Err(IfcError::Cache {
                detail: format!("element count {element_count_u32} exceeds limit {MAX_ELEMENTS}"),
            });
        }

        let element_ids: Vec<u64> = element_spans.iter().map(|span| span.id).collect();
        let extracted_props =
            extract_elements_properties_bytes(step_bytes, &index, &inverse, &element_ids, &limits)?;

        let prepared = build_prepared_elements(
            step_bytes,
            &index,
            &placements,
            &world_matrices,
            &element_spans,
            &extracted_props,
            &limits,
        )?;

        write_archive_file(out_path, prepared)
    }
}

/// Streaming reader for `.aecr-cache` files using buffered `Seek`/`Read` random access.
pub struct AecrCacheReader {
    file: File,
    entries: Vec<CachedElementIndex>,
    by_global_id: HashMap<String, usize>,
}

impl AecrCacheReader {
    /// Opens an `.aecr-cache` file, validates header and index checksums, and loads only the
    /// preview index table without reading element payloads.
    pub fn open(path: &Path) -> Result<Self, IfcError> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < HEADER_SIZE as u64 {
            return Err(IfcError::Cache {
                detail: format!(
                    "cache file truncated: {file_len} bytes is smaller than {HEADER_SIZE}-byte header"
                ),
            });
        }

        let mut header_buf = [0_u8; HEADER_SIZE];
        file.read_exact(&mut header_buf)?;
        let header = decode_header(&header_buf)?;

        if header.element_count > MAX_ELEMENTS {
            return Err(IfcError::Cache {
                detail: format!(
                    "element count {} exceeds limit {MAX_ELEMENTS}",
                    header.element_count
                ),
            });
        }
        if header.index_len > MAX_INDEX_BYTES {
            return Err(IfcError::Cache {
                detail: format!(
                    "index section {} bytes exceeds limit {MAX_INDEX_BYTES}",
                    header.index_len
                ),
            });
        }
        if header.index_offset < HEADER_SIZE as u64 {
            return Err(IfcError::Cache {
                detail: format!(
                    "invalid index_offset {}: overlaps {HEADER_SIZE}-byte header",
                    header.index_offset
                ),
            });
        }
        let expected_end = header
            .index_offset
            .checked_add(header.index_len)
            .ok_or_else(|| IfcError::Cache {
                detail: "index_offset + index_len overflows u64".to_owned(),
            })?;
        if expected_end != file_len {
            return Err(IfcError::Cache {
                detail: format!(
                    "cache file length mismatch: header expects {expected_end} bytes, file has {file_len} bytes"
                ),
            });
        }

        let index_len_usize = usize::try_from(header.index_len).map_err(|_| IfcError::Cache {
            detail: format!("index_len {} exceeds usize", header.index_len),
        })?;
        let mut aligned: rkyv::util::AlignedVec =
            rkyv::util::AlignedVec::with_capacity(index_len_usize);
        aligned.resize(index_len_usize, 0);

        file.seek(SeekFrom::Start(header.index_offset))?;
        file.read_exact(aligned.as_mut_slice())?;

        let observed_crc = crc32_ieee(aligned.as_slice());
        if observed_crc != header.index_crc32 {
            return Err(IfcError::Cache {
                detail: format!(
                    "index CRC-32 mismatch: expected {:#010x}, got {observed_crc:#010x}",
                    header.index_crc32
                ),
            });
        }

        let entries =
            rkyv::from_bytes::<Vec<CachedElementIndex>, rkyv::rancor::Error>(aligned.as_slice())
                .map_err(|err| IfcError::Cache {
                    detail: format!("failed to validate rkyv index table: {err}"),
                })?;

        if entries.len() != header.element_count as usize {
            return Err(IfcError::Cache {
                detail: format!(
                    "index count mismatch: header declares {}, table contains {}",
                    header.element_count,
                    entries.len()
                ),
            });
        }

        let mut by_global_id = HashMap::with_capacity(entries.len());
        for (idx, entry) in entries.iter().enumerate() {
            if (entry.payload_len as usize) < PAYLOAD_CRC_SIZE
                || entry.payload_len > MAX_PAYLOAD_BYTES
            {
                return Err(IfcError::Cache {
                    detail: format!(
                        "invalid payload_len {} for element '{}'",
                        entry.payload_len, entry.global_id
                    ),
                });
            }
            if entry.payload_offset < HEADER_SIZE as u64 {
                return Err(IfcError::Cache {
                    detail: format!(
                        "payload_offset {} overlaps header for element '{}'",
                        entry.payload_offset, entry.global_id
                    ),
                });
            }
            let payload_end = entry
                .payload_offset
                .checked_add(u64::from(entry.payload_len))
                .ok_or_else(|| IfcError::Cache {
                    detail: format!("payload bounds overflow for element '{}'", entry.global_id),
                })?;
            if payload_end > header.index_offset {
                return Err(IfcError::Cache {
                    detail: format!(
                        "payload end {payload_end} exceeds index_offset {} for element '{}'",
                        header.index_offset, entry.global_id
                    ),
                });
            }
            if by_global_id.insert(entry.global_id.clone(), idx).is_some() {
                return Err(IfcError::Cache {
                    detail: format!("duplicate GlobalId '{}' in cache index", entry.global_id),
                });
            }
        }

        Ok(Self {
            file,
            entries,
            by_global_id,
        })
    }

    /// Returns the number of indexed elements in the cache.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the cache contains zero elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the loaded preview index entries in archive order.
    #[must_use]
    pub fn entries(&self) -> &[CachedElementIndex] {
        &self.entries
    }

    /// Looks up a preview index entry by `global_id` in `O(1)` time.
    #[must_use]
    pub fn get_index(&self, global_id: &str) -> Option<&CachedElementIndex> {
        let &idx = self.by_global_id.get(global_id)?;
        self.entries.get(idx)
    }

    /// Seeks directly to the payload offset of `global_id`, verifies its CRC-32 and `rkyv`
    /// archive integrity, and returns only that single element's payload.
    pub fn hydrate_element(&mut self, global_id: &str) -> Result<CachedElementPayload, IfcError> {
        let &idx = self
            .by_global_id
            .get(global_id)
            .ok_or_else(|| IfcError::NotFound {
                global_id: global_id.to_owned(),
            })?;
        let entry = self.entries.get(idx).ok_or_else(|| IfcError::NotFound {
            global_id: global_id.to_owned(),
        })?;

        let total_len = entry.payload_len as usize;
        if total_len < PAYLOAD_CRC_SIZE {
            return Err(IfcError::Cache {
                detail: format!("truncated payload length {total_len} for element '{global_id}'"),
            });
        }

        let mut raw = vec![0_u8; total_len];
        self.file.seek(SeekFrom::Start(entry.payload_offset))?;
        self.file
            .read_exact(&mut raw)
            .map_err(|err| IfcError::Cache {
                detail: format!("failed to read payload for '{global_id}': {err}"),
            })?;

        let expected_crc = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let payload_slice = &raw[PAYLOAD_CRC_SIZE..];
        let observed_crc = crc32_ieee(payload_slice);
        if observed_crc != expected_crc {
            return Err(IfcError::Cache {
                detail: format!(
                    "payload CRC-32 mismatch for '{global_id}': expected {expected_crc:#010x}, got {observed_crc:#010x}"
                ),
            });
        }

        let mut aligned: rkyv::util::AlignedVec =
            rkyv::util::AlignedVec::with_capacity(payload_slice.len());
        aligned.extend_from_slice(payload_slice);

        rkyv::from_bytes::<CachedElementPayload, rkyv::rancor::Error>(aligned.as_slice()).map_err(
            |err| IfcError::Cache {
                detail: format!("failed to validate rkyv payload for '{global_id}': {err}"),
            },
        )
    }
}

struct ArchiveHeader {
    element_count: u32,
    index_offset: u64,
    index_len: u64,
    index_crc32: u32,
}

fn encode_header(header: &ArchiveHeader) -> [u8; HEADER_SIZE] {
    let mut buf = [0_u8; HEADER_SIZE];
    buf[0..8].copy_from_slice(&STREAMING_CACHE_MAGIC);
    buf[8..12].copy_from_slice(&STREAMING_CACHE_VERSION.to_le_bytes());
    buf[12..16].copy_from_slice(&header.element_count.to_le_bytes());
    buf[16..24].copy_from_slice(&header.index_offset.to_le_bytes());
    buf[24..32].copy_from_slice(&header.index_len.to_le_bytes());
    buf[32..36].copy_from_slice(&header.index_crc32.to_le_bytes());
    let header_crc = crc32_ieee(&buf[0..36]);
    buf[36..40].copy_from_slice(&header_crc.to_le_bytes());
    buf
}

fn decode_header(buf: &[u8; HEADER_SIZE]) -> Result<ArchiveHeader, IfcError> {
    if buf[0..8] != STREAMING_CACHE_MAGIC {
        return Err(IfcError::Cache {
            detail: format!(
                "invalid cache magic {:?}: expected {STREAMING_CACHE_MAGIC:?}",
                &buf[0..8]
            ),
        });
    }
    let expected_header_crc = u32::from_le_bytes([buf[36], buf[37], buf[38], buf[39]]);
    let observed_header_crc = crc32_ieee(&buf[0..36]);
    if observed_header_crc != expected_header_crc {
        return Err(IfcError::Cache {
            detail: format!(
                "header CRC-32 mismatch: expected {expected_header_crc:#010x}, got {observed_header_crc:#010x}"
            ),
        });
    }
    let version = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
    if version != STREAMING_CACHE_VERSION {
        return Err(IfcError::Cache {
            detail: format!(
                "unsupported cache version {version}: expected {STREAMING_CACHE_VERSION}"
            ),
        });
    }
    let element_count = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
    let index_offset = u64::from_le_bytes([
        buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
    ]);
    let index_len = u64::from_le_bytes([
        buf[24], buf[25], buf[26], buf[27], buf[28], buf[29], buf[30], buf[31],
    ]);
    let index_crc32 = u32::from_le_bytes([buf[32], buf[33], buf[34], buf[35]]);
    Ok(ArchiveHeader {
        element_count,
        index_offset,
        index_len,
        index_crc32,
    })
}

struct PreparedElement {
    global_id: String,
    step_id: u64,
    entity_type: String,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    payload_crc32: u32,
    payload_bytes: rkyv::util::AlignedVec,
}

fn write_archive_file(
    out_path: &Path,
    prepared: Vec<PreparedElement>,
) -> Result<CacheBuildReport, IfcError> {
    let file = File::create(out_path)?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);

    // Reserve header bytes at offset 0.
    writer.write_all(&[0_u8; HEADER_SIZE])?;

    let mut cursor = HEADER_SIZE as u64;
    let mut payload_bytes_total = 0_u64;
    let mut index_entries = Vec::with_capacity(prepared.len());

    for item in prepared {
        let framed_len_usize = PAYLOAD_CRC_SIZE
            .checked_add(item.payload_bytes.len())
            .ok_or_else(|| IfcError::Cache {
                detail: format!("payload size overflow for '{}'", item.global_id),
            })?;
        let payload_len = u32::try_from(framed_len_usize).map_err(|_| IfcError::Cache {
            detail: format!("payload size {framed_len_usize} exceeds u32::MAX"),
        })?;
        if payload_len > MAX_PAYLOAD_BYTES {
            return Err(IfcError::Cache {
                detail: format!(
                    "payload size {payload_len} exceeds limit {MAX_PAYLOAD_BYTES} for '{}'",
                    item.global_id
                ),
            });
        }

        let payload_offset = cursor;
        writer.write_all(&item.payload_crc32.to_le_bytes())?;
        writer.write_all(item.payload_bytes.as_slice())?;

        cursor = cursor
            .checked_add(u64::from(payload_len))
            .ok_or_else(|| IfcError::Cache {
                detail: "archive file size overflow".to_owned(),
            })?;
        payload_bytes_total = payload_bytes_total.saturating_add(u64::from(payload_len));

        index_entries.push(CachedElementIndex {
            global_id: item.global_id,
            step_id: item.step_id,
            entity_type: item.entity_type,
            aabb_min: item.aabb_min,
            aabb_max: item.aabb_max,
            payload_offset,
            payload_len,
        });
    }

    let index_offset = cursor;
    let index_aligned =
        rkyv::to_bytes::<rkyv::rancor::Error>(&index_entries).map_err(|err| IfcError::Cache {
            detail: format!("failed to serialize index table: {err}"),
        })?;
    let index_len = index_aligned.len() as u64;
    if index_len > MAX_INDEX_BYTES {
        return Err(IfcError::Cache {
            detail: format!("index section {index_len} bytes exceeds limit {MAX_INDEX_BYTES}"),
        });
    }
    let index_crc32 = crc32_ieee(index_aligned.as_slice());
    writer.write_all(index_aligned.as_slice())?;
    writer.flush()?;

    let element_count = index_entries.len();
    let header = ArchiveHeader {
        element_count: element_count as u32,
        index_offset,
        index_len,
        index_crc32,
    };
    let header_bytes = encode_header(&header);

    let mut file = writer
        .into_inner()
        .map_err(|err| IfcError::Io(err.into_error()))?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header_bytes)?;
    file.flush()?;

    let total_bytes = index_offset.saturating_add(index_len);
    Ok(CacheBuildReport {
        element_count,
        total_bytes,
        index_bytes: index_len,
        payload_bytes: payload_bytes_total,
    })
}

fn collect_cacheable_elements(
    index: &EntityIndex,
    product_placements: &[(u64, u32)],
) -> Vec<EntitySpan> {
    let mut spans = Vec::with_capacity(product_placements.len());
    for &(product_id, _) in product_placements {
        let Some(span) = index.get(product_id) else {
            continue;
        };
        let Some(type_name) = index.type_name(span.type_id) else {
            continue;
        };
        if SpatialNodeKind::from_type_name(type_name).is_some() {
            continue;
        }
        spans.push(span);
    }

    // Also capture unplaced building elements that have no ObjectPlacement reference.
    for slot in 0..index.len() {
        let Some(span) = index.at(slot) else {
            continue;
        };
        let Some(type_name) = index.type_name(span.type_id) else {
            continue;
        };
        if is_common_element_type(type_name)
            && product_placements
                .binary_search_by_key(&span.id, |&(id, _)| id)
                .is_err()
        {
            spans.push(span);
        }
    }

    spans.sort_unstable_by_key(|span| span.id);
    spans.dedup_by_key(|span| span.id);
    spans
}

fn is_common_element_type(type_name: &str) -> bool {
    matches!(
        type_name,
        "IFCWALL"
            | "IFCWALLSTANDARDCASE"
            | "IFCCOLUMN"
            | "IFCCOLUMNSTANDARDCASE"
            | "IFCBEAM"
            | "IFCBEAMSTANDARDCASE"
            | "IFCSLAB"
            | "IFCSLABSTANDARDCASE"
            | "IFCDOOR"
            | "IFCDOORSTANDARDCASE"
            | "IFCWINDOW"
            | "IFCWINDOWSTANDARDCASE"
            | "IFCROOF"
            | "IFCSTAIR"
            | "IFCSTAIRFLIGHT"
            | "IFCRAMP"
            | "IFCRAMPFLIGHT"
            | "IFCRAILING"
            | "IFCCURTAINWALL"
            | "IFCMEMBER"
            | "IFCPLATE"
            | "IFCFOOTING"
            | "IFCPILE"
            | "IFCOPENINGELEMENT"
            | "IFCCOVERING"
            | "IFCFURNISHINGELEMENT"
            | "IFCFURNITURE"
            | "IFCBUILDINGELEMENTPROXY"
            | "IFCELEMENTASSEMBLY"
            | "IFCALIGNMENT"
    )
}

fn build_prepared_elements(
    step_bytes: &[u8],
    index: &EntityIndex,
    placements: &ifcr_schema::PlacementTable,
    world_matrices: &[[f64; 16]],
    element_spans: &[EntitySpan],
    extracted_props: &[ElementProperties],
    limits: &ScanLimits,
) -> Result<Vec<PreparedElement>, IfcError> {
    #[cfg(feature = "rayon")]
    {
        element_spans
            .par_iter()
            .zip(extracted_props.par_iter())
            .map(|(&span, props)| {
                prepare_one_element(
                    step_bytes,
                    index,
                    placements,
                    world_matrices,
                    span,
                    props,
                    limits,
                )
            })
            .collect()
    }
    #[cfg(not(feature = "rayon"))]
    {
        element_spans
            .iter()
            .zip(extracted_props.iter())
            .map(|(&span, props)| {
                prepare_one_element(
                    step_bytes,
                    index,
                    placements,
                    world_matrices,
                    span,
                    props,
                    limits,
                )
            })
            .collect()
    }
}

fn prepare_one_element(
    step_bytes: &[u8],
    index: &EntityIndex,
    placements: &ifcr_schema::PlacementTable,
    world_matrices: &[[f64; 16]],
    span: EntitySpan,
    props: &ElementProperties,
    limits: &ScanLimits,
) -> Result<PreparedElement, IfcError> {
    let start = usize::try_from(span.offset).map_err(|_| IfcError::Cache {
        detail: format!("entity #{} offset {} exceeds usize", span.id, span.offset),
    })?;
    let end = start
        .checked_add(span.len as usize)
        .ok_or_else(|| IfcError::Cache {
            detail: format!("entity #{} span end overflow", span.id),
        })?;
    let raw_slice = step_bytes.get(start..end).ok_or_else(|| IfcError::Cache {
        detail: format!("entity #{} span {start}..{end} out of bounds", span.id),
    })?;

    let ParsedEntity::Simple(record) = parse_entity(raw_slice, limits)? else {
        return Err(IfcError::Cache {
            detail: format!("complex entity #{} is not a simple IFC product", span.id),
        });
    };

    let global_id = match record.args.first() {
        Some(StepValue::String(s)) if !s.is_empty() => s.clone(),
        _ => format!("STEP_{}", span.id),
    };
    let name = match record.args.get(2) {
        Some(StepValue::String(s)) => Some(s.clone()),
        _ => None,
    };
    let rep_id = match record.args.get(6) {
        Some(StepValue::EntityRef(id)) => Some(*id),
        _ => None,
    };
    let tag = match record.args.get(7) {
        Some(StepValue::String(s)) => Some(s.clone()),
        _ => None,
    };

    let entity_type = index
        .type_name(span.type_id)
        .unwrap_or(record.type_name.as_str())
        .to_owned();

    let world_matrix = placements
        .product_placement_slot(span.id)
        .and_then(|slot| world_matrices.get(slot as usize).copied())
        .unwrap_or(IDENTITY_MAT4);

    let (aabb_min, aabb_max) =
        extract_preview_aabb(step_bytes, index, rep_id, &world_matrix, limits);

    let property_sets = convert_property_sets(props);

    let payload = CachedElementPayload {
        global_id: global_id.clone(),
        step_id: span.id,
        entity_type: entity_type.clone(),
        name,
        tag,
        world_matrix,
        aabb_min,
        aabb_max,
        property_sets,
        raw_step_record: raw_slice.to_vec(),
    };

    let payload_bytes =
        rkyv::to_bytes::<rkyv::rancor::Error>(&payload).map_err(|err| IfcError::Cache {
            detail: format!("failed to serialize payload for #{}: {err}", span.id),
        })?;
    let payload_crc32 = crc32_ieee(payload_bytes.as_slice());

    Ok(PreparedElement {
        global_id,
        step_id: span.id,
        entity_type,
        aabb_min,
        aabb_max,
        payload_crc32,
        payload_bytes,
    })
}

fn convert_property_sets(props: &ElementProperties) -> Vec<CachedPropertySet> {
    let mut out = Vec::with_capacity(props.property_sets.len());
    for pset in &props.property_sets {
        let mut cached_props = Vec::with_capacity(pset.properties.len());
        for entry in &pset.properties {
            let value = match &entry.value {
                PropertyValue::Single(Some(scalar)) => convert_scalar(scalar),
                PropertyValue::Single(None) => CachedPropertyValue::Null,
                PropertyValue::Enumerated { values, .. } | PropertyValue::List(values) => values
                    .first()
                    .map(convert_scalar)
                    .unwrap_or(CachedPropertyValue::Null),
                PropertyValue::Bounded {
                    set_point,
                    upper,
                    lower,
                } => set_point
                    .as_ref()
                    .or(upper.as_ref())
                    .or(lower.as_ref())
                    .map(convert_scalar)
                    .unwrap_or(CachedPropertyValue::Null),
            };
            cached_props.push(CachedProperty {
                name: entry.name.clone(),
                value,
            });
        }
        out.push(CachedPropertySet {
            name: pset.name.clone().unwrap_or_default(),
            properties: cached_props,
        });
    }
    out
}

fn convert_scalar(scalar: &PropertyScalar) -> CachedPropertyValue {
    match scalar {
        PropertyScalar::Bool(v) => CachedPropertyValue::Bool(*v),
        PropertyScalar::Logical(v) => CachedPropertyValue::Logical(*v),
        PropertyScalar::Integer(v) => CachedPropertyValue::Integer(*v),
        PropertyScalar::Real(v) => CachedPropertyValue::Real(*v),
        PropertyScalar::String(s) => CachedPropertyValue::String(s.clone()),
    }
}

fn extract_preview_aabb(
    step_bytes: &[u8],
    index: &EntityIndex,
    rep_id: Option<u64>,
    world_matrix: &[f64; 16],
    limits: &ScanLimits,
) -> ([f32; 3], [f32; 3]) {
    if let Some(id) = rep_id
        && let Some((local_min, local_max)) =
            extract_local_aabb_from_product_shape(step_bytes, index, id, limits)
    {
        return transform_aabb(local_min, local_max, world_matrix);
    }
    let origin = [
        world_matrix[12] as f32,
        world_matrix[13] as f32,
        world_matrix[14] as f32,
    ];
    (origin, origin)
}

fn extract_local_aabb_from_product_shape(
    step_bytes: &[u8],
    index: &EntityIndex,
    shape_id: u64,
    limits: &ScanLimits,
) -> Option<([f64; 3], [f64; 3])> {
    let shape = read_simple(step_bytes, index, shape_id, limits)?;
    if shape.type_name != "IFCPRODUCTDEFINITIONSHAPE" {
        return None;
    }
    let StepValue::List(reps) = shape.args.get(2)? else {
        return None;
    };

    let mut min_pt = [f64::INFINITY; 3];
    let mut max_pt = [f64::NEG_INFINITY; 3];
    let mut found = false;

    for rep_val in reps {
        let StepValue::EntityRef(rep_id) = rep_val else {
            continue;
        };
        let Some(rep) = read_simple(step_bytes, index, *rep_id, limits) else {
            continue;
        };
        let Some(StepValue::List(items)) = rep.args.get(3) else {
            continue;
        };
        for item_val in items {
            let StepValue::EntityRef(item_id) = item_val else {
                continue;
            };
            if let Some((imin, imax)) = extract_item_aabb(step_bytes, index, *item_id, limits) {
                for axis in 0..3 {
                    min_pt[axis] = min_pt[axis].min(imin[axis]);
                    max_pt[axis] = max_pt[axis].max(imax[axis]);
                }
                found = true;
            }
        }
    }

    if found { Some((min_pt, max_pt)) } else { None }
}

fn extract_item_aabb(
    step_bytes: &[u8],
    index: &EntityIndex,
    item_id: u64,
    limits: &ScanLimits,
) -> Option<([f64; 3], [f64; 3])> {
    let item = read_simple(step_bytes, index, item_id, limits)?;
    match item.type_name.as_str() {
        "IFCEXTRUDEDAREASOLID" => {
            let StepValue::EntityRef(profile_id) = item.args.first()? else {
                return None;
            };
            let depth = value_as_f64(item.args.get(3)?)?;
            let (hx, hy) = extract_profile_half_extents(step_bytes, index, *profile_id, limits)?;
            let z_min = depth.min(0.0);
            let z_max = depth.max(0.0);
            Some(([-hx, -hy, z_min], [hx, hy, z_max]))
        }
        "IFCBOUNDINGBOX" => {
            let StepValue::EntityRef(corner_id) = item.args.first()? else {
                return None;
            };
            let corner = read_cartesian_point_3d(step_bytes, index, *corner_id, limits)?;
            let dx = value_as_f64(item.args.get(1)?)?;
            let dy = value_as_f64(item.args.get(2)?)?;
            let dz = value_as_f64(item.args.get(3)?)?;
            Some((
                [
                    corner[0].min(corner[0] + dx),
                    corner[1].min(corner[1] + dy),
                    corner[2].min(corner[2] + dz),
                ],
                [
                    corner[0].max(corner[0] + dx),
                    corner[1].max(corner[1] + dy),
                    corner[2].max(corner[2] + dz),
                ],
            ))
        }
        _ => None,
    }
}

fn extract_profile_half_extents(
    step_bytes: &[u8],
    index: &EntityIndex,
    profile_id: u64,
    limits: &ScanLimits,
) -> Option<(f64, f64)> {
    let profile = read_simple(step_bytes, index, profile_id, limits)?;
    match profile.type_name.as_str() {
        "IFCRECTANGLEPROFILEDEF" => {
            let x_dim = value_as_f64(profile.args.get(3)?)?.abs();
            let y_dim = value_as_f64(profile.args.get(4)?)?.abs();
            Some((x_dim * 0.5, y_dim * 0.5))
        }
        "IFCCIRCLEPROFILEDEF" => {
            let radius = value_as_f64(profile.args.get(3)?)?.abs();
            Some((radius, radius))
        }
        _ => None,
    }
}

fn read_cartesian_point_3d(
    step_bytes: &[u8],
    index: &EntityIndex,
    point_id: u64,
    limits: &ScanLimits,
) -> Option<[f64; 3]> {
    let pt = read_simple(step_bytes, index, point_id, limits)?;
    let StepValue::List(coords) = pt.args.first()? else {
        return None;
    };
    let x = coords.first().and_then(value_as_f64).unwrap_or(0.0);
    let y = coords.get(1).and_then(value_as_f64).unwrap_or(0.0);
    let z = coords.get(2).and_then(value_as_f64).unwrap_or(0.0);
    Some([x, y, z])
}

fn read_simple(
    step_bytes: &[u8],
    index: &EntityIndex,
    entity_id: u64,
    limits: &ScanLimits,
) -> Option<ifcr_step::EntityRecord> {
    let span = index.get(entity_id)?;
    let start = usize::try_from(span.offset).ok()?;
    let end = start.checked_add(span.len as usize)?;
    let raw = step_bytes.get(start..end)?;
    match parse_entity(raw, limits).ok()? {
        ParsedEntity::Simple(rec) => Some(rec),
        ParsedEntity::Complex(_) => None,
    }
}

fn value_as_f64(value: &StepValue) -> Option<f64> {
    match value {
        StepValue::Real(v) if v.is_finite() => Some(*v),
        StepValue::Integer(v) => Some(*v as f64),
        _ => None,
    }
}

fn transform_aabb(local_min: [f64; 3], local_max: [f64; 3], m: &[f64; 16]) -> ([f32; 3], [f32; 3]) {
    let mut w_min = [f64::INFINITY; 3];
    let mut w_max = [f64::NEG_INFINITY; 3];

    for ix in 0..2 {
        let x = if ix == 0 { local_min[0] } else { local_max[0] };
        for iy in 0..2 {
            let y = if iy == 0 { local_min[1] } else { local_max[1] };
            for iz in 0..2 {
                let z = if iz == 0 { local_min[2] } else { local_max[2] };
                let wx = m[0] * x + m[4] * y + m[8] * z + m[12];
                let wy = m[1] * x + m[5] * y + m[9] * z + m[13];
                let wz = m[2] * x + m[6] * y + m[10] * z + m[14];
                w_min[0] = w_min[0].min(wx);
                w_min[1] = w_min[1].min(wy);
                w_min[2] = w_min[2].min(wz);
                w_max[0] = w_max[0].max(wx);
                w_max[1] = w_max[1].max(wy);
                w_max[2] = w_max[2].max(wz);
            }
        }
    }

    (
        [w_min[0] as f32, w_min[1] as f32, w_min[2] as f32],
        [w_max[0] as f32, w_max[1] as f32, w_max[2] as f32],
    )
}

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0_u32; 256];
    let mut i = 0_usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

static CRC32_TABLE: [u32; 256] = build_crc32_table();

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in bytes {
        let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{Seek, SeekFrom, Write};

    use ifcr_schema::{ElementArgs, IfcModelBuilder, IfcModelConfig, PropertySpec};

    use super::{
        AecrCacheReader, AecrCacheWriter, CachedPropertyValue, HEADER_SIZE, STREAMING_CACHE_MAGIC,
        crc32_ieee,
    };
    use crate::error::IfcError;

    fn temp_cache_path(label: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        p.push(format!("ifcr_cache_unit_{label}_{pid}.aecr-cache"));
        p
    }

    #[test]
    fn crc32_matches_ieee_check_value() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn roundtrips_small_ifc_and_rejects_corruption() -> Result<(), Box<dyn std::error::Error>> {
        let mut model = IfcModelBuilder::new(IfcModelConfig::default())?;
        let proj = model.add_project("UnitProj", None)?;
        let storey_pl = model.add_local_placement(None, [10.0, 20.0, 0.0], None, None)?;
        let storey = model.add_storey("L1", None, Some(storey_pl), Some(0.0))?;
        model.add_rel_aggregates(proj, &[storey])?;

        let wall_pl = model.add_local_placement(Some(storey_pl), [1.0, 2.0, 3.0], None, None)?;
        let prof = model.add_rectangle_profile(None, None, 4.0, 0.2)?;
        let solid = model.add_extruded_area_solid(prof, None, [0.0, 0.0, 1.0], 3.0)?;
        let shape = model.add_product_definition_shape("Body", "SweptSolid", &[solid])?;
        let wall = model.add_wall(
            ElementArgs::new("Wall-A")
                .with_placement(wall_pl)
                .with_representation(shape)
                .with_tag("W-A"),
        )?;
        model.add_rel_contained_in_spatial_structure(storey, &[wall])?;
        model.add_property_set(
            Some("Pset_WallCommon"),
            None,
            &[wall],
            &[
                PropertySpec::bool("IsExternal", true),
                PropertySpec::real("ThermalTransmittance", 0.35),
            ],
        )?;

        let step_str = model.to_step_string()?;
        let path = temp_cache_path("roundtrip");
        let report = AecrCacheWriter::write_from_step_bytes(step_str.as_bytes(), &path)?;
        assert_eq!(report.element_count, 1);
        assert!(report.total_bytes > HEADER_SIZE as u64);

        let mut reader = AecrCacheReader::open(&path)?;
        assert_eq!(reader.len(), 1);
        let entry = reader.entries().first().ok_or("missing entry")?.clone();
        assert_eq!(entry.entity_type, "IFCWALL");
        assert_eq!(entry.step_id, wall);
        // World origin is (11, 22, 3), local box [-2, -0.1, 0]..[2, 0.1, 3].
        assert!((entry.aabb_min[0] - 9.0).abs() < 1e-4);
        assert!((entry.aabb_max[0] - 13.0).abs() < 1e-4);
        assert!((entry.aabb_min[2] - 3.0).abs() < 1e-4);
        assert!((entry.aabb_max[2] - 6.0).abs() < 1e-4);

        let payload = reader.hydrate_element(&entry.global_id)?;
        assert_eq!(payload.name.as_deref(), Some("Wall-A"));
        assert_eq!(payload.tag.as_deref(), Some("W-A"));
        assert!((payload.world_matrix[12] - 11.0).abs() < 1e-9);
        assert!((payload.world_matrix[13] - 22.0).abs() < 1e-9);
        assert!((payload.world_matrix[14] - 3.0).abs() < 1e-9);
        assert_eq!(payload.property_sets.len(), 1);
        assert_eq!(payload.property_sets[0].name, "Pset_WallCommon");
        assert_eq!(
            payload.property_sets[0].properties[0].value,
            CachedPropertyValue::Bool(true)
        );

        // Missing GlobalId returns NotFound.
        assert!(matches!(
            reader.hydrate_element("0000000000000000000000"),
            Err(IfcError::NotFound { .. })
        ));

        // Corrupt magic header.
        let bad_magic_path = temp_cache_path("bad_magic");
        fs::copy(&path, &bad_magic_path)?;
        {
            let mut f = fs::OpenOptions::new().write(true).open(&bad_magic_path)?;
            f.seek(SeekFrom::Start(0))?;
            f.write_all(b"BADMAGIC")?;
        }
        assert!(matches!(
            AecrCacheReader::open(&bad_magic_path),
            Err(IfcError::Cache { .. })
        ));

        // Verify valid magic constant.
        assert_eq!(&STREAMING_CACHE_MAGIC, b"AECRCACH");

        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&bad_magic_path);
        Ok(())
    }
}
