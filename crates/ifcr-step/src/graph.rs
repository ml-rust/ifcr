use std::io::{ErrorKind, Read, Seek, SeekFrom};

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::index::EntityIndex;
use crate::lexer::{check_max_string_bytes, parse_u64_ascii, skip_ws_and_comments};
use crate::{ScanLimits, StepError};

/// Compressed Sparse Row (CSR) inverse entity reference graph indexed by dense entity slot.
///
/// For any target entity at dense slot `target_slot` in `0..index.len()`,
/// [`InverseGraph::referrers`] returns the ascending deduplicated slice of source entity slots
/// (`0..index.len()`) whose STEP records contain `#target_id`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct InverseGraph {
    /// CSR row offset array of length `num_entities + 1`.
    pub row_ptr: Vec<u32>,
    /// Flattened CSR referrer entity slot indices of length `num_edges`.
    pub col_idx: Vec<u32>,
}

impl InverseGraph {
    /// Creates an empty [`InverseGraph`] with `num_entities` nodes and zero edges.
    pub fn new_empty(num_entities: usize) -> Result<Self, StepError> {
        check_u32_limit(num_entities, "graph_nodes")?;
        Ok(Self {
            row_ptr: vec![0_u32; num_entities + 1],
            col_idx: Vec::new(),
        })
    }

    /// Returns the number of entity nodes in the graph.
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.row_ptr.len().saturating_sub(1)
    }

    /// Returns the total number of deduplicated directed edges in the graph.
    #[must_use]
    pub fn num_edges(&self) -> usize {
        self.col_idx.len()
    }

    /// Returns the sorted slice of entity slots that reference `target_slot`.
    ///
    /// Returns `&[]` if `target_slot` is out of range or has no referrers.
    #[must_use]
    pub fn referrers(&self, target_slot: usize) -> &[u32] {
        let Some(&start) = self.row_ptr.get(target_slot) else {
            return &[];
        };
        let Some(&end) = self.row_ptr.get(target_slot + 1) else {
            return &[];
        };
        self.col_idx
            .get(start as usize..end as usize)
            .unwrap_or_default()
    }

    /// Looks up `target_id` in `index` and returns the sorted slice of referrer entity slots.
    ///
    /// Returns `&[]` if `target_id` is absent from `index` or has no referrers.
    #[must_use]
    pub fn referrers_by_id(&self, index: &EntityIndex, target_id: u64) -> &[u32] {
        let Ok(slot) = index.ids().binary_search(&target_id) else {
            return &[];
        };
        self.referrers(slot)
    }
}

/// Builds an [`InverseGraph`] from an in-memory STEP byte slice and its [`EntityIndex`].
///
/// Scans entity chunks in parallel when the `rayon` feature is enabled and sequentially
/// otherwise. Ignores dangling `#id` references not present in `index`, deduplicates and sorts
/// every row for deterministic output, and rejects `u32` node/edge overflows with
/// [`StepError::LimitExceeded`].
pub fn build_inverse_graph(
    bytes: &[u8],
    index: &EntityIndex,
    limits: &ScanLimits,
) -> Result<InverseGraph, StepError> {
    limits.validate()?;
    let n = index.len();
    check_u32_limit(n, "graph_nodes")?;
    if n == 0 {
        return InverseGraph::new_empty(0);
    }

    #[cfg(feature = "rayon")]
    let edges = {
        const CHUNK_ENTITIES: usize = 2048;
        let num_chunks = n.div_ceil(CHUNK_ENTITIES);
        let chunk_results: Vec<Result<Vec<(u32, u32)>, StepError>> = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let start = chunk_idx * CHUNK_ENTITIES;
                let end = (start + CHUNK_ENTITIES).min(n);
                let mut local_refs = Vec::new();
                let mut chunk_edges = Vec::new();
                for src_slot in start..end {
                    scan_indexed_entity(bytes, index, src_slot, limits, &mut local_refs)?;
                    let src = src_slot as u32;
                    for &target in &local_refs {
                        chunk_edges.push((target, src));
                    }
                }
                Ok(chunk_edges)
            })
            .collect();

        flatten_chunk_edges(chunk_results)?
    };

    #[cfg(not(feature = "rayon"))]
    let edges = {
        let mut local_refs = Vec::new();
        let mut edges = Vec::new();
        for src_slot in 0..n {
            scan_indexed_entity(bytes, index, src_slot, limits, &mut local_refs)?;
            let next_len = edges.len().saturating_add(local_refs.len());
            check_u32_limit(next_len, "graph_edges")?;
            let src = src_slot as u32;
            for &target in &local_refs {
                edges.push((target, src));
            }
        }
        edges
    };

    edges_to_csr(n, edges)
}

/// Builds an [`InverseGraph`] from a seekable STEP stream using bounded chunked reads.
///
/// Sorts indexed spans by stream offset so reads proceed sequentially in `limits.chunk_bytes`
/// windows without per-entity seeking, scanning each buffered batch in parallel when `rayon` is
/// enabled. Produces identical output to [`build_inverse_graph`].
pub fn build_inverse_graph_reader<R: Read + Seek>(
    reader: &mut R,
    index: &EntityIndex,
    limits: &ScanLimits,
) -> Result<InverseGraph, StepError> {
    limits.validate()?;
    let n = index.len();
    check_u32_limit(n, "graph_nodes")?;
    if n == 0 {
        return InverseGraph::new_empty(0);
    }

    let mut entries: Vec<(u64, u32, u32)> = Vec::with_capacity(n);
    for slot in 0..n {
        let span = index.at(slot).ok_or(StepError::Syntax {
            offset: 0,
            detail: "entity slot out of range",
        })?;
        if span.len as usize > limits.max_entity_bytes {
            return Err(StepError::LimitExceeded {
                kind: "max_entity_bytes",
                actual: u64::from(span.len),
                limit: limits.max_entity_bytes as u64,
            });
        }
        entries.push((span.offset, span.len, slot as u32));
    }

    #[cfg(feature = "rayon")]
    entries.par_sort_unstable_by_key(|e| e.0);
    #[cfg(not(feature = "rayon"))]
    entries.sort_unstable_by_key(|e| e.0);

    let read_chunk_size = limits.chunk_bytes.max(64);
    let mut buf: Vec<u8> = Vec::new();
    let mut io_buf = vec![0_u8; read_chunk_size];
    let mut buf_start = 0_u64;
    let mut cursor_pos = u64::MAX;
    let mut edges: Vec<(u32, u32)> = Vec::new();
    let mut idx = 0usize;

    while let Some(&(first_off, first_len, _)) = entries.get(idx) {
        let need = first_len as usize;
        let buf_end = buf_start.saturating_add(buf.len() as u64);
        if first_off >= buf_start && first_off < buf_end {
            let drop_len = (first_off - buf_start) as usize;
            buf.drain(..drop_len);
            buf_start = first_off;
        } else {
            buf.clear();
            buf_start = first_off;
            if cursor_pos != first_off {
                reader
                    .seek(SeekFrom::Start(first_off))
                    .map_err(|source| StepError::Io {
                        offset: first_off,
                        source,
                    })?;
                cursor_pos = first_off;
            }
        }

        let target_len = read_chunk_size.max(need);
        while buf.len() < target_len {
            let read_off = cursor_pos;
            let n_read = match reader.read(&mut io_buf) {
                Ok(0) => break,
                Ok(k) => k,
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(source) => {
                    return Err(StepError::Io {
                        offset: read_off,
                        source,
                    });
                }
            };
            cursor_pos = cursor_pos.saturating_add(n_read as u64);
            if let Some(chunk) = io_buf.get(..n_read) {
                buf.extend_from_slice(chunk);
            }
        }

        if buf.len() < need {
            return Err(StepError::Truncated {
                offset: first_off,
                context: "entity record read",
            });
        }

        let batch_end_off = buf_start.saturating_add(buf.len() as u64);
        let mut batch_end = idx;
        while let Some(&(e_off, e_len, _)) = entries.get(batch_end) {
            let Some(e_end) = e_off.checked_add(u64::from(e_len)) else {
                break;
            };
            if e_off >= buf_start && e_end <= batch_end_off {
                batch_end += 1;
            } else {
                break;
            }
        }

        let batch = entries.get(idx..batch_end).unwrap_or_default();
        scan_buffered_batch(batch, &buf, buf_start, limits, index, &mut edges)?;
        idx = batch_end;
    }

    edges_to_csr(n, edges)
}

fn scan_buffered_batch(
    batch: &[(u64, u32, u32)],
    buf: &[u8],
    buf_start: u64,
    limits: &ScanLimits,
    index: &EntityIndex,
    edges: &mut Vec<(u32, u32)>,
) -> Result<(), StepError> {
    #[cfg(feature = "rayon")]
    {
        const CHUNK_ENTITIES: usize = 2048;
        let chunk_results: Vec<Result<Vec<(u32, u32)>, StepError>> = batch
            .par_chunks(CHUNK_ENTITIES)
            .map(|sub| {
                let mut local_refs = Vec::new();
                let mut chunk_edges = Vec::new();
                for &(e_off, e_len, src_slot) in sub {
                    scan_buffered_entity(
                        buf,
                        buf_start,
                        e_off,
                        e_len,
                        limits,
                        index,
                        &mut local_refs,
                    )?;
                    for &target in &local_refs {
                        chunk_edges.push((target, src_slot));
                    }
                }
                Ok(chunk_edges)
            })
            .collect();

        for res in chunk_results {
            let chunk_edges = res?;
            let next_len = edges.len().saturating_add(chunk_edges.len());
            check_u32_limit(next_len, "graph_edges")?;
            edges.extend(chunk_edges);
        }
        Ok(())
    }

    #[cfg(not(feature = "rayon"))]
    {
        let mut local_refs = Vec::new();
        for &(e_off, e_len, src_slot) in batch {
            scan_buffered_entity(buf, buf_start, e_off, e_len, limits, index, &mut local_refs)?;
            let next_len = edges.len().saturating_add(local_refs.len());
            check_u32_limit(next_len, "graph_edges")?;
            for &target in &local_refs {
                edges.push((target, src_slot));
            }
        }
        Ok(())
    }
}

fn scan_indexed_entity(
    bytes: &[u8],
    index: &EntityIndex,
    src_slot: usize,
    limits: &ScanLimits,
    local_refs: &mut Vec<u32>,
) -> Result<(), StepError> {
    let span = index.at(src_slot).ok_or(StepError::Syntax {
        offset: 0,
        detail: "entity slot out of range",
    })?;
    if span.len as usize > limits.max_entity_bytes {
        return Err(StepError::LimitExceeded {
            kind: "max_entity_bytes",
            actual: u64::from(span.len),
            limit: limits.max_entity_bytes as u64,
        });
    }
    let rec_start = usize::try_from(span.offset).map_err(|_| StepError::Truncated {
        offset: span.offset,
        context: "entity record slice",
    })?;
    let rec_end = rec_start
        .checked_add(span.len as usize)
        .ok_or(StepError::Truncated {
            offset: span.offset,
            context: "entity record slice",
        })?;
    let record = bytes.get(rec_start..rec_end).ok_or(StepError::Truncated {
        offset: span.offset,
        context: "entity record slice",
    })?;
    scan_entity_refs(record, span.offset, limits, index, local_refs)
}

fn scan_buffered_entity(
    buf: &[u8],
    buf_start: u64,
    e_off: u64,
    e_len: u32,
    limits: &ScanLimits,
    index: &EntityIndex,
    local_refs: &mut Vec<u32>,
) -> Result<(), StepError> {
    let rel_start = (e_off - buf_start) as usize;
    let rel_end = rel_start + e_len as usize;
    let record = buf.get(rel_start..rel_end).ok_or(StepError::Truncated {
        offset: e_off,
        context: "entity record read",
    })?;
    scan_entity_refs(record, e_off, limits, index, local_refs)
}

#[cfg(feature = "rayon")]
fn flatten_chunk_edges(
    chunk_results: Vec<Result<Vec<(u32, u32)>, StepError>>,
) -> Result<Vec<(u32, u32)>, StepError> {
    let mut chunks = Vec::with_capacity(chunk_results.len());
    let mut total = 0usize;
    for res in chunk_results {
        let chunk = res?;
        total = total
            .checked_add(chunk.len())
            .ok_or(StepError::LimitExceeded {
                kind: "graph_edges",
                actual: u64::MAX,
                limit: u64::from(u32::MAX),
            })?;
        check_u32_limit(total, "graph_edges")?;
        chunks.push(chunk);
    }
    let mut edges = Vec::with_capacity(total);
    for chunk in chunks {
        edges.extend(chunk);
    }
    Ok(edges)
}

fn edges_to_csr(n: usize, mut edges: Vec<(u32, u32)>) -> Result<InverseGraph, StepError> {
    check_u32_limit(edges.len(), "graph_edges")?;

    #[cfg(feature = "rayon")]
    edges.par_sort_unstable();
    #[cfg(not(feature = "rayon"))]
    edges.sort_unstable();

    edges.dedup();

    let mut row_ptr = vec![0_u32; n + 1];
    let mut col_idx = Vec::with_capacity(edges.len());
    for (target, src) in edges {
        if let Some(slot) = row_ptr.get_mut(target as usize + 1) {
            *slot += 1;
        }
        col_idx.push(src);
    }
    let mut acc = 0_u32;
    for slot in &mut row_ptr {
        acc += *slot;
        *slot = acc;
    }
    Ok(InverseGraph { row_ptr, col_idx })
}

fn scan_entity_refs(
    record: &[u8],
    record_offset: u64,
    limits: &ScanLimits,
    index: &EntityIndex,
    out_targets: &mut Vec<u32>,
) -> Result<(), StepError> {
    out_targets.clear();

    let mut pos = skip_ws_and_comments(record, 0)?;
    if record.get(pos) != Some(&b'#') {
        return Err(StepError::Syntax {
            offset: record_offset + pos as u64,
            detail: "expected '#' at start of entity record",
        });
    }
    pos += 1;
    let id_start = pos;
    while record.get(pos).is_some_and(u8::is_ascii_digit) {
        pos += 1;
    }
    if pos == id_start {
        return Err(StepError::Syntax {
            offset: record_offset + id_start as u64,
            detail: "expected entity id digits after '#'",
        });
    }
    pos = skip_ws_and_comments(record, pos)?;
    if record.get(pos) != Some(&b'=') {
        return Err(StepError::Syntax {
            offset: record_offset + pos as u64,
            detail: "expected '=' after entity identifier",
        });
    }
    pos += 1;

    while let Some(&b) = record.get(pos) {
        match b {
            b'\'' => {
                let open = pos;
                pos += 1;
                let inner_start = pos;
                loop {
                    match record.get(pos) {
                        Some(&b'\'') => {
                            if record.get(pos + 1) == Some(&b'\'') {
                                pos += 2;
                                check_max_string_bytes(pos - inner_start, limits.max_string_bytes)?;
                            } else {
                                check_max_string_bytes(pos - inner_start, limits.max_string_bytes)?;
                                pos += 1;
                                break;
                            }
                        }
                        Some(_) => {
                            pos += 1;
                            check_max_string_bytes(pos - inner_start, limits.max_string_bytes)?;
                        }
                        None => {
                            return Err(StepError::Truncated {
                                offset: record_offset + open as u64,
                                context: "STEP string literal",
                            });
                        }
                    }
                }
            }
            b'"' => {
                let open = pos;
                pos += 1;
                let inner_start = pos;
                loop {
                    match record.get(pos) {
                        Some(&b'"') => {
                            check_max_string_bytes(pos - inner_start, limits.max_string_bytes)?;
                            pos += 1;
                            break;
                        }
                        Some(_) => {
                            pos += 1;
                            check_max_string_bytes(pos - inner_start, limits.max_string_bytes)?;
                        }
                        None => {
                            return Err(StepError::Truncated {
                                offset: record_offset + open as u64,
                                context: "STEP binary literal",
                            });
                        }
                    }
                }
            }
            b'/' if record.get(pos + 1) == Some(&b'*') => {
                let comment_start = pos;
                pos += 2;
                let mut closed = false;
                while let Some(&c) = record.get(pos) {
                    if c == b'*' && record.get(pos + 1) == Some(&b'/') {
                        pos += 2;
                        closed = true;
                        break;
                    }
                    pos += 1;
                }
                if !closed {
                    return Err(StepError::Truncated {
                        offset: record_offset + comment_start as u64,
                        context: "STEP comment",
                    });
                }
            }
            b'#' => {
                let ref_start = pos;
                pos += 1;
                let digits_start = pos;
                while record.get(pos).is_some_and(u8::is_ascii_digit) {
                    pos += 1;
                }
                let digits = record.get(digits_start..pos).unwrap_or_default();
                if digits.is_empty() {
                    return Err(StepError::Syntax {
                        offset: record_offset + ref_start as u64,
                        detail: "expected digits after '#' in entity reference",
                    });
                }
                if record
                    .get(pos)
                    .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
                {
                    return Err(StepError::Syntax {
                        offset: record_offset + pos as u64,
                        detail: "unexpected identifier character after entity reference",
                    });
                }
                let target_id = parse_u64_ascii(digits, record_offset + ref_start as u64)?;
                if let Ok(target_slot) = index.ids().binary_search(&target_id) {
                    out_targets.push(target_slot as u32);
                }
            }
            _ => pos += 1,
        }
    }

    if out_targets.len() > 1 {
        out_targets.sort_unstable();
        out_targets.dedup();
    }
    Ok(())
}

#[inline]
fn check_u32_limit(val: usize, kind: &'static str) -> Result<(), StepError> {
    if u32::try_from(val).is_err() {
        return Err(StepError::LimitExceeded {
            kind,
            actual: val as u64,
            limit: u64::from(u32::MAX),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::index_bytes;

    fn wrap_step(data: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('m.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n\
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
    fn builds_mini_ifc_spatial_and_void_inverse_graph_with_reader_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        // Out-of-order IDs, comments/strings containing fake `#id`s, duplicate ref, dangling ref,
        // complex entity ref, and self-reference.
        let step = wrap_step(concat!(
            "#500 = IFCRELVOIDSELEMENT('v1', $, $, $, #200, #300);\n",
            "#100 = IFCBUILDINGSTOREY('storey', $, 'Level #200', $, $, $, $, $, .ELEMENT., 0.);\n",
            "#200 = IFCWALL('wall #100 /* #300 */', $, 'Wall ''#100''', #200, #9999);\n",
            "#300 = IFCOPENINGELEMENT('opening', $, $, /* #100 */ $, $, #200);\n",
            "#400 = IFCRELCONTAINEDINSPATIALSTRUCTURE('c1', $, $, $, (#200, #200, #300), #100);\n",
            "#600 = (IFCPRODUCT('p') IFCWALLSTANDARDCASE(#100));\n",
        ));

        let default_limits = ScanLimits::default();
        let index = index_bytes(&step, &default_limits)?;
        assert_eq!(index.ids(), &[100, 200, 300, 400, 500, 600]);

        let g_bytes = build_inverse_graph(&step, &index, &default_limits)?;
        assert_eq!(g_bytes.num_nodes(), 6);

        // Slot mapping: 0->#100, 1->#200, 2->#300, 3->#400, 4->#500, 5->#600.
        // Referrers of #100 (slot 0): #400 (slot 3), #600 (slot 5). (#200 only mentions #100 in strings!)
        assert_eq!(g_bytes.referrers_by_id(&index, 100), &[3, 5]);
        assert_eq!(g_bytes.referrers(0), &[3, 5]);

        // Referrers of #200 (slot 1): #200 self-ref (1), #300 (2), #400 deduped (3), #500 (4).
        assert_eq!(g_bytes.referrers_by_id(&index, 200), &[1, 2, 3, 4]);

        // Referrers of #300 (slot 2): #400 (3), #500 (4).
        assert_eq!(g_bytes.referrers_by_id(&index, 300), &[3, 4]);

        // Entities with no referrers and unknown / out-of-bounds queries.
        assert_eq!(g_bytes.referrers_by_id(&index, 400), &[] as &[u32]);
        assert_eq!(g_bytes.referrers_by_id(&index, 9999), &[] as &[u32]);
        assert_eq!(g_bytes.referrers(999), &[] as &[u32]);
        assert_eq!(g_bytes.num_edges(), 8);

        // Parity across tiny chunk sizes with build_inverse_graph_reader.
        for chunk_bytes in [17usize, 64usize, 4096usize] {
            let limits = ScanLimits {
                chunk_bytes,
                ..ScanLimits::default()
            };
            let g_b = build_inverse_graph(&step, &index, &limits)?;
            let mut cursor = Cursor::new(&step);
            let g_r = build_inverse_graph_reader(&mut cursor, &index, &limits)?;
            assert_eq!(g_b, g_bytes);
            assert_eq!(g_r, g_bytes);
        }

        Ok(())
    }

    #[test]
    fn handles_empty_graph_and_overflow_checks() -> Result<(), Box<dyn std::error::Error>> {
        let empty = InverseGraph::new_empty(0)?;
        assert_eq!(empty.num_nodes(), 0);
        assert_eq!(empty.num_edges(), 0);
        assert_eq!(empty.referrers(0), &[] as &[u32]);

        let step = wrap_step("");
        let idx = index_bytes(&step, &ScanLimits::default())?;
        let g1 = build_inverse_graph(&step, &idx, &ScanLimits::default())?;
        let g2 = build_inverse_graph_reader(&mut Cursor::new(&step), &idx, &ScanLimits::default())?;
        assert_eq!(g1, empty);
        assert_eq!(g2, empty);

        if let Ok(too_many) = usize::try_from(u64::from(u32::MAX) + 1) {
            assert!(matches!(
                InverseGraph::new_empty(too_many),
                Err(StepError::LimitExceeded {
                    kind: "graph_nodes",
                    ..
                })
            ));
        }

        Ok(())
    }
}
