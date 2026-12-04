use std::collections::HashMap;
use std::io::{ErrorKind, Read, Seek, SeekFrom};

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::header::{Header, parse_header_span};
use crate::lexer::{
    BlockMasks, ScanState, TokenKind, build_block_masks, build_tail_masks, check_max_string_bytes,
    check_scan_state_eof, find_last_record_boundary_with_state, match_exchange_marker,
    parse_u64_ascii, scan_record_end, skip_ws_and_comments,
};
use crate::value::{ParsedEntity, parse_entity, shift_offset};
use crate::{DuplicateIdPolicy, ScanLimits, StepError};

/// Sentinel entity type name stored in [`TypeTable`] for complex STEP entities such as
/// `#10=(A()B());`.
pub const COMPLEX_TYPE_NAME: &str = "<COMPLEX>";

/// Lightweight `Copy` view of one indexed STEP entity record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntitySpan {
    /// Numeric STEP entity identifier without `#`.
    pub id: u64,
    /// Interned entity type identifier in [`TypeTable`].
    pub type_id: u32,
    /// Byte length of the entity record from `#` through `;` inclusive.
    pub len: u32,
    /// Byte offset of `#` from the beginning of the stream.
    pub offset: u64,
}

/// Interner mapping uppercase STEP entity type names to dense `u32` identifiers.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TypeTable {
    names: Vec<String>,
    by_name: HashMap<String, u32>,
}

impl TypeTable {
    /// Creates an empty type table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Interns an entity type name, normalizing ASCII lowercase letters to uppercase.
    pub fn intern(&mut self, name: &str) -> Result<u32, StepError> {
        if !name.bytes().any(|b| b.is_ascii_lowercase()) {
            if let Some(&id) = self.by_name.get(name) {
                return Ok(id);
            }
            return self.insert_owned(name.to_owned());
        }
        let mut buf = [0_u8; 128];
        if let Some(upper) = uppercase_stack(name, &mut buf) {
            if let Some(&id) = self.by_name.get(upper) {
                return Ok(id);
            }
            return self.insert_owned(upper.to_owned());
        }
        let upper = name.to_ascii_uppercase();
        if let Some(&id) = self.by_name.get(&upper) {
            return Ok(id);
        }
        self.insert_owned(upper)
    }

    fn insert_owned(&mut self, upper: String) -> Result<u32, StepError> {
        let id = u32::try_from(self.names.len()).map_err(|_| StepError::LimitExceeded {
            kind: "type_table",
            actual: self.names.len() as u64,
            limit: u64::from(u32::MAX),
        })?;
        self.by_name.insert(upper.clone(), id);
        self.names.push(upper);
        Ok(id)
    }

    /// Resolves a `type_id` back to its uppercase STEP entity type name.
    #[must_use]
    pub fn resolve(&self, type_id: u32) -> Option<&str> {
        self.names.get(type_id as usize).map(String::as_str)
    }

    /// Looks up the `type_id` for a type name (case-insensitive for ASCII letters).
    #[must_use]
    pub fn id_of(&self, name: &str) -> Option<u32> {
        if let Some(&id) = self.by_name.get(name) {
            return Some(id);
        }
        if name.bytes().any(|b| b.is_ascii_lowercase()) {
            let mut buf = [0_u8; 128];
            if let Some(upper) = uppercase_stack(name, &mut buf) {
                return self.by_name.get(upper).copied();
            }
            let upper = name.to_ascii_uppercase();
            return self.by_name.get(&upper).copied();
        }
        None
    }

    /// Returns the number of distinct interned entity types.
    #[must_use]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Returns `true` if no entity types have been interned.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}

fn uppercase_stack<'a>(name: &str, buf: &'a mut [u8; 128]) -> Option<&'a str> {
    let dst = buf.get_mut(..name.len())?;
    dst.copy_from_slice(name.as_bytes());
    dst.make_ascii_uppercase();
    std::str::from_utf8(dst).ok()
}

/// Columnar Structure-of-Arrays index over all entity records in a STEP Part 21 stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityIndex {
    ids: Vec<u64>,
    offsets: Vec<u64>,
    lens: Vec<u32>,
    type_ids: Vec<u32>,
    /// Parsed `HEADER` section metadata.
    pub header: Header,
    /// Interned uppercase STEP entity type table.
    pub types: TypeTable,
}

impl EntityIndex {
    /// Looks up the entity span for `id` in `O(log N)` time via binary search.
    #[must_use]
    pub fn get(&self, id: u64) -> Option<EntitySpan> {
        let idx = self.ids.binary_search(&id).ok()?;
        self.at(idx)
    }

    /// Returns the entity span at dense sorted index `index`.
    #[must_use]
    pub fn at(&self, index: usize) -> Option<EntitySpan> {
        let &id = self.ids.get(index)?;
        let &type_id = self.type_ids.get(index)?;
        let &len = self.lens.get(index)?;
        let &offset = self.offsets.get(index)?;
        Some(EntitySpan {
            id,
            type_id,
            len,
            offset,
        })
    }

    /// Returns the sorted ascending entity ID column.
    #[must_use]
    pub fn ids(&self) -> &[u64] {
        &self.ids
    }

    /// Returns the byte offset column aligned with [`EntityIndex::ids`].
    #[must_use]
    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    /// Returns the byte length column aligned with [`EntityIndex::ids`].
    #[must_use]
    pub fn lens(&self) -> &[u32] {
        &self.lens
    }

    /// Returns the interned `type_id` column aligned with [`EntityIndex::ids`].
    #[must_use]
    pub fn type_ids(&self) -> &[u32] {
        &self.type_ids
    }

    /// Returns the number of indexed entities.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Returns `true` if no entities were indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Resolves an interned `type_id` to its uppercase STEP entity type name.
    #[must_use]
    pub fn type_name(&self, type_id: u32) -> Option<&str> {
        self.types.resolve(type_id)
    }

    /// Seeks and reads the raw record bytes for entity `id` into `out`.
    ///
    /// Returns `Ok(None)` if `id` is not present in the index. Reuses `out` capacity across calls.
    pub fn read_entity_bytes<'a, R: Read + Seek>(
        &self,
        reader: &mut R,
        id: u64,
        out: &'a mut Vec<u8>,
    ) -> Result<Option<&'a [u8]>, StepError> {
        let Some(span) = self.get(id) else {
            return Ok(None);
        };
        read_span_bytes(reader, span, out).map(Some)
    }

    /// Seeks, reads, and parses entity `id` into a [`ParsedEntity`], reusing `scratch`.
    ///
    /// Returns `Ok(None)` if `id` is not present in the index.
    pub fn read_entity<R: Read + Seek>(
        &self,
        reader: &mut R,
        id: u64,
        limits: &ScanLimits,
        scratch: &mut Vec<u8>,
    ) -> Result<Option<ParsedEntity>, StepError> {
        let Some(span) = self.get(id) else {
            return Ok(None);
        };
        if span.len as usize > limits.max_entity_bytes {
            return Err(StepError::LimitExceeded {
                kind: "max_entity_bytes",
                actual: u64::from(span.len),
                limit: limits.max_entity_bytes as u64,
            });
        }
        let raw = read_span_bytes(reader, span, scratch)?;
        parse_entity(raw, limits)
            .map(Some)
            .map_err(|err| shift_offset(err, span.offset))
    }
}

fn read_span_bytes<'a, R: Read + Seek>(
    reader: &mut R,
    span: EntitySpan,
    out: &'a mut Vec<u8>,
) -> Result<&'a [u8], StepError> {
    reader
        .seek(SeekFrom::Start(span.offset))
        .map_err(|source| StepError::Io {
            offset: span.offset,
            source,
        })?;
    out.clear();
    out.resize(span.len as usize, 0);
    if let Err(source) = reader.read_exact(out) {
        if source.kind() == ErrorKind::UnexpectedEof {
            return Err(StepError::Truncated {
                offset: span.offset,
                context: "entity record read",
            });
        }
        return Err(StepError::Io {
            offset: span.offset,
            source,
        });
    }
    Ok(out.as_slice())
}

/// Indexes an in-memory STEP Part 21 byte slice using parallel chunk scanning when `rayon` is enabled.
pub fn index_bytes(bytes: &[u8], limits: &ScanLimits) -> Result<EntityIndex, StepError> {
    limits.validate()?;
    let total_len = bytes.len() as u64;
    if total_len > limits.max_file_bytes {
        return Err(StepError::LimitExceeded {
            kind: "max_file_bytes",
            actual: total_len,
            limit: limits.max_file_bytes,
        });
    }

    let (header, after_header) = parse_header_span(bytes, limits)?;
    let tail = bytes.get(after_header..).unwrap_or_default();
    let chunk_step = limits.chunk_bytes.max(64);
    let mut tracker = SectionTracker::default();

    let seg_start = if tail.len() <= chunk_step {
        let (boundary, state) = find_last_record_boundary_with_state(tail, ScanState::Normal);
        if let Some(end) = boundary {
            let chunk = parse_segment(
                tail.get(..end).unwrap_or_default(),
                after_header as u64,
                limits,
            )?;
            let _ = tracker.merge(chunk, limits)?;
            end
        } else {
            check_scan_state_eof(state, bytes.len() as u64)?;
            0
        }
    } else {
        let windows: Vec<&[u8]> = tail.chunks(chunk_step).collect();
        #[cfg(feature = "rayon")]
        let spec: Vec<(Option<usize>, ScanState)> = windows
            .par_iter()
            .map(|w| find_last_record_boundary_with_state(w, ScanState::Normal))
            .collect();
        #[cfg(not(feature = "rayon"))]
        let spec: Vec<(Option<usize>, ScanState)> = Vec::new();

        let mut segments: Vec<(usize, usize)> = Vec::new();
        let mut cur_start = 0usize;
        let mut state = ScanState::Normal;
        let mut win_offset = 0usize;

        for (idx, window) in windows.iter().enumerate() {
            let (rel_boundary, next_state) =
                if let (Some(&entry), true) = (spec.get(idx), state == ScanState::Normal) {
                    entry
                } else {
                    find_last_record_boundary_with_state(window, state)
                };
            state = next_state;
            if let Some(rel) = rel_boundary {
                let abs_end = win_offset + rel;
                segments.push((cur_start, abs_end));
                cur_start = abs_end;
            }
            win_offset += window.len();
        }

        #[cfg(feature = "rayon")]
        let chunk_results: Vec<Result<SegmentChunk, StepError>> = segments
            .par_iter()
            .map(|&(s, e)| {
                let slice = tail.get(s..e).unwrap_or_default();
                parse_segment(slice, after_header as u64 + s as u64, limits)
            })
            .collect();
        #[cfg(not(feature = "rayon"))]
        let chunk_results = segments.iter().map(|&(s, e)| {
            let slice = tail.get(s..e).unwrap_or_default();
            parse_segment(slice, after_header as u64 + s as u64, limits)
        });

        for res in chunk_results {
            if tracker.merge(res?, limits)? {
                break;
            }
        }

        if !tracker.at_iso_end() {
            check_scan_state_eof(state, bytes.len() as u64)?;
        }
        cur_start
    };

    if !tracker.at_iso_end() {
        check_unterminated_tail(
            tail.get(seg_start..).unwrap_or_default(),
            after_header as u64 + seg_start as u64,
            limits,
        )?;
        tracker.finish(bytes.len() as u64)?;
    }

    tracker.finalize(header, limits.duplicate_id_policy)
}

/// Indexes a STEP Part 21 stream from a seekable reader using bounded chunked reads.
pub fn index_reader<R: Read + Seek>(
    reader: &mut R,
    limits: &ScanLimits,
) -> Result<EntityIndex, StepError> {
    limits.validate()?;
    let file_len = reader
        .seek(SeekFrom::End(0))
        .map_err(|source| StepError::Io { offset: 0, source })?;
    if file_len > limits.max_file_bytes {
        return Err(StepError::LimitExceeded {
            kind: "max_file_bytes",
            actual: file_len,
            limit: limits.max_file_bytes,
        });
    }
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|source| StepError::Io { offset: 0, source })?;

    let mut total_read = 0_u64;
    let mut read_buf = vec![0_u8; limits.chunk_bytes];
    let (mut buf, header, hdr_end) =
        read_and_parse_header(reader, &mut read_buf, &mut total_read, limits)?;
    buf.drain(..hdr_end.min(buf.len()));
    let mut base_offset = hdr_end as u64;
    let mut scanned = 0usize;
    let mut scan_state = ScanState::Normal;
    let mut tracker = SectionTracker::default();

    loop {
        if scanned < buf.len() {
            let unparsed = buf.get(scanned..).unwrap_or_default();
            let (rel_boundary, next_state) =
                find_last_record_boundary_with_state(unparsed, scan_state);
            let old_scanned = scanned;
            scanned = buf.len();
            scan_state = next_state;

            if let Some(rel) = rel_boundary {
                let complete_end = old_scanned + rel;
                let chunk = parse_segment(
                    buf.get(..complete_end).unwrap_or_default(),
                    base_offset,
                    limits,
                )?;
                if tracker.merge(chunk, limits)? {
                    break;
                }
                buf.drain(..complete_end);
                base_offset += complete_end as u64;
                scanned = buf.len();
            } else {
                check_runaway_buffer(&buf, limits)?;
            }
        }

        let n = read_chunk(reader, &mut read_buf, total_read)?;
        total_read = total_read.saturating_add(n as u64);
        if total_read > limits.max_file_bytes {
            return Err(StepError::LimitExceeded {
                kind: "max_file_bytes",
                actual: total_read,
                limit: limits.max_file_bytes,
            });
        }

        if n == 0 {
            check_scan_state_eof(scan_state, base_offset + buf.len() as u64)?;
            check_unterminated_tail(&buf, base_offset, limits)?;
            tracker.finish(base_offset + buf.len() as u64)?;
            break;
        }
        if let Some(bytes_read) = read_buf.get(..n) {
            buf.extend_from_slice(bytes_read);
        }
    }

    tracker.finalize(header, limits.duplicate_id_policy)
}

fn read_and_parse_header<R: Read>(
    reader: &mut R,
    read_buf: &mut [u8],
    total_read: &mut u64,
    limits: &ScanLimits,
) -> Result<(Vec<u8>, Header, usize), StepError> {
    let mut hdr_buf = Vec::new();
    let mut hdr_tracker = HeaderBoundaryTracker::default();
    let hard_cap = limits
        .max_header_bytes
        .saturating_add(limits.max_header_bytes)
        .saturating_add(128);

    loop {
        if hdr_tracker.advance(&hdr_buf)?.is_some() {
            break;
        }
        if hdr_buf.len() > hard_cap {
            break;
        }
        let n = read_chunk(reader, read_buf, *total_read)?;
        *total_read = total_read.saturating_add(n as u64);
        if *total_read > limits.max_file_bytes {
            return Err(StepError::LimitExceeded {
                kind: "max_file_bytes",
                actual: *total_read,
                limit: limits.max_file_bytes,
            });
        }
        if n == 0 {
            break;
        }
        if let Some(bytes_read) = read_buf.get(..n) {
            hdr_buf.extend_from_slice(bytes_read);
        }
    }

    let (header, hdr_end) = parse_header_span(&hdr_buf, limits)?;
    Ok((hdr_buf, header, hdr_end))
}

fn read_chunk<R: Read>(reader: &mut R, buf: &mut [u8], offset: u64) -> Result<usize, StepError> {
    loop {
        match reader.read(buf) {
            Ok(n) => return Ok(n),
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(source) => return Err(StepError::Io { offset, source }),
        }
    }
}

#[derive(Default)]
struct HeaderBoundaryTracker {
    scanned: usize,
    scan_state: ScanState,
    stmt_pos: usize,
    seen_iso: bool,
    seen_hdr: bool,
}

impl HeaderBoundaryTracker {
    fn advance(&mut self, buf: &[u8]) -> Result<Option<usize>, StepError> {
        if self.scanned >= buf.len() {
            return Ok(None);
        }
        let unparsed = buf.get(self.scanned..).unwrap_or_default();
        let (rel_b, next_state) = find_last_record_boundary_with_state(unparsed, self.scan_state);
        let old_scanned = self.scanned;
        self.scanned = buf.len();
        self.scan_state = next_state;

        let Some(rel) = rel_b else {
            return Ok(None);
        };
        let complete_end = old_scanned + rel;
        let complete = buf.get(..complete_end).unwrap_or_default();

        if self.stmt_pos == 0 && complete.starts_with(b"\xEF\xBB\xBF") {
            self.stmt_pos = 3;
        }

        while self.stmt_pos < complete_end {
            let tok_start = skip_ws_and_comments(complete, self.stmt_pos)?;
            if tok_start >= complete_end {
                self.stmt_pos = complete_end;
                break;
            }
            let Some(stmt_end) = scan_record_end(complete, tok_start)? else {
                break;
            };
            let tail = complete.get(tok_start..stmt_end).unwrap_or_default();
            if !self.seen_iso {
                let is_iso =
                    match_exchange_marker(tail).is_some_and(|(_, k)| k == TokenKind::IsoHeader);
                if is_iso {
                    self.seen_iso = true;
                } else {
                    return Ok(Some(stmt_end));
                }
            } else if !self.seen_hdr {
                if starts_with_keyword(tail, b"HEADER") {
                    self.seen_hdr = true;
                } else {
                    return Ok(Some(stmt_end));
                }
            } else if starts_with_keyword(tail, b"ENDSEC") {
                return Ok(Some(stmt_end));
            }
            self.stmt_pos = stmt_end;
        }
        Ok(None)
    }
}

fn starts_with_keyword(slice: &[u8], kw: &[u8]) -> bool {
    slice.starts_with(kw)
        && !slice
            .get(kw.len())
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
}

fn check_runaway_buffer(buf: &[u8], limits: &ScanLimits) -> Result<(), StepError> {
    let ws_end = buf.iter().take_while(|b| b.is_ascii_whitespace()).count();
    if buf.get(ws_end) == Some(&b'#') {
        let len = buf.len() - ws_end;
        if len > limits.max_entity_bytes {
            return Err(StepError::LimitExceeded {
                kind: "max_entity_bytes",
                actual: len as u64,
                limit: limits.max_entity_bytes as u64,
            });
        }
    }
    let hard_buf_cap = limits
        .max_entity_bytes
        .saturating_add(limits.max_header_bytes);
    if buf.len() > hard_buf_cap {
        return Err(StepError::LimitExceeded {
            kind: "max_entity_bytes",
            actual: buf.len() as u64,
            limit: limits.max_entity_bytes as u64,
        });
    }
    Ok(())
}

fn check_unterminated_tail(
    tail: &[u8],
    base_offset: u64,
    limits: &ScanLimits,
) -> Result<(), StepError> {
    let pos = skip_ws_and_comments(tail, 0)?;
    if pos < tail.len() {
        let rem_len = tail.len() - pos;
        if tail.get(pos) == Some(&b'#') && rem_len > limits.max_entity_bytes {
            return Err(StepError::LimitExceeded {
                kind: "max_entity_bytes",
                actual: rem_len as u64,
                limit: limits.max_entity_bytes as u64,
            });
        }
        return Err(StepError::Truncated {
            offset: base_offset + pos as u64,
            context: "STEP statement",
        });
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct RawEntity {
    id: u64,
    offset: u64,
    len: u32,
    type_id: u32,
}

enum MarkerKind {
    Data,
    EndSec,
    IsoEnd,
}

struct SectionMarker {
    entity_index: usize,
    kind: MarkerKind,
    offset: u64,
}

struct SegmentChunk {
    entities: Vec<RawEntity>,
    markers: Vec<SectionMarker>,
    types: TypeTable,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum SectionState {
    #[default]
    OutsideSection,
    InsideData,
    AtIsoEnd,
}

#[derive(Default)]
struct SectionTracker {
    state: SectionState,
    data_sections: usize,
    entities: Vec<RawEntity>,
    types: TypeTable,
}

impl SectionTracker {
    fn at_iso_end(&self) -> bool {
        self.state == SectionState::AtIsoEnd
    }

    fn merge(&mut self, chunk: SegmentChunk, limits: &ScanLimits) -> Result<bool, StepError> {
        let mut type_remap = Vec::with_capacity(chunk.types.len());
        for name in &chunk.types.names {
            type_remap.push(self.types.intern(name)?);
        }

        let mut cursor = 0usize;
        for marker in chunk.markers {
            let batch = chunk
                .entities
                .get(cursor..marker.entity_index)
                .unwrap_or_default();
            self.push_batch(batch, &type_remap, limits)?;
            cursor = marker.entity_index;

            match marker.kind {
                MarkerKind::Data => {
                    if self.state == SectionState::InsideData {
                        return Err(StepError::Syntax {
                            offset: marker.offset,
                            detail: "unexpected 'DATA' before closing 'ENDSEC'",
                        });
                    }
                    self.state = SectionState::InsideData;
                    self.data_sections += 1;
                }
                MarkerKind::EndSec => {
                    if self.state != SectionState::InsideData {
                        return Err(StepError::Syntax {
                            offset: marker.offset,
                            detail: "unexpected 'ENDSEC' outside DATA section",
                        });
                    }
                    self.state = SectionState::OutsideSection;
                }
                MarkerKind::IsoEnd => {
                    if self.state == SectionState::InsideData {
                        return Err(StepError::Syntax {
                            offset: marker.offset,
                            detail: "unexpected 'END-ISO-10303-21' inside open DATA section",
                        });
                    }
                    if self.data_sections == 0 {
                        return Err(StepError::MissingSection { section: "DATA" });
                    }
                    self.state = SectionState::AtIsoEnd;
                    return Ok(true);
                }
            }
        }

        let tail_batch = chunk.entities.get(cursor..).unwrap_or_default();
        self.push_batch(tail_batch, &type_remap, limits)?;
        Ok(false)
    }

    fn push_batch(
        &mut self,
        batch: &[RawEntity],
        type_remap: &[u32],
        limits: &ScanLimits,
    ) -> Result<(), StepError> {
        if batch.is_empty() {
            return Ok(());
        }
        if self.state != SectionState::InsideData
            && let Some(first) = batch.first()
        {
            return Err(StepError::Syntax {
                offset: first.offset,
                detail: "entity instance outside DATA section",
            });
        }
        let next_total = self.entities.len().saturating_add(batch.len());
        if next_total > limits.max_entities {
            return Err(StepError::LimitExceeded {
                kind: "max_entities",
                actual: next_total as u64,
                limit: limits.max_entities as u64,
            });
        }
        self.entities.reserve(batch.len());
        for &e in batch {
            let global_type =
                type_remap
                    .get(e.type_id as usize)
                    .copied()
                    .ok_or(StepError::Syntax {
                        offset: e.offset,
                        detail: "internal type mapping error",
                    })?;
            self.entities.push(RawEntity {
                id: e.id,
                offset: e.offset,
                len: e.len,
                type_id: global_type,
            });
        }
        Ok(())
    }

    fn finish(&self, eof_offset: u64) -> Result<(), StepError> {
        match self.state {
            SectionState::AtIsoEnd => Ok(()),
            SectionState::InsideData => Err(StepError::Truncated {
                offset: eof_offset,
                context: "DATA section",
            }),
            SectionState::OutsideSection => {
                if self.data_sections == 0 {
                    Err(StepError::MissingSection { section: "DATA" })
                } else {
                    Err(StepError::Truncated {
                        offset: eof_offset,
                        context: "END-ISO-10303-21",
                    })
                }
            }
        }
    }

    fn finalize(
        mut self,
        header: Header,
        policy: DuplicateIdPolicy,
    ) -> Result<EntityIndex, StepError> {
        if !self.entities.is_empty() {
            #[cfg(feature = "rayon")]
            self.entities.par_sort_unstable_by_key(|e| (e.id, e.offset));
            #[cfg(not(feature = "rayon"))]
            self.entities.sort_unstable_by_key(|e| (e.id, e.offset));
            match policy {
                DuplicateIdPolicy::Error => {
                    let mut first_dup: Option<(u64, u64, u64)> = None;
                    for pair in self.entities.windows(2) {
                        if let [a, b] = pair
                            && a.id == b.id
                        {
                            let earlier = match first_dup {
                                None => true,
                                Some((_, min_off, _)) => b.offset < min_off,
                            };
                            if earlier {
                                first_dup = Some((b.id, b.offset, a.offset));
                            }
                        }
                    }
                    if let Some((id, offset, first_offset)) = first_dup {
                        return Err(StepError::DuplicateEntityId {
                            id,
                            offset,
                            first_offset,
                        });
                    }
                }
                DuplicateIdPolicy::KeepFirst => {
                    self.entities.dedup_by_key(|e| e.id);
                }
                DuplicateIdPolicy::KeepLast => {
                    let mut write = 0usize;
                    let len = self.entities.len();
                    for read in 0..len {
                        let curr_id = self.entities.get(read).map(|e| e.id);
                        let next_id = self.entities.get(read + 1).map(|e| e.id);
                        if curr_id != next_id {
                            self.entities.swap(write, read);
                            write += 1;
                        }
                    }
                    self.entities.truncate(write);
                }
            }
        }

        let count = self.entities.len();
        let mut ids = Vec::with_capacity(count);
        let mut offsets = Vec::with_capacity(count);
        let mut lens = Vec::with_capacity(count);
        let mut type_ids = Vec::with_capacity(count);
        for e in self.entities {
            ids.push(e.id);
            offsets.push(e.offset);
            lens.push(e.len);
            type_ids.push(e.type_id);
        }

        Ok(EntityIndex {
            ids,
            offsets,
            lens,
            type_ids,
            header,
            types: self.types,
        })
    }
}

fn parse_segment(
    seg: &[u8],
    base_offset: u64,
    limits: &ScanLimits,
) -> Result<SegmentChunk, StepError> {
    let mut entities = Vec::new();
    let mut markers = Vec::new();
    let mut types = TypeTable::new();
    let mut pos = 0usize;

    while pos < seg.len() {
        pos = skip_ws_and_comments(seg, pos)?;
        let Some(&first) = seg.get(pos) else {
            break;
        };
        let stmt_abs = base_offset + pos as u64;

        if first == b'#' {
            let entity_start = pos;
            pos += 1;
            let digits_start = pos;
            while seg.get(pos).is_some_and(u8::is_ascii_digit) {
                pos += 1;
            }
            let digits = seg.get(digits_start..pos).unwrap_or_default();
            if digits.is_empty() {
                return Err(StepError::Syntax {
                    offset: stmt_abs,
                    detail: "expected digits after '#' in entity identifier",
                });
            }
            let id = parse_u64_ascii(digits, stmt_abs)?;

            pos = skip_ws_and_comments(seg, pos)?;
            if seg.get(pos) != Some(&b'=') {
                return Err(StepError::Syntax {
                    offset: base_offset + pos as u64,
                    detail: "expected '=' after entity identifier",
                });
            }
            pos = skip_ws_and_comments(seg, pos + 1)?;

            let (type_id, open_paren) =
                parse_entity_type_and_open_paren(seg, pos, base_offset, &mut types)?;

            let end_pos = scan_entity_body(seg, open_paren, base_offset, limits)?;
            let entity_len = end_pos - entity_start;
            let len_u32 = u32::try_from(entity_len).map_err(|_| StepError::LimitExceeded {
                kind: "max_entity_bytes",
                actual: entity_len as u64,
                limit: limits.max_entity_bytes as u64,
            })?;
            if entity_len > limits.max_entity_bytes {
                return Err(StepError::LimitExceeded {
                    kind: "max_entity_bytes",
                    actual: entity_len as u64,
                    limit: limits.max_entity_bytes as u64,
                });
            }

            entities.push(RawEntity {
                id,
                offset: base_offset + entity_start as u64,
                len: len_u32,
                type_id,
            });
            if entities.len() > limits.max_entities {
                return Err(StepError::LimitExceeded {
                    kind: "max_entities",
                    actual: entities.len() as u64,
                    limit: limits.max_entities as u64,
                });
            }
            pos = end_pos;
        } else if first == b';' {
            return Err(StepError::Syntax {
                offset: stmt_abs,
                detail: "unexpected empty ';' statement",
            });
        } else if let Some((marker_len, TokenKind::IsoEnd)) =
            seg.get(pos..).and_then(match_exchange_marker)
        {
            pos = skip_ws_and_comments(seg, pos + marker_len)?;
            if seg.get(pos) != Some(&b';') {
                return Err(StepError::Syntax {
                    offset: base_offset + pos as u64,
                    detail: "expected ';' after 'END-ISO-10303-21'",
                });
            }
            markers.push(SectionMarker {
                entity_index: entities.len(),
                kind: MarkerKind::IsoEnd,
                offset: stmt_abs,
            });
            break;
        } else if first.is_ascii_alphabetic() || first == b'_' {
            let kw_start = pos;
            pos += 1;
            while seg
                .get(pos)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
            {
                pos += 1;
            }
            let kw = seg.get(kw_start..pos).unwrap_or_default();
            if kw == b"ENDSEC" {
                pos = skip_ws_and_comments(seg, pos)?;
                if seg.get(pos) != Some(&b';') {
                    return Err(StepError::Syntax {
                        offset: base_offset + pos as u64,
                        detail: "expected ';' after 'ENDSEC'",
                    });
                }
                pos += 1;
                markers.push(SectionMarker {
                    entity_index: entities.len(),
                    kind: MarkerKind::EndSec,
                    offset: stmt_abs,
                });
            } else if kw == b"DATA" {
                pos = skip_ws_and_comments(seg, pos)?;
                match seg.get(pos) {
                    Some(&b';') => pos += 1,
                    Some(&b'(') => {
                        pos = scan_entity_body(seg, pos, base_offset, limits)?;
                    }
                    _ => {
                        return Err(StepError::Syntax {
                            offset: base_offset + pos as u64,
                            detail: "expected ';' or '(' after 'DATA'",
                        });
                    }
                }
                markers.push(SectionMarker {
                    entity_index: entities.len(),
                    kind: MarkerKind::Data,
                    offset: stmt_abs,
                });
            } else {
                return Err(StepError::Syntax {
                    offset: stmt_abs,
                    detail: "unexpected keyword outside entity instance",
                });
            }
        } else {
            return Err(StepError::Syntax {
                offset: stmt_abs,
                detail: "unexpected byte in STEP data stream",
            });
        }
    }

    Ok(SegmentChunk {
        entities,
        markers,
        types,
    })
}

fn parse_entity_type_and_open_paren(
    seg: &[u8],
    pos: usize,
    base_offset: u64,
    types: &mut TypeTable,
) -> Result<(u32, usize), StepError> {
    match seg.get(pos) {
        Some(&b'(') => {
            let inner = skip_ws_and_comments(seg, pos + 1)?;
            match seg.get(inner) {
                Some(&b')') => Err(StepError::Syntax {
                    offset: base_offset + pos as u64,
                    detail: "empty complex entity '()'",
                }),
                Some(&b) if b.is_ascii_alphabetic() || b == b'_' || b == b'!' => {
                    Ok((types.intern(COMPLEX_TYPE_NAME)?, pos))
                }
                _ => Err(StepError::Syntax {
                    offset: base_offset + inner as u64,
                    detail: "expected entity type identifier inside complex entity",
                }),
            }
        }
        Some(&b) if b.is_ascii_alphabetic() || b == b'_' || b == b'!' => {
            let kw_start = pos;
            let mut end = if b == b'!' {
                let Some(&next) = seg.get(pos + 1) else {
                    return Err(StepError::Syntax {
                        offset: base_offset + kw_start as u64,
                        detail: "expected identifier after '!'",
                    });
                };
                if !next.is_ascii_alphabetic() && next != b'_' {
                    return Err(StepError::Syntax {
                        offset: base_offset + kw_start as u64,
                        detail: "expected identifier after '!'",
                    });
                }
                pos + 2
            } else {
                pos + 1
            };
            while seg
                .get(end)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
            {
                end += 1;
            }
            let name_bytes = seg.get(kw_start..end).unwrap_or_default();
            let name = std::str::from_utf8(name_bytes).map_err(|_| StepError::Syntax {
                offset: base_offset + kw_start as u64,
                detail: "invalid UTF-8 in entity type name",
            })?;
            let tid = types.intern(name)?;
            let open_paren = skip_ws_and_comments(seg, end)?;
            if seg.get(open_paren) != Some(&b'(') {
                return Err(StepError::Syntax {
                    offset: base_offset + open_paren as u64,
                    detail: "expected '(' after entity type name",
                });
            }
            Ok((tid, open_paren))
        }
        _ => Err(StepError::Syntax {
            offset: base_offset + pos as u64,
            detail: "expected entity type name or '(' after '='",
        }),
    }
}

struct EntityBodyScanner<'a> {
    bytes: &'a [u8],
    base_offset: u64,
    limits: &'a ScanLimits,
    state: ScanState,
    depth: usize,
    str_open: Option<usize>,
}

impl<'a> EntityBodyScanner<'a> {
    fn step_block(
        &mut self,
        m: &BlockMasks,
        valid_len: usize,
        block_start: usize,
    ) -> Result<Option<usize>, StepError> {
        let mut pos = 0usize;
        while pos < valid_len {
            let active = (!0_u64) << pos;
            match self.state {
                ScanState::NormalPendingSlash => {
                    if (m.stars & 1) != 0 {
                        self.state = ScanState::InComment;
                        pos = 1;
                    } else {
                        self.state = ScanState::Normal;
                    }
                }
                ScanState::InStringPendingQuote => {
                    if (m.quotes & 1) != 0 {
                        self.state = ScanState::InString;
                        pos = 1;
                    } else {
                        let open = self.str_open.take().unwrap_or(block_start);
                        self.check_string_limit(open, block_start.saturating_sub(1))?;
                        self.state = ScanState::Normal;
                    }
                }
                ScanState::InCommentPendingStar => {
                    if (m.slashes & 1) != 0 {
                        self.state = ScanState::Normal;
                        pos = 1;
                    } else {
                        self.state = ScanState::InComment;
                    }
                }
                ScanState::Normal => {
                    let interest =
                        (m.quotes | m.semis | m.slashes | m.lparens | m.rparens) & active;
                    if interest == 0 {
                        break;
                    }
                    let idx = interest.trailing_zeros() as usize;
                    if idx >= valid_len {
                        break;
                    }
                    let bit = 1_u64 << idx;
                    if (m.lparens & bit) != 0 {
                        self.depth += 1;
                        if self.depth > self.limits.max_nesting_depth {
                            return Err(StepError::LimitExceeded {
                                kind: "max_nesting_depth",
                                actual: self.depth as u64,
                                limit: self.limits.max_nesting_depth as u64,
                            });
                        }
                        pos = idx + 1;
                    } else if (m.rparens & bit) != 0 {
                        self.depth -= 1;
                        if self.depth == 0 {
                            let close_abs = block_start + idx;
                            let after_ws = skip_ws_and_comments(self.bytes, close_abs + 1)?;
                            match self.bytes.get(after_ws) {
                                Some(&b';') => return Ok(Some(after_ws + 1)),
                                Some(_) => {
                                    return Err(StepError::Syntax {
                                        offset: self.base_offset + after_ws as u64,
                                        detail: "expected ';' after entity argument list",
                                    });
                                }
                                None => {
                                    return Err(StepError::Truncated {
                                        offset: self.base_offset + after_ws as u64,
                                        context: "expected ';' after entity argument list",
                                    });
                                }
                            }
                        }
                        pos = idx + 1;
                    } else if (m.semis & bit) != 0 {
                        return Err(StepError::Syntax {
                            offset: self.base_offset + (block_start + idx) as u64,
                            detail: "unexpected ';' inside unclosed '('",
                        });
                    } else if (m.quotes & bit) != 0 {
                        self.str_open = Some(block_start + idx);
                        self.state = ScanState::InString;
                        pos = idx + 1;
                    } else if idx + 1 < valid_len {
                        if (m.stars & (1_u64 << (idx + 1))) != 0 {
                            self.state = ScanState::InComment;
                            pos = idx + 2;
                        } else {
                            pos = idx + 1;
                        }
                    } else {
                        self.state = ScanState::NormalPendingSlash;
                        pos = valid_len;
                    }
                }
                ScanState::InString => {
                    let interest = m.quotes & active;
                    if interest == 0 {
                        self.check_running_string_limit(block_start + valid_len)?;
                        break;
                    }
                    let idx = interest.trailing_zeros() as usize;
                    if idx >= valid_len {
                        self.check_running_string_limit(block_start + valid_len)?;
                        break;
                    }
                    if idx + 1 < valid_len {
                        if (m.quotes & (1_u64 << (idx + 1))) != 0 {
                            self.check_running_string_limit(block_start + idx + 2)?;
                            pos = idx + 2;
                        } else {
                            let open = self.str_open.take().unwrap_or(block_start + idx);
                            self.check_string_limit(open, block_start + idx)?;
                            self.state = ScanState::Normal;
                            pos = idx + 1;
                        }
                    } else {
                        if let Some(open) = self.str_open {
                            self.check_string_limit(open, block_start + idx)?;
                        }
                        self.state = ScanState::InStringPendingQuote;
                        pos = valid_len;
                    }
                }
                ScanState::InComment => {
                    let interest = m.stars & active;
                    if interest == 0 {
                        break;
                    }
                    let idx = interest.trailing_zeros() as usize;
                    if idx >= valid_len {
                        break;
                    }
                    if idx + 1 < valid_len {
                        if (m.slashes & (1_u64 << (idx + 1))) != 0 {
                            self.state = ScanState::Normal;
                            pos = idx + 2;
                        } else {
                            pos = idx + 1;
                        }
                    } else {
                        self.state = ScanState::InCommentPendingStar;
                        pos = valid_len;
                    }
                }
            }
        }
        Ok(None)
    }

    fn check_running_string_limit(&self, cursor: usize) -> Result<(), StepError> {
        if let Some(open) = self.str_open {
            self.check_string_limit(open, cursor)?;
        }
        Ok(())
    }

    fn check_string_limit(&self, open: usize, close: usize) -> Result<(), StepError> {
        let span_len = close.saturating_sub(open + 1);
        check_max_string_bytes(span_len, self.limits.max_string_bytes)
    }
}

fn scan_entity_body(
    bytes: &[u8],
    open_paren_pos: usize,
    base_offset: u64,
    limits: &ScanLimits,
) -> Result<usize, StepError> {
    if limits.max_nesting_depth == 0 {
        return Err(StepError::LimitExceeded {
            kind: "max_nesting_depth",
            actual: 1,
            limit: 0,
        });
    }

    let start = open_paren_pos + 1;
    let body = bytes.get(start..).unwrap_or_default();
    let mut scanner = EntityBodyScanner {
        bytes,
        base_offset,
        limits,
        state: ScanState::Normal,
        depth: 1,
        str_open: None,
    };

    let mut block_start = start;
    let (blocks, tail) = body.as_chunks::<64>();
    for arr in blocks {
        let m = build_block_masks(arr, true);
        if let Some(end_pos) = scanner.step_block(&m, 64, block_start)? {
            return Ok(end_pos);
        }
        block_start += 64;
    }

    if !tail.is_empty() {
        let m = build_tail_masks(tail, true);
        if let Some(end_pos) = scanner.step_block(&m, tail.len(), block_start)? {
            return Ok(end_pos);
        }
    }

    check_scan_state_eof(scanner.state, base_offset + open_paren_pos as u64)?;
    Err(StepError::Truncated {
        offset: base_offset + bytes.len() as u64,
        context: "unclosed '(' in entity record",
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn wrap_step(data_sections: &str) -> Vec<u8> {
        format!(
            "ISO-10303-21;\n\
             HEADER;\n\
             FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n\
             FILE_NAME('test.ifc','2026-01-01T00:00:00',('Author'),('Org'),'P','O','A');\n\
             FILE_SCHEMA(('IFC4X3_ADD2'));\n\
             ENDSEC;\n\
             {data_sections}\
             END-ISO-10303-21;\n"
        )
        .into_bytes()
    }

    #[test]
    fn indexes_out_of_order_complex_and_multi_data_sections()
    -> Result<(), Box<dyn std::error::Error>> {
        let step = wrap_step(concat!(
            "DATA('SEC_1;EXTRA', ('IFC4X3_ADD2'));\n",
            "#500 = IfcWall('a''b', '/*not comment*/');\n",
            "#10 = (\n",
            "  GEOMETRIC_REPRESENTATION_CONTEXT(3)\n",
            "  GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#500))\n",
            ");\n",
            "ENDSEC;\n",
            "DATA;\n",
            "/* 'not string'; */\n",
            "#42 = IFCSLAB((1., 2.5E-2, .TRUE., $, *));\n",
            "ENDSEC;\n",
        ));

        let idx = index_bytes(&step, &ScanLimits::default())?;
        assert_eq!(idx.len(), 3);
        assert!(!idx.is_empty());
        assert_eq!(idx.ids(), &[10, 42, 500]);
        assert_eq!(
            idx.header.file_schema.schema_identifiers,
            vec!["IFC4X3_ADD2"]
        );

        let s10 = idx.get(10).ok_or("missing #10")?;
        assert_eq!(idx.type_name(s10.type_id), Some(COMPLEX_TYPE_NAME));
        assert_eq!(idx.at(0), Some(s10));

        let s42 = idx.get(42).ok_or("missing #42")?;
        assert_eq!(idx.type_name(s42.type_id), Some("IFCSLAB"));

        let s500 = idx.get(500).ok_or("missing #500")?;
        assert_eq!(idx.type_name(s500.type_id), Some("IFCWALL"));
        assert_eq!(idx.types.id_of("IfcWall"), Some(s500.type_id));
        assert_eq!(idx.types.len(), 3);
        assert!(!idx.types.is_empty());
        assert_eq!(idx.get(999), None);

        // Verify read_entity_bytes with reused buffer.
        let mut cursor = Cursor::new(&step);
        let mut scratch = vec![1_u8, 2, 3];
        let raw_10 = idx
            .read_entity_bytes(&mut cursor, 10, &mut scratch)?
            .ok_or("missing #10 bytes")?;
        assert!(raw_10.starts_with(b"#10 = ("));
        assert!(raw_10.ends_with(b");"));

        let raw_500 = idx
            .read_entity_bytes(&mut cursor, 500, &mut scratch)?
            .ok_or("missing #500 bytes")?;
        assert_eq!(raw_500, b"#500 = IfcWall('a''b', '/*not comment*/');");
        assert_eq!(idx.read_entity_bytes(&mut cursor, 999, &mut scratch)?, None);

        Ok(())
    }

    #[test]
    fn bytes_and_reader_parity_with_tiny_chunk_64_and_17() -> Result<(), Box<dyn std::error::Error>>
    {
        // Crosses multiple 64-byte and 17-byte boundaries mid-string, mid-comment, mid-number.
        let long_a = "x".repeat(67);
        let long_b = "y".repeat(71);
        let body = format!(
            "DATA('S1;1', ('IFC4X3_ADD2'));\n\
             #100 = IFCPROJECT('{long_a}''{long_b}', \
             /* multiline\n'not string';\ncomment */ 12345.6789E-12);\n\
             #5 = IFCWALL('/*not comment*/', (1.0, 2.0, (3.0, 'a''b''c')));\n\
             ENDSEC;\n\
             DATA;\n\
             #20 = (A(1) B('hello;;world') C(.T.));\n\
             #1 = IFCDOOR($, *, .NOTDEFINED.);\n\
             ENDSEC;\n"
        );
        let step = wrap_step(&body);

        let default_idx = index_bytes(&step, &ScanLimits::default())?;
        for chunk_bytes in [64usize, 17usize] {
            let limits = ScanLimits {
                chunk_bytes,
                ..ScanLimits::default()
            };
            let idx_b = index_bytes(&step, &limits)?;
            let mut cursor = Cursor::new(&step);
            let idx_r = index_reader(&mut cursor, &limits)?;

            assert_eq!(idx_b, default_idx);
            assert_eq!(idx_r, idx_b);
            assert_eq!(idx_r.ids(), idx_b.ids());
            assert_eq!(idx_r.offsets(), idx_b.offsets());
            assert_eq!(idx_r.lens(), idx_b.lens());
            assert_eq!(idx_r.type_ids(), idx_b.type_ids());
        }
        Ok(())
    }

    #[test]
    fn enforces_duplicate_id_policies() -> Result<(), Box<dyn std::error::Error>> {
        let step = wrap_step(concat!(
            "DATA;\n",
            "#30 = IFCWALL('first30');\n",
            "#10 = IFCWALL('first10');\n",
            "#10 = IFCDOOR('second10');\n",
            "ENDSEC;\n",
            "DATA;\n",
            "#10 = IFCSLAB('third10');\n",
            "ENDSEC;\n",
        ));

        // Error policy reports exact first duplicate in stream order.
        let err = index_bytes(&step, &ScanLimits::default())
            .err()
            .ok_or("expected DuplicateEntityId")?;
        let first_10_off = step
            .windows(4)
            .position(|w| w == b"#10 ")
            .ok_or("missing #10")? as u64;
        let second_10_off = step[first_10_off as usize + 1..]
            .windows(4)
            .position(|w| w == b"#10 ")
            .ok_or("missing second #10")? as u64
            + first_10_off
            + 1;
        assert!(matches!(
            err,
            StepError::DuplicateEntityId {
                id: 10,
                offset,
                first_offset,
            } if offset == second_10_off && first_offset == first_10_off
        ));
        let err_r = index_reader(&mut Cursor::new(&step), &ScanLimits::default())
            .err()
            .ok_or("expected DuplicateEntityId from reader")?;
        assert!(matches!(
            err_r,
            StepError::DuplicateEntityId {
                id: 10,
                offset,
                first_offset,
            } if offset == second_10_off && first_offset == first_10_off
        ));

        // KeepFirst retains `#10 = IFCWALL('first10');`.
        let first_limits = ScanLimits {
            duplicate_id_policy: DuplicateIdPolicy::KeepFirst,
            chunk_bytes: 64,
            ..ScanLimits::default()
        };
        let idx_first = index_bytes(&step, &first_limits)?;
        let mut cursor = Cursor::new(&step);
        let idx_first_r = index_reader(&mut cursor, &first_limits)?;
        assert_eq!(idx_first, idx_first_r);
        let mut scratch = Vec::new();
        assert_eq!(
            idx_first.read_entity_bytes(&mut cursor, 10, &mut scratch)?,
            Some(b"#10 = IFCWALL('first10');".as_slice())
        );

        // KeepLast retains `#10 = IFCSLAB('third10');`.
        let last_limits = ScanLimits {
            duplicate_id_policy: DuplicateIdPolicy::KeepLast,
            chunk_bytes: 64,
            ..ScanLimits::default()
        };
        let idx_last = index_bytes(&step, &last_limits)?;
        let idx_last_r = index_reader(&mut Cursor::new(&step), &last_limits)?;
        assert_eq!(idx_last, idx_last_r);
        assert_eq!(
            idx_last.read_entity_bytes(&mut cursor, 10, &mut scratch)?,
            Some(b"#10 = IFCSLAB('third10');".as_slice())
        );

        // Empty DATA section is valid; missing DATA section fails.
        let empty_data = wrap_step("DATA;\nENDSEC;\n");
        let idx_empty = index_bytes(&empty_data, &ScanLimits::default())?;
        assert!(idx_empty.is_empty());
        assert_eq!(idx_empty.len(), 0);
        assert!(idx_empty.types.is_empty());

        let no_data = wrap_step("");
        assert!(matches!(
            index_bytes(&no_data, &ScanLimits::default()),
            Err(StepError::MissingSection { section: "DATA" })
        ));
        Ok(())
    }

    #[test]
    fn enforces_scan_limits_and_truncation_checks() -> Result<(), Box<dyn std::error::Error>> {
        let step = wrap_step(concat!(
            "DATA;\n",
            "#1 = IFCWALL('abcdef', (((1))));\n",
            "#2 = IFCDOOR('z');\n",
            "ENDSEC;\n",
        ));

        // max_file_bytes
        let lim_file = ScanLimits {
            max_file_bytes: 20,
            ..ScanLimits::default()
        };
        assert!(matches!(
            index_bytes(&step, &lim_file),
            Err(StepError::LimitExceeded {
                kind: "max_file_bytes",
                ..
            })
        ));
        assert!(matches!(
            index_reader(&mut Cursor::new(&step), &lim_file),
            Err(StepError::LimitExceeded {
                kind: "max_file_bytes",
                ..
            })
        ));

        // max_entities
        let lim_ent = ScanLimits {
            max_entities: 1,
            chunk_bytes: 64,
            ..ScanLimits::default()
        };
        assert!(matches!(
            index_bytes(&step, &lim_ent),
            Err(StepError::LimitExceeded {
                kind: "max_entities",
                ..
            })
        ));
        assert!(matches!(
            index_reader(&mut Cursor::new(&step), &lim_ent),
            Err(StepError::LimitExceeded {
                kind: "max_entities",
                ..
            })
        ));

        // max_entity_bytes
        let lim_ent_bytes = ScanLimits {
            max_entity_bytes: 20,
            chunk_bytes: 64,
            ..ScanLimits::default()
        };
        assert!(matches!(
            index_bytes(&step, &lim_ent_bytes),
            Err(StepError::LimitExceeded {
                kind: "max_entity_bytes",
                ..
            })
        ));
        assert!(matches!(
            index_reader(&mut Cursor::new(&step), &lim_ent_bytes),
            Err(StepError::LimitExceeded {
                kind: "max_entity_bytes",
                ..
            })
        ));

        // max_string_bytes
        let lim_str = ScanLimits {
            max_string_bytes: 4,
            chunk_bytes: 64,
            ..ScanLimits::default()
        };
        assert!(matches!(
            index_bytes(&step, &lim_str),
            Err(StepError::LimitExceeded {
                kind: "max_string_bytes",
                ..
            })
        ));
        assert!(matches!(
            index_reader(&mut Cursor::new(&step), &lim_str),
            Err(StepError::LimitExceeded {
                kind: "max_string_bytes",
                ..
            })
        ));

        // max_nesting_depth
        let lim_depth = ScanLimits {
            max_nesting_depth: 3,
            chunk_bytes: 64,
            ..ScanLimits::default()
        };
        assert!(matches!(
            index_bytes(&step, &lim_depth),
            Err(StepError::LimitExceeded {
                kind: "max_nesting_depth",
                actual: 4,
                limit: 3,
            })
        ));
        assert!(matches!(
            index_reader(&mut Cursor::new(&step), &lim_depth),
            Err(StepError::LimitExceeded {
                kind: "max_nesting_depth",
                actual: 4,
                limit: 3,
            })
        ));

        // Truncated streams (missing END-ISO-10303-21, missing ENDSEC, truncated read).
        let no_iso_end = concat!(
            "ISO-10303-21;\nHEADER;\n",
            "FILE_DESCRIPTION(('d'),'2;1');\n",
            "FILE_NAME('n','t',(),(),'p','o','a');\n",
            "FILE_SCHEMA(('IFC4'));\nENDSEC;\n",
            "DATA;\n#1=IFCWALL();\nENDSEC;\n",
        )
        .as_bytes();
        assert!(matches!(
            index_bytes(no_iso_end, &ScanLimits::default()),
            Err(StepError::Truncated { .. })
        ));
        assert!(matches!(
            index_reader(&mut Cursor::new(no_iso_end), &ScanLimits::default()),
            Err(StepError::Truncated { .. })
        ));

        let no_data_endsec = concat!(
            "ISO-10303-21;\nHEADER;\n",
            "FILE_DESCRIPTION(('d'),'2;1');\n",
            "FILE_NAME('n','t',(),(),'p','o','a');\n",
            "FILE_SCHEMA(('IFC4'));\nENDSEC;\n",
            "DATA;\n#1=IFCWALL();\n",
        )
        .as_bytes();
        assert!(matches!(
            index_bytes(no_data_endsec, &ScanLimits::default()),
            Err(StepError::Truncated { .. })
        ));

        // External truncation during read_entity_bytes.
        let full_idx = index_bytes(&step, &ScanLimits::default())?;
        let truncated_slice = &step[..step.len() - 30];
        let mut short_reader = Cursor::new(truncated_slice);
        let mut out = Vec::new();
        assert!(matches!(
            full_idx.read_entity_bytes(&mut short_reader, 2, &mut out),
            Err(StepError::Truncated { .. })
        ));

        // Invalid complex and split entities rejected cleanly.
        let bad_empty_complex = wrap_step("DATA;\n#1=();\nENDSEC;\n");
        assert!(matches!(
            index_bytes(&bad_empty_complex, &ScanLimits::default()),
            Err(StepError::Syntax { .. })
        ));
        let bad_split_complex = wrap_step("DATA;\n#1=(A())(B());\nENDSEC;\n");
        assert!(matches!(
            index_bytes(&bad_split_complex, &ScanLimits::default()),
            Err(StepError::Syntax { .. })
        ));

        Ok(())
    }
}
