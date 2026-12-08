use crate::index::{EntityIndex, EntitySpan};
use crate::lexer::{check_max_string_bytes, parse_u64_ascii, skip_ws_and_comments};
use crate::value::shift_offset;
use crate::{ScanLimits, StepError, index_bytes};

/// Zero-copy borrowed raw slice of a single top-level STEP entity argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawArg<'a> {
    raw: &'a [u8],
}

impl<'a> RawArg<'a> {
    /// Wraps a trimmed borrowed STEP argument byte slice.
    #[must_use]
    pub const fn new(raw: &'a [u8]) -> Self {
        Self { raw }
    }

    /// Returns the raw borrowed STEP bytes for this argument.
    #[must_use]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.raw
    }

    /// Returns `true` when this argument is the omitted optional attribute marker `$`.
    #[must_use]
    pub fn is_null(&self) -> bool {
        self.raw == b"$"
    }

    /// Returns `true` when this argument is the derived attribute marker `*`.
    #[must_use]
    pub fn is_derived(&self) -> bool {
        self.raw == b"*"
    }

    /// Parses a STEP entity reference `#id` without `#`.
    #[must_use]
    pub fn as_entity_ref(&self) -> Option<u64> {
        let digits = self.raw.strip_prefix(b"#")?;
        parse_u64_ascii(digits, 0).ok()
    }

    /// Returns the borrowed UTF-8 contents of a single-quoted STEP string `'...'` when no
    /// `''` unescaping or `\...\` directive decoding is needed.
    #[must_use]
    pub fn as_str(&self) -> Option<&'a str> {
        if self.raw.len() < 2 || !self.raw.starts_with(b"'") || !self.raw.ends_with(b"'") {
            return None;
        }
        let inner = self.raw.get(1..self.raw.len() - 1)?;
        if inner.contains(&b'\'') || inner.contains(&b'\\') {
            return None;
        }
        std::str::from_utf8(inner).ok()
    }

    /// Returns the borrowed inner identifier of a STEP enumeration literal `.NAME.` without dots.
    #[must_use]
    pub fn as_enum(&self) -> Option<&'a str> {
        if self.raw.len() < 3 || !self.raw.starts_with(b".") || !self.raw.ends_with(b".") {
            return None;
        }
        let inner = self.raw.get(1..self.raw.len() - 1)?;
        let (&first, rest) = inner.split_first()?;
        if !(first.is_ascii_alphabetic() || first == b'_') {
            return None;
        }
        if !rest.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'_') {
            return None;
        }
        std::str::from_utf8(inner).ok()
    }

    /// Parses a finite STEP real or integer literal as `f64`.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        if !is_ascii_number_literal(self.raw) {
            return None;
        }
        let s = std::str::from_utf8(self.raw).ok()?;
        let val = s.parse::<f64>().ok()?;
        val.is_finite().then_some(val)
    }

    /// Parses a signed STEP integer literal as `i64`.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        if !is_ascii_integer_literal(self.raw) {
            return None;
        }
        let s = std::str::from_utf8(self.raw).ok()?;
        s.parse::<i64>().ok()
    }
}

/// Zero-copy borrowed simple STEP Part 21 entity record `#id = TYPE(arg0, ...);`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BorrowedRecord<'a> {
    /// Numeric STEP entity identifier without `#`.
    pub id: u64,
    /// Borrowed STEP entity type name slice as written in the input stream.
    pub type_name: &'a str,
    /// Borrowed top-level positional argument slices.
    pub args: Vec<RawArg<'a>>,
}

/// Zero-copy in-memory STEP Part 21 index with an `O(N)` type-grouped CSR over entity slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepByteIndex<'a> {
    bytes: &'a [u8],
    index: EntityIndex,
    type_row_ptr: Vec<usize>,
    type_col_idx: Vec<u32>,
    limits: ScanLimits,
}

impl<'a> StepByteIndex<'a> {
    /// Indexes `bytes` using [`ScanLimits::default`] and builds an `O(N)` type-grouped CSR.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, StepError> {
        Self::from_bytes_with_limits(bytes, &ScanLimits::default())
    }

    /// Indexes `bytes` with explicit `limits` and builds an `O(N)` type-grouped CSR.
    pub fn from_bytes_with_limits(bytes: &'a [u8], limits: &ScanLimits) -> Result<Self, StepError> {
        let index = index_bytes(bytes, limits)?;
        Self::from_parts_with_limits(bytes, index, limits)
    }

    /// Wraps `bytes` and an existing `EntityIndex`, building the `O(N)` type-grouped CSR.
    pub fn from_parts(bytes: &'a [u8], index: EntityIndex) -> Result<Self, StepError> {
        Self::from_parts_with_limits(bytes, index, &ScanLimits::default())
    }

    /// Wraps `bytes` and an existing `EntityIndex` with explicit `limits` for borrowed parsing.
    pub fn from_parts_with_limits(
        bytes: &'a [u8],
        index: EntityIndex,
        limits: &ScanLimits,
    ) -> Result<Self, StepError> {
        limits.validate()?;
        let (type_row_ptr, type_col_idx) = build_type_csr(&index)?;
        Ok(Self {
            bytes,
            index,
            type_row_ptr,
            type_col_idx,
            limits: *limits,
        })
    }

    /// Returns the underlying columnar [`EntityIndex`].
    #[must_use]
    pub const fn entity_index(&self) -> &EntityIndex {
        &self.index
    }

    /// Returns the underlying STEP input byte slice.
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Returns the number of indexed STEP entities.
    #[must_use]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Returns `true` when zero STEP entities were indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Returns the type CSR row-pointer array aligned with [`TypeTable`](crate::TypeTable) IDs.
    #[must_use]
    pub fn type_row_ptr(&self) -> &[usize] {
        &self.type_row_ptr
    }

    /// Returns the flattened type CSR entity-slot array.
    #[must_use]
    pub fn type_col_idx(&self) -> &[u32] {
        &self.type_col_idx
    }

    /// Returns the zero-copy raw STEP record slice (`#id = ...;`) for `id`, or `None` if absent.
    #[must_use]
    pub fn raw_record(&self, id: u64) -> Option<&'a [u8]> {
        let span = self.index.get(id)?;
        self.raw_span(span)
    }

    /// Returns the zero-copy raw STEP record slice for `span`, or `None` if out of bounds.
    #[must_use]
    pub fn raw_span(&self, span: EntitySpan) -> Option<&'a [u8]> {
        let start = usize::try_from(span.offset).ok()?;
        let end = start.checked_add(span.len as usize)?;
        self.bytes.get(start..end)
    }

    /// Returns the sorted dense [`EntityIndex`] slots belonging to `type_name` (case-insensitive).
    #[must_use]
    pub fn slots_of_type(&self, type_name: &str) -> &[u32] {
        let Some(tid) = self.index.types.id_of(type_name) else {
            return &[];
        };
        let idx = tid as usize;
        let (Some(&start), Some(&end)) =
            (self.type_row_ptr.get(idx), self.type_row_ptr.get(idx + 1))
        else {
            return &[];
        };
        self.type_col_idx.get(start..end).unwrap_or_default()
    }

    /// Iterates `(entity_id, raw_record_bytes)` pairs for all instances of `type_name`.
    pub fn iter_type(&self, type_name: &str) -> impl Iterator<Item = (u64, &'a [u8])> {
        self.slots_of_type(type_name)
            .iter()
            .filter_map(move |&slot| {
                let span = self.index.at(slot as usize)?;
                let raw = self.raw_span(span)?;
                Some((span.id, raw))
            })
    }

    /// Parses simple entity `id` into borrowed zero-copy slices without allocating per-argument
    /// [`StepValue`](crate::StepValue) trees.
    ///
    /// Returns `Ok(None)` if `id` is absent from the index and rejects complex entities with
    /// [`StepError::Syntax`].
    pub fn parse_borrowed(&self, id: u64) -> Result<Option<BorrowedRecord<'a>>, StepError> {
        let Some(span) = self.index.get(id) else {
            return Ok(None);
        };
        let Some(raw) = self.raw_span(span) else {
            return Err(StepError::Truncated {
                offset: span.offset,
                context: "entity record slice",
            });
        };
        parse_borrowed_slice(raw, id, &self.limits)
            .map(Some)
            .map_err(|err| shift_offset(err, span.offset))
    }
}

fn build_type_csr(index: &EntityIndex) -> Result<(Vec<usize>, Vec<u32>), StepError> {
    let n = index.len();
    if n > u32::MAX as usize {
        return Err(StepError::LimitExceeded {
            kind: "byte_index_entities",
            actual: n as u64,
            limit: u64::from(u32::MAX),
        });
    }
    let num_types = index.types.len();
    let mut row_ptr = vec![0usize; num_types + 1];

    for &tid in index.type_ids() {
        let idx = (tid as usize).saturating_add(1);
        if let Some(cnt) = row_ptr.get_mut(idx) {
            *cnt += 1;
        }
    }

    let mut acc = 0usize;
    for ptr in &mut row_ptr {
        acc += *ptr;
        *ptr = acc;
    }

    let mut cursors = row_ptr.get(..num_types).unwrap_or_default().to_vec();
    let mut col_idx = vec![0_u32; acc];
    for (slot, &tid) in index.type_ids().iter().enumerate() {
        if let Some(cursor) = cursors.get_mut(tid as usize) {
            let pos = *cursor;
            *cursor += 1;
            if let Some(dst) = col_idx.get_mut(pos) {
                *dst = slot as u32;
            }
        }
    }

    Ok((row_ptr, col_idx))
}

fn parse_borrowed_slice<'a>(
    raw: &'a [u8],
    expected_id: u64,
    limits: &ScanLimits,
) -> Result<BorrowedRecord<'a>, StepError> {
    if raw.len() > limits.max_entity_bytes {
        return Err(StepError::LimitExceeded {
            kind: "max_entity_bytes",
            actual: raw.len() as u64,
            limit: limits.max_entity_bytes as u64,
        });
    }

    let mut pos = skip_ws_and_comments(raw, 0)?;
    if raw.get(pos) != Some(&b'#') {
        return Err(StepError::Syntax {
            offset: pos as u64,
            detail: "expected '#id' at start of STEP entity record",
        });
    }
    let id_start = pos;
    pos += 1;
    let digits_start = pos;
    while raw.get(pos).is_some_and(u8::is_ascii_digit) {
        pos += 1;
    }
    let digits = raw.get(digits_start..pos).unwrap_or_default();
    let id = parse_u64_ascii(digits, id_start as u64)?;
    if id != expected_id {
        return Err(StepError::Syntax {
            offset: id_start as u64,
            detail: "entity record ID mismatch",
        });
    }

    pos = skip_ws_and_comments(raw, pos)?;
    if raw.get(pos) != Some(&b'=') {
        return Err(StepError::Syntax {
            offset: pos as u64,
            detail: "expected '=' after entity identifier",
        });
    }
    pos = skip_ws_and_comments(raw, pos + 1)?;

    let type_name = match raw.get(pos) {
        Some(&b'(') => {
            return Err(StepError::Syntax {
                offset: pos as u64,
                detail: "expected simple STEP entity, found complex entity",
            });
        }
        Some(&b) if b.is_ascii_alphabetic() || b == b'_' || b == b'!' => {
            let kw_start = pos;
            let mut end = if b == b'!' {
                let Some(&next) = raw.get(pos + 1) else {
                    return Err(StepError::Syntax {
                        offset: kw_start as u64,
                        detail: "expected identifier after '!'",
                    });
                };
                if !(next.is_ascii_alphabetic() || next == b'_') {
                    return Err(StepError::Syntax {
                        offset: kw_start as u64,
                        detail: "expected identifier after '!'",
                    });
                }
                pos + 2
            } else {
                pos + 1
            };
            while raw
                .get(end)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
            {
                end += 1;
            }
            let name_bytes = raw.get(kw_start..end).unwrap_or_default();
            let name = std::str::from_utf8(name_bytes).map_err(|_| StepError::Syntax {
                offset: kw_start as u64,
                detail: "invalid UTF-8 in entity type name",
            })?;
            pos = end;
            name
        }
        _ => {
            return Err(StepError::Syntax {
                offset: pos as u64,
                detail: "expected entity type name after '='",
            });
        }
    };

    pos = skip_ws_and_comments(raw, pos)?;
    if raw.get(pos) != Some(&b'(') {
        return Err(StepError::Syntax {
            offset: pos as u64,
            detail: "expected '(' after entity type name",
        });
    }
    pos += 1;

    let mut depth = 1usize;
    if depth > limits.max_nesting_depth {
        return Err(StepError::LimitExceeded {
            kind: "max_nesting_depth",
            actual: depth as u64,
            limit: limits.max_nesting_depth as u64,
        });
    }

    pos = skip_ws_and_comments(raw, pos)?;
    let mut args = Vec::new();
    let mut arg_start = pos;
    let mut last_non_ws_end = pos;
    let mut has_content = false;

    loop {
        let Some(&b) = raw.get(pos) else {
            return Err(StepError::Truncated {
                offset: raw.len() as u64,
                context: "STEP argument list",
            });
        };
        if b.is_ascii_whitespace() || (b == b'/' && raw.get(pos + 1) == Some(&b'*')) {
            pos = skip_ws_and_comments(raw, pos)?;
            if !has_content {
                arg_start = pos;
                last_non_ws_end = pos;
            }
            continue;
        }

        match b {
            b'\'' => {
                if !has_content {
                    arg_start = pos;
                    has_content = true;
                }
                pos = scan_quoted_end(raw, pos, b'\'', true, limits.max_string_bytes)?;
                last_non_ws_end = pos;
            }
            b'"' => {
                if !has_content {
                    arg_start = pos;
                    has_content = true;
                }
                pos = scan_quoted_end(raw, pos, b'"', false, limits.max_string_bytes)?;
                last_non_ws_end = pos;
            }
            b'(' => {
                if !has_content {
                    arg_start = pos;
                    has_content = true;
                }
                depth += 1;
                if depth > limits.max_nesting_depth {
                    return Err(StepError::LimitExceeded {
                        kind: "max_nesting_depth",
                        actual: depth as u64,
                        limit: limits.max_nesting_depth as u64,
                    });
                }
                pos += 1;
                last_non_ws_end = pos;
            }
            b')' => {
                if depth == 1 {
                    if has_content {
                        let slice = raw.get(arg_start..last_non_ws_end).unwrap_or_default();
                        args.push(RawArg::new(slice));
                    } else if !args.is_empty() {
                        return Err(StepError::Syntax {
                            offset: pos as u64,
                            detail: "trailing ',' in STEP argument list",
                        });
                    }
                    pos += 1;
                    break;
                }
                depth -= 1;
                pos += 1;
                last_non_ws_end = pos;
            }
            b',' => {
                if depth == 1 {
                    if !has_content {
                        return Err(StepError::Syntax {
                            offset: pos as u64,
                            detail: "empty argument in STEP argument list",
                        });
                    }
                    let slice = raw.get(arg_start..last_non_ws_end).unwrap_or_default();
                    args.push(RawArg::new(slice));
                    pos = skip_ws_and_comments(raw, pos + 1)?;
                    arg_start = pos;
                    last_non_ws_end = pos;
                    has_content = false;
                } else {
                    pos += 1;
                    last_non_ws_end = pos;
                }
            }
            b';' => {
                return Err(StepError::Syntax {
                    offset: pos as u64,
                    detail: "unexpected ';' inside STEP argument list",
                });
            }
            _ => {
                if !has_content {
                    arg_start = pos;
                    has_content = true;
                }
                pos += 1;
                last_non_ws_end = pos;
            }
        }
    }

    pos = skip_ws_and_comments(raw, pos)?;
    if raw.get(pos) != Some(&b';') {
        return Err(StepError::Syntax {
            offset: pos as u64,
            detail: "expected ';' after STEP entity record",
        });
    }
    pos = skip_ws_and_comments(raw, pos + 1)?;
    if pos != raw.len() {
        return Err(StepError::Syntax {
            offset: pos as u64,
            detail: "unexpected trailing token after ';'",
        });
    }

    Ok(BorrowedRecord {
        id,
        type_name,
        args,
    })
}

fn scan_quoted_end(
    raw: &[u8],
    start: usize,
    quote: u8,
    allow_doubled: bool,
    max_string_bytes: usize,
) -> Result<usize, StepError> {
    let inner_start = start + 1;
    let mut i = inner_start;
    loop {
        match raw.get(i) {
            Some(&b) if b == quote => {
                if allow_doubled && raw.get(i + 1) == Some(&quote) {
                    i += 2;
                    check_max_string_bytes(i - inner_start, max_string_bytes)?;
                } else {
                    check_max_string_bytes(i - inner_start, max_string_bytes)?;
                    return Ok(i + 1);
                }
            }
            Some(_) => {
                i += 1;
                check_max_string_bytes(i - inner_start, max_string_bytes)?;
            }
            None => {
                return Err(StepError::Truncated {
                    offset: start as u64,
                    context: "STEP quoted literal",
                });
            }
        }
    }
}

fn is_ascii_number_literal(bytes: &[u8]) -> bool {
    let mut i = 0usize;
    if matches!(bytes.get(i), Some(b'+' | b'-')) {
        i += 1;
    }
    let int_start = i;
    while bytes.get(i).is_some_and(u8::is_ascii_digit) {
        i += 1;
    }
    if i == int_start {
        return false;
    }
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        while bytes.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(bytes.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let exp_start = i;
        while bytes.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        if i == exp_start {
            return false;
        }
    }
    i == bytes.len()
}

fn is_ascii_integer_literal(bytes: &[u8]) -> bool {
    let mut i = 0usize;
    if matches!(bytes.get(i), Some(b'+' | b'-')) {
        i += 1;
    }
    let start = i;
    while bytes.get(i).is_some_and(u8::is_ascii_digit) {
        i += 1;
    }
    i > start && i == bytes.len()
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::parse_value;

    fn sample_step() -> &'static [u8] {
        concat!(
            "ISO-10303-21;\n",
            "HEADER;\n",
            "FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n",
            "FILE_NAME('m.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n",
            "FILE_SCHEMA(('IFC4X3_ADD2'));\n",
            "ENDSEC;\n",
            "DATA;\n",
            "#10 = IFCCARTESIANPOINT((10.5, -2.25, 0.));\n",
            "#20 = IfcWall('g1', #10, 'North, (Wall)', /* inline ) ; */ (1, (2, #10)), -42, 3.5E2, .SOLIDWALL., $, *);\n",
            "#30 = IFCWALL('g2', #10, 'South', (), 7, 1., .NOTDEFINED., $, *);\n",
            "#40 = (A(1) B(2));\n",
            "ENDSEC;\n",
            "END-ISO-10303-21;\n",
        )
        .as_bytes()
    }

    fn is_subslice(haystack: &[u8], needle: &[u8]) -> bool {
        let range = haystack.as_ptr_range();
        let n_start = needle.as_ptr();
        let n_end = needle.as_ptr_range().end;
        n_start >= range.start && n_end <= range.end
    }

    #[test]
    fn zero_copy_raw_record_and_type_csr_iteration() -> Result<(), Box<dyn std::error::Error>> {
        let step = sample_step();
        let byte_idx = StepByteIndex::from_bytes(step)?;

        assert_eq!(byte_idx.len(), 4);
        assert!(!byte_idx.is_empty());

        let raw10 = byte_idx.raw_record(10).ok_or("missing #10")?;
        assert!(is_subslice(step, raw10));
        assert_eq!(raw10, b"#10 = IFCCARTESIANPOINT((10.5, -2.25, 0.));");

        let span10 = byte_idx.entity_index().get(10).ok_or("span #10")?;
        assert_eq!(byte_idx.raw_span(span10), Some(raw10));
        assert_eq!(byte_idx.raw_record(999), None);

        let wall_slots = byte_idx.slots_of_type("IfcWall");
        assert_eq!(wall_slots.len(), 2);
        let walls: Vec<(u64, &[u8])> = byte_idx.iter_type("IFCWALL").collect();
        assert_eq!(walls.len(), 2);
        assert_eq!(walls[0].0, 20);
        assert_eq!(walls[1].0, 30);
        assert!(is_subslice(step, walls[0].1));
        assert!(is_subslice(step, walls[1].1));
        assert!(byte_idx.slots_of_type("IFCDOOR").is_empty());

        Ok(())
    }

    #[test]
    fn parses_borrowed_with_nested_parens_strings_refs_and_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        let step = sample_step();
        let limits = ScanLimits::default();
        let byte_idx = StepByteIndex::from_bytes(step)?;

        let rec20 = byte_idx.parse_borrowed(20)?.ok_or("missing #20")?;
        assert_eq!(rec20.id, 20);
        assert_eq!(rec20.type_name, "IfcWall");
        assert!(is_subslice(step, rec20.type_name.as_bytes()));
        assert_eq!(rec20.args.len(), 9);

        for arg in &rec20.args {
            assert!(is_subslice(step, arg.as_bytes()));
        }

        assert_eq!(rec20.args[0].as_str(), Some("g1"));
        assert_eq!(rec20.args[1].as_entity_ref(), Some(10));
        assert_eq!(rec20.args[2].as_str(), Some("North, (Wall)"));
        assert_eq!(rec20.args[3].as_bytes(), b"(1, (2, #10))");
        assert_eq!(rec20.args[4].as_i64(), Some(-42));
        assert_eq!(rec20.args[4].as_f64(), Some(-42.0));
        assert_eq!(rec20.args[5].as_i64(), None);
        assert_eq!(rec20.args[5].as_f64(), Some(350.0));
        assert_eq!(rec20.args[6].as_enum(), Some("SOLIDWALL"));
        assert!(rec20.args[7].is_null());
        assert!(!rec20.args[7].is_derived());
        assert!(rec20.args[8].is_derived());
        assert!(!rec20.args[8].is_null());

        // Check parity with EntityIndex::read_entity across all simple records.
        let mut cursor = Cursor::new(step);
        let mut scratch = Vec::new();
        for id in [10_u64, 20, 30] {
            let borrowed = byte_idx.parse_borrowed(id)?.ok_or("missing borrowed")?;
            let owned = byte_idx
                .entity_index()
                .read_entity(&mut cursor, id, &limits, &mut scratch)?
                .ok_or("missing owned")?;
            let simple = owned.as_simple().ok_or("expected simple")?;
            assert!(borrowed.type_name.eq_ignore_ascii_case(&simple.type_name));
            assert_eq!(borrowed.args.len(), simple.args.len());
            for (raw_arg, step_val) in borrowed.args.iter().zip(simple.args.iter()) {
                assert_eq!(parse_value(raw_arg.as_bytes(), &limits)?, *step_val);
            }
        }

        // Absent entity returns Ok(None), complex entity returns Syntax error.
        assert_eq!(byte_idx.parse_borrowed(999)?, None);
        assert!(matches!(
            byte_idx.parse_borrowed(40),
            Err(StepError::Syntax { .. })
        ));

        Ok(())
    }

    #[test]
    fn handles_empty_args_escaped_strings_and_non_finite_rejection()
    -> Result<(), Box<dyn std::error::Error>> {
        let step = concat!(
            "ISO-10303-21;\n",
            "HEADER;\n",
            "FILE_DESCRIPTION(('V'),'2;1');\n",
            "FILE_NAME('m.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n",
            "FILE_SCHEMA(('IFC4'));\n",
            "ENDSEC;\n",
            "DATA;\n",
            "#1 = EMPTYTYPE();\n",
            "#2 = QUOTED('a''b', 'plain', NaN, +15);\n",
            "ENDSEC;\n",
            "END-ISO-10303-21;\n",
        )
        .as_bytes();

        let byte_idx = StepByteIndex::from_bytes(step)?;
        let r1 = byte_idx.parse_borrowed(1)?.ok_or("missing #1")?;
        assert!(r1.args.is_empty());

        let r2 = byte_idx.parse_borrowed(2)?.ok_or("missing #2")?;
        assert_eq!(r2.args[0].as_str(), None);
        assert_eq!(r2.args[1].as_str(), Some("plain"));
        assert_eq!(r2.args[2].as_f64(), None);
        assert_eq!(r2.args[3].as_i64(), Some(15));
        assert_eq!(r2.args[3].as_f64(), Some(15.0));

        Ok(())
    }
}
