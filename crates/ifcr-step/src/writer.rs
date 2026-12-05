use std::fmt::Write as _;
use std::io::{BufWriter, Write};

use crate::StepError;
use crate::header::Header;
use crate::value::{ComplexEntityRecord, EntityRecord, ParsedEntity, StepValue};

const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

/// Escapes `s` into `out` using ISO 10303-21 STEP string rules.
///
/// Doubles single quotes (`'` -> `''`), emits printable ASCII `0x20..=0x7E` (other than `\` and
/// `'`) verbatim, and batches non-ASCII characters, control characters, and `\` into `\X2\...\X0\`
/// UTF-16BE hexadecimal sequences including surrogate pairs.
pub fn escape_step_string(s: &str, out: &mut String) {
    if s.bytes().all(is_verbatim_non_quote_byte) {
        out.push_str(s);
        return;
    }

    let mut in_x2 = false;
    let mut utf16_buf = [0_u16; 2];

    for ch in s.chars() {
        if ch == '\'' {
            if in_x2 {
                out.push_str("\\X0\\");
                in_x2 = false;
            }
            out.push_str("''");
        } else if is_verbatim_step_char(ch) {
            if in_x2 {
                out.push_str("\\X0\\");
                in_x2 = false;
            }
            out.push(ch);
        } else {
            if !in_x2 {
                out.push_str("\\X2\\");
                in_x2 = true;
            }
            for unit in ch.encode_utf16(&mut utf16_buf) {
                push_hex_u16(*unit, out);
            }
        }
    }

    if in_x2 {
        out.push_str("\\X0\\");
    }
}

/// Writes a STEP Part 21 `HEADER; ... ENDSEC;` section into `out`.
pub fn write_header(header: &Header, out: &mut String) {
    out.push_str("HEADER;\n");

    out.push_str("FILE_DESCRIPTION(");
    write_header_string_list(&header.file_description.description, out);
    out.push(',');
    write_quoted_string(&header.file_description.implementation_level, out);
    out.push_str(");\n");

    out.push_str("FILE_NAME(");
    write_quoted_string(&header.file_name.name, out);
    out.push(',');
    write_quoted_string(&header.file_name.time_stamp, out);
    out.push(',');
    write_header_string_list(&header.file_name.author, out);
    out.push(',');
    write_header_string_list(&header.file_name.organization, out);
    out.push(',');
    write_quoted_string(&header.file_name.preprocessor_version, out);
    out.push(',');
    write_quoted_string(&header.file_name.originating_system, out);
    out.push(',');
    write_quoted_string(&header.file_name.authorization, out);
    out.push_str(");\n");

    out.push_str("FILE_SCHEMA(");
    write_header_string_list(&header.file_schema.schema_identifiers, out);
    out.push_str(");\n");

    out.push_str("ENDSEC;\n");
}

/// Writes a single [`StepValue`] into `out`.
///
/// Rejects non-finite reals (`NaN` / `Infinity`), malformed identifier strings, and out-of-range
/// binary `unused_bits` with [`StepError::Syntax`].
pub fn write_value(value: &StepValue, out: &mut String) -> Result<(), StepError> {
    match value {
        StepValue::Null => out.push('$'),
        StepValue::Derived => out.push('*'),
        StepValue::Integer(n) => {
            let _ = write!(out, "{n}");
        }
        StepValue::Real(v) => write_step_real(*v, out)?,
        StepValue::Enum(name) => {
            validate_enum_name(name)?;
            out.push('.');
            push_ascii_upper(name, out);
            out.push('.');
        }
        StepValue::String(s) => write_quoted_string(s, out),
        StepValue::EntityRef(id) => {
            if *id == 0 {
                return Err(StepError::Syntax {
                    offset: 0,
                    detail: "entity reference #0 is not valid in STEP",
                });
            }
            let _ = write!(out, "#{id}");
        }
        StepValue::Typed { type_name, value } => {
            validate_step_keyword(type_name)?;
            push_ascii_upper(type_name, out);
            out.push('(');
            write_value(value, out)?;
            out.push(')');
        }
        StepValue::List(items) => write_arg_list(items, out)?,
        StepValue::Binary { unused_bits, data } => write_binary(*unused_bits, data, out)?,
    }
    Ok(())
}

/// Writes a simple STEP entity record `#id=TYPE(...);` into `out`.
pub fn write_simple_entity(entity: &EntityRecord, out: &mut String) -> Result<(), StepError> {
    if entity.id == 0 {
        return Err(StepError::Syntax {
            offset: 0,
            detail: "entity instance ID #0 is not valid in STEP",
        });
    }
    validate_step_keyword(&entity.type_name)?;
    let _ = write!(out, "#{}=", entity.id);
    push_ascii_upper(&entity.type_name, out);
    write_arg_list(&entity.args, out)?;
    out.push(';');
    Ok(())
}

/// Writes a complex STEP entity record `#id=(TYPE1(...) TYPE2(...));` into `out`.
pub fn write_complex_entity(
    entity: &ComplexEntityRecord,
    out: &mut String,
) -> Result<(), StepError> {
    if entity.id == 0 {
        return Err(StepError::Syntax {
            offset: 0,
            detail: "entity instance ID #0 is not valid in STEP",
        });
    }
    if entity.components.is_empty() {
        return Err(StepError::Syntax {
            offset: 0,
            detail: "complex entity must contain at least one component",
        });
    }
    let _ = write!(out, "#{}=(", entity.id);
    for (idx, comp) in entity.components.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        validate_step_keyword(&comp.type_name)?;
        push_ascii_upper(&comp.type_name, out);
        write_arg_list(&comp.args, out)?;
    }
    out.push_str(");");
    Ok(())
}

/// Writes either a simple or complex [`ParsedEntity`] into `out`.
pub fn write_entity(entity: &ParsedEntity, out: &mut String) -> Result<(), StepError> {
    match entity {
        ParsedEntity::Simple(rec) => write_simple_entity(rec, out),
        ParsedEntity::Complex(rec) => write_complex_entity(rec, out),
    }
}

/// Validates mandatory STEP Part 21 header invariants.
pub(crate) fn validate_header(header: &Header) -> Result<(), StepError> {
    if header.file_schema.schema_identifiers.is_empty()
        || header
            .file_schema
            .schema_identifiers
            .iter()
            .any(|s| s.trim().is_empty())
    {
        return Err(StepError::Syntax {
            offset: 0,
            detail: "FILE_SCHEMA must contain at least one non-empty schema identifier",
        });
    }
    Ok(())
}

/// Writes the opening `ISO-10303-21;`, `HEADER; ... ENDSEC;`, and `DATA;` lines.
pub(crate) fn write_step_preamble(header: &Header, out: &mut String) {
    out.push_str("ISO-10303-21;\n");
    write_header(header, out);
    out.push_str("DATA;\n");
}

/// Writes a complete ISO 10303-21 STEP Part 21 exchange file into `out`.
pub fn write_step(
    header: &Header,
    entities: &[ParsedEntity],
    out: &mut String,
) -> Result<(), StepError> {
    validate_header(header)?;
    write_step_preamble(header, out);
    for entity in entities {
        write_entity(entity, out)?;
        out.push('\n');
    }
    out.push_str("ENDSEC;\n");
    out.push_str("END-ISO-10303-21;\n");
    Ok(())
}

/// Streaming ISO 10303-21 STEP Part 21 writer backed by a [`BufWriter`].
///
/// Reuses one internal scratch buffer across entities to avoid per-entity allocations.
#[derive(Debug)]
pub struct StepWriter<W: Write> {
    writer: BufWriter<W>,
    scratch: String,
    bytes_written: u64,
    finished: bool,
}

impl<W: Write> StepWriter<W> {
    /// Creates a streaming STEP writer and emits the `ISO-10303-21`, `HEADER`, and `DATA;` opening.
    pub fn new(writer: W, header: &Header) -> Result<Self, StepError> {
        Self::init(BufWriter::new(writer), header)
    }

    /// Creates a streaming STEP writer with an explicit [`BufWriter`] capacity in bytes.
    pub fn with_buffer_capacity(
        writer: W,
        header: &Header,
        capacity: usize,
    ) -> Result<Self, StepError> {
        Self::init(BufWriter::with_capacity(capacity, writer), header)
    }

    fn init(writer: BufWriter<W>, header: &Header) -> Result<Self, StepError> {
        validate_header(header)?;
        let mut sw = Self {
            writer,
            scratch: String::with_capacity(4096),
            bytes_written: 0,
            finished: false,
        };
        write_step_preamble(header, &mut sw.scratch);
        sw.flush_scratch()?;
        Ok(sw)
    }

    /// Writes a simple or complex [`ParsedEntity`] line into the stream.
    pub fn write_entity(&mut self, entity: &ParsedEntity) -> Result<(), StepError> {
        self.write_record_line(|out| write_entity(entity, out))
    }

    /// Writes a simple [`EntityRecord`] line into the stream.
    pub fn write_simple_entity(&mut self, entity: &EntityRecord) -> Result<(), StepError> {
        self.write_record_line(|out| write_simple_entity(entity, out))
    }

    /// Writes a complex [`ComplexEntityRecord`] line into the stream.
    pub fn write_complex_entity(&mut self, entity: &ComplexEntityRecord) -> Result<(), StepError> {
        self.write_record_line(|out| write_complex_entity(entity, out))
    }

    fn write_record_line(
        &mut self,
        write_fn: impl FnOnce(&mut String) -> Result<(), StepError>,
    ) -> Result<(), StepError> {
        self.ensure_open()?;
        self.scratch.clear();
        write_fn(&mut self.scratch)?;
        self.scratch.push('\n');
        self.flush_scratch()
    }

    /// Flushes the underlying [`BufWriter`].
    pub fn flush(&mut self) -> Result<(), StepError> {
        self.writer.flush().map_err(|source| StepError::Io {
            offset: self.bytes_written,
            source,
        })
    }

    /// Returns total payload bytes passed to the writer so far.
    #[must_use]
    pub const fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Writes `ENDSEC;` and `END-ISO-10303-21;`, flushes, and returns the inner sink.
    pub fn finish(mut self) -> Result<W, StepError> {
        self.ensure_open()?;
        self.scratch.clear();
        self.scratch.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
        self.flush_scratch()?;
        self.finished = true;
        let offset = self.bytes_written;
        self.writer.into_inner().map_err(|err| StepError::Io {
            offset,
            source: err.into_error(),
        })
    }

    fn ensure_open(&self) -> Result<(), StepError> {
        if self.finished {
            return Err(StepError::Syntax {
                offset: self.bytes_written,
                detail: "cannot write to finished StepWriter",
            });
        }
        Ok(())
    }

    fn flush_scratch(&mut self) -> Result<(), StepError> {
        self.writer
            .write_all(self.scratch.as_bytes())
            .map_err(|source| StepError::Io {
                offset: self.bytes_written,
                source,
            })?;
        self.bytes_written = self.bytes_written.saturating_add(self.scratch.len() as u64);
        self.scratch.clear();
        Ok(())
    }
}

/// Streams a complete ISO 10303-21 STEP Part 21 exchange file into any [`Write`] sink.
pub fn write_step_to<W: Write>(
    header: &Header,
    entities: &[ParsedEntity],
    writer: W,
) -> Result<(), StepError> {
    let mut step_writer = StepWriter::new(writer, header)?;
    for entity in entities {
        step_writer.write_entity(entity)?;
    }
    let _inner = step_writer.finish()?;
    Ok(())
}

#[inline]
fn is_verbatim_non_quote_byte(b: u8) -> bool {
    (0x20..=0x7E).contains(&b) && b != b'\\' && b != b'\''
}

#[inline]
fn is_verbatim_step_char(ch: char) -> bool {
    ch.is_ascii() && (0x20..=0x7E).contains(&(ch as u8)) && ch != '\\'
}

fn push_hex_u16(unit: u16, out: &mut String) {
    out.push(char::from(HEX_UPPER[((unit >> 12) & 0xF) as usize]));
    out.push(char::from(HEX_UPPER[((unit >> 8) & 0xF) as usize]));
    out.push(char::from(HEX_UPPER[((unit >> 4) & 0xF) as usize]));
    out.push(char::from(HEX_UPPER[(unit & 0xF) as usize]));
}

fn push_hex_u8(byte: u8, out: &mut String) {
    out.push(char::from(HEX_UPPER[((byte >> 4) & 0xF) as usize]));
    out.push(char::from(HEX_UPPER[(byte & 0xF) as usize]));
}

fn write_quoted_string(s: &str, out: &mut String) {
    out.push('\'');
    escape_step_string(s, out);
    out.push('\'');
}

fn write_header_string_list(items: &[String], out: &mut String) {
    out.push('(');
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_quoted_string(item, out);
    }
    out.push(')');
}

fn write_arg_list(items: &[StepValue], out: &mut String) -> Result<(), StepError> {
    out.push('(');
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_value(item, out)?;
    }
    out.push(')');
    Ok(())
}

fn write_step_real(val: f64, out: &mut String) -> Result<(), StepError> {
    if !val.is_finite() {
        return Err(StepError::Syntax {
            offset: 0,
            detail: "non-finite real literal (NaN/Infinity) is not valid in STEP",
        });
    }
    let normalized = if val == 0.0 { 0.0 } else { val };
    let abs = normalized.abs();
    let start = out.len();
    if abs != 0.0 && !(1e-4..1e16).contains(&abs) {
        let _ = write!(out, "{normalized:E}");
    } else {
        let _ = write!(out, "{normalized}");
    }
    if let Some(written) = out.get(start..)
        && written.contains('e')
    {
        let upper = written.replace('e', "E");
        out.truncate(start);
        out.push_str(&upper);
    }
    if let Some(written) = out.get(start..)
        && !written.contains('.')
    {
        if let Some(exp_pos) = written.find('E') {
            out.insert(start + exp_pos, '.');
        } else {
            out.push('.');
        }
    }
    Ok(())
}

fn write_binary(unused_bits: u8, data: &[u8], out: &mut String) -> Result<(), StepError> {
    if data.is_empty() {
        if unused_bits != 0 {
            return Err(StepError::Syntax {
                offset: 0,
                detail: "empty STEP binary literal must have unused_bits == 0",
            });
        }
        out.push_str("\"0\"");
        return Ok(());
    }
    if unused_bits > 7 {
        return Err(StepError::Syntax {
            offset: 0,
            detail: "STEP binary unused_bits must be 0..=7",
        });
    }
    out.push('"');
    if unused_bits < 4 {
        out.push(char::from(b'0' + unused_bits));
        for &byte in data {
            push_hex_u8(byte, out);
        }
    } else {
        out.push(char::from(b'0' + (unused_bits - 4)));
        if let Some((&first, rest)) = data.split_first() {
            out.push(char::from(HEX_UPPER[(first & 0xF) as usize]));
            for &byte in rest {
                push_hex_u8(byte, out);
            }
        }
    }
    out.push('"');
    Ok(())
}

fn push_ascii_upper(s: &str, out: &mut String) {
    if !s.bytes().any(|b| b.is_ascii_lowercase()) {
        out.push_str(s);
        return;
    }
    for ch in s.chars() {
        out.push(ch.to_ascii_uppercase());
    }
}

#[inline]
fn is_step_ident(bytes: &[u8]) -> bool {
    let Some((&first, rest)) = bytes.split_first() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && rest.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'_')
}

fn validate_enum_name(name: &str) -> Result<(), StepError> {
    if name.is_empty() {
        return Err(StepError::Syntax {
            offset: 0,
            detail: "empty STEP enumeration literal",
        });
    }
    if !is_step_ident(name.as_bytes()) {
        return Err(StepError::Syntax {
            offset: 0,
            detail: "invalid identifier in STEP enumeration literal",
        });
    }
    Ok(())
}

fn validate_step_keyword(name: &str) -> Result<(), StepError> {
    let bytes = name.as_bytes();
    if bytes.is_empty()
        || name.eq_ignore_ascii_case("HEADER")
        || name.eq_ignore_ascii_case("DATA")
        || name.eq_ignore_ascii_case("ENDSEC")
    {
        return Err(StepError::Syntax {
            offset: 0,
            detail: "invalid STEP entity or type keyword",
        });
    }
    let ident = bytes.strip_prefix(b"!").unwrap_or(bytes);
    if !is_step_ident(ident) {
        return Err(StepError::Syntax {
            offset: 0,
            detail: "invalid STEP entity or type keyword",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::header::{FileDescription, FileName, FileSchema};
    use crate::lexer::unescape_step_string;
    use crate::value::{EntityComponent, parse_entity, parse_value};
    use crate::{ScanLimits, index_bytes};

    #[test]
    fn escapes_step_strings_with_x2_and_surrogate_pairs() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut out = String::new();
        escape_step_string("a'b", &mut out);
        assert_eq!(out, "a''b");
        assert_eq!(unescape_step_string(out.as_bytes())?, "a'b");

        out.clear();
        let complex = "Café\n\t\\🏗️!";
        escape_step_string(complex, &mut out);
        assert_eq!(out, r"Caf\X2\00E9000A0009005CD83CDFD7FE0F\X0\!");
        assert_eq!(unescape_step_string(out.as_bytes())?, complex);

        out.clear();
        let directives = r"\N\ \X2\0041\X0\";
        escape_step_string(directives, &mut out);
        assert_eq!(unescape_step_string(out.as_bytes())?, directives);

        Ok(())
    }

    #[test]
    fn formats_reals_rejects_non_finite_and_normalizes_negative_zero()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut out = String::new();
        write_value(&StepValue::Real(1.0), &mut out)?;
        assert_eq!(out, "1.");

        out.clear();
        write_value(&StepValue::Real(-0.0), &mut out)?;
        assert_eq!(out, "0.");

        out.clear();
        write_value(&StepValue::Real(-42.5), &mut out)?;
        assert_eq!(out, "-42.5");

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut s = String::new();
            assert!(matches!(
                write_value(&StepValue::Real(bad), &mut s),
                Err(StepError::Syntax { .. })
            ));
        }

        // Invalid binary unused_bits / empty complex rejected.
        let mut s = String::new();
        assert!(matches!(
            write_value(
                &StepValue::Binary {
                    unused_bits: 1,
                    data: Vec::new()
                },
                &mut s
            ),
            Err(StepError::Syntax { .. })
        ));
        assert!(matches!(
            write_value(
                &StepValue::Binary {
                    unused_bits: 8,
                    data: vec![0xFF]
                },
                &mut s
            ),
            Err(StepError::Syntax { .. })
        ));
        assert!(matches!(
            write_complex_entity(
                &ComplexEntityRecord {
                    id: 1,
                    components: Vec::new()
                },
                &mut s
            ),
            Err(StepError::Syntax { .. })
        ));

        // Round-trip binary literals via parse_value -> write_value.
        for lit in [r#""0""#, r#""0A1F""#, r#""00A1F""#, r#""22D""#, r#""0FF""#] {
            let val = parse_value(lit.as_bytes(), &ScanLimits::default())?;
            let mut buf = String::new();
            write_value(&val, &mut buf)?;
            assert_eq!(buf, lit);
        }

        Ok(())
    }

    #[test]
    fn full_step_write_index_parse_rewrite_is_byte_exact() -> Result<(), Box<dyn std::error::Error>>
    {
        let header = Header {
            file_description: FileDescription {
                description: vec![
                    "ViewDefinition [CoordinationView]".to_owned(),
                    "Line\nBreak & 'Quote'".to_owned(),
                ],
                implementation_level: "2;1".to_owned(),
            },
            file_name: FileName {
                name: "Büro 🏗️.ifc".to_owned(),
                time_stamp: "2026-01-01T00:00:00".to_owned(),
                author: vec!["Alice".to_owned(), "Bob".to_owned()],
                organization: vec!["ml-rust".to_owned()],
                preprocessor_version: "ifcr".to_owned(),
                originating_system: "ifcr-step".to_owned(),
                authorization: "none".to_owned(),
            },
            file_schema: FileSchema {
                schema_identifiers: vec!["IFC4X3_ADD2".to_owned()],
            },
        };

        let entities = vec![
            ParsedEntity::Simple(EntityRecord {
                id: 10,
                type_name: "IFCPROJECT".to_owned(),
                args: vec![
                    StepValue::String("0001".to_owned()),
                    StepValue::Null,
                    StepValue::String("Main 'Building' 🏗️".to_owned()),
                    StepValue::Derived,
                    StepValue::Integer(-7),
                    StepValue::Real(1.0),
                    StepValue::Real(-0.0),
                    StepValue::Enum("TRUE".to_owned()),
                ],
            }),
            ParsedEntity::Simple(EntityRecord {
                id: 20,
                type_name: "IFCWALL".to_owned(),
                args: vec![
                    StepValue::EntityRef(10),
                    StepValue::Typed {
                        type_name: "IFCLABEL".to_owned(),
                        value: Box::new(StepValue::String(r"C:\Walls\N1".to_owned())),
                    },
                    StepValue::List(vec![
                        StepValue::List(Vec::new()),
                        StepValue::Binary {
                            unused_bits: 4,
                            data: vec![0x0A, 0x1F],
                        },
                        StepValue::Binary {
                            unused_bits: 0,
                            data: Vec::new(),
                        },
                    ]),
                ],
            }),
            ParsedEntity::Complex(ComplexEntityRecord {
                id: 30,
                components: vec![
                    EntityComponent {
                        type_name: "GEOMETRIC_REPRESENTATION_CONTEXT".to_owned(),
                        args: vec![StepValue::Integer(3)],
                    },
                    EntityComponent {
                        type_name: "GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT".to_owned(),
                        args: vec![StepValue::List(vec![StepValue::EntityRef(10)])],
                    },
                ],
            }),
        ];

        let mut first_step = String::new();
        write_step(&header, &entities, &mut first_step)?;
        assert!(first_step.contains(",1.,0.,.TRUE.);"));

        let limits = ScanLimits::default();
        let index = index_bytes(first_step.as_bytes(), &limits)?;
        assert_eq!(index.header, header);
        assert_eq!(index.ids(), &[10, 20, 30]);

        let mut cursor = Cursor::new(first_step.as_bytes());
        let mut scratch = Vec::new();
        let mut reparsed = Vec::with_capacity(index.len());
        for &id in index.ids() {
            let parsed = index
                .read_entity(&mut cursor, id, &limits, &mut scratch)?
                .ok_or("missing re-indexed entity")?;
            let raw = index
                .read_entity_bytes(&mut cursor, id, &mut scratch)?
                .ok_or("missing raw bytes")?;
            assert_eq!(parse_entity(raw, &limits)?, parsed);
            reparsed.push(parsed);
        }

        // Verify normalized `-0.0` became `0.0` and equals original entities.
        assert_eq!(reparsed, entities);

        let mut second_step = String::new();
        write_step(&index.header, &reparsed, &mut second_step)?;
        assert_eq!(first_step, second_step);

        let mut streamed = Vec::new();
        write_step_to(&header, &entities, &mut streamed)?;
        assert_eq!(streamed, first_step.as_bytes());

        Ok(())
    }

    #[test]
    fn enforces_uppercase_exponents_non_empty_schema_and_non_zero_entity_ids()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut buf = String::new();
        write_value(&StepValue::Real(1e-5), &mut buf)?;
        assert_eq!(buf, "1.E-5");
        assert_eq!(
            parse_value(buf.as_bytes(), &ScanLimits::default())?,
            StepValue::Real(1e-5)
        );

        buf.clear();
        write_value(&StepValue::Real(-2.5e20), &mut buf)?;
        assert_eq!(buf, "-2.5E20");
        assert!(!buf.contains('e'));
        assert_eq!(
            parse_value(buf.as_bytes(), &ScanLimits::default())?,
            StepValue::Real(-2.5e20)
        );

        // Reject #0 entity IDs everywhere.
        assert!(matches!(
            write_value(&StepValue::EntityRef(0), &mut buf),
            Err(StepError::Syntax { .. })
        ));
        assert!(matches!(
            write_simple_entity(
                &EntityRecord {
                    id: 0,
                    type_name: "IFCWALL".to_owned(),
                    args: Vec::new(),
                },
                &mut buf
            ),
            Err(StepError::Syntax { .. })
        ));
        assert!(matches!(
            write_complex_entity(
                &ComplexEntityRecord {
                    id: 0,
                    components: vec![EntityComponent {
                        type_name: "A".to_owned(),
                        args: Vec::new(),
                    }],
                },
                &mut buf
            ),
            Err(StepError::Syntax { .. })
        ));

        // Reject empty FILE_SCHEMA.
        let empty_schema = Header {
            file_description: FileDescription {
                description: vec!["ViewDefinition".to_owned()],
                implementation_level: "2;1".to_owned(),
            },
            file_name: FileName::default(),
            file_schema: FileSchema {
                schema_identifiers: Vec::new(),
            },
        };
        assert!(matches!(
            write_step(&empty_schema, &[], &mut buf),
            Err(StepError::Syntax { .. })
        ));
        assert!(matches!(
            write_step_to(&empty_schema, &[], Vec::new()),
            Err(StepError::Syntax { .. })
        ));

        let blank_schema = Header {
            file_schema: FileSchema {
                schema_identifiers: vec!["   ".to_owned()],
            },
            ..empty_schema
        };
        assert!(matches!(
            StepWriter::new(Vec::new(), &blank_schema),
            Err(StepError::Syntax { .. })
        ));

        Ok(())
    }
}
