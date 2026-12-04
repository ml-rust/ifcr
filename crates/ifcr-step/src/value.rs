use crate::lexer::{Lexer, Token, TokenKind, hex_nibble, unescape_step_string_with_limit};
use crate::{ScanLimits, StepError};

/// Dynamically typed attribute value in an ISO 10303-21 STEP entity record.
#[derive(Debug, Clone, PartialEq)]
pub enum StepValue {
    /// Omitted optional attribute (`$`).
    Null,
    /// Derived attribute marker (`*`).
    Derived,
    /// Signed 64-bit integer literal.
    Integer(i64),
    /// Double-precision floating-point literal.
    Real(f64),
    /// Enumeration literal without outer dots, normalized to ASCII uppercase.
    Enum(String),
    /// Decoded UTF-8 string literal.
    String(String),
    /// Entity instance reference `#id` stored without `#`.
    EntityRef(u64),
    /// Explicit typed select parameter such as `IFCLABEL('wall')`.
    Typed {
        /// Uppercase STEP type name.
        type_name: String,
        /// Single wrapped argument value.
        value: Box<StepValue>,
    },
    /// Ordered parenthesized list of values `(a, b, c)` or `()`.
    List(Vec<StepValue>),
    /// Packed binary bit-string literal (`"0A1F"`).
    Binary {
        /// Count of unused leading padding bits in `data` (`0..=7`).
        unused_bits: u8,
        /// Big-endian packed bytes.
        data: Vec<u8>,
    },
}

impl StepValue {
    /// Interprets an EXPRESS `BOOLEAN` enumeration literal (`.T.` / `.TRUE.` / `.F.` / `.FALSE.`).
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        let Self::Enum(name) = self else {
            return None;
        };
        if name.eq_ignore_ascii_case("T") || name.eq_ignore_ascii_case("TRUE") {
            Some(true)
        } else if name.eq_ignore_ascii_case("F") || name.eq_ignore_ascii_case("FALSE") {
            Some(false)
        } else {
            None
        }
    }

    /// Interprets an EXPRESS `LOGICAL` enumeration literal (`.T.` / `.F.` / `.U.` and long forms).
    ///
    /// Returns `Some(Some(true))` for true, `Some(Some(false))` for false, `Some(None)` for
    /// `.U.` / `.UNKNOWN.`, and `None` for any non-logical value.
    #[must_use]
    pub fn as_logical(&self) -> Option<Option<bool>> {
        if let Some(b) = self.as_bool() {
            return Some(Some(b));
        }
        let Self::Enum(name) = self else {
            return None;
        };
        if name.eq_ignore_ascii_case("U") || name.eq_ignore_ascii_case("UNKNOWN") {
            Some(None)
        } else {
            None
        }
    }
}

/// One typed sub-instance inside a [`ComplexEntityRecord`].
#[derive(Debug, Clone, PartialEq)]
pub struct EntityComponent {
    /// Uppercase STEP entity type name for this component.
    pub type_name: String,
    /// Positional argument values for this component.
    pub args: Vec<StepValue>,
}

/// Simple STEP Part 21 entity instance `#id = TYPE(args...);`.
#[derive(Debug, Clone, PartialEq)]
pub struct EntityRecord {
    /// Numeric STEP entity identifier without `#`.
    pub id: u64,
    /// Uppercase STEP entity type name.
    pub type_name: String,
    /// Positional argument values.
    pub args: Vec<StepValue>,
}

/// Complex STEP Part 21 entity instance `#id = (TYPE1(...) TYPE2(...));`.
#[derive(Debug, Clone, PartialEq)]
pub struct ComplexEntityRecord {
    /// Numeric STEP entity identifier without `#`.
    pub id: u64,
    /// Ordered component sub-instances.
    pub components: Vec<EntityComponent>,
}

/// Parsed simple or complex STEP Part 21 entity record.
#[derive(Debug, Clone, PartialEq)]
pub enum ParsedEntity {
    /// Simple single-type entity record.
    Simple(EntityRecord),
    /// Complex multi-type entity record.
    Complex(ComplexEntityRecord),
}

impl ParsedEntity {
    /// Returns the numeric entity identifier `#id` without `#`.
    #[must_use]
    pub fn id(&self) -> u64 {
        match self {
            Self::Simple(rec) => rec.id,
            Self::Complex(rec) => rec.id,
        }
    }

    /// Returns the inner [`EntityRecord`] when this is a simple entity.
    #[must_use]
    pub fn as_simple(&self) -> Option<&EntityRecord> {
        match self {
            Self::Simple(rec) => Some(rec),
            Self::Complex(_) => None,
        }
    }

    /// Returns the inner [`ComplexEntityRecord`] when this is a complex entity.
    #[must_use]
    pub fn as_complex(&self) -> Option<&ComplexEntityRecord> {
        match self {
            Self::Simple(_) => None,
            Self::Complex(rec) => Some(rec),
        }
    }
}

/// Parses a single STEP Part 21 entity record `#id = ...;` from `record_bytes`.
///
/// Enforces `max_entity_bytes`, `max_string_bytes`, and `max_nesting_depth`, and rejects
/// trailing tokens after the terminating `;`.
pub fn parse_entity(record_bytes: &[u8], limits: &ScanLimits) -> Result<ParsedEntity, StepError> {
    if record_bytes.len() > limits.max_entity_bytes {
        return Err(StepError::LimitExceeded {
            kind: "max_entity_bytes",
            actual: record_bytes.len() as u64,
            limit: limits.max_entity_bytes as u64,
        });
    }

    let mut lexer = Lexer::with_limits(record_bytes, limits);
    let id_tok = next_required(&mut lexer, "STEP entity identifier")?;
    if id_tok.kind != TokenKind::EntityRef {
        return Err(StepError::Syntax {
            offset: id_tok.offset as u64,
            detail: "expected '#id' at start of STEP entity record",
        });
    }
    let id = id_tok.entity_id()?;

    expect_kind(
        &mut lexer,
        TokenKind::Equals,
        "expected '=' after entity identifier",
    )?;

    let head = next_required(&mut lexer, "STEP entity body")?;
    let mut depth = 0usize;

    let parsed = match head.kind {
        TokenKind::Keyword => {
            let type_name = keyword_upper(head)?;
            expect_kind(
                &mut lexer,
                TokenKind::LParen,
                "expected '(' after entity type name",
            )?;
            increment_depth(&mut depth, limits.max_nesting_depth)?;
            let args = parse_arg_list(&mut lexer, limits, &mut depth)?;
            ParsedEntity::Simple(EntityRecord {
                id,
                type_name,
                args,
            })
        }
        TokenKind::LParen => {
            increment_depth(&mut depth, limits.max_nesting_depth)?;
            let mut components = Vec::new();
            loop {
                let tok = next_required(&mut lexer, "complex STEP entity")?;
                match tok.kind {
                    TokenKind::RParen => {
                        if components.is_empty() {
                            return Err(StepError::Syntax {
                                offset: head.offset as u64,
                                detail: "empty complex entity '()'",
                            });
                        }
                        break;
                    }
                    TokenKind::Keyword => {
                        let type_name = keyword_upper(tok)?;
                        expect_kind(
                            &mut lexer,
                            TokenKind::LParen,
                            "expected '(' after complex entity component name",
                        )?;
                        increment_depth(&mut depth, limits.max_nesting_depth)?;
                        let args = parse_arg_list(&mut lexer, limits, &mut depth)?;
                        components.push(EntityComponent { type_name, args });
                    }
                    _ => {
                        return Err(StepError::Syntax {
                            offset: tok.offset as u64,
                            detail: "expected entity component name or ')' in complex entity",
                        });
                    }
                }
            }
            ParsedEntity::Complex(ComplexEntityRecord { id, components })
        }
        _ => {
            return Err(StepError::Syntax {
                offset: head.offset as u64,
                detail: "expected entity type name or '(' after '='",
            });
        }
    };

    expect_kind(
        &mut lexer,
        TokenKind::Semi,
        "expected ';' after STEP entity record",
    )?;
    if let Some(trailing) = lexer.next_token()? {
        return Err(StepError::Syntax {
            offset: trailing.offset as u64,
            detail: "unexpected trailing token after ';'",
        });
    }
    Ok(parsed)
}

/// Parses a simple STEP entity record `#id = TYPE(args...);`, rejecting complex entities.
pub fn parse_simple_entity(
    record_bytes: &[u8],
    limits: &ScanLimits,
) -> Result<EntityRecord, StepError> {
    match parse_entity(record_bytes, limits)? {
        ParsedEntity::Simple(rec) => Ok(rec),
        ParsedEntity::Complex(_) => Err(StepError::Syntax {
            offset: 0,
            detail: "expected simple STEP entity, found complex entity",
        }),
    }
}

/// Parses a single standalone [`StepValue`] from `bytes`, rejecting trailing tokens.
pub fn parse_value(bytes: &[u8], limits: &ScanLimits) -> Result<StepValue, StepError> {
    let mut lexer = Lexer::with_limits(bytes, limits);
    let first = next_required(&mut lexer, "STEP value")?;
    let mut depth = 0usize;
    let val = parse_value_from_token(&mut lexer, first, limits, &mut depth)?;
    if let Some(trailing) = lexer.next_token()? {
        return Err(StepError::Syntax {
            offset: trailing.offset as u64,
            detail: "unexpected trailing token after STEP value",
        });
    }
    Ok(val)
}

enum ParseFrame {
    List(Vec<StepValue>),
    Typed(String),
}

fn parse_arg_list(
    lexer: &mut Lexer<'_>,
    limits: &ScanLimits,
    depth: &mut usize,
) -> Result<Vec<StepValue>, StepError> {
    let first = next_required(lexer, "STEP argument list")?;
    if first.kind == TokenKind::RParen {
        *depth = depth.saturating_sub(1);
        return Ok(Vec::new());
    }
    let mut stack = vec![ParseFrame::List(Vec::new())];
    let out = drive_value_stack(lexer, first, limits, depth, &mut stack)?;
    match out {
        StepValue::List(items) => Ok(items),
        _ => Err(StepError::Syntax {
            offset: first.offset as u64,
            detail: "internal argument list state mismatch",
        }),
    }
}

fn parse_value_from_token(
    lexer: &mut Lexer<'_>,
    first: Token<'_>,
    limits: &ScanLimits,
    depth: &mut usize,
) -> Result<StepValue, StepError> {
    let mut stack = Vec::new();
    drive_value_stack(lexer, first, limits, depth, &mut stack)
}

fn drive_value_stack(
    lexer: &mut Lexer<'_>,
    initial: Token<'_>,
    limits: &ScanLimits,
    depth: &mut usize,
    stack: &mut Vec<ParseFrame>,
) -> Result<StepValue, StepError> {
    let mut tok = initial;
    loop {
        let mut produced = match tok.kind {
            TokenKind::Unset => StepValue::Null,
            TokenKind::Derived => StepValue::Derived,
            TokenKind::Integer => {
                let s = std::str::from_utf8(tok.raw).map_err(|_| StepError::Syntax {
                    offset: tok.offset as u64,
                    detail: "invalid UTF-8 in integer literal",
                })?;
                let n = s.parse::<i64>().map_err(|_| StepError::Syntax {
                    offset: tok.offset as u64,
                    detail: "integer literal overflows i64",
                })?;
                StepValue::Integer(n)
            }
            TokenKind::Real => {
                let s = std::str::from_utf8(tok.raw).map_err(|_| StepError::Syntax {
                    offset: tok.offset as u64,
                    detail: "invalid UTF-8 in real literal",
                })?;
                let f = s.parse::<f64>().map_err(|_| StepError::Syntax {
                    offset: tok.offset as u64,
                    detail: "malformed real literal",
                })?;
                if !f.is_finite() {
                    return Err(StepError::Syntax {
                        offset: tok.offset as u64,
                        detail: "real literal overflows finite f64",
                    });
                }
                StepValue::Real(f)
            }
            TokenKind::Enum => {
                let inner = tok.enum_name().ok_or(StepError::Syntax {
                    offset: tok.offset as u64,
                    detail: "malformed enumeration literal",
                })?;
                let s = std::str::from_utf8(inner).map_err(|_| StepError::Syntax {
                    offset: tok.offset as u64,
                    detail: "invalid UTF-8 in enumeration literal",
                })?;
                StepValue::Enum(s.to_ascii_uppercase())
            }
            TokenKind::String => {
                let inner = tok.string_inner().ok_or(StepError::Syntax {
                    offset: tok.offset as u64,
                    detail: "malformed string literal",
                })?;
                let decoded = unescape_step_string_with_limit(inner, limits.max_string_bytes)
                    .map_err(|err| shift_offset(err, tok.offset as u64 + 1))?;
                StepValue::String(decoded)
            }
            TokenKind::EntityRef => StepValue::EntityRef(tok.entity_id()?),
            TokenKind::Binary => {
                let inner = tok.binary_inner().ok_or(StepError::Syntax {
                    offset: tok.offset as u64,
                    detail: "malformed binary literal",
                })?;
                parse_binary_inner(inner, tok.offset as u64 + 1)?
            }
            TokenKind::LParen => {
                increment_depth(depth, limits.max_nesting_depth)?;
                let next = next_required(lexer, "STEP list")?;
                if next.kind == TokenKind::RParen {
                    *depth = depth.saturating_sub(1);
                    StepValue::List(Vec::new())
                } else {
                    stack.push(ParseFrame::List(Vec::new()));
                    tok = next;
                    continue;
                }
            }
            TokenKind::Keyword => {
                let type_name = keyword_upper(tok)?;
                expect_kind(
                    lexer,
                    TokenKind::LParen,
                    "expected '(' after typed parameter name",
                )?;
                increment_depth(depth, limits.max_nesting_depth)?;
                stack.push(ParseFrame::Typed(type_name));
                tok = next_required(lexer, "typed STEP parameter value")?;
                continue;
            }
            _ => {
                return Err(StepError::Syntax {
                    offset: tok.offset as u64,
                    detail: "unexpected token in STEP value",
                });
            }
        };

        loop {
            match stack.pop() {
                None => return Ok(produced),
                Some(ParseFrame::Typed(type_name)) => {
                    expect_kind(
                        lexer,
                        TokenKind::RParen,
                        "expected ')' after typed parameter value",
                    )?;
                    *depth = depth.saturating_sub(1);
                    produced = StepValue::Typed {
                        type_name,
                        value: Box::new(produced),
                    };
                }
                Some(ParseFrame::List(mut items)) => {
                    items.push(produced);
                    let sep = next_required(lexer, "STEP list")?;
                    match sep.kind {
                        TokenKind::Comma => {
                            stack.push(ParseFrame::List(items));
                            tok = next_required(lexer, "STEP list element")?;
                            break;
                        }
                        TokenKind::RParen => {
                            *depth = depth.saturating_sub(1);
                            produced = StepValue::List(items);
                        }
                        _ => {
                            return Err(StepError::Syntax {
                                offset: sep.offset as u64,
                                detail: "expected ',' or ')' in STEP list",
                            });
                        }
                    }
                }
            }
        }
    }
}

fn parse_binary_inner(inner: &[u8], inner_offset: u64) -> Result<StepValue, StepError> {
    let Some(&first) = inner.first() else {
        return Err(StepError::Syntax {
            offset: inner_offset,
            detail: "empty STEP binary literal",
        });
    };
    if !matches!(first, b'0'..=b'3') {
        return Err(StepError::Syntax {
            offset: inner_offset,
            detail: "expected unused-bits digit '0'..'3' in STEP binary literal",
        });
    }
    let step_unused = first - b'0';
    let hex = inner.get(1..).unwrap_or_default();
    if hex.is_empty() {
        if step_unused != 0 {
            return Err(StepError::Syntax {
                offset: inner_offset,
                detail: "non-zero unused bits in STEP binary literal require hex digits",
            });
        }
        return Ok(StepValue::Binary {
            unused_bits: 0,
            data: Vec::new(),
        });
    }

    let mut data = Vec::with_capacity(hex.len().div_ceil(2));
    let (unused_bits, rest, rest_off) = if hex.len().is_multiple_of(2) {
        (step_unused, hex, inner_offset + 1)
    } else {
        let Some(&lead) = hex.first() else {
            return Err(StepError::Syntax {
                offset: inner_offset,
                detail: "empty hex body in STEP binary literal",
            });
        };
        data.push(hex_nibble(lead, inner_offset + 1)?);
        (
            step_unused + 4,
            hex.get(1..).unwrap_or_default(),
            inner_offset + 2,
        )
    };

    let (pairs, _) = rest.as_chunks::<2>();
    for (idx, &[hi, lo]) in pairs.iter().enumerate() {
        let pos = rest_off + (idx * 2) as u64;
        let byte = (hex_nibble(hi, pos)? << 4) | hex_nibble(lo, pos + 1)?;
        data.push(byte);
    }

    Ok(StepValue::Binary { unused_bits, data })
}

fn keyword_upper(tok: Token<'_>) -> Result<String, StepError> {
    let s = std::str::from_utf8(tok.raw).map_err(|_| StepError::Syntax {
        offset: tok.offset as u64,
        detail: "invalid UTF-8 in STEP keyword",
    })?;
    Ok(s.to_ascii_uppercase())
}

fn next_required<'a>(lexer: &mut Lexer<'a>, context: &'static str) -> Result<Token<'a>, StepError> {
    let cursor = lexer.offset() as u64;
    lexer.next_token()?.ok_or(StepError::Truncated {
        offset: cursor,
        context,
    })
}

fn expect_kind(
    lexer: &mut Lexer<'_>,
    expected: TokenKind,
    detail: &'static str,
) -> Result<(), StepError> {
    let tok = next_required(lexer, detail)?;
    if tok.kind != expected {
        return Err(StepError::Syntax {
            offset: tok.offset as u64,
            detail,
        });
    }
    Ok(())
}

#[inline]
fn increment_depth(depth: &mut usize, max_depth: usize) -> Result<(), StepError> {
    *depth += 1;
    if *depth > max_depth {
        return Err(StepError::LimitExceeded {
            kind: "max_nesting_depth",
            actual: *depth as u64,
            limit: max_depth as u64,
        });
    }
    Ok(())
}

pub(crate) fn shift_offset(err: StepError, base: u64) -> StepError {
    match err {
        StepError::Syntax { offset, detail } => StepError::Syntax {
            offset: base.saturating_add(offset),
            detail,
        },
        StepError::Truncated { offset, context } => StepError::Truncated {
            offset: base.saturating_add(offset),
            context,
        },
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::index_bytes;

    #[test]
    fn parses_all_step_value_variants_and_helpers() -> Result<(), Box<dyn std::error::Error>> {
        let limits = ScanLimits::default();

        assert_eq!(parse_value(b"$", &limits)?, StepValue::Null);
        assert_eq!(parse_value(b"*", &limits)?, StepValue::Derived);
        assert_eq!(parse_value(b"-42", &limits)?, StepValue::Integer(-42));
        assert_eq!(parse_value(b"1.5E-2", &limits)?, StepValue::Real(0.015));
        assert_eq!(parse_value(b"#123", &limits)?, StepValue::EntityRef(123));
        assert_eq!(
            parse_value(br"'a''b \X2\00E9\X0\'", &limits)?,
            StepValue::String("a'b é".to_owned())
        );
        assert_eq!(
            parse_value(b"IfcLabel('Wall')", &limits)?,
            StepValue::Typed {
                type_name: "IFCLABEL".to_owned(),
                value: Box::new(StepValue::String("Wall".to_owned())),
            }
        );
        assert_eq!(
            parse_value(b"(1, (), (2, #3))", &limits)?,
            StepValue::List(vec![
                StepValue::Integer(1),
                StepValue::List(Vec::new()),
                StepValue::List(vec![StepValue::Integer(2), StepValue::EntityRef(3)]),
            ])
        );
        assert_eq!(
            parse_value(b"\"0A1F\"", &limits)?,
            StepValue::Binary {
                unused_bits: 4,
                data: vec![0x0A, 0x1F],
            }
        );
        assert_eq!(
            parse_value(b"\"22D\"", &limits)?,
            StepValue::Binary {
                unused_bits: 2,
                data: vec![0x2D],
            }
        );
        assert_eq!(
            parse_value(b"\"0\"", &limits)?,
            StepValue::Binary {
                unused_bits: 0,
                data: Vec::new(),
            }
        );

        // Boolean and Logical helpers.
        let t_short = parse_value(b".t.", &limits)?;
        let t_long = parse_value(b".TRUE.", &limits)?;
        let f_short = parse_value(b".F.", &limits)?;
        let f_long = parse_value(b".false.", &limits)?;
        let u_short = parse_value(b".U.", &limits)?;
        let u_long = parse_value(b".UNKNOWN.", &limits)?;
        let other = parse_value(b".USERDEFINED.", &limits)?;

        assert_eq!(t_short.as_bool(), Some(true));
        assert_eq!(t_long.as_bool(), Some(true));
        assert_eq!(f_short.as_bool(), Some(false));
        assert_eq!(f_long.as_bool(), Some(false));
        assert_eq!(u_short.as_bool(), None);
        assert_eq!(other.as_bool(), None);
        assert_eq!(StepValue::Null.as_bool(), None);

        assert_eq!(t_short.as_logical(), Some(Some(true)));
        assert_eq!(f_long.as_logical(), Some(Some(false)));
        assert_eq!(u_short.as_logical(), Some(None));
        assert_eq!(u_long.as_logical(), Some(None));
        assert_eq!(other.as_logical(), None);
        assert_eq!(StepValue::Null.as_logical(), None);

        Ok(())
    }

    #[test]
    fn parses_simple_and_complex_entities_and_reads_via_index()
    -> Result<(), Box<dyn std::error::Error>> {
        let step = concat!(
            "ISO-10303-21;\n",
            "HEADER;\n",
            "FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n",
            "FILE_NAME('m.ifc','2026-01-01T00:00:00',('A'),('O'),'P','O','A');\n",
            "FILE_SCHEMA(('IFC4X3_ADD2'));\n",
            "ENDSEC;\n",
            "DATA;\n",
            "#10 = IfcWall('g1', #20, IFCLABEL('Brick'), (1., 2., 3.), .NOTDEFINED., $, *, \"0A1F\");\n",
            "#20 = (\n",
            "  GEOMETRIC_REPRESENTATION_CONTEXT(3)\n",
            "  GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#10))\n",
            ");\n",
            "ENDSEC;\n",
            "END-ISO-10303-21;\n",
        )
        .as_bytes();

        let limits = ScanLimits::default();
        let index = index_bytes(step, &limits)?;
        let mut cursor = Cursor::new(step);
        let mut scratch = Vec::new();

        let e10 = index
            .read_entity(&mut cursor, 10, &limits, &mut scratch)?
            .ok_or("missing #10")?;
        assert_eq!(e10.id(), 10);
        let simple = e10.as_simple().ok_or("expected simple entity")?;
        assert_eq!(simple.type_name, "IFCWALL");
        assert_eq!(simple.args.len(), 8);
        assert_eq!(simple.args[0], StepValue::String("g1".to_owned()));
        assert_eq!(simple.args[1], StepValue::EntityRef(20));
        assert_eq!(
            simple.args[2],
            StepValue::Typed {
                type_name: "IFCLABEL".to_owned(),
                value: Box::new(StepValue::String("Brick".to_owned())),
            }
        );
        assert_eq!(
            simple.args[7],
            StepValue::Binary {
                unused_bits: 4,
                data: vec![0x0A, 0x1F],
            }
        );

        let e20 = index
            .read_entity(&mut cursor, 20, &limits, &mut scratch)?
            .ok_or("missing #20")?;
        let complex = e20.as_complex().ok_or("expected complex entity")?;
        assert_eq!(complex.id, 20);
        assert_eq!(complex.components.len(), 2);
        assert_eq!(
            complex.components[0],
            EntityComponent {
                type_name: "GEOMETRIC_REPRESENTATION_CONTEXT".to_owned(),
                args: vec![StepValue::Integer(3)],
            }
        );
        assert_eq!(
            complex.components[1],
            EntityComponent {
                type_name: "GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT".to_owned(),
                args: vec![StepValue::List(vec![StepValue::EntityRef(10)])],
            }
        );

        assert_eq!(
            index.read_entity(&mut cursor, 999, &limits, &mut scratch)?,
            None
        );

        // parse_simple_entity accepts #10 bytes and rejects #20 complex bytes.
        let raw_10 = index
            .read_entity_bytes(&mut cursor, 10, &mut scratch)?
            .ok_or("raw #10")?;
        assert_eq!(parse_simple_entity(raw_10, &limits)?, *simple);
        let raw_20 = index
            .read_entity_bytes(&mut cursor, 20, &mut scratch)?
            .ok_or("raw #20")?;
        assert!(matches!(
            parse_simple_entity(raw_20, &limits),
            Err(StepError::Syntax { .. })
        ));

        Ok(())
    }

    #[test]
    fn rejects_hostile_nesting_trailing_tokens_and_overflows()
    -> Result<(), Box<dyn std::error::Error>> {
        // Nesting depth enforcement on List, Typed, and Complex wrappers.
        let depth2 = ScanLimits {
            max_nesting_depth: 2,
            ..ScanLimits::default()
        };
        assert!(parse_entity(b"#1=A((1));", &depth2).is_ok());
        assert!(matches!(
            parse_entity(b"#1=A(((1)));", &depth2),
            Err(StepError::LimitExceeded {
                kind: "max_nesting_depth",
                actual: 3,
                limit: 2,
            })
        ));
        assert!(matches!(
            parse_entity(b"#1=A(IFCLABEL((1)));", &depth2),
            Err(StepError::LimitExceeded {
                kind: "max_nesting_depth",
                actual: 3,
                limit: 2,
            })
        ));
        assert!(matches!(
            parse_entity(b"#1=(A(1) B((2)));", &depth2),
            Err(StepError::LimitExceeded {
                kind: "max_nesting_depth",
                actual: 3,
                limit: 2,
            })
        ));

        let limits = ScanLimits::default();
        for bad in [
            b"#1=A(); #2=B();".as_slice(),
            b"#1=A(); extra".as_slice(),
            b"#1=();".as_slice(),
            b"#1=(A(), B());".as_slice(),
            b"#1=A(1,);".as_slice(),
            b"#1=A(IFCLABEL());".as_slice(),
            b"#1=A(IFCLABEL(1, 2));".as_slice(),
            b"#1=A(99999999999999999999999999);".as_slice(),
            b"#1=A(1.0E999);".as_slice(),
            b"#1=A()".as_slice(),
        ] {
            assert!(
                matches!(
                    parse_entity(bad, &limits),
                    Err(StepError::Syntax { .. } | StepError::Truncated { .. })
                ),
                "expected failure for {:?}",
                String::from_utf8_lossy(bad)
            );
        }

        // Trailing token on standalone parse_value.
        assert!(matches!(
            parse_value(b"123 456", &limits),
            Err(StepError::Syntax { .. })
        ));

        // Unescaped huge string expansion in value.
        let small_str = ScanLimits {
            max_string_bytes: 3,
            ..ScanLimits::default()
        };
        assert!(matches!(
            parse_value(b"'\xe9\xe9'", &small_str),
            Err(StepError::LimitExceeded {
                kind: "max_string_bytes",
                ..
            })
        ));

        Ok(())
    }
}
