use crate::lexer::{Lexer, Token, TokenKind, unescape_step_string_with_limit};
use crate::{ScanLimits, StepError};

/// `FILE_DESCRIPTION` entity from the STEP Part 21 `HEADER` section.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FileDescription {
    /// Human-readable model/view description strings.
    pub description: Vec<String>,
    /// Implementation level string (e.g. `"2;1"` or `"4;2"`).
    pub implementation_level: String,
}

/// `FILE_NAME` entity from the STEP Part 21 `HEADER` section.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FileName {
    /// Logical file name string.
    pub name: String,
    /// Creation timestamp string.
    pub time_stamp: String,
    /// List of author names.
    pub author: Vec<String>,
    /// List of organization names.
    pub organization: Vec<String>,
    /// Preprocessor version string.
    pub preprocessor_version: String,
    /// Originating system identifier string.
    pub originating_system: String,
    /// Authorization string.
    pub authorization: String,
}

/// `FILE_SCHEMA` entity from the STEP Part 21 `HEADER` section.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FileSchema {
    /// Schema identifiers (e.g. `["IFC4"]` or `["IFC4X3_ADD2"]`).
    pub schema_identifiers: Vec<String>,
}

/// Parsed metadata from a STEP Part 21 `HEADER` section.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Header {
    /// Parsed `FILE_DESCRIPTION` entity.
    pub file_description: FileDescription,
    /// Parsed `FILE_NAME` entity.
    pub file_name: FileName,
    /// Parsed `FILE_SCHEMA` entity.
    pub file_schema: FileSchema,
}

/// Parses the `HEADER; ... ENDSEC;` section from a STEP Part 21 byte slice.
///
/// Accepts either a full STEP stream beginning with `ISO-10303-21;` or a slice starting
/// directly at `HEADER;`. Enforces `max_header_bytes`, `max_string_bytes`, and `max_nesting_depth`.
pub fn parse_header(bytes: &[u8], limits: &ScanLimits) -> Result<Header, StepError> {
    parse_header_internal(bytes, limits, false).map(|(header, _)| header)
}

pub(crate) fn parse_header_span(
    bytes: &[u8],
    limits: &ScanLimits,
) -> Result<(Header, usize), StepError> {
    parse_header_internal(bytes, limits, true)
}

fn parse_header_internal(
    bytes: &[u8],
    limits: &ScanLimits,
    require_iso_header: bool,
) -> Result<(Header, usize), StepError> {
    let pre_cap_limit = limits.max_header_bytes.saturating_add(64);
    let pre_cap_end = bytes.len().min(pre_cap_limit.saturating_add(1));
    let pre_capped = bytes.len() > pre_cap_limit;
    let mut pre_lexer = Lexer::with_limits(bytes.get(..pre_cap_end).unwrap_or_default(), limits);

    let first = next_pre_token(
        &mut pre_lexer,
        pre_capped,
        pre_cap_end,
        limits.max_header_bytes,
    )?
    .ok_or(StepError::MissingSection {
        section: if require_iso_header {
            "ISO-10303-21"
        } else {
            "HEADER"
        },
    })?;

    let header_tok = if first.kind == TokenKind::IsoHeader {
        let semi = next_pre_token(
            &mut pre_lexer,
            pre_capped,
            pre_cap_end,
            limits.max_header_bytes,
        )?
        .ok_or(StepError::Truncated {
            offset: (first.offset + first.raw.len()) as u64,
            context: "ISO-10303-21;",
        })?;
        if semi.kind != TokenKind::Semi {
            return Err(StepError::Syntax {
                offset: semi.offset as u64,
                detail: "expected ';' after 'ISO-10303-21'",
            });
        }
        next_pre_token(
            &mut pre_lexer,
            pre_capped,
            pre_cap_end,
            limits.max_header_bytes,
        )?
        .ok_or(StepError::MissingSection { section: "HEADER" })?
    } else if require_iso_header {
        return Err(StepError::MissingSection {
            section: "ISO-10303-21",
        });
    } else {
        first
    };

    if header_tok.kind != TokenKind::Header {
        return Err(StepError::MissingSection { section: "HEADER" });
    }
    let hdr_start = header_tok.offset;
    let hdr_cap_end = bytes.len().min(
        hdr_start
            .saturating_add(limits.max_header_bytes)
            .saturating_add(1),
    );
    let capped = bytes.len() > hdr_start.saturating_add(limits.max_header_bytes);
    let hdr_slice = bytes.get(hdr_start..hdr_cap_end).unwrap_or_default();

    let mut cursor = HeaderCursor {
        lexer: Lexer::with_limits(hdr_slice, limits),
        hdr_start,
        max_header_bytes: limits.max_header_bytes,
        max_string_bytes: limits.max_string_bytes,
        capped,
        depth: 0,
        max_nesting_depth: limits.max_nesting_depth,
    };

    // Consume `HEADER` and `;` within the `max_header_bytes` budget.
    cursor.expect(TokenKind::Header, "expected 'HEADER'")?;
    cursor.expect(TokenKind::Semi, "expected ';' after 'HEADER'")?;

    let mut file_description = None;
    let mut file_name = None;
    let mut file_schema = None;

    loop {
        let tok = cursor.next_required("HEADER section")?;
        match tok.kind {
            TokenKind::EndSec => {
                let semi = cursor.expect(TokenKind::Semi, "expected ';' after 'ENDSEC'")?;
                let end_offset = semi.offset + semi.raw.len();
                let header = Header {
                    file_description: file_description.ok_or(StepError::MissingSection {
                        section: "FILE_DESCRIPTION",
                    })?,
                    file_name: file_name.ok_or(StepError::MissingSection {
                        section: "FILE_NAME",
                    })?,
                    file_schema: file_schema.ok_or(StepError::MissingSection {
                        section: "FILE_SCHEMA",
                    })?,
                };
                return Ok((header, end_offset));
            }
            TokenKind::Keyword => match tok.raw {
                b"FILE_DESCRIPTION" => {
                    if file_description.is_some() {
                        return Err(StepError::Syntax {
                            offset: tok.offset as u64,
                            detail: "duplicate FILE_DESCRIPTION in HEADER",
                        });
                    }
                    file_description = Some(parse_file_description(&mut cursor)?);
                }
                b"FILE_NAME" => {
                    if file_name.is_some() {
                        return Err(StepError::Syntax {
                            offset: tok.offset as u64,
                            detail: "duplicate FILE_NAME in HEADER",
                        });
                    }
                    file_name = Some(parse_file_name(&mut cursor)?);
                }
                b"FILE_SCHEMA" => {
                    if file_schema.is_some() {
                        return Err(StepError::Syntax {
                            offset: tok.offset as u64,
                            detail: "duplicate FILE_SCHEMA in HEADER",
                        });
                    }
                    file_schema = Some(parse_file_schema(&mut cursor)?);
                }
                _ => {
                    cursor.skip_header_entity_args()?;
                }
            },
            _ => {
                return Err(StepError::Syntax {
                    offset: tok.offset as u64,
                    detail: "unexpected token in HEADER section",
                });
            }
        }
    }
}

fn parse_file_description(cursor: &mut HeaderCursor<'_>) -> Result<FileDescription, StepError> {
    cursor.open_paren()?;
    let description = cursor.expect_string_list()?;
    cursor.expect(TokenKind::Comma, "expected ',' in FILE_DESCRIPTION")?;
    let implementation_level = cursor.expect_string()?;
    cursor.close_paren()?;
    cursor.expect(TokenKind::Semi, "expected ';' after FILE_DESCRIPTION")?;
    Ok(FileDescription {
        description,
        implementation_level,
    })
}

fn parse_file_name(cursor: &mut HeaderCursor<'_>) -> Result<FileName, StepError> {
    cursor.open_paren()?;
    let name = cursor.expect_string()?;
    cursor.expect(TokenKind::Comma, "expected ',' after FILE_NAME name")?;
    let time_stamp = cursor.expect_string()?;
    cursor.expect(TokenKind::Comma, "expected ',' after FILE_NAME time_stamp")?;
    let author = cursor.expect_string_list()?;
    cursor.expect(TokenKind::Comma, "expected ',' after FILE_NAME author")?;
    let organization = cursor.expect_string_list()?;
    cursor.expect(
        TokenKind::Comma,
        "expected ',' after FILE_NAME organization",
    )?;
    let preprocessor_version = cursor.expect_string()?;
    cursor.expect(
        TokenKind::Comma,
        "expected ',' after FILE_NAME preprocessor_version",
    )?;
    let originating_system = cursor.expect_string()?;
    cursor.expect(
        TokenKind::Comma,
        "expected ',' after FILE_NAME originating_system",
    )?;
    let authorization = cursor.expect_string()?;
    cursor.close_paren()?;
    cursor.expect(TokenKind::Semi, "expected ';' after FILE_NAME")?;
    Ok(FileName {
        name,
        time_stamp,
        author,
        organization,
        preprocessor_version,
        originating_system,
        authorization,
    })
}

fn parse_file_schema(cursor: &mut HeaderCursor<'_>) -> Result<FileSchema, StepError> {
    cursor.open_paren()?;
    let schema_identifiers = cursor.expect_string_list()?;
    cursor.close_paren()?;
    cursor.expect(TokenKind::Semi, "expected ';' after FILE_SCHEMA")?;
    Ok(FileSchema { schema_identifiers })
}

struct HeaderCursor<'a> {
    lexer: Lexer<'a>,
    hdr_start: usize,
    max_header_bytes: usize,
    max_string_bytes: usize,
    capped: bool,
    depth: usize,
    max_nesting_depth: usize,
}

impl<'a> HeaderCursor<'a> {
    fn next_required(&mut self, context: &'static str) -> Result<Token<'a>, StepError> {
        match self.lexer.next_token() {
            Ok(Some(mut tok)) => {
                let rel_end = tok.offset + tok.raw.len();
                if rel_end > self.max_header_bytes {
                    return Err(StepError::LimitExceeded {
                        kind: "max_header_bytes",
                        actual: rel_end as u64,
                        limit: self.max_header_bytes as u64,
                    });
                }
                tok.offset += self.hdr_start;
                Ok(tok)
            }
            Ok(None) => {
                if self.capped {
                    Err(StepError::LimitExceeded {
                        kind: "max_header_bytes",
                        actual: self.max_header_bytes.saturating_add(1) as u64,
                        limit: self.max_header_bytes as u64,
                    })
                } else {
                    Err(StepError::Truncated {
                        offset: (self.hdr_start + self.lexer.offset()) as u64,
                        context,
                    })
                }
            }
            Err(StepError::Truncated { offset, context }) => {
                if self.capped {
                    Err(StepError::LimitExceeded {
                        kind: "max_header_bytes",
                        actual: self.max_header_bytes.saturating_add(1) as u64,
                        limit: self.max_header_bytes as u64,
                    })
                } else {
                    Err(StepError::Truncated {
                        offset: self.hdr_start as u64 + offset,
                        context,
                    })
                }
            }
            Err(StepError::Syntax { offset, detail }) => Err(StepError::Syntax {
                offset: self.hdr_start as u64 + offset,
                detail,
            }),
            Err(other) => Err(other),
        }
    }

    fn expect(
        &mut self,
        expected: TokenKind,
        detail: &'static str,
    ) -> Result<Token<'a>, StepError> {
        let tok = self.next_required(detail)?;
        if tok.kind != expected {
            return Err(StepError::Syntax {
                offset: tok.offset as u64,
                detail,
            });
        }
        Ok(tok)
    }

    fn open_paren(&mut self) -> Result<(), StepError> {
        self.expect(TokenKind::LParen, "expected '('")?;
        self.increment_depth()
    }

    fn increment_depth(&mut self) -> Result<(), StepError> {
        self.depth += 1;
        if self.depth > self.max_nesting_depth {
            return Err(StepError::LimitExceeded {
                kind: "max_nesting_depth",
                actual: self.depth as u64,
                limit: self.max_nesting_depth as u64,
            });
        }
        Ok(())
    }

    fn close_paren(&mut self) -> Result<(), StepError> {
        let tok = self.expect(TokenKind::RParen, "expected ')'")?;
        if self.depth == 0 {
            return Err(StepError::Syntax {
                offset: tok.offset as u64,
                detail: "unmatched ')' in HEADER",
            });
        }
        self.depth -= 1;
        Ok(())
    }

    fn expect_string(&mut self) -> Result<String, StepError> {
        let tok = self.expect(TokenKind::String, "expected string literal in HEADER")?;
        decode_header_string(tok, self.max_string_bytes)
    }

    fn expect_string_list(&mut self) -> Result<Vec<String>, StepError> {
        self.open_paren()?;
        let mut items = Vec::new();
        let first = self.next_required("HEADER string list")?;
        match first.kind {
            TokenKind::RParen => {
                self.depth -= 1;
                return Ok(items);
            }
            TokenKind::String => {
                items.push(decode_header_string(first, self.max_string_bytes)?);
            }
            _ => {
                return Err(StepError::Syntax {
                    offset: first.offset as u64,
                    detail: "expected string literal or ')' in HEADER list",
                });
            }
        }

        loop {
            let sep = self.next_required("HEADER string list")?;
            match sep.kind {
                TokenKind::Comma => {
                    items.push(self.expect_string()?);
                }
                TokenKind::RParen => {
                    self.depth -= 1;
                    return Ok(items);
                }
                _ => {
                    return Err(StepError::Syntax {
                        offset: sep.offset as u64,
                        detail: "expected ',' or ')' in HEADER string list",
                    });
                }
            }
        }
    }

    fn skip_header_entity_args(&mut self) -> Result<(), StepError> {
        self.open_paren()?;
        let start_depth = self.depth - 1;
        while self.depth > start_depth {
            let tok = self.next_required("HEADER optional entity")?;
            match tok.kind {
                TokenKind::LParen => self.increment_depth()?,
                TokenKind::RParen => self.depth -= 1,
                TokenKind::IsoHeader
                | TokenKind::Header
                | TokenKind::Data
                | TokenKind::EndSec
                | TokenKind::IsoEnd
                | TokenKind::Semi
                | TokenKind::Equals => {
                    return Err(StepError::Syntax {
                        offset: tok.offset as u64,
                        detail: "unexpected delimiter inside HEADER entity arguments",
                    });
                }
                _ => {}
            }
        }
        self.expect(TokenKind::Semi, "expected ';' after optional HEADER entity")?;
        Ok(())
    }
}

fn next_pre_token<'a>(
    lexer: &mut Lexer<'a>,
    pre_capped: bool,
    pre_cap_end: usize,
    max_header_bytes: usize,
) -> Result<Option<Token<'a>>, StepError> {
    match lexer.next_token() {
        Ok(Some(tok)) => Ok(Some(tok)),
        Ok(None) | Err(StepError::Truncated { .. }) if pre_capped => {
            Err(StepError::LimitExceeded {
                kind: "max_header_bytes",
                actual: pre_cap_end as u64,
                limit: max_header_bytes as u64,
            })
        }
        Ok(None) => Ok(None),
        Err(err) => Err(err),
    }
}

fn decode_header_string(tok: Token<'_>, max_string_bytes: usize) -> Result<String, StepError> {
    let inner = tok.string_inner().ok_or(StepError::Syntax {
        offset: tok.offset as u64,
        detail: "expected string literal",
    })?;
    unescape_step_string_with_limit(inner, max_string_bytes).map_err(|err| match err {
        StepError::Syntax { offset, detail } => StepError::Syntax {
            offset: tok.offset as u64 + offset,
            detail,
        },
        other => other,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_standard_and_ed3_header_entities() -> Result<(), Box<dyn std::error::Error>> {
        let step = concat!(
            "ISO-10303-21;\n",
            "HEADER;\n",
            "/* 'not string' */\n",
            "FILE_DESCRIPTION(('ViewDefinition [CoordinationView]', 'a''b'), '2;1');\n",
            "FILE_NAME('model.ifc', '2026-01-01T00:00:00', ('Alice', 'Bob'), ('Org'), ",
            "'Pre', 'Orig', '/*not comment*/');\n",
            "FILE_SCHEMA(('IFC4X3_ADD2'));\n",
            "FILE_POPULATION(.IDENTITY., 'IFC4X3_ADD2', $);\n",
            "SECTION_LANGUAGE('en');\n",
            "SECTION_CONTEXT(('sec1'), ('ctx'));\n",
            "!USER_HEADER('x', (1, 2, (3)));\n",
            "ENDSEC;\n",
            "DATA;\n",
            "#1=IFCWALL();\n",
            "ENDSEC;\n",
            "END-ISO-10303-21;\n",
        );

        let hdr = parse_header(step.as_bytes(), &ScanLimits::default())?;
        assert_eq!(
            hdr.file_description,
            FileDescription {
                description: vec![
                    "ViewDefinition [CoordinationView]".to_owned(),
                    "a'b".to_owned()
                ],
                implementation_level: "2;1".to_owned(),
            }
        );
        assert_eq!(hdr.file_name.name, "model.ifc");
        assert_eq!(hdr.file_name.time_stamp, "2026-01-01T00:00:00");
        assert_eq!(hdr.file_name.author, vec!["Alice", "Bob"]);
        assert_eq!(hdr.file_name.organization, vec!["Org"]);
        assert_eq!(hdr.file_name.preprocessor_version, "Pre");
        assert_eq!(hdr.file_name.originating_system, "Orig");
        assert_eq!(hdr.file_name.authorization, "/*not comment*/");
        assert_eq!(hdr.file_schema.schema_identifiers, vec!["IFC4X3_ADD2"]);

        // Also accepts a slice starting directly at `HEADER;`.
        let start_at_hdr = step.find("HEADER;").ok_or("missing HEADER;")?;
        let hdr2 = parse_header(&step.as_bytes()[start_at_hdr..], &ScanLimits::default())?;
        assert_eq!(hdr, hdr2);
        Ok(())
    }

    #[test]
    fn enforces_header_limits_and_required_sections() -> Result<(), Box<dyn std::error::Error>> {
        let valid = concat!(
            "ISO-10303-21;\n",
            "HEADER;\n",
            "FILE_DESCRIPTION(('d'), '2;1');\n",
            "FILE_NAME('n', 't', (), (), 'p', 'o', 'a');\n",
            "FILE_SCHEMA(('IFC4'));\n",
            "ENDSEC;\n",
        );

        // max_header_bytes rejection.
        let limits = ScanLimits {
            max_header_bytes: 32,
            ..Default::default()
        };
        let err = parse_header(valid.as_bytes(), &limits)
            .err()
            .ok_or("expected max_header_bytes")?;
        assert!(matches!(
            err,
            StepError::LimitExceeded {
                kind: "max_header_bytes",
                limit: 32,
                ..
            }
        ));

        // max_nesting_depth rejection (FILE_DESCRIPTION(('d'), ...) reaches depth 2).
        let depth_limits = ScanLimits {
            max_nesting_depth: 1,
            ..Default::default()
        };
        let err = parse_header(valid.as_bytes(), &depth_limits)
            .err()
            .ok_or("expected max_nesting_depth")?;
        assert!(matches!(
            err,
            StepError::LimitExceeded {
                kind: "max_nesting_depth",
                actual: 2,
                limit: 1,
            }
        ));

        // Missing FILE_SCHEMA.
        let missing_schema = concat!(
            "HEADER;\n",
            "FILE_DESCRIPTION(('d'), '2;1');\n",
            "FILE_NAME('n', 't', ('a'), ('o'), 'p', 'o', 'a');\n",
            "ENDSEC;\n",
        );
        let err = parse_header(missing_schema.as_bytes(), &ScanLimits::default())
            .err()
            .ok_or("expected MissingSection")?;
        assert!(matches!(
            err,
            StepError::MissingSection {
                section: "FILE_SCHEMA"
            }
        ));

        // Missing HEADER.
        let err = parse_header(b"ISO-10303-21; DATA; ENDSEC;", &ScanLimits::default())
            .err()
            .ok_or("expected MissingSection")?;
        assert!(matches!(
            err,
            StepError::MissingSection { section: "HEADER" }
        ));

        // Truncated header.
        let err = parse_header(
            b"HEADER; FILE_DESCRIPTION(('d'), '2;1');",
            &ScanLimits::default(),
        )
        .err()
        .ok_or("expected Truncated")?;
        assert!(matches!(err, StepError::Truncated { .. }));

        Ok(())
    }
}
