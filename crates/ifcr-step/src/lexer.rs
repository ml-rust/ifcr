use crate::{ScanLimits, StepError};

/// Token kinds produced by the zero-allocation STEP Part 21 [`Lexer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    /// Opening `ISO-10303-21` header marker.
    IsoHeader,
    /// `HEADER` section keyword.
    Header,
    /// `DATA` section keyword.
    Data,
    /// `ENDSEC` section terminator keyword.
    EndSec,
    /// Closing `END-ISO-10303-21` exchange structure terminator.
    IsoEnd,
    /// Entity instance reference `#123`.
    EntityRef,
    /// STEP type or user-defined keyword (`IFCWALL`, `FILE_NAME`, `!CUSTOM`).
    Keyword,
    /// Enumeration literal (`.TRUE.`, `.USERDEFINED.`).
    Enum,
    /// Single-quoted STEP string literal (`'a''b'`).
    String,
    /// Double-quoted STEP binary literal (`"0A1F"`).
    Binary,
    /// Signed or unsigned integer literal.
    Integer,
    /// Floating-point literal (`1.`, `3.14`, `-2.5E-3`).
    Real,
    /// Omitted optional attribute value `$`.
    Unset,
    /// Derived attribute marker `*`.
    Derived,
    /// Left parenthesis `(`.
    LParen,
    /// Right parenthesis `)`.
    RParen,
    /// Comma separator `,`.
    Comma,
    /// Statement terminator `;`.
    Semi,
    /// Entity assignment operator `=`.
    Equals,
}

/// Zero-allocation STEP Part 21 token referencing the input byte slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token<'a> {
    /// Lexical category of this token.
    pub kind: TokenKind,
    /// Raw byte slice of this token in the source input.
    pub raw: &'a [u8],
    /// Byte offset of the first byte of this token in the source input.
    pub offset: usize,
}

impl<'a> Token<'a> {
    #[inline]
    fn inner_bytes(&self, expected: TokenKind) -> Option<&'a [u8]> {
        if self.kind == expected && self.raw.len() >= 2 {
            self.raw.get(1..self.raw.len() - 1)
        } else {
            None
        }
    }

    /// Returns the inner bytes of a [`TokenKind::String`] token without outer single quotes.
    #[must_use]
    pub fn string_inner(&self) -> Option<&'a [u8]> {
        self.inner_bytes(TokenKind::String)
    }

    /// Returns the inner bytes of a [`TokenKind::Binary`] token without outer double quotes.
    #[must_use]
    pub fn binary_inner(&self) -> Option<&'a [u8]> {
        self.inner_bytes(TokenKind::Binary)
    }

    /// Returns the inner bytes of a [`TokenKind::Enum`] token without outer dots.
    #[must_use]
    pub fn enum_name(&self) -> Option<&'a [u8]> {
        self.inner_bytes(TokenKind::Enum)
    }

    /// Parses the numeric identifier of a [`TokenKind::EntityRef`] token (`#42` -> `42`).
    pub fn entity_id(&self) -> Result<u64, StepError> {
        if self.kind != TokenKind::EntityRef {
            return Err(StepError::Syntax {
                offset: self.offset as u64,
                detail: "expected entity reference token",
            });
        }
        let digits = self.raw.get(1..).ok_or(StepError::Syntax {
            offset: self.offset as u64,
            detail: "expected digits after '#' in entity reference",
        })?;
        parse_u64_ascii(digits, self.offset as u64)
    }
}

/// Zero-allocation streaming lexer over an ISO 10303-21 byte slice.
#[derive(Debug, Clone)]
pub struct Lexer<'a> {
    input: &'a [u8],
    pos: usize,
    max_string_bytes: usize,
}

impl<'a> Lexer<'a> {
    /// Creates a new lexer over `input` using [`ScanLimits::default`] string caps.
    #[must_use]
    pub fn new(input: &'a [u8]) -> Self {
        Self {
            input,
            pos: 0,
            max_string_bytes: ScanLimits::default().max_string_bytes,
        }
    }

    /// Creates a new lexer over `input` enforcing `max_string_bytes` per string token.
    #[must_use]
    pub fn with_max_string_bytes(input: &'a [u8], max_string_bytes: usize) -> Self {
        Self {
            input,
            pos: 0,
            max_string_bytes,
        }
    }

    /// Creates a new lexer over `input` using limits from `limits`.
    #[must_use]
    pub fn with_limits(input: &'a [u8], limits: &ScanLimits) -> Self {
        Self::with_max_string_bytes(input, limits.max_string_bytes)
    }

    /// Returns the current byte cursor offset within `input`.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.pos
    }

    /// Returns the unconsumed tail slice of `input`.
    #[must_use]
    pub fn remaining(&self) -> &'a [u8] {
        self.input.get(self.pos..).unwrap_or_default()
    }

    /// Reads and returns the next token, or `Ok(None)` at EOF.
    pub fn next_token(&mut self) -> Result<Option<Token<'a>>, StepError> {
        if self.pos == 0 && self.input.starts_with(b"\xEF\xBB\xBF") {
            self.pos = 3;
        }
        self.pos = skip_ws_and_comments(self.input, self.pos)?;
        let Some(&first) = self.input.get(self.pos) else {
            return Ok(None);
        };

        let start = self.pos;
        match first {
            b'(' => self.single_byte_token(TokenKind::LParen),
            b')' => self.single_byte_token(TokenKind::RParen),
            b',' => self.single_byte_token(TokenKind::Comma),
            b';' => self.single_byte_token(TokenKind::Semi),
            b'=' => self.single_byte_token(TokenKind::Equals),
            b'$' => self.single_byte_token(TokenKind::Unset),
            b'*' => {
                if self.input.get(start + 1) == Some(&b'/') {
                    return Err(StepError::Syntax {
                        offset: start as u64,
                        detail: "unexpected '*/' outside comment",
                    });
                }
                self.single_byte_token(TokenKind::Derived)
            }
            b'\'' => self.lex_string(),
            b'"' => self.lex_binary(),
            b'#' => self.lex_entity_ref(),
            b'.' => self.lex_enum(),
            b'+' | b'-' | b'0'..=b'9' => self.lex_number(),
            b'!' => self.lex_user_keyword(),
            b if b.is_ascii_alphabetic() || b == b'_' => self.lex_keyword(),
            _ => Err(StepError::Syntax {
                offset: start as u64,
                detail: "unexpected byte in STEP stream",
            }),
        }
    }

    fn single_byte_token(&mut self, kind: TokenKind) -> Result<Option<Token<'a>>, StepError> {
        let start = self.pos;
        let end = start + 1;
        let raw = self.input.get(start..end).ok_or(StepError::Truncated {
            offset: start as u64,
            context: "STEP token",
        })?;
        self.pos = end;
        Ok(Some(Token {
            kind,
            raw,
            offset: start,
        }))
    }

    fn lex_string(&mut self) -> Result<Option<Token<'a>>, StepError> {
        let start = self.pos;
        let inner_start = start + 1;
        let mut i = inner_start;

        loop {
            match self.input.get(i) {
                Some(&b'\'') => {
                    if self.input.get(i + 1) == Some(&b'\'') {
                        i += 2;
                        check_max_string_bytes(i - inner_start, self.max_string_bytes)?;
                    } else {
                        check_max_string_bytes(i - inner_start, self.max_string_bytes)?;
                        let end = i + 1;
                        let raw = self.input.get(start..end).ok_or(StepError::Truncated {
                            offset: start as u64,
                            context: "STEP string literal",
                        })?;
                        self.pos = end;
                        return Ok(Some(Token {
                            kind: TokenKind::String,
                            raw,
                            offset: start,
                        }));
                    }
                }
                Some(_) => {
                    i += 1;
                    check_max_string_bytes(i - inner_start, self.max_string_bytes)?;
                }
                None => {
                    return Err(StepError::Truncated {
                        offset: start as u64,
                        context: "STEP string literal",
                    });
                }
            }
        }
    }

    fn lex_binary(&mut self) -> Result<Option<Token<'a>>, StepError> {
        let start = self.pos;
        let inner_start = start + 1;
        let mut i = inner_start;

        loop {
            match self.input.get(i) {
                Some(&b'"') => {
                    let inner_len = i - inner_start;
                    check_max_string_bytes(inner_len, self.max_string_bytes)?;
                    if inner_len == 0 {
                        return Err(StepError::Syntax {
                            offset: start as u64,
                            detail: "empty STEP binary literal",
                        });
                    }
                    if inner_len == 1 && self.input.get(inner_start) != Some(&b'0') {
                        return Err(StepError::Syntax {
                            offset: start as u64,
                            detail: "non-zero unused bits in STEP binary literal require hex digits",
                        });
                    }
                    let end = i + 1;
                    let raw = self.input.get(start..end).ok_or(StepError::Truncated {
                        offset: start as u64,
                        context: "STEP binary literal",
                    })?;
                    self.pos = end;
                    return Ok(Some(Token {
                        kind: TokenKind::Binary,
                        raw,
                        offset: start,
                    }));
                }
                Some(&b) => {
                    if i == inner_start {
                        if !matches!(b, b'0'..=b'3') {
                            return Err(StepError::Syntax {
                                offset: i as u64,
                                detail: "expected unused-bits digit '0'..'3' in STEP binary literal",
                            });
                        }
                    } else if !b.is_ascii_hexdigit() {
                        return Err(StepError::Syntax {
                            offset: i as u64,
                            detail: "invalid hex digit in STEP binary literal",
                        });
                    }
                    i += 1;
                    check_max_string_bytes(i - inner_start, self.max_string_bytes)?;
                }
                None => {
                    return Err(StepError::Truncated {
                        offset: start as u64,
                        context: "STEP binary literal",
                    });
                }
            }
        }
    }

    fn lex_entity_ref(&mut self) -> Result<Option<Token<'a>>, StepError> {
        let start = self.pos;
        let mut i = start + 1;
        match self.input.get(i) {
            Some(b) if b.is_ascii_digit() => {}
            Some(_) => {
                return Err(StepError::Syntax {
                    offset: start as u64,
                    detail: "expected digits after '#' in entity reference",
                });
            }
            None => {
                return Err(StepError::Truncated {
                    offset: start as u64,
                    context: "STEP entity reference",
                });
            }
        }

        while self.input.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        if self
            .input
            .get(i)
            .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
        {
            return Err(StepError::Syntax {
                offset: i as u64,
                detail: "unexpected identifier character after entity reference",
            });
        }

        let raw = self.input.get(start..i).ok_or(StepError::Truncated {
            offset: start as u64,
            context: "STEP entity reference",
        })?;
        self.pos = i;
        Ok(Some(Token {
            kind: TokenKind::EntityRef,
            raw,
            offset: start,
        }))
    }

    fn lex_enum(&mut self) -> Result<Option<Token<'a>>, StepError> {
        let start = self.pos;
        let mut i = start + 1;
        match self.input.get(i) {
            Some(b) if b.is_ascii_alphabetic() || *b == b'_' => {
                i += 1;
            }
            Some(_) => {
                return Err(StepError::Syntax {
                    offset: start as u64,
                    detail: "expected identifier inside enumeration literal",
                });
            }
            None => {
                return Err(StepError::Truncated {
                    offset: start as u64,
                    context: "STEP enumeration literal",
                });
            }
        }

        while self
            .input
            .get(i)
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        {
            i += 1;
        }

        match self.input.get(i) {
            Some(&b'.') => i += 1,
            Some(_) => {
                return Err(StepError::Syntax {
                    offset: i as u64,
                    detail: "expected closing '.' in enumeration literal",
                });
            }
            None => {
                return Err(StepError::Truncated {
                    offset: start as u64,
                    context: "STEP enumeration literal",
                });
            }
        }

        let raw = self.input.get(start..i).ok_or(StepError::Truncated {
            offset: start as u64,
            context: "STEP enumeration literal",
        })?;
        self.pos = i;
        Ok(Some(Token {
            kind: TokenKind::Enum,
            raw,
            offset: start,
        }))
    }

    fn lex_number(&mut self) -> Result<Option<Token<'a>>, StepError> {
        let start = self.pos;
        let mut i = start;
        if matches!(self.input.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        match self.input.get(i) {
            Some(b) if b.is_ascii_digit() => {}
            Some(_) => {
                return Err(StepError::Syntax {
                    offset: start as u64,
                    detail: "expected digit after sign in numeric literal",
                });
            }
            None => {
                return Err(StepError::Truncated {
                    offset: start as u64,
                    context: "STEP numeric literal",
                });
            }
        }
        while self.input.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }

        let kind = if self.input.get(i) == Some(&b'.') {
            i += 1;
            while self.input.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
            if matches!(self.input.get(i), Some(b'e' | b'E')) {
                i += 1;
                if matches!(self.input.get(i), Some(b'+' | b'-')) {
                    i += 1;
                }
                match self.input.get(i) {
                    Some(b) if b.is_ascii_digit() => {}
                    Some(_) => {
                        return Err(StepError::Syntax {
                            offset: i as u64,
                            detail: "expected digit in real exponent",
                        });
                    }
                    None => {
                        return Err(StepError::Truncated {
                            offset: start as u64,
                            context: "STEP real exponent",
                        });
                    }
                }
                while self.input.get(i).is_some_and(u8::is_ascii_digit) {
                    i += 1;
                }
            }
            if self
                .input
                .get(i)
                .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_' || *b == b'.')
            {
                return Err(StepError::Syntax {
                    offset: i as u64,
                    detail: "unexpected trailing character in real literal",
                });
            }
            TokenKind::Real
        } else {
            if self
                .input
                .get(i)
                .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
            {
                return Err(StepError::Syntax {
                    offset: i as u64,
                    detail: "unexpected trailing character in integer literal",
                });
            }
            TokenKind::Integer
        };

        let raw = self.input.get(start..i).ok_or(StepError::Truncated {
            offset: start as u64,
            context: "STEP numeric literal",
        })?;
        self.pos = i;
        Ok(Some(Token {
            kind,
            raw,
            offset: start,
        }))
    }

    fn lex_user_keyword(&mut self) -> Result<Option<Token<'a>>, StepError> {
        let start = self.pos;
        let mut i = start + 1;
        match self.input.get(i) {
            Some(b) if b.is_ascii_alphabetic() || *b == b'_' => {
                i += 1;
            }
            Some(_) => {
                return Err(StepError::Syntax {
                    offset: start as u64,
                    detail: "expected keyword identifier after '!'",
                });
            }
            None => {
                return Err(StepError::Truncated {
                    offset: start as u64,
                    context: "STEP user-defined keyword",
                });
            }
        }
        while self
            .input
            .get(i)
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        {
            i += 1;
        }
        let raw = self.input.get(start..i).ok_or(StepError::Truncated {
            offset: start as u64,
            context: "STEP user-defined keyword",
        })?;
        self.pos = i;
        Ok(Some(Token {
            kind: TokenKind::Keyword,
            raw,
            offset: start,
        }))
    }

    fn lex_keyword(&mut self) -> Result<Option<Token<'a>>, StepError> {
        let start = self.pos;
        let tail = self.input.get(start..).unwrap_or_default();

        if let Some((special_len, kind)) = match_exchange_marker(tail) {
            let end = start + special_len;
            let raw = self.input.get(start..end).ok_or(StepError::Truncated {
                offset: start as u64,
                context: "STEP section marker",
            })?;
            self.pos = end;
            return Ok(Some(Token {
                kind,
                raw,
                offset: start,
            }));
        }

        let mut i = start + 1;
        while self
            .input
            .get(i)
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        {
            i += 1;
        }
        let raw = self.input.get(start..i).ok_or(StepError::Truncated {
            offset: start as u64,
            context: "STEP keyword",
        })?;
        let kind = match raw {
            b"HEADER" => TokenKind::Header,
            b"DATA" => TokenKind::Data,
            b"ENDSEC" => TokenKind::EndSec,
            _ => TokenKind::Keyword,
        };
        self.pos = i;
        Ok(Some(Token {
            kind,
            raw,
            offset: start,
        }))
    }
}

impl<'a> Iterator for Lexer<'a> {
    type Item = Result<Token<'a>, StepError>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.next_token() {
            Ok(Some(tok)) => Some(Ok(tok)),
            Ok(None) => None,
            Err(err) => {
                self.pos = self.input.len();
                Some(Err(err))
            }
        }
    }
}

pub(crate) fn match_exchange_marker(tail: &[u8]) -> Option<(usize, TokenKind)> {
    const ISO_HEADER: &[u8] = b"ISO-10303-21";
    const ISO_END: &[u8] = b"END-ISO-10303-21";

    if tail.starts_with(ISO_HEADER) && !is_marker_continuation(tail.get(ISO_HEADER.len())) {
        return Some((ISO_HEADER.len(), TokenKind::IsoHeader));
    }
    if tail.starts_with(ISO_END) && !is_marker_continuation(tail.get(ISO_END.len())) {
        return Some((ISO_END.len(), TokenKind::IsoEnd));
    }
    None
}

#[inline]
fn is_marker_continuation(next: Option<&u8>) -> bool {
    next.is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
}

/// Unescapes ISO 10303-21 STEP string directives and validates UTF-8 or ISO-8859-1 bytes,
/// enforcing [`ScanLimits::default`] `max_string_bytes` on the decoded output.
pub fn unescape_step_string(raw_inner: &[u8]) -> Result<String, StepError> {
    unescape_step_string_with_limit(raw_inner, ScanLimits::default().max_string_bytes)
}

/// Unescapes ISO 10303-21 STEP string directives and enforces `max_bytes` on decoded UTF-8 length.
///
/// Supports `''` quotes, `\P<A..I>\` ISO 8859-1..9 code-page shifts, `\S\<byte>`, `\X\<hh>`,
/// `\X2\<4*N hex>\X0\` (UTF-16BE including surrogate pairs), `\X4\<8*N hex>\X0\` (UTF-32BE),
/// `\N\` (`\n`), and `\F\` (`\x0C`), as well as raw UTF-8 and ISO-8859-1 fallback.
pub fn unescape_step_string_with_limit(
    raw_inner: &[u8],
    max_bytes: usize,
) -> Result<String, StepError> {
    if !raw_inner.contains(&b'\'') && !raw_inner.contains(&b'\\') {
        if let Ok(utf8) = std::str::from_utf8(raw_inner) {
            if utf8.len() > max_bytes {
                return Err(StepError::LimitExceeded {
                    kind: "max_string_bytes",
                    actual: utf8.len() as u64,
                    limit: max_bytes as u64,
                });
            }
            return Ok(utf8.to_owned());
        }
        let mut out = String::with_capacity(raw_inner.len().min(max_bytes).min(64 * 1024));
        decode_latin1_into(raw_inner, 0, &mut out, max_bytes)?;
        return Ok(out);
    }

    let mut out = String::with_capacity(raw_inner.len().min(max_bytes).min(64 * 1024));
    let mut active_page: u8 = 1;
    let mut i = 0usize;
    let mut lit_start = 0usize;

    while let Some(&b) = raw_inner.get(i) {
        if b != b'\'' && b != b'\\' {
            i += 1;
            continue;
        }
        if i > lit_start {
            let run = raw_inner.get(lit_start..i).unwrap_or_default();
            flush_literal_run(run, lit_start, &mut out, max_bytes)?;
        }

        if b == b'\'' {
            if raw_inner.get(i + 1) == Some(&b'\'') {
                push_char_checked(&mut out, '\'', max_bytes)?;
                i += 2;
            } else {
                return Err(StepError::Syntax {
                    offset: i as u64,
                    detail: "unescaped single quote inside STEP string",
                });
            }
        } else {
            i = decode_escape_directive(raw_inner, i, &mut active_page, &mut out, max_bytes)?;
        }
        lit_start = i;
    }

    if lit_start < raw_inner.len() {
        let run = raw_inner.get(lit_start..).unwrap_or_default();
        flush_literal_run(run, lit_start, &mut out, max_bytes)?;
    }
    Ok(out)
}

fn decode_escape_directive(
    raw: &[u8],
    pos: usize,
    active_page: &mut u8,
    out: &mut String,
    max_bytes: usize,
) -> Result<usize, StepError> {
    let Some(&kind) = raw.get(pos + 1) else {
        return Err(StepError::Syntax {
            offset: pos as u64,
            detail: "trailing '\\' in STEP string escape",
        });
    };
    match kind {
        b'N' => {
            if raw.get(pos + 2) != Some(&b'\\') {
                return Err(StepError::Syntax {
                    offset: pos as u64,
                    detail: "malformed \\N\\ escape in STEP string",
                });
            }
            push_char_checked(out, '\n', max_bytes)?;
            Ok(pos + 3)
        }
        b'F' => {
            if raw.get(pos + 2) != Some(&b'\\') {
                return Err(StepError::Syntax {
                    offset: pos as u64,
                    detail: "malformed \\F\\ escape in STEP string",
                });
            }
            push_char_checked(out, '\x0C', max_bytes)?;
            Ok(pos + 3)
        }
        b'P' => {
            let Some(&page) = raw.get(pos + 2) else {
                return Err(StepError::Syntax {
                    offset: pos as u64,
                    detail: "unclosed \\P\\ code page escape in STEP string",
                });
            };
            if !matches!(page, b'A'..=b'I') {
                return Err(StepError::Syntax {
                    offset: (pos + 2) as u64,
                    detail: "invalid ISO 8859 code page letter in \\P\\ escape",
                });
            }
            if raw.get(pos + 3) != Some(&b'\\') {
                return Err(StepError::Syntax {
                    offset: pos as u64,
                    detail: "unclosed \\P\\ code page escape in STEP string",
                });
            }
            *active_page = page - b'A' + 1;
            Ok(pos + 4)
        }
        b'S' => {
            if raw.get(pos + 2) != Some(&b'\\') {
                return Err(StepError::Syntax {
                    offset: pos as u64,
                    detail: "expected '\\' after \\S in STEP string",
                });
            }
            let Some(&operand) = raw.get(pos + 3) else {
                return Err(StepError::Syntax {
                    offset: pos as u64,
                    detail: "truncated \\S\\ escape in STEP string",
                });
            };
            let (byte, next_pos) = if operand == b'\'' {
                if raw.get(pos + 4) != Some(&b'\'') {
                    return Err(StepError::Syntax {
                        offset: (pos + 3) as u64,
                        detail: "unescaped single quote inside STEP string",
                    });
                }
                (b'\'', pos + 5)
            } else {
                (operand, pos + 4)
            };
            if !(0x20..=0x7E).contains(&byte) {
                return Err(StepError::Syntax {
                    offset: (pos + 3) as u64,
                    detail: "invalid operand byte in \\S\\ escape",
                });
            }
            let ch = decode_iso8859_upper(*active_page, byte | 0x80, (pos + 3) as u64)?;
            push_char_checked(out, ch, max_bytes)?;
            Ok(next_pos)
        }
        b'X' => decode_x_escape(raw, pos, out, max_bytes),
        _ => Err(StepError::Syntax {
            offset: pos as u64,
            detail: "unknown escape directive in STEP string",
        }),
    }
}

fn decode_x_escape(
    raw: &[u8],
    pos: usize,
    out: &mut String,
    max_bytes: usize,
) -> Result<usize, StepError> {
    match raw.get(pos + 2) {
        Some(&b'\\') => {
            let (Some(&h1), Some(&h2)) = (raw.get(pos + 3), raw.get(pos + 4)) else {
                return Err(StepError::Syntax {
                    offset: pos as u64,
                    detail: "truncated \\X\\ hex escape in STEP string",
                });
            };
            let byte = (hex_nibble(h1, (pos + 3) as u64)? << 4) | hex_nibble(h2, (pos + 4) as u64)?;
            push_char_checked(out, char::from(byte), max_bytes)?;
            Ok(pos + 5)
        }
        Some(&b'2') => {
            if raw.get(pos + 3) != Some(&b'\\') {
                return Err(StepError::Syntax {
                    offset: pos as u64,
                    detail: "malformed \\X2\\ escape in STEP string",
                });
            }
            let hex_start = pos + 4;
            let (hex, next_pos) = scan_until_x0(raw, pos, hex_start)?;
            if hex.is_empty() || !hex.len().is_multiple_of(4) {
                return Err(StepError::Syntax {
                    offset: hex_start as u64,
                    detail: "\\X2\\ hex length must be a non-zero multiple of 4",
                });
            }
            decode_utf16be_hex(hex, hex_start, out, max_bytes)?;
            Ok(next_pos)
        }
        Some(&b'4') => {
            if raw.get(pos + 3) != Some(&b'\\') {
                return Err(StepError::Syntax {
                    offset: pos as u64,
                    detail: "malformed \\X4\\ escape in STEP string",
                });
            }
            let hex_start = pos + 4;
            let (hex, next_pos) = scan_until_x0(raw, pos, hex_start)?;
            if hex.is_empty() || !hex.len().is_multiple_of(8) {
                return Err(StepError::Syntax {
                    offset: hex_start as u64,
                    detail: "\\X4\\ hex length must be a non-zero multiple of 8",
                });
            }
            decode_utf32be_hex(hex, hex_start, out, max_bytes)?;
            Ok(next_pos)
        }
        Some(&b'0') => Err(StepError::Syntax {
            offset: pos as u64,
            detail: "unexpected \\X0\\ without matching \\X2\\ or \\X4\\",
        }),
        _ => Err(StepError::Syntax {
            offset: pos as u64,
            detail: "malformed \\X escape in STEP string",
        }),
    }
}

fn scan_until_x0(
    raw: &[u8],
    esc_pos: usize,
    hex_start: usize,
) -> Result<(&[u8], usize), StepError> {
    let mut j = hex_start;
    while let Some(&b) = raw.get(j) {
        if b == b'\\' {
            if raw.get(j..j + 4) == Some(b"\\X0\\") {
                let hex = raw.get(hex_start..j).unwrap_or_default();
                return Ok((hex, j + 4));
            }
            return Err(StepError::Syntax {
                offset: j as u64,
                detail: "unexpected '\\' inside extended hex escape (expected \\X0\\)",
            });
        }
        if !b.is_ascii_hexdigit() {
            return Err(StepError::Syntax {
                offset: j as u64,
                detail: "invalid hex digit inside extended STEP string escape",
            });
        }
        j += 1;
    }
    Err(StepError::Syntax {
        offset: esc_pos as u64,
        detail: "unclosed \\X2\\/\\X4\\ escape (missing \\X0\\)",
    })
}

fn decode_utf16be_hex(
    hex: &[u8],
    hex_start: usize,
    out: &mut String,
    max_bytes: usize,
) -> Result<(), StepError> {
    let (units, _) = hex.as_chunks::<4>();
    let mut idx = 0usize;
    while let Some(chunk) = units.get(idx) {
        let unit_off = (hex_start + idx * 4) as u64;
        let u1 = parse_hex_u16(chunk, unit_off)?;
        if (0xD800..=0xDBFF).contains(&u1) {
            let Some(next_chunk) = units.get(idx + 1) else {
                return Err(StepError::Syntax {
                    offset: unit_off,
                    detail: "unpaired high surrogate in \\X2\\ escape",
                });
            };
            let u2 = parse_hex_u16(next_chunk, (hex_start + (idx + 1) * 4) as u64)?;
            if !(0xDC00..=0xDFFF).contains(&u2) {
                return Err(StepError::Syntax {
                    offset: unit_off,
                    detail: "unpaired high surrogate in \\X2\\ escape",
                });
            }
            let cp = 0x10000 + (((u32::from(u1) - 0xD800) << 10) | (u32::from(u2) - 0xDC00));
            let ch = char::from_u32(cp).ok_or(StepError::Syntax {
                offset: unit_off,
                detail: "invalid UTF-16 surrogate pair in \\X2\\ escape",
            })?;
            push_char_checked(out, ch, max_bytes)?;
            idx += 2;
        } else if (0xDC00..=0xDFFF).contains(&u1) {
            return Err(StepError::Syntax {
                offset: unit_off,
                detail: "unpaired low surrogate in \\X2\\ escape",
            });
        } else {
            let ch = char::from_u32(u32::from(u1)).ok_or(StepError::Syntax {
                offset: unit_off,
                detail: "invalid code unit in \\X2\\ escape",
            })?;
            push_char_checked(out, ch, max_bytes)?;
            idx += 1;
        }
    }
    Ok(())
}

fn decode_utf32be_hex(
    hex: &[u8],
    hex_start: usize,
    out: &mut String,
    max_bytes: usize,
) -> Result<(), StepError> {
    let (chunks, _) = hex.as_chunks::<8>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let unit_off = (hex_start + idx * 8) as u64;
        let cp = parse_hex_u32(chunk, unit_off)?;
        let ch = char::from_u32(cp).ok_or(StepError::Syntax {
            offset: unit_off,
            detail: "invalid Unicode code point in \\X4\\ escape",
        })?;
        push_char_checked(out, ch, max_bytes)?;
    }
    Ok(())
}

#[inline]
pub(crate) fn check_max_string_bytes(len: usize, limit: usize) -> Result<(), StepError> {
    if len > limit {
        return Err(StepError::LimitExceeded {
            kind: "max_string_bytes",
            actual: len as u64,
            limit: limit as u64,
        });
    }
    Ok(())
}

#[inline]
pub(crate) fn hex_nibble(b: u8, offset: u64) -> Result<u8, StepError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        _ => Err(StepError::Syntax {
            offset,
            detail: "invalid hex digit",
        }),
    }
}

fn parse_hex_u16(chunk: &[u8; 4], offset: u64) -> Result<u16, StepError> {
    let mut val = 0_u16;
    for (k, &b) in chunk.iter().enumerate() {
        val = (val << 4) | u16::from(hex_nibble(b, offset + k as u64)?);
    }
    Ok(val)
}

fn parse_hex_u32(chunk: &[u8; 8], offset: u64) -> Result<u32, StepError> {
    let mut val = 0_u32;
    for (k, &b) in chunk.iter().enumerate() {
        val = (val << 4) | u32::from(hex_nibble(b, offset + k as u64)?);
    }
    Ok(val)
}

fn flush_literal_run(
    run: &[u8],
    base_offset: usize,
    out: &mut String,
    max_bytes: usize,
) -> Result<(), StepError> {
    if let Ok(utf8) = std::str::from_utf8(run) {
        return push_str_checked(out, utf8, max_bytes);
    }
    decode_latin1_into(run, base_offset, out, max_bytes)
}

fn decode_latin1_into(
    bytes: &[u8],
    base_offset: usize,
    out: &mut String,
    max_bytes: usize,
) -> Result<(), StepError> {
    for (idx, &b) in bytes.iter().enumerate() {
        let valid_latin1 = matches!(b, b'\t' | b'\n' | b'\r' | 0x20..=0x7E | 0xA0..=0xFF);
        if !valid_latin1 {
            return Err(StepError::Syntax {
                offset: (base_offset + idx) as u64,
                detail: "invalid byte in UTF-8 / ISO-8859-1 STEP string",
            });
        }
        push_char_checked(out, char::from(b), max_bytes)?;
    }
    Ok(())
}

#[inline]
fn push_char_checked(out: &mut String, ch: char, max_bytes: usize) -> Result<(), StepError> {
    let next_len = out.len().saturating_add(ch.len_utf8());
    if next_len > max_bytes {
        return Err(StepError::LimitExceeded {
            kind: "max_string_bytes",
            actual: next_len as u64,
            limit: max_bytes as u64,
        });
    }
    out.push(ch);
    Ok(())
}

#[inline]
fn push_str_checked(out: &mut String, s: &str, max_bytes: usize) -> Result<(), StepError> {
    let next_len = out.len().saturating_add(s.len());
    if next_len > max_bytes {
        return Err(StepError::LimitExceeded {
            kind: "max_string_bytes",
            actual: next_len as u64,
            limit: max_bytes as u64,
        });
    }
    out.push_str(s);
    Ok(())
}

fn decode_iso8859_upper(page: u8, code: u8, offset: u64) -> Result<char, StepError> {
    if page == 1 {
        return Ok(char::from(code));
    }
    let table_idx = page.checked_sub(2).ok_or(StepError::Syntax {
        offset,
        detail: "invalid ISO 8859 code page",
    })?;
    let slot = code.checked_sub(0xA0).ok_or(StepError::Syntax {
        offset,
        detail: "invalid upper-half ISO 8859 byte",
    })?;
    let cp = ISO8859_TABLES
        .get(table_idx as usize)
        .and_then(|t| t.get(slot as usize))
        .copied()
        .unwrap_or(0);
    if cp == 0 {
        return Err(StepError::Syntax {
            offset,
            detail: "unassigned code point in active ISO 8859 code page",
        });
    }
    char::from_u32(u32::from(cp)).ok_or(StepError::Syntax {
        offset,
        detail: "invalid ISO 8859 code point",
    })
}

const ISO8859_TABLES: [[u16; 96]; 8] = [
    // ISO 8859-2 (\PB\)
    [
        0x00A0, 0x0104, 0x02D8, 0x0141, 0x00A4, 0x013D, 0x015A, 0x00A7, 0x00A8, 0x0160, 0x015E,
        0x0164, 0x0179, 0x00AD, 0x017D, 0x017B, 0x00B0, 0x0105, 0x02DB, 0x0142, 0x00B4, 0x013E,
        0x015B, 0x02C7, 0x00B8, 0x0161, 0x015F, 0x0165, 0x017A, 0x02DD, 0x017E, 0x017C, 0x0154,
        0x00C1, 0x00C2, 0x0102, 0x00C4, 0x0139, 0x0106, 0x00C7, 0x010C, 0x00C9, 0x0118, 0x00CB,
        0x011A, 0x00CD, 0x00CE, 0x010E, 0x0110, 0x0143, 0x0147, 0x00D3, 0x00D4, 0x0150, 0x00D6,
        0x00D7, 0x0158, 0x016E, 0x00DA, 0x0170, 0x00DC, 0x00DD, 0x0162, 0x00DF, 0x0155, 0x00E1,
        0x00E2, 0x0103, 0x00E4, 0x013A, 0x0107, 0x00E7, 0x010D, 0x00E9, 0x0119, 0x00EB, 0x011B,
        0x00ED, 0x00EE, 0x010F, 0x0111, 0x0144, 0x0148, 0x00F3, 0x00F4, 0x0151, 0x00F6, 0x00F7,
        0x0159, 0x016F, 0x00FA, 0x0171, 0x00FC, 0x00FD, 0x0163, 0x02D9,
    ],
    // ISO 8859-3 (\PC\)
    [
        0x00A0, 0x0126, 0x02D8, 0x00A3, 0x00A4, 0x0000, 0x0124, 0x00A7, 0x00A8, 0x0130, 0x015E,
        0x011E, 0x0134, 0x00AD, 0x0000, 0x017B, 0x00B0, 0x0127, 0x00B2, 0x00B3, 0x00B4, 0x00B5,
        0x0125, 0x00B7, 0x00B8, 0x0131, 0x015F, 0x011F, 0x0135, 0x00BD, 0x0000, 0x017C, 0x00C0,
        0x00C1, 0x00C2, 0x0000, 0x00C4, 0x010A, 0x0108, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB,
        0x00CC, 0x00CD, 0x00CE, 0x00CF, 0x0000, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x0120, 0x00D6,
        0x00D7, 0x011C, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x016C, 0x015C, 0x00DF, 0x00E0, 0x00E1,
        0x00E2, 0x0000, 0x00E4, 0x010B, 0x0109, 0x00E7, 0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC,
        0x00ED, 0x00EE, 0x00EF, 0x0000, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x0121, 0x00F6, 0x00F7,
        0x011D, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x016D, 0x015D, 0x02D9,
    ],
    // ISO 8859-4 (\PD\)
    [
        0x00A0, 0x0104, 0x0138, 0x0156, 0x00A4, 0x0128, 0x013B, 0x00A7, 0x00A8, 0x0160, 0x0112,
        0x0122, 0x0166, 0x00AD, 0x017D, 0x00AF, 0x00B0, 0x0105, 0x02DB, 0x0157, 0x00B4, 0x0129,
        0x013C, 0x02C7, 0x00B8, 0x0161, 0x0113, 0x0123, 0x0167, 0x014A, 0x017E, 0x014B, 0x0100,
        0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x012E, 0x010C, 0x00C9, 0x0118, 0x00CB,
        0x0116, 0x00CD, 0x00CE, 0x012A, 0x0110, 0x0145, 0x014C, 0x0136, 0x00D4, 0x00D5, 0x00D6,
        0x00D7, 0x00D8, 0x0172, 0x00DA, 0x00DB, 0x00DC, 0x0168, 0x016A, 0x00DF, 0x0101, 0x00E1,
        0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x012F, 0x010D, 0x00E9, 0x0119, 0x00EB, 0x0117,
        0x00ED, 0x00EE, 0x012B, 0x0111, 0x0146, 0x014D, 0x0137, 0x00F4, 0x00F5, 0x00F6, 0x00F7,
        0x00F8, 0x0173, 0x00FA, 0x00FB, 0x00FC, 0x0169, 0x016B, 0x02D9,
    ],
    // ISO 8859-5 (\PE\)
    [
        0x00A0, 0x0401, 0x0402, 0x0403, 0x0404, 0x0405, 0x0406, 0x0407, 0x0408, 0x0409, 0x040A,
        0x040B, 0x040C, 0x00AD, 0x040E, 0x040F, 0x0410, 0x0411, 0x0412, 0x0413, 0x0414, 0x0415,
        0x0416, 0x0417, 0x0418, 0x0419, 0x041A, 0x041B, 0x041C, 0x041D, 0x041E, 0x041F, 0x0420,
        0x0421, 0x0422, 0x0423, 0x0424, 0x0425, 0x0426, 0x0427, 0x0428, 0x0429, 0x042A, 0x042B,
        0x042C, 0x042D, 0x042E, 0x042F, 0x0430, 0x0431, 0x0432, 0x0433, 0x0434, 0x0435, 0x0436,
        0x0437, 0x0438, 0x0439, 0x043A, 0x043B, 0x043C, 0x043D, 0x043E, 0x043F, 0x0440, 0x0441,
        0x0442, 0x0443, 0x0444, 0x0445, 0x0446, 0x0447, 0x0448, 0x0449, 0x044A, 0x044B, 0x044C,
        0x044D, 0x044E, 0x044F, 0x2116, 0x0451, 0x0452, 0x0453, 0x0454, 0x0455, 0x0456, 0x0457,
        0x0458, 0x0459, 0x045A, 0x045B, 0x045C, 0x00A7, 0x045E, 0x045F,
    ],
    // ISO 8859-6 (\PF\)
    [
        0x00A0, 0x0000, 0x0000, 0x0000, 0x00A4, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0x0000, 0x060C, 0x00AD, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x061B, 0x0000, 0x0000, 0x0000, 0x061F, 0x0000,
        0x0621, 0x0622, 0x0623, 0x0624, 0x0625, 0x0626, 0x0627, 0x0628, 0x0629, 0x062A, 0x062B,
        0x062C, 0x062D, 0x062E, 0x062F, 0x0630, 0x0631, 0x0632, 0x0633, 0x0634, 0x0635, 0x0636,
        0x0637, 0x0638, 0x0639, 0x063A, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0640, 0x0641,
        0x0642, 0x0643, 0x0644, 0x0645, 0x0646, 0x0647, 0x0648, 0x0649, 0x064A, 0x064B, 0x064C,
        0x064D, 0x064E, 0x064F, 0x0650, 0x0651, 0x0652, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    ],
    // ISO 8859-7 (\PG\)
    [
        0x00A0, 0x2018, 0x2019, 0x00A3, 0x20AC, 0x20AF, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x037A,
        0x00AB, 0x00AC, 0x00AD, 0x0000, 0x2015, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x0384, 0x0385,
        0x0386, 0x00B7, 0x0388, 0x0389, 0x038A, 0x00BB, 0x038C, 0x00BD, 0x038E, 0x038F, 0x0390,
        0x0391, 0x0392, 0x0393, 0x0394, 0x0395, 0x0396, 0x0397, 0x0398, 0x0399, 0x039A, 0x039B,
        0x039C, 0x039D, 0x039E, 0x039F, 0x03A0, 0x03A1, 0x0000, 0x03A3, 0x03A4, 0x03A5, 0x03A6,
        0x03A7, 0x03A8, 0x03A9, 0x03AA, 0x03AB, 0x03AC, 0x03AD, 0x03AE, 0x03AF, 0x03B0, 0x03B1,
        0x03B2, 0x03B3, 0x03B4, 0x03B5, 0x03B6, 0x03B7, 0x03B8, 0x03B9, 0x03BA, 0x03BB, 0x03BC,
        0x03BD, 0x03BE, 0x03BF, 0x03C0, 0x03C1, 0x03C2, 0x03C3, 0x03C4, 0x03C5, 0x03C6, 0x03C7,
        0x03C8, 0x03C9, 0x03CA, 0x03CB, 0x03CC, 0x03CD, 0x03CE, 0x0000,
    ],
    // ISO 8859-8 (\PH\)
    [
        0x00A0, 0x0000, 0x00A2, 0x00A3, 0x00A4, 0x00A5, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x00D7,
        0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00AF, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x00B4, 0x00B5,
        0x00B6, 0x00B7, 0x00B8, 0x00B9, 0x00F7, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0x0000, 0x0000,
        0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x2017, 0x05D0, 0x05D1,
        0x05D2, 0x05D3, 0x05D4, 0x05D5, 0x05D6, 0x05D7, 0x05D8, 0x05D9, 0x05DA, 0x05DB, 0x05DC,
        0x05DD, 0x05DE, 0x05DF, 0x05E0, 0x05E1, 0x05E2, 0x05E3, 0x05E4, 0x05E5, 0x05E6, 0x05E7,
        0x05E8, 0x05E9, 0x05EA, 0x0000, 0x0000, 0x200E, 0x200F, 0x0000,
    ],
    // ISO 8859-9 (\PI\)
    [
        0x00A0, 0x00A1, 0x00A2, 0x00A3, 0x00A4, 0x00A5, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x00AA,
        0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00AF, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x00B4, 0x00B5,
        0x00B6, 0x00B7, 0x00B8, 0x00B9, 0x00BA, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0x00BF, 0x00C0,
        0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB,
        0x00CC, 0x00CD, 0x00CE, 0x00CF, 0x011E, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D6,
        0x00D7, 0x00D8, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x0130, 0x015E, 0x00DF, 0x00E0, 0x00E1,
        0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x00E7, 0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC,
        0x00ED, 0x00EE, 0x00EF, 0x011F, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x00F5, 0x00F6, 0x00F7,
        0x00F8, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x0131, 0x015F, 0x00FF,
    ],
];

pub(crate) fn skip_ws_and_comments(input: &[u8], mut pos: usize) -> Result<usize, StepError> {
    loop {
        while let Some(&b) = input.get(pos) {
            if b.is_ascii_whitespace() {
                pos += 1;
            } else {
                break;
            }
        }
        if input.get(pos) == Some(&b'/') && input.get(pos + 1) == Some(&b'*') {
            let comment_start = pos;
            pos += 2;
            let mut closed = false;
            while let Some(&b) = input.get(pos) {
                if b == b'*' && input.get(pos + 1) == Some(&b'/') {
                    pos += 2;
                    closed = true;
                    break;
                }
                pos += 1;
            }
            if !closed {
                return Err(StepError::Truncated {
                    offset: comment_start as u64,
                    context: "STEP comment",
                });
            }
        } else {
            return Ok(pos);
        }
    }
}

pub(crate) fn parse_u64_ascii(digits: &[u8], offset: u64) -> Result<u64, StepError> {
    if digits.is_empty() {
        return Err(StepError::Syntax {
            offset,
            detail: "expected unsigned integer digits",
        });
    }
    let mut val = 0_u64;
    for &b in digits {
        if !b.is_ascii_digit() {
            return Err(StepError::Syntax {
                offset,
                detail: "invalid digit in integer",
            });
        }
        let d = u64::from(b - b'0');
        val = val
            .checked_mul(10)
            .and_then(|v| v.checked_add(d))
            .ok_or(StepError::Syntax {
                offset,
                detail: "integer overflows u64",
            })?;
    }
    Ok(val)
}

/// Resumable lexical state across 64-byte blocks and chunk boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScanState {
    /// Outside any string literal or block comment.
    #[default]
    Normal,
    /// Saw trailing `/` at the end of the previous block while in `Normal`.
    NormalPendingSlash,
    /// Inside a `'...'` STEP string literal.
    InString,
    /// Saw trailing `'` at the end of the previous block while in `InString`.
    InStringPendingQuote,
    /// Inside a `/* ... */` STEP comment.
    InComment,
    /// Saw trailing `*` at the end of the previous block while in `InComment`.
    InCommentPendingStar,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BlockMasks {
    pub quotes: u64,
    pub semis: u64,
    pub slashes: u64,
    pub stars: u64,
    pub lparens: u64,
    pub rparens: u64,
}

#[inline]
fn lane_eq_mask(w: u64, target: u8) -> u64 {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const MASK7F: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const PACK: u64 = 0x0102_0408_1020_4080;

    let x = w ^ (u64::from(target) * LO);
    let zero_hi = !(((x & MASK7F).wrapping_add(MASK7F)) | x) & HI;
    ((zero_hi >> 7).wrapping_mul(PACK)) >> 56
}

#[inline]
pub(crate) fn build_block_masks(block: &[u8; 64], include_parens: bool) -> BlockMasks {
    let mut masks = BlockMasks::default();
    for (lane_idx, &arr) in block.as_chunks::<8>().0.iter().enumerate() {
        let w = u64::from_le_bytes(arr);
        let shift = lane_idx * 8;
        masks.quotes |= lane_eq_mask(w, b'\'') << shift;
        masks.semis |= lane_eq_mask(w, b';') << shift;
        masks.slashes |= lane_eq_mask(w, b'/') << shift;
        masks.stars |= lane_eq_mask(w, b'*') << shift;
        if include_parens {
            masks.lparens |= lane_eq_mask(w, b'(') << shift;
            masks.rparens |= lane_eq_mask(w, b')') << shift;
        }
    }
    masks
}

#[inline]
pub(crate) fn build_tail_masks(tail: &[u8], include_parens: bool) -> BlockMasks {
    let mut padded = [b' '; 64];
    for (dst, &src) in padded.iter_mut().zip(tail.iter()) {
        *dst = src;
    }
    build_block_masks(&padded, include_parens)
}

#[inline]
fn step_block_4(
    m: &BlockMasks,
    valid_len: usize,
    state: &mut ScanState,
    stop_on_first_semi: bool,
) -> Option<usize> {
    let mut pos = 0usize;
    let mut found_semi = None;

    while pos < valid_len {
        let active = (!0_u64) << pos;
        match *state {
            ScanState::NormalPendingSlash => {
                if (m.stars & 1) != 0 {
                    *state = ScanState::InComment;
                    pos = 1;
                } else {
                    *state = ScanState::Normal;
                }
            }
            ScanState::InStringPendingQuote => {
                if (m.quotes & 1) != 0 {
                    *state = ScanState::InString;
                    pos = 1;
                } else {
                    *state = ScanState::Normal;
                }
            }
            ScanState::InCommentPendingStar => {
                if (m.slashes & 1) != 0 {
                    *state = ScanState::Normal;
                    pos = 1;
                } else {
                    *state = ScanState::InComment;
                }
            }
            ScanState::Normal => {
                let interest = (m.quotes | m.semis | m.slashes) & active;
                if interest == 0 {
                    break;
                }
                let idx = interest.trailing_zeros() as usize;
                if idx >= valid_len {
                    break;
                }
                let bit = 1_u64 << idx;
                if (m.semis & bit) != 0 {
                    found_semi = Some(idx);
                    if stop_on_first_semi {
                        return found_semi;
                    }
                    pos = idx + 1;
                } else if (m.quotes & bit) != 0 {
                    *state = ScanState::InString;
                    pos = idx + 1;
                } else if idx + 1 < valid_len {
                    if (m.stars & (1_u64 << (idx + 1))) != 0 {
                        *state = ScanState::InComment;
                        pos = idx + 2;
                    } else {
                        pos = idx + 1;
                    }
                } else {
                    *state = ScanState::NormalPendingSlash;
                    pos = valid_len;
                }
            }
            ScanState::InString => {
                let interest = m.quotes & active;
                if interest == 0 {
                    break;
                }
                let idx = interest.trailing_zeros() as usize;
                if idx >= valid_len {
                    break;
                }
                if idx + 1 < valid_len {
                    if (m.quotes & (1_u64 << (idx + 1))) != 0 {
                        pos = idx + 2;
                    } else {
                        *state = ScanState::Normal;
                        pos = idx + 1;
                    }
                } else {
                    *state = ScanState::InStringPendingQuote;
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
                        *state = ScanState::Normal;
                        pos = idx + 2;
                    } else {
                        pos = idx + 1;
                    }
                } else {
                    *state = ScanState::InCommentPendingStar;
                    pos = valid_len;
                }
            }
        }
    }

    found_semi
}

fn scan_blocks_4(
    bytes: &[u8],
    initial: ScanState,
    stop_on_first_semi: bool,
) -> (Option<usize>, ScanState) {
    let mut state = initial;
    let mut last_boundary = None;
    let mut block_offset = 0usize;

    let (blocks, tail) = bytes.as_chunks::<64>();
    for arr in blocks {
        let m = build_block_masks(arr, false);
        if let Some(rel) = step_block_4(&m, 64, &mut state, stop_on_first_semi) {
            let boundary = block_offset + rel + 1;
            if stop_on_first_semi {
                return (Some(boundary), state);
            }
            last_boundary = Some(boundary);
        }
        block_offset += 64;
    }

    if !tail.is_empty() {
        let m = build_tail_masks(tail, false);
        if let Some(rel) = step_block_4(&m, tail.len(), &mut state, stop_on_first_semi) {
            let boundary = block_offset + rel + 1;
            if stop_on_first_semi {
                return (Some(boundary), state);
            }
            last_boundary = Some(boundary);
        }
    }

    (last_boundary, state)
}

pub(crate) fn check_scan_state_eof(state: ScanState, offset: u64) -> Result<(), StepError> {
    match state {
        ScanState::Normal | ScanState::NormalPendingSlash | ScanState::InStringPendingQuote => {
            Ok(())
        }
        ScanState::InString => Err(StepError::Truncated {
            offset,
            context: "STEP string literal",
        }),
        ScanState::InComment | ScanState::InCommentPendingStar => Err(StepError::Truncated {
            offset,
            context: "STEP comment",
        }),
    }
}

/// Scans `bytes` starting at `start` (in `ScanState::Normal`) for the next `;` outside strings
/// and comments, returning `Ok(Some(end))` where `end` is one byte past `;`.
///
/// Returns `Ok(None)` if no `;` appears before EOF without leaving an unclosed string or comment,
/// or `Err(StepError::Truncated)` if EOF is reached inside an unclosed string or comment.
pub fn scan_record_end(bytes: &[u8], start: usize) -> Result<Option<usize>, StepError> {
    let Some(slice) = bytes.get(start..) else {
        return Ok(None);
    };
    let (found, state) = scan_blocks_4(slice, ScanState::Normal, true);
    if let Some(rel_end) = found {
        return Ok(Some(start + rel_end));
    }
    check_scan_state_eof(state, start as u64)?;
    Ok(None)
}

/// Scans `bytes` from `ScanState::Normal` and returns the byte offset immediately after the last
/// `;` outside strings and comments, or `None` if no complete record terminator exists.
#[must_use]
pub fn find_last_record_boundary(bytes: &[u8]) -> Option<usize> {
    scan_blocks_4(bytes, ScanState::Normal, false).0
}

/// Scans `bytes` starting in `initial` state and returns `(last_boundary, exit_state)`,
/// where `last_boundary` is the byte offset immediately after the last `;` in `Normal` state.
#[must_use]
pub fn find_last_record_boundary_with_state(
    bytes: &[u8],
    initial: ScanState,
) -> (Option<usize>, ScanState) {
    scan_blocks_4(bytes, initial, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexes_all_token_kinds_and_helpers() -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "ISO-10303-21;\n",
            "HEADER; ENDSEC;\n",
            "DATA;\n",
            "#42 = IFCWALL('a''b', 10, -2.5E+3, 1., .TRUE., $, *, (#1, !USER));\n",
            "ENDSEC;\n",
            "END-ISO-10303-21;\n",
        );
        let tokens: Vec<Token<'_>> = Lexer::new(src.as_bytes()).collect::<Result<Vec<_>, _>>()?;
        let kinds: Vec<TokenKind> = tokens.iter().map(|t| t.kind).collect();
        assert_eq!(
            kinds,
            vec![
                TokenKind::IsoHeader,
                TokenKind::Semi,
                TokenKind::Header,
                TokenKind::Semi,
                TokenKind::EndSec,
                TokenKind::Semi,
                TokenKind::Data,
                TokenKind::Semi,
                TokenKind::EntityRef,
                TokenKind::Equals,
                TokenKind::Keyword,
                TokenKind::LParen,
                TokenKind::String,
                TokenKind::Comma,
                TokenKind::Integer,
                TokenKind::Comma,
                TokenKind::Real,
                TokenKind::Comma,
                TokenKind::Real,
                TokenKind::Comma,
                TokenKind::Enum,
                TokenKind::Comma,
                TokenKind::Unset,
                TokenKind::Comma,
                TokenKind::Derived,
                TokenKind::Comma,
                TokenKind::LParen,
                TokenKind::EntityRef,
                TokenKind::Comma,
                TokenKind::Keyword,
                TokenKind::RParen,
                TokenKind::RParen,
                TokenKind::Semi,
                TokenKind::EndSec,
                TokenKind::Semi,
                TokenKind::IsoEnd,
                TokenKind::Semi,
            ]
        );

        let entity_tok = tokens
            .iter()
            .find(|t| t.kind == TokenKind::EntityRef)
            .ok_or("missing EntityRef")?;
        assert_eq!(entity_tok.entity_id()?, 42);
        assert_eq!(entity_tok.raw, b"#42");

        let str_tok = tokens
            .iter()
            .find(|t| t.kind == TokenKind::String)
            .ok_or("missing String")?;
        let inner = str_tok.string_inner().ok_or("missing string inner")?;
        assert_eq!(unescape_step_string(inner)?, "a'b");

        let enum_tok = tokens
            .iter()
            .find(|t| t.kind == TokenKind::Enum)
            .ok_or("missing Enum")?;
        assert_eq!(enum_tok.enum_name(), Some(b"TRUE".as_slice()));

        Ok(())
    }

    #[test]
    fn handles_comments_and_strings_edge_cases() -> Result<(), Box<dyn std::error::Error>> {
        let src = b"/* 'not string'; /**/ '/*not comment*/' /* line1\nline2 */ 'a''b' '''' ''";
        let tokens: Vec<Token<'_>> = Lexer::new(src).collect::<Result<Vec<_>, _>>()?;
        assert_eq!(tokens.len(), 4);
        assert_eq!(
            unescape_step_string(tokens[0].string_inner().ok_or("str0")?)?,
            "/*not comment*/"
        );
        assert_eq!(
            unescape_step_string(tokens[1].string_inner().ok_or("str1")?)?,
            "a'b"
        );
        assert_eq!(
            unescape_step_string(tokens[2].string_inner().ok_or("str2")?)?,
            "'"
        );
        assert_eq!(
            unescape_step_string(tokens[3].string_inner().ok_or("str3")?)?,
            ""
        );

        // UTF-8 and ISO-8859-1 fallback.
        assert_eq!(unescape_step_string("Büro 🏗️".as_bytes())?, "Büro 🏗️");
        assert_eq!(unescape_step_string(b"Caf\xe9 M\xfcnchen")?, "Café München");

        // Unpaired quote and invalid control/C1 bytes fail cleanly.
        assert!(matches!(
            unescape_step_string(b"bad'quote"),
            Err(StepError::Syntax { .. })
        ));
        assert!(matches!(
            unescape_step_string(b"\x80"),
            Err(StepError::Syntax { .. })
        ));
        Ok(())
    }

    #[test]
    fn rejects_malformed_numbers_and_unclosed_comment_slash_star_slash()
    -> Result<(), Box<dyn std::error::Error>> {
        for bad in [
            b"1.E".as_slice(),
            b"1.2.3".as_slice(),
            b"123abc".as_slice(),
            b"1E5".as_slice(),
            b"*/".as_slice(),
            b".5.".as_slice(),
            b"#abc".as_slice(),
        ] {
            let err = Lexer::new(bad).next_token().err().ok_or("expected error")?;
            assert!(matches!(
                err,
                StepError::Syntax { .. } | StepError::Truncated { .. }
            ));
        }

        let err = Lexer::new(b"/*/")
            .next_token()
            .err()
            .ok_or("expected truncated")?;
        assert!(matches!(err, StepError::Truncated { .. }));

        let err = Lexer::with_max_string_bytes(b"'abcdef'", 5)
            .next_token()
            .err()
            .ok_or("expected max_string_bytes")?;
        assert!(matches!(
            err,
            StepError::LimitExceeded {
                kind: "max_string_bytes",
                limit: 5,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn scanner_handles_64_byte_boundaries_and_arbitrary_splits()
    -> Result<(), Box<dyn std::error::Error>> {
        // Quote at 63, escaped quote at 63..64, /* across 63..64, */ across 63..64.
        let mut s1 = vec![b'a'; 63];
        s1[0] = b'#';
        s1[1] = b'1';
        s1[2] = b'=';
        s1[3] = b'A';
        s1[4] = b'(';
        s1[5] = b'\'';
        s1.push(b'\''); // index 63: closing quote
        s1.push(b';'); // index 64: terminator
        s1.extend_from_slice(b"#2=B();");
        assert_eq!(scan_record_end(&s1, 0)?, Some(65));
        assert_eq!(find_last_record_boundary(&s1), Some(s1.len()));

        // Escaped quote across 63..64 with ';' inside string at index 66.
        let mut s2 = vec![b'a'; 63];
        s2[0] = b'#';
        s2[1] = b'1';
        s2[2] = b'=';
        s2[3] = b'A';
        s2[4] = b'(';
        s2[5] = b'\'';
        s2.push(b'\''); // index 63
        s2.push(b'\''); // index 64 -> '' escaped
        s2.extend_from_slice(b"x;y';#2=B();");
        let first_end = scan_record_end(&s2, 0)?.ok_or("expected semi")?;
        assert_eq!(&s2[first_end - 5..first_end], b"x;y';");
        assert_eq!(find_last_record_boundary(&s2), Some(s2.len()));

        // Comment /* across 63..64 and */ across 127..128.
        let mut s3 = vec![b' '; 63];
        s3[0] = b'#';
        s3[1] = b'1';
        s3[2] = b'=';
        s3[3] = b'A';
        s3[4] = b'(';
        s3[5] = b')';
        s3.push(b'/'); // 63
        s3.push(b'*'); // 64
        s3.extend_from_slice(b";'not_str;");
        s3.resize(127, b'x');
        s3.push(b'*'); // 127
        s3.push(b'/'); // 128
        s3.push(b';'); // 129
        assert_eq!(scan_record_end(&s3, 0)?, Some(130));

        // Streaming chunk invariance across arbitrary split sizes (1, 7, 17, 63, 64, 65).
        for chunk_sz in [1usize, 7, 17, 63, 64, 65] {
            let mut state = ScanState::Normal;
            let mut offset = 0usize;
            let mut last = None;
            for chunk in s3.chunks(chunk_sz) {
                let (b, next_state) = find_last_record_boundary_with_state(chunk, state);
                if let Some(rel) = b {
                    last = Some(offset + rel);
                }
                state = next_state;
                offset += chunk.len();
            }
            assert_eq!(last, Some(130));
            assert_eq!(state, ScanState::Normal);
        }

        // Unclosed string/comment at EOF triggers Truncated in scan_record_end.
        assert!(matches!(
            scan_record_end(b"#1=A('unclosed;", 0),
            Err(StepError::Truncated { .. })
        ));
        assert!(matches!(
            scan_record_end(b"#1=A()/*unclosed;", 0),
            Err(StepError::Truncated { .. })
        ));
        Ok(())
    }

    #[test]
    fn lexes_binary_literals_and_enforces_limits() -> Result<(), Box<dyn std::error::Error>> {
        let src = br#"#1=IFCTEST("0A1F", "0", "22D", "3abcd");"#;
        let tokens: Vec<Token<'_>> = Lexer::new(src).collect::<Result<Vec<_>, _>>()?;
        let binaries: Vec<&[u8]> = tokens
            .iter()
            .filter(|t| t.kind == TokenKind::Binary)
            .filter_map(|t| t.binary_inner())
            .collect();
        assert_eq!(
            binaries,
            vec![
                b"0A1F".as_slice(),
                b"0".as_slice(),
                b"22D".as_slice(),
                b"3abcd".as_slice(),
            ]
        );

        for bad in [
            b"\"\"".as_slice(),
            b"\"1\"".as_slice(),
            b"\"4AF\"".as_slice(),
            b"\"0G\"".as_slice(),
        ] {
            let err = Lexer::new(bad)
                .next_token()
                .err()
                .ok_or("expected binary syntax error")?;
            assert!(matches!(err, StepError::Syntax { .. }));
        }

        let err = Lexer::new(b"\"0AF")
            .next_token()
            .err()
            .ok_or("expected truncated binary")?;
        assert!(matches!(err, StepError::Truncated { .. }));

        let err = Lexer::with_max_string_bytes(b"\"0ABCD\"", 4)
            .next_token()
            .err()
            .ok_or("expected max_string_bytes")?;
        assert!(matches!(
            err,
            StepError::LimitExceeded {
                kind: "max_string_bytes",
                limit: 4,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn unescapes_full_iso10303_escape_matrix_and_rejects_malformed()
    -> Result<(), Box<dyn std::error::Error>> {
        // \N\, \F\, \X\<hh>, \S\<byte> (default A=1, plus '' and \ operands), \P<A..I>\.
        assert_eq!(
            unescape_step_string(br"line1\N\line2\F\end")?,
            "line1\nline2\x0Cend"
        );
        assert_eq!(unescape_step_string(br"\X\E9\X\5C\X\09")?, "é\\\t");
        assert_eq!(unescape_step_string(br"\S\a\S\\\S\''")?, "áÜ§");
        assert_eq!(
            unescape_step_string(br"\PA\\S\!\PB\\S\!\PE\\S\0\PG\\S\a\PI\\S\]")?,
            "¡ĄАαİ"
        );
        assert_eq!(unescape_step_string(br"\PF\\S\a\PH\\S\p")?, "فנ");
        assert_eq!(unescape_step_string(br"\PC\\S\!\PD\\S\~")?, "Ħū");

        // \X2\ UTF-16BE including surrogate pairs and \X4\ UTF-32BE.
        assert_eq!(
            unescape_step_string(br"Hi \X2\00E9D83CDFD7\X0\ \X4\0001F3D7\X0\!")?,
            "Hi é🏗 🏗!"
        );

        // Mixed raw UTF-8 and raw Latin-1 with escapes.
        assert_eq!(unescape_step_string(b"Caf\xe9 \\X2\\00FC\\X0\\")?, "Café ü");

        // Output byte limit check (including Latin-1 2x expansion).
        assert!(matches!(
            unescape_step_string_with_limit(b"\xe9\xe9", 3),
            Err(StepError::LimitExceeded {
                kind: "max_string_bytes",
                limit: 3,
                ..
            })
        ));
        assert!(matches!(
            unescape_step_string_with_limit(br"\X2\004100420043\X0\", 2),
            Err(StepError::LimitExceeded {
                kind: "max_string_bytes",
                limit: 2,
                ..
            })
        ));
        assert_eq!(
            unescape_step_string_with_limit(br"\X2\00410042\X0\", 2)?,
            "AB"
        );

        assert_eq!(unescape_step_string(br"\S\ ")?, "\u{00A0}");

        // Malformed / unclosed escapes, invalid code page, odd hex, unpaired surrogates.
        for bad in [
            br"\".as_slice(),
            br"\Z\".as_slice(),
            br"\N".as_slice(),
            br"\F".as_slice(),
            br"\PA".as_slice(),
            br"\PJ\".as_slice(),
            br"\S\".as_slice(),
            b"\\S\\\x7f".as_slice(),
            br"\PF\\S\!".as_slice(), // unassigned in ISO 8859-6
            br"\X\1".as_slice(),
            br"\X\1G".as_slice(),
            br"\X0\".as_slice(),
            br"\X2\0041".as_slice(),
            br"\X2\\X0\".as_slice(),
            br"\X2\004\X0\".as_slice(),
            br"\X2\004G\X0\".as_slice(),
            br"\X2\D800\X0\".as_slice(),
            br"\X2\D8000041\X0\".as_slice(),
            br"\X2\DC00\X0\".as_slice(),
            br"\X4\0041\X0\".as_slice(),
            br"\X4\0000D800\X0\".as_slice(),
            br"\X4\00110000\X0\".as_slice(),
            br"\X4\00000041".as_slice(),
        ] {
            assert!(
                matches!(unescape_step_string(bad), Err(StepError::Syntax { .. })),
                "expected syntax error for {bad:?}"
            );
        }

        Ok(())
    }
}
