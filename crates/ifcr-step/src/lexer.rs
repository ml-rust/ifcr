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
    /// Returns the inner bytes of a [`TokenKind::String`] token without outer single quotes.
    #[must_use]
    pub fn string_inner(&self) -> Option<&'a [u8]> {
        if self.kind == TokenKind::String && self.raw.len() >= 2 {
            self.raw.get(1..self.raw.len() - 1)
        } else {
            None
        }
    }

    /// Returns the inner bytes of a [`TokenKind::Enum`] token without outer dots.
    #[must_use]
    pub fn enum_name(&self) -> Option<&'a [u8]> {
        if self.kind == TokenKind::Enum && self.raw.len() >= 2 {
            self.raw.get(1..self.raw.len() - 1)
        } else {
            None
        }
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
                        let inner_len = i - inner_start;
                        if inner_len > self.max_string_bytes {
                            return Err(StepError::LimitExceeded {
                                kind: "max_string_bytes",
                                actual: inner_len as u64,
                                limit: self.max_string_bytes as u64,
                            });
                        }
                    } else {
                        let inner_len = i - inner_start;
                        if inner_len > self.max_string_bytes {
                            return Err(StepError::LimitExceeded {
                                kind: "max_string_bytes",
                                actual: inner_len as u64,
                                limit: self.max_string_bytes as u64,
                            });
                        }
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
                    let inner_len = i - inner_start;
                    if inner_len > self.max_string_bytes {
                        return Err(StepError::LimitExceeded {
                            kind: "max_string_bytes",
                            actual: inner_len as u64,
                            limit: self.max_string_bytes as u64,
                        });
                    }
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

/// Unescapes doubled STEP quotes (`''` -> `'`) and validates UTF-8 or ISO-8859-1 bytes.
pub fn unescape_step_string(raw_inner: &[u8]) -> Result<String, StepError> {
    if !raw_inner.contains(&b'\'') {
        return decode_step_bytes(raw_inner);
    }

    let mut unescaped = Vec::with_capacity(raw_inner.len());
    let mut i = 0usize;
    while let Some(&b) = raw_inner.get(i) {
        if b == b'\'' {
            if raw_inner.get(i + 1) == Some(&b'\'') {
                unescaped.push(b'\'');
                i += 2;
            } else {
                return Err(StepError::Syntax {
                    offset: i as u64,
                    detail: "unescaped single quote inside STEP string",
                });
            }
        } else {
            unescaped.push(b);
            i += 1;
        }
    }

    decode_step_vec(unescaped)
}

fn decode_step_bytes(bytes: &[u8]) -> Result<String, StepError> {
    if let Ok(utf8) = std::str::from_utf8(bytes) {
        return Ok(utf8.to_owned());
    }
    decode_latin1(bytes)
}

fn decode_step_vec(bytes: Vec<u8>) -> Result<String, StepError> {
    match String::from_utf8(bytes) {
        Ok(utf8) => Ok(utf8),
        Err(err) => decode_latin1(err.as_bytes()),
    }
}

fn decode_latin1(bytes: &[u8]) -> Result<String, StepError> {
    let mut out = String::with_capacity(bytes.len());
    for (idx, &b) in bytes.iter().enumerate() {
        let valid_latin1 = matches!(b, b'\t' | b'\n' | b'\r' | 0x20..=0x7E | 0xA0..=0xFF);
        if !valid_latin1 {
            return Err(StepError::Syntax {
                offset: idx as u64,
                detail: "invalid byte in UTF-8 / ISO-8859-1 STEP string",
            });
        }
        out.push(char::from(b));
    }
    Ok(out)
}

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
}
