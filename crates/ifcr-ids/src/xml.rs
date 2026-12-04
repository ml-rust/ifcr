use crate::IdsError;

const XML_NS: &str = "http://www.w3.org/XML/1998/namespace";
const XMLNS_NS: &str = "http://www.w3.org/2000/xmlns/";

/// Resource and safety limits enforced while parsing IDS XML documents and XSD patterns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdsLimits {
    /// Maximum allowed IDS XML input size in bytes (default: 16 MiB).
    pub max_xml_bytes: usize,
    /// Maximum allowed XML element nesting depth (default: 64).
    pub max_depth: usize,
    /// Maximum allowed number of XML start elements (default: 100,000).
    pub max_nodes: usize,
    /// Maximum allowed attributes on a single XML element (default: 64).
    pub max_attrs_per_node: usize,
    /// Maximum allowed decoded text bytes per text segment or attribute value (default: 1 MiB).
    pub max_text_bytes: usize,
    /// Maximum allowed raw byte length of an XSD `pattern` expression (default: 4 KiB).
    pub max_pattern_bytes: usize,
    /// Maximum allowed NFA states compiled for a single XSD `pattern` (default: 512).
    pub max_pattern_states: usize,
}

impl Default for IdsLimits {
    fn default() -> Self {
        Self {
            max_xml_bytes: 16 * 1024 * 1024,
            max_depth: 64,
            max_nodes: 100_000,
            max_attrs_per_node: 64,
            max_text_bytes: 1024 * 1024,
            max_pattern_bytes: 4 * 1024,
            max_pattern_states: 512,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct XmlAttr {
    pub(crate) ns: Option<String>,
    pub(crate) local: String,
    pub(crate) value: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum XmlEvent {
    StartElement {
        ns: Option<String>,
        local: String,
        attrs: Vec<XmlAttr>,
    },
    EndElement,
    Text(String),
    CData(String),
}

struct OpenElement<'a> {
    qname: &'a str,
    prev_ns_len: usize,
}

pub(crate) struct XmlReader<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    bom_len: usize,
    limits: &'a IdsLimits,
    open_stack: Vec<OpenElement<'a>>,
    ns_bindings: Vec<(String, String)>,
    pending_self_close: bool,
    seen_root: bool,
    seen_non_ws_before_root: bool,
    node_count: usize,
}

impl<'a> XmlReader<'a> {
    pub(crate) fn new(bytes: &'a [u8], limits: &'a IdsLimits) -> Result<Self, IdsError> {
        if bytes.len() > limits.max_xml_bytes {
            return Err(IdsError::LimitExceeded {
                kind: "max_xml_bytes",
                actual: bytes.len() as u64,
                limit: limits.max_xml_bytes as u64,
            });
        }
        let (bom_len, body) = if let Some(stripped) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
            (3usize, stripped)
        } else {
            (0usize, bytes)
        };
        let src = std::str::from_utf8(body).map_err(|err| IdsError::XmlSyntax {
            offset: bom_len + err.valid_up_to(),
            detail: "invalid UTF-8 in XML input",
        })?;
        Ok(Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            bom_len,
            limits,
            open_stack: Vec::new(),
            ns_bindings: Vec::new(),
            pending_self_close: false,
            seen_root: false,
            seen_non_ws_before_root: false,
            node_count: 0,
        })
    }

    pub(crate) fn offset(&self) -> usize {
        self.bom_len + self.pos
    }

    pub(crate) fn resolve_prefix(&self, prefix: &str) -> Option<&str> {
        if prefix == "xml" {
            return Some(XML_NS);
        }
        if prefix == "xmlns" {
            return Some(XMLNS_NS);
        }
        for (bound_prefix, uri) in self.ns_bindings.iter().rev() {
            if bound_prefix == prefix {
                return if uri.is_empty() {
                    None
                } else {
                    Some(uri.as_str())
                };
            }
        }
        None
    }

    pub(crate) fn default_ns(&self) -> Option<&str> {
        for (bound_prefix, uri) in self.ns_bindings.iter().rev() {
            if bound_prefix.is_empty() {
                return if uri.is_empty() {
                    None
                } else {
                    Some(uri.as_str())
                };
            }
        }
        None
    }

    pub(crate) fn next_event(&mut self) -> Result<Option<XmlEvent>, IdsError> {
        if self.pending_self_close {
            self.pending_self_close = false;
            let open = self.open_stack.pop().ok_or(IdsError::XmlSyntax {
                offset: self.offset(),
                detail: "internal empty-element stack mismatch",
            })?;
            self.ns_bindings.truncate(open.prev_ns_len);
            return Ok(Some(XmlEvent::EndElement));
        }

        loop {
            if self.pos >= self.bytes.len() {
                if !self.open_stack.is_empty() {
                    return Err(IdsError::XmlSyntax {
                        offset: self.offset(),
                        detail: "unclosed XML element at EOF",
                    });
                }
                if !self.seen_root {
                    return Err(IdsError::XmlSyntax {
                        offset: self.offset(),
                        detail: "empty XML document without root element",
                    });
                }
                return Ok(None);
            }

            if self.bytes.get(self.pos) == Some(&b'<') {
                if self.starts_with(b"<!--") {
                    self.skip_comment()?;
                    continue;
                }
                if self.starts_with(b"<?") {
                    self.skip_pi()?;
                    continue;
                }
                if self.starts_with(b"<![CDATA[") {
                    return self.parse_cdata().map(Some);
                }
                if self.starts_with(b"<!") {
                    return Err(self.reject_declaration());
                }
                if self.starts_with(b"</") {
                    return self.parse_end_tag().map(Some);
                }
                return self.parse_start_tag().map(Some);
            }

            if let Some(ev) = self.parse_text()? {
                return Ok(Some(ev));
            }
        }
    }

    fn starts_with(&self, needle: &[u8]) -> bool {
        self.bytes
            .get(self.pos..)
            .is_some_and(|rest| rest.starts_with(needle))
    }

    fn err_at(&self, rel_pos: usize, detail: &'static str) -> IdsError {
        IdsError::XmlSyntax {
            offset: self.bom_len + rel_pos,
            detail,
        }
    }

    fn skip_comment(&mut self) -> Result<(), IdsError> {
        let start = self.pos;
        self.pos += 4;
        let rest = self
            .src
            .get(self.pos..)
            .ok_or_else(|| self.err_at(start, "unterminated XML comment"))?;
        let rel_end = rest
            .find("-->")
            .ok_or_else(|| self.err_at(start, "unterminated XML comment"))?;
        let body = rest
            .get(..rel_end)
            .ok_or_else(|| self.err_at(start, "unterminated XML comment"))?;
        check_raw_xml_chars(body, self.bom_len + self.pos)?;
        self.pos += rel_end + 3;
        self.seen_non_ws_before_root |= !self.seen_root;
        Ok(())
    }

    fn skip_pi(&mut self) -> Result<(), IdsError> {
        let start = self.pos;
        self.pos += 2;
        let rest = self
            .src
            .get(self.pos..)
            .ok_or_else(|| self.err_at(start, "unterminated processing instruction"))?;
        let rel_end = rest
            .find("?>")
            .ok_or_else(|| self.err_at(start, "unterminated processing instruction"))?;
        let content = rest
            .get(..rel_end)
            .ok_or_else(|| self.err_at(start, "unterminated processing instruction"))?;
        check_raw_xml_chars(content, self.bom_len + self.pos)?;

        let target_end = content
            .find([' ', '\t', '\n', '\r'])
            .unwrap_or(content.len());
        let target = content.get(..target_end).unwrap_or_default();
        if !is_valid_ncname(target) {
            return Err(self.err_at(start + 2, "invalid processing instruction target"));
        }

        if target.eq_ignore_ascii_case("xml") {
            if target != "xml" {
                return Err(
                    self.err_at(start + 2, "XML declaration target must be lowercase 'xml'")
                );
            }
            if self.seen_root || self.seen_non_ws_before_root || start != 0 {
                return Err(self.err_at(
                    start,
                    "XML declaration is only allowed at start of document",
                ));
            }
            let tail = content.get(target_end..).unwrap_or_default();
            validate_xml_declaration(tail, self.bom_len + self.pos + target_end)?;
        } else {
            self.seen_non_ws_before_root |= !self.seen_root;
        }

        self.pos += rel_end + 2;
        Ok(())
    }

    fn reject_declaration(&self) -> IdsError {
        let tail = self.bytes.get(self.pos..).unwrap_or_default();
        if starts_with_ci_keyword(tail, b"<!DOCTYPE") {
            return self.err_at(self.pos, "<!DOCTYPE> declarations are forbidden");
        }
        if starts_with_ci_keyword(tail, b"<!ENTITY") {
            return self.err_at(self.pos, "<!ENTITY> declarations are forbidden");
        }
        self.err_at(self.pos, "unsupported XML <! declaration")
    }

    fn parse_cdata(&mut self) -> Result<XmlEvent, IdsError> {
        let start = self.pos;
        if self.open_stack.is_empty() {
            return Err(self.err_at(start, "CDATA section outside root element"));
        }
        self.pos += 9;
        let rest = self
            .src
            .get(self.pos..)
            .ok_or_else(|| self.err_at(start, "unterminated CDATA section"))?;
        let rel_end = rest
            .find("]]>")
            .ok_or_else(|| self.err_at(start, "unterminated CDATA section"))?;
        let body = rest
            .get(..rel_end)
            .ok_or_else(|| self.err_at(start, "unterminated CDATA section"))?;
        if body.len() > self.limits.max_text_bytes {
            return Err(IdsError::LimitExceeded {
                kind: "max_text_bytes",
                actual: body.len() as u64,
                limit: self.limits.max_text_bytes as u64,
            });
        }
        check_raw_xml_chars(body, self.bom_len + self.pos)?;
        self.pos += rel_end + 3;
        Ok(XmlEvent::CData(body.to_owned()))
    }

    fn parse_text(&mut self) -> Result<Option<XmlEvent>, IdsError> {
        let start = self.pos;
        let rest = self.src.get(start..).unwrap_or_default();
        let rel_end = rest.find('<').unwrap_or(rest.len());
        let raw = rest.get(..rel_end).unwrap_or_default();
        self.pos += rel_end;

        if self.open_stack.is_empty() {
            if let Some((bad_rel, _)) = raw
                .char_indices()
                .find(|&(_, ch)| !matches!(ch, ' ' | '\t' | '\n' | '\r'))
            {
                return Err(self.err_at(
                    start + bad_rel,
                    "unexpected character data outside root XML element",
                ));
            }
            if !raw.is_empty() {
                self.seen_non_ws_before_root |= !self.seen_root;
            }
            return Ok(None);
        }

        if let Some(cdend_rel) = raw.find("]]>") {
            return Err(self.err_at(start + cdend_rel, "']]>' is forbidden inside XML text"));
        }

        let decoded =
            decode_xml_text(raw, self.bom_len + start, self.limits.max_text_bytes, false)?;
        Ok(Some(XmlEvent::Text(decoded)))
    }

    fn parse_start_tag(&mut self) -> Result<XmlEvent, IdsError> {
        let start = self.pos;
        if self.seen_root && self.open_stack.is_empty() {
            return Err(self.err_at(start, "multiple root XML elements"));
        }

        let next_nodes = self.node_count.saturating_add(1);
        if next_nodes > self.limits.max_nodes {
            return Err(IdsError::LimitExceeded {
                kind: "max_nodes",
                actual: next_nodes as u64,
                limit: self.limits.max_nodes as u64,
            });
        }
        let next_depth = self.open_stack.len().saturating_add(1);
        if next_depth > self.limits.max_depth {
            return Err(IdsError::LimitExceeded {
                kind: "max_depth",
                actual: next_depth as u64,
                limit: self.limits.max_depth as u64,
            });
        }

        self.pos += 1;
        let qname = self.read_qname()?;
        let (elem_prefix, elem_local) = split_qname(qname, self.bom_len + start + 1)?;

        let mut raw_attrs: Vec<(&'a str, String, usize)> = Vec::new();
        let is_empty;
        loop {
            let saw_ws = self.skip_ws();
            let Some(&b) = self.bytes.get(self.pos) else {
                return Err(self.err_at(start, "unterminated XML start tag"));
            };
            if b == b'>' {
                self.pos += 1;
                is_empty = false;
                break;
            }
            if b == b'/' {
                self.pos += 1;
                if self.bytes.get(self.pos) != Some(&b'>') {
                    return Err(self.err_at(self.pos, "expected '>' after '/' in empty tag"));
                }
                self.pos += 1;
                is_empty = true;
                break;
            }
            if !saw_ws {
                return Err(self.err_at(self.pos, "expected whitespace before XML attribute"));
            }

            if raw_attrs.len() >= self.limits.max_attrs_per_node {
                return Err(IdsError::LimitExceeded {
                    kind: "max_attrs_per_node",
                    actual: (raw_attrs.len() + 1) as u64,
                    limit: self.limits.max_attrs_per_node as u64,
                });
            }

            let attr_pos = self.pos;
            let attr_qname = self.read_qname()?;
            if raw_attrs
                .iter()
                .any(|(existing, _, _)| *existing == attr_qname)
            {
                return Err(self.err_at(attr_pos, "duplicate XML attribute"));
            }

            let _ = self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b'=') {
                return Err(self.err_at(self.pos, "expected '=' after XML attribute name"));
            }
            self.pos += 1;
            let _ = self.skip_ws();
            let value = self.read_attr_value()?;
            raw_attrs.push((attr_qname, value, attr_pos));
        }

        let prev_ns_len = self.ns_bindings.len();
        for (aqname, val, attr_pos) in &raw_attrs {
            if *aqname == "xmlns" {
                self.ns_bindings.push((String::new(), val.clone()));
            } else if let Some(prefix) = aqname.strip_prefix("xmlns:") {
                if !is_valid_ncname(prefix) || prefix == "xml" || prefix == "xmlns" {
                    return Err(self.err_at(*attr_pos, "invalid XML namespace prefix declaration"));
                }
                if val.is_empty() {
                    return Err(self.err_at(*attr_pos, "empty namespace URI for prefix binding"));
                }
                self.ns_bindings.push((prefix.to_owned(), val.clone()));
            }
        }

        let elem_ns = if let Some(prefix) = elem_prefix {
            let Some(uri) = self.resolve_prefix(prefix) else {
                self.ns_bindings.truncate(prev_ns_len);
                return Err(self.err_at(start + 1, "undeclared XML namespace prefix"));
            };
            Some(uri.to_owned())
        } else {
            self.default_ns().map(str::to_owned)
        };

        let mut resolved_attrs = Vec::with_capacity(raw_attrs.len());
        for (aqname, val, attr_pos) in raw_attrs {
            if aqname == "xmlns" || aqname.starts_with("xmlns:") {
                continue;
            }
            let (aprefix, alocal) = match split_qname(aqname, self.bom_len + attr_pos) {
                Ok(parts) => parts,
                Err(err) => {
                    self.ns_bindings.truncate(prev_ns_len);
                    return Err(err);
                }
            };
            let ans = if let Some(prefix) = aprefix {
                let Some(uri) = self.resolve_prefix(prefix) else {
                    self.ns_bindings.truncate(prev_ns_len);
                    return Err(self.err_at(attr_pos, "undeclared XML attribute namespace prefix"));
                };
                Some(uri.to_owned())
            } else {
                None
            };
            if resolved_attrs
                .iter()
                .any(|existing: &XmlAttr| existing.ns == ans && existing.local == alocal)
            {
                self.ns_bindings.truncate(prev_ns_len);
                return Err(self.err_at(attr_pos, "duplicate expanded XML attribute"));
            }
            resolved_attrs.push(XmlAttr {
                ns: ans,
                local: alocal.to_owned(),
                value: val,
            });
        }

        self.node_count = next_nodes;
        self.seen_root = true;
        self.pending_self_close = is_empty;
        let local_owned = elem_local.to_owned();
        self.open_stack.push(OpenElement { qname, prev_ns_len });

        Ok(XmlEvent::StartElement {
            ns: elem_ns,
            local: local_owned,
            attrs: resolved_attrs,
        })
    }

    fn parse_end_tag(&mut self) -> Result<XmlEvent, IdsError> {
        let start = self.pos;
        self.pos += 2;
        let close_qname = self.read_qname()?;
        let _ = self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'>') {
            return Err(self.err_at(self.pos, "expected '>' after closing XML tag name"));
        }
        self.pos += 1;

        let open = self
            .open_stack
            .pop()
            .ok_or_else(|| self.err_at(start, "unexpected closing XML tag"))?;
        if open.qname != close_qname {
            self.ns_bindings.truncate(open.prev_ns_len);
            return Err(self.err_at(start, "mismatched closing XML tag"));
        }
        self.ns_bindings.truncate(open.prev_ns_len);
        Ok(XmlEvent::EndElement)
    }

    fn read_qname(&mut self) -> Result<&'a str, IdsError> {
        let start = self.pos;
        let rest = self.src.get(start..).unwrap_or_default();
        let mut end = 0usize;
        for (idx, ch) in rest.char_indices() {
            if is_name_char_with_colon(ch) {
                end = idx + ch.len_utf8();
            } else {
                break;
            }
        }
        if end == 0 {
            return Err(self.err_at(start, "expected XML element or attribute name"));
        }
        self.pos += end;
        let qname = rest.get(..end).unwrap_or_default();
        let _ = split_qname(qname, self.bom_len + start)?;
        Ok(qname)
    }

    fn read_attr_value(&mut self) -> Result<String, IdsError> {
        let quote_pos = self.pos;
        let Some(&quote) = self.bytes.get(quote_pos) else {
            return Err(self.err_at(quote_pos, "expected quoted XML attribute value"));
        };
        if quote != b'"' && quote != b'\'' {
            return Err(self.err_at(quote_pos, "expected quote around XML attribute value"));
        }
        self.pos += 1;
        let val_start = self.pos;
        let rest = self
            .src
            .get(val_start..)
            .ok_or_else(|| self.err_at(quote_pos, "unterminated XML attribute value"))?;
        let quote_char = char::from(quote);
        let rel_end = rest
            .find(quote_char)
            .ok_or_else(|| self.err_at(quote_pos, "unterminated XML attribute value"))?;
        let raw = rest
            .get(..rel_end)
            .ok_or_else(|| self.err_at(quote_pos, "unterminated XML attribute value"))?;
        self.pos += rel_end + 1;
        decode_xml_text(
            raw,
            self.bom_len + val_start,
            self.limits.max_text_bytes,
            true,
        )
    }

    fn skip_ws(&mut self) -> bool {
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
        self.pos > start
    }
}

fn starts_with_ci_keyword(haystack: &[u8], prefix_upper: &[u8]) -> bool {
    if haystack.len() < prefix_upper.len() {
        return false;
    }
    let Some(head) = haystack.get(..prefix_upper.len()) else {
        return false;
    };
    if !head.eq_ignore_ascii_case(prefix_upper) {
        return false;
    }
    match haystack.get(prefix_upper.len()) {
        None => true,
        Some(&next) => !is_name_char_with_colon(char::from(next)),
    }
}

fn validate_xml_declaration(tail: &str, base_offset: usize) -> Result<(), IdsError> {
    let bytes = tail.as_bytes();
    let mut pos = 0usize;
    let mut seen_version = false;

    while pos < bytes.len() {
        if skip_decl_ws(bytes, &mut pos) == 0 {
            return Err(IdsError::XmlSyntax {
                offset: base_offset + pos,
                detail: "expected whitespace in XML declaration",
            });
        }
        if pos >= bytes.len() {
            break;
        }
        let key_start = pos;
        while bytes.get(pos).is_some_and(|b| b.is_ascii_alphabetic()) {
            pos += 1;
        }
        let key = tail.get(key_start..pos).unwrap_or_default();
        if key.is_empty() {
            return Err(IdsError::XmlSyntax {
                offset: base_offset + pos,
                detail: "invalid attribute in XML declaration",
            });
        }
        let _ = skip_decl_ws(bytes, &mut pos);
        if bytes.get(pos) != Some(&b'=') {
            return Err(IdsError::XmlSyntax {
                offset: base_offset + pos,
                detail: "expected '=' in XML declaration",
            });
        }
        pos += 1;
        let _ = skip_decl_ws(bytes, &mut pos);
        let Some(&quote) = bytes.get(pos) else {
            return Err(IdsError::XmlSyntax {
                offset: base_offset + pos,
                detail: "expected quoted value in XML declaration",
            });
        };
        if quote != b'"' && quote != b'\'' {
            return Err(IdsError::XmlSyntax {
                offset: base_offset + pos,
                detail: "expected quote in XML declaration",
            });
        }
        pos += 1;
        let val_start = pos;
        while bytes.get(pos).is_some_and(|&b| b != quote) {
            pos += 1;
        }
        if bytes.get(pos) != Some(&quote) {
            return Err(IdsError::XmlSyntax {
                offset: base_offset + val_start,
                detail: "unterminated value in XML declaration",
            });
        }
        let val = tail.get(val_start..pos).unwrap_or_default();
        pos += 1;

        match key {
            "version" => {
                if seen_version || val.is_empty() {
                    return Err(IdsError::XmlSyntax {
                        offset: base_offset + key_start,
                        detail: "invalid version in XML declaration",
                    });
                }
                seen_version = true;
            }
            "encoding" => {
                if !val.eq_ignore_ascii_case("utf-8") {
                    return Err(IdsError::UnsupportedFeature {
                        kind: "encoding",
                        name: val.to_owned(),
                    });
                }
            }
            "standalone" => {
                if val != "yes" && val != "no" {
                    return Err(IdsError::XmlSyntax {
                        offset: base_offset + val_start,
                        detail: "standalone in XML declaration must be 'yes' or 'no'",
                    });
                }
            }
            _ => {
                return Err(IdsError::XmlSyntax {
                    offset: base_offset + key_start,
                    detail: "unknown pseudo-attribute in XML declaration",
                });
            }
        }
    }

    Ok(())
}

fn skip_decl_ws(bytes: &[u8], pos: &mut usize) -> usize {
    let start = *pos;
    while bytes
        .get(*pos)
        .is_some_and(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
    {
        *pos += 1;
    }
    *pos - start
}

fn check_raw_xml_chars(s: &str, base_offset: usize) -> Result<(), IdsError> {
    for (idx, ch) in s.char_indices() {
        if !is_valid_xml_char(u32::from(ch)) {
            return Err(IdsError::XmlSyntax {
                offset: base_offset + idx,
                detail: "forbidden control or noncharacter in XML",
            });
        }
    }
    Ok(())
}

fn decode_xml_text(
    raw: &str,
    base_offset: usize,
    max_text_bytes: usize,
    is_attr: bool,
) -> Result<String, IdsError> {
    let mut out = String::with_capacity(raw.len().min(max_text_bytes));
    let mut i = 0usize;
    let bytes = raw.as_bytes();

    while i < bytes.len() {
        let Some(&b) = bytes.get(i) else {
            break;
        };
        if b == b'<' && is_attr {
            return Err(IdsError::XmlSyntax {
                offset: base_offset + i,
                detail: "'<' is forbidden inside XML attribute values",
            });
        }
        if b == b'&' {
            let after_amp = raw.get(i + 1..).unwrap_or_default();
            let Some(semi_rel) = after_amp.find(';') else {
                return Err(IdsError::XmlSyntax {
                    offset: base_offset + i,
                    detail: "unterminated XML entity reference",
                });
            };
            if semi_rel == 0 || semi_rel > 24 {
                return Err(IdsError::XmlSyntax {
                    offset: base_offset + i,
                    detail: "malformed XML entity reference",
                });
            }
            let entity = after_amp.get(..semi_rel).unwrap_or_default();
            let ch = decode_entity_ref(entity, base_offset + i)?;
            push_char_bounded(&mut out, ch, max_text_bytes)?;
            i += 1 + semi_rel + 1;
        } else if b < 0x80 {
            if !is_valid_xml_char(u32::from(b)) {
                return Err(IdsError::XmlSyntax {
                    offset: base_offset + i,
                    detail: "forbidden control character in XML",
                });
            }
            push_char_bounded(&mut out, char::from(b), max_text_bytes)?;
            i += 1;
        } else {
            let rest = raw.get(i..).ok_or(IdsError::XmlSyntax {
                offset: base_offset + i,
                detail: "invalid UTF-8 boundary in XML text",
            })?;
            let ch = rest.chars().next().ok_or(IdsError::XmlSyntax {
                offset: base_offset + i,
                detail: "unexpected end of UTF-8 character",
            })?;
            if !is_valid_xml_char(u32::from(ch)) {
                return Err(IdsError::XmlSyntax {
                    offset: base_offset + i,
                    detail: "forbidden Unicode noncharacter in XML",
                });
            }
            push_char_bounded(&mut out, ch, max_text_bytes)?;
            i += ch.len_utf8();
        }
    }

    Ok(out)
}

fn push_char_bounded(out: &mut String, ch: char, max_text_bytes: usize) -> Result<(), IdsError> {
    let next_len = out.len().saturating_add(ch.len_utf8());
    if next_len > max_text_bytes {
        return Err(IdsError::LimitExceeded {
            kind: "max_text_bytes",
            actual: next_len as u64,
            limit: max_text_bytes as u64,
        });
    }
    out.push(ch);
    Ok(())
}

fn decode_entity_ref(entity: &str, offset: usize) -> Result<char, IdsError> {
    match entity {
        "amp" => Ok('&'),
        "lt" => Ok('<'),
        "gt" => Ok('>'),
        "quot" => Ok('"'),
        "apos" => Ok('\''),
        _ => {
            if let Some(hex) = entity.strip_prefix("#x") {
                parse_numeric_char_ref(hex, 16, offset)
            } else if let Some(dec) = entity.strip_prefix('#') {
                parse_numeric_char_ref(dec, 10, offset)
            } else {
                Err(IdsError::XmlSyntax {
                    offset,
                    detail: "unknown XML entity reference",
                })
            }
        }
    }
}

fn parse_numeric_char_ref(digits: &str, radix: u32, offset: usize) -> Result<char, IdsError> {
    if digits.is_empty() {
        return Err(IdsError::XmlSyntax {
            offset,
            detail: "empty numeric character reference",
        });
    }
    let mut cp = 0_u32;
    for b in digits.bytes() {
        let d = match (radix, b) {
            (_, b'0'..=b'9') => u32::from(b - b'0'),
            (16, b'a'..=b'f') => u32::from(b - b'a' + 10),
            (16, b'A'..=b'F') => u32::from(b - b'A' + 10),
            _ => {
                return Err(IdsError::XmlSyntax {
                    offset,
                    detail: "invalid digit in numeric character reference",
                });
            }
        };
        cp = cp
            .checked_mul(radix)
            .and_then(|v| v.checked_add(d))
            .ok_or(IdsError::XmlSyntax {
                offset,
                detail: "character reference out of Unicode range",
            })?;
        if cp > 0x10_FFFF {
            return Err(IdsError::XmlSyntax {
                offset,
                detail: "character reference out of Unicode range",
            });
        }
    }
    if !is_valid_xml_char(cp) {
        return Err(IdsError::XmlSyntax {
            offset,
            detail: "character reference is surrogate or forbidden XML character",
        });
    }
    char::from_u32(cp).ok_or(IdsError::XmlSyntax {
        offset,
        detail: "invalid Unicode scalar in character reference",
    })
}

fn is_valid_xml_char(cp: u32) -> bool {
    matches!(
        cp,
        0x9 | 0xA | 0xD | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10_FFFF
    )
}

fn is_name_start_nc(ch: char) -> bool {
    ch.is_ascii_alphabetic()
        || ch == '_'
        || (ch >= '\u{80}' && !matches!(ch, '\u{FFFE}' | '\u{FFFF}'))
}

fn is_name_char_nc(ch: char) -> bool {
    is_name_start_nc(ch) || ch.is_ascii_digit() || ch == '-' || ch == '.'
}

fn is_name_char_with_colon(ch: char) -> bool {
    is_name_char_nc(ch) || ch == ':'
}

fn is_valid_ncname(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    is_name_start_nc(first) && chars.all(is_name_char_nc)
}

pub(crate) fn split_qname(qname: &str, offset: usize) -> Result<(Option<&str>, &str), IdsError> {
    if let Some((prefix, rest)) = qname.split_once(':') {
        if rest.contains(':') || !is_valid_ncname(prefix) || !is_valid_ncname(rest) {
            return Err(IdsError::XmlSyntax {
                offset,
                detail: "malformed XML qualified name",
            });
        }
        Ok((Some(prefix), rest))
    } else if is_valid_ncname(qname) {
        Ok((None, qname))
    } else {
        Err(IdsError::XmlSyntax {
            offset,
            detail: "malformed XML name",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{IdsLimits, XmlAttr, XmlEvent, XmlReader};
    use crate::IdsError;

    fn collect_events(xml: &[u8], limits: &IdsLimits) -> Result<Vec<XmlEvent>, IdsError> {
        let mut reader = XmlReader::new(xml, limits)?;
        let mut out = Vec::new();
        while let Some(ev) = reader.next_event()? {
            out.push(ev);
        }
        Ok(out)
    }

    #[test]
    fn parses_bom_declaration_entities_cdata_and_namespaces()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut xml = Vec::from(&[0xEF, 0xBB, 0xBF][..]);
        xml.extend_from_slice(
            br#"<?xml version="1.0" encoding="UTF-8"?>
<!-- leading comment -->
<?custom-pi arg="ignored"?>
<ids:ids xmlns:ids="http://standards.buildingsmart.org/IDS" xmlns:xs="http://www.w3.org/2001/XMLSchema">
  <child xmlns="urn:inner" attr="&amp;&lt;&gt;&quot;&apos;&#65;&#x3B1;">
    <![CDATA[a & b < c > d]]>
    <xs:pattern value="[A-Z]+"/>
  </child>
</ids:ids>"#,
        );

        let events = collect_events(&xml, &IdsLimits::default())?;
        assert!(matches!(
            &events[0],
            XmlEvent::StartElement { ns: Some(ns), local, .. }
            if ns == "http://standards.buildingsmart.org/IDS" && local == "ids"
        ));
        assert!(matches!(
            &events[2],
            XmlEvent::StartElement { ns: Some(ns), local, attrs }
            if ns == "urn:inner"
                && local == "child"
                && attrs == &[XmlAttr {
                    ns: None,
                    local: "attr".to_owned(),
                    value: "&<>\"'Aα".to_owned(),
                }]
        ));
        assert!(events.contains(&XmlEvent::CData("a & b < c > d".to_owned())));
        assert!(events.iter().any(|ev| matches!(
            ev,
            XmlEvent::StartElement { ns: Some(ns), local, .. }
            if ns == "http://www.w3.org/2001/XMLSchema" && local == "pattern"
        )));
        assert_eq!(events.last(), Some(&XmlEvent::EndElement));
        assert_eq!(
            events
                .iter()
                .filter(|ev| matches!(ev, XmlEvent::StartElement { .. }))
                .count(),
            3
        );
        assert_eq!(
            events
                .iter()
                .filter(|ev| matches!(ev, XmlEvent::EndElement))
                .count(),
            3
        );
        Ok(())
    }

    #[test]
    fn rejects_doctype_entity_bad_encoding_surrogates_and_controls() {
        let limits = IdsLimits::default();

        for hostile in [
            b"<!DOCTYPE ids [ <!ENTITY x 'boom'> ]><ids/>".as_slice(),
            b"<!ENTITY foo 'bar'><ids/>".as_slice(),
            b"<ids>&unknown;</ids>".as_slice(),
            b"<ids>&#xD800;</ids>".as_slice(),
            b"<ids>&#0;</ids>".as_slice(),
            b"<ids>&#x08;</ids>".as_slice(),
            b"<ids>\x01</ids>".as_slice(),
            b"<a></b>".as_slice(),
            b"<ids:ids/>".as_slice(),
            b"<a/><b/>".as_slice(),
        ] {
            assert!(
                matches!(
                    collect_events(hostile, &limits),
                    Err(IdsError::XmlSyntax { .. })
                ),
                "expected XmlSyntax for {:?}",
                String::from_utf8_lossy(hostile)
            );
        }

        let latin1 = br#"<?xml version="1.0" encoding="ISO-8859-1"?><ids/>"#;
        assert!(matches!(
            collect_events(latin1, &limits),
            Err(IdsError::UnsupportedFeature {
                kind: "encoding",
                ..
            })
        ));
    }

    #[test]
    fn enforces_all_xml_limits() {
        assert!(matches!(
            collect_events(
                b"<ids/>",
                &IdsLimits {
                    max_xml_bytes: 3,
                    ..IdsLimits::default()
                }
            ),
            Err(IdsError::LimitExceeded {
                kind: "max_xml_bytes",
                ..
            })
        ));

        assert!(matches!(
            collect_events(
                b"<a><b><c/></b></a>",
                &IdsLimits {
                    max_depth: 2,
                    ..IdsLimits::default()
                }
            ),
            Err(IdsError::LimitExceeded {
                kind: "max_depth",
                ..
            })
        ));

        assert!(matches!(
            collect_events(
                b"<a><b/><c/></a>",
                &IdsLimits {
                    max_nodes: 2,
                    ..IdsLimits::default()
                }
            ),
            Err(IdsError::LimitExceeded {
                kind: "max_nodes",
                ..
            })
        ));

        assert!(matches!(
            collect_events(
                b"<a x='1' y='2'/>",
                &IdsLimits {
                    max_attrs_per_node: 1,
                    ..IdsLimits::default()
                }
            ),
            Err(IdsError::LimitExceeded {
                kind: "max_attrs_per_node",
                ..
            })
        ));

        assert!(matches!(
            collect_events(
                b"<a>abcdef</a>",
                &IdsLimits {
                    max_text_bytes: 4,
                    ..IdsLimits::default()
                }
            ),
            Err(IdsError::LimitExceeded {
                kind: "max_text_bytes",
                ..
            })
        ));
    }
}
