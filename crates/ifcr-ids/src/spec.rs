use std::io::{ErrorKind, Read};

use crate::IdsError;
use crate::xml::{IdsLimits, XmlAttr, XmlEvent, XmlReader, split_qname};

const IDS_NS: &str = "http://standards.buildingsmart.org/IDS";
const XSD_NS: &str = "http://www.w3.org/2001/XMLSchema";

const ALLOWED_PART_OF_RELATIONS: [&str; 6] = [
    "IFCRELAGGREGATES",
    "IFCRELASSIGNSTOGROUP",
    "IFCRELCONTAINEDINSPATIALSTRUCTURE",
    "IFCRELNESTS",
    "IFCRELVOIDSELEMENT",
    "IFCRELFILLSELEMENT",
];

/// Requirement or specification cardinality in IDS 1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Cardinality {
    /// Must exist (`minOccurs="1"`, `maxOccurs="unbounded"`, or `cardinality="required"`).
    Required,
    /// May be absent, but if present must match (`minOccurs="0"`, `maxOccurs="unbounded"`, or `cardinality="optional"`).
    Optional,
    /// Must not exist or match (`minOccurs="0"`, `maxOccurs="0"`, or `cardinality="prohibited"`).
    Prohibited,
}

/// Document-level metadata from the IDS `<info>` element.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IdsInfo {
    /// Document title (`<title>`).
    pub title: Option<String>,
    /// Copyright statement (`<copyright>`).
    pub copyright: Option<String>,
    /// Specification version string (`<version>`).
    pub version: Option<String>,
    /// Specification description (`<description>`).
    pub description: Option<String>,
    /// Author identifier or email (`<author>`).
    pub author: Option<String>,
    /// Publication date (`<date>`).
    pub date: Option<String>,
    /// Delivery purpose (`<purpose>`).
    pub purpose: Option<String>,
    /// Project milestone (`<milestone>`).
    pub milestone: Option<String>,
}

/// Pre-compiled bounded Thompson NFA for an implicitly anchored XSD `pattern`.
#[derive(Debug, Clone)]
pub struct CompiledPattern {
    raw: String,
    start: usize,
    states: Vec<NfaState>,
}

impl PartialEq for CompiledPattern {
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}

impl Eq for CompiledPattern {}

impl CompiledPattern {
    /// Compiles an XSD regex `pattern` into a bounded Thompson NFA enforcing `limits`.
    ///
    /// Supports literals, `.`, `\d`, `\w`, `\s` (and uppercase negations), `[...]` and `[^...]`
    /// character classes, `*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}`, `(...)`, and `|`. Rejects
    /// backreferences and unsupported escapes with [`IdsError::UnsupportedFeature`].
    pub fn compile(pattern: &str, limits: &IdsLimits) -> Result<Self, IdsError> {
        if pattern.len() > limits.max_pattern_bytes {
            return Err(IdsError::LimitExceeded {
                kind: "max_pattern_bytes",
                actual: pattern.len() as u64,
                limit: limits.max_pattern_bytes as u64,
            });
        }
        if limits.max_pattern_states == 0 {
            return Err(IdsError::LimitExceeded {
                kind: "max_pattern_states",
                actual: 1,
                limit: 0,
            });
        }

        let (nodes, root) = parse_regex_ast(pattern, limits.max_pattern_states)?;
        let mut compiler = NfaCompiler::new(limits.max_pattern_states);
        let frag = compiler.compile_node(&nodes, root, 0)?;
        let match_state = compiler.push_state(NfaState::Match)?;
        compiler.patch(&frag.outs, match_state);

        Ok(Self {
            raw: pattern.to_owned(),
            start: frag.start,
            states: compiler.states,
        })
    }

    /// Returns the original raw XSD pattern string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.raw
    }

    /// Returns `true` if `input` matches the entire pattern from start to end.
    #[must_use]
    pub fn matches(&self, input: &str) -> bool {
        if self.states.is_empty() {
            return false;
        }
        let mut current = Vec::new();
        let mut next = Vec::new();
        let mut visited = vec![0_u32; self.states.len()];
        let mut work = Vec::new();
        let mut gen_id = 1_u32;

        epsilon_closure(
            self.start,
            &self.states,
            &mut current,
            &mut visited,
            &mut work,
            gen_id,
        );

        for ch in input.chars() {
            next.clear();
            gen_id = gen_id.wrapping_add(1);
            if gen_id == 0 {
                visited.fill(0);
                gen_id = 1;
            }
            for &state_id in &current {
                if let Some(NfaState::Step { matcher, out }) = self.states.get(state_id)
                    && matcher.matches(ch)
                {
                    epsilon_closure(
                        *out,
                        &self.states,
                        &mut next,
                        &mut visited,
                        &mut work,
                        gen_id,
                    );
                }
            }
            std::mem::swap(&mut current, &mut next);
            if current.is_empty() {
                return false;
            }
        }

        current
            .iter()
            .any(|&s| matches!(self.states.get(s), Some(NfaState::Match)))
    }
}

/// IDS value constraint (`<simpleValue>` or `<xs:restriction>`).
#[derive(Debug, Clone, PartialEq)]
pub enum IdsValue {
    /// Exact literal match (`<simpleValue>`).
    Simple(String),
    /// XSD restriction (`<xs:restriction>`).
    Restriction {
        /// Local XSD base type name (for example `"string"`, `"double"`, or `"integer"`).
        base: String,
        /// Allowed enumeration literals (`<xs:enumeration>`).
        enumeration: Vec<String>,
        /// Inclusive numeric lower bound (`<xs:minInclusive>`).
        min_inclusive: Option<f64>,
        /// Inclusive numeric upper bound (`<xs:maxInclusive>`).
        max_inclusive: Option<f64>,
        /// Exclusive numeric lower bound (`<xs:minExclusive>`).
        min_exclusive: Option<f64>,
        /// Exclusive numeric upper bound (`<xs:maxExclusive>`).
        max_exclusive: Option<f64>,
        /// Minimum character length (`<xs:minLength>` or `<xs:length>`).
        min_length: Option<usize>,
        /// Maximum character length (`<xs:maxLength>` or `<xs:length>`).
        max_length: Option<usize>,
        /// Pre-compiled bounded Thompson NFA pattern (`<xs:pattern>`).
        pattern: Option<CompiledPattern>,
    },
}

/// Individual IDS 1.0 facet predicate.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum Facet {
    /// IFC entity class and optional `PredefinedType` constraint (`<entity>`).
    Entity {
        /// Uppercase IFC class name constraint (`<name>`).
        name: IdsValue,
        /// Optional `PredefinedType` constraint (`<predefinedType>`).
        predefined_type: Option<IdsValue>,
    },
    /// IFC EXPRESS attribute constraint (`<attribute>`).
    Attribute {
        /// Attribute name constraint (`<name>`).
        name: IdsValue,
        /// Optional attribute value constraint (`<value>`).
        value: Option<IdsValue>,
    },
    /// IFC property set or element quantity constraint (`<property>`).
    Property {
        /// Property set or quantity set name constraint (`<propertySet>`).
        property_set: IdsValue,
        /// Property or quantity name constraint (`<baseName>`).
        base_name: IdsValue,
        /// Optional value constraint (`<value>`).
        value: Option<IdsValue>,
        /// Optional IFC data type name (`dataType` attribute, for example `"IFCLABEL"`).
        data_type: Option<String>,
    },
    /// Hierarchical containment, aggregation, nesting, filling, or group membership (`<partOf>`).
    PartOf {
        /// Ancestor or group entity constraint (always a [`Facet::Entity`]).
        entity: Box<Facet>,
        /// Optional IFC relationship type filter (for example `"IFCRELAGGREGATES"`).
        relation: Option<String>,
    },
}

/// Requirement facet paired with its facet-level cardinality.
#[derive(Debug, Clone, PartialEq)]
pub struct RequirementFacet {
    /// Requirement facet predicate.
    pub facet: Facet,
    /// Cardinality (`Required`, `Optional`, or `Prohibited`).
    pub cardinality: Cardinality,
}

/// One IDS `<specification>` rule combining applicability, requirements, and cardinality.
#[derive(Debug, Clone, PartialEq)]
pub struct Specification {
    /// Human-readable specification name (`name` attribute).
    pub name: String,
    /// Target IFC schema version tokens (`ifcVersion` attribute).
    pub ifc_versions: Vec<String>,
    /// Optional machine-readable specification identifier (`identifier` attribute).
    pub identifier: Option<String>,
    /// Optional specification description (`description` attribute).
    pub description: Option<String>,
    /// Optional authoring instructions (`instructions` attribute).
    pub instructions: Option<String>,
    /// Specification-level applicability cardinality derived from `minOccurs` / `maxOccurs`.
    pub cardinality: Cardinality,
    /// Applicability facets (conjunctive filter selecting candidate IFC entities).
    pub applicability: Vec<Facet>,
    /// Requirement facets evaluated against every applicable entity.
    pub requirements: Vec<RequirementFacet>,
}

/// Parsed buildingSMART IDS 1.0 specification document.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IdsDocument {
    /// Document metadata from `<info>`.
    pub info: IdsInfo,
    /// Ordered list of `<specification>` entries.
    pub specifications: Vec<Specification>,
}

/// Parses an IDS 1.0 XML specification from an in-memory byte slice.
pub fn parse_ids_bytes(bytes: &[u8], limits: &IdsLimits) -> Result<IdsDocument, IdsError> {
    let mut reader = XmlReader::new(bytes, limits)?;
    parse_ids_doc(&mut reader, limits)
}

/// Parses an IDS 1.0 XML specification from any `std::io::Read` stream within `limits.max_xml_bytes`.
pub fn parse_ids_reader<R: Read>(
    reader: &mut R,
    limits: &IdsLimits,
) -> Result<IdsDocument, IdsError> {
    let mut buf = Vec::new();
    let mut chunk = [0_u8; 64 * 1024];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let next_len = buf.len().saturating_add(n);
                if next_len > limits.max_xml_bytes {
                    return Err(IdsError::LimitExceeded {
                        kind: "max_xml_bytes",
                        actual: next_len as u64,
                        limit: limits.max_xml_bytes as u64,
                    });
                }
                if let Some(slice) = chunk.get(..n) {
                    buf.extend_from_slice(slice);
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(IdsError::Io(err)),
        }
    }
    parse_ids_bytes(&buf, limits)
}

struct Parser<'a, 'b> {
    reader: &'a mut XmlReader<'b>,
    limits: &'b IdsLimits,
    uses_ids_ns: bool,
}

impl<'a, 'b> Parser<'a, 'b> {
    fn check_ids_elem(&self, ns: Option<&str>, local: &str) -> Result<(), IdsError> {
        let valid_ns = if self.uses_ids_ns {
            ns == Some(IDS_NS)
        } else {
            ns.is_none()
        };
        if !valid_ns {
            return Err(IdsError::InvalidSpec {
                detail: format!("unexpected XML namespace on IDS element <{local}>"),
            });
        }
        Ok(())
    }

    fn check_xsd_elem(&self, ns: Option<&str>, local: &str) -> Result<(), IdsError> {
        let valid_ns = match ns {
            Some(XSD_NS) => true,
            None => !self.uses_ids_ns,
            Some(_) => false,
        };
        if !valid_ns {
            return Err(IdsError::InvalidSpec {
                detail: format!("unexpected XML namespace on XSD element <{local}>"),
            });
        }
        Ok(())
    }

    fn next_non_ws_event(&mut self) -> Result<Option<XmlEvent>, IdsError> {
        while let Some(ev) = self.reader.next_event()? {
            match ev {
                XmlEvent::Text(ref s) if is_xml_whitespace(s) => continue,
                XmlEvent::Text(_) | XmlEvent::CData(_) => {
                    return Err(IdsError::InvalidSpec {
                        detail: "unexpected character data inside IDS structural element"
                            .to_owned(),
                    });
                }
                other => return Ok(Some(other)),
            }
        }
        Ok(None)
    }

    fn read_text_element(&mut self, tag: &str) -> Result<String, IdsError> {
        let mut out = String::new();
        while let Some(ev) = self.reader.next_event()? {
            match ev {
                XmlEvent::Text(s) | XmlEvent::CData(s) => {
                    let next_len = out.len().saturating_add(s.len());
                    if next_len > self.limits.max_text_bytes {
                        return Err(IdsError::LimitExceeded {
                            kind: "max_text_bytes",
                            actual: next_len as u64,
                            limit: self.limits.max_text_bytes as u64,
                        });
                    }
                    out.push_str(&s);
                }
                XmlEvent::EndElement => return Ok(out),
                XmlEvent::StartElement { local, .. } => {
                    return Err(IdsError::InvalidSpec {
                        detail: format!("unexpected child <{local}> inside text element <{tag}>"),
                    });
                }
            }
        }
        Err(IdsError::XmlSyntax {
            offset: self.reader.offset(),
            detail: "unexpected EOF inside text element",
        })
    }

    fn expect_empty_element(&mut self, tag: &str) -> Result<(), IdsError> {
        match self.next_non_ws_event()? {
            Some(XmlEvent::EndElement) => Ok(()),
            Some(XmlEvent::StartElement { local, .. }) => Err(IdsError::InvalidSpec {
                detail: format!("unexpected child <{local}> inside empty element <{tag}>"),
            }),
            None | Some(_) => Err(IdsError::InvalidSpec {
                detail: format!("unclosed element <{tag}>"),
            }),
        }
    }
}

fn parse_ids_doc<'a>(
    reader: &mut XmlReader<'a>,
    limits: &'a IdsLimits,
) -> Result<IdsDocument, IdsError> {
    let Some(first) = reader.next_event()? else {
        return Err(IdsError::InvalidSpec {
            detail: "empty IDS document".to_owned(),
        });
    };
    let XmlEvent::StartElement { ns, local, attrs } = first else {
        return Err(IdsError::InvalidSpec {
            detail: "expected <ids> root element".to_owned(),
        });
    };
    if local != "ids" {
        return Err(IdsError::InvalidSpec {
            detail: format!("expected <ids> root element, found <{local}>"),
        });
    }
    let uses_ids_ns = match ns.as_deref() {
        Some(IDS_NS) => true,
        None => false,
        Some(other) => {
            return Err(IdsError::InvalidSpec {
                detail: format!("unexpected root XML namespace '{other}'"),
            });
        }
    };
    reject_unknown_attrs(&attrs, &[], "ids")?;

    let mut p = Parser {
        reader,
        limits,
        uses_ids_ns,
    };

    let mut info = IdsInfo::default();
    let mut seen_info = false;
    let mut specifications = None;

    while let Some(ev) = p.next_non_ws_event()? {
        match ev {
            XmlEvent::StartElement { ns, local, attrs } => {
                p.check_ids_elem(ns.as_deref(), &local)?;
                match local.as_str() {
                    "info" => {
                        if seen_info || specifications.is_some() {
                            return Err(IdsError::InvalidSpec {
                                detail: "<info> must appear at most once before <specifications>"
                                    .to_owned(),
                            });
                        }
                        reject_unknown_attrs(&attrs, &[], "info")?;
                        info = parse_info(&mut p)?;
                        seen_info = true;
                    }
                    "specifications" => {
                        if specifications.is_some() {
                            return Err(IdsError::InvalidSpec {
                                detail: "duplicate <specifications> element".to_owned(),
                            });
                        }
                        reject_unknown_attrs(&attrs, &[], "specifications")?;
                        specifications = Some(parse_specifications(&mut p)?);
                    }
                    other => {
                        return Err(IdsError::InvalidSpec {
                            detail: format!("unexpected element <{other}> inside <ids>"),
                        });
                    }
                }
            }
            XmlEvent::EndElement => break,
            _ => {}
        }
    }

    let specifications = specifications.ok_or_else(|| IdsError::InvalidSpec {
        detail: "missing required <specifications> element".to_owned(),
    })?;

    Ok(IdsDocument {
        info,
        specifications,
    })
}

fn parse_info(p: &mut Parser<'_, '_>) -> Result<IdsInfo, IdsError> {
    let mut info = IdsInfo::default();
    while let Some(ev) = p.next_non_ws_event()? {
        match ev {
            XmlEvent::StartElement { ns, local, attrs } => {
                p.check_ids_elem(ns.as_deref(), &local)?;
                reject_unknown_attrs(&attrs, &[], &local)?;
                let text = p.read_text_element(&local)?;
                let slot = match local.as_str() {
                    "title" => &mut info.title,
                    "copyright" => &mut info.copyright,
                    "version" => &mut info.version,
                    "description" => &mut info.description,
                    "author" => &mut info.author,
                    "date" => &mut info.date,
                    "purpose" => &mut info.purpose,
                    "milestone" => &mut info.milestone,
                    other => {
                        return Err(IdsError::InvalidSpec {
                            detail: format!("unexpected element <{other}> inside <info>"),
                        });
                    }
                };
                if slot.is_some() {
                    return Err(IdsError::InvalidSpec {
                        detail: format!("duplicate <{local}> element inside <info>"),
                    });
                }
                *slot = Some(text);
            }
            XmlEvent::EndElement => break,
            _ => {}
        }
    }
    Ok(info)
}

fn parse_specifications(p: &mut Parser<'_, '_>) -> Result<Vec<Specification>, IdsError> {
    let mut specs = Vec::new();
    while let Some(ev) = p.next_non_ws_event()? {
        match ev {
            XmlEvent::StartElement { ns, local, attrs } => {
                p.check_ids_elem(ns.as_deref(), &local)?;
                if local != "specification" {
                    return Err(IdsError::InvalidSpec {
                        detail: format!(
                            "expected <specification> inside <specifications>, found <{local}>"
                        ),
                    });
                }
                specs.push(parse_specification(p, &attrs)?);
            }
            XmlEvent::EndElement => break,
            _ => {}
        }
    }
    Ok(specs)
}

fn parse_specification(
    p: &mut Parser<'_, '_>,
    attrs: &[XmlAttr],
) -> Result<Specification, IdsError> {
    reject_unknown_attrs(
        attrs,
        &[
            "name",
            "ifcVersion",
            "identifier",
            "description",
            "instructions",
        ],
        "specification",
    )?;
    let name = req_attr(attrs, "name", "specification")?.to_owned();
    let ifc_version_raw = req_attr(attrs, "ifcVersion", "specification")?;
    let ifc_versions: Vec<String> = ifc_version_raw
        .split_ascii_whitespace()
        .map(str::to_owned)
        .collect();
    if ifc_versions.is_empty() {
        return Err(IdsError::InvalidSpec {
            detail: "<specification> ifcVersion attribute cannot be empty".to_owned(),
        });
    }
    let identifier = opt_attr(attrs, "identifier").map(str::to_owned);
    let description = opt_attr(attrs, "description").map(str::to_owned);
    let instructions = opt_attr(attrs, "instructions").map(str::to_owned);

    let mut applicability: Option<(Cardinality, Vec<Facet>)> = None;
    let mut requirements: Option<Vec<RequirementFacet>> = None;

    while let Some(ev) = p.next_non_ws_event()? {
        match ev {
            XmlEvent::StartElement { ns, local, attrs } => {
                p.check_ids_elem(ns.as_deref(), &local)?;
                match local.as_str() {
                    "applicability" => {
                        if applicability.is_some() || requirements.is_some() {
                            return Err(IdsError::InvalidSpec {
                                detail: "<applicability> must appear once before <requirements>"
                                    .to_owned(),
                            });
                        }
                        applicability = Some(parse_applicability(p, &attrs)?);
                    }
                    "requirements" => {
                        if requirements.is_some() {
                            return Err(IdsError::InvalidSpec {
                                detail: "duplicate <requirements> inside <specification>"
                                    .to_owned(),
                            });
                        }
                        requirements = Some(parse_requirements(p, &attrs)?);
                    }
                    other => {
                        return Err(IdsError::InvalidSpec {
                            detail: format!("unexpected element <{other}> inside <specification>"),
                        });
                    }
                }
            }
            XmlEvent::EndElement => break,
            _ => {}
        }
    }

    let (cardinality, applicability) = applicability.ok_or_else(|| IdsError::InvalidSpec {
        detail: format!("specification '{name}' is missing <applicability>"),
    })?;

    Ok(Specification {
        name,
        ifc_versions,
        identifier,
        description,
        instructions,
        cardinality,
        applicability,
        requirements: requirements.unwrap_or_default(),
    })
}

fn parse_applicability(
    p: &mut Parser<'_, '_>,
    attrs: &[XmlAttr],
) -> Result<(Cardinality, Vec<Facet>), IdsError> {
    reject_unknown_attrs(attrs, &["minOccurs", "maxOccurs"], "applicability")?;
    let min_occurs = opt_attr(attrs, "minOccurs").unwrap_or("1");
    let max_occurs = opt_attr(attrs, "maxOccurs").unwrap_or("unbounded");
    let cardinality = match (min_occurs, max_occurs) {
        ("1", "unbounded") => Cardinality::Required,
        ("0", "unbounded") => Cardinality::Optional,
        ("0", "0") => Cardinality::Prohibited,
        _ => {
            return Err(IdsError::InvalidSpec {
                detail: format!(
                    "invalid <applicability> occurrence bounds minOccurs='{min_occurs}' maxOccurs='{max_occurs}'"
                ),
            });
        }
    };

    let mut facets = Vec::new();
    while let Some(ev) = p.next_non_ws_event()? {
        match ev {
            XmlEvent::StartElement { ns, local, attrs } => {
                p.check_ids_elem(ns.as_deref(), &local)?;
                if opt_attr(&attrs, "cardinality").is_some() {
                    return Err(IdsError::InvalidSpec {
                        detail: format!(
                            "cardinality attribute is not permitted on applicability facet <{local}>"
                        ),
                    });
                }
                facets.push(parse_facet(p, &local, &attrs, false)?);
            }
            XmlEvent::EndElement => break,
            _ => {}
        }
    }

    if facets.is_empty() {
        return Err(IdsError::InvalidSpec {
            detail: "<applicability> must contain at least one facet".to_owned(),
        });
    }

    Ok((cardinality, facets))
}

fn parse_requirements(
    p: &mut Parser<'_, '_>,
    attrs: &[XmlAttr],
) -> Result<Vec<RequirementFacet>, IdsError> {
    reject_unknown_attrs(attrs, &["description"], "requirements")?;
    let mut reqs = Vec::new();
    while let Some(ev) = p.next_non_ws_event()? {
        match ev {
            XmlEvent::StartElement { ns, local, attrs } => {
                p.check_ids_elem(ns.as_deref(), &local)?;
                let cardinality = match opt_attr(&attrs, "cardinality") {
                    None | Some("required") => Cardinality::Required,
                    Some("optional") => Cardinality::Optional,
                    Some("prohibited") => Cardinality::Prohibited,
                    Some(other) => {
                        return Err(IdsError::InvalidSpec {
                            detail: format!("invalid facet cardinality '{other}'"),
                        });
                    }
                };
                let facet = parse_facet(p, &local, &attrs, true)?;
                reqs.push(RequirementFacet { facet, cardinality });
            }
            XmlEvent::EndElement => break,
            _ => {}
        }
    }
    Ok(reqs)
}

fn parse_facet(
    p: &mut Parser<'_, '_>,
    local: &str,
    attrs: &[XmlAttr],
    allow_requirement_attrs: bool,
) -> Result<Facet, IdsError> {
    match local {
        "classification" | "material" => Err(IdsError::UnsupportedFeature {
            kind: "facet",
            name: local.to_owned(),
        }),
        "entity" => parse_entity_facet(p, attrs, allow_requirement_attrs),
        "attribute" => parse_attribute_facet(p, attrs, allow_requirement_attrs),
        "property" => parse_property_facet(p, attrs, allow_requirement_attrs),
        "partOf" => parse_part_of_facet(p, attrs, allow_requirement_attrs),
        other => Err(IdsError::InvalidSpec {
            detail: format!("unknown IDS facet <{other}>"),
        }),
    }
}

fn check_facet_attrs(
    attrs: &[XmlAttr],
    facet_specific: &[&str],
    tag: &str,
    allow_requirement_attrs: bool,
) -> Result<(), IdsError> {
    for attr in attrs {
        if attr.ns.is_some() {
            continue;
        }
        let k = attr.local.as_str();
        let allowed_req =
            allow_requirement_attrs && matches!(k, "cardinality" | "instructions" | "uri");
        if !allowed_req && !facet_specific.contains(&k) {
            return Err(IdsError::InvalidSpec {
                detail: format!("unexpected attribute '{k}' on <{tag}>"),
            });
        }
    }
    Ok(())
}

fn parse_entity_facet(
    p: &mut Parser<'_, '_>,
    attrs: &[XmlAttr],
    allow_requirement_attrs: bool,
) -> Result<Facet, IdsError> {
    check_facet_attrs(attrs, &[], "entity", allow_requirement_attrs)?;
    let mut name: Option<IdsValue> = None;
    let mut predefined_type: Option<IdsValue> = None;

    while let Some(ev) = p.next_non_ws_event()? {
        match ev {
            XmlEvent::StartElement { ns, local, attrs } => {
                p.check_ids_elem(ns.as_deref(), &local)?;
                reject_unknown_attrs(&attrs, &[], &local)?;
                match local.as_str() {
                    "name" => {
                        if name.is_some() {
                            return Err(IdsError::InvalidSpec {
                                detail: "duplicate <name> inside <entity>".to_owned(),
                            });
                        }
                        name = Some(parse_ids_value(p, "name")?);
                    }
                    "predefinedType" => {
                        if predefined_type.is_some() {
                            return Err(IdsError::InvalidSpec {
                                detail: "duplicate <predefinedType> inside <entity>".to_owned(),
                            });
                        }
                        predefined_type = Some(parse_ids_value(p, "predefinedType")?);
                    }
                    other => {
                        return Err(IdsError::InvalidSpec {
                            detail: format!("unexpected child <{other}> inside <entity>"),
                        });
                    }
                }
            }
            XmlEvent::EndElement => break,
            _ => {}
        }
    }

    let name = name.ok_or_else(|| IdsError::InvalidSpec {
        detail: "<entity> facet requires a <name> child".to_owned(),
    })?;

    Ok(Facet::Entity {
        name,
        predefined_type,
    })
}

fn parse_attribute_facet(
    p: &mut Parser<'_, '_>,
    attrs: &[XmlAttr],
    allow_requirement_attrs: bool,
) -> Result<Facet, IdsError> {
    check_facet_attrs(attrs, &[], "attribute", allow_requirement_attrs)?;
    let mut name: Option<IdsValue> = None;
    let mut value: Option<IdsValue> = None;

    while let Some(ev) = p.next_non_ws_event()? {
        match ev {
            XmlEvent::StartElement { ns, local, attrs } => {
                p.check_ids_elem(ns.as_deref(), &local)?;
                reject_unknown_attrs(&attrs, &[], &local)?;
                match local.as_str() {
                    "name" => {
                        if name.is_some() {
                            return Err(IdsError::InvalidSpec {
                                detail: "duplicate <name> inside <attribute>".to_owned(),
                            });
                        }
                        name = Some(parse_ids_value(p, "name")?);
                    }
                    "value" => {
                        if value.is_some() {
                            return Err(IdsError::InvalidSpec {
                                detail: "duplicate <value> inside <attribute>".to_owned(),
                            });
                        }
                        value = Some(parse_ids_value(p, "value")?);
                    }
                    other => {
                        return Err(IdsError::InvalidSpec {
                            detail: format!("unexpected child <{other}> inside <attribute>"),
                        });
                    }
                }
            }
            XmlEvent::EndElement => break,
            _ => {}
        }
    }

    let name = name.ok_or_else(|| IdsError::InvalidSpec {
        detail: "<attribute> facet requires a <name> child".to_owned(),
    })?;

    Ok(Facet::Attribute { name, value })
}

fn parse_property_facet(
    p: &mut Parser<'_, '_>,
    attrs: &[XmlAttr],
    allow_requirement_attrs: bool,
) -> Result<Facet, IdsError> {
    check_facet_attrs(
        attrs,
        &["dataType", "uri"],
        "property",
        allow_requirement_attrs,
    )?;
    let data_type = match opt_attr(attrs, "dataType") {
        Some("") => {
            return Err(IdsError::InvalidSpec {
                detail: "<property> dataType attribute cannot be empty".to_owned(),
            });
        }
        Some(dt) => Some(dt.to_owned()),
        None => None,
    };

    let mut property_set: Option<IdsValue> = None;
    let mut base_name: Option<IdsValue> = None;
    let mut value: Option<IdsValue> = None;

    while let Some(ev) = p.next_non_ws_event()? {
        match ev {
            XmlEvent::StartElement { ns, local, attrs } => {
                p.check_ids_elem(ns.as_deref(), &local)?;
                reject_unknown_attrs(&attrs, &[], &local)?;
                match local.as_str() {
                    "propertySet" => {
                        if property_set.is_some() {
                            return Err(IdsError::InvalidSpec {
                                detail: "duplicate <propertySet> inside <property>".to_owned(),
                            });
                        }
                        property_set = Some(parse_ids_value(p, "propertySet")?);
                    }
                    "baseName" => {
                        if base_name.is_some() {
                            return Err(IdsError::InvalidSpec {
                                detail: "duplicate <baseName> inside <property>".to_owned(),
                            });
                        }
                        base_name = Some(parse_ids_value(p, "baseName")?);
                    }
                    "value" => {
                        if value.is_some() {
                            return Err(IdsError::InvalidSpec {
                                detail: "duplicate <value> inside <property>".to_owned(),
                            });
                        }
                        value = Some(parse_ids_value(p, "value")?);
                    }
                    other => {
                        return Err(IdsError::InvalidSpec {
                            detail: format!("unexpected child <{other}> inside <property>"),
                        });
                    }
                }
            }
            XmlEvent::EndElement => break,
            _ => {}
        }
    }

    let property_set = property_set.ok_or_else(|| IdsError::InvalidSpec {
        detail: "<property> facet requires <propertySet>".to_owned(),
    })?;
    let base_name = base_name.ok_or_else(|| IdsError::InvalidSpec {
        detail: "<property> facet requires <baseName>".to_owned(),
    })?;

    Ok(Facet::Property {
        property_set,
        base_name,
        value,
        data_type,
    })
}

fn parse_part_of_facet(
    p: &mut Parser<'_, '_>,
    attrs: &[XmlAttr],
    allow_requirement_attrs: bool,
) -> Result<Facet, IdsError> {
    check_facet_attrs(attrs, &["relation"], "partOf", allow_requirement_attrs)?;
    let relation = match opt_attr(attrs, "relation") {
        Some(rel) => {
            if !ALLOWED_PART_OF_RELATIONS.contains(&rel) {
                return Err(IdsError::InvalidSpec {
                    detail: format!("invalid <partOf> relation '{rel}'"),
                });
            }
            Some(rel.to_owned())
        }
        None => None,
    };

    let mut entity: Option<Facet> = None;
    while let Some(ev) = p.next_non_ws_event()? {
        match ev {
            XmlEvent::StartElement { ns, local, attrs } => {
                p.check_ids_elem(ns.as_deref(), &local)?;
                if local != "entity" {
                    return Err(IdsError::InvalidSpec {
                        detail: format!("expected <entity> inside <partOf>, found <{local}>"),
                    });
                }
                if entity.is_some() {
                    return Err(IdsError::InvalidSpec {
                        detail: "duplicate <entity> inside <partOf>".to_owned(),
                    });
                }
                entity = Some(parse_entity_facet(p, &attrs, false)?);
            }
            XmlEvent::EndElement => break,
            _ => {}
        }
    }

    let entity = entity.ok_or_else(|| IdsError::InvalidSpec {
        detail: "<partOf> facet requires an <entity> child".to_owned(),
    })?;

    Ok(Facet::PartOf {
        entity: Box::new(entity),
        relation,
    })
}

fn parse_ids_value(p: &mut Parser<'_, '_>, parent_tag: &str) -> Result<IdsValue, IdsError> {
    let mut parsed: Option<IdsValue> = None;
    while let Some(ev) = p.next_non_ws_event()? {
        match ev {
            XmlEvent::StartElement { ns, local, attrs } => {
                if parsed.is_some() {
                    return Err(IdsError::InvalidSpec {
                        detail: format!("multiple value nodes inside <{parent_tag}>"),
                    });
                }
                match local.as_str() {
                    "simpleValue" => {
                        p.check_ids_elem(ns.as_deref(), &local)?;
                        reject_unknown_attrs(&attrs, &[], "simpleValue")?;
                        parsed = Some(IdsValue::Simple(p.read_text_element("simpleValue")?));
                    }
                    "restriction" => {
                        p.check_xsd_elem(ns.as_deref(), &local)?;
                        parsed = Some(parse_restriction(p, &attrs)?);
                    }
                    other => {
                        return Err(IdsError::InvalidSpec {
                            detail: format!(
                                "expected <simpleValue> or <xs:restriction> inside <{parent_tag}>, found <{other}>"
                            ),
                        });
                    }
                }
            }
            XmlEvent::EndElement => break,
            _ => {}
        }
    }

    parsed.ok_or_else(|| IdsError::InvalidSpec {
        detail: format!("empty value element <{parent_tag}>"),
    })
}

fn parse_restriction(p: &mut Parser<'_, '_>, attrs: &[XmlAttr]) -> Result<IdsValue, IdsError> {
    reject_unknown_attrs(attrs, &["base"], "restriction")?;
    let base_raw = req_attr(attrs, "base", "restriction")?;
    let base = resolve_xsd_base(p.reader, p.uses_ids_ns, base_raw)?;

    let mut enumeration = Vec::new();
    let mut min_inclusive: Option<f64> = None;
    let mut max_inclusive: Option<f64> = None;
    let mut min_exclusive: Option<f64> = None;
    let mut max_exclusive: Option<f64> = None;
    let mut min_length: Option<usize> = None;
    let mut max_length: Option<usize> = None;
    let mut exact_length: Option<usize> = None;
    let mut patterns: Vec<String> = Vec::new();

    while let Some(ev) = p.next_non_ws_event()? {
        match ev {
            XmlEvent::StartElement { ns, local, attrs } => {
                p.check_xsd_elem(ns.as_deref(), &local)?;
                reject_unknown_attrs(&attrs, &["value"], &local)?;
                let val = req_attr(&attrs, "value", &local)?.to_owned();
                p.expect_empty_element(&local)?;

                match local.as_str() {
                    "enumeration" => enumeration.push(val),
                    "minInclusive" => set_unique_f64(&mut min_inclusive, &val, "minInclusive")?,
                    "maxInclusive" => set_unique_f64(&mut max_inclusive, &val, "maxInclusive")?,
                    "minExclusive" => set_unique_f64(&mut min_exclusive, &val, "minExclusive")?,
                    "maxExclusive" => set_unique_f64(&mut max_exclusive, &val, "maxExclusive")?,
                    "minLength" => set_unique_usize(&mut min_length, &val, "minLength")?,
                    "maxLength" => set_unique_usize(&mut max_length, &val, "maxLength")?,
                    "length" => set_unique_usize(&mut exact_length, &val, "length")?,
                    "pattern" => patterns.push(val),
                    other => {
                        return Err(IdsError::UnsupportedFeature {
                            kind: "restriction_facet",
                            name: other.to_owned(),
                        });
                    }
                }
            }
            XmlEvent::EndElement => break,
            _ => {}
        }
    }

    if let Some(len) = exact_length {
        if min_length.is_some_and(|m| m > len) || max_length.is_some_and(|m| m < len) {
            return Err(IdsError::InvalidSpec {
                detail: "conflicting <xs:length> and <xs:minLength>/<xs:maxLength> facets"
                    .to_owned(),
            });
        }
        min_length = Some(len);
        max_length = Some(len);
    }

    let pattern = if patterns.is_empty() {
        None
    } else if patterns.len() == 1 {
        let single = patterns.into_iter().next().unwrap_or_default();
        Some(CompiledPattern::compile(&single, p.limits)?)
    } else {
        let mut combined = String::new();
        for (idx, pat) in patterns.iter().enumerate() {
            if idx > 0 {
                combined.push('|');
            }
            combined.push('(');
            combined.push_str(pat);
            combined.push(')');
            if combined.len() > p.limits.max_pattern_bytes {
                return Err(IdsError::LimitExceeded {
                    kind: "max_pattern_bytes",
                    actual: combined.len() as u64,
                    limit: p.limits.max_pattern_bytes as u64,
                });
            }
        }
        Some(CompiledPattern::compile(&combined, p.limits)?)
    };

    Ok(IdsValue::Restriction {
        base,
        enumeration,
        min_inclusive,
        max_inclusive,
        min_exclusive,
        max_exclusive,
        min_length,
        max_length,
        pattern,
    })
}

fn resolve_xsd_base(
    reader: &XmlReader<'_>,
    uses_ids_ns: bool,
    raw: &str,
) -> Result<String, IdsError> {
    let (prefix, local) = split_qname(raw, reader.offset())?;
    match prefix {
        Some(pfx) => {
            let Some(uri) = reader.resolve_prefix(pfx) else {
                return Err(IdsError::InvalidSpec {
                    detail: format!("undeclared XSD base prefix '{pfx}' in '{raw}'"),
                });
            };
            if uri != XSD_NS {
                return Err(IdsError::InvalidSpec {
                    detail: format!(
                        "restriction base '{raw}' must resolve to XML Schema namespace"
                    ),
                });
            }
        }
        None => {
            let valid = match reader.default_ns() {
                Some(XSD_NS) => true,
                None => !uses_ids_ns,
                Some(_) => false,
            };
            if !valid {
                return Err(IdsError::InvalidSpec {
                    detail: format!(
                        "unprefixed restriction base '{raw}' is not in XML Schema namespace"
                    ),
                });
            }
        }
    }
    Ok(local.to_owned())
}

fn set_unique_f64(slot: &mut Option<f64>, raw: &str, facet: &str) -> Result<(), IdsError> {
    if slot.is_some() {
        return Err(IdsError::InvalidSpec {
            detail: format!("duplicate <xs:{facet}> facet in restriction"),
        });
    }
    let val = raw
        .trim()
        .parse::<f64>()
        .map_err(|_| IdsError::InvalidSpec {
            detail: format!("invalid numeric value '{raw}' in <xs:{facet}>"),
        })?;
    if !val.is_finite() {
        return Err(IdsError::InvalidSpec {
            detail: format!("non-finite bound '{raw}' in <xs:{facet}>"),
        });
    }
    *slot = Some(val);
    Ok(())
}

fn set_unique_usize(slot: &mut Option<usize>, raw: &str, facet: &str) -> Result<(), IdsError> {
    if slot.is_some() {
        return Err(IdsError::InvalidSpec {
            detail: format!("duplicate <xs:{facet}> facet in restriction"),
        });
    }
    let val = raw
        .trim()
        .parse::<usize>()
        .map_err(|_| IdsError::InvalidSpec {
            detail: format!("invalid non-negative integer '{raw}' in <xs:{facet}>"),
        })?;
    *slot = Some(val);
    Ok(())
}

fn opt_attr<'a>(attrs: &'a [XmlAttr], local: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|a| a.ns.is_none() && a.local == local)
        .map(|a| a.value.as_str())
}

fn req_attr<'a>(attrs: &'a [XmlAttr], local: &str, tag: &str) -> Result<&'a str, IdsError> {
    opt_attr(attrs, local).ok_or_else(|| IdsError::InvalidSpec {
        detail: format!("<{tag}> is missing required attribute '{local}'"),
    })
}

fn reject_unknown_attrs(attrs: &[XmlAttr], allowed: &[&str], tag: &str) -> Result<(), IdsError> {
    for attr in attrs {
        if attr.ns.is_some() {
            continue;
        }
        if !allowed.contains(&attr.local.as_str()) {
            return Err(IdsError::InvalidSpec {
                detail: format!("unexpected attribute '{}' on <{tag}>", attr.local),
            });
        }
    }
    Ok(())
}

fn is_xml_whitespace(s: &str) -> bool {
    s.bytes().all(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
}

// ============================================================================
// Bounded Thompson NFA for XSD patterns
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum ClassItem {
    Single(char),
    Range(char, char),
    Digit,
    NotDigit,
    Word,
    NotWord,
    Space,
    NotSpace,
}

impl ClassItem {
    fn matches(&self, ch: char) -> bool {
        match self {
            Self::Single(c) => ch == *c,
            Self::Range(lo, hi) => ch >= *lo && ch <= *hi,
            Self::Digit => ch.is_ascii_digit(),
            Self::NotDigit => !ch.is_ascii_digit(),
            Self::Word => is_word_char(ch),
            Self::NotWord => !is_word_char(ch),
            Self::Space => is_xsd_space(ch),
            Self::NotSpace => !is_xsd_space(ch),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CharMatcher {
    Literal(char),
    AnyNonNewline,
    Digit,
    NotDigit,
    Word,
    NotWord,
    Space,
    NotSpace,
    Class {
        negated: bool,
        items: Vec<ClassItem>,
    },
}

impl CharMatcher {
    fn matches(&self, ch: char) -> bool {
        match self {
            Self::Literal(c) => ch == *c,
            Self::AnyNonNewline => ch != '\n' && ch != '\r',
            Self::Digit => ch.is_ascii_digit(),
            Self::NotDigit => !ch.is_ascii_digit(),
            Self::Word => is_word_char(ch),
            Self::NotWord => !is_word_char(ch),
            Self::Space => is_xsd_space(ch),
            Self::NotSpace => !is_xsd_space(ch),
            Self::Class { negated, items } => {
                let hit = items.iter().any(|item| item.matches(ch));
                if *negated { !hit } else { hit }
            }
        }
    }
}

#[inline]
fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

#[inline]
fn is_xsd_space(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\n' | '\r')
}

#[derive(Debug, Clone)]
enum RegexNode {
    Empty,
    Atom(CharMatcher),
    Concat(Vec<usize>),
    Alt(Vec<usize>),
    Repeat {
        child: usize,
        min: usize,
        max: Option<usize>,
    },
}

#[derive(Default)]
struct GroupFrame {
    alts: Vec<Vec<usize>>,
    cur_seq: Vec<usize>,
    last_was_quantified: bool,
}

fn finalize_group(frame: GroupFrame, nodes: &mut Vec<RegexNode>) -> usize {
    if frame.alts.is_empty() {
        return make_concat(frame.cur_seq, nodes);
    }
    let mut branches = Vec::with_capacity(frame.alts.len() + 1);
    for seq in frame.alts {
        branches.push(make_concat(seq, nodes));
    }
    branches.push(make_concat(frame.cur_seq, nodes));
    let id = nodes.len();
    nodes.push(RegexNode::Alt(branches));
    id
}

fn make_concat(seq: Vec<usize>, nodes: &mut Vec<RegexNode>) -> usize {
    match seq.len() {
        0 => {
            let id = nodes.len();
            nodes.push(RegexNode::Empty);
            id
        }
        1 => seq.into_iter().next().unwrap_or(0),
        _ => {
            let id = nodes.len();
            nodes.push(RegexNode::Concat(seq));
            id
        }
    }
}

fn parse_regex_ast(pattern: &str, max_states: usize) -> Result<(Vec<RegexNode>, usize), IdsError> {
    let mut nodes = Vec::new();
    let mut frames = vec![GroupFrame::default()];
    let mut chars = pattern.char_indices().peekable();
    let max_depth = max_states.min(256);

    while let Some((idx, ch)) = chars.next() {
        match ch {
            '(' => {
                if chars.peek().is_some_and(|&(_, next)| next == '?') {
                    return Err(IdsError::UnsupportedFeature {
                        kind: "pattern_extension",
                        name: "(?...)".to_owned(),
                    });
                }
                if frames.len() >= max_depth {
                    return Err(IdsError::LimitExceeded {
                        kind: "max_pattern_states",
                        actual: (frames.len() + 1) as u64,
                        limit: max_depth as u64,
                    });
                }
                frames.push(GroupFrame::default());
            }
            ')' => {
                if frames.len() <= 1 {
                    return Err(IdsError::InvalidSpec {
                        detail: "unmatched ')' in XSD pattern".to_owned(),
                    });
                }
                if let Some(frame) = frames.pop() {
                    let node = finalize_group(frame, &mut nodes);
                    if let Some(parent) = frames.last_mut() {
                        parent.cur_seq.push(node);
                        parent.last_was_quantified = false;
                    }
                }
            }
            '|' => {
                if let Some(top) = frames.last_mut() {
                    let seq = std::mem::take(&mut top.cur_seq);
                    top.alts.push(seq);
                    top.last_was_quantified = false;
                }
            }
            '*' | '+' | '?' | '{' => {
                let (min, max) = match ch {
                    '*' => (0usize, None),
                    '+' => (1usize, None),
                    '?' => (0usize, Some(1)),
                    '{' => parse_braced_quantifier(&mut chars, max_states)?,
                    _ => (0, None),
                };
                let top = frames.last_mut().ok_or_else(|| IdsError::InvalidSpec {
                    detail: "internal regex group stack empty".to_owned(),
                })?;
                if top.last_was_quantified {
                    return Err(IdsError::InvalidSpec {
                        detail: "stacked quantifiers are not valid in XSD pattern".to_owned(),
                    });
                }
                let child = top.cur_seq.pop().ok_or_else(|| IdsError::InvalidSpec {
                    detail: format!("quantifier at byte {idx} without preceding atom"),
                })?;
                let node = nodes.len();
                nodes.push(RegexNode::Repeat { child, min, max });
                top.cur_seq.push(node);
                top.last_was_quantified = true;
            }
            '[' => {
                let matcher = parse_char_class(&mut chars)?;
                push_regex_atom(&mut nodes, &mut frames, matcher);
            }
            ']' | '}' => {
                return Err(IdsError::InvalidSpec {
                    detail: format!("unescaped '{ch}' in XSD pattern at byte {idx}"),
                });
            }
            '.' => {
                push_regex_atom(&mut nodes, &mut frames, CharMatcher::AnyNonNewline);
            }
            '\\' => {
                let (_, esc) = chars.next().ok_or_else(|| IdsError::InvalidSpec {
                    detail: "trailing backslash in XSD pattern".to_owned(),
                })?;
                let matcher = parse_escape_matcher(esc)?;
                push_regex_atom(&mut nodes, &mut frames, matcher);
            }
            lit => {
                push_regex_atom(&mut nodes, &mut frames, CharMatcher::Literal(lit));
            }
        }
    }

    if frames.len() != 1 {
        return Err(IdsError::InvalidSpec {
            detail: "unclosed '(' in XSD pattern".to_owned(),
        });
    }
    let root_frame = frames.pop().ok_or_else(|| IdsError::InvalidSpec {
        detail: "missing root group in XSD pattern".to_owned(),
    })?;
    let root = finalize_group(root_frame, &mut nodes);
    Ok((nodes, root))
}

fn push_regex_atom(nodes: &mut Vec<RegexNode>, frames: &mut [GroupFrame], matcher: CharMatcher) {
    let node = nodes.len();
    nodes.push(RegexNode::Atom(matcher));
    if let Some(top) = frames.last_mut() {
        top.cur_seq.push(node);
        top.last_was_quantified = false;
    }
}

fn parse_braced_quantifier(
    chars: &mut std::iter::Peekable<std::str::CharIndices<'_>>,
    max_states: usize,
) -> Result<(usize, Option<usize>), IdsError> {
    let min = parse_quantifier_num(chars, max_states)?;
    let (_, sep) = chars.next().ok_or_else(|| IdsError::InvalidSpec {
        detail: "unclosed '{' quantifier in XSD pattern".to_owned(),
    })?;
    match sep {
        '}' => Ok((min, Some(min))),
        ',' => {
            if chars.peek().is_some_and(|&(_, ch)| ch == '}') {
                let _ = chars.next();
                return Ok((min, None));
            }
            let max = parse_quantifier_num(chars, max_states)?;
            let Some((_, '}')) = chars.next() else {
                return Err(IdsError::InvalidSpec {
                    detail: "expected '}' after quantifier upper bound".to_owned(),
                });
            };
            if max < min {
                return Err(IdsError::InvalidSpec {
                    detail: "quantifier upper bound is less than lower bound".to_owned(),
                });
            }
            Ok((min, Some(max)))
        }
        other => Err(IdsError::InvalidSpec {
            detail: format!("unexpected character '{other}' inside '{{...}}' quantifier"),
        }),
    }
}

fn parse_quantifier_num(
    chars: &mut std::iter::Peekable<std::str::CharIndices<'_>>,
    max_states: usize,
) -> Result<usize, IdsError> {
    let mut val = 0usize;
    let mut saw_digit = false;
    while let Some(&(_, ch)) = chars.peek() {
        if !ch.is_ascii_digit() {
            break;
        }
        saw_digit = true;
        let _ = chars.next();
        let d = (ch as u8 - b'0') as usize;
        val =
            val.checked_mul(10)
                .and_then(|v| v.checked_add(d))
                .ok_or(IdsError::LimitExceeded {
                    kind: "max_pattern_states",
                    actual: u64::MAX,
                    limit: max_states as u64,
                })?;
        if val > max_states {
            return Err(IdsError::LimitExceeded {
                kind: "max_pattern_states",
                actual: val as u64,
                limit: max_states as u64,
            });
        }
    }
    if !saw_digit {
        return Err(IdsError::InvalidSpec {
            detail: "expected digit in XSD quantifier".to_owned(),
        });
    }
    Ok(val)
}

fn parse_char_class(
    chars: &mut std::iter::Peekable<std::str::CharIndices<'_>>,
) -> Result<CharMatcher, IdsError> {
    let negated = if chars.peek().is_some_and(|&(_, ch)| ch == '^') {
        let _ = chars.next();
        true
    } else {
        false
    };

    let mut items = Vec::new();
    while let Some((_, ch)) = chars.next() {
        if ch == ']' {
            if items.is_empty() {
                return Err(IdsError::InvalidSpec {
                    detail: "empty character class '[]' in XSD pattern".to_owned(),
                });
            }
            return Ok(CharMatcher::Class { negated, items });
        }
        if ch == '[' {
            return Err(IdsError::InvalidSpec {
                detail: "unescaped '[' inside XSD character class".to_owned(),
            });
        }
        let first = parse_class_atom(ch, chars)?;
        if let ClassItem::Single(lo) = first
            && chars.peek().is_some_and(|&(_, next)| next == '-')
        {
            let mut look = chars.clone();
            let _ = look.next();
            match look.next() {
                Some((_, ']')) => {
                    items.push(first);
                }
                Some((_, '[')) => {
                    return Err(IdsError::UnsupportedFeature {
                        kind: "pattern_class_subtraction",
                        name: "-[...]".to_owned(),
                    });
                }
                Some((_, second_raw)) => {
                    let _ = chars.next();
                    let (_, end_ch) = chars.next().ok_or_else(|| IdsError::InvalidSpec {
                        detail: "unterminated character class range".to_owned(),
                    })?;
                    let ClassItem::Single(hi) = parse_class_atom(end_ch, chars)? else {
                        return Err(IdsError::InvalidSpec {
                            detail: format!(
                                "invalid range endpoint after '{second_raw}' in XSD character class"
                            ),
                        });
                    };
                    if lo > hi {
                        return Err(IdsError::InvalidSpec {
                            detail: "reversed range in XSD character class".to_owned(),
                        });
                    }
                    items.push(ClassItem::Range(lo, hi));
                }
                None => {
                    return Err(IdsError::InvalidSpec {
                        detail: "unterminated character class in XSD pattern".to_owned(),
                    });
                }
            }
        } else {
            items.push(first);
        }
    }

    Err(IdsError::InvalidSpec {
        detail: "unclosed '[' character class in XSD pattern".to_owned(),
    })
}

enum EscapeKind {
    Literal(char),
    Digit,
    NotDigit,
    Word,
    NotWord,
    Space,
    NotSpace,
}

fn parse_escape_kind(esc: char) -> Result<EscapeKind, IdsError> {
    match esc {
        'd' => Ok(EscapeKind::Digit),
        'D' => Ok(EscapeKind::NotDigit),
        'w' => Ok(EscapeKind::Word),
        'W' => Ok(EscapeKind::NotWord),
        's' => Ok(EscapeKind::Space),
        'S' => Ok(EscapeKind::NotSpace),
        'n' => Ok(EscapeKind::Literal('\n')),
        'r' => Ok(EscapeKind::Literal('\r')),
        't' => Ok(EscapeKind::Literal('\t')),
        '\\' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '-' | '^'
        | '/' => Ok(EscapeKind::Literal(esc)),
        other => Err(IdsError::UnsupportedFeature {
            kind: "pattern_escape",
            name: format!("\\{other}"),
        }),
    }
}

fn parse_class_atom(
    ch: char,
    chars: &mut std::iter::Peekable<std::str::CharIndices<'_>>,
) -> Result<ClassItem, IdsError> {
    if ch != '\\' {
        return Ok(ClassItem::Single(ch));
    }
    let (_, esc) = chars.next().ok_or_else(|| IdsError::InvalidSpec {
        detail: "trailing backslash in XSD character class".to_owned(),
    })?;
    Ok(match parse_escape_kind(esc)? {
        EscapeKind::Literal(c) => ClassItem::Single(c),
        EscapeKind::Digit => ClassItem::Digit,
        EscapeKind::NotDigit => ClassItem::NotDigit,
        EscapeKind::Word => ClassItem::Word,
        EscapeKind::NotWord => ClassItem::NotWord,
        EscapeKind::Space => ClassItem::Space,
        EscapeKind::NotSpace => ClassItem::NotSpace,
    })
}

fn parse_escape_matcher(esc: char) -> Result<CharMatcher, IdsError> {
    Ok(match parse_escape_kind(esc)? {
        EscapeKind::Literal(c) => CharMatcher::Literal(c),
        EscapeKind::Digit => CharMatcher::Digit,
        EscapeKind::NotDigit => CharMatcher::NotDigit,
        EscapeKind::Word => CharMatcher::Word,
        EscapeKind::NotWord => CharMatcher::NotWord,
        EscapeKind::Space => CharMatcher::Space,
        EscapeKind::NotSpace => CharMatcher::NotSpace,
    })
}

const UNSET_STATE: usize = usize::MAX;

#[derive(Debug, Clone)]
enum NfaState {
    Match,
    Jump { out: usize },
    Split { out1: usize, out2: usize },
    Step { matcher: CharMatcher, out: usize },
}

#[derive(Clone, Copy)]
enum PatchSlot {
    JumpOut(usize),
    StepOut(usize),
    SplitOut2(usize),
}

struct Frag {
    start: usize,
    outs: Vec<PatchSlot>,
}

struct NfaCompiler {
    states: Vec<NfaState>,
    max_states: usize,
}

impl NfaCompiler {
    fn new(max_states: usize) -> Self {
        Self {
            states: Vec::new(),
            max_states,
        }
    }

    fn push_state(&mut self, state: NfaState) -> Result<usize, IdsError> {
        if self.states.len() >= self.max_states {
            return Err(IdsError::LimitExceeded {
                kind: "max_pattern_states",
                actual: (self.states.len() + 1) as u64,
                limit: self.max_states as u64,
            });
        }
        let id = self.states.len();
        self.states.push(state);
        Ok(id)
    }

    fn patch(&mut self, slots: &[PatchSlot], target: usize) {
        for &slot in slots {
            match slot {
                PatchSlot::JumpOut(idx) => {
                    if let Some(NfaState::Jump { out }) = self.states.get_mut(idx) {
                        *out = target;
                    }
                }
                PatchSlot::StepOut(idx) => {
                    if let Some(NfaState::Step { out, .. }) = self.states.get_mut(idx) {
                        *out = target;
                    }
                }
                PatchSlot::SplitOut2(idx) => {
                    if let Some(NfaState::Split { out2, .. }) = self.states.get_mut(idx) {
                        *out2 = target;
                    }
                }
            }
        }
    }

    fn compile_node(
        &mut self,
        nodes: &[RegexNode],
        node_id: usize,
        depth: usize,
    ) -> Result<Frag, IdsError> {
        let max_depth = self.max_states.min(256);
        if depth > max_depth {
            return Err(IdsError::LimitExceeded {
                kind: "max_pattern_states",
                actual: depth as u64,
                limit: max_depth as u64,
            });
        }

        let node = nodes.get(node_id).ok_or_else(|| IdsError::InvalidSpec {
            detail: "internal regex AST index out of bounds".to_owned(),
        })?;

        match node {
            RegexNode::Empty => {
                let s = self.push_state(NfaState::Jump { out: UNSET_STATE })?;
                Ok(Frag {
                    start: s,
                    outs: vec![PatchSlot::JumpOut(s)],
                })
            }
            RegexNode::Atom(matcher) => {
                let s = self.push_state(NfaState::Step {
                    matcher: matcher.clone(),
                    out: UNSET_STATE,
                })?;
                Ok(Frag {
                    start: s,
                    outs: vec![PatchSlot::StepOut(s)],
                })
            }
            RegexNode::Concat(children) => {
                if children.is_empty() {
                    let s = self.push_state(NfaState::Jump { out: UNSET_STATE })?;
                    return Ok(Frag {
                        start: s,
                        outs: vec![PatchSlot::JumpOut(s)],
                    });
                }
                let mut iter = children.iter().copied();
                let first = iter.next().unwrap_or(0);
                let mut acc = self.compile_node(nodes, first, depth + 1)?;
                for child in iter {
                    let next = self.compile_node(nodes, child, depth + 1)?;
                    self.patch(&acc.outs, next.start);
                    acc.outs = next.outs;
                }
                Ok(acc)
            }
            RegexNode::Alt(branches) => {
                let mut iter = branches.iter().copied();
                let Some(first) = iter.next() else {
                    let s = self.push_state(NfaState::Jump { out: UNSET_STATE })?;
                    return Ok(Frag {
                        start: s,
                        outs: vec![PatchSlot::JumpOut(s)],
                    });
                };
                let mut acc = self.compile_node(nodes, first, depth + 1)?;
                for branch in iter {
                    let right = self.compile_node(nodes, branch, depth + 1)?;
                    let split = self.push_state(NfaState::Split {
                        out1: acc.start,
                        out2: right.start,
                    })?;
                    acc.start = split;
                    acc.outs.extend(right.outs);
                }
                Ok(acc)
            }
            RegexNode::Repeat { child, min, max } => {
                self.compile_repeat(nodes, *child, *min, *max, depth + 1)
            }
        }
    }

    fn compile_repeat(
        &mut self,
        nodes: &[RegexNode],
        child: usize,
        min: usize,
        max: Option<usize>,
        depth: usize,
    ) -> Result<Frag, IdsError> {
        let mut parts = Vec::new();
        for _ in 0..min {
            parts.push(self.compile_node(nodes, child, depth)?);
        }

        match max {
            None => {
                let body = self.compile_node(nodes, child, depth)?;
                let split = self.push_state(NfaState::Split {
                    out1: body.start,
                    out2: UNSET_STATE,
                })?;
                self.patch(&body.outs, split);
                parts.push(Frag {
                    start: split,
                    outs: vec![PatchSlot::SplitOut2(split)],
                });
            }
            Some(upper) => {
                for _ in min..upper {
                    let body = self.compile_node(nodes, child, depth)?;
                    let split = self.push_state(NfaState::Split {
                        out1: body.start,
                        out2: UNSET_STATE,
                    })?;
                    let mut outs = body.outs;
                    outs.push(PatchSlot::SplitOut2(split));
                    parts.push(Frag { start: split, outs });
                }
            }
        }

        let mut iter = parts.into_iter();
        let Some(mut acc) = iter.next() else {
            let s = self.push_state(NfaState::Jump { out: UNSET_STATE })?;
            return Ok(Frag {
                start: s,
                outs: vec![PatchSlot::JumpOut(s)],
            });
        };
        for next in iter {
            self.patch(&acc.outs, next.start);
            acc.outs = next.outs;
        }
        Ok(acc)
    }
}

fn epsilon_closure(
    start: usize,
    states: &[NfaState],
    out_states: &mut Vec<usize>,
    visited: &mut [u32],
    work: &mut Vec<usize>,
    gen_id: u32,
) {
    work.clear();
    enqueue_if_unvisited(start, visited, work, gen_id);

    while let Some(s) = work.pop() {
        match states.get(s) {
            Some(&NfaState::Jump { out }) => enqueue_if_unvisited(out, visited, work, gen_id),
            Some(&NfaState::Split { out1, out2 }) => {
                enqueue_if_unvisited(out1, visited, work, gen_id);
                enqueue_if_unvisited(out2, visited, work, gen_id);
            }
            Some(NfaState::Step { .. } | NfaState::Match) => out_states.push(s),
            None => {}
        }
    }
}

fn enqueue_if_unvisited(target: usize, visited: &mut [u32], work: &mut Vec<usize>, gen_id: u32) {
    if target != UNSET_STATE && visited.get(target).is_some_and(|&v| v != gen_id) {
        if let Some(slot) = visited.get_mut(target) {
            *slot = gen_id;
        }
        work.push(target);
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::{Cardinality, CompiledPattern, Facet, IdsValue, parse_ids_bytes, parse_ids_reader};
    use crate::{IdsError, IdsLimits};

    #[test]
    fn parses_ids_1_0_with_all_facets_and_reader_parity() -> Result<(), Box<dyn std::error::Error>>
    {
        let xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<ids:ids xmlns:ids="http://standards.buildingsmart.org/IDS"
         xmlns:xs="http://www.w3.org/2001/XMLSchema"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://standards.buildingsmart.org/IDS http://standards.buildingsmart.org/IDS/1.0/ids.xsd">
  <ids:info>
    <ids:title>Wall Requirements</ids:title>
    <ids:version>1.0</ids:version>
    <ids:author>bim@example.org</ids:author>
  </ids:info>
  <ids:specifications>
    <ids:specification name="Fire rated walls" ifcVersion="IFC4 IFC4X3_ADD2" identifier="SPEC-1" description="All walls need fire rating">
      <ids:applicability minOccurs="1" maxOccurs="unbounded">
        <ids:entity>
          <ids:name><ids:simpleValue>IFCWALL</ids:simpleValue></ids:name>
          <ids:predefinedType><ids:simpleValue>SOLIDWALL</ids:simpleValue></ids:predefinedType>
        </ids:entity>
        <ids:partOf relation="IFCRELCONTAINEDINSPATIALSTRUCTURE">
          <ids:entity>
            <ids:name><ids:simpleValue>IFCBUILDINGSTOREY</ids:simpleValue></ids:name>
          </ids:entity>
        </ids:partOf>
      </ids:applicability>
      <ids:requirements>
        <ids:attribute cardinality="required">
          <ids:name><ids:simpleValue>Name</ids:simpleValue></ids:name>
          <ids:value>
            <xs:restriction base="xs:string">
              <xs:minLength value="2"/>
              <xs:maxLength value="32"/>
              <xs:pattern value="W-[0-9]{2,3}"/>
            </xs:restriction>
          </ids:value>
        </ids:attribute>
        <ids:property dataType="IFCREAL" cardinality="optional">
          <ids:propertySet><ids:simpleValue>Pset_WallCommon</ids:simpleValue></ids:propertySet>
          <ids:baseName><ids:simpleValue>ThermalTransmittance</ids:simpleValue></ids:baseName>
          <ids:value>
            <xs:restriction base="xs:double">
              <xs:minExclusive value="0.0"/>
              <xs:maxInclusive value="1.5"/>
            </xs:restriction>
          </ids:value>
        </ids:property>
      </ids:requirements>
    </ids:specification>
  </ids:specifications>
</ids:ids>"#;

        let limits = IdsLimits::default();
        let doc_bytes = parse_ids_bytes(xml, &limits)?;
        let doc_reader = parse_ids_reader(&mut Cursor::new(xml), &limits)?;
        assert_eq!(doc_bytes, doc_reader);

        assert_eq!(doc_bytes.info.title.as_deref(), Some("Wall Requirements"));
        assert_eq!(doc_bytes.specifications.len(), 1);
        let spec = &doc_bytes.specifications[0];
        assert_eq!(spec.name, "Fire rated walls");
        assert_eq!(spec.ifc_versions, vec!["IFC4", "IFC4X3_ADD2"]);
        assert_eq!(spec.identifier.as_deref(), Some("SPEC-1"));
        assert_eq!(spec.cardinality, Cardinality::Required);
        assert_eq!(spec.applicability.len(), 2);
        assert_eq!(spec.requirements.len(), 2);
        assert_eq!(spec.requirements[0].cardinality, Cardinality::Required);
        assert_eq!(spec.requirements[1].cardinality, Cardinality::Optional);

        assert!(matches!(
            &spec.applicability[0],
            Facet::Entity {
                name: IdsValue::Simple(n),
                predefined_type: Some(IdsValue::Simple(pt)),
            } if n == "IFCWALL" && pt == "SOLIDWALL"
        ));
        assert!(matches!(
            &spec.requirements[0].facet,
            Facet::Attribute {
                value: Some(IdsValue::Restriction {
                    base,
                    min_length: Some(2),
                    max_length: Some(32),
                    pattern: Some(pat),
                    ..
                }),
                ..
            } if base == "string" && pat.matches("W-45") && !pat.matches("W-4")
        ));
        Ok(())
    }

    #[test]
    fn rejects_unsupported_facets_and_enforces_reader_xml_limit() {
        let limits = IdsLimits::default();

        for (facet_xml, expected_name) in [
            (
                br#"<ids xmlns="http://standards.buildingsmart.org/IDS">
                      <specifications>
                        <specification name="c" ifcVersion="IFC4">
                          <applicability><entity><name><simpleValue>IFCWALL</simpleValue></name></entity></applicability>
                          <requirements><classification><value><simpleValue>EF_25</simpleValue></value></classification></requirements>
                        </specification>
                      </specifications>
                    </ids>"#.as_slice(),
                "classification",
            ),
            (
                br#"<ids xmlns="http://standards.buildingsmart.org/IDS">
                      <specifications>
                        <specification name="m" ifcVersion="IFC4">
                          <applicability><entity><name><simpleValue>IFCWALL</simpleValue></name></entity></applicability>
                          <requirements><material><value><simpleValue>Concrete</simpleValue></value></material></requirements>
                        </specification>
                      </specifications>
                    </ids>"#.as_slice(),
                "material",
            ),
        ] {
            assert!(matches!(
                parse_ids_bytes(facet_xml, &limits),
                Err(IdsError::UnsupportedFeature { kind: "facet", name }) if name == expected_name
            ));
        }

        let small_limit = IdsLimits {
            max_xml_bytes: 16,
            ..IdsLimits::default()
        };
        let big = br#"<ids xmlns="http://standards.buildingsmart.org/IDS"><specifications/></ids>"#;
        assert!(matches!(
            parse_ids_reader(&mut Cursor::new(big), &small_limit),
            Err(IdsError::LimitExceeded {
                kind: "max_xml_bytes",
                ..
            })
        ));
    }

    #[test]
    fn thompson_nfa_handles_xsd_features_and_prevents_redos()
    -> Result<(), Box<dyn std::error::Error>> {
        let limits = IdsLimits::default();

        let p = CompiledPattern::compile(r"REI[0-9]{2,3}(\s*-\s*\w+)?|NONE", &limits)?;
        assert!(p.matches("REI60"));
        assert!(p.matches("REI120 - A1"));
        assert!(p.matches("NONE"));
        assert!(!p.matches("REI6"));
        assert!(!p.matches("xREI60"));
        assert!(!p.matches("REI60x"));

        let empty = CompiledPattern::compile("", &limits)?;
        assert!(empty.matches(""));
        assert!(!empty.matches("a"));

        let neg = CompiledPattern::compile(r"[^0-9]+", &limits)?;
        assert!(neg.matches("abc"));
        assert!(!neg.matches("a1c"));

        let dot = CompiledPattern::compile(r"A.C", &limits)?;
        assert!(dot.matches("A-C"));
        assert!(!dot.matches("A\nC"));

        // Classic exponential backtracking ReDoS input runs in linear O(S * N) time.
        let redos = CompiledPattern::compile("(a+)+b", &limits)?;
        let long_a = "a".repeat(20_000);
        assert!(!redos.matches(&long_a));
        assert!(redos.matches(&(long_a + "b")));

        // Nested epsilon loops terminate immediately.
        let eps = CompiledPattern::compile("((a*)*|)*", &limits)?;
        assert!(eps.matches(""));
        assert!(eps.matches("aaa"));

        // Reject unsupported escapes / backreferences / extensions.
        for bad in [r"(a)\1", r"\bword\b", r"\p{L}", r"(?=abc)"] {
            assert!(
                matches!(
                    CompiledPattern::compile(bad, &limits),
                    Err(IdsError::UnsupportedFeature { .. })
                ),
                "expected UnsupportedFeature for {bad}"
            );
        }

        // Enforce pattern byte & state limits.
        assert!(matches!(
            CompiledPattern::compile(
                "abcd",
                &IdsLimits {
                    max_pattern_bytes: 3,
                    ..limits
                }
            ),
            Err(IdsError::LimitExceeded {
                kind: "max_pattern_bytes",
                ..
            })
        ));
        assert!(matches!(
            CompiledPattern::compile("a{600}", &limits),
            Err(IdsError::LimitExceeded {
                kind: "max_pattern_states",
                ..
            })
        ));
        assert!(matches!(
            CompiledPattern::compile("((a{10}){10}){10}", &limits),
            Err(IdsError::LimitExceeded {
                kind: "max_pattern_states",
                ..
            })
        ));
        assert!(matches!(
            CompiledPattern::compile("(a{10}){10}{10}", &limits),
            Err(IdsError::InvalidSpec { .. })
        ));

        Ok(())
    }
}
