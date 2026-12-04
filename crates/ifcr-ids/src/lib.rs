//! buildingSMART Information Delivery Specification (IDS) 1.0 parser and IFC validator.

mod error;
mod spec;
mod validate;
mod xml;

pub use error::IdsError;
pub use spec::{
    Cardinality, CompiledPattern, Facet, IdsDocument, IdsInfo, IdsValue, RequirementFacet,
    Specification, parse_ids_bytes, parse_ids_reader,
};
pub use validate::{
    FacetFailure, FacetKind, IdsEvalConfig, IdsReport, IdsStatus, SpecReport, validate_ids_bytes,
    validate_ids_indexed_bytes, validate_ids_indexed_reader, validate_ids_reader,
};
pub use xml::IdsLimits;
