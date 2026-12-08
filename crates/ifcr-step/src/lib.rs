//! Two-pass parallel ISO 10303-21 STEP Part 21 lexer, offset indexer, value parser, inverse
//! reference graph builder, streaming writer, and document builder.

mod builder;
mod byte_index;
mod error;
mod graph;
mod header;
mod index;
mod lexer;
mod limits;
mod value;
mod writer;

pub use builder::{IdAllocator, StepDocument};
pub use byte_index::{BorrowedRecord, RawArg, StepByteIndex};
pub use error::StepError;
pub use graph::{InverseGraph, build_inverse_graph, build_inverse_graph_reader};
pub use header::{FileDescription, FileName, FileSchema, Header, parse_header};
pub use index::{COMPLEX_TYPE_NAME, EntityIndex, EntitySpan, TypeTable, index_bytes, index_reader};
pub use lexer::{
    Lexer, ScanState, Token, TokenKind, find_last_record_boundary,
    find_last_record_boundary_with_state, scan_record_end, unescape_step_string,
    unescape_step_string_with_limit,
};
pub use limits::{DuplicateIdPolicy, ScanLimits};
pub use value::{
    ComplexEntityRecord, EntityComponent, EntityRecord, ParsedEntity, StepValue, parse_entity,
    parse_simple_entity, parse_value,
};
pub use writer::{
    StepWriter, escape_step_string, write_complex_entity, write_entity, write_header,
    write_simple_entity, write_step, write_step_to, write_value,
};
