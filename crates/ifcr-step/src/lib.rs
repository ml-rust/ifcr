//! Two-pass parallel ISO 10303-21 STEP Part 21 lexer and offset indexer.

mod error;
mod header;
mod index;
mod lexer;
mod limits;

pub use error::StepError;
pub use header::{FileDescription, FileName, FileSchema, Header, parse_header};
pub use index::{COMPLEX_TYPE_NAME, EntityIndex, EntitySpan, TypeTable, index_bytes, index_reader};
pub use lexer::{
    Lexer, ScanState, Token, TokenKind, find_last_record_boundary,
    find_last_record_boundary_with_state, scan_record_end, unescape_step_string,
};
pub use limits::{DuplicateIdPolicy, ScanLimits};
