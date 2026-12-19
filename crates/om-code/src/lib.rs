//! Unit facts of the parsed code graph for Rust files (R22 card section 22,
//! design D1, D2, D5, D7, D9; packet CODE-1): one file's bytes in, its
//! symbols, the paths it writes, its matches and its holes out, as
//! [`om_ir::code_graph::UnitFacts`].
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19; no
//! source carried. The R22 probe (`evidence/harness/r22-probe/code-parse`)
//! showed that `syn` reads every tracked `.rs` file of this repository; it
//! is not imported here.
//!
//! # What [`rust_unit`] does
//!
//! A pure function of the file key and the bytes. No name is resolved, no
//! macro expanded, no `cfg` evaluated (both sides are kept), no type
//! inferred (D9): every reference is the path as written. The steps:
//!
//! 1. A file longer than [`MAX_UNIT_BYTES`] is refused (line 1).
//! 2. Bytes that are not UTF-8 are refused, naming the line of the first
//!    bad byte.
//! 3. A byte-order mark and a shebang line are blanked with spaces of the
//!    same byte length, so offsets stay offsets into the file.
//! 4. The text is lexed ([`proc_macro2`], which lexes iteratively). A lex
//!    error is refused with its line.
//! 5. The bounds of [`bounds`] are checked on the tokens before anything
//!    recursive runs; a file past a bound is refused with its line.
//! 6. `syn` parses the tokens as a file. A parse error is refused with its
//!    line. So is any construct `syn` hands back unread (`Verbatim`), with
//!    its line: this build states no facts for tokens nobody parsed, and
//!    the file falls to the file level (D7).
//! 7. The facts are collected ([`rust`]), sorted into the canonical order
//!    and checked against the rules of [`om_ir::code_graph`].
//!
//! Steps 3 to 7 run on a thread of their own with a stack of
//! [`PARSE_STACK_BYTES`]; the bounds of step 5 keep the parser's recursion
//! inside it (the hostile-input tests run at the bounds). The thread also
//! takes the lexer's per-thread source map with it when it ends, so a long
//! run does not grow.
//!
//! Byte spans come from the lexer's line and column (columns count
//! characters, not bytes), converted through a line index of the text; a
//! test checks every span against the lexer's own byte range.
//!
//! A refusal is never an error: it is facts with status `Refused`. An
//! error ([`CodeError`]) is the machine failing (the parse thread could not
//! start, or panicked) or this crate breaking its own rules; it names the
//! file and never stands in for facts.

pub mod bounds;
pub mod link;
pub mod manifest;
pub mod render;
pub mod rust;
pub mod seams;

use om_ir::code_graph::{facts_digest_preimage, symbol_id_preimage, SymbolKind, UnitFacts};
use om_ir::harness::Digest32;
use std::fmt;

pub use om_ir::code_graph::MAX_UNIT_BYTES;

/// Stack of the parse thread. Virtual memory: only the pages a parse
/// touches are committed.
pub const PARSE_STACK_BYTES: usize = 256 << 20;

/// The machine failed, or this crate broke its own rules, on one file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeError {
    pub path: String,
    pub what: String,
}

impl fmt::Display for CodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "om-code: {} ({})", self.what, self.path)
    }
}

impl std::error::Error for CodeError {}

/// The unit facts of one Rust file. `path` names the file in an error and
/// nowhere else (the file key already names the path).
pub fn rust_unit(path: &str, file_key: Digest32, bytes: &[u8]) -> Result<UnitFacts, CodeError> {
    let fail = |what: String| CodeError {
        path: path.to_string(),
        what,
    };
    let owned = bytes.to_vec();
    let handle = std::thread::Builder::new()
        .name("om-code-parse".to_string())
        .stack_size(PARSE_STACK_BYTES)
        .spawn(move || rust::unit(file_key, &owned))
        .map_err(|e| fail(format!("the parse thread could not start: {e}")))?;
    let facts = handle
        .join()
        .map_err(|_| fail("the parse thread panicked".to_string()))?
        .map_err(|e| fail(format!("internal rule broken: {e}")))?;
    facts
        .check()
        .map_err(|e| fail(format!("the facts break a rule of om-ir: {e}")))?;
    Ok(facts)
}

/// A symbol's identity (D5): SHA-256 of
/// [`om_ir::code_graph::symbol_id_preimage`]. `root` and `qualified_path`
/// are stated in [`om_ir::code_graph`]; a unit supplies only the in-file
/// part ([`UnitFacts::in_file_path`]).
pub fn symbol_id(root: &[u8], qualified_path: &[u8], kind: SymbolKind) -> Digest32 {
    render::sha256(&symbol_id_preimage(root, qualified_path, kind))
}

/// The digest of facts: SHA-256 of `"om-code-facts-v1" 0x00` and the
/// canonical encoding.
pub fn facts_digest(facts: &UnitFacts) -> Result<Digest32, om_ir::OmError> {
    Ok(render::sha256(&facts_digest_preimage(&facts.encode()?)))
}

/// The 1-based line of byte `offset` of `bytes` (offsets past the end name
/// the last line).
pub fn line_of(bytes: &[u8], offset: usize) -> u32 {
    let end = offset.min(bytes.len());
    let newlines = bytes[..end].iter().filter(|b| **b == b'\n').count();
    u32::try_from(newlines + 1).unwrap_or(u32::MAX)
}

/// The 1-based line of byte `offset`, from a table of line starts (the
/// first is 0, as [`link::line_starts`] makes it).
pub fn line_of_starts(starts: &[u32], offset: u32) -> u32 {
    let n = starts.partition_point(|&s| s <= offset);
    u32::try_from(n.max(1)).unwrap_or(u32::MAX)
}
