//! Unit facts of the parsed code graph (R22 card section 22, design D1, D2,
//! D5, D7, D9; packets CODE-1 to CODE-3): one file's bytes in, its symbols,
//! the paths it writes, its matches and its holes out, as
//! [`crate::code_graph::UnitFacts`]. Rust files always; C-family files
//! ([`unit()`]) when the cargo feature `c-family` is on.
//!
//! The rest of the crate works on those facts: [`link`] joins them across a
//! workspace read by [`manifest`], [`seams`] says where a change reaches,
//! [`port::LinkedCode`] answers queries over the linked graph, and
//! [`contract`] issues and checks subagent contracts from it.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19; no
//! source carried. The R22 probe (`evidence/harness/r22-probe/code-parse`)
//! showed that `syn` reads every tracked `.rs` file of this repository; it
//! is not imported here.
//!
//! # What [`unit()`] does with a `.rs` file
//!
//! A pure function of the file key and the bytes. No name is resolved, no
//! macro expanded, no `cfg` evaluated (both sides are kept), no type
//! inferred (D9): every reference is the path as written. The steps:
//!
//! 1. A file longer than [`MAX_UNIT_BYTES`] is refused, naming the line of
//!    the byte at the limit.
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
//!    and checked against the rules of [`crate::code_graph`].
//!
//! All the steps run on a thread of their own with a stack of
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
#[cfg(feature = "c-family")]
pub mod c_family;
pub mod code_graph;
pub mod code_link;
pub mod contract;
pub mod link;
pub mod manifest;
pub mod port;
pub mod render;
pub mod rust;
pub mod seams;

use crate::code_graph::{facts_digest_preimage, symbol_id_preimage, SymbolKind, UnitFacts};
use om_ir::digest::Digest32;
use std::fmt;

pub use crate::code_graph::MAX_UNIT_BYTES;

/// Stack of the parse thread. Virtual memory: only the pages a parse
/// touches are committed.
pub const PARSE_STACK_BYTES: usize = 256 << 20;

/// The cargo feature that compiles the C-family parser in.
pub const C_FAMILY_FEATURE: &str = "c-family";

/// What kind of failure a [`CodeError`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeErrorKind {
    /// The machine failed (the parse thread could not start, or panicked)
    /// or this crate broke its own rules.
    Machine,
    /// A C-family file was handed to a build without the cargo feature
    /// [`C_FAMILY_FEATURE`]: this build holds no parser for it and states
    /// no facts, not even the file floor.
    CFamilyFeatureOff,
    /// The file's extension names no language this crate reads.
    NotACodeFile,
}

/// No facts for one file, and why. Never a stand-in for facts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeError {
    pub kind: CodeErrorKind,
    pub path: String,
    pub what: String,
}

/// What a path's extension says the file is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileClass {
    /// `.rs`.
    Rust,
    /// `.c .h .cc .cpp .hpp .cxx .hh`: read by the pinned C++ grammar.
    CFamily,
    /// `.mm` and `.metal`: C-family files the grammar does not cover; kept
    /// at the file floor without parsing.
    CFamilyUncovered,
}

/// The extensions of [`FileClass::CFamily`].
pub const C_FAMILY_EXTENSIONS: [&str; 7] = ["c", "h", "cc", "cpp", "hpp", "cxx", "hh"];
/// The extensions of [`FileClass::CFamilyUncovered`].
pub const C_FAMILY_UNCOVERED_EXTENSIONS: [&str; 2] = ["mm", "metal"];

/// Classifies a path by the extension of its last component, compared
/// byte for byte (`.H` and `.C` are not read: nothing in the bytes says
/// what they are).
pub fn classify(path: &str) -> Option<FileClass> {
    let name = path.rsplit('/').next().unwrap_or(path);
    let (stem, ext) = name.rsplit_once('.')?;
    if stem.is_empty() {
        return None;
    }
    if ext == "rs" {
        Some(FileClass::Rust)
    } else if C_FAMILY_EXTENSIONS.contains(&ext) {
        Some(FileClass::CFamily)
    } else if C_FAMILY_UNCOVERED_EXTENSIONS.contains(&ext) {
        Some(FileClass::CFamilyUncovered)
    } else {
        None
    }
}

/// Whether this build holds the C-family parser.
pub const fn c_family_enabled() -> bool {
    cfg!(feature = "c-family")
}

impl fmt::Display for CodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "om-code: {} ({})", self.what, self.path)
    }
}

impl std::error::Error for CodeError {}

/// The unit facts of one Rust file. `path` names the file in an error and
/// nowhere else (the file key already names the path).
fn rust_unit(path: &str, file_key: Digest32, bytes: &[u8]) -> Result<UnitFacts, CodeError> {
    on_parse_thread(path, bytes, move |b| rust::unit(file_key, b))
}

fn on_parse_thread(
    path: &str,
    bytes: &[u8],
    parse: impl FnOnce(&[u8]) -> Result<UnitFacts, String> + Send + 'static,
) -> Result<UnitFacts, CodeError> {
    let fail = |what: String| CodeError {
        kind: CodeErrorKind::Machine,
        path: path.to_string(),
        what,
    };
    let owned = bytes.to_vec();
    let handle = std::thread::Builder::new()
        .name("om-code-parse".to_string())
        .stack_size(PARSE_STACK_BYTES)
        .spawn(move || parse(&owned))
        .map_err(|e| fail(format!("the parse thread could not start: {e}")))?;
    let facts = handle
        .join()
        .map_err(|_| fail("the parse thread panicked".to_string()))?
        .map_err(|e| fail(format!("internal rule broken: {e}")))?;
    facts
        .check()
        .map_err(|e| fail(format!("the facts break a rule of code_graph: {e}")))?;
    Ok(facts)
}

/// The unit facts of one C-family file (packet CODE-3): its declarations
/// when the pinned grammar reads it with no error, the file floor
/// otherwise, and always the floor for `.mm` and `.metal`; a file past a
/// bound is refused
/// (the `c_family` module's documentation states all three). The path must be
/// of class [`FileClass::CFamily`] or [`FileClass::CFamilyUncovered`].
///
/// Without the cargo feature `c-family` this is an error of kind
/// [`CodeErrorKind::CFamilyFeatureOff`] for every such file.
fn c_family_unit(path: &str, file_key: Digest32, bytes: &[u8]) -> Result<UnitFacts, CodeError> {
    let class = classify(path);
    if !matches!(
        class,
        Some(FileClass::CFamily | FileClass::CFamilyUncovered)
    ) {
        return Err(CodeError {
            kind: CodeErrorKind::NotACodeFile,
            path: path.to_string(),
            what: "the extension is not one of the C family".to_string(),
        });
    }
    #[cfg(feature = "c-family")]
    {
        if class == Some(FileClass::CFamilyUncovered) {
            let facts = c_family::uncovered(file_key, bytes);
            facts.check().map_err(|e| CodeError {
                kind: CodeErrorKind::Machine,
                path: path.to_string(),
                what: format!("the facts break a rule of code_graph: {e}"),
            })?;
            return Ok(facts);
        }
        on_parse_thread(path, bytes, move |b| c_family::unit(file_key, b))
    }
    #[cfg(not(feature = "c-family"))]
    {
        let _ = (file_key, bytes);
        Err(CodeError {
            kind: CodeErrorKind::CFamilyFeatureOff,
            path: path.to_string(),
            what: format!(
                "a C-family file needs om-code built with the cargo feature `{C_FAMILY_FEATURE}`; this build has no parser for it and states no facts"
            ),
        })
    }
}

/// The unit facts of one file, by its extension ([`classify`]): Rust,
/// C family, or an error of kind [`CodeErrorKind::NotACodeFile`].
pub fn unit(path: &str, file_key: Digest32, bytes: &[u8]) -> Result<UnitFacts, CodeError> {
    match classify(path) {
        Some(FileClass::Rust) => rust_unit(path, file_key, bytes),
        Some(FileClass::CFamily | FileClass::CFamilyUncovered) => {
            c_family_unit(path, file_key, bytes)
        }
        None => Err(CodeError {
            kind: CodeErrorKind::NotACodeFile,
            path: path.to_string(),
            what: "the extension names no language this build reads (.rs, .c, .h, .cc, .cpp, .hpp, .cxx, .hh, .mm, .metal)".to_string(),
        }),
    }
}

/// A symbol's identity (D5): SHA-256 of
/// [`crate::code_graph::symbol_id_preimage`]. `root` and `qualified_path`
/// are stated in [`crate::code_graph`]; a unit supplies only the in-file
/// part ([`UnitFacts::in_file_path`]).
pub(crate) fn symbol_id(root: &[u8], qualified_path: &[u8], kind: SymbolKind) -> Digest32 {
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
