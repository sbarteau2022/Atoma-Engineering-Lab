//! Unit facts of the parsed code graph (R22 card section 22, design D1, D2,
//! D5, D6, D7, D9; packet CODE-1): what one source file says about its own
//! symbols, the paths it writes, its `match` expressions and the macro calls
//! nobody looked into, and one canonical binary encoding of it.
//!
//! Plain data and its encoding. Nothing here parses source, resolves a name
//! or hashes: the Rust parser is the crate `om-code`, which also computes
//! the digests this module only carries (`om-ir` has no SHA-256, as
//! [`crate::harness_loop`] states). No JSON and no serde.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19; no
//! source carried. The encoding follows the house pattern of
//! [`crate::harness_loop`]: magic and version first, fixed-width
//! little-endian integers, `u32` length prefixes, no tag 0, and a strict
//! decoder that refuses truncation, trailing bytes, unknown tags and
//! unsorted lists, naming the offset.
//!
//! # What a unit is
//!
//! One file's bytes, named by its file key (`om-harness`'s `file_key`:
//! SHA-256 of `"om-file-v1" 0x00 path 0x00 commit 0x00 bytes`). The facts
//! are a pure function of those bytes: the same bytes give the same facts
//! on every machine (hypothesis H-PARSE-2). A unit knows nothing outside its
//! file: not its crate, not its module path, not what a name resolves to.
//! Everything that needs more than one file is the link step (packet
//! CODE-2).
//!
//! # Symbols, and the identity of a symbol
//!
//! A [`Symbol`] carries its in-file name and the index of the symbol that
//! contains it (its parent). Its in-file qualified path
//! ([`UnitFacts::in_file_path`]) is the names from the outermost containing
//! symbol down to it, joined by `::`. A symbol at the top of the file has no
//! parent and its in-file path is its name. An impl has no name in the
//! language; this crate names it `<impl T>` or `<impl Tr for T>` (see
//! [`SymbolKind::Impl`]), so a method's in-file path is, for example,
//! `<impl fmt::Display for Id>::fmt`.
//!
//! The identity of a symbol is [`symbol_id_preimage`] hashed with SHA-256
//! (D5): `"om-sym-v1" 0x00 root 0x00 qualified_path 0x00 kind`, where
//! - `root` names the crate the file belongs to: for a package's library,
//!   its manifest's `[package] name` as written; for any other target of
//!   the package (a binary, test, example, bench or build script, each a
//!   crate of its own), `<package name>#<kind>=<target name>`, with `kind`
//!   one of `bin`, `test`, `example`, `bench`, `build` (packet CODE-2: the
//!   targets of one package are distinct crates, so their items must not
//!   share identities; for a C-family file, packet CODE-3 states its own
//!   root);
//! - `qualified_path` is the module path of the file inside that crate
//!   (empty for the crate's root file, `agent::sitrep` for
//!   `src/agent/sitrep.rs` of a crate whose root declares `mod agent` and
//!   whose `agent` declares `mod sitrep`), then `::`, then the in-file
//!   path; with an empty module path it is the in-file path alone;
//! - `kind` is the one [`SymbolKind`] tag byte.
//!
//! A unit does not know its crate or its module path: the link step reads
//! both from the manifests and the module declarations (D4) and supplies
//! them. So the unit stores only the in-file path (as names and parents),
//! and no symbol identity is stored here. The identity does not move when
//! the symbol is edited; its version is the pair of digests.
//!
//! The configuration (`cfg`) is not evaluated (D9): both sides of a `cfg`
//! are kept, so two symbols of one file may have the same in-file path and
//! kind, and therefore the same identity. The unit keeps both, each with
//! its own span; the link step counts such pairs and must not walk them as
//! one.
//!
//! # The canonical encoding
//!
//! ```text
//! facts     = "om-code-facts" (13 bytes)  version:u16 (=1)
//!             file_key:digest  language:u8  byte_len:u64 (<= MAX_UNIT_BYTES when parsed)
//!             status  expr_macros:u32
//!             symbol_count:u32 symbol*  module_count:u32 module*
//!             reference_count:u32 reference*
//!             match_count:u32 match*  hole_count:u32 hole*
//! language  = 0x01 rust   (0x02 is reserved for the C family, packet CODE-3,
//!                          and refused by this build)
//! status    = 0x01 parsed
//!           | 0x02 refused line:u32 (>= 1) reason:bytes (1 ..= 4096, UTF-8)
//! symbol    = kind:u8  name:bytes (1 ..= 4096, UTF-8)  parent:opt
//!             span  visibility:u8  surface:digest  body:digest
//! kind      = 0x01 module | 0x02 function | 0x03 struct | 0x04 enum
//!           | 0x05 variant | 0x06 trait | 0x07 impl | 0x08 const
//!           | 0x09 static | 0x0a type_alias | 0x0b macro_def | 0x0c extern_fn
//! visibility= 0x01 public | 0x02 restricted | 0x03 private
//! module    = symbol:u32  form:u8 (0x01 inline `mod m { .. }` | 0x02 file `mod m;`)
//!             path_attr  (version 2, packet CODE-2: what the link step needs
//!                         to find a module's file)
//! path_attr = 0x01 none | 0x02 value:bytes (1 ..= 4096, UTF-8)
//!           | 0x03 unreadable (more than one `path` attribute, one that is
//!                  not `path = "literal"`, or a `cfg_attr` that names `path`)
//! opt       = 0x01 none | 0x02 index:u32
//! span      = start:u32  end:u32            (byte offsets, start <= end <= byte_len)
//! path      = global:bool  qself:bool  segment_count:u32 (<= 256)
//!             segment:bytes (1 ..= 256, UTF-8)*
//! reference = path  place  enclosing:opt  span
//! place     = 0x01 import alias:(0x01 none | 0x02 bytes (1 ..= 256, UTF-8))  glob:bool
//!           | 0x02 type | 0x03 expr | 0x04 pattern | 0x05 impl_trait
//!           | 0x06 impl_self | 0x07 method_call_name
//! match     = enclosing:opt  span  catch_all:bool  arm_count:u32  arm:u32*
//! hole      = enclosing:opt  span  hole_kind  claimed_count:u32  claimed*
//! hole_kind = 0x01 macro_call path   (0x02 is reserved for parse-error holes,
//!                                     packet CODE-3, and refused by this build)
//! claimed   = path  span
//! ```
//!
//! # The rules ([`UnitFacts::check`]; the encoder and decoder apply the same)
//!
//! - A parsed unit is at most [`MAX_UNIT_BYTES`] long.
//! - A refused unit has no symbols, modules, references, matches or holes,
//!   and `expr_macros` is 0.
//! - Every span lies inside the file: `start <= end <= byte_len`.
//! - Symbols are strictly ascending by `(start, end descending)`, so a
//!   container comes before what it contains. A parent's index is smaller
//!   than its child's and its span contains the child's. A variant's parent
//!   is an enum.
//! - Modules are strictly ascending by symbol index; each names a module
//!   symbol, and every module symbol has exactly one.
//! - References are strictly ascending by `(start, end, encoded bytes)`.
//!   A path has at least one segment, except the path of a glob import
//!   (`use ::*`). A glob import has no alias.
//! - An enclosing symbol's span contains the element's span.
//! - Matches are strictly ascending by `(start, end)`; their arm indices are
//!   strictly ascending, name pattern references, and lie inside the match.
//! - Holes are strictly ascending by `(start, end)`; their claimed
//!   references are strictly ascending by `(start, end)` and lie inside the
//!   hole. A macro call's path has at least one segment.
//!
//! `decode(encode(x)) == x` and `encode(decode(b)) == b` for every accepted
//! `b`. Equal facts are equal bytes, so the digest of the encoding
//! ([`FACTS_DIGEST_DOMAIN`]) names the facts.

use crate::harness::{put_bytes, put_u32, refuse, Digest32, Reader};
use crate::OmError;
use std::cmp::Ordering;

/// First bytes of a unit facts encoding.
pub const FACTS_MAGIC: &[u8; 13] = b"om-code-facts";
/// The unit facts encoding version this build writes and reads. Version 2
/// (packet CODE-2) added the module declarations; version 1 is refused.
pub const FACTS_VERSION: u16 = 2;
/// Domain of a symbol identity: SHA-256 of [`symbol_id_preimage`].
pub const SYMBOL_ID_DOMAIN: &[u8] = b"om-sym-v1";
/// Domain of a facts digest: SHA-256 of `"om-code-facts-v1" 0x00` and the
/// facts encoding ([`facts_digest_preimage`]).
pub const FACTS_DIGEST_DOMAIN: &[u8] = b"om-code-facts-v1";
/// Largest file a unit describes, in bytes (the workspace read limit of
/// packet CTX-2). A longer file is refused by the parser, not truncated.
pub const MAX_UNIT_BYTES: u32 = 4 << 20;
/// Most elements of one list (symbols, references, matches, holes, the arms
/// of one match, the claimed references of one hole).
pub const MAX_ELEMENTS: usize = 1 << 20;
/// Longest symbol name, in bytes (an impl's name holds its header).
pub const MAX_SYMBOL_NAME_BYTES: usize = 4096;
/// Most segments of one path.
pub const MAX_SEGMENTS: usize = 256;
/// Longest path segment or import alias, in bytes.
pub const MAX_SEGMENT_BYTES: usize = 256;
/// Longest refusal reason, in bytes.
pub const MAX_REASON_BYTES: usize = 4096;
/// The language tag reserved for the C family (C, C++, their headers),
/// which packet CODE-3 fills. This build refuses it.
pub const LANGUAGE_TAG_C_FAMILY: u8 = 0x02;
/// The hole kind tag reserved for a parse-error hole (packet CODE-3). This
/// build refuses it.
pub const HOLE_TAG_PARSE_ERROR: u8 = 0x02;

const SITE: &str = "code_graph.decode";

// ------------------------------------------------------------------ the data

/// The language of a unit. One value now; the C family's tag is reserved
/// ([`LANGUAGE_TAG_C_FAMILY`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Language {
    Rust,
}

impl Language {
    pub fn tag(self) -> u8 {
        match self {
            Language::Rust => 0x01,
        }
    }
}

/// Whether the parser read the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseStatus {
    Parsed,
    /// The parser refused the file: the line (1-based) and the reason. A
    /// refused unit has no other facts (D7: the file is handled at file
    /// level).
    Refused {
        line: u32,
        reason: Vec<u8>,
    },
}

/// What kind of item a symbol is (D2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SymbolKind {
    /// A module: `mod m;` or `mod m { .. }`.
    Module,
    /// A function: a free function, a method, an associated function, a
    /// trait's function declaration.
    Function,
    /// A struct (a union is recorded as a struct; its digests start with
    /// the `union` keyword, so the two never share a digest).
    Struct,
    Enum,
    /// An enum variant; its parent is the enum.
    Variant,
    /// A trait (a trait alias is recorded as a trait).
    Trait,
    /// An impl block. Its name is `<impl T>` or `<impl Tr for T>` (`!Tr` for
    /// a negative impl), with `T` and `Tr` in the token rendering of
    /// `om-code` (whitespace-free between punctuation, one space between two
    /// words).
    Impl,
    /// A constant, also an associated one.
    Const,
    /// A static, also one in an `extern` block.
    Static,
    /// A type alias, an associated type, or an opaque type in an `extern`
    /// block.
    TypeAlias,
    /// A `macro_rules!` definition.
    MacroDef,
    /// A function declared in an `extern` block.
    ExternFn,
}

const SYMBOL_KINDS: [SymbolKind; 12] = [
    SymbolKind::Module,
    SymbolKind::Function,
    SymbolKind::Struct,
    SymbolKind::Enum,
    SymbolKind::Variant,
    SymbolKind::Trait,
    SymbolKind::Impl,
    SymbolKind::Const,
    SymbolKind::Static,
    SymbolKind::TypeAlias,
    SymbolKind::MacroDef,
    SymbolKind::ExternFn,
];

impl SymbolKind {
    /// The tag byte of this kind in the encoding and in a symbol identity.
    pub fn tag(self) -> u8 {
        match self {
            SymbolKind::Module => 0x01,
            SymbolKind::Function => 0x02,
            SymbolKind::Struct => 0x03,
            SymbolKind::Enum => 0x04,
            SymbolKind::Variant => 0x05,
            SymbolKind::Trait => 0x06,
            SymbolKind::Impl => 0x07,
            SymbolKind::Const => 0x08,
            SymbolKind::Static => 0x09,
            SymbolKind::TypeAlias => 0x0a,
            SymbolKind::MacroDef => 0x0b,
            SymbolKind::ExternFn => 0x0c,
        }
    }

    pub fn from_tag(tag: u8) -> Option<SymbolKind> {
        SYMBOL_KINDS.iter().copied().find(|k| k.tag() == tag)
    }

    /// The word `om-code` prints for this kind.
    pub fn name(self) -> &'static str {
        match self {
            SymbolKind::Module => "module",
            SymbolKind::Function => "function",
            SymbolKind::Struct => "struct",
            SymbolKind::Enum => "enum",
            SymbolKind::Variant => "variant",
            SymbolKind::Trait => "trait",
            SymbolKind::Impl => "impl",
            SymbolKind::Const => "const",
            SymbolKind::Static => "static",
            SymbolKind::TypeAlias => "type_alias",
            SymbolKind::MacroDef => "macro_def",
            SymbolKind::ExternFn => "extern_fn",
        }
    }
}

/// A symbol's visibility as written. No `pub` is [`Visibility::Private`];
/// `pub(crate)`, `pub(super)`, `pub(self)` and `pub(in path)` are
/// [`Visibility::Restricted`]. A variant and a trait's item take their
/// parent's visibility (the language's rule, not a resolution).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Visibility {
    Public,
    Restricted,
    Private,
}

impl Visibility {
    pub fn tag(self) -> u8 {
        match self {
            Visibility::Public => 0x01,
            Visibility::Restricted => 0x02,
            Visibility::Private => 0x03,
        }
    }
}

/// A byte range of the file: `start .. end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

impl Span {
    /// True when `other` lies inside this span (equal spans included).
    pub fn contains(&self, other: &Span) -> bool {
        self.start <= other.start && other.end <= self.end
    }

    fn key(&self) -> (u32, u32) {
        (self.start, self.end)
    }
}

/// One item of the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Symbol {
    pub kind: SymbolKind,
    /// The in-file name: the identifier as written (a raw identifier keeps
    /// its `r#`), or an impl's `<impl ..>` name.
    pub name: Vec<u8>,
    /// The index of the containing symbol in [`UnitFacts::symbols`].
    pub parent: Option<u32>,
    /// The item's bytes, from its first outer attribute (a doc comment is
    /// one) to its last token.
    pub span: Span,
    pub visibility: Visibility,
    /// What a user of the symbol depends on (D2), hashed by `om-code`.
    pub surface: Digest32,
    /// The item's whole token stream, hashed by `om-code`.
    pub body: Digest32,
}

/// A path as written: `global` for a leading `::`, `qself` when the path was
/// written after a qualified self type (`<T as Tr>::x`, recorded as `Tr::x`;
/// `<T>::x`, recorded as `x`; `T` is a type reference of its own). Segments
/// are identifiers only: generic arguments are references of their own.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CodePath {
    pub global: bool,
    pub qself: bool,
    pub segments: Vec<Vec<u8>>,
}

impl CodePath {
    /// The path as text: segments joined by `::`, with a leading `::` when
    /// global.
    pub fn text(&self) -> String {
        let mut s = String::new();
        if self.global {
            s.push_str("::");
        }
        for (i, seg) in self.segments.iter().enumerate() {
            if i > 0 {
                s.push_str("::");
            }
            s.push_str(&String::from_utf8_lossy(seg));
        }
        s
    }
}

/// Where a path appears (D2). Syntactic only: nothing is resolved (D9).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Place {
    /// A `use` (or `extern crate`) leaf: the full path to the leaf, its
    /// `as` alias, and whether it is a glob (`::*`, the path then names the
    /// module).
    Import { alias: Option<Vec<u8>>, glob: bool },
    /// A type, or a bound in a type position.
    Type,
    /// An expression: a value path, a function called by path, a struct
    /// literal's path.
    Expr,
    /// A pattern: a path, tuple-struct or struct pattern, or an identifier
    /// pattern that starts with an upper-case letter (it may name a unit
    /// variant or a constant; only resolution can say).
    Pattern,
    /// The trait of an `impl Tr for T`.
    ImplTrait,
    /// The self type of an impl, when it is written as a path.
    ImplSelf,
    /// The method name of a method call (`x.name()`): a name, not a path,
    /// with no type to say whose.
    MethodCallName,
}

impl Place {
    fn tag(&self) -> u8 {
        match self {
            Place::Import { .. } => 0x01,
            Place::Type => 0x02,
            Place::Expr => 0x03,
            Place::Pattern => 0x04,
            Place::ImplTrait => 0x05,
            Place::ImplSelf => 0x06,
            Place::MethodCallName => 0x07,
        }
    }

    /// The word `om-code` prints for this place.
    pub fn name(&self) -> &'static str {
        match self {
            Place::Import { .. } => "import",
            Place::Type => "type",
            Place::Expr => "expr",
            Place::Pattern => "pattern",
            Place::ImplTrait => "impl_trait",
            Place::ImplSelf => "impl_self",
            Place::MethodCallName => "method_call_name",
        }
    }
}

/// One path the file writes, outside every hole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reference {
    pub path: CodePath,
    pub place: Place,
    /// The innermost symbol whose item holds the path; none at the top of
    /// the file.
    pub enclosing: Option<u32>,
    pub span: Span,
}

/// One `match` expression, or one `matches!` call parsed as a match (its
/// implicit `_ => false` arm makes it catch all).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchFact {
    pub enclosing: Option<u32>,
    pub span: Span,
    /// The pattern references written in the arms' patterns (not in guards
    /// or bodies), as indices into [`UnitFacts::references`].
    pub arms: Vec<u32>,
    /// True when an arm with no guard is a wildcard `_` or a bare binding
    /// (an identifier pattern that is `mut` or `ref`, or starts with a
    /// lower-case letter or `_`), possibly inside `|`, parentheses or a
    /// reference pattern.
    pub catch_all: bool,
}

/// A module's `#[path]` attribute as written (D4: the link step needs it to
/// find the module's file).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathAttr {
    None,
    /// `#[path = "value"]`, the literal's value.
    Path(Vec<u8>),
    /// A `path` attribute this build does not read: more than one, one that
    /// is not a string literal, or a `cfg_attr` that names `path`. The link
    /// step makes it a hole.
    Unreadable,
}

/// One module symbol's declaration form (packet CODE-2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModDecl {
    /// The index of the module symbol in [`UnitFacts::symbols`].
    pub symbol: u32,
    /// `mod m { .. }` (true) or `mod m;` (false, its items are in another
    /// file).
    pub inline: bool,
    pub path_attr: PathAttr,
}

/// What kind of hole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HoleKind {
    /// A macro call that is not a standard expression macro, or one whose
    /// tokens did not parse as its expressions. Its path as written.
    MacroCall { path: CodePath },
}

/// A path-shaped run of tokens inside a hole: an identifier, or identifiers
/// joined by `::`, with an optional leading `::`; a run that is a single
/// keyword other than `crate`, `self`, `super` and `Self` is not one.
/// Claimed only: nobody parsed the tokens around it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimedRef {
    pub path: CodePath,
    pub span: Span,
}

/// A span nobody looked into (D2, D7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hole {
    pub enclosing: Option<u32>,
    pub span: Span,
    pub kind: HoleKind,
    pub claimed: Vec<ClaimedRef>,
}

/// Everything one file says about itself (D1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitFacts {
    pub file_key: Digest32,
    pub language: Language,
    /// The file's length in bytes.
    pub byte_len: u64,
    pub status: ParseStatus,
    /// How many standard expression macros were parsed as expressions (the
    /// other macro calls are the holes).
    pub expr_macros: u32,
    pub symbols: Vec<Symbol>,
    /// One per module symbol, by ascending symbol index.
    pub modules: Vec<ModDecl>,
    pub references: Vec<Reference>,
    pub matches: Vec<MatchFact>,
    pub holes: Vec<Hole>,
}

/// The bytes whose SHA-256 is a symbol's identity (D5):
/// `"om-sym-v1" 0x00 root 0x00 qualified_path 0x00 kind`. What `root` and
/// `qualified_path` are is stated in the module documentation.
pub fn symbol_id_preimage(root: &[u8], qualified_path: &[u8], kind: SymbolKind) -> Vec<u8> {
    let mut pre =
        Vec::with_capacity(SYMBOL_ID_DOMAIN.len() + root.len() + qualified_path.len() + 4);
    pre.extend_from_slice(SYMBOL_ID_DOMAIN);
    pre.push(0);
    pre.extend_from_slice(root);
    pre.push(0);
    pre.extend_from_slice(qualified_path);
    pre.push(0);
    pre.push(kind.tag());
    pre
}

/// The bytes whose SHA-256 is a facts digest: `"om-code-facts-v1" 0x00` and
/// the encoding.
pub fn facts_digest_preimage(encoding: &[u8]) -> Vec<u8> {
    let mut pre = Vec::with_capacity(FACTS_DIGEST_DOMAIN.len() + 1 + encoding.len());
    pre.extend_from_slice(FACTS_DIGEST_DOMAIN);
    pre.push(0);
    pre.extend_from_slice(encoding);
    pre
}

impl UnitFacts {
    /// A refused unit: no facts but the reason.
    pub fn refused(file_key: Digest32, byte_len: u64, line: u32, reason: Vec<u8>) -> UnitFacts {
        UnitFacts {
            file_key,
            language: Language::Rust,
            byte_len,
            status: ParseStatus::Refused { line, reason },
            expr_macros: 0,
            symbols: Vec::new(),
            modules: Vec::new(),
            references: Vec::new(),
            matches: Vec::new(),
            holes: Vec::new(),
        }
    }

    /// The in-file qualified path of symbol `index`: the names from the
    /// outermost container down, joined by `::`. `None` for an index out of
    /// range or a parent chain that is not strictly decreasing (a value
    /// [`UnitFacts::check`] refuses).
    pub fn in_file_path(&self, index: usize) -> Option<Vec<u8>> {
        let mut chain = Vec::new();
        let mut at = index;
        loop {
            let s = self.symbols.get(at)?;
            chain.push(&s.name);
            match s.parent {
                None => break,
                Some(p) if (p as usize) < at => at = p as usize,
                Some(_) => return None,
            }
        }
        let mut out = Vec::new();
        for (i, name) in chain.iter().rev().enumerate() {
            if i > 0 {
                out.extend_from_slice(b"::");
            }
            out.extend_from_slice(name);
        }
        Some(out)
    }

    /// Checks every rule of the module documentation.
    pub fn check(&self) -> Result<(), OmError> {
        check_facts(self).map_err(|e| refuse("code_graph", &e.what, e.detail))
    }

    /// The canonical encoding. Refuses facts that break a rule, so nothing
    /// is ever written that [`UnitFacts::decode`] would refuse.
    pub fn encode(&self) -> Result<Vec<u8>, OmError> {
        self.check()?;
        let mut out = Vec::new();
        out.extend_from_slice(FACTS_MAGIC);
        out.extend_from_slice(&FACTS_VERSION.to_le_bytes());
        out.extend_from_slice(&self.file_key.0);
        out.push(self.language.tag());
        out.extend_from_slice(&self.byte_len.to_le_bytes());
        match &self.status {
            ParseStatus::Parsed => out.push(0x01),
            ParseStatus::Refused { line, reason } => {
                out.push(0x02);
                out.extend_from_slice(&line.to_le_bytes());
                put_bytes(&mut out, reason);
            }
        }
        out.extend_from_slice(&self.expr_macros.to_le_bytes());
        put_u32(&mut out, self.symbols.len());
        for s in &self.symbols {
            put_symbol(&mut out, s);
        }
        put_u32(&mut out, self.modules.len());
        for m in &self.modules {
            out.extend_from_slice(&m.symbol.to_le_bytes());
            out.push(if m.inline { 0x01 } else { 0x02 });
            match &m.path_attr {
                PathAttr::None => out.push(0x01),
                PathAttr::Path(v) => {
                    out.push(0x02);
                    put_bytes(&mut out, v);
                }
                PathAttr::Unreadable => out.push(0x03),
            }
        }
        put_u32(&mut out, self.references.len());
        for r in &self.references {
            put_reference(&mut out, r);
        }
        put_u32(&mut out, self.matches.len());
        for m in &self.matches {
            put_opt(&mut out, m.enclosing);
            put_span(&mut out, &m.span);
            out.push(u8::from(m.catch_all));
            put_u32(&mut out, m.arms.len());
            for a in &m.arms {
                out.extend_from_slice(&a.to_le_bytes());
            }
        }
        put_u32(&mut out, self.holes.len());
        for h in &self.holes {
            put_opt(&mut out, h.enclosing);
            put_span(&mut out, &h.span);
            match &h.kind {
                HoleKind::MacroCall { path } => {
                    out.push(0x01);
                    put_path(&mut out, path);
                }
            }
            put_u32(&mut out, h.claimed.len());
            for c in &h.claimed {
                put_path(&mut out, &c.path);
                put_span(&mut out, &c.span);
            }
        }
        Ok(out)
    }

    /// The strict decoder: the same rules as [`UnitFacts::encode`], and
    /// refusals of truncation, trailing bytes and unknown tags.
    pub fn decode(bytes: &[u8]) -> Result<UnitFacts, OmError> {
        let mut r = Reader::for_site(bytes, 0, SITE);
        r.header(FACTS_MAGIC, FACTS_VERSION, "unit facts")?;
        let file_key = r.digest("file key")?;
        let at = r.at();
        let language = match r.u8("language")? {
            0x01 => Language::Rust,
            LANGUAGE_TAG_C_FAMILY => {
                return Err(r.refuse_at(
                    at,
                    "the C-family language tag is reserved for packet CODE-3",
                    "tag=0x02",
                ))
            }
            t => return Err(r.unknown_tag("language", at, t)),
        };
        let byte_len = r.u64("byte length")?;
        let at = r.at();
        let status = match r.u8("status")? {
            0x01 => ParseStatus::Parsed,
            0x02 => {
                let line = r.u32("refusal line")?;
                let reason = text(&mut r, "refusal reason", 1, MAX_REASON_BYTES)?;
                ParseStatus::Refused { line, reason }
            }
            t => return Err(r.unknown_tag("status", at, t)),
        };
        let expr_macros = r.u32("expression macro count")?;
        let n = count(&mut r, "symbols")?;
        let mut symbols = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            symbols.push(read_symbol(&mut r)?);
        }
        let n = count(&mut r, "modules")?;
        let mut modules = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            let symbol = r.u32("module symbol index")?;
            let at = r.at();
            let inline = match r.u8("module form")? {
                0x01 => true,
                0x02 => false,
                t => return Err(r.unknown_tag("module form", at, t)),
            };
            let at = r.at();
            let path_attr = match r.u8("path attribute")? {
                0x01 => PathAttr::None,
                0x02 => PathAttr::Path(text(&mut r, "path attribute", 1, MAX_REASON_BYTES)?),
                0x03 => PathAttr::Unreadable,
                t => return Err(r.unknown_tag("path attribute", at, t)),
            };
            modules.push(ModDecl {
                symbol,
                inline,
                path_attr,
            });
        }
        let n = count(&mut r, "references")?;
        let mut references = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            references.push(read_reference(&mut r)?);
        }
        let n = count(&mut r, "matches")?;
        let mut matches = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            let enclosing = read_opt(&mut r, "match enclosing symbol")?;
            let span = read_span(&mut r)?;
            let catch_all = read_bool(&mut r, "catch-all")?;
            let a = count(&mut r, "match arms")?;
            let mut arms = Vec::with_capacity(a.min(4096));
            for _ in 0..a {
                arms.push(r.u32("arm reference index")?);
            }
            matches.push(MatchFact {
                enclosing,
                span,
                arms,
                catch_all,
            });
        }
        let n = count(&mut r, "holes")?;
        let mut holes = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            let enclosing = read_opt(&mut r, "hole enclosing symbol")?;
            let span = read_span(&mut r)?;
            let at = r.at();
            let kind = match r.u8("hole kind")? {
                0x01 => HoleKind::MacroCall {
                    path: read_path(&mut r)?,
                },
                HOLE_TAG_PARSE_ERROR => {
                    return Err(r.refuse_at(
                        at,
                        "the parse-error hole tag is reserved for packet CODE-3",
                        "tag=0x02",
                    ))
                }
                t => return Err(r.unknown_tag("hole kind", at, t)),
            };
            let c = count(&mut r, "claimed references")?;
            let mut claimed = Vec::with_capacity(c.min(4096));
            for _ in 0..c {
                let path = read_path(&mut r)?;
                let span = read_span(&mut r)?;
                claimed.push(ClaimedRef { path, span });
            }
            holes.push(Hole {
                enclosing,
                span,
                kind,
                claimed,
            });
        }
        r.finish("unit facts")?;
        let facts = UnitFacts {
            file_key,
            language,
            byte_len,
            status,
            expr_macros,
            symbols,
            modules,
            references,
            matches,
            holes,
        };
        check_facts(&facts).map_err(|e| refuse(SITE, &e.what, e.detail))?;
        Ok(facts)
    }
}

// ------------------------------------------------------------------- writing

pub(crate) fn put_span(out: &mut Vec<u8>, s: &Span) {
    out.extend_from_slice(&s.start.to_le_bytes());
    out.extend_from_slice(&s.end.to_le_bytes());
}

pub(crate) fn put_opt(out: &mut Vec<u8>, v: Option<u32>) {
    match v {
        None => out.push(0x01),
        Some(i) => {
            out.push(0x02);
            out.extend_from_slice(&i.to_le_bytes());
        }
    }
}

pub(crate) fn put_path(out: &mut Vec<u8>, p: &CodePath) {
    out.push(u8::from(p.global));
    out.push(u8::from(p.qself));
    put_u32(out, p.segments.len());
    for s in &p.segments {
        put_bytes(out, s);
    }
}

fn put_symbol(out: &mut Vec<u8>, s: &Symbol) {
    out.push(s.kind.tag());
    put_bytes(out, &s.name);
    put_opt(out, s.parent);
    put_span(out, &s.span);
    out.push(s.visibility.tag());
    out.extend_from_slice(&s.surface.0);
    out.extend_from_slice(&s.body.0);
}

fn put_reference(out: &mut Vec<u8>, r: &Reference) {
    put_path(out, &r.path);
    out.push(r.place.tag());
    if let Place::Import { alias, glob } = &r.place {
        match alias {
            None => out.push(0x01),
            Some(a) => {
                out.push(0x02);
                put_bytes(out, a);
            }
        }
        out.push(u8::from(*glob));
    }
    put_opt(out, r.enclosing);
    put_span(out, &r.span);
}

/// The encoding of one reference alone: the tie-break of the reference
/// order.
fn reference_bytes(r: &Reference) -> Vec<u8> {
    let mut out = Vec::new();
    put_reference(&mut out, r);
    out
}

/// The canonical order of references: by `(start, end)`, then by their
/// encoded bytes. A builder sorts with this; [`UnitFacts::check`] requires
/// it, strictly.
pub fn reference_cmp(a: &Reference, b: &Reference) -> Ordering {
    a.span
        .key()
        .cmp(&b.span.key())
        .then_with(|| reference_bytes(a).cmp(&reference_bytes(b)))
}

// ------------------------------------------------------------------- reading

pub(crate) fn count(r: &mut Reader<'_>, field: &str) -> Result<usize, OmError> {
    let at = r.at();
    let n = r.u32(field)? as usize;
    if n > MAX_ELEMENTS {
        return Err(r.refuse_at(
            at,
            &format!("more {field} than the limit"),
            format!("count={n}, max={MAX_ELEMENTS}"),
        ));
    }
    Ok(n)
}

pub(crate) fn text(
    r: &mut Reader<'_>,
    field: &str,
    min: usize,
    max: usize,
) -> Result<Vec<u8>, OmError> {
    let at = r.at();
    let len = r.u32(field)? as usize;
    if len < min || len > max {
        return Err(r.refuse_at(
            at,
            &format!("a {field} is outside its length range"),
            format!("len={len}, min={min}, max={max}"),
        ));
    }
    let bytes = r.take(len, field)?.to_vec();
    if let Err(e) = std::str::from_utf8(&bytes) {
        return Err(r.refuse_at(
            at,
            &format!("a {field} is not UTF-8"),
            format!("valid_up_to={}", e.valid_up_to()),
        ));
    }
    Ok(bytes)
}

pub(crate) fn read_bool(r: &mut Reader<'_>, field: &str) -> Result<bool, OmError> {
    let at = r.at();
    match r.u8(field)? {
        0 => Ok(false),
        1 => Ok(true),
        b => Err(r.refuse_at(
            at,
            &format!("a {field} flag is neither 0 nor 1"),
            format!("byte={b:#04x}"),
        )),
    }
}

pub(crate) fn read_opt(r: &mut Reader<'_>, field: &str) -> Result<Option<u32>, OmError> {
    let at = r.at();
    match r.u8(field)? {
        0x01 => Ok(None),
        0x02 => Ok(Some(r.u32(field)?)),
        t => Err(r.unknown_tag(field, at, t)),
    }
}

pub(crate) fn read_span(r: &mut Reader<'_>) -> Result<Span, OmError> {
    Ok(Span {
        start: r.u32("span start")?,
        end: r.u32("span end")?,
    })
}

pub(crate) fn read_path(r: &mut Reader<'_>) -> Result<CodePath, OmError> {
    let global = read_bool(r, "global path")?;
    let qself = read_bool(r, "qualified self")?;
    let at = r.at();
    let n = r.u32("path segments")? as usize;
    if n > MAX_SEGMENTS {
        return Err(r.refuse_at(
            at,
            "more path segments than the limit",
            format!("count={n}, max={MAX_SEGMENTS}"),
        ));
    }
    let mut segments = Vec::with_capacity(n);
    for _ in 0..n {
        segments.push(text(r, "path segment", 1, MAX_SEGMENT_BYTES)?);
    }
    Ok(CodePath {
        global,
        qself,
        segments,
    })
}

fn read_symbol(r: &mut Reader<'_>) -> Result<Symbol, OmError> {
    let at = r.at();
    let tag = r.u8("symbol kind")?;
    let kind = SymbolKind::from_tag(tag).ok_or_else(|| r.unknown_tag("symbol kind", at, tag))?;
    let name = text(r, "symbol name", 1, MAX_SYMBOL_NAME_BYTES)?;
    let parent = read_opt(r, "symbol parent")?;
    let span = read_span(r)?;
    let at = r.at();
    let visibility = match r.u8("visibility")? {
        0x01 => Visibility::Public,
        0x02 => Visibility::Restricted,
        0x03 => Visibility::Private,
        t => return Err(r.unknown_tag("visibility", at, t)),
    };
    let surface = r.digest("surface digest")?;
    let body = r.digest("body digest")?;
    Ok(Symbol {
        kind,
        name,
        parent,
        span,
        visibility,
        surface,
        body,
    })
}

fn read_reference(r: &mut Reader<'_>) -> Result<Reference, OmError> {
    let path = read_path(r)?;
    let at = r.at();
    let place = match r.u8("reference place")? {
        0x01 => {
            let at = r.at();
            let alias = match r.u8("import alias")? {
                0x01 => None,
                0x02 => Some(text(r, "import alias", 1, MAX_SEGMENT_BYTES)?),
                t => return Err(r.unknown_tag("import alias", at, t)),
            };
            let glob = read_bool(r, "glob import")?;
            Place::Import { alias, glob }
        }
        0x02 => Place::Type,
        0x03 => Place::Expr,
        0x04 => Place::Pattern,
        0x05 => Place::ImplTrait,
        0x06 => Place::ImplSelf,
        0x07 => Place::MethodCallName,
        t => return Err(r.unknown_tag("reference place", at, t)),
    };
    let enclosing = read_opt(r, "reference enclosing symbol")?;
    let span = read_span(r)?;
    Ok(Reference {
        path,
        place,
        enclosing,
        span,
    })
}

// ------------------------------------------------------------------ the rules

pub(crate) struct Broken {
    pub(crate) what: String,
    pub(crate) detail: String,
}

pub(crate) fn broken(what: &str, detail: String) -> Broken {
    Broken {
        what: what.to_string(),
        detail,
    }
}

pub(crate) fn utf8_within(bytes: &[u8], min: usize, max: usize) -> bool {
    bytes.len() >= min && bytes.len() <= max && std::str::from_utf8(bytes).is_ok()
}

fn check_span(byte_len: u64, s: &Span, what: &str, index: usize) -> Result<(), Broken> {
    if s.start > s.end || u64::from(s.end) > byte_len {
        return Err(broken(
            "a span lies outside the file",
            format!(
                "{what}={index}, start={}, end={}, byte_len={byte_len}",
                s.start, s.end
            ),
        ));
    }
    Ok(())
}

pub(crate) fn check_path(
    p: &CodePath,
    allow_empty: bool,
    what: &str,
    index: usize,
) -> Result<(), Broken> {
    if p.segments.is_empty() && !allow_empty {
        return Err(broken("a path has no segment", format!("{what}={index}")));
    }
    if p.segments.len() > MAX_SEGMENTS {
        return Err(broken(
            "more path segments than the limit",
            format!("{what}={index}, count={}", p.segments.len()),
        ));
    }
    for seg in &p.segments {
        if !utf8_within(seg, 1, MAX_SEGMENT_BYTES) {
            return Err(broken(
                "a path segment is empty, too long or not UTF-8",
                format!("{what}={index}, len={}", seg.len()),
            ));
        }
    }
    Ok(())
}

fn check_enclosing(
    f: &UnitFacts,
    enclosing: Option<u32>,
    span: &Span,
    what: &str,
    index: usize,
) -> Result<(), Broken> {
    if let Some(e) = enclosing {
        match f.symbols.get(e as usize) {
            None => {
                return Err(broken(
                    "an enclosing symbol index is out of range",
                    format!("{what}={index}, enclosing={e}, symbols={}", f.symbols.len()),
                ))
            }
            Some(s) if !s.span.contains(span) => {
                return Err(broken(
                    "an enclosing symbol does not contain the element",
                    format!("{what}={index}, enclosing={e}"),
                ))
            }
            Some(_) => {}
        }
    }
    Ok(())
}

fn check_count(len: usize, what: &str) -> Result<(), Broken> {
    if len > MAX_ELEMENTS {
        return Err(broken(
            "more elements than the limit",
            format!("list={what}, count={len}, max={MAX_ELEMENTS}"),
        ));
    }
    Ok(())
}

fn check_facts(f: &UnitFacts) -> Result<(), Broken> {
    if f.status == ParseStatus::Parsed && f.byte_len > u64::from(MAX_UNIT_BYTES) {
        return Err(broken(
            "the file is longer than a unit may be",
            format!("byte_len={}, max={MAX_UNIT_BYTES}", f.byte_len),
        ));
    }
    if let ParseStatus::Refused { line, reason } = &f.status {
        if *line == 0 {
            return Err(broken("a refusal names line 0", String::new()));
        }
        if !utf8_within(reason, 1, MAX_REASON_BYTES) {
            return Err(broken(
                "a refusal reason is empty, too long or not UTF-8",
                format!("len={}", reason.len()),
            ));
        }
        if !(f.symbols.is_empty()
            && f.modules.is_empty()
            && f.references.is_empty()
            && f.matches.is_empty()
            && f.holes.is_empty()
            && f.expr_macros == 0)
        {
            return Err(broken(
                "a refused unit carries facts",
                format!(
                    "symbols={}, references={}, matches={}, holes={}, expr_macros={}",
                    f.symbols.len(),
                    f.references.len(),
                    f.matches.len(),
                    f.holes.len(),
                    f.expr_macros
                ),
            ));
        }
    }
    check_count(f.symbols.len(), "symbols")?;
    check_count(f.modules.len(), "modules")?;
    check_count(f.references.len(), "references")?;
    check_count(f.matches.len(), "matches")?;
    check_count(f.holes.len(), "holes")?;

    for (i, s) in f.symbols.iter().enumerate() {
        if !utf8_within(&s.name, 1, MAX_SYMBOL_NAME_BYTES) {
            return Err(broken(
                "a symbol name is empty, too long or not UTF-8",
                format!("symbol={i}, len={}", s.name.len()),
            ));
        }
        check_span(f.byte_len, &s.span, "symbol", i)?;
        if i > 0 {
            let p = &f.symbols[i - 1].span;
            // Ascending by start, then by end descending: a container first.
            let order = p.start.cmp(&s.span.start).then(s.span.end.cmp(&p.end));
            if order != Ordering::Less {
                return Err(broken(
                    "symbols are not strictly ascending by (start, end descending)",
                    format!("symbol={i}"),
                ));
            }
        }
        match s.parent {
            None => {
                if s.kind == SymbolKind::Variant {
                    return Err(broken("a variant has no parent", format!("symbol={i}")));
                }
            }
            Some(p) => {
                let parent = match f.symbols.get(p as usize) {
                    Some(parent) if (p as usize) < i => parent,
                    _ => {
                        return Err(broken(
                            "a parent index is not an earlier symbol",
                            format!("symbol={i}, parent={p}"),
                        ))
                    }
                };
                if !parent.span.contains(&s.span) {
                    return Err(broken(
                        "a parent does not contain its child",
                        format!("symbol={i}, parent={p}"),
                    ));
                }
                if s.kind == SymbolKind::Variant && parent.kind != SymbolKind::Enum {
                    return Err(broken(
                        "a variant's parent is not an enum",
                        format!("symbol={i}, parent={p}"),
                    ));
                }
            }
        }
    }

    let module_symbols = f
        .symbols
        .iter()
        .filter(|s| s.kind == SymbolKind::Module)
        .count();
    if module_symbols != f.modules.len() {
        return Err(broken(
            "the module declarations do not match the module symbols",
            format!(
                "module_symbols={module_symbols}, modules={}",
                f.modules.len()
            ),
        ));
    }
    for (i, m) in f.modules.iter().enumerate() {
        if i > 0 && f.modules[i - 1].symbol >= m.symbol {
            return Err(broken(
                "modules are not strictly ascending by symbol index",
                format!("module={i}"),
            ));
        }
        match f.symbols.get(m.symbol as usize) {
            Some(s) if s.kind == SymbolKind::Module => {}
            _ => {
                return Err(broken(
                    "a module declaration names no module symbol",
                    format!("module={i}, symbol={}", m.symbol),
                ))
            }
        }
        if let PathAttr::Path(v) = &m.path_attr {
            if !utf8_within(v, 1, MAX_REASON_BYTES) {
                return Err(broken(
                    "a path attribute is empty, too long or not UTF-8",
                    format!("module={i}, len={}", v.len()),
                ));
            }
        }
    }

    for (i, r) in f.references.iter().enumerate() {
        let glob = matches!(r.place, Place::Import { glob: true, .. });
        check_path(&r.path, glob, "reference", i)?;
        if let Place::Import {
            alias: Some(a),
            glob,
        } = &r.place
        {
            if *glob {
                return Err(broken(
                    "a glob import has an alias",
                    format!("reference={i}"),
                ));
            }
            if !utf8_within(a, 1, MAX_SEGMENT_BYTES) {
                return Err(broken(
                    "an import alias is empty, too long or not UTF-8",
                    format!("reference={i}"),
                ));
            }
        }
        check_span(f.byte_len, &r.span, "reference", i)?;
        check_enclosing(f, r.enclosing, &r.span, "reference", i)?;
        if i > 0 && reference_cmp(&f.references[i - 1], r) != Ordering::Less {
            return Err(broken(
                "references are not strictly ascending by (start, end, bytes)",
                format!("reference={i}"),
            ));
        }
    }

    for (i, m) in f.matches.iter().enumerate() {
        check_span(f.byte_len, &m.span, "match", i)?;
        check_enclosing(f, m.enclosing, &m.span, "match", i)?;
        if i > 0 && f.matches[i - 1].span.key() >= m.span.key() {
            return Err(broken(
                "matches are not strictly ascending by (start, end)",
                format!("match={i}"),
            ));
        }
        check_count(m.arms.len(), "match arms")?;
        for (k, a) in m.arms.iter().enumerate() {
            if k > 0 && m.arms[k - 1] >= *a {
                return Err(broken(
                    "arm indices are not strictly ascending",
                    format!("match={i}, arm={k}"),
                ));
            }
            match f.references.get(*a as usize) {
                Some(r) if r.place == Place::Pattern && m.span.contains(&r.span) => {}
                _ => {
                    return Err(broken(
                        "an arm index names no pattern reference inside the match",
                        format!("match={i}, arm={k}, index={a}"),
                    ))
                }
            }
        }
    }

    for (i, h) in f.holes.iter().enumerate() {
        check_span(f.byte_len, &h.span, "hole", i)?;
        check_enclosing(f, h.enclosing, &h.span, "hole", i)?;
        if i > 0 && f.holes[i - 1].span.key() >= h.span.key() {
            return Err(broken(
                "holes are not strictly ascending by (start, end)",
                format!("hole={i}"),
            ));
        }
        match &h.kind {
            HoleKind::MacroCall { path } => check_path(path, false, "hole", i)?,
        }
        check_count(h.claimed.len(), "claimed references")?;
        for (k, c) in h.claimed.iter().enumerate() {
            check_path(&c.path, false, "claimed reference", k)?;
            if !h.span.contains(&c.span) {
                return Err(broken(
                    "a claimed reference lies outside its hole",
                    format!("hole={i}, claimed={k}"),
                ));
            }
            if k > 0 && h.claimed[k - 1].span.key() >= c.span.key() {
                return Err(broken(
                    "claimed references are not strictly ascending by (start, end)",
                    format!("hole={i}, claimed={k}"),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(b: u8) -> Digest32 {
        Digest32([b; 32])
    }

    fn path(segs: &[&str]) -> CodePath {
        CodePath {
            global: false,
            qself: false,
            segments: segs.iter().map(|s| s.as_bytes().to_vec()).collect(),
        }
    }

    fn span(start: u32, end: u32) -> Span {
        Span { start, end }
    }

    /// A unit with one of everything: an enum with a variant, a function
    /// holding a match with two pattern arms, an import and a hole.
    fn sample() -> UnitFacts {
        UnitFacts {
            file_key: d(7),
            language: Language::Rust,
            byte_len: 200,
            status: ParseStatus::Parsed,
            expr_macros: 2,
            symbols: vec![
                Symbol {
                    kind: SymbolKind::Enum,
                    name: b"E".to_vec(),
                    parent: None,
                    span: span(10, 40),
                    visibility: Visibility::Public,
                    surface: d(1),
                    body: d(2),
                },
                Symbol {
                    kind: SymbolKind::Variant,
                    name: b"A".to_vec(),
                    parent: Some(0),
                    span: span(20, 21),
                    visibility: Visibility::Public,
                    surface: d(3),
                    body: d(4),
                },
                Symbol {
                    kind: SymbolKind::Function,
                    name: b"f".to_vec(),
                    parent: None,
                    span: span(50, 190),
                    visibility: Visibility::Private,
                    surface: d(5),
                    body: d(6),
                },
            ],
            modules: Vec::new(),
            references: vec![
                Reference {
                    path: path(&["std", "fmt"]),
                    place: Place::Import {
                        alias: Some(b"f".to_vec()),
                        glob: false,
                    },
                    enclosing: None,
                    span: span(0, 8),
                },
                Reference {
                    path: path(&["E", "A"]),
                    place: Place::Pattern,
                    enclosing: Some(2),
                    span: span(80, 84),
                },
                Reference {
                    path: path(&["E", "B"]),
                    place: Place::Pattern,
                    enclosing: Some(2),
                    span: span(90, 94),
                },
                Reference {
                    path: path(&["x"]),
                    place: Place::MethodCallName,
                    enclosing: Some(2),
                    span: span(120, 121),
                },
            ],
            matches: vec![MatchFact {
                enclosing: Some(2),
                span: span(70, 110),
                arms: vec![1, 2],
                catch_all: false,
            }],
            holes: vec![Hole {
                enclosing: Some(2),
                span: span(130, 160),
                kind: HoleKind::MacroCall { path: path(&["m"]) },
                claimed: vec![ClaimedRef {
                    path: path(&["a", "b"]),
                    span: span(135, 139),
                }],
            }],
        }
    }

    #[test]
    fn h_parse_2_round_trip_is_exact() {
        let f = sample();
        let bytes = f.encode().expect("sample encodes");
        let back = UnitFacts::decode(&bytes).expect("sample decodes");
        assert_eq!(back, f);
        assert_eq!(back.encode().expect("re-encode"), bytes);
        let refused = UnitFacts::refused(d(9), 12, 3, b"no".to_vec());
        let rb = refused.encode().expect("refused encodes");
        assert_eq!(UnitFacts::decode(&rb).expect("refused decodes"), refused);
    }

    #[test]
    fn h_parse_2_decoder_refuses_every_truncation_and_trailing_bytes() {
        let bytes = sample().encode().expect("encodes");
        for cut in 0..bytes.len() {
            let e = UnitFacts::decode(&bytes[..cut]).expect_err("a truncation must be refused");
            let t = e.to_string();
            assert!(t.contains("code_graph.decode"), "cut={cut}: {t}");
        }
        let mut longer = bytes.clone();
        longer.push(0);
        let e = UnitFacts::decode(&longer).expect_err("trailing byte");
        assert!(e.to_string().contains("bytes follow the end"), "{e}");
    }

    #[test]
    fn h_parse_2_decoder_refuses_a_count_past_the_element_bound() {
        // The symbol count sits after the header, file key, language, byte
        // length, status and expression-macro count (offsets as in
        // `tag_offsets`). One past the bound is refused by name, before any
        // element is read; the bound itself reads on and fails later.
        let at = 13 + 2 + 32 + 1 + 8 + 1 + 4;
        let mut bytes = sample().encode().expect("encodes");
        let n = u32::try_from(sample().symbols.len()).expect("small");
        assert_eq!(
            bytes[at..at + 4],
            n.to_le_bytes(),
            "the offset names the count"
        );
        let past = u32::try_from(MAX_ELEMENTS + 1).expect("fits");
        bytes[at..at + 4].copy_from_slice(&past.to_le_bytes());
        let e = UnitFacts::decode(&bytes).expect_err("past the bound");
        assert!(e.to_string().contains("more symbols than the limit"), "{e}");
        let at_bound = u32::try_from(MAX_ELEMENTS).expect("fits");
        bytes[at..at + 4].copy_from_slice(&at_bound.to_le_bytes());
        let e = UnitFacts::decode(&bytes).expect_err("runs out of bytes");
        assert!(!e.to_string().contains("than the limit"), "{e}");
    }

    /// Offsets of the tag bytes of `sample()`'s encoding, found by walking
    /// the production by hand (not by the decoder).
    fn tag_offsets() -> Vec<(usize, &'static str)> {
        let header = 13 + 2;
        let language = header + 32;
        let status = language + 1 + 8;
        // symbol 0 starts after status (1) and expr_macros (4) and the count (4).
        let sym0 = status + 1 + 4 + 4;
        vec![
            (language, "language"),
            (status, "status"),
            (sym0, "symbol kind"),
        ]
    }

    #[test]
    fn h_parse_2_decoder_refuses_unknown_and_reserved_tags() {
        let bytes = sample().encode().expect("encodes");
        for (at, field) in tag_offsets() {
            for bad in [0x00u8, 0x7f, 0xff] {
                let mut b = bytes.clone();
                b[at] = bad;
                let e = UnitFacts::decode(&b).expect_err("unknown tag");
                assert!(
                    e.to_string().contains(&format!("unknown {field} tag")),
                    "{e}"
                );
            }
        }
        let mut b = bytes.clone();
        b[tag_offsets()[0].0] = LANGUAGE_TAG_C_FAMILY;
        let e = UnitFacts::decode(&b).expect_err("reserved language");
        assert!(e.to_string().contains("reserved for packet CODE-3"), "{e}");
        // The hole kind of the sample's one hole: find it by encoding the
        // facts with no holes and reading the offset after the hole count.
        let mut no_holes = sample();
        no_holes.holes.clear();
        let prefix = no_holes.encode().expect("encodes").len();
        // enclosing opt (5) + span (8) after the u32 hole count.
        let kind_at = prefix + 5 + 8;
        assert_eq!(bytes[kind_at], 0x01);
        let mut b = bytes.clone();
        b[kind_at] = HOLE_TAG_PARSE_ERROR;
        let e = UnitFacts::decode(&b).expect_err("reserved hole kind");
        assert!(e.to_string().contains("parse-error hole tag"), "{e}");
        b[kind_at] = 0x09;
        let e = UnitFacts::decode(&b).expect_err("unknown hole kind");
        assert!(e.to_string().contains("unknown hole kind tag"), "{e}");
    }

    fn refused_with(f: UnitFacts, what: &str) {
        let e = f.encode().expect_err("the encoder must refuse");
        assert!(e.to_string().contains(what), "want {what:?}, got {e}");
    }

    #[test]
    fn h_parse_2_unsorted_and_broken_input_is_refused() {
        let mut f = sample();
        f.symbols.swap(0, 2);
        refused_with(f, "symbols are not strictly ascending");

        let mut f = sample();
        // A child placed before its container (same start, smaller end first).
        f.symbols[1].span = span(10, 20);
        f.symbols[1].kind = SymbolKind::Const;
        f.symbols[0].span = span(10, 40);
        f.symbols.swap(0, 1);
        f.symbols[0].parent = None;
        f.symbols[1].parent = None;
        refused_with(f, "symbols are not strictly ascending");

        let mut f = sample();
        // Two symbols with the same span: equal neighbours are not strictly
        // ascending.
        f.symbols[1].span = f.symbols[0].span;
        f.symbols[1].kind = SymbolKind::Const;
        f.symbols[1].parent = None;
        refused_with(f, "symbols are not strictly ascending");

        let mut f = sample();
        f.references.swap(1, 2);
        refused_with(f, "references are not strictly ascending");

        let mut f = sample();
        let dup = f.references[1].clone();
        f.references.insert(1, dup);
        f.matches[0].arms = vec![2, 3];
        refused_with(f, "references are not strictly ascending");

        let mut f = sample();
        f.matches[0].arms = vec![2, 1];
        refused_with(f, "arm indices are not strictly ascending");

        let mut f = sample();
        f.matches[0].arms = vec![0];
        refused_with(f, "names no pattern reference inside the match");

        let mut f = sample();
        f.symbols[1].parent = Some(2);
        refused_with(f, "parent index is not an earlier symbol");

        let mut f = sample();
        f.symbols[1].parent = None;
        refused_with(f, "a variant has no parent");

        let mut f = sample();
        f.symbols[1].span = span(20, 45);
        refused_with(f, "does not contain its child");

        let mut f = sample();
        f.references[1].span = span(80, 201);
        refused_with(f, "outside the file");

        let mut f = sample();
        f.references[3].enclosing = Some(0);
        refused_with(f, "does not contain the element");

        let mut f = sample();
        f.holes[0].claimed[0].span = span(125, 139);
        refused_with(f, "outside its hole");

        let mut f = sample();
        f.holes.push(f.holes[0].clone());
        refused_with(f, "holes are not strictly ascending");

        let mut f = sample();
        f.references[0].place = Place::Import {
            alias: Some(b"x".to_vec()),
            glob: true,
        };
        refused_with(f, "a glob import has an alias");

        let mut f = sample();
        f.references[2].path.segments.clear();
        refused_with(f, "a path has no segment");

        let mut f = UnitFacts::refused(d(1), 10, 1, b"r".to_vec());
        f.expr_macros = 1;
        refused_with(f, "a refused unit carries facts");

        let f = UnitFacts::refused(d(1), 10, 0, b"r".to_vec());
        refused_with(f, "line 0");

        let mut f = sample();
        f.byte_len = u64::from(MAX_UNIT_BYTES) + 1;
        refused_with(f, "longer than a unit may be");
    }

    #[test]
    fn decoder_applies_the_same_rules_as_the_encoder() {
        // Encode a valid sample, then swap two references' bytes in place:
        // both encode to the same length, so only the order rule can catch it.
        let f = sample();
        let mut g = f.clone();
        g.references.swap(1, 2);
        let mut bytes = f.encode().expect("encodes");
        let start = {
            let mut no_refs = f.clone();
            no_refs.references.clear();
            no_refs.matches.clear();
            no_refs.holes.clear();
            // header .. symbols, then the reference count.
            no_refs.encode().expect("encodes").len() - 12 + 4
        };
        let r1 = reference_bytes(&f.references[0]).len();
        let a = start + r1;
        let len = reference_bytes(&f.references[1]).len();
        let swapped: Vec<u8> = [
            reference_bytes(&g.references[1]),
            reference_bytes(&g.references[2]),
        ]
        .concat();
        assert_eq!(&bytes[a..a + len], &reference_bytes(&f.references[1])[..]);
        bytes[a..a + 2 * len].copy_from_slice(&swapped);
        let e = UnitFacts::decode(&bytes).expect_err("unsorted references on the wire");
        assert!(
            e.to_string()
                .contains("references are not strictly ascending"),
            "{e}"
        );
    }

    /// The sample with two module symbols before the enum: an inline one
    /// with a `#[path]` and a file one.
    fn with_modules() -> UnitFacts {
        let mut f = sample();
        let m = |name: &[u8], a: u32, b: u32| Symbol {
            kind: SymbolKind::Module,
            name: name.to_vec(),
            parent: None,
            span: span(a, b),
            visibility: Visibility::Private,
            surface: d(8),
            body: d(9),
        };
        f.references[0].span = span(196, 199);
        f.references.rotate_left(1);
        f.matches[0].arms = vec![0, 1];
        f.byte_len = 200;
        f.symbols.insert(0, m(b"a", 0, 4));
        f.symbols.insert(1, m(b"b", 5, 9));
        for s in &mut f.symbols[2..] {
            s.parent = s.parent.map(|p| p + 2);
        }
        for r in &mut f.references {
            r.enclosing = r.enclosing.map(|p| p + 2);
        }
        f.matches[0].enclosing = Some(4);
        f.holes[0].enclosing = Some(4);
        f.modules = vec![
            ModDecl {
                symbol: 0,
                inline: true,
                path_attr: PathAttr::Path(b"x/y.rs".to_vec()),
            },
            ModDecl {
                symbol: 1,
                inline: false,
                path_attr: PathAttr::Unreadable,
            },
        ];
        f
    }

    #[test]
    fn module_declarations_round_trip_and_are_checked() {
        let f = with_modules();
        let bytes = f.encode().expect("encodes");
        assert_eq!(UnitFacts::decode(&bytes).expect("decodes"), f);
        for cut in 0..bytes.len() {
            assert!(UnitFacts::decode(&bytes[..cut]).is_err(), "cut={cut}");
        }

        let mut g = f.clone();
        g.modules.pop();
        refused_with(g, "do not match the module symbols");

        let mut g = f.clone();
        g.modules.swap(0, 1);
        refused_with(g, "modules are not strictly ascending");

        let mut g = f.clone();
        g.modules[1].symbol = 2;
        refused_with(g, "names no module symbol");

        let mut g = f.clone();
        g.modules[0].path_attr = PathAttr::Path(Vec::new());
        refused_with(g, "a path attribute is empty");

        // The form tag of the first module declaration, walked by hand:
        // header, file key, language, length, status, expr_macros, symbol
        // count, the symbols, the module count, the symbol index.
        let mut syms = Vec::new();
        for s in &f.symbols {
            put_symbol(&mut syms, s);
        }
        let form_at = 13 + 2 + 32 + 1 + 8 + 1 + 4 + 4 + syms.len() + 4 + 4;
        assert_eq!(bytes[form_at], 0x01, "the inline form tag");
        let mut b = bytes.clone();
        b[form_at] = 0x07;
        let e = UnitFacts::decode(&b).expect_err("unknown form");
        assert!(e.to_string().contains("unknown module form tag"), "{e}");
        let mut b = bytes.clone();
        b[form_at + 1] = 0x09;
        let e = UnitFacts::decode(&b).expect_err("unknown path attribute");
        assert!(e.to_string().contains("unknown path attribute tag"), "{e}");
    }

    #[test]
    fn symbol_id_preimage_is_the_stated_bytes() {
        assert_eq!(
            symbol_id_preimage(b"om-ir", b"code_graph::UnitFacts", SymbolKind::Struct),
            b"om-sym-v1\0om-ir\0code_graph::UnitFacts\0\x03".to_vec()
        );
        assert_eq!(
            facts_digest_preimage(b"xy"),
            b"om-code-facts-v1\0xy".to_vec()
        );
    }

    #[test]
    fn in_file_path_joins_names_from_the_outside() {
        let f = sample();
        assert_eq!(f.in_file_path(1).as_deref(), Some(&b"E::A"[..]));
        assert_eq!(f.in_file_path(2).as_deref(), Some(&b"f"[..]));
        assert_eq!(f.in_file_path(9), None);
    }

    #[test]
    fn kind_tags_are_distinct_and_round_trip() {
        for (i, k) in SYMBOL_KINDS.iter().enumerate() {
            assert_eq!(k.tag() as usize, i + 1);
            assert_eq!(SymbolKind::from_tag(k.tag()), Some(*k));
        }
        assert_eq!(SymbolKind::from_tag(0), None);
        assert_eq!(SymbolKind::from_tag(13), None);
    }
}
