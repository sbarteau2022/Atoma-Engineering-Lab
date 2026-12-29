//! The linked code graph (R22 card section 22, design D4, D5, D7, D9;
//! packet CODE-2): the unit facts of a manifest, placed in their crates and
//! modules, with every path they write resolved by rule, and one canonical
//! binary encoding of the result.
//!
//! Plain data and its encoding, as [`crate::code_graph`] is for one file.
//! Nothing here parses, resolves or hashes: the link step is [`crate::link`],
//! which also computes the graph digest (SHA-256 of
//! [`graph_digest_preimage`]). No JSON and no serde.
//!
//! Provenance: written in this repository, packet CODE-2, 2026-12-19; no
//! source carried. It was `om_harness::ir::code_link` until 2026-12-24
//! (ONE_MIND.md §3.3.1, Result 9); the bytes are unchanged. The encoding
//! follows the house pattern of [`crate::code_graph`]: magic and version
//! first, fixed-width little-endian integers, `u32` length prefixes, no tag
//! 0, and a strict decoder that refuses truncation, trailing bytes, unknown
//! tags and unsorted lists, naming the offset.
//!
//! # Proven and claimed links are two types
//!
//! A path that resolves to exactly one workspace symbol is a
//! [`ProvenLink`]: its target is that symbol, and its proof is the site
//! (unit, span, line) and the chain of `use` declarations it went through
//! ([`ProvenLink::via`]). Everything else is a [`ClaimedLink`] with a
//! [`Standing`]: [`Standing::Ambiguous`] (two or more candidates, all
//! listed), [`Standing::External`] (the path leaves the tracked workspace:
//! `std`, `core`, `alloc`, a registry crate, the standard prelude or a
//! primitive type), [`Standing::Unresolved`] (a hole, with a
//! [`Reason`]), and [`Standing::ByName`] for a method call, which has no
//! receiver type here and so is never proven (D4): it carries the number
//! of workspace functions of that name. The two lists are separate fields of
//! [`CodeGraph`]; nothing converts one into the other.
//!
//! # The C family and the ABI (packet CODE-3)
//!
//! A C-family unit is a crate of its own: package `c-family`, target kind
//! `file`, target its path, so its root is `c-family#file=<path>` and two
//! files that declare one name hold two symbols. Nothing joins translation
//! units: no compiler, no `compile_commands`, no preprocessor.
//!
//! - An `#include` is a [`LinkKind::Includes`] link and is **never proven**
//!   (the rules refuse a proven one): which file the line reads depends on
//!   search paths no tracked byte states. Its standing lists the C-family
//!   units the written path could name (beside the including file, or a path
//!   that ends with it; rule 8 of [`crate::link`]) ([`Standing::Unproven`] for
//!   one, [`Standing::Ambiguous`] for several); with none it is external
//!   (angle form) or unresolved.
//! - A Rust `extern "C"` item and the C-family declarations of the same
//!   name meet in a [`LinkKind::Abi`] link. It is proven when every parsed
//!   C-family function of that name is one declaration (the same signature
//!   digest, see `AbiItem::signature` of [`crate::code_graph`]), at most
//!   one of them is a definition, no floored or refused C-family file may
//!   declare it too, and no listed C-family path was left unread. The link
//!   goes to the definition when there is one, else to the first
//!   declaration by file path and offset; the other declarations of the
//!   group are its hops ([`ProvenLink::via`], each the unit and span of a
//!   C-family symbol). What "proven" states, in full: the name is the same
//!   byte for byte; both sides are declarations a parser read; and the
//!   C-family side is one declaration, written the same wherever it is
//!   repeated, with at most one body. It does **not** state that the Rust
//!   signature agrees with the C one (nothing compares them), that the two
//!   are linked into one binary, or that a macro does not rename either.
//!   Declarations of one name with different signature digests (a real
//!   conflict between two texts), or two definitions, are
//!   [`Standing::Ambiguous`]; one declaration group that another file could
//!   add to (refused, floored and writing the name, or listed and not read),
//!   or with more than [`MAX_HOPS`] other declarations, is
//!   [`Standing::Unproven`]; none is
//!   [`Standing::Unresolved`] with [`Reason::AbiNoDeclaration`],
//!   [`Reason::AbiOnlyInFloored`], [`Reason::AbiNameUnreadable`] or, when
//!   the manifest lists C-family paths nobody read,
//!   [`Reason::AbiCFamilyNotRead`].
//! - A C-family file the parser could not prove (a syntax error, a language
//!   the grammar does not cover) stands [`UnitStanding::Floored`] and has a
//!   [`HoleKind::FlooredFile`] hole with the identifiers it writes.
//!
//! # What the link step does not do (D9)
//!
//! No type inference, no trait dispatch, no macro expansion, no evaluation
//! of `cfg` (both sides are kept, and two items that share an identity are
//! joined by a [`LinkKind::SameSymbol`] link), no privacy check, and block
//! scopes are not told apart from the function that holds them.
//!
//! # The canonical encoding
//!
//! ```text
//! graph     = "om-code-graph" (13 bytes)  version:u16 (=2)
//!             unit_count:u32 unit*  crate_count:u32 crate*
//!             symbol_count:u32 symbol*
//!             proven_count:u32 proven*  claimed_count:u32 claimed*
//!             hole_count:u32 hole*
//! unit      = path:bytes (1 ..= 4096, UTF-8)  file_key:digest  facts:digest
//!             byte_len:u64  language:u8 (code_graph's)  standing:u8
//! standing  = 0x01 placed (in at least one crate's module tree; a parsed
//!                  C-family unit is placed in its own crate)
//!           | 0x02 unplaced (inside a workspace member, reached by no module
//!                  declaration)
//!           | 0x03 refused (the parser refused the file)
//!           | 0x04 floored (a C-family file kept at file level)
//! crate     = root:bytes (1 ..= 4096, UTF-8)  package:bytes (1 ..= 4096)
//!             target_kind:u8  target:bytes (1 ..= 4096)  root_unit:u32
//! target_kind = 0x01 lib | 0x02 bin | 0x03 test | 0x04 example | 0x05 bench
//!             | 0x06 build | 0x07 file (a C-family unit)
//! symbol    = id:digest  kind:u8 (code_graph's symbol kind)  crate:u32
//!             qpath:bytes (0 ..= 65536, UTF-8)  unit:u32  span  line:u32
//!             parent:opt
//! proven    = link_kind:u8 [catch_all:bool, matches_on only]  from:u32
//!             to:u32  site  via_count:u32 (<= 64) hop*
//! claimed   = link_kind:u8 [catch_all:bool, matches_on only]  from:u32
//!             site  path  claim
//! claim     = 0x01 ambiguous count:u32 (>= 2) candidate:u32* (ascending)
//!           | 0x02 by_name count:u32
//!           | 0x03 external
//!           | 0x04 unresolved reason:u8
//!           | 0x05 unproven count:u32 (>= 1) candidate:u32* (ascending)
//! site      = unit:u32  span  line:u32 (>= 1)
//! hop       = unit:u32  span
//! hole      = unit:u32  line:u32 (>= 1)  hole_kind:u8
//!             detail:bytes (1 ..= 4096, UTF-8)
//!             name_count:u32 name:bytes (1 ..= 256, UTF-8)*  (ascending, distinct)
//! link_kind = 0x01 defines | 0x02 contains | 0x03 imports | 0x04 refers_to
//!           | 0x05 calls | 0x06 matches_on | 0x07 implements
//!           | 0x08 same_symbol | 0x09 includes | 0x0a abi
//! hole_kind = 0x01 refused_file | 0x02 macro_call | 0x03 module_file
//!           | 0x04 path_attribute | 0x05 unplaced_file | 0x06 floored_file
//! span, opt, path: as in code_graph.
//! ```
//!
//! # The rules ([`CodeGraph::check`]; the encoder and decoder apply them)
//!
//! - Units are strictly ascending by path; crates by root; symbols by
//!   `(id, unit, span start, span end)`; proven links, claimed links and
//!   holes by their encoded bytes. So equal graphs are equal bytes.
//! - Every index names an element that exists; every span lies inside its
//!   unit (`start <= end <= byte_len`).
//! - A symbol with no parent is a crate's root module: kind module and an
//!   empty qualified path; every other symbol has a non-empty one. Parent
//!   chains end (no cycle).
//! - `catch_all` is written for `matches_on` alone.
//! - An ambiguous claim lists at least two candidates, strictly ascending;
//!   an unproven claim at least one.
//! - An `includes` link is never proven. A proven `abi` link goes from a
//!   symbol of a Rust unit to a symbol of a C-family unit.
//! - A floored unit is a C-family unit.
//! - Version 1 (packet CODE-2) is refused by its number: its unit record
//!   has no language.

use crate::code_graph::{
    broken, check_path, put_path, put_span, read_bool, read_opt, read_path, read_span, utf8_within,
    Broken, CodePath, Language, Span, SymbolKind,
};
use om_harness::ir::harness::{put_bytes, put_u32, refuse, Reader};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::cmp::Ordering;

/// First bytes of a graph encoding.
pub const GRAPH_MAGIC: &[u8; 13] = b"om-code-graph";
/// The graph encoding version this build writes and reads.
pub const GRAPH_VERSION: u16 = 2;
/// Domain of the graph digest: SHA-256 of `"om-code-graph-v2" 0x00` and the
/// encoding ([`graph_digest_preimage`]).
pub const GRAPH_DIGEST_DOMAIN: &[u8] = b"om-code-graph-v2";
/// Most elements of one list of a graph.
pub const MAX_GRAPH_ELEMENTS: usize = 1 << 24;
/// Longest unit path, crate root, package or target name, hole detail.
pub const MAX_NAME_BYTES: usize = 4096;
/// Longest qualified path of a symbol.
pub const MAX_QPATH_BYTES: usize = 65536;
/// Most `use` hops on one proven link's proof. The link step follows
/// re-exports to a depth of 8 ([`REEXPORT_DEPTH`]); a path may cross several
/// modules, each with its own chain, so the bound on the record is larger.
pub const MAX_HOPS: usize = 64;
/// How deep the link step follows `use` declarations that lead to other
/// `use` declarations (re-exports) before it records a hole (D4).
pub const REEXPORT_DEPTH: usize = 8;
/// The package name of every C-family unit's crate.
pub const C_FAMILY_PACKAGE: &[u8] = b"c-family";

const SITE: &str = "code_link.decode";

/// Where a unit stands in the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UnitStanding {
    /// In at least one crate's module tree.
    Placed,
    /// Inside a workspace member's directory and reached by no module
    /// declaration: a fixture, a file only `include!` reads, or dead code.
    /// Its paths are not resolved; [`HoleKind::UnplacedFile`] keeps the
    /// names it writes.
    Unplaced,
    /// The parser refused it ([`HoleKind::RefusedFile`]).
    Refused,
    /// A C-family file kept at file level ([`HoleKind::FlooredFile`]): no
    /// symbols, the identifiers it writes.
    Floored,
}

impl UnitStanding {
    pub fn tag(self) -> u8 {
        match self {
            UnitStanding::Placed => 0x01,
            UnitStanding::Unplaced => 0x02,
            UnitStanding::Refused => 0x03,
            UnitStanding::Floored => 0x04,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            UnitStanding::Placed => "placed",
            UnitStanding::Unplaced => "unplaced",
            UnitStanding::Refused => "refused",
            UnitStanding::Floored => "floored",
        }
    }
}

/// One file of the manifest: a `.rs` file that lies in a workspace member,
/// or a C-family file anywhere.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphUnit {
    /// Repository-relative path, `/`-separated.
    pub path: Vec<u8>,
    pub file_key: Digest32,
    /// The digest of its unit facts (`om-code`'s `facts_digest`).
    pub facts: Digest32,
    pub byte_len: u64,
    pub language: Language,
    pub standing: UnitStanding,
}

/// What kind of cargo target a crate is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TargetKind {
    Lib,
    Bin,
    Test,
    Example,
    Bench,
    Build,
    /// One C-family file (packet CODE-3): not a cargo target.
    CFile,
}

const TARGET_KINDS: [TargetKind; 7] = [
    TargetKind::Lib,
    TargetKind::Bin,
    TargetKind::Test,
    TargetKind::Example,
    TargetKind::Bench,
    TargetKind::Build,
    TargetKind::CFile,
];

impl TargetKind {
    pub fn tag(self) -> u8 {
        match self {
            TargetKind::Lib => 0x01,
            TargetKind::Bin => 0x02,
            TargetKind::Test => 0x03,
            TargetKind::Example => 0x04,
            TargetKind::Bench => 0x05,
            TargetKind::Build => 0x06,
            TargetKind::CFile => 0x07,
        }
    }

    pub fn from_tag(tag: u8) -> Option<TargetKind> {
        TARGET_KINDS.iter().copied().find(|k| k.tag() == tag)
    }

    /// The word used in a crate root (`<package>#<word>=<target>`) and in
    /// `om-code`'s output.
    pub fn name(self) -> &'static str {
        match self {
            TargetKind::Lib => "lib",
            TargetKind::Bin => "bin",
            TargetKind::Test => "test",
            TargetKind::Example => "example",
            TargetKind::Bench => "bench",
            TargetKind::Build => "build",
            TargetKind::CFile => "file",
        }
    }
}

/// The `root` of a crate's symbol identities ([`crate::code_graph`]'s
/// module documentation): the package name for a library, and
/// `<package>#<kind>=<target>` for any other target.
pub fn crate_root(package: &[u8], kind: TargetKind, target: &[u8]) -> Vec<u8> {
    if kind == TargetKind::Lib {
        return package.to_vec();
    }
    let mut out = package.to_vec();
    out.push(b'#');
    out.extend_from_slice(kind.name().as_bytes());
    out.push(b'=');
    out.extend_from_slice(target);
    out
}

/// One crate: a cargo target of a workspace member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphCrate {
    /// [`crate_root`] of the three fields below.
    pub root: Vec<u8>,
    pub package: Vec<u8>,
    pub kind: TargetKind,
    /// The target's name as cargo names it.
    pub target: Vec<u8>,
    /// The unit of the crate's root file.
    pub root_unit: u32,
}

/// One symbol at one place in one crate's module tree. A file reached from
/// two module declarations, or from two crates, gives each of its symbols
/// twice, with two identities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphSymbol {
    /// SHA-256 of `symbol_id_preimage(root, qpath, kind)`.
    pub id: Digest32,
    pub kind: SymbolKind,
    /// Index into [`CodeGraph::crates`].
    pub krate: u32,
    /// The qualified path inside the crate; empty for the crate's root
    /// module.
    pub qpath: Vec<u8>,
    /// The unit that defines it; a crate's root module is defined by its
    /// root file, with the whole file as its span.
    pub unit: u32,
    pub span: Span,
    /// The 1-based line of the span's start.
    pub line: u32,
    /// The containing symbol (a module for a file's top-level items).
    pub parent: Option<u32>,
}

/// What a link says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LinkKind {
    /// A module to an item whose definition sits directly in it.
    Defines,
    /// A non-module item to an item inside it (an enum to a variant, an
    /// impl or trait to an associated item, a function to an item in its
    /// body).
    Contains,
    /// A `use` or `extern crate` leaf to what it names.
    Imports,
    /// A type, pattern or value path to what it names, and an impl to its
    /// self type.
    RefersTo,
    /// A value path that names a function (named in an expression; not
    /// necessarily called, nothing here knows), and a method call by name.
    Calls,
    /// A `match` (or `matches!`) to the enum one of its arm patterns names;
    /// the flag says whether an arm catches all.
    MatchesOn,
    /// An impl to its trait.
    Implements,
    /// Two definitions with one identity (`cfg` twins, or two `impl`
    /// blocks of one type in one module, which share the name `<impl T>`).
    SameSymbol,
    /// A C-family `#include` line to the file it may read. Never proven.
    Includes,
    /// A Rust `extern "C"` item to the C-family declaration of the same
    /// name. Proven by name alone: not signature compatibility.
    Abi,
}

const LINK_KINDS: [LinkKind; 10] = [
    LinkKind::Defines,
    LinkKind::Contains,
    LinkKind::Imports,
    LinkKind::RefersTo,
    LinkKind::Calls,
    LinkKind::MatchesOn,
    LinkKind::Implements,
    LinkKind::SameSymbol,
    LinkKind::Includes,
    LinkKind::Abi,
];

impl LinkKind {
    pub fn tag(self) -> u8 {
        match self {
            LinkKind::Defines => 0x01,
            LinkKind::Contains => 0x02,
            LinkKind::Imports => 0x03,
            LinkKind::RefersTo => 0x04,
            LinkKind::Calls => 0x05,
            LinkKind::MatchesOn => 0x06,
            LinkKind::Implements => 0x07,
            LinkKind::SameSymbol => 0x08,
            LinkKind::Includes => 0x09,
            LinkKind::Abi => 0x0a,
        }
    }

    pub fn from_tag(tag: u8) -> Option<LinkKind> {
        LINK_KINDS.iter().copied().find(|k| k.tag() == tag)
    }

    pub fn all() -> [LinkKind; 10] {
        LINK_KINDS
    }

    pub fn name(self) -> &'static str {
        match self {
            LinkKind::Defines => "defines",
            LinkKind::Contains => "contains",
            LinkKind::Imports => "imports",
            LinkKind::RefersTo => "refers_to",
            LinkKind::Calls => "calls",
            LinkKind::MatchesOn => "matches_on",
            LinkKind::Implements => "implements",
            LinkKind::SameSymbol => "same_symbol",
            LinkKind::Includes => "includes",
            LinkKind::Abi => "abi",
        }
    }
}

/// Where a link was read: a unit, a byte span of it and the span's line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Site {
    /// Index into [`CodeGraph::units`].
    pub unit: u32,
    pub span: Span,
    pub line: u32,
}

/// One `use` declaration a proven link went through.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Hop {
    /// Index into [`CodeGraph::units`].
    pub unit: u32,
    pub span: Span,
}

/// A link resolved to exactly one symbol (D4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvenLink {
    pub kind: LinkKind,
    /// Only for [`LinkKind::MatchesOn`]; false for every other kind.
    pub catch_all: bool,
    /// Index into [`CodeGraph::symbols`]: the innermost symbol holding the
    /// site, or the module of a file's top level.
    pub from: u32,
    /// Index into [`CodeGraph::symbols`].
    pub to: u32,
    pub site: Site,
    /// The `use` declarations the resolution went through, in order.
    pub via: Vec<Hop>,
}

/// Why a path did not resolve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Reason {
    /// A single name found in no scope and no prelude: most often a local
    /// binding or a generic parameter, which the unit facts do not record.
    NoSuchName,
    /// A later segment is not a member of the module or enum before it.
    NoSuchMember,
    /// An associated item of a workspace type found in no impl of it and
    /// no trait it implements (a derive, a blanket impl, a macro).
    AssocNotFound,
    /// The path goes through a type alias; aliases are not followed.
    ThroughTypeAlias,
    /// A chain of `use` declarations deeper than [`REEXPORT_DEPTH`].
    ReexportDepth,
    /// A `use` declaration that leads back to itself. Kept in the
    /// encoding; `om-code`'s link step skips a declaration while it is being
    /// resolved instead, so a cycle there ends unresolved with the reason of
    /// the lookup that found nothing.
    ImportCycle,
    /// `Self` outside an impl, trait or type, or an impl whose self type is
    /// not a path that resolves to one symbol.
    SelfNotResolved,
    /// `super` above a crate's root module.
    SuperAboveRoot,
    /// `<T>::name` (a qualified self type with no trait).
    QualifiedSelf,
    /// A path that goes through a value (a function, a constant, a
    /// variant).
    ThroughValue,
    /// A single name found nowhere while an external glob import is in
    /// scope: it may come from that glob.
    ExternalGlobInScope,
    /// A path into a module whose file was not found.
    ModuleWithoutFile,
    /// A name found nowhere in a module that holds an item-level macro
    /// call: the macro may define it (the facts do not expand macros).
    MacroInScope,
    /// A Rust `extern "C"` name that no tracked C-family file declares and
    /// no floored one writes.
    AbiNoDeclaration,
    /// A Rust `extern "C"` name written only in C-family files kept at file
    /// level: the declaration may be there, nothing proves it.
    AbiOnlyInFloored,
    /// A Rust `extern "C"` item whose linked name is not a literal the
    /// parser can read.
    AbiNameUnreadable,
    /// A quoted `#include` that names no tracked file.
    IncludeNoFile,
    /// An `#include` whose operand is a macro, not a path.
    IncludeComputed,
    /// A Rust `extern "C"` name with no parsed declaration, in a graph
    /// whose manifest lists C-family paths that were not read (left out by
    /// `--rust-only`, or a build without the C-family parser): the
    /// declaration may be in one of them.
    AbiCFamilyNotRead,
}

const REASONS: [Reason; 19] = [
    Reason::NoSuchName,
    Reason::NoSuchMember,
    Reason::AssocNotFound,
    Reason::ThroughTypeAlias,
    Reason::ReexportDepth,
    Reason::ImportCycle,
    Reason::SelfNotResolved,
    Reason::SuperAboveRoot,
    Reason::QualifiedSelf,
    Reason::ThroughValue,
    Reason::ExternalGlobInScope,
    Reason::ModuleWithoutFile,
    Reason::MacroInScope,
    Reason::AbiNoDeclaration,
    Reason::AbiOnlyInFloored,
    Reason::AbiNameUnreadable,
    Reason::IncludeNoFile,
    Reason::IncludeComputed,
    Reason::AbiCFamilyNotRead,
];

impl Reason {
    pub fn tag(self) -> u8 {
        match self {
            Reason::NoSuchName => 0x01,
            Reason::NoSuchMember => 0x02,
            Reason::AssocNotFound => 0x03,
            Reason::ThroughTypeAlias => 0x04,
            Reason::ReexportDepth => 0x05,
            Reason::ImportCycle => 0x06,
            Reason::SelfNotResolved => 0x07,
            Reason::SuperAboveRoot => 0x08,
            Reason::QualifiedSelf => 0x09,
            Reason::ThroughValue => 0x0a,
            Reason::ExternalGlobInScope => 0x0b,
            Reason::ModuleWithoutFile => 0x0c,
            Reason::MacroInScope => 0x0d,
            Reason::AbiNoDeclaration => 0x0e,
            Reason::AbiOnlyInFloored => 0x0f,
            Reason::AbiNameUnreadable => 0x10,
            Reason::IncludeNoFile => 0x11,
            Reason::IncludeComputed => 0x12,
            Reason::AbiCFamilyNotRead => 0x13,
        }
    }

    pub fn from_tag(tag: u8) -> Option<Reason> {
        REASONS.iter().copied().find(|r| r.tag() == tag)
    }

    pub fn all() -> [Reason; 19] {
        REASONS
    }

    pub fn name(self) -> &'static str {
        match self {
            Reason::NoSuchName => "no_such_name",
            Reason::NoSuchMember => "no_such_member",
            Reason::AssocNotFound => "assoc_not_found",
            Reason::ThroughTypeAlias => "through_type_alias",
            Reason::ReexportDepth => "reexport_depth",
            Reason::ImportCycle => "import_cycle",
            Reason::SelfNotResolved => "self_not_resolved",
            Reason::SuperAboveRoot => "super_above_root",
            Reason::QualifiedSelf => "qualified_self",
            Reason::ThroughValue => "through_value",
            Reason::ExternalGlobInScope => "external_glob_in_scope",
            Reason::ModuleWithoutFile => "module_without_file",
            Reason::MacroInScope => "macro_in_scope",
            Reason::AbiNoDeclaration => "abi_no_declaration",
            Reason::AbiOnlyInFloored => "abi_only_in_floored",
            Reason::AbiNameUnreadable => "abi_name_unreadable",
            Reason::IncludeNoFile => "include_no_file",
            Reason::IncludeComputed => "include_computed",
            Reason::AbiCFamilyNotRead => "abi_c_family_not_read",
        }
    }
}

/// The standing of a link that is not proven.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Standing {
    /// Two or more workspace symbols, all listed (indices into
    /// [`CodeGraph::symbols`], ascending). Never walked as one.
    Ambiguous { candidates: Vec<u32> },
    /// A method call: a name with no receiver type, so never proven. The
    /// number of workspace functions with that name.
    ByName { candidates: u32 },
    /// The path leaves the tracked workspace.
    External,
    /// A hole, and why.
    Unresolved { reason: Reason },
    /// One or more candidates (ascending) that fit what was written, and
    /// no rule that proves any of them: an `#include` with one file its
    /// written path could name, or an ABI name with one declaration group
    /// that is not proven (another C-family file could add to it, or it has
    /// more than [`MAX_HOPS`] other declarations).
    Unproven { candidates: Vec<u32> },
}

impl Standing {
    fn tag(&self) -> u8 {
        match self {
            Standing::Ambiguous { .. } => 0x01,
            Standing::ByName { .. } => 0x02,
            Standing::External => 0x03,
            Standing::Unresolved { .. } => 0x04,
            Standing::Unproven { .. } => 0x05,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Standing::Ambiguous { .. } => "ambiguous",
            Standing::ByName { .. } => "by_name",
            Standing::External => "external",
            Standing::Unresolved { .. } => "unresolved",
            Standing::Unproven { .. } => "unproven",
        }
    }
}

/// A link that is not proven: the path as written and its standing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimedLink {
    pub kind: LinkKind,
    pub catch_all: bool,
    pub from: u32,
    pub site: Site,
    pub path: CodePath,
    pub standing: Standing,
}

/// What a file-level hole is (D7: the file is handled at file level).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HoleKind {
    /// The parser refused the file: anything may be in it.
    RefusedFile,
    /// A macro call nobody looked into (or a `macro_rules!` body); the
    /// names its claimed references write.
    MacroCall,
    /// A `mod m;` whose file is missing from the manifest, or found twice
    /// (`m.rs` and `m/mod.rs`).
    ModuleFile,
    /// A `#[path]` attribute this build does not follow.
    PathAttribute,
    /// A file no module declaration reaches; the names it writes.
    UnplacedFile,
    /// A C-family file kept at file level; the identifiers it writes. It
    /// matches a query by those names only.
    FlooredFile,
}

const HOLE_KINDS: [HoleKind; 6] = [
    HoleKind::RefusedFile,
    HoleKind::MacroCall,
    HoleKind::ModuleFile,
    HoleKind::PathAttribute,
    HoleKind::UnplacedFile,
    HoleKind::FlooredFile,
];

impl HoleKind {
    pub fn tag(self) -> u8 {
        match self {
            HoleKind::RefusedFile => 0x01,
            HoleKind::MacroCall => 0x02,
            HoleKind::ModuleFile => 0x03,
            HoleKind::PathAttribute => 0x04,
            HoleKind::UnplacedFile => 0x05,
            HoleKind::FlooredFile => 0x06,
        }
    }

    pub fn from_tag(tag: u8) -> Option<HoleKind> {
        HOLE_KINDS.iter().copied().find(|k| k.tag() == tag)
    }

    pub fn name(self) -> &'static str {
        match self {
            HoleKind::RefusedFile => "refused_file",
            HoleKind::MacroCall => "macro_call",
            HoleKind::ModuleFile => "module_file",
            HoleKind::PathAttribute => "path_attribute",
            HoleKind::UnplacedFile => "unplaced_file",
            HoleKind::FlooredFile => "floored_file",
        }
    }
}

/// A place the graph does not see into, at file level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileHole {
    /// Index into [`CodeGraph::units`].
    pub unit: u32,
    pub line: u32,
    pub kind: HoleKind,
    /// What was not understood, in words.
    pub detail: Vec<u8>,
    /// The identifiers written inside the hole (ascending, distinct): a
    /// seam query widens to this file when one of them is a name it asks
    /// about. Empty for a refused file, which matches every query.
    pub names: Vec<Vec<u8>>,
}

/// The linked graph of one manifest.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct CodeGraph {
    pub units: Vec<GraphUnit>,
    pub crates: Vec<GraphCrate>,
    pub symbols: Vec<GraphSymbol>,
    pub proven: Vec<ProvenLink>,
    pub claimed: Vec<ClaimedLink>,
    pub holes: Vec<FileHole>,
}

/// The bytes whose SHA-256 is the graph digest.
pub fn graph_digest_preimage(encoding: &[u8]) -> Vec<u8> {
    let mut pre = Vec::with_capacity(GRAPH_DIGEST_DOMAIN.len() + 1 + encoding.len());
    pre.extend_from_slice(GRAPH_DIGEST_DOMAIN);
    pre.push(0);
    pre.extend_from_slice(encoding);
    pre
}

// ------------------------------------------------------------------- writing

fn put_site(out: &mut Vec<u8>, s: &Site) {
    out.extend_from_slice(&s.unit.to_le_bytes());
    put_span(out, &s.span);
    out.extend_from_slice(&s.line.to_le_bytes());
}

fn put_kind(out: &mut Vec<u8>, kind: LinkKind, catch_all: bool) {
    out.push(kind.tag());
    if kind == LinkKind::MatchesOn {
        out.push(u8::from(catch_all));
    }
}

/// The encoding of one proven link: its production, and its sort key.
pub fn proven_bytes(l: &ProvenLink) -> Vec<u8> {
    let mut out = Vec::new();
    put_kind(&mut out, l.kind, l.catch_all);
    out.extend_from_slice(&l.from.to_le_bytes());
    out.extend_from_slice(&l.to.to_le_bytes());
    put_site(&mut out, &l.site);
    put_u32(&mut out, l.via.len());
    for h in &l.via {
        out.extend_from_slice(&h.unit.to_le_bytes());
        put_span(&mut out, &h.span);
    }
    out
}

/// The encoding of one claimed link: its production, and its sort key.
pub fn claimed_bytes(l: &ClaimedLink) -> Vec<u8> {
    let mut out = Vec::new();
    put_kind(&mut out, l.kind, l.catch_all);
    out.extend_from_slice(&l.from.to_le_bytes());
    put_site(&mut out, &l.site);
    put_path(&mut out, &l.path);
    out.push(l.standing.tag());
    match &l.standing {
        Standing::Ambiguous { candidates } | Standing::Unproven { candidates } => {
            put_u32(&mut out, candidates.len());
            for c in candidates {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        Standing::ByName { candidates } => out.extend_from_slice(&candidates.to_le_bytes()),
        Standing::External => {}
        Standing::Unresolved { reason } => out.push(reason.tag()),
    }
    out
}

/// The encoding of one file hole: its production, and its sort key.
pub fn hole_bytes(h: &FileHole) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&h.unit.to_le_bytes());
    out.extend_from_slice(&h.line.to_le_bytes());
    out.push(h.kind.tag());
    put_bytes(&mut out, &h.detail);
    put_u32(&mut out, h.names.len());
    for n in &h.names {
        put_bytes(&mut out, n);
    }
    out
}

/// The canonical order of symbols: `(id, unit, span start, span end)`.
pub fn symbol_cmp(a: &GraphSymbol, b: &GraphSymbol) -> Ordering {
    (a.id.0, a.unit, a.span.start, a.span.end).cmp(&(b.id.0, b.unit, b.span.start, b.span.end))
}

impl CodeGraph {
    /// Checks every rule of the module documentation.
    pub fn check(&self) -> Result<(), OmError> {
        check_graph(self).map_err(|e| refuse("code_link", &e.what, e.detail))
    }

    /// The canonical encoding. Refuses a graph that breaks a rule.
    pub fn encode(&self) -> Result<Vec<u8>, OmError> {
        self.check()?;
        let mut out = Vec::new();
        out.extend_from_slice(GRAPH_MAGIC);
        out.extend_from_slice(&GRAPH_VERSION.to_le_bytes());
        put_u32(&mut out, self.units.len());
        for u in &self.units {
            put_bytes(&mut out, &u.path);
            out.extend_from_slice(&u.file_key.0);
            out.extend_from_slice(&u.facts.0);
            out.extend_from_slice(&u.byte_len.to_le_bytes());
            out.push(u.language.tag());
            out.push(u.standing.tag());
        }
        put_u32(&mut out, self.crates.len());
        for c in &self.crates {
            put_bytes(&mut out, &c.root);
            put_bytes(&mut out, &c.package);
            out.push(c.kind.tag());
            put_bytes(&mut out, &c.target);
            out.extend_from_slice(&c.root_unit.to_le_bytes());
        }
        put_u32(&mut out, self.symbols.len());
        for s in &self.symbols {
            out.extend_from_slice(&s.id.0);
            out.push(s.kind.tag());
            out.extend_from_slice(&s.krate.to_le_bytes());
            put_bytes(&mut out, &s.qpath);
            out.extend_from_slice(&s.unit.to_le_bytes());
            put_span(&mut out, &s.span);
            out.extend_from_slice(&s.line.to_le_bytes());
            match s.parent {
                None => out.push(0x01),
                Some(p) => {
                    out.push(0x02);
                    out.extend_from_slice(&p.to_le_bytes());
                }
            }
        }
        put_u32(&mut out, self.proven.len());
        for l in &self.proven {
            out.extend_from_slice(&proven_bytes(l));
        }
        put_u32(&mut out, self.claimed.len());
        for l in &self.claimed {
            out.extend_from_slice(&claimed_bytes(l));
        }
        put_u32(&mut out, self.holes.len());
        for h in &self.holes {
            out.extend_from_slice(&hole_bytes(h));
        }
        Ok(out)
    }

    /// The strict decoder: the rules of [`CodeGraph::encode`], and refusals
    /// of truncation, trailing bytes, unknown and reserved tags.
    pub fn decode(bytes: &[u8]) -> Result<CodeGraph, OmError> {
        let mut r = Reader::for_site(bytes, 0, SITE);
        r.header(GRAPH_MAGIC, GRAPH_VERSION, "code graph")?;
        let units = read_units(&mut r)?;
        let crates = read_crates(&mut r)?;
        let symbols = read_symbols(&mut r)?;
        let proven = read_proven_links(&mut r)?;
        let claimed = read_claimed_links(&mut r)?;
        let holes = read_holes(&mut r)?;
        r.finish("code graph")?;
        let g = CodeGraph {
            units,
            crates,
            symbols,
            proven,
            claimed,
            holes,
        };
        check_graph(&g).map_err(|e| refuse(SITE, &e.what, e.detail))?;
        Ok(g)
    }
}

// ------------------------------------------------------------------- reading

fn read_unit(r: &mut Reader<'_>) -> Result<GraphUnit, OmError> {
    let path = text(r, "unit path", 1, MAX_NAME_BYTES)?;
    let file_key = r.digest("file key")?;
    let facts = r.digest("facts digest")?;
    let byte_len = r.u64("byte length")?;
    let at = r.at();
    let tag = r.u8("unit language")?;
    let language =
        Language::from_tag(tag).ok_or_else(|| r.unknown_tag("unit language", at, tag))?;
    let at = r.at();
    let standing = match r.u8("unit standing")? {
        0x01 => UnitStanding::Placed,
        0x02 => UnitStanding::Unplaced,
        0x03 => UnitStanding::Refused,
        0x04 => UnitStanding::Floored,
        t => return Err(r.unknown_tag("unit standing", at, t)),
    };
    Ok(GraphUnit {
        path,
        file_key,
        facts,
        byte_len,
        language,
        standing,
    })
}

fn read_units(r: &mut Reader<'_>) -> Result<Vec<GraphUnit>, OmError> {
    let n = count(r, "units")?;
    let mut units = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        units.push(read_unit(r)?);
    }
    Ok(units)
}

fn read_crate(r: &mut Reader<'_>) -> Result<GraphCrate, OmError> {
    let root = text(r, "crate root", 1, MAX_NAME_BYTES)?;
    let package = text(r, "package", 1, MAX_NAME_BYTES)?;
    let at = r.at();
    let tag = r.u8("target kind")?;
    let kind = TargetKind::from_tag(tag).ok_or_else(|| r.unknown_tag("target kind", at, tag))?;
    let target = text(r, "target name", 1, MAX_NAME_BYTES)?;
    let root_unit = r.u32("root unit")?;
    Ok(GraphCrate {
        root,
        package,
        kind,
        target,
        root_unit,
    })
}

fn read_crates(r: &mut Reader<'_>) -> Result<Vec<GraphCrate>, OmError> {
    let n = count(r, "crates")?;
    let mut crates = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        crates.push(read_crate(r)?);
    }
    Ok(crates)
}

fn read_symbol(r: &mut Reader<'_>) -> Result<GraphSymbol, OmError> {
    let id = r.digest("symbol id")?;
    let at = r.at();
    let tag = r.u8("symbol kind")?;
    let kind = SymbolKind::from_tag(tag).ok_or_else(|| r.unknown_tag("symbol kind", at, tag))?;
    let krate = r.u32("symbol crate")?;
    let qpath = text(r, "qualified path", 0, MAX_QPATH_BYTES)?;
    let unit = r.u32("symbol unit")?;
    let span = read_span(r)?;
    let line = r.u32("symbol line")?;
    let parent = read_opt(r, "symbol parent")?;
    Ok(GraphSymbol {
        id,
        kind,
        krate,
        qpath,
        unit,
        span,
        line,
        parent,
    })
}

fn read_symbols(r: &mut Reader<'_>) -> Result<Vec<GraphSymbol>, OmError> {
    let n = count(r, "symbols")?;
    let mut symbols = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        symbols.push(read_symbol(r)?);
    }
    Ok(symbols)
}

fn read_proven_link(r: &mut Reader<'_>) -> Result<ProvenLink, OmError> {
    let (kind, catch_all) = read_kind(r)?;
    let from = r.u32("link source")?;
    let to = r.u32("link target")?;
    let site = read_site(r)?;
    let at = r.at();
    let h = r.u32("hops")? as usize;
    if h > MAX_HOPS {
        return Err(r.refuse_at(
            at,
            "more hops than the limit",
            format!("count={h}, max={MAX_HOPS}"),
        ));
    }
    let mut via = Vec::with_capacity(h);
    for _ in 0..h {
        let unit = r.u32("hop unit")?;
        let span = read_span(r)?;
        via.push(Hop { unit, span });
    }
    Ok(ProvenLink {
        kind,
        catch_all,
        from,
        to,
        site,
        via,
    })
}

fn read_proven_links(r: &mut Reader<'_>) -> Result<Vec<ProvenLink>, OmError> {
    let n = count(r, "proven links")?;
    let mut proven = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        proven.push(read_proven_link(r)?);
    }
    Ok(proven)
}

fn read_claimed_link(r: &mut Reader<'_>) -> Result<ClaimedLink, OmError> {
    let (kind, catch_all) = read_kind(r)?;
    let from = r.u32("link source")?;
    let site = read_site(r)?;
    let path = read_path(r)?;
    let at = r.at();
    let standing = match r.u8("claim")? {
        0x01 => {
            let c = count(r, "candidates")?;
            let mut candidates = Vec::with_capacity(c.min(4096));
            for _ in 0..c {
                candidates.push(r.u32("candidate")?);
            }
            Standing::Ambiguous { candidates }
        }
        0x02 => Standing::ByName {
            candidates: r.u32("by-name candidates")?,
        },
        0x03 => Standing::External,
        0x04 => {
            let at = r.at();
            let tag = r.u8("reason")?;
            let reason = Reason::from_tag(tag).ok_or_else(|| r.unknown_tag("reason", at, tag))?;
            Standing::Unresolved { reason }
        }
        0x05 => {
            let c = count(r, "candidates")?;
            let mut candidates = Vec::with_capacity(c.min(4096));
            for _ in 0..c {
                candidates.push(r.u32("candidate")?);
            }
            Standing::Unproven { candidates }
        }
        t => return Err(r.unknown_tag("claim", at, t)),
    };
    Ok(ClaimedLink {
        kind,
        catch_all,
        from,
        site,
        path,
        standing,
    })
}

fn read_claimed_links(r: &mut Reader<'_>) -> Result<Vec<ClaimedLink>, OmError> {
    let n = count(r, "claimed links")?;
    let mut claimed = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        claimed.push(read_claimed_link(r)?);
    }
    Ok(claimed)
}

fn read_hole(r: &mut Reader<'_>) -> Result<FileHole, OmError> {
    let unit = r.u32("hole unit")?;
    let line = r.u32("hole line")?;
    let at = r.at();
    let tag = r.u8("hole kind")?;
    let kind = HoleKind::from_tag(tag).ok_or_else(|| r.unknown_tag("hole kind", at, tag))?;
    let detail = text(r, "hole detail", 1, MAX_NAME_BYTES)?;
    let c = count(r, "hole names")?;
    let mut names = Vec::with_capacity(c.min(4096));
    for _ in 0..c {
        names.push(text(r, "hole name", 1, 256)?);
    }
    Ok(FileHole {
        unit,
        line,
        kind,
        detail,
        names,
    })
}

fn read_holes(r: &mut Reader<'_>) -> Result<Vec<FileHole>, OmError> {
    let n = count(r, "holes")?;
    let mut holes = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        holes.push(read_hole(r)?);
    }
    Ok(holes)
}

fn count(r: &mut Reader<'_>, field: &str) -> Result<usize, OmError> {
    let at = r.at();
    let n = r.u32(field)? as usize;
    if n > MAX_GRAPH_ELEMENTS {
        return Err(r.refuse_at(
            at,
            &format!("more {field} than the limit"),
            format!("count={n}, max={MAX_GRAPH_ELEMENTS}"),
        ));
    }
    Ok(n)
}

fn text(r: &mut Reader<'_>, field: &str, min: usize, max: usize) -> Result<Vec<u8>, OmError> {
    crate::code_graph::text(r, field, min, max)
}

fn read_kind(r: &mut Reader<'_>) -> Result<(LinkKind, bool), OmError> {
    let at = r.at();
    let tag = r.u8("link kind")?;
    let kind = LinkKind::from_tag(tag).ok_or_else(|| r.unknown_tag("link kind", at, tag))?;
    let catch_all = if kind == LinkKind::MatchesOn {
        read_bool(r, "catch-all")?
    } else {
        false
    };
    Ok((kind, catch_all))
}

fn read_site(r: &mut Reader<'_>) -> Result<Site, OmError> {
    let unit = r.u32("site unit")?;
    let span = read_span(r)?;
    let line = r.u32("site line")?;
    Ok(Site { unit, span, line })
}

// ------------------------------------------------------------------ the rules

fn check_unit_span(g: &CodeGraph, unit: u32, span: &Span, what: &str) -> Result<(), Broken> {
    let u = g.units.get(unit as usize).ok_or_else(|| {
        broken(
            "a unit index is out of range",
            format!("{what}, unit={unit}, units={}", g.units.len()),
        )
    })?;
    if span.start > span.end || u64::from(span.end) > u.byte_len {
        return Err(broken(
            "a span lies outside its unit",
            format!(
                "{what}, unit={unit}, start={}, end={}, byte_len={}",
                span.start, span.end, u.byte_len
            ),
        ));
    }
    Ok(())
}

fn check_site(g: &CodeGraph, s: &Site, what: &str) -> Result<(), Broken> {
    check_unit_span(g, s.unit, &s.span, what)?;
    if s.line == 0 {
        return Err(broken("a site names line 0", what.to_string()));
    }
    Ok(())
}

fn check_symbol_index(g: &CodeGraph, i: u32, what: &str) -> Result<(), Broken> {
    if (i as usize) < g.symbols.len() {
        Ok(())
    } else {
        Err(broken(
            "a symbol index is out of range",
            format!("{what}, index={i}, symbols={}", g.symbols.len()),
        ))
    }
}

fn check_strict<T>(list: &[T], key: impl Fn(&T) -> Vec<u8>, what: &str) -> Result<(), Broken> {
    let mut prev: Option<Vec<u8>> = None;
    for (i, x) in list.iter().enumerate() {
        let k = key(x);
        if let Some(p) = &prev {
            if *p >= k {
                return Err(broken(
                    &format!("{what} are not strictly ascending"),
                    format!("index={i}"),
                ));
            }
        }
        prev = Some(k);
    }
    Ok(())
}

fn check_graph_counts(g: &CodeGraph) -> Result<(), Broken> {
    for (what, n) in [
        ("units", g.units.len()),
        ("crates", g.crates.len()),
        ("symbols", g.symbols.len()),
        ("proven links", g.proven.len()),
        ("claimed links", g.claimed.len()),
        ("holes", g.holes.len()),
    ] {
        if n > MAX_GRAPH_ELEMENTS {
            return Err(broken(
                "more elements than the limit",
                format!("list={what}, count={n}"),
            ));
        }
    }
    Ok(())
}

fn check_units(g: &CodeGraph) -> Result<(), Broken> {
    for (i, u) in g.units.iter().enumerate() {
        if !utf8_within(&u.path, 1, MAX_NAME_BYTES) {
            return Err(broken(
                "a unit path is empty, too long or not UTF-8",
                format!("unit={i}"),
            ));
        }
        if u.standing == UnitStanding::Floored && u.language != Language::CFamily {
            return Err(broken(
                "a floored unit is not a C-family unit",
                format!("unit={i}"),
            ));
        }
        if i > 0 && g.units[i - 1].path >= u.path {
            return Err(broken(
                "units are not strictly ascending by path",
                format!("unit={i}"),
            ));
        }
    }
    Ok(())
}

fn check_crates(g: &CodeGraph) -> Result<(), Broken> {
    for (i, c) in g.crates.iter().enumerate() {
        for (field, v) in [
            ("root", &c.root),
            ("package", &c.package),
            ("target", &c.target),
        ] {
            if !utf8_within(v, 1, MAX_NAME_BYTES) {
                return Err(broken(
                    "a crate name is empty, too long or not UTF-8",
                    format!("crate={i}, field={field}"),
                ));
            }
        }
        if c.root != crate_root(&c.package, c.kind, &c.target) {
            return Err(broken(
                "a crate root is not its package, kind and target",
                format!("crate={i}"),
            ));
        }
        if c.root_unit as usize >= g.units.len() {
            return Err(broken(
                "a crate's root unit is out of range",
                format!("crate={i}, root_unit={}", c.root_unit),
            ));
        }
        if i > 0 && g.crates[i - 1].root >= c.root {
            return Err(broken(
                "crates are not strictly ascending by root",
                format!("crate={i}"),
            ));
        }
    }
    Ok(())
}

fn check_symbols(g: &CodeGraph) -> Result<(), Broken> {
    for (i, s) in g.symbols.iter().enumerate() {
        if s.krate as usize >= g.crates.len() {
            return Err(broken(
                "a symbol's crate is out of range",
                format!("symbol={i}, crate={}", s.krate),
            ));
        }
        if !utf8_within(&s.qpath, 0, MAX_QPATH_BYTES) {
            return Err(broken(
                "a qualified path is too long or not UTF-8",
                format!("symbol={i}"),
            ));
        }
        check_unit_span(g, s.unit, &s.span, &format!("symbol={i}"))?;
        if s.line == 0 {
            return Err(broken("a symbol names line 0", format!("symbol={i}")));
        }
        match s.parent {
            None => {
                if s.kind != SymbolKind::Module || !s.qpath.is_empty() {
                    return Err(broken(
                        "a symbol with no parent is not a crate's root module",
                        format!("symbol={i}"),
                    ));
                }
            }
            Some(p) => {
                check_symbol_index(g, p, &format!("parent of symbol={i}"))?;
                if p as usize == i || s.qpath.is_empty() {
                    return Err(broken(
                        "a symbol is its own parent, or a child has an empty path",
                        format!("symbol={i}"),
                    ));
                }
            }
        }
        if i > 0 && symbol_cmp(&g.symbols[i - 1], s) != Ordering::Less {
            return Err(broken(
                "symbols are not strictly ascending by (id, unit, span)",
                format!("symbol={i}"),
            ));
        }
    }
    Ok(())
}

fn check_parent_chains(g: &CodeGraph) -> Result<(), Broken> {
    #[derive(Clone, Copy, PartialEq)]
    enum Mark {
        Unwalked,
        OnThisWalk,
        Ends,
    }
    // Parent chains end. Each symbol is walked once: a walk is cut at one
    // already known to end, and one that meets itself is a cycle.
    let mut marks = vec![Mark::Unwalked; g.symbols.len()];
    let mut walk = Vec::new();
    for i in 0..g.symbols.len() {
        let mut at = Some(i);
        while let Some(s) = at.filter(|&s| marks[s] != Mark::Ends) {
            if marks[s] == Mark::OnThisWalk {
                return Err(broken("a parent chain has a cycle", format!("symbol={i}")));
            }
            marks[s] = Mark::OnThisWalk;
            walk.push(s);
            at = g.symbols[s].parent.map(|p| p as usize);
        }
        for s in walk.drain(..) {
            marks[s] = Mark::Ends;
        }
    }
    Ok(())
}

fn check_proven_links(g: &CodeGraph) -> Result<(), Broken> {
    for (i, l) in g.proven.iter().enumerate() {
        let what = format!("proven={i}");
        check_symbol_index(g, l.from, &what)?;
        check_symbol_index(g, l.to, &what)?;
        check_site(g, &l.site, &what)?;
        if l.catch_all && l.kind != LinkKind::MatchesOn {
            return Err(broken(
                "a catch-all flag on a link that is not matches_on",
                what,
            ));
        }
        if l.kind == LinkKind::Includes {
            return Err(broken("an includes link is proven", what));
        }
        if l.kind == LinkKind::Abi {
            let lang = |sym: u32| {
                g.units
                    .get(g.symbols[sym as usize].unit as usize)
                    .map(|u| u.language)
            };
            if lang(l.from) != Some(Language::Rust) || lang(l.to) != Some(Language::CFamily) {
                return Err(broken(
                    "a proven abi link is not from a Rust symbol to a C-family symbol",
                    what,
                ));
            }
        }
        if l.via.len() > MAX_HOPS {
            return Err(broken("more hops than the limit", what));
        }
        for h in &l.via {
            check_unit_span(g, h.unit, &h.span, &what)?;
            if l.kind == LinkKind::Abi {
                // A hop of an ABI link is another declaration of the same
                // C-family function: that function symbol's unit and span, not
                // `to`'s.
                let other = g.symbols.iter().enumerate().any(|(i, s)| {
                    i != l.to as usize
                        && s.unit == h.unit
                        && s.span == h.span
                        && matches!(s.kind, SymbolKind::Function | SymbolKind::ExternFn)
                        && g.units[s.unit as usize].language == Language::CFamily
                });
                if !other {
                    return Err(broken(
                        "a hop of a proven abi link is not another C-family symbol",
                        what,
                    ));
                }
            }
        }
    }
    check_strict(&g.proven, proven_bytes, "proven links")?;
    Ok(())
}

fn check_claimed_links(g: &CodeGraph) -> Result<(), Broken> {
    for (i, l) in g.claimed.iter().enumerate() {
        let what = format!("claimed={i}");
        check_symbol_index(g, l.from, &what)?;
        check_site(g, &l.site, &what)?;
        if l.catch_all && l.kind != LinkKind::MatchesOn {
            return Err(broken(
                "a catch-all flag on a link that is not matches_on",
                what,
            ));
        }
        check_path(&l.path, true, "claimed", i)?;
        let listed = match &l.standing {
            Standing::Ambiguous { candidates } => {
                if candidates.len() < 2 {
                    return Err(broken(
                        "an ambiguous link lists fewer than two candidates",
                        what,
                    ));
                }
                Some(candidates)
            }
            Standing::Unproven { candidates } => {
                if candidates.is_empty() {
                    return Err(broken("an unproven link lists no candidate", what));
                }
                Some(candidates)
            }
            _ => None,
        };
        if let Some(candidates) = listed {
            for (k, c) in candidates.iter().enumerate() {
                check_symbol_index(g, *c, &what)?;
                if k > 0 && candidates[k - 1] >= *c {
                    return Err(broken("candidates are not strictly ascending", what));
                }
            }
        }
    }
    check_strict(&g.claimed, claimed_bytes, "claimed links")?;
    Ok(())
}

fn check_holes(g: &CodeGraph) -> Result<(), Broken> {
    for (i, h) in g.holes.iter().enumerate() {
        let what = format!("hole={i}");
        if h.unit as usize >= g.units.len() {
            return Err(broken("a unit index is out of range", what));
        }
        if h.line == 0 {
            return Err(broken("a hole names line 0", what));
        }
        if !utf8_within(&h.detail, 1, MAX_NAME_BYTES) {
            return Err(broken(
                "a hole detail is empty, too long or not UTF-8",
                what,
            ));
        }
        for (k, n) in h.names.iter().enumerate() {
            if !utf8_within(n, 1, 256) {
                return Err(broken("a hole name is empty, too long or not UTF-8", what));
            }
            if k > 0 && h.names[k - 1] >= *n {
                return Err(broken("hole names are not strictly ascending", what));
            }
        }
    }
    check_strict(&g.holes, hole_bytes, "holes")?;
    Ok(())
}

fn check_graph(g: &CodeGraph) -> Result<(), Broken> {
    check_graph_counts(g)?;
    check_units(g)?;
    check_crates(g)?;
    check_symbols(g)?;
    check_parent_chains(g)?;
    check_proven_links(g)?;
    check_claimed_links(g)?;
    check_holes(g)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(b: u8) -> Digest32 {
        Digest32([b; 32])
    }

    fn sp(start: u32, end: u32) -> Span {
        Span { start, end }
    }

    /// Two units, one crate, three symbols (root module, an enum, its
    /// variant) and one link of each standing.
    pub(crate) fn sample() -> CodeGraph {
        let unit = |p: &str| GraphUnit {
            path: p.as_bytes().to_vec(),
            file_key: d(1),
            facts: d(2),
            byte_len: 100,
            language: Language::Rust,
            standing: UnitStanding::Placed,
        };
        let sym = |id: u8, kind, qpath: &str, parent| GraphSymbol {
            id: d(id),
            kind,
            krate: 0,
            qpath: qpath.as_bytes().to_vec(),
            unit: 0,
            span: sp(0, 50),
            line: 1,
            parent,
        };
        let site = Site {
            unit: 1,
            span: sp(10, 20),
            line: 2,
        };
        CodeGraph {
            units: vec![unit("a/lib.rs"), unit("a/x.rs")],
            crates: vec![GraphCrate {
                root: b"a".to_vec(),
                package: b"a".to_vec(),
                kind: TargetKind::Lib,
                target: b"a".to_vec(),
                root_unit: 0,
            }],
            symbols: vec![
                sym(3, SymbolKind::Module, "", None),
                sym(4, SymbolKind::Enum, "E", Some(0)),
                sym(5, SymbolKind::Variant, "E::A", Some(1)),
            ],
            proven: vec![
                ProvenLink {
                    kind: LinkKind::Defines,
                    catch_all: false,
                    from: 0,
                    to: 1,
                    site,
                    via: vec![],
                },
                ProvenLink {
                    kind: LinkKind::MatchesOn,
                    catch_all: true,
                    from: 0,
                    to: 1,
                    site,
                    via: vec![Hop {
                        unit: 0,
                        span: sp(1, 2),
                    }],
                },
            ],
            claimed: vec![
                ClaimedLink {
                    kind: LinkKind::RefersTo,
                    catch_all: false,
                    from: 0,
                    site,
                    path: CodePath {
                        global: false,
                        qself: false,
                        segments: vec![b"E".to_vec()],
                    },
                    standing: Standing::Ambiguous {
                        candidates: vec![1, 2],
                    },
                },
                ClaimedLink {
                    kind: LinkKind::RefersTo,
                    catch_all: false,
                    from: 1,
                    site,
                    path: CodePath {
                        global: true,
                        qself: false,
                        segments: vec![b"std".to_vec()],
                    },
                    standing: Standing::External,
                },
                ClaimedLink {
                    kind: LinkKind::RefersTo,
                    catch_all: false,
                    from: 2,
                    site,
                    path: CodePath {
                        global: false,
                        qself: false,
                        segments: vec![b"x".to_vec()],
                    },
                    standing: Standing::Unresolved {
                        reason: Reason::NoSuchName,
                    },
                },
                ClaimedLink {
                    kind: LinkKind::Calls,
                    catch_all: false,
                    from: 0,
                    site,
                    path: CodePath {
                        global: false,
                        qself: false,
                        segments: vec![b"f".to_vec()],
                    },
                    standing: Standing::ByName { candidates: 0 },
                },
            ],
            holes: vec![FileHole {
                unit: 1,
                line: 3,
                kind: HoleKind::MacroCall,
                detail: b"m!".to_vec(),
                names: vec![b"A".to_vec(), b"E".to_vec()],
            }],
        }
    }

    #[test]
    fn round_trip_is_exact_and_every_cut_and_extra_byte_is_refused() {
        let g = sample();
        let bytes = g.encode().expect("encodes");
        let back = CodeGraph::decode(&bytes).expect("decodes");
        assert_eq!(back, g);
        assert_eq!(back.encode().expect("re-encodes"), bytes);
        for cut in 0..bytes.len() {
            let e = CodeGraph::decode(&bytes[..cut]).expect_err("a cut must be refused");
            assert!(e.to_string().contains(SITE), "cut={cut}: {e}");
        }
        let mut longer = bytes.clone();
        longer.push(0);
        let e = CodeGraph::decode(&longer).expect_err("trailing byte");
        assert!(e.to_string().contains("bytes follow the end"), "{e}");
    }

    /// The offset of the first proven link's kind tag, walked by hand.
    fn first_proven_at(g: &CodeGraph) -> usize {
        let mut no_links = g.clone();
        no_links.proven.clear();
        no_links.claimed.clear();
        no_links.holes.clear();
        // The encoding ends with three zero counts; the proven count is the
        // first of them.
        no_links.encode().expect("encodes").len() - 12 + 4
    }

    #[test]
    fn unknown_and_reserved_tags_are_refused() {
        let g = sample();
        let bytes = g.encode().expect("encodes");
        let at = first_proven_at(&g);
        assert_eq!(bytes[at], LinkKind::Defines.tag());
        for bad in [0x00u8, 0x0b, 0xff] {
            let mut b = bytes.clone();
            b[at] = bad;
            let e = CodeGraph::decode(&b).expect_err("unknown link kind");
            assert!(e.to_string().contains("unknown link kind tag"), "{e}");
        }
        // The two tags packet CODE-2 reserved are link kinds now, and the
        // rules still refuse them where they do not belong: an includes
        // link is never proven, and a proven abi link ends in a C-family
        // unit.
        let mut b = bytes.clone();
        b[at] = LinkKind::Includes.tag();
        let e = CodeGraph::decode(&b).expect_err("a proven include");
        assert!(e.to_string().contains("an includes link is proven"), "{e}");
        let mut b = bytes.clone();
        b[at] = LinkKind::Abi.tag();
        let e = CodeGraph::decode(&b).expect_err("a proven abi link between Rust units");
        assert!(
            e.to_string()
                .contains("not from a Rust symbol to a C-family symbol"),
            "{e}"
        );
        // The language and standing tags of the first unit.
        let lang_at = GRAPH_MAGIC.len() + 2 + 4 + 4 + g.units[0].path.len() + 32 + 32 + 8;
        assert_eq!(bytes[lang_at], Language::Rust.tag());
        for bad in [0x00u8, 0x03, 0xff] {
            let mut b = bytes.clone();
            b[lang_at] = bad;
            let e = CodeGraph::decode(&b).expect_err("unknown language");
            assert!(e.to_string().contains("unknown unit language tag"), "{e}");
        }
        for bad in [0x00u8, 0x05, 0xff] {
            let mut b = bytes.clone();
            b[lang_at + 1] = bad;
            let e = CodeGraph::decode(&b).expect_err("unknown standing");
            assert!(e.to_string().contains("unknown unit standing tag"), "{e}");
        }
        let mut b = bytes.clone();
        b[lang_at + 1] = UnitStanding::Floored.tag();
        let e = CodeGraph::decode(&b).expect_err("a floored Rust unit");
        assert!(
            e.to_string()
                .contains("a floored unit is not a C-family unit"),
            "{e}"
        );
        // The claim tag of the last claimed link (an unresolved one): it is
        // the second byte from the end of that link's encoding.
        let mut g = g;
        g.claimed.pop();
        let bytes = g.encode().expect("encodes");
        let mut no_holes = g.clone();
        no_holes.holes.clear();
        let end_of_claimed = no_holes.encode().expect("encodes").len() - 4;
        assert_eq!(bytes[end_of_claimed - 2], 0x04);
        let mut b = bytes.clone();
        b[end_of_claimed - 2] = 0x09;
        let e = CodeGraph::decode(&b).expect_err("unknown claim");
        assert!(e.to_string().contains("unknown claim tag"), "{e}");
        let mut b = bytes.clone();
        b[end_of_claimed - 1] = 0x7f;
        let e = CodeGraph::decode(&b).expect_err("unknown reason");
        assert!(e.to_string().contains("unknown reason tag"), "{e}");
    }

    fn refused_with(g: CodeGraph, what: &str) {
        let e = g.encode().expect_err("the encoder must refuse");
        assert!(e.to_string().contains(what), "want {what:?}, got {e}");
    }

    #[test]
    fn out_of_order_and_broken_graphs_are_refused() {
        let mut g = sample();
        g.units.swap(0, 1);
        refused_with(g, "units are not strictly ascending");

        let mut g = sample();
        g.symbols[1].id = d(9);
        refused_with(g, "symbols are not strictly ascending");

        let mut g = sample();
        g.proven.swap(0, 1);
        refused_with(g, "proven links are not strictly ascending");

        let mut g = sample();
        let dup = g.proven[0].clone();
        g.proven.push(dup);
        refused_with(g, "proven links are not strictly ascending");

        let mut g = sample();
        g.claimed.swap(0, 2);
        refused_with(g, "claimed links are not strictly ascending");

        let mut g = sample();
        g.claimed[0].standing = Standing::Ambiguous {
            candidates: vec![1],
        };
        refused_with(g, "fewer than two candidates");

        let mut g = sample();
        g.claimed[0].standing = Standing::Ambiguous {
            candidates: vec![2, 1],
        };
        refused_with(g, "candidates are not strictly ascending");

        let mut g = sample();
        g.proven[0].catch_all = true;
        refused_with(g, "a catch-all flag on a link that is not matches_on");

        let mut g = sample();
        g.proven[0].to = 9;
        refused_with(g, "a symbol index is out of range");

        let mut g = sample();
        g.proven[0].site.span = sp(10, 101);
        refused_with(g, "a span lies outside its unit");

        let mut g = sample();
        g.symbols[1].parent = Some(2);
        g.symbols[2].parent = Some(1);
        refused_with(g, "a parent chain has a cycle");

        let mut g = sample();
        g.symbols[1].parent = None;
        refused_with(g, "not a crate's root module");

        let mut g = sample();
        g.crates[0].root = b"b".to_vec();
        refused_with(g, "a crate root is not its package");

        let mut g = sample();
        g.holes[0].names.reverse();
        refused_with(g, "hole names are not strictly ascending");

        let mut g = sample();
        g.proven[0].site.line = 0;
        refused_with(g, "line 0");
    }

    #[test]
    fn decoder_applies_the_order_rule_on_the_wire() {
        // Write the two proven links in the wrong order by hand: every field
        // is valid, so only the order rule can refuse the stream.
        let g = sample();
        let bytes = g.encode().expect("encodes");
        let at = first_proven_at(&g);
        let a = proven_bytes(&g.proven[0]);
        let b = proven_bytes(&g.proven[1]);
        let mut wire = bytes[..at].to_vec();
        wire.extend_from_slice(&b);
        wire.extend_from_slice(&a);
        wire.extend_from_slice(&bytes[at + a.len() + b.len()..]);
        assert_eq!(wire.len(), bytes.len());
        let e = CodeGraph::decode(&wire).expect_err("unsorted on the wire");
        assert!(
            e.to_string()
                .contains("proven links are not strictly ascending"),
            "{e}"
        );
    }

    #[test]
    fn crate_roots_are_the_stated_bytes() {
        assert_eq!(crate_root(b"om-ir", TargetKind::Lib, b"om_ir"), b"om-ir");
        assert_eq!(
            crate_root(b"om-code", TargetKind::Bin, b"om-code"),
            b"om-code#bin=om-code"
        );
        assert_eq!(
            crate_root(b"om-code", TargetKind::Test, b"suite"),
            b"om-code#test=suite"
        );
        assert_eq!(
            crate_root(C_FAMILY_PACKAGE, TargetKind::CFile, b"native/a.h"),
            b"c-family#file=native/a.h"
        );
        assert_eq!(graph_digest_preimage(b"z"), b"om-code-graph-v2\0z".to_vec());
    }

    /// The sample plus one parsed C-family unit (its own crate, a root
    /// module and a prototype), one floored one, an include of each
    /// standing, a proven ABI link and an unproven one.
    fn mixed() -> CodeGraph {
        let mut g = sample();
        let c_unit = |p: &str, standing| GraphUnit {
            path: p.as_bytes().to_vec(),
            file_key: d(1),
            facts: d(2),
            byte_len: 100,
            language: Language::CFamily,
            standing,
        };
        g.units.push(c_unit("n/a.h", UnitStanding::Placed));
        g.units.push(c_unit("n/b.mm", UnitStanding::Floored));
        g.crates.push(GraphCrate {
            root: crate_root(C_FAMILY_PACKAGE, TargetKind::CFile, b"n/a.h"),
            package: C_FAMILY_PACKAGE.to_vec(),
            kind: TargetKind::CFile,
            target: b"n/a.h".to_vec(),
            root_unit: 2,
        });
        let c_sym = |id: u8, kind, qpath: &str, parent| GraphSymbol {
            id: d(id),
            kind,
            krate: 1,
            qpath: qpath.as_bytes().to_vec(),
            unit: 2,
            span: sp(0, 50),
            line: 1,
            parent,
        };
        g.symbols.push(c_sym(6, SymbolKind::Module, "", None));
        g.symbols
            .push(c_sym(7, SymbolKind::ExternFn, "om_f", Some(3)));
        let rust_site = Site {
            unit: 1,
            span: sp(10, 20),
            line: 2,
        };
        let c_site = Site {
            unit: 2,
            span: sp(0, 9),
            line: 1,
        };
        let name = |n: &str| CodePath {
            global: false,
            qself: false,
            segments: vec![n.as_bytes().to_vec()],
        };
        g.proven.push(ProvenLink {
            kind: LinkKind::Abi,
            catch_all: false,
            from: 1,
            to: 4,
            site: rust_site,
            via: vec![],
        });
        for (path, standing) in [
            (
                name("a.h"),
                Standing::Unproven {
                    candidates: vec![3],
                },
            ),
            (name("stdio.h"), Standing::External),
            (
                name("gone.h"),
                Standing::Unresolved {
                    reason: Reason::IncludeNoFile,
                },
            ),
        ] {
            g.claimed.push(ClaimedLink {
                kind: LinkKind::Includes,
                catch_all: false,
                from: 3,
                site: c_site,
                path,
                standing,
            });
        }
        g.claimed.push(ClaimedLink {
            kind: LinkKind::Abi,
            catch_all: false,
            from: 2,
            site: rust_site,
            path: name("om_g"),
            standing: Standing::Unproven {
                candidates: vec![4],
            },
        });
        g.holes.push(FileHole {
            unit: 3,
            line: 1,
            kind: HoleKind::FlooredFile,
            detail: b"grammar does not cover this language".to_vec(),
            names: vec![b"om_g".to_vec()],
        });
        g.proven.sort_by_key(proven_bytes);
        g.claimed.sort_by_key(claimed_bytes);
        g.holes.sort_by_key(hole_bytes);
        g
    }

    #[test]
    fn a_mixed_language_graph_round_trips_and_every_cut_is_refused() {
        let g = mixed();
        let bytes = g.encode().expect("encodes");
        let back = CodeGraph::decode(&bytes).expect("decodes");
        assert_eq!(back, g);
        assert_eq!(back.encode().expect("re-encodes"), bytes);
        for cut in 0..bytes.len() {
            CodeGraph::decode(&bytes[..cut]).expect_err("a cut must be refused");
        }
    }

    #[test]
    fn c_family_link_rules_are_refused_by_name() {
        let find = |g: &CodeGraph, kind| {
            g.proven
                .iter()
                .position(|l| l.kind == kind)
                .expect("the link")
        };
        // An include that claims to be proven.
        let mut g = mixed();
        let i = find(&g, LinkKind::Abi);
        g.proven[i].kind = LinkKind::Includes;
        g.proven.sort_by_key(proven_bytes);
        refused_with(g, "an includes link is proven");
        // A proven ABI link the wrong way round, and between two Rust
        // symbols.
        let mut g = mixed();
        let i = find(&g, LinkKind::Abi);
        let l = &mut g.proven[i];
        std::mem::swap(&mut l.from, &mut l.to);
        g.proven.sort_by_key(proven_bytes);
        refused_with(g, "not from a Rust symbol to a C-family symbol");
        let mut g = mixed();
        let i = find(&g, LinkKind::Abi);
        g.proven[i].to = 2;
        g.proven.sort_by_key(proven_bytes);
        refused_with(g, "not from a Rust symbol to a C-family symbol");
        // A hop of a proven ABI link that is no C-family symbol, and one
        // that is the target itself.
        let mut g = mixed();
        let i = find(&g, LinkKind::Abi);
        let rust = &g.symbols[g.proven[i].from as usize];
        g.proven[i].via = vec![Hop {
            unit: rust.unit,
            span: rust.span,
        }];
        refused_with(
            g,
            "a hop of a proven abi link is not another C-family symbol",
        );
        let mut g = mixed();
        let i = find(&g, LinkKind::Abi);
        let to = &g.symbols[g.proven[i].to as usize];
        g.proven[i].via = vec![Hop {
            unit: to.unit,
            span: to.span,
        }];
        refused_with(
            g,
            "a hop of a proven abi link is not another C-family symbol",
        );
        // An unproven claim with no candidate, with unsorted candidates and
        // with one out of range.
        for (candidates, what) in [
            (vec![], "an unproven link lists no candidate"),
            (vec![4, 3], "candidates are not strictly ascending"),
            (vec![9], "a symbol index is out of range"),
        ] {
            let mut g = mixed();
            let i = g
                .claimed
                .iter()
                .position(|l| l.kind == LinkKind::Abi)
                .expect("the claimed abi link");
            g.claimed[i].standing = Standing::Unproven { candidates };
            g.claimed.sort_by_key(claimed_bytes);
            refused_with(g, what);
        }
        // A floored Rust unit.
        let mut g = mixed();
        g.units[0].standing = UnitStanding::Floored;
        refused_with(g, "a floored unit is not a C-family unit");
    }

    #[test]
    fn version_one_is_refused_by_number() {
        let mut bytes = sample().encode().expect("encodes");
        let at = GRAPH_MAGIC.len();
        assert_eq!(&bytes[at..at + 2], &2u16.to_le_bytes());
        bytes[at..at + 2].copy_from_slice(&1u16.to_le_bytes());
        let e = CodeGraph::decode(&bytes).expect_err("version 1");
        assert!(e.to_string().contains("version"), "{e}");
    }

    #[test]
    fn tags_are_distinct_and_round_trip() {
        let mut seen = std::collections::BTreeSet::new();
        for k in LinkKind::all() {
            assert!(seen.insert(k.tag()), "{}", k.name());
            assert_eq!(LinkKind::from_tag(k.tag()), Some(k));
        }
        assert_eq!(seen.len(), 10);
        let mut seen = std::collections::BTreeSet::new();
        for r in Reason::all() {
            assert!(seen.insert(r.tag()), "{}", r.name());
            assert_eq!(Reason::from_tag(r.tag()), Some(r));
        }
        assert_eq!(seen.len(), 19);
        for k in HOLE_KINDS {
            assert_eq!(HoleKind::from_tag(k.tag()), Some(k));
        }
        for k in TARGET_KINDS {
            assert_eq!(TargetKind::from_tag(k.tag()), Some(k));
        }
    }
}
