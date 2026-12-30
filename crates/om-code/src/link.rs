//! The link step (R22 card section 22, D4, D5, D7, D9; packet CODE-2): the
//! unit facts of a manifest and the workspace's manifests in, one
//! [`CodeGraph`] out. A pure function of its input: no compiler, no
//! language server, no file system.
//!
//! Provenance: written in this repository, packet CODE-2, 2026-12-19; no
//! source carried. The rules follow the Rust reference's chapters on
//! modules, paths, `use` declarations and names, cut down to what can be
//! decided without types.
//!
//! # Steps
//!
//! 1. Units are sorted by path. A `.rs` file outside every workspace member
//!    is set aside and listed ([`Linked::outside`]).
//! 2. Each target of each member is a crate ([`crate::manifest`]). Its root
//!    file is placed as the crate's root module, and every `mod m;` of a
//!    placed file places the file it names: `#[path]` (outside an inline
//!    module, relative to the declaring file's directory), else `m.rs` or
//!    `m/mod.rs` under the declaring file's module directory (its own
//!    directory for a crate root, a `mod.rs` or a file loaded through
//!    `#[path]`; `<dir>/<stem>` for any other file), plus the names of the
//!    inline modules around the declaration. A file found twice, found
//!    nowhere, or behind a `#[path]` this step does not follow is a
//!    [`HoleKind`] hole naming the file and line; the module stays, with no
//!    file. A file can be placed more than once (two crates, or two
//!    `#[path]` declarations): each placement gives its symbols their own
//!    identities.
//! 3. Every symbol of every placement gets its identity (D5):
//!    SHA-256 of `symbol_id_preimage(crate root, qualified path, kind)`.
//! 4. Impl self types and traits are resolved first, so that `Self` and
//!    associated items (`T::new`) can be followed.
//! 5. Every reference of every placement is resolved (below), and becomes a
//!    proven link or a claimed one. Each `match` gives a `matches_on` link
//!    to every enum one of its arm patterns names by a proven variant, and a
//!    claimed one for every arm pattern that is ambiguous or unresolved.
//! 6. Structural links: `defines` from a module to each item placed
//!    directly in it, `contains` from any other item to its children,
//!    `same_symbol` between two definitions with one identity.
//!
//! # Name resolution, by rule and with no types
//!
//! The first segment of a path: `crate`, `self`, `super` (repeated, also
//! after `self`), `Self`
//! (the impl's resolved self type, or the trait, enum or struct around
//! the site), a leading `::` (a crate name), or a name looked up through
//! the scopes around the site: each enclosing function, constant or static
//! (the items and `use` declarations of its body; block scopes are not told
//! apart, D9), then the enclosing module, then `std`, `core`, `alloc`,
//! `proc_macro` and `test` (external), then the crate's extern prelude
//! (its dependencies, [`crate::manifest::Workspace::extern_prelude`]), then
//! the standard prelude and primitive types (external). A scope's names are
//! its items, its named imports (`use a::b`, `use a::b as c`, groups, `self`
//! in a group) and, only when neither holds the name, its glob imports (`use
//! a::*` of a module or of an enum's variants); two globs that give different
//! symbols make the name ambiguous. A `#[macro_export]` macro is also a name
//! of its crate's root.
//!
//! Each later segment is a member of what the path has reached: a module's
//! names as above (so `pub use` re-exports are followed), an enum's
//! variants, the associated items of a struct or enum (from the impls whose
//! self type resolves to it, then the traits those impls implement), a
//! trait's items. A type alias is not followed; a value has no members.
//! When a segment has several candidates, each is followed and the results
//! are joined.
//!
//! Every `use` declaration followed is one hop of the proof. A resolution
//! that needs more than [`REEXPORT_DEPTH`] hops is an unresolved link
//! ([`Reason::ReexportDepth`]); nothing is guessed. A `use` never resolves
//! through itself: a lookup that reaches a declaration being resolved skips
//! it (so `use serde;` finds the crate, and a cycle of re-exports finds
//! nothing and is unresolved), and a result computed across such a skip is
//! not kept for reuse. What a skip hides depends on where a walk entered the
//! cycle, so there the order of the `mod` declarations can decide between a
//! proven link and an unresolved one (a `use` that names its own scope,
//! beside a glob that supplies the name, reached first from outside). A name missing in a module that holds an item-level
//! macro call is [`Reason::MacroInScope`], and a name bound in a scope
//! reached by a glob but unresolved there keeps that reason. At the end, the
//! candidates are narrowed to the namespace the place asks for (types for a
//! type, values for an expression, variants, constants and structs for a
//! pattern, traits for an impl's trait); one candidate is a proven link, more
//! are ambiguous, except that a `use` whose candidates lie in different
//! namespaces (a module and a function of one name) imports each, proven. A
//! method call is a claimed link by name, counted against the workspace
//! functions of that name in an impl or a trait, never proven.
//!
//! # The C family and the ABI (packet CODE-3)
//!
//! 7. Every C-family unit, wherever it lies, is a crate of its own
//!    (`c-family#file=<path>`) with a root module; a unit that parsed clean
//!    has its symbols placed under it. A unit at the file floor has the
//!    root module alone, stands `floored`, and has a
//!    [`HoleKind::FlooredFile`] hole with the identifiers it writes.
//!    Nothing joins two C-family files: no translation unit is assembled.
//! 8. Each `#include` is a claimed `includes` link, never a proven one.
//!    Its candidates are the C-family units the written path could name
//!    with no search path stated: the path relative to the including
//!    file's directory, and every unit whose path is the written path or
//!    ends with `/` and the written path (not tried when the written path
//!    holds `.` or `..`). One candidate is [`Standing::Unproven`], several
//!    are ambiguous; none is external for the angle form and unresolved
//!    ([`Reason::IncludeNoFile`]) for the quote form; a macro operand is
//!    unresolved ([`Reason::IncludeComputed`]). An absolute path has no
//!    candidate.
//! 9. Each ABI name of a placed Rust unit (`UnitFacts::abi`) is looked up
//!    among the ABI names of the parsed C-family units (`c_linkage` and
//!    `c_unmarked` alike). The C-family functions of the name are grouped
//!    by signature digest (`AbiItem::signature`: the declaration's tokens
//!    without parameter names, body, `extern` and the closing `;`), and
//!    `m` counts the C-family units that may declare it unseen: a refused
//!    unit, a unit at the floor that writes the name, and every listed
//!    C-family path that was not read at all. Then, in this order:
//!    - a name the Rust parser could not read, or one longer than a path
//!      segment, is unresolved ([`Reason::AbiNameUnreadable`]);
//!    - no function: unresolved, [`Reason::AbiCFamilyNotRead`] when a
//!      listed C-family path was not read, else
//!      [`Reason::AbiOnlyInFloored`] when `m > 0`, else
//!      [`Reason::AbiNoDeclaration`];
//!    - two or more signature digests: ambiguous, **conflicting
//!      declarations** ([`AbiWhy::ConflictingDeclarations`]): two texts
//!      declare the name differently, which is a finding about the code;
//!    - one digest and two or more definitions: ambiguous
//!      ([`AbiWhy::SeveralDefinitions`]): which body a binary links is not
//!      known here;
//!    - one digest, at most one definition, `m > 0`: unproven;
//!    - one digest, at most one definition, `m = 0`: a proven `abi` link
//!      from the Rust item to the definition, or with no definition to the
//!      first declaration by file path and offset; the other declarations
//!      of the group are the link's hops (more than `MAX_HOPS` of them
//!      cannot be written, and the name is unproven).
//!
//!    Proven means: the same name byte for byte; a declaration a parser
//!    read on each side; and on the C-family side one declaration, written
//!    the same wherever it is repeated, with at most one body. The Rust
//!    signature is **not** compared with the C one, and whether the two
//!    are linked into one binary is not known here. A Rust export is not
//!    looked up among Rust imports. Every ABI name is listed with its
//!    standing in [`Linked::abi_sites`]; those of Rust files with no symbol
//!    in the graph (outside every member, or unplaced) are listed in
//!    [`Linked::abi_outside`] and are not links.
//!
//! Not done (D9): type inference, trait dispatch, macro expansion, `cfg`
//! (both sides are kept), privacy, generic parameters and local bindings
//! (a single name that is one of them is unresolved, reason
//! [`Reason::NoSuchName`]), `<T>::x` ([`Reason::QualifiedSelf`]).

use crate::bounds::MAX_DEPTH;
use crate::code_graph::{
    AbiRole, CodePath, HoleKind as UnitHoleKind, IncludeForm, Language, ParseStatus, PathAttr,
    Place, Span, SymbolKind, UnitFacts, Visibility, MAX_SEGMENT_BYTES,
};
use crate::code_link::{
    claimed_bytes, crate_root, hole_bytes, proven_bytes, symbol_cmp, ClaimedLink, CodeGraph,
    FileHole, GraphCrate, GraphSymbol, GraphUnit, HoleKind, Hop, LinkKind, ProvenLink, Reason,
    Site, Standing, TargetKind, UnitStanding, C_FAMILY_PACKAGE, MAX_HOPS, MAX_NAME_BYTES,
    MAX_QPATH_BYTES, REEXPORT_DEPTH,
};
use crate::manifest::{Extern, Workspace};
use crate::{line_of_starts, render, symbol_id};
use om_ir::digest::Digest32;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

/// One unit of the manifest: its path, facts, facts digest and the byte
/// offsets at which its lines start (so links carry lines; [`line_starts`]).
#[derive(Clone, Debug)]
pub struct LinkUnit {
    pub path: String,
    pub facts: UnitFacts,
    pub facts_digest: Digest32,
    pub line_starts: Vec<u32>,
}

/// The byte offsets at which the lines of `bytes` start (the first is 0).
pub fn line_starts(bytes: &[u8]) -> Vec<u32> {
    let mut out = vec![0u32];
    for (i, b) in bytes.iter().enumerate() {
        if *b == b'\n' {
            out.push(u32::try_from(i + 1).unwrap_or(u32::MAX));
        }
    }
    out
}

/// The link step's answer: the graph, the `.rs` files that lie in no
/// workspace member (not linked, listed so nothing is dropped unsaid), and
/// the ABI names of the Rust files that have no symbol in the graph.
#[derive(Clone, Debug)]
pub struct Linked {
    pub graph: CodeGraph,
    pub outside: Vec<String>,
    /// The ABI names of the Rust items in the graph, one for each item,
    /// ascending: what the graph's `abi` links say, with the reason an
    /// ambiguous one is ambiguous.
    pub abi_sites: Vec<AbiSite>,
    pub abi_outside: Vec<AbiOutside>,
}

/// Why the C-family functions of one name are not one declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AbiWhy {
    /// Their signature digests differ: two texts declare the name
    /// differently.
    ConflictingDeclarations,
    /// One signature digest, two or more bodies.
    SeveralDefinitions,
}

impl AbiWhy {
    pub fn text(self) -> &'static str {
        match self {
            AbiWhy::ConflictingDeclarations => "conflicting declarations",
            AbiWhy::SeveralDefinitions => "several definitions",
        }
    }
}

/// An ABI name of a Rust item that has a symbol in the graph.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct AbiSite {
    pub path: String,
    pub line: u32,
    pub name: Vec<u8>,
    pub role: AbiRole,
    pub standing: AbiStanding,
}

/// How an ABI name stands against the C-family units of the manifest
/// (step 9 of the module documentation).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AbiStanding {
    /// One declaration group with at most one definition, and nothing
    /// unread that may declare the name (step 9).
    Proven,
    /// This many parsed C-family functions carry the name, and why they
    /// are not one declaration.
    Ambiguous(u32, AbiWhy),
    /// One declaration group, and a floored, refused or unread C-family
    /// file may declare the name too, or the group has more declarations
    /// than a link can list.
    Unproven,
    Unresolved(Reason),
}

impl AbiStanding {
    pub fn text(&self) -> String {
        match self {
            AbiStanding::Proven => "proven".to_string(),
            AbiStanding::Ambiguous(n, why) => format!("ambiguous:{n} ({})", why.text()),
            AbiStanding::Unproven => "unproven".to_string(),
            AbiStanding::Unresolved(r) => format!("unresolved:{}", r.name()),
        }
    }

    /// The class alone: `proven`, `ambiguous`, `unproven` or `unresolved`.
    pub fn class(&self) -> &'static str {
        match self {
            AbiStanding::Proven => "proven",
            AbiStanding::Ambiguous(..) => "ambiguous",
            AbiStanding::Unproven => "unproven",
            AbiStanding::Unresolved(_) => "unresolved",
        }
    }
}

/// An ABI name of a Rust file that has no symbol in the graph: the file
/// lies outside every workspace member, or no module declaration reaches
/// it. It is no link; it is listed so the count of Rust `extern "C"` items
/// is whole.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct AbiOutside {
    pub path: String,
    pub line: u32,
    pub name: Vec<u8>,
    pub role: AbiRole,
    /// True when the file lies in a workspace member and is unplaced.
    pub unplaced: bool,
    pub standing: AbiStanding,
}

/// The link step could not build a graph: the file, the line (0 when none)
/// and what was not understood.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkError {
    pub file: String,
    pub line: u32,
    pub what: String,
}

impl fmt::Display for LinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line == 0 {
            write!(f, "om-code link: {}: {}", self.file, self.what)
        } else {
            write!(
                f,
                "om-code link: {}:{}: {}",
                self.file, self.line, self.what
            )
        }
    }
}

impl std::error::Error for LinkError {}

/// Deepest module tree followed; deeper is an error (a `#[path]` loop).
pub const MAX_MODULE_DEPTH: usize = 64;

const STD_ROOTS: [&str; 5] = ["std", "core", "alloc", "proc_macro", "test"];

/// The standard prelude (Rust 2021) and the primitive types: a single name
/// that is none of the workspace's is external when it is one of these.
const STD_PRELUDE: [&str; 57] = [
    "bool",
    "char",
    "str",
    "u8",
    "u16",
    "u32",
    "u64",
    "u128",
    "usize",
    "i8",
    "i16",
    "i32",
    "i64",
    "i128",
    "isize",
    "f32",
    "f64",
    "Option",
    "Some",
    "None",
    "Result",
    "Ok",
    "Err",
    "Vec",
    "String",
    "Box",
    "ToString",
    "ToOwned",
    "Clone",
    "Copy",
    "Send",
    "Sync",
    "Sized",
    "Unpin",
    "Drop",
    "Fn",
    "FnMut",
    "FnOnce",
    "Iterator",
    "IntoIterator",
    "Extend",
    "DoubleEndedIterator",
    "ExactSizeIterator",
    "Default",
    "Eq",
    "PartialEq",
    "Ord",
    "PartialOrd",
    "AsRef",
    "AsMut",
    "Into",
    "From",
    "TryFrom",
    "TryInto",
    "FromIterator",
    "drop",
    "Debug",
];

struct GSym {
    id: Digest32,
    kind: SymbolKind,
    krate: usize,
    qpath: Vec<u8>,
    name: Vec<u8>,
    unit: usize,
    span: Span,
    parent: Option<usize>,
    visibility: Visibility,
}

struct Placement {
    krate: usize,
    unit: usize,
    /// The module whose items the file's top level holds.
    module: usize,
    /// Local symbol index to symbol.
    local: Vec<usize>,
}

struct CrateInfo {
    root: Vec<u8>,
    package: String,
    kind: TargetKind,
    target: String,
    root_unit: usize,
    root_module: usize,
    prelude: BTreeMap<String, Extern>,
}

struct Import {
    placement: usize,
    reference: usize,
    scope: usize,
    path: CodePath,
}

#[derive(Clone, Debug)]
struct Cand {
    sym: usize,
    via: Vec<Hop>,
}

#[derive(Clone, Debug)]
enum Res {
    Syms(Vec<Cand>),
    External,
    Fail(Reason),
}

#[derive(Clone)]
enum ImpState {
    Todo,
    Visiting,
    Done(Res, usize),
}

/// A claimed link's standing before the symbols are sorted.
enum Claim {
    Unproven(Vec<usize>),
    Ambiguous(Vec<usize>),
    ByName(u32),
    External,
    Unresolved(Reason),
}

/// The outcome of one reference, kept for the matches.
#[derive(Clone)]
enum Outcome {
    Proven(usize, Vec<Hop>),
    Ambiguous(Vec<usize>),
    External,
    ByName,
    Unresolved(Reason),
}

/// What a scope gives for a name: `None` when it is not bound there, and
/// whether a glob of an outside crate is in the scope.
type Member = (Option<Res>, bool);

/// No identifier holds this byte: the key of a name no scope binds.
const UNBOUND: &[u8] = &[0];

/// A cut at the depth bound ([`MAX_DEPTH`]); [`usize::MAX`] is a scope
/// lookup cut at its own cycle, any smaller number an import being resolved.
const DEEP: usize = usize::MAX - 1;

/// The one budget of the link step, for what it makes that the input does
/// not pay for: each placement of a unit after its first (a file that
/// `#[path]` declares N times, with M lines, is N times M), qualified names
/// past their first [`ITEM_COST`] bytes, every candidate kept past the first
/// (N definitions of one name and M calls of it), each time it is made or
/// copied from a memo, and every step of a lookup, down to each target of a
/// glob. A unit is about a byte held, and a step is [`STEP_COST`]. A bound on
/// the input holds none of these.
///
/// The loops of the step and what pays for each: placing a unit again, its
/// references, symbols, matches, macro calls and ABI names (at the top of
/// `place`); the lookups, [`STEP_COST`] for each import, scope, glob, glob
/// target and candidate, and [`cost_of`] for candidates made or copied; the
/// includes and ABI sites, their candidates; the crates, their preludes. The
/// loops left are linear in symbols, references and links already charged or
/// read from the input, or bounded by [`MAX_DEPTH`] (parents, cuts).
pub const LINK_BUDGET: usize = 600_000_000;

/// The charge of one symbol, reference or crate made, before its bytes.
const ITEM_COST: usize = 256;
/// The charge of one candidate kept, before its hops.
const CAND_COST: usize = 32;
/// The charge of one step of a lookup.
const STEP_COST: usize = 8;

/// The charge of `cands`: all but the first, which the input pays for.
fn cost_of(cands: &[Cand]) -> usize {
    cands
        .iter()
        .skip(1)
        .map(|c| CAND_COST + 16 * c.via.len())
        .sum()
}

/// A member found inside an open cycle: the answer, the imports cut at while
/// it was found, and the depth it needed.
type OpenMember = (Member, Vec<usize>, usize);

struct Linker<'a> {
    units: &'a [LinkUnit],
    syms: Vec<GSym>,
    placements: Vec<Placement>,
    crates: Vec<CrateInfo>,
    /// The root module of each package's library.
    libs: HashMap<String, usize>,
    children: HashMap<(usize, Vec<u8>), Vec<usize>>,
    exported_macros: HashMap<(usize, Vec<u8>), Vec<usize>>,
    imports: Vec<Import>,
    import_of: HashMap<(usize, usize), usize>,
    named: HashMap<(usize, Vec<u8>), Vec<usize>>,
    globs: HashMap<usize, Vec<usize>>,
    imp_state: Vec<ImpState>,
    member_memo: HashMap<(usize, Vec<u8>), (Member, usize)>,
    member_active: HashSet<(usize, Vec<u8>)>,
    /// Cycle cuts: imports skipped because they were being resolved, and
    /// `usize::MAX` for a scope lookup cut short by its own cycle. A result
    /// computed across a cut is not memoized (it may lack what the cut hid).
    cuts: Vec<usize>,
    /// What was found across a cut, with the cuts: it stands until the
    /// lookup that began all of this has its answer, so a cycle is walked
    /// once and not once for every way round it.
    open_members: HashMap<(usize, Vec<u8>), OpenMember>,
    /// How many imports and scopes are being looked into, each from inside
    /// the one before (at most [`MAX_DEPTH`]).
    depth: usize,
    /// The deepest of them the lookup under way has gone. A remembered
    /// answer carries how far down it went, and is used only where that
    /// much room is left, so that it is the answer the walk would give.
    deepest: usize,
    /// Every name some scope binds. All other names have one answer in a
    /// scope, which is found once.
    bound: HashSet<Vec<u8>>,
    /// The placements made, as crate, unit, module path and the directory
    /// its `mod m;` start from.
    placed_at: HashSet<(usize, usize, Vec<u8>, String)>,
    /// The units placed at least once.
    placed_units: Vec<bool>,
    /// What has been charged against [`LINK_BUDGET`].
    spent: usize,
    without_file: HashSet<usize>,
    /// Modules that hold an item-level macro call.
    macro_modules: HashSet<usize>,
    impl_self: HashMap<usize, Res>,
    impls_of: HashMap<usize, Vec<usize>>,
    impl_trait: HashMap<usize, usize>,
    impls_ready: bool,
    by_name: HashMap<Vec<u8>, u32>,
    holes: Vec<FileHole>,
}

/// Path segments joined by `/`, as an include wrote them.
fn segs_joined(segments: &[Vec<u8>]) -> String {
    let parts: Vec<String> = segments
        .iter()
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect();
    parts.join("/")
}

fn clamp_detail(s: String) -> Vec<u8> {
    let mut s = s;
    if s.len() > MAX_NAME_BYTES {
        let mut end = MAX_NAME_BYTES;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
    }
    s.into_bytes()
}

fn strip_raw(name: &[u8]) -> &[u8] {
    name.strip_prefix(b"r#").unwrap_or(name)
}

fn dir_of(path: &str) -> &str {
    match path.rfind('/') {
        Some(i) => &path[..i],
        None => "",
    }
}

fn join_dir(dir: &str, rel: &str) -> String {
    if dir.is_empty() {
        rel.to_string()
    } else {
        format!("{dir}/{rel}")
    }
}

fn is_type_kind(k: SymbolKind) -> bool {
    matches!(
        k,
        SymbolKind::Module
            | SymbolKind::Struct
            | SymbolKind::Enum
            | SymbolKind::Trait
            | SymbolKind::TypeAlias
    )
}

fn place_admits(place: &Place, k: SymbolKind) -> bool {
    match place {
        Place::Import { .. } => true,
        Place::Type | Place::ImplSelf => matches!(
            k,
            SymbolKind::Struct | SymbolKind::Enum | SymbolKind::Trait | SymbolKind::TypeAlias
        ),
        Place::ImplTrait => k == SymbolKind::Trait,
        Place::Expr => matches!(
            k,
            SymbolKind::Function
                | SymbolKind::ExternFn
                | SymbolKind::Const
                | SymbolKind::Static
                | SymbolKind::Variant
                | SymbolKind::Struct
        ),
        Place::Pattern => matches!(
            k,
            SymbolKind::Variant | SymbolKind::Const | SymbolKind::Static | SymbolKind::Struct
        ),
        Place::MethodCallName => k == SymbolKind::Function,
        // An include names a file, never a symbol of a Rust scope.
        Place::Include { .. } => false,
    }
}

/// The namespaces a symbol kind takes a name in: bit 0 types and modules,
/// bit 1 values, bit 2 macros. A `use` binds the name in every namespace
/// where its target has one, so candidates in disjoint namespaces are all
/// imported, not ambiguous.
fn namespaces(k: SymbolKind) -> u8 {
    match k {
        SymbolKind::Module
        | SymbolKind::Struct
        | SymbolKind::Enum
        | SymbolKind::Trait
        | SymbolKind::TypeAlias
        | SymbolKind::Impl => 0b001,
        SymbolKind::Function | SymbolKind::ExternFn | SymbolKind::Const | SymbolKind::Static => {
            0b010
        }
        SymbolKind::Variant => 0b011,
        SymbolKind::MacroDef => 0b100,
    }
}

/// Joins candidates, one per symbol, keeping the shortest proof (then the
/// smallest by its bytes).
fn join_cands(mut all: Vec<Cand>) -> Vec<Cand> {
    all.sort_by(|a, b| {
        a.sym
            .cmp(&b.sym)
            .then(a.via.len().cmp(&b.via.len()))
            .then_with(|| hop_key(&a.via).cmp(&hop_key(&b.via)))
    });
    all.dedup_by(|b, a| a.sym == b.sym);
    all
}

fn hop_key(v: &[Hop]) -> Vec<(u32, u32, u32)> {
    v.iter()
        .map(|h| (h.unit, h.span.start, h.span.end))
        .collect()
}

fn prefixed(hop: Option<Hop>, prefix: &[Hop], c: Cand) -> Cand {
    let mut via = Vec::with_capacity(prefix.len() + c.via.len() + 1);
    via.extend_from_slice(prefix);
    if let Some(h) = hop {
        via.push(h);
    }
    via.extend(c.via);
    Cand { sym: c.sym, via }
}

impl<'a> Linker<'a> {
    fn site(&self, unit: usize, span: Span) -> Site {
        Site {
            unit: unit as u32,
            span,
            line: line_of_starts(&self.units[unit].line_starts, span.start),
        }
    }

    fn hole(
        &mut self,
        unit: usize,
        line: u32,
        kind: HoleKind,
        detail: String,
        names: Vec<Vec<u8>>,
    ) {
        let mut names = names;
        names.sort();
        names.dedup();
        self.holes.push(FileHole {
            unit: unit as u32,
            line: line.max(1),
            kind,
            detail: clamp_detail(detail),
            names,
        });
    }

    fn charge(&mut self, cost: usize) {
        self.spent = self.spent.saturating_add(cost);
    }

    /// The error of a spent budget, naming the file the step was at.
    fn within_budget(&self, file: &str) -> Result<(), LinkError> {
        if self.spent <= LINK_BUDGET {
            return Ok(());
        }
        Err(LinkError {
            file: file.to_string(),
            line: 1,
            what: format!(
                "the link step's budget is spent ({} units charged, budget {LINK_BUDGET}): too much is made from this tree (a file declared into many modules, very long qualified names, or many candidates for many references)",
                self.spent
            ),
        })
    }

    fn new_sym(&mut self, s: GSym) -> usize {
        self.syms.push(s);
        self.syms.len() - 1
    }

    /// Places `unit` as the items of module `module` of crate `krate`;
    /// `mod_dir` is the directory its `mod m;` declarations start from.
    fn place(
        &mut self,
        krate: usize,
        unit: usize,
        module: usize,
        mod_dir: String,
        depth: usize,
    ) -> Result<(), LinkError> {
        let units = self.units;
        let u = &units[unit];
        if depth > MAX_MODULE_DEPTH {
            return Err(LinkError {
                file: u.path.clone(),
                line: 1,
                what: format!(
                    "the module tree is deeper than {MAX_MODULE_DEPTH} here (a #[path] loop?)"
                ),
            });
        }
        let facts = &u.facts;
        let base_q = self.syms[module].qpath.clone();
        // `mod s;` under each of two `cfg`s is one module of one file.
        let at = (krate, unit, base_q.clone(), mod_dir.clone());
        if !self.placed_at.insert(at) {
            return Ok(());
        }
        // The first placement of a unit is as large as the unit is; each
        // later one is made from nothing the input holds.
        let again = std::mem::replace(&mut self.placed_units[unit], true);
        if again {
            for r in &facts.references {
                let bytes: usize = r.path.segments.iter().map(Vec::len).sum();
                self.charge(2 * ITEM_COST + bytes);
            }
            let arms: usize = facts.matches.iter().map(|m| m.arms.len()).sum();
            // The matches and the macro calls are walked once a placement.
            let walked = facts.matches.len() + facts.holes.len();
            self.charge(ITEM_COST * (1 + arms + facts.abi.len()) + STEP_COST * walked);
            self.within_budget(&u.path)?;
        }
        let root = self.crates[krate].root.clone();
        let mut local = Vec::with_capacity(facts.symbols.len());
        for (i, s) in facts.symbols.iter().enumerate() {
            let in_file = facts.in_file_path(i).ok_or_else(|| LinkError {
                file: u.path.clone(),
                line: 0,
                what: format!("symbol {i} has no in-file path (the facts break a rule)"),
            })?;
            let len = base_q.len() + 2 + in_file.len();
            if len > MAX_QPATH_BYTES {
                return Err(LinkError {
                    file: u.path.clone(),
                    line: line_of_starts(&u.line_starts, s.span.start),
                    what: format!(
                        "a qualified name is too long ({len} bytes, limit {MAX_QPATH_BYTES})"
                    ),
                });
            }
            // A long name is charged past its first `ITEM_COST` bytes (the
            // graph holds it more than once while it is made).
            let symbol = if again { 3 * ITEM_COST + len } else { 0 };
            self.charge(symbol + 4 * len.saturating_sub(ITEM_COST));
            self.within_budget(&u.path)?;
            let mut qpath = base_q.clone();
            if !qpath.is_empty() {
                qpath.extend_from_slice(b"::");
            }
            qpath.extend_from_slice(&in_file);
            let parent = match s.parent {
                Some(p) => local.get(p as usize).copied(),
                None => Some(module),
            };
            let g = GSym {
                id: symbol_id(&root, &qpath, s.kind),
                kind: s.kind,
                krate,
                qpath,
                name: s.name.clone(),
                unit,
                span: s.span,
                parent,
                visibility: s.visibility,
            };
            local.push(self.new_sym(g));
        }
        self.placements.push(Placement {
            krate,
            unit,
            module,
            local: local.clone(),
        });
        // Out-of-line modules.
        for d in &facts.modules {
            if d.inline {
                if d.path_attr != PathAttr::None {
                    let s = &facts.symbols[d.symbol as usize];
                    let line = line_of_starts(&u.line_starts, s.span.start);
                    let name = s.name.clone();
                    self.hole(
                        unit,
                        line,
                        HoleKind::PathAttribute,
                        format!(
                            "a #[path] attribute on the inline module {} is not followed; the modules declared inside it are looked for without it",
                            String::from_utf8_lossy(&name)
                        ),
                        vec![name],
                    );
                }
                continue;
            }
            let s = &facts.symbols[d.symbol as usize];
            let line = line_of_starts(&u.line_starts, s.span.start);
            let name = s.name.clone();
            let gsym = local[d.symbol as usize];
            // The inline modules around the declaration, outermost first.
            let mut inline_names: Vec<Vec<u8>> = Vec::new();
            let mut at = s.parent;
            let mut inside_non_module = false;
            while let Some(pi) = at {
                let ps = &facts.symbols[pi as usize];
                if ps.kind != SymbolKind::Module {
                    inside_non_module = true;
                    break;
                }
                inline_names.push(strip_raw(&ps.name).to_vec());
                at = ps.parent;
            }
            inline_names.reverse();
            let name_text = String::from_utf8_lossy(strip_raw(&name)).into_owned();
            if inside_non_module {
                self.without_file.insert(gsym);
                self.hole(
                    unit,
                    line,
                    HoleKind::ModuleFile,
                    format!("the module {name_text} is declared out of line inside an item that is not a module; its file is not looked for"),
                    vec![name.clone()],
                );
                continue;
            }
            let file_path = &u.path;
            let (target, child_dir) = match &d.path_attr {
                PathAttr::Unreadable => {
                    self.without_file.insert(gsym);
                    self.hole(
                        unit,
                        line,
                        HoleKind::PathAttribute,
                        format!("the #[path] attribute of the module {name_text} is not one `path = \"literal\"`; its file is not looked for"),
                        vec![name.clone()],
                    );
                    continue;
                }
                PathAttr::Path(v) => {
                    if !inline_names.is_empty() {
                        self.without_file.insert(gsym);
                        self.hole(
                            unit,
                            line,
                            HoleKind::PathAttribute,
                            format!("the #[path] attribute of the module {name_text} sits inside an inline module; this step does not follow it"),
                            vec![name.clone()],
                        );
                        continue;
                    }
                    let rel = String::from_utf8_lossy(v).into_owned();
                    match crate::manifest::normalize(&join_dir(dir_of(file_path), &rel)) {
                        Some(t) => {
                            let cd = dir_of(&t).to_string();
                            (vec![t], cd)
                        }
                        None => {
                            self.without_file.insert(gsym);
                            self.hole(
                                unit,
                                line,
                                HoleKind::PathAttribute,
                                format!("the #[path] of the module {name_text} climbs above the repository root"),
                                vec![name.clone()],
                            );
                            continue;
                        }
                    }
                }
                PathAttr::None => {
                    let mut dir = mod_dir.clone();
                    for n in &inline_names {
                        dir = join_dir(&dir, &String::from_utf8_lossy(n));
                    }
                    let a = join_dir(&dir, &format!("{name_text}.rs"));
                    let b = join_dir(&dir, &format!("{name_text}/mod.rs"));
                    (vec![a, b], join_dir(&dir, &name_text))
                }
            };
            let found: Vec<usize> = target.iter().filter_map(|t| self.unit_index(t)).collect();
            match found.as_slice() {
                [child] => {
                    let child = *child;
                    let cpath = &units[child].path;
                    let cdir = if d.path_attr != PathAttr::None || cpath.ends_with("/mod.rs") {
                        dir_of(cpath).to_string()
                    } else {
                        child_dir
                    };
                    self.place(krate, child, gsym, cdir, depth + 1)?;
                }
                [] => {
                    self.without_file.insert(gsym);
                    self.hole(
                        unit,
                        line,
                        HoleKind::ModuleFile,
                        format!(
                            "the file of the module {name_text} is not in the manifest (looked for {})",
                            target.join(" and ")
                        ),
                        vec![name.clone()],
                    );
                }
                _ => {
                    self.without_file.insert(gsym);
                    self.hole(
                        unit,
                        line,
                        HoleKind::ModuleFile,
                        format!(
                            "the module {name_text} has two files ({}); cargo refuses this",
                            target.join(" and ")
                        ),
                        vec![name.clone()],
                    );
                }
            }
        }
        Ok(())
    }

    fn unit_index(&self, path: &str) -> Option<usize> {
        self.units
            .binary_search_by(|u| u.path.as_str().cmp(path))
            .ok()
    }

    fn module_of(&self, s: usize) -> usize {
        let mut at = s;
        loop {
            if self.syms[at].kind == SymbolKind::Module {
                return at;
            }
            match self.syms[at].parent {
                Some(p) => at = p,
                None => return at,
            }
        }
    }

    fn hop_of(&self, import: usize) -> Hop {
        let im = &self.imports[import];
        let p = &self.placements[im.placement];
        Hop {
            unit: p.unit as u32,
            span: self.units[p.unit].facts.references[im.reference].span,
        }
    }

    fn resolve_import(&mut self, i: usize) -> Res {
        match &self.imp_state[i] {
            ImpState::Done(r, height) if self.depth + height <= MAX_DEPTH => {
                let (r, height) = (r.clone(), *height);
                self.reached(height);
                self.copied(&r);
                return r;
            }
            ImpState::Visiting => return Res::Fail(Reason::ImportCycle),
            ImpState::Done(..) | ImpState::Todo => {}
        }
        self.charge(STEP_COST);
        if self.depth >= MAX_DEPTH || self.spent > LINK_BUDGET {
            self.cuts.push(DEEP);
            return Res::Fail(Reason::ReexportDepth);
        }
        let outer = self.enter();
        self.imp_state[i] = ImpState::Visiting;
        let mark = self.cuts.len();
        let im = &self.imports[i];
        let scope = im.scope;
        let krate = self.placements[im.placement].krate;
        let path = im.path.clone();
        let mut segs = path.segments.clone();
        if segs.len() > 1 && segs.last().is_some_and(|s| s == b"self") {
            segs.pop();
        }
        let res = self.resolve_segments(scope, krate, &segs, path.global, false);
        let hop = self.hop_of(i);
        let res = match res {
            Res::Syms(cands) => {
                let cands: Vec<Cand> = cands
                    .into_iter()
                    .map(|c| prefixed(Some(hop), &[], c))
                    .collect();
                if cands.iter().all(|c| c.via.len() > REEXPORT_DEPTH) {
                    Res::Fail(Reason::ReexportDepth)
                } else {
                    Res::Syms(
                        cands
                            .into_iter()
                            .filter(|c| c.via.len() <= REEXPORT_DEPTH)
                            .collect(),
                    )
                }
            }
            other => other,
        };
        // An import never resolves through itself: a cut naming only `i` is
        // that rule, and the result stands. A cut naming another import in
        // flight leaves the result open, so it is computed again later.
        let height = self.leave(outer);
        if self.cuts[mark..].iter().all(|&c| c == i) {
            self.cuts.truncate(mark);
            self.imp_state[i] = ImpState::Done(res.clone(), height);
        } else {
            self.keep_cuts(mark, Some(i));
            self.imp_state[i] = ImpState::Todo;
        }
        self.settle();
        res
    }

    /// One level further down; what `leave` needs to come back.
    fn enter(&mut self) -> usize {
        self.depth += 1;
        std::mem::replace(&mut self.deepest, self.depth)
    }

    /// Back up one level: how many levels the lookup that ends here took.
    fn leave(&mut self, outer: usize) -> usize {
        self.depth -= 1;
        let height = self.deepest - self.depth;
        self.deepest = self.deepest.max(outer);
        height
    }

    /// A remembered answer that went `height` levels down was used here.
    fn reached(&mut self, height: usize) {
        self.deepest = self.deepest.max(self.depth + height);
    }

    /// Once the first lookup has its answer, nothing is half found.
    fn settle(&mut self) {
        if self.depth == 0 && self.member_active.is_empty() {
            self.cuts.clear();
            self.open_members.clear();
        }
    }

    /// Whether a result found across `cuts` still holds: every import it
    /// was cut at is still being resolved.
    fn stands(&self, cuts: &[usize]) -> bool {
        cuts.iter()
            .all(|&c| c >= DEEP || matches!(self.imp_state[c], ImpState::Visiting))
    }

    /// A remembered answer is copied out each time it is met.
    fn copied(&mut self, r: &Res) {
        if let Res::Syms(c) = r {
            self.charge(cost_of(c));
        }
    }

    fn copied_member(&mut self, m: &Member) {
        if let Some(r) = &m.0 {
            self.copied(r);
        }
    }

    /// Keeps the cuts made since `mark`, once each, less `own`.
    fn keep_cuts(&mut self, mark: usize, own: Option<usize>) {
        let mut tail: Vec<usize> = self.cuts[mark..]
            .iter()
            .copied()
            .filter(|&c| Some(c) != own)
            .collect();
        tail.sort_unstable();
        tail.dedup();
        self.cuts.truncate(mark);
        self.cuts.extend(tail);
    }

    /// Whether import `i` is being resolved now; if so the lookup that
    /// reached it skips it and records the cut.
    fn in_flight(&mut self, i: usize) -> bool {
        if matches!(self.imp_state[i], ImpState::Visiting) {
            self.cuts.push(i);
            true
        } else {
            false
        }
    }

    /// The names of scope `scope` (a module, or a function's body): `None`
    /// when the name is not bound there. The flag says an external glob is
    /// in this scope.
    fn scope_member(&mut self, scope: usize, name: &[u8]) -> Member {
        // What is under way is a lookup of the name itself; what is
        // remembered without a cut is one for all names no scope binds.
        let asked = (scope, name.to_vec());
        let key = if self.bound.contains(name) {
            asked.clone()
        } else {
            (scope, UNBOUND.to_vec())
        };
        self.charge(STEP_COST);
        let room = MAX_DEPTH - self.depth.min(MAX_DEPTH);
        if let Some((r, height)) = self.member_memo.get(&key).filter(|x| x.1 <= room) {
            let (r, height) = (r.clone(), *height);
            self.reached(height);
            self.copied_member(&r);
            return r;
        }
        let open = self.open_members.get(&asked);
        if let Some((r, cuts, height)) = open.filter(|x| x.2 <= room && self.stands(&x.1)) {
            let (r, height) = (r.clone(), *height);
            self.cuts.extend_from_slice(cuts);
            self.reached(height);
            self.copied_member(&r);
            return r;
        }
        if self.depth >= MAX_DEPTH || self.spent > LINK_BUDGET {
            self.cuts.push(DEEP);
            return (Some(Res::Fail(Reason::ReexportDepth)), false);
        }
        if !self.member_active.insert(asked.clone()) {
            self.cuts.push(usize::MAX);
            return (None, false);
        }
        let outer = self.enter();
        let mark = self.cuts.len();
        let out = self.scope_member_uncached(scope, &asked.1);
        let height = self.leave(outer);
        self.member_active.remove(&asked);
        if let Some(Res::Syms(c)) = &out.0 {
            self.charge(cost_of(c));
        }
        if self.cuts.len() == mark {
            self.member_memo.insert(key, (out.clone(), height));
        } else {
            self.keep_cuts(mark, None);
            let cuts = self.cuts[mark..].to_vec();
            self.open_members.insert(asked, (out.clone(), cuts, height));
        }
        self.settle();
        out
    }

    /// Whether `scope` itself binds `name`, leaving its globs aside.
    fn binds(&self, scope: usize, name: &[u8]) -> bool {
        let key = (scope, name.to_vec());
        let krate = self.syms[scope].krate;
        self.children.contains_key(&key)
            || self.named.contains_key(&key)
            || (self.crates[krate].root_module == scope
                && self.exported_macros.contains_key(&(krate, key.1)))
    }

    fn scope_member_uncached(&mut self, scope: usize, name: &[u8]) -> (Option<Res>, bool) {
        let mut cands: Vec<Cand> = Vec::new();
        if let Some(items) = self.children.get(&(scope, name.to_vec())) {
            cands.extend(items.iter().map(|&s| Cand {
                sym: s,
                via: Vec::new(),
            }));
        }
        let krate = self.syms[scope].krate;
        if self.crates[krate].root_module == scope {
            if let Some(ms) = self.exported_macros.get(&(krate, name.to_vec())) {
                cands.extend(ms.iter().map(|&s| Cand {
                    sym: s,
                    via: Vec::new(),
                }));
            }
        }
        let mut external = false;
        let mut fail: Option<Reason> = None;
        let named = self
            .named
            .get(&(scope, name.to_vec()))
            .cloned()
            .unwrap_or_default();
        self.charge(STEP_COST * named.len());
        for i in named {
            if self.in_flight(i) {
                continue;
            }
            match self.resolve_import(i) {
                Res::Syms(c) => cands.extend(c),
                Res::External => external = true,
                Res::Fail(r) => fail = fail.or(Some(r)),
            }
        }
        if !cands.is_empty() {
            return (Some(Res::Syms(join_cands(cands))), false);
        }
        if external {
            return (Some(Res::External), false);
        }
        if let Some(r) = fail {
            return (Some(Res::Fail(r)), false);
        }
        let globs = self.globs.get(&scope).cloned().unwrap_or_default();
        let mut ext_glob = false;
        let mut glob_fail: Option<Reason> = None;
        for g in globs {
            self.charge(STEP_COST);
            if self.in_flight(g) {
                continue;
            }
            match self.resolve_import(g) {
                Res::External => ext_glob = true,
                Res::Fail(r) => glob_fail = glob_fail.or(Some(r)),
                Res::Syms(targets) => {
                    for t in targets {
                        // One name may be many modules, and one glob of it
                        // many targets.
                        self.charge(STEP_COST);
                        if self.spent > LINK_BUDGET {
                            break;
                        }
                        match self.syms[t.sym].kind {
                            // A module with no globs that does not
                            // bind the name has nothing to say.
                            SymbolKind::Module
                                if !self.globs.contains_key(&t.sym) && !self.binds(t.sym, name) => {
                            }
                            SymbolKind::Module => {
                                let (r, eg) = self.scope_member(t.sym, name);
                                ext_glob |= eg;
                                match r {
                                    Some(Res::Syms(c)) => cands
                                        .extend(c.into_iter().map(|c| prefixed(None, &t.via, c))),
                                    Some(Res::External) => external = true,
                                    Some(Res::Fail(r)) => glob_fail = glob_fail.or(Some(r)),
                                    None => {}
                                }
                            }
                            SymbolKind::Enum => {
                                if let Some(vs) = self.children.get(&(t.sym, name.to_vec())) {
                                    for &v in vs {
                                        if self.syms[v].kind == SymbolKind::Variant {
                                            cands.push(Cand {
                                                sym: v,
                                                via: t.via.clone(),
                                            });
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        let cands: Vec<Cand> = cands
            .into_iter()
            .filter(|c| c.via.len() <= REEXPORT_DEPTH)
            .collect();
        if !cands.is_empty() {
            return (Some(Res::Syms(join_cands(cands))), ext_glob);
        }
        if external {
            return (Some(Res::External), ext_glob);
        }
        // A glob whose target did not resolve, or a module reached by a glob
        // where the name is bound but did not resolve: the name may be
        // there, so the lookup fails with that reason rather than missing.
        if let Some(r) = glob_fail {
            return (Some(Res::Fail(r)), ext_glob);
        }
        (None, ext_glob)
    }

    fn extern_lookup(&self, krate: usize, name: &[u8]) -> Option<Res> {
        let n = std::str::from_utf8(name).ok()?;
        if STD_ROOTS.contains(&n) {
            return Some(Res::External);
        }
        match self.crates[krate].prelude.get(n)? {
            Extern::Outside => Some(Res::External),
            Extern::Member(pkg) => Some(match self.libs.get(pkg) {
                Some(&root) => Res::Syms(vec![Cand {
                    sym: root,
                    via: Vec::new(),
                }]),
                None => Res::Fail(Reason::NoSuchName),
            }),
        }
    }

    fn lexical(&mut self, e: usize, krate: usize, name: &[u8]) -> Res {
        let mut at = Some(e);
        let mut ext_glob = false;
        let mut macro_scope = false;
        while let Some(a) = at {
            let k = self.syms[a].kind;
            if matches!(
                k,
                SymbolKind::Module | SymbolKind::Function | SymbolKind::Const | SymbolKind::Static
            ) {
                let (r, eg) = self.scope_member(a, name);
                ext_glob |= eg;
                if let Some(r) = r {
                    return r;
                }
                if k == SymbolKind::Module {
                    macro_scope = self.macro_modules.contains(&a);
                    break;
                }
            }
            at = self.syms[a].parent;
        }
        if let Some(r) = self.extern_lookup(krate, name) {
            return r;
        }
        if std::str::from_utf8(name).is_ok_and(|n| STD_PRELUDE.contains(&n)) {
            return Res::External;
        }
        Res::Fail(if macro_scope {
            Reason::MacroInScope
        } else if ext_glob {
            Reason::ExternalGlobInScope
        } else {
            Reason::NoSuchName
        })
    }

    fn self_type(&self, e: usize) -> Res {
        let mut at = Some(e);
        while let Some(a) = at {
            match self.syms[a].kind {
                SymbolKind::Impl => {
                    return match self.impl_self.get(&a) {
                        Some(Res::Syms(c)) if c.len() == 1 => Res::Syms(c.clone()),
                        Some(Res::External) => Res::External,
                        _ => Res::Fail(Reason::SelfNotResolved),
                    }
                }
                SymbolKind::Trait | SymbolKind::Enum | SymbolKind::Struct => {
                    return Res::Syms(vec![Cand {
                        sym: a,
                        via: Vec::new(),
                    }])
                }
                SymbolKind::Module => break,
                _ => {}
            }
            at = self.syms[a].parent;
        }
        Res::Fail(Reason::SelfNotResolved)
    }

    fn assoc(&mut self, t: usize, name: &[u8]) -> Res {
        if !self.impls_ready {
            return Res::Fail(Reason::AssocNotFound);
        }
        let impls = self.impls_of.get(&t).cloned().unwrap_or_default();
        self.charge(STEP_COST * impls.len().saturating_sub(1));
        let mut cands = Vec::new();
        for i in &impls {
            if let Some(items) = self.children.get(&(*i, name.to_vec())) {
                cands.extend(items.iter().map(|&s| Cand {
                    sym: s,
                    via: Vec::new(),
                }));
            }
        }
        if cands.is_empty() {
            let mut traits: Vec<usize> = impls
                .iter()
                .filter_map(|i| self.impl_trait.get(i).copied())
                .collect();
            traits.sort_unstable();
            traits.dedup();
            for tr in traits {
                if let Some(items) = self.children.get(&(tr, name.to_vec())) {
                    cands.extend(items.iter().map(|&s| Cand {
                        sym: s,
                        via: Vec::new(),
                    }));
                }
            }
        }
        if cands.is_empty() {
            Res::Fail(Reason::AssocNotFound)
        } else {
            Res::Syms(join_cands(cands))
        }
    }

    fn member_of(&mut self, s: usize, seg: &[u8]) -> Res {
        match self.syms[s].kind {
            SymbolKind::Module => {
                let (r, eg) = self.scope_member(s, seg);
                match r {
                    Some(r) => r,
                    None if self.without_file.contains(&s) => Res::Fail(Reason::ModuleWithoutFile),
                    None if self.macro_modules.contains(&s) => Res::Fail(Reason::MacroInScope),
                    None if eg => Res::Fail(Reason::ExternalGlobInScope),
                    None => Res::Fail(Reason::NoSuchMember),
                }
            }
            SymbolKind::Enum => {
                let vs: Vec<usize> = self
                    .children
                    .get(&(s, seg.to_vec()))
                    .map(|v| {
                        v.iter()
                            .copied()
                            .filter(|&x| self.syms[x].kind == SymbolKind::Variant)
                            .collect()
                    })
                    .unwrap_or_default();
                if vs.is_empty() {
                    self.assoc(s, seg)
                } else {
                    Res::Syms(
                        vs.into_iter()
                            .map(|sym| Cand {
                                sym,
                                via: Vec::new(),
                            })
                            .collect(),
                    )
                }
            }
            SymbolKind::Struct => self.assoc(s, seg),
            SymbolKind::Trait => match self.children.get(&(s, seg.to_vec())) {
                Some(items) if !items.is_empty() => Res::Syms(
                    items
                        .iter()
                        .map(|&sym| Cand {
                            sym,
                            via: Vec::new(),
                        })
                        .collect(),
                ),
                _ => Res::Fail(Reason::AssocNotFound),
            },
            SymbolKind::TypeAlias => Res::Fail(Reason::ThroughTypeAlias),
            _ => Res::Fail(Reason::ThroughValue),
        }
    }

    fn step(&mut self, cur: Res, seg: &[u8]) -> Res {
        let cands = match cur {
            Res::Syms(c) => c,
            other => return other,
        };
        let typed: Vec<Cand> = cands
            .iter()
            .filter(|c| is_type_kind(self.syms[c.sym].kind))
            .cloned()
            .collect();
        let cands = if typed.is_empty() { cands } else { typed };
        let mut out = Vec::new();
        let mut external = false;
        let mut fail: Option<Reason> = None;
        for c in cands {
            self.charge(STEP_COST);
            if self.spent > LINK_BUDGET {
                return Res::Fail(Reason::ReexportDepth);
            }
            match self.member_of(c.sym, seg) {
                Res::Syms(r) => out.extend(r.into_iter().map(|x| prefixed(None, &c.via, x))),
                Res::External => external = true,
                Res::Fail(r) => fail = fail.or(Some(r)),
            }
        }
        if !out.is_empty() {
            Res::Syms(join_cands(out))
        } else if external {
            Res::External
        } else {
            Res::Fail(fail.unwrap_or(Reason::NoSuchMember))
        }
    }

    fn resolve_segments(
        &mut self,
        e: usize,
        krate: usize,
        segs: &[Vec<u8>],
        global: bool,
        qself: bool,
    ) -> Res {
        if qself && segs.len() == 1 {
            return Res::Fail(Reason::QualifiedSelf);
        }
        let Some(first) = segs.first() else {
            return Res::Fail(Reason::NoSuchName);
        };
        let mut rest = &segs[1..];
        // `self::super::..` is `super::..`.
        let first = if first == b"self" && rest.first().is_some_and(|s| s == b"super") {
            rest = &rest[1..];
            &segs[1]
        } else {
            first
        };
        let mut cur = if global {
            self.extern_lookup(krate, first)
                .unwrap_or(Res::Fail(Reason::NoSuchName))
        } else {
            match first.as_slice() {
                b"crate" => Res::Syms(vec![Cand {
                    sym: self.crates[krate].root_module,
                    via: Vec::new(),
                }]),
                b"self" => Res::Syms(vec![Cand {
                    sym: self.module_of(e),
                    via: Vec::new(),
                }]),
                b"super" => {
                    let mut m = self.module_of(e);
                    let mut ok = true;
                    let mut count = 1;
                    while rest.first().is_some_and(|s| s == b"super") {
                        count += 1;
                        rest = &rest[1..];
                    }
                    for _ in 0..count {
                        match self.syms[m].parent {
                            Some(p) => m = self.module_of(p),
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        Res::Syms(vec![Cand {
                            sym: m,
                            via: Vec::new(),
                        }])
                    } else {
                        Res::Fail(Reason::SuperAboveRoot)
                    }
                }
                b"Self" => self.self_type(e),
                _ => self.lexical(e, krate, first),
            }
        };
        for seg in rest {
            if seg == b"self" {
                continue;
            }
            cur = self.step(cur, seg);
        }
        match cur {
            Res::Syms(c) if c.iter().any(|x| x.via.len() > MAX_HOPS) => {
                Res::Fail(Reason::ReexportDepth)
            }
            other => other,
        }
    }

    fn narrow(&self, cands: Vec<Cand>, place: &Place) -> Vec<Cand> {
        let fit: Vec<Cand> = cands
            .iter()
            .filter(|c| place_admits(place, self.syms[c.sym].kind))
            .cloned()
            .collect();
        if fit.is_empty() {
            cands
        } else {
            fit
        }
    }
}

/// Links the units of a manifest into one graph. Fails loud, naming the
/// file and line, when the manifests or the module tree cannot be read; a
/// path that cannot be resolved is never a failure, it is a claimed link.
///
/// `c_family_not_read` is how many C-family paths the manifest lists that
/// are not among `units` (left out by `--rust-only`, or listed for a build
/// without the C-family parser): an ABI name can then not be said to have
/// no declaration.
pub fn link(
    ws: &Workspace,
    units: Vec<LinkUnit>,
    c_family_not_read: usize,
) -> Result<Linked, LinkError> {
    let mut all = units;
    all.sort_by(|a, b| a.path.cmp(&b.path));
    for w in all.windows(2) {
        if w[0].path == w[1].path {
            return Err(LinkError {
                file: w[0].path.clone(),
                line: 0,
                what: "the path appears twice in the manifest".to_string(),
            });
        }
    }
    // A C-family unit is linked wherever it lies; a Rust one only inside a
    // workspace member.
    let (inside, outside_units): (Vec<LinkUnit>, Vec<LinkUnit>) = all
        .into_iter()
        .partition(|u| u.facts.language == Language::CFamily || ws.package_of(&u.path).is_some());
    let outside: Vec<String> = outside_units.iter().map(|u| u.path.clone()).collect();
    let units = inside;
    for u in &units {
        if u.line_starts.first() != Some(&0) {
            return Err(LinkError {
                file: u.path.clone(),
                line: 0,
                what: "the line table does not start at 0".to_string(),
            });
        }
    }

    let mut lk = Linker {
        units: &units,
        syms: Vec::new(),
        placements: Vec::new(),
        crates: Vec::new(),
        libs: HashMap::new(),
        children: HashMap::new(),
        exported_macros: HashMap::new(),
        imports: Vec::new(),
        import_of: HashMap::new(),
        named: HashMap::new(),
        globs: HashMap::new(),
        imp_state: Vec::new(),
        member_memo: HashMap::new(),
        member_active: HashSet::new(),
        cuts: Vec::new(),
        open_members: HashMap::new(),
        depth: 0,
        deepest: 0,
        bound: HashSet::new(),
        placed_at: HashSet::new(),
        spent: 0,
        placed_units: vec![false; units.len()],
        without_file: HashSet::new(),
        macro_modules: HashSet::new(),
        impl_self: HashMap::new(),
        impls_of: HashMap::new(),
        impl_trait: HashMap::new(),
        impls_ready: false,
        by_name: HashMap::new(),
        holes: Vec::new(),
    };

    // Crates, sorted by root.
    let mut crate_specs = Vec::new();
    for pkg in &ws.packages {
        for t in &pkg.targets {
            let root = crate_root(pkg.name.as_bytes(), t.kind, t.name.as_bytes());
            crate_specs.push((root, pkg, t));
        }
    }
    crate_specs.sort_by(|a, b| a.0.cmp(&b.0));
    for w in crate_specs.windows(2) {
        if w[0].0 == w[1].0 {
            return Err(LinkError {
                file: format!("{}/Cargo.toml", w[0].1.dir),
                line: 0,
                what: format!(
                    "two targets give the crate root {}",
                    String::from_utf8_lossy(&w[0].0)
                ),
            });
        }
    }
    for (root, pkg, t) in &crate_specs {
        let root_unit = lk.unit_index(&t.root).ok_or_else(|| LinkError {
            file: t.root.clone(),
            line: 0,
            what: format!(
                "the root file of the {} target {} of {} is not a unit of the manifest",
                t.kind.name(),
                t.name,
                pkg.name
            ),
        })?;
        let byte_len = u32::try_from(units[root_unit].facts.byte_len).unwrap_or(u32::MAX);
        let krate = lk.crates.len();
        let module = lk.new_sym(GSym {
            id: symbol_id(root, b"", SymbolKind::Module),
            kind: SymbolKind::Module,
            krate,
            qpath: Vec::new(),
            name: Vec::new(),
            unit: root_unit,
            span: Span {
                start: 0,
                end: byte_len,
            },
            parent: None,
            visibility: Visibility::Public,
        });
        let prelude = ws.extern_prelude(pkg, t.kind);
        lk.charge(ITEM_COST + root.len() + prelude.len() * ITEM_COST);
        lk.within_budget(&t.root)?;
        if t.kind == TargetKind::Lib {
            lk.libs.entry(pkg.name.clone()).or_insert(module);
        }
        lk.crates.push(CrateInfo {
            root: root.clone(),
            package: pkg.name.clone(),
            kind: t.kind,
            target: t.name.clone(),
            root_unit,
            root_module: module,
            prelude,
        });
    }
    for k in 0..lk.crates.len() {
        let unit = lk.crates[k].root_unit;
        let module = lk.crates[k].root_module;
        let dir = dir_of(&units[unit].path).to_string();
        lk.place(k, unit, module, dir, 0)?;
    }

    // The C family: one crate for each unit, floored and refused ones
    // too (an include needs a symbol to name), and the symbols of the units
    // that parsed clean.
    let mut c_module: Vec<Option<usize>> = vec![None; units.len()];
    for (ui, u) in units.iter().enumerate() {
        if u.facts.language != Language::CFamily {
            continue;
        }
        let root = crate_root(C_FAMILY_PACKAGE, TargetKind::CFile, u.path.as_bytes());
        if root.len() > MAX_NAME_BYTES {
            return Err(LinkError {
                file: u.path.clone(),
                line: 0,
                what: format!(
                    "the path is too long to name a C-family crate ({} bytes with its prefix, limit {MAX_NAME_BYTES})",
                    root.len()
                ),
            });
        }
        let krate = lk.crates.len();
        let module = lk.new_sym(GSym {
            id: symbol_id(&root, b"", SymbolKind::Module),
            kind: SymbolKind::Module,
            krate,
            qpath: Vec::new(),
            name: Vec::new(),
            unit: ui,
            span: Span {
                start: 0,
                end: u32::try_from(u.facts.byte_len).unwrap_or(u32::MAX),
            },
            parent: None,
            visibility: Visibility::Public,
        });
        lk.crates.push(CrateInfo {
            root,
            package: String::from_utf8_lossy(C_FAMILY_PACKAGE).into_owned(),
            kind: TargetKind::CFile,
            target: u.path.clone(),
            root_unit: ui,
            root_module: module,
            prelude: BTreeMap::new(),
        });
        c_module[ui] = Some(module);
        if u.facts.status == ParseStatus::Parsed && u.facts.file_floor().is_none() {
            lk.place(krate, ui, module, String::new(), 0)?;
        }
    }

    // Unit standings and the file holes of the facts.
    let mut placed = vec![false; units.len()];
    for p in &lk.placements {
        placed[p.unit] = true;
    }
    let mut standings = Vec::with_capacity(units.len());
    for (ui, u) in units.iter().enumerate() {
        let standing = match &u.facts.status {
            ParseStatus::Refused { line, reason } => {
                lk.hole(
                    ui,
                    *line,
                    HoleKind::RefusedFile,
                    format!(
                        "the parser refused the file: {}",
                        String::from_utf8_lossy(reason)
                    ),
                    Vec::new(),
                );
                UnitStanding::Refused
            }
            ParseStatus::Parsed if u.facts.file_floor().is_some() => {
                let mut names: Vec<Vec<u8>> = Vec::new();
                let mut detail = String::new();
                let mut line = 1;
                if let Some(h) = u.facts.file_floor() {
                    for c in &h.claimed {
                        names.extend(c.path.segments.iter().cloned());
                    }
                    if let UnitHoleKind::FileFloor {
                        reason,
                        at,
                        errors,
                        missing,
                    } = &h.kind
                    {
                        line = line_of_starts(&u.line_starts, at.start);
                        detail = format!(
                            "kept at file level: {} (first at byte {}; {errors} error and {missing} missing nodes); no symbol of this file is known, only the identifiers it writes",
                            reason.text(),
                            at.start
                        );
                    }
                }
                lk.hole(ui, line, HoleKind::FlooredFile, detail, names);
                UnitStanding::Floored
            }
            ParseStatus::Parsed if placed[ui] => UnitStanding::Placed,
            ParseStatus::Parsed => {
                let mut names: Vec<Vec<u8>> = Vec::new();
                for r in &u.facts.references {
                    names.extend(r.path.segments.iter().cloned());
                }
                for h in &u.facts.holes {
                    for c in &h.claimed {
                        names.extend(c.path.segments.iter().cloned());
                    }
                }
                lk.hole(
                    ui,
                    1,
                    HoleKind::UnplacedFile,
                    "no module declaration of any crate reaches this file; its paths are not resolved".to_string(),
                    names,
                );
                UnitStanding::Unplaced
            }
        };
        standings.push(standing);
        for h in &u.facts.holes {
            let UnitHoleKind::MacroCall { path } = &h.kind else {
                // The file floor is one hole of the whole unit, made above;
                // a linkage guard is a fact of its unit and no hole of the
                // graph (nothing in its lines is a name).
                continue;
            };
            let mut names: Vec<Vec<u8>> = path.segments.clone();
            for c in &h.claimed {
                names.extend(c.path.segments.iter().cloned());
            }
            let line = line_of_starts(&u.line_starts, h.span.start);
            lk.hole(
                ui,
                line,
                HoleKind::MacroCall,
                format!("the macro call {}! is not looked into", path.text()),
                names,
            );
        }
    }

    // Modules with an item-level macro call: a name missing there may be
    // one the macro defines.
    for p in &lk.placements {
        for h in &units[p.unit].facts.holes {
            let at = h.enclosing.map_or(p.module, |e| p.local[e as usize]);
            if lk.syms[at].kind == SymbolKind::Module {
                lk.macro_modules.insert(at);
            }
        }
    }

    // Name indexes.
    for (i, s) in lk.syms.iter().enumerate() {
        if let Some(p) = s.parent {
            if s.kind != SymbolKind::Impl {
                lk.children.entry((p, s.name.clone())).or_default().push(i);
            }
        }
        if s.kind == SymbolKind::MacroDef && s.visibility == Visibility::Public {
            lk.exported_macros
                .entry((s.krate, s.name.clone()))
                .or_default()
                .push(i);
        }
        if s.kind == SymbolKind::Function {
            if let Some(p) = s.parent {
                if matches!(lk.syms[p].kind, SymbolKind::Impl | SymbolKind::Trait) {
                    *lk.by_name.entry(s.name.clone()).or_insert(0) += 1;
                }
            }
        }
    }
    for (pi, p) in lk.placements.iter().enumerate() {
        for (ri, r) in units[p.unit].facts.references.iter().enumerate() {
            let Place::Import { alias, glob } = &r.place else {
                continue;
            };
            let scope = r.enclosing.map_or(p.module, |e| p.local[e as usize]);
            let binds = if *glob {
                None
            } else {
                match alias {
                    Some(a) if a == b"_" => None,
                    Some(a) => Some(a.clone()),
                    None => {
                        let segs = &r.path.segments;
                        match segs.as_slice() {
                            [.., prev, last] if last == b"self" => Some(prev.clone()),
                            [.., last] => Some(last.clone()),
                            [] => None,
                        }
                    }
                }
            };
            let idx = lk.imports.len();
            lk.imports.push(Import {
                placement: pi,
                reference: ri,
                scope,
                path: r.path.clone(),
            });
            lk.import_of.insert((pi, ri), idx);
            if *glob {
                lk.globs.entry(scope).or_default().push(idx);
            } else if let Some(b) = binds {
                lk.named.entry((scope, b)).or_default().push(idx);
            }
        }
    }
    lk.imp_state = vec![ImpState::Todo; lk.imports.len()];
    lk.bound = lk
        .children
        .keys()
        .chain(lk.named.keys())
        .map(|k| k.1.clone())
        .chain(lk.exported_macros.keys().map(|k| k.1.clone()))
        .collect();

    // Impl self types and traits first.
    for pi in 0..lk.placements.len() {
        let unit = lk.placements[pi].unit;
        let krate = lk.placements[pi].krate;
        for r in &units[unit].facts.references {
            let is_self = r.place == Place::ImplSelf;
            if !(is_self || r.place == Place::ImplTrait) {
                continue;
            }
            let Some(e) = r.enclosing else { continue };
            let imp = lk.placements[pi].local[e as usize];
            if lk.syms[imp].kind != SymbolKind::Impl {
                continue;
            }
            let res =
                lk.resolve_segments(imp, krate, &r.path.segments, r.path.global, r.path.qself);
            lk.within_budget(&units[unit].path)?;
            let res = match res {
                Res::Syms(c) => Res::Syms(lk.narrow(c, &r.place)),
                other => other,
            };
            if is_self {
                if let Res::Syms(c) = &res {
                    if c.len() == 1 {
                        lk.impls_of.entry(c[0].sym).or_default().push(imp);
                    }
                }
                lk.impl_self.insert(imp, res);
            } else if let Res::Syms(c) = &res {
                if c.len() == 1 {
                    lk.impl_trait.insert(imp, c[0].sym);
                }
            }
        }
    }
    for v in lk.impls_of.values_mut() {
        v.sort_unstable();
        v.dedup();
    }
    lk.impls_ready = true;
    // What was looked up while associated items could not be followed is
    // looked up again.
    lk.member_memo.clear();
    lk.cuts.clear();
    lk.imp_state = vec![ImpState::Todo; lk.imports.len()];

    // The C-family units by the last component of their path, for the
    // includes.
    let mut c_by_base: HashMap<Vec<u8>, Vec<usize>> = HashMap::new();
    for (ui, u) in units.iter().enumerate() {
        if c_module[ui].is_some() {
            let base = u.path.rsplit('/').next().unwrap_or(&u.path);
            c_by_base
                .entry(base.as_bytes().to_vec())
                .or_default()
                .push(ui);
        }
    }

    // References and matches.
    let mut proven: Vec<(LinkKind, bool, usize, usize, Site, Vec<Hop>)> = Vec::new();
    let mut claimed: Vec<(LinkKind, bool, usize, Site, CodePath, Claim)> = Vec::new();
    for pi in 0..lk.placements.len() {
        let unit = lk.placements[pi].unit;
        let krate = lk.placements[pi].krate;
        let module = lk.placements[pi].module;
        let facts = &units[unit].facts;
        let mut outcomes: Vec<Outcome> = Vec::with_capacity(facts.references.len());
        for (ri, r) in facts.references.iter().enumerate() {
            let from = r
                .enclosing
                .map_or(module, |e| lk.placements[pi].local[e as usize]);
            let site = lk.site(unit, r.span);
            if let Place::Include { form } = &r.place {
                let written = segs_joined(&r.path.segments);
                let mut found: Vec<usize> = Vec::new();
                if !r.path.global && *form != IncludeForm::Computed {
                    let beside = join_dir(dir_of(&units[unit].path), &written);
                    if let Some(i) =
                        crate::manifest::normalize(&beside).and_then(|t| lk.unit_index(&t))
                    {
                        found.extend(c_module[i]);
                    }
                    let dotted = r.path.segments.iter().any(|s| s == b"." || s == b"..");
                    let last = r.path.segments.last().cloned().unwrap_or_default();
                    if !dotted {
                        let tail = format!("/{written}");
                        let named = c_by_base.get(&last).map_or(&[][..], Vec::as_slice);
                        lk.charge(STEP_COST * named.len().saturating_sub(1));
                        lk.within_budget(&units[unit].path)?;
                        for &i in named {
                            let p = &units[i].path;
                            if *p == written || p.ends_with(&tail) {
                                found.extend(c_module[i]);
                            }
                        }
                    }
                }
                found.sort_unstable();
                found.dedup();
                lk.charge(CAND_COST * found.len().saturating_sub(1));
                lk.within_budget(&units[unit].path)?;
                let claim = match (found.len(), form) {
                    (_, IncludeForm::Computed) => Claim::Unresolved(Reason::IncludeComputed),
                    (0, IncludeForm::Angle) => Claim::External,
                    (0, IncludeForm::Quote) => Claim::Unresolved(Reason::IncludeNoFile),
                    (1, _) => Claim::Unproven(found),
                    _ => Claim::Ambiguous(found),
                };
                claimed.push((LinkKind::Includes, false, from, site, r.path.clone(), claim));
                outcomes.push(Outcome::External);
                continue;
            }
            let (outcome, kind) = if r.place == Place::MethodCallName {
                let count = r
                    .path
                    .segments
                    .first()
                    .and_then(|n| lk.by_name.get(n).copied())
                    .unwrap_or(0);
                claimed.push((
                    LinkKind::Calls,
                    false,
                    from,
                    site,
                    r.path.clone(),
                    Claim::ByName(count),
                ));
                outcomes.push(Outcome::ByName);
                continue;
            } else {
                let res = match &r.place {
                    Place::Import { .. } => {
                        let i = lk.import_of.get(&(pi, ri)).copied();
                        match i {
                            Some(i) => lk.resolve_import(i),
                            None => Res::Fail(Reason::NoSuchName),
                        }
                    }
                    _ => lk.resolve_segments(
                        from,
                        krate,
                        &r.path.segments,
                        r.path.global,
                        r.path.qself,
                    ),
                };
                if let Res::Syms(c) = &res {
                    lk.charge(cost_of(c));
                }
                lk.within_budget(&units[unit].path)?;
                let outcome = match res {
                    Res::Syms(c) => {
                        let c = lk.narrow(c, &r.place);
                        let disjoint = c
                            .iter()
                            .try_fold(0u8, |seen, x| {
                                let ns = namespaces(lk.syms[x.sym].kind);
                                (seen & ns == 0).then_some(seen | ns)
                            })
                            .is_some();
                        if c.len() > 1 && disjoint && matches!(r.place, Place::Import { .. }) {
                            // One import, one name in each namespace: every
                            // target is imported. The first is the outcome,
                            // the rest proven here.
                            for x in &c[1..] {
                                proven.push((
                                    LinkKind::Imports,
                                    false,
                                    from,
                                    x.sym,
                                    site,
                                    x.via.clone(),
                                ));
                            }
                            Outcome::Proven(c[0].sym, c[0].via.clone())
                        } else if c.len() == 1 {
                            Outcome::Proven(c[0].sym, c[0].via.clone())
                        } else {
                            Outcome::Ambiguous(c.iter().map(|x| x.sym).collect())
                        }
                    }
                    Res::External => Outcome::External,
                    Res::Fail(reason) => Outcome::Unresolved(reason),
                };
                let kind = match &r.place {
                    Place::Import { .. } => LinkKind::Imports,
                    Place::ImplTrait => LinkKind::Implements,
                    Place::Expr => {
                        let fnish = |s: usize| {
                            matches!(lk.syms[s].kind, SymbolKind::Function | SymbolKind::ExternFn)
                        };
                        match &outcome {
                            Outcome::Proven(s, _) if fnish(*s) => LinkKind::Calls,
                            Outcome::Ambiguous(c) if c.iter().all(|s| fnish(*s)) => LinkKind::Calls,
                            _ => LinkKind::RefersTo,
                        }
                    }
                    _ => LinkKind::RefersTo,
                };
                (outcome, kind)
            };
            match &outcome {
                Outcome::Proven(to, via) => {
                    proven.push((kind, false, from, *to, site, via.clone()));
                }
                Outcome::Ambiguous(c) => claimed.push((
                    kind,
                    false,
                    from,
                    site,
                    r.path.clone(),
                    Claim::Ambiguous(c.clone()),
                )),
                Outcome::External => {
                    claimed.push((kind, false, from, site, r.path.clone(), Claim::External))
                }
                Outcome::Unresolved(reason) => claimed.push((
                    kind,
                    false,
                    from,
                    site,
                    r.path.clone(),
                    Claim::Unresolved(*reason),
                )),
                Outcome::ByName => {}
            }
            outcomes.push(outcome);
        }
        for m in &facts.matches {
            let from = m
                .enclosing
                .map_or(module, |e| lk.placements[pi].local[e as usize]);
            let site = lk.site(unit, m.span);
            let mut enums: BTreeMap<usize, Vec<Hop>> = BTreeMap::new();
            for &a in &m.arms {
                let r = &facts.references[a as usize];
                if let Outcome::Ambiguous(c) = &outcomes[a as usize] {
                    lk.charge(CAND_COST * c.len().saturating_sub(1));
                    lk.within_budget(&units[unit].path)?;
                }
                match &outcomes[a as usize] {
                    Outcome::Proven(s, via) => {
                        if lk.syms[*s].kind == SymbolKind::Variant {
                            if let Some(en) = lk.syms[*s].parent {
                                enums.entry(en).or_insert_with(|| via.clone());
                            }
                        }
                    }
                    Outcome::Ambiguous(c) => claimed.push((
                        LinkKind::MatchesOn,
                        m.catch_all,
                        from,
                        site,
                        r.path.clone(),
                        Claim::Ambiguous(c.clone()),
                    )),
                    Outcome::Unresolved(reason) => claimed.push((
                        LinkKind::MatchesOn,
                        m.catch_all,
                        from,
                        site,
                        r.path.clone(),
                        Claim::Unresolved(*reason),
                    )),
                    Outcome::External | Outcome::ByName => {}
                }
            }
            for (en, via) in enums {
                proven.push((LinkKind::MatchesOn, m.catch_all, from, en, site, via));
            }
        }
    }

    // The ABI: Rust `extern "C"` names against C-family declarations.
    // name -> (symbol, signature digest), ascending by symbol.
    let mut c_decl: HashMap<Vec<u8>, Vec<(usize, Digest32)>> = HashMap::new();
    for p in &lk.placements {
        let facts = &units[p.unit].facts;
        if facts.language != Language::CFamily {
            continue;
        }
        for a in &facts.abi {
            let Some(signature) = a.signature else {
                return Err(LinkError {
                    file: units[p.unit].path.clone(),
                    line: 0,
                    what: "a C-family ABI name carries no signature digest".to_string(),
                });
            };
            c_decl
                .entry(a.name.clone())
                .or_default()
                .push((p.local[a.symbol as usize], signature));
        }
    }
    for v in c_decl.values_mut() {
        v.sort_unstable();
        v.dedup();
    }
    // The C-family units that may declare a name nobody parsed: a refused
    // one may hold anything, a floored one what it writes, and a listed
    // path that was not read anything too.
    let mut refused_c = 0usize;
    let mut floored_writes: HashMap<Vec<u8>, usize> = HashMap::new();
    for u in units.iter() {
        if u.facts.language != Language::CFamily {
            continue;
        }
        if u.facts.status != ParseStatus::Parsed {
            refused_c += 1;
        } else if let Some(h) = u.facts.file_floor() {
            for c in &h.claimed {
                if let Some(n) = c.path.segments.first() {
                    *floored_writes.entry(n.clone()).or_insert(0) += 1;
                }
            }
        }
    }
    // The standing of a name, its candidates (every parsed function of the
    // name, ascending), and for a proven one the target and the others.
    struct AbiAnswer {
        standing: AbiStanding,
        candidates: Vec<usize>,
        target: Option<usize>,
        others: Vec<usize>,
    }
    let abi_class = |lk: &Linker<'_>, role: AbiRole, name: &[u8]| -> AbiAnswer {
        let unresolved = |reason| AbiAnswer {
            standing: AbiStanding::Unresolved(reason),
            candidates: Vec::new(),
            target: None,
            others: Vec::new(),
        };
        if role == AbiRole::RustUnreadable || name.len() > MAX_SEGMENT_BYTES {
            return unresolved(Reason::AbiNameUnreadable);
        }
        let decls = c_decl.get(name).map_or(&[][..], Vec::as_slice);
        let unparsed =
            floored_writes.get(name).copied().unwrap_or(0) + refused_c + c_family_not_read;
        let candidates: Vec<usize> = decls.iter().map(|d| d.0).collect();
        let Some(first) = decls.first() else {
            return unresolved(if c_family_not_read > 0 {
                Reason::AbiCFamilyNotRead
            } else if unparsed > 0 {
                Reason::AbiOnlyInFloored
            } else {
                Reason::AbiNoDeclaration
            });
        };
        let n = candidates.len() as u32;
        let answer = |standing| AbiAnswer {
            standing,
            candidates: candidates.clone(),
            target: None,
            others: Vec::new(),
        };
        if decls.iter().any(|d| d.1 != first.1) {
            return answer(AbiStanding::Ambiguous(n, AbiWhy::ConflictingDeclarations));
        }
        let definitions: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|&c| lk.syms[c].kind == SymbolKind::Function)
            .collect();
        if definitions.len() > 1 {
            return answer(AbiStanding::Ambiguous(n, AbiWhy::SeveralDefinitions));
        }
        if unparsed > 0 || candidates.len() - 1 > MAX_HOPS {
            return answer(AbiStanding::Unproven);
        }
        // The definition, else the first declaration by path and offset.
        let place = |c: usize| {
            let s = &lk.syms[c];
            (&units[s.unit].path, s.span.start, s.span.end)
        };
        let target = definitions.first().copied().or_else(|| {
            candidates
                .iter()
                .copied()
                .min_by(|&a, &b| place(a).cmp(&place(b)))
        });
        let mut others: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|c| Some(*c) != target)
            .collect();
        others.sort_by(|&a, &b| place(a).cmp(&place(b)));
        AbiAnswer {
            standing: AbiStanding::Proven,
            candidates: candidates.clone(),
            target,
            others,
        }
    };
    let mut abi_sites: Vec<AbiSite> = Vec::new();
    for pi in 0..lk.placements.len() {
        let unit = lk.placements[pi].unit;
        let facts = &units[unit].facts;
        if facts.language != Language::Rust {
            continue;
        }
        for a in &facts.abi {
            let from = lk.placements[pi].local[a.symbol as usize];
            let site = lk.site(unit, lk.syms[from].span);
            let answer = abi_class(&lk, a.role, &a.name);
            lk.charge(2 * CAND_COST * answer.candidates.len().saturating_sub(1));
            lk.within_budget(&units[unit].path)?;
            // The path of the claim: the name a linker sees, or the item's
            // own name when that one cannot be a path segment.
            let segment = if a.name.len() <= MAX_SEGMENT_BYTES {
                a.name.clone()
            } else {
                strip_raw(&lk.syms[from].name).to_vec()
            };
            let path = CodePath {
                global: false,
                qself: false,
                segments: vec![segment],
            };
            abi_sites.push(AbiSite {
                path: units[unit].path.clone(),
                line: site.line,
                name: a.name.clone(),
                role: a.role,
                standing: answer.standing.clone(),
            });
            let claim = match (answer.standing, answer.target) {
                (AbiStanding::Proven, Some(target)) => {
                    let via = answer
                        .others
                        .iter()
                        .map(|&o| Hop {
                            unit: lk.syms[o].unit as u32,
                            span: lk.syms[o].span,
                        })
                        .collect();
                    proven.push((LinkKind::Abi, false, from, target, site, via));
                    continue;
                }
                (AbiStanding::Unresolved(reason), _) => Claim::Unresolved(reason),
                (AbiStanding::Ambiguous(..), _) => Claim::Ambiguous(answer.candidates),
                (AbiStanding::Unproven | AbiStanding::Proven, _) => {
                    Claim::Unproven(answer.candidates)
                }
            };
            claimed.push((LinkKind::Abi, false, from, site, path, claim));
        }
    }
    abi_sites.sort();
    abi_sites.dedup();
    // The ABI names with no symbol in the graph.
    let mut abi_outside: Vec<AbiOutside> = Vec::new();
    let unplaced = units
        .iter()
        .enumerate()
        .filter(|(ui, u)| u.facts.language == Language::Rust && !placed[*ui])
        .map(|(_, u)| (u, true));
    for (u, unplaced) in outside_units.iter().map(|u| (u, false)).chain(unplaced) {
        for a in &u.facts.abi {
            let span = u.facts.symbols[a.symbol as usize].span;
            let answer = abi_class(&lk, a.role, &a.name);
            lk.charge(CAND_COST * answer.candidates.len().saturating_sub(1));
            lk.within_budget(&u.path)?;
            abi_outside.push(AbiOutside {
                path: u.path.clone(),
                line: line_of_starts(&u.line_starts, span.start),
                name: a.name.clone(),
                role: a.role,
                unplaced,
                standing: answer.standing,
            });
        }
    }
    abi_outside.sort();
    abi_outside.dedup();

    // Structural links.
    for (i, s) in lk.syms.iter().enumerate() {
        if let Some(p) = s.parent {
            let kind = if lk.syms[p].kind == SymbolKind::Module {
                LinkKind::Defines
            } else {
                LinkKind::Contains
            };
            proven.push((kind, false, p, i, lk.site(s.unit, s.span), Vec::new()));
        }
    }

    // Sort the crates by root (the C-family ones were added after the
    // cargo targets).
    let mut crate_order: Vec<usize> = (0..lk.crates.len()).collect();
    crate_order.sort_by(|&a, &b| lk.crates[a].root.cmp(&lk.crates[b].root));
    for w in crate_order.windows(2) {
        if lk.crates[w[0]].root == lk.crates[w[1]].root {
            return Err(LinkError {
                file: units[lk.crates[w[1]].root_unit].path.clone(),
                line: 0,
                what: format!(
                    "two crates have the root {}",
                    String::from_utf8_lossy(&lk.crates[w[0]].root)
                ),
            });
        }
    }
    let mut crate_new = vec![0u32; lk.crates.len()];
    for (new, &old) in crate_order.iter().enumerate() {
        crate_new[old] = new as u32;
    }

    // Sort the symbols into the canonical order.
    let mut gsyms: Vec<GraphSymbol> = lk
        .syms
        .iter()
        .map(|s| GraphSymbol {
            id: s.id,
            kind: s.kind,
            krate: crate_new[s.krate],
            qpath: s.qpath.clone(),
            unit: s.unit as u32,
            span: s.span,
            line: line_of_starts(&units[s.unit].line_starts, s.span.start),
            parent: s.parent.map(|p| p as u32),
        })
        .collect();
    let mut order: Vec<usize> = (0..gsyms.len()).collect();
    order.sort_by(|&a, &b| symbol_cmp(&gsyms[a], &gsyms[b]));
    for w in order.windows(2) {
        if symbol_cmp(&gsyms[w[0]], &gsyms[w[1]]) == std::cmp::Ordering::Equal {
            let s = &gsyms[w[0]];
            return Err(LinkError {
                file: units[s.unit as usize].path.clone(),
                line: s.line,
                what: format!(
                    "two placements give the symbol {} the same identity and span",
                    String::from_utf8_lossy(&s.qpath)
                ),
            });
        }
    }
    let mut new_of = vec![0u32; gsyms.len()];
    for (new, &old) in order.iter().enumerate() {
        new_of[old] = new as u32;
    }
    for s in &mut gsyms {
        s.parent = s.parent.map(|p| new_of[p as usize]);
    }
    let symbols: Vec<GraphSymbol> = order.iter().map(|&o| gsyms[o].clone()).collect();
    let mut proven_links: Vec<ProvenLink> = proven
        .into_iter()
        .map(|(kind, catch_all, from, to, site, via)| ProvenLink {
            kind,
            catch_all,
            from: new_of[from],
            to: new_of[to],
            site,
            via,
        })
        .collect();
    // Same symbol: two definitions with one identity.
    for w in 0..symbols.len() {
        let mut k = w + 1;
        if w > 0 && symbols[w - 1].id == symbols[w].id {
            continue;
        }
        while k < symbols.len() && symbols[k].id == symbols[w].id {
            let s = &symbols[k];
            proven_links.push(ProvenLink {
                kind: LinkKind::SameSymbol,
                catch_all: false,
                from: w as u32,
                to: k as u32,
                site: Site {
                    unit: s.unit,
                    span: s.span,
                    line: s.line,
                },
                via: Vec::new(),
            });
            k += 1;
        }
    }
    let mut keyed: Vec<(Vec<u8>, ProvenLink)> = proven_links
        .into_iter()
        .map(|l| (proven_bytes(&l), l))
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    keyed.dedup_by(|a, b| a.0 == b.0);
    let proven_links: Vec<ProvenLink> = keyed.into_iter().map(|(_, l)| l).collect();

    let mut claimed_links: Vec<(Vec<u8>, ClaimedLink)> = claimed
        .into_iter()
        .map(|(kind, catch_all, from, site, path, claim)| {
            let standing = match claim {
                Claim::Ambiguous(c) => {
                    let mut c: Vec<u32> = c.into_iter().map(|s| new_of[s]).collect();
                    c.sort_unstable();
                    c.dedup();
                    Standing::Ambiguous { candidates: c }
                }
                Claim::Unproven(c) => {
                    let mut c: Vec<u32> = c.into_iter().map(|s| new_of[s]).collect();
                    c.sort_unstable();
                    c.dedup();
                    Standing::Unproven { candidates: c }
                }
                Claim::ByName(candidates) => Standing::ByName { candidates },
                Claim::External => Standing::External,
                Claim::Unresolved(reason) => Standing::Unresolved { reason },
            };
            let l = ClaimedLink {
                kind,
                catch_all,
                from: new_of[from],
                site,
                path,
                standing,
            };
            (claimed_bytes(&l), l)
        })
        .collect();
    claimed_links.sort_by(|a, b| a.0.cmp(&b.0));
    claimed_links.dedup_by(|a, b| a.0 == b.0);
    let claimed_links: Vec<ClaimedLink> = claimed_links.into_iter().map(|(_, l)| l).collect();

    let mut holes: Vec<(Vec<u8>, FileHole)> =
        lk.holes.drain(..).map(|h| (hole_bytes(&h), h)).collect();
    holes.sort_by(|a, b| a.0.cmp(&b.0));
    holes.dedup_by(|a, b| a.0 == b.0);

    let graph = CodeGraph {
        units: units
            .iter()
            .zip(standings)
            .map(|(u, standing)| GraphUnit {
                path: u.path.as_bytes().to_vec(),
                file_key: u.facts.file_key,
                facts: u.facts_digest,
                byte_len: u.facts.byte_len,
                language: u.facts.language,
                standing,
            })
            .collect(),
        crates: crate_order
            .iter()
            .map(|&o| &lk.crates[o])
            .map(|c| GraphCrate {
                root: c.root.clone(),
                package: c.package.as_bytes().to_vec(),
                kind: c.kind,
                target: c.target.as_bytes().to_vec(),
                root_unit: c.root_unit as u32,
            })
            .collect(),
        symbols,
        proven: proven_links,
        claimed: claimed_links,
        holes: holes.into_iter().map(|(_, h)| h).collect(),
    };
    graph.check().map_err(|e| LinkError {
        file: "(graph)".to_string(),
        line: 0,
        what: format!("the graph breaks a rule of code_link (a bug of this crate): {e}"),
    })?;
    Ok(Linked {
        graph,
        outside,
        abi_sites,
        abi_outside,
    })
}

/// The digest of a graph: SHA-256 of `"om-code-graph-v2" 0x00` and its
/// encoding.
pub fn graph_digest(g: &CodeGraph) -> Result<Digest32, om_ir::OmError> {
    Ok(render::sha256(&crate::code_link::graph_digest_preimage(
        &g.encode()?,
    )))
}
