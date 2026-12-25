//! The parsed code graph as the harness sees it (packet CODE-4, R22 card
//! section 22, design D6 and D8): a port of typed queries, the facts they
//! answer with, the typed refusals, and a small in-memory graph that
//! implements the port.
//!
//! The harness does not parse and does not link. `om-code` does, and
//! `om-code` depends on this crate, so this crate cannot depend on it: the
//! harness reaches the graph through [`CodePort`], as it reaches a
//! workspace through [`super::workspace::WorkspacePort`]. The
//! implementation over `om-code`'s linked graph lives in `om-code`
//! (`om_code::port::LinkedCode`), and the `om-loop` binary of
//! `om-harness-model` builds it and wires it in. No JSON, no Python and no compiler is behind any answer: every answer
//! is a pure function of the bytes of the files the graph was built from.
//!
//! # What a port answers
//!
//! - [`CodePort::graph_digest`]: the digest of the linked graph.
//! - [`CodePort::file`]: one listed file: its file key, its length, and
//!   whether the graph holds symbols for it ([`FileLevel::Symbols`]) or
//!   only the file itself ([`FileLevel::FileOnly`], with the reason: the
//!   parser refused it, a C-family file kept at the file floor, a file no
//!   module declaration reaches, a file that is not code).
//! - [`CodePort::symbols_of`] and [`CodePort::symbol`]: the symbols of a
//!   file, each a [`SymbolFact`]: its in-file name, kind, byte span, line,
//!   surface digest and body digest, and the file key it was read under.
//!   A name may have several definitions (two `cfg` twins, two `impl`
//!   blocks of one type); all are answered, in span order.
//! - [`CodePort::seams`]: the sites that depend on a set of changed
//!   symbols, each a [`CodeSeam`] with its [`SeamClass`], in the classes
//!   `om-code` defines: HARD (a match on a changed enum with no catch-all
//!   arm), SOFT (one with a catch-all arm, or whose arm is ambiguous), USE
//!   (a proven reference), ABI (the other side of a proven `extern "C"`
//!   join) and FILE (the sound floor: a file where the graph cannot rule a
//!   dependency out).
//! - [`CodePort::outside_digest`]: the digest of a file's bytes outside a
//!   list of spans ([`outside_digest_of`]). This is how a change is proven
//!   to lie inside owned symbols: the bytes outside them did not move.
//! - [`CodePort::bytes`]: a listed file's bytes, as the graph was built
//!   from them (the merge splices a file two slices own symbols of).
//!
//! # What the FILE class holds (the widening rules)
//!
//! A port must answer a FILE seam, never nothing, for each of these:
//!
//! - a method call by the name of a method of a changed type, or of a
//!   changed method: a method call has no receiver type in a graph without
//!   type inference, so the call is neither proven to reach the changed
//!   symbol nor proven not to ([`method_names`] is the rule for which
//!   names);
//! - an unresolved link whose written path names the changed symbol;
//! - an ambiguous link whose candidates include it;
//! - a file kept at file level that writes its name, and every refused
//!   file.
//!
//! # Refusals
//!
//! A [`CodeRefusal`] names the hole: the file is not in the graph's list,
//! the file is at file level only (with the reason), the file holds no
//! symbol of that name, the cut spans are not inside the file.
//!
//! # The in-memory graph
//!
//! [`MemoryCode`] is a graph held in memory and built through the same
//! types: files with their bytes, symbols whose spans are found in those
//! bytes and whose digests are SHA-256 of those bytes, and typed links
//! (a match, a use, a method call, an unresolved or ambiguous reference,
//! an ABI join). Its seams are computed from the links by the rules above,
//! not listed by hand. It parses nothing: whoever builds it states each
//! symbol's text and each link's site. The harness's own tests use it; a
//! caller that already holds a graph of another origin can use it too.
//!
//! Provenance: written in this repository (packet CODE-4, 2026-12-19). No
//! code from other repositories.

use super::workspace::file_key;
use crate::digest::sha256;
use om_ir::digest::Digest32;
use std::collections::{BTreeMap, BTreeSet};

/// The domain of [`outside_digest_of`].
pub const OUTSIDE_DOMAIN: &[u8] = b"om-code-outside-v1";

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

/// How sure a seam is, as `om-code` defines the classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SeamClass {
    Hard,
    Soft,
    Use,
    Abi,
    File,
}

impl SeamClass {
    pub const ALL: [SeamClass; 5] = [
        SeamClass::Hard,
        SeamClass::Soft,
        SeamClass::Use,
        SeamClass::Abi,
        SeamClass::File,
    ];

    pub fn name(self) -> &'static str {
        match self {
            SeamClass::Hard => "hard",
            SeamClass::Soft => "soft",
            SeamClass::Use => "use",
            SeamClass::Abi => "abi",
            SeamClass::File => "file",
        }
    }

    /// The order an audit reads the classes in (card section 22 D8): soft
    /// seams first, because nothing else flags them (the build passes and
    /// the new case falls through); then the hard ones the build stops at;
    /// then the file floor, where the graph proves nothing; then ABI joins
    /// and plain uses.
    pub fn audit_rank(self) -> u8 {
        match self {
            SeamClass::Soft => 0,
            SeamClass::Hard => 1,
            SeamClass::File => 2,
            SeamClass::Abi => 3,
            SeamClass::Use => 4,
        }
    }
}

/// One definition of a symbol, as the graph holds it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SymbolFact {
    pub path: Vec<u8>,
    /// The in-file qualified path (`EntryKind`, `<impl T>::f`).
    pub name: Vec<u8>,
    pub kind: SymbolKind,
    /// The byte span of the item in its file, from its first outer
    /// attribute to its last token.
    pub start: u32,
    pub end: u32,
    /// The 1-based line of `start`.
    pub line: u32,
    /// The key of the file version the span is true of.
    pub file_key: Digest32,
    /// What a user of the symbol depends on.
    pub surface: Digest32,
    /// The whole item.
    pub body: Digest32,
}

/// Whether the graph holds symbols for a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileLevel {
    Symbols,
    /// The file is handled whole; the words say why.
    FileOnly(String),
}

/// One listed file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileFact {
    pub path: Vec<u8>,
    pub key: Digest32,
    pub byte_len: u64,
    pub level: FileLevel,
}

/// One site that depends on a changed symbol.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CodeSeam {
    pub class: SeamClass,
    pub path: Vec<u8>,
    /// The site's line and span; line 0 and an empty span for a FILE seam,
    /// which is the whole file.
    pub line: u32,
    pub start: u32,
    pub end: u32,
    /// The in-file name of the symbol the site lies in, when the graph
    /// knows it. `None` for a FILE seam.
    pub within: Option<Vec<u8>>,
    pub why: String,
}

/// Why a port did not answer: the hole, named.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodeRefusal {
    /// The path is not among the files the graph was built from.
    NoSuchFile { path: Vec<u8> },
    /// The graph holds the file and no symbol of it.
    FileLevelOnly { path: Vec<u8>, why: String },
    /// The file holds no symbol with that in-file name.
    NoSuchSymbol { path: Vec<u8>, name: Vec<u8> },
    /// Cut spans that are not ascending, overlap, or leave the file.
    BadSpan { path: Vec<u8>, byte_len: u64 },
}

impl CodeRefusal {
    /// A stable word for the kind.
    pub fn kind(&self) -> &'static str {
        match self {
            CodeRefusal::NoSuchFile { .. } => "no_such_file",
            CodeRefusal::FileLevelOnly { .. } => "file_level_only",
            CodeRefusal::NoSuchSymbol { .. } => "no_such_symbol",
            CodeRefusal::BadSpan { .. } => "bad_span",
        }
    }
}

impl std::fmt::Display for CodeRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let p = |b: &[u8]| format!("{:?}", String::from_utf8_lossy(b));
        match self {
            CodeRefusal::NoSuchFile { path } => write!(
                f,
                "the code graph was not built from this file (path={})",
                p(path)
            ),
            CodeRefusal::FileLevelOnly { path, why } => write!(
                f,
                "the code graph holds this file at file level only, with no symbols (path={}, why={why})",
                p(path)
            ),
            CodeRefusal::NoSuchSymbol { path, name } => write!(
                f,
                "the file holds no symbol of that name (path={}, name={})",
                p(path),
                p(name)
            ),
            CodeRefusal::BadSpan { path, byte_len } => write!(
                f,
                "the cut spans are not ascending, overlap, or leave the file (path={}, byte_len={byte_len})",
                p(path)
            ),
        }
    }
}

impl std::error::Error for CodeRefusal {}

/// The code graph of one list of files. Every answer is a pure function of
/// those files' bytes; two calls give the same answer.
pub trait CodePort {
    /// The digest of the linked graph. Not zero.
    fn graph_digest(&self) -> Digest32;

    /// True when the graph's builder read C-family files into symbols.
    /// False: every C-family file is at file level only.
    fn c_family(&self) -> bool;

    fn file(&self, path: &[u8]) -> Result<FileFact, CodeRefusal>;

    /// Every symbol of the file, ascending by `(start, end, kind, name)`.
    /// A file at file level only is a refusal, not an empty list.
    fn symbols_of(&self, path: &[u8]) -> Result<Vec<SymbolFact>, CodeRefusal>;

    /// Every definition of `name` in the file, in span order; never empty.
    fn symbol(&self, path: &[u8], name: &[u8]) -> Result<Vec<SymbolFact>, CodeRefusal> {
        let found: Vec<SymbolFact> = self
            .symbols_of(path)?
            .into_iter()
            .filter(|s| s.name == name)
            .collect();
        if found.is_empty() {
            return Err(CodeRefusal::NoSuchSymbol {
                path: path.to_vec(),
                name: name.to_vec(),
            });
        }
        Ok(found)
    }

    /// The first of [`CodePort::symbol`] and the count of all of them. The
    /// loop's symbol read asks this, so a replay answers a count from the
    /// record without a fact for each definition it counts.
    fn first_symbol(
        &self,
        path: &[u8],
        name: &[u8],
    ) -> Result<(Option<SymbolFact>, u32), CodeRefusal> {
        let all = self.symbol(path, name)?;
        let total = u32::try_from(all.len()).unwrap_or(u32::MAX);
        Ok((all.into_iter().next(), total))
    }

    /// The seams of a change to the surface of each of `changed` (a path
    /// and an in-file name), sorted and each once. A symbol the graph does
    /// not hold is a refusal naming it.
    fn seams(&self, changed: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<CodeSeam>, CodeRefusal>;

    /// The first `max` of [`CodePort::seams`] and the count of all of
    /// them. The loop's seam walk asks this, so a replay answers it from
    /// the record.
    fn seam_page(
        &self,
        changed: &[(Vec<u8>, Vec<u8>)],
        max: u32,
    ) -> Result<(Vec<CodeSeam>, u32), CodeRefusal> {
        let all = self.seams(changed)?;
        let total = u32::try_from(all.len()).unwrap_or(u32::MAX);
        Ok((all.into_iter().take(max as usize).collect(), total))
    }

    /// [`outside_digest_of`] of the file's bytes.
    fn outside_digest(&self, path: &[u8], cuts: &[(u32, u32)]) -> Result<Digest32, CodeRefusal>;

    /// The bytes of a listed file, as the graph was built from them.
    fn bytes(&self, path: &[u8]) -> Result<Vec<u8>, CodeRefusal>;
}

/// The digest of the bytes of a file outside `cuts`: SHA-256 of
/// [`OUTSIDE_DOMAIN`], a zero byte, the number of cuts as a `u32`, and each
/// gap (the bytes before the first cut, between two cuts, and after the
/// last) as a `u64` length and the bytes, all little-endian. The cuts must
/// be ascending, must not overlap and must lie inside the file; `None`
/// otherwise. Two versions of a file with equal digests under their own
/// cuts have the same number of cuts and differ only inside them, cut for
/// cut in order: nothing outside moved, no cut was added, dropped or
/// reordered across a gap.
pub fn outside_digest_of(bytes: &[u8], cuts: &[(u32, u32)]) -> Option<Digest32> {
    let mut pre = Vec::with_capacity(OUTSIDE_DOMAIN.len() + 16 + bytes.len());
    pre.extend_from_slice(OUTSIDE_DOMAIN);
    pre.push(0);
    pre.extend_from_slice(&(cuts.len() as u32).to_le_bytes());
    let gap = |pre: &mut Vec<u8>, g: &[u8]| {
        pre.extend_from_slice(&(g.len() as u64).to_le_bytes());
        pre.extend_from_slice(g);
    };
    let mut at = 0usize;
    for (start, end) in cuts {
        let (start, end) = (*start as usize, *end as usize);
        if start < at || end < start || end > bytes.len() {
            return None;
        }
        gap(&mut pre, &bytes[at..start]);
        at = end;
    }
    gap(&mut pre, &bytes[at..]);
    Some(sha256(&pre))
}

/// The magic of [`encode_seams`].
pub const SEAMS_MAGIC: &[u8] = b"om-seams-v1\0";

fn class_tag(class: SeamClass) -> u8 {
    match class {
        SeamClass::Hard => 0x01,
        SeamClass::Soft => 0x02,
        SeamClass::Use => 0x03,
        SeamClass::Abi => 0x04,
        SeamClass::File => 0x05,
    }
}

/// The encoding of a seam list, as a seam walk stores the seams it listed:
/// [`SEAMS_MAGIC`], the count as a `u32`, then per seam the class tag, the
/// path, the line, the span, the enclosing name (`0x01`, or `0x02` and the
/// name) and the reason; every byte string a `u32` length and the bytes,
/// every integer little-endian.
pub fn encode_seams(seams: &[CodeSeam]) -> Vec<u8> {
    let mut out = SEAMS_MAGIC.to_vec();
    let bytes = |out: &mut Vec<u8>, b: &[u8]| {
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    };
    out.extend_from_slice(&(seams.len() as u32).to_le_bytes());
    for seam in seams {
        out.push(class_tag(seam.class));
        bytes(&mut out, &seam.path);
        out.extend_from_slice(&seam.line.to_le_bytes());
        out.extend_from_slice(&seam.start.to_le_bytes());
        out.extend_from_slice(&seam.end.to_le_bytes());
        match &seam.within {
            None => out.push(0x01),
            Some(name) => {
                out.push(0x02);
                bytes(&mut out, name);
            }
        }
        bytes(&mut out, seam.why.as_bytes());
    }
    out
}

/// Reads [`encode_seams`]; the words of an `Err` name the first byte that
/// is not such an encoding. Trailing bytes are refused.
pub fn decode_seams(encoded: &[u8]) -> Result<Vec<CodeSeam>, String> {
    let Some(mut rest) = encoded.strip_prefix(SEAMS_MAGIC) else {
        return Err("a seam list does not start with its magic".to_string());
    };
    let total = encoded.len();
    fn int(rest: &mut &[u8], total: usize, what: &str) -> Result<u32, String> {
        let Some((head, tail)) = rest.split_first_chunk::<4>() else {
            return Err(format!(
                "a seam list ends inside {what} at byte {}",
                total - rest.len()
            ));
        };
        *rest = tail;
        Ok(u32::from_le_bytes(*head))
    }
    fn bytes(rest: &mut &[u8], total: usize, what: &str) -> Result<Vec<u8>, String> {
        let n = int(rest, total, what)? as usize;
        if n > rest.len() {
            return Err(format!(
                "a seam list ends inside {what} at byte {}",
                total - rest.len()
            ));
        }
        let (head, tail) = rest.split_at(n);
        *rest = tail;
        Ok(head.to_vec())
    }
    fn tag(rest: &mut &[u8], total: usize, what: &str) -> Result<u8, String> {
        let Some((head, tail)) = rest.split_first() else {
            return Err(format!("a seam list ends before {what} at byte {total}"));
        };
        *rest = tail;
        Ok(*head)
    }
    let n = int(&mut rest, total, "its count")?;
    let mut out = Vec::new();
    for _ in 0..n {
        let at = total - rest.len();
        let class = match tag(&mut rest, total, "a class")? {
            0x01 => SeamClass::Hard,
            0x02 => SeamClass::Soft,
            0x03 => SeamClass::Use,
            0x04 => SeamClass::Abi,
            0x05 => SeamClass::File,
            other => {
                return Err(format!(
                    "a seam list holds class tag {other:#04x} at byte {at}"
                ))
            }
        };
        let path = bytes(&mut rest, total, "a path")?;
        let line = int(&mut rest, total, "a line")?;
        let start = int(&mut rest, total, "a span")?;
        let end = int(&mut rest, total, "a span")?;
        let wat = total - rest.len();
        let within = match tag(&mut rest, total, "an enclosing name")? {
            0x01 => None,
            0x02 => Some(bytes(&mut rest, total, "an enclosing name")?),
            other => {
                return Err(format!(
                    "a seam list holds name tag {other:#04x} at byte {wat}"
                ))
            }
        };
        let why = String::from_utf8(bytes(&mut rest, total, "a reason")?).map_err(|_| {
            format!("a seam list holds a reason that is not UTF-8 after byte {wat}")
        })?;
        out.push(CodeSeam {
            class,
            path,
            line,
            start,
            end,
            within,
            why,
        });
    }
    if !rest.is_empty() {
        return Err(format!("a seam list has {} trailing bytes", rest.len()));
    }
    Ok(out)
}

/// The last segment of an in-file name, without a raw identifier's `r#`:
/// the name a reference writes.
pub fn last_name(name: &[u8]) -> &[u8] {
    let at = name
        .windows(2)
        .rposition(|w| w == b"::")
        .map_or(0, |i| i + 2);
    let last = &name[at..];
    last.strip_prefix(b"r#").unwrap_or(last)
}

/// The in-file name of the container of `name`, when it has one.
pub fn parent_name(name: &[u8]) -> Option<&[u8]> {
    // An impl's own name holds `::` inside its angle brackets
    // (`<impl a::Tr for T>`): only a `::` at bracket depth 0 separates.
    let mut depth = 0i32;
    let mut cut = None;
    let mut i = 0;
    while i < name.len() {
        match name[i] {
            b'<' => depth += 1,
            b'>' => depth -= 1,
            b':' if depth == 0 && name.get(i + 1) == Some(&b':') => {
                cut = Some(i);
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }
    cut.map(|i| &name[..i])
}

/// True when an impl block's written name (`<impl T>`, `<impl Tr for T>`)
/// writes `type_name` as a whole word. A syntactic rule, on purpose: it
/// claims an impl for a type of that name in any module, which only ever
/// adds method names to the file floor.
pub fn impl_names_type(impl_name: &[u8], type_name: &[u8]) -> bool {
    if type_name.is_empty() {
        return false;
    }
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    let mut at = 0;
    while at + type_name.len() <= impl_name.len() {
        if &impl_name[at..at + type_name.len()] == type_name
            && (at == 0 || !word(impl_name[at - 1]))
            && impl_name
                .get(at + type_name.len())
                .is_none_or(|b| !word(*b))
        {
            return true;
        }
        at += 1;
    }
    false
}

/// The method names a change to `changed` puts on the file floor, given
/// every symbol of the graph (`all`: path, in-file name, kind):
///
/// - `changed` itself, when it is a function inside an impl or a trait;
/// - the functions directly inside `changed`, when it is a trait or an
///   impl;
/// - the functions directly inside every impl block, in any file, whose
///   written name names `changed` ([`impl_names_type`]), when `changed` is
///   a struct, an enum, a trait or a type alias.
///
/// Ascending, each once, without a raw identifier's `r#`.
pub fn method_names(
    changed: (&[u8], &[u8], SymbolKind),
    all: &[(&[u8], &[u8], SymbolKind)],
) -> Vec<Vec<u8>> {
    let (path, name, kind) = changed;
    let kind_of = |p: &[u8], n: &[u8]| -> Vec<SymbolKind> {
        all.iter()
            .filter(|(ap, an, _)| *ap == p && *an == n)
            .map(|(_, _, k)| *k)
            .collect()
    };
    let mut out: BTreeSet<Vec<u8>> = BTreeSet::new();
    if kind == SymbolKind::Function {
        if let Some(parent) = parent_name(name) {
            if kind_of(path, parent)
                .iter()
                .any(|k| matches!(k, SymbolKind::Impl | SymbolKind::Trait))
            {
                out.insert(last_name(name).to_vec());
            }
        }
    }
    let mut containers: Vec<(&[u8], &[u8])> = Vec::new();
    if matches!(kind, SymbolKind::Trait | SymbolKind::Impl) {
        containers.push((path, name));
    }
    if matches!(
        kind,
        SymbolKind::Struct | SymbolKind::Enum | SymbolKind::Trait | SymbolKind::TypeAlias
    ) {
        let type_name = last_name(name);
        for (ap, an, ak) in all {
            if *ak == SymbolKind::Impl && impl_names_type(last_impl_segment(an), type_name) {
                containers.push((ap, an));
            }
        }
    }
    for (ap, an, ak) in all {
        if *ak != SymbolKind::Function {
            continue;
        }
        if let Some(parent) = parent_name(an) {
            if containers.iter().any(|(cp, cn)| cp == ap && *cn == parent) {
                out.insert(last_name(an).to_vec());
            }
        }
    }
    out.into_iter().collect()
}

/// The impl's own written name: the last segment of its in-file name.
fn last_impl_segment(name: &[u8]) -> &[u8] {
    match parent_name(name) {
        Some(parent) => &name[parent.len() + 2..],
        None => name,
    }
}

// ------------------------------------------------------------ in-memory graph

/// A link of a [`MemoryCode`]. A site is a path and a byte span of that
/// file; a target is a path and an in-file name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryLink {
    /// A `match` whose arms name `on` (an enum), proven.
    Match {
        on: (Vec<u8>, Vec<u8>),
        site: (Vec<u8>, u32, u32),
        catch_all: bool,
    },
    /// A proven reference to `to`.
    Use {
        to: (Vec<u8>, Vec<u8>),
        site: (Vec<u8>, u32, u32),
    },
    /// A method call by name: no receiver type, never proven.
    MethodCall {
        name: Vec<u8>,
        site: (Vec<u8>, u32, u32),
    },
    /// A path that resolved to nothing in scope; the names it writes.
    Unresolved {
        names: Vec<Vec<u8>>,
        site: (Vec<u8>, u32, u32),
    },
    /// A path with two or more candidates. `matches` is true when the
    /// path is a match arm.
    Ambiguous {
        candidates: Vec<(Vec<u8>, Vec<u8>)>,
        site: (Vec<u8>, u32, u32),
        matches: bool,
    },
    /// A proven ABI join of a Rust `extern "C"` item and a C-family
    /// declaration of the same name.
    Abi {
        rust: (Vec<u8>, Vec<u8>),
        c: (Vec<u8>, Vec<u8>),
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MemorySymbol {
    name: Vec<u8>,
    kind: SymbolKind,
    start: u32,
    end: u32,
    surface_end: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MemoryFile {
    bytes: Vec<u8>,
    floor: Option<String>,
    symbols: Vec<MemorySymbol>,
}

/// A code graph held in memory (the module docs). Its digests are of raw
/// bytes: a symbol's body digest is SHA-256 of its span's bytes and its
/// surface digest is SHA-256 of the head of the span that was declared its
/// surface, so, unlike `om-code`'s token digests, a comment inside an item
/// moves them. Its graph digest is SHA-256 of a canonical listing of its
/// files, symbols and links.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryCode {
    commit: Vec<u8>,
    c_family: bool,
    files: BTreeMap<Vec<u8>, MemoryFile>,
    links: Vec<MemoryLink>,
}

fn find_once(hay: &[u8], needle: &[u8]) -> Result<usize, String> {
    let mut found = hay
        .windows(needle.len().max(1))
        .enumerate()
        .filter(|(_, w)| *w == needle)
        .map(|(i, _)| i);
    match (found.next(), found.next()) {
        (Some(i), None) if !needle.is_empty() => Ok(i),
        (None, _) => Err(format!(
            "the text {:?} is not in the file",
            String::from_utf8_lossy(needle)
        )),
        (Some(_), _) => Err(format!(
            "the text {:?} is empty or is in the file more than once",
            String::from_utf8_lossy(needle)
        )),
    }
}

impl MemoryCode {
    /// An empty graph at a declared commit (the commit enters each file
    /// key, as a workspace's does).
    pub fn new(commit: &[u8], c_family: bool) -> MemoryCode {
        MemoryCode {
            commit: commit.to_vec(),
            c_family,
            files: BTreeMap::new(),
            links: Vec::new(),
        }
    }

    /// Adds a file with its bytes. A path given twice is refused.
    pub fn add_file(&mut self, path: &str, bytes: &[u8]) -> Result<(), String> {
        let fresh = self.files.insert(
            path.as_bytes().to_vec(),
            MemoryFile {
                bytes: bytes.to_vec(),
                floor: None,
                symbols: Vec::new(),
            },
        );
        match fresh {
            None => Ok(()),
            Some(_) => Err(format!("the file {path} is in the graph already")),
        }
    }

    /// Keeps a file at file level, with the reason. Its symbols are
    /// dropped; it then matches a seam query by the identifiers its bytes
    /// write.
    pub fn set_floor(&mut self, path: &str, why: &str) -> Result<(), String> {
        let f = self
            .files
            .get_mut(path.as_bytes())
            .ok_or_else(|| format!("the file {path} is not in the graph"))?;
        f.floor = Some(why.to_string());
        f.symbols.clear();
        Ok(())
    }

    /// Adds a symbol of `path`: `item` is the item's whole text, which
    /// must be in the file exactly once (its position is the span), and
    /// `surface` is the head of `item` a user depends on (a function's
    /// signature; the whole item for an enum or a struct).
    pub fn add_symbol(
        &mut self,
        path: &str,
        name: &str,
        kind: SymbolKind,
        item: &str,
        surface: &str,
    ) -> Result<(), String> {
        if !item.starts_with(surface) || surface.is_empty() {
            return Err(format!(
                "the surface of {name} is not a non-empty head of its item"
            ));
        }
        let f = self
            .files
            .get_mut(path.as_bytes())
            .ok_or_else(|| format!("the file {path} is not in the graph"))?;
        if f.floor.is_some() {
            return Err(format!(
                "the file {path} is at file level and holds no symbol"
            ));
        }
        let start = find_once(&f.bytes, item.as_bytes())?;
        let sym = MemorySymbol {
            name: name.as_bytes().to_vec(),
            kind,
            start: start as u32,
            end: (start + item.len()) as u32,
            surface_end: (start + surface.len()) as u32,
        };
        if f.symbols.contains(&sym) {
            return Err(format!("the symbol {name} is stated twice"));
        }
        f.symbols.push(sym);
        f.symbols.sort_by(|a, b| {
            (a.start, a.end, a.kind, &a.name).cmp(&(b.start, b.end, b.kind, &b.name))
        });
        Ok(())
    }

    /// The span of `text` in `path`, where it is exactly once: a site.
    pub fn site(&self, path: &str, text: &str) -> Result<(Vec<u8>, u32, u32), String> {
        let f = self
            .files
            .get(path.as_bytes())
            .ok_or_else(|| format!("the file {path} is not in the graph"))?;
        let start = find_once(&f.bytes, text.as_bytes())?;
        Ok((
            path.as_bytes().to_vec(),
            start as u32,
            (start + text.len()) as u32,
        ))
    }

    /// Adds a link. Every target must be a symbol of the graph and every
    /// site must lie in a file of it.
    pub fn add_link(&mut self, link: MemoryLink) -> Result<(), String> {
        let has = |t: &(Vec<u8>, Vec<u8>)| {
            self.files
                .get(&t.0)
                .is_some_and(|f| f.symbols.iter().any(|s| s.name == t.1))
        };
        let in_file = |s: &(Vec<u8>, u32, u32)| {
            self.files
                .get(&s.0)
                .is_some_and(|f| s.1 <= s.2 && s.2 as usize <= f.bytes.len())
        };
        let ok = match &link {
            MemoryLink::Match { on, site, .. } => has(on) && in_file(site),
            MemoryLink::Use { to, site } => has(to) && in_file(site),
            MemoryLink::MethodCall { name, site } => !name.is_empty() && in_file(site),
            MemoryLink::Unresolved { names, site } => !names.is_empty() && in_file(site),
            MemoryLink::Ambiguous {
                candidates, site, ..
            } => candidates.len() >= 2 && candidates.iter().all(has) && in_file(site),
            MemoryLink::Abi { rust, c } => has(rust) && has(c),
        };
        if !ok {
            return Err(format!(
                "a link names a symbol or a site the graph does not hold: {link:?}"
            ));
        }
        self.links.push(link);
        Ok(())
    }

    fn fact(&self, path: &[u8], f: &MemoryFile, s: &MemorySymbol) -> SymbolFact {
        let (a, b, c) = (s.start as usize, s.end as usize, s.surface_end as usize);
        let tagged = |domain: &[u8], bytes: &[u8]| {
            let mut pre = domain.to_vec();
            pre.push(0);
            pre.push(s.kind.tag());
            pre.extend_from_slice(bytes);
            sha256(&pre)
        };
        SymbolFact {
            path: path.to_vec(),
            name: s.name.clone(),
            kind: s.kind,
            start: s.start,
            end: s.end,
            line: 1 + f.bytes[..a].iter().filter(|x| **x == b'\n').count() as u32,
            file_key: file_key(path, &self.commit, &f.bytes),
            surface: tagged(b"om-memory-code-surface-v1", &f.bytes[a..c]),
            body: tagged(b"om-memory-code-body-v1", &f.bytes[a..b]),
        }
    }

    fn listed(&self, path: &[u8]) -> Result<&MemoryFile, CodeRefusal> {
        self.files.get(path).ok_or_else(|| CodeRefusal::NoSuchFile {
            path: path.to_vec(),
        })
    }

    /// The innermost symbol of the site's file that holds the site.
    fn within(&self, site: &(Vec<u8>, u32, u32)) -> Option<Vec<u8>> {
        self.files.get(&site.0).and_then(|f| {
            f.symbols
                .iter()
                .filter(|s| s.start <= site.1 && site.2 <= s.end)
                .min_by_key(|s| s.end - s.start)
                .map(|s| s.name.clone())
        })
    }

    fn line_of(&self, site: &(Vec<u8>, u32, u32)) -> u32 {
        self.files.get(&site.0).map_or(1, |f| {
            1 + f.bytes[..site.1 as usize]
                .iter()
                .filter(|x| **x == b'\n')
                .count() as u32
        })
    }
}

/// The identifiers a byte string writes (ASCII letters, digits and `_`,
/// not starting with a digit), each once.
fn identifiers(bytes: &[u8]) -> BTreeSet<&[u8]> {
    let mut out = BTreeSet::new();
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0;
    while i < bytes.len() {
        if word(bytes[i]) {
            let start = i;
            while i < bytes.len() && word(bytes[i]) {
                i += 1;
            }
            if !bytes[start].is_ascii_digit() {
                out.insert(&bytes[start..i]);
            }
        } else {
            i += 1;
        }
    }
    out
}

impl CodePort for MemoryCode {
    fn graph_digest(&self) -> Digest32 {
        let mut pre = b"om-memory-code-graph-v1\0".to_vec();
        let put = |pre: &mut Vec<u8>, b: &[u8]| {
            pre.extend_from_slice(&(b.len() as u32).to_le_bytes());
            pre.extend_from_slice(b);
        };
        pre.push(u8::from(self.c_family));
        for (path, f) in &self.files {
            put(&mut pre, path);
            pre.extend_from_slice(&file_key(path, &self.commit, &f.bytes).0);
            put(&mut pre, f.floor.as_deref().unwrap_or("").as_bytes());
            pre.extend_from_slice(&(f.symbols.len() as u32).to_le_bytes());
            for s in &f.symbols {
                let fact = self.fact(path, f, s);
                put(&mut pre, &s.name);
                pre.push(s.kind.tag());
                pre.extend_from_slice(&s.start.to_le_bytes());
                pre.extend_from_slice(&s.end.to_le_bytes());
                pre.extend_from_slice(&fact.surface.0);
                pre.extend_from_slice(&fact.body.0);
            }
        }
        let mut links: Vec<Vec<u8>> = self
            .links
            .iter()
            .map(|l| format!("{l:?}").into_bytes())
            .collect();
        links.sort();
        for l in &links {
            put(&mut pre, l);
        }
        sha256(&pre)
    }

    fn c_family(&self) -> bool {
        self.c_family
    }

    fn file(&self, path: &[u8]) -> Result<FileFact, CodeRefusal> {
        let f = self.listed(path)?;
        Ok(FileFact {
            path: path.to_vec(),
            key: file_key(path, &self.commit, &f.bytes),
            byte_len: f.bytes.len() as u64,
            level: match &f.floor {
                Some(why) => FileLevel::FileOnly(why.clone()),
                None => FileLevel::Symbols,
            },
        })
    }

    fn symbols_of(&self, path: &[u8]) -> Result<Vec<SymbolFact>, CodeRefusal> {
        let f = self.listed(path)?;
        if let Some(why) = &f.floor {
            return Err(CodeRefusal::FileLevelOnly {
                path: path.to_vec(),
                why: why.clone(),
            });
        }
        Ok(f.symbols.iter().map(|s| self.fact(path, f, s)).collect())
    }

    fn seams(&self, changed: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<CodeSeam>, CodeRefusal> {
        let mut kinds: Vec<(&[u8], &[u8], SymbolKind)> = Vec::new();
        for (path, name) in changed {
            for s in self.symbol(path, name)? {
                kinds.push((path, name, s.kind));
            }
        }
        let all: Vec<(&[u8], &[u8], SymbolKind)> = self
            .files
            .iter()
            .flat_map(|(p, f)| {
                f.symbols
                    .iter()
                    .map(move |s| (p.as_slice(), s.name.as_slice(), s.kind))
            })
            .collect();
        let is = |t: &(Vec<u8>, Vec<u8>)| changed.contains(t);
        let names: BTreeSet<&[u8]> = changed.iter().map(|(_, n)| last_name(n)).collect();
        let methods: BTreeSet<Vec<u8>> =
            kinds.iter().flat_map(|c| method_names(*c, &all)).collect();
        let text = |t: &(Vec<u8>, Vec<u8>)| String::from_utf8_lossy(&t.1).into_owned();
        let at = |class: SeamClass, site: &(Vec<u8>, u32, u32), why: String| CodeSeam {
            class,
            path: site.0.clone(),
            line: self.line_of(site),
            start: site.1,
            end: site.2,
            within: self.within(site),
            why,
        };
        let whole = |path: &[u8], why: String| CodeSeam {
            class: SeamClass::File,
            path: path.to_vec(),
            line: 0,
            start: 0,
            end: 0,
            within: None,
            why,
        };
        let mut out: Vec<CodeSeam> = Vec::new();
        for l in &self.links {
            match l {
                MemoryLink::Match {
                    on,
                    site,
                    catch_all,
                } if is(on) => out.push(at(
                    if *catch_all {
                        SeamClass::Soft
                    } else {
                        SeamClass::Hard
                    },
                    site,
                    format!(
                        "match on {}{}",
                        text(on),
                        if *catch_all {
                            " with a catch-all arm"
                        } else {
                            ""
                        }
                    ),
                )),
                MemoryLink::Use { to, site } if is(to) => {
                    out.push(at(SeamClass::Use, site, format!("refers to {}", text(to))))
                }
                MemoryLink::MethodCall { name, site } if methods.contains(name) => {
                    out.push(whole(
                        &site.0,
                        format!(
                            "line {}: a method call .{}() has no receiver type; it may reach a method of the changed symbol",
                            self.line_of(site),
                            String::from_utf8_lossy(name)
                        ),
                    ))
                }
                MemoryLink::Unresolved { names: written, site }
                    if written.iter().any(|n| names.contains(n.as_slice())) =>
                {
                    out.push(whole(
                        &site.0,
                        format!(
                            "line {}: an unresolved path writes the changed name",
                            self.line_of(site)
                        ),
                    ))
                }
                MemoryLink::Ambiguous {
                    candidates,
                    site,
                    matches,
                } if candidates.iter().any(is) => {
                    if *matches {
                        out.push(at(
                            SeamClass::Soft,
                            site,
                            format!(
                                "match whose arm is ambiguous ({} candidates, the changed symbol among them)",
                                candidates.len()
                            ),
                        ));
                    }
                    out.push(whole(
                        &site.0,
                        format!(
                            "line {}: an ambiguous path ({} candidates, the changed symbol among them)",
                            self.line_of(site),
                            candidates.len()
                        ),
                    ))
                }
                MemoryLink::Abi { rust, c } if is(rust) || is(c) => {
                    let other = if is(rust) { c } else { rust };
                    if let Some(s) = self
                        .files
                        .get(&other.0)
                        .and_then(|f| f.symbols.iter().find(|s| s.name == other.1))
                    {
                        out.push(at(
                            SeamClass::Abi,
                            &(other.0.clone(), s.start, s.end),
                            format!(
                                "{} is joined to it by name (signatures are not compared)",
                                text(other)
                            ),
                        ));
                    }
                }
                MemoryLink::Match { .. }
                | MemoryLink::Use { .. }
                | MemoryLink::MethodCall { .. }
                | MemoryLink::Unresolved { .. }
                | MemoryLink::Ambiguous { .. }
                | MemoryLink::Abi { .. } => {}
            }
        }
        for (path, f) in &self.files {
            if let Some(why) = &f.floor {
                let written = identifiers(&f.bytes);
                if names.iter().any(|n| written.contains(n)) {
                    out.push(whole(
                        path,
                        format!("the file is at file level ({why}) and writes the changed name"),
                    ));
                }
            }
        }
        out.sort();
        out.dedup();
        // One FILE line for each file: the first reason.
        let mut kept: Vec<CodeSeam> = Vec::new();
        for s in out {
            if s.class == SeamClass::File
                && kept
                    .iter()
                    .any(|k| k.class == SeamClass::File && k.path == s.path)
            {
                continue;
            }
            kept.push(s);
        }
        Ok(kept)
    }

    fn outside_digest(&self, path: &[u8], cuts: &[(u32, u32)]) -> Result<Digest32, CodeRefusal> {
        let f = self.listed(path)?;
        outside_digest_of(&f.bytes, cuts).ok_or(CodeRefusal::BadSpan {
            path: path.to_vec(),
            byte_len: f.bytes.len() as u64,
        })
    }

    fn bytes(&self, path: &[u8]) -> Result<Vec<u8>, CodeRefusal> {
        Ok(self.listed(path)?.bytes.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIND_RS: &str = "pub enum Kind {\n    A,\n    B,\n}\n\nimpl Kind {\n    pub fn tag(&self) -> u8 {\n        match self {\n            Kind::A => 1,\n            Kind::B => 2,\n        }\n    }\n}\n";
    const USE_RS: &str = "use crate::kind::Kind;\n\npub fn hard(k: Kind) -> u8 {\n    match k {\n        Kind::A => 1,\n        Kind::B => 2,\n    }\n}\n\npub fn soft(k: Kind) -> u8 {\n    match k {\n        Kind::A => 1,\n        _ => 0,\n    }\n}\n\npub fn calls(k: Kind) -> u8 {\n    k.tag()\n}\n";

    #[test]
    fn kind_tags_are_distinct_and_round_trip() {
        for (i, k) in SYMBOL_KINDS.iter().enumerate() {
            assert_eq!(k.tag() as usize, i + 1);
            assert_eq!(SymbolKind::from_tag(k.tag()), Some(*k));
        }
        assert_eq!(SymbolKind::from_tag(0), None);
        assert_eq!(SymbolKind::from_tag(13), None);
    }

    fn graph() -> MemoryCode {
        let mut g = MemoryCode::new(&[7; 20], false);
        g.add_file("src/kind.rs", KIND_RS.as_bytes()).unwrap();
        g.add_file("src/use.rs", USE_RS.as_bytes()).unwrap();
        let enum_text = "pub enum Kind {\n    A,\n    B,\n}";
        g.add_symbol(
            "src/kind.rs",
            "Kind",
            SymbolKind::Enum,
            enum_text,
            enum_text,
        )
        .unwrap();
        let impl_text = &KIND_RS[KIND_RS.find("impl Kind").unwrap()..KIND_RS.len() - 1];
        g.add_symbol(
            "src/kind.rs",
            "<impl Kind>",
            SymbolKind::Impl,
            impl_text,
            impl_text,
        )
        .unwrap();
        let tag = &impl_text[impl_text.find("pub fn tag").unwrap()..impl_text.len() - 2];
        g.add_symbol(
            "src/kind.rs",
            "<impl Kind>::tag",
            SymbolKind::Function,
            tag,
            "pub fn tag(&self) -> u8",
        )
        .unwrap();
        for (name, head) in [
            ("hard", "pub fn hard(k: Kind) -> u8"),
            ("soft", "pub fn soft(k: Kind) -> u8"),
            ("calls", "pub fn calls(k: Kind) -> u8"),
        ] {
            let start = USE_RS.find(head).unwrap();
            let end = start + USE_RS[start..].find("\n}\n").unwrap() + 2;
            g.add_symbol(
                "src/use.rs",
                name,
                SymbolKind::Function,
                &USE_RS[start..end],
                head,
            )
            .unwrap();
        }
        let kind = (b"src/kind.rs".to_vec(), b"Kind".to_vec());
        g.add_link(MemoryLink::Match {
            on: kind.clone(),
            site: g
                .site(
                    "src/kind.rs",
                    "match self {\n            Kind::A => 1,\n            Kind::B => 2,\n        }",
                )
                .unwrap(),
            catch_all: false,
        })
        .unwrap();
        g.add_link(MemoryLink::Match {
            on: kind.clone(),
            site: g
                .site(
                    "src/use.rs",
                    "match k {\n        Kind::A => 1,\n        Kind::B => 2,\n    }",
                )
                .unwrap(),
            catch_all: false,
        })
        .unwrap();
        g.add_link(MemoryLink::Match {
            on: kind.clone(),
            site: g
                .site(
                    "src/use.rs",
                    "match k {\n        Kind::A => 1,\n        _ => 0,\n    }",
                )
                .unwrap(),
            catch_all: true,
        })
        .unwrap();
        g.add_link(MemoryLink::Use {
            to: kind,
            site: g.site("src/use.rs", "use crate::kind::Kind;").unwrap(),
        })
        .unwrap();
        g.add_link(MemoryLink::MethodCall {
            name: b"tag".to_vec(),
            site: g.site("src/use.rs", "k.tag()").unwrap(),
        })
        .unwrap();
        g
    }

    fn classes(seams: &[CodeSeam]) -> Vec<(SeamClass, &str, Option<&str>)> {
        seams
            .iter()
            .map(|s| {
                (
                    s.class,
                    std::str::from_utf8(&s.path).unwrap(),
                    s.within.as_deref().map(|w| std::str::from_utf8(w).unwrap()),
                )
            })
            .collect()
    }

    #[test]
    fn a_changed_enum_gives_hard_soft_use_and_the_method_floor() {
        let g = graph();
        let seams = g
            .seams(&[(b"src/kind.rs".to_vec(), b"Kind".to_vec())])
            .unwrap();
        assert_eq!(
            classes(&seams),
            [
                (SeamClass::Hard, "src/kind.rs", Some("<impl Kind>::tag")),
                (SeamClass::Hard, "src/use.rs", Some("hard")),
                (SeamClass::Soft, "src/use.rs", Some("soft")),
                (SeamClass::Use, "src/use.rs", None),
                // `k.tag()`: a method of the changed type, called by name.
                (SeamClass::File, "src/use.rs", None),
            ]
        );
        assert_eq!(seams[1].line, 4);
        assert!(seams[4].why.contains(".tag()"), "{}", seams[4].why);
        // The same answer twice.
        assert_eq!(
            seams,
            g.seams(&[(b"src/kind.rs".to_vec(), b"Kind".to_vec())])
                .unwrap()
        );
    }

    #[test]
    fn a_changed_method_floors_its_callers_and_a_free_function_does_not() {
        let g = graph();
        let tag = g
            .seams(&[(b"src/kind.rs".to_vec(), b"<impl Kind>::tag".to_vec())])
            .unwrap();
        assert_eq!(classes(&tag), [(SeamClass::File, "src/use.rs", None)]);
        let hard = g
            .seams(&[(b"src/use.rs".to_vec(), b"hard".to_vec())])
            .unwrap();
        assert_eq!(hard, []);
    }

    #[test]
    fn unresolved_ambiguous_and_floored_sites_widen_to_their_files() {
        let mut g = graph();
        g.add_file("src/odd.rs", b"fn f() { Kind::A; }\n").unwrap();
        g.add_file(
            "src/twin.rs",
            b"pub enum Kind { A }\nfn m(k: Kind) { match k { Kind::A => {} } }\n",
        )
        .unwrap();
        g.add_symbol(
            "src/twin.rs",
            "Kind",
            SymbolKind::Enum,
            "pub enum Kind { A }",
            "pub enum Kind { A }",
        )
        .unwrap();
        g.add_file("native/k.c", b"int Kind = 1;\n").unwrap();
        g.set_floor("native/k.c", "the build has no C-family parser")
            .unwrap();
        g.add_file("native/other.c", b"int unrelated;\n").unwrap();
        g.set_floor("native/other.c", "the build has no C-family parser")
            .unwrap();
        g.add_link(MemoryLink::Unresolved {
            names: vec![b"Kind".to_vec(), b"A".to_vec()],
            site: g.site("src/odd.rs", "Kind::A").unwrap(),
        })
        .unwrap();
        g.add_link(MemoryLink::Ambiguous {
            candidates: vec![
                (b"src/kind.rs".to_vec(), b"Kind".to_vec()),
                (b"src/twin.rs".to_vec(), b"Kind".to_vec()),
            ],
            site: g.site("src/twin.rs", "match k { Kind::A => {} }").unwrap(),
            matches: true,
        })
        .unwrap();
        let seams = g
            .seams(&[(b"src/kind.rs".to_vec(), b"Kind".to_vec())])
            .unwrap();
        let files: Vec<&str> = seams
            .iter()
            .filter(|s| s.class == SeamClass::File)
            .map(|s| std::str::from_utf8(&s.path).unwrap())
            .collect();
        assert_eq!(
            files,
            ["native/k.c", "src/odd.rs", "src/twin.rs", "src/use.rs"]
        );
        assert!(seams
            .iter()
            .any(|s| s.class == SeamClass::Soft && s.path == b"src/twin.rs"));
        // The floored file that does not write the name is not marked.
        assert!(!seams.iter().any(|s| s.path == b"native/other.c"));
    }

    #[test]
    fn refusals_name_the_hole() {
        let mut g = graph();
        g.add_file("native/k.c", b"int k;\n").unwrap();
        g.set_floor("native/k.c", "not parsed").unwrap();
        assert_eq!(
            g.symbol(b"src/none.rs", b"Kind"),
            Err(CodeRefusal::NoSuchFile {
                path: b"src/none.rs".to_vec()
            })
        );
        assert_eq!(
            g.symbol(b"src/kind.rs", b"Other"),
            Err(CodeRefusal::NoSuchSymbol {
                path: b"src/kind.rs".to_vec(),
                name: b"Other".to_vec()
            })
        );
        assert_eq!(
            g.symbols_of(b"native/k.c"),
            Err(CodeRefusal::FileLevelOnly {
                path: b"native/k.c".to_vec(),
                why: "not parsed".to_string()
            })
        );
        assert_eq!(
            g.seams(&[(b"src/kind.rs".to_vec(), b"Other".to_vec())])
                .map(|s| s.len()),
            Err(CodeRefusal::NoSuchSymbol {
                path: b"src/kind.rs".to_vec(),
                name: b"Other".to_vec()
            })
        );
        assert_eq!(
            g.outside_digest(b"src/kind.rs", &[(5, 4)]),
            Err(CodeRefusal::BadSpan {
                path: b"src/kind.rs".to_vec(),
                byte_len: KIND_RS.len() as u64
            })
        );
        assert_eq!(
            g.file(b"native/k.c").unwrap().level,
            FileLevel::FileOnly("not parsed".to_string())
        );
    }

    #[test]
    fn the_outside_digest_moves_only_with_bytes_outside_the_cuts() {
        let base = b"aaa[one]bbb[two]ccc";
        let d = |bytes: &[u8], cuts: &[(u32, u32)]| outside_digest_of(bytes, cuts).unwrap();
        let cuts = [(3, 8), (11, 16)];
        // A change inside a cut, of another length.
        assert_eq!(
            d(base, &cuts),
            d(b"aaa[ONE!!]bbb[two]ccc", &[(3, 10), (13, 18)])
        );
        // A change outside.
        assert_ne!(d(base, &cuts), d(b"aaa[one]bXb[two]ccc", &cuts));
        assert_ne!(d(base, &cuts), d(base, &[(3, 8)]));
        // A cut dropped with its bytes: the gaps on its two sides join, and
        // the digest says so.
        assert_ne!(d(base, &cuts), d(b"aaa[one]bbbccc", &[(3, 8)]));
        // A cut moved across a gap.
        assert_ne!(
            d(b"x[a]y[b]z", &[(1, 4), (5, 8)]),
            d(b"x[a][b]yz", &[(1, 4), (4, 7)])
        );
        // Not ascending, overlapping, past the end.
        assert_eq!(outside_digest_of(base, &[(11, 16), (3, 8)]), None);
        assert_eq!(outside_digest_of(base, &[(3, 8), (7, 9)]), None);
        assert_eq!(outside_digest_of(base, &[(3, 80)]), None);
        // No cut: the whole file.
        assert_ne!(d(base, &[]), d(base, &cuts));
    }

    #[test]
    fn names_split_at_the_top_level_only() {
        assert_eq!(last_name(b"<impl a::Tr for T>::r#type"), b"type");
        assert_eq!(
            parent_name(b"<impl a::Tr for T>::f"),
            Some(&b"<impl a::Tr for T>"[..])
        );
        assert_eq!(parent_name(b"<impl a::Tr for T>"), None);
        assert_eq!(parent_name(b"m::<impl T>::f"), Some(&b"m::<impl T>"[..]));
        assert!(impl_names_type(b"<impl Tr for Kind>", b"Kind"));
        assert!(impl_names_type(b"<impl Kind>", b"Kind"));
        assert!(!impl_names_type(b"<impl KindOf>", b"Kind"));
        assert!(!impl_names_type(b"<impl MyKind>", b"Kind"));
        assert!(!impl_names_type(b"<impl Kind>", b""));
    }

    #[test]
    fn the_graph_digest_is_of_the_bytes_and_the_links() {
        let a = graph();
        let b = graph();
        assert_eq!(a.graph_digest(), b.graph_digest());
        let mut c = graph();
        c.add_link(MemoryLink::MethodCall {
            name: b"other".to_vec(),
            site: c.site("src/use.rs", "k.tag()").unwrap(),
        })
        .unwrap();
        assert_ne!(a.graph_digest(), c.graph_digest());
        // A link to a symbol the graph does not hold is refused.
        let mut d = graph();
        assert!(d
            .add_link(MemoryLink::Use {
                to: (b"src/kind.rs".to_vec(), b"Nope".to_vec()),
                site: (b"src/use.rs".to_vec(), 0, 1),
            })
            .is_err());
    }
}
