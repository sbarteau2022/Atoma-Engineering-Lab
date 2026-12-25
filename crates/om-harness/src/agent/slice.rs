//! Scoped slices of a workspace for task decomposition (packet CTX-3, R22
//! card section 14): the manifest of a workspace, a decomposition into
//! slices, the dispatch check that refuses overlapping slices, the
//! submission check that refuses a change outside a slice's interior, and
//! the merge that takes each path from its owner and names the seams that
//! moved.
//!
//! A version 1 decomposition is file-level: a rule names a path or a
//! directory. A version 2 decomposition (packet CODE-4, below) may also
//! name symbols, read against a code graph ([`super::code::CodePort`]).
//! Nothing here dispatches agents: `om-loop dispatch` (in
//! `om-harness-model`) runs one child run per slice and calls these checks.
//!
//! # The soundness rule of the symbol level
//!
//! The file level is the floor. The symbol level may only ever narrow what
//! the file level would allow, and only where the code graph proves it:
//! two slices may own different symbols of one file, a submission may
//! change a file its slice owns only symbols of, and a seam may be a
//! symbol instead of a file. Wherever the graph does not prove the
//! narrower claim, the file-level answer stands:
//!
//! - a symbol rule that names a file the graph was not built from, a file
//!   it holds at file level only (the parser refused it, a C-family file
//!   read without the C-family feature, a file no module reaches) or a
//!   name the file does not define is refused at dispatch, naming the
//!   hole: the decomposition must name the file instead;
//! - a graph built from other bytes than the manifest's (a stale graph) is
//!   refused wherever it is found: at dispatch for the base tree and at the
//!   submission check for either tree;
//! - a submission's change to a file its slice owns only symbols of is
//!   outside the interior unless the two graphs prove every changed byte
//!   lies inside the spans of those symbols; a deleted file, a deleted or
//!   added definition of an owned name, and a file either graph holds at
//!   file level only are all outside;
//! - a computed seam is whatever the port's [`super::code::CodePort::seams`]
//!   answers, and that answer widens to a FILE seam (the whole file, no
//!   line) every site the graph cannot place: a by-name method call when a
//!   method of a changed type or trait is in play (no type inference),
//!   an unresolved or ambiguous name, a file at file level only. Where a
//!   graph cannot compare a changed file's symbols at all, the merge adds
//!   one FILE line saying so.
//!
//! Nothing the symbol level adds can allow a change the file level would
//! refuse to a slice that names no symbols, and a version 1 decomposition
//! behaves, byte for byte, as before.
//!
//! # The manifest
//!
//! A workspace's files at a declared commit, built by a port walk
//! ([`WorkspacePort::list`], which honours the exclusions and refuses
//! symbolic links) and written as text, one item per line, every line
//! ending in `\n`:
//!
//! ```text
//! om-manifest v1
//! workspace <name>                       1 to 64 bytes of [A-Za-z0-9_-]
//! commit <hex>                           40 or 64 lowercase hex digits
//! file <content-hex> <key-hex> <path>    one per file, strictly ascending by path bytes
//! ```
//!
//! `content` is SHA-256 of the file's bytes and `key` is its file key
//! ([`super::workspace::file_key`]: path, commit and bytes). A path is the
//! rest of its line: canonical ([`crate::ir::harness_loop::check_workspace_path`])
//! with no control byte. The manifest's digest is SHA-256 of that text, so
//! one workspace state gives one digest wherever its directory lives. A
//! file over [`super::workspace::READ_LIMIT`] bytes cannot be in a manifest:
//! the build refuses it, naming it, and it must be excluded.
//!
//! # The decomposition
//!
//! A strict, line-based text, no JSON. Each line is one of:
//!
//! ```text
//! om-decomposition v1        the first line that is not blank or a comment
//! base <hex>                 once, before any slice: the base manifest's digest (64 hex digits)
//! slice <name>               starts a slice: 1 to 64 bytes of [A-Za-z0-9_-], each name once
//! interior <rule>            a path the slice may change
//! boundary <rule>            a path the slice reads and may not change
//! new <rule>                 a directory under which the slice may add files
//! # anything                 a comment
//! (empty)                    a blank line
//! ```
//!
//! Words are separated by one space. A line with a tab, a carriage return
//! or a trailing space is refused, as is any other line; every refusal
//! names its line number (from 1). A rule is an exact canonical path, or a
//! directory prefix: a canonical path followed by one `/`, matching every
//! path under it. There are no globs. A `new` rule must be a prefix. The
//! same rule twice in one list is refused. The decomposition's canonical
//! encoding sorts slices by name and each rule list by bytes:
//!
//! ```text
//! decomposition = "om-decomposition" version:u16 (=1) base:digest slice_count:u32 slice*
//! slice         = name:bytes interior_count:u32 rule:bytes* boundary_count:u32 rule:bytes*
//!                 new_count:u32 rule:bytes*
//! ```
//!
//! # The dispatch check
//!
//! [`dispatch_check`] refuses, naming the slices and the path:
//!
//! - a base manifest whose digest is not the decomposition's `base`;
//! - one slice whose interior or `new` rule shares a path with its own
//!   boundary rule;
//! - two slices whose interior or `new` rules share a path (two interiors,
//!   an interior and a `new` prefix, or two `new` prefixes); the shared
//!   path named is the longer rule, the root of the paths they share;
//! - an interior or boundary rule that matches no file of the manifest (a
//!   `new` rule may match nothing).
//!
//! A boundary path in no slice's interior is allowed: shared read-only
//! context, listed as `shared`. What it answers: each slice resolved (its
//! interior and boundary files with their keys, and its digest), the files
//! no slice's interior covers (`uncovered`: no slice may change them), and
//! the seams: a boundary file of one slice (the reader) in another's
//! interior (the owner).
//!
//! A resolved slice's digest is SHA-256 of
//!
//! ```text
//! resolved = "om-slice" version:u16 (=1) decomposition:digest base:digest slice
//!            interior_count:u32 (path:bytes key:digest)* boundary_count:u32 (path:bytes key:digest)*
//! ```
//!
//! # Submissions and the merge
//!
//! [`submission_check`] compares a slice's submitted manifest (same
//! workspace name, same declared commit) with the base by content: a
//! changed or deleted path must be in the slice's interior, an added one in
//! its interior or under a `new` prefix; anything else is refused, naming
//! each path and what happened to it. [`merge`] runs the dispatch check and
//! each submission's check, refuses two submissions that change one path,
//! takes each path from its owner, and names every seam whose path the
//! merge moved (changed or deleted), with its old and new keys, ordered by
//! owner, reader and path. The slice does not police writes inside a run:
//! a run has no write tool, and what a slice changed is judged here.
//!
//! # Version 2: symbols (packet CODE-4)
//!
//! A decomposition whose header line is `om-decomposition v2` has two more
//! kinds of line, and a version 1 text is read exactly as before (under a
//! version 1 header these words are unknown lines):
//!
//! ```text
//! code <hex>                          once, after the base and before any slice: the code graph's digest
//! interior-symbol <path>::<name>      a symbol the slice may change
//! boundary-symbol <path>::<name>      a symbol the slice reads and may not change
//! ```
//!
//! The rule is split at its first `::`, so a path that holds `::` cannot
//! be named by symbol. `<name>` is the symbol's in-file path as the graph
//! gives it (`EntryKind`, `<impl T>::f`); it names every definition of that
//! name in the file (`cfg` twins, several `impl` blocks of one type). A
//! symbol rule gives no file-level read: under a run, the file read tool
//! still refuses the path unless a file rule covers it, and the symbol read
//! tool reads the symbol. The encodings add to version 1:
//!
//! ```text
//! decomposition = "om-decomposition" version:u16 (=2) base:digest code:digest slice_count:u32 slice2*
//! slice2        = slice interior_symbol_count:u32 symbol* boundary_symbol_count:u32 symbol*
//! symbol        = path:bytes name:bytes
//! resolved      = "om-slice" version:u16 (=2) decomposition:digest base:digest code:digest slice2
//!                 interior files, boundary files (as version 1)
//!                 interior_symbol_count:u32 rsymbol* boundary_symbol_count:u32 rsymbol*
//! rsymbol       = symbol file_key:digest def_count:u32 (start:u32 end:u32 surface:digest body:digest)*
//! ```
//!
//! [`dispatch_check`] refuses a version 2 decomposition (it has no graph);
//! [`dispatch_check_code`] does the file-level check and then refuses,
//! naming the slices and the symbol:
//!
//! - a code graph whose digest is not the decomposition's `code`;
//! - a symbol rule the graph cannot resolve, or a stale graph (above);
//! - in one slice: a symbol and its whole file both interior (an interior
//!   or `new` rule matches the symbol's path); two interior symbol rules
//!   whose spans overlap (`T` and `T::f`: name the outer one alone); a
//!   symbol both interior and boundary; a boundary symbol in a file that is
//!   interior;
//! - across slices: one slice owning a symbol and another its whole file;
//!   two slices owning the same symbol or symbols whose spans overlap. Two
//!   slices owning different symbols of one file are allowed.
//!
//! It answers, beside the file level: each symbol rule's definitions (span
//! and digests), the files only symbols of which are owned (`partial`,
//! taken out of `uncovered` and `shared`), and the declared symbol seams.
//! [`submission_check_code`] and [`merge_code`] are the symbol-level
//! submission check and merge; the merge's computed seams are ordered for
//! an audit: soft first (nothing else flags them), then hard, file, abi and
//! use.
//!
//! A file two slices changed by symbol is put together by position
//! ([`Merged::spliced`]): new bytes that no graph was built from. The merge
//! is not done until [`splice_check_code`] has proven each such file in a
//! graph of the merged tree: the file is at symbol level there (a file the
//! merged graph floors is refused, naming why); the graph was built from
//! exactly the spliced bytes; every definition inside an owner's symbol
//! rule has the surface and body digests of the owner's submitted graph;
//! every other definition has the base graph's; no name gained or lost a
//! definition; and the bytes outside every owned span are the base's. A
//! definition that encloses the symbols of two or more owners that changed
//! the file (an `impl` block two slices changed methods of) is in no single
//! graph: it is held by count and by the outside digest, and counted as
//! `enclosing` in the proof. Each refusal names the file, the symbol and
//! the side it differs from. [`Merged::text`] says `unproven` for a spliced
//! file until then.
//!
//! [`Merged::text`] prints the hard, FILE and ABI seams in full and the
//! soft and use seams as a count for each reader slice and file with the
//! first [`MERGE_SEAM_SITES_SHOWN`] sites and an `and K more` line;
//! [`Merged::seams_text`] is every seam, and its digest is in the text.
//!
//! Limits, stated: a symbol a submission adds has no users in the base
//! tree, and no seam is computed for it (if it shadows an existing name,
//! that shows as that name's seam only when its surface moved); and
//! the graphs are trusted to be the trees' (their file keys are checked
//! against the manifests for every file compared, their link step is not
//! re-run here).
//!
//! Provenance: written in this repository (packet CTX-3, 2026-12-19;
//! version 2 packet CODE-4, 2026-12-19). No code from other repositories.

use super::code::{CodePort, CodeRefusal, CodeSeam, FileLevel, SeamClass, SymbolFact};
use super::workspace::{self, listable, WorkspacePort};
use crate::digest::sha256;
use crate::ir::harness::{put_bytes, Digest32};
use crate::ir::harness_loop::{
    slice_rule_fault, slice_rule_matches, slice_rules_overlap, Exclusion, SliceRef, SymbolRule,
    MAX_SLICE_SYMBOLS,
};
use om_ir::digest::{hex, unhex};
use om_ir::OmError;

/// The first line of a manifest.
pub const MANIFEST_HEADER: &str = "om-manifest v1";
/// The first line of a decomposition.
pub const DECOMPOSITION_HEADER: &str = "om-decomposition v1";
/// The first line of a decomposition that may name symbols (packet CODE-4).
pub const DECOMPOSITION_HEADER_CODE: &str = "om-decomposition v2";
const ENCODING_VERSION_CODE: u16 = 2;
/// The decomposition encoding's magic.
pub const DECOMPOSITION_MAGIC: &[u8] = b"om-decomposition";
/// The resolved slice encoding's magic.
pub const SLICE_MAGIC: &[u8] = b"om-slice";
const ENCODING_VERSION: u16 = 1;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.slice: {what} ({detail})"))
}

fn shown(bytes: &[u8]) -> String {
    format!("{:?}", String::from_utf8_lossy(bytes))
}

fn digest_of(text: &str) -> Option<Digest32> {
    unhex(text).map(Digest32)
}

fn valid_name(name: &[u8]) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
}

/// The lines of a text, each with its number from 1; a final `\n` ends
/// the last line rather than starting an empty one.
fn lines_of<'a>(text: &'a str, site: &str) -> Result<Vec<(usize, &'a str)>, OmError> {
    let body = text.strip_suffix('\n').unwrap_or(text);
    let mut out = Vec::new();
    for (i, line) in body.split('\n').enumerate() {
        if line.contains('\r') || line.contains('\t') || line.ends_with(' ') {
            return Err(refuse(
                &format!("a {site} line holds a carriage return or a tab, or ends in a space"),
                format!("line={}", i + 1),
            ));
        }
        out.push((i + 1, line));
    }
    Ok(out)
}

// ------------------------------------------------------------------ manifest

/// One file of a manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestEntry {
    pub path: Vec<u8>,
    /// SHA-256 of the bytes.
    pub content: Digest32,
    /// The file key: path, commit and bytes.
    pub key: Digest32,
}

/// A workspace's files at a declared commit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub workspace: Vec<u8>,
    /// The declared commit's raw bytes: 20 (SHA-1) or 32 (SHA-256).
    pub commit: Vec<u8>,
    /// Strictly ascending by path bytes.
    pub entries: Vec<ManifestEntry>,
}

impl Manifest {
    /// Walks `port`: lists its files (leaving out what `exclusions` match)
    /// and reads each. Refuses, naming the path, a listing fault, a listed
    /// path that is excluded, not canonical or out of order, and a file
    /// that cannot be read whole.
    pub fn build(
        port: &mut dyn WorkspacePort,
        workspace_name: &[u8],
        commit: &[u8],
        exclusions: &[Exclusion],
    ) -> Result<Manifest, OmError> {
        if !valid_name(workspace_name) {
            return Err(refuse(
                "a workspace name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                format!("name={}", shown(workspace_name)),
            ));
        }
        if commit.len() != 20 && commit.len() != 32 {
            return Err(refuse(
                "a workspace commit is not 20 bytes (SHA-1) or 32 bytes (SHA-256)",
                format!("commit_len={}", commit.len()),
            ));
        }
        let paths = port.list(exclusions).map_err(|f| {
            refuse(
                "the workspace cannot be listed",
                format!("path={}, fault={:?}", shown(&f.path), f.fault),
            )
        })?;
        let mut entries: Vec<ManifestEntry> = Vec::with_capacity(paths.len());
        for path in paths {
            if !listable(&path) {
                return Err(refuse(
                    "the workspace listed a path that is not canonical or holds a control byte",
                    format!("path={}", shown(&path)),
                ));
            }
            if exclusions.iter().any(|e| e.matches(&path)) {
                return Err(refuse(
                    "the workspace listed an excluded path",
                    format!("path={}", shown(&path)),
                ));
            }
            if entries.last().is_some_and(|e| e.path >= path) {
                return Err(refuse(
                    "the workspace listed its paths out of order or twice",
                    format!("path={}", shown(&path)),
                ));
            }
            let bytes = match port.read(&path, workspace::READ_LIMIT) {
                Ok(b) if b.len() as u64 <= workspace::READ_LIMIT => b,
                Ok(_) => {
                    return Err(refuse(
                        "a listed file cannot be read whole",
                        format!("path={}, fault=TooLarge", shown(&path)),
                    ))
                }
                Err(fault) => {
                    return Err(refuse(
                        "a listed file cannot be read whole",
                        format!("path={}, fault={fault:?}", shown(&path)),
                    ))
                }
            };
            entries.push(ManifestEntry {
                content: sha256(&bytes),
                key: workspace::file_key(&path, commit, &bytes),
                path,
            });
        }
        Ok(Manifest {
            workspace: workspace_name.to_vec(),
            commit: commit.to_vec(),
            entries,
        })
    }

    /// The canonical text (the module docs).
    pub fn text(&self) -> String {
        let mut out = format!(
            "{MANIFEST_HEADER}\nworkspace {}\ncommit {}\n",
            String::from_utf8_lossy(&self.workspace),
            hex(&self.commit)
        );
        for e in &self.entries {
            out.push_str(&format!(
                "file {} {} {}\n",
                e.content,
                e.key,
                String::from_utf8_lossy(&e.path)
            ));
        }
        out
    }

    /// SHA-256 of [`Manifest::text`].
    pub fn digest(&self) -> Digest32 {
        sha256(self.text().as_bytes())
    }

    /// The entry of `path`.
    pub fn get(&self, path: &[u8]) -> Option<&ManifestEntry> {
        self.entries
            .binary_search_by(|e| e.path.as_slice().cmp(path))
            .ok()
            .map(|i| &self.entries[i])
    }

    /// Reads the canonical text, and nothing else: every refusal names its
    /// line. What it reads gives back the same text.
    pub fn parse(text: &[u8]) -> Result<Manifest, OmError> {
        let text = std::str::from_utf8(text)
            .map_err(|e| refuse("a manifest is not UTF-8", format!("at={}", e.valid_up_to())))?;
        if !text.ends_with('\n') {
            return Err(refuse(
                "a manifest does not end in a line feed",
                "last_line",
            ));
        }
        let lines = lines_of(text, "manifest")?;
        let bad = |n: usize, what: &str| refuse(what, format!("line={n}"));
        let mut it = lines.into_iter();
        match it.next() {
            Some((_, l)) if l == MANIFEST_HEADER => {}
            Some((_, _)) | None => {
                return Err(bad(1, "a manifest does not begin with its header line"));
            }
        }
        let workspace = match it.next() {
            Some((n, l)) => match l.strip_prefix("workspace ") {
                Some(w) if valid_name(w.as_bytes()) => w.as_bytes().to_vec(),
                Some(_) | None => {
                    return Err(bad(n, "a manifest's second line is not `workspace <name>`"))
                }
            },
            None => return Err(bad(2, "a manifest's second line is not `workspace <name>`")),
        };
        let commit =
            match it.next() {
                Some((n, l)) => match l.strip_prefix("commit ").and_then(|h| {
                    unhex::<20>(h)
                        .map(Vec::from)
                        .or_else(|| unhex::<32>(h).map(Vec::from))
                }) {
                    Some(c) => c,
                    None => return Err(bad(
                        n,
                        "a manifest's third line is not `commit <40 or 64 lowercase hex digits>`",
                    )),
                },
                None => {
                    return Err(bad(
                        3,
                        "a manifest's third line is not `commit <40 or 64 lowercase hex digits>`",
                    ))
                }
            };
        let mut entries: Vec<ManifestEntry> = Vec::new();
        for (n, l) in it {
            let Some(rest) = l.strip_prefix("file ") else {
                return Err(bad(
                    n,
                    "a manifest line is not `file <content> <key> <path>`",
                ));
            };
            let mut parts = rest.splitn(3, ' ');
            let (Some(c), Some(k), Some(p)) = (parts.next(), parts.next(), parts.next()) else {
                return Err(bad(
                    n,
                    "a manifest line is not `file <content> <key> <path>`",
                ));
            };
            let (Some(content), Some(key)) = (digest_of(c), digest_of(k)) else {
                return Err(bad(
                    n,
                    "a manifest line's digests are not 64 lowercase hex digits each",
                ));
            };
            let path = p.as_bytes().to_vec();
            if !listable(&path) {
                return Err(bad(
                    n,
                    "a manifest path is not canonical or holds a control byte",
                ));
            }
            if entries.last().is_some_and(|e| e.path >= path) {
                return Err(bad(n, "a manifest's paths are not strictly ascending"));
            }
            entries.push(ManifestEntry { path, content, key });
        }
        Ok(Manifest {
            workspace,
            commit,
            entries,
        })
    }
}

// ------------------------------------------------------------- decomposition

/// One slice as the decomposition states it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceSpec {
    pub name: Vec<u8>,
    /// Each list sorted by bytes, each rule once.
    pub interior: Vec<Vec<u8>>,
    pub boundary: Vec<Vec<u8>>,
    pub new: Vec<Vec<u8>>,
    /// Symbols the slice may change (packet CODE-4). Sorted, each once;
    /// empty in a version 1 decomposition.
    pub interior_symbols: Vec<SymbolRule>,
    /// Symbols the slice reads and may not change. Sorted, each once.
    pub boundary_symbols: Vec<SymbolRule>,
}

impl SliceSpec {
    fn put(&self, out: &mut Vec<u8>) {
        put_bytes(out, &self.name);
        for rules in [&self.interior, &self.boundary, &self.new] {
            out.extend_from_slice(&(rules.len() as u32).to_le_bytes());
            for r in rules {
                put_bytes(out, r);
            }
        }
    }

    /// The version 2 slice: the version 1 slice, then the two symbol lists.
    fn put_code(&self, out: &mut Vec<u8>) {
        self.put(out);
        for rules in [&self.interior_symbols, &self.boundary_symbols] {
            out.extend_from_slice(&(rules.len() as u32).to_le_bytes());
            for r in rules {
                put_bytes(out, &r.path);
                put_bytes(out, &r.name);
            }
        }
    }

    /// True when the slice may change `path`: an interior rule matches it.
    pub fn owns(&self, path: &[u8]) -> bool {
        self.interior.iter().any(|r| slice_rule_matches(r, path))
    }

    /// True when the slice may add `path`: an interior or `new` rule
    /// matches it.
    pub fn may_add(&self, path: &[u8]) -> bool {
        self.owns(path) || self.new.iter().any(|r| slice_rule_matches(r, path))
    }

    /// True when a boundary rule matches `path`.
    pub fn reads(&self, path: &[u8]) -> bool {
        self.boundary.iter().any(|r| slice_rule_matches(r, path))
    }

    /// Every interior and `new` rule, with its kind.
    fn owned_rules(&self) -> impl Iterator<Item = (&'static str, &Vec<u8>)> {
        self.interior
            .iter()
            .map(|r| ("interior", r))
            .chain(self.new.iter().map(|r| ("new", r)))
    }
}

/// A decomposition of one base manifest into slices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decomposition {
    /// The base manifest's digest.
    pub base: Digest32,
    /// The digest of the code graph the symbol rules are read against
    /// (packet CODE-4): `Some` exactly for a version 2 decomposition.
    pub code: Option<Digest32>,
    /// Sorted by name, each name once.
    pub slices: Vec<SliceSpec>,
}

// ------------------------------------------------------------------ decomposition parsing

/// Mutable state while reading a decomposition's text form. Extracted from
/// [`Decomposition::parse`] so each line kind is handled by a named method.
struct DecompositionParseState {
    header: bool,
    // Version 2 (packet CODE-4): the `code` line and the symbol rules
    // are words of it alone; under a version 1 header they are unknown
    // lines, as before.
    v2: bool,
    code: Option<Digest32>,
    base: Option<Digest32>,
    slices: Vec<SliceSpec>,
}

impl DecompositionParseState {
    fn new() -> Self {
        Self {
            header: false,
            v2: false,
            code: None,
            base: None,
            slices: Vec::new(),
        }
    }

    fn read_header(&mut self, n: usize, line: &str) -> Result<(), OmError> {
        if line == DECOMPOSITION_HEADER_CODE {
            self.v2 = true;
        } else if line != DECOMPOSITION_HEADER {
            return Err(decomposition_bad(
                n,
                "a decomposition does not begin with `om-decomposition v1`",
                String::new(),
            ));
        }
        self.header = true;
        Ok(())
    }

    fn read_line(&mut self, n: usize, line: &str) -> Result<(), OmError> {
        let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
        match word {
            "code" if self.v2 => self.handle_code(n, rest),
            "interior-symbol" | "boundary-symbol" if self.v2 => {
                self.handle_symbol_rule(n, word, rest)
            }
            "base" => self.handle_base(n, rest),
            "slice" => self.handle_slice(n, rest),
            "interior" | "boundary" | "new" => self.handle_file_rule(n, word, rest),
            other => Err(decomposition_bad(
                n,
                "an unknown decomposition line",
                format!("word={}", shown(other.as_bytes())),
            )),
        }
    }

    fn handle_code(&mut self, n: usize, rest: &str) -> Result<(), OmError> {
        if self.code.is_some() || self.base.is_none() || !self.slices.is_empty() {
            return Err(decomposition_bad(
                n,
                "a decomposition states its code graph twice, before its base, or after a slice",
                String::new(),
            ));
        }
        self.code = Some(digest_of(rest).ok_or_else(|| {
            decomposition_bad(
                n,
                "a code graph digest is not 64 lowercase hex digits",
                String::new(),
            )
        })?);
        Ok(())
    }

    fn handle_symbol_rule(&mut self, n: usize, word: &str, rest: &str) -> Result<(), OmError> {
        let Some(slice) = self.slices.last_mut() else {
            return Err(decomposition_bad(
                n,
                "a rule comes before any slice",
                format!("kind={word}"),
            ));
        };
        let rule = SymbolRule::parse(rest.as_bytes())
            .map_err(|why| decomposition_bad(n, why, format!("rule={}", shown(rest.as_bytes()))))?;
        let list = if word == "interior-symbol" {
            &mut slice.interior_symbols
        } else {
            &mut slice.boundary_symbols
        };
        if list.contains(&rule) {
            return Err(decomposition_bad(
                n,
                "a rule is stated twice in one list",
                format!("kind={word}, rule={}", shown(rest.as_bytes())),
            ));
        }
        if list.len() >= MAX_SLICE_SYMBOLS {
            return Err(decomposition_bad(
                n,
                "a slice states more symbol rules than the limit",
                format!("kind={word}, max={MAX_SLICE_SYMBOLS}"),
            ));
        }
        list.push(rule);
        Ok(())
    }

    fn handle_base(&mut self, n: usize, rest: &str) -> Result<(), OmError> {
        if self.base.is_some() || !self.slices.is_empty() {
            return Err(decomposition_bad(
                n,
                "a decomposition states its base twice, or after a slice",
                String::new(),
            ));
        }
        self.base = Some(digest_of(rest).ok_or_else(|| {
            decomposition_bad(n, "a base is not 64 lowercase hex digits", String::new())
        })?);
        Ok(())
    }

    fn handle_slice(&mut self, n: usize, rest: &str) -> Result<(), OmError> {
        if self.base.is_none() {
            return Err(decomposition_bad(
                n,
                "a slice comes before the base",
                String::new(),
            ));
        }
        if self.v2 && self.code.is_none() {
            return Err(decomposition_bad(
                n,
                "a slice comes before the code graph digest",
                String::new(),
            ));
        }
        if !valid_name(rest.as_bytes()) {
            return Err(decomposition_bad(
                n,
                "a slice name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                format!("name={}", shown(rest.as_bytes())),
            ));
        }
        if self.slices.iter().any(|s| s.name == rest.as_bytes()) {
            return Err(decomposition_bad(
                n,
                "a slice name is used twice",
                format!("name={}", shown(rest.as_bytes())),
            ));
        }
        self.slices.push(SliceSpec {
            name: rest.as_bytes().to_vec(),
            interior: Vec::new(),
            boundary: Vec::new(),
            new: Vec::new(),
            interior_symbols: Vec::new(),
            boundary_symbols: Vec::new(),
        });
        Ok(())
    }

    fn handle_file_rule(&mut self, n: usize, word: &str, rest: &str) -> Result<(), OmError> {
        let Some(slice) = self.slices.last_mut() else {
            return Err(decomposition_bad(
                n,
                "a rule comes before any slice",
                format!("kind={word}"),
            ));
        };
        let rule = rest.as_bytes().to_vec();
        if let Some(why) = slice_rule_fault(&rule, word == "new") {
            return Err(decomposition_bad(n, why, format!("rule={}", shown(&rule))));
        }
        let list = match word {
            "interior" => &mut slice.interior,
            "boundary" => &mut slice.boundary,
            "new" => &mut slice.new,
            other => {
                return Err(decomposition_bad(
                    n,
                    "an unknown rule kind",
                    format!("kind={}", shown(other.as_bytes())),
                ))
            }
        };
        if list.contains(&rule) {
            return Err(decomposition_bad(
                n,
                "a rule is stated twice in one list",
                format!("kind={word}, rule={}", shown(&rule)),
            ));
        }
        list.push(rule);
        Ok(())
    }

    fn finish(self) -> Result<Decomposition, OmError> {
        if !self.header {
            return Err(refuse(
                "a decomposition has no header line",
                "lines=blank_or_comment",
            ));
        }
        let Some(base) = self.base else {
            return Err(refuse("a decomposition states no base", "base=none"));
        };
        if self.v2 && self.code.is_none() {
            return Err(refuse(
                "a version 2 decomposition states no code graph digest",
                "code=none",
            ));
        }
        if self.slices.is_empty() {
            return Err(refuse("a decomposition states no slice", "slices=0"));
        }
        let mut slices = self.slices;
        for s in &mut slices {
            s.interior.sort();
            s.boundary.sort();
            s.new.sort();
            s.interior_symbols.sort();
            s.boundary_symbols.sort();
        }
        slices.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(Decomposition {
            base,
            code: self.code,
            slices,
        })
    }
}

fn decomposition_bad(n: usize, what: &str, detail: String) -> OmError {
    refuse(
        what,
        if detail.is_empty() {
            format!("line={n}")
        } else {
            format!("line={n}, {detail}")
        },
    )
}

impl Decomposition {
    /// Reads the text format of the module docs.
    pub fn parse(text: &[u8]) -> Result<Decomposition, OmError> {
        let text = std::str::from_utf8(text).map_err(|e| {
            refuse(
                "a decomposition is not UTF-8",
                format!("at={}", e.valid_up_to()),
            )
        })?;
        let mut state = DecompositionParseState::new();
        for (n, line) in lines_of(text, "decomposition")? {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if !state.header {
                state.read_header(n, line)?;
                continue;
            }
            state.read_line(n, line)?;
        }
        state.finish()
    }

    /// The canonical encoding (the module docs): version 1 without a code
    /// graph, byte for byte as before packet CODE-4; version 2 with one.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(DECOMPOSITION_MAGIC);
        match &self.code {
            None => {
                out.extend_from_slice(&ENCODING_VERSION.to_le_bytes());
                out.extend_from_slice(&self.base.0);
            }
            Some(code) => {
                out.extend_from_slice(&ENCODING_VERSION_CODE.to_le_bytes());
                out.extend_from_slice(&self.base.0);
                out.extend_from_slice(&code.0);
            }
        }
        out.extend_from_slice(&(self.slices.len() as u32).to_le_bytes());
        for s in &self.slices {
            if self.code.is_some() {
                s.put_code(&mut out);
            } else {
                s.put(&mut out);
            }
        }
        out
    }

    /// SHA-256 of [`Decomposition::encode`].
    pub fn digest(&self) -> Digest32 {
        sha256(&self.encode())
    }

    pub fn slice(&self, name: &[u8]) -> Option<&SliceSpec> {
        self.slices.iter().find(|s| s.name == name)
    }
}

// ------------------------------------------------------------------ dispatch

/// One slice resolved against the base manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedSlice {
    pub spec: SliceSpec,
    pub decomposition: Digest32,
    pub base: Digest32,
    /// The base files its interior rules match, with their keys, by path.
    pub interior: Vec<(Vec<u8>, Digest32)>,
    /// The base files its boundary rules match, with their keys, by path.
    pub boundary: Vec<(Vec<u8>, Digest32)>,
    /// The code graph its symbol rules were resolved in (packet CODE-4):
    /// `Some` exactly under a version 2 decomposition.
    pub code: Option<Digest32>,
    /// Its interior symbol rules with their definitions in the base tree,
    /// in rule order.
    pub interior_symbols: Vec<ResolvedSymbol>,
    /// Its boundary symbol rules, the same way.
    pub boundary_symbols: Vec<ResolvedSymbol>,
}

/// One symbol rule resolved in the base tree's code graph: every
/// definition of the name in the file, in span order (never empty).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedSymbol {
    pub rule: SymbolRule,
    /// The file key the spans are true of: the base manifest's.
    pub file_key: Digest32,
    pub defs: Vec<SymbolDef>,
}

/// One definition: its span and its digests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymbolDef {
    /// Byte span in the file.
    pub start: u32,
    pub end: u32,
    pub surface: Digest32,
    pub body: Digest32,
}

impl ResolvedSlice {
    /// The canonical encoding (the module docs).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(SLICE_MAGIC);
        let Some(code) = &self.code else {
            out.extend_from_slice(&ENCODING_VERSION.to_le_bytes());
            out.extend_from_slice(&self.decomposition.0);
            out.extend_from_slice(&self.base.0);
            self.spec.put(&mut out);
            for files in [&self.interior, &self.boundary] {
                out.extend_from_slice(&(files.len() as u32).to_le_bytes());
                for (p, k) in files {
                    put_bytes(&mut out, p);
                    out.extend_from_slice(&k.0);
                }
            }
            return out;
        };
        out.extend_from_slice(&ENCODING_VERSION_CODE.to_le_bytes());
        out.extend_from_slice(&self.decomposition.0);
        out.extend_from_slice(&self.base.0);
        out.extend_from_slice(&code.0);
        self.spec.put_code(&mut out);
        for files in [&self.interior, &self.boundary] {
            out.extend_from_slice(&(files.len() as u32).to_le_bytes());
            for (p, k) in files {
                put_bytes(&mut out, p);
                out.extend_from_slice(&k.0);
            }
        }
        for symbols in [&self.interior_symbols, &self.boundary_symbols] {
            out.extend_from_slice(&(symbols.len() as u32).to_le_bytes());
            for s in symbols {
                put_bytes(&mut out, &s.rule.path);
                put_bytes(&mut out, &s.rule.name);
                out.extend_from_slice(&s.file_key.0);
                out.extend_from_slice(&(s.defs.len() as u32).to_le_bytes());
                for d in &s.defs {
                    out.extend_from_slice(&d.start.to_le_bytes());
                    out.extend_from_slice(&d.end.to_le_bytes());
                    out.extend_from_slice(&d.surface.0);
                    out.extend_from_slice(&d.body.0);
                }
            }
        }
        out
    }

    pub fn digest(&self) -> Digest32 {
        sha256(&self.encode())
    }

    /// The slice a run carries in its plan.
    pub fn slice_ref(&self) -> SliceRef {
        SliceRef {
            name: self.spec.name.clone(),
            decomposition: self.decomposition,
            slice: self.digest(),
            interior: self.spec.interior.clone(),
            boundary: self.spec.boundary.clone(),
            new: self.spec.new.clone(),
            interior_symbols: self.spec.interior_symbols.clone(),
            boundary_symbols: self.spec.boundary_symbols.clone(),
        }
    }
}

/// A boundary file of one slice in another's interior.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Seam {
    pub owner: Vec<u8>,
    pub reader: Vec<u8>,
    pub path: Vec<u8>,
    /// The base file's key.
    pub key: Digest32,
}

/// What [`dispatch_check`] answers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dispatch {
    pub decomposition: Digest32,
    pub base: Digest32,
    /// In the decomposition's order (by name).
    pub slices: Vec<ResolvedSlice>,
    /// Base files in no slice's interior, by path.
    pub uncovered: Vec<Vec<u8>>,
    /// Boundary files in no slice's interior, by path.
    pub shared: Vec<Vec<u8>>,
    /// Ordered by owner, reader, path.
    pub seams: Vec<Seam>,
    /// The code graph (packet CODE-4): `Some` exactly under a version 2
    /// decomposition; the three lists below are empty without it.
    pub code: Option<Digest32>,
    /// Base files no interior file rule covers and some interior symbol
    /// rule names: only those symbols may change. By path. Such a file is
    /// not in `uncovered`.
    pub partial: Vec<Vec<u8>>,
    /// Ordered by owner, reader, path, name.
    pub symbol_seams: Vec<SymbolSeam>,
}

/// A symbol one slice reads (by a boundary symbol rule, or inside a
/// boundary file) that another may change (by an interior symbol rule, or
/// inside an interior file).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SymbolSeam {
    pub owner: Vec<u8>,
    pub reader: Vec<u8>,
    pub path: Vec<u8>,
    pub name: Vec<u8>,
    /// The surfaces of its definitions in the base tree, in span order.
    pub surfaces: Vec<Digest32>,
}

impl Dispatch {
    pub fn slice(&self, name: &[u8]) -> Option<&ResolvedSlice> {
        self.slices.iter().find(|s| s.spec.name == name)
    }

    /// Deterministic text, digests included.
    pub fn text(&self) -> String {
        let mut out = format!(
            "decomposition sha256={}\nbase sha256={}\nslices {}\n",
            self.decomposition,
            self.base,
            self.slices.len()
        );
        for s in &self.slices {
            out.push_str(&format!(
                "slice {} sha256={} interior={} boundary={} new={}\n",
                String::from_utf8_lossy(&s.spec.name),
                s.digest(),
                s.interior.len(),
                s.boundary.len(),
                s.spec.new.len()
            ));
            for (kind, files) in [("interior", &s.interior), ("boundary", &s.boundary)] {
                for (p, k) in files {
                    out.push_str(&format!(
                        "  {kind} {} key={k}\n",
                        String::from_utf8_lossy(p)
                    ));
                }
            }
            for r in &s.spec.new {
                out.push_str(&format!("  new {}\n", String::from_utf8_lossy(r)));
            }
        }
        for (title, list) in [("uncovered", &self.uncovered), ("shared", &self.shared)] {
            out.push_str(&format!("{title} {}\n", list.len()));
            for p in list {
                out.push_str(&format!("  {}\n", String::from_utf8_lossy(p)));
            }
        }
        out.push_str(&format!("seams {}\n", self.seams.len()));
        for s in &self.seams {
            out.push_str(&format!(
                "  seam owner={} reader={} path={} key={}\n",
                String::from_utf8_lossy(&s.owner),
                String::from_utf8_lossy(&s.reader),
                String::from_utf8_lossy(&s.path),
                s.key
            ));
        }
        let Some(code) = &self.code else {
            return out;
        };
        out.push_str(&format!("code sha256={code}\n"));
        for s in &self.slices {
            for (kind, symbols) in [
                ("interior-symbol", &s.interior_symbols),
                ("boundary-symbol", &s.boundary_symbols),
            ] {
                for sym in symbols {
                    for d in &sym.defs {
                        out.push_str(&format!(
                            "  {} {kind} {} bytes {}..{} surface={} body={}\n",
                            String::from_utf8_lossy(&s.spec.name),
                            sym.rule.text(),
                            d.start,
                            d.end,
                            d.surface,
                            d.body
                        ));
                    }
                }
            }
        }
        out.push_str(&format!("partial {}\n", self.partial.len()));
        for p in &self.partial {
            out.push_str(&format!("  {}\n", String::from_utf8_lossy(p)));
        }
        out.push_str(&format!("symbol seams {}\n", self.symbol_seams.len()));
        for s in &self.symbol_seams {
            out.push_str(&format!(
                "  symbol-seam owner={} reader={} symbol={}::{}\n",
                String::from_utf8_lossy(&s.owner),
                String::from_utf8_lossy(&s.reader),
                String::from_utf8_lossy(&s.path),
                String::from_utf8_lossy(&s.name)
            ));
        }
        out
    }
}

/// The longer of two overlapping rules: the root of the paths they share.
fn shared_root<'a>(a: &'a [u8], b: &'a [u8]) -> &'a [u8] {
    if a.len() >= b.len() {
        a
    } else {
        b
    }
}

/// The dispatch check of the module docs. A decomposition that names a
/// code graph (version 2) is refused here: its symbol rules name nothing
/// without the graph, and [`dispatch_check_code`] reads them against it.
pub fn dispatch_check(d: &Decomposition, base: &Manifest) -> Result<Dispatch, OmError> {
    if let Some(code) = &d.code {
        return Err(refuse(
            "a version 2 decomposition is checked against its code graph, and none was given",
            format!("code={code}"),
        ));
    }
    dispatch_files(d, base)
}

/// The file level of the dispatch check: every rule of a version 1
/// decomposition, and the file rules of a version 2 one.
fn dispatch_files(d: &Decomposition, base: &Manifest) -> Result<Dispatch, OmError> {
    let base_digest = base.digest();
    if base_digest != d.base {
        return Err(refuse(
            "the base manifest is not the one the decomposition names",
            format!("decomposition_base={}, manifest={base_digest}", d.base),
        ));
    }
    for s in &d.slices {
        for (kind, owned) in s.owned_rules() {
            if let Some(read) = s.boundary.iter().find(|b| slice_rules_overlap(owned, b)) {
                return Err(refuse(
                    "a path is both interior and boundary in one slice",
                    format!(
                        "slice={}, path={}, {kind}={}, boundary={}",
                        shown(&s.name),
                        shown(shared_root(owned, read)),
                        shown(owned),
                        shown(read)
                    ),
                ));
            }
        }
    }
    for (i, a) in d.slices.iter().enumerate() {
        for b in &d.slices[i + 1..] {
            for (ka, ra) in a.owned_rules() {
                if let Some((kb, rb)) = b.owned_rules().find(|(_, rb)| slice_rules_overlap(ra, rb))
                {
                    return Err(refuse(
                        "two slices own a common path",
                        format!(
                            "slices={},{}, path={}, {}.{ka}={}, {}.{kb}={}",
                            shown(&a.name),
                            shown(&b.name),
                            shown(shared_root(ra, rb)),
                            String::from_utf8_lossy(&a.name),
                            shown(ra),
                            String::from_utf8_lossy(&b.name),
                            shown(rb)
                        ),
                    ));
                }
            }
        }
    }
    let mut slices = Vec::with_capacity(d.slices.len());
    for s in &d.slices {
        for (kind, rules) in [("interior", &s.interior), ("boundary", &s.boundary)] {
            for r in rules {
                if !base.entries.iter().any(|e| slice_rule_matches(r, &e.path)) {
                    return Err(refuse(
                        "a rule matches no file of the base manifest",
                        format!("slice={}, {kind}={}", shown(&s.name), shown(r)),
                    ));
                }
            }
        }
        let files = |pick: &dyn Fn(&[u8]) -> bool| -> Vec<(Vec<u8>, Digest32)> {
            base.entries
                .iter()
                .filter(|e| pick(&e.path))
                .map(|e| (e.path.clone(), e.key))
                .collect()
        };
        slices.push(ResolvedSlice {
            spec: s.clone(),
            decomposition: d.digest(),
            base: base_digest,
            interior: files(&|p| s.owns(p)),
            boundary: files(&|p| s.reads(p)),
            code: None,
            interior_symbols: Vec::new(),
            boundary_symbols: Vec::new(),
        });
    }
    let owner_of = |path: &[u8]| d.slices.iter().find(|s| s.owns(path));
    let uncovered = base
        .entries
        .iter()
        .filter(|e| owner_of(&e.path).is_none())
        .map(|e| e.path.clone())
        .collect();
    let mut shared: Vec<Vec<u8>> = Vec::new();
    let mut seams = Vec::new();
    for reader in &slices {
        for (path, key) in &reader.boundary {
            match owner_of(path) {
                Some(owner) => seams.push(Seam {
                    owner: owner.name.clone(),
                    reader: reader.spec.name.clone(),
                    path: path.clone(),
                    key: *key,
                }),
                None => shared.push(path.clone()),
            }
        }
    }
    shared.sort();
    shared.dedup();
    seams.sort();
    Ok(Dispatch {
        decomposition: d.digest(),
        base: base_digest,
        slices,
        uncovered,
        shared,
        seams,
        code: None,
        partial: Vec::new(),
        symbol_seams: Vec::new(),
    })
}

// --------------------------------------------------------------- submissions

/// What happened to one path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChangeKind {
    Changed,
    Added,
    Deleted,
}

impl ChangeKind {
    pub fn name(&self) -> &'static str {
        match self {
            ChangeKind::Changed => "changed",
            ChangeKind::Added => "added",
            ChangeKind::Deleted => "deleted",
        }
    }
}

/// One changed path of a submission, with its base and submitted keys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    pub path: Vec<u8>,
    pub kind: ChangeKind,
    /// File key in the base; `None` for an added path.
    pub old: Option<Digest32>,
    /// File key in the submission; `None` for a deleted path.
    pub new: Option<Digest32>,
}

/// A slice's change set, by path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangeSet {
    pub slice: Vec<u8>,
    pub changes: Vec<Change>,
    /// The interior symbols whose bytes changed (packet CODE-4), by path
    /// and name. Empty for a file-level submission.
    pub symbols: Vec<SymbolChange>,
}

/// One interior symbol a submission changed: every definition of the name
/// in the file, compared in span order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolChange {
    pub path: Vec<u8>,
    pub name: Vec<u8>,
    /// True when a definition's surface digest changed: what its users
    /// depend on moved. False: only bodies changed.
    pub surface: bool,
}

impl ChangeSet {
    pub fn text(&self) -> String {
        let mut out = format!(
            "slice {} changes={}\n",
            String::from_utf8_lossy(&self.slice),
            self.changes.len()
        );
        let key = |k: &Option<Digest32>| k.map(|d| d.to_string()).unwrap_or_else(|| "-".into());
        for c in &self.changes {
            out.push_str(&format!(
                "  {} {} {} -> {}\n",
                c.kind.name(),
                String::from_utf8_lossy(&c.path),
                key(&c.old),
                key(&c.new)
            ));
        }
        for s in &self.symbols {
            out.push_str(&format!(
                "  symbol {}::{} {}\n",
                String::from_utf8_lossy(&s.path),
                String::from_utf8_lossy(&s.name),
                if s.surface { "surface" } else { "body" }
            ));
        }
        out
    }
}

/// The changes from `base` to `submitted`, by content, by path.
fn changes(base: &Manifest, submitted: &Manifest) -> Vec<Change> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    let (a, b) = (&base.entries, &submitted.entries);
    while i < a.len() || j < b.len() {
        match (a.get(i), b.get(j)) {
            (Some(x), Some(y)) if x.path == y.path => {
                if x.content != y.content {
                    out.push(Change {
                        path: x.path.clone(),
                        kind: ChangeKind::Changed,
                        old: Some(x.key),
                        new: Some(y.key),
                    });
                }
                i += 1;
                j += 1;
            }
            (Some(x), Some(y)) if x.path < y.path => {
                out.push(Change {
                    path: x.path.clone(),
                    kind: ChangeKind::Deleted,
                    old: Some(x.key),
                    new: None,
                });
                i += 1;
            }
            (Some(x), None) => {
                out.push(Change {
                    path: x.path.clone(),
                    kind: ChangeKind::Deleted,
                    old: Some(x.key),
                    new: None,
                });
                i += 1;
            }
            (Some(_) | None, Some(y)) => {
                out.push(Change {
                    path: y.path.clone(),
                    kind: ChangeKind::Added,
                    old: None,
                    new: Some(y.key),
                });
                j += 1;
            }
            (None, None) => break,
        }
    }
    out
}

/// The submission check of the module docs: the slice's change set, or a
/// refusal naming every path it changed outside its interior.
pub fn submission_check(
    base: &Manifest,
    slice: &SliceSpec,
    submitted: &Manifest,
) -> Result<ChangeSet, OmError> {
    if (&submitted.workspace, &submitted.commit) != (&base.workspace, &base.commit) {
        return Err(refuse(
            "a submission names another workspace or commit than the base",
            format!(
                "slice={}, base={}@{}, submitted={}@{}",
                shown(&slice.name),
                String::from_utf8_lossy(&base.workspace),
                hex(&base.commit),
                String::from_utf8_lossy(&submitted.workspace),
                hex(&submitted.commit)
            ),
        ));
    }
    let all = changes(base, submitted);
    let outside: Vec<String> = all
        .iter()
        .filter(|c| match c.kind {
            ChangeKind::Changed | ChangeKind::Deleted => !slice.owns(&c.path),
            ChangeKind::Added => !slice.may_add(&c.path),
        })
        .map(|c| format!("{} {}", c.kind.name(), String::from_utf8_lossy(&c.path)))
        .collect();
    if !outside.is_empty() {
        return Err(refuse(
            "a submission changes paths outside its slice's interior",
            format!(
                "slice={}, outside=[{}]",
                shown(&slice.name),
                outside.join(", ")
            ),
        ));
    }
    Ok(ChangeSet {
        slice: slice.name.clone(),
        changes: all,
        symbols: Vec::new(),
    })
}

/// A seam whose path the merge moved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MovedSeam {
    pub owner: Vec<u8>,
    pub reader: Vec<u8>,
    pub path: Vec<u8>,
    pub old: Digest32,
    /// `None` when the owner deleted it.
    pub new: Option<Digest32>,
}

/// What [`merge`] answers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Merged {
    pub manifest: Manifest,
    pub digest: Digest32,
    /// One per submission, by slice name.
    pub changes: Vec<ChangeSet>,
    /// Ordered by owner, reader, path.
    pub moved: Vec<MovedSeam>,
    /// The code graph (packet CODE-4): `Some` exactly for [`merge_code`];
    /// the three lists below are empty without it.
    pub code: Option<Digest32>,
    /// The declared symbol seams that moved. Ordered by owner, reader,
    /// path, name.
    pub moved_symbols: Vec<MovedSymbol>,
    /// The seams the code graphs compute for every symbol whose surface a
    /// submission changed, in audit order (soft, hard, file, abi, use),
    /// then by owner, reader, path and line.
    pub code_moved: Vec<CodeMoved>,
    /// The bytes of each file two or more slices changed by symbol, put
    /// together from the base and each owner's spans. By path. These are
    /// new bytes no graph was built from: [`splice_check_code`] proves
    /// them against a graph of the merged tree and fills `splice_proofs`;
    /// until then the text says `unproven`.
    pub spliced: Vec<(Vec<u8>, Vec<u8>)>,
    /// One proof per spliced file, by path, once [`splice_check_code`]
    /// has passed; empty before.
    pub splice_proofs: Vec<SpliceProof>,
}

/// What [`splice_check_code`] proved of one spliced file in the graph of
/// the merged tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpliceProof {
    pub path: Vec<u8>,
    /// The key of the spliced bytes, the merged manifest's and the merged
    /// graph's.
    pub key: Digest32,
    /// Definitions the merged graph holds for the file.
    pub definitions: u32,
    /// Of them, those inside an owner's symbol rule, equal to the owner's
    /// submitted graph.
    pub owned: u32,
    /// Those equal to the base graph's.
    pub base: u32,
    /// Those that enclose symbols of two or more owners that changed the
    /// file (an `impl` whose methods two slices changed): no single graph
    /// holds their digests, so they are held by count and by the digest of
    /// the bytes outside every owned span.
    pub enclosing: u32,
}

/// How many soft and use sites [`Merged::text`] prints for each reader
/// slice and file before the `and K more` line. The hard, FILE and ABI
/// seams are always printed in full; [`Merged::seams_text`] is every seam.
pub const MERGE_SEAM_SITES_SHOWN: usize = 3;

/// A declared symbol seam the merge moved.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MovedSymbol {
    pub owner: Vec<u8>,
    pub reader: Vec<u8>,
    pub path: Vec<u8>,
    pub name: Vec<u8>,
    /// `surface`: the graph of the owner's tree gives another surface;
    /// `gone`: it holds no such symbol; `file`: it cannot say (the file is
    /// at file level only there, or gone), so the seam counts as moved.
    pub how: &'static str,
}

/// One computed seam: a site that depends on a symbol whose surface the
/// slice `owner` changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeMoved {
    pub class: SeamClass,
    pub owner: Vec<u8>,
    /// The slice whose interior holds the site; `-` when none does.
    pub reader: Vec<u8>,
    /// The tree the site was found in: `base`, or the name of the slice
    /// whose submitted tree holds it.
    pub tree: Vec<u8>,
    pub path: Vec<u8>,
    /// The site's line and byte span; line 0 and an empty span for a FILE
    /// seam, which is the whole file.
    pub line: u32,
    pub start: u32,
    pub end: u32,
    pub within: Option<Vec<u8>>,
    pub why: String,
}

impl Merged {
    pub fn text(&self) -> String {
        let mut out = self.summary_text();
        out.push_str(&self.moved_seams_text());
        if self.code.is_some() {
            out.push_str(&self.code_text());
            out.push_str(&self.spliced_text());
        }
        out
    }

    /// The merged header and the per-submission change sets.
    pub fn summary_text(&self) -> String {
        let mut out = format!(
            "merged sha256={} files={}\n",
            self.digest,
            self.manifest.entries.len()
        );
        for c in &self.changes {
            out.push_str(&c.text());
        }
        out
    }

    /// The moved (declared) seams section.
    pub fn moved_seams_text(&self) -> String {
        let mut out = format!("moved seams {}\n", self.moved.len());
        for m in &self.moved {
            out.push_str(&format!(
                "  moved owner={} reader={} path={} {} -> {}\n",
                String::from_utf8_lossy(&m.owner),
                String::from_utf8_lossy(&m.reader),
                String::from_utf8_lossy(&m.path),
                m.old,
                m.new.map(|d| d.to_string()).unwrap_or_else(|| "-".into())
            ));
        }
        out
    }

    /// The code-graph section. Empty when this merge has no code graph.
    pub fn code_text(&self) -> String {
        let Some(code) = &self.code else {
            return String::new();
        };
        let mut out = String::new();
        out.push_str(&format!("code sha256={code}\n"));
        out.push_str(&format!(
            "moved symbol seams {}\n",
            self.moved_symbols.len()
        ));
        for m in &self.moved_symbols {
            out.push_str(&format!(
                "  moved-symbol owner={} reader={} symbol={}::{} {}\n",
                String::from_utf8_lossy(&m.owner),
                String::from_utf8_lossy(&m.reader),
                String::from_utf8_lossy(&m.path),
                String::from_utf8_lossy(&m.name),
                m.how
            ));
        }
        out.push_str(&format!("computed seams {}\n", self.code_moved.len()));
        for class in [
            SeamClass::Soft,
            SeamClass::Hard,
            SeamClass::File,
            SeamClass::Abi,
            SeamClass::Use,
        ] {
            out.push_str(&format!(
                "  {} {}\n",
                class.name(),
                self.code_moved.iter().filter(|m| m.class == class).count()
            ));
        }
        // Nothing is hidden by the bound below: this is the digest of
        // every seam's line, the text `seams_text` gives.
        out.push_str(&format!(
            "computed seams sha256={}\n",
            sha256(self.seams_text().as_bytes())
        ));
        out.push_str(&self.code_moved_text());
        out
    }

    /// The per-class computed-seam listing.
    pub fn code_moved_text(&self) -> String {
        let mut out = String::new();
        // The audit order: soft, hard, file, abi, use. A reader must act
        // on the hard, FILE and ABI seams, so each is printed; the soft
        // and use seams are counted for each reader slice and file, with
        // the first sites.
        for class in [
            SeamClass::Soft,
            SeamClass::Hard,
            SeamClass::File,
            SeamClass::Abi,
            SeamClass::Use,
        ] {
            let of_class = || self.code_moved.iter().filter(move |m| m.class == class);
            match class {
                SeamClass::Hard | SeamClass::File | SeamClass::Abi => {
                    for m in of_class() {
                        out.push_str(&seam_line(m));
                    }
                }
                SeamClass::Soft | SeamClass::Use => {
                    let mut groups: Vec<(&[u8], &[u8], Vec<&CodeMoved>)> = Vec::new();
                    for m in of_class() {
                        match groups
                            .iter_mut()
                            .find(|(r, p, _)| *r == m.reader.as_slice() && *p == m.path.as_slice())
                        {
                            Some((_, _, list)) => list.push(m),
                            None => groups.push((&m.reader, &m.path, vec![m])),
                        }
                    }
                    groups.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
                    for (reader, path, list) in groups {
                        out.push_str(&format!(
                            "  {} reader={} file={} sites={}\n",
                            class.name(),
                            String::from_utf8_lossy(reader),
                            String::from_utf8_lossy(path),
                            list.len()
                        ));
                        for m in list.iter().take(MERGE_SEAM_SITES_SHOWN) {
                            out.push_str("  ");
                            out.push_str(&seam_line(m));
                        }
                        if list.len() > MERGE_SEAM_SITES_SHOWN {
                            out.push_str(&format!(
                                "    and {} more\n",
                                list.len() - MERGE_SEAM_SITES_SHOWN
                            ));
                        }
                    }
                }
            }
        }
        out
    }

    /// The spliced-files section.
    pub fn spliced_text(&self) -> String {
        let mut out = format!("spliced {}\n", self.spliced.len());
        for (p, b) in &self.spliced {
            let proof = match self.splice_proofs.iter().find(|x| x.path == *p) {
                Some(x) => format!(
                    "proven in the merged graph: definitions={} owned={} base={} enclosing={}",
                    x.definitions, x.owned, x.base, x.enclosing
                ),
                None => "unproven: not checked against a graph of the merged tree".to_string(),
            };
            out.push_str(&format!(
                "  {} sha256={} {proof}\n",
                String::from_utf8_lossy(p),
                sha256(b)
            ));
        }
        out
    }

    /// Every computed seam, one line each, in audit order: the full list
    /// [`Merged::text`] bounds. Its SHA-256 is the `computed seams sha256`
    /// line of that text.
    pub fn seams_text(&self) -> String {
        self.code_moved.iter().map(seam_line).collect()
    }
}

/// One computed seam as a line of text.
fn seam_line(m: &CodeMoved) -> String {
    format!(
        "  {} owner={} reader={} tree={} {}:{}{}: {}\n",
        m.class.name(),
        String::from_utf8_lossy(&m.owner),
        String::from_utf8_lossy(&m.reader),
        String::from_utf8_lossy(&m.tree),
        String::from_utf8_lossy(&m.path),
        m.line,
        match &m.within {
            Some(w) => format!(" in {}", String::from_utf8_lossy(w)),
            None => String::new(),
        },
        m.why
    )
}

/// The merge of the module docs. `submissions` names each submitting slice
/// once; a slice that does not submit changes nothing.
pub fn merge(
    d: &Decomposition,
    base: &Manifest,
    submissions: &[(Vec<u8>, Manifest)],
) -> Result<Merged, OmError> {
    // A version 2 decomposition is refused here by the dispatch check:
    // its merge is [`merge_code`].
    let dispatch = dispatch_check(d, base)?;
    let mut sets: Vec<(ChangeSet, &Manifest)> = Vec::with_capacity(submissions.len());
    for (name, submitted) in submissions {
        let Some(spec) = d.slice(name) else {
            return Err(refuse(
                "a submission names no slice of the decomposition",
                format!("slice={}", shown(name)),
            ));
        };
        if sets.iter().any(|(c, _)| &c.slice == name) {
            return Err(refuse(
                "a slice submits twice",
                format!("slice={}", shown(name)),
            ));
        }
        sets.push((submission_check(base, spec, submitted)?, submitted));
    }
    sets.sort_by(|a, b| a.0.slice.cmp(&b.0.slice));
    let mut by_path: Vec<(&[u8], &[u8])> = Vec::new();
    for (set, _) in &sets {
        for c in &set.changes {
            if let Some((_, other)) = by_path.iter().find(|(p, _)| *p == c.path.as_slice()) {
                return Err(refuse(
                    "two submissions change one path",
                    format!(
                        "slices={},{}, path={}",
                        shown(other),
                        shown(&set.slice),
                        shown(&c.path)
                    ),
                ));
            }
            by_path.push((&c.path, &set.slice));
        }
    }
    let mut entries = base.entries.clone();
    for (set, submitted) in &sets {
        for c in &set.changes {
            let at = entries.binary_search_by(|e| e.path.cmp(&c.path));
            match (c.kind, at, submitted.get(&c.path)) {
                (ChangeKind::Deleted, Ok(i), _) => {
                    entries.remove(i);
                }
                (ChangeKind::Changed, Ok(i), Some(e)) => entries[i] = e.clone(),
                (ChangeKind::Added, Err(i), Some(e)) => entries.insert(i, e.clone()),
                (ChangeKind::Deleted, Err(_), _)
                | (ChangeKind::Changed, Ok(_) | Err(_), None)
                | (ChangeKind::Changed, Err(_), Some(_))
                | (ChangeKind::Added, Ok(_), _)
                | (ChangeKind::Added, Err(_), None) => {
                    return Err(refuse(
                        "a change does not apply to the merge as it stands",
                        format!(
                            "slice={}, path={}, kind={}",
                            shown(&set.slice),
                            shown(&c.path),
                            c.kind.name()
                        ),
                    ))
                }
            }
        }
    }
    let manifest = Manifest {
        workspace: base.workspace.clone(),
        commit: base.commit.clone(),
        entries,
    };
    let moved = dispatch
        .seams
        .iter()
        .filter_map(|s| {
            let now = manifest.get(&s.path).map(|e| e.key);
            (now != Some(s.key)).then(|| MovedSeam {
                owner: s.owner.clone(),
                reader: s.reader.clone(),
                path: s.path.clone(),
                old: s.key,
                new: now,
            })
        })
        .collect();
    Ok(Merged {
        digest: manifest.digest(),
        manifest,
        changes: sets.into_iter().map(|(c, _)| c).collect(),
        moved,
        code: None,
        moved_symbols: Vec::new(),
        code_moved: Vec::new(),
        spliced: Vec::new(),
        splice_proofs: Vec::new(),
    })
}

// ------------------------------------------------------------- symbol level

/// One slice's submission to [`merge_code`]: its name, its submitted
/// manifest, and the code graph of its submitted tree.
pub struct CodeSubmission<'a> {
    pub slice: Vec<u8>,
    pub manifest: &'a Manifest,
    pub code: &'a dyn CodePort,
}

fn spans_overlap(a: &[SymbolDef], b: &[SymbolDef]) -> bool {
    a.iter()
        .any(|x| b.iter().any(|y| x.start < y.end && y.start < x.end))
}

fn defs_of(facts: &[SymbolFact]) -> Vec<SymbolDef> {
    facts
        .iter()
        .map(|f| SymbolDef {
            start: f.start,
            end: f.end,
            surface: f.surface,
            body: f.body,
        })
        .collect()
}

/// One symbol rule read against the base tree's graph. Refuses, naming the
/// hole: a path the base manifest does not hold (an excluded file is
/// never in a manifest), a file the graph was not built from or holds at
/// file level only, a name the file does not define, and a graph built
/// from other bytes than the manifest's.
fn resolve_symbol(
    port: &dyn CodePort,
    base: &Manifest,
    slice: &[u8],
    kind: &str,
    rule: &SymbolRule,
) -> Result<ResolvedSymbol, OmError> {
    let at = || format!("slice={}, {kind}={}", shown(slice), rule.text());
    let Some(entry) = base.get(&rule.path) else {
        return Err(refuse(
            "a symbol rule names no file of the base manifest",
            at(),
        ));
    };
    let facts = port.symbol(&rule.path, &rule.name).map_err(|r| {
        refuse(
            "a symbol rule names nothing the code graph holds as a symbol",
            format!("{}, hole={}: {r}", at(), r.kind()),
        )
    })?;
    if facts.is_empty() {
        return Err(refuse(
            "the code graph answered a symbol with no definition",
            at(),
        ));
    }
    if let Some(stale) = facts.iter().find(|f| f.file_key != entry.key) {
        return Err(refuse(
            "the code graph was not built from the base manifest's bytes",
            format!(
                "{}, manifest_key={}, graph_key={}",
                at(),
                entry.key,
                stale.file_key
            ),
        ));
    }
    Ok(ResolvedSymbol {
        rule: rule.clone(),
        file_key: entry.key,
        defs: defs_of(&facts),
    })
}

/// The dispatch check of a version 2 decomposition (packet CODE-4): the
/// file level of [`dispatch_check`], then every symbol rule read against
/// `port`, the code graph of the base tree. See the module docs for what it
/// refuses.
pub fn dispatch_check_code(
    d: &Decomposition,
    base: &Manifest,
    port: &dyn CodePort,
) -> Result<Dispatch, OmError> {
    let Some(code) = d.code else {
        return Err(refuse(
            "a version 1 decomposition names no code graph",
            "code=none",
        ));
    };
    let found = port.graph_digest();
    if found != code {
        return Err(refuse(
            "the code graph is not the one the decomposition names",
            format!("decomposition_code={code}, graph={found}"),
        ));
    }
    let mut dispatch = dispatch_files(d, base)?;
    dispatch.code = Some(code);
    for (resolved, s) in dispatch.slices.iter_mut().zip(&d.slices) {
        resolved.code = Some(code);
        for rule in &s.interior_symbols {
            resolved.interior_symbols.push(resolve_symbol(
                port,
                base,
                &s.name,
                "interior-symbol",
                rule,
            )?);
        }
        for rule in &s.boundary_symbols {
            resolved.boundary_symbols.push(resolve_symbol(
                port,
                base,
                &s.name,
                "boundary-symbol",
                rule,
            )?);
        }
    }
    // Inside one slice.
    for r in &dispatch.slices {
        let name = &r.spec.name;
        for (i, a) in r.interior_symbols.iter().enumerate() {
            if r.spec.may_add(&a.rule.path) {
                return Err(refuse(
                    "a symbol and its whole file are both interior in one slice",
                    format!("slice={}, symbol={}", shown(name), a.rule.text()),
                ));
            }
            if let Some(b) = r.interior_symbols[i + 1..]
                .iter()
                .find(|b| b.rule.path == a.rule.path && spans_overlap(&a.defs, &b.defs))
            {
                return Err(refuse(
                    "two interior symbol rules of one slice overlap: name the outer one alone",
                    format!(
                        "slice={}, symbols={},{}",
                        shown(name),
                        a.rule.text(),
                        b.rule.text()
                    ),
                ));
            }
            if let Some(b) = r
                .boundary_symbols
                .iter()
                .find(|b| b.rule.path == a.rule.path && spans_overlap(&a.defs, &b.defs))
            {
                return Err(refuse(
                    "a symbol is both interior and boundary in one slice",
                    format!(
                        "slice={}, interior-symbol={}, boundary-symbol={}",
                        shown(name),
                        a.rule.text(),
                        b.rule.text()
                    ),
                ));
            }
        }
        if let Some(b) = r
            .boundary_symbols
            .iter()
            .find(|b| r.spec.may_add(&b.rule.path))
        {
            return Err(refuse(
                "a symbol is boundary in a file that is interior in the same slice",
                format!("slice={}, boundary-symbol={}", shown(name), b.rule.text()),
            ));
        }
    }
    // Across slices: the same symbol, overlapping symbols, or a symbol and
    // its whole file.
    for (i, a) in dispatch.slices.iter().enumerate() {
        for b in &dispatch.slices[i + 1..] {
            for (x, y) in [(a, b), (b, a)] {
                if let Some(sym) = x
                    .interior_symbols
                    .iter()
                    .find(|s| y.spec.may_add(&s.rule.path))
                {
                    return Err(refuse(
                        "one slice owns a symbol and another owns its whole file",
                        format!(
                            "slices={},{}, symbol={}",
                            shown(&x.spec.name),
                            shown(&y.spec.name),
                            sym.rule.text()
                        ),
                    ));
                }
            }
            for sa in &a.interior_symbols {
                if let Some(sb) = b
                    .interior_symbols
                    .iter()
                    .find(|sb| sb.rule.path == sa.rule.path && spans_overlap(&sa.defs, &sb.defs))
                {
                    return Err(refuse(
                        "two slices own a common symbol",
                        format!(
                            "slices={},{}, {}.interior-symbol={}, {}.interior-symbol={}",
                            shown(&a.spec.name),
                            shown(&b.spec.name),
                            String::from_utf8_lossy(&a.spec.name),
                            sa.rule.text(),
                            String::from_utf8_lossy(&b.spec.name),
                            sb.rule.text()
                        ),
                    ));
                }
            }
        }
    }
    let mut partial: Vec<Vec<u8>> = dispatch
        .slices
        .iter()
        .flat_map(|r| r.interior_symbols.iter().map(|s| s.rule.path.clone()))
        .collect();
    partial.sort();
    partial.dedup();
    dispatch.uncovered.retain(|p| !partial.contains(p));
    dispatch.shared.retain(|p| !partial.contains(p));
    let mut seams = Vec::new();
    for reader in &dispatch.slices {
        for owner in &dispatch.slices {
            if owner.spec.name == reader.spec.name {
                continue;
            }
            let mut seam = |sym: &ResolvedSymbol| {
                seams.push(SymbolSeam {
                    owner: owner.spec.name.clone(),
                    reader: reader.spec.name.clone(),
                    path: sym.rule.path.clone(),
                    name: sym.rule.name.clone(),
                    surfaces: sym.defs.iter().map(|d| d.surface).collect(),
                });
            };
            for read in &reader.boundary_symbols {
                if owner.spec.owns(&read.rule.path) {
                    seam(read);
                }
                for own in &owner.interior_symbols {
                    if own.rule.path == read.rule.path && spans_overlap(&own.defs, &read.defs) {
                        // The seam is the part both name: the inner one.
                        let inner = |x: &ResolvedSymbol, y: &ResolvedSymbol| {
                            x.defs.iter().all(|d| {
                                y.defs.iter().any(|o| o.start <= d.start && d.end <= o.end)
                            })
                        };
                        seam(if inner(own, read) { own } else { read });
                    }
                }
            }
            for own in &owner.interior_symbols {
                if reader.spec.reads(&own.rule.path) {
                    seam(own);
                }
            }
        }
    }
    seams.sort();
    seams.dedup();
    dispatch.partial = partial;
    dispatch.symbol_seams = seams;
    Ok(dispatch)
}

/// True when `name` is the symbol `owner` or lies inside it (`T::f` in
/// `T`).
fn name_within(name: &[u8], owner: &[u8]) -> bool {
    name == owner
        || (name.len() > owner.len() + 2
            && name.starts_with(owner)
            && &name[owner.len()..owner.len() + 2] == b"::")
}

/// The proof that a changed file changed only inside the slice's interior
/// symbols: the symbols it changed, or the reason the graphs do not prove
/// it. Everything not provably inside an owned span counts as outside.
fn inside_symbols(
    base: &Manifest,
    submitted: &Manifest,
    path: &[u8],
    owned: &[&ResolvedSymbol],
    base_port: &dyn CodePort,
    sub_port: &dyn CodePort,
) -> Result<Vec<SymbolChange>, String> {
    let (Some(old), Some(new)) = (base.get(path), submitted.get(path)) else {
        return Err("the file is not in both manifests".to_string());
    };
    for (port, entry, tree) in [(base_port, old, "base"), (sub_port, new, "submitted")] {
        match port.file(path) {
            Ok(f) if f.key == entry.key => {}
            Ok(f) => {
                return Err(format!(
                    "the {tree} tree's code graph was not built from the {tree} manifest's bytes: manifest key {}, graph key {}",
                    entry.key, f.key
                ))
            }
            Err(r) => return Err(format!("the {tree} tree's code graph: {r}")),
        }
    }
    let mut cuts: [Vec<(u32, u32)>; 2] = [Vec::new(), Vec::new()];
    let mut out = Vec::new();
    for sym in owned {
        if sym.file_key != old.key {
            return Err(format!(
                "interior symbol {} was resolved in another version of the file",
                sym.rule.text()
            ));
        }
        let now = sub_port.symbol(path, &sym.rule.name).map_err(|r| {
            format!(
                "interior symbol {} in the submitted tree: {r}",
                sym.rule.text()
            )
        })?;
        if now.len() != sym.defs.len() {
            return Err(format!(
                "interior symbol {} has {} definitions in the base and {} in the submission",
                sym.rule.text(),
                sym.defs.len(),
                now.len()
            ));
        }
        cuts[0].extend(sym.defs.iter().map(|d| (d.start, d.end)));
        cuts[1].extend(now.iter().map(|f| (f.start, f.end)));
        let pairs = || sym.defs.iter().zip(&now);
        let surface = pairs().any(|(d, f)| d.surface != f.surface);
        if surface || pairs().any(|(d, f)| d.body != f.body) {
            out.push(SymbolChange {
                path: path.to_vec(),
                name: sym.rule.name.clone(),
                surface,
            });
        }
    }
    for c in &mut cuts {
        c.sort();
    }
    let digest = |port: &dyn CodePort, cuts: &[(u32, u32)], tree: &str| {
        port.outside_digest(path, cuts)
            .map_err(|r| format!("the {tree} tree's interior spans: {r}"))
    };
    if digest(base_port, &cuts[0], "base")? != digest(sub_port, &cuts[1], "submitted")? {
        // Name what moved, where the graphs can: the symbols outside the
        // owned ones whose bodies differ, were added or are gone.
        let bodies = |port: &dyn CodePort| -> Vec<(Vec<u8>, Vec<Digest32>)> {
            let mut by_name: Vec<(Vec<u8>, Vec<Digest32>)> = Vec::new();
            for f in port.symbols_of(path).unwrap_or_default() {
                if owned.iter().any(|o| name_within(&f.name, &o.rule.name)) {
                    continue;
                }
                match by_name.iter_mut().find(|(n, _)| *n == f.name) {
                    Some((_, list)) => list.push(f.body),
                    None => by_name.push((f.name, vec![f.body])),
                }
            }
            by_name.sort();
            by_name
        };
        let (a, b) = (bodies(base_port), bodies(sub_port));
        let mut names: Vec<String> = a
            .iter()
            .filter(|x| !b.contains(x))
            .chain(b.iter().filter(|y| !a.iter().any(|x| x.0 == y.0)))
            .map(|(n, _)| String::from_utf8_lossy(n).into_owned())
            .collect();
        names.sort();
        names.dedup();
        return Err(if names.is_empty() {
            "bytes outside its interior symbols' spans changed, in no symbol the graph holds (a comment, whitespace or other bytes between items)".to_string()
        } else {
            format!(
                "bytes outside its interior symbols' spans changed: {}",
                names.join(", ")
            )
        });
    }
    Ok(out)
}

/// The submission check of a slice with symbol rules (packet CODE-4).
/// `base_port` is the code graph of the base tree (the one the slice was
/// resolved in) and `sub_port` the code graph of the submitted tree. A
/// change the slice's file rules allow is allowed as before. A changed
/// file they do not allow is allowed only when the graphs prove that every
/// changed byte lies inside the spans of the slice's interior symbols
/// ([`super::code::outside_digest_of`] of the base and the submitted file
/// are equal); a deleted or added one never is. The refusal names every
/// path and why.
pub fn submission_check_code(
    base: &Manifest,
    slice: &ResolvedSlice,
    submitted: &Manifest,
    base_port: &dyn CodePort,
    sub_port: &dyn CodePort,
) -> Result<ChangeSet, OmError> {
    let spec = &slice.spec;
    let Some(code) = slice.code else {
        return Err(refuse(
            "a slice of a version 1 decomposition names no code graph",
            format!("slice={}", shown(&spec.name)),
        ));
    };
    let found = base_port.graph_digest();
    if found != code {
        return Err(refuse(
            "the base code graph is not the one the slice was resolved in",
            format!(
                "slice={}, slice_code={code}, graph={found}",
                shown(&spec.name)
            ),
        ));
    }
    if (&submitted.workspace, &submitted.commit) != (&base.workspace, &base.commit) {
        return Err(refuse(
            "a submission names another workspace or commit than the base",
            format!(
                "slice={}, base={}@{}, submitted={}@{}",
                shown(&spec.name),
                String::from_utf8_lossy(&base.workspace),
                hex(&base.commit),
                String::from_utf8_lossy(&submitted.workspace),
                hex(&submitted.commit)
            ),
        ));
    }
    let all = changes(base, submitted);
    let mut outside: Vec<String> = Vec::new();
    let mut symbols = Vec::new();
    for c in &all {
        let by_file = match c.kind {
            ChangeKind::Changed | ChangeKind::Deleted => spec.owns(&c.path),
            ChangeKind::Added => spec.may_add(&c.path),
        };
        if by_file {
            continue;
        }
        let owned: Vec<&ResolvedSymbol> = slice
            .interior_symbols
            .iter()
            .filter(|s| s.rule.path == c.path)
            .collect();
        let shown_path = String::from_utf8_lossy(&c.path);
        match c.kind {
            ChangeKind::Changed if !owned.is_empty() => {
                match inside_symbols(base, submitted, &c.path, &owned, base_port, sub_port) {
                    Ok(changed) => symbols.extend(changed),
                    Err(why) => outside.push(format!("changed {shown_path} ({why})")),
                }
            }
            ChangeKind::Changed | ChangeKind::Added | ChangeKind::Deleted => {
                outside.push(format!("{} {shown_path}", c.kind.name()))
            }
        }
    }
    if !outside.is_empty() {
        return Err(refuse(
            "a submission changes paths outside its slice's interior",
            format!(
                "slice={}, outside=[{}]",
                shown(&spec.name),
                outside.join(", ")
            ),
        ));
    }
    Ok(ChangeSet {
        slice: spec.name.clone(),
        changes: all,
        symbols,
    })
}

/// The names of `path`'s base symbols whose surface a change moved, or
/// why the graphs cannot say. A name is moved when its definitions'
/// surfaces, in span order, are not the same list in both trees; a deleted
/// file moves every one of its symbols.
fn moved_surfaces(
    base_port: &dyn CodePort,
    sub_port: &dyn CodePort,
    path: &[u8],
    kind: ChangeKind,
) -> Result<Vec<Vec<u8>>, CodeRefusal> {
    let surfaces = |facts: Vec<SymbolFact>| {
        let mut by_name: Vec<(Vec<u8>, Vec<Digest32>)> = Vec::new();
        for f in facts {
            match by_name.iter_mut().find(|(n, _)| *n == f.name) {
                Some((_, list)) => list.push(f.surface),
                None => by_name.push((f.name, vec![f.surface])),
            }
        }
        by_name.sort();
        by_name
    };
    match kind {
        ChangeKind::Added => Ok(Vec::new()),
        ChangeKind::Deleted => Ok(surfaces(base_port.symbols_of(path)?)
            .into_iter()
            .map(|(n, _)| n)
            .collect()),
        ChangeKind::Changed => {
            let old = surfaces(base_port.symbols_of(path)?);
            let new = surfaces(sub_port.symbols_of(path)?);
            Ok(old
                .into_iter()
                .filter(|x| !new.contains(x))
                .map(|(n, _)| n)
                .collect())
        }
    }
}

type ChangedPaths<'a> = Vec<(&'a [u8], Vec<usize>)>;
type AppliedMerge = (Manifest, Vec<(Vec<u8>, Vec<u8>)>);

/// The merge of a version 2 decomposition (packet CODE-4): the merge of
/// the module docs with each submission checked by
/// [`submission_check_code`], two slices allowed to change one file when
/// each changed only its own symbols (the file is then put together from
/// the base and each owner's spans, see [`Merged::spliced`]), and the seams
/// computed from the code graphs. `base_port` is the base tree's graph.
pub fn merge_code(
    d: &Decomposition,
    base: &Manifest,
    base_port: &dyn CodePort,
    submissions: &[CodeSubmission<'_>],
) -> Result<Merged, OmError> {
    let dispatch = dispatch_check_code(d, base, base_port)?;
    let sets = collect_change_sets(&dispatch, base, base_port, submissions)?;
    let by_path = paths_changed_by(&sets)?;
    let (manifest, spliced) = apply_changes(base, base_port, &sets, &by_path)?;
    let moved = moved_file_seams(&dispatch, &manifest);
    let moved_symbols = moved_symbol_seams(&dispatch, &sets);
    let code_moved = computed_seams(&dispatch, base_port, &sets)?;
    Ok(Merged {
        digest: manifest.digest(),
        manifest,
        changes: sets.into_iter().map(|(c, _, _)| c).collect(),
        moved,
        code: dispatch.code,
        moved_symbols,
        code_moved,
        spliced,
        splice_proofs: Vec::new(),
    })
}

fn collect_change_sets<'a, 'd>(
    dispatch: &'d Dispatch,
    base: &Manifest,
    base_port: &dyn CodePort,
    submissions: &'a [CodeSubmission<'a>],
) -> Result<Vec<(ChangeSet, &'a CodeSubmission<'a>, &'d ResolvedSlice)>, OmError> {
    let mut sets: Vec<(ChangeSet, &'a CodeSubmission<'a>, &'d ResolvedSlice)> = Vec::new();
    for sub in submissions {
        let Some(resolved) = dispatch.slice(&sub.slice) else {
            return Err(refuse(
                "a submission names no slice of the decomposition",
                format!("slice={}", shown(&sub.slice)),
            ));
        };
        if sets.iter().any(|(c, _, _)| c.slice == sub.slice) {
            return Err(refuse(
                "a slice submits twice",
                format!("slice={}", shown(&sub.slice)),
            ));
        }
        let set = submission_check_code(base, resolved, sub.manifest, base_port, sub.code)?;
        sets.push((set, sub, resolved));
    }
    sets.sort_by(|a, b| a.0.slice.cmp(&b.0.slice));
    Ok(sets)
}

fn paths_changed_by<'a>(
    sets: &'a [(ChangeSet, &'a CodeSubmission<'a>, &'a ResolvedSlice)],
) -> Result<ChangedPaths<'a>, OmError> {
    // Who changed each path. Two slices may share one only by symbol.
    let mut by_path: Vec<(&[u8], Vec<usize>)> = Vec::new();
    for (i, (set, _, resolved)) in sets.iter().enumerate() {
        for c in &set.changes {
            let by_symbol = c.kind == ChangeKind::Changed && !resolved.spec.owns(&c.path);
            match by_path.iter_mut().find(|(p, _)| *p == c.path.as_slice()) {
                Some((_, who)) => {
                    let other = &sets[who[0]];
                    let other_by_symbol = !other.2.spec.owns(&c.path);
                    if !(by_symbol && other_by_symbol) {
                        return Err(refuse(
                            "two submissions change one path",
                            format!(
                                "slices={},{}, path={}",
                                shown(&other.0.slice),
                                shown(&set.slice),
                                shown(&c.path)
                            ),
                        ));
                    }
                    who.push(i);
                }
                None => by_path.push((&c.path, vec![i])),
            }
        }
    }
    Ok(by_path)
}

fn apply_changes(
    base: &Manifest,
    base_port: &dyn CodePort,
    sets: &[(ChangeSet, &CodeSubmission<'_>, &ResolvedSlice)],
    by_path: &[(&[u8], Vec<usize>)],
) -> Result<AppliedMerge, OmError> {
    let mut entries = base.entries.clone();
    let mut spliced: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for (path, who) in by_path {
        let at = entries.binary_search_by(|e| e.path.as_slice().cmp(path));
        if who.len() >= 2 {
            let Ok(i) = at else {
                return Err(refuse(
                    "a change does not apply to the merge as it stands",
                    format!("path={}, kind=changed", shown(path)),
                ));
            };
            let bytes = splice(base, base_port, path, who.iter().map(|w| &sets[*w]))?;
            entries[i] = ManifestEntry {
                path: path.to_vec(),
                content: sha256(&bytes),
                key: workspace::file_key(path, &base.commit, &bytes),
            };
            spliced.push((path.to_vec(), bytes));
            continue;
        }
        let (set, sub, _) = &sets[who[0]];
        let Some(c) = set.changes.iter().find(|c| c.path == *path) else {
            continue;
        };
        match (c.kind, at, sub.manifest.get(path)) {
            (ChangeKind::Deleted, Ok(i), _) => {
                entries.remove(i);
            }
            (ChangeKind::Changed, Ok(i), Some(e)) => entries[i] = e.clone(),
            (ChangeKind::Added, Err(i), Some(e)) => entries.insert(i, e.clone()),
            (ChangeKind::Deleted, Err(_), _)
            | (ChangeKind::Changed, Ok(_) | Err(_), None)
            | (ChangeKind::Changed, Err(_), Some(_))
            | (ChangeKind::Added, Ok(_), _)
            | (ChangeKind::Added, Err(_), None) => {
                return Err(refuse(
                    "a change does not apply to the merge as it stands",
                    format!(
                        "slice={}, path={}, kind={}",
                        shown(&set.slice),
                        shown(path),
                        c.kind.name()
                    ),
                ))
            }
        }
    }
    spliced.sort();
    let manifest = Manifest {
        workspace: base.workspace.clone(),
        commit: base.commit.clone(),
        entries,
    };
    Ok((manifest, spliced))
}

fn moved_file_seams(dispatch: &Dispatch, manifest: &Manifest) -> Vec<MovedSeam> {
    dispatch
        .seams
        .iter()
        .filter_map(|s| {
            let now = manifest.get(&s.path).map(|e| e.key);
            (now != Some(s.key)).then(|| MovedSeam {
                owner: s.owner.clone(),
                reader: s.reader.clone(),
                path: s.path.clone(),
                old: s.key,
                new: now,
            })
        })
        .collect()
}

fn moved_symbol_seams(
    dispatch: &Dispatch,
    sets: &[(ChangeSet, &CodeSubmission<'_>, &ResolvedSlice)],
) -> Vec<MovedSymbol> {
    // The declared symbol seams: moved when the owner's tree gives another
    // surface, and also when it cannot say.
    let mut moved_symbols = Vec::new();
    for seam in &dispatch.symbol_seams {
        let Some((set, sub, _)) = sets.iter().find(|(c, _, _)| c.slice == seam.owner) else {
            continue;
        };
        let Some(change) = set.changes.iter().find(|c| c.path == seam.path) else {
            continue;
        };
        let how = match change.kind {
            ChangeKind::Deleted => Some("gone"),
            ChangeKind::Added | ChangeKind::Changed => {
                match sub.code.symbol(&seam.path, &seam.name) {
                    Ok(facts) => {
                        let now: Vec<Digest32> = facts.iter().map(|f| f.surface).collect();
                        (now != seam.surfaces).then_some("surface")
                    }
                    Err(CodeRefusal::NoSuchSymbol { .. }) => Some("gone"),
                    Err(
                        CodeRefusal::NoSuchFile { .. }
                        | CodeRefusal::FileLevelOnly { .. }
                        | CodeRefusal::BadSpan { .. },
                    ) => Some("file"),
                }
            }
        };
        if let Some(how) = how {
            moved_symbols.push(MovedSymbol {
                owner: seam.owner.clone(),
                reader: seam.reader.clone(),
                path: seam.path.clone(),
                name: seam.name.clone(),
                how,
            });
        }
    }
    moved_symbols.sort();
    moved_symbols
}

/// One file two or more slices changed by symbol: the base bytes with each
/// owner's definitions replaced by the owner's, definition for definition
/// in span order. The submission check proved for each owner that its tree
/// differs from the base only inside those spans and holds as many of
/// them, so the result holds every owner's change and nothing else as
/// bytes. It is put together by position and no graph was built from it:
/// [`splice_check_code`] proves it in a graph of the merged tree.
fn splice<'s>(
    base: &Manifest,
    base_port: &dyn CodePort,
    path: &[u8],
    owners: impl Iterator<Item = &'s (ChangeSet, &'s CodeSubmission<'s>, &'s ResolvedSlice)>,
) -> Result<Vec<u8>, OmError> {
    let cannot = |why: String| {
        refuse(
            "a file two slices changed by symbol cannot be put together",
            format!("path={}, {why}", shown(path)),
        )
    };
    let old = base_port
        .bytes(path)
        .map_err(|r| cannot(format!("base: {r}")))?;
    if base.get(path).map(|e| e.content) != Some(sha256(&old)) {
        return Err(cannot(
            "the base code graph's bytes are not the base manifest's".to_string(),
        ));
    }
    let mut pieces: Vec<(u32, u32, Vec<u8>)> = Vec::new();
    for (set, sub, resolved) in owners {
        let theirs = sub
            .code
            .bytes(path)
            .map_err(|r| cannot(format!("slice={}: {r}", shown(&set.slice))))?;
        if sub.manifest.get(path).map(|e| e.content) != Some(sha256(&theirs)) {
            return Err(cannot(format!(
                "slice={}: its code graph's bytes are not its manifest's",
                shown(&set.slice)
            )));
        }
        for sym in resolved
            .interior_symbols
            .iter()
            .filter(|s| s.rule.path == path)
        {
            let now = sub
                .code
                .symbol(path, &sym.rule.name)
                .map_err(|r| cannot(format!("slice={}: {r}", shown(&set.slice))))?;
            // The submission check already refused another number of
            // definitions, and [`splice_check_code`] refuses a result that
            // lost or gained one.
            for (d, f) in sym.defs.iter().zip(&now) {
                let Some(cut) = theirs.get(f.start as usize..f.end as usize) else {
                    return Err(cannot(format!(
                        "slice={}: a span of {} leaves its file",
                        shown(&set.slice),
                        sym.rule.text()
                    )));
                };
                pieces.push((d.start, d.end, cut.to_vec()));
            }
        }
    }
    pieces.sort();
    let mut out = Vec::with_capacity(old.len());
    let mut at = 0usize;
    for (start, end, cut) in &pieces {
        let (start, end) = (*start as usize, *end as usize);
        if start < at || end < start || end > old.len() {
            return Err(cannot(
                "two owners' spans overlap or leave the base file".to_string(),
            ));
        }
        out.extend_from_slice(&old[at..start]);
        out.extend_from_slice(cut);
        at = end;
    }
    out.extend_from_slice(&old[at..]);
    Ok(out)
}

/// The proof of the spliced files of a [`merge_code`] result (see the
/// module docs): `merged_port` is the code graph of the merged tree, the
/// other arguments are the merge's own. On success `merged.splice_proofs`
/// holds one proof for each spliced file; a merge that spliced nothing
/// passes with none. Every refusal names the file, the symbol and the
/// side it differs from.
pub fn splice_check_code(
    d: &Decomposition,
    base: &Manifest,
    base_port: &dyn CodePort,
    submissions: &[CodeSubmission<'_>],
    merged: &mut Merged,
    merged_port: &dyn CodePort,
) -> Result<(), OmError> {
    let dispatch = dispatch_check_code(d, base, base_port)?;
    let mut proofs = Vec::new();
    for spliced in &merged.spliced {
        let proof = splice_check_one_file(
            &dispatch,
            base,
            base_port,
            submissions,
            &merged.manifest,
            merged_port,
            spliced,
        )?;
        proofs.push(proof);
    }
    merged.splice_proofs = proofs;
    Ok(())
}

/// Proof of one spliced file (see [`splice_check_code`]).
fn splice_check_one_file(
    dispatch: &Dispatch,
    base: &Manifest,
    base_port: &dyn CodePort,
    submissions: &[CodeSubmission<'_>],
    merged_manifest: &Manifest,
    merged_port: &dyn CodePort,
    spliced: &(Vec<u8>, Vec<u8>),
) -> Result<SpliceProof, OmError> {
    let (path, bytes) = spliced;
    let no = |what: &'static str, detail: String| {
        refuse(what, format!("path={}, {detail}", shown(path)))
    };
    let Some(entry) = merged_manifest.get(path) else {
        return Err(no(
            "a spliced file is not in the merged manifest",
            "side=merged".to_string(),
        ));
    };
    let file = merged_port.file(path).map_err(|r| {
        no(
            "the merged tree's code graph does not hold a spliced file",
            format!("side=merged: {r}"),
        )
    })?;
    if file.key != entry.key || entry.content != sha256(bytes) {
        return Err(no(
            "the merged tree's code graph was not built from the spliced bytes",
            format!(
                "side=merged, manifest_key={}, graph_key={}",
                entry.key, file.key
            ),
        ));
    }
    if let FileLevel::FileOnly(why) = &file.level {
        return Err(no(
            "a spliced file is at file level in the merged tree's code graph: its pieces do not go together as symbols",
            format!("side=merged, hole={why}"),
        ));
    }
    // Who owns what in this file, and whose graph speaks for it: the
    // owner's submitted graph when it changed the file, else the base.
    struct Owner<'x> {
        slice: &'x [u8],
        rules: Vec<&'x ResolvedSymbol>,
        port: Option<&'x dyn CodePort>,
    }
    let mut owners: Vec<Owner<'_>> = Vec::new();
    for r in &dispatch.slices {
        let rules: Vec<&ResolvedSymbol> = r
            .interior_symbols
            .iter()
            .filter(|s| s.rule.path == *path)
            .collect();
        if rules.is_empty() {
            continue;
        }
        let sub = submissions.iter().find(|s| s.slice == r.spec.name);
        let changed = sub
            .is_some_and(|s| s.manifest.get(path).map(|e| e.key) != base.get(path).map(|e| e.key));
        owners.push(Owner {
            slice: &r.spec.name,
            rules,
            port: sub.filter(|_| changed).map(|s| s.code),
        });
    }
    let symbols = |port: &dyn CodePort, side: &str| {
        port.symbols_of(path).map_err(|r| {
            no(
                "a code graph cannot list the symbols of a spliced file",
                format!("side={side}: {r}"),
            )
        })
    };
    let base_syms = symbols(base_port, "base")?;
    let merged_syms = symbols(merged_port, "merged")?;
    // What the merged graph must hold: name, the digests when one
    // graph holds them, and the side they come from.
    type Want = (Vec<u8>, Option<(Digest32, Digest32)>, String);
    let mut want: Vec<Want> = Vec::new();
    for f in &base_syms {
        if owners
            .iter()
            .any(|o| o.rules.iter().any(|r| name_within(&f.name, &r.rule.name)))
        {
            continue;
        }
        // The owners that changed the file and own a symbol inside
        // this one.
        let inside: Vec<&Owner<'_>> = owners
            .iter()
            .filter(|o| {
                o.port.is_some() && o.rules.iter().any(|r| name_within(&r.rule.name, &f.name))
            })
            .collect();
        match inside.as_slice() {
            [] => want.push((
                f.name.clone(),
                Some((f.surface, f.body)),
                "base".to_string(),
            )),
            [one] => {
                let side = format!("slice {}", String::from_utf8_lossy(one.slice));
                let port = one.port.unwrap_or(base_port);
                let nth = base_syms
                    .iter()
                    .filter(|b| b.name == f.name)
                    .position(|b| b.start == f.start)
                    .unwrap_or(0);
                let theirs: Vec<SymbolFact> = symbols(port, &side)?
                    .into_iter()
                    .filter(|t| t.name == f.name)
                    .collect();
                let Some(t) = theirs.get(nth) else {
                    return Err(no(
                        "a spliced file lost a definition",
                        format!(
                            "symbol={}, side={side}: its graph holds {} definitions of the name",
                            shown(&f.name),
                            theirs.len()
                        ),
                    ));
                };
                want.push((f.name.clone(), Some((t.surface, t.body)), side));
            }
            [_, _, ..] => want.push((f.name.clone(), None, "base".to_string())),
        }
    }
    let mut cuts: [Vec<(u32, u32)>; 2] = [Vec::new(), Vec::new()];
    for o in &owners {
        let side = match o.port {
            Some(_) => format!("slice {}", String::from_utf8_lossy(o.slice)),
            None => "base".to_string(),
        };
        let port = o.port.unwrap_or(base_port);
        for f in symbols(port, &side)? {
            if o.rules.iter().any(|r| name_within(&f.name, &r.rule.name)) {
                want.push((f.name, Some((f.surface, f.body)), side.clone()));
            }
        }
        for r in &o.rules {
            cuts[0].extend(r.defs.iter().map(|d| (d.start, d.end)));
            cuts[1].extend(
                merged_syms
                    .iter()
                    .filter(|f| f.name == r.rule.name)
                    .map(|f| (f.start, f.end)),
            );
        }
    }
    // The set of definitions: nothing gained, nothing lost.
    let mut names: Vec<&[u8]> = want
        .iter()
        .map(|w| w.0.as_slice())
        .chain(merged_syms.iter().map(|f| f.name.as_slice()))
        .collect();
    names.sort();
    names.dedup();
    let mut proof = SpliceProof {
        path: path.to_vec(),
        key: entry.key,
        definitions: merged_syms.len() as u32,
        owned: 0,
        base: 0,
        enclosing: 0,
    };
    for name in names {
        let wanted: Vec<&Want> = want.iter().filter(|w| w.0 == name).collect();
        let found: Vec<&SymbolFact> = merged_syms.iter().filter(|f| f.name == name).collect();
        if wanted.len() != found.len() {
            let side = wanted.first().map_or("no graph", |w| w.2.as_str());
            return Err(no(
                if found.len() > wanted.len() {
                    "a spliced file gained a definition"
                } else {
                    "a spliced file lost a definition"
                },
                format!(
                    "symbol={}, side={side}: {} definitions expected, the merged graph holds {}",
                    shown(name),
                    wanted.len(),
                    found.len()
                ),
            ));
        }
        for (w, f) in wanted.iter().zip(&found) {
            let Some((surface, body)) = w.1 else {
                proof.enclosing += 1;
                continue;
            };
            let differs = if f.surface != surface {
                Some("surface")
            } else if f.body != body {
                Some("body")
            } else {
                None
            };
            if let Some(which) = differs {
                return Err(no(
                    if w.2 == "base" {
                        "a symbol no slice owns is not the base's in the spliced file"
                    } else {
                        "an owned symbol is not its owner's in the spliced file"
                    },
                    format!("symbol={}, side={}, differs={which}", shown(name), w.2),
                ));
            }
            if w.2 == "base" {
                proof.base += 1;
            } else {
                proof.owned += 1;
            }
        }
    }
    for c in &mut cuts {
        c.sort();
    }
    let outside = |port: &dyn CodePort, cuts: &[(u32, u32)], side: &str| {
        port.outside_digest(path, cuts).map_err(|r| {
            no(
                "the owned spans of a spliced file do not cut it",
                format!("side={side}: {r}"),
            )
        })
    };
    if outside(base_port, &cuts[0], "base")? != outside(merged_port, &cuts[1], "merged")? {
        return Err(no(
            "bytes outside every owned symbol are not the base's in the spliced file",
            "symbol=-, side=base".to_string(),
        ));
    }
    Ok(proof)
}

/// The slice whose interior holds the site `start` of `path` in the tree
/// `port` is the graph of: by a file rule, else by an interior symbol whose
/// span (in that tree) holds it.
fn site_owner<'d>(
    dispatch: &'d Dispatch,
    port: &dyn CodePort,
    path: &[u8],
    start: u32,
) -> Option<&'d ResolvedSlice> {
    dispatch.slices.iter().find(|r| {
        r.spec.may_add(path)
            || r.interior_symbols
                .iter()
                .filter(|s| s.rule.path == path)
                .any(|s| {
                    port.symbol(path, &s.rule.name)
                        .is_ok_and(|facts| facts.iter().any(|f| f.start <= start && start < f.end))
                })
    })
}

/// The computed seams of [`merge_code`]: for every symbol whose surface a
/// submission changed, the sites that depend on it, as the code graphs
/// give them. The base tree's graph is asked for every site; the graph of
/// each other submission's tree is asked too, and answers for the files
/// that submission changed or added (code written against the old
/// surface, which the base tree does not hold). A site in the owner's own
/// interior is left out: the owner changed the symbol and its own code
/// together. Where a graph cannot compare a changed file's symbols, or
/// another submission's graph cannot answer for the changed symbols, a
/// FILE line says so for each file affected. A base graph that cannot
/// answer refuses the merge. A file the base graph was not built from is
/// left to the file rules.
fn computed_seams(
    dispatch: &Dispatch,
    base_port: &dyn CodePort,
    sets: &[(ChangeSet, &CodeSubmission<'_>, &ResolvedSlice)],
) -> Result<Vec<CodeMoved>, OmError> {
    let none = b"-".to_vec();
    let base_tree = b"base".to_vec();
    let mut out: Vec<CodeMoved> = Vec::new();
    let file_line =
        |owner: &[u8], reader: &[u8], tree: &[u8], path: &[u8], why: String| CodeMoved {
            class: SeamClass::File,
            owner: owner.to_vec(),
            reader: reader.to_vec(),
            tree: tree.to_vec(),
            path: path.to_vec(),
            line: 0,
            start: 0,
            end: 0,
            within: None,
            why,
        };
    for (set, sub, _) in sets {
        let owner = &set.slice;
        let mut changed: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for c in &set.changes {
            match moved_surfaces(base_port, sub.code, &c.path, c.kind) {
                Ok(names) => changed.extend(names.into_iter().map(|n| (c.path.clone(), n))),
                // Not a file the graph was built from: the file rules
                // alone speak for it.
                Err(CodeRefusal::NoSuchFile { .. }) => {}
                Err(r) => out.push(file_line(
                    owner,
                    &none,
                    &base_tree,
                    &c.path,
                    format!(
                        "the code graphs cannot compare this file's symbols ({r}): every user of the file is unproven"
                    ),
                )),
            }
        }
        if changed.is_empty() {
            continue;
        }
        let take = |out: &mut Vec<CodeMoved>,
                    seams: Vec<CodeSeam>,
                    tree: &[u8],
                    port: &dyn CodePort,
                    only: Option<&ChangeSet>| {
            for s in seams {
                if let Some(theirs) = only {
                    if !theirs.changes.iter().any(|c| c.path == s.path) {
                        continue;
                    }
                }
                let reader =
                    site_owner(dispatch, port, &s.path, s.start).map(|r| r.spec.name.clone());
                if reader.as_ref() == Some(owner) {
                    continue;
                }
                if let Some(theirs) = only {
                    // In another slice's tree only that slice's own work
                    // is new; the rest of its tree is the base, already
                    // asked.
                    if reader.as_ref() != Some(&theirs.slice) {
                        continue;
                    }
                }
                out.push(CodeMoved {
                    class: s.class,
                    owner: owner.clone(),
                    reader: reader.unwrap_or_else(|| none.clone()),
                    tree: tree.to_vec(),
                    path: s.path,
                    line: s.line,
                    start: s.start,
                    end: s.end,
                    within: s.within,
                    why: s.why,
                });
            }
        };
        let seams = base_port.seams(&changed).map_err(|r| {
            refuse(
                "the base code graph cannot answer for a symbol it listed",
                format!("slice={}, hole={}: {r}", shown(owner), r.kind()),
            )
        })?;
        take(&mut out, seams, &base_tree, base_port, None);
        for (other, other_sub, _) in sets {
            if other.slice == *owner {
                continue;
            }
            match other_sub.code.seams(&changed) {
                Ok(seams) => take(&mut out, seams, &other.slice, other_sub.code, Some(other)),
                Err(r) => {
                    for c in &other.changes {
                        out.push(file_line(
                            owner,
                            &other.slice,
                            &other.slice,
                            &c.path,
                            format!(
                                "the graph of this slice's tree cannot answer for the changed symbols ({r}): the file is unproven"
                            ),
                        ));
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| {
        (
            a.class.audit_rank(),
            &a.owner,
            &a.reader,
            &a.tree,
            &a.path,
            a.line,
            a.start,
            a.end,
            &a.why,
        )
            .cmp(&(
                b.class.audit_rank(),
                &b.owner,
                &b.reader,
                &b.tree,
                &b.path,
                b.line,
                b.start,
                b.end,
                &b.why,
            ))
    });
    out.dedup();
    Ok(out)
}
