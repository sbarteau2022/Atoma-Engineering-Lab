//! Scoped slices of a workspace for task decomposition (packet CTX-3, R22
//! card section 14): the manifest of a workspace, a decomposition into
//! slices, the dispatch check that refuses overlapping slices, the
//! submission check that refuses a change outside a slice's interior, and
//! the merge that takes each path from its owner and names the seams that
//! moved.
//!
//! Slices are file-level: a rule names a path or a directory, never a
//! symbol, because there is no parsed code graph to name symbols with.
//! Nothing here dispatches agents; the orchestrator hands each agent its
//! slice by hand (a dispatcher is a later packet).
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
//! rest of its line: canonical ([`om_ir::harness_loop::check_workspace_path`])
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
//! Provenance: written in this repository (packet CTX-3, 2026-12-19). No
//! code from other repositories.

use super::workspace::{self, listable, WorkspacePort};
use crate::digest::sha256;
use om_ir::harness::Digest32;
use om_ir::harness_loop::{
    slice_rule_fault, slice_rule_matches, slice_rules_overlap, Exclusion, SliceRef,
};
use om_ir::OmError;

/// The first line of a manifest.
pub const MANIFEST_HEADER: &str = "om-manifest v1";
/// The first line of a decomposition.
pub const DECOMPOSITION_HEADER: &str = "om-decomposition v1";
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

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Lowercase hex of exactly `n` bytes.
fn unhex(text: &str, n: usize) -> Option<Vec<u8>> {
    let b = text.as_bytes();
    if b.len() != 2 * n || !b.iter().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    (0..n)
        .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok())
        .collect()
}

fn digest_of(text: &str) -> Option<Digest32> {
    let v = unhex(text, 32)?;
    let mut d = [0u8; 32];
    d.copy_from_slice(&v);
    Some(Digest32(d))
}

fn valid_name(name: &[u8]) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
}

fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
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
                Some((n, l)) => match l
                    .strip_prefix("commit ")
                    .and_then(|h| unhex(h, 20).or_else(|| unhex(h, 32)))
                {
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
    /// Sorted by name, each name once.
    pub slices: Vec<SliceSpec>,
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
        let bad = |n: usize, what: &str, detail: String| {
            refuse(
                what,
                if detail.is_empty() {
                    format!("line={n}")
                } else {
                    format!("line={n}, {detail}")
                },
            )
        };
        let mut header = false;
        let mut base: Option<Digest32> = None;
        let mut slices: Vec<SliceSpec> = Vec::new();
        for (n, line) in lines_of(text, "decomposition")? {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if !header {
                if line != DECOMPOSITION_HEADER {
                    return Err(bad(
                        n,
                        "a decomposition does not begin with `om-decomposition v1`",
                        String::new(),
                    ));
                }
                header = true;
                continue;
            }
            let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
            match word {
                "base" => {
                    if base.is_some() || !slices.is_empty() {
                        return Err(bad(
                            n,
                            "a decomposition states its base twice, or after a slice",
                            String::new(),
                        ));
                    }
                    base = Some(digest_of(rest).ok_or_else(|| {
                        bad(n, "a base is not 64 lowercase hex digits", String::new())
                    })?);
                }
                "slice" => {
                    if base.is_none() {
                        return Err(bad(n, "a slice comes before the base", String::new()));
                    }
                    if !valid_name(rest.as_bytes()) {
                        return Err(bad(
                            n,
                            "a slice name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                            format!("name={}", shown(rest.as_bytes())),
                        ));
                    }
                    if slices.iter().any(|s| s.name == rest.as_bytes()) {
                        return Err(bad(
                            n,
                            "a slice name is used twice",
                            format!("name={}", shown(rest.as_bytes())),
                        ));
                    }
                    slices.push(SliceSpec {
                        name: rest.as_bytes().to_vec(),
                        interior: Vec::new(),
                        boundary: Vec::new(),
                        new: Vec::new(),
                    });
                }
                "interior" | "boundary" | "new" => {
                    let Some(slice) = slices.last_mut() else {
                        return Err(bad(
                            n,
                            "a rule comes before any slice",
                            format!("kind={word}"),
                        ));
                    };
                    let rule = rest.as_bytes().to_vec();
                    if let Some(why) = slice_rule_fault(&rule, word == "new") {
                        return Err(bad(n, why, format!("rule={}", shown(&rule))));
                    }
                    let list = match word {
                        "interior" => &mut slice.interior,
                        "boundary" => &mut slice.boundary,
                        "new" => &mut slice.new,
                        other => {
                            return Err(bad(
                                n,
                                "an unknown rule kind",
                                format!("kind={}", shown(other.as_bytes())),
                            ))
                        }
                    };
                    if list.contains(&rule) {
                        return Err(bad(
                            n,
                            "a rule is stated twice in one list",
                            format!("kind={word}, rule={}", shown(&rule)),
                        ));
                    }
                    list.push(rule);
                }
                other => {
                    return Err(bad(
                        n,
                        "an unknown decomposition line",
                        format!("word={}", shown(other.as_bytes())),
                    ))
                }
            }
        }
        if !header {
            return Err(refuse(
                "a decomposition has no header line",
                "lines=blank_or_comment",
            ));
        }
        let Some(base) = base else {
            return Err(refuse("a decomposition states no base", "base=none"));
        };
        if slices.is_empty() {
            return Err(refuse("a decomposition states no slice", "slices=0"));
        }
        for s in &mut slices {
            s.interior.sort();
            s.boundary.sort();
            s.new.sort();
        }
        slices.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(Decomposition { base, slices })
    }

    /// The canonical encoding (the module docs).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(DECOMPOSITION_MAGIC);
        out.extend_from_slice(&ENCODING_VERSION.to_le_bytes());
        out.extend_from_slice(&self.base.0);
        out.extend_from_slice(&(self.slices.len() as u32).to_le_bytes());
        for s in &self.slices {
            s.put(&mut out);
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
}

impl ResolvedSlice {
    /// The canonical encoding (the module docs).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(SLICE_MAGIC);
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

/// The dispatch check of the module docs.
pub fn dispatch_check(d: &Decomposition, base: &Manifest) -> Result<Dispatch, OmError> {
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
    pub old: Option<Digest32>,
    pub new: Option<Digest32>,
}

/// A slice's change set, by path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangeSet {
    pub slice: Vec<u8>,
    pub changes: Vec<Change>,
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
}

impl Merged {
    pub fn text(&self) -> String {
        let mut out = format!(
            "merged sha256={} files={}\n",
            self.digest,
            self.manifest.entries.len()
        );
        for c in &self.changes {
            out.push_str(&c.text());
        }
        out.push_str(&format!("moved seams {}\n", self.moved.len()));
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
}

/// The merge of the module docs. `submissions` names each submitting slice
/// once; a slice that does not submit changes nothing.
pub fn merge(
    d: &Decomposition,
    base: &Manifest,
    submissions: &[(Vec<u8>, Manifest)],
) -> Result<Merged, OmError> {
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
    })
}
