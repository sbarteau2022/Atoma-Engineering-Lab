//! K-CODE edge extractor: file-reference edges of PR-MEM-3.
//!
//! Called by the `om-bench` binary (`mem3 extract-code`) and by the crate
//! tests (packet P8-03, ONE_MIND.md §6, §8.4.4).
//!
//! Provenance: PR-MEM-3 block "Corpus kinds", K-CODE, and Amendment 1
//! (Python imports). A node is a tracked file ending in `.rs`, `.ts`, `.tsx`
//! or `.py`. An edge joins A and B when A names B.
//!
//! Rust: a `use` path beginning `crate::`, `super::` or `self::`, resolved to
//! the file of its longest existing module prefix. `mod` declarations make no
//! edge. TypeScript: `import`, `export ... from` or `require` with a relative
//! path (a dynamic `import(...)` in part, see the limits), resolved as written or with `.ts`,
//! `.tsx`, `/index.ts`, `/index.tsx`. Python: an
//! absolute `import a.b` or `from a.b import c` resolves, from the repository
//! root and from each directory that holds an `__init__.py` chain to the
//! importing file's top package, to `a/b.py`, else `a/b/__init__.py`, and for
//! the `from` form to `a/b/c.py` when that file exists. A relative import
//! resolves from the importing file's package by its leading dots, the same
//! way. A Python import, a crate-relative `use` or a relative TypeScript path
//! that resolves to no tracked file makes no edge and is counted.
//!
//! Two runs on the same bytes give the same bytes. Nothing here measures a
//! graph or trains anything.
//!
//! Limits of the TypeScript scanner, kept because a change would build other
//! edges from the same input than the recorded ones: a string that follows
//! `export` with no `;` between counts as an import (`export const API =
//! "./b"`); an apostrophe in JSX text, or a quote in a regular expression,
//! opens a string and hides the next import; a dynamic `import(...)` is read
//! only when it stands inside another `import` or `export` statement, so
//! `await import("./b")` on its own line is missed.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::Path;
use std::process::Command;

/// One tracked source file. `path` is repository-relative, `/`-separated.
pub struct Source<'a> {
    pub path: &'a str,
    pub bytes: &'a [u8],
}

/// The edge file, the node-path list and the counts.
#[derive(Debug)]
pub struct Extraction {
    /// An `om-edges 1` file; empty when there is no node.
    pub edge_bytes: Vec<u8>,
    /// One repository-relative path per line, node id order, ending in one newline
    /// when there is at least one node.
    pub node_list: String,
    pub files: usize,
    pub edges: usize,
    /// References that named no tracked file (the module docs say which
    /// count).
    pub unresolved: usize,
}

/// Why `extract-code` refused a tree.
#[derive(Debug)]
pub enum CheckoutFail {
    /// The path is not inside a git work tree.
    NotGitCheckout,
    /// `HEAD` is not the named commit, or the name does not resolve. `head` is
    /// what `HEAD` is; it is empty when `HEAD` does not resolve, and always from
    /// [`extract_commit_tree`].
    NotAtCommit { requested: String, head: String },
    /// `git status --porcelain` is not empty.
    UncommittedChanges,
    /// `git` itself failed.
    Git(String),
    /// A tracked file could not be read, or the output directory could not be written.
    Io(io::Error),
}

impl std::fmt::Display for CheckoutFail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CheckoutFail::NotGitCheckout => write!(f, "not a git checkout"),
            CheckoutFail::NotAtCommit { requested, head } => {
                if head.is_empty() {
                    write!(f, "not at commit {requested}")
                } else {
                    write!(f, "not at commit {requested} (HEAD is {head})")
                }
            }
            CheckoutFail::UncommittedChanges => write!(f, "uncommitted changes"),
            CheckoutFail::Git(s) => write!(f, "git failed: {s}"),
            CheckoutFail::Io(e) => write!(f, "extract-code: {e}"),
        }
    }
}

impl std::error::Error for CheckoutFail {}

/// Extract edges from an explicit file list. Paths are repository-relative.
/// The same list in any order gives the same bytes: nodes are sorted by path.
pub fn extract_sources(sources: &[Source<'_>]) -> Extraction {
    let mut files: BTreeMap<String, String> = BTreeMap::new();
    for src in sources {
        if is_source_path(src.path) {
            files.insert(
                src.path.to_string(),
                String::from_utf8_lossy(src.bytes).into_owned(),
            );
        }
    }
    extract_map(&files)
}

/// Refuse a work tree that is not a git checkout at `commit` or that has
/// uncommitted changes, then extract its tracked source files.
pub fn extract_checkout(root: &Path, commit: &str) -> Result<Extraction, CheckoutFail> {
    let inside = git(root, &["rev-parse", "--is-inside-work-tree"]);
    match inside {
        Ok(s) if s.trim() == "true" => {}
        Ok(_) | Err(_) => return Err(CheckoutFail::NotGitCheckout),
    }
    let head = git(root, &["rev-parse", "HEAD"]).map_err(|_| CheckoutFail::NotAtCommit {
        requested: commit.to_string(),
        head: String::new(),
    })?;
    let head = head.trim().to_string();
    let spec = format!("{commit}^{{commit}}");
    let want = match git(root, &["rev-parse", "--verify", &spec]) {
        Ok(s) => s.trim().to_string(),
        Err(_) => {
            return Err(CheckoutFail::NotAtCommit {
                requested: commit.to_string(),
                head,
            });
        }
    };
    if want != head {
        return Err(CheckoutFail::NotAtCommit {
            requested: commit.to_string(),
            head,
        });
    }
    let porcelain = git(root, &["status", "--porcelain", "--untracked-files=normal"])?;
    if !porcelain.trim().is_empty() {
        return Err(CheckoutFail::UncommittedChanges);
    }
    let listed = git(root, &["ls-files", "-z"])?;
    let mut files = BTreeMap::new();
    for path in listed.split('\0') {
        if path.is_empty() || !is_source_path(path) {
            continue;
        }
        // Git stores a link as the name it points at; following it would read
        // another file than the commit holds.
        let full = root.join(path);
        let bytes = match fs::read_link(&full) {
            Ok(target) => target.into_os_string().into_encoded_bytes(),
            Err(_) => fs::read(&full).map_err(CheckoutFail::Io)?,
        };
        files.insert(
            path.to_string(),
            String::from_utf8_lossy(&bytes).into_owned(),
        );
    }
    Ok(extract_map(&files))
}

/// Read the tree of `commit` with `git ls-tree` and `git show` and extract it.
///
/// Does not require `HEAD` to be that commit and does not check the work tree
/// out. It is for a pin that is not the checked-out commit (packet P8-03);
/// `om-reuse` calls it. The command uses [`extract_checkout`], which refuses.
pub fn extract_commit_tree(root: &Path, commit: &str) -> Result<Extraction, CheckoutFail> {
    let spec = format!("{commit}^{{commit}}");
    let full = match git(root, &["rev-parse", "--verify", &spec]) {
        Ok(s) => s.trim().to_string(),
        Err(_) => {
            return Err(CheckoutFail::NotAtCommit {
                requested: commit.to_string(),
                head: String::new(),
            });
        }
    };
    let listed = git(root, &["ls-tree", "-r", "--name-only", "-z", &full])?;
    let mut files = BTreeMap::new();
    for path in listed.split('\0') {
        if path.is_empty() || !is_source_path(path) {
            continue;
        }
        let spec = format!("{full}:{path}");
        let bytes = git_bytes(root, &["show", &spec])?;
        files.insert(
            path.to_string(),
            String::from_utf8_lossy(&bytes).into_owned(),
        );
    }
    Ok(extract_map(&files))
}

/// Write `code.edges`, `code.nodes` and `counts.txt` under `out_dir`.
pub fn write_extraction(out_dir: &Path, ext: &Extraction) -> Result<(), CheckoutFail> {
    fs::create_dir_all(out_dir).map_err(CheckoutFail::Io)?;
    fs::write(out_dir.join("code.edges"), &ext.edge_bytes).map_err(CheckoutFail::Io)?;
    fs::write(out_dir.join("code.nodes"), ext.node_list.as_bytes()).map_err(CheckoutFail::Io)?;
    let counts = format!(
        "files {}\nedges {}\nunresolved {}\n",
        ext.files, ext.edges, ext.unresolved
    );
    fs::write(out_dir.join("counts.txt"), counts).map_err(CheckoutFail::Io)?;
    Ok(())
}

fn extract_map(files: &BTreeMap<String, String>) -> Extraction {
    let paths: Vec<&str> = files.keys().map(String::as_str).collect();
    let set: BTreeSet<String> = files.keys().cloned().collect();
    let index: BTreeMap<&str, u32> = paths
        .iter()
        .enumerate()
        .map(|(i, p)| (*p, i as u32))
        .collect();
    let roots: Vec<String> = paths
        .iter()
        .copied()
        .filter(|p| p.ends_with(".rs") && is_cargo_crate_root(p))
        .map(str::to_string)
        .collect();

    let mut edge_set: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut unresolved: usize = 0;

    for (path, text) in files {
        let refs = references_of(path, text, &set, &roots);
        for r in refs {
            match r {
                Ref::Edge(other) => {
                    let a = index[path.as_str()];
                    let b = index[other];
                    if a != b {
                        edge_set.insert(if a < b { (a, b) } else { (b, a) });
                    }
                }
                Ref::Unresolved => unresolved += 1,
            }
        }
    }

    let n = paths.len();
    let edges: Vec<(u32, u32)> = edge_set.iter().copied().collect();
    let edge_bytes = if n == 0 {
        Vec::new()
    } else {
        emit_edges(n, &edges)
    };
    let mut node_list = String::new();
    for p in &paths {
        node_list.push_str(p);
        node_list.push('\n');
    }
    Extraction {
        edge_bytes,
        node_list,
        files: n,
        edges: edges.len(),
        unresolved,
    }
}

enum Ref<'a> {
    Edge(&'a str),
    Unresolved,
}

fn references_of<'a>(
    path: &str,
    text: &str,
    files: &'a BTreeSet<String>,
    roots: &[String],
) -> Vec<Ref<'a>> {
    if path.ends_with(".rs") {
        rust_refs(path, text, files, roots)
    } else if path.ends_with(".py") {
        python_refs(path, text, files)
    } else {
        ts_refs(path, text, files)
    }
}

fn emit_edges(n: usize, edges: &[(u32, u32)]) -> Vec<u8> {
    let mut out = String::new();
    out.push_str("om-edges 1\n");
    out.push_str(&format!("nodes {n}\n"));
    for &(u, v) in edges {
        out.push_str(&format!("{u} {v}\n"));
    }
    out.into_bytes()
}

fn is_source_path(path: &str) -> bool {
    path.ends_with(".rs")
        || path.ends_with(".ts")
        || path.ends_with(".tsx")
        || path.ends_with(".py")
}

// ----- Rust -----------------------------------------------------------------

fn rust_refs<'a>(
    path: &str,
    text: &str,
    files: &'a BTreeSet<String>,
    roots: &[String],
) -> Vec<Ref<'a>> {
    let ctx = crate_context(path, roots);
    let mut out = Vec::new();
    for (inline, segs) in rust_use_paths(text) {
        if !is_crate_relative(&segs) {
            continue;
        }
        match resolve_rust(&ctx, &inline, &segs, files) {
            Some(found) => out.push(Ref::Edge(found)),
            None => out.push(Ref::Unresolved),
        }
    }
    out
}

struct CrateCtx {
    mod_dir: String,
    root_file: Option<String>,
    file_mods: Vec<String>,
}

fn crate_context(path: &str, roots: &[String]) -> CrateCtx {
    if is_cargo_crate_root(path) {
        return CrateCtx {
            mod_dir: parent(path),
            root_file: Some(path.to_string()),
            file_mods: Vec::new(),
        };
    }
    let mut best_len: Option<usize> = None;
    let mut best_rank: u8 = 0;
    let mut winners: Vec<&str> = Vec::new();
    let mut mods = Vec::new();
    for root in roots {
        let dir = parent(root);
        if !dir.is_empty() && !path.starts_with(&format!("{dir}/")) {
            continue;
        }
        let rel = if dir.is_empty() {
            path
        } else {
            &path[dir.len() + 1..]
        };
        let rank = root_rank(root);
        let len = dir.len();
        let take = match best_len {
            None => true,
            Some(bl) => len > bl || (len == bl && rank > best_rank),
        };
        if take {
            best_len = Some(len);
            best_rank = rank;
            winners.clear();
            winners.push(root.as_str());
            mods = module_segments(rel);
        } else if best_len == Some(len) && rank == best_rank {
            winners.push(root.as_str());
        }
    }
    if winners.is_empty() {
        return CrateCtx {
            mod_dir: parent(path),
            root_file: Some(path.to_string()),
            file_mods: Vec::new(),
        };
    }
    CrateCtx {
        mod_dir: parent(winners[0]),
        root_file: if winners.len() == 1 {
            Some(winners[0].to_string())
        } else {
            None
        },
        file_mods: mods,
    }
}

fn is_cargo_crate_root(path: &str) -> bool {
    let name = file_name(path);
    if name == "lib.rs" || name == "main.rs" || name == "build.rs" {
        return true;
    }
    let dir = parent(path);
    let in_dir = |suffix: &str| dir == suffix || dir.ends_with(&format!("/{suffix}"));
    if in_dir("src/bin") && name.ends_with(".rs") {
        return true;
    }
    if (in_dir("tests") || in_dir("benches") || in_dir("examples"))
        && name.ends_with(".rs")
        && name != "mod.rs"
    {
        return true;
    }
    false
}

fn root_rank(path: &str) -> u8 {
    match file_name(path) {
        "lib.rs" => 2,
        "main.rs" => 1,
        _ => 0,
    }
}

fn module_segments(rel: &str) -> Vec<String> {
    let stem = if let Some(rest) = rel.strip_suffix("/mod.rs") {
        rest
    } else if let Some(rest) = rel.strip_suffix(".rs") {
        rest
    } else {
        rel
    };
    if stem.is_empty() {
        Vec::new()
    } else {
        stem.split('/').map(str::to_string).collect()
    }
}

fn is_crate_relative(segs: &[String]) -> bool {
    matches!(
        segs.first().map(String::as_str),
        Some("crate" | "super" | "self")
    )
}

fn resolve_rust<'a>(
    ctx: &CrateCtx,
    inline: &[String],
    segs: &[String],
    files: &'a BTreeSet<String>,
) -> Option<&'a str> {
    let module = apply_use_path(&ctx.file_mods, inline, segs)?;
    let found = file_for_module(&ctx.mod_dir, ctx.root_file.as_deref(), &module, files)?;
    Some(found)
}

/// Turn a `use` path into a module path from the crate root.
/// `None` when `super` climbs above the crate.
fn apply_use_path(file_mods: &[String], inline: &[String], segs: &[String]) -> Option<Vec<String>> {
    if segs.is_empty() {
        return None;
    }
    let mut cur = file_mods.to_vec();
    cur.extend_from_slice(inline);
    let mut i = 0;
    match segs[0].as_str() {
        "crate" => {
            cur.clear();
            i = 1;
        }
        "self" => i = 1,
        "super" => {
            while i < segs.len() && segs[i] == "super" {
                cur.pop()?;
                i += 1;
            }
        }
        _ => return None,
    }
    cur.extend_from_slice(&segs[i..]);
    Some(cur)
}

fn file_for_module<'a>(
    mod_dir: &str,
    root_file: Option<&str>,
    module: &[String],
    files: &'a BTreeSet<String>,
) -> Option<&'a str> {
    if module.is_empty() {
        return root_file.and_then(|r| files.get(r).map(String::as_str));
    }
    for len in (1..=module.len()).rev() {
        let rel = module[..len].join("/");
        let as_rs = join(mod_dir, &format!("{rel}.rs"));
        if let Some(hit) = files.get(&as_rs) {
            return Some(hit.as_str());
        }
        let as_mod = join(mod_dir, &format!("{rel}/mod.rs"));
        if let Some(hit) = files.get(&as_mod) {
            return Some(hit.as_str());
        }
    }
    None
}

/// `(inline module stack, use-path segments)` for every `use` in the file.
/// `mod` names are tracked so `use super` inside `mod tests` names the file
/// itself, not the file's parent. Braces of a `use` tree are not modules.
fn rust_use_paths(text: &str) -> Vec<(Vec<String>, Vec<String>)> {
    let b = text.as_bytes();
    let mut i = 0;
    let mut stack: Vec<Option<String>> = Vec::new();
    let mut out = Vec::new();
    while i < b.len() {
        i = skip_trivia(text, i);
        if i >= b.len() {
            break;
        }
        if let Some(j) = try_skip_literal(text, i) {
            i = j;
            continue;
        }
        if b[i] == b'\'' {
            i = skip_tick(text, i);
            continue;
        }
        if let Some((j, ident)) = read_ident(text, i) {
            if ident == "mod" {
                let k = skip_trivia(text, j);
                if let Some((k2, name)) = read_ident(text, k) {
                    let k3 = skip_trivia(text, k2);
                    if text[k3..].starts_with('{') {
                        stack.push(Some(name));
                        i = k3 + 1;
                        continue;
                    }
                }
                i = j;
                continue;
            }
            if ident == "use" {
                let inline: Vec<String> = stack.iter().filter_map(|s| s.clone()).collect();
                let (k, paths) = parse_use_tree(text, j);
                for p in paths {
                    out.push((inline.clone(), p));
                }
                i = k;
                continue;
            }
            i = j;
            continue;
        }
        if b[i] == b'{' {
            stack.push(None);
            i += 1;
            continue;
        }
        if b[i] == b'}' {
            stack.pop();
            i += 1;
            continue;
        }
        i += 1;
    }
    out
}

/// The paths of one `use` tree. Open groups are kept in a list of their
/// prefix lengths, not on the stack, so no nesting overflows it.
fn parse_use_tree(text: &str, i: usize) -> (usize, Vec<Vec<String>>) {
    let mut paths = Vec::new();
    let mut path = Vec::new();
    let mut groups = Vec::new();
    let mut i = parse_use_node(text, i, &mut path, &mut groups, &mut paths);
    while let Some(&prefix) = groups.last() {
        i = skip_trivia(text, i);
        if i >= text.len() {
            break;
        }
        if text[i..].starts_with('}') {
            groups.pop();
            i += 1;
        } else if text[i..].starts_with(',') {
            i += 1;
        } else {
            path.truncate(prefix);
            let next = parse_use_node(text, i, &mut path, &mut groups, &mut paths);
            // Do not spin on a token this parser does not own.
            i = if next == i {
                i + text[i..].chars().next().map_or(1, char::len_utf8)
            } else {
                next
            };
        }
    }
    i = skip_trivia(text, i);
    if text[i..].starts_with(';') {
        i += 1;
    }
    (i, paths)
}

/// One path of a `use` tree from `i`, after the prefix in `path`. A `{` opens
/// a group: its prefix length is pushed to `groups` and the caller reads on.
fn parse_use_node(
    text: &str,
    mut i: usize,
    path: &mut Vec<String>,
    groups: &mut Vec<usize>,
    out: &mut Vec<Vec<String>>,
) -> usize {
    loop {
        i = skip_trivia(text, i);
        if i >= text.len() {
            return i;
        }
        if text[i..].starts_with('{') {
            groups.push(path.len());
            return i + 1;
        }
        if text[i..].starts_with('*') {
            if !path.is_empty() {
                out.push(path.clone());
            }
            return i + 1;
        }
        if text[i..].starts_with("::") {
            i += 2;
            continue;
        }
        let Some((j, seg)) = read_ident(text, i) else {
            return i;
        };
        let next = skip_trivia(text, j);
        let more = text[next..].starts_with("::");
        // Inside `use path::{self, ...}`, `self` is the prefix, not a segment.
        if !(seg == "self" && !path.is_empty()) {
            path.push(seg);
        }
        if !more {
            out.push(path.clone());
            return skip_rename(text, next);
        }
        i = next + 2;
    }
}

fn skip_rename(text: &str, i: usize) -> usize {
    let i = skip_trivia(text, i);
    let Some((j, seg)) = read_ident(text, i) else {
        return i;
    };
    if seg != "as" {
        return i;
    }
    let j = skip_trivia(text, j);
    read_ident(text, j).map(|(k, _)| k).unwrap_or(j)
}

fn skip_trivia(text: &str, mut i: usize) -> usize {
    let b = text.as_bytes();
    loop {
        if i >= b.len() {
            return i;
        }
        match b[i] {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'/' if b.get(i + 1) == Some(&b'/') => {
                i += 2;
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                i = skip_block_comment(text, i);
            }
            _ => return i,
        }
    }
}

fn skip_block_comment(text: &str, i: usize) -> usize {
    let b = text.as_bytes();
    let mut i = i + 2;
    let mut depth = 1i32;
    while i < b.len() && depth > 0 {
        if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
            depth += 1;
            i += 2;
        } else if b[i] == b'*' && b.get(i + 1) == Some(&b'/') {
            depth -= 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    i
}

/// Skip a string, raw string or character literal starting at `i`, if one
/// starts there.
fn try_skip_literal(text: &str, i: usize) -> Option<usize> {
    let b = text.as_bytes();
    if i >= b.len() {
        return None;
    }
    let mut j = i;
    let mut raw = false;
    if matches!(b.get(j), Some(b'b' | b'c')) {
        let n = b.get(j + 1).copied();
        if matches!(n, Some(b'"' | b'\'' | b'r')) {
            j += 1;
        }
    }
    if b.get(j) == Some(&b'r') {
        let n = b.get(j + 1).copied();
        if matches!(n, Some(b'"' | b'#')) {
            raw = true;
            j += 1;
        }
    }
    if j == i && b[i] != b'"' && b[i] != b'\'' {
        return None;
    }
    if b.get(j) == Some(&b'\'') && !raw {
        return Some(skip_tick(text, j));
    }
    if raw {
        let mut hashes = 0usize;
        while b.get(j) == Some(&b'#') {
            hashes += 1;
            j += 1;
        }
        if b.get(j) != Some(&b'"') {
            return None;
        }
        j += 1;
        while j < b.len() {
            if b[j] == b'"' {
                let mut k = 0;
                while k < hashes && b.get(j + 1 + k) == Some(&b'#') {
                    k += 1;
                }
                if k == hashes {
                    return Some(j + 1 + hashes);
                }
            }
            j += 1;
        }
        return Some(b.len());
    }
    if b.get(j) != Some(&b'"') {
        return None;
    }
    j += 1;
    while j < b.len() {
        if b[j] == b'\\' {
            j += 2;
            continue;
        }
        if b[j] == b'"' {
            return Some(j + 1);
        }
        j += 1;
    }
    Some(b.len())
}

fn skip_tick(text: &str, i: usize) -> usize {
    let b = text.as_bytes();
    if i >= b.len() {
        return i;
    }
    let mut j = i + 1;
    if b.get(j) == Some(&b'\\') {
        j += 1;
        if matches!(b.get(j), Some(b'u' | b'x')) {
            j += 1;
            if b.get(j) == Some(&b'{') {
                while j < b.len() && b[j] != b'}' {
                    j += 1;
                }
                if j < b.len() {
                    j += 1;
                }
            } else {
                j += 2;
            }
        } else {
            j += 1;
        }
        if b.get(j) == Some(&b'\'') {
            j += 1;
        }
        // An escape of a character of many bytes ends inside it.
        let mut j = j.min(b.len());
        while !text.is_char_boundary(j) {
            j += 1;
        }
        return j;
    }
    // `'a'` is a character. `'static` is a lifetime: a name and no closer.
    let one = text[j..].chars().next().map_or(0, char::len_utf8);
    if one > 0 && b.get(j + one) == Some(&b'\'') {
        return j + one + 1;
    }
    if let Some((end, _)) = read_plain_ident(text, j) {
        return end;
    }
    (i + 1).min(b.len())
}

fn read_ident(text: &str, i: usize) -> Option<(usize, String)> {
    let raw = text.get(i..)?.strip_prefix("r#");
    if raw.is_some_and(|r| read_plain_ident(r, 0).is_some()) {
        return read_plain_ident(text, i + 2);
    }
    read_plain_ident(text, i)
}

/// A name from `i`: a letter or `_`, then letters, digits and `_`, of any
/// alphabet. `None` inside a character.
fn read_plain_ident(text: &str, i: usize) -> Option<(usize, String)> {
    let rest = text.get(i..)?;
    let word = |c: char| c.is_alphanumeric() || c == '_';
    if !rest.starts_with(|c: char| word(c) && !c.is_numeric()) {
        return None;
    }
    let len = rest.find(|c| !word(c)).unwrap_or(rest.len());
    Some((i + len, rest[..len].to_string()))
}

// ----- Python ---------------------------------------------------------------

struct PyImport {
    /// Leading dots. 0 means an absolute import.
    dots: usize,
    module: Vec<String>,
    /// Empty when the statement is `import`, not `from`.
    names: Vec<String>,
    is_from: bool,
}

fn python_refs<'a>(path: &str, text: &str, files: &'a BTreeSet<String>) -> Vec<Ref<'a>> {
    let mut out = Vec::new();
    for imp in python_imports(text) {
        match resolve_python(path, &imp, files) {
            PyHit::Files(hits) => out.extend(hits.into_iter().map(Ref::Edge)),
            PyHit::Miss => out.push(Ref::Unresolved),
        }
    }
    out
}

enum PyHit<'a> {
    Files(Vec<&'a str>),
    Miss,
}

fn resolve_python<'a>(path: &str, imp: &PyImport, files: &'a BTreeSet<String>) -> PyHit<'a> {
    let roots = if imp.dots == 0 {
        absolute_roots(path, files)
    } else {
        match relative_base(path, imp.dots) {
            Some(base) => vec![base],
            None => return PyHit::Miss,
        }
    };
    for root in &roots {
        let mut hits = Vec::new();
        if let Some(m) = module_file(root, &imp.module, files) {
            hits.push(m);
        }
        if imp.is_from {
            for name in &imp.names {
                if name == "*" {
                    continue;
                }
                let mut parts = imp.module.clone();
                parts.push(name.clone());
                // Amendment 1: the `from` name is `a/b/c.py` when that file exists.
                let py = join(root, &format!("{}.py", parts.join("/")));
                if let Some(hit) = files.get(&py).map(String::as_str) {
                    if !hits.contains(&hit) {
                        hits.push(hit);
                    }
                }
            }
        }
        if !hits.is_empty() {
            return PyHit::Files(hits);
        }
    }
    PyHit::Miss
}

fn absolute_roots(path: &str, files: &BTreeSet<String>) -> Vec<String> {
    let mut roots = vec![String::new()];
    let chain = package_chain(path, files);
    if let Some(top) = chain.last() {
        let above = parent(top);
        if !above.is_empty() {
            roots.push(above);
        }
        for dir in chain.iter().rev() {
            if !roots.contains(dir) {
                roots.push(dir.clone());
            }
        }
    }
    roots
}

/// Directories from the file's package up to the top package, innermost first.
fn package_chain(path: &str, files: &BTreeSet<String>) -> Vec<String> {
    let mut chain = Vec::new();
    let mut dir = parent(path);
    loop {
        let init = join(&dir, "__init__.py");
        if !files.contains(&init) {
            break;
        }
        chain.push(dir.clone());
        if dir.is_empty() {
            break;
        }
        dir = parent(&dir);
    }
    chain
}

fn relative_base(path: &str, dots: usize) -> Option<String> {
    if dots == 0 {
        return None;
    }
    let mut dir = parent(path);
    for _ in 0..(dots - 1) {
        if dir.is_empty() {
            return None;
        }
        dir = parent(&dir);
    }
    Some(dir)
}

fn module_file<'a>(root: &str, parts: &[String], files: &'a BTreeSet<String>) -> Option<&'a str> {
    if parts.is_empty() {
        let init = join(root, "__init__.py");
        return files.get(&init).map(String::as_str);
    }
    let rel = parts.join("/");
    let py = join(root, &format!("{rel}.py"));
    if let Some(hit) = files.get(&py) {
        return Some(hit.as_str());
    }
    let init = join(root, &format!("{rel}/__init__.py"));
    files.get(&init).map(String::as_str)
}

fn python_imports(text: &str) -> Vec<PyImport> {
    let b = text.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        i = skip_py_gap(text, i);
        if i >= b.len() {
            break;
        }
        if let Some(j) = try_skip_py_string(text, i) {
            i = j;
            continue;
        }
        if let Some((j, ident)) = read_plain_ident(text, i) {
            if ident == "from" {
                let (k, imp) = parse_py_from(text, j);
                if let Some(imp) = imp {
                    out.push(imp);
                }
                i = k;
                continue;
            }
            if ident == "import" {
                let (k, imps) = parse_py_import(text, j);
                out.extend(imps);
                i = k;
                continue;
            }
            i = j;
            continue;
        }
        i += 1;
    }
    out
}

fn parse_py_from(text: &str, mut i: usize) -> (usize, Option<PyImport>) {
    i = skip_py_space(text, i);
    let mut dots = 0usize;
    let b = text.as_bytes();
    while i < b.len() && b[i] == b'.' {
        dots += 1;
        i += 1;
    }
    i = skip_py_space(text, i);
    let (mut i, module) = parse_dotted(text, i);
    i = skip_py_space(text, i);
    let (j, word) = match read_plain_ident(text, i) {
        Some(v) => v,
        None => return (i, None),
    };
    if word != "import" {
        return (j, None);
    }
    let (k, names) = parse_py_names(text, j);
    (
        k,
        Some(PyImport {
            dots,
            module,
            names,
            is_from: true,
        }),
    )
}

fn parse_py_import(text: &str, mut i: usize) -> (usize, Vec<PyImport>) {
    let mut out = Vec::new();
    loop {
        i = skip_py_space(text, i);
        let (j, module) = parse_dotted(text, i);
        if module.is_empty() {
            return (j, out);
        }
        i = skip_py_rename(text, j);
        out.push(PyImport {
            dots: 0,
            module,
            names: Vec::new(),
            is_from: false,
        });
        i = skip_py_space(text, i);
        if text[i..].starts_with(',') {
            i += 1;
            continue;
        }
        return (i, out);
    }
}

fn parse_py_names(text: &str, mut i: usize) -> (usize, Vec<String>) {
    i = skip_py_space(text, i);
    let mut depth = 0i32;
    if text[i..].starts_with('(') {
        depth = 1;
        i += 1;
    }
    let mut names = Vec::new();
    loop {
        i = if depth > 0 {
            skip_py_gap(text, i)
        } else {
            skip_py_space(text, i)
        };
        if i >= text.len() {
            return (i, names);
        }
        if text[i..].starts_with(',') {
            i += 1;
            continue;
        }
        if text[i..].starts_with('*') {
            names.push("*".to_string());
            i += 1;
            i = skip_py_rename(text, i);
            continue;
        }
        if let Some((j, name)) = read_plain_ident(text, i) {
            names.push(name);
            i = skip_py_rename(text, j);
            continue;
        }
        return (i, names);
    }
}

fn parse_dotted(text: &str, mut i: usize) -> (usize, Vec<String>) {
    let mut parts = Vec::new();
    i = skip_py_space(text, i);
    let Some((j, first)) = read_plain_ident(text, i) else {
        return (i, parts);
    };
    // `from . import name` — the keyword is not a module segment.
    if first == "import" {
        return (i, parts);
    }
    parts.push(first);
    i = j;
    loop {
        let k = skip_py_space(text, i);
        if !text[k..].starts_with('.') {
            return (i, parts);
        }
        let k = skip_py_space(text, k + 1);
        let Some((n, seg)) = read_plain_ident(text, k) else {
            return (k, parts);
        };
        parts.push(seg);
        i = n;
    }
}

fn skip_py_rename(text: &str, i: usize) -> usize {
    let i = skip_py_space(text, i);
    let Some((j, seg)) = read_plain_ident(text, i) else {
        return i;
    };
    if seg != "as" {
        return i;
    }
    let j = skip_py_space(text, j);
    read_plain_ident(text, j).map(|(k, _)| k).unwrap_or(j)
}

fn skip_py_space(text: &str, mut i: usize) -> usize {
    let b = text.as_bytes();
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\\') {
        if b[i] == b'\\' && b.get(i + 1) == Some(&b'\n') {
            i += 2;
            continue;
        }
        if b[i] == b'\\' {
            break;
        }
        i += 1;
    }
    i
}

fn skip_py_gap(text: &str, mut i: usize) -> usize {
    let b = text.as_bytes();
    loop {
        if i >= b.len() {
            return i;
        }
        match b[i] {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'#' => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'\\' if b.get(i + 1) == Some(&b'\n') => i += 2,
            _ => return i,
        }
    }
}

fn try_skip_py_string(text: &str, i: usize) -> Option<usize> {
    let b = text.as_bytes();
    if i >= b.len() {
        return None;
    }
    let mut j = i;
    while j < b.len() && matches!(b[j], b'r' | b'R' | b'b' | b'B' | b'f' | b'F' | b'u' | b'U') {
        let n = *b.get(j + 1)?;
        if matches!(
            n,
            b'\'' | b'"' | b'r' | b'R' | b'b' | b'B' | b'f' | b'F' | b'u' | b'U'
        ) {
            j += 1;
            continue;
        }
        break;
    }
    let quote = *b.get(j)?;
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    let triple = b.get(j + 1) == Some(&quote) && b.get(j + 2) == Some(&quote);
    if triple {
        j += 3;
        while j + 2 < b.len() {
            if b[j] == b'\\' {
                j += 2;
                continue;
            }
            if b[j] == quote && b[j + 1] == quote && b[j + 2] == quote {
                return Some(j + 3);
            }
            j += 1;
        }
        return Some(b.len());
    }
    j += 1;
    while j < b.len() {
        if b[j] == b'\\' {
            j += 2;
            continue;
        }
        if b[j] == quote {
            return Some(j + 1);
        }
        if b[j] == b'\n' {
            return Some(j);
        }
        j += 1;
    }
    Some(b.len())
}

// ----- TypeScript -----------------------------------------------------------

fn ts_refs<'a>(path: &str, text: &str, files: &'a BTreeSet<String>) -> Vec<Ref<'a>> {
    let mut out = Vec::new();
    let dir = parent(path);
    for spec in ts_specifiers(text) {
        if !spec.starts_with('.') {
            continue;
        }
        match resolve_ts(&dir, &spec, files) {
            Some(hit) => out.push(Ref::Edge(hit)),
            None => out.push(Ref::Unresolved),
        }
    }
    out
}

fn resolve_ts<'a>(dir: &str, spec: &str, files: &'a BTreeSet<String>) -> Option<&'a str> {
    let norm = normalize_rel(dir, spec)?;
    if let Some(hit) = files.get(&norm) {
        return Some(hit.as_str());
    }
    for suffix in [".ts", ".tsx", "/index.ts", "/index.tsx"] {
        let candidate = format!("{norm}{suffix}");
        if let Some(hit) = files.get(&candidate) {
            return Some(hit.as_str());
        }
    }
    None
}

fn normalize_rel(dir: &str, spec: &str) -> Option<String> {
    let combined = if dir.is_empty() {
        spec.to_string()
    } else {
        format!("{dir}/{spec}")
    };
    let mut stack: Vec<&str> = Vec::new();
    for part in combined.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        if part == ".." {
            stack.pop()?;
        } else {
            stack.push(part);
        }
    }
    Some(stack.join("/"))
}

fn ts_specifiers(text: &str) -> Vec<String> {
    let b = text.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        i = skip_trivia(text, i);
        if i >= b.len() {
            break;
        }
        if let Some(j) = try_skip_ts_string_or_template(text, i) {
            i = j;
            continue;
        }
        if let Some((j, ident)) = read_plain_ident(text, i) {
            if ident == "require" {
                let k = skip_trivia(text, j);
                if text[k..].starts_with('(') {
                    if let Some(spec) = ts_string_after(text, k + 1) {
                        out.push(spec);
                    }
                }
                i = j;
                continue;
            }
            if ident == "import" || ident == "export" {
                if let Some(spec) = ts_from_specifier(text, j) {
                    out.push(spec);
                }
                i = j;
                continue;
            }
            i = j;
            continue;
        }
        i += 1;
    }
    out
}

/// The module specifier of an `import` or `export`, if it has a string one.
fn ts_from_specifier(text: &str, mut i: usize) -> Option<String> {
    let b = text.as_bytes();
    let mut depth = 0i32;
    let end = (i + 2000).min(b.len());
    while i < end {
        i = skip_trivia(text, i);
        if i >= end {
            break;
        }
        if let Some(j) = try_skip_ts_string_or_template(text, i) {
            // A string before `from` is `import "./x"`.
            if depth == 0 && (b[i] == b'"' || b[i] == b'\'') {
                return ts_quoted(text, i);
            }
            i = j;
            continue;
        }
        if b[i] == b'(' || b[i] == b'{' {
            depth += 1;
            i += 1;
            continue;
        }
        if b[i] == b')' || b[i] == b'}' {
            depth -= 1;
            i += 1;
            continue;
        }
        if depth == 0 && b[i] == b';' {
            return None;
        }
        if let Some((j, ident)) = read_plain_ident(text, i) {
            if ident == "from" && depth == 0 {
                return ts_string_after(text, j);
            }
            // A dynamic `import(` met inside this window: its string.
            if ident == "import" {
                let k = skip_trivia(text, j);
                if text[k..].starts_with('(') {
                    return ts_string_after(text, k + 1);
                }
            }
            i = j;
            continue;
        }
        i += 1;
    }
    None
}

fn ts_string_after(text: &str, i: usize) -> Option<String> {
    let i = skip_trivia(text, i);
    ts_quoted(text, i)
}

fn ts_quoted(text: &str, i: usize) -> Option<String> {
    let b = text.as_bytes();
    if i >= b.len() || (b[i] != b'"' && b[i] != b'\'') {
        return None;
    }
    let quote = b[i];
    let mut j = i + 1;
    let mut s = Vec::new();
    while j < b.len() {
        if b[j] == b'\\' {
            if j + 1 < b.len() {
                s.push(b[j + 1]);
                j += 2;
                continue;
            }
            break;
        }
        if b[j] == quote {
            return Some(String::from_utf8_lossy(&s).into_owned());
        }
        s.push(b[j]);
        j += 1;
    }
    None
}

/// Skip one quoted string or template literal. `${}` inside a template is not re-scanned.
fn try_skip_ts_string_or_template(text: &str, i: usize) -> Option<usize> {
    let b = text.as_bytes();
    if i >= b.len() {
        return None;
    }
    if b[i] == b'"' || b[i] == b'\'' {
        let quote = b[i];
        let mut j = i + 1;
        while j < b.len() {
            if b[j] == b'\\' {
                j += 2;
                continue;
            }
            if b[j] == quote {
                return Some(j + 1);
            }
            j += 1;
        }
        return Some(b.len());
    }
    if b[i] == b'`' {
        let mut j = i + 1;
        while j < b.len() {
            if b[j] == b'\\' {
                j += 2;
                continue;
            }
            if b[j] == b'`' {
                return Some(j + 1);
            }
            j += 1;
        }
        return Some(b.len());
    }
    None
}

// ----- paths and git --------------------------------------------------------

fn parent(path: &str) -> String {
    match path.rfind('/') {
        Some(i) => path[..i].to_string(),
        None => String::new(),
    }
}

fn file_name(path: &str) -> &str {
    match path.rfind('/') {
        Some(i) => &path[i + 1..],
        None => path,
    }
}

fn join(root: &str, rel: &str) -> String {
    if root.is_empty() {
        rel.to_string()
    } else if rel.is_empty() {
        root.to_string()
    } else {
        format!("{root}/{rel}")
    }
}

fn git(root: &Path, args: &[&str]) -> Result<String, CheckoutFail> {
    let bytes = git_bytes(root, args)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// `git` in `root`, deaf to the variables that would point it elsewhere, and
/// reading objects as they were written: none replaced, no grafts.
fn git_bytes(root: &Path, args: &[&str]) -> Result<Vec<u8>, CheckoutFail> {
    let mut git = Command::new("git");
    for var in [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_REPLACE_REF_BASE",
        "GIT_SHALLOW_FILE",
        "GIT_NAMESPACE",
    ] {
        git.env_remove(var);
    }
    let output = git
        .env("GIT_NO_REPLACE_OBJECTS", "1")
        .env("GIT_GRAFT_FILE", "/dev/null")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .map_err(|e| CheckoutFail::Git(e.to_string()))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(CheckoutFail::Git(if err.is_empty() {
            format!("exit {}", output.status)
        } else {
            err
        }));
    }
    Ok(output.stdout)
}

/// Each scanner on small sources, with the answer it must give.
#[cfg(test)]
mod scanners {
    use super::*;

    #[test]
    fn a_rust_literal_is_skipped_to_its_closer() {
        for (text, end) in [
            (r#""a\"b" x"#, Some(6)),
            (r#"r"a\" x"#, Some(5)),
            (r##"r#"a"b"# x"##, Some(8)),
            (r###"r##"a"#"## "###, Some(10)),
            (r#"br"x" y"#, Some(5)),
            (r#"b"x" y"#, Some(4)),
            (r#"c"x" y"#, Some(4)),
            ("b'x' y", Some(4)),
            ("'a' y", Some(3)),
            (r#""open"#, Some(5)),
            (r#"r"open"#, Some(6)),
            // A hash after the closer is not part of it.
            (r##"r"a"# x"##, Some(4)),
            ("r#type", None),
            ("break", None),
            ("x \"\"", None),
            ("", None),
        ] {
            assert_eq!(try_skip_literal(text, 0), end, "{text:?}");
        }
    }

    #[test]
    fn a_character_is_told_from_a_lifetime() {
        for (text, end) in [
            ("'a' x", 3),
            ("'é' x", 4),
            ("'static x", 7),
            (r"'\n' x", 4),
            (r"'\x41' x", 6),
            (r"'\u{1F600}' x", 11),
            (r"'\u{12", 6),
            (r"'\é", 4),
            (r"'\", 2),
            ("'( x", 1),
            ("'", 1),
        ] {
            assert_eq!(skip_tick(text, 0), end, "{text:?}");
        }
        // Away from the start of the text.
        assert_eq!(skip_tick(r"ab'\x41' x", 2), 8);
    }

    #[test]
    fn rust_comments_nest_and_are_blank() {
        for (text, end) in [
            ("  // c\n\t x", 9),
            ("/* a /* b */ c */x", 17),
            ("/*/ y */x", 8),
            ("/**/x", 4),
            ("/*a*b/c*/x", 9),
            ("/x", 0),
            ("/", 0),
            ("/* open", 7),
            ("// end", 6),
        ] {
            assert_eq!(skip_trivia(text, 0), end, "{text:?}");
        }
        assert_eq!(read_ident("r#type x", 0), Some((6, "type".into())));
        assert_eq!(read_ident("r#1", 0), Some((1, "r".into())));
        assert_eq!(read_ident("_a9é+", 0), Some((5, "_a9é".into())));
        assert_eq!(read_ident("9a", 0), None);
    }

    #[test]
    fn every_use_path_is_read_with_the_inline_modules_around_it() {
        let text = r##"
use crate::a;
const S: &str = "use crate::no;";
const R: &str = r#"use crate::no;"#;
const C: char = '{';
fn f<'a>(x: &'a str) { use super::b::{self, c as d, e::*}; }
mod inner {
    mod decl;
    use self::f;
    fn g() { let _ = '}'; }
    use super::g;
}
use crate::h::{i::{j, k}, l as m, € n, };
/* use crate::no; */
// use crate::no;
mod /* c */ second // c
{
    use super::o;
}
use ::lead::z;
use crate::{p
"##;
        let got: Vec<String> = rust_use_paths(text)
            .iter()
            .map(|(inline, segs)| format!("{}|{}", inline.join("::"), segs.join("::")))
            .collect();
        assert_eq!(
            got,
            [
                "|crate::a",
                "|super::b",
                "|super::b::c",
                "|super::b::e",
                "inner|self::f",
                "inner|super::g",
                "|crate::h::i::j",
                "|crate::h::i::k",
                "|crate::h::l",
                "|crate::h::n",
                "second|super::o",
                "|lead::z",
                "|crate::p",
            ]
        );
    }

    #[test]
    fn the_crate_of_a_file_is_its_nearest_root() {
        for (path, is_root) in [
            ("src/lib.rs", true),
            ("src/main.rs", true),
            ("build.rs", true),
            ("src/bin/x.rs", true),
            ("src/bin/x.py", false),
            ("c/tests/x.rs", true),
            ("benches/x.rs", true),
            ("examples/x.rs", true),
            ("tests/mod.rs", false),
            ("tests/x.py", false),
            ("src/x.rs", false),
            ("mytests/x.rs", false),
        ] {
            assert_eq!(is_cargo_crate_root(path), is_root, "{path}");
        }
        assert_eq!(
            ["a/lib.rs", "a/main.rs", "a/build.rs"].map(root_rank),
            [2, 1, 0]
        );
        let roots: Vec<String> = [
            "lib.rs",
            "c/src/main.rs",
            "c/src/lib.rs",
            "d/tests/one.rs",
            "d/tests/two.rs",
            "sub/build.rs",
        ]
        .map(String::from)
        .to_vec();
        let ctx = |path: &str| {
            let c = crate_context(path, &roots);
            (c.mod_dir, c.root_file, c.file_mods.join("::"))
        };
        let s = |v: &str| v.to_string();
        // The nearest folder with a root wins, and `lib.rs` over `main.rs`.
        assert_eq!(
            ctx("c/src/a/b.rs"),
            (s("c/src"), Some(s("c/src/lib.rs")), s("a::b"))
        );
        // The same when `lib.rs` is listed first.
        let sorted = crate_context("c/src/a.rs", &[s("c/src/lib.rs"), s("c/src/main.rs")]);
        assert_eq!(sorted.root_file, Some(s("c/src/lib.rs")));
        assert_eq!(ctx("c/x.rs"), (s(""), Some(s("lib.rs")), s("c::x")));
        assert_eq!(ctx("sub.rs"), (s(""), Some(s("lib.rs")), s("sub")));
        // Two roots of one rank: the folder is known, the root file is not.
        assert_eq!(
            ctx("d/tests/common/mod.rs"),
            (s("d/tests"), None, s("common"))
        );
        assert_eq!(
            ctx("c/src/main.rs"),
            (s("c/src"), Some(s("c/src/main.rs")), s(""))
        );
        let lone = crate_context("a/b.rs", &[s("z/lib.rs")]);
        assert_eq!((lone.mod_dir, lone.root_file), (s("a"), Some(s("a/b.rs"))));
    }

    #[test]
    fn python_imports_are_read_outside_strings_and_comments() {
        let text = "import os, sys as s, a . b\n\
from . import x\n\
from .. pkg.mod import (y as z,  # c\n    w, \\\n    v)\n\
from a import *\n\
x = \"import no\"\n\
y = '''\nimport no\n'''\n\
z = rb\"from no import q\" # import no\n\
from b import c; import d\n\
from e import f \\\n, g\n\
from h import i\nj, k\n\
from . l import (m)\n";
        let got: Vec<String> = python_imports(text)
            .iter()
            .map(|p| format!("{}:{}:{}", p.dots, p.module.join("."), p.names.join(",")))
            .collect();
        assert_eq!(
            got,
            [
                "0:os:",
                "0:sys:",
                "0:a.b:",
                "1::x",
                "2:pkg.mod:y,w,v",
                "0:a:*",
                "0:b:c",
                "0:d:",
                "0:e:f,g",
                "0:h:i",
                "1:l:m",
            ]
        );
        // A file that stops inside a statement is read to its end.
        for cut in ["from", "from .", "from a import (", "import"] {
            assert!(
                python_imports(cut).iter().all(|p| p.names.is_empty()),
                "{cut}"
            );
        }
    }

    #[test]
    fn a_python_string_is_skipped_to_its_closer() {
        for (text, end) in [
            ("'a' x", Some(3)),
            (r#""a\"b" x"#, Some(6)),
            ("'''a'b''' x", Some(9)),
            ("'''a'''", Some(7)),
            (r#""""a\"""""#, Some(9)),
            (r#""""x"#, Some(4)),
            ("'ab\nx", Some(3)),
            ("'ab", Some(3)),
            ("rb'x' y", Some(5)),
            ("f\"x\" y", Some(4)),
            ("Rf'x' y", Some(5)),
            ("u'y' x", Some(4)),
            ("r = 1", None),
            ("r", None),
            ("x", None),
            ("", None),
        ] {
            assert_eq!(try_skip_py_string(text, 0), end, "{text:?}");
        }
        for (text, end) in [(" \t x", 3), (" \\\n x", 4), (" \\x", 1), ("  ", 2)] {
            assert_eq!(skip_py_space(text, 0), end, "{text:?}");
        }
        for (text, end) in [(" # c\n\r x", 7), ("\\\n x", 3), ("\\x", 0), ("#", 1)] {
            assert_eq!(skip_py_gap(text, 0), end, "{text:?}");
        }
    }

    #[test]
    fn a_python_root_is_the_repository_and_the_package_chain() {
        let files: BTreeSet<String> = [
            "a/__init__.py",
            "a/b/__init__.py",
            "a/b/c.py",
            "top/pkg/__init__.py",
            "top/pkg/m.py",
            "__init__.py",
        ]
        .map(String::from)
        .into();
        assert_eq!(package_chain("a/b/c.py", &files), ["a/b", "a", ""]);
        assert_eq!(
            absolute_roots("top/pkg/m.py", &files),
            ["", "top", "top/pkg"]
        );
        assert_eq!(absolute_roots("x/y.py", &files), [""]);
        assert_eq!(relative_base("a/b/c.py", 0), None);
        assert_eq!(relative_base("a/b/c.py", 1), Some("a/b".into()));
        assert_eq!(relative_base("a/b/c.py", 3), Some(String::new()));
        assert_eq!(relative_base("a/b/c.py", 4), None);
    }

    #[test]
    fn typescript_specifiers_are_read_outside_strings_and_comments() {
        let text = r#"
import x from './a';
import { y, z } from "./b"
import './c';
export * from './d';
export { from } from './e';
const f = require ('./f');
// import h from './no';
/* require('./no') */
const s = "require('./no') \" require('./no')";
const t = `require('./no') \` ${x}`;
export const k = 1; const from = './no';
export default function () {} from;
import q from './\'q';
import(a, './no');
require(name);
"#;
        assert_eq!(
            ts_specifiers(text),
            ["./a", "./b", "./c", "./d", "./e", "./f", "./'q"]
        );
    }

    /// The module comment says which dynamic imports are read.
    #[test]
    fn a_dynamic_import_is_read_only_inside_another_statement() {
        assert_eq!(
            ts_specifiers("export const g = () => import('./g');"),
            ["./g"]
        );
        assert!(ts_specifiers("const g = await import('./g');").is_empty());
    }

    #[test]
    fn a_statement_ends_at_its_semicolon_or_its_window() {
        assert!(ts_specifiers("export const a = 1; 'y';").is_empty());
        let far = |spaces: usize| format!("export default a{}from 'x'", " ".repeat(spaces));
        assert_eq!(ts_specifiers(&far(1900)), ["x"]);
        assert!(ts_specifiers(&far(2100)).is_empty());
    }

    #[test]
    fn a_python_string_is_read_to_its_closer_or_the_end() {
        for (text, end) in [
            (r"'abcd\'e' y", 9),
            ("'''abc", 6),
            ("'''ab'", 6),
            ("'''a''", 6),
        ] {
            assert_eq!(try_skip_py_string(text, 0), Some(end), "{text:?}");
        }
    }

    #[test]
    fn typescript_strings_are_skipped_and_read() {
        for (text, end) in [
            (r#""a\"b" x"#, Some(6)),
            ("'a' x", Some(3)),
            (r"`a\`b` x", Some(6)),
            ("'open", Some(5)),
            ("`open", Some(5)),
            ("x", None),
            ("", None),
        ] {
            assert_eq!(try_skip_ts_string_or_template(text, 0), end, "{text:?}");
        }
        for (text, read) in [
            (r#""a\"b" x"#, Some("a\"b")),
            ("'ab'", Some("ab")),
            ("`ab`", None),
            ("'ab", None),
            (r"'ab\", None),
            ("x", None),
            ("", None),
        ] {
            assert_eq!(ts_quoted(text, 0).as_deref(), read, "{text:?}");
        }
        let files: BTreeSet<String> =
            ["a/b.ts", "a/c.tsx", "a/d/index.ts", "a/e/index.tsx", "f.ts"]
                .map(String::from)
                .into();
        let hit = |spec: &str| resolve_ts("a", spec, &files);
        assert_eq!(hit("./b"), Some("a/b.ts"));
        assert_eq!(hit("./c.tsx"), Some("a/c.tsx"));
        assert_eq!(hit("./d"), Some("a/d/index.ts"));
        assert_eq!(hit("./e"), Some("a/e/index.tsx"));
        assert_eq!(hit("..//./f"), Some("f.ts"));
        assert_eq!(hit("../../f"), None);
    }

    #[test]
    fn an_extraction_is_written_and_a_git_folder_is_not_a_checkout() {
        let ext = extract_sources(&[
            Source {
                path: "src/lib.rs",
                bytes: b"use crate::a; use crate::Me; use self::gone::x;",
            },
            Source {
                path: "src/a.rs",
                bytes: b"use super::a;",
            },
        ]);
        assert_eq!((ext.files, ext.edges, ext.unresolved), (2, 1, 2));
        let dir = std::env::temp_dir().join(format!("om-bench-ext-{}", std::process::id()));
        write_extraction(&dir, &ext).expect("written");
        let read = |name: &str| fs::read_to_string(dir.join(name)).expect("read");
        assert_eq!(read("code.edges"), "om-edges 1\nnodes 2\n0 1\n");
        assert_eq!(read("code.nodes"), "src/a.rs\nsrc/lib.rs\n");
        assert_eq!(read("counts.txt"), "files 2\nedges 1\nunresolved 2\n");
        git(&dir, &["init", "-q"]).expect("git init");
        let said = extract_checkout(&dir.join(".git"), "HEAD");
        fs::remove_dir_all(&dir).expect("removed");
        assert!(
            matches!(said, Err(CheckoutFail::NotGitCheckout)),
            "{said:?}"
        );
    }
}
