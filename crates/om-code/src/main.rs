//! `om-code`: the command that reaches the Rust unit facts (packet CODE-1).
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19; no
//! source carried.
//!
//! ```text
//! om-code unit <file> [--commit C]
//! om-code index <root> --list <paths file> --out <dir> [--commit C]
//! ```
//!
//! `unit` parses one file and prints a plain-text summary: its file key
//! (path as given, the declared commit, the bytes), its facts digest, its
//! status (a refusal with its line and reason) and the counts.
//!
//! `index` reads a file of repository-relative paths, one per line (the
//! output of `git ls-files`), refuses a path that breaks the workspace path
//! rule or appears twice, parses every path ending in `.rs` under `root`,
//! writes each one's encoded facts to `<dir>/<path>.facts`, prints every
//! refusal and the totals, and the index digest: SHA-256 of
//! `"om-code-index-v1" 0x00` and the facts digests of the `.rs` paths in
//! the byte order of their paths. Other paths are counted and skipped.
//!
//! The commit goes into each file key as declared (empty when not given);
//! nothing checks it against the files, as with a plan's workspace commit.
//! Output is plain text with no timings, so two runs over the same bytes
//! print the same lines. Exit status: 0 when every file was read (refusals
//! included), 1 on an I/O error or an error of this crate, 2 on a usage
//! error.

use om_code::{facts_digest, render::sha256, rust_unit};
use om_harness::agent::workspace::{check_path, file_key};
use om_ir::code_graph::{ParseStatus, Place, SymbolKind, UnitFacts};
use std::collections::BTreeSet;
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: om-code unit <file> [--commit C]\n       om-code index <root> --list <paths file> --out <dir> [--commit C]";
const INDEX_DOMAIN: &[u8] = b"om-code-index-v1";

const KINDS: [SymbolKind; 12] = [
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

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Fail::Usage(m)) => {
            eprintln!("om-code: {m}\n{USAGE}");
            ExitCode::from(2)
        }
        Err(Fail::Error(m)) => {
            eprintln!("om-code: {m}");
            ExitCode::from(1)
        }
    }
}

enum Fail {
    Usage(String),
    Error(String),
}

struct Opts {
    positional: Vec<String>,
    commit: String,
    list: Option<String>,
    out: Option<String>,
}

fn options(args: &[String]) -> Result<Opts, Fail> {
    let mut o = Opts {
        positional: Vec::new(),
        commit: String::new(),
        list: None,
        out: None,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| {
            it.next()
                .cloned()
                .ok_or_else(|| Fail::Usage(format!("{name} needs a value")))
        };
        match a.as_str() {
            "--commit" => o.commit = value("--commit")?,
            "--list" => o.list = Some(value("--list")?),
            "--out" => o.out = Some(value("--out")?),
            s if s.starts_with("--") => return Err(Fail::Usage(format!("unknown option {s}"))),
            s => o.positional.push(s.to_string()),
        }
    }
    Ok(o)
}

fn run(args: &[String]) -> Result<(), Fail> {
    let (cmd, rest) = args
        .split_first()
        .ok_or_else(|| Fail::Usage("no command".to_string()))?;
    let o = options(rest)?;
    match cmd.as_str() {
        "unit" => {
            let [file] = o.positional.as_slice() else {
                return Err(Fail::Usage("unit takes one file".to_string()));
            };
            if o.list.is_some() || o.out.is_some() {
                return Err(Fail::Usage("unit takes no --list or --out".to_string()));
            }
            unit(file, &o.commit)
        }
        "index" => {
            let [root] = o.positional.as_slice() else {
                return Err(Fail::Usage("index takes one root".to_string()));
            };
            let list = o
                .list
                .as_deref()
                .ok_or_else(|| Fail::Usage("index needs --list".to_string()))?;
            let out = o
                .out
                .as_deref()
                .ok_or_else(|| Fail::Usage("index needs --out".to_string()))?;
            index(root, list, out, &o.commit)
        }
        other => Err(Fail::Usage(format!("unknown command {other}"))),
    }
}

fn hex(d: &om_ir::harness::Digest32) -> String {
    d.to_string()
}

fn facts_of(
    path: &str,
    commit: &str,
    bytes: &[u8],
) -> Result<(UnitFacts, om_ir::harness::Digest32), Fail> {
    let key = file_key(path.as_bytes(), commit.as_bytes(), bytes);
    let facts = rust_unit(path, key, bytes).map_err(|e| Fail::Error(e.to_string()))?;
    let digest = facts_digest(&facts).map_err(|e| Fail::Error(format!("{path}: {e}")))?;
    Ok((facts, digest))
}

fn unit(file: &str, commit: &str) -> Result<(), Fail> {
    let bytes = std::fs::read(file).map_err(|e| Fail::Error(format!("cannot read {file}: {e}")))?;
    let (facts, digest) = facts_of(file, commit, &bytes)?;
    println!("file: {file}");
    if commit.is_empty() {
        println!("commit: (none declared)");
    } else {
        println!("commit: {commit}");
    }
    println!("file_key: {}", hex(&facts.file_key));
    println!("facts_digest: {}", hex(&digest));
    println!("bytes: {}", facts.byte_len);
    match &facts.status {
        ParseStatus::Parsed => println!("status: parsed"),
        ParseStatus::Refused { line, reason } => {
            println!(
                "status: refused at line {line}: {}",
                String::from_utf8_lossy(reason)
            );
        }
    }
    let kinds: Vec<String> = KINDS
        .iter()
        .map(|k| (k, facts.symbols.iter().filter(|s| s.kind == *k).count()))
        .filter(|(_, n)| *n > 0)
        .map(|(k, n)| format!("{} {n}", k.name()))
        .collect();
    println!("symbols: {} ({})", facts.symbols.len(), kinds.join(", "));
    let places = [
        Place::Import {
            alias: None,
            glob: false,
        },
        Place::Type,
        Place::Expr,
        Place::Pattern,
        Place::ImplTrait,
        Place::ImplSelf,
        Place::MethodCallName,
    ];
    let by_place: Vec<String> = places
        .iter()
        .map(|p| {
            let n = facts
                .references
                .iter()
                .filter(|r| std::mem::discriminant(&r.place) == std::mem::discriminant(p))
                .count();
            (p.name(), n)
        })
        .filter(|(_, n)| *n > 0)
        .map(|(name, n)| format!("{name} {n}"))
        .collect();
    println!(
        "references: {} ({})",
        facts.references.len(),
        by_place.join(", ")
    );
    let open = facts.matches.iter().filter(|m| !m.catch_all).count();
    println!(
        "matches: {} ({} with no catch-all arm)",
        facts.matches.len(),
        open
    );
    let claimed: usize = facts.holes.iter().map(|h| h.claimed.len()).sum();
    println!(
        "holes: {} ({claimed} claimed references)",
        facts.holes.len()
    );
    println!("expression macros parsed: {}", facts.expr_macros);
    Ok(())
}

fn index(root: &str, list: &str, out: &str, commit: &str) -> Result<(), Fail> {
    let text = std::fs::read_to_string(list)
        .map_err(|e| Fail::Error(format!("cannot read {list}: {e}")))?;
    let mut paths = BTreeSet::new();
    for (n, line) in text.lines().enumerate() {
        if line.is_empty() {
            return Err(Fail::Error(format!("{list}:{}: an empty line", n + 1)));
        }
        if let Err(fault) = check_path(line.as_bytes()) {
            return Err(Fail::Error(format!(
                "{list}:{}: the path {line:?} breaks the workspace path rule ({fault:?})",
                n + 1
            )));
        }
        if !paths.insert(line.to_string()) {
            return Err(Fail::Error(format!(
                "{list}:{}: the path {line} appears twice",
                n + 1
            )));
        }
    }
    let mut totals = Totals::default();
    let mut index_pre = Vec::from(INDEX_DOMAIN);
    index_pre.push(0);
    for path in &paths {
        if !path.ends_with(".rs") {
            totals.skipped += 1;
            continue;
        }
        let file = Path::new(root).join(path);
        let bytes = std::fs::read(&file)
            .map_err(|e| Fail::Error(format!("cannot read {}: {e}", file.display())))?;
        let (facts, digest) = facts_of(path, commit, &bytes)?;
        let encoded = facts
            .encode()
            .map_err(|e| Fail::Error(format!("{path}: {e}")))?;
        let target = Path::new(out).join(format!("{path}.facts"));
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| Fail::Error(format!("cannot create {}: {e}", parent.display())))?;
        }
        std::fs::write(&target, &encoded)
            .map_err(|e| Fail::Error(format!("cannot write {}: {e}", target.display())))?;
        index_pre.extend_from_slice(&digest.0);
        totals.add(path, &facts);
    }
    for r in &totals.refusals {
        println!("{r}");
    }
    println!(
        "files: {} rust, {} parsed, {} refused, {} other paths skipped",
        totals.rust,
        totals.rust - totals.refusals.len(),
        totals.refusals.len(),
        totals.skipped
    );
    println!("bytes: {}", totals.bytes);
    println!("symbols: {}", totals.symbols);
    println!("references: {}", totals.references);
    println!(
        "matches: {} ({} with no catch-all arm)",
        totals.matches, totals.open_matches
    );
    println!(
        "holes: {} ({} claimed references)",
        totals.holes, totals.claimed
    );
    println!("expression macros parsed: {}", totals.expr_macros);
    println!("index_digest: {}", hex(&sha256(&index_pre)));
    Ok(())
}

#[derive(Default)]
struct Totals {
    rust: usize,
    skipped: usize,
    bytes: u64,
    symbols: usize,
    references: usize,
    matches: usize,
    open_matches: usize,
    holes: usize,
    claimed: usize,
    expr_macros: u64,
    refusals: Vec<String>,
}

impl Totals {
    fn add(&mut self, path: &str, f: &UnitFacts) {
        self.rust += 1;
        self.bytes += f.byte_len;
        if let ParseStatus::Refused { line, reason } = &f.status {
            self.refusals.push(format!(
                "refused {path}:{line}: {}",
                String::from_utf8_lossy(reason)
            ));
        }
        self.symbols += f.symbols.len();
        self.references += f.references.len();
        self.matches += f.matches.len();
        self.open_matches += f.matches.iter().filter(|m| !m.catch_all).count();
        self.holes += f.holes.len();
        self.claimed += f.holes.iter().map(|h| h.claimed.len()).sum::<usize>();
        self.expr_macros += u64::from(f.expr_macros);
    }
}
