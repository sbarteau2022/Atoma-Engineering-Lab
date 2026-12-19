//! `om-code`: the command that reaches the Rust unit facts (packet CODE-1).
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19; no
//! source carried.
//!
//! ```text
//! om-code unit <file> [--commit C]
//! om-code index <root> --list <paths file> --out <dir> [--commit C]
//! om-code link <root> --list <paths file> --out <graph file> [--commit C]
//! om-code seams <graph file> (--enum NAME | --symbol NAME)...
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
//! `link` (packet CODE-2) reads the same list, the workspace's manifests
//! (`Cargo.toml` at the root and in each member, by the strict reader of
//! [`om_code::manifest`]) and every `.rs` file, links them
//! ([`om_code::link`]), writes the graph's canonical encoding to the out
//! file, and prints the graph digest and its counts: units by standing,
//! crates, symbols, links by kind and standing, the share of path
//! references by standing (hypothesis H-PARSE-4) and every hole that is not
//! a macro call. A `.rs` file outside every member is listed, not linked.
//!
//! `seams` reads a graph and prints, one line per site, the seams of an
//! enum that gained a variant (`--enum`) or of a changed symbol
//! (`--symbol`), named `<crate root>::<qualified path>` (for example
//! `om-ir::harness_loop::EntryKind`): `hard`, `soft`, `use` and `file`
//! lines as [`om_code::seams`] defines them, then the counts.
//!
//! The commit goes into each file key as declared (empty when not given);
//! nothing checks it against the files, as with a plan's workspace commit.
//! Output is plain text with no timings, so two runs over the same bytes
//! print the same lines. Exit status: 0 when every file was read (refusals
//! included), 1 on an I/O error or an error of this crate, 2 on a usage
//! error.

use om_code::link::{graph_digest, line_starts, link, LinkUnit};
use om_code::manifest::read_workspace;
use om_code::seams::{enum_seams, symbol_seams, Seam, SeamClass};
use om_code::{facts_digest, render::sha256, rust_unit};
use om_harness::agent::workspace::{check_path, file_key};
use om_ir::code_graph::{ParseStatus, Place, SymbolKind, UnitFacts};
use om_ir::code_link::{CodeGraph, HoleKind, LinkKind, Reason, Standing, UnitStanding};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: om-code unit <file> [--commit C]\n       om-code index <root> --list <paths file> --out <dir> [--commit C]\n       om-code link <root> --list <paths file> --out <graph file> [--commit C]\n       om-code seams <graph file> (--enum NAME | --symbol NAME)...";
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
    enums: Vec<String>,
    symbols: Vec<String>,
}

fn options(args: &[String]) -> Result<Opts, Fail> {
    let mut o = Opts {
        positional: Vec::new(),
        commit: String::new(),
        list: None,
        out: None,
        enums: Vec::new(),
        symbols: Vec::new(),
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
            "--enum" => o.enums.push(value("--enum")?),
            "--symbol" => o.symbols.push(value("--symbol")?),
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
        "link" => {
            let [root] = o.positional.as_slice() else {
                return Err(Fail::Usage("link takes one root".to_string()));
            };
            let list = o
                .list
                .as_deref()
                .ok_or_else(|| Fail::Usage("link needs --list".to_string()))?;
            let out = o
                .out
                .as_deref()
                .ok_or_else(|| Fail::Usage("link needs --out".to_string()))?;
            link_cmd(root, list, out, &o.commit)
        }
        "seams" => {
            let [graph] = o.positional.as_slice() else {
                return Err(Fail::Usage("seams takes one graph file".to_string()));
            };
            if o.enums.is_empty() && o.symbols.is_empty() {
                return Err(Fail::Usage("seams needs --enum or --symbol".to_string()));
            }
            seams_cmd(graph, &o.enums, &o.symbols)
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

fn read_list(list: &str) -> Result<BTreeSet<String>, Fail> {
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
    Ok(paths)
}

fn index(root: &str, list: &str, out: &str, commit: &str) -> Result<(), Fail> {
    let paths = read_list(list)?;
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

fn pct(n: usize, d: usize) -> String {
    if d == 0 {
        "0.00%".to_string()
    } else {
        format!("{:.2}%", n as f64 * 100.0 / d as f64)
    }
}

fn link_cmd(root: &str, list: &str, out: &str, commit: &str) -> Result<(), Fail> {
    let paths = read_list(list)?;
    let mut manifests = BTreeMap::new();
    for p in &paths {
        if p == "Cargo.toml" || p.ends_with("/Cargo.toml") {
            let file = Path::new(root).join(p);
            let text = std::fs::read_to_string(&file)
                .map_err(|e| Fail::Error(format!("cannot read {}: {e}", file.display())))?;
            manifests.insert(p.clone(), text);
        }
    }
    let ws = read_workspace(&manifests, &paths).map_err(|e| Fail::Error(e.to_string()))?;
    let mut units = Vec::new();
    for p in paths.iter().filter(|p| p.ends_with(".rs")) {
        let file = Path::new(root).join(p);
        let bytes = std::fs::read(&file)
            .map_err(|e| Fail::Error(format!("cannot read {}: {e}", file.display())))?;
        let (facts, digest) = facts_of(p, commit, &bytes)?;
        units.push(LinkUnit {
            path: p.clone(),
            facts,
            facts_digest: digest,
            line_starts: line_starts(&bytes),
        });
    }
    let linked = link(&ws, units).map_err(|e| Fail::Error(e.to_string()))?;
    let g = &linked.graph;
    let bytes = g
        .encode()
        .map_err(|e| Fail::Error(format!("the graph does not encode: {e}")))?;
    std::fs::write(out, &bytes).map_err(|e| Fail::Error(format!("cannot write {out}: {e}")))?;
    let digest = graph_digest(g).map_err(|e| Fail::Error(e.to_string()))?;
    print_graph(g, &linked.outside, bytes.len(), &digest.to_string());
    Ok(())
}

fn print_graph(g: &CodeGraph, outside: &[String], encoded: usize, digest: &str) {
    // Files outside every member, counted by their top two directories.
    let mut dirs: BTreeMap<String, usize> = BTreeMap::new();
    for p in outside {
        let top: Vec<&str> = p.split('/').take(2).collect();
        let dir = if top.len() == 2 && p.contains('/') && p.matches('/').count() >= 2 {
            top.join("/")
        } else {
            p.to_string()
        };
        *dirs.entry(dir).or_default() += 1;
    }
    for (d, n) in &dirs {
        println!("outside {d}: {n} Rust files in no workspace member, not linked");
    }
    let by = |s: UnitStanding| g.units.iter().filter(|u| u.standing == s).count();
    println!(
        "units: {} in workspace members ({} placed, {} unplaced, {} refused); {} outside",
        g.units.len(),
        by(UnitStanding::Placed),
        by(UnitStanding::Unplaced),
        by(UnitStanding::Refused),
        outside.len()
    );
    for u in g
        .units
        .iter()
        .filter(|u| u.standing == UnitStanding::Unplaced)
    {
        println!("unplaced {}", String::from_utf8_lossy(&u.path));
    }
    println!("crates: {}", g.crates.len());
    println!("symbols: {}", g.symbols.len());
    for k in LinkKind::all() {
        let p = g.proven.iter().filter(|l| l.kind == k).count();
        let c: Vec<&Standing> = g
            .claimed
            .iter()
            .filter(|l| l.kind == k)
            .map(|l| &l.standing)
            .collect();
        let count = |name: &str| c.iter().filter(|s| s.name() == name).count();
        println!(
            "links {}: {} proven, {} ambiguous, {} external, {} unresolved, {} by name",
            k.name(),
            p,
            count("ambiguous"),
            count("external"),
            count("unresolved"),
            count("by_name")
        );
    }
    // H-PARSE-4: the path references (every link that a written path makes,
    // method calls by name excluded).
    let path_kind = |k: LinkKind| {
        matches!(
            k,
            LinkKind::Imports | LinkKind::RefersTo | LinkKind::Calls | LinkKind::Implements
        )
    };
    // Counted by site (a reference, by its file and span), once: a file in
    // two crates links its references twice, and a `use` naming a type and
    // a function is two proven links. A site proven anywhere counts proven.
    let key = |s: &om_ir::code_link::Site| (s.unit, s.span.start, s.span.end);
    let proven_sites: BTreeSet<_> = g
        .proven
        .iter()
        .filter(|l| path_kind(l.kind))
        .map(|l| key(&l.site))
        .collect();
    let proven = proven_sites.len();
    let mut seen = BTreeSet::new();
    let claimed: Vec<&Standing> = g
        .claimed
        .iter()
        .filter(|l| path_kind(l.kind) && !matches!(l.standing, Standing::ByName { .. }))
        .filter(|l| !proven_sites.contains(&key(&l.site)) && seen.insert(key(&l.site)))
        .map(|l| &l.standing)
        .collect();
    let amb = claimed
        .iter()
        .filter(|s| matches!(s, Standing::Ambiguous { .. }))
        .count();
    let ext = claimed
        .iter()
        .filter(|s| matches!(s, Standing::External))
        .count();
    let unr = claimed
        .iter()
        .filter(|s| matches!(s, Standing::Unresolved { .. }))
        .count();
    let total = proven + amb + ext + unr;
    println!(
        "path references: {total}; proven {proven} ({}), ambiguous {amb} ({}), external {ext} ({}), unresolved {unr} ({}); proven or external {}",
        pct(proven, total),
        pct(amb, total),
        pct(ext, total),
        pct(unr, total),
        pct(proven + ext, total)
    );
    for r in Reason::all() {
        let n = claimed
            .iter()
            .filter(|s| matches!(s, Standing::Unresolved { reason } if *reason == r))
            .count();
        if n > 0 {
            println!("  unresolved {}: {n} ({})", r.name(), pct(n, total));
        }
    }
    let nsn = claimed
        .iter()
        .filter(|s| {
            matches!(
                s,
                Standing::Unresolved {
                    reason: Reason::NoSuchName
                }
            )
        })
        .count();
    let rest = total - nsn;
    println!(
        "path references less the single names found in no scope (locals and generic parameters, which the facts do not record): {rest}; proven or external {}",
        pct(proven + ext, rest)
    );
    let by_name = g
        .claimed
        .iter()
        .filter(|l| matches!(l.standing, Standing::ByName { .. }))
        .count();
    println!("method calls claimed by name: {by_name}");
    for k in [
        HoleKind::RefusedFile,
        HoleKind::MacroCall,
        HoleKind::ModuleFile,
        HoleKind::PathAttribute,
        HoleKind::UnplacedFile,
    ] {
        println!(
            "holes {}: {}",
            k.name(),
            g.holes.iter().filter(|h| h.kind == k).count()
        );
    }
    for h in g
        .holes
        .iter()
        .filter(|h| !matches!(h.kind, HoleKind::MacroCall | HoleKind::UnplacedFile))
    {
        println!(
            "hole {}:{}: {}: {}",
            String::from_utf8_lossy(&g.units[h.unit as usize].path),
            h.line,
            h.kind.name(),
            String::from_utf8_lossy(&h.detail)
        );
    }
    println!("graph bytes: {encoded}");
    println!("graph_digest: {digest}");
}

fn seams_cmd(graph: &str, enums: &[String], symbols: &[String]) -> Result<(), Fail> {
    let bytes =
        std::fs::read(graph).map_err(|e| Fail::Error(format!("cannot read {graph}: {e}")))?;
    let g = CodeGraph::decode(&bytes).map_err(|e| Fail::Error(format!("{graph}: {e}")))?;
    let mut all: Vec<(String, Vec<Seam>)> = Vec::new();
    for name in enums {
        let found =
            om_code::seams::find_symbols(&g, name, Some(om_ir::code_graph::SymbolKind::Enum));
        if found.is_empty() {
            return Err(Fail::Error(format!("no enum named {name} in the graph")));
        }
        all.push((
            format!("enum {name} gains a variant"),
            enum_seams(&g, &found),
        ));
    }
    for name in symbols {
        let found = om_code::seams::find_symbols(&g, name, None);
        if found.is_empty() {
            return Err(Fail::Error(format!("no symbol named {name} in the graph")));
        }
        all.push((format!("symbol {name} changes"), symbol_seams(&g, &found)));
    }
    for (title, seams) in &all {
        println!("{title}");
        for s in seams {
            let path = String::from_utf8_lossy(&g.units[s.unit as usize].path);
            if s.class == SeamClass::File {
                println!("file {path}: {}", s.why);
            } else {
                println!("{} {path}:{}: {}", s.class.name(), s.line, s.why);
            }
        }
        let n = |c: SeamClass| seams.iter().filter(|s| s.class == c).count();
        println!(
            "seams: {} hard, {} soft, {} use, {} file",
            n(SeamClass::Hard),
            n(SeamClass::Soft),
            n(SeamClass::Use),
            n(SeamClass::File)
        );
    }
    Ok(())
}
