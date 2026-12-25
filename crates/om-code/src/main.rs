//! `om-code`: the command that reaches the unit facts and the linked graph
//! (packets CODE-1 to CODE-3).
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19; no
//! source carried.
//!
//! ```text
//! om-code unit <file> [--commit C]
//! om-code index <root> --list <paths file> --out <dir> [--commit C] [--rust-only]
//! om-code link <root> --list <paths file> --out <graph file> [--commit C] [--rust-only]
//! om-code seams <graph file> (--enum NAME | --symbol NAME)...
//! om-code edges <graph file>
//! om-code contract issue <root> --list <paths file> --packet P (--touch PATH#SYMBOL)...
//!                  [--context REF]... [--may-leave N] [--commit C] --out <contract file>
//! om-code contract check <base root> <sent root> --list <paths file> --sent-list <paths file>
//!                  --contract <file> --digest <hex> --handback <file> [--commit C]
//! om-code contract bound <root> <bound file>...
//! ```
//!
//! # The C family (packet CODE-3)
//!
//! A path ending in `.c .h .cc .cpp .hpp .cxx .hh .mm .metal` is a
//! C-family file. A build with the cargo feature `c-family` reads them
//! (`unit`, `index` and `link` alike; `.mm` and `.metal` are kept at the
//! file floor). A build without it has no parser for them and says so:
//! `unit` on such a file, and `index` or `link` over a list that holds one,
//! exit 1 naming the feature. `--rust-only` is the explicit way to leave
//! them out of `index` and `link`; the count of paths left out is printed.
//! `link` prints, besides the graph's counts, every Rust `extern "C"` name
//! by standing, and each one by name with its standing and its site.
//!
//! `unit` parses one file and prints a plain-text summary: its file key
//! (path as given, the declared commit, the bytes), its facts digest, its
//! status (a refusal with its line and reason) and the counts.
//!
//! `index` reads a file of repository-relative paths, one per line (the
//! output of `git ls-files`), refuses a path that breaks the workspace path
//! rule or appears twice, parses every path ending in `.rs` under `root`
//! (and, with the cargo feature `c-family`, every C-family path, which is
//! treated like an `.rs` path below),
//! writes each one's encoded facts to `<dir>/<path>.facts`, prints every
//! refusal and the totals, and the index digest: SHA-256 of
//! `"om-code-index-v1" 0x00` and the facts digests of the `.rs` paths in
//! the byte order of their paths. Other paths are counted and skipped.
//!
//! `link` (packet CODE-2) reads the same list, the workspace's manifests
//! (`Cargo.toml` at the root and in each member, by the strict reader of
//! [`om_code::manifest`]) and every `.rs` file (and C-family file, with
//! `c-family`), links them
//! ([`om_code::link`]), writes the graph's canonical encoding to the out
//! file, and prints the graph digest and its counts: units by standing,
//! crates, symbols, links by kind and standing, the share of path
//! references by standing (hypothesis H-PARSE-4) and every hole that is
//! neither a macro call nor an unplaced file; unplaced files are listed as
//! `unplaced <path>`. A `.rs` file outside every member is listed, not linked.
//!
//! `seams` reads a graph and prints, one line per site, the seams of an
//! enum that gained a variant (`--enum`) or of a changed symbol
//! (`--symbol`), named `<crate root>::<qualified path>` (for example
//! `om-harness::ir::harness_loop::EntryKind`): `hard`, `soft`, `use`, `abi`
//! and `file` lines as [`om_code::seams`] defines them, then the counts.
//!
//! `edges` (packet WHY-1) reads a graph and prints its proven links between
//! files, one line for each pair and kind: `FROM TO KIND COUNT`, tab
//! separated, where FROM holds the site and TO defines what it names. Links
//! inside one file, and module, containment and same-symbol links, are left
//! out: they say where a thing is, not who depends on it.
//!
//! The commit goes into each file key as declared (empty when not given);
//! nothing checks it against the files, as with a plan's workspace commit.
//! Output is plain text with no timings, so two runs over the same bytes
//! print the same lines. Exit status: 0 when every file was read (refusals
//! included), 1 on an I/O error or an error of this crate, 2 on a usage
//! error.

use om_code::code_graph::{
    AbiRole, FloorReason, HoleKind as UnitHoleKind, IncludeForm, Language, ParseStatus, Place,
    SymbolKind, UnitFacts,
};
use om_code::code_link::{CodeGraph, HoleKind, LinkKind, Reason, Standing, UnitStanding};
use om_code::link::{
    graph_digest, line_starts, link, AbiOutside, AbiSite, AbiStanding, AbiWhy, LinkUnit, Linked,
};
use om_code::manifest::read_workspace;
use om_code::seams::{enum_seams, refuse_c_family_enum, symbol_seams, Seam, SeamClass};
use om_code::{
    c_family_enabled, classify, facts_digest, render::sha256, FileClass, C_FAMILY_FEATURE,
};
use om_harness::agent::workspace::{check_path, file_key};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::ExitCode;

mod contract_command;

const USAGE: &str = "usage: om-code unit <file> [--commit C]\n       om-code index <root> --list <paths file> --out <dir> [--commit C] [--rust-only]\n       om-code link <root> --list <paths file> --out <graph file> [--commit C] [--rust-only]\n       om-code seams <graph file> (--enum NAME | --symbol NAME)...\n       om-code edges <graph file>\n       om-code contract issue <root> --list <paths file> --packet P (--touch PATH#SYMBOL)... [--context REF]... [--may-leave N] [--commit C] --out <contract file>\n       om-code contract check <base root> <sent root> --list <paths file> --sent-list <paths file> --contract <file> --digest <hex> --handback <file> [--commit C]\n       om-code contract bound <root> <bound file>...";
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
    rust_only: bool,
}

fn options(args: &[String]) -> Result<Opts, Fail> {
    let mut o = Opts {
        positional: Vec::new(),
        commit: String::new(),
        list: None,
        out: None,
        enums: Vec::new(),
        symbols: Vec::new(),
        rust_only: false,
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
            "--rust-only" => o.rust_only = true,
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
    if cmd == "contract" {
        return contract_command::run(rest);
    }
    let o = options(rest)?;
    match cmd.as_str() {
        "unit" => {
            let [file] = o.positional.as_slice() else {
                return Err(Fail::Usage("unit takes one file".to_string()));
            };
            if o.list.is_some() || o.out.is_some() || o.rust_only {
                return Err(Fail::Usage(
                    "unit takes no --list, --out or --rust-only".to_string(),
                ));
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
            index(root, list, out, &o.commit, o.rust_only)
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
            link_cmd(root, list, out, &o.commit, o.rust_only)
        }
        "seams" => {
            let [graph] = o.positional.as_slice() else {
                return Err(Fail::Usage("seams takes one graph file".to_string()));
            };
            if o.rust_only {
                return Err(Fail::Usage("seams takes no --rust-only".to_string()));
            }
            if o.enums.is_empty() && o.symbols.is_empty() {
                return Err(Fail::Usage("seams needs --enum or --symbol".to_string()));
            }
            seams_cmd(graph, &o.enums, &o.symbols)
        }
        "edges" => {
            let [graph] = o.positional.as_slice() else {
                return Err(Fail::Usage("edges takes one graph file".to_string()));
            };
            edges_cmd(graph)
        }
        other => Err(Fail::Usage(format!("unknown command {other}"))),
    }
}

fn hex(d: &om_ir::digest::Digest32) -> String {
    d.to_string()
}

fn facts_of(
    path: &str,
    commit: &str,
    bytes: &[u8],
) -> Result<(UnitFacts, om_ir::digest::Digest32), Fail> {
    let key = file_key(path.as_bytes(), commit.as_bytes(), bytes);
    let facts = om_code::unit(path, key, bytes).map_err(|e| Fail::Error(e.to_string()))?;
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
    println!("language: {}", facts.language.name());
    println!("bytes: {}", facts.byte_len);
    match &facts.status {
        ParseStatus::Parsed => match facts.file_floor().map(|h| &h.kind) {
            Some(UnitHoleKind::FileFloor {
                reason,
                at,
                errors,
                missing,
            }) => println!(
                "status: file level: {} (first at byte {}, line {}; {errors} error and {missing} missing nodes); no symbols, the identifiers written are claimed",
                reason.text(),
                at.start,
                om_code::line_of(&bytes, at.start as usize)
            ),
            _ => println!("status: parsed"),
        },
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
        Place::Include {
            form: IncludeForm::Quote,
        },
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
    let guard: Vec<String> = facts
        .holes
        .iter()
        .filter(|h| h.kind == UnitHoleKind::LinkageGuard)
        .map(|h| {
            format!(
                "{}-{}",
                om_code::line_of(&bytes, h.span.start as usize),
                om_code::line_of(&bytes, (h.span.end as usize).saturating_sub(1))
            )
        })
        .collect();
    if !guard.is_empty() {
        println!(
            "linkage guard: recognised, lines {} handed to the parser as spaces; the declarations between them have C linkage",
            guard.join(" and ")
        );
    }
    let roles: Vec<String> = ABI_ROLES
        .iter()
        .map(|r| (r, facts.abi.iter().filter(|a| a.role == *r).count()))
        .filter(|(_, n)| *n > 0)
        .map(|(r, n)| format!("{} {n}", r.name()))
        .collect();
    println!("abi names: {} ({})", facts.abi.len(), roles.join(", "));
    Ok(())
}

const ABI_ROLES: [AbiRole; 5] = [
    AbiRole::RustImport,
    AbiRole::RustExport,
    AbiRole::RustUnreadable,
    AbiRole::CLinkage,
    AbiRole::CUnmarked,
];

/// The paths of a list this run reads, and how many C-family paths it
/// leaves out. A list with a C-family path is an error in a build without
/// the feature, unless `--rust-only` says to leave them out.
fn code_paths(paths: &BTreeSet<String>, rust_only: bool) -> Result<(Vec<&String>, usize), Fail> {
    let mut read = Vec::new();
    let mut c_left_out = 0usize;
    let mut first_c: Option<&String> = None;
    for p in paths {
        match classify(p) {
            Some(FileClass::Rust) => read.push(p),
            Some(FileClass::CFamily | FileClass::CFamilyUncovered) => {
                if rust_only {
                    c_left_out += 1;
                } else if c_family_enabled() {
                    read.push(p);
                } else {
                    c_left_out += 1;
                    first_c.get_or_insert(p);
                }
            }
            None => {}
        }
    }
    if let Some(first) = first_c {
        return Err(Fail::Error(format!(
            "the list holds {c_left_out} C-family paths (the first is {first}) and this build has no parser for them: build om-code with the cargo feature `{C_FAMILY_FEATURE}`, or pass --rust-only to leave them out"
        )));
    }
    Ok((read, c_left_out))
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

fn index(root: &str, list: &str, out: &str, commit: &str, rust_only: bool) -> Result<(), Fail> {
    let paths = read_list(list)?;
    let (read, c_left_out) = code_paths(&paths, rust_only)?;
    let mut totals = Totals {
        skipped: paths.len() - read.len() - c_left_out,
        ..Totals::default()
    };
    let mut index_pre = Vec::from(INDEX_DOMAIN);
    index_pre.push(0);
    for path in read {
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
        totals.rust - totals.rust_refused,
        totals.rust_refused,
        totals.skipped
    );
    totals.print_c_family(c_left_out);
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
    println!("abi names: {}", totals.abi);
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
    abi: usize,
    rust_refused: usize,
    refusals: Vec<String>,
    /// C-family files by extension: (parsed to symbols, at file level,
    /// refused).
    c_ext: BTreeMap<String, (usize, usize, usize)>,
    c_floor: BTreeMap<u8, usize>,
}

impl Totals {
    fn print_c_family(&self, left_out: usize) {
        let sum =
            |f: fn(&(usize, usize, usize)) -> usize| self.c_ext.values().map(f).sum::<usize>();
        let (clean, floored, refused) = (sum(|t| t.0), sum(|t| t.1), sum(|t| t.2));
        println!(
            "c family: {} files, {clean} parsed to symbols, {floored} at file level, {refused} refused; {left_out} paths left out (--rust-only)",
            clean + floored + refused
        );
        for (ext, (c, f, r)) in &self.c_ext {
            println!("  .{ext}: {c} parsed to symbols, {f} at file level, {r} refused");
        }
        for reason in FloorReason::all() {
            if let Some(n) = self.c_floor.get(&reason.tag()) {
                println!("  file level, {}: {n}", reason.text());
            }
        }
    }

    fn add(&mut self, path: &str, f: &UnitFacts) {
        if f.language == Language::CFamily {
            let ext = path.rsplit('.').next().unwrap_or("").to_string();
            let slot = self.c_ext.entry(ext).or_default();
            match (&f.status, f.file_floor().map(|h| &h.kind)) {
                (ParseStatus::Refused { .. }, _) => slot.2 += 1,
                (_, Some(UnitHoleKind::FileFloor { reason, at, .. })) => {
                    slot.1 += 1;
                    *self.c_floor.entry(reason.tag()).or_default() += 1;
                    println!(
                        "file level {path}: {} (first at byte {})",
                        reason.text(),
                        at.start
                    );
                }
                _ => slot.0 += 1,
            }
        } else {
            self.rust += 1;
        }
        self.abi += f.abi.len();
        self.bytes += f.byte_len;
        if let ParseStatus::Refused { line, reason } = &f.status {
            if f.language == Language::Rust {
                self.rust_refused += 1;
            }
            self.refusals.push(format!(
                "refused {path}:{line}: {}",
                String::from_utf8_lossy(reason)
            ));
        }
        if f.language == Language::CFamily && matches!(f.status, ParseStatus::Refused { .. }) {
            return;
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

fn link_cmd(root: &str, list: &str, out: &str, commit: &str, rust_only: bool) -> Result<(), Fail> {
    let paths = read_list(list)?;
    let (read, c_left_out) = code_paths(&paths, rust_only)?;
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
    for p in read {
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
    let linked = link(&ws, units, c_left_out).map_err(|e| Fail::Error(e.to_string()))?;
    let g = &linked.graph;
    let bytes = g
        .encode()
        .map_err(|e| Fail::Error(format!("the graph does not encode: {e}")))?;
    std::fs::write(out, &bytes).map_err(|e| Fail::Error(format!("cannot write {out}: {e}")))?;
    let digest = graph_digest(g).map_err(|e| Fail::Error(e.to_string()))?;
    if c_left_out > 0 {
        println!("c family: {c_left_out} paths left out (--rust-only)");
    }
    print_graph(g, &linked, bytes.len(), &digest.to_string());
    Ok(())
}

/// The ABI lines of `link`: every Rust `extern "C"` name by standing, in
/// the graph (one for each item) and outside it, and each name with its
/// standing and where it is written.
fn print_abi(sites: &[AbiSite], outside: &[AbiOutside]) {
    let tally = |standings: &[&AbiStanding]| {
        let n = |c: &str| standings.iter().filter(|s| s.class() == c).count();
        format!(
            "{} proven, {} ambiguous, {} unproven, {} unresolved",
            n("proven"),
            n("ambiguous"),
            n("unproven"),
            n("unresolved")
        )
    };
    let inside: Vec<&AbiStanding> = sites.iter().map(|a| &a.standing).collect();
    let out: Vec<&AbiStanding> = outside.iter().map(|a| &a.standing).collect();
    println!(
        "abi names in the graph: {} sites; {}",
        sites.len(),
        tally(&inside)
    );
    println!(
        "abi names outside the graph: {} ({} in files outside every workspace member, {} in unplaced files); {}",
        outside.len(),
        outside.iter().filter(|a| !a.unplaced).count(),
        outside.iter().filter(|a| a.unplaced).count(),
        tally(&out)
    );
    for why in [AbiWhy::ConflictingDeclarations, AbiWhy::SeveralDefinitions] {
        let is = |s: &&AbiStanding| matches!(s, AbiStanding::Ambiguous(_, w) if *w == why);
        let (a, b) = (
            inside.iter().filter(|s| is(s)).count(),
            out.iter().filter(|s| is(s)).count(),
        );
        if a + b > 0 {
            println!(
                "  abi ambiguous, {}: {a} in the graph, {b} outside",
                why.text()
            );
        }
    }
    for r in Reason::all() {
        let is = |s: &&AbiStanding| **s == AbiStanding::Unresolved(r);
        let (a, b) = (
            inside.iter().filter(|s| is(s)).count(),
            out.iter().filter(|s| is(s)).count(),
        );
        if a + b > 0 {
            println!(
                "  abi unresolved {}: {a} in the graph, {b} outside",
                r.name()
            );
        }
    }
    for a in sites {
        println!(
            "abi {} {} {}:{}",
            a.standing.text(),
            String::from_utf8_lossy(&a.name),
            a.path,
            a.line
        );
    }
    for a in outside {
        println!(
            "abi outside {} {} {}:{}",
            a.standing.text(),
            String::from_utf8_lossy(&a.name),
            a.path,
            a.line
        );
    }
}

fn print_outside_dirs(outside: &[String]) {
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
}

fn print_units(g: &CodeGraph, linked: &Linked) {
    let outside = &linked.outside;
    let by = |s: UnitStanding| g.units.iter().filter(|u| u.standing == s).count();
    let c_units = g
        .units
        .iter()
        .filter(|u| u.language == Language::CFamily)
        .count();
    println!(
        "units: {} ({} rust in workspace members, {} c family); {} placed, {} unplaced, {} refused, {} floored; {} rust outside",
        g.units.len(),
        g.units.len() - c_units,
        c_units,
        by(UnitStanding::Placed),
        by(UnitStanding::Unplaced),
        by(UnitStanding::Refused),
        by(UnitStanding::Floored),
        outside.len()
    );
    for u in g
        .units
        .iter()
        .filter(|u| u.standing == UnitStanding::Unplaced)
    {
        println!("unplaced {}", String::from_utf8_lossy(&u.path));
    }
}

fn print_crates_and_symbols(g: &CodeGraph) {
    println!("crates: {}", g.crates.len());
    println!("symbols: {}", g.symbols.len());
}

fn print_links(g: &CodeGraph) {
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
            "links {}: {} proven, {} ambiguous, {} unproven, {} external, {} unresolved, {} by name",
            k.name(),
            p,
            count("ambiguous"),
            count("unproven"),
            count("external"),
            count("unresolved"),
            count("by_name")
        );
    }
}

fn print_path_references(g: &CodeGraph) {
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
    let key = |s: &om_code::code_link::Site| (s.unit, s.span.start, s.span.end);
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
}

fn print_holes(g: &CodeGraph) {
    for k in [
        HoleKind::RefusedFile,
        HoleKind::MacroCall,
        HoleKind::ModuleFile,
        HoleKind::PathAttribute,
        HoleKind::UnplacedFile,
        HoleKind::FlooredFile,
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
}

fn print_graph(g: &CodeGraph, linked: &Linked, encoded: usize, digest: &str) {
    let outside = &linked.outside;
    print_outside_dirs(outside);
    print_units(g, linked);
    print_crates_and_symbols(g);
    print_links(g);
    print_path_references(g);
    print_abi(&linked.abi_sites, &linked.abi_outside);
    print_holes(g);
    println!("graph bytes: {encoded}");
    println!("graph_digest: {digest}");
}

/// The proven links between files, by pair and kind.
fn edges_cmd(graph: &str) -> Result<(), Fail> {
    let bytes =
        std::fs::read(graph).map_err(|e| Fail::Error(format!("cannot read {graph}: {e}")))?;
    let g = CodeGraph::decode(&bytes).map_err(|e| Fail::Error(format!("{graph}: {e}")))?;
    let mut counts: BTreeMap<(u32, u32, &'static str), u64> = BTreeMap::new();
    for l in &g.proven {
        if matches!(
            l.kind,
            LinkKind::Defines | LinkKind::Contains | LinkKind::SameSymbol
        ) {
            continue;
        }
        let to = g.symbols[l.to as usize].unit;
        if to != l.site.unit {
            *counts.entry((l.site.unit, to, l.kind.name())).or_default() += 1;
        }
    }
    let path = |u: u32| String::from_utf8_lossy(&g.units[u as usize].path);
    for ((from, to, kind), n) in &counts {
        println!("{}\t{}\t{kind}\t{n}", path(*from), path(*to));
    }
    Ok(())
}

fn seams_cmd(graph: &str, enums: &[String], symbols: &[String]) -> Result<(), Fail> {
    let bytes =
        std::fs::read(graph).map_err(|e| Fail::Error(format!("cannot read {graph}: {e}")))?;
    let g = CodeGraph::decode(&bytes).map_err(|e| Fail::Error(format!("{graph}: {e}")))?;
    let mut all: Vec<(String, Vec<Seam>)> = Vec::new();
    for name in enums {
        let found =
            om_code::seams::find_symbols(&g, name, Some(om_code::code_graph::SymbolKind::Enum));
        if found.is_empty() {
            return Err(Fail::Error(format!("no enum named {name} in the graph")));
        }
        refuse_c_family_enum(&g, &found).map_err(|e| Fail::Error(format!("{name}: {e}")))?;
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
            "seams: {} hard, {} soft, {} use, {} abi, {} file",
            n(SeamClass::Hard),
            n(SeamClass::Soft),
            n(SeamClass::Use),
            n(SeamClass::Abi),
            n(SeamClass::File)
        );
    }
    Ok(())
}
