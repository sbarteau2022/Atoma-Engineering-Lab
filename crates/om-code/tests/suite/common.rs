//! Helpers shared by the suite: the workspace root, the tracked files, and
//! the facts of a source text.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19.

use om_harness::agent::workspace::file_key;
use om_harness::ir::code_graph::{ParseStatus, UnitFacts};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("the workspace root exists")
}

/// The tracked `.rs` files of the repository, by `git ls-files`, or `None`
/// with a loud message when git cannot be run here.
pub fn tracked_rs(test: &str) -> Option<Vec<String>> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(root())
        .args(["ls-files", "*.rs"])
        .output();
    match out {
        Ok(o) if o.status.success() => {
            let text = String::from_utf8(o.stdout).expect("git prints UTF-8 paths here");
            Some(text.lines().map(str::to_string).collect())
        }
        Ok(o) => {
            eprintln!(
                "SKIPPED {test}: `git ls-files` failed here ({}); this test needs a git checkout",
                String::from_utf8_lossy(&o.stderr).trim()
            );
            None
        }
        Err(e) => {
            eprintln!("SKIPPED {test}: git cannot be run here ({e}); this test needs git");
            None
        }
    }
}

pub fn read(path: &str) -> Vec<u8> {
    std::fs::read(root().join(path)).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

/// The facts of `bytes` named as `path` at commit `test`, by the path's
/// extension (Rust, or the C family in a build with the feature).
pub fn facts_of(path: &str, bytes: &[u8]) -> UnitFacts {
    let key = file_key(path.as_bytes(), b"test", bytes);
    om_code::unit(path, key, bytes).unwrap_or_else(|e| panic!("{e}"))
}

/// The facts of a file of this repository, parsed once per test process:
/// several tests read the whole repository, and each parse of it costs
/// seconds. H-PARSE-2 parses every file a second time and compares.
pub fn repo_facts(path: &str, bytes: &[u8]) -> Arc<UnitFacts> {
    type Slot = Arc<OnceLock<(Vec<u8>, Arc<UnitFacts>)>>;
    static FACTS: Mutex<std::collections::BTreeMap<String, Slot>> =
        Mutex::new(std::collections::BTreeMap::new());
    let slot = FACTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(path.to_string())
        .or_default()
        .clone();
    let (read, facts) = slot.get_or_init(|| (bytes.to_vec(), Arc::new(facts_of(path, bytes))));
    assert!(read == bytes, "{path} changed while the tests ran");
    facts.clone()
}

/// The linked graph of this repository, its files in `git ls-files` order,
/// linked once per test process.
pub fn repo_graph(listed: &[String]) -> &'static om_harness::ir::code_link::CodeGraph {
    static GRAPH: OnceLock<om_harness::ir::code_link::CodeGraph> = OnceLock::new();
    GRAPH.get_or_init(|| link_repo(&root(), listed).graph)
}

/// Whether this run reads `path`: a Rust file always, a C-family file when
/// the feature is on.
pub fn is_read(path: &str) -> bool {
    match om_code::classify(path) {
        Some(om_code::FileClass::Rust) => true,
        Some(_) => om_code::c_family_enabled(),
        None => false,
    }
}

/// The facts of a source text that must parse.
pub fn parsed(src: &str) -> UnitFacts {
    let f = facts_of("t.rs", src.as_bytes());
    assert_eq!(f.status, ParseStatus::Parsed, "source must parse:\n{src}");
    f
}

/// The facts of a source text that must be refused; the line and reason.
pub fn refused(src: &[u8]) -> (u32, String) {
    let f = facts_of("t.rs", src);
    match f.status {
        ParseStatus::Refused { line, reason } => {
            (line, String::from_utf8(reason).expect("UTF-8 reason"))
        }
        ParseStatus::Parsed => panic!("source must be refused"),
    }
}

/// The text of a span of `src`.
pub fn slice(src: &str, s: om_harness::ir::code_graph::Span) -> &str {
    &src[s.start as usize..s.end as usize]
}

/// Links a workspace given as `(path, text)` pairs: the `Cargo.toml` files
/// are its manifests, every path is in the manifest list, and every code
/// file this build reads ([`is_read`]) is parsed. The order of `files` is the order the units are given.
pub fn link_files(files: &[(&str, &str)]) -> Result<om_code::link::Linked, String> {
    use om_code::link::{line_starts, link, LinkUnit};
    use std::collections::{BTreeMap, BTreeSet};
    let paths: BTreeSet<String> = files.iter().map(|(p, _)| p.to_string()).collect();
    let manifests: BTreeMap<String, String> = files
        .iter()
        .filter(|(p, _)| *p == "Cargo.toml" || p.ends_with("/Cargo.toml"))
        .map(|(p, t)| (p.to_string(), t.to_string()))
        .collect();
    let ws = om_code::manifest::read_workspace(&manifests, &paths).map_err(|e| e.to_string())?;
    let units = files
        .iter()
        .filter(|(p, _)| is_read(p))
        .map(|(p, t)| {
            let facts = facts_of(p, t.as_bytes());
            let digest = om_code::facts_digest(&facts).expect("facts encode");
            LinkUnit {
                path: p.to_string(),
                facts,
                facts_digest: digest,
                line_starts: line_starts(t.as_bytes()),
            }
        })
        .collect();
    let not_read = files
        .iter()
        .filter(|(p, _)| om_code::classify(p).is_some() && !is_read(p))
        .count();
    link(&ws, units, not_read).map_err(|e| e.to_string())
}

/// The symbol named `<root>::<qpath>` of kind `kind`: exactly one.
pub fn sym(
    g: &om_harness::ir::code_link::CodeGraph,
    name: &str,
    kind: om_harness::ir::code_graph::SymbolKind,
) -> u32 {
    let found = om_code::seams::find_symbols(g, name, Some(kind));
    assert_eq!(found.len(), 1, "one {kind:?} named {name}, found {found:?}");
    found[0]
}

/// The path of a graph unit.
pub fn unit_path(g: &om_harness::ir::code_link::CodeGraph, unit: u32) -> String {
    String::from_utf8_lossy(&g.units[unit as usize].path).into_owned()
}

/// The tracked and untracked (not ignored) files of the repository, or
/// `None` with a loud message when git cannot be run here.
pub fn listed_files(test: &str) -> Option<Vec<String>> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(root())
        .args(["ls-files", "--cached", "--others", "--exclude-standard"])
        .output();
    match out {
        Ok(o) if o.status.success() => {
            let text = String::from_utf8(o.stdout).expect("git prints UTF-8 paths here");
            Some(text.lines().map(str::to_string).collect())
        }
        Ok(o) => {
            eprintln!(
                "SKIPPED {test}: `git ls-files` failed here ({}); this test needs a git checkout",
                String::from_utf8_lossy(&o.stderr).trim()
            );
            None
        }
        Err(e) => {
            eprintln!("SKIPPED {test}: git cannot be run here ({e}); this test needs git");
            None
        }
    }
}

/// Links the repository at `root` from the listed files, in the order
/// given (the code files this build reads and the `Cargo.toml` files are
/// read; the rest are only listed).
pub fn link_repo(root: &std::path::Path, listed: &[String]) -> om_code::link::Linked {
    use om_code::link::{line_starts, link, LinkUnit};
    use std::collections::{BTreeMap, BTreeSet};
    let ours = root == self::root();
    let paths: BTreeSet<String> = listed.iter().cloned().collect();
    let mut manifests = BTreeMap::new();
    for p in listed
        .iter()
        .filter(|p| *p == "Cargo.toml" || p.ends_with("/Cargo.toml"))
    {
        let text =
            std::fs::read_to_string(root.join(p)).unwrap_or_else(|e| panic!("read {p}: {e}"));
        manifests.insert(p.clone(), text);
    }
    let ws =
        om_code::manifest::read_workspace(&manifests, &paths).unwrap_or_else(|e| panic!("{e}"));
    let units = listed
        .iter()
        .filter(|p| is_read(p))
        .map(|p| {
            let bytes = std::fs::read(root.join(p)).unwrap_or_else(|e| panic!("read {p}: {e}"));
            let facts = if ours {
                (*repo_facts(p, &bytes)).clone()
            } else {
                facts_of(p, &bytes)
            };
            let digest = om_code::facts_digest(&facts).expect("facts encode");
            LinkUnit {
                path: p.clone(),
                facts,
                facts_digest: digest,
                line_starts: line_starts(&bytes),
            }
        })
        .collect();
    let not_read = listed
        .iter()
        .filter(|p| om_code::classify(p).is_some() && !is_read(p))
        .count();
    link(&ws, units, not_read).unwrap_or_else(|e| panic!("{e}"))
}

/// The tracked C-family files of the repository (every extension of the
/// family, the two the grammar does not cover included), or `None` with a
/// loud message when git cannot be run here.
#[cfg(feature = "c-family")]
pub fn tracked_c_family(test: &str) -> Option<Vec<String>> {
    let all = listed_files(test)?;
    Some(
        all.into_iter()
            .filter(|p| {
                matches!(
                    om_code::classify(p),
                    Some(om_code::FileClass::CFamily | om_code::FileClass::CFamilyUncovered)
                )
            })
            .filter(|p| root().join(p).is_file())
            .collect(),
    )
}

/// `(kind name, in-file path)` of every symbol, in the unit's order.
#[cfg(feature = "c-family")]
pub fn symbols_of(f: &UnitFacts) -> Vec<(String, String)> {
    (0..f.symbols.len())
        .map(|i| {
            (
                f.symbols[i].kind.name().to_string(),
                String::from_utf8(f.in_file_path(i).expect("a path")).expect("UTF-8"),
            )
        })
        .collect()
}
