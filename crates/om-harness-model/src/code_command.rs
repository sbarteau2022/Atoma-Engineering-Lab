//! The code graph of a workspace directory (packet CODE-4): how `om-loop`
//! builds the graph its code port answers from, and `om-loop code`.
//!
//! ```text
//! om-loop code digest --workspace DIR --workspace-commit HEX [--workspace-exclude PATH]...
//!                     [--workspace-exclude-name NAME]... [--workspace-no-default-excludes]
//! om-loop code seams  (the same options) PATH::NAME...
//! ```
//!
//! The graph is built by [`om_code::port::LinkedCode`] (index and link)
//! over the paths the workspace lists under the exclusions, the same list
//! a manifest of that workspace holds, with every byte read through the
//! workspace port. No directory is named in any output.
//!
//! `digest` prints the graph's digest, whether this build reads C-family
//! files, and the file counts. `seams` prints the seams of a change to the
//! surface of each named symbol, in audit order (soft, hard, file, abi,
//! use), and then what pinning that seam set costs in bytes beside pinning
//! the files it lies in (hypothesis H-PARSE-6): the changed definitions,
//! the enclosing symbol of every placed site (a site in no symbol counts
//! its own span), and the whole file of every FILE seam.
//!
//! Provenance: written in this repository (packet CODE-4, 2026-12-19). No
//! code from other repositories.

use crate::slice_command::{canonical_exclusions, commit_hex, exclusion_flag};
use crate::workspace::DirWorkspace;
use om_code::port::LinkedCode;
use om_harness::agent::code::{CodePort, CodeSeam, FileLevel, SeamClass};
use om_harness::agent::workspace::{WorkspacePort, READ_LIMIT};
use om_ir::harness_loop::{Exclusion, SymbolRule};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::ExitCode;

/// The code graph of `paths` (a workspace's listing or a manifest's paths),
/// read through `dir`. A path that is not UTF-8 is no file of the graph.
pub fn linked_code(
    dir: &mut DirWorkspace,
    paths: &[Vec<u8>],
    commit: &[u8],
) -> Result<LinkedCode, String> {
    let listed: BTreeSet<String> = paths
        .iter()
        .filter_map(|p| String::from_utf8(p.clone()).ok())
        .collect();
    LinkedCode::build(&listed, commit, &mut |p| {
        dir.read(p.as_bytes(), READ_LIMIT)
            .map_err(|fault| format!("{fault:?}"))
    })
    .map_err(|e| e.to_string())
}

/// The code graph of everything `dir` lists under `exclusions`.
pub fn linked_workspace(
    dir: &mut DirWorkspace,
    commit: &[u8],
    exclusions: &[Exclusion],
) -> Result<LinkedCode, String> {
    let paths = dir.list(exclusions).map_err(|e| {
        format!(
            "cannot list the workspace at {:?}: {:?}",
            String::from_utf8_lossy(&e.path),
            e.fault
        )
    })?;
    linked_code(dir, &paths, commit)
}

/// The lines a run record and `code digest` state about a graph.
pub fn graph_lines(code: &LinkedCode) -> String {
    let (files, floored) = code.file_counts();
    let mut text = format!(
        "code_graph: sha256={} files={files} file_level_only={floored}\n",
        code.graph_digest()
    );
    if code.c_family() {
        text.push_str("code_c_family: read (this build has the c-family feature)\n");
    } else {
        text.push_str(&format!(
            "code_c_family: not read (this build has no c-family feature): {} C-family files are at file level only\n",
            code.c_family_not_read()
        ));
    }
    text
}

fn usage(why: &str) -> ExitCode {
    eprintln!("om-loop code: {why}");
    eprintln!(
        "usage: om-loop code digest --workspace DIR --workspace-commit HEX [--workspace-exclude PATH...] \
         [--workspace-exclude-name NAME...] [--workspace-no-default-excludes]\n       \
         om-loop code seams (the same options) PATH::NAME..."
    );
    ExitCode::from(2)
}

/// What pinning a seam set costs: the bytes of the set and of the files
/// it lies in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SeamBytes {
    /// The changed definitions' bytes.
    pub definitions: u64,
    /// The whole set: definitions, enclosing symbols, FILE seams' files.
    pub set: u64,
    /// The set without the FILE seams' files.
    pub set_placed: u64,
    /// The bytes of every file that holds any of the set.
    pub files: u64,
    pub file_count: usize,
}

/// The cost of `changed` and its `seams` under `port` (the module docs).
/// Spans of one file are merged before they are counted, so no byte is
/// counted twice. With `sites_only` a placed seam counts its own span (the
/// `match` expression, the reference) and not its enclosing symbol.
pub fn seam_bytes(
    port: &dyn CodePort,
    changed: &[(Vec<u8>, Vec<u8>)],
    seams: &[CodeSeam],
    sites_only: bool,
) -> Result<SeamBytes, String> {
    let mut spans: BTreeMap<Vec<u8>, Vec<(u32, u32)>> = BTreeMap::new();
    let mut whole: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut out = SeamBytes::default();
    for (path, name) in changed {
        for f in port.symbol(path, name).map_err(|r| r.to_string())? {
            out.definitions += u64::from(f.end - f.start);
            spans
                .entry(path.clone())
                .or_default()
                .push((f.start, f.end));
        }
    }
    for s in seams {
        if s.class == SeamClass::File {
            whole.insert(s.path.clone());
            spans.entry(s.path.clone()).or_default();
            continue;
        }
        let enclosing = match &s.within {
            None => None,
            Some(_) if sites_only => None,
            Some(name) => port
                .symbol(&s.path, name)
                .map_err(|r| r.to_string())?
                .into_iter()
                .find(|f| f.start <= s.start && s.end <= f.end)
                .map(|f| (f.start, f.end)),
        };
        spans
            .entry(s.path.clone())
            .or_default()
            .push(enclosing.unwrap_or((s.start, s.end)));
    }
    for (path, list) in &mut spans {
        let len = port.file(path).map_err(|r| r.to_string())?.byte_len;
        out.files += len;
        out.file_count += 1;
        list.sort();
        let mut placed = 0u64;
        let mut at = 0u32;
        for (start, end) in list.iter() {
            let start = (*start).max(at);
            if *end > start {
                placed += u64::from(*end - start);
                at = *end;
            }
        }
        out.set_placed += placed;
        out.set += if whole.contains(path) { len } else { placed };
    }
    Ok(out)
}

fn permille(part: u64, of: u64) -> String {
    if of == 0 {
        return "n/a".to_string();
    }
    let p = part * 1000 / of;
    format!("{}.{}%", p / 10, p % 10)
}

/// The text `om-loop code seams` prints.
pub fn seams_report(port: &dyn CodePort, changed: &[(Vec<u8>, Vec<u8>)]) -> Result<String, String> {
    let mut seams = port.seams(changed).map_err(|r| r.to_string())?;
    seams.sort_by(|a, b| {
        (
            a.class.audit_rank(),
            &a.path,
            a.line,
            a.start,
            a.end,
            &a.why,
        )
            .cmp(&(
                b.class.audit_rank(),
                &b.path,
                b.line,
                b.start,
                b.end,
                &b.why,
            ))
    });
    let mut text = format!("code sha256={}\n", port.graph_digest());
    for (path, name) in changed {
        for f in port.symbol(path, name).map_err(|r| r.to_string())? {
            text.push_str(&format!(
                "changed {}::{} line={} bytes={}..{} surface={}\n",
                String::from_utf8_lossy(path),
                String::from_utf8_lossy(name),
                f.line,
                f.start,
                f.end,
                f.surface
            ));
        }
    }
    for s in &seams {
        let within = s.within.as_ref().map_or(String::new(), |w| {
            format!(" in {}", String::from_utf8_lossy(w))
        });
        let line = if s.class == SeamClass::File {
            String::new()
        } else {
            format!(":{}", s.line)
        };
        text.push_str(&format!(
            "{} {}{line}{within}: {}\n",
            s.class.name(),
            String::from_utf8_lossy(&s.path),
            s.why
        ));
    }
    let count = |c: SeamClass| seams.iter().filter(|s| s.class == c).count();
    text.push_str(&format!(
        "seams: {} (soft={} hard={} file={} abi={} use={})\n",
        seams.len(),
        count(SeamClass::Soft),
        count(SeamClass::Hard),
        count(SeamClass::File),
        count(SeamClass::Abi),
        count(SeamClass::Use)
    ));
    let all = seam_bytes(port, changed, &seams, false)?;
    text.push_str(&format!("definitions: {} bytes\n", all.definitions));
    let of = |classes: &[SeamClass]| -> Vec<CodeSeam> {
        seams
            .iter()
            .filter(|s| classes.contains(&s.class))
            .cloned()
            .collect()
    };
    for (title, classes) in [
        ("hard seams", &[SeamClass::Hard][..]),
        (
            "hard and soft seams",
            &[SeamClass::Hard, SeamClass::Soft][..],
        ),
    ] {
        let picked = of(classes);
        for (unit, sites_only) in [
            ("the sites alone", true),
            ("their enclosing symbols", false),
        ] {
            let b = seam_bytes(port, changed, &picked, sites_only)?;
            text.push_str(&format!(
                "{title} with the definitions, {unit}: {} bytes in {} files of {} bytes: {}\n",
                b.set,
                b.file_count,
                b.files,
                permille(b.set, b.files)
            ));
        }
    }
    text.push_str(&format!(
        "every placed seam with the definitions, enclosing symbols (FILE seams left out): {} bytes in {} files of {} bytes: {}\n",
        all.set_placed,
        all.file_count,
        all.files,
        permille(all.set_placed, all.files)
    ));
    text.push_str(&format!(
        "the whole seam set (a FILE seam is its whole file): {} bytes in {} files of {} bytes: {}\n",
        all.set,
        all.file_count,
        all.files,
        permille(all.set, all.files)
    ));
    Ok(text)
}

/// `om-loop code ...` (the arguments after `code`).
pub fn code_command(args: &[String]) -> ExitCode {
    let Some(command) = args.first().map(String::as_str) else {
        return usage("a code command is required");
    };
    if !matches!(command, "digest" | "seams") {
        return usage(&format!("unknown code command {command:?}"));
    }
    let mut dir: Option<PathBuf> = None;
    let mut commit: Option<Vec<u8>> = None;
    let mut declared = Vec::new();
    let mut no_defaults = false;
    let mut symbols: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or(format!("{name} needs a value"));
        let step = match a.as_str() {
            "--workspace" => value("--workspace").map(|v| dir = Some(PathBuf::from(v))),
            "--workspace-commit" => value("--workspace-commit")
                .and_then(|v| commit_hex(&v))
                .map(|c| commit = Some(c)),
            "--workspace-exclude" | "--workspace-exclude-name" => value(a)
                .and_then(|v| exclusion_flag(a, v))
                .map(|e| declared.push(e)),
            "--workspace-no-default-excludes" => {
                no_defaults = true;
                Ok(())
            }
            flag if flag.starts_with("--") => Err(format!("unknown option {flag}")),
            rule => SymbolRule::parse(rule.as_bytes())
                .map(|r| symbols.push((r.path, r.name)))
                .map_err(|why| format!("{why}, got {rule:?}")),
        };
        if let Err(why) = step {
            return usage(&why);
        }
    }
    let (Some(dir), Some(commit)) = (dir, commit) else {
        return usage("--workspace and --workspace-commit are required");
    };
    match (command, symbols.is_empty()) {
        ("digest", false) => return usage("code digest takes no symbol"),
        ("seams", true) => return usage("code seams needs at least one PATH::NAME"),
        _ => {}
    }
    let exclusions = match canonical_exclusions(declared, no_defaults) {
        Ok(e) => e,
        Err(why) => return usage(&why),
    };
    let result = (|| {
        let mut ws = DirWorkspace::open(&dir)?;
        let code = linked_workspace(&mut ws, &commit, &exclusions)?;
        if command == "digest" {
            let (files, floored) = code.file_counts();
            let mut level: BTreeMap<String, usize> = BTreeMap::new();
            let listed = ws.list(&exclusions).map_err(|e| format!("{:?}", e.fault))?;
            for p in &listed {
                if let Ok(f) = code.file(p) {
                    if let FileLevel::FileOnly(why) = f.level {
                        *level.entry(why).or_default() += 1;
                    }
                }
            }
            let mut text = graph_lines(&code);
            text.push_str(&format!(
                "listed_paths: {} (code files: {files}, with symbols: {})\n",
                listed.len(),
                files - floored
            ));
            for (why, n) in level {
                text.push_str(&format!("file_level_only: {n}: {why}\n"));
            }
            Ok(text)
        } else {
            seams_report(&code, &symbols)
        }
    })();
    match result {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("om-loop: {why}");
            ExitCode::from(1)
        }
    }
}
