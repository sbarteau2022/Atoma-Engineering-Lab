//! `om-loop manifest` and `om-loop slice` (packet CTX-3): the manifest of
//! a workspace directory, and the dispatch check, submission check and
//! merge of a decomposition into slices ([`om_harness::agent::slice`]).
//!
//! ```text
//! om-loop manifest --workspace DIR --workspace-commit HEX [--workspace-exclude PATH]...
//!                  [--workspace-exclude-name NAME]... [--workspace-no-default-excludes] OUT
//! om-loop slice check DECOMP MANIFEST
//! om-loop slice submit DECOMP BASE_MANIFEST NAME SUBMITTED_MANIFEST
//! om-loop slice merge DECOMP BASE_MANIFEST NAME=MANIFEST...
//! om-loop slice plan --workspace DIR --workspace-commit HEX --max-lines N [--area RULE]... OUT
//! ```
//!
//! `slice plan` writes a decomposition for the orchestrator: the area cut
//! into allocations of at most N lines each ([`crate::slice_plan`],
//! packet PLAN-L).
//!
//! A version 2 decomposition (symbols, packet CODE-4) needs the trees
//! themselves, because its checks read a code graph
//! ([`crate::code_command::linked_code`] over the manifest's paths, read
//! from the directory; the checks refuse a tree whose bytes are not the
//! manifest's):
//!
//! ```text
//! om-loop slice check DECOMP MANIFEST --workspace DIR
//! om-loop slice submit DECOMP BASE_MANIFEST NAME SUBMITTED_MANIFEST --workspace DIR --submitted-workspace DIR
//! om-loop slice merge DECOMP BASE_MANIFEST NAME=MANIFEST@DIR... --workspace DIR [--spliced-out DIR] [--seams-out FILE]
//! ```
//!
//! `--spliced-out DIR` writes each file two slices changed by symbol, as
//! the merge put it together, under DIR at its workspace path; without it
//! the output names them by digest only. A merge that spliced a file
//! builds the code graph of the merged tree (each path read from the tree
//! the merge took it from, the spliced files from the merge's own bytes)
//! and proves every spliced file in it
//! ([`om_harness::agent::slice::splice_check_code`]); a file that is not
//! proven is a refusal and nothing is written. The merge prints the hard,
//! FILE and ABI seams in full and the soft and use seams bounded, with the
//! digest of the full list; `--seams-out FILE` writes the full list. A version 1 decomposition takes
//! none of these options and behaves as before.
//!
//! `manifest` writes the manifest text to OUT and prints its digest. The
//! exclusions are the run's: the default set unless
//! `--workspace-no-default-excludes`, plus each declared one. `check`
//! prints each resolved slice, the uncovered and shared files and the
//! seams; `submit` prints the slice's change set; `merge` prints each
//! change set, the moved seams and then the merged manifest after a line
//! `== merged manifest`. Every output is deterministic text with its
//! digests, and names no directory. A refusal exits 1 naming the slices
//! and paths; a usage error exits 2.
//!
//! Provenance: written in this repository (packet CTX-3, 2026-12-19). No
//! code from other repositories.

use crate::code_command::linked_code;
use crate::workspace::DirWorkspace;
use om_code::port::LinkedCode;
use om_harness::agent::code::CodePort;
use om_harness::agent::slice::{
    dispatch_check, dispatch_check_code, merge, merge_code, splice_check_code, submission_check,
    submission_check_code, ChangeSet, CodeSubmission, Decomposition, Dispatch, Manifest, Merged,
};
use om_harness::agent::workspace::{WorkspacePort, READ_LIMIT};
use om_harness::ir::harness_loop::{Exclusion, SliceRef, MAX_EXCLUSIONS};
use om_ir::digest::unhex;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// The name a plan, a manifest and a slice give the workspace `om-loop`
/// opens. The folder itself is known only to the port.
pub const WORKSPACE_NAME: &[u8] = b"workspace";

/// A commit in hex: 40 digits (SHA-1) or 64 (SHA-256), lowercase.
pub fn commit_hex(text: &str) -> Result<Vec<u8>, String> {
    unhex::<20>(text)
        .map(Vec::from)
        .or_else(|| unhex::<32>(text).map(Vec::from))
        .ok_or_else(|| {
            format!("--workspace-commit needs 40 or 64 lowercase hex digits, got {text:?}")
        })
}

/// One `--workspace-exclude PATH` or `--workspace-exclude-name NAME`.
pub fn exclusion_flag(flag: &str, value: String) -> Result<Exclusion, String> {
    let rule = match flag {
        "--workspace-exclude" => Exclusion::Path(value.into_bytes()),
        "--workspace-exclude-name" => Exclusion::Name(value.into_bytes()),
        other => return Err(format!("{other} is not an exclusion option")),
    };
    match rule.fault() {
        Some(why) => Err(format!("{flag}: {why}, got {:?}", rule.text())),
        None => Ok(rule),
    }
}

/// The declared exclusions with the default set unless `no_defaults`,
/// sorted, each once.
pub fn canonical_exclusions(
    mut declared: Vec<Exclusion>,
    no_defaults: bool,
) -> Result<Vec<Exclusion>, String> {
    if !no_defaults {
        declared.extend(Exclusion::defaults());
    }
    declared.sort();
    declared.dedup();
    if declared.len() > MAX_EXCLUSIONS {
        return Err(format!(
            "more than {MAX_EXCLUSIONS} workspace exclusions, got {}",
            declared.len()
        ));
    }
    Ok(declared)
}

fn read(path: &Path, what: &str) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("cannot read the {what} {}: {e}", path.display()))
}

fn decomposition(path: &Path) -> Result<Decomposition, String> {
    Decomposition::parse(&read(path, "decomposition")?).map_err(|e| e.to_string())
}

fn manifest(path: &Path) -> Result<Manifest, String> {
    Manifest::parse(&read(path, "manifest")?).map_err(|e| e.to_string())
}

/// The manifest of `dir` under these exclusions.
pub fn manifest_of(
    dir: &mut DirWorkspace,
    commit: &[u8],
    exclusions: &[Exclusion],
) -> Result<Manifest, String> {
    Manifest::build(dir, WORKSPACE_NAME, commit, exclusions).map_err(|e| e.to_string())
}

/// The slice a run under `--slice DECOMP --slice-name NAME` carries: the
/// workspace's manifest must be the decomposition's base, the dispatch
/// check must pass, and the slice must be one of it. A version 2
/// decomposition is checked against `code`, the run's code graph, and is
/// refused without one.
pub fn run_slice(
    dir: &mut DirWorkspace,
    commit: &[u8],
    exclusions: &[Exclusion],
    decomp: &Path,
    name: &[u8],
    code: Option<&dyn CodePort>,
) -> Result<SliceRef, String> {
    let d = decomposition(decomp)?;
    let base = manifest_of(dir, commit, exclusions)?;
    let dispatch = match (d.code, code) {
        (None, _) => dispatch_check(&d, &base),
        (Some(_), Some(port)) => dispatch_check_code(&d, &base, port),
        (Some(_), None) => {
            return Err(
                "the decomposition names symbols (version 2): give --code, the code graph they are read against"
                    .to_string(),
            )
        }
    }
    .map_err(|e| e.to_string())?;
    match dispatch.slice(name) {
        Some(s) => Ok(s.slice_ref()),
        None => Err(format!(
            "--slice-name {:?} names no slice of the decomposition",
            String::from_utf8_lossy(name)
        )),
    }
}

/// The code graph of the tree in `dir` whose manifest is `m`.
fn tree_code(dir: &Path, m: &Manifest) -> Result<LinkedCode, String> {
    let mut ws = DirWorkspace::open(dir)?;
    let paths: Vec<Vec<u8>> = m.entries.iter().map(|e| e.path.clone()).collect();
    linked_code(&mut ws, &paths, &m.commit)
}

/// The code graph of the merged tree: each path of the merged manifest
/// read from the tree whose manifest holds it under the same key (the base
/// first, then each submission), a spliced file from the merge's bytes.
fn merged_tree_code(
    merged: &Merged,
    trees: &mut [(&Manifest, DirWorkspace)],
) -> Result<LinkedCode, String> {
    let listed: BTreeSet<String> = merged
        .manifest
        .entries
        .iter()
        .filter_map(|e| String::from_utf8(e.path.clone()).ok())
        .collect();
    LinkedCode::build(&listed, &merged.manifest.commit, &mut |p| {
        if let Some((_, bytes)) = merged.spliced.iter().find(|(path, _)| path == p.as_bytes()) {
            return Ok(bytes.clone());
        }
        let key = merged.manifest.get(p.as_bytes()).map(|e| e.key);
        let Some((_, dir)) = trees
            .iter_mut()
            .find(|(m, _)| m.get(p.as_bytes()).map(|e| e.key) == key)
        else {
            return Err(format!("no tree of the merge holds {p} as merged"));
        };
        dir.read(p.as_bytes(), READ_LIMIT)
            .map_err(|fault| format!("{fault:?}"))
    })
    .map_err(|e| e.to_string())
}

/// The code graph a decomposition's checks read: `None` for version 1;
/// for version 2 the graph of `dir`, the tree whose manifest `base` is,
/// refused without one. Built once and handed to [`check_tree`],
/// [`submit_tree`] and [`merge_trees`] (packet DISPATCH).
pub fn tree_graph(
    d: &Decomposition,
    base: &Manifest,
    dir: Option<&Path>,
) -> Result<Option<LinkedCode>, String> {
    match (d.code, dir) {
        (None, _) => Ok(None),
        (Some(_), Some(dir)) => Ok(Some(tree_code(dir, base)?)),
        (Some(_), None) => Err(
            "the decomposition names symbols (version 2): give --workspace DIR, the base tree its code graph is built from"
                .to_string(),
        ),
    }
}

fn needs_graph() -> String {
    "the decomposition names symbols (version 2) and no code graph of the base tree was built"
        .to_string()
}

/// The dispatch check of `d` against `base`, a version 2 decomposition
/// against `code` ([`tree_graph`]). `om-loop slice check` and `om-loop
/// dispatch` both answer through this (packet DISPATCH).
pub fn check_tree(
    d: &Decomposition,
    base: &Manifest,
    code: Option<&LinkedCode>,
) -> Result<Dispatch, String> {
    match (d.code, code) {
        (None, _) => dispatch_check(d, base),
        (Some(_), Some(code)) => dispatch_check_code(d, base, code),
        (Some(_), None) => return Err(needs_graph()),
    }
    .map_err(|e| e.to_string())
}

/// The submission check of slice `name`: `submitted` against `base`. A
/// version 2 decomposition reads `code` (the base tree's graph) and the
/// graph of `submitted_dir`, the submitted tree. Answers the dispatch and
/// the slice's change set.
pub fn submit_tree(
    d: &Decomposition,
    base: &Manifest,
    code: Option<&LinkedCode>,
    name: &[u8],
    submitted: &Manifest,
    submitted_dir: Option<&Path>,
) -> Result<(Dispatch, ChangeSet), String> {
    let unknown = || {
        format!(
            "{:?} names no slice of the decomposition",
            String::from_utf8_lossy(name)
        )
    };
    match (d.code, code, submitted_dir) {
        (Some(_), Some(base_code), Some(sub_dir)) => {
            let dispatch = dispatch_check_code(d, base, base_code).map_err(|e| e.to_string())?;
            let resolved = dispatch.slice(name).ok_or_else(unknown)?;
            let sub_code = tree_code(sub_dir, submitted)?;
            let set = submission_check_code(base, resolved, submitted, base_code, &sub_code)
                .map_err(|e| e.to_string())?;
            Ok((dispatch, set))
        }
        (Some(_), None, _) => Err(needs_graph()),
        (Some(_), Some(_), None) => Err(
            "a version 2 submission needs --submitted-workspace DIR, the submitted tree"
                .to_string(),
        ),
        (None, _, _) => {
            let dispatch = dispatch_check(d, base).map_err(|e| e.to_string())?;
            let spec = d.slice(name).ok_or_else(unknown)?;
            let set = submission_check(base, spec, submitted).map_err(|e| e.to_string())?;
            Ok((dispatch, set))
        }
    }
}

/// One submission to [`merge_trees`]: the slice, its manifest, and the
/// tree it was built from (read only for a version 2 decomposition).
pub struct TreeSubmission {
    pub slice: Vec<u8>,
    pub manifest: Manifest,
    pub dir: Option<PathBuf>,
}

/// The merge of `subs` onto `base`. A version 1 decomposition merges the
/// manifests; a version 2 one merges by symbol with the code graphs of
/// `base_dir` and of each submission's tree, and every file two slices
/// changed by symbol is proven in the graph of the merged tree
/// ([`splice_check_code`]) before the merge is answered.
pub fn merge_trees(
    d: &Decomposition,
    base: &Manifest,
    base_dir: Option<&Path>,
    code: Option<&LinkedCode>,
    subs: &[TreeSubmission],
) -> Result<Merged, String> {
    if d.code.is_none() {
        let submissions: Vec<(Vec<u8>, Manifest)> = subs
            .iter()
            .map(|s| (s.slice.clone(), s.manifest.clone()))
            .collect();
        return merge(d, base, &submissions).map_err(|e| e.to_string());
    }
    let (Some(base_dir), Some(base_code)) = (base_dir, code) else {
        return Err(needs_graph());
    };
    let mut codes: Vec<LinkedCode> = Vec::with_capacity(subs.len());
    for s in subs {
        let Some(dir) = &s.dir else {
            return Err(format!(
                "a version 2 submission is NAME=MANIFEST@DIR, got no tree for {:?}",
                String::from_utf8_lossy(&s.slice)
            ));
        };
        codes.push(tree_code(dir, &s.manifest)?);
    }
    let submissions: Vec<CodeSubmission<'_>> = subs
        .iter()
        .zip(&codes)
        .map(|(s, code)| CodeSubmission {
            slice: s.slice.clone(),
            manifest: &s.manifest,
            code,
        })
        .collect();
    let mut merged = merge_code(d, base, base_code, &submissions).map_err(|e| e.to_string())?;
    if !merged.spliced.is_empty() {
        // The spliced files are new bytes: prove them in the graph of the
        // merged tree before anything is answered.
        let mut dirs = vec![(base, DirWorkspace::open(base_dir)?)];
        for s in subs {
            let dir = s.dir.as_deref().unwrap_or(base_dir);
            dirs.push((&s.manifest, DirWorkspace::open(dir)?));
        }
        let merged_code = merged_tree_code(&merged, &mut dirs)?;
        splice_check_code(d, base, base_code, &submissions, &mut merged, &merged_code)
            .map_err(|e| e.to_string())?;
    }
    Ok(merged)
}

fn finish(result: Result<String, String>) -> ExitCode {
    finish_as("om-loop", result)
}

/// A command's end: its text printed, or `who` and why it failed.
pub(crate) fn finish_as(who: &str, result: Result<String, String>) -> ExitCode {
    match result {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("{who}: {why}");
            ExitCode::from(1)
        }
    }
}

fn usage(command: &str, why: &str) -> ExitCode {
    eprintln!("om-loop {command}: {why}");
    eprintln!(
        "usage: om-loop manifest --workspace DIR --workspace-commit HEX [--workspace-exclude PATH...] \
         [--workspace-exclude-name NAME...] [--workspace-no-default-excludes] OUT\n       \
         om-loop slice check DECOMP MANIFEST\n       \
         om-loop slice submit DECOMP BASE_MANIFEST NAME SUBMITTED_MANIFEST\n       \
         om-loop slice merge DECOMP BASE_MANIFEST NAME=MANIFEST...\n       \
         om-loop slice plan --workspace DIR --workspace-commit HEX --max-lines N [--area RULE...] OUT\n       \
         a version 2 decomposition: check ... --workspace DIR; submit ... --workspace DIR --submitted-workspace DIR; \
         merge DECOMP BASE_MANIFEST NAME=MANIFEST@DIR... --workspace DIR [--spliced-out DIR] [--seams-out FILE]"
    );
    ExitCode::from(2)
}

/// `om-loop manifest ...` (the arguments after `manifest`).
pub fn manifest_command(args: &[String]) -> ExitCode {
    let mut dir: Option<PathBuf> = None;
    let mut commit: Option<Vec<u8>> = None;
    let mut declared = Vec::new();
    let mut no_defaults = false;
    let mut out: Option<PathBuf> = None;
    let mut it = args.iter();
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
            path if out.is_none() => {
                out = Some(PathBuf::from(path));
                Ok(())
            }
            extra => Err(format!("one OUT file, got a second: {extra:?}")),
        };
        if let Err(why) = step {
            return usage("manifest", &why);
        }
    }
    let (Some(dir), Some(commit), Some(out)) = (dir, commit, out) else {
        return usage(
            "manifest",
            "--workspace, --workspace-commit and OUT are required",
        );
    };
    let exclusions = match canonical_exclusions(declared, no_defaults) {
        Ok(e) => e,
        Err(why) => return usage("manifest", &why),
    };
    finish((|| {
        let mut ws = DirWorkspace::open(&dir)?;
        let m = manifest_of(&mut ws, &commit, &exclusions)?;
        fs::write(&out, m.text())
            .map_err(|e| format!("cannot write the manifest {}: {e}", out.display()))?;
        Ok(format!(
            "manifest sha256={} files={} exclusions={}\n",
            m.digest(),
            m.entries.len(),
            exclusions.len()
        ))
    })())
}

/// `om-loop slice ...` (the arguments after `slice`).
pub fn slice_command(args: &[String]) -> ExitCode {
    if args.first().map(String::as_str) == Some("plan") {
        return crate::slice_plan::plan_command(&args[1..]);
    }
    // The options of a version 2 decomposition, taken out of the list.
    let mut base_dir: Option<PathBuf> = None;
    let mut submitted_dir: Option<PathBuf> = None;
    let mut spliced_out: Option<PathBuf> = None;
    let mut seams_out: Option<PathBuf> = None;
    let mut plain: Vec<&str> = Vec::new();
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        let slot = match a.as_str() {
            "--workspace" => &mut base_dir,
            "--submitted-workspace" => &mut submitted_dir,
            "--spliced-out" => &mut spliced_out,
            "--seams-out" => &mut seams_out,
            flag if flag.starts_with("--") => {
                return usage("slice", &format!("unknown option {flag}"))
            }
            other => {
                plain.push(other);
                continue;
            }
        };
        match it.next() {
            Some(v) if slot.is_none() => *slot = Some(PathBuf::from(v)),
            Some(_) => return usage("slice", &format!("{a} is given twice")),
            None => return usage("slice", &format!("{a} needs a value")),
        }
    }
    // What the version of the decomposition allows of those options.
    let options = |d: &Decomposition, submit: bool, merge: bool| -> Result<(), String> {
        let given = base_dir.is_some()
            || submitted_dir.is_some()
            || spliced_out.is_some()
            || seams_out.is_some();
        match d.code {
            None if given => Err(
                "--workspace, --submitted-workspace, --spliced-out and --seams-out belong to a version 2 decomposition; this one is version 1"
                    .to_string(),
            ),
            None => Ok(()),
            Some(_) if base_dir.is_none() => Err(
                "the decomposition names symbols (version 2): give --workspace DIR, the base tree its code graph is built from"
                    .to_string(),
            ),
            Some(_) if submit && submitted_dir.is_none() => Err(
                "a version 2 submission needs --submitted-workspace DIR, the submitted tree".to_string(),
            ),
            Some(_) if !submit && submitted_dir.is_some() => {
                Err("--submitted-workspace belongs to slice submit".to_string())
            }
            Some(_) if !merge && spliced_out.is_some() => {
                Err("--spliced-out belongs to slice merge".to_string())
            }
            Some(_) if !merge && seams_out.is_some() => {
                Err("--seams-out belongs to slice merge".to_string())
            }
            Some(_) => Ok(()),
        }
    };
    match (args.first().map(String::as_str), plain.as_slice()) {
        (Some("check"), [decomp, base]) => finish((|| {
            let d = decomposition(Path::new(decomp))?;
            let base = manifest(Path::new(base))?;
            options(&d, false, false)?;
            let code = tree_graph(&d, &base, base_dir.as_deref())?;
            Ok(check_tree(&d, &base, code.as_ref())?.text())
        })()),
        (Some("submit"), [decomp, base, name, submitted]) => finish((|| {
            let d = decomposition(Path::new(decomp))?;
            let base = manifest(Path::new(base))?;
            let submitted = manifest(Path::new(submitted))?;
            options(&d, true, false)?;
            let code = tree_graph(&d, &base, base_dir.as_deref())?;
            let (dispatch, set) = submit_tree(
                &d,
                &base,
                code.as_ref(),
                name.as_bytes(),
                &submitted,
                submitted_dir.as_deref(),
            )?;
            Ok(format!(
                "decomposition sha256={}\nbase sha256={}\nsubmitted sha256={}\n{}",
                dispatch.decomposition,
                dispatch.base,
                submitted.digest(),
                set.text()
            ))
        })()),
        (Some("merge"), [decomp, base, subs @ ..]) if !subs.is_empty() => {
            let mut named = Vec::with_capacity(subs.len());
            for s in subs {
                let Some((name, path)) = s.split_once('=') else {
                    return usage(
                        "slice",
                        &format!("a submission is NAME=MANIFEST, got {s:?}"),
                    );
                };
                named.push((name.to_string(), path.to_string()));
            }
            finish((|| {
                let d = decomposition(Path::new(decomp))?;
                let base = manifest(Path::new(base))?;
                options(&d, false, true)?;
                let head = format!(
                    "decomposition sha256={}\nbase sha256={}\n",
                    d.digest(),
                    base.digest()
                );
                let code = tree_graph(&d, &base, base_dir.as_deref())?;
                let mut subs = Vec::with_capacity(named.len());
                for (name, path) in &named {
                    let (file, dir) = match (&base_dir, path.rsplit_once('@')) {
                        (None, _) => (path.as_str(), None),
                        (Some(_), Some((file, dir))) => (file, Some(PathBuf::from(dir))),
                        (Some(_), None) => {
                            return Err(format!(
                                "a version 2 submission is NAME=MANIFEST@DIR, got {name}={path}"
                            ))
                        }
                    };
                    subs.push(TreeSubmission {
                        slice: name.as_bytes().to_vec(),
                        manifest: manifest(Path::new(file))?,
                        dir,
                    });
                }
                let merged = merge_trees(&d, &base, base_dir.as_deref(), code.as_ref(), &subs)?;
                if base_dir.is_none() {
                    return Ok(format!(
                        "{head}{}== merged manifest\n{}",
                        merged.text(),
                        merged.manifest.text()
                    ));
                }
                if let Some(out) = &seams_out {
                    fs::write(out, merged.seams_text())
                        .map_err(|e| format!("cannot write {}: {e}", out.display()))?;
                }
                if let Some(out) = &spliced_out {
                    for (path, bytes) in &merged.spliced {
                        let to = out.join(String::from_utf8_lossy(path).as_ref());
                        if let Some(parent) = to.parent() {
                            fs::create_dir_all(parent)
                                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
                        }
                        fs::write(&to, bytes)
                            .map_err(|e| format!("cannot write {}: {e}", to.display()))?;
                    }
                }
                Ok(format!(
                    "{head}{}== merged manifest\n{}",
                    merged.text(),
                    merged.manifest.text()
                ))
            })())
        }
        (Some("check" | "submit" | "merge"), _) => usage("slice", "wrong number of arguments"),
        (Some(other), _) => usage("slice", &format!("unknown slice command {other:?}")),
        (None, _) => usage("slice", "a slice command is required"),
    }
}
