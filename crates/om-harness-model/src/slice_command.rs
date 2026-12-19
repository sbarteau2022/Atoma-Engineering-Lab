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
//! ```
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

use crate::workspace::DirWorkspace;
use om_harness::agent::slice::{dispatch_check, merge, submission_check, Decomposition, Manifest};
use om_ir::harness_loop::{Exclusion, SliceRef, MAX_EXCLUSIONS};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// The name a plan, a manifest and a slice give the workspace `om-loop`
/// opens. The folder itself is known only to the port.
pub const WORKSPACE_NAME: &[u8] = b"workspace";

/// A commit in hex: 40 digits (SHA-1) or 64 (SHA-256), lowercase.
pub fn commit_hex(text: &str) -> Result<Vec<u8>, String> {
    let bytes = text.as_bytes();
    if !(bytes.len() == 40 || bytes.len() == 64)
        || !bytes.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(format!(
            "--workspace-commit needs 40 or 64 lowercase hex digits, got {text:?}"
        ));
    }
    (0..bytes.len() / 2)
        .map(|i| {
            u8::from_str_radix(&text[2 * i..2 * i + 2], 16)
                .map_err(|_| format!("--workspace-commit needs hex digits, got {text:?}"))
        })
        .collect()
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
/// check must pass, and the slice must be one of it.
pub fn run_slice(
    dir: &mut DirWorkspace,
    commit: &[u8],
    exclusions: &[Exclusion],
    decomp: &Path,
    name: &[u8],
) -> Result<SliceRef, String> {
    let d = decomposition(decomp)?;
    let base = manifest_of(dir, commit, exclusions)?;
    let dispatch = dispatch_check(&d, &base).map_err(|e| e.to_string())?;
    match dispatch.slice(name) {
        Some(s) => Ok(s.slice_ref()),
        None => Err(format!(
            "--slice-name {:?} names no slice of the decomposition",
            String::from_utf8_lossy(name)
        )),
    }
}

fn finish(result: Result<String, String>) -> ExitCode {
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

fn usage(command: &str, why: &str) -> ExitCode {
    eprintln!("om-loop {command}: {why}");
    eprintln!(
        "usage: om-loop manifest --workspace DIR --workspace-commit HEX [--workspace-exclude PATH...] \
         [--workspace-exclude-name NAME...] [--workspace-no-default-excludes] OUT\n       \
         om-loop slice check DECOMP MANIFEST\n       \
         om-loop slice submit DECOMP BASE_MANIFEST NAME SUBMITTED_MANIFEST\n       \
         om-loop slice merge DECOMP BASE_MANIFEST NAME=MANIFEST..."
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
    let paths: Vec<&str> = args.iter().skip(1).map(String::as_str).collect();
    match (args.first().map(String::as_str), paths.as_slice()) {
        (Some("check"), [decomp, base]) => finish((|| {
            let d = decomposition(Path::new(decomp))?;
            let base = manifest(Path::new(base))?;
            Ok(dispatch_check(&d, &base).map_err(|e| e.to_string())?.text())
        })()),
        (Some("submit"), [decomp, base, name, submitted]) => finish((|| {
            let d = decomposition(Path::new(decomp))?;
            let base = manifest(Path::new(base))?;
            let submitted = manifest(Path::new(submitted))?;
            let dispatch = dispatch_check(&d, &base).map_err(|e| e.to_string())?;
            let Some(spec) = d.slice(name.as_bytes()) else {
                return Err(format!("{name:?} names no slice of the decomposition"));
            };
            let set = submission_check(&base, spec, &submitted).map_err(|e| e.to_string())?;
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
                named.push((name.to_string(), PathBuf::from(path)));
            }
            finish((|| {
                let d = decomposition(Path::new(decomp))?;
                let base = manifest(Path::new(base))?;
                let mut submissions = Vec::with_capacity(named.len());
                for (name, path) in &named {
                    submissions.push((name.as_bytes().to_vec(), manifest(path)?));
                }
                let merged = merge(&d, &base, &submissions).map_err(|e| e.to_string())?;
                Ok(format!(
                    "decomposition sha256={}\nbase sha256={}\n{}== merged manifest\n{}",
                    d.digest(),
                    base.digest(),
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
