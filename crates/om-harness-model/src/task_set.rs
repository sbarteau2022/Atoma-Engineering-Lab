//! The task set of `om-loop arms --task-set FILE` (packet COORD-4), which
//! `om-loop kit trial --task-set` reads too: tasks
//! that each start from their own workspace and are checked by their own
//! gate ([`crate::gate`]), so every task of PR-COORD-1 has a verifier
//! (card `evidence/review/coord-r22.txt` section 7).
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-4. No
//! source file is carried.
//!
//! # The file
//!
//! Text, our own grammar, no JSON:
//!
//! ```text
//! set    = "om-loop task set v1" LF task+
//! task   = "task " name LF
//!          source LF
//!          "gate " path " " sha256 LF
//!          "text " len LF bytes LF
//! source = "source commit " commit " " path " " sha256
//!        | "source dir " path " " sha256
//! ```
//!
//! `commit` is a full object name, 40 (SHA-1) or 64 (SHA-256) lowercase hex
//! digits, never an abbreviation. `name` is 1 to 64 bytes of
//! `[A-Za-z0-9_-]`, each task once; `len` a
//! decimal with no leading zero (1 to 1 MiB) and `bytes` exactly that many
//! bytes of UTF-8, the task as a developer is handed it. A `path` is
//! relative to the directory holding the set file, with no `..` or empty
//! component, not absolute, and no control character or space.
//!
//! - `source commit C PATCH SHA`: the workspace starts as the tree of
//!   commit C of the repository `--repo DIR` names (`git archive`, then
//!   `tar -m -x`, so every file is new to a build), with the patch file
//!   PATCH applied (`patch -p1 --forward --fuzz=0`; it must apply cleanly).
//!   SHA is the patch file's SHA-256.
//! - `source dir DIR SHA`: the workspace starts as a copy of DIR. SHA is
//!   DIR's tree digest (below).
//! - `gate FILE SHA`: the task's gate file and its SHA-256.
//!
//! Every file the set names is pinned by its digest, so the set file's own
//! SHA-256 pins the whole set: the tasks' texts, their start states and
//! their gates.
//!
//! # The tree digest, scheme `om-loop tree v1`
//!
//! SHA-256 over the scheme text and one 0x00 byte, then every entry under
//! the root in ascending byte order of its relative path (components joined
//! by `/`), each as a kind byte and the path (u32 length, little-endian,
//! then the bytes), then: a directory nothing more; a regular file one byte
//! (1 when any execute bit is set, else 0) and the SHA-256 of its bytes; a
//! symbolic link its target (u32 length and bytes). Anything else is
//! refused. A run's workspace is declared at this digest
//! (`--workspace-commit`, 64 hex digits): the start state is the commit
//! with a patch applied, not the commit, and the digest names what it is.
//!
//! # Fresh copies
//!
//! The start state is made once, under OUT/start/NAME, and each run gets a
//! copy of it (files, directories and symbolic links, modes and modification times kept) whose
//! tree digest must equal the start's before the run begins.

use crate::tree::Tree;
use om_harness::sha256;
use om_ir::digest::Digest32;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// The first line of a task set.
pub const TASK_SET_HEADER: &[u8] = b"om-loop task set v1\n";

/// The longest task text.
pub const MAX_TASK_TEXT: u64 = 1 << 20;

/// Where a task's workspace starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// A commit of the repository, with a patch applied.
    Commit {
        commit: String,
        patch: PathBuf,
        patch_sha256: Digest32,
    },
    /// A directory, copied.
    Dir { dir: PathBuf, tree: Digest32 },
}

/// One task of the set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetTask {
    pub name: String,
    pub source: Source,
    /// Relative to the set file's directory.
    pub gate: PathBuf,
    pub gate_sha256: Digest32,
    pub text: Vec<u8>,
}

/// A task set as read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskSet {
    /// By name, ascending.
    pub tasks: Vec<SetTask>,
    /// SHA-256 of the file's bytes.
    pub digest: Digest32,
}

fn fault(what: &str, at: usize) -> String {
    format!("the task set: {what} (offset={at})")
}

fn hex_digest(text: &str) -> Option<Digest32> {
    crate::dispatch::digest_from_hex(text)
}

fn commit_ok(text: &str) -> bool {
    matches!(text.len(), 40 | 64) && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn name_ok(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// A path of the set: relative, no `..`, no empty component, no space or
/// control character.
fn set_path(text: &str) -> Option<PathBuf> {
    let ok = !text.is_empty()
        && !text.starts_with('/')
        && !text.chars().any(|c| c.is_control() || c == ' ')
        && text.split('/').all(|c| !c.is_empty() && c != "..");
    ok.then(|| PathBuf::from(text))
}

fn decimal(text: &str) -> Option<u64> {
    let ok = !text.is_empty()
        && text.bytes().all(|b| b.is_ascii_digit())
        && !text.starts_with('0')
        && text.len() <= 19;
    if ok {
        text.parse().ok()
    } else {
        None
    }
}

/// Reads one line from `at`: its text and where the next begins.
fn line(bytes: &[u8], at: usize) -> Result<(&str, usize), String> {
    let Some(len) = bytes[at..].iter().position(|b| *b == b'\n') else {
        return Err(fault("a line does not end in a line feed", at));
    };
    let text =
        std::str::from_utf8(&bytes[at..at + len]).map_err(|_| fault("a line is not UTF-8", at))?;
    Ok((text, at + len + 1))
}

/// Reads a task set (the module text). Checks the grammar only. The files
/// it names are checked against their digests later: a task's source by
/// `materialize`, and its gate and patch files by `read_pinned`.
pub fn parse_task_set(bytes: &[u8]) -> Result<TaskSet, String> {
    if !bytes.starts_with(TASK_SET_HEADER) {
        return Err(fault(
            "the file does not begin with the line \"om-loop task set v1\"",
            0,
        ));
    }
    let mut at = TASK_SET_HEADER.len();
    let mut tasks: Vec<SetTask> = Vec::new();
    while at < bytes.len() {
        let (l, next) = line(bytes, at)?;
        let Some(name) = l.strip_prefix("task ") else {
            return Err(fault("a task does not begin with `task NAME`", at));
        };
        if !name_ok(name) {
            return Err(fault(
                "a task's name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                at,
            ));
        }
        if tasks.iter().any(|t| t.name == name) {
            return Err(fault("a task is named twice", at));
        }
        at = next;
        let (l, next) = line(bytes, at)?;
        let parts: Vec<&str> = l.split(' ').collect();
        let source = match parts.as_slice() {
            ["source", "commit", commit, patch, sha] => {
                if !commit_ok(commit) {
                    return Err(fault("a commit is not a full object name of 40 or 64 lowercase hex digits", at));
                }
                Source::Commit {
                    commit: commit.to_string(),
                    patch: set_path(patch)
                        .ok_or_else(|| fault("a patch path is not a relative path with no `..`", at))?,
                    patch_sha256: hex_digest(sha)
                        .ok_or_else(|| fault("a patch digest is not 64 lowercase hex digits", at))?,
                }
            }
            ["source", "dir", dir, sha] => Source::Dir {
                dir: set_path(dir)
                    .ok_or_else(|| fault("a source directory is not a relative path with no `..`", at))?,
                tree: hex_digest(sha)
                    .ok_or_else(|| fault("a tree digest is not 64 lowercase hex digits", at))?,
            },
            _ => {
                return Err(fault(
                    "the line after `task` is not `source commit HEX PATH SHA256` or `source dir PATH SHA256`",
                    at,
                ))
            }
        };
        at = next;
        let (l, next) = line(bytes, at)?;
        let parts: Vec<&str> = l.split(' ').collect();
        let (gate, gate_sha256) = match parts.as_slice() {
            ["gate", path, sha] => (
                set_path(path)
                    .ok_or_else(|| fault("a gate path is not a relative path with no `..`", at))?,
                hex_digest(sha)
                    .ok_or_else(|| fault("a gate digest is not 64 lowercase hex digits", at))?,
            ),
            _ => {
                return Err(fault(
                    "the line after `source` is not `gate PATH SHA256`",
                    at,
                ))
            }
        };
        at = next;
        let (l, next) = line(bytes, at)?;
        let Some(len) = l
            .strip_prefix("text ")
            .and_then(decimal)
            .filter(|n| (1..=MAX_TASK_TEXT).contains(n))
        else {
            return Err(fault(
                "the line after `gate` is not `text LEN` with LEN a decimal from 1 to 1048576 with no leading zero",
                at,
            ));
        };
        let end = next + len as usize;
        if end > bytes.len() {
            return Err(fault("a task's text is cut short", next));
        }
        let text = &bytes[next..end];
        if std::str::from_utf8(text).is_err() {
            return Err(fault("a task's text is not UTF-8", next));
        }
        if bytes.get(end) != Some(&b'\n') {
            return Err(fault("a task's text is not followed by a line feed", end));
        }
        tasks.push(SetTask {
            name: name.to_string(),
            source,
            gate,
            gate_sha256,
            text: text.to_vec(),
        });
        at = end + 1;
    }
    if tasks.is_empty() {
        return Err(fault("no task is given", at));
    }
    tasks.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(TaskSet {
        tasks,
        digest: sha256(bytes),
    })
}

/// Reads `rel` under `base` and checks its SHA-256.
pub fn read_pinned(base: &Path, rel: &Path, want: Digest32, what: &str) -> Result<Vec<u8>, String> {
    let path = base.join(rel);
    let bytes =
        fs::read(&path).map_err(|e| format!("cannot read the {what} {}: {e}", path.display()))?;
    let got = sha256(&bytes);
    if got != want {
        return Err(format!(
            "the {what} {} has SHA-256 {got}; the task set pins {want}",
            path.display()
        ));
    }
    Ok(bytes)
}

/// The tree digest of `root` ([`crate::tree`]).
pub fn tree_digest(root: &Path) -> Result<Digest32, String> {
    Tree::read(root)?.digest().map_err(|odd| in_dir(root, &odd))
}

fn in_dir(root: &Path, odd: &str) -> String {
    format!("{}/{odd}", root.display())
}

/// Copies the tree `from` to `to` (which must not exist), then proves the
/// copy: its tree digest must be `want`.
pub fn copy_tree(from: &Path, to: &Path, want: Digest32) -> Result<(), String> {
    if to.exists() {
        return Err(format!("{} already exists", to.display()));
    }
    fs::create_dir_all(to).map_err(|e| format!("cannot create {}: {e}", to.display()))?;
    let tree = Tree::read(from)?;
    if let Some(odd) = tree.odd() {
        return Err(in_dir(from, &odd));
    }
    tree.copy(from, to)?;
    let got = tree_digest(to)?;
    if got != want {
        return Err(format!(
            "the copy at {} has tree digest {got}, the start {want}",
            to.display()
        ));
    }
    Ok(())
}

/// The command of a helper program (git, tar, patch), by its argument
/// list. Second review, finding HV2-8: a helper was started with this
/// process's whole environment, the variables that hold the runs'
/// credentials among them, and it has no use for them. Each variable of
/// `credentials` is taken out of the helper's environment by name. The rest
/// stays: git needs the proxy and the home variables.
fn helper_command(program: &str, args: &[&std::ffi::OsStr], credentials: &[String]) -> Command {
    let mut command = Command::new(program);
    command.args(args).stdin(Stdio::null());
    for variable in credentials {
        command.env_remove(variable);
    }
    command
}

/// Runs a helper program ([`helper_command`]) and requires status 0,
/// naming the command and its stderr otherwise.
fn helper(
    program: &str,
    args: &[&std::ffi::OsStr],
    what: &str,
    credentials: &[String],
) -> Result<(), String> {
    let out = helper_command(program, args, credentials)
        .output()
        .map_err(|e| format!("{what}: cannot start {program}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{what}: {program} ended {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}

/// Makes task `t`'s start state at `dest` (which must not exist) and
/// returns its tree digest. `base` is the set file's directory, `repo` the
/// repository of commit sources. `credentials` are the variables the runs
/// name as credentials (`--api-key-env`, `--key-env`): the helper programs
/// are started without them.
pub fn materialize(
    t: &SetTask,
    base: &Path,
    repo: Option<&Path>,
    dest: &Path,
    credentials: &[String],
) -> Result<Digest32, String> {
    let what = format!("task {}", t.name);
    match &t.source {
        Source::Dir { dir, tree } => {
            let from = base.join(dir);
            let got = tree_digest(&from)?;
            if got != *tree {
                return Err(format!(
                    "{what}: the source directory {} has tree digest {got}; the task set pins {tree}",
                    from.display()
                ));
            }
            copy_tree(&from, dest, *tree)?;
            Ok(*tree)
        }
        Source::Commit {
            commit,
            patch,
            patch_sha256,
        } => {
            let repo = repo.ok_or_else(|| {
                format!("{what} starts from a commit, and no --repo names the repository")
            })?;
            read_pinned(base, patch, *patch_sha256, "patch file")?;
            if dest.exists() {
                return Err(format!("{} already exists", dest.display()));
            }
            fs::create_dir_all(dest)
                .map_err(|e| format!("cannot create {}: {e}", dest.display()))?;
            let tar = dest.with_extension("tar");
            let os = |s: &str| std::ffi::OsString::from(s);
            helper(
                "git",
                &[
                    &os("-C"),
                    repo.as_os_str(),
                    &os("archive"),
                    &os("--format=tar"),
                    &os("-o"),
                    tar.as_os_str(),
                    &os(commit),
                ],
                &format!("{what}: git archive of {commit}"),
                credentials,
            )?;
            helper(
                "tar",
                &[
                    &os("-m"),
                    &os("-xf"),
                    tar.as_os_str(),
                    &os("-C"),
                    dest.as_os_str(),
                ],
                &format!("{what}: unpacking {commit}"),
                credentials,
            )?;
            fs::remove_file(&tar).map_err(|e| format!("cannot remove {}: {e}", tar.display()))?;
            let patch_path = fs::canonicalize(base.join(patch))
                .map_err(|e| format!("{what}: the patch file: {e}"))?;
            helper(
                "patch",
                &[
                    &os("-p1"),
                    &os("--batch"),
                    &os("--forward"),
                    &os("--fuzz=0"),
                    &os("--no-backup-if-mismatch"),
                    &os("--quiet"),
                    &os("-d"),
                    dest.as_os_str(),
                    &os("-i"),
                    patch_path.as_os_str(),
                ],
                &format!("{what}: applying {}", patch.display()),
                credentials,
            )?;
            tree_digest(dest)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    const A: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn set(body: &str) -> Result<TaskSet, String> {
        parse_task_set(format!("om-loop task set v1\n{body}").as_bytes())
    }

    #[test]
    fn a_task_set_reads_both_sources_sorted_by_name() {
        let body = format!(
            "task zeta\nsource dir ws/z {A}\ngate g/z.txt {A}\ntext 3\nabc\ntask alpha\nsource commit {} p/a.patch {A}\ngate g/a.txt {A}\ntext 2\nhi\n",
            "a".repeat(40)
        );
        let s = set(&body).unwrap();
        assert_eq!(s.tasks[0].name, "alpha");
        assert!(matches!(s.tasks[0].source, Source::Commit { .. }));
        assert_eq!(s.tasks[1].text, b"abc");
        assert!(matches!(&s.tasks[1].source, Source::Dir { dir, .. } if dir == Path::new("ws/z")));
        let wide = "b".repeat(64);
        let s = set(&format!(
            "task w\nsource commit {wide} p/w.patch {A}\ngate g/w.txt {A}\ntext 1\nx\n"
        ))
        .unwrap();
        assert!(matches!(&s.tasks[0].source, Source::Commit { commit, .. } if *commit == wide));
    }

    #[test]
    fn a_malformed_task_set_is_refused_by_name() {
        let c = "a".repeat(40);
        let cases = [
            (String::new(), "no task is given"),
            (format!("task a\nsource dir ../x {A}\ngate g {A}\ntext 1\nx\n"), "no `..`"),
            (format!("task a\nsource dir /x {A}\ngate g {A}\ntext 1\nx\n"), "relative path"),
            (format!("task a\nsource commit {} p {A}\ngate g {A}\ntext 1\nx\n", "A".repeat(40)), "40 or 64 lowercase"),
            (format!("task a\nsource commit {} p {A}\ngate g {A}\ntext 1\nx\n", "a".repeat(12)), "40 or 64 lowercase"),
            (format!("task a\nsource commit {c} p abc\ngate g {A}\ntext 1\nx\n"), "64 lowercase"),
            (format!("task a\nsource dir d {A}\ngate g {A}\ntext 01\nx\n"), "text LEN"),
            (format!("task a\nsource dir d {A}\ngate g {A}\ntext 5\nx\n"), "cut short"),
            (format!("task a\nsource dir d {A}\ngate g {A}\ntext 1\nxy\n"), "followed by a line feed"),
            (format!("task a\nsource dir d {A}\ngate g {A}\ntext 1\nx\ntask a\nsource dir d {A}\ngate g {A}\ntext 1\nx\n"), "named twice"),
            (format!("task a b\nsource dir d {A}\n"), "[A-Za-z0-9_-]"),
            (format!("task a\ngate g {A}\n"), "is not `source"),
        ];
        for (body, why) in cases {
            let e = set(&body).unwrap_err();
            assert!(e.contains(why), "{body:?}: {e}");
        }
    }

    /// Second review, finding HV2-8: the helper's command drops the named
    /// variables and no other, and keeps the rest of the environment.
    #[test]
    fn a_helper_s_command_drops_the_named_credentials_and_nothing_else() {
        use std::ffi::OsStr;
        let named = ["A_KEY".to_string(), "L_KEY".to_string()];
        let command = helper_command("git", &[OsStr::new("--version")], &named);
        let changed: Vec<_> = command.get_envs().collect();
        assert_eq!(
            changed,
            [(OsStr::new("A_KEY"), None), (OsStr::new("L_KEY"), None)]
        );
        assert_eq!(command.get_program(), "git");
        let plain = helper_command("git", &[OsStr::new("--version")], &[]);
        assert_eq!(plain.get_envs().count(), 0);
    }

    #[test]
    fn a_copy_is_proven_by_its_tree_digest() {
        let d = std::env::temp_dir().join(format!("om-tree-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        let src = d.join("src");
        fs::create_dir_all(src.join("a")).unwrap();
        fs::write(src.join("a/f.rs"), "fn f() {}\n").unwrap();
        fs::write(src.join("a-c"), "x").unwrap();
        fs::write(src.join("run"), "#!x\n").unwrap();
        fs::set_permissions(src.join("run"), fs::Permissions::from_mode(0o755)).unwrap();
        std::os::unix::fs::symlink("a/f.rs", src.join("link")).unwrap();
        let t = tree_digest(&src).unwrap();
        copy_tree(&src, &d.join("copy"), t).unwrap();
        assert_eq!(tree_digest(&d.join("copy")).unwrap(), t);
        // The execute bit, a byte and a link target each change the digest.
        fs::set_permissions(src.join("run"), fs::Permissions::from_mode(0o644)).unwrap();
        let t2 = tree_digest(&src).unwrap();
        assert_ne!(t2, t);
        fs::write(src.join("a/f.rs"), "fn f() { }\n").unwrap();
        assert_ne!(tree_digest(&src).unwrap(), t2);
        let e = copy_tree(&src, &d.join("copy2"), t).unwrap_err();
        assert!(e.contains("tree digest"), "{e}");
        assert!(copy_tree(&src, &d.join("copy"), t)
            .unwrap_err()
            .contains("already exists"));
        fs::remove_dir_all(&d).unwrap();
    }
}
