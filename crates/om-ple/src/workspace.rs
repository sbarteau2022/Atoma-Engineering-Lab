//! The commands the harness itself runs in the task container for the
//! brigade: a package's workspace, its fixed check, the digests of its files
//! and its way into the real folder. No agent writes any of them; only the
//! check is given, by the lead, and nobody can change it after.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-27).
//! No source file is carried.
//!
//! A package's workspace is a folder that mirrors the root: what the package
//! writes at `/app/x.csv` is `/tmp/packets/NAME/app/x.csv` until the lead
//! integrates it.

use crate::board::{Board, State};
use crate::delegate::Packet;
use crate::deliverables::{missing, quoted};
use crate::session::Session;

/// The most seconds a check may take.
const CHECK_SEC: u64 = 600;
/// The most of a check's output that is shown: its end.
const CHECK_BYTES: usize = 4_000;

/// What a check gave.
pub struct Checked {
    pub passed: bool,
    pub said: String,
}

fn tail(text: &str, most: usize) -> &str {
    let mut at = text.len().saturating_sub(most);
    while !text.is_char_boundary(at) {
        at += 1;
    }
    &text[at..]
}

/// Runs a harness command that must succeed.
fn must(session: &Session, command: &str) -> Result<String, String> {
    let ran = session.exec(command, 120).map_err(|e| e.to_string())?;
    if ran.exit_code == 0 && !ran.timed_out {
        return Ok(ran.output);
    }
    Err(format!(
        "exit_code={}: {}",
        ran.exit_code,
        tail(ran.output.trim(), 500)
    ))
}

fn words(paths: impl Iterator<Item = String>) -> String {
    paths.map(|p| quoted(&p)).collect::<Vec<_>>().join(" ")
}

/// Runs a package's check, with `root` before the working directory: the
/// workspace, or nothing for the real folder.
pub fn check(
    session: &Session,
    root: &str,
    workdir: &str,
    check: &str,
    longest: u64,
) -> Result<Checked, String> {
    let command = format!(
        "cd {} && {{ {check}\n}}",
        quoted(&format!("{root}{workdir}"))
    );
    let ran = session
        .exec(&command, CHECK_SEC.min(longest))
        .map_err(|e| e.to_string())?;
    let passed = ran.exit_code == 0 && !ran.timed_out;
    let how = if ran.timed_out {
        "was stopped: it ran too long".to_string()
    } else {
        format!("ended with exit_code={}", ran.exit_code)
    };
    Ok(Checked {
        passed,
        said: format!(
            "The check `{check}` {how}. The end of its output:\n{}",
            tail(ran.output.trim_end(), CHECK_BYTES)
        ),
    })
}

/// The digest and path of every file at or under `paths`, sorted; `root`
/// stands before them on the disk and is left out. A missing path has none.
pub fn sums(session: &Session, root: &str, paths: &[String]) -> Result<String, String> {
    if paths.is_empty() {
        return Ok(String::new());
    }
    let list = words(paths.iter().map(|p| format!("{root}{p}")));
    let out = must(
        session,
        &format!("for f in {list}; do if [ -e \"$f\" ]; then find \"$f\" -type f -exec sha256sum {{}} + ; fi; done | LC_ALL=C sort"),
    )?;
    Ok(if root.is_empty() {
        out
    } else {
        out.replace(&format!("  {root}/"), "  /")
    })
}

/// Every file of the real folder with its size and time of change. A program a
/// package's check runs is not walled in: a write outside the package is seen
/// by reading this before and after.
pub fn state(session: &Session, workdir: &str) -> Result<Vec<String>, String> {
    let command = format!(
        "find {} -path /tmp/packets -prune -o -type f -printf '%p\\t%s %T@\\n' | LC_ALL=C sort",
        quoted(workdir)
    );
    Ok(must(session, &command)?
        .lines()
        .map(str::to_string)
        .collect())
}

/// The files that differ between two readings of [`state`].
pub fn changed(before: &[String], after: &[String]) -> Vec<String> {
    let only = |a: &[String], b: &[String]| -> Vec<String> {
        let there: std::collections::HashSet<&String> = b.iter().collect();
        a.iter()
            .filter(|line| !there.contains(line))
            .map(|line| line.split('\t').next().unwrap_or(line).to_string())
            .collect()
    };
    let mut out = [only(before, after), only(after, before)].concat();
    out.sort();
    out.dedup();
    out
}

/// Makes a package's workspace ready and shows that it can be written and
/// read back: the green check of one agent, before it starts. The files the
/// package owns are copied in; every other file of the working directory is
/// there as a link, so a check finds its inputs. `kept` leaves what an
/// earlier try wrote.
pub fn prepare(
    session: &Session,
    packet: &Packet,
    workdir: &str,
    kept: bool,
) -> Result<(), String> {
    let root = &packet.root;
    let mut command = "set -e".to_string();
    if !kept {
        command.push_str(&format!("; rm -rf {}", quoted(root)));
    }
    command.push_str(&format!(
        "; mkdir -p {} {}",
        quoted(&format!("{root}{workdir}")),
        quoted(&packet.scratch())
    ));
    let mut skipped = String::new();
    for own in &packet.owns {
        let (real, copy) = (quoted(own), quoted(&format!("{root}{own}")));
        command.push_str(&format!(
            "; mkdir -p \"$(dirname {copy})\"; if [ -e {real} ] && [ ! -e {copy} ]; then cp -a {real} {copy}; fi"
        ));
        skipped.push_str(&format!("{real}|{real}/*) continue;; "));
    }
    if !packet.owns.is_empty() {
        let link = format!(
            "R=$1; shift; for f do case \"$f\" in {skipped}esac; t=\"$R$f\"; if [ ! -e \"$t\" ] && [ ! -L \"$t\" ]; then mkdir -p \"$(dirname \"$t\")\"; ln -s \"$f\" \"$t\"; fi; done"
        );
        command.push_str(&format!(
            "; find {} -path /tmp/packets -prune -o ! -type d -exec sh -c {} sh {} {{}} +",
            quoted(workdir),
            quoted(&link),
            quoted(root)
        ));
    }
    must(session, &command)?;
    let probe = format!("{}/.green", packet.scratch());
    session
        .write_file(&probe, packet.name.as_bytes())
        .map_err(|e| e.to_string())?;
    let back = session.read_file(&probe).map_err(|e| e.to_string())?;
    if back.bytes != packet.name.as_bytes() {
        return Err("what was written to the workspace does not read back".to_string());
    }
    must(session, &format!("rm -f {}", quoted(&probe))).map(|_| ())
}

/// Those of a package's own paths that are missing or empty in its workspace.
pub fn absent(session: &Session, packet: &Packet) -> Result<Vec<String>, String> {
    let placed: Vec<String> = packet.owns.iter().map(|p| packet.place(p)).collect();
    Ok(missing(session, &placed)?
        .iter()
        .map(|p| p.strip_prefix(&packet.root).unwrap_or(p).to_string())
        .collect())
}

/// Puts one certified package in the real folder and runs its check there.
/// If the check fails there, what stood before is put back.
pub fn integrate(
    session: &Session,
    board: &Board,
    name: &str,
    workdir: &str,
    longest: u64,
) -> Result<String, String> {
    let package = board
        .package(name)
        .ok_or_else(|| format!("there is no package {name:?}"))?;
    let State::Certified(signed) = &package.state else {
        return Err(format!(
            "the package {name:?} is not certified by QA; only a certified package goes in the real folder"
        ));
    };
    let root = Packet::root_of(name);
    if sums(session, &root, &package.owns)? != *signed {
        let why = "its files changed after QA signed them".to_string();
        board.move_to(name, State::Returned(vec![why.clone()]))?;
        return Err(format!("the package {name:?} is handed back: {why}"));
    }
    let before = format!("{root}.before");
    let mut into = format!("set -e; rm -rf {}", quoted(&before));
    let mut back = "set -e".to_string();
    for own in &package.owns {
        let real = quoted(own);
        let (new, old) = (
            quoted(&format!("{root}{own}")),
            quoted(&format!("{before}{own}")),
        );
        into.push_str(&format!(
            "; mkdir -p \"$(dirname {real})\" \"$(dirname {old})\"; if [ -e {real} ]; then mv {real} {old}; fi; cp -a {new} {real}"
        ));
        back.push_str(&format!(
            "; rm -rf {real}; if [ -e {old} ]; then mv {old} {real}; fi"
        ));
    }
    let restore = |why: String| -> Result<String, String> {
        must(session, &back).map_err(|e| {
            format!("{why}; and what stood before could not be put back ({e}): it is in {before}")
        })?;
        board.move_to(name, State::Returned(vec![why.clone()]))?;
        Err(format!(
            "the package {name:?} is handed back and what stood before is put back: {why}"
        ))
    };
    if let Err(e) = must(session, &into) {
        return restore(format!("it could not be copied: {e}"));
    }
    match check(session, "", workdir, &package.check, longest) {
        Ok(c) if c.passed => {
            board.move_to(name, State::Integrated)?;
            Ok(format!(
                "The package {name:?} is in the real folder: {}\n{}",
                package.owns.join(", "),
                c.said
            ))
        }
        Ok(c) => restore(format!("in the real folder its check fails. {}", c.said)),
        Err(e) => restore(format!("in the real folder its check could not run: {e}")),
    }
}
