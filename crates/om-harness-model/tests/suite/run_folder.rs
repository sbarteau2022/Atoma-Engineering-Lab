//! The run's folder and the credential a run holds, as `om-loop` the
//! program keeps them, against what the independent review of HARDEN-1
//! showed (2026-12-24, findings HC-1 to HC-6, JW-1 and JW-3): a folder was
//! closed by its mode alone, after the mode had been changed and whatever
//! stood in it; nothing looked at it again; and the token stayed readable in
//! the process's environment.
//!
//! The peer is a conformance fixture, not a model: the test writes the
//! replies.
//!
//! Two things need a second account or root to show. As root the tests make
//! the account's directory (uid 12345). A case that can be shown only as
//! root, or only as an ordinary user, says on standard error that it checked
//! nothing otherwise, so a green run is not read as that case having passed
//! (`scripts/ci/root_tests.sh` runs this file as root).
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried.

use super::common::*;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const OTHER: u32 = 12345;
const ARGS: [&str; 4] = ["--context-window", "8192", "--token-ceiling", "100000"];

/// The record line of a folder that a command opened and the run closed
/// again, and of a folder that stood open before the run (second review,
/// finding HV2-5).
const OPENED: &str = "run-folder: a command changed its mode during the run; closed again at the end (mode 0700). Other accounts could read what it held if that mode let them.\n";
const STOOD_OPEN: &str = "run-folder: stood open to other accounts before this run and was closed at its start (mode 0700); an account that had it open then can still read what it held\n";

/// The `run-folder:` lines of a record, each with its line feed.
fn folder_lines(text: &str) -> Vec<String> {
    text.lines()
        .filter(|l| l.starts_with("run-folder:"))
        .map(|l| format!("{l}\n"))
        .collect()
}

fn run_txt(out: &Path) -> String {
    std::fs::read_to_string(out.join("run.txt"))
        .unwrap_or_else(|e| panic!("{}: no run.txt: {e}", out.display()))
}

fn stderr(result: &Output) -> String {
    String::from_utf8_lossy(&result.stderr).into_owned()
}

fn root() -> bool {
    om_private::user() == Some(0)
}

fn mode(path: &Path) -> u32 {
    std::fs::symlink_metadata(path).unwrap().mode() & 0o7777
}

fn set(path: &Path, to: u32) {
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(to)).unwrap();
}

fn shell(script: &str) -> String {
    format!(
        "call\tc1\tshell\t{}",
        serde_json::json!({ "script": script })
    )
}

/// How many requests reached the peer.
fn arrived(peer: &Peer) -> usize {
    std::fs::read_dir(peer.dir.path().join("requests"))
        .unwrap()
        .count()
}

/// Every file under `dir`, links not followed.
fn files(dir: &Path) -> Vec<PathBuf> {
    let (mut found, mut dirs) = (Vec::new(), vec![dir.to_path_buf()]);
    while let Some(d) = dirs.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let path = entry.unwrap().path();
            let kind = std::fs::symlink_metadata(&path).unwrap().file_type();
            if kind.is_dir() {
                dirs.push(path);
            } else if kind.is_file() {
                found.push(path);
            }
        }
    }
    found
}

/// The files under `dir` that hold `needle`.
fn holding(dir: &Path, needle: &str) -> Vec<PathBuf> {
    files(dir)
        .into_iter()
        .filter(|f| {
            let bytes = std::fs::read(f).unwrap();
            bytes.windows(needle.len()).any(|w| w == needle.as_bytes())
        })
        .collect()
}

/// A directory inside `/dev` of this system.
const IN_DEV: &str = if MAC { "/dev/fd" } else { "/dev/pts" };

/// The options that give the jail the run's folder `out`, where its commands
/// need that to change a mode ([`may_chmod`]). A granted path has to be there
/// when the run starts: it is made as the run makes it.
fn given(out: &Path) -> Vec<&str> {
    let options = may_chmod(out);
    if !options.is_empty() && !out.exists() {
        std::fs::create_dir(out).unwrap();
        set(out, 0o700);
    }
    options
}

/// [`ARGS`] and then `more`.
fn with<'a>(more: &[&'a str]) -> Vec<&'a str> {
    [&ARGS[..], more].concat()
}

/// A run that must be refused before anything is sent, with `wants` in what
/// it says.
fn refused_unsent(out: &Path, task: &Path, wants: &str) -> String {
    let peer = Peer::start(&["finish-call"]);
    let said = refused(&record(&peer, out, task, &ARGS), 1);
    assert!(said.contains(wants), "wants {wants:?} in: {said}");
    assert_eq!(arrived(&peer), 0, "a refused run reached the endpoint");
    said
}

/// Review findings HC-1 and HC-6: the folder is closed while the run is
/// going, not after it. The model's command reads the folder's mode from
/// inside the run, and what it printed is what the model was sent. (The
/// first form of this check read the mode after the run had ended, so a
/// build that closed the folder last would have passed it.)
#[test]
fn the_run_folder_is_closed_before_a_command_of_the_run_looks_at_it() {
    let dir = TempDir::new("folder-during");
    let (made, found) = (dir.path().join("made"), dir.path().join("found"));
    std::fs::create_dir(&found).unwrap();
    set(&found, 0o755);
    for out in [&made, &found] {
        let peer = Peer::start(&[
            &shell(&format!("echo mode=$({})", stat_mode(".."))),
            "finish-call",
        ]);
        ok(&record(&peer, out, &task_file(&dir), &ARGS));
        let told = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
        assert!(told.contains("mode=700"), "{}: {told}", out.display());
        assert_eq!(mode(out), 0o700);
        assert_eq!(
            std::fs::metadata(out).unwrap().uid(),
            om_private::user().unwrap()
        );
        // An ordinary run's record says nothing of its folder. Second
        // review, finding HV2-5: a folder that stood open before the run is
        // another matter; its record says so, in one line.
        let lines = folder_lines(&run_txt(out));
        if out == &found {
            assert_eq!(lines, [STOOD_OPEN]);
        } else {
            assert_eq!(lines, Vec::<String>::new());
        }
    }
}

/// Review findings HC-1 and HC-4. What a run does not take as its folder,
/// each refused by name before anything is sent, and each left exactly as it
/// was: a link at the name; a folder that holds a link where the run would
/// write its transcript or its store (the prompts went where the link
/// pointed); a name of the run's that is a link to nowhere; a folder that
/// holds an earlier run, whose mode a refused run used to change; and a
/// shared (sticky) folder, which a run used to close to the accounts that
/// share it and then run in.
#[test]
fn a_folder_a_run_may_not_use_is_refused_and_left_as_it_was() {
    let dir = TempDir::new("folder-refused");
    let task = task_file(&dir);
    let elsewhere = dir.path().join("elsewhere");
    std::fs::create_dir(&elsewhere).unwrap();
    let fresh = |name: &str| {
        let out = dir.path().join(name);
        std::fs::create_dir(&out).unwrap();
        set(&out, 0o755);
        out
    };
    let link = |to: &Path, at: &Path| std::os::unix::fs::symlink(to, at).unwrap();

    // A link at the folder's own name.
    let real = fresh("real");
    let named = dir.path().join("named");
    link(&real, &named);
    refused_unsent(&named, &task, "the name is a link");
    assert_eq!(mode(&real), 0o755);
    assert_eq!(std::fs::read_dir(&real).unwrap().count(), 0);

    // A link inside it, at a name the run writes through.
    for name in ["transcript", "store", "work", "plan"] {
        let out = fresh(&format!("holds-{name}"));
        let target = elsewhere.join(name);
        std::fs::create_dir(&target).unwrap();
        link(&target, &out.join(name));
        let said = refused_unsent(&out, &task, "the name is a link");
        assert!(said.contains(&format!("holds-{name}/{name}")), "{said}");
        assert_eq!(
            mode(&out),
            0o755,
            "{name}: a refused run changed the folder"
        );
        assert_eq!(std::fs::read_dir(&target).unwrap().count(), 0, "{name}");
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 1, "{name}");
    }

    // A file of the run's own that is a link to nowhere: writing it would
    // make the file where the link points.
    let out = fresh("dangling");
    link(&elsewhere.join("run-txt"), &out.join("run.txt"));
    refused_unsent(&out, &task, "already holds run.txt; use an empty directory");
    assert!(!elsewhere.join("run-txt").exists());
    assert_eq!(mode(&out), 0o755);

    // An earlier run's folder stays as that run left it.
    let out = fresh("earlier");
    std::fs::write(out.join("run.txt"), "outcome: Finished\n").unwrap();
    refused_unsent(&out, &task, "already holds run.txt; use an empty directory");
    assert_eq!(
        mode(&out),
        0o755,
        "a refused run closed an earlier run's folder"
    );
    assert_eq!(std::fs::read_dir(&out).unwrap().count(), 1);

    // A shared folder is not taken from the accounts that share it.
    let out = fresh("shared");
    set(&out, 0o1777);
    refused_unsent(&out, &task, "its sticky bit is set");
    assert_eq!(mode(&out), 0o1777);
    assert_eq!(std::fs::read_dir(&out).unwrap().count(), 0);
}

/// Review finding HC-1, the case only root can make: a folder of another
/// account, whatever its mode (a 0700 one passed the check of the mode
/// alone, and its owner read the prompts), and a folder of this account's
/// that holds another account's directory where the run would write.
#[test]
fn as_root_a_folder_or_an_entry_of_another_account_is_refused() {
    if !root() {
        eprintln!(
            "NOT CHECKED (not root): a run folder of another account is refused. Run this test \
             as root to check it (scripts/ci/root_tests.sh)."
        );
        return;
    }
    let dir = TempDir::new("folder-other");
    let task = task_file(&dir);
    let hand = |path: &Path| std::os::unix::fs::chown(path, Some(OTHER), Some(OTHER)).unwrap();
    for other_mode in [0o700, 0o777] {
        let out = dir.path().join(format!("theirs-{other_mode:o}"));
        std::fs::create_dir(&out).unwrap();
        hand(&out);
        set(&out, other_mode);
        refused_unsent(&out, &task, "belongs to another account");
        assert_eq!(mode(&out), other_mode);
        assert_eq!(std::fs::metadata(&out).unwrap().uid(), OTHER);
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 0);
    }
    let out = dir.path().join("ours");
    std::fs::create_dir_all(out.join("transcript")).unwrap();
    hand(&out.join("transcript"));
    let said = refused_unsent(&out, &task, "belongs to another account");
    assert!(said.contains("ours/transcript"), "{said}");
    assert_eq!(
        std::fs::read_dir(out.join("transcript")).unwrap().count(),
        0
    );
}

/// Review findings HC-5 and JW-3. The jail does not govern a file's mode, so
/// one command of the model opens the run's folder again. The run closes it
/// when it ends and its record says that it stood open; the run itself is
/// whole.
#[test]
fn a_command_that_opens_the_run_folder_is_undone_and_the_record_says_so() {
    let dir = TempDir::new("folder-reopened");
    let opens = shell(&format!(
        "chmod 755 ..; echo rc=$? mode=$({})",
        stat_mode("..")
    ));
    // A Mac's jail takes a change of mode for a write: with the folder not
    // given to it, the command is refused and the folder never stood open.
    if MAC {
        let kept = dir.path().join("kept");
        let peer = Peer::start(&[&opens, "finish-call"]);
        ok(&record(&peer, &kept, &task_file(&dir), &ARGS));
        let told = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
        assert!(told.contains("rc=1 mode=700"), "{told}");
        assert_eq!(folder_lines(&run_txt(&kept)), Vec::<String>::new());
    }
    let out = dir.path().join("run");
    let grant = given(&out);
    let peer = Peer::start(&[&opens, "finish-call"]);
    ok(&record(&peer, &out, &task_file(&dir), &with(&grant)));
    // The control: the command did open it. Without this the test would
    // pass on a system where the jail had refused the chmod.
    let told = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
    assert!(told.contains("rc=0 mode=755"), "{told}");
    assert_eq!(mode(&out), 0o700, "the folder was left open");
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(
        text.contains("run-folder: a command changed its mode during the run; closed again at the end (mode 0700)."),
        "{text}"
    );
    assert!(text.contains("replay: the same chain\n"), "{text}");
}

/// Second review, finding HV2-3. The end check took a folder with the
/// sticky bit set for a shared directory and refused it, so `chmod 1777 ..`
/// left the run's folder open to every account with the record saying "NOT
/// closed". The folder is the run's own, and it is closed again whatever a
/// command did to its mode: the sticky bit, or the owner's own rights taken
/// away (`chmod 077 ..`).
#[test]
fn a_sticky_bit_or_the_owner_s_rights_taken_away_is_undone_like_any_other_mode() {
    let dir = TempDir::new("folder-sticky");
    let task = task_file(&dir);

    let out = dir.path().join("sticky");
    let grant = given(&out);
    let opens = format!("chmod 1777 ..; echo rc=$? mode=$({})", stat_mode(".."));
    let peer = Peer::start(&[&shell(&opens), "finish-call"]);
    ok(&record(&peer, &out, &task, &with(&grant)));
    // The control: the command did set it.
    let told = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
    assert!(told.contains("rc=0 mode=1777"), "{told}");
    assert_eq!(mode(&out), 0o700, "the folder was left open");
    let text = run_txt(&out);
    assert_eq!(folder_lines(&text), [OPENED], "{text}");
    assert!(text.contains("replay: the same chain\n"), "{text}");

    // The owner's own rights taken away. An ordinary user's run cannot write
    // its store through such a folder, so its loop ends in an error, and the
    // record of that error is written once the folder is closed again; root
    // writes whatever the mode says, and its run is whole.
    let out = dir.path().join("ownerless");
    let grant = given(&out);
    let peer = Peer::start(&[&shell("chmod 077 ..; echo rc=$?"), "finish-call"]);
    let result = record(&peer, &out, &task, &with(&grant));
    assert_eq!(mode(&out), 0o700, "the folder was left open");
    let text = run_txt(&out);
    assert_eq!(folder_lines(&text), [OPENED], "{text}");
    // Review of the second round's fixes, finding H4-10: each run takes one
    // of the two branches, and says which one it did not check.
    if root() {
        ok(&result);
        eprintln!(
            "NOT CHECKED (root): an ordinary user's run whose command took the owner's rights \
             from the run's folder (chmod 077 ..) ends its loop in an error, and the record of \
             that error is written once the folder is closed again. Root writes whatever the \
             mode says, so its run is whole; run this test as an ordinary user to check it."
        );
    } else {
        let said = refused(&result, 1);
        assert!(said.contains("the loop could not finish: "), "{said}");
        assert!(text.starts_with("outcome: none "), "{text}");
        eprintln!(
            "NOT CHECKED (not root): root's run whose command took the owner's rights from the \
             run's folder (chmod 077 ..) is whole, because root writes whatever the mode says. \
             Run this test as root to check it (scripts/ci/root_tests.sh)."
        );
    }
}

const CLOSED_NAME_LOST: &str = "om-loop: the run's folder is closed to other accounts, but its name is not safe to use (see run.txt): ";

/// Final review, J-12. One command opened the run's folder and took the
/// owner's right to enter the directory above it, so the end of the run could
/// not look at the folder by its name and left it open to every account. The
/// run holds its folder from the start, closes it through what it holds, says
/// that its name is lost, and ends in an error.
///
/// And its record is written by the same hold, into the folder and not to
/// whatever stands at the name: an ordinary user, who may not enter the way,
/// had no record at all. A run whose loop ended well says last that the
/// folder is closed (it said that it was not).
#[test]
fn a_run_folder_whose_name_a_command_took_away_is_closed_all_the_same() {
    let dir = TempDir::new("folder-name-taken");
    let task = task_file(&dir);
    let above = dir.path().join("above");
    std::fs::create_dir(&above).unwrap();
    set(&above, 0o700);
    let out = above.join("run");
    let peer = Peer::start(&[
        &shell("chmod 777 .. && chmod 077 ../..; echo rc=$?"),
        "finish-call",
    ]);
    let flags = [&ARGS[..], &may_chmod(&above)].concat();
    let result = record(&peer, &out, &task, &flags);
    assert_eq!(mode(&above), 0o077, "the case was not made");
    set(&above, 0o700);
    assert_eq!(mode(&out), 0o700, "the folder was left open");
    let said = refused(&result, 1);
    let lost =
        "run-folder: closed to other accounts (mode 0700), but its name is not safe to use: ";
    assert!(!said.contains("is not closed"), "{said}");
    // A limit of macOS: it asks for the right to enter the folders above
    // even of the path that names a held folder by its inode. There an
    // ordinary user's run, shut out of the folder above, has no way left to
    // its own: it writes no record and says so.
    let no_way = MAC && !root();
    if no_way {
        assert!(said.contains(&format!("om-loop: {OPENED}")), "{said}");
        assert!(said.contains(&format!("om-loop: {lost}")), "{said}");
        assert!(
            said.contains("nothing more is written into the folder ")
                && said.contains("and this system gives no other way to it: "),
            "{said}"
        );
        assert!(!out.join("run.txt").exists(), "{said}");
        assert!(!out.join("transcript.sha256").exists(), "{said}");
    } else {
        let text = std::fs::read_to_string(out.join("run.txt"))
            .unwrap_or_else(|e| panic!("no run.txt ({e}), and the run said: {said}"));
        let lines = folder_lines(&text);
        assert!(lines.len() == 2 && lines[0] == OPENED, "{text}");
        assert!(lines[1].starts_with(lost), "{text}");
        assert!(out.join("transcript.sha256").is_file());
    }
    if root() {
        assert!(said.contains(CLOSED_NAME_LOST), "{said}");
        eprintln!(
            "NOT CHECKED (root): an ordinary user's run ends its loop in an error when it may \
             not enter the way to its store, and writes the record of that error into the folder \
             all the same. Root enters whatever the mode says. Run this test as an ordinary user \
             to check it."
        );
    } else if !no_way {
        assert!(said.contains("the loop could not finish: "), "{said}");
        let text = run_txt(&out);
        assert!(text.starts_with("outcome: none (the loop ended"), "{text}");
    }

    // Another directory put at the name (a shell with no jail). The store is
    // reached by the name, so the loop ends in an error; the record goes to
    // the folder that was moved, and nothing to the other one.
    let out = above.join("moved");
    let peer = Peer::start(&[
        &shell("cd ../.. && chmod 755 moved && mv moved away && mkdir moved; echo rc=$?"),
        "finish-call",
    ]);
    let more: Vec<&str> = ARGS.iter().copied().chain(["--unjailed-shell"]).collect();
    let result = record(&peer, &out, &task, &more);
    let said = refused(&result, 1);
    assert!(said.contains("the loop could not finish: "), "{said}");
    assert!(!said.contains("is not closed"), "{said}");
    let text = run_txt(&above.join("away"));
    let lines = folder_lines(&text);
    assert!(
        lines.len() == 2 && lines[0] == OPENED && lines[1].starts_with(lost),
        "{text}"
    );
    assert!(lines[1].contains("holds another directory"), "{text}");
    assert_eq!(files(&out), Vec::<PathBuf>::new());
    assert_eq!([mode(&above.join("away")), mode(&out)], [0o700; 2]);

    // The same with the store copied into the one at the name: the loop ends
    // well, and the record of a finished run still goes to the folder that
    // was moved.
    let (out, away) = (above.join("copied"), above.join("gone"));
    let peer = Peer::start(&[
        &shell("cd ../.. && mv copied gone && mkdir copied && cp -a gone/store copied; echo rc=$?"),
        "finish-call",
    ]);
    let result = record(&peer, &out, &task, &more);
    let said = refused(&result, 1);
    assert!(!said.contains("the loop could not finish: "), "{said}");
    assert!(!said.contains("is not closed"), "{said}");
    let text = run_txt(&away);
    assert!(text.starts_with("outcome: Finished\n"), "{text}");
    let lines = folder_lines(&text);
    assert!(lines.len() == 1 && lines[0].starts_with(lost), "{text}");
    assert!(away.join("transcript.sha256").is_file());
    let store = out.join("store");
    let by_name = files(&out);
    assert!(by_name.iter().all(|f| f.starts_with(&store)), "{by_name:?}");
    assert_eq!([mode(&away), mode(&out)], [0o700; 2]);

    // The control: the same run with the directory above left alone is whole.
    let out = above.join("control");
    let grant = given(&out);
    let peer = Peer::start(&[&shell("chmod 777 ..; echo rc=$?"), "finish-call"]);
    ok(&record(&peer, &out, &task, &with(&grant)));
    assert_eq!(folder_lines(&run_txt(&out)), [OPENED]);
}

/// Second review, finding HV2-1. A run that left in an error after its loop
/// had ended never reached the end check: `chmod 555 ..` made the write of
/// the checksum list fail for an ordinary user, the run left through that
/// error, and the folder stayed open to every account with no `run.txt` in
/// it. The folder is now closed right after the loop, before the first write
/// that follows it, so that run is whole; and a run that still leaves in an
/// error has its folder closed and a short record written on the way out.
#[test]
fn a_run_that_leaves_in_an_error_after_its_loop_closes_its_folder_and_leaves_a_record() {
    let dir = TempDir::new("folder-error-exit");
    let task = task_file(&dir);

    // The owner's right to write taken from the folder: the close gives it
    // back before the transcript and the record are written.
    let out = dir.path().join("read-only");
    let grant = given(&out);
    let opens = format!("chmod 555 ..; echo rc=$? mode=$({})", stat_mode(".."));
    let peer = Peer::start(&[&shell(&opens), "finish-call"]);
    ok(&record(&peer, &out, &task, &with(&grant)));
    let told = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
    assert!(told.contains("rc=0 mode=555"), "{told}");
    assert_eq!(mode(&out), 0o700, "the folder was left open");
    let text = run_txt(&out);
    assert!(text.starts_with("outcome: Finished\n"), "{text}");
    assert_eq!(folder_lines(&text), [OPENED], "{text}");
    assert!(out.join("transcript.sha256").is_file());

    // A write after the loop that fails whoever runs it: the command opens
    // the folder and puts a file where the transcript's directory was (the
    // operator gave the jail the folder to write). The run leaves in that
    // error. Its folder is closed, the line is on standard error, and the
    // short record carries the error, the jail's paths, who can read the
    // token and the folder's line.
    let out = dir.path().join("no-transcript");
    std::fs::create_dir(&out).unwrap();
    set(&out, 0o700);
    let out = std::fs::canonicalize(&out).unwrap();
    let peer = Peer::start(&[
        &shell("chmod 755 .. && rmdir ../transcript && : > ../transcript; echo rc=$?"),
        "finish-call",
    ]);
    let result = with_key(
        &peer,
        &peer.base(),
        &out,
        &task,
        "sk-review-5566778899",
        &["--shell-write", out.to_str().unwrap()],
    );
    let said = refused(&result, 1);
    let told = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
    assert!(told.contains("rc=0"), "{told}");
    let wrote = format!(
        "cannot write {}: ",
        out.join("transcript/001-request.json").display()
    );
    assert!(said.contains(&wrote), "{said}");
    assert!(said.contains(&format!("om-loop: {OPENED}")), "{said}");
    // The error is the last thing said: a dispatcher reads that line.
    assert!(
        said.lines()
            .last()
            .unwrap()
            .starts_with(&format!("om-loop: {wrote}")),
        "{said}"
    );
    assert_eq!(mode(&out), 0o700, "the folder was left open");
    let text = run_txt(&out);
    let mut lines = text.lines();
    assert_eq!(
        lines.next(),
        Some("outcome: none (the run ended in an error before its record was written)")
    );
    assert!(
        lines
            .next()
            .unwrap()
            .starts_with(&format!("error: {wrote}")),
        "{text}"
    );
    let grants = format!(
        "shell-grants: read=[] write=[{:?}] (",
        out.display().to_string()
    );
    assert!(lines.next().unwrap().starts_with(&grants), "{text}");
    let next = lines.next().unwrap();
    assert!(next.starts_with("control-files: "), "{text}");
    assert!(
        lines
            .next()
            .unwrap()
            .starts_with("credential-reach: --api-key-env OM_T_KEY: held by a process "),
        "{text}"
    );
    assert_eq!(lines.next(), Some(OPENED.trim_end()), "{text}");
    assert_eq!(lines.next(), None, "{text}");
    assert!(!text.contains("log_head:"), "{text}");

    // The same error with the folder left as it was: the short record says
    // nothing of the folder, and nothing of it is on standard error. An
    // ordinary user's write into a directory it may not write fails; root's
    // does not, so root's run is whole.
    let out = dir.path().join("closed-transcript");
    let grant = given(&out);
    let peer = Peer::start(&[&shell("chmod 555 ../transcript; echo rc=$?"), "finish-call"]);
    let result = record(&peer, &out, &task, &with(&grant));
    assert_eq!(mode(&out), 0o700);
    if root() {
        ok(&result);
        eprintln!(
            "NOT CHECKED (root): a run that leaves in an error with its folder untouched writes \
             a short record with no run-folder line. Root writes into a directory whatever its \
             mode; run this test as an ordinary user to check it."
        );
    } else {
        let said = refused(&result, 1);
        assert!(said.contains("cannot write "), "{said}");
        assert!(!said.contains("run-folder:"), "{said}");
        let text = run_txt(&out);
        assert!(
            text.starts_with(
                "outcome: none (the run ended in an error before its record was written)\nerror: cannot write "
            ),
            "{text}"
        );
        // macOS: the run was given its folder, to change its mode, and the
        // record names the grant and what stays closed in it.
        assert_eq!(text.lines().count(), if MAC { 4 } else { 2 }, "{text}");
        if MAC {
            assert!(text.contains("\nshell-grants: read=[] write=["), "{text}");
            assert!(text.contains("\ncontrol-files: kept "), "{text}");
        }
    }

    // The control: a run whose command changes nothing ends as it did, with
    // no word of an error or of its folder.
    let out = dir.path().join("harmless");
    let peer = Peer::start(&[&shell("true; echo rc=$?"), "finish-call"]);
    let result = record(&peer, &out, &task, &ARGS);
    ok(&result);
    let text = run_txt(&out);
    assert!(text.starts_with("outcome: Finished\n"), "{text}");
    assert!(
        !text.contains("run-folder:") && !text.contains("error:"),
        "{text}"
    );
    assert!(
        !stderr(&result).contains("run-folder:"),
        "{}",
        stderr(&result)
    );
    // Its record has the lines such a run's record had before the second
    // review and no other, in their order: a run that needs none of the new
    // lines writes none, so a recorded run still reads the same.
    let keys: Vec<&str> = text.lines().map(|l| l.split(':').next().unwrap()).collect();
    assert_eq!(
        keys,
        [
            "outcome",
            "turns",
            "tool_calls",
            "untyped_calls",
            "tokens_reported",
            "http_exchanges",
            "log_head",
            "times_head",
            // Packet ENERGY-1: every run keeps an energy log, as it keeps
            // a times log.
            "energy_head",
            "plan_digest",
            "lane",
            "replay",
            "shell-confinement",
            "wall_millis",
            "model_call_limit_millis",
            "summary_grace_millis",
            "summary_call_limit_millis",
            "longest_run_millis",
            "frontier",
            "summary (FinishClaim)",
            "failed_attempts",
            "faults",
        ],
        "{text}"
    );
}

/// The record line of a folder that was opened again after the end check
/// (review of the second round's fixes, finding H4-6).
const OPENED_AGAIN: &str = "run-folder: its mode was changed again after the run's loop, while its record was written; closed again (mode 0700). Other accounts could read what it held if that mode let them.\n";

/// A run that is waited for at most two minutes. A run still going then is
/// stopped and the test fails, so a fault that leaves the run waiting does
/// not hang the suite. What the run prints is short and fits its pipes.
fn record_within_two_minutes(peer: &Peer, out: &Path, task: &Path, extra: &[&str]) -> Output {
    let mut run = Command::new(recorder_path())
        .args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(out)
        .args(extra)
        .arg(task)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("the recorder did not start");
    let limit = std::time::Instant::now() + std::time::Duration::from_secs(120);
    while run.try_wait().unwrap().is_none() {
        if std::time::Instant::now() > limit {
            run.kill().unwrap();
            run.wait().unwrap();
            panic!("the run was still going after two minutes and was stopped");
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    run.wait_with_output().unwrap()
}

/// Review of the second round's fixes, finding H4-6. The run's end check
/// stands right after the loop, before the transcript and the record are
/// written. A process that outlives the loop opened the folder after that
/// check, and the record said nothing while the folder stayed open. The run
/// now looks a
/// second time right before `run.txt` is written, on each of its three ways
/// to a record: the folder is closed and the record has one more line.
///
/// The order does not depend on time. The command makes two named pipes
/// where the run writes the first exchange of its transcript, which is
/// after the end check. Another process of this account, which the test
/// starts and no end of a call reaches, reads the first pipe, and that read
/// begins only when the run writes there. Then it opens the folder, and only
/// then reads the second pipe; the run's write to that one waits for its
/// reader, so the folder is open before the run goes on. The control is the
/// same run with no such process.
#[test]
fn a_folder_opened_after_the_end_check_is_closed_again_before_the_record_is_written() {
    let dir = TempDir::new("folder-after-check");
    let task = task_file(&dir);
    let flags = [&ARGS[..], &["--unjailed-shell"]].concat();

    let out = dir.path().join("control");
    let peer = Peer::start(&[&shell("echo look"), "finish-call"]);
    ok(&record_within_two_minutes(&peer, &out, &task, &flags));
    assert_eq!(folder_lines(&run_txt(&out)), Vec::<String>::new());
    assert_eq!(mode(&out), 0o700);

    let (first, second) = (
        "../transcript/001-request.json",
        "../transcript/001-response.body",
    );
    // The command of each arm: the pipes, and then what sends the run to
    // that record.
    let script = |then: &str| {
        shell(&format!(
            "mkfifo {first} {second} || exit 1; {then}; echo left=$? mode=$({})",
            stat_mode("..")
        ))
    };
    // The other process: it waits for the run's workspace and the second
    // pipe, which is made last. It waits for about a minute and no longer; no
    // program that does so for another is on every system.
    let beside = |out: &Path| {
        let body = format!(
            "n=0; until cd \"$0/work\" 2> /dev/null && [ -p {second} ]; do \
             n=$((n+1)); [ $n -lt 2000 ] || exit 1; sleep 0.02; done; \
             cat {first} > /dev/null; chmod 755 ..; {} > opened; cat {second} > /dev/null",
            stat_mode("..")
        );
        Command::new("sh")
            .args(["-c", &body])
            .arg(out)
            .spawn()
            .unwrap()
    };
    // The control of each arm: the other process did open the folder, and
    // that was after the end check.
    let opened_late = |out: &Path| {
        assert_eq!(
            std::fs::read_to_string(out.join("work/opened")).unwrap(),
            "755\n"
        );
        assert_eq!(mode(out), 0o700, "the folder was left open");
        let text = run_txt(out);
        assert_eq!(folder_lines(&text), [OPENED_AGAIN], "{text}");
        text
    };

    // The record of a run that ended in an outcome.
    let out = dir.path().join("whole");
    let peer = Peer::start(&[&script("true"), "finish-call"]);
    let mut other = beside(&out);
    let result = record_within_two_minutes(&peer, &out, &task, &flags);
    other.wait().unwrap();
    // Packet TAP-ON: every run is timed, so its report reads the transcript,
    // and a pipe left where an exchange belongs is refused by name (exit 4)
    // instead of holding the run; the record stays as written.
    let said = refused(&result, 4);
    assert!(said.contains("not a regular file: it is a pipe"), "{said}");
    let told = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
    assert!(told.contains("left=0 mode=700"), "{told}");
    let text = opened_late(&out);
    assert!(text.contains("replay: the same chain\n"), "{text}");
    assert!(
        !stderr(&result).contains("run-folder"),
        "{}",
        stderr(&result)
    );

    // The record of a run whose loop ended in an error: the command put a
    // file where the run's store was.
    let out = dir.path().join("aborted");
    let peer = Peer::start(&[&script("rm -rf ../store && : > ../store"), "finish-call"]);
    let mut other = beside(&out);
    let result = record_within_two_minutes(&peer, &out, &task, &flags);
    other.wait().unwrap();
    let said = refused(&result, 1);
    assert!(
        said.contains("the loop could not finish: harness.store:"),
        "{said}"
    );
    let text = opened_late(&out);
    assert!(text.starts_with("outcome: none (the loop ended "), "{text}");

    // The short record of a run that left in an error after its loop: the
    // command put a directory where the checksum list is written.
    let out = dir.path().join("left-late");
    let peer = Peer::start(&[&script("mkdir ../transcript.sha256"), "finish-call"]);
    let mut other = beside(&out);
    let result = record_within_two_minutes(&peer, &out, &task, &flags);
    other.wait().unwrap();
    let said = refused(&result, 1);
    assert!(said.contains("transcript.sha256: "), "{said}");
    assert!(
        said.contains(&format!("om-loop: {}", OPENED_AGAIN.trim_end())),
        "{said}"
    );
    let text = opened_late(&out);
    assert!(
        text.starts_with("outcome: none (the run ended in an error before its record "),
        "{text}"
    );
}

/// Second review, finding HV2-5. A folder that stood open to other accounts
/// before the run was closed without a word, and the directories already in
/// it, made while it was open, were left as they were. The record now says
/// that it stood open, each directory standing directly in it is closed with
/// it, and one that cannot be closed (a shared one) refuses the run by name.
/// The control is a folder the run makes: no line.
#[test]
fn a_folder_that_stood_open_before_the_run_is_said_so_and_its_directories_are_closed() {
    let dir = TempDir::new("folder-stood-open");
    let task = task_file(&dir);
    let out = dir.path().join("stood-open");
    std::fs::create_dir_all(out.join("transcript")).unwrap();
    std::fs::create_dir_all(out.join("work/deeper")).unwrap();
    for d in [
        &out,
        &out.join("transcript"),
        &out.join("work"),
        &out.join("work/deeper"),
    ] {
        set(d, 0o755);
    }
    let looks = shell(&format!("echo mode=$({})", stat_mode("..")));
    let peer = Peer::start(&[&looks, "finish-call"]);
    ok(&record(&peer, &out, &task, &ARGS));
    let text = run_txt(&out);
    assert_eq!(folder_lines(&text), [STOOD_OPEN], "{text}");
    for name in ["transcript", "work"] {
        assert_eq!(mode(&out.join(name)), 0o700, "{name}");
    }
    // Only the directories standing directly in the folder: the folder
    // itself is what closes what is deeper.
    assert_eq!(mode(&out.join("work/deeper")), 0o755);

    // The control: a folder the run made.
    let made = dir.path().join("made");
    let peer = Peer::start(&["finish-call"]);
    ok(&record(&peer, &made, &task, &ARGS));
    assert_eq!(folder_lines(&run_txt(&made)), Vec::<String>::new());

    // A directory in it that cannot be closed refuses the run, by name.
    // Review of the second round's fixes, finding H4-3: the refusal comes
    // before any directory in the folder is changed. The first form closed
    // them as the folder listed them, so some of `aaa`, `bbb` and `zzz`
    // were closed by a run that was then refused, and which ones followed
    // the order of the listing. The folder itself is closed first, and
    // the refusal says so.
    let shared = dir.path().join("holds-shared");
    let others = ["aaa", "bbb", "zzz"];
    for name in others {
        std::fs::create_dir_all(shared.join(name)).unwrap();
        set(&shared.join(name), 0o755);
    }
    std::fs::create_dir_all(shared.join("work")).unwrap();
    set(&shared.join("work"), 0o1777);
    set(&shared, 0o755);
    let said = refused_unsent(&shared, &task, "its sticky bit is set");
    assert!(said.contains("holds-shared/work"), "{said}");
    assert!(said.contains("a directory in the run's folder"), "{said}");
    assert!(
        said.trim_end().ends_with(
            "; the folder itself stood open to other accounts and is closed now (mode 0700)"
        ),
        "{said}"
    );
    assert_eq!(mode(&shared), 0o700);
    assert_eq!(mode(&shared.join("work")), 0o1777);
    for name in others {
        assert_eq!(mode(&shared.join(name)), 0o755, "{name}");
    }
    assert!(!shared.join("plan.bin").exists());
}

/// Review of the second round's fixes, finding H4-4. The directories that
/// stand directly in a run's folder were closed on every run, also when the
/// folder had stood closed and no other account could have reached them.
/// A folder that stood at mode 0700 now runs with what it holds left as it
/// is: `notes` keeps its mode, and a `work` that is a shared directory,
/// which refuses a run into a folder that stood open, is not looked at.
/// The record has no run-folder line. The control is the first arm of the
/// test above: there the folder stood open, and `transcript` and `work`
/// are closed.
#[test]
fn a_folder_that_stood_closed_keeps_the_directories_it_holds_as_they_are() {
    let dir = TempDir::new("folder-stood-closed");
    let task = task_file(&dir);
    let out = dir.path().join("stood-closed");
    for (name, to) in [("notes", 0o755), ("work", 0o1777)] {
        std::fs::create_dir_all(out.join(name)).unwrap();
        set(&out.join(name), to);
    }
    set(&out, 0o700);
    let peer = Peer::start(&["finish-call"]);
    ok(&record(&peer, &out, &task, &ARGS));
    assert_eq!(folder_lines(&run_txt(&out)), Vec::<String>::new());
    assert_eq!(mode(&out), 0o700);
    assert_eq!(mode(&out.join("notes")), 0o755);
    assert_eq!(mode(&out.join("work")), 0o1777);
}

/// The options of a run with something beside its folder: `extra`, and the
/// options that name the directory `beside`.
type Beside = for<'a> fn(&[&'a str], &'a Path) -> Vec<&'a str>;

/// `extra` and the options of a coordinated run on the spool `spool`, with
/// no coordinator: the agent `solo`, no wait, orders taken in.
fn with_spool<'a>(extra: &[&'a str], spool: &'a Path) -> Vec<&'a str> {
    let mut all = extra.to_vec();
    all.extend(["--coord-agent", "solo", "--coord-spool"]);
    all.push(spool.to_str().unwrap());
    all.extend(["--coord-wait-ms", "0", "--coord-nudges"]);
    all
}

/// `extra` and the memory at `shard`.
fn with_memory<'a>(extra: &[&'a str], shard: &'a Path) -> Vec<&'a str> {
    let mut all = extra.to_vec();
    all.extend(["--memory", shard.to_str().unwrap()]);
    all
}

/// Second review, finding HV2-6. A run that was refused for its arguments
/// or its environment alone made its folder first and left it: a path the
/// jail does not grant, a key variable that is not set, a token for a host
/// that is not this machine. Each is now refused before the folder: one
/// that was not there is still not there, and one that was is as it was.
/// The control is the same run without the refused option, which makes it.
///
/// Review of the second round's fixes, finding H4-5. The same holds for the
/// two other directories a run makes or changes before its folder: the
/// spool of a coordinated run (`--coord-spool`), which such a refused run
/// made, with the agent's queues in it, or turned from mode 0755 to 0700;
/// and the memory (`--memory`), which was opened first of all. Each case is
/// run again with a spool and with a memory. The control of the spool is
/// the same run with no refused option: it makes the spool closed, and
/// closes one that stood open. A build without the memory store (the
/// default; feature `edge`) refuses every `--memory` run by naming the
/// feature, so there the memory's arm shows the order alone: the case's
/// own refusal comes, not the feature's, and its control is the feature's
/// refusal.
#[test]
fn a_run_refused_for_its_arguments_or_its_environment_leaves_no_folder() {
    let dir = TempDir::new("refused-early");
    let task = task_file(&dir);
    let peer = Peer::start(&["finish-call"; 7]);
    let port = peer.addr.rsplit_once(':').unwrap().1;
    let named = format!("http://localhost:{port}");
    let missing = dir.path().join("not-there");
    let run = |out: &Path, base: &str, extra: &[&str], key: Option<&str>| {
        let mut command = Command::new(recorder_path());
        command
            .args(["--endpoint", base, "--model", "peer-model", "--out"])
            .arg(out)
            .args(ARGS)
            .args(extra)
            .arg(&task)
            .env_remove("OM_T_UNSET");
        if let Some(key) = key {
            command.env("OM_T_KEY", key);
        }
        command.output().expect("the recorder did not start")
    };
    let base = peer.base();
    // A case: its name, the endpoint, the options that refuse the run, the
    // key's value if one is set, and words of the refusal.
    type Case<'a> = (&'a str, &'a str, Vec<&'a str>, Option<&'a str>, &'a str);
    let cases: [Case; 5] = [
        (
            "devices",
            &base,
            vec!["--shell-read", "/dev"],
            None,
            "would open the machine's devices",
        ),
        (
            "plans-devices",
            &base,
            vec!["--work-plans", "--shell-read", IN_DEV],
            None,
            "would open the machine's devices",
        ),
        (
            "no-path",
            &base,
            vec!["--shell-write", missing.to_str().unwrap()],
            None,
            "a path the jail grants does not exist",
        ),
        (
            "no-key",
            &base,
            vec!["--api-key-env", "OM_T_UNSET"],
            None,
            "--api-key-env OM_T_UNSET: ",
        ),
        (
            "token-to-a-name",
            &named,
            vec!["--api-key-env", "OM_T_KEY"],
            Some("sk-review-0011223344"),
            "a bearer token is not sent over plain http to a host that is not this machine",
        ),
    ];
    // Every case is looked at before the test fails, so one run of it names
    // each refusal that comes after the folder.
    let mut wrong = Vec::new();
    for (name, base, extra, key, wants) in &cases {
        // A folder that is not there stays not there.
        let fresh = dir.path().join(format!("fresh-{name}"));
        let said = refused(&run(&fresh, base, extra, *key), 1);
        assert!(said.contains(wants), "{name}: wants {wants:?} in: {said}");
        if std::fs::symlink_metadata(&fresh).is_ok() {
            wrong.push(format!("{name}: the refused run made its folder"));
        }
        // A folder that is there stays as it was: its mode, and empty.
        let stands = dir.path().join(format!("stands-{name}"));
        std::fs::create_dir(&stands).unwrap();
        set(&stands, 0o755);
        let said = refused(&run(&stands, base, extra, *key), 1);
        assert!(said.contains(wants), "{name}: wants {wants:?} in: {said}");
        if mode(&stands) != 0o755 {
            wrong.push(format!(
                "{name}: the refused run closed the folder (mode {:o})",
                mode(&stands)
            ));
        }
        let left = std::fs::read_dir(&stands).unwrap().count();
        if left != 0 {
            wrong.push(format!(
                "{name}: the refused run left {left} entries in the folder"
            ));
        }
        // Finding H4-5: the spool and the memory, each not there and then
        // standing open and empty.
        for (what, option) in [("spool", with_spool as Beside), ("memory", with_memory)] {
            let out = dir.path().join(format!("{what}-run-{name}"));
            let fresh = dir.path().join(format!("{what}-fresh-{name}"));
            let stands = dir.path().join(format!("{what}-stands-{name}"));
            std::fs::create_dir(&stands).unwrap();
            set(&stands, 0o755);
            for beside in [&fresh, &stands] {
                let said = refused(&run(&out, base, &option(extra, beside), *key), 1);
                assert!(
                    said.contains(wants) && !said.contains("--features edge"),
                    "{name} with a {what}: wants {wants:?} in: {said}"
                );
            }
            if std::fs::symlink_metadata(&fresh).is_ok() {
                wrong.push(format!("{name}: the refused run made its {what}"));
            }
            if mode(&stands) != 0o755 {
                wrong.push(format!(
                    "{name}: the refused run closed its {what} (mode {:o})",
                    mode(&stands)
                ));
            }
            let left = std::fs::read_dir(&stands).unwrap().count();
            if left != 0 {
                wrong.push(format!(
                    "{name}: the refused run left {left} entries in its {what}"
                ));
            }
            if std::fs::symlink_metadata(&out).is_ok() {
                wrong.push(format!(
                    "{name} with a {what}: the refused run made its folder"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert_eq!(arrived(&peer), 0, "a refused run reached the endpoint");

    // The controls of the spool: the same run with no refused option makes
    // it closed, and closes one that stood open.
    let made = dir.path().join("spool-made");
    let stood = dir.path().join("spool-stood");
    std::fs::create_dir(&stood).unwrap();
    set(&stood, 0o755);
    for (name, spool) in [
        ("spool-control-made", &made),
        ("spool-control-stood", &stood),
    ] {
        ok(&run(
            &dir.path().join(name),
            &base,
            &with_spool(&[], spool),
            None,
        ));
        assert_eq!(mode(spool), 0o700, "{name}");
        assert!(spool.join("solo").is_dir(), "{name}: the agent's queues");
    }
    // The control of the memory: with the store built in, the same run
    // makes the shard; without it the run is refused for the feature, which
    // is the refusal the cases above did not get to.
    let shard = dir.path().join("memory-made");
    let result = run(
        &dir.path().join("memory-control"),
        &base,
        &with_memory(&[], &shard),
        None,
    );
    if cfg!(feature = "edge") {
        ok(&result);
        assert!(shard.is_dir());
    } else {
        let said = refused(&result, 1);
        assert!(said.contains("--features edge"), "{said}");
        assert!(!shard.exists());
    }

    // The controls. The same run with no refused option makes its folder.
    let out = dir.path().join("control");
    ok(&run(&out, &base, &[], None));
    assert_eq!(mode(&out), 0o700);
    // A path under the folder the run is about to make is not refused for
    // not standing yet: the shell's own jail is built once it does.
    let out = dir.path().join("grants-its-own");
    let own = out.join("work");
    ok(&run(
        &out,
        &base,
        &["--shell-read", own.to_str().unwrap()],
        None,
    ));
    let text = run_txt(&out);
    assert!(
        text.contains(&format!(
            "shell-grants: read=[{:?}] write=[] (",
            own.display().to_string()
        )),
        "{text}"
    );
    // The same when the folder and the path are written by two names of one
    // directory, a link above the folder (a home or a temporary directory is
    // often one): the path is under the folder the run makes whichever name
    // each was given by. Before, the check compared the names as written and
    // refused such a run, which the shell's own jail accepts.
    let real = dir.path().join("real");
    std::fs::create_dir(&real).unwrap();
    set(&real, 0o700);
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    for (name, out, own) in [
        ("folder-by-the-link", link.join("a"), real.join("a/work")),
        ("path-by-the-link", real.join("b"), link.join("b/work")),
    ] {
        let result = run(&out, &base, &["--shell-read", own.to_str().unwrap()], None);
        assert!(
            result.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let text = run_txt(&out);
        assert!(
            text.contains(&format!(
                "shell-grants: read=[{:?}] write=[] (",
                own.display().to_string()
            )),
            "{name}: {text}"
        );
    }
}

/// Second review, finding HV2-10. The rule that every name in the run's
/// folder is this account's own and no link looks at the direct entries
/// only, and the refusal says so. The control shows the limit is what the
/// words say: a link deeper in the folder does not refuse the run.
#[test]
fn the_rule_of_the_folder_s_names_is_about_its_direct_entries_and_says_so() {
    let dir = TempDir::new("folder-direct");
    let task = task_file(&dir);
    let elsewhere = dir.path().join("elsewhere");
    std::fs::create_dir(&elsewhere).unwrap();

    let direct = dir.path().join("direct");
    std::fs::create_dir(&direct).unwrap();
    std::os::unix::fs::symlink(&elsewhere, direct.join("store")).unwrap();
    let said = refused_unsent(&direct, &task, "the name is a link");
    assert!(
        said.contains("the direct entries only are looked at, not what stands inside them"),
        "{said}"
    );

    let deeper = dir.path().join("deeper");
    std::fs::create_dir_all(deeper.join("work/sub")).unwrap();
    std::os::unix::fs::symlink(&elsewhere, deeper.join("work/sub/link")).unwrap();
    let peer = Peer::start(&["finish-call"]);
    ok(&record(&peer, &deeper, &task, &ARGS));
    assert!(deeper.join("work/sub/link").is_symlink());
    assert_eq!(std::fs::read_dir(&elsewhere).unwrap().count(), 0);
}

/// Second review, finding HV2-11. The record of a run that starts an MCP
/// server said "the jailed shell writes its working directory" for every
/// run. A run whose shell has a jail keeps that line byte for byte; a run
/// whose shell has none, and a run with no shell, say that there is no
/// jailed shell.
#[test]
fn the_record_of_an_mcp_server_speaks_of_a_jailed_shell_only_when_the_run_has_one() {
    let server = mcp_server_path();
    let digest = om_harness_mcp::file_sha256(&server).unwrap().to_string();
    let dir = TempDir::new("mcp-line");
    let task = task_file(&dir);
    let mcp = [
        "--mcp-server",
        server.to_str().unwrap(),
        "--mcp-server-sha256",
        &digest,
        "--mcp-tool",
        "echo",
    ];
    for (name, flags, wants) in [
        (
            "jailed",
            &[][..],
            "mcp-confinement: os=none cwd=work (the server runs outside the shell's jail, as this user, with the network; the jailed shell writes its working directory)",
        ),
        (
            "unjailed",
            &["--unjailed-shell"][..],
            "mcp-confinement: os=none cwd=work (the server runs with no jail, as this user, with the network; there is no jailed shell in this run: its shell has no jail either (--unjailed-shell) and writes the same working directory)",
        ),
        (
            "no-shell",
            &["--no-executor"][..],
            "mcp-confinement: os=none cwd=work (the server runs with no jail, as this user, with the network; there is no jailed shell in this run: it has no shell tool)",
        ),
    ] {
        let peer = Peer::start(&["finish-call"]);
        let out = dir.path().join(name);
        ok(&record(&peer, &out, &task, &[&ARGS[..], &mcp, flags].concat()));
        let text = run_txt(&out);
        let lines: Vec<&str> = text
            .lines()
            .filter(|l| l.starts_with("mcp-confinement:"))
            .collect();
        assert_eq!(lines, [wants], "{name}");
        // The shell's own line agrees with it.
        assert_eq!(
            text.contains(&format!(
            "shell-confinement: plan-arguments=unconfined {}",
            jail_words("")
        )),
            name == "jailed",
            "{name}: {text}"
        );
    }
}

fn with_key(peer: &Peer, base: &str, out: &Path, task: &Path, key: &str, extra: &[&str]) -> Output {
    let _ = peer;
    names_no_proxy(&mut Command::new(recorder_path()))
        .args(["--endpoint", base, "--model", "peer-model", "--out"])
        .arg(out)
        .args(ARGS)
        .args(["--api-key-env", "OM_T_KEY"])
        .args(extra)
        .arg(task)
        .env("OM_T_KEY", key)
        .output()
        .expect("the recorder did not start")
}

/// A process that holds `OM_T_KEY` from its start, waits for one line on
/// its standard input (the endpoint) and then starts the recorder as its
/// child with that endpoint: the shell an operator starts `om-loop` from.
/// The variable is in its environment as the kernel shows it
/// (`/proc/PID/environ`), which a variable set later in a running process
/// is not, so the test process itself cannot stand for it.
fn launcher(out: &Path, task: &Path, key: &str, extra: &[&str]) -> std::process::Child {
    Command::new("/bin/sh")
        .args([
            "-c",
            r#"read -r base; "$@" --endpoint "$base"; exit $?"#,
            "launcher",
        ])
        .arg(recorder_path())
        .args(["--model", "peer-model", "--out"])
        .arg(out)
        .args(ARGS)
        .args(["--api-key-env", "OM_T_KEY"])
        .args(extra)
        .arg(task)
        .env("OM_T_KEY", key)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("the launcher did not start")
}

/// Review finding HC-3. The token is in the recorder's environment for the
/// whole run, and what the run starts with no jail is a process of the same
/// user. One script asks the kernel for the recorder's environment, under
/// the default jail and with no jail at all.
///
/// - In the default jail it is refused, as root and as an ordinary user. The
///   jail refuses it whether or not the recorder hid itself, so this arm
///   does not show the hide call (second review, finding TS-12).
/// - With no jail (`--unjailed-shell`, which stands here for the gate's
///   command and the MCP server: an unjailed child of the recorder) an
///   ordinary user's command is refused, because the recorder is not
///   dumpable; before, it read the token, which was then stored and sent.
///   This arm alone shows the hide call.
/// - As root with no jail the command reads it. That is the limit the record
///   states: the run warns at its start and names the reader in `run.txt`.
///
/// "Refused" is the status of a file that could not be opened (`grep`: 2).
/// The status of a file that was read and held nothing (1) is not taken for
/// it (finding TS-12).
///
/// Second review, finding HV2-2. The recorder cannot hide the process that
/// started it, and the variable is in that one's environment too. An
/// ordinary user's command with no jail reads it there, so such a run names
/// the command as a reader in `run.txt` and warns at its start; the default
/// jail refuses the same command, and its line is the one of before.
///
/// Finding H4-9: each of these commands first reads the same process's
/// `/proc/PID/status`, a file any process may read: the process is there
/// for the command to see, and what is refused is its environment.
///
/// In every case but the ones that read it, the token went out only in the
/// request's own header.
#[test]
fn a_run_s_token_is_kept_from_what_the_run_starts_and_the_record_says_who_can_read_it() {
    let dir = TempDir::new("token-reach");
    let task = task_file(&dir);
    let key = "sk-review-0a1b2c3d4e5f";
    let script = "grep -a -o 'OM_T_KEY=[a-z0-9-]*' /proc/$PPID/environ; echo rc=$?";
    let root_reads = "credential-reach: --api-key-env OM_T_KEY: held by a process run as root, and what keeps root's capabilities can read it from this process: the shell (--unjailed-shell).";
    // A Mac can hide the variable from nothing of this user: there one line
    // says so for every run of an ordinary user, and every one is warned.
    let not_hidden = format!("credential-reach: --api-key-env OM_T_KEY{NOT_HIDDEN}\n");
    let jailed_line = if MAC {
        not_hidden.as_str()
    } else if root() {
        "credential-reach: --api-key-env OM_T_KEY: held by a process run as root; nothing this run starts keeps the capabilities that read it\n"
    } else {
        "credential-reach: --api-key-env OM_T_KEY: held by a process no other process of this user can read (not dumpable); root can\n"
    };
    let unjailed_line = if MAC {
        not_hidden.as_str()
    } else {
        "credential-reach: --api-key-env OM_T_KEY: held by a process no other process of this user can read (not dumpable); root can. The process that started this one may still hold the variable, and what this run starts with no jail can read it there: the shell (--unjailed-shell). Give the key in a variable only this process holds, or run with the default jail and no gate and no MCP server.\n"
    };
    for (name, flags) in [
        ("default", &[][..]),
        ("unjailed", &["--unjailed-shell"][..]),
    ] {
        let peer = Peer::start(&[&shell(script), "finish-call"]);
        let out = dir.path().join(name);
        let result = with_key(&peer, &peer.base(), &out, &task, key, flags);
        ok(&result);
        // The control: the token was in use. It is in the head of the
        // request and in no body.
        let first = String::from_utf8_lossy(&peer.request(1)).into_owned();
        assert!(first.contains(&format!("Bearer {key}")), "{name}: {first}");
        let told = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
        let text = run_txt(&out);
        let warned = stderr(&result);
        let reads = root() && name == "unjailed";
        if reads {
            assert!(told.contains(key), "{name}: {told}");
            assert!(text.contains(root_reads), "{text}");
            assert!(
                warned.contains(&format!("om-loop: warning: {root_reads}")),
                "{warned}"
            );
            eprintln!(
                "NOT CHECKED (root): an unjailed command of an ordinary user's run is refused \
                 the recorder's environment. As root it reads it, which this run recorded."
            );
            continue;
        }
        assert!(
            !told.contains(key),
            "{name}: the command read the token: {told}"
        );
        assert!(told.contains("rc=2"), "{name}: {told}");
        assert_eq!(holding(&out, key), Vec::<PathBuf>::new(), "{name}");
        if name == "default" {
            assert_eq!(warned.contains("warning"), MAC, "{name}: {warned}");
            assert!(text.contains(jailed_line), "{name}: {text}");
        } else {
            // Finding HV2-2: refused the recorder's own environment, and
            // told that the process that started the recorder is not hidden.
            assert!(text.contains(unjailed_line), "{name}: {text}");
            assert!(
                warned.contains(&format!("om-loop: warning: {unjailed_line}")),
                "{name}: {warned}"
            );
        }
    }

    // Finding HV2-2: the process that started the recorder holds the
    // variable too, and the command asks the kernel for that one's
    // environment.
    for (name, flags) in [
        ("launcher-default", &[][..]),
        ("launcher-unjailed", &["--unjailed-shell"][..]),
    ] {
        if root() && name == "launcher-unjailed" {
            eprintln!(
                "NOT CHECKED (root): an ordinary user's command with no jail reads the key from \
                 the process that started the recorder, and that run's record and warning name \
                 the command. Root's record is another line (checked above); run this test as \
                 an ordinary user to check this one."
            );
            continue;
        }
        let out = dir.path().join(name);
        let mut started = launcher(&out, &task, key, flags);
        // A Mac has no /proc: neither file is there, for a command with a
        // jail or with none.
        let script = format!(
            "cat /proc/{0}/status > /dev/null; echo status=$?; \
             grep -a -o 'OM_T_KEY=[a-z0-9-]*' /proc/{0}/environ; echo rc=$?",
            started.id()
        );
        let peer = Peer::start(&[&shell(&script), "finish-call"]);
        {
            use std::io::Write;
            let mut stdin = started.stdin.take().unwrap();
            writeln!(stdin, "{}", peer.base()).unwrap();
        }
        let result = started.wait_with_output().unwrap();
        ok(&result);
        let told = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
        let text = run_txt(&out);
        let warned = stderr(&result);
        // The control of every arm: the command saw the process.
        let status = if MAC { "status=1" } else { "status=0" };
        assert!(told.contains(status), "{name}: {told}");
        if MAC || name != "launcher-unjailed" {
            // The jail refuses the command the process's environment.
            assert!(!told.contains(key), "{name}: {told}");
            assert!(told.contains("rc=2"), "{name}: {told}");
            assert_eq!(holding(&out, key), Vec::<PathBuf>::new(), "{name}");
            let line = if name == "launcher-unjailed" {
                unjailed_line
            } else {
                jailed_line
            };
            assert!(text.contains(line), "{name}: {text}");
            assert_eq!(warned.contains("warning"), MAC, "{name}: {warned}");
        } else {
            assert!(
                told.contains(&format!("OM_T_KEY={key}")) && told.contains("rc=0"),
                "{name}: the command did not read the key from the launcher: {told}"
            );
            assert!(text.contains(unjailed_line), "{name}: {text}");
            assert!(
                warned.contains(&format!("om-loop: warning: {unjailed_line}")),
                "{name}: {warned}"
            );
        }
    }

    // A run with no credential says nothing of one.
    let peer = Peer::start(&["finish-call"]);
    let out = dir.path().join("none");
    ok(&record(&peer, &out, &task, &ARGS));
    let text = run_txt(&out);
    assert!(!text.contains("credential-reach:"), "{text}");
}

/// A run that ends in an error and not in an outcome writes its record on
/// another path, and that record is the one an operator reads after a
/// failure. It carries the same three lines: the paths given to the jail,
/// who can read the token, and that the folder stood open. (A planted fault
/// that dropped the first of them from this path passed every other test.)
/// The run is ended from inside: the operator gives the jail the run's own
/// folder to write, and the command replaces the run's store with a file.
#[test]
fn a_run_that_ends_in_an_error_records_its_grants_its_token_and_its_folder() {
    let dir = TempDir::new("abort-record");
    let task = task_file(&dir);
    let out = dir.path().join("run");
    std::fs::create_dir(&out).unwrap();
    let out = std::fs::canonicalize(&out).unwrap();
    let peer = Peer::start(&[
        &shell("chmod 755 .. && rm -rf ../store && : > ../store"),
        "finish-call",
    ]);
    let result = with_key(
        &peer,
        &peer.base(),
        &out,
        &task,
        "sk-review-1122334455",
        &["--shell-write", out.to_str().unwrap()],
    );
    let said = refused(&result, 1);
    assert!(
        said.contains("the loop could not finish: harness.store:"),
        "{said}"
    );
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(text.starts_with("outcome: none "), "{text}");
    let grants = format!(
        "shell-grants: read=[] write=[{:?}] (",
        out.display().to_string()
    );
    assert!(text.contains(&grants), "wants {grants}\n{text}");
    assert!(
        text.contains("credential-reach: --api-key-env OM_T_KEY: held by a process "),
        "{text}"
    );
    assert!(
        text.contains("run-folder: a command changed its mode during the run"),
        "{text}"
    );
    assert_eq!(mode(&out), 0o700);
}

/// Review finding HC-6: the rule that a token is not sent in the clear to a
/// host that is not this machine, shown on the program and not only on the
/// client's type. `localhost` is not an address: the run is refused, the
/// peer hears nothing more, and the refusal does not print the token. The
/// control is a run with no token to the same name, which arrives.
#[test]
fn the_recorder_refuses_to_send_a_token_to_a_name_and_sends_nothing() {
    let dir = TempDir::new("token-name");
    let task = task_file(&dir);
    let key = "sk-review-9f8e7d6c5b4a";
    let peer = Peer::start(&["finish-call", "finish-call"]);
    let port = peer.addr.rsplit_once(':').unwrap().1;
    let named = format!("http://localhost:{port}");
    let plain = Command::new(recorder_path())
        .args(["--endpoint", &named, "--model", "peer-model", "--out"])
        .arg(dir.path().join("plain"))
        .args(ARGS)
        .arg(&task)
        .output()
        .unwrap();
    ok(&plain);
    let before = arrived(&peer);
    assert!(
        before >= 1,
        "`localhost` does not reach the peer on this machine, so this test cannot show that a refused token sent nothing"
    );
    let out = dir.path().join("refused");
    let result = with_key(&peer, &named, &out, &task, key, &[]);
    let said = refused(&result, 1);
    assert!(
        said.contains(
            "a bearer token is not sent over plain http to a host that is not this machine"
        ),
        "{said}"
    );
    assert!(!said.contains(key) && !String::from_utf8_lossy(&result.stdout).contains(key));
    assert_eq!(arrived(&peer), before, "the refused run reached the peer");
    assert_eq!(holding(dir.path(), key), Vec::<PathBuf>::new());
}

/// Review finding JW-1. A path the operator gives the jail is written into
/// the run's record, and one that would open the machine's devices is
/// refused by the jail before anything is sent, for the shell and for
/// a run that works by plans alike. Before, the record said `devices=named`
/// while a grant of `/dev` gave the command every device there.
#[test]
fn a_path_given_to_the_jail_is_recorded_and_one_that_opens_the_devices_is_refused() {
    let dir = TempDir::new("grants");
    let task = task_file(&dir);
    let given = dir.path().join("given");
    std::fs::create_dir(&given).unwrap();
    std::fs::write(given.join("note"), "from the given path\n").unwrap();
    let given = std::fs::canonicalize(&given).unwrap();
    let peer = Peer::start(&[
        &shell(&format!("cat {}/note", given.display())),
        "finish-call",
    ]);
    let out = dir.path().join("run");
    ok(&record(
        &peer,
        &out,
        &task,
        &[&ARGS[..], &["--shell-read", given.to_str().unwrap()]].concat(),
    ));
    let told = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
    assert!(told.contains("from the given path"), "{told}");
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    let line = format!(
        "shell-grants: read=[{:?}] write=[] (",
        given.display().to_string()
    );
    assert!(text.contains(&line), "wants {line}\n{text}");

    for flags in [
        &["--shell-read", "/dev"][..],
        &["--shell-write", "/"][..],
        &["--work-plans", "--shell-read", IN_DEV][..],
    ] {
        let peer = Peer::start(&["finish-call"]);
        let out = dir
            .path()
            .join(format!("refused-{}", flags.len() + flags[1].len()));
        let said = refused(&record(&peer, &out, &task, &[&ARGS[..], flags].concat()), 1);
        assert!(
            said.contains("would open the machine's devices"),
            "{flags:?}: {said}"
        );
        assert_eq!(arrived(&peer), 0, "{flags:?}");
    }
}

/// A run's folder whose entries cannot be listed is refused as it stands:
/// what cannot be looked at is not taken as empty and closed. (As root it can
/// be listed, and the link in it is what is refused.)
#[test]
fn a_folder_that_cannot_be_listed_is_refused_before_it_is_changed() {
    let dir = TempDir::new("unlisted-out");
    let out = dir.path().join("out");
    std::fs::create_dir(&out).unwrap();
    std::os::unix::fs::symlink("elsewhere", out.join("x")).unwrap();
    std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o300)).unwrap();
    let wants = match std::fs::read_dir(&out) {
        Ok(_) => "none is a link",
        Err(_) => "cannot list",
    };
    let done = Command::new(env!("CARGO_BIN_EXE_om-loop"))
        .args(["--endpoint", "http://127.0.0.1:9", "--model", "m"])
        .args(["--context-window", "8192", "--tokens-unlimited", "--out"])
        .args([&out, &task_file(&dir)])
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&done.stderr);
    assert!(!done.status.success() && said.contains(wants), "{said}");
    let mode = out.metadata().unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o300, "{said}");
    std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o700)).unwrap();
}
