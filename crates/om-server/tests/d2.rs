//! Provenance: written 2026-12-29 (planted faults of crate 26) against the committed
//! vector file `scripts/verify/d2_vectors.txt`.
//! `d2 verify`: one changed number of each kind of line fails a gate, and the command
//! says so by its exit and writes what it found.

use om_server::d2::{git_commit, replay_lines, verify_text, Ops};
use std::path::Path;
use std::process::Command;

fn vectors() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/verify/d2_vectors.txt");
    std::fs::read_to_string(path).unwrap()
}

fn first<'a>(all: &'a str, kind: &str) -> Vec<&'a str> {
    let line = all.lines().find(|l| l.split(' ').next() == Some(kind));
    line.unwrap_or_else(|| panic!("no {kind} line"))
        .split(' ')
        .collect()
}

/// `line` with the word at `at` (from the end when negative) replaced.
fn with(line: &[&str], at: isize, word: &str) -> String {
    let at = if at < 0 {
        line.len() - at.unsigned_abs()
    } else {
        at as usize
    };
    let mut words = line.to_vec();
    words[at] = word;
    words.join(" ")
}

fn passes(text: &str) -> bool {
    verify_text(text, Ops::default()).is_ok_and(|r| r.passed())
}

const ONE: &str = "3ff0000000000000";
const MINUS_ONE: &str = "bff0000000000000";
const ZERO: &str = "0000000000000000";

#[test]
fn one_changed_number_of_any_kind_of_line_fails_the_run() {
    let all = vectors();
    assert!(passes(&format!("# the committed file\n\n{all}")));
    // (kind, word changed, what it is changed to)
    let changes: &[(&str, isize, &str)] = &[
        ("K1", -1, ONE),
        ("CLK", -1, ONE),
        ("LED", -1, ONE),
        ("HLD", -1, ONE),
        ("KRUN", -2, ONE),       // the readout
        ("KRUN", -1, MINUS_ONE), // the bound of the fixed-point readout
        ("CSL", -3, "00000007"), // lock slips
        ("CSL", -2, "00000007"), // where the first one was
        ("CSL", -1, ONE),        // the first slow step
        ("LXN", -2, ONE),        // the final amplitude
        ("LXN", -1, "00000063"), // crossings
        ("HRC", -1, ZERO),       // the amplitude
        ("HMM", 1, MINUS_ONE),   // a hold that is refused is not a pass
        ("HRM", -1, MINUS_ONE),  // what was measured again
    ];
    for &(kind, at, word) in changes {
        let line = first(&all, kind);
        let changed = with(&line, at, word);
        assert_ne!(changed, line.join(" "), "{kind} {at}: nothing changed");
        let text = all.replacen(&line.join(" "), &changed, 1);
        assert!(!passes(&text), "{kind} {at} changed to {word} still passes");
    }
    // Without a slip the line states no position, and any is let through.
    let csl = first(&all, "CSL");
    let none = with(&csl, -3, "00000000");
    let none: Vec<&str> = none.split(' ').collect();
    let at = |p: &str| passes(&with(&none, -2, p));
    assert_eq!(at("00000007"), at("00000009"));
}

/// The kernel of a `KRUN` line is kept only while degree, floor and leak are
/// all the same: after the file's lines, a line that differs in one of them
/// and adds nothing reads zero.
#[test]
fn a_kernel_run_starts_anew_when_any_one_of_its_parameters_changes() {
    let all = vectors();
    let last: Vec<&str> = all
        .lines()
        .rfind(|l| l.starts_with("KRUN "))
        .unwrap()
        .split(' ')
        .collect();
    // KRUN n eps leak phase weight value query readout bound. One key read at its own
    // phase gives its own value, and only a kernel with no other key does.
    let (one, two) = (ONE, "4000000000000000");
    let alone_line = |at: usize, word: &str| {
        let mut words = last.clone();
        words[at] = word;
        words[5] = one;
        words[6] = two;
        words[7] = words[4];
        words[8] = two;
        words[9] = "3eb0c6f7a0b5ed8d"; // 1e-6
        words.join(" ")
    };
    for (at, word) in [
        (1, "00000003"),
        (2, "3f847ae147ae147b"),
        (3, "3f847ae147ae147b"),
    ] {
        let line = alone_line(at, word);
        let report = verify_text(&format!("{all}{line}\n"), Ops::default()).unwrap();
        assert!(
            report.passed(),
            "parameter {at}: {line}\n{}",
            report.render()
        );
        let alone = replay_lines(&line).unwrap();
        let together = replay_lines(&format!("{}\n{line}", last.join(" "))).unwrap();
        assert_eq!(together.last(), alone.last(), "parameter {at}");
    }
}

/// The replay of a clock states its first slow step, however long it runs.
#[test]
fn the_replayed_first_slow_step_is_the_first_one() {
    let all = vectors();
    let line = first(&all, "CSL");
    // CSL step K D sigma steps kick-from kick-to kick ...: the last step is kicked.
    let run = |steps: u32| {
        let steps_word = format!("{steps:08x}");
        let line = with(&line, 5, &steps_word);
        let line: Vec<&str> = line.split(' ').collect();
        let from = format!("{:08x}", steps.max(2) - 1);
        let line = with(&line, 6, &from);
        let line: Vec<&str> = line.split(' ').collect();
        let line = with(&line, 7, &steps_word);
        let replay = replay_lines(&line).unwrap().join(" ");
        let words: Vec<String> = replay.split(' ').map(String::from).collect();
        words[words.len() - 3].clone()
    };
    assert_eq!(run(1), run(200));
}

#[test]
fn the_command_writes_its_receipt_and_fails_by_name() {
    let dir = std::env::temp_dir().join(format!("om-server-d2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let vectors_file =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/verify/d2_vectors.txt");
    let run = |file: &Path| {
        Command::new(env!("CARGO_BIN_EXE_om-server"))
            .args(["d2", "verify", "--vectors"])
            .arg(file)
            .current_dir(&dir)
            .output()
            .unwrap()
    };
    let ok = run(&vectors_file);
    assert!(ok.status.success(), "{ok:?}");
    let machine = format!(
        "{}-{}",
        std::env::consts::OS,
        std::env::consts::ARCH.replace("aarch64", "arm64")
    );
    let receipt = dir
        .join("evidence/d2-attention")
        .join(&machine)
        .join("d2-verify.txt");
    let receipt = std::fs::read_to_string(receipt).unwrap();
    assert!(
        receipt.starts_with("om-server d2 verify\ncommit: unavailable\n"),
        "{receipt}"
    );
    assert!(receipt.ends_with("ALL GATES PASS\n"), "{receipt}");

    let other = dir.join("other.txt");
    std::fs::write(&other, "K1 00000001 0000000000000000 4000000000000000\n").unwrap();
    assert!(!run(&other).status.success());

    // The commit of a repository, or a word that says there is none.
    // A repository of the test's own: the tree it runs in may be no checkout.
    let repo = dir.join("repo");
    let git = |args: &[&str]| {
        let who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"];
        let ran = Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(who)
            .args(args)
            .status();
        assert!(ran.unwrap().success(), "{args:?}");
    };
    std::fs::create_dir(&repo).unwrap();
    git(&["init", "-q"]);
    git(&[
        "commit",
        "-q",
        "--allow-empty",
        "--no-gpg-sign",
        "-m",
        "one",
    ]);
    let here = git_commit(&repo);
    assert!(
        here.len() >= 40 && here.bytes().all(|b| b.is_ascii_hexdigit()),
        "{here}"
    );
    assert_eq!(git_commit(&dir), "unavailable");
    std::fs::remove_dir_all(&dir).unwrap();
}
