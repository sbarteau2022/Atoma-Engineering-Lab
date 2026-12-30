//! What `om-reuse` refuses, asked of the program itself: the arguments it
//! does not know, numbers that do not fit, and corpora and files a command
//! can make no statement about.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND
//! 3.3.2, findings REU-1 to REU-3, REU-7 and REU-8).

use std::path::{Path, PathBuf};
use std::process::Command;

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("om-reuse-cli-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
    fn file(&self, name: &str, text: &str) -> String {
        let p = self.0.join(name);
        std::fs::write(&p, text).unwrap();
        p.to_str().unwrap().to_string()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Exit code, standard output, standard error.
fn run(args: &[&str]) -> (Option<i32>, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_om-reuse"))
        .args(args)
        .output()
        .unwrap();
    (
        o.status.code(),
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

/// The program ends with 2 and says `word`, and prints no result.
fn refused(args: &[&str], word: &str) {
    let (code, out, err) = run(args);
    assert_eq!(code, Some(2), "{args:?}\n{out}\n{err}");
    assert!(err.contains(word), "{args:?}: no `{word}` in\n{err}");
    assert!(out.is_empty(), "{args:?} printed\n{out}");
}

/// One session of each split, two requests each: the second prompt repeats
/// the 130 tokens of the first and adds two.
fn corpus() -> String {
    let ids: Vec<String> = (1..=130).map(|i| i.to_string()).collect();
    let mut c = String::from("om-reuse-corpus v1\ntokenizer t\ntemplate t\n");
    for (name, split) in [("a", "dev"), ("b", "held")] {
        c.push_str(&format!("session {name} {split} -\n"));
        c.push_str(&format!(
            "req 5 2 0 0 130\nids {}\nspans 0:0:130\n",
            ids.join(" ")
        ));
        c.push_str("req 0 2 0 130 2\nids 131 132\nspans 0:0:132\n");
        c.push_str("end\n");
    }
    c
}

const SEEDS: [&str; 2] = ["--seeds", "1,2"];

#[test]
fn the_small_corpus_runs() {
    let d = Dir::new("runs");
    let c = d.file("c.txt", &corpus());
    for args in [
        vec!["mem1", "--corpus", &c, SEEDS[0], SEEDS[1]],
        vec!["mem4", "--corpus", &c],
        vec![
            "mem4-sched",
            "--corpus",
            &c,
            "--budget-gb",
            "4",
            "--to-stride",
            "1",
        ],
        vec![
            "pieces",
            "--corpus",
            &c,
            "--tokens",
            "4028",
            "--ms",
            "64:6061,256:4323",
        ],
    ] {
        let (code, out, err) = run(&args);
        assert_eq!(code, Some(0), "{args:?}\n{out}\n{err}");
    }
}

#[test]
fn an_argument_no_command_knows_is_refused() {
    let d = Dir::new("unknown");
    let c = d.file("c.txt", &corpus());
    let m1 = ["mem1", "--corpus", &c, SEEDS[0], SEEDS[1]];
    refused(&[&m1[..], &["--capacty", "1000"]].concat(), "--capacty");
    refused(
        &[&m1[..], &["--slots", "1", "--slots", "2"]].concat(),
        "twice",
    );
    refused(&[&m1[..], &["--capacity"]].concat(), "--capacity");
    refused(&[&m1[..], &["extra"]].concat(), "extra");
    refused(&["mem4", "--corpus", &c, "--power"], "--power");
    refused(&["sig2", "read"], "sig2");
    for cmd in "corpus mem1 mem4 mem4-sched pieces mem2 mem2x mem2c mem2d mem2p helix0 ktrace \
                ktrace2 well-probe sig2"
        .split_whitespace()
    {
        refused(&[cmd, "--nope"], "takes no --nope");
    }
}

/// The frozen commands of PR-MEM-2 name `--budget`: the load is asked for,
/// not the option.
#[test]
fn the_option_of_the_frozen_budget_command_is_taken() {
    let (code, _, err) = run(&["mem2", "--budget"]);
    assert_eq!(code, Some(2));
    assert!(err.contains("--sessions"), "{err}");
}

#[test]
fn a_value_that_is_not_a_number_is_refused_not_replaced() {
    let d = Dir::new("nan");
    let c = d.file("c.txt", &corpus());
    let base = ["mem4-sched", "--corpus", &c, "--budget-gb", "4"];
    for key in ["--in-turn", "--from-stride", "--to-stride", "--piece"] {
        refused(&[&base[..], &[key, "5x"]].concat(), key);
    }
}

#[test]
fn a_number_too_large_is_refused_not_wrapped() {
    let d = Dir::new("large");
    let c = d.file("c.txt", &corpus());
    let m1 = ["mem1", "--corpus", &c, SEEDS[0], SEEDS[1]];
    for (key, value) in [
        ("--slots", "4294967296"),
        ("--slots", "0"),
        ("--mean-gap-ms", "9223372036854775808"),
        ("--prefill-us", "1152921504606846976"),
        ("--decode-us", "1152921504606846976"),
        ("--capacity", "0"),
    ] {
        refused(&[&m1[..], &[key, value]].concat(), key);
    }
    refused(
        &["mem4-sched", "--corpus", &c, "--budget-gb", "18446744074"],
        "--budget-gb",
    );
    for (from, to) in [
        ("ids 1 2 3", "ids 4294967297 2 3"),
        ("spans 0:0:130", "spans 0:0:4294967426"),
        ("req 5 2 0 0 130", "req 5 4294967298 0 0 130"),
        ("req 5 2 0 0 130", "req 18446744073709551615 2 0 0 130"),
    ] {
        let bad = d.file("bad.txt", &corpus().replacen(from, to, 1));
        refused(&["mem4", "--corpus", &bad], "om-reuse");
    }
}

#[test]
fn a_corpus_with_nothing_to_measure_is_refused_without_a_panic() {
    let d = Dir::new("empty");
    let head = "om-reuse-corpus v1\ntokenizer t\ntemplate t\n";
    let none = d.file("none.txt", head);
    let bare = d.file("bare.txt", &format!("{head}session a dev -\nend\n"));
    for c in [&none, &bare] {
        refused(&["mem4", "--corpus", c], "om-reuse");
        refused(&["mem1", "--corpus", c, SEEDS[0], SEEDS[1]], "om-reuse");
    }
    let one = d.file(
        "one.txt",
        &format!("{head}session a dev -\nreq 0 1 0 0 3\nids 1 2 3\nspans 0:0:3\nend\n"),
    );
    refused(&["mem4", "--corpus", &one], "second prompt");
    refused(
        &[
            "mem1", "--corpus", &one, "--split", "held", SEEDS[0], SEEDS[1],
        ],
        "no session",
    );
    // Held sessions alone are a corpus: the development split is left out.
    let held = corpus();
    let held = &held[held.find("session b").unwrap()..];
    let held = d.file("held.txt", &format!("{head}{held}"));
    let (code, out, err) = run(&["mem4", "--corpus", &held]);
    assert_eq!(code, Some(0), "{out}\n{err}");
    assert!(out.starts_with("held: 1 sessions"), "{out}");
}

#[test]
fn piece_times_that_say_nothing_are_refused() {
    let d = Dir::new("pieces");
    let c = d.file("c.txt", &corpus());
    for (tokens, ms, why) in [
        ("0", "64:6061,256:4323", "--tokens is a count"),
        ("4028", "64:6061,64:4323", "pieces"),
        ("4028", "64:-6061,256:-4323", "pieces"),
        ("4028", "64:100,256:5000", "pieces"),
        ("4028", "64:NaN,256:4323", "pieces"),
        ("4028", "64:6061", "--ms is L:MS"),
        ("4028", "0:6061,256:4323", "pieces"),
        ("4028", "64:0,256:0", "pieces"),
        // A line of no negative part through a time below nothing.
        ("4028", "64:3001,256:3000,4096:-1", "pieces"),
    ] {
        refused(
            &["pieces", "--corpus", &c, "--tokens", tokens, "--ms", ms],
            why,
        );
    }
}

#[test]
fn the_corpus_command_asks_before_it_writes() {
    let d = Dir::new("corpus");
    let split = d.file("split.txt", "s01 dve\n");
    let out = d.0.join("out.txt");
    let out = out.to_str().unwrap();
    let dir = d.0.join("s01");
    let dir = dir.to_str().unwrap();
    let base = [
        "corpus",
        "--tokenizer",
        "nowhere",
        "--split",
        &split,
        "--out",
        out,
    ];
    refused(&base, "usage");
    refused(&[&base[..], &["--verbose", dir]].concat(), "--verbose");
    refused(&[&base[..], &[dir]].concat(), "dve");
    assert!(!Path::new(out).exists());
}

/// A copy of the recorded files `sig2 read` takes.
fn signature(d: &Dir) -> PathBuf {
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/mem/mem2b/ktrace2");
    let to = d.0.join("k");
    std::fs::create_dir_all(to.join("sig2")).unwrap();
    for sub in ["", "sig2"] {
        for f in std::fs::read_dir(from.join(sub)).unwrap() {
            let f = f.unwrap();
            if f.file_type().unwrap().is_file() {
                std::fs::copy(f.path(), to.join(sub).join(f.file_name())).unwrap();
            }
        }
    }
    to
}

#[test]
fn sig2_does_not_pass_over_what_it_was_asked() {
    let d = Dir::new("sig2");
    let k = signature(&d);
    let dir = k.to_str().unwrap();
    refused(&["sig2", "run", dir, "--only", "nope"], "nope");
    let (code, out, err) = run(&["sig2", "read", dir]);
    assert_eq!(code, Some(0), "{err}");
    let want = std::fs::read_to_string(k.join("sig2/read.txt")).unwrap();
    assert_eq!(out, want);
    let raw = k.join("sig2/trace2-c1.raw.txt");
    let text = std::fs::read_to_string(&raw).unwrap();
    let cut: Vec<&str> = text
        .lines()
        .filter(|l| !l.starts_with("component_nodes "))
        .collect();
    std::fs::write(&raw, cut.join("\n")).unwrap();
    refused(&["sig2", "read", dir], "component_nodes");
}

#[test]
fn a_piece_longer_than_the_bound_is_refused() {
    let d = Dir::new("piece");
    let c = d.file("c.txt", &corpus());
    for piece in ["16777217", "4294967296"] {
        refused(
            &[
                "mem4-sched",
                "--corpus",
                &c,
                "--budget-gb",
                "4",
                "--piece",
                piece,
            ],
            "--piece",
        );
    }
}

#[test]
fn mem4_refuses_a_split_that_repeats_nothing() {
    let d = Dir::new("nothing");
    let c = d.file(
        "c.txt",
        "om-reuse-corpus v1\ntokenizer t\ntemplate t\nsession a dev -\n\
         req 5 2 0 0 2\nids 1 2\nspans 0:0:2\nreq 0 2 0 0 2\nids 3 4\nspans 0:0:2\nend\n",
    );
    refused(&["mem4", "--corpus", &c], "repeats anything");
}

/// Times that are exactly a time a piece leave nothing for a token; rounding
/// makes that a little below 0, which is not a refusal.
#[test]
fn a_token_time_below_zero_by_rounding_is_nothing() {
    let d = Dir::new("rounding");
    let c = d.file("c.txt", &corpus());
    let pieces = |ms: &str| run(&["pieces", "--corpus", &c, "--tokens", "1024", "--ms", ms]);
    let (code, out, err) = pieces("64:11.2,128:5.6,256:2.8,512:1.4");
    assert_eq!(code, Some(0), "{err}");
    assert!(
        out.starts_with("a piece takes 0.70 ms and 0.0000 ms a token\n"),
        "{out}"
    );
    // A time a token truly below zero is still refused.
    let (code, _, err) = pieces("64:11.2,128:4.0");
    assert_eq!(code, Some(2), "{err}");
}
