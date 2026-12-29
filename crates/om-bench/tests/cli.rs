//! The `om-bench` program: each command does its work and each wrong argument
//! list is refused.
//!
//! Provenance: written in this repository. No source file is carried.

use om_bench::signature::SIG_EDGE_SHA256;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn om_bench(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_om-bench"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("om-bench runs")
}

/// The exit code and what was printed.
fn said(dir: &Path, args: &[&str]) -> (i32, String) {
    let out = om_bench(dir, args);
    let text = [out.stdout, out.stderr].concat();
    (
        out.status.code().expect("exits"),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("om-bench-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    dir
}

fn write(dir: &Path, name: &str, text: &str) {
    std::fs::write(dir.join(name), text).expect("written");
}

const RING: &str = "om-edges 1\nnodes 6\n0 1\n0 5\n1 2\n2 3\n3 4\n4 5\n";

#[test]
fn a_wrong_argument_list_prints_the_usage_and_exits_two() {
    let dir = scratch("usage");
    write(&dir, "r.edges", RING);
    let lines: &[&[&str]] = &[
        &[],
        &["nothing"],
        &["mem3"],
        &["mem3", "nothing"],
        &["mem3", "measure"],
        &["mem3", "measure", "r.edges", "r.edges"],
        &["mem3", "controls", "r.edges"],
        &["mem3", "controls", "r.edges", "r.edges", "--out", "o"],
        &["mem3", "controls", "r.edges", "--out", "o", "--out", "p"],
        &["mem3", "controls", "r.edges", "--out"],
        &["mem3", "controls", "--other", "--out", "o"],
        &["mem3", "extract-code", "--out", "o"],
        &["mem3", "extract-code", "."],
        &["mem3", "run", "--out", "o"],
        &["mem3", "run", "."],
        &["mem3", "read"],
        &["mem3", "read", ".", "."],
        &["sig"],
        &["sig", "run", "r.edges"],
        &["sig", "run", "--out", "o"],
        &["sig", "read"],
        &["sig", "read", ".", "."],
    ];
    for args in lines {
        let (code, text) = said(&dir, args);
        assert_eq!(code, 2, "{args:?}: {text}");
        assert!(
            text.contains("usage") || text.contains("om-bench mem3"),
            "{text}"
        );
    }
    // `dim` says the same words with the code of a refusal.
    let lines: &[&[&str]] = &[
        &["dim"],
        &["dim", "run", "r.edges"],
        &["dim", "run", "r.edges", "r.edges", "--out", "o"],
        &["dim", "read"],
    ];
    for args in lines {
        let (code, text) = said(&dir, args);
        assert_eq!(code, 1, "{args:?}: {text}");
        assert!(text.contains("om-bench mem3"), "{text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_mem3_commands_do_their_work() {
    let dir = scratch("mem3");
    std::fs::create_dir_all(dir.join("graphs")).expect("dir");
    write(&dir, "graphs/ring.edges", RING);
    let (code, text) = said(&dir, &["mem3", "measure", "graphs/ring.edges"]);
    assert_eq!(code, 0, "{text}");
    assert!(text.starts_with("om-bench mem3 measure 1\n"), "{text}");
    assert_eq!(said(&dir, &["mem3", "measure", "absent"]).0, 2);

    let (code, text) = said(
        &dir,
        &["mem3", "controls", "graphs/ring.edges", "--out", "ctl"],
    );
    assert_eq!(code, 0, "{text}");
    assert!(dir.join("ctl/manifest.txt").is_file());
    assert_eq!(
        said(&dir, &["mem3", "controls", "absent", "--out", "o"]).0,
        2
    );

    let (code, text) = said(&dir, &["mem3", "run", "graphs", "--out", "raw"]);
    assert_eq!(code, 0, "{text}");
    assert!(dir.join("raw/ring.raw").is_file());
    let (code, text) = said(&dir, &["mem3", "read", "raw"]);
    assert_eq!(code, 0, "{text}");
    assert!(
        text.contains("graph ring excluded component_nodes 6"),
        "{text}"
    );
    assert_eq!(said(&dir, &["mem3", "read", "absent"]).0, 1);
    assert_eq!(said(&dir, &["mem3", "run", "absent", "--out", "o"]).0, 1);

    let (code, text) = said(&dir, &["mem3", "extract-code", ".", "HEAD", "--out", "x"]);
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("refused: not a git checkout"), "{text}");
    for args in [
        &["init", "-q"][..],
        &["add", "a.py"],
        &[
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-qm",
            "a",
        ],
    ] {
        std::fs::create_dir_all(dir.join("repo")).expect("dir");
        write(&dir, "repo/a.py", "import a\n");
        let done = Command::new("git")
            .args(args)
            .current_dir(dir.join("repo"))
            .status()
            .expect("git");
        assert!(done.success(), "{args:?}");
    }
    let (code, text) = said(
        &dir,
        &["mem3", "extract-code", "repo", "HEAD", "--out", "x"],
    );
    assert_eq!(code, 0, "{text}");
    assert!(dir.join("x/code.nodes").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_fit_commands_do_their_work() {
    let dir = scratch("fits");
    write(&dir, "r.edges", RING);
    let (code, text) = said(&dir, &["sig", "run", "r.edges", "--out", "o"]);
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("is not the graph PR-SIG-1 names"), "{text}");

    let mut raw = format!("om-bench sig raw 1\nedge_file_sha256 {SIG_EDGE_SHA256}\n");
    for a in [0, 2, 4, 6, 8] {
        for r in 1..=5 {
            raw.push_str(&format!(
                "fit a {a} r {r} held_out_pairs 7 loss_3600 1 loss_4000 1 sigma 0 d_held 0.25\n"
            ));
        }
    }
    write(&dir, "raw.txt", &raw);
    let (code, text) = said(&dir, &["sig", "read", "."]);
    assert_eq!(code, 0, "{text}");
    assert!(text.starts_with("split a 0 "), "{text}");
    assert_eq!(said(&dir, &["sig", "read", "absent"]).0, 1);

    // The complete graph: every held-out pair is a pair of neighbours.
    let mut all = String::from("om-edges 1\nnodes 12\n");
    for i in 0..12 {
        for j in i + 1..12 {
            all.push_str(&format!("{i} {j}\n"));
        }
    }
    write(&dir, "path.edges", &all);
    let (code, text) = said(&dir, &["dim", "run", "path.edges", "--out", "d"]);
    assert_eq!((code, text.as_str()), (0, "d/path.raw.txt\n"));
    let fits = std::fs::read_to_string(dir.join("d/path.raw.txt")).expect("read");
    assert!(fits.starts_with("om-bench dim raw 1\n"), "{fits}");
    // Three files with three digests read as three graphs.
    let at = "edge_file_sha256 ";
    let digest = fits.find(at).expect("digest") + at.len();
    for (i, name) in ["a.raw.txt", "b.raw.txt", "c.raw.txt"].iter().enumerate() {
        let mut of = fits.clone();
        of.replace_range(digest..digest + 1, &i.to_string());
        write(&dir, name, &of);
    }
    let (code, text) = said(
        &dir,
        &["dim", "read", "a.raw.txt", "b.raw.txt", "c.raw.txt"],
    );
    assert_eq!(code, 0, "{text}");
    assert!(text.starts_with("graph a arm H3 "), "{text}");
    assert_eq!(said(&dir, &["dim", "read", "absent"]).0, 1);
    let _ = std::fs::remove_dir_all(&dir);
}
