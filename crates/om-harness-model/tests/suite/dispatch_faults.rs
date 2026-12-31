//! What a dispatch's record and summary hold to: a record holds one entry
//! for each slice, a slice carried once stays carried, and the summary says
//! when processes were left over and only then.
//!
//! Provenance: written in this repository (2026-12-30).

use super::common::{om_loop_args, TempDir, MAC};
use super::dispatch::{
    code, decomposition, dispatch, edits, forge, record, repo, s, shown, template_with, verify_err,
    RoutedPeer, ALPHA, A_SCRIPT, BRAVO, B_SCRIPT, SLICES, TASK_A, TASK_B,
};
use om_harness_model::dispatch::verify;

type Altered = &'static dyn Fn(&mut Vec<String>);
const TASKS: [(&str, &str); 2] = [("packet-a", TASK_A), ("packet-b", TASK_B)];

/// Two slices that change nothing merge to the base; a record forged to hold
/// neither of their entries is consistent in every digest and is refused.
#[test]
fn a_record_with_no_slice_entry_is_refused() {
    let dir = TempDir::new("dispatch-none");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let peer = RoutedPeer::start(&[(ALPHA, edits("true")), (BRAVO, edits("true"))]);
    let tpl = template_with(dir.path(), "t", &peer.base(), 120, &TASKS, &[]);
    let out = dir.path().join("out");
    let o = dispatch(&root, &decomp, &tpl, &out, &[]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let summary = std::fs::read_to_string(out.join("dispatch.txt")).unwrap();
    assert!(!summary.contains("strays-ended"), "{summary}");
    verify(&out).unwrap();
    let as_written = ["dispatch.record", "dispatch.head"]
        .map(|f| (out.join(f), std::fs::read(out.join(f)).unwrap()));
    forge(&out, &|bodies| {
        bodies.retain(|b| !b.starts_with("kind slice\n"))
    });
    let e = verify_err(&out);
    assert!(e.contains("holds no slice entry"), "{e}");
    // The merge's line for the tree is held on its own.
    for (file, bytes) in &as_written {
        std::fs::write(file, bytes).unwrap();
    }
    forge(&out, &|bodies| {
        for body in bodies.iter_mut() {
            let other = |l: &str| match l.strip_prefix("tree ") {
                Some(_) => format!("tree {}\n", "ab".repeat(32)),
                None => l.to_string(),
            };
            *body = body.split_inclusive('\n').map(other).collect();
        }
    });
    let e = verify_err(&out);
    assert!(e.contains("merged tree is not the recorded merge"), "{e}");
}

/// A record chained again without the entry of its failed slice is
/// consistent in every digest and is refused, as is one that also drops the
/// plan's line for it, and one that holds a slice's entry twice.
#[test]
fn a_record_whose_entries_are_not_its_slices_is_refused() {
    let dir = TempDir::new("dispatch-dropped");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    // packet-b writes the ledger, which is only its boundary.
    let bad = edits(&format!("{B_SCRIPT} && printf x >> ledger.md"));
    let peer = RoutedPeer::start(&[(ALPHA, edits(A_SCRIPT)), (BRAVO, bad)]);
    let tpl = template_with(dir.path(), "t", &peer.base(), 120, &TASKS, &[]);
    let out = dir.path().join("out");
    let o = dispatch(&root, &decomp, &tpl, &out, &[]);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    verify(&out).unwrap();
    let as_written = ["dispatch.record", "dispatch.head"]
        .map(|f| (out.join(f), std::fs::read(out.join(f)).unwrap()));
    let cases: [Altered; 3] = [
        &|bodies| bodies.retain(|b| !b.starts_with("kind slice\nname packet-b\n")),
        &|bodies| {
            bodies.retain(|b| !b.starts_with("kind slice\nname packet-b\n"));
            bodies[0] = bodies[0]
                .split_inclusive('\n')
                .filter(|l| !l.starts_with("slice packet-b "))
                .collect();
        },
        &|bodies| bodies.insert(1, bodies[1].clone()),
    ];
    for (n, altered) in cases.into_iter().enumerate() {
        for (file, bytes) in &as_written {
            std::fs::write(file, bytes).unwrap();
        }
        forge(&out, altered);
        let e = verify_err(&out);
        assert!(e.contains("one entry for each slice"), "case {n}: {e}");
    }
}

/// What `om-loop dispatch` refuses of its arguments, before it reads any
/// file they name.
#[test]
fn dispatch_refuses_these_arguments() {
    let commit = "ab".repeat(20);
    let dir = TempDir::new("dispatch-args");
    let full = dir.path().join("full");
    super::common::write(&full, "kept", "x");
    let base = ["dispatch", "--workspace", "w", "--out", "o"];
    let retry = ["--retry-failed", "p"];
    let again = "--retry-failed takes the commit";
    for (more, says) in [
        (&["--parallel", "0"][..], "--parallel needs a number"),
        (&["--parallel", "65"], "--parallel needs a number"),
        (&["--from-turn", "0"], "--from-turn needs a turn's number"),
        (&["--workspace-commit", &commit], again),
        (&["--decomposition", "d"], again),
        (&["--workspace-exclude", "x"], again),
        (&["--workspace-no-default-excludes"], again),
    ] {
        let mut args: Vec<&str> = base.to_vec();
        if says == again {
            args.extend(retry);
        }
        args.extend(more);
        let o = om_loop_args(&args);
        assert!(shown(&o).contains(says), "{more:?}: {}", shown(&o));
    }
    for n in ["1", "64"] {
        let o = om_loop_args(&["dispatch", "--parallel", n]);
        assert!(shown(&o).contains("are required"), "{n}: {}", shown(&o));
    }
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let tpl = template_with(dir.path(), "t", "http://127.0.0.1:1", 30, &TASKS, &[]);
    let o = dispatch(&root, &decomp, &tpl, &full, &[]);
    assert!(shown(&o).contains("already holds files"), "{}", shown(&o));
    assert_eq!(std::fs::read_dir(&full).unwrap().count(), 1);
}

/// A child stopped at its wall while its call still runs had processes that
/// were ended with it, and its line says so. A Mac ends and checks only the
/// child's process group and counts nobody.
#[test]
fn the_summary_says_that_processes_were_left_over() {
    let dir = TempDir::new("dispatch-strays");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let peer = RoutedPeer::start(&[
        (ALPHA, edits("sleep 60 & sleep 60")),
        (BRAVO, edits("true")),
    ]);
    let tpl = template_with(dir.path(), "t", &peer.base(), 4, &TASKS, &[]);
    let out = dir.path().join("out");
    let o = dispatch(&root, &decomp, &tpl, &out, &[]);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let summary = std::fs::read_to_string(out.join("dispatch.txt")).unwrap();
    let line = |name: &str| summary.lines().find(|l| l.starts_with(name)).unwrap();
    let counted = line("slice packet-a:").contains(" strays-ended=");
    assert_eq!(counted, !MAC, "{summary}");
    assert!(!line("slice packet-b:").contains("strays"), "{summary}");
}

/// A slice carried into a second attempt is carried into a third, and an
/// attempt that carried one is not gone on from at a turn, since that slice's
/// run is not in it.
#[test]
fn a_carried_slice_stays_carried() {
    let dir = TempDir::new("dispatch-carried");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    // packet-b writes the ledger, which is only its boundary, twice.
    let bad = edits(&format!("{B_SCRIPT} && printf x >> ledger.md"));
    let b = [bad.clone(), bad, edits(B_SCRIPT)].concat();
    let peer = RoutedPeer::start(&[(ALPHA, edits(A_SCRIPT)), (BRAVO, b)]);
    let tpl = |file, task_b| {
        let tasks = [("packet-a", TASK_A), ("packet-b", task_b)];
        template_with(
            dir.path(),
            file,
            &peer.base(),
            120,
            &tasks,
            &["--keep-steps"],
        )
    };
    let first = dir.path().join("1");
    let o = dispatch(&root, &decomp, &tpl("t1", TASK_B), &first, &[]);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let retry = |prev: &std::path::Path, out: &std::path::Path, template: &std::path::Path| {
        om_loop_args(&[
            "dispatch",
            "--retry-failed",
            s(prev),
            "--workspace",
            s(&root),
            "--template",
            s(template),
            "--out",
            s(out),
        ])
    };
    let second = dir.path().join("2");
    let t2 = tpl("t2", "MARKER-BRAVO: raise b().");
    let o = retry(&first, &second, &t2);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let third = dir.path().join("3");
    let o = retry(&second, &third, &tpl("t3", "MARKER-BRAVO: b() gives 20."));
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let rec = record(&third);
    assert!(rec.contains("name packet-a\nstatus carried\n"), "{rec}");
    verify(&third).unwrap();
    let out = dir.path().join("from");
    let o = om_loop_args(&[
        "dispatch",
        "--from",
        s(&second),
        "--from-agent",
        "packet-b",
        "--from-turn",
        "1",
        "--workspace",
        s(&root),
        "--out",
        s(&out),
    ]);
    assert!(
        shown(&o).contains("packet-a was carried from"),
        "{}",
        shown(&o)
    );
}
