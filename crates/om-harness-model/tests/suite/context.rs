//! Packet WHY-1: `om-loop context`, on runs kept in `evidence/`.
//!
//! Provenance: written in this repository (packet WHY-1, 2026-12-23).

use super::common::*;
use om_harness::agent::sitrep::{At, OpenItem};
use om_harness_model::context_command::{context, open_item};
use std::fs;
use std::path::Path;

/// A copy of a recorded run's folder: opening a store may write to it.
fn copy(run: &str) -> TempDir {
    let from = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence")
        .join(run);
    let to = TempDir::new(&run.replace('/', "-"));
    for name in ["plan.bin", "loop.head", "loop.log"] {
        fs::copy(from.join(name), to.path().join(name)).unwrap();
    }
    fs::create_dir(to.path().join("store")).unwrap();
    for f in fs::read_dir(from.join("store")).unwrap() {
        let f = f.unwrap();
        fs::copy(f.path(), to.path().join("store").join(f.file_name())).unwrap();
    }
    to
}

#[test]
fn a_finished_run_names_what_the_next_contract_must_answer() {
    let run = copy("harness/enrol/c3-s010");
    let head = fs::read_to_string(run.path().join("loop.head")).unwrap();
    let text = context(run.path(), 4).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    // A session of four user turns, each asked about by the calls after it.
    let node = |n: &str| format!("context {}:{n}", head.trim());
    assert_eq!(
        lines[2..7],
        ["goal", "user:1", "user:2", "user:3", "user:4"].map(node)
    );
    // Its finish passed one gate row, which nothing open leads to: said, and
    // left to whoever issues.
    assert_eq!(lines[7..], ["unreached gate:1"]);
    assert!(lines[0].ends_with("nodes 61 links 61"), "{}", lines[0]);
    assert!(
        lines[1].ends_with("reached 60: 53 calls and 2 file versions counted, the rest listed"),
        "{}",
        lines[1]
    );
    // The turns are reached by links and not by being there.
    let near = context(run.path(), 0).unwrap();
    let near: Vec<&str> = near.lines().skip(2).collect();
    assert_eq!(near[0], node("goal"));
    let unreached = ["unreached gate:1", "unreached user:1"];
    assert_eq!(near[1..3], unreached);
    assert_eq!(near.len(), 6);
    assert_eq!(context(run.path(), 4).unwrap(), text, "one run, one text");
    // Each line is one that `om-code contract issue --context` can carry.
    for l in &lines[2..7] {
        assert!(l.is_ascii() && !l.contains("  "), "{l:?}");
    }
}

#[test]
fn a_run_whose_chain_does_not_hold_names_nothing() {
    let run = copy("m1/harness/three-step");
    assert!(context(run.path(), 4).is_ok());
    let log = run.path().join("loop.log");
    let mut bytes = fs::read(&log).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 1;
    fs::write(&log, &bytes).unwrap();
    assert!(context(run.path(), 4).is_err());
    let bare = copy("m1/harness/three-step");
    fs::remove_dir_all(bare.path().join("store")).unwrap();
    assert!(context(bare.path(), 4).unwrap_err().contains("no store"));
}

/// Review R15 F13: a run that was cut short says so, though no node holds it.
#[test]
fn what_a_run_left_unfinished_is_in_its_context() {
    let of = |run: &str| {
        let run = copy(run);
        let head = fs::read_to_string(run.path().join("loop.head")).unwrap();
        let text = context(run.path(), 4).unwrap();
        let lines = text.lines().skip(2);
        lines
            .map(|l| l.replace(head.trim(), "RUN"))
            .collect::<Vec<_>>()
    };
    let live = "review/relay-live/records";
    assert_eq!(
        of(&format!("{live}/beam-T2-r2/run")),
        [
            "context RUN:goal",
            "context RUN:gate:1",
            "context RUN:open:finish-not-accepted:1",
            "context RUN:open:closed-without-finish:timebudget",
        ]
    );
    assert_eq!(
        of(&format!("{live}/beam-T1/run"))[1..],
        ["context RUN:open:closed-without-finish:modelfailed"]
    );
}

/// A call that was about to be made and whose result nobody has is what the
/// next worker must look at first.
#[test]
fn a_call_without_a_result_has_a_line() {
    let none = om_ir::digest::Digest32([0; 32]);
    let item = OpenItem::CallWithoutResult {
        turn: 7,
        call: 2,
        executor: none,
        args: none,
        at: At {
            seq: 9,
            receipt: none,
        },
    };
    assert_eq!(open_item(&item), "call-without-result:7.2");
}

#[test]
fn the_command_walks_to_the_depth_it_is_given() {
    let run = copy("m1/harness/three-step");
    let folder = run.path().to_str().unwrap();
    let done = super::common::om_loop_args(&["context", folder, "--depth", "1"]);
    let said = String::from_utf8_lossy(&done.stdout);
    assert!(said.contains(" depth 1 reached "), "{done:?}");
}
