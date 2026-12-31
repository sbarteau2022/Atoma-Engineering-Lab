//! What an enrolment leaves out and what it keeps: faults planted in
//! `enrol.rs` that no test noticed.
//!
//! Provenance: written in this repository (2026-12-30).

use super::common::*;
use om_harness_model::enrol::{enrol, Kind};

/// A reply that says `words` and runs `script`, written to a file the peer
/// serves.
fn saying(dir: &TempDir, i: usize, words: &str, script: &str) -> String {
    let args = serde_json::json!({ "script": script }).to_string();
    let body = serde_json::json!({
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": words,
            "tool_calls": [{"id": format!("c{i}"), "type": "function",
                "function": {"name": "shell", "arguments": args}}],
        }}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 9},
    });
    let file = dir.path().join(format!("reply{i}.json"));
    std::fs::write(&file, body.to_string()).unwrap();
    format!("file\t{}", file.display())
}

#[test]
fn an_enrolment_keeps_only_what_the_run_showed() {
    let dir = TempDir::new("enrol-shown");
    // `z` fails once on its own; the others fail until `ok` is there.
    let cargo = "printf '#!/bin/sh\\nif [ \"$3\" = v ]; then echo \"test result: FAILED\"; exit 0; fi\\nif [ \"$3\" = z ] && [ ! -e seen ]; then touch seen; \
                 echo \"test result: FAILED\"; exit 1; fi\\ntest -f ok || { \
                 echo \"test result: FAILED\"; exit 1; }\\n' > cargo; chmod +x cargo";
    let x = "./cargo test -p x";
    let w = "./cargo test -p w";
    let turns = [
        ("", cargo),
        ("said-while-failing", x),
        ("said-the-cause", "touch ok"),
        ("said-after", x),
        ("", "./cargo test -p x; true"),
        // Not only a check, but nothing comes between it and the next.
        ("", "true; ./cargo test -p z"),
        ("", "./cargo test -p z"),
        ("", w),
        // Only a check, however it is written: no work between the two `w`.
        ("", "cd . && echo hi && ./cargo test -p z"),
        ("", w),
        // Says it failed, whatever its status: never a pass.
        ("", "./cargo test -p v"),
        ("", "touch again"),
        ("", "./cargo test -p v"),
    ];
    let mut lines: Vec<String> = turns
        .iter()
        .enumerate()
        .map(|(i, (words, script))| saying(&dir, i, words, script))
        .collect();
    lines.push("finish-call".to_string());
    let fixtures: Vec<&str> = lines.iter().map(String::as_str).collect();
    let peer = Peer::start(&fixtures);
    let out = dir.path().join("run");
    ok_stdout(&om_loop_unlimited(&peer, &out, &task_file(&dir), &[]));
    let record =
        b"PASS cargo test -p x\nPASS cargo test -p z\nPASS cargo test -p w\nPASS cargo test -p v\n";
    let e = enrol(&out, Some(record)).unwrap();
    let receipt = String::from_utf8(e.receipt).unwrap();
    for line in [
        "scripts_whose_status_is_masked 1 ",
        "failures_without_an_answer 2",
    ] {
        assert!(receipt.contains(line), "{line:?} not in {receipt}");
    }
    let of = |kind: Kind| -> Vec<String> {
        let atoms = e.atoms.iter().filter(|a| a.kind == kind);
        atoms
            .map(|a| String::from_utf8_lossy(&a.payload).into_owned())
            .collect()
    };
    let invariants = of(Kind::Invariant);
    assert!(
        !invariants
            .iter()
            .any(|a| a.contains("cargo test -p w") || a.contains("cargo test -p v")),
        "{invariants:?}"
    );
    let mut failures = of(Kind::FailureWithReason);
    failures.retain(|a| a.contains("cargo test -p x"));
    assert_eq!(failures.len(), 1, "{failures:?}");
    let atom = &failures[0];
    assert!(
        atom.contains("said-the-cause") && atom.contains("said-after"),
        "{atom}"
    );
    assert!(!atom.contains("said-while-failing"), "{atom}");
}
