//! `om-loop call check` (packet KIT-3) over the corpus that
//! `scripts/checks/ts_types.py` also gives the TypeScript compiler.
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried.

use super::common::*;
use std::process::Command;

const CORPUS: &str = include_str!("../../../om-harness/tests/fixtures/work_calls.jsonl");
/// What the gate says of each, as plans of version 20 were told it.
const SAID: &str = include_str!("../../../om-harness/tests/fixtures/work_calls.said-v20.txt");

/// Criterion M4's Rust half: the gate takes the calls marked `typed` and
/// refuses every other, naming what does not fit; one untyped line makes the
/// exit code 3. A replay reads each recorded call with this gate again, so what
/// it says, and the digest of each plan it takes, stay as they were.
#[test]
fn the_gate_gives_every_call_of_the_corpus_its_verdict() {
    let dir = TempDir::new("call-check");
    let file = dir.path().join("calls");
    let check = |lines: &[String]| {
        std::fs::write(&file, lines.join("\n")).unwrap();
        Command::new(env!("CARGO_BIN_EXE_om-loop"))
            .args(["call", "check"])
            .arg(&file)
            .output()
            .unwrap()
    };
    let cases: Vec<serde_json::Value> = CORPUS
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let text = |c: &serde_json::Value| match c["call"].as_str().unwrap() {
        "" => " ".to_string(),
        call => call.to_string(),
    };
    let out = check(&cases.iter().map(text).collect::<Vec<_>>());
    assert_eq!(out.status.code(), Some(3));
    let said = String::from_utf8(out.stdout).unwrap();
    assert_eq!(said.lines().count(), cases.len());
    for (case, (now, then)) in cases.iter().zip(said.lines().zip(SAID.lines())) {
        assert_eq!(
            now, then,
            "{}: a recorded run that was told the old words, or ran the plan of the old digest, no longer replays: give the new ones to a new version of the loop plan",
            case["name"]
        );
    }
    assert_eq!(SAID.lines().count(), cases.len());
    for (case, line) in cases.iter().zip(said.lines()) {
        let typed = case["verdict"] == "typed";
        assert_eq!(
            line.starts_with("typed "),
            typed,
            "{}: {line}",
            case["name"]
        );
        assert_eq!(line.starts_with("untyped "), !typed, "{line}");
    }
    let typed: Vec<String> = cases
        .iter()
        .filter(|c| c["verdict"] == "typed")
        .map(text)
        .collect();
    assert_eq!(typed.len(), 8);
    assert_eq!(check(&typed).status.code(), Some(0));
    std::fs::remove_file(&file).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_om-loop"))
        .args(["call", "check"])
        .arg(&file)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
}
