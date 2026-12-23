//! The runs of `evidence/m1/harness/`: the loop on Qwen3.5-0.8B (4 bit),
//! served by `om-server` on an M1, recorded by `om-loop-record`. They are
//! replayed here from their files alone, with no model and no executor.
//!
//! Provenance: written in this repository (packet A-1, 2026-12-17).

use super::common::*;
use om_harness::ir::harness::{Digest32, Ended, RefusalKind};
use om_harness::ir::harness_loop::{
    CallRefusal, Disposition, EntryKind, LoopOutcome, LoopPlan, SummaryLabel, TurnBody,
};
use om_harness::{replay_loop, DirStore, LoopLog};
use om_ir::OmError;
use std::fs;
use std::path::{Path, PathBuf};

fn evidence(run: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/m1/harness")
        .join(run)
}

fn digest(hex: &str) -> Digest32 {
    let hex = hex.trim();
    assert_eq!(hex.len(), 64, "{hex}");
    let mut d = [0; 32];
    for (i, b) in d.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
    }
    Digest32(d)
}

/// The plan, the log against its head, and a copy of the store.
fn files(run: &str) -> (LoopPlan, LoopLog, TempDir) {
    let from = evidence(run);
    let plan = LoopPlan::decode(&fs::read(from.join("plan.bin")).unwrap()).unwrap();
    let head = digest(&fs::read_to_string(from.join("loop.head")).unwrap());
    let log = LoopLog::read_verified(&from.join("loop.log"), head).unwrap();
    let copy = TempDir::new(run);
    for f in fs::read_dir(from.join("store")).unwrap() {
        let f = f.unwrap();
        fs::copy(f.path(), copy.path().join(f.file_name())).unwrap();
    }
    (plan, log, copy)
}

fn replay(plan: &LoopPlan, log: &LoopLog, store: &Path) -> Result<Vec<TurnBody>, OmError> {
    let again = replay_loop(plan, log, &mut DirStore::open(store).unwrap())?;
    assert_eq!(again.log.head(), log.head(), "another chain");
    assert_eq!(again.outcome, LoopOutcome::Finished);
    assert_eq!(again.summary.as_ref().unwrap().0, SummaryLabel::FinishClaim);
    Ok(again
        .log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t.clone()),
            _ => None,
        })
        .collect())
}

#[test]
fn the_three_step_run_replays_to_its_three_results_and_its_finish() {
    let (plan, log, store) = files("three-step");
    let turns = replay(&plan, &log, store.path()).unwrap();
    // What the three scripts print on macOS.
    let printed: [&[u8]; 3] = [b"", b"       3 words.txt\n", b"gamma\nbeta\nalpha\n"];
    assert_eq!(turns.len(), 4);
    for (turn, want) in turns.iter().zip(printed) {
        assert_eq!(turn.calls.len(), 1);
        assert_eq!(turn.calls[0].name, sha(b"shell"));
        let Disposition::Ran { ended, output, .. } = &turn.calls[0].disposition else {
            panic!("{:?}", turn.calls[0].disposition);
        };
        assert_eq!((ended, *output), (&Ended::Exited(0), sha(want)));
    }
    assert_eq!(turns[3].calls.len(), 1);
    assert!(matches!(
        turns[3].calls[0].disposition,
        Disposition::Finished { pass: None, .. }
    ));
}

#[test]
fn the_models_finish_beside_a_shell_call_was_refused_and_nothing_ran() {
    let (plan, log, store) = files("finish-beside");
    let turns = replay(&plan, &log, store.path()).unwrap();
    assert_eq!(turns.len(), 2);
    let names: Vec<Digest32> = turns[0].calls.iter().map(|c| c.name).collect();
    assert_eq!(names, [sha(b"shell"), sha(b"finish")]);
    for call in &turns[0].calls {
        assert_eq!(
            call.disposition,
            Disposition::Refused(CallRefusal::FinishBesideOthers)
        );
    }
    assert!(!log
        .entries()
        .iter()
        .any(|e| matches!(e.body().kind, EntryKind::Intent { .. })));
    // The finish alone in the next turn ended the run.
    assert!(matches!(
        turns[1].calls[..],
        [ref c] if matches!(c.disposition, Disposition::Finished { .. })
    ));
}

/// G-HAR-1 on a real model's call: the same plan, no executor to take it.
#[test]
fn with_no_executor_the_models_call_was_refused_and_no_pass_was_recorded() {
    let (plan, log, store) = files("no-executor");
    assert_eq!(plan.encode(), files("three-step").0.encode());
    let turns = replay(&plan, &log, store.path()).unwrap();
    assert_eq!(turns.len(), 2);
    assert!(matches!(
        turns[0].calls[..],
        [ref c] if matches!(
            c.disposition,
            Disposition::Gated { kind: RefusalKind::ExecutorNotAttached, .. }
        )
    ));
    // The model then claimed the work was done. The log keeps that as a claim.
    assert!(matches!(
        turns[1].calls[..],
        [ref c] if matches!(c.disposition, Disposition::Finished { pass: None, .. })
    ));
    assert!(!log
        .entries()
        .iter()
        .any(|e| matches!(e.body().kind, EntryKind::Intent { .. })));
}

/// The record alone is enough, and no less is. A reply of the model or an
/// output of a tool that is gone stops the replay. The requests and the
/// summary are not read: the replay makes them again, to the same bytes. A
/// changed file of either kind is never taken.
#[test]
fn replay_needs_the_replies_and_outputs_and_makes_the_rest_again() {
    for (run, want) in [
        ("three-step", (7, 5)),
        ("finish-beside", (2, 3)),
        ("no-executor", (2, 3)),
    ] {
        let (plan, log, store) = files(run);
        let names: Vec<PathBuf> = fs::read_dir(store.path())
            .unwrap()
            .map(|f| f.unwrap().path())
            .collect();
        let (mut needed, mut made_again) = (0, 0);
        for f in names {
            let bytes = fs::read(&f).unwrap();
            fs::remove_file(&f).unwrap();
            match replay(&plan, &log, store.path()) {
                Err(_) => needed += 1,
                Ok(_) => {
                    assert_eq!(fs::read(&f).unwrap(), bytes, "made again {f:?}");
                    made_again += 1;
                }
            }
            let mut changed = bytes.clone();
            match changed.last_mut() {
                Some(b) => *b ^= 1,
                None => changed.push(b'x'),
            }
            fs::write(&f, changed).unwrap();
            assert!(replay(&plan, &log, store.path()).is_err(), "changed {f:?}");
            fs::write(&f, bytes).unwrap();
        }
        assert_eq!((needed, made_again), want, "{run}");
        replay(&plan, &log, store.path()).unwrap();
    }
}

#[test]
fn the_transcripts_are_the_files_their_sums_name() {
    for (run, exchanges) in [("three-step", 4), ("finish-beside", 2), ("no-executor", 2)] {
        let dir = evidence(run);
        let sums = fs::read_to_string(dir.join("transcript.sha256")).unwrap();
        assert_eq!(sums.lines().count(), 3 * exchanges);
        for line in sums.lines() {
            let (hex, name) = line.split_once("  ").unwrap();
            let bytes = fs::read(dir.join("transcript").join(name)).unwrap();
            assert_eq!(sha(&bytes), digest(hex), "{run} {name}");
        }
    }
}
