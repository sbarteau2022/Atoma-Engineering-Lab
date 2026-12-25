//! Replay (G-HAR-2) of a run whose calls a real tool server answered: a
//! faithful log replays to the same bytes with no server, and each way of
//! editing a call's receipt or its intent is refused. The model's replies
//! are hand-built protocol cases.
//!
//! Provenance: written in this repository (first added in commit 39f8f03,
//! 2026-12-13, "Harness: capability gate at dispatch, tool packets, MCP stdio
//! executor"). Since 2026-12-25 on the agent loop (crate audit HAR-6).

use crate::common::*;
use om_harness::ir::harness::{Digest32, Dispatch, Ended};
use om_harness::ir::harness_loop::{Disposition, EntryKind, LoopEntryBody, LoopPlan};
use om_harness::{replay_loop, DeliverableStore, DirStore, LoopLog, LoopRun};

struct Base {
    plan: LoopPlan,
    run: LoopRun,
    store: DirStore,
    fixture: Fixture,
    _work: TempDir,
}

fn base() -> Base {
    let mut f = fixture("honest");
    let plan = f.plan(vec![
        f.grant("sha256", 2, 10_000, 4096),
        f.grant("echo", 2, 10_000, 4096),
    ]);
    let work = TempDir::new("replay");
    let mut store = store(work.path(), "a");
    let run = run(
        &f.engine(),
        &plan,
        vec![vec![hash(1)], vec![echo("two")]],
        &mut store,
    );
    Base {
        plan,
        run,
        store,
        fixture: f,
        _work: work,
    }
}

/// The bytes and the head of a log of `kinds`, renumbered and relinked so
/// that it is self-consistent. This is what a forger who can rewrite both
/// the log and the head can do; replay has to find the lie in what the
/// entries say.
fn forge(kinds: Vec<EntryKind>) -> (Vec<u8>, Digest32) {
    let mut out = b"om-loop-log".to_vec();
    out.extend_from_slice(&1u16.to_le_bytes());
    let mut prev = Digest32::ZERO;
    for (at, kind) in kinds.into_iter().enumerate() {
        let body = LoopEntryBody {
            prev,
            seq: at as u64,
            kind,
        }
        .encode();
        prev = sha(&body);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out.extend_from_slice(&prev.0);
    }
    (out, prev)
}

/// Why the chain with `edit` applied is refused, by the decoder or by the
/// replay. Panics if it replays.
fn refused(b: &mut Base, what: &str, edit: impl FnOnce(&mut Vec<EntryKind>)) -> String {
    let mut all = kinds(&b.run);
    edit(&mut all);
    let (bytes, head) = forge(all);
    match LoopLog::decode_verified(&bytes, head) {
        Err(e) => e.to_string(),
        Ok(log) => match replay_loop(&b.plan, &log, &mut b.store) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{what}: the forged chain replays"),
        },
    }
}

/// The first call's intent and receipt.
fn first_call(kinds: &mut [EntryKind]) -> (&mut Digest32, &mut Dispatch, &mut Disposition) {
    let mut intent = None;
    for k in kinds.iter_mut() {
        match k {
            EntryKind::Intent {
                executor, dispatch, ..
            } if intent.is_none() => intent = Some((executor, dispatch)),
            EntryKind::Turn(t) => {
                let (executor, dispatch) = intent.expect("an intent before the turn");
                return (executor, dispatch, &mut t.calls[0].disposition);
            }
            _ => {}
        }
    }
    panic!("no turn");
}

/// Edits what was dispatched, in the intent and in the receipt alike.
fn both(kinds: &mut [EntryKind], edit: impl Fn(&mut Dispatch)) {
    let (_, intent, receipt) = first_call(kinds);
    edit(intent);
    let Disposition::Ran { dispatch, .. } = receipt else {
        panic!("the first call did not run");
    };
    edit(dispatch);
}

#[test]
fn a_faithful_log_of_tool_calls_replays_with_no_server_and_the_forger_helper_is_faithful() {
    let mut b = base();
    let before = b.fixture.rig.tee_lines().len();
    let again = replay_loop(&b.plan, &b.run.log, &mut b.store).unwrap();
    assert_eq!(again.log.encode(), b.run.log.encode());
    assert_eq!(dispositions(&again), dispositions(&b.run));
    assert_eq!(b.fixture.rig.tee_lines().len(), before);
    // Each deliverable is the bytes the server sent, under their digest.
    for (at, line) in [(0usize, 2usize), (1, 3)] {
        let sent = result_span(&b.fixture.rig.tee_lines()[line]);
        let Disposition::Ran { output, .. } = dispositions(&again)[at] else {
            panic!("call {at} did not run");
        };
        assert_eq!(output, sha(&sent));
        assert_eq!(b.store.get(&output).unwrap().unwrap(), sent);
    }
    // The helper used by the tests below rebuilds the very same bytes, so a
    // refusal below is the edit's.
    assert_eq!(forge(kinds(&b.run)), (b.run.log.encode(), b.run.log.head()));
}

#[test]
fn a_receipt_naming_another_tool_or_other_arguments_is_refused() {
    let mut b = base();
    let other = b.fixture.id("fail");
    refused(&mut b, "another tool", |k| {
        both(k, |d| {
            if let Dispatch::Tool { tool, .. } = d {
                *tool = other;
            }
        })
    });
    refused(&mut b, "other arguments", |k| {
        both(k, |d| {
            if let Dispatch::Tool { args, .. } = d {
                *args = sha(b"other arguments");
            }
        })
    });
    refused(&mut b, "another argument length", |k| {
        both(k, |d| {
            if let Dispatch::Tool { args_len, .. } = d {
                *args_len += 1;
            }
        })
    });
}

#[test]
fn a_grant_use_that_is_not_the_plans_next_one_is_refused() {
    let mut b = base();
    // Intent and receipt agree with each other and say this was the second
    // call under the grant; the chain says it was the first.
    refused(&mut b, "another ordinal", |k| {
        both(k, |d| {
            if let Dispatch::Tool { grant: Some(g), .. } = d {
                g.ordinal = 2;
            }
        })
    });
    // The other capability grants `echo`; this call was `sha256`.
    refused(&mut b, "another capability", |k| {
        both(k, |d| {
            if let Dispatch::Tool { grant: Some(g), .. } = d {
                g.capability = 1 - g.capability;
            }
        })
    });
}

#[test]
fn a_receipt_without_its_intent_or_with_one_that_disagrees_is_refused() {
    let mut b = base();
    refused(&mut b, "no intent", |k| {
        let at = k
            .iter()
            .position(|e| matches!(e, EntryKind::Intent { .. }))
            .unwrap();
        k.remove(at);
    });
    refused(&mut b, "an intent for another executor", |k| {
        *first_call(k).0 = sha(b"another executor");
    });
}

#[test]
fn a_call_recorded_under_an_executor_its_grant_does_not_name_is_refused() {
    let mut b = base();
    let error = refused(&mut b, "another executor throughout", |k| {
        let (intent, _, receipt) = first_call(k);
        *intent = sha(b"another executor");
        if let Disposition::Ran { executor, .. } = receipt {
            *executor = sha(b"another executor");
        }
    });
    assert!(
        error.contains("an executor the grant does not name"),
        "{error}"
    );
    let error = refused(&mut b, "no executor", |k| {
        let (intent, _, receipt) = first_call(k);
        *intent = Digest32::ZERO;
        if let Disposition::Ran { executor, .. } = receipt {
            *executor = Digest32::ZERO;
        }
    });
    assert!(error.contains("executor"), "{error}");
}

#[test]
fn a_tool_call_that_ended_like_a_process_or_whose_output_is_not_held_is_refused() {
    let mut b = base();
    refused(&mut b, "a process's end", |k| {
        if let Disposition::Ran { ended, .. } = first_call(k).2 {
            *ended = Ended::Exited(0);
        }
    });
    let error = refused(&mut b, "an output never stored", |k| {
        if let Disposition::Ran { output, .. } = first_call(k).2 {
            *output = sha(b"never stored");
        }
    });
    assert!(error.contains("does not hold"), "{error}");
}

#[test]
fn a_chain_cut_after_an_intent_is_evidence_of_the_call_and_not_a_run() {
    // What is left when a run dies between an intent and its receipt, for a
    // holder that writes each entry out as it is minted.
    let mut b = base();
    let mut all = kinds(&b.run);
    let last = all
        .iter()
        .rposition(|k| matches!(k, EntryKind::Intent { .. }))
        .unwrap();
    all.truncate(last + 1);
    let (bytes, head) = forge(all);
    assert_eq!(
        bytes,
        b.run.log.encode()[..bytes.len()],
        "the cut chain is a prefix of the real one"
    );
    let cut = LoopLog::decode_verified(&bytes, head).unwrap();
    assert_eq!(cut.closed(), None);
    assert!(matches!(
        &cut.entries().last().unwrap().body().kind,
        EntryKind::Intent { executor, .. } if *executor == b.fixture.identity
    ));
    let error = replay_loop(&b.plan, &cut, &mut b.store).unwrap_err();
    assert!(error.to_string().contains("no Close entry"), "{error}");
}
