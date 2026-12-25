//! The loop log and its replay: the file format, what verification refuses,
//! and replay equality. Replies are hand-built protocol cases (see
//! `agent_kit`); every tool result in these logs comes from a real process.
//!
//! Provenance: written in this repository (first added in commit 5a99349,
//! 2026-12-13, "Add the agent loop to om-harness with typed loop records in
//! om-ir").

use super::agent_kit::*;
use super::common::sha;
use om_harness::ir::harness_loop::{
    EntryKind, InputPoint, LoopEntryBody, LoopOutcome, LoopPlan, ModelFailureKind, StopReason,
    TurnBody, TurnShape,
};
use om_harness::{replay_loop, DeliverableStore, LoopLog, LoopRun};
use om_ir::digest::Digest32;
use om_ir::OmError;

fn text(e: OmError) -> String {
    match e {
        OmError::Refused(t) => t,
        other => panic!("not a refusal: {other}"),
    }
}

/// A run that goes through most of what the loop decides: a failed attempt
/// and its retry, a call with a real result, a schema refusal, a refused
/// finish beside another call, a cut reply, an idle turn, and a finish.
fn rich_run(rig: &mut Rig) -> (LoopPlan, LoopRun) {
    let plan = plan(parts());
    let cut = reply(
        "cut",
        vec![shell("c9", "touch cut")],
        StopReason::Length,
        usage(10, 256),
    );
    let mut model = HandBuilt::new(vec![
        Err(om_harness::ModelError::new(
            ModelFailureKind::RateLimited,
            "hand-built",
        )),
        Ok(calling(vec![
            echo("c1", "hello"),
            shell("c2", "echo out; exit 4"),
        ])),
        Ok(calling(vec![native("c3", "echo", &[])])),
        Ok(calling(vec![finish("c4", "x"), echo("c5", "y")])),
        Ok(cut),
        Ok(say("thinking")),
        Ok(calling(vec![finish("c6", "the claim")])),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::Finished);
    (plan, run)
}

#[test]
fn a_run_replays_to_the_same_chain() {
    let mut rig = Rig::new("replay");
    let (plan, run) = rich_run(&mut rig);
    let again = replay_loop(&plan, &run.log, &rig.store).unwrap();
    assert_eq!(again.log.head(), run.log.head());
    assert_eq!(again.log, run.log);
    assert_eq!(again.outcome, run.outcome);
    assert_eq!(again.summary, run.summary);
    assert_eq!(again.tokens, run.tokens);
    // The words of the one failed try are not in the chain. Replay has a
    // fault at the same turn and site, and its text says it was recorded.
    assert_eq!(run.faults.len(), 1);
    assert_eq!(run.faults[0].text, "hand-built");
    assert_eq!(again.faults.len(), 1);
    assert_eq!(
        (again.faults[0].turn, again.faults[0].site),
        (run.faults[0].turn, run.faults[0].site)
    );
    assert!(
        again.faults[0].text.starts_with("recorded failure"),
        "{}",
        again.faults[0].text
    );
}

#[test]
fn a_log_read_back_from_its_bytes_replays_too() {
    let mut rig = Rig::new("replay-bytes");
    let (plan, run) = rich_run(&mut rig);
    let bytes = run.log.encode();
    let read = LoopLog::decode_verified(&bytes, run.log.head()).unwrap();
    assert_eq!(read, run.log);
    replay_loop(&plan, &read, &rig.store).unwrap();
}

#[test]
fn replay_refuses_a_log_of_another_plan() {
    let mut rig = Rig::new("replay-plan");
    let (_, run) = rich_run(&mut rig);
    let mut other = parts();
    other.task = b"A different task.".to_vec();
    let err = text(replay_loop(&plan(other), &run.log, &rig.store).unwrap_err());
    assert!(
        err.starts_with("harness.loop.replay: the log is of another plan ("),
        "{err}"
    );
}

#[test]
fn replay_refuses_when_the_store_lacks_a_reply_the_log_names() {
    let mut rig = Rig::new("replay-missing");
    let (plan, run) = rich_run(&mut rig);
    let reply_digest = run
        .log
        .entries()
        .iter()
        .find_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => t.reply.map(|r| r.digest),
            _ => None,
        })
        .unwrap();
    let path = rig
        .dir
        .path()
        .join("store-loop")
        .join(format!("{reply_digest}"));
    std::fs::remove_file(&path).unwrap();
    let err = text(replay_loop(&plan, &run.log, &rig.store).unwrap_err());
    assert!(
        err.contains("the store does not hold bytes the log names"),
        "{err}"
    );
    assert!(err.contains(&format!("digest={reply_digest}")), "{err}");
}

/// HAR-2: replay reads the evidence and does not repair it. Each file of the
/// run's store is taken away in turn: every replay is refused by the file's
/// digest and an entry, and none writes to the store.
#[test]
fn replay_misses_every_file_the_run_stored_and_puts_none_back() {
    let mut rig = Rig::new("replay-missed");
    let (plan, run) = rich_run(&mut rig);
    assert_eq!(stored(&rig).len(), 15);
    misses_every_file(&rig, &plan, &run);
    // A request is only rebuilt, never read: its refusal names the entry
    // the machine was making.
    let request = run.log.entries().iter().find_map(|e| match &e.body().kind {
        EntryKind::Turn(t) => Some(t.request),
        _ => None,
    });
    let name = request.unwrap().to_string();
    let path = rig.dir.path().join("store-loop").join(&name);
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let before = stored(&rig);
    let err = text(replay_loop(&plan, &run.log, &rig.store).unwrap_err());
    assert_eq!(
        err,
        format!(
            "harness.loop.replay: the store does not hold bytes the machine rebuilt: the run's store lacks them, or this entry is not what the run recorded (entry=2, digest={name}, len={})",
            bytes.len()
        )
    );
    assert_eq!(stored(&rig), before);
    // Bytes the loop did not store are nobody's evidence: the text shown
    // for the finish is named in the record by a digest and never stored.
    std::fs::write(&path, &bytes).unwrap();
    rig.store.put(b"ok").unwrap();
    assert_eq!(unnoticed(&rig, &plan, &run), [b"ok".to_vec()]);
}

#[test]
fn replay_refuses_a_stored_result_that_was_changed() {
    let mut rig = Rig::new("replay-tamper");
    let (plan, run) = rich_run(&mut rig);
    let out = sha(b"hello\n");
    let path = rig.dir.path().join("store-loop").join(format!("{out}"));
    assert!(path.exists(), "the echo output is stored under its digest");
    std::fs::write(&path, b"HELLO\n").unwrap();
    let err = text(replay_loop(&plan, &run.log, &rig.store).unwrap_err());
    assert!(
        err.contains("do not hash to the digest they are named by"),
        "{err}"
    );
}

// ---------------------------------------------------- consistent forgeries

fn header() -> Vec<u8> {
    let mut out = b"om-loop-log".to_vec();
    out.extend_from_slice(&1u16.to_le_bytes());
    out
}

/// A log file for these kinds with `prev`, `seq` and digests all consistent,
/// and its head. A forger who can rewrite the file can do this; replay is
/// what notices the content is not what the loop would have written.
pub fn rechain(kinds: Vec<EntryKind>) -> (Vec<u8>, Digest32) {
    let mut out = header();
    let mut prev = Digest32::ZERO;
    for (seq, kind) in kinds.into_iter().enumerate() {
        let body = LoopEntryBody {
            prev,
            seq: seq as u64,
            kind,
        };
        let encoded = body.encode();
        let digest = sha(&encoded);
        out.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
        out.extend_from_slice(&encoded);
        out.extend_from_slice(&digest.0);
        prev = digest;
    }
    (out, prev)
}

pub fn kinds_of(run: &LoopRun) -> Vec<EntryKind> {
    run.log
        .entries()
        .iter()
        .map(|e| e.body().kind.clone())
        .collect()
}

pub fn forged_replay(
    rig: &mut Rig,
    plan: &LoopPlan,
    run: &LoopRun,
    edit: impl Fn(&mut Vec<EntryKind>),
) -> String {
    let mut kinds = kinds_of(run);
    edit(&mut kinds);
    let (bytes, head) = rechain(kinds);
    let log = LoopLog::decode_verified(&bytes, head).expect("the forgery is a consistent chain");
    text(replay_loop(plan, &log, &rig.store).unwrap_err())
}

fn first_turn(kinds: &mut [EntryKind]) -> &mut TurnBody {
    for k in kinds.iter_mut() {
        if let EntryKind::Turn(t) = k {
            return t;
        }
    }
    panic!("no turn");
}

#[test]
fn replay_names_the_first_entry_of_a_consistent_forgery() {
    let mut rig = Rig::new("replay-forged");
    let (plan, run) = rich_run(&mut rig);
    let turn_index = kinds_of(&run)
        .iter()
        .position(|k| matches!(k, EntryKind::Turn(_)))
        .unwrap();

    // A token total that is not the sum of what was reported.
    let err = forged_replay(&mut rig, &plan, &run, |k| first_turn(k).tokens_total += 1);
    assert!(
        err.contains("an entry differs") && err.contains(&format!("entry={turn_index},")),
        "{err}"
    );

    // A request digest that is not the request the loop builds.
    let err = forged_replay(&mut rig, &plan, &run, |k| first_turn(k).request.0[0] ^= 1);
    assert!(err.contains(&format!("entry={turn_index},")), "{err}");

    // A call whose shown text is not the text the loop shows.
    let err = forged_replay(&mut rig, &plan, &run, |k| {
        first_turn(k).calls[0].shown.0[3] ^= 1
    });
    assert!(err.contains(&format!("entry={turn_index},")), "{err}");

    // A tail notice the loop would not have added.
    let err = forged_replay(&mut rig, &plan, &run, |k| {
        first_turn(k).tail_notice = Some(om_harness::ir::harness_loop::NoticeRole::IdleContinue)
    });
    assert!(err.contains("an entry differs"), "{err}");

    // A different outcome at the close.
    let last = kinds_of(&run).len() - 1;
    let err = forged_replay(&mut rig, &plan, &run, |k| {
        let n = k.len() - 1;
        if let EntryKind::Close { outcome, .. } = &mut k[n] {
            *outcome = LoopOutcome::TurnLimit;
        }
    });
    assert!(err.contains(&format!("entry={last},")), "{err}");
}

/// A forged entry early in the log and bytes missing for a later one: the
/// entry is what is reported, since it comes first and says more.
#[test]
fn a_forged_entry_is_named_before_bytes_that_are_missing_after_it() {
    let mut rig = Rig::new("replay-forged-missing");
    let (plan, run) = rich_run(&mut rig);
    let turns: Vec<(usize, Digest32)> = kinds_of(&run)
        .iter()
        .enumerate()
        .filter_map(|(at, k)| match k {
            EntryKind::Turn(t) => Some((at, t.request)),
            _ => None,
        })
        .collect();
    let later = turns[1].1.to_string();
    std::fs::remove_file(rig.dir.path().join("store-loop").join(&later)).unwrap();
    let missing = text(replay_loop(&plan, &run.log, &rig.store).unwrap_err());
    assert!(missing.contains(&later), "{missing}");
    let err = forged_replay(&mut rig, &plan, &run, |k| first_turn(k).tokens_total += 1);
    let named = format!(
        "harness.loop.replay: an entry differs (entry={},",
        turns[0].0
    );
    assert!(err.starts_with(&named), "{err}");
}

#[test]
fn replay_refuses_a_log_cut_off_before_its_close() {
    let mut rig = Rig::new("replay-cut");
    let (plan, run) = rich_run(&mut rig);
    let mut kinds = kinds_of(&run);
    kinds.pop();
    let (bytes, head) = rechain(kinds);
    let log = LoopLog::decode_verified(&bytes, head).unwrap();
    assert_eq!(log.closed(), None);
    let err = text(replay_loop(&plan, &log, &rig.store).unwrap_err());
    assert!(err.contains("the log has no Close entry"), "{err}");
}

#[test]
fn replay_refuses_a_log_that_reads_the_clock_less_often_than_the_loop_does() {
    let mut rig = Rig::new("replay-readings");
    let (plan, run) = rich_run(&mut rig);
    let err = forged_replay(&mut rig, &plan, &run, |k| {
        let at = k
            .iter()
            .rposition(|e| matches!(e, EntryKind::Input { .. }))
            .unwrap();
        k.remove(at);
    });
    assert!(
        err.contains("the loop read the run control more often than the log records"),
        "{err}"
    );
}

#[test]
fn replay_refuses_an_empty_log() {
    let rig = Rig::new("replay-empty");
    let plan = plan(parts());
    let log = LoopLog::decode_verified(&header(), Digest32::ZERO).unwrap();
    assert!(log.is_empty());
    let err = text(replay_loop(&plan, &log, &rig.store).unwrap_err());
    assert!(err.contains("the log is empty"), "{err}");
}

// ----------------------------------------------------------------- the file

fn small_run(rig: &mut Rig) -> LoopRun {
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![
        calling(vec![echo("c1", "x")]),
        calling(vec![finish("c2", "done")]),
    ]);
    rig.run(&plan, &mut model, &mut Clock::ticking(10))
}

#[test]
fn a_log_file_is_written_once_and_read_back_against_its_head() {
    let mut rig = Rig::new("file");
    let run = small_run(&mut rig);
    let path = rig.dir.path().join("loop.log");
    let head = run.log.write_new(&path).unwrap();
    assert_eq!(head, run.log.head());
    let read = LoopLog::read_verified(&path, head).unwrap();
    assert_eq!(read, run.log);
    let err = text(run.log.write_new(&path).unwrap_err());
    assert!(err.contains("cannot create the log file"), "{err}");
    let err = text(LoopLog::read_verified(&path, sha(b"another head")).unwrap_err());
    assert!(
        err.contains("the log's head is not the head the caller holds"),
        "{err}"
    );
    let err = text(LoopLog::read_verified(&rig.dir.path().join("none.log"), head).unwrap_err());
    assert!(err.contains("cannot read the log file"), "{err}");
}

#[test]
fn every_flipped_bit_of_a_log_file_is_refused() {
    let mut rig = Rig::new("flip");
    let run = small_run(&mut rig);
    let bytes = run.log.encode();
    let head = run.log.head();
    for bit in 0..bytes.len() * 8 {
        let mut bad = bytes.clone();
        bad[bit / 8] ^= 1 << (bit % 8);
        assert!(
            LoopLog::decode_verified(&bad, head).is_err(),
            "a flip of bit {bit} (byte {}) was accepted",
            bit / 8
        );
    }
}

#[test]
fn every_truncation_and_every_extension_of_a_log_file_is_refused() {
    let mut rig = Rig::new("trunc");
    let run = small_run(&mut rig);
    let bytes = run.log.encode();
    let head = run.log.head();
    for len in 0..bytes.len() {
        let err = LoopLog::decode_verified(&bytes[..len], head);
        assert!(err.is_err(), "a log cut to {len} bytes was accepted");
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(LoopLog::decode_verified(&longer, head).is_err());
    assert!(LoopLog::decode_verified(&bytes, head).is_ok());
}

#[test]
fn a_log_with_another_magic_version_or_an_oversize_frame_is_refused_with_its_offset() {
    let mut rig = Rig::new("header");
    let run = small_run(&mut rig);
    let bytes = run.log.encode();
    let head = run.log.head();

    let mut bad = bytes.clone();
    bad[0] ^= 0xff;
    let err = text(LoopLog::decode_verified(&bad, head).unwrap_err());
    assert!(
        err.contains("the input is not a loop log") && err.contains("offset=0"),
        "{err}"
    );

    let mut bad = bytes.clone();
    bad[11] = 2;
    let err = text(LoopLog::decode_verified(&bad, head).unwrap_err());
    assert!(
        err.contains("unknown log version") && err.contains("offset=11"),
        "{err}"
    );

    let mut bad = bytes.clone();
    bad[13..17].copy_from_slice(&70_000u32.to_le_bytes());
    let err = text(LoopLog::decode_verified(&bad, head).unwrap_err());
    assert!(
        err.contains("an entry body is longer than the limit") && err.contains("offset=13"),
        "{err}"
    );

    let err = text(LoopLog::decode_verified(&bytes[..5], head).unwrap_err());
    assert!(err.contains("input ends inside the header"), "{err}");
}

fn open() -> EntryKind {
    EntryKind::Open {
        plan: sha(b"plan"),
        model: sha(b"model"),
        window: 1000,
    }
}

fn input(turn: u32) -> EntryKind {
    EntryKind::Input {
        turn,
        point: InputPoint::TurnStart,
        elapsed_millis: 1,
        cancelled: false,
    }
}

fn turn(n: u32) -> EntryKind {
    EntryKind::Turn(TurnBody {
        turn: n,
        shape: TurnShape::Normal,
        lead_notice: None,
        request: sha(b"request"),
        request_len: 7,
        failures: Vec::new(),
        reply: None,
        tail_notice: None,
        calls: Vec::new(),
        tokens_total: 0,
        tool_calls_total: 0,
        idle_turns: 0,
    })
}

fn close() -> EntryKind {
    EntryKind::Close {
        outcome: LoopOutcome::TurnLimit,
        turns: 0,
        tool_calls: 0,
        tokens: 0,
        summary: None,
    }
}

fn refused_order(kinds: Vec<EntryKind>) -> String {
    let (bytes, head) = rechain(kinds);
    text(LoopLog::decode_verified(&bytes, head).unwrap_err())
}

#[test]
fn a_chain_that_is_consistent_but_not_in_the_order_of_a_run_is_refused() {
    let (bytes, head) = rechain(vec![open(), input(1), turn(1), close()]);
    assert!(
        LoopLog::decode_verified(&bytes, head).is_ok(),
        "the control order is accepted"
    );

    let err = refused_order(vec![close()]);
    assert!(
        err.contains("the first entry is not an Open") && err.contains("entry=0"),
        "{err}"
    );
    let err = refused_order(vec![open(), open()]);
    assert!(
        err.contains("an Open entry that is not the first") && err.contains("entry=1"),
        "{err}"
    );
    let err = refused_order(vec![open(), close(), input(1)]);
    assert!(
        err.contains("an entry after the Close") && err.contains("entry=2"),
        "{err}"
    );
    let err = refused_order(vec![open(), input(2)]);
    assert!(
        err.contains("does not belong to the turn in progress"),
        "{err}"
    );
    let err = refused_order(vec![open(), turn(2)]);
    assert!(
        err.contains("a turn receipt that is not the next turn"),
        "{err}"
    );
    let err = refused_order(vec![open(), turn(1), turn(1)]);
    assert!(
        err.contains("a turn receipt that is not the next turn") && err.contains("entry=2"),
        "{err}"
    );
    let err = refused_order(vec![open(), turn(1), input(1)]);
    assert!(
        err.contains("does not belong to the turn in progress"),
        "{err}"
    );
}

#[test]
fn a_body_that_does_not_decode_names_its_entry() {
    // A frame whose bytes hash to its digest but are not a loop entry.
    let junk = b"junk bytes".to_vec();
    let digest = sha(&junk);
    let mut file = header();
    file.extend_from_slice(&(junk.len() as u32).to_le_bytes());
    file.extend_from_slice(&junk);
    file.extend_from_slice(&digest.0);
    let err = text(LoopLog::decode_verified(&file, digest).unwrap_err());
    assert!(
        err.contains("a frame body is not a loop entry") && err.contains("entry=0"),
        "{err}"
    );

    // A real magic but a body cut short.
    let (good, _) = rechain(vec![open()]);
    let body_len = u32::from_le_bytes(good[13..17].try_into().unwrap()) as usize;
    let cut = good[17..17 + body_len - 3].to_vec();
    let digest = sha(&cut);
    let mut file = header();
    file.extend_from_slice(&(cut.len() as u32).to_le_bytes());
    file.extend_from_slice(&cut);
    file.extend_from_slice(&digest.0);
    let err = text(LoopLog::decode_verified(&file, digest).unwrap_err());
    assert!(
        err.contains("an entry body is malformed") && err.contains("entry=0"),
        "{err}"
    );
}

#[test]
fn what_a_run_stores_is_what_replay_needs() {
    // The request, the reply and the result of every call are in the store
    // under the digests the log holds.
    let mut rig = Rig::new("stored");
    let (_, run) = rich_run(&mut rig);
    for e in run.log.entries() {
        if let EntryKind::Turn(t) = &e.body().kind {
            assert!(
                rig.store.get(&t.request).unwrap().is_some(),
                "request of turn {}",
                t.turn
            );
            if let Some(r) = &t.reply {
                assert!(
                    rig.store.get(&r.digest).unwrap().is_some(),
                    "reply of turn {}",
                    t.turn
                );
            }
        }
    }
    let summary = run.log.entries().last().unwrap();
    let EntryKind::Close {
        summary: Some(s), ..
    } = &summary.body().kind
    else {
        panic!("no summary");
    };
    assert_eq!(rig.store.get(&s.digest).unwrap().unwrap(), b"the claim");
}

// ---------------------------------- chain links found by mutation

/// The frames of a log file: the length, the body and the digest of each.
fn frames(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut at = header().len();
    while at < bytes.len() {
        let len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let end = at + 4 + len + 32;
        out.push(bytes[at..end].to_vec());
        at = end;
    }
    out
}

#[test]
fn an_entry_taken_from_another_run_breaks_the_link_of_the_entry_after_it() {
    // Two runs of the same shape that differ in what the model said. Every
    // frame of the spliced file is internally consistent and in its place;
    // only the link from the entry after the splice to the entry before it
    // is wrong. The head is the genuine one, because the last frame is.
    let mut rig = Rig::new("splice");
    let a = small_run(&mut rig);
    let plan_b = plan(parts());
    let mut model_b = HandBuilt::replies(vec![
        calling(vec![echo("c1", "a different text")]),
        calling(vec![finish("c2", "done")]),
    ]);
    let b = rig.run(&plan_b, &mut model_b, &mut Clock::ticking(10));
    let fa = frames(&a.log.encode());
    let fb = frames(&b.log.encode());
    assert_eq!(fa.len(), fb.len(), "the two runs have the same shape");
    let k = (0..fa.len())
        .find(|i| fa[*i] != fb[*i])
        .expect("the runs differ");
    assert!(
        k + 1 < fa.len(),
        "the first difference is not the last entry"
    );
    let mut spliced = header();
    for (i, frame) in fa.iter().enumerate() {
        spliced.extend_from_slice(if i == k { &fb[k] } else { frame });
    }
    let err = text(LoopLog::decode_verified(&spliced, a.log.head()).unwrap_err());
    assert!(err.contains("does not link to the one before it"), "{err}");
}

#[test]
fn a_chain_whose_sequence_numbers_are_not_positions_is_refused() {
    // A forger who recomputes every prev and digest still has to number the
    // entries by position.
    let mut rig = Rig::new("seq");
    let run = small_run(&mut rig);
    let kinds = kinds_of(&run);
    let mut out = header();
    let mut prev = Digest32::ZERO;
    for (index, kind) in kinds.into_iter().enumerate() {
        let seq = if index == 3 { 4 } else { index as u64 };
        let encoded = LoopEntryBody { prev, seq, kind }.encode();
        let digest = sha(&encoded);
        out.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
        out.extend_from_slice(&encoded);
        out.extend_from_slice(&digest.0);
        prev = digest;
    }
    let err = text(LoopLog::decode_verified(&out, prev).unwrap_err());
    assert!(err.contains("sequence number is not its position"), "{err}");
}
