//! The coordinator side of the brigade coordinator (packet COORD-2,
//! `evidence/review/coord-r22.txt` sections 3.1, 3.4 and 3.5) against chains
//! minted by the real loop.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-2, from
//! evidence/review/coord-r22.txt. The model replies are a hand-built
//! protocol case (see `agent_kit`); the calls run on the real process
//! executor (`/bin/sh`). The proposal and done messages are built here with
//! the `om_harness::ir::harness_loop::bus` encoding, as the loop side (packet
//! COORD-1, not on this branch) will send them.

use super::agent_kit::*;
use super::membus::MemBus;
use om_coord::{
    read_tap_chain, replay_coordinator, CoordLog, Coordinator, SpoolCoordinator, SpoolEndpoint,
};
use om_harness::agent::ports::BusPort;
use om_harness::ir::harness_loop::bus::{
    BusBody, BusMessage, CoordKind, CoordinatorPolicy, Proposal, Signal, Trigger, Verdict,
};
use om_harness::ir::harness_loop::{EntryKind, LoopOutcome};
use om_harness::{sha256, DirStore, LoopLog};
use om_ir::digest::Digest32;
use std::cell::RefCell;
use std::rc::Rc;

fn agents() -> Vec<Vec<u8>> {
    vec![b"a".to_vec(), b"b".to_vec()]
}

/// The index just past the receipt of turn `n`.
fn through_turn(log: &LoopLog, n: u32) -> usize {
    log.entries()
        .iter()
        .position(|e| matches!(&e.body().kind, EntryKind::Turn(t) if t.turn == n))
        .expect("the turn has a receipt")
        + 1
}

fn down(bytes: &[u8]) -> BusMessage {
    let m = BusMessage::decode(bytes).unwrap();
    assert!(!m.body.is_up());
    m
}

/// Agent a calls the same failing command four times, then finishes.
fn thrashing_run(tag: &str) -> (Rig, LoopLog) {
    let mut rig = Rig::new(tag);
    let p = plan(parts());
    let mut model = HandBuilt::replies(vec![
        calling(vec![shell("c1", "exit 3")]),
        calling(vec![shell("c2", "exit 3")]),
        calling(vec![shell("c3", "exit 3")]),
        calling(vec![shell("c4", "exit 3")]),
        calling(vec![finish("fin", "gave up")]),
    ]);
    let run = rig.run(&p, &mut model, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::Finished);
    (rig, run.log)
}

#[test]
fn a_real_thrashing_chain_is_nudged_once_per_signal_and_the_record_replays() {
    let (rig, log) = thrashing_run("coord-thrash");
    let store = DirStore::open(rig.dir.path().join("coord-store")).unwrap();
    let policy = CoordinatorPolicy::with_defaults(4);
    let mut bus = MemBus::new(&agents()).unwrap();
    let mut a = bus.endpoint(b"a").unwrap();
    let mut c = Coordinator::open(policy, &agents(), store, None).unwrap();

    // Through turn 2: two repeats, two failures. Nothing.
    a.publish(&log.prefix(through_turn(&log, 2)).unwrap())
        .unwrap();
    assert_eq!(c.pump(&mut bus).unwrap().sent, 0);
    assert!(a.poll().unwrap().is_empty());

    // Through turn 3: the third repeat (k = 3) is a nudge; three failures
    // are one short of the streak (f = 4).
    a.publish(&log.prefix(through_turn(&log, 3)).unwrap())
        .unwrap();
    let pumped = c.pump(&mut bus).unwrap();
    assert_eq!((pumped.read, pumped.sent), (1, 1));
    let got = a.poll().unwrap();
    let m = down(&got[0]);
    assert_eq!(m.run, log.entries()[0].digest());
    let BusBody::Nudge {
        signal,
        evidence,
        text,
    } = m.body
    else {
        panic!("not a nudge")
    };
    assert_eq!(signal, Signal::RepeatedCall);
    let turns: Vec<(u32, u32)> = evidence.iter().map(|c| (c.turn, c.call)).collect();
    assert_eq!(turns, [(1, 0), (2, 0), (3, 0)]);
    assert!(String::from_utf8(text).unwrap().contains("3 times"));

    // Through turn 4: the fourth failure is the failing-calls nudge. The
    // repeat nudge has not been taken in (no Inbox entries in this chain),
    // so the fourth repeat sends nothing more.
    a.publish(&log.prefix(through_turn(&log, 4)).unwrap())
        .unwrap();
    assert_eq!(c.pump(&mut bus).unwrap().sent, 1);
    let got = a.poll().unwrap();
    assert_eq!(got.len(), 1);
    let m = down(&got[0]);
    assert_eq!(m.seq, 2);
    assert!(matches!(
        m.body,
        BusBody::Nudge {
            signal: Signal::FailingCalls,
            ..
        }
    ));

    // The rest, the finish and the close: read, nothing sent.
    a.publish(&log).unwrap();
    let pumped = c.pump(&mut bus).unwrap();
    assert_eq!((pumped.read, pumped.sent), (1, 0));

    let closed = c.close().unwrap();
    let bytes = closed.log.encode();
    let record = CoordLog::decode_verified(&bytes, closed.log.head()).unwrap();
    let replayed = replay_coordinator(&record, &policy, &closed.store, &[(b"a", &log)]).unwrap();
    assert_eq!(replayed.head, record.head());
    assert_eq!(replayed.sent, 2);

    // A chain cut before the record's last read: refused, naming the read.
    let short = log.prefix(through_turn(&log, 4)).unwrap();
    let e = replay_coordinator(&record, &policy, &closed.store, &[(b"a", &short)])
        .unwrap_err()
        .to_string();
    assert!(e.contains("further than the chain given"), "{e}");
    // A stricter policy: refused at the open.
    let stricter = CoordinatorPolicy {
        repeat_count: 4,
        ..policy
    };
    let e = replay_coordinator(&record, &stricter, &closed.store, &[(b"a", &log)])
        .unwrap_err()
        .to_string();
    assert!(e.contains("entry=0"), "{e}");
}

/// The same thrashing chain over the spool bus (packet COORD-3): the
/// endpoint writes each sealed entry to its tap as the loop would, the
/// coordinator reads the tap from the files, its nudges land in `down/`, the
/// tap reads back as the chain, and the record replays.
#[test]
fn a_real_chain_tapped_through_the_spool_is_nudged_and_reads_back_whole() {
    let (rig, log) = thrashing_run("coord-spool");
    let root = rig.dir.path().join("spool");
    let store = DirStore::open(rig.dir.path().join("coord-store")).unwrap();
    let policy = CoordinatorPolicy::with_defaults(4);
    let mut side = SpoolCoordinator::open(&root, &agents()).unwrap();
    let mut a = SpoolEndpoint::open(&root, b"a").unwrap();
    let mut c = Coordinator::open(policy, &agents(), store, None).unwrap();

    let three = through_turn(&log, 3);
    for e in &log.entries()[..three] {
        a.sealed(e).unwrap();
    }
    // An entry out of order is refused before anything is written.
    let e = a.sealed(&log.entries()[three + 1]).unwrap_err().to_string();
    assert!(e.contains("not the next"), "{e}");
    let pumped = c.pump(&mut side).unwrap();
    assert_eq!((pumped.read, pumped.sent), (1, 1));
    let got = a.poll().unwrap();
    assert_eq!(got.len(), 1);
    assert!(matches!(
        down(&got[0]).body,
        BusBody::Nudge {
            signal: Signal::RepeatedCall,
            ..
        }
    ));
    let four = through_turn(&log, 4);
    for e in &log.entries()[three..four] {
        a.sealed(e).unwrap();
    }
    assert_eq!(c.pump(&mut side).unwrap().sent, 1);
    for e in &log.entries()[four..] {
        a.sealed(e).unwrap();
    }
    let pumped = c.pump(&mut side).unwrap();
    assert_eq!((pumped.read, pumped.sent), (1, 0));

    let tapped = read_tap_chain(&root, b"a").unwrap().expect("a tapped");
    assert_eq!(tapped.head(), log.head());
    assert_eq!(tapped.entries().len(), log.entries().len());
    assert!(read_tap_chain(&root, b"b").unwrap().is_none());

    let closed = c.close().unwrap();
    let replayed =
        replay_coordinator(&closed.log, &policy, &closed.store, &[(b"a", &tapped)]).unwrap();
    assert_eq!((replayed.head, replayed.sent), (closed.log.head(), 2));

    // A frame edited on disk: the reader names the file and the frame.
    let tap = root.join("a").join("tap.log");
    let mut bytes = std::fs::read(&tap).unwrap();
    let second = 36 + u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
    bytes[second + 5] ^= 1;
    std::fs::write(&tap, bytes).unwrap();
    let e = read_tap_chain(&root, b"a").unwrap_err().to_string();
    assert!(
        e.contains(&tap.display().to_string()) && e.contains("frame=1"),
        "{e}"
    );
}

fn proposal(approach: &str) -> Proposal {
    Proposal {
        goal: sha256(b"Do the task."),
        number: 1,
        trigger: Trigger::StallLimit { stalled: 2 },
        tried: vec![(1, Digest32([3; 32]))],
        findings: vec![Digest32([4; 32])],
        failed_calls: vec![],
        known: vec![],
        why: b"the command exits 3 every time".to_vec(),
        approach: approach.as_bytes().to_vec(),
        research: None,
        hypothesis: None,
        ask: None,
        grant: None,
    }
}

#[test]
fn a_proposal_sent_on_the_in_process_bus_is_answered_during_the_wait() {
    let (rig, log_a) = thrashing_run("coord-wait");
    let store = DirStore::open(rig.dir.path().join("coord-store")).unwrap();
    let policy = CoordinatorPolicy::with_defaults(4);
    let bus = MemBus::new(&agents()).unwrap();
    let mut a = bus.endpoint(b"a").unwrap();
    let mut b = bus.endpoint(b"b").unwrap();
    let coord = Rc::new(RefCell::new(
        Coordinator::open(policy, &agents(), store, None).unwrap(),
    ));
    {
        let (coord, mut side) = (coord.clone(), bus.clone());
        bus.set_pump(move || coord.borrow_mut().pump(&mut side).map(|_| ()));
    }

    // b's chain: its open, from a real run that finishes at once.
    let mut rig_b = Rig::new("coord-wait-b");
    let run_b = rig_b.run(
        &plan(parts()),
        &mut HandBuilt::replies(vec![finish_reply()]),
        &mut Clock::ticking(10),
    );
    let open_b = run_b.log.prefix(1).unwrap();
    b.publish(&open_b).unwrap();
    a.publish(&log_a.prefix(1).unwrap()).unwrap();

    // a proposes, then waits: the pump reads both taps, takes the proposal
    // and answers it before the wait returns.
    let run_a = log_a.entries()[0].digest();
    let pa = BusMessage {
        agent: b"a".to_vec(),
        run: run_a,
        seq: 1,
        body: BusBody::Proposal(Box::new(proposal("retry with a guard"))),
    }
    .encode()
    .unwrap();
    a.send(&pa).unwrap();
    let got = a.wait(30_000).unwrap();
    assert_eq!(got.len(), 1);
    let BusBody::Answer {
        proposal: p,
        verdict,
    } = down(&got[0]).body
    else {
        panic!("not an answer")
    };
    assert_eq!((p, verdict), (sha256(&pa), Verdict::Approve));

    // a proposes again (it failed with the guard); b then proposes the guard
    // for the same goal and is amended with a's evidence.
    let pa2 = BusMessage {
        agent: b"a".to_vec(),
        run: run_a,
        seq: 2,
        body: BusBody::Proposal(Box::new(Proposal {
            number: 2,
            ..proposal("read the script first")
        })),
    }
    .encode()
    .unwrap();
    a.send(&pa2).unwrap();
    assert_eq!(a.wait(30_000).unwrap().len(), 1);
    let pb = BusMessage {
        agent: b"b".to_vec(),
        run: open_b.entries()[0].digest(),
        seq: 1,
        body: BusBody::Proposal(Box::new(proposal("retry with a guard"))),
    }
    .encode()
    .unwrap();
    b.send(&pb).unwrap();
    let got = b.wait(30_000).unwrap();
    let BusBody::Answer {
        verdict: Verdict::Amend(text),
        ..
    } = down(&got[0]).body
    else {
        panic!("not an amend")
    };
    let text = String::from_utf8(text).unwrap();
    assert!(text.contains("agent a"), "{text}");
    assert!(text.contains(&sha256(&pa2).to_string()), "{text}");

    // Close and replay the whole exchange with no bus.
    bus.clear_pump();
    let closed = Rc::try_unwrap(coord)
        .ok()
        .expect("the pump's hold was dropped")
        .into_inner()
        .close()
        .unwrap();
    let took = closed
        .log
        .entries()
        .iter()
        .filter(|e| matches!(e.body().kind, CoordKind::Took { .. }))
        .count();
    assert_eq!(took, 3);
    replay_coordinator(
        &closed.log,
        &policy,
        &closed.store,
        &[(b"a", &log_a), (b"b", &run_b.log)],
    )
    .unwrap();
}

/// A regulator port for the tests: it proposes the option of fewest tokens
/// and names each verdict by its count.
struct Least(u64);

impl om_harness::agent::RegulatorPort for Least {
    fn decide(
        &mut self,
        point: om_harness::ir::harness_loop::LoopPoint,
        _turn: u32,
        default: u16,
        options: &[om_harness::agent::LoopOption],
    ) -> Result<om_harness::agent::LoopVerdict, om_ir::OmError> {
        assert_eq!(point, om_harness::ir::harness_loop::LoopPoint::Nudge);
        assert_eq!(default, 1);
        self.0 += 1;
        let best = options.iter().min_by_key(|o| (o.tokens, o.value)).unwrap();
        Ok(om_harness::agent::LoopVerdict {
            proposed: best.value,
            receipt: sha256(&self.0.to_le_bytes()),
        })
    }
}

/// Packet GOV-5: a governed coordinator mints a `Governed` entry right
/// before each nudge's `Sent`; the nudges' bytes are the ungoverned
/// coordinator's; the record replays; recovery from the journal asks a
/// fresh regulator again and reaches the same chain, and is refused without
/// one; a coordinator is governed from its first message or not at all.
#[test]
fn a_governed_coordinator_records_a_verdict_before_each_nudge() {
    let (rig, log) = thrashing_run("coord-governed");
    let policy = CoordinatorPolicy::with_defaults(4);
    let run = |governed: bool, journal: Option<&std::path::Path>| {
        let store = DirStore::open(rig.dir.path().join(format!("store-{governed}"))).unwrap();
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut a = bus.endpoint(b"a").unwrap();
        let mut port = Least(0);
        let mut c = match journal {
            None => Coordinator::open(policy, &agents(), store, None).unwrap(),
            Some(j) => Coordinator::open_journaled(policy, &agents(), store, None, j).unwrap(),
        };
        if governed {
            c.govern(&mut port).unwrap();
        }
        for turn in 3..=4 {
            a.publish(&log.prefix(through_turn(&log, turn)).unwrap())
                .unwrap();
            c.pump(&mut bus).unwrap();
        }
        let got = a.poll().unwrap();
        let closed = c.close().unwrap();
        (got, closed)
    };
    let (plain, _) = run(false, None);
    let (governed, closed) = run(true, None);
    assert_eq!(plain.len(), 2);
    assert_eq!(plain, governed, "the nudges' bytes do not change");
    let kinds: Vec<_> = closed
        .log
        .entries()
        .iter()
        .map(|e| e.body().kind.clone())
        .collect();
    let at: Vec<usize> = kinds
        .iter()
        .enumerate()
        .filter(|(_, k)| matches!(k, CoordKind::Governed { .. }))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(at.len(), plain.len());
    for i in &at {
        assert!(matches!(kinds[i + 1], CoordKind::Sent { body: 0x11, .. }));
        assert!(matches!(
            kinds[*i],
            CoordKind::Governed { nudge: false, .. }
        ));
    }
    let record = CoordLog::decode_verified(&closed.log.encode(), closed.log.head()).unwrap();
    let cut = log.prefix(through_turn(&log, 4)).unwrap();
    let replayed = replay_coordinator(&record, &policy, &closed.store, &[(b"a", &cut)]).unwrap();
    assert_eq!(replayed.head, record.head());

    // Recovery: a journal left open, recovered with a fresh regulator.
    let journal = rig.dir.path().join("coord-governed.log");
    {
        let store = DirStore::open(rig.dir.path().join("store-journal")).unwrap();
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut a = bus.endpoint(b"a").unwrap();
        let mut port = Least(0);
        let mut c = Coordinator::open_journaled(policy, &agents(), store, None, &journal).unwrap();
        c.govern(&mut port).unwrap();
        for turn in 3..=4 {
            a.publish(&log.prefix(through_turn(&log, turn)).unwrap())
                .unwrap();
            c.pump(&mut bus).unwrap();
        }
        // Dies here: never closed.
    }
    let store = || DirStore::open(rig.dir.path().join("store-journal")).unwrap();
    let e = Coordinator::recover(&journal, policy, &agents(), store(), None, &[(b"a", &cut)])
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("recover_governed"), "{e}");
    let mut fresh = Least(0);
    let (c, found) = Coordinator::recover_governed(
        &journal,
        policy,
        &agents(),
        store(),
        None,
        &[(b"a", &cut)],
        &mut fresh,
    )
    .unwrap();
    assert_eq!(found.completed, 0);
    assert_eq!(found.entries_on_disk, c.log().len());
    drop(c);
    assert_eq!(
        fresh.0,
        at.len() as u64,
        "every journaled nudge was decided again"
    );

    // Governed after a message went down: refused.
    let store = DirStore::open(rig.dir.path().join("store-late")).unwrap();
    let mut bus = MemBus::new(&agents()).unwrap();
    let mut a = bus.endpoint(b"a").unwrap();
    let mut late = Least(0);
    let mut c = Coordinator::open(policy, &agents(), store, None).unwrap();
    a.publish(&log.prefix(through_turn(&log, 3)).unwrap())
        .unwrap();
    c.pump(&mut bus).unwrap();
    let e = c.govern(&mut late).err().unwrap().to_string();
    assert!(e.contains("first message"), "{e}");
}
