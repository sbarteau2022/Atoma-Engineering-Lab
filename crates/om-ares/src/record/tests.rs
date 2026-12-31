//! Over recorded runs committed under `evidence/` (the second was answered by
//! the scripted peer, the others by real models). The
//! coordinated run is tested where one is made:
//! `om-harness-model/tests/suite/coord_runs.rs`.
//!
//! Provenance: written in this repository (packet EDGE-3, 2026-12-25).

use super::*;
use std::path::PathBuf;

const RUNS: [&str; 4] = [
    "evidence/harness/enrol/c3-s010",
    "evidence/harness/hw1/defaults-2b606f5",
    "evidence/m1/harness/three-step",
    "evidence/review/relay-live/records/beam-T1/run",
];

fn dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "om-ares-record-{}-{tag}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// The record of a committed run, copied where it may be written to.
fn run(which: &str, tag: &str) -> PathBuf {
    let from = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(which);
    let to = dir(tag);
    for f in ["loop.log", "loop.head"] {
        std::fs::copy(from.join(f), to.join(f)).unwrap();
    }
    to
}

/// A log at the run's place holding `events`, chained and synced as the edge
/// writes them.
fn write_log(run: &Path, events: &[Shown]) {
    let path = run.join(EVENTS_LOG);
    let _ = std::fs::remove_file(&path);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut log = EventsLog::create(&path).unwrap();
    for e in events {
        log.append(e.source.clone(), e.receipt, e.body.clone())
            .unwrap();
    }
}

#[test]
fn a_recorded_run_fills_its_log_and_every_receipt_is_an_entry_of_it() {
    for which in RUNS {
        let r = run(which, "fill");
        let f = fill(&r).unwrap();
        let c = check(&r).unwrap();
        assert_eq!((f.held, c.missing), (0, 0), "{which}");
        assert_eq!((c.shown, c.log.end), (f.added, Some(f.end)), "{which}");
        let head = std::fs::read_to_string(r.join("loop.head")).unwrap();
        let log = LoopLog::read_verified(&r.join("loop.log"), Digest32(f.end.0)).unwrap();
        assert_eq!(log.head().to_string(), head.trim());
        assert_eq!(f.added, log.len() + 1, "{which}: every entry and the end");
        for (e, l) in c.log.events.iter().zip(log.entries()) {
            assert_eq!(e.receipt.0, l.digest().0);
        }
        // Again: the same events, nothing added.
        let again = fill(&r).unwrap();
        assert_eq!((again.held, again.added), (f.added, 0), "{which}");
        assert_eq!(check(&r).unwrap(), c);
    }
}

#[test]
fn a_log_that_stopped_early_is_not_finished_and_is_filled_to_the_same_events() {
    let r = run(RUNS[0], "resume");
    fill(&r).unwrap();
    let whole = check(&r).unwrap().log.events;
    let path = r.join(EVENTS_LOG);
    let bytes = std::fs::read(&path).unwrap();
    // A crash in the middle of a frame: a cut event joins the log, and the
    // record's events around it are the same.
    for keep in [16, 17, bytes.len() / 2, bytes.len() - 1] {
        std::fs::write(&path, &bytes[..keep]).unwrap();
        let before = check(&r).unwrap();
        assert!(before.missing > 0 && before.log.end.is_none(), "{keep}");
        assert_eq!(std::fs::read(&path).unwrap(), &bytes[..keep], "check wrote");
        let f = fill(&r).unwrap();
        assert_eq!((f.held, f.added), (before.shown, before.missing));
        let after = check(&r).unwrap();
        assert_eq!((after.shown, after.missing), (whole.len(), 0));
        let cuts = after.log.events.len() - whole.len();
        assert_eq!(cuts, usize::from(before.log.torn > 0), "{keep}");
    }
}

#[test]
fn a_rewritten_log_that_verifies_alone_is_refused_against_the_record() {
    let r = run(RUNS[0], "planted");
    let record = events_of(&r).unwrap();
    let n = record.len();
    let d = Digest([9; 32]);
    let planted = |change: &dyn Fn(&mut Vec<Shown>)| {
        let mut e = record.clone();
        change(&mut e);
        write_log(&r, &e);
        let path = r.join(EVENTS_LOG);
        let bytes = std::fs::read(&path).unwrap();
        verify(&bytes).expect("the planted log verifies on its own");
        let said = check(&r).unwrap_err();
        assert_eq!(fill(&r).unwrap_err(), said);
        assert_eq!(std::fs::read(&path).unwrap(), bytes, "a refused fill wrote");
        said
    };
    let receipt = "its receipt is not the record's entry there";
    let body = "its body is not what the record's entry says";
    for (said, want) in [
        (planted(&|e| e[1].receipt = d), receipt),
        (planted(&|e| e.swap(1, 2)), receipt),
        (planted(&|e| drop(e.remove(2))), receipt),
        (planted(&|e| e.insert(1, e[1].clone())), receipt),
        // The close entry dropped and the end still named: both carry the
        // head, so it is the body that tells them apart.
        (planted(&|e| drop(e.remove(n - 2))), body),
        // An end that names another head.
        (
            planted(&|e| {
                e[n - 1].receipt = d;
                e[n - 1].body = EventBody::End { head: d };
            }),
            receipt,
        ),
        (
            planted(&|e| e[1].source = EventSource::Coord),
            "its source is not the record's",
        ),
        (
            planted(&|e| {
                e[1].body = EventBody::LoopEntry {
                    entry: "close".into(),
                    prev: e[0].receipt,
                }
            }),
            body,
        ),
    ] {
        assert!(said.contains(want), "{said}");
    }
    // One event more than the record, in a log without its end.
    let mut more = record.clone();
    more[n - 1] = more[0].clone();
    write_log(&r, &more);
    assert!(check(&r).unwrap_err().contains(receipt));
}

#[test]
fn what_is_not_a_closed_run_is_refused_by_name_and_nothing_is_made() {
    let none = dir("none");
    assert!(fill(&none).unwrap_err().contains("no loop.log"));
    assert!(!none.join("edge").exists());

    let r = run(RUNS[0], "refused");
    let head = std::fs::read_to_string(r.join("loop.head")).unwrap();
    let log = std::fs::read(r.join("loop.log")).unwrap();
    let refused = |want: &str| {
        let e = fill(&r).unwrap_err();
        assert!(e.contains(want), "{e}");
        assert!(!r.join("edge").exists());
    };
    std::fs::remove_file(r.join("loop.head")).unwrap();
    refused("it has not closed or is not a run");
    for bad in [
        "",
        &head.trim()[1..],
        &head.to_uppercase(),
        &format!("{head}\n"),
    ] {
        std::fs::write(r.join("loop.head"), bad).unwrap();
        refused("not 64 lowercase hex digits");
    }
    std::fs::write(r.join("loop.head"), "0".repeat(64)).unwrap();
    refused("head");
    // The run cut before its close, with a head file that fits it.
    let whole = LoopLog::read_verified(&r.join("loop.log"), {
        std::fs::write(r.join("loop.head"), &head).unwrap();
        Digest32(head_file(&r.join("loop.head")).unwrap().0)
    })
    .unwrap();
    let short = whole.prefix(whole.len() - 1).unwrap();
    std::fs::write(r.join("loop.log"), short.encode()).unwrap();
    std::fs::write(r.join("loop.head"), short.head().to_string()).unwrap();
    refused("no close entry");
    // Any byte of the source log changed.
    std::fs::write(r.join("loop.head"), &head).unwrap();
    let mut bad = log.clone();
    bad[log.len() / 2] ^= 1;
    std::fs::write(r.join("loop.log"), bad).unwrap();
    assert!(fill(&r).is_err());
    assert!(!r.join("edge").exists());
}

#[test]
fn the_longest_seat_text_fits_an_event_however_json_writes_it() {
    let act = om_coord::SeatAct {
        principal: Digest32([7; 32]),
        seq: 1,
        agent: vec![b'a'; 64],
        kind: SeatKind::Answer {
            proposal: Digest32([8; 32]),
            verdict: Verdict::Amend(vec![1; 16 * 1024]),
        },
    };
    act.check().unwrap();
    let path = dir("long").join("events.log");
    let mut log = EventsLog::create(&path).unwrap();
    log.append(
        EventSource::Seat,
        Digest([1; 32]),
        EventBody::SeatAct {
            act: seat_view(&act).unwrap(),
            principal: Digest([7; 32]),
        },
    )
    .unwrap();
    assert_eq!(
        verify(&std::fs::read(&path).unwrap()).unwrap().events.len(),
        1
    );
}

#[test]
fn a_seat_entry_is_of_the_act_that_has_its_agent_and_its_number() {
    let act = om_coord::SeatAct {
        principal: Digest32([1; 32]),
        seq: 2,
        agent: b"a".to_vec(),
        kind: om_coord::SeatKind::Cancel,
    };
    assert!(is_its_act(&act, b"a", 2));
    assert!(!is_its_act(&act, b"b", 2));
    assert!(!is_its_act(&act, b"a", 3));
}
