//! Coordinated `om-loop` runs (packet COORD-3, evidence/review/coord-r22.txt
//! sections 3.4 and 5) driven as the program they are: the `--coord-*`
//! options on one run with no coordinator, and `om-loop dispatch --coord`
//! as the coordinator of its children over the spool bus, against the
//! protocol peer with one routed script per slice (a conformance fixture,
//! not a model: each test chooses every reply). Each child is a real
//! `om-loop` run, the coordinator the real one with the rule answerer, and
//! `dispatch verify` replays both.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-3, from
//! evidence/review/coord-r22.txt. Every file below is written by the test;
//! the clean engineering manifest is the PH-2 case kept in the repository.

use super::common::om_loop_unlimited as om_loop;
use super::common::*;
use super::dispatch::{
    code, decomposition, dispatch, repo, s, says_the_dispatch_s_name_is_lost,
    says_the_dispatch_was_moved, set_mode, shown, swap, template_with, RoutedPeer, ALPHA, A_SCRIPT,
};
use om_coord::{read_tap_chain, CoordLog};
use om_harness::ir::harness_loop::bus::{BusBody, BusMessage, CoordKind, Trigger, Verdict};
use om_harness::ir::harness_loop::{EntryKind, GateResult, LoopOutcome};
use om_harness::{DirStore, LoopLog};
use om_harness_model::dispatch::verify;
use om_ir::digest::Digest32;
use std::path::{Path, PathBuf};
use std::process::Command;

const ONE_SLICE: &str = "\
slice packet-a
interior ledger.md
interior src/a.rs
new src/a/
";

pub(super) const TASK: &str =
    "MARKER-ALPHA: raise a() to ten, add the extra module and send the clean manifest.";

pub(super) fn clean_manifest() -> String {
    std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/harness/ph2/cases/clean.json"),
    )
    .unwrap()
}

pub(super) fn attempt(id: &str, answers: u32, summary: &str) -> String {
    call(
        id,
        "finish",
        serde_json::json!({
            "answers": answers,
            "cause": format!("the check of attempt {answers}"),
            "changes": format!("change {answers}"),
            "summary": summary,
        }),
    )
}

/// The replies of a run that stalls at the gate, is told to redesign,
/// proposes, then edits and passes: an empty manifest twice (the second
/// stalls: limit 1), a proposal, the edit, the clean manifest.
fn stall_redesign_finish() -> Vec<String> {
    stall_redesign_finish_after("echo look")
}

/// The same with the first command chosen by the test.
fn stall_redesign_finish_after(first: &str) -> Vec<String> {
    vec![
        attempt("f0", 0, "{}"),
        call("c1", "shell", serde_json::json!({"script": first})),
        attempt("f1", 1, "{}"),
        call(
            "p1",
            "propose",
            serde_json::json!({
                "approach": "edit a() and the ledger, then send the clean manifest",
                "why": "the check refuses an empty manifest, twice",
            }),
        ),
        call("c2", "shell", serde_json::json!({"script": A_SCRIPT})),
        attempt("f2", 2, &clean_manifest()),
    ]
}

fn redesigns(log: &LoopLog) -> Vec<(u32, Trigger)> {
    log.entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Redesign { number, trigger } => Some((*number, *trigger)),
            _ => None,
        })
        .collect()
}

fn inbox_bodies(log: &LoopLog) -> Vec<u8> {
    log.entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Inbox { body, .. } => Some(*body),
            _ => None,
        })
        .collect()
}

fn last_attempt_passed(log: &LoopLog) -> bool {
    log.entries()
        .iter()
        .rev()
        .find_map(|e| match &e.body().kind {
            EntryKind::Attempt(a) => Some(matches!(a.result, GateResult::Passed(_))),
            _ => None,
        })
        .unwrap_or(false)
}

fn task_file(dir: &TempDir) -> PathBuf {
    let path = dir.path().join("task.txt");
    std::fs::write(&path, TASK).unwrap();
    path
}

/// A repository under `dir`, its one-slice decomposition and the template
/// that runs it on `peer`.
fn one_slice(dir: &Path, peer: &RoutedPeer, extra: &[&str]) -> (PathBuf, PathBuf, PathBuf) {
    let root = repo(dir);
    let decomp = decomposition(dir, &root, ONE_SLICE);
    let of = [("packet-a", TASK)];
    let tpl = template_with(dir, "template.txt", &peer.base(), 120, &of, extra);
    (root, decomp, tpl)
}

/// The arm with a coordination policy and no coordinator (PR-COORD-1's
/// C1): no wait, the run's own proposal on silence. The stall becomes a
/// redesign, the proposal is sent to a spool nobody reads, the run proceeds
/// on its own proposal and passes; the tap holds the run's whole chain and
/// the record replays with no spool.
#[test]
fn a_coordinated_run_with_no_coordinator_redesigns_on_its_own_proposal() {
    let lines = stall_redesign_finish();
    let fixtures: Vec<&str> = lines.iter().map(String::as_str).collect();
    let peer = Peer::start(&fixtures);
    let dir = TempDir::new("coord-c1");
    let out = dir.path().join("run");
    let spool = dir.path().join("spool");
    let o = om_loop(
        &peer,
        &out,
        &task_file(&dir),
        &[
            "--verifier",
            "engineering_verify",
            "--stall-limit",
            "1",
            "--coord-agent",
            "solo",
            "--coord-spool",
            s(&spool),
            "--coord-wait-ms",
            "0",
        ],
    );
    assert!(o.status.success(), "{}", shown(&o));
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(text.contains("outcome: Finished"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");
    assert!(
        text.contains("coord: agent=solo spool=")
            && text.contains("wait_ms=0 on_silence=own max_redesigns=2 same_approach=2 nudges=off"),
        "{text}"
    );
    let (plan, log) = read_run(&out);
    assert!(plan.parts().policy.coord.is_some());
    assert_eq!(outcome(&log), LoopOutcome::Finished);
    assert_eq!(redesigns(&log), [(1, Trigger::StallLimit { stalled: 1 })]);
    assert!(inbox_bodies(&log).is_empty(), "nothing could answer");
    assert!(last_attempt_passed(&log));
    // The tap is the chain, entry for entry.
    let tapped = read_tap_chain(&spool, b"solo").unwrap().unwrap();
    assert_eq!(tapped.head(), log.head());
    // The proposal and the done message are in up/, in order.
    let up: Vec<PathBuf> = {
        let mut v: Vec<PathBuf> = std::fs::read_dir(spool.join("solo/up"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        v.sort();
        v
    };
    let kinds: Vec<&'static str> = up
        .iter()
        .map(
            |p| match BusMessage::decode(&std::fs::read(p).unwrap()).unwrap().body {
                BusBody::Proposal(_) => "proposal",
                BusBody::Done { .. } => "done",
                _ => "other",
            },
        )
        .collect();
    assert_eq!(kinds, ["proposal", "done"]);
    // The same spool again: refused before anything is written.
    let again = dir.path().join("again");
    let o = om_loop(
        &peer,
        &again,
        &task_file(&dir),
        &[
            "--verifier",
            "engineering_verify",
            "--stall-limit",
            "1",
            "--coord-agent",
            "solo",
            "--coord-spool",
            s(&spool),
            "--coord-wait-ms",
            "0",
        ],
    );
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("another run"),
        "{}",
        shown(&o)
    );
    assert!(!again.join("plan.bin").exists());
}

#[test]
fn the_coordination_options_are_refused_by_name_before_anything_is_written() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("coord-refusals");
    let spool = dir.path().join("spool");
    let cases: [(&[&str], &str); 6] = [
        (&["--coord-agent", "a"], "--coord-agent needs --coord-spool"),
        (
            &["--coord-spool", s(&spool)],
            "--coord-spool needs --coord-agent",
        ),
        (&["--coord-nudges"], "--coord-nudges needs --coord-agent"),
        (
            &[
                "--coord-agent",
                "a",
                "--coord-spool",
                s(&spool),
                "--coord-nudges",
            ],
            "needs --coord-wait-ms",
        ),
        (
            &[
                "--coord-agent",
                "a",
                "--coord-spool",
                s(&spool),
                "--coord-wait-ms",
                "0",
            ],
            "no trigger could ever start a redesign",
        ),
        (
            &[
                "--coord-agent",
                "a",
                "--coord-spool",
                s(&spool),
                "--coord-wait-ms",
                "0",
                "--coord-nudges",
                "--coord-on-silence",
                "later",
            ],
            "--coord-on-silence is own or close",
        ),
    ];
    for (i, (extra, want)) in cases.iter().enumerate() {
        let out = dir.path().join(format!("run-{i}"));
        let o = om_loop(&peer, &out, &task_file(&dir), extra);
        assert_eq!(code(&o), 2, "{extra:?}: {}", shown(&o));
        assert!(
            String::from_utf8_lossy(&o.stderr).contains(want),
            "{extra:?}: {}",
            shown(&o)
        );
        assert!(!out.exists(), "{extra:?} wrote its directory");
    }
    assert!(!spool.exists());
}

/// A coordinator policy file with the given grace, repeat count and
/// children's settings.
pub(super) fn policy_file(
    dir: &Path,
    repeat_count: u32,
    wait_ms: u64,
    silence: &str,
    nudges: &str,
) -> PathBuf {
    let path = dir.join("coord.txt");
    std::fs::write(
        &path,
        format!(
            "om-loop dispatch coord v1\nrepeat-window 16\nrepeat-count {repeat_count}\nfailing-streak 16\ngrace-turns 8\nenvelope none\nanswerer rule\nredesign-bound 4\nwait-ms {wait_ms}\non-silence {silence}\nmax-redesigns 2\nsame-approach 2\nnudges {nudges}\n"
        ),
    )
    .unwrap();
    path
}

fn coord_log(out: &Path) -> CoordLog {
    let head = hex(&std::fs::read_to_string(out.join("coord/coord.head")).unwrap());
    // Every closed coordinated run of these tests can be shown (EDGE-3).
    om_ares::record::events_of(out).unwrap();
    CoordLog::read_verified(&out.join("coord/coord.log"), head).unwrap()
}

fn sent_bodies(out: &Path, log: &CoordLog) -> Vec<BusBody> {
    let store = DirStore::open(out.join("coord/store")).unwrap();
    log.entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            CoordKind::Sent { message, .. } => {
                let bytes = om_harness::DeliverableStore::get(&store, message)
                    .unwrap()
                    .expect("a sent message is in the store");
                Some(BusMessage::decode(&bytes).unwrap().body)
            }
            _ => None,
        })
        .collect()
}

/// The headline of COORD-3: one coordinated child that stalls, is told to
/// redesign, proposes, is approved by the dispatcher's coordinator (the
/// rule answerer) through the spool, and finishes; the record is version
/// 3, and `dispatch verify` replays the child and the coordinator and
/// refuses an edited coordinator chain, policy file and tap by name.
#[test]
fn a_dispatched_child_that_stalls_is_approved_by_the_coordinator_and_finishes() {
    let peer = RoutedPeer::start(&[(ALPHA, stall_redesign_finish())]);
    let dir = TempDir::new("coord-dispatch");
    let (root, decomp, tpl) = one_slice(
        dir.path(),
        &peer,
        &["--verifier", "engineering_verify", "--stall-limit", "1"],
    );
    // Close on silence and a long wait: the run finishes only if the
    // coordinator answers.
    let policy = policy_file(dir.path(), 16, 30_000, "close", "off");
    let out = dir.path().join("out");
    let o = dispatch(&root, &decomp, &tpl, &out, &["--coord", s(&policy)]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let record = std::fs::read_to_string(out.join("dispatch.record")).unwrap();
    assert!(record.starts_with("om-dispatch record v3\n"), "{record}");
    assert!(
        record.contains("\narg --coord-agent\narg packet-a\narg --coord-spool\narg spool\n"),
        "{record}"
    );

    let run = out.join("slices/packet-a/run");
    let (_, log) = read_run(&run);
    assert_eq!(outcome(&log), LoopOutcome::Finished);
    assert_eq!(redesigns(&log), [(1, Trigger::StallLimit { stalled: 1 })]);
    assert!(last_attempt_passed(&log));
    assert_eq!(inbox_bodies(&log).len(), 1, "the answer, taken in");

    let clog = coord_log(&out);
    let sent = sent_bodies(&out, &clog);
    assert!(
        matches!(
            sent.as_slice(),
            [BusBody::Answer {
                verdict: Verdict::Approve,
                ..
            }]
        ),
        "{sent:?}"
    );
    let took = clog
        .entries()
        .iter()
        .filter(|e| matches!(e.body().kind, CoordKind::Took { .. }))
        .count();
    assert_eq!(took, 2, "the proposal and the done message");

    let v = verify(&out).unwrap();
    let c = v.coordinator.expect("a coordinated record");
    assert!(c.contains(&format!("replayed to {}", clog.head())), "{c}");
    assert_eq!(v.merge, "merged");
    // Both agents read their taps to the end, and nothing says otherwise.
    assert!(!c.contains("never read"), "{c}");
    let o = Command::new(recorder_path())
        .args(["dispatch", "verify", s(&out)])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", shown(&o));
    assert!(String::from_utf8_lossy(&o.stdout).contains("coordinator: replayed to"));

    // Tampers, each named.
    let flip = |path: &Path, at: usize| {
        let mut b = std::fs::read(path).unwrap();
        let i = at.min(b.len() - 1);
        b[i] ^= 1;
        std::fs::write(path, b).unwrap();
    };
    {
        let copy = dir.path().join("tamper-log");
        copy_tree(&out, &copy);
        flip(&copy.join("coord/coord.log"), 40);
        let e = verify(&copy).err().unwrap();
        assert!(
            e.starts_with("the coordinator:") && e.contains("coord/coord.log"),
            "{e}"
        );
    }
    {
        let copy = dir.path().join("tamper-policy");
        copy_tree(&out, &copy);
        let p = copy.join("plan/coord.txt");
        let t = std::fs::read_to_string(&p)
            .unwrap()
            .replace("grace-turns 8", "grace-turns 9");
        std::fs::write(&p, t).unwrap();
        let e = verify(&copy).err().unwrap();
        assert!(
            e.contains("plan/coord.txt is not the plan's policy file"),
            "{e}"
        );
    }
    {
        let copy = dir.path().join("tamper-tap");
        copy_tree(&out, &copy);
        cut_newest_entry(&copy.join("spool/packet-a/tap.log"));
        let e = verify(&copy).err().unwrap();
        assert!(e.contains("agent packet-a"), "{e}");
    }
}

/// The coordinator's nudge: a child with nudges on calls the same command
/// three times; the coordinator sends one repeated-call nudge through the
/// spool, the child takes it in at a turn start (an `Inbox` entry) and the
/// model's next request shows it; the child then changes course and
/// finishes. Both chains replay under `dispatch verify`.
#[test]
fn the_coordinator_nudges_a_child_that_repeats_a_call() {
    let same = || call("c", "shell", serde_json::json!({"script": "echo same"}));
    let lines = vec![
        same(),
        same(),
        same(),
        // A slow reply: the nudge is in down/ before the next turn starts.
        "slow\t1500".to_string(),
        call("c5", "shell", serde_json::json!({"script": A_SCRIPT})),
        "finish-call".to_string(),
    ];
    let peer = RoutedPeer::start(&[(ALPHA, lines)]);
    let dir = TempDir::new("coord-nudge");
    let (root, decomp, tpl) = one_slice(dir.path(), &peer, &[]);
    let policy = policy_file(dir.path(), 3, 0, "own", "on");
    let out = dir.path().join("out");
    let o = dispatch(&root, &decomp, &tpl, &out, &["--coord", s(&policy)]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    assert!(std::fs::read_to_string(out.join("dispatch.record"))
        .unwrap()
        .contains("\narg --coord-nudges\n"));

    let clog = coord_log(&out);
    let sent = sent_bodies(&out, &clog);
    assert_eq!(sent.len(), 1, "{sent:?}");
    let BusBody::Nudge { text, .. } = &sent[0] else {
        panic!("not a nudge: {sent:?}")
    };
    let text = String::from_utf8(text.clone()).unwrap();
    assert!(
        text.starts_with("Coordinator nudge (repeated_call)"),
        "{text}"
    );

    let run = out.join("slices/packet-a/run");
    let (_, log) = read_run(&run);
    assert_eq!(outcome(&log), LoopOutcome::Finished);
    assert!(redesigns(&log).is_empty());
    assert_eq!(inbox_bodies(&log).len(), 1, "the nudge, taken in once");
    // The request after it carries the nudge's words.
    let mut requests: Vec<PathBuf> = std::fs::read_dir(run.join("transcript"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.to_string_lossy().ends_with("-request.json"))
        .collect();
    requests.sort();
    let shown_at: Vec<usize> = requests
        .iter()
        .enumerate()
        .filter(|(_, p)| {
            std::fs::read_to_string(p)
                .unwrap()
                .contains("Coordinator nudge (repeated_call)")
        })
        .map(|(i, _)| i + 1)
        .collect();
    assert!(
        shown_at.first().is_some_and(|n| *n >= 4),
        "the nudge is shown from request 4 or 5 on: {shown_at:?}"
    );

    let v = verify(&out).unwrap();
    assert!(v.coordinator.unwrap().contains("sent 1"));
}

/// Packet EDGE-4: a person on the seat nudges a running child. The test
/// plays the edge: once the child's chain is on the tap, it writes one seat
/// act to `spool/.seat/in/`. The coordinator takes it in as a `Seat` entry
/// right before the nudge's `Sent`; the nudge carries the seat signal and no
/// evidence; the child's next request shows the person's words; and
/// `dispatch verify` replays the coordinator's chain from the stored act.
#[test]
fn a_person_on_the_seat_nudges_a_running_child() {
    let lines = vec![
        call("c1", "shell", serde_json::json!({"script": "echo one"})),
        // A slow reply: the seat's act is written and taken while it waits.
        "slow\t3000".to_string(),
        call("c2", "shell", serde_json::json!({"script": "echo two"})),
        call("c5", "shell", serde_json::json!({"script": A_SCRIPT})),
        "finish-call".to_string(),
    ];
    let peer = RoutedPeer::start(&[(ALPHA, lines)]);
    let dir = TempDir::new("coord-seat");
    let (root, decomp, tpl) = one_slice(dir.path(), &peer, &[]);
    let policy = policy_file(dir.path(), 3, 0, "own", "on");
    let mut text = std::fs::read_to_string(&policy).unwrap();
    text.push_str("governed off\nseat on\n");
    std::fs::write(&policy, text).unwrap();
    let out = dir.path().join("out");
    let spool = out.join("spool");
    let edge = std::thread::spawn(move || {
        let tap = spool.join("packet-a/tap.log");
        let start = std::time::Instant::now();
        while std::fs::metadata(&tap).map_or(true, |m| m.len() == 0) {
            assert!(
                start.elapsed().as_secs() < 60,
                "the child's tap never filled"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let mut w = om_coord::SeatWriter::open(&spool).unwrap();
        w.write(&om_coord::SeatAct {
            principal: Digest32([7; 32]),
            seq: w.next_seq(),
            agent: b"packet-a".to_vec(),
            kind: om_coord::SeatKind::Nudge {
                text: b"check the empty input first".to_vec(),
            },
        })
        .unwrap()
    });
    let o = dispatch(&root, &decomp, &tpl, &out, &["--coord", s(&policy)]);
    let act = edge.join().unwrap();
    assert_eq!(code(&o), 0, "{}", shown(&o));

    let clog = coord_log(&out);
    let kinds: Vec<_> = clog.entries().iter().map(|e| &e.body().kind).collect();
    let at = kinds
        .iter()
        .position(|k| matches!(k, CoordKind::Seat { .. }))
        .expect("a seat entry");
    let CoordKind::Seat {
        agent,
        act: named,
        seq,
    } = kinds[at]
    else {
        unreachable!()
    };
    assert_eq!((agent.as_slice(), *named, *seq), (&b"packet-a"[..], act, 1));
    assert!(matches!(kinds[at + 1], CoordKind::Sent { body: 0x11, .. }));
    let sent = sent_bodies(&out, &clog);
    let BusBody::Nudge {
        signal,
        evidence,
        text,
    } = &sent[0]
    else {
        panic!("not a nudge: {sent:?}")
    };
    assert_eq!(*signal, om_harness::ir::harness_loop::bus::Signal::Seat);
    assert!(evidence.is_empty());
    assert_eq!(text, b"check the empty input first");

    let run = out.join("slices/packet-a/run");
    let (_, log) = read_run(&run);
    assert_eq!(outcome(&log), LoopOutcome::Finished);
    assert_eq!(
        inbox_bodies(&log).len(),
        1,
        "the seat's nudge, taken in once"
    );
    let shown_in = std::fs::read_dir(run.join("transcript"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.to_string_lossy().ends_with("-request.json"))
        .filter(|p| {
            std::fs::read_to_string(p)
                .unwrap()
                .contains("Nudge from a person on the run's seat")
        })
        .count();
    assert!(shown_in >= 1, "no request shows the seat's nudge");

    let v = verify(&out).unwrap();
    assert!(v.coordinator.unwrap().contains("sent 1"));

    the_app_edge_shows_the_run(&out, &clog, act);
}

/// Packet EDGE-3: the run's events log filled from the coordinated run just
/// made: every entry of both chains and the act, once, in the order the
/// coordinator saw them. A changed act, tap or read is refused.
fn the_app_edge_shows_the_run(out: &Path, clog: &CoordLog, act: Digest32) {
    use om_ares::record::{check, events_of, fill, EVENTS_LOG};
    use om_ares::view::{EventBody, EventSource};

    let f = fill(out).unwrap();
    let c = check(out).unwrap();
    assert_eq!((f.held, c.missing), (0, 0));
    assert_eq!(c.log.end.map(|e| e.0), Some(clog.head().0));
    let events = c.log.events;
    let (_, child) = read_run(&out.join("slices/packet-a/run"));
    let of = |s: &EventSource| -> Vec<[u8; 32]> {
        let mut r: Vec<_> = events.iter().filter(|e| e.source == *s).collect();
        r.retain(|e| !matches!(e.body, EventBody::End { .. }));
        r.iter().map(|e| e.receipt.0).collect()
    };
    let digests = |d: Vec<Digest32>| d.iter().map(|d| d.0).collect::<Vec<_>>();
    let agent = "packet-a".to_string();
    assert_eq!(
        of(&EventSource::Tap { agent }),
        digests(child.entries().iter().map(|e| e.digest()).collect())
    );
    assert_eq!(
        of(&EventSource::Coord),
        digests(clog.entries().iter().map(|e| e.digest()).collect())
    );
    let at = events
        .iter()
        .position(|e| e.source == EventSource::Seat)
        .expect("the person's act is an event");
    assert_eq!(events[at].receipt.0, act.0);
    let EventBody::SeatAct {
        act: shown,
        principal,
    } = &events[at].body
    else {
        panic!("not a seat act: {:?}", events[at])
    };
    assert_eq!(principal.0, [7; 32]);
    assert_eq!(
        *shown,
        om_ares::view::SeatAct::Nudge {
            agent: "packet-a".into(),
            text: "check the empty input first".into()
        }
    );
    assert!(matches!(&events[at + 1].body, EventBody::CoordEntry { entry } if entry == "seat"));
    // Every read stands right after the tap entry whose digest it names.
    let mut coord = clog.entries().iter();
    for (i, e) in events.iter().enumerate() {
        if e.source != EventSource::Coord || matches!(e.body, EventBody::End { .. }) {
            continue;
        }
        if let CoordKind::Read { head, .. } = &coord.next().unwrap().body().kind {
            assert_eq!(events[i - 1].receipt.0, head.0);
        }
    }

    the_app_edge_replays_the_run(out, clog.head(), &[]);
    super::app_edge::the_edge_gives_receipts_of_each_chain(out, clog, &child);
    // The dispatch still verifies with the edge's folder in it.
    verify(out).unwrap();
    // The stored act changed, then the newest tap entry gone.
    let log = std::fs::read(out.join(EVENTS_LOG)).unwrap();
    let stored = out.join("coord/store").join(act.to_string());
    let bytes = std::fs::read(&stored).unwrap();
    let mut bad = bytes.clone();
    *bad.last_mut().unwrap() ^= 1;
    std::fs::write(&stored, &bad).unwrap();
    assert!(events_of(out).unwrap_err().contains(&act.to_string()));
    std::fs::write(&stored, &bytes).unwrap();
    cut_newest_entry(&out.join("spool/packet-a/tap.log"));
    assert!(events_of(out)
        .unwrap_err()
        .contains("holds fewer entries than were read of it"));
    // With the child's own head gone too, the coordinator's reads or the
    // events already written still tell.
    std::fs::remove_file(out.join("slices/packet-a/run/loop.head")).unwrap();
    assert!(check(out).is_err() && fill(out).is_err());
    assert_eq!(std::fs::read(out.join(EVENTS_LOG)).unwrap(), log);
}

/// Packet EDGE-5: the coordinated run in `out` replayed from its files by the
/// app edge, whole and with a fault in each part, which only its own leg
/// tells. `more` are the parts of this run the edge says it did not run,
/// beside the dispatch.
fn the_app_edge_replays_the_run(out: &Path, head: Digest32, more: &[&str]) {
    use om_ares::acts::Added;
    use om_ares::replay::{replay, verdict};
    use om_ares::view::{Digest, LegVerdict, RunId};

    om_ares::record::fill(out).unwrap();
    let record = om_ares::record::read(out).unwrap();
    let act = Added {
        seq: 0,
        principal: Digest([7; 32]),
        name: "ann".into(),
        run: RunId([1; 32]),
        head: Digest(head.0),
        plan: record.plan,
        folder: "run".into(),
    };
    let root = out.with_extension("ares");
    let run = root.join("runs/run");
    std::fs::create_dir_all(root.join("runs")).unwrap();
    std::fs::rename(out, &run).unwrap();
    let ask = |failed: &str, words: &str| {
        let legs = replay(&root, &act);
        let mut want = vec!["record", "coord"];
        want.extend(more);
        want.extend(["loop:packet-a", "dispatch"]);
        let names: Vec<_> = legs.iter().map(|l| &l.name[..]).collect();
        assert_eq!(names, want);
        for l in &legs {
            let is = match &l.name[..] {
                n if n == failed => LegVerdict::Fail,
                n if n == "dispatch" || more.contains(&n) => LegVerdict::NotRun,
                _ => LegVerdict::Pass,
            };
            assert_eq!(l.verdict, is, "{l:?}");
            if l.name == failed {
                assert!(l.first_fault.as_ref().unwrap().contains(words), "{l:?}");
            }
        }
        let all = if failed.is_empty() {
            LegVerdict::NotRun
        } else {
            LegVerdict::Fail
        };
        assert_eq!(verdict(&legs), all);
    };
    ask("", "");
    // The policy the coordinator opened with, then the plan the agent ran.
    for (file, leg, words) in [
        (
            format!("coord/store/{}", record.plan),
            "coord",
            "policy is not in",
        ),
        (
            "slices/packet-a/run/plan.bin".to_string(),
            "loop:packet-a",
            "plan cannot be read",
        ),
    ] {
        let good = std::fs::read(run.join(&file)).unwrap();
        std::fs::remove_file(run.join(&file)).unwrap();
        ask(leg, words);
        std::fs::write(run.join(&file), good).unwrap();
    }
    ask("", "");
    std::fs::rename(&run, out).unwrap();
}

/// Packet GOV-5: the same nudge under `governed on`. The coordinator shows
/// the nudge to its Shadow regulator first: a `Governed` entry comes right
/// before the nudge's `Sent`, the nudge's bytes are the ungoverned run's,
/// the regulator log replays to the entry's receipt, and `dispatch verify`
/// proves it again and refuses an edited regulator log by name.
#[test]
fn a_governed_coordinator_shows_its_nudge_to_the_regulator_first() {
    let same = || call("c", "shell", serde_json::json!({"script": "echo same"}));
    let lines = vec![
        same(),
        same(),
        same(),
        "slow\t1500".to_string(),
        call("c5", "shell", serde_json::json!({"script": A_SCRIPT})),
        "finish-call".to_string(),
    ];
    let peer = RoutedPeer::start(&[(ALPHA, lines)]);
    let dir = TempDir::new("coord-governed");
    let (root, decomp, tpl) = one_slice(dir.path(), &peer, &[]);
    let policy = policy_file(dir.path(), 3, 0, "own", "on");
    let mut text = std::fs::read_to_string(&policy).unwrap();
    text.push_str("governed on\n");
    std::fs::write(&policy, text).unwrap();
    let out = dir.path().join("out");
    let o = dispatch(&root, &decomp, &tpl, &out, &["--coord", s(&policy)]);
    assert_eq!(code(&o), 0, "{}", shown(&o));

    let clog = coord_log(&out);
    let kinds: Vec<_> = clog.entries().iter().map(|e| &e.body().kind).collect();
    let at = kinds
        .iter()
        .position(|k| matches!(k, CoordKind::Governed { .. }))
        .expect("a governed entry");
    let CoordKind::Governed { agent, signal, .. } = kinds[at] else {
        unreachable!()
    };
    assert_eq!(agent.as_slice(), b"packet-a");
    assert_eq!(
        *signal,
        om_harness::ir::harness_loop::bus::Signal::RepeatedCall
    );
    assert!(matches!(kinds[at + 1], CoordKind::Sent { body: 0x11, .. }));
    assert_eq!(
        kinds
            .iter()
            .filter(|k| matches!(k, CoordKind::Governed { .. }))
            .count(),
        1
    );
    let sent = sent_bodies(&out, &clog);
    let BusBody::Nudge { text, .. } = &sent[0] else {
        panic!("not a nudge: {sent:?}")
    };
    assert!(String::from_utf8_lossy(text).starts_with("Coordinator nudge (repeated_call)"));
    let g = om_harness_model::regulate::verify_coord_governed(&out.join("coord"), &kinds).unwrap();
    assert_eq!(g.verdicts, 1);
    // Least tokens: waiting costs none, so the shadow verdict is to wait.
    assert_eq!(g.moved, 1);

    let v = verify(&out).unwrap();
    let said = v.coordinator.unwrap();
    assert!(
        said.contains("governed 1 verdicts, 1 would have waited"),
        "{said}"
    );
    // An edited regulator log: refused by name.
    let reg = out.join("coord/regulator.log");
    let mut bytes = std::fs::read(&reg).unwrap();
    let n = bytes.len();
    bytes[n - 40] ^= 1;
    std::fs::write(&reg, bytes).unwrap();
    let Err(e) = verify(&out) else {
        panic!("an edited regulator log verified")
    };
    assert!(e.contains("regulator log"), "{e}");
    // The edge does not check that log, and says so and not that it passed.
    the_app_edge_replays_the_run(&out, clog.head(), &["regulator"]);
}

/// A copy of a directory tree.
pub(super) fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

/// `om-loop arms` (PR-COORD-1's runner) on a task set of one task, every
/// cell against the protocol peer: C0 closes `Stalled` at the stall limit
/// with the checker failing; C1 and C2 redesign, propose and pass, C2's
/// proposal answered by its coordinator, whose chain replays. The table is
/// text, one line per cell and one per run.
#[test]
fn the_arms_runner_measures_every_cell_of_one_task() {
    let mut lines: Vec<String> = stall_redesign_finish()[..3].to_vec();
    for _ in 0..4 {
        lines.extend(stall_redesign_finish());
    }
    let peer = RoutedPeer::start(&[(ALPHA, lines)]);
    let dir = TempDir::new("coord-arms");
    let tpl = template_with(
        dir.path(),
        "tasks.txt",
        &peer.base(),
        120,
        &[("t1", TASK)],
        &["--verifier", "engineering_verify", "--stall-limit", "1"],
    );
    let policy = policy_file(dir.path(), 16, 30_000, "own", "off");
    let out = dir.path().join("out");
    let o = Command::new(recorder_path())
        .args([
            "arms",
            "--template",
            s(&tpl),
            "--coord",
            s(&policy),
            "--out",
            s(&out),
        ])
        .output()
        .unwrap();
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let text = std::fs::read_to_string(out.join("results.txt")).unwrap();
    let row = |cell: &str| {
        text.lines()
            .find(|l| l.starts_with(&format!("{cell} ")))
            .unwrap_or_else(|| panic!("no {cell} line: {text}"))
            .split(' ')
            .map(str::to_string)
            .collect::<Vec<String>>()
    };
    // cell nudges coordinator tasks passed tokens per_mtok per_task
    // redesigns redesign_then_pass own_stop_failing no_record
    let c0 = row("C0-off");
    assert_eq!((c0[3].as_str(), c0[4].as_str()), ("1", "0"), "{text}");
    assert_eq!(&c0[8..], ["0", "0", "1", "0"], "{text}");
    // One task with a record: the tokens per task are its tokens.
    assert_eq!(c0[7], c0[5], "{text}");
    assert!(
        row("C0-on")[3..].join(" ").starts_with("not run:"),
        "{text}"
    );
    for cell in ["C1-off", "C1-on", "C2-off", "C2-on"] {
        let r = row(cell);
        assert_eq!((r[3].as_str(), r[4].as_str()), ("1", "1"), "{cell}: {text}");
        assert_eq!(&r[8..], ["1", "1", "0", "0"], "{cell}: {text}");
        assert_ne!(r[6], "n/a", "{cell}: {text}");
    }
    assert_eq!(row("C1-on")[2], "none");
    let c2 = row("C2-off");
    assert!(
        c2[2].starts_with("rule(head=") && c2[2].ends_with(",sent=1,took=2)"),
        "{text}"
    );
    assert!(text.contains("run C2-on t1 exit=0 passed=yes"), "{text}");
    assert!(text.contains("run C0-off t1 exit=0 passed=no"), "{text}");
    assert!(out.join("C2-on/coord/coord.log").is_file());
    // Review finding HC-2: the folder of an arms run holds every task's
    // text and the children's output, and no other account can enter it.
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&out).unwrap().permissions().mode() & 0o7777;
        assert_eq!(mode, 0o700, "{}", out.display());
    }
    // Review finding JW-5: the children ran in the jail.
    let run_txt = std::fs::read_to_string(out.join("C1-off/t1/run.txt")).unwrap();
    let wants = format!(
        "shell-confinement: plan-arguments=unconfined {}{} ",
        jail_words("network=internet (--offline-shell closes it)"),
        closes_word(om_harness::jail::Network::Internet)
    );
    assert!(run_txt.contains(&wants), "wants {wants}\n{run_txt}");
    // The template must give the gate.
    let bare = template_with(
        dir.path(),
        "bare.txt",
        &peer.base(),
        120,
        &[("t1", TASK)],
        &[],
    );
    let o = Command::new(recorder_path())
        .args([
            "arms",
            "--template",
            s(&bare),
            "--coord",
            s(&policy),
            "--out",
            s(&dir.path().join("bare")),
        ])
        .output()
        .unwrap();
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(String::from_utf8_lossy(&o.stderr).contains("--verifier and --stall-limit"));
    // One of the two is not enough.
    let gate = ["--verifier", "engineering_verify"];
    for only in [&gate[..], &["--stall-limit", "1"]] {
        let tpl = template_with(
            dir.path(),
            "one.txt",
            &peer.base(),
            120,
            &[("t1", TASK)],
            only,
        );
        let o = Command::new(recorder_path())
            .args(["arms", "--template", s(&tpl), "--coord", s(&policy)])
            .args(["--out", s(&dir.path().join("one"))])
            .output()
            .unwrap();
        assert!(
            String::from_utf8_lossy(&o.stderr).contains("--verifier and --stall-limit"),
            "{only:?}: {}",
            shown(&o)
        );
    }
    // With no jail, the cells that have a shell are said to reach the key. A
    // Mac can hide it from nothing of this user, and says that of every run.
    let keyed = [
        &gate[..],
        &["--stall-limit", "1", "--unjailed-shell"],
        &["--api-key-env", "OM_T_ARMS_KEY"],
    ]
    .concat();
    let quick = Peer::start(&["finish-call"]);
    let tpl = template_with(
        dir.path(),
        "keyed.txt",
        &quick.base(),
        120,
        &[("t1", TASK)],
        &keyed,
    );
    let o = Command::new(recorder_path())
        .args(["arms", "--template", s(&tpl), "--coord", s(&policy)])
        .args(["--cells", "C0-off", "--out", s(&dir.path().join("keyed"))])
        .env("OM_T_ARMS_KEY", "k-4721")
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&o.stderr);
    let reach = match MAC {
        true => NOT_HIDDEN,
        false => "the shell (--unjailed-shell)",
    };
    assert!(said.contains(reach), "{said}");
}

/// The same child, whose first command opens the directory above the
/// dispatch's folder to every account: the folder's name is not safe to use
/// from then on. The coordinator goes on by the way the dispatcher holds, so
/// the child's proposal is answered, and the record verifies with the
/// coordinator's chain in it.
#[test]
fn a_coordinated_dispatch_whose_folder_s_name_is_lost_keeps_the_coordinator_s_record() {
    let dir = TempDir::new("coord-name-lost");
    let above = dir.path().join("above");
    std::fs::create_dir(&above).unwrap();
    let first = format!("chmod 777 {}", s(&above));
    let peer = RoutedPeer::start(&[(ALPHA, stall_redesign_finish_after(&first))]);
    let mut flags = vec!["--verifier", "engineering_verify", "--stall-limit", "1"];
    flags.extend(may_chmod(&above));
    let (root, decomp, tpl) = one_slice(dir.path(), &peer, &flags);
    let policy = policy_file(dir.path(), 16, 30_000, "close", "off");
    let out = above.join("out");
    let o = dispatch(&root, &decomp, &tpl, &out, &["--coord", s(&policy)]);
    says_the_dispatch_s_name_is_lost(&above, &out, &o);
    let (_, log) = read_run(&out.join("slices/packet-a/run"));
    assert_eq!(outcome(&log), LoopOutcome::Finished);
    let c = (verify(&out).unwrap().coordinator).expect("a coordinated record");
    let head = coord_log(&out).head();
    assert!(c.contains(&format!("replayed to {head}")), "{c}");

    // The folder moved away and another put at its name: what the
    // coordinator writes goes with the folder, and nothing into the other.
    let (out, away) = (above.join("moved"), above.join("away"));
    let peer = RoutedPeer::start(&[(ALPHA, stall_redesign_finish_after(&swap(&out, &away)))]);
    std::fs::create_dir(dir.path().join("second")).unwrap();
    set_mode(&above, 0o700);
    let tpl = template_with(
        &dir.path().join("second"),
        "template.txt",
        &peer.base(),
        120,
        &[("packet-a", TASK)],
        &[
            "--verifier",
            "engineering_verify",
            "--stall-limit",
            "1",
            "--shell-write",
            s(&above),
        ],
    );
    let o = dispatch(&root, &decomp, &tpl, &out, &["--coord", s(&policy)]);
    says_the_dispatch_was_moved(&out, &away, &o);
    // Read to the head the coordinator left, which went with the folder too.
    assert!(!coord_log(&away).entries().is_empty());
}

/// Findings H-01 and H-03 (2026-12-23): `om-loop dispatch recover-coord`
/// finishes the coordinator of a dispatch whose dispatcher died after an
/// answer's `Sent` entry reached the journal and before the answer's file
/// got its name in the agent's down queue (the file removed, a `.tmp-` left,
/// as the dead writer leaves them). It sends the answer at its place once,
/// closes the chain, writes its head and a recovery report, and refuses a
/// second run.
#[test]
fn recover_coord_finishes_a_coordinator_that_died_between_persist_and_delivery() {
    use om_coord::{spool::file_name, Coordinator, SpoolCoordinator, SpoolEndpoint};
    use om_harness::agent::ports::BusPort;
    use om_harness::ir::harness_loop::bus::Proposal;
    use om_harness::ir::harness_loop::LoopEntryBody;
    use om_harness::{LOOP_LOG_MAGIC, LOOP_LOG_VERSION};
    use om_harness_model::coord_run::parse_dispatch_coord;

    let dir = TempDir::new("coord-recover");
    let out = dir.path().join("out");
    std::fs::create_dir_all(out.join("plan")).unwrap();
    let policy = policy_file(dir.path(), 16, 0, "own", "off");
    std::fs::copy(&policy, out.join("plan/coord.txt")).unwrap();
    let dc = parse_dispatch_coord(&std::fs::read(&policy).unwrap()).unwrap();
    let agents = vec![b"a".to_vec(), b"b".to_vec()];
    // Each agent's chain: its open entry.
    let opened = |plan: u8| -> LoopLog {
        let body = LoopEntryBody {
            prev: Digest32::ZERO,
            seq: 0,
            kind: EntryKind::Open {
                plan: Digest32([plan; 32]),
                model: Digest32([9; 32]),
                window: 1000,
            },
        }
        .encode();
        let digest = om_harness::sha256(&body);
        let mut bytes = LOOP_LOG_MAGIC.to_vec();
        bytes.extend_from_slice(&LOOP_LOG_VERSION.to_le_bytes());
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&body);
        bytes.extend_from_slice(&digest.0);
        LoopLog::decode_verified(&bytes, digest).unwrap()
    };
    let (la, lb) = (opened(1), opened(2));
    let spool = out.join("spool");
    let mut side = SpoolCoordinator::open(&spool, &agents).unwrap();
    let mut ea = SpoolEndpoint::open(&spool, b"a").unwrap();
    let mut eb = SpoolEndpoint::open(&spool, b"b").unwrap();
    ea.sealed(&la.entries()[0]).unwrap();
    eb.sealed(&lb.entries()[0]).unwrap();
    let proposal = BusMessage {
        agent: b"a".to_vec(),
        run: la.entries()[0].digest(),
        seq: 1,
        body: BusBody::Proposal(Box::new(Proposal {
            goal: Digest32([5; 32]),
            number: 1,
            trigger: Trigger::StallLimit { stalled: 2 },
            tried: vec![],
            findings: vec![],
            failed_calls: vec![],
            known: vec![],
            why: b"the check keeps failing".to_vec(),
            approach: b"approach X".to_vec(),
            research: None,
            hypothesis: None,
            ask: None,
            grant: None,
        })),
    }
    .encode()
    .unwrap();
    ea.send(&proposal).unwrap();
    {
        let store = DirStore::open(out.join("coord/store")).unwrap();
        let mut c = Coordinator::open_journaled(
            dc.coordinator,
            &agents,
            store,
            None,
            &out.join("coord/coord.log"),
        )
        .unwrap();
        c.pump(&mut side).unwrap();
        // Beside the live coordinator recovery is refused, nothing changed.
        let journal = out.join("coord/coord.log");
        let before = std::fs::read(&journal).unwrap();
        let o = om_loop_args(&["dispatch", "recover-coord", out.to_str().unwrap()]);
        assert!(!o.status.success());
        assert!(shown(&o).contains("live coordinator"), "{}", shown(&o));
        assert_eq!(std::fs::read(&journal).unwrap(), before);
        // The process dies here: the chain is never closed.
    }
    // Agent b dies too, in the middle of its next entry.
    let tap = spool.join("b/tap.log");
    let mut bytes = std::fs::read(&tap).unwrap();
    bytes.extend_from_slice(&[9, 0, 0, 0, 1]);
    std::fs::write(&tap, bytes).unwrap();
    let down = spool.join("a/down");
    let answer: Vec<_> = std::fs::read_dir(&down)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(answer.len(), 1);
    let name = answer[0]
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    std::fs::remove_file(&answer[0]).unwrap();
    std::fs::write(down.join(format!(".tmp-{name}")), b"half").unwrap();

    // Review 3 of om-coord, finding 1: with a descriptor for the journal and
    // none for a tap, recovery waits 10 s and is refused, and has changed
    // nothing: no agent is lost, and a torn end is not cut off.
    let journal = out.join("coord/coord.log");
    let whole = std::fs::read(&journal).unwrap();
    let torn = [&whole[..], &[7, 0]].concat();
    std::fs::write(&journal, &torn).unwrap();
    let started = std::time::Instant::now();
    let o = Command::new("sh")
        .args([
            "-c",
            "ulimit -n 4 && exec \"$0\" dispatch recover-coord \"$1\"",
        ])
        .args([recorder_path().as_os_str(), out.as_os_str()])
        .output()
        .unwrap();
    let said = shown(&o);
    assert!(!o.status.success(), "{said}");
    assert!(said.contains("this process could not look"), "{said}");
    assert!(said.contains("a/tap.log"), "{said}");
    let took = started.elapsed().as_secs();
    assert!((10..60).contains(&took), "{took}");
    assert_eq!(std::fs::read(&journal).unwrap(), torn);
    assert_eq!(std::fs::read_dir(out.join("coord")).unwrap().count(), 2);
    std::fs::write(&journal, &whole).unwrap();

    let o = om_loop_args(&["dispatch", "recover-coord", out.to_str().unwrap()]);
    assert!(o.status.success(), "{}", shown(&o));
    let text = String::from_utf8_lossy(&o.stdout).into_owned();
    for line in [
        "torn_bytes 0",
        "completed 0",
        "stale_tmp_removed 1",
        "sent_again 1",
        "already_there 0",
        "tap_left_over b 5",
    ] {
        assert!(text.contains(line), "{line}: {text}");
    }
    // An agent whose tap ended with a whole entry has no such line.
    assert_eq!(text.matches("tap_left_over").count(), 1, "{text}");
    // The answer is back at its place, once, and the agent reads it.
    let names: Vec<String> = std::fs::read_dir(&down)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, std::slice::from_ref(&name));
    let got = ea.poll().unwrap();
    assert_eq!(got.len(), 1);
    let message = om_harness::sha256(&got[0]);
    assert_eq!(file_name(1, &message), name);
    assert!(
        text.contains(&format!("message a 1 {message} delivered")),
        "{text}"
    );
    // The chain is closed and verifies at the head written.
    let log = coord_log(&out);
    assert!(log.closed());
    assert!(matches!(
        log.entries().last().unwrap().body().kind,
        CoordKind::Close { sent: 1, took: 1 }
    ));
    let report = std::fs::read_to_string(out.join("coord/recovery.txt")).unwrap();
    assert_eq!(report, text);
    // A closed coordinator has nothing to recover.
    let o = om_loop_args(&["dispatch", "recover-coord", out.to_str().unwrap()]);
    assert!(!o.status.success());
    assert!(shown(&o).contains("closed"), "{}", shown(&o));
}

/// Findings 1 and 4 of the outside review (ONE_MIND.md §8.4.74): a
/// dispatch whose coordinator's own model answers, on another endpoint than
/// the children's and another model, with the spend envelope taken over a
/// past-runs file. The child stalls and proposes; the answerer's reply is
/// the amend the child takes in; the question and the reply are an `Asked`
/// entry of the coordinator's chain, and `dispatch verify` replays it from
/// the store and calls no model (the answerer's peer is gone by then). The
/// envelope is in the recorded policy; the kept past-runs file is held to
/// the policy's digest. Refused by name: the answerer as the children's own
/// model, an envelope with no file, a file that is not the named one.
#[test]
fn a_dispatch_s_model_answerer_amends_and_its_envelope_comes_from_past_runs() {
    use om_harness::sha256;
    let peer = RoutedPeer::start(&[(ALPHA, stall_redesign_finish())]);
    let judge_dir = TempDir::new("coord-judge");
    let judge_script = judge_dir.path().join("judge.txt");
    std::fs::write(
        &judge_script,
        "text\tAmend: edit a() and the ledger together, then send the clean manifest.\n",
    )
    .unwrap();
    let mut judge = Command::new(peer_path())
        .arg("--script")
        .arg(&judge_script)
        .arg("--log-dir")
        .arg(judge_dir.path())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    std::io::BufRead::read_line(
        &mut std::io::BufReader::new(judge.stdout.as_mut().unwrap()),
        &mut line,
    )
    .unwrap();
    let judge_base = format!("http://{}", line.trim().strip_prefix("listening ").unwrap());

    let dir = TempDir::new("coord-model-answerer");
    let (root, decomp, tpl) = one_slice(
        dir.path(),
        &peer,
        &["--verifier", "engineering_verify", "--stall-limit", "1"],
    );
    let past = "om-past-runs 1\ncached_price_permille 100\n\
                run 0101010101010101010101010101010101010101010101010101010101010101 1\n90000 10000 0\n";
    let past_file = dir.path().join("past.txt");
    std::fs::write(&past_file, past).unwrap();
    let file_hex = sha256(past.as_bytes()).to_string();
    let policy_with = |answerer_model: &str, envelope: &str| {
        let p = policy_file(dir.path(), 16, 30_000, "close", "off");
        let t = std::fs::read_to_string(&p)
            .unwrap()
            .replace(
                "answerer rule",
                &format!("answerer model {judge_base} {answerer_model} 8192 -"),
            )
            .replace("envelope none", envelope);
        let q = dir.path().join(format!("coord-{answerer_model}.txt"));
        std::fs::write(&q, t).unwrap();
        q
    };
    let envelope = format!("envelope past {file_hex} 1200");

    // Refused before anything is written.
    let same = policy_with("peer-model", &envelope);
    let out = dir.path().join("refused");
    let o = dispatch(
        &root,
        &decomp,
        &tpl,
        &out,
        &["--coord", s(&same), "--past-runs", s(&past_file)],
    );
    assert_ne!(code(&o), 0);
    assert!(shown(&o).contains("own proposals"), "{}", shown(&o));
    let policy = policy_with("judge-model", &envelope);
    let o = dispatch(&root, &decomp, &tpl, &out, &["--coord", s(&policy)]);
    assert!(shown(&o).contains("--past-runs FILE"), "{}", shown(&o));
    let wrong = dir.path().join("wrong.txt");
    std::fs::write(&wrong, past.replace("90000", "90001")).unwrap();
    let o = dispatch(
        &root,
        &decomp,
        &tpl,
        &out,
        &["--coord", s(&policy), "--past-runs", s(&wrong)],
    );
    assert!(
        shown(&o).contains("not the one the policy names"),
        "{}",
        shown(&o)
    );
    assert!(!out.exists());

    let out = dir.path().join("out");
    let o = dispatch(
        &root,
        &decomp,
        &tpl,
        &out,
        &["--coord", s(&policy), "--past-runs", s(&past_file)],
    );
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let (_, log) = read_run(&out.join("slices/packet-a/run"));
    assert_eq!(outcome(&log), LoopOutcome::Finished);
    let clog = coord_log(&out);
    let sent = sent_bodies(&out, &clog);
    assert!(
        matches!(
            sent.as_slice(),
            [BusBody::Answer { verdict: Verdict::Amend(t), .. }]
                if t.starts_with(b"Amend: edit a()")
        ),
        "{sent:?}"
    );
    let asked = clog
        .entries()
        .iter()
        .filter(|e| matches!(e.body().kind, CoordKind::Asked { .. }))
        .count();
    assert_eq!(asked, 1);
    // The answerer was asked once, and the proposal was in its question.
    let request = std::fs::read(judge_dir.path().join("request-1.bin")).unwrap();
    assert!(String::from_utf8_lossy(&request).contains("judge-model"));
    assert!(!judge_dir.path().join("request-2.bin").exists());
    assert_eq!(
        std::fs::read(out.join("plan/past-runs.txt")).unwrap(),
        past.as_bytes()
    );

    // Replay calls no model: the answerer's peer is gone.
    let _ = judge.kill();
    let _ = judge.wait();
    let v = verify(&out).unwrap();
    assert!(v.coordinator.unwrap().contains("replayed to"));
    // The kept past runs are held to the policy's digest.
    let copy = dir.path().join("tamper-past");
    copy_tree(&out, &copy);
    std::fs::write(copy.join("plan/past-runs.txt"), past.replace("90000", "1")).unwrap();
    let e = verify(&copy).err().unwrap();
    assert!(e.contains("not the one the policy names"), "{e}");
    // A coordinator of this policy that did not close is recovered with its
    // model answerer opened again from the kept file, the answer taken from
    // the journal: the head and the closing entry are taken away.
    let cut = dir.path().join("unclosed");
    copy_tree(&out, &cut);
    std::fs::remove_file(cut.join("coord/coord.head")).unwrap();
    let journal = cut.join("coord/coord.log");
    let bytes = std::fs::read(&journal).unwrap();
    let (mut last, mut at) = (0, om_coord::log::COORD_LOG_MAGIC.len() + 2);
    while at < bytes.len() {
        last = at;
        at += 36 + u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    }
    std::fs::write(&journal, &bytes[..last]).unwrap();
    let o = om_loop_args(&["dispatch", "recover-coord", s(&cut)]);
    assert!(o.status.success(), "{}", shown(&o));
    assert!(coord_log(&cut).closed());
}

/// Cuts the last whole frame off a tap.
fn cut_newest_entry(tap: &Path) {
    let bytes = std::fs::read(tap).unwrap();
    let (mut last, mut at) = (0, 0);
    while at < bytes.len() {
        last = at;
        at += 36 + u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    }
    std::fs::write(tap, &bytes[..last]).unwrap();
}
