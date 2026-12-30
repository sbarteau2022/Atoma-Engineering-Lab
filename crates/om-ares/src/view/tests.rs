//! Tests of the view types: every variant round-trips, the corpora the
//! pinned TypeScript compiler reads, and G-BND-2.
//!
//! Provenance: written in this repository (packet EDGE-6, 2026-12-24).

use super::*;
use crate::routes;
use std::fmt::Debug;
use ts_rs::TS;

fn d(b: u8) -> Digest {
    Digest([b; 32])
}

fn id(b: u8) -> RunId {
    RunId([b; 32])
}

/// `v` written, read back equal, and named by its type.
fn case<T: View + PartialEq + Debug>(name: &'static str, v: T) -> (&'static str, Vec<u8>) {
    let bytes = to_json(&v);
    let back: T = from_json(&bytes)
        .unwrap_or_else(|e| panic!("{name}: {e} in {}", String::from_utf8_lossy(&bytes)));
    assert_eq!(back, v, "{name}");
    (name, bytes)
}

fn summary(state: RunState) -> RunSummary {
    RunSummary {
        id: id(1),
        plan: matches!(state, RunState::Closed { .. }).then(|| d(2)),
        library: Some(d(6)),
        started_by: "stewart".into(),
        started_seq: u64::MAX,
        state,
    }
}

/// One value of every type and every variant (the corpus the pinned
/// TypeScript compiler checks against `bindings/ares/view.ts`).
fn samples() -> Vec<(&'static str, Vec<u8>)> {
    let event = |seq, source, body| RunEvent {
        seq,
        source,
        receipt: d(9),
        body,
    };
    let mut out = vec![
        case("Digest", d(0xab)),
        case("RunId", id(0x0f)),
        case("RunSummary", summary(RunState::Starting)),
        case("RunSummary", summary(RunState::Running)),
        case(
            "RunSummary",
            summary(RunState::Closed {
                head: d(3),
                outcome: "finished".into(),
            }),
        ),
        case(
            "RunSummary",
            summary(RunState::Stopped {
                by: StopBy::Coordinator,
            }),
        ),
        case(
            "RunSummary",
            summary(RunState::Stopped { by: StopBy::Seat }),
        ),
        case(
            "RunSummary",
            summary(RunState::Stopped { by: StopBy::Edge }),
        ),
        case(
            "RunSummary",
            summary(RunState::Stopped { by: StopBy::Wall }),
        ),
        case(
            "RunSummary",
            summary(RunState::Failed {
                hole: "H-FACTS-01".into(),
            }),
        ),
        case(
            "RunStatus",
            RunStatus {
                summary: summary(RunState::Running),
                agents: vec![AgentStatus {
                    name: "child-1".into(),
                    chain_head: d(4),
                    entries: 0,
                }],
                events_head: 12,
                seat: true,
                proposals: vec![
                    OpenProposal {
                        agent: "child-1".into(),
                        entry: d(8),
                        proposal: d(5),
                        why: "w".into(),
                        approach: "a".into(),
                        ask: None,
                    },
                    OpenProposal {
                        agent: "child-1".into(),
                        entry: d(8),
                        proposal: d(6),
                        why: "w".into(),
                        approach: "a".into(),
                        ask: Some("which?".into()),
                    },
                ],
                nudges: vec![SentNudge {
                    agent: "child-1".into(),
                    entry: d(9),
                    nudge: d(7),
                    text: "look".into(),
                }],
            },
        ),
        case(
            "RunList",
            RunList {
                runs: vec![summary(RunState::Running)],
                next: Some(id(1)),
            },
        ),
        case(
            "RunList",
            RunList {
                runs: vec![],
                next: None,
            },
        ),
        case(
            "StartRun",
            StartRun {
                plan: d(2),
                task: "Refactor om-json's reader; keep \"quotes\" and \\ and \n.".into(),
                seat: false,
            },
        ),
        case(
            "RunEvent",
            event(
                0,
                EventSource::Loop,
                EventBody::LoopEntry {
                    entry: "open".into(),
                    prev: d(0),
                },
            ),
        ),
        case(
            "RunEvent",
            event(
                1,
                EventSource::Tap {
                    agent: "child-1".into(),
                },
                EventBody::LoopEntry {
                    entry: "intent".into(),
                    prev: d(5),
                },
            ),
        ),
        case(
            "RunEvent",
            event(
                2,
                EventSource::Coord,
                EventBody::CoordEntry {
                    entry: "seat".into(),
                },
            ),
        ),
        case(
            "RunEvent",
            event(
                3,
                EventSource::Engine {
                    request_id: 9_007_199_254_740_993,
                },
                EventBody::EngineCall {
                    turn: 1,
                    attempt: 1,
                    ticket: 7,
                    frame: d(6),
                    core: Some(d(7)),
                },
            ),
        ),
        case(
            "RunEvent",
            event(
                4,
                EventSource::Engine { request_id: 8 },
                EventBody::EngineCall {
                    turn: u32::MAX,
                    attempt: 2,
                    ticket: 8,
                    frame: d(6),
                    core: None,
                },
            ),
        ),
        case(
            "RunEvent",
            event(
                5,
                EventSource::Seat,
                EventBody::SeatAct {
                    act: SeatAct::Nudge {
                        agent: "child-1".into(),
                        text: "Check the edge case at zero.".into(),
                    },
                    principal: d(7),
                },
            ),
        ),
        case(
            "RunEvent",
            event(6, EventSource::Loop, EventBody::End { head: d(8) }),
        ),
        case(
            "RunEvent",
            event(7, EventSource::Edge, EventBody::Cut { bytes: 77 }),
        ),
    ];
    for act in [
        SeatAct::Nudge {
            agent: "a".into(),
            text: "t".into(),
        },
        SeatAct::Order {
            agent: "a".into(),
            nudge: d(1),
        },
        SeatAct::Answer {
            agent: "a".into(),
            proposal: d(2),
            verdict: SeatVerdict::Approve,
        },
        SeatAct::Answer {
            agent: "a".into(),
            proposal: d(2),
            verdict: SeatVerdict::Amend { text: "x".into() },
        },
        SeatAct::Answer {
            agent: "a".into(),
            proposal: d(2),
            verdict: SeatVerdict::Stop { text: "y".into() },
        },
        SeatAct::Cancel { agent: "a".into() },
    ] {
        out.push(case("SeatAct", act));
    }
    out.push(case(
        "SeatReceipt",
        SeatReceipt {
            edge_seq: 3,
            message: d(1),
            coord_entry: d(2),
        },
    ));
    for log in [
        LogName::Loop,
        LogName::Coord,
        LogName::Tap { agent: "a".into() },
        LogName::Events,
        LogName::Edge,
        LogName::Seal,
    ] {
        out.push(case(
            "ReceiptView",
            ReceiptView {
                digest: d(1),
                run: id(2),
                log,
                place: 4,
                path: vec![d(3), d(4)],
                head: d(4),
            },
        ));
    }
    out.push(case(
        "ReplayVerdict",
        ReplayVerdict {
            run: id(2),
            legs: vec![
                ReplayLeg {
                    name: "replay_loop".into(),
                    verdict: LegVerdict::Pass,
                    first_fault: None,
                },
                ReplayLeg {
                    name: "om-seal verify".into(),
                    verdict: LegVerdict::Fail,
                    first_fault: Some("records[0].edge_head".into()),
                },
                ReplayLeg {
                    name: "dispatch".into(),
                    verdict: LegVerdict::NotRun,
                    first_fault: Some("not made again here".into()),
                },
            ],
            verdict: LegVerdict::Fail,
            edge_seq: 5,
        },
    ));
    out.push(case(
        "FactsSheet",
        FactsSheet {
            digest: d(1),
            generated_from: "d8ba5e4c".into(),
            body: "R-049".into(),
        },
    ));
    out.push(case(
        "EdgeInfo",
        EdgeInfo {
            version: env!("CARGO_PKG_VERSION").into(),
            routes: routes::rows(),
            limits: routes::limits(),
            plans: vec![PlanRow {
                name: "one-shell".into(),
                digest: d(6),
                seat: true,
            }],
            app: None,
        },
    ));
    out.push(case(
        "EdgeError",
        EdgeError {
            status: 404,
            code: "no_facts".into(),
            hole: Some("H-FACTS-01".into()),
            detail: "the facts sheet is not generated yet".into(),
        },
    ));
    out.push(case(
        "EdgeError",
        EdgeError {
            status: 400,
            code: "bad_member".into(),
            hole: None,
            detail: "body.task: is missing".into(),
        },
    ));
    out
}

/// Reads `bytes` as the type `name` names.
fn read_as(name: &str, bytes: &[u8]) -> Result<(), ViewError> {
    fn r<T: View>(b: &[u8]) -> Result<(), ViewError> {
        from_json::<T>(b).map(|_| ())
    }
    match name {
        "Digest" => r::<Digest>(bytes),
        "RunId" => r::<RunId>(bytes),
        "RunSummary" => r::<RunSummary>(bytes),
        "RunStatus" => r::<RunStatus>(bytes),
        "RunList" => r::<RunList>(bytes),
        "StartRun" => r::<StartRun>(bytes),
        "RunEvent" => r::<RunEvent>(bytes),
        "SeatAct" => r::<SeatAct>(bytes),
        "SeatReceipt" => r::<SeatReceipt>(bytes),
        "ReceiptView" => r::<ReceiptView>(bytes),
        "ReplayVerdict" => r::<ReplayVerdict>(bytes),
        "FactsSheet" => r::<FactsSheet>(bytes),
        "EdgeInfo" => r::<EdgeInfo>(bytes),
        "EdgeError" => r::<EdgeError>(bytes),
        other => panic!("no view type {other}"),
    }
}

const BINDINGS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bindings/ares/view.ts");
const SAMPLES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/views.jsonl");
const REFUSED: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/views_refused.jsonl"
);

/// Writes `made` where `UPDATE_BINDINGS=1` says to, then holds the file to it.
fn generated(file: &str, made: &str) {
    if std::env::var_os("UPDATE_BINDINGS").is_some() {
        std::fs::write(file, made).unwrap();
    }
    assert_eq!(
        std::fs::read_to_string(file).unwrap(),
        made,
        "{file} is not what the Rust types generate; UPDATE_BINDINGS=1 rewrites it"
    );
}

/// Gate G-BND-2 for the edge (rule R11): the committed TypeScript is what
/// these types generate. `UPDATE_BINDINGS=1` writes it.
#[test]
fn the_typescript_is_generated_from_these_types() {
    let cfg = ts_rs::Config::default();
    let mut made =
        String::from("// Generated from crates/om-ares/src/view.rs by ts-rs. Do not edit.\n");
    for decl in [
        Digest::decl(&cfg),
        RunId::decl(&cfg),
        RunSummary::decl(&cfg),
        RunState::decl(&cfg),
        StopBy::decl(&cfg),
        AgentStatus::decl(&cfg),
        OpenProposal::decl(&cfg),
        SentNudge::decl(&cfg),
        RunStatus::decl(&cfg),
        RunList::decl(&cfg),
        StartRun::decl(&cfg),
        EventSource::decl(&cfg),
        EventBody::decl(&cfg),
        RunEvent::decl(&cfg),
        SeatAct::decl(&cfg),
        SeatVerdict::decl(&cfg),
        SeatReceipt::decl(&cfg),
        LogName::decl(&cfg),
        ReceiptView::decl(&cfg),
        LegVerdict::decl(&cfg),
        ReplayLeg::decl(&cfg),
        ReplayVerdict::decl(&cfg),
        FactsSheet::decl(&cfg),
        Method::decl(&cfg),
        RouteClass::decl(&cfg),
        RouteRow::decl(&cfg),
        Limits::decl(&cfg),
        PlanRow::decl(&cfg),
        EdgeInfo::decl(&cfg),
        EdgeError::decl(&cfg),
    ] {
        made.push_str(&format!("export {decl}\n"));
    }
    generated(BINDINGS, &made);
}

/// The corpus `scripts/checks/ts_views.py` gives the pinned compiler: every
/// variant as the Rust writer writes it, each read back equal.
#[test]
fn every_variant_round_trips_and_the_corpus_is_what_the_writer_writes() {
    let mut made = String::new();
    for (name, bytes) in samples() {
        made.push_str(&format!(
            "{{\"type\":\"{name}\",\"value\":{}}}\n",
            String::from_utf8(bytes).unwrap()
        ));
    }
    generated(SAMPLES, &made);
}

/// Each refused case is refused by the reader at the member its line names
/// (the compiler's half of the same file is `ts_views.py`'s).
#[test]
fn the_refused_corpus_is_refused_where_it_says() {
    let text = std::fs::read_to_string(REFUSED).unwrap();
    let mut n = 0;
    for line in text.lines() {
        let node = om_json::parse(line.as_bytes()).unwrap();
        let get = |k: &str| node.get(k).unwrap_or_else(|| panic!("{line}: no {k}"));
        let name = get("type").value.as_str().unwrap();
        let at = get("at").value.as_str().unwrap();
        let value = get("value").value.bytes(line.as_bytes());
        match read_as(name, value) {
            Ok(()) => panic!("read as {name}, not refused: {line}"),
            Err(e) => assert_eq!(e.at, at, "{line}: refused as {e}"),
        }
        n += 1;
    }
    assert!(n >= 10, "the refused corpus has {n} lines");
}

#[test]
fn a_u64_is_a_canonical_decimal_string() {
    let read = |s: &str| u64::read(&om_json::parse(s.as_bytes()).unwrap(), "body");
    assert_eq!(read("\"0\""), Ok(0));
    assert_eq!(read("\"18446744073709551615\""), Ok(u64::MAX));
    for bad in [
        "7",
        "\"07\"",
        "\"\"",
        "\"-1\"",
        "\"+1\"",
        "\"1e3\"",
        "\"18446744073709551616\"",
        "\" 1\"",
    ] {
        assert!(read(bad).is_err(), "{bad} was read");
    }
    assert_eq!(to_json(&9_007_199_254_740_993u64), b"\"9007199254740993\"");
}

#[test]
fn a_digest_is_64_lowercase_hex_digits() {
    let read = |s: &str| Digest::read(&om_json::parse(s.as_bytes()).unwrap(), "body.plan");
    let ok = format!("\"{}\"", "ab".repeat(32));
    assert_eq!(read(&ok), Ok(d(0xab)));
    let upper = format!("\"{}\"", "AB".repeat(32));
    assert_eq!(
        read(&upper).unwrap_err().what,
        "must be lowercase hex digits; character 1 is not one"
    );
    assert!(read(&format!("\"{}\"", "a".repeat(63))).is_err());
    assert!(read(&format!("\"{}\"", "a".repeat(65))).is_err());
}

#[test]
fn a_task_is_one_byte_to_the_limit() {
    let body = |task: &str| {
        let mut b = Vec::new();
        StartRun {
            plan: d(1),
            task: task.into(),
            seat: false,
        }
        .write(&mut b);
        from_json::<StartRun>(&b)
    };
    assert!(body(&"x".repeat(routes::MAX_TASK_BYTES as usize)).is_ok());
    let long = body(&"x".repeat(routes::MAX_TASK_BYTES as usize + 1)).unwrap_err();
    assert_eq!(long.at, "body.task");
    assert_eq!(body("").unwrap_err().at, "body.task");
}

#[test]
fn a_document_the_json_reader_refuses_is_refused_at_body() {
    let dup = br#"{"kind":"cancel","agent":"a","agent":"b"}"#;
    let e = from_json::<SeatAct>(dup).unwrap_err();
    assert_eq!(e.at, "body");
    assert!(e.what.contains("offset="), "{e}");
}

/// What is refused is said with where it stands and with what came instead.
#[test]
fn a_refusal_names_the_kind_that_was_sent() {
    let e = from_json::<String>(b"1").unwrap_err();
    assert_eq!(
        e.to_string(),
        "body: must be a string, and integer was sent"
    );
}
