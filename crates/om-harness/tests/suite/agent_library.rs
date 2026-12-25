//! The research library as a tool of the loop (packet LIB-PORT): a query is
//! answered through the port once, recorded by digest and replayed with no
//! library; a fault is shown as fixed text, recorded and never retried; the
//! answer is held to the plan's bounds; the tool does not exist without the
//! policy.
//!
//! Provenance: written in this repository (2026-12-21). No code from other
//! repositories. The replies are a hand-built protocol case (see
//! `agent_kit`). The library is `ShelfLibrary`, a real library in memory;
//! [`Asked`] wraps it to count the queries that reach it, and [`Closed`] is
//! a hand-built port whose every answer is the typed fault written in the
//! test. The hosted library over its REST surface is tested in
//! `om-harness-model`.

use super::agent_kit::replays;
use super::agent_kit::*;
use super::agent_reset::{dispositions, get, kinds_of, rechain};
use super::shelf_library::ShelfLibrary;
use om_harness::agent::sitrep::{self, facts};
use om_harness::agent::{LibraryError, LibraryPort};
use om_harness::ir::harness_loop::{
    ArgValue, CallRefusal, Disposition, EntryKind, LibraryAnswer, LibraryFault, LibraryItem,
    LibraryPolicy, LoopOutcome, LoopPlan, LoopPlanParts, ParamDecl, ParamType, SchemaWhy, ToolDecl,
    ToolOffer, ToolTarget,
};
use om_harness::{
    replay_loop, run_loop, run_loop_ports, sha256, EnginePort, LoopLog, LoopPorts, LoopRun,
};
use om_ir::digest::Digest32;

// ------------------------------------------------------------------- plans

fn item(source: &str, date: &str, text: &str) -> LibraryItem {
    LibraryItem {
        source: source.as_bytes().to_vec(),
        date_read: date.as_bytes().to_vec(),
        receipt: sha256(text.as_bytes()),
        text: text.as_bytes().to_vec(),
    }
}

/// A shelf of three entries, two of which hold the word `boundary`.
fn shelf() -> ShelfLibrary {
    let mut s = ShelfLibrary::new("papers").unwrap();
    s.add(item(
        "https://example.org/a",
        "2026-11-02",
        "the boundary layer separates at the trailing edge",
    ))
    .unwrap();
    s.add(item(
        "https://example.org/b",
        "2026-11-03",
        "a mesh refinement study of the wake",
    ))
    .unwrap();
    s.add(item(
        "https://example.org/c",
        "2026-11-04",
        "boundary conditions for the layer and the wake",
    ))
    .unwrap();
    s
}

fn with_library(
    mut p: LoopPlanParts,
    library: Digest32,
    max_hits: u32,
    bytes: u32,
) -> LoopPlanParts {
    p.tools.push(ToolDecl {
        offer: ToolOffer {
            name: b"library_query".to_vec(),
            description: b"ask the research library".to_vec(),
            params: vec![ParamDecl {
                name: b"query".to_vec(),
                ty: ParamType::Str { max_bytes: 1000 },
                description: b"the words to look for".to_vec(),
                required: true,
                default: None,
                format: None,
            }],
        },
        target: ToolTarget::LibraryQuery,
    });
    p.policy.library = Some(LibraryPolicy {
        library,
        host: b"127.0.0.1:6333".to_vec(),
        max_hits,
        max_shown_bytes: bytes,
    });
    p
}

fn ask(id: &str, query: &str) -> om_harness::ir::harness_loop::NativeCall {
    native(id, "library_query", &[("query", s(query))])
}

// ------------------------------------------------------------------- ports

/// The library `inner`, with the queries that reached it.
struct Asked<P: LibraryPort> {
    inner: P,
    queries: Vec<(Vec<u8>, u32)>,
}

impl<P: LibraryPort> Asked<P> {
    fn new(inner: P) -> Asked<P> {
        Asked {
            inner,
            queries: Vec::new(),
        }
    }
}

impl<P: LibraryPort> LibraryPort for Asked<P> {
    fn identity(&self) -> Digest32 {
        self.inner.identity()
    }

    fn query(&mut self, query: &[u8], k: u32) -> Result<LibraryAnswer, LibraryError> {
        self.queries.push((query.to_vec(), k));
        self.inner.query(query, k)
    }
}

/// A hand-built port: every query gets the answer written in the test.
struct Closed {
    answer: Result<LibraryAnswer, LibraryFault>,
}

impl Closed {
    fn identity() -> Digest32 {
        sha256(b"a hand-built closed library")
    }
}

impl LibraryPort for Closed {
    fn identity(&self) -> Digest32 {
        Closed::identity()
    }

    fn query(&mut self, _query: &[u8], _k: u32) -> Result<LibraryAnswer, LibraryError> {
        match &self.answer {
            Ok(a) => Ok(a.clone()),
            Err(fault) => Err(LibraryError::new(
                *fault,
                "the words of the port (host=127.0.0.1:6333)",
            )),
        }
    }
}

fn go(
    rig: &mut Rig,
    plan: &LoopPlan,
    model: &mut HandBuilt,
    library: &mut dyn LibraryPort,
) -> LoopRun {
    let mut tools = EnginePort::new(&rig.engine);
    let ports = LoopPorts {
        library: Some(library),
        ..LoopPorts::default()
    };
    run_loop_ports(
        plan,
        model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        ports,
    )
    .unwrap_or_else(|e| panic!("the run aborted: {e}"))
}

fn sound(rig: &mut Rig, plan: &LoopPlan, run: &LoopRun) {
    let f = facts(&run.log, plan, &rig.store).unwrap_or_else(|e| panic!("no facts: {e}"));
    sitrep::verify(&f, &run.log, plan, &rig.store).unwrap();
    replays(rig, plan, run);
}

// ------------------------------------------------------------------- tests

/// A query goes to the library once with the plan's hit bound; the answer
/// is stored and the receipt names the library, the query, the raw reply
/// and the answer by digest; the model is shown each hit's source, date
/// read and receipt as the library gave them; the run replays to the same
/// bytes with the library gone.
#[test]
fn a_query_is_answered_once_recorded_by_digest_and_replays_without_the_library() {
    let mut rig = Rig::new("library-answered");
    let mut library = Asked::new(shelf());
    let id = library.identity();
    let plan = super::agent_kit::plan(with_library(parts(), id, 5, 4096));
    assert_eq!(&plan.encode()[12..14], &[16, 0]);
    let mut model = HandBuilt::replies(vec![
        calling(vec![ask("q1", "boundary layer")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = go(&mut rig, &plan, &mut model, &mut library);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    assert!(run.faults.is_empty(), "{:?}", run.faults);
    assert_eq!(library.queries, vec![(b"boundary layer".to_vec(), 5)]);
    let d = dispositions(&run);
    let Disposition::LibraryQueried {
        library: l,
        query,
        raw,
        answer,
        hits,
        shown,
    } = d[0]
    else {
        panic!("{:?}", d[0]);
    };
    assert_eq!(l, id);
    assert_eq!((hits, shown), (2, 2));
    assert_eq!(get(&rig, &query), b"boundary layer");
    let stored = LibraryAnswer::decode(&get(&rig, &answer)).unwrap();
    assert_eq!(stored.library, id);
    assert_eq!(stored.raw, raw);
    // Both words match the first entry and the third; the second holds
    // neither. Entries of one score keep the order they were added in.
    let a = "the boundary layer separates at the trailing edge";
    let c = "boundary conditions for the layer and the wake";
    assert_eq!(
        stored.hits,
        vec![
            item("https://example.org/a", "2026-11-02", a),
            item("https://example.org/c", "2026-11-04", c)
        ]
    );
    assert_eq!(
        model.shown("q1"),
        format!(
            "library: hits=2 (answer sha256={answer}, bound=4096 bytes)\n\
             [1 source=\"https://example.org/a\" date_read=\"2026-11-02\" receipt={}]\n{a}\n\
             [2 source=\"https://example.org/c\" date_read=\"2026-11-04\" receipt={}]\n{c}",
            sha256(a.as_bytes()),
            sha256(c.as_bytes())
        )
    );
    // The library is gone; replay needs only the run's store, and gives
    // the same chain byte for byte.
    drop(library);
    sound(&mut rig, &plan, &run);
}

/// A query with no hit is an answer, not a fault.
#[test]
fn a_query_with_no_hit_is_an_answer_of_zero_hits() {
    let mut rig = Rig::new("library-empty");
    let mut library = Asked::new(shelf());
    let plan = super::agent_kit::plan(with_library(parts(), library.identity(), 5, 4096));
    let mut model = HandBuilt::replies(vec![
        calling(vec![ask("q1", "turbomachinery")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = go(&mut rig, &plan, &mut model, &mut library);
    let Disposition::LibraryQueried {
        answer,
        hits,
        shown,
        ..
    } = dispositions(&run)[0]
    else {
        panic!("{:?}", dispositions(&run)[0]);
    };
    assert_eq!((hits, shown), (0, 0));
    assert_eq!(
        model.shown("q1"),
        format!("library: hits=0 (answer sha256={answer}, bound=4096 bytes)")
    );
    sound(&mut rig, &plan, &run);
}

/// Each kind of fault: the port is asked once and never again, the model
/// is shown the fixed text of the kind and none of the port's words, the
/// receipt records the kind, the port's words are a fault beside the
/// chain, the run goes on to its finish, and it replays with no library.
#[test]
fn a_fault_is_shown_as_fixed_text_recorded_and_never_retried() {
    for (fault, shown) in [
        (
            LibraryFault::Unreachable,
            "error: the library gave no answer: it could not be reached (unreachable). The query was asked once and is not retried by the harness.",
        ),
        (
            LibraryFault::TlsRefused,
            "error: the library gave no answer: the connection's TLS rule refused it (tls_refused). The query was asked once and is not retried by the harness.",
        ),
        (
            LibraryFault::Refused,
            "error: the library gave no answer: it answered an error status (refused). The query was asked once and is not retried by the harness.",
        ),
        (
            LibraryFault::BadReply,
            "error: the library gave no answer: its reply was not one the harness can read (bad_reply). The query was asked once and is not retried by the harness.",
        ),
        (
            LibraryFault::NotAsked,
            "error: the library was not asked: the query is not one it takes (not_asked). Nothing was sent.",
        ),
    ] {
        let mut rig = Rig::new(&format!("library-fault-{}", fault.word()));
        let mut library = Asked::new(Closed { answer: Err(fault) });
        let plan = super::agent_kit::plan(with_library(parts(), Closed::identity(), 5, 4096));
        let mut model = HandBuilt::replies(vec![
            calling(vec![ask("q1", "boundary layer")]),
            calling(vec![echo("e1", "still running")]),
            calling(vec![finish("f1", "done")]),
        ]);
        let run = go(&mut rig, &plan, &mut model, &mut library);
        assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
        assert_eq!(library.queries.len(), 1, "{fault:?}");
        let d = dispositions(&run);
        assert_eq!(
            d[0],
            Disposition::LibraryFailed {
                library: Closed::identity(),
                query: sha256(b"boundary layer"),
                fault,
            }
        );
        assert!(matches!(d[1], Disposition::Ran { .. }), "{:?}", d[1]);
        assert_eq!(super::agent_reset::shown_in(&model, 1, "q1"), shown);
        assert_eq!(run.faults.len(), 1);
        assert!(
            run.faults[0]
                .text
                .contains("the words of the port (host=127.0.0.1:6333)"),
            "{}",
            run.faults[0].text
        );
        assert!(run.faults[0].text.contains(fault.word()));
        assert_eq!(get(&rig, &sha256(b"boundary layer")), b"boundary layer");
        drop(library);
        sound(&mut rig, &plan, &run);
    }
}

/// An answer the loop cannot take is a bad reply, not an answer: one that
/// names another library, and one with more hits than the plan asked for.
/// Neither is stored as an answer and neither is asked again.
#[test]
fn an_answer_of_another_library_or_past_the_hit_bound_is_a_bad_reply() {
    let hit = item("s", "2026-11-02", "boundary");
    let other = LibraryAnswer {
        library: sha256(b"another library"),
        raw: sha256(b"raw"),
        hits: vec![hit.clone()],
    };
    let many = LibraryAnswer {
        library: Closed::identity(),
        raw: sha256(b"raw"),
        hits: vec![hit.clone(), hit.clone(), hit],
    };
    for (tag, answer, words) in [
        ("other", other, "the answer names another library"),
        (
            "many",
            many,
            "the answer holds more hits than were asked for (hits=3, asked=2)",
        ),
    ] {
        let mut rig = Rig::new(&format!("library-bad-{tag}"));
        let mut library = Asked::new(Closed { answer: Ok(answer) });
        let plan = super::agent_kit::plan(with_library(parts(), Closed::identity(), 2, 4096));
        let mut model = HandBuilt::replies(vec![
            calling(vec![ask("q1", "boundary")]),
            calling(vec![finish("f1", "done")]),
        ]);
        let run = go(&mut rig, &plan, &mut model, &mut library);
        assert_eq!(library.queries.len(), 1);
        assert_eq!(
            dispositions(&run)[0],
            Disposition::LibraryFailed {
                library: Closed::identity(),
                query: sha256(b"boundary"),
                fault: LibraryFault::BadReply,
            }
        );
        assert!(run.faults[0].text.contains(words), "{}", run.faults[0].text);
        sound(&mut rig, &plan, &run);
    }
    // An answer of exactly the bound is taken.
    let hit = item("s", "2026-11-02", "boundary");
    let two = LibraryAnswer {
        library: Closed::identity(),
        raw: sha256(b"raw"),
        hits: vec![hit.clone(), hit],
    };
    let mut rig = Rig::new("library-at-bound");
    let mut library = Closed { answer: Ok(two) };
    let plan = super::agent_kit::plan(with_library(parts(), Closed::identity(), 2, 4096));
    let mut model = HandBuilt::replies(vec![
        calling(vec![ask("q1", "boundary")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = go(&mut rig, &plan, &mut model, &mut library);
    assert!(
        matches!(
            dispositions(&run)[0],
            Disposition::LibraryQueried {
                hits: 2,
                shown: 2,
                ..
            }
        ),
        "{:?}",
        dispositions(&run)[0]
    );
    sound(&mut rig, &plan, &run);
}

/// The bounds are the plan's: no more hits than `max_hits` are asked for,
/// and the text shown is never longer than `max_shown_bytes`. A hit that
/// does not fit whole is cut and says so with its whole length; hits past
/// it are counted, not shown.
#[test]
fn the_answer_is_held_to_the_plan_s_hit_and_byte_bounds() {
    let mut lib = ShelfLibrary::new("long").unwrap();
    for k in 0..6 {
        lib.add(item(
            &format!("https://example.org/{k}"),
            "2026-11-02",
            &format!("boundary {}", "x".repeat(150 + k)),
        ))
        .unwrap();
    }
    let mut rig = Rig::new("library-bounds");
    let mut library = Asked::new(lib);
    let plan = super::agent_kit::plan(with_library(parts(), library.identity(), 4, 640));
    let mut model = HandBuilt::replies(vec![
        calling(vec![ask("q1", "boundary")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = go(&mut rig, &plan, &mut model, &mut library);
    assert_eq!(library.queries[0].1, 4);
    let Disposition::LibraryQueried {
        answer,
        hits,
        shown,
        ..
    } = dispositions(&run)[0]
    else {
        panic!("{:?}", dispositions(&run)[0]);
    };
    // Six entries match; four were asked for; one fits whole in 640 bytes
    // and the second is cut.
    assert_eq!((hits, shown), (4, 2));
    let text = model.shown("q1");
    assert!(text.len() <= 640, "{}", text.len());
    assert!(
        text.starts_with(&format!(
            "library: hits=4 (answer sha256={answer}, bound=640 bytes)\n[1 source=\"https://example.org/0\""
        )),
        "{text}"
    );
    assert!(
        text.contains("[2 source=\"https://example.org/1\" date_read=\"2026-11-02\" receipt=")
            && text.contains(" text_bytes=160 cut]\nboundary x"),
        "{text}"
    );
    assert!(
        text.ends_with("\n[omitted: 2 of 4 hits beyond the byte bound]"),
        "{text}"
    );
    assert!(!text.contains("example.org/2"), "{text}");
    // The stored answer holds all four whole.
    let stored = LibraryAnswer::decode(&get(&rig, &answer)).unwrap();
    assert_eq!(stored.hits.len(), 4);
    assert_eq!(stored.hits[1].text.len(), 160);
    sound(&mut rig, &plan, &run);

    // At the smallest bound a plan may carry the first line and the last
    // still fit, and nothing longer is shown.
    let mut rig = Rig::new("library-bounds-min");
    let plan = super::agent_kit::plan(with_library(parts(), library.identity(), 4, 256));
    let mut model = HandBuilt::replies(vec![
        calling(vec![ask("q1", "boundary")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = go(&mut rig, &plan, &mut model, &mut library);
    let text = model.shown("q1");
    assert!(text.len() <= 256, "{}", text.len());
    assert!(
        text.starts_with("library: hits=4 (answer sha256="),
        "{text}"
    );
    assert!(text.contains("hits beyond the byte bound]"), "{text}");
    sound(&mut rig, &plan, &run);
}

/// Replay asks no network: a log whose library answer is not in the store
/// is refused, and the error names the entry.
#[test]
fn a_replay_that_would_need_the_library_is_an_error_naming_the_entry() {
    let mut rig = Rig::new("library-replay-missing");
    let mut library = shelf();
    let plan = super::agent_kit::plan(with_library(parts(), library.identity(), 5, 4096));
    let mut model = HandBuilt::replies(vec![
        calling(vec![ask("q1", "boundary layer")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = go(&mut rig, &plan, &mut model, &mut library);
    let Disposition::LibraryQueried { answer, .. } = dispositions(&run)[0] else {
        panic!("{:?}", dispositions(&run)[0]);
    };
    let entry = run
        .log
        .entries()
        .iter()
        .position(|e| matches!(&e.body().kind, EntryKind::Turn(t) if t.turn == 1))
        .unwrap();
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
    // The store loses the answer (the file is in this test's own
    // temporary directory).
    let held = rig.dir.path().join("store-loop").join(answer.to_string());
    std::fs::remove_file(&held).unwrap();
    let e = replay_loop(&plan, &run.log, &rig.store)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains(
            "the store does not hold a library answer the log names, and replay asks no network"
        ) && e.contains(&format!("entry={entry}, turn=1, answer={answer}")),
        "{e}"
    );
}

/// The counts and digests of a library receipt are checked against the
/// store by the facts, and a chain that changes one is refused by them and
/// by replay.
#[test]
fn a_forged_library_receipt_is_refused_by_the_facts_and_by_replay() {
    let mut rig = Rig::new("library-forged");
    let mut library = shelf();
    let plan = super::agent_kit::plan(with_library(parts(), library.identity(), 5, 4096));
    let mut model = HandBuilt::replies(vec![
        calling(vec![ask("q1", "boundary layer")]),
        calling(vec![ask("q2", "mesh")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = go(&mut rig, &plan, &mut model, &mut library);
    let ds = dispositions(&run);
    let (Disposition::LibraryQueried { query: q2, .. }, first) = (ds[1].clone(), ds[0].clone())
    else {
        panic!("{:?}", ds[1]);
    };
    type Forge = fn(&mut Disposition, Digest32);
    let cases: [(&str, Forge, &str); 5] = [
        (
            "hits",
            |d, _| {
                if let Disposition::LibraryQueried { hits, .. } = d {
                    *hits += 1
                }
            },
            "a library answer does not fit its call",
        ),
        (
            "shown",
            |d, _| {
                if let Disposition::LibraryQueried { shown, .. } = d {
                    *shown -= 1
                }
            },
            "a library answer does not fit its call",
        ),
        (
            "raw",
            |d, other| {
                if let Disposition::LibraryQueried { raw, .. } = d {
                    *raw = other
                }
            },
            "a library answer does not fit its call",
        ),
        (
            "library",
            |d, other| {
                if let Disposition::LibraryQueried { library, .. } = d {
                    *library = other
                }
            },
            "a library call names another library than the plan's",
        ),
        (
            "query",
            |d, other| {
                if let Disposition::LibraryQueried { query, .. } = d {
                    *query = other
                }
            },
            "a library call's stored query is not the reply's query argument",
        ),
    ];
    for (tag, forge, want) in cases {
        let mut kinds = kinds_of(&run.log);
        let at = kinds
            .iter()
            .position(|k| matches!(k, EntryKind::Turn(t) if t.turn == 1))
            .unwrap();
        let EntryKind::Turn(turn) = &mut kinds[at] else {
            unreachable!()
        };
        let mut d = first.clone();
        // The other digest is one the store holds: the second query's.
        forge(&mut d, q2);
        assert_ne!(d, first, "{tag}");
        turn.calls[0].disposition = d;
        let (bytes, head) = rechain(&run.log, &kinds);
        let forged = LoopLog::decode_verified(&bytes, head).unwrap();
        let e = facts(&forged, &plan, &rig.store).unwrap_err().to_string();
        assert!(e.contains(want), "{tag}: {e}");
        assert!(replay_loop(&plan, &forged, &rig.store).is_err(), "{tag}");
    }
}

/// The port and the plan are held to each other when the run opens: a plan
/// that names a library needs its port, a port needs a plan that names a
/// library, and the port must be the library the plan names.
#[test]
fn the_port_and_the_plan_must_name_the_same_library() {
    let mut rig = Rig::new("library-open");
    let mut library = shelf();
    let with = plan(with_library(parts(), library.identity(), 5, 4096));
    let without = plan(parts());
    let mut tools = EnginePort::new(&rig.engine);

    let mut model = HandBuilt::replies(vec![]);
    let e = run_loop(
        &with,
        &mut model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("the plan names a library and no library port was given"),
        "{e}"
    );

    let e = run_loop_ports(
        &without,
        &mut model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        LoopPorts {
            library: Some(&mut library),
            ..LoopPorts::default()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("a library port was given and the plan names no library"),
        "{e}"
    );

    let mut other = ShelfLibrary::new("other").unwrap();
    let e = run_loop_ports(
        &with,
        &mut model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        LoopPorts {
            library: Some(&mut other),
            ..LoopPorts::default()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("the library port is not the library the plan names"),
        "{e}"
    );
    assert!(model.requests.is_empty());
}

/// Without the policy there is no library tool: no request offers one, a
/// call by that name is a call of an unknown tool, and the plan keeps the
/// version it had. With the policy the tool is in every request.
#[test]
fn the_tool_is_absent_without_the_policy() {
    let mut rig = Rig::new("library-absent");
    let base = plan(parts());
    assert_ne!(&base.encode()[12..14], &[16, 0]);
    let mut model = HandBuilt::replies(vec![
        calling(vec![ask("q1", "boundary layer")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = rig.run(&base, &mut model, &mut Clock::ticking(5));
    assert!(model
        .requests
        .iter()
        .all(|r| r.tools.iter().all(|t| t.name != b"library_query")));
    assert!(
        matches!(
            dispositions(&run)[0],
            Disposition::Refused(CallRefusal::UnknownTool)
        ),
        "{:?}",
        dispositions(&run)[0]
    );

    let mut library = Asked::new(shelf());
    let with = plan(with_library(parts(), library.identity(), 5, 4096));
    // A query of white space alone (a no-break space included) or of
    // bytes that are not UTF-8 is refused by its schema and the library is
    // not asked.
    let mut model = HandBuilt::replies(vec![
        calling(vec![
            ask("q1", " \n\t\u{a0}"),
            native(
                "q2",
                "library_query",
                &[("query", ArgValue::Str(vec![b'a', 0xff]))],
            ),
        ]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = go(&mut rig, &with, &mut model, &mut library);
    assert!(model
        .requests
        .iter()
        .all(|r| r.tools.iter().any(|t| t.name == b"library_query")));
    for (at, why) in [(0, SchemaWhy::Empty), (1, SchemaWhy::NotText)] {
        assert_eq!(
            dispositions(&run)[at],
            Disposition::Refused(CallRefusal::Schema {
                field: sha256(b"query"),
                why,
            })
        );
    }
    assert!(library.queries.is_empty());
    sound(&mut rig, &with, &run);
}

/// The step trace of a run names a library answer as the call's output and
/// classes it as recalled; a library fault is an executor failure with no
/// output.
#[test]
fn the_step_trace_carries_a_library_answer_as_the_call_s_output() {
    use om_harness::ir::trace::OutcomeClass;
    use om_harness::trace::{attached, read_verified};
    let tool = sha256(b"library_query");

    let mut rig = Rig::new("library-trace");
    let mut library = Asked::new(shelf());
    let plan = super::agent_kit::plan(with_library(parts(), library.identity(), 5, 4096));
    let mut model = HandBuilt::replies(vec![
        calling(vec![ask("q1", "boundary layer")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let path = rig.dir.path().join("trace");
    let (run, head) = attached(&path, Digest32::ZERO, sha256(&plan.encode()), || {
        go(&mut rig, &plan, &mut model, &mut library)
    })
    .unwrap();
    let Disposition::LibraryQueried { answer, .. } = dispositions(&run)[0] else {
        panic!("{:?}", dispositions(&run)[0]);
    };
    let trace = read_verified(&path, head).unwrap();
    let step = trace
        .steps()
        .iter()
        .find(|s| s.tool_call() == tool)
        .expect("the trace holds no library step");
    assert_eq!(step.outcome(), OutcomeClass::Recalled);
    assert_eq!(step.output(), Some(answer));

    let mut rig = Rig::new("library-trace-fault");
    let mut closed = Closed {
        answer: Err(LibraryFault::Unreachable),
    };
    let plan = super::agent_kit::plan(with_library(parts(), Closed::identity(), 5, 4096));
    let mut model = HandBuilt::replies(vec![
        calling(vec![ask("q1", "boundary layer")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let path = rig.dir.path().join("trace");
    let (run, head) = attached(&path, Digest32::ZERO, sha256(&plan.encode()), || {
        go(&mut rig, &plan, &mut model, &mut closed)
    })
    .unwrap();
    assert!(matches!(
        dispositions(&run)[0],
        Disposition::LibraryFailed { .. }
    ));
    let trace = read_verified(&path, head).unwrap();
    let step = trace
        .steps()
        .iter()
        .find(|s| s.tool_call() == tool)
        .expect("the trace holds no library step");
    assert_eq!(step.outcome(), OutcomeClass::ExecutorFailed);
    assert_eq!(step.output(), None);
}
