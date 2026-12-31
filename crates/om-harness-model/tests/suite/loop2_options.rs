//! The run policy options of `om-loop` (packet LOOP-2): `--hooks`,
//! `--build-tool`, `--stall-limit` and `--memory`, each driven through the
//! command as the program it is, against the protocol peer (a conformance
//! fixture, not a model: each test chooses the replies), the real process
//! executor and the real checker. With the build feature `edge`, the memory
//! is the real `om-memory` shard; without it, the run is refused at start.
//!
//! Provenance: written in this repository (packet LOOP-2, 2026-12-18).

use super::common::om_loop_unlimited as om_loop;
use super::common::*;
use om_harness::ir::harness_loop::{
    CallRefusal, Disposition, EntryKind, GateResult, InputPoint, LoopOutcome, NoteKind,
};
#[cfg(feature = "edge")]
use om_harness::DirStore;
#[cfg(not(feature = "edge"))]
use om_harness_model::memory::ShardMemory;

/// Packet SEAL: `--seal` makes a version 21 plan whose every model attempt
/// records the request id and, when the answer names both, om-server's
/// record and ticket; an answer that names neither (or one malformed) is
/// recorded as absent. Replay gives the same chain and `om-loop index`
/// projects the request id as `--hooks` does.
#[test]
fn the_seal_option_records_the_record_and_ticket_of_every_model_attempt() {
    let record = "ab".repeat(32);
    let peer = Peer::start(&[
        &format!(
            "served\t77\theader\tx-om-ticket\t5\theader\tx-om-record\t{record}\t{}",
            json_call("c1", "shell", serde_json::json!({"script": "echo hi"}))
        ),
        "served\t78\theader\tx-om-ticket\t6\theader\tx-om-record\tnot-hex\tfinish-call",
    ]);
    let dir = TempDir::new("loop2-seal");
    let out = dir.path().join("run");
    ok(&om_loop(&peer, &out, &task_file(&dir), &["--seal"]));
    assert!(run_txt(&out).contains("replay: the same chain"));
    let (plan, log) = read_run(&out);
    assert!(plan.parts().policy.sealed && plan.parts().policy.hooks);
    assert_eq!(&plan.encode()[12..14], &[21, 0]);
    let sealed: Vec<_> = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Sealed {
                turn,
                attempt,
                request_id,
                at,
            } => Some((*turn, *attempt, *request_id, *at)),
            EntryKind::Served { .. } => panic!("a sealed run records no Served entry"),
            _ => None,
        })
        .collect();
    let r = om_ir::digest::Digest32([0xab; 32]);
    assert_eq!(
        sealed,
        vec![(1, 1, Some(77), Some((r, 5))), (2, 1, Some(78), None)]
    );
    let p = om_telemetry::project_folder(&out).unwrap();
    let ids: Vec<_> = p.model_calls.iter().map(|m| m.request_id).collect();
    assert_eq!(ids, vec![Some(77), Some(78)]);
}

#[test]
fn the_hooks_option_records_the_readings_and_the_servers_request_id() {
    let peer = Peer::start(&[
        &format!(
            "served\t77\t{}",
            json_call("c1", "shell", serde_json::json!({"script": "echo hi"}))
        ),
        "served\t78\tfinish-call",
    ]);
    let dir = TempDir::new("loop2-hooks");
    let out = dir.path().join("run");
    ok(&om_loop(&peer, &out, &task_file(&dir), &["--hooks"]));
    assert!(run_txt(&out).contains("replay: the same chain"));
    let (plan, log) = read_run(&out);
    assert!(plan.parts().policy.hooks);
    let mut served = Vec::new();
    let (mut after_model, mut after_tool) = (0, 0);
    for e in log.entries() {
        match &e.body().kind {
            EntryKind::Served {
                turn,
                attempt,
                request_id,
            } => served.push((*turn, *attempt, *request_id)),
            EntryKind::Input { point, .. } => match point {
                InputPoint::AfterModel(_) => after_model += 1,
                InputPoint::AfterTool(_) => after_tool += 1,
                _ => {}
            },
            _ => {}
        }
    }
    assert_eq!(served, vec![(1, 1, 77), (2, 1, 78)]);
    assert_eq!((after_model, after_tool), (2, 1));
    // The transcript keeps the exchange as it always did: the header is not
    // written into it.
    let meta = std::fs::read_to_string(out.join("transcript/001-response.meta")).unwrap();
    assert!(!meta.contains("77"), "{meta}");

    // `om-loop index` projects the id and the latencies the readings give.
    let p = om_telemetry::project_folder(&out).unwrap();
    let ids: Vec<_> = p.model_calls.iter().map(|m| m.request_id).collect();
    assert_eq!(ids, vec![Some(77), Some(78)]);
    assert!(p.model_calls.iter().all(|m| m.latency_millis.is_some()));
    let latency: Vec<_> = p
        .tool_calls
        .iter()
        .map(|t| (t.tool_name.as_deref(), t.latency_millis.is_some()))
        .collect();
    // A finish without a verifier runs nothing, so no reading follows it.
    assert_eq!(
        latency,
        vec![(Some("shell"), true), (Some("finish"), false)]
    );
    indexed(&dir, &out);
}

#[test]
fn the_build_tool_option_refuses_the_build_until_research_and_a_hypothesis_are_held() {
    let peer = Peer::start(&[
        &json_call("c1", "shell", serde_json::json!({"script": "echo early"})),
        &json_call(
            "c2",
            "note_research",
            serde_json::json!({"finding": "the valve is loose", "question": "why does it leak", "source": "the pump manual"}),
        ),
        &json_call(
            "c3",
            "state_hypothesis",
            serde_json::json!({"claim": "tightening the valve stops the leak", "refuted_if": "it still leaks", "test": "run the pump"}),
        ),
        &json_call("c4", "shell", serde_json::json!({"script": "echo built"})),
        "finish-call",
    ]);
    let dir = TempDir::new("loop2-phases");
    let out = dir.path().join("run");
    ok(&om_loop(
        &peer,
        &out,
        &task_file(&dir),
        &["--build-tool", "shell"],
    ));
    let text = run_txt(&out);
    assert!(text.contains("outcome: Finished"), "{text}");
    let (plan, log) = read_run(&out);
    assert_eq!(
        plan.parts().policy.phases.as_ref().unwrap().build_tools,
        vec![b"shell".to_vec()]
    );
    let t = turns(&log);
    assert_eq!(
        t[0].calls[0].disposition,
        Disposition::Refused(CallRefusal::PhaseMissing {
            research: true,
            hypothesis: true
        })
    );
    assert!(matches!(
        t[1].calls[0].disposition,
        Disposition::Noted {
            kind: NoteKind::Research,
            ..
        }
    ));
    assert!(matches!(
        t[2].calls[0].disposition,
        Disposition::Noted {
            kind: NoteKind::Hypothesis,
            ..
        }
    ));
    assert!(matches!(t[3].calls[0].disposition, Disposition::Ran { .. }));
    // The model is told what is missing.
    let second = String::from_utf8(peer.request_body(2)).unwrap();
    assert!(second.contains("research"), "{second}");
}

#[test]
fn a_build_tool_the_plan_does_not_declare_is_refused_and_so_is_a_stall_limit_without_a_gate() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("loop2-refusals");
    let result = om_loop(
        &peer,
        &dir.path().join("a"),
        &task_file(&dir),
        &["--build-tool", "compile"],
    );
    assert_eq!(result.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&result.stderr).contains("a build tool names no declared tool"),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let result = om_loop(
        &peer,
        &dir.path().join("b"),
        &task_file(&dir),
        &["--stall-limit", "2"],
    );
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("--stall-limit needs --verifier"));
    let result = om_loop(
        &peer,
        &dir.path().join("c"),
        &task_file(&dir),
        &["--memory-recall-k", "3"],
    );
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("--memory-recall-k needs --memory"));
}

#[test]
fn the_stall_limit_option_records_each_attempt_and_closes_a_stalled_run() {
    // The same manifest twice: the checker's findings do not move, no memory
    // entry is new, so the second attempt is stalled and the limit of one
    // closes the run. A shell call between them makes the approach differ.
    let attempt = |answers: u32| {
        json_call(
            &format!("f{answers}"),
            "finish",
            serde_json::json!({"answers": answers, "cause": "the check", "changes": format!("try {answers}"), "summary": "{}"}),
        )
    };
    let peer = Peer::start(&[
        &attempt(0),
        &json_call("c1", "shell", serde_json::json!({"script": "echo look"})),
        &attempt(1),
    ]);
    let dir = TempDir::new("loop2-attempts");
    let out = dir.path().join("run");
    ok(&om_loop(
        &peer,
        &out,
        &task_file(&dir),
        &["--verifier", "engineering_verify", "--stall-limit", "1"],
    ));
    let text = run_txt(&out);
    assert!(text.contains("outcome: Stalled"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");
    let (_, log) = read_run(&out);
    let attempts: Vec<_> = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Attempt(a) => Some(*a),
            _ => None,
        })
        .collect();
    assert_eq!(attempts.len(), 2);
    assert_eq!((attempts[0].number, attempts[0].answers), (1, 0));
    assert!(attempts[0].moved && !attempts[0].stalled);
    assert_eq!((attempts[1].number, attempts[1].answers), (2, 1));
    assert!(!attempts[1].moved && attempts[1].stalled);
    assert_eq!(attempts[1].stalled_total, 1);
    assert!(matches!(attempts[1].result, GateResult::Failed { .. }));
    assert_ne!(attempts[0].approach, attempts[1].approach);
    match log.entries().last().unwrap().body().kind {
        EntryKind::Close { outcome, .. } => assert_eq!(outcome, LoopOutcome::Stalled),
        ref other => panic!("{other:?}"),
    }
    let p = om_telemetry::project_folder(&out).unwrap();
    let choices: Vec<_> = p
        .decisions
        .iter()
        .filter(|d| d.kind == om_telemetry::DecisionKind::Attempt)
        .map(|d| d.choice.as_str())
        .collect();
    assert_eq!(choices, vec!["moved", "stalled"]);
    assert_eq!(p.runs[0].outcome.as_deref(), Some("stalled"));
    indexed(&dir, &out);
    assert!(
        om_harness_model::arms::measure(&log)
            .unwrap()
            .own_stop_failing
    );
    // A run the turn limit ended after a failed attempt did not stop on it.
    let look = json_call("c1", "shell", serde_json::json!({"script": "echo look"}));
    let peer = Peer::start(&[&attempt(0), &look]);
    let out = dir.path().join("limit");
    let flags = [
        "--verifier",
        "engineering_verify",
        "--stall-limit",
        "3",
        "--max-turns",
        "2",
    ];
    ok(&om_loop(&peer, &out, &task_file(&dir), &flags));
    let m = om_harness_model::arms::measure(&read_run(&out).1).unwrap();
    assert!(!m.passed && !m.own_stop_failing, "{m:?}");
}

#[cfg(not(feature = "edge"))]
#[test]
fn without_the_edge_feature_a_memory_run_is_refused_at_start_naming_the_feature() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("loop2-no-edge");
    let out = dir.path().join("run");
    let shard = dir.path().join("shard");
    let result = om_loop(
        &peer,
        &out,
        &task_file(&dir),
        &["--memory", shard.to_str().unwrap()],
    );
    assert_eq!(result.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("--features edge"), "{stderr}");
    assert!(!out.exists() && !shard.exists(), "nothing is written");
}

/// Without the edge memory a run that asks for it is refused by name.
#[cfg(not(feature = "edge"))]
#[test]
fn a_build_without_the_edge_memory_refuses_it() {
    let dir = TempDir::new("no-edge");
    let e = ShardMemory::open(dir.path(), b"m")
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("this build has no memory store"), "{e}");
}

/// H-LOOP-6 against the real shard: the answers are kept by digest and the
/// run replays to the same head with the shard deleted.
#[cfg(feature = "edge")]
#[test]
fn with_the_edge_feature_the_run_commits_and_recalls_and_replays_with_the_shard_deleted() {
    use om_harness::ir::harness_loop::{MemoryAnswer, MemoryOp};
    use om_harness::DeliverableStore;
    let peer = Peer::start(&[
        &json_call(
            "m1",
            "memory_commit",
            serde_json::json!({"summary": "the pump leaks because the inlet valve is loose"}),
        ),
        &json_call(
            "m2",
            "memory_recall",
            serde_json::json!({"query": "inlet valve"}),
        ),
        "finish-call",
    ]);
    let dir = TempDir::new("loop2-edge");
    let out = dir.path().join("run");
    let shard = dir.path().join("shard");
    ok(&om_loop(
        &peer,
        &out,
        &task_file(&dir),
        &[
            "--memory",
            shard.to_str().unwrap(),
            "--memory-recall-k",
            "3",
        ],
    ));
    let text = run_txt(&out);
    assert!(text.contains("outcome: Finished"), "{text}");
    std::fs::remove_dir_all(&shard).unwrap();
    let (plan, log) = read_run(&out);
    assert_eq!(plan.parts().policy.memory.as_ref().unwrap().recall_limit, 3);
    let store = DirStore::open(out.join("store")).unwrap();
    let t = turns(&log);
    let answer = |i: usize| match t[i].calls[0].disposition {
        Disposition::Memory { op, answer, .. } => (
            op,
            MemoryAnswer::decode(&store.get(&answer).unwrap().unwrap()).unwrap(),
        ),
        ref other => panic!("{other:?}"),
    };
    match answer(0) {
        (
            MemoryOp::Commit,
            MemoryAnswer::Committed {
                already_present, ..
            },
        ) => {
            assert!(!already_present)
        }
        other => panic!("{other:?}"),
    }
    match answer(1) {
        (MemoryOp::Recall, MemoryAnswer::Recalled { hits, .. }) => {
            assert_eq!(hits.len(), 1);
            assert_eq!(
                hits[0].text,
                b"the pump leaks because the inlet valve is loose"
            );
        }
        other => panic!("{other:?}"),
    }
}

/// A commit whose flush failed is not on disk. Sent again it must not be
/// answered as held until a flush has taken it there.
#[cfg(feature = "edge")]
#[test]
fn a_commit_sent_again_after_a_failed_flush_flushes_first() {
    use om_harness::MemoryPort;
    let dir = TempDir::new("loop2-flush");
    let shard = dir.path().join("memory");
    let mut memory = om_harness_model::memory::ShardMemory::open(&shard, b"m").unwrap();
    let mut commit =
        |text: &[u8], n: u8| memory.commit(text, om_ir::digest::Digest32([n; 32]), &[]);
    commit(b"one", 1).unwrap();
    // A folder where a flush writes a file fails it, for every account.
    let segments = std::fs::read_dir(shard.join("shard/segments")).unwrap();
    let in_the_way: Vec<_> = segments
        .map(|s| s.unwrap().path().join("mutable_id_tracker.versions"))
        .collect();
    assert!(!in_the_way.is_empty());
    for path in &in_the_way {
        std::fs::remove_file(path).unwrap();
        std::fs::create_dir(path).unwrap();
    }
    commit(b"two", 2).unwrap_err();
    commit(b"two", 2).unwrap_err();
    for path in &in_the_way {
        std::fs::remove_dir(path).unwrap();
    }
    commit(b"two", 2).unwrap();
}

/// The usage text is written apart from the option loop: it names each option
/// the loop takes, and says of `--memory` what is so.
#[test]
fn the_usage_text_names_each_option_the_parser_takes() {
    let source = include_str!("../../src/main.rs");
    let from = source.find("fn parse_args(").unwrap();
    let parser = &source[from..];
    let parser = &parser[..parser.find("let archive = match").unwrap()];
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_om-loop"))
        .output()
        .unwrap();
    let usage = String::from_utf8(o.stderr).unwrap();
    let words: Vec<&str> = usage
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
        .collect();
    let tables = om_harness_model::coord_run::VALUE_OPTIONS.iter();
    let tables = tables.chain(om_harness_model::coord_run::FLAG_OPTIONS);
    let options = parser.split('"').filter(|s| s.starts_with("--"));
    let options = options.chain(tables.copied());
    let missing: Vec<&str> = options
        .filter(|o| o.len() > 2 && !o.contains(' ') && !words.contains(o))
        .collect();
    assert_eq!(
        missing,
        Vec::<&str>::new(),
        "options the usage text leaves out"
    );
    assert!(!usage.contains("made at the umask"));
}
