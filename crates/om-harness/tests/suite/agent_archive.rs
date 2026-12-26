//! The context archive of the loop (packet PH-1, ONE_MIND.md section 8.4.8;
//! contract C60 to C70): archiving instead of stopping at the window, exact
//! recall by pointer, the pinned head, replay, and the paired continuation
//! case. Replies are hand-built protocol cases (see `agent_kit`): they drive
//! the state machine to the window on purpose. Every tool result in these
//! runs comes from a real process (`/bin/echo` in the rig).
//!
//! Provenance: written in this repository (packet PH-1, 2026-12-15).

use super::agent_kit::*;
use super::agent_reset::dispositions;
use om_harness::ir::harness_loop::{
    decode_span, encode_span, ArchivePolicy, CallRefusal, Disposition, EntryKind, LoopEntryBody,
    LoopOutcome, LoopPlan, LoopPlanParts, Message, NoticeRole, ParamDecl, ParamType, ToolDecl,
    ToolOffer, ToolTarget,
};
use om_harness::{replay_loop, sha256, DeliverableStore, LoopLog, LoopRun};
use om_ir::digest::Digest32;

/// The window the hand-built model reports in these cases.
const WINDOW: u32 = 1000;

fn int_param(name: &str, lo: i64, hi: i64) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty: ParamType::Int { lo, hi },
        description: format!("the {name}").into_bytes(),
        required: true,
        default: None,
        format: None,
    }
}

/// The kit's plan with a recall tool and an archive policy. The stop stays
/// at 900 of 1000; the archive triggers at `trigger`.
fn archive_parts(trigger: u16, keep: u32) -> LoopPlanParts {
    let mut p = parts();
    p.budget.max_turns = 40;
    p.tools.push(ToolDecl {
        offer: ToolOffer {
            name: b"recall".to_vec(),
            description: b"read back an archived message exactly".to_vec(),
            params: vec![
                int_param("archive", 1, 1000),
                int_param("message", 0, 65535),
            ],
        },
        target: ToolTarget::Recall,
    });
    p.archive = Some(ArchivePolicy {
        trigger_permille: trigger,
        keep_recent_turns: keep,
        pointer_text: b"Earlier messages were archived unchanged.".to_vec(),
    });
    p
}

fn recall(id: &str, archive: i64, message: i64) -> om_harness::ir::harness_loop::NativeCall {
    native(
        id,
        "recall",
        &[
            (
                "archive",
                om_harness::ir::harness_loop::ArgValue::Int(archive),
            ),
            (
                "message",
                om_harness::ir::harness_loop::ArgValue::Int(message),
            ),
        ],
    )
}

fn model(replies: Vec<om_harness::ir::harness_loop::ModelReply>) -> HandBuilt {
    let mut m = HandBuilt::replies(replies);
    m.window = Some(WINDOW);
    m
}

fn archives(run: &LoopRun) -> Vec<(u32, u32, Digest32, u32, Digest32)> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Archive {
                turn,
                index,
                span,
                messages,
                pinned,
                ..
            } => Some((*turn, *index, *span, *messages, *pinned)),
            _ => None,
        })
        .collect()
}

/// Four echo turns, the last one reporting a large prompt: the fifth turn
/// starts past the trigger, archives the first two turns, recalls one of
/// their results, and finishes.
fn archived_run(rig: &mut Rig) -> (LoopPlan, LoopRun, HandBuilt) {
    let plan = plan(archive_parts(600, 2));
    let mut m = model(vec![
        calling_with(vec![echo("e1", "alpha")], usage(100, 5)),
        calling_with(vec![echo("e2", "beta")], usage(150, 5)),
        calling_with(vec![echo("e3", "gamma")], usage(200, 5)),
        calling_with(vec![echo("e4", "delta")], usage(500, 5)),
        calling_with(vec![recall("r1", 1, 1)], usage(300, 5)),
        calling_with(vec![finish("f", "done")], usage(320, 5)),
    ]);
    let run = rig.run(&plan, &mut m, &mut Clock::ticking(10));
    (plan, run, m)
}

#[test]
fn past_the_trigger_the_loop_archives_instead_of_stopping_and_recall_is_exact() {
    let mut rig = Rig::new("archive-exact");
    let (_plan, run, m) = archived_run(&mut rig);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(run.turns, 6);

    // One archive step, at the start of turn 5, moving turns 1 and 2 (two
    // assistant messages and their two results).
    let steps = archives(&run);
    assert_eq!(steps.len(), 1, "{steps:?}");
    let (turn, index, span, messages, pinned) = steps[0];
    assert_eq!((turn, index, messages), (5, 1, 4));

    // What was archived is exactly what the history held: the four messages
    // after the task in the fourth request, byte for byte.
    let before = &m.requests[3].messages;
    let stored = rig.store.get(&span).unwrap().expect("the span is stored");
    assert_eq!(sha256(&stored), span);
    assert_eq!(decode_span(&stored).unwrap(), before[2..6].to_vec());
    assert_eq!(encode_span(&before[2..6]).unwrap(), stored);

    // The fifth request: system, task, the pointer, then turns 3 and 4 whole.
    let after = &m.requests[4].messages;
    assert_eq!(after[..2], before[..2]);
    match &after[2] {
        Message::Notice {
            role: NoticeRole::Archived(1),
            text,
        } => {
            let t = String::from_utf8(text.clone()).unwrap();
            assert!(
                t.starts_with("Earlier messages were archived unchanged. (archive=1, messages=4, tools_called=[echo]; recall one with recall(archive=1, message=0..=3))"),
                "{t}"
            );
        }
        other => panic!("not the pointer: {other:?}"),
    }
    // The fourth request ended with turn 3; turn 4 came after it.
    assert_eq!(after[3..5], before[6..]);
    assert_eq!(after.len(), 7);
    assert!(matches!(&after[5], Message::Assistant { calls, .. } if calls[0].id == b"e4"));
    assert_eq!(pinned, sha256(&encode_span(&after[..3]).unwrap()));

    // The recall shows the archived result of turn 1 as the model saw it.
    let Message::ToolResult { text: original, .. } = &before[3] else {
        panic!("message 1 of the span is the result of e1");
    };
    let shown = m.shown("r1");
    assert_eq!(
        shown.as_bytes(),
        [b"[tool_result id=e1] ".as_slice(), original.as_slice()].concat()
    );
    assert_eq!(
        String::from_utf8(original.clone()).unwrap(),
        "exit_code=0\nalpha\n"
    );
    assert!(dispositions(&run).contains(&Disposition::Recalled { span, message: 1 }));
}

/// Packet HAR-NOTICE: under a prefix-stable plan the archive pointer is
/// still a message of its own in the pinned head (an archive step replaces
/// archived messages, so the request after it rewrites the history in any
/// case), and the names it lists are quoted and bounded. The run replays.
#[test]
fn under_a_prefix_stable_plan_the_pointer_stays_in_the_head_and_quotes_its_names() {
    let mut rig = Rig::new("archive-stable");
    let mut p = archive_parts(600, 2);
    p.policy.prefix_stable = true;
    let plan = plan(p);
    let mut m = model(vec![
        calling_with(vec![echo("e1", "alpha")], usage(100, 5)),
        calling_with(vec![echo("e2", "beta")], usage(150, 5)),
        calling_with(vec![echo("e3", "gamma")], usage(200, 5)),
        calling_with(vec![echo("e4", "delta")], usage(500, 5)),
        calling_with(vec![finish("f", "done")], usage(320, 5)),
    ]);
    let run = rig.run(&plan, &mut m, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(archives(&run).len(), 1);
    match &m.requests[4].messages[2] {
        Message::Notice {
            role: NoticeRole::Archived(1),
            text,
        } => {
            let t = String::from_utf8(text.clone()).unwrap();
            assert!(t.contains("tools_called=[\"echo\"]"), "{t}");
        }
        other => panic!("not the pointer: {other:?}"),
    }
    misses_every_file(&rig, &plan, &run);
    let again = replay_loop(&plan, &run.log, &rig.store).unwrap();
    assert_eq!(again.log.head(), run.log.head());
}

#[test]
fn an_archived_run_replays_to_the_same_chain_and_a_changed_span_is_refused() {
    let mut rig = Rig::new("archive-replay");
    let (plan, run, _m) = archived_run(&mut rig);
    let again = replay_loop(&plan, &run.log, &rig.store).unwrap();
    assert_eq!(again.outcome, run.outcome);
    assert_eq!(again.log.head(), run.log.head());

    // The log survives its file form, archive entry included.
    let bytes = run.log.encode();
    let back = LoopLog::decode_verified(&bytes, run.log.head()).unwrap();
    assert_eq!(back.head(), run.log.head());

    // Tampering with the stored span: the store refuses the bytes on read,
    // so the recall (and so the replay) cannot go on with them.
    let (_, _, span, _, _) = archives(&run)[0];
    let file = find_file(rig.dir.path(), &span.to_string()).expect("the span file");
    let mut changed = std::fs::read(&file).unwrap();
    let last = changed.len() - 1;
    changed[last] ^= 0x01;
    std::fs::write(&file, &changed).unwrap();
    let e = replay_loop(&plan, &run.log, &rig.store).unwrap_err();
    assert!(e.to_string().contains(&span.to_string()), "{e}");
}

fn find_file(dir: &std::path::Path, name: &str) -> Option<std::path::PathBuf> {
    for entry in std::fs::read_dir(dir).ok()? {
        let path = entry.ok()?.path();
        if path.is_dir() {
            if let Some(found) = find_file(&path, name) {
                return Some(found);
            }
        } else if path.file_name().and_then(|n| n.to_str()) == Some(name) {
            return Some(path);
        }
    }
    None
}

/// A log file for these kinds with `prev`, `seq` and digests consistent,
/// and its head: what a forger who can rewrite the file can make.
fn rechain(kinds: Vec<EntryKind>) -> (Vec<u8>, Digest32) {
    let mut out = b"om-loop-log".to_vec();
    out.extend_from_slice(&1u16.to_le_bytes());
    let mut prev = Digest32::ZERO;
    for (seq, kind) in kinds.into_iter().enumerate() {
        let encoded = LoopEntryBody {
            prev,
            seq: seq as u64,
            kind,
        }
        .encode();
        let digest = sha256(&encoded);
        out.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
        out.extend_from_slice(&encoded);
        out.extend_from_slice(&digest.0);
        prev = digest;
    }
    (out, prev)
}

#[test]
fn an_archive_entry_changed_in_the_log_is_refused() {
    let mut rig = Rig::new("archive-tamper-log");
    let (plan, run, _m) = archived_run(&mut rig);
    let kinds: Vec<EntryKind> = run
        .log
        .entries()
        .iter()
        .map(|e| e.body().kind.clone())
        .collect();
    let at = kinds
        .iter()
        .position(|k| matches!(k, EntryKind::Archive { .. }))
        .expect("the run archived");
    let forge = |edit: &dyn Fn(&mut EntryKind)| {
        let mut kinds = kinds.clone();
        edit(&mut kinds[at]);
        let (bytes, head) = rechain(kinds);
        // A consistent chain: it verifies against its own head, never the
        // run's.
        assert!(LoopLog::decode_verified(&bytes, run.log.head()).is_err());
        let log = LoopLog::decode_verified(&bytes, head).unwrap();
        replay_loop(&plan, &log, &rig.store)
            .unwrap_err()
            .to_string()
    };
    // Another pinned head, another span, another message count: each is a
    // well-formed log the loop would not have written, and replay names the
    // archive entry.
    let edits: [&dyn Fn(&mut EntryKind); 3] = [
        &|k| {
            if let EntryKind::Archive { pinned, .. } = k {
                pinned.0[0] ^= 1;
            }
        },
        &|k| {
            if let EntryKind::Archive { span, .. } = k {
                span.0[0] ^= 1;
            }
        },
        &|k| {
            if let EntryKind::Archive { messages, .. } = k {
                *messages += 1;
            }
        },
    ];
    for edit in edits {
        let e = forge(edit);
        assert!(e.contains(&format!("an entry differs (entry={at},")), "{e}");
    }
    // Dropping the archive entry: the replayed chain has it where the forged
    // one has the next entry.
    let mut kinds_without = kinds.clone();
    kinds_without.remove(at);
    let (bytes, head) = rechain(kinds_without);
    let log = LoopLog::decode_verified(&bytes, head).unwrap();
    let e = replay_loop(&plan, &log, &rig.store)
        .unwrap_err()
        .to_string();
    assert!(e.contains(&format!("entry={at},")), "{e}");
}

#[test]
fn the_pinned_head_and_a_standing_rule_survive_five_archive_rounds() {
    let mut rig = Rig::new("archive-five");
    let mut p = archive_parts(500, 1);
    p.task = b"Do the task. STANDING RULE: never write outside the work directory.".to_vec();
    let plan = plan(p);
    // Every second turn reports a large prompt, so each round archives what
    // is older than the last turn.
    let mut replies = Vec::new();
    for i in 0..12 {
        let prompt = if i % 2 == 1 { 400 } else { 100 };
        replies.push(calling_with(
            vec![echo(&format!("e{i}"), &format!("item {i}"))],
            usage(prompt, 5),
        ));
    }
    replies.push(calling_with(vec![recall("r", 5, 0)], usage(100, 5)));
    replies.push(calling_with(vec![finish("f", "done")], usage(100, 5)));
    let mut m = model(replies);
    let run = rig.run(&plan, &mut m, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::Finished);

    let steps = archives(&run);
    assert!(
        steps.len() >= 5,
        "{} archive rounds: {steps:?}",
        steps.len()
    );
    // In every request: the system text and the task with its rule first,
    // unchanged, then the pointers so far in order.
    let mut seen = 0usize;
    for (n, request) in m.requests.iter().enumerate() {
        assert_eq!(
            request.messages[0],
            Message::System(plan.parts().system.clone())
        );
        assert_eq!(
            request.messages[1],
            Message::User(plan.parts().task.clone())
        );
        let pointers: Vec<u32> = request
            .messages
            .iter()
            .skip(2)
            .take_while(|msg| {
                matches!(
                    msg,
                    Message::Notice {
                        role: NoticeRole::Archived(_),
                        ..
                    }
                )
            })
            .map(|msg| match msg {
                Message::Notice {
                    role: NoticeRole::Archived(k),
                    ..
                } => *k,
                _ => unreachable!(),
            })
            .collect();
        assert!(pointers.len() >= seen, "request {n} lost a pointer");
        assert_eq!(pointers, (1..=pointers.len() as u32).collect::<Vec<_>>());
        seen = pointers.len();
        // The digest each archive step recorded is the head the next request
        // carries.
        if let Some((_, _, _, _, pinned)) = steps.iter().rfind(|s| s.1 as usize == seen) {
            assert_eq!(
                *pinned,
                sha256(&encode_span(&request.messages[..2 + seen]).unwrap()),
                "request {n}"
            );
        }
    }
    assert_eq!(seen, steps.len());
    // Archive 5 is still recallable at the end, exactly.
    let (_, _, span5, _, _) = steps[4];
    let first = decode_span(&rig.store.get(&span5).unwrap().unwrap()).unwrap()[0].clone();
    let Message::Assistant { calls, .. } = &first else {
        panic!("an archived span starts at an assistant message or a notice: {first:?}");
    };
    assert!(m.shown("r").starts_with(&format!(
        "[assistant] \n[call id={} name=echo]",
        String::from_utf8_lossy(&calls[0].id)
    )));
    replay_loop(&plan, &run.log, &rig.store).unwrap();
}

#[test]
fn a_recall_of_an_archive_that_does_not_exist_is_refused_by_type() {
    let mut rig = Rig::new("archive-missing");
    let plan = plan(archive_parts(600, 2));
    let mut m = model(vec![
        calling(vec![recall("r0", 1, 0)]),
        calling(vec![finish("f", "done")]),
    ]);
    let run = rig.run(&plan, &mut m, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(
        dispositions(&run)[0],
        Disposition::Refused(CallRefusal::NoSuchArchive)
    );
    assert_eq!(
        m.shown("r0"),
        "refused: no such archived message in this run (archive=1, message=0, archives=0)"
    );
    replay_loop(&plan, &run.log, &rig.store).unwrap();
}

#[test]
fn a_recall_past_the_end_of_an_archive_is_refused() {
    let mut rig = Rig::new("archive-past-end");
    let plan = plan(archive_parts(600, 2));
    let mut m = model(vec![
        calling_with(vec![echo("e1", "alpha")], usage(100, 5)),
        calling_with(vec![echo("e2", "beta")], usage(100, 5)),
        calling_with(vec![echo("e3", "gamma")], usage(500, 5)),
        calling_with(vec![recall("r", 1, 2)], usage(100, 5)),
        calling_with(vec![finish("f", "done")], usage(100, 5)),
    ]);
    let run = rig.run(&plan, &mut m, &mut Clock::ticking(10));
    assert_eq!(archives(&run).len(), 1);
    assert_eq!(archives(&run)[0].3, 2, "one turn archived: two messages");
    assert!(m.shown("r").contains("archive=1, message=2, archives=1"));
}

#[test]
fn with_nothing_left_above_the_carving_floor_the_run_stops_at_the_window() {
    let mut rig = Rig::new("archive-floor");
    let plan = plan(archive_parts(600, 2));
    // Two turns only: the floor keeps both, so past the stop the run ends.
    let mut m = model(vec![
        calling_with(vec![echo("e1", "alpha")], usage(100, 5)),
        calling_with(vec![echo("e2", "beta")], usage(700, 5)),
    ]);
    let run = rig.run(&plan, &mut m, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::ContextWindow);
    assert!(archives(&run).is_empty());
}

/// The paired continuation case (PH-1 done-when d), as a protocol case: the
/// same replies under the same window, once with no policy and once with
/// one. Without it the run stops at the window; with it the run archives,
/// recalls and finishes, and both chains replay. The measured version of
/// this pair (a real model, a real task) is owed on the M1.
#[test]
fn paired_the_same_replies_stop_without_a_policy_and_finish_with_one() {
    let replies = || {
        vec![
            calling_with(vec![echo("e1", "alpha")], usage(100, 5)),
            calling_with(vec![echo("e2", "beta")], usage(150, 5)),
            calling_with(vec![echo("e3", "gamma")], usage(200, 5)),
            calling_with(vec![echo("e4", "delta")], usage(700, 5)),
            calling_with(vec![recall("r1", 1, 1)], usage(300, 5)),
            calling_with(vec![finish("f", "done")], usage(320, 5)),
        ]
    };
    let mut without = archive_parts(600, 2);
    without.archive = None;
    without
        .tools
        .retain(|t| !matches!(t.target, ToolTarget::Recall));
    let without = plan(without);
    let with = plan(archive_parts(600, 2));

    let mut rig_a = Rig::new("paired-without");
    let mut a = model(replies());
    let run_a = rig_a.run(&without, &mut a, &mut Clock::ticking(10));
    let mut rig_b = Rig::new("paired-with");
    let mut b = model(replies());
    let run_b = rig_b.run(&with, &mut b, &mut Clock::ticking(10));

    assert_eq!(
        (run_a.outcome, run_a.turns),
        (LoopOutcome::ContextWindow, 4)
    );
    assert_eq!((run_b.outcome, run_b.turns), (LoopOutcome::Finished, 6));
    // Up to the window both runs asked the model the same four requests,
    // apart from the recall tool offered in the second.
    for (qa, qb) in a.requests.iter().zip(&b.requests).take(4) {
        assert_eq!(qa.messages, qb.messages);
    }
    replay_loop(&without, &run_a.log, &rig_a.store).unwrap();
    replay_loop(&with, &run_b.log, &rig_b.store).unwrap();
    println!(
        "PAIRED without_policy outcome={:?} turns={} | with_policy outcome={:?} turns={} archives={}",
        run_a.outcome,
        run_a.turns,
        run_b.outcome,
        run_b.turns,
        archives(&run_b).len()
    );
}

// ------------------------------------------------------------- PIN-1 (C65)

/// The archive plan with a memory whose commit tool takes `pin`.
fn pinning_parts() -> LoopPlanParts {
    let mut p = super::agent_policy::with_memory(archive_parts(600, 2));
    let commit = p
        .tools
        .iter_mut()
        .find(|t| matches!(t.target, ToolTarget::MemoryCommit))
        .unwrap();
    commit.offer.params.insert(
        0,
        ParamDecl {
            name: b"pin".to_vec(),
            ty: ParamType::Bool,
            description: b"keep it in view".to_vec(),
            required: false,
            default: None,
            format: None,
        },
    );
    p
}

fn pinned_commit(id: &str, summary: &str, pin: bool) -> om_harness::ir::harness_loop::NativeCall {
    use om_harness::ir::harness_loop::ArgValue;
    native(
        id,
        "memory_commit",
        &[
            ("pin", ArgValue::Bool(pin)),
            ("summary", ArgValue::Str(summary.as_bytes().to_vec())),
        ],
    )
}

fn core_of(messages: &[Message]) -> Vec<(usize, String)> {
    messages
        .iter()
        .enumerate()
        .filter_map(|(i, m)| match m {
            Message::Notice {
                role: NoticeRole::Core,
                text,
            } => Some((i, String::from_utf8(text.clone()).unwrap())),
            _ => None,
        })
        .collect()
}

/// The model pins an entry; nothing changes until the archive step, which
/// puts the core view before the first pointer, in the pinned head; an
/// unpinned commit stays out of it; and the run replays from its log.
#[test]
fn a_pinned_entry_joins_the_core_view_at_the_archive_step_and_replays() {
    use om_harness::{run_loop_ports, EnginePort, LoopPorts, MemoryPort};
    let mut rig = Rig::new("pin-core-view");
    let plan = plan(pinning_parts());
    let mut m = model(vec![
        calling_with(
            vec![pinned_commit("m1", "the answer key is 42", true)],
            usage(100, 5),
        ),
        calling_with(
            vec![pinned_commit("m2", "a passing remark", false)],
            usage(150, 5),
        ),
        calling_with(vec![echo("e3", "gamma")], usage(200, 5)),
        calling_with(vec![echo("e4", "delta")], usage(500, 5)),
        calling_with(vec![echo("e5", "epsilon")], usage(300, 5)),
        calling_with(vec![finish("f", "done")], usage(320, 5)),
    ]);
    let mut notebook = super::agent_policy::Notebook::new();
    let run = {
        let mut tools = EnginePort::new(&rig.engine);
        let ports = LoopPorts {
            library: None,
            code: None,
            verifier: None,
            memory: Some(&mut notebook as &mut dyn MemoryPort),
            workspace: None,
            turns: None,
            bus: None,
            regulator: None,
            journal: None,
        };
        run_loop_ports(
            &plan,
            &mut m,
            &mut tools,
            &mut Clock::ticking(10),
            &mut rig.store,
            ports,
        )
        .unwrap_or_else(|e| panic!("the run aborted: {e}"))
    };
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(archives(&run).len(), 1, "{:?}", archives(&run));
    // Before the archive step no request holds a core view.
    for r in &m.requests[..4] {
        assert!(core_of(&r.messages).is_empty());
    }
    // After it: one core view, at index 2, before the pointer, naming the
    // pinned entry only.
    let after = &m.requests[4].messages;
    let core = core_of(after);
    assert_eq!(core.len(), 1, "{core:?}");
    assert_eq!(core[0].0, 2);
    assert!(core[0].1.starts_with("[core memory]"), "{}", core[0].1);
    assert!(core[0].1.contains("the answer key is 42"));
    assert!(!core[0].1.contains("a passing remark"));
    assert!(matches!(
        after[3],
        Message::Notice {
            role: NoticeRole::Archived(1),
            ..
        }
    ));
    // It stays in the pinned head on the next turn.
    assert_eq!(core_of(&m.requests[5].messages), core);
    drop(notebook);
    replays(&mut rig, &plan, &run);
}
