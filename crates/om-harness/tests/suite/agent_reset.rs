//! The reset inside the loop of packet CTX-1b (`evidence/review/harness-r22.txt`
//! section 13): when the window fills, the loop writes the situation report
//! of the run so far, stores it, drops the history and goes on from the
//! system text and the report alone; the first call after a reset must be a
//! readback of the report. One test or more per hypothesis H-CTX-1 to
//! H-CTX-6.
//!
//! Provenance: packet CTX-1b. The replies are a hand-built protocol case (see
//! `agent_kit`); the verifier answers and the memory are the hand-built ports
//! of `agent_policy` ([`Scripted`], [`Notebook`]). Every run below is a real
//! run of the loop (`run_loop_ports`) and every replay a real replay.

use super::agent_kit::*;
use super::agent_policy::{attempt, with_attempts, with_memory, Notebook, Scripted};
use om_harness::agent::sitrep::{facts, recall_section_with, Shown};
use om_harness::ir::harness_loop::{
    decode_span, CallRefusal, Disposition, EntryKind, LoopEntryBody, LoopOutcome, LoopPlan,
    LoopPlanParts, MemoryAnswer, Message, ModelRequest, NativeCall, NoticeRole, ParamDecl,
    ParamType, ResetBody, ResetMemory, ResetPolicy, ToolOffer, ToolTarget, TurnBody,
    REPORT_BYTES_PER_TOKEN,
};
use om_harness::{
    replay_loop, run_loop_ports, sha256, DeliverableStore, EnginePort, LoopLog, LoopPorts, LoopRun,
    MemoryPort, ModelPort, VerifierPort,
};
use om_ir::digest::Digest32;

// ------------------------------------------------------------------- plans

fn text_param(name: &str, max_bytes: u32) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty: ParamType::Str { max_bytes },
        description: format!("the {name}").into_bytes(),
        required: true,
        default: None,
        format: None,
    }
}

/// The reset policy with its two tools.
pub(super) fn with_reset(
    mut p: LoopPlanParts,
    trigger: u16,
    budget: u16,
    limit: u32,
) -> LoopPlanParts {
    p.tools.push(decl(
        "restate",
        vec![
            text_param("attempts", 4096),
            text_param("gates", 4096),
            text_param("goal", 4096),
            text_param("next_step", 4096),
        ],
        ToolTarget::Restate,
    ));
    p.tools.push(decl(
        "report_recall",
        vec![text_param("cut", 256)],
        ToolTarget::ReportRecall,
    ));
    p.policy.reset = Some(ResetPolicy {
        trigger_permille: trigger,
        budget_permille: budget,
        readback_limit: limit,
    });
    p
}

/// The task text of `parts()`: the goal a readback restates.
pub(super) const GOAL: &str = "Do the task.";

// ------------------------------------------------------------------- calls

pub(super) fn restate(id: &str, goal: &str, gates: &str, attempts: &str) -> NativeCall {
    native(
        id,
        "restate",
        &[
            ("goal", s(goal)),
            ("gates", s(gates)),
            ("attempts", s(attempts)),
            ("next_step", s("go on with the task")),
        ],
    )
}

fn report_recall(id: &str, cut: &str) -> NativeCall {
    native(id, "report_recall", &[("cut", s(cut))])
}

/// A reply whose usage puts the next turn past a trigger of 500 permille of
/// the hand-built window (100 000 tokens).
pub(super) fn big(calls: Vec<NativeCall>) -> om_harness::ir::harness_loop::ModelReply {
    calling_with(calls, usage(60_000, 10))
}

// ------------------------------------------------------------------- reading

pub(super) fn run_with(
    rig: &mut Rig,
    plan: &LoopPlan,
    model: &mut dyn ModelPort,
    verifier: Option<&mut Scripted>,
    memory: Option<&mut Notebook>,
) -> LoopRun {
    let mut tools = EnginePort::new(&rig.engine);
    let ports = LoopPorts {
        library: None,
        code: None,
        verifier: verifier.map(|v| v as &mut dyn VerifierPort),
        memory: memory.map(|m| m as &mut dyn MemoryPort),

        workspace: None,
        turns: None,
        bus: None,
        regulator: None,
        journal: None,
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

pub(super) fn get(rig: &Rig, digest: &Digest32) -> Vec<u8> {
    rig.store
        .get(digest)
        .unwrap()
        .unwrap_or_else(|| panic!("the store does not hold {digest}"))
}

pub(super) fn resets_of(run: &LoopRun) -> Vec<ResetBody> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| {
            let EntryKind::Reset(r) = &e.body().kind else {
                return None;
            };
            Some(*r)
        })
        .collect()
}

pub(super) fn turns_of(run: &LoopRun) -> Vec<TurnBody> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| {
            let EntryKind::Turn(t) = &e.body().kind else {
                return None;
            };
            Some(t.clone())
        })
        .collect()
}

pub(super) fn dispositions(run: &LoopRun) -> Vec<Disposition> {
    turns_of(run)
        .iter()
        .flat_map(|t| t.calls.iter().map(|c| c.disposition.clone()))
        .collect()
}

/// The text of the tool result for call `id` in request `n`.
pub(super) fn shown_in(model: &HandBuilt, n: usize, id: &str) -> String {
    for message in model.requests[n].messages.iter().rev() {
        if let Message::ToolResult { call_id, text } = message {
            if call_id == id.as_bytes() {
                return String::from_utf8(text.clone()).unwrap();
            }
        }
    }
    panic!("no tool result for call {id} in request {n}");
}

/// Rebuilds a chain from entry kinds, as a forger who rewrites the file can.
pub(super) fn rechain(log: &LoopLog, kinds: &[EntryKind]) -> (Vec<u8>, Digest32) {
    let mut out = log.encode()[..13].to_vec();
    let mut prev = Digest32::ZERO;
    for (seq, kind) in kinds.iter().enumerate() {
        let encoded = LoopEntryBody {
            prev,
            seq: seq as u64,
            kind: kind.clone(),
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

pub(super) fn kinds_of(log: &LoopLog) -> Vec<EntryKind> {
    log.entries()
        .iter()
        .map(|e| e.body().kind.clone())
        .collect()
}

// ------------------------------------------------------------- H-CTX-1

/// A plan without a reset policy is the plan it was: its bytes carry no
/// policy and keep their version, and a run that passes any trigger never
/// resets and stops at the window as before. (The byte-for-byte proof
/// across the whole recorder is the unchanged HW-1 parity test in
/// `om-harness-model`.)
#[test]
fn h_ctx_1_a_plan_without_reset_keeps_its_bytes_and_never_resets() {
    let base = plan(parts());
    let bytes = base.encode();
    assert_eq!(&bytes[12..14], &[1, 0], "a policy-free plan is version 1");
    assert_eq!(LoopPlan::decode(&bytes).unwrap().encode(), bytes);
    let with = plan(with_reset(parts(), 500, 100, 2)).encode();
    assert_eq!(&with[12..14], &[5, 0], "a reset plan is version 5");

    let mut rig = Rig::new("ctx1b-none");
    let mut model = HandBuilt::replies(vec![
        big(vec![echo("e1", "one")]),
        calling_with(vec![echo("e2", "two")], usage(95_000, 10)),
    ]);
    let run = run_with(&mut rig, &base, &mut model, None, None);
    assert!(resets_of(&run).is_empty());
    assert_eq!(run.outcome, LoopOutcome::ContextWindow);
    // The second request still holds the whole history.
    assert!(matches!(model.requests[1].messages[1], Message::User(_)));
    replays(&mut rig, &base, &run);
}

// ------------------------------------------------------------- H-CTX-2

/// After a reset the request holds the system text, the tool schemas and
/// the report, nothing else, and the report is within its budget. The
/// dropped history is stored whole and the run replays.
#[test]
fn h_ctx_2_after_a_reset_the_request_holds_system_schemas_and_report_only() {
    let mut rig = Rig::new("ctx1b-window");
    let plan = plan(with_reset(parts(), 500, 100, 2));
    let mut model = HandBuilt::replies(vec![
        big(vec![echo("e1", "one")]),
        calling(vec![restate("r1", GOAL, "", "")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_with(&mut rig, &plan, &mut model, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);

    let resets = resets_of(&run);
    assert_eq!(resets.len(), 1);
    let r = &resets[0];
    assert_eq!((r.turn, r.number), (2, 1));
    // The stated rule: tokens = window * budget_permille / 1000, bytes =
    // tokens * REPORT_BYTES_PER_TOKEN.
    assert_eq!(r.budget_tokens, 100_000 * 100 / 1000);
    assert_eq!(r.budget_bytes, r.budget_tokens * REPORT_BYTES_PER_TOKEN);
    let report = get(&rig, &r.text);
    assert_eq!(report.len() as u64, r.text_len);
    assert!(r.text_len <= r.budget_bytes);
    assert!(report.starts_with(b"SITUATION REPORT"));
    // The facts the report was rendered from are stored too.
    assert_eq!(sha256(&get(&rig, &r.facts)), r.facts);

    // The request of turn 2, as sent and as recorded.
    let sent = &model.requests[1];
    assert_eq!(
        sent.messages,
        vec![
            Message::System(b"You are a worker.".to_vec()),
            Message::Notice {
                role: NoticeRole::Reset(1),
                text: report.clone(),
            },
        ]
    );
    let offers: Vec<ToolOffer> = plan.parts().tools.iter().map(|t| t.offer.clone()).collect();
    assert_eq!(sent.tools, offers);
    let turn2 = &turns_of(&run)[1];
    assert_eq!(turn2.lead_notice, Some(NoticeRole::Reset(1)));
    let recorded = get(&rig, &turn2.request);
    assert_eq!(recorded, sent.encode().unwrap());
    assert_eq!(ModelRequest::decode(&recorded).unwrap().messages.len(), 2);

    // What was dropped is stored whole: the task, the reply and the result.
    let dropped = decode_span(&get(&rig, &r.dropped)).unwrap();
    assert_eq!(dropped.len() as u32, r.dropped_last - r.dropped_first + 1);
    assert_eq!(dropped[0], model.requests[0].messages[1]);
    assert_eq!(dropped[0], Message::User(GOAL.as_bytes().to_vec()));
    assert!(matches!(dropped[1], Message::Assistant { .. }));
    assert!(matches!(dropped[2], Message::ToolResult { .. }));
    replays(&mut rig, &plan, &run);
}

/// A report that cannot be rendered within its budget closes the run with
/// `ReportUnrenderable`, naming the budget; nothing is minted, nothing is
/// cut silently.
#[test]
fn h_ctx_2_a_report_over_its_budget_closes_the_run_naming_it() {
    let mut rig = Rig::new("ctx1b-unrenderable");
    // 1 permille of 100 000 tokens: 100 tokens, 400 bytes.
    let plan = plan(with_reset(parts(), 500, 1, 2));
    let mut model = HandBuilt::replies(vec![big(vec![echo("e1", "one")])]);
    let run = run_with(&mut rig, &plan, &mut model, None, None);
    assert_eq!(run.outcome, LoopOutcome::ReportUnrenderable);
    assert!(resets_of(&run).is_empty());
    assert_eq!(model.requests.len(), 1, "the model is not asked again");
    let words = &run.faults[0].text;
    assert!(
        words.contains("reset 1: the situation report cannot be rendered under its budget (100 tokens, 400 bytes at 4 bytes per token)")
            && words.contains("needed="),
        "{words}"
    );
    replays(&mut rig, &plan, &run);
}

// ------------------------------------------------------------- H-CTX-3

/// Nothing but the restate tool runs before a correct readback: another
/// call is refused naming the reset, a wrong readback is refused with the
/// comparison's own words, and after the correct one the run goes on.
#[test]
fn h_ctx_3_nothing_but_restate_runs_before_a_correct_readback() {
    let mut rig = Rig::new("ctx1b-gate");
    let plan = plan(with_reset(parts(), 500, 100, 3));
    let mut model = HandBuilt::replies(vec![
        // A restate before any reset is not due.
        calling(vec![restate("r0", GOAL, "", "")]),
        big(vec![echo("e1", "one")]),
        // After the reset: another call first, then a wrong goal.
        calling(vec![echo("e2", "two"), restate("r1", "Do a task.", "", "")]),
        // A gate row that is not in the record.
        calling(vec![restate("r2", GOAL, "1=pass", "")]),
        // The correct readback, then a call in the same reply runs.
        calling(vec![restate("r3", GOAL, "", ""), echo("e3", "three")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_with(&mut rig, &plan, &mut model, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    let d = dispositions(&run);
    assert_eq!(d[0], Disposition::Refused(CallRefusal::ReadbackNotDue));
    assert!(matches!(d[1], Disposition::Ran { .. }));
    assert_eq!(
        d[2],
        Disposition::Refused(CallRefusal::ReadbackDue { reset: 1 })
    );
    assert_eq!(
        d[3],
        Disposition::Refused(CallRefusal::ReadbackWrong { reset: 1, tries: 1 })
    );
    assert_eq!(
        d[4],
        Disposition::Refused(CallRefusal::ReadbackWrong { reset: 1, tries: 2 })
    );
    let Disposition::Restated { reset, next_step } = d[5] else {
        panic!("{:?}", d[5]);
    };
    assert_eq!(reset, 1);
    assert_eq!(get(&rig, &next_step), b"go on with the task");
    assert!(matches!(d[6], Disposition::Ran { .. }));

    assert!(shown_in(&model, 1, "r0").contains("no readback is due"));
    let due = shown_in(&model, 3, "e2");
    assert!(
        due.contains("the context was reset (reset 1); the first call must be restate"),
        "{due}"
    );
    let wrong = shown_in(&model, 3, "r1");
    assert!(
        wrong.contains("wrong readback 1 of 3 allowed")
            && wrong.contains("goal text differs at byte 3"),
        "{wrong}"
    );
    let wrong = shown_in(&model, 4, "r2");
    assert!(
        wrong.contains("wrong readback 2 of 3 allowed")
            && wrong.contains("gate attempt 1 restated and not recorded"),
        "{wrong}"
    );
    assert!(shown_in(&model, 5, "r3").contains("the readback of reset 1 matches the record"));
    replays(&mut rig, &plan, &run);
}

/// Wrong readbacks up to the plan's limit close the run as
/// `ReadbackFailed`, after the turn that made the last one.
#[test]
fn h_ctx_3_the_readback_limit_closes_the_run() {
    let mut rig = Rig::new("ctx1b-limit");
    let plan = plan(with_reset(parts(), 500, 100, 2));
    let mut model = HandBuilt::replies(vec![
        big(vec![echo("e1", "one")]),
        calling(vec![restate("r1", "", "", "")]),
        calling(vec![restate("r2", GOAL, "", "1=fail")]),
    ]);
    let run = run_with(&mut rig, &plan, &mut model, None, None);
    assert_eq!(run.outcome, LoopOutcome::ReadbackFailed);
    assert_eq!(run.log.closed(), Some(LoopOutcome::ReadbackFailed));
    assert_eq!(model.requests.len(), 3, "the model is not asked again");
    let d = dispositions(&run);
    assert_eq!(
        d[2],
        Disposition::Refused(CallRefusal::ReadbackWrong { reset: 1, tries: 2 })
    );
    let f = facts(&run.log, &plan, &rig.store).unwrap();
    assert_eq!((f.resets[0].wrong, f.resets[0].restated), (2, None));
    replays(&mut rig, &plan, &run);
}

/// The record audit refuses a readback recorded as matching when the
/// reply's readback differs from the facts its reset was rendered from.
/// The record is forged: a wrong readback's receipt is rewritten as a
/// match, with its stored next step, and the chain sealed again, so every
/// other check of that receipt passes. Added for packet HAR-NOTICE after
/// the nightly review's mutant C131 (the audit accepting it) survived.
#[test]
fn h_ctx_3_the_audit_refuses_a_readback_recorded_as_matching_that_differs() {
    let mut rig = Rig::new("ctx1b-forged-match");
    let plan = plan(with_reset(parts(), 500, 100, 1));
    let mut model = HandBuilt::replies(vec![
        big(vec![echo("e1", "one")]),
        calling(vec![restate("r1", "Do a task.", "", "")]),
    ]);
    let run = run_with(&mut rig, &plan, &mut model, None, None);
    assert_eq!(run.outcome, LoopOutcome::ReadbackFailed);
    assert!(facts(&run.log, &plan, &rig.store).is_ok());

    let next_step = rig.store.put(b"go on with the task").unwrap();
    let mut kinds = kinds_of(&run.log);
    let mut forged = 0;
    for kind in &mut kinds {
        if let EntryKind::Turn(t) = kind {
            for c in &mut t.calls {
                if c.disposition
                    == Disposition::Refused(CallRefusal::ReadbackWrong { reset: 1, tries: 1 })
                {
                    c.disposition = Disposition::Restated {
                        reset: 1,
                        next_step,
                    };
                    forged += 1;
                }
            }
        }
    }
    assert_eq!(forged, 1);
    let (bytes, head) = rechain(&run.log, &kinds);
    let log = LoopLog::decode_verified(&bytes, head).expect("the chain itself is sound");
    let e = facts(&log, &plan, &rig.store)
        .expect_err("a forged match was accepted")
        .to_string();
    assert!(
        e.contains("a readback recorded as matching differs from its reset's facts")
            && e.contains("goal text differs at byte 3"),
        "{e}"
    );
}

/// No reset is taken while a readback is due, nor in the turn right after a
/// matched one, even when the endpoint reports a window past the trigger:
/// a second report then would restate nothing new and could loop. Added by
/// the orchestrator's audit (the rule had no test: removing the check left
/// every other test green).
#[test]
fn h_ctx_3_no_second_reset_while_a_readback_is_due_or_just_matched() {
    // A wrong readback under a full window, then the right one.
    let mut rig = Rig::new("ctx1b-no-loop-due");
    let plan = plan(with_reset(parts(), 500, 100, 3));
    let mut model = HandBuilt::replies(vec![
        big(vec![echo("e1", "one")]),
        big(vec![restate("r1", "", "", "")]),
        calling(vec![restate("r2", GOAL, "", "")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_with(&mut rig, &plan, &mut model, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    assert_eq!(resets_of(&run).len(), 1, "one reset, not one per full turn");
    replays(&mut rig, &plan, &run);

    // A matched readback under a full window: the next turn works, it does
    // not reset again.
    let mut rig = Rig::new("ctx1b-no-loop-matched");
    let mut model = HandBuilt::replies(vec![
        big(vec![echo("e1", "one")]),
        big(vec![restate("r1", GOAL, "", "")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_with(&mut rig, &plan, &mut model, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    assert_eq!(resets_of(&run).len(), 1);
    replays(&mut rig, &plan, &run);
}

// ------------------------------------------------------------- H-CTX-4

/// The script of a run with two resets: a reset after turn 1, its readback
/// in turn 2, work in turn 3, a second reset at turn 4 and its readback,
/// then a finish.
fn two_resets() -> Vec<om_harness::ir::harness_loop::ModelReply> {
    vec![
        big(vec![echo("e1", "one")]),
        calling(vec![restate("r1", GOAL, "", "")]),
        big(vec![echo("e2", "two")]),
        calling(vec![restate("r2", GOAL, "", "")]),
        calling(vec![finish("f1", "done")]),
    ]
}

/// A run with two resets replays from the record alone to the same head; a
/// reset whose report digest is changed (and the chain rebuilt around it)
/// fails replay naming the reset.
#[test]
fn h_ctx_4_two_resets_replay_and_a_tampered_report_fails_naming_the_reset() {
    let mut rig = Rig::new("ctx1b-replay");
    let plan = plan(with_reset(parts(), 500, 100, 2));
    let mut model = HandBuilt::replies(two_resets());
    let run = run_with(&mut rig, &plan, &mut model, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    let resets = resets_of(&run);
    assert_eq!(
        resets
            .iter()
            .map(|r| (r.number, r.turn))
            .collect::<Vec<_>>(),
        [(1, 2), (2, 4)]
    );
    // The second reset dropped the first report and what followed it.
    let dropped = decode_span(&get(&rig, &resets[1].dropped)).unwrap();
    assert_eq!(
        dropped[0],
        Message::Notice {
            role: NoticeRole::Reset(1),
            text: get(&rig, &resets[0].text),
        }
    );
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);

    for (which, number) in [(0usize, 1u32), (1, 2)] {
        let mut kinds = kinds_of(&run.log);
        let at = kinds
            .iter()
            .position(|k| matches!(k, EntryKind::Reset(r) if r.number == number))
            .unwrap();
        let EntryKind::Reset(mut body) = kinds[at].clone() else {
            unreachable!()
        };
        body.text = sha256(b"a report the run never wrote");
        kinds[at] = EntryKind::Reset(body);
        let (bytes, head) = rechain(&run.log, &kinds);
        let forged = LoopLog::decode_verified(&bytes, head).unwrap();
        let e = replay_loop(&plan, &forged, &rig.store)
            .err()
            .unwrap_or_else(|| panic!("reset {number}: a tampered report replayed"))
            .to_string();
        assert!(
            e.contains("a reset's report rebuilt from the record is not the one recorded")
                && e.contains(&format!("reset={number}"))
                && e.contains(&format!("rebuilt_text={}", resets[which].text)),
            "reset {number}: {e}"
        );
    }
}

/// The chain's own check places a `Reset`: right after the turn-start
/// reading of its turn, numbered next; and a readback names the latest
/// reset, once.
#[test]
fn h_ctx_4_a_reset_or_readback_out_of_place_fails_verification() {
    let mut rig = Rig::new("ctx1b-place");
    let plan = plan(with_reset(parts(), 500, 100, 2));
    let mut model = HandBuilt::replies(two_resets());
    let run = run_with(&mut rig, &plan, &mut model, None, None);
    let kinds = kinds_of(&run.log);
    let (same, head) = rechain(&run.log, &kinds);
    assert_eq!(head, run.log.head());
    assert!(LoopLog::decode_verified(&same, head).is_ok());
    let first = kinds
        .iter()
        .position(|k| matches!(k, EntryKind::Reset(_)))
        .unwrap();

    let refused = |kinds: &[EntryKind]| {
        let (bytes, head) = rechain(&run.log, kinds);
        match LoopLog::decode_verified(&bytes, head) {
            Ok(_) => panic!("a misplaced entry verified"),
            Err(e) => e.to_string(),
        }
    };
    // Naming a turn other than the one in progress.
    let mut later = kinds.clone();
    if let EntryKind::Reset(b) = &mut later[first] {
        b.turn += 1;
    }
    let e = refused(&later);
    assert!(
        e.contains("a reset that does not belong to the turn in progress"),
        "{e}"
    );
    // Numbered 2 where 1 is due.
    let mut renumbered = kinds.clone();
    if let EntryKind::Reset(b) = &mut renumbered[first] {
        b.number = 2;
    }
    let e = refused(&renumbered);
    assert!(e.contains("a reset that is not the next reset"), "{e}");
    // Not right after the turn-start reading.
    let mut early = kinds.clone();
    let entry = early.remove(first);
    early.insert(first - 1, entry);
    let e = refused(&early);
    assert!(
        e.contains("a reset that does not follow the turn-start reading of its turn"),
        "{e}"
    );
    // A readback naming a reset other than the latest.
    let mut wrong = kinds.clone();
    let restated_at = wrong
        .iter()
        .rposition(|k| {
            let EntryKind::Turn(t) = k else {
                return false;
            };
            t.calls
                .iter()
                .any(|c| matches!(c.disposition, Disposition::Restated { reset: 2, .. }))
        })
        .unwrap();
    if let EntryKind::Turn(t) = &mut wrong[restated_at] {
        for c in &mut t.calls {
            if let Disposition::Restated { reset, .. } = &mut c.disposition {
                *reset = 1;
            }
        }
    }
    let e = refused(&wrong);
    assert!(
        e.contains("a readback that is not the first readback of the latest reset"),
        "{e}"
    );
}

// ------------------------------------------------------------- H-CTX-5

/// The report of reset 2 holds reset 1 and every gate and attempt row since
/// the start, in its never-cut part; the readback of reset 2 must restate
/// them all.
#[test]
fn h_ctx_5_the_second_report_holds_the_first_reset_and_every_gate_and_attempt() {
    let mut rig = Rig::new("ctx1b-chain");
    let plan = plan(with_reset(with_attempts(parts(), 8), 500, 100, 3));
    let mut model = HandBuilt::replies(vec![
        big(vec![attempt("a1", 0, "", "", "first")]),
        calling(vec![restate("r1", GOAL, "1=fail", "1=fail")]),
        big(vec![attempt("a2", 1, "f1", "changed the bound", "second")]),
        // Reset 2: a readback that forgets attempt 1 is refused naming it.
        calling(vec![restate("r2", GOAL, "2=fail", "2=fail")]),
        calling(vec![restate("r3", GOAL, "1=fail,2=fail", "1=fail,2=fail")]),
        calling(vec![attempt("a3", 2, "f2", "checked the caller", "third")]),
    ]);
    let mut verifier = Scripted::passing_after(&["f1", "f2"]);
    let run = run_with(&mut rig, &plan, &mut model, Some(&mut verifier), None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    let wrong = shown_in(&model, 4, "r2");
    assert!(
        wrong.contains("gate attempt 1 missing (recorded fail)")
            && wrong.contains("attempt 1 missing"),
        "{wrong}"
    );

    let resets = resets_of(&run);
    assert_eq!(resets.len(), 2);
    let second = String::from_utf8(get(&rig, &resets[1].text)).unwrap();
    let never_cut = &second[..second.find("== open items").unwrap_or(second.len())];
    assert!(
        never_cut.contains("== resets (1; restate tool \"restate\""),
        "{second}"
    );
    assert!(
        never_cut.contains(&format!(
            "  reset 1 (turn 2): facts sha256={}; report sha256={}",
            resets[0].facts, resets[0].text
        )) && never_cut.contains("readback matched after 0 wrong"),
        "{second}"
    );
    assert!(
        never_cut.contains(
            "== gate table: finish tool \"finish\", verifier \"engineering_verify\" (2 attempts)"
        ),
        "{second}"
    );
    for row in [
        "  attempt 1 (turn 1 call 0): fail",
        "  attempt 2 (turn 3 call 0): fail",
    ] {
        assert!(never_cut.contains(row), "{row}: {second}");
    }
    assert!(
        never_cut.contains("== attempts at the gate (2;"),
        "{second}"
    );
    for row in ["  attempt 1: fail, moved", "  attempt 2: fail, moved"] {
        assert!(never_cut.contains(row), "{row}: {second}");
    }
    // The closed run's facts hold both resets, each matched.
    let f = facts(&run.log, &plan, &rig.store).unwrap();
    assert_eq!(f.resets.len(), 2);
    assert_eq!(f.resets.iter().map(|r| r.wrong).collect::<Vec<_>>(), [0, 1]);
    assert!(f.resets.iter().all(|r| r.restated.is_some()));
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
}

/// A section the report cut is read back exactly, uncut, by the report
/// recall tool; a cut this run's reports do not name is refused.
#[test]
fn h_ctx_5_a_cut_section_is_recalled_exactly() {
    let mut rig = Rig::new("ctx1b-recall");
    // 10 000 tokens of window; the report may take 70 permille: 700
    // tokens, 2800 bytes. Twelve calls do not fit beside the fixed part.
    let plan = plan(with_reset(parts(), 500, 70, 2));
    let many: Vec<NativeCall> = (0..12)
        .map(|i| echo(&format!("e{i}"), &format!("call number {i}")))
        .collect();
    let mut model = HandBuilt::replies(vec![
        calling_with(many, usage(6_000, 10)),
        calling(vec![restate("r1", GOAL, "", "")]),
    ]);
    model.window = Some(10_000);
    model
        .script
        .push_back(Ok(calling(vec![finish("f1", "done")])));
    // The cut line names the section to recall; the run is driven again
    // with the recall call once the report is known.
    let first = run_with(&mut rig, &plan, &mut model, None, None);
    assert_eq!(first.outcome, LoopOutcome::Finished, "{:?}", first.faults);
    let r = &resets_of(&first)[0];
    assert!(r.cuts > 0, "the report cut nothing");
    let report = String::from_utf8(get(&rig, &r.text)).unwrap();
    let recall_at = report.find("recall: ").expect("a cut line") + "recall: ".len();
    let cut = report[recall_at..]
        .split(", proven by")
        .next()
        .unwrap()
        .to_string();
    assert!(cut.starts_with(&format!("sitrep={} ", r.facts)), "{cut}");

    // The same rig (the executor's identity is in the facts), a fresh
    // clock: the run is the same up to the reset.
    let mut model = HandBuilt::replies(vec![
        calling_with(
            (0..12)
                .map(|i| echo(&format!("e{i}"), &format!("call number {i}")))
                .collect(),
            usage(6_000, 10),
        ),
        calling(vec![restate("r1", GOAL, "", "")]),
        calling(vec![
            report_recall("c1", &cut),
            report_recall(
                "c2",
                &format!("sitrep={} calls[0..=0]", sha256(b"no report")),
            ),
            report_recall("c3", "calls[0..=0]"),
        ]),
        calling(vec![finish("f1", "done")]),
    ]);
    model.window = Some(10_000);
    let run = run_with(&mut rig, &plan, &mut model, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    assert_eq!(
        resets_of(&run)[0].text,
        r.text,
        "the same run, the same report"
    );
    let d = dispositions(&run);
    let Disposition::ReportRecalled { facts: f, text } = d[d.len() - 4] else {
        panic!("{:?}", d[d.len() - 4]);
    };
    assert_eq!(f, r.facts);
    // The facts of the log up to the reset are the stored facts.
    let at = run
        .log
        .entries()
        .iter()
        .position(|e| matches!(e.body().kind, EntryKind::Reset(_)))
        .unwrap();
    let held = facts(&run.log.prefix(at).unwrap(), &plan, &rig.store).unwrap();
    assert_eq!(held.digest(), f);
    assert_eq!(held.encode(), get(&rig, &f));
    let (section, range) = cut.split_once(' ').unwrap().1.split_once('[').unwrap();
    let (a, b) = range.trim_end_matches(']').split_once("..=").unwrap();
    let want = recall_section_with(
        &held,
        None,
        section,
        a.parse().unwrap(),
        b.parse().unwrap(),
        Shown::Everything,
    )
    .unwrap();
    assert_eq!(get(&rig, &text), want.as_bytes());
    assert_eq!(shown_in(&model, 3, "c1"), want, "uncut, as stored");
    assert!(want.lines().count() > 1);
    assert_eq!(d[d.len() - 3], Disposition::Refused(CallRefusal::NoSuchCut));
    assert!(shown_in(&model, 3, "c2").contains("no reset of this run stored"));
    assert_eq!(d[d.len() - 2], Disposition::Refused(CallRefusal::NoSuchCut));
    assert!(shown_in(&model, 3, "c3").contains("expected sitrep=<64 lowercase hex>"));
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
}

// ------------------------------------------------------------- H-CTX-6

/// With a memory the loop commits each report through the port and the
/// `Reset` entry receipts the answer; with a failing port the reset still
/// happens, the failure is receipted and the run goes on.
#[test]
fn h_ctx_6_each_report_is_committed_and_a_failing_port_does_not_stop_the_reset() {
    let mut rig = Rig::new("ctx1b-memory");
    let plan = plan(with_memory(with_reset(parts(), 500, 100, 2)));
    let mut model = HandBuilt::replies(two_resets());
    let mut notebook = Notebook::new();
    let run = run_with(&mut rig, &plan, &mut model, None, Some(&mut notebook));
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    assert_eq!(notebook.asked, 2, "one commit per report");
    let memory = sha256(b"a hand-built notebook");
    for r in resets_of(&run) {
        let ResetMemory::Committed { memory: m, answer } = r.memory else {
            panic!("reset {}: {:?}", r.number, r.memory);
        };
        assert_eq!(m, memory);
        let report = get(&rig, &r.text);
        let MemoryAnswer::Committed { content, .. } =
            MemoryAnswer::decode(&get(&rig, &answer)).unwrap()
        else {
            panic!("not a commit answer");
        };
        assert_eq!(content, sha256(&report));
    }
    // The memory is gone; replay reads the answers from the store.
    drop(notebook);
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);

    let mut rig = Rig::new("ctx1b-memory-fails");
    let mut model = HandBuilt::replies(two_resets());
    let mut notebook = Notebook::new();
    notebook.fail = true;
    let run = run_with(&mut rig, &plan, &mut model, None, Some(&mut notebook));
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    let resets = resets_of(&run);
    assert_eq!(resets.len(), 2);
    for r in &resets {
        assert_eq!(r.memory, ResetMemory::Failed { memory });
    }
    assert_eq!(run.faults.len(), 2);
    assert!(run
        .faults
        .iter()
        .all(|f| f.text.contains("the notebook is closed")));
    assert!(matches!(
        model.requests[1].messages[1],
        Message::Notice {
            role: NoticeRole::Reset(1),
            ..
        }
    ));
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
}

// ------------------------------------------------- the budget, hidden

/// What a report says of the run's budget, one mark for each line, and of
/// latency under hooks.
const BUDGET_MARKS: [&str; 8] = [
    "  turns: ",
    "  tool calls: ",
    "  tokens: ",
    "  idle turns in a row: ",
    "  wall: ",
    "  context: ",
    "model attempt latencies",
    "call latencies",
];

/// Under `lean_reset` neither the report nor a recalled section tells the
/// model what the run used or has left; the stored facts still hold it, and
/// the run replays. The same run without the rule shows every line.
#[test]
fn a_report_that_hides_the_budget_holds_no_line_of_it_and_recalls_none() {
    for hidden in [false, true] {
        let mut rig = Rig::new("budget-hidden");
        let mut p = with_reset(parts(), 500, 100, 2);
        p.policy.hooks = true;
        p.policy.lean_reset = hidden;
        let plan = plan(p);
        let start = || {
            vec![
                big(vec![echo("e1", "one")]),
                calling(vec![restate("r1", GOAL, "", "")]),
            ]
        };
        let mut script = start();
        script.push(calling(vec![finish("f1", "done")]));
        let mut model = HandBuilt::replies(script);
        let first = run_with(&mut rig, &plan, &mut model, None, None);
        assert_eq!(first.outcome, LoopOutcome::Finished, "{:?}", first.faults);
        let r = &resets_of(&first)[0];
        assert_eq!(r.cuts, 0);
        let report = String::from_utf8(get(&rig, &r.text)).unwrap();
        for mark in BUDGET_MARKS {
            assert_eq!(report.contains(mark), !hidden, "{hidden} {mark}\n{report}");
        }
        assert_eq!(report.contains(" left"), !hidden, "{report}");
        assert!(report.contains("  outcome: none recorded"), "{report}");

        let mut script = start();
        script.push(calling(vec![
            report_recall("c1", &format!("sitrep={} standing[0..=0]", r.facts)),
            report_recall("c2", &format!("sitrep={} standing[1..=1]", r.facts)),
            report_recall("c3", &format!("sitrep={} hooks.model[0..=0]", r.facts)),
        ]));
        script.push(calling(vec![finish("f1", "done")]));
        let mut model = HandBuilt::replies(script);
        let run = run_with(&mut rig, &plan, &mut model, None, None);
        assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
        assert_eq!(resets_of(&run)[0].facts, r.facts);
        assert!(shown_in(&model, 3, "c1").contains("  outcome: none recorded"));
        // The second line: the first of the budget, or what follows them.
        let turns = shown_in(&model, 3, "c2");
        let latency = shown_in(&model, 3, "c3");
        if hidden {
            assert!(turns.contains("  policy: hooks on"), "{turns}");
            for text in [&turns, &latency] {
                assert!(BUDGET_MARKS.iter().all(|m| !text.contains(m)), "{text}");
            }
        } else {
            assert!(turns.contains("  turns: 1 used of "), "{turns}");
            assert!(latency.contains(" ms, between entries "), "{latency}");
        }

        // The record keeps every fact.
        let at = kinds_of(&run.log)
            .iter()
            .position(|k| matches!(k, EntryKind::Reset(_)))
            .unwrap();
        let held = facts(&run.log.prefix(at).unwrap(), &plan, &rig.store).unwrap();
        assert_eq!(held.encode(), get(&rig, &r.facts));
        let all = recall_section_with(&held, None, "standing", 0, 5, Shown::Everything).unwrap();
        assert!(all.contains("  turns: 1 used of "), "{all}");
        replays(&mut rig, &plan, &run);
    }
}

/// The rule is plan version 24, whatever else the plan asks, and needs a
/// reset policy.
#[test]
fn a_plan_with_a_lean_reset_is_version_24_and_resets() {
    let past = sha256(b"the past runs");
    for (governed, acting) in [(false, None), (true, None), (true, Some(past))] {
        let mut p = with_reset(parts(), 500, 100, 2);
        p.policy.governed = governed;
        p.policy.acting = acting;
        p.policy.lean_reset = true;
        let bytes = plan(p.clone()).encode();
        assert_eq!(bytes[12], 24);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!(back.parts().policy, p.policy);
        assert_eq!(back.encode(), bytes);
    }
    let mut p = parts();
    p.policy.lean_reset = true;
    let e = LoopPlan::new(p).unwrap_err().to_string();
    assert!(e.contains("lean reset"), "{e}");
}

/// The words of `text` that are a digest.
fn digests(text: &str) -> Vec<&str> {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() == 64 && w.bytes().all(|b| b.is_ascii_hexdigit()))
        .collect()
}

/// A lean reset waits until the context holds twice what the last one dropped,
/// takes `none` for an empty list, and its report holds the work and no
/// proof of it: one digest, the goal's. The same replies under the reset of
/// plans before version 24 reset again at once and show all of it.
#[test]
fn a_lean_reset_waits_for_a_doubled_context_and_reports_only_the_work() {
    let start = |none: &str| {
        vec![
            // Reset 1 drops 30 010 tokens.
            calling_with(vec![echo("e1", "one")], usage(30_000, 10)),
            calling_with(
                vec![echo("e0", "early"), restate("r0", GOAL, "1=pass", none)],
                usage(10_000, 10),
            ),
            calling_with(vec![restate("r1", GOAL, none, none)], usage(10_100, 10)),
            big(vec![echo("e2", "two")]),
        ]
    };
    let end = |none: &str| {
        vec![
            calling(vec![restate("r2", GOAL, none, none)]),
            calling(vec![finish("f1", "done")]),
        ]
    };
    for lean in [true, false] {
        let mut p = with_reset(parts(), 300, 100, 3);
        p.policy.lean_reset = lean;
        let plan = plan(p);
        let mut rig = Rig::new("lean-reset");
        let none = if lean { "none" } else { "" };
        let mut script = start(none);
        if lean {
            // 60 010 tokens are not twice 30 010; 80 010 are.
            script.push(calling_with(vec![echo("e3", "three")], usage(80_000, 10)));
        }
        script.extend(end(none));
        let mut model = HandBuilt::replies(script);
        let run = run_with(&mut rig, &plan, &mut model, None, None);
        assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
        let resets = resets_of(&run);
        let turns: Vec<u32> = resets.iter().map(|r| r.turn).collect();
        assert_eq!(turns, if lean { [2, 6] } else { [2, 5] });
        let report = String::from_utf8(get(&rig, &resets[1].text)).unwrap();
        assert_eq!(resets[1].cuts, 0);
        assert!(report.contains("== resets (1; restate tool"), "{report}");
        assert!(
            report.contains("  turn 4 call 0 \"echo\": ran: "),
            "{report}"
        );
        for noise in [
            "  reset 1 (turn 2)",
            "readback_due",
            "readback_wrong",
            "\"restate\": ran",
        ] {
            assert_eq!(report.contains(noise), !lean, "{noise}\n{report}");
        }
        let goal = sha256(GOAL.as_bytes()).to_string();
        assert_eq!(digests(&report) == [goal.as_str()], lean, "{report}");
        replays(&mut rig, &plan, &run);
    }
    // `none` is a wrong list under a plan before version 24.
    let mut rig = Rig::new("lean-reset-none");
    let plan = plan(with_reset(parts(), 500, 100, 1));
    let mut model = HandBuilt::replies(vec![
        big(vec![echo("e1", "one")]),
        calling(vec![restate("r1", GOAL, "none", "none")]),
    ]);
    let run = run_with(&mut rig, &plan, &mut model, None, None);
    assert_eq!(run.outcome, LoopOutcome::ReadbackFailed);
    replays(&mut rig, &plan, &run);
}

/// A lean reset does not wait when the next request would not fit: the run
/// resets where it would have closed for want of room.
#[test]
fn a_lean_reset_waits_no_longer_than_the_window_lasts() {
    let mut p = with_reset(parts(), 500, 100, 3);
    p.policy.lean_reset = true;
    let stop = 100_000 * u32::from(p.budget.window_stop_permille) / 1000;
    let most = stop - p.sampling.max_output_tokens;
    let plan = plan(p);
    for (used, resets) in [(most, 1), (most + 1, 2)] {
        let mut rig = Rig::new("lean-reset-stop");
        let mut script = vec![
            big(vec![echo("e1", "one")]),
            calling_with(vec![restate("r1", GOAL, "none", "none")], usage(most, 0)),
            calling_with(vec![echo("e2", "two")], usage(used, 0)),
        ];
        if resets == 2 {
            script.push(calling(vec![restate("r2", GOAL, "none", "none")]));
        }
        script.push(calling(vec![finish("f1", "done")]));
        let mut model = HandBuilt::replies(script);
        let run = run_with(&mut rig, &plan, &mut model, None, None);
        assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
        assert_eq!(resets_of(&run).len(), resets, "used={used}");
        replays(&mut rig, &plan, &run);
    }
}

/// A handed entry follows the reset of its own number, the second as the
/// first.
#[test]
fn a_handed_entry_follows_the_reset_of_its_own_number() {
    use om_harness::agent::ChainOrder;
    use om_harness::ir::harness_loop::{HandedBody, InputPoint};
    let mut order = ChainOrder::default();
    let d = |n| Digest32([n; 32]);
    let handed = |reset, entries| {
        EntryKind::Handed(HandedBody {
            reset,
            graph: d(1),
            entries,
            neighbourhood: d(2),
            file_bytes: 0,
            budget_bytes: 4000,
            handed: Vec::new(),
            cut: Vec::new(),
            pins: None,
        })
    };
    let open = EntryKind::Open {
        plan: d(3),
        model: d(4),
        window: 8192,
    };
    order.admit(&open).unwrap();
    for number in 1..=2 {
        let turn = EntryKind::Input {
            turn: 1,
            point: InputPoint::TurnStart,
            elapsed_millis: 0,
            cancelled: false,
        };
        order.admit(&turn).unwrap();
        let reset = EntryKind::Reset(ResetBody {
            turn: 1,
            number,
            facts: d(5),
            text: d(6),
            text_len: 400,
            budget_tokens: 100,
            budget_bytes: 400,
            cuts: 0,
            dropped_first: 1,
            dropped_last: 9,
            dropped: d(7),
            memory: ResetMemory::None,
        });
        order.admit(&reset).unwrap();
        let entries = u64::from(number) * 3 - 1;
        if number == 2 {
            // The first reset's own, once more.
            let e = order.clone().admit(&handed(1, entries)).unwrap_err();
            assert!(e.contains("directly follow the reset of its number"), "{e}");
        }
        order.admit(&handed(number, entries)).unwrap();
    }
}
