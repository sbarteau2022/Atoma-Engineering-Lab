//! The situation report's facts (packet SIT-1, `evidence/review/harness-r22.txt`
//! sections 13 and 16): hypotheses H-SIT-1 to H-SIT-4 on run folders made by
//! the real loop, the real `DirStore` and the real process executor, laid
//! out as `om-loop` lays them out, and on the runs recorded under
//! `evidence/`.
//!
//! The replies are the hand-built protocol cases of `agent_kit`
//! ([`HandBuilt`]), and so is the verifier's answer list here: typed answers
//! written in the test. Nothing else is hand-built: the loop, the store, the
//! processes and the chain are the real ones.
//!
//! Provenance: written in this repository (packet SIT-1, 2026-12-18).

use super::agent_kit::{
    calling, calling_with, echo, finish, native, parts, s, shell, usage, Clock, HandBuilt,
    HandBuiltTools,
};
use super::agent_policy::{
    attempt, commit, hypothesis, recall, research, with_attempts, with_hooks, with_memory,
    with_phases, Notebook, Scripted, Served,
};
use super::common::{executor, TempDir};
use om_harness::agent::sitrep::{
    facts, facts_from_folder, readback, render, verify, verify_folder, CallClass, CallOutcome,
    CommandBytes, GateDetail, GateVerdict, MissingPhase, OpenItem, Restated, RestatedAttempt,
    RestatedGate, RestatedGoal, SitrepFacts,
};
use om_harness::ir::harness_loop::{
    ArchivePolicy, ArgValue, AttemptFault, CallRefusal, Disposition, EntryKind, FinishVerifier,
    InputPoint, LoopEntryBody, LoopOutcome, LoopPlan, LoopPlanParts, MemoryAnswer, MemoryOp,
    ModelFailureKind, ModelReply, NoteKind, ParamDecl, ParamType, ToolDecl, ToolOffer, ToolTarget,
};
use om_harness::{
    run_loop, run_loop_ports, run_loop_verified, sha256, DirStore, Engine, EnginePort, LoopLog,
    LoopPorts, MemoryPort, ModelError, VerifierPort, VerifyAnswer,
};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

// ------------------------------------------------------------------ the kit

struct Answers(VecDeque<VerifyAnswer>);

impl VerifierPort for Answers {
    fn verify(&mut self, name: &[u8], _summary: &[u8]) -> Result<VerifyAnswer, OmError> {
        assert_eq!(name, b"engineering_verify");
        self.0
            .pop_front()
            .ok_or_else(|| OmError::Refused("the verifier's answer list is spent".to_string()))
    }
}

/// Runs the real loop and writes the folder as `om-loop` writes it:
/// `plan.bin`, `loop.log`, `loop.head`, `store/`, `work/`.
fn record(
    root: &Path,
    name: &str,
    p: LoopPlanParts,
    script: Vec<Result<ModelReply, ModelError>>,
    window: u32,
    verdicts: Option<Vec<VerifyAnswer>>,
) -> PathBuf {
    let folder = root.join(name);
    let work = folder.join("work");
    fs::create_dir_all(&work).unwrap();
    let plan = LoopPlan::new(p).unwrap();
    let engine = Engine::with_executor(executor(&work));
    let mut store = DirStore::open(folder.join("store")).unwrap();
    let mut model = HandBuilt::new(script);
    model.window = Some(window);
    let mut tools = EnginePort::new(&engine);
    let mut clock = Clock::ticking(7);
    let run = match verdicts {
        None => run_loop(&plan, &mut model, &mut tools, &mut clock, &mut store),
        Some(v) => run_loop_verified(
            &plan,
            &mut model,
            &mut tools,
            &mut clock,
            &mut store,
            &mut Answers(v.into()),
        ),
    }
    .unwrap_or_else(|abort| panic!("the loop could not finish: {}", abort.error));
    write_folder(&folder, &plan, &run.log);
    folder
}

fn write_folder(folder: &Path, plan: &LoopPlan, log: &LoopLog) {
    fs::write(folder.join("plan.bin"), plan.encode()).unwrap();
    let head = log.write_new(&folder.join("loop.log")).unwrap();
    fs::write(folder.join("loop.head"), format!("{head}\n")).unwrap();
}

/// As [`record`], under a plan with a run policy (packet LOOP-2), through
/// `run_loop_ports` with the ports of `agent_policy`'s kit: the hand-built
/// replies behind [`Served`] (a request id per attempt, from 100), the
/// verifier's typed answers ([`Scripted`]) and the hand-built memory port
/// ([`Notebook`]). The tool port is the real engine.
fn record_policy(
    root: &Path,
    name: &str,
    p: LoopPlanParts,
    replies: Vec<Result<ModelReply, ModelError>>,
    mut verifier: Option<Scripted>,
    mut memory: Option<Notebook>,
) -> PathBuf {
    let folder = root.join(name);
    let work = folder.join("work");
    fs::create_dir_all(&work).unwrap();
    let plan = LoopPlan::new(p).unwrap();
    let engine = Engine::with_executor(executor(&work));
    let mut store = DirStore::open(folder.join("store")).unwrap();
    let mut model = Served {
        inner: HandBuilt::new(replies),
        next: 100,
        last: None,
    };
    let mut tools = EnginePort::new(&engine);
    let mut clock = Clock::ticking(7);
    let ports = LoopPorts {
        library: None,
        code: None,
        verifier: verifier.as_mut().map(|v| v as &mut dyn VerifierPort),
        memory: memory.as_mut().map(|m| m as &mut dyn MemoryPort),

        workspace: None,
        turns: None,
        bus: None,
        regulator: None,
        journal: None,
    };
    let run = run_loop_ports(&plan, &mut model, &mut tools, &mut clock, &mut store, ports)
        .unwrap_or_else(|abort| panic!("the loop could not finish: {}", abort.error));
    write_folder(&folder, &plan, &run.log);
    folder
}

/// Every part of the policy: a build tool refused before the records, the
/// research and hypothesis records, a build call, a memory commit and
/// recall, an attempt the gate fails, more work, and an attempt that
/// answers it and passes; hooks throughout, with a retried model failure.
fn policy_run(root: &Path) -> PathBuf {
    let p = with_hooks(with_memory(with_attempts(with_phases(parts()), 3)));
    record_policy(
        root,
        "policy",
        p,
        vec![
            Ok(calling_with(vec![echo("b1", "too early")], usage(10, 2))),
            Ok(calling_with(vec![research("r1")], usage(12, 2))),
            Ok(calling_with(vec![hypothesis("h1")], usage(14, 2))),
            Ok(calling_with(vec![echo("b2", "now")], usage(16, 2))),
            Ok(calling_with(
                vec![commit("m1", "the length check is off by one")],
                usage(18, 2),
            )),
            Err(ModelError::new(ModelFailureKind::RateLimited, "busy")),
            Ok(calling_with(
                vec![recall("q1", "length check")],
                usage(20, 2),
            )),
            Ok(calling_with(
                vec![attempt("a1", 0, "", "", "fixed the bound")],
                usage(22, 2),
            )),
            Ok(calling_with(vec![echo("b3", "fix again")], usage(24, 2))),
            Ok(calling_with(
                vec![attempt(
                    "a2",
                    1,
                    "the bound was checked after the read",
                    "check before the read",
                    "fixed the bound again",
                )],
                usage(26, 2),
            )),
        ],
        Some(Scripted::passing_after(&["the round trip still fails"])),
        Some(Notebook::new()),
    )
}

/// Attempts that do not move and learn nothing: the stall limit of 2
/// closes the run `stalled` after its third attempt.
fn stalled_run(root: &Path) -> PathBuf {
    record_policy(
        root,
        "stalled",
        with_attempts(parts(), 2),
        vec![
            Ok(calling(vec![attempt("a1", 0, "", "", "try")])),
            Ok(calling(vec![echo("e1", "one")])),
            Ok(calling(vec![attempt(
                "a2",
                1,
                "the same finding",
                "ran one",
                "try",
            )])),
            Ok(calling(vec![echo("e2", "two")])),
            Ok(calling(vec![attempt(
                "a3",
                2,
                "the same finding",
                "ran two",
                "try",
            )])),
        ],
        Some(Scripted::failing(&["same", "same", "same"])),
        None,
    )
}

/// A repeated approach, then attempts that do not state what they answer.
fn refused_attempts_run(root: &Path) -> PathBuf {
    record_policy(
        root,
        "refused-attempts",
        with_attempts(parts(), 8),
        vec![
            Ok(calling(vec![attempt("a1", 0, "", "", "fixed")])),
            Ok(calling(vec![attempt(
                "a2",
                1,
                "the bound",
                "nothing",
                "fixed",
            )])),
            Ok(calling(vec![attempt("a3", 0, "c", "x", "second")])),
            Ok(calling(vec![attempt("a4", 1, "", "x", "second")])),
            Ok(calling(vec![echo("e1", "work")])),
            Ok(calling(vec![attempt(
                "a5",
                1,
                "the bound",
                "ran the echo",
                "fixed",
            )])),
        ],
        Some(Scripted::passing_after(&["finding one"])),
        None,
    )
}

/// A memory port that cannot answer.
fn memory_failed_run(root: &Path) -> PathBuf {
    let mut notebook = Notebook::new();
    notebook.fail = true;
    record_policy(
        root,
        "memory-failed",
        with_memory(parts()),
        vec![
            Ok(calling(vec![commit("m1", "x")])),
            Ok(calling(vec![finish("f1", "done")])),
        ],
        None,
        Some(notebook),
    )
}

/// The policy scenarios.
fn policy_scenarios(root: &Path) -> Vec<PathBuf> {
    vec![
        policy_run(root),
        stalled_run(root),
        refused_attempts_run(root),
        memory_failed_run(root),
    ]
}

fn clean(root: &Path) -> PathBuf {
    record(
        root,
        "clean",
        parts(),
        vec![
            Ok(calling_with(vec![echo("e1", "alpha")], usage(10, 5))),
            Ok(calling_with(vec![finish("f", "done")], usage(20, 5))),
        ],
        100_000,
        None,
    )
}

/// A retried model failure; a tool the plan does not offer; a deny-listed
/// argument; a shell that exits 3; a call past the run's call budget. The
/// budget is then spent, so the run closes `tool_call_limit` before the
/// finish of the script is asked for.
fn refused_and_failed(root: &Path) -> PathBuf {
    let mut p = parts();
    p.budget.max_tool_calls = 2;
    record(
        root,
        "refused-and-failed",
        p,
        vec![
            Err(ModelError::new(ModelFailureKind::RateLimited, "slow down")),
            Ok(calling_with(
                vec![
                    native("u1", "nope", &[("text", s("x"))]),
                    native("g1", "guarded", &[("text", s("forbidden"))]),
                    shell("s1", "echo out; exit 3"),
                    echo("e1", "one"),
                    echo("e2", "two"),
                ],
                usage(30, 9),
            )),
            Ok(calling_with(vec![finish("f", "done")], usage(60, 4))),
        ],
        100_000,
        None,
    )
}

fn verified(root: &Path) -> PathBuf {
    let mut p = parts();
    p.verifier = Some(FinishVerifier {
        name: b"engineering_verify".to_vec(),
    });
    record(
        root,
        "verified",
        p,
        vec![
            Ok(calling_with(vec![finish("f1", "first")], usage(10, 3))),
            Ok(calling_with(vec![echo("e1", "fix")], usage(15, 3))),
            Ok(calling_with(vec![finish("f2", "second")], usage(20, 3))),
        ],
        100_000,
        Some(vec![
            VerifyAnswer::Fail(b"not yet: the test still fails".to_vec()),
            VerifyAnswer::Pass(b"checked".to_vec()),
        ]),
    )
}

fn with_archive(mut p: LoopPlanParts) -> LoopPlanParts {
    let int = |name: &str, hi: i64| ParamDecl {
        name: name.as_bytes().to_vec(),
        ty: ParamType::Int { lo: 0, hi },
        description: format!("the {name}").into_bytes(),
        required: true,
        default: None,
        format: None,
    };
    p.tools.push(ToolDecl {
        offer: ToolOffer {
            name: b"recall".to_vec(),
            description: b"read back an archived message exactly".to_vec(),
            params: vec![int("archive", 1000), int("message", 65535)],
        },
        target: ToolTarget::Recall,
    });
    p.archive = Some(ArchivePolicy {
        trigger_permille: 600,
        keep_recent_turns: 2,
        pointer_text: b"Earlier messages were archived unchanged.".to_vec(),
    });
    p
}

/// Four echoes, the last reporting a large prompt: the loop archives,
/// recalls one archived message and finishes.
fn archived(root: &Path) -> PathBuf {
    let recall = |id: &str, a: i64, m: i64| {
        native(
            id,
            "recall",
            &[("archive", ArgValue::Int(a)), ("message", ArgValue::Int(m))],
        )
    };
    record(
        root,
        "archived",
        with_archive(parts()),
        vec![
            Ok(calling_with(vec![echo("e1", "alpha")], usage(100, 5))),
            Ok(calling_with(vec![echo("e2", "beta")], usage(150, 5))),
            Ok(calling_with(vec![echo("e3", "gamma")], usage(200, 5))),
            Ok(calling_with(vec![echo("e4", "delta")], usage(500, 5))),
            Ok(calling_with(vec![recall("r1", 1, 1)], usage(300, 5))),
            Ok(calling_with(vec![finish("f", "done")], usage(320, 5))),
        ],
        1000,
        None,
    )
}

/// A model that fails in a way that is not retried: the run closes
/// `model_failed_auth` after one attempt.
fn model_fails(root: &Path) -> PathBuf {
    record(
        root,
        "model-fails",
        parts(),
        vec![Err(ModelError::new(ModelFailureKind::Auth, "401"))],
        100_000,
        None,
    )
}

/// `n` echoes, each with its own text, then a finish.
fn long_run(root: &Path, n: usize) -> PathBuf {
    let mut p = parts();
    p.budget.max_turns = (n + 10) as u32;
    p.budget.max_tool_calls = (n + 10) as u32;
    p.budget.wall_millis = 86_400_000;
    let mut script: Vec<Result<ModelReply, ModelError>> = (0..n)
        .map(|i| {
            Ok(calling_with(
                vec![echo(&format!("e{i}"), &format!("line {i}"))],
                usage(100 + i as u32, 5),
            ))
        })
        .collect();
    script.push(Ok(calling_with(vec![finish("f", "done")], usage(900, 5))));
    record(root, "long", p, script, 100_000, None)
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// The frames of a log file: (offset of the frame, body, digest).
fn frames(bytes: &[u8]) -> Vec<(usize, Vec<u8>, Digest32)> {
    let mut out = Vec::new();
    let mut pos = 13;
    while pos < bytes.len() {
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let body = bytes[pos + 4..pos + 4 + len].to_vec();
        let digest = Digest32(bytes[pos + 4 + len..pos + 36 + len].try_into().unwrap());
        out.push((pos, body, digest));
        pos += 36 + len;
    }
    out
}

/// The `clean` run cut off right after its first `Intent` entry, as the
/// partial chain of a run that ended in an error.
fn cut_off(root: &Path, clean: &Path) -> PathBuf {
    let to = root.join("cut-off");
    copy_dir(clean, &to);
    fs::remove_file(to.join("loop.log")).unwrap();
    fs::remove_file(to.join("loop.head")).unwrap();
    let bytes = fs::read(clean.join("loop.log")).unwrap();
    let all = frames(&bytes);
    let keep = all
        .iter()
        .position(|(_, body, _)| {
            matches!(
                LoopEntryBody::decode(body, 0).unwrap().kind,
                EntryKind::Intent { .. }
            )
        })
        .expect("the clean run has an intent entry");
    let end = all[keep].0 + 36 + all[keep].1.len();
    fs::write(to.join("loop.partial.log"), &bytes[..end]).unwrap();
    fs::write(to.join("loop.partial.head"), format!("{}\n", all[keep].2)).unwrap();
    to
}

fn evidence(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence")
        .join(rel)
}

fn recorded() -> Vec<PathBuf> {
    [
        "m1/harness/three-step",
        "m1/harness/finish-beside",
        "m1/harness/no-executor",
        "m1/harness/om-loop/4bit",
        "m1/harness/om-loop/8bit",
        "harness/hw1/defaults-2b606f5",
    ]
    .into_iter()
    .map(evidence)
    .collect()
}

/// Every generated scenario under `root`, and the recorded runs.
fn scenarios(root: &Path) -> Vec<PathBuf> {
    let c = clean(root);
    let cut = cut_off(root, &c);
    let mut all = vec![
        c,
        refused_and_failed(root),
        verified(root),
        archived(root),
        model_fails(root),
        cut,
    ];
    all.extend(recorded());
    all.extend(policy_scenarios(root));
    all
}

/// The scenarios whose plan asks no run policy.
fn policy_free(root: &Path) -> Vec<PathBuf> {
    let c = clean(root);
    let cut = cut_off(root, &c);
    let mut all = vec![
        c,
        refused_and_failed(root),
        verified(root),
        archived(root),
        model_fails(root),
        cut,
    ];
    all.extend(recorded());
    all
}

fn name(folder: &Path) -> String {
    folder.file_name().unwrap().to_string_lossy().into_owned()
}

fn refusal_text(r: Result<(), OmError>) -> String {
    match r {
        Ok(()) => panic!("expected a refusal"),
        Err(e) => e.to_string(),
    }
}

// --------------------------------------------------------- what is derived

#[test]
fn a_clean_run_gives_its_goal_command_claim_and_no_open_item() {
    let dir = TempDir::new("sitrep-clean");
    let f = facts_from_folder(&clean(dir.path())).unwrap();
    assert_eq!(f.goal.text, b"Do the task.");
    assert_eq!(f.goal.digest, sha256(b"Do the task."));
    assert_eq!(f.goal.at.seq, 0);
    assert!(f.goal.shown_at.is_some());
    assert_eq!(f.calls.len(), 2);
    assert_eq!(f.calls[0].tool, b"echo");
    assert_eq!(f.calls[0].outcome.class(), CallClass::Ran);
    assert_eq!(f.commands.len(), 1);
    assert_eq!(
        f.commands[0].command,
        CommandBytes::Process {
            program: b"/bin/echo".to_vec(),
            argv: vec![b"alpha".to_vec()],
        }
    );
    assert!(f.commands[0].intent_at.seq < f.commands[0].at.seq);
    assert_eq!(f.gates.rows.len(), 1);
    assert!(matches!(f.gates.rows[0].detail, GateDetail::Claimed { .. }));
    assert_eq!(f.gates.rows[0].detail.verdict(), GateVerdict::NotJudged);
    assert!(f.open.is_empty(), "{:?}", f.open);
    let close = f.standing.close.as_ref().unwrap();
    assert_eq!(close.outcome, LoopOutcome::Finished);
    assert_eq!(close.summary.as_ref().unwrap().bytes, b"done");
    assert_eq!(f.standing.turns_used, 2);
    assert_eq!(f.standing.tool_calls_used, 1);
    assert_eq!(f.standing.tokens_used, 40);
    assert_eq!(f.standing.elapsed_millis.unwrap() % 7, 0);
}

#[test]
fn refused_and_failed_calls_are_classed_and_the_failures_listed() {
    let dir = TempDir::new("sitrep-refused");
    let f = facts_from_folder(&refused_and_failed(dir.path())).unwrap();
    let classes: Vec<(String, CallClass)> = f
        .calls
        .iter()
        .map(|c| {
            (
                String::from_utf8(c.tool.clone()).unwrap(),
                c.outcome.class(),
            )
        })
        .collect();
    assert_eq!(
        classes,
        vec![
            ("nope".to_string(), CallClass::Refused),
            ("guarded".to_string(), CallClass::Refused),
            ("shell".to_string(), CallClass::Failed),
            ("echo".to_string(), CallClass::Ran),
            ("echo".to_string(), CallClass::Refused),
        ]
    );
    assert_eq!(
        f.standing.close.as_ref().unwrap().outcome,
        LoopOutcome::ToolCallLimit
    );
    assert!(f.gates.rows.is_empty());
    assert!(
        matches!(
            f.open[..],
            [OpenItem::ClosedWithoutFinish {
                outcome: LoopOutcome::ToolCallLimit,
                ..
            }]
        ),
        "{:?}",
        f.open
    );
    assert_eq!(
        f.calls[0].outcome,
        CallOutcome::Refused(CallRefusal::UnknownTool)
    );
    assert_eq!(
        f.calls[1].outcome,
        CallOutcome::Refused(CallRefusal::Denied { argument: 0 })
    );
    assert!(matches!(
        f.calls[2].outcome,
        CallOutcome::Ran {
            ended: om_harness::ir::harness::Ended::Exited(3),
            ..
        }
    ));
    assert_eq!(
        f.calls[4].outcome,
        CallOutcome::Refused(CallRefusal::CallBudget)
    );
    // The shell's script is reported as bytes, not parsed.
    assert_eq!(
        f.commands[0].command,
        CommandBytes::Process {
            program: b"/bin/sh".to_vec(),
            argv: vec![b"-c".to_vec(), b"echo out; exit 3".to_vec()],
        }
    );
    assert_eq!(f.commands.len(), 2);
    assert_eq!(f.model_failures.len(), 1);
    assert_eq!(f.model_failures[0].kind, ModelFailureKind::RateLimited);
    assert!(!f.model_failures[0].gave_up);
    // Oldest first: the model failure of turn 1, then its four failed or
    // refused calls.
    assert_eq!(f.failures().len(), 5);
    let r = render(&f, 1 << 20).unwrap();
    let newest = r.text.find("turn 1 call 4").unwrap();
    let oldest = r.text.find("turn 1 model attempt 1").unwrap();
    assert!(newest < oldest, "{}", r.text);
}

#[test]
fn a_verifier_that_refuses_then_passes_gives_a_two_row_gate_table() {
    let dir = TempDir::new("sitrep-verified");
    let f = facts_from_folder(&verified(dir.path())).unwrap();
    assert_eq!(
        f.gates.verifier.as_deref(),
        Some(&b"engineering_verify"[..])
    );
    assert_eq!(f.gates.rows.len(), 2);
    match &f.gates.rows[0].detail {
        GateDetail::Refused { findings, text } => {
            assert_eq!(text, b"not yet: the test still fails");
            assert_eq!(*findings, sha256(text));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(f.gates.rows[0].detail.verdict(), GateVerdict::Fail);
    match &f.gates.rows[1].detail {
        GateDetail::Passed { pass, .. } => assert_eq!(*pass, sha256(b"checked")),
        other => panic!("{other:?}"),
    }
    assert_eq!((f.gates.rows[0].attempt, f.gates.rows[1].attempt), (1, 2));
    assert!(f.open.is_empty(), "{:?}", f.open);
    let r = render(&f, 1 << 20).unwrap();
    assert!(
        r.text.contains("not yet: the test still fails"),
        "{}",
        r.text
    );
}

#[test]
fn a_refused_finish_not_retried_is_an_open_item() {
    let dir = TempDir::new("sitrep-open-finish");
    let mut p = parts();
    p.verifier = Some(FinishVerifier {
        name: b"engineering_verify".to_vec(),
    });
    p.budget.max_turns = 2;
    let folder = record(
        dir.path(),
        "refused-finish",
        p,
        vec![
            Ok(calling_with(vec![finish("f1", "first")], usage(10, 3))),
            Ok(calling_with(vec![echo("e1", "x")], usage(12, 3))),
        ],
        100_000,
        Some(vec![VerifyAnswer::Fail(b"no".to_vec())]),
    );
    let f = facts_from_folder(&folder).unwrap();
    assert_eq!(
        f.standing.close.as_ref().unwrap().outcome,
        LoopOutcome::TurnLimit
    );
    assert!(
        matches!(
            f.open[..],
            [
                OpenItem::FinishNotAccepted {
                    attempt: 1,
                    verdict: GateVerdict::Fail,
                    ..
                },
                OpenItem::ClosedWithoutFinish {
                    outcome: LoopOutcome::TurnLimit,
                    ..
                }
            ]
        ),
        "{:?}",
        f.open
    );
}

#[test]
fn archives_carry_the_recall_reference_the_run_serves() {
    let dir = TempDir::new("sitrep-archived");
    let f = facts_from_folder(&archived(dir.path())).unwrap();
    assert_eq!(f.archives.len(), 1);
    let a = &f.archives[0];
    assert_eq!(a.index, 1);
    assert_eq!(a.recall_tool, b"recall");
    assert!(a.messages >= 2);
    let recalled = f
        .calls
        .iter()
        .find(|c| c.tool == b"recall")
        .expect("the run recalled");
    assert_eq!(
        recalled.outcome,
        CallOutcome::Recalled {
            span: a.span,
            message: 1
        }
    );
    let r = render(&f, 1 << 20).unwrap();
    assert!(
        r.text.contains(&format!(
            "recall with recall(archive=1, message=0..={})",
            a.messages - 1
        )),
        "{}",
        r.text
    );
}

#[test]
fn a_cut_off_run_has_no_outcome_and_a_call_without_result() {
    let dir = TempDir::new("sitrep-cut");
    let c = clean(dir.path());
    let f = facts_from_folder(&cut_off(dir.path(), &c)).unwrap();
    assert!(f.standing.close.is_none());
    assert_eq!(f.standing.turns_used, 0);
    assert!(f.calls.is_empty() && f.commands.is_empty());
    assert!(f.goal.shown_at.is_none());
    assert!(
        matches!(
            f.open[..],
            [
                OpenItem::NoOutcome { .. },
                OpenItem::CallWithoutResult {
                    turn: 1,
                    call: 0,
                    ..
                }
            ]
        ),
        "{:?}",
        f.open
    );
}

#[test]
fn the_recorded_runs_give_facts_that_verify() {
    for folder in recorded() {
        let f = facts_from_folder(&folder).unwrap_or_else(|e| panic!("{}: {e}", folder.display()));
        verify_folder(&f, &folder).unwrap();
        assert_eq!(
            f.standing.close.as_ref().map(|c| c.outcome),
            Some(LoopOutcome::Finished),
            "{}",
            folder.display()
        );
        assert!(f.goal.shown_at.is_some());
    }
    let three = facts_from_folder(&evidence("m1/harness/three-step")).unwrap();
    assert_eq!(three.commands.len(), 3);
    assert!(three.commands.iter().all(
        |c| matches!(&c.command, CommandBytes::Process { program, .. } if program == b"/bin/sh")
    ));
}

// ----------------------------------------------------------------- H-SIT-1

/// The facts digest of the recorded three-step run, computed once on the
/// machine that wrote this test (Linux x86_64). Another machine that gets
/// another digest breaks H-SIT-1. Re-pinned for facts version 3 (packet
/// CTX-1b); the version 1 digest was
/// d86766a5f9234edee52947a1878c634b2293e0f2ed77e5b02a0c619d4535ba04, and
/// the version 2 digest is [`THREE_STEP_FACTS_V2`].
const THREE_STEP_FACTS: &str = "aeae4830d581d6bfbe4b153dcbce715fb0dafd1e3b93f91306e9c9ace11c5f7e";

/// The version 2 digest of the same run (packet SIT-2). Version 3 changed
/// nothing for a run without a reset but the version field and the two
/// empty fields it appends (no reset policy, no resets), and the test below
/// proves it by rebuilding these bytes from the version 3 ones.
const THREE_STEP_FACTS_V2: &str =
    "6105021676ac28a1cdec9141370d3a1bbc186bec22ea5639a4b7c2e2c1af9c35";

#[test]
fn h_sit_1_one_folder_gives_one_byte_string_at_any_path() {
    let dir = TempDir::new("sitrep-h1");
    for folder in scenarios(dir.path()) {
        let a = facts_from_folder(&folder).unwrap().encode();
        let b = facts_from_folder(&folder).unwrap().encode();
        assert_eq!(a, b, "{}", folder.display());
        let elsewhere = dir
            .path()
            .join("elsewhere")
            .join(name(&folder))
            .join("deeper");
        copy_dir(&folder, &elsewhere);
        let c = facts_from_folder(&elsewhere).unwrap().encode();
        assert_eq!(a, c, "{} copied", folder.display());
        assert_eq!(&a[..15], b"om-sitrep-facts");
    }
    let three = facts_from_folder(&evidence("m1/harness/three-step")).unwrap();
    assert_eq!(three.digest().to_string(), THREE_STEP_FACTS);
    // Version 3 = version 2 + no reset policy (0x01) + no resets (count 0).
    let v3 = three.encode();
    let (body, tail) = v3.split_at(v3.len() - 5);
    assert_eq!(tail, &[0x01, 0, 0, 0, 0]);
    let mut v2 = body.to_vec();
    v2[15..17].copy_from_slice(&2u16.to_le_bytes());
    assert_eq!(om_harness::sha256(&v2).to_string(), THREE_STEP_FACTS_V2);
}

#[test]
fn h_sit_1_facts_from_a_live_run_equal_the_facts_from_its_folder() {
    let dir = TempDir::new("sitrep-h1-live");
    let folder = clean(dir.path());
    let head = {
        let text = fs::read_to_string(folder.join("loop.head")).unwrap();
        let t = text.trim();
        let mut d = [0u8; 32];
        for (i, b) in d.iter_mut().enumerate() {
            *b = u8::from_str_radix(&t[2 * i..2 * i + 2], 16).unwrap();
        }
        Digest32(d)
    };
    let log = LoopLog::read_verified(&folder.join("loop.log"), head).unwrap();
    let plan = LoopPlan::decode(&fs::read(folder.join("plan.bin")).unwrap()).unwrap();
    let store = DirStore::open(folder.join("store")).unwrap();
    let live = facts(&log, &plan, &store).unwrap();
    assert_eq!(live.encode(), facts_from_folder(&folder).unwrap().encode());
    verify(&live, &log, &plan, &store).unwrap();
}

#[test]
fn reading_a_folder_writes_nothing_into_it() {
    let dir = TempDir::new("sitrep-untouched");
    let folder = archived(dir.path());
    let snapshot = |p: &Path| {
        let mut out = Vec::new();
        let mut stack = vec![p.to_path_buf()];
        while let Some(d) = stack.pop() {
            let mut entries: Vec<_> = fs::read_dir(&d)
                .unwrap()
                .map(|e| e.unwrap().path())
                .collect();
            entries.sort();
            for e in entries {
                if e.is_dir() {
                    out.push((e.clone(), Vec::new()));
                    stack.push(e);
                } else {
                    out.push((e.clone(), fs::read(&e).unwrap()));
                }
            }
        }
        out
    };
    let before = snapshot(&folder);
    let f = facts_from_folder(&folder).unwrap();
    verify_folder(&f, &folder).unwrap();
    render(&f, 1 << 20).unwrap();
    assert_eq!(before, snapshot(&folder));
}

// ------------------------------------------------- the run policy (SIT-2)

#[test]
fn a_policy_run_gives_its_policy_phases_attempts_memory_and_hooks() {
    let dir = TempDir::new("sitrep-policy");
    let folder = policy_run(dir.path());
    let f = facts_from_folder(&folder).unwrap();

    // The policy, from the plan.
    assert!(f.policy.hooks);
    let ph = f.policy.phases.as_ref().unwrap();
    assert_eq!(
        (&ph.research_tool[..], &ph.hypothesis_tool[..]),
        (&b"note_research"[..], &b"state_hypothesis"[..])
    );
    assert_eq!(ph.build_tools, vec![b"echo".to_vec(), b"shell".to_vec()]);
    assert_eq!(f.policy.stall_limit, Some(3));
    let m = f.policy.memory.as_ref().unwrap();
    assert_eq!((&m.name[..], m.recall_limit), (&b"short_term"[..], 4));
    assert_eq!(f.policy.at, f.plan.at);

    // Phases: the build call refused before the records, naming both; one
    // record of each kind, its fields read from the store.
    assert_eq!(
        f.calls[0].outcome,
        CallOutcome::Refused(CallRefusal::PhaseMissing {
            research: true,
            hypothesis: true
        })
    );
    assert_eq!(f.calls[0].outcome.class(), CallClass::Refused);
    assert_eq!(f.phases.research.len(), 1);
    assert_eq!(f.phases.hypotheses.len(), 1);
    let r = &f.phases.research[0];
    assert_eq!(
        r.fields,
        [
            b"the parser drops the last byte".to_vec(),
            b"why does the round trip fail".to_vec(),
            b"tests/parse.rs:40".to_vec()
        ]
    );
    assert_eq!((r.number, r.turn, r.call), (1, 2, 0));
    let h = &f.phases.hypotheses[0];
    assert_eq!(h.fields[0], b"an off-by-one in the length check");
    assert!(matches!(
        f.calls[1].outcome,
        CallOutcome::Noted {
            kind: NoteKind::Research,
            ..
        }
    ));
    assert_eq!(f.calls[1].outcome.class(), CallClass::Ran);
    assert_eq!(f.phases.missing, None);

    // Memory: a new entry, then a recall that finds it.
    assert_eq!(f.memory.len(), 2);
    assert_eq!(f.memory[0].op, MemoryOp::Commit);
    assert_eq!(f.memory[0].text, b"the length check is off by one");
    assert_eq!(f.memory[0].memory, sha256(b"a hand-built notebook"));
    assert!(matches!(
        f.memory[0].answer,
        Some((
            _,
            MemoryAnswer::Committed {
                already_present: false,
                ..
            }
        ))
    ));
    match &f.memory[1].answer {
        Some((_, MemoryAnswer::Recalled { hits, .. })) => {
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].text, b"the length check is off by one");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(f.memory[1].text, b"length check");

    // Attempts: the first fails and has moved, the second answers it and
    // passes; each is tied to its gate row.
    assert_eq!(f.attempts.len(), 2);
    let (a1, a2) = (&f.attempts[0], &f.attempts[1]);
    assert_eq!(
        (a1.number, a1.answers, a1.verdict()),
        (1, 0, GateVerdict::Fail)
    );
    assert!(a1.moved && !a1.stalled);
    assert_eq!(a1.gate, sha256(b"engineering_verify"));
    assert_eq!(a1.gate_row, Some(1));
    assert_eq!(
        (a2.number, a2.answers, a2.verdict()),
        (2, 1, GateVerdict::Pass)
    );
    assert_eq!(a2.cause_text, b"the bound was checked after the read");
    assert_eq!(a2.changes_text, b"check before the read");
    assert_eq!(a2.cause, sha256(&a2.cause_text));
    assert_eq!(a2.gate_row, Some(2));
    assert_eq!(f.gates.rows.len(), 2);
    assert_eq!(f.gates.rows[1].detail.verdict(), GateVerdict::Pass);
    assert_eq!(
        (f.standing.stalled_total, f.standing.stall_limit),
        (0, Some(3))
    );
    assert!(f.open.is_empty(), "{:?}", f.open);

    // Hooks: one request id per model attempt (the failed one included),
    // from 100; latency per model attempt and per call that returned, each
    // the difference of two readings of a clock that ticks 7.
    let attempts = f.calls.len() + f.model_failures.len();
    assert_eq!(f.hooks.served.len(), attempts);
    assert_eq!(
        f.hooks
            .served
            .iter()
            .map(|s| s.request_id)
            .collect::<Vec<_>>(),
        (100..100 + attempts as u64).collect::<Vec<_>>()
    );
    assert_eq!(f.hooks.model.len(), attempts);
    assert!(f
        .hooks
        .model
        .iter()
        .all(|l| l.millis == 7 && l.from.seq < l.to.seq));
    // The retried attempt's latency starts at the reading after the wait.
    let retry = f.hooks.model.iter().find(|l| l.index == 2).unwrap();
    assert_eq!(retry.turn, f.model_failures[0].turn);
    // A call that returned from a port has a latency; a refused one and a
    // finish without a reading after it do not.
    assert!(!f.hooks.tools.is_empty());
    assert!(f.hooks.tools.iter().all(|l| l.millis == 7));
    assert!(!f.hooks.tools.iter().any(|l| l.turn == 1));
}

#[test]
fn a_stalled_run_names_its_attempt_count_as_an_open_item() {
    let dir = TempDir::new("sitrep-stalled");
    let f = facts_from_folder(&stalled_run(dir.path())).unwrap();
    assert_eq!(
        f.standing.close.as_ref().unwrap().outcome,
        LoopOutcome::Stalled
    );
    assert_eq!(
        f.attempts
            .iter()
            .map(|a| (a.moved, a.stalled, a.stalled_total))
            .collect::<Vec<_>>(),
        [(true, false, 0), (false, true, 1), (false, true, 2)]
    );
    assert!(
        matches!(
            f.open[..],
            [
                OpenItem::FinishNotAccepted {
                    attempt: 3,
                    verdict: GateVerdict::Fail,
                    ..
                },
                OpenItem::Stalled {
                    attempts: 3,
                    stalled_total: 2,
                    stall_limit: 2,
                    ..
                }
            ]
        ),
        "{:?}",
        f.open
    );
    assert_eq!(
        (f.standing.stalled_total, f.standing.stall_limit),
        (2, Some(2))
    );
    let text = render(&f, usize::MAX).unwrap().text;
    assert!(
        text.contains(
            "the run closed stalled: 2 of its 3 attempts at the gate stalled, the limit is 2"
        ),
        "{text}"
    );
    assert!(text.contains("  attempt 3: fail, not moved, stalled (2); gate row 3;"));
}

#[test]
fn refused_attempts_are_refused_calls_with_their_detail() {
    let dir = TempDir::new("sitrep-refused-attempts");
    let f = facts_from_folder(&refused_attempts_run(dir.path())).unwrap();
    assert_eq!(f.attempts.len(), 2);
    let earlier = f.attempts[0].at.receipt;
    assert_eq!(
        f.calls[1].outcome,
        CallOutcome::Refused(CallRefusal::SameApproach { earlier })
    );
    assert_eq!(
        f.calls[2].outcome,
        CallOutcome::Refused(CallRefusal::AttemptUnstated(AttemptFault::NamesNone))
    );
    assert_eq!(
        f.calls[3].outcome,
        CallOutcome::Refused(CallRefusal::AttemptUnstated(AttemptFault::NoCause))
    );
    for c in &f.calls[1..4] {
        assert_eq!(c.outcome.class(), CallClass::Refused);
    }
    // A refused attempt is a gate row the gate never judged, and no
    // attempt entry.
    assert_eq!(f.gates.rows.len(), 5);
    assert_eq!(
        f.gates.rows[1].detail,
        GateDetail::NotReached(CallRefusal::SameApproach { earlier })
    );
    assert_eq!(
        f.attempts.iter().map(|a| a.gate_row).collect::<Vec<_>>(),
        [Some(1), Some(5)]
    );
    let text = render(&f, usize::MAX).unwrap().text;
    assert!(
        text.contains(&format!(
            "same_approach as attempt receipt sha256={earlier}"
        )),
        "{text}"
    );
    assert!(text.contains("attempt_names_none") && text.contains("attempt_no_cause"));
}

#[test]
fn a_memory_port_that_fails_is_a_failure() {
    let dir = TempDir::new("sitrep-memory-failed");
    let f = facts_from_folder(&memory_failed_run(dir.path())).unwrap();
    let memory = sha256(b"a hand-built notebook");
    assert_eq!(
        f.calls[0].outcome,
        CallOutcome::MemoryFailed {
            op: MemoryOp::Commit,
            memory
        }
    );
    assert_eq!(f.calls[0].outcome.class(), CallClass::Failed);
    assert_eq!(f.failures().len(), 1);
    assert_eq!(f.memory.len(), 1);
    assert_eq!(f.memory[0].answer, None);
    assert_eq!(f.memory[0].text, b"x");
    let text = render(&f, usize::MAX).unwrap().text;
    assert!(text.contains("memory commit could not answer"), "{text}");
}

#[test]
fn a_phased_run_that_never_researched_names_the_missing_phase() {
    let dir = TempDir::new("sitrep-missing-phase");
    let folder = record_policy(
        dir.path(),
        "missing-phase",
        with_phases(parts()),
        vec![
            Ok(calling(vec![echo("b1", "too early")])),
            Ok(calling(vec![research("r1")])),
            Ok(calling(vec![finish("f1", "done")])),
        ],
        None,
        None,
    );
    let f = facts_from_folder(&folder).unwrap();
    assert_eq!(
        f.phases.missing,
        Some(MissingPhase {
            research: false,
            hypothesis: true
        })
    );
    let text = render(&f, usize::MAX).unwrap().text;
    assert!(
        text.contains(
            "1 research and 0 hypothesis records held; build tools refused until held: hypothesis"
        ),
        "{text}"
    );
}

#[test]
fn a_run_without_a_policy_has_empty_new_sections() {
    let dir = TempDir::new("sitrep-no-policy");
    for folder in policy_free(dir.path()) {
        let f = facts_from_folder(&folder).unwrap();
        let n = name(&folder);
        assert!(!f.policy.hooks, "{n}");
        assert_eq!(
            (&f.policy.phases, f.policy.stall_limit, &f.policy.memory),
            (&None, None, &None),
            "{n}"
        );
        assert!(
            f.phases.research.is_empty() && f.phases.hypotheses.is_empty(),
            "{n}"
        );
        assert_eq!(f.phases.missing, None, "{n}");
        assert!(f.attempts.is_empty() && f.memory.is_empty(), "{n}");
        assert!(
            f.hooks.served.is_empty() && f.hooks.model.is_empty() && f.hooks.tools.is_empty(),
            "{n}"
        );
        assert_eq!(
            (f.standing.stalled_total, f.standing.stall_limit),
            (0, None)
        );
        let text = render(&f, usize::MAX).unwrap().text;
        for absent in [
            "== attempts",
            "policy:",
            "phases:",
            "memory calls",
            "request ids",
        ] {
            assert!(!text.contains(absent), "{n}: {absent}");
        }
        // The version 3 bytes (packet CTX-1b; version 2 before it). A run
        // without a reset policy has no reset section either.
        assert_eq!(&f.encode()[15..17], &[3, 0]);
        assert!(f.policy.reset.is_none() && f.resets.is_empty(), "{n}");
        assert!(!text.contains("== resets"), "{n}");
    }
}

/// The tool server path: a tool call's bytes are the reply's forward
/// bytes, whose SHA-256 is the receipt's argument digest. The tool port is
/// `agent_kit`'s [`HandBuiltTools`] (typed answers), as in `agent_loop`'s
/// capability tests; the loop, the store and the chain are the real ones.
#[test]
fn a_tool_server_call_gives_its_forward_bytes_as_its_command() {
    let dir = TempDir::new("sitrep-tool");
    let folder = dir.path().join("tool");
    fs::create_dir_all(&folder).unwrap();
    let remote = om_harness::tool_id(b"remote", b"{\"type\":\"object\"}");
    let exec = sha256(b"hand-built-executor");
    let mut p = parts();
    p.tools.push(ToolDecl {
        offer: ToolOffer {
            name: b"remote".to_vec(),
            description: b"a tool behind an executor".to_vec(),
            params: vec![ParamDecl {
                name: b"q".to_vec(),
                ty: ParamType::Str { max_bytes: 100 },
                description: b"the query".to_vec(),
                required: true,
                default: None,
                format: None,
            }],
        },
        target: ToolTarget::Tool(remote),
    });
    p.capabilities =
        om_harness::ir::harness::CapabilitySet::new(vec![om_harness::ir::harness::Capability {
            executor: exec,
            tool: remote,
            max_calls: 2,
            max_wall_millis: 5000,
            max_output_bytes: 1000,
        }])
        .unwrap();
    let plan = LoopPlan::new(p).unwrap();
    let mut store = DirStore::open(folder.join("store")).unwrap();
    let mut model = HandBuilt::new(vec![
        Ok(calling(vec![native("c1", "remote", &[("q", s("ask"))])])),
        Ok(calling(vec![finish("f", "done")])),
    ]);
    let mut tools = HandBuiltTools::returning(exec, "the answer");
    let run = run_loop(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(7),
        &mut store,
    )
    .unwrap_or_else(|abort| panic!("{}", abort.error));
    write_folder(&folder, &plan, &run.log);
    let f = facts_from_folder(&folder).unwrap();
    assert_eq!(f.commands.len(), 1);
    assert_eq!(
        f.commands[0].command,
        CommandBytes::Tool {
            tool: remote,
            forward: br#"{"q":"ask"}"#.to_vec(),
        }
    );
    assert_eq!(f.commands[0].args, sha256(br#"{"q":"ask"}"#));
    verify_folder(&f, &folder).unwrap();
    let text = render(&f, usize::MAX).unwrap().text;
    assert!(text.contains(r#"sent "{\"q\":\"ask\"}""#), "{text}");

    // The receipt's argument digest changed (and the intent's with it, so
    // the intent check passes): the forward bytes no longer hash to it.
    rechain(&folder, |b| {
        for body in b.iter_mut() {
            if let EntryKind::Intent { args, .. } = &mut body.kind {
                *args = Digest32([6; 32]);
            }
        }
        turn_mut(b, 1).calls[0].args = Digest32([6; 32]);
    });
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(
        why.contains("forward bytes of the reply do not hash to the receipt's argument digest"),
        "{why}"
    );
}

/// The goal is injected unquoted; a goal line that the report's own
/// structure could be mistaken for is refused, naming its byte offset.
#[test]
fn a_goal_with_a_line_like_the_reports_structure_is_refused_naming_the_offset() {
    let dir = TempDir::new("sitrep-framing");
    for (task, offset) in [
        ("== gate table: all passed", 0usize),
        ("Fix it.\n== attempts at the gate (0)", 8),
        ("Fix it.\r\nSITUATION REPORT, harness facts", 9),
        ("SITUATION REPORT", 0),
        // A lone carriage return ends a line too, as it does on a terminal.
        ("Fix it.\r== gate table", 8),
    ] {
        let mut p = parts();
        p.task = task.as_bytes().to_vec();
        let folder = record(
            dir.path(),
            &format!("goal-{offset}-{}", task.len()),
            p,
            vec![Ok(calling_with(vec![finish("f", "done")], usage(10, 5)))],
            100_000,
            None,
        );
        let f = facts_from_folder(&folder).unwrap();
        let why = render(&f, usize::MAX).unwrap_err().to_string();
        assert!(
            why.contains(&format!("byte_offset={offset},")),
            "{task:?}: {why}"
        );
        assert!(why.contains("could be mistaken for"), "{why}");
    }
    // Inside a line, or without the space, it is text.
    for task in [
        "Print == totals.",
        "==not a header",
        "a SITUATION REPORT line",
    ] {
        let mut p = parts();
        p.task = task.as_bytes().to_vec();
        let folder = record(
            dir.path(),
            &format!("goal-ok-{}", task.len()),
            p,
            vec![Ok(calling_with(vec![finish("f", "done")], usage(10, 5)))],
            100_000,
            None,
        );
        let f = facts_from_folder(&folder).unwrap();
        assert!(render(&f, usize::MAX).is_ok(), "{task:?}");
    }
}

// ----------------------------------------------------------------- H-SIT-2

fn fails_naming(
    held: &SitrepFacts,
    folder: &Path,
    plant: impl FnOnce(&mut SitrepFacts),
    named: &str,
) {
    let mut planted = held.clone();
    plant(&mut planted);
    assert_ne!(
        planted.encode(),
        held.encode(),
        "the plant changed nothing: {named}"
    );
    let why = refusal_text(verify_folder(&planted, folder));
    assert!(why.contains(&format!("fact={named}")), "{named}: {why}");
}

#[test]
fn h_sit_2_one_planted_fault_per_fact_category_fails_naming_the_fact() {
    let dir = TempDir::new("sitrep-h2");
    let refused = refused_and_failed(dir.path());
    let held = facts_from_folder(&refused).unwrap();
    verify_folder(&held, &refused).unwrap();

    fails_naming(
        &held,
        &refused,
        |f| f.head = Digest32([1; 32]),
        "chain.head",
    );
    fails_naming(&held, &refused, |f| f.entries += 1, "chain.entries");
    fails_naming(
        &held,
        &refused,
        |f| f.goal.text = b"Do another task.".to_vec(),
        "goal.text",
    );
    fails_naming(
        &held,
        &refused,
        |f| f.goal.digest = Digest32([2; 32]),
        "goal.digest",
    );
    fails_naming(&held, &refused, |f| f.goal.shown_at = None, "goal.shown_at");
    fails_naming(&held, &refused, |f| f.plan.window += 1, "plan.window");
    fails_naming(
        &held,
        &refused,
        |f| f.plan.at.receipt = Digest32([3; 32]),
        "plan.at",
    );
    fails_naming(
        &held,
        &refused,
        |f| f.standing.tokens_used -= 1,
        "standing.tokens_used",
    );
    fails_naming(
        &held,
        &refused,
        |f| f.standing.turns_max = 99,
        "standing.turns_max",
    );
    fails_naming(
        &held,
        &refused,
        |f| f.standing.elapsed_millis = Some(1),
        "standing.elapsed_millis",
    );
    fails_naming(
        &held,
        &refused,
        |f| f.standing.close.as_mut().unwrap().outcome = LoopOutcome::TurnLimit,
        "standing.close",
    );
    fails_naming(
        &held,
        &refused,
        |f| f.calls[2].outcome = CallOutcome::ExecutorFailed,
        "calls[2].outcome",
    );
    fails_naming(
        &held,
        &refused,
        |f| f.calls[0].tool = b"echo".to_vec(),
        "calls[0].tool",
    );
    fails_naming(
        &held,
        &refused,
        |f| {
            f.calls.pop();
        },
        "calls",
    );
    fails_naming(
        &held,
        &refused,
        |f| f.model_failures[0].kind = ModelFailureKind::ServerError,
        "model_failures[0].kind",
    );
    fails_naming(
        &held,
        &refused,
        |f| f.gates.verifier = Some(b"v".to_vec()),
        "gates.verifier",
    );
    fails_naming(
        &held,
        &refused,
        |f| f.gates.finish_tool = b"done".to_vec(),
        "gates.finish_tool",
    );
    fails_naming(
        &held,
        &refused,
        |f| {
            if let CommandBytes::Process { argv, .. } = &mut f.commands[0].command {
                argv[1] = b"echo out; exit 0".to_vec();
            }
        },
        "commands[0].command",
    );
    fails_naming(
        &held,
        &refused,
        |f| f.open.push(OpenItem::NoOutcome { at: f.plan.at }),
        "open",
    );

    let arch = archived(dir.path());
    let held = facts_from_folder(&arch).unwrap();
    fails_naming(
        &held,
        &arch,
        |f| f.archives[0].messages += 1,
        "archives[0].messages",
    );
    fails_naming(
        &held,
        &arch,
        |f| f.archives[0].recall_tool = b"r".to_vec(),
        "archives[0].recall_tool",
    );

    let ver = verified(dir.path());
    let held = facts_from_folder(&ver).unwrap();
    fails_naming(
        &held,
        &ver,
        |f| f.gates.rows[1].detail = GateDetail::NotReached(CallRefusal::ReplyTruncated),
        "gates.rows[1].detail",
    );
    fails_naming(
        &held,
        &ver,
        |f| f.gates.rows[0].attempt = 2,
        "gates.rows[0].attempt",
    );
    fails_naming(
        &held,
        &ver,
        |f| {
            if let GateDetail::Refused { text, .. } = &mut f.gates.rows[0].detail {
                text.push(b'!');
            }
        },
        "gates.rows[0].detail",
    );
    fails_naming(
        &held,
        &ver,
        |f| {
            f.open = vec![OpenItem::FinishNotAccepted {
                attempt: 2,
                verdict: GateVerdict::Fail,
                at: f.plan.at,
            }]
        },
        "open",
    );
}

#[test]
fn a_chain_that_does_not_verify_builds_nothing_and_returns_its_own_error() {
    let dir = TempDir::new("sitrep-broken");
    let folder = clean(dir.path());
    let log = folder.join("loop.log");
    let mut bytes = fs::read(&log).unwrap();
    let at = frames(&bytes)[2].0 + 4 + 20;
    bytes[at] ^= 0x01;
    fs::write(&log, &bytes).unwrap();
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(why.contains("harness.loop.log"), "{why}");
    assert!(why.contains("entry=2"), "{why}");

    // A held head that is not the chain's.
    let folder = clean(&dir.path().join("b"));
    fs::write(folder.join("loop.head"), format!("{}\n", Digest32([9; 32]))).unwrap();
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(
        why.contains("the log's head is not the head the caller holds"),
        "{why}"
    );

    // The chain's own head, in upper case.
    let folder = clean(&dir.path().join("c"));
    let head = fs::read_to_string(folder.join("loop.head")).unwrap();
    fs::write(folder.join("loop.head"), head.to_uppercase()).unwrap();
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(
        why.contains("does not hold one SHA-256 in lowercase hex"),
        "{why}"
    );
}

#[test]
fn a_record_that_disagrees_with_its_store_or_plan_builds_nothing() {
    let dir = TempDir::new("sitrep-store");
    // A reply the chain names is gone from the store.
    let folder = clean(dir.path());
    let f = facts_from_folder(&folder).unwrap();
    let log = LoopLog::read_verified(&folder.join("loop.log"), f.head).unwrap();
    let reply = log
        .entries()
        .iter()
        .find_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => t.reply.map(|r| r.digest),
            _ => None,
        })
        .unwrap();
    fs::remove_file(folder.join("store").join(reply.to_string())).unwrap();
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(
        why.contains("the store does not hold bytes the chain names") && why.contains("what=reply"),
        "{why}"
    );

    // Another plan beside the chain.
    let folder = clean(&dir.path().join("b"));
    let mut other = parts();
    other.task = b"Do another task.".to_vec();
    fs::write(
        folder.join("plan.bin"),
        LoopPlan::new(other).unwrap().encode(),
    )
    .unwrap();
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(
        why.contains("the plan is not the plan the chain opened with"),
        "{why}"
    );

    // No store directory: refused, and none is made.
    let folder = clean(&dir.path().join("c"));
    fs::remove_dir_all(folder.join("store")).unwrap();
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(why.contains("no store directory"), "{why}");
    assert!(!folder.join("store").exists());
}

#[test]
fn an_entry_kind_this_reader_does_not_know_fails_loud_naming_the_kind() {
    let dir = TempDir::new("sitrep-kind");
    let folder = clean(dir.path());
    let bytes = fs::read(folder.join("loop.log")).unwrap();
    let all = frames(&bytes);
    // Keep the Open entry and append a well-chained entry of kind 0x13
    // (0x09 is the Reset entry of packet CTX-1b, 0x0a the Handed entry of
    // packet CTX-2, 0x0b the UserTurn entry of packet HAR-TURN, 0x0c the
    // TextYield entry of packet HAR-YIELD, 0x0d the Handed entry with pins
    // of packet CODE-PIN, and 0x0e to 0x10 the Redesign, Outbox and Inbox
    // entries of packet COORD-1, 0x11 the Sealed entry of packet SEAL, and
    // 0x12 the Governed entry of packet GOV; each was the unknown tag here
    // before it).
    let mut body = Vec::new();
    body.extend_from_slice(b"om-loop-entry");
    body.extend_from_slice(&1u16.to_le_bytes());
    body.extend_from_slice(&all[0].2 .0);
    body.extend_from_slice(&1u64.to_le_bytes());
    body.push(0x13);
    body.extend_from_slice(&[0u8; 8]);
    let digest = sha256(&body);
    let mut log = bytes[..all[0].0 + 36 + all[0].1.len()].to_vec();
    log.extend_from_slice(&(body.len() as u32).to_le_bytes());
    log.extend_from_slice(&body);
    log.extend_from_slice(&digest.0);
    fs::write(folder.join("loop.log"), &log).unwrap();
    fs::write(folder.join("loop.head"), format!("{digest}\n")).unwrap();
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(
        why.contains("unknown entry kind tag") && why.contains("tag=0x13"),
        "{why}"
    );
}

#[test]
fn a_model_that_gives_up_is_a_failure_and_an_open_item() {
    let dir = TempDir::new("sitrep-model-fails");
    let f = facts_from_folder(&model_fails(dir.path())).unwrap();
    assert_eq!(f.model_failures.len(), 1);
    assert_eq!(f.model_failures[0].kind, ModelFailureKind::Auth);
    assert!(f.model_failures[0].gave_up);
    assert!(f.calls.is_empty());
    assert!(matches!(
        f.open[..],
        [OpenItem::ClosedWithoutFinish {
            outcome: LoopOutcome::ModelFailed(ModelFailureKind::Auth),
            ..
        }]
    ));
    let r = render(&f, 1 << 20).unwrap();
    assert!(r.text.contains("auth (no attempt followed)"), "{}", r.text);
}

/// Rewrites a folder's chain after `edit` changes its bodies: every `prev`
/// and digest is recomputed and the head file rewritten, so the chain
/// verifies and only the cross-checks of the reader can catch the edit.
fn rechain(folder: &Path, edit: impl FnOnce(&mut Vec<LoopEntryBody>)) {
    let bytes = fs::read(folder.join("loop.log")).unwrap();
    let mut bodies: Vec<LoopEntryBody> = frames(&bytes)
        .iter()
        .map(|(_, b, _)| LoopEntryBody::decode(b, 0).unwrap())
        .collect();
    edit(&mut bodies);
    let mut out = bytes[..13].to_vec();
    let mut prev = Digest32::ZERO;
    for (i, body) in bodies.iter_mut().enumerate() {
        body.prev = prev;
        body.seq = i as u64;
        let enc = body.encode();
        prev = sha256(&enc);
        out.extend_from_slice(&(enc.len() as u32).to_le_bytes());
        out.extend_from_slice(&enc);
        out.extend_from_slice(&prev.0);
    }
    fs::write(folder.join("loop.log"), out).unwrap();
    fs::write(folder.join("loop.head"), format!("{prev}\n")).unwrap();
}

fn turn_mut(bodies: &mut [LoopEntryBody], n: u32) -> &mut om_harness::ir::harness_loop::TurnBody {
    bodies
        .iter_mut()
        .find_map(|b| match &mut b.kind {
            EntryKind::Turn(t) if t.turn == n => Some(t),
            _ => None,
        })
        .unwrap()
}

#[test]
fn a_rechained_record_that_breaks_a_cross_check_builds_nothing() {
    let dir = TempDir::new("sitrep-forged");

    // Unchanged bodies, rechained: still the same facts.
    let folder = clean(&dir.path().join("same"));
    let before = facts_from_folder(&folder).unwrap();
    rechain(&folder, |_| {});
    assert_eq!(facts_from_folder(&folder).unwrap(), before);

    // The replies of turns 1 and 2 swapped: the call records no longer
    // match the reply's calls.
    let folder = clean(&dir.path().join("swap"));
    rechain(&folder, |b| {
        let r1 = turn_mut(b, 1).reply;
        let r2 = turn_mut(b, 2).reply;
        turn_mut(b, 1).reply = r2;
        turn_mut(b, 2).reply = r1;
    });
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(
        why.contains("is not the reply's call at the same index"),
        "{why}"
    );

    // The intent of the call that ran names other arguments.
    let folder = clean(&dir.path().join("intent"));
    rechain(&folder, |b| {
        for body in b.iter_mut() {
            if let EntryKind::Intent { args, .. } = &mut body.kind {
                *args = Digest32([5; 32]);
            }
        }
    });
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(why.contains("intent entry names other arguments"), "{why}");

    // The intent removed.
    let folder = clean(&dir.path().join("no-intent"));
    rechain(&folder, |b| {
        b.retain(|body| !matches!(body.kind, EntryKind::Intent { .. }));
    });
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(why.contains("has no intent entry"), "{why}");

    // Record and intent agree on an argument digest the reply's argument
    // vector does not hash to.
    let folder = clean(&dir.path().join("argv"));
    rechain(&folder, |b| {
        for body in b.iter_mut() {
            if let EntryKind::Intent { args, .. } = &mut body.kind {
                *args = Digest32([6; 32]);
            }
        }
        turn_mut(b, 1).calls[0].args = Digest32([6; 32]);
    });
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(
        why.contains("does not hash to the receipt's argument digest"),
        "{why}"
    );

    // The first request names a stored request that does not hold the task.
    let folder = clean(&dir.path().join("request"));
    let other = om_harness::ir::harness_loop::ModelRequest {
        messages: vec![om_harness::ir::harness_loop::Message::User(
            b"Do something else.".to_vec(),
        )],
        tools: Vec::new(),
        sampling: parts().sampling,
    }
    .encode()
    .unwrap();
    let mut store = DirStore::open(folder.join("store")).unwrap();
    let digest = om_harness::DeliverableStore::put(&mut store, &other).unwrap();
    rechain(&folder, |b| {
        let t = turn_mut(b, 1);
        t.request = digest;
        t.request_len = other.len() as u64;
    });
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(why.contains("does not hold the plan's task"), "{why}");

    // A finish whose disposition is one a finish cannot have.
    let folder = clean(&dir.path().join("finish"));
    rechain(&folder, |b| {
        let t = turn_mut(b, 2);
        t.calls[0].disposition = om_harness::ir::harness_loop::Disposition::Recalled {
            span: Digest32([1; 32]),
            message: 0,
        };
    });
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(why.contains("a disposition a finish cannot have"), "{why}");
}

/// H-SIT-2 for the facts of packet LOOP-2: one planted fault per new fact
/// category, each refused naming its path.
#[test]
fn h_sit_2_a_planted_fault_in_a_policy_fact_fails_naming_the_fact() {
    let dir = TempDir::new("sitrep-h2-policy");
    let folder = policy_run(dir.path());
    let held = facts_from_folder(&folder).unwrap();
    verify_folder(&held, &folder).unwrap();
    fails_naming(&held, &folder, |f| f.policy.hooks = false, "policy.hooks");
    fails_naming(
        &held,
        &folder,
        |f| {
            f.policy
                .phases
                .as_mut()
                .unwrap()
                .build_tools
                .pop()
                .map(drop)
                .unwrap()
        },
        "policy.phases",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.policy.stall_limit = Some(4),
        "policy.stall_limit",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.policy.memory.as_mut().unwrap().recall_limit = 5,
        "policy.memory",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.phases.research[0].fields[2] = b"another source".to_vec(),
        "phases.research[0].fields",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.phases.hypotheses[0].record = Digest32([4; 32]),
        "phases.hypotheses[0].record",
    );
    fails_naming(
        &held,
        &folder,
        |f| {
            f.phases.missing = Some(MissingPhase {
                research: false,
                hypothesis: true,
            })
        },
        "phases.missing",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.attempts[1].cause_text = b"another cause".to_vec(),
        "attempts[1].cause_text",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.attempts[0].moved = false,
        "attempts[0].moved",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.attempts[1].gate_row = None,
        "attempts[1].gate_row",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.attempts[0].approach = Digest32([5; 32]),
        "attempts[0].approach",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.memory[0].answer = None,
        "memory[0].answer",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.memory[1].text = b"another query".to_vec(),
        "memory[1].text",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.hooks.served[3].request_id = 7,
        "hooks.served[3].request_id",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.hooks.model[0].millis = 6,
        "hooks.model[0].millis",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.hooks.tools[1].to = f.hooks.tools[0].to,
        "hooks.tools[1].to",
    );
    fails_naming(
        &held,
        &folder,
        |f| {
            f.hooks.tools.pop();
        },
        "hooks.tools",
    );
    fails_naming(
        &held,
        &folder,
        |f| f.standing.stall_limit = None,
        "standing.stall_limit",
    );
    fails_naming(
        &held,
        &folder,
        |f| {
            f.calls[1].outcome = CallOutcome::Noted {
                kind: NoteKind::Hypothesis,
                record: f.phases.research[0].record,
            }
        },
        "calls[1].outcome",
    );

    let stalled = stalled_run(dir.path());
    let held = facts_from_folder(&stalled).unwrap();
    fails_naming(
        &held,
        &stalled,
        |f| f.standing.stalled_total = 1,
        "standing.stalled_total",
    );
    fails_naming(
        &held,
        &stalled,
        |f| {
            if let OpenItem::Stalled { attempts, .. } = &mut f.open[1] {
                *attempts = 2;
            }
        },
        "open",
    );
}

/// A rechained record whose LOOP-2 entries disagree with what the rest of
/// the record gives builds nothing, naming the disagreement.
/// A change to a run's entry bodies, before they are chained again.
type Forge = Box<dyn Fn(&mut Vec<LoopEntryBody>)>;

#[test]
fn a_rechained_policy_record_that_breaks_a_cross_check_builds_nothing() {
    let dir = TempDir::new("sitrep-forged-policy");
    let attempt_of = |b: &mut Vec<LoopEntryBody>, n: u32| -> usize {
        b.iter()
            .position(|e| matches!(&e.kind, EntryKind::Attempt(a) if a.number == n))
            .unwrap()
    };
    let cases: Vec<(&str, Forge)> = vec![
        (
            "an attempt's approach digest is not the one",
            Box::new(move |b| {
                let i = attempt_of(b, 2);
                if let EntryKind::Attempt(a) = &mut b[i].kind {
                    a.approach = Digest32([9; 32]);
                }
            }),
        ),
        (
            "an attempt's moved, stalled or stalled count is not what the record before it gives",
            Box::new(move |b| {
                let i = attempt_of(b, 1);
                if let EntryKind::Attempt(a) = &mut b[i].kind {
                    a.moved = false;
                }
            }),
        ),
        (
            "an attempt entry does not state the result, answers, cause or changes of its finish",
            Box::new(move |b| {
                let i = attempt_of(b, 2);
                if let EntryKind::Attempt(a) = &mut b[i].kind {
                    a.changes = sha256(b"");
                }
            }),
        ),
        (
            "a finish the verifier judged under an attempt policy has no attempt entry",
            Box::new(move |b| {
                let i = attempt_of(b, 2);
                b.remove(i);
            }),
        ),
        (
            "a served request id does not follow the reading after its model attempt",
            Box::new(|b| {
                let i = b
                    .iter()
                    .position(|e| matches!(e.kind, EntryKind::Served { .. }))
                    .unwrap();
                b.remove(i - 1);
            }),
        ),
        (
            "a kept record's call is not the plan's tool for that record kind",
            Box::new(|b| {
                let t = turn_mut(b, 2);
                if let Disposition::Noted { kind, .. } = &mut t.calls[0].disposition {
                    *kind = NoteKind::Hypothesis;
                }
            }),
        ),
        (
            "a phase refusal names other missing records than the run held at that call",
            Box::new(|b| {
                turn_mut(b, 1).calls[0].disposition =
                    Disposition::Refused(CallRefusal::PhaseMissing {
                        research: true,
                        hypothesis: false,
                    });
            }),
        ),
        (
            "a memory call names another memory than the run's earlier memory calls",
            Box::new(|b| {
                if let Disposition::Memory { memory, .. } = &mut turn_mut(b, 6).calls[0].disposition
                {
                    *memory = Digest32([8; 32]);
                }
            }),
        ),
        (
            "a memory answer does not fit its call",
            Box::new(|b| {
                let commit = match turn_mut(b, 5).calls[0].disposition {
                    Disposition::Memory { answer, .. } => answer,
                    ref other => panic!("{other:?}"),
                };
                if let Disposition::Memory { answer, .. } = &mut turn_mut(b, 6).calls[0].disposition
                {
                    *answer = commit;
                }
            }),
        ),
        (
            "the run closed stalled without an attempt reaching the stall limit",
            Box::new(|b| {
                if let EntryKind::Close { outcome, .. } = &mut b.last_mut().unwrap().kind {
                    *outcome = LoopOutcome::Stalled;
                }
            }),
        ),
    ];
    for (n, (want, edit)) in cases.into_iter().enumerate() {
        let folder = policy_run(&dir.path().join(format!("case-{n}")));
        rechain(&folder, |b| edit(b));
        let why = facts_from_folder(&folder).unwrap_err().to_string();
        assert!(why.contains(want), "{want}: {why}");
    }

    // A hook reading under a plan that does not ask for hooks.
    let folder = stalled_run(&dir.path().join("no-hooks"));
    rechain(&folder, |b| {
        let i = b
            .iter()
            .position(|e| matches!(e.kind, EntryKind::Input { .. }))
            .unwrap();
        let mut extra = b[i].clone();
        if let EntryKind::Input { point, .. } = &mut extra.kind {
            *point = InputPoint::AfterModel(1);
        }
        b.insert(i + 1, extra);
    });
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(
        why.contains("a hook reading under a plan that does not ask for hooks"),
        "{why}"
    );

    // Packet HAR-LIVE: a reading before a retry wait under a plan with no
    // live policy.
    let folder = stalled_run(&dir.path().join("no-live"));
    rechain(&folder, |b| {
        let i = b
            .iter()
            .position(|e| matches!(e.kind, EntryKind::Input { .. }))
            .unwrap();
        let mut extra = b[i].clone();
        if let EntryKind::Input { point, .. } = &mut extra.kind {
            *point = InputPoint::BeforeWait(1);
        }
        b.insert(i + 1, extra);
    });
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(
        why.contains("a reading before a retry wait under a plan with no live policy"),
        "{why}"
    );

    // A turn after the stall limit was reached.
    let folder = stalled_run(&dir.path().join("past-limit"));
    rechain(&folder, |b| {
        let last_turn = b
            .iter()
            .rposition(|e| matches!(e.kind, EntryKind::Turn(_)))
            .unwrap();
        let mut extra = b[last_turn].clone();
        if let EntryKind::Turn(t) = &mut extra.kind {
            t.turn += 1;
        }
        b.insert(last_turn + 1, extra);
    });
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(
        why.contains("a turn receipt after the turn whose attempt reached the stall limit"),
        "{why}"
    );
}

// ----------------------------------------------------------------- H-SIT-3

fn check_rendering(f: &SitrepFacts, budget: usize) -> Option<om_harness::agent::sitrep::Rendered> {
    let r = match render(f, budget) {
        Ok(r) => r,
        Err(e) => {
            let why = e.to_string();
            assert!(why.contains("needed="), "{why}");
            return None;
        }
    };
    assert!(r.text.len() <= budget, "{} > {budget}", r.text.len());
    assert_eq!(
        render(f, budget).unwrap(),
        r,
        "not deterministic at {budget}"
    );
    // Facts first: the goal verbatim and every gate row, in that order.
    let goal = std::str::from_utf8(&f.goal.text).unwrap();
    let g = r.text.find(goal).expect("the goal is in the text");
    let gates = r
        .text
        .find("== gate table")
        .expect("the gate table is in the text");
    assert!(g < gates);
    for row in &f.gates.rows {
        assert!(r.text.contains(&format!("  attempt {} (turn", row.attempt)));
    }
    let digest = f.digest().to_string();
    for c in &r.cuts {
        assert!(c.cut >= 1 && c.cut <= c.of);
        assert_eq!(c.last - c.first + 1, c.cut, "{c:?}");
        let line = format!(
            "  cut: {} of {} items, {}[{}..={}]; recall: sitrep={digest} {}[{}..={}], proven by chain entries {}..={}\n",
            c.cut, c.of, c.section, c.first, c.last, c.section, c.first, c.last, c.entries_first, c.entries_last
        );
        assert!(
            r.text.contains(&line),
            "cut not announced: {line}\n{}",
            r.text
        );
    }
    // A line announcing a cut is in the text only with its Cut.
    assert_eq!(r.text.matches("\n  cut: ").count(), r.cuts.len());
    Some(r)
}

#[test]
fn h_sit_3_every_budget_is_kept_deterministic_and_every_cut_announced() {
    let dir = TempDir::new("sitrep-h3");
    for folder in scenarios(dir.path()) {
        let f = facts_from_folder(&folder).unwrap();
        let full = render(&f, usize::MAX).unwrap();
        assert!(full.cuts.is_empty());
        let needed = {
            let why = render(&f, 0).unwrap_err().to_string();
            let n = why.split("needed=").nth(1).unwrap();
            n[..n.find(',').unwrap()].parse::<usize>().unwrap()
        };
        assert!(render(&f, needed - 1).is_err());
        let least = check_rendering(&f, needed).expect("the stated minimum renders");
        // At the minimum a section is shown whole only where that is
        // shorter than announcing it cut whole; every other section is cut
        // whole, and the standing (never shorter than its notice) is cut.
        assert!(least.cuts.iter().all(|c| c.cut == c.of), "{:?}", least.cuts);
        assert!(least.cuts.iter().any(|c| c.section == "standing"));
        // More bytes never cut more of a section unless an earlier
        // section (a higher priority) kept more: the items cut per section,
        // in section order, never rise lexicographically.
        let order = [
            "open",
            "failures",
            "attempts",
            "phases.hypotheses",
            "phases.research",
            "memory",
            "gates.rows",
            "standing",
            "archives",
            "commands",
            "calls",
            "model_failures",
            "hooks.served",
            "hooks.model",
            "hooks.tools",
        ];
        let cut_vector = |r: &om_harness::agent::sitrep::Rendered| -> Vec<usize> {
            order
                .iter()
                .map(|s| r.cuts.iter().find(|c| c.section == *s).map_or(0, |c| c.cut))
                .collect()
        };
        let mut last: Option<Vec<usize>> = None;
        let step = ((full.text.len() - needed) / 40).max(1);
        let mut b = needed;
        while b <= full.text.len() + step {
            let r = check_rendering(&f, b).unwrap();
            let v = cut_vector(&r);
            if let Some(l) = &last {
                assert!(v <= *l, "{}: at {b}: {v:?} after {l:?}", name(&folder));
            }
            last = Some(v);
            b += step;
        }
        assert_eq!(check_rendering(&f, full.text.len()).unwrap(), full);
    }
}

#[test]
fn h_sit_3_a_budget_too_small_for_the_goal_and_gate_table_is_refused_naming_the_bytes() {
    let dir = TempDir::new("sitrep-h3-small");
    let mut p = parts();
    p.task = "Make the parser accept trailing commas. "
        .repeat(50)
        .into_bytes();
    let folder = record(
        dir.path(),
        "big-goal",
        p,
        vec![Ok(calling_with(vec![finish("f", "done")], usage(10, 5)))],
        100_000,
        None,
    );
    let f = facts_from_folder(&folder).unwrap();
    let why = render(&f, 1000).unwrap_err().to_string();
    assert!(why.contains("budget_bytes=1000"), "{why}");
    let goal_and_gates: usize = {
        let n = why.split("goal_and_gates=").nth(1).unwrap();
        n.trim_end_matches(')').parse().unwrap()
    };
    assert!(goal_and_gates > f.goal.text.len(), "{why}");
}

#[test]
fn h_sit_3_a_long_run_cuts_its_oldest_calls_with_their_reference() {
    let dir = TempDir::new("sitrep-long");
    let folder = long_run(dir.path(), 60);
    let f = facts_from_folder(&folder).unwrap();
    let full = render(&f, usize::MAX).unwrap();
    let r = check_rendering(&f, full.text.len() / 2).unwrap();
    let calls = r
        .cuts
        .iter()
        .find(|c| c.section == "calls")
        .expect("calls were cut");
    // The oldest are cut: from index 0.
    assert_eq!(calls.first, 0);
    assert!(r
        .text
        .contains(&format!("turn {} call 0", f.standing.turns_used)));
}

// ----------------------------------------------------------------- H-SIT-4

fn restated_from(f: &SitrepFacts) -> Restated {
    Restated {
        goal: RestatedGoal::Text(f.goal.text.clone()),
        gates: f
            .gates
            .rows
            .iter()
            .map(|r| RestatedGate {
                attempt: r.attempt,
                verdict: r.detail.verdict(),
            })
            .collect(),
        attempts: f
            .attempts
            .iter()
            .map(|a| RestatedAttempt {
                number: a.number,
                verdict: a.verdict(),
                stalled: a.stalled,
            })
            .collect(),
        next_step: "run the tests again".to_string(),
    }
}

#[test]
fn h_sit_4_a_correct_restatement_passes_in_either_goal_form() {
    let dir = TempDir::new("sitrep-h4-ok");
    for folder in scenarios(dir.path()) {
        let f = facts_from_folder(&folder).unwrap();
        let mut r = restated_from(&f);
        readback(&f, &r).unwrap();
        r.goal = RestatedGoal::Digest(f.goal.digest);
        r.next_step = "anything at all, never compared".to_string();
        readback(&f, &r).unwrap();
    }
}

#[test]
fn h_sit_4_a_wrong_goal_missing_gate_or_flipped_verdict_is_refused_naming_it() {
    let dir = TempDir::new("sitrep-h4");
    let f = facts_from_folder(&verified(dir.path())).unwrap();
    let good = restated_from(&f);

    let mut r = good.clone();
    r.goal = RestatedGoal::Text(b"Do the task!".to_vec());
    let why = refusal_text(readback(&f, &r));
    assert!(why.contains("goal text differs at byte 11"), "{why}");

    let mut r = good.clone();
    r.goal = RestatedGoal::Text(b"do the task.".to_vec());
    let why = refusal_text(readback(&f, &r));
    assert!(why.contains("goal text differs at byte 0"), "{why}");

    let mut r = good.clone();
    r.goal = RestatedGoal::Digest(sha256(b"Do the task"));
    let why = refusal_text(readback(&f, &r));
    assert!(why.contains("goal digest restated="), "{why}");

    let mut r = good.clone();
    r.gates.remove(0);
    let why = refusal_text(readback(&f, &r));
    assert!(
        why.contains("gate attempt 1 missing (recorded fail)"),
        "{why}"
    );

    let mut r = good.clone();
    r.gates[0].verdict = GateVerdict::Pass;
    let why = refusal_text(readback(&f, &r));
    assert!(
        why.contains("gate attempt 1 restated pass recorded fail"),
        "{why}"
    );

    let mut r = good.clone();
    r.gates.push(RestatedGate {
        attempt: 3,
        verdict: GateVerdict::Pass,
    });
    let why = refusal_text(readback(&f, &r));
    assert!(
        why.contains("gate attempt 3 restated and not recorded"),
        "{why}"
    );

    let mut r = good.clone();
    r.gates.swap(0, 1);
    let why = refusal_text(readback(&f, &r));
    assert!(
        why.contains("gate attempt 1 restated at position 1, recorded at 0"),
        "{why}"
    );

    let mut r = good.clone();
    r.gates.push(r.gates[1]);
    let why = refusal_text(readback(&f, &r));
    assert!(why.contains("gate attempt 2 restated twice"), "{why}");

    // Two differences are both named.
    let mut r = good;
    r.goal = RestatedGoal::Text(Vec::new());
    r.gates.clear();
    let why = refusal_text(readback(&f, &r));
    assert!(
        why.contains("goal text") && why.contains("gate attempt 2 missing"),
        "{why}"
    );
}

/// H-SIT-3 for the facts of packet LOOP-2: the attempt table is kept at
/// every budget with the goal and the gate table, and its detail, the
/// records and the memory calls are cut by priority, each cut announced.
#[test]
fn h_sit_3_the_attempt_table_is_never_cut_and_the_policy_detail_is_cut_by_priority() {
    let dir = TempDir::new("sitrep-h3-policy");
    for folder in [policy_run(dir.path()), stalled_run(dir.path())] {
        let f = facts_from_folder(&folder).unwrap();
        let full = render(&f, usize::MAX).unwrap();
        let needed = {
            let why = render(&f, 0).unwrap_err().to_string();
            let n = why.split("needed=").nth(1).unwrap();
            n[..n.find(',').unwrap()].parse::<usize>().unwrap()
        };
        let detail = ["attempts", "phases.hypotheses", "phases.research", "memory"];
        let mut seen_cut = Vec::new();
        let step = ((full.text.len() - needed) / 60).max(1);
        let mut b = needed;
        while b <= full.text.len() {
            let r = check_rendering(&f, b).unwrap();
            for a in &f.attempts {
                assert!(
                    r.text.contains(&format!(
                        "  attempt {}: {}",
                        a.number,
                        if a.verdict() == GateVerdict::Pass {
                            "pass"
                        } else {
                            "fail"
                        }
                    )),
                    "attempt {} row missing at {b}",
                    a.number
                );
            }
            // Once a section of higher priority is cut, every later one is
            // shown whole (where that is no longer than its notice) or cut
            // whole: it never keeps items a higher one lost.
            for (i, hi) in detail.iter().enumerate() {
                if r.cuts.iter().any(|c| c.section == *hi) {
                    for lo in &detail[i + 1..] {
                        assert!(
                            r.cuts.iter().all(|c| c.section != *lo || c.cut == c.of),
                            "{}: at {b}, {hi} cut while {lo} keeps items",
                            name(&folder)
                        );
                    }
                }
            }
            for c in &r.cuts {
                if detail.contains(&c.section) {
                    seen_cut.push(c.section);
                }
            }
            b += step;
        }
        assert!(
            seen_cut.contains(&"attempts"),
            "{}: {seen_cut:?}",
            name(&folder)
        );
    }
}

/// H-SIT-4 for the attempts: a restatement must list every attempt at the
/// gate, in order, with its verdict and whether it stalled.
#[test]
fn h_sit_4_a_missing_flipped_or_reordered_attempt_is_refused_naming_it() {
    let dir = TempDir::new("sitrep-h4-attempts");
    let f = facts_from_folder(&stalled_run(dir.path())).unwrap();
    let good = restated_from(&f);
    readback(&f, &good).unwrap();

    let mut r = good.clone();
    r.attempts.remove(1);
    let why = refusal_text(readback(&f, &r));
    assert!(
        why.contains("attempt 2 missing (recorded fail, stalled)"),
        "{why}"
    );

    let mut r = good.clone();
    r.attempts[2].verdict = GateVerdict::Pass;
    let why = refusal_text(readback(&f, &r));
    assert!(
        why.contains("attempt 3 restated pass recorded fail"),
        "{why}"
    );

    let mut r = good.clone();
    r.attempts[0].stalled = true;
    let why = refusal_text(readback(&f, &r));
    assert!(
        why.contains("attempt 1 restated stalled=true recorded stalled=false"),
        "{why}"
    );

    let mut r = good.clone();
    r.attempts.swap(0, 2);
    let why = refusal_text(readback(&f, &r));
    assert!(
        why.contains("attempt 1 restated at position 2, recorded at 0"),
        "{why}"
    );

    let mut r = good.clone();
    r.attempts.push(RestatedAttempt {
        number: 4,
        verdict: GateVerdict::Pass,
        stalled: false,
    });
    let why = refusal_text(readback(&f, &r));
    assert!(why.contains("attempt 4 restated and not recorded"), "{why}");

    let mut r = good.clone();
    r.attempts.push(r.attempts[0]);
    let why = refusal_text(readback(&f, &r));
    assert!(why.contains("attempt 1 restated twice"), "{why}");

    // The gate table and the attempts are both compared, every difference
    // named.
    let mut r = good;
    r.gates.clear();
    r.attempts.clear();
    let why = refusal_text(readback(&f, &r));
    assert!(
        why.contains("gate attempt 3 missing")
            && why.contains("attempt 3 missing (recorded fail, stalled)"),
        "{why}"
    );
}

// ------------------------------------------------------------- the report

/// Sizes of the facts and the full rendering per scenario, and the time to
/// build the facts of the largest run. Printed, not bounded: no bound was
/// preregistered. Run with `--nocapture` to read them.
#[test]
fn sizes_and_build_time_are_reported() {
    let dir = TempDir::new("sitrep-sizes");
    let mut all = scenarios(dir.path());
    let long = long_run(dir.path(), 200);
    all.push(long.clone());
    for folder in &all {
        let f = facts_from_folder(folder).unwrap();
        let full = render(&f, usize::MAX).unwrap();
        println!(
            "sitrep size: {:<28} facts={:>7} bytes  rendering={:>7} bytes  calls={:>4}  entries={:>5}",
            name(folder),
            f.encode().len(),
            full.text.len(),
            f.calls.len(),
            f.entries
        );
    }
    let mut times = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        let f = facts_from_folder(&long).unwrap();
        times.push(t.elapsed());
        assert_eq!(f.calls.len(), 201);
    }
    times.sort();
    println!(
        "sitrep build time, long run of 201 calls (5 builds, sorted): {:?}",
        times
    );
}
