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
    calling_with, echo, finish, native, parts, s, shell, usage, Clock, HandBuilt,
};
use super::common::{executor, TempDir};
use om_harness::agent::sitrep::{
    facts, facts_from_folder, readback, render, verify, verify_folder, CallClass, CallOutcome,
    CommandBytes, GateDetail, GateVerdict, OpenItem, Restated, RestatedGate, RestatedGoal,
    SitrepFacts,
};
use om_harness::{
    run_loop, run_loop_verified, sha256, DirStore, Engine, EnginePort, LoopLog, ModelError,
    VerifierPort, VerifyAnswer,
};
use om_ir::harness::Digest32;
use om_ir::harness_loop::{
    ArchivePolicy, ArgValue, CallRefusal, EntryKind, FinishVerifier, LoopEntryBody, LoopOutcome,
    LoopPlan, LoopPlanParts, ModelFailureKind, ModelReply, ParamDecl, ParamType, ToolDecl,
    ToolOffer, ToolTarget,
};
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
    fs::write(folder.join("plan.bin"), plan.encode()).unwrap();
    let head = run.log.write_new(&folder.join("loop.log")).unwrap();
    fs::write(folder.join("loop.head"), format!("{head}\n")).unwrap();
    folder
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
            ended: om_ir::harness::Ended::Exited(3),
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
/// another digest breaks H-SIT-1.
const THREE_STEP_FACTS: &str = "d86766a5f9234edee52947a1878c634b2293e0f2ed77e5b02a0c619d4535ba04";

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
    // Keep the Open entry and append a well-chained entry of kind 0x09.
    let mut body = Vec::new();
    body.extend_from_slice(b"om-loop-entry");
    body.extend_from_slice(&1u16.to_le_bytes());
    body.extend_from_slice(&all[0].2 .0);
    body.extend_from_slice(&1u64.to_le_bytes());
    body.push(0x09);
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
        why.contains("unknown entry kind tag") && why.contains("tag=0x09"),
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

fn turn_mut(bodies: &mut [LoopEntryBody], n: u32) -> &mut om_ir::harness_loop::TurnBody {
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
    let other = om_ir::harness_loop::ModelRequest {
        messages: vec![om_ir::harness_loop::Message::User(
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
        t.calls[0].disposition = om_ir::harness_loop::Disposition::Recalled {
            span: Digest32([1; 32]),
            message: 0,
        };
    });
    let why = facts_from_folder(&folder).unwrap_err().to_string();
    assert!(why.contains("a disposition a finish cannot have"), "{why}");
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
            "gates.rows",
            "standing",
            "archives",
            "commands",
            "calls",
            "model_failures",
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
