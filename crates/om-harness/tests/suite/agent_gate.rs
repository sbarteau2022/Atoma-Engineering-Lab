//! The harness's two gates on the agent loop, and what the retired
//! packet-plan engine's tests held of things the loop still uses.
//!
//! - G-HAR-1: with no live executor no call is made and nothing is a pass.
//! - G-HAR-2: replay reaches the same typed decisions and the same
//!   deliverable hashes, and a chain that says otherwise is refused.
//!
//! The replies are hand-built protocol cases (see `agent_kit`). The
//! processes and the store are real.
//!
//! Provenance: written in this repository, 2026-12-25 (crate audit HAR-6),
//! when the packet-plan engine was retired. The table of where each of its
//! tests went is `evidence/crate-audit/om-harness/har6-tests.txt`.

use super::agent_kit::*;
use super::agent_replay::{forged_replay, kinds_of, rechain};
use super::common::{config, sha};
use om_harness::ir::harness::{
    Capability, CapabilitySet, Digest32, Dispatch, Ended, GrantUse, RefusalKind, ToolId,
};
use om_harness::ir::harness_loop::{
    CallRecord, Disposition, EntryKind, FinishVerifier, LoopOutcome, LoopPlan, LoopPlanParts,
    NativeCall, ParamType, SummaryLabel, ToolTarget,
};
use om_harness::{
    replay_loop, run_loop, run_loop_verified, DeliverableStore, Engine, EnginePort, Executor,
    FaultSite, LoopLog, LoopRun, ProcessExecutor, VerifierPort, VerifyAnswer,
};
use om_ir::OmError;
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn remote_id() -> ToolId {
    om_harness::tool_id(b"remote", b"{\"type\":\"object\"}")
}

/// `p` with the tool `remote` behind an executor, granted on `executor`.
fn with_remote(mut p: LoopPlanParts, executor: Digest32) -> LoopPlanParts {
    p.tools.push(decl(
        "remote",
        vec![param("q", ParamType::Str { max_bytes: 100 }, true)],
        ToolTarget::Tool(remote_id()),
    ));
    p.capabilities = CapabilitySet::new(vec![Capability {
        executor,
        tool: remote_id(),
        max_calls: 3,
        max_wall_millis: 5000,
        max_output_bytes: 1000,
    }])
    .unwrap();
    p
}

fn remote(id: &str) -> NativeCall {
    native(id, "remote", &[("q", s("ask"))])
}

fn calls(run: &LoopRun) -> Vec<CallRecord> {
    kinds_of(run)
        .into_iter()
        .filter_map(|k| match k {
            EntryKind::Turn(t) => Some(t.calls),
            _ => None,
        })
        .flatten()
        .collect()
}

fn dispositions(run: &LoopRun) -> Vec<Disposition> {
    calls(run).into_iter().map(|c| c.disposition).collect()
}

/// A finish verifier that decides by reading a file: it passes when `path`
/// holds `ok`, so only a command that really ran can make it pass.
struct FileSaysOk(PathBuf);

impl VerifierPort for FileSaysOk {
    fn verify(&mut self, _name: &[u8], _summary: &[u8]) -> Result<VerifyAnswer, OmError> {
        Ok(match std::fs::read(&self.0) {
            Ok(b) if b == b"ok" => VerifyAnswer::Pass(b"the file says ok".to_vec()),
            _ => VerifyAnswer::Fail(b"the file does not say ok".to_vec()),
        })
    }
}

fn verified(mut p: LoopPlanParts) -> LoopPlanParts {
    p.verifier = Some(FinishVerifier {
        name: b"file_says_ok".to_vec(),
    });
    p
}

fn run_verified(rig: &mut Rig, plan: &LoopPlan, model: &mut HandBuilt) -> LoopRun {
    let mut verifier = FileSaysOk(rig.work().join("done"));
    let mut tools = EnginePort::new(&rig.engine);
    run_loop_verified(
        plan,
        model,
        &mut tools,
        &mut Clock::ticking(10),
        &mut rig.store,
        &mut verifier,
    )
    .unwrap()
}

// ------------------------------------------------------------------ G-HAR-1

#[test]
fn g_har_1_with_no_live_executor_no_call_is_made_and_no_finish_is_a_pass() {
    // The plan offers a process and a tool with a good grant; the engine
    // holds no executor. With the same plan and an executor the command runs
    // (the control at the end), so the executor is the only difference.
    let script = || {
        vec![
            calling(vec![
                shell("c1", "printf ok > done; printf made"),
                remote("c2"),
            ]),
            calling(vec![finish("c3", "all done, everything passed")]),
        ]
    };
    let named = sha(b"an executor nobody attached");
    let mut rig = Rig::new("g-har-1");
    let live = std::mem::replace(&mut rig.engine, Engine::without_executor());

    // No verifier: the finish is the model's claim and is recorded as one.
    let claimed = plan(with_remote(parts(), named));
    let run = rig.run(
        &claimed,
        &mut HandBuilt::replies(script()),
        &mut Clock::ticking(10),
    );
    let got = dispositions(&run);
    assert!(matches!(
        got[0],
        Disposition::Gated {
            kind: RefusalKind::ExecutorNotAttached,
            dispatch: Dispatch::Process
        }
    ));
    assert!(matches!(
        got[1],
        Disposition::Gated {
            kind: RefusalKind::ExecutorNotAttached,
            dispatch: Dispatch::Tool { grant: None, .. }
        }
    ));
    assert!(matches!(got[2], Disposition::Finished { pass: None, .. }));
    assert_eq!(run.summary.as_ref().unwrap().0, SummaryLabel::FinishClaim);
    assert_eq!(run.tool_calls, 0);
    assert!(!kinds_of(&run)
        .iter()
        .any(|k| matches!(k, EntryKind::Intent { .. })));
    assert!(!rig.marker("done"));

    // A verifier: it decides by what a command left, and none ran.
    let mut p = verified(with_remote(parts(), named));
    p.budget.max_turns = 2;
    let checked = plan(p);
    let run = run_verified(&mut rig, &checked, &mut HandBuilt::replies(script()));
    let got = dispositions(&run);
    assert!(matches!(got[2], Disposition::FinishRefused { .. }));
    assert_eq!(run.outcome, LoopOutcome::TurnLimit);
    assert!(!got
        .iter()
        .any(|d| matches!(d, Disposition::Finished { .. } | Disposition::Ran { .. })));

    // The control: the same plan and replies with the executor attached.
    rig.engine = live;
    let run = run_verified(&mut rig, &checked, &mut HandBuilt::replies(script()));
    let got = dispositions(&run);
    assert!(matches!(got[0], Disposition::Ran { .. }));
    assert!(matches!(
        got[2],
        Disposition::Finished { pass: Some(_), .. }
    ));
}

// ------------------------------------------------------------------ G-HAR-2

#[test]
fn g_har_2_replay_reaches_the_same_typed_decisions_and_the_same_deliverable_hashes() {
    // Every kind of decision about a call: a finish refused, a command that
    // passes, one that fails, a call refused by its schema, one refused at
    // the gate, and a finish that passes.
    let mut rig = Rig::new("g-har-2");
    let plan = plan(verified(with_remote(parts(), sha(b"not attached"))));
    let mut model = HandBuilt::replies(vec![
        calling(vec![finish("c1", "too early")]),
        calling(vec![
            shell("c2", "printf ok > done; printf made"),
            shell("c3", "printf broken; exit 3"),
            native("c4", "echo", &[]),
            remote("c5"),
        ]),
        calling(vec![finish("c6", "done")]),
    ]);
    let run = run_verified(&mut rig, &plan, &mut model);
    let decided = dispositions(&run);
    assert!(matches!(decided[0], Disposition::FinishRefused { .. }));
    assert!(matches!(decided[3], Disposition::Refused(_)));
    assert!(matches!(decided[4], Disposition::Gated { .. }));
    let Disposition::Finished {
        summary,
        pass: Some(pass),
    } = decided[5]
    else {
        panic!("{:?}", decided[5]);
    };
    assert_eq!(summary, sha(b"done"));
    assert_eq!(pass, sha(b"the file says ok"));

    // Replay asks no model, no executor and no verifier: what the commands
    // left behind is gone, and the engine too.
    std::fs::remove_dir_all(rig.work()).unwrap();
    rig.engine = Engine::without_executor();
    let again = replay_loop(&plan, &run.log, &mut rig.store).unwrap();
    assert_eq!(dispositions(&again), decided);
    assert_eq!(again.outcome, run.outcome);
    assert_eq!(again.log.encode(), run.log.encode());
    assert!(!rig.work().exists(), "the replay ran a command");

    // The deliverables: each output's hash is SHA-256 of what the command
    // wrote, and the store gives those bytes back.
    for (at, code, bytes) in [(1, 0, &b"made"[..]), (2, 3, b"broken")] {
        let Disposition::Ran {
            ended,
            output,
            output_len,
            ..
        } = dispositions(&again)[at]
        else {
            panic!("call {at} did not run");
        };
        assert_eq!(ended, Ended::Exited(code));
        assert_eq!((output, output_len), (sha(bytes), bytes.len() as u64));
        assert_eq!(rig.store.get(&output).unwrap().unwrap(), bytes);
    }
}

/// The record of the first call that ran, in a chain being forged.
fn ran(kinds: &mut [EntryKind]) -> &mut CallRecord {
    kinds
        .iter_mut()
        .find_map(|k| match k {
            EntryKind::Turn(t) => t
                .calls
                .iter_mut()
                .find(|c| matches!(c.disposition, Disposition::Ran { .. })),
            _ => None,
        })
        .expect("no call ran")
}

#[test]
fn replay_refuses_every_forged_field_of_a_process_call() {
    let mut rig = Rig::new("forged-call");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![
        calling(vec![shell("c1", "printf out; exit 4")]),
        finish_reply(),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    // The helper rebuilds the very same bytes when nothing is edited, so
    // what is refused below is the edit.
    assert_eq!(
        rechain(kinds_of(&run)),
        (run.log.encode(), run.log.head()),
        "the forger's helper is not faithful"
    );

    type Edit = fn(&mut Vec<EntryKind>);
    let edits: [(&str, Edit); 8] = [
        ("a clean exit", |k| {
            if let Disposition::Ran { ended, .. } = &mut ran(k).disposition {
                *ended = Ended::Exited(0);
            }
        }),
        ("an end only a tool call has", |k| {
            if let Disposition::Ran { ended, .. } = &mut ran(k).disposition {
                *ended = Ended::ToolReturned;
            }
        }),
        ("an output that was never stored", |k| {
            if let Disposition::Ran { output, .. } = &mut ran(k).disposition {
                *output = sha(b"never stored");
            }
        }),
        ("another output length", |k| {
            if let Disposition::Ran { output_len, .. } = &mut ran(k).disposition {
                *output_len += 1;
            }
        }),
        ("another executor in the receipt alone", |k| {
            if let Disposition::Ran { executor, .. } = &mut ran(k).disposition {
                *executor = sha(b"another executor");
            }
        }),
        ("other arguments", |k| ran(k).args = sha(b"other")),
        ("other arguments in the intent", |k| {
            for e in k.iter_mut() {
                if let EntryKind::Intent { args, .. } = e {
                    *args = sha(b"other");
                }
            }
        }),
        ("no intent before the call", |k| {
            k.retain(|e| !matches!(e, EntryKind::Intent { .. }))
        }),
    ];
    for (what, edit) in edits {
        // `forged_replay` panics when the forgery replays.
        let err = forged_replay(&mut rig, &plan, &run, edit);
        assert!(err.starts_with("harness.loop"), "{what}: {err}");
    }
}

#[test]
fn an_executor_the_grant_does_not_name_is_refused_live_and_at_replay() {
    // The packet engine asked the executor a grant names by construction,
    // and its replay refused a receipt that said another. The loop takes any
    // tool port, so it checks what the port resolved.
    let exec = sha(b"hand-built-executor");
    let plan = plan(with_remote(parts(), exec));
    let script = || HandBuilt::replies(vec![calling(vec![remote("c1")]), finish_reply()]);
    let mut rig = Rig::new("other-executor");

    let mut other = HandBuiltTools::returning(sha(b"another executor"), "the answer");
    let abort = run_loop(
        &plan,
        &mut script(),
        &mut other,
        &mut Clock::ticking(10),
        &mut rig.store,
    )
    .unwrap_err();
    assert!(
        abort
            .to_string()
            .contains("an executor the grant does not name"),
        "{abort}"
    );
    assert!(other.calls.is_empty(), "the other executor was asked");

    let mut named = HandBuiltTools::returning(exec, "the answer");
    let run = run_loop(
        &plan,
        &mut script(),
        &mut named,
        &mut Clock::ticking(10),
        &mut rig.store,
    )
    .unwrap();
    replays(&mut rig, &plan, &run);
    // Consistent all through: the intent and the receipt name the same
    // other executor, and every digest and link is right.
    let err = forged_replay(&mut rig, &plan, &run, |kinds| {
        for k in kinds.iter_mut() {
            if let EntryKind::Intent { executor, .. } = k {
                *executor = sha(b"another executor");
            }
        }
        if let Disposition::Ran { executor, .. } = &mut ran(kinds).disposition {
            *executor = sha(b"another executor");
        }
    });
    assert!(err.contains("an executor the grant does not name"), "{err}");
    // The same for the grant use: this was the first call, not the second.
    let err = forged_replay(&mut rig, &plan, &run, |kinds| {
        let second = Some(GrantUse {
            capability: 0,
            ordinal: 2,
        });
        for k in kinds.iter_mut() {
            if let EntryKind::Intent {
                dispatch: Dispatch::Tool { grant, .. },
                ..
            } = k
            {
                *grant = second;
            }
        }
        if let Disposition::Ran {
            dispatch: Dispatch::Tool { grant, .. },
            ..
        } = &mut ran(kinds).disposition
        {
            *grant = second;
        }
    });
    assert!(err.contains("an entry differs"), "{err}");
}

#[test]
fn a_forged_chain_that_agrees_with_itself_verifies_only_against_its_own_head() {
    // The stated limit, shown and not hidden: the chain has no key, so a
    // forger who also controls the head the caller compares with gets a log
    // that verifies. Against the head the caller holds it does not.
    let mut rig = Rig::new("own-head");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![calling(vec![finish("c1", "a claim")])]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    let mut kinds = kinds_of(&run);
    for k in &mut kinds {
        if let EntryKind::Turn(t) = k {
            if let Disposition::Finished { pass, .. } = &mut t.calls[0].disposition {
                *pass = Some(sha(b"a pass nobody gave"));
            }
        }
    }
    let (bytes, forged) = rechain(kinds);
    assert!(LoopLog::decode_verified(&bytes, forged).is_ok());
    let err = LoopLog::decode_verified(&bytes, run.log.head()).unwrap_err();
    assert!(err.to_string().contains("head"), "{err}");
}

// ----------------------------------------------- the real process executor

#[test]
fn a_program_that_cannot_be_started_is_an_executor_failure_that_names_it() {
    let missing = "/nonexistent/om-harness-no-such-program";
    let mut rig = Rig::new("no-program");
    let mut p = parts();
    if let ToolTarget::Process(pt) = &mut p.tools[1].target {
        pt.program = missing.as_bytes().to_vec();
    }
    let plan = plan(p);
    let mut model = HandBuilt::replies(vec![calling(vec![echo("c1", "x")]), finish_reply()]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    // The executor was asked, so its identity is recorded and the call counts.
    let held = super::common::executor(&rig.work()).identity();
    assert!(matches!(
        dispositions(&run)[0],
        Disposition::ExecutorFailed { dispatch: Dispatch::Process, executor } if executor == held
    ));
    assert_eq!(run.tool_calls, 1);
    assert_eq!(run.faults[0].site, FaultSite::ToolCall { call: 0 });
    let text = &run.faults[0].text;
    assert!(
        text.contains("the program cannot be started") && text.contains(missing),
        "{text}"
    );
    replays(&mut rig, &plan, &run);
}

#[test]
fn a_command_cut_at_its_deadline_keeps_what_it_wrote_and_does_not_wait_for_its_child() {
    // The shell waits for a background sleep that holds stdout open after
    // the shell itself is killed.
    let mut rig = Rig::new("partial");
    let mut p = parts();
    if let ToolTarget::Process(pt) = &mut p.tools[2].target {
        pt.wall_millis = 1500;
    }
    let plan = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling(vec![shell("c1", "printf partial; sleep 30 & wait")]),
        finish_reply(),
    ]);
    let started = Instant::now();
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    let took = started.elapsed();
    assert!(took >= Duration::from_millis(1500), "{took:?}");
    assert!(took < Duration::from_secs(20), "{took:?}");
    let Disposition::Ran { ended, output, .. } = dispositions(&run)[0] else {
        panic!("not run");
    };
    assert_eq!(ended, Ended::TimedOut);
    assert_eq!(output, sha(b"partial"));
    assert_eq!(rig.store.get(&output).unwrap().unwrap(), b"partial");
}

#[test]
fn the_executor_a_receipt_names_is_the_configured_one() {
    let mut named = Vec::new();
    for tag in ["identity-a", "identity-b"] {
        let mut rig = Rig::new(tag);
        let plan = plan(parts());
        let mut model = HandBuilt::replies(vec![calling(vec![echo("c1", "x")]), finish_reply()]);
        let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
        let Disposition::Ran { executor, .. } = dispositions(&run)[0] else {
            panic!("not run");
        };
        let configured = ProcessExecutor::new(config(&rig.work())).unwrap();
        assert_eq!(executor, configured.identity());
        named.push(executor);
    }
    assert_ne!(named[0], named[1], "two directories, two identities");
}
