//! A run that mixes processes and tool calls, with results, a failure, a
//! timeout and a refusal at the gate, made twice on fresh servers, gives the
//! same log bytes. The model's replies are hand-built protocol cases.
//!
//! Provenance: written in this repository (first added in commit 39f8f03,
//! 2026-12-13, "Harness: capability gate at dispatch, tool packets, MCP stdio
//! executor"). Since 2026-12-25 on the agent loop (crate audit HAR-6).

use crate::common::*;
use om_harness::ir::harness::{Ended, RefusalKind};
use om_harness::ir::harness_loop::{Disposition, LoopPlan, NativeCall};
use om_harness::{Engine, LoopLog, LoopRun};

fn mixed_plan(f: &Fixture) -> LoopPlan {
    f.plan(vec![
        f.grant("sha256", 4, 10_000, 4096),
        f.grant("echo", 4, 10_000, 4096),
        // `fail` has no grant.
        f.grant("sleep", 1, 300, 4096),
    ])
}

fn script() -> Vec<Vec<NativeCall>> {
    vec![
        vec![shell("printf alpha"), hash(1)],
        vec![echo("joined"), fail(), shell("printf yyy; exit 3")],
        // Times out under the grant's wall bound, which ends the session.
        vec![sleep(3000)],
    ]
}

fn one_run(f: &mut Fixture, plan: &LoopPlan, work: &TempDir, name: &str) -> LoopRun {
    let engine = Engine::with_executor(process_executor(work.path()))
        .attach(f.executor.take().unwrap())
        .unwrap();
    run(&engine, plan, script(), &mut store(work.path(), name))
}

#[test]
fn a_mixed_run_made_twice_gives_byte_identical_logs() {
    let mut first = fixture("honest");
    let plan = mixed_plan(&first);
    let work = TempDir::new("determinism");
    let a = one_run(&mut first, &plan, &work, "a");

    // A second server process from the same pinned configuration.
    let mut second = first.respawn("honest");
    assert_eq!(second.identity, first.identity);
    let b = one_run(&mut second, &plan, &work, "b");
    assert_eq!(a.log.encode(), b.log.encode());
    assert_eq!(a.log.head(), b.log.head());
    assert_eq!(a.outcome, b.outcome);

    // The run is a mixture, so the equality above is not trivial.
    let ended = |at: usize| match dispositions(&a)[at].clone() {
        Disposition::Ran { ended, .. } => ended,
        other => panic!("call {at}: {other:?}"),
    };
    assert_eq!(ended(0), Ended::Exited(0));
    assert_eq!(ended(1), Ended::ToolReturned);
    assert_eq!(ended(2), Ended::ToolReturned);
    assert!(matches!(
        dispositions(&a)[3],
        Disposition::Gated {
            kind: RefusalKind::NoGrant,
            ..
        }
    ));
    assert_eq!(ended(4), Ended::Exited(3));
    assert_eq!(ended(5), Ended::TimedOut);

    // The file verifies against the head, and the two stores hold the same
    // outputs.
    let path = work.path().join("loop-a.log");
    a.log.write_new(&path).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), a.log.encode());
    assert_eq!(LoopLog::read_verified(&path, a.log.head()).unwrap(), a.log);
    let list = |name: &str| {
        let mut names: Vec<_> = std::fs::read_dir(work.path().join(format!("store-{name}")))
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        names.sort();
        names
    };
    assert_eq!(list("a"), list("b"));
}

#[test]
fn the_same_plan_on_a_server_with_another_pin_gives_another_log() {
    // The grants name the first server's identity, so a server configured
    // differently is refused every call at the gate.
    let mut first = fixture("honest");
    let plan = mixed_plan(&first);
    let work = TempDir::new("otherpin");
    let a = one_run(&mut first, &plan, &work, "a");

    let mut other = fixture("honest");
    assert_ne!(other.identity, first.identity);
    let b = one_run(&mut other, &plan, &work, "b");
    assert_ne!(a.log.encode(), b.log.encode());
    assert!(matches!(
        dispositions(&b)[1],
        Disposition::Gated {
            kind: RefusalKind::ExecutorNotAttached,
            ..
        }
    ));
    assert_eq!(other.rig.tee_lines().len(), 2, "the other server was asked");
}
