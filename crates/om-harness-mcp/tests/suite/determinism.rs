//! A plan that mixes process and tool packets, with passes, a failure, a
//! timeout, a gate refusal and a protocol-independent judge, run twice on
//! fresh servers, gives the same log bytes.
//!
//! Provenance: written in this repository (first added in commit 39f8f03,
//! 2026-12-13, "Harness: capability gate at dispatch, tool packets, MCP stdio
//! executor").

use crate::common::*;
use om_harness::{AuditFile, Engine, PacketReport, ReceiptLog};
use om_ir::harness::{Outcome, Plan, Termination};

fn mixed_plan(f: &Fixture) -> Plan {
    plan_with(
        vec![
            process_packet("make", &[], vec![contains("alpha")], "printf alpha"),
            f.packet(
                "hash",
                &[0],
                "sha256",
                r#"{"k":"v"}"#,
                vec![contains(&hex_of(&sha(br#"{"k":"v"}"#).0))],
            ),
            process_packet("count", &[0], vec![contains("3")], "printf 3"),
            f.packet(
                "echo",
                &[1, 2],
                "echo",
                r#"{"text":"joined"}"#,
                vec![contains("joined")],
            ),
            // A tool call the judge rejects.
            f.packet(
                "judged",
                &[],
                "echo",
                r#"{"text":"x"}"#,
                vec![contains("not there")],
            ),
            // A tool that flags an error.
            f.packet("flagged", &[], "fail", "{}", vec![contains("failed")]),
            // A tool with no grant in the plan.
            f.packet("ungranted", &[], "env", "{}", vec![contains("A")]),
            // A process that fails its judge.
            process_packet("badproc", &[], vec![contains("zzz")], "printf yyy"),
            // A tool call that times out under the grant's wall bound.
            f.packet(
                "slow",
                &[],
                "sleep",
                r#"{"ms":3000}"#,
                vec![contains("slept")],
            ),
        ],
        vec![
            f.grant("sha256", 4, 10_000, 4096),
            f.grant("echo", 4, 10_000, 4096),
            f.grant("fail", 1, 10_000, 4096),
            f.grant("sleep", 1, 300, 4096),
        ],
    )
}

fn one_run(
    f: &mut Fixture,
    plan: &Plan,
    work: &TempDir,
    name: &str,
) -> (Vec<u8>, om_harness::RunReport) {
    let engine = Engine::with_executor(process_executor(work.path()))
        .attach(f.executor.take().unwrap())
        .unwrap();
    let mut store = store(work.path(), name);
    let path = work.path().join(format!("audit-{name}.log"));
    let mut audit = AuditFile::create(&path).unwrap();
    let report = engine.run_audited(plan, &mut store, &mut audit).unwrap();
    let file = std::fs::read(&path).unwrap();
    (file, report)
}

#[test]
fn a_mixed_plan_run_twice_gives_byte_identical_logs() {
    let mut first = fixture("honest");
    let plan = mixed_plan(&first);
    let work = TempDir::new("determinism");
    let (file_a, report_a) = one_run(&mut first, &plan, &work, "a");

    // A second server process from the same pinned configuration.
    let mut second = first.respawn("honest");
    assert_eq!(second.identity, first.identity);
    let (file_b, report_b) = one_run(&mut second, &plan, &work, "b");

    assert_eq!(report_a.log().encode(), report_b.log().encode());
    assert_eq!(file_a, file_b);
    assert_eq!(file_a, report_a.log().encode());
    assert_eq!(report_a.log().head(), report_b.log().head());
    assert_eq!(report_a.packets(), report_b.packets());

    // The run is a mixture, so the equality above is not trivial.
    let packets = report_a.packets();
    assert!(matches!(packets[0], PacketReport::Passed { .. }));
    assert!(matches!(packets[1], PacketReport::Passed { .. }));
    assert!(matches!(packets[2], PacketReport::Passed { .. }));
    assert!(matches!(packets[3], PacketReport::Passed { .. }));
    assert!(matches!(packets[4], PacketReport::Failed { .. }));
    assert!(matches!(packets[5], PacketReport::Failed { .. }));
    assert!(matches!(packets[6], PacketReport::Escalated { .. }));
    assert!(matches!(packets[7], PacketReport::Failed { .. }));
    assert!(matches!(packets[8], PacketReport::Failed { .. }));
    let outcomes: Vec<Outcome> = report_a
        .log()
        .receipts()
        .iter()
        .map(|r| r.body().outcome)
        .collect();
    assert_eq!(outcomes.iter().filter(|o| **o == Outcome::Pass).count(), 4);
    assert_eq!(
        outcomes.iter().filter(|o| **o == Outcome::Escalate).count(),
        1
    );
    assert!(report_a
        .log()
        .receipts()
        .iter()
        .any(|r| r.body().termination == Termination::Ran(om_ir::harness::Ended::TimedOut)));

    // The file verifies against the head, and the two stores hold the same
    // outputs.
    ReceiptLog::read_verified(&work.path().join("audit-a.log"), report_a.log().head()).unwrap();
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
    // The log is a function of the pinned identity: the same plan run through
    // a server configured differently has other executor digests, so other
    // grants would be needed. Here the grants name the first identity, so the
    // second server's calls are refused at the gate.
    let mut first = fixture("honest");
    let plan = mixed_plan(&first);
    let work = TempDir::new("otherpin");
    let (_, report_a) = one_run(&mut first, &plan, &work, "a");

    let mut other = fixture("honest");
    assert_ne!(other.identity, first.identity);
    let (_, report_b) = one_run(&mut other, &plan, &work, "b");
    assert_ne!(report_a.log().encode(), report_b.log().encode());
    assert!(matches!(
        report_b.packets()[1],
        PacketReport::Escalated { .. }
    ));
    assert!(!report_b.passed_all());
}
