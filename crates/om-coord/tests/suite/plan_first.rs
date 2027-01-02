//! PLAN-1 (ONE_MIND.md §8.4.43) coordinator tranche allocation queue tests:
//! - Reserves one tranche per other open agent that has had no approval;
//! - Unblocks waiting agents when another agent closes (`Done`), freeing uncommitted tokens;
//! - Stops the lowest-ranked waiting agent on deadlock (nothing grantable and every open agent waits),
//!   returning its tokens and immediately granting the higher-ranked agent;
//! - Bit-exact `replay_coordinator` verification of the entire chain.
//!
//! Provenance: written in this repository (2027-01-01, packet PLAN-1, ONE_MIND.md §8.4.43).

use super::agent_kit::*;
use super::common::TempDir;
use super::coordinator::{replay_coordinator, Coordinator};
use super::membus::MemBus;
use om_harness::agent::{BusPort, LoopLog};
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::bus::{
    BusBody, BusMessage, CoordinatorPolicy, PlanFirstPolicy, PlanGrant, PlanPrior, Proposal,
    Trigger, Verdict,
};
use om_harness::ir::work_plan::{Order, Solution, Step, WorkPlan};
use om_harness::{sha256, DirStore};

fn change_plan(tag: &str) -> Vec<u8> {
    WorkPlan {
        order: Order::OneAtATime,
        scope: vec!["src/a.rs".to_string()],
        solutions: vec![Solution {
            steps: vec![
                Step::Edit {
                    path: "src/a.rs".to_string(),
                    find: String::new(),
                    put: format!("// {tag}\n"),
                },
                Step::Check {
                    run: "cat src/a.rs".to_string(),
                    expect: vec![tag.to_string()],
                },
            ],
        }],
    }
    .encode()
}

fn real_finished_log(tag: &str) -> LoopLog {
    let mut rig = Rig::new(tag);
    let run = rig.run(
        &plan(parts()),
        &mut HandBuilt::replies(vec![finish_reply()]),
        &mut Clock::ticking(10),
    );
    run.log
}

fn plan_proposal(
    agent: &[u8],
    run: Digest32,
    seq: u32,
    number: u32,
    approach: &str,
    tranche: u64,
) -> Vec<u8> {
    BusMessage {
        agent: agent.to_vec(),
        run,
        seq,
        body: BusBody::Proposal(Box::new(Proposal {
            goal: sha256(b"plan-first-goal"),
            number,
            trigger: Trigger::PlanDue {
                prior: if number == 1 {
                    PlanPrior::None
                } else {
                    PlanPrior::Passed
                },
            },
            tried: vec![],
            findings: vec![],
            failed_calls: vec![],
            known: vec![],
            why: b"change needed".to_vec(),
            approach: approach.as_bytes().to_vec(),
            research: None,
            hypothesis: None,
            ask: None,
            grant: Some(PlanGrant {
                plan: change_plan(approach),
                tranche,
            }),
        })),
    }
    .encode()
    .unwrap()
}

#[test]
fn tranche_queue_reserves_for_unapproved_open_agent_and_unblocks_on_done() {
    let dir = TempDir::new("plan-first-reserve");
    let store = DirStore::open(dir.path().join("store")).unwrap();
    let agents = [b"a".to_vec(), b"b".to_vec()];
    let mut bus = MemBus::new(&agents).unwrap();
    let mut ea = bus.endpoint(b"a").unwrap();
    let mut eb = bus.endpoint(b"b").unwrap();

    let policy = CoordinatorPolicy {
        plan_first: Some(PlanFirstPolicy {
            tranche: 1000,
            brigade_tokens: 4000,
        }),
        ..CoordinatorPolicy::with_defaults(8)
    };
    let mut coord = Coordinator::open(policy, &agents, store, None).unwrap();

    let full_a = real_finished_log("pf-res-a");
    let full_b = real_finished_log("pf-res-b");
    let open_a = full_a.prefix(1).unwrap();
    ea.sealed(&open_a.entries()[0]).unwrap();
    eb.sealed(&full_b.entries()[0]).unwrap();
    coord.pump(&mut bus).unwrap();

    let run_a = open_a.entries()[0].digest();
    let run_b = full_b.entries()[0].digest();

    // 1. Agent `a` proposes its 1st plan: committed=2000 + asked=1000 + reserve_b=1000 = 4000 <= 4000 -> Approve!
    ea.send(&plan_proposal(b"a", run_a, 1, 1, "a1", 1000))
        .unwrap();
    coord.pump(&mut bus).unwrap();
    let got_a1 = ea.poll().unwrap();
    assert_eq!(got_a1.len(), 1);
    assert!(matches!(
        BusMessage::decode(&got_a1[0]).unwrap().body,
        BusBody::Answer {
            verdict: Verdict::Approve,
            ..
        }
    ));

    // 2. Agent `a` proposes its 2nd plan BEFORE `b` has any approval:
    //    committed=3000 + asked=1000 + reserve_b=1000 = 5000 > 4000 -> HELD BACK!
    ea.send(&plan_proposal(b"a", run_a, 2, 2, "a2", 1000))
        .unwrap();
    coord.pump(&mut bus).unwrap();
    assert!(
        ea.poll().unwrap().is_empty(),
        "a2 must wait for b's reserve"
    );

    // 3. Agent `b` proposes its 1st plan:
    //    committed=3000 + asked=1000 + reserve_others=0 = 4000 <= 4000 -> Approve!
    eb.send(&plan_proposal(b"b", run_b, 1, 1, "b1", 1000))
        .unwrap();
    coord.pump(&mut bus).unwrap();
    let got_b1 = eb.poll().unwrap();
    assert_eq!(got_b1.len(), 1);
    assert!(matches!(
        BusMessage::decode(&got_b1[0]).unwrap().body,
        BusBody::Answer {
            verdict: Verdict::Approve,
            ..
        }
    ));
    // `a2` still waits because committed=4000 + asked=1000 = 5000 > 4000.
    assert!(ea.poll().unwrap().is_empty());

    // 4. Agent `b` finishes its real run and sends `Done` -> committed drops from 4000 to 2000 + spent(b),
    //    so `a2` is immediately granted!
    for e in &full_b.entries()[1..] {
        eb.sealed(e).unwrap();
    }
    eb.send(
        &BusMessage {
            agent: b"b".to_vec(),
            run: run_b,
            seq: 2,
            body: BusBody::Done {
                head: full_b.head(),
                entries: full_b.entries().len() as u64,
            },
        }
        .encode()
        .unwrap(),
    )
    .unwrap();
    coord.pump(&mut bus).unwrap();
    let got_a2 = ea.poll().unwrap();
    assert_eq!(got_a2.len(), 1);
    assert!(matches!(
        BusMessage::decode(&got_a2[0]).unwrap().body,
        BusBody::Answer {
            verdict: Verdict::Approve,
            ..
        }
    ));

    // Close and verify bit-exact replay!
    let closed = coord.close().unwrap();
    let chains: [(&[u8], &LoopLog); 2] = [(b"a", &open_a), (b"b", &full_b)];
    let replayed = replay_coordinator(&closed.log, &policy, &closed.store, &chains).unwrap();
    assert_eq!(replayed.head, closed.log.head());
}

#[test]
fn tranche_queue_deadlock_stops_lowest_ranked_and_grants_higher() {
    let dir = TempDir::new("plan-first-deadlock");
    let store = DirStore::open(dir.path().join("store")).unwrap();
    let agents = [b"a".to_vec(), b"b".to_vec()];
    let mut bus = MemBus::new(&agents).unwrap();
    let mut ea = bus.endpoint(b"a").unwrap();
    let mut eb = bus.endpoint(b"b").unwrap();

    // brigade_tokens=3500, tranche=1000:
    // Both open agents together commit 2000; granting either with 1000 reserve for the other needs 4000 > 3500!
    let policy = CoordinatorPolicy {
        plan_first: Some(PlanFirstPolicy {
            tranche: 1000,
            brigade_tokens: 3500,
        }),
        ..CoordinatorPolicy::with_defaults(8)
    };
    let mut coord = Coordinator::open(policy, &agents, store, None).unwrap();

    let open_a = real_finished_log("pf-dl-a").prefix(1).unwrap();
    let open_b = real_finished_log("pf-dl-b").prefix(1).unwrap();
    ea.sealed(&open_a.entries()[0]).unwrap();
    eb.sealed(&open_b.entries()[0]).unwrap();
    coord.pump(&mut bus).unwrap();

    let run_a = open_a.entries()[0].digest();
    let run_b = open_b.entries()[0].digest();

    // Agent `a` proposes first -> waits (2000 + 1000 + 1000 = 4000 > 3500).
    ea.send(&plan_proposal(b"a", run_a, 1, 1, "first-arriver", 1000))
        .unwrap();
    coord.pump(&mut bus).unwrap();
    assert!(ea.poll().unwrap().is_empty());

    // Agent `b` proposes second -> deadlock! All open agents wait and nothing can be granted.
    // Lowest-ranked (`b`) is stopped (Verdict::Stop), returning its tokens; `a` is immediately granted!
    eb.send(&plan_proposal(b"b", run_b, 1, 1, "second-arriver", 1000))
        .unwrap();
    coord.pump(&mut bus).unwrap();

    let got_b = eb.poll().unwrap();
    assert_eq!(got_b.len(), 1);
    assert!(matches!(
        BusMessage::decode(&got_b[0]).unwrap().body,
        BusBody::Answer {
            verdict: Verdict::Stop(_),
            ..
        }
    ));

    let got_a = ea.poll().unwrap();
    assert_eq!(got_a.len(), 1);
    assert!(matches!(
        BusMessage::decode(&got_a[0]).unwrap().body,
        BusBody::Answer {
            verdict: Verdict::Approve,
            ..
        }
    ));

    // Bit-exact replay of the deadlock-stop chain!
    let closed = coord.close().unwrap();
    let chains: [(&[u8], &LoopLog); 2] = [(b"a", &open_a), (b"b", &open_b)];
    let replayed = replay_coordinator(&closed.log, &policy, &closed.store, &chains).unwrap();
    assert_eq!(replayed.head, closed.log.head());
}
