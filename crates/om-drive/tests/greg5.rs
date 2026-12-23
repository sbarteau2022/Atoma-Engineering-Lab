//! Gate G-REG-5 on the real reference engine: the regulator off, in shadow
//! and acting, over one workload. The executor is a stand-in; these tests
//! prove the machinery (the mapping, the logs, the replay), not a model.
//!
//! Provenance: written in this repository (first added in commit b9b5552,
//! 2026-12-13, "om-drive: the scheduler driver, with the regulator in shadow
//! and one set of four logs").

mod common;
use common::*;
use om_regulator::ir::regulator::{DecisionPoint, EventBody, Mode, SkipReason, Subject};
use om_sched::policy::policy_digest;
use om_sched::record::{Decision, InputEvent};
use om_sched::FcfsLazyLru;

fn shape() -> Shape {
    let mut s = Shape::small();
    s.pages = 20;
    s
}

fn plan_digests(l: &Logs) -> Vec<[u8; 32]> {
    l.decisions
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().decision {
            Decision::Planned { digest, .. } => Some(digest.0),
            _ => None,
        })
        .collect()
}

/// Sequences the engine answered OK in the run: the rows of every step result.
fn shadow_ok_sequences(l: &Logs) -> u64 {
    l.inputs
        .receipts()
        .iter()
        .map(|r| match &r.body().event {
            InputEvent::StepResult(s) => s.seqs.iter().filter(|q| q.status == 0).count() as u64,
            _ => 0,
        })
        .sum()
}

/// (plan id, tokens of each sequence, engine receipt) of every step result.
fn engine_answers(l: &Logs) -> Vec<(u64, Vec<u32>, [u8; 32])> {
    l.inputs
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().event {
            InputEvent::StepResult(s) => Some((s.plan_id, s.tokens.clone(), s.receipt_sha256)),
            _ => None,
        })
        .collect()
}

#[test]
fn g_reg_5_off_shadow_acting_agree_on_every_request_and_off_equals_shadow() {
    let f = Fixture::new(false);
    let off = run_workload(&f, shape(), Mode::Off, "g5-off");
    let shadow = run_workload(&f, shape(), Mode::Shadow, "g5-shadow");
    let acting = run_workload(&f, shape(), Mode::Acting, "g5-acting");

    // The workload exercises what the gate names.
    assert_eq!(off.ended.len(), 14, "requests");
    assert!(
        off.stats.admitted > 14,
        "waiting and requeue: {:?}",
        off.stats
    );
    assert!(off.stats.evicted_pages > 0, "eviction: {:?}", off.stats);
    assert!(off.stats.preemptions >= 1, "a preemption: {:?}", off.stats);
    assert!(
        off.stats.prefix_hit_tokens > 0,
        "prefix hits: {:?}",
        off.stats
    );
    println!(
        "G-REG-5 workload: requests=14 steps(off/shadow/acting)={}/{}/{} \
         tokens_in={} tokens_out={} admitted={} preemptions={} evicted_pages={} prefix_hit_tokens={}",
        off.steps, shadow.steps, acting.steps, off.drive.tokens_in, off.drive.tokens_out,
        off.stats.admitted, off.stats.preemptions, off.stats.evicted_pages, off.stats.prefix_hit_tokens
    );

    // Per-request output tokens: byte-identical in all three modes.
    let t_off = tokens_of(&off.ended);
    assert_eq!(t_off, tokens_of(&shadow.ended), "off vs shadow tokens");
    assert_eq!(t_off, tokens_of(&acting.ended), "off vs acting tokens");
    assert_eq!(t_off.len(), 14);

    // Off and Shadow: the scheduler's decision logs are byte for byte equal.
    assert_eq!(off.decisions, shadow.decisions, "decision logs");
    assert_eq!(off.steps, shadow.steps);
    assert_eq!(
        off.record.manifest.heads.decision,
        shadow.record.manifest.heads.decision
    );
    // ...so are the engine plans (the digest of every plan is in the decision
    // log), and the engine's tokens and receipts.
    let (loff, lshadow, lacting) = (
        read_logs(&off.record),
        read_logs(&shadow.record),
        read_logs(&acting.record),
    );
    assert_eq!(plan_digests(&loff), plan_digests(&lshadow));
    assert_eq!(engine_answers(&loff), engine_answers(&lshadow));
    // ...under the default policy's own digest.
    let default = policy_digest(&FcfsLazyLru);
    assert_eq!(off.record.manifest.sched_policy, default);
    assert_eq!(shadow.record.manifest.sched_policy, default);
    assert_ne!(acting.record.manifest.sched_policy, default);

    // Acting chose differently somewhere (otherwise it proves nothing) and
    // its tokens are still the same.
    assert_ne!(
        plan_digests(&loff),
        plan_digests(&lacting),
        "acting changed the plans"
    );
    assert!(
        acting.steps > off.steps,
        "acting takes smaller steps: {} vs {}",
        acting.steps,
        off.steps
    );

    // The regulator: Off wrote no decision, Shadow and Acting did.
    let decides = |l: &Logs| {
        l.regulator
            .receipts()
            .iter()
            .filter(|r| matches!(r.body().event, EventBody::Decide(_)))
            .count()
    };
    assert_eq!(decides(&loff), 0);
    assert!(decides(&lshadow) > 0);
    assert!(decides(&lacting) > 0);

    // Shadow: the verdict is always the default (option 0), and it proposed
    // something else at least once at every point it was asked.
    let mut asked = std::collections::BTreeMap::<DecisionPoint, (u32, u32)>::new();
    for r in lshadow.regulator.receipts() {
        if let EventBody::Decide(b) = &r.body().event {
            assert_eq!(
                b.verdict().chosen(),
                b.decision().default_index(),
                "shadow returns the default"
            );
            let e = asked.entry(b.decision().point()).or_default();
            e.0 += 1;
            if b.verdict().proposed() != Some(b.decision().default_index()) {
                e.1 += 1;
            }
            // The subject tells the points apart.
            match (b.decision().point(), b.subject()) {
                (DecisionPoint::Admission | DecisionPoint::StepBudget, Subject::Stream { .. }) => {}
                (DecisionPoint::PageResidency, _) => {}
                other => panic!("unexpected subject {other:?}"),
            }
        }
    }
    println!("shadow decisions asked (point: asked, proposed-other): {asked:?}");
    for p in [
        DecisionPoint::Admission,
        DecisionPoint::StepBudget,
        DecisionPoint::PageResidency,
    ] {
        assert!(asked.get(&p).is_some_and(|e| e.0 > 0), "shadow asked {p:?}");
    }
    assert!(
        asked.values().any(|e| e.1 > 0),
        "shadow would have chosen otherwise somewhere"
    );

    // What the regulator observed: no draft was ever reported, so every
    // observation is a Skip with the typed reason NoDrafts, none an Observe.
    let (mut observes, mut skips_nodrafts, mut skips_error) = (0, 0, 0);
    for r in lshadow.regulator.receipts() {
        match &r.body().event {
            EventBody::Observe(_) => observes += 1,
            EventBody::Skip(s) if s.why == SkipReason::NoDrafts => {
                assert_eq!((s.drafted, s.accepted), (0, 0));
                skips_nodrafts += 1;
            }
            EventBody::Skip(_) => skips_error += 1,
            _ => {}
        }
    }
    assert_eq!(
        observes, 0,
        "the reference engine reports no draft acceptance"
    );
    assert_eq!(skips_error, 0);
    assert_eq!(skips_nodrafts as u64, shadow_ok_sequences(&lshadow));
    println!("shadow regulator: receipts={} decides={} observes={observes} skips(NoDrafts)={skips_nodrafts}",
        lshadow.regulator.receipts().len(), decides(&lshadow));

    // Every run replays.
    for run in [&off, &shadow, &acting] {
        let v = om_drive::verify_run(&run.record.dir, run.record.digest, &f.spec, None).unwrap();
        assert_eq!(v.plans_rerun as u64, run.steps);
        println!(
            "verify_run mode={:?}: inputs={} plans_rerun={} decisions={} core_entries={} regulator_receipts={}",
            run.record.manifest.regulator_mode, v.inputs, v.plans_rerun, v.decisions, v.core_entries, v.regulator_receipts
        );
    }
    println!(
        "log sizes bytes (inputs, decisions, core, regulator, manifest): off={:?} shadow={:?} acting={:?}",
        off.record.bytes, shadow.record.bytes, acting.record.bytes
    );
}

#[test]
fn recurrent_model_runs_and_verifies_in_shadow() {
    let f = Fixture::new(true);
    let mut s = shape();
    s.pages = 24;
    let run = run_workload(&f, s, Mode::Shadow, "g5-hgdn");
    assert_eq!(run.ended.len(), 14);
    let v = om_drive::verify_run(&run.record.dir, run.record.digest, &f.spec, None).unwrap();
    assert_eq!(v.plans_rerun as u64, run.steps);
    // The core log has the recurrent state of every step.
    let l = read_logs(&run.record);
    let with_state = l
        .core
        .entries()
        .iter()
        .filter(|e| matches!(e, om_core::Entry::Step(s) if matches!(s.body().state_after, om_core::ir::Reported::Value(Some(_)))))
        .count();
    assert!(with_state > 0);
}
