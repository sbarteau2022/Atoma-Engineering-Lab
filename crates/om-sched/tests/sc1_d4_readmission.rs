//! Packet SC-1 (D4 re-admission invariant): a re-admitted victim under
//! `fcfs-reuse` must not preempt another running sequence in turn while the
//! step holds another sequence, and while anything runs a requeued victim is
//! held until its whole recompute fits (`prompt_pages`).
//!
//! Provenance: written in this repository (2027-01-01, SC-1 D4 re-admission
//! hardening).

use om_ir::lane::Lane;
use om_sched::abi::{PageRef, SnapRef, StepResult, RT_OK};
use om_sched::determinism::Mode;
use om_sched::log::{DecisionLog, InputLog};
use om_sched::policy::{
    policy_digest, Admission, AdmissionView, FcfsLazyLru, FcfsReuse, Policy, PreemptView, RunView,
    REUSE_RULES,
};
use om_sched::record::Decision;
use om_sched::replay::{replay, verify};
use om_sched::{
    InputEvent, Output, PrefixIndex, Request, RequestSampling, SchedulerConfig, SchedulerCore,
    StepPlan,
};
use std::collections::{BTreeMap, BTreeSet};

fn rv(seq_id: u64, computed: u32, times_preempted: u32, steps: u32) -> RunView {
    RunView {
        seq_id,
        pages_held: computed.div_ceil(4),
        generated: 0,
        times_preempted,
        computed,
        steps,
        class: 0,
    }
}

/// D4 re-admission guard on `FcfsReuse::preempt`: a re-admitted victim
/// (`times_preempted > 0`, `steps < 8`) must not preempt another running
/// sequence while the step already holds one (`!step_empty`). When the step is
/// empty (`step_empty`), it may still preempt so the core cannot stall.
#[test]
fn fcfs_reuse_readmitted_victim_does_not_preempt_in_turn() {
    let candidates = [rv(1, 60, 0, 10), rv(2, 12, 0, 2)];
    let ask = |grower: RunView, step_empty: bool| {
        FcfsReuse.preempt(&PreemptView {
            growing: grower.seq_id,
            candidates: &candidates,
            grower,
            step_empty,
        })
    };
    // Re-admitted victim within its protection window (steps 0..8): guarded
    // whenever the step already holds another sequence.
    assert_eq!(ask(rv(3, 8, 1, 0), false), None);
    assert_eq!(ask(rv(3, 8, 1, 7), false), None);
    assert_eq!(ask(rv(3, 8, 2, 3), false), None);
    // Escape hatch: if the step is empty, preemption is allowed to avoid stall.
    assert_eq!(ask(rv(3, 8, 1, 0), true), Some(1));
    assert_eq!(ask(rv(3, 8, 1, 7), true), Some(1));
    // Once the protection window expires (steps >= 8) or never preempted, the
    // normal lowest expected_loss rule applies.
    assert_eq!(ask(rv(3, 8, 1, 8), false), Some(1));
    assert_eq!(ask(rv(3, 8, 0, 0), false), Some(1));
}

/// D4 whole-recompute admission on `FcfsReuse::admission`: while any sequence
/// runs, a requeued victim is held until `pages_free >= prompt_pages` so it
/// does not re-enter half-fit and immediately trigger cascading preemption.
#[test]
fn fcfs_reuse_holds_requeued_victim_until_whole_recompute_fits() {
    let view = |requeued: bool, running: u32, pages_free: u32| AdmissionView {
        request: 2,
        pages_needed: 2,
        pages_free,
        snapshots_needed: 0,
        snapshots_free: 0,
        hit_tokens: 0,
        running,
        max_running: 3,
        class: 0,
        position: 0,
        requeued,
        prompt_pages: 6,
    };
    assert_eq!(FcfsReuse.admission(&view(true, 1, 5)), Admission::Hold);
    assert_eq!(FcfsReuse.admission(&view(true, 1, 6)), Admission::Admit);
    assert_eq!(FcfsReuse.admission(&view(true, 1, 7)), Admission::Admit);
    // Escape when nothing runs (no stall) and normal behavior when not requeued.
    for v in [view(true, 0, 5), view(false, 1, 5), view(true, 1, 1)] {
        assert_eq!(FcfsReuse.admission(&v), FcfsLazyLru.admission(&v));
    }
    assert!(REUSE_RULES.contains("re-admission guard"));
}

fn p1_config() -> SchedulerConfig {
    SchedulerConfig {
        page_tokens: 4,
        page_count: 24,
        snapshot_count: 0,
        vocab_size: 1024,
        has_recurrent: false,
        mode: Mode::Deterministic,
        max_running: 3,
        max_seqs_per_step: 3,
        token_budget: 16,
        prefill_chunk: 8,
        prefix_cache: false,
        max_waiting: 64,
        spill_snapshots: false,
        prefix_index: PrefixIndex::Pages,
        checkpoint_stride: None,
        prompt_end_states: false,
        piece_tokens: None,
        resume_value: false,
        byte_budget: None,
    }
}

fn prompt(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32)
        .map(|i| ((seed * 131 + i * 17) % 900) + 1)
        .collect()
}

fn request(id: u64, prompt: Vec<u32>, max_new_tokens: u32) -> Request {
    Request {
        id,
        prompt,
        max_new_tokens,
        sampling: RequestSampling::Greedy,
        stop_tokens: Vec::new(),
        cache_salt: Vec::new(),
        deadline: None,
        lane: Lane::interactive(),
    }
}

fn p1_long_first() -> Vec<Request> {
    std::iter::once(request(1, prompt(1, 60), 24))
        .chain((2..=6).map(|id| request(id, prompt(id as u32, 12), 12)))
        .collect()
}

fn pool(c: &SchedulerConfig) -> (Vec<PageRef>, Vec<SnapRef>) {
    (
        (0..c.page_count)
            .map(|i| PageRef {
                index: i,
                generation: 1,
            })
            .collect(),
        (0..c.snapshot_count)
            .map(|i| SnapRef {
                index: i,
                generation: 1,
            })
            .collect(),
    )
}

/// Deterministic token answer from the step plan itself (pure state-machine
/// input data, identical to `machine::support::scripted_answers`).
fn step_answer(plan: &StepPlan) -> StepResult {
    let answers: Vec<(u64, i32, Vec<u32>)> = plan
        .seqs()
        .iter()
        .map(|s| {
            let last = u64::from(s.context_len + s.query_len - 1);
            let tok = ((s.seq_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ last.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                % 900
                + 1) as u32;
            (s.seq_id, RT_OK, vec![tok])
        })
        .collect();
    StepResult::from_answers(plan.plan_id(), &answers)
}

/// End-to-end state-machine test on the P1 workload under `FcfsReuse`:
/// 1. Every request completes with exact deterministic tokens.
/// 2. No previously preempted victim triggers a cascading preemption while
///    within its re-admission protection window.
/// 3. The decision log replays bit-for-bit (`G-DET`).
#[test]
fn fcfs_reuse_p1_no_cascading_readmitted_preemption_and_bit_exact_replay() {
    let cfg = p1_config();
    let (pages, snaps) = pool(&cfg);
    let (mut core, opened) = SchedulerCore::open(cfg, pages, snaps, Box::new(FcfsReuse)).unwrap();
    let mut in_log = InputLog::new();
    let mut dec_log = DecisionLog::new();
    in_log.push(opened.input).unwrap();
    for d in opened.decisions {
        dec_log.push(d).unwrap();
    }

    for r in p1_long_first() {
        let a = core.apply(InputEvent::Submit(r));
        in_log.push(a.input).unwrap();
        for d in a.decisions {
            dec_log.push(d).unwrap();
        }
        assert!(matches!(a.output, Output::Queued));
    }

    let mut completed = BTreeMap::new();
    let mut steps = 0u64;
    while !core.is_idle() {
        let a = core.apply(InputEvent::RequestStep);
        in_log.push(a.input).unwrap();
        for d in a.decisions {
            dec_log.push(d).unwrap();
        }
        match a.output {
            Output::Plan { plan, finished } => {
                for c in finished {
                    completed.insert(c.id, c.tokens);
                }
                let res = step_answer(&plan);
                let a = core.apply(InputEvent::StepResult(res));
                in_log.push(a.input).unwrap();
                for d in a.decisions {
                    dec_log.push(d).unwrap();
                }
                if let Output::Stepped { finished } = a.output {
                    for c in finished {
                        completed.insert(c.id, c.tokens);
                    }
                } else {
                    panic!("unexpected output after StepResult: {:?}", a.output);
                }
                steps += 1;
            }
            Output::NoPlan { reason, .. } => {
                panic!("unexpected NoPlan at step {steps}: {reason:?}")
            }
            other => panic!("unexpected output after RequestStep: {other:?}"),
        }
        core.check_conservation().unwrap();
    }

    assert_eq!(completed.len(), 6, "all 6 P1 requests must complete");

    // Walk the decision log to track every preemption and re-admission:
    // a sequence that was previously preempted must not preempt another
    // running sequence while within 8 steps of its re-admission.
    let mut preempted_before: BTreeSet<u64> = BTreeSet::new();
    let mut steps_since_admit: BTreeMap<u64, u32> = BTreeMap::new();
    let mut victim_counts: BTreeMap<u64, u32> = BTreeMap::new();
    let mut plan_seqs: BTreeMap<u64, Vec<u64>> = BTreeMap::new();

    for r in dec_log.receipts() {
        match &r.body().decision {
            Decision::Admitted { request, .. } => {
                steps_since_admit.insert(*request, 0);
            }
            Decision::Preempted {
                victim, for_seq, ..
            } => {
                if preempted_before.contains(for_seq) {
                    let s = steps_since_admit.get(for_seq).copied().unwrap_or(0);
                    assert!(
                        s >= 8,
                        "cascading preemption: re-admitted victim {for_seq} (steps={s} < 8) preempted {victim}"
                    );
                }
                preempted_before.insert(*victim);
                *victim_counts.entry(*victim).or_default() += 1;
            }
            Decision::Planned {
                plan_id, entries, ..
            } => {
                plan_seqs.insert(*plan_id, entries.iter().map(|e| e.seq_id).collect());
            }
            Decision::StepApplied { plan_id, .. } => {
                if let Some(seqs) = plan_seqs.remove(plan_id) {
                    for id in seqs {
                        if let Some(s) = steps_since_admit.get_mut(&id) {
                            *s += 1;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let worst_victim = victim_counts.values().copied().max().unwrap_or(0);
    assert!(
        worst_victim <= 2,
        "long request / worst victim preempted {worst_victim} times (> 2): {victim_counts:?}"
    );
    assert!(
        steps <= 56,
        "P1 steps {steps} exceeded 56 (H-SC-1 step bound)"
    );

    // Bit-exact replay verification (G-DET).
    let replayed = replay(&in_log, Box::new(FcfsReuse)).unwrap();
    assert_eq!(replayed.decisions.encode(), dec_log.encode());
    verify(&in_log, &dec_log, Box::new(FcfsReuse)).unwrap();
    assert_ne!(policy_digest(&FcfsReuse), policy_digest(&FcfsLazyLru));
}
