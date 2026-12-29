//! Gate G-REG-3: observe, skip and decide allocate nothing on the heap after
//! admit. This is its own test binary because it installs a counting global
//! allocator; that needs `unsafe impl GlobalAlloc`, which the library itself
//! forbids (`#![forbid(unsafe_code)]` in lib.rs). The impl only forwards to
//! the system allocator and bumps a per-thread counter.
//!
//! The counter is per thread, so the test harness's own threads cannot add to
//! it, and counting stops nothing: frees are not counted, allocations and
//! reallocations are.
//!
//! Provenance: written in this repository (first added in commit d3adf79,
//! 2026-12-13, "Regulator: typed events, sealed chained receipts, replay,
//! free-energy verdict").
#![allow(unsafe_code)]

mod common;

use common::*;
use om_ir::q32::Q32_31;
use om_regulator::ir::regulator::{
    Decision, DecisionPoint, Mode, ObservationSource, PlanAction, PlanCost, PlanOption, SeqId,
    SkipReason, Subject, ThrottleRule, VerifierReceipt, VerifierVerdict,
};
use om_regulator::learning::Learning;
use om_regulator::Regulator;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

fn bump() {
    let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
}

fn allocations() -> u64 {
    ALLOCS.with(Cell::get)
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        bump();
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        bump();
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        bump();
        System.realloc(ptr, layout, new_size)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

fn plan(action: PlanAction, tokens: u64, error: i64) -> PlanOption {
    PlanOption::new(
        action,
        PlanCost {
            expected_tokens: tokens,
            expected_micros: tokens * 10,
            pages: 1,
            predicted_error: Q32_31(error),
            info_gain: None,
            expected_accepted: None,
        },
    )
    .unwrap()
}

/// One decision per point; every speculation option is within the smallest cap
/// (1, 1) so Acting is never refused, because a refusal formats a string.
fn decisions() -> Vec<Decision> {
    vec![
        Decision::new(
            DecisionPoint::Admission,
            &[
                plan(PlanAction::Admit { requests: 0 }, 1, 5),
                plan(PlanAction::Admit { requests: 8 }, 4, 1),
                plan(PlanAction::Admit { requests: 32 }, 9, 0),
            ],
            0,
        )
        .unwrap(),
        Decision::new(
            DecisionPoint::StepBudget,
            &[
                plan(PlanAction::StepBudget { tokens: 64 }, 64, 3),
                plan(PlanAction::StepBudget { tokens: 512 }, 512, 1),
            ],
            1,
        )
        .unwrap(),
        Decision::new(
            DecisionPoint::PageResidency,
            &[
                plan(PlanAction::Pages { keep: 8, spill: 0 }, 2, 0),
                plan(PlanAction::Pages { keep: 2, spill: 6 }, 9, 2),
            ],
            0,
        )
        .unwrap(),
        Decision::new(
            DecisionPoint::Speculation,
            &[
                plan(
                    PlanAction::Speculate {
                        draft_len: 1,
                        lanes: 1,
                    },
                    3,
                    4,
                ),
                plan(
                    PlanAction::Speculate {
                        draft_len: 1,
                        lanes: 1,
                    },
                    3,
                    4,
                ),
            ][..1],
            0,
        )
        .unwrap(),
    ]
}

#[test]
fn the_counter_counts() {
    // A control: the same measurement sees a Vec and a Box, so a zero below
    // means zero and not a broken counter.
    let before = allocations();
    let v: Vec<u8> = Vec::with_capacity(64);
    let b = Box::new(7u64);
    let after = allocations();
    assert!(after - before >= 2, "{} allocations seen", after - before);
    drop((v, b));
}

#[test]
fn observe_skip_and_decide_allocate_nothing_after_admit_in_every_mode() {
    for mode in [Mode::Off, Mode::Shadow, Mode::Acting] {
        // Packet J-11: with history too (the fourth pass), where every
        // candidate is stepped and Release writes the population.
        for (rule, learning) in [
            (ThrottleRule::StrainedBand, Learning::Withheld),
            (ThrottleRule::Proportional, Learning::Withheld),
            (ThrottleRule::Proportional, Learning::Select),
        ] {
            let mut reg = Regulator::with_learning(
                policy(mode, rule),
                learning,
                &std::collections::BTreeMap::new(),
            )
            .unwrap();
            let keys = [key(1), key(2), key(3)];
            // Admit is where entries are allocated, and it does allocate.
            let before_admit = allocations();
            for s in 0..16 {
                reg.admit(SeqId(s), &keys).unwrap();
            }
            assert!(
                allocations() > before_admit,
                "admit must be the allocation point"
            );

            let decs = decisions();
            let verifier: Vec<ObservationSource> = (0..8)
                .map(|i| {
                    ObservationSource::VerifierReceipt(
                        VerifierReceipt::new(
                            dig(i),
                            if i % 2 == 0 {
                                VerifierVerdict::Pass
                            } else {
                                VerifierVerdict::Fail
                            },
                        )
                        .unwrap(),
                    )
                })
                .collect();
            let digests: Vec<_> = (0..64).map(dig).collect();

            // Everything is prepared; count only the calls below.
            let mut sink = 0u64;
            let before = allocations();
            for i in 0..20_000u64 {
                let seq = SeqId(i % 16);
                let k = keys[(i % 3) as usize];
                let r = match i % 5 {
                    0 | 1 => reg
                        .observe_engine(seq, k, 4, (i % 5) as u32, digests[(i % 64) as usize])
                        .unwrap(),
                    2 => reg.observe(seq, k, verifier[(i % 8) as usize]).unwrap(),
                    3 => reg.skip(seq, k, SkipReason::Cancelled).unwrap(),
                    _ => reg
                        .observe_engine(seq, k, 0, 0, digests[(i % 64) as usize])
                        .unwrap(),
                };
                sink = sink.wrapping_add(u64::from(r.digest().0[0]));
                let d = &decs[(i % 4) as usize];
                let subject = if d.point() == DecisionPoint::Speculation {
                    Subject::Stream { seq, key: k }
                } else {
                    Subject::Engine
                };
                let out = reg.decide(subject, d).unwrap();
                sink = sink.wrapping_add(out.verdict.chosen() as u64);
                if let Some(r) = out.receipt {
                    sink = sink.wrapping_add(u64::from(r.digest().0[1]));
                }
            }
            let used = allocations() - before;
            assert_eq!(
                used, 0,
                "{mode:?}/{rule:?}/{learning:?}: {used} heap allocations in 20,000 event pairs (sink {sink})"
            );
            // The calls did work.
            if mode == Mode::Off {
                assert_eq!(reg.next_seq(), 16 + 20_000);
            } else {
                assert_eq!(reg.next_seq(), 16 + 40_000);
            }

            // Release frees, and allocates nothing either.
            let before = allocations();
            for s in 0..16 {
                reg.release(SeqId(s)).unwrap();
            }
            assert_eq!(allocations() - before, 0, "release allocated");
            assert_eq!(reg.live_entries(), 0);
        }
    }
}

/// The cycle check of a hold reads the last tokens where they are: it once
/// copied everything emitted at every step (crate audit).
#[test]
fn a_hold_trigger_copies_nothing_emitted() {
    use om_regulator::hold::{trigger, HoldParams, StepInput};
    let params = HoldParams::new(4, 4, 3, Q32_31(1 << 20), Q32_31(1 << 31), 2).unwrap();
    let emitted: Vec<u32> = (0..10_000).collect();
    let input = StepInput {
        verified: 7,
        stored: Some(1),
        options: Vec::new(),
    };
    let before = allocations();
    let found = trigger(&params, &emitted, &input);
    assert_eq!(allocations() - before, 0);
    assert_eq!(found, None);
}
