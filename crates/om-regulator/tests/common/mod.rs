//! Shared helpers of the regulator tests: the fixed-seed generator, policies,
//! and a generator of valid random event streams.
//!
//! Every sweep is driven by [`Rng`], a splitmix64 stream written here (no
//! `rand`, no clock). The seed of each sweep is a literal in the test that
//! uses it; the seeds used are 0x5EED_0001 upward, one per sweep, and run `k`
//! of a sweep uses `seed + k`.
//!
//! Provenance: written in this repository (first added in commit d3adf79,
//! 2026-12-13, "Regulator: typed events, sealed chained receipts, replay,
//! free-energy verdict").
#![allow(dead_code)]

use om_ir::digest::Digest32;
use om_ir::q32::Q32_31;
use om_regulator::ir::regulator::{
    Bases, Calibration, Decision, DecisionPoint, Mode, PlanAction, PlanCost, PlanOption, Policy,
    PolicyVersion, ProposerKey, SeqId, Subject, ThrottleRule, Weights,
};
use om_regulator::{Regulator, RegulatorLog};
use std::collections::BTreeMap;

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

pub fn key(n: u8) -> ProposerKey {
    ProposerKey([n; 32])
}

/// A non-zero digest named by `n`.
pub fn dig(n: u64) -> Digest32 {
    let mut d = [0u8; 32];
    d[..8].copy_from_slice(&(n + 1).to_le_bytes());
    Digest32(d)
}

pub fn weights() -> Weights {
    Weights::new(
        Q32_31::ONE,
        Q32_31(1 << 16),
        Q32_31(1 << 8),
        Q32_31(1 << 22),
    )
    .unwrap()
}

pub fn policy(mode: Mode, rule: ThrottleRule) -> Policy {
    policy_with(mode, rule, weights(), 16, 4, 10_000)
}

pub fn policy_with(
    mode: Mode,
    rule: ThrottleRule,
    w: Weights,
    l_base: u8,
    lanes_base: u8,
    max_entries: u32,
) -> Policy {
    Policy::new(
        PolicyVersion(7),
        Bases::new(l_base, lanes_base).unwrap(),
        mode,
        rule,
        max_entries,
        Calibration::Uncalibrated {
            value: Q32_31(214_748_365),
        },
        Calibration::Uncalibrated { value: w },
    )
    .unwrap()
}

pub fn cost(rng: &mut Rng) -> PlanCost {
    PlanCost {
        expected_tokens: rng.below(1000),
        expected_micros: rng.below(100_000),
        pages: rng.below(64) as u32,
        predicted_error: Q32_31(rng.below(1 << 31) as i64),
        info_gain: None,
        expected_accepted: None,
    }
}

/// A valid random decision at `point`: 1 to 6 distinct options.
pub fn decision(rng: &mut Rng, point: DecisionPoint) -> Decision {
    let n = 1 + rng.below(6) as usize;
    let mut options: Vec<PlanOption> = Vec::new();
    let mut tries = 0;
    while options.len() < n && tries < 100 {
        tries += 1;
        let action = match point {
            DecisionPoint::Admission => PlanAction::Admit {
                requests: rng.below(64) as u16,
            },
            DecisionPoint::StepBudget => PlanAction::StepBudget {
                tokens: 1 + rng.below(4096) as u32,
            },
            DecisionPoint::PageResidency => PlanAction::Pages {
                keep: rng.below(128) as u32,
                spill: rng.below(128) as u32,
            },
            DecisionPoint::Speculation => PlanAction::Speculate {
                draft_len: rng.below(17) as u8,
                lanes: rng.below(5) as u8,
            },
            DecisionPoint::ContextReset => PlanAction::Reset {
                reset: rng.below(2) == 1,
            },
            DecisionPoint::RecallCount => PlanAction::Recall {
                count: rng.below(64) as u16,
            },
            DecisionPoint::Nudge => PlanAction::Nudge {
                nudge: rng.below(2) == 1,
            },
            DecisionPoint::ResetTrigger => PlanAction::Trigger {
                permille: 1 + rng.below(1000) as u16,
            },
        };
        if options.iter().any(|o| o.action() == action) {
            continue;
        }
        options.push(PlanOption::new(action, cost(rng)).unwrap());
    }
    let default = rng.below(options.len() as u64) as usize;
    Decision::new(point, &options, default).unwrap()
}

pub const POINTS: [DecisionPoint; 4] = [
    DecisionPoint::Admission,
    DecisionPoint::StepBudget,
    DecisionPoint::PageResidency,
    DecisionPoint::Speculation,
];

/// A live regulator and its log after `events` random valid events.
pub struct Run {
    pub reg: Regulator,
    pub log: RegulatorLog,
    /// seq -> its keys.
    pub live: BTreeMap<u64, Vec<ProposerKey>>,
    pub kinds: [usize; 5],
}

/// Generates and runs `events` valid random events: admit, observe (engine
/// counts including zero and invalid ones, which are skips), observe
/// (verifier), skip, release and decide. Every receipt is appended to the
/// log. Releases are common, and sequence ids are reused after release.
pub fn random_run(policy: om_regulator::ir::regulator::Policy, seed: u64, events: usize) -> Run {
    let mut rng = Rng(seed);
    let mut reg = Regulator::new(policy);
    let mut log = RegulatorLog::new(policy);
    let mut live: BTreeMap<u64, Vec<ProposerKey>> = BTreeMap::new();
    let mut kinds = [0usize; 5];
    let mut counter = 0u64;
    for _ in 0..events {
        counter += 1;
        let op = rng.below(100);
        let pick =
            |rng: &mut Rng, live: &BTreeMap<u64, Vec<ProposerKey>>| -> Option<(u64, ProposerKey)> {
                if live.is_empty() {
                    return None;
                }
                let i = rng.below(live.len() as u64) as usize;
                let (seq, keys) = live.iter().nth(i).unwrap();
                Some((*seq, keys[rng.below(keys.len() as u64) as usize]))
            };
        let receipt = if op < 14 || live.is_empty() {
            let seq = rng.below(24);
            if live.contains_key(&seq) {
                continue;
            }
            let mask = 1 + rng.below(31) as u8;
            let keys: Vec<ProposerKey> = (0..5).filter(|b| mask & (1 << b) != 0).map(key).collect();
            live.insert(seq, keys.clone());
            kinds[0] += 1;
            reg.admit(SeqId(seq), &keys).unwrap()
        } else if op < 58 {
            let (seq, k) = pick(&mut rng, &live).unwrap();
            let d = rng.below(18) as u32;
            let a = rng.below(u64::from(d) + 2) as u32;
            match reg.observe_engine(SeqId(seq), k, d, a, dig(counter)) {
                Ok(r) => {
                    kinds[1] += 1;
                    r
                }
                // P-S refuses an exponent exp_neg cannot represent. The
                // stream goes on; the refusal mints nothing.
                Err(e) if e.to_string().contains("regulator.retired") => continue,
                Err(e) => panic!("a valid observation was refused: {e}"),
            }
        } else if op < 66 {
            let (seq, k) = pick(&mut rng, &live).unwrap();
            let verdict = if rng.below(2) == 0 {
                om_regulator::ir::regulator::VerifierVerdict::Pass
            } else {
                om_regulator::ir::regulator::VerifierVerdict::Fail
            };
            let src = om_regulator::ir::regulator::ObservationSource::VerifierReceipt(
                om_regulator::ir::regulator::VerifierReceipt::new(dig(counter), verdict).unwrap(),
            );
            match reg.observe(SeqId(seq), k, src) {
                Ok(r) => {
                    kinds[1] += 1;
                    r
                }
                Err(e) if e.to_string().contains("regulator.retired") => continue,
                Err(e) => panic!("a valid observation was refused: {e}"),
            }
        } else if op < 70 {
            let (seq, k) = pick(&mut rng, &live).unwrap();
            kinds[2] += 1;
            reg.skip(
                SeqId(seq),
                k,
                om_regulator::ir::regulator::SkipReason::Cancelled,
            )
            .unwrap()
        } else if op < 84 {
            let seqs: Vec<u64> = live.keys().copied().collect();
            let seq = seqs[rng.below(seqs.len() as u64) as usize];
            live.remove(&seq);
            kinds[3] += 1;
            reg.release(SeqId(seq)).unwrap()
        } else {
            let point = POINTS[rng.below(4) as usize];
            let d = decision(&mut rng, point);
            let subject = match pick(&mut rng, &live) {
                Some((seq, k)) => Subject::Stream {
                    seq: SeqId(seq),
                    key: k,
                },
                None => Subject::Engine,
            };
            if point == DecisionPoint::Speculation && subject == Subject::Engine {
                continue;
            }
            kinds[4] += 1;
            match reg.decide(subject, &d) {
                Ok(om_regulator::Decided {
                    receipt: Some(r), ..
                }) => r,
                Ok(_) => continue, // Off writes none
                // Acting with every option throttled away is a refusal that
                // mints nothing; the stream goes on.
                Err(e) if e.to_string().contains("no option is admissible") => continue,
                Err(e) => panic!("a valid decision was refused: {e}"),
            }
        };
        log.append(receipt).unwrap();
    }
    Run {
        reg,
        log,
        live,
        kinds,
    }
}
