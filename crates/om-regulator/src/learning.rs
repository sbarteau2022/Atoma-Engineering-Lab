//! The regulator's update rule: what one stream's outcomes teach the next.
//!
//! Provenance: written in this repository (packet J-11, ONE_MIND.md §3.6.3,
//! 2026-12-23; preregistration PR-REG-LEARN-1). The literature it follows is
//! cited there: Friston et al. 2016 and Da Costa et al. 2020 (learning as the
//! slow-clock update of the generative model's parameters), Kulhavý and
//! Zarrop 1993 and Ibrahim and Chen 2000 (the tempered prior), Dawid 1984
//! (model choice by accumulated one-step surprise). Frontier: FRONTIER.md
//! LIT-A-SPEC-62 to 66.
//!
//! What the build had. One [`AcceptanceBelief`] per (sequence, key), started
//! at `Beta(1, 1)` and dropped at Release. Nothing a stream learned reached
//! the next one, and the prior and the leak were constants.
//!
//! What this adds, all of it a pure function of the Admit, Observe and
//! Release events in log order, so replay rebuilds it:
//!
//! - U1. A [`Population`] belief per proposer key that Release does not
//!   drop. At the Release of a stream it leaks once toward `Beta(1, 1)`
//!   (keeping [`KEEP`]) and takes the stream's raw counts, which are none
//!   for a stream that never drafted.
//! - U2. A new stream's starting belief, which is also the point its own
//!   leak pulls toward, is the population tempered to at most `carry`
//!   pseudo-counts ([`Population::tempered`]). `carry = 0` is `Beta(1, 1)`.
//! - U3. A [`Candidate`] is a (`carry`, `leak`) pair. Every candidate keeps
//!   its own belief of the stream and is stepped on every Observe. Its
//!   one-step surprise `−ln P(N)` under the belief before the step, the
//!   variational free energy of that step at its minimum, is summed per key
//!   in the [`Accumulated`] form the predictors already use. The candidate
//!   with the least sum is the one the decision reads
//!   ([`KeyLearning::acting`]); ties go to the lower index, and index 0 is
//!   [`TODAY`], the build as it was.
//!
//! [`Learning::Withheld`] holds the set to [`TODAY`] alone. That is the
//! regulator before this packet, state for state, and the default.
//!
//! Not here: cost. The regulator learns no cost (§3.6.3 U4).

use crate::belief::{AcceptanceBelief, BeliefRefusal, KEEP, PRIOR};
use crate::holding::{RHO_FAST, RHO_SLOW};
use crate::regulator::Accumulated;
use om_ir::q32::Q32_31;

/// One model of how a stream starts and how fast it forgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    /// The most pseudo-counts of the population a new stream starts with.
    pub carry: u32,
    /// The stream's leak `ρ` per drafted step; it keeps `1 − ρ`.
    pub leak: Q32_31,
}

/// The build before this packet: nothing carried, the slow valve's leak.
pub const TODAY: Candidate = Candidate {
    carry: 0,
    leak: RHO_SLOW,
};

/// How many candidates there are.
pub const CANDIDATES: usize = 12;

/// The declared set (§3.6.3 U3): carry 0, 4, 16, 64 by leak 0.02, 0 and
/// 0.10 (the owner's two valves and no leak). [`TODAY`] is first, so every
/// tie keeps it; after it, the lower carry.
pub const SET: [Candidate; CANDIDATES] = {
    let carries = [0u32, 4, 16, 64];
    let leaks = [RHO_SLOW, Q32_31::ZERO, RHO_FAST];
    let mut out = [TODAY; CANDIDATES];
    let mut i = 0;
    while i < CANDIDATES {
        out[i] = Candidate {
            carry: carries[i / 3],
            leak: leaks[i % 3],
        };
        i += 1;
    }
    out
};

/// Whether history is used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Learning {
    /// Only [`TODAY`]: every stream starts at `Beta(1, 1)`. The default.
    #[default]
    Withheld,
    /// The whole [`SET`], chosen by accumulated surprise.
    Select,
}

impl Learning {
    /// The candidates in force, [`TODAY`] first.
    pub fn candidates(self) -> &'static [Candidate] {
        match self {
            Learning::Withheld => &SET[..1],
            Learning::Select => &SET,
        }
    }
}

/// U1. `Beta(α, β)` over a proposer key's acceptance, across its streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Population {
    alpha: Q32_31,
    beta: Q32_31,
    streams: u64,
}

impl Default for Population {
    fn default() -> Self {
        Population {
            alpha: PRIOR,
            beta: PRIOR,
            streams: 0,
        }
    }
}

/// `round(x · keep)` of the part above the prior, half away from zero.
fn leak_once(x: Q32_31) -> i64 {
    let gap = i128::from(x.0 - PRIOR.0) * i128::from(KEEP.0);
    PRIOR.0 + ((gap + (1i128 << 30)) >> 31) as i64
}

impl Population {
    pub fn alpha(&self) -> Q32_31 {
        self.alpha
    }
    pub fn beta(&self) -> Q32_31 {
        self.beta
    }
    /// Streams absorbed.
    pub fn streams(&self) -> u64 {
        self.streams
    }

    /// U1. One finished stream: leak once toward `Beta(1, 1)`, then add its
    /// accepted tokens and its rejections (none, if it never drafted). Refuses a count that
    /// does not fit, before any state changes.
    pub fn absorb(&mut self, successes: u64, failures: u64) -> Result<(), BeliefRefusal> {
        let raw = |n: u64, term: &'static str| -> Result<i64, BeliefRefusal> {
            i64::try_from(n)
                .ok()
                .and_then(|v| v.checked_mul(Q32_31::ONE.0))
                .ok_or(BeliefRefusal::Overflow { term })
        };
        let alpha = leak_once(self.alpha)
            .checked_add(raw(successes, "population alpha")?)
            .ok_or(BeliefRefusal::Overflow {
                term: "population alpha",
            })?;
        let beta = leak_once(self.beta)
            .checked_add(raw(failures, "population beta")?)
            .ok_or(BeliefRefusal::Overflow {
                term: "population beta",
            })?;
        self.alpha = Q32_31(alpha);
        self.beta = Q32_31(beta);
        self.streams += 1;
        Ok(())
    }

    /// U2. The population tempered to at most `carry` pseudo-counts: the
    /// geometric mixture with `Beta(1, 1)`, `1 + τ(α − 1)` with
    /// `τ = min(1, carry / (α + β − 2))`. `carry = 0` is `Beta(1, 1)`.
    pub fn tempered(&self, carry: u32) -> (Q32_31, Q32_31) {
        let above = |x: Q32_31| i128::from(x.0 - PRIOR.0);
        let total = above(self.alpha) + above(self.beta);
        let cap = i128::from(carry) << 31;
        if total <= cap {
            return (self.alpha, self.beta);
        }
        // total > cap ≥ 0, so total > 0 and each share is below `cap`.
        let part = |x: Q32_31| Q32_31(PRIOR.0 + ((above(x) * cap + total / 2) / total) as i64);
        (part(self.alpha), part(self.beta))
    }
}

/// What a proposer key has learned: its population belief and each
/// candidate's accumulated surprise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeyLearning {
    population: Population,
    sums: [Accumulated; CANDIDATES],
}

impl KeyLearning {
    pub fn population(&self) -> &Population {
        &self.population
    }

    /// What candidate `index` of [`SET`] has accumulated.
    pub fn accumulated(&self, index: usize) -> Accumulated {
        self.sums[index]
    }

    /// U3. The index of the candidate with the least accumulated surprise
    /// among those `learning` puts in force; ties to the lower index.
    pub fn acting(&self, learning: Learning) -> usize {
        let mut best = 0;
        for i in 1..learning.candidates().len() {
            if self.sums[i].key() < self.sums[best].key() {
                best = i;
            }
        }
        best
    }

    /// Audit R15, finding F1. Every candidate `learning` puts in force has
    /// scored the same steps, so their sums can be compared. A key learned
    /// with history withheld has scored only [`TODAY`]; carried into a run
    /// that selects, the unscored candidates would hold a sum of zero and
    /// the first of them would act on no evidence. Returns the first
    /// candidate that differs, its count and [`TODAY`]'s.
    pub fn uneven(&self, learning: Learning) -> Option<(usize, u64, u64)> {
        let first = self.sums[0].scored;
        (1..learning.candidates().len())
            .find(|&i| self.sums[i].scored != first)
            .map(|i| (i, self.sums[i].scored, first))
    }
}

/// One live stream's side of the rule: each candidate's belief of it, where
/// each started, and its raw counts for the population.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamLearning {
    /// The candidates in force when the stream was opened (audit R15, F3:
    /// a stream is stepped with the set it was opened with, and no caller
    /// can hand it a slice longer than [`SET`]).
    learning: Learning,
    anchors: [(Q32_31, Q32_31); CANDIDATES],
    beliefs: [AcceptanceBelief; CANDIDATES],
    successes: u64,
    failures: u64,
}

impl StreamLearning {
    /// U2. A stream admitted now, under what its key has learned.
    pub fn open(key: &KeyLearning, learning: Learning) -> Result<StreamLearning, BeliefRefusal> {
        let mut anchors = [(PRIOR, PRIOR); CANDIDATES];
        let mut beliefs = [AcceptanceBelief::prior(); CANDIDATES];
        for (i, c) in learning.candidates().iter().enumerate() {
            anchors[i] = key.population.tempered(c.carry);
            beliefs[i] = AcceptanceBelief::starting_at(anchors[i].0, anchors[i].1)?;
        }
        Ok(StreamLearning {
            learning,
            anchors,
            beliefs,
            successes: 0,
            failures: 0,
        })
    }

    /// Candidate `index`'s belief of this stream.
    pub fn belief(&self, index: usize) -> &AcceptanceBelief {
        &self.beliefs[index]
    }

    /// U3. One drafted step: every candidate is scored on it under the
    /// belief it held before the step, then stepped. A predictive that
    /// rounds to zero is an infinite surprise and is counted, not summed.
    /// A step that drafts nothing is no trial and changes nothing. Works on
    /// copies: a refusal leaves `self` and `key` as they were.
    pub fn observe(
        &mut self,
        key: &mut KeyLearning,
        drafted: u8,
        accepted: u8,
    ) -> Result<(), BeliefRefusal> {
        if drafted == 0 {
            return self.beliefs[0].surprise(drafted, accepted).map(|_| ());
        }
        let mut next = *self;
        let mut sums = key.sums;
        for (i, c) in self.learning.candidates().iter().enumerate() {
            let sum = &mut sums[i];
            sum.scored += 1;
            match next.beliefs[i].surprise(drafted, accepted) {
                Ok(nats) => sum.nats_raw += i128::from(nats.0),
                Err(BeliefRefusal::Ln { .. }) => sum.out_of_range += 1,
                Err(other) => return Err(other),
            }
            let keep = Q32_31(Q32_31::ONE.0 - c.leak.0);
            next.beliefs[i].observe_toward(next.anchors[i], keep, drafted, accepted)?;
        }
        next.successes += u64::from(accepted);
        next.failures += u64::from(accepted < drafted);
        *self = next;
        key.sums = sums;
        Ok(())
    }

    /// U1. The stream ends: the population leaks once and takes the
    /// stream's counts. A stream that never drafted adds no count and still
    /// moves the clock: the lane's knowledge is one stream older. This is
    /// what lets a lane the regulator stopped drafting on be tried again:
    /// with no new trial the population relaxes to `Beta(1, 1)` at the leak's
    /// rate (stabilised forgetting with no data), the carried prior weakens
    /// with it, and the information term of the objective returns.
    pub fn close(&self, key: &mut KeyLearning) -> Result<(), BeliefRefusal> {
        key.population.absorb(self.successes, self.failures)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(x: f64) -> Q32_31 {
        Q32_31((x * 2f64.powi(31)).round() as i64)
    }

    #[test]
    fn today_is_first_and_the_set_is_the_declared_grid() {
        assert_eq!(SET[0], TODAY);
        assert_eq!(Learning::default().candidates(), &[TODAY]);
        assert_eq!(Learning::Select.candidates().len(), 12);
        let carries: Vec<u32> = SET.iter().map(|c| c.carry).collect();
        assert_eq!(carries, [0, 0, 0, 4, 4, 4, 16, 16, 16, 64, 64, 64]);
        for c in SET.chunks(3) {
            assert_eq!(
                [c[0].leak, c[1].leak, c[2].leak],
                [RHO_SLOW, Q32_31::ZERO, RHO_FAST]
            );
        }
    }

    #[test]
    fn carry_zero_is_the_uniform_prior_and_a_small_population_is_carried_whole() {
        let mut p = Population::default();
        p.absorb(30, 10).unwrap();
        assert_eq!((p.alpha(), p.beta()), (q(31.0), q(11.0)));
        assert_eq!(p.tempered(0), (PRIOR, PRIOR));
        assert_eq!(p.tempered(64), (q(31.0), q(11.0)));
        // 40 counts tempered to 16: 1 + 30·16/40 and 1 + 10·16/40.
        assert_eq!(p.tempered(16), (q(13.0), q(5.0)));
        assert_eq!(p.streams(), 1);
    }

    #[test]
    fn the_population_leaks_once_a_stream_and_settles() {
        let mut p = Population::default();
        for _ in 0..2000 {
            p.absorb(8, 2).unwrap();
        }
        // Fixed point of x ← 1 + 0.98(x − 1) + s is 1 + 50 s.
        assert!(
            (p.alpha().to_f64() - 401.0).abs() < 1e-3,
            "{}",
            p.alpha().to_f64()
        );
        assert!((p.beta().to_f64() - 101.0).abs() < 1e-3);
    }

    /// Audit R15 (mutants of leak_once and tempered survived): both round
    /// half up, raw value for raw value. Truncating either is off by one.
    #[test]
    fn the_leak_and_the_tempering_round_half_up_exactly() {
        let mut p = Population::default();
        for s in [1, 2, 0, 1] {
            p.absorb(s, 0).unwrap();
        }
        // x <- 1 + round((x - 1)·keep) + s, worked in integers (Python):
        // the fourth leak is 8_293_564_667.5..., rounded up.
        assert_eq!(p.alpha(), Q32_31(8_293_564_668 + Q32_31::ONE.0));
        let mut p = Population::default();
        p.absorb(7, 3).unwrap();
        // 10 counts tempered to 4: 1 + 7·4/10 and 1 + 3·4/10, the second
        // 2_576_980_377.6 raw, rounded up.
        assert_eq!(
            p.tempered(4),
            (
                Q32_31(Q32_31::ONE.0 + 6_012_954_214),
                Q32_31(Q32_31::ONE.0 + 2_576_980_378)
            )
        );
    }

    /// Audit R15 (mutants of observe survived): a step that is not fully
    /// accepted is one failure for the population, a fully accepted one is
    /// none; and a predictive that rounds to zero is counted as an infinite
    /// surprise, not summed.
    #[test]
    fn only_a_rejection_is_a_failure_and_a_zero_predictive_is_counted() {
        let l = Learning::Select;
        let mut key = KeyLearning::default();
        let mut s = StreamLearning::open(&key, l).unwrap();
        for _ in 0..5 {
            s.observe(&mut key, 4, 4).unwrap();
        }
        s.observe(&mut key, 4, 2).unwrap();
        s.close(&mut key).unwrap();
        // Six steps, one rejection: Beta(1, 1) takes 22 and 1.
        assert_eq!(
            (key.population.alpha(), key.population.beta()),
            (q(23.0), q(2.0))
        );
        // Index 1 counts without a leak: after 1000 rejections at the first
        // token, a full accept of 16 has P = B(17, 1001)/B(1, 1001), far
        // below 2^-31.
        let mut key = KeyLearning::default();
        let mut s = StreamLearning::open(&key, l).unwrap();
        for _ in 0..1000 {
            s.observe(&mut key, 1, 0).unwrap();
        }
        assert_eq!(key.accumulated(1).out_of_range, 0);
        let finite = key.accumulated(1).nats_raw;
        s.observe(&mut key, 16, 16).unwrap();
        let after = key.accumulated(1);
        assert_eq!((after.scored, after.out_of_range), (1001, 1));
        assert_eq!(after.nats_raw, finite, "an infinite surprise is not summed");
    }

    #[test]
    fn a_count_that_does_not_fit_is_refused_and_changes_nothing() {
        let mut p = Population::default();
        let before = p;
        assert_eq!(
            p.absorb(u64::MAX, 0),
            Err(BeliefRefusal::Overflow {
                term: "population alpha"
            })
        );
        assert_eq!(p, before);
    }

    #[test]
    fn withheld_is_the_single_belief_step_for_step() {
        let mut key = KeyLearning::default();
        key.population.absorb(500, 20).unwrap();
        let l = Learning::Withheld;
        let mut s = StreamLearning::open(&key, l).unwrap();
        let mut plain = AcceptanceBelief::prior();
        for i in 0..200u32 {
            let (d, a) = (1 + (i % 7) as u8, (i % 3).min(1 + i % 7) as u8);
            s.observe(&mut key, d, a).unwrap();
            plain.observe(d, a).unwrap();
            assert_eq!(s.belief(key.acting(l)), &plain);
        }
        assert_eq!(key.accumulated(1), Accumulated::default());
    }

    #[test]
    fn a_lane_that_repeats_selects_a_carried_prior() {
        let l = Learning::Select;
        let mut key = KeyLearning::default();
        for _ in 0..40 {
            let mut s = StreamLearning::open(&key, l).unwrap();
            // A poor lane: two steps in three reject the first token.
            for i in 0..9u8 {
                s.observe(&mut key, 3, u8::from(i % 3 == 2)).unwrap();
            }
            s.close(&mut key).unwrap();
        }
        let acting = key.acting(l);
        assert!(SET[acting].carry > 0, "acting={:?}", SET[acting]);
        let fresh = StreamLearning::open(&key, l).unwrap();
        // The carried prior starts near the lane's level, not at one half.
        let mean = fresh.belief(acting).mean().to_f64();
        assert!((mean - 0.5).abs() > 0.05, "mean={mean}");
    }

    #[test]
    fn before_anything_is_scored_and_on_every_tie_today_acts() {
        let l = Learning::Select;
        let key = KeyLearning::default();
        assert_eq!(l.candidates()[key.acting(l)], TODAY);
        // A full accept under Beta(1, 1) surprises the three carry-0
        // candidates equally: the tie keeps index 0.
        let mut key = KeyLearning::default();
        let mut s = StreamLearning::open(&key, l).unwrap();
        s.observe(&mut key, 2, 2).unwrap();
        assert_eq!(key.accumulated(0), key.accumulated(1));
        assert_eq!(key.acting(l), 0);
    }

    #[test]
    fn each_candidate_is_scored_before_its_step_and_leaks_toward_its_own_start() {
        let l = Learning::Select;
        let mut key = KeyLearning::default();
        key.population.absorb(30, 10).unwrap();
        let mut s = StreamLearning::open(&key, l).unwrap();
        // Index 5 is (carry 4, leak 0.10): it starts at Beta(4, 2).
        assert_eq!(
            SET[5],
            Candidate {
                carry: 4,
                leak: RHO_FAST
            }
        );
        assert_eq!((s.belief(5).alpha(), s.belief(5).beta()), (q(4.0), q(2.0)));
        s.observe(&mut key, 3, 1).unwrap();
        // TODAY scored the step under Beta(1, 1): P(N = 1) = B(2, 2) = 1/6.
        let nats = key.accumulated(0).nats_raw as f64 / 2f64.powi(31);
        assert!((nats - 6f64.ln()).abs() < 1e-6, "nats={nats}");
        assert_eq!(key.accumulated(0).scored, 1);
        // No gap to the start yet, so the leak moves nothing: Beta(5, 3).
        assert_eq!((s.belief(5).alpha(), s.belief(5).beta()), (q(5.0), q(3.0)));
        s.observe(&mut key, 3, 3).unwrap();
        // 4 + 0.9·(5 − 4) + 3 and 2 + 0.9·(3 − 2) + 0.
        let (a, b) = (s.belief(5).alpha().to_f64(), s.belief(5).beta().to_f64());
        assert!(
            (a - 7.9).abs() < 1e-8 && (b - 2.9).abs() < 1e-8,
            "({a}, {b})"
        );
        // Index 4 is (carry 4, no leak): plain counting from Beta(4, 2).
        assert_eq!((s.belief(4).alpha(), s.belief(4).beta()), (q(8.0), q(3.0)));
    }

    #[test]
    fn a_step_that_drafts_nothing_changes_nothing() {
        let l = Learning::Select;
        let mut key = KeyLearning::default();
        let mut s = StreamLearning::open(&key, l).unwrap();
        let (k0, s0) = (key, s);
        s.observe(&mut key, 0, 0).unwrap();
        assert_eq!((key, s), (k0, s0));
    }

    #[test]
    fn a_stream_that_never_drafted_adds_no_count_and_moves_the_clock() {
        let l = Learning::Select;
        let mut key = KeyLearning::default();
        key.population.absorb(10, 40).unwrap();
        let before = key.population;
        let s = StreamLearning::open(&key, l).unwrap();
        s.close(&mut key).unwrap();
        assert_eq!(key.population.streams(), 2);
        // 1 + 0.98·(11 − 1) and 1 + 0.98·(41 − 1): toward Beta(1, 1), nothing
        // added (the leak's raw value is 0.98 to within 2^-31).
        let (a, b) = (key.population.alpha(), key.population.beta());
        assert!((a.0 - q(10.8).0).abs() <= 2 && (b.0 - q(40.2).0).abs() <= 2);
        // Left alone, the lane is forgotten and the carried prior with it.
        for _ in 0..400 {
            StreamLearning::open(&key, l)
                .unwrap()
                .close(&mut key)
                .unwrap();
        }
        let (a, b) = key.population.tempered(64);
        assert!(
            a.to_f64() < 1.01 && b.to_f64() < 1.02,
            "({}, {})",
            a.to_f64(),
            b.to_f64()
        );
        assert!(before.tempered(64).1.to_f64() > 40.0);
    }

    #[test]
    fn a_refused_step_leaves_both_sides_as_they_were() {
        let l = Learning::Select;
        let mut key = KeyLearning::default();
        let mut s = StreamLearning::open(&key, l).unwrap();
        s.observe(&mut key, 4, 2).unwrap();
        let (k0, s0) = (key, s);
        assert!(s.observe(&mut key, 3, 4).is_err());
        assert_eq!((key, s), (k0, s0));
    }
}
