//! How long a stored draft should be: the holding equation as a balance
//! (packet POOLS, ONE_MIND.md §3.7.17, criterion BALANCE-1). What is held
//! settles where evidence flows in as fast as it leaks out.
//!
//! Each of the 15 kinds of evidence behind a proposal ([`Held`]) holds, for
//! each length, the steps a draft of that length would have saved so far.
//!
//! - In: every chance pays in its outcome, drafted or not. The model writes
//!   the next tokens either way, so what the proposal would have saved is read
//!   by comparing them. A length that is not drafted keeps learning.
//! - Out: each chance first drains the pool by its leak. The leak is measured:
//!   1/512 until another has foretold the kind's outcomes better by more than
//!   [`FLOOR`] standard errors.
//! - Act: the length said to save the most, none if none saves
//!   ([`crate::ir::chance::ChanceBody::proposed`]).
//!
//! The first outcomes count 1, 1/2, 1/3 and so on, down to the leak: the
//! learning rate starts at its most and falls as the pool holds more.
//!
//! Whole numbers only, in units of `2^-31`. The rule is the arm `balance` of
//! `scripts/bench/update_rule_diag`, number for number; that program's
//! `parity` command holds the two against each other at every chance.
//!
//! Limits: BALANCE-1 is a count of model steps at one machine's prices, over
//! replies replayed from a file. Nothing was timed and no model ran. Sums stay
//! inside `i128` for more than `10^14` outcomes of one kind.
//!
//! Provenance: written in this repository, 2026-12-26.

use crate::ir::chance::{Held, Price, MAX_LENGTHS, PLAIN};
use crate::ir::regulator::{Leak, MAX_DRAFTS};

/// One, and every leak a pool can have as a share of it.
const ONE: i128 = 1 << 31;
const LEAKS: [(Leak, i128); 6] = [
    (Leak::None, 0),
    (Leak::Per2048, ONE / 2048),
    (Leak::Per512, ONE / 512),
    (Leak::Per128, ONE / 128),
    (Leak::Per32, ONE / 32),
    (Leak::Per8, ONE / 8),
];
/// 1/512: a memory of 512 chances.
const DEFAULT: usize = 2;
/// Standard errors another leak must be better by before it is taken.
pub const FLOOR: i128 = 3;
/// What a pool says is read in 1/256 of a hundredth of a step.
const GRAIN: i128 = 256;
const KINDS: usize = 15;

type ByLength = [i128; MAX_DRAFTS as usize];

/// What one kind holds, for every leak at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Pool {
    /// By leak, then by length less one: chances and hundredths of a step
    /// saved, both drained.
    mass: [ByLength; LEAKS.len()],
    saved: [ByLength; LEAKS.len()],
    /// By leak: the squared error of what the pool said before each outcome,
    /// less the default leak's: the sum, and the sum of its squares.
    worse: [(i128, i128); LEAKS.len()],
}

impl Pool {
    /// The leak in force.
    fn acting(&self) -> usize {
        let mut best = DEFAULT;
        for (i, (sum, squares)) in self.worse.iter().enumerate() {
            let sure = sum.saturating_mul(*sum) > FLOOR * FLOOR * squares;
            if *sum < self.worse[best].0 && sure {
                best = i;
            }
        }
        best
    }

    fn says(&self, leak: usize, at: usize) -> i128 {
        match self.mass[leak][at] {
            0 => 0,
            mass => (self.saved[leak][at] * GRAIN).div_euclid(mass),
        }
    }

    fn take(&mut self, price: &Price, right: u8) {
        let at = usize::from(price.length) - 1;
        let earned = PLAIN * (1 + u32::from(right.min(price.length)));
        let saves = i128::from(earned) - i128::from(price.hundredths);
        // Every leak is judged on what it said before this outcome.
        let miss: [i128; LEAKS.len()] =
            std::array::from_fn(|i| (saves * GRAIN - self.says(i, at)).pow(2));
        for (i, (_, leak)) in LEAKS.iter().enumerate() {
            let d = miss[i] - miss[DEFAULT];
            self.worse[i].0 += d;
            self.worse[i].1 += d * d;
            let drain = |x: i128| x - ((x * leak + ONE / 2) >> 31);
            self.mass[i][at] = drain(self.mass[i][at]) + ONE;
            self.saved[i][at] = drain(self.saved[i][at]) + saves * ONE;
        }
    }
}

/// What one lane holds, by kind. A pure function of the outcomes it took.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pools(Vec<Pool>);

impl Default for Pools {
    fn default() -> Pools {
        Pools(vec![Pool::default(); KINDS])
    }
}

fn kind(held: Held) -> usize {
    usize::from(held.matched.tag() - 1) * 3 + usize::from(held.votes.tag() - 1)
}

impl Pools {
    /// The leak in force for `held`, and what its pool says a draft of each
    /// of `prices` saves, in 1/256 hundredths of a plain step. At most
    /// [`MAX_LENGTHS`] prices are read.
    pub fn says(&self, held: Held, prices: &[Price]) -> (Leak, [i64; MAX_LENGTHS]) {
        let pool = &self.0[kind(held)];
        let leak = pool.acting();
        let mut out = [0; MAX_LENGTHS];
        for (slot, p) in out.iter_mut().zip(prices) {
            // A mean of savings, each under 1,700 hundredths.
            *slot = pool.says(leak, usize::from(p.length) - 1) as i64;
        }
        (LEAKS[leak].0, out)
    }

    /// One outcome: the first `right` of the tokens proposed were right.
    /// `prices` are the chance's, already checked.
    pub fn take(&mut self, held: Held, prices: &[Price], right: u8) {
        let pool = &mut self.0[kind(held)];
        for p in prices {
            pool.take(p, right);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::regulator::{Matched, Votes};

    const HELD: Held = Held {
        matched: Matched::Three,
        votes: Votes::One,
    };
    /// R-042's table on the M1 at 8 bit and 512 tokens of context.
    const PRICES: [Price; 2] = [
        Price {
            length: 3,
            hundredths: 216,
        },
        Price {
            length: 1,
            hundredths: 163,
        },
    ];

    #[test]
    fn an_empty_pool_says_nothing_is_saved_and_the_first_outcome_counts_whole() {
        let mut pools = Pools::default();
        assert_eq!(pools.says(HELD, &PRICES), (Leak::Per512, [0; MAX_LENGTHS]));
        pools.take(HELD, &PRICES, 2);
        // 2 of 3 right: 300 - 216 and 200 - 163 hundredths.
        assert_eq!(pools.says(HELD, &PRICES).1[..2], [84 * 256, 37 * 256]);
        // The second counts one half, but for one chance's leak.
        pools.take(HELD, &PRICES, 0);
        let says = pools.says(HELD, &PRICES).1;
        for (said, mean) in says.iter().zip([(84 - 116) * 128, (37 - 63) * 128]) {
            assert!((said - mean).abs() < 256, "{said} {mean}");
        }
        // Another kind took nothing.
        let other = Held {
            votes: Votes::Same,
            ..HELD
        };
        assert_eq!(pools.says(other, &PRICES).1, [0; MAX_LENGTHS]);
    }

    #[test]
    fn a_length_that_stopped_paying_pays_again_when_the_text_turns() {
        let mut pools = Pools::default();
        for _ in 0..3000 {
            pools.take(HELD, &PRICES, 0);
        }
        assert!(pools.says(HELD, &PRICES).1[..2].iter().all(|s| *s < 0));
        let mut chances = 0;
        while pools.says(HELD, &PRICES).1[0] <= 0 {
            pools.take(HELD, &PRICES, 3);
            chances += 1;
            assert!(chances < 600, "frozen");
        }
        // No leak forgets nothing: it would need 3000 * 116 / 184 of them.
        assert!(chances < 3000 * 116 / 184, "{chances}");
    }

    #[test]
    fn a_steady_kind_takes_the_leak_that_foretells_it_better() {
        // Right on half the chances: the pool that keeps everything is closer
        // to the mean than the one that drains 1/512. Then the text turns
        // every 64 chances, and a faster leak follows it.
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut pools = Pools::default();
        for n in 0..40_000u32 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            pools.take(HELD, &PRICES, if x & 1 == 1 { 3 } else { 0 });
            if n < 8 {
                assert_eq!(pools.says(HELD, &PRICES).0, Leak::Per512, "too early");
            }
        }
        assert!(pools.says(HELD, &PRICES).0 <= Leak::Per2048);
        let mut pools = Pools::default();
        for n in 0..4_000u32 {
            pools.take(HELD, &PRICES, if n / 64 % 2 == 0 { 3 } else { 0 });
        }
        assert!(pools.says(HELD, &PRICES).0 > Leak::Per512);
    }
}
