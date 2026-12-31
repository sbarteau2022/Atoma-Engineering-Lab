//! Pinned digests of what the whole-number rules answer over a grid and over
//! seeded streams: a changed operator, bound or constant changes a digest.
//! The pins are this code's own output, taken when the test was written, so
//! they say that nothing moved and not that the rule is right.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND 3.3.2).

mod common;

use std::fmt::Write;

use common::Rng;
use om_ir::q32::Q32_31;
use om_regulator::balance::Pools;
use om_regulator::belief::AcceptanceBelief;
use om_regulator::counted::{Counted, Lengths, ROW};
use om_regulator::holding::{estimate_rho, kalman_gain, Governor, RhoPersistence};
use om_regulator::ir::chance::{Held, Price};
use sha2::{Digest, Sha256};

const ONE: i64 = Q32_31::ONE.0;

fn pin(out: &str, want: &str) {
    let got: String = Sha256::digest(out.as_bytes())[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(got, want, "{} bytes of answers", out.len());
}

#[test]
fn the_belief_answers_the_same_over_a_grid() {
    let mut out = String::new();
    let params = [1, 2, 3, 7, 9, 40, 1000, 70_000].map(|n| Q32_31(n * ONE));
    let parts = [0, 1, ONE / 3, ONE - 1].map(Q32_31);
    for (i, a) in params.into_iter().enumerate() {
        for (j, b) in params.into_iter().enumerate() {
            let a = Q32_31(a.0 + parts[(i + j) % 4].0);
            let mut s = AcceptanceBelief::starting_at(a, b).unwrap();
            write!(out, "{:?}", s.mean()).unwrap();
            for l in [0, 1, 2, 7, 16] {
                let e = (s.expected_accepted(l), s.information_gain(l));
                write!(out, "{e:?}").unwrap();
                for n in [0, l / 2, l] {
                    write!(out, "{:?}", s.surprise(l, n)).unwrap();
                }
            }
            let kept = Q32_31(ONE - ONE / 7);
            s.observe_toward((b, a), kept, 5, 3).unwrap();
            s.observe(16, 16).unwrap();
            write!(out, "{s:?}").unwrap();
        }
    }
    let low = Q32_31(ONE - 1);
    for (a, b) in [(low, params[0]), (params[0], low)] {
        write!(out, "{:?}", AcceptanceBelief::starting_at(a, b)).unwrap();
    }
    pin(&out, "e35e0ac85fdc1985");
}

#[test]
fn the_pools_answer_the_same_over_a_stream() {
    let prices = [(8, 290), (3, 180), (2, 150), (1, 127)]
        .map(|(length, hundredths)| Price { length, hundredths });
    let mut rng = Rng(11);
    let mut pools = Pools::default();
    let mut out = String::new();
    for n in 0..60_000u64 {
        let held = Held::of(
            [3, 5, 8, 16, 40][rng.below(5) as usize],
            1 + rng.below(3) as usize,
            2,
        );
        // The share right turns over, fast for some kinds and slowly for
        // others, so that each leak is the one in force somewhere.
        let turn = 16u64 << (2 * (rng.below(5)));
        let right = match (n / turn) % 2 {
            0 => rng.below(2) as u8,
            _ => 8,
        };
        pools.take(held, &prices, right);
        if n % 97 == 0 {
            write!(out, "{:?}", pools.says(held, &prices)).unwrap();
        }
    }
    for longest in 0..20 {
        for (voters, agree) in [(1, 1), (1, 0), (2, 2), (3, 2)] {
            write!(out, "{:?}", Held::of(longest, voters, agree)).unwrap();
        }
    }
    // What the pools hold, to the last unit of their drain.
    write!(out, "{pools:?}").unwrap();
    pin(&out, "2ebadde3f1ada13e");
}

#[test]
fn the_holding_rules_answer_the_same_over_streams() {
    let mut rng = Rng(12);
    let mut out = String::new();
    let mut governor = Governor::new(Some(Q32_31(ONE / 4))).unwrap();
    for n in 0..600u64 {
        let drafted = [0, 1, 4, 16][rng.below(4) as usize];
        let accepted = rng.below(u64::from(drafted) + 1) as u8;
        governor.step(drafted, accepted, 16).unwrap();
        if n % 50 == 49 {
            governor.gap(rng.below(1 << (n / 40)));
        }
        write!(out, "{:?}{:?}", governor.share(), governor.throttle()).unwrap();
        out.push_str(&format!("{:?}", governor.encode()));
    }
    write!(
        out,
        "{:?}{:?}",
        governor.slow().rho(),
        governor.fast().rho()
    )
    .unwrap();
    for q in (-2..200).map(|i| Q32_31(i64::from(i).pow(5) * 7)) {
        write!(out, "{:?}", kalman_gain(q)).unwrap();
    }
    let mut persistence = RhoPersistence::default();
    for window in 0..4000u64 {
        let len = [1, 3, 4, 5, 9, 40, 200][rng.below(7) as usize];
        let noise = 1 + rng.below(ONE as u64 / 4) as i64;
        let drift = rng.below(ONE as u64 / 8) as i64;
        let mut level = ONE / 2;
        let shares: Vec<Q32_31> = (0..len)
            .map(|_| {
                if drift > 0 {
                    let step = rng.below(2 * drift as u64 + 1) as i64 - drift;
                    level = (level + step).clamp(0, ONE);
                }
                let seen = level + rng.below(noise as u64) as i64 - noise / 2;
                Q32_31(if window % 9 == 0 {
                    level
                } else {
                    seen.clamp(0, ONE)
                })
            })
            .collect();
        let estimate = estimate_rho(&shares).unwrap();
        let surfaced = persistence.observe(estimate);
        write!(out, "{estimate:?}{surfaced:?}{}", persistence.streak()).unwrap();
    }
    for flat in [vec![0; 5], vec![0, ONE, 0, ONE, 0]] {
        let shares: Vec<Q32_31> = flat.into_iter().map(Q32_31).collect();
        write!(out, "{:?}", estimate_rho(&shares)).unwrap();
    }
    pin(&out, "e61428e3e36bb91b");
}

/// Streams of a few tokens that repeat with noise, so that every hint is
/// offered, right and wrong.
fn counted_answers(
    seed: u64,
    prices: &[Price],
    after: u32,
    lengths: Lengths,
    most: usize,
) -> String {
    let mut rng = Rng(seed);
    let mut rule = Counted::new(prices, after, lengths, most).unwrap();
    let mut out = String::new();
    for request in 0..14u64 {
        let id = request % 3;
        let period = 3 + rng.below(20) as u32;
        let noise = 2 + rng.below(30);
        let mut at = 0u32;
        let mut next = |rng: &mut Rng| {
            at += 1;
            match rng.below(noise) {
                0 => rng.below(40) as u32,
                _ => at % period,
            }
        };
        let text: Vec<u32> = (0..1 + rng.below(30)).map(|_| next(&mut rng)).collect();
        // Sometimes a row comes before the text is known.
        if request % 4 == 3 {
            let row = std::array::from_fn(|i| i as u32);
            rule.take(id, 1, &[2], &[row], &[]);
        }
        rule.open(id, &text, request % 5 == 4);
        for step in 0..150u64 {
            let cap = [0, 1, 2, 3, 16][rng.below(5).max(step % 5) as usize];
            let stops: &[u32] = if rng.below(9) == 0 { &[2] } else { &[] };
            let draft = rule.draft(id, cap, stops);
            write!(out, "{draft:?}{:?}", rule.line(id)).unwrap();
            let got = 1 + rng.below(draft.tokens.len() as u64 + 1) as usize;
            rule.pay(draft.tokens.len(), got);
            if rng.below(11) == 0 {
                // A step no draft was asked for.
                rule.pay(0, 1);
            }
            let before = *rule.text(id).unwrap().last().unwrap();
            let tokens: Vec<u32> = (0..got).map(|_| next(&mut rng)).collect();
            let rows: Vec<[u32; ROW]> = tokens
                .iter()
                .map(|t| std::array::from_fn(|i| if i % 3 == 0 { *t } else { next(&mut rng) }))
                .collect();
            let last: Vec<(u32, u32)> = (0..rng.below(8))
                .map(|_| (next(&mut rng), rng.below(13_000) as u32))
                .collect();
            rule.take(id, before, &tokens, &rows, &last);
        }
        if request % 2 == 0 {
            rule.close(id);
        }
    }
    out
}

#[test]
fn the_counted_rule_drafts_the_same_over_streams() {
    let table = |rows: &[(u8, u32)]| -> Vec<Price> {
        rows.iter()
            .map(|&(length, hundredths)| Price { length, hundredths })
            .collect()
    };
    let cheap = table(&[(12, 160), (5, 130), (2, 110), (1, 105)]);
    let dear = table(&[(3, 180), (1, 127)]);
    let mut out = String::new();
    out += &counted_answers(1, &cheap, 0, Lengths::Priced, 1 << 16);
    out += &counted_answers(2, &cheap, 36, Lengths::Any, 90);
    out += &counted_answers(3, &dear, 36, Lengths::Priced, 400);
    out += &counted_answers(4, &dear, 0, Lengths::Any, 0);
    pin(&out, "331e35845970408b");
}
