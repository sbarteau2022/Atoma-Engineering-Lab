//! The holding equation as a balance (ONE_MIND.md §3.7.17, trial BALANCE-1):
//! what is held settles where evidence flows in as fast as it leaks out. A
//! count over recorded replies, like [`super::law`]: no model runs, nothing
//! is timed, `T(L)` is R-042's table.
//!
//! Each kind of held evidence (`law`'s fifteen) holds, for each length, the
//! steps a draft of that length would have saved so far ([`Pool`]).
//! - In: every chance pays in its outcome, drafted or not. The model writes
//!   the next tokens either way, so what the proposal would have saved is
//!   read by comparing them, once those tokens exist and not before.
//! - Out: each chance first drains the pool by its leak. The leak is measured:
//!   [`DEFAULT`] until another of [`LEAKS`] has foretold the kind's outcomes
//!   better by more than [`FLOOR`] standard errors.
//! - Act: the length whose pool says it saves the most; none if no pool is
//!   above zero.
//!
//! One-change controls: `still` (no leak), `steady` (the default leak, never
//! changed), `least` (no floor), `one` (one pool in place of one a kind).
//! From LAW-1: `law` (evidence only from drafts, a fade, a price on what a
//! draft teaches), `frozen` (the same without the fade), `served`, `suffix`,
//! `ucb-kind`, `table`. New: `hedge` and `hedge-kind`, NormalHedge over the
//! lengths with the same free evidence (HedgeSpec, arXiv 2510.20064), emptied
//! at each session as in print, or one a kind and kept. `best-table` is no
//! arm: the best length for each kind with TEST itself known.
//!
//! Integers decide: the pools, the leaks and every comparison are whole
//! numbers. `f64` is in the arms from print and in what is printed.
//!
//! Usage: update-rule-diag balance, with the arguments of `law`.
//!
//! `parity`, with the same arguments, asks and tells the rule as it is built
//! (`om_regulator::balance`, packet POOLS) beside [`Pool`] at every chance of
//! TEST, and stops where the two differ in a leak, a number or a length.
//!
//! Provenance: written in this repository, 2026-12-26.

use super::law::{
    change, fit_suffix, fit_table, paying, read_text, run, run_plain, run_suffix, run_ucb,
    served_kind, total, Arm, Choose, Clock, Env, Life, Out, Session, Text, Value, KINDS, LEAK,
    VALVE,
};
use super::{Rng, BOOT, BOOT_SEED, CENTI};
use om_regulator::balance::Pools;
use om_regulator::ir::chance::{ChanceBody, Price};
use om_regulator::ir::regulator::{Mode, ProposerKey, SeqId};
use std::collections::{HashMap, VecDeque};
use std::process::ExitCode;

/// `2^31`, one.
const ONE: i128 = 1 << 31;
/// The leaks a kind can have: none, then 1/2048 and steps of four to 1/8.
const LEAKS: [i128; 6] = [0, ONE / 2048, ONE / 512, ONE / 128, ONE / 32, ONE / 8];
/// 1/512: a memory of 512 chances.
const DEFAULT: usize = 2;
/// Standard errors another leak must be better by before it is taken.
const FLOOR: i128 = 3;
/// What a pool says is read in 1/256 of a hundredth of a step.
const GRAIN: i128 = 256;
const STARTS: u64 = 16;

#[derive(Clone, Copy, PartialEq)]
enum Flux {
    Fixed(usize),
    Measured,
    /// The leak with the least error so far, by however little.
    Least,
}

/// What one kind holds, for every leak at once.
#[derive(Clone, Default)]
struct Pool {
    /// By leak, then by length: evidence held, and steps saved, both drained.
    mass: [[i128; 16]; LEAKS.len()],
    saved: [[i128; 16]; LEAKS.len()],
    /// By leak: squared error of what the pool said before each outcome, less
    /// the default's; the sum, and the sum of its squares.
    worse: [(i128, i128); LEAKS.len()],
    /// For the print only: squares of the outcomes and of the weights.
    noise: [[(f64, f64); 16]; LEAKS.len()],
}
impl Pool {
    fn acting(&self, flux: Flux) -> usize {
        let mut best = match flux {
            Flux::Fixed(i) => return i,
            Flux::Measured => DEFAULT,
            Flux::Least => 0,
        };
        for (i, (sum, squares)) in self.worse.iter().enumerate() {
            let sure = flux == Flux::Least || sum * sum > FLOOR * FLOOR * squares;
            if *sum < self.worse[best].0 && sure {
                best = i;
            }
        }
        best
    }
    /// The steps a draft of `l` saves, in 1/[`GRAIN`] hundredths.
    fn says(&self, i: usize, l: u8) -> i128 {
        let l = usize::from(l);
        match self.mass[i][l] {
            0 => 0,
            mass => (self.saved[i][l] * GRAIN).div_euclid(mass),
        }
    }
    /// One outcome: of the first `most` proposed tokens, `right` were right.
    fn take(&mut self, env: &Env, most: u8, right: u8) {
        for &l in env.menu[1..].iter().filter(|l| **l <= most) {
            let saves = 100 * (1 + i128::from(right.min(l))) - i128::from(env.table[&l]);
            let miss: [i128; LEAKS.len()] =
                std::array::from_fn(|i| (saves * GRAIN - self.says(i, l)).pow(2));
            let at = usize::from(l);
            for (i, leak) in LEAKS.iter().enumerate() {
                let d = miss[i] - miss[DEFAULT];
                self.worse[i].0 += d;
                self.worse[i].1 += d * d;
                let drain = |x: i128| x - ((x * leak + ONE / 2) >> 31);
                self.mass[i][at] = drain(self.mass[i][at]) + ONE;
                self.saved[i][at] = drain(self.saved[i][at]) + saves * ONE;
                let keep = 1.0 - *leak as f64 / ONE as f64;
                let n = &mut self.noise[i][at];
                *n = (n.0 * keep + (saves * saves) as f64, n.1 * keep * keep + 1.0);
            }
        }
    }
    /// How many of its own standard errors a pool stands from zero.
    fn apart(&self, i: usize, l: u8) -> f64 {
        let at = usize::from(l);
        let mass = self.mass[i][at] as f64 / ONE as f64;
        if mass < 2.0 {
            return 0.0;
        }
        let mean = self.saved[i][at] as f64 / ONE as f64 / mass;
        let (squares, weights) = self.noise[i][at];
        let spread = (squares / mass - mean * mean).max(0.0) * weights / (mass * mass);
        mean / spread.sqrt().max(1e-9)
    }
}

/// An outcome on its way: the position at which its last token exists, its
/// kind, the tokens to compare and how many of them will be right.
type Coming = (usize, usize, u8, u8);

/// Walks the sessions with evidence from every chance. `choose` is asked at a
/// chance (kind, longest option); `learn` gets each outcome when it exists.
fn walk<S>(
    env: &Env,
    sessions: &[Session],
    state: &mut S,
    mut open: impl FnMut(&mut S),
    mut choose: impl FnMut(&mut S, usize, u8) -> u8,
    mut learn: impl FnMut(&mut S, usize, u8, u8),
) -> Out {
    let mut out = Out::default();
    for session in sessions {
        open(state);
        let (mut p, mut cost, mut cut) = (0usize, 0u64, 0usize);
        let mut coming: VecDeque<Coming> = VecDeque::new();
        while p < session.pos.len() {
            // They come due in the order of their chances or together.
            while coming.front().is_some_and(|c| c.0 <= p) {
                let (_, z, most, right) = coming.pop_front().expect("an outcome");
                learn(state, z, most, right);
            }
            while cut < session.cuts.len() && p >= session.cuts[cut] {
                cut += 1;
            }
            let end = session.cuts.get(cut).copied().unwrap_or(session.pos.len());
            let at = session.pos[p];
            let z = usize::from(at.held.kind);
            let mut len = 0;
            if let Some(most) = env.menu[1..].iter().copied().find(|l| *l <= at.fit) {
                out.chances += 1;
                out.tried[z][0] += 1;
                len = choose(state, z, most);
                // Settled by the first wrong token, by the last one compared,
                // or by the reply's end.
                let right = at.right.min(most);
                let shown = usize::from((right + 1).min(most));
                coming.push_back(((p + shown).min(end), z, most, right));
            }
            if len > 0 {
                out.drafts += 1;
                out.tried[z][1] += 1;
                out.tried[z][2] = out.tried[z][0];
            }
            cost += env.table[&len];
            p += 1 + usize::from(at.right.min(len));
        }
        for (_, z, most, right) in coming {
            learn(state, z, most, right);
        }
        out.costs.push(cost);
    }
    out
}

fn balance(env: &Env, sessions: &[Session], flux: Flux, kinds: bool) -> (Out, Vec<Pool>) {
    let mut pools = vec![Pool::default(); KINDS];
    let of = |z: usize| if kinds { z } else { 0 };
    let out = walk(
        env,
        sessions,
        &mut pools,
        |_| (),
        |pools, z, most| {
            let pool = &pools[of(z)];
            let i = pool.acting(flux);
            let (mut best, mut len) = (0, 0);
            for &l in env.menu[1..].iter().filter(|l| **l <= most) {
                if pool.says(i, l) > best {
                    best = pool.says(i, l);
                    len = l;
                }
            }
            len
        },
        |pools, z, most, right| pools[of(z)].take(env, most, right),
    );
    (out, pools)
}

/// NormalHedge (Chaudhuri, Freund and Hsu, arXiv 0903.2851) over the menu:
/// weights from the regrets so far, no rate to set. An arm that does not fit
/// plays the longest option below it.
#[derive(Clone)]
struct Hedge {
    regret: Vec<f64>,
}
impl Hedge {
    fn weights(&self) -> Vec<f64> {
        let up: Vec<f64> = self.regret.iter().map(|r| r.max(0.0)).collect();
        let n = up.len() as f64;
        let most = up.iter().copied().fold(0.0, f64::max);
        if most == 0.0 {
            return vec![1.0 / n; up.len()];
        }
        // The scale at which the mean of exp(R+^2 / 2c) is e.
        let (mut lo, mut hi) = (most * most / (2.0 * (1.0 + n.ln())), most * most / 2.0);
        for _ in 0..60 {
            let c = (lo + hi) / 2.0;
            let mean = up.iter().map(|r| (r * r / (2.0 * c)).exp()).sum::<f64>() / n;
            if mean > std::f64::consts::E {
                lo = c;
            } else {
                hi = c;
            }
        }
        let w: Vec<f64> = up
            .iter()
            .map(|r| r / hi * (r * r / (2.0 * hi)).exp())
            .collect();
        let sum: f64 = w.iter().sum();
        w.iter().map(|x| x / sum).collect()
    }
}
fn hedge(env: &Env, sessions: &[Session], kinds: bool, seed: u64) -> Out {
    let empty = Hedge {
        regret: vec![0.0; env.menu.len()],
    };
    let mut state = (vec![empty.clone(); KINDS], Rng(seed));
    let of = |z: usize| if kinds { z } else { 0 };
    let fits = |l: u8, most: u8| {
        let fitting = env.menu.iter().copied().filter(|x| *x <= l.min(most));
        fitting.max().expect("no draft")
    };
    // Steps saved, on [0, 1] over what any option can save or waste.
    let gain = |l: u8, right: u8| {
        let saves = |l: u8, n: u8| 1.0 + f64::from(n) - env.table[&l] as f64 / CENTI;
        let top = env.menu.iter().map(|l| saves(*l, *l)).fold(0.0, f64::max);
        let low = env.menu.iter().map(|l| saves(*l, 0)).fold(0.0, f64::min);
        (saves(l, right.min(l)) - low) / (top - low)
    };
    walk(
        env,
        sessions,
        &mut state,
        |(tables, _)| {
            if !kinds {
                tables[0] = empty.clone();
            }
        },
        |(tables, rng), z, most| {
            let mut u = rng.below(1 << 32) as f64 / 4_294_967_296.0;
            let w = tables[of(z)].weights();
            for (l, w) in env.menu.iter().zip(&w) {
                if u < *w {
                    return fits(*l, most);
                }
                u -= w;
            }
            fits(env.menu[env.menu.len() - 1], most)
        },
        |(tables, _), z, most, right| {
            let table = &mut tables[of(z)];
            let gains: Vec<f64> = env
                .menu
                .iter()
                .map(|l| gain(fits(*l, most), right))
                .collect();
            let mine: f64 = table.weights().iter().zip(&gains).map(|(w, g)| w * g).sum();
            for (r, g) in table.regret.iter_mut().zip(&gains) {
                *r += g - mine;
            }
        },
    )
}

pub fn parity(args: &[String]) -> ExitCode {
    let Text {
        table, beta, test, ..
    } = read_text(args);
    let mut menu = vec![0u8];
    menu.extend(paying(&table));
    let env = Env {
        table: &table,
        menu,
        beta,
    };
    let prices = |most: u8| -> Vec<Price> {
        let fits = env.menu[1..].iter().filter(|l| **l <= most);
        fits.map(|&length| Price {
            length,
            hundredths: env.table[&length] as u32,
        })
        .collect()
    };
    let mut state = (vec![Pool::default(); KINDS], Pools::default());
    let built = walk(
        &env,
        &test,
        &mut state,
        |_| (),
        |(pools, built), z, most| {
            let (pool, prices) = (&pools[z], prices(most));
            let i = pool.acting(Flux::Measured);
            let (leak, says) = built.says(served_kind(z), &prices);
            let ours: Vec<i128> = prices.iter().map(|p| pool.says(i, p.length)).collect();
            let says = &says[..prices.len()];
            assert_eq!(usize::from(leak.tag()), i + 1);
            assert_eq!(
                says.iter().map(|s| i128::from(*s)).collect::<Vec<_>>(),
                ours
            );
            let (seq, key) = (SeqId(0), ProposerKey([0; 32]));
            ChanceBody::new(
                seq,
                key,
                served_kind(z),
                Mode::Acting,
                leak,
                &prices,
                says,
                0,
            )
            .expect("a chance")
            .chosen()
        },
        |(pools, built), z, most, right| {
            pools[z].take(&env, most, right);
            built.take(served_kind(z), &prices(most), right);
        },
    );
    let tested = balance(&env, &test, Flux::Measured, true).0;
    assert_eq!(built.costs, tested.costs);
    let tokens: usize = test.iter().map(|x| x.pos.len()).sum();
    println!(
        "ARM {:<12} steps/token {:.5} drafts {:.1} chances {:.1}",
        "balance",
        total(&built) as f64 / CENTI / tokens as f64,
        built.drafts as f64,
        built.chances as f64
    );
    ExitCode::SUCCESS
}

pub fn main(args: &[String]) -> ExitCode {
    if args.len() != 9 || !matches!(args[8].as_str(), "fixed" | "grow") {
        eprintln!("usage: update-rule-diag balance <tokenizer dir> <R-042 summary.txt> <checkpoint> <context> <beta> <home.list> <fit.list> <test.list> <fixed|grow>");
        return ExitCode::FAILURE;
    }
    let Text {
        table,
        beta,
        home,
        fit,
        test,
    } = read_text(args);
    let mut menu = vec![0u8];
    menu.extend(paying(&table));
    let env = Env {
        table: &table,
        menu,
        beta,
    };
    let mut value = Value {
        table: &table,
        memo: HashMap::new(),
    };
    let tokens = |s: &[Session]| s.iter().map(|x| x.pos.len()).sum::<usize>();
    println!(
        "table {table:?} options {:?} leaks {:?} of 2^31, default {DEFAULT}, floor {FLOOR}, starts {STARTS}, bootstrap {BOOT} seed {BOOT_SEED:#x}",
        env.menu, LEAKS
    );
    println!(
        "store {} home sessions {} fit sessions {} tokens {} test sessions {} replies {} tokens {}",
        args[8],
        home.len(),
        fit.len(),
        tokens(&fit),
        test.len(),
        test.iter().map(|s| s.cuts.len() + 1).sum::<usize>(),
        tokens(&test)
    );
    let mut arms: Vec<(String, Vec<f64>)> = Vec::new();
    let mut add = |name: &str, runs: Vec<Out>| {
        let k = runs.len() as f64;
        let mean = |f: &dyn Fn(&Out) -> u64| runs.iter().map(f).sum::<u64>() as f64 / k;
        println!(
            "ARM {name:<12} steps/token {:.5} drafts {:.1} chances {:.1}",
            mean(&total) / CENTI / tokens(&test) as f64,
            mean(&|o| o.drafts),
            mean(&|o| o.chances)
        );
        let costs = (0..test.len())
            .map(|i| mean(&|o| o.costs[i]) / CENTI)
            .collect();
        arms.push((name.to_string(), costs));
    };
    let (walked, pools) = balance(&env, &test, Flux::Measured, true);
    let tried = walked.tried;
    add("balance", vec![walked]);
    for (name, flux, kinds) in [
        ("still", Flux::Fixed(0), true),
        ("steady", Flux::Fixed(DEFAULT), true),
        ("least", Flux::Least, true),
        ("one", Flux::Measured, false),
    ] {
        add(name, vec![balance(&env, &test, flux, kinds).0]);
    }
    let law = Arm {
        choose: Choose::Saved,
        life: Life::Kept,
        held: Clock::Chance,
        kinds: true,
        leak: LEAK,
    };
    let frozen = Arm {
        held: Clock::Never,
        ..law
    };
    let never = Arm {
        choose: Choose::Never,
        ..law
    };
    let served = Arm {
        choose: Choose::Served,
        life: Life::Reply,
        held: Clock::Never,
        kinds: false,
        leak: VALVE,
    };
    for (name, arm) in [
        ("law", law),
        ("frozen", frozen),
        ("never", never),
        ("served", served),
    ] {
        add(name, vec![run(&env, &mut value, &test, arm)]);
    }
    let (alpha, tau) = fit_suffix(&env, &fit);
    add("suffix", vec![run_suffix(&env, &test, alpha, tau)]);
    add("ucb-kind", vec![run_ucb(&env, &test, true)]);
    for (name, kinds) in [("hedge", false), ("hedge-kind", true)] {
        let runs = (1..=STARTS).map(|seed| hedge(&env, &test, kinds, seed));
        add(name, runs.collect());
    }
    for (name, from) in [("table", &fit), ("best-table", &test)] {
        let lengths = fit_table(&env, from);
        let run = run_plain(&env, &test, |opts, at| {
            let most = lengths[usize::from(at.held.kind)];
            *opts.iter().filter(|l| **l <= most).max().expect("no draft")
        });
        add(name, vec![run]);
    }
    for (z, pool) in pools.iter().enumerate() {
        let i = pool.acting(Flux::Measured);
        let says = |l: u8| {
            format!(
                "{l} saves {:+.3} apart {:+.1}",
                pool.says(i, l) as f64 / (GRAIN as f64 * CENTI),
                pool.apart(i, l)
            )
        };
        let lengths: Vec<String> = env.menu[1..].iter().map(|l| says(*l)).collect();
        println!(
            "KIND match {:<5} votes {:<5} chances {:>6} drafts {:>6} last at chance {:>6} leak 1/{:<4} {}",
            ["3", "4-5", "6-8", "9-16", "17+"][z / 3],
            ["one", "split", "same"][z % 3],
            tried[z][0],
            tried[z][1],
            tried[z][2],
            if LEAKS[i] == 0 { 0 } else { ONE / LEAKS[i] },
            lengths.join("  ")
        );
    }
    for (name, costs) in &arms[1..] {
        let (p, lo, hi) = change(&arms[0].1, costs);
        println!(
            "CMP balance vs {name} {:+.3}% [{:+.3}%, {:+.3}%]",
            p * 100.0,
            lo * 100.0,
            hi * 100.0
        );
    }
    ExitCode::SUCCESS
}
