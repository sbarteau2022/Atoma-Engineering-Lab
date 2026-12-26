//! One law for the drafting loop (ONE_MIND.md §3.7.16, trial LAW-1): what the
//! store holds at a step names the belief, free energy chooses how far to
//! draft under it, and a belief that is passed over leaks, so it is looked at
//! again. A count over recorded replies: no model runs, nothing is timed,
//! `T(L)` is R-042's table.
//!
//! The streams are the model's own recorded output, one per session, cut at
//! its replies. The drafter is the served store rule (`Rule::Freq`) over
//! earlier sessions. The belief is `om_regulator::belief::AcceptanceBelief`;
//! the choices are made here in f64, outside `regulator.decide`.
//!
//! `law` and its one-change controls:
//! - `one`: one belief in place of one per kind of held evidence ([`kind`]);
//! - `frozen`: a belief that is passed over stays as it is (as built today);
//! - `step`: every belief leaks on every decode step that drafts nothing;
//! - `session`: beliefs emptied at each session;
//! - `cost`: what a draft teaches is worth nothing;
//! - `valve`: the leak as built, 0.02 in place of 0.005; `ratio` and `nats`:
//!   `valve` with PR-REG-VOI-1's rule and with today's (beta per nat);
//! - `golden`, `even`, `coin`: `cost` plus looks on a schedule, at the rate
//!   `law` looked at on FIT.
//!
//! Others: `served` (today's rule, a belief per reply), `select`
//! (PR-REG-VOI-1's arm V), `curve` (Cadence: fitted once), `suffix`
//! (SuffixDecoding's length and score rule, both numbers fitted on FIT),
//! `votes` (its score taken as the expected tokens), `table` (the best length
//! per kind on FIT), `ucb` (BanditSpec), `ucb-kind` (the same per kind, kept
//! from session to session), `nightjar` (its Algorithm 1), the fixed lengths,
//! and `known-token`, which is no arm: each choice made with its outcome known.
//!
//! Usage: update-rule-diag law <tokenizer dir> <R-042 summary.txt>
//!        <checkpoint> <context> <beta> <home.list> <fit.list> <test.list>
//!        <fixed|grow>
//! A list line is a session: the paths of its replies in order, by tabs.
//! `fixed`: the store holds HOME. `grow`: and every session before this one.
//!
//! Provenance: written in this repository, 2026-12-26.

use super::{beta_weights, en_a, read_table, Rng, Table, BOOT, BOOT_SEED, CARD_PARAMS, CENTI};
use om_ir::q32::Q32_31;
use om_regulator::belief::{AcceptanceBelief, KEEP, PRIOR};
use om_regulator::ir::chance;
use om_regulator::ir::regulator::{Matched, Votes};
use om_regulator::learning::{KeyLearning, Learning, StreamLearning};
use om_torus::recall_store::{Store, Verdict};
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;

/// The lengths that can pay with every token accepted (`1 + L > T(L)`),
/// longest first. The others are no arm's option.
pub(super) fn paying(table: &Table) -> Vec<u8> {
    let mut out: Vec<u8> = table
        .iter()
        .filter(|(l, t)| **l > 0 && (1.0 + f64::from(**l)) * CENTI > **t as f64)
        .map(|(l, _)| *l)
        .collect();
    out.reverse();
    out
}

/// One token position: how many tokens the store proposes there, how many of
/// them, from the first, are right, and what the held continuations look like.
#[derive(Clone, Copy)]
pub(super) struct Pos {
    pub(super) fit: u8,
    pub(super) right: u8,
    pub(super) held: Held,
}
#[derive(Clone, Copy, Default)]
pub(super) struct Held {
    pub(super) kind: u8,
    /// Length of the longest match, at most 64.
    matched: u8,
    /// `score[l]`: the sum over the first `l` tokens of the share of the
    /// voters that hold the proposal so far (SuffixDecoding's `D`, summed).
    score: [f32; 16],
}
pub(super) struct Session {
    pub(super) pos: Vec<Pos>,
    /// Where each reply after the first starts.
    pub(super) cuts: Vec<usize>,
}

/// The kinds of held evidence: how long the longest match is (3, 4 to 5, 6 to
/// 8, 9 to 16, more) by how the matches of that length vote on the next token
/// (one match, split, all the same).
pub(super) const KINDS: usize = 15;
fn kind(matched: usize, voters: usize, agree: usize) -> u8 {
    let long = match matched {
        0..=3 => 0,
        4..=5 => 1,
        6..=8 => 2,
        9..=16 => 3,
        _ => 4,
    };
    let vote = match voters {
        1 => 0,
        n if n == agree => 2,
        _ => 1,
    };
    long * 3 + vote
}
/// Kind `z` as the regulator names it.
pub(super) fn served_kind(z: usize) -> chance::Held {
    use Matched::*;
    chance::Held {
        matched: [Three, FourToFive, SixToEight, NineToSixteen, More][z / 3],
        votes: [Votes::One, Votes::Split, Votes::Same][z % 3],
    }
}
/// The store and its streams laid end to end, as it numbers its positions.
struct Home {
    store: Store,
    tokens: Vec<u32>,
    first: Vec<u32>,
    end: Vec<u32>,
}
impl Home {
    fn new(streams: &[Vec<u32>]) -> Home {
        let (mut tokens, mut first, mut end) = (Vec::new(), Vec::new(), Vec::new());
        for s in streams {
            let at = tokens.len() as u32;
            tokens.extend_from_slice(s);
            first.resize(tokens.len(), at);
            end.resize(tokens.len(), tokens.len() as u32);
        }
        Home {
            store: Store::build(CARD_PARAMS, streams).expect("store"),
            tokens,
            first,
            end,
        }
    }
    fn matched(&self, ctx: &[u32], pos: usize) -> usize {
        let room = (pos - self.first[pos] as usize + 1).min(ctx.len()).min(64);
        (0..room)
            .take_while(|m| ctx[ctx.len() - 1 - m] == self.tokens[pos - m])
            .count()
    }
    /// What is held behind the proposal `draft` at `ctx`.
    fn held(&self, ctx: &[u32], draft: &[u32]) -> Held {
        let cands = self.store.candidates(ctx, None);
        let lens: Vec<usize> = cands
            .iter()
            .map(|&p| self.matched(ctx, p as usize))
            .collect();
        let top = lens.iter().copied().max().expect("a candidate");
        let mut voters: Vec<usize> = cands
            .iter()
            .zip(&lens)
            .filter(|(_, l)| **l == top)
            .map(|(p, _)| *p as usize)
            .collect();
        let all = voters.len();
        let mut out = Held {
            matched: top as u8,
            ..Held::default()
        };
        for l in 1..16 {
            if let Some(t) = draft.get(l - 1) {
                voters.retain(|p| p + l < self.end[*p] as usize && self.tokens[p + l] == *t);
                if l == 1 {
                    out.kind = kind(top, all, voters.len());
                }
                out.score[l] = out.score[l - 1] + voters.len() as f32 / all as f32;
            } else {
                out.score[l] = out.score[l - 1];
            }
        }
        out
    }
}

fn positions(home: &Home, text: &[u32], ends: &[usize]) -> Session {
    let mut pos = Vec::with_capacity(text.len());
    let mut from = 0;
    for &end in ends {
        for p in from..end {
            let (verdict, behind) = home.store.read_freq(&text[..p], None);
            let tokens = match verdict {
                Verdict::Recall { tokens, .. } => tokens,
                Verdict::Hold | Verdict::Miss => Vec::new(),
            };
            // A draft past the end of its reply is not accepted there.
            let right = tokens
                .iter()
                .zip(&text[p..end])
                .take_while(|(a, b)| a == b)
                .count();
            let held = behind.map_or(Held::default(), |b| {
                let held = home.held(&text[..p], &tokens);
                // The kind the served lane gives this offer (packet POOLS).
                let served = chance::Held::of(b.longest, b.voters, b.agree);
                assert_eq!(served, served_kind(held.kind.into()), "at {p}");
                held
            });
            pos.push(Pos {
                held,
                fit: tokens.len().min(15) as u8,
                right: right.min(15) as u8,
            });
        }
        from = end;
    }
    Session {
        pos,
        cuts: ends[..ends.len() - 1].to_vec(),
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Timing {
    /// Held chance `n` of a kind, when `frac(b + n·φ⁻¹)` falls below the rate.
    Golden,
    /// The rate is summed over the kind's held chances; a look at one.
    Even,
    /// A seeded draw at each held chance.
    Coin,
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Choose {
    Never,
    Cost,
    /// Information at `beta` per nat (today's rule).
    Served,
    /// Steps saved now, and what the draft teaches, in steps saved later.
    Saved,
    /// PR-REG-VOI-1's rule: the same idea on the ratio, clamped at zero.
    Voi,
    Look(Timing, f64, u32),
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Life {
    /// `Beta(1, 1)` at every reply, as served.
    Reply,
    /// Kept across the session's replies (the owner's valve kept across turns).
    Session,
    /// Kept from session to session.
    Kept,
}
/// When a belief that is given no trial leaks toward its prior.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Clock {
    Never,
    /// On every decode step that drafts nothing.
    Step,
    /// On every chance of its own that is passed over.
    Chance,
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Arm {
    pub(super) choose: Choose,
    pub(super) life: Life,
    pub(super) held: Clock,
    /// One belief per kind of held evidence, or one for all.
    pub(super) kinds: bool,
    /// The share of a belief a chance forgets; what a draft teaches is worth
    /// `1 / leak` later chances.
    pub(super) leak: f64,
}

#[derive(Default, Clone)]
pub(super) struct Out {
    pub(super) costs: Vec<u64>,
    /// Chances (a proposal that fits) at which cost alone drafts nothing,
    /// the drafts taken there, and what they cost over their tokens.
    held: u64,
    looks: u64,
    look_excess: i64,
    pub(super) drafts: u64,
    pub(super) chances: u64,
    /// Per kind: its chances, its drafts, and the chance the last draft was at.
    pub(super) tried: [[u64; 3]; KINDS],
}

/// The value of information in steps at a belief, over the paying lengths.
/// A pure function of the belief rounded to 1/32 and of the options.
pub(super) struct Value<'a> {
    pub(super) table: &'a Table,
    pub(super) memo: HashMap<(i64, i64, usize), Vec<f64>>,
}
const GRAIN: u32 = 26;
impl Value<'_> {
    fn steps(&self, l: u8) -> f64 {
        self.table[&l] as f64 / CENTI
    }
    /// (expected excess per token of the choice made now, its tokens per step)
    fn regret(&self, opts: &[u8], a: f64, b: f64) -> (f64, f64) {
        let w = beta_weights(a, b);
        let x = |i: usize| (i as f64 + 0.5) / w.len() as f64;
        let mut best = (f64::INFINITY, 0u8, 1.0);
        for &l in opts {
            let tok = 1.0 + (0..w.len()).map(|i| w[i] * en_a(l, x(i))).sum::<f64>();
            if self.steps(l) / tok < best.0 {
                best = (self.steps(l) / tok, l, tok);
            }
        }
        let rate = |l: u8, x: f64| self.steps(l) / (1.0 + en_a(l, x));
        let ex = (0..w.len())
            .map(|i| {
                let least = opts
                    .iter()
                    .map(|l| rate(*l, x(i)))
                    .fold(f64::INFINITY, f64::min);
                w[i] * (rate(best.1, x(i)) - least)
            })
            .sum();
        (ex, best.2)
    }
    /// `dV(L)` for each of `opts` (no draft first), in steps per step of memory.
    fn of(&mut self, b: &AcceptanceBelief, opts: &[u8]) -> Vec<f64> {
        let round = |x: Q32_31| (x.0 + (1 << (GRAIN - 1))) >> GRAIN;
        let at = (round(b.alpha()), round(b.beta()), opts.len());
        if let Some(v) = self.memo.get(&at) {
            return v.clone();
        }
        let real = |r: i64| (r << GRAIN) as f64 / 2_147_483_648.0;
        let (a, b) = (real(at.0), real(at.1));
        let (v0, tok) = self.regret(opts, a, b);
        let w = beta_weights(a, b);
        let out: Vec<f64> = opts
            .iter()
            .map(|&l| {
                if l == 0 {
                    return 0.0;
                }
                let v1: f64 = (0..=l)
                    .map(|n| {
                        let miss = if n < l { 1.0 } else { 0.0 };
                        let p: f64 = w
                            .iter()
                            .enumerate()
                            .map(|(i, wi)| {
                                let x = (i as f64 + 0.5) / w.len() as f64;
                                wi * x.powi(i32::from(n)) * if n < l { 1.0 - x } else { 1.0 }
                            })
                            .sum();
                        p * self.regret(opts, a + f64::from(n), b + miss).0
                    })
                    .sum();
                (v0 - v1).max(0.0) * tok
            })
            .collect();
        self.memo.insert(at, out.clone());
        out
    }
}

/// `E[N_l]` under `Beta(a, b)`.
fn tokens_expected(l: u8, a: f64, b: f64) -> f64 {
    let (mut reach, mut sum) = (1.0, 0.0);
    for k in 0..l {
        reach *= (a + f64::from(k)) / (a + b + f64::from(k));
        sum += reach;
    }
    sum
}
/// The steps a draft of `l` saves against drafting nothing, `E[N_l] - (T(l) - 1)`,
/// a token being worth the step that makes it without a draft.
fn saved(table: &Table, l: u8, a: f64, b: f64) -> f64 {
    tokens_expected(l, a, b) - (table[&l] as f64 / CENTI - 1.0)
}
/// What seeing the outcome of a draft of `l` adds to the steps saved at one
/// later chance: `E[max saved after] - max saved now`. Never negative, `saved`
/// being linear in the belief.
fn taught(table: &Table, opts: &[u8], l: u8, a: f64, b: f64) -> f64 {
    let best = |a: f64, b: f64| {
        opts.iter()
            .map(|o| saved(table, *o, a, b))
            .fold(0.0, f64::max)
    };
    let (mut reach, mut after) = (1.0, 0.0);
    for n in 0..l {
        let s = a + b + f64::from(n);
        after += reach * b / s * best(a + f64::from(n), b + 1.0);
        reach *= (a + f64::from(n)) / s;
    }
    after + reach * best(a + f64::from(l), b) - best(a, b)
}

/// `α ← 1 + λ(α − 1)`: the belief's own forgetting move with no trial.
fn leak(b: &AcceptanceBelief, keep: Q32_31) -> AcceptanceBelief {
    let kept = |x: Q32_31| {
        let gap = i128::from(x.0 - PRIOR.0) * i128::from(keep.0);
        Q32_31(PRIOR.0 + ((gap + (1i128 << 30)) >> 31) as i64)
    };
    AcceptanceBelief::starting_at(kept(b.alpha()), kept(b.beta())).expect("belief")
}

fn unit(seed: u64, t: u64) -> f64 {
    let mut x = seed.wrapping_add((t + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x ^ (x >> 31)) as f64 / 18_446_744_073_709_551_616.0
}
const PHASES: u32 = 16;

pub(super) struct Env<'a> {
    pub(super) table: &'a Table,
    /// No draft, then the paying lengths, longest first.
    pub(super) menu: Vec<u8>,
    pub(super) beta: f64,
}

/// The holding governor's slow valve, as built, and the leak of `law`,
/// chosen on the development corpus.
pub(super) const VALVE: f64 = 0.02;
pub(super) const LEAK: f64 = 0.005;

pub(super) fn run(env: &Env, value: &mut Value, sessions: &[Session], arm: Arm) -> Out {
    let mut out = Out::default();
    let keep = if arm.leak == VALVE {
        KEEP
    } else {
        Q32_31(((1.0 - arm.leak) * 2_147_483_648.0).round() as i64)
    };
    let memory = 1.0 / arm.leak;
    let mut beliefs = [AcceptanceBelief::prior(); KINDS];
    let phase = match arm.choose {
        Choose::Look(_, _, phase) => phase,
        _ => 0,
    };
    // Per kind: held chances so far, and the even schedule's running sum.
    let mut passed = [0u64; KINDS];
    let mut due = [f64::from(phase) / f64::from(PHASES); KINDS];
    for session in sessions {
        if arm.life != Life::Kept {
            beliefs = [AcceptanceBelief::prior(); KINDS];
        }
        let (mut p, mut cost, mut cut) = (0usize, 0u64, 0usize);
        while p < session.pos.len() {
            while cut < session.cuts.len() && p >= session.cuts[cut] {
                cut += 1;
                if arm.life == Life::Reply {
                    beliefs = [AcceptanceBelief::prior(); KINDS];
                }
            }
            let at = session.pos[p];
            let z = if arm.kinds {
                usize::from(at.held.kind)
            } else {
                0
            };
            let b = beliefs[z];
            let opts: Vec<u8> = env.menu.iter().copied().filter(|l| *l <= at.fit).collect();
            let mut len = 0u8;
            if opts.len() > 1 {
                out.chances += 1;
                out.tried[z][0] += 1;
                let least = |score: &dyn Fn(usize) -> f64, from: usize| {
                    let mut best = from;
                    for i in from..opts.len() {
                        if score(i) < score(best) {
                            best = i;
                        }
                    }
                    opts[best]
                };
                let (a0, b0) = (b.alpha().to_f64(), b.beta().to_f64());
                let by_cost = least(&|i| -saved(env.table, opts[i], a0, b0), 0);
                len = match arm.choose {
                    Choose::Never => 0,
                    Choose::Cost => by_cost,
                    Choose::Served => {
                        let scores: Vec<f64> = opts
                            .iter()
                            .map(|&l| {
                                let i = b.information_gain(l).expect("I").to_f64();
                                let n = b.expected_accepted(l).expect("E[N]").to_f64();
                                (env.beta * env.table[&l] as f64 / CENTI - i) / (1.0 + n)
                            })
                            .collect();
                        least(&|i| scores[i], 0)
                    }
                    Choose::Saved | Choose::Voi | Choose::Look(..) => {
                        let look = match arm.choose {
                            Choose::Look(timing, r, phase) if by_cost == 0 => {
                                let n = passed[z];
                                passed[z] += 1;
                                match timing {
                                    Timing::Golden => {
                                        let u = (u64::from(phase) << 60)
                                            .wrapping_add(n.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                        (u as f64 / 18_446_744_073_709_551_616.0) < r
                                    }
                                    Timing::Even => {
                                        due[z] += r;
                                        let fire = due[z] >= 1.0;
                                        due[z] -= f64::from(u8::from(fire));
                                        fire
                                    }
                                    Timing::Coin => {
                                        unit((u64::from(phase) << 32) + z as u64, n) < r
                                    }
                                }
                            }
                            _ => false,
                        };
                        if matches!(arm.choose, Choose::Look(..)) && !look {
                            by_cost
                        } else {
                            let scores: Vec<f64> = if arm.choose == Choose::Voi {
                                let dv = value.of(&b, &opts);
                                opts.iter()
                                    .zip(&dv)
                                    .map(|(&l, v)| {
                                        let n = b.expected_accepted(l).expect("E[N]").to_f64();
                                        (env.table[&l] as f64 / CENTI - memory * v) / (1.0 + n)
                                    })
                                    .collect()
                            } else {
                                opts.iter()
                                    .map(|&l| {
                                        let v = taught(env.table, &opts, l, a0, b0);
                                        -(saved(env.table, l, a0, b0) + memory * v)
                                    })
                                    .collect()
                            };
                            least(&|i| scores[i], usize::from(look))
                        }
                    }
                };
                let n = at.right.min(len);
                if by_cost == 0 {
                    out.held += 1;
                    if len > 0 {
                        out.looks += 1;
                        out.look_excess += env.table[&len] as i64 - 100 * (1 + i64::from(n));
                    }
                }
            }
            let n = at.right.min(len);
            if len > 0 {
                out.drafts += 1;
                out.tried[z][1] += 1;
                out.tried[z][2] = out.tried[z][0];
                beliefs[z]
                    .observe_toward((PRIOR, PRIOR), keep, len, n)
                    .expect("observe");
            } else if arm.held == Clock::Step {
                for b in &mut beliefs {
                    *b = leak(b, keep);
                }
            } else if arm.held == Clock::Chance && opts.len() > 1 {
                beliefs[z] = leak(&b, keep);
            }
            cost += env.table[&len];
            p += 1 + usize::from(n);
        }
        out.costs.push(cost);
    }
    out
}

/// PR-REG-VOI-1's arm V: a belief per reply, history across replies
/// (`Learning::Select`), `K` from the acting candidate's leak.
fn run_select(env: &Env, value: &mut Value, sessions: &[Session]) -> Out {
    let mut out = Out::default();
    let mut key = KeyLearning::default();
    for session in sessions {
        let mut stream = StreamLearning::open(&key, Learning::Select).expect("open");
        let (mut p, mut cost, mut cut) = (0usize, 0u64, 0usize);
        while p < session.pos.len() {
            while cut < session.cuts.len() && p >= session.cuts[cut] {
                cut += 1;
                stream.close(&mut key).expect("close");
                stream = StreamLearning::open(&key, Learning::Select).expect("open");
            }
            let at = session.pos[p];
            let opts: Vec<u8> = env.menu.iter().copied().filter(|l| *l <= at.fit).collect();
            let mut len = 0u8;
            if opts.len() > 1 {
                out.chances += 1;
                let acting = key.acting(Learning::Select);
                let leak = Learning::Select.candidates()[acting].leak.to_f64();
                let k = if leak > 0.02 + 1e-6 {
                    1.0 / leak
                } else {
                    1.0 / VALVE
                };
                let b = *stream.belief(acting);
                let dv = value.of(&b, &opts);
                let mut best = f64::INFINITY;
                for (&l, v) in opts.iter().zip(&dv) {
                    let n = b.expected_accepted(l).expect("E[N]").to_f64();
                    let g = (env.table[&l] as f64 / CENTI - k * v) / (1.0 + n);
                    if g < best {
                        best = g;
                        len = l;
                    }
                }
            }
            let n = at.right.min(len);
            if len > 0 {
                out.drafts += 1;
                stream.observe(&mut key, len, n).expect("observe");
            }
            cost += env.table[&len];
            p += 1 + usize::from(n);
        }
        stream.close(&mut key).expect("close");
        out.costs.push(cost);
    }
    out
}

/// Cadence's rule: an acceptance curve by draft position, fitted once on
/// FIT drafted at the longest paying length, never updated.
fn fit_curve(env: &Env, fit: &[Session]) -> Vec<f64> {
    let longest = usize::from(env.menu[1]);
    let mut seen = vec![(0u64, 0u64); longest];
    for session in fit {
        let mut p = 0;
        while p < session.pos.len() {
            let at = session.pos[p];
            let len = env.menu.iter().copied().skip(1).find(|l| *l <= at.fit);
            let len = usize::from(len.unwrap_or(0));
            let n = usize::from(at.right).min(len);
            for (i, c) in seen.iter_mut().enumerate().take(len.min(n + 1)) {
                c.1 += 1;
                c.0 += u64::from(i < n);
            }
            p += 1 + n;
        }
    }
    seen.iter()
        .map(|(a, n)| if *n > 0 { *a as f64 / *n as f64 } else { 0.0 })
        .collect()
}
fn run_curve(env: &Env, sessions: &[Session], curve: &[f64]) -> Out {
    let rate = |l: u8| {
        let (mut reach, mut e) = (1.0, 1.0);
        for c in &curve[..usize::from(l)] {
            reach *= c;
            e += reach;
        }
        env.table[&l] as f64 / e
    };
    run_plain(env, sessions, |opts, _| {
        *opts
            .iter()
            .min_by(|a, b| rate(**a).total_cmp(&rate(**b)))
            .expect("an option")
    })
}
/// Walks with a rule that sees only the options and the reply's start.
pub(super) fn run_plain(
    env: &Env,
    sessions: &[Session],
    mut choose: impl FnMut(&[u8], Pos) -> u8,
) -> Out {
    let mut out = Out::default();
    for session in sessions {
        let (mut p, mut cost) = (0usize, 0u64);
        while p < session.pos.len() {
            let at = session.pos[p];
            let opts: Vec<u8> = env.menu.iter().copied().filter(|l| *l <= at.fit).collect();
            let len = if opts.len() > 1 {
                out.chances += 1;
                choose(&opts, at)
            } else {
                0
            };
            out.drafts += u64::from(len > 0);
            cost += env.table[&len];
            p += 1 + usize::from(at.right.min(len));
        }
        out.costs.push(cost);
    }
    out
}

/// A bandit's arm: summed reward and plays.
type Plays = HashMap<u8, (f64, f64)>;
fn play(plays: &mut Plays, env: &Env, len: u8, n: u8) {
    let top = env
        .menu
        .iter()
        .map(|l| (1.0 + f64::from(*l)) * CENTI / env.table[l] as f64)
        .fold(0.0, f64::max);
    let a = plays.entry(len).or_insert((0.0, 0.0));
    a.0 += (1.0 + f64::from(n)) * CENTI / env.table[&len] as f64 / top;
    a.1 += 1.0;
}
fn mean(plays: &Plays, l: u8) -> f64 {
    plays.get(&l).map_or(f64::INFINITY, |a| a.0 / a.1)
}
/// UCB1 over the options (BanditSpec's rule, written from the paper, arXiv
/// 2505.15141): emptied at every session, or per kind and kept.
pub(super) fn run_ucb(env: &Env, sessions: &[Session], kinds: bool) -> Out {
    let mut all = Out::default();
    let mut tables = vec![Plays::new(); KINDS];
    for session in sessions {
        if !kinds {
            tables[0].clear();
        }
        let one = std::slice::from_ref(session);
        let got = run_plain(env, one, |opts, at| {
            let plays = &mut tables[if kinds { usize::from(at.held.kind) } else { 0 }];
            let total: f64 = plays.values().map(|a| a.1).sum::<f64>().max(1.0);
            let index = |l: u8| match plays.get(&l) {
                Some(a) => a.0 / a.1 + (2.0 * total.ln() / a.1).sqrt(),
                None => f64::INFINITY,
            };
            let mut order = opts.to_vec();
            order.sort_unstable();
            let mut best = order[0];
            for &l in &order {
                if index(l) > index(best) {
                    best = l;
                }
            }
            play(plays, env, best, at.right.min(best));
            best
        });
        all.costs.extend(got.costs);
        all.drafts += got.drafts;
        all.chances += got.chances;
    }
    all
}
pub(super) fn total(out: &Out) -> u64 {
    out.costs.iter().sum()
}
/// SuffixDecoding's two rules on this drafter's one chain (arXiv 2411.04975
/// v3): at most `alpha` times the match length, and only when the summed
/// score of what is drafted is above `tau`.
pub(super) fn run_suffix(env: &Env, sessions: &[Session], alpha: f64, tau: f64) -> Out {
    run_plain(env, sessions, |opts, at| {
        let most = alpha * f64::from(at.held.matched);
        let len = opts.iter().copied().filter(|l| f64::from(*l) <= most).max();
        let len = len.expect("no draft");
        if f64::from(at.held.score[usize::from(len)]) > tau {
            len
        } else {
            0
        }
    })
}
pub(super) fn fit_suffix(env: &Env, fit: &[Session]) -> (f64, f64) {
    let mut best = (u64::MAX, 0.0, 0.0);
    for alpha in [0.25, 0.5, 1.0, 2.0, 4.0] {
        for quarter in 0..12 {
            let tau = f64::from(quarter) * 0.25;
            let cost = total(&run_suffix(env, fit, alpha, tau));
            if cost < best.0 {
                best = (cost, alpha, tau);
            }
        }
    }
    (best.1, best.2)
}
/// The length of least summed steps per token for each kind over FIT's
/// positions, each option where it fits.
pub(super) fn fit_table(env: &Env, fit: &[Session]) -> [u8; KINDS] {
    let mut sums = vec![[(0u64, 0u64); 16]; KINDS];
    for at in fit.iter().flat_map(|s| &s.pos).filter(|at| at.fit > 0) {
        for &l in env.menu.iter().filter(|l| **l <= at.fit) {
            let c = &mut sums[usize::from(at.held.kind)][usize::from(l)];
            c.0 += env.table[&l];
            c.1 += 1 + u64::from(at.right.min(l));
        }
    }
    std::array::from_fn(|z| {
        let rate = |l: u8| {
            let c = sums[z][usize::from(l)];
            c.0 as f64 / c.1.max(1) as f64 + if c.1 == 0 { 1e9 } else { 0.0 }
        };
        let mut best = 0;
        for &l in &env.menu {
            if rate(l) < rate(best) {
                best = l;
            }
        }
        best
    })
}
/// Nightjar's Algorithm 1 at one batch size (arXiv 2512.22420 v4): bins of
/// `sqrt(H)` rounds inside blocks of `H = 2^(j-1)`, a bin explores a random
/// arm with chance `1/b`, else plays the best mean; statistics kept.
fn run_nightjar(env: &Env, sessions: &[Session], seed: u64) -> Out {
    let mut all = Out::default();
    for (s, session) in sessions.iter().enumerate() {
        let mut plays = Plays::new();
        let mut rng = Rng(seed.wrapping_mul(1 << 20) + s as u64);
        let (mut j, mut b, mut tau, mut arm) = (1u32, 1u64, 1u64, 0u8);
        let one = std::slice::from_ref(session);
        let got = run_plain(env, one, |opts, at| {
            let h = 1u64 << (j - 1).min(40);
            let root = (h as f64).sqrt();
            if tau == 1 {
                arm = if rng.below(1 << 32) as f64 / 4_294_967_296.0 < 1.0 / b as f64 {
                    env.menu[rng.below(env.menu.len() as u64) as usize]
                } else {
                    *env.menu
                        .iter()
                        .max_by(|x, y| {
                            let v = |l: u8| plays.get(&l).map_or(0.0, |_| mean(&plays, l));
                            v(**x).total_cmp(&v(**y))
                        })
                        .expect("an arm")
                };
            }
            // The bin's arm, or the longest that fits below it.
            let len = *opts.iter().filter(|l| **l <= arm).max().expect("no draft");
            play(&mut plays, env, len, at.right.min(len));
            tau += 1;
            if tau as f64 > root {
                b += 1;
                tau = 1;
                if b as f64 > root {
                    j += 1;
                    b = 1;
                }
            }
            len
        });
        all.costs.extend(got.costs);
        all.drafts += got.drafts;
        all.chances += got.chances;
    }
    all
}

/// Relative change of the summed steps, paired bootstrap over sessions.
pub(super) fn change(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    let point = a.iter().sum::<f64>() / b.iter().sum::<f64>() - 1.0;
    let mut rng = Rng(BOOT_SEED);
    let mut draws: Vec<f64> = (0..BOOT)
        .map(|_| {
            let (mut x, mut y) = (0.0, 0.0);
            for _ in 0..a.len() {
                let i = rng.below(a.len() as u64) as usize;
                x += a[i];
                y += b[i];
            }
            x / y - 1.0
        })
        .collect();
    draws.sort_by(f64::total_cmp);
    (point, draws[BOOT * 25 / 1000], draws[BOOT * 975 / 1000 - 1])
}

/// A recorded corpus as positions: the store's proposal at each one.
pub(super) struct Text {
    pub(super) table: Table,
    pub(super) beta: f64,
    pub(super) home: Vec<Vec<u32>>,
    pub(super) fit: Vec<Session>,
    pub(super) test: Vec<Session>,
}
pub(super) fn read_text(args: &[String]) -> Text {
    let dir = PathBuf::from(&args[0]);
    let program = om_discover::vocabulary(&dir)
        .and_then(|v| om_transduce::compile(&v))
        .unwrap_or_else(|e| panic!("tokenizer in {}: {e:?}", dir.display()));
    let table = read_table(&args[1], &args[2], &args[3]);
    let beta: f64 = args[4].parse().expect("beta");
    // Sessions as (tokens, where each reply ends).
    let load = |list: &str| -> Vec<(Vec<u32>, Vec<usize>)> {
        std::fs::read_to_string(list)
            .unwrap_or_else(|e| panic!("{list}: {e}"))
            .lines()
            .map(|line| {
                let (mut text, mut ends) = (Vec::new(), Vec::new());
                for f in line.split('\t') {
                    let data = std::fs::read(f).unwrap_or_else(|e| panic!("{f}: {e}"));
                    text.extend(
                        program
                            .ingress(&data)
                            .unwrap_or_else(|e| panic!("{f}: {e:?}"))
                            .ids,
                    );
                    ends.push(text.len());
                }
                (text, ends)
            })
            .collect()
    };
    let home: Vec<Vec<u32>> = load(&args[5]).into_iter().map(|s| s.0).collect();
    let mut texts = load(&args[6]);
    let split = texts.len();
    texts.extend(load(&args[7]));
    let grow = args[8] == "grow";
    let whole = Home::new(&home);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((text, ends)) = texts.get(i) else {
                    return;
                };
                let s = if grow {
                    let mut streams = home.clone();
                    streams.extend(texts[..i].iter().map(|t| t.0.clone()));
                    positions(&Home::new(&streams), text, ends)
                } else {
                    positions(&whole, text, ends)
                };
                done.lock().expect("lock").push((i, s));
            });
        }
    });
    let mut done = done.into_inner().expect("lock");
    done.sort_by_key(|(i, _)| *i);
    let mut fit: Vec<Session> = done.into_iter().map(|(_, s)| s).collect();
    let test = fit.split_off(split);
    Text {
        table,
        beta,
        home,
        fit,
        test,
    }
}

pub fn main(args: &[String]) -> ExitCode {
    if args.len() != 9 || !matches!(args[8].as_str(), "fixed" | "grow") {
        eprintln!("usage: update-rule-diag law <tokenizer dir> <R-042 summary.txt> <checkpoint> <context> <beta> <home.list> <fit.list> <test.list> <fixed|grow>");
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
        "table {:?} options {:?} beta {beta} leak {LEAK} valve {VALVE} phases {PHASES} bootstrap {BOOT} seed {BOOT_SEED:#x}",
        table, env.menu
    );
    println!(
        "store {} home sessions {} tokens {}  fit sessions {} tokens {}  test sessions {} replies {} tokens {}",
        args[8],
        home.len(),
        home.iter().map(Vec::len).sum::<usize>(),
        fit.len(),
        tokens(&fit),
        test.len(),
        test.iter().map(|s| s.cuts.len() + 1).sum::<usize>(),
        tokens(&test)
    );
    let law = Arm {
        choose: Choose::Saved,
        life: Life::Kept,
        held: Clock::Chance,
        kinds: true,
        leak: LEAK,
    };
    let on_fit = run(&env, &mut value, &fit, law);
    let r = on_fit.looks as f64 / on_fit.held.max(1) as f64;
    let curve = fit_curve(&env, &fit);
    let (alpha, tau) = fit_suffix(&env, &fit);
    let lengths = fit_table(&env, &fit);
    println!(
        "FIT: law looks {} of {} held chances, rate {r:.5}; curve {:?}; suffix alpha {alpha} tau {tau}; table {lengths:?}",
        on_fit.looks,
        on_fit.held,
        curve
            .iter()
            .map(|c| (c * 1e4).round() / 1e4)
            .collect::<Vec<_>>()
    );
    let mut arms: Vec<(String, Vec<f64>)> = Vec::new();
    let mut tried: Vec<(String, [[u64; 3]; KINDS])> = Vec::new();
    let total = tokens(&test) as f64;
    let mut add = |name: &str, runs: Vec<Out>| {
        let k = runs.len() as f64;
        let costs: Vec<f64> = (0..test.len())
            .map(|i| runs.iter().map(|o| o.costs[i] as f64).sum::<f64>() / CENTI / k)
            .collect();
        let sum = |f: &dyn Fn(&Out) -> f64| runs.iter().map(f).sum::<f64>() / k;
        println!(
            "ARM {name:<12} steps/token {:.5} drafts {:.1} chances {:.1} held {:.1} looks {:.1} look-rate {:.5} look-excess/tok {:+.5} spread {:.5}",
            costs.iter().sum::<f64>() / total,
            sum(&|o| o.drafts as f64),
            sum(&|o| o.chances as f64),
            sum(&|o| o.held as f64),
            sum(&|o| o.looks as f64),
            sum(&|o| o.looks as f64) / sum(&|o| o.held as f64).max(1.0),
            sum(&|o| o.look_excess as f64) / CENTI / total,
            {
                let each: Vec<f64> = runs
                    .iter()
                    .map(|o| o.costs.iter().sum::<u64>() as f64 / CENTI / total)
                    .collect();
                each.iter().copied().fold(0.0, f64::max)
                    - each.iter().copied().fold(f64::INFINITY, f64::min)
            }
        );
        arms.push((name.to_string(), costs));
        if ["law", "frozen"].contains(&name) {
            tried.push((name.to_string(), runs[0].tried));
        }
    };
    let one_change = [
        ("law", law),
        (
            "one",
            Arm {
                kinds: false,
                ..law
            },
        ),
        (
            "frozen",
            Arm {
                held: Clock::Never,
                ..law
            },
        ),
        (
            "step",
            Arm {
                held: Clock::Step,
                ..law
            },
        ),
        (
            "session",
            Arm {
                life: Life::Session,
                ..law
            },
        ),
        ("valve", Arm { leak: VALVE, ..law }),
        (
            "ratio",
            Arm {
                leak: VALVE,
                choose: Choose::Voi,
                ..law
            },
        ),
        (
            "nats",
            Arm {
                leak: VALVE,
                choose: Choose::Served,
                ..law
            },
        ),
        (
            "cost",
            Arm {
                choose: Choose::Cost,
                ..law
            },
        ),
        (
            "never",
            Arm {
                choose: Choose::Never,
                ..law
            },
        ),
        (
            "served",
            Arm {
                choose: Choose::Served,
                life: Life::Reply,
                held: Clock::Never,
                kinds: false,
                leak: VALVE,
            },
        ),
    ];
    for (name, arm) in one_change {
        add(name, vec![run(&env, &mut value, &test, arm)]);
    }
    for (name, timing) in [
        ("golden", Timing::Golden),
        ("even", Timing::Even),
        ("coin", Timing::Coin),
    ] {
        let runs = (0..PHASES)
            .map(|phase| {
                let choose = Choose::Look(timing, r, phase);
                run(&env, &mut value, &test, Arm { choose, ..law })
            })
            .collect();
        add(name, runs);
    }
    add("select", vec![run_select(&env, &mut value, &test)]);
    add("curve", vec![run_curve(&env, &test, &curve)]);
    add("suffix", vec![run_suffix(&env, &test, alpha, tau)]);
    let least = |opts: &[u8], cost: &dyn Fn(u8) -> f64| {
        let by = |a: &&u8, b: &&u8| cost(**a).total_cmp(&cost(**b));
        *opts.iter().min_by(by).expect("an option")
    };
    add(
        "votes",
        vec![run_plain(&env, &test, |opts, at| {
            least(opts, &|l| {
                env.table[&l] as f64 / (1.0 + f64::from(at.held.score[usize::from(l)]))
            })
        })],
    );
    add(
        "table",
        vec![run_plain(&env, &test, |opts, at| {
            let most = lengths[usize::from(at.held.kind)];
            *opts.iter().filter(|l| **l <= most).max().expect("no draft")
        })],
    );
    add("ucb", vec![run_ucb(&env, &test, false)]);
    add("ucb-kind", vec![run_ucb(&env, &test, true)]);
    add(
        "nightjar",
        (0..u64::from(PHASES))
            .map(|b| run_nightjar(&env, &test, b + 1))
            .collect(),
    );
    for l in env.menu.iter().skip(1) {
        add(
            &format!("fixed-{l}"),
            vec![run_plain(&env, &test, |opts, _| {
                *opts.iter().filter(|x| *x <= l).max().expect("no draft")
            })],
        );
    }
    add(
        "known-token",
        vec![run_plain(&env, &test, |opts, at| {
            least(opts, &|l| {
                env.table[&l] as f64 / (1.0 + f64::from(at.right.min(l)))
            })
        })],
    );
    for z in 0..KINDS {
        let mut c = [0u64; 4];
        for at in test.iter().flat_map(|s| &s.pos) {
            if at.fit > 0 && usize::from(at.held.kind) == z {
                c[0] += 1;
                for (i, c) in c[1..].iter_mut().enumerate() {
                    *c += u64::from(usize::from(at.right) > i);
                }
            }
        }
        let share = |i: usize| c[i] as f64 / c[0].max(1) as f64;
        println!(
            "KIND match {:<5} votes {:<5} positions {:>6} first right {:.3} two {:.3} three {:.3}",
            ["3", "4-5", "6-8", "9-16", "17+"][z / 3],
            ["one", "split", "same"][z % 3],
            c[0],
            share(1),
            share(2),
            share(3)
        );
    }
    for (name, kinds) in &tried {
        for (z, [chances, drafts, last]) in kinds.iter().enumerate() {
            println!(
                "TRIED {name:<7} match {:<5} votes {:<5} chances {chances:>6} drafts {drafts:>6} last at chance {last:>6}",
                ["3", "4-5", "6-8", "9-16", "17+"][z / 3],
                ["one", "split", "same"][z % 3],
            );
        }
    }
    let of = |n: &str| &arms.iter().find(|(a, _)| a == n).expect("arm").1;
    for (x, y) in [
        ("law", "never"),
        ("law", "served"),
        ("law", "select"),
        ("law", "curve"),
        ("law", "suffix"),
        ("law", "ucb"),
        ("law", "nightjar"),
        ("law", "one"),
        ("law", "frozen"),
        ("law", "step"),
        ("law", "session"),
        ("law", "valve"),
        ("valve", "ratio"),
        ("valve", "nats"),
        ("law", "cost"),
        ("law", "ucb-kind"),
        ("law", "table"),
        ("law", "votes"),
        ("law", "golden"),
        ("law", "even"),
        ("law", "coin"),
        ("golden", "coin"),
        ("golden", "even"),
    ] {
        let (p, lo, hi) = change(of(x), of(y));
        println!(
            "CMP {x} vs {y} {:+.3}% [{:+.3}%, {:+.3}%]",
            p * 100.0,
            lo * 100.0,
            hi * 100.0
        );
    }
    ExitCode::SUCCESS
}
