//! Stage 1 of PR-REG-LEARN-1 (ONE_MIND.md §6): does the regulator with its
//! history choose draft lengths better than the same build with history
//! withheld? Real Qwen3.5-0.8B token streams, the served drafter's store
//! rule (`om_torus::recall_store`, rule freq), the real `om-regulator`.
//!
//! Text as its own model, as in `scripts/bench/recall_store`: a drafted
//! token is accepted while it equals the next token of the text. A step that
//! drafts `L` tokens costs `T(L)` decode steps, read from the frozen reader's
//! output of PR-SPEC-S1 (ledger R-042); the outcome is steps per token. No
//! model runs here and nothing is timed: this is a count, not a speed.
//!
//! The regulator arms make the calls `om-drive`'s lane makes from the
//! throttle on (`throttle`, `belief`, a version-2 speculation decision,
//! `observe_engine`, `release`); Propose is not made (no proposal header
//! exists without a served run). The regulator runs in Shadow and the walk
//! takes the option it proposes: Acting refuses the decision while beta and
//! the weights carry the label uncalibrated, so this is what the regulator
//! would choose, applied here, and not a served acting run. Arms C and B
//! are baselines written here.
//!
//! DIAGNOSIS, EXPLORATORY (2026-12-23, after R-053). A copy of
//! `scripts/bench/update_rule` (the frozen stage-1 runner, unchanged) with
//! counters on every decision and three more ways of choosing, all on the
//! same replies: `c` cost only (the information term ignored), `v` the
//! information credited in steps at the belief in force (`K * dV(L) * tokens
//! per step`, the S(L) of `scripts/verify/beta_voi.py`, K = 50), `k` the same
//! with K = 1/leak of the acting candidate. The variants choose in f64 and do
//! not go through `regulator.decide`; beliefs are still the regulator's.
//! Nothing here is a preregistered result: TEST had been read before it ran.
//!
//! Usage: update-rule-bench <tokenizer dir> <R-042 summary.txt> <checkpoint>
//!        <context> <beta> NAME=home.list:held.list ...
//!
//! Provenance: written in this repository, 2026-12-23, from scripts/bench/update_rule.

use om_ir::digest::Digest32;
use om_ir::q32::Q32_31;
use om_regulator::ir::regulator::{
    Bases, Calibration, Decision, DecisionPoint, Mode, PlanAction, PlanCost, PlanOption, Policy,
    PolicyVersion, ProposerKey, SeqId, Subject, ThrottleRule, Weights, MAX_DRAFTS,
};
use om_regulator::learning::{Candidate, KeyLearning, Learning};
use om_regulator::{replay_with, Regulator, RegulatorLog};
use om_torus::recall_store::{Pieces, Rule, ScopeCursor, Store, Verdict, CARD_PARAMS};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

mod balance;
mod law;

/// The draft lengths R-042 sat (rows 2, 4, 8, 16), longest first: the
/// longest that fits the proposal is the default, as the lane's default is
/// the proposal.
const LENGTHS: [u8; 4] = [15, 7, 3, 1];
/// Cost is carried as hundredths of a decode step (R-042 prints two
/// decimals) at a weight of one hundredth.
const CENTI: f64 = 100.0;
/// Reply lengths, in tokens.
const REPLIES: [usize; 2] = [32, 128];
const BOOT: usize = 10_000;
const BOOT_SEED: u64 = 0x5EED_0C01;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (x ^ (x >> 31)) % n
    }
}

/// `T(L)` in hundredths of a step, `L` in 0, 1, 3, 7, 15.
type Table = BTreeMap<u8, u64>;

/// A decimal to Q32.31 as `om-server --efe-beta` converts it.
fn q(x: f64) -> Q32_31 {
    Q32_31((x * 2_147_483_648.0).round() as i64)
}

fn read_table(path: &str, checkpoint: &str, context: &str) -> Table {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut table = Table::new();
    let mut inside = false;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("checkpoint ") {
            inside = rest.split(':').next() == Some(checkpoint);
            continue;
        }
        let w: Vec<&str> = line.split_whitespace().collect();
        if !inside || w.len() < 4 || w[0] != format!("P={context}") || w[2] != "full:" {
            continue;
        }
        let rows: u8 = w[1]
            .strip_prefix("M=")
            .and_then(|m| m.parse().ok())
            .expect("M=");
        let at = w.iter().position(|x| *x == "cost").expect("cost column");
        let cost: f64 = w[at + 1].parse().expect("cost");
        table.insert(rows - 1, (cost * CENTI).round() as u64);
    }
    table.insert(0, CENTI as u64);
    let have: Vec<u8> = table.keys().copied().collect();
    assert_eq!(
        have,
        [0, 1, 3, 7, 15],
        "{path}: {checkpoint} P={context} has lengths {have:?}"
    );
    table
}

/// One reply: `len` tokens of stream `file` from `start`, on lane `key`.
#[derive(Clone, Copy)]
struct Reply {
    key: u8,
    file: usize,
    start: usize,
    len: usize,
}

struct Lane<'a> {
    store: &'a Store,
    files: &'a [Vec<u32>],
    /// How the store is read (the card's rule is freq).
    rule: Rule,
    /// What earlier drafts got right and wrong, where the run keeps one.
    ledger: Option<&'a std::cell::RefCell<Ledger>>,
    /// The learning store that answers in place of `store`, where one is kept whole.
    minter: Option<&'a Minter>,
}

/// Context lengths a ledger entry is kept under, longest first.
const LEDGER_KEYS: [usize; 2] = [8, 3];

/// The outcome ledger of a run: for a context tail and a token drafted after
/// it, how often verification accepted the token and how often it refused it;
/// and, at each refusal, the token that was right (counted as accepted).
/// A drafted token with more refusals than acceptances under the longest tail
/// that has seen it is withdrawn, and the tail's best-attested token, when it
/// has more acceptances than refusals, is drafted in its place.
#[derive(Default)]
struct Ledger {
    seen: std::collections::HashMap<Vec<u32>, Vec<(u32, u32, u32)>>,
    vetoes: u64,
    corrections: u64,
}
enum Judged {
    Keep,
    Veto(Option<u32>),
}
impl Ledger {
    fn note(&mut self, ctx: &[u32], tok: u32, ok: bool) {
        for k in LEDGER_KEYS {
            if ctx.len() < k {
                continue;
            }
            let row = self.seen.entry(ctx[ctx.len() - k..].to_vec()).or_default();
            let at = match row.iter().position(|e| e.0 == tok) {
                Some(at) => at,
                None => {
                    row.push((tok, 0, 0));
                    row.len() - 1
                }
            };
            if ok {
                row[at].1 += 1;
            } else {
                row[at].2 += 1;
            }
        }
    }
    /// The best-attested token after `ctx`: most acceptances over refusals,
    /// under the longest tail that has one.
    fn best(&self, ctx: &[u32]) -> Option<u32> {
        for k in LEDGER_KEYS {
            if ctx.len() < k {
                continue;
            }
            if let Some(row) = self.seen.get(&ctx[ctx.len() - k..]) {
                let top = row
                    .iter()
                    .filter(|e| e.1 > e.2)
                    .max_by_key(|e| (e.1 - e.2, std::cmp::Reverse(e.0)));
                if let Some(e) = top {
                    return Some(e.0);
                }
            }
        }
        None
    }
    fn judge(&self, ctx: &[u32], tok: u32) -> Judged {
        for k in LEDGER_KEYS {
            if ctx.len() < k {
                continue;
            }
            let Some(row) = self.seen.get(&ctx[ctx.len() - k..]) else {
                continue;
            };
            if let Some(e) = row.iter().find(|e| e.0 == tok) {
                if e.2 > e.1 {
                    let other = row
                        .iter()
                        .filter(|o| o.0 != tok && o.1 > o.2)
                        .max_by_key(|o| (o.1 - o.2, std::cmp::Reverse(o.0)))
                        .map(|o| o.0);
                    return Judged::Veto(other);
                }
                return Judged::Keep;
            }
        }
        Judged::Keep
    }
}

/// What the drafter proposes at `p`, and the options that fit it.
fn proposal(lane: &Lane, r: &Reply, p: usize) -> Vec<u32> {
    let text = &lane.files[r.file];
    let verdict = match lane.minter {
        Some(m) if m.pieces.is_some() => m.read(r.file, &text[..p]),
        _ => lane.store.read(&text[..p], lane.rule, None),
    };
    let mut tokens = match verdict {
        Verdict::Recall { mut tokens, .. } => {
            tokens.truncate(usize::from(MAX_DRAFTS));
            tokens
        }
        Verdict::Hold | Verdict::Miss => Vec::new(),
    };
    let Some(ledger) = lane.ledger else {
        return tokens;
    };
    let mut ledger = ledger.borrow_mut();
    let mut ctx: Vec<u32> = text[p.saturating_sub(LEDGER_KEYS[0])..p].to_vec();
    if tokens.is_empty() {
        if let Some(c) = ledger.best(&ctx) {
            ledger.corrections += 1;
            tokens.push(c);
        }
        return tokens;
    }
    for at in 0..tokens.len() {
        match ledger.judge(&ctx, tokens[at]) {
            Judged::Keep => ctx.push(tokens[at]),
            Judged::Veto(other) => {
                ledger.vetoes += 1;
                tokens.truncate(at);
                if let Some(c) = other {
                    ledger.corrections += 1;
                    tokens.push(c);
                }
                break;
            }
        }
    }
    tokens
}

fn accepted(lane: &Lane, r: &Reply, p: usize, draft: &[u32]) -> usize {
    let text = &lane.files[r.file][p..r.start + r.len];
    draft.iter().zip(text).take_while(|(d, y)| d == y).count()
}

/// Walks one reply. `choose(position, lengths that fit)` returns the draft
/// length taken; `seen(length, accepted)` is told the outcome of a draft.
/// Returns the reply's cost in hundredths of a step.
fn walk(
    lane: &Lane,
    r: &Reply,
    table: &Table,
    choose: impl FnMut(&[u8]) -> u8,
    mut seen: impl FnMut(u8, u8),
) -> u64 {
    walk_at(lane, r, table, choose, |_, len, n, _| seen(len, n))
}

/// [`walk`], with the position of the draft given to `seen` first.
fn walk_at(
    lane: &Lane,
    r: &Reply,
    table: &Table,
    mut choose: impl FnMut(&[u8]) -> u8,
    mut seen: impl FnMut(usize, u8, u8, Option<u32>),
) -> u64 {
    let (mut p, end, mut cost) = (r.start, r.start + r.len, 0u64);
    while p < end {
        let draft = proposal(lane, r, p);
        let fit: Vec<u8> = LENGTHS
            .into_iter()
            .filter(|l| usize::from(*l) <= draft.len())
            .collect();
        let len = if fit.is_empty() { 0 } else { choose(&fit) };
        let n = accepted(lane, r, p, &draft[..usize::from(len)]);
        if len > 0 {
            seen(
                p,
                len,
                n as u8,
                draft.get(n).copied().filter(|_| n < usize::from(len)),
            );
        }
        cost += table[&len];
        p += (n + 1).min(end - p);
    }
    cost
}

const CELLS: usize = 400;
fn beta_weights(a: f64, b: f64) -> Vec<f64> {
    let mut w: Vec<f64> = (0..CELLS)
        .map(|i| {
            let x = (i as f64 + 0.5) / CELLS as f64;
            ((a - 1.0) * x.ln() + (b - 1.0) * (1.0 - x).ln()).exp()
        })
        .collect();
    let s: f64 = w.iter().sum();
    for x in &mut w {
        *x /= s;
    }
    w
}
fn en_a(l: u8, a: f64) -> f64 {
    let mut s = 0.0;
    let mut p = 1.0;
    for _ in 0..l {
        p *= a;
        s += p;
    }
    s
}
/// (expected excess per token of the cost-only choice over knowing a, tokens per step of that choice)
fn v_of(table: &Table, opts: &[u8], a: f64, b: f64) -> (f64, f64) {
    let w = beta_weights(a, b);
    let post = |l: u8| {
        w.iter()
            .enumerate()
            .map(|(i, wi)| wi * en_a(l, (i as f64 + 0.5) / CELLS as f64))
            .sum::<f64>()
    };
    let mut lh = 0u8;
    let mut best = f64::INFINITY;
    for &l in opts {
        let r = table[&l] as f64 / CENTI / (1.0 + post(l));
        if r < best {
            best = r;
            lh = l;
        }
    }
    let mut ex = 0.0;
    for (i, wi) in w.iter().enumerate() {
        let x = (i as f64 + 0.5) / CELLS as f64;
        let rate = |l: u8| table[&l] as f64 / CENTI / (1.0 + en_a(l, x));
        let m = opts.iter().map(|l| rate(*l)).fold(f64::INFINITY, f64::min);
        ex += wi * (rate(lh) - m);
    }
    (ex, 1.0 + post(lh))
}
/// S(L)/K: one-step value of information of drafting l, in steps per draft step of memory.
fn dv_steps(table: &Table, opts: &[u8], l: u8, a: f64, b: f64) -> f64 {
    if l == 0 {
        return 0.0;
    }
    let (v0, tok) = v_of(table, opts, a, b);
    let w = beta_weights(a, b);
    let mut v1 = 0.0;
    for n in 0..=l {
        let pn: f64 = w
            .iter()
            .enumerate()
            .map(|(i, wi)| {
                let x = (i as f64 + 0.5) / CELLS as f64;
                wi * x.powi(i32::from(n)) * if n < l { 1.0 - x } else { 1.0 }
            })
            .sum();
        v1 += pn
            * v_of(
                table,
                opts,
                a + f64::from(n),
                b + if n < l { 1.0 } else { 0.0 },
            )
            .0;
    }
    (v0 - v1).max(0.0) * tok
}

fn policy() -> Policy {
    // om-drive's lane policy (`lane_regulator_policy`): base 16, the
    // proportional rule, rho one half uncalibrated. Weights: cost only, in
    // hundredths of a step.
    let weights =
        Weights::new(Q32_31::ZERO, Q32_31::ZERO, q(1.0 / CENTI), Q32_31::ZERO).expect("weights");
    Policy::new(
        PolicyVersion(1),
        Bases::new(MAX_DRAFTS, 1).expect("bases"),
        // Shadow: Acting refuses an uncalibrated weight or beta
        // (`regulator.decide`), and `Calibration` has no other label yet.
        // The walk takes the verdict's `proposed` option, which is the
        // option Acting would choose.
        Mode::Shadow,
        ThrottleRule::Proportional,
        1,
        Calibration::Uncalibrated {
            value: Q32_31::HALF,
        },
        Calibration::Uncalibrated { value: weights },
    )
    .expect("policy")
}

fn key(n: u8) -> ProposerKey {
    ProposerKey([n; 32])
}

#[derive(Default, Clone)]
struct Diag {
    decisions: u64,            // positions with a proposal
    chosen: BTreeMap<u8, u64>, // length taken
    explore: u64,              // drafted, cost-only argmin said 0
    explore_excess: i64,       // sum T(L) - 100*(1+n) over those
    exploit: u64,
    exploit_excess: i64,
    first_explore: u64, // explore drafts that are the stream's first draft
    mean_sum: f64,
    first_ok: u64,                      // belief mean at drafts vs first token accepted
    by_step: BTreeMap<u64, (u64, i64)>, // draft index in stream (capped 8) -> count, excess
    failures: u64,                      // wrong draft tokens with three tokens of context
    repeat_failures: u64, // of those, the same context and wrong token as an earlier one
    failed: std::collections::HashSet<[u32; 4]>,
    /// Failures at a position, with a wrong token, that failed so before in this run.
    exact_repeats: u64,
    failed_at: std::collections::HashSet<(u8, usize, usize, u32)>,
}
#[derive(Clone, Copy, PartialEq)]
enum Pick {
    Regulator,
    CostOnly,
    Voi { k_from_leak: bool },
}
/// What a minting store takes in after a reply (PR-REG-MINT-1). `All`: the
/// whole verified reply. `Misses`: only a window around each token a draft
/// got wrong, so a run that never drafts mints nothing.
#[derive(Clone, Copy, PartialEq)]
enum Mint {
    All,
    Misses,
    /// Nothing: a frozen store read through the same door.
    Nothing,
    /// The text the sequence holds so far, whole: the file's stream is kept from
    /// its first token to the end of the verified reply, so every learned token
    /// keeps the scopes that enclose it (a cut span loses them).
    Whole,
}
/// Tokens of context kept before a minted span, and tokens kept from a miss on.
const MINT_CTX: usize = 16;
const MINT_AFTER: usize = 16;
/// The store is rebuilt once this many minted tokens are waiting.
const MINT_BATCH: usize = 4096;
struct Minter {
    mode: Mint,
    streams: Vec<Vec<u32>>,
    store: Store,
    pending: usize,
    minted_tokens: usize,
    minted_spans: usize,
    rebuilds: usize,
    rule: Rule,
    ledger: Option<std::cell::RefCell<Ledger>>,
    /// After this many replies everything minted is taken in at once (0: never).
    flush_at: usize,
    done: usize,
    /// The tokenizer's bytes, for the scope read (transfer arms only).
    pieces: Option<Pieces>,
    /// Leave a file's own learned text out of its reads: only what was learned
    /// in OTHER files can answer.
    others_only: bool,
    /// Where each file's learned stream is ([`Mint::Whole`]).
    own: std::collections::HashMap<usize, u32>,
    cursors: std::cell::RefCell<std::collections::HashMap<usize, ScopeCursor>>,
}
impl Minter {
    fn build(&self) -> Store {
        match &self.pieces {
            Some(p) => Store::build_with_pieces(CARD_PARAMS, &self.streams, p.clone()),
            None => Store::build(CARD_PARAMS, &self.streams),
        }
        .expect("store")
    }
    fn read(&self, file: usize, ctx: &[u32]) -> Verdict {
        let exclude = if self.others_only {
            self.own
                .get(&file)
                .copied()
                .filter(|&s| (s as usize) < self.store.streams())
        } else {
            None
        };
        if self.rule != Rule::Scope {
            return self.store.read(ctx, self.rule, exclude);
        }
        let mut cursors = self.cursors.borrow_mut();
        let cur = cursors
            .entry(file)
            .or_insert_with(|| self.store.scope_cursor());
        cur.advance(&self.store, ctx);
        self.store.read_scoped(ctx, cur, exclude)
    }
    fn mint_whole(&mut self, file: usize, held: &[u32]) {
        let at = match self.own.get(&file) {
            Some(&at) => at as usize,
            None => {
                self.own.insert(file, self.streams.len() as u32);
                self.streams.push(Vec::new());
                self.streams.len() - 1
            }
        };
        let had = self.streams[at].len();
        self.streams[at].extend_from_slice(&held[had..]);
        self.pending += held.len() - had;
        self.minted_tokens += held.len() - had;
        self.minted_spans += 1;
    }
    fn new(mode: Mint, home: &[Vec<u32>]) -> Minter {
        Minter {
            rule: Rule::Freq,
            ledger: None,
            flush_at: 0,
            done: 0,
            pieces: None,
            others_only: false,
            own: Default::default(),
            cursors: Default::default(),
            mode,
            streams: home.to_vec(),
            store: Store::build(CARD_PARAMS, home).expect("store"),
            pending: 0,
            minted_tokens: 0,
            minted_spans: 0,
            rebuilds: 0,
        }
    }
    fn mint(&mut self, span: &[u32]) {
        self.streams.push(span.to_vec());
        self.pending += span.len();
        self.minted_tokens += span.len();
        self.minted_spans += 1;
    }
    fn settle(&mut self) {
        self.done += 1;
        if self.pending >= MINT_BATCH || (self.pending > 0 && self.done == self.flush_at) {
            self.store = self.build();
            self.pending = 0;
            self.rebuilds += 1;
        }
    }
}
struct RegRun {
    diag: Diag,
    /// Cost of each reply, hundredths of a step.
    costs: Vec<u64>,
    /// Failures and repeated failures so far, after each reply.
    fails: Vec<(u64, u64)>,
    learned: BTreeMap<ProposerKey, KeyLearning>,
    acting: BTreeMap<u8, Candidate>,
    replays: bool,
}

/// One run of the real regulator over `replies`, in order.
fn regulator_run(
    lanes: &BTreeMap<u8, Lane>,
    replies: &[Reply],
    table: &Table,
    beta: Q32_31,
    learning: Learning,
    seed: &BTreeMap<ProposerKey, KeyLearning>,
    pick: Pick,
) -> RegRun {
    regulator_run_mint(lanes, replies, table, beta, learning, seed, pick, None)
}

/// [`regulator_run`] against a store that takes in verified text as the run goes.
#[allow(clippy::too_many_arguments)]
fn regulator_run_mint(
    lanes: &BTreeMap<u8, Lane>,
    replies: &[Reply],
    table: &Table,
    beta: Q32_31,
    learning: Learning,
    seed: &BTreeMap<ProposerKey, KeyLearning>,
    pick: Pick,
    mint: Option<&std::cell::RefCell<Minter>>,
) -> RegRun {
    let diag = std::cell::RefCell::new(Diag::default());
    let cache =
        std::cell::RefCell::new(std::collections::HashMap::<(i64, i64, Vec<u8>), Vec<f64>>::new());
    let last = std::cell::Cell::new((false, 0.0f64));
    let beta_f = beta.to_f64();
    let policy = policy();
    let reg =
        std::cell::RefCell::new(Regulator::with_learning(policy, learning, seed).expect("seed"));
    let log = std::cell::RefCell::new(RegulatorLog::new(policy));
    let mut costs = Vec::with_capacity(replies.len());
    let mut fails = Vec::with_capacity(replies.len());
    for (i, r) in replies.iter().enumerate() {
        let (seq, k) = (SeqId(i as u64), key(r.key));
        let receipt = reg.borrow_mut().admit(seq, &[k]).expect("admit");
        log.borrow_mut().append(receipt).expect("log");
        let mut step = 0u64;
        let misses = std::cell::RefCell::new(Vec::<usize>::new());
        let held = mint.map(|m| m.borrow());
        let minted_lane;
        let lane = match &held {
            Some(m) => {
                minted_lane = Lane {
                    store: &m.store,
                    files: lanes[&r.key].files,
                    rule: m.rule,
                    ledger: m.ledger.as_ref(),
                    minter: Some(m),
                };
                &minted_lane
            }
            None => &lanes[&r.key],
        };
        let cost = walk_at(
            lane,
            r,
            table,
            |fit| {
                let mut reg = reg.borrow_mut();
                let cap = reg.throttle(seq, k).expect("throttle").caps_used.draft;
                let mut lengths: Vec<u8> = fit.iter().copied().filter(|l| *l <= cap).collect();
                lengths.push(0);
                let belief = *reg.belief(seq, k).expect("belief");
                let options: Vec<PlanOption> = lengths
                    .iter()
                    .map(|&len| {
                        let cost = PlanCost {
                            expected_tokens: 1 + u64::from(len),
                            expected_micros: table[&len],
                            pages: 0,
                            predicted_error: Q32_31::ZERO,
                            info_gain: Some(belief.information_gain(len).expect("gain")),
                            expected_accepted: Some(belief.expected_accepted(len).expect("E[N]")),
                        };
                        PlanOption::new(
                            PlanAction::Speculate {
                                draft_len: len,
                                lanes: 0,
                            },
                            cost,
                        )
                        .expect("option")
                    })
                    .collect();
                let decision = Decision::objective(
                    DecisionPoint::Speculation,
                    &options,
                    0,
                    Calibration::Uncalibrated { value: beta },
                    Some(belief.mean()),
                )
                .expect("decision");
                let decided = reg
                    .decide(Subject::Stream { seq, key: k }, &decision)
                    .expect("decide");
                if let Some(receipt) = decided.receipt {
                    log.borrow_mut().append(receipt).expect("log");
                }
                let reg_len = lengths[decided.verdict.proposed().expect("an option is admissible")];
                let g0 = |len: u8| {
                    beta_f * table[&len] as f64
                        / CENTI
                        / (1.0 + belief.expected_accepted(len).unwrap().to_f64())
                };
                let mut cost_only = 0u8;
                for &l in &lengths {
                    if g0(l) < g0(cost_only) {
                        cost_only = l;
                    }
                }
                let taken = match pick {
                    Pick::CostOnly => cost_only,
                    Pick::Regulator => reg_len,
                    Pick::Voi { k_from_leak } => {
                        let leak = reg.acting(k).leak.to_f64();
                        let kk = if k_from_leak && leak > 0.02 {
                            1.0 / leak
                        } else {
                            50.0
                        };
                        let (a, b) = (belief.alpha().to_f64(), belief.beta().to_f64());
                        let mut cache = cache.borrow_mut();
                        let dv = cache
                            .entry((
                                belief.alpha().0 >> 24,
                                belief.beta().0 >> 24,
                                lengths.clone(),
                            ))
                            .or_insert_with(|| {
                                lengths
                                    .iter()
                                    .map(|&l| dv_steps(table, &lengths, l, a, b))
                                    .collect()
                            })
                            .clone();
                        let score = |i: usize| {
                            (table[&lengths[i]] as f64 / CENTI - kk * dv[i])
                                / (1.0 + belief.expected_accepted(lengths[i]).unwrap().to_f64())
                        };
                        let mut best = lengths.len() - 1;
                        for i in 0..lengths.len() {
                            if score(i) < score(best) {
                                best = i;
                            }
                        }
                        lengths[best]
                    }
                };
                let mut d = diag.borrow_mut();
                d.decisions += 1;
                *d.chosen.entry(taken).or_insert(0) += 1;
                last.set((cost_only == 0, belief.mean().to_f64()));
                taken
            },
            |at, len, n, wrong| {
                if let Some(ledger) = lane.ledger {
                    let text = &lanes[&r.key].files[r.file];
                    let mut ledger = ledger.borrow_mut();
                    let tail = |q: usize| &text[q.saturating_sub(LEDGER_KEYS[0])..q];
                    for j in 0..usize::from(n) {
                        ledger.note(tail(at + j), text[at + j], true);
                    }
                    let q = at + usize::from(n);
                    if let Some(w) = wrong {
                        ledger.note(tail(q), w, false);
                        if q < r.start + r.len {
                            ledger.note(tail(q), text[q], true);
                        }
                    }
                }
                if n < len && at + usize::from(n) < r.start + r.len {
                    let q = at + usize::from(n);
                    misses.borrow_mut().push(q);
                    // A failure is the three tokens before the wrong token and the wrong
                    // token itself; it repeats when the same four were a failure before.
                    let text = &lanes[&r.key].files[r.file];
                    if let (Some(w), true) = (wrong, q >= 3) {
                        let mut d = diag.borrow_mut();
                        d.failures += 1;
                        if !d.failed.insert([text[q - 3], text[q - 2], text[q - 1], w]) {
                            d.repeat_failures += 1;
                        }
                        if !d.failed_at.insert((r.key, r.file, q, w)) {
                            d.exact_repeats += 1;
                        }
                    }
                }
                step += 1;
                {
                    let mut d = diag.borrow_mut();
                    let excess = table[&len] as i64 - 100 * (1 + i64::from(n));
                    let (explore, mean) = last.get();
                    if explore {
                        d.explore += 1;
                        d.explore_excess += excess;
                        if step == 1 {
                            d.first_explore += 1;
                        }
                    } else {
                        d.exploit += 1;
                        d.exploit_excess += excess;
                    }
                    d.mean_sum += mean;
                    d.first_ok += u64::from(n > 0);
                    let e = d.by_step.entry(step.min(8)).or_insert((0, 0));
                    e.0 += 1;
                    e.1 += excess;
                }
                let mut d = [0u8; 32];
                d[..8].copy_from_slice(&(i as u64).to_le_bytes());
                d[8..16].copy_from_slice(&step.to_le_bytes());
                let receipt = reg
                    .borrow_mut()
                    .observe_engine(seq, k, u32::from(len), u32::from(n), Digest32(d))
                    .expect("observe");
                log.borrow_mut().append(receipt).expect("log");
            },
        );
        drop(held);
        if let Some(m) = mint {
            let mut m = m.borrow_mut();
            let text = &lanes[&r.key].files[r.file];
            let end = r.start + r.len;
            match m.mode {
                Mint::Nothing => {}
                Mint::Whole => m.mint_whole(r.file, &text[..end]),
                Mint::All => m.mint(&text[r.start.saturating_sub(MINT_CTX)..end]),
                Mint::Misses => {
                    for &q in misses.borrow().iter() {
                        m.mint(&text[q.saturating_sub(MINT_CTX)..(q + MINT_AFTER).min(end)]);
                    }
                }
            }
            m.settle();
        }
        let receipt = reg.borrow_mut().release(seq).expect("release");
        log.borrow_mut().append(receipt).expect("log");
        costs.push(cost);
        let d = diag.borrow();
        fails.push((d.failures, d.repeat_failures));
    }
    let reg = reg.into_inner();
    let replays = replay_with(&log.into_inner(), learning, seed).expect("replay") == reg;
    RegRun {
        diag: diag.into_inner(),
        costs,
        fails,
        learned: reg.learned().clone(),
        acting: lanes.keys().map(|k| (*k, reg.acting(key(*k)))).collect(),
        replays,
    }
}

/// Arm C: one acceptance curve per lane, fitted on the fit replies drafted
/// at full length and never updated (Cadence's rule, arXiv 2612.04294).
/// `curve[i]` is the share of drafts whose token `i + 1` was accepted, of
/// those that reached it.
fn fit_curve(lanes: &BTreeMap<u8, Lane>, fit: &[Reply], table: &Table) -> BTreeMap<u8, [f64; 15]> {
    let mut counts: BTreeMap<u8, [(u64, u64); 15]> = BTreeMap::new();
    for r in fit {
        let c = counts.entry(r.key).or_insert([(0, 0); 15]);
        walk(
            &lanes[&r.key],
            r,
            table,
            |fit| fit[0],
            |len, n| {
                let read = usize::from(len).min(usize::from(n) + 1);
                for (i, seen) in c.iter_mut().enumerate().take(read) {
                    seen.1 += 1;
                    seen.0 += u64::from(i < usize::from(n));
                }
            },
        );
    }
    counts
        .into_iter()
        .map(|(k, c)| {
            let mut curve = [0.0; 15];
            for i in 0..15 {
                if c[i].1 > 0 {
                    curve[i] = c[i].0 as f64 / c[i].1 as f64;
                }
            }
            (k, curve)
        })
        .collect()
}

fn curve_choice(curve: &[f64; 15], table: &Table, fit: &[u8]) -> u8 {
    let rate = |len: u8| {
        let (mut reach, mut expected) = (1.0, 0.0);
        for s in &curve[..usize::from(len)] {
            reach *= s;
            expected += reach;
        }
        table[&len] as f64 / (1.0 + expected)
    };
    let mut best = 0u8;
    for &len in fit.iter().rev() {
        if rate(len) < rate(best) {
            best = len;
        }
    }
    best
}

/// Arm B: UCB1 over the lengths that can pay (`(1 + L) / T(L) > 1`), its
/// counts emptied at every reply (UCBSpec's setting, arXiv 2505.15141: no
/// history between prompts). The reward is tokens per step over the best
/// any length can reach. Written here from the paper's rule, not its code.
fn ucb_run(lanes: &BTreeMap<u8, Lane>, replies: &[Reply], table: &Table) -> Vec<u64> {
    let top = [0u8, 1, 3, 7, 15]
        .iter()
        .map(|l| (1.0 + f64::from(*l)) * CENTI / table[l] as f64)
        .fold(0.0, f64::max);
    replies
        .iter()
        .map(|r| {
            let arms = std::cell::RefCell::new(BTreeMap::<u8, (f64, f64)>::new());
            let reward = |len: u8, n: u8| (1.0 + f64::from(n)) * CENTI / table[&len] as f64 / top;
            let play = |len: u8, n: u8| {
                let mut arms = arms.borrow_mut();
                let a = arms.entry(len).or_insert((0.0, 0.0));
                a.0 += reward(len, n);
                a.1 += 1.0;
            };
            walk(
                &lanes[&r.key],
                r,
                table,
                |fit| {
                    // Shortest first, so an unplayed arm is tried in that
                    // order. A length that cannot pay with every token
                    // accepted is not an arm.
                    let mut options: Vec<u8> = vec![0];
                    options.extend(fit.iter().rev().filter(|l| reward(**l, **l) > reward(0, 0)));
                    let best = {
                        let arms = arms.borrow();
                        let plays: f64 = arms.values().map(|a| a.1).sum::<f64>().max(1.0);
                        let mut best = (f64::NEG_INFINITY, 0u8);
                        for len in options {
                            let index = match arms.get(&len) {
                                Some((sum, n)) => sum / n + (2.0 * plays.ln() / n).sqrt(),
                                None => f64::INFINITY,
                            };
                            if index > best.0 {
                                best = (index, len);
                            }
                        }
                        best.1
                    };
                    // Not drafting is one token for one step, told here:
                    // `walk` reports only drafts.
                    if best == 0 {
                        play(0, 0);
                    }
                    best
                },
                play,
            )
        })
        .collect()
}

fn fixed_run(lanes: &BTreeMap<u8, Lane>, replies: &[Reply], table: &Table, len: u8) -> Vec<u64> {
    replies
        .iter()
        .map(|r| {
            walk(
                &lanes[&r.key],
                r,
                table,
                |fit| fit.iter().copied().find(|l| *l <= len).unwrap_or(0),
                |_, _| {},
            )
        })
        .collect()
}

fn per_token(costs: &[u64], replies: &[Reply]) -> f64 {
    let tokens: usize = replies.iter().map(|r| r.len).sum();
    costs.iter().sum::<u64>() as f64 / CENTI / tokens as f64
}

/// Relative change of `a` against `b` in steps per token, with a paired
/// bootstrap over replies (percentile 95 %).
fn change(a: &[u64], b: &[u64]) -> (f64, f64, f64) {
    let ratio = |idx: &mut dyn Iterator<Item = usize>| {
        let (mut sa, mut sb) = (0u64, 0u64);
        for i in idx {
            sa += a[i];
            sb += b[i];
        }
        sa as f64 / sb as f64 - 1.0
    };
    let point = ratio(&mut (0..a.len()));
    let mut rng = Rng(BOOT_SEED);
    let mut draws: Vec<f64> = (0..BOOT)
        .map(|_| ratio(&mut (0..a.len()).map(|_| rng.below(a.len() as u64) as usize)))
        .collect();
    draws.sort_by(f64::total_cmp);
    (point, draws[BOOT * 25 / 1000], draws[BOOT * 975 / 1000 - 1])
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "balance") {
        return balance::main(&args[1..]);
    }
    if args.first().is_some_and(|a| a == "parity") {
        return balance::parity(&args[1..]);
    }
    if args.first().is_some_and(|a| a == "law") {
        return law::main(&args[1..]);
    }
    if args.len() < 6 {
        eprintln!("usage: update-rule-bench <tokenizer dir> <R-042 summary.txt> <checkpoint> <context> <beta> NAME=home.list:held.list ...");
        return ExitCode::FAILURE;
    }
    let dir = PathBuf::from(&args[0]);
    let program = match om_discover::vocabulary(&dir).and_then(|v| om_transduce::compile(&v)) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("tokenizer in {}: {e:?}", dir.display());
            return ExitCode::FAILURE;
        }
    };
    let table = read_table(&args[1], &args[2], &args[3]);
    let beta_f: f64 = args[4].parse().expect("beta");
    let beta = q(beta_f);
    let load = |list: &str| -> Vec<Vec<u32>> {
        std::fs::read_to_string(list)
            .unwrap_or_else(|e| panic!("{list}: {e}"))
            .lines()
            .filter(|l| !l.is_empty())
            .map(|f| {
                let data = std::fs::read(f).unwrap_or_else(|e| panic!("{f}: {e}"));
                program
                    .ingress(&data)
                    .unwrap_or_else(|e| panic!("{f}: {e:?}"))
                    .ids
            })
            .collect()
    };
    println!(
        "table {} P={} (hundredths of a step): {:?}  beta {}  bootstrap {} seed {:#x}",
        args[2], args[3], table, beta_f, BOOT, BOOT_SEED
    );
    // Corpus i (from 1) is lane key i. The mixed lane is key 0: one store
    // of every HOME stream, the held-out streams of all corpora together.
    let mut names = vec!["MIXED".to_string()];
    let mut stores: Vec<Store> = Vec::new();
    let mut held: Vec<Vec<Vec<u32>>> = Vec::new();
    let mut all_home: Vec<Vec<u32>> = Vec::new();
    let mut homes: Vec<Vec<Vec<u32>>> = Vec::new();
    for spec in &args[5..] {
        let (name, lists) = spec.split_once('=').expect("NAME=home:held");
        let (home_list, held_list) = lists.split_once(':').expect("home:held");
        let home = load(home_list);
        stores.push(Store::build(CARD_PARAMS, &home).expect("store"));
        homes.push(home.clone());
        all_home.extend(home);
        held.push(load(held_list));
        names.push(name.to_string());
    }
    let mixed_store = Store::build(CARD_PARAMS, &all_home).expect("store");
    let mixed_files: Vec<Vec<u32>> = held.iter().flatten().cloned().collect();
    for reply_len in REPLIES {
        // A held-out stream is cut into replies of `reply_len` tokens from
        // its second token on; a shorter tail is dropped.
        let cut = |key: u8, files: &[Vec<u32>], base: usize| -> Vec<Reply> {
            let mut out = Vec::new();
            for (f, x) in files.iter().enumerate() {
                let mut start = 1;
                while start + reply_len <= x.len() {
                    out.push(Reply {
                        key,
                        file: base + f,
                        start,
                        len: reply_len,
                    });
                    start += reply_len;
                }
            }
            out
        };
        let per_corpus: Vec<Vec<Reply>> = (0..held.len())
            .map(|c| cut(c as u8 + 1, &held[c], 0))
            .collect();
        // The mixed lane takes the corpora's replies in turn until all are spent.
        let mut mixed = Vec::new();
        let mut base = vec![0usize];
        for h in &held {
            base.push(base.last().unwrap() + h.len());
        }
        let longest = per_corpus.iter().map(Vec::len).max().unwrap_or(0);
        for i in 0..longest {
            for (c, replies) in per_corpus.iter().enumerate() {
                if let Some(r) = replies.get(i) {
                    mixed.push(Reply {
                        key: 0,
                        file: base[c] + r.file,
                        ..*r
                    });
                }
            }
        }
        let mut cells: Vec<(usize, Vec<Reply>)> = vec![(0, mixed)];
        cells.extend(per_corpus.into_iter().enumerate().map(|(c, r)| (c + 1, r)));
        for (lane_no, replies) in cells {
            let name = &names[lane_no];
            let mut lanes = BTreeMap::new();
            if lane_no == 0 {
                lanes.insert(
                    0u8,
                    Lane {
                        store: &mixed_store,
                        files: &mixed_files,
                        rule: Rule::Freq,
                        ledger: None,
                        minter: None,
                    },
                );
            } else {
                lanes.insert(
                    lane_no as u8,
                    Lane {
                        store: &stores[lane_no - 1],
                        files: &held[lane_no - 1],
                        rule: Rule::Freq,
                        ledger: None,
                        minter: None,
                    },
                );
            }
            // The first third of the replies, in order, is the earlier run
            // (FIT); the rest is the run that is scored (TEST).
            let (fit, test) = replies.split_at(replies.len() / 3);
            if fit.is_empty() || test.is_empty() {
                println!(
                    "{name} reply={reply_len}: REFUSED, {} replies cannot be split",
                    replies.len()
                );
                continue;
            }
            let none = BTreeMap::new();
            // Transfer: does what was learned in one place save work in another? One pass,
            // new text only, one lane per process (OM_TRANSFER names it).
            if let Ok(only) = std::env::var("OM_TRANSFER") {
                if only != *name {
                    continue;
                }
                println!(
                    "{name} reply={reply_len} fit={} test={} test_tokens={}",
                    fit.len(),
                    test.len(),
                    test.iter().map(|r| r.len).sum::<usize>()
                );
                let home: &[Vec<u32>] = if lane_no == 0 {
                    &all_home
                } else {
                    &homes[lane_no - 1]
                };
                let pieces = Pieces::from_fn(program.id_count(), |id| program.bytes_of(id))
                    .expect("byte table");
                let mut runs: Vec<(&str, RegRun)> = Vec::new();
                // F: rule freq (same words). S: rule scope (same words, else same enclosing
                // scopes). 0: frozen. W: learns, text kept whole. O: as W, and a file never
                // reads what was learned in itself.
                for (arm, mode, rule, others) in [
                    ("F0", Mint::Nothing, Rule::Freq, false),
                    ("S0", Mint::Nothing, Rule::Scope, false),
                    ("FW", Mint::Whole, Rule::Freq, false),
                    ("SW", Mint::Whole, Rule::Scope, false),
                    ("FO", Mint::Whole, Rule::Freq, true),
                    ("SO", Mint::Whole, Rule::Scope, true),
                ] {
                    let mut m = Minter::new(mode, home);
                    m.rule = rule;
                    m.others_only = others;
                    m.pieces = Some(pieces.clone());
                    m.store = m.build();
                    let m = std::cell::RefCell::new(m);
                    let run = regulator_run_mint(
                        &lanes,
                        test,
                        &table,
                        beta,
                        Learning::Select,
                        &none,
                        Pick::Voi { k_from_leak: true },
                        Some(&m),
                    );
                    let (d, m) = (&run.diag, m.into_inner());
                    let half = test.len() / 2;
                    println!(
                        "  XFER {arm} steps/token {:.4} early {:.4} late {:.4} drafts {} first-token-accept {:.3} failures {} repeated {} learned {} rebuilds {} replay {}",
                        per_token(&run.costs, test),
                        per_token(&run.costs[..half], &test[..half]),
                        per_token(&run.costs[half..], &test[half..]),
                        d.explore + d.exploit,
                        d.first_ok as f64 / (d.explore + d.exploit).max(1) as f64,
                        d.failures,
                        d.repeat_failures,
                        m.minted_tokens,
                        m.rebuilds,
                        run.replays
                    );
                    runs.push((arm, run));
                }
                let costs = |a: &str| &runs.iter().find(|(n, _)| *n == a).expect("arm").1.costs;
                let half = test.len() / 2;
                for (x, y) in [
                    ("S0", "F0"),
                    ("FW", "F0"),
                    ("SW", "S0"),
                    ("SW", "FW"),
                    ("FO", "F0"),
                    ("SO", "S0"),
                    ("SO", "FO"),
                    ("SO", "F0"),
                ] {
                    for (part, from) in [("all", 0), ("late", half)] {
                        let (p, lo, hi) = change(&costs(x)[from..], &costs(y)[from..]);
                        println!(
                            "  XFER {part} {x} vs {y} {:+.2}% [{:+.2}%, {:+.2}%]",
                            p * 100.0,
                            lo * 100.0,
                            hi * 100.0
                        );
                    }
                }
                continue;
            }
            let w = regulator_run(
                &lanes,
                test,
                &table,
                beta,
                Learning::Withheld,
                &none,
                Pick::Regulator,
            );
            let h0 = regulator_run(
                &lanes,
                test,
                &table,
                beta,
                Learning::Select,
                &none,
                Pick::Regulator,
            );
            let earlier = regulator_run(
                &lanes,
                fit,
                &table,
                beta,
                Learning::Select,
                &none,
                Pick::Regulator,
            );
            let h = regulator_run(
                &lanes,
                test,
                &table,
                beta,
                Learning::Select,
                &earlier.learned,
                Pick::Regulator,
            );
            let wv = regulator_run(
                &lanes,
                test,
                &table,
                beta,
                Learning::Withheld,
                &none,
                Pick::Voi { k_from_leak: false },
            );
            let h0v = regulator_run(
                &lanes,
                test,
                &table,
                beta,
                Learning::Select,
                &none,
                Pick::Voi { k_from_leak: false },
            );
            let earlier_v = regulator_run(
                &lanes,
                fit,
                &table,
                beta,
                Learning::Select,
                &none,
                Pick::Voi { k_from_leak: false },
            );
            let hv = regulator_run(
                &lanes,
                test,
                &table,
                beta,
                Learning::Select,
                &earlier_v.learned,
                Pick::Voi { k_from_leak: false },
            );
            let h0k = regulator_run(
                &lanes,
                test,
                &table,
                beta,
                Learning::Select,
                &none,
                Pick::Voi { k_from_leak: true },
            );
            let wc = regulator_run(
                &lanes,
                test,
                &table,
                beta,
                Learning::Withheld,
                &none,
                Pick::CostOnly,
            );
            let h0c = regulator_run(
                &lanes,
                test,
                &table,
                beta,
                Learning::Select,
                &none,
                Pick::CostOnly,
            );
            let hc = regulator_run(
                &lanes,
                test,
                &table,
                beta,
                Learning::Select,
                &earlier.learned,
                Pick::CostOnly,
            );
            let curves = fit_curve(&lanes, fit, &table);
            let c: Vec<u64> = test
                .iter()
                .map(|r| {
                    walk(
                        &lanes[&r.key],
                        r,
                        &table,
                        |f| curve_choice(&curves[&r.key], &table, f),
                        |_, _| {},
                    )
                })
                .collect();
            let b = ucb_run(&lanes, test, &table);
            let fixed: Vec<(u8, f64)> = [0u8, 1, 3, 7, 15]
                .iter()
                .map(|l| (*l, per_token(&fixed_run(&lanes, test, &table, *l), test)))
                .collect();
            println!(
                "{name} reply={reply_len} fit={} test={} test_tokens={}",
                fit.len(),
                test.len(),
                test.iter().map(|r| r.len).sum::<usize>()
            );
            for (arm, costs) in [
                ("W", &w.costs),
                ("H0", &h0.costs),
                ("H", &h.costs),
                ("C", &c),
                ("B", &b),
            ] {
                println!("  {arm:<3} steps/token {:.4}", per_token(costs, test));
            }
            let tokens: usize = test.iter().map(|r| r.len).sum();
            for (arm, r) in [
                ("W", &w),
                ("H0", &h0),
                ("H", &h),
                ("Wc", &wc),
                ("H0c", &h0c),
                ("Hc", &hc),
                ("Wv", &wv),
                ("H0v", &h0v),
                ("Hv", &hv),
                ("H0k", &h0k),
            ] {
                let d = &r.diag;
                let drafts = d.explore + d.exploit;
                println!("  DIAG {arm:<3} s/t {:.4} decisions {} chosen {:?} drafts {} explore {} (first-of-stream {}) excess/tok {:+.4} exploit {} excess/tok {:+.4} belief-mean@draft {:.3} first-token-accept {:.3}",
                    per_token(&r.costs, test), d.decisions, d.chosen, drafts, d.explore, d.first_explore,
                    d.explore_excess as f64 / 100.0 / tokens as f64, d.exploit, d.exploit_excess as f64 / 100.0 / tokens as f64,
                    if drafts > 0 { d.mean_sum / drafts as f64 } else { 0.0 }, if drafts > 0 { d.first_ok as f64 / drafts as f64 } else { 0.0 });
                println!(
                    "       by draft index in stream (count, excess/tok): {}",
                    d.by_step
                        .iter()
                        .map(|(k, (c, e))| format!(
                            "{k}:{c},{:+.4}",
                            *e as f64 / 100.0 / tokens as f64
                        ))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
            for (label, a, bb) in [
                ("H vs W ", &h.costs, &w.costs),
                ("H0 vs W", &h0.costs, &w.costs),
                ("H vs H0", &h.costs, &h0.costs),
                ("H vs C ", &h.costs, &c),
                ("H vs B ", &h.costs, &b),
            ] {
                let (p, lo, hi) = change(a, bb);
                println!(
                    "  {label} {:+.2}% [{:+.2}%, {:+.2}%]",
                    p * 100.0,
                    lo * 100.0,
                    hi * 100.0
                );
            }
            for (label, a, bb) in [
                ("Hv vs Wv ", &hv.costs, &wv.costs),
                ("H0v vs Wv", &h0v.costs, &wv.costs),
                ("Hv vs H0v", &hv.costs, &h0v.costs),
                ("Hv vs C  ", &hv.costs, &c),
                ("Wv vs W  ", &wv.costs, &w.costs),
                ("Hv vs H  ", &hv.costs, &h.costs),
            ] {
                let (p, lo, hi) = change(a, bb);
                println!(
                    "  VOI {label} {:+.2}% [{:+.2}%, {:+.2}%]  replay {}",
                    p * 100.0,
                    lo * 100.0,
                    hi * 100.0,
                    hv.replays && wv.replays && h0v.replays
                );
            }
            // PR-REG-VOI-1 (ONE_MIND.md section 6): the lines its reader takes. V is H0k, V0 is
            // H0v. Printed only when asked for, so the diagnosis output keeps its bytes.
            if std::env::var_os("OM_VOI_PREREG").is_some() {
                println!(
                    "  J12 steps/token W {:.4} H0 {:.4} Wv {:.4} V0 {:.4} V {:.4} Hv {:.4} C {:.4}",
                    per_token(&w.costs, test),
                    per_token(&h0.costs, test),
                    per_token(&wv.costs, test),
                    per_token(&h0v.costs, test),
                    per_token(&h0k.costs, test),
                    per_token(&hv.costs, test),
                    per_token(&c, test)
                );
                for (label, a, bb) in [
                    ("V vs Wv ", &h0k.costs, &wv.costs),
                    ("V vs W  ", &h0k.costs, &w.costs),
                    ("V vs H0 ", &h0k.costs, &h0.costs),
                    ("V vs C  ", &h0k.costs, &c),
                    ("V vs V0 ", &h0k.costs, &h0v.costs),
                    ("Wv vs W ", &wv.costs, &w.costs),
                    ("Hv vs V0", &hv.costs, &h0v.costs),
                ] {
                    let (p, lo, hi) = change(a, bb);
                    println!(
                        "  J12 {label} {:+.2}% [{:+.2}%, {:+.2}%]",
                        p * 100.0,
                        lo * 100.0,
                        hi * 100.0
                    );
                }
                println!(
                    "  J12 replay W {} H0 {} Wv {} V0 {} V {} Hv {}",
                    w.replays, h0.replays, wv.replays, h0v.replays, h0k.replays, hv.replays
                );
            }
            // PR-REG-MINT-1 (ONE_MIND.md section 6): the same two rules against a store that
            // takes in verified text during the run. Printed only when asked for.
            if std::env::var_os("OM_MINT_PREREG").is_some() {
                let home: &[Vec<u32>] = if lane_no == 0 {
                    &all_home
                } else {
                    &homes[lane_no - 1]
                };
                // Two passes over TEST, in order: the second meets text the run has already
                // been through, so it shows whether what was learned is used again.
                let twice: Vec<Reply> = test.iter().chain(test.iter()).copied().collect();
                let n = test.len();
                let run = |mode: Option<Mint>,
                           rule: Rule,
                           ledger: bool,
                           learning: Learning,
                           pick: Pick| match mode {
                    Some(mode) => {
                        let mut minter = Minter::new(mode, home);
                        minter.rule = rule;
                        minter.flush_at = n;
                        minter.ledger = ledger.then(Default::default);
                        let m = std::cell::RefCell::new(minter);
                        let r = regulator_run_mint(
                            &lanes,
                            &twice,
                            &table,
                            beta,
                            learning,
                            &none,
                            pick,
                            Some(&m),
                        );
                        (r, Some(m.into_inner()))
                    }
                    None => (
                        regulator_run(&lanes, &twice, &table, beta, learning, &none, pick),
                        None,
                    ),
                };
                let v = Pick::Voi { k_from_leak: true };
                let (wh, sel) = (Learning::Withheld, Learning::Select);
                // W0, V0: the frozen store. A: every verified reply is minted. M: only
                // around failures. T: the toroidal read (every candidate votes with its
                // score). L: with the outcome ledger (vetoes and corrections).
                let arms = [
                    ("W0", run(None, Rule::Freq, false, wh, Pick::Regulator)),
                    ("V0", run(None, Rule::Freq, false, sel, v)),
                    (
                        "WA",
                        run(Some(Mint::All), Rule::Freq, false, wh, Pick::Regulator),
                    ),
                    ("VA", run(Some(Mint::All), Rule::Freq, false, sel, v)),
                    ("VM", run(Some(Mint::Misses), Rule::Freq, false, sel, v)),
                    ("VAT", run(Some(Mint::All), Rule::Torus, false, sel, v)),
                    ("VAL", run(Some(Mint::All), Rule::Freq, true, sel, v)),
                    ("VML", run(Some(Mint::Misses), Rule::Freq, true, sel, v)),
                    (
                        "WML",
                        run(Some(Mint::Misses), Rule::Freq, true, wh, Pick::Regulator),
                    ),
                ];
                let half = n / 2;
                for (arm, (r, m)) in &arms {
                    let d = &r.diag;
                    let drafts = d.explore + d.exploit;
                    let (f1, r1) = r.fails[n - 1];
                    let (f2, r2) = (d.failures - f1, d.repeat_failures - r1);
                    let pct = |a: u64, b: u64| {
                        if b > 0 {
                            100.0 * a as f64 / b as f64
                        } else {
                            0.0
                        }
                    };
                    println!(
                        "  MINT {arm} pass1 {:.4} (early {:.4} late {:.4}) pass2 {:.4} drafts {} first-token-accept {:.3} failures pass1 {} repeated {} ({:.1}%) pass2 {} repeated {} ({:.1}%)",
                        per_token(&r.costs[..n], test), per_token(&r.costs[..half], &test[..half]),
                        per_token(&r.costs[half..n], &test[half..]), per_token(&r.costs[n..], test),
                        drafts, if drafts > 0 { d.first_ok as f64 / drafts as f64 } else { 0.0 },
                        f1, r1, pct(r1, f1), f2, r2, pct(r2, f2)
                    );
                    if let Some(m) = m {
                        let (vetoes, corrections) = m
                            .ledger
                            .as_ref()
                            .map(|l| {
                                let l = l.borrow();
                                (l.vetoes, l.corrections)
                            })
                            .unwrap_or((0, 0));
                        println!("  MINT {arm} minted tokens {} spans {} rebuilds {} vetoes {} corrections {}", m.minted_tokens, m.minted_spans, m.rebuilds, vetoes, corrections);
                    }
                }
                let cost = |name: &str| {
                    &arms
                        .iter()
                        .find(|(a, _)| *a == name)
                        .expect("arm")
                        .1
                         .0
                        .costs
                };
                for (x, y) in [
                    ("VA", "V0"),
                    ("WA", "W0"),
                    ("VM", "VA"),
                    ("VAL", "VA"),
                    ("VAT", "VA"),
                    ("VML", "VM"),
                    ("WML", "VML"),
                ] {
                    let (a, bb) = (cost(x), cost(y));
                    for (part, lo_i, hi_i) in
                        [("pass1", 0, n), ("late", half, n), ("pass2", n, 2 * n)]
                    {
                        let (p, lo, hi) = change(&a[lo_i..hi_i], &bb[lo_i..hi_i]);
                        println!(
                            "  MINT {part} {x} vs {y} {:+.2}% [{:+.2}%, {:+.2}%]",
                            p * 100.0,
                            lo * 100.0,
                            hi * 100.0
                        );
                    }
                }
                for (arm, (r, _)) in &arms {
                    let (f1, _) = r.fails[n - 1];
                    println!(
                        "  MINT failures {arm} pass1 {f1} pass2 {} exact {}",
                        r.diag.failures - f1,
                        r.diag.exact_repeats
                    );
                }
                println!(
                    "  MINT replay {}",
                    arms.iter()
                        .map(|(a, (r, _))| format!("{a} {}", r.replays))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
            println!(
                "  fixed lengths (not arms): {}",
                fixed
                    .iter()
                    .map(|(l, v)| format!("L={l}: {v:.4}"))
                    .collect::<Vec<_>>()
                    .join("  ")
            );
            let show = |c: &Candidate| format!("(carry {}, leak {:.2})", c.carry, c.leak.to_f64());
            println!(
                "  acting at the end: H0 {}  H {}  seed from FIT {}",
                show(&h0.acting[&(lane_no as u8)]),
                show(&h.acting[&(lane_no as u8)]),
                show(&earlier.acting[&(lane_no as u8)])
            );
            let pop = h.learned[&key(lane_no as u8)].population();
            println!(
                "  population after H: mean {:.4} streams {}  replay W {} H0 {} H {}",
                pop.alpha().to_f64() / (pop.alpha().to_f64() + pop.beta().to_f64()),
                pop.streams(),
                w.replays,
                h0.replays,
                h.replays
            );
        }
    }
    ExitCode::SUCCESS
}
