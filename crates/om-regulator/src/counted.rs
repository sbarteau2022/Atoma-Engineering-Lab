//! What to draft where nothing repeats: every hint at the next token that
//! costs no model pass, each trusted as often as its kind was right so far
//! (packet SPEC-D8, ONE_MIND.md §3.7.20, criterion LEFTOVERS-1).
//!
//! - Hints: what followed the longest repeat of the last tokens, up to 8, in
//!   the request and in earlier ones; the 8 tokens the model ranked highest
//!   when the last token was written before; the runner-ups of its last row.
//! - Trust: nothing is trained. A token's kind is what the hints say of it
//!   (how long its repeats are, what share of them agree, where the model
//!   ranked it). A table counts how often each kind was right. The finer kind
//!   leans on the coarser by [`LEAN`] chances, and every hint is counted once
//!   the text is written, drafted or not.
//! - Act: one line of the likeliest next tokens, as long as the table of
//!   prices finds worth it. A step is worth the tokens a step brought so far.
//!
//! Whole numbers only: chances in units of `2^-60`, prices in hundredths of a
//! plain step. The rule is the arm `ours-line` of
//! `scripts/bench/leftovers/replay.py`; `tests/counted.rs` holds the two
//! against each other at every chance of the recorded replies.
//!
//! What a request leaves for later ones is its text and the model's rows. One
//! that was opened alone reads and leaves nothing but counts, which name no
//! token.
//!
//! Limits: LEFTOVERS-1 is a count of model passes over 128 replies of one
//! model. The prices are the caller's measurement. A request that was
//! preempted is read again from its start, so its text is left twice.
//!
//! Provenance: written in this repository, 2026-12-28.

use crate::ir::chance::{check_prices, Price, PLAIN};
use om_ir::OmError;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

/// The longest repeat looked for, and the longest line drafted, in tokens.
const ORDER: usize = 8;
const DEEP: usize = 12;
/// Tokens each hint may offer at one place, and runner-ups of the last row.
const FAN: usize = 6;
const RUNNERS: usize = 3;
/// One, the chance of a kind never seen, and the chances a coarser kind is
/// worth to the finer one.
const ONE: u128 = 1 << 60;
const START: u128 = ONE / 20;
const LEAN: u128 = 8;
/// Token ids of a row that are kept for the next time.
pub const ROW: usize = 8;
/// Tokens of earlier requests that are kept, by default: under 40 MB.
pub const HISTORY: usize = 1 << 16;

/// The keys below are mixed already.
#[derive(Clone, Copy, Debug, Default)]
struct Mixed(u64);

impl Hasher for Mixed {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = mix(self.0 ^ u64::from(*b));
        }
    }
    fn write_u64(&mut self, key: u64) {
        self.0 = key;
    }
    fn write_u32(&mut self, key: u32) {
        self.0 = mix(u64::from(key));
    }
}

type Table<K, V> = HashMap<K, V, BuildHasherDefault<Mixed>>;

/// The finalizer of splitmix64 (Steele, Lea and Flood, OOPSLA 2014).
fn mix(x: u64) -> u64 {
    let x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The keys of the last 1, 2, up to [`ORDER`] tokens of `text`.
fn keys(text: &[u32]) -> impl Iterator<Item = u64> + '_ {
    text.iter().rev().take(ORDER).scan(0, |key, token| {
        *key = mix(*key ^ u64::from(*token));
        Some(*key)
    })
}

/// One token that followed a run: how often, and at which place last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Follow {
    token: u32,
    times: u32,
    last: u32,
}

/// All that followed a run, in the order first seen. Most runs have one.
#[derive(Clone, Debug)]
struct Seen {
    first: Follow,
    more: Vec<Follow>,
}

impl Seen {
    fn all(&self) -> impl Iterator<Item = &Follow> {
        std::iter::once(&self.first).chain(&self.more)
    }

    /// The most frequent, the latest first among equals, and the sum of all.
    fn best(&self) -> (Vec<Follow>, u32) {
        let (mut out, mut total) = (Vec::with_capacity(FAN + 1), 0);
        for f in self.all() {
            total += f.times;
            let at = out.partition_point(|b: &Follow| (b.times, b.last) >= (f.times, f.last));
            if at < FAN {
                out.insert(at, *f);
                out.truncate(FAN);
            }
        }
        (out, total)
    }
}

/// What followed each run of up to [`ORDER`] tokens.
#[derive(Clone, Debug, Default)]
struct Repeats(Table<u64, Seen>);

impl Repeats {
    /// Takes the token at `at`, which followed all before it.
    fn add(&mut self, text: &[u32], at: usize) {
        let new = Follow {
            token: text[at],
            times: 1,
            last: at as u32,
        };
        for key in keys(&text[..at]) {
            let Some(seen) = self.0.get_mut(&key) else {
                let more = Vec::new();
                self.0.insert(key, Seen { first: new, more });
                continue;
            };
            let old = std::iter::once(&mut seen.first).chain(&mut seen.more);
            match old.into_iter().find(|f| f.token == new.token) {
                Some(f) => (f.times, f.last) = (f.times + 1, new.last),
                None => seen.more.push(new),
            }
        }
    }

    /// What followed the longest run that ends `text`, and its length. A run
    /// was seen only if every shorter one was.
    fn longest(&self, text: &[u32]) -> Option<(usize, &Seen)> {
        let held = keys(text).map_while(|key| self.0.get(&key));
        held.enumerate().last().map(|(n, seen)| (n + 1, seen))
    }
}

/// What earlier requests left.
#[derive(Clone, Debug, Default)]
struct Memory {
    repeats: Repeats,
    rows: Table<u32, [u32; ROW]>,
    texts: VecDeque<Vec<u32>>,
    held: usize,
}

impl Memory {
    fn leave(&mut self, text: Vec<u32>, most: usize) {
        let text = text[text.len().saturating_sub(most)..].to_vec();
        self.held += text.len();
        self.texts.push_back(text);
        let from = if self.held > most {
            // Half goes at once, so that the rest is seldom read again.
            while self.held > most / 2 && self.texts.len() > 1 {
                self.held -= self.texts.pop_front().map_or(0, |t| t.len());
            }
            self.repeats = Repeats::default();
            0
        } else {
            self.texts.len() - 1
        };
        for text in self.texts.range(from..) {
            (1..text.len()).for_each(|at| self.repeats.add(text, at));
        }
    }
}

/// A token offered at one place, with its kinds, the coarsest first.
#[derive(Clone, Copy, Debug)]
struct Offer {
    token: u32,
    kinds: [Option<u32>; 4],
}

/// What was offered at one chance: the likeliest line, and every offer after
/// its first 0, 1, 2 and so on tokens.
#[derive(Clone, Debug)]
struct Chance {
    at: usize,
    line: Vec<u32>,
    offers: Vec<Vec<Offer>>,
}

#[derive(Clone, Debug, Default)]
struct Request {
    text: Vec<u32>,
    repeats: Repeats,
    /// The model's last row: ids and thousandths of minus their log chance.
    last: Vec<(u32, u32)>,
    open: VecDeque<Chance>,
    /// Rows that came before the request's text was known, each with the
    /// token before it.
    early: Vec<(u32, [u32; ROW])>,
    /// Its own memory, for a request that is to leave none.
    alone: Option<Memory>,
}

/// The tokens to draft now.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Draft {
    pub tokens: Vec<u32>,
    /// A draft is worth it, but a plain step is queued already: let that one
    /// run, queue none behind it, and ask again.
    pub hold: bool,
}

/// How a line is measured out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lengths {
    /// Only lengths that have a price.
    Priced,
    /// Also the whole line, at the price of the next length that has one.
    Any,
}

/// The rule, and all it holds. A pure function of the calls made.
#[derive(Clone, Debug)]
pub struct Counted {
    /// The shortest first.
    prices: Vec<Price>,
    after: u32,
    lengths: Lengths,
    most: usize,
    memory: Memory,
    /// By kind: times right, chances.
    counts: Table<u32, (u32, u32)>,
    running: HashMap<u64, Request>,
    /// Tokens brought and hundredths of a plain step spent.
    pace: (u64, u64),
    /// A plain step is queued behind the one that ran last.
    queued: bool,
    /// The step being planned was asked for a draft; whether it holds.
    asked: Option<bool>,
}

fn length(run: usize) -> u32 {
    match run {
        0..=2 => run as u32,
        3..=4 => 3,
        5..=7 => 4,
        _ => 5,
    }
}

fn shared(times: u32, total: u32) -> u32 {
    match times {
        n if n == total => 4 + 4 * u32::from(total >= 3),
        n if 3 * n <= total => 1,
        n if 3 * n <= 2 * total => 2,
        _ => 3,
    }
}

/// How likely the last row found a token, in thousandths of minus its log
/// chance.
fn said(odds: u32) -> u32 {
    match odds {
        0..3000 => 1,
        3000..5000 => 2,
        5000..7000 => 3,
        7000..9000 => 4,
        9000..11_000 => 5,
        _ => 6,
    }
}

/// The kinds of a token at depth `deep`: `[length, share]` of its repeats in
/// the request, the same in the history, the class of its place in the row
/// kept for the token before, and what the last row said of it.
fn kinds([a, b, c, d, e]: [u32; 5], r: u32, deep: u32) -> [Option<u32>; 4] {
    let two = deep.min(2);
    let of = |tag: u32, facts: [u32; 6], deep: u32| {
        let packed = facts.iter().fold(tag, |x, fact| (x << 4) | fact);
        Some((packed << 2) | deep)
    };
    let all = of(4, [a, b, c, d, r, e], deep);
    if a + c == 0 {
        return [of(3, [0, 0, 0, 0, r, e], two), None, None, all];
    }
    [
        of(0, [a, b, 0, 0, 0, 0], two),
        of(1, [a, b, c, d, 0, 0], two),
        of(2, [a, b, c, d, r, 0], two),
        all,
    ]
}

impl Counted {
    /// `prices` as [`check_prices`] wants them. `after` is what a plain step
    /// costs more when none was queued ahead of it, 0 where none ever is. At
    /// most `most` tokens of earlier requests are kept.
    pub fn new(
        prices: &[Price],
        after: u32,
        lengths: Lengths,
        most: usize,
    ) -> Result<Counted, OmError> {
        check_prices(prices)?;
        if after >= PLAIN {
            return Err(OmError::Refused(format!(
                "regulator.counted: a step that was not queued ahead costs a whole step more (after={after})"
            )));
        }
        Ok(Counted {
            prices: prices.iter().rev().copied().collect(),
            after,
            lengths,
            most,
            memory: Memory::default(),
            counts: Table::default(),
            running: HashMap::new(),
            pace: (0, 0),
            queued: false,
            asked: None,
        })
    }

    /// The text of `id` so far, if it was opened.
    pub fn text(&self, id: u64) -> Option<&[u32]> {
        let r = self.running.get(&id)?;
        (!r.text.is_empty()).then_some(&r.text)
    }

    /// The whole line of the last chance of `id`, drafted or not.
    pub fn line(&self, id: u64) -> Option<&[u32]> {
        Some(&self.running.get(&id)?.open.back()?.line)
    }

    /// Reads all that `id` holds. `alone` keeps its text and rows to itself.
    pub fn open(&mut self, id: u64, text: &[u32], alone: bool) {
        let old = self.running.remove(&id).unwrap_or_default();
        let mut r = Request {
            text: text.to_vec(),
            last: old.last,
            alone: alone.then(Memory::default),
            ..Request::default()
        };
        (1..text.len()).for_each(|at| r.repeats.add(text, at));
        let memory = r.alone.as_mut().unwrap_or(&mut self.memory);
        memory.rows.extend(old.early);
        self.running.insert(id, r);
    }

    /// What a step wrote after `before`: its tokens, the row each came from
    /// (none where the engine gives none) and the last row.
    pub fn take(
        &mut self,
        id: u64,
        mut before: u32,
        tokens: &[u32],
        rows: &[[u32; ROW]],
        last: &[(u32, u32)],
    ) {
        let r = self.running.entry(id).or_default();
        for (n, &token) in tokens.iter().enumerate() {
            let row = rows.get(n).map(|row| (before, *row));
            before = token;
            if r.text.is_empty() {
                r.early.extend(row);
                continue;
            }
            let memory = r.alone.as_mut().unwrap_or(&mut self.memory);
            memory.rows.extend(row);
            r.text.push(token);
            r.repeats.add(&r.text, r.text.len() - 1);
        }
        r.last = last.to_vec();
        while let Some(c) = r.open.front().filter(|c| c.at + DEEP < r.text.len()) {
            learn(&mut self.counts, c, &r.text[c.at..=c.at + DEEP]);
            r.open.pop_front();
        }
    }

    /// The step that was planned ran with `drafted` drafts and brought
    /// `tokens`. Nothing is paid for one no draft was asked for.
    pub fn pay(&mut self, drafted: usize, tokens: usize) {
        let Some(hold) = self.asked.take() else {
            self.queued = false;
            return;
        };
        let cost = match (drafted, self.queued) {
            (0, true) => PLAIN,
            (0, false) => PLAIN + self.after,
            _ => self.price(drafted).map_or(0, |p| p.hundredths),
        };
        self.queued = drafted == 0 && !hold && self.after > 0;
        self.pace.0 += tokens as u64;
        self.pace.1 += u64::from(cost);
        if self.pace.1 >> 40 > 0 {
            self.pace = (self.pace.0 / 2, self.pace.1 / 2);
        }
    }

    /// `id` ended: what is still open is learned as far as the text goes, and
    /// the text is left for later requests.
    pub fn close(&mut self, id: u64) {
        let Some(r) = self.running.remove(&id) else {
            return;
        };
        for c in &r.open {
            learn(&mut self.counts, c, &r.text[c.at..]);
        }
        if r.alone.is_none() && !r.text.is_empty() {
            self.memory.leave(r.text, self.most);
        }
    }

    /// The shortest priced length that holds `drafted` drafts.
    fn price(&self, drafted: usize) -> Option<&Price> {
        self.prices
            .iter()
            .find(|p| usize::from(p.length) >= drafted)
    }

    fn rate(&self, kinds: &[Option<u32>; 4]) -> u128 {
        kinds.iter().flatten().fold(START, |p, kind| {
            let (right, chances) = self.counts.get(kind).copied().unwrap_or_default();
            (u128::from(right) * ONE + LEAN * p) / (u128::from(chances) + LEAN)
        })
    }

    /// The offers for the token after `text`, the likeliest first, among
    /// equals the first found.
    fn offers(&self, r: &Request, text: &[u32], deep: usize) -> Vec<(u128, Offer)> {
        let memory = r.alone.as_ref().unwrap_or(&self.memory);
        let mut known: Vec<(u32, [u32; 5])> = Vec::new();
        let mut note = |token: u32, at: usize, facts: &[u32]| {
            let i = known.iter().position(|k| k.0 == token).unwrap_or_else(|| {
                known.push((token, [0; 5]));
                known.len() - 1
            });
            known[i].1[at..at + facts.len()].copy_from_slice(facts);
        };
        for (at, repeats) in [(0, &r.repeats), (2, &memory.repeats)] {
            if let Some((run, seen)) = repeats.longest(text) {
                let (best, total) = seen.best();
                for f in best {
                    note(f.token, at, &[length(run), shared(f.times, total)]);
                }
            }
        }
        if let Some(row) = text.last().and_then(|t| memory.rows.get(t)) {
            for (token, class) in row.iter().zip([1, 2, 2, 3, 3, 3]) {
                note(*token, 4, &[class]);
            }
        }
        let ranked = r.last.get(1..).unwrap_or_default();
        if deep == 1 {
            for (token, _) in ranked.iter().take(RUNNERS) {
                note(*token, 0, &[]);
            }
        }
        let mut out: Vec<(u128, Offer)> = known
            .into_iter()
            .map(|(token, facts)| {
                let odds = ranked
                    .iter()
                    .find(|x| x.0 == token)
                    .map_or(0, |x| said(x.1));
                let kinds = kinds(facts, odds, deep.min(3) as u32);
                (self.rate(&kinds), Offer { token, kinds })
            })
            .collect();
        out.sort_by_key(|(p, _)| std::cmp::Reverse(*p));
        out
    }

    /// How many of the line's tokens to draft: as many as bring the most
    /// above what their steps are worth, none if none does.
    fn choose(&self, odds: &[u128]) -> usize {
        // Tokens a step so far, at least one: `num / den`, in hundredths.
        let (num, den) = match (self.pace.0 * u64::from(PLAIN), self.pace.1) {
            (num, den) if num > den && den > 0 => (i128::from(num), i128::from(den)),
            _ => (1, 1),
        };
        let worth = |tokens: u128, price: u32| {
            tokens as i128 * i128::from(PLAIN) * den - ((num * i128::from(price)) << 60)
        };
        let (mut n, mut most, mut total) = (0, worth(ONE, PLAIN), ONE);
        for (i, p) in odds.iter().enumerate() {
            total += p;
            let Some(price) = self.price(i + 1) else {
                break;
            };
            let whole = self.lengths == Lengths::Any && i + 1 == odds.len();
            if usize::from(price.length) == i + 1 || whole {
                let left = if self.queued { self.after } else { 0 };
                let w = worth(total, price.hundredths + left);
                if w > most {
                    (n, most) = (i + 1, w);
                }
            }
        }
        n
    }

    /// What to draft after the text of `id`, which was opened: at most `cap`
    /// tokens, and none of `stops`. Every call is one chance to learn from.
    pub fn draft(&mut self, id: u64, cap: usize, stops: &[u32]) -> Draft {
        let Some(mut r) = self.running.remove(&id) else {
            return Draft::default();
        };
        let longest = self.prices.last().map_or(0, |p| usize::from(p.length));
        let from = r.text.len().saturating_sub(ORDER);
        let mut text = r.text[from..].to_vec();
        let start = text.len();
        let (mut odds, mut offers, mut p) = (Vec::new(), Vec::new(), ONE);
        loop {
            let depth = text.len() - start;
            let here = self.offers(&r, &text, depth + 1);
            let best = here.first().map(|(q, o)| (*q, o.token));
            offers.push(here.into_iter().map(|(_, offer)| offer).collect());
            let Some((q, token)) = best.filter(|_| depth < longest) else {
                break;
            };
            p = (p * q) >> 60;
            odds.push(p);
            text.push(token);
            if depth + 1 == DEEP {
                break;
            }
        }
        let line = text.split_off(start);
        let clear = line.iter().take(cap).take_while(|t| !stops.contains(t));
        let clear = clear.count();
        let n = self.choose(&odds[..clear]);
        let hold = n > 0 && self.queued;
        let tokens = if hold { Vec::new() } else { line[..n].to_vec() };
        let at = r.text.len();
        r.open.push_back(Chance { at, line, offers });
        self.running.insert(id, r);
        self.asked = Some(hold);
        Draft { tokens, hold }
    }
}

/// Counts every offer whose path the text took, up to where `truth` ends.
fn learn(counts: &mut Table<u32, (u32, u32)>, chance: &Chance, truth: &[u32]) {
    for (deep, offers) in chance.offers.iter().enumerate() {
        if deep >= truth.len() || truth[..deep] != chance.line[..deep] {
            break;
        }
        for offer in offers {
            for kind in offer.kinds.iter().flatten() {
                let (right, chances) = counts.entry(*kind).or_default();
                *right += u32::from(offer.token == truth[deep]);
                *chances += 1;
            }
        }
    }
}
