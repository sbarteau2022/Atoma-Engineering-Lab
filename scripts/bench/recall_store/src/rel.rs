//! Arm TORUS-REL (card part 7): a relational (typed scope) address as the
//! second key of the recall store, against token-hash, flat, exact-structure
//! and a full-parse oracle, on CODE only.
//!
//! Provenance: written in this repository for TORUS-REL, 2026-12-19.

use om_torus::recall_store::{address, unit, Pieces, Rule, Store, Verdict, CARD_PARAMS};
use om_torus::scope::Tracker;
use std::collections::HashMap;
use std::time::Instant;

const DIMS: usize = 8;
const BUCKET: usize = 1024;
const VOTERS: usize = 16;
const EXACT_LEVELS: usize = 4;
const SEED_SCOPE: u64 = CARD_PARAMS.seed ^ 0x0073_636f_7065;
const SEED_ORACLE: u64 = CARD_PARAMS.seed ^ 0x6f72_6163_6c65;

/// One code stream: ids, and per position the scope address, the oracle
/// address and the hash of the scope path's first four levels.
pub struct Coded {
    pub ids: Vec<u32>,
    scope: Vec<[u32; DIMS]>,
    oracle: Vec<[u32; DIMS]>,
    exact: Vec<u64>,
}

fn fold(seed: u64, path: &[u32]) -> [u32; DIMS] {
    let mut a = [0u32; DIMS];
    for (j, slot) in a.iter_mut().enumerate() {
        let mut t = 0u32;
        for (i, &k) in path.iter().enumerate() {
            t = t.wrapping_add(unit(seed, j as u32, k) >> i);
        }
        *slot = t;
    }
    a
}

fn path_hash(path: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &k in path.iter().take(EXACT_LEVELS) {
        h = (h ^ k as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^ (path.len().min(EXACT_LEVELS) as u64)
}

/// Codes one file. `None` when the ids' bytes do not concatenate to the
/// source (the file is excluded and counted, part 7.2).
pub fn code(
    src: &[u8],
    ids: Vec<u32>,
    bytes_of: &dyn Fn(u32) -> Option<Vec<u8>>,
    parser: &mut tree_sitter::Parser,
) -> Option<Coded> {
    let mut ends = Vec::with_capacity(ids.len());
    let mut at = 0usize;
    for &id in &ids {
        let b = bytes_of(id)?;
        if src.get(at..at + b.len())? != b.as_slice() {
            return None;
        }
        at += b.len();
        ends.push(at);
    }
    if at != src.len() {
        return None;
    }
    // Prefix-only scope paths: the tracker reads bytes up to each token's end.
    let mut tr = Tracker::default();
    let mut path = Vec::new();
    let mut scope = Vec::with_capacity(ids.len());
    let mut exact = Vec::with_capacity(ids.len());
    let mut fed = 0usize;
    for &e in &ends {
        while fed < e {
            tr.push(src[fed]);
            fed += 1;
        }
        tr.path(&mut path);
        scope.push(fold(SEED_SCOPE, &path));
        exact.push(path_hash(&path));
    }
    // Oracle: full-file parse, named ancestors of each token's last byte.
    let tree = parser.parse(src, None)?;
    let root = tree.root_node();
    let mut oracle = Vec::with_capacity(ids.len());
    let mut start = 0usize;
    for &e in &ends {
        path.clear();
        if e > start {
            let mut n = root.descendant_for_byte_range(e - 1, e - 1);
            while let Some(x) = n {
                if x.is_named() && path.len() < 16 {
                    path.push(x.kind_id() as u32);
                }
                n = x.parent();
            }
        }
        oracle.push(fold(SEED_ORACLE, &path));
        start = e;
    }
    Some(Coded {
        ids,
        scope,
        oracle,
        exact,
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arm {
    F,
    S1Scope,
    FbScope,
    FbHash,
    FbFlat,
    FbExact,
    FbOracle,
    /// The store's own `Rule::Scope` (the served code path): must equal FbScope.
    StoreScope,
}

impl Arm {
    pub const ALL: [Arm; 8] = [
        Arm::F,
        Arm::S1Scope,
        Arm::FbScope,
        Arm::FbHash,
        Arm::FbFlat,
        Arm::FbExact,
        Arm::FbOracle,
        Arm::StoreScope,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Arm::F => "F",
            Arm::S1Scope => "S1-scope",
            Arm::FbScope => "FB-scope",
            Arm::FbHash => "FB-hash",
            Arm::FbFlat => "FB-flat",
            Arm::FbExact => "FB-exact",
            Arm::FbOracle => "FB-oracle",
            Arm::StoreScope => "scope(store)",
        }
    }
}

/// The store, plus per store position the coded addresses and the
/// last-token index (positions with a stored token after them).
pub struct Home<'a> {
    pub store: Store,
    coded: &'a [Coded],
    /// Store position -> (stream, offset in stream).
    loc: Vec<(u32, u32)>,
    by_last: HashMap<u32, Vec<u32>>,
}

impl<'a> Home<'a> {
    pub fn build(coded: &'a [Coded], pieces: Pieces) -> Home<'a> {
        let streams: Vec<Vec<u32>> = coded.iter().map(|c| c.ids.clone()).collect();
        let store = Store::build_with_pieces(CARD_PARAMS, &streams, pieces).expect("store");
        let mut loc = Vec::new();
        let mut by_last: HashMap<u32, Vec<u32>> = HashMap::new();
        for (s, c) in coded.iter().enumerate() {
            for (k, &t) in c.ids.iter().enumerate() {
                let pos = loc.len() as u32;
                loc.push((s as u32, k as u32));
                if k + 1 < c.ids.len() {
                    by_last.entry(t).or_default().push(pos);
                }
            }
        }
        Home {
            store,
            coded,
            loc,
            by_last,
        }
    }

    fn at(&self, pos: u32) -> (&Coded, usize) {
        let (s, k) = self.loc[pos as usize];
        (&self.coded[s as usize], k as usize)
    }

    fn kscore(&self, q: &[u32; DIMS], k: &[u32; DIMS]) -> i64 {
        q.iter()
            .zip(k)
            .map(|(a, b)| self.store.kernel(a.wrapping_sub(*b)))
            .sum()
    }

    fn top(&self, mut scored: Vec<(u32, i64)>) -> Vec<(u32, i64)> {
        // Highest score first; on a tie the more recent position.
        scored.sort_by(|a, b| b.1.cmp(&a.1).then(b.0.cmp(&a.0)));
        scored.truncate(VOTERS);
        // Consensus expects most recent first.
        scored.sort_by_key(|b| std::cmp::Reverse(b.0));
        scored
    }

    /// One read under `arm`. `q` is the query stream at context length `p`.
    /// Returns the verdict and whether the fallback key was used.
    pub fn read(&self, q: &Coded, p: usize, arm: Arm, exclude: Option<u32>) -> (Verdict, bool) {
        let ctx = &q.ids[..p];
        let exact = self.store.candidates(ctx, exclude);
        let last = p - 1;
        if arm == Arm::F {
            return (self.store.read(ctx, Rule::Freq, exclude), false);
        }
        if arm == Arm::S1Scope {
            if exact.is_empty() {
                return (Verdict::Miss, false);
            }
            let voters = exact
                .iter()
                .map(|&c| {
                    let (cs, k) = self.at(c);
                    (c, self.kscore(&q.scope[last], &cs.scope[k]))
                })
                .collect();
            return (self.store.consensus(voters), false);
        }
        if !exact.is_empty() {
            return (self.store.read(ctx, Rule::Freq, exclude), false);
        }
        let Some(bucket) = self.by_last.get(&ctx[last]) else {
            return (Verdict::Miss, true);
        };
        let recent: Vec<u32> = bucket
            .iter()
            .rev()
            .filter(|&&c| Some(self.loc[c as usize].0) != exclude)
            .take(BUCKET)
            .copied()
            .collect();
        if recent.is_empty() {
            return (Verdict::Miss, true);
        }
        let voters: Vec<(u32, i64)> = match arm {
            Arm::FbScope => self.top(
                recent
                    .iter()
                    .map(|&c| {
                        let (cs, k) = self.at(c);
                        (c, self.kscore(&q.scope[last], &cs.scope[k]))
                    })
                    .collect(),
            ),
            Arm::FbOracle => self.top(
                recent
                    .iter()
                    .map(|&c| {
                        let (cs, k) = self.at(c);
                        (c, self.kscore(&q.oracle[last], &cs.oracle[k]))
                    })
                    .collect(),
            ),
            Arm::FbHash => {
                let mut qa = vec![0u32; DIMS];
                address(&CARD_PARAMS, ctx, &mut qa);
                self.top(
                    recent
                        .iter()
                        .map(|&c| (c, self.store.score(&qa, c as usize)))
                        .collect(),
                )
            }
            Arm::FbFlat => recent.iter().take(VOTERS).map(|&c| (c, 1)).collect(),
            Arm::FbExact => recent
                .iter()
                .filter(|&&c| {
                    let (cs, k) = self.at(c);
                    cs.exact[k] == q.exact[last]
                })
                .take(VOTERS)
                .map(|&c| (c, 1))
                .collect(),
            Arm::F | Arm::S1Scope | Arm::StoreScope => unreachable!(),
        };
        if voters.is_empty() {
            return (Verdict::Miss, true);
        }
        (self.store.consensus(voters), true)
    }
}

#[derive(Default, Clone, Copy)]
pub struct Tally {
    pub tokens: u64,
    pub steps: u64,
    pub drafted_steps: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub fb_steps: u64,
    pub fb_drafted_steps: u64,
    pub fb_drafted: u64,
    pub fb_accepted: u64,
    pub ns: u128,
}

pub fn run(home: &Home<'_>, qs: &[(&Coded, Option<u32>)], arm: Arm) -> Tally {
    let mut t = Tally::default();
    for (q, exclude) in qs {
        let n = q.ids.len();
        let mut p = 1;
        let mut cur = home.store.scope_cursor();
        while p < n {
            let t0 = Instant::now();
            let (v, fb) = if arm == Arm::StoreScope {
                let ctx = &q.ids[..p];
                cur.advance(&home.store, ctx);
                let fb = home.store.candidates(ctx, *exclude).is_empty();
                (home.store.read_scoped(ctx, &cur, *exclude), fb)
            } else {
                home.read(q, p, arm, *exclude)
            };
            t.ns += t0.elapsed().as_nanos();
            let a = match &v {
                Verdict::Recall { tokens, .. } => {
                    let a = tokens
                        .iter()
                        .zip(&q.ids[p..])
                        .take_while(|(d, y)| d == y)
                        .count();
                    t.drafted_steps += 1;
                    t.drafted += tokens.len() as u64;
                    if fb {
                        t.fb_drafted_steps += 1;
                        t.fb_drafted += tokens.len() as u64;
                        t.fb_accepted += a as u64;
                    }
                    a
                }
                _ => 0,
            };
            if fb {
                t.fb_steps += 1;
            }
            t.accepted += a as u64;
            let emit = (a + 1).min(n - p);
            t.tokens += emit as u64;
            t.steps += 1;
            p += emit;
        }
    }
    t
}
