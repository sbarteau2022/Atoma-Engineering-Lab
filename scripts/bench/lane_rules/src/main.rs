//! Three match rules for draft lane S, side by side on one suffix automaton.
//! What is measured and why: `evidence/review/lane-recency-rule.txt`, part 4.
//!
//!   E  exact: the most recent earlier end of the longest repeated suffix
//!   B  carry: the held end plus one while the match continues, else one
//!      stored end per state (set at creation and each time it answers)
//!   C  first: the first end of the state's strings
//!
//! Usage: lane-rules <tokenizer dir> NAME=path[@bytes] | NAME=old+new ...
//! `old+new` scores the second file only. With no corpus it runs the self
//! test and the stream counts alone.
//!
//! With corpora it then scores part 7's arms (most recent and most
//! relational): E, S, V, R and the oracles O8 and Oall, and part 8's
//! phrase arms: T, F, W, TW and CEIL, and part 9's class address and gates.
//!
//! Provenance: written in this repository for LANE-RECENCY, 2026-12-18.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;

const NONE: u32 = u32::MAX;
const MIN_MATCH: u32 = 3;
const DRAFT: usize = 16;

struct State {
    len: u32,
    link: u32,
    next: HashMap<u32, u32>,
    /// E: the most recent end of the state's strings.
    recent: u32,
    /// B: one stored end, renewed when the state answers.
    stored: u32,
    /// C: the first end.
    first: u32,
}

/// What the three rules hold after an append.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ends {
    len: u32,
    e: u32,
    b: u32,
    c: u32,
}

struct Sam {
    tokens: Vec<u32>,
    states: Vec<State>,
    last: u32,
    /// B's held end for the longest repeated suffix of any length.
    held: Option<u32>,
    /// Changes of preferred child on the root path, summed over appends.
    switches: u64,
    /// Root-path nodes visited by E's walk, summed over appends.
    walked: u64,
}

impl Sam {
    fn new() -> Sam {
        let root = State {
            len: 0,
            link: NONE,
            next: HashMap::new(),
            recent: NONE,
            stored: NONE,
            first: NONE,
        };
        Sam {
            tokens: Vec::new(),
            states: vec![root],
            last: 0,
            held: None,
            switches: 0,
            walked: 0,
        }
    }

    fn push(&mut self, c: u32) -> Option<Ends> {
        let i = self.tokens.len() as u32;
        self.tokens.push(c);
        let cur = self.states.len() as u32;
        let len = self.states[self.last as usize].len + 1;
        self.states.push(State {
            len,
            link: NONE,
            next: HashMap::new(),
            recent: i,
            stored: i,
            first: i,
        });
        let mut p = self.last;
        while p != NONE && !self.states[p as usize].next.contains_key(&c) {
            self.states[p as usize].next.insert(c, cur);
            p = self.states[p as usize].link;
        }
        let link = if p == NONE {
            0
        } else {
            let q = self.states[p as usize].next[&c];
            if self.states[q as usize].len == self.states[p as usize].len + 1 {
                q
            } else {
                let clone = self.states.len() as u32;
                let (ql, qn, qr, qs, qf) = {
                    let s = &self.states[q as usize];
                    (s.link, s.next.clone(), s.recent, s.stored, s.first)
                };
                let cl = self.states[p as usize].len + 1;
                self.states.push(State {
                    len: cl,
                    link: ql,
                    next: qn,
                    recent: qr,
                    stored: qs,
                    first: qf,
                });
                let mut r = p;
                while r != NONE && self.states[r as usize].next.get(&c) == Some(&q) {
                    self.states[r as usize].next.insert(c, clone);
                    r = self.states[r as usize].link;
                }
                self.states[q as usize].link = clone;
                clone
            }
        };
        self.states[cur as usize].link = link;
        self.last = cur;

        let u = link as usize;
        let l = self.states[u].len;
        let ends = if link == 0 {
            self.held = None;
            None
        } else {
            let e = self.states[u].recent;
            let b = match self.held {
                Some(q) if self.tokens[q as usize + 1] == c => q + 1,
                _ => self.states[u].stored,
            };
            self.states[u].stored = i;
            self.held = Some(b);
            Some(Ends {
                len: l,
                e,
                b,
                c: self.states[u].first,
            })
        };
        // E's update: every suffix-link ancestor of the new state gains the
        // end `i`. A node whose most recent end was not its path child's is a
        // node whose preferred child changes.
        let mut child_old = NONE;
        let mut v = link;
        while v != NONE {
            let old = self.states[v as usize].recent;
            if v != 0 || old != NONE {
                self.walked += 1;
                if old != child_old {
                    self.switches += 1;
                }
            }
            self.states[v as usize].recent = i;
            child_old = old;
            v = self.states[v as usize].link;
        }
        ends
    }
}

/// The longest suffix of `t[..=i]` that ends earlier too, with its most
/// recent, and first, earlier end. Quadratic; the self test's reference.
fn brute(t: &[u32], i: usize) -> Option<(u32, u32, u32)> {
    let mut best: Option<(u32, u32, u32)> = None;
    for e in 0..i {
        let mut l = 0;
        while l <= e && t[e - l] == t[i - l] {
            l += 1;
        }
        let l = l as u32;
        if l == 0 {
            continue;
        }
        match best {
            Some((bl, _, f)) if bl == l => best = Some((l, e as u32, f)),
            Some((bl, _, _)) if bl > l => {}
            _ => best = Some((l, e as u32, e as u32)),
        }
    }
    best
}

fn occurs(t: &[u32], i: usize, len: u32, end: u32) -> bool {
    let (l, e) = (len as usize, end as usize);
    e < i && e + 1 >= l && t[e + 1 - l..=e] == t[i + 1 - l..=i]
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 33
}

/// E and C against the quadratic reference, and B a true occurrence of the
/// same length, on small streams of several alphabets.
fn self_test() -> Result<u64, String> {
    let mut checked = 0u64;
    let mut seed = 0x4c41_4e45u64;
    for case in 0..400u32 {
        let alphabet = [1u64, 2, 2, 3, 4, 7, 50][case as usize % 7];
        let n = 1 + (lcg(&mut seed) % 180) as usize;
        let mut sam = Sam::new();
        for i in 0..n {
            let c = (lcg(&mut seed) % alphabet) as u32;
            let got = sam.push(c);
            let want = brute(&sam.tokens, i);
            match (got, want) {
                (None, None) => {}
                (Some(g), Some((l, recent, first))) => {
                    if g.len != l || g.e != recent || g.c != first {
                        return Err(format!(
                            "case {case} at {i}: got {g:?}, reference ({l}, {recent}, {first})"
                        ));
                    }
                    if !occurs(&sam.tokens, i, g.len, g.b) {
                        return Err(format!(
                            "case {case} at {i}: carry end {} is not an occurrence",
                            g.b
                        ));
                    }
                }
                (g, w) => return Err(format!("case {case} at {i}: got {g:?}, reference {w:?}")),
            }
            checked += 1;
        }
    }
    Ok(checked)
}

fn thue_morse(n: usize) -> Vec<u32> {
    (0..n).map(|i| (i as u64).count_ones() & 1).collect()
}

fn fibonacci(n: usize) -> Vec<u32> {
    let (mut a, mut b) = (vec![0u32], vec![0u32, 1]);
    while b.len() < n {
        let mut next = b.clone();
        next.extend_from_slice(&a);
        a = b;
        b = next;
    }
    b.truncate(n);
    b
}

#[derive(Default)]
struct Score {
    scored: u64,
    hit: [u64; 3],
    run: [u64; 3],
    same: [u64; 3],
    carried: u64,
}

fn score(tokens: &[u32], from: usize) -> (Score, u64, u64) {
    let mut sam = Sam::new();
    let mut s = Score::default();
    let n = tokens.len();
    for (i, &c) in tokens.iter().enumerate() {
        let before = sam.held;
        let Some(g) = sam.push(c) else { continue };
        if i % 97 == 0 {
            for end in [g.e, g.b, g.c] {
                assert!(
                    occurs(tokens, i, g.len, end),
                    "end {end} at {i} is not an occurrence"
                );
            }
        }
        if g.len < MIN_MATCH || i < from || i + 1 >= n {
            continue;
        }
        s.scored += 1;
        if before.is_some_and(|q| q + 1 == g.b) {
            s.carried += 1;
        }
        for (k, end) in [g.e, g.b, g.c].into_iter().enumerate() {
            let end = end as usize;
            let mut run = 0;
            while run < DRAFT
                && end + 1 + run <= i
                && i + 1 + run < n
                && tokens[end + 1 + run] == tokens[i + 1 + run]
            {
                run += 1;
            }
            s.hit[k] += u64::from(run > 0);
            s.run[k] += run as u64;
            s.same[k] += u64::from(end as u32 == g.e);
        }
    }
    (s, sam.switches, sam.walked)
}

/// Part 7: how many of the last `FRAME` structural tokens before `a` and
/// before `b` agree, read backwards until the first difference.
const FRAME: usize = 8;
const CANDS: usize = 8;

struct Skeleton {
    /// Positions of structural tokens, ascending.
    at: Vec<u32>,
    /// `before[p]`: structural tokens at positions below `p`.
    before: Vec<u32>,
}

impl Skeleton {
    fn new(structural: &[bool]) -> Skeleton {
        let mut at = Vec::new();
        let mut before = Vec::with_capacity(structural.len() + 1);
        for (i, &s) in structural.iter().enumerate() {
            before.push(at.len() as u32);
            if s {
                at.push(i as u32);
            }
        }
        before.push(at.len() as u32);
        Skeleton { at, before }
    }

    fn relation(&self, t: &[u32], a: usize, b: usize) -> usize {
        let (na, nb) = (self.before[a] as usize, self.before[b] as usize);
        let mut k = 0;
        while k < FRAME
            && k < na
            && k < nb
            && t[self.at[na - 1 - k] as usize] == t[self.at[nb - 1 - k] as usize]
        {
            k += 1;
        }
        k
    }
}

/// Arms of part 7.4 in order: E, S, V, R, O8, Oall.
#[derive(Default)]
struct Relational {
    scored: u64,
    hit: [u64; 6],
    run: [u64; 4],
    /// Positions where the 8 candidates do not all continue the same way.
    split: u64,
    /// Sum of candidates held (at most 8) and of all occurrences.
    cands: u64,
    occurrences: u64,
}

fn run_from(t: &[u32], end: usize, i: usize) -> usize {
    let mut run = 0;
    while run < DRAFT
        && end + 1 + run <= i
        && i + 1 + run < t.len()
        && t[end + 1 + run] == t[i + 1 + run]
    {
        run += 1;
    }
    run
}

/// Literal agreement of the strings ending at `e` and at `i`, up to `cap`.
fn agree(t: &[u32], e: usize, i: usize, cap: usize) -> usize {
    let mut k = 0;
    while k < cap && k <= e && t[e - k] == t[i - k] {
        k += 1;
    }
    k
}

fn relational(t: &[u32], structural: &[bool], from: usize) -> Relational {
    let sk = Skeleton::new(structural);
    let mut sam = Sam::new();
    let mut r = Relational::default();
    let mut grams: HashMap<[u32; 3], Vec<u32>> = HashMap::new();
    let n = t.len();
    for i in 0..n {
        let g = sam.push(t[i]);
        let key = (i >= 2).then(|| [t[i - 2], t[i - 1], t[i]]);
        if let (Some(g), Some(key)) = (g, key) {
            if g.len >= MIN_MATCH && i >= from && i + 1 < n {
                let len = g.len as usize;
                let ends = grams.get(&key).map(Vec::as_slice).unwrap_or(&[]);
                // Every earlier occurrence of the longest match, most recent first.
                let mut cand: Vec<usize> = Vec::new();
                let (mut all, mut any) = (0u64, false);
                for &e in ends.iter().rev() {
                    let e = e as usize;
                    if agree(t, e, i, len) == len {
                        all += 1;
                        any |= t[e + 1] == t[i + 1];
                        if cand.len() < CANDS {
                            cand.push(e);
                        }
                    }
                }
                assert_eq!(cand.first().copied(), Some(g.e as usize), "E at {i}");
                r.scored += 1;
                r.cands += cand.len() as u64;
                r.occurrences += all;
                let next = |e: usize| t[e + 1];
                r.split += u64::from(cand.iter().any(|&e| next(e) != next(cand[0])));
                let start = i + 1 - len;
                // S: highest relation, ties to the most recent.
                let mut s = cand[0];
                let mut best = sk.relation(t, start, s + 1 - len);
                for &e in &cand[1..] {
                    let rel = sk.relation(t, start, e + 1 - len);
                    if rel > best {
                        (s, best) = (e, rel);
                    }
                }
                // V: the continuation most candidates hold, ties to the most recent holder.
                let mut v = cand[0];
                let mut votes = 0;
                for &e in &cand {
                    let c = cand.iter().filter(|&&x| next(x) == next(e)).count();
                    if c > votes {
                        (v, votes) = (e, c);
                    }
                }
                // R: over the most recent occurrences of the last 3 tokens,
                // relation first, then the longest literal match, then recent.
                let mut rr = (0usize, 0usize, 0usize);
                let mut first = true;
                for &e in ends.iter().rev().take(CANDS) {
                    let e = e as usize;
                    let rel = sk.relation(t, i - 2, e - 2);
                    let lit = agree(t, e, i, len);
                    if first || (rel, lit) > (rr.1, rr.2) {
                        rr = (e, rel, lit);
                        first = false;
                    }
                }
                for (k, e) in [cand[0], s, v, rr.0].into_iter().enumerate() {
                    let run = run_from(t, e, i);
                    r.hit[k] += u64::from(run > 0);
                    r.run[k] += run as u64;
                }
                r.hit[4] += u64::from(cand.iter().any(|&e| next(e) == next(i)));
                r.hit[5] += u64::from(any);
            }
        }
        if let Some(key) = key {
            grams.entry(key).or_default().push(i as u32);
        }
    }
    r
}

/// One arm of part 8: boundaries answered, whole phrases given, tokens
/// accepted, and answers with nothing accepted.
#[derive(Default, Clone, Copy)]
struct Arm {
    answered: u64,
    whole: u64,
    accepted: u64,
    wrong: u64,
}

impl Arm {
    fn add(&mut self, accepted: usize, whole: bool) {
        self.answered += 1;
        self.whole += u64::from(whole);
        self.accepted += accepted as u64;
        self.wrong += u64::from(accepted == 0);
    }
}

/// Part 8.3 in order: T, F, W, TW.
#[derive(Default)]
struct Phrases {
    boundaries: u64,
    phrases: u64,
    tokens: u64,
    arm: [Arm; 4],
    ceil: u64,
    /// W where T does not give the phrase whole: answers and wholes.
    w_beyond: (u64, u64),
    /// F by address depth (1, 2, 3, 4 to 7, 8 or more).
    depth: [Arm; 5],
}

fn phrases(t: &[u32], structural: &[bool], from: usize) -> Phrases {
    let n = t.len();
    let mut starts = vec![0usize];
    for p in 0..n.saturating_sub(1) {
        if structural[p] && !structural[p + 1] {
            starts.push(p + 1);
        }
    }
    let count = starts.len();
    let span = |j: usize| starts[j]..starts.get(j + 1).copied().unwrap_or(n);
    let mut intern: HashMap<&[u32], u32> = HashMap::new();
    let ids: Vec<u32> = (0..count)
        .map(|j| {
            let next = intern.len() as u32;
            *intern.entry(&t[span(j)]).or_insert(next)
        })
        .collect();
    // The token rule's answer at the last token of each phrase.
    let mut sam = Sam::new();
    let mut ends: Vec<Option<Ends>> = Vec::with_capacity(n);
    for &c in t {
        ends.push(sam.push(c));
    }
    let common = |draft: &[u32], at: usize| {
        draft
            .iter()
            .take(DRAFT)
            .zip(&t[at..])
            .take_while(|(a, b)| a == b)
            .count()
    };
    let mut out = Phrases::default();
    let mut seen: HashMap<u32, Vec<u32>> = HashMap::new();
    for j in 0..count {
        let at = starts[j];
        if j >= 1 && at >= from && j + 1 < count {
            let want = span(j).len().min(DRAFT);
            out.boundaries += 1;
            out.ceil += u64::from(seen.contains_key(&ids[j]));
            // T
            let i = at - 1;
            let tt = ends[i]
                .as_ref()
                .filter(|g| g.len >= MIN_MATCH)
                .map(|g| run_from(t, g.e as usize, i));
            if let Some(acc) = tt {
                out.arm[0].add(acc, acc >= want);
            }
            let t_whole = tt.is_some_and(|acc| acc >= want);
            let phrase = |k: usize| {
                let acc = common(&t[span(k)], at);
                (acc, ids[k] == ids[j] || (want == DRAFT && acc == DRAFT))
            };
            // F
            // Phrase j - 1 itself is in `seen`; an earlier occurrence is one below it.
            let earlier = seen
                .get(&ids[j - 1])
                .map(|occ| &occ[..occ.len() - 1])
                .filter(|occ| !occ.is_empty());
            if let Some(occ) = earlier {
                let mut best = (0usize, 0usize);
                for &k in occ.iter().rev() {
                    let k = k as usize;
                    assert!(k + 1 < j, "F reads the phrase it predicts");
                    let mut m = 1;
                    while m <= k && m < j && ids[k - m] == ids[j - 1 - m] {
                        m += 1;
                    }
                    if m > best.1 {
                        best = (k, m);
                    }
                }
                let (acc, whole) = phrase(best.0 + 1);
                out.arm[1].add(acc, whole);
                let d = match best.1 {
                    1 => 0,
                    2 => 1,
                    3 => 2,
                    4..=7 => 3,
                    _ => 4,
                };
                out.depth[d].add(acc, whole);
            }
            // W
            let w = (j >= 2)
                .then(|| seen.get(&ids[j - 2]))
                .flatten()
                .and_then(|occ| {
                    occ.iter()
                        .rev()
                        .map(|&k| k as usize)
                        .find(|&k| k + 2 < j && ids[k + 1] != ids[j - 1])
                })
                .map(|k| phrase(k + 2));
            if let Some((acc, whole)) = w {
                out.arm[2].add(acc, whole);
                if !t_whole {
                    out.w_beyond.0 += 1;
                    out.w_beyond.1 += u64::from(whole);
                }
            }
            // TW
            match (tt, w) {
                (Some(acc), _) => out.arm[3].add(acc, acc >= want),
                (None, Some((acc, whole))) => out.arm[3].add(acc, whole),
                (None, None) => {}
            }
        }
        if at >= from {
            out.phrases += 1;
            out.tokens += span(j).len() as u64;
        }
        // Phrase j is complete before the boundary of phrase j + 1; its
        // index joins the occurrences of its identity only then.
        seen.entry(ids[j]).or_default().push(j as u32);
    }
    out
}

/// Part 9: address depth is capped here.
const DEPTH: usize = 16;

/// Part 9.3 results. Gates in order: none, exact depth 1, 2, 3, class depth
/// 1, 2, 3, token match length 6, 12, 24.
#[derive(Default)]
struct Address {
    boundaries: u64,
    /// Boundaries with exact and with class depth of 3 or more.
    deep: [u64; 2],
    /// FX, FC over all answers; FX, FC at depth 3 or more.
    f: [Arm; 4],
    gate: [Arm; 10],
    x: Arm,
    /// Classes holding more than one distinct phrase, distinct phrases, and
    /// the largest class's share of phrase occurrences (per cent).
    classes: (u64, u64, f64),
}

fn find(parent: &mut [u32], mut a: u32) -> u32 {
    while parent[a as usize] != a {
        parent[a as usize] = parent[parent[a as usize] as usize];
        a = parent[a as usize];
    }
    a
}

/// The deepest earlier occurrence of the address ending at phrase `j - 1`
/// under the identity `key`, ties to the most recent: (index, depth).
fn deepest(key: &[u32], j: usize) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for k in (0..j - 1).rev() {
        if key[k] != key[j - 1] {
            continue;
        }
        let mut m = 1;
        while m < DEPTH && m <= k && key[k - m] == key[j - 1 - m] {
            m += 1;
        }
        if best.is_none_or(|b| m > b.1) {
            best = Some((k, m));
            if m == DEPTH {
                break;
            }
        }
    }
    best
}

fn address(t: &[u32], structural: &[bool], from: usize) -> Address {
    let n = t.len();
    let mut starts = vec![0usize];
    for p in 0..n.saturating_sub(1) {
        if structural[p] && !structural[p + 1] {
            starts.push(p + 1);
        }
    }
    let count = starts.len();
    let span = |j: usize| starts[j]..starts.get(j + 1).copied().unwrap_or(n);
    let mut intern: HashMap<&[u32], u32> = HashMap::new();
    let ids: Vec<u32> = (0..count)
        .map(|j| {
            let next = intern.len() as u32;
            *intern.entry(&t[span(j)]).or_insert(next)
        })
        .collect();
    let distinct = intern.len();
    let mut sam = Sam::new();
    let ends: Vec<Option<Ends>> = t.iter().map(|&c| sam.push(c)).collect();
    let mut parent: Vec<u32> = (0..distinct as u32).collect();
    let mut slots: HashMap<(u32, u32), u32> = HashMap::new();
    // Class of each phrase seen so far, refreshed when a merge happens.
    let mut class: Vec<u32> = ids.clone();
    let mut out = Address::default();
    for j in 0..count {
        // Phrase j - 2 now has both neighbours complete: its slot is known.
        if j >= 3 {
            let (slot, filler) = ((ids[j - 3], ids[j - 1]), ids[j - 2]);
            let first = *slots.entry(slot).or_insert(filler);
            let (a, b) = (find(&mut parent, first), find(&mut parent, filler));
            if a != b {
                parent[a.max(b) as usize] = a.min(b);
                for (c, &id) in class.iter_mut().zip(&ids) {
                    *c = find(&mut parent, id);
                }
            }
        }
        let at = starts[j];
        if j == 0 || at < from || j + 1 >= count {
            continue;
        }
        let want = span(j).len().min(DRAFT);
        out.boundaries += 1;
        let phrase = |k: usize| {
            let acc = t[span(k)]
                .iter()
                .take(DRAFT)
                .zip(&t[at..])
                .take_while(|(a, b)| a == b)
                .count();
            (acc, ids[k] == ids[j] || (want == DRAFT && acc == DRAFT))
        };
        let fx = deepest(&ids, j);
        let fc = deepest(&class, j);
        for (slot, hit) in [(0, fx), (1, fc)] {
            if let Some((k, depth)) = hit {
                assert!(k + 1 < j, "the address reads the phrase it predicts");
                let (acc, whole) = phrase(k + 1);
                out.f[slot].add(acc, whole);
                if depth >= 3 {
                    out.deep[slot] += 1;
                    out.f[slot + 2].add(acc, whole);
                }
            }
        }
        let (dx, dc) = (fx.map_or(0, |x| x.1), fc.map_or(0, |x| x.1));
        let i = at - 1;
        let tt = ends[i]
            .as_ref()
            .filter(|g| g.len >= MIN_MATCH)
            .map(|g| (run_from(t, g.e as usize, i), g.len as usize));
        if let Some((acc, len)) = tt {
            let open = [
                true,
                dx >= 1,
                dx >= 2,
                dx >= 3,
                dc >= 1,
                dc >= 2,
                dc >= 3,
                len >= 6,
                len >= 12,
                len >= 24,
            ];
            for (g, ok) in open.into_iter().enumerate() {
                if ok {
                    out.gate[g].add(acc, acc >= want);
                }
            }
        }
        match (fc.filter(|x| x.1 >= 3), tt) {
            (Some((k, _)), _) => {
                let (acc, whole) = phrase(k + 1);
                out.x.add(acc, whole);
            }
            (None, Some((acc, _))) => out.x.add(acc, acc >= want),
            (None, None) => {}
        }
    }
    let mut size: HashMap<u32, (u64, u64)> = HashMap::new();
    let mut counted = vec![false; distinct];
    for &id in &ids {
        let e = size.entry(find(&mut parent, id)).or_default();
        e.0 += 1;
        if !counted[id as usize] {
            counted[id as usize] = true;
            e.1 += 1;
        }
    }
    out.classes = (
        size.values().filter(|x| x.1 > 1).count() as u64,
        distinct as u64,
        100.0 * size.values().map(|x| x.0).max().unwrap_or(0) as f64 / count.max(1) as f64,
    );
    out
}

/// Part 10.1 diagnostic (an oracle: it reads the phrase it describes).
#[derive(Default)]
struct Locate {
    boundaries: u64,
    open: u64,
    /// Open boundaries and recoverable tokens in classes R0 to R4.
    class: [(u64, u64); 5],
    /// Open boundaries and recoverable tokens under flags F8 and N32.
    flag: [(u64, u64); 2],
    /// T's accepted tokens over all boundaries.
    t_accepted: u64,
    /// Part 10.3, where T is silent: SH2, SH3, SH4, SH6, SHM.
    sh: [Arm; 5],
    /// SHM's answers by exact agreements among the 4 aligned places (1 to 4).
    anchors: [Arm; 4],
}

fn locate(t: &[u32], structural: &[bool], from: usize) -> Locate {
    let n = t.len();
    let mut starts = vec![0usize];
    for p in 0..n.saturating_sub(1) {
        if structural[p] && !structural[p + 1] {
            starts.push(p + 1);
        }
    }
    let count = starts.len();
    let span = |j: usize| starts[j]..starts.get(j + 1).copied().unwrap_or(n);
    let mut intern: HashMap<&[u32], u32> = HashMap::new();
    let ids: Vec<u32> = (0..count)
        .map(|j| {
            let next = intern.len() as u32;
            *intern.entry(&t[span(j)]).or_insert(next)
        })
        .collect();
    let mut shapes: HashMap<Vec<u32>, u32> = HashMap::new();
    let shape: Vec<u32> = (0..count)
        .map(|j| {
            let mut key: Vec<u32> = Vec::new();
            for p in span(j) {
                let sym = if structural[p] { t[p] + 1 } else { 0 };
                if sym != 0 || key.last() != Some(&0) {
                    key.push(sym);
                }
            }
            let next = shapes.len() as u32;
            *shapes.entry(key).or_insert(next)
        })
        .collect();
    let mut sam = Sam::new();
    let ends: Vec<Option<Ends>> = t.iter().map(|&c| sam.push(c)).collect();
    let mut seen: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut freq = vec![0u32; intern.len()];
    let mut out = Locate::default();
    for j in 0..count {
        let at = starts[j];
        if j >= 1 && at >= from && j + 1 < count {
            out.boundaries += 1;
            let want = span(j).len().min(DRAFT);
            let i = at - 1;
            let tt = ends[i]
                .as_ref()
                .filter(|g| g.len >= MIN_MATCH)
                .map(|g| run_from(t, g.e as usize, i));
            let acc = tt.unwrap_or(0);
            out.t_accepted += acc as u64;
            if tt.is_none() {
                // The 16 tokens that followed phrase k, against what comes.
                let follow = |k: usize| {
                    assert!(k + 1 < j, "the shape address reads the phrase it predicts");
                    let p = starts[k + 1];
                    (0..DRAFT)
                        .take_while(|&r| at + r < n && t[p + r] == t[at + r])
                        .count()
                };
                if let Some((k, depth)) = deepest(&shape, j) {
                    for (slot, d) in [2, 3, 4, 6].into_iter().enumerate() {
                        if depth >= d {
                            out.sh[slot].add(follow(k), false);
                        }
                    }
                }
                let mut best: Option<((usize, usize), usize)> = None;
                for k in (0..j - 1).rev() {
                    if shape[k] != shape[j - 1] {
                        continue;
                    }
                    let exact = (0..4usize.min(k + 1).min(j))
                        .filter(|&a| ids[k - a] == ids[j - 1 - a])
                        .count();
                    if exact == 0 {
                        continue;
                    }
                    let mut m = 1;
                    while m < DEPTH && m <= k && shape[k - m] == shape[j - 1 - m] {
                        m += 1;
                    }
                    if best.is_none_or(|b| (exact, m) > b.0) {
                        best = Some(((exact, m), k));
                    }
                }
                if let Some(((exact, _), k)) = best {
                    out.sh[4].add(follow(k), false);
                    out.anchors[exact - 1].add(follow(k), false);
                }
            }
            if let Some(occ) = seen.get(&ids[j]).filter(|_| acc < want) {
                out.open += 1;
                let gain = (want - acc) as u64;
                let near = |k: usize| {
                    (1..=4usize.min(k))
                        .any(|a| (1..=4usize.min(j)).any(|b| ids[k - a] == ids[j - b]))
                };
                let class = occ
                    .iter()
                    .map(|&k| k as usize)
                    .map(|k| {
                        if k >= 1 && ids[k - 1] == ids[j - 1] {
                            0
                        } else if k >= 1 && shape[k - 1] == shape[j - 1] {
                            1
                        } else if k >= 2 && j >= 2 && ids[k - 2] == ids[j - 2] {
                            2
                        } else if near(k) {
                            3
                        } else {
                            4
                        }
                    })
                    .min()
                    .unwrap_or(4);
                out.class[class].0 += 1;
                out.class[class].1 += gain;
                let mine = freq[ids[j] as usize];
                if freq.iter().filter(|&&f| f > mine).count() < 8 {
                    out.flag[0].0 += 1;
                    out.flag[0].1 += gain;
                }
                if occ.last().is_some_and(|&k| j - k as usize <= 32) {
                    out.flag[1].0 += 1;
                    out.flag[1].1 += gain;
                }
            }
        }
        seen.entry(ids[j]).or_default().push(j as u32);
        freq[ids[j] as usize] += 1;
    }
    out
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match self_test() {
        Ok(n) => println!("self test: {n} positions, E and C equal the quadratic reference, B always a true occurrence"),
        Err(e) => {
            eprintln!("self test FAILED: {e}");
            return ExitCode::FAILURE;
        }
    }
    println!();
    println!("H-1  preferred-child changes under E (per append), and root-path nodes walked");
    println!(
        "{:<12} {:>9} {:>12} {:>10} {:>9} {:>10}",
        "stream", "tokens", "changes", "per token", "x prev", "walk/token"
    );
    for (name, make) in [
        ("thue-morse", thue_morse as fn(usize) -> Vec<u32>),
        ("fibonacci", fibonacci),
    ] {
        let mut prev = 0f64;
        for p in 12..=18 {
            let n = 1usize << p;
            let (_, sw, walked) = score(&make(n), n);
            let per = sw as f64 / n as f64;
            let ratio = if prev > 0.0 {
                format!("{:.3}", per / prev)
            } else {
                "-".into()
            };
            println!(
                "{name:<12} {n:>9} {sw:>12} {per:>10.3} {ratio:>9} {:>10.2}",
                walked as f64 / n as f64
            );
            prev = per;
        }
    }
    if args.is_empty() {
        return ExitCode::SUCCESS;
    }
    let dir = PathBuf::from(&args[0]);
    let program = match om_discover::vocabulary(&dir).and_then(|v| om_transduce::compile(&v)) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("tokenizer in {}: {e:?}", dir.display());
            return ExitCode::FAILURE;
        }
    };
    let ids = |spec: &str| -> Result<Vec<u32>, String> {
        let (path, bytes) = match spec.split_once('@') {
            Some((p, b)) => (
                p,
                Some(b.parse::<usize>().map_err(|e| format!("{spec}: {e}"))?),
            ),
            None => (spec, None),
        };
        let mut data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if let Some(b) = bytes {
            let mut b = b.min(data.len());
            while b > 0 && b < data.len() && (data[b] & 0xC0) == 0x80 {
                b -= 1;
            }
            data.truncate(b);
        }
        program
            .ingress(&data)
            .map(|i| i.ids)
            .map_err(|e| format!("{path}: {e:?}"))
    };
    // Structural: decoded bytes not empty, no ASCII letter or digit, and no
    // byte of a non-ASCII character (those count as content).
    let structural = |ids: &[u32]| -> Vec<bool> {
        ids.iter()
            .map(|&id| {
                program.bytes_of(id).is_some_and(|b| {
                    !b.is_empty() && b.iter().all(|c| c.is_ascii() && !c.is_ascii_alphanumeric())
                })
            })
            .collect()
    };
    let mut part7: Vec<(String, Relational)> = Vec::new();
    let mut part8: Vec<(String, Phrases)> = Vec::new();
    let mut part9: Vec<(String, Address)> = Vec::new();
    let mut part10: Vec<(String, Locate)> = Vec::new();
    println!();
    println!("H-2 to H-4  rules on real token streams (E exact, B carry, C first); positions with a match of {MIN_MATCH} or more");
    println!(
        "{:<6} {:>7} {:>7} | {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} | {:>6} {:>6} | {:>7} | {:>8}",
        "corpus",
        "tokens",
        "scored",
        "hit E",
        "hit B",
        "hit C",
        "run E",
        "run B",
        "run C",
        "same B",
        "same C",
        "carried",
        "chg/tok"
    );
    for spec in &args[1..] {
        let Some((name, what)) = spec.split_once('=') else {
            eprintln!("{spec}: want NAME=path");
            return ExitCode::FAILURE;
        };
        let (tokens, from) = match what.split_once('+') {
            Some((old, new)) => match (ids(old), ids(new)) {
                (Ok(mut a), Ok(b)) => {
                    let from = a.len();
                    a.extend(b);
                    (a, from)
                }
                (Err(e), _) | (_, Err(e)) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            },
            None => match ids(what) {
                Ok(a) => (a, 0),
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            },
        };
        part9.push((
            name.to_string(),
            address(&tokens, &structural(&tokens), from),
        ));
        part10.push((
            name.to_string(),
            locate(&tokens, &structural(&tokens), from),
        ));
        part8.push((
            name.to_string(),
            phrases(&tokens, &structural(&tokens), from),
        ));
        part7.push((
            name.to_string(),
            relational(&tokens, &structural(&tokens), from),
        ));
        let (s, sw, _) = score(&tokens, from);
        let pct = |x: u64| 100.0 * x as f64 / s.scored.max(1) as f64;
        let mean = |x: u64| x as f64 / s.scored.max(1) as f64;
        println!(
            "{name:<6} {:>7} {:>7} | {:>6.2} {:>6.2} {:>6.2} | {:>6.3} {:>6.3} {:>6.3} | {:>6.2} {:>6.2} | {:>7.2} | {:>8.3}",
            tokens.len(),
            s.scored,
            pct(s.hit[0]),
            pct(s.hit[1]),
            pct(s.hit[2]),
            mean(s.run[0]),
            mean(s.run[1]),
            mean(s.run[2]),
            pct(s.same[1]),
            pct(s.same[2]),
            pct(s.carried),
            sw as f64 / tokens.len().max(1) as f64
        );
    }
    println!();
    println!("H-6 to H-9  which occurrence to draft from (part 7): E recent, S relation among the 8 most recent of the longest match, V vote, R relation first over the last 3 tokens, O8 and Oall oracles");
    println!(
        "{:<6} {:>7} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>6} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>6} {:>8}",
        "corpus", "scored", "hit E", "hit S", "hit V", "hit R", "O8", "Oall", "run E", "run S", "run V", "run R", "split", "cands", "occur"
    );
    for (name, r) in &part7 {
        let pct = |x: u64| 100.0 * x as f64 / r.scored.max(1) as f64;
        let mean = |x: u64| x as f64 / r.scored.max(1) as f64;
        println!(
            "{name:<6} {:>7} | {:>6.2} {:>6.2} {:>6.2} {:>6.2} | {:>6.2} {:>6.2} | {:>6.3} {:>6.3} {:>6.3} {:>6.3} | {:>6.2} {:>6.2} {:>8.1}",
            r.scored,
            pct(r.hit[0]), pct(r.hit[1]), pct(r.hit[2]), pct(r.hit[3]),
            pct(r.hit[4]), pct(r.hit[5]),
            mean(r.run[0]), mean(r.run[1]), mean(r.run[2]), mean(r.run[3]),
            pct(r.split), mean(r.cands), mean(r.occurrences)
        );
    }
    println!();
    println!("H-10 to H-12  phrase relation (part 8), per boundary: ans = answered %, whl = whole phrase %, acc = accepted tokens per boundary, wrg = answered with nothing accepted %");
    println!(
        "{:<6} {:>6} {:>5} | {:>5} {:>5} {:>5} {:>5} | {:>5} {:>5} {:>5} {:>5} | {:>5} {:>5} {:>5} {:>5} | {:>5} {:>5} {:>5} {:>5} | {:>5} | {:>6} {:>6}",
        "corpus", "bounds", "len", "T ans", "whl", "acc", "wrg", "F ans", "whl", "acc", "wrg", "W ans", "whl", "acc", "wrg", "TWans", "whl", "acc", "wrg", "CEIL", "W>T", "W>T pr"
    );
    for (name, r) in &part8 {
        let b = r.boundaries.max(1) as f64;
        let pct = |x: u64| 100.0 * x as f64 / b;
        print!(
            "{name:<6} {:>6} {:>5.2} |",
            r.boundaries,
            r.tokens as f64 / r.phrases.max(1) as f64
        );
        for a in &r.arm {
            print!(
                " {:>5.1} {:>5.1} {:>5.2} {:>5.1} |",
                pct(a.answered),
                pct(a.whole),
                a.accepted as f64 / b,
                pct(a.wrong)
            );
        }
        println!(
            " {:>5.1} | {:>6.2} {:>6.1}",
            pct(r.ceil),
            pct(r.w_beyond.1),
            100.0 * r.w_beyond.1 as f64 / r.w_beyond.0.max(1) as f64
        );
    }
    println!();
    println!("H-13  arm F by address depth (preceding phrases that agree): share of boundaries %, whole % of answers at that depth, accepted tokens per answer");
    println!(
        "{:<6} | {:>20} | {:>20} | {:>20} | {:>20} | {:>20}",
        "corpus", "depth 1", "depth 2", "depth 3", "depth 4-7", "depth 8+"
    );
    for (name, r) in &part8 {
        print!("{name:<6}");
        for a in &r.depth {
            let n = a.answered.max(1) as f64;
            print!(
                " | {:>6.1} {:>6.1} {:>6.2}",
                100.0 * a.answered as f64 / r.boundaries.max(1) as f64,
                100.0 * a.whole as f64 / n,
                a.accepted as f64 / n
            );
        }
        let deep: (u64, u64) = r.depth[2..]
            .iter()
            .fold((0, 0), |x, a| (x.0 + a.answered, x.1 + a.whole));
        println!(
            " | 3+: {:>5.1}",
            100.0 * deep.1 as f64 / deep.0.max(1) as f64
        );
    }
    println!();
    println!("H-14 to H-16  class address (part 9): boundaries with depth 3+ (%), FX exact and FC class: answered %, whole % of boundaries, accepted per boundary; then the same at depth 3+ with whole % of answers; classes");
    println!(
        "{:<6} | {:>6} {:>6} | {:>5} {:>5} {:>5} | {:>5} {:>5} {:>5} | {:>5} {:>5} {:>5} | {:>5} {:>5} {:>5} | {:>6} {:>7} {:>6}",
        "corpus", "deep X", "deep C", "FXans", "whl", "acc", "FCans", "whl", "acc", "FX3+", "whl", "ofans", "FC3+", "whl", "ofans", "merged", "phrases", "top %"
    );
    for (name, r) in &part9 {
        let b = r.boundaries.max(1) as f64;
        let pct = |x: u64| 100.0 * x as f64 / b;
        print!(
            "{name:<6} | {:>6.2} {:>6.2} |",
            pct(r.deep[0]),
            pct(r.deep[1])
        );
        for a in &r.f[..2] {
            print!(
                " {:>5.1} {:>5.2} {:>5.2} |",
                pct(a.answered),
                pct(a.whole),
                a.accepted as f64 / b
            );
        }
        for a in &r.f[2..] {
            print!(
                " {:>5.2} {:>5.2} {:>5.1} |",
                pct(a.answered),
                pct(a.whole),
                100.0 * a.whole as f64 / a.answered.max(1) as f64
            );
        }
        println!(
            " {:>6} {:>7} {:>6.2}",
            r.classes.0, r.classes.1, r.classes.2
        );
    }
    println!();
    println!("H-17, H-18  the token rule T behind a gate (part 9): answered % of boundaries / accepted tokens per boundary / wrong % of answers; X = FC at class depth 3+, else T");
    println!(
        "{:<6} | {:>17} | {:>17} | {:>17} | {:>17} | {:>17} | {:>17} | {:>17} | {:>17} | {:>17} | {:>17} | {:>17}",
        "corpus", "T", "exact 1", "exact 2", "exact 3", "class 1", "class 2", "class 3", "len 6", "len 12", "len 24", "X"
    );
    for (name, r) in &part9 {
        let b = r.boundaries.max(1) as f64;
        print!("{name:<6}");
        for a in r.gate.iter().chain([&r.x]) {
            print!(
                " | {:>5.1} {:>5.2} {:>5.1}",
                100.0 * a.answered as f64 / b,
                a.accepted as f64 / b,
                100.0 * a.wrong as f64 / a.answered.max(1) as f64
            );
        }
        println!();
    }
    println!();
    println!("10.1 diagnostic (oracle, not a rule): open = next phrase seen before and T does not give it whole, % of boundaries; per class and flag: % of open boundaries / recoverable tokens per boundary");
    println!(
        "{:<6} | {:>5} | {:>11} | {:>11} | {:>11} | {:>11} | {:>11} | {:>11} | {:>11}",
        "corpus", "open", "R0 follow", "R1 shape", "R2 skip", "R3 near", "R4 none", "F8", "N32"
    );
    for (name, r) in &part10 {
        let b = r.boundaries.max(1) as f64;
        print!("{name:<6} | {:>5.1}", 100.0 * r.open as f64 / b);
        for c in r.class.iter().chain(&r.flag) {
            print!(
                " | {:>5.1} {:>5.2}",
                100.0 * c.0 as f64 / r.open.max(1) as f64,
                c.1 as f64 / b
            );
        }
        println!();
    }
    println!();
    println!("H-19 to H-21  shape address where T is silent (part 10.3): added answers % of boundaries / added accepted tokens per boundary / added as % of T's accepted / nothing accepted % of added answers");
    println!(
        "{:<6} | {:>5} | {:>23} | {:>23} | {:>23} | {:>23} | {:>23}",
        "corpus", "T acc", "SH2", "SH3", "SH4", "SH6", "SHM"
    );
    for (name, r) in &part10 {
        let b = r.boundaries.max(1) as f64;
        print!("{name:<6} | {:>5.2}", r.t_accepted as f64 / b);
        for a in &r.sh {
            print!(
                " | {:>5.1} {:>5.3} {:>5.1} {:>5.1}",
                100.0 * a.answered as f64 / b,
                a.accepted as f64 / b,
                100.0 * a.accepted as f64 / r.t_accepted.max(1) as f64,
                100.0 * a.wrong as f64 / a.answered.max(1) as f64
            );
        }
        println!();
    }
    println!();
    println!("10.5 exploratory, not a line: SHM by exact agreements among the 4 aligned places: answers % of boundaries / accepted tokens per answer / nothing accepted % of answers");
    println!(
        "{:<6} | {:>17} | {:>17} | {:>17} | {:>17}",
        "corpus", "1 anchor", "2 anchors", "3 anchors", "4 anchors"
    );
    for (name, r) in &part10 {
        let b = r.boundaries.max(1) as f64;
        print!("{name:<6}");
        for a in &r.anchors {
            print!(
                " | {:>5.2} {:>5.2} {:>5.1}",
                100.0 * a.answered as f64 / b,
                a.accepted as f64 / a.answered.max(1) as f64,
                100.0 * a.wrong as f64 / a.answered.max(1) as f64
            );
        }
        println!();
    }
    ExitCode::SUCCESS
}
