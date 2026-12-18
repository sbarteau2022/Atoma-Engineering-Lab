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
    ExitCode::SUCCESS
}
