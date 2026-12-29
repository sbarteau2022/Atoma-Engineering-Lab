//! Packet PATH-1: lookup across sessions by path word.
//!
//! Provenance: written in this repository (packet PATH-1, ONE_MIND.md
//! §8.4.84, after the owner's question of 2026-12-29: can an exact word that
//! says where a thing is serve an agent's lookup on the code graph). The word
//! of a file is its path cut at `/`; nearness is distance in the tree of
//! paths. The idea of an exact discrete part beside a small local one is the
//! tiling address of Yu and De Sa (2019); a hierarchical label that gives
//! ancestry by prefix is ORDPATH (O'Neil et al. 2004). The lookups, positives,
//! budget, tie rule and the arms `W`, `MRU`, `BM25`, `POP` are PR-MEM-2B's
//! (`crate::mem2x`), the budget choice and the words of a gap PR-MEM-2D's.
//!
//! It is a labelled reading on corpora already read: it takes no ledger row.

use crate::corpus::{bad, Split};
use crate::mem2::{load_split, BOOT_SEED, RESAMPLES};
use crate::mem2c::{BUDGET_IDS, MAX_LEFT_OUT_QUARTERS};
use crate::mem2d::{verdict2, BUDGET_WORK};
use crate::mem2x::{events, keep, rank, scored, sort_by_score, Arm, Lookup};
use crate::opt;
use crate::stats::boot_mean;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// The arms computed here, in the order of every session line.
pub const ARMS: [&str; 6] = ["PW", "PWS", "W", "MRU", "BM25", "POP"];
/// The arms of the recorded run that prove both runs scored the same lookups.
pub const PROOF: [&str; 4] = ["W", "MRU", "BM25", "POP"];
/// The arms taken from the recorded run.
pub const TAKEN: [&str; 2] = ["TH", "SP"];
/// What the control's deal is keyed by.
pub const DEAL: &str = "om-path-word 1\n";

/// The word of a file: its path cut at `/`.
pub fn word(path: &str) -> Vec<&str> {
    path.split('/').collect()
}

/// Distance of two words in the tree of paths: the sum of their lengths less
/// twice the length of their common prefix.
pub fn tree_distance(a: &[&str], b: &[&str]) -> usize {
    let common = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    a.len() + b.len() - 2 * common
}

/// The control's deal: each candidate and the path whose word it holds. The
/// candidates in byte order give up their words, which go to the candidates
/// in the order of SHA-256 of [`DEAL`] and the path.
pub(crate) fn dealt<'a>(l: &Lookup<'a>) -> BTreeMap<&'a str, &'a str> {
    let from: Vec<&str> = l.cands.keys().copied().collect();
    let mut to: Vec<(Vec<u8>, &str)> = from
        .iter()
        .map(|f| {
            let mut h = Sha256::new();
            h.update(DEAL.as_bytes());
            h.update(f.as_bytes());
            (h.finalize().to_vec(), *f)
        })
        .collect();
    to.sort();
    to.into_iter().map(|t| t.1).zip(from).collect()
}

/// Each candidate holding its own word.
pub(crate) fn own<'a>(l: &Lookup<'a>) -> BTreeMap<&'a str, &'a str> {
    l.cands.keys().map(|f| (*f, *f)).collect()
}

/// The candidates nearest first by the word each holds, and how many pairs of
/// words were compared. With nothing touched every score is 0.
pub(crate) fn by_word<'a>(
    touched: &BTreeSet<&str>,
    l: &Lookup<'a>,
    holds: &BTreeMap<&'a str, &'a str>,
) -> (Vec<&'a str>, usize) {
    let q: Vec<Vec<&str>> = touched.iter().map(|f| word(f)).collect();
    let mut c: Vec<&str> = l.cands.keys().copied().collect();
    let mut score: BTreeMap<&str, f64> = BTreeMap::new();
    for f in &c {
        let w = word(holds[f]);
        if let Some(d) = q.iter().map(|t| tree_distance(&w, t)).min() {
            score.insert(*f, -(d as f64));
        }
    }
    sort_by_score(&mut c, &score, l);
    (c, l.cands.len() * q.len())
}

/// One recorded session: its positives and each arm's kept positives.
pub type Recorded = BTreeMap<String, (usize, BTreeMap<String, usize>)>;

/// The `session NAME held lookups N ARM=h/p (..bp) ...` lines of a recorded
/// `lookup.txt` that hold at least one lookup.
pub fn recorded(text: &str) -> Result<Recorded, OmError> {
    let mut out = Recorded::new();
    for l in text.lines() {
        let w: Vec<&str> = l.split(' ').collect();
        if w.len() < 6 || w[0] != "session" || w[2] != "held" || w[3] != "lookups" {
            continue;
        }
        let mut arms = BTreeMap::new();
        let mut pos = None;
        for t in &w[5..] {
            let Some((arm, frac)) = t.split_once('=') else {
                continue;
            };
            let parsed = frac
                .split_once('/')
                .and_then(|(h, p)| Some((h.parse::<usize>().ok()?, p.parse::<usize>().ok()?)));
            let Some((h, p)) = parsed else {
                return Err(bad(format!("recorded line of {}: {t}", w[1])));
            };
            if pos.is_some_and(|x| x != p) {
                return Err(bad(format!("recorded line of {}: two totals", w[1])));
            }
            pos = Some(p);
            arms.insert(arm.to_string(), h);
        }
        if let Some(p) = pos {
            out.insert(w[1].to_string(), (p, arms));
        }
    }
    Ok(out)
}

/// The proof that the recorded run scored the same lookups as this one: for
/// session `name`, the recorded positives are `pn` and each arm of [`PROOF`]
/// kept as many as `hits` (in the order of [`ARMS`]) says it kept here.
pub(crate) fn same_lookups(
    name: &str,
    recorded_pn: usize,
    recorded: &BTreeMap<String, usize>,
    pn: usize,
    hits: &[usize],
) -> Result<(), OmError> {
    for (arm, h) in ARMS.iter().zip(hits) {
        if PROOF.contains(arm) && (recorded_pn != pn || recorded.get(*arm) != Some(h)) {
            return Err(bad(format!(
                "--recorded is of other lookups: {name} {arm} is {h}/{pn} here"
            )));
        }
    }
    Ok(())
}

/// The recorded mean nodes and edge ends the walk read per lookup, by session
/// (`cost session NAME ... W n W_edge_ends m`).
pub fn recorded_walk(text: &str) -> BTreeMap<String, (f64, f64)> {
    let mut out = BTreeMap::new();
    for l in text.lines() {
        let w: Vec<&str> = l.split(' ').collect();
        if w.len() < 3 || w[0] != "cost" || w[1] != "session" {
            continue;
        }
        let after = |key: &str| {
            w.iter()
                .position(|t| *t == key)
                .and_then(|i| w.get(i + 1)?.parse::<f64>().ok())
        };
        if let (Some(n), Some(e)) = (after("W"), after("W_edge_ends")) {
            out.insert(w[2].to_string(), (n, e));
        }
    }
    out
}

/// The reading `path_word_lookup` from the words of its four gaps.
pub fn lookup_reading(v: &BTreeMap<(&str, &str), &str>) -> String {
    const GAPS: [(&str, &str); 4] = [("PW", "MRU"), ("PW", "POP"), ("PW", "BM25"), ("PW", "PWS")];
    if let Some((a, b)) = GAPS.iter().find(|g| v[*g] == "AT_OR_BELOW_0") {
        return format!("path_word_lookup NEGATIVE by {a}-{b}");
    }
    if GAPS.iter().all(|g| v[g] == "ABOVE_0") {
        "path_word_lookup HELPS".into()
    } else {
        "path_word_lookup UNDETERMINED".into()
    }
}

/// The reading `path_word_against_walk` from the word of `PW-W`.
pub fn walk_reading(word: &str) -> &'static str {
    match word {
        "ABOVE_0" => "path_word_against_walk AHEAD",
        "AT_OR_BELOW_0" => "path_word_against_walk BEHIND",
        _ => "path_word_against_walk LEVEL",
    }
}

/// `om-reuse mem2p LOAD [--excluded FILE] [--recorded FILE]`.
pub fn cmd_mem2p(args: &[String]) -> Result<(), OmError> {
    let read = |f: &str| {
        std::fs::read_to_string(f).map_err(|e| OmError::Refused(format!("om-reuse: {f} ({e})")))
    };
    let excluded: BTreeSet<String> = match opt(args, "--excluded") {
        Some(f) => read(f)?
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect(),
        None => BTreeSet::new(),
    };
    let rec_text = opt(args, "--recorded").map(read).transpose()?;
    let rec = rec_text.as_deref().map(recorded).transpose()?;
    let rec_walk = rec_text.as_deref().map(recorded_walk).unwrap_or_default();
    let (sessions, code, skipped) = load_split(args, &excluded, opt(args, "--excluded").is_some())?;
    let evs = events(&sessions);
    let (all, _, mut out) = scored(&sessions, &evs)?;
    for (name, why) in &skipped {
        let _ = writeln!(out, "left_out {name} {why}");
    }
    let named = sessions.len() + skipped.len();
    let _ = writeln!(out, "left_out_total {} of {named}", skipped.len());
    if skipped.len() * 4 > named * MAX_LEFT_OUT_QUARTERS {
        print!("{out}");
        return Err(bad(
            "over one quarter of the split's sessions are left out: the corpus is void".into(),
        ));
    }
    let budget = if opt(args, "--shell-root").is_some() {
        BUDGET_WORK
    } else {
        BUDGET_IDS
    };
    let _ = writeln!(out, "budget_used {budget}");
    let held_lookups: Vec<&Lookup<'_>> = all
        .iter()
        .filter(|l| sessions[l.0].split == Split::Held)
        .map(|l| &l.2)
        .collect();
    let fit_all = held_lookups.iter().filter(|l| l.total <= budget).count();
    let slack = fit_all * 2 > held_lookups.len();
    let _ = writeln!(
        out,
        "budget_holds_every_candidate {fit_all} of {} held lookups",
        held_lookups.len()
    );
    let held_pos: usize = held_lookups.iter().map(|l| l.pos.len()).sum();
    let held_over: usize = held_lookups
        .iter()
        .map(|l| l.pos.iter().filter(|f| l.cands[*f].cost > budget).count())
        .sum();
    let oversize = held_over * 2 > held_pos;
    let _ = writeln!(
        out,
        "held_positives {held_pos} cost_over_budget {held_over}"
    );
    let mut held: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let (mut pairs_held, mut lookups_held) = (0usize, 0usize);
    let (mut walk_nodes, mut walk_ends, mut walk_n) = (0.0, 0.0, 0usize);
    for (k, s) in sessions.iter().enumerate() {
        let ls: Vec<&(usize, usize, Lookup<'_>)> = all.iter().filter(|l| l.0 == k).collect();
        if ls.is_empty() {
            let _ = writeln!(out, "session {} {} lookups 0", s.name, s.split.name());
            continue;
        }
        let pn: usize = ls.iter().map(|l| l.2.pos.len()).sum();
        let mut hits = [0usize; ARMS.len()];
        let mut pairs = 0usize;
        for (_, i, l) in &ls {
            let touched: BTreeSet<&str> = evs
                .iter()
                .filter(|e| e.sess == k && e.req <= *i)
                .map(|e| e.file)
                .collect();
            let (pw, n) = by_word(&touched, l, &own(l));
            pairs += n;
            let (pws, _) = by_word(&touched, l, &dealt(l));
            let mut orders = vec![pw, pws];
            for arm in [Arm::Walk, Arm::Mru, Arm::Bm25, Arm::Pop] {
                orders.push(rank(arm, l, &evs, &sessions, &code, k, *i));
            }
            for (h, o) in hits.iter_mut().zip(&orders) {
                *h += keep(o, l, budget).intersection(&l.pos).count();
            }
        }
        let mut line = format!("session {} {} lookups {}", s.name, s.split.name(), ls.len());
        let rate = |h: usize| h as f64 * 10_000.0 / pn as f64;
        for (name, h) in ARMS.iter().zip(hits) {
            let _ = write!(line, " {name}={h}/{pn} ({:.0}bp)", rate(h));
            if s.split == Split::Held {
                held.entry(name).or_default().push(rate(h));
            }
        }
        if let Some(rec) = &rec {
            let Some((rp, arms)) = rec.get(&s.name) else {
                return Err(bad(format!("--recorded has no line of {}", s.name)));
            };
            same_lookups(&s.name, *rp, arms, pn, &hits)?;
            for name in TAKEN {
                let Some(h) = arms.get(name) else {
                    return Err(bad(format!("--recorded has no {name} of {}", s.name)));
                };
                let _ = write!(line, " {name}={h}/{pn} ({:.0}bp)", rate(*h));
                if s.split == Split::Held {
                    held.entry(name).or_default().push(rate(*h));
                }
            }
        }
        let _ = writeln!(out, "{line}");
        let _ = writeln!(
            out,
            "cost session {} PW_word_pairs {:.1}",
            s.name,
            pairs as f64 / ls.len() as f64
        );
        if s.split == Split::Held {
            pairs_held += pairs;
            lookups_held += ls.len();
            if let Some((n, e)) = rec_walk.get(&s.name) {
                walk_nodes += n;
                walk_ends += e;
                walk_n += 1;
            }
        }
    }
    if lookups_held == 0 {
        return Err(bad("no held session has a scored lookup".into()));
    }
    let mut gaps_of: Vec<(&str, &str)> = vec![
        ("PW", "MRU"),
        ("PW", "POP"),
        ("PW", "BM25"),
        ("PW", "PWS"),
        ("PW", "W"),
    ];
    if rec.is_some() {
        gaps_of.extend([("PW", "TH"), ("PW", "SP")]);
    }
    let mut v: BTreeMap<(&str, &str), &str> = BTreeMap::new();
    for (a, b) in gaps_of {
        let gaps: Vec<f64> = held[a].iter().zip(&held[b]).map(|(x, y)| x - y).collect();
        let (mean, lo, hi) = boot_mean(&gaps, RESAMPLES, BOOT_SEED);
        let word = verdict2(&gaps, lo, hi);
        v.insert((a, b), word);
        let (up, down) = (
            gaps.iter().filter(|g| **g > 0.0).count(),
            gaps.iter().filter(|g| **g < 0.0).count(),
        );
        let _ = writeln!(
            out,
            "gap {a}-{b} held n={} mean {mean:.1}bp ci95 [{lo:.1}, {hi:.1}] {word} above {up} below {down}",
            gaps.len()
        );
    }
    for name in ARMS
        .iter()
        .chain(if rec.is_some() { &TAKEN[..] } else { &[] })
    {
        let r = &held[name];
        let _ = writeln!(
            out,
            "mean_recall {name} {:.0}bp over {} held sessions",
            r.iter().sum::<f64>() / r.len() as f64,
            r.len()
        );
    }
    let _ = writeln!(
        out,
        "cost held PW_word_pairs {:.1} per lookup, graph nodes 0, edge ends 0 (by construction)",
        pairs_held as f64 / lookups_held as f64
    );
    if walk_n > 0 {
        let _ = writeln!(
            out,
            "cost held recorded W nodes {:.1} edge_ends {:.1} per lookup (mean of {walk_n} session means)",
            walk_nodes / walk_n as f64,
            walk_ends / walk_n as f64
        );
    }
    if oversize {
        let _ = writeln!(
            out,
            "path_word_lookup UNDETERMINED (the positives do not fit)"
        );
        let _ = writeln!(
            out,
            "path_word_against_walk UNDETERMINED (the positives do not fit)"
        );
    } else if slack {
        let _ = writeln!(
            out,
            "path_word_lookup UNDETERMINED (the budget does not bind)"
        );
        let _ = writeln!(
            out,
            "path_word_against_walk UNDETERMINED (the budget does not bind)"
        );
    } else {
        let _ = writeln!(out, "{}", lookup_reading(&v));
        let _ = writeln!(out, "{}", walk_reading(v[&("PW", "W")]));
    }
    print!("{out}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem2x::Cand;

    /// A lookup of the paths given, each read at the request named.
    fn look<'a>(c: &[(&'a str, usize)]) -> Lookup<'a> {
        Lookup {
            cands: c
                .iter()
                .map(|(f, at)| {
                    (
                        *f,
                        Cand {
                            at: (0, *at),
                            cost: 1,
                            text: "",
                        },
                    )
                })
                .collect(),
            pos: BTreeSet::new(),
            total: c.len() as u64,
        }
    }

    #[test]
    fn the_word_of_a_file_is_its_path_cut_at_the_slashes() {
        assert_eq!(
            word("crates/om-ir/src/lib.rs"),
            ["crates", "om-ir", "src", "lib.rs"]
        );
        assert_eq!(word("Cargo.toml"), ["Cargo.toml"]);
    }

    #[test]
    fn tree_distance_is_the_steps_up_to_the_common_folder_and_down() {
        let d = |a: &str, b: &str| tree_distance(&word(a), &word(b));
        assert_eq!(d("a/b/c.rs", "a/b/c.rs"), 0);
        assert_eq!(d("a/b/c.rs", "a/b/d.rs"), 2);
        assert_eq!(d("a/b/c.rs", "a/x/d.rs"), 4);
        assert_eq!(d("a/b/c.rs", "z.rs"), 4);
        // A name that only starts alike is another folder.
        assert_eq!(d("om-ir/a.rs", "om-ir2/a.rs"), 4);
        assert_eq!(d("a/b/c.rs", "a/x/d.rs"), d("a/x/d.rs", "a/b/c.rs"));
    }

    #[test]
    fn the_word_arm_puts_the_nearest_folder_first_and_ties_to_the_later_read() {
        let l = look(&[
            ("k/a/one.rs", 1),
            ("k/a/two.rs", 2),
            ("k/b/far.rs", 3),
            ("top.rs", 4),
        ]);
        let touched: BTreeSet<&str> = ["k/a/mine.rs"].into();
        let (order, pairs) = by_word(&touched, &l, &own(&l));
        // Both files of k/a are 2 away: the later read first. Then k/b (4), then top.rs (4)
        // which ties with k/b/far.rs and was read later.
        assert_eq!(order, ["k/a/two.rs", "k/a/one.rs", "top.rs", "k/b/far.rs"]);
        assert_eq!(pairs, 4);
        // The nearest touched file counts, not the first.
        let touched: BTreeSet<&str> = ["k/a/mine.rs", "k/b/near.rs"].into();
        let (order, pairs) = by_word(&touched, &l, &own(&l));
        assert_eq!(order, ["k/b/far.rs", "k/a/two.rs", "k/a/one.rs", "top.rs"]);
        assert_eq!(pairs, 8);
    }

    #[test]
    fn with_nothing_touched_the_word_arm_is_the_latest_read_first() {
        let l = look(&[("k/a.rs", 1), ("k/b.rs", 3), ("z.rs", 2)]);
        let (order, pairs) = by_word(&BTreeSet::new(), &l, &own(&l));
        assert_eq!(order, ["k/b.rs", "z.rs", "k/a.rs"]);
        assert_eq!(pairs, 0);
    }

    #[test]
    fn the_deal_keeps_the_words_and_moves_who_holds_them() {
        let l = look(&[
            ("k/a/one.rs", 1),
            ("k/a/two.rs", 2),
            ("k/b/far.rs", 3),
            ("top.rs", 4),
        ]);
        let d = dealt(&l);
        let (who, what): (BTreeSet<&str>, BTreeSet<&str>) = d.iter().map(|(a, b)| (*a, *b)).unzip();
        assert_eq!(who, l.cands.keys().copied().collect());
        assert_eq!(what, who);
        assert_ne!(d, own(&l), "this deal leaves every word where it was");
        assert_eq!(d, dealt(&l));
        // A candidate holding another's word is ranked by that word.
        let far = *d.iter().find(|(_, w)| **w == "k/a/one.rs").unwrap().0;
        let two = *d.iter().find(|(_, w)| **w == "k/a/two.rs").unwrap().0;
        let (order, _) = by_word(&["k/a/mine.rs"].into(), &l, &d);
        let first_two: BTreeSet<&str> = order[..2].iter().copied().collect();
        assert_eq!(first_two, [far, two].into());
    }

    #[test]
    fn recorded_lines_give_each_arms_count_and_the_sessions_positives() {
        let text = "budget 1 x\nsession s001 held lookups 0\n\
            session s010 held lookups 12 TH=5/27 (1852bp) SP=25/27 (9259bp) W=25/27 (9259bp)\n\
            cost session s010 GH_same_as_SB 12 of 12 known_nodes 70.8 GH 13.0 SP 15.6 W 15.6 W_edge_ends 3248.1\n\
            session s099 dev lookups 2 TH=1/2 (5000bp)\n";
        let r = recorded(text).unwrap();
        assert_eq!(r.len(), 1);
        let (pos, arms) = &r["s010"];
        assert_eq!(*pos, 27);
        assert_eq!((arms["TH"], arms["SP"], arms["W"]), (5, 25, 25));
        assert_eq!(recorded_walk(text)["s010"], (15.6, 3248.1));
        assert!(recorded("session s1 held lookups 1 TH=x/2 (0bp)").is_err());
        assert!(recorded("session s1 held lookups 1 TH=1/2 (0bp) W=1/3 (0bp)").is_err());
    }

    /// Night review 2026-12-29 (PR 330): the proof that `--recorded` holds the
    /// same lookups had no test; each arm of PROOF and the total are checked,
    /// and the arms computed here alone (PW, PWS) are not.
    #[test]
    fn the_recorded_run_is_refused_unless_every_proof_arm_and_total_match() {
        let hits = [5, 1, 4, 2, 3, 0]; // PW, PWS, W, MRU, BM25, POP
        let rec: BTreeMap<String, usize> = [("W", 4), ("MRU", 2), ("BM25", 3), ("POP", 0)]
            .into_iter()
            .map(|(a, h)| (a.to_string(), h))
            .collect();
        assert!(same_lookups("s1", 7, &rec, 7, &hits).is_ok());
        // PW and PWS are not in the recorded run and are not compared.
        let mut other = hits;
        other[0] = 6;
        other[1] = 0;
        assert!(same_lookups("s1", 7, &rec, 7, &other).is_ok());
        let e = same_lookups("s1", 8, &rec, 7, &hits)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("--recorded is of other lookups: s1 W is 4/7"),
            "{e}"
        );
        for (i, arm) in [(2, "W"), (3, "MRU"), (4, "BM25"), (5, "POP")] {
            let mut h = hits;
            h[i] += 1;
            let e = same_lookups("s1", 7, &rec, 7, &h).unwrap_err().to_string();
            assert!(e.contains(&format!("s1 {arm} is {}/7", h[i])), "{e}");
            let mut r = rec.clone();
            r.remove(arm);
            assert!(same_lookups("s1", 7, &r, 7, &hits).is_err(), "{arm}");
        }
    }

    #[test]
    fn the_lookup_reading_needs_every_gap_above_and_names_one_below() {
        let all = |w: &'static str| -> BTreeMap<(&str, &str), &str> {
            [("PW", "MRU"), ("PW", "POP"), ("PW", "BM25"), ("PW", "PWS")]
                .into_iter()
                .map(|g| (g, w))
                .collect()
        };
        assert_eq!(lookup_reading(&all("ABOVE_0")), "path_word_lookup HELPS");
        let mut v = all("ABOVE_0");
        v.insert(("PW", "BM25"), "CONTAINS_0");
        assert_eq!(lookup_reading(&v), "path_word_lookup UNDETERMINED");
        v.insert(("PW", "PWS"), "AT_OR_BELOW_0");
        assert_eq!(lookup_reading(&v), "path_word_lookup NEGATIVE by PW-PWS");
        assert_eq!(walk_reading("ABOVE_0"), "path_word_against_walk AHEAD");
        assert_eq!(
            walk_reading("AT_OR_BELOW_0"),
            "path_word_against_walk BEHIND"
        );
        assert_eq!(walk_reading("CONTAINS_0"), "path_word_against_walk LEVEL");
    }
}
