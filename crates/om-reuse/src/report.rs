//! What the lookup commands (the PR-MEM-2 family and packets HELIX-0 and
//! PATH-1) do the same way: the budget rule, BM25, the sessions left out,
//! one fit for each session, the gap lines and the graph files.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND
//! 3.3.2, finding REU-5); each function was taken out of the commands that
//! held a copy of it.

use crate::corpus::{bad, read_text, Split};
use crate::mem2::{power_line, BOOT_SEED, PRESSURE_CENTRE, RESAMPLES};
use crate::mem2c::MAX_LEFT_OUT_QUARTERS;
use crate::mem2x::Lookup;
use crate::opt;
use crate::reads::Session;
use crate::stats::{boot_mean, boot_median, gap_verdict};
use om_ir::OmError;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

/// The budget for a median of `m` candidate ids: the multiple of 1,024 that
/// brings `m / budget` nearest the pressure centre, the lower one on a tie.
pub(crate) fn budget_for(m: f64) -> u64 {
    let x = m / PRESSURE_CENTRE / 1024.0;
    let lo = (x.floor() as u64).max(1) * 1024;
    let hi = (x.ceil() as u64).max(1) * 1024;
    let d = |b: u64| (m / b as f64 - PRESSURE_CENTRE).abs();
    if d(lo) <= d(hi) {
        lo
    } else {
        hi
    }
}

pub(crate) const K1: f64 = 1.2;
pub(crate) const B: f64 = 0.75;

/// The BM25 score of every document against the query's terms.
pub(crate) fn bm25<K: Ord + Copy>(
    docs: &BTreeMap<K, Vec<String>>,
    query: &BTreeSet<String>,
) -> BTreeMap<K, f64> {
    let n = docs.len() as f64;
    let avgdl = docs.values().map(|d| d.len() as f64).sum::<f64>() / n.max(1.0);
    let mut df: BTreeMap<&str, f64> = BTreeMap::new();
    for d in docs.values() {
        let set: BTreeSet<&str> = d.iter().map(String::as_str).collect();
        for t in set {
            *df.entry(t).or_default() += 1.0;
        }
    }
    let mut out = BTreeMap::new();
    for (&key, d) in docs {
        let mut tf: BTreeMap<&str, f64> = BTreeMap::new();
        for t in d {
            *tf.entry(t.as_str()).or_default() += 1.0;
        }
        let dl = d.len() as f64;
        let mut score = 0.0;
        // In the order of the terms, so the sum is the same in every run.
        for (t, &tft) in &tf {
            if !query.contains(*t) {
                continue;
            }
            let nt = df[t];
            let idf = (1.0 + (n - nt + 0.5) / (nt + 0.5)).ln();
            score += idf * tft * (K1 + 1.0) / (tft + K1 * (1.0 - B + B * dl / avgdl.max(1e-12)));
        }
        out.insert(key, score);
    }
    out
}

/// The names `--excluded FILE` lists, and whether it was given: with it, a
/// session the loader refuses is left out too.
pub(crate) fn excluded(args: &[String]) -> Result<(BTreeSet<String>, bool), OmError> {
    let Some(f) = opt(args, "--excluded") else {
        return Ok((BTreeSet::new(), false));
    };
    let text = read_text(f)?;
    let names = text.lines().filter(|l| !l.is_empty()).map(str::to_string);
    Ok((names.collect(), true))
}

/// The sessions left out, one line each and their count; over one quarter of
/// the split's sessions, what was written is printed and the run is void.
pub(crate) fn left_out(
    out: &mut String,
    kept: usize,
    skipped: &[(String, String)],
) -> Result<(), OmError> {
    for (name, why) in skipped {
        let _ = writeln!(out, "left_out {name} {why}");
    }
    let named = kept + skipped.len();
    let _ = writeln!(out, "left_out_total {} of {named}", skipped.len());
    if skipped.len() * 4 > named * MAX_LEFT_OUT_QUARTERS {
        print!("{out}");
        return Err(bad(
            "over one quarter of the split's sessions are left out: the corpus is void".into(),
        ));
    }
    Ok(())
}

/// A scored lookup `(k, i, lookup)`, as [`crate::mem2x::scored`] gives them.
type ScoredLookup<'a> = (usize, usize, Lookup<'a>);

/// How many candidates cost more than the budget among the positives of `all`,
/// after their count.
fn over<'a, 'b: 'a>(all: impl Iterator<Item = &'a ScoredLookup<'b>>, budget: u64) -> (u64, u64) {
    let (mut pos, mut over) = (0u64, 0u64);
    for (_, _, l) in all {
        pos += l.pos.len() as u64;
        over += l.pos.iter().filter(|f| l.cands[*f].cost > budget).count() as u64;
    }
    (pos, over)
}

/// The line `positives`: every scored lookup.
pub(crate) fn positives(out: &mut String, all: &[ScoredLookup<'_>], budget: u64) {
    let (n, above) = over(all.iter(), budget);
    let _ = writeln!(out, "positives {n} cost_over_budget {above}");
}

/// The line `held_positives` and its two numbers (PR-MEM-2D's guard): a
/// positive no arm can keep scores 0 for every arm.
pub(crate) fn held_positives(
    out: &mut String,
    all: &[ScoredLookup<'_>],
    sessions: &[Session],
    budget: u64,
) -> (u64, u64) {
    let held = all.iter().filter(|l| sessions[l.0].split == Split::Held);
    let (n, above) = over(held, budget);
    let _ = writeln!(out, "held_positives {n} cost_over_budget {above}");
    (n, above)
}

/// Whether most positives cost more than the budget: then nothing is read.
pub(crate) fn most_are_over((positives, over): (u64, u64)) -> bool {
    over * 2 > positives
}

/// The line `budget_holds_every_candidate`; true when the budget holds every
/// candidate at more than half of the held lookups, which then cannot tell two
/// rankings apart.
pub(crate) fn budget_is_slack(
    out: &mut String,
    all: &[ScoredLookup<'_>],
    sessions: &[Session],
    budget: u64,
) -> bool {
    let held = all.iter().filter(|l| sessions[l.0].split == Split::Held);
    let (lookups, fit) = held.fold((0usize, 0usize), |(n, fit), l| {
        (n + 1, fit + usize::from(l.2.total <= budget))
    });
    let _ = writeln!(
        out,
        "budget_holds_every_candidate {fit} of {lookups} held lookups"
    );
    fit * 2 > lookups
}

/// `of(k)` for every `k`, as many at a time as the machine has threads.
pub(crate) fn per_session<T: Send>(
    ks: &[usize],
    of: impl Fn(usize) -> T + Sync,
) -> Result<BTreeMap<usize, T>, OmError> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let of = &of;
    let mut out = BTreeMap::new();
    for chunk in ks.chunks(threads) {
        let done: Vec<(usize, T)> = std::thread::scope(|sc| {
            let hs: Vec<_> = chunk
                .iter()
                .map(|&k| sc.spawn(move || (k, of(k))))
                .collect();
            hs.into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| bad("a session's thread panicked".into()))
                })
                .collect::<Result<_, _>>()
        })?;
        out.extend(done);
    }
    Ok(out)
}

/// The held sessions' values of one arm.
fn of_arm<'a>(held: &'a BTreeMap<&str, Vec<f64>>, arm: &str) -> Result<&'a [f64], OmError> {
    held.get(arm)
        .map(Vec::as_slice)
        .ok_or_else(|| bad("no held session has a scored lookup".into()))
}

fn gaps(held: &BTreeMap<&str, Vec<f64>>, a: &str, b: &str) -> Result<Vec<f64>, OmError> {
    let (a, b) = (of_arm(held, a)?, of_arm(held, b)?);
    Ok(a.iter().zip(b).map(|(x, y)| x - y).collect())
}

/// The lines of `ours` against each of `others` by the median of the held
/// sessions' gaps (PR-MEM-2 stage A and PR-MEM-2B), with the power line where
/// the interval holds 0.
pub(crate) fn median_gaps(
    out: &mut String,
    held: &BTreeMap<&str, Vec<f64>>,
    ours: &str,
    others: &[&str],
) -> Result<(), OmError> {
    for x in others {
        let gaps = gaps(held, ours, x)?;
        let (med, lo, hi) = boot_median(&gaps, RESAMPLES, BOOT_SEED);
        let verdict = gap_verdict(lo, hi);
        let _ = writeln!(
            out,
            "gap {ours}-{x} held n={} median {med:.1}bp ci95 [{lo:.1}, {hi:.1}] {verdict}",
            gaps.len()
        );
        if verdict == "CONTAINS_0" {
            let _ = writeln!(out, "{}", power_line(ours, x, &gaps));
        }
    }
    Ok(())
}

/// The line of `a` against `b` by the mean of the held sessions' gaps
/// (PR-MEM-2C, 2D and PATH-1), without its end, and the word `word` gives.
pub(crate) fn mean_gap(
    out: &mut String,
    held: &BTreeMap<impl std::borrow::Borrow<str> + Ord, Vec<f64>>,
    (a, b): (&str, &str),
    word: fn(&[f64], f64, f64) -> &'static str,
) -> Result<(Vec<f64>, &'static str), OmError> {
    let of = |arm: &str| {
        held.get(arm)
            .ok_or_else(|| bad("no held session has a scored lookup".into()))
    };
    let gaps: Vec<f64> = of(a)?.iter().zip(of(b)?).map(|(x, y)| x - y).collect();
    let (mean, lo, hi) = boot_mean(&gaps, RESAMPLES, BOOT_SEED);
    let word = word(&gaps, lo, hi);
    let (up, down) = (
        gaps.iter().filter(|g| **g > 0.0).count(),
        gaps.iter().filter(|g| **g < 0.0).count(),
    );
    let _ = write!(
        out,
        "gap {a}-{b} held n={} mean {mean:.1}bp ci95 [{lo:.1}, {hi:.1}] {word} above {up} below {down}",
        gaps.len()
    );
    Ok((gaps, word))
}

/// An `om-edges 1` file.
pub(crate) fn edge_bytes(nodes: usize, edges: &BTreeSet<(usize, usize)>) -> Vec<u8> {
    let mut e = format!("om-edges 1\nnodes {nodes}\n");
    for (u, v) in edges {
        let _ = writeln!(e, "{u} {v}");
    }
    e.into_bytes()
}

/// Writes `STEM.edges` and `STEM.nodes` into the folder `out`, once the edge
/// file reads as PR-MEM-3's measurer reads it.
pub(crate) fn write_graph(
    out: &str,
    stem: &str,
    names: &[&str],
    edges: &BTreeSet<(usize, usize)>,
) -> Result<(), OmError> {
    let e = edge_bytes(names.len(), edges);
    om_bench::graph::parse_edge_file(&e).map_err(|x| bad(format!("{stem} edge file: {x}")))?;
    let dir = Path::new(out);
    std::fs::create_dir_all(dir).map_err(|x| OmError::Refused(format!("om-reuse: {out} ({x})")))?;
    let mut nodes = names.join("\n");
    nodes.push('\n');
    for (end, bytes) in [("edges", &e[..]), ("nodes", nodes.as_bytes())] {
        let name = format!("{stem}.{end}");
        std::fs::write(dir.join(&name), bytes)
            .map_err(|x| OmError::Refused(format!("om-reuse: {name} ({x})")))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem2x::{sort_by_score, Cand};

    #[test]
    fn a_gap_without_a_held_session_is_refused() {
        let held: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        let mut out = String::new();
        assert!(median_gaps(&mut out, &held, "T", &["MRU"]).is_err());
        assert!(
            mean_gap(&mut out, &held, ("T", "MRU"), |_, lo, hi| gap_verdict(
                lo, hi
            ))
            .is_err()
        );
        assert!(out.is_empty());
    }

    #[test]
    fn the_budget_is_the_nearest_multiple_and_the_lower_on_a_tie() {
        // Every multiple of 1,024 up to the median, tried one by one.
        for m in (1024u32..40_000).step_by(37) {
            let m = f64::from(m);
            let d = |b: u64| (m / b as f64 - PRESSURE_CENTRE).abs();
            let mut best = 1024u64;
            for b in (1..=40u64).map(|i| i * 1024).filter(|&b| b as f64 <= m) {
                if d(b) < d(best) {
                    best = b;
                }
            }
            assert_eq!(budget_for(m), best, "median {m}");
        }
    }

    /// Documents of one length, so a term held once scores its idf alone.
    #[test]
    fn bm25_scores_the_query_terms_by_how_rare_they_are() {
        let docs = |d: &[&[&str]]| -> BTreeMap<usize, Vec<String>> {
            let words = |w: &&[&str]| w.iter().map(|t| t.to_string()).collect();
            d.iter().map(words).enumerate().collect()
        };
        let query = |q: &[&str]| q.iter().map(|t| t.to_string()).collect();
        let near = |got: &BTreeMap<usize, f64>, want: &[f64]| {
            assert_eq!(got.len(), want.len());
            for (g, w) in got.values().zip(want) {
                assert!((g - w).abs() < 1e-12, "{got:?}, not {want:?}");
            }
        };
        // Of three documents `a` is in two and `b` in one; `c` is not asked for.
        let three = docs(&[&["a", "b"], &["a", "c"], &["d", "d"]]);
        let (a, b) = (1.6f64.ln(), (8.0f64 / 3.0).ln());
        near(&bm25(&three, &query(&["a", "b", "zz"])), &[a + b, a, 0.0]);
        // Held twice: 2 x 2.2 / (2 + 1.2) of the idf.
        near(&bm25(&three, &query(&["d"])), &[0.0, 0.0, 1.375 * b]);
        // Lengths 1 and 3 about a mean of 2: the longer counts the term less.
        let two = docs(&[&["a"], &["a", "b", "c"]]);
        let idf = 1.2f64.ln();
        near(
            &bm25(&two, &query(&["a"])),
            &[idf * 2.2 / 1.75, idf * 2.2 / 2.65],
        );
    }

    /// A lookup over files `(name, (session, request) of its read, cost)`.
    fn lookup<'a>(files: &[(&'a str, (usize, usize), u64)], pos: &[&'a str]) -> Lookup<'a> {
        let cand =
            |&(f, at, cost): &(&'a str, (usize, usize), u64)| (f, Cand { at, cost, text: "" });
        Lookup {
            cands: files.iter().map(cand).collect(),
            pos: pos.iter().copied().collect(),
            total: files.iter().map(|f| f.2).sum(),
        }
    }

    #[test]
    fn equal_scores_go_to_the_later_read_and_then_to_the_name() {
        let l = lookup(
            &[
                ("d", (0, 1), 1),
                ("c", (1, 0), 1),
                ("b", (1, 0), 1),
                ("a", (0, 0), 1),
            ],
            &[],
        );
        let score = BTreeMap::from([("a", 2.0), ("b", 1.0), ("c", 1.0), ("d", 1.0)]);
        let mut order = vec!["a", "b", "c", "d"];
        order.reverse();
        sort_by_score(&mut order, &score, &l);
        assert_eq!(order, ["a", "b", "c", "d"]);
        // With no score at all, the later read is first.
        sort_by_score(&mut order, &BTreeMap::new(), &l);
        assert_eq!(order, ["b", "c", "d", "a"]);
    }

    #[test]
    fn over_one_quarter_left_out_is_void() {
        for (kept, skipped, ok) in [
            (4, 0, true),
            (3, 1, true),
            (6, 2, true),
            (2, 1, false),
            (5, 2, false),
        ] {
            let names: Vec<(String, String)> = (0..skipped)
                .map(|i| (format!("s{i}"), "why".to_string()))
                .collect();
            let mut out = String::new();
            let got = left_out(&mut out, kept, &names);
            assert_eq!(got.is_ok(), ok, "{kept} kept, {skipped} left out");
            let total = format!("left_out_total {skipped} of {}\n", kept + skipped);
            assert!(out.ends_with(&total), "{out}");
            assert_eq!(out.matches(" why\n").count(), skipped);
        }
    }

    #[test]
    fn a_refused_session_is_passed_over_only_with_excluded() {
        assert_eq!(excluded(&[]).unwrap(), (BTreeSet::new(), false));
        let p = std::env::temp_dir().join(format!("om-reuse-excluded-{}", std::process::id()));
        std::fs::write(&p, "s02\n\ns05\n").unwrap();
        let args = ["--excluded".to_string(), p.display().to_string()];
        let names = BTreeSet::from(["s02".to_string(), "s05".to_string()]);
        assert_eq!(excluded(&args).unwrap(), (names, true));
        std::fs::remove_file(&p).unwrap();
        assert!(excluded(&args).is_err());
    }

    fn session(split: Split) -> Session {
        Session {
            name: split.name().to_string(),
            split,
            files: Vec::new(),
            calls: Vec::new(),
            reqs: Vec::new(),
        }
    }

    /// A cost at the budget fits, a half is not most, and development lookups
    /// count for neither rule.
    #[test]
    fn the_slack_and_held_positive_rules_read_held_lookups_past_one_half() {
        let sessions = [session(Split::Dev), session(Split::Held)];
        let of = |k, costs: &[(&'static str, u64)]| {
            let files: Vec<_> = costs.iter().map(|&(f, c)| (f, (0, 0), c)).collect();
            let pos: Vec<_> = costs.iter().map(|&(f, _)| f).collect();
            (k, 0, lookup(&files, &pos))
        };
        let dev = of(0, &[("a", 99), ("b", 99), ("c", 99)]);
        let fits = of(1, &[("a", 4), ("b", 6)]);
        let not = of(1, &[("c", 11)]);
        let slack = |held: &[&ScoredLookup<'_>]| {
            let all: Vec<_> = held.iter().map(|l| (l.0, l.1, copy(&l.2))).collect();
            let mut out = String::new();
            let slack = budget_is_slack(&mut out, &all, &sessions, 10);
            let over = held_positives(&mut out, &all, &sessions, 10);
            (slack, over, most_are_over(over), out)
        };
        let half = slack(&[&dev, &fits, &not]);
        assert_eq!((half.0, half.1, half.2), (false, (3, 1), false));
        assert_eq!(
            half.3,
            "budget_holds_every_candidate 1 of 2 held lookups\n\
             held_positives 3 cost_over_budget 1\n"
        );
        assert!(slack(&[&fits, &fits, &not]).0);
        let most = slack(&[&not, &not, &of(1, &[("d", 10)])]);
        assert_eq!((most.0, most.1, most.2), (false, (3, 2), true));
        assert!(!most_are_over((4, 2)));
        let mut out = String::new();
        positives(&mut out, &[dev, fits], 10);
        assert_eq!(out, "positives 5 cost_over_budget 3\n");
    }

    fn copy<'a>(l: &Lookup<'a>) -> Lookup<'a> {
        let cand = |(f, c): (&&'a str, &Cand<'a>)| (*f, c.at, c.cost);
        let files: Vec<_> = l.cands.iter().map(cand).collect();
        lookup(&files, &l.pos.iter().copied().collect::<Vec<_>>())
    }

    #[test]
    fn the_gap_lines_come_in_the_order_asked_with_who_is_above() {
        let held: BTreeMap<&str, Vec<f64>> = BTreeMap::from([
            ("T", vec![9.0, 9.0, 9.0]),
            ("MRU", vec![1.0, 1.0, 1.0]),
            ("BM25", vec![10.0, 10.0, 10.0]),
        ]);
        let mut out = String::new();
        median_gaps(&mut out, &held, "T", &["MRU", "BM25"]).unwrap();
        assert_eq!(
            out,
            "gap T-MRU held n=3 median 8.0bp ci95 [8.0, 8.0] ABOVE_0\n\
             gap T-BM25 held n=3 median -1.0bp ci95 [-1.0, -1.0] AT_OR_BELOW_0\n"
        );
        // Gaps -1, -1, 2, 0: one above, two below, the tie neither.
        let held: BTreeMap<&str, Vec<f64>> = BTreeMap::from([
            ("a", vec![1.0, 2.0, 3.0, 4.0]),
            ("b", vec![2.0, 3.0, 1.0, 4.0]),
        ]);
        let mut out = String::new();
        let (gaps, word) = mean_gap(&mut out, &held, ("a", "b"), |_, _, _| "WORD").unwrap();
        assert_eq!((gaps, word), (vec![-1.0, -1.0, 2.0, 0.0], "WORD"));
        assert!(
            out.starts_with("gap a-b held n=4 mean 0.0bp ci95 ["),
            "{out}"
        );
        assert!(out.ends_with("] WORD above 1 below 2"), "{out}");
    }

    #[test]
    fn a_graph_is_written_only_where_the_measurer_reads_it() {
        let dir = std::env::temp_dir().join(format!("om-reuse-graph-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let out = dir.display().to_string();
        for edge in [(0, 2), (1, 1)] {
            let edges = BTreeSet::from([edge]);
            assert!(
                write_graph(&out, "g", &["a", "b"], &edges).is_err(),
                "{edge:?}"
            );
            assert!(!dir.exists());
        }
        write_graph(&out, "g", &["a", "b"], &BTreeSet::from([(0, 1)])).unwrap();
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
        assert_eq!(read("g.edges"), "om-edges 1\nnodes 2\n0 1\n");
        assert_eq!(read("g.nodes"), "a\nb\n");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn most_positives_are_more_than_half() {
        assert!(!most_are_over((10, 5)));
        assert!(most_are_over((10, 6)));
        assert!(most_are_over((3, 2)));
        assert!(!most_are_over((0, 0)));
    }
}
