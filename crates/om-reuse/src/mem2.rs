//! PR-MEM-2 stage A: the relational lookup arms T, MRU and BM25 on the reads
//! of corpus c1, the budget rule, and the K-TRACE graph (packet DAG-4).
//!
//! Provenance: written in this repository (packet DAG-4), from ONE_MIND.md
//! §3.5.3 items 1 and 2 and the PR-MEM-2 block. BM25 is Okapi BM25 as in
//! Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and
//! Beyond" (2009). The `cites` edges are PR-MEM-3's K-CODE extractor
//! (`om_bench::corpus_code`), called, not copied.
//!
//! Every quantity the block names is computed here and nowhere else:
//! lookups, positives, the budget, the arms' rankings, the kept sets, the
//! recall per session and the gaps with their G-STAT intervals.

use crate::corpus::{bad, read_text, Edge, Split};
use crate::opt;
use crate::reads::{load_session_tracked, Session, ShellReads, Track};
use crate::report::{bm25, budget_for, median_gaps, write_graph};
use crate::stats::{boot_median, median, Mix};
use om_ir::OmError;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

/// The commit of this repository the c1 sessions read (PR-MEM-1 corpus c1).
pub const C1_COMMIT: &str = "661ec0e";
/// The pressure the budget aims at: √(1.5 × 4), PR-MEM-1's gate centre.
pub const PRESSURE_CENTRE: f64 = 2.449_489_742_783_178;
/// Walk depth and per-hop decay (§3.5.3 item 2, fixed in the block).
pub const DEPTH: usize = 4;
pub const DECAY: f64 = 0.5;
/// BM25 constants (Robertson and Zaragoza 2009).
/// G-STAT: resamples and seed.
pub const RESAMPLES: usize = 10_000;
pub const BOOT_SEED: u64 = 20_261_221;
/// Corpus sizes tried by the power procedure of an UNDETERMINED stage A.
pub const POWER_N: [usize; 6] = [15, 30, 45, 60, 90, 120];

/// Arc kinds: an edge kind and its direction. `cites` has one kind, since
/// the K-CODE edge file keeps no direction.
pub const KINDS: [&str; 5] = ["follows", "follows-back", "reads", "read-by", "cites"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Node {
    Call(u32),
    File(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    Mru,
    Bm25,
    T,
}

impl Arm {
    pub fn name(self) -> &'static str {
        match self {
            Arm::Mru => "MRU",
            Arm::Bm25 => "BM25",
            Arm::T => "T",
        }
    }
}

/// Per session, file pairs (by node id) that K-CODE joins.
fn session_cites(s: &Session, code: &BTreeSet<(String, String)>) -> BTreeSet<(u32, u32)> {
    let mut out = BTreeSet::new();
    for (a, pa) in s.files.iter().enumerate() {
        for (b, pb) in s.files.iter().enumerate() {
            if a < b
                && (code.contains(&(pa.clone(), pb.clone()))
                    || code.contains(&(pb.clone(), pa.clone())))
            {
                out.insert((a as u32, b as u32));
            }
        }
    }
    out
}

/// Every file of the tree at `commit`: path to blob id.
pub fn tree_files(repo: &Path, commit: &str) -> Result<BTreeMap<String, String>, OmError> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["ls-tree", "-r", commit])
        .output()
        .map_err(|e| OmError::Refused(format!("om-reuse: git ls-tree: {e}")))?;
    if !out.status.success() {
        return Err(bad(format!(
            "git ls-tree {commit}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    // `<mode> blob <id>\t<path>`; a submodule or tree line is not a file.
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| {
            let (meta, path) = l.split_once('\t')?;
            let mut w = meta.split(' ');
            let (_, kind, id) = (w.next()?, w.next()?, w.next()?);
            (kind == "blob").then(|| (path.to_string(), id.to_string()))
        })
        .collect())
}

/// K-CODE edges of this repository at `commit`, as path pairs `(a, b)`, a < b
/// by node order of the extractor.
pub fn code_pairs(repo: &Path, commit: &str) -> Result<BTreeSet<(String, String)>, OmError> {
    let ext = om_bench::corpus_code::extract_commit_tree(repo, commit)
        .map_err(|e| OmError::Refused(format!("om-reuse: K-CODE at {commit}: {e}")))?;
    let names: Vec<&str> = ext.node_list.lines().collect();
    let g = om_bench::graph::parse_edge_file(&ext.edge_bytes)
        .map_err(|e| OmError::Refused(format!("om-reuse: K-CODE edge file: {e}")))?;
    let mut out = BTreeSet::new();
    if g.nodes() != names.len() {
        return Err(bad("K-CODE node list and edge file disagree".into()));
    }
    for u in 0..g.nodes() {
        for &v in g.neighbours(u) {
            if (v as usize) > u {
                out.insert((names[u].to_string(), names[v as usize].to_string()));
            }
        }
    }
    Ok(out)
}

/// The arcs present once `N_i` is read: (kind, tail, head).
fn arcs(s: &Session, cites: &BTreeSet<(u32, u32)>, i: usize) -> Vec<(usize, Node, Node)> {
    let known = s.reqs[i].calls_known;
    let files_known: BTreeSet<u32> = s.reqs[..=i]
        .iter()
        .flat_map(|r| r.reads.iter().map(|x| x.file))
        .collect();
    let mut out = Vec::new();
    for c in 0..known {
        if c + 1 < known {
            out.push((0, Node::Call(c), Node::Call(c + 1)));
            out.push((1, Node::Call(c + 1), Node::Call(c)));
        }
        if let Some(f) = s.calls[c as usize].file {
            if files_known.contains(&f) {
                out.push((2, Node::Call(c), Node::File(f)));
                out.push((3, Node::File(f), Node::Call(c)));
            }
        }
    }
    for &(a, b) in cites {
        if files_known.contains(&a) && files_known.contains(&b) {
            out.push((4, Node::File(a), Node::File(b)));
            out.push((4, Node::File(b), Node::File(a)));
        }
    }
    out
}

/// The query nodes of request `i`: the calls whose results are in `N_i` and
/// the files they read.
fn query(s: &Session, i: usize) -> BTreeSet<Node> {
    let r = &s.reqs[i];
    let mut q: BTreeSet<Node> = r.calls.iter().map(|&c| Node::Call(c)).collect();
    q.extend(r.reads.iter().map(|x| Node::File(x.file)));
    q
}

/// Whether `n` is read in `N_k`: a file read there, or a call whose file is.
fn read_in(s: &Session, n: Node, k: usize) -> bool {
    let f = match n {
        Node::File(f) => Some(f),
        Node::Call(c) => s.calls[c as usize].file,
    };
    f.is_some_and(|f| s.reqs[k].reads.iter().any(|x| x.file == f))
}

/// Dev priors s_k = (followed + 1) / (reached + 2), per arc kind.
pub fn priors(dev: &[(&Session, BTreeSet<(u32, u32)>)]) -> ([u64; 5], [u64; 5], [f64; 5]) {
    let mut reached = [0u64; 5];
    let mut followed = [0u64; 5];
    for (s, cites) in dev {
        for i in 0..s.reqs.len() {
            let q = query(s, i);
            if q.is_empty() {
                continue;
            }
            for (k, tail, head) in arcs(s, cites, i) {
                if q.contains(&tail) {
                    reached[k] += 1;
                    if (i + 1..s.reqs.len()).any(|j| read_in(s, head, j)) {
                        followed[k] += 1;
                    }
                }
            }
        }
    }
    let mut p = [0f64; 5];
    for k in 0..5 {
        p[k] = (followed[k] as f64 + 1.0) / (reached[k] as f64 + 2.0);
    }
    (reached, followed, p)
}

/// T's score per node at lookup `i`: the best path product times DECAY per
/// hop after the first, depth ≤ DEPTH; query nodes score 1.
fn walk(
    s: &Session,
    cites: &BTreeSet<(u32, u32)>,
    i: usize,
    prior: &[f64; 5],
) -> BTreeMap<Node, f64> {
    let here = arcs(s, cites, i);
    // Online arc strengths from lookups i' < i, known at i.
    let mut r: BTreeMap<(usize, Node, Node), u64> = BTreeMap::new();
    let mut f: BTreeMap<(usize, Node, Node), u64> = BTreeMap::new();
    for ip in 0..i {
        let q = query(s, ip);
        if q.is_empty() {
            continue;
        }
        for a in arcs(s, cites, ip) {
            if q.contains(&a.1) {
                *r.entry(a).or_default() += 1;
                if (ip + 1..=i).any(|k| read_in(s, a.2, k)) {
                    *f.entry(a).or_default() += 1;
                }
            }
        }
    }
    let strength = |a: &(usize, Node, Node)| -> f64 {
        let ra = r.get(a).copied().unwrap_or(0) as f64;
        let fa = f.get(a).copied().unwrap_or(0) as f64;
        (fa + 2.0 * prior[a.0]) / (ra + 2.0)
    };
    let mut out_arcs: BTreeMap<Node, Vec<(Node, f64)>> = BTreeMap::new();
    for a in &here {
        out_arcs.entry(a.1).or_default().push((a.2, strength(a)));
    }
    let mut best: BTreeMap<Node, f64> = BTreeMap::new();
    // frontier holds the best path product (without decay) at this depth.
    let mut frontier: BTreeMap<Node, f64> = query(s, i).into_iter().map(|n| (n, 1.0)).collect();
    for &n in frontier.keys() {
        best.insert(n, 1.0);
    }
    for d in 1..=DEPTH {
        let mut next: BTreeMap<Node, f64> = BTreeMap::new();
        for (&n, &p) in &frontier {
            for &(m, w) in out_arcs.get(&n).map_or(&[][..], |v| v) {
                let v = p * w;
                let e = next.entry(m).or_insert(0.0);
                if v > *e {
                    *e = v;
                }
            }
        }
        let decay = DECAY.powi(i32::try_from(d - 1).unwrap_or(0));
        for (&m, &v) in &next {
            let sc = v * decay;
            let e = best.entry(m).or_insert(0.0);
            if sc > *e {
                *e = sc;
            }
        }
        frontier = next;
    }
    best
}

pub(crate) fn terms(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect()
}

/// What every arm knows at lookup `i`: the candidates (files read in `N_1`
/// to `N_{i-1}`), and for each the last request that read it and its latest
/// read, both over `N_1` to `N_i` (the request being built is known to all).
struct Known<'a> {
    cands: Vec<u32>,
    last: BTreeMap<u32, usize>,
    latest: BTreeMap<u32, &'a crate::reads::ReadEv>,
}

fn known(s: &Session, i: usize) -> Known<'_> {
    let mut last = BTreeMap::new();
    let mut latest = BTreeMap::new();
    let mut cands = BTreeSet::new();
    for (k, r) in s.reqs[..=i].iter().enumerate() {
        for x in &r.reads {
            last.insert(x.file, k);
            latest.insert(x.file, x);
            if k < i {
                cands.insert(x.file);
            }
        }
    }
    Known {
        cands: cands.into_iter().collect(),
        last,
        latest,
    }
}

/// The arm's ranking of the candidates at lookup `i`.
fn rank(
    arm: Arm,
    s: &Session,
    kn: &Known<'_>,
    cites: &BTreeSet<(u32, u32)>,
    i: usize,
    prior: &[f64; 5],
) -> Vec<u32> {
    let cands: Vec<u32> = kn.cands.clone();
    let base = |a: &u32, b: &u32| -> Ordering {
        kn.last[b].cmp(&kn.last[a]).then_with(|| {
            s.files[*a as usize]
                .as_bytes()
                .cmp(s.files[*b as usize].as_bytes())
        })
    };
    let mut c = cands.clone();
    match arm {
        Arm::Mru => c.sort_by(base),
        Arm::Bm25 => {
            let docs: BTreeMap<u32, Vec<String>> = cands
                .iter()
                .map(|&f| (f, terms(&kn.latest[&f].text)))
                .collect();
            let q: BTreeSet<String> = terms(&s.reqs[i].text).into_iter().collect();
            let score = bm25(&docs, &q);
            c.sort_by(|a, b| {
                score[b]
                    .partial_cmp(&score[a])
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| base(a, b))
            });
        }
        Arm::T => {
            let w = walk(s, cites, i, prior);
            let sc = |f: &u32| w.get(&Node::File(*f)).copied().unwrap_or(0.0);
            // A node not reached scores 0, every reached one above it.
            c.sort_by(|a, b| sc(b).total_cmp(&sc(a)).then_with(|| base(a, b)));
        }
    }
    c
}

/// Keep nodes in rank order while their costs fit `budget`, skipping one that
/// does not fit.
fn keep(order: &[u32], kn: &Known<'_>, budget: u64) -> Vec<u32> {
    let mut used = 0u64;
    let mut out = Vec::new();
    for &f in order {
        let c = u64::from(kn.latest[&f].cost);
        if used + c <= budget {
            used += c;
            out.push(f);
        }
    }
    out
}

/// The scored lookups of a session: (i, candidate cost total, positives).
fn lookups(s: &Session) -> Vec<(usize, u64, BTreeSet<u32>)> {
    let mut out = Vec::new();
    for i in 1..s.reqs.len() {
        let kn = known(s, i);
        if kn.cands.is_empty() {
            continue;
        }
        let pos: BTreeSet<u32> = kn
            .cands
            .iter()
            .copied()
            .filter(|&f| {
                s.reqs[i + 1..]
                    .iter()
                    .any(|r| r.reads.iter().any(|x| x.file == f))
            })
            .collect();
        if pos.is_empty() {
            continue;
        }
        let total: u64 = kn.cands.iter().map(|f| u64::from(kn.latest[f].cost)).sum();
        out.push((i, total, pos));
    }
    out
}

/// The budget rule: the multiple of 1,024 whose median pressure is nearest
/// PRESSURE_CENTRE. Returns (budget, median total, median pressure, lookups).
pub fn budget(sessions: &[Session]) -> Result<(u64, f64, f64, usize), OmError> {
    let totals: Vec<f64> = sessions
        .iter()
        .flat_map(lookups)
        .map(|l| l.1 as f64)
        .collect();
    if totals.is_empty() {
        return Err(bad("no scored lookup in the corpus".into()));
    }
    let m = median(&totals);
    let b = budget_for(m);
    Ok((b, m, m / b as f64, totals.len()))
}

/// Per session and arm: (hits, positives, shared-start ids over consecutive
/// scored lookups).
fn run_session(
    s: &Session,
    cites: &BTreeSet<(u32, u32)>,
    prior: &[f64; 5],
    arm: Arm,
    b: u64,
) -> (u64, u64, u64) {
    let (mut hits, mut pos_n, mut shared) = (0u64, 0u64, 0u64);
    let mut prev: Option<Vec<(u32, [u8; 32], u32)>> = None;
    for (i, _, pos) in lookups(s) {
        let kn = known(s, i);
        let order = rank(arm, s, &kn, cites, i, prior);
        let kept = keep(&order, &kn, b);
        hits += kept.iter().filter(|f| pos.contains(f)).count() as u64;
        pos_n += pos.len() as u64;
        let mut laid: Vec<(u32, [u8; 32], u32)> = kept
            .iter()
            .map(|f| (*f, kn.latest[f].text_sha, kn.latest[f].cost))
            .collect();
        laid.sort_by(|a, b| {
            s.files[a.0 as usize]
                .as_bytes()
                .cmp(s.files[b.0 as usize].as_bytes())
        });
        if let Some(p) = &prev {
            for (x, y) in p.iter().zip(&laid) {
                if x.0 != y.0 || x.1 != y.1 {
                    break;
                }
                shared += u64::from(y.2);
            }
        }
        prev = Some(laid);
    }
    (hits, pos_n, shared)
}

type Loaded = (Vec<Session>, BTreeSet<(String, String)>);

pub(crate) fn load_all(args: &[String]) -> Result<Loaded, OmError> {
    let (sessions, code, _) = load_split(args, &BTreeSet::new(), false)?;
    Ok((sessions, code))
}

/// Sessions the split names that were left out, each with why.
pub(crate) type Skipped = Vec<(String, String)>;
/// The sessions loaded, the code pairs, and the sessions left out.
pub(crate) type LoadedSplit = (Vec<Session>, BTreeSet<(String, String)>, Skipped);

/// [`LoadedSplit`] with each loaded session's [`Track`], in the same order.
pub(crate) type LoadedTracked = (
    Vec<Session>,
    Vec<Track>,
    BTreeSet<(String, String)>,
    Skipped,
);

/// The split's sessions without the `excluded` names. With `tolerant`, a
/// session the loader refuses is left out and listed with the refusal
/// instead of ending the run (PR-MEM-2C's exclusion rule).
pub(crate) fn load_split(
    args: &[String],
    excluded: &BTreeSet<String>,
    tolerant: bool,
) -> Result<LoadedSplit, OmError> {
    let (sessions, _, code, skipped) = load_split_tracked(args, excluded, tolerant)?;
    Ok((sessions, code, skipped))
}

/// [`load_split`], and the track of every session it loads (packet HELIX-0).
/// A session left out has no track.
pub(crate) fn load_split_tracked(
    args: &[String],
    excluded: &BTreeSet<String>,
    tolerant: bool,
) -> Result<LoadedTracked, OmError> {
    let dir = opt(args, "--sessions").ok_or_else(|| bad("--sessions DIR".into()))?;
    let tok = opt(args, "--tokenizer").ok_or_else(|| bad("--tokenizer DIR".into()))?;
    let repo = opt(args, "--code-repo").ok_or_else(|| bad("--code-repo REPO".into()))?;
    let split = opt(args, "--split").ok_or_else(|| bad("--split FILE".into()))?;
    let text = read_text(split)?;
    let edge = Edge::load(Path::new(tok))?;
    // The code graph is read at corpus c1's pin unless the corpus names its own.
    let commit = opt(args, "--code-commit").unwrap_or(C1_COMMIT);
    // With --shell-root, a shell call is a read of the pinned files its script
    // names, and a file's cost and text are the pinned file's, read from --pin-tree.
    let (root, tree) = (opt(args, "--shell-root"), opt(args, "--pin-tree"));
    if root.is_some() != tree.is_some() {
        return Err(bad(
            "--shell-root ROOT and --pin-tree DIR go together".into()
        ));
    }
    let pinned: BTreeMap<String, String> = match root {
        Some(_) => tree_files(Path::new(repo), commit)?,
        None => BTreeMap::new(),
    };
    let shell = root.zip(tree).map(|(root, tree)| ShellReads {
        root,
        files: &pinned,
        tree: Path::new(tree),
        cache: std::cell::RefCell::new(BTreeMap::new()),
    });
    let (mut sessions, mut tracks, mut skipped) = (Vec::new(), Vec::new(), Vec::new());
    for l in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let w: Vec<&str> = l.split(' ').collect();
        let (Some(name), Some(sp)) = (w.first(), w.get(1)) else {
            return Err(bad(format!("split line {l}")));
        };
        let sp = Split::parse(sp)?;
        if excluded.contains(*name) {
            skipped.push(((*name).to_string(), "recorder".to_string()));
            continue;
        }
        if !Path::new(dir).join(name).join("record").is_dir() {
            return Err(bad(format!(
                "session {name} has no record under {dir}: a missing session is not a refusal"
            )));
        }
        match load_session_tracked(&edge, &Path::new(dir).join(name), name, sp, shell.as_ref()) {
            Ok((s, t)) => {
                sessions.push(s);
                tracks.push(t);
            }
            // An export that is not the pin is the run's fault, not the session's.
            Err(e) if format!("{e:?}").contains(crate::reads::PIN_TREE_FAULT) => return Err(e),
            Err(e) if tolerant => {
                let why = format!("{e:?}").replace('\n', " ");
                skipped.push(((*name).to_string(), format!("loader {why}")));
            }
            Err(e) => return Err(e),
        }
    }
    Ok((
        sessions,
        tracks,
        code_pairs(Path::new(repo), commit)?,
        skipped,
    ))
}

/// `om-reuse mem2 --sessions DIR --tokenizer DIR --code-repo REPO --split FILE [--budget] [--arms [--diag]]`.
///
/// Without `--arms` it prints the budget line alone (`--budget` says the same,
/// as PR-MEM-2's frozen command does). `--diag` (after `--arms`)
/// prints the priors and the post-hoc diagnostic instead of the arms. It also
/// takes the loading options `--code-commit`, `--shell-root` and `--pin-tree`.
pub fn cmd_mem2(args: &[String]) -> Result<(), OmError> {
    let (sessions, code) = load_all(args)?;
    let mut out = String::new();
    let (b, m, p, n) = budget(&sessions)?;
    let _ = writeln!(
        out,
        "budget {b} median_candidate_ids {m:.1} median_pressure {p:.4} scored_lookups {n}"
    );
    if !args.iter().any(|a| a == "--arms") {
        print!("{out}");
        return Ok(());
    }
    let cites: Vec<BTreeSet<(u32, u32)>> =
        sessions.iter().map(|s| session_cites(s, &code)).collect();
    let dev: Vec<(&Session, BTreeSet<(u32, u32)>)> = sessions
        .iter()
        .zip(&cites)
        .filter(|(s, _)| s.split == Split::Dev)
        .map(|(s, c)| (s, c.clone()))
        .collect();
    let (reached, followed, prior) = priors(&dev);
    for k in 0..5 {
        let _ = writeln!(
            out,
            "prior {} reached {} followed {} s {:.6}",
            KINDS[k], reached[k], followed[k], prior[k]
        );
    }
    if args.iter().any(|a| a == "--diag") {
        print!("{}", diag(&sessions, &cites, &prior, b));
        return Ok(());
    }
    let arms = [Arm::T, Arm::Mru, Arm::Bm25];
    // recall per (split, arm) per session, in basis points.
    let mut held: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for (s, c) in sessions.iter().zip(&cites) {
        let ls = lookups(s);
        if ls.is_empty() {
            let _ = writeln!(
                out,
                "session {} {} excluded no_scored_lookup",
                s.name,
                s.split.name()
            );
            continue;
        }
        let mut line = format!("session {} {} lookups {}", s.name, s.split.name(), ls.len());
        for arm in arms {
            let (h, pn, sh) = run_session(s, c, &prior, arm, b);
            let r = h as f64 * 10_000.0 / pn as f64;
            let _ = write!(
                line,
                " {}={}/{} ({r:.0}bp) shared_ids={sh}",
                arm.name(),
                h,
                pn
            );
            if s.split == Split::Held {
                held.entry(arm.name()).or_default().push(r);
            }
        }
        let _ = writeln!(out, "{line}");
    }
    median_gaps(&mut out, &held, "T", &["MRU", "BM25"])?;
    print!("{out}");
    Ok(())
}

/// Post-hoc diagnostic, run after the frozen result and deciding nothing:
/// how often the budget binds, how often T's order and kept set differ from
/// MRU's, and how the files of the corpus join across sessions.
fn diag(sessions: &[Session], cites: &[BTreeSet<(u32, u32)>], prior: &[f64; 5], b: u64) -> String {
    let mut out = String::from("diag post-hoc, decides nothing\n");
    let (mut n, mut binds, mut same_order, mut same_kept, mut all_pos_fit) = (0, 0, 0, 0, 0);
    for (s, c) in sessions.iter().zip(cites) {
        for (i, total, pos) in lookups(s) {
            let kn = known(s, i);
            let t = rank(Arm::T, s, &kn, c, i, prior);
            let m = rank(Arm::Mru, s, &kn, c, i, prior);
            let (kt, km) = (keep(&t, &kn, b), keep(&m, &kn, b));
            let (st, sm): (BTreeSet<u32>, BTreeSet<u32>) =
                (kt.into_iter().collect(), km.into_iter().collect());
            n += 1;
            binds += usize::from(total > b);
            same_order += usize::from(t == m);
            same_kept += usize::from(st == sm);
            let pc: u64 = pos.iter().map(|f| u64::from(kn.latest[f].cost)).sum();
            all_pos_fit += usize::from(pc <= b);
        }
    }
    let _ = writeln!(
        out,
        "lookups {n} budget_binds {binds} same_order_T_MRU {same_order} same_kept_T_MRU {same_kept} positives_alone_fit {all_pos_fit}"
    );
    // Files by how many sessions read them, and the session-file graph.
    let mut by: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
    for (k, s) in sessions.iter().enumerate() {
        for f in &s.files {
            by.entry(f.as_str()).or_default().insert(k);
        }
    }
    let shared = by.values().filter(|v| v.len() > 1).count();
    // Union-find over sessions joined by a shared file.
    let mut par: Vec<usize> = (0..sessions.len()).collect();
    fn root(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for v in by.values() {
        let first = *v.iter().next().unwrap_or(&0);
        for &k in v {
            let (a, c) = (root(&mut par, first), root(&mut par, k));
            par[a] = c;
        }
    }
    let mut comp: BTreeMap<usize, (usize, BTreeSet<&str>)> = BTreeMap::new();
    for (k, s) in sessions.iter().enumerate() {
        let r = root(&mut par, k);
        let e = comp.entry(r).or_default();
        e.0 += 1;
        e.1.extend(s.files.iter().map(String::as_str));
    }
    let mut sizes: Vec<(usize, usize)> = comp.values().map(|(a, f)| (*a, f.len())).collect();
    sizes.sort_by(|a, b| b.cmp(a));
    let _ = writeln!(
        out,
        "files {} read_by_more_than_one_session {shared} session_file_components (sessions, files) {sizes:?}",
        by.len()
    );
    out
}

/// The sessions a next corpus needs when stage A is UNDETERMINED: for each n
/// of `POWER_N`, the share of 2,000 resamples of n held-session gaps (drawn
/// with replacement; outer SplitMix64 seeded 0x5EED_1000 + n, inner bootstrap
/// of 1,000 seeded by its next draw) whose interval lies above 0. The size is
/// the least n from which the share stays at least 0.8 for every larger n.
pub(crate) fn power_line(arm: &str, x: &str, gaps: &[f64]) -> String {
    let mut shares = Vec::new();
    let mut line = format!("power {arm}-{x}:");
    for &n in &POWER_N {
        let mut mix = Mix(0x5EED_1000 + n as u64);
        let mut pass = 0u32;
        for _ in 0..2_000 {
            let s: Vec<f64> = (0..n)
                .map(|_| gaps[mix.below(gaps.len() as u64) as usize])
                .collect();
            let (_, lo, _) = boot_median(&s, 1_000, mix.next());
            if lo > 0.0 {
                pass += 1;
            }
        }
        let share = f64::from(pass) / 2_000.0;
        shares.push(share);
        let _ = write!(line, " n{n}={share:.2}");
    }
    let size = (0..POWER_N.len())
        .find(|&j| shares[j..].iter().all(|&v| v >= 0.8))
        .map_or("none_to_120 (underpowered)".to_string(), |j| {
            format!("{}", POWER_N[j])
        });
    let _ = write!(line, " next_corpus_sessions {size}");
    line
}

/// `om-reuse ktrace --sessions DIR --tokenizer DIR --code-repo REPO --split FILE --out DIR`:
/// the K-TRACE graph. Nodes are the files read in any session of the corpus,
/// shared by path; each call is merged into the file it read (a call joined
/// only to its file is a pendant vertex, which changes no four-point value
/// and would only carry a graph past the 64-node floor), and `follows` is
/// dropped (a chain by construction). Edges are K-CODE's `cites` among those
/// files.
pub fn cmd_ktrace(args: &[String]) -> Result<(), OmError> {
    let out = opt(args, "--out").ok_or_else(|| bad("--out DIR".into()))?;
    let (sessions, code) = load_all(args)?;
    let paths: BTreeSet<&str> = sessions
        .iter()
        .flat_map(|s| s.files.iter().map(String::as_str))
        .collect();
    let names: Vec<String> = paths.iter().map(|p| format!("file {p}")).collect();
    let file_id: BTreeMap<&str, usize> = paths.iter().enumerate().map(|(i, p)| (*p, i)).collect();
    let mut edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (a, b) in &code {
        if let (Some(&x), Some(&y)) = (file_id.get(a.as_str()), file_id.get(b.as_str())) {
            if x != y {
                edges.insert((x.min(y), x.max(y)));
            }
        }
    }
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    write_graph(out, "trace-c1", &names, &edges)?;
    println!(
        "nodes {} edges {} files {}",
        names.len(),
        edges.len(),
        paths.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::{B, K1};

    use crate::reads::{CallNode, ReadEv, Req};

    /// A session whose request j reads file `reads[j]` (one call each).
    fn session(reads: &[u32], nfiles: u32) -> Session {
        let mut reqs = Vec::new();
        let mut calls = Vec::new();
        for (j, &f) in reads.iter().enumerate() {
            calls.push(CallNode { file: Some(f) });
            let text = format!("file f{f} body{j} shared word{}", f % 2);
            reqs.push(Req {
                calls: vec![j as u32],
                reads: vec![ReadEv {
                    result: None,
                    call: j as u32,
                    file: f,
                    cost: 10,
                    text_sha: [j as u8; 32],
                    text: text.clone(),
                }],
                calls_known: j as u32 + 1,
                text,
            });
        }
        Session {
            name: "t".into(),
            split: Split::Dev,
            files: (0..nfiles).map(|f| format!("f{f}")).collect(),
            calls,
            reqs,
        }
    }

    #[test]
    fn no_arm_sees_the_future() {
        let full = session(&[0, 1, 2, 0, 3, 1, 2], 4);
        let cites: BTreeSet<(u32, u32)> = [(0, 2)].into_iter().collect();
        let prior = [0.3, 0.2, 0.5, 0.4, 0.6];
        for i in 1..full.reqs.len() {
            let mut cut = full.clone();
            cut.reqs.truncate(i + 1);
            cut.calls.truncate(i + 1);
            // Change what follows i in another copy: the ranks must not move.
            let mut other = full.clone();
            for r in other.reqs[i + 1..].iter_mut() {
                r.reads[0].file = 3;
                r.text = "nothing alike".into();
            }
            for arm in [Arm::Mru, Arm::Bm25, Arm::T] {
                let a = rank(arm, &full, &known(&full, i), &cites, i, &prior);
                let b = rank(arm, &cut, &known(&cut, i), &cites, i, &prior);
                let c = rank(arm, &other, &known(&other, i), &cites, i, &prior);
                assert_eq!(a, b, "{} at {i}", arm.name());
                assert_eq!(a, c, "{} at {i}", arm.name());
            }
        }
    }

    #[test]
    fn mru_counts_the_request_being_built_and_breaks_ties_by_path() {
        // f1 read at 0, f0 at 1, f1 again in N_2: at lookup 2, f1 is newest.
        let s = session(&[1, 0, 1], 2);
        let r = rank(Arm::Mru, &s, &known(&s, 2), &BTreeSet::new(), 2, &[0.5; 5]);
        assert_eq!(r, [1, 0]);
        // Two candidates last read in the same request: path bytes decide.
        let mut s = session(&[1, 0], 2);
        let extra = s.reqs[0].reads[0].clone();
        s.reqs[0].reads.push(ReadEv { file: 0, ..extra });
        let r = rank(Arm::Mru, &s, &known(&s, 1), &BTreeSet::new(), 1, &[0.5; 5]);
        assert_eq!(r, [0, 1]);
    }

    #[test]
    fn keep_skips_what_does_not_fit_and_goes_on() {
        let s = session(&[0, 1, 2, 0], 3);
        let mut kn = known(&s, 3);
        let mut big = kn.latest[&1].clone();
        big.cost = 25;
        kn.latest.insert(1, Box::leak(Box::new(big)));
        assert_eq!(keep(&[0, 1, 2], &kn, 25), [0, 2]);
    }

    #[test]
    fn terms_are_lowercased_ascii_word_runs() {
        assert_eq!(terms("Foo_bar::Baz é x1"), ["foo_bar", "baz", "x1"]);
    }

    #[test]
    fn the_seeds_and_constants_are_the_blocks() {
        assert!((PRESSURE_CENTRE - (1.5f64 * 4.0).sqrt()).abs() < 1e-12);
        assert_eq!((DEPTH, DECAY, K1, B), (4, 0.5, 1.2, 0.75));
    }

    /// Four requests reading f0, f1, f0, f1; K-CODE joins the two files.
    fn alternating() -> (Session, BTreeSet<(u32, u32)>) {
        (session(&[0, 1, 0, 1], 2), [(0, 1)].into_iter().collect())
    }

    #[test]
    fn k_code_joins_the_files_of_a_session_either_way_round() {
        let s = session(&[0], 3);
        let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
        let code = [pair("f1", "f0"), pair("f1", "f2"), pair("f2", "f2")]
            .into_iter()
            .collect();
        assert_eq!(session_cites(&s, &code), [(0, 1), (1, 2)].into());
    }

    /// Reached and followed counted by hand over the four lookups.
    #[test]
    fn the_priors_of_a_session_by_hand() {
        let (s, c) = alternating();
        let (reached, followed, p) = priors(&[(&s, c)]);
        assert_eq!(reached, [0, 3, 4, 6, 3]);
        assert_eq!(followed, [0, 2, 2, 2, 2]);
        assert_eq!(p, [0.5, 0.6, 0.5, 0.375, 0.6]);
    }

    /// At lookup 2 the arcs seen at lookups 0 and 1 carry their counts:
    /// C0->f0, f0->C0, C1->C0 and f1->f0 followed, C1->f1 and f1->C1 not. f1 is
    /// reached best over C2->C1->f1: 0.6 times 1/3, halved for its second hop.
    #[test]
    fn a_walk_by_hand() {
        let (s, c) = alternating();
        let w = walk(&s, &c, 2, &[0.8, 0.6, 0.5, 0.4, 0.01]);
        let want = [
            (Node::Call(0), 0.6),
            (Node::Call(1), 0.6),
            (Node::Call(2), 1.0),
            (Node::File(0), 1.0),
            (Node::File(1), 0.1),
        ];
        assert_eq!(w.len(), want.len());
        for (n, v) in want {
            assert!((w[&n] - v).abs() < 1e-12, "{n:?} {}", w[&n]);
        }
    }

    /// Lookups 1 and 2 have a candidate read again. A candidate costs 1,000 ids.
    #[test]
    fn the_lookups_the_budget_and_the_shared_start_by_hand() {
        let (mut s, c) = alternating();
        for r in &mut s.reqs {
            r.reads[0].cost = 1000;
        }
        assert_eq!(lookups(&s), [(1, 1000, [0].into()), (2, 2000, [1].into())]);
        let (b, m, p, n) = budget(std::slice::from_ref(&s)).unwrap();
        assert_eq!((b, m, p, n), (1024, 1500.0, 1500.0 / 1024.0, 2));
        let of = |s: &Session, b| run_session(s, &c, &[0.5; 5], Arm::Mru, b);
        // f0 is the newer at lookup 2: a budget of one keeps it alone.
        assert_eq!(of(&s, 1000), (1, 2, 0));
        // Another text of f0 at lookup 2 shares nothing.
        assert_eq!(of(&s, 2000), (2, 2, 0));
        for r in &mut s.reqs {
            r.reads[0].text_sha = [r.reads[0].file as u8; 32];
        }
        assert_eq!(of(&s, 2000), (2, 2, 1000));
    }

    /// The budget binds past it, not at it: the lookups total 1,000 and 2,000.
    #[test]
    fn a_budget_that_holds_every_candidate_does_not_bind() {
        let (mut s, c) = alternating();
        for r in &mut s.reqs {
            r.reads[0].cost = 1000;
        }
        let said = |b| {
            diag(
                std::slice::from_ref(&s),
                std::slice::from_ref(&c),
                &[0.5; 5],
                b,
            )
        };
        assert!(
            said(2000).contains("lookups 2 budget_binds 0 "),
            "{}",
            said(2000)
        );
        assert!(
            said(1999).contains("lookups 2 budget_binds 1 "),
            "{}",
            said(1999)
        );
    }
}
