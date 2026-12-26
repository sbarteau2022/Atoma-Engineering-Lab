//! PR-MEM-2E stage A: what a phase key could add, measured before any phase
//! arm exists (packet HELIX-0).
//!
//! Provenance: written in this repository (packet HELIX-0, PR-MEM-2E stage A;
//! card evidence/review/helix-r22.txt). No source file is carried.
//!
//! A read has a place in the work cycle: the step of its request (user
//! messages so far, less one, on a circle of four places) and the act of its
//! call (inspect, change, check, review, on a second circle of four). That
//! pair is its [`Cell`]; the two circles are a torus, and the number of times
//! round the step circle is the [`winding`], kept beside the angles and not in
//! them. A pass is a session.
//!
//! For each cross-session lookup of [`crate::mem2x`] this module asks, from
//! the reads of earlier sessions only: at which offsets from the query's cell
//! did earlier sessions read the files this session goes on to read, against
//! what that would be if phase told nothing (the offset table and the
//! contrast); and how many positives sit at the query's own cell that a
//! baseline does not already keep (the exclusive headroom, the ceiling of what
//! a phase key can add to that baseline). It runs no phase arm and ranks
//! nothing by phase.
//!
//! **It takes no decision (R15 review of this packet, F1).** The contrast the
//! draft block decides on is not 0 when the phase tells nothing: "has a read
//! at this cell" saturates where reads are dense, so the contrast takes its
//! sign from whether the query's own cell is sparser in reads than the rest.
//! On phase-blind corpora run through these functions the draft's rule read
//! REAL in 17 of 20 where the query's act was the sparse one, and at or below
//! 0 in 20 of 20 where it was the dense one. Until PR-MEM-2E's statistic is
//! replaced, the last line is `stage_a NO-DECISION` with what the draft's rule
//! would have read beside it. The counts and the table above it stand.

use crate::corpus::{bad, Split};
use crate::mem2::{load_split_tracked, BOOT_SEED, RESAMPLES};
use crate::mem2c::{BUDGET_IDS, MAX_LEFT_OUT_QUARTERS};
use crate::mem2d::{verdict2, BUDGET_WORK};
use crate::mem2x::{events, keep, rank, scored, Arm, Ev, Lookup};
use crate::opt;
use crate::reads::{Act, Session, Track};
use crate::stats::{boot_mean, Mix};
use om_ir::OmError;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// Places on the step circle.
pub const STEPS: u32 = 4;
/// Cells of the torus: four steps by four acts.
pub const CELLS: usize = 16;
/// The offsets a degree-4 kernel gives weight 1 or 1/16: the exact cell and
/// its four neighbours on one circle, as indices `step * 4 + act`.
pub const NEAR: [usize; 5] = [0, 1, 3, 4, 12];
/// The baselines whose kept sets the headroom is counted against, in the order
/// of [`Tally::kept`].
pub const BASES: [&str; 3] = ["MRU", "POP", "BM25"];
/// The exclusive headroom over popularity that keeps the cycle open, in basis
/// points: the smallest gap R-051's intervals could have read.
pub const HEADROOM_FLOOR_BP: f64 = 500.0;
/// The cells the lookups must be spread over, in thousandths.
pub const CELLS_IN_USE_FLOOR_MILLI: u64 = 2_000;
/// Seeded random orders per lookup for the chance line.
pub const CHANCE_ORDERS: u64 = 32;

/// A place on the torus: step and act, each in `0..4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cell {
    pub step: u8,
    pub act: u8,
}

impl Cell {
    /// The cell of a step ordinal and an act: the ordinal's place on its circle.
    pub fn new(step_ordinal: u32, act: Act) -> Cell {
        Cell {
            step: (step_ordinal % STEPS) as u8,
            act: act as u8,
        }
    }

    /// `step * 4 + act`.
    pub fn index(self) -> usize {
        usize::from(self.step) * 4 + usize::from(self.act)
    }

    /// The two angles in units of a whole turn, as `om-torus` and
    /// `om-mind`'s `Address.phase` hold an angle: a quarter turn is `1 << 30`.
    pub fn phase(self) -> [u32; 2] {
        [u32::from(self.step) << 30, u32::from(self.act) << 30]
    }

    /// The offset of this cell from `q` as an index `step * 4 + act`: the
    /// difference of the angles round each circle, in quarter turns. 1 is one
    /// place later and 3 is one place earlier.
    pub fn offset_from(self, q: Cell) -> usize {
        let (a, b) = (self.phase(), q.phase());
        let quarter = |x: u32, y: u32| (x.wrapping_sub(y) >> 30) as usize;
        quarter(a[0], b[0]) * 4 + quarter(a[1], b[1])
    }
}

/// How many times round the step circle a step ordinal is.
pub fn winding(step_ordinal: u32) -> u32 {
    step_ordinal / STEPS
}

/// One cell per read, in the order of [`events`]. `None` for a read whose call
/// has no act. Tracks that do not fit their sessions are refused.
pub(crate) fn read_cells(
    sessions: &[Session],
    tracks: &[Track],
) -> Result<Vec<Option<Cell>>, OmError> {
    if sessions.len() != tracks.len() {
        return Err(bad(format!(
            "helix0: {} sessions and {} tracks",
            sessions.len(),
            tracks.len()
        )));
    }
    let mut out = Vec::new();
    for (s, t) in sessions.iter().zip(tracks) {
        if t.at.len() != s.calls.len()
            || t.act.len() != s.calls.len()
            || t.step.len() != s.reqs.len()
            || t.last_act.len() != s.reqs.len()
        {
            return Err(bad(format!(
                "helix0: the track of {} does not fit it",
                s.name
            )));
        }
        for r in &s.reqs {
            for x in &r.reads {
                let c = x.call as usize;
                let (Some(at), Some(act)) = (t.at.get(c), t.act.get(c)) else {
                    return Err(bad(format!(
                        "helix0: {} reads through call {c}, which it does not have",
                        s.name
                    )));
                };
                out.push(at.zip(*act).map(|(step, act)| Cell::new(step, act)));
            }
        }
    }
    Ok(out)
}

/// The query cell of a session at request `i`: the step once `N_i` is read
/// and the act of the latest call with an act whose result is in `N_1` to
/// `N_i`. Nothing after request `i` enters it.
pub(crate) fn query_cell(track: &Track, i: usize) -> Option<Cell> {
    let act = (*track.last_act.get(i)?)?;
    Some(Cell::new(*track.step.get(i)?, act))
}

/// What earlier sessions' reads say of one candidate, relative to a query cell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Seen {
    /// Bit `d` is set iff a session before the asking one read it at offset `d`.
    pub mask: u16,
    /// The latest session before the asking one that read it at offset 0.
    pub last_aligned: Option<usize>,
}

/// [`Seen`] for every candidate of lookup `l` of session `k` with query cell
/// `q`. Only reads of sessions before `k` count.
pub(crate) fn masks<'a>(
    evs: &'a [Ev<'a>],
    cells: &[Option<Cell>],
    l: &Lookup<'a>,
    k: usize,
    q: Cell,
) -> BTreeMap<&'a str, Seen> {
    let mut out: BTreeMap<&str, Seen> = l.cands.keys().map(|f| (*f, Seen::default())).collect();
    for (e, cell) in evs.iter().zip(cells) {
        if e.sess >= k {
            continue;
        }
        let (Some(cell), Some(seen)) = (cell, out.get_mut(e.file)) else {
            continue;
        };
        let d = cell.offset_from(q);
        seen.mask |= 1 << d;
        if d == 0 {
            seen.last_aligned = seen.last_aligned.max(Some(e.sess));
        }
    }
    out
}

/// The counts of one lookup, or of many added up.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tally {
    pub lookups: u64,
    pub positives: u64,
    /// T(d): positives that an earlier session read at offset `d`.
    pub pos_at: [u64; CELLS],
    /// U(d): per lookup, its positives times the share of its candidates that
    /// an earlier session read at offset `d`; what T(d) would be if positives
    /// ignored phase.
    pub null_at: [f64; CELLS],
    /// Positives kept by MRU, POP and BM25.
    pub kept: [u64; 3],
    /// Positives read at offset 0 that the baseline did not keep.
    pub exclusive_cell: [u64; 3],
    /// Positives read at an offset of [`NEAR`] that the baseline did not keep.
    pub exclusive_near: [u64; 3],
    /// Positives kept, summed over [`CHANCE_ORDERS`] seeded orders.
    pub chance_kept: u64,
    /// For each positive read at offset 0: how many sessions back the latest
    /// such read lies.
    pub pass_gaps: Vec<u32>,
}

impl Tally {
    pub fn add(&mut self, other: &Tally) {
        self.lookups += other.lookups;
        self.positives += other.positives;
        for d in 0..CELLS {
            self.pos_at[d] += other.pos_at[d];
            self.null_at[d] += other.null_at[d];
        }
        for b in 0..3 {
            self.kept[b] += other.kept[b];
            self.exclusive_cell[b] += other.exclusive_cell[b];
            self.exclusive_near[b] += other.exclusive_near[b];
        }
        self.chance_kept += other.chance_kept;
        self.pass_gaps.extend_from_slice(&other.pass_gaps);
    }
}

/// The tally of lookup `l` of session `k`: `seen` from [`masks`], `kept` the
/// sets MRU, POP and BM25 keep at `budget`. The chance orders are Fisher-Yates
/// shuffles of the candidates in path order by [`Mix`] from `seed`, each kept
/// by [`keep`], so a second run gives the same counts.
pub(crate) fn tally_lookup<'a>(
    l: &Lookup<'a>,
    seen: &BTreeMap<&'a str, Seen>,
    k: usize,
    kept: [&BTreeSet<&'a str>; 3],
    budget: u64,
    seed: u64,
) -> Tally {
    let mut t = Tally {
        lookups: 1,
        positives: l.pos.len() as u64,
        ..Tally::default()
    };
    let of = |f: &str| seen.get(f).copied().unwrap_or_default();
    let near: u16 = NEAR.iter().fold(0, |m, d| m | (1 << d));
    let cands = l.cands.len().max(1) as f64;
    for (d, at) in t.null_at.iter_mut().enumerate() {
        let with = l.cands.keys().filter(|f| of(f).mask >> d & 1 == 1).count();
        *at = l.pos.len() as f64 * with as f64 / cands;
    }
    for f in &l.pos {
        let s = of(f);
        for (d, at) in t.pos_at.iter_mut().enumerate() {
            *at += u64::from(s.mask >> d & 1);
        }
        for (b, kept) in kept.iter().enumerate() {
            if kept.contains(f) {
                t.kept[b] += 1;
                continue;
            }
            t.exclusive_cell[b] += u64::from(s.mask & 1);
            t.exclusive_near[b] += u64::from(s.mask & near != 0);
        }
        if let Some(at) = s.last_aligned {
            t.pass_gaps
                .push(u32::try_from(k.saturating_sub(at)).unwrap_or(u32::MAX));
        }
    }
    let mut g = Mix(seed);
    for _ in 0..CHANCE_ORDERS {
        let mut order: Vec<&str> = l.cands.keys().copied().collect();
        for j in (1..order.len()).rev() {
            order.swap(j, g.below(j as u64 + 1) as usize);
        }
        t.chance_kept += keep(&order, l, budget).intersection(&l.pos).count() as u64;
    }
    t
}

/// `1000 x [T(0)/U(0) - sum over d != 0 of T(d) / sum over d != 0 of U(d)]`:
/// how much denser positives are at the query's own cell than at the other
/// cells, with the number of candidates at each divided out. `None` if either
/// denominator is 0.
pub fn contrast_milli(t: &Tally) -> Option<f64> {
    let off_t: u64 = t.pos_at[1..].iter().sum();
    let off_u: f64 = t.null_at[1..].iter().sum();
    if t.null_at[0] <= 0.0 || off_u <= 0.0 {
        return None;
    }
    Some(1000.0 * (t.pos_at[0] as f64 / t.null_at[0] - off_t as f64 / off_u))
}

/// Per offset `d`: `delta_d = (T(d) - U(d)) / positives` and `v_d = u (1 - u)`
/// with `u = U(d) / positives`. `None` where `v_d` is 0.
fn separation(t: &Tally, d: usize) -> Option<(f64, f64)> {
    let p = t.positives as f64;
    if p <= 0.0 {
        return None;
    }
    let u = t.null_at[d] / p;
    let v = u * (1.0 - u);
    (v > 0.0).then(|| ((t.pos_at[d] as f64 - t.null_at[d]) / p, v))
}

/// The share of the table's phase-resolved separation that lies off the exact
/// offset, in thousandths: the sum over `d != 0` of `delta_d^2 / v_d` over the
/// sum over all `d` (card 4.6). No kernel can beat the exact cell by more than
/// `1 / (1 - eta)` in separation. `None` if no offset has `v_d > 0` or the
/// table has no separation at all.
pub fn off_bin_milli(t: &Tally) -> Option<u64> {
    let (mut all, mut off) = (0.0, 0.0);
    for d in 0..CELLS {
        if let Some((delta, v)) = separation(t, d) {
            all += delta * delta / v;
            if d != 0 {
                off += delta * delta / v;
            }
        }
    }
    (all > 0.0).then(|| (1000.0 * off / all).floor() as u64)
}

/// The degree the table would favour, printed and deciding nothing: with
/// `r* = [sum of delta over the four one-place neighbours / sum of their v] /
/// [delta_0 / v_0]`, `hash` if `r* <= 0` (the exact cell is the best kernel),
/// `flat` if `r* >= 1` (nearly popularity), else `-log2 r*` to the nearest
/// whole degree, at least 1. The diagonal neighbours, which a product kernel
/// weights `r^2`, are left out of `r*`. `-` where offset 0 has no separation
/// to compare with.
pub fn favoured_degree(t: &Tally) -> String {
    let Some((d0, v0)) = separation(t, 0) else {
        return "-".to_string();
    };
    let (mut dn, mut vn) = (0.0, 0.0);
    for d in &NEAR[1..] {
        if let Some((delta, v)) = separation(t, *d) {
            dn += delta;
            vn += v;
        }
    }
    if d0 <= 0.0 || vn <= 0.0 {
        return "-".to_string();
    }
    let r = (dn / vn) / (d0 / v0);
    if r <= 0.0 {
        "hash".to_string()
    } else if r >= 1.0 {
        "flat".to_string()
    } else {
        format!("{}", (-r.log2()).round().max(1.0) as u64)
    }
}

/// The participation number of the counts, `(sum c)^2 / sum c^2`, in
/// thousandths, in integers: 1,000 for one cell, 16,000 for sixteen equal
/// cells; 0 for no counts. Exact while the counts add up to less than 2^58;
/// larger counts are halved together until they do.
pub fn cells_in_use_milli(counts: &[u64; CELLS]) -> u64 {
    let mut c = counts.map(u128::from);
    while c.iter().sum::<u128>() >= 1 << 58 {
        c = c.map(|x| x >> 1);
    }
    let sum: u128 = c.iter().sum();
    let squares: u128 = c.iter().map(|x| x * x).sum();
    if squares == 0 {
        return 0;
    }
    u64::try_from(1000 * sum * sum / squares).unwrap_or(u64::MAX)
}

/// Stage A's three readings and what they add up to.
#[derive(Clone, Debug, PartialEq)]
pub struct StageA {
    /// `REAL` or `NOT_SHOWN`.
    pub phase_is_real: &'static str,
    /// `OPEN` or `SHUT`.
    pub headroom_over_popularity: &'static str,
    pub cells_in_use: u64,
    pub go: bool,
    /// The first condition that failed, in the order of the block.
    pub failed: Option<&'static str>,
}

/// Stage A's decision. `contrasts`: one per held session that has one;
/// `scored`: held sessions with a scored lookup that has a query cell;
/// `pop_near_bp`: one per such session; `lookups_by_cell`: their lookups by
/// query cell. The phase is REAL if the mean contrast is ABOVE_0 by
/// [`verdict2`] (so on at least six untied sessions) and at least half of the
/// scored sessions have a contrast; the headroom is OPEN if its mean is at
/// least [`HEADROOM_FLOOR_BP`] and its interval lies above 0.
pub fn stage_a(
    contrasts: &[f64],
    scored: usize,
    pop_near_bp: &[f64],
    lookups_by_cell: &[u64; CELLS],
) -> StageA {
    let real = !contrasts.is_empty() && contrasts.len() * 2 >= scored && {
        let (_, lo, hi) = boot_mean(contrasts, RESAMPLES, BOOT_SEED);
        verdict2(contrasts, lo, hi) == "ABOVE_0"
    };
    let open = !pop_near_bp.is_empty() && {
        let (mean, lo, _) = boot_mean(pop_near_bp, RESAMPLES, BOOT_SEED);
        mean >= HEADROOM_FLOOR_BP && lo > 0.0
    };
    let cells_in_use = cells_in_use_milli(lookups_by_cell);
    let failed = if !real {
        Some("phase_is_real")
    } else if !open {
        Some("headroom_over_popularity")
    } else if cells_in_use < CELLS_IN_USE_FLOOR_MILLI {
        Some("cells_in_use")
    } else {
        None
    };
    StageA {
        phase_is_real: if real { "REAL" } else { "NOT_SHOWN" },
        headroom_over_popularity: if open { "OPEN" } else { "SHUT" },
        cells_in_use,
        go: failed.is_none(),
        failed,
    }
}

/// The last line. It is never a decision: the draft's contrast is biased by
/// read density (the head comment), so what its rule would read is printed
/// after `NO-DECISION contrast_biased_by_read_density` as `draft_rule GO` or
/// `draft_rule NO-GO <first failed condition>`. Where more than half of the
/// held positives cost more than the budget (PR-MEM-2D's guard) no arm could
/// keep them, the headroom says nothing, and the line says that instead.
pub fn stage_line(a: &StageA, held_positives: u64, over_budget: u64) -> String {
    if over_budget * 2 > held_positives {
        return "stage_a NO-DECISION most_positives_cost_over_budget".to_string();
    }
    let draft = match a.failed {
        None => "GO".to_string(),
        Some(why) => format!("NO-GO {why}"),
    };
    format!("stage_a NO-DECISION contrast_biased_by_read_density draft_rule {draft}")
}

/// What one session's scored lookups add up to.
#[derive(Clone, Debug, Default, PartialEq)]
struct OfSession {
    tally: Tally,
    /// Its lookups that have a query cell, by that cell.
    by_cell: [u64; CELLS],
    /// Its scored lookups with no query cell.
    without_cell: u64,
}

/// One scored lookup: session, request, lookup.
type ScoredLookup<'a> = (usize, usize, Lookup<'a>);

/// The corpus as the lookups read it.
struct Corpus<'a> {
    sessions: &'a [Session],
    tracks: &'a [Track],
    evs: &'a [Ev<'a>],
    cells: &'a [Option<Cell>],
    code: &'a BTreeSet<(String, String)>,
    budget: u64,
}

/// The lookups of session `k`, tallied. A lookup's chance orders are seeded by
/// [`BOOT_SEED`] xor its index among all scored lookups.
fn of_session<'a>(c: &Corpus<'a>, all: &[ScoredLookup<'a>], k: usize) -> OfSession {
    let mut out = OfSession::default();
    for (n, (_, i, l)) in all.iter().enumerate().filter(|(_, l)| l.0 == k) {
        let Some(q) = query_cell(&c.tracks[k], *i) else {
            out.without_cell += 1;
            continue;
        };
        out.by_cell[q.index()] += 1;
        let seen = masks(c.evs, c.cells, l, k, q);
        let kept: Vec<BTreeSet<&str>> = [Arm::Mru, Arm::Pop, Arm::Bm25]
            .iter()
            .map(|arm| {
                let order = rank(*arm, l, c.evs, c.sessions, c.code, k, *i);
                keep(&order, l, c.budget)
            })
            .collect();
        out.tally.add(&tally_lookup(
            l,
            &seen,
            k,
            [&kept[0], &kept[1], &kept[2]],
            c.budget,
            BOOT_SEED ^ n as u64,
        ));
    }
    out
}

/// One line per scored lookup and one per candidate of it, for a reading of
/// why a key does or does not tell files apart (packet WHY-1). Everything on a
/// `C` line but its last two fields is known when the lookup is asked.
///
/// ```text
/// L session name request step own...        the files read so far, latest first
/// C session request step file pop gap places reads y at
/// ```
///
/// `pop`: earlier sessions that read the file. `gap`: how many sessions back
/// the latest of them is. `places`: the step places (bits 0 to 3) it was read
/// at. `reads`: its reads in earlier sessions. `y`: 1 if this session reads it
/// later. `at`: the step ordinal of that first later read, `-` for none.
fn rows(c: &Corpus<'_>, all: &[ScoredLookup<'_>]) -> String {
    let mut out = String::new();
    for (k, i, l) in all {
        let step = c.tracks[*k].step.get(*i).copied().unwrap_or(0);
        let mut own: Vec<&str> = Vec::new();
        for e in c.evs.iter().rev().filter(|e| e.sess == *k && e.req <= *i) {
            if !own.contains(&e.file) {
                own.push(e.file);
            }
        }
        let _ = writeln!(
            out,
            "L\t{k}\t{}\t{i}\t{step}\t{}",
            c.sessions[*k].name,
            own.join("\t")
        );
        // Per candidate: the sessions that read it, its reads, its places.
        let mut seen: BTreeMap<&str, (BTreeSet<usize>, u32, u8)> = BTreeMap::new();
        let mut later: BTreeMap<&str, u32> = BTreeMap::new();
        for (e, cell) in c.evs.iter().zip(c.cells) {
            if !l.cands.contains_key(e.file) {
                continue;
            }
            if e.sess < *k {
                let s = seen.entry(e.file).or_default();
                s.0.insert(e.sess);
                s.1 += 1;
                if let Some(cell) = cell {
                    s.2 |= 1 << cell.step;
                }
            } else if e.sess == *k && e.req > *i {
                let at = c.tracks[*k].step.get(e.req).copied().unwrap_or(0);
                later.entry(e.file).or_insert(at);
            }
        }
        for (f, (by, reads, places)) in &seen {
            let gap = by.last().map_or(0, |s| k - s);
            let at = later.get(f).map_or("-".to_string(), u32::to_string);
            let _ = writeln!(
                out,
                "C\t{k}\t{i}\t{step}\t{f}\t{}\t{gap}\t{places}\t{reads}\t{}\t{at}",
                by.len(),
                u8::from(l.pos.contains(f))
            );
        }
    }
    out
}

/// `n * 10000 / d` as a number of basis points; 0 where `d` is 0.
fn bp(n: f64, d: f64) -> f64 {
    if d > 0.0 {
        n * 10_000.0 / d
    } else {
        0.0
    }
}

fn counts_line(counts: &[u64; CELLS]) -> String {
    counts
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(" ")
}

/// `om-reuse helix0 --sessions DIR --tokenizer DIR --code-repo REPO --code-commit HEX
/// --split FILE [--excluded FILE] [--shell-root ROOT --pin-tree DIR] [--rows FILE]`.
///
/// Loads as `mem2d` loads, with the same left-out rules, and uses its budget:
/// [`BUDGET_WORK`] with `--shell-root`, [`BUDGET_IDS`] without. Prints text
/// lines. Only held sessions enter the pooled tallies and the readings; a
/// development session gets its session line. The read occupancy,
/// `reads_without_cell` and `second_winding_sessions` count every session.
/// `--rows FILE` also writes one line per scored lookup and per candidate.
#[allow(clippy::too_many_lines)]
pub fn cmd_helix0(args: &[String]) -> Result<(), OmError> {
    let excluded: BTreeSet<String> = match opt(args, "--excluded") {
        Some(f) => std::fs::read_to_string(f)
            .map_err(|e| OmError::Refused(format!("om-reuse: {f} ({e})")))?
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect(),
        None => BTreeSet::new(),
    };
    if opt(args, "--code-commit").is_none() {
        return Err(bad("--code-commit HEX: the corpus's pin".into()));
    }
    let (sessions, tracks, code, skipped) =
        load_split_tracked(args, &excluded, opt(args, "--excluded").is_some())?;
    let evs = events(&sessions);
    let cells = read_cells(&sessions, &tracks)?;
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
    let _ = writeln!(
        out,
        "code_commit {} shell_root {} pin_tree {}",
        opt(args, "--code-commit").unwrap_or("-"),
        opt(args, "--shell-root").unwrap_or("-"),
        opt(args, "--pin-tree").unwrap_or("-")
    );
    let _ = writeln!(out, "budget_used {budget}");
    let _ = writeln!(
        out,
        "helix0 steps {STEPS} acts {} cells {CELLS}",
        Act::ALL.len()
    );
    let _ = writeln!(out, "act_order {}", Act::ALL.map(Act::name).join(" "));

    let mut reads_by_cell = [0u64; CELLS];
    for c in cells.iter().flatten() {
        reads_by_cell[c.index()] += 1;
    }
    let _ = writeln!(
        out,
        "reads_without_cell {} of {}",
        cells.iter().filter(|c| c.is_none()).count(),
        cells.len()
    );

    let corpus = Corpus {
        sessions: &sessions,
        tracks: &tracks,
        evs: &evs,
        cells: &cells,
        code: &code,
        budget,
    };
    if let Some(f) = opt(args, "--rows") {
        std::fs::write(f, rows(&corpus, &all))
            .map_err(|e| OmError::Refused(format!("om-reuse: {f} ({e})")))?;
    }
    let ks: Vec<usize> = (0..sessions.len())
        .filter(|k| all.iter().any(|l| l.0 == *k))
        .collect();
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut per: BTreeMap<usize, OfSession> = BTreeMap::new();
    for chunk in ks.chunks(threads) {
        let done: Vec<(usize, OfSession)> = std::thread::scope(|sc| {
            let hs: Vec<_> = chunk
                .iter()
                .map(|&k| {
                    let (corpus, all) = (&corpus, &all);
                    sc.spawn(move || (k, of_session(corpus, all, k)))
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().map_err(|_| bad("a tally thread panicked".into())))
                .collect::<Result<_, _>>()
        })?;
        per.extend(done);
    }

    let held = |k: &usize| sessions[*k].split == Split::Held;
    let mut pooled = Tally::default();
    let mut lookups_by_cell = [0u64; CELLS];
    let (mut held_lookups, mut held_without) = (0u64, 0u64);
    for (k, p) in per.iter().filter(|(k, _)| held(k)) {
        pooled.add(&p.tally);
        for (sum, n) in lookups_by_cell.iter_mut().zip(p.by_cell) {
            *sum += n;
        }
        held_without += p.without_cell;
        held_lookups += all.iter().filter(|l| l.0 == *k).count() as u64;
    }
    let _ = writeln!(
        out,
        "lookups_without_cell {held_without} of {held_lookups} held"
    );
    let _ = writeln!(
        out,
        "second_winding_sessions {}",
        tracks
            .iter()
            .filter(|t| t.step.last().is_some_and(|s| winding(*s) > 0))
            .count()
    );
    let _ = writeln!(out, "occupancy reads {}", counts_line(&reads_by_cell));
    let _ = writeln!(out, "occupancy lookups {}", counts_line(&lookups_by_cell));
    let _ = writeln!(out, "cells_in_use {}", cells_in_use_milli(&lookups_by_cell));

    let (mut contrasts, mut scored_held, mut scored_without_cell) = (Vec::new(), 0usize, 0usize);
    let mut exclusive: [[Vec<f64>; 2]; 3] = Default::default();
    for (k, s) in sessions.iter().enumerate() {
        let t = per.get(&k).map(|p| &p.tally);
        let Some(t) = t.filter(|t| t.lookups > 0) else {
            let scored = all.iter().filter(|l| l.0 == k).count();
            let _ = writeln!(
                out,
                "session {} {} lookups 0 of {scored} scored",
                s.name,
                s.split.name()
            );
            if s.split == Split::Held && scored > 0 {
                scored_without_cell += 1;
            }
            continue;
        };
        let c = contrast_milli(t);
        let pos = t.positives as f64;
        let _ = writeln!(
            out,
            "session {} {} lookups {} positives {} aligned {} contrast {} pop_near_bp {:.0}",
            s.name,
            s.split.name(),
            t.lookups,
            t.positives,
            t.pos_at[0],
            c.map_or("-".to_string(), |c| format!("{c:.1}")),
            bp(t.exclusive_near[1] as f64, pos)
        );
        if s.split != Split::Held {
            continue;
        }
        scored_held += 1;
        contrasts.extend(c);
        for (b, of_base) in exclusive.iter_mut().enumerate() {
            of_base[0].push(bp(t.exclusive_cell[b] as f64, pos));
            of_base[1].push(bp(t.exclusive_near[b] as f64, pos));
        }
    }

    for d in 0..CELLS {
        let _ = writeln!(
            out,
            "offset {} {} T {} U {:.3}",
            d / 4,
            d % 4,
            pooled.pos_at[d],
            pooled.null_at[d]
        );
    }
    let pos = pooled.positives as f64;
    let _ = writeln!(
        out,
        "alpha_bp {:.0} pi_bp {:.0} lift_milli {}",
        bp(pooled.pos_at[0] as f64, pos),
        bp(pooled.null_at[0], pos),
        if pooled.null_at[0] > 0.0 {
            format!(
                "{:.0}",
                1000.0 * pooled.pos_at[0] as f64 / pooled.null_at[0]
            )
        } else {
            "-".to_string()
        }
    );
    let chance = pooled.chance_kept as f64 / CHANCE_ORDERS as f64;
    let _ = writeln!(out, "chance_bp {:.0}", bp(chance, pos));
    for (b, name) in BASES.iter().enumerate() {
        let lift = if chance > 0.0 {
            format!("{:.0}", 1000.0 * pooled.kept[b] as f64 / chance)
        } else {
            "-".to_string()
        };
        let _ = writeln!(out, "lift {name} {lift}");
    }
    for (b, name) in BASES.iter().enumerate() {
        for (w, what) in ["cell", "near"].iter().enumerate() {
            let v = &exclusive[b][w];
            if v.is_empty() {
                let _ = writeln!(out, "exclusive {name} {what} held n=0 -");
                continue;
            }
            let (m, lo, hi) = boot_mean(v, RESAMPLES, BOOT_SEED);
            let _ = writeln!(
                out,
                "exclusive {name} {what} held n={} mean {m:.1}bp ci95 [{lo:.1}, {hi:.1}]",
                v.len()
            );
        }
    }
    if contrasts.is_empty() {
        let _ = writeln!(
            out,
            "contrast held n=0 of {scored_held} ({} held sessions scored) -",
            scored_held + scored_without_cell
        );
    } else {
        let (m, lo, hi) = boot_mean(&contrasts, RESAMPLES, BOOT_SEED);
        let _ = writeln!(
            out,
            "contrast held n={} of {scored_held} ({} held sessions scored) mean {m:.1} ci95 \
             [{lo:.1}, {hi:.1}] {}",
            contrasts.len(),
            scored_held + scored_without_cell,
            verdict2(&contrasts, lo, hi)
        );
    }
    let _ = writeln!(
        out,
        "off_bin_milli {} favoured_degree {}",
        off_bin_milli(&pooled).map_or("-".to_string(), |e| e.to_string()),
        favoured_degree(&pooled)
    );
    let mut gaps = pooled.pass_gaps.clone();
    gaps.sort_unstable();
    match gaps.len() {
        0 => {
            let _ = writeln!(out, "pass_gap -");
        }
        n => {
            let _ = writeln!(
                out,
                "pass_gap median {} p90 {}",
                gaps[(n - 1) / 2],
                gaps[(n * 9).div_ceil(10) - 1]
            );
        }
    }

    // PR-MEM-2D's guard, over every held scored lookup.
    let (mut held_pos, mut held_over) = (0u64, 0u64);
    for (_, _, l) in all.iter().filter(|l| held(&l.0)) {
        held_pos += l.pos.len() as u64;
        held_over += l.pos.iter().filter(|f| l.cands[*f].cost > budget).count() as u64;
    }
    let _ = writeln!(
        out,
        "held_positives {held_pos} cost_over_budget {held_over}"
    );
    let a = stage_a(&contrasts, scored_held, &exclusive[1][1], &lookups_by_cell);
    let _ = writeln!(out, "phase_is_real {}", a.phase_is_real);
    let _ = writeln!(
        out,
        "headroom_over_popularity {}",
        a.headroom_over_popularity
    );
    let _ = writeln!(out, "{}", stage_line(&a, held_pos, held_over));
    print!("{out}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem2x::lookup;
    use crate::reads::{CallNode, ReadEv, Req};

    /// One read of a hand-written session: the file, the act of the call that
    /// read it (`None`: a shell call whose words name no act) and its cost.
    type Read<'a> = (&'a str, Option<Act>, u32);

    /// A session and its track from hand-written requests: the user messages
    /// that open each request, then its reads, one call each. The track is
    /// driven as the loader drives it.
    fn build(name: &str, split: Split, reqs: &[(u32, &[Read<'_>])]) -> (Session, Track) {
        let (mut files, mut calls, mut out) = (Vec::<String>::new(), Vec::new(), Vec::new());
        let mut t = Track::default();
        for (users, reads) in reqs {
            for _ in 0..*users {
                t.user();
            }
            let mut req = Req {
                calls: Vec::new(),
                reads: Vec::new(),
                calls_known: 0,
                text: String::new(),
            };
            for (file, act, cost) in *reads {
                let (tool, script) = match act {
                    Some(Act::Inspect) => ("file_read", ""),
                    Some(Act::Change) => ("shell", "python3 edit.py"),
                    Some(Act::Check) => ("shell", "cargo test"),
                    Some(Act::Review) => ("shell", "git diff"),
                    None => ("shell", "echo x"),
                };
                let n = t.call(tool, script);
                t.result(n, tool == "shell");
                let f = files.iter().position(|x| x == file).unwrap_or_else(|| {
                    files.push((*file).to_string());
                    files.len() - 1
                }) as u32;
                calls.push(CallNode { file: Some(f) });
                req.calls.push(n);
                req.reads.push(ReadEv {
                    call: n,
                    file: f,
                    cost: *cost,
                    text_sha: [0; 32],
                    text: (*file).to_string(),
                    result: None,
                });
            }
            req.calls_known = calls.len() as u32;
            t.end_request();
            out.push(req);
        }
        let s = Session {
            name: name.to_string(),
            split,
            files,
            calls,
            reqs: out,
        };
        (s, t)
    }

    fn split(built: Vec<(Session, Track)>) -> (Vec<Session>, Vec<Track>) {
        built.into_iter().unzip()
    }

    const INSPECT: Option<Act> = Some(Act::Inspect);
    const CHANGE: Option<Act> = Some(Act::Change);
    const CHECK: Option<Act> = Some(Act::Check);
    const REVIEW: Option<Act> = Some(Act::Review);

    #[test]
    fn an_offset_keeps_its_direction_round_the_circle() {
        let read = Cell::new(3, Act::Review);
        let query = Cell::new(0, Act::Inspect);
        // Three places later is one place earlier, on both circles.
        assert_eq!(read.offset_from(query), 15);
        assert_eq!(query.offset_from(read), 5);
        assert_eq!(query.offset_from(query), 0);
        // One place later on the act circle only, and on the step circle only.
        assert_eq!(Cell::new(0, Act::Change).offset_from(query), 1);
        assert_eq!(Cell::new(1, Act::Inspect).offset_from(query), 4);
        assert_eq!(query.offset_from(Cell::new(0, Act::Change)), 3);
        assert_eq!(query.offset_from(Cell::new(1, Act::Inspect)), 12);
        // Every pair lands on the torus, and going there and back is the way home.
        for a in 0..16u32 {
            for b in 0..16u32 {
                let (x, y) = (
                    Cell::new(a / 4, Act::ALL[(a % 4) as usize]),
                    Cell::new(b / 4, Act::ALL[(b % 4) as usize]),
                );
                let (d, back) = (x.offset_from(y), y.offset_from(x));
                assert!(d < CELLS && back < CELLS);
                assert_eq!((d / 4 + back / 4) % 4, 0, "{x:?} {y:?}");
                assert_eq!((d % 4 + back % 4) % 4, 0, "{x:?} {y:?}");
                assert_eq!(d == 0, x == y);
            }
        }
        // The neighbours a degree-4 kernel reaches are the exact cell and one
        // place either way on one circle.
        let near: Vec<usize> = (0..CELLS)
            .filter(|d| {
                let turns = |p: usize| [0, 1, 2, 1][p];
                turns(d / 4) + turns(d % 4) <= 1
            })
            .collect();
        assert_eq!(near, NEAR);
    }

    #[test]
    fn a_cell_is_two_angles_in_whole_turns_and_a_winding() {
        let c = Cell::new(6, Act::Check);
        assert_eq!((c.step, c.act, c.index()), (2, 2, 10));
        assert_eq!(c.phase(), [1 << 31, 1 << 31]);
        assert_eq!(Cell::new(0, Act::Inspect).phase(), [0, 0]);
        assert_eq!(Cell::new(3, Act::Review).phase(), [3 << 30, 3 << 30]);
        // The fifth step is the first place again, one winding on.
        assert_eq!(Cell::new(4, Act::Change), Cell::new(0, Act::Change));
        assert_eq!(
            [0, 3, 4, 7, 8].map(winding),
            [0, 0, 1, 1, 2],
            "the winding is kept beside the angle, not in it"
        );
        assert_eq!(Cell::new(u32::MAX, Act::Inspect).step, 3);
    }

    #[test]
    fn the_cells_follow_the_events_and_a_track_that_does_not_fit_is_refused() {
        let (sessions, tracks) = split(vec![
            build(
                "s0",
                Split::Dev,
                &[
                    (0, &[("a", INSPECT, 10)]),
                    (1, &[("b", CHECK, 10), ("c", None, 10)]),
                    (1, &[("a", REVIEW, 10)]),
                ],
            ),
            build("s1", Split::Held, &[(5, &[("a", CHANGE, 10)])]),
        ]);
        let cells = read_cells(&sessions, &tracks).unwrap();
        let evs = events(&sessions);
        assert_eq!(cells.len(), evs.len());
        assert_eq!(
            cells,
            [
                // Before any user message the step is 0, as after the first.
                Some(Cell { step: 0, act: 0 }),
                Some(Cell { step: 0, act: 2 }),
                None,
                Some(Cell { step: 1, act: 3 }),
                // Five user messages: place 0 of the second winding.
                Some(Cell { step: 0, act: 1 }),
            ]
        );
        assert_eq!(
            evs.iter().map(|e| e.file).collect::<Vec<_>>(),
            ["a", "b", "c", "a", "a"]
        );
        // The query cell of a request is read from the prefix: the last call
        // with an act (the call that read `c` has none).
        assert_eq!(query_cell(&tracks[0], 0), Some(Cell { step: 0, act: 0 }));
        assert_eq!(query_cell(&tracks[0], 1), Some(Cell { step: 0, act: 2 }));
        assert_eq!(query_cell(&tracks[0], 2), Some(Cell { step: 1, act: 3 }));
        assert_eq!(query_cell(&tracks[0], 3), None, "no such request");
        let (none, quiet) = build("s2", Split::Held, &[(1, &[("c", None, 10)])]);
        assert_eq!(query_cell(&quiet, 0), None, "no call with an act yet");
        assert_eq!(read_cells(&[none], &[quiet]).unwrap(), [None]);

        // A track for another session, a missing track, and a track cut short.
        let swapped = [tracks[1].clone(), tracks[0].clone()];
        assert!(read_cells(&sessions, &swapped).is_err());
        assert!(read_cells(&sessions, &tracks[..1]).is_err());
        let mut short = tracks.clone();
        short[0].step.pop();
        assert!(read_cells(&sessions, &short).is_err());
        let mut short = tracks.clone();
        short[1].act.clear();
        let e = format!("{:?}", read_cells(&sessions, &short).unwrap_err());
        assert!(e.contains("s1"), "{e}");
    }

    /// Three sessions. Session 1 asks at request 0 with query cell (0, inspect).
    /// `f` is read at that cell by session 2 and by session 1 itself later;
    /// session 0 read it through a call with `first_act`.
    fn asker(first_act: Option<Act>) -> (Vec<Session>, Vec<Track>) {
        split(vec![
            build(
                "s0",
                Split::Dev,
                &[(1, &[("f", first_act, 10), ("g", INSPECT, 10)])],
            ),
            build(
                "s1",
                Split::Held,
                &[
                    (1, &[("x", INSPECT, 10)]),
                    (0, &[("f", INSPECT, 10), ("g", INSPECT, 10)]),
                ],
            ),
            build("s2", Split::Held, &[(1, &[("f", INSPECT, 10)])]),
        ])
    }

    #[test]
    fn a_mask_holds_only_what_earlier_sessions_read() {
        let (sessions, tracks) = asker(None);
        let evs = events(&sessions);
        let cells = read_cells(&sessions, &tracks).unwrap();
        let l = lookup(&evs, 1, 0).unwrap();
        assert_eq!(l.pos.iter().copied().collect::<Vec<_>>(), ["f", "g"]);
        let q = query_cell(&tracks[1], 0).unwrap();
        assert_eq!(q, Cell { step: 0, act: 0 });
        let seen = masks(&evs, &cells, &l, 1, q);
        // The only reads of `f` at the query's cell are the asker's own later
        // read and a later session's: neither is known at request 0.
        assert_eq!(seen["f"], Seen::default());
        assert_eq!(
            seen["g"],
            Seen {
                mask: 1,
                last_aligned: Some(0)
            }
        );
        // Read earlier at another act, `f` has that offset and still not 0.
        let (sessions, tracks) = asker(CHECK);
        let evs = events(&sessions);
        let cells = read_cells(&sessions, &tracks).unwrap();
        let l = lookup(&evs, 1, 0).unwrap();
        let seen = masks(&evs, &cells, &l, 1, q);
        assert_eq!(
            seen["f"],
            Seen {
                mask: 1 << 2,
                last_aligned: None
            }
        );
        // Asked from session 2, both earlier sessions' reads count, and the
        // latest aligned one is session 1's.
        let l2 = lookup(&evs, 2, 0);
        assert!(l2.is_none(), "session 2 reads nothing after request 0");
        let (mut sessions, mut tracks) = asker(CHECK);
        let (s3, t3) = build(
            "s3",
            Split::Held,
            &[(1, &[("x", INSPECT, 10)]), (0, &[("f", INSPECT, 10)])],
        );
        sessions.push(s3);
        tracks.push(t3);
        let evs = events(&sessions);
        let cells = read_cells(&sessions, &tracks).unwrap();
        let l = lookup(&evs, 3, 0).unwrap();
        let seen = masks(&evs, &cells, &l, 3, q);
        assert_eq!(
            seen["f"],
            Seen {
                mask: 1 | 1 << 2,
                last_aligned: Some(2)
            }
        );
    }

    /// Lookup A: two candidates, one positive, one candidate at the query's
    /// cell. Lookup B: ten candidates, three positives, one at the query's
    /// cell. The other candidates were read at check, two places round.
    fn two_lookups() -> [(Vec<Session>, Vec<Track>); 2] {
        let a = split(vec![
            build(
                "s0",
                Split::Dev,
                &[(1, &[("a", INSPECT, 10), ("b", CHECK, 10)])],
            ),
            build(
                "s1",
                Split::Held,
                &[(1, &[("x", INSPECT, 10)]), (0, &[("a", INSPECT, 10)])],
            ),
        ]);
        let names = ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9"];
        let mut first: Vec<Read<'_>> = names.iter().map(|n| (*n, CHECK, 10)).collect();
        first[0].1 = INSPECT;
        let b = split(vec![
            build("s0", Split::Dev, &[(1, &first)]),
            build(
                "s1",
                Split::Held,
                &[
                    (1, &[("x", INSPECT, 10)]),
                    (
                        0,
                        &[
                            ("c0", INSPECT, 10),
                            ("c1", INSPECT, 10),
                            ("c2", INSPECT, 10),
                        ],
                    ),
                ],
            ),
        ]);
        [a, b]
    }

    /// The tally of session 1's lookup at request 0, with nothing kept by any
    /// baseline.
    fn tally_of(sessions: &[Session], tracks: &[Track], budget: u64, seed: u64) -> Tally {
        let evs = events(sessions);
        let cells = read_cells(sessions, tracks).unwrap();
        let l = lookup(&evs, 1, 0).unwrap();
        let q = query_cell(&tracks[1], 0).unwrap();
        let seen = masks(&evs, &cells, &l, 1, q);
        let none = BTreeSet::new();
        tally_lookup(&l, &seen, 1, [&none, &none, &none], budget, seed)
    }

    #[test]
    fn the_null_is_weighted_by_each_lookups_positives() {
        let [a, b] = two_lookups();
        let (ta, tb) = (
            tally_of(&a.0, &a.1, 1_000, 1),
            tally_of(&b.0, &b.1, 1_000, 2),
        );
        assert_eq!((ta.positives, ta.pos_at[0], ta.pos_at[2]), (1, 1, 0));
        assert_eq!((tb.positives, tb.pos_at[0], tb.pos_at[2]), (3, 1, 2));
        let mut t = Tally::default();
        t.add(&ta);
        t.add(&tb);
        assert_eq!((t.lookups, t.positives), (2, 4));
        assert_eq!((t.pos_at[0], t.pos_at[2]), (2, 2));
        // 1 x 1/2 + 3 x 1/10, not 4 x 2/12.
        assert!((t.null_at[0] - 0.8).abs() < 1e-12, "{}", t.null_at[0]);
        assert!((t.null_at[2] - 3.2).abs() < 1e-12, "{}", t.null_at[2]);
        // Every candidate was read at exactly one offset, so the nulls add up
        // to the positives, as the counts do.
        assert!((t.null_at.iter().sum::<f64>() - 4.0).abs() < 1e-12);
        assert_eq!(t.pos_at.iter().sum::<u64>(), 4);
        assert_eq!(t.pass_gaps, [1, 1]);

        // The readings of that table.
        assert!((contrast_milli(&t).unwrap() - 1875.0).abs() < 1e-9);
        assert_eq!(off_bin_milli(&t), Some(500));
        assert_eq!(favoured_degree(&t), "-", "no one-place neighbour was read");
        let mut flat = t.clone();
        flat.pos_at = [0; CELLS];
        flat.pos_at[0] = 1;
        flat.pos_at[2] = 3;
        flat.null_at[0] = 1.0;
        flat.null_at[2] = 3.0;
        assert_eq!(contrast_milli(&flat), Some(0.0));
        assert_eq!(off_bin_milli(&flat), None, "no separation anywhere");
        let mut bare = t.clone();
        bare.null_at[0] = 0.0;
        assert_eq!(contrast_milli(&bare), None);
        assert_eq!(contrast_milli(&Tally::default()), None);
        assert_eq!(off_bin_milli(&Tally::default()), None);
    }

    #[test]
    fn the_favoured_degree_is_read_from_the_neighbours() {
        // Ten positives of a hundred candidates' worth of null, by hand.
        let table = |t0: u64, t1: u64| {
            let mut t = Tally {
                positives: 10,
                ..Tally::default()
            };
            t.pos_at[0] = t0;
            t.pos_at[1] = t1;
            t.null_at[0] = 2.0;
            t.null_at[1] = 2.0;
            t
        };
        // The neighbour is as telling as the cell: nearly popularity.
        assert_eq!(favoured_degree(&table(6, 6)), "flat");
        // A quarter as telling: r* = 1/4, degree 2.
        assert_eq!(favoured_degree(&table(6, 3)), "2");
        // The neighbour holds fewer positives than chance: the exact cell.
        assert_eq!(favoured_degree(&table(6, 1)), "hash");
        // The cell itself is no better than chance: nothing to compare with.
        assert_eq!(favoured_degree(&table(2, 6)), "-");
    }

    #[test]
    fn exclusive_headroom_leaves_out_what_the_baseline_kept() {
        let (sessions, tracks) = asker(INSPECT);
        let evs = events(&sessions);
        let cells = read_cells(&sessions, &tracks).unwrap();
        let l = lookup(&evs, 1, 0).unwrap();
        let q = query_cell(&tracks[1], 0).unwrap();
        let seen = masks(&evs, &cells, &l, 1, q);
        assert_eq!((seen["f"].mask, seen["g"].mask), (1, 1), "both aligned");
        let (one, none, both): (BTreeSet<&str>, BTreeSet<&str>, BTreeSet<&str>) = (
            ["g"].into_iter().collect(),
            BTreeSet::new(),
            ["f", "g"].into_iter().collect(),
        );
        let t = tally_lookup(&l, &seen, 1, [&one, &none, &both], 1_000, 7);
        assert_eq!(t.kept, [1, 0, 2]);
        assert_eq!(t.exclusive_cell, [1, 2, 0]);
        assert_eq!(t.exclusive_near, [1, 2, 0]);
        assert_eq!(t.pos_at[0], 2, "what the phase covers is not what it adds");

        // A positive one place away on one circle is near and not at the cell;
        // one a place away on both circles is neither.
        let mut moved = seen.clone();
        moved.insert(
            "f",
            Seen {
                mask: 1 << 4,
                last_aligned: None,
            },
        );
        let t = tally_lookup(&l, &moved, 1, [&one, &none, &both], 1_000, 7);
        assert_eq!(t.exclusive_cell, [0, 1, 0]);
        assert_eq!(t.exclusive_near, [1, 2, 0]);
        assert_eq!(t.pass_gaps, [1], "only the aligned positive has a pass gap");
        moved.insert(
            "f",
            Seen {
                mask: 1 << 5 | 1 << 2,
                last_aligned: None,
            },
        );
        let t = tally_lookup(&l, &moved, 1, [&one, &none, &both], 1_000, 7);
        assert_eq!(t.exclusive_cell, [0, 1, 0]);
        assert_eq!(t.exclusive_near, [0, 1, 0]);
    }

    #[test]
    fn chance_replays_and_is_whole_when_everything_fits() {
        let [_, b] = two_lookups();
        // Ten candidates of cost 10: a budget of 100 keeps every order whole.
        let whole = tally_of(&b.0, &b.1, 100, 5);
        assert_eq!(whole.chance_kept, CHANCE_ORDERS * 3);
        // A budget of 30 keeps three of ten, in a seeded order.
        let part = tally_of(&b.0, &b.1, 30, 5);
        assert!(part.chance_kept > 0 && part.chance_kept < CHANCE_ORDERS * 3);
        assert_eq!(part, tally_of(&b.0, &b.1, 30, 5));
        assert_ne!(part.chance_kept, tally_of(&b.0, &b.1, 30, 6).chance_kept);
        // Nothing fits: nothing is kept by chance either.
        assert_eq!(tally_of(&b.0, &b.1, 9, 5).chance_kept, 0);
    }

    #[test]
    fn the_cells_in_use_are_counted_in_integers() {
        let mut c = [0u64; CELLS];
        assert_eq!(cells_in_use_milli(&c), 0);
        c[5] = 7;
        assert_eq!(cells_in_use_milli(&c), 1_000);
        c[9] = 7;
        assert_eq!(cells_in_use_milli(&c), 2_000);
        assert_eq!(cells_in_use_milli(&[3; CELLS]), 16_000);
        let mut c = [0u64; CELLS];
        (c[0], c[1]) = (3, 1);
        assert_eq!(cells_in_use_milli(&c), 1_600);
        assert_eq!(cells_in_use_milli(&[u64::MAX; CELLS]), 16_000);
    }

    #[test]
    fn stage_a_is_read_at_each_threshold() {
        let two = {
            let mut c = [0u64; CELLS];
            (c[0], c[6]) = (40, 40);
            c
        };
        let six = [900.0, 800.0, 700.0, 600.0, 500.0, 400.0];
        let open = [500.0; 6];
        let go = stage_a(&six, 12, &open, &two);
        assert_eq!(
            go,
            StageA {
                phase_is_real: "REAL",
                headroom_over_popularity: "OPEN",
                cells_in_use: 2_000,
                go: true,
                failed: None
            }
        );
        // The contrast: half of the scored sessions must have one.
        assert_eq!(stage_a(&six, 11, &open, &two).phase_is_real, "REAL");
        let a = stage_a(&six, 13, &open, &two);
        assert_eq!((a.phase_is_real, a.go), ("NOT_SHOWN", false));
        assert_eq!(a.failed, Some("phase_is_real"));
        // Five untied contrasts are not shown whatever their size, and none at all.
        let five = [9e6, 9e6, 9e6, 9e6, 9e6, 0.0];
        assert_eq!(stage_a(&five, 6, &open, &two).phase_is_real, "NOT_SHOWN");
        assert_eq!(stage_a(&[], 0, &open, &two).phase_is_real, "NOT_SHOWN");
        // A contrast whose interval reaches 0 or lies below it is not shown.
        let mixed = [900.0, -900.0, 800.0, -800.0, 10.0, -10.0];
        assert_eq!(stage_a(&mixed, 6, &open, &two).phase_is_real, "NOT_SHOWN");
        let below = [-900.0, -800.0, -700.0, -600.0, -500.0, -400.0];
        assert_eq!(stage_a(&below, 6, &open, &two).phase_is_real, "NOT_SHOWN");

        // The headroom: the mean at the floor is open, just under is shut.
        let a = stage_a(&six, 12, &[499.9; 6], &two);
        assert_eq!((a.headroom_over_popularity, a.go), ("SHUT", false));
        assert_eq!(a.failed, Some("headroom_over_popularity"));
        assert_eq!(
            stage_a(&six, 12, &[500.1; 6], &two).headroom_over_popularity,
            "OPEN"
        );
        // A mean at the floor that rests on one session has an interval that
        // reaches 0.
        let one = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0];
        assert_eq!(
            stage_a(&six, 12, &one, &two).headroom_over_popularity,
            "SHUT"
        );
        assert_eq!(
            stage_a(&six, 12, &[], &two).headroom_over_popularity,
            "SHUT"
        );

        // The cells in use: two equal cells are at the floor.
        let mut under = two;
        under[0] = 41;
        let a = stage_a(&six, 12, &open, &under);
        assert_eq!((a.cells_in_use, a.go), (1_999, false));
        assert_eq!(a.failed, Some("cells_in_use"));
        let mut over = two;
        over[9] = 1;
        assert!(stage_a(&six, 12, &open, &over).go);

        // The first condition that failed is named, in the block's order.
        let a = stage_a(&five, 6, &[0.0; 6], &under);
        assert_eq!(a.failed, Some("phase_is_real"));
        let a = stage_a(&six, 12, &[0.0; 6], &under);
        assert_eq!(a.failed, Some("headroom_over_popularity"));

        // The last line, and the guard that withholds it.
        assert_eq!(
            stage_line(&go, 100, 50),
            "stage_a NO-DECISION contrast_biased_by_read_density draft_rule GO"
        );
        assert_eq!(
            stage_line(&go, 100, 51),
            "stage_a NO-DECISION most_positives_cost_over_budget"
        );
        assert_eq!(
            stage_line(&a, 100, 0),
            "stage_a NO-DECISION contrast_biased_by_read_density draft_rule NO-GO \
             headroom_over_popularity"
        );
    }

    #[test]
    fn a_sessions_lookups_add_up_and_one_without_a_cell_is_counted() {
        // Session 1 asks twice: at request 0 its only call so far has no act,
        // so that lookup has no query cell; at request 1 it has one.
        let (sessions, tracks) = split(vec![
            build(
                "s0",
                Split::Dev,
                &[(1, &[("a", CHECK, 10), ("b", CHECK, 10), ("c", INSPECT, 10)])],
            ),
            build(
                "s1",
                Split::Held,
                &[
                    (1, &[("x", None, 10)]),
                    (0, &[("y", CHECK, 10)]),
                    (0, &[("a", CHECK, 10), ("c", CHECK, 10)]),
                ],
            ),
        ]);
        let evs = events(&sessions);
        let cells = read_cells(&sessions, &tracks).unwrap();
        let all: Vec<ScoredLookup<'_>> = (0..3)
            .filter_map(|i| lookup(&evs, 1, i).map(|l| (1, i, l)))
            .collect();
        assert_eq!(all.len(), 2);
        let code = BTreeSet::new();
        let corpus = |budget| Corpus {
            sessions: &sessions,
            tracks: &tracks,
            evs: &evs,
            cells: &cells,
            code: &code,
            budget,
        };
        let p = of_session(&corpus(20), &all, 1);
        assert_eq!(p.without_cell, 1);
        assert_eq!(p.by_cell[Cell::new(0, Act::Check).index()], 1);
        assert_eq!(p.by_cell.iter().sum::<u64>(), 1);
        let t = &p.tally;
        assert_eq!((t.lookups, t.positives), (1, 2));
        // `a` was read at the query's cell, `c` two acts back (inspect from check).
        assert_eq!((t.pos_at[0], t.pos_at[2]), (1, 1));
        assert!((t.null_at[0] - 2.0 * 2.0 / 3.0).abs() < 1e-12);
        // Two of three candidates fit. Popularity ties, so its order is by the
        // latest read and then the path: `a` and `b` are kept and `c` is not.
        assert_eq!(t.kept[1], 1);
        assert_eq!(
            t.exclusive_cell[1], 0,
            "the aligned positive is kept by POP"
        );
        // With room for one, POP keeps `a` alone; with room for none, the
        // aligned positive is all headroom.
        assert_eq!(of_session(&corpus(10), &all, 1).tally.kept[1], 1);
        let none = of_session(&corpus(5), &all, 1).tally;
        assert_eq!((none.kept, none.exclusive_cell), ([0; 3], [1; 3]));
        // Another session has no lookups here.
        assert_eq!(of_session(&corpus(20), &all, 0), OfSession::default());
    }
}
