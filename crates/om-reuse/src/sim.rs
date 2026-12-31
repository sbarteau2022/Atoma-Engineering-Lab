//! The PR-MEM-1 simulator: the precondition G-MEM-4 (ORACLE headroom over
//! H0) and the power analysis, on the recorded corpus. The block allows
//! simulation for the precondition only; the arms' verdict is the live run.
//!
//! Provenance: written in this repository (packet DAG-3); arm S0 follows
//! the owner's M6 R2 rule (see [`crate::s0`]), the pressure and headroom
//! rules are the owner's M6 R2 §5.
//!
//! **Workload.** Every session of the corpus (or a split), its requests in
//! recorded order. A seed fixes the order sessions start in and the gaps
//! between their starts (uniform in `0..=2 × mean`). A request is ready when
//! its session's previous request finished and the recorded tool time
//! passed; it is served FCFS on `slots` running sequences and lasts
//! `prompt ids × prefill_us + reply ids × decode_us`, the full prefill
//! whatever an arm reuses, so the event order is the same for every arm and
//! an arm's only effect is what it recomputes. No batching speed-up is
//! modelled (caveat (4) of the engine's M6 round 2 stands).
//!
//! **Cache.** One `om_dag::Dag` per arm, chunk 64 (the MLX path's planned
//! prefill chunk, `mlx.rs`). A request at its start reuses what the served
//! lookup would (`om-sched` `TypedIndex::lookup`): its reusable spans whole,
//! then the longest held shared start of the next span, cut down to a chunk
//! edge below the prompt's last id. It recomputes the rest, inserts its
//! prompt, holds its path while it runs, and the DAG is evicted, leaves
//! first, to the capacity less the ids of the replies being decoded. When
//! the held paths alone exceed that, nothing is evicted below them and the
//! event is counted (`over`, the same for every arm).
//!
//! **Arms** (ONE_MIND PR-MEM-1). H0 = `Policy::Lru`. S0 = [`crate::s0`],
//! a request counting as at the server from the moment it is ready. R1 =
//! (rho_s + rho_x) × P(reuse | kind) × C, lowest first. V1 = the served
//! `Policy::Value`. ORACLE = the leaf whose next use by any later request is
//! furthest (never-used first), the M6 ORACLE-leaf: a greedy leaf-first
//! bound, not a proven optimum. INF = no eviction, the compulsory floor.
//!
//! **Pressure.** At every event, demand = the distinct ids (by span
//! identity) of the latest prompt of every live session plus the replies
//! being decoded; a session is live while a request of it is ready or running,
//! or for 120 s after its last finished one (the M6 gate's window). Pressure = peak demand /
//! capacity, valid in 1.5..=4.0.

use crate::corpus::{read_text, Corpus, Split};
use crate::s0::S0;
use crate::stats::{boot_median, Mix};
use crate::{number, opt};
use om_dag::{path_of, Dag, Node, PathSpan, Policy};
use om_ir::text::SpanId;
use om_ir::OmError;
use std::collections::{BTreeMap, BTreeSet};

pub const CHUNK: u32 = 64;
const LIVE_WINDOW_MS: u64 = 120_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Arm {
    H0,
    S0,
    R1,
    V1,
    Oracle,
    Inf,
}

impl Arm {
    pub fn name(self) -> &'static str {
        match self {
            Arm::H0 => "H0",
            Arm::S0 => "S0",
            Arm::R1 => "R1",
            Arm::V1 => "V1",
            Arm::Oracle => "ORACLE",
            Arm::Inf => "INF",
        }
    }
    pub const ALL: [Arm; 6] = [Arm::H0, Arm::S0, Arm::R1, Arm::V1, Arm::Oracle, Arm::Inf];
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub capacity_ids: u64,
    pub prefill_us: u64,
    pub decode_us: u64,
    pub mean_gap_ms: u64,
    pub slots: u32,
}

/// One request of the prepared workload.
struct Req {
    path: Vec<PathSpan>,
    len: u32,
    reply: u32,
    /// The reply answered: it called no tool, or only `yield_turn` or
    /// `finish` (the harness's way to answer a question).
    answer: bool,
    think_ms: u64,
}

/// The corpus with every path computed once.
pub struct Work<'a> {
    corpus: &'a Corpus,
    sessions: Vec<usize>,
    reqs: Vec<Vec<Req>>,
}

impl<'a> Work<'a> {
    pub fn new(corpus: &'a Corpus, split: Option<Split>) -> Result<Self, OmError> {
        let sessions: Vec<usize> = (0..corpus.sessions.len())
            .filter(|&i| split.is_none_or(|s| corpus.sessions[i].split == s))
            .collect();
        let mut reqs = Vec::new();
        for &i in &sessions {
            let s = &corpus.sessions[i];
            let mut v = Vec::new();
            for r in &s.requests {
                v.push(Req {
                    path: path_of(&r.spans, &r.ids, b"")?,
                    len: r.ids.len() as u32,
                    reply: r.reply_len,
                    answer: r
                        .calls
                        .iter()
                        .all(|c| c.name == "yield_turn" || c.name == "finish"),
                    think_ms: r.think_ms,
                });
            }
            reqs.push(v);
        }
        Ok(Work {
            corpus,
            sessions,
            reqs,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Ev {
    // At one instant: finishes free their slot first, then requests become
    // ready, then they start.
    Finish,
    Ready,
    Arrive,
}

/// The policy-independent schedule of one seed: (time, kind, session,
/// request). `Ready` is when the request could start, `Arrive` when a slot
/// takes it (FCFS over `slots` running sequences, the MLX path's default
/// width): its lookup, prefill and insert happen then.
fn schedule(w: &Work, p: &Params, seed: u64) -> Vec<(u64, Ev, usize, usize)> {
    let n = w.reqs.len();
    let mut g = Mix(seed);
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = g.below(i as u64 + 1) as usize;
        order.swap(i, j);
    }
    let mut ready: BTreeSet<(u64, usize, usize)> = BTreeSet::new();
    let mut t = 0u64;
    for &s in &order {
        ready.insert((t, s, 0));
        t += g.below(2 * p.mean_gap_ms + 1);
    }
    let mut free: Vec<u64> = vec![0; p.slots as usize];
    let mut ev = Vec::new();
    while let Some((at, s, j)) = ready.pop_first() {
        let r = &w.reqs[s][j];
        let service = (u64::from(r.len) * p.prefill_us + u64::from(r.reply) * p.decode_us) / 1000;
        let k = (0..free.len())
            .min_by_key(|&k| (free[k], k))
            .expect("a slot");
        let start = at.max(free[k]);
        let end = start + service.max(1);
        free[k] = end;
        ev.push((at, Ev::Ready, s, j));
        ev.push((start, Ev::Arrive, s, j));
        ev.push((end, Ev::Finish, s, j));
        if j + 1 < w.reqs[s].len() {
            ready.insert((end + r.think_ms, s, j + 1));
        }
    }
    ev.sort();
    ev
}

/// Peak live demand of a schedule, in ids.
fn peak_demand(w: &Work, ev: &[(u64, Ev, usize, usize)]) -> u64 {
    let n = w.reqs.len();
    let mut latest: Vec<Option<usize>> = vec![None; n];
    let mut running = vec![false; n];
    let mut waiting = vec![false; n];
    let mut done_at: Vec<Option<u64>> = vec![None; n];
    let mut peak = 0;
    for &(t, kind, s, j) in ev {
        match kind {
            Ev::Ready => {
                latest[s] = Some(j);
                waiting[s] = true;
            }
            Ev::Arrive => {
                waiting[s] = false;
                running[s] = true;
            }
            Ev::Finish => {
                running[s] = false;
                done_at[s] = Some(t);
            }
        }
        let mut seen: BTreeSet<SpanId> = BTreeSet::new();
        let mut d = 0u64;
        for s in 0..n {
            let live =
                running[s] || waiting[s] || done_at[s].is_some_and(|f| t <= f + LIVE_WINDOW_MS);
            let Some(j) = latest[s] else { continue };
            if !live {
                continue;
            }
            let r = &w.reqs[s][j];
            let mut prev = 0u32;
            for p in &r.path {
                if seen.insert(p.id) {
                    d += u64::from(p.end - prev);
                }
                prev = p.end;
            }
            if running[s] {
                d += u64::from(r.reply);
            }
        }
        peak = peak.max(d);
    }
    peak
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub recompute: u64,
    pub prompt: u64,
    pub over: u64,
}

/// Precomputes, for the ORACLE arm, the arrival indices at which each node
/// (by span id) is touched by a request's path.
fn oracle_touches(w: &Work, ev: &[(u64, Ev, usize, usize)]) -> BTreeMap<SpanId, Vec<u32>> {
    let mut touches: BTreeMap<SpanId, Vec<u32>> = BTreeMap::new();
    let mut k = 0u32;
    for &(_, kind, s, j) in ev {
        if kind == Ev::Arrive {
            for q in &w.reqs[s][j].path {
                touches.entry(q.id).or_default().push(k);
            }
            k += 1;
        }
    }
    touches
}

/// Handles a `Ready` event: the session becomes visible to session-aware arms.
fn on_ready(s0: &mut S0, s: usize, t: u64) {
    s0.arrive(s, t);
}

/// Handles a `Finish` event: unpin the request's path, free its reply ids,
/// and record the finish with the session-aware state.
fn on_finish(
    dag: &mut Dag,
    r: &Req,
    running_reply: &mut u64,
    s0: &mut S0,
    s: usize,
    t: u64,
) -> Result<(), OmError> {
    dag.unpin(&r.path.iter().map(|q| q.id).collect::<Vec<_>>())?;
    *running_reply -= u64::from(r.reply);
    s0.finish(s, t, r.answer);
    Ok(())
}

/// Computes the reusable prefix for an arriving request, updates the outcome
/// counters, records the reuse in the DAG and updates node ownership for
/// cross-session hits.
fn compute_reuse(
    dag: &mut Dag,
    w: &Work,
    s: usize,
    j: usize,
    r: &Req,
    owner: &mut BTreeMap<SpanId, (usize, u64, u64)>,
    out: &mut Outcome,
) -> Result<(), OmError> {
    let hit = dag.lookup(&r.path)?;
    let mut shared = if hit.reusable > 0 {
        r.path[hit.reusable - 1].end
    } else {
        0
    };
    if let Some(sp) = w.corpus.sessions[w.sessions[s]].requests[j]
        .spans
        .get(hit.reusable)
    {
        let parent = hit.reusable.checked_sub(1).map(|i| r.path[i].id);
        let ids = &w.corpus.sessions[w.sessions[s]].requests[j].ids;
        if let Some(&(_, end)) = dag.shared_starts(parent, sp, ids, b"")?.first() {
            shared = shared.max(end);
        }
    }
    let limit = shared.min(r.len.saturating_sub(1));
    let reused = limit / CHUNK * CHUNK;
    out.recompute += u64::from(r.len - reused);
    out.prompt += u64::from(r.len);
    let count = r
        .path
        .iter()
        .take_while(|q| q.end <= reused)
        .count()
        .min(hit.reusable);
    if count > 0 {
        dag.record_reuse(&r.path, count)?;
        // M6: a hit by another session is a cross hit, and the
        // hitter becomes the owner.
        for q in &r.path[..count] {
            if let Some(o) = owner.get_mut(&q.id) {
                if o.0 != s {
                    o.2 += 1;
                }
                o.0 = s;
            }
        }
    }
    Ok(())
}

/// Inserts the request's prompt into the DAG, records node ownership, and
/// pins the request's path while it runs.
fn insert_prompt_and_pin(
    dag: &mut Dag,
    w: &Work,
    s: usize,
    j: usize,
    r: &Req,
    owner: &mut BTreeMap<SpanId, (usize, u64, u64)>,
    t: u64,
) -> Result<(), OmError> {
    let spans = &w.corpus.sessions[w.sessions[s]].requests[j].spans;
    let ids = &w.corpus.sessions[w.sessions[s]].requests[j].ids;
    dag.insert_prompt(spans, ids, b"")?;
    for q in &r.path {
        owner.entry(q.id).or_insert((s, t, 0));
    }
    dag.pin(&r.path.iter().map(|q| q.id).collect::<Vec<_>>())?;
    Ok(())
}

/// R1's value density of a node, as a fraction: (rho_s + rho_x) x
/// (reused + 1) / (seen + 2) of its kind x (32,768 + start).
fn density(rate: u128, x: u64, age: u64, (seen, reused): (u64, u64), start: u32) -> (u128, u128) {
    let c = 32_768 + u128::from(start);
    let num = u128::from(reused + 1) * c;
    let den = u128::from(seen + 2);
    let rx = u128::from(x) * 1_000_000_000 / u128::from(age + 10_000);
    ((rate + rx) * num, den)
}

/// Evicts, for the given arm, down to `ceiling` ids and returns the evicted
/// node ids.
#[allow(clippy::too_many_arguments)]
fn evict_arm(
    arm: Arm,
    dag: &mut Dag,
    ceiling: u64,
    s0: &mut S0,
    t: u64,
    s: usize,
    owner: &BTreeMap<SpanId, (usize, u64, u64)>,
    touches: &BTreeMap<SpanId, Vec<u32>>,
    arrival: u32,
) -> Result<Vec<SpanId>, OmError> {
    match arm {
        Arm::H0 => dag.evict(Policy::Lru, ceiling),
        Arm::V1 => dag.evict(Policy::Value, ceiling),
        Arm::R1 => {
            s0.expire(t);
            let kinds: Vec<(u64, u64)> = om_ir::text::SpanKind::ALL
                .iter()
                .map(|&k| dag.kind_counts(k))
                .collect();
            // Lowest value density first (M6 R1 evicts the
            // lowest density; its blocks were equal, spans are
            // not): (rho_s + rho_x) x P(reuse | kind) x
            // (32,768 + start), the recompute per id at the
            // span's depth.
            let value = |n: &Node| {
                let (o, birth, x) = owner.get(&n.id).copied().unwrap_or((s, t, 0));
                let age = t.saturating_sub(birth);
                let kind = kinds[n.kind.index() as usize];
                density(s0.rate(o, t), x, age, kind, n.start)
            };
            dag.evict_by(ceiling, |a, b| {
                let (va, da) = value(a);
                let (vb, db) = value(b);
                let l = va.checked_mul(db);
                let r = vb.checked_mul(da);
                // Bounded far below 2^128 (rates under 10^8,
                // counts under 10^4, depth under 10^6).
                l.expect("om-reuse: R1 value overflow")
                    .cmp(&r.expect("om-reuse: R1 value overflow"))
                    .then(a.last_use.cmp(&b.last_use))
            })
        }
        Arm::S0 => {
            s0.expire(t);
            let key = |n: &Node| -> u64 {
                let (o, birth, x) = owner.get(&n.id).copied().unwrap_or((s, t, 0));
                s0.e_next(o, t).min(S0::tau_x(t, birth, x))
            };
            dag.evict_by(ceiling, |a, b| {
                key(b).cmp(&key(a)).then(a.last_use.cmp(&b.last_use))
            })
        }
        Arm::Oracle => {
            let next = |n: &Node| -> u32 {
                touches.get(&n.id).map_or(u32::MAX, |v| {
                    let i = v.partition_point(|&x| x <= arrival);
                    v.get(i).copied().unwrap_or(u32::MAX)
                })
            };
            dag.evict_by(ceiling, |a, b| {
                next(b).cmp(&next(a)).then(a.last_use.cmp(&b.last_use))
            })
        }
        Arm::Inf => unreachable!(),
    }
}

/// Replays one schedule through one arm.
fn replay(
    w: &Work,
    p: &Params,
    ev: &[(u64, Ev, usize, usize)],
    arm: Arm,
) -> Result<Outcome, OmError> {
    let mut dag = Dag::new();
    let mut out = Outcome::default();
    let n = w.reqs.len();
    let mut s0 = S0::new(n);
    // Node owner and birth (ms), and hits by other sessions.
    let mut owner: BTreeMap<SpanId, (usize, u64, u64)> = BTreeMap::new();
    let mut running_reply = 0u64;
    // ORACLE: for each node, the arrival indices whose path holds it.
    let mut touches: BTreeMap<SpanId, Vec<u32>> = BTreeMap::new();
    if arm == Arm::Oracle {
        touches = oracle_touches(w, ev);
    }
    let mut arrival = 0u32;
    for &(t, kind, s, j) in ev {
        let r = &w.reqs[s][j];
        match kind {
            // The request is at the server from here on: the session-aware
            // arms see it (a queued request is not an idle session).
            Ev::Ready => on_ready(&mut s0, s, t),
            Ev::Finish => {
                on_finish(&mut dag, r, &mut running_reply, &mut s0, s, t)?;
            }
            Ev::Arrive => {
                compute_reuse(&mut dag, w, s, j, r, &mut owner, &mut out)?;
                insert_prompt_and_pin(&mut dag, w, s, j, r, &mut owner, t)?;
                running_reply += u64::from(r.reply);
                if arm != Arm::Inf {
                    let mut ceiling = p.capacity_ids.saturating_sub(running_reply);
                    let floor = dag.floor_ids();
                    if floor > ceiling {
                        out.over += 1;
                        ceiling = floor;
                    }
                    let gone = evict_arm(
                        arm, &mut dag, ceiling, &mut s0, t, s, &owner, &touches, arrival,
                    )?;
                    for id in gone {
                        owner.remove(&id);
                    }
                }
                arrival += 1;
            }
        }
    }
    Ok(out)
}

/// One seed: the pressure and every arm's outcome.
pub fn run_seed(
    w: &Work,
    p: &Params,
    seed: u64,
    arms: &[Arm],
) -> Result<(f64, Vec<Outcome>), OmError> {
    let ev = schedule(w, p, seed);
    let pressure = peak_demand(w, &ev) as f64 / p.capacity_ids as f64;
    let mut v = Vec::new();
    for &a in arms {
        v.push(replay(w, p, &ev, a)?);
    }
    Ok((pressure, v))
}

/// The most a time of the schedule may be, per id in microseconds and between
/// arrivals in milliseconds, so that the sums fit their numbers.
const MOST_TIME: u64 = 1_000_000_000;

/// Gap of X against Y in basis points: (R_Y − R_X) / R_Y × 10^4.
fn gap_bp(x: u64, y: u64) -> i64 {
    if y == 0 {
        return 0;
    }
    ((y as i128 - x as i128) * 10_000 / y as i128) as i64
}

/// The calibration seeds the author used before the freeze; a decision seed
/// never equals one (the owner's collision rule, M6 `seeds_from_hash`).
pub const CALIBRATION_SEEDS: [u64; 10] =
    [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010];

/// Ten decision seeds from a full commit id (this repository's are 64-hex-digit
/// SHA-256 ids; a 40-digit SHA-1 id also works): seed i is the decimal value
/// of the i-th of the first ten groups of four hex digits, left to right; one that
/// equals a calibration seed or an earlier decision seed has 65,536 added
/// until it does not (PREREG_R2 §4, `m6_r2_sim.rs` `seeds_from_hash`).
pub fn seeds_from_commit(hash: &str) -> Result<Vec<u64>, OmError> {
    if !matches!(hash.len(), 40 | 64) || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(OmError::Refused(format!(
            "om-reuse mem1: --seeds-from-commit wants a full commit id (40 or 64 hex digits), got {hash}"
        )));
    }
    let mut out: Vec<u64> = Vec::new();
    for i in 0..10 {
        let mut s = u64::from_str_radix(&hash[i * 4..i * 4 + 4], 16)
            .map_err(|_| OmError::Refused("om-reuse mem1: hash".into()))?;
        while CALIBRATION_SEEDS.contains(&s) || out.contains(&s) {
            s += 65_536;
        }
        out.push(s);
    }
    Ok(out)
}

/// The G-MEM-4 verdict: INVALID if any seed's pressure is outside
/// [1.5, 4.0] (nothing is re-parameterised); else, on the integer gaps of
/// ORACLE vs H0 in bp (truncated toward zero, as printed), GO iff (a) the
/// median ≥ 500, (b) every gap > 0, and (c) max − min ≤ median; else NO-GO.
/// The median of an even count is the floor of the mean of the middle two.
pub fn verdict(table: &[(u64, f64, Vec<Outcome>)], ih: usize, io: usize) -> String {
    if let Some((seed, pr, _)) = table.iter().find(|(_, p, _)| !(1.5..=4.0).contains(p)) {
        return format!("verdict INVALID: seed {seed} pressure {pr:.3} is outside [1.5, 4.0]");
    }
    // Integer gaps, as printed and as M6's `criteria`: (a) median ≥ 500,
    // (b) every gap > 0, (c) max − min ≤ median.
    let mut g: Vec<i64> = table
        .iter()
        .map(|(_, _, v)| gap_bp(v[io].recompute, v[ih].recompute))
        .collect();
    g.sort_unstable();
    let n = g.len();
    let m = if n % 2 == 1 {
        g[n / 2]
    } else {
        (g[n / 2 - 1] + g[n / 2]).div_euclid(2)
    };
    let (min, max) = (g[0], g[n - 1]);
    let a = m >= 500;
    let b = g.iter().all(|&x| x > 0);
    let c = m > 0 && max - min <= m;
    format!(
        "verdict {}: median {m} bp (a {a}), every seed above 0 (b {b}), max - min {} (c {c})",
        if a && b && c { "GO" } else { "NO-GO" },
        max - min
    )
}

type Mem1Inputs = (String, Corpus, Option<Split>, Params, Vec<u64>, Vec<Arm>);

pub fn parse_mem1_args(args: &[String]) -> Result<Mem1Inputs, OmError> {
    let path = opt(args, "--corpus")
        .ok_or_else(|| OmError::Refused("om-reuse mem1: --corpus is required".into()))?;
    let text = read_text(path)?;
    let corpus = Corpus::parse(&text)?;
    let split = match opt(args, "--split").unwrap_or("all") {
        "dev" => Some(Split::Dev),
        "held" => Some(Split::Held),
        "all" => None,
        s => return Err(OmError::Refused(format!("om-reuse mem1: --split {s}"))),
    };
    let p = Params {
        capacity_ids: number(args, "--capacity", 1..=u64::MAX)?.unwrap_or(131_072),
        prefill_us: number(args, "--prefill-us", 0..=MOST_TIME)?.unwrap_or(1_040),
        decode_us: number(args, "--decode-us", 0..=MOST_TIME)?.unwrap_or(20_000),
        mean_gap_ms: number(args, "--mean-gap-ms", 0..=MOST_TIME)?.unwrap_or(15_000),
        slots: u32::try_from(number(args, "--slots", 1..=65_536)?.unwrap_or(4))
            .map_err(|_| OmError::Refused("om-reuse mem1: --slots".into()))?,
    };
    if !corpus
        .sessions
        .iter()
        .any(|s| split.is_none_or(|x| s.split == x))
    {
        return Err(OmError::Refused(
            "om-reuse mem1: the corpus has no session of that split".into(),
        ));
    }
    let seeds: Vec<u64> =
        match (opt(args, "--seeds-from-commit"), opt(args, "--seeds")) {
            (Some(h), None) => seeds_from_commit(h)?,
            (None, Some(list)) => list
                .split(',')
                .map(|s| {
                    s.parse()
                        .map_err(|_| OmError::Refused(format!("om-reuse mem1: seed {s}")))
                })
                .collect::<Result<_, _>>()?,
            _ => return Err(OmError::Refused(
                "om-reuse mem1: give exactly one of --seeds-from-commit HASH and --seeds A,B,..."
                    .into(),
            )),
        };
    let arms: Vec<Arm> = opt(args, "--arms")
        .unwrap_or("H0,S0,R1,V1,ORACLE,INF")
        .split(',')
        .map(|a| {
            Arm::ALL
                .iter()
                .copied()
                .find(|x| x.name() == a)
                .ok_or_else(|| OmError::Refused(format!("om-reuse mem1: arm {a}")))
        })
        .collect::<Result<_, _>>()?;
    Ok((path.to_string(), corpus, split, p, seeds, arms))
}

pub fn print_mem1_header(path: &str, w: &Work, p: &Params) {
    println!(
        "om-reuse mem1 corpus={path} sessions={} requests={} capacity_ids={} prefill_us={} decode_us={} mean_gap_ms={} slots={} chunk={CHUNK}",
        w.reqs.len(),
        w.reqs.iter().map(Vec::len).sum::<usize>(),
        p.capacity_ids,
        p.prefill_us,
        p.decode_us,
        p.mean_gap_ms,
        p.slots
    );
}

pub fn run_mem1_seeds(
    w: &Work,
    p: &Params,
    seeds: &[u64],
    arms: &[Arm],
) -> Result<Vec<(u64, f64, Vec<Outcome>)>, OmError> {
    let mut table: Vec<(u64, f64, Vec<Outcome>)> = Vec::new();
    for &seed in seeds {
        let (pr, v) = run_seed(w, p, seed, arms)?;
        let cells: Vec<String> = arms
            .iter()
            .zip(&v)
            .map(|(a, o)| format!("{}={}/{}/over{}", a.name(), o.recompute, o.prompt, o.over))
            .collect();
        println!("seed {seed} pressure {pr:.3} {}", cells.join(" "));
        table.push((seed, pr, v));
    }
    Ok(table)
}

pub fn print_mem1_gaps(
    table: &[(u64, f64, Vec<Outcome>)],
    arms: &[Arm],
) -> Vec<(String, Vec<f64>)> {
    let idx = |a: Arm| arms.iter().position(|&x| x == a);
    let mut rungs: Vec<(String, Vec<f64>)> = Vec::new();
    let pairs = [
        (Arm::Oracle, Arm::H0),
        (Arm::S0, Arm::H0),
        (Arm::R1, Arm::S0),
        (Arm::R1, Arm::H0),
        (Arm::V1, Arm::H0),
    ];
    for (x, y) in pairs {
        let (Some(ix), Some(iy)) = (idx(x), idx(y)) else {
            continue;
        };
        let g: Vec<f64> = table
            .iter()
            .map(|(_, _, v)| gap_bp(v[ix].recompute, v[iy].recompute) as f64)
            .collect();
        let (m, lo, hi) = boot_median(&g, 10_000, 20_261_221);
        let min = g.iter().copied().fold(f64::INFINITY, f64::min);
        let max = g.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        println!(
            "gap {} vs {} bp: per-seed [{}] median {m:.0} ci95 [{lo:.0}, {hi:.0}] min {min:.0} max {max:.0}",
            x.name(),
            y.name(),
            g.iter().map(|x| format!("{x:.0}")).collect::<Vec<_>>().join(", ")
        );
        rungs.push((format!("{} vs {}", x.name(), y.name()), g));
    }
    rungs
}

pub fn print_mem1_pressure(table: &[(u64, f64, Vec<Outcome>)]) {
    let pr: Vec<f64> = table.iter().map(|t| t.1).collect();
    println!(
        "pressure median {:.3} min {:.3} max {:.3}",
        crate::stats::median(&pr),
        pr.iter().copied().fold(f64::INFINITY, f64::min),
        pr.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    );
}

pub fn print_mem1_capture_and_verdict(table: &[(u64, f64, Vec<Outcome>)], arms: &[Arm]) {
    let idx = |a: Arm| arms.iter().position(|&x| x == a);
    if let (Some(ih), Some(io)) = (idx(Arm::H0), idx(Arm::Oracle)) {
        for (k, a) in arms.iter().enumerate() {
            let caps: Vec<String> = table
                .iter()
                .map(|(_, _, v)| {
                    let den = v[ih].recompute as f64 - v[io].recompute as f64;
                    let num = v[ih].recompute as f64 - v[k].recompute as f64;
                    if den > 0.0 {
                        format!("{:.3}", num / den)
                    } else {
                        "undef".into()
                    }
                })
                .collect();
            println!("capture {} [{}]", a.name(), caps.join(", "));
        }
        let over: Vec<String> = table
            .iter()
            .map(|(_, _, v)| format!("{}", v[ih].over))
            .collect();
        println!("over per seed [{}]", over.join(", "));
        println!("{}", verdict(table, ih, io));
    }
}

pub fn print_mem1_power(rungs: &[(String, Vec<f64>)]) {
    for (name, g) in rungs {
        let mut line = format!("power {name}:");
        for n in 3..=15usize {
            line.push_str(&format!(" n{n}={:.2}", power_share(g, n)));
        }
        println!("{line}");
    }
}

/// Of 2,000 resamples of `n` of the gaps, the share whose bootstrap interval
/// lies above 0.
fn power_share(g: &[f64], n: usize) -> f64 {
    let mut mix = Mix(0x5EED_0000 + n as u64);
    let mut pass = 0;
    for _ in 0..2_000 {
        let s: Vec<f64> = (0..n)
            .map(|_| g[mix.below(g.len() as u64) as usize])
            .collect();
        let (_, lo, _) = boot_median(&s, 1_000, mix.next());
        if lo > 0.0 {
            pass += 1;
        }
    }
    f64::from(pass) / 2_000.0
}

/// `om-reuse mem1 --corpus FILE [--split dev|held|all]
/// (--seeds A,B,... | --seeds-from-commit HASH) [--capacity IDS]
/// [--prefill-us N] [--decode-us N] [--mean-gap-ms N] [--slots N]
/// [--arms H0,S0,R1,V1,ORACLE,INF] [--power]`
///
/// Prints one line per seed (`seed N pressure P arm=recompute/prompt/overN
/// ...`), then, for the pairs whose arms both ran (ORACLE, S0, R1 and V1
/// against H0, and R1 against S0), the gap in bp per seed with its median and
/// bootstrap 95% interval (10,000 resamples, seed 20261221). With H0 and
/// ORACLE it ends with the capture shares and the G-MEM-4 verdict ([`verdict`]).
/// `--power` adds the power
/// analysis: for n = 3..=15 seeds, the share of 2,000 resamples of n
/// per-seed gaps (drawn with replacement from the seeds run) whose bootstrap
/// interval excludes 0, for each rung of the ladder.
pub fn cmd_mem1(args: &[String]) -> Result<(), OmError> {
    let (path, corpus, split, p, seeds, arms) = parse_mem1_args(args)?;
    let w = Work::new(&corpus, split)?;
    print_mem1_header(&path, &w, &p);
    let table = run_mem1_seeds(&w, &p, &seeds, &arms)?;
    let rungs = print_mem1_gaps(&table, &arms);
    print_mem1_pressure(&table);
    print_mem1_capture_and_verdict(&table, &arms);
    if args.iter().any(|a| a == "--power") {
        print_mem1_power(&rungs);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::{Call, Request, Session};
    use om_ir::text::{Span, SpanKind, TokenId};

    /// A synthetic corpus: `n` sessions sharing a 128-id system span, each
    /// with `k` growing requests (a tool loop, then an answer).
    fn corpus(n: usize, k: usize) -> Corpus {
        let mut sessions = Vec::new();
        for si in 0..n {
            let mut ids: Vec<TokenId> = (0..128).collect();
            let mut spans = vec![Span {
                kind: SpanKind::System,
                start: 0,
                end: 128,
            }];
            let mut requests = Vec::new();
            for j in 0..k {
                let start = ids.len() as u32;
                let len = 64 + 37 * ((si + j) % 5) as u32;
                ids.extend((0..len).map(|x| 1000 + (si as u32) * 10_000 + j as u32 * 500 + x));
                let kind = if j == 0 {
                    SpanKind::UserTurn
                } else {
                    SpanKind::ToolResult
                };
                spans.push(Span {
                    kind,
                    start,
                    end: start + len,
                });
                let last = j + 1 == k;
                requests.push(Request {
                    ids: ids.clone(),
                    spans: spans.clone(),
                    reply_len: 20,
                    reply_tool: true,
                    think_ms: if last { 0 } else { 500 + 100 * j as u64 },
                    calls: vec![Call {
                        name: if last {
                            "yield_turn".into()
                        } else {
                            "file_read".into()
                        },
                        args: "{}".into(),
                    }],
                });
            }
            sessions.push(Session {
                name: format!("t{si}"),
                split: Split::Dev,
                run_head: String::new(),
                requests,
            });
        }
        Corpus {
            tokenizer: String::new(),
            template: String::new(),
            sessions,
        }
    }

    fn params(capacity: u64) -> Params {
        Params {
            capacity_ids: capacity,
            prefill_us: 1_040,
            decode_us: 20_000,
            mean_gap_ms: 2_000,
            slots: 2,
        }
    }

    #[test]
    fn inf_is_the_floor_and_over_is_the_same_for_every_arm() {
        let c = corpus(6, 5);
        let w = Work::new(&c, None).unwrap();
        for seed in [1u64, 2, 3] {
            let (_, v) = run_seed(&w, &params(1_500), seed, &Arm::ALL).unwrap();
            let inf = v[Arm::ALL.iter().position(|&a| a == Arm::Inf).unwrap()].recompute;
            let over: Vec<u64> = v
                .iter()
                .zip(Arm::ALL)
                .filter(|(_, a)| *a != Arm::Inf)
                .map(|(o, _)| o.over)
                .collect();
            for (o, a) in v.iter().zip(Arm::ALL) {
                assert!(o.recompute >= inf, "{} under INF on seed {seed}", a.name());
                assert_eq!(o.prompt, v[0].prompt, "every arm sees the same prompts");
            }
            assert!(
                over.windows(2).all(|p| p[0] == p[1]),
                "over differs: {over:?}"
            );
        }
    }

    #[test]
    fn a_large_cache_makes_every_arm_inf() {
        let c = corpus(4, 4);
        let w = Work::new(&c, None).unwrap();
        let (_, v) = run_seed(&w, &params(100_000_000), 7, &Arm::ALL).unwrap();
        assert!(v.iter().all(|o| o.recompute == v[0].recompute));
    }

    #[test]
    fn a_run_is_deterministic() {
        let c = corpus(5, 4);
        let w = Work::new(&c, None).unwrap();
        let a = run_seed(&w, &params(1_200), 11, &Arm::ALL).unwrap();
        let b = run_seed(&w, &params(1_200), 11, &Arm::ALL).unwrap();
        assert_eq!(a.1, b.1);
    }

    #[test]
    fn fcfs_never_runs_more_than_the_slots() {
        let c = corpus(6, 3);
        let w = Work::new(&c, None).unwrap();
        let ev = schedule(&w, &params(1_000), 5);
        let mut running = 0i32;
        for &(_, kind, _, _) in &ev {
            match kind {
                Ev::Arrive => running += 1,
                Ev::Finish => running -= 1,
                Ev::Ready => {}
            }
            assert!((0..=2).contains(&running), "running {running}");
        }
    }

    #[test]
    fn seeds_from_commit_follow_the_owner_rule() {
        let s = seeds_from_commit("03e903e9ffff0000000000000000000000000000").unwrap();
        // 0x03e9 = 1001 is a calibration seed: +65,536; its repeat: +65,536 again.
        assert_eq!(s[0], 1001 + 65_536);
        assert_eq!(s[1], 1001 + 2 * 65_536);
        assert_eq!(s[2], 0xffff);
        assert_eq!(s[3], 0);
        assert_eq!(s[4], 65_536);
        assert!(seeds_from_commit("abc").is_err());
        let long = format!("{}{}", "0001".repeat(10), "f".repeat(24));
        let v = seeds_from_commit(&long).unwrap();
        assert_eq!(v[0], 1);
        assert_eq!(v[1], 1 + 65_536, "a repeat moves up");
    }

    /// G-MEM-4's verdict at and either side of each threshold of the frozen
    /// rule (night review 2026-12-21): pressure in [1.5, 4.0], (a) median
    /// at least 500 bp, (b) every gap > 0, (c) max - min <= median, and the floor
    /// median of an even count. Arm 0 is H0 with 10,000 recomputed ids, arm 1
    /// is ORACLE, so a gap of `g` bp is ORACLE = 10,000 - g.
    #[test]
    fn the_verdict_follows_g_mem_4_at_each_threshold() {
        let out = |r: u64| Outcome {
            recompute: r,
            prompt: 10_000,
            over: 0,
        };
        let table = |rows: &[(f64, i64)]| -> Vec<(u64, f64, Vec<Outcome>)> {
            rows.iter()
                .enumerate()
                .map(|(i, &(p, g))| (i as u64, p, vec![out(10_000), out((10_000 - g) as u64)]))
                .collect()
        };
        let v = |rows: &[(f64, i64)]| verdict(&table(rows), 0, 1);
        let go = |rows: &[(f64, i64)]| v(rows).starts_with("verdict GO:");
        let nogo = |rows: &[(f64, i64)]| v(rows).starts_with("verdict NO-GO:");
        // Pressure bounds are inclusive.
        assert!(go(&[(1.5, 600), (4.0, 600), (2.0, 600)]));
        assert!(v(&[(1.4999, 600), (2.0, 600), (2.0, 600)]).starts_with("verdict INVALID"));
        assert!(v(&[(2.0, 600), (4.0001, 600), (2.0, 600)]).starts_with("verdict INVALID"));
        // (a) median 500 passes, 499 fails.
        assert!(go(&[(2.0, 500), (2.0, 500), (2.0, 500)]));
        assert!(nogo(&[(2.0, 499), (2.0, 499), (2.0, 499)]));
        // (b) a gap of 1 passes, a gap of 0 fails.
        assert!(go(&[(2.0, 1), (2.0, 1000), (2.0, 1000)]));
        assert!(nogo(&[(2.0, 0), (2.0, 1000), (2.0, 1000)]));
        // (c) max - min equal to the median passes, one more fails.
        assert!(go(&[(2.0, 600), (2.0, 600), (2.0, 1200)]));
        assert!(nogo(&[(2.0, 600), (2.0, 600), (2.0, 1201)]));
        // Even count: the floor of the mean of the middle two.
        assert!(go(&[(2.0, 500), (2.0, 501)]));
        assert!(v(&[(2.0, 499), (2.0, 500)]).contains("median 499 bp"));
        assert!(nogo(&[(2.0, 499), (2.0, 500)]));
        // Five seeds: the third of the five in order.
        let five = [600, 800, 650, 750, 700].map(|g| (2.0, g));
        assert!(v(&five).contains("median 700 bp"));
    }

    /// One session, one slot: 192 ids and 20 of reply take 599 ms, the tool
    /// takes 500 ms, then 293 ids and 20 of reply take 704 ms.
    #[test]
    fn a_request_is_ready_when_the_reply_has_ended_and_the_tool_has_run() {
        let c = corpus(1, 2);
        let w = Work::new(&c, None).unwrap();
        let p = Params {
            mean_gap_ms: 0,
            slots: 1,
            ..params(1_000)
        };
        let want = [
            (0, Ev::Ready, 0, 0),
            (0, Ev::Arrive, 0, 0),
            (599, Ev::Finish, 0, 0),
            (1099, Ev::Ready, 0, 1),
            (1099, Ev::Arrive, 0, 1),
            (1803, Ev::Finish, 0, 1),
        ];
        assert_eq!(schedule(&w, &p, 9), want);
    }

    /// Session 0 runs with 192 ids and 1,000 of reply while session 1 waits
    /// with 101 ids of its own beyond the shared 128.
    #[test]
    fn a_waiting_request_counts_in_the_demand() {
        let mut c = corpus(2, 1);
        c.sessions[0].requests[0].reply_len = 1000;
        let w = Work::new(&c, None).unwrap();
        let p = Params {
            mean_gap_ms: 0,
            slots: 1,
            ..params(1_000)
        };
        assert_eq!(peak_demand(&w, &schedule(&w, &p, 9)), 1293);
    }

    /// Two cross hits over 20 s of age are 100,000 to the rate's 5; the kind
    /// was reused 3 times of 7 seen, and the node starts at id 100.
    #[test]
    fn the_value_density_by_hand() {
        assert_eq!(
            density(5, 2, 10_000, (7, 3), 100),
            (100_005 * 4 * 32_868, 9)
        );
    }

    /// The second session reuses the shared 128 ids of the first: one cross
    /// hit, and the node is its own from then on.
    #[test]
    fn a_hit_by_another_session_is_counted_once() {
        let c = corpus(2, 1);
        let w = Work::new(&c, None).unwrap();
        let (mut dag, mut owner, mut out) = (Dag::new(), BTreeMap::new(), Outcome::default());
        insert_prompt_and_pin(&mut dag, &w, 0, 0, &w.reqs[0][0], &mut owner, 7).unwrap();
        let shared = w.reqs[0][0].path[0].id;
        assert_eq!(owner[&shared], (0, 7, 0));
        for _ in 0..2 {
            compute_reuse(&mut dag, &w, 1, 0, &w.reqs[1][0], &mut owner, &mut out).unwrap();
            assert_eq!(owner[&shared], (1, 7, 1));
        }
        assert_eq!(out.prompt - out.recompute, 2 * 128);
    }

    /// A prompt of 192 ids with 20 of reply is over a budget of 211, not 212.
    #[test]
    fn a_budget_is_over_only_below_what_is_pinned() {
        let c = corpus(1, 1);
        let w = Work::new(&c, None).unwrap();
        for (capacity, over) in [(212, 0), (211, 1)] {
            let (_, v) = run_seed(&w, &params(capacity), 1, &[Arm::H0]).unwrap();
            assert_eq!(v[0].over, over, "{capacity}");
        }
    }

    /// Three draws of +1 and -1 pass only when all are +1, about one in eight.
    #[test]
    fn the_power_share_of_sure_and_of_even_gaps() {
        assert_eq!(power_share(&[1.0], 3), 1.0);
        assert_eq!(power_share(&[-1.0], 3), 0.0);
        assert_eq!(power_share(&[1.0, -1.0], 3), 0.119);
    }

    /// Four gaps take the middle two; no gap above 0 is no spread within it.
    #[test]
    fn the_median_of_four_gaps_and_a_median_of_nothing() {
        let out = |r: u64| Outcome {
            recompute: r,
            prompt: 10_000,
            over: 0,
        };
        let table = |gaps: &[u64]| -> Vec<(u64, f64, Vec<Outcome>)> {
            gaps.iter()
                .map(|&g| (g, 2.0, vec![out(10_000), out(10_000 - g)]))
                .collect()
        };
        let four = verdict(&table(&[900, 600, 700, 800]), 0, 1);
        assert!(four.contains("median 750 bp"), "{four}");
        let none = verdict(&table(&[0, 0, 0]), 0, 1);
        assert!(none.ends_with("max - min 0 (c false)"), "{none}");
    }
}
