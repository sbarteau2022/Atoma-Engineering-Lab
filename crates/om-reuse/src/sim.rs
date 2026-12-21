//! The PR-MEM-1 simulator: the precondition G-MEM-4 (ORACLE headroom over
//! H0) and the power analysis, on the recorded corpus. The block allows
//! Provenance: written in this repository (packet DAG-3); arm S0 follows
//! the owner's M6 R2 rule (see [`crate::s0`]), the pressure and headroom
//! rules are the owner's M6 R2 §5.
//!
//! simulation for the precondition only; the arms' verdict is the live run.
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
//! being decoded; a session is live while a request runs or for 120 s after
//! its last finished one (the M6 gate's window). Pressure = peak demand /
//! capacity, valid in 1.5..=4.0.

use crate::corpus::{Corpus, Split};
use crate::opt;
use crate::s0::S0;
use crate::stats::{boot_median, Mix};
use om_dag::{path_of, Dag, Node, PathSpan, Policy};
use om_ir::text::SpanId;
use om_ir::OmError;
use std::cmp::Ordering;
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
    tool: bool,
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
                    tool: r.reply_tool,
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
    let mut free: Vec<u64> = vec![0; p.slots.max(1) as usize];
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

#[derive(Clone, Copy, Debug, Default)]
pub struct Outcome {
    pub recompute: u64,
    pub reused: u64,
    pub prompt: u64,
    pub over: u64,
    pub evicted: u64,
}

/// Replays one schedule through one arm.
fn replay(
    w: &Work,
    p: &Params,
    ev: &[(u64, Ev, usize, usize)],
    arm: Arm,
) -> Result<Outcome, OmError> {
    let mut dag = Dag::new(CHUNK)?;
    let mut out = Outcome::default();
    let n = w.reqs.len();
    let mut s0 = S0::new(n);
    // Node owner and birth (ms), and hits by other sessions.
    let mut owner: BTreeMap<SpanId, (usize, u64, u64)> = BTreeMap::new();
    let mut running_reply = 0u64;
    // ORACLE: for each node, the arrival indices whose path holds it.
    let mut touches: BTreeMap<SpanId, Vec<u32>> = BTreeMap::new();
    if arm == Arm::Oracle {
        let mut k = 0u32;
        for &(_, kind, s, j) in ev {
            if kind == Ev::Arrive {
                for q in &w.reqs[s][j].path {
                    touches.entry(q.id).or_default().push(k);
                }
                k += 1;
            }
        }
    }
    let mut arrival = 0u32;
    for &(t, kind, s, j) in ev {
        let r = &w.reqs[s][j];
        match kind {
            // The request is at the server from here on: the session-aware
            // arms see it (a queued request is not an idle session).
            Ev::Ready => s0.arrive(s, t),
            Ev::Finish => {
                dag.unpin(&r.path.iter().map(|q| q.id).collect::<Vec<_>>())?;
                running_reply -= u64::from(r.reply);
                s0.finish(s, t, r.tool);
            }
            Ev::Arrive => {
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
                out.reused += u64::from(reused);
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
                    for q in &r.path[..count] {
                        if let Some(o) = owner.get_mut(&q.id) {
                            if o.0 != s {
                                o.2 += 1;
                            }
                        }
                    }
                }
                let spans = &w.corpus.sessions[w.sessions[s]].requests[j].spans;
                let ids = &w.corpus.sessions[w.sessions[s]].requests[j].ids;
                dag.insert_prompt(spans, ids, b"")?;
                for q in &r.path {
                    owner.entry(q.id).or_insert((s, t, 0));
                }
                dag.pin(&r.path.iter().map(|q| q.id).collect::<Vec<_>>())?;
                running_reply += u64::from(r.reply);
                if arm != Arm::Inf {
                    let mut ceiling = p.capacity_ids.saturating_sub(running_reply);
                    let floor = dag.floor_ids();
                    if floor > ceiling {
                        out.over += 1;
                        ceiling = floor;
                    }
                    let gone = match arm {
                        Arm::H0 => dag.evict(Policy::Lru, ceiling)?,
                        Arm::V1 => dag.evict(Policy::Value, ceiling)?,
                        Arm::R1 => {
                            s0.expire(t);
                            let kinds: Vec<(u64, u64)> = om_ir::text::SpanKind::ALL
                                .iter()
                                .map(|&k| dag.kind_counts(k))
                                .collect();
                            // Lowest value first: (rho_s + rho_x) x P(reuse | kind) x C.
                            let value = |n: &Node| -> (u128, u128) {
                                let (o, birth, x) = owner.get(&n.id).copied().unwrap_or((s, t, 0));
                                let (seen, reused) = kinds[n.kind.index() as usize];
                                let c =
                                    u128::from(n.end - n.start) * (32_768 + u128::from(n.start));
                                let num = u128::from(reused + 1) * c;
                                let den = u128::from(seen + 2);
                                match s0.rate(o, t) {
                                    None => (u128::MAX, 1),
                                    Some(rs) => {
                                        let rx = u128::from(x) * 1_000_000_000
                                            / u128::from(t.saturating_sub(birth) + 10_000);
                                        ((rs + rx) * num, den)
                                    }
                                }
                            };
                            dag.evict_by(ceiling, |a, b| {
                                let (va, da) = value(a);
                                let (vb, db) = value(b);
                                let l = va.checked_mul(db);
                                let r = vb.checked_mul(da);
                                match (l, r) {
                                    (Some(l), Some(r)) => l.cmp(&r),
                                    // Only the running case is that large: it is kept.
                                    (None, Some(_)) => Ordering::Greater,
                                    (Some(_), None) => Ordering::Less,
                                    (None, None) => Ordering::Equal,
                                }
                                .then(a.last_use.cmp(&b.last_use))
                            })?
                        }
                        Arm::S0 => {
                            s0.expire(t);
                            let key = |n: &Node| -> u64 {
                                let (o, birth, x) = owner.get(&n.id).copied().unwrap_or((s, t, 0));
                                s0.e_next(o, t).min(S0::tau_x(t, birth, x))
                            };
                            dag.evict_by(ceiling, |a, b| {
                                key(b).cmp(&key(a)).then(a.last_use.cmp(&b.last_use))
                            })?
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
                            })?
                        }
                        Arm::Inf => unreachable!(),
                    };
                    out.evicted += gone.len() as u64;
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

fn num(args: &[String], key: &str, default: u64) -> Result<u64, OmError> {
    match opt(args, key) {
        None => Ok(default),
        Some(v) => v
            .parse()
            .map_err(|_| OmError::Refused(format!("om-reuse mem1: {key} {v} is not a number"))),
    }
}

/// Gap of X against Y in basis points: (R_Y − R_X) / R_Y × 10^4.
fn gap_bp(x: u64, y: u64) -> i64 {
    if y == 0 {
        return 0;
    }
    ((y as i128 - x as i128) * 10_000 / y as i128) as i64
}

/// `om-reuse mem1 --corpus FILE [--split dev|held|all] [--seeds A,B,...]
/// [--capacity IDS] [--prefill-us N] [--decode-us N] [--mean-gap-ms N]
/// [--arms H0,S0,R1,ORACLE,INF] [--power]`
///
/// Prints one line per seed (`seed pressure arm=recompute/over ...`), then
/// the gaps against H0 in bp per seed with their median and bootstrap 95%
/// interval (10,000 resamples, seed 20261221). `--power` adds the power
/// analysis: for n = 3..=15 seeds, the share of 2,000 resamples of n
/// per-seed gaps (drawn with replacement from the seeds run) whose bootstrap
/// interval excludes 0, for each rung of the ladder.
pub fn cmd_mem1(args: &[String]) -> Result<(), OmError> {
    let path = opt(args, "--corpus")
        .ok_or_else(|| OmError::Refused("om-reuse mem1: --corpus is required".into()))?;
    let text = std::fs::read_to_string(path)
        .map_err(|e| OmError::Refused(format!("om-reuse mem1: {path} ({e})")))?;
    let corpus = Corpus::parse(&text)?;
    let split = match opt(args, "--split").unwrap_or("all") {
        "dev" => Some(Split::Dev),
        "held" => Some(Split::Held),
        "all" => None,
        s => return Err(OmError::Refused(format!("om-reuse mem1: --split {s}"))),
    };
    let p = Params {
        capacity_ids: num(args, "--capacity", 87_381)?,
        prefill_us: num(args, "--prefill-us", 1_040)?,
        decode_us: num(args, "--decode-us", 20_000)?,
        mean_gap_ms: num(args, "--mean-gap-ms", 30_000)?,
        slots: num(args, "--slots", 4)? as u32,
    };
    let seeds: Vec<u64> = opt(args, "--seeds")
        .unwrap_or("1001,1002,1003,1004,1005,1006,1007,1008,1009,1010")
        .split(',')
        .map(|s| {
            s.parse()
                .map_err(|_| OmError::Refused(format!("om-reuse mem1: seed {s}")))
        })
        .collect::<Result<_, _>>()?;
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
    let w = Work::new(&corpus, split)?;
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
    let mut table: Vec<(u64, f64, Vec<Outcome>)> = Vec::new();
    for &seed in &seeds {
        let (pr, v) = run_seed(&w, &p, seed, &arms)?;
        let cells: Vec<String> = arms
            .iter()
            .zip(&v)
            .map(|(a, o)| format!("{}={}/{}/over{}", a.name(), o.recompute, o.prompt, o.over))
            .collect();
        println!("seed {seed} pressure {pr:.3} {}", cells.join(" "));
        table.push((seed, pr, v));
    }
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
    let pr: Vec<f64> = table.iter().map(|t| t.1).collect();
    println!(
        "pressure median {:.3} min {:.3} max {:.3}",
        crate::stats::median(&pr),
        pr.iter().copied().fold(f64::INFINITY, f64::min),
        pr.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    );
    if args.iter().any(|a| a == "--power") {
        for (name, g) in &rungs {
            let mut line = format!("power {name}:");
            for n in 3..=15usize {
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
                line.push_str(&format!(" n{n}={:.2}", f64::from(pass) / 2_000.0));
            }
            println!("{line}");
        }
    }
    Ok(())
}
