//! Arm S0 of PR-MEM-1: session-aware eviction.
//!
//! Provenance: re-derived for the typed DAG from the owner's engine
//! (Rust-TS-Tokio `evidence/rt-m6/PREREG_R2.md` §6, arm S0', and
//! `src/rt/m6_r2_sim.rs`, INHERITED as design, not as code). Their unit was a
//! 64-token block of one synthetic session; here it is a DAG node (one typed
//! span) whose owner is the session that last used it (M6: the last
//! hitter). The rule, its constants and its priors are theirs; the one
//! change of setting is that a request here waits in a queue, so a session
//! with a request at the server (queued or running) has idle time 0, as
//! M6's request in flight, and does not die:
//!
//! - A session is PENDING (its last reply called a tool other than
//!   `yield_turn` or `finish`), AWAITING (its last reply answered: no tool,
//!   or only `yield_turn` or `finish`, the harness's way to answer) or DEAD.
//!   PENDING dies after 60 s without a request, AWAITING after 180 s; each
//!   death is counted as an end, each next request as a continuation.
//! - Gap histograms in quarter-octave bins of milliseconds: HT (tool reply to
//!   next request), HU[used tools] (answer to next request). Mean residual
//!   life at idle time `t`: over the bins strictly above `t`'s bin,
//!   (sum − t × count) / count; under 3 samples there, `max(t, 1 s)`; a
//!   histogram under 8 samples gives the priors 1.5 s (tool) and 20 s
//!   (answer). Never under 100 ms.
//! - P(continue) in ppm: PENDING from counts with prior (99, 1); AWAITING
//!   from counts per (used tools, min(turns, 8)) with prior (1, 1).
//! - E_next = tau × 10^6 / max(p, 1000); DEAD is infinite. A return after a
//!   death still adds its gap to the histogram; only its continuation is
//!   not counted. `turns` counts answers only.
//! - Cross-session term per node: tau_x = (now − birth + 10 s) / cross_hits,
//!   infinite with no cross hit.
//! - Key = min(E_next(owner), tau_x); the largest key is evicted first,
//!   recency then identity break ties.
//!
//! Everything is causal: it reads only what happened before `now`.

const CUT_TOOL_MS: u64 = 60_000;
const CUT_THINK_MS: u64 = 180_000;
const PRIOR_TOOL_MS: u64 = 1_500;
const PRIOR_THINK_MS: u64 = 20_000;
const MIN_TAU_MS: u64 = 100;
pub const INF: u64 = u64::MAX;

/// One session's online state, as M6's (`m6_r2_sim.rs` `step`).
#[derive(Clone, Debug)]
struct Sess {
    /// A request of it has been served.
    seen: bool,
    /// Judged dead by the cut; a return revives it.
    dead: bool,
    /// Its last reply called a tool (PENDING), else it answered (AWAITING).
    pending: bool,
    /// A request of it is at the server (queued or running).
    at_server: bool,
    last_done: u64,
    /// Answers so far.
    turns: u32,
    /// It has called a tool.
    tools: bool,
}

/// Quarter-octave bin of a gap in ms: M6's `bin_of` verbatim
/// (`m6_r2_sim.rs`, `BINS` = 128).
fn bin(g: u64) -> usize {
    if g < 4 {
        g as usize
    } else {
        let e = 63 - u64::from(g.leading_zeros());
        ((e * 4 + ((g >> (e - 2)) & 3)) as usize).min(127)
    }
}

#[derive(Clone, Debug, Default)]
struct Hist {
    count: Vec<u64>,
    sum: Vec<u64>,
    total: u64,
}

impl Hist {
    fn add(&mut self, ms: u64) {
        let b = bin(ms);
        if self.count.len() <= b {
            self.count.resize(b + 1, 0);
            self.sum.resize(b + 1, 0);
        }
        self.count[b] += 1;
        self.sum[b] += ms;
        self.total += 1;
    }

    fn mrl(&self, idle: u64, prior: u64) -> u64 {
        if self.total < 8 {
            return prior.max(MIN_TAU_MS);
        }
        let b = bin(idle);
        let (mut c, mut s) = (0u64, 0u64);
        for k in b + 1..self.count.len() {
            c += self.count[k];
            s += self.sum[k];
        }
        let tau = if c < 3 {
            idle.max(1_000)
        } else {
            s.saturating_sub(idle.saturating_mul(c)) / c
        };
        tau.max(MIN_TAU_MS)
    }
}

/// The online state of arm S0.
#[derive(Clone, Debug)]
pub struct S0 {
    sess: Vec<Sess>,
    ht: Hist,
    hu: [Hist; 2],
    pend: (u64, u64),
    wait: [[(u64, u64); 9]; 2],
}

impl S0 {
    pub fn new(sessions: usize) -> Self {
        S0 {
            sess: vec![
                Sess {
                    seen: false,
                    dead: false,
                    pending: false,
                    at_server: false,
                    last_done: 0,
                    turns: 0,
                    tools: false,
                };
                sessions
            ],
            ht: Hist::default(),
            hu: [Hist::default(), Hist::default()],
            pend: (0, 0),
            wait: [[(0, 0); 9]; 2],
        }
    }

    /// Deaths up to `now`, counted as ends. A session with a request at the
    /// server is not idle and does not die.
    pub fn expire(&mut self, now: u64) {
        for s in &mut self.sess {
            if !s.seen || s.dead || s.at_server {
                continue;
            }
            let idle = now.saturating_sub(s.last_done);
            if s.pending && idle > CUT_TOOL_MS {
                self.pend.1 += 1;
                s.dead = true;
            } else if !s.pending && idle > CUT_THINK_MS {
                self.wait[usize::from(s.tools)][s.turns.min(8) as usize].1 += 1;
                s.dead = true;
            }
        }
    }

    /// A request of session `i` arrives at the server. As M6: the gap goes
    /// into its histogram even after a death; only the continuation count
    /// is skipped for a dead session.
    pub fn arrive(&mut self, i: usize, now: u64) {
        self.expire(now);
        let s = &mut self.sess[i];
        if s.seen {
            let gap = now.saturating_sub(s.last_done);
            if s.pending {
                self.ht.add(gap);
                if !s.dead {
                    self.pend.0 += 1;
                }
            } else {
                self.hu[usize::from(s.tools)].add(gap);
                if !s.dead {
                    self.wait[usize::from(s.tools)][s.turns.min(8) as usize].0 += 1;
                }
            }
        }
        s.dead = false;
        s.at_server = true;
    }

    /// Session `i`'s request finished; `answer` is true when its reply
    /// answered (called no tool, or only `yield_turn` or `finish`).
    pub fn finish(&mut self, i: usize, now: u64, answer: bool) {
        let s = &mut self.sess[i];
        s.seen = true;
        s.at_server = false;
        s.pending = !answer;
        if answer {
            s.turns += 1;
        } else {
            s.tools = true;
        }
        s.last_done = now;
    }

    /// `(p_ppm, tau_ms)` of session `i` at `now`, or `None` when dead (or
    /// never seen and not at the server: it owns nothing). While a request
    /// of it is at the server its idle time is 0, as M6's in-flight request.
    fn est(&self, i: usize, now: u64) -> Option<(u64, u64)> {
        let s = &self.sess[i];
        if s.dead || (!s.seen && !s.at_server) {
            return None;
        }
        let idle = if s.at_server {
            0
        } else {
            now.saturating_sub(s.last_done)
        };
        if s.pending {
            let (c, e) = self.pend;
            Some((
                (c + 99) * 1_000_000 / (c + e + 100),
                self.ht.mrl(idle, PRIOR_TOOL_MS),
            ))
        } else {
            let t = usize::from(s.tools);
            let (c, e) = self.wait[t][s.turns.min(8) as usize];
            Some((
                (c + 1) * 1_000_000 / (c + e + 2),
                self.hu[t].mrl(idle, PRIOR_THINK_MS),
            ))
        }
    }

    /// E_next of session `i` at `now`; [`INF`] once dead.
    pub fn e_next(&self, i: usize, now: u64) -> u64 {
        match self.est(i, now) {
            None => INF,
            Some((p, tau)) => tau.saturating_mul(1_000_000) / p.max(1_000),
        }
    }

    /// The session's return rate in ppm per ms × 1000 (the M6 R1 session
    /// term `p_ppm × 1000 / tau`); 0 once dead.
    pub fn rate(&self, i: usize, now: u64) -> u128 {
        match self.est(i, now) {
            None => 0,
            Some((p, tau)) => u128::from(p) * 1000 / u128::from(tau.max(MIN_TAU_MS)),
        }
    }

    /// The cross-session term of a node born at `birth` with `cross_hits`.
    pub fn tau_x(now: u64, birth: u64, cross_hits: u64) -> u64 {
        (now.saturating_sub(birth) + 10_000)
            .checked_div(cross_hits)
            .unwrap_or(INF)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bins_are_quarter_octaves() {
        assert_eq!(bin(0), 0);
        assert!(bin(1000) < bin(1200));
        assert_eq!(bin(1023), bin(1023));
        let mut last = 0;
        for ms in [0u64, 1, 2, 3, 7, 15, 100, 1000, 10_000, 100_000] {
            let b = bin(ms);
            assert!(b >= last, "bins grow with the gap");
            last = b;
        }
    }

    #[test]
    fn in_flight_is_finite_and_dead_is_infinite() {
        let mut s = S0::new(2);
        assert_eq!(s.e_next(0, 5), INF, "never seen owns nothing");
        s.arrive(0, 10);
        let e0 = s.e_next(0, 10);
        assert!(e0 > 0 && e0 < INF, "in flight: idle 0, finite");
        s.finish(0, 20, false);
        let e = s.e_next(0, 21);
        assert!(e > 0 && e < INF);
        s.expire(20 + CUT_TOOL_MS + 1);
        assert_eq!(s.e_next(0, 20 + CUT_TOOL_MS + 1), INF);
        // A return after death adds the gap but no continuation.
        s.arrive(0, 20 + CUT_TOOL_MS + 5);
        assert_eq!(s.pend, (0, 1));
        assert_eq!(s.ht.total, 1);
    }

    #[test]
    fn answers_count_turns_and_tools_do_not() {
        let mut s = S0::new(1);
        s.arrive(0, 0);
        s.finish(0, 1, false);
        s.arrive(0, 2);
        s.finish(0, 3, true);
        assert_eq!(s.sess[0].turns, 1);
        assert!(s.sess[0].tools && !s.sess[0].pending);
    }

    #[test]
    fn tau_x_is_infinite_without_cross_hits() {
        assert_eq!(S0::tau_x(100, 0, 0), INF);
        assert_eq!(S0::tau_x(10_000, 0, 2), 10_000);
    }
}
