//! Arm S0 of PR-MEM-1: session-aware eviction.
//!
//! Provenance: re-derived for the typed DAG from the owner's engine
//! (Rust-TS-Tokio `evidence/rt-m6/PREREG_R2.md` §6, arm S0', and
//! `src/rt/m6_r2_sim.rs`, INHERITED as design, not as code). Their unit was a
//! 64-token block of one synthetic session; here it is a DAG node (one typed
//! span) whose owner is the session that inserted it. The rule, its
//! constants and its priors are theirs, unchanged:
//!
//! - A session is RUNNING (a request in service), PENDING (its last reply
//!   called a tool), AWAITING (its last reply was a plain answer) or DEAD.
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
//! - E_next = tau × 10^6 / max(p, 1000); RUNNING is 0, DEAD is infinite.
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Running,
    Pending,
    Awaiting,
    Dead,
}

#[derive(Clone, Debug)]
struct Sess {
    phase: Phase,
    last_done: u64,
    turns: u32,
    tools: bool,
}

/// Quarter-octave bin of a gap in ms.
fn bin(ms: u64) -> usize {
    let v = ms.saturating_add(1);
    let e = 63 - v.leading_zeros() as usize;
    let frac = if e >= 2 {
        (v >> (e - 2)) & 3
    } else {
        (v << (2 - e)) & 3
    } as usize;
    4 * e + frac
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
                    phase: Phase::Dead,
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

    /// Deaths up to `now`, counted as ends.
    pub fn expire(&mut self, now: u64) {
        for s in &mut self.sess {
            let idle = now.saturating_sub(s.last_done);
            match s.phase {
                Phase::Pending if idle > CUT_TOOL_MS => {
                    self.pend.1 += 1;
                    s.phase = Phase::Dead;
                }
                Phase::Awaiting if idle > CUT_THINK_MS => {
                    self.wait[usize::from(s.tools)][s.turns.min(8) as usize].1 += 1;
                    s.phase = Phase::Dead;
                }
                _ => {}
            }
        }
    }

    /// A request of session `i` arrives.
    pub fn arrive(&mut self, i: usize, now: u64) {
        self.expire(now);
        let s = &mut self.sess[i];
        let gap = now.saturating_sub(s.last_done);
        match s.phase {
            Phase::Pending => {
                self.ht.add(gap);
                self.pend.0 += 1;
            }
            Phase::Awaiting => {
                self.hu[usize::from(s.tools)].add(gap);
                self.wait[usize::from(s.tools)][s.turns.min(8) as usize].0 += 1;
            }
            // A first request, or one after the session was judged dead: a
            // new session as far as the estimator can know.
            Phase::Dead | Phase::Running => {}
        }
        s.phase = Phase::Running;
    }

    /// Session `i`'s request finished; its reply called a tool or not.
    pub fn finish(&mut self, i: usize, now: u64, tool: bool) {
        let s = &mut self.sess[i];
        s.phase = if tool {
            Phase::Pending
        } else {
            Phase::Awaiting
        };
        s.last_done = now;
        s.turns += 1;
        s.tools |= tool;
    }

    /// The estimate of session `i` at `now`: `None` while a request of it is
    /// at the server (running or queued), `Some(None)` once dead, else
    /// `Some(Some((p_ppm, tau_ms)))`.
    #[allow(clippy::option_option)]
    fn est(&self, i: usize, now: u64) -> Option<Option<(u64, u64)>> {
        let s = &self.sess[i];
        let idle = now.saturating_sub(s.last_done);
        match s.phase {
            Phase::Running => None,
            Phase::Dead => Some(None),
            Phase::Pending => {
                let (c, e) = self.pend;
                Some(Some((
                    (c + 99) * 1_000_000 / (c + e + 100),
                    self.ht.mrl(idle, PRIOR_TOOL_MS),
                )))
            }
            Phase::Awaiting => {
                let t = usize::from(s.tools);
                let (c, e) = self.wait[t][s.turns.min(8) as usize];
                Some(Some((
                    (c + 1) * 1_000_000 / (c + e + 2),
                    self.hu[t].mrl(idle, PRIOR_THINK_MS),
                )))
            }
        }
    }

    /// E_next of session `i` at `now`: 0 while it has a request at the
    /// server, [`INF`] once dead.
    pub fn e_next(&self, i: usize, now: u64) -> u64 {
        match self.est(i, now) {
            None => 0,
            Some(None) => INF,
            Some(Some((p, tau))) => tau.saturating_mul(1_000_000) / p.max(1_000),
        }
    }

    /// The session's return rate in ppm per ms × 1000 (the M6 R1 session
    /// term `p_ppm × 1000 / tau`): `None` (infinite) while it has a request
    /// at the server, 0 once dead.
    pub fn rate(&self, i: usize, now: u64) -> Option<u128> {
        match self.est(i, now) {
            None => None,
            Some(None) => Some(0),
            Some(Some((p, tau))) => Some(u128::from(p) * 1000 / u128::from(tau.max(MIN_TAU_MS))),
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
    fn running_is_zero_and_dead_is_infinite() {
        let mut s = S0::new(2);
        assert_eq!(s.e_next(0, 5), INF);
        s.arrive(0, 10);
        assert_eq!(s.e_next(0, 10), 0);
        s.finish(0, 20, true);
        let e = s.e_next(0, 21);
        assert!(e > 0 && e < INF);
        s.expire(20 + CUT_TOOL_MS + 1);
        assert_eq!(s.e_next(0, 20 + CUT_TOOL_MS + 1), INF);
    }

    #[test]
    fn tau_x_is_infinite_without_cross_hits() {
        assert_eq!(S0::tau_x(100, 0, 0), INF);
        assert_eq!(S0::tau_x(10_000, 0, 2), 10_000);
    }
}
