//! The holding governor of the MTP and speculative loop (ONE_MIND.md §3.7.8,
//! packet J-8).
//!
//! Provenance: ours, written from the text of
//! `evidence/intake/owner-papers/SUPERPOSITION_HOLDING.md` (cited below as
//! SH with its line numbers) and `HOLDING_UNDER_ARCHITECTURE.md` (HA), as
//! §3.7.8 takes them. No code was ported: the papers' implementation
//! (`holding.ts`) is not in this repository.
//!
//! # What it computes
//!
//! Per decode step the loop reports how many tokens were drafted, how many
//! the target accepted, and the cap. From that:
//!
//! - the accepted share `kappa_k = accepted / drafted` (§3.7.8 table, row 1);
//! - the drift increment `w · min(|kappa_k - kappa_(k-1)|, 1) / sqrt(drafted)`
//!   (packet J-10c, Elle `holding.ts` @ `7cd7236` line 312). `w = 1` because a
//!   step carries no precision. The square root is the integer `isqrt` of
//!   `drafted · 2^62`, so it is Q32.31 and no platform square root is called.
//!   J-8 divided by `drafted`; this amendment replaces that divisor;
//! - the input `u_k = drafted / cap` (§3.7.8 table, row 3);
//! - for each of two valves, slow ([`RHO_SLOW`]) and fast ([`RHO_FAST`]),
//!   the tension reservoir `T_k = (1 - rho) T_(k-1) + u_k` and the drift
//!   ledger `D_k = (1 - rho) D_(k-1) + |v_k|` (SH lines 53, 57), both inputs
//!   clamped to 1 (SH line 207);
//! - the loss `L = exp(rho D) - 1` (SH line 61), with `exp` from
//!   `om_fixed::cordic::cosh_sinh` (`exp x = cosh x + sinh x`). Since the
//!   increment is at most 1, `rho D < 1` and `L < e - 1` for every history (SH
//!   Proposition 1, lines 65 to 74);
//! - the acceptance estimate, the leaky level `a_k = a_(k-1) + rho
//!   (kappa_k - a_(k-1))` with the slow leak, the exponential smoother whose
//!   gain is the Kalman gain of the local-level model (SH §3.1). It is null
//!   until the first drafted step: null is not zero (SH line 227).
//!
//! **Clock.** Within a request the leak is one factor `1 - rho` per decode
//! step (§3.7.8, "the clock is the decode step"). Between requests it runs on
//! the elapsed wall time, recorded by the caller as an event and read back on
//! replay, never read from a clock here (§3.7.8 limit 2): the first step after
//! a gap of `s` seconds leaks by `(1 - rho)^max(1, s / tau)`, `tau = 60 s`
//! (SH lines 230 to 236, HA finding 5), the exponent floored at one step so
//! the bound survives any cadence. The power is computed as `(1 - rho)^(s div
//! tau)` times `r^(s mod tau)` with `r` the 60th root of `1 - rho`, found by
//! bisection on the integer power; no logarithm is needed.
//!
//! **Output.** Only a [`Throttle`]: keep, a shorter draft, or none. It is a
//! function of the two losses against one threshold (the `lambda = rho`
//! property, SH Proposition 2, HA finding 3): the fast valve strained stops
//! drafting (§3.7.8 table, last row, HA finding 4), the slow valve strained
//! alone shortens by [`SHORTEN_BY`]. [`Throttle::apply`] never lengthens a
//! draft. The threshold's value is measured by PR-SPEC-1, not chosen
//! (§3.7.8, "What this closes"): a governor built without one answers
//! [`HoldingRefusal::ThresholdNotMeasured`] under `H-REGULATOR-01`, and its
//! readout still works.
//!
//! **The rho estimator** ([`estimate_rho`]) is SH §3.3's moment estimator
//! over a recorded window of the share, with the Bartlett floor (SH line 137)
//! and the exact Kalman gain ([`kalman_gain`], SH line 109). It is a readout,
//! reported beside the defaults as SH §3.3 and §7 do; the valves run on the
//! defaults. It reads anti-persistent oscillation as noise and answers null
//! (HA finding 7), which is why it never replaces the fast valve.
//!
//! # Parity (§8.4.2)
//!
//! Every path here is integer: `i64` and `i128` adds, multiplies, shifts and
//! divisions, and the integer CORDIC of `om-fixed`. So every path is
//! bit-exact across platforms; no float or platform math enters a state or a
//! decision. The bit-exact paths are pinned in `tests/holding.rs`: the two
//! 60th roots, a replayed run's state bytes by SHA-256, and the Kalman gains.
//! Against real numbers the path is bounded, not exact: the tests bound the
//! roots and the gains against the 60-digit references of
//! `scripts/verify/holding_refs.py`.
//!
//! # Stated limits (§3.7.8)
//!
//! 1. It never picks tokens: it only shortens or stops drafting, and
//!    verification decides acceptance (G-INF-3).
//! 2. Replay is first class: the state is a pure function of the event list;
//!    [`Governor::encode`] gives its canonical bytes.
//! 3. A standard checkpoint has no multi-token head: the inputs are counts
//!    from whatever source drafted; the MTP lane is the same contract,
//!    unexercised.
//! 4. Nothing gates on the loss until it predicts wasted verification on
//!    recorded traces (SH limit 4); PR-HOLD-1 is a kill unless holding beats
//!    fixed-width drafting on accepted tokens per target call.

use crate::ir::regulator::MAX_DRAFTS;
use om_fixed::cordic::{cosh_sinh, mul};
use om_ir::q32::Q32_31;
use om_ir::{HoleId, OmError};
use std::fmt;

/// The slow leak, 0.02 as raw Q32.31 (`round(0.02 * 2^31)`). §3.7.8 "default
/// 0.02 slow"; SH line 23 and §7, the RLS forgetting factor.
pub const RHO_SLOW: Q32_31 = Q32_31(42_949_673);

/// The fast leak, 0.10 as raw Q32.31 (`round(0.10 * 2^31)`). §3.7.8 "0.10
/// fast"; HA finding 4 and recommendation 1.
pub const RHO_FAST: Q32_31 = Q32_31(214_748_365);

/// One nominal step of wall time between requests, in seconds. SH line 232
/// ("tau one nominal turn (60 s)"), HA finding 5's resolution.
pub const TAU_SECS: u64 = 60;

/// The Bartlett-order significance floor: `sigma_w^2` must exceed
/// `3 Var(d) / sqrt(n)`. SH line 137.
pub const BARTLETT_FACTOR: i128 = 3;

/// How far the slow valve alone shortens a draft, in tokens. POSTULATE
/// (§3.7.8): the papers give the slow valve no action, only "prices the
/// session"; one token is the least shortening that is not keep.
pub const SHORTEN_BY: u8 = 1;

/// The strain threshold the regulator's per-stream governors run on.
/// `None`: its value is measured by PR-SPEC-1 / PR-HOLD-θ (ONE_MIND §3.7.8,
/// `H-REGULATOR-01`), not chosen, so the governors answer
/// [`HoldingRefusal::ThresholdNotMeasured`] and the throttle they feed keeps
/// every cap. Their losses are still stepped on every observation, so a
/// recorded run carries the readout the measurement needs. Once measured, the
/// value moves into the regulator's policy (a new policy version), never here.
pub const SERVED_THRESHOLD: Option<Q32_31> = None;

/// How many consecutive non-null windows [`RhoPersistence`] requires before
/// a rho hat is surfaced. Elle `holding.ts` `CALIBRATION_PERSISTENCE`.
pub const CALIBRATION_PERSISTENCE: u8 = 3;

/// The longest window [`estimate_rho`] takes, in differences. Forced by
/// `i128` headroom: the centred sums reach `n^3 * 2^64`, which must stay
/// below `2^127` with room for the products, so `n <= 2^14`.
pub const MAX_WINDOW: usize = 1 << 14;

const ONE: i64 = Q32_31::ONE.0;

/// What the governor did not accept, named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldingRefusal {
    /// The cap is 0 or above `MAX_DRAFTS`.
    CapOutOfRange { cap: u8 },
    /// More tokens drafted than the cap allows.
    DraftedOverCap { drafted: u8, cap: u8 },
    /// More tokens accepted than drafted.
    AcceptedOverDrafted { accepted: u8, drafted: u8 },
    /// The threshold is not in `(0, e - 1)`: at or below 0 every step strains,
    /// at or above `e - 1` none can (SH Proposition 1).
    ThresholdOutOfRange { raw: i64 },
    /// No threshold was supplied. Its value is measured by PR-SPEC-1
    /// (`H-REGULATOR-01`), so no throttle can be answered.
    ThresholdNotMeasured,
    /// A share in the estimator's window is outside [0, 1].
    ShareOutOfRange { index: usize, raw: i64 },
    /// The estimator's window is longer than [`MAX_WINDOW`] differences.
    WindowTooLong { len: usize },
}

impl fmt::Display for HoldingRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let site = "regulator.holding";
        match *self {
            HoldingRefusal::CapOutOfRange { cap } => {
                write!(f, "{site}: cap {cap} is not in 1..={MAX_DRAFTS}")
            }
            HoldingRefusal::DraftedOverCap { drafted, cap } => {
                write!(f, "{site}: drafted {drafted} is over the cap {cap}")
            }
            HoldingRefusal::AcceptedOverDrafted { accepted, drafted } => {
                write!(f, "{site}: accepted {accepted} is over drafted {drafted}")
            }
            HoldingRefusal::ThresholdOutOfRange { raw } => {
                write!(f, "{site}: threshold raw {raw} is not in (0, e - 1)")
            }
            HoldingRefusal::ThresholdNotMeasured => write!(
                f,
                "{site}: the strain threshold is measured by PR-SPEC-1 and none was supplied ({})",
                HoleId::Regulator01
            ),
            HoldingRefusal::ShareOutOfRange { index, raw } => {
                write!(f, "{site}: share {index} raw {raw} is not in [0, 1]")
            }
            HoldingRefusal::WindowTooLong { len } => {
                write!(
                    f,
                    "{site}: window of {len} differences is over {MAX_WINDOW}"
                )
            }
        }
    }
}

impl std::error::Error for HoldingRefusal {}

impl From<HoldingRefusal> for OmError {
    fn from(r: HoldingRefusal) -> OmError {
        match r {
            HoldingRefusal::ThresholdNotMeasured => OmError::hole(HoleId::Regulator01),
            other => OmError::Refused(other.to_string()),
        }
    }
}

/// `base^n` by squaring, in a fixed order of truncating multiplies.
fn pow(base: Q32_31, mut n: u64) -> Q32_31 {
    let mut acc = Q32_31::ONE;
    let mut b = base;
    while n > 0 {
        if n & 1 == 1 {
            acc = mul(acc, b);
        }
        n >>= 1;
        if n > 0 {
            b = mul(b, b);
        }
    }
    acc
}

/// The largest raw `r` in `[0, 1]` with `r^TAU_SECS <= keep`, by bisection
/// on the integer power. Deterministic and bit-exact.
fn root_tau(keep: Q32_31) -> Q32_31 {
    let (mut lo, mut hi) = (0i64, ONE);
    while lo < hi {
        let mid = lo + (hi - lo + 1) / 2;
        if pow(Q32_31(mid), TAU_SECS).0 <= keep.0 {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Q32_31(lo)
}

/// One leaky pair, T and D, on one leak rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Valve {
    rho: Q32_31,
    keep: Q32_31,
    root: Q32_31,
    tension: Q32_31,
    drift: Q32_31,
}

impl Valve {
    fn new(rho: Q32_31) -> Valve {
        let keep = Q32_31(ONE - rho.0);
        Valve {
            rho,
            keep,
            root: root_tau(keep),
            tension: Q32_31::ZERO,
            drift: Q32_31::ZERO,
        }
    }

    /// The leak factor of the next step: `1 - rho`, or after a gap of
    /// `elapsed` seconds `(1 - rho)^max(1, elapsed / tau)`.
    fn factor(&self, gap: Option<u64>) -> Q32_31 {
        match gap {
            Some(s) if s >= TAU_SECS => {
                mul(pow(self.keep, s / TAU_SECS), pow(self.root, s % TAU_SECS))
            }
            _ => self.keep,
        }
    }

    fn step(&mut self, factor: Q32_31, u: Q32_31, v: Q32_31) {
        self.tension = Q32_31(mul(factor, self.tension).0 + u.0);
        self.drift = Q32_31(mul(factor, self.drift).0 + v.0);
    }

    pub fn rho(&self) -> Q32_31 {
        self.rho
    }
    /// The 60th root of `1 - rho` the wall-clock leak uses.
    pub fn root(&self) -> Q32_31 {
        self.root
    }
    pub fn tension(&self) -> Q32_31 {
        self.tension
    }
    pub fn drift(&self) -> Q32_31 {
        self.drift
    }

    /// `L = exp(rho D) - 1`, with `exp x = cosh x + sinh x` from the CORDIC.
    pub fn loss(&self) -> Q32_31 {
        let x = mul(self.rho, self.drift);
        let (ch, sh) = cosh_sinh(x);
        Q32_31(ch.0 + sh.0 - ONE)
    }
}

/// What the governor may do to a proposed draft, and all it may do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Throttle {
    /// Leave the proposed length.
    Keep,
    /// Shorten by [`SHORTEN_BY`] tokens (the slow valve strained).
    Shorter,
    /// Draft nothing this step (the fast valve strained).
    Stop,
}

impl Throttle {
    /// The length after the throttle. Never above `proposed`.
    pub fn apply(self, proposed: u8) -> u8 {
        match self {
            Throttle::Keep => proposed,
            Throttle::Shorter => proposed.saturating_sub(SHORTEN_BY),
            Throttle::Stop => 0,
        }
    }
}

/// One recorded input. A run is a list of these; replay is their fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// One decode step of a request.
    Step { drafted: u8, accepted: u8, cap: u8 },
    /// The wall time between two requests, whole seconds, as recorded.
    Gap { elapsed_secs: u64 },
}

/// The governor: a slow and a fast valve on one threshold, the share and the
/// acceptance estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Governor {
    slow: Valve,
    fast: Valve,
    threshold: Option<Q32_31>,
    share: Option<Q32_31>,
    acceptance: Option<Q32_31>,
    pending_gap: Option<u64>,
    steps: u64,
}

impl Governor {
    /// A rested governor. `threshold` is the measured strain line (PR-SPEC-1)
    /// or `None` while it is not measured.
    pub fn new(threshold: Option<Q32_31>) -> Result<Governor, HoldingRefusal> {
        if let Some(t) = threshold {
            let (ch, sh) = cosh_sinh(Q32_31::ONE);
            let e_minus_one = ch.0 + sh.0 - ONE;
            if t.0 <= 0 || t.0 >= e_minus_one {
                return Err(HoldingRefusal::ThresholdOutOfRange { raw: t.0 });
            }
        }
        Ok(Governor {
            slow: Valve::new(RHO_SLOW),
            fast: Valve::new(RHO_FAST),
            threshold,
            share: None,
            acceptance: None,
            pending_gap: None,
            steps: 0,
        })
    }

    /// Fold one event.
    pub fn apply(&mut self, event: Event) -> Result<(), HoldingRefusal> {
        match event {
            Event::Step {
                drafted,
                accepted,
                cap,
            } => self.step(drafted, accepted, cap),
            Event::Gap { elapsed_secs } => {
                self.gap(elapsed_secs);
                Ok(())
            }
        }
    }

    /// Record a gap between requests. Two gaps before a step add up.
    pub fn gap(&mut self, elapsed_secs: u64) {
        let total = self.pending_gap.unwrap_or(0).saturating_add(elapsed_secs);
        self.pending_gap = Some(total);
    }

    /// One decode step. Refused inputs change nothing.
    pub fn step(&mut self, drafted: u8, accepted: u8, cap: u8) -> Result<(), HoldingRefusal> {
        if cap == 0 || u32::from(cap) > u32::from(MAX_DRAFTS) {
            return Err(HoldingRefusal::CapOutOfRange { cap });
        }
        if drafted > cap {
            return Err(HoldingRefusal::DraftedOverCap { drafted, cap });
        }
        if accepted > drafted {
            return Err(HoldingRefusal::AcceptedOverDrafted { accepted, drafted });
        }
        let gap = self.pending_gap.take();
        let (u, v) = if drafted == 0 {
            (Q32_31::ZERO, Q32_31::ZERO)
        } else {
            let share = Q32_31((i64::from(accepted) << 31) / i64::from(drafted));
            let delta = match self.share {
                Some(prev) => (share.0 - prev.0).abs(),
                None => 0,
            };
            self.share = Some(share);
            self.acceptance = Some(match self.acceptance {
                None => share,
                Some(a) => Q32_31(a.0 + mul(RHO_SLOW, Q32_31(share.0 - a.0)).0),
            });
            let u = (i64::from(drafted) << 31) / i64::from(cap);
            (Q32_31(u.min(ONE)), drift_increment(delta.min(ONE), drafted))
        };
        let fs = self.slow.factor(gap);
        let ff = self.fast.factor(gap);
        self.slow.step(fs, u, v);
        self.fast.step(ff, u, v);
        self.steps += 1;
        Ok(())
    }

    pub fn slow(&self) -> &Valve {
        &self.slow
    }
    pub fn fast(&self) -> &Valve {
        &self.fast
    }
    pub fn steps(&self) -> u64 {
        self.steps
    }
    /// The last accepted share, null before the first drafted step.
    pub fn share(&self) -> Option<Q32_31> {
        self.share
    }
    /// The acceptance estimate, null before the first drafted step.
    pub fn acceptance(&self) -> Option<Q32_31> {
        self.acceptance
    }

    /// The throttle against the one threshold: fast strained stops, slow
    /// strained alone shortens, otherwise keep. Strained is `L > threshold`.
    pub fn throttle(&self) -> Result<Throttle, HoldingRefusal> {
        let t = self.threshold.ok_or(HoldingRefusal::ThresholdNotMeasured)?;
        Ok(if self.fast.loss().0 > t.0 {
            Throttle::Stop
        } else if self.slow.loss().0 > t.0 {
            Throttle::Shorter
        } else {
            Throttle::Keep
        })
    }

    /// The canonical bytes of the state, big-endian, fields in a fixed order.
    /// A null is a 0 byte; a value is a 1 byte and the value.
    pub fn encode(&self) -> Vec<u8> {
        fn opt(out: &mut Vec<u8>, v: Option<i64>) {
            match v {
                None => out.push(0),
                Some(x) => {
                    out.push(1);
                    out.extend_from_slice(&x.to_be_bytes());
                }
            }
        }
        let mut out = Vec::with_capacity(128);
        out.extend_from_slice(b"om-holding");
        out.push(1);
        out.extend_from_slice(&self.steps.to_be_bytes());
        for v in [&self.slow, &self.fast] {
            for x in [v.rho, v.root, v.tension, v.drift] {
                out.extend_from_slice(&x.0.to_be_bytes());
            }
        }
        opt(&mut out, self.threshold.map(|q| q.0));
        opt(&mut out, self.share.map(|q| q.0));
        opt(&mut out, self.acceptance.map(|q| q.0));
        match self.pending_gap {
            None => out.push(0),
            Some(s) => {
                out.push(1);
                out.extend_from_slice(&s.to_be_bytes());
            }
        }
        out
    }
}

/// The governor a recorded run reaches: a pure fold of the events.
pub fn replay(threshold: Option<Q32_31>, events: &[Event]) -> Result<Governor, HoldingRefusal> {
    let mut g = Governor::new(threshold)?;
    for e in events {
        g.apply(*e)?;
    }
    Ok(g)
}

/// Why [`estimate_rho`] answers null.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotEstimable {
    /// Fewer than three differences: no lag-one covariance.
    TooFew,
    /// `sigma_v^2 = -Cov(d_k, d_(k+1))` is not positive.
    NoNoise,
    /// `sigma_w^2 = Var(d) - 2 sigma_v^2` is not positive: the window reads as
    /// noise, as an anti-persistent oscillation does (HA finding 7).
    NoDrift,
    /// `sigma_w^2` does not clear `3 Var(d) / sqrt(n)` (SH line 137).
    BelowFloor,
    /// The window is non-null, and fewer than [`CALIBRATION_PERSISTENCE`]
    /// consecutive non-null windows have been seen. Not zero.
    Unpersisted,
}

/// The rho readout: an estimate, or null with its reason. Null is not zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RhoEstimate {
    NotYetEstimable(NotEstimable),
    Estimated(Q32_31),
}

/// `w · min(|Δκ|, 1) / sqrt(drafted)` in Q32.31. `clamped` is already
/// `min(|Δκ|, 1)`. `w = 1`: a step reports no precision. `drafted = 0` is not
/// a divisor. The square root is `isqrt(drafted · 2^62)`, which is
/// `sqrt(drafted)` in Q32.31.
fn drift_increment(clamped: i64, drafted: u8) -> Q32_31 {
    if drafted == 0 || clamped <= 0 {
        return Q32_31::ZERO;
    }
    let root = isqrt(u128::from(drafted) << 62);
    if root == 0 {
        return Q32_31::ZERO;
    }
    let raw = (u128::from(clamped as u64) << 31) / root;
    Q32_31(raw.min(u128::from(ONE as u64)) as i64)
}

fn isqrt(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = n;
    let mut y = x.div_ceil(2);
    while y < x {
        x = y;
        y = (x + n / x) / 2;
    }
    x
}

/// The steady-state Kalman gain of the local-level model for `q =
/// (sigma_w / sigma_v)^2`: `p / (p + 1)`, `p = (q + sqrt(q^2 + 4q)) / 2`
/// (SH line 109). `q` at or below zero answers zero.
pub fn kalman_gain(q: Q32_31) -> Q32_31 {
    if q.0 <= 0 {
        return Q32_31::ZERO;
    }
    let qr = q.0 as u128;
    // q^2 + 4q in raw^2 units (scale 2^62).
    let inner = qr * qr + 4 * qr * (ONE as u128);
    let p = (qr + isqrt(inner)) / 2;
    Q32_31(((p << 31) / (p + ONE as u128)) as i64)
}

/// SH §3.3's estimator over a recorded window of shares in [0, 1].
pub fn estimate_rho(shares: &[Q32_31]) -> Result<RhoEstimate, HoldingRefusal> {
    for (index, s) in shares.iter().enumerate() {
        if s.0 < 0 || s.0 > ONE {
            return Err(HoldingRefusal::ShareOutOfRange { index, raw: s.0 });
        }
    }
    let n = shares.len().saturating_sub(1);
    if n > MAX_WINDOW {
        return Err(HoldingRefusal::WindowTooLong { len: n });
    }
    if n < 3 {
        return Ok(RhoEstimate::NotYetEstimable(NotEstimable::TooFew));
    }
    let ni = n as i128;
    let d: Vec<i128> = shares
        .windows(2)
        .map(|w| i128::from(w[1].0) - i128::from(w[0].0))
        .collect();
    let s1: i128 = d.iter().sum();
    // e_k = n (d_k - mean), exact in integers.
    let e: Vec<i128> = d.iter().map(|x| ni * x - s1).collect();
    let sum_sq: i128 = e.iter().map(|x| x * x).sum();
    let sum_lag: i128 = e.windows(2).map(|w| w[0] * w[1]).sum();
    // Var(d) and Cov(d_k, d_(k+1)) as raw Q32.31.
    let var = (sum_sq / (ni * ni * ni)) >> 31;
    let cov = (sum_lag / ((ni - 1) * ni * ni)) >> 31;
    let sv2 = -cov;
    if sv2 <= 0 {
        return Ok(RhoEstimate::NotYetEstimable(NotEstimable::NoNoise));
    }
    let sw2 = var - 2 * sv2;
    if sw2 <= 0 {
        return Ok(RhoEstimate::NotYetEstimable(NotEstimable::NoDrift));
    }
    // sw2 > 3 var / sqrt(n)  <=>  sw2^2 n > 9 var^2 (both sides positive).
    if sw2 * sw2 * ni <= BARTLETT_FACTOR * BARTLETT_FACTOR * var * var {
        return Ok(RhoEstimate::NotYetEstimable(NotEstimable::BelowFloor));
    }
    let q = (sw2 << 31) / sv2;
    let q = Q32_31(q.min(i128::from(i64::MAX)) as i64);
    Ok(RhoEstimate::Estimated(kalman_gain(q)))
}

/// The streak of consecutive non-null windows. A rho hat is surfaced only
/// after [`CALIBRATION_PERSISTENCE`] of them. A null window clears the streak.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RhoPersistence {
    streak: u8,
    last: Option<Q32_31>,
}

impl RhoPersistence {
    /// Takes one window and answers it, except that an estimate is answered
    /// [`NotEstimable::Unpersisted`] until [`CALIBRATION_PERSISTENCE`] of them
    /// have come in a row.
    pub fn observe(&mut self, window: RhoEstimate) -> RhoEstimate {
        match window {
            RhoEstimate::Estimated(value) => {
                self.streak = self.streak.saturating_add(1);
                self.last = Some(value);
                if self.streak >= CALIBRATION_PERSISTENCE {
                    RhoEstimate::Estimated(value)
                } else {
                    RhoEstimate::NotYetEstimable(NotEstimable::Unpersisted)
                }
            }
            null => {
                self.streak = 0;
                self.last = None;
                null
            }
        }
    }

    pub fn streak(&self) -> u8 {
        self.streak
    }
}

#[test]
fn zero_cap_refuses_an_empty_draft_without_changing_the_governor() {
    let mut governor = Governor::new(None).unwrap();
    let before = governor;
    assert_eq!(
        governor.step(0, 0, 0),
        Err(HoldingRefusal::CapOutOfRange { cap: 0 })
    );
    assert_eq!(governor, before);
    governor.step(0, 0, 1).unwrap();
}
