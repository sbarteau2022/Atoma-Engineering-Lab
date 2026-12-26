//! The clock as an instrument: the surprise a cycle retired, as a bounded push
//! on the lock offset, and the window readings of a series (packet FLUX-CLK-1).
//!
//! Provenance: written in this repository (packet FLUX-CLK-1, ONE_MIND.md
//! 3.7.1 W6, L7a, L7b; card evidence/review/flux-r22.txt). No source file is
//! carried.
//!
//! Postulate P-FLUX. A verified cycle retires `s = ln p' - ln p` nats of the
//! outcome that occurred (L7a, signed). It pushes the offset `psi` of a 2:1
//! clock by `D = beta K exp(-max(s, 0) / s0)`, and the clock answers
//! `psi' = psi + D - K sin psi`. A cycle that retired much pushes about 0. A
//! cycle that retired nothing pushes `beta K`, just inside the lock edge. A
//! cycle with no probability (L7b) moves nothing and is counted.
//!
//! What this is and is not (the card's bound, part 4.7). `psi` after `w`
//! steps is a function of the first `w` pushes and of nothing else, so any
//! rule that reads `psi` is a rule on the push series: the clock can lose what
//! the series holds and cannot add to it. To first order `psi` is an
//! exponentially weighted mean of the pushes. The module therefore gives the
//! same [`Window`] readings for any series, so that the offset, the surprise
//! retired and the push can be read side by side. It reads; it sets no
//! threshold and raises no alarm.
//!
//! With `0 <= D <= beta K < K < 1` the offset stays in `[0, asin(beta)]` for
//! ever (the map is increasing in both arguments and fixes both ends), so the
//! lock cannot slip. A slip is refused by name as a fault and is not a signal.
//!
//! No `f64` evolves in a state or is held in a reading; the clock's
//! arguments are `f64` and never change. The push crosses
//! [`StateQ::advance`] as an `f64` that carries its Q32.31 bits exactly.

use crate::clock::{self, Advance, Clock, StateQ};
use om_fixed::cordic::{div, exp_neg, from_f64, ln, mul};
use om_ir::q32::Q32_31;
use om_ir::surprise::{NoSurprise, Surprise};
use std::collections::VecDeque;

/// Shortest window.
pub const MIN_WINDOW: usize = 4;
/// Longest window.
pub const MAX_WINDOW: usize = 1024;
/// Largest `|raw|` a window sample may have (`2^40`, 512 as a value).
pub const MAX_SAMPLE: i64 = 1 << 40;

/// Why a call was refused. The name is the cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// `K` not finite, not in `(0, 1)`, or 0 or 1 in Q32.31.
    Coupling,
    /// `beta` not finite, not in `(0, 1)`, or `beta K` is zero or equals `K`
    /// in Q32.31.
    Margin,
    /// `s0` not finite, not positive, zero in Q32.31, or past its range.
    Scale,
    /// Window length outside `MIN_WINDOW..=MAX_WINDOW`.
    Window,
    /// The receipt has no surprise field. Not read as zero.
    Absent,
    /// `p` or `p'` is not positive in Q32.31.
    Probability,
    /// `|sample| >= MAX_SAMPLE`.
    Sample,
    /// A step count overflowed.
    Count,
    /// `|step| + K >= pi`. The sampling gate trips when one advance reaches
    /// half a turn, and with a push in `[0, beta K]` the advance is within
    /// `K` of `step`; a step this large could stall the stream on its data.
    Step,
    /// The state was started by a `Flux` with other arguments. Its bound is
    /// that one's, so stepping it with this one would prove nothing.
    Flux,
    /// The push left `[0, beta K]`. The exponential never does; a fault in it
    /// is refused here and not passed on as a legal push.
    Push,
    /// The lock or the sampling gate slipped at this position. For the lock,
    /// a push inside `[0, beta K]` cannot do this (FX-1); for the gate,
    /// [`Flux::new`] refuses the steps that could ([`Refuse::Step`]). So this
    /// is a fault, and it is reported, not counted.
    Slip { position: u64 },
    /// The clock refused (its own cause is kept).
    Clock(clock::Refuse),
}

/// The arguments of P-FLUX. Built only by [`Flux::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flux {
    /// Detuning 0 and no disturbance of its own: the push is the only drive.
    clock: Clock,
    /// `beta K`.
    bound: Q32_31,
    /// `s0`, in nats.
    scale: Q32_31,
}

impl Flux {
    /// `step` is the clock's undisturbed fast advance; it does not move the
    /// offset. `coupling` is `K` in `(0, 1)`, `margin` is `beta` in `(0, 1)`,
    /// `scale` is `s0 > 0` nats. None has a default.
    pub fn new(step: f64, coupling: f64, margin: f64, scale: f64) -> Result<Self, Refuse> {
        if !coupling.is_finite() || coupling <= 0.0 || coupling >= 1.0 {
            return Err(Refuse::Coupling);
        }
        if !margin.is_finite() || margin <= 0.0 || margin >= 1.0 {
            return Err(Refuse::Margin);
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Refuse::Scale);
        }
        let k = from_f64(coupling);
        // A K that rounds to 1 in Q32.31 is not inside (0, 1) there.
        if k.0 <= 0 || k.0 >= Q32_31::ONE.0 {
            return Err(Refuse::Coupling);
        }
        if !step.is_finite() || step.abs() + coupling >= std::f64::consts::PI {
            return Err(Refuse::Step);
        }
        let bound = mul(from_f64(margin), k);
        if bound.0 <= 0 || bound.0 >= k.0 {
            return Err(Refuse::Margin);
        }
        // `from_f64` saturates: every scale past the range would be one
        // instrument under many names.
        let scale = from_f64(scale);
        if scale.0 <= 0 || scale.0 == i64::MAX {
            return Err(Refuse::Scale);
        }
        let clock = Clock::new(step, coupling, 0.0, 0.0).map_err(Refuse::Clock)?;
        Ok(Self {
            clock,
            bound,
            scale,
        })
    }

    /// `beta K`: the push of a cycle that retired nothing.
    pub fn bound(&self) -> Q32_31 {
        self.bound
    }

    /// `ln p' - ln p`, signed, in nats. `Ok(None)` for a receipt that names no
    /// probability. A receipt with no surprise field and a probability that is
    /// not positive are refused.
    pub fn retired(surprise: Surprise) -> Result<Option<Q32_31>, Refuse> {
        match surprise {
            Surprise::Absent => Err(Refuse::Absent),
            Surprise::None(_) => Ok(None),
            Surprise::Ratio { before, after } => {
                let after = ln(after).map_err(|_| Refuse::Probability)?;
                let before = ln(before).map_err(|_| Refuse::Probability)?;
                after
                    .0
                    .checked_sub(before.0)
                    .map(|raw| Some(Q32_31(raw)))
                    .ok_or(Refuse::Probability)
            }
        }
    }

    /// `beta K exp(-max(s, 0) / s0)`, equal to `bound()` for every `s <= 0`:
    /// less than none is none. The exponential is the CORDIC's and is not
    /// clamped here. No argument is known on which it leaves `[0, 1]` (the
    /// R15 review of this packet tried 4.2 million); if it ever does, the
    /// step refuses the push by name ([`Refuse::Push`]). `s / s0` saturates
    /// at the top of Q32.31 for a scale of a few units, where the
    /// exponential is 0, the right limit. A push under one unit of `2^-31`
    /// is 0, and a zero push is a valid push.
    pub fn push(&self, retired: Q32_31) -> Q32_31 {
        if retired.0 <= 0 {
            return self.bound;
        }
        mul(self.bound, exp_neg(div(retired, self.scale)))
    }

    /// Offset 0, no step taken.
    pub fn start(&self) -> FluxState {
        FluxState {
            flux: *self,
            state: self.clock.start_q(),
            steps: 0,
            ratio_steps: 0,
        }
    }
}

/// A push is taken only inside `[0, bound]`.
fn admit(push: Q32_31, bound: Q32_31) -> Result<Q32_31, Refuse> {
    if push.0 < 0 || push.0 > bound.0 {
        return Err(Refuse::Push);
    }
    Ok(push)
}

/// What one counted step did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pushed {
    /// The cycle retired `retired` nats and pushed the offset by `push`.
    Ratio { retired: Q32_31, push: Q32_31 },
    /// No advance. The reason the receipt gave is kept.
    Held(NoSurprise),
}

/// One counted step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluxReceipt {
    /// 1 for the first step counted, held steps included.
    pub index: u64,
    pub pushed: Pushed,
    /// The offset after the step.
    pub offset: Q32_31,
}

/// One stream's clock and its counts.
#[derive(Clone, Debug, PartialEq)]
pub struct FluxState {
    /// The arguments it was started with. Its bound is theirs.
    flux: Flux,
    state: StateQ,
    steps: u64,
    ratio_steps: u64,
}

impl FluxState {
    /// One committed outcome. A ratio advances the clock once by its push; a
    /// slip of the lock or of the sampling gate is [`Refuse::Slip`]; a `flux`
    /// other than the one that started this state is [`Refuse::Flux`]. A receipt
    /// with no probability advances nothing and is counted. On any refusal the
    /// state, its counts included, is the one before the call.
    pub fn step(&mut self, flux: &Flux, surprise: Surprise) -> Result<FluxReceipt, Refuse> {
        if *flux != self.flux {
            return Err(Refuse::Flux);
        }
        let index = self.steps.checked_add(1).ok_or(Refuse::Count)?;
        let Some(retired) = Flux::retired(surprise)? else {
            let Surprise::None(reason) = surprise else {
                return Err(Refuse::Absent);
            };
            let offset = self.offset()?;
            self.steps = index;
            return Ok(FluxReceipt {
                index,
                pushed: Pushed::Held(reason),
                offset,
            });
        };
        let ratio_steps = self.ratio_steps.checked_add(1).ok_or(Refuse::Count)?;
        let push = admit(flux.push(retired), flux.bound)?;
        let mut next = self.state.clone();
        match next
            .advance(flux.clock, push.to_f64())
            .map_err(Refuse::Clock)?
        {
            Advance::Held { .. } => {}
            Advance::Slipped { position, .. } | Advance::LockSlipped { position, .. } => {
                return Err(Refuse::Slip { position });
            }
        }
        let offset = next.offset_q().map_err(Refuse::Clock)?;
        self.state = next;
        self.steps = index;
        self.ratio_steps = ratio_steps;
        Ok(FluxReceipt {
            index,
            pushed: Pushed::Ratio { retired, push },
            offset,
        })
    }

    /// Steps counted, held ones included.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Steps that advanced the clock.
    pub fn ratio_steps(&self) -> u64 {
        self.ratio_steps
    }

    /// The offset now.
    pub fn offset(&self) -> Result<Q32_31, Refuse> {
        self.state.offset_q().map_err(Refuse::Clock)
    }
}

/// Lag-1 autocorrelation of a full window, or why there is none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ac1 {
    Value(Q32_31),
    /// Every sample is equal, so there is no spread to correlate. Not zero.
    Flat,
}

/// The readings of one full window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowStats {
    /// Floor of the mean.
    pub mean: Q32_31,
    /// Population variance, floored.
    pub variance: Q32_31,
    pub ac1: Ac1,
}

/// The last `n` samples of a series. Every reading is recounted from the kept
/// samples in `i128`, so nothing drifts however long the series runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Window {
    n: usize,
    samples: VecDeque<i64>,
}

impl Window {
    pub fn new(n: usize) -> Result<Self, Refuse> {
        if !(MIN_WINDOW..=MAX_WINDOW).contains(&n) {
            return Err(Refuse::Window);
        }
        Ok(Self {
            n,
            samples: VecDeque::with_capacity(n),
        })
    }

    /// Keeps the sample and drops the oldest once `n` are held. A sample of
    /// magnitude `MAX_SAMPLE` or more is refused and the window is unchanged.
    pub fn push(&mut self, sample: Q32_31) -> Result<(), Refuse> {
        if sample.0.unsigned_abs() >= MAX_SAMPLE.unsigned_abs() {
            return Err(Refuse::Sample);
        }
        if self.samples.len() == self.n {
            self.samples.pop_front();
        }
        self.samples.push_back(sample.0);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// `None` until `n` samples are held. With `x_1 .. x_n` the kept raw
    /// samples, oldest first, `s1` their sum and `e_t = n x_t - s1`:
    /// `den = sum e_t^2`, `num = sum over t >= 2 of e_t e_(t-1)`;
    /// the mean is `floor(s1 / n)`, the variance `floor(den / n^3)` in raw
    /// squares shifted down 31 bits, and the autocorrelation
    /// `floor(num 2^31 / den)`, or [`Ac1::Flat`] when `den` is 0. With
    /// `|x| < 2^40` and `n <= 1024` every sum fits `i128`; where `den` has
    /// more than 95 bits both sums are shifted down together first.
    pub fn stats(&self) -> Option<WindowStats> {
        if self.samples.len() != self.n {
            return None;
        }
        let n = i128::try_from(self.n).ok()?;
        let s1: i128 = self.samples.iter().map(|x| i128::from(*x)).sum();
        let (mut den, mut num, mut prev) = (0i128, 0i128, None::<i128>);
        for x in &self.samples {
            let e = n * i128::from(*x) - s1;
            den += e * e;
            if let Some(p) = prev {
                num += e * p;
            }
            prev = Some(e);
        }
        let mean = i64::try_from(s1.div_euclid(n)).ok()?;
        let variance = i64::try_from((den / (n * n * n)) >> 31).ok()?;
        let ac1 = if den == 0 {
            Ac1::Flat
        } else {
            let bits = 128 - den.leading_zeros();
            let k = bits.saturating_sub(95);
            let q = ((num >> k) << 31).div_euclid(den >> k);
            Ac1::Value(Q32_31(i64::try_from(q).ok()?))
        };
        Some(WindowStats {
            mean: Q32_31(mean),
            variance: Q32_31(variance),
            ac1,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A push above `K` is one [`Flux::new`] can never return. Built here by
    /// hand, it drives the offset over the lock edge, and the step that slips
    /// is refused with its position and leaves the state as it was.
    #[test]
    fn flux_slip_is_refused_by_name() {
        let mut flux = Flux::new(0.1, 0.16, 0.95, 0.5).unwrap();
        flux.bound = from_f64(0.176);
        let stall = Surprise::Ratio {
            before: Q32_31::HALF,
            after: Q32_31::HALF,
        };
        let mut state = flux.start();
        let mut slipped = None;
        for _ in 0..200 {
            let before = state.clone();
            match state.step(&flux, stall) {
                Ok(_) => {}
                Err(refusal) => {
                    assert_eq!(state, before, "a refused step changes nothing");
                    slipped = Some(refusal);
                    break;
                }
            }
        }
        let Some(Refuse::Slip { position }) = slipped else {
            panic!("an overdriven clock must slip within 200 steps: {slipped:?}");
        };
        assert_eq!(position, state.ratio_steps());
        assert!(position > 20, "the slip takes many steps to build");
        // The offset it stopped at is past a quarter turn: over the edge, where
        // no push inside the bound can take it.
        assert!(state.offset().unwrap().to_f64() > std::f64::consts::FRAC_PI_2);
    }

    /// The step count cannot wrap: at its last value the next step is refused
    /// and the state is unchanged (R15 review F8, mutant R-14).
    #[test]
    fn flux_step_count_refuses_at_its_end() {
        let flux = Flux::new(0.1, 0.16, 0.95, 0.5).unwrap();
        let stall = Surprise::Ratio {
            before: Q32_31::HALF,
            after: Q32_31::HALF,
        };
        let mut state = flux.start();
        state.steps = u64::MAX;
        let before = state.clone();
        assert_eq!(state.step(&flux, stall), Err(Refuse::Count));
        assert_eq!(state, before);
        let mut state = flux.start();
        state.ratio_steps = u64::MAX;
        let before = state.clone();
        assert_eq!(state.step(&flux, stall), Err(Refuse::Count));
        assert_eq!(state, before);
    }

    /// The range check on a push, on the values it guards. No argument is
    /// known that sends a push out of range through [`Flux::push`], so the
    /// check is tested where it stands (R15 review F6).
    #[test]
    fn flux_push_range_is_checked() {
        let flux = Flux::new(0.1, 0.16, 0.95, 0.5).unwrap();
        let bound = flux.bound;
        assert_eq!(admit(Q32_31(0), bound), Ok(Q32_31(0)));
        assert_eq!(admit(bound, bound), Ok(bound));
        assert_eq!(admit(Q32_31(-1), bound), Err(Refuse::Push));
        assert_eq!(admit(Q32_31(bound.0 + 1), bound), Err(Refuse::Push));
        // Every push the instrument makes is admitted.
        for raw in [i64::MIN, -1, 0, 1, 1 << 20, 1 << 31, 1 << 40, i64::MAX] {
            assert_eq!(
                admit(flux.push(Q32_31(raw)), bound),
                Ok(flux.push(Q32_31(raw)))
            );
        }
    }
}
