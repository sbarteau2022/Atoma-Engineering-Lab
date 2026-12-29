//! The D-2 clock (ONE_MIND.md §3.7.1 Part W, §3.7.4 F-1, F-2, F-7, F-9).
//!
//! Provenance: written in this repository (packet P6-03, ONE_MIND.md §3.7.1
//! Part W). No source file is carried.
//!
//! Two phases and the lock `ψ = θ_f − LOCK · θ_s`. The undisturbed fast
//! step, the coupling `K`, the detuning `D` and the disturbance size `σ`
//! are arguments. None has a default. `LOCK` is the ratio this packet
//! names, not a stand-in for some other ratio.
//!
//! The offset obeys `ψ' = ψ + D − K sin ψ + ξ`. The undisturbed motion
//! advances the slow phase by `step / LOCK` and the fast phase by `step`,
//! so it does not move `ψ`. `D`, the coupling and the disturbance `ξ` are
//! applied on the fast phase. One `K` is not split into two couplings.
//!
//! A fast step of magnitude at least π is [`Advance::Slipped`] and names
//! the position. The step is still applied; it is not wrapped away. A
//! constant step of that size is refused by [`Clock::new`]. Winding counts
//! are integers kept beside the phases. The phase is advanced by the step,
//! never by `floor` of a turn index.
//!
//! This packet trains nothing and measures no quality.

use crate::checked;
use om_fixed::cordic::{atan2, from_f64, mul, sin};
use om_ir::q32::Q32_31;

/// The lock this packet names: `ψ = θ_f − LOCK · θ_s`.
pub const LOCK: u32 = 2;

const TAU: f64 = 2.0 * std::f64::consts::PI;

/// Why a call was refused. The name is the cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// The undisturbed fast step was not finite, or its magnitude was at least π.
    Step,
    /// The coupling `K` was not finite, or it was negative. Zero is the uncoupled step.
    Coupling,
    /// The detuning `D` was not finite.
    Detuning,
    /// The disturbance size `σ` was not finite, or it was negative.
    Disturbance,
    /// A disturbance, an offset or a step was not finite, or a count overflowed.
    Input,
    /// An argument of a Q32.31 path is `2^32` or more in size, which it can
    /// not hold.
    Range,
    /// No fixed point to lock to: `K = 0` or `|D| > K`. From
    /// [`Clock::contraction`] and what calls it, also a fixed point that does
    /// not contract: `|D| = K`, or `√(K² − D²) ≥ 2`.
    Unlocked,
    /// The clock passed to the step is not the one that started this state.
    Clock,
}

/// One position of the clock. The caller has to read it: a slip is not silent.
#[must_use = "a slip is a loud event; the caller has to read it"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Advance {
    /// The fast step stayed strictly below π in magnitude.
    Held {
        position: u64,
        fast_step: f64,
        slow_step: f64,
    },
    /// The fast step had magnitude at least π. `position` is where it happened.
    /// This is the sampling gate (A2, W5). If the lock also moved a turn on
    /// this step, [`State::lock_slips`] counts it.
    Slipped {
        position: u64,
        fast_step: f64,
        slow_step: f64,
    },
    /// The lock slipped (W6): the fast step stayed below π, and `ψ` left the
    /// turn it was held on for another. `from_turn` and `to_turn` are the
    /// nearest whole turns of `ψ` before and after the step at `position`.
    LockSlipped {
        position: u64,
        fast_step: f64,
        slow_step: f64,
        from_turn: i64,
        to_turn: i64,
    },
}

impl Advance {
    pub fn position(self) -> u64 {
        match self {
            Advance::Held { position, .. }
            | Advance::Slipped { position, .. }
            | Advance::LockSlipped { position, .. } => position,
        }
    }

    pub fn fast_step(self) -> f64 {
        match self {
            Advance::Held { fast_step, .. }
            | Advance::Slipped { fast_step, .. }
            | Advance::LockSlipped { fast_step, .. } => fast_step,
        }
    }

    pub fn slow_step(self) -> f64 {
        match self {
            Advance::Held { slow_step, .. }
            | Advance::Slipped { slow_step, .. }
            | Advance::LockSlipped { slow_step, .. } => slow_step,
        }
    }

    /// The sampling gate: the fast step had magnitude at least π.
    pub fn slipped(self) -> bool {
        matches!(self, Advance::Slipped { .. })
    }

    /// The lock moved to another turn while the fast step stayed below π.
    pub fn lock_slipped(self) -> bool {
        matches!(self, Advance::LockSlipped { .. })
    }
}

/// Arguments of the clock. Construct only with [`Clock::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clock {
    step: f64,
    coupling: f64,
    detuning: f64,
    sigma: f64,
}

impl Clock {
    /// `step` is the undisturbed fast advance, in radians. `|step| ≥ π` is refused.
    /// `coupling` is `K ≥ 0`. `detuning` is `D`. `sigma` is `σ ≥ 0`.
    pub fn new(step: f64, coupling: f64, detuning: f64, sigma: f64) -> Result<Self, Refuse> {
        if !step.is_finite() || step.abs() >= std::f64::consts::PI {
            return Err(Refuse::Step);
        }
        if !coupling.is_finite() || coupling < 0.0 {
            return Err(Refuse::Coupling);
        }
        if !detuning.is_finite() {
            return Err(Refuse::Detuning);
        }
        if !sigma.is_finite() || sigma < 0.0 {
            return Err(Refuse::Disturbance);
        }
        Ok(Self {
            step,
            coupling,
            detuning,
            sigma,
        })
    }

    pub fn step(self) -> f64 {
        self.step
    }

    pub fn coupling(self) -> f64 {
        self.coupling
    }

    pub fn detuning(self) -> f64 {
        self.detuning
    }

    pub fn sigma(self) -> f64 {
        self.sigma
    }

    /// `r = 1 − √(K² − D²)`. Refuses when the fixed point does not contract.
    pub fn contraction(self) -> Result<f64, Refuse> {
        if self.coupling == 0.0 || self.detuning.abs() > self.coupling {
            return Err(Refuse::Unlocked);
        }
        let r = 1.0 - (self.coupling * self.coupling - self.detuning * self.detuning).sqrt();
        // |r| < 1 is the contraction. Past √(K² − D²) = 2 the fixed point
        // repels and the width below would be the root of a negative number.
        if !r.is_finite() || r.abs() >= 1.0 {
            return Err(Refuse::Unlocked);
        }
        Ok(r)
    }

    /// Stationary spread `σ / √(1 − r²)` of F-2. The same refusal as [`Self::contraction`].
    pub fn hover_width(self) -> Result<f64, Refuse> {
        let r = self.contraction()?;
        Ok(self.sigma / (1.0 - r * r).sqrt())
    }

    /// Stable offset `asin(D / K)`.
    pub fn fixed_offset(self) -> Result<f64, Refuse> {
        if self.coupling == 0.0 || self.detuning.abs() > self.coupling {
            return Err(Refuse::Unlocked);
        }
        Ok((self.detuning / self.coupling).asin())
    }

    /// Both phases at zero, so `ψ = 0`. Position and both winding counts are zero.
    pub fn start(self) -> State {
        State {
            clock: self,
            fast: Phase::zero(),
            slow: Phase::zero(),
            position: 0,
            slips: 0,
            lock_slips: 0,
        }
    }

    /// `ψ` at [`Self::fixed_offset`], which is where check F1 starts.
    pub fn start_locked(self) -> Result<State, Refuse> {
        self.start_at(self.fixed_offset()?)
    }

    /// `ψ = offset`. Refuses a non-finite offset, or one whose turn count overflows.
    pub fn start_at(self, offset: f64) -> Result<State, Refuse> {
        if !offset.is_finite() {
            return Err(Refuse::Input);
        }
        let mut fast = Phase::zero();
        fast.add(offset)?;
        Ok(State {
            clock: self,
            fast,
            slow: Phase::zero(),
            position: 0,
            slips: 0,
            lock_slips: 0,
        })
    }

    pub fn start_q(self) -> StateQ {
        StateQ {
            clock: self,
            fast: PhaseQ::zero(),
            slow: PhaseQ::zero(),
            position: 0,
            slips: 0,
            lock_slips: 0,
        }
    }

    /// `ψ` at the locked offset `asin(D/K)`, found without the platform's
    /// math library: `atan2(x, √(1 − x²))` with `x = D/K`, where the division
    /// and the root are exact IEEE operations and the arctangent is the
    /// CORDIC of [`om_fixed`]. The bits are the same on every machine.
    /// Refused as [`Self::contraction`] is, so `|D| = K` is refused here and
    /// not by [`Self::start_locked`].
    pub fn start_locked_q(self) -> Result<StateQ, Refuse> {
        self.contraction()?;
        let x = self.detuning / self.coupling;
        let offset = atan2(from_f64(x), from_f64((1.0 - x * x).sqrt()));
        let mut fast = PhaseQ::zero();
        fast.add(offset)?;
        Ok(StateQ {
            clock: self,
            fast,
            slow: PhaseQ::zero(),
            position: 0,
            slips: 0,
            lock_slips: 0,
        })
    }

    pub fn start_at_q(self, offset: f64) -> Result<StateQ, Refuse> {
        if !offset.is_finite() {
            return Err(Refuse::Input);
        }
        let mut fast = PhaseQ::zero();
        fast.add(ranged(offset)?)?;
        Ok(StateQ {
            clock: self,
            fast,
            slow: PhaseQ::zero(),
            position: 0,
            slips: 0,
            lock_slips: 0,
        })
    }
}

/// F-9. The degree-2 kernel when the slow phase carries the first harmonic
/// and the fast phase the second: `3/2 + 2 cos d_s + 1/2 cos d_f`.
/// This is not a default of [`crate::kernel`].
pub fn two_oscillator_weight(d_slow: f64, d_fast: f64) -> f64 {
    1.5 + 2.0 * d_slow.cos() + 0.5 * d_fast.cos()
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Phase {
    frac: f64,
    wind: i64,
}

impl Phase {
    fn zero() -> Self {
        Self { frac: 0.0, wind: 0 }
    }

    /// Add `delta` and count the turns crossed. The fraction stays in `[0, τ)`.
    /// Whole turns are split off the step. The stored phase is not floored.
    fn add(&mut self, delta: f64) -> Result<(), Refuse> {
        let q = delta / TAU;
        if !q.is_finite() || q.abs() >= (i64::MAX as f64) {
            return Err(Refuse::Input);
        }
        let mut whole = q as i64;
        let mut rem = delta - (whole as f64) * TAU;
        if rem >= TAU {
            rem -= TAU;
            whole = whole.checked_add(1).ok_or(Refuse::Input)?;
        } else if rem < 0.0 {
            rem += TAU;
            whole = whole.checked_sub(1).ok_or(Refuse::Input)?;
        }
        self.wind = self.wind.checked_add(whole).ok_or(Refuse::Input)?;
        self.frac += rem;
        if self.frac >= TAU {
            self.frac -= TAU;
            self.wind = self.wind.checked_add(1).ok_or(Refuse::Input)?;
        } else if self.frac < 0.0 {
            self.frac += TAU;
            self.wind = self.wind.checked_sub(1).ok_or(Refuse::Input)?;
        }
        Ok(())
    }

    fn unwrapped(self) -> f64 {
        (self.wind as f64) * TAU + self.frac
    }
}

/// f64 state. The position index and both winding counts are kept.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    clock: Clock,
    fast: Phase,
    slow: Phase,
    position: u64,
    slips: u64,
    lock_slips: u64,
}

impl State {
    /// Steps taken so far. The event's position is this value minus one after a step.
    pub fn position(&self) -> u64 {
        self.position
    }

    /// Slips reported so far. Each slipped step increments this once.
    pub fn slips(&self) -> u64 {
        self.slips
    }

    /// Times the lock moved to another whole turn of `ψ` (W6).
    pub fn lock_slips(&self) -> u64 {
        self.lock_slips
    }

    /// Nearest whole turn of `ψ`.
    pub fn lock_turn(&self) -> Result<i64, Refuse> {
        let turn = (self.offset() / TAU).round();
        if !turn.is_finite() || turn.abs() >= 9.0e18 {
            return Err(Refuse::Input);
        }
        Ok(turn as i64)
    }

    pub fn offset(&self) -> f64 {
        let winds = self.fast.wind - i64::from(LOCK) * self.slow.wind;
        let frac = self.fast.frac - f64::from(LOCK) * self.slow.frac;
        (winds as f64) * TAU + frac
    }

    pub fn fast(&self) -> f64 {
        self.fast.frac
    }

    pub fn slow(&self) -> f64 {
        self.slow.frac
    }

    pub fn wind_fast(&self) -> i64 {
        self.fast.wind
    }

    pub fn wind_slow(&self) -> i64 {
        self.slow.wind
    }

    pub fn fast_unwrapped(&self) -> f64 {
        self.fast.unwrapped()
    }

    pub fn slow_unwrapped(&self) -> f64 {
        self.slow.unwrapped()
    }

    /// Advance one position by the disturbance `ξ` in radians.
    /// `ξ` is the sample. `σ` is not applied again.
    pub fn advance(&mut self, clock: Clock, disturbance: f64) -> Result<Advance, Refuse> {
        if clock != self.clock {
            return Err(Refuse::Clock);
        }
        if !disturbance.is_finite() {
            return Err(Refuse::Input);
        }
        let from_turn = self.lock_turn()?;
        let psi = self.offset();
        let dpsi = clock.detuning - clock.coupling * psi.sin() + disturbance;
        let slow_step = clock.step / f64::from(LOCK);
        let fast_step = slow_step * f64::from(LOCK) + dpsi;
        if !fast_step.is_finite() || !slow_step.is_finite() {
            return Err(Refuse::Input);
        }
        let slipped = fast_step.abs() >= std::f64::consts::PI;
        let mut fast = self.fast;
        let mut slow = self.slow;
        fast.add(fast_step)?;
        slow.add(slow_step)?;
        let position = self.position;
        let before = (self.fast, self.slow);
        self.fast = fast;
        self.slow = slow;
        let to_turn = match self.lock_turn() {
            Ok(turn) => turn,
            Err(refusal) => {
                (self.fast, self.slow) = before;
                return Err(refusal);
            }
        };
        self.position = self.position.checked_add(1).ok_or(Refuse::Input)?;
        if slipped {
            self.slips = self.slips.checked_add(1).ok_or(Refuse::Input)?;
        }
        if to_turn != from_turn {
            self.lock_slips = self.lock_slips.checked_add(1).ok_or(Refuse::Input)?;
        }
        Ok(if slipped {
            Advance::Slipped {
                position,
                fast_step,
                slow_step,
            }
        } else if to_turn != from_turn {
            Advance::LockSlipped {
                position,
                fast_step,
                slow_step,
                from_turn,
                to_turn,
            }
        } else {
            Advance::Held {
                position,
                fast_step,
                slow_step,
            }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PhaseQ {
    frac: Q32_31,
    wind: i64,
}

impl PhaseQ {
    fn zero() -> Self {
        Self {
            frac: Q32_31::ZERO,
            wind: 0,
        }
    }

    fn add(&mut self, delta: Q32_31) -> Result<(), Refuse> {
        let tau = from_f64(TAU).0;
        if tau <= 0 {
            return Err(Refuse::Input);
        }
        let mut whole = delta.0 / tau;
        let mut rem = delta.0 % tau;
        if rem < 0 {
            rem += tau;
            whole = whole.checked_sub(1).ok_or(Refuse::Input)?;
        }
        self.wind = self.wind.checked_add(whole).ok_or(Refuse::Input)?;
        let sum = self.frac.0.checked_add(rem).ok_or(Refuse::Input)?;
        if sum >= tau {
            self.frac = Q32_31(sum - tau);
            self.wind = self.wind.checked_add(1).ok_or(Refuse::Input)?;
        } else if sum < 0 {
            self.frac = Q32_31(sum + tau);
            self.wind = self.wind.checked_sub(1).ok_or(Refuse::Input)?;
        } else {
            self.frac = Q32_31(sum);
        }
        Ok(())
    }
}

/// `x` in Q32.31, or a refusal where [`from_f64`] would cut it down to the end
/// of the range.
fn ranged(x: f64) -> Result<Q32_31, Refuse> {
    checked::q(x).ok_or(Refuse::Range)
}

fn q_add(a: Q32_31, b: Q32_31) -> Result<Q32_31, Refuse> {
    checked::add(a, b).ok_or(Refuse::Input)
}

fn q_neg(a: Q32_31) -> Q32_31 {
    Q32_31(a.0.saturating_neg())
}

/// The same clock in Q32.31. `sin` is the CORDIC in [`om_fixed`].
#[derive(Clone, Debug, PartialEq)]
pub struct StateQ {
    clock: Clock,
    fast: PhaseQ,
    slow: PhaseQ,
    position: u64,
    slips: u64,
    lock_slips: u64,
}

impl StateQ {
    pub fn position(&self) -> u64 {
        self.position
    }

    pub fn slips(&self) -> u64 {
        self.slips
    }

    /// Times the lock moved to another whole turn of `ψ` (W6).
    pub fn lock_slips(&self) -> u64 {
        self.lock_slips
    }

    /// Nearest whole turn of `ψ`, from the raw bits.
    pub fn lock_turn(&self) -> Result<i64, Refuse> {
        let tau = from_f64(TAU).0;
        let raw = self.offset_raw()?;
        Ok(raw
            .checked_add(tau / 2)
            .ok_or(Refuse::Input)?
            .div_euclid(tau))
    }

    fn offset_raw(&self) -> Result<i64, Refuse> {
        let tau = from_f64(TAU).0;
        let fast = self
            .fast
            .wind
            .checked_mul(tau)
            .and_then(|w| w.checked_add(self.fast.frac.0))
            .ok_or(Refuse::Input)?;
        let slow = self
            .slow
            .wind
            .checked_mul(tau)
            .and_then(|w| w.checked_add(self.slow.frac.0))
            .ok_or(Refuse::Input)?;
        let scaled = i64::from(LOCK).checked_mul(slow).ok_or(Refuse::Input)?;
        fast.checked_sub(scaled).ok_or(Refuse::Input)
    }

    /// The offset in radians. `Err` means the kept winding no longer fits in `i64`.
    pub fn offset(&self) -> Result<f64, Refuse> {
        self.offset_raw().map(|raw| Q32_31(raw).to_f64())
    }

    /// The offset as Q32.31. The same refusal as [`StateQ::offset`].
    pub fn offset_q(&self) -> Result<Q32_31, Refuse> {
        self.offset_raw().map(Q32_31)
    }

    pub fn wind_fast(&self) -> i64 {
        self.fast.wind
    }

    pub fn wind_slow(&self) -> i64 {
        self.slow.wind
    }

    pub fn advance(&mut self, clock: Clock, disturbance: f64) -> Result<Advance, Refuse> {
        if clock != self.clock {
            return Err(Refuse::Clock);
        }
        if !disturbance.is_finite() {
            return Err(Refuse::Input);
        }
        let from_turn = self.lock_turn()?;
        let psi = Q32_31(self.offset_raw()?);
        let coupled = q_neg(mul(ranged(clock.coupling)?, sin(psi)));
        let dpsi = q_add(
            q_add(ranged(clock.detuning)?, coupled)?,
            ranged(disturbance)?,
        )?;
        let slow_q = from_f64(clock.step / f64::from(LOCK));
        let fast_q = q_add(q_add(slow_q, slow_q)?, dpsi)?;
        let fast_step = fast_q.to_f64();
        let slow_step = slow_q.to_f64();
        if !fast_step.is_finite() || !slow_step.is_finite() {
            return Err(Refuse::Input);
        }
        let slipped = fast_step.abs() >= std::f64::consts::PI;
        let mut fast = self.fast;
        let mut slow = self.slow;
        fast.add(fast_q)?;
        slow.add(slow_q)?;
        let position = self.position;
        let before = (self.fast, self.slow);
        self.fast = fast;
        self.slow = slow;
        let to_turn = match self.lock_turn() {
            Ok(turn) => turn,
            Err(refusal) => {
                (self.fast, self.slow) = before;
                return Err(refusal);
            }
        };
        self.position = self.position.checked_add(1).ok_or(Refuse::Input)?;
        if slipped {
            self.slips = self.slips.checked_add(1).ok_or(Refuse::Input)?;
        }
        if to_turn != from_turn {
            self.lock_slips = self.lock_slips.checked_add(1).ok_or(Refuse::Input)?;
        }
        Ok(if slipped {
            Advance::Slipped {
                position,
                fast_step,
                slow_step,
            }
        } else if to_turn != from_turn {
            Advance::LockSlipped {
                position,
                fast_step,
                slow_step,
                from_turn,
                to_turn,
            }
        } else {
            Advance::Held {
                position,
                fast_step,
                slow_step,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `check_f` draws disturbances from `random.Random(seed).gauss(0, σ)`.
    /// This is that generator: MT19937 seeded by `init_by_array`, then the
    /// Box-Muller pair `random.gauss` keeps.
    struct Gauss {
        mt: [u32; 624],
        idx: usize,
        next: Option<f64>,
    }

    impl Gauss {
        fn new(seed: u32) -> Self {
            const N: usize = 624;
            let mut mt = [0u32; N];
            mt[0] = 19_650_218;
            for i in 1..N {
                mt[i] = 1_812_433_253u32
                    .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                    .wrapping_add(i as u32);
            }
            let key = [seed];
            let mut i = 1usize;
            let mut j = 0usize;
            for _ in 0..N {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_664_525)))
                    .wrapping_add(key[j])
                    .wrapping_add(j as u32);
                i += 1;
                j += 1;
                if i >= N {
                    mt[0] = mt[N - 1];
                    i = 1;
                }
                if j >= key.len() {
                    j = 0;
                }
            }
            for _ in 1..N {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_566_083_941)))
                    .wrapping_sub(i as u32);
                i += 1;
                if i >= N {
                    mt[0] = mt[N - 1];
                    i = 1;
                }
            }
            mt[0] = 0x8000_0000;
            Self {
                mt,
                idx: N,
                next: None,
            }
        }

        fn next_u32(&mut self) -> u32 {
            const N: usize = 624;
            const M: usize = 397;
            if self.idx >= N {
                for kk in 0..N {
                    let y = (self.mt[kk] & 0x8000_0000) | (self.mt[(kk + 1) % N] & 0x7fff_ffff);
                    let mag = if y & 1 == 1 { 0x9908_b0df } else { 0 };
                    self.mt[kk] = self.mt[(kk + M) % N] ^ (y >> 1) ^ mag;
                }
                self.idx = 0;
            }
            let mut y = self.mt[self.idx];
            self.idx += 1;
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c_5680;
            y ^= (y << 15) & 0xefc6_0000;
            y ^= y >> 18;
            y
        }

        fn random(&mut self) -> f64 {
            let a = self.next_u32() >> 5;
            let b = self.next_u32() >> 6;
            let scale = (1u64 << 26) as f64;
            let denom = (1u64 << 53) as f64;
            (f64::from(a) * scale + f64::from(b)) / denom
        }

        fn gauss(&mut self, sigma: f64) -> f64 {
            let z = if let Some(z) = self.next.take() {
                z
            } else {
                let x2pi = self.random() * TAU;
                let g2rad = (-2.0 * (1.0 - self.random()).ln()).sqrt();
                let z = x2pi.cos() * g2rad;
                self.next = Some(x2pi.sin() * g2rad);
                z
            };
            z * sigma
        }
    }

    fn population_sd(xs: &[f64]) -> f64 {
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        let m2 = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
        m2.sqrt()
    }

    #[test]
    fn refusals_name_the_cause() {
        let pi = std::f64::consts::PI;
        assert_eq!(Clock::new(pi, 0.16, 0.0, 0.05), Err(Refuse::Step));
        assert_eq!(Clock::new(-pi, 0.16, 0.0, 0.05), Err(Refuse::Step));
        assert_eq!(Clock::new(f64::NAN, 0.16, 0.0, 0.05), Err(Refuse::Step));
        assert_eq!(Clock::new(0.2, -0.1, 0.0, 0.05), Err(Refuse::Coupling));
        assert_eq!(
            Clock::new(0.2, f64::INFINITY, 0.0, 0.05),
            Err(Refuse::Coupling)
        );
        assert_eq!(Clock::new(0.2, 0.16, f64::NAN, 0.05), Err(Refuse::Detuning));
        assert_eq!(Clock::new(0.2, 0.16, 0.0, -0.01), Err(Refuse::Disturbance));
        let clock = Clock::new(0.2, 0.0, 0.0, 0.0).unwrap();
        assert_eq!(clock.hover_width(), Err(Refuse::Unlocked));
        assert_eq!(clock.fixed_offset(), Err(Refuse::Unlocked));
        let held = Clock::new(0.2, 0.16, 0.2, 0.05).unwrap();
        assert_eq!(held.hover_width(), Err(Refuse::Unlocked));
        let mut state = clock.start();
        assert_eq!(state.advance(clock, f64::NAN), Err(Refuse::Input));
        let other = Clock::new(0.2, 0.0, 0.0, 0.05).unwrap();
        assert_eq!(state.advance(other, 0.0), Err(Refuse::Clock));
        assert_eq!(state.position(), 0);
    }

    /// Check F1. `K = 0.16`, `σ = 0.05`, `N = 400_000`, `D` in `{0, 0.05}`,
    /// seed `20261214`, start at `asin(D/K)`. The map in the script has no
    /// extra phase step, so the undisturbed step passed here is `0`.
    /// The packet's bound is 5%; the script's own bound is 3%.
    #[test]
    fn f1_hover_width_matches_the_contraction() {
        let k = 0.16;
        let sigma = 0.05;
        let n = 400_000usize;
        let mut uniform = Gauss::new(20_261_214);
        let first = uniform.random();
        assert!(
            (first - 0.09202870953605446).abs() < 1e-15,
            "MT seed does not match check_f: {first}"
        );
        let mut probe = Gauss::new(20_261_214);
        let samples = [
            probe.gauss(sigma),
            probe.gauss(sigma),
            probe.gauss(sigma),
            probe.gauss(sigma),
        ];
        let expect = [
            0.0383203811942513,
            0.025009663065559646,
            0.02714601083188046,
            -0.0250171957049148,
        ];
        for (got, want) in samples.iter().zip(expect) {
            assert!((got - want).abs() < 1e-12, "gauss {got} vs {want}");
        }

        // Fresh seed. The probes above must not consume the stream check_f uses.
        let mut rng = Gauss::new(20_261_214);
        for d in [0.0, 0.05] {
            let clock = Clock::new(0.0, k, d, sigma).unwrap();
            let pred = clock.hover_width().unwrap();
            let r = clock.contraction().unwrap();
            let mut state = clock.start_locked().unwrap();
            let mut state_q = clock.start_locked_q().unwrap();
            let mut psi = clock.fixed_offset().unwrap();
            let mut acc = 0.0;
            let mut acc2 = 0.0;
            let mut acc_q = 0.0;
            let mut acc2_q = 0.0;
            let mut worst = 0.0_f64;
            let mut worst_q = 0.0_f64;
            for _ in 0..n {
                let xi = rng.gauss(sigma);
                let ev = state.advance(clock, xi).unwrap();
                let ev_q = state_q.advance(clock, xi).unwrap();
                assert!(!ev.slipped() && !ev_q.slipped());
                psi = psi + d - k * psi.sin() + xi;
                let got = state.offset();
                let got_q = state_q.offset().unwrap();
                worst = worst.max((got - psi).abs());
                worst_q = worst_q.max((got_q - psi).abs());
                acc += got;
                acc2 += got * got;
                acc_q += got_q;
                acc2_q += got_q * got_q;
            }
            let mean = acc / n as f64;
            let sd = (acc2 / n as f64 - mean * mean).sqrt();
            let mean_q = acc_q / n as f64;
            let sd_q = (acc2_q / n as f64 - mean_q * mean_q).sqrt();
            let rel = (sd - pred).abs() / pred;
            let rel_q = (sd_q - pred).abs() / pred;
            println!(
                "F1 D={d:.2}: r={r:.3}, sd={sd:.4} (proof {pred:.4}, {mult:.2} x σ), q32 sd={sd_q:.4}, |clock−map|={worst:.2e}, |q32−map|={worst_q:.2e}",
                mult = pred / sigma
            );
            assert!(rel < 0.05, "D={d} relative {rel}");
            assert!(rel_q < 0.05, "D={d} q32 relative {rel_q}");
            assert!(worst < 1e-8, "D={d} clock left the map by {worst}");
            assert!(worst_q < 1e-6, "D={d} q32 left the map by {worst_q}");
            assert_eq!(state.slips(), 0);
            assert_eq!(state_q.slips(), 0);
        }
    }

    /// Check F2. `K = 0`, `σ = 0.05`, seed `7` restarted for each horizon,
    /// 400 walks. The script's bound is 12% of `σ √t`.
    #[test]
    fn f2_uncoupled_error_grows_as_sqrt_steps() {
        let sigma = 0.05;
        let spread = |steps: usize| -> (f64, f64) {
            let mut rng = Gauss::new(7);
            let mut v = Vec::with_capacity(400);
            let mut vq = Vec::with_capacity(400);
            for _ in 0..400 {
                let clock = Clock::new(0.0, 0.0, 0.0, sigma).unwrap();
                let mut state = clock.start();
                let mut state_q = clock.start_q();
                for _ in 0..steps {
                    let xi = rng.gauss(sigma);
                    let ev = state.advance(clock, xi).unwrap();
                    let ev_q = state_q.advance(clock, xi).unwrap();
                    assert!(!ev.slipped() && !ev_q.slipped());
                }
                v.push(state.offset());
                vq.push(state_q.offset().unwrap());
            }
            (population_sd(&v), population_sd(&vq))
        };
        let (s100, q100) = spread(100);
        let (s1600, q1600) = spread(1600);
        let p100 = sigma * 10.0;
        let p1600 = sigma * 40.0;
        println!(
            "F2 sd after 100 steps {s100:.3} (q32 {q100:.3}, proof {p100:.3}), after 1600 {s1600:.3} (q32 {q1600:.3}, proof {p1600:.3})"
        );
        assert!((s100 - p100).abs() / p100 < 0.12);
        assert!((s1600 - p1600).abs() / p1600 < 0.12);
        assert!((q100 - p100).abs() / p100 < 0.12);
        assert!((q1600 - p1600).abs() / p1600 < 0.12);
        assert!(s1600 > s100 * 3.0, "the spread must keep growing");
    }

    /// Check A2. The constant step is refused at magnitude π. A step strictly
    /// below π stays there at every position: F-7 drops the drive that grows
    /// with the index. The script's undriven fast step reaches π at position
    /// 173 (`0.19 + 0.017 * (p + 1)`); that value, passed as a constant, is refused.
    #[test]
    fn a2_fast_step_below_pi_or_the_constructor_refuses() {
        let pi = std::f64::consts::PI;
        assert_eq!(Clock::new(pi, 0.0, 0.0, 0.0), Err(Refuse::Step));
        let alias = 0.19 + 0.017 * (173.0 + 1.0);
        assert!(alias >= pi, "position 173 undriven step {alias}");
        assert_eq!(Clock::new(alias, 0.0, 0.0, 0.0), Err(Refuse::Step));
        let before = 0.19 + 0.017 * (172.0 + 1.0);
        assert!(before < pi);
        assert!(Clock::new(before, 0.0, 0.0, 0.0).is_ok());

        // The script's largest fast step over 100 TPPE positions, printed 1.912.
        let step = 1.912;
        let clock = Clock::new(step, 0.0, 0.0, 0.0).unwrap();
        let mut state = clock.start();
        let mut largest = 0.0_f64;
        for i in 0..200 {
            let before = state.fast_unwrapped();
            let ev = state.advance(clock, 0.0).unwrap();
            assert!(!ev.slipped(), "position {i}");
            assert_eq!(ev.position(), i as u64);
            largest = largest.max(ev.fast_step().abs());
            assert!((state.fast_unwrapped() - before - ev.fast_step()).abs() < 1e-9);
        }
        println!(
            "A2 largest fast step over 200 positions {largest:.3} < π; margin {:.3}",
            pi - largest
        );
        assert!(largest < pi);
        assert!((largest - step).abs() < 1e-12);
        assert_eq!(state.slips(), 0);
        assert!((state.fast_unwrapped() - 200.0 * step).abs() < 1e-9);
        assert!((state.slow_unwrapped() - 200.0 * step / 2.0).abs() < 1e-9);
    }

    /// Every injected disturbance that pushes the fast step to magnitude at
    /// least π is one slip, at that position, and the phase moves by the
    /// whole step. A turn crossing below π is not a slip. W6: the slip is named.
    #[test]
    fn injected_slip_is_counted_once() {
        let pi = std::f64::consts::PI;
        let step = 0.2;
        let clock = Clock::new(step, 0.16, 0.0, 0.05).unwrap();
        let mut state = clock.start();
        let mut seen = Vec::new();
        for i in 0..50 {
            let xi = if i % 7 == 0 { pi } else { 0.0 };
            let before = state.fast_unwrapped();
            let ev = state.advance(clock, xi).unwrap();
            let moved = state.fast_unwrapped() - before;
            assert!(
                (moved - ev.fast_step()).abs() < 1e-9,
                "step wrapped away at {i}: moved {moved}, reported {}",
                ev.fast_step()
            );
            if i % 7 == 0 {
                assert!(ev.slipped(), "injected slip at {i} was silent");
                assert!(ev.fast_step().abs() >= pi);
                seen.push(ev.position());
            } else {
                assert!(!ev.slipped(), "position {i} slipped without an injection");
                assert!(ev.fast_step().abs() < pi);
            }
        }
        let expect: Vec<u64> = (0..50).filter(|i| i % 7 == 0).map(|i| i as u64).collect();
        assert_eq!(seen, expect);
        assert_eq!(state.slips() as usize, seen.len());
        assert_eq!(seen.len(), 8);

        // A step below π that crosses a turn is a held step, counted no times as a slip.
        let crossing = Clock::new(3.0, 0.0, 0.0, 0.0).unwrap();
        let mut phase = crossing.start();
        for _ in 0..4 {
            let ev = phase.advance(crossing, 0.0).unwrap();
            assert!(!ev.slipped());
            assert!((ev.fast_step() - 3.0).abs() < 1e-12);
        }
        assert_eq!(phase.slips(), 0);
        assert!(phase.wind_fast() >= 1);
        assert!((phase.fast_unwrapped() - 12.0).abs() < 1e-9);
    }

    /// Check H1. Weight `3/2 + 2 cos d_s + 1/2 cos d_f`. Unlocked minimum −1,
    /// locked minimum 0. An offset of 0.2 rad stays inside 2% of the peak
    /// (the peak is 4). The script's printed shares are matched at one decimal.
    #[test]
    fn h1_lock_within_0_2_keeps_the_weight_within_2_percent() {
        let pi = std::f64::consts::PI;
        let peak = two_oscillator_weight(0.0, 0.0);
        assert!((peak - 4.0).abs() < 1e-12);
        assert!((two_oscillator_weight(pi, pi) + 1.0).abs() < 1e-9);

        let mut free = f64::INFINITY;
        let grid = 2000usize;
        for i in (0..grid).step_by(10) {
            for j in (0..grid).step_by(10) {
                let a = TAU * (i as f64) / grid as f64;
                let b = TAU * (j as f64) / grid as f64;
                free = free.min(two_oscillator_weight(a, b));
            }
        }
        assert!((free + 1.0).abs() < 1e-9, "unlocked minimum {free}");

        let min_at = |off: f64| -> f64 {
            let mut m = f64::INFINITY;
            for i in 0..grid {
                let a = TAU * (i as f64) / grid as f64;
                m = m.min(two_oscillator_weight(a, 2.0 * a + off));
            }
            m
        };
        let locked = min_at(0.0);
        assert!(locked.abs() < 1e-9, "locked minimum {locked}");

        let share = |off: f64| 100.0 * min_at(off) / peak;
        let printed = [(0.10, -0.8), (0.25, -2.4), (0.50, -5.5), (1.00, -11.6)];
        for (off, pct) in printed {
            let got = share(off);
            println!("H1 offset {off:.2} rad: minimum is {got:+.1}% of the peak");
            assert!(
                (got - pct).abs() < 0.05,
                "offset {off}: {got} vs script {pct}"
            );
        }
        let at_budget = share(0.20);
        println!("H1 offset 0.20 rad: minimum is {at_budget:+.3}% of the peak");
        assert!(
            at_budget >= -2.0,
            "0.2 rad leaves the 2% budget: {at_budget}"
        );

        // The clock held at 0.2 rad, coupling on, no disturbance: the offset
        // does not grow, and the weight at that offset stays inside the budget.
        let clock = Clock::new(0.2, 0.16, 0.0, 0.05).unwrap();
        let mut state = clock.start_at(0.2).unwrap();
        for _ in 0..32 {
            let ev = state.advance(clock, 0.0).unwrap();
            assert!(!ev.slipped());
            assert!(state.offset().abs() <= 0.2 + 1e-12);
        }
        assert!(state.offset() < 0.2);
        assert!(share(state.offset()) >= -2.0);

        let mut worst_q = 0.0_f64;
        for off in [0.0, 0.10, 0.20, 0.25, 0.50, 1.00] {
            for i in 0..grid {
                let a = TAU * (i as f64) / grid as f64;
                let df = 2.0 * a + off;
                let f = two_oscillator_weight(a, df);
                let q = q_weight(a, df);
                worst_q = worst_q.max((f - q).abs());
            }
        }
        println!("H1 worst |Q32.31 weight − f64 weight|: {worst_q:.3e}");
        assert!(worst_q < 1e-8, "q32 weight {worst_q}");
    }

    fn q_weight(d_slow: f64, d_fast: f64) -> f64 {
        use om_fixed::cordic::{cos, from_f64, mul, saturating_add};
        let w = saturating_add(
            saturating_add(from_f64(1.5), mul(from_f64(2.0), cos(from_f64(d_slow)))),
            mul(from_f64(0.5), cos(from_f64(d_fast))),
        );
        w.to_f64()
    }

    /// Check W2. The script rotates by `1/φ` of a turn, a step of `2π/φ`
    /// which is past π, so the constructor would refuse it. The step below
    /// is `−2π/φ²`: the same orbit, and its magnitude is under π.
    /// A rotation by `1/2` is a step of π and is refused (A2).
    #[test]
    fn w2_golden_rotation_has_three_gaps() {
        let pi = std::f64::consts::PI;
        assert_eq!(Clock::new(pi, 0.0, 0.0, 0.0), Err(Refuse::Step));

        let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
        let step = -TAU / (phi * phi);
        assert!(step.abs() < pi, "|step|={}", step.abs());
        let clock = Clock::new(step, 0.0, 0.0, 0.0).unwrap();
        let mut state = clock.start();
        let mut points = Vec::with_capacity(1499);
        points.push(state.fast() / TAU);
        for k in 1..1499 {
            let ev = state.advance(clock, 0.0).unwrap();
            assert!(!ev.slipped());
            points.push(state.fast() / TAU);
            let unwrapped = state.fast_unwrapped();
            assert!(
                (unwrapped - (k as f64) * step).abs() < 1e-8,
                "k={k} unwrapped {unwrapped}"
            );
        }
        let alpha = 1.0 / phi;
        assert!(
            (points[1] - alpha).abs() < 1e-12,
            "first step {}",
            points[1]
        );

        let mut max_kinds = 0usize;
        let mut worst_ratio = 0.0_f64;
        for n in 2..=1499 {
            let (kinds, ratio) = gap_stats(&points[..n]);
            max_kinds = max_kinds.max(kinds);
            worst_ratio = worst_ratio.max(ratio);
        }
        println!(
            "W2 N=2..1499: gap kinds <= {max_kinds}, max ratio {worst_ratio:.4} (phi^2 = {:.4})",
            phi * phi
        );
        assert!(max_kinds <= 3, "gap kinds {max_kinds}");
        assert!(worst_ratio < phi * phi + 1e-6, "ratio {worst_ratio}");
    }

    fn gap_stats(points: &[f64]) -> (usize, f64) {
        let mut pts = points.to_vec();
        pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = pts.len();
        let mut gaps = Vec::with_capacity(n);
        for i in 0..n - 1 {
            gaps.push(pts[i + 1] - pts[i]);
        }
        gaps.push(1.0 - pts[n - 1] + pts[0]);
        let mut kinds: Vec<f64> = gaps.iter().map(|g| (g * 1e9).round() / 1e9).collect();
        kinds.sort_by(|a, b| a.partial_cmp(b).unwrap());
        kinds.dedup();
        let max_g = gaps.iter().copied().fold(0.0_f64, f64::max);
        let min_g = gaps.iter().copied().fold(f64::INFINITY, f64::min);
        (kinds.len(), max_g / min_g)
    }

    /// Check W4 and F-5, and the smooth advance F-7 requires. Distinctness
    /// is the kept count: the fractional phase may return, the position does
    /// not. Consecutive advances are the step itself, not a flat stretch.
    #[test]
    fn w4_count_is_kept_and_the_phase_is_not_floored() {
        let step = TAU / 5.0;
        assert!(step < std::f64::consts::PI);
        let clock = Clock::new(step, 0.0, 0.0, 0.0).unwrap();
        let mut state = clock.start();
        let mut prev = 0.0;
        for i in 0..20 {
            let ev = state.advance(clock, 0.0).unwrap();
            assert!(!ev.slipped());
            assert!((ev.fast_step() - step).abs() < 1e-12);
            assert!((state.fast_unwrapped() - prev - step).abs() < 1e-9);
            prev = state.fast_unwrapped();
            assert_eq!(state.position(), (i + 1) as u64);
            assert!(state.offset().abs() < 1e-9);
        }
        assert_eq!(state.wind_fast(), 4);
        assert!(state.fast().abs() < 1e-9);
        assert_eq!(state.wind_slow(), 2);
        // Five positions share one fractional phase and are still five counts.
        let mut again = clock.start();
        let mut seen = Vec::new();
        for _ in 0..5 {
            seen.push((again.position(), again.wind_fast(), again.fast()));
            let ev = again.advance(clock, 0.0).unwrap();
            assert!(!ev.slipped());
        }
        let phases: Vec<i64> = seen.iter().map(|(_, w, _)| *w).collect();
        assert_eq!(phases, vec![0, 0, 0, 0, 0]);
        let positions: Vec<u64> = seen.iter().map(|(p, _, _)| *p).collect();
        assert_eq!(positions, vec![0, 1, 2, 3, 4]);
    }

    /// Check W1's lock, without the drive that grows with the position.
    /// `K = 0.16`, `D = 0.05` (F1, and the end of W1's detuning range).
    /// At the fixed point the step ratio is the lock.
    #[test]
    fn w1_constant_detuning_holds_the_lock() {
        let k = 0.16;
        let d = 0.05;
        let step = 0.2;
        let clock = Clock::new(step, k, d, 0.05).unwrap();
        let fixed = clock.fixed_offset().unwrap();
        assert!((fixed - (d / k).asin()).abs() < 1e-15);
        let mut state = clock.start_locked().unwrap();
        for _ in 0..100 {
            let ev = state.advance(clock, 0.0).unwrap();
            assert!(!ev.slipped());
            assert!((state.offset() - fixed).abs() < 1e-9);
            let ratio = ev.fast_step() / ev.slow_step();
            assert!((ratio - f64::from(LOCK)).abs() < 1e-9, "ratio {ratio}");
        }
        let r = clock.contraction().unwrap();
        let expect = 1.0 - (k * k - d * d).sqrt();
        assert!((r - expect).abs() < 1e-15);
        println!("W1 constant D={d}: ψ stays at {fixed:.4}, r={r:.3}, step ratio {LOCK}");
    }
    /// W6. A disturbance that carries `ψ` past the unstable point relocks it one
    /// turn away. No fast step reaches π, so the sampling gate stays quiet. The
    /// lock slip is its own event, at the position where `ψ` changed turn, once.
    #[test]
    fn lock_slip_below_the_sampling_gate_is_a_named_event() {
        let clock = Clock::new(0.2, 0.16, 0.0, 0.0).unwrap();
        let mut state = clock.start_locked().unwrap();
        let mut state_q = clock.start_locked_q().unwrap();
        let mut events = Vec::new();
        let mut events_q = Vec::new();
        for i in 0..400u64 {
            let kick = if (50..53).contains(&i) { 1.5 } else { 0.0 };
            let ev = state.advance(clock, kick).unwrap();
            let ev_q = state_q.advance(clock, kick).unwrap();
            assert!(!ev.slipped() && !ev_q.slipped(), "position {i}");
            assert!(ev.fast_step().abs() < std::f64::consts::PI);
            if let Advance::LockSlipped {
                position,
                from_turn,
                to_turn,
                ..
            } = ev
            {
                events.push((position, from_turn, to_turn));
            }
            if let Advance::LockSlipped {
                position,
                from_turn,
                to_turn,
                ..
            } = ev_q
            {
                events_q.push((position, from_turn, to_turn));
            }
        }
        assert_eq!(events.len(), 1, "events {events:?}");
        assert_eq!(events[0].1, 0);
        assert_eq!(events[0].2, 1);
        assert!((50..53).contains(&events[0].0));
        assert_eq!(events_q, events);
        assert_eq!(state.lock_slips(), 1);
        assert_eq!(state_q.lock_slips(), 1);
        assert_eq!(state.slips(), 0);
        // Relocked one whole turn away: the kept counts say so.
        assert!(
            (state.offset() - TAU).abs() < 1e-6,
            "offset {}",
            state.offset()
        );
        assert_eq!(state.wind_fast() - i64::from(LOCK) * state.wind_slow(), 1);
        // A kick that stays inside the turn is held and relaxes back.
        let mut held = clock.start_locked().unwrap();
        for i in 0..400u64 {
            let kick = if i == 50 { 2.0 } else { 0.0 };
            let ev = held.advance(clock, kick).unwrap();
            assert!(!ev.lock_slipped() && !ev.slipped());
        }
        assert_eq!(held.lock_slips(), 0);
        assert!(held.offset().abs() < 1e-6);
        // Detuning above the coupling: there is no lock, and ψ runs. Every
        // turn it runs through is an event. No fast step comes near π.
        let free = Clock::new(0.2, 0.16, 0.2, 0.0).unwrap();
        assert_eq!(free.contraction(), Err(Refuse::Unlocked));
        let mut running = free.start();
        let mut named = 0u64;
        for _ in 0..2000 {
            let ev = running.advance(free, 0.0).unwrap();
            assert!(!ev.slipped());
            named += u64::from(ev.lock_slipped());
        }
        assert_eq!(named, running.lock_slips());
        assert_eq!(named, (running.offset() / TAU).round() as u64);
        assert!(named >= 30, "named {named}");
        // Coupling past the contracting range is not a lock either.
        let stiff = Clock::new(0.2, 2.5, 0.0, 0.05).unwrap();
        assert_eq!(stiff.contraction(), Err(Refuse::Unlocked));
        assert_eq!(stiff.hover_width(), Err(Refuse::Unlocked));
    }
}
