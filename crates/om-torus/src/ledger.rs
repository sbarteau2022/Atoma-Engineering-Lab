//! Stored amplitude (packet P6-04, finished in P6-08).
//!
//! Provenance: written in this repository (packets P6-04 and P6-08,
//! ONE_MIND.md §3.7.1 Part L). No source file is carried.
//!
//! ONE_MIND.md §3.7.1 Part L, §3.7.4 F-3, F-4, F-8, §3.7.6 X-a, X-b.
//! The balance is `a' = (1 − ρ) g a + c`, held as log-amplitude `u = ln a`.
//! It is not a function of the turn index, and it can fall. ρ, c, the
//! amplitude threshold and the shift `U` are arguments. None has a default.
//!
//! [`Ledger::step`] takes the gain the check script supplies. A regulator
//! receipt's gain is `p' / p` (postulate P-S). [`LedgerQ::from_regulator`]
//! is that step for one receipt. Outside tests the receipts arrive through
//! [`crate::feed::step`] (from `om_drive::ledger`), which shares
//! [`crate::feed::apply`] with it.
//!
//! [`Ledger`] keeps the balance in f64, so checks F3, P3, L3, L6 and X4 can
//! match the script's tolerance. [`LedgerQ`] keeps it in Q32.31. There is one
//! account: the balance that leaks.
//! After a step, `u + shifts · U` is the log of that balance before the
//! shifts. This module trains nothing and measures no quality.

use om_fixed::cordic::exp_neg;
use om_ir::q32::Q32_31;
use om_ir::surprise::Surprise;
use om_ir::OmError;

/// Why a call was refused. The name is the cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// ρ was not finite and inside `[0, 1)`.
    Leak,
    /// c was not finite and at least zero.
    Drive,
    /// The amplitude threshold was not finite and strictly positive.
    Threshold,
    /// `U` was not finite and strictly positive, or subtracting it did not
    /// move `u`; in [`LedgerQ`], `e^{−U}` was not inside `(0, 1)` in Q32.31,
    /// or one step needed more than [`MAX_SHIFTS`] shifts.
    Octave,
    /// An amplitude was not finite and strictly positive.
    Amplitude,
    /// `g` was not finite and strictly positive.
    Gain,
    /// `ρ = 0`, so `c / ρ` is not defined.
    Undefined,
    /// A value or sum left the Q32.31 range, or a count of shifts or
    /// crossings did not fit.
    Overflow,
}

/// A lift below this fraction of the amplitude is rounding, not a lift (2^-36).
pub const RESOLUTION: f64 = 1.0 / 68_719_476_736.0;

/// The one account: log-amplitude of the balance that leaks.
///
/// Construct only with [`Ledger::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ledger {
    rho: f64,
    c: f64,
    threshold: f64,
    octave: f64,
    /// Balance log-amplitude. Not a turn index. Shifts land here too.
    u: f64,
    /// `ln(a')` of the latest step, before the shifts.
    unshifted: f64,
    /// Shifts applied on the latest step.
    last_shifts: u64,
    prev_lift: Option<f64>,
    lift_ratio: Option<f64>,
    /// The latest lift was below [`RESOLUTION`] of the amplitude.
    flat: bool,
    /// Times the balance amplitude reached the threshold.
    crossings: u64,
}

impl Ledger {
    /// `ρ` in `[0, 1)`, `c ≥ 0`, threshold `> 0`, `U > 0`, amplitude `> 0`.
    /// All five are required. `ρ = 0` is accepted when the caller passes it.
    pub fn new(
        rho: f64,
        c: f64,
        threshold: f64,
        octave: f64,
        amplitude: f64,
    ) -> Result<Self, Refuse> {
        if !rho.is_finite() || !(0.0..1.0).contains(&rho) {
            return Err(Refuse::Leak);
        }
        if !c.is_finite() || c < 0.0 {
            return Err(Refuse::Drive);
        }
        if !threshold.is_finite() || threshold <= 0.0 {
            return Err(Refuse::Threshold);
        }
        if !octave.is_finite() || octave <= 0.0 {
            return Err(Refuse::Octave);
        }
        if !amplitude.is_finite() || amplitude <= 0.0 {
            return Err(Refuse::Amplitude);
        }
        let u = amplitude.ln();
        Ok(Self {
            rho,
            c,
            threshold,
            octave,
            u,
            unshifted: u,
            last_shifts: 0,
            prev_lift: None,
            lift_ratio: None,
            flat: false,
            crossings: 0,
        })
    }

    /// One turn of `a' = (1 − ρ) g a + c`, then a crossing if `a'` reached
    /// the threshold. `g` is explicit (the check's value). This does not
    /// read a surprise source and does not take a turn index.
    pub fn step(&mut self, g: f64) -> Result<(), Refuse> {
        if !g.is_finite() || g <= 0.0 {
            return Err(Refuse::Gain);
        }
        let a_prev = self.u.exp();
        let next = (1.0 - self.rho) * g * a_prev + self.c;
        if !next.is_finite() || next <= 0.0 {
            return Err(Refuse::Amplitude);
        }
        let mut u = next.ln();
        let mut a = next;
        let mut extra = 0u64;
        if a >= self.threshold {
            // The number of shifts in one division, not one loop turn each:
            // a small U under a large gain would otherwise walk for seconds.
            let whole = ((u - self.threshold.ln()) / self.octave).floor();
            if !whole.is_finite() || !(0.0..9.0e15).contains(&whole) {
                return Err(Refuse::Overflow);
            }
            extra = whole as u64;
            u -= whole * self.octave;
            a = u.exp();
            // Rounding leaves at most a few shifts either side of the division.
            let mut guard = 0u8;
            while a >= self.threshold {
                let shifted = u - self.octave;
                guard += 1;
                if !shifted.is_finite() || shifted >= u || guard > 4 {
                    return Err(Refuse::Octave);
                }
                u = shifted;
                extra = extra.checked_add(1).ok_or(Refuse::Overflow)?;
                a = u.exp();
            }
            if !a.is_finite() || a <= 0.0 {
                return Err(Refuse::Amplitude);
            }
        }
        let d = next - a_prev;
        // A lift at the rounding floor of the amplitude carries no ratio. On a
        // plateau the ratio of two such lifts reads 1, which is the reading of
        // a sustained spiral (L6), so it is withheld and `flat` says why.
        let resolved = |lift: f64| lift.abs() > RESOLUTION * a_prev.max(next);
        self.flat = !resolved(d);
        self.lift_ratio = match self.prev_lift {
            Some(prev) if resolved(prev) && resolved(d) => Some(d / prev),
            _ => None,
        };
        self.prev_lift = Some(d);
        self.unshifted = next.ln();
        self.last_shifts = extra;
        self.u = u;
        self.crossings = self.crossings.checked_add(extra).ok_or(Refuse::Overflow)?;
        Ok(())
    }

    /// `u + shifts · U` of the latest step. This is `ln` of the balance
    /// after the leak and before the shifts. There is no second account.
    pub fn carried_log(&self) -> f64 {
        self.u + (self.last_shifts as f64) * self.octave
    }

    /// `c / ρ`, the amplitude an unfed balance falls toward (F3).
    /// Refuses at `ρ = 0` instead of dividing (P3).
    pub fn decay_limit(&self) -> Result<f64, Refuse> {
        if self.rho == 0.0 {
            return Err(Refuse::Undefined);
        }
        Ok(self.c / self.rho)
    }

    /// Log-amplitude of the balance.
    pub fn log_amplitude(&self) -> f64 {
        self.u
    }

    /// Amplitude `e^u` of the balance.
    pub fn amplitude(&self) -> f64 {
        self.u.exp()
    }

    /// `d_{w+1} / d_w` from the balance, once two resolved lifts exist (L6).
    /// Equals `G`. `None` when either lift is below [`RESOLUTION`] of the
    /// amplitude: read [`Self::flat`] then.
    pub fn lift_ratio(&self) -> Option<f64> {
        self.lift_ratio
    }

    /// The latest turn moved the amplitude by less than [`RESOLUTION`] of it.
    /// This is the plateau (X-b), not a sustained spiral.
    pub fn flat(&self) -> bool {
        self.flat
    }

    /// The latest balance lift `a' − a`, before any shift.
    pub fn last_lift(&self) -> Option<f64> {
        self.prev_lift
    }

    /// How many times the balance amplitude reached the threshold.
    pub fn crossings(&self) -> u64 {
        self.crossings
    }

    /// Log of the balance on the latest step, before shifts.
    pub fn unshifted_log(&self) -> f64 {
        self.unshifted
    }

    /// Shifts the latest step applied to this same account.
    pub fn last_shifts(&self) -> u64 {
        self.last_shifts
    }
}

/// The balance in Q32.31: `a' = (1 − ρ) g a + c` by checked products and
/// sums, and a crossing as one product by `e^{−U}` from the CORDIC of
/// [`om_fixed`]. Nothing here calls the platform's math library, so a run
/// gives the same bits on every machine. [`Ledger`] is the f64 reference it
/// is compared with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LedgerQ {
    keep: Q32_31,
    c: Q32_31,
    threshold: Q32_31,
    /// `e^{−U}`.
    shrink: Q32_31,
    a: Q32_31,
    crossings: u64,
}

/// Shifts one step may apply before it is refused as [`Refuse::Octave`].
pub const MAX_SHIFTS: u32 = 4096;

impl LedgerQ {
    /// The arguments of [`Ledger::new`], with the same refusals. A value
    /// outside the Q32.31 range is [`Refuse::Overflow`].
    pub fn new(
        rho: f64,
        c: f64,
        threshold: f64,
        octave: f64,
        amplitude: f64,
    ) -> Result<Self, Refuse> {
        Ledger::new(rho, c, threshold, octave, amplitude)?;
        let shrink = exp_neg(fixed(octave)?);
        if shrink.0 <= 0 || shrink.0 >= Q32_31::ONE.0 {
            return Err(Refuse::Octave);
        }
        let a = fixed(amplitude)?;
        let threshold = fixed(threshold)?;
        if a.0 <= 0 {
            return Err(Refuse::Amplitude);
        }
        if threshold.0 <= 0 {
            return Err(Refuse::Threshold);
        }
        Ok(Self {
            keep: fixed(1.0 - rho)?,
            c: fixed(c)?,
            threshold,
            shrink,
            a,
            crossings: 0,
        })
    }

    /// One turn, then a crossing for each time the amplitude is at or above
    /// the threshold. On a refusal the state is the one before the call.
    pub fn step(&mut self, g: f64) -> Result<(), Refuse> {
        if !g.is_finite() || g <= 0.0 {
            return Err(Refuse::Gain);
        }
        let gain = product(self.keep, fixed(g)?)?;
        let mut next = product(gain, self.a)?
            .0
            .checked_add(self.c.0)
            .map(Q32_31)
            .ok_or(Refuse::Overflow)?;
        if next.0 <= 0 {
            return Err(Refuse::Amplitude);
        }
        let mut extra = 0u32;
        while next.0 >= self.threshold.0 {
            if extra == MAX_SHIFTS {
                return Err(Refuse::Octave);
            }
            next = product(next, self.shrink)?;
            extra += 1;
        }
        if next.0 <= 0 {
            return Err(Refuse::Amplitude);
        }
        self.crossings = self
            .crossings
            .checked_add(u64::from(extra))
            .ok_or(Refuse::Overflow)?;
        self.a = next;
        Ok(())
    }

    /// The raw amplitude. These are the bits a replay compares.
    pub fn raw(&self) -> Q32_31 {
        self.a
    }

    pub fn amplitude(&self) -> f64 {
        self.a.to_f64()
    }

    pub fn crossings(&self) -> u64 {
        self.crossings
    }

    /// One committed outcome. `Ok(false)` means the receipt named a step
    /// with no probability and the balance is unchanged. An absent field is
    /// refused by name and is not read as zero.
    pub fn from_regulator(&mut self, surprise: Surprise) -> Result<bool, OmError> {
        crate::feed::apply(self, surprise)
    }
}

fn fixed(x: f64) -> Result<Q32_31, Refuse> {
    if !x.is_finite() || x.abs() >= 4_294_967_296.0 {
        return Err(Refuse::Overflow);
    }
    Ok(om_fixed::cordic::from_f64(x))
}

fn product(a: Q32_31, b: Q32_31) -> Result<Q32_31, Refuse> {
    let wide = (i128::from(a.0) * i128::from(b.0)) >> 31;
    i64::try_from(wide)
        .map(Q32_31)
        .map_err(|_| Refuse::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_fixed::cordic::{from_f64, mul, saturating_add};

    /// Python `random.Random` for an integer seed: MT19937 `init_by_array`.
    /// Check X3's generator, `random.Random(20261214 + 6)`.
    struct PyRandom {
        mt: [u32; 624],
        index: usize,
    }

    impl PyRandom {
        fn seed(n: u32) -> Self {
            let mut mt = [0u32; 624];
            mt[0] = 19650218;
            for i in 1..624 {
                mt[i] = 1_812_433_253u32
                    .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                    .wrapping_add(i as u32);
            }
            let mut i = 1usize;
            // One key word: `j` is 0 on every step (`j` wraps at key length 1).
            for _ in 0..624 {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_664_525)))
                    .wrapping_add(n);
                i += 1;
                if i >= 624 {
                    mt[0] = mt[623];
                    i = 1;
                }
            }
            for _ in 0..623 {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_566_083_941)))
                    .wrapping_sub(i as u32);
                i += 1;
                if i >= 624 {
                    mt[0] = mt[623];
                    i = 1;
                }
            }
            mt[0] = 0x8000_0000;
            Self { mt, index: 624 }
        }

        fn next_u32(&mut self) -> u32 {
            if self.index >= 624 {
                for kk in 0..227 {
                    let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7fff_ffff);
                    self.mt[kk] =
                        self.mt[kk + 397] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
                }
                for kk in 227..623 {
                    let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7fff_ffff);
                    self.mt[kk] = self.mt[kk + 397 - 624]
                        ^ (y >> 1)
                        ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
                }
                let y = (self.mt[623] & 0x8000_0000) | (self.mt[0] & 0x7fff_ffff);
                self.mt[623] = self.mt[396] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
                self.index = 0;
            }
            let mut y = self.mt[self.index];
            self.index += 1;
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c_5680;
            y ^= (y << 15) & 0xefc6_0000;
            y ^= y >> 18;
            y
        }

        fn random(&mut self) -> f64 {
            let a = self.next_u32() >> 5;
            let b = self.next_u32() >> 6;
            (a as f64 * 67_108_864.0 + b as f64) * (1.0 / 9_007_199_254_740_992.0)
        }

        fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.random()
        }
    }

    fn open(rho: f64, c: f64, threshold: f64, octave: f64, amplitude: f64) -> Ledger {
        Ledger::new(rho, c, threshold, octave, amplitude).unwrap()
    }

    #[test]
    fn arguments_are_required_and_rho_zero_is_not_a_default() {
        assert_eq!(Ledger::new(f64::NAN, 0.0, 1.0, 0.7, 1.0), Err(Refuse::Leak));
        assert_eq!(Ledger::new(1.0, 0.0, 1.0, 0.7, 1.0), Err(Refuse::Leak));
        assert_eq!(Ledger::new(-0.1, 0.0, 1.0, 0.7, 1.0), Err(Refuse::Leak));
        assert_eq!(Ledger::new(0.0, -1.0, 1.0, 0.7, 1.0), Err(Refuse::Drive));
        assert_eq!(Ledger::new(0.0, 0.0, 0.0, 0.7, 1.0), Err(Refuse::Threshold));
        assert_eq!(Ledger::new(0.0, 0.0, 1.0, 0.0, 1.0), Err(Refuse::Octave));
        assert_eq!(Ledger::new(0.0, 0.0, 1.0, 0.7, 0.0), Err(Refuse::Amplitude));
        // P3 passes ρ = 0. The constructor accepts it. c/ρ does not.
        let stalled = open(0.0, 0.02, 1.0, 0.7, 1.0);
        assert_eq!(stalled.decay_limit(), Err(Refuse::Undefined));
        let mut ledger = open(0.1, 0.02, 1.0, 0.7, 1.0);
        assert_eq!(ledger.step(0.0), Err(Refuse::Gain));
        assert_eq!(ledger.step(f64::NAN), Err(Refuse::Gain));
    }

    /// Check F3. `g = 1` (nothing retired), `ρ = 0.1`, `c = 0.02`, start `5`.
    /// The script's tolerance is `1e-9` against `c/ρ = 0.2` after 400 turns.
    /// The threshold sits at the start so the decaying balance does not shift;
    /// the check sets none. `U = 0.7` is check X3's shift, passed in.
    #[test]
    fn f3_unfed_amplitude_decays_to_c_over_rho_and_can_fall() {
        let rho = 0.1;
        let c = 0.02;
        let start = 5.0;
        let mut ledger = open(rho, c, start, 0.7, start);
        let u0 = ledger.log_amplitude();
        assert!((ledger.decay_limit().unwrap() - c / rho).abs() < 1e-15);
        for turn in 1..=400 {
            ledger.step(1.0).unwrap();
            // L6 reads the ratio from turns 3 to 5, while the lifts are still
            // large. Later the radius has flattened and the lifts vanish.
            if turn == 5 {
                let ratio = ledger.lift_ratio().unwrap();
                println!(
                    "F3 lift ratio at turns 3-5 = {ratio:.4} (G = {:.4})",
                    1.0 - rho
                );
                assert!((ratio - (1.0 - rho)).abs() < 1e-9, "ratio {ratio}");
            }
        }
        let a = ledger.amplitude();
        println!(
            "F3 after 400 turns a = {a:.6} (check c/rho = {:.6}); log {u0:.6} -> {:.6}",
            c / rho,
            ledger.log_amplitude()
        );
        assert!((a - c / rho).abs() < 1e-9, "a = {a}");
        // On the plateau the lifts are rounding. No ratio is offered, so the
        // flat balance cannot read as a sustained spiral.
        assert!(ledger.flat());
        assert_eq!(ledger.lift_ratio(), None);
        assert!(a < start);
        assert!(ledger.log_amplitude() < u0);
        assert_eq!(ledger.crossings(), 0);

        // F3 (i): the next value depends on the stored amplitude, not on a turn index.
        let mid = {
            let mut led = open(rho, c, start, 0.7, start);
            for _ in 0..10 {
                led.step(1.0).unwrap();
            }
            led.amplitude()
        };
        let mut from_mid = open(rho, c, start, 0.7, mid);
        from_mid.step(1.0).unwrap();
        let mut continued = open(rho, c, start, 0.7, start);
        for _ in 0..10 {
            continued.step(1.0).unwrap();
        }
        continued.step(1.0).unwrap();
        assert!((from_mid.amplitude() - continued.amplitude()).abs() < 1e-12);

        // The same recurrence in Q32.31, against the f64 balance.
        let mut aq = from_f64(start);
        let keep = from_f64(1.0 - rho);
        let cq = from_f64(c);
        for _ in 0..400 {
            aq = saturating_add(mul(keep, aq), cq);
        }
        let gap = (aq.to_f64() - a).abs();
        println!("F3 |Q32.31 amplitude − f64 amplitude| = {gap:.3e}");
        assert!(gap < 1e-8, "gap {gap}");
    }

    /// Check P3. `budget = 2`, gains `budget · 0.5^(t+1)` for 400 turns,
    /// `ρ = 0`, `c = 0`, start `1`. The script's tolerance against `e^budget`
    /// is `1e-9`. The threshold is above that stall so the account does not shift.
    #[test]
    fn p3_rho_zero_stalls_at_e_budget_and_does_not_fall() {
        let budget = 2.0f64;
        let rho = 0.0;
        let threshold = budget.exp() + 1.0;
        let mut ledger = open(rho, 0.0, threshold, 0.7, 1.0);
        for t in 0..400 {
            let gt = budget * 0.5f64.powi(t + 1);
            ledger.step(gt.exp()).unwrap();
        }
        let stall = ledger.amplitude();
        println!(
            "P3 rho = 0 stalls at {stall:.4} (check e^budget = {:.4})",
            budget.exp()
        );
        assert!((stall - budget.exp()).abs() < 1e-9, "stall {stall}");
        for _ in 0..50 {
            ledger.step(1.0).unwrap();
            assert_eq!(ledger.amplitude(), stall);
        }
        assert!(ledger.log_amplitude() >= 1.0_f64.ln());
        assert_eq!(ledger.decay_limit(), Err(Refuse::Undefined));

        // The check's other half: ρ = 0.05, same gains, then 2000 unfed turns.
        let rho_decay = 0.05;
        let mut falling = open(rho_decay, 0.0, threshold, 0.7, 1.0);
        for t in 0..400 {
            let gt = budget * 0.5f64.powi(t + 1);
            falling.step(gt.exp()).unwrap();
        }
        for _ in 0..2000 {
            falling.step(1.0).unwrap();
        }
        println!("P3 rho = {rho_decay} falls to {:.1e}", falling.amplitude());
        assert!(falling.amplitude() < 1e-30);
        assert!(falling.amplitude() < stall);
    }

    /// Check L3. Closed form of `a' = g a + c` at `ρ = 0`, relative gap `1e-10`.
    /// The threshold is above this window so no shift is applied.
    #[test]
    fn l3_closed_form() {
        let cases = [(1.0, 0.3), (1.05, 0.0), (1.05, 0.3), (0.9, 0.3)];
        for (g, c) in cases {
            let mut ledger = open(0.0, c, 1e9, 0.7, 1.0);
            for w in 1..=199 {
                ledger.step(g).unwrap();
                let closed = if g == 1.0 {
                    1.0 + c * (w as f64)
                } else {
                    let gw = g.powi(w);
                    gw + c * (gw - 1.0) / (g - 1.0)
                };
                let rel = (ledger.amplitude() - closed).abs() / closed;
                assert!(rel < 1e-10, "g {g} c {c} w {w} rel {rel}");
            }
        }
    }

    /// Check L6. `G` is passed as `g` with `ρ = 0`. Plateau turns are the
    /// script's: 40, 140 and 20. A sustained spiral (`G = 1.03`) stays at or
    /// above 1.
    #[test]
    fn l6_lift_ratio_equals_g_and_names_the_plateau() {
        let rows = [(0.9, 0.3, 40u32), (0.97, 0.1, 140), (0.8, 1.0, 20)];
        for (g, c, flat_at) in rows {
            let mut ledger = open(0.0, c, 1e9, 0.7, 1.0);
            let mut amps = vec![ledger.amplitude()];
            let mut ratio = 0.0;
            for n in 0..400 {
                ledger.step(g).unwrap();
                amps.push(ledger.amplitude());
                // The check estimates G from turns 3 to 5, before the lifts vanish.
                if n == 4 {
                    ratio = ledger.lift_ratio().unwrap();
                }
            }
            let d3 = amps[4] - amps[3];
            let d4 = amps[5] - amps[4];
            let g_est = d4 / d3;
            let plateau_est = amps[4] + d4 / (1.0 - g_est);
            let plateau = c / (1.0 - g);
            let flat = amps
                .iter()
                .position(|a| (a - plateau).abs() <= 0.01 * plateau)
                .unwrap() as u32;
            println!(
                "L6 G={g}: ratio {ratio:.4}, plateau {plateau_est:.4} (true {plateau:.4}), within 1% at turn {flat}"
            );
            assert!((ratio - g).abs() < 1e-9);
            assert!((g_est - g).abs() < 1e-9);
            assert!((plateau_est - plateau).abs() < 1e-6);
            assert_eq!(flat, flat_at);
            assert!(ratio < 1.0);
        }

        let mut spiral = open(0.0, 0.1, 1e9, 0.7, 1.0);
        let mut low = f64::INFINITY;
        for _ in 0..50 {
            spiral.step(1.03).unwrap();
            if let Some(ratio) = spiral.lift_ratio() {
                low = low.min(ratio);
            }
        }
        println!("L6 sustained spiral lift ratio min {low:.4} at G = 1.03");
        assert!(low >= 1.0 - 1e-12);
    }

    /// Check X3. `U = 0.7`, 5000 supplies from `random.Random(20261214 + 6)`,
    /// each `uniform(0, 0.2)`, start `u = 0`. The f64 run uses the script's
    /// tolerance `1e-9`. The ledger's identity is exact in Q32.31.
    #[test]
    fn x3_shift_keeps_the_residual_exactly_in_q32_31() {
        let octave = 0.7;
        let mut u = 0.0;
        let mut total = 0.0;
        let mut k = 0u64;
        let mut lost = 0.0;
        let mut u_reset = 0.0;
        let supplies = x3_supplies();
        assert_eq!(supplies.len(), 5000);
        for &g in &supplies {
            total += g;
            u += g;
            u_reset += g;
            if u >= octave {
                u -= octave;
                k += 1;
            }
            if u_reset >= octave {
                lost += u_reset - octave;
                u_reset = 0.0;
            }
        }
        println!(
            "X3 f64 residual {u:.4} + {k} crossings x {octave} = {:.4} against {total:.4}; reset discarded {lost:.2}",
            u + (k as f64) * octave
        );
        assert!((u + (k as f64) * octave - total).abs() < 1e-9);
        assert!(u >= 0.0 && u < octave);
        assert!(lost > 1.0);
        assert_eq!(k, 713);

        let mut ledger = open(0.05, 0.02, 1.2, octave, 0.8);
        for _ in 0..40 {
            ledger.step(1.4).unwrap();
            let gap = (ledger.carried_log() - ledger.unshifted_log()).abs();
            assert!(gap < 1e-9, "carry gap {gap}");
            let round = (ledger.log_amplitude() - ledger.amplitude().ln()).abs();
            assert!(round < 1e-12, "log round trip {round}");
        }
        assert!(ledger.crossings() > 0, "the leaking balance did cross");
    }

    /// Check X4. `G = 0.9` is passed as `g` with `ρ = 0`, so `G = g (1 − ρ)`.
    /// `c` is `0.09` then `0.11`, threshold `Amax = 1`. The check starts at 0;
    /// the first step is `c`, and log-amplitude needs a positive start, so
    /// the ledger starts there. `U = 0.7` is check X3's shift, passed in.
    /// Crossing iff `c / (1 − G)` exceeds the threshold.
    #[test]
    fn x4_crossing_iff_fixed_point_exceeds_the_threshold() {
        let rho = 0.0f64;
        let g = 0.9f64;
        let threshold = 1.0f64;
        let gain = g * (1.0 - rho);
        assert!((gain - 0.9).abs() < 1e-15);
        for c in [0.09, 0.11] {
            let mut ledger = open(rho, c, threshold, 0.7, c);
            for _ in 0..100_000 {
                ledger.step(g).unwrap();
            }
            let fixed = c / (1.0 - gain);
            let crossed = ledger.crossings() > 0;
            println!(
                "X4 c = {c}: fixed point {fixed:.2}, crossings {}, amplitude {:.6}",
                ledger.crossings(),
                ledger.amplitude()
            );
            assert_eq!(crossed, fixed > threshold);
        }
    }

    /// A small shift under a large gain is one division, not a walk. The
    /// count equals the shifts a loop would make.
    #[test]
    fn many_crossings_in_one_step_are_counted_without_a_walk() {
        let mut ledger = open(0.0, 0.0, 1.0, 1e-6, 0.5);
        ledger.step(2.0f64.powi(40)).unwrap();
        let u = (0.5f64 * 2.0f64.powi(40)).ln();
        let expect = (u / 1e-6).floor() as u64 + 1;
        assert!(
            ledger.crossings().abs_diff(expect) <= 1,
            "{}",
            ledger.crossings()
        );
        assert!(ledger.amplitude() < 1.0);
        assert!(ledger.amplitude() >= (-2.0e-6f64).exp());
    }

    /// The fixed-point balance against the f64 reference: the unfed decay of
    /// check F3 to its limit, and a fed run through crossings with the same
    /// crossing count. The gap is printed.
    #[test]
    fn the_fixed_point_balance_tracks_the_reference() {
        let mut f = open(0.1, 0.02, 5.0, 0.7, 5.0);
        let mut q = LedgerQ::new(0.1, 0.02, 5.0, 0.7, 5.0).unwrap();
        let mut worst = 0.0f64;
        for _ in 0..400 {
            f.step(1.0).unwrap();
            q.step(1.0).unwrap();
            worst = worst.max((f.amplitude() - q.amplitude()).abs());
        }
        assert_eq!(q.crossings(), 0);
        let mut f = open(0.1, 0.05, 1.0, 0.7, 0.8);
        let mut q = LedgerQ::new(0.1, 0.05, 1.0, 0.7, 0.8).unwrap();
        for _ in 0..12 {
            f.step(1.5).unwrap();
            q.step(1.5).unwrap();
            worst = worst.max((f.amplitude() - q.amplitude()).abs());
        }
        println!(
            "LedgerQ worst |Q32.31 − f64| = {worst:.3e}; crossings {}",
            q.crossings()
        );
        assert_eq!(q.crossings(), f.crossings());
        assert!(q.crossings() > 0);
        assert!(worst < 1e-7, "worst {worst}");
        assert_eq!(
            LedgerQ::new(0.1, 0.02, 5.0e9, 0.7, 1.0),
            Err(Refuse::Overflow)
        );
        let mut big = LedgerQ::new(0.1, 0.0, 4.0e9, 0.7, 3.0e9).unwrap();
        let before = big;
        assert_eq!(big.step(3.0), Err(Refuse::Overflow));
        assert_eq!(big, before);
    }

    #[test]
    fn an_absent_field_is_refused_by_name_and_is_not_zero() {
        let mut q = LedgerQ::new(0.1, 0.02, 5.0, 0.7, 0.2).unwrap();
        let before = q;
        let err = q.from_regulator(Surprise::Absent).unwrap_err();
        assert_eq!(q, before);
        let text = err.to_string();
        assert!(
            text.contains("the receipt has no surprise field") && !text.contains("zero"),
            "{text}"
        );
    }

    /// Check X3's generator: `random.Random(20261214 + 6)`, then `uniform(0, 0.2)`.
    fn x3_supplies() -> Vec<f64> {
        let mut rng = PyRandom::seed(20261214 + 6);
        let mut out = Vec::with_capacity(5000);
        for _ in 0..5000 {
            out.push(rng.uniform(0.0, 0.2));
        }
        // First draw, from the check's seed. Locks the generator to Python.
        assert_eq!(out[0].to_bits(), 0.12151873423125395_f64.to_bits());
        out
    }
}
