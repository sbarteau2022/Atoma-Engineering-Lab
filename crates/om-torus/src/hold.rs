//! Residual hold and its forgetting (ONE_MIND.md §3.7.5 P-1 to P-3, §3.7.6 X-c, X-d).
//!
//! Provenance: written in this repository (packet P6-05, ONE_MIND.md §3.7.5
//! and §3.7.6). No source file is carried.
//!
//! `ρ` and `θ` are arguments of [`Hold::new`]. Neither has a default. Every
//! record takes the same factor `(1 − ρ)`. A record has no rate of its own.
//! The leak is applied at read: `a · (1 − ρ)^Δt`. Below `θ` the record is
//! dropped. A recall multiplies by `e^s` after that leak; `s` is an argument.
//!
//! A query whose predictor version is not the record's is a refusal, and the
//! refusal names both versions (§3.7.6 X-d). Nothing here retrieves, ranks,
//! or trains.

use crate::checked;
use crate::memory::{Fingerprint, PredictorVersion, Record};
use om_fixed::cordic::{exp_neg, from_f64, mul};
use om_ir::q32::Q32_31;
use std::fmt;

/// Why a call was refused.
///
/// Version mismatch carries both versions. [`fmt::Display`] prints them.
#[derive(Clone, Debug, PartialEq)]
pub enum Refuse {
    /// `ρ` was not finite and inside `[0, 1)`.
    Leak,
    /// `θ` was not finite and strictly positive.
    Floor,
    /// Surprise retired was not finite and non-negative.
    Surprise,
    /// An amplitude is not finite or is `2^32` or more, or a recall's
    /// surprise is above [`MAX_SURPRISE`]. What is held is left as it was.
    Overflow,
    /// The step is earlier than the step the record was last touched.
    Step { now: u64, touched: u64 },
    /// `ρ` is above zero and rounds to nothing in Q32.31 (it is under half a
    /// unit, so `1 − ρ` is 1): no leak would be applied.
    LeakBelowUnit,
    /// Reading a record `steps` old would take more than [`MAX_READ_STEPS`]
    /// multiplications. What is held is left as it was.
    Gap { steps: u64 },
    /// That fingerprint is already held.
    Duplicate,
    /// The query's predictor is not the one the record was measured under.
    Predictor {
        record: PredictorVersion,
        query: PredictorVersion,
    },
}

impl fmt::Display for Refuse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refuse::Leak => f.write_str("leak is not finite and inside [0, 1)"),
            Refuse::Floor => f.write_str("floor is not finite and strictly positive"),
            Refuse::Surprise => f.write_str("surprise retired is not finite and non-negative"),
            Refuse::Overflow => f.write_str("recall would overflow; the record is unchanged"),
            Refuse::Step { now, touched } => {
                write!(
                    f,
                    "step is before the record was last touched (now={now}, touched={touched})"
                )
            }
            Refuse::Duplicate => f.write_str("fingerprint is already held"),
            Refuse::LeakBelowUnit => {
                f.write_str("leak is above zero and rounds to nothing in Q32.31")
            }
            Refuse::Gap { steps } => write!(
                f,
                "a read {steps} steps on takes more than {MAX_READ_STEPS} steps"
            ),
            Refuse::Predictor { record, query } => {
                write!(
                    f,
                    "predictor version mismatch (record={record}, query={query})"
                )
            }
        }
    }
}

/// The most multiplications one read of a leak makes: about a quarter of a
/// second. A read stops earlier once it is under the floor.
pub const MAX_READ_STEPS: u64 = 1 << 24;

/// One leak and one floor, shared by every record in `records`.
#[derive(Clone, Debug, PartialEq)]
pub struct Hold {
    rho: f64,
    theta: f64,
    records: Vec<Record>,
}

impl Hold {
    /// `ρ` in `[0, 1)`, `θ > 0`. Anything else is a refusal. No default.
    pub fn new(rho: f64, theta: f64) -> Result<Self, Refuse> {
        if !rho.is_finite() || !(0.0..1.0).contains(&rho) {
            return Err(Refuse::Leak);
        }
        if rho > 0.0 && from_f64(1.0 - rho) == Q32_31::ONE {
            return Err(Refuse::LeakBelowUnit);
        }
        if !theta.is_finite() || theta <= 0.0 {
            return Err(Refuse::Floor);
        }
        Ok(Self {
            rho,
            theta,
            records: Vec::new(),
        })
    }

    pub fn leak(&self) -> f64 {
        self.rho
    }

    pub fn floor(&self) -> f64 {
        self.theta
    }

    /// A held fingerprint is [`Refuse::Duplicate`]. One that has leaked below
    /// `θ` by the new record's step is not held: it is dropped and replaced.
    pub fn insert(&mut self, record: Record) -> Result<(), Refuse> {
        fits(record.amplitude())?;
        if let Some(idx) = self
            .records
            .iter()
            .position(|held| held.fingerprint() == record.fingerprint())
        {
            let held = self.records[idx];
            let now = record.touched();
            if now < held.touched() {
                return Err(Refuse::Step {
                    now,
                    touched: held.touched(),
                });
            }
            if self.leaked(held.amplitude(), now - held.touched())? >= self.theta {
                return Err(Refuse::Duplicate);
            }
            self.records.remove(idx);
        }
        self.records.push(record);
        Ok(())
    }

    /// Records in the store, the forgotten ones not yet dropped included.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Drop every record that is below `θ` at `now`, and every record whose
    /// read at `now` is [`Refuse::Gap`]: no read at that step or later can
    /// answer it. Returns how many.
    pub fn sweep(&mut self, now: u64) -> usize {
        let before = self.records.len();
        let kept: Vec<Record> = self
            .records
            .iter()
            .copied()
            .filter(|r| {
                now < r.touched()
                    || self
                        .leaked(r.amplitude(), now - r.touched())
                        .is_ok_and(|a| a >= self.theta)
            })
            .collect();
        self.records = kept;
        before - self.records.len()
    }

    /// Amplitude at `now` after `a · (1 − ρ)^Δt`. `Ok(None)` is not held.
    /// Below `θ` the record is dropped. A different predictor version is
    /// [`Refuse::Predictor`] and names both versions.
    pub fn query(
        &mut self,
        fingerprint: Fingerprint,
        version: PredictorVersion,
        now: u64,
    ) -> Result<Option<f64>, Refuse> {
        let Some(idx) = self.locate(fingerprint, version, now)? else {
            return Ok(None);
        };
        let record = self.records[idx];
        let amplitude = self.leaked(record.amplitude(), now - record.touched())?;
        if amplitude < self.theta {
            self.records.remove(idx);
            return Ok(None);
        }
        Ok(Some(amplitude))
    }

    /// Leak to `now`, then multiply by `e^s`. `s` is surprise retired, in nats.
    /// The same version rule as [`Self::query`].
    pub fn recall(
        &mut self,
        fingerprint: Fingerprint,
        version: PredictorVersion,
        now: u64,
        surprise: f64,
    ) -> Result<Option<f64>, Refuse> {
        if !surprise.is_finite() || surprise < 0.0 {
            return Err(Refuse::Surprise);
        }
        let Some(idx) = self.locate(fingerprint, version, now)? else {
            return Ok(None);
        };
        let record = self.records[idx];
        let leaked = self.leaked(record.amplitude(), now - record.touched())?;
        let amplitude = pumped(leaked, surprise)?;
        fits(amplitude)?;
        if amplitude < self.theta {
            self.records.remove(idx);
            return Ok(None);
        }
        let Ok(updated) = record.with_amplitude(amplitude, now) else {
            return Err(Refuse::Overflow);
        };
        self.records[idx] = updated;
        Ok(Some(amplitude))
    }

    /// Replace a record measured under another predictor with a measurement
    /// under the current one. The same fingerprint. A record already under
    /// this predictor is [`Refuse::Duplicate`]. A fingerprint that is not
    /// held is added.
    pub fn remeasure(&mut self, record: Record) -> Result<(), Refuse> {
        fits(record.amplitude())?;
        if let Some(idx) = self
            .records
            .iter()
            .position(|held| held.fingerprint() == record.fingerprint())
        {
            if self.records[idx].predictor() == record.predictor() {
                return Err(Refuse::Duplicate);
            }
            self.records[idx] = record;
            return Ok(());
        }
        self.records.push(record);
        Ok(())
    }

    /// Oracle: one exact big-integer product, associated as a running power.
    /// [`Self::query`] does not call this. The read path (`leaked`) multiplies
    /// and cuts once a step.
    pub fn leak_eager(&self, amplitude: Q32_31, steps: u64) -> Q32_31 {
        Q32_31(wide::eager(amplitude.0, self.keep_raw(), steps))
    }

    /// Oracle: the same product, associated as one power. Not the read path.
    pub fn leak_lazy(&self, amplitude: Q32_31, steps: u64) -> Q32_31 {
        Q32_31(wide::lazy(amplitude.0, self.keep_raw(), steps))
    }

    fn keep_raw(&self) -> i64 {
        from_f64(1.0 - self.rho).0
    }

    /// The leak a read uses: one [`om_fixed::cordic::mul`] per step.
    /// `ρ = 0` changes nothing. Below `θ` the loop stops. This is not the
    /// big-integer oracle. A read of more than [`MAX_READ_STEPS`] steps is
    /// refused before the loop where [`lower_bound`] shows that it would still
    /// be at the floor or above after that many. Where it is so and the bound
    /// can not show it, the loop runs that long and then refuses.
    fn leaked(&self, amplitude: f64, dt: u64) -> Result<f64, Refuse> {
        if self.rho == 0.0 || dt == 0 {
            return Ok(amplitude);
        }
        let keep = from_f64(1.0 - self.rho);
        let mut q = from_f64(amplitude);
        if dt > MAX_READ_STEPS && lower_bound(q, keep).to_f64() >= self.theta {
            return Err(Refuse::Gap { steps: dt });
        }
        for step in 0..dt {
            if q.to_f64() < self.theta {
                break;
            }
            if step == MAX_READ_STEPS {
                return Err(Refuse::Gap { steps: dt });
            }
            q = mul(q, keep);
        }
        Ok(q.to_f64())
    }

    fn locate(
        &self,
        fingerprint: Fingerprint,
        version: PredictorVersion,
        now: u64,
    ) -> Result<Option<usize>, Refuse> {
        let Some(idx) = self
            .records
            .iter()
            .position(|held| held.fingerprint() == fingerprint)
        else {
            return Ok(None);
        };
        let record = self.records[idx];
        if record.predictor() != version {
            return Err(Refuse::Predictor {
                record: record.predictor(),
                query: version,
            });
        }
        if now < record.touched() {
            return Err(Refuse::Step {
                now,
                touched: record.touched(),
            });
        }
        Ok(Some(idx))
    }
}

/// A value that `q`, not negative, is at or above after [`MAX_READ_STEPS`]
/// multiplications by `keep`, worked out in 1,024 parts. One multiplication
/// takes off `q·(1 − keep)` rounded up, and no later one takes off more.
fn lower_bound(q: Q32_31, keep: Q32_31) -> Q32_31 {
    const PARTS: u64 = 1024;
    let lost = i128::from(Q32_31::ONE.0 - keep.0);
    let each = i128::from(MAX_READ_STEPS / PARTS);
    let mut low = i128::from(q.0);
    for _ in 0..PARTS {
        low -= each * ((low * lost + ((1 << 31) - 1)) >> 31);
        if low <= 0 {
            return Q32_31::ZERO;
        }
    }
    Q32_31(low as i64)
}

/// Largest surprise one recall takes, in nats. The fixed-point exponential
/// is tested over `[0, 11]` and no further.
pub const MAX_SURPRISE: f64 = 11.0;

/// `a · e^s` in Q32.31: the hyperbolic CORDIC of [`om_fixed`] and one checked
/// product. No call into the platform's math library, so the bits are the
/// same on every machine. `s = 0` is exactly `a`.
fn pumped(amplitude: f64, surprise: f64) -> Result<f64, Refuse> {
    if surprise == 0.0 {
        return Ok(amplitude);
    }
    if surprise > MAX_SURPRISE {
        return Err(Refuse::Overflow);
    }
    fits(amplitude)?;
    let gain = exp_neg(Q32_31(-from_f64(surprise).0));
    let product = checked::mul(from_f64(amplitude), gain).ok_or(Refuse::Overflow)?;
    Ok(product.to_f64())
}

/// The read leak runs in Q32.31, which holds magnitudes below `2^32`. An
/// amplitude outside that would be clamped at read, so it is refused at entry.
fn fits(amplitude: f64) -> Result<(), Refuse> {
    if !amplitude.is_finite() || amplitude >= 4_294_967_296.0 {
        return Err(Refuse::Overflow);
    }
    Ok(())
}

/// Exact `raw_a · raw_keep^steps / 2^(31·steps)`, floored, then saturated to `i64`.
///
/// Eager is the product one factor at a time. Lazy is exponentiation by
/// squaring and one multiply. Both floor-divide once, at the end.
mod wide {
    struct Limbs {
        d: Vec<u64>,
    }

    impl Limbs {
        fn from_u64(v: u64) -> Self {
            if v == 0 {
                Self { d: Vec::new() }
            } else {
                Self { d: vec![v] }
            }
        }

        fn from_vec(mut d: Vec<u64>) -> Self {
            while d.last().copied() == Some(0) {
                d.pop();
            }
            Self { d }
        }

        fn is_zero(&self) -> bool {
            self.d.is_empty()
        }

        fn mul(&self, rhs: &Self) -> Self {
            if self.is_zero() || rhs.is_zero() {
                return Self::from_u64(0);
            }
            let mut out = vec![0u64; self.d.len() + rhs.d.len()];
            for i in 0..self.d.len() {
                let mut carry = 0u128;
                for j in 0..rhs.d.len() {
                    let t = u128::from(out[i + j])
                        + u128::from(self.d[i]) * u128::from(rhs.d[j])
                        + carry;
                    out[i + j] = t as u64;
                    carry = t >> 64;
                }
                out[i + rhs.d.len()] = carry as u64;
            }
            Self::from_vec(out)
        }

        fn add_one(&self) -> Self {
            let mut d = self.d.clone();
            if d.is_empty() {
                return Self::from_u64(1);
            }
            let mut carry = true;
            for limb in &mut d {
                let (v, c) = limb.overflowing_add(u64::from(carry));
                *limb = v;
                carry = c;
                if !carry {
                    return Self { d };
                }
            }
            if carry {
                d.push(1);
            }
            Self { d }
        }

        /// Quotient and whether the low `bits` were nonzero.
        fn shr(&self, bits: u128) -> (Self, bool) {
            if self.is_zero() {
                return (Self::from_u64(0), false);
            }
            let limb_shift = bits / 64;
            if limb_shift >= self.d.len() as u128 {
                return (Self::from_u64(0), true);
            }
            let limb_shift = limb_shift as usize;
            let bit_shift = (bits % 64) as u32;
            let mut rem = self.d[..limb_shift].iter().any(|limb| *limb != 0);
            if bit_shift > 0 {
                let mask = (1u64 << bit_shift) - 1;
                rem |= self.d[limb_shift] & mask != 0;
            }
            let out = if bit_shift == 0 {
                self.d[limb_shift..].to_vec()
            } else {
                let down = bit_shift;
                let up = 64 - bit_shift;
                let mut out = Vec::with_capacity(self.d.len() - limb_shift);
                for i in limb_shift..self.d.len() {
                    let mut v = self.d[i] >> down;
                    if i + 1 < self.d.len() {
                        v |= self.d[i + 1] << up;
                    }
                    out.push(v);
                }
                out
            };
            (Self::from_vec(out), rem)
        }

        fn to_i64_pos(&self) -> i64 {
            if self.d.len() > 1 || self.d.first().copied().unwrap_or(0) > i64::MAX as u64 {
                i64::MAX
            } else {
                self.d.first().copied().unwrap_or(0) as i64
            }
        }

        fn to_i64_neg(&self) -> i64 {
            let Some(limb) = self.d.first().copied() else {
                return 0;
            };
            if self.d.len() > 1 || limb >= 1u64 << 63 {
                i64::MIN
            } else {
                -(limb as i64)
            }
        }
    }

    struct Signed {
        neg: bool,
        mag: Limbs,
    }

    fn abs_i64(v: i64) -> Signed {
        Signed {
            neg: v < 0,
            mag: Limbs::from_u64(v.unsigned_abs()),
        }
    }

    fn reduce(cur: Signed, steps: u64) -> i64 {
        if cur.mag.is_zero() {
            return 0;
        }
        let (quot, rem) = cur.mag.shr(u128::from(steps) * 31);
        if !cur.neg {
            return quot.to_i64_pos();
        }
        let ceil = if rem { quot.add_one() } else { quot };
        ceil.to_i64_neg()
    }

    pub(super) fn eager(amplitude: i64, keep: i64, steps: u64) -> i64 {
        let mut cur = abs_i64(amplitude);
        let k = abs_i64(keep);
        for _ in 0..steps {
            if k.neg {
                cur.neg = !cur.neg;
            }
            cur.mag = cur.mag.mul(&k.mag);
            if cur.mag.is_zero() {
                cur.neg = false;
            }
        }
        reduce(cur, steps)
    }

    pub(super) fn lazy(amplitude: i64, keep: i64, steps: u64) -> i64 {
        let a = abs_i64(amplitude);
        let k = abs_i64(keep);
        let mut pow = Limbs::from_u64(1);
        let mut base = k.mag;
        let mut exp = steps;
        while exp > 0 {
            if exp & 1 == 1 {
                pow = pow.mul(&base);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base);
            }
        }
        let mut cur = Signed {
            neg: a.neg ^ (k.neg && steps % 2 == 1),
            mag: a.mag.mul(&pow),
        };
        if cur.mag.is_zero() {
            cur.neg = false;
        }
        reduce(cur, steps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_fixed::cordic::mul;

    #[test]
    fn the_bound_is_never_above_what_the_loop_reaches() {
        for (amplitude, lost) in [(1.0, 1), (2.0, 2), (1000.0, 100), (3.0e-6, 5)] {
            let q = from_f64(amplitude);
            let keep = Q32_31(Q32_31::ONE.0 - lost);
            let reached = (0..MAX_READ_STEPS).fold(q, |q, _| mul(q, keep));
            let bound = lower_bound(q, keep);
            assert!(bound <= reached, "{amplitude} {lost}");
            // And it is close enough to be of use at the slowest leaks.
            if lost <= 2 {
                assert!(bound.0 > reached.0 / 100 * 99, "{amplitude} {lost}");
            }
        }
    }

    fn fp(i: usize) -> Fingerprint {
        let mut bytes = [0u8; 32];
        let n = i as u16;
        bytes[0] = n as u8;
        bytes[1] = (n >> 8) as u8;
        Fingerprint(bytes)
    }

    /// `exp(uniform(-3, 3))` from `random.Random(20261214 + 5)` in
    /// `check_p` (P1). Raw f64 bits, so the draws are the script's.
    const P1_BITS: [u64; 200] = [
        0x3ffb6bcccdb4442a,
        0x402172351d036f38,
        0x400c50e03da4c02d,
        0x3ff11b5e792621e8,
        0x3ff479ae93956ad9,
        0x400864f4b0aa83e4,
        0x40243e33251072e4,
        0x3fc5cf678aa87e14,
        0x3feb7bcbcad9697d,
        0x3fe8b156097d6a06,
        0x3ff6f91cc83768fa,
        0x3ffed419e2dab18d,
        0x3fb8b59077da8afd,
        0x402dc3d198c4c0c1,
        0x3fc36ffae51353db,
        0x401ee9aca33ef8dd,
        0x3fd096bba9ab46e5,
        0x3fe8bf3d2421ef42,
        0x40116a7ab13cffeb,
        0x402edb0854c93362,
        0x3fdbbde8f804cade,
        0x3fb9f198dd0c0d58,
        0x3fed75c2454d1e20,
        0x4015190536085048,
        0x402306113669d3bc,
        0x3feaffae11ca11b9,
        0x4009fb23bc3a3e86,
        0x40208c9cec31174e,
        0x401d69c48d488c25,
        0x3fe450774948f51f,
        0x402c64781d7cb90a,
        0x400a9244c656d544,
        0x3fc45ff30286fac7,
        0x3fe1846e189b3be1,
        0x3fd5989ecc95c2de,
        0x3fb48a4ce237ad55,
        0x3fb4e8a35958b88d,
        0x40006608561a65c2,
        0x3fd553c3b08b8903,
        0x3ff763624a9c9f0d,
        0x401cd8718c0f4ce1,
        0x3ffd596c04376ba9,
        0x3fdbaf98e198bd3e,
        0x4026d3721e9655de,
        0x3faadd9006935a4e,
        0x3ff38b09ec348044,
        0x3fb3f314bdb3909a,
        0x40219dd3713bbda5,
        0x401e88d823890da4,
        0x4001dcf28b08d725,
        0x400456767fe69078,
        0x3fb338a209aa0a3b,
        0x3fb19fd5d22fe67b,
        0x3fc4de94b790c2c6,
        0x3feb18f426964408,
        0x3fe20b812532c991,
        0x3fdeb6d9acde9c1c,
        0x3fbd42b753876118,
        0x3fd0b9dce40c1d67,
        0x3fd07ad0140a16db,
        0x40055ef5f8e253f8,
        0x3ff48cabb7807ded,
        0x4001eeb90ca8bf4f,
        0x402d28d236233c10,
        0x3fe27019bcbf7a51,
        0x400df051856159ca,
        0x3fb0805bd51ee328,
        0x4018affe7b265e73,
        0x3fdd6b72c723a7d3,
        0x402f48601544dd6f,
        0x3ff1b70314d95089,
        0x3fc62651bbd168a0,
        0x3fdcdf76f1e810cd,
        0x3fc24e54ab4c9916,
        0x4003cc3df28dcc90,
        0x3ffbb4b0baccf0d3,
        0x400026fe3fa775f9,
        0x3fff7d09d828a3ab,
        0x3fbcb965ca44420f,
        0x3fae4f82029594d5,
        0x3fbdf7355638024c,
        0x4003f7ad379e943c,
        0x4001eef53147ae41,
        0x3fff2465ebfebeee,
        0x3ffe0c0d1c72439a,
        0x3fb293833888b971,
        0x3ffb073741cbdcae,
        0x401a50438444e585,
        0x3fb3ab01172b2acd,
        0x3fe76b7ed6794639,
        0x4023fdbdbd9fda91,
        0x3ff3ca6e5830ff37,
        0x4032129bb6ec64c4,
        0x400cab0765ea63b9,
        0x400c242cced8c850,
        0x3fc5355c3cf88b6b,
        0x3fd804bdeffb2f17,
        0x4013f41d8c35f495,
        0x40305388acdc200f,
        0x40260066c8ccbe40,
        0x3fd85d3bffe675af,
        0x400f1fb0bd3c50ca,
        0x4008c93316920e5f,
        0x3fc4f417f380c8f6,
        0x3ff53684290bb06a,
        0x3fd84278209c263d,
        0x4019afd54c6e1603,
        0x401cb8ef1538e272,
        0x3fb3ee7a55b4a9e9,
        0x3fdf9416c475ae6a,
        0x3feb2a1bc79cfeb3,
        0x3fc407b8dfdf2c70,
        0x40023c589a842199,
        0x40015ebfa8d310e2,
        0x3fc5306101d67086,
        0x4001cda894c424a7,
        0x3ff76debbabdbe16,
        0x3ffcb61d8ff599ba,
        0x3fc07fbe1de05c95,
        0x3ff2087cfbc2cd78,
        0x3fc9b28d965a6322,
        0x3fd481880994538e,
        0x3ff3dceb6f0f9c76,
        0x40157f02a436d4cc,
        0x3ffddedf370723cc,
        0x3fb5e76231b0e317,
        0x400495af2754dbd3,
        0x3fe531f033443762,
        0x3fac4e5681c50cac,
        0x3ffbec94acce8808,
        0x3ff8e06bb701ca10,
        0x3ff88b411d095f1c,
        0x4030b0c7b8a743db,
        0x3ffa5ee1601f0574,
        0x3ff015095061c2f2,
        0x3fe8f040b864025b,
        0x3fbf44abf1170d51,
        0x3fb7beb8dbab1831,
        0x402543790c644c3f,
        0x4032f582fba4fbc4,
        0x402aa1b7f838b510,
        0x3ff44a425aebb449,
        0x3fe545d83153a31d,
        0x3fc0da9aa31037df,
        0x401f2872f49644ba,
        0x3fdbee0b0fbe1139,
        0x3ff3a931bd11e98b,
        0x3fd29bc96ad601a5,
        0x3fc918cc11b52f6e,
        0x3ffe935981665150,
        0x3fbe47ee0237f430,
        0x3fb039e6fcb3e192,
        0x3fcb66351e8bfbbc,
        0x400a7ac04a387cad,
        0x400703f2819cb3af,
        0x4015980344703662,
        0x4005fc4df2941a5c,
        0x3fd7402bea77c60f,
        0x400be872b84dcbcd,
        0x4004649f2f76b888,
        0x3faeed60fdf125ce,
        0x3fb01c903d1f4228,
        0x401993b11eef358c,
        0x3fbe298c58950e7d,
        0x402b1b11122ac038,
        0x3fcd9507533cfff6,
        0x3fcd7e3d9e94f022,
        0x3fd5d8c8d8eaf828,
        0x3fe699b40ab620a3,
        0x402df58d13389fcd,
        0x3ffe7302f7c15550,
        0x40154992610ced9c,
        0x3fd0e08088c2bb9f,
        0x3ff72c8bdc4f7d02,
        0x3fe3593f657be99a,
        0x3fe9079663dbc967,
        0x3fc685098a5f4818,
        0x4030c1b7a233acbb,
        0x4029cc22f602ecae,
        0x3fcf8736e22a7768,
        0x3fb8aa6d7e33fcc6,
        0x3fc190bbbfabf029,
        0x3ff4e41508e2097f,
        0x401946d53e19d0d9,
        0x402efaf98e607e1d,
        0x3fc0f9a360ae58e9,
        0x4018fca0ead5f479,
        0x402ad8fec0b961eb,
        0x400720eed6a3f4f5,
        0x3fd1192c67a0070f,
        0x3fd9dde59b227319,
        0x3fce6f83a173721d,
        0x3fdb6ba48b84266b,
        0x3fb43abeb084de44,
        0x4012c6163cb22d35,
        0x3fde687be022295a,
        0x3fbb47561405efa3,
        0x3fdf5029943a3eb7,
        0x3fef28a12b561ffc,
        0x3ff7474b811d688d,
    ];

    fn p1_amplitudes() -> [f64; 200] {
        std::array::from_fn(|i| f64::from_bits(P1_BITS[i]))
    }

    /// Check P1. `rho` 0.05 and floor 0.01 are `check_p`'s. Lifetime is the
    /// first step at which the leaked amplitude is strictly below the floor.
    /// The hold does not sort; this test sorts the observed steps.
    #[test]
    fn p1_lifetime_and_eviction_order() {
        let rho = 0.05;
        let theta = 0.01;
        let amplitudes = p1_amplitudes();
        let version = PredictorVersion(1);
        let mut hold = Hold::new(rho, theta).unwrap();
        for (i, amplitude) in amplitudes.iter().copied().enumerate() {
            hold.insert(Record::new(fp(i), amplitude, version, 0).unwrap())
                .unwrap();
        }
        let mut lives = [0u64; 200];
        let mut open = 200usize;
        let mut step = 0u64;
        while open > 0 {
            step += 1;
            assert!(step < 10_000, "a record did not fall below the floor");
            for (i, life) in lives.iter_mut().enumerate() {
                if *life != 0 {
                    continue;
                }
                if hold.query(fp(i), version, step).unwrap().is_none() {
                    *life = step;
                    open -= 1;
                }
            }
        }
        let mut worst = 0.0f64;
        for (amplitude, life) in amplitudes.iter().copied().zip(lives) {
            let predicted = (amplitude / theta).ln() / -(1.0 - rho).ln();
            worst = worst.max((f64::from(u32::try_from(life).unwrap()) - predicted).abs());
        }
        let mut order: Vec<usize> = (0..amplitudes.len()).collect();
        order.sort_by(|&i, &j| amplitudes[i].total_cmp(&amplitudes[j]));
        let inversions = order
            .windows(2)
            .filter(|pair| lives[pair[0]] > lives[pair[1]])
            .count();
        let min_life = *lives.iter().min().unwrap();
        let max_life = *lives.iter().max().unwrap();
        println!(
            "P1 200 items, rho {rho}, floor {theta}: largest gap to the formula {worst:.3} steps, {inversions} order inversions; lifetimes {min_life} to {max_life} steps"
        );
        assert!(worst <= 1.0, "worst gap {worst}");
        assert_eq!(inversions, 0);
        assert_eq!(min_life, 33);
        assert_eq!(max_life, 148);
        assert_eq!(lives[0], 101);
        assert_eq!(lives[1], 133);
    }

    /// Check P2. One recall of `s` = 0.7 nats at step 20. No pump is the
    /// script's `lifetime(-1)`.
    #[test]
    fn p2_recall_extends_life() {
        let rho = 0.05;
        let theta = 0.01;
        let surprise = 0.7;
        let pump_at = 20u64;
        let base = lifetime(rho, theta, None, surprise);
        let pumped = lifetime(rho, theta, Some(pump_at), surprise);
        let predicted = surprise / -(1.0 - rho).ln();
        let extension = f64::from(u32::try_from(pumped - base).unwrap());
        println!(
            "P2 lifetime {base} steps, {pumped} after one recall worth {surprise} nats at step {pump_at}; predicted extension {predicted:.2}"
        );
        assert!((extension - predicted).abs() <= 1.0);
        assert_eq!(base, 90);
        assert_eq!(pumped, 104);
    }

    fn lifetime(rho: f64, theta: f64, pump_at: Option<u64>, surprise: f64) -> u64 {
        let mut hold = Hold::new(rho, theta).unwrap();
        let version = PredictorVersion(1);
        let id = fp(0);
        hold.insert(Record::new(id, 1.0, version, 0).unwrap())
            .unwrap();
        for step in 1..10_000 {
            let still = if pump_at == Some(step) {
                hold.recall(id, version, step, surprise).unwrap()
            } else {
                hold.query(id, version, step).unwrap()
            };
            if still.is_none() {
                return step;
            }
        }
        panic!("did not fall below the floor");
    }

    /// Check P4. Angle 0.7, scalar `(0.9, 0.9)`, non-scalar `(0.9, 0.6)`,
    /// `v = (0.3, 1.1)`, norms 1 and 0.8. The hold's own factor is the one
    /// `ρ` from P1, applied to every record.
    #[test]
    fn p4_only_a_scalar_commutes_with_rotation() {
        let (cos_t, sin_t) = (0.7_f64.cos(), 0.7_f64.sin());
        let rot = |v: (f64, f64)| (cos_t * v.0 - sin_t * v.1, sin_t * v.0 + cos_t * v.1);
        let dec = |v: (f64, f64), d: (f64, f64)| (d.0 * v.0, d.1 * v.1);
        let v = (0.3, 1.1);
        let defect = |d: (f64, f64)| {
            let p = dec(rot(v), d);
            let q = rot(dec(v, d));
            let dx = p.0 - q.0;
            let dy = p.1 - q.1;
            (dx * dx + dy * dy).sqrt()
        };
        let iso = defect((0.9, 0.9));
        let aniso = defect((0.9, 0.6));
        let norm = |v: (f64, f64)| (v.0 * v.0 + v.1 * v.1).sqrt();
        let nb = norm(dec((0.0, 1.0), (0.9, 0.6)));
        let ns = norm(dec((0.8, 0.0), (0.9, 0.6)));
        assert!(iso < 1e-12, "scalar commutator {iso}");
        assert!(aniso > 0.05, "non-scalar commutator {aniso}");
        assert!(ns > nb, "reordered norms {nb} and {ns}");

        let rho = 0.05;
        let theta = 0.01;
        let amplitudes = p1_amplitudes();
        let mut hold = Hold::new(rho, theta).unwrap();
        let version = PredictorVersion(1);
        hold.insert(Record::new(fp(0), amplitudes[0], version, 0).unwrap())
            .unwrap();
        hold.insert(Record::new(fp(1), amplitudes[1], version, 0).unwrap())
            .unwrap();
        let step = 10u64;
        let left = hold.query(fp(0), version, step).unwrap().unwrap() / amplitudes[0];
        let right = hold.query(fp(1), version, step).unwrap().unwrap() / amplitudes[1];
        assert!(
            (left - right).abs() <= 1e-8 * left.abs(),
            "one factor, two records: {left} and {right}"
        );
    }

    /// Lazy and eager Q32.31, same `ρ` as P1. The raw `i64` is compared, not the f64.
    #[test]
    fn q32_lazy_and_eager_agree_on_the_raw_bits() {
        let rho = 0.05;
        let theta = 0.01;
        let hold = Hold::new(rho, theta).unwrap();
        let keep = from_f64(1.0 - rho);
        let mut compared = 0u64;
        for bits in P1_BITS {
            let amplitude = from_f64(f64::from_bits(bits));
            for steps in 0..=160 {
                let eager = hold.leak_eager(amplitude, steps);
                let lazy = hold.leak_lazy(amplitude, steps);
                assert_eq!(eager.0, lazy.0, "steps {steps}");
                compared += 1;
            }
            assert_eq!(hold.leak_eager(amplitude, 1).0, mul(amplitude, keep).0);
            assert_eq!(hold.leak_lazy(amplitude, 1).0, mul(amplitude, keep).0);
        }
        // `1 · (1 − ρ)^steps` fits in i128 for these steps, so the wide product
        // can be checked against a direct multiply. Larger P1 amplitudes do not.
        let one = from_f64(1.0);
        for steps in 1u32..=3 {
            let mut product = i128::from(one.0);
            for _ in 0..steps {
                product *= i128::from(keep.0);
            }
            let raw = (product >> (31 * steps)) as i64;
            assert_eq!(hold.leak_eager(one, u64::from(steps)).0, raw);
            assert_eq!(hold.leak_lazy(one, u64::from(steps)).0, raw);
        }
        let negative = from_f64(-1.5);
        for steps in 0..=8 {
            assert_eq!(
                hold.leak_eager(negative, steps).0,
                hold.leak_lazy(negative, steps).0
            );
            compared += 1;
        }
        assert_eq!(hold.leak_eager(negative, 1).0, mul(negative, keep).0);
        assert_eq!(hold.leak_eager(Q32_31::ZERO, 5).0, 0);
        assert_eq!(hold.leak_lazy(Q32_31::ZERO, 5).0, 0);
        println!(
            "Q32.31 oracle pair agrees on {compared} raw i64 values; one step equals om_fixed mul"
        );
        let mut chained = from_f64(1.0);
        chained = mul(chained, keep);
        chained = mul(chained, keep);
        let mut live = Hold::new(rho, theta).unwrap();
        live.insert(Record::new(fp(3), 1.0, PredictorVersion(1), 0).unwrap())
            .unwrap();
        let read = live.query(fp(3), PredictorVersion(1), 2).unwrap().unwrap();
        assert_eq!(read.to_bits(), chained.to_f64().to_bits());
    }

    /// Check X6. `rho` 0.05, floor 0.01, `s0` 0.6, recall every 10 steps,
    /// absorb factors 0.7 and 1.0, horizon 20_000. The factors are the
    /// script's; the recall call takes the current `s` and nothing else.
    #[test]
    fn x6_absorbed_is_evicted_and_unabsorbed_is_held() {
        let rho = 0.05_f64;
        let theta = 0.01_f64;
        let s0 = 0.6_f64;
        let horizon = 20_000u64;
        let need = -10.0 * (1.0 - rho).ln();
        assert!(s0 > need, "break-even {need}, s0 {s0}");
        let mut hold = Hold::new(rho, theta).unwrap();
        let version = PredictorVersion(1);
        let absorbed = fp(0);
        let unabsorbed = fp(1);
        hold.insert(Record::new(absorbed, 1.0, version, 0).unwrap())
            .unwrap();
        hold.insert(Record::new(unabsorbed, 1.0, version, 0).unwrap())
            .unwrap();
        let mut s_absorbed = s0;
        let mut s_unabsorbed = s0;
        let mut refused = 0u32;
        let mut dead_at = None;
        for step in 1..=horizon {
            if step % 10 == 0 {
                if dead_at.is_none()
                    && hold
                        .recall(absorbed, version, step, s_absorbed)
                        .unwrap()
                        .is_none()
                {
                    dead_at = Some(step);
                }
                s_absorbed *= 0.7;
                // Above break-even the amplitude grows without bound (the
                // derivation sets no ceiling; open). At the Q32.31 range the
                // recall is refused by name and the record is left, not clamped.
                match hold.recall(unabsorbed, version, step, s_unabsorbed) {
                    Ok(held) => assert!(held.is_some(), "unabsorbed dropped at step {step}"),
                    Err(Refuse::Overflow) => refused += 1,
                    Err(other) => panic!("step {step}: {other}"),
                }
                s_unabsorbed *= 1.0;
            } else if dead_at.is_none() && hold.query(absorbed, version, step).unwrap().is_none() {
                dead_at = Some(step);
            }
        }
        println!(
            "X6 recall every 10 steps worth {s0} nats (break-even {need:.3}): absorbed gone at step {dead_at:?}; unabsorbed still held after {horizon} steps"
        );
        println!("X6 recalls refused at the Q32.31 range: {refused}");
        assert!(refused > 0);
        assert_eq!(dead_at, Some(129));
        assert!(hold.query(unabsorbed, version, horizon).unwrap().is_some());
        assert!(hold.query(absorbed, version, horizon).unwrap().is_none());
    }

    #[test]
    fn version_mismatch_names_both_versions_and_does_not_drop() {
        let mut hold = Hold::new(0.05, 0.01).unwrap();
        let id = fp(3);
        let held = PredictorVersion(1);
        hold.insert(Record::new(id, 1.0, held, 0).unwrap()).unwrap();
        let query = PredictorVersion(2);
        let err = hold.query(id, query, 0).unwrap_err();
        assert_eq!(
            err,
            Refuse::Predictor {
                record: held,
                query,
            }
        );
        assert_eq!(
            err.to_string(),
            "predictor version mismatch (record=1, query=2)"
        );
        assert_eq!(hold.query(id, held, 0).unwrap(), Some(1.0));
        let recall_err = hold.recall(id, PredictorVersion(9), 0, 0.7).unwrap_err();
        assert_eq!(
            recall_err.to_string(),
            "predictor version mismatch (record=1, query=9)"
        );
        assert_eq!(hold.query(id, held, 0).unwrap(), Some(1.0));
    }

    /// A read far in the future returns at once: at ρ = 0 nothing has leaked,
    /// and at ρ > 0 the record is dropped as soon as it is below θ.
    #[test]
    fn a_read_far_ahead_does_not_walk_every_step() {
        let version = PredictorVersion(1);
        let mut still = Hold::new(0.0, 0.01).unwrap();
        still
            .insert(Record::new(fp(1), 1.0, version, 0).unwrap())
            .unwrap();
        assert_eq!(still.query(fp(1), version, u64::MAX).unwrap(), Some(1.0));
        let mut leaky = Hold::new(0.05, 0.01).unwrap();
        leaky
            .insert(Record::new(fp(1), 1.0, version, 0).unwrap())
            .unwrap();
        assert_eq!(leaky.query(fp(1), version, u64::MAX).unwrap(), None);
        assert_eq!(leaky.query(fp(1), version, 0).unwrap(), None);
    }

    /// A record past its lifetime does not block its own fingerprint, under
    /// the same predictor or a later one, and a sweep drops the forgotten.
    #[test]
    fn a_forgotten_record_does_not_block_its_fingerprint() {
        let old = PredictorVersion(1);
        let new = PredictorVersion(2);
        let mut hold = Hold::new(0.05, 0.01).unwrap();
        hold.insert(Record::new(fp(1), 1.0, old, 0).unwrap())
            .unwrap();
        hold.insert(Record::new(fp(2), 1.0, old, 0).unwrap())
            .unwrap();
        assert_eq!(
            hold.insert(Record::new(fp(1), 1.0, new, 10).unwrap()),
            Err(Refuse::Duplicate)
        );
        // ln(1/0.01)/-ln(0.95) is 89.8 steps.
        hold.insert(Record::new(fp(1), 2.0, new, 200).unwrap())
            .unwrap();
        assert_eq!(hold.len(), 2);
        assert_eq!(hold.query(fp(1), new, 200).unwrap(), Some(2.0));
        assert_eq!(hold.sweep(200), 1);
        assert_eq!(hold.len(), 1);
        assert!(!hold.is_empty());
    }

    #[test]
    fn refusals_name_the_cause() {
        assert_eq!(Hold::new(1.0, 0.01), Err(Refuse::Leak));
        assert_eq!(Hold::new(-0.1, 0.01), Err(Refuse::Leak));
        assert_eq!(Hold::new(f64::NAN, 0.01), Err(Refuse::Leak));
        assert_eq!(Hold::new(0.05, 0.0), Err(Refuse::Floor));
        assert_eq!(Hold::new(0.05, -1.0), Err(Refuse::Floor));
        assert_eq!(Hold::new(0.05, f64::NAN), Err(Refuse::Floor));
        assert!(Hold::new(0.0, 0.01).is_ok());
        let mut hold = Hold::new(0.05, 0.01).unwrap();
        let id = fp(4);
        let version = PredictorVersion(1);
        hold.insert(Record::new(id, 1.0, version, 5).unwrap())
            .unwrap();
        assert_eq!(
            hold.insert(Record::new(id, 2.0, version, 5).unwrap()),
            Err(Refuse::Duplicate)
        );
        assert_eq!(
            hold.query(id, version, 4).unwrap_err(),
            Refuse::Step { now: 4, touched: 5 }
        );
        assert_eq!(
            hold.recall(id, version, 5, -0.1).unwrap_err(),
            Refuse::Surprise
        );
        assert_eq!(
            hold.recall(id, version, 5, f64::NAN).unwrap_err(),
            Refuse::Surprise
        );
        assert_eq!(hold.query(id, version, 5).unwrap(), Some(1.0));
        assert!(hold.query(fp(99), version, 0).unwrap().is_none());
    }

    #[test]
    fn remeasure_replaces_an_older_predictor() {
        let mut hold = Hold::new(0.05, 0.01).unwrap();
        let id = fp(7);
        hold.insert(Record::new(id, 1.0, PredictorVersion(1), 0).unwrap())
            .unwrap();
        assert_eq!(
            hold.remeasure(Record::new(id, 1.5, PredictorVersion(1), 4).unwrap()),
            Err(Refuse::Duplicate)
        );
        hold.remeasure(Record::new(id, 1.5, PredictorVersion(2), 4).unwrap())
            .unwrap();
        assert!(matches!(
            hold.query(id, PredictorVersion(1), 4).unwrap_err(),
            Refuse::Predictor { .. }
        ));
        assert_eq!(hold.query(id, PredictorVersion(2), 4).unwrap(), Some(1.5));
    }

    /// Nothing above the Q32.31 range enters the hold, so a read never clamps.
    #[test]
    fn an_amplitude_past_the_fixed_point_range_is_refused_at_entry() {
        let version = PredictorVersion(1);
        let mut hold = Hold::new(0.05, 0.01).unwrap();
        let big = Record::new(fp(9), 5.0e9, version, 0).unwrap();
        assert_eq!(hold.insert(big), Err(Refuse::Overflow));
        assert_eq!(hold.remeasure(big), Err(Refuse::Overflow));
        assert!(hold.is_empty());
        hold.insert(Record::new(fp(9), 4.0e9, version, 0).unwrap())
            .unwrap();
        assert_eq!(hold.recall(fp(9), version, 1, 1.0), Err(Refuse::Overflow));
        let read = hold.query(fp(9), version, 1).unwrap().unwrap();
        assert!((read - 3.8e9).abs() < 1.0, "read {read}");
    }

    #[test]
    fn an_overflowing_recall_leaves_the_record() {
        let mut hold = Hold::new(0.0, 0.01).unwrap();
        let id = fp(8);
        let version = PredictorVersion(1);
        hold.insert(Record::new(id, 1.0, version, 0).unwrap())
            .unwrap();
        assert_eq!(
            hold.recall(id, version, 3, 800.0).unwrap_err(),
            Refuse::Overflow
        );
        assert_eq!(hold.query(id, version, 3).unwrap(), Some(1.0));
        assert_eq!(hold.recall(id, version, 3, 0.0).unwrap(), Some(1.0));
    }
}
