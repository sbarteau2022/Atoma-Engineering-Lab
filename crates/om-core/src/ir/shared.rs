//! What both receipt bodies hold: a value the engine reported or why it did
//! not, the sampling rule, page references and refusals.
//!
//! Provenance: ours, split out of `ir.rs` on 2026-12-27.
//! `ir.rs` was written against section 10 of
//! `evidence/intake/hypercore/AUDIT.txt` and findings H1, H2, H3, H8; no code
//! was carried over from the CoreLM source.

use super::read::{refuse, Reader};
use om_engine_ir::ids::OperationId;
use om_ir::digest::Digest32;
use om_ir::{HoleId, OmError};

/// Why the engine did not supply a field. Each is a statement about what the
/// engine has, not a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NotReportedReason {
    /// There is no kernel registry, so there is no band and no variant id.
    NoKernelRegistry,
    /// The executor counts no bytes read or written per kernel launch.
    NoPerKernelCounters,
    /// The executor counts no compiles and no graph builds.
    NoBuildCounters,
    /// Nothing counts calls to a store.
    NoStoreCounter,
    /// The ABI returns the final row's logits only, and this step has more
    /// than one row.
    OnlyFinalRowLogits,
    /// The executor runs on the CPU and has no GPU timer.
    NoGpuTimer,
    /// The executor counts no K/V bytes read.
    NoKvByteCounter,
    /// The step did not ask the engine for its logits.
    LogitsNotRequested,
}

impl NotReportedReason {
    pub const ALL: &'static [NotReportedReason] = &[
        NotReportedReason::NoKernelRegistry,
        NotReportedReason::NoPerKernelCounters,
        NotReportedReason::NoBuildCounters,
        NotReportedReason::NoStoreCounter,
        NotReportedReason::OnlyFinalRowLogits,
        NotReportedReason::NoGpuTimer,
        NotReportedReason::NoKvByteCounter,
        NotReportedReason::LogitsNotRequested,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            NotReportedReason::NoKernelRegistry => "no_kernel_registry",
            NotReportedReason::NoPerKernelCounters => "no_per_kernel_counters",
            NotReportedReason::NoBuildCounters => "no_build_counters",
            NotReportedReason::NoStoreCounter => "no_store_counter",
            NotReportedReason::OnlyFinalRowLogits => "only_final_row_logits",
            NotReportedReason::NoGpuTimer => "no_gpu_timer",
            NotReportedReason::NoKvByteCounter => "no_kv_byte_counter",
            NotReportedReason::LogitsNotRequested => "logits_not_requested",
        }
    }

    pub(super) const fn tag(self) -> u8 {
        match self {
            NotReportedReason::NoKernelRegistry => 1,
            NotReportedReason::NoPerKernelCounters => 2,
            NotReportedReason::NoBuildCounters => 3,
            NotReportedReason::NoStoreCounter => 4,
            NotReportedReason::OnlyFinalRowLogits => 5,
            NotReportedReason::NoGpuTimer => 6,
            NotReportedReason::NoKvByteCounter => 7,
            NotReportedReason::LogitsNotRequested => 8,
        }
    }

    fn from_tag(tag: u8) -> Option<NotReportedReason> {
        NotReportedReason::ALL
            .iter()
            .copied()
            .find(|r| r.tag() == tag)
    }
}

/// A value the engine supplied, or the reason it did not. Never a zero in
/// place of a missing number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reported<T> {
    Value(T),
    NotReported(NotReportedReason),
}

impl<T> Reported<T> {
    pub(crate) const fn is_reported(&self) -> bool {
        matches!(self, Reported::Value(_))
    }
}

pub(super) fn put_reported<T>(
    out: &mut Vec<u8>,
    r: &Reported<T>,
    put: impl FnOnce(&mut Vec<u8>, &T),
) {
    match r {
        Reported::Value(v) => {
            out.push(0x01);
            put(out, v);
        }
        Reported::NotReported(reason) => {
            out.push(0x02);
            out.push(reason.tag());
        }
    }
}

pub(super) fn read_reported<'a, T>(
    r: &mut Reader<'a>,
    field: &str,
    read: impl FnOnce(&mut Reader<'a>) -> Result<T, OmError>,
) -> Result<Reported<T>, OmError> {
    let at = r.at();
    match r.u8(field)? {
        0x01 => Ok(Reported::Value(read(r)?)),
        0x02 => {
            let at = r.at();
            let tag = r.u8("not-reported reason")?;
            NotReportedReason::from_tag(tag)
                .map(Reported::NotReported)
                .ok_or_else(|| r.unknown_tag("not-reported reason", at, tag))
        }
        tag => Err(r.unknown_tag(field, at, tag)),
    }
}

/// Which token wins when two logits are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TieRule {
    /// The lowest token id (greedy: the first maximum; seeded: the order by
    /// logit descending, then index ascending).
    LowestTokenId,
}

/// The rule that turned logits into a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingRule {
    Greedy {
        tie: TieRule,
    },
    /// Bits of the `f32` parameters, so the rule has one byte string.
    Seeded {
        seed: u64,
        temperature_bits: u32,
        top_p_bits: u32,
        top_k: u32,
        tie: TieRule,
    },
}

impl SamplingRule {
    pub const GREEDY: SamplingRule = SamplingRule::Greedy {
        tie: TieRule::LowestTokenId,
    };

    /// A seeded rule; the temperature must be finite and above zero and
    /// `top_p` in `(0, 1]`.
    pub fn seeded(seed: u64, temperature: f32, top_p: f32, top_k: u32) -> Result<Self, OmError> {
        let rule = SamplingRule::Seeded {
            seed,
            temperature_bits: temperature.to_bits(),
            top_p_bits: top_p.to_bits(),
            top_k,
            tie: TieRule::LowestTokenId,
        };
        rule.check()?;
        Ok(rule)
    }

    /// A seeded rule needs a finite temperature above zero and `0 < top_p <= 1`.
    pub fn check(&self) -> Result<(), OmError> {
        if let SamplingRule::Seeded {
            temperature_bits,
            top_p_bits,
            ..
        } = self
        {
            let (t, p) = (
                f32::from_bits(*temperature_bits),
                f32::from_bits(*top_p_bits),
            );
            if !(t.is_finite() && t > 0.0) || !(p > 0.0 && p <= 1.0) {
                return Err(refuse(
                    "core.sampling",
                    "a seeded rule needs a finite temperature above zero and 0 < top_p <= 1",
                    format!("temperature={t}, top_p={p}"),
                ));
            }
        }
        Ok(())
    }

    pub(super) fn read(r: &mut Reader<'_>) -> Result<SamplingRule, OmError> {
        let at = r.at();
        let rule = match r.u8("sampling rule")? {
            0x01 => SamplingRule::Greedy { tie: read_tie(r)? },
            0x02 => SamplingRule::Seeded {
                seed: r.u64("seed")?,
                temperature_bits: r.u32("temperature")?,
                top_p_bits: r.u32("top_p")?,
                top_k: r.u32("top_k")?,
                tie: read_tie(r)?,
            },
            tag => return Err(r.unknown_tag("sampling rule", at, tag)),
        };
        rule.check()
            .map_err(|e| r.refuse_at(at, "an invalid sampling rule", e))?;
        Ok(rule)
    }

    /// The bytes of the rule (the `sampling` production above).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            SamplingRule::Greedy { tie } => {
                out.push(0x01);
                out.push(tie_tag(*tie));
            }
            SamplingRule::Seeded {
                seed,
                temperature_bits,
                top_p_bits,
                top_k,
                tie,
            } => {
                out.push(0x02);
                out.extend_from_slice(&seed.to_le_bytes());
                out.extend_from_slice(&temperature_bits.to_le_bytes());
                out.extend_from_slice(&top_p_bits.to_le_bytes());
                out.extend_from_slice(&top_k.to_le_bytes());
                out.push(tie_tag(*tie));
            }
        }
        out
    }
}

const fn tie_tag(t: TieRule) -> u8 {
    match t {
        TieRule::LowestTokenId => 0x01,
    }
}

fn read_tie(r: &mut Reader<'_>) -> Result<TieRule, OmError> {
    let at = r.at();
    match r.u8("tie rule")? {
        0x01 => Ok(TieRule::LowestTokenId),
        tag => Err(r.unknown_tag("tie rule", at, tag)),
    }
}

/// A page (or snapshot) the step touched: where it is and what it held. The
/// digest is the tagged digest of `om-core`, whose preimage contains the
/// identity digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRef {
    pub id: u64,
    pub digest: Digest32,
}

/// A step the core refused before running it (K-R6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepRefusal {
    pub hole: HoleId,
    pub operation: Option<OperationId>,
}

/// The bytes of a [`Reported`] value.
pub(super) fn reported_bytes<T>(r: &Reported<T>, put: impl FnOnce(&mut Vec<u8>, &T)) -> Vec<u8> {
    let mut out = Vec::new();
    put_reported(&mut out, r, put);
    out
}

pub(super) fn reported_u32(r: &Reported<u32>) -> Vec<u8> {
    reported_bytes(r, |o, v| o.extend_from_slice(&v.to_le_bytes()))
}

pub(super) fn reported_u64(r: &Reported<u64>) -> Vec<u8> {
    reported_bytes(r, |o, v| o.extend_from_slice(&v.to_le_bytes()))
}

/// Writes a list: its `u32` count and then each element.
pub(super) fn put_list<T>(out: &mut Vec<u8>, items: &[T], mut put: impl FnMut(&mut Vec<u8>, &T)) {
    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for item in items {
        put(out, item);
    }
}

pub(super) fn pages_bytes(pages: &[PageRef]) -> Vec<u8> {
    let mut out = Vec::new();
    put_list(&mut out, pages, |o, p| {
        o.extend_from_slice(&p.id.to_le_bytes());
        o.extend_from_slice(&p.digest.0);
    });
    out
}

pub(super) fn read_pages(r: &mut Reader<'_>, field: &str) -> Result<Vec<PageRef>, OmError> {
    r.list(field, 40, |r| {
        Ok(PageRef {
            id: r.u64("page id")?,
            digest: r.digest("page digest")?,
        })
    })
}

pub(super) fn put_refusal(out: &mut Vec<u8>, refusal: &StepRefusal) {
    out.push(0x02);
    let code = refusal.hole.code().as_bytes();
    out.push(code.len() as u8);
    out.extend_from_slice(code);
    match refusal.operation {
        None => out.push(0x01),
        Some(op) => {
            out.push(0x02);
            out.extend_from_slice(&op.0.to_le_bytes());
        }
    }
}

pub(super) fn read_refusal(r: &mut Reader<'_>) -> Result<StepRefusal, OmError> {
    let at = r.at();
    let len = r.u8("hole code length")? as usize;
    let code = r.take(len, "hole code")?;
    let hole = HoleId::ALL
        .iter()
        .copied()
        .find(|h| h.code().as_bytes() == code)
        .ok_or_else(|| {
            r.refuse_at(
                at,
                "an unknown hole id",
                format!("code={}", String::from_utf8_lossy(code)),
            )
        })?;
    let at = r.at();
    let operation = match r.u8("refusal operation")? {
        0x01 => None,
        0x02 => Some(OperationId(r.u16("operation id")?)),
        tag => return Err(r.unknown_tag("refusal operation", at, tag)),
    };
    Ok(StepRefusal { hole, operation })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::ir::read::tests::message;

    #[test]
    fn a_seeded_rule_needs_a_finite_temperature_and_a_valid_top_p() {
        for (t, p) in [
            (0.0, 0.5),
            (-1.0, 0.5),
            (f32::NAN, 0.5),
            (f32::INFINITY, 0.5),
            (1.0, 0.0),
            (1.0, 1.5),
            (1.0, f32::NAN),
        ] {
            let m = message(SamplingRule::seeded(1, t, p, 0));
            assert!(m.contains("core.sampling"), "{t} {p}: {m}");
        }
        SamplingRule::seeded(1, 1.0, 1.0, 0).unwrap();
        // Greedy ignores the parameters and has one byte string.
        assert_eq!(SamplingRule::GREEDY.encode(), vec![0x01, 0x01]);
    }
}
