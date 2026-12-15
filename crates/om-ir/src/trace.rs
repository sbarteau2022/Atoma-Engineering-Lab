//! One step of an agent trace (ONE_MIND.md §8.4.3, packet P7-02).
//!
//! Provenance: written in this repository (packet P7-02, ONE_MIND.md §8.4.3).
//! No source file is carried.
//!
//! A step names a tool call by the digests the loop already computed, the
//! class of its outcome, the receipt that recorded it, and the regulator
//! receipt head when one is attached. It holds no prompt text and no output
//! bytes: for a call an executor ran it holds the digest of the bytes the
//! executor returned, which the loop receipt already carries, so that two
//! calls that ended the same way with different results are told apart. This crate has no SHA-256. `om-harness` hashes these bytes and is
//! the only writer and reader of the trace file.
//!
//! # The step, `om-trace-step` version 2
//!
//! ```text
//! step = "om-trace-step" (13 bytes)  version:u16 (=2)
//!        prev:digest  seq:u64  plan:digest
//!        tool_call:digest  arguments:digest
//!        outcome  output  receipt:digest  regulator
//! outcome = 0x01 refused
//!         | 0x02 gated kind
//!         | 0x03 ran ended
//!         | 0x04 executor_failed
//!         | 0x05 finished
//! kind    = 0x01 no_grant | 0x02 grant_exhausted | 0x03 executor_not_attached
//!         | 0x04 tool_not_offered | 0x05 executor_failed
//! ended   = 0x01 exited code:i32 | 0x02 signaled | 0x03 timed_out
//!         | 0x04 output_limit | 0x05 tool_returned | 0x06 tool_failed
//! output  = 0x01 none | 0x02 bytes:digest
//! regulator = 0x01 none | 0x02 head:digest
//! ```
//!
//! `plan` is the digest of the loop plan (`EntryKind::Open::plan`), binding
//! every step to its run identity. Version 1 lacked `plan` and is refused by
//! name. The gate tags and the ended tags are the ones a loop entry already
//! uses for the same facts, so a class and a receipt cannot disagree about
//! them. `refused` is only the class: the loop receipt keeps which rule fired.
//! Integers are little-endian. A digest is 32 raw bytes. Tag 0 is never used.
//! A refusal names the byte offset.

use crate::harness::{Digest32, Ended, Reader, RefusalKind};
use crate::OmError;

/// First bytes of a step encoding.
pub const STEP_MAGIC: &[u8; 13] = b"om-trace-step";
/// The step encoding version this build writes and reads.
pub const STEP_VERSION: u16 = 2;

/// The class of one step's outcome. Not the output bytes, not the text shown
/// to the model, and not an executor identity: those stay in the loop receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutcomeClass {
    /// The loop refused the call before an executor was asked.
    Refused,
    /// The capability gate refused the call. The kind is the gate's own.
    Gated(RefusalKind),
    /// An executor ran the call. [`Ended`] is how that executor said it
    /// ended, including the exit code a process reported.
    Ran(Ended),
    /// An executor was asked and could not do it.
    ExecutorFailed,
    /// The finish claim was accepted. A claim, not a verdict.
    Finished,
}

impl OutcomeClass {
    /// The canonical bytes of this class (the `outcome` production above).
    /// The outcome digest of a step is the SHA-256 of these bytes; this crate
    /// does not hash them.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        put_outcome(&mut out, self);
        out
    }
}

/// One trace step, before it is sealed into the file. `prev` and `seq` are
/// filled in by the trace log, as a receipt's are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceStep {
    /// The digest of the previous step, or all zero for the first.
    pub prev: Digest32,
    /// 0 for the first step, then consecutive.
    pub seq: u64,
    /// Digest of the loop plan, as the loop log's `Open` entry holds it.
    pub plan: Digest32,
    /// Digest of the tool call's name, as the loop records it.
    pub tool_call: Digest32,
    /// Digest of the call's arguments, as the loop records it.
    pub arguments: Digest32,
    pub outcome: OutcomeClass,
    /// Digest of the bytes the executor returned, for a call an executor ran.
    pub output: Option<Digest32>,
    /// Digest of the loop receipt that records this call.
    pub receipt: Digest32,
    /// Head of a regulator receipt attached to this step, if one is.
    pub regulator: Option<Digest32>,
}

impl TraceStep {
    /// The canonical encoding (the `step` production above).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(STEP_MAGIC);
        out.extend_from_slice(&STEP_VERSION.to_le_bytes());
        out.extend_from_slice(&self.prev.0);
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&self.plan.0);
        out.extend_from_slice(&self.tool_call.0);
        out.extend_from_slice(&self.arguments.0);
        put_outcome(&mut out, &self.outcome);
        put_optional(&mut out, self.output);
        out.extend_from_slice(&self.receipt.0);
        put_optional(&mut out, self.regulator);
        out
    }

    /// Reads a step back. `base` is the offset of `bytes[0]` in the stream
    /// that holds it, added to every offset a refusal reports; pass 0 for a
    /// step decoded on its own.
    pub fn decode(bytes: &[u8], base: usize) -> Result<TraceStep, OmError> {
        let mut r = Reader::for_site(bytes, base, "trace.step");
        r.header(STEP_MAGIC, STEP_VERSION, "trace step")?;
        let prev = r.digest("previous step digest")?;
        let seq = r.u64("sequence number")?;
        let pat = r.at();
        let plan = r.digest("plan digest")?;
        if plan == Digest32::ZERO {
            return Err(r.refuse_at(pat, "a trace step names no plan", "plan=0000000000000000"));
        }
        let tool_call = r.digest("tool-call digest")?;
        let arguments = r.digest("arguments digest")?;
        let outcome = read_outcome(&mut r)?;
        let output = read_optional(&mut r, "output", "output digest")?;
        let receipt = r.digest("receipt digest")?;
        let regulator = read_optional(&mut r, "regulator receipt", "regulator receipt head")?;
        r.finish("trace step")?;
        Ok(TraceStep {
            prev,
            seq,
            plan,
            tool_call,
            arguments,
            outcome,
            output,
            receipt,
            regulator,
        })
    }
}

fn put_outcome(out: &mut Vec<u8>, class: &OutcomeClass) {
    match class {
        OutcomeClass::Refused => out.push(0x01),
        OutcomeClass::Gated(kind) => {
            out.push(0x02);
            out.push(gate_tag(*kind));
        }
        OutcomeClass::Ran(ended) => {
            out.push(0x03);
            put_ended(out, *ended);
        }
        OutcomeClass::ExecutorFailed => out.push(0x04),
        OutcomeClass::Finished => out.push(0x05),
    }
}

fn read_outcome(r: &mut Reader<'_>) -> Result<OutcomeClass, OmError> {
    let at = r.at();
    let tag = r.u8("outcome")?;
    Ok(match tag {
        0x01 => OutcomeClass::Refused,
        0x02 => {
            let at = r.at();
            let kind = r.u8("gate refusal")?;
            OutcomeClass::Gated(read_gate(r, at, kind)?)
        }
        0x03 => OutcomeClass::Ran(read_ended(r)?),
        0x04 => OutcomeClass::ExecutorFailed,
        0x05 => OutcomeClass::Finished,
        other => return Err(r.unknown_tag("outcome", at, other)),
    })
}

/// The tags [`crate::harness_loop`] writes for a gate refusal.
fn gate_tag(kind: RefusalKind) -> u8 {
    match kind {
        RefusalKind::NoGrant => 0x01,
        RefusalKind::GrantExhausted => 0x02,
        RefusalKind::ExecutorNotAttached => 0x03,
        RefusalKind::ToolNotOffered => 0x04,
        RefusalKind::ExecutorFailed => 0x05,
    }
}

fn read_gate(r: &Reader<'_>, at: usize, tag: u8) -> Result<RefusalKind, OmError> {
    Ok(match tag {
        0x01 => RefusalKind::NoGrant,
        0x02 => RefusalKind::GrantExhausted,
        0x03 => RefusalKind::ExecutorNotAttached,
        0x04 => RefusalKind::ToolNotOffered,
        0x05 => RefusalKind::ExecutorFailed,
        other => return Err(r.unknown_tag("gate refusal", at, other)),
    })
}

/// The tags [`crate::harness_loop`] writes for [`Ended`].
fn put_ended(out: &mut Vec<u8>, ended: Ended) {
    match ended {
        Ended::Exited(code) => {
            out.push(0x01);
            out.extend_from_slice(&code.to_le_bytes());
        }
        Ended::Signaled => out.push(0x02),
        Ended::TimedOut => out.push(0x03),
        Ended::OutputLimit => out.push(0x04),
        Ended::ToolReturned => out.push(0x05),
        Ended::ToolFailed => out.push(0x06),
    }
}

fn read_ended(r: &mut Reader<'_>) -> Result<Ended, OmError> {
    let at = r.at();
    let tag = r.u8("ended")?;
    Ok(match tag {
        0x01 => Ended::Exited(r.i32("exit code")?),
        0x02 => Ended::Signaled,
        0x03 => Ended::TimedOut,
        0x04 => Ended::OutputLimit,
        0x05 => Ended::ToolReturned,
        0x06 => Ended::ToolFailed,
        other => return Err(r.unknown_tag("ended", at, other)),
    })
}

fn put_optional(out: &mut Vec<u8>, head: Option<Digest32>) {
    match head {
        None => out.push(0x01),
        Some(digest) => {
            out.push(0x02);
            out.extend_from_slice(&digest.0);
        }
    }
}

fn read_optional(
    r: &mut Reader<'_>,
    what: &'static str,
    field: &'static str,
) -> Result<Option<Digest32>, OmError> {
    let at = r.at();
    let tag = r.u8(what)?;
    match tag {
        0x01 => Ok(None),
        0x02 => Ok(Some(r.digest(field)?)),
        other => Err(r.unknown_tag(what, at, other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(outcome: OutcomeClass, regulator: Option<Digest32>) -> TraceStep {
        TraceStep {
            prev: Digest32::ZERO,
            seq: 0,
            plan: Digest32([5; 32]),
            tool_call: Digest32([1; 32]),
            arguments: Digest32([2; 32]),
            outcome,
            output: match outcome {
                OutcomeClass::Ran(_) => Some(Digest32([4; 32])),
                _ => None,
            },
            receipt: Digest32([3; 32]),
            regulator,
        }
    }

    #[test]
    fn every_class_roundtrips_with_and_without_a_regulator_head() {
        let classes = [
            OutcomeClass::Refused,
            OutcomeClass::Gated(RefusalKind::NoGrant),
            OutcomeClass::Gated(RefusalKind::GrantExhausted),
            OutcomeClass::Gated(RefusalKind::ExecutorNotAttached),
            OutcomeClass::Gated(RefusalKind::ToolNotOffered),
            OutcomeClass::Gated(RefusalKind::ExecutorFailed),
            OutcomeClass::Ran(Ended::Exited(0)),
            OutcomeClass::Ran(Ended::Exited(1)),
            OutcomeClass::Ran(Ended::Exited(-1)),
            OutcomeClass::Ran(Ended::Signaled),
            OutcomeClass::Ran(Ended::TimedOut),
            OutcomeClass::Ran(Ended::OutputLimit),
            OutcomeClass::Ran(Ended::ToolReturned),
            OutcomeClass::Ran(Ended::ToolFailed),
            OutcomeClass::ExecutorFailed,
            OutcomeClass::Finished,
        ];
        for class in classes {
            for regulator in [None, Some(Digest32([9; 32]))] {
                let step = sample(class, regulator);
                let bytes = step.encode();
                let back = TraceStep::decode(&bytes, 0).unwrap();
                assert_eq!(back, step);
                assert_eq!(back.encode(), bytes);
            }
        }
        let exited_0 = sample(OutcomeClass::Ran(Ended::Exited(0)), None).encode();
        let exited_1 = sample(OutcomeClass::Ran(Ended::Exited(1)), None).encode();
        assert_ne!(exited_0, exited_1);
        assert_ne!(
            OutcomeClass::Ran(Ended::Exited(0)).encode(),
            OutcomeClass::Ran(Ended::Exited(1)).encode()
        );
    }

    #[test]
    fn a_bad_tag_a_trailing_byte_and_a_short_input_are_refused_at_the_offset() {
        let bytes = sample(OutcomeClass::Ran(Ended::Exited(0)), None).encode();
        let at = STEP_MAGIC.len() + 2 + 32 + 8 + 32 + 32 + 32;
        let mut bad = bytes.clone();
        bad[at] = 0;
        let OmError::Refused(text) = TraceStep::decode(&bad, 0).unwrap_err() else {
            panic!("not a refusal");
        };
        assert!(
            text.contains(&format!("offset={at}")) && text.contains("tag=0x00"),
            "{text}"
        );

        let mut longer = bytes.clone();
        longer.push(0);
        let OmError::Refused(text) = TraceStep::decode(&longer, 0).unwrap_err() else {
            panic!("not a refusal");
        };
        assert!(text.contains(&format!("offset={}", bytes.len())), "{text}");

        let OmError::Refused(text) = TraceStep::decode(&bytes[..at], 7).unwrap_err() else {
            panic!("not a refusal");
        };
        assert!(text.contains("offset="), "{text}");
        assert!(TraceStep::decode(&[], 0).is_err());
    }

    #[test]
    fn a_version_1_step_and_a_zero_plan_are_refused_by_name() {
        let mut v1 = Vec::new();
        v1.extend_from_slice(STEP_MAGIC);
        v1.extend_from_slice(&1u16.to_le_bytes());
        v1.extend_from_slice(&Digest32::ZERO.0);
        v1.extend_from_slice(&0u64.to_le_bytes());
        v1.extend_from_slice(&[1; 32]);
        v1.extend_from_slice(&[2; 32]);
        v1.push(0x05); // finished
        v1.push(0x01); // output none
        v1.extend_from_slice(&[3; 32]);
        v1.push(0x01); // regulator none
        let OmError::Refused(text) = TraceStep::decode(&v1, 0).unwrap_err() else {
            panic!("version 1 step was not refused");
        };
        assert!(
            text.contains("version=1") && text.contains("supported=2"),
            "{text}"
        );

        let zero_plan = TraceStep {
            plan: Digest32::ZERO,
            ..sample(OutcomeClass::Finished, None)
        }
        .encode();
        let OmError::Refused(text) = TraceStep::decode(&zero_plan, 0).unwrap_err() else {
            panic!("zero plan was not refused");
        };
        assert!(text.contains("no plan"), "{text}");
    }
}
