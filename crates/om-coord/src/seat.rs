//! The human seat: a person's act on a coordinated run, as the coordinator
//! takes it in from its seat queue (packet EDGE-4, ONE_MIND.md §3.4.2.1).
//!
//! Provenance: written in this repository 2026-12-24, packet EDGE-4. No
//! source file is carried.
//!
//! A seat act is what a person asks the coordinator to send to one agent:
//! a nudge, an order that follows a nudge, the answer to a proposal, or a
//! cancel. The person never writes an agent's queue. The edge (`om-ares`)
//! writes the act to the coordinator's seat queue; the coordinator stores
//! it, mints a `Seat` entry naming it, and sends the message it causes like
//! any of its own (a `Sent` entry, then the place in the agent's down
//! queue). So every act is in the coordinator's chain before anything goes
//! down, and replay rebuilds the message from the stored act.
//!
//! What a worker sees is the message and nothing else: a seat nudge carries
//! the signal `seat`, the person's words and no monitor evidence; who the
//! person is (`principal`, the digest the edge's gate keeps for the
//! credential) stays in the act, in the coordinator's store.
//!
//! ```text
//! act     = "om-coord-seat" (13 bytes) version:u16 (=1)
//!           principal:32 (not zero)  seq:u32 (>= 1)
//!           agent:(len:u32 (1 ..= 64) bytes of [A-Za-z0-9_-])
//!           kind
//! kind    = 0x01 nudge  text
//!         | 0x02 order  nudge:32 (not zero)
//!         | 0x03 answer proposal:32 (not zero) verdict
//!         | 0x04 cancel
//! verdict = 0x01 approve | 0x02 amend text | 0x03 stop text
//! text    = len:u32 bytes (UTF-8, 1 ..= the bus's limit for the field)
//! ```
//!
//! Integers are little-endian. A decoder refuses an unknown magic, version
//! or tag, a zero digest, a field out of range, input that ends inside a
//! field and bytes after the last, each at its offset.

use om_harness::ir::harness_loop::bus::{
    BusBody, Signal, Verdict, MAX_BUS_TEXT_BYTES, MAX_NUDGE_TEXT_BYTES,
};
use om_ir::digest::Digest32;
use om_ir::OmError;

pub const SEAT_ACT_MAGIC: &[u8; 13] = b"om-coord-seat";
pub const SEAT_ACT_VERSION: u16 = 1;

/// What a seat act asks the coordinator to send.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SeatKind {
    /// A nudge in the person's words (UTF-8, 1 to
    /// [`MAX_NUDGE_TEXT_BYTES`] bytes). Never stops the agent.
    Nudge { text: Vec<u8> },
    /// Stop and redesign now, after the nudge of that digest (a nudge this
    /// coordinator sent to the same agent).
    Order { nudge: Digest32 },
    /// The answer to the agent's proposal of that digest; only when the
    /// policy's answerer is the seat.
    Answer {
        proposal: Digest32,
        verdict: Verdict,
    },
    /// A cooperative cancel.
    Cancel,
}

/// One act of the seat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeatAct {
    /// The credential digest of the person who acted, as the edge's gate
    /// admitted it.
    pub principal: Digest32,
    /// The act's place in the seat queue, from 1.
    pub seq: u32,
    /// 1 to 64 bytes of `[A-Za-z0-9_-]`.
    pub agent: Vec<u8>,
    pub kind: SeatKind,
}

fn refused(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.coord.seat: {what} ({detail})"))
}

fn valid_agent(a: &[u8]) -> bool {
    (1..=64).contains(&a.len())
        && a.iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
}

fn check_text(field: &str, t: &[u8], max: usize) -> Result<(), OmError> {
    if t.is_empty() || t.len() > max {
        return Err(refused(
            "a text is empty or longer than its field allows",
            format!("field={field}, bytes={}, max={max}", t.len()),
        ));
    }
    if std::str::from_utf8(t).is_err() {
        return Err(refused("a text is not UTF-8", format!("field={field}")));
    }
    Ok(())
}

fn nonzero(field: &str, d: &Digest32) -> Result<(), OmError> {
    if d.0 == [0u8; 32] {
        return Err(refused(
            "a digest field is the zero digest",
            format!("field={field}"),
        ));
    }
    Ok(())
}

impl SeatAct {
    /// Every rule of the encoding, before a byte is written.
    pub fn check(&self) -> Result<(), OmError> {
        nonzero("principal", &self.principal)?;
        if self.seq == 0 {
            return Err(refused("a seat act's sequence number is 0", "seq=0"));
        }
        if !valid_agent(&self.agent) {
            return Err(refused(
                "a seat act's agent name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                format!("bytes={}", self.agent.len()),
            ));
        }
        match &self.kind {
            SeatKind::Nudge { text } => check_text("nudge", text, MAX_NUDGE_TEXT_BYTES),
            SeatKind::Order { nudge } => nonzero("nudge", nudge),
            SeatKind::Answer { proposal, verdict } => {
                nonzero("proposal", proposal)?;
                match verdict {
                    Verdict::Approve => Ok(()),
                    Verdict::Amend(t) => check_text("amend", t, MAX_BUS_TEXT_BYTES),
                    Verdict::Stop(t) => check_text("stop", t, MAX_BUS_TEXT_BYTES),
                }
            }
            SeatKind::Cancel => Ok(()),
        }
    }

    /// The canonical bytes. Refuses an act that breaks a rule, naming it.
    pub fn encode(&self) -> Result<Vec<u8>, OmError> {
        self.check()?;
        let mut out = Vec::new();
        out.extend_from_slice(SEAT_ACT_MAGIC);
        out.extend_from_slice(&SEAT_ACT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.principal.0);
        out.extend_from_slice(&self.seq.to_le_bytes());
        put_bytes(&mut out, &self.agent);
        match &self.kind {
            SeatKind::Nudge { text } => {
                out.push(0x01);
                put_bytes(&mut out, text);
            }
            SeatKind::Order { nudge } => {
                out.push(0x02);
                out.extend_from_slice(&nudge.0);
            }
            SeatKind::Answer { proposal, verdict } => {
                out.push(0x03);
                out.extend_from_slice(&proposal.0);
                match verdict {
                    Verdict::Approve => out.push(0x01),
                    Verdict::Amend(t) => {
                        out.push(0x02);
                        put_bytes(&mut out, t);
                    }
                    Verdict::Stop(t) => {
                        out.push(0x03);
                        put_bytes(&mut out, t);
                    }
                }
            }
            SeatKind::Cancel => out.push(0x04),
        }
        Ok(out)
    }

    /// Reads an act back; refuses anything [`SeatAct::encode`] would not
    /// have written, naming the byte offset.
    pub fn decode(bytes: &[u8]) -> Result<SeatAct, OmError> {
        let mut r = Reader { b: bytes, at: 0 };
        let magic = r.take(SEAT_ACT_MAGIC.len(), "magic")?;
        if magic != SEAT_ACT_MAGIC {
            return Err(r.refuse_at(0, "not a seat act (magic)", ""));
        }
        let at = r.at;
        let version = u16::from_le_bytes(r.array::<2>("version")?);
        if version != SEAT_ACT_VERSION {
            return Err(r.refuse_at(
                at,
                "a seat act of an unknown version",
                format!("version={version}, known={SEAT_ACT_VERSION}"),
            ));
        }
        let principal = r.digest("principal")?;
        let at = r.at;
        let seq = r.u32("seq")?;
        if seq == 0 {
            return Err(r.refuse_at(at, "a seat act's sequence number is 0", "seq=0"));
        }
        let at = r.at;
        let agent = r.bytes("agent", 64)?;
        if !valid_agent(&agent) {
            return Err(r.refuse_at(
                at,
                "a seat act's agent name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                "",
            ));
        }
        let at = r.at;
        let kind = match r.u8("kind")? {
            0x01 => SeatKind::Nudge {
                text: r.text("nudge", MAX_NUDGE_TEXT_BYTES)?,
            },
            0x02 => SeatKind::Order {
                nudge: r.digest("nudge")?,
            },
            0x03 => {
                let proposal = r.digest("proposal")?;
                let vat = r.at;
                let verdict = match r.u8("verdict")? {
                    0x01 => Verdict::Approve,
                    0x02 => Verdict::Amend(r.text("amend", MAX_BUS_TEXT_BYTES)?),
                    0x03 => Verdict::Stop(r.text("stop", MAX_BUS_TEXT_BYTES)?),
                    t => return Err(r.refuse_at(vat, "unknown verdict tag", format!("{t:#04x}"))),
                };
                SeatKind::Answer { proposal, verdict }
            }
            0x04 => SeatKind::Cancel,
            t => return Err(r.refuse_at(at, "unknown seat act kind tag", format!("{t:#04x}"))),
        };
        if r.at != bytes.len() {
            return Err(r.refuse_at(
                r.at,
                "bytes after the seat act",
                format!("extra={}", bytes.len() - r.at),
            ));
        }
        Ok(SeatAct {
            principal,
            seq,
            agent,
            kind,
        })
    }

    /// The bus body the act causes, given the policy allows it. An order or
    /// a nudge carries the signal `seat` and no evidence.
    pub fn body(&self) -> BusBody {
        match &self.kind {
            SeatKind::Nudge { text } => BusBody::Nudge {
                signal: Signal::Seat,
                evidence: Vec::new(),
                text: text.clone(),
            },
            SeatKind::Order { nudge } => BusBody::Order {
                signal: Signal::Seat,
                nudge: *nudge,
                evidence: Vec::new(),
            },
            SeatKind::Answer { proposal, verdict } => BusBody::Answer {
                proposal: *proposal,
                verdict: verdict.clone(),
            },
            SeatKind::Cancel => BusBody::Cancel,
        }
    }
}

fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn refuse_at(&self, at: usize, what: &str, detail: impl std::fmt::Display) -> OmError {
        refused(what, format!("offset={at}, {detail}"))
    }

    fn take(&mut self, n: usize, field: &str) -> Result<&[u8], OmError> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.b.len());
        let Some(end) = end else {
            return Err(self.refuse_at(
                self.at,
                "the seat act ends inside a field",
                format!("field={field}"),
            ));
        };
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn array<const N: usize>(&mut self, field: &str) -> Result<[u8; N], OmError> {
        let s = self.take(N, field)?;
        let mut a = [0u8; N];
        a.copy_from_slice(s);
        Ok(a)
    }

    fn u8(&mut self, field: &str) -> Result<u8, OmError> {
        Ok(self.array::<1>(field)?[0])
    }

    fn u32(&mut self, field: &str) -> Result<u32, OmError> {
        Ok(u32::from_le_bytes(self.array::<4>(field)?))
    }

    fn digest(&mut self, field: &str) -> Result<Digest32, OmError> {
        let at = self.at;
        let d = Digest32(self.array::<32>(field)?);
        if d.0 == [0u8; 32] {
            return Err(self.refuse_at(
                at,
                "a digest field is the zero digest",
                format!("field={field}"),
            ));
        }
        Ok(d)
    }

    fn bytes(&mut self, field: &str, max: usize) -> Result<Vec<u8>, OmError> {
        let at = self.at;
        let n = self.u32(field)? as usize;
        if n == 0 || n > max {
            return Err(self.refuse_at(
                at,
                "a length is 0 or past its field's limit",
                format!("field={field}, len={n}, max={max}"),
            ));
        }
        Ok(self.take(n, field)?.to_vec())
    }

    fn text(&mut self, field: &str, max: usize) -> Result<Vec<u8>, OmError> {
        let at = self.at;
        let t = self.bytes(field, max)?;
        if std::str::from_utf8(&t).is_err() {
            return Err(self.refuse_at(at, "a text is not UTF-8", format!("field={field}")));
        }
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    fn acts() -> Vec<SeatAct> {
        let kinds = vec![
            SeatKind::Nudge {
                text: b"check the empty input first".to_vec(),
            },
            SeatKind::Order { nudge: d(3) },
            SeatKind::Answer {
                proposal: d(4),
                verdict: Verdict::Approve,
            },
            SeatKind::Answer {
                proposal: d(4),
                verdict: Verdict::Amend(b"keep the parser as it is".to_vec()),
            },
            SeatKind::Answer {
                proposal: d(4),
                verdict: Verdict::Stop(b"out of scope".to_vec()),
            },
            SeatKind::Cancel,
        ];
        kinds
            .into_iter()
            .enumerate()
            .map(|(i, kind)| SeatAct {
                principal: d(1),
                seq: i as u32 + 1,
                agent: b"worker-a".to_vec(),
                kind,
            })
            .collect()
    }

    #[test]
    fn every_seat_act_round_trips() {
        for a in acts() {
            let bytes = a.encode().unwrap();
            assert_eq!(SeatAct::decode(&bytes).unwrap(), a);
        }
    }

    #[test]
    fn every_truncation_and_an_extra_byte_are_refused() {
        for a in acts() {
            let bytes = a.encode().unwrap();
            for n in 0..bytes.len() {
                let e = SeatAct::decode(&bytes[..n]).unwrap_err().to_string();
                assert!(e.contains("harness.coord.seat"), "{e}");
            }
            let mut more = bytes.clone();
            more.push(0);
            let e = SeatAct::decode(&more).unwrap_err().to_string();
            assert!(e.contains("bytes after the seat act"), "{e}");
        }
    }

    #[test]
    fn bad_values_are_refused_by_name() {
        let good = acts().remove(0);
        let mut a = good.clone();
        a.principal = Digest32([0; 32]);
        assert!(a
            .encode()
            .unwrap_err()
            .to_string()
            .contains("field=principal"));
        let mut a = good.clone();
        a.seq = 0;
        assert!(a.encode().unwrap_err().to_string().contains("seq=0"));
        let mut a = good.clone();
        a.agent = b"two words".to_vec();
        assert!(a.encode().unwrap_err().to_string().contains("agent name"));
        let mut a = good.clone();
        a.kind = SeatKind::Nudge { text: Vec::new() };
        assert!(a.encode().unwrap_err().to_string().contains("field=nudge"));
        let mut a = good;
        a.kind = SeatKind::Nudge {
            text: vec![b'x'; MAX_NUDGE_TEXT_BYTES + 1],
        };
        assert!(a.encode().unwrap_err().to_string().contains("field=nudge"));
        // An unknown kind tag, at its offset.
        let mut bytes = acts()[5].encode().unwrap();
        *bytes.last_mut().unwrap() = 0x09;
        let e = SeatAct::decode(&bytes).unwrap_err().to_string();
        assert!(e.contains("unknown seat act kind tag"), "{e}");
    }

    #[test]
    fn a_seat_nudge_and_order_carry_no_evidence_and_the_seat_signal() {
        let a = acts();
        match a[0].body() {
            BusBody::Nudge {
                signal, evidence, ..
            } => {
                assert_eq!(signal, Signal::Seat);
                assert!(evidence.is_empty());
            }
            other => panic!("{other:?}"),
        }
        match a[1].body() {
            BusBody::Order {
                signal, evidence, ..
            } => {
                assert_eq!(signal, Signal::Seat);
                assert!(evidence.is_empty());
            }
            other => panic!("{other:?}"),
        }
    }
}
