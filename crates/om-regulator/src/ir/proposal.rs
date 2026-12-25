//! The typed draft proposal (packet AUTO-1 part a, ONE_MIND.md §8.4.14 and
//! §8.4.15 B1-LANE; review `evidence/intake/automaton/AUDIT.txt` P6, P7).
//!
//! Provenance: written in this repository (2026-12-18, packet B1-LANE). The
//! owner's automaton (`automaton.rs` of MetaHackathon @ `09afb603`, read in
//! place, not copied) had one proposal envelope bound to a policy version, a
//! prefix and a "map" identity, with a wall-clock expiry. Corrected here as
//! the review states: the model is the attached model's identity digest, the
//! prefix is the scheduler's chain hash of the tokens the draft continues
//! (`om_sched::pages::BlockManager::chain_hash`, the id the page cache and the
//! DAG use), the policy is the regulator's policy digest, and the expiry is
//! counted in steps of the sequence, not in milliseconds, so a replay of the
//! log gives the same verdicts (G-REG-1). The kinds are `Lookup`,
//! `Prefill` and `Recall` (lane R, the toroidal recall store, 2026-12-19) only: the `Mtp` kind is dropped by the owner (AUDIT.txt,
//! Amendment 1) and the `Drafter` kind was removed before it (no drafter with
//! weights of its own).
//!
//! Nothing here hashes: the digest of a proposal's canonical encoding is made
//! by [`crate::proposal::proposal_digest`].
//!
//! # The canonical encoding
//!
//! Integers are fixed width little-endian, a digest is 32 raw bytes, an enum
//! is one tag byte and tag 0 is never used.
//!
//! ```text
//! proposal = "om-proposal" (11 bytes)  version:u16 (=1)
//!            kind:u8 (0x01 lookup | 0x02 prefill | 0x03 recall)
//!            model:digest  prefix:digest  prefix_len:u32  policy:digest
//!            made_at_step:u64  expires_after_steps:u64
//!            count:u8 (1..=16)  token:u32*
//! ```
//!
//! A decoder refuses another kind of input at offset 0, an unknown version,
//! an unknown tag, a count outside `1..=16`, an expiry that overflows the
//! step counter, input that ends inside a field and bytes after the last
//! field, each with the offset of the field. `decode(encode(x)) == x` and
//! `encode(decode(b)) == b` for every accepted `b`.

use crate::ir::regulator::MAX_DRAFTS;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::fmt;

/// First bytes of a proposal encoding.
pub const PROPOSAL_MAGIC: &[u8] = b"om-proposal";
/// The proposal encoding version this build writes and reads.
pub const PROPOSAL_VERSION: u16 = 1;

fn refuse(site: &str, what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

/// Where a proposal's tokens come from. Each kind names a weightless lane;
/// none reads model weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProposalKind {
    /// A continuation read from what the session already holds (lane S, the
    /// session suffix automaton, is the first).
    Lookup,
    /// Reuse of a stored prefix state (the om-dag shared start). No lane of
    /// this kind is built yet; the kind is typed so the envelope is one.
    Prefill,
    /// A continuation read from a store of earlier sessions (lane R, the
    /// toroidal recall store, `om_torus::recall_store`).
    Recall,
}

impl ProposalKind {
    pub const fn tag(self) -> u8 {
        match self {
            ProposalKind::Lookup => 0x01,
            ProposalKind::Prefill => 0x02,
            ProposalKind::Recall => 0x03,
        }
    }

    pub const fn from_tag(tag: u8) -> Option<ProposalKind> {
        match tag {
            0x01 => Some(ProposalKind::Lookup),
            0x02 => Some(ProposalKind::Prefill),
            0x03 => Some(ProposalKind::Recall),
            _ => None,
        }
    }
}

/// One proposal: draft tokens and the state they were made for. Private
/// fields: a proposal that breaks a rule cannot be built or decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proposal {
    kind: ProposalKind,
    model: Digest32,
    prefix: Digest32,
    prefix_len: u32,
    policy: Digest32,
    made_at_step: u64,
    expires_after_steps: u64,
    tokens: Vec<u32>,
}

/// The fields of a proposal a binding is checked on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProposalFields {
    pub kind: ProposalKind,
    /// The attached model's identity digest when the proposal was made.
    pub model: Digest32,
    /// The chain hash of the tokens the draft continues.
    pub prefix: Digest32,
    /// How many tokens that prefix holds.
    pub prefix_len: u32,
    /// The regulator's policy digest when the proposal was made.
    pub policy: Digest32,
    /// The sequence's step count when the proposal was made.
    pub made_at_step: u64,
    /// The proposal may be used at steps `made_at_step ..= made_at_step +
    /// expires_after_steps`.
    pub expires_after_steps: u64,
}

impl Proposal {
    /// Refuses no tokens, more than [`MAX_DRAFTS`] and a window that
    /// overflows the step counter.
    pub fn new(fields: ProposalFields, tokens: Vec<u32>) -> Result<Proposal, OmError> {
        check_len(tokens.len())?;
        check_window(fields.made_at_step, fields.expires_after_steps)?;
        Ok(Proposal {
            kind: fields.kind,
            model: fields.model,
            prefix: fields.prefix,
            prefix_len: fields.prefix_len,
            policy: fields.policy,
            made_at_step: fields.made_at_step,
            expires_after_steps: fields.expires_after_steps,
            tokens,
        })
    }

    pub fn fields(&self) -> ProposalFields {
        ProposalFields {
            kind: self.kind,
            model: self.model,
            prefix: self.prefix,
            prefix_len: self.prefix_len,
            policy: self.policy,
            made_at_step: self.made_at_step,
            expires_after_steps: self.expires_after_steps,
        }
    }

    pub fn kind(&self) -> ProposalKind {
        self.kind
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The header a receipt carries for this proposal, with `digest` the
    /// digest of [`Proposal::encode`]
    /// ([`crate::proposal::proposal_digest`]).
    pub fn header(&self, digest: Digest32) -> ProposalHeader {
        ProposalHeader {
            fields: self.fields(),
            len: self.tokens.len() as u8,
            digest,
        }
    }

    /// The canonical encoding (module documentation).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(PROPOSAL_MAGIC.len() + 2 + 1 + 96 + 4 + 16 + 1 + 4 * 16);
        out.extend_from_slice(PROPOSAL_MAGIC);
        out.extend_from_slice(&PROPOSAL_VERSION.to_le_bytes());
        out.push(self.kind.tag());
        out.extend_from_slice(&self.model.0);
        out.extend_from_slice(&self.prefix.0);
        out.extend_from_slice(&self.prefix_len.to_le_bytes());
        out.extend_from_slice(&self.policy.0);
        out.extend_from_slice(&self.made_at_step.to_le_bytes());
        out.extend_from_slice(&self.expires_after_steps.to_le_bytes());
        out.push(self.tokens.len() as u8);
        for t in &self.tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out
    }

    /// Decodes [`Proposal::encode`]'s bytes; see the module documentation for
    /// what is refused.
    pub fn decode(bytes: &[u8]) -> Result<Proposal, OmError> {
        let mut r = Reader { bytes, pos: 0 };
        if r.take(PROPOSAL_MAGIC.len(), "magic")? != PROPOSAL_MAGIC {
            return Err(r.refuse_at(0, "the input is not a proposal encoding", "field=magic"));
        }
        let at = r.pos;
        let version = r.u16("version")?;
        if version != PROPOSAL_VERSION {
            return Err(r.refuse_at(
                at,
                "unknown proposal encoding version",
                format!("version={version}, supported={PROPOSAL_VERSION}"),
            ));
        }
        let at = r.pos;
        let tag = r.u8("kind")?;
        let kind = ProposalKind::from_tag(tag).ok_or_else(|| {
            r.refuse_at(at, "unknown proposal kind tag", format!("tag={tag:#04x}"))
        })?;
        let model = r.digest("model")?;
        let prefix = r.digest("prefix")?;
        let prefix_len = r.u32("prefix_len")?;
        let policy = r.digest("policy")?;
        let made_at = r.pos;
        let made_at_step = r.u64("made_at_step")?;
        let expires_after_steps = r.u64("expires_after_steps")?;
        check_window(made_at_step, expires_after_steps)
            .map_err(|e| r.refuse_at(made_at, "a value breaks a rule", format!("cause=\"{e}\"")))?;
        let at = r.pos;
        let count = r.u8("token count")?;
        check_len(usize::from(count))
            .map_err(|e| r.refuse_at(at, "a value breaks a rule", format!("cause=\"{e}\"")))?;
        let mut tokens = Vec::with_capacity(usize::from(count));
        for _ in 0..count {
            tokens.push(r.u32("token")?);
        }
        if r.pos != bytes.len() {
            return Err(r.refuse_at(
                r.pos,
                "bytes after the last field",
                format!("extra={}", bytes.len() - r.pos),
            ));
        }
        Ok(Proposal {
            kind,
            model,
            prefix,
            prefix_len,
            policy,
            made_at_step,
            expires_after_steps,
            tokens,
        })
    }
}

fn check_len(len: usize) -> Result<(), OmError> {
    if len == 0 || len > usize::from(MAX_DRAFTS) {
        return Err(refuse(
            "proposal.new",
            "a proposal carries 1 to MAX_DRAFTS tokens",
            format!("tokens={len}, max={MAX_DRAFTS}"),
        ));
    }
    Ok(())
}

fn check_window(made_at_step: u64, expires_after_steps: u64) -> Result<(), OmError> {
    if made_at_step.checked_add(expires_after_steps).is_none() {
        return Err(refuse(
            "proposal.new",
            "the proposal's last valid step does not fit 64 bits",
            format!("made_at_step={made_at_step}, expires_after_steps={expires_after_steps}"),
        ));
    }
    Ok(())
}

/// What a receipt carries of a proposal: its fields, its token count and the
/// digest of its canonical encoding. The tokens themselves are not in the
/// receipt; the digest binds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProposalHeader {
    fields: ProposalFields,
    len: u8,
    digest: Digest32,
}

impl ProposalHeader {
    /// For a decoder: refuses a count outside `1..=16` and a window that
    /// overflows, as [`Proposal::new`] does.
    pub fn new(
        fields: ProposalFields,
        len: u8,
        digest: Digest32,
    ) -> Result<ProposalHeader, OmError> {
        check_len(usize::from(len))?;
        check_window(fields.made_at_step, fields.expires_after_steps)?;
        Ok(ProposalHeader {
            fields,
            len,
            digest,
        })
    }

    pub fn fields(&self) -> ProposalFields {
        self.fields
    }

    pub fn len(&self) -> u8 {
        self.len
    }

    /// Never true: a header holds 1 to 16 tokens.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn digest(&self) -> Digest32 {
        self.digest
    }
}

/// The state a proposal is used in: the attached model, the prefix the
/// sequence holds now and its step count now. The policy is the regulator's
/// own and is not stated by the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProposalBinding {
    pub model: Digest32,
    pub prefix: Digest32,
    pub prefix_len: u32,
    pub step: u64,
}

/// Why a proposal was refused before any verify pass was spent on it. These
/// four and nothing else (no confidence floor, no probe; AUDIT.txt P2, P3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProposalRefusal {
    /// Made for another model than the one attached.
    Model,
    /// Made for another prefix (chain hash or length) than the sequence holds.
    Prefix,
    /// Made under another regulator policy.
    Policy,
    /// Used outside `made_at_step ..= made_at_step + expires_after_steps`.
    Expired,
}

impl ProposalRefusal {
    pub const fn name(self) -> &'static str {
        match self {
            ProposalRefusal::Model => "model",
            ProposalRefusal::Prefix => "prefix",
            ProposalRefusal::Policy => "policy",
            ProposalRefusal::Expired => "expired",
        }
    }
}

/// The admission rule's answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProposalVerdict {
    Admitted,
    Refused(ProposalRefusal),
}

impl ProposalVerdict {
    /// The byte a receipt stores.
    pub const fn tag(self) -> u8 {
        match self {
            ProposalVerdict::Admitted => 0x01,
            ProposalVerdict::Refused(ProposalRefusal::Model) => 0x02,
            ProposalVerdict::Refused(ProposalRefusal::Prefix) => 0x03,
            ProposalVerdict::Refused(ProposalRefusal::Policy) => 0x04,
            ProposalVerdict::Refused(ProposalRefusal::Expired) => 0x05,
        }
    }

    pub const fn from_tag(tag: u8) -> Option<ProposalVerdict> {
        match tag {
            0x01 => Some(ProposalVerdict::Admitted),
            0x02 => Some(ProposalVerdict::Refused(ProposalRefusal::Model)),
            0x03 => Some(ProposalVerdict::Refused(ProposalRefusal::Prefix)),
            0x04 => Some(ProposalVerdict::Refused(ProposalRefusal::Policy)),
            0x05 => Some(ProposalVerdict::Refused(ProposalRefusal::Expired)),
            _ => None,
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn refuse_at(&self, offset: usize, what: &str, detail: impl fmt::Display) -> OmError {
        refuse(
            "proposal.decode",
            what,
            format!("offset={offset}, {detail}"),
        )
    }

    fn take(&mut self, n: usize, field: &str) -> Result<&'a [u8], OmError> {
        let available = self.bytes.len() - self.pos;
        match self
            .pos
            .checked_add(n)
            .and_then(|end| self.bytes.get(self.pos..end))
        {
            Some(slice) => {
                self.pos += n;
                Ok(slice)
            }
            None => Err(self.refuse_at(
                self.pos,
                "input ends inside a field",
                format!("field={field}, needed={n}, available={available}"),
            )),
        }
    }

    fn u8(&mut self, field: &str) -> Result<u8, OmError> {
        Ok(self.take(1, field)?[0])
    }
    fn u16(&mut self, field: &str) -> Result<u16, OmError> {
        let b = self.take(2, field)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self, field: &str) -> Result<u32, OmError> {
        let b = self.take(4, field)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self, field: &str) -> Result<u64, OmError> {
        let b = self.take(8, field)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }
    fn digest(&mut self, field: &str) -> Result<Digest32, OmError> {
        let b = self.take(32, field)?;
        let mut a = [0u8; 32];
        a.copy_from_slice(b);
        Ok(Digest32(a))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields() -> ProposalFields {
        ProposalFields {
            kind: ProposalKind::Lookup,
            model: Digest32([1; 32]),
            prefix: Digest32([2; 32]),
            prefix_len: 37,
            policy: Digest32([3; 32]),
            made_at_step: 9,
            expires_after_steps: 0,
        }
    }

    #[test]
    fn round_trip_every_kind() {
        for kind in [
            ProposalKind::Lookup,
            ProposalKind::Prefill,
            ProposalKind::Recall,
        ] {
            let p = Proposal::new(ProposalFields { kind, ..fields() }, vec![5, 6, 7]).unwrap();
            let b = p.encode();
            assert_eq!(Proposal::decode(&b).unwrap(), p);
            assert_eq!(Proposal::decode(&b).unwrap().encode(), b);
        }
    }

    #[test]
    fn layout_is_the_documented_one() {
        let p = Proposal::new(fields(), vec![0x0102_0304]).unwrap();
        let b = p.encode();
        assert_eq!(&b[..11], b"om-proposal");
        assert_eq!(&b[11..13], &1u16.to_le_bytes());
        assert_eq!(b[13], 0x01);
        assert_eq!(&b[14..46], &[1; 32]);
        assert_eq!(&b[46..78], &[2; 32]);
        assert_eq!(&b[78..82], &37u32.to_le_bytes());
        assert_eq!(&b[82..114], &[3; 32]);
        assert_eq!(&b[114..122], &9u64.to_le_bytes());
        assert_eq!(&b[122..130], &0u64.to_le_bytes());
        assert_eq!(b[130], 1);
        assert_eq!(&b[131..135], &0x0102_0304u32.to_le_bytes());
        assert_eq!(b.len(), 135);
    }

    #[test]
    fn construction_refuses_by_name() {
        let e = Proposal::new(fields(), vec![]).unwrap_err().to_string();
        assert!(e.contains("proposal.new") && e.contains("tokens=0"), "{e}");
        let e = Proposal::new(fields(), vec![1; 17])
            .unwrap_err()
            .to_string();
        assert!(e.contains("tokens=17") && e.contains("max=16"), "{e}");
        let f = ProposalFields {
            made_at_step: u64::MAX,
            expires_after_steps: 1,
            ..fields()
        };
        let e = Proposal::new(f, vec![1]).unwrap_err().to_string();
        assert!(e.contains("made_at_step=18446744073709551615"), "{e}");
        assert!(ProposalHeader::new(fields(), 0, Digest32::ZERO).is_err());
        assert!(ProposalHeader::new(fields(), 17, Digest32::ZERO).is_err());
    }

    #[test]
    fn decode_refuses_with_offsets() {
        let good = Proposal::new(fields(), vec![4, 5]).unwrap().encode();
        let mut b = good.clone();
        b[0] = b'x';
        assert!(Proposal::decode(&b)
            .unwrap_err()
            .to_string()
            .contains("offset=0"));
        let mut b = good.clone();
        b[11] = 2;
        let e = Proposal::decode(&b).unwrap_err().to_string();
        assert!(e.contains("offset=11") && e.contains("version=2"), "{e}");
        let mut b = good.clone();
        b[13] = 0x04;
        let e = Proposal::decode(&b).unwrap_err().to_string();
        assert!(e.contains("offset=13") && e.contains("kind"), "{e}");
        let mut b = good.clone();
        b[130] = 0;
        let e = Proposal::decode(&b).unwrap_err().to_string();
        assert!(e.contains("offset=130") && e.contains("tokens=0"), "{e}");
        let mut b = good.clone();
        b[130] = 17;
        assert!(Proposal::decode(&b)
            .unwrap_err()
            .to_string()
            .contains("offset=130"));
        let mut b = good.clone();
        b.push(0);
        let e = Proposal::decode(&b).unwrap_err().to_string();
        assert!(
            e.contains("bytes after the last field") && e.contains("extra=1"),
            "{e}"
        );
        let e = Proposal::decode(&good[..good.len() - 1])
            .unwrap_err()
            .to_string();
        assert!(e.contains("input ends inside a field"), "{e}");
        let mut b = good.clone();
        b[114..122].copy_from_slice(&u64::MAX.to_le_bytes());
        b[122..130].copy_from_slice(&1u64.to_le_bytes());
        let e = Proposal::decode(&b).unwrap_err().to_string();
        assert!(e.contains("offset=114"), "{e}");
    }

    #[test]
    fn verdict_tags_round_trip_and_zero_is_unused() {
        assert_eq!(ProposalVerdict::from_tag(0), None);
        assert_eq!(ProposalKind::from_tag(0), None);
        for v in [
            ProposalVerdict::Admitted,
            ProposalVerdict::Refused(ProposalRefusal::Model),
            ProposalVerdict::Refused(ProposalRefusal::Prefix),
            ProposalVerdict::Refused(ProposalRefusal::Policy),
            ProposalVerdict::Refused(ProposalRefusal::Expired),
        ] {
            assert_eq!(ProposalVerdict::from_tag(v.tag()), Some(v));
        }
    }
}
