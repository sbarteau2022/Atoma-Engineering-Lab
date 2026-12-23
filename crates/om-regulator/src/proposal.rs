//! The draft admission rule (packet B1-LANE part b, ONE_MIND.md §8.4.15;
//! review `evidence/intake/automaton/AUDIT.txt` P2, P3, P6, P7).
//!
//! Provenance: written in this repository (2026-12-18, packet B1-LANE).
//!
//! One rule and nothing else. A proposal is refused, by name, when it was
//! made for another model than the one attached, for another prefix than the
//! sequence holds, under another regulator policy than this regulator's, or
//! when it is used outside its window of steps. There is no confidence floor,
//! no probe and no second ledger: the verdict is recorded in the regulator's
//! own receipt chain ([`crate::Regulator::propose`]), and a replay of the log
//! reaches the same verdicts because every input to the rule is in the
//! receipt.
//!
//! The checks run in a fixed order (model, prefix, policy, expiry) and the
//! first that fails is the verdict, so a proposal wrong in two ways has one
//! recorded reason and the same one on every replay.

use crate::ir::proposal::{
    Proposal, ProposalBinding, ProposalHeader, ProposalRefusal, ProposalVerdict,
};
use crate::ir::regulator::ProposerKey;
use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};

/// Domain of a lane's proposer key, so a lane key cannot equal the pooled
/// key or another lane's.
const LANE_KEY_DOMAIN: &[u8] = b"om-lane-v1";

/// The SHA-256 of a proposal's canonical encoding. Binds the tokens, which
/// the receipt does not carry.
pub fn proposal_digest(p: &Proposal) -> Digest32 {
    Digest32(Sha256::digest(p.encode()).into())
}

/// The proposer key of a named draft lane: SHA-256("om-lane-v1" 0x00 name).
pub fn lane_key(name: &str) -> ProposerKey {
    let mut h = Sha256::new();
    h.update(LANE_KEY_DOMAIN);
    h.update([0u8]);
    h.update(name.as_bytes());
    ProposerKey(h.finalize().into())
}

/// The admission rule. `policy` is the digest of the policy of the regulator
/// that judges the proposal.
pub fn admission(
    header: &ProposalHeader,
    at: &ProposalBinding,
    policy: Digest32,
) -> ProposalVerdict {
    let f = header.fields();
    if f.model != at.model {
        return ProposalVerdict::Refused(ProposalRefusal::Model);
    }
    if f.prefix != at.prefix || f.prefix_len != at.prefix_len {
        return ProposalVerdict::Refused(ProposalRefusal::Prefix);
    }
    if f.policy != policy {
        return ProposalVerdict::Refused(ProposalRefusal::Policy);
    }
    // The window is `made_at_step ..= made_at_step + expires_after_steps`;
    // the constructor refused a window whose end overflows.
    let in_window = at.step >= f.made_at_step && at.step - f.made_at_step <= f.expires_after_steps;
    if !in_window {
        return ProposalVerdict::Refused(ProposalRefusal::Expired);
    }
    ProposalVerdict::Admitted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::proposal::{ProposalFields, ProposalKind};

    fn d(b: u8) -> Digest32 {
        Digest32([b; 32])
    }

    fn fields() -> ProposalFields {
        ProposalFields {
            kind: ProposalKind::Lookup,
            model: d(1),
            prefix: d(2),
            prefix_len: 9,
            policy: d(3),
            made_at_step: 5,
            expires_after_steps: 2,
        }
    }

    fn at(step: u64) -> ProposalBinding {
        ProposalBinding {
            model: d(1),
            prefix: d(2),
            prefix_len: 9,
            step,
        }
    }

    fn header(f: ProposalFields) -> ProposalHeader {
        let p = Proposal::new(f, vec![7, 8]).unwrap();
        p.header(proposal_digest(&p))
    }

    #[test]
    fn admits_inside_the_window_and_refuses_outside() {
        let h = header(fields());
        for step in 5..=7 {
            assert_eq!(
                admission(&h, &at(step), d(3)),
                ProposalVerdict::Admitted,
                "step={step}"
            );
        }
        for step in [0, 4, 8, u64::MAX] {
            assert_eq!(
                admission(&h, &at(step), d(3)),
                ProposalVerdict::Refused(ProposalRefusal::Expired),
                "step={step}"
            );
        }
    }

    #[test]
    fn each_binding_mismatch_is_refused_by_its_name() {
        let h = header(fields());
        let mut a = at(5);
        a.model = d(9);
        assert_eq!(
            admission(&h, &a, d(3)),
            ProposalVerdict::Refused(ProposalRefusal::Model)
        );
        let mut a = at(5);
        a.prefix = d(9);
        assert_eq!(
            admission(&h, &a, d(3)),
            ProposalVerdict::Refused(ProposalRefusal::Prefix)
        );
        let mut a = at(5);
        a.prefix_len = 10;
        assert_eq!(
            admission(&h, &a, d(3)),
            ProposalVerdict::Refused(ProposalRefusal::Prefix)
        );
        assert_eq!(
            admission(&h, &at(5), d(9)),
            ProposalVerdict::Refused(ProposalRefusal::Policy)
        );
    }

    #[test]
    fn the_first_failed_check_is_the_verdict() {
        let h = header(fields());
        let a = ProposalBinding {
            model: d(9),
            prefix: d(9),
            prefix_len: 0,
            step: 100,
        };
        assert_eq!(
            admission(&h, &a, d(9)),
            ProposalVerdict::Refused(ProposalRefusal::Model)
        );
        let a = ProposalBinding { model: d(1), ..a };
        assert_eq!(
            admission(&h, &a, d(9)),
            ProposalVerdict::Refused(ProposalRefusal::Prefix)
        );
        let a = ProposalBinding {
            prefix: d(2),
            prefix_len: 9,
            ..a
        };
        assert_eq!(
            admission(&h, &a, d(9)),
            ProposalVerdict::Refused(ProposalRefusal::Policy)
        );
        assert_eq!(
            admission(&h, &a, d(3)),
            ProposalVerdict::Refused(ProposalRefusal::Expired)
        );
    }

    #[test]
    fn digest_binds_the_tokens_and_lane_keys_are_distinct() {
        let a = Proposal::new(fields(), vec![7, 8]).unwrap();
        let b = Proposal::new(fields(), vec![7, 9]).unwrap();
        assert_ne!(proposal_digest(&a), proposal_digest(&b));
        assert_ne!(lane_key("lookup"), lane_key("prefill"));
        assert_ne!(lane_key("lookup"), crate::operator::pooled_key());
    }
}
