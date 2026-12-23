//! The draft admission rule through the regulator (packet B1-LANE part b):
//! each binding mismatch planted in a proposal is refused by its name, the
//! verdict is receipted, the receipt survives the log's bytes, and a replay
//! reaches the same verdicts.
//!
//! Provenance: written in this repository (2026-12-18, packet B1-LANE). No
//! source file is carried.

mod common;

use common::*;
use om_regulator::ir::proposal::{
    Proposal, ProposalBinding, ProposalFields, ProposalKind, ProposalRefusal, ProposalVerdict,
};
use om_regulator::ir::regulator::{EventBody, Mode, ReceiptBody, SeqId, ThrottleRule};
use om_regulator::proposal::{lane_key, proposal_digest};
use om_regulator::{policy_digest, replay, Regulator, RegulatorLog};

fn reg() -> Regulator {
    Regulator::new(policy(Mode::Shadow, ThrottleRule::StrainedBand))
}

fn fields(reg: &Regulator) -> ProposalFields {
    ProposalFields {
        kind: ProposalKind::Lookup,
        model: dig(1),
        prefix: dig(2),
        prefix_len: 12,
        policy: policy_digest(reg.policy()),
        made_at_step: 4,
        expires_after_steps: 0,
    }
}

fn at() -> ProposalBinding {
    ProposalBinding {
        model: dig(1),
        prefix: dig(2),
        prefix_len: 12,
        step: 4,
    }
}

fn header(f: ProposalFields) -> om_regulator::ir::proposal::ProposalHeader {
    let p = Proposal::new(f, vec![3, 1, 4]).unwrap();
    p.header(proposal_digest(&p))
}

#[test]
fn each_planted_mismatch_is_refused_by_name_and_receipted() {
    let mut reg = reg();
    let lane = lane_key("lookup");
    let mut log = RegulatorLog::new(*reg.policy());
    log.append(reg.admit(SeqId(7), &[lane]).unwrap()).unwrap();
    let good = fields(&reg);
    let cases: [(&str, ProposalFields, ProposalVerdict); 5] = [
        ("none", good, ProposalVerdict::Admitted),
        (
            "model",
            ProposalFields {
                model: dig(99),
                ..good
            },
            ProposalVerdict::Refused(ProposalRefusal::Model),
        ),
        (
            "prefix",
            ProposalFields {
                prefix: dig(99),
                ..good
            },
            ProposalVerdict::Refused(ProposalRefusal::Prefix),
        ),
        (
            "policy",
            ProposalFields {
                policy: dig(99),
                ..good
            },
            ProposalVerdict::Refused(ProposalRefusal::Policy),
        ),
        (
            "expired",
            ProposalFields {
                made_at_step: 2,
                expires_after_steps: 1,
                ..good
            },
            ProposalVerdict::Refused(ProposalRefusal::Expired),
        ),
    ];
    for (fault, f, want) in cases {
        let h = header(f);
        let out = reg.propose(SeqId(7), lane, h, at()).unwrap();
        assert_eq!(out.verdict, want, "fault={fault}");
        if let ProposalVerdict::Refused(r) = out.verdict {
            assert_eq!(r.name(), fault);
        }
        let EventBody::Propose(b) = out.receipt.body().event else {
            panic!("fault={fault}: not a propose receipt");
        };
        assert_eq!(
            (b.seq, b.key, b.header, b.at, b.verdict),
            (SeqId(7), lane, h, at(), want)
        );
        let bytes = out.receipt.body().encode();
        assert_eq!(ReceiptBody::decode(&bytes, 0).unwrap(), *out.receipt.body());
        log.append(out.receipt).unwrap();
    }
    let back = RegulatorLog::decode_verified(&log.encode(), reg.head()).unwrap();
    assert_eq!(replay(&back).unwrap(), reg);
}

#[test]
fn a_proposal_for_a_key_not_admitted_is_an_error_that_names_it() {
    let mut reg = reg();
    let f = fields(&reg);
    let err = reg
        .propose(SeqId(3), lane_key("lookup"), header(f), at())
        .expect_err("not admitted");
    let text = err.to_string();
    assert!(text.starts_with("regulator.propose:"), "{text}");
    assert!(text.contains("seq=3"), "{text}");
    assert_eq!(reg.next_seq(), 0, "a refused call mints no receipt");
}

#[test]
fn a_replay_with_a_changed_verdict_is_refused() {
    let mut reg = reg();
    let lane = lane_key("lookup");
    let mut log = RegulatorLog::new(*reg.policy());
    log.append(reg.admit(SeqId(1), &[lane]).unwrap()).unwrap();
    let out = reg
        .propose(SeqId(1), lane, header(fields(&reg)), at())
        .unwrap();
    assert_eq!(out.verdict, ProposalVerdict::Admitted);
    // Plant a receipt that claims a refusal for an admissible proposal: the
    // body decodes, but a replay mints the admitted verdict and differs.
    let mut body = *out.receipt.body();
    let EventBody::Propose(ref mut b) = body.event else {
        unreachable!()
    };
    b.verdict = ProposalVerdict::Refused(ProposalRefusal::Prefix);
    let bytes = body.encode();
    assert_eq!(ReceiptBody::decode(&bytes, 0).unwrap(), body);
    let mut forged = Regulator::new(*reg.policy());
    forged.admit(SeqId(1), &[lane]).unwrap();
    let replayed = forged.apply(&body.event).unwrap();
    assert_ne!(om_regulator::body_digest(&body), replayed.digest());
}

#[test]
fn decode_refuses_an_unknown_verdict_and_kind_with_offsets() {
    let mut reg = reg();
    let lane = lane_key("lookup");
    reg.admit(SeqId(1), &[lane]).unwrap();
    let out = reg
        .propose(SeqId(1), lane, header(fields(&reg)), at())
        .unwrap();
    let bytes = out.receipt.body().encode();
    let mut bad = bytes.clone();
    *bad.last_mut().unwrap() = 0x06;
    let e = ReceiptBody::decode(&bad, 0).unwrap_err().to_string();
    assert!(e.contains("proposal verdict"), "{e}");
    assert!(e.contains(&format!("offset={}", bytes.len() - 1)), "{e}");
    // The proposal kind follows magic, version, five tags, two digests, the
    // receipt seq, the sequence and the key.
    let kind_at = 20 + 2 + 5 + 64 + 8 + 8 + 32;
    let mut bad = bytes.clone();
    bad[kind_at] = 0x04;
    let e = ReceiptBody::decode(&bad, 0).unwrap_err().to_string();
    assert!(e.contains("proposal kind"), "{e}");
    let mut short = bytes.clone();
    short.pop();
    assert!(ReceiptBody::decode(&short, 0).is_err());
}
