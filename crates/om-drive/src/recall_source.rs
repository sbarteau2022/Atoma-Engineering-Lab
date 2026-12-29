//! Packet CIRC-5 (ONE_MIND.md §8.4.52): what each recalled draft a run's
//! regulator admitted came from, read back from the run's own record.
//!
//! Provenance: written in this repository, 2026-12-24. No source file is
//! carried.
//!
//! Lane R keeps no receipt of a read. The run's record binds what the
//! attribution needs: the regulator's `Propose` receipt binds the
//! draft's context by its page chain hash and length and the draft's tokens
//! by the digest of the proposal; the input log holds each request's prompt
//! and salt; the lane's rules, in the run's policy, name the store by its
//! digest. A store read is a pure function of the store, the rule and the
//! context. So each admitted recall draft is read again here: the context is
//! the request's prompt and the tokens the caller says the sequence
//! generated, checked against the receipt's chain hash; the read must offer
//! the very tokens the receipt's digest binds; and the stream they came from
//! is named by the store (`Store::name_of`), which for a store built from the
//! mind's atoms is the atom's id. Any disagreement is refused by name: a
//! source is never guessed.

use crate::lane::{prefix_digest, RECALL_LANE};
use crate::policy::refuse;
use om_ir::OmError;
use om_regulator::ir::proposal::{Proposal, ProposalKind, ProposalVerdict};
use om_regulator::ir::regulator::EventBody;
use om_regulator::proposal::{lane_key, proposal_digest};
use om_regulator::RegulatorLog;
use om_sched::log::InputLog;
use om_sched::record::InputEvent;
use om_torus::recall_store::{Rule, Store, Verdict};
use std::collections::BTreeMap;

/// One admitted recall draft and the stream it was read from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecallSource {
    /// The `Propose` receipt's place in the regulator log.
    pub receipt: usize,
    pub seq: u64,
    /// How many tokens of the sequence the draft continued.
    pub prefix_len: u32,
    /// How many tokens were drafted.
    pub drafted: u8,
    /// The store position the read recalled from.
    pub from: u32,
    /// The stream's name: the atom id in a store built from atoms; `None`
    /// in an unnamed store.
    pub name: Option<[u8; 32]>,
}

/// Every admitted lane R proposal of the run, in receipt order, with what it
/// was read from. `outputs` holds, per request id, the tokens the request
/// generated (the reply), which the record's receipts then check. Refuses a
/// scope rule (its cursor is the live lane's state), a proposal of a request
/// the input log never submitted or `outputs` does not hold, a context the
/// receipt's chain hash does not match, a read that recalls nothing, and a
/// read whose tokens are not the ones the receipt binds.
pub fn recall_sources(
    reg: &RegulatorLog,
    inputs: &InputLog,
    store: &Store,
    rule: Rule,
    outputs: &BTreeMap<u64, Vec<u32>>,
) -> Result<Vec<RecallSource>, OmError> {
    const WHERE: &str = "drive.recall_source";
    if rule == Rule::Scope {
        return Err(refuse(
            WHERE,
            "a scope read's cursor is the live lane's state, so its drafts are not attributed from the record; not built",
            "rule=scope",
        ));
    }
    let mut page_tokens = None;
    let mut requests: BTreeMap<u64, (&[u32], &[u8])> = BTreeMap::new();
    for r in inputs.receipts() {
        match &r.body().event {
            InputEvent::Open { config, .. } => page_tokens = Some(config.page_tokens),
            InputEvent::Submit(q) | InputEvent::SubmitTyped { request: q, .. } => {
                requests.insert(q.id, (&q.prompt, &q.cache_salt));
            }
            _ => {}
        }
    }
    let page_tokens = page_tokens.ok_or_else(|| {
        refuse(
            WHERE,
            "the input log has no Open event",
            "the record's first input",
        )
    })?;
    let key = lane_key(RECALL_LANE);
    let mut out = Vec::new();
    for (n, r) in reg.receipts().iter().enumerate() {
        let EventBody::Propose(b) = &r.body().event else {
            continue;
        };
        let f = b.header.fields();
        if b.verdict != ProposalVerdict::Admitted || b.key != key || f.kind != ProposalKind::Recall
        {
            continue;
        }
        let at = |m: &str| format!("receipt={n}, seq={}, {m}", b.seq.0);
        let (prompt, salt) = requests.get(&b.seq.0).ok_or_else(|| {
            refuse(
                WHERE,
                "a proposal names a request the input log never submitted",
                at(""),
            )
        })?;
        let reply = outputs.get(&b.seq.0).ok_or_else(|| {
            refuse(
                WHERE,
                "no generated tokens were given for a request a draft was proposed to",
                at(""),
            )
        })?;
        let len = f.prefix_len as usize;
        let stream: Vec<u32> = prompt.iter().chain(reply.iter()).copied().collect();
        if len > stream.len() {
            return Err(refuse(
                WHERE,
                "the receipt's context is longer than the prompt and the reply given",
                at(&format!("prefix_len={len}, tokens={}", stream.len())),
            ));
        }
        let ctx = &stream[..len];
        if prefix_digest(ctx, page_tokens, salt) != f.prefix {
            return Err(refuse(
                WHERE,
                "the prompt and the reply given are not the context the receipt binds",
                at(&format!("prefix_len={len}")),
            ));
        }
        let Verdict::Recall { tokens, from } = store.read(ctx, rule, None) else {
            return Err(refuse(
                WHERE,
                "the store recalls nothing at a context a recall draft was admitted at: another store or rule than the run's",
                at(&format!("prefix_len={len}, rule={}", rule.name())),
            ));
        };
        let drafted = b.header.len();
        let take = usize::from(drafted);
        let same = tokens.len() >= take
            && Proposal::new(f, tokens[..take].to_vec())
                .map(|p| proposal_digest(&p) == b.header.digest())
                .unwrap_or(false);
        if !same {
            return Err(refuse(
                WHERE,
                "the store's read is not the draft the receipt binds: another store or rule than the run's",
                at(&format!("drafted={drafted}, offered={}", tokens.len())),
            ));
        }
        out.push(RecallSource {
            receipt: n,
            seq: b.seq.0,
            prefix_len: f.prefix_len,
            drafted,
            from,
            name: store.name_of(from),
        });
    }
    Ok(out)
}

/// A verified run's lane R evidence, keyed by stream within this exact store.
/// No replay observation is fed back into the running regulator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecallAudit {
    pub store: om_ir::digest::Digest32,
    pub streams: BTreeMap<u32, SourceEvidence>,
    /// In verification order. No token or payload bytes are retained.
    pub passes: Vec<RecallPass>,
}

/// One verified draft. The alternate count is censored at the first
/// rejected draft plus its correction, or the served length if smaller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecallPass {
    pub seq: u64,
    pub prefix_len: u32,
    pub stream: u32,
    pub drafted: u8,
    pub accepted: u8,
    /// Stream and known matching tokens after removing the served stream.
    pub without: Option<(u32, u8)>,
}

/// One accepted prefix contributes N successes and at most one rejection.
/// The four deletion counts partition completed engine verifications.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SourceEvidence {
    pub atom: Option<om_ir::digest::Digest32>,
    pub belief: om_regulator::belief::AcceptanceBelief,
    pub drafted: u64,
    pub accepted: u64,
    /// Removing this stream shortened the verified prefix.
    pub helped: u64,
    /// Another stream matched through the first rejection.
    pub hurt: u64,
    /// Equal accepted prefixes, including equal zeroes.
    pub tied: u64,
    /// After deletion the rule abstained. No alternative was tested.
    pub alone: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Challenge {
    pub stream: u32,
    pub atom: Option<om_ir::digest::Digest32>,
    pub seq: u64,
    pub prefix_len: u32,
    pub alternative: Option<(u32, Vec<u32>)>,
}

impl RecallAudit {
    /// Confidence order, breaking ties by more observed passes then stream id.
    pub fn ranked(&self) -> Vec<(u32, &SourceEvidence)> {
        use std::cmp::Reverse;
        let mut rows: Vec<_> = self.streams.iter().map(|(&id, row)| (id, row)).collect();
        rows.sort_unstable_by_key(|(id, r)| {
            (Reverse(r.belief.mean().0), Reverse(r.belief.steps()), *id)
        });
        rows
    }

    pub(crate) fn observe(
        &mut self,
        probe: &Challenge,
        drafted: u8,
        accepted: u8,
        output: &[u32],
    ) -> Result<(), OmError> {
        if output.len() != usize::from(accepted) + 1 {
            return Err(OmError::Invalid(
                "drive.recall_audit: incomplete verify output".into(),
            ));
        }
        let row = self
            .streams
            .entry(probe.stream)
            .or_insert_with(|| SourceEvidence {
                atom: probe.atom,
                ..Default::default()
            });
        row.belief
            .observe(drafted, accepted)
            .map_err(|e| OmError::Invalid(format!("drive.recall_audit: {e}")))?;
        row.drafted += u64::from(drafted);
        row.accepted += u64::from(accepted);
        // A match at N+1 proves a strict improvement. Nothing after that
        // position is known, and we never credit the alternative's belief.
        let without = if let Some((other, tokens)) = &probe.alternative {
            let matched = tokens
                .iter()
                .take(usize::from(drafted))
                .zip(output)
                .take_while(|(a, b)| a == b)
                .count();
            match matched.cmp(&usize::from(accepted)) {
                std::cmp::Ordering::Less => row.helped += 1,
                std::cmp::Ordering::Greater => row.hurt += 1,
                std::cmp::Ordering::Equal => row.tied += 1,
            }
            Some((*other, matched as u8))
        } else {
            row.alone += 1;
            None
        };
        self.passes.push(RecallPass {
            seq: probe.seq,
            prefix_len: probe.prefix_len,
            stream: probe.stream,
            drafted,
            accepted,
            without,
        });
        Ok(())
    }
}

#[cfg(test)]
mod audit_tests {
    use super::*;
    use om_ir::digest::Digest32;

    #[test]
    fn challenges_cannot_train_or_claim_tokens_beyond_the_correction() {
        let mut audit = RecallAudit {
            store: Digest32::ZERO,
            streams: BTreeMap::new(),
            passes: Vec::new(),
        };
        let mut p = Challenge {
            stream: 3,
            atom: Some(Digest32([5; 32])),
            seq: 9,
            prefix_len: 4,
            alternative: None,
        };
        for alt in [
            None,
            Some(vec![8]),
            Some(vec![1, 8]),
            Some(vec![1, 2, 3, 4]),
        ] {
            p.alternative = alt.map(|tokens| (4, tokens));
            audit.observe(&p, 4, 1, &[1, 2]).unwrap();
        }
        let r = &audit.streams[&3];
        assert_eq!((r.alone, r.helped, r.tied, r.hurt), (1, 1, 1, 1));
        assert_eq!(r.belief.steps(), 4);
        assert_eq!(r.belief.mean().0, om_ir::q32::Q32_31::HALF.0);
        assert_eq!(audit.passes[3].without, Some((4, 2)));
        assert!(!audit.streams.contains_key(&4));
        let before = audit.clone();
        assert!(audit.observe(&p, 4, 1, &[1]).is_err());
        assert_eq!(audit, before);
        p.stream = 2;
        audit.observe(&p, 2, 2, &[1, 2, 3]).unwrap();
        assert_eq!(audit.passes[4].without, Some((4, 2)));
        assert_eq!(audit.ranked()[0].0, 2);
    }
}
