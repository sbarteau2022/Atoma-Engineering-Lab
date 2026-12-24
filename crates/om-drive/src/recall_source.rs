//! Packet CIRC-5 (ONE_MIND.md §8.4.52): what each recalled draft a run's
//! regulator admitted came from, read back from the run's own record.
//!
//! Provenance: written in this repository, 2026-12-24. No source file is
//! carried.
//!
//! Lane R's receipt chain (`om_torus::recall_store::Chain`) lives with the
//! live lane and is not written to the run. The run's record does bind what
//! the attribution needs: the regulator's `Propose` receipt binds the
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
