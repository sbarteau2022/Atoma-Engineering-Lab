//! The two-way bus between a coordinator and the subagents it watches
//! (packet COORD-0, `evidence/review/coord-r22.txt` sections 3.4 and 5),
//! and the coordinator's own chain.
//!
//! Provenance: written in this repository (2026-12-22, the thread "Build the
//! active brigade coordinator"), from the owner's words of 2026-12-22 18:50Z
//! quoted in the card. No source file is carried. Prior art read for the
//! design (card section 2): the OpenHands agent SDK's stuck detector and
//! Magentic-One's progress ledger; no code of either is carried.
//!
//! Every record here is one canonical encoding with no JSON, read back by a
//! decoder that refuses anything it would not have written:
//! `decode(encode(x)) == x` and `encode(decode(b)) == b` for every accepted
//! `b`. A message is stored and named by the SHA-256 of its encoding; the
//! chains name messages only by that digest.
//!
//! # A message
//!
//! ```text
//! message = "om-coord-msg" (12 bytes) version:u16 (=1)
//!           agent:bytes (1 ..= 64 of [A-Za-z0-9_-])  run:digest (not zero)
//!           seq:u32 (>= 1)  body
//! body    = 0x01 proposal | 0x02 done                         (up: agent to coordinator)
//!         | 0x11 nudge | 0x12 order | 0x13 answer | 0x14 cancel (down)
//! ```
//!
//! `agent` is the subagent's name in its brigade; `run` is the digest of the
//! subagent's `Open` receipt (its run's identity), so a message names the one
//! run it belongs to; `seq` counts the sender's messages to that run, from 1,
//! without gaps, separately in each direction.
//!
//! ```text
//! proposal = goal:digest number:u32 (>= 1) trigger
//!            tried_count:u32 (<= 64) (attempt:u32 (>= 1) approach:digest)*   attempts ascending
//!            findings_count:u32 (<= 64) digest*
//!            failed_count:u32 (<= 16) call_at*                               ascending, no repeat
//!            known_count:u32 (<= 64) digest*
//!            why:bytes (1 ..= 16384 UTF-8)  approach:bytes (1 ..= 16384 UTF-8)
//!            research:opt-digest  hypothesis:opt-digest  ask:opt-ask
//! trigger  = 0x01 stall_limit stalled:u32 (>= 1)
//!          | 0x02 same_approach refusals:u32 (>= 1)
//!          | 0x03 ordered order:digest (not zero)
//! call_at  = turn:u32 (>= 1) call:u32
//! opt-digest = 0x01 | 0x02 digest (not zero)
//! opt-ask  = 0x01 | 0x02 kind:u8 (0x01 question | 0x02 tools | 0x03 slice | 0x04 well
//!                                 | 0x05 budget) text:bytes (1 ..= 16384 UTF-8)
//! done     = head:digest (not zero) entries:u64 (>= 2)
//! nudge    = signal evidence_count:u32 (1 ..= 16) call_at* text:bytes (1 ..= 4096 UTF-8)
//! order    = signal nudge:digest (not zero) evidence_count:u32 (1 ..= 16) call_at*
//! answer   = proposal:digest (not zero) verdict
//! verdict  = 0x01 approve | 0x02 amend text:bytes (1 ..= 16384 UTF-8)
//!          | 0x03 stop text:bytes (1 ..= 16384 UTF-8)
//! cancel   = (nothing)
//! signal   = 0x01 repeated_call | 0x02 failing_calls | 0x03 spend_without_movement
//! ```
//!
//! # The coordinator's chain
//!
//! ```text
//! entry = "om-coord-entry" (14 bytes) version:u16 (=1) prev:digest seq:u64 kind
//! kind  = 0x01 open policy:digest (not zero) agent_count:u32 (1 ..= 256) agent:bytes*
//!                                              (names ascending, no repeat)
//!       | 0x02 read agent:bytes run:digest (not zero) upto:u64 head:digest (not zero)
//!       | 0x03 sent agent:bytes message:digest (not zero) body:u8 seq:u32 (>= 1)
//!       | 0x04 took agent:bytes message:digest (not zero) body:u8 seq:u32 (>= 1)
//!       | 0x05 close sent:u32 took:u32
//! ```
//!
//! `read` records that the coordinator has read the subagent's chain up to
//! the entry with sequence number `upto`, whose digest is `head`: every
//! decision after it is a function of that prefix (and of the coordinator's
//! policy and its own chain), which is what lets replay re-derive it. `body`
//! in `sent` and `took` is the message's body tag, so a reader can tell a
//! nudge from an answer without the store.

use super::{is_utf8, need_utf8, put_digest, put_u8, shown, site_refuse, valid_name, ReaderExt};
use crate::harness::{put_bytes, Digest32, Reader};
use crate::OmError;

/// First bytes of a bus message.
pub const BUS_MAGIC: &[u8; 12] = b"om-coord-msg";
/// The bus message version this build writes and reads.
pub const BUS_VERSION: u16 = 1;
/// First bytes of a coordinator chain entry.
pub const COORD_ENTRY_MAGIC: &[u8; 14] = b"om-coord-entry";
/// The coordinator entry version this build writes and reads.
pub const COORD_ENTRY_VERSION: u16 = 1;
/// The longest free text of a proposal, an amend or a stop.
pub const MAX_BUS_TEXT_BYTES: usize = 16 * 1024;
/// The longest text of a nudge.
pub const MAX_NUDGE_TEXT_BYTES: usize = 4096;
/// The most call references a nudge or an order carries as evidence.
pub const MAX_EVIDENCE: usize = 16;
/// The most failed call references a proposal carries.
pub const MAX_FAILED_CALLS: usize = 16;
/// The most entries of each digest list of a proposal.
pub const MAX_PROPOSAL_LIST: usize = 64;
/// The most agents one coordinator watches.
pub const MAX_AGENTS: usize = 256;

/// One call of a subagent's run: the model turn (from 1) and the call's
/// index in that turn's reply (from 0), as in its `Turn` receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CallAt {
    pub turn: u32,
    pub call: u32,
}

/// What the coordinator's monitor saw (card section 3.1). Read from the
/// subagent's chain, never from the model's words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Signal {
    /// The same tool name and arguments too many times in a short window.
    RepeatedCall,
    /// Calls refused, failed at the executor or ended non-zero, in a row.
    FailingCalls,
    /// Tokens spent since the last attempt that moved, above the envelope.
    SpendWithoutMovement,
}

impl Signal {
    pub fn tag(self) -> u8 {
        match self {
            Signal::RepeatedCall => 0x01,
            Signal::FailingCalls => 0x02,
            Signal::SpendWithoutMovement => 0x03,
        }
    }

    pub fn from_tag(tag: u8) -> Option<Signal> {
        match tag {
            0x01 => Some(Signal::RepeatedCall),
            0x02 => Some(Signal::FailingCalls),
            0x03 => Some(Signal::SpendWithoutMovement),
            _ => None,
        }
    }

    /// The word a shown text uses for it.
    pub fn word(self) -> &'static str {
        match self {
            Signal::RepeatedCall => "repeated_call",
            Signal::FailingCalls => "failing_calls",
            Signal::SpendWithoutMovement => "spend_without_movement",
        }
    }
}

/// Why a subagent stopped to redesign (card section 3.1, the hard triggers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trigger {
    /// The plan's stall limit at the gate was reached; `stalled` is the
    /// stalled attempts counted toward it.
    StallLimit { stalled: u32 },
    /// The same-approach refusal was reached this many times in the run.
    SameApproach { refusals: u32 },
    /// The coordinator ordered it after a nudge was ignored; the digest of
    /// the order message.
    Ordered { order: Digest32 },
}

/// What a proposal asks of the coordinator (carried and recorded; card
/// section 6: the answer can only approve, amend or stop).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AskKind {
    Question,
    Tools,
    Slice,
    Well,
    Budget,
}

impl AskKind {
    pub fn tag(self) -> u8 {
        match self {
            AskKind::Question => 0x01,
            AskKind::Tools => 0x02,
            AskKind::Slice => 0x03,
            AskKind::Well => 0x04,
            AskKind::Budget => 0x05,
        }
    }

    pub fn from_tag(tag: u8) -> Option<AskKind> {
        match tag {
            0x01 => Some(AskKind::Question),
            0x02 => Some(AskKind::Tools),
            0x03 => Some(AskKind::Slice),
            0x04 => Some(AskKind::Well),
            0x05 => Some(AskKind::Budget),
            _ => None,
        }
    }

    /// The word the propose tool takes for it.
    pub fn word(self) -> &'static str {
        match self {
            AskKind::Question => "question",
            AskKind::Tools => "tools",
            AskKind::Slice => "slice",
            AskKind::Well => "well",
            AskKind::Budget => "budget",
        }
    }

    /// The kind a word names, or `None`.
    pub fn from_word(word: &[u8]) -> Option<AskKind> {
        [
            AskKind::Question,
            AskKind::Tools,
            AskKind::Slice,
            AskKind::Well,
            AskKind::Budget,
        ]
        .into_iter()
        .find(|k| k.word().as_bytes() == word)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ask {
    pub kind: AskKind,
    pub text: Vec<u8>,
}

/// A redesign proposal (card section 3.2). Every list is built by the loop
/// from the subagent's chain; only `why`, `approach` and `ask` are the
/// model's words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proposal {
    /// SHA-256 of the task text.
    pub goal: Digest32,
    /// The redesign's number in the run, from 1.
    pub number: u32,
    pub trigger: Trigger,
    /// Every attempt at the gate so far: its number and approach digest,
    /// numbers ascending.
    pub tried: Vec<(u32, Digest32)>,
    /// The findings digests of the failed attempts, in attempt order.
    pub findings: Vec<Digest32>,
    /// Failed calls since the last attempt that moved, ascending.
    pub failed_calls: Vec<CallAt>,
    /// Memory commit answers and research and hypothesis records of the run.
    pub known: Vec<Digest32>,
    pub why: Vec<u8>,
    pub approach: Vec<u8>,
    /// The research and hypothesis records minted since the redesign began;
    /// required by a phased plan.
    pub research: Option<Digest32>,
    pub hypothesis: Option<Digest32>,
    pub ask: Option<Ask>,
}

/// The coordinator's answer to a proposal (card section 3.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Approve,
    Amend(Vec<u8>),
    Stop(Vec<u8>),
}

/// The body of a message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BusBody {
    /// Up: a redesign proposal.
    Proposal(Box<Proposal>),
    /// Up: the run closed; `head` is its chain's head (the `Close` receipt's
    /// digest) and `entries` how many receipts the chain holds.
    Done { head: Digest32, entries: u64 },
    /// Down: a nudge. Never stops the agent.
    Nudge {
        signal: Signal,
        evidence: Vec<CallAt>,
        text: Vec<u8>,
    },
    /// Down: a nudge was ignored; stop and redesign now.
    Order {
        signal: Signal,
        nudge: Digest32,
        evidence: Vec<CallAt>,
    },
    /// Down: the answer to the proposal of that digest.
    Answer {
        proposal: Digest32,
        verdict: Verdict,
    },
    /// Down: a cooperative cancel.
    Cancel,
}

impl BusBody {
    pub fn tag(&self) -> u8 {
        match self {
            BusBody::Proposal(_) => 0x01,
            BusBody::Done { .. } => 0x02,
            BusBody::Nudge { .. } => 0x11,
            BusBody::Order { .. } => 0x12,
            BusBody::Answer { .. } => 0x13,
            BusBody::Cancel => 0x14,
        }
    }

    /// True for a message a subagent sends to its coordinator.
    pub fn is_up(&self) -> bool {
        self.tag() < 0x10
    }
}

/// True for a body tag this build knows.
pub fn known_body_tag(tag: u8) -> bool {
    matches!(tag, 0x01 | 0x02 | 0x11..=0x14)
}

/// One message of the bus.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BusMessage {
    pub agent: Vec<u8>,
    pub run: Digest32,
    pub seq: u32,
    pub body: BusBody,
}

fn zero(d: &Digest32) -> bool {
    d.0 == [0u8; 32]
}

fn bad(what: &str, detail: impl std::fmt::Display) -> OmError {
    site_refuse(what, detail)
}

fn check_text(field: &str, text: &[u8], max: usize) -> Result<(), OmError> {
    if text.is_empty() || text.len() > max || !is_utf8(text) {
        return Err(bad(
            "a bus text is empty, too long or not UTF-8",
            format!("field={field}, len={}, max={max}", text.len()),
        ));
    }
    Ok(())
}

fn check_evidence(field: &str, calls: &[CallAt], min: usize, max: usize) -> Result<(), OmError> {
    if calls.len() < min || calls.len() > max {
        return Err(bad(
            "a call list is outside its length range",
            format!("field={field}, count={}, min={min}, max={max}", calls.len()),
        ));
    }
    for c in calls {
        if c.turn == 0 {
            return Err(bad(
                "a call reference names turn 0",
                format!("field={field}"),
            ));
        }
    }
    if calls.windows(2).any(|w| w[0] >= w[1]) {
        return Err(bad(
            "a call list is not strictly ascending",
            format!("field={field}"),
        ));
    }
    Ok(())
}

fn check_digests(field: &str, list: &[Digest32], max: usize) -> Result<(), OmError> {
    if list.len() > max {
        return Err(bad(
            "a digest list is longer than its limit",
            format!("field={field}, count={}, max={max}", list.len()),
        ));
    }
    if list.iter().any(zero) {
        return Err(bad(
            "a digest list holds the zero digest",
            format!("field={field}"),
        ));
    }
    Ok(())
}

impl Proposal {
    /// Every rule of the encoding, before a byte is written.
    pub fn check(&self) -> Result<(), OmError> {
        if self.number == 0 {
            return Err(bad("a proposal's number is 0", "number=0"));
        }
        match self.trigger {
            Trigger::StallLimit { stalled: 0 } => {
                return Err(bad(
                    "a stall trigger counts no stalled attempt",
                    "stalled=0",
                ))
            }
            Trigger::SameApproach { refusals: 0 } => {
                return Err(bad(
                    "a same-approach trigger counts no refusal",
                    "refusals=0",
                ))
            }
            Trigger::Ordered { order } if zero(&order) => {
                return Err(bad("an ordered trigger names the zero digest", "order=0"))
            }
            _ => {}
        }
        if self.tried.len() > MAX_PROPOSAL_LIST {
            return Err(bad(
                "a proposal lists too many attempts",
                format!("count={}, max={MAX_PROPOSAL_LIST}", self.tried.len()),
            ));
        }
        if self.tried.iter().any(|(n, _)| *n == 0)
            || self.tried.windows(2).any(|w| w[0].0 >= w[1].0)
        {
            return Err(bad(
                "a proposal's attempts are not numbered from 1 and ascending",
                format!("count={}", self.tried.len()),
            ));
        }
        check_digests("findings", &self.findings, MAX_PROPOSAL_LIST)?;
        check_evidence("failed_calls", &self.failed_calls, 0, MAX_FAILED_CALLS)?;
        check_digests("known", &self.known, MAX_PROPOSAL_LIST)?;
        check_text("why", &self.why, MAX_BUS_TEXT_BYTES)?;
        check_text("approach", &self.approach, MAX_BUS_TEXT_BYTES)?;
        for (field, d) in [
            ("research", &self.research),
            ("hypothesis", &self.hypothesis),
        ] {
            if d.as_ref().is_some_and(zero) {
                return Err(bad(
                    "an optional digest is the zero digest",
                    format!("field={field}"),
                ));
            }
        }
        if let Some(ask) = &self.ask {
            check_text("ask", &ask.text, MAX_BUS_TEXT_BYTES)?;
        }
        Ok(())
    }
}

impl BusMessage {
    /// Every rule of the encoding, before a byte is written.
    pub fn check(&self) -> Result<(), OmError> {
        if !valid_name(&self.agent) {
            return Err(bad(
                "a message's agent name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                format!("agent={}", shown(&self.agent)),
            ));
        }
        if zero(&self.run) {
            return Err(bad("a message names the zero run", "run=0"));
        }
        if self.seq == 0 {
            return Err(bad("a message's sequence number is 0", "seq=0"));
        }
        match &self.body {
            BusBody::Proposal(p) => p.check(),
            BusBody::Done { head, entries } => {
                if zero(head) || *entries < 2 {
                    return Err(bad(
                        "a done message names the zero head or fewer than two entries",
                        format!("entries={entries}"),
                    ));
                }
                Ok(())
            }
            BusBody::Nudge { evidence, text, .. } => {
                check_evidence("evidence", evidence, 1, MAX_EVIDENCE)?;
                check_text("nudge", text, MAX_NUDGE_TEXT_BYTES)
            }
            BusBody::Order {
                nudge, evidence, ..
            } => {
                if zero(nudge) {
                    return Err(bad("an order names the zero nudge", "nudge=0"));
                }
                check_evidence("evidence", evidence, 1, MAX_EVIDENCE)
            }
            BusBody::Answer { proposal, verdict } => {
                if zero(proposal) {
                    return Err(bad("an answer names the zero proposal", "proposal=0"));
                }
                match verdict {
                    Verdict::Approve => Ok(()),
                    Verdict::Amend(t) => check_text("amend", t, MAX_BUS_TEXT_BYTES),
                    Verdict::Stop(t) => check_text("stop", t, MAX_BUS_TEXT_BYTES),
                }
            }
            BusBody::Cancel => Ok(()),
        }
    }

    /// The canonical bytes. Refuses a message that breaks a rule, naming it.
    pub fn encode(&self) -> Result<Vec<u8>, OmError> {
        self.check()?;
        let mut out = Vec::new();
        out.extend_from_slice(BUS_MAGIC);
        out.extend_from_slice(&BUS_VERSION.to_le_bytes());
        put_bytes(&mut out, &self.agent);
        put_digest(&mut out, &self.run);
        out.extend_from_slice(&self.seq.to_le_bytes());
        put_u8(&mut out, self.body.tag());
        match &self.body {
            BusBody::Proposal(p) => put_proposal(&mut out, p),
            BusBody::Done { head, entries } => {
                put_digest(&mut out, head);
                out.extend_from_slice(&entries.to_le_bytes());
            }
            BusBody::Nudge {
                signal,
                evidence,
                text,
            } => {
                put_u8(&mut out, signal.tag());
                put_calls(&mut out, evidence);
                put_bytes(&mut out, text);
            }
            BusBody::Order {
                signal,
                nudge,
                evidence,
            } => {
                put_u8(&mut out, signal.tag());
                put_digest(&mut out, nudge);
                put_calls(&mut out, evidence);
            }
            BusBody::Answer { proposal, verdict } => {
                put_digest(&mut out, proposal);
                match verdict {
                    Verdict::Approve => put_u8(&mut out, 0x01),
                    Verdict::Amend(t) => {
                        put_u8(&mut out, 0x02);
                        put_bytes(&mut out, t);
                    }
                    Verdict::Stop(t) => {
                        put_u8(&mut out, 0x03);
                        put_bytes(&mut out, t);
                    }
                }
            }
            BusBody::Cancel => {}
        }
        Ok(out)
    }

    /// Reads a message back; refuses anything [`BusMessage::encode`] would
    /// not have written, naming the byte offset.
    pub fn decode(bytes: &[u8]) -> Result<BusMessage, OmError> {
        let mut r = Reader::for_site(bytes, 0, "harness.loop.bus");
        r.header(BUS_MAGIC, BUS_VERSION, "bus message")?;
        let at = r.at();
        let agent = r.text("agent", 1, 64)?;
        if !valid_name(&agent) {
            return Err(r.refuse_at(
                at,
                "a message's agent name is not 1 to 64 bytes of [A-Za-z0-9_-]",
                format!("agent={}", shown(&agent)),
            ));
        }
        let run = read_nonzero(&mut r, "run")?;
        let at = r.at();
        let seq = r.u32("seq")?;
        if seq == 0 {
            return Err(r.refuse_at(at, "a message's sequence number is 0", "seq=0"));
        }
        let (tat, tag) = r.tag("message body")?;
        let body = match tag {
            0x01 => BusBody::Proposal(Box::new(read_proposal(&mut r)?)),
            0x02 => {
                let head = read_nonzero(&mut r, "head")?;
                let at = r.at();
                let entries = r.u64("entries")?;
                if entries < 2 {
                    return Err(r.refuse_at(
                        at,
                        "a done message counts fewer than two entries",
                        format!("entries={entries}"),
                    ));
                }
                BusBody::Done { head, entries }
            }
            0x11 => {
                let signal = read_signal(&mut r)?;
                let evidence = read_calls(&mut r, "evidence", 1, MAX_EVIDENCE)?;
                let text = read_text(&mut r, "nudge", MAX_NUDGE_TEXT_BYTES)?;
                BusBody::Nudge {
                    signal,
                    evidence,
                    text,
                }
            }
            0x12 => {
                let signal = read_signal(&mut r)?;
                let nudge = read_nonzero(&mut r, "nudge")?;
                let evidence = read_calls(&mut r, "evidence", 1, MAX_EVIDENCE)?;
                BusBody::Order {
                    signal,
                    nudge,
                    evidence,
                }
            }
            0x13 => {
                let proposal = read_nonzero(&mut r, "proposal")?;
                let (vat, v) = r.tag("verdict")?;
                let verdict = match v {
                    0x01 => Verdict::Approve,
                    0x02 => Verdict::Amend(read_text(&mut r, "amend", MAX_BUS_TEXT_BYTES)?),
                    0x03 => Verdict::Stop(read_text(&mut r, "stop", MAX_BUS_TEXT_BYTES)?),
                    other => return Err(r.unknown_tag("verdict", vat, other)),
                };
                BusBody::Answer { proposal, verdict }
            }
            0x14 => BusBody::Cancel,
            other => return Err(r.unknown_tag("message body", tat, other)),
        };
        r.finish("bus message")?;
        Ok(BusMessage {
            agent,
            run,
            seq,
            body,
        })
    }
}

fn put_calls(out: &mut Vec<u8>, calls: &[CallAt]) {
    out.extend_from_slice(&(calls.len() as u32).to_le_bytes());
    for c in calls {
        out.extend_from_slice(&c.turn.to_le_bytes());
        out.extend_from_slice(&c.call.to_le_bytes());
    }
}

fn put_digest_list(out: &mut Vec<u8>, list: &[Digest32]) {
    out.extend_from_slice(&(list.len() as u32).to_le_bytes());
    for d in list {
        put_digest(out, d);
    }
}

fn put_opt_digest(out: &mut Vec<u8>, d: &Option<Digest32>) {
    match d {
        None => put_u8(out, 0x01),
        Some(d) => {
            put_u8(out, 0x02);
            put_digest(out, d);
        }
    }
}

fn put_proposal(out: &mut Vec<u8>, p: &Proposal) {
    put_digest(out, &p.goal);
    out.extend_from_slice(&p.number.to_le_bytes());
    put_trigger(out, p.trigger);
    out.extend_from_slice(&(p.tried.len() as u32).to_le_bytes());
    for (n, d) in &p.tried {
        out.extend_from_slice(&n.to_le_bytes());
        put_digest(out, d);
    }
    put_digest_list(out, &p.findings);
    put_calls(out, &p.failed_calls);
    put_digest_list(out, &p.known);
    put_bytes(out, &p.why);
    put_bytes(out, &p.approach);
    put_opt_digest(out, &p.research);
    put_opt_digest(out, &p.hypothesis);
    match &p.ask {
        None => put_u8(out, 0x01),
        Some(ask) => {
            put_u8(out, 0x02);
            put_u8(out, ask.kind.tag());
            put_bytes(out, &ask.text);
        }
    }
}

/// The `trigger` production, shared with the subagent chain's `Redesign`
/// entry (packet COORD-1), so both hold one trigger the same way.
pub(crate) fn put_trigger(out: &mut Vec<u8>, trigger: Trigger) {
    match trigger {
        Trigger::StallLimit { stalled } => {
            put_u8(out, 0x01);
            out.extend_from_slice(&stalled.to_le_bytes());
        }
        Trigger::SameApproach { refusals } => {
            put_u8(out, 0x02);
            out.extend_from_slice(&refusals.to_le_bytes());
        }
        Trigger::Ordered { order } => {
            put_u8(out, 0x03);
            put_digest(out, &order);
        }
    }
}

/// Reads the `trigger` production back, refusing a count of 0 and a zero
/// order digest.
pub(crate) fn read_trigger(r: &mut Reader<'_>) -> Result<Trigger, OmError> {
    let (tat, t) = r.tag("trigger")?;
    Ok(match t {
        0x01 | 0x02 => {
            let at = r.at();
            let n = r.u32("trigger count")?;
            if n == 0 {
                return Err(r.refuse_at(at, "a trigger counts nothing", "count=0"));
            }
            if t == 0x01 {
                Trigger::StallLimit { stalled: n }
            } else {
                Trigger::SameApproach { refusals: n }
            }
        }
        0x03 => Trigger::Ordered {
            order: read_nonzero(r, "order")?,
        },
        other => return Err(r.unknown_tag("trigger", tat, other)),
    })
}

fn read_nonzero(r: &mut Reader<'_>, field: &'static str) -> Result<Digest32, OmError> {
    let at = r.at();
    let d = r.digest(field)?;
    if zero(&d) {
        return Err(r.refuse_at(
            at,
            "a digest field is the zero digest",
            format!("field={field}"),
        ));
    }
    Ok(d)
}

fn read_text(r: &mut Reader<'_>, field: &'static str, max: usize) -> Result<Vec<u8>, OmError> {
    let at = r.at();
    let t = r.text(field, 1, max)?;
    need_utf8(r, at, field, &t)?;
    Ok(t)
}

fn read_signal(r: &mut Reader<'_>) -> Result<Signal, OmError> {
    let (at, t) = r.tag("signal")?;
    Signal::from_tag(t).ok_or_else(|| r.unknown_tag("signal", at, t))
}

fn read_calls(
    r: &mut Reader<'_>,
    field: &'static str,
    min: usize,
    max: usize,
) -> Result<Vec<CallAt>, OmError> {
    let at = r.at();
    let n = r.count(field, max)?;
    if n < min {
        return Err(r.refuse_at(
            at,
            "a call list is shorter than its minimum",
            format!("field={field}, count={n}, min={min}"),
        ));
    }
    let mut calls = Vec::with_capacity(n);
    for _ in 0..n {
        let cat = r.at();
        let turn = r.u32("turn")?;
        if turn == 0 {
            return Err(r.refuse_at(
                cat,
                "a call reference names turn 0",
                format!("field={field}"),
            ));
        }
        let call = r.u32("call")?;
        let c = CallAt { turn, call };
        if calls.last().is_some_and(|p: &CallAt| *p >= c) {
            return Err(r.refuse_at(
                cat,
                "a call list is not strictly ascending",
                format!("field={field}"),
            ));
        }
        calls.push(c);
    }
    Ok(calls)
}

fn read_digest_list(
    r: &mut Reader<'_>,
    field: &'static str,
    max: usize,
) -> Result<Vec<Digest32>, OmError> {
    let n = r.count(field, max)?;
    let mut list = Vec::with_capacity(n);
    for _ in 0..n {
        list.push(read_nonzero(r, field)?);
    }
    Ok(list)
}

fn read_opt_digest(r: &mut Reader<'_>, field: &'static str) -> Result<Option<Digest32>, OmError> {
    let (at, t) = r.tag(field)?;
    match t {
        0x01 => Ok(None),
        0x02 => Ok(Some(read_nonzero(r, field)?)),
        other => Err(r.unknown_tag(field, at, other)),
    }
}

fn read_proposal(r: &mut Reader<'_>) -> Result<Proposal, OmError> {
    let goal = r.digest("goal")?;
    let at = r.at();
    let number = r.u32("number")?;
    if number == 0 {
        return Err(r.refuse_at(at, "a proposal's number is 0", "number=0"));
    }
    let trigger = read_trigger(r)?;
    let n = r.count("tried", MAX_PROPOSAL_LIST)?;
    let mut tried = Vec::with_capacity(n);
    for _ in 0..n {
        let at = r.at();
        let attempt = r.u32("attempt")?;
        if attempt == 0
            || tried
                .last()
                .is_some_and(|(p, _): &(u32, Digest32)| *p >= attempt)
        {
            return Err(r.refuse_at(
                at,
                "a proposal's attempts are not numbered from 1 and ascending",
                format!("attempt={attempt}"),
            ));
        }
        tried.push((attempt, r.digest("approach")?));
    }
    let findings = read_digest_list(r, "findings", MAX_PROPOSAL_LIST)?;
    let failed_calls = read_calls(r, "failed_calls", 0, MAX_FAILED_CALLS)?;
    let known = read_digest_list(r, "known", MAX_PROPOSAL_LIST)?;
    let why = read_text(r, "why", MAX_BUS_TEXT_BYTES)?;
    let approach = read_text(r, "approach", MAX_BUS_TEXT_BYTES)?;
    let research = read_opt_digest(r, "research")?;
    let hypothesis = read_opt_digest(r, "hypothesis")?;
    let (aat, a) = r.tag("ask")?;
    let ask = match a {
        0x01 => None,
        0x02 => {
            let (kat, k) = r.tag("ask kind")?;
            let kind = AskKind::from_tag(k).ok_or_else(|| r.unknown_tag("ask kind", kat, k))?;
            Some(Ask {
                kind,
                text: read_text(r, "ask", MAX_BUS_TEXT_BYTES)?,
            })
        }
        other => return Err(r.unknown_tag("ask", aat, other)),
    };
    Ok(Proposal {
        goal,
        number,
        trigger,
        tried,
        findings,
        failed_calls,
        known,
        why,
        approach,
        research,
        hypothesis,
        ask,
    })
}

// ------------------------------------------------- the coordinator's chain

/// The kinds of entry of the coordinator's chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoordKind {
    /// First entry: the digest of the coordinator's policy encoding and the
    /// agents it watches, names ascending.
    Open {
        policy: Digest32,
        agents: Vec<Vec<u8>>,
    },
    /// It has read `agent`'s chain (run `run`) up to the entry of sequence
    /// number `upto`, whose digest is `head`.
    Read {
        agent: Vec<u8>,
        run: Digest32,
        upto: u64,
        head: Digest32,
    },
    /// It sent the message of that digest to `agent`.
    Sent {
        agent: Vec<u8>,
        message: Digest32,
        body: u8,
        seq: u32,
    },
    /// It took in the message of that digest from `agent`.
    Took {
        agent: Vec<u8>,
        message: Digest32,
        body: u8,
        seq: u32,
    },
    /// Last entry.
    Close { sent: u32, took: u32 },
}

/// One entry of the coordinator's chain, before it is sealed: `prev` is the
/// digest of the entry before (zero for the first), `seq` its position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoordEntryBody {
    pub prev: Digest32,
    pub seq: u64,
    pub kind: CoordKind,
}

fn check_agent(agent: &[u8]) -> Result<(), OmError> {
    if !valid_name(agent) {
        return Err(bad(
            "an agent name is not 1 to 64 bytes of [A-Za-z0-9_-]",
            format!("agent={}", shown(agent)),
        ));
    }
    Ok(())
}

impl CoordEntryBody {
    /// Every rule of the encoding, before a byte is written.
    pub fn check(&self) -> Result<(), OmError> {
        match &self.kind {
            CoordKind::Open { policy, agents } => {
                if zero(policy) {
                    return Err(bad("an open entry names the zero policy", "policy=0"));
                }
                if agents.is_empty() || agents.len() > MAX_AGENTS {
                    return Err(bad(
                        "an open entry names no agent or too many",
                        format!("count={}, max={MAX_AGENTS}", agents.len()),
                    ));
                }
                for a in agents {
                    check_agent(a)?;
                }
                if agents.windows(2).any(|w| w[0] >= w[1]) {
                    return Err(bad("an open entry's agents are not strictly ascending", ""));
                }
            }
            CoordKind::Read {
                agent, run, head, ..
            } => {
                check_agent(agent)?;
                if zero(run) || zero(head) {
                    return Err(bad("a read entry names the zero run or head", ""));
                }
            }
            CoordKind::Sent {
                agent,
                message,
                body,
                seq,
            }
            | CoordKind::Took {
                agent,
                message,
                body,
                seq,
            } => {
                check_agent(agent)?;
                if zero(message) || *seq == 0 || !known_body_tag(*body) {
                    return Err(bad(
                        "a message entry names the zero message, sequence 0 or an unknown body",
                        format!("body={body:#04x}, seq={seq}"),
                    ));
                }
                let up = *body < 0x10;
                let took = matches!(self.kind, CoordKind::Took { .. });
                if up != took {
                    return Err(bad(
                        "a coordinator sends only down messages and takes only up messages",
                        format!("body={body:#04x}"),
                    ));
                }
            }
            CoordKind::Close { .. } => {}
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>, OmError> {
        self.check()?;
        let mut out = Vec::new();
        out.extend_from_slice(COORD_ENTRY_MAGIC);
        out.extend_from_slice(&COORD_ENTRY_VERSION.to_le_bytes());
        put_digest(&mut out, &self.prev);
        out.extend_from_slice(&self.seq.to_le_bytes());
        match &self.kind {
            CoordKind::Open { policy, agents } => {
                put_u8(&mut out, 0x01);
                put_digest(&mut out, policy);
                out.extend_from_slice(&(agents.len() as u32).to_le_bytes());
                for a in agents {
                    put_bytes(&mut out, a);
                }
            }
            CoordKind::Read {
                agent,
                run,
                upto,
                head,
            } => {
                put_u8(&mut out, 0x02);
                put_bytes(&mut out, agent);
                put_digest(&mut out, run);
                out.extend_from_slice(&upto.to_le_bytes());
                put_digest(&mut out, head);
            }
            CoordKind::Sent {
                agent,
                message,
                body,
                seq,
            }
            | CoordKind::Took {
                agent,
                message,
                body,
                seq,
            } => {
                put_u8(
                    &mut out,
                    if matches!(self.kind, CoordKind::Sent { .. }) {
                        0x03
                    } else {
                        0x04
                    },
                );
                put_bytes(&mut out, agent);
                put_digest(&mut out, message);
                put_u8(&mut out, *body);
                out.extend_from_slice(&seq.to_le_bytes());
            }
            CoordKind::Close { sent, took } => {
                put_u8(&mut out, 0x05);
                out.extend_from_slice(&sent.to_le_bytes());
                out.extend_from_slice(&took.to_le_bytes());
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<CoordEntryBody, OmError> {
        let mut r = Reader::for_site(bytes, 0, "harness.loop.bus");
        r.header(COORD_ENTRY_MAGIC, COORD_ENTRY_VERSION, "coordinator entry")?;
        let prev = r.digest("prev")?;
        let seq = r.u64("seq")?;
        let (tat, tag) = r.tag("coordinator entry kind")?;
        let kind = match tag {
            0x01 => {
                let policy = read_nonzero(&mut r, "policy")?;
                let at = r.at();
                let n = r.count("agents", MAX_AGENTS)?;
                if n == 0 {
                    return Err(r.refuse_at(at, "an open entry names no agent", "count=0"));
                }
                let mut agents: Vec<Vec<u8>> = Vec::with_capacity(n);
                for _ in 0..n {
                    let at = r.at();
                    let a = r.text("agent", 1, 64)?;
                    if !valid_name(&a) || agents.last().is_some_and(|p| *p >= a) {
                        return Err(r.refuse_at(
                            at,
                            "an open entry's agent is not a name or not ascending",
                            format!("agent={}", shown(&a)),
                        ));
                    }
                    agents.push(a);
                }
                CoordKind::Open { policy, agents }
            }
            0x02 => {
                let agent = read_agent(&mut r)?;
                let run = read_nonzero(&mut r, "run")?;
                let upto = r.u64("upto")?;
                let head = read_nonzero(&mut r, "head")?;
                CoordKind::Read {
                    agent,
                    run,
                    upto,
                    head,
                }
            }
            0x03 | 0x04 => {
                let agent = read_agent(&mut r)?;
                let message = read_nonzero(&mut r, "message")?;
                let (bat, body) = r.tag("message body")?;
                let up = body < 0x10;
                if !known_body_tag(body) || up != (tag == 0x04) {
                    return Err(r.refuse_at(
                        bat,
                        "a coordinator sends only down messages and takes only up messages",
                        format!("body={body:#04x}"),
                    ));
                }
                let at = r.at();
                let seq = r.u32("message seq")?;
                if seq == 0 {
                    return Err(r.refuse_at(at, "a message's sequence number is 0", "seq=0"));
                }
                if tag == 0x03 {
                    CoordKind::Sent {
                        agent,
                        message,
                        body,
                        seq,
                    }
                } else {
                    CoordKind::Took {
                        agent,
                        message,
                        body,
                        seq,
                    }
                }
            }
            0x05 => CoordKind::Close {
                sent: r.u32("sent")?,
                took: r.u32("took")?,
            },
            other => return Err(r.unknown_tag("coordinator entry kind", tat, other)),
        };
        r.finish("coordinator entry")?;
        Ok(CoordEntryBody { prev, seq, kind })
    }
}

fn read_agent(r: &mut Reader<'_>) -> Result<Vec<u8>, OmError> {
    let at = r.at();
    let a = r.text("agent", 1, 64)?;
    if !valid_name(&a) {
        return Err(r.refuse_at(
            at,
            "an agent name is not 1 to 64 bytes of [A-Za-z0-9_-]",
            format!("agent={}", shown(&a)),
        ));
    }
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    fn proposal() -> Proposal {
        Proposal {
            goal: d(1),
            number: 1,
            trigger: Trigger::StallLimit { stalled: 2 },
            tried: vec![(1, d(2)), (2, d(3))],
            findings: vec![d(4), d(5)],
            failed_calls: vec![CallAt { turn: 3, call: 0 }, CallAt { turn: 4, call: 1 }],
            known: vec![d(6)],
            why: b"the test still fails on the empty input".to_vec(),
            approach: b"handle the empty input before the parse".to_vec(),
            research: Some(d(7)),
            hypothesis: None,
            ask: Some(Ask {
                kind: AskKind::Question,
                text: b"is the empty input in scope?".to_vec(),
            }),
        }
    }

    fn all_bodies() -> Vec<BusBody> {
        vec![
            BusBody::Proposal(Box::new(proposal())),
            BusBody::Proposal(Box::new(Proposal {
                trigger: Trigger::Ordered { order: d(9) },
                tried: vec![],
                findings: vec![],
                failed_calls: vec![],
                known: vec![],
                research: None,
                ask: None,
                ..proposal()
            })),
            BusBody::Proposal(Box::new(Proposal {
                trigger: Trigger::SameApproach { refusals: 2 },
                ..proposal()
            })),
            BusBody::Done {
                head: d(8),
                entries: 12,
            },
            BusBody::Nudge {
                signal: Signal::RepeatedCall,
                evidence: vec![CallAt { turn: 1, call: 0 }, CallAt { turn: 2, call: 0 }],
                text: b"the same call three times".to_vec(),
            },
            BusBody::Order {
                signal: Signal::FailingCalls,
                nudge: d(10),
                evidence: vec![CallAt { turn: 5, call: 2 }],
            },
            BusBody::Answer {
                proposal: d(11),
                verdict: Verdict::Approve,
            },
            BusBody::Answer {
                proposal: d(11),
                verdict: Verdict::Amend(b"read the parser first".to_vec()),
            },
            BusBody::Answer {
                proposal: d(11),
                verdict: Verdict::Stop(b"another agent holds this".to_vec()),
            },
            BusBody::Cancel,
        ]
    }

    fn message(body: BusBody) -> BusMessage {
        BusMessage {
            agent: b"slice-a".to_vec(),
            run: d(12),
            seq: 3,
            body,
        }
    }

    #[test]
    fn every_body_round_trips_byte_for_byte() {
        for body in all_bodies() {
            let m = message(body);
            let bytes = m.encode().unwrap();
            let back = BusMessage::decode(&bytes).unwrap();
            assert_eq!(back, m);
            assert_eq!(back.encode().unwrap(), bytes);
        }
    }

    #[test]
    fn every_cut_and_every_extra_byte_is_refused() {
        for body in all_bodies() {
            let bytes = message(body).encode().unwrap();
            for cut in 0..bytes.len() {
                assert!(BusMessage::decode(&bytes[..cut]).is_err(), "cut at {cut}");
            }
            let mut longer = bytes.clone();
            longer.push(0);
            assert!(BusMessage::decode(&longer).is_err());
        }
    }

    #[test]
    fn up_and_down_are_told_apart_by_the_tag() {
        let up: Vec<bool> = all_bodies().iter().map(BusBody::is_up).collect();
        assert_eq!(
            up,
            [true, true, true, true, false, false, false, false, false, false]
        );
    }

    #[test]
    fn the_encoder_refuses_what_the_decoder_would_refuse() {
        let bad_messages = [
            BusMessage {
                agent: b"has space".to_vec(),
                ..message(BusBody::Cancel)
            },
            BusMessage {
                run: Digest32([0; 32]),
                ..message(BusBody::Cancel)
            },
            BusMessage {
                seq: 0,
                ..message(BusBody::Cancel)
            },
            message(BusBody::Nudge {
                signal: Signal::RepeatedCall,
                evidence: vec![],
                text: b"x".to_vec(),
            }),
            message(BusBody::Nudge {
                signal: Signal::RepeatedCall,
                evidence: vec![CallAt { turn: 2, call: 0 }, CallAt { turn: 1, call: 0 }],
                text: b"x".to_vec(),
            }),
            message(BusBody::Nudge {
                signal: Signal::RepeatedCall,
                evidence: vec![CallAt { turn: 0, call: 0 }],
                text: b"x".to_vec(),
            }),
            message(BusBody::Nudge {
                signal: Signal::RepeatedCall,
                evidence: vec![CallAt { turn: 1, call: 0 }],
                text: vec![b'x'; MAX_NUDGE_TEXT_BYTES + 1],
            }),
            message(BusBody::Proposal(Box::new(Proposal {
                number: 0,
                ..proposal()
            }))),
            message(BusBody::Proposal(Box::new(Proposal {
                why: vec![],
                ..proposal()
            }))),
            message(BusBody::Proposal(Box::new(Proposal {
                approach: vec![0xff],
                ..proposal()
            }))),
            message(BusBody::Proposal(Box::new(Proposal {
                tried: vec![(2, d(1)), (1, d(1))],
                ..proposal()
            }))),
            message(BusBody::Proposal(Box::new(Proposal {
                trigger: Trigger::StallLimit { stalled: 0 },
                ..proposal()
            }))),
            message(BusBody::Proposal(Box::new(Proposal {
                known: vec![Digest32([0; 32])],
                ..proposal()
            }))),
            message(BusBody::Done {
                head: d(1),
                entries: 1,
            }),
            message(BusBody::Answer {
                proposal: Digest32([0; 32]),
                verdict: Verdict::Approve,
            }),
            message(BusBody::Answer {
                proposal: d(1),
                verdict: Verdict::Amend(vec![]),
            }),
        ];
        for m in bad_messages {
            assert!(m.encode().is_err(), "{m:?}");
        }
    }

    #[test]
    fn a_hand_made_bad_tag_is_refused_with_its_offset() {
        let mut bytes = message(BusBody::Cancel).encode().unwrap();
        let last = bytes.len() - 1;
        bytes[last] = 0x15;
        let e = BusMessage::decode(&bytes).unwrap_err().to_string();
        assert!(e.contains("message body"), "{e}");
    }

    fn entries() -> Vec<CoordEntryBody> {
        let kinds = vec![
            CoordKind::Open {
                policy: d(1),
                agents: vec![b"a".to_vec(), b"b".to_vec()],
            },
            CoordKind::Read {
                agent: b"a".to_vec(),
                run: d(2),
                upto: 7,
                head: d(3),
            },
            CoordKind::Sent {
                agent: b"a".to_vec(),
                message: d(4),
                body: 0x11,
                seq: 1,
            },
            CoordKind::Took {
                agent: b"b".to_vec(),
                message: d(5),
                body: 0x01,
                seq: 1,
            },
            CoordKind::Close { sent: 1, took: 1 },
        ];
        kinds
            .into_iter()
            .enumerate()
            .map(|(i, kind)| CoordEntryBody {
                prev: d(i as u8 + 20),
                seq: i as u64,
                kind,
            })
            .collect()
    }

    #[test]
    fn coordinator_entries_round_trip_and_refuse_cuts() {
        for e in entries() {
            let bytes = e.encode().unwrap();
            let back = CoordEntryBody::decode(&bytes).unwrap();
            assert_eq!(back, e);
            assert_eq!(back.encode().unwrap(), bytes);
            for cut in 0..bytes.len() {
                assert!(CoordEntryBody::decode(&bytes[..cut]).is_err());
            }
        }
    }

    #[test]
    fn a_coordinator_sends_down_and_takes_up_only() {
        let wrong = [
            CoordKind::Sent {
                agent: b"a".to_vec(),
                message: d(4),
                body: 0x01,
                seq: 1,
            },
            CoordKind::Took {
                agent: b"a".to_vec(),
                message: d(4),
                body: 0x11,
                seq: 1,
            },
            CoordKind::Open {
                policy: d(1),
                agents: vec![b"b".to_vec(), b"a".to_vec()],
            },
        ];
        for kind in wrong {
            let e = CoordEntryBody {
                prev: d(0),
                seq: 0,
                kind,
            };
            assert!(e.encode().is_err());
        }
        // The decoder refuses the same, read from hand-made bytes.
        let mut bytes = entries()[2].encode().unwrap();
        let body_at = bytes.len() - 5;
        assert_eq!(bytes[body_at], 0x11);
        bytes[body_at] = 0x01;
        assert!(CoordEntryBody::decode(&bytes).is_err());
    }

    #[test]
    fn ask_words_and_tags_agree() {
        for k in [
            AskKind::Question,
            AskKind::Tools,
            AskKind::Slice,
            AskKind::Well,
            AskKind::Budget,
        ] {
            assert_eq!(AskKind::from_word(k.word().as_bytes()), Some(k));
            assert_eq!(AskKind::from_tag(k.tag()), Some(k));
        }
        assert_eq!(AskKind::from_word(b"more"), None);
        for s in [
            Signal::RepeatedCall,
            Signal::FailingCalls,
            Signal::SpendWithoutMovement,
        ] {
            assert_eq!(Signal::from_tag(s.tag()), Some(s));
        }
    }
}
