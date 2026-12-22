//! The coordinator: reads each subagent's chain as it is minted, nudges and
//! orders by the monitor, answers proposals, and keeps its own chain; and
//! its replay.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-2, from
//! evidence/review/coord-r22.txt (sections 3.1, 3.4 and 3.5). No source file
//! is carried.
//!
//! # What it does, in chain entries
//!
//! - [`Coordinator::open`] stores the policy's encoding and mints `Open`
//!   with its digest and the agents, names ascending.
//! - [`Coordinator::step`] takes the newly sealed entries of one agent's
//!   chain (tap frames, [`tap_frame`]), verifies each (its digest is its
//!   body's, its `seq` and `prev` continue the prefix read so far, the first
//!   is `Open`), mints one `Read` naming the run, the last entry read and
//!   its digest, then runs the monitor over the whole prefix and sends what
//!   the grace answers: each message is encoded, stored by digest, sent down
//!   the bus, and then a `Sent` entry names it. Nothing is sent to an agent
//!   whose chain is closed or that sent `Done`.
//! - [`Coordinator::take`] takes one up message: it must name this agent and
//!   its run, be the next of its sequence and go up. It is stored and a
//!   `Took` entry names it. A proposal starts the agent's signals over, then
//!   is answered (an `Asked` entry first under the model answerer) and the
//!   answer is sent like a nudge. `Done` marks the agent done.
//! - [`Coordinator::close`] mints `Close` with the totals.
//!
//! The coordinator costs no model call while no proposal comes (card 2.2).
//!
//! # Tap frames
//!
//! A tap frame is one sealed entry of a subagent's chain in the loop log's
//! frame form: `body_len:u32 body digest:32`, where `body` is
//! `LoopEntryBody::encode()` and `digest` its SHA-256. [`tap_frame`] builds
//! it from a [`LoopReceipt`].
//!
//! # Replay
//!
//! [`replay_coordinator`] rebuilds every decision from the coordinator's
//! chain, the store and the subagents' chains: it drives a fresh coordinator
//! with what each `Read` read (the frames of that agent's chain up to
//! `upto`) and each `Took` took (the message bytes from the store), never
//! sends anything, and compares every entry it mints with the recorded one.
//! A model answer is read from the store under the recorded `Asked` entry;
//! the request is rendered again and its digest must be the recorded one.
//! Every byte the replay would store must already be in the store, equal.
//! The first difference is refused, naming the entry.

use super::answer::{
    model_request, precedent, render_proposal, rule_verdict, stop_text, usable_reply, ClosedRun,
    ModelAnswerer, ProposalSeen,
};
use super::log::CoordLog;
use super::monitor::{fired, nudge_text, read_chain, Grace, InboxView, Planned};
use crate::agent::LoopLog;
use crate::agent::LoopReceipt;
use crate::digest::sha256;
use crate::store::DeliverableStore;
use om_ir::harness::Digest32;
use om_ir::harness_loop::bus::{
    AnswererPolicy, BusBody, BusMessage, CoordKind, CoordinatorPolicy, Verdict, MAX_AGENTS,
};
use om_ir::harness_loop::{EntryKind, LoopEntryBody, ModelReply, ENTRY_MAGIC};
use om_ir::OmError;
use std::collections::BTreeMap;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.coord: {what} ({detail})"))
}

fn name(agent: &[u8]) -> String {
    String::from_utf8_lossy(agent).into_owned()
}

/// The coordinator's side of a bus: it sends down to an agent, takes the
/// agent's up messages and reads the agent's tap (its newly sealed chain
/// entries). Each answers in arrival order and never twice.
pub trait CoordinatorBus {
    fn send_down(&mut self, agent: &[u8], message: &[u8]) -> Result<(), OmError>;
    fn take_up(&mut self, agent: &[u8]) -> Result<Vec<Vec<u8>>, OmError>;
    fn tap(&mut self, agent: &[u8]) -> Result<Vec<Vec<u8>>, OmError>;
}

/// The tap frame of one sealed entry: `body_len:u32 body digest:32`.
pub fn tap_frame(receipt: &LoopReceipt) -> Vec<u8> {
    let body = receipt.body().encode();
    let mut out = Vec::with_capacity(body.len() + 36);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out.extend_from_slice(&receipt.digest().0);
    out
}

/// Reads a tap frame back: the body and its digest, checked.
fn read_frame(frame: &[u8]) -> Result<(LoopEntryBody, Digest32), OmError> {
    if frame.len() < 36 {
        return Err(refuse(
            "a tap frame is shorter than its length and digest",
            format!("len={}", frame.len()),
        ));
    }
    let len = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]) as usize;
    if frame.len() != len + 36 {
        return Err(refuse(
            "a tap frame's length is not its body's",
            format!("frame_len={}, body_len={len}", frame.len()),
        ));
    }
    let body = &frame[4..4 + len];
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&frame[4 + len..]);
    let digest = Digest32(digest);
    let computed = sha256(body);
    if computed != digest {
        return Err(refuse(
            "a tap frame's digest is not the digest of its body",
            format!("stored={digest}, computed={computed}"),
        ));
    }
    if !body.starts_with(ENTRY_MAGIC) {
        return Err(refuse("a tap frame's body is not a loop entry", "offset=4"));
    }
    let body = LoopEntryBody::decode(body, 4)?;
    Ok((body, digest))
}

/// A shorter borrow of an optional bus (an `Option` does not coerce the
/// object's lifetime by itself).
fn reborrow<'a>(
    bus: &'a mut Option<&mut dyn CoordinatorBus>,
) -> Option<&'a mut dyn CoordinatorBus> {
    match bus {
        Some(b) => Some(&mut **b),
        None => None,
    }
}

struct Agent {
    prefix: Vec<LoopEntryBody>,
    head: Digest32,
    run: Option<Digest32>,
    grace: Grace,
    down: u32,
    up: u32,
    done: bool,
    closed: Option<ClosedRun>,
}

impl Agent {
    fn new() -> Agent {
        Agent {
            prefix: Vec::new(),
            head: Digest32::ZERO,
            run: None,
            grace: Grace::default(),
            down: 0,
            up: 0,
            done: false,
            closed: None,
        }
    }
}

/// A model answer recorded in a chain, for replay.
#[derive(Clone, Copy)]
struct RecordedAsk {
    request: Digest32,
    reply: Option<Digest32>,
}

enum Answers<'m> {
    Rule,
    Live(ModelAnswerer<'m>),
    Replay(BTreeMap<Digest32, RecordedAsk>),
}

/// What [`Coordinator::pump`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pumped {
    /// `Read` entries minted.
    pub read: u32,
    /// Up messages taken.
    pub took: u32,
    /// Down messages sent.
    pub sent: u32,
}

/// What a closed coordinator hands back.
#[derive(Debug)]
pub struct Closed<S> {
    pub log: CoordLog,
    pub store: S,
    /// The words of every model answerer failure, beside the chain.
    pub faults: Vec<String>,
    pub sent: u32,
    pub took: u32,
}

/// The coordinator of a brigade. Owns its store; borrows a model port only
/// under the model answerer. Single-threaded.
pub struct Coordinator<'m, S: DeliverableStore> {
    policy: CoordinatorPolicy,
    store: S,
    log: CoordLog,
    view: Box<dyn InboxView + 'm>,
    answers: Answers<'m>,
    agents: BTreeMap<Vec<u8>, Agent>,
    history: Vec<ProposalSeen>,
    faults: Vec<String>,
    sent: u32,
    took: u32,
}

impl<'m, S: DeliverableStore> Coordinator<'m, S> {
    /// Opens a coordinator over `agents` (each a name of 1 to 64 bytes of
    /// `[A-Za-z0-9_-]`, no repeat, 1 to 256 of them). `view` reads the
    /// agents' chains' taken-in entries (see the monitor). `model` is
    /// required under a model answerer, whose identity must be the policy's,
    /// and refused under the rule answerer.
    pub fn open(
        policy: CoordinatorPolicy,
        agents: &[Vec<u8>],
        store: S,
        view: Box<dyn InboxView + 'm>,
        model: Option<ModelAnswerer<'m>>,
    ) -> Result<Coordinator<'m, S>, OmError> {
        let answers = match (&policy.answerer, model) {
            (AnswererPolicy::Rule, None) => Answers::Rule,
            (AnswererPolicy::Rule, Some(_)) => {
                return Err(refuse(
                    "a model answerer was given under a policy whose answerer is the rule",
                    "answerer=rule",
                ))
            }
            (AnswererPolicy::Model { .. }, None) => {
                return Err(refuse(
                    "the policy's answerer is a model and no model answerer was given",
                    "answerer=model",
                ))
            }
            (AnswererPolicy::Model { identity }, Some(m)) => {
                let given = m.port.identity();
                if given != *identity {
                    return Err(refuse(
                        "the model answerer's identity is not the policy's",
                        format!("policy={identity}, port={given}"),
                    ));
                }
                Answers::Live(m)
            }
        };
        Coordinator::start(policy, agents, store, view, answers)
    }

    fn start(
        policy: CoordinatorPolicy,
        agents: &[Vec<u8>],
        mut store: S,
        view: Box<dyn InboxView + 'm>,
        answers: Answers<'m>,
    ) -> Result<Coordinator<'m, S>, OmError> {
        let mut names = agents.to_vec();
        names.sort();
        if names.windows(2).any(|w| w[0] == w[1]) || names.is_empty() || names.len() > MAX_AGENTS {
            return Err(refuse(
                "a brigade names no agent, more than 256, or one twice",
                format!("count={}", agents.len()),
            ));
        }
        let policy_digest = store.put(&policy.encode()?)?;
        let mut log = CoordLog::default();
        log.mint(CoordKind::Open {
            policy: policy_digest,
            agents: names.clone(),
        })?;
        Ok(Coordinator {
            policy,
            store,
            log,
            view,
            answers,
            agents: names.into_iter().map(|n| (n, Agent::new())).collect(),
            history: Vec::new(),
            faults: Vec::new(),
            sent: 0,
            took: 0,
        })
    }

    pub fn policy(&self) -> &CoordinatorPolicy {
        &self.policy
    }

    pub fn log(&self) -> &CoordLog {
        &self.log
    }

    pub fn head(&self) -> Digest32 {
        self.log.head()
    }

    pub fn store(&self) -> &S {
        &self.store
    }

    pub fn faults(&self) -> &[String] {
        &self.faults
    }

    /// The agents, names ascending.
    pub fn agents(&self) -> impl Iterator<Item = &[u8]> {
        self.agents.keys().map(Vec::as_slice)
    }

    /// The proposals taken so far, in order.
    pub fn proposals(&self) -> &[ProposalSeen] {
        &self.history
    }

    fn agent(&self, agent: &[u8]) -> Result<&Agent, OmError> {
        self.agents.get(agent).ok_or_else(|| {
            refuse(
                "a message names an agent the coordinator does not watch",
                format!("agent={}", name(agent)),
            )
        })
    }

    fn agent_mut(&mut self, agent: &[u8]) -> Result<&mut Agent, OmError> {
        self.agents.get_mut(agent).ok_or_else(|| {
            refuse(
                "a message names an agent the coordinator does not watch",
                format!("agent={}", name(agent)),
            )
        })
    }

    fn closes(&self) -> BTreeMap<Vec<u8>, ClosedRun> {
        self.agents
            .iter()
            .filter_map(|(n, a)| a.closed.map(|c| (n.clone(), c)))
            .collect()
    }

    /// Reads `frames`, the newly sealed entries of `agent`'s chain, and
    /// sends what the monitor and the grace answer. Returns the digests of
    /// the messages sent. No frame, no entry.
    pub fn step(
        &mut self,
        bus: &mut dyn CoordinatorBus,
        agent: &[u8],
        frames: &[Vec<u8>],
    ) -> Result<Vec<Digest32>, OmError> {
        self.step_inner(Some(bus), agent, frames)
    }

    fn step_inner(
        &mut self,
        mut bus: Option<&mut dyn CoordinatorBus>,
        agent: &[u8],
        frames: &[Vec<u8>],
    ) -> Result<Vec<Digest32>, OmError> {
        let a = self.agent(agent)?;
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        // Verify every frame before anything is kept.
        let mut head = a.head;
        let mut closed = a.closed.is_some();
        let mut read = Vec::with_capacity(frames.len());
        for (next, (i, frame)) in (a.prefix.len() as u64..).zip(frames.iter().enumerate()) {
            let (body, digest) = read_frame(frame).map_err(|cause| {
                refuse(
                    "a tap frame of an agent is refused",
                    format!("agent={}, frame={i}, cause=\"{cause}\"", name(agent)),
                )
            })?;
            if body.seq != next || body.prev != head {
                return Err(refuse(
                    "a tap frame does not continue the agent's chain read so far",
                    format!(
                        "agent={}, frame={i}, seq={}, expected_seq={next}, prev={}, head={head}",
                        name(agent),
                        body.seq,
                        body.prev
                    ),
                ));
            }
            if (next == 0) != matches!(body.kind, EntryKind::Open { .. }) || closed {
                return Err(refuse(
                    "an agent's chain does not begin with its open entry, opens twice or goes \
                     on after its close",
                    format!("agent={}, seq={next}", name(agent)),
                ));
            }
            closed = matches!(body.kind, EntryKind::Close { .. });
            head = digest;
            read.push((body, digest));
        }
        let a = self.agent_mut(agent)?;
        for (body, digest) in read {
            if body.seq == 0 {
                a.run = Some(digest);
            }
            if let EntryKind::Close { outcome, .. } = body.kind {
                a.closed = Some(ClosedRun {
                    outcome,
                    seq: body.seq,
                    digest,
                });
            }
            a.prefix.push(body);
            a.head = digest;
        }
        let run = a.run.expect("the first frame read is the open");
        let upto = a.prefix.len() as u64 - 1;
        let head = a.head;
        let quiet = a.done || a.closed.is_some();
        self.log.mint(CoordKind::Read {
            agent: agent.to_vec(),
            run,
            upto,
            head,
        })?;
        if quiet {
            return Ok(Vec::new());
        }
        let a = self.agent(agent)?;
        let facts = read_chain(&a.prefix, &*self.view);
        let mut plans = Vec::new();
        for f in fired(&facts, &self.policy) {
            if let Some(p) = a.grace.plan(&f, &facts, self.policy.grace_turns) {
                plans.push((f, p));
            }
        }
        let mut sent = Vec::new();
        for (f, p) in plans {
            match p {
                Planned::Nudge => {
                    let body = BusBody::Nudge {
                        signal: f.signal,
                        evidence: f.evidence.clone(),
                        text: nudge_text(&f),
                    };
                    let digest = self.emit(reborrow(&mut bus), agent, body)?;
                    self.agent_mut(agent)?.grace.nudged(&f, digest);
                    sent.push(digest);
                }
                Planned::Order { nudge } => {
                    let body = BusBody::Order {
                        signal: f.signal,
                        nudge,
                        evidence: f.evidence.clone(),
                    };
                    let digest = self.emit(reborrow(&mut bus), agent, body)?;
                    self.agent_mut(agent)?.grace.ordered(&f);
                    sent.push(digest);
                }
            }
        }
        Ok(sent)
    }

    /// Encodes, stores and sends one down message, then mints `Sent`.
    fn emit(
        &mut self,
        bus: Option<&mut dyn CoordinatorBus>,
        agent: &[u8],
        body: BusBody,
    ) -> Result<Digest32, OmError> {
        let a = self.agent(agent)?;
        let run = a.run.ok_or_else(|| {
            refuse(
                "a message to an agent whose chain the coordinator has not read",
                format!("agent={}", name(agent)),
            )
        })?;
        let seq = a.down + 1;
        let tag = body.tag();
        let bytes = BusMessage {
            agent: agent.to_vec(),
            run,
            seq,
            body,
        }
        .encode()?;
        let digest = self.store.put(&bytes)?;
        if let Some(bus) = bus {
            bus.send_down(agent, &bytes)?;
        }
        self.log.mint(CoordKind::Sent {
            agent: agent.to_vec(),
            message: digest,
            body: tag,
            seq,
        })?;
        self.agent_mut(agent)?.down = seq;
        self.sent += 1;
        Ok(digest)
    }

    /// Takes one up message from `agent`. Returns the digest of the answer
    /// sent, if a proposal was answered.
    pub fn take(
        &mut self,
        bus: &mut dyn CoordinatorBus,
        agent: &[u8],
        message: &[u8],
    ) -> Result<Option<Digest32>, OmError> {
        self.take_inner(Some(bus), agent, message)
    }

    fn take_inner(
        &mut self,
        bus: Option<&mut dyn CoordinatorBus>,
        agent: &[u8],
        bytes: &[u8],
    ) -> Result<Option<Digest32>, OmError> {
        let a = self.agent(agent)?;
        let msg = BusMessage::decode(bytes)?;
        if msg.agent != agent {
            return Err(refuse(
                "an up message names another agent than the one it came from",
                format!("from={}, names={}", name(agent), name(&msg.agent)),
            ));
        }
        if !msg.body.is_up() {
            return Err(refuse(
                "a down message came up the bus",
                format!("agent={}, body={:#04x}", name(agent), msg.body.tag()),
            ));
        }
        let Some(run) = a.run else {
            return Err(refuse(
                "an up message from an agent whose chain the coordinator has not read; read its \
                 open entry first",
                format!("agent={}", name(agent)),
            ));
        };
        if msg.run != run {
            return Err(refuse(
                "an up message names another run than the agent's chain",
                format!(
                    "agent={}, message_run={}, chain_run={run}",
                    name(agent),
                    msg.run
                ),
            ));
        }
        if msg.seq != a.up + 1 {
            return Err(refuse(
                "an up message is not the next of its sequence",
                format!(
                    "agent={}, seq={}, expected={}",
                    name(agent),
                    msg.seq,
                    a.up + 1
                ),
            ));
        }
        let digest = self.store.put(bytes)?;
        self.log.mint(CoordKind::Took {
            agent: agent.to_vec(),
            message: digest,
            body: msg.body.tag(),
            seq: msg.seq,
        })?;
        self.took += 1;
        let a = self.agent_mut(agent)?;
        a.up = msg.seq;
        let proposal = match msg.body {
            BusBody::Done { .. } => {
                a.done = true;
                return Ok(None);
            }
            BusBody::Proposal(p) => p,
            _ => unreachable!("is_up holds only proposals and done"),
        };
        a.grace.redesigned();
        let approach = sha256(&proposal.approach);
        let total = self.history.len() as u64 + 1;
        let found = precedent(
            &self.history,
            &self.closes(),
            agent,
            proposal.goal,
            approach,
        );
        let bound = self.policy.redesign_bound;
        let verdict = if total > u64::from(bound) {
            Some(Verdict::Stop(stop_text(total, bound)))
        } else if matches!(self.answers, Answers::Rule) {
            Some(rule_verdict(found.as_ref()))
        } else {
            let user = render_proposal(agent, digest, &proposal, found.as_ref(), total, bound);
            self.ask(agent, digest, user)?
        };
        self.history.push(ProposalSeen {
            agent: agent.to_vec(),
            message: digest,
            goal: proposal.goal,
            approach,
            number: proposal.number,
        });
        match verdict {
            Some(verdict) => Ok(Some(self.emit(
                bus,
                agent,
                BusBody::Answer {
                    proposal: digest,
                    verdict,
                },
            )?)),
            None => Ok(None),
        }
    }

    /// Asks the model answerer (or reads its recorded answer in replay),
    /// mints `Asked`, and gives the amend, if the reply is usable.
    fn ask(
        &mut self,
        agent: &[u8],
        proposal: Digest32,
        user: Vec<u8>,
    ) -> Result<Option<Verdict>, OmError> {
        let (request, reply): (Digest32, Option<ModelReply>) = match &mut self.answers {
            Answers::Rule => unreachable!("the rule answerer asks no model"),
            Answers::Live(m) => {
                let request = model_request(user, m.sampling);
                let request_digest = self.store.put(&request.encode()?)?;
                match m.port.complete(&request, m.wall_millis) {
                    Ok(reply) => (request_digest, Some(reply)),
                    Err(e) => {
                        self.faults.push(format!(
                            "harness.coord: the model answerer failed for proposal {proposal} \
                             of agent {}: {e}",
                            name(agent)
                        ));
                        (request_digest, None)
                    }
                }
            }
            Answers::Replay(recorded) => {
                let Some(rec) = recorded.get(&proposal).copied() else {
                    return Err(refuse(
                        "the record holds no asked entry for a proposal the model answerer \
                         would ask about",
                        format!("agent={}, proposal={proposal}", name(agent)),
                    ));
                };
                let sampling = match self.store.get(&rec.request)? {
                    Some(bytes) => om_ir::harness_loop::ModelRequest::decode(&bytes)?.sampling,
                    None => {
                        return Err(refuse(
                            "the store does not hold a recorded model request",
                            format!("request={}", rec.request),
                        ))
                    }
                };
                let request = model_request(user, sampling);
                let request_digest = self.store.put(&request.encode()?)?;
                if request_digest != rec.request {
                    return Err(refuse(
                        "replay renders another model request than the recorded one",
                        format!(
                            "proposal={proposal}, recorded={}, rendered={request_digest}",
                            rec.request
                        ),
                    ));
                }
                let reply = match rec.reply {
                    None => None,
                    Some(d) => match self.store.get(&d)? {
                        Some(bytes) => Some(ModelReply::decode(&bytes)?),
                        None => {
                            return Err(refuse(
                                "the store does not hold a recorded model reply",
                                format!("reply={d}"),
                            ))
                        }
                    },
                };
                (request_digest, reply)
            }
        };
        let reply_digest = match &reply {
            Some(r) => Some(self.store.put(&r.encode()?)?),
            None => None,
        };
        self.log.mint(CoordKind::Asked {
            agent: agent.to_vec(),
            proposal,
            request,
            reply: reply_digest,
        })?;
        Ok(match reply.as_ref().map(usable_reply) {
            Some(Ok(text)) => Some(Verdict::Amend(text)),
            Some(Err(why)) => {
                self.faults.push(format!(
                    "harness.coord: {why} (proposal={proposal}, agent={})",
                    name(agent)
                ));
                None
            }
            None => None,
        })
    }

    /// Reads every agent's tap and steps it, then takes every agent's up
    /// messages, agents in name order. The driver of a brigade calls this
    /// between the subagents' steps.
    pub fn pump(&mut self, bus: &mut dyn CoordinatorBus) -> Result<Pumped, OmError> {
        let names: Vec<Vec<u8>> = self.agents.keys().cloned().collect();
        let mut done = Pumped::default();
        for agent in &names {
            let frames = bus.tap(agent)?;
            if !frames.is_empty() {
                done.sent += self.step(bus, agent, &frames)?.len() as u32;
                done.read += 1;
            }
        }
        for agent in &names {
            for message in bus.take_up(agent)? {
                done.took += 1;
                if self.take(bus, agent, &message)?.is_some() {
                    done.sent += 1;
                }
            }
        }
        Ok(done)
    }

    fn mint_close(&mut self) -> Result<(), OmError> {
        self.log.mint(CoordKind::Close {
            sent: self.sent,
            took: self.took,
        })?;
        Ok(())
    }

    /// Mints `Close` and hands back the chain, the store and the faults.
    pub fn close(mut self) -> Result<Closed<S>, OmError> {
        self.mint_close()?;
        Ok(Closed {
            log: self.log,
            store: self.store,
            faults: self.faults,
            sent: self.sent,
            took: self.took,
        })
    }
}

/// A store for replay: it serves what the store holds and accepts a write
/// only of bytes the store already holds under that digest.
struct ReplayStore<'a, S: DeliverableStore + ?Sized> {
    inner: &'a S,
}

impl<S: DeliverableStore + ?Sized> crate::sealed::Sealed for ReplayStore<'_, S> {}

impl<S: DeliverableStore + ?Sized> DeliverableStore for ReplayStore<'_, S> {
    fn put(&mut self, bytes: &[u8]) -> Result<Digest32, OmError> {
        let digest = sha256(bytes);
        match self.inner.get(&digest)? {
            Some(held) if held == bytes => Ok(digest),
            _ => Err(refuse(
                "replay would store bytes the store does not hold",
                format!("digest={digest}, len={}", bytes.len()),
            )),
        }
    }

    fn get(&self, digest: &Digest32) -> Result<Option<Vec<u8>>, OmError> {
        self.inner.get(digest)
    }
}

/// What a replay rebuilt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Replayed {
    pub entries: usize,
    pub head: Digest32,
    pub sent: u32,
    pub took: u32,
}

/// Rebuilds the coordinator's decisions from its chain, its policy, the
/// store and the chains of the agents it read, and refuses the first
/// divergence, naming the entry (module text). `chains` holds each agent's
/// chain at least as far as the coordinator read it; `view` must be the
/// view the coordinator ran with.
pub fn replay_coordinator<S: DeliverableStore + ?Sized>(
    log: &CoordLog,
    policy: &CoordinatorPolicy,
    store: &S,
    chains: &[(&[u8], &LoopLog)],
    view: &dyn InboxView,
) -> Result<Replayed, OmError> {
    let recorded = log.entries();
    let Some(first) = recorded.first() else {
        return Err(refuse("the coordinator chain is empty", "entries=0"));
    };
    let CoordKind::Open {
        agents,
        policy: opened,
    } = &first.body().kind
    else {
        return Err(refuse("entry 0 is not an open entry", "entry=0"));
    };
    let given = sha256(&policy.encode()?);
    if given != *opened {
        return Err(refuse(
            "the policy given is not the one the record opened with",
            format!("entry=0, recorded={opened}, given={given}"),
        ));
    }
    let answers = match policy.answerer {
        AnswererPolicy::Rule => Answers::Rule,
        AnswererPolicy::Model { .. } => Answers::Replay(
            recorded
                .iter()
                .filter_map(|e| match &e.body().kind {
                    CoordKind::Asked {
                        proposal,
                        request,
                        reply,
                        ..
                    } => Some((
                        *proposal,
                        RecordedAsk {
                            request: *request,
                            reply: *reply,
                        },
                    )),
                    _ => None,
                })
                .collect(),
        ),
    };
    let mut frames: BTreeMap<&[u8], (Vec<Vec<u8>>, usize)> = BTreeMap::new();
    for (agent, chain) in chains {
        frames.insert(
            agent,
            (chain.entries().iter().map(tap_frame).collect(), 0usize),
        );
    }
    let mut coord: Coordinator<'_, ReplayStore<'_, S>> = Coordinator::start(
        *policy,
        agents,
        ReplayStore { inner: store },
        Box::new(view),
        answers,
    )
    .map_err(|cause| refuse("entry 0 does not open again", format!("cause=\"{cause}\"")))?;
    compare(log, &coord.log, 0)?;
    let mut i = 1;
    while i < recorded.len() {
        let before = coord.log.len();
        let at =
            |cause: OmError| refuse("replay is refused", format!("entry={i}, cause=\"{cause}\""));
        match &recorded[i].body().kind {
            CoordKind::Read { agent, upto, .. } => {
                let Some((list, pos)) = frames.get_mut(agent.as_slice()) else {
                    return Err(refuse(
                        "the record reads an agent whose chain was not given",
                        format!("entry={i}, agent={}", name(agent)),
                    ));
                };
                let end = usize::try_from(*upto)
                    .ok()
                    .and_then(|u| u.checked_add(1))
                    .filter(|end| *end <= list.len() && *end > *pos)
                    .ok_or_else(|| {
                        refuse(
                            "the record reads further than the chain given, or nothing new",
                            format!(
                                "entry={i}, agent={}, upto={upto}, chain_entries={}, read_so_far={pos}",
                                name(agent),
                                list.len()
                            ),
                        )
                    })?;
                let slice = list[*pos..end].to_vec();
                *pos = end;
                coord.step_inner(None, agent, &slice).map_err(at)?;
            }
            CoordKind::Took { agent, message, .. } => {
                let bytes = store.get(message)?.ok_or_else(|| {
                    refuse(
                        "the store does not hold a message the record took",
                        format!("entry={i}, message={message}"),
                    )
                })?;
                coord.take_inner(None, agent, &bytes).map_err(at)?;
            }
            CoordKind::Close { .. } => coord.mint_close().map_err(at)?,
            other => {
                return Err(refuse(
                    "the record holds an entry the rules did not make at this point",
                    format!("entry={i}, kind={other:?}"),
                ))
            }
        }
        if coord.log.len() == before {
            return Err(refuse(
                "replay made no entry where the record holds one",
                format!("entry={i}"),
            ));
        }
        compare(log, &coord.log, before)?;
        i = coord.log.len();
    }
    Ok(Replayed {
        entries: coord.log.len(),
        head: coord.log.head(),
        sent: coord.sent,
        took: coord.took,
    })
}

/// The entries `from..` of `rebuilt` against the record.
fn compare(record: &CoordLog, rebuilt: &CoordLog, from: usize) -> Result<(), OmError> {
    for (j, made) in rebuilt.entries().iter().enumerate().skip(from) {
        match record.entries().get(j) {
            None => {
                return Err(refuse(
                    "replay makes an entry the record does not hold",
                    format!("entry={j}, made={:?}", made.body().kind),
                ))
            }
            Some(held) if held.digest() != made.digest() => {
                return Err(refuse(
                    "replay diverges from the record",
                    format!(
                        "entry={j}, recorded={:?}, rebuilt={:?}",
                        held.body().kind,
                        made.body().kind
                    ),
                ))
            }
            Some(_) => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::membus::MemBus;
    use super::super::monitor::tests::{open, start, turn, C};
    use super::super::monitor::NoInbox;
    use super::*;
    use crate::agent::ports::{BusPort, ModelError};
    use crate::agent::ModelPort;
    use crate::store::DirStore;
    use om_ir::harness_loop::bus::{Proposal, Signal, Trigger};
    use om_ir::harness_loop::{
        Message, ModelFailureKind, ModelRequest, Sampling, StopReason, Usage,
    };
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::path::PathBuf;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct Dir(PathBuf);

    impl Drop for Dir {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).ok();
        }
    }

    fn store(tag: &str) -> (Dir, DirStore) {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let path =
            std::env::temp_dir().join(format!("om-coord-test-{}-{n}-{tag}", std::process::id()));
        let s = DirStore::open(&path).unwrap();
        (Dir(path), s)
    }

    fn d(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    fn agents() -> Vec<Vec<u8>> {
        vec![b"a".to_vec(), b"b".to_vec()]
    }

    fn loop_log(kinds: Vec<EntryKind>) -> LoopLog {
        let mut log = LoopLog::empty();
        for k in kinds {
            log.mint(k);
        }
        log
    }

    fn frames(
        log: &LoopLog,
        range: impl std::slice::SliceIndex<[LoopReceipt], Output = [LoopReceipt]>,
    ) -> Vec<Vec<u8>> {
        log.entries()[range].iter().map(tap_frame).collect()
    }

    fn opened(plan: u8) -> EntryKind {
        match open() {
            EntryKind::Open { model, window, .. } => EntryKind::Open {
                plan: d(plan),
                model,
                window,
            },
            _ => unreachable!(),
        }
    }

    fn repeats() -> LoopLog {
        loop_log(vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, false), C(1, 1, false), C(1, 1, false)], 10),
        ])
    }

    fn decode_down(bytes: &[u8]) -> BusMessage {
        let m = BusMessage::decode(bytes).unwrap();
        assert!(!m.body.is_up());
        m
    }

    #[test]
    fn a_repeated_call_is_nudged_recorded_and_replayed() {
        let (_dir, s) = store("nudge");
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut a = bus.endpoint(b"a").unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, Box::new(NoInbox), None).unwrap();
        let log_a = repeats();
        let sent = c.step(&mut bus, b"a", &frames(&log_a, 0..)).unwrap();
        assert_eq!(sent.len(), 1);
        let got = a.poll().unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(crate::digest::sha256(&got[0]), sent[0]);
        let m = decode_down(&got[0]);
        assert_eq!((m.agent.as_slice(), m.seq), (b"a".as_slice(), 1));
        assert_eq!(m.run, log_a.entries()[0].digest());
        let BusBody::Nudge {
            signal, evidence, ..
        } = m.body
        else {
            panic!("not a nudge")
        };
        assert_eq!(signal, Signal::RepeatedCall);
        assert_eq!(evidence.len(), 3);
        // Nothing new, nothing sent; the same prefix never nudges twice.
        assert!(c.step(&mut bus, b"a", &[]).unwrap().is_empty());
        let closed = c.close().unwrap();
        assert_eq!((closed.sent, closed.took), (1, 0));
        let kinds: Vec<u8> = closed
            .log
            .entries()
            .iter()
            .map(|e| match e.body().kind {
                CoordKind::Open { .. } => 1,
                CoordKind::Read { .. } => 2,
                CoordKind::Sent { .. } => 3,
                CoordKind::Close { .. } => 5,
                _ => 0,
            })
            .collect();
        assert_eq!(kinds, [1, 2, 3, 5]);
        let log = CoordLog::decode_verified(&closed.log.encode(), closed.log.head()).unwrap();
        let r =
            replay_coordinator(&log, &policy, &closed.store, &[(b"a", &log_a)], &NoInbox).unwrap();
        assert_eq!((r.head, r.sent, r.entries), (log.head(), 1, 4));

        // Another policy: the open's policy digest differs.
        let other = CoordinatorPolicy {
            repeat_count: 4,
            ..policy
        };
        let e = replay_coordinator(&log, &other, &closed.store, &[(b"a", &log_a)], &NoInbox)
            .unwrap_err()
            .to_string();
        assert!(e.contains("entry=0"), "{e}");
        // Another chain: the read's head differs.
        let changed = loop_log(vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, false), C(1, 1, false), C(1, 1, false)], 11),
        ]);
        let e = replay_coordinator(&log, &policy, &closed.store, &[(b"a", &changed)], &NoInbox)
            .unwrap_err()
            .to_string();
        assert!(e.contains("entry=1") && e.contains("diverges"), "{e}");
        // No chain given for a read.
        let e = replay_coordinator(&log, &policy, &closed.store, &[], &NoInbox)
            .unwrap_err()
            .to_string();
        assert!(e.contains("entry=1"), "{e}");
    }

    /// The test's view of a taken-in message: a `Served` entry whose
    /// request id is 0xC0DE names, by its attempt (from 1), a digest in the
    /// list.
    /// It stands in for packet COORD-1's `Inbox` entry through the same
    /// hook a real view uses.
    #[derive(Clone)]
    struct Listed(Rc<RefCell<Vec<Digest32>>>);

    impl InboxView for Listed {
        fn taken_in(&self, entry: &EntryKind) -> Option<Digest32> {
            match entry {
                EntryKind::Served {
                    attempt,
                    request_id: 0xC0DE,
                    ..
                } => self.0.borrow().get(*attempt as usize - 1).copied(),
                _ => None,
            }
        }
    }

    fn taken(index: u32) -> EntryKind {
        EntryKind::Served {
            turn: 2,
            attempt: index,
            request_id: 0xC0DE,
        }
    }

    #[test]
    fn a_nudge_taken_in_and_ignored_becomes_an_order_and_replays() {
        let (_dir, s) = store("order");
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut a = bus.endpoint(b"a").unwrap();
        let list = Listed(Rc::new(RefCell::new(Vec::new())));
        let mut c = Coordinator::open(policy, &agents(), s, Box::new(list.clone()), None).unwrap();
        let first = repeats();
        let nudge = c.step(&mut bus, b"a", &frames(&first, 0..)).unwrap()[0];
        list.0.borrow_mut().push(nudge);
        let mut kinds = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, false), C(1, 1, false), C(1, 1, false)], 10),
            start(2),
            taken(1),
            turn(2, &[C(1, 1, false)], 20),
        ];
        let second = loop_log(kinds.clone());
        let sent = c.step(&mut bus, b"a", &frames(&second, 3..)).unwrap();
        assert_eq!(sent.len(), 1);
        let got = a.poll().unwrap();
        let order = decode_down(&got[1]);
        assert_eq!(order.seq, 2);
        let BusBody::Order {
            signal, nudge: n, ..
        } = order.body
        else {
            panic!("not an order")
        };
        assert_eq!((signal, n), (Signal::RepeatedCall, nudge));
        // After the order, quiet.
        kinds.push(start(3));
        kinds.push(turn(3, &[C(1, 1, false)], 30));
        let third = loop_log(kinds);
        assert!(c
            .step(&mut bus, b"a", &frames(&third, 6..))
            .unwrap()
            .is_empty());
        let closed = c.close().unwrap();
        replay_coordinator(
            &closed.log,
            &policy,
            &closed.store,
            &[(b"a", &third)],
            &list,
        )
        .unwrap();
        // The same record replayed with no view of taken-in messages: the
        // order is a decision the rules would not make.
        let e = replay_coordinator(
            &closed.log,
            &policy,
            &closed.store,
            &[(b"a", &third)],
            &NoInbox,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("entry=4"), "{e}");
    }

    fn proposal(goal: u8, number: u32, approach: &str) -> Proposal {
        Proposal {
            goal: d(goal),
            number,
            trigger: Trigger::StallLimit { stalled: 2 },
            tried: vec![(1, d(40))],
            findings: vec![d(41)],
            failed_calls: vec![],
            known: vec![],
            why: b"the gate keeps failing on the same test".to_vec(),
            approach: approach.as_bytes().to_vec(),
            research: None,
            hypothesis: None,
            ask: None,
        }
    }

    fn up(agent: &[u8], run: Digest32, seq: u32, body: BusBody) -> Vec<u8> {
        BusMessage {
            agent: agent.to_vec(),
            run,
            seq,
            body,
        }
        .encode()
        .unwrap()
    }

    fn verdict_of(bytes: &[u8], expected_proposal: Digest32) -> Verdict {
        match decode_down(bytes).body {
            BusBody::Answer { proposal, verdict } => {
                assert_eq!(proposal, expected_proposal);
                verdict
            }
            other => panic!("not an answer: {other:?}"),
        }
    }

    #[test]
    fn the_rule_answerer_approves_amends_on_precedent_and_stops_past_the_bound() {
        let (_dir, s) = store("rule");
        let policy = CoordinatorPolicy::with_defaults(3);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut ea = bus.endpoint(b"a").unwrap();
        let mut eb = bus.endpoint(b"b").unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, Box::new(NoInbox), None).unwrap();
        let la = loop_log(vec![opened(1)]);
        let lb = loop_log(vec![opened(2)]);
        c.step(&mut bus, b"a", &frames(&la, 0..)).unwrap();
        c.step(&mut bus, b"b", &frames(&lb, 0..)).unwrap();
        let (ra, rb) = (la.entries()[0].digest(), lb.entries()[0].digest());

        let p1 = up(
            b"a",
            ra,
            1,
            BusBody::Proposal(Box::new(proposal(9, 1, "approach X"))),
        );
        let d1 = crate::digest::sha256(&p1);
        assert!(c.take(&mut bus, b"a", &p1).unwrap().is_some());
        assert_eq!(verdict_of(&ea.poll().unwrap()[0], d1), Verdict::Approve);

        // b proposes X before a has failed with it: approved.
        let q1 = up(
            b"b",
            rb,
            1,
            BusBody::Proposal(Box::new(proposal(9, 1, "approach X"))),
        );
        c.take(&mut bus, b"b", &q1).unwrap();
        assert_eq!(
            verdict_of(&eb.poll().unwrap()[0], crate::digest::sha256(&q1)),
            Verdict::Approve
        );

        // a redesigns again: a failed with X. b's X again (another number)
        // is amended, naming a's proposal and its redesign.
        let p2 = up(
            b"a",
            ra,
            2,
            BusBody::Proposal(Box::new(proposal(9, 2, "approach Y"))),
        );
        let d2 = crate::digest::sha256(&p2);
        c.take(&mut bus, b"a", &p2).unwrap();
        assert_eq!(verdict_of(&ea.poll().unwrap()[0], d2), Verdict::Approve);
        let q2 = up(
            b"b",
            rb,
            2,
            BusBody::Proposal(Box::new(proposal(9, 2, "approach X"))),
        );
        c.take(&mut bus, b"b", &q2).unwrap();
        // That was the fourth redesign of the brigade, past the bound of 3.
        let Verdict::Stop(text) = verdict_of(&eb.poll().unwrap()[0], crate::digest::sha256(&q2))
        else {
            panic!("not a stop")
        };
        assert!(String::from_utf8(text).unwrap().contains("4 redesigns"));
        assert_eq!(c.proposals().len(), 4);

        let a_done = up(
            b"a",
            ra,
            3,
            BusBody::Done {
                head: d(77),
                entries: 9,
            },
        );
        assert_eq!(c.take(&mut bus, b"a", &a_done).unwrap(), None);
        let closed = c.close().unwrap();
        assert_eq!((closed.sent, closed.took), (4, 5));
        replay_coordinator(
            &closed.log,
            &policy,
            &closed.store,
            &[(b"a", &la), (b"b", &lb)],
            &NoInbox,
        )
        .unwrap();
    }

    #[test]
    fn an_amend_names_the_failed_precedent() {
        let (_dir, s) = store("amend");
        let policy = CoordinatorPolicy::with_defaults(8);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut eb = bus.endpoint(b"b").unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, Box::new(NoInbox), None).unwrap();
        let la = loop_log(vec![opened(1)]);
        let lb = loop_log(vec![opened(2)]);
        c.step(&mut bus, b"a", &frames(&la, 0..)).unwrap();
        c.step(&mut bus, b"b", &frames(&lb, 0..)).unwrap();
        let (ra, rb) = (la.entries()[0].digest(), lb.entries()[0].digest());
        let p1 = up(
            b"a",
            ra,
            1,
            BusBody::Proposal(Box::new(proposal(9, 1, "approach X"))),
        );
        let p2 = up(
            b"a",
            ra,
            2,
            BusBody::Proposal(Box::new(proposal(9, 2, "approach Y"))),
        );
        c.take(&mut bus, b"a", &p1).unwrap();
        c.take(&mut bus, b"a", &p2).unwrap();
        let q = up(
            b"b",
            rb,
            1,
            BusBody::Proposal(Box::new(proposal(9, 1, "approach X"))),
        );
        c.take(&mut bus, b"b", &q).unwrap();
        let Verdict::Amend(text) = verdict_of(&eb.poll().unwrap()[0], crate::digest::sha256(&q))
        else {
            panic!("not an amend")
        };
        let text = String::from_utf8(text).unwrap();
        assert!(text.contains("agent a"), "{text}");
        assert!(
            text.contains(&crate::digest::sha256(&p1).to_string()),
            "{text}"
        );
        assert!(
            text.contains(&crate::digest::sha256(&p2).to_string()),
            "{text}"
        );
    }

    #[test]
    fn up_messages_out_of_their_rules_are_refused_naming_why() {
        let (_dir, s) = store("refuse");
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, Box::new(NoInbox), None).unwrap();
        let la = loop_log(vec![opened(1)]);
        let ra = la.entries()[0].digest();
        let p = |seq, run| {
            up(
                b"a",
                run,
                seq,
                BusBody::Proposal(Box::new(proposal(9, 1, "X"))),
            )
        };
        // Before the chain is read.
        let e = c.take(&mut bus, b"a", &p(1, ra)).unwrap_err().to_string();
        assert!(e.contains("has not read"), "{e}");
        c.step(&mut bus, b"a", &frames(&la, 0..)).unwrap();
        for (bytes, from, words) in [
            (p(2, ra), b"a".as_slice(), "not the next"),
            (p(1, d(3)), b"a".as_slice(), "another run"),
            (p(1, ra), b"b".as_slice(), "another agent"),
            (p(1, ra), b"z".as_slice(), "does not watch"),
            (
                up(b"a", ra, 1, BusBody::Cancel),
                b"a".as_slice(),
                "down message came up",
            ),
        ] {
            let e = c.take(&mut bus, from, &bytes).unwrap_err().to_string();
            assert!(e.contains(words), "{words}: {e}");
        }
        assert!(c.take(&mut bus, b"a", b"not a message").is_err());
        // None of those was taken: the next is still 1.
        assert!(c.take(&mut bus, b"a", &p(1, ra)).unwrap().is_some());
    }

    #[test]
    fn tap_frames_that_do_not_continue_the_chain_are_refused() {
        let (_dir, s) = store("tap");
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, Box::new(NoInbox), None).unwrap();
        let log = repeats();
        let all = frames(&log, 0..);
        // Not from the open.
        let e = c.step(&mut bus, b"a", &all[1..]).unwrap_err().to_string();
        assert!(e.contains("does not continue"), "{e}");
        // A gap.
        let e = c
            .step(&mut bus, b"a", &[all[0].clone(), all[2].clone()])
            .unwrap_err()
            .to_string();
        assert!(e.contains("does not continue"), "{e}");
        // A flipped byte.
        let mut bad = all[0].clone();
        bad[10] ^= 1;
        let e = c.step(&mut bus, b"a", &[bad]).unwrap_err().to_string();
        assert!(e.contains("digest"), "{e}");
        // A cut frame.
        let e = c
            .step(&mut bus, b"a", &[all[0][..20].to_vec()])
            .unwrap_err()
            .to_string();
        assert!(e.contains("length"), "{e}");
        // Nothing was read by any of those: the whole chain still reads.
        assert_eq!(c.log().len(), 1);
        assert_eq!(c.step(&mut bus, b"a", &all).unwrap().len(), 1);
    }

    #[test]
    fn a_brigade_must_name_agents_once() {
        let policy = CoordinatorPolicy::with_defaults(4);
        for names in [
            vec![],
            vec![b"a".to_vec(), b"a".to_vec()],
            vec![b"a b".to_vec()],
        ] {
            let (_dir, s) = store("names");
            assert!(Coordinator::open(policy, &names, s, Box::new(NoInbox), None).is_err());
        }
    }

    /// A hand-built protocol case for the model port: typed replies written
    /// in the test, served in order. It is not a model; it drives the model
    /// answerer through its cases (an amend, a failed call, a cut reply).
    struct HandBuilt {
        identity: Digest32,
        script: VecDeque<Result<ModelReply, ModelError>>,
        requests: Vec<ModelRequest>,
    }

    impl ModelPort for HandBuilt {
        fn identity(&self) -> Digest32 {
            self.identity
        }

        fn context_window(&self) -> Option<u32> {
            Some(8192)
        }

        fn complete(
            &mut self,
            request: &ModelRequest,
            _wall_millis: u64,
        ) -> Result<ModelReply, ModelError> {
            self.requests.push(request.clone());
            self.script
                .pop_front()
                .expect("the hand-built case has no reply left")
        }
    }

    fn said(text: &str, truncated: bool) -> ModelReply {
        ModelReply {
            text: text.as_bytes().to_vec(),
            calls: vec![],
            stop: if truncated {
                StopReason::Length
            } else {
                StopReason::Stop
            },
            truncated,
            usage: Usage {
                prompt_tokens: 100,
                completion_tokens: 20,
            },
            raw: vec![],
            reasoning: None,
        }
    }

    fn sampling() -> Sampling {
        Sampling {
            temperature_milli: 0,
            top_p_milli: 1000,
            max_output_tokens: 256,
            seed: Some(3),
        }
    }

    #[test]
    fn the_model_answerer_amends_records_and_replays_with_no_model() {
        let (_dir, s) = store("model");
        let policy = CoordinatorPolicy {
            answerer: AnswererPolicy::Model { identity: d(7) },
            ..CoordinatorPolicy::with_defaults(8)
        };
        let mut model = HandBuilt {
            identity: d(7),
            script: VecDeque::from(vec![
                Ok(said("Check the empty input first.", false)),
                Err(ModelError::new(
                    ModelFailureKind::TimedOut,
                    "no answer in time",
                )),
                Ok(said("cut", true)),
            ]),
            requests: vec![],
        };
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut ea = bus.endpoint(b"a").unwrap();
        let la = loop_log(vec![opened(1)]);
        let ra = la.entries()[0].digest();
        let closed = {
            let answerer = ModelAnswerer::new(&mut model, sampling(), 5_000);
            let mut c =
                Coordinator::open(policy, &agents(), s, Box::new(NoInbox), Some(answerer)).unwrap();
            c.step(&mut bus, b"a", &frames(&la, 0..)).unwrap();
            let p1 = up(
                b"a",
                ra,
                1,
                BusBody::Proposal(Box::new(proposal(9, 1, "X"))),
            );
            assert!(c.take(&mut bus, b"a", &p1).unwrap().is_some());
            let p2 = up(
                b"a",
                ra,
                2,
                BusBody::Proposal(Box::new(proposal(9, 2, "Y"))),
            );
            assert!(c.take(&mut bus, b"a", &p2).unwrap().is_none());
            let p3 = up(
                b"a",
                ra,
                3,
                BusBody::Proposal(Box::new(proposal(9, 3, "Z"))),
            );
            assert!(c.take(&mut bus, b"a", &p3).unwrap().is_none());
            assert_eq!(c.faults().len(), 2);
            assert!(
                c.faults()[0].contains("no answer in time"),
                "{:?}",
                c.faults()
            );
            assert!(c.faults()[1].contains("output limit"), "{:?}", c.faults());
            let got = ea.poll().unwrap();
            assert_eq!(got.len(), 1);
            assert_eq!(
                verdict_of(&got[0], crate::digest::sha256(&p1)),
                Verdict::Amend(b"Check the empty input first.".to_vec())
            );
            c.close().unwrap()
        };
        assert_eq!(model.requests.len(), 3);
        let user = match &model.requests[0].messages[1] {
            Message::User(t) => String::from_utf8(t.clone()).unwrap(),
            other => panic!("{other:?}"),
        };
        assert!(
            user.contains("agent: a") && user.contains("the new approach"),
            "{user}"
        );
        let asked: Vec<Option<Digest32>> = closed
            .log
            .entries()
            .iter()
            .filter_map(|e| match &e.body().kind {
                CoordKind::Asked { reply, .. } => Some(*reply),
                _ => None,
            })
            .collect();
        assert_eq!(asked.len(), 3);
        assert!(asked[0].is_some() && asked[1].is_none() && asked[2].is_some());
        // Replay asks no model: none is given.
        replay_coordinator(
            &closed.log,
            &policy,
            &closed.store,
            &[(b"a", &la)],
            &NoInbox,
        )
        .unwrap();
    }

    #[test]
    fn the_model_answerer_is_given_exactly_when_the_policy_names_one() {
        let model_policy = CoordinatorPolicy {
            answerer: AnswererPolicy::Model { identity: d(7) },
            ..CoordinatorPolicy::with_defaults(8)
        };
        let mut wrong = HandBuilt {
            identity: d(8),
            script: VecDeque::new(),
            requests: vec![],
        };
        let (_d1, s1) = store("m1");
        let e = Coordinator::open(
            model_policy,
            &agents(),
            s1,
            Box::new(NoInbox),
            Some(ModelAnswerer::new(&mut wrong, sampling(), 1)),
        )
        .err()
        .unwrap()
        .to_string();
        assert!(e.contains("identity"), "{e}");
        let (_d2, s2) = store("m2");
        assert!(Coordinator::open(model_policy, &agents(), s2, Box::new(NoInbox), None).is_err());
        let (_d3, s3) = store("m3");
        assert!(Coordinator::open(
            CoordinatorPolicy::with_defaults(8),
            &agents(),
            s3,
            Box::new(NoInbox),
            Some(ModelAnswerer::new(&mut wrong, sampling(), 1)),
        )
        .is_err());
    }

    #[test]
    fn a_closed_or_done_agent_is_not_nudged() {
        let (_dir, s) = store("quiet");
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, Box::new(NoInbox), None).unwrap();
        let log = loop_log(vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, false), C(1, 1, false), C(1, 1, false)], 10),
            EntryKind::Close {
                outcome: om_ir::harness_loop::LoopOutcome::Stalled,
                turns: 1,
                tool_calls: 3,
                tokens: 10,
                summary: None,
            },
        ]);
        assert!(c
            .step(&mut bus, b"a", &frames(&log, 0..))
            .unwrap()
            .is_empty());
        // A chain that goes on after its close is refused.
        let mut longer = log.clone();
        longer.mint(start(2));
        let e = c
            .step(&mut bus, b"a", &frames(&longer, 4..))
            .unwrap_err()
            .to_string();
        assert!(e.contains("after its close"), "{e}");
        // An agent that sent done is read and never nudged.
        let lb = repeats();
        c.step(&mut bus, b"b", &frames(&lb, 0..1)).unwrap();
        let done = up(
            b"b",
            lb.entries()[0].digest(),
            1,
            BusBody::Done {
                head: d(5),
                entries: 3,
            },
        );
        c.take(&mut bus, b"b", &done).unwrap();
        assert!(c
            .step(&mut bus, b"b", &frames(&lb, 1..3))
            .unwrap()
            .is_empty());
        assert!(bus.endpoint(b"b").unwrap().poll().unwrap().is_empty());
    }
}
