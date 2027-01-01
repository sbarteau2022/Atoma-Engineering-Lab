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
//!   the grace answers: each message is encoded, stored by digest, named by
//!   a `Sent` entry (on disk first when journaled), and then sent down the
//!   bus at its place. Nothing is sent to an agent
//!   whose chain is closed or that sent `Done`.
//! - [`Coordinator::take`] takes one up message: it must name this agent and
//!   its run, be the next of its sequence and go up. It is stored and a
//!   `Took` entry names it. A proposal starts the agent's signals over, then
//!   is answered (an `Asked` entry first under the model answerer) and the
//!   answer is sent like a nudge. Under the seat answerer no answer is sent
//!   unless the redesign bound is passed. `Done` marks the agent done.
//! - [`Coordinator::seat`] takes one act of the seat: a `Seat` entry names
//!   it and the message it causes is sent, or a `SeatRefused` entry says why
//!   not (packet EDGE-4).
//! - [`Coordinator::govern`] (packet GOV-5) has a regulator's verdict on
//!   each of the monitor's nudges minted as a `Governed` entry before the
//!   `Sent`.
//! - [`Coordinator::pump`] drives `step`, `take` and `seat` over the bus.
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
//! `upto`), what each `Accept` accepted and each `Took` took (the message
//! bytes from the store) and each `Seat` or `SeatRefused` entry's act, never
//! sends anything, and compares every entry it mints with the recorded one.
//! A `Governed` entry is answered from the record, with no regulator.
//! A model answer is read from the store under the recorded `Asked` entry;
//! the request is rendered again and its digest must be the recorded one.
//! Every byte the replay would store must already be in the store, equal.
//! The first difference is refused, naming the entry.
//!
//! # Epochs of concurrent arrivals (finding H-02, 2026-12-23)
//!
//! [`Coordinator::pump`] collects every agent's up messages, stores them
//! and mints one `Accept` entry naming them all, agents in name order: an
//! epoch. It then takes them in that order. Each decision of the epoch (the
//! precedent and the redesign count) reads only the proposals of earlier
//! epochs and the closes read before it, and the count is the earlier total
//! plus the whole epoch's proposals. So whether an agent's name sorts first
//! changes the order of the entries, never a verdict: two proposals that
//! arrive in one pump are concurrent, and neither is the other's precedent.
//! When several earlier proposals qualify as a precedent, the one of the
//! earliest epoch, then the smallest message digest, is named. An epoch is
//! one operation: nothing is read, accepted or closed, and no seat act is
//! taken, until its messages are taken, a verified chain refuses any other order, replay refuses a
//! record that ends inside one, and recovery finishes it. A chain with no
//! `Accept` entry (made before this, or by [`Coordinator::take`] alone)
//! treats each take as its own epoch, which is the rule it was made under,
//! and replays unchanged.
//!
//! # Delivery and recovery (findings H-01 and H-03, 2026-12-23)
//!
//! A down message passes through these states, each one a fact on disk:
//!
//! 1. **Prepared**: encoded and stored by digest in the store (synced).
//! 2. **Persisted**: its `Sent` entry is in the chain's journal (appended
//!    and synced, [`super::log::Journal`]) before any byte goes down.
//! 3. **Delivered**: the file of its place is in the agent's down queue
//!    (the bus delivers by place, so a second send of a delivered message is
//!    [`Delivery::AlreadyThere`], never a second message).
//! 4. **Acknowledged**: the agent's own chain holds an `Inbox` entry naming
//!    the message's digest and place.
//! 5. **Reconciled**: a recovery checked the place of every persisted
//!    message and sent again each that was not delivered.
//!
//! An up message is stored before its `Took` entry is persisted, and the
//! whole decision that follows it (the precedent, an `Asked` entry, the
//! answer's `Sent`) is a function of the chain so far, the store and the
//! agents' chains. So when a journaled coordinator dies, nothing it did
//! lives only in memory: [`Coordinator::recover`] reads the journal (a torn
//! last frame dropped), rebuilds every decision as replay does, checks each
//! entry it mints against the one on disk, lets the last operation the dead
//! process began run to its end (its new entries journaled), and
//! [`Coordinator::reconcile`] then sends at its place every persisted
//! message whose place is empty. A model answer recorded under `Asked` is
//! read back, never asked again; a proposal whose `Asked` entry never
//! reached the disk is asked again (at most one model call more per crash,
//! and nothing that call said was acted on). [`Coordinator::delivery`] says
//! which state each message reached.
//!
//! # An agent that is lost (2026-12-25)
//!
//! All an agent writes, and its folder, are untrusted. What is wrong with
//! them (a tap that is no run's chain, a message out of its rules, a down
//! queue that takes no message) ends the watch over that agent alone, and a
//! `Lost` entry says so and why, right after the operation it was found in.
//! From then on nothing of that agent is read or taken. A record made before
//! that day has no such entry and replays as it did.
//!
//! Of every tap, lost or not, the record needs what the last `Read` entry
//! names ([`super::spool::read_recorded_tap`]); what lies behind is no
//! part of it. Replay cannot do without that part: it proves the decisions.
//! Recovery can. It takes an agent whose part is gone or changed as the
//! journal and the store have it, makes it lost, and goes on for the others.
//! One case is refused by the agent's name: a journal that ends between a
//! `Governed` entry and its nudge's `Sent`, since only the tap says what the
//! nudge was.
//!
//! What is good before a fault is taken, with one limit: a message waits for
//! its agent's tap to be read to the end, so where the tap is broken behind
//! what a waiting message rests on, that message goes with the agent.
//!
//! What the coordinator is itself short of loses nobody ([`Fault::Ours`]).
//! The bus is asked again for 10 s; the store and the journal are not, and
//! end the run at once with their own error, to be recovered. A recovery
//! that cannot read a tap ([`patiently`]) is refused before it has written:
//! a device that fails for ever under one agent's tap keeps the whole record
//! from being recovered until that file can be read or is taken away.
//!
//! What a recovery cannot know: whether an agent read a message it has not
//! yet acknowledged in its chain. That message is Delivered, and stays so.

use super::answer::{
    model_request, precedent, render_proposal, rule_verdict, stop_text, usable_reply, ClosedRun,
    ModelAnswerer, ProposalSeen,
};
use super::log::{CoordLog, Journal, JournalRead};
use super::monitor::{fired, nudge_text, ChainReader, Grace, Planned};
use super::seat::{SeatAct, SeatKind};
use om_harness::agent::{
    ChainOrder, LoopLog, LoopOption, LoopReceipt, RegulatorPort, MAX_ENTRY_BYTES,
};
use om_harness::digest::sha256;
use om_harness::ir::harness_loop::bus::{
    AnswererPolicy, BusBody, BusMessage, CallAt, CoordKind, CoordinatorPolicy, SeatRefusal, Signal,
    Verdict, MAX_AGENTS,
};
use om_harness::ir::harness_loop::{
    EntryKind, LoopEntryBody, LoopPoint, ModelReply, ENTRY_MAGIC, REPORT_BYTES_PER_TOKEN,
};
use om_harness::store::{DeliverableStore, ReplayStore};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// The most messages one epoch takes: with the longest names (64 bytes) their
/// `Accept` entry is 50 KB, within what an entry may hold
/// ([`super::log::MAX_COORD_ENTRY_BYTES`]). More are taken in further epochs.
const EPOCH_MEMBERS: usize = 512;

/// What a bus hands over of one agent at once: this many entries of its tap
/// or bytes of them (and the frame that reaches it), and this many messages.
/// [`Coordinator::pump`] takes a tap's entries at most twice and then turns
/// to the next agent, so an agent that never stops writing holds up the
/// others for no longer than that.
pub const LOOK_FRAMES: usize = 512;
pub const LOOK_BYTES: u64 = 512 * 1024;
pub const LOOK_MESSAGES: usize = 16;
/// How long looks may fail one after another by [`Fault::Ours`] before the
/// run ends, and what [`Coordinator::pump_rest`] waits between two.
const PATIENCE: Duration = Duration::from_secs(10);
const RETRY_STEP: Duration = Duration::from_millis(10);

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.coord: {what} ({detail})"))
}

fn name(agent: &[u8]) -> String {
    String::from_utf8_lossy(agent).into_owned()
}

/// How a down message reached its agent's queue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Delivery {
    /// The message was written at its place now.
    Written,
    /// Its place already held these bytes: it was delivered before.
    AlreadyThere,
    /// The agent's queue does not take it, and why. That is the agent's
    /// fault, or its folder's, and never ends the watch over the others.
    Undeliverable(String),
    /// It could not be written now, and why: [`Fault::Ours`].
    NotNow(String),
}

/// Why a bus did not hand over what was asked of it.
#[derive(Debug)]
pub enum Fault {
    /// What the agent wrote, or its folder, is wrong: the agent is lost.
    Theirs(OmError),
    /// This process or its machine was short of something (`EMFILE`,
    /// `ENFILE`, `ENOSPC`, `ENOMEM`) or a device failed (`EIO`). It says
    /// nothing of the agent. Nothing was taken: the next look asks again.
    Ours(OmError),
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Fault::Theirs(e) | Fault::Ours(e)) = self;
        e.fmt(f)
    }
}

impl From<OmError> for Fault {
    fn from(e: OmError) -> Fault {
        Fault::Theirs(e)
    }
}

/// How the words begin of a [`Fault::Ours`] that was made an error.
pub const FELL_SHORT: &str = "this process could not look, which says nothing of what is there: ";

impl From<Fault> for OmError {
    fn from(f: Fault) -> OmError {
        match f {
            Fault::Theirs(e) => e,
            Fault::Ours(e) => OmError::Refused(format!("{FELL_SHORT}{e}")),
        }
    }
}

/// Asks again while the answer is [`Fault::Ours`], for as long as looks may
/// fail: for a caller that would take what it cannot see for gone.
pub fn patiently<T>(mut ask: impl FnMut() -> Result<T, Fault>) -> Result<T, Fault> {
    let since = Instant::now();
    loop {
        match ask() {
            Err(Fault::Ours(_)) if since.elapsed() < PATIENCE => std::thread::sleep(RETRY_STEP),
            answer => return answer,
        }
    }
}

/// The coordinator's side of a bus: it sends down to an agent, takes the
/// agent's up messages and reads the agent's tap (its newly sealed chain
/// entries). Each answers in arrival order and never twice, and a bus others
/// write while it is read hands over at most a share at once ([`LOOK_FRAMES`],
/// [`LOOK_MESSAGES`]) and keeps the rest: an empty tap is one read to its end.
/// An error of `take_up` and `tap` says whose it is ([`Fault`]); one of
/// `send_down` is the bus's own and ends the run.
///
/// `send_down` delivers message `seq` at place `seq` of the agent's down
/// queue: a place that already holds the same bytes answers
/// [`Delivery::AlreadyThere`] and changes nothing; a place held by other
/// bytes, or past the next, is refused (module text, "Delivery and
/// recovery").
pub trait CoordinatorBus {
    /// Delivers `message` at place `seq`, from 1.
    fn send_down(&mut self, agent: &[u8], seq: u32, message: &[u8]) -> Result<Delivery, OmError>;
    /// The new up messages, each an encoded `BusMessage`.
    fn take_up(&mut self, agent: &[u8]) -> Result<Vec<Vec<u8>>, Fault>;
    /// The new tap frames ([`tap_frame`]).
    fn tap(&mut self, agent: &[u8]) -> Result<Vec<Vec<u8>>, Fault>;
    /// Packet EDGE-4: the seat queue's new acts, in order, each once. Asked
    /// only by a coordinator whose policy has the seat on.
    fn take_seat(&mut self) -> Result<Vec<Vec<u8>>, Fault>;
    /// The agents are done: what is written from now on is not handed over
    /// ([`Coordinator::pump_rest`]). Nothing to do for a bus no other process
    /// writes. Asked again after an error.
    fn no_more(&mut self) -> Result<(), Fault> {
        Ok(())
    }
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
    if len > MAX_ENTRY_BYTES {
        return Err(refuse(
            "a tap frame's length is longer than any entry",
            format!("len={len}, max={MAX_ENTRY_BYTES}"),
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

/// A waiting plan-first proposal in the coordinator's tranche queue (PLAN-1).
#[derive(Clone, Copy)]
struct WaitingGrant {
    proposal: Digest32,
    tranche: u64,
    order: u64,
}

struct Agent {
    /// The entries of its chain read so far, and what they say.
    read: u64,
    order: ChainOrder,
    chain: ChainReader,
    /// Up messages handed over and not looked at yet: its tap was not read
    /// to its end since.
    waiting: Vec<Vec<u8>>,
    /// Down messages of the chain that could not be written yet, in order.
    unsent: VecDeque<(u32, Vec<u8>)>,
    /// In recovery: what was read of its tap is gone, and only the journal
    /// says what followed from it ([`Coordinator::adopt`]).
    unseen: bool,
    /// Something of this agent's own was wrong: it is not looked at any
    /// more, and the others are.
    lost: bool,
    /// What was wrong, until the entry that says so can be made.
    wrong: Option<String>,
    head: Digest32,
    run: Option<Digest32>,
    grace: Grace,
    down: u32,
    up: u32,
    done: bool,
    closed: Option<ClosedRun>,
    /// Packet EDGE-4: the nudges sent to this agent, the monitor's and the
    /// seat's (a seat order must follow one), and its proposals taken in and not yet answered (a seat
    /// answer must answer one).
    nudges: Vec<Digest32>,
    open_proposals: Vec<Digest32>,
    /// PLAN-1: approvals granted, waiting proposal, and queue stop flag.
    approvals: u32,
    waiting_grant: Option<WaitingGrant>,
    stopped_by_queue: bool,
}

impl Agent {
    fn is_open_for_queue(&self) -> bool {
        !self.done && !self.lost && self.closed.is_none() && !self.stopped_by_queue
    }

    fn new() -> Agent {
        Agent {
            read: 0,
            order: ChainOrder::default(),
            chain: ChainReader::default(),
            waiting: Vec::new(),
            unsent: VecDeque::new(),
            unseen: false,
            lost: false,
            wrong: None,
            head: Digest32::ZERO,
            run: None,
            grace: Grace::default(),
            down: 0,
            up: 0,
            done: false,
            closed: None,
            nudges: Vec::new(),
            open_proposals: Vec::new(),
            approvals: 0,
            waiting_grant: None,
            stopped_by_queue: false,
        }
    }
}

/// Entries that continue an agent's chain, and its order after them.
struct Checked {
    read: Vec<(LoopEntryBody, Digest32)>,
    order: ChainOrder,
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
    /// Replay: every answer is a recorded one.
    Replay,
    /// Packet EDGE-4: the person on the seat answers; the coordinator sends
    /// no answer of its own below the redesign bound.
    Seat,
}

/// Where an agent's bus reading stands, by its chain: the agent's chain
/// entries read, the up messages taken, and whether it is lost.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BusPosition {
    pub agent: Vec<u8>,
    /// The entries of the agent's chain read so far.
    pub tap_read: u64,
    /// The sequence number of the last up message taken; 0 for none.
    pub up_taken: u32,
    pub lost: bool,
}

/// What [`Coordinator::recover`] found and did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Recovery {
    /// The whole entries the journal held.
    pub entries_on_disk: usize,
    /// The bytes of a torn last frame dropped from it.
    pub torn_bytes: usize,
    /// The file beside the journal that holds them.
    pub torn_kept: Option<PathBuf>,
    /// The journal held no whole header: the coordinator began again.
    pub began_again: bool,
    /// The entries minted to finish the operation the dead process began.
    pub completed: usize,
    /// Model calls made again for a proposal whose `Asked` entry never
    /// reached the disk.
    pub asked_again: u32,
}

/// Whether message `seq` of digest `message` is at its place in the
/// agent's down queue ([`Coordinator::delivery`]).
pub type IsDelivered<'a> = dyn FnMut(&[u8], u32, Digest32) -> Result<bool, OmError> + 'a;

/// What [`Coordinator::reconcile`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reconciled {
    /// Persisted messages whose place was empty: sent now.
    pub sent_again: u32,
    /// Persisted messages already at their place.
    pub already_there: u32,
}

/// The state a down message reached (module text, "Delivery and recovery").
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DeliveryState {
    /// The chain holds its `Sent` entry; it was not found at its place.
    Persisted,
    /// It is at its place; the agent's chain does not name it yet.
    Delivered,
    /// An `Inbox` entry of the agent's chain names it.
    Acknowledged,
}

/// One down message of the chain and the state it reached.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MessageState {
    pub agent: Vec<u8>,
    /// Its place in the agent's down queue, from 1.
    pub seq: u32,
    pub message: Digest32,
    pub state: DeliveryState,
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
    /// Seat acts taken (packet EDGE-4).
    pub seat: u32,
}

/// What a closed coordinator hands back.
#[derive(Debug)]
pub struct Closed<S> {
    pub log: CoordLog,
    pub store: S,
    /// The words of every model answerer failure, beside the chain.
    pub faults: Vec<String>,
    /// Down messages sent, as the `Close` entry counts them.
    pub sent: u32,
    /// Up messages taken, as the `Close` entry counts them.
    pub took: u32,
}

/// The coordinator of a brigade. Owns its store; borrows a model port only
/// under the model answerer, and a regulator only when governed.
/// Single-threaded.
pub struct Coordinator<'m, S: DeliverableStore> {
    policy: CoordinatorPolicy,
    store: S,
    log: CoordLog,
    /// Each entry is appended here as it is minted, when journaled.
    journal: Option<Journal>,
    /// In recovery: the chain on disk, which each entry minted at its
    /// index must equal.
    expect: Option<CoordLog>,
    /// Model answers recorded in a chain, by proposal (replay, recovery).
    recorded: BTreeMap<Digest32, RecordedAsk>,
    /// Model calls made in recovery for proposals with no recorded answer.
    asked_again: u32,
    answers: Answers<'m>,
    agents: BTreeMap<Vec<u8>, Agent>,
    history: Vec<ProposalSeen>,
    /// Epochs accepted so far (`Accept` entries).
    epochs: u64,
    /// The last arrival rank given (finding H-02).
    rank: u64,
    /// The epoch whose messages are being taken, if any.
    epoch: Option<Epoch>,
    faults: Vec<String>,
    sent: u32,
    took: u32,
    /// Packet GOV-5: the regulator shown each nudge before it is sent, when
    /// the coordinator is governed ([`Coordinator::govern`]).
    regulator: Option<&'m mut dyn RegulatorPort>,
    /// In replay: the `Governed` entries the record holds, in order, which
    /// answer each nudge in place of a regulator.
    recorded_governed: Option<VecDeque<CoordKind>>,
    /// Packet EDGE-4: the seat acts taken in so far.
    seat_acts: u32,
    /// Something of the seat's own was wrong: no act is taken any more.
    seat_lost: bool,
    /// Since when every look failed in part by [`Fault::Ours`].
    trouble: Option<Instant>,
    /// This look did.
    troubled: bool,
    /// PLAN-1: monotonic arrival counter for the tranche allocation queue.
    queue_seq: u64,
}

/// An epoch of concurrent arrivals being taken (finding H-02).
struct Epoch {
    /// The messages not taken yet, in the accepted order.
    left: VecDeque<(Vec<u8>, Digest32)>,
    /// What every decision of the epoch reads: `history[..base]`.
    base: usize,
    /// The proposals of the whole epoch.
    proposals: u64,
    rank: u64,
}

impl<'m, S: DeliverableStore> Coordinator<'m, S> {
    /// Opens a coordinator over `agents` (each a name of 1 to 64 bytes of
    /// `[A-Za-z0-9_-]`, no repeat, 1 to 256 of them). The monitor reads the
    /// messages each agent took in from its chain's `Inbox` entries. `model` is
    /// required under a model answerer, whose identity must be the policy's,
    /// and refused under the rule and seat answerers.
    pub fn open(
        policy: CoordinatorPolicy,
        agents: &[Vec<u8>],
        store: S,
        model: Option<ModelAnswerer<'m>>,
    ) -> Result<Coordinator<'m, S>, OmError> {
        let answers = Coordinator::<S>::answers(&policy, model)?;
        Coordinator::start(policy, agents, store, answers, None)
    }

    /// [`Coordinator::open`] with a journal at `journal` (which must not
    /// exist): every entry, `Open` first, is on disk before the coordinator
    /// acts on it (module text, "Delivery and recovery"). At close the
    /// journal is the chain's log file.
    pub fn open_journaled(
        policy: CoordinatorPolicy,
        agents: &[Vec<u8>],
        store: S,
        model: Option<ModelAnswerer<'m>>,
        journal: &Path,
    ) -> Result<Coordinator<'m, S>, OmError> {
        let answers = Coordinator::<S>::answers(&policy, model)?;
        let journal = Journal::create(journal)?;
        Coordinator::start(policy, agents, store, answers, Some(journal))
    }

    fn answers(
        policy: &CoordinatorPolicy,
        model: Option<ModelAnswerer<'m>>,
    ) -> Result<Answers<'m>, OmError> {
        Ok(match (&policy.answerer, model) {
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
            (AnswererPolicy::Seat, None) => Answers::Seat,
            (AnswererPolicy::Seat, Some(_)) => {
                return Err(refuse(
                    "a model answerer was given under a policy whose seat answers",
                    "answerer=seat",
                ))
            }
        })
    }

    fn start(
        policy: CoordinatorPolicy,
        agents: &[Vec<u8>],
        mut store: S,
        answers: Answers<'m>,
        journal: Option<Journal>,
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
        let mut c = Coordinator {
            policy,
            store,
            log: CoordLog::default(),
            journal,
            expect: None,
            recorded: BTreeMap::new(),
            asked_again: 0,
            answers,
            agents: names.iter().cloned().map(|n| (n, Agent::new())).collect(),
            history: Vec::new(),
            epochs: 0,
            rank: 0,
            epoch: None,
            faults: Vec::new(),
            sent: 0,
            took: 0,
            regulator: None,
            recorded_governed: None,
            seat_acts: 0,
            seat_lost: false,
            trouble: None,
            troubled: false,
            queue_seq: 0,
        };
        c.commit(CoordKind::Open {
            policy: policy_digest,
            agents: names,
        })?;
        Ok(c)
    }

    /// Mints one entry and makes it durable: in recovery, an entry at an
    /// index the journal holds must be the one on disk (refused, naming the
    /// entry, otherwise) and is not written again; any other entry is
    /// appended to the journal and synced before this returns.
    fn commit(&mut self, kind: CoordKind) -> Result<(), OmError> {
        let index = self.log.mint(kind)?;
        if let Some(expect) = &self.expect {
            if let Some(held) = expect.entries().get(index) {
                let made = &self.log.entries()[index];
                if held.digest() != made.digest() {
                    return Err(refuse(
                        "recovery diverges from the journal",
                        format!(
                            "entry={index}, journal={:?}, rebuilt={:?}",
                            held.body().kind,
                            made.body().kind
                        ),
                    ));
                }
                return Ok(());
            }
        }
        if let Some(j) = &mut self.journal {
            j.append(&self.log)?;
        }
        Ok(())
    }

    /// Rebuilds a journaled coordinator that died from its journal at
    /// `journal`, its store and the agents' chains as their taps hold them
    /// (`chains`, each at least as far as the journal read it:
    /// [`super::spool::read_recorded_tap`]), and finishes
    /// the operation the dead process began (module text, "Delivery and
    /// recovery"). An agent the journal read and `chains` does not give is
    /// taken as the journal has it, and is lost. `policy`, `agents` and
    /// `model` are the dead process's: the journal's `Open` must name this
    /// policy and these agents. A journal with no whole header is begun
    /// again. Send nothing here; call
    /// [`Coordinator::reconcile`] on the reopened bus next.
    pub fn recover(
        journal: &Path,
        policy: CoordinatorPolicy,
        agents: &[Vec<u8>],
        store: S,
        model: Option<ModelAnswerer<'m>>,
        chains: &[(&[u8], &LoopLog)],
    ) -> Result<(Coordinator<'m, S>, Recovery), OmError> {
        let held = Journal::recover(journal)?;
        Coordinator::recover_held(held, policy, agents, store, model, chains, None)
    }

    /// [`Coordinator::recover`] for a governed coordinator (packet GOV-5):
    /// `regulator` must be a fresh regulator of the same policy. It is asked
    /// again at every nudge the journal holds, so each `Governed` entry it
    /// mints is compared with the journal's like every other entry: a Shadow
    /// regulator decides the same points the same way, and a verdict that
    /// differs is refused by name.
    pub fn recover_governed(
        journal: &Path,
        policy: CoordinatorPolicy,
        agents: &[Vec<u8>],
        store: S,
        model: Option<ModelAnswerer<'m>>,
        chains: &[(&[u8], &LoopLog)],
        regulator: &'m mut dyn RegulatorPort,
    ) -> Result<(Coordinator<'m, S>, Recovery), OmError> {
        Coordinator::recover_held(
            Journal::recover(journal)?,
            policy,
            agents,
            store,
            model,
            chains,
            Some(regulator),
        )
    }

    /// [`Coordinator::recover`] or, with a regulator,
    /// [`Coordinator::recover_governed`], of a journal the caller holds
    /// already ([`Journal::recover`]): what the caller changes or reads
    /// between the two is safe from a live coordinator.
    pub fn recover_held(
        (journal, read): (Journal, JournalRead),
        policy: CoordinatorPolicy,
        agents: &[Vec<u8>],
        store: S,
        model: Option<ModelAnswerer<'m>>,
        chains: &[(&[u8], &LoopLog)],
        regulator: Option<&'m mut dyn RegulatorPort>,
    ) -> Result<(Coordinator<'m, S>, Recovery), OmError> {
        let answers = Coordinator::<S>::answers(&policy, model)?;
        if read.log.is_empty() {
            // Nothing reached the disk: no effect can have begun.
            let mut c = Coordinator::start(policy, agents, store, answers, Some(journal))?;
            c.regulator = regulator;
            return Ok((
                c,
                Recovery {
                    torn_bytes: read.torn_bytes,
                    torn_kept: read.torn_kept,
                    began_again: true,
                    completed: 1,
                    ..Recovery::default()
                },
            ));
        }
        let record = read.log;
        let governed = record
            .entries()
            .iter()
            .any(|e| matches!(e.body().kind, CoordKind::Governed { .. }));
        if governed && regulator.is_none() {
            return Err(refuse(
                "the journal is governed: recover it with its regulator (recover_governed)",
                format!("path={}", journal.path().display()),
            ));
        }
        let mut names = agents.to_vec();
        names.sort();
        match &record.entries()[0].body().kind {
            CoordKind::Open {
                agents: opened,
                policy: digest,
            } => {
                let given = sha256(&policy.encode()?);
                if *digest != given || *opened != names {
                    return Err(refuse(
                        "the journal opened with another policy or other agents",
                        format!("journal_policy={digest}, given_policy={given}"),
                    ));
                }
            }
            _ => unreachable!("a verified log begins with its open"),
        }
        let mut c = Coordinator {
            policy,
            store,
            log: CoordLog::default(),
            journal: Some(journal),
            expect: Some(record.clone()),
            recorded: recorded_asks(&record),
            asked_again: 0,
            answers,
            agents: names.iter().cloned().map(|n| (n, Agent::new())).collect(),
            history: Vec::new(),
            epochs: 0,
            rank: 0,
            epoch: None,
            faults: Vec::new(),
            sent: 0,
            took: 0,
            regulator,
            recorded_governed: None,
            seat_acts: 0,
            seat_lost: false,
            trouble: None,
            troubled: false,
            queue_seq: 0,
        };
        let policy_digest = c.store.put(&c.policy.encode()?)?;
        c.commit(CoordKind::Open {
            policy: policy_digest,
            agents: names,
        })?;
        drive(&mut c, &record, chains, true)?;
        c.expect = None;
        for a in c.agents.values_mut().filter(|a| a.unseen && !a.lost) {
            a.wrong = Some("what was read of its tap is not there any more".to_string());
        }
        c.settle_all()?;
        let recovery = Recovery {
            entries_on_disk: record.len(),
            torn_bytes: read.torn_bytes,
            torn_kept: read.torn_kept,
            began_again: false,
            completed: c.log.len() - record.len(),
            asked_again: c.asked_again,
        };
        Ok((c, recovery))
    }

    /// Sends at its place every message the chain holds a `Sent` entry for
    /// whose place is empty (the bus delivers by place: a delivered message
    /// is never sent twice). Its bytes come from the store; a message the
    /// store does not hold is refused, and an agent whose queue does not take
    /// one is lost.
    pub fn reconcile(&mut self, bus: &mut dyn CoordinatorBus) -> Result<Reconciled, OmError> {
        let mut done = Reconciled::default();
        let sent: Vec<(Vec<u8>, Digest32, u32)> = self
            .log
            .entries()
            .iter()
            .filter_map(|e| match &e.body().kind {
                CoordKind::Sent {
                    agent,
                    message,
                    seq,
                    ..
                } => Some((agent.clone(), *message, *seq)),
                _ => None,
            })
            .collect();
        for (agent, message, seq) in sent {
            let bytes = self.store.get(&message)?.ok_or_else(|| {
                refuse(
                    "the store does not hold a message the chain sent",
                    format!("agent={}, seq={seq}, message={message}", name(&agent)),
                )
            })?;
            match self.send(bus, &agent, seq, &bytes)? {
                Delivery::Written => done.sent_again += 1,
                Delivery::AlreadyThere => done.already_there += 1,
                Delivery::Undeliverable(_) | Delivery::NotNow(_) => {}
            }
        }
        self.settle_all()?;
        Ok(done)
    }

    /// Packet EDGE-4: the seat acts taken so far (to reopen a spool's seat
    /// queue after a crash).
    pub fn seat_taken(&self) -> u32 {
        self.seat_acts
    }

    /// Where each agent's bus reading stands by the chain: what a reopened
    /// bus reads from ([`super::spool::SpoolCoordinator::reopen`]).
    pub fn positions(&self) -> Vec<BusPosition> {
        self.agents
            .iter()
            .map(|(n, a)| BusPosition {
                agent: n.clone(),
                tap_read: a.read,
                up_taken: a.up,
                lost: a.lost,
            })
            .collect()
    }

    /// The state each down message of the chain reached: Persisted, then
    /// Delivered when `delivered(agent, seq, message)` holds, then
    /// Acknowledged when the agent's chain in `chains` holds an `Inbox` entry
    /// naming it at its place.
    pub fn delivery(
        &self,
        chains: &[(&[u8], &LoopLog)],
        delivered: &mut IsDelivered<'_>,
    ) -> Result<Vec<MessageState>, OmError> {
        let mut inboxes: BTreeSet<(&[u8], u32, Digest32)> = BTreeSet::new();
        for (agent, log) in chains {
            for r in log.entries() {
                if let EntryKind::Inbox { message, seq, .. } = r.body().kind {
                    inboxes.insert((agent, seq, message));
                }
            }
        }
        let mut out = Vec::new();
        for e in self.log.entries() {
            let CoordKind::Sent {
                agent,
                message,
                seq,
                ..
            } = &e.body().kind
            else {
                continue;
            };
            let state = if inboxes.contains(&(agent.as_slice(), *seq, *message)) {
                DeliveryState::Acknowledged
            } else if delivered(agent, *seq, *message)? {
                DeliveryState::Delivered
            } else {
                DeliveryState::Persisted
            };
            out.push(MessageState {
                agent: agent.clone(),
                seq: *seq,
                message: *message,
                state,
            });
        }
        Ok(out)
    }

    pub fn policy(&self) -> &CoordinatorPolicy {
        &self.policy
    }

    pub fn log(&self) -> &CoordLog {
        &self.log
    }

    /// The digest of the chain's last entry.
    pub fn head(&self) -> Digest32 {
        self.log.head()
    }

    pub fn store(&self) -> &S {
        &self.store
    }

    /// The words of every model answerer failure. They are not in the chain.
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
    #[cfg(test)]
    fn step(
        &mut self,
        bus: &mut dyn CoordinatorBus,
        agent: &[u8],
        frames: &[Vec<u8>],
    ) -> Result<Vec<Digest32>, OmError> {
        self.step_inner(Some(bus), agent, frames)
    }

    fn step_inner(
        &mut self,
        bus: Option<&mut dyn CoordinatorBus>,
        agent: &[u8],
        frames: &[Vec<u8>],
    ) -> Result<Vec<Digest32>, OmError> {
        self.no_open_epoch("step")?;
        if frames.is_empty() {
            self.agent(agent)?;
            return Ok(Vec::new());
        }
        let read = self.check_frames(agent, frames)?;
        self.read_in(bus, agent, read)
    }

    /// Decodes `frames` and checks that they continue the agent's chain, by
    /// every rule by which a whole one is read ([`LoopLog::decode_verified`]).
    /// Nothing is kept.
    fn check_frames(&self, agent: &[u8], frames: &[Vec<u8>]) -> Result<Checked, OmError> {
        let a = self.agent(agent)?;
        let mut head = a.head;
        let mut order = a.order.clone();
        let mut read = Vec::with_capacity(frames.len());
        for (next, (i, frame)) in (a.read..).zip(frames.iter().enumerate()) {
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
            order.admit(&body.kind).map_err(|rule| {
                refuse(
                    "an agent's chain does not go as a run does, from its open entry to nothing after its \
                     close",
                    format!("agent={}, seq={next}, rule=\"{rule}\"", name(agent)),
                )
            })?;
            head = digest;
            read.push((body, digest));
        }
        Ok(Checked { read, order })
    }

    /// Takes in entries [`Coordinator::check_frames`] passed (one or more),
    /// and sends what the monitor and the grace answer.
    fn read_in(
        &mut self,
        mut bus: Option<&mut dyn CoordinatorBus>,
        agent: &[u8],
        checked: Checked,
    ) -> Result<Vec<Digest32>, OmError> {
        let a = self.agent_mut(agent)?;
        a.order = checked.order;
        for (body, digest) in checked.read {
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
            a.chain.push(&body);
            a.read += 1;
            a.head = digest;
        }
        let run = a.run.expect("the first frame read is the open");
        let upto = a.read - 1;
        let head = a.head;
        let quiet = a.done || a.closed.is_some();
        self.commit(CoordKind::Read {
            agent: agent.to_vec(),
            run,
            upto,
            head,
        })?;
        if quiet {
            let mut sent = Vec::new();
            self.drain_grant_queue(reborrow(&mut bus), &mut sent)?;
            return Ok(sent);
        }
        let a = self.agent(agent)?;
        let facts = a.chain.facts();
        let mut plans = Vec::new();
        for f in fired(facts, &self.policy) {
            if let Some(p) = a.grace.plan(&f, facts, self.policy.grace_turns) {
                plans.push((f, p));
            }
        }
        let mut sent = Vec::new();
        for (f, p) in plans {
            match p {
                Planned::Nudge => {
                    let text = nudge_text(&f);
                    if let Some(kind) = self.govern_nudge(agent, f.signal, &f.evidence, &text)? {
                        self.commit(kind)?;
                    }
                    let body = BusBody::Nudge {
                        signal: f.signal,
                        evidence: f.evidence.clone(),
                        text,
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

    /// Packet GOV-5: governs this coordinator's nudges. Before each nudge
    /// is sent, `regulator` is shown the point (send it, the default that
    /// runs, or wait; each option's cost its tokens) and its verdict is
    /// minted as a `Governed` entry right before the nudge's `Sent`. Refused
    /// once any nudge was sent: a chain is governed throughout or not at
    /// all. In recovery, give the regulator before
    /// [`Coordinator::recover`] drives the journal (use
    /// [`Coordinator::recover_governed`]). Nothing reaches the agent: the
    /// nudge's bytes are the same, governed or not.
    pub fn govern(&mut self, regulator: &'m mut dyn RegulatorPort) -> Result<(), OmError> {
        if self.sent > 0 {
            return Err(refuse(
                "a coordinator is governed from its first message or not at all",
                format!("sent={}", self.sent),
            ));
        }
        self.regulator = Some(regulator);
        Ok(())
    }

    fn govern_nudge(
        &mut self,
        agent: &[u8],
        of: Signal,
        evidence: &[CallAt],
        text: &[u8],
    ) -> Result<Option<CoordKind>, OmError> {
        if let Some(port) = self.regulator.as_deref_mut() {
            let turn = evidence.last().map_or(0, |c| c.turn);
            let tokens = (text.len() as u64).div_ceil(REPORT_BYTES_PER_TOKEN);
            let options = [
                LoopOption {
                    value: 0,
                    tokens: 0,
                },
                LoopOption { value: 1, tokens },
            ];
            let v = port.decide(LoopPoint::Nudge, turn, 1, &options)?;
            if v.proposed > 1 || v.receipt == Digest32::ZERO {
                return Err(refuse(
                    "the regulator's nudge verdict is not an option or has no receipt",
                    format!("agent={}, proposed={}", name(agent), v.proposed),
                ));
            }
            return Ok(Some(CoordKind::Governed {
                agent: agent.to_vec(),
                signal: of,
                nudge: v.proposed == 1,
                receipt: v.receipt,
            }));
        }
        let Some(queue) = self.recorded_governed.as_mut() else {
            return Ok(None);
        };
        match queue.pop_front() {
            None => Ok(None),
            Some(CoordKind::Governed {
                agent: a,
                signal,
                nudge,
                receipt,
            }) if a == agent && signal == of => Ok(Some(CoordKind::Governed {
                agent: a,
                signal,
                nudge,
                receipt,
            })),
            Some(other) => Err(refuse(
                "replay reached a nudge the record governed for another agent or signal",
                format!("agent={}, recorded={other:?}", name(agent)),
            )),
        }
    }

    /// Encodes and stores one down message (Prepared), mints and journals
    /// its `Sent` (Persisted), then sends it at its place (Delivered).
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
        let answered = match &body {
            BusBody::Answer { proposal, .. } => Some(*proposal),
            _ => None,
        };
        let bytes = BusMessage {
            agent: agent.to_vec(),
            run,
            seq,
            body,
        }
        .encode()?;
        let digest = self.store.put(&bytes)?;
        self.commit(CoordKind::Sent {
            agent: agent.to_vec(),
            message: digest,
            body: tag,
            seq,
        })?;
        let a = self.agent_mut(agent)?;
        a.down = seq;
        if tag == 0x11 {
            a.nudges.push(digest);
        }
        if let Some(p) = answered {
            a.open_proposals.retain(|x| *x != p);
        }
        self.sent += 1;
        if let Some(bus) = bus {
            self.send(bus, agent, seq, &bytes)?;
        }
        Ok(digest)
    }

    /// Sends one message whose `Sent` entry is made. A queue that does not
    /// take it is what is wrong with its agent.
    fn send(
        &mut self,
        bus: &mut dyn CoordinatorBus,
        agent: &[u8],
        seq: u32,
        message: &[u8],
    ) -> Result<Delivery, OmError> {
        let sent = match self.agent(agent)?.unsent.is_empty() {
            true => bus.send_down(agent, seq, message)?,
            false => Delivery::NotNow("one before it is not sent yet".to_string()),
        };
        match &sent {
            Delivery::Undeliverable(why) => {
                self.wrong(agent, format!("message {seq} cannot be sent to it: {why}"))?;
            }
            Delivery::NotNow(why) => {
                let left = (seq, message.to_vec());
                self.agent_mut(agent)?.unsent.push_back(left);
                self.not_now(why);
            }
            Delivery::Written | Delivery::AlreadyThere => {}
        }
        Ok(sent)
    }

    /// Sends what an earlier look could not, in order.
    fn send_unsent(&mut self, bus: &mut dyn CoordinatorBus, agent: &[u8]) -> Result<(), OmError> {
        for (seq, message) in std::mem::take(&mut self.agent_mut(agent)?.unsent) {
            self.send(bus, agent, seq, &message)?;
        }
        self.settle(agent)
    }

    /// Notes that something of this look is to be asked again at the next.
    fn not_now(&mut self, why: &dyn std::fmt::Display) {
        self.troubled = true;
        if self.trouble.is_none() {
            self.trouble = Some(Instant::now());
            self.faults
                .push(format!("the coordinator's own, tried again: {why}"));
        }
    }

    /// Takes one up message from `agent`. Returns the digest of the answer
    /// sent, if a proposal was answered.
    fn take(
        &mut self,
        bus: &mut dyn CoordinatorBus,
        agent: &[u8],
        message: &[u8],
    ) -> Result<Option<Digest32>, OmError> {
        self.take_inner(Some(bus), agent, message)
    }

    /// Decodes an up message and checks that it is `agent`'s, of the run
    /// its chain opened, and number `seq`. Nothing is kept.
    fn check_up(&self, agent: &[u8], bytes: &[u8], seq: u32) -> Result<BusMessage, OmError> {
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
        if msg.seq != seq {
            return Err(refuse(
                "an up message is not the next of its sequence",
                format!("agent={}, seq={}, expected={}", name(agent), msg.seq, seq),
            ));
        }
        Ok(msg)
    }

    /// A done message is the last thing an agent says, after its close: the
    /// chain read so far must be closed and be the one it names. Asked of a
    /// live run only; a record made before this rule still replays.
    fn check_done(&self, agent: &[u8], message: &BusMessage) -> Result<(), OmError> {
        let a = self.agent(agent)?;
        match message.body {
            BusBody::Done { head, entries }
                if a.closed.is_none() || head != a.head || entries != a.read =>
            {
                Err(refuse(
                    "a done message does not name the end of its agent's chain",
                    format!(
                        "agent={}, entries={entries}, read={}, closed={}, head={head}, chain_head={}",
                        name(agent),
                        a.read,
                        a.closed.is_some(),
                        a.head
                    ),
                ))
            }
            _ => Ok(()),
        }
    }

    fn take_inner(
        &mut self,
        mut bus: Option<&mut dyn CoordinatorBus>,
        agent: &[u8],
        bytes: &[u8],
    ) -> Result<Option<Digest32>, OmError> {
        let msg = self.check_up(agent, bytes, self.agent(agent)?.up + 1)?;
        // Finding H-02: inside an epoch, the message must be the next one
        // the `Accept` entry named, and the decision reads only what
        // earlier epochs made; outside one, the take is an epoch of its own.
        let (base, rank, total) = match &mut self.epoch {
            Some(e) => {
                let next = e
                    .left
                    .front()
                    .ok_or_else(|| refuse("an epoch with no message left is still open", ""))?;
                if next.0 != agent || next.1 != sha256(bytes) {
                    return Err(refuse(
                        "a take is not the next message its epoch accepted",
                        format!(
                            "agent={}, expected_agent={}, expected_message={}",
                            name(agent),
                            name(&next.0),
                            next.1
                        ),
                    ));
                }
                e.left.pop_front();
                (e.base, e.rank, e.base as u64 + e.proposals)
            }
            None => {
                self.rank += 1;
                let base = self.history.len();
                (base, self.rank, base as u64 + 1)
            }
        };
        if self.epoch.as_ref().is_some_and(|e| e.left.is_empty()) {
            self.epoch = None;
        }
        let digest = self.store.put(bytes)?;
        self.commit(CoordKind::Took {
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
                a.waiting_grant = None;
                let mut sent = Vec::new();
                self.drain_grant_queue(bus, &mut sent)?;
                return Ok(sent.into_iter().next());
            }
            BusBody::Proposal(p) => p,
            _ => unreachable!("is_up holds only proposals and done"),
        };
        a.open_proposals.push(digest);
        a.grace.redesigned();
        let approach = sha256(&proposal.approach);
        let found = precedent(
            &self.history[..base],
            &self.closes(),
            agent,
            proposal.goal,
            approach,
        );
        let bound = self.policy.redesign_bound;
        if let (Some(_), Some(grant)) = (self.policy.plan_first, &proposal.grant) {
            self.history.push(ProposalSeen {
                rank,
                agent: agent.to_vec(),
                message: digest,
                goal: proposal.goal,
                approach,
                number: proposal.number,
            });
            if total > u64::from(bound) {
                self.agent_mut(agent)?.stopped_by_queue = true;
                let ans = self.emit(
                    reborrow(&mut bus),
                    agent,
                    BusBody::Answer {
                        proposal: digest,
                        verdict: Verdict::Stop(stop_text(total, bound)),
                    },
                )?;
                let mut extra = Vec::new();
                self.drain_grant_queue(bus, &mut extra)?;
                return Ok(Some(ans));
            }
            if matches!(self.answers, Answers::Rule) && found.is_some() {
                let v = match self.told(agent)? {
                    Some(told) => told,
                    None => rule_verdict(found.as_ref()),
                };
                return Ok(Some(self.emit(
                    bus,
                    agent,
                    BusBody::Answer {
                        proposal: digest,
                        verdict: v,
                    },
                )?));
            }
            let order = self.queue_seq;
            self.queue_seq += 1;
            self.agent_mut(agent)?.waiting_grant = Some(WaitingGrant {
                proposal: digest,
                tranche: grant.tranche,
                order,
            });
            let mut sent = Vec::new();
            self.drain_grant_queue(bus, &mut sent)?;
            return Ok(sent.into_iter().next());
        }
        let verdict = if total > u64::from(bound) {
            Some(Verdict::Stop(stop_text(total, bound)))
        } else if matches!(self.answers, Answers::Rule) {
            Some(match self.told(agent)? {
                Some(told) => told,
                None => rule_verdict(found.as_ref()),
            })
        } else if matches!(self.answers, Answers::Seat) {
            None
        } else {
            let user = render_proposal(agent, digest, &proposal, found.as_ref(), total, bound);
            self.ask(agent, digest, user)?
        };
        self.history.push(ProposalSeen {
            rank,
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

    /// The entry the journal has where the next one is minted, in a recovery
    /// that lacks what was read of some agent.
    fn journaled(&self) -> Option<&CoordKind> {
        let expect = self.expect.as_ref()?;
        let next = expect.entries().get(self.log.len())?;
        let blind = self.agents.values().any(|a| a.unseen);
        blind.then_some(&next.body().kind)
    }

    /// The bytes of a message the chain sent.
    fn stored(&self, message: &Digest32) -> Result<BusMessage, OmError> {
        let bytes = self.store.get(message)?.ok_or_else(|| {
            refuse(
                "the store does not hold a message the chain sent",
                format!("message={message}"),
            )
        })?;
        BusMessage::decode(&bytes)
    }

    /// The verdict the journal says `agent` was given here. It may name the
    /// run of an agent whose tap is gone, which cannot be worked out again.
    fn told(&self, agent: &[u8]) -> Result<Option<Verdict>, OmError> {
        let Some(CoordKind::Sent {
            agent: to, message, ..
        }) = self.journaled()
        else {
            return Ok(None);
        };
        Ok(match self.stored(message)?.body {
            BusBody::Answer { verdict, .. } if to == agent => Some(verdict),
            _ => None,
        })
    }

    /// Takes a `Read` entry of an agent whose tap is gone, and what the
    /// monitor said after it, as the journal has them. That is all the others
    /// need of it, but for how its run ended, which only an answer that is
    /// not made yet would read.
    fn adopt(&mut self, read: &CoordKind) -> Result<(), OmError> {
        let CoordKind::Read {
            agent,
            run,
            upto,
            head,
        } = read
        else {
            unreachable!("called at a read entry");
        };
        let a = self.agent_mut(agent)?;
        (a.run, a.read, a.head, a.unseen) = (Some(*run), upto + 1, *head, true);
        self.commit(read.clone())?;
        loop {
            let ahead = self.expect.iter().flat_map(|e| e.entries());
            let mut ahead = ahead.skip(self.log.len()).map(|e| &e.body().kind);
            let (governed, sent) = match ahead.next() {
                Some(CoordKind::Governed { agent: of, .. }) if of == agent => (true, ahead.next()),
                next => (false, next),
            };
            let message =
                match sent {
                    Some(CoordKind::Sent {
                        agent: to, message, ..
                    }) if to == agent => *message,
                    _ if governed => return Err(refuse(
                        "the journal ends inside a nudge that only the agent's tap can finish, \
                         and what was read of that tap is gone",
                        format!("agent={}", name(agent)),
                    )),
                    _ => return Ok(()),
                };
            let body = self.stored(&message)?.body;
            if let BusBody::Nudge {
                signal,
                evidence,
                text,
            } = &body
            {
                if let Some(kind) = self.govern_nudge(agent, *signal, evidence, text)? {
                    self.commit(kind)?;
                }
            }
            self.emit(None, agent, body)?;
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
        let recorded = self.recorded.get(&proposal).copied();
        let (request, reply): (Digest32, Option<ModelReply>) = match (&mut self.answers, recorded) {
            (Answers::Rule | Answers::Seat, _) => {
                unreachable!("the rule and the seat answerers ask no model")
            }
            (Answers::Live(m), None) => {
                if self.expect.is_some() {
                    self.asked_again += 1;
                }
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
            (Answers::Replay, None) => {
                return Err(refuse(
                    "the record holds no asked entry for a proposal the model answerer \
                     would ask about",
                    format!("agent={}, proposal={proposal}", name(agent)),
                ));
            }
            (_, Some(rec)) => {
                let sampling = match self.store.get(&rec.request)? {
                    Some(bytes) => {
                        om_harness::ir::harness_loop::ModelRequest::decode(&bytes)?.sampling
                    }
                    None => {
                        return Err(refuse(
                            "the store does not hold a recorded model request",
                            format!("request={}", rec.request),
                        ))
                    }
                };
                let request = model_request(user, sampling);
                let request_digest = self.store.put(&request.encode()?)?;
                // What it was shown may name the run of an agent whose tap is gone.
                let blind = self.journaled().is_some();
                if request_digest != rec.request && !blind {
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
                (rec.request, reply)
            }
        };
        let reply_digest = match &reply {
            Some(r) => Some(self.store.put(&r.encode()?)?),
            None => None,
        };
        self.commit(CoordKind::Asked {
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

    /// Reads every agent's tap and steps it, then accepts every agent's up
    /// messages as one epoch of concurrent arrivals (an `Accept` entry,
    /// finding H-02) and takes them, agents in name order, then takes the
    /// seat's acts when the policy has the seat on. Every decision of
    /// the epoch reads only what earlier epochs made, so which agent's name
    /// sorts first changes the order of the entries, never a verdict. The
    /// driver of a brigade calls this between the subagents' steps.
    ///
    /// The messages are fetched before the taps: an agent seals its entries
    /// before it sends, so the chain a message rests on is then there to be
    /// read, and the chain is read in first.
    ///
    /// Of each agent a share is taken ([`LOOK_FRAMES`]) and what is left waits
    /// for the next call, the messages until the tap was read to its end.
    ///
    /// What is wrong with an agent's own tap or messages is found before
    /// anything of it enters the chain. That agent is then not watched any
    /// more, a `Lost` entry and [`Coordinator::faults`] say why, and the
    /// others go on. An agent whose done message was taken has said its last:
    /// nothing is looked at there. What the coordinator was itself short of
    /// ([`Fault::Ours`]) is asked again at the next call, for [`PATIENCE`]. An
    /// error here is the coordinator's own: that, its store, its journal or
    /// its bus.
    pub fn pump(&mut self, bus: &mut dyn CoordinatorBus) -> Result<Pumped, OmError> {
        let names: Vec<Vec<u8>> = self.agents.keys().cloned().collect();
        let mut done = Pumped::default();
        self.troubled = false;
        for agent in &names {
            self.send_unsent(bus, agent)?;
            let a = self.agent_mut(agent)?;
            if a.lost || a.done || !a.waiting.is_empty() {
                continue;
            }
            match bus.take_up(agent) {
                Ok(messages) => a.waiting = messages,
                Err(Fault::Theirs(e)) => self.lose(agent, &e)?,
                Err(Fault::Ours(e)) => self.not_now(&e),
            }
        }
        let mut batch: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for agent in names {
            let a = self.agent(&agent)?;
            if a.lost || a.done || !self.read_share(bus, &agent, &mut done)? {
                continue;
            }
            let a = self.agent_mut(&agent)?;
            let (next, waiting) = (a.up + 1, std::mem::take(&mut a.waiting));
            for (seq, bytes) in (next..).zip(waiting) {
                let checked = self
                    .check_up(&agent, &bytes, seq)
                    .and_then(|m| self.check_done(&agent, &m));
                if let Err(e) = checked {
                    // The ones before it are taken first.
                    self.wrong(&agent, e.to_string())?;
                    break;
                }
                batch.push((agent.clone(), bytes));
            }
        }
        for epoch in batch.chunks(EPOCH_MEMBERS) {
            self.accept(epoch)?;
            for (agent, message) in epoch {
                done.took += 1;
                if self.take(bus, agent, message)?.is_some() {
                    done.sent += 1;
                }
            }
        }
        self.settle_all()?;
        // Packet EDGE-4: the seat's acts, after the agents' messages, only
        // under a policy with the seat on (a bus is not asked otherwise). An
        // act is held against what was read: it waits for a whole look.
        if self.policy.seat && !self.seat_lost && !self.troubled {
            match bus.take_seat() {
                Ok(acts) => {
                    for act in acts {
                        if let Err(e) = self.check_act(&act) {
                            self.lose_seat(&e);
                            break;
                        }
                        done.seat += 1;
                        done.sent += u32::from(self.seat(bus, &act)?.is_ok());
                        self.settle_all()?;
                    }
                }
                Err(Fault::Theirs(e)) => self.lose_seat(&e),
                Err(Fault::Ours(e)) => self.not_now(&e),
            }
        }
        self.in_time()?;
        Ok(done)
    }

    /// Ends the run when its looks have failed for [`PATIENCE`].
    fn in_time(&mut self) -> Result<(), OmError> {
        self.trouble = self.trouble.filter(|_| self.troubled);
        match self.trouble {
            Some(since) if since.elapsed() >= PATIENCE => Err(refuse(
                "the coordinator could not look at its agents for too long",
                self.faults.last().map_or("", String::as_str),
            )),
            _ => Ok(()),
        }
    }

    /// The last look, once no agent writes any more: calls
    /// [`Coordinator::pump`] until nothing is left of what was there when
    /// this began. It ends though a process that outlived its agent writes on.
    pub fn pump_rest(&mut self, bus: &mut dyn CoordinatorBus) -> Result<Pumped, OmError> {
        let mut all = Pumped::default();
        // Recovered from a journal that holds its close already.
        if self.log.closed() {
            return Ok(all);
        }
        while let Err(fault) = bus.no_more() {
            match fault {
                Fault::Theirs(e) => return Err(e),
                Fault::Ours(e) => self.not_now(&e),
            }
            self.in_time()?;
            std::thread::sleep(RETRY_STEP);
        }
        loop {
            let p = self.pump(bus)?;
            if self.troubled {
                std::thread::sleep(RETRY_STEP);
            } else if p.read + p.took + p.seat == 0 {
                return Ok(all);
            }
            all.read += p.read;
            all.took += p.took;
            all.sent += p.sent;
            all.seat += p.seat;
        }
    }

    /// Reads `agent`'s tap on: to its end (`true`), or until its share of
    /// this look is taken or the agent is lost.
    fn read_share(
        &mut self,
        bus: &mut dyn CoordinatorBus,
        agent: &[u8],
        done: &mut Pumped,
    ) -> Result<bool, OmError> {
        let (mut parts, mut entries, mut bytes) = (0, 0, 0u64);
        loop {
            let frames = match bus.tap(agent) {
                Ok(frames) => frames,
                Err(Fault::Theirs(e)) => return self.lose(agent, &e).map(|()| false),
                Err(Fault::Ours(e)) => {
                    self.not_now(&e);
                    return Ok(false);
                }
            };
            if frames.is_empty() {
                return Ok(true);
            }
            parts += 1;
            entries += frames.len();
            bytes += frames.iter().map(|f| f.len() as u64).sum::<u64>();
            match self.check_frames(agent, &frames) {
                Ok(checked) => {
                    done.sent += self.read_in(Some(&mut *bus), agent, checked)?.len() as u32;
                    done.read += 1;
                }
                Err(e) => return self.lose(agent, &e).map(|()| false),
            }
            self.settle(agent)?;
            if self.agent(agent)?.lost {
                return Ok(false);
            }
            // A bus that hands over all at once has shown its end by then.
            if parts >= 2 && (entries >= LOOK_FRAMES || bytes >= LOOK_BYTES) {
                return Ok(false);
            }
        }
    }

    /// Notes what is wrong with `agent`; the first fault counts.
    fn wrong(&mut self, agent: &[u8], why: String) -> Result<(), OmError> {
        self.agent_mut(agent)?.wrong.get_or_insert(why);
        Ok(())
    }

    /// Stops watching `agent` when something was found wrong with it: the
    /// `Lost` entry is made between two operations. An agent lost before is
    /// only named again, and so is one of a chain that is closed.
    fn settle(&mut self, agent: &[u8]) -> Result<(), OmError> {
        let a = self.agent_mut(agent)?;
        let Some(why) = a.wrong.take() else {
            return Ok(());
        };
        let again = std::mem::replace(&mut a.lost, true);
        a.waiting_grant = None;
        // Not tried again: that could end the run over an agent nobody watches.
        a.unsent.clear();
        let lost = CoordKind::lost(agent, &why);
        if let CoordKind::Lost { why, .. } = &lost {
            self.faults.push(format!(
                "agent {}: not watched any more: {}",
                name(agent),
                String::from_utf8_lossy(why)
            ));
        }
        if again || self.log.closed() {
            return Ok(());
        }
        self.commit(lost)
    }

    fn settle_all(&mut self) -> Result<(), OmError> {
        let wrong = |(n, a): (&Vec<u8>, &Agent)| a.wrong.is_some().then(|| n.clone());
        let names: Vec<Vec<u8>> = self.agents.iter().filter_map(wrong).collect();
        names.iter().try_for_each(|n| self.settle(n))
    }

    /// PLAN-1 deterministic tranche allocation queue derived from the chain.
    /// Grants waiting proposals in arrival order while:
    ///   committed + asked + reserve(other open agents with 0 approvals) <= brigade_tokens.
    /// When nothing can be granted and every open agent waits (deadlock), stops
    /// the lowest-ranked waiting agent, returning its uncommitted tokens.
    fn drain_grant_queue(
        &mut self,
        mut bus: Option<&mut dyn CoordinatorBus>,
        sent: &mut Vec<Digest32>,
    ) -> Result<(), OmError> {
        let Some(pf) = self.policy.plan_first else {
            return Ok(());
        };
        loop {
            let mut committed: u64 = 0;
            let mut open_count: usize = 0;
            let mut zero_approval_open: usize = 0;
            let mut waiting: Vec<(u64, Vec<u8>, WaitingGrant, u32)> = Vec::new();
            for (name, a) in &self.agents {
                if a.is_open_for_queue() {
                    open_count += 1;
                    if a.approvals == 0 {
                        zero_approval_open += 1;
                    }
                    committed = committed
                        .saturating_add(pf.tranche.saturating_mul(1 + u64::from(a.approvals)));
                    if let Some(w) = a.waiting_grant {
                        waiting.push((w.order, name.clone(), w, a.approvals));
                    }
                } else {
                    committed = committed.saturating_add(a.chain.facts().tokens_total);
                }
            }
            if waiting.is_empty() {
                break;
            }
            waiting.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let mut granted = false;
            for (_, agent_name, w, approvals) in &waiting {
                let others_no_approval = if *approvals == 0 {
                    zero_approval_open.saturating_sub(1)
                } else {
                    zero_approval_open
                };
                let reserve = pf.tranche.saturating_mul(others_no_approval as u64);
                let needed = committed.saturating_add(w.tranche).saturating_add(reserve);
                if needed <= pf.brigade_tokens {
                    let a = self.agent_mut(agent_name)?;
                    a.waiting_grant = None;
                    a.approvals += 1;
                    let d = self.emit(
                        reborrow(&mut bus),
                        agent_name,
                        BusBody::Answer {
                            proposal: w.proposal,
                            verdict: Verdict::Approve,
                        },
                    )?;
                    sent.push(d);
                    granted = true;
                    break;
                }
            }
            if granted {
                continue;
            }
            if open_count > 0 && waiting.len() == open_count {
                let (_, victim_name, w, _) = waiting.pop().unwrap();
                let a = self.agent_mut(&victim_name)?;
                a.waiting_grant = None;
                a.stopped_by_queue = true;
                let text = format!(
                    "Coordinator: brigade token bound ({}) exhausted while all {open_count} open agents wait; stopping lowest-ranked agent to free tokens.",
                    pf.brigade_tokens
                )
                .into_bytes();
                let d = self.emit(
                    reborrow(&mut bus),
                    &victim_name,
                    BusBody::Answer {
                        proposal: w.proposal,
                        verdict: Verdict::Stop(text),
                    },
                )?;
                sent.push(d);
                continue;
            }
            break;
        }
        Ok(())
    }

    /// Stops watching `agent` and says why.
    fn lose(&mut self, agent: &[u8], why: &OmError) -> Result<(), OmError> {
        self.wrong(agent, why.to_string())?;
        self.settle(agent)
    }

    /// Takes no act of the seat any more and says why; the agents go on.
    fn lose_seat(&mut self, why: &OmError) {
        self.seat_lost = true;
        self.faults
            .push(format!("the seat: not listened to any more: {why}"));
    }

    /// Takes in one act of the seat (packet EDGE-4, [`super::seat`]): it
    /// must be the seat's next, under a policy with the seat on. The act is
    /// stored, a `Seat` entry names it, and the message it causes is sent
    /// like the coordinator's own. Returns the message's digest.
    ///
    /// A person acts on a run that goes on meanwhile. An act for an agent
    /// that is not there, was not read yet, has closed or sent `Done`, an
    /// order after no nudge, and an answer to no open proposal or under a
    /// policy whose seat does not answer, is stored and named by a
    /// `SeatRefused` entry, sends nothing, and leaves the run as it was
    /// (packet EDGE-5).
    fn seat(
        &mut self,
        bus: &mut dyn CoordinatorBus,
        bytes: &[u8],
    ) -> Result<Result<Digest32, SeatRefusal>, OmError> {
        self.seat_inner(Some(bus), bytes)
    }

    /// Whether `act` can be acted on as things stand.
    fn seat_fits(&self, act: &SeatAct) -> Result<(), SeatRefusal> {
        let a = self.agents.get(&act.agent).ok_or(SeatRefusal::NoAgent)?;
        if a.run.is_none() || a.done || a.closed.is_some() {
            return Err(SeatRefusal::AgentNotOpen);
        }
        match &act.kind {
            SeatKind::Order { nudge } if !a.nudges.contains(nudge) => Err(SeatRefusal::NoNudge),
            SeatKind::Answer { .. } if !matches!(self.answers, Answers::Seat) => {
                Err(SeatRefusal::NotTheAnswerer)
            }
            SeatKind::Answer { proposal, .. } if !a.open_proposals.contains(proposal) => {
                Err(SeatRefusal::NoProposal)
            }
            _ => Ok(()),
        }
    }

    /// Decodes an act and checks that it is the seat's next. Nothing is kept.
    fn check_act(&self, bytes: &[u8]) -> Result<SeatAct, OmError> {
        if !self.policy.seat {
            return Err(refuse(
                "a seat act came to a coordinator whose policy has the seat off",
                "seat=off",
            ));
        }
        let act = SeatAct::decode(bytes)?;
        if act.seq != self.seat_acts + 1 {
            return Err(refuse(
                "a seat act is not the seat's next",
                format!("seq={}, expected={}", act.seq, self.seat_acts + 1),
            ));
        }
        Ok(act)
    }

    fn seat_inner(
        &mut self,
        bus: Option<&mut dyn CoordinatorBus>,
        bytes: &[u8],
    ) -> Result<Result<Digest32, SeatRefusal>, OmError> {
        self.no_open_epoch("seat")?;
        let act = self.check_act(bytes)?;
        let mut fits = self.seat_fits(&act);
        // Only its tap told that the run had closed.
        if let Some(CoordKind::SeatRefused { why, .. }) = self.journaled() {
            fits = Err(*why);
        }
        let digest = self.store.put(bytes)?;
        let (agent, seq) = (act.agent.clone(), act.seq);
        self.commit(match fits {
            Ok(()) => CoordKind::Seat {
                agent,
                act: digest,
                seq,
            },
            Err(why) => CoordKind::SeatRefused {
                agent,
                act: digest,
                seq,
                why,
            },
        })?;
        self.seat_acts = seq;
        match fits {
            Ok(()) => self.emit(bus, &act.agent, act.body()).map(Ok),
            Err(why) => Ok(Err(why)),
        }
    }

    /// Opens an epoch over `batch` (agents in name order, each agent's
    /// messages in sequence order): stores every message, then mints
    /// `Accept` naming them. Each must then be taken, in this order, before
    /// anything else is read, accepted or closed.
    fn accept(&mut self, batch: &[(Vec<u8>, Vec<u8>)]) -> Result<(), OmError> {
        if let Some(e) = &self.epoch {
            return Err(refuse(
                "an epoch is accepted while another still has messages to take",
                format!("left={}", e.left.len()),
            ));
        }
        let mut members = Vec::with_capacity(batch.len());
        let mut proposals = 0u64;
        for (agent, bytes) in batch {
            members.push((agent.clone(), self.store.put(bytes)?));
            if BusMessage::decode(bytes).is_ok_and(|m| matches!(m.body, BusBody::Proposal(_))) {
                proposals += 1;
            }
        }
        self.commit(CoordKind::Accept {
            epoch: self.epochs + 1,
            members: members.clone(),
        })?;
        self.epochs += 1;
        self.rank += 1;
        self.epoch = Some(Epoch {
            left: members.into(),
            base: self.history.len(),
            proposals,
            rank: self.rank,
        });
        Ok(())
    }

    fn no_open_epoch(&self, doing: &str) -> Result<(), OmError> {
        match &self.epoch {
            Some(e) => Err(refuse(
                "the coordinator was asked to act while an epoch still has messages to take",
                format!("doing={doing}, left={}", e.left.len()),
            )),
            None => Ok(()),
        }
    }

    fn mint_close(&mut self) -> Result<(), OmError> {
        self.no_open_epoch("close")?;
        self.commit(CoordKind::Close {
            sent: self.sent,
            took: self.took,
        })?;
        Ok(())
    }

    /// Mints `Close` and hands back the chain, the store and the faults.
    pub fn close(mut self) -> Result<Closed<S>, OmError> {
        // Recovered from a journal that holds its close already: the process
        // died after the close and before its caller noted the head.
        let closed =
            |e: &super::log::CoordReceipt| matches!(e.body().kind, CoordKind::Close { .. });
        if !self.log.entries().last().is_some_and(closed) {
            self.mint_close()?;
        }
        Ok(Closed {
            log: self.log,
            store: self.store,
            faults: self.faults,
            sent: self.sent,
            took: self.took,
        })
    }
}

/// What a replay rebuilt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Replayed {
    pub entries: usize,
    pub head: Digest32,
    pub sent: u32,
    pub took: u32,
    /// The record ends with its close. One that does not is a coordinator
    /// still at work, one that died, or a record cut short.
    pub closed: bool,
}

/// Rebuilds the coordinator's decisions from its chain, its policy, the
/// store and the chains of the agents it read, and refuses the first
/// divergence, naming the entry (module text). `chains` holds each agent's
/// chain at least as far as the coordinator read it.
pub fn replay_coordinator<S: DeliverableStore + ?Sized>(
    log: &CoordLog,
    policy: &CoordinatorPolicy,
    store: &S,
    chains: &[(&[u8], &LoopLog)],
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
        AnswererPolicy::Model { .. } => Answers::Replay,
        AnswererPolicy::Seat => Answers::Seat,
    };
    let mut coord: Coordinator<'_, ReplayStore<'_, S>> =
        Coordinator::start(*policy, agents, ReplayStore::over(store), answers, None)
            .map_err(|cause| refuse("entry 0 does not open again", format!("cause=\"{cause}\"")))?;
    coord.recorded = recorded_asks(log);
    coord.recorded_governed = Some(
        log.entries()
            .iter()
            .filter(|e| matches!(e.body().kind, CoordKind::Governed { .. }))
            .map(|e| e.body().kind.clone())
            .collect(),
    );
    compare(log, &coord.log, 0, false)?;
    drive(&mut coord, log, chains, false)?;
    Ok(Replayed {
        entries: coord.log.len(),
        head: coord.log.head(),
        sent: coord.sent,
        took: coord.took,
        closed: matches!(
            log.entries().last().map(|e| &e.body().kind),
            Some(CoordKind::Close { .. })
        ),
    })
}

/// The model answers a chain records, by proposal.
fn recorded_asks(log: &CoordLog) -> BTreeMap<Digest32, RecordedAsk> {
    log.entries()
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
        .collect()
}

/// Drives `coord` (opened, its `Open` minted) through the operations the
/// record's entries begin: each `Read` reads the agent's chain from `chains`
/// up to what it names, each `Accept` opens its epoch, each `Took` takes the
/// stored message, each `Seat` or `SeatRefused` takes the stored act,
/// `Close` closes. Each entry minted is compared with the record's at its index.
/// With `finish`, the last operation may mint entries past the record's end
/// (the operation a dead process began: recovery); without, it may not
/// (replay).
fn drive<S: DeliverableStore>(
    coord: &mut Coordinator<'_, S>,
    log: &CoordLog,
    chains: &[(&[u8], &LoopLog)],
    finish: bool,
) -> Result<(), OmError> {
    let recorded = log.entries();
    let mut frames: BTreeMap<&[u8], (Vec<Vec<u8>>, usize)> = BTreeMap::new();
    for (agent, chain) in chains {
        frames.insert(
            agent,
            (chain.entries().iter().map(tap_frame).collect(), 0usize),
        );
    }
    let mut i = 1;
    while i < recorded.len() {
        let before = coord.log.len();
        let at =
            |cause: OmError| refuse("replay is refused", format!("entry={i}, cause=\"{cause}\""));
        match &recorded[i].body().kind {
            read @ CoordKind::Read { agent, .. }
                if finish && !frames.contains_key(agent.as_slice()) =>
            {
                coord.adopt(read).map_err(at)?;
            }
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
                coord
                    .step_inner(None, agent, &list[*pos..end])
                    .map_err(at)?;
                *pos = end;
            }
            CoordKind::Took { agent, message, .. } => {
                let bytes = coord.store.get(message)?.ok_or_else(|| {
                    refuse(
                        "the store does not hold a message the record took",
                        format!("entry={i}, message={message}"),
                    )
                })?;
                coord.take_inner(None, agent, &bytes).map_err(at)?;
            }
            CoordKind::Accept { members, .. } => {
                let mut batch = Vec::with_capacity(members.len());
                for (agent, message) in members {
                    let bytes = coord.store.get(message)?.ok_or_else(|| {
                        refuse(
                            "the store does not hold a message the record accepted",
                            format!("entry={i}, message={message}"),
                        )
                    })?;
                    batch.push((agent.clone(), bytes));
                }
                coord.accept(&batch).map_err(at)?;
            }
            CoordKind::Seat { act, .. } | CoordKind::SeatRefused { act, .. } => {
                let bytes = coord.store.get(act)?.ok_or_else(|| {
                    refuse(
                        "the store does not hold a seat act the record took",
                        format!("entry={i}, act={act}"),
                    )
                })?;
                // What it decided is the entry it minted, compared below.
                let _ = coord.seat_inner(None, &bytes).map_err(at)?;
            }
            CoordKind::Lost { agent, why } => coord
                .wrong(agent, String::from_utf8_lossy(why).into_owned())
                .and_then(|()| coord.settle(agent))
                .map_err(at)?,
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
        compare(log, &coord.log, before, finish)?;
        i = coord.log.len();
    }
    // An epoch is one operation: a record that ends inside one is finished
    // in recovery (its messages are in the store since `Accept`) and
    // refused in replay.
    if let Some(e) = &coord.epoch {
        if !finish {
            return Err(refuse(
                "the record ends inside an epoch",
                format!("left={}", e.left.len()),
            ));
        }
    }
    while let Some((agent, message)) = coord.epoch.as_ref().and_then(|e| e.left.front().cloned()) {
        let before = coord.log.len();
        let bytes = coord.store.get(&message)?.ok_or_else(|| {
            refuse(
                "the store does not hold a message the record accepted",
                format!("message={message}"),
            )
        })?;
        coord.take_inner(None, &agent, &bytes)?;
        compare(log, &coord.log, before, finish)?;
    }
    Ok(())
}

/// The entries `from..` of `rebuilt` against the record.
fn compare(
    record: &CoordLog,
    rebuilt: &CoordLog,
    from: usize,
    finish: bool,
) -> Result<(), OmError> {
    for (j, made) in rebuilt.entries().iter().enumerate().skip(from) {
        match record.entries().get(j) {
            None if finish => {}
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
pub(super) mod tests {
    use super::super::membus::MemBus;
    use super::super::monitor::tests::{attempt, open, start, turn, C};
    use super::*;
    use om_harness::agent::ports::{BusPort, ModelError};
    use om_harness::agent::ModelPort;
    use om_harness::agent::{LOOP_LOG_MAGIC, LOOP_LOG_VERSION};
    use om_harness::ir::harness_loop::bus::{Proposal, Signal, Trigger};
    use om_harness::ir::harness_loop::{
        Message, ModelFailureKind, ModelRequest, Sampling, StopReason, Usage,
    };
    use om_harness::store::{DirStore, GatedStore};
    use std::collections::VecDeque;
    use std::path::{Path, PathBuf};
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

    pub(crate) fn d(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    fn agents() -> Vec<Vec<u8>> {
        vec![b"a".to_vec(), b"b".to_vec()]
    }

    /// The tap frame and the digest of an entry written by hand: its body
    /// names `prev` and `seq`, as the loop's own entries do.
    fn frame_of(prev: Digest32, seq: u64, kind: EntryKind) -> (Vec<u8>, Digest32) {
        let body = LoopEntryBody { prev, seq, kind }.encode();
        let digest = sha256(&body);
        let mut frame = (body.len() as u32).to_le_bytes().to_vec();
        frame.extend_from_slice(&body);
        frame.extend_from_slice(&digest.0);
        (frame, digest)
    }

    /// `log` and then `kinds`, read back through the door every log from
    /// outside the loop takes (`LoopLog::decode_verified`): the tests' chains
    /// are written by hand, not minted, and they are in the order of a run.
    fn grown(log: &LoopLog, kinds: Vec<EntryKind>) -> LoopLog {
        let mut bytes = log.encode();
        let mut head = log.head();
        for (i, kind) in kinds.into_iter().enumerate() {
            let (frame, digest) = frame_of(head, (log.len() + i) as u64, kind);
            bytes.extend_from_slice(&frame);
            head = digest;
        }
        LoopLog::decode_verified(&bytes, head).unwrap()
    }

    pub(crate) fn loop_log(kinds: Vec<EntryKind>) -> LoopLog {
        let mut header = LOOP_LOG_MAGIC.to_vec();
        header.extend_from_slice(&LOOP_LOG_VERSION.to_le_bytes());
        let empty = LoopLog::decode_verified(&header, Digest32::ZERO).unwrap();
        grown(&empty, kinds)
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

    fn closing(turns: u32, tool_calls: u32, tokens: u64) -> EntryKind {
        EntryKind::Close {
            outcome: om_harness::ir::harness_loop::LoopOutcome::Stalled,
            turns,
            tool_calls,
            tokens,
            summary: None,
        }
    }

    /// The done message of a whole chain.
    fn done(log: &LoopLog) -> BusBody {
        BusBody::Done {
            head: log.head(),
            entries: log.len() as u64,
        }
    }

    /// Findings COO-3 and COO-8 of the crate audit: each fault of agent a's
    /// own ends the watch over a alone, enters no chain, and is named.
    #[test]
    fn what_is_wrong_with_one_agent_ends_the_watch_over_that_agent_alone() {
        let la = loop_log(vec![opened(1)]);
        let ra = la.entries()[0].digest();
        let ended = grown(&la, vec![start(1), closing(0, 0, 0)]);
        let going = ended.prefix(2).unwrap();
        let p = up(
            b"a",
            ra,
            1,
            BusBody::Proposal(Box::new(proposal(9, 1, "X"))),
        );
        let false_done = |head, entries| up(b"a", ra, 1, BusBody::Done { head, entries });
        let mut broken = tap_frame(&la.entries()[0]);
        broken[9] ^= 1;
        let open = || frames(&la, 0..);
        for (tap, sent, words) in [
            (open(), b"not a message".to_vec(), "not a bus message"),
            (open(), up(b"a", ra, 2, done(&ended)), "not the next"),
            (open(), up(b"b", ra, 1, done(&ended)), "another agent"),
            (open(), up(b"a", d(3), 1, done(&ended)), "another run"),
            (open(), up(b"a", ra, 1, BusBody::Cancel), "came up the bus"),
            (vec![], p.clone(), "has not read"),
            (vec![broken], p.clone(), "tap frame"),
            // Early, of a chain that is not closed, of another head, of another
            // length.
            (open(), false_done(la.head(), 2), "done message"),
            (
                frames(&going, 0..),
                up(b"a", ra, 1, done(&going)),
                "done message",
            ),
            (frames(&ended, 0..), false_done(d(77), 2), "done message"),
            (
                frames(&ended, 0..),
                false_done(ended.head(), 9),
                "done message",
            ),
        ] {
            let (_dir, s) = store("one-agent");
            let policy = CoordinatorPolicy::with_defaults(4);
            let mut bus = MemBus::new(&agents()).unwrap();
            let mut a = bus.endpoint(b"a").unwrap();
            let mut b = bus.endpoint(b"b").unwrap();
            let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
            bus.put_tap(b"a", tap);
            a.send(&sent).unwrap();
            // After the wrong one, one that would be right: not taken.
            a.send(&p).unwrap();
            let lb = repeats();
            b.publish(&lb.prefix(2).unwrap()).unwrap();
            c.pump(&mut bus).unwrap();
            b.publish(&lb).unwrap();
            let pumped = c.pump(&mut bus).unwrap();
            assert_eq!((pumped.read, pumped.sent), (1, 1), "{words}");
            assert_eq!(b.poll().unwrap().len(), 1);
            assert!(a.poll().unwrap().is_empty());
            let closed = c.close().unwrap();
            assert_eq!(closed.took, 0);
            let [fault] = closed.faults.as_slice() else {
                panic!("{:?}", closed.faults)
            };
            assert!(
                fault.contains("agent a") && fault.contains(words),
                "{words}: {fault}"
            );
            let views: Vec<(&[u8], &LoopLog)> = vec![(b"a", &ended), (b"b", &lb)];
            assert!(
                replay_coordinator(&closed.log, &policy, &closed.store, &views)
                    .unwrap()
                    .closed
            );
        }
    }

    /// A small generator of the same numbers every time (xorshift).
    struct Dice(u64);

    impl Dice {
        fn roll(&mut self, sides: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 33) as u32 % sides
        }
    }

    /// Frames that follow one another, each a right link, in no checked order.
    fn unchecked(kinds: Vec<EntryKind>) -> Vec<Vec<u8>> {
        let mut head = Digest32::ZERO;
        let one = |(seq, kind)| {
            let (frame, digest) = frame_of(head, seq, kind);
            head = digest;
            frame
        };
        (0..).zip(kinds).map(one).collect()
    }

    /// Review 1, finding 1: what the coordinator reads live, in parts, and
    /// what `read_tap` reads afterwards are the same chains, right or wrong.
    #[test]
    fn a_chain_is_read_live_exactly_when_its_tap_reads_back() {
        let (dir, s) = store("same-rules");
        let root = dir.0.join("spool");
        let names: Vec<Vec<u8>> = (0..250).map(|n| format!("a{n}").into_bytes()).collect();
        let mut dice = Dice(0x9e37_79b9_7f4a_7c15);
        let mut seen = [0; 2];
        let mut s = Some(s);
        for round in 0..8 {
            let s = match s.take() {
                Some(s) => s,
                None => DirStore::open(&dir.0).unwrap(),
            };
            let mut bus = MemBus::new(&names).unwrap();
            let mut c =
                Coordinator::open(CoordinatorPolicy::with_defaults(4), &names, s, None).unwrap();
            for (i, agent) in names.iter().enumerate() {
                let mut kinds = Vec::new();
                let mut t = 1;
                for n in 0..1 + dice.roll(8) {
                    // Mostly the turn in progress, now and then another.
                    let at = [t, t, t, t, t, t, t, t, t + 1, t - 1][dice.roll(10) as usize];
                    let kind = match dice.roll(24) {
                        _ if n == 0 && dice.roll(16) > 0 => open(),
                        0 => open(),
                        1 => closing(t, 0, 0),
                        2..=9 => start(at),
                        10..=13 => attempt(at, dice.roll(2) == 0),
                        _ => {
                            t += u32::from(at == t);
                            turn(at, &[C(i as u8, n as u8, false)], u64::from(t))
                        }
                    };
                    kinds.push(kind);
                }
                let mut frames = unchecked(kinds);
                if dice.roll(8) == 0 {
                    // A changed byte under a digest made anew.
                    let last = frames.pop().unwrap();
                    let mut body = last[4..last.len() - 32].to_vec();
                    let at = dice.roll(body.len() as u32) as usize;
                    body[at] ^= 1 << dice.roll(8);
                    let digest = sha256(&body);
                    if let Ok(read) = LoopEntryBody::decode(&body, 0) {
                        assert_eq!(read.encode(), body, "two encodings of {read:?}");
                    }
                    frames.push([&last[..4], &body, &digest.0].concat());
                }
                let folder = root.join(name(agent));
                std::fs::create_dir_all(&folder).unwrap();
                std::fs::write(folder.join("tap.log"), frames.concat()).unwrap();
                let rest = frames.split_off(dice.roll(frames.len() as u32 + 1) as usize);
                bus.put_tap(agent, frames);
                if i % 2 == 0 {
                    c.pump(&mut bus).unwrap();
                }
                bus.put_tap(agent, rest);
            }
            c.pump(&mut bus).unwrap();
            for agent in &names {
                let live = c.agent(agent).unwrap();
                let back = super::super::spool::read_tap(&root, agent);
                assert_eq!(!live.lost, back.is_ok(), "round {round}: {:?}", c.faults());
                if let Ok(back) = &back {
                    assert_eq!(back.chain.as_ref().map(LoopLog::head), Some(live.head));
                }
                seen[usize::from(live.lost)] += 1;
            }
        }
        assert!(seen.iter().all(|n| *n > 300), "{seen:?}");
    }

    /// Review 1, finding 1: a frame whose number is right and whose `prev` is
    /// of another chain.
    #[test]
    fn a_tap_frame_of_the_right_number_and_a_wrong_link_is_refused() {
        let (_dir, s) = store("link");
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut c =
            Coordinator::open(CoordinatorPolicy::with_defaults(4), &agents(), s, None).unwrap();
        let (first, _) = frame_of(Digest32::ZERO, 0, open());
        let (second, _) = frame_of(d(9), 1, start(1));
        c.step(&mut bus, b"a", &[first]).unwrap();
        let e = c.step(&mut bus, b"a", &[second]).unwrap_err().to_string();
        assert!(
            e.contains("does not continue") && e.contains("seq=1"),
            "{e}"
        );
    }

    /// Review 1, findings 1 to 3: what agent a does to its own folder, before
    /// the first look or after it, ends the watch over a alone; the journal
    /// says why; and the coordinator, dead, is recovered from the folder as
    /// it then is, its tap broken or its queue gone, and replays from it.
    #[test]
    fn an_agent_that_breaks_its_folder_is_lost_and_the_dead_coordinator_is_recovered_from_it() {
        type Harm = fn(&Path);
        fn more(root: &Path, bytes: &[u8]) {
            use std::io::Write as _;
            let mut options = std::fs::OpenOptions::new();
            let tap = options
                .append(true)
                .create(true)
                .open(root.join("a/tap.log"));
            tap.unwrap().write_all(bytes).unwrap();
        }
        fn again(root: &Path, at: u32) {
            let kind = turn(at, &[C(1, 1, false)], 20);
            more(root, &frame_of(repeats().head(), 3, kind).0);
        }
        let nothing: Harm = |_| {};
        let cases: [(Harm, Harm, bool, &str); 10] = [
            // Its tap: never a chain; a turn twice; one skipped; a wrong
            // link; not a frame.
            (
                |r| more(r, &[0xff; 40]),
                nothing,
                false,
                "longer than any entry",
            ),
            (nothing, |r| again(r, 1), false, "not the next turn"),
            (nothing, |r| again(r, 3), false, "not the next turn"),
            (
                nothing,
                |r| more(r, &frame_of(d(9), 3, start(2)).0),
                false,
                "does not continue",
            ),
            (nothing, |r| more(r, &[0; 40]), false, "digest"),
            (
                nothing,
                |r| std::fs::write(r.join("a/up/x"), b"").unwrap(),
                true,
                "not named",
            ),
            // Its down queue: the place taken; gone; a file; b's.
            (
                |r| std::fs::write(r.join("a/down").join(file_name(1, &d(5))), b"x").unwrap(),
                nothing,
                true,
                "another message holds this place",
            ),
            (
                |r| std::fs::remove_dir(r.join("a/down")).unwrap(),
                nothing,
                true,
                "spool queue",
            ),
            (
                |r| {
                    std::fs::remove_dir(r.join("a/down")).unwrap();
                    std::fs::write(r.join("a/down"), b"").unwrap();
                },
                nothing,
                true,
                "spool queue",
            ),
            (
                |r| {
                    std::fs::remove_dir(r.join("a/down")).unwrap();
                    std::os::unix::fs::symlink("../b/down", r.join("a/down")).unwrap();
                },
                nothing,
                true,
                "spool queue",
            ),
        ];
        for (before, after, whole_tap, words) in cases {
            let (dir, _) = store("broken-folder");
            let (root, journal) = (dir.0.join("spool"), dir.0.join("coord.log"));
            let at = || DirStore::open(dir.0.join("store")).unwrap();
            let policy = CoordinatorPolicy::with_defaults(4);
            let mut side = SpoolCoordinator::open(&root, &agents()).unwrap();
            let mut c =
                Coordinator::open_journaled(policy, &agents(), at(), None, &journal).unwrap();
            before(&root);
            more(&root, &frames(&repeats(), 0..).concat());
            c.pump(&mut side).unwrap();
            after(&root);
            let mut b = SpoolEndpoint::open(&root, b"b").unwrap();
            let lb = repeats();
            lb.entries().iter().for_each(|e| b.sealed(e).unwrap());
            c.pump(&mut side).unwrap();
            assert_eq!(b.poll().unwrap().len(), 1, "{words}: {:?}", c.faults());
            let [fault] = c.faults() else {
                panic!("{words}: {:?}", c.faults())
            };
            assert!(
                fault.contains("agent a") && fault.contains(words),
                "{fault}"
            );
            // The process dies.
            drop((c, side));
            let log = read_journal(&journal).unwrap().log;
            let why = log.lost(b"a").expect("a lost entry");
            assert!(why.contains(words) && log.lost(b"b").is_none(), "{why}");
            assert_eq!(read_tap(&root, b"a").is_ok(), whole_tap, "{words}");
            let taps: Vec<(Vec<u8>, LoopLog)> = agents()
                .into_iter()
                .filter_map(|n| {
                    let tap = read_recorded_tap(&root, &n, &log).unwrap();
                    tap.chain.map(|chain| (n, chain))
                })
                .collect();
            let chains: Vec<_> = taps.iter().map(|(a, l)| (a.as_slice(), l)).collect();
            let (mut c, found) =
                Coordinator::recover(&journal, policy, &agents(), at(), None, &chains).unwrap();
            assert_eq!((found.completed, found.entries_on_disk), (0, log.len()));
            let (mut side, _) = SpoolCoordinator::reopen(&root, &c.positions()).unwrap();
            c.reconcile(&mut side).unwrap();
            // Dead at any entry before, it comes to the same chain: what was
            // sent is there, and what cannot be is found again.
            let whole = std::fs::read(&journal).unwrap();
            let mut end = super::super::log::header_bytes().len();
            while whole_tap && !root.join("a/up/x").exists() && end < whole.len() {
                end += 36 + u32::from_le_bytes(whole[end..end + 4].try_into().unwrap()) as usize;
                let cut = dir.0.join(format!("cut-{end}"));
                std::fs::write(&cut, &whole[..end]).unwrap();
                let (mut c, _) =
                    Coordinator::recover(&cut, policy, &agents(), at(), None, &chains).unwrap();
                let (mut side, _) = SpoolCoordinator::reopen(&root, &c.positions()).unwrap();
                c.reconcile(&mut side).unwrap();
                c.pump(&mut side).unwrap();
                assert!(c.log() == &log, "{words}: cut at {end}");
            }
            // b is still heard, and a is not.
            let ask = BusBody::Proposal(Box::new(proposal(9, 1, "X")));
            b.send(&up(b"b", lb.entries()[0].digest(), 1, ask)).unwrap();
            more(&root, b"anything");
            c.pump(&mut side).unwrap();
            assert_eq!(b.poll().unwrap().len(), 1, "{words}");
            let closed = c.close().unwrap();
            let r = replay_coordinator(&closed.log, &policy, &closed.store, &chains).unwrap();
            assert!(r.closed && r.took == 1);

            // What the journal read must be there. What is added behind it,
            // by whomever, is counted and spoils nothing.
            if log.read_of(b"a").is_some() {
                let tap = root.join("a/tap.log");
                let bytes = std::fs::read(&tap).unwrap();
                let mut bad = bytes.clone();
                bad[60] ^= 1;
                for bad in [&bad[..], &bytes[..bytes.len() / 4]] {
                    std::fs::write(&tap, bad).unwrap();
                    assert!(read_recorded_tap(&root, b"a", &log).is_err(), "{words}");
                }
            }
            let tap = root.join("b/tap.log");
            let bytes = [std::fs::read(&tap).unwrap(), vec![0; 40]].concat();
            std::fs::write(&tap, bytes).unwrap();
            let tap = read_recorded_tap(&root, b"b", &log).unwrap();
            assert_eq!((tap.chain.unwrap().head(), tap.left_over), (lb.head(), 40));
        }
    }

    /// Review 1, planted fault 3, and finding 4: a bus that counts what is
    /// asked of it for agent a, over a spool.
    struct Counted(SpoolCoordinator, u32);

    impl CoordinatorBus for Counted {
        fn send_down(&mut self, a: &[u8], s: u32, m: &[u8]) -> Result<Delivery, OmError> {
            self.0.send_down(a, s, m)
        }
        fn take_up(&mut self, a: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
            self.1 += u32::from(a == b"a");
            self.0.take_up(a)
        }
        fn tap(&mut self, a: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
            self.1 += u32::from(a == b"a");
            self.0.tap(a)
        }
        fn take_seat(&mut self) -> Result<Vec<Vec<u8>>, Fault> {
            self.0.take_seat()
        }
        fn no_more(&mut self) -> Result<(), Fault> {
            self.0.no_more()
        }
    }

    #[test]
    fn a_lost_agent_is_asked_for_nothing_any_more() {
        let (dir, s) = store("not-asked");
        let root = dir.0.join("spool");
        let mut bus = Counted(SpoolCoordinator::open(&root, &agents()).unwrap(), 0);
        let mut c =
            Coordinator::open(CoordinatorPolicy::with_defaults(4), &agents(), s, None).unwrap();
        std::fs::write(root.join("a/tap.log"), [0xff; 40]).unwrap();
        c.pump(&mut bus).unwrap();
        assert_eq!((bus.1, c.faults().len()), (2, 1));
        c.pump(&mut bus).unwrap();
        c.pump_rest(&mut bus).unwrap();
        assert_eq!((bus.1, c.faults().len()), (2, 1));
    }

    /// Review 1, finding 4: one look takes a share of agent a's long tap and
    /// of its many messages, and b is answered in the same look; nothing is
    /// lost, the record replays, and the last look takes what is left though
    /// a process of a's writes on.
    #[test]
    fn a_look_takes_a_share_of_each_agent_and_the_last_one_takes_the_rest() {
        let (dir, s) = store("shares");
        let root = dir.0.join("spool");
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = SpoolCoordinator::open(&root, &agents()).unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
        let mut kinds = vec![open()];
        kinds.extend(std::iter::repeat_with(|| start(1)).take(5_000));
        let la = loop_log(kinds);
        let tap = root.join("a/tap.log");
        std::fs::write(&tap, frames(&la, 0..).concat()).unwrap();
        let mut a = SpoolEndpoint::open(&dir.0.join("other"), b"a").unwrap();
        for n in 1..=40 {
            let p = BusBody::Proposal(Box::new(proposal(9, n, "X")));
            a.send(&up(b"a", la.entries()[0].digest(), n, p)).unwrap();
        }
        std::fs::remove_dir(root.join("a/up")).unwrap();
        std::fs::rename(dir.0.join("other/a/up"), root.join("a/up")).unwrap();
        let mut b = SpoolEndpoint::open(&root, b"b").unwrap();
        let lb = repeats();
        lb.entries().iter().for_each(|e| b.sealed(e).unwrap());

        c.pump(&mut bus).unwrap();
        assert_eq!(b.poll().unwrap().len(), 1);
        let read = c.agent(b"a").unwrap().read as usize;
        assert!((LOOK_FRAMES..=2 * LOOK_FRAMES).contains(&read), "{read}");
        let mut looks = 1;
        while c.pump(&mut bus).unwrap().took == 0 {
            looks += 1;
        }
        // Its messages wait for the end of its tap, and then come by shares.
        assert_eq!(c.agent(b"a").unwrap().read, la.len() as u64);
        assert!((4..=10).contains(&looks), "{looks}");
        assert_eq!(c.agent(b"a").unwrap().up as usize, LOOK_MESSAGES);

        // What is written once the last look began is not looked at.
        struct Writes(SpoolCoordinator, PathBuf, LoopLog);
        impl CoordinatorBus for Writes {
            fn send_down(&mut self, a: &[u8], s: u32, m: &[u8]) -> Result<Delivery, OmError> {
                self.0.send_down(a, s, m)
            }
            fn take_up(&mut self, a: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
                self.0.take_up(a)
            }
            fn tap(&mut self, a: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
                let got = self.0.tap(a);
                if a == b"a" {
                    self.2 = grown(&self.2, vec![start(1)]);
                    let all = frames(&self.2, 0..).concat();
                    std::fs::write(&self.1, all).unwrap();
                }
                got
            }
            fn take_seat(&mut self) -> Result<Vec<Vec<u8>>, Fault> {
                self.0.take_seat()
            }
            fn no_more(&mut self) -> Result<(), Fault> {
                self.0.no_more()
            }
        }
        let mut bus = Writes(bus, tap, la);
        c.pump_rest(&mut bus).unwrap();
        assert_eq!(c.agent(b"a").unwrap().up, 40);
        let written = bus.2.len() as u64;
        assert!(c.agent(b"a").unwrap().read + 2 < written);
        let closed = c.close().unwrap();
        assert!(closed.faults.is_empty(), "{:?}", closed.faults);
        let views: [(&[u8], &LoopLog); 2] = [(b"a", &bus.2), (b"b", &lb)];
        replay_coordinator(&closed.log, &policy, &closed.store, &views).unwrap();
    }

    /// Finding COO-5: agent a opens and sends between two looks of one pump.
    #[test]
    fn a_message_never_overtakes_the_chain_it_rests_on() {
        struct Between(MemBus, Option<(LoopLog, Vec<u8>)>);
        impl Between {
            /// What a does right after the coordinator's first look at it.
            fn now(&mut self) {
                if let Some((log, message)) = self.1.take() {
                    let mut a = self.0.endpoint(b"a").unwrap();
                    a.publish(&log).unwrap();
                    a.send(&message).unwrap();
                }
            }
        }
        impl CoordinatorBus for Between {
            fn send_down(&mut self, a: &[u8], s: u32, m: &[u8]) -> Result<Delivery, OmError> {
                self.0.send_down(a, s, m)
            }
            fn take_up(&mut self, a: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
                let got = self.0.take_up(a);
                self.now();
                got
            }
            fn tap(&mut self, a: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
                let got = self.0.tap(a);
                self.now();
                got
            }
            fn take_seat(&mut self) -> Result<Vec<Vec<u8>>, Fault> {
                self.0.take_seat()
            }
        }
        let (_dir, s) = store("overtake");
        let la = loop_log(vec![opened(1)]);
        let p = up(
            b"a",
            la.entries()[0].digest(),
            1,
            BusBody::Proposal(Box::new(proposal(9, 1, "X"))),
        );
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = Between(MemBus::new(&agents()).unwrap(), Some((la, p)));
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
        let first = c.pump(&mut bus).unwrap();
        let second = c.pump(&mut bus).unwrap();
        assert_eq!(first.took + second.took, 1);
        assert!(c.faults().is_empty(), "{:?}", c.faults());
    }

    /// Findings COO-5 and COO-8: a bus hands over one entry a look, and the
    /// done of the whole chain is there from the start.
    #[test]
    fn a_long_chain_in_parts_is_read_to_its_end_before_a_message_is_looked_at() {
        struct Parts(MemBus, VecDeque<Vec<u8>>);
        impl CoordinatorBus for Parts {
            fn send_down(&mut self, a: &[u8], s: u32, m: &[u8]) -> Result<Delivery, OmError> {
                self.0.send_down(a, s, m)
            }
            fn take_up(&mut self, a: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
                self.0.take_up(a)
            }
            fn tap(&mut self, a: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
                self.1.extend(self.0.tap(a)?);
                Ok(self.1.pop_front().into_iter().collect())
            }
            fn take_seat(&mut self) -> Result<Vec<Vec<u8>>, Fault> {
                self.0.take_seat()
            }
        }
        let (_dir, s) = store("parts");
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = Parts(MemBus::new(&agents()).unwrap(), VecDeque::new());
        let mut a = bus.0.endpoint(b"a").unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
        let la = grown(&loop_log(vec![opened(1)]), vec![closing(0, 0, 0)]);
        a.publish(&la).unwrap();
        a.send(&up(b"a", la.entries()[0].digest(), 1, done(&la)))
            .unwrap();
        let p = c.pump(&mut bus).unwrap();
        assert_eq!((p.read, p.took), (2, 1), "{:?}", c.faults());
        assert!(c.faults().is_empty());
        let closed = c.close().unwrap();
        replay_coordinator(&closed.log, &policy, &closed.store, &[(b"a", &la)]).unwrap();
    }

    /// Finding COO-9: more messages than one entry can name.
    #[test]
    fn a_flood_of_messages_is_taken_in_epochs_an_entry_can_name() {
        let (_dir, s) = store("flood");
        let long = vec![vec![b'a'; 64], vec![b'b'; 64]];
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = MemBus::new(&long).unwrap();
        let mut a = bus.endpoint(&long[0]).unwrap();
        let mut c = Coordinator::open(policy, &long, s, None).unwrap();
        let la = loop_log(vec![opened(1)]);
        a.publish(&la).unwrap();
        for n in 1..=EPOCH_MEMBERS as u32 + 1 {
            let body = BusBody::Proposal(Box::new(proposal(9, n, "X")));
            a.send(&up(&long[0], la.entries()[0].digest(), n, body))
                .unwrap();
        }
        assert_eq!(c.pump(&mut bus).unwrap().took, EPOCH_MEMBERS as u32 + 1);
        let closed = c.close().unwrap();
        let read = CoordLog::decode_verified(&closed.log.encode(), closed.log.head()).unwrap();
        let accepts = read
            .entries()
            .iter()
            .filter(|e| matches!(e.body().kind, CoordKind::Accept { .. }));
        assert_eq!(accepts.count(), 2);
        replay_coordinator(&read, &policy, &closed.store, &[(&long[0], &la)]).unwrap();
    }

    /// Finding COO-3 for the seat: an act out of its place ends the seat's
    /// say, not the run.
    #[test]
    fn a_wrong_act_ends_the_seats_say_and_not_the_run() {
        let (_dir, s) = store("seat-lost");
        let policy = CoordinatorPolicy {
            seat: true,
            ..CoordinatorPolicy::with_defaults(3)
        };
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
        bus.put_seat(&seat_act(2, b"a", SeatKind::Cancel));
        // Right by its number, and after the wrong one.
        bus.put_seat(&seat_act(1, b"a", SeatKind::Cancel));
        assert_eq!(c.pump(&mut bus).unwrap().seat, 0);
        bus.put_seat(&seat_act(1, b"a", SeatKind::Cancel));
        bus.endpoint(b"b").unwrap().publish(&repeats()).unwrap();
        let p = c.pump(&mut bus).unwrap();
        assert_eq!((p.seat, p.sent), (0, 1));
        assert!(c.faults()[0].contains("the seat"), "{:?}", c.faults());
        // A record that was not closed replays and says so.
        let chains: [(&[u8], &LoopLog); 1] = [(b"b", &repeats())];
        let r = replay_coordinator(c.log(), &policy, c.store(), &chains).unwrap();
        assert!(!r.closed);
    }

    #[test]
    fn a_repeated_call_is_nudged_recorded_and_replayed() {
        let (_dir, s) = store("nudge");
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut a = bus.endpoint(b"a").unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
        let log_a = repeats();
        let sent = c.step(&mut bus, b"a", &frames(&log_a, 0..)).unwrap();
        assert_eq!(sent.len(), 1);
        let got = a.poll().unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(om_harness::digest::sha256(&got[0]), sent[0]);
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
        let r = replay_coordinator(&log, &policy, &closed.store, &[(b"a", &log_a)]).unwrap();
        assert_eq!((r.head, r.sent, r.entries), (log.head(), 1, 4));

        // Another policy: the open's policy digest differs.
        let other = CoordinatorPolicy {
            repeat_count: 4,
            ..policy
        };
        let e = replay_coordinator(&log, &other, &closed.store, &[(b"a", &log_a)])
            .unwrap_err()
            .to_string();
        assert!(e.contains("entry=0"), "{e}");
        // Another chain: the read's head differs.
        let changed = loop_log(vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, false), C(1, 1, false), C(1, 1, false)], 11),
        ]);
        let e = replay_coordinator(&log, &policy, &closed.store, &[(b"a", &changed)])
            .unwrap_err()
            .to_string();
        assert!(e.contains("entry=1") && e.contains("diverges"), "{e}");
        // No chain given for a read.
        let e = replay_coordinator(&log, &policy, &closed.store, &[])
            .unwrap_err()
            .to_string();
        assert!(e.contains("entry=1"), "{e}");
    }

    /// The `Inbox` entry of down message `seq` of digest `message`, a
    /// nudge, as the loop mints it after the reading that took it in.
    pub(crate) fn taken(message: Digest32, seq: u32) -> EntryKind {
        EntryKind::Inbox {
            message,
            body: 0x11,
            seq,
        }
    }

    #[test]
    fn a_nudge_taken_in_and_ignored_becomes_an_order_and_replays() {
        let (_dir, s) = store("order");
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut a = bus.endpoint(b"a").unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
        let first = repeats();
        let nudge = c.step(&mut bus, b"a", &frames(&first, 0..)).unwrap()[0];
        let mut kinds = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, false), C(1, 1, false), C(1, 1, false)], 10),
            start(2),
            taken(nudge, 1),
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
        replay_coordinator(&closed.log, &policy, &closed.store, &[(b"a", &third)]).unwrap();
        // The same record against a chain whose `Inbox` entry names another
        // message: the read of it differs, and so would the order.
        let mut other = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, false), C(1, 1, false), C(1, 1, false)], 10),
            start(2),
            taken(d(99), 1),
            turn(2, &[C(1, 1, false)], 20),
        ];
        other.push(start(3));
        other.push(turn(3, &[C(1, 1, false)], 30));
        let e = replay_coordinator(
            &closed.log,
            &policy,
            &closed.store,
            &[(b"a", &loop_log(other))],
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("entry=3"), "{e}");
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
            grant: None,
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
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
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
        let d1 = om_harness::digest::sha256(&p1);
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
            verdict_of(&eb.poll().unwrap()[0], om_harness::digest::sha256(&q1)),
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
        let d2 = om_harness::digest::sha256(&p2);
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
        let Verdict::Stop(text) =
            verdict_of(&eb.poll().unwrap()[0], om_harness::digest::sha256(&q2))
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
        )
        .unwrap();
    }

    fn seat_act(seq: u32, agent: &[u8], kind: SeatKind) -> Vec<u8> {
        SeatAct {
            principal: d(200),
            seq,
            agent: agent.to_vec(),
            kind,
        }
        .encode()
        .unwrap()
    }

    #[test]
    fn the_seat_nudges_orders_answers_and_cancels_through_the_chain_and_replays() {
        let (_dir, s) = store("seat");
        let policy = CoordinatorPolicy {
            answerer: AnswererPolicy::Seat,
            seat: true,
            ..CoordinatorPolicy::with_defaults(3)
        };
        // The seat's policy is version 2 and reads back; one without the
        // seat keeps version 1's bytes.
        let bytes = policy.encode().unwrap();
        assert_eq!(&bytes[15..17], &2u16.to_le_bytes());
        assert_eq!(CoordinatorPolicy::decode(&bytes).unwrap(), policy);
        assert_eq!(
            &CoordinatorPolicy::with_defaults(3).encode().unwrap()[15..17],
            &1u16.to_le_bytes()
        );
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut ea = bus.endpoint(b"a").unwrap();
        let mut eb = bus.endpoint(b"b").unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
        let la = loop_log(vec![opened(1)]);
        let lb = loop_log(vec![opened(2)]);
        c.step(&mut bus, b"a", &frames(&la, 0..)).unwrap();
        c.step(&mut bus, b"b", &frames(&lb, 0..)).unwrap();
        let ra = la.entries()[0].digest();

        // A nudge in the person's words: the seat signal, no evidence.
        bus.put_seat(&seat_act(
            1,
            b"a",
            SeatKind::Nudge {
                text: b"check the empty input first".to_vec(),
            },
        ));
        let p = c.pump(&mut bus).unwrap();
        assert_eq!((p.seat, p.sent), (1, 1));
        let got = ea.poll().unwrap();
        let nudge = om_harness::digest::sha256(&got[0]);
        match decode_down(&got[0]).body {
            BusBody::Nudge {
                signal,
                evidence,
                text,
            } => {
                assert_eq!(signal, Signal::Seat);
                assert!(evidence.is_empty());
                assert_eq!(text, b"check the empty input first");
            }
            other => panic!("{other:?}"),
        }

        // An order must follow a nudge sent to that agent.
        let no = c.seat(
            &mut bus,
            &seat_act(2, b"a", SeatKind::Order { nudge: d(9) }),
        );
        assert_eq!(no.unwrap(), Err(SeatRefusal::NoNudge));
        assert!(ea.poll().unwrap().is_empty());
        c.seat(&mut bus, &seat_act(3, b"a", SeatKind::Order { nudge }))
            .unwrap()
            .unwrap();
        assert!(matches!(
            decode_down(&ea.poll().unwrap()[0]).body,
            BusBody::Order {
                signal: Signal::Seat,
                ..
            }
        ));

        // A proposal is not answered by the coordinator under the seat; the
        // seat answers it, once.
        let p1 = up(
            b"a",
            ra,
            1,
            BusBody::Proposal(Box::new(proposal(9, 1, "approach X"))),
        );
        let d1 = om_harness::digest::sha256(&p1);
        assert_eq!(c.take(&mut bus, b"a", &p1).unwrap(), None);
        assert!(ea.poll().unwrap().is_empty());
        let amend = Verdict::Amend(b"keep the parser as it is".to_vec());
        c.seat(
            &mut bus,
            &seat_act(
                4,
                b"a",
                SeatKind::Answer {
                    proposal: d1,
                    verdict: amend.clone(),
                },
            ),
        )
        .unwrap()
        .unwrap();
        assert_eq!(verdict_of(&ea.poll().unwrap()[0], d1), amend);
        let answer = SeatKind::Answer {
            proposal: d1,
            verdict: Verdict::Approve,
        };
        let no = c.seat(&mut bus, &seat_act(5, b"a", answer));
        assert_eq!(no.unwrap(), Err(SeatRefusal::NoProposal));
        assert!(ea.poll().unwrap().is_empty());

        // Out of its sequence it is no act of the seat's; to an agent not
        // watched it is refused, and the run goes on.
        let e = c
            .seat(&mut bus, &seat_act(9, b"b", SeatKind::Cancel))
            .unwrap_err()
            .to_string();
        assert!(e.contains("not the seat's next"), "{e}");
        let no = c.seat(&mut bus, &seat_act(6, b"z", SeatKind::Cancel));
        assert_eq!(no.unwrap(), Err(SeatRefusal::NoAgent));
        c.seat(&mut bus, &seat_act(7, b"b", SeatKind::Cancel))
            .unwrap()
            .unwrap();
        assert!(matches!(
            decode_down(&eb.poll().unwrap()[0]).body,
            BusBody::Cancel
        ));
        // Too late: it came after the agent said that it was done.
        let done = BusBody::Done {
            head: d(77),
            entries: 9,
        };
        c.take(&mut bus, b"a", &up(b"a", ra, 2, done)).unwrap();
        bus.put_seat(&seat_act(8, b"a", SeatKind::Cancel));
        let p = c.pump(&mut bus).unwrap();
        assert_eq!((p.seat, p.sent), (1, 0));
        assert!(ea.poll().unwrap().is_empty());
        assert_eq!(c.seat_taken(), 8);

        let closed = c.close().unwrap();
        let seats = closed
            .log
            .entries()
            .iter()
            .filter(|e| matches!(e.body().kind, CoordKind::Seat { .. }))
            .count();
        assert_eq!(seats, 4);
        // The chain reads back verified, and replay rebuilds every send from
        // the stored acts.
        let read = CoordLog::decode_verified(&closed.log.encode(), closed.log.head()).unwrap();
        assert_eq!(read.len(), closed.log.len());
        let r = replay_coordinator(
            &closed.log,
            &policy,
            &closed.store,
            &[(b"a", &la), (b"b", &lb)],
        )
        .unwrap();
        assert_eq!(r.head, closed.log.head());
        // The refusal is the rule's and not the record's word: under another
        // reason the same act is not what the coordinator made.
        let mut other = CoordLog::default();
        for e in closed.log.entries() {
            let mut kind = e.body().kind.clone();
            if let CoordKind::SeatRefused { seq: 8, why, .. } = &mut kind {
                *why = SeatRefusal::NoNudge;
            }
            other.mint(kind).unwrap();
        }
        let e = replay_coordinator(&other, &policy, &closed.store, &[(b"a", &la), (b"b", &lb)]);
        assert!(e.unwrap_err().to_string().contains("entry="));
    }

    #[test]
    fn the_seat_is_refused_where_the_policy_has_it_off() {
        let (_dir, s) = store("seat-off");
        let policy = CoordinatorPolicy::with_defaults(3);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
        let la = loop_log(vec![opened(1)]);
        c.step(&mut bus, b"a", &frames(&la, 0..)).unwrap();
        let e = c
            .seat(&mut bus, &seat_act(1, b"a", SeatKind::Cancel))
            .unwrap_err()
            .to_string();
        assert!(e.contains("seat off"), "{e}");
        // A seat answer needs the seat as the answerer, not only the seat.
        let (_dir2, s2) = store("seat-rule");
        let policy = CoordinatorPolicy {
            seat: true,
            ..CoordinatorPolicy::with_defaults(3)
        };
        let mut c = Coordinator::open(policy, &agents(), s2, None).unwrap();
        c.step(&mut bus, b"a", &frames(&la, 0..)).unwrap();
        let answer = SeatKind::Answer {
            proposal: d(5),
            verdict: Verdict::Approve,
        };
        let no = c.seat(&mut bus, &seat_act(1, b"a", answer));
        assert_eq!(no.unwrap(), Err(SeatRefusal::NotTheAnswerer));
        // An agent whose chain was not read yet has no run to be nudged in.
        let no = c.seat(&mut bus, &seat_act(2, b"b", SeatKind::Cancel));
        assert_eq!(no.unwrap(), Err(SeatRefusal::AgentNotOpen));
        // The seat as the answerer with the seat off is not a policy.
        let bad = CoordinatorPolicy {
            answerer: AnswererPolicy::Seat,
            ..CoordinatorPolicy::with_defaults(3)
        };
        assert!(bad.encode().unwrap_err().to_string().contains("seat off"));
    }

    /// Finding H-02: one race, run with the failing agent named `failer`
    /// and the copying agent `copier`. Epoch 1: the failer proposes X.
    /// Epoch 2, together: the failer proposes Y (so X failed) and the copier
    /// proposes X. `pumped` takes each epoch through `pump`; otherwise the
    /// messages are taken one by one in name order, the rule before
    /// 2026-12-23. Gives the copier's verdict and the accepted epochs.
    fn race(failer: &[u8], copier: &[u8], bound: u32, pumped: bool) -> (Verdict, Vec<u64>) {
        let (_dir, s) = store(&format!(
            "race-{}-{bound}-{pumped}",
            String::from_utf8_lossy(failer)
        ));
        let policy = CoordinatorPolicy::with_defaults(bound);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut ef = bus.endpoint(failer).unwrap();
        let mut ek = bus.endpoint(copier).unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
        let lf = loop_log(vec![opened(1)]);
        let lk = loop_log(vec![opened(2)]);
        c.step(&mut bus, failer, &frames(&lf, 0..)).unwrap();
        c.step(&mut bus, copier, &frames(&lk, 0..)).unwrap();
        let (rf, rk) = (lf.entries()[0].digest(), lk.entries()[0].digest());
        let msg = |who: &[u8], run, seq, approach: &str| {
            up(
                who,
                run,
                seq,
                BusBody::Proposal(Box::new(proposal(9, seq, approach))),
            )
        };
        let p1 = msg(failer, rf, 1, "approach X");
        let p2 = msg(failer, rf, 2, "approach Y");
        let q1 = msg(copier, rk, 1, "approach X");
        if pumped {
            ef.send(&p1).unwrap();
            c.pump(&mut bus).unwrap();
            ef.send(&p2).unwrap();
            ek.send(&q1).unwrap();
            c.pump(&mut bus).unwrap();
        } else {
            c.take(&mut bus, failer, &p1).unwrap();
            let mut second = [(failer, &p2), (copier, &q1)];
            second.sort_by_key(|(who, _)| who.to_vec());
            for (who, m) in second {
                c.take(&mut bus, who, m).unwrap();
            }
        }
        ef.poll().unwrap();
        let got = ek.poll().unwrap();
        assert_eq!(got.len(), 1);
        let verdict = verdict_of(&got[0], om_harness::digest::sha256(&q1));
        let closed = c.close().unwrap();
        let epochs = closed
            .log
            .entries()
            .iter()
            .filter_map(|e| match &e.body().kind {
                CoordKind::Accept { epoch, .. } => Some(*epoch),
                _ => None,
            })
            .collect();
        let (fa, ca): (&[u8], &[u8]) = (failer, copier);
        replay_coordinator(&closed.log, &policy, &closed.store, &[(fa, &lf), (ca, &lk)]).unwrap();
        (verdict, epochs)
    }

    #[test]
    fn a_verdict_does_not_depend_on_which_agent_is_named_first() {
        // The finding, shown: taken one by one in name order, the copier's
        // X is amended when the failer's name sorts first (its redesign is
        // taken first) and approved when it sorts second.
        let (first, _) = race(b"a", b"b", 8, false);
        let (second, _) = race(b"b", b"a", 8, false);
        assert!(matches!(first, Verdict::Amend(_)), "{first:?}");
        assert_eq!(second, Verdict::Approve);

        // Through pump: both arrive in epoch 2 and each reads only epoch 1,
        // where X had not failed. Approved under both namings.
        for (failer, copier) in [(b"a", b"b"), (b"b", b"a")] {
            let (v, epochs) = race(failer, copier, 8, true);
            assert_eq!(v, Verdict::Approve);
            assert_eq!(epochs, [1, 2]);
        }

        // The redesign bound counts an epoch whole: with a bound of 2, the
        // second epoch's two proposals make 3, so each is stopped under both
        // namings (one by one in name order, the first of them was
        // answered as if alone).
        for (failer, copier) in [(b"a", b"b"), (b"b", b"a")] {
            let (v, _) = race(failer, copier, 2, true);
            assert!(matches!(v, Verdict::Stop(_)), "{v:?}");
        }
        let (alone, _) = race(b"b", b"a", 2, false);
        assert_eq!(alone, Verdict::Approve);
    }

    #[test]
    fn an_epoch_is_taken_whole_and_in_its_accepted_order() {
        let (_dir, s) = store("epoch-order");
        let policy = CoordinatorPolicy::with_defaults(8);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
        let la = loop_log(vec![opened(1)]);
        let lb = loop_log(vec![opened(2)]);
        c.step(&mut bus, b"a", &frames(&la, 0..)).unwrap();
        c.step(&mut bus, b"b", &frames(&lb, 0..)).unwrap();
        let (ra, rb) = (la.entries()[0].digest(), lb.entries()[0].digest());
        let pa = up(
            b"a",
            ra,
            1,
            BusBody::Proposal(Box::new(proposal(9, 1, "approach X"))),
        );
        let pb = up(
            b"b",
            rb,
            1,
            BusBody::Proposal(Box::new(proposal(9, 1, "approach Z"))),
        );
        c.accept(&[(b"a".to_vec(), pa.clone()), (b"b".to_vec(), pb.clone())])
            .unwrap();
        // Out of order, a read, another epoch and a close are refused while
        // the epoch has messages left.
        let e = c.take(&mut bus, b"b", &pb).unwrap_err().to_string();
        assert!(e.contains("not the next message its epoch accepted"), "{e}");
        let e = c
            .step(&mut bus, b"a", &frames(&la, 0..))
            .unwrap_err()
            .to_string();
        assert!(e.contains("while an epoch still has messages"), "{e}");
        assert!(c.accept(&[(b"a".to_vec(), pa.clone())]).is_err());
        c.take(&mut bus, b"a", &pa).unwrap();
        let e = c.mint_close().unwrap_err().to_string();
        assert!(e.contains("while an epoch still has messages"), "{e}");
        c.take(&mut bus, b"b", &pb).unwrap();
        let closed = c.close().unwrap();

        // The verified log refuses the same disorder in a chain: the takes
        // of the epoch swapped.
        let entries = closed.log.entries();
        let kinds: Vec<CoordKind> = entries.iter().map(|e| e.body().kind.clone()).collect();
        let at = |want: &[u8]| {
            kinds
                .iter()
                .position(|k| matches!(k, CoordKind::Took { agent, .. } if agent == want))
                .unwrap()
        };
        let (ta, tb) = (at(b"a"), at(b"b"));
        let mut swapped = CoordLog::default();
        let mut refused = None;
        for (j, k) in kinds.iter().enumerate() {
            let k = if j == ta {
                kinds[tb].clone()
            } else if j == tb {
                kinds[ta].clone()
            } else {
                k.clone()
            };
            if let Err(e) = swapped.mint(k) {
                refused = Some(e.to_string());
                break;
            }
        }
        let refused = refused.expect("a swapped epoch is refused");
        assert!(
            refused.contains("not the next message its epoch accepted"),
            "{refused}"
        );

        // A record that ends inside an epoch: replay refuses it.
        let mut cut = CoordLog::default();
        for k in kinds.iter().take(ta) {
            cut.mint(k.clone()).unwrap();
        }
        let e = replay_coordinator(&cut, &policy, &closed.store, &[(b"a", &la), (b"b", &lb)])
            .unwrap_err()
            .to_string();
        assert!(e.contains("the record ends inside an epoch"), "{e}");
    }

    #[test]
    fn an_amend_names_the_failed_precedent() {
        let (_dir, s) = store("amend");
        let policy = CoordinatorPolicy::with_defaults(8);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut eb = bus.endpoint(b"b").unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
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
        let Verdict::Amend(text) =
            verdict_of(&eb.poll().unwrap()[0], om_harness::digest::sha256(&q))
        else {
            panic!("not an amend")
        };
        let text = String::from_utf8(text).unwrap();
        assert!(text.contains("agent a"), "{text}");
        assert!(
            text.contains(&om_harness::digest::sha256(&p1).to_string()),
            "{text}"
        );
        assert!(
            text.contains(&om_harness::digest::sha256(&p2).to_string()),
            "{text}"
        );
    }

    #[test]
    fn up_messages_out_of_their_rules_are_refused_naming_why() {
        let (_dir, s) = store("refuse");
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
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
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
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
            assert!(Coordinator::open(policy, &names, s, None).is_err());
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
            let mut c = Coordinator::open(policy, &agents(), s, Some(answerer)).unwrap();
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
                verdict_of(&got[0], om_harness::digest::sha256(&p1)),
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
        replay_coordinator(&closed.log, &policy, &closed.store, &[(b"a", &la)]).unwrap();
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
            Some(ModelAnswerer::new(&mut wrong, sampling(), 1)),
        )
        .err()
        .unwrap()
        .to_string();
        assert!(e.contains("identity"), "{e}");
        let (_d2, s2) = store("m2");
        assert!(Coordinator::open(model_policy, &agents(), s2, None).is_err());
        let (_d3, s3) = store("m3");
        assert!(Coordinator::open(
            CoordinatorPolicy::with_defaults(8),
            &agents(),
            s3,
            Some(ModelAnswerer::new(&mut wrong, sampling(), 1)),
        )
        .is_err());
    }

    #[test]
    fn a_closed_or_done_agent_is_not_nudged() {
        let (_dir, s) = store("quiet");
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
        let log = loop_log(vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, false), C(1, 1, false), C(1, 1, false)], 10),
            EntryKind::Close {
                outcome: om_harness::ir::harness_loop::LoopOutcome::Stalled,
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
        // A chain that goes on after its close is refused. No log holds
        // such an entry, so the frame is written by hand.
        let after = frame_of(log.head(), 4, start(2)).0;
        let e = c.step(&mut bus, b"a", &[after]).unwrap_err().to_string();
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
    // ---------------------------------------------------------------
    // Crash at every boundary (findings H-01 and H-03, 2026-12-23).

    use super::super::log::read_journal;
    use super::super::spool::{
        file_name, read_recorded_tap, read_tap, read_tap_chain, SpoolCoordinator, SpoolEndpoint,
    };
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    /// A kind of effect a coordinator has on disk.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Effect {
        Put,
        Journal,
        Send,
    }

    /// The effects a coordinator has on disk (store puts, journal appends,
    /// down sends), counted down; the one that finds the count at zero
    /// fails as a dead process's would: nothing of it happens, or (a
    /// `torn` send) half of it, a `.tmp-` file and no name.
    #[derive(Clone)]
    struct Crash {
        left: Rc<Cell<u32>>,
        /// The count `left` began at.
        from: u32,
        torn: bool,
        /// Every put and send asked for: the effects done before it, and
        /// whether it was refused. The journal counts `left` down itself
        /// (`Journal::fail_after`), so an append is not in this list.
        asked: Rc<RefCell<Vec<(u32, Effect, bool)>>>,
    }

    impl Crash {
        fn never() -> Crash {
            Crash::at(u32::MAX, false)
        }

        fn at(k: u32, torn: bool) -> Crash {
            Crash {
                left: Rc::new(Cell::new(k)),
                from: k,
                torn,
                asked: Rc::default(),
            }
        }

        /// True when this effect is the one that dies.
        fn dies(&self, effect: Effect) -> bool {
            let dead = self.left.get() == 0;
            self.asked.borrow_mut().push((self.used(), effect, dead));
            if !dead {
                self.left.set(self.left.get() - 1);
            }
            dead
        }

        fn used(&self) -> u32 {
            self.from - self.left.get()
        }

        /// The kind of each effect done, in order: the puts and sends are
        /// where they were asked for, and the rest are journal appends.
        fn kinds(&self) -> Vec<Effect> {
            let mut kinds = vec![Effect::Journal; usize::try_from(self.used()).unwrap()];
            for (before, effect, refused) in self.asked.borrow().iter() {
                assert!(!refused, "an effect done was not refused");
                kinds[usize::try_from(*before).unwrap()] = *effect;
            }
            kinds
        }

        /// The kind of the effect the process died in, given the error its
        /// last call returned. A dead process does nothing more: exactly
        /// one effect was refused, and the error is that effect's own.
        fn death(&self, error: &str) -> Effect {
            let refused: Vec<Effect> = self
                .asked
                .borrow()
                .iter()
                .filter(|a| a.2)
                .map(|a| a.1)
                .collect();
            assert_eq!(self.left.get(), 0, "it died before its count: {error}");
            match refused.as_slice() {
                [] => {
                    assert!(error.contains(JOURNAL_DIED), "{error}");
                    Effect::Journal
                }
                [one] => {
                    assert!(error.contains(DIED), "after a refused {one:?}: {error}");
                    *one
                }
                more => panic!("effects asked of a dead process: {more:?} ({error})"),
            }
        }
    }

    const DIED: &str = "test: the coordinator process died here";
    /// The sentence of `Journal::fail_after` (`log.rs`).
    const JOURNAL_DIED: &str = "test: the process died before this entry reached the journal";

    fn died() -> OmError {
        OmError::Refused(DIED.into())
    }

    /// The directory store behind a gate that dies with the crash: the
    /// store is sealed, so the gate is `om-harness`'s.
    type CrashStore = GatedStore<DirStore, Box<dyn FnMut() -> Result<(), OmError>>>;

    struct CrashBus {
        inner: SpoolCoordinator,
        crash: Crash,
    }

    impl CoordinatorBus for CrashBus {
        fn send_down(
            &mut self,
            agent: &[u8],
            seq: u32,
            message: &[u8],
        ) -> Result<Delivery, OmError> {
            if self.crash.dies(Effect::Send) {
                if self.crash.torn {
                    let name = super::super::spool::file_name(
                        u64::from(seq),
                        &om_harness::digest::sha256(message),
                    );
                    let dir = self
                        .inner
                        .root()
                        .join(String::from_utf8_lossy(agent).as_ref());
                    std::fs::write(dir.join("down").join(format!(".tmp-{name}")), &message[..1])
                        .unwrap();
                }
                return Err(died());
            }
            self.inner.send_down(agent, seq, message)
        }

        fn take_up(&mut self, agent: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
            self.inner.take_up(agent)
        }

        fn tap(&mut self, agent: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
            self.inner.tap(agent)
        }

        fn take_seat(&mut self) -> Result<Vec<Vec<u8>>, Fault> {
            self.inner.take_seat()
        }
    }

    /// The brigade the crash cases run: what the agents write before each
    /// pump of the coordinator (phase 0: their chains; then two rounds of
    /// proposals, the second amended on the first's precedent; then done).
    struct Brigade {
        root: PathBuf,
        la: LoopLog,
        lb: LoopLog,
        ea: SpoolEndpoint,
        eb: SpoolEndpoint,
    }

    const PHASES: usize = 4;

    impl Brigade {
        fn new(root: &Path) -> Brigade {
            let la = repeats();
            let lb = loop_log(vec![opened(2)]);
            Brigade {
                root: root.to_path_buf(),
                ea: SpoolEndpoint::open(root, b"a").unwrap(),
                eb: SpoolEndpoint::open(root, b"b").unwrap(),
                la,
                lb,
            }
        }

        fn write(&mut self, phase: usize) {
            let (ra, rb) = (self.la.entries()[0].digest(), self.lb.entries()[0].digest());
            let p = |n, a: &str| BusBody::Proposal(Box::new(proposal(9, n, a)));
            match phase {
                0 => {
                    for e in self.la.entries() {
                        self.ea.sealed(e).unwrap();
                    }
                    for e in self.lb.entries() {
                        self.eb.sealed(e).unwrap();
                    }
                }
                1 => {
                    self.ea.send(&up(b"a", ra, 1, p(1, "approach X"))).unwrap();
                    self.eb.send(&up(b"b", rb, 1, p(1, "approach X"))).unwrap();
                }
                2 => {
                    self.ea.send(&up(b"a", ra, 2, p(2, "approach Y"))).unwrap();
                    self.eb.send(&up(b"b", rb, 2, p(2, "approach X"))).unwrap();
                }
                3 => {
                    self.la = grown(&self.la, vec![closing(1, 3, 10)]);
                    self.lb = grown(&self.lb, vec![closing(0, 0, 0)]);
                    self.ea.sealed(self.la.entries().last().unwrap()).unwrap();
                    self.eb.sealed(self.lb.entries().last().unwrap()).unwrap();
                    self.ea.send(&up(b"a", ra, 3, done(&self.la))).unwrap();
                    self.eb.send(&up(b"b", rb, 3, done(&self.lb))).unwrap();
                }
                _ => unreachable!(),
            }
        }

        /// Every file name of each agent's down queue, in order.
        fn down(&self) -> Vec<Vec<String>> {
            [b"a", b"b"]
                .iter()
                .map(|a| {
                    let mut v: Vec<String> = std::fs::read_dir(
                        self.root
                            .join(String::from_utf8_lossy(*a).as_ref())
                            .join("down"),
                    )
                    .unwrap()
                    .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                    .collect();
                    v.sort();
                    v
                })
                .collect()
        }
    }

    struct Ended {
        log: Vec<u8>,
        down: Vec<Vec<String>>,
        /// The kind of each effect the first life did, in order.
        effects: Vec<Effect>,
        /// The kind of the effect the first life died in, if it died.
        death: Option<Effect>,
        recovery: Option<(Recovery, Reconciled)>,
    }

    /// Runs the brigade with a coordinator that dies at `crash`, then (if it
    /// died) recovers it from disk alone and runs the brigade to its end.
    fn run_brigade(tag: &str, crash: Crash) -> Ended {
        let (dir, _) = store(tag);
        let root = dir.0.join("spool");
        let journal = dir.0.join("coord.log");
        let policy = CoordinatorPolicy::with_defaults(8);
        let mut brigade = Brigade::new(&root);
        let store_at = |crash: &Crash| -> CrashStore {
            let crash = crash.clone();
            GatedStore::new(
                DirStore::open(dir.0.join("store")).unwrap(),
                Box::new(move || {
                    if crash.dies(Effect::Put) {
                        Err(died())
                    } else {
                        Ok(())
                    }
                }),
            )
        };
        let bus = SpoolCoordinator::open(&root, &agents()).unwrap();
        let mut bus = CrashBus {
            inner: bus,
            crash: crash.clone(),
        };
        // The first life: until the process dies, or to the end.
        let mut phase = 0;
        let mut first = (|| -> Result<Coordinator<'static, CrashStore>, OmError> {
            let mut c =
                Coordinator::open_journaled(policy, &agents(), store_at(&crash), None, &journal)?;
            if let Some(j) = &mut c.journal {
                j.fail_after = Some(crash.left.clone());
            }
            Ok(c)
        })();
        // The error the first life ended in, if it died.
        let mut died = first.as_ref().err().map(|e| e.to_string());
        let mut written = false;
        while died.is_none() && phase < PHASES {
            brigade.write(phase);
            written = true;
            let c = first.as_mut().unwrap();
            match c.pump(&mut bus) {
                Err(e) => died = Some(e.to_string()),
                Ok(_) => {
                    phase += 1;
                    written = false;
                }
            }
        }
        let death = died.as_deref().map(|error| crash.death(error));
        let effects = match death {
            None => crash.kinds(),
            Some(_) => Vec::new(),
        };
        let mut recovery = None;
        let closed = if death.is_none() {
            first.unwrap().close().unwrap()
        } else {
            // Everything in memory is gone with the process.
            drop(first);
            drop(bus);
            let none = Crash::never();
            let chains: Vec<(Vec<u8>, LoopLog)> = agents()
                .into_iter()
                .filter_map(|a| read_tap_chain(&root, &a).unwrap().map(|l| (a, l)))
                .collect();
            let given: Vec<(&[u8], &LoopLog)> =
                chains.iter().map(|(a, l)| (a.as_slice(), l)).collect();
            let (mut c, r) =
                Coordinator::recover(&journal, policy, &agents(), store_at(&none), None, &given)
                    .unwrap();
            let (side, _) = SpoolCoordinator::reopen(&root, &c.positions()).unwrap();
            let mut bus = CrashBus {
                inner: side,
                crash: none,
            };
            let rec = c.reconcile(&mut bus).unwrap();
            recovery = Some((r, rec));
            // The pump the process died in, again; then the rest.
            if written {
                c.pump(&mut bus).unwrap();
                phase += 1;
            }
            while phase < PHASES {
                brigade.write(phase);
                c.pump(&mut bus).unwrap();
                phase += 1;
            }
            c.close().unwrap()
        };
        // The journal is the chain's log file, as it is.
        let on_disk = std::fs::read(&journal).unwrap();
        assert_eq!(on_disk, closed.log.encode(), "{tag}");
        let inner = closed.store.inner();
        replay_coordinator(
            &CoordLog::decode_verified(&on_disk, closed.log.head()).unwrap(),
            &policy,
            inner,
            &[(b"a", &brigade.la), (b"b", &brigade.lb)],
        )
        .unwrap();
        Ended {
            log: on_disk,
            down: brigade.down(),
            effects,
            death,
            recovery,
        }
    }

    #[test]
    fn a_coordinator_killed_at_any_effect_recovers_with_nothing_lost_or_sent_twice() {
        let whole = run_brigade("crash-none", Crash::never());
        assert!(whole.recovery.is_none());
        // The run the cases are measured against: nudge, four answers.
        assert_eq!(whole.down.iter().map(Vec::len).collect::<Vec<_>>(), [3, 2]);
        // Every kind of effect is in the run, so the cases below kill the
        // coordinator at a put, at a journal append and at a send.
        let n = whole.effects.len();
        assert!(n >= 20, "effects={n}");
        for kind in [Effect::Put, Effect::Journal, Effect::Send] {
            assert!(
                whole.effects.contains(&kind),
                "{kind:?}: {:?}",
                whole.effects
            );
        }
        let mut sent_again = 0;
        let mut already_there = 0;
        let mut completed = 0;
        for torn in [false, true] {
            for (k, kind) in whole.effects.iter().enumerate() {
                let tag = format!("crash-{k}-{torn}");
                let got = run_brigade(&tag, Crash::at(u32::try_from(k).unwrap(), torn));
                // It died in that effect and did nothing after it (the
                // checks are in `Crash::death`).
                assert_eq!(got.death, Some(*kind), "{tag}");
                // The same chain, byte for byte; the same down files, each
                // once, and no temporary file left.
                assert_eq!(got.log, whole.log, "{tag}");
                assert_eq!(got.down, whole.down, "{tag}");
                let (r, rec) = got.recovery.expect("it died");
                sent_again += rec.sent_again;
                already_there += rec.already_there;
                completed += r.completed;
            }
        }
        // Every kind of recovery happened somewhere in the matrix: a
        // persisted message sent again, a delivered one left as it was, an
        // operation finished by the recovery.
        assert!(sent_again > 0 && already_there > 0 && completed > 0);
    }

    #[test]
    fn a_torn_journal_tail_and_a_journal_from_another_run_are_handled() {
        let (dir, _) = store("torn-tail");
        let root = dir.0.join("spool");
        let journal = dir.0.join("coord.log");
        let policy = CoordinatorPolicy::with_defaults(8);
        let mut brigade = Brigade::new(&root);
        let mut bus = SpoolCoordinator::open(&root, &agents()).unwrap();
        let mut c = Coordinator::open_journaled(
            policy,
            &agents(),
            DirStore::open(dir.0.join("store")).unwrap(),
            None,
            &journal,
        )
        .unwrap();
        brigade.write(0);
        c.pump(&mut bus).unwrap();
        let held = c.log().len();
        drop(c);
        // Half of a next frame, as a write the process did not finish.
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&journal)
            .unwrap();
        std::io::Write::write_all(&mut f, &[9, 0, 0, 0, 1, 2]).unwrap();
        drop(f);
        let chains = [
            (b"a".as_slice(), &brigade.la),
            (b"b".as_slice(), &brigade.lb),
        ];
        let (c, r) = Coordinator::recover(
            &journal,
            policy,
            &agents(),
            DirStore::open(dir.0.join("store")).unwrap(),
            None,
            &chains,
        )
        .unwrap();
        assert_eq!((r.entries_on_disk, r.torn_bytes, r.completed), (held, 6, 0));
        assert_eq!(std::fs::read(r.torn_kept.unwrap()).unwrap().len(), 6);
        // It closes and dies before anyone notes the head: the next recovery
        // finds the close, adds nothing and names the same head.
        let head = c.close().unwrap().log.head();
        let (c, r) = Coordinator::recover(
            &journal,
            policy,
            &agents(),
            DirStore::open(dir.0.join("store")).unwrap(),
            None,
            &chains,
        )
        .unwrap();
        assert_eq!((r.entries_on_disk, r.completed), (held + 1, 0));
        assert_eq!(c.close().unwrap().log.head(), head);
        assert_eq!(read_journal(&journal).unwrap().log.len(), held + 1);
        // Another policy, or other agents: refused, naming why.
        let other = CoordinatorPolicy::with_defaults(9);
        let e = Coordinator::recover(
            &journal,
            other,
            &agents(),
            DirStore::open(dir.0.join("store")).unwrap(),
            None,
            &chains,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(e.contains("another policy"), "{e}");
        // A chain that is not the one the journal read: refused at the entry.
        let changed = loop_log(vec![opened(3)]);
        let e = Coordinator::recover(
            &journal,
            policy,
            &agents(),
            DirStore::open(dir.0.join("store")).unwrap(),
            None,
            &[(b"a".as_slice(), &brigade.la), (b"b".as_slice(), &changed)],
        )
        .err()
        .unwrap()
        .to_string();
        assert!(e.contains("diverges"), "{e}");
    }

    #[test]
    fn recovery_beside_a_live_coordinator_is_refused_and_changes_nothing() {
        let (dir, s) = store("beside");
        let journal = dir.0.join("coord.log");
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut bus = MemBus::new(&agents()).unwrap();
        let la = repeats();
        let mut c = Coordinator::open_journaled(policy, &agents(), s, None, &journal).unwrap();
        c.step(&mut bus, b"a", &frames(&la, 0..1)).unwrap();
        let recover = || {
            let s = DirStore::open(&dir.0).unwrap();
            Coordinator::recover(&journal, policy, &agents(), s, None, &[(b"a", &la)])
        };
        let before = std::fs::read(&journal).unwrap();
        let e = recover().err().unwrap().to_string();
        assert!(e.contains("live coordinator"), "{e}");
        assert_eq!(std::fs::read(&journal).unwrap(), before);
        // The first goes on, and once it is gone recovery works; the
        // recovered one holds the journal in its turn.
        c.step(&mut bus, b"a", &frames(&la, 1..)).unwrap();
        let held = c.log().clone();
        assert!(held.len() > 2);
        drop(c);
        let (second, r) = recover().unwrap();
        assert_eq!((second.log(), r.completed), (&held, 0));
        assert!(recover().is_err());
        let closed = second.close().unwrap();
        CoordLog::read_verified(&journal, closed.log.head()).unwrap();
    }

    #[test]
    fn a_journal_with_no_entry_is_begun_again() {
        let policy = CoordinatorPolicy::with_defaults(8);
        let whole = {
            let (dir, s) = store("begun-whole");
            let journal = dir.0.join("coord.log");
            Coordinator::open_journaled(policy, &agents(), s, None, &journal).unwrap();
            std::fs::read(&journal).unwrap()
        };
        // No byte, half a header, the header alone, half of the first entry.
        for cut in [0, 5, 14, 40] {
            let (dir, s) = store("begun-again");
            let journal = dir.0.join("coord.log");
            std::fs::write(&journal, &whole[..cut]).unwrap();
            let (c, r) = Coordinator::recover(&journal, policy, &agents(), s, None, &[]).unwrap();
            assert!(r.began_again && r.completed == 1, "cut={cut}");
            assert_eq!(c.log().len(), 1);
            assert_eq!(std::fs::read(&journal).unwrap(), whole, "cut={cut}");
        }
    }

    #[test]
    fn delivery_states_follow_the_disk_and_the_agents_chains() {
        let (dir, _) = store("states");
        let root = dir.0.join("spool");
        let policy = CoordinatorPolicy::with_defaults(8);
        let mut brigade = Brigade::new(&root);
        let mut bus = SpoolCoordinator::open(&root, &agents()).unwrap();
        let mut c = Coordinator::open_journaled(
            policy,
            &agents(),
            DirStore::open(dir.0.join("store")).unwrap(),
            None,
            &dir.0.join("coord.log"),
        )
        .unwrap();
        brigade.write(0);
        c.pump(&mut bus).unwrap();
        brigade.write(1);
        c.pump(&mut bus).unwrap();
        // a acknowledges its nudge (place 1) in its chain; b's answer's file
        // is removed, as if never delivered.
        let nudge = match &c.log().entries()[2].body().kind {
            CoordKind::Sent {
                message, seq: 1, ..
            } => *message,
            other => panic!("{other:?}"),
        };
        let la = grown(&brigade.la, vec![taken(nudge, 1)]);
        let b_down = root.join("b/down");
        for e in std::fs::read_dir(&b_down).unwrap() {
            std::fs::remove_file(e.unwrap().path()).unwrap();
        }
        let mut on_disk = |agent: &[u8], seq: u32, message: Digest32| -> Result<bool, OmError> {
            let dir = root
                .join(String::from_utf8_lossy(agent).as_ref())
                .join("down");
            Ok(dir
                .join(super::super::spool::file_name(u64::from(seq), &message))
                .is_file())
        };
        let states = c
            .delivery(&[(b"a", &la), (b"b", &brigade.lb)], &mut on_disk)
            .unwrap();
        let got: Vec<(&[u8], u32, DeliveryState)> = states
            .iter()
            .map(|m| (m.agent.as_slice(), m.seq, m.state))
            .collect();
        assert_eq!(
            got,
            [
                (b"a".as_slice(), 1, DeliveryState::Acknowledged),
                (b"a".as_slice(), 2, DeliveryState::Delivered),
                (b"b".as_slice(), 1, DeliveryState::Persisted),
            ]
        );
        // Reconcile sends b's answer again at its place, once.
        let r = c.reconcile(&mut bus).unwrap();
        assert_eq!((r.sent_again, r.already_there), (1, 2));
        assert_eq!(c.reconcile(&mut bus).unwrap().sent_again, 0);
    }
    #[test]
    fn a_recorded_model_answer_is_never_asked_again_and_an_unrecorded_one_is_asked_once() {
        let policy = CoordinatorPolicy {
            answerer: AnswererPolicy::Model { identity: d(7) },
            ..CoordinatorPolicy::with_defaults(8)
        };
        let la = loop_log(vec![opened(1)]);
        let ra = la.entries()[0].digest();
        let p1 = up(
            b"a",
            ra,
            1,
            BusBody::Proposal(Box::new(proposal(9, 1, "X"))),
        );
        let model = |replies: usize| HandBuilt {
            identity: d(7),
            script: (0..replies)
                .map(|_| Ok(said("Check the empty input first.", false)))
                .collect(),
            requests: vec![],
        };
        // Journal appends: Open, Read, Took, Asked, Sent. `cut` appends
        // reach the disk; the next one dies.
        let run = |tag: &str, cut: Option<u32>| -> (Vec<u8>, usize, Recovery) {
            let (dir, _) = store(tag);
            let journal = dir.0.join("coord.log");
            let mut first = model(1);
            {
                let answerer = ModelAnswerer::new(&mut first, sampling(), 5_000);
                let mut c = Coordinator::open_journaled(
                    policy,
                    &agents(),
                    DirStore::open(dir.0.join("store")).unwrap(),
                    Some(answerer),
                    &journal,
                )
                .unwrap();
                if let Some(k) = cut {
                    c.journal.as_mut().unwrap().fail_after = Some(Rc::new(Cell::new(k - 1)));
                }
                let mut bus = MemBus::new(&agents()).unwrap();
                c.step(&mut bus, b"a", &frames(&la, 0..)).unwrap();
                match c.take(&mut bus, b"a", &p1) {
                    Ok(_) => assert!(cut.is_none()),
                    Err(_) => assert!(cut.is_some()),
                }
            }
            let asked_first = first.requests.len();
            let mut second = model(1);
            let answerer = ModelAnswerer::new(&mut second, sampling(), 5_000);
            let (mut c, r) = Coordinator::recover(
                &journal,
                policy,
                &agents(),
                DirStore::open(dir.0.join("store")).unwrap(),
                Some(answerer),
                &[(b"a", &la)],
            )
            .unwrap();
            let mut bus = MemBus::new(&agents()).unwrap();
            c.reconcile(&mut bus).unwrap();
            let closed = c.close().unwrap();
            drop(closed);
            assert_eq!(second.requests.len() as u32, r.asked_again, "{tag}");
            (std::fs::read(&journal).unwrap(), asked_first, r)
        };
        let (whole, _, _) = run("ask-none", None);
        // Died before `Asked` reached the disk: asked once more.
        let (log, asked, r) = run("ask-before", Some(3));
        assert_eq!((asked, r.asked_again, r.completed), (1, 1, 2));
        assert_eq!(log, whole);
        // Died after `Asked`, before `Sent`: the recorded answer is read
        // back, no model call.
        let (log, asked, r) = run("ask-after", Some(4));
        assert_eq!((asked, r.asked_again, r.completed), (1, 0, 1));
        assert_eq!(log, whole);
    }

    /// Shows a verdict of its own at each point: one point more or less
    /// changes every receipt after it.
    struct Counts(u8);

    impl RegulatorPort for Counts {
        fn decide(
            &mut self,
            _: LoopPoint,
            turn: u32,
            _: u16,
            _: &[LoopOption],
        ) -> Result<om_harness::agent::LoopVerdict, OmError> {
            self.0 += 1;
            Ok(om_harness::agent::LoopVerdict {
                proposed: 1,
                receipt: sha256(&[self.0, turn as u8]),
            })
        }
    }

    /// Findings 1 and 2 of review 2: what the coordinator read of agent a's
    /// tap is gone, and the process died after any entry. a is lost, and b
    /// keeps every answer it was given and gets the ones it was not.
    #[test]
    fn an_agent_whose_read_tap_is_gone_is_lost_and_the_others_are_recovered() {
        let la = grown(&repeats(), vec![start(2), closing(1, 3, 10)]);
        let lb = grown(
            &loop_log(vec![opened(2), start(1)]),
            vec![turn(1, &[C(1, 1, false); 3], 10)],
        );
        let (ra, rb) = (la.entries()[0].digest(), lb.entries()[0].digest());
        let ask = |to: &[u8], run| {
            let p = BusBody::Proposal(Box::new(proposal(9, 1, "X")));
            up(to, run, 1, p)
        };
        for model in [false, true] {
            let (dir, _) = store("gone");
            let (root, journal) = (dir.0.join("spool"), dir.0.join("coord.log"));
            let at = || DirStore::open(dir.0.join("store")).unwrap();
            let mut policy = CoordinatorPolicy {
                seat: true,
                ..CoordinatorPolicy::with_defaults(8)
            };
            if model {
                policy.answerer = AnswererPolicy::Model { identity: d(7) };
            }
            let answers = || HandBuilt {
                identity: d(7),
                script: VecDeque::from(vec![Ok(said("One.", false)), Ok(said("Two.", false))]),
                requests: vec![],
            };
            let side = SpoolCoordinator::open(&root, &agents()).unwrap();
            let mut side = side.with_seat().unwrap();
            let (mut port, mut shown) = (answers(), Counts(0));
            let answerer = model.then(|| ModelAnswerer::new(&mut port, sampling(), 5_000));
            let mut c =
                Coordinator::open_journaled(policy, &agents(), at(), answerer, &journal).unwrap();
            c.govern(&mut shown).unwrap();
            let mut a = SpoolEndpoint::open(&root, b"a").unwrap();
            let mut b = SpoolEndpoint::open(&root, b"b").unwrap();
            la.entries()[..4].iter().for_each(|e| a.sealed(e).unwrap());
            a.send(&ask(b"a", ra)).unwrap();
            c.pump(&mut side).unwrap();
            a.sealed(&la.entries()[4]).unwrap();
            let act = seat_act(1, b"a", SeatKind::Cancel);
            let place = root.join(".seat/in").join(file_name(1, &sha256(&act)));
            std::fs::write(place, &act).unwrap();
            c.pump(&mut side).unwrap();
            lb.entries()[..2].iter().for_each(|e| b.sealed(e).unwrap());
            b.send(&ask(b"b", rb)).unwrap();
            c.pump(&mut side).unwrap();
            b.sealed(&lb.entries()[2]).unwrap();
            c.pump_rest(&mut side).unwrap();
            // The rule answers b by how a's run ended.
            let answer = b.poll().unwrap().remove(0);
            let told = verdict_of(&answer, sha256(&ask(b"b", rb)));
            assert!(model || matches!(told, Verdict::Amend(_)), "{told:?}");
            drop(side);
            let live = c.close().unwrap().log;
            let whole = std::fs::read(&journal).unwrap();
            let mut end = super::super::log::header_bytes().len();
            let (mut refused, mut kept) = (0, 0);
            while end < whole.len() {
                end += 36 + u32::from_le_bytes(whole[end..end + 4].try_into().unwrap()) as usize;
                std::fs::write(&journal, &whole[..end]).unwrap();
                let log = read_journal(&journal).unwrap().log;
                std::fs::remove_file(root.join("a/tap.log")).ok();
                // Nothing went down that the journal does not name.
                for of in ["a", "b"] {
                    std::fs::remove_dir_all(root.join(of).join("down")).unwrap();
                    std::fs::create_dir(root.join(of).join("down")).unwrap();
                }
                let read = read_recorded_tap(&root, b"b", &log).unwrap().chain;
                let chains: Vec<(&[u8], &LoopLog)> = read.iter().map(|l| (&b"b"[..], l)).collect();
                let (mut port, mut shown) = (answers(), Counts(0));
                let answerer = model.then(|| ModelAnswerer::new(&mut port, sampling(), 5_000));
                let back = Coordinator::recover_governed(
                    &journal,
                    policy,
                    &agents(),
                    at(),
                    answerer,
                    &chains,
                    &mut shown,
                );
                if let CoordKind::Governed { agent, .. } = &log.entries()[log.len() - 1].body().kind
                {
                    if agent == b"a" {
                        let e = back.err().unwrap().to_string();
                        assert!(e.contains("agent=a") && e.contains("inside a nudge"), "{e}");
                        refused += 1;
                        continue;
                    }
                }
                let (mut c, _) = back.unwrap();
                assert_eq!(&c.log().entries()[..log.len()], log.entries());
                let (side, _) = SpoolCoordinator::reopen(&root, &c.positions()).unwrap();
                let mut side = side.reopen_seat(c.seat_taken()).unwrap();
                c.reconcile(&mut side).unwrap();
                c.pump_rest(&mut side).unwrap();
                assert!(c.agent(b"a").unwrap().lost, "{:?}", c.faults());
                let of_b = c.agent(b"b").unwrap();
                assert_eq!((of_b.lost, of_b.read, of_b.up), (false, 3, 1), "{end}");
                assert_eq!((of_b.down, c.seat_taken()), (2, 1), "{end}");
                let first = std::fs::read(
                    root.join("b/down").join(
                        std::fs::read_dir(root.join("b/down"))
                            .unwrap()
                            .map(|e| e.unwrap().file_name().into_string().unwrap())
                            .min()
                            .unwrap(),
                    ),
                )
                .unwrap();
                kept += u32::from(first == answer);
                let log = c.close().unwrap().log;
                CoordLog::decode_verified(&log.encode(), log.head()).unwrap();
                assert_eq!(
                    log.lost(b"a").is_some(),
                    !log.entries().starts_with(live.entries())
                );
            }
            assert!(refused == 1 && kept >= 4, "{refused} {kept}");
        }
    }

    /// Finding 3 of review 2: what the coordinator was short of itself loses
    /// no agent, no entry and no message, whichever call it met.
    #[test]
    fn an_error_of_the_coordinators_own_is_tried_again_and_loses_nobody() {
        struct Short(SpoolCoordinator, Dice);
        impl Short {
            fn now(&mut self) -> Result<(), Fault> {
                match self.1.roll(3) {
                    0 => Err(Fault::Ours(refuse("no descriptor is left", "test"))),
                    _ => Ok(()),
                }
            }
        }
        impl CoordinatorBus for Short {
            fn send_down(&mut self, a: &[u8], s: u32, m: &[u8]) -> Result<Delivery, OmError> {
                match self.now() {
                    Err(e) => Ok(Delivery::NotNow(e.to_string())),
                    Ok(()) => self.0.send_down(a, s, m),
                }
            }
            fn take_up(&mut self, a: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
                self.now()?;
                self.0.take_up(a)
            }
            fn tap(&mut self, a: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
                self.now()?;
                self.0.tap(a)
            }
            fn take_seat(&mut self) -> Result<Vec<Vec<u8>>, Fault> {
                self.now()?;
                self.0.take_seat()
            }
            fn no_more(&mut self) -> Result<(), Fault> {
                self.now()?;
                self.0.no_more()
            }
        }
        for seed in 1..=30 {
            let (dir, s) = store("short");
            let root = dir.0.join("spool");
            let policy = CoordinatorPolicy {
                seat: true,
                ..CoordinatorPolicy::with_defaults(8)
            };
            let side = SpoolCoordinator::open(&root, &agents()).unwrap();
            let mut bus = Short(side.with_seat().unwrap(), Dice(seed));
            let mut c = Coordinator::open(policy, &agents(), s, None).unwrap();
            let log = repeats();
            let mut ends = agents().into_iter().map(|n| {
                let mut end = SpoolEndpoint::open(&root, &n).unwrap();
                log.entries().iter().for_each(|e| end.sealed(e).unwrap());
                for k in 1..=3 {
                    let p = BusBody::Proposal(Box::new(proposal(9, k, "X")));
                    end.send(&up(&n, log.entries()[0].digest(), k, p)).unwrap();
                }
                end
            });
            let mut ends = [ends.next().unwrap(), ends.next().unwrap()];
            for n in 1..=2 {
                let act = seat_act(n, b"a", SeatKind::Nudge { text: vec![b'x'] });
                let at = root.join(".seat/in");
                std::fs::write(at.join(file_name(n.into(), &sha256(&act))), act).unwrap();
            }
            if seed % 2 == 0 {
                c.pump(&mut bus).unwrap();
            }
            c.pump_rest(&mut bus).unwrap();
            // One nudge and three answers each, and the seat's two to a.
            let got = ends.each_mut().map(|e| e.poll().unwrap().len());
            assert_eq!((got, c.seat_taken()), ([6, 4], 2), "{:?}", c.faults());
            assert!(agents().iter().all(|n| c.log().lost(n).is_none()));
            assert!(c.faults().iter().all(|f| f.contains("tried again")));
            // For ever is too long: it ends the run, and says why.
            c.trouble = Some(Instant::now() - PATIENCE);
            c.troubled = false;
            c.in_time().unwrap();
            assert!(c.trouble.is_none());
            c.not_now(&"no descriptor is left");
            c.trouble = Some(Instant::now() - PATIENCE);
            let e = c.in_time().unwrap_err().to_string();
            assert!(e.contains("too long") && e.contains("descriptor"), "{e}");
        }
    }

    /// Review 2, fault 6: the first of two faults of one operation is the one
    /// that is named. And faults 4 and 7: a loss is entered right after the
    /// act it was found in, and never after the close.
    #[test]
    fn a_loss_names_the_first_fault_and_is_entered_where_it_was_found() {
        let (dir, _) = store("first");
        let (root, journal) = (dir.0.join("spool"), dir.0.join("coord.log"));
        let at = || DirStore::open(dir.0.join("store")).unwrap();
        let policy = CoordinatorPolicy {
            seat: true,
            ..CoordinatorPolicy::with_defaults(8)
        };
        let side = SpoolCoordinator::open(&root, &agents()).unwrap();
        let mut side = side.with_seat().unwrap();
        let mut c = Coordinator::open_journaled(policy, &agents(), at(), None, &journal).unwrap();
        for of in ["a", "b"] {
            let mut end = SpoolEndpoint::open(&root, of.as_bytes()).unwrap();
            let log = loop_log(vec![opened(1)]);
            end.sealed(&log.entries()[0]).unwrap();
            for n in 1..=2 {
                let p = BusBody::Proposal(Box::new(proposal(9, n, "X")));
                let run = log.entries()[0].digest();
                (of == "a").then(|| end.send(&up(b"a", run, n, p)).unwrap());
            }
            std::fs::remove_dir(root.join(of).join("down")).unwrap();
        }
        for n in 1..=2 {
            let act = seat_act(n, b"b", SeatKind::Nudge { text: vec![b'x'] });
            let place = root
                .join(".seat/in")
                .join(file_name(n.into(), &sha256(&act)));
            std::fs::write(place, act).unwrap();
        }
        c.pump(&mut side).unwrap();
        let why = c.log().lost(b"a").unwrap();
        assert!(why.starts_with("message 1 cannot"), "{why}");
        let kinds: Vec<_> = c.log().entries().iter().map(|e| &e.body().kind).collect();
        let act = kinds
            .iter()
            .position(|k| matches!(k, CoordKind::Seat { .. }));
        let lost = kinds
            .iter()
            .rposition(|k| matches!(k, CoordKind::Lost { .. }));
        assert_eq!(act.unwrap() + 2, lost.unwrap());

        let whole = c.close().unwrap().log;
        let log = loop_log(vec![opened(1)]);
        let chains: [(&[u8], &LoopLog); 2] = [(b"a", &log), (b"b", &log)];
        let (mut c, _) =
            Coordinator::recover(&journal, policy, &agents(), at(), None, &chains).unwrap();
        let (mut side, _) = SpoolCoordinator::reopen(&root, &c.positions()).unwrap();
        c.reconcile(&mut side).unwrap();
        c.wrong(b"b", "found late".to_string()).unwrap();
        c.agents.get_mut(&b"b"[..]).unwrap().lost = false;
        c.settle_all().unwrap();
        assert!(c.faults().last().unwrap().contains("found late"));
        assert_eq!(c.pump_rest(&mut side).unwrap(), Pumped::default());
        assert!(c.close().unwrap().log == whole);
    }

    /// Review 2, fault 1: a share is counted in bytes too, over the parts a
    /// bus hands over. And finding 5: what comes after a done message that
    /// was taken is nobody's fault any more.
    #[test]
    fn a_share_is_bounded_in_bytes_and_a_finished_agent_is_left_alone() {
        /// The last says that the agent's up queue is broken.
        struct Parts(MemBus, VecDeque<Vec<u8>>, bool);
        impl CoordinatorBus for Parts {
            fn send_down(&mut self, a: &[u8], s: u32, m: &[u8]) -> Result<Delivery, OmError> {
                self.0.send_down(a, s, m)
            }
            fn take_up(&mut self, a: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
                if self.2 {
                    return Err(Fault::Theirs(refuse("a file that is no message", "")));
                }
                self.0.take_up(a)
            }
            fn tap(&mut self, a: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
                self.1.extend(self.0.tap(a)?);
                Ok(self.1.pop_front().into_iter().collect())
            }
            fn take_seat(&mut self) -> Result<Vec<Vec<u8>>, Fault> {
                self.0.take_seat()
            }
        }
        let (_dir, s) = store("bytes");
        let mut kinds = vec![open()];
        kinds.extend((1..=200).flat_map(|t| {
            let calls: Vec<C> = (0..32u32).map(|n| C(n as u8, t as u8, false)).collect();
            [start(t), turn(t, &calls, u64::from(t))]
        }));
        let la = grown(&loop_log(kinds), vec![start(201), closing(200, 6400, 200)]);
        let big = tap_frame(&la.entries()[2]).len() as u64;
        assert!(big < LOOK_BYTES / 2 && 200 * big > 2 * LOOK_BYTES, "{big}");
        let mut bus = Parts(MemBus::new(&agents()[..1]).unwrap(), VecDeque::new(), false);
        let mut a = bus.0.endpoint(b"a").unwrap();
        a.publish(&la).unwrap();
        a.send(&up(b"a", la.entries()[0].digest(), 1, done(&la)))
            .unwrap();
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut c = Coordinator::open(policy, &agents()[..1], s, None).unwrap();
        c.pump(&mut bus).unwrap();
        let read = c.agent(b"a").unwrap().read as usize;
        let bytes: u64 = frames(&la, ..read).iter().map(|f| f.len() as u64).sum();
        assert!((LOOK_BYTES..LOOK_BYTES + big).contains(&bytes), "{bytes}");
        let looks = (0..99).take_while(|_| c.pump(&mut bus).unwrap().took == 0);
        assert!(looks.count() < 9, "{:?}", c.faults());
        bus.0.put_tap(b"a", vec![vec![0; 40]]);
        bus.2 = true;
        c.pump_rest(&mut bus).unwrap();
        assert!(c.log().lost(b"a").is_none() && c.faults().is_empty());
    }

    /// Review 3, faults 12, 17 and 18: how long looks may fail; a chain that
    /// was closed is not gone on with though its agents are; and a message
    /// for a lost agent is not tried again.
    #[test]
    fn a_closed_chain_and_a_lost_agent_are_let_be() {
        assert_eq!(PATIENCE, Duration::from_secs(10));
        let (dir, _) = store("let-be");
        let (root, journal) = (dir.0.join("spool"), dir.0.join("coord.log"));
        let at = || DirStore::open(dir.0.join("store")).unwrap();
        let policy = CoordinatorPolicy::with_defaults(4);
        let mut side = SpoolCoordinator::open(&root, &agents()).unwrap();
        let mut c = Coordinator::open_journaled(policy, &agents(), at(), None, &journal).unwrap();
        let mut a = SpoolEndpoint::open(&root, b"a").unwrap();
        let log = repeats();
        a.sealed(&log.entries()[0]).unwrap();
        c.pump_rest(&mut side).unwrap();
        c.agent_mut(b"b").unwrap().unsent.push_back((1, vec![1]));
        c.lose(b"b", &refuse("spoiled", "test")).unwrap();
        c.pump(&mut side).unwrap();
        assert!(c.faults().len() == 1 && root.join("b/down").read_dir().unwrap().count() == 0);
        let head = c.close().unwrap().log.head();

        log.entries()[1..].iter().for_each(|e| a.sealed(e).unwrap());
        let read = [(&b"a"[..], &log.prefix(1).unwrap())];
        let (mut c, _) =
            Coordinator::recover(&journal, policy, &agents(), at(), None, &read).unwrap();
        let (mut side, _) = SpoolCoordinator::reopen(&root, &c.positions()).unwrap();
        c.pump_rest(&mut side).unwrap();
        assert_eq!((c.head(), c.faults().len()), (head, 1));
    }

    /// Review 3, finding 4: a tap whose done message was taken is the agent's
    /// own log to its end, and any other a beginning of it.
    #[test]
    fn a_tap_is_its_agents_own_log_or_a_beginning_of_it_when_no_done_was_taken() {
        let (_dir, s) = store("own");
        let mut bus = MemBus::new(&agents()).unwrap();
        let mut c = Coordinator::open(CoordinatorPolicy::with_defaults(4), &agents(), s, None);
        let c = c.as_mut().unwrap();
        let of = |plan| loop_log(vec![opened(plan), start(1), closing(0, 0, 0)]);
        let (own, other) = (of(1), of(2));
        for (agent, n) in [(b"a", 3), (b"b", 2)] {
            c.step(&mut bus, agent, &frames(&own, 0..n)).unwrap();
        }
        let sent = up(b"a", own.entries()[0].digest(), 1, done(&own));
        c.take(&mut bus, b"a", &sent).unwrap();
        let goes = |agent: &[u8], tap: &LoopLog, left: &LoopLog| {
            let read = || Ok::<_, OmError>(left.clone());
            c.log().as_its_own(agent, tap, left.head(), read).unwrap()
        };
        let part = own.prefix(2).unwrap();
        assert!(goes(b"a", &own, &own) && goes(b"b", &own, &own) && goes(b"b", &part, &own));
        assert!(!goes(b"a", &part, &own) && !goes(b"b", &own, &part));
        assert!(!goes(b"a", &other, &own) && !goes(b"b", &other.prefix(2).unwrap(), &own));
    }
}
