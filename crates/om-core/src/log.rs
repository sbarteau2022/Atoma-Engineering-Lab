//! The receipt log: steps chained within a request, requests chained within a
//! session, the whole verified against a head the caller holds.
//!
//! Provenance: written in this repository (packet P2-37, specification
//! ONE_MIND.md §3.4.5). No code is carried from the CoreLM source (record
//! IR-A-CORE-01, audit `evidence/intake/hypercore/AUDIT.txt`).
//!
//! # Two chains and a head
//!
//! - *Within a request.* Step 0 links (`prev`) to the request's opening
//!   digest ([`crate::request_open_digest`]); step `k` links to step `k - 1`.
//!   Both are inside the step's deterministic body, so they are in its
//!   digest.
//! - *Within a session.* A request receipt links
//!   (`previous_request`) to the receipt of the request finished before it.
//! - *The file.* Every frame carries a link: SHA-256 over the link before
//!   it, the frame kind, the receipt digest and the measured bytes. The first
//!   link comes from the identity digest. The head of a log is the last
//!   link, which the caller keeps. The link covers the measured part, so a
//!   stored time cannot be edited unnoticed even though the receipt digest
//!   does not cover it; and it orders frames of different requests, which
//!   the per-request chains do not.
//!
//! # The log file, `om-core-log` versions 1 to 3
//!
//! ```text
//! log   = "om-core-log" (11 bytes)  version:u16 (1 | 2 | 3)
//!         identity_len:u32  identity record  frame*
//! frame = kind:u8 (0x01 step | 0x02 request)
//!         body_len:u32 (<= 67108864)  body  digest:32
//!         measured_len:u32 (<= 67108864)  measured  link:32
//! ```
//!
//! `body` is the deterministic canonical encoding and `digest` its SHA-256;
//! `measured` is the measured part's own encoding.
//!
//! The version says how the states named in the steps were digested
//! ([`StateScheme`]): one hash over the whole snapshot in version 1, a hash
//! over the digests of its leaves in versions 2 and 3. In version 3 a step may
//! state the digest of what it added to the state instead
//! ([`StateProof::Added`]), and the request receipt states the digest of the
//! whole state after the last step ([`RequestDeterministic::state_at_end`]);
//! and a page's digest may be one of a row added to it
//! ([`Identity::tag_page_row`]), the whole page's then following when it is full
//! or its request ends ([`RequestDeterministic::page_at_end`]).
//! Nothing else differs. The first link is another one in each version, so the
//! held head binds the version. This build writes version 3 and reads all.
//!
//! A version 3 log cut where a run stopped has requests with no receipt: their
//! last states are proven only by what their steps added.
//!
//! # What is verified at read
//!
//! [`CoreLog::decode_verified`] accepts a log only if, in order: the header
//! and identity record decode and the identity digests recompute; every frame
//! is within its limits; every digest is the SHA-256 of its body; every link
//! is the link of its frame; every step carries this log's identity and
//! obeys the per-step rules; steps count up from 0 within their request and
//! link to the step before (the first to the request's opening digest, which
//! the request receipt must then state); positions are contiguous; every
//! request receipt equals what its steps derive (step count, first and last
//! step, outputs, totals, refusals; in version 3 the state at the end, which is
//! the last step's where that step states a whole one) and links to the request before it; no
//! request is left open at the end; and the last link is `expected_head`.
//! It also refuses a log that mixes steps that name their kernels with
//! steps that do not. [`CoreLog::decode_verified_unclosed`] allows open
//! requests and makes every other check.
//! Every refusal names the frame (counted from 0) or the byte offset.

use crate::digest::{
    log_link, log_start, outputs_digest, request_open_digest, request_receipt_digest, sha256,
    step_digest, RequestOpen, StateScheme,
};
use crate::identity::Identity;
use crate::ids::IdSet;
use crate::ir::{
    KernelChoice, Launch, NotReportedReason, PageRef, Reported, RequestDeterministic, RequestField,
    RequestMeasured, RowOutput, SamplingRule, StateProof, StepDeterministic, StepMeasured,
    StepRefusal, StopReason,
};
use crate::receipt::{Entry, RequestReceipt, StepReceipt};
use om_engine_ir::ids::{BandId, Phase};
use om_engine_ir::kernel::{Band, KernelVariant, Operation};
use om_ir::digest::Digest32;
use om_ir::reader::Reader;
use om_ir::OmError;
use std::collections::BTreeMap;
use std::path::Path;

/// First bytes of a log file.
pub const LOG_MAGIC: &[u8; 11] = b"om-core-log";
/// The log file version this build writes.
pub const LOG_VERSION: u16 = 3;
/// The version whose every step states its whole state; still read.
pub const LOG_VERSION_2: u16 = 2;
/// The version before states were digested by leaves; still read.
pub const LOG_VERSION_1: u16 = 1;
/// The longest body or measured part a frame may hold, in bytes.
pub const MAX_FRAME_BYTES: usize = 1 << 26;

const KIND_STEP: u8 = 0x01;
const KIND_REQUEST: u8 = 0x02;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("core.log: {what} ({detail})"))
}

/// The kernels a run bound at attach, per band (K-R3): for each band the
/// run can step in, the variant chosen for each operation, by ascending
/// operation id.
///
/// A log holding one ([`CoreLog::bind_kernels`]) writes into every step the
/// kernels of the step's band, so the receipt names each variant the step
/// ran; a log holding none writes "no kernel registry", and its steps are
/// encoded as they were before the field existed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelBinding {
    bands: BTreeMap<BandId, Vec<KernelChoice>>,
}

impl KernelBinding {
    /// Refuses: no band; a band id that is not a band; a band given twice;
    /// a band with no kernel; an operation or variant id no variant of this
    /// build has; operations not strictly ascending within a band.
    pub fn new(bands: Vec<(BandId, Vec<KernelChoice>)>) -> Result<KernelBinding, OmError> {
        let bad = |what: &str, detail: String| {
            OmError::Refused(format!("core.kernels: {what} ({detail})"))
        };
        if bands.is_empty() {
            return Err(bad("a kernel binding with no band", "bands=0".into()));
        }
        let mut out = BTreeMap::new();
        for (band, list) in bands {
            Band::from_id(band).map_err(|e| {
                bad(
                    "a band id that is not a band",
                    format!("band={:#06x}, {e}", band.0),
                )
            })?;
            if list.is_empty() {
                return Err(bad(
                    "a band with no kernel",
                    format!("band={:#06x}", band.0),
                ));
            }
            for (i, k) in list.iter().enumerate() {
                if Operation::from_id(k.operation).is_none() {
                    return Err(bad(
                        "an unknown operation id",
                        format!("band={:#06x}, operation={}", band.0, k.operation.0),
                    ));
                }
                if KernelVariant::from_id(k.variant).is_none() {
                    return Err(bad(
                        "an unknown variant id",
                        format!("band={:#06x}, variant={}", band.0, k.variant.0),
                    ));
                }
                if i > 0 && list[i - 1].operation >= k.operation {
                    return Err(bad(
                        "operations not strictly ascending",
                        format!(
                            "band={:#06x}, index={i}, previous_operation={}, operation={}",
                            band.0,
                            list[i - 1].operation.0,
                            k.operation.0
                        ),
                    ));
                }
            }
            if out.insert(band, list).is_some() {
                return Err(bad("a band given twice", format!("band={:#06x}", band.0)));
            }
        }
        Ok(KernelBinding { bands: out })
    }

    /// The kernels bound for `band`.
    pub fn get(&self, band: BandId) -> Option<&[KernelChoice]> {
        self.bands.get(&band).map(Vec::as_slice)
    }
}

/// What a step contributes. The log fills in the identity, the request, the
/// step index, the sampling rule and the link.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepDraft {
    pub phase: Phase,
    pub position_start: u32,
    pub input_tokens: Vec<u32>,
    pub outputs: Vec<RowOutput>,
    pub plan_id: u64,
    pub engine_receipt: Digest32,
    pub band: Reported<BandId>,
    pub launches: Reported<Vec<Launch>>,
    pub weight_bytes_read: Reported<u64>,
    pub pages_read: Vec<PageRef>,
    pub pages_appended: Vec<PageRef>,
    pub state_after: Reported<Option<StateProof>>,
    pub logits: Reported<Digest32>,
    pub store_calls: Reported<u32>,
    pub compiles: Reported<u32>,
    pub graph_builds: Reported<u32>,
    pub refusal: Option<StepRefusal>,
}

/// What a request contributes when it ends. The step count, the first and
/// last step, the outputs, the totals of the counters and the refusals are
/// derived from the steps, not stated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestClose {
    pub stop: StopReason,
    /// The write-behind set.
    pub pages_published: Vec<PageRef>,
    pub snapshots_published: Vec<Digest32>,
    pub kv_bytes_read: Reported<u64>,
    /// The digest of the whole state after the last step, when that step
    /// states only what it added. A last step that states the whole state
    /// gives the receipt its digest, and this is `None`.
    pub state_at_end: Option<Digest32>,
    /// The digest of the whole last page, when the last step's receipt states
    /// one of a row added to it.
    pub page_at_end: Option<Digest32>,
}

/// What a request was opened with, as far as its receipt keeps it.
#[derive(Clone, Debug)]
struct Opened {
    request_digest: Digest32,
    prompt_tokens: u32,
    token_budget: u32,
    time_budget_ms: u32,
    pages_restored: Vec<PageRef>,
    snapshots_restored: Vec<Digest32>,
}

/// The fields of a request receipt that the steps do not derive.
struct Supplied {
    opened: Opened,
    sampling: SamplingRule,
    close: RequestClose,
}

struct Fault {
    what: &'static str,
    detail: String,
}

fn fault(what: &'static str, detail: String) -> Fault {
    Fault { what, detail }
}

/// A counter total: the sum while every step reports, else the first reason a
/// step did not.
fn fold<T: Copy>(
    total: &mut Reported<T>,
    next: &Reported<T>,
    add: impl Fn(T, T) -> Option<T>,
) -> Result<(), ()> {
    match (&*total, next) {
        (Reported::Value(a), Reported::Value(b)) => {
            *total = Reported::Value(add(*a, *b).ok_or(())?);
        }
        (Reported::Value(_), Reported::NotReported(r)) => *total = Reported::NotReported(*r),
        (Reported::NotReported(_), _) => {}
    }
    Ok(())
}

/// What a request has accumulated from its steps.
#[derive(Clone, Debug)]
struct RequestState {
    /// The inputs of a request opened in this process; `None` for one read
    /// back from a file, whose inputs are in its request receipt.
    opened: Option<Opened>,
    sampling: Option<SamplingRule>,
    open: Option<Digest32>,
    step_count: u32,
    first: Digest32,
    last: Digest32,
    next_position: Option<u32>,
    outputs: Vec<u32>,
    weight_bytes: Reported<u64>,
    store_calls: Reported<u32>,
    compiles: Reported<u32>,
    graph_builds: Reported<u32>,
    refusals: Vec<StepRefusal>,
    /// What the last step stated of the state after it.
    last_state: Option<StateProof>,
}

impl RequestState {
    fn new() -> RequestState {
        RequestState {
            opened: None,
            sampling: None,
            open: None,
            step_count: 0,
            first: Digest32::ZERO,
            last: Digest32::ZERO,
            next_position: None,
            outputs: Vec::new(),
            weight_bytes: Reported::Value(0),
            store_calls: Reported::Value(0),
            compiles: Reported::Value(0),
            graph_builds: Reported::Value(0),
            refusals: Vec::new(),
            last_state: None,
        }
    }

    /// A request opened here: step 0 must link to `open`.
    fn opened(digest: Digest32, input: &RequestOpen) -> RequestState {
        let mut s = RequestState::new();
        s.open = Some(digest);
        s.sampling = Some(input.sampling);
        s.last = digest;
        s.opened = Some(Opened {
            request_digest: digest,
            prompt_tokens: input.prompt.len() as u32,
            token_budget: input.token_budget,
            time_budget_ms: input.time_budget_ms,
            pages_restored: input.pages_restored.clone(),
            snapshots_restored: input.snapshots_restored.clone(),
        });
        s
    }

    /// The link step `step_count` must carry, when it is known.
    fn expected_prev(&self) -> Option<Digest32> {
        if self.step_count == 0 {
            self.open
        } else {
            Some(self.last)
        }
    }

    /// Checks `det` against this request and, if it passes, takes it in.
    /// Nothing changes on a refusal.
    fn admit(
        &mut self,
        det: &StepDeterministic,
        digest: Digest32,
        states: StateScheme,
    ) -> Result<(), Fault> {
        let last_state = match det.state_after {
            Reported::Value(proof) => proof,
            Reported::NotReported(_) => None,
        };
        if matches!(last_state, Some(StateProof::Added(_))) && states != StateScheme::Added {
            return Err(fault(
                "a step states what it added to a state in a log of whole states",
                format!("states={states:?}"),
            ));
        }
        if det.step_index != self.step_count {
            return Err(fault(
                "a step's index is not the count of steps before it",
                format!("expected_step_index={}", self.step_count),
            ));
        }
        let adopt_prev = self.expected_prev().is_none();
        if let Some(expected) = self.expected_prev() {
            if det.prev != expected {
                return Err(fault(
                    "a step does not link to the one before it",
                    format!("prev={}, expected_prev={expected}", det.prev),
                ));
            }
        }
        if let Some(rule) = self.sampling {
            if rule != det.sampling {
                return Err(fault(
                    "a step's sampling rule is not its request's",
                    format!("sampling={:?}", det.sampling),
                ));
            }
        }
        if let Some(next) = self.next_position {
            if det.position_start != next {
                return Err(fault(
                    "a step's position is not where the step before it ended",
                    format!("position_start={}, expected={next}", det.position_start),
                ));
            }
        }
        if det.refusal.is_some() && self.refusals.len() >= crate::ir::MAX_LIST {
            return Err(fault(
                "more refused steps than a receipt holds",
                format!("max={}", crate::ir::MAX_LIST),
            ));
        }
        let rows = det.input_tokens.len() as u32;
        let next_position = det.position_start.checked_add(rows).ok_or_else(|| {
            fault(
                "a step's positions do not fit 32 bits",
                format!("position_start={}, rows={rows}", det.position_start),
            )
        })?;
        let mut weight = self.weight_bytes.clone();
        let mut store = self.store_calls.clone();
        let mut compiles = self.compiles.clone();
        let mut builds = self.graph_builds.clone();
        let overflow = |what| {
            fault(
                "a counter total does not fit its width",
                format!("counter={what}"),
            )
        };
        fold(&mut weight, &det.weight_bytes_read, u64::checked_add)
            .map_err(|()| overflow("weight_bytes_read"))?;
        fold(&mut store, &det.store_calls, u32::checked_add)
            .map_err(|()| overflow("store_calls"))?;
        fold(&mut compiles, &det.compiles, u32::checked_add).map_err(|()| overflow("compiles"))?;
        fold(&mut builds, &det.graph_builds, u32::checked_add)
            .map_err(|()| overflow("graph_builds"))?;
        if self.outputs.len() + det.outputs.len() > u32::MAX as usize {
            return Err(overflow("output_tokens"));
        }

        self.last_state = last_state;
        if adopt_prev {
            self.open = Some(det.prev);
        }
        self.sampling = Some(det.sampling);
        self.next_position = Some(next_position);
        self.outputs
            .extend(det.outputs.iter().filter_map(|o| match o {
                RowOutput::Token(t) => Some(*t),
                RowOutput::Unused => None,
            }));
        self.weight_bytes = weight;
        self.store_calls = store;
        self.compiles = compiles;
        self.graph_builds = builds;
        if let Some(r) = det.refusal {
            self.refusals.push(r);
        }
        if self.step_count == 0 {
            self.first = digest;
        }
        self.last = digest;
        self.step_count += 1;
        Ok(())
    }

    /// The digest of the whole state after the last step, for the receipt of a
    /// log of `states`: the last step's own where it states one, else
    /// `stated`, which is refused where it has no place or is missing.
    fn state_at_end(
        &self,
        states: StateScheme,
        stated: Option<Digest32>,
    ) -> Result<Option<Digest32>, Fault> {
        let last = self.last_state.filter(|_| states == StateScheme::Added);
        match (last, stated) {
            (Some(StateProof::Added(_)), None) => Err(fault(
                "a request whose last step states only what it added states no state at its end",
                format!("steps={}", self.step_count),
            )),
            (Some(StateProof::Added(_)), stated) => Ok(stated),
            (Some(StateProof::Whole(d)), None) => Ok(Some(d)),
            (Some(StateProof::Whole(d)), Some(end)) if d == end => Ok(stated),
            (None, None) => Ok(None),
            (_, Some(end)) => Err(fault(
                "a request's state at its end is not its last step's",
                format!("state_at_end={end}, last_step={last:?}"),
            )),
        }
    }

    /// Refuses a last page stated by a request of a log that proves every page
    /// whole at its step, or of a request whose steps wrote none. Whether one
    /// is missing only a replay can tell: the log does not hold which page
    /// digests are of rows.
    fn page_at_end(&self, states: StateScheme, stated: Option<Digest32>) -> Result<(), Fault> {
        match stated {
            Some(end) if states != StateScheme::Added || self.step_count == 0 => Err(fault(
                "a request states a page at its end that no step added a row to",
                format!("page_at_end={end}, steps={}", self.step_count),
            )),
            _ => Ok(()),
        }
    }

    /// The request body these steps and `supplied` make, but for the link to
    /// the request before.
    fn complete(
        &self,
        identity: Digest32,
        request_id: u64,
        supplied: Supplied,
        previous_request: Digest32,
    ) -> RequestDeterministic {
        RequestDeterministic {
            identity,
            request_id,
            request_digest: supplied.opened.request_digest,
            prompt_tokens: supplied.opened.prompt_tokens,
            sampling: supplied.sampling,
            token_budget: supplied.opened.token_budget,
            time_budget_ms: supplied.opened.time_budget_ms,
            pages_restored: supplied.opened.pages_restored,
            pages_published: supplied.close.pages_published,
            snapshots_restored: supplied.opened.snapshots_restored,
            snapshots_published: supplied.close.snapshots_published,
            step_count: self.step_count,
            first_step: self.first,
            last_step: if self.step_count == 0 {
                Digest32::ZERO
            } else {
                self.last
            },
            output_digest: outputs_digest(&self.outputs),
            output_tokens: self.outputs.len() as u32,
            stop: supplied.close.stop,
            weight_bytes_read: self.weight_bytes.clone(),
            kv_bytes_read: supplied.close.kv_bytes_read,
            store_calls: self.store_calls.clone(),
            compiles: self.compiles.clone(),
            graph_builds: self.graph_builds.clone(),
            refusals: self.refusals.clone(),
            state_at_end: supplied.close.state_at_end,
            page_at_end: supplied.close.page_at_end,
            previous_request,
        }
    }
}

/// The receipts of one session under one identity.
///
/// Appending is not public: the entries cannot be edited.
///
/// ```compile_fail,E0616
/// use om_core::CoreLog;
/// fn append(log: &mut CoreLog) {
///     log.entries.clear();
/// }
/// ```
#[derive(Clone, Debug)]
pub struct CoreLog {
    identity: Identity,
    entries: Vec<Entry>,
    /// Entries given away before those in `entries` ([`CoreLog::take_frames`]).
    taken: usize,
    open: BTreeMap<u64, RequestState>,
    closed: IdSet,
    last_request: Digest32,
    head: Digest32,
    /// The kernels the run bound, if it bound any (K-R3).
    kernels: Option<KernelBinding>,
    /// How the states named in the steps were digested.
    states: StateScheme,
    /// Read from bytes, so not recorded into.
    read: bool,
}

impl CoreLog {
    /// An empty log for a session under `identity`.
    pub fn new(identity: &Identity) -> CoreLog {
        CoreLog::with_states(identity, StateScheme::default())
    }

    /// An empty log whose states are digested by `states`: the scheme of the
    /// recorded log when a replay is to be compared with it.
    pub fn with_states(identity: &Identity, states: StateScheme) -> CoreLog {
        CoreLog {
            head: log_start(states, identity.digest()),
            identity: identity.clone(),
            entries: Vec::new(),
            taken: 0,
            open: BTreeMap::new(),
            closed: IdSet::default(),
            last_request: Digest32::ZERO,
            kernels: None,
            states,
            read: false,
        }
    }

    /// How the states named in the steps are digested.
    pub fn states(&self) -> StateScheme {
        self.states
    }

    /// Refuses `call` on a log read from bytes: its kernels and the inputs
    /// of its open requests are not in it.
    fn recording(&self, call: &str) -> Result<(), OmError> {
        if self.read {
            return Err(refuse(
                "a log read back is not recorded into",
                format!("call={call}"),
            ));
        }
        Ok(())
    }

    /// From now on every step names the kernels of its band (K-R3). Refused
    /// once anything is recorded, so that a log never mixes steps that name
    /// their kernels with steps that do not, and refused a second time.
    pub fn bind_kernels(&mut self, binding: KernelBinding) -> Result<(), OmError> {
        self.recording("bind_kernels")?;
        if self.kernels.is_some() {
            return Err(refuse(
                "kernels are bound twice",
                format!("bands={}", binding.bands.len()),
            ));
        }
        if self.entry_count() > 0 || !self.open.is_empty() {
            return Err(refuse(
                "kernels are bound after the log began",
                format!("entries={}, open={}", self.entry_count(), self.open.len()),
            ));
        }
        self.kernels = Some(binding);
        Ok(())
    }

    /// The kernels the run bound, if any.
    pub fn kernels(&self) -> Option<&KernelBinding> {
        self.kernels.as_ref()
    }

    pub fn identity(&self) -> &Identity {
        &self.identity
    }

    /// The entries held: all of a whole log ([`CoreLog::whole`]).
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Entries of the chain, those given away included.
    pub fn entry_count(&self) -> usize {
        self.taken + self.entries.len()
    }

    /// This log, if it holds every entry of its chain. Refuses one that gave
    /// entries away: what is left would read as a run cut short.
    pub fn whole(&self) -> Result<&Self, OmError> {
        if self.taken > 0 {
            return Err(refuse(
                "the log gave its first entries away and is not whole",
                format!("taken={}, held={}", self.taken, self.entries.len()),
            ));
        }
        Ok(self)
    }

    /// The last link, or the start link of an empty log. The caller keeps
    /// this: it is what a later verification is checked against.
    pub fn head(&self) -> Digest32 {
        self.head
    }

    /// Opens a request and returns its opening digest, which step 0 links to.
    pub fn begin(&mut self, open: RequestOpen) -> Result<Digest32, OmError> {
        self.recording("begin")?;
        if self.open.contains_key(&open.request_id) || self.closed.contains(open.request_id) {
            return Err(refuse(
                "a request id is already in this log",
                format!("request_id={}", open.request_id),
            ));
        }
        open.sampling.check()?;
        if open.prompt.len() > u32::MAX as usize {
            return Err(refuse(
                "the prompt is longer than 32 bits count",
                format!(
                    "request_id={}, prompt={}",
                    open.request_id,
                    open.prompt.len()
                ),
            ));
        }
        for (field, len) in [
            ("pages_restored", open.pages_restored.len()),
            ("snapshots_restored", open.snapshots_restored.len()),
        ] {
            if len > crate::ir::MAX_LIST {
                return Err(refuse(
                    "a list is longer than the limit",
                    format!("request_id={}, field={field}, len={len}", open.request_id),
                ));
            }
        }
        let digest = request_open_digest(self.identity.digest(), &open);
        self.open
            .insert(open.request_id, RequestState::opened(digest, &open));
        Ok(digest)
    }

    /// Records one step of an open request and returns its receipt. The log
    /// fills in the identity, the step index, the sampling rule and the link
    /// to the step before, applies every per-step rule, and changes nothing
    /// on a refusal.
    pub fn record_step(
        &mut self,
        request_id: u64,
        draft: StepDraft,
        measured: StepMeasured,
    ) -> Result<&StepReceipt, OmError> {
        self.recording("record_step")?;
        let state = self.open.get_mut(&request_id).ok_or_else(|| {
            refuse(
                "a step for a request that is not open",
                format!("request_id={request_id}"),
            )
        })?;
        let (Some(prev), Some(sampling)) = (state.expected_prev(), state.sampling) else {
            return Err(refuse(
                "an open request has no opening digest",
                format!("request_id={request_id}"),
            ));
        };
        let kernels = match (&self.kernels, &draft.band) {
            (None, _) => Reported::NotReported(NotReportedReason::NoKernelRegistry),
            (Some(binding), Reported::Value(band)) => match binding.get(*band) {
                Some(list) => Reported::Value(list.to_vec()),
                None => {
                    return Err(refuse(
                        "a step in a band the run bound no kernels for",
                        format!(
                            "request_id={request_id}, step_index={}, band={:#06x}",
                            state.step_count, band.0
                        ),
                    ))
                }
            },
            (Some(_), Reported::NotReported(reason)) => {
                return Err(refuse(
                    "a step of a run that bound kernels states no band",
                    format!(
                        "request_id={request_id}, step_index={}, band={}",
                        state.step_count,
                        reason.name()
                    ),
                ))
            }
        };
        let det = StepDeterministic {
            identity: self.identity.digest(),
            request_id,
            step_index: state.step_count,
            phase: draft.phase,
            position_start: draft.position_start,
            input_tokens: draft.input_tokens,
            outputs: draft.outputs,
            sampling,
            plan_id: draft.plan_id,
            engine_receipt: draft.engine_receipt,
            band: draft.band,
            kernels,
            launches: draft.launches,
            weight_bytes_read: draft.weight_bytes_read,
            pages_read: draft.pages_read,
            pages_appended: draft.pages_appended,
            state_after: draft.state_after,
            logits: draft.logits,
            store_calls: draft.store_calls,
            compiles: draft.compiles,
            graph_builds: draft.graph_builds,
            refusal: draft.refusal,
            prev,
        };
        det.check().map_err(|f| {
            refuse(
                f.what(),
                format!(
                    "request_id={request_id}, step_index={}, {}",
                    det.step_index,
                    f.detail()
                ),
            )
        })?;
        check_measured(&det, &measured).map_err(|(what, detail)| {
            refuse(
                what,
                format!(
                    "request_id={request_id}, step_index={}, {detail}",
                    det.step_index
                ),
            )
        })?;
        let digest = step_digest(&det);
        let measured_bytes = measured.encode();
        let link = log_link(self.head, KIND_STEP, digest, &measured_bytes);
        state.admit(&det, digest, self.states).map_err(|f| {
            refuse(
                f.what,
                format!(
                    "request_id={request_id}, step_index={}, {}",
                    det.step_index, f.detail
                ),
            )
        })?;
        self.head = link;
        self.entries.push(Entry::Step(StepReceipt {
            det,
            measured,
            digest,
            link,
        }));
        match self.entries.last() {
            Some(Entry::Step(s)) => Ok(s),
            _ => unreachable!("a step was just pushed"),
        }
    }

    /// Ends an open request and returns its receipt. The step count, the
    /// first and last step, the outputs, the totals and the refusals come from
    /// the steps recorded; `close` states the rest.
    pub fn finish(
        &mut self,
        request_id: u64,
        mut close: RequestClose,
        measured: RequestMeasured,
    ) -> Result<&RequestReceipt, OmError> {
        self.recording("finish")?;
        let state = self.open.get(&request_id).ok_or_else(|| {
            refuse(
                "a request that is not open cannot be finished",
                format!("request_id={request_id}"),
            )
        })?;
        for (field, len) in [
            ("pages_published", close.pages_published.len()),
            ("snapshots_published", close.snapshots_published.len()),
        ] {
            if len > crate::ir::MAX_LIST {
                return Err(refuse(
                    "a list is longer than the limit",
                    format!("request_id={request_id}, field={field}, len={len}"),
                ));
            }
        }
        let opened = state.opened.clone().ok_or_else(|| {
            refuse(
                "an open request has no inputs",
                format!("request_id={request_id}"),
            )
        })?;
        if state.outputs.len() as u64 > u64::from(opened.token_budget) {
            return Err(refuse(
                "a request produced more tokens than its budget",
                format!(
                    "request_id={request_id}, output_tokens={}, token_budget={}",
                    state.outputs.len(),
                    opened.token_budget
                ),
            ));
        }
        let sampling = state.sampling.ok_or_else(|| {
            refuse(
                "an open request has no sampling rule",
                format!("request_id={request_id}"),
            )
        })?;
        close.state_at_end = state
            .page_at_end(self.states, close.page_at_end)
            .and_then(|()| state.state_at_end(self.states, close.state_at_end))
            .map_err(|f| refuse(f.what, format!("request_id={request_id}, {}", f.detail)))?;
        let det = state.complete(
            self.identity.digest(),
            request_id,
            Supplied {
                opened,
                sampling,
                close,
            },
            self.last_request,
        );
        let digest = request_receipt_digest(&det);
        let measured_bytes = measured.encode();
        let link = log_link(self.head, KIND_REQUEST, digest, &measured_bytes);
        self.open.remove(&request_id);
        self.closed.insert(request_id);
        self.last_request = digest;
        self.head = link;
        self.entries.push(Entry::Request(RequestReceipt {
            det,
            measured,
            digest,
            link,
        }));
        match self.entries.last() {
            Some(Entry::Request(r)) => Ok(r),
            _ => unreachable!("a request receipt was just pushed"),
        }
    }

    /// The log file bytes (see the module documentation). Refuses while a
    /// request is open, and a log that is not whole: a log is written whole
    /// after a run.
    pub fn encode(&self) -> Result<Vec<u8>, OmError> {
        self.whole()?;
        if let Some(id) = self.open.keys().next() {
            return Err(refuse(
                "a request is still open, so the log is not complete",
                format!("request_id={id}, open={}", self.open.len()),
            ));
        }
        let mut out = self.encode_header();
        self.put_frames(&mut out);
        Ok(out)
    }

    /// The file's header alone (magic, version, identity): what a log
    /// written as it grows starts with.
    pub fn encode_header(&self) -> Vec<u8> {
        let identity = self.identity.encode();
        let mut out = Vec::new();
        out.extend_from_slice(LOG_MAGIC);
        let version = match self.states {
            StateScheme::Whole => LOG_VERSION_1,
            StateScheme::Leaves => LOG_VERSION_2,
            StateScheme::Added => LOG_VERSION,
        };
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&(identity.len() as u32).to_le_bytes());
        out.extend_from_slice(&identity);
        out
    }

    /// Gives away the entries held, as the frames that follow those given
    /// away before them in the file; the log goes on from its head. Unlike
    /// [`CoreLog::encode`] this does not refuse an open request: a log
    /// written as it grows holds the steps of requests that have not closed
    /// yet, and [`CoreLog::decode_verified_unclosed`] reads it back.
    pub fn take_frames(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        self.put_frames(&mut out);
        self.taken += self.entries.len();
        self.entries.clear();
        out
    }

    fn put_frames(&self, out: &mut Vec<u8>) {
        for entry in &self.entries {
            let (kind, body, digest, measured, link) = match entry {
                Entry::Step(s) => (
                    KIND_STEP,
                    s.det.encode(),
                    s.digest,
                    s.measured.encode(),
                    s.link,
                ),
                Entry::Request(r) => (
                    KIND_REQUEST,
                    r.det.encode(),
                    r.digest,
                    r.measured.encode(),
                    r.link,
                ),
            };
            out.push(kind);
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&body);
            out.extend_from_slice(&digest.0);
            out.extend_from_slice(&(measured.len() as u32).to_le_bytes());
            out.extend_from_slice(&measured);
            out.extend_from_slice(&link.0);
        }
    }

    /// Reads a log back and accepts it only if everything in the module
    /// documentation holds. The log returned is not recorded into.
    pub fn decode_verified(bytes: &[u8], expected_head: Digest32) -> Result<CoreLog, OmError> {
        Self::decode(bytes, expected_head, false)
    }

    /// As [`CoreLog::decode_verified`], for a log cut where a run stopped
    /// unclosed (a fault or a kill): a request may have steps and no request
    /// receipt yet. Every other check holds; the open requests stay open in
    /// the log returned.
    pub fn decode_verified_unclosed(
        bytes: &[u8],
        expected_head: Digest32,
    ) -> Result<CoreLog, OmError> {
        Self::decode(bytes, expected_head, true)
    }

    fn decode(bytes: &[u8], expected_head: Digest32, unclosed: bool) -> Result<CoreLog, OmError> {
        let mut at = Reader::new(bytes, 0, "core.log");
        let magic = at.take(LOG_MAGIC.len(), "header magic")?;
        if magic != LOG_MAGIC {
            return Err(refuse(
                "the input is not a core log",
                format!("offset=0, expected={}", String::from_utf8_lossy(LOG_MAGIC)),
            ));
        }
        let version_at = at.at();
        let version = at.u16("header version")?;
        let states = match version {
            LOG_VERSION_1 => StateScheme::Whole,
            LOG_VERSION_2 => StateScheme::Leaves,
            LOG_VERSION => StateScheme::Added,
            _ => {
                return Err(refuse(
                    "unknown log version",
                    format!(
                        "offset={version_at}, version={version}, \
                         supported={LOG_VERSION_1} to {LOG_VERSION}"
                    ),
                ))
            }
        };
        let len = at.u32("header identity length")? as usize;
        let identity_at = at.at();
        let identity_bytes = at.take(len, "header identity record")?;
        let identity = Identity::decode(identity_bytes, identity_at)?;
        let mut log = CoreLog::with_states(&identity, states);
        let mut frame = 0usize;
        // Whether the steps so far name their kernels: a log never mixes
        // steps that do with steps that do not (`bind_kernels`).
        let mut names_kernels: Option<bool> = None;
        while at.remaining() > 0 {
            let frame_at = at.at();
            let Frame {
                kind,
                body_at,
                body,
                stored,
                measured_at,
                measured,
                link: stored_link,
            } = Frame::read(&mut at).map_err(|e| {
                refuse(
                    "a frame cannot be read",
                    format!("frame={frame}, frame_offset={frame_at}, cause=\"{e}\""),
                )
            })?;

            let computed = sha256(body);
            if computed != stored {
                return Err(refuse(
                    "a receipt's digest is not the digest of its bytes",
                    format!(
                        "frame={frame}, offset={body_at}, stored={stored}, computed={computed}"
                    ),
                ));
            }
            let link = log_link(log.head, kind, stored, measured);
            if link != stored_link {
                return Err(refuse(
                    "a frame does not link to the one before it",
                    format!(
                        "frame={frame}, offset={frame_at}, stored_link={stored_link}, \
                         computed_link={link}"
                    ),
                ));
            }
            let wrap = |cause: OmError, what: &str| {
                refuse(what, format!("frame={frame}, cause=\"{cause}\""))
            };
            match kind {
                KIND_STEP => {
                    let det = StepDeterministic::decode(body, body_at)
                        .map_err(|e| wrap(e, "a step body is malformed"))?;
                    let time = StepMeasured::decode(measured, measured_at)
                        .map_err(|e| wrap(e, "a step's measured part is malformed"))?;
                    if det.identity != identity.digest() {
                        return Err(refuse(
                            "a step belongs to another identity",
                            format!(
                                "frame={frame}, step_identity={}, log_identity={}",
                                det.identity,
                                identity.digest()
                            ),
                        ));
                    }
                    check_measured(&det, &time).map_err(|(what, detail)| {
                        refuse(what, format!("frame={frame}, {detail}"))
                    })?;
                    let names = !det.is_version_1();
                    if *names_kernels.get_or_insert(names) != names {
                        return Err(refuse(
                            "a log mixes steps that name their kernels with steps that do not",
                            format!("frame={frame}, step_version={}", det.version()),
                        ));
                    }
                    if log.closed.contains(det.request_id) {
                        return Err(refuse(
                            "a step follows the receipt of its request",
                            format!("frame={frame}, request_id={}", det.request_id),
                        ));
                    }
                    let state = log
                        .open
                        .entry(det.request_id)
                        .or_insert_with(RequestState::new);
                    state.admit(&det, stored, states).map_err(|f| {
                        refuse(
                            f.what,
                            format!(
                                "frame={frame}, request_id={}, step_index={}, {}",
                                det.request_id, det.step_index, f.detail
                            ),
                        )
                    })?;
                    log.entries.push(Entry::Step(StepReceipt {
                        det,
                        measured: time,
                        digest: stored,
                        link,
                    }));
                }
                KIND_REQUEST => {
                    let det = RequestDeterministic::decode(body, body_at)
                        .map_err(|e| wrap(e, "a request body is malformed"))?;
                    let time = RequestMeasured::decode(measured, measured_at)
                        .map_err(|e| wrap(e, "a request's measured part is malformed"))?;
                    log.admit_request(&det, frame)?;
                    log.last_request = stored;
                    log.entries.push(Entry::Request(RequestReceipt {
                        det,
                        measured: time,
                        digest: stored,
                        link,
                    }));
                }
                other => {
                    return Err(refuse(
                        "unknown frame kind",
                        format!("frame={frame}, offset={frame_at}, kind={other:#04x}"),
                    ))
                }
            }
            log.head = link;
            frame += 1;
        }
        if let Some((id, state)) = log.open.iter().next().filter(|_| !unclosed) {
            return Err(refuse(
                "a request has steps and no request receipt",
                format!(
                    "request_id={id}, steps={}, frames={frame}",
                    state.step_count
                ),
            ));
        }
        if log.head != expected_head {
            return Err(refuse(
                "the log's head is not the head the caller holds",
                format!(
                    "frames={frame}, found_head={}, expected_head={expected_head}",
                    log.head
                ),
            ));
        }
        log.read = true;
        Ok(log)
    }

    /// Checks a request receipt read from a file against what its steps
    /// derive, and closes the request.
    fn admit_request(&mut self, det: &RequestDeterministic, frame: usize) -> Result<(), OmError> {
        let id = det.request_id;
        if det.identity != self.identity.digest() {
            return Err(refuse(
                "a request belongs to another identity",
                format!("frame={frame}, request_id={id}"),
            ));
        }
        if self.closed.contains(id) {
            return Err(refuse(
                "a request has two receipts",
                format!("frame={frame}, request_id={id}"),
            ));
        }
        let state = self.open.remove(&id).unwrap_or_else(RequestState::new);
        if state.step_count > 0 && state.open != Some(det.request_digest) {
            return Err(refuse(
                "a request's opening digest is not the one its first step links to",
                format!("frame={frame}, request_id={id}"),
            ));
        }
        if let Some(rule) = state.sampling {
            if rule != det.sampling {
                return Err(refuse(
                    "a request's sampling rule is not its steps'",
                    format!("frame={frame}, request_id={id}"),
                ));
            }
        }
        if u64::from(det.output_tokens) > u64::from(det.token_budget) {
            return Err(refuse(
                "a request produced more tokens than its budget",
                format!(
                    "frame={frame}, request_id={id}, output_tokens={}, token_budget={}",
                    det.output_tokens, det.token_budget
                ),
            ));
        }
        let state_at_end = state
            .page_at_end(self.states, det.page_at_end)
            .and_then(|()| state.state_at_end(self.states, det.state_at_end))
            .map_err(|f| {
                refuse(
                    f.what,
                    format!("frame={frame}, request_id={id}, {}", f.detail),
                )
            })?;
        let expected = state.complete(
            self.identity.digest(),
            id,
            Supplied {
                opened: Opened {
                    request_digest: det.request_digest,
                    prompt_tokens: det.prompt_tokens,
                    token_budget: det.token_budget,
                    time_budget_ms: det.time_budget_ms,
                    pages_restored: det.pages_restored.clone(),
                    snapshots_restored: det.snapshots_restored.clone(),
                },
                sampling: det.sampling,
                close: RequestClose {
                    stop: det.stop,
                    pages_published: det.pages_published.clone(),
                    snapshots_published: det.snapshots_published.clone(),
                    kv_bytes_read: det.kv_bytes_read.clone(),
                    state_at_end,
                    page_at_end: det.page_at_end,
                },
            },
            self.last_request,
        );
        let differing: Vec<RequestField> = expected.differing_fields(det);
        if let Some(first) = differing.first() {
            return Err(refuse(
                "a request receipt is not what its steps derive",
                format!(
                    "frame={frame}, request_id={id}, field={first}, differing={}",
                    differing
                        .iter()
                        .map(|f| f.name())
                        .collect::<Vec<_>>()
                        .join("+")
                ),
            ));
        }
        self.closed.insert(id);
        Ok(())
    }

    /// Writes the log to a new file of its owner's alone and returns its
    /// head, which the caller must keep to verify it later. Refuses if `path`
    /// exists: a log is never overwritten. Durable, or nothing is left at
    /// `path` ([`om_private::write_new_own`]).
    pub fn write_new(&self, path: &Path) -> Result<Digest32, OmError> {
        let bytes = self.encode()?;
        om_private::write_new_own(path, &bytes).map_err(|e| {
            let what = if e.kind() == std::io::ErrorKind::AlreadyExists {
                "cannot create the log file"
            } else {
                "cannot write the log file"
            };
            refuse(what, format!("path={}, error=\"{e}\"", path.display()))
        })?;
        Ok(self.head)
    }
}

/// The rules that tie a step's measured part to its body.
fn check_measured(
    det: &StepDeterministic,
    measured: &StepMeasured,
) -> Result<(), (&'static str, String)> {
    match (&det.launches, &measured.launch_times) {
        (Reported::Value(list), Reported::Value(times)) if list.len() != times.len() => Err((
            "a step has a time for a different number of launches than it has launches",
            format!("launches={}, launch_times={}", list.len(), times.len()),
        )),
        (Reported::NotReported(_), Reported::Value(times)) => Err((
            "a step has launch times and no launches",
            format!("launch_times={}", times.len()),
        )),
        _ => Ok(()),
    }
}

/// One frame as it lies in the file, not yet checked.
struct Frame<'a> {
    kind: u8,
    body_at: usize,
    body: &'a [u8],
    stored: Digest32,
    measured_at: usize,
    measured: &'a [u8],
    link: Digest32,
}

impl<'a> Frame<'a> {
    fn read(at: &mut Reader<'a>) -> Result<Frame<'a>, OmError> {
        let kind = at.u8("frame kind")?;
        let (body_at, body) = part(at, "body length", "body")?;
        let stored = at.digest("digest")?;
        let (measured_at, measured) = part(at, "measured length", "measured part")?;
        Ok(Frame {
            kind,
            body_at,
            body,
            stored,
            measured_at,
            measured,
            link: at.digest("link")?,
        })
    }
}

/// A length-prefixed part of a frame and its offset. The length is held to
/// the limit before anything is taken.
fn part<'a>(at: &mut Reader<'a>, length: &str, field: &str) -> Result<(usize, &'a [u8]), OmError> {
    let from = at.at();
    let len = at.u32(length)? as usize;
    if len > MAX_FRAME_BYTES {
        return Err(at.refuse_at(
            from,
            "a frame part is longer than the limit",
            format_args!("field={length}, len={len}, max={MAX_FRAME_BYTES}"),
        ));
    }
    Ok((at.at(), at.take(len, field)?))
}
