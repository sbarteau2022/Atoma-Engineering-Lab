//! The persistent core's log, written on its own thread.
//!
//! Provenance: written in this repository (2026-12-16, packet S-7a, the first
//! answer the frozen block PR-INF-1-M1 names to the loss of R-035). No source
//! file is carried.
//!
//! A step's receipt proves the recurrent state after it: by the digest of what
//! its one token added, where the engine says that, else by the digest of the
//! whole state, tens of megabytes on a hybrid model, which is also what the
//! receipt of a request ends with (packet STATE-ADD). Every receipt is chained
//! to the one before. [`LogWriter`] takes that work off the thread that drives the
//! engine: the driver takes a lease on the state's arrays (packet RES) or,
//! where the engine has only the snapshot's own memory, which the next step may
//! reuse, a copy of its bytes, and hands that over with the rest of the receipt.
//! [`DIGESTERS`] threads compute the digests, one state each, and one thread
//! appends, in the order the driver sent, waiting for each step's digest. So
//! the log holds the bytes it held when the driver wrote it itself: a digest
//! is SHA-256 over one state whichever thread computes it, and a step's
//! sequences, whose states are separate, are digested side by side.
//!
//! # What changes for the caller
//!
//! - **A refusal arrives later.** The log's own rules are applied on the
//!   writer's thread. The first refusal is kept, nothing is appended after
//!   it, and the next call here returns it; [`LogWriter::into_log`] returns
//!   it at the latest, so no run record is written over one. A token may have
//!   left the server before its step was found unrecordable.
//! - **The queue is bounded.** At most [`QUEUE`] operations wait. When the
//!   writer falls behind, the driver waits for it, so the states in memory
//!   are at most `QUEUE + 2`: those queued, one whose digest the writer waits
//!   for and one in the driver's hands. A state being digested is one of
//!   these. The driver also keeps the state after the last step of each live
//!   request whose step was proven by what it added, for the request's end.
//! - **State buffers come back.** Once a state is digested its buffer is
//!   returned and [`LogWriter::buffer`] hands it out again, so the driver's
//!   copy lands in memory that is already mapped (no allocation, zero-fill or
//!   page faults on the driver's thread). A lease ends there instead. At most `QUEUE + 2` spares are kept;
//!   one more is freed, so a driver that takes none back holds no more.

use crate::journal::{CheckpointParts, Journal};
use crate::policy::refuse;
use crate::run::{RunCounts, RunHeads, RunManifest};
use om_core::ir::{Reported, RequestMeasured, StateProof, StepMeasured};
use om_core::{
    CoreLog, Identity, KernelBinding, RequestClose, RequestOpen, StateScheme, StepDraft,
};
use om_engine_sys::engine::StateLease;
use om_ir::OmError;
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

/// Operations that may wait for the writer.
pub(crate) const QUEUE: usize = 4;
/// Threads that digest states, at most; fewer on a machine with fewer cores.
/// Four is the queue: no more states than that wait at once for long.
const DIGESTERS: usize = 4;

/// The state after a step, or what the step added to it, in the driver's
/// hands.
pub(crate) enum State {
    Copied(Vec<u8>),
    Leased(StateLease),
}

/// What a step's receipt is to prove of the state.
pub(crate) enum Prove {
    /// All of it.
    Whole(State),
    /// What the step added to it.
    Added(State),
}

/// Bytes to digest, and where the digest goes.
struct Job {
    prove: Prove,
    scheme: StateScheme,
    to: SyncSender<Result<StateProof, OmError>>,
}

enum Op {
    Begin(RequestOpen),
    Step {
        request: u64,
        draft: Box<StepDraft>,
        /// The digest of the state after the step, once a digester has it;
        /// the writer puts it in the draft. `None` leaves the draft as it is.
        state: Option<Receiver<Result<StateProof, OmError>>>,
        measured: StepMeasured,
    },
    Finish {
        request: u64,
        close: RequestClose,
        /// The digest of the whole state after the request's last step, put
        /// in the close; `None` leaves the close as it is.
        end: Option<Receiver<Result<StateProof, OmError>>>,
        measured: RequestMeasured,
    },
    /// A copy of the log once everything sent before this is in it.
    Copy(Sender<CoreLog>),
    /// Packet WAL-1. Appends the run's new frames and a checkpoint to the
    /// journal, as one record with one sync, once everything sent before
    /// this is in the log.
    Checkpoint {
        parts: Box<CheckpointParts>,
        journal: Arc<Mutex<Journal>>,
    },
    /// Answered once everything sent before this is done.
    Sync(Sender<()>),
}

pub(crate) struct LogWriter {
    /// `None` once the writer has been told to end.
    ops: Option<SyncSender<Op>>,
    /// `None` once the digesters have been told to end.
    jobs: Option<Sender<Job>>,
    thread: Option<JoinHandle<CoreLog>>,
    digesters: Vec<JoinHandle<()>>,
    states: StateScheme,
    /// The first refusal of the log.
    refused: Arc<OnceLock<OmError>>,
    /// State buffers that have been digested and handed back.
    spare: Receiver<Vec<u8>>,
}

/// Digests states until the driver has gone, taking one at a time.
fn digest(identity: &Identity, jobs: &Mutex<Receiver<Job>>, spare: &SyncSender<Vec<u8>>) {
    loop {
        // The lock is held while waiting for a job and not while digesting.
        // It cannot be poisoned by a digest, only by a panic in `recv`.
        let Ok(Ok(Job { prove, scheme, to })) = jobs.lock().map(|j| j.recv()) else {
            return;
        };
        // The state goes back before its digest is out, so a driver that has
        // seen the step in the log finds the buffer.
        let digest = match prove {
            Prove::Added(State::Copied(bytes)) => {
                Ok(StateProof::Added(identity.tag_state_update(&[&bytes])))
            }
            Prove::Added(State::Leased(mut lease)) => lease
                .parts()
                .map(|parts| StateProof::Added(identity.tag_state_update(&parts))),
            Prove::Whole(State::Copied(bytes)) => {
                let digest = identity.tag_state_parts(scheme, &[&bytes]);
                // Freed when the spares are full or the driver has gone.
                let _ = spare.try_send(bytes);
                Ok(StateProof::Whole(digest))
            }
            Prove::Whole(State::Leased(mut lease)) => lease
                .parts()
                .map(|parts| StateProof::Whole(identity.tag_state_parts(scheme, &parts))),
        };
        // The writer has gone, or dropped the step after a refusal.
        let _ = to.send(digest);
    }
}

fn apply(log: &mut CoreLog, op: Op) -> Result<(), OmError> {
    match op {
        Op::Begin(open) => log.begin(open).map(drop),
        Op::Step {
            request,
            mut draft,
            state,
            measured,
        } => {
            if let Some(proof) = state {
                let proof = proof.recv().map_err(|_| gone())??;
                draft.state_after = Reported::Value(Some(proof));
            }
            log.record_step(request, *draft, measured).map(drop)
        }
        Op::Finish {
            request,
            mut close,
            end,
            measured,
        } => {
            if let Some(proof) = end {
                close.state_at_end = match proof.recv().map_err(|_| gone())?? {
                    StateProof::Whole(digest) => Some(digest),
                    StateProof::Added(_) => {
                        return Err(refuse(
                            "drive.record",
                            "a request's end is proven by its whole state only",
                            format!("request={request}"),
                        ))
                    }
                };
            }
            log.finish(request, close, measured).map(drop)
        }
        Op::Copy(to) => {
            // The caller may have gone; then nobody wants the copy.
            let _ = to.send(log.clone());
            Ok(())
        }
        Op::Checkpoint { parts, journal } => checkpoint(log, &parts, &journal),
        Op::Sync(to) => {
            let _ = to.send(());
            Ok(())
        }
    }
}

/// Writes one checkpoint: the core log's part is taken from it here, where it
/// holds exactly what the driver had sent when it asked. A refusal ends the
/// log, so entries taken for a checkpoint that was not written are not missed.
fn checkpoint(
    log: &mut CoreLog,
    parts: &CheckpointParts,
    journal: &Mutex<Journal>,
) -> Result<(), OmError> {
    let mut journal = journal
        .lock()
        .map_err(|_| refuse("drive.journal", "the journal's lock is poisoned", ""))?;
    let core_tail = log.take_frames();
    let [inputs, decisions, regulator, forward] = &parts.tails;
    let manifest = RunManifest {
        version: crate::run::MANIFEST_VERSION,
        heads: RunHeads {
            input: parts.heads[0],
            decision: parts.heads[1],
            core: log.head(),
            regulator: parts.heads[2],
            forward: parts.heads[3],
        },
        identity: log.identity().digest(),
        sched_policy: parts.sched_policy,
        regulator_policy: parts.regulator_policy,
        regulator_mode: parts.regulator_mode,
        ms_per_tick: parts.ms_per_tick,
        counts: RunCounts {
            inputs: parts.counts[0],
            decisions: parts.counts[1],
            core_entries: log.entry_count() as u64,
            regulator_receipts: parts.counts[2],
            forward_records: parts.counts[3],
        },
        activation: parts.activation,
    };
    journal
        .checkpoint(
            [inputs, decisions, &core_tail, regulator, forward],
            manifest,
        )
        .map(drop)
}

fn write(
    identity: Identity,
    kernels: Option<KernelBinding>,
    states: StateScheme,
    ops: Receiver<Op>,
    refused: Arc<OnceLock<OmError>>,
) -> CoreLog {
    let mut log = CoreLog::with_states(&identity, states);
    // Bound before anything is recorded (the log refuses it after), so every
    // step names the kernels of its band (K-R3).
    if let Some(binding) = kernels {
        if let Err(e) = log.bind_kernels(binding) {
            let _ = refused.set(e);
        }
    }
    // After a refusal the rest is taken and dropped, so a driver waiting for
    // room gets it and reads the refusal at its next call.
    for op in ops {
        if refused.get().is_none() {
            if let Err(e) = apply(&mut log, op) {
                let _ = refused.set(e);
            }
        }
    }
    log
}

fn gone() -> OmError {
    refuse("drive.record", "a thread of the log writer ended early", "")
}

impl LogWriter {
    /// Opens the writer of a log that binds `kernels`, if any, and digests its
    /// states by `states`.
    pub fn open(
        identity: Identity,
        kernels: Option<KernelBinding>,
        states: StateScheme,
    ) -> Result<LogWriter, OmError> {
        let (ops, rx) = sync_channel(QUEUE);
        let (give_back, spare) = sync_channel(QUEUE + 2);
        let (jobs, taken) = channel();
        let refused = Arc::new(OnceLock::new());
        let theirs = Arc::clone(&refused);
        let failed = |e: std::io::Error| {
            refuse(
                "drive.record",
                "a thread of the log writer did not start",
                format!("cause=\"{e}\""),
            )
        };
        let taken = Arc::new(Mutex::new(taken));
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        // A thread already started ends when `jobs` is dropped by an error.
        let digesters = (0..cores.min(DIGESTERS))
            .map(|i| {
                let (identity, taken) = (identity.clone(), Arc::clone(&taken));
                let spare = give_back.clone();
                std::thread::Builder::new()
                    .name(format!("om-drive-sha{i}"))
                    .spawn(move || digest(&identity, &taken, &spare))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(failed)?;
        let thread = std::thread::Builder::new()
            .name("om-drive-log".to_string())
            .spawn(move || write(identity, kernels, states, rx, theirs))
            .map_err(failed)?;
        Ok(LogWriter {
            ops: Some(ops),
            jobs: Some(jobs),
            thread: Some(thread),
            digesters,
            states,
            refused,
            spare,
        })
    }

    /// A buffer for the next state to send: one already digested, else a new empty one.
    pub fn buffer(&self) -> Vec<u8> {
        self.spare.try_recv().unwrap_or_default()
    }

    fn ok(&self) -> Result<(), OmError> {
        self.refused.get().map_or(Ok(()), |e| Err(e.clone()))
    }

    fn send(&self, op: Op) -> Result<(), OmError> {
        self.ok()?;
        let ops = self.ops.as_ref().ok_or_else(gone)?;
        ops.send(op).map_err(|_| gone())
    }

    pub fn begin(&self, open: RequestOpen) -> Result<(), OmError> {
        self.send(Op::Begin(open))
    }

    /// How the log's receipts prove states.
    pub fn states(&self) -> StateScheme {
        self.states
    }

    /// Starts a digest now, while earlier steps are still queued.
    fn digest(&self, prove: Prove) -> Result<Receiver<Result<StateProof, OmError>>, OmError> {
        let (to, digest) = sync_channel(1);
        let jobs = self.jobs.as_ref().ok_or_else(gone)?;
        let scheme = self.states;
        jobs.send(Job { prove, scheme, to }).map_err(|_| gone())?;
        Ok(digest)
    }

    pub fn step(
        &self,
        request: u64,
        draft: StepDraft,
        prove: Option<Prove>,
        measured: StepMeasured,
    ) -> Result<(), OmError> {
        self.ok()?;
        let state = prove.map(|p| self.digest(p)).transpose()?;
        self.send(Op::Step {
            request,
            draft: Box::new(draft),
            state,
            measured,
        })
    }

    /// `end`: the state after the request's last step, when that step's receipt
    /// proves only what it added.
    pub fn finish(
        &self,
        request: u64,
        close: RequestClose,
        end: Option<State>,
        measured: RequestMeasured,
    ) -> Result<(), OmError> {
        self.ok()?;
        let end = end.map(|s| self.digest(Prove::Whole(s))).transpose()?;
        self.send(Op::Finish {
            request,
            close,
            end,
            measured,
        })
    }

    /// The log with everything sent so far in it. Waits for the writer.
    pub fn copy(&self) -> Result<CoreLog, OmError> {
        let (to, from) = channel();
        self.send(Op::Copy(to))?;
        // After a refusal the writer drops the request unanswered.
        from.recv()
            .map_err(|_| self.ok().err().unwrap_or_else(gone))
    }

    /// Packet WAL-1. Queues a checkpoint of the journal behind everything
    /// sent so far. A refusal (a write that failed) arrives at a later call.
    pub(crate) fn checkpoint(
        &self,
        parts: CheckpointParts,
        journal: Arc<Mutex<Journal>>,
    ) -> Result<(), OmError> {
        self.send(Op::Checkpoint {
            parts: Box::new(parts),
            journal,
        })
    }

    /// Waits until everything sent so far is done, checkpoints included.
    pub fn sync(&self) -> Result<(), OmError> {
        let (to, from) = channel();
        self.send(Op::Sync(to))?;
        from.recv()
            .map_err(|_| self.ok().err().unwrap_or_else(gone))
    }

    /// Ends the writer and hands over the log, or the first refusal.
    pub fn into_log(mut self) -> Result<CoreLog, OmError> {
        // The writer first: it waits for the digests of the steps queued.
        drop(self.ops.take());
        let thread = self.thread.take().ok_or_else(gone)?;
        let log = thread.join().map_err(|_| gone())?;
        self.ok()?;
        Ok(log)
    }
}

impl Drop for LogWriter {
    fn drop(&mut self) {
        drop(self.ops.take());
        if let Some(thread) = self.thread.take() {
            // A panic there was already reported to a caller as `gone`, or
            // the run is being abandoned and writes nothing.
            let _ = thread.join();
        }
        drop(self.jobs.take());
        for digester in self.digesters.drain(..) {
            let _ = digester.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_common as common;
    use om_core::ir::{NotReportedReason as Why, RowOutput, SamplingRule, StopReason};
    use om_engine_ir::ids::Phase;
    use om_ir::digest::Digest32;

    fn identity() -> Identity {
        common::Fixture::new(true).identity
    }

    fn open(id: u64) -> RequestOpen {
        RequestOpen {
            request_id: id,
            prompt: vec![3, 4],
            sampling: SamplingRule::GREEDY,
            token_budget: 64,
            time_budget_ms: u32::MAX,
            pages_restored: Vec::new(),
            snapshots_restored: Vec::new(),
        }
    }

    fn draft(position: u32, state_after: Reported<Option<StateProof>>) -> StepDraft {
        StepDraft {
            phase: Phase::PrefillChunk,
            position_start: position,
            input_tokens: vec![3],
            outputs: vec![RowOutput::Unused],
            plan_id: u64::from(position) + 1,
            engine_receipt: Digest32([6; 32]),
            band: Reported::NotReported(Why::NoKernelRegistry),
            launches: Reported::NotReported(Why::NoPerKernelCounters),
            weight_bytes_read: Reported::NotReported(Why::NoPerKernelCounters),
            pages_read: Vec::new(),
            pages_appended: Vec::new(),
            state_after,
            logits: Reported::NotReported(Why::LogitsNotRequested),
            store_calls: Reported::NotReported(Why::NoStoreCounter),
            compiles: Reported::NotReported(Why::NoBuildCounters),
            graph_builds: Reported::NotReported(Why::NoBuildCounters),
            refusal: None,
        }
    }

    fn measured() -> StepMeasured {
        StepMeasured {
            wall_ns: 1,
            encode_ns: 1,
            gpu_ns: Reported::NotReported(Why::NoGpuTimer),
            launch_times: Reported::NotReported(Why::NoPerKernelCounters),
        }
    }

    fn close() -> RequestClose {
        RequestClose {
            stop: StopReason::Cancelled,
            pages_published: Vec::new(),
            snapshots_published: Vec::new(),
            kv_bytes_read: Reported::NotReported(Why::NoKvByteCounter),
            state_at_end: None,
            page_at_end: None,
        }
    }

    const END: RequestMeasured = RequestMeasured { total_wall_ns: 2 };

    /// Two interleaved requests, with states of unequal size so that a writer
    /// that took the quick one first would be seen. The log the writer keeps
    /// is, byte for byte, the one made by calling the log in line.
    #[test]
    fn the_writers_log_is_the_one_written_in_line() {
        let id = identity();
        let state = |k: u32| vec![k as u8; if k.is_multiple_of(2) { 3 << 20 } else { 5 }];
        let w = LogWriter::open(id.clone(), None, StateScheme::default()).unwrap();
        let mut plain = CoreLog::new(&id);
        for r in [1, 2] {
            w.begin(open(r)).unwrap();
            plain.begin(open(r)).unwrap();
        }
        for k in 0..24u32 {
            let r = u64::from(k % 2) + 1;
            let bytes = state(k / 2 + k % 2);
            let tag = id.tag_state_parts(Default::default(), &[&bytes]);
            w.step(
                r,
                draft(k / 2, Reported::Value(None)),
                Some(Prove::Whole(State::Copied(bytes))),
                measured(),
            )
            .unwrap();
            plain
                .record_step(
                    r,
                    draft(k / 2, Reported::Value(Some(StateProof::Whole(tag)))),
                    measured(),
                )
                .unwrap();
        }
        assert_eq!(w.copy().unwrap().head(), plain.head(), "mid-run");
        for r in [2, 1] {
            w.finish(r, close(), None, END).unwrap();
            plain.finish(r, close(), END).unwrap();
        }
        let log = w.into_log().unwrap();
        assert_eq!(log.head(), plain.head());
        assert_eq!(log.encode().unwrap(), plain.encode().unwrap());
    }

    /// A digested state's buffer is handed out again, and what the driver
    /// writes into it is what the next receipt digests. Buffers nobody takes
    /// back are not kept past the bound.
    #[test]
    fn a_digested_states_buffer_comes_back_and_the_spares_are_bounded() {
        let id = identity();
        let w = LogWriter::open(id.clone(), None, StateScheme::default()).unwrap();
        let mut plain = CoreLog::new(&id);
        w.begin(open(1)).unwrap();
        plain.begin(open(1)).unwrap();
        let mut step = |k: u32, bytes: Vec<u8>| {
            let tag = id.tag_state_parts(Default::default(), &[&bytes]);
            plain
                .record_step(
                    1,
                    draft(k, Reported::Value(Some(StateProof::Whole(tag)))),
                    measured(),
                )
                .unwrap();
            let state = Some(Prove::Whole(State::Copied(bytes)));
            w.step(1, draft(k, Reported::Value(None)), state, measured())
                .unwrap();
        };
        assert_eq!(w.buffer().capacity(), 0, "none before a state is sent");
        let first = vec![1u8; 4096];
        let at = first.as_ptr();
        step(0, first);
        w.copy().unwrap(); // the writer is past step 0
        let mut again = w.buffer();
        assert_eq!((again.as_ptr(), again.len()), (at, 4096));
        again.fill(2);
        step(1, again);
        for k in 2..20 {
            step(k, vec![k as u8; 64]);
        }
        let head = w.copy().unwrap().head();
        let mut spares = 0;
        while w.buffer().capacity() != 0 {
            spares += 1;
        }
        assert_eq!(spares, QUEUE + 2);
        assert_eq!(head, plain.head());
    }

    /// A step for a request that is not open is refused by the log on the
    /// writer's thread. Every later call says so, none blocks although more
    /// are made than the queue holds, and there is no log to be had.
    #[test]
    fn a_refusal_on_the_writers_thread_reaches_the_next_call_and_ends_the_log() {
        let w = LogWriter::open(identity(), None, StateScheme::default()).unwrap();
        w.begin(open(1)).unwrap();
        w.step(9, draft(0, Reported::Value(None)), None, measured())
            .unwrap();
        let want = "a step for a request that is not open";
        let e = w.copy().unwrap_err().to_string();
        assert!(e.contains(want), "{e}");
        for _ in 0..3 * QUEUE {
            let e = w
                .step(1, draft(0, Reported::Value(None)), None, measured())
                .unwrap_err()
                .to_string();
            assert!(e.contains(want), "{e}");
        }
        let e = w.into_log().unwrap_err().to_string();
        assert!(e.contains(want), "{e}");
    }

    /// The refusal of the last operation has no later call to reach: ending
    /// the log returns it.
    #[test]
    fn a_refusal_of_the_last_operation_is_returned_at_the_end() {
        let w = LogWriter::open(identity(), None, StateScheme::default()).unwrap();
        w.finish(5, close(), None, END).unwrap();
        let e = w.into_log().unwrap_err().to_string();
        assert!(e.contains("cannot be finished"), "{e}");
    }

    /// Bytes of one recurrent state of Qwen3.5-0.8B, and at most of what a
    /// token adds to it: 18 layers of 16 heads, 128 by 128, and 3 rows of
    /// 6,144 convolution inputs; of a token one such row and k, v, g, beta.
    const WHOLE: usize = 18 * (16 * 128 * 128 + 3 * 6144) * 4;
    const ADDED: usize = 18 * (16 * (128 + 128 + 2) + 6144) * 4;

    fn parts() -> CheckpointParts {
        CheckpointParts {
            tails: std::array::from_fn(|_| vec![0x5a; 512]),
            counts: [1; 4],
            heads: [Digest32::ZERO; 4],
            sched_policy: Digest32::ZERO,
            regulator_policy: Digest32::ZERO,
            regulator_mode: om_regulator::ir::regulator::Mode::Shadow,
            ms_per_tick: 1,
            activation: None,
        }
    }

    /// One wave of `streams` requests as the driver sends it: `prompt` plans
    /// that prove whole states, `decode` plans that prove what was added, a
    /// checkpoint after each plan and the whole states at the end. `gap` is
    /// the time the engine would take between plans. The bytes are filled in,
    /// not computed by a model. Returns the encoded log, each plan's time in
    /// `step` and in `checkpoint`, and the wall time with the drain and the last
    /// sync in it.
    fn wave(
        streams: u64,
        (prompt, decode): (u32, u32),
        gap: std::time::Duration,
        name: &str,
    ) -> (Vec<u8>, Vec<[u64; 2]>, u64) {
        let id = identity();
        let dir = std::env::temp_dir().join(format!("om-writer-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let journal = Journal::create(&dir, Default::default(), &[]).unwrap();
        let journal = Arc::new(Mutex::new(journal));
        let w = LogWriter::open(id, None, StateScheme::Added).unwrap();
        for r in 1..=streams {
            w.begin(open(r)).unwrap();
        }
        let filled = |r: u64, k: u32, n: usize| vec![(r as u32 * 31 + k) as u8; n];
        let (mut sent, start) = (Vec::new(), std::time::Instant::now());
        for k in 0..prompt + decode {
            std::thread::sleep(gap);
            let states: Vec<Prove> = (1..=streams)
                .map(|r| match k < prompt {
                    true => Prove::Whole(State::Copied(filled(r, k, WHOLE))),
                    false => Prove::Added(State::Copied(filled(r, k, ADDED))),
                })
                .collect();
            let at = std::time::Instant::now();
            for (r, prove) in (1..=streams).zip(states) {
                let mut d = draft(k, Reported::Value(None));
                d.plan_id = u64::from(k) + 1;
                w.step(r, d, Some(prove), measured()).unwrap();
            }
            let steps = at.elapsed().as_nanos() as u64;
            w.checkpoint(parts(), Arc::clone(&journal)).unwrap();
            sent.push([steps, at.elapsed().as_nanos() as u64 - steps]);
        }
        for r in 1..=streams {
            let end = Some(State::Copied(filled(r, u32::MAX, WHOLE)));
            w.finish(r, close(), end, END).unwrap();
        }
        w.checkpoint(parts(), journal).unwrap();
        let log = w.into_log().unwrap();
        let wall = start.elapsed().as_nanos() as u64;
        let read = crate::journal::read_checkpoints(&dir).unwrap();
        assert_eq!(read.all.len() as u32, prompt + decode + 1);
        assert_eq!(read.torn_bytes, 0);
        std::fs::remove_dir_all(&dir).unwrap();
        // The frames went to the journal: the head binds every one of them.
        (log.head().0.to_vec(), sent, wall)
    }

    /// Issue 348. A measurement, not a check: the driver's hand-over at the
    /// sizes of the served checkpoint, on this machine's processor and disk.
    /// `cargo test --release -p om-drive --lib handoff_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement: run by hand with --release --nocapture"]
    fn handoff_cost() {
        let ms = |n: u64| n as f64 / 1e6;
        let gap = std::env::var("OM_WRITER_GAP_MS").map_or(20, |g| g.parse().unwrap());
        for streams in [4u64, 8] {
            for round in 0..5 {
                let gap = std::time::Duration::from_millis(gap);
                let (head, sent, wall) = wave(streams, (4, 128), gap, "cost");
                let mut added: Vec<u64> = sent[4..].iter().map(|s| s[0]).collect();
                added.sort_unstable();
                let saved = sent[4..].iter().map(|s| s[1]).sum::<u64>() / added.len() as u64;
                println!(
                    "WRITER streams={streams} round={round} whole_ms={:.3} added_ms={:.4} added_p99_ms={:.4} checkpoint_ms={:.4} wall_ms={:.1} head={:02x}{:02x}{:02x}{:02x}",
                    ms(sent[..4].iter().map(|s| s[0]).sum::<u64>() / 4),
                    ms(added.iter().sum::<u64>() / added.len() as u64),
                    ms(added[(added.len() - 1) * 99 / 100]),
                    ms(saved),
                    ms(wall), head[0], head[1], head[2], head[3],
                );
            }
        }
    }
}
