//! The persistent core's log, written on its own thread.
//!
//! Provenance: written in this repository (2026-12-16, packet S-7a, the first
//! answer the frozen block PR-INF-1-M1 names to the loss of R-035). No source
//! file is carried.
//!
//! A step's receipt holds the digest of the recurrent state after it, tens of
//! megabytes on a hybrid model, and every receipt is chained to the one
//! before. [`LogWriter`] takes that work off the thread that drives the
//! engine: the driver copies the state's bytes out, since the next step may
//! reuse the snapshot, and hands them over with the rest of the receipt. One
//! thread computes the digest and appends, in the order the driver sent, so
//! the log holds the bytes it held when the driver wrote it itself.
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
//!   are at most `QUEUE + 2`: those queued, one in the writer's hands and one
//!   in the driver's.
//! - **State buffers come back.** Once a state is digested its buffer is
//!   returned and [`LogWriter::buffer`] hands it out again, so the driver's
//!   copy lands in memory that is already mapped (no allocation, zero-fill or
//!   page faults on the driver's thread). At most `QUEUE + 2` spares are kept;
//!   one more is freed, so a driver that takes none back holds no more.

use crate::policy::refuse;
use om_core::{CoreLog, Identity, KernelBinding, RequestClose, RequestOpen, StepDraft};
use om_ir::core::{Reported, RequestMeasured, StepMeasured};
use om_ir::OmError;
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, SyncSender};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;

/// Operations that may wait for the writer.
pub(crate) const QUEUE: usize = 4;

enum Op {
    Begin(RequestOpen),
    Step {
        request: u64,
        draft: Box<StepDraft>,
        /// The state's bytes after the step; the writer puts their digest in
        /// the draft. `None` leaves the draft as it is.
        state: Option<Vec<u8>>,
        measured: StepMeasured,
    },
    Finish {
        request: u64,
        close: RequestClose,
        measured: RequestMeasured,
    },
    /// A copy of the log once everything sent before this is in it.
    Copy(Sender<CoreLog>),
}

pub(crate) struct LogWriter {
    /// `None` once the writer has been told to end.
    ops: Option<SyncSender<Op>>,
    thread: Option<JoinHandle<CoreLog>>,
    /// The first refusal of the log.
    refused: Arc<OnceLock<OmError>>,
    /// State buffers the writer has digested and handed back.
    spare: Receiver<Vec<u8>>,
}

fn apply(
    log: &mut CoreLog,
    identity: &Identity,
    op: Op,
    spare: &SyncSender<Vec<u8>>,
) -> Result<(), OmError> {
    match op {
        Op::Begin(open) => log.begin(open).map(drop),
        Op::Step {
            request,
            mut draft,
            state,
            measured,
        } => {
            if let Some(bytes) = state {
                draft.state_after = Reported::Value(Some(identity.tag_state(&bytes).digest()));
                // Freed when the spares are full or the driver has gone.
                let _ = spare.try_send(bytes);
            }
            log.record_step(request, *draft, measured).map(drop)
        }
        Op::Finish {
            request,
            close,
            measured,
        } => log.finish(request, close, measured).map(drop),
        Op::Copy(to) => {
            // The caller may have gone; then nobody wants the copy.
            let _ = to.send(log.clone());
            Ok(())
        }
    }
}

fn write(
    identity: Identity,
    kernels: Option<KernelBinding>,
    ops: Receiver<Op>,
    refused: Arc<OnceLock<OmError>>,
    spare: SyncSender<Vec<u8>>,
) -> CoreLog {
    let mut log = CoreLog::new(&identity);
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
            if let Err(e) = apply(&mut log, &identity, op, &spare) {
                let _ = refused.set(e);
            }
        }
    }
    log
}

fn gone() -> OmError {
    refuse("drive.record", "the log writer's thread ended early", "")
}

impl LogWriter {
    /// Opens the writer of a log that binds `kernels`, if any.
    pub fn open(identity: Identity, kernels: Option<KernelBinding>) -> Result<LogWriter, OmError> {
        let (ops, rx) = sync_channel(QUEUE);
        let (give_back, spare) = sync_channel(QUEUE + 2);
        let refused = Arc::new(OnceLock::new());
        let theirs = Arc::clone(&refused);
        let thread = std::thread::Builder::new()
            .name("om-drive-log".to_string())
            .spawn(move || write(identity, kernels, rx, theirs, give_back))
            .map_err(|e| {
                refuse(
                    "drive.record",
                    "the log writer's thread did not start",
                    format!("cause=\"{e}\""),
                )
            })?;
        Ok(LogWriter {
            ops: Some(ops),
            thread: Some(thread),
            refused,
            spare,
        })
    }

    /// A buffer for the next state to send: one the writer has finished
    /// with, else a new empty one.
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

    pub fn step(
        &self,
        request: u64,
        draft: StepDraft,
        state: Option<Vec<u8>>,
        measured: StepMeasured,
    ) -> Result<(), OmError> {
        self.send(Op::Step {
            request,
            draft: Box::new(draft),
            state,
            measured,
        })
    }

    pub fn finish(
        &self,
        request: u64,
        close: RequestClose,
        measured: RequestMeasured,
    ) -> Result<(), OmError> {
        self.send(Op::Finish {
            request,
            close,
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

    /// Ends the writer and hands over the log, or the first refusal.
    pub fn into_log(mut self) -> Result<CoreLog, OmError> {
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
    }
}

#[cfg(test)]
#[path = "../tests/common/mod.rs"]
pub(crate) mod common;

#[cfg(test)]
mod tests {
    use super::*;
    use om_ir::core::{NotReportedReason as Why, Phase, RowOutput, SamplingRule, StopReason};
    use om_ir::harness::Digest32;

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

    fn draft(position: u32, state_after: Reported<Option<Digest32>>) -> StepDraft {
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
        let w = LogWriter::open(id.clone(), None).unwrap();
        let mut plain = CoreLog::new(&id);
        for r in [1, 2] {
            w.begin(open(r)).unwrap();
            plain.begin(open(r)).unwrap();
        }
        for k in 0..24u32 {
            let r = u64::from(k % 2) + 1;
            let bytes = state(k / 2 + k % 2);
            let tag = id.tag_state(&bytes).digest();
            w.step(
                r,
                draft(k / 2, Reported::Value(None)),
                Some(bytes),
                measured(),
            )
            .unwrap();
            plain
                .record_step(r, draft(k / 2, Reported::Value(Some(tag))), measured())
                .unwrap();
        }
        assert_eq!(w.copy().unwrap().head(), plain.head(), "mid-run");
        for r in [2, 1] {
            w.finish(r, close(), END).unwrap();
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
        let w = LogWriter::open(id.clone(), None).unwrap();
        let mut plain = CoreLog::new(&id);
        w.begin(open(1)).unwrap();
        plain.begin(open(1)).unwrap();
        let mut step = |k: u32, bytes: Vec<u8>| {
            let tag = id.tag_state(&bytes).digest();
            plain
                .record_step(1, draft(k, Reported::Value(Some(tag))), measured())
                .unwrap();
            w.step(1, draft(k, Reported::Value(None)), Some(bytes), measured())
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
        let w = LogWriter::open(identity(), None).unwrap();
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
        let w = LogWriter::open(identity(), None).unwrap();
        w.finish(5, close(), END).unwrap();
        let e = w.into_log().unwrap_err().to_string();
        assert!(e.contains("cannot be finished"), "{e}");
    }
}
