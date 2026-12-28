//! The scheduler with its logs kept in memory, for the tests of this crate.
//!
//! Provenance: see [`crate::machine`].

use super::*;
use crate::log::{DecisionLog, InputLog};

/// A [`SchedulerCore`] with its logs kept in memory, and typed methods for
/// each input. It exists for small drivers and tests: it grows with the
/// number of inputs, which the bare core does not. A driver that must run
/// without bound calls [`SchedulerCore::apply`] and writes the receipts
/// where it likes.
pub struct Session {
    pub(super) core: SchedulerCore,
    pub(super) inputs: InputLog,
    pub(super) decisions: DecisionLog,
    pub(super) io: Vec<IoAction>,
    pub(super) stray: Vec<Completion>,
}

impl std::ops::Deref for Session {
    type Target = SchedulerCore;
    fn deref(&self) -> &SchedulerCore {
        &self.core
    }
}

impl Session {
    /// Opens a core and keeps its logs.
    pub fn open(
        cfg: SchedulerConfig,
        pages: Vec<PageRef>,
        snapshots: Vec<SnapRef>,
        policy: Box<dyn Policy>,
    ) -> Result<Session, Refusal> {
        let (core, applied) = SchedulerCore::open(cfg, pages, snapshots, policy)?;
        Session::from_open(core, applied)
    }

    /// Wraps a core that was opened elsewhere, with the receipt of its
    /// opening, so that the logs start at that receipt. Refuses a receipt that
    /// is not this core's: its digests must be the core's chain heads.
    pub fn from_open(core: SchedulerCore, applied: Applied) -> Result<Session, Refusal> {
        if applied.input.digest() != core.input_head()
            || applied
                .decisions
                .last()
                .map_or(Digest32::ZERO, |d| d.digest())
                != core.decision_head()
        {
            return Err(inv(InvariantSite::LogChain, 0, 0));
        }
        let mut s = Session {
            core,
            inputs: InputLog::new(),
            decisions: DecisionLog::new(),
            io: Vec::new(),
            stray: Vec::new(),
        };
        match s.keep(applied) {
            Output::Refused(r) => Err(r),
            _ => Ok(s),
        }
    }

    /// Appends the receipts of one input to the logs. The receipts come from
    /// this core's chains, in order, so a failure here means the logs and the
    /// core disagree; that is reported as a fault, never passed over.
    fn keep(&mut self, applied: Applied) -> Output {
        let Applied {
            input,
            decisions,
            io,
            output,
        } = applied;
        let seq = input.body().seq;
        if self.inputs.push(input).is_err() {
            return Output::Refused(inv(InvariantSite::LogChain, 1, seq));
        }
        for d in decisions {
            let dseq = d.body().seq;
            if self.decisions.push(d).is_err() {
                return Output::Refused(inv(InvariantSite::LogChain, 2, dseq));
            }
        }
        self.io.extend(io);
        output
    }

    /// The core.
    pub fn core(&self) -> &SchedulerCore {
        &self.core
    }

    pub fn input_log(&self) -> &InputLog {
        &self.inputs
    }

    pub fn decision_log(&self) -> &DecisionLog {
        &self.decisions
    }

    /// Persistence work since the last call, oldest first.
    pub fn take_io(&mut self) -> Vec<IoAction> {
        std::mem::take(&mut self.io)
    }

    /// Completions of requests that ended while a step was planned (see
    /// [`FinishReason::PoolExhausted`]), since the last call.
    pub fn take_stray_completions(&mut self) -> Vec<Completion> {
        std::mem::take(&mut self.stray)
    }

    /// Applies one input and keeps its receipts.
    pub fn apply(&mut self, event: InputEvent) -> Output {
        let applied = self.core.apply(event);
        self.keep(applied)
    }

    /// Submits a request.
    pub fn submit(&mut self, req: Request) -> Result<(), Refusal> {
        match self.apply(InputEvent::Submit(req)) {
            Output::Refused(r) => Err(r),
            Output::Queued => Ok(()),
            other => Err(unexpected(InputCode::Submit, &other)),
        }
    }

    /// Submits a request with the typed spans that tile its prompt (packet
    /// DAG-2; only under `PrefixIndex::Dag`).
    pub fn submit_typed(&mut self, req: Request, spans: Vec<Span>) -> Result<(), Refusal> {
        match self.apply(InputEvent::SubmitTyped {
            request: req,
            spans,
        }) {
            Output::Refused(r) => Err(r),
            Output::Queued => Ok(()),
            other => Err(unexpected(InputCode::Submit, &other)),
        }
    }

    /// Cancels a request, waiting or running. The completions are those that
    /// finished at once; a request in flight finishes when its step does.
    pub fn cancel(&mut self, id: u64) -> Result<Vec<Completion>, Refusal> {
        match self.apply(InputEvent::Cancel { request: id }) {
            Output::Refused(r) => Err(r),
            Output::Cancelled { finished } => Ok(finished),
            other => Err(unexpected(InputCode::Cancel, &other)),
        }
    }

    /// Advances the logical clock.
    pub fn tick(&mut self, now: u64) -> Result<Vec<Completion>, Refusal> {
        match self.apply(InputEvent::Tick { now }) {
            Output::Refused(r) => Err(r),
            Output::Ticked { finished } => Ok(finished),
            other => Err(unexpected(InputCode::Tick, &other)),
        }
    }

    /// Asks for the next step. `None` means no plan was built (nothing to do,
    /// work that cannot be planned, or a step in flight).
    pub fn next_step(&mut self) -> Result<Option<StepPlan>, Refusal> {
        match self.apply(InputEvent::RequestStep) {
            Output::Refused(r) => Err(r),
            Output::Plan { plan, finished } => {
                self.stray.extend(finished);
                Ok(Some(plan))
            }
            Output::NoPlan { finished, .. } => {
                self.stray.extend(finished);
                Ok(None)
            }
            other => Err(unexpected(InputCode::RequestStep, &other)),
        }
    }

    /// Asks for the step after the one in flight. `None` means none was planned
    /// ahead (see the module documentation); the caller asks with
    /// [`Self::next_step`] once the step in flight is done.
    pub fn next_step_ahead(&mut self) -> Result<Option<StepPlan>, Refusal> {
        match self.apply(InputEvent::RequestStepAhead) {
            Output::Refused(r) => Err(r),
            Output::Plan { plan, finished } => {
                self.stray.extend(finished);
                Ok(Some(plan))
            }
            Output::NoPlan { finished, .. } => {
                self.stray.extend(finished);
                Ok(None)
            }
            other => Err(unexpected(InputCode::RequestStepAhead, &other)),
        }
    }

    /// Applies the engine's result for the step in flight.
    pub fn complete_step(&mut self, result: StepResult) -> Result<Vec<Completion>, Refusal> {
        match self.apply(InputEvent::StepResult(result)) {
            Output::Refused(r) => Err(r),
            Output::Stepped { finished } => Ok(finished),
            other => Err(unexpected(InputCode::StepResult, &other)),
        }
    }

    /// Fails the step in flight as a whole.
    pub fn fail_step(&mut self, plan_id: u64, status: i32) -> Result<Vec<Completion>, Refusal> {
        match self.apply(InputEvent::StepFailed { plan_id, status }) {
            Output::Refused(r) => Err(r),
            Output::StepFailed { finished } => Ok(finished),
            other => Err(unexpected(InputCode::StepFailed, &other)),
        }
    }

    /// Stage OFF. Confirms that the evicted checkpoint of `hash` is on disk.
    pub fn spilled(&mut self, hash: BlockHash) -> Result<(), Refusal> {
        match self.apply(InputEvent::Spilled { hash }) {
            Output::Refused(r) => Err(r),
            Output::Spilled => Ok(()),
            other => Err(unexpected(InputCode::Spilled, &other)),
        }
    }

    /// Stage OFF, page runs. Confirms that the evicted page of `hash` is on
    /// disk.
    pub fn page_spilled(&mut self, hash: BlockHash) -> Result<(), Refusal> {
        match self.apply(InputEvent::PageSpilled { hash }) {
            Output::Refused(r) => Err(r),
            Output::PageSpilled => Ok(()),
            other => Err(unexpected(InputCode::PageSpilled, &other)),
        }
    }

    /// The folder of restore points may hold `bytes`.
    pub fn disk_budget(
        &mut self,
        bytes: u64,
        page_bytes: u64,
        snapshot_bytes: u64,
    ) -> Result<(), Refusal> {
        match self.apply(InputEvent::DiskBudget {
            bytes,
            page_bytes,
            snapshot_bytes,
        }) {
            Output::Refused(r) => Err(r),
            Output::DiskBudget => Ok(()),
            other => Err(unexpected(InputCode::DiskBudget, &other)),
        }
    }
}

/// The input a [`Session`] method applied, as the number a refusal carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InputCode {
    Submit = 1,
    Cancel = 2,
    Tick = 3,
    RequestStep = 4,
    StepResult = 5,
    StepFailed = 6,
    RequestStepAhead = 8,
    Spilled = 9,
    PageSpilled = 10,
    DiskBudget = 11,
}

impl Output {
    /// The output's variant as a number: the second number of an
    /// [`InvariantSite::UnexpectedOutput`] refusal.
    pub(crate) const fn code(&self) -> u64 {
        match self {
            Output::Opened => 1,
            Output::Queued => 2,
            Output::Refused(_) => 3,
            Output::Cancelled { .. } => 4,
            Output::Ticked { .. } => 5,
            Output::Plan { .. } => 6,
            Output::NoPlan { .. } => 7,
            Output::Stepped { .. } => 8,
            Output::StepFailed { .. } => 9,
            Output::Spilled => 11,
            Output::PageSpilled => 12,
            Output::DiskBudget => 13,
        }
    }
}

/// The refusal for an output that `input` never gets. A session method that
/// met one would otherwise have to call it success or invent an answer.
pub(crate) fn unexpected(input: InputCode, got: &Output) -> Refusal {
    inv(InvariantSite::UnexpectedOutput, input as u64, got.code())
}
