//! The loop: one state machine, used live and in replay.
//!
//! [`run_loop`] asks the model, validates the native calls it answers with
//! against the declared schema and the capability gate, dispatches them one at
//! a time in the model's order, feeds the results back, enforces the one
//! budget, and ends with exactly one typed outcome. It does no I/O of its own
//! and reads no clock: the model, the tools and the clock are the three ports
//! of [`super::ports`], and every reading it acts on is written into the chain
//! as an `Input` entry first.
//!
//! # The order of a turn
//!
//! 1. The turn budget (C48): `max_turns` turns done is the outcome
//!    `TurnLimit`, before anything is read.
//! 2. A reading of the run control, recorded. A cancel is the outcome
//!    `Cancelled` (C74). A spent wall budget makes the one bounded summary
//!    turn (no tools offered, at most `summary_max_tokens`, one attempt) and
//!    ends with `TimeBudget` (C44 b).
//! 3. `max_tool_calls` calls dispatched is the outcome `ToolCallLimit`.
//! 4. The last reported prompt and completion tokens plus this turn's
//!    `max_output_tokens`, past `window_stop_permille` of the reported window,
//!    is the outcome `ContextWindow` (C103 a, C60 b: nothing is dropped from
//!    the history to make room).
//! 5. At most one lead notice: the one warning that time is nearly spent (C44
//!    b), else the first due scheduled notice (C12 b).
//! 6. The request is built, its encoding stored, and the model asked, with
//!    retries by policy for the four retryable kinds only (C54, C71). Each
//!    wait is asked of the run control and a reading follows it.
//! 7. The reply is stored by its encoding. Tokens are added as reported (C59).
//!    The assistant message goes into the history before any call runs (C8).
//! 8. The calls, in the model's order (C2 a). A reply cut by the output limit
//!    runs none. A `finish` beside another call refuses the whole turn before
//!    any side effect (C39 b). Otherwise each call is checked in this order:
//!    known tool, arguments strict JSON object, schema (naming the field, C24
//!    b), run call budget, then by target: a process tool's own budget and
//!    deny list and an attached process executor; a tool's grant, its
//!    remaining calls and an attached executor that offers it. An `Intent`
//!    entry is written before an executor is asked. The result, clipped for
//!    the model by head and tail (C34), is fed back whatever it is.
//! 9. The turn receipt. Then: an accepted `finish` ends the run (a claim, C41
//!    b); a reached token ceiling ends it (C50 b); no call for
//!    `idle_turn_limit` turns in a row ends it (C42).
//!
//! # What the model is shown
//!
//! Only facts that are in the chain: a refusal's wording is built from its
//! typed reason, a result from how the call ended and the stored bytes. That
//! is what lets [`super::replay_loop`] rebuild every text and compare its
//! digest with the one in the receipt.
//!
//! # Stated limits
//!
//! - The capability gate re-states the order of checks of [`crate::Engine`]
//!   (grant found, grant calls left, executor attached and offering the tool).
//!   It is a second statement of the same rule, tested against the same
//!   cases; the engine's gate was not refactored to share code.
//! - The window check uses the token counts the endpoint reported for the
//!   last call, so it lags by the tool results added since; a call that does
//!   overrun is reported by the endpoint as a typed `ContextLength` failure.
//! - A tool call's typed arguments and the `forward` bytes sent to the tool
//!   server are produced together by the edge; the loop trusts that they
//!   agree (the edge crate tests it).
//! - A process tool's parameters become arguments as they are. A string the
//!   model supplies may begin with `-` and be read by the program as an
//!   option. The loop does not guess what a program takes for an option: the
//!   plan's author ends the fixed arguments with `--` where the program
//!   honours it, or names what to refuse in the deny list.
//! - The log is built in memory and handed back when the run ends. An
//!   `Intent` entry is minted before its call is made, which fixes the order
//!   in the chain; it is not on disk before the call, so a process that dies
//!   mid-run leaves no log. Writing each entry out as it is minted is the
//!   caller's to add and is not built.
//! - The words of a failure (a model port's detail, an executor's error) are
//!   in [`LoopRun::faults`], beside the chain and not in it.

use super::log::LoopLog;
use super::ports::{Dispatched, ModelPort, RunControl, ToolPort};
use super::shown;
use crate::digest::sha256;
use crate::executor::CallLimits;
use crate::store::DeliverableStore;
use crate::tool::args_digest;
use om_ir::harness::{Budget, Command, Digest32, Dispatch, Ended, GrantUse, RefusalKind, ToolCall};
use om_ir::harness_loop::{
    tool_dispatch, ArgValue, CallArgs, CallRecord, CallRef, CallRefusal, Confinement, Disposition,
    EntryKind, InputPoint, LoopOutcome, LoopPlan, Message, ModelFailureKind, ModelReply,
    ModelRequest, NativeCall, NoticeRole, NoticeWhen, ParamType, ReplyRecord, SkipCause,
    SummaryLabel, SummaryRecord, TokenCeiling, ToolDecl, ToolTarget, TurnBody, TurnShape,
};
use om_ir::OmError;

pub(crate) fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.loop: {what} ({detail})"))
}

/// What a finished run is.
#[derive(Clone, Debug)]
pub struct LoopRun {
    /// The chain of the run: `Open`, the turns and their inputs, `Close`.
    pub log: LoopLog,
    /// The one outcome (also in the `Close` entry).
    pub outcome: LoopOutcome,
    /// Turns that have a receipt.
    pub turns: u32,
    /// Calls handed to an executor.
    pub tool_calls: u32,
    /// Tokens as the endpoint reported them, prompt and completion of every
    /// call.
    pub tokens: u64,
    /// The summary the `Close` entry points at, with its label (C75 b): the
    /// `finish` claim, the bounded time summary, or the last assistant text
    /// beside a stop that is not a finish. Never a verdict.
    pub summary: Option<(SummaryLabel, Vec<u8>)>,
    /// Why each failure happened, as the port or the executor said it. The
    /// chain records a failure by its closed kind only, so that replay can
    /// rebuild it; the words are here, beside the chain, for whoever reads
    /// the run. See [`LoopFault`].
    pub faults: Vec<LoopFault>,
}

/// The words of one failure the chain records only by kind.
///
/// Not part of the chain and not replayed: a replayed run carries faults at
/// the same turns and sites, with the recorded ports' words in place of the
/// live ones.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopFault {
    /// The turn it happened in, from 1.
    pub turn: u32,
    pub site: FaultSite,
    pub text: String,
}

/// Where in a turn a fault happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultSite {
    /// The request of the turn has no encoding, so the model was not asked
    /// (the chain records `Unrenderable`).
    Request,
    /// A try of the model call, from 1: the port's failure, or a reply that
    /// has no encoding (the chain records the kind in `failures`).
    ModelCall { attempt: u32 },
    /// A call of the reply, from 0: the executor could not make it, or what
    /// it gave back does not fit the call (the chain records
    /// `ExecutorFailed`).
    ToolCall { call: u32 },
}

/// What a turn decided about the run.
enum After {
    Continue,
    Stop(LoopOutcome),
}

/// How a model call (with its retries) ended.
enum CallEnd {
    Reply(Box<ModelReply>, Vec<u8>),
    /// Gave up with this kind (not retryable, or attempts spent).
    Gave(ModelFailureKind),
    /// A cancel or the end of the wall budget was read while waiting to
    /// retry; the next turn start decides the outcome.
    Interrupted,
}

struct Machine<'a, S: DeliverableStore + ?Sized> {
    plan: &'a LoopPlan,
    model: &'a mut dyn ModelPort,
    tools: &'a mut dyn ToolPort,
    control: &'a mut dyn RunControl,
    store: &'a mut S,
    log: LoopLog,
    messages: Vec<Message>,
    window: u32,
    /// Turns that have a receipt. The turn in progress is `completed + 1`.
    completed: u32,
    tokens: u64,
    tool_calls: u32,
    idle: u32,
    /// Prompt plus completion tokens of the last reply.
    last_context: Option<u64>,
    elapsed: u64,
    cancelled: bool,
    out_of_time: bool,
    warned: bool,
    fired: Vec<bool>,
    process_calls: Vec<u32>,
    grant_calls: Vec<u32>,
    last_fingerprint: Option<Digest32>,
    same_fingerprints: u32,
    last_text: Vec<u8>,
    summary: Option<(SummaryLabel, Vec<u8>)>,
    faults: Vec<LoopFault>,
}

/// Runs the plan to its one outcome.
///
/// `Err` is for what the loop cannot continue from and cannot record: the
/// model reports no context window, the store or an encoding fails. Every
/// other stop is an outcome, in the chain.
pub fn run_loop<S: DeliverableStore + ?Sized>(
    plan: &LoopPlan,
    model: &mut dyn ModelPort,
    tools: &mut dyn ToolPort,
    control: &mut dyn RunControl,
    store: &mut S,
) -> Result<LoopRun, OmError> {
    let identity = model.identity();
    if identity == Digest32::ZERO {
        return Err(refuse(
            "the model port names an all-zero identity",
            "identity=0000000000000000",
        ));
    }
    let window = match model.context_window() {
        Some(w) if w >= 1 => w,
        other => {
            return Err(refuse(
                "the model reports no context window, so the run does not open (C103 a)",
                format!("window={other:?}"),
            ))
        }
    };
    let parts = plan.parts();
    let mut log = LoopLog::empty();
    log.mint(EntryKind::Open {
        plan: sha256(&plan.encode()),
        model: identity,
        window,
    });
    let machine = Machine {
        plan,
        model,
        tools,
        control,
        store,
        log,
        messages: vec![
            Message::System(parts.system.clone()),
            Message::User(parts.task.clone()),
        ],
        window,
        completed: 0,
        tokens: 0,
        tool_calls: 0,
        idle: 0,
        last_context: None,
        elapsed: 0,
        cancelled: false,
        out_of_time: false,
        warned: false,
        fired: vec![false; parts.notices.len()],
        process_calls: vec![0; parts.tools.len()],
        grant_calls: vec![0; parts.capabilities.grants().len()],
        last_fingerprint: None,
        same_fingerprints: 0,
        last_text: Vec::new(),
        summary: None,
        faults: Vec::new(),
    };
    machine.run()
}

impl<'a, S: DeliverableStore + ?Sized> Machine<'a, S> {
    fn run(mut self) -> Result<LoopRun, OmError> {
        let outcome = loop {
            match self.step()? {
                After::Continue => {}
                After::Stop(outcome) => break outcome,
            }
        };
        let summary = self.close_summary(outcome)?;
        self.log.mint(EntryKind::Close {
            outcome,
            turns: self.completed,
            tool_calls: self.tool_calls,
            tokens: self.tokens,
            summary,
        });
        Ok(LoopRun {
            log: self.log,
            outcome,
            turns: self.completed,
            tool_calls: self.tool_calls,
            tokens: self.tokens,
            summary: self.summary,
            faults: self.faults,
        })
    }

    /// Keeps the words of a failure the chain records by kind.
    fn fault(&mut self, site: FaultSite, text: String) {
        self.faults.push(LoopFault {
            turn: self.turn_number(),
            site,
            text,
        });
    }

    fn turn_number(&self) -> u32 {
        self.completed + 1
    }

    fn remaining(&self) -> u64 {
        self.plan
            .parts()
            .budget
            .wall_millis
            .saturating_sub(self.elapsed)
    }

    /// One reading of the run control, recorded before it is acted on.
    fn read(&mut self, point: InputPoint) {
        let reading = self.control.read();
        self.log.mint(EntryKind::Input {
            turn: self.turn_number(),
            point,
            elapsed_millis: reading.elapsed_millis,
            cancelled: reading.cancelled,
        });
        self.elapsed = self.elapsed.max(reading.elapsed_millis);
        self.cancelled |= reading.cancelled;
        self.out_of_time = self.elapsed >= self.plan.parts().budget.wall_millis;
    }

    fn close_summary(&mut self, outcome: LoopOutcome) -> Result<Option<SummaryRecord>, OmError> {
        let chosen = match (&self.summary, outcome) {
            (Some(held), _) => Some(held.clone()),
            (None, _) if !self.last_text.is_empty() => {
                Some((SummaryLabel::PartialLastText, self.last_text.clone()))
            }
            _ => None,
        };
        match chosen {
            None => Ok(None),
            Some((label, bytes)) => {
                let digest = self.store.put(&bytes)?;
                self.summary = Some((label, bytes));
                Ok(Some(SummaryRecord { label, digest }))
            }
        }
    }

    // ------------------------------------------------------------ one turn

    fn step(&mut self) -> Result<After, OmError> {
        let plan: &'a LoopPlan = self.plan;
        let budget = plan.parts().budget;
        if self.completed >= budget.max_turns {
            return Ok(After::Stop(LoopOutcome::TurnLimit));
        }
        self.read(InputPoint::TurnStart);
        if self.cancelled {
            return Ok(After::Stop(LoopOutcome::Cancelled));
        }
        if self.out_of_time {
            self.summary_turn()?;
            return Ok(After::Stop(LoopOutcome::TimeBudget));
        }
        if self.tool_calls >= budget.max_tool_calls {
            return Ok(After::Stop(LoopOutcome::ToolCallLimit));
        }
        if let Some(context) = self.last_context {
            let allowed = u64::from(self.window) * u64::from(budget.window_stop_permille) / 1000;
            let needed = context + u64::from(self.plan.parts().sampling.max_output_tokens);
            if needed > allowed {
                return Ok(After::Stop(LoopOutcome::ContextWindow));
            }
        }
        let lead = self.lead_notice();
        self.normal_turn(lead)
    }

    /// At most one notice at the head of a turn.
    fn lead_notice(&mut self) -> Option<NoticeRole> {
        let plan: &'a LoopPlan = self.plan;
        let parts = plan.parts();
        let budget = parts.budget;
        if !self.warned && self.remaining() <= budget.warn_remaining_millis {
            self.warned = true;
            let role = NoticeRole::TimeWarning;
            self.messages.push(Message::Notice {
                role,
                text: parts.texts.time_warning.clone(),
            });
            return Some(role);
        }
        let turns_left = u64::from(budget.max_turns) - u64::from(self.completed);
        for (i, rule) in parts.notices.iter().enumerate() {
            if self.fired[i] {
                continue;
            }
            let due = match rule.when {
                NoticeWhen::TurnsRemaining(n) => turns_left <= u64::from(n),
                NoticeWhen::TurnsUsedPermille(m) => {
                    u64::from(self.completed) * 1000 >= u64::from(m) * u64::from(budget.max_turns)
                }
            };
            if due {
                self.fired[i] = true;
                let role = NoticeRole::Schedule(i as u32);
                self.messages.push(Message::Notice {
                    role,
                    text: rule.text.clone(),
                });
                return Some(role);
            }
        }
        None
    }

    fn request(&self, offers: bool, max_output_tokens: u32) -> ModelRequest {
        let parts = self.plan.parts();
        let mut sampling = parts.sampling;
        sampling.max_output_tokens = max_output_tokens;
        ModelRequest {
            messages: self.messages.clone(),
            tools: if offers {
                parts.tools.iter().map(|t| t.offer.clone()).collect()
            } else {
                Vec::new()
            },
            sampling,
        }
    }

    /// Stores the request's encoding, or says it cannot be written.
    fn store_request(
        &mut self,
        request: &ModelRequest,
    ) -> Result<Option<(Digest32, u64)>, OmError> {
        match request.encode() {
            Ok(bytes) => {
                let digest = self.store.put(&bytes)?;
                Ok(Some((digest, bytes.len() as u64)))
            }
            Err(e) => {
                self.fault(
                    FaultSite::Request,
                    format!("the request has no encoding: {e}"),
                );
                Ok(None)
            }
        }
    }

    /// Asks the model, retrying by policy. `attempts` is how many tries this
    /// call may have; `wall_cap` caps one try by the wall budget left.
    fn call_model(
        &mut self,
        request: &ModelRequest,
        attempts: u32,
        bound_by_run: bool,
        failures: &mut Vec<ModelFailureKind>,
    ) -> Result<CallEnd, OmError> {
        let plan: &'a LoopPlan = self.plan;
        let parts = plan.parts();
        let policy = parts.retry;
        let call_wall = parts.budget.model_call_wall_millis;
        loop {
            let wall = if bound_by_run {
                call_wall.min(self.remaining()).max(1)
            } else {
                call_wall
            };
            let (kind, why) = match self.model.complete(request, wall) {
                Ok(reply) => match reply.encode() {
                    Ok(bytes) => return Ok(CallEnd::Reply(Box::new(reply), bytes)),
                    Err(e) => (
                        ModelFailureKind::Malformed,
                        format!("the reply has no encoding: {e}"),
                    ),
                },
                Err(e) => (e.kind, e.detail),
            };
            failures.push(kind);
            let tried = failures.len() as u32;
            self.fault(FaultSite::ModelCall { attempt: tried }, why);
            if !kind.retryable() || tried >= attempts.min(policy.max_attempts) {
                return Ok(CallEnd::Gave(kind));
            }
            let shift = (tried - 1).min(62);
            let wait = policy
                .first_wait_millis
                .saturating_mul(1u64 << shift)
                .min(policy.max_wait_millis);
            self.control.pause(wait);
            self.read(InputPoint::AfterWait(tried));
            if self.cancelled || self.out_of_time {
                return Ok(CallEnd::Interrupted);
            }
        }
    }

    fn mint_turn(&mut self, body: TurnBody) {
        self.log.mint(EntryKind::Turn(body));
        self.completed += 1;
    }

    /// The one bounded turn after the wall budget: no tools offered, a
    /// smaller token limit, one attempt (C44 b).
    fn summary_turn(&mut self) -> Result<(), OmError> {
        let plan: &'a LoopPlan = self.plan;
        let parts = plan.parts();
        let role = NoticeRole::TimeUp;
        self.messages.push(Message::Notice {
            role,
            text: parts.texts.time_up.clone(),
        });
        let tokens = parts
            .sampling
            .max_output_tokens
            .min(parts.budget.summary_max_tokens);
        let request = self.request(false, tokens);
        let stored = self.store_request(&request)?;
        let mut failures = Vec::new();
        let (request_digest, request_len) = stored.unwrap_or((Digest32::ZERO, 0));
        let end = if stored.is_some() {
            self.call_model(&request, 1, false, &mut failures)?
        } else {
            failures.push(ModelFailureKind::Unrenderable);
            CallEnd::Gave(ModelFailureKind::Unrenderable)
        };
        let mut body = TurnBody {
            turn: self.turn_number(),
            shape: TurnShape::Summary,
            lead_notice: Some(role),
            request: request_digest,
            request_len,
            failures,
            reply: None,
            tail_notice: None,
            calls: Vec::new(),
            tokens_total: self.tokens,
            tool_calls_total: self.tool_calls,
            idle_turns: self.idle,
        };
        if let CallEnd::Reply(reply, bytes) = end {
            body.reply = Some(self.take_reply(&reply, &bytes)?);
            body.tokens_total = self.tokens;
            if !reply.text.is_empty() {
                self.summary = Some((SummaryLabel::TimeSummary, reply.text.clone()));
            }
            for native in &reply.calls {
                body.calls.push(CallRecord {
                    id: sha256(&native.call.id),
                    name: sha256(&native.call.name),
                    args: sha256(&native.call.raw_arguments),
                    disposition: Disposition::Refused(CallRefusal::Skipped(SkipCause::TimeUp)),
                    shown: sha256(
                        shown::skipped_text("the wall budget is spent; this was the summary turn")
                            .as_bytes(),
                    ),
                });
            }
        }
        self.mint_turn(body);
        Ok(())
    }

    /// Stores a reply's encoding and adds its tokens.
    fn take_reply(&mut self, reply: &ModelReply, bytes: &[u8]) -> Result<ReplyRecord, OmError> {
        let digest = self.store.put(bytes)?;
        let used = u64::from(reply.usage.prompt_tokens) + u64::from(reply.usage.completion_tokens);
        self.tokens += used;
        self.last_context = Some(used);
        Ok(ReplyRecord {
            digest,
            len: bytes.len() as u64,
            usage: reply.usage,
            stop: reply.stop,
        })
    }

    fn normal_turn(&mut self, lead: Option<NoticeRole>) -> Result<After, OmError> {
        let plan: &'a LoopPlan = self.plan;
        let parts = plan.parts();
        let request = self.request(true, parts.sampling.max_output_tokens);
        let stored = self.store_request(&request)?;
        let (request_digest, request_len) = stored.unwrap_or((Digest32::ZERO, 0));
        let mut failures = Vec::new();
        let end = if stored.is_some() {
            self.call_model(&request, parts.retry.max_attempts, true, &mut failures)?
        } else {
            failures.push(ModelFailureKind::Unrenderable);
            CallEnd::Gave(ModelFailureKind::Unrenderable)
        };
        let mut body = TurnBody {
            turn: self.turn_number(),
            shape: TurnShape::Normal,
            lead_notice: lead,
            request: request_digest,
            request_len,
            failures,
            reply: None,
            tail_notice: None,
            calls: Vec::new(),
            tokens_total: self.tokens,
            tool_calls_total: self.tool_calls,
            idle_turns: self.idle,
        };
        match end {
            CallEnd::Interrupted => {
                self.mint_turn(body);
                Ok(After::Continue)
            }
            CallEnd::Gave(kind) => {
                self.mint_turn(body);
                Ok(After::Stop(LoopOutcome::ModelFailed(kind)))
            }
            CallEnd::Reply(reply, bytes) => {
                body.reply = Some(self.take_reply(&reply, &bytes)?);
                let after = self.handle_reply(&reply, &mut body)?;
                body.tokens_total = self.tokens;
                body.tool_calls_total = self.tool_calls;
                body.idle_turns = self.idle;
                self.mint_turn(body);
                Ok(after)
            }
        }
    }

    // ------------------------------------------------------------- a reply

    fn handle_reply(&mut self, reply: &ModelReply, body: &mut TurnBody) -> Result<After, OmError> {
        let plan: &'a LoopPlan = self.plan;
        let parts = plan.parts();
        if !reply.text.is_empty() {
            self.last_text = reply.text.clone();
        }
        self.messages.push(Message::Assistant {
            text: reply.text.clone(),
            calls: reply.calls.iter().map(|c| c.call.clone()).collect(),
        });
        let ceiling_hit = match parts.budget.tokens {
            TokenCeiling::Unlimited => false,
            TokenCeiling::Limit(limit) => self.tokens >= limit,
        };

        let mut finished = false;
        if reply.truncated {
            // The reply was cut by the output limit: nothing in it is trusted.
            for native in &reply.calls {
                self.refuse_call(
                    native,
                    CallRefusal::ReplyTruncated,
                    shown::truncated_call_text().to_string(),
                    body,
                );
            }
        } else if reply.calls.len() > 1 && self.holds_finish(&reply.calls) {
            for native in &reply.calls {
                let text = if self.is_finish(native) {
                    shown::finish_beside_text()
                } else {
                    shown::turn_refused_text()
                };
                self.refuse_call(
                    native,
                    CallRefusal::FinishBesideOthers,
                    text.to_string(),
                    body,
                );
            }
        } else {
            for (index, native) in reply.calls.iter().enumerate() {
                if ceiling_hit {
                    self.refuse_call(
                        native,
                        CallRefusal::Skipped(SkipCause::TokenCeiling),
                        shown::skipped_text("the token ceiling was reached by this reply"),
                        body,
                    );
                    continue;
                }
                if !self.cancelled && !self.out_of_time {
                    self.read(InputPoint::BeforeCall(index as u32));
                }
                if self.cancelled {
                    self.refuse_call(
                        native,
                        CallRefusal::Skipped(SkipCause::Cancelled),
                        shown::skipped_text("the run was cancelled"),
                        body,
                    );
                    continue;
                }
                if self.out_of_time {
                    self.refuse_call(
                        native,
                        CallRefusal::Skipped(SkipCause::TimeUp),
                        shown::skipped_text("the wall budget is spent"),
                        body,
                    );
                    continue;
                }
                let (record, text) = self.one_call(index as u32, native)?;
                if matches!(record.disposition, Disposition::Finished { .. }) {
                    finished = true;
                }
                self.feed(native, record, text, body);
            }
        }

        // The idle count and the notices that follow the results.
        let mut tail = None;
        if reply.truncated {
            self.idle += 1;
            tail = Some((NoticeRole::Truncated, parts.texts.truncated.clone()));
        } else if reply.calls.is_empty() {
            self.idle += 1;
            if self.idle < parts.budget.idle_turn_limit {
                tail = Some((NoticeRole::IdleContinue, parts.texts.idle_continue.clone()));
            }
        } else {
            self.idle = 0;
            if self.repeat_reached(body) {
                tail = Some((
                    NoticeRole::RepeatWarning,
                    parts.texts.repeat_warning.clone(),
                ));
            }
        }
        if let Some((role, text)) = tail {
            body.tail_notice = Some(role);
            self.messages.push(Message::Notice { role, text });
        }

        if finished {
            return Ok(After::Stop(LoopOutcome::Finished));
        }
        if ceiling_hit {
            return Ok(After::Stop(LoopOutcome::TokenCeiling));
        }
        if self.idle >= parts.budget.idle_turn_limit {
            return Ok(After::Stop(LoopOutcome::IdleLimit));
        }
        Ok(After::Continue)
    }

    fn is_finish(&self, native: &NativeCall) -> bool {
        matches!(
            self.plan.tool(&native.call.name),
            Some((
                _,
                ToolDecl {
                    target: ToolTarget::Finish,
                    ..
                }
            ))
        )
    }

    fn holds_finish(&self, calls: &[NativeCall]) -> bool {
        calls.iter().any(|c| self.is_finish(c))
    }

    /// Counts the repeated fingerprints of the calls of this turn; true when
    /// the limit is reached (and the count starts over).
    fn repeat_reached(&mut self, body: &TurnBody) -> bool {
        let limit = self.plan.parts().budget.repeat_limit;
        let mut reached = false;
        for record in &body.calls {
            if matches!(record.disposition, Disposition::Finished { .. }) {
                continue;
            }
            let mut bytes = Vec::with_capacity(96);
            bytes.extend_from_slice(&record.name.0);
            bytes.extend_from_slice(&record.args.0);
            bytes.extend_from_slice(&record.shown.0);
            let fingerprint = sha256(&bytes);
            if self.last_fingerprint == Some(fingerprint) {
                self.same_fingerprints += 1;
            } else {
                self.last_fingerprint = Some(fingerprint);
                self.same_fingerprints = 1;
            }
            if self.same_fingerprints >= limit {
                reached = true;
                self.last_fingerprint = None;
                self.same_fingerprints = 0;
            }
        }
        reached
    }

    /// Records a refused call and feeds the refusal back.
    fn refuse_call(
        &mut self,
        native: &NativeCall,
        reason: CallRefusal,
        text: String,
        body: &mut TurnBody,
    ) {
        let record = CallRecord {
            id: sha256(&native.call.id),
            name: sha256(&native.call.name),
            args: sha256(&native.call.raw_arguments),
            disposition: Disposition::Refused(reason),
            shown: sha256(text.as_bytes()),
        };
        self.feed(native, record, text, body);
    }

    fn feed(&mut self, native: &NativeCall, record: CallRecord, text: String, body: &mut TurnBody) {
        body.calls.push(record);
        self.messages.push(Message::ToolResult {
            call_id: native.call.id.clone(),
            text: text.into_bytes(),
        });
    }

    // ------------------------------------------------------------ one call

    /// Validates, gates and dispatches one call. Returns its record and the
    /// text the model is shown.
    fn one_call(
        &mut self,
        index: u32,
        native: &NativeCall,
    ) -> Result<(CallRecord, String), OmError> {
        let plan: &'a LoopPlan = self.plan;
        let call: &CallRef = &native.call;
        let id = sha256(&call.id);
        let name = sha256(&call.name);
        let raw = sha256(&call.raw_arguments);
        let refused = |reason: CallRefusal, args: Digest32, text: String| {
            let shown = sha256(text.as_bytes());
            (
                CallRecord {
                    id,
                    name,
                    args,
                    disposition: Disposition::Refused(reason),
                    shown,
                },
                text,
            )
        };

        let Some((tool_index, decl)) = plan.tool(&call.name) else {
            return Ok(refused(
                CallRefusal::UnknownTool,
                raw,
                shown::unknown_tool_text(&call.name),
            ));
        };
        let (values, forward) = match &native.args {
            CallArgs::Malformed(fault) => {
                return Ok(refused(
                    CallRefusal::ArgsMalformed(*fault),
                    raw,
                    shown::malformed_text(*fault),
                ))
            }
            CallArgs::Parsed { values, forward } => (values, forward),
        };
        if let Err((field, why)) = shown::check_schema(&decl.offer, values) {
            return Ok(refused(
                CallRefusal::Schema {
                    field: sha256(&field),
                    why,
                },
                raw,
                shown::schema_text(&call.name, &field, why),
            ));
        }
        let parts = plan.parts();
        let record = |args: Digest32, disposition: Disposition, text: &str| CallRecord {
            id,
            name,
            args,
            disposition,
            shown: sha256(text.as_bytes()),
        };

        match &decl.target {
            ToolTarget::Finish => {
                // `summary` is optional: absent is the empty claim. Present,
                // the schema check above has passed it as a string.
                let summary = match values.iter().find(|(n, _)| n.as_slice() == b"summary") {
                    None => Vec::new(),
                    Some((_, ArgValue::Str(s))) => s.clone(),
                    Some((_, other)) => {
                        return Err(refuse(
                            "a finish summary passed the schema check and is not a string",
                            format!("turn={}, call={index}, value={other:?}", self.turn_number()),
                        ))
                    }
                };
                let digest = self.store.put(&summary)?;
                self.summary = Some((SummaryLabel::FinishClaim, summary));
                let text = "ok";
                Ok((
                    record(raw, Disposition::Finished { summary: digest }, text),
                    text.to_string(),
                ))
            }
            ToolTarget::Process(process) => {
                // Arguments after the fixed ones: one per declared parameter,
                // in the order of the declaration. The plan check makes every
                // parameter of a process tool required and the schema check
                // above has passed these values, so a parameter with no
                // value, or a value of another type, is a broken rule of this
                // crate and stops the run; it is never an empty argument.
                let mut supplied: Vec<Vec<u8>> = Vec::with_capacity(decl.offer.params.len());
                for (at, param) in decl.offer.params.iter().enumerate() {
                    let value = values
                        .iter()
                        .find(|(n, _)| *n == param.name)
                        .map(|(_, value)| value);
                    supplied.push(match (&param.ty, value) {
                        (ParamType::Str { .. }, Some(ArgValue::Str(s))) => s.clone(),
                        (ParamType::Int { .. }, Some(ArgValue::Int(n))) => {
                            n.to_string().into_bytes()
                        }
                        (ParamType::Bool, Some(ArgValue::Bool(b))) => b.to_string().into_bytes(),
                        (ty, other) => {
                            return Err(refuse(
                                "a process tool's parameter passed the checks and has no argument of its type",
                                format!(
                                    "turn={}, call={index}, param={at}, type={ty:?}, value={other:?}",
                                    self.turn_number()
                                ),
                            ))
                        }
                    });
                }
                let mut argv = process.fixed_args.clone();
                argv.extend(supplied.iter().cloned());
                let argv_digest = argv_digest(&argv);

                if self.tool_calls >= parts.budget.max_tool_calls {
                    return Ok(refused(
                        CallRefusal::CallBudget,
                        argv_digest,
                        shown::budget_text("the run's tool-call budget is spent"),
                    ));
                }
                if self.process_calls[tool_index] >= process.max_calls {
                    return Ok(refused(
                        CallRefusal::ToolBudget,
                        argv_digest,
                        shown::budget_text("this tool's own call limit is spent"),
                    ));
                }
                if let Confinement::DenyArguments(needles) = &process.confinement {
                    for (at, argument) in supplied.iter().enumerate() {
                        if needles.iter().any(|n| contains(argument, n)) {
                            return Ok(refused(
                                CallRefusal::Denied {
                                    argument: at as u32,
                                },
                                argv_digest,
                                shown::budget_text(&format!(
                                    "an argument matches this tool's deny list (argument={at})"
                                )),
                            ));
                        }
                    }
                }
                let dispatch = Dispatch::Process;
                let executor = match self.tools.resolve_process() {
                    Ok(executor) => executor,
                    Err(kind) => {
                        let text = shown::gated_text(kind);
                        return Ok((
                            record(argv_digest, Disposition::Gated { kind, dispatch }, text),
                            text.to_string(),
                        ));
                    }
                };
                self.log.mint(EntryKind::Intent {
                    turn: self.turn_number(),
                    call: index,
                    executor,
                    dispatch,
                    args: argv_digest,
                });
                self.process_calls[tool_index] += 1;
                self.tool_calls += 1;
                let wall = process.wall_millis.min(self.remaining()).max(1);
                let command = Command {
                    program: process.program.clone(),
                    args: argv,
                };
                let budget = Budget {
                    tool_calls: 1,
                    wall_millis: wall,
                };
                let dispatched = self.tools.call_process(&command, &budget);
                self.after_dispatch(
                    index,
                    id,
                    name,
                    argv_digest,
                    dispatch,
                    executor,
                    dispatched,
                    false,
                    wall,
                    process.max_output_bytes,
                )
            }
            ToolTarget::Tool(tool_id) => {
                let args_len = forward.len() as u64;
                let digest = args_digest(forward);
                let gated = |kind: RefusalKind| {
                    let dispatch = tool_dispatch(*tool_id, digest, args_len, None);
                    let text = shown::gated_text(kind);
                    (
                        record(digest, Disposition::Gated { kind, dispatch }, text),
                        text.to_string(),
                    )
                };
                if self.tool_calls >= parts.budget.max_tool_calls {
                    return Ok(refused(
                        CallRefusal::CallBudget,
                        digest,
                        shown::budget_text("the run's tool-call budget is spent"),
                    ));
                }
                let Some((grant_index, grant)) = parts.capabilities.find(tool_id) else {
                    return Ok(gated(RefusalKind::NoGrant));
                };
                if self.grant_calls[grant_index] >= grant.max_calls {
                    return Ok(gated(RefusalKind::GrantExhausted));
                }
                let executor = match self.tools.resolve_tool(grant) {
                    Ok(executor) => executor,
                    Err(kind) => return Ok(gated(kind)),
                };
                let ordinal = self.grant_calls[grant_index] + 1;
                let dispatch = tool_dispatch(
                    *tool_id,
                    digest,
                    args_len,
                    Some(GrantUse {
                        capability: grant_index as u32,
                        ordinal,
                    }),
                );
                self.log.mint(EntryKind::Intent {
                    turn: self.turn_number(),
                    call: index,
                    executor,
                    dispatch,
                    args: digest,
                });
                self.grant_calls[grant_index] += 1;
                self.tool_calls += 1;
                let wall = grant.max_wall_millis.min(self.remaining()).max(1);
                let limits = CallLimits {
                    wall_millis: wall,
                    max_output_bytes: grant.max_output_bytes,
                };
                let tool_call = ToolCall {
                    tool: *tool_id,
                    args: forward.clone(),
                };
                let dispatched = self.tools.call_tool(executor, &tool_call, &limits);
                self.after_dispatch(
                    index,
                    id,
                    name,
                    digest,
                    dispatch,
                    executor,
                    dispatched,
                    true,
                    wall,
                    grant.max_output_bytes,
                )
            }
        }
    }

    /// Checks what an executor gave back and builds the record and the text.
    #[allow(clippy::too_many_arguments)]
    fn after_dispatch(
        &mut self,
        index: u32,
        id: Digest32,
        name: Digest32,
        args: Digest32,
        dispatch: Dispatch,
        executor: Digest32,
        dispatched: Dispatched,
        is_tool: bool,
        wall: u64,
        bound: u64,
    ) -> Result<(CallRecord, String), OmError> {
        let failed = |text: &str| {
            (
                CallRecord {
                    id,
                    name,
                    args,
                    disposition: Disposition::ExecutorFailed { dispatch, executor },
                    shown: sha256(text.as_bytes()),
                },
                text.to_string(),
            )
        };
        let site = FaultSite::ToolCall { call: index };
        let done = match dispatched {
            Dispatched::Failed(e) => {
                self.fault(site, e.to_string());
                return Ok(failed(shown::failed_text()));
            }
            Dispatched::Done(done) => done,
        };
        let fits = if is_tool {
            matches!(
                done.ended,
                Ended::ToolReturned | Ended::ToolFailed | Ended::TimedOut | Ended::OutputLimit
            )
        } else {
            matches!(
                done.ended,
                Ended::Exited(_) | Ended::Signaled | Ended::TimedOut | Ended::OutputLimit
            )
        };
        if !fits {
            self.fault(
                site,
                format!(
                    "the executor's answer does not fit the kind of call (ended={:?}, kind={})",
                    done.ended,
                    if is_tool { "tool" } else { "process" }
                ),
            );
            return Ok(failed(shown::failed_text()));
        }
        if done.output.len() as u64 > bound {
            self.fault(
                site,
                format!(
                    "the executor gave back more bytes than the bound it was given (len={}, max_output_bytes={bound})",
                    done.output.len()
                ),
            );
            return Ok(failed(shown::failed_text()));
        }
        let output = self.store.put(&done.output)?;
        let full = shown::ran_text(done.ended, &done.output, wall, bound);
        let text = shown::clip(
            &full,
            self.plan.parts().result_clip_bytes as usize,
            &output.to_string(),
        );
        Ok((
            CallRecord {
                id,
                name,
                args,
                disposition: Disposition::Ran {
                    dispatch,
                    executor,
                    ended: done.ended,
                    output,
                    output_len: done.output.len() as u64,
                },
                shown: sha256(text.as_bytes()),
            },
            text,
        ))
    }
}

/// The digest of an argument vector: each argument as `u32` length and bytes,
/// the count first.
fn argv_digest(argv: &[Vec<u8>]) -> Digest32 {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(argv.len() as u32).to_le_bytes());
    for a in argv {
        bytes.extend_from_slice(&(a.len() as u32).to_le_bytes());
        bytes.extend_from_slice(a);
    }
    sha256(&bytes)
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}
