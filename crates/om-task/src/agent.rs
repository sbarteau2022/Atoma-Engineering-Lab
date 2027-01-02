//! One agent of a task: its verified record as numbers.
//!
//! Provenance: written in this repository (packet REPORT, 2026-12-25).

use crate::json::{Had, Json};
use crate::prices::{cost_json, Counts, Prices};
use crate::served::Served;
use om_harness::{LoopLog, LoopReceipt, Origin};
use om_ir::digest::Digest32;
use om_telemetry::{DecisionKind, DecisionRow, ModelCallRow, Projection, ToolCallRow};
use om_times::{Call, How, Times};
use std::collections::BTreeMap;
use std::path::Path;

/// Packet DEC-1: decisions and findings belong to the task, not to one
/// agent: a governed dispatch's review rules on all of it.
const TASK_LEVEL: &str = "kept for the whole task: task.json `decisions` (the governed record)";

/// Milliseconds, 8,900 years: far past any reading, and small enough to add.
const LATEST: u64 = 1 << 48;

/// A refusal by name, with what it is about.
pub fn fault(what: &str, detail: impl std::fmt::Display) -> String {
    format!("report: {what} ({detail})")
}

/// Without `--hooks` the loop reads its clock only where it acts on it.
const NO_READING: &str =
    "the loop read its clock on one side of it only (run om-loop with --hooks or --tap)";
const NO_TAP: &str = "the run was not timed (run om-loop with --tap)";
const UNWRITTEN: &str =
    "the run did not close and wrote no transcript; om-loop recover keeps the chain and store only";
const NOT_KEPT: &str =
    "the run says it keeps no transcript; each request's digest is in times.log only";
const NOT_ASKED: &str = "the loop could not ask the model, so nothing was sent";
const BEFORE: &str = "it was made by the run this one was started from, whose times.log has it";
const NO_ENERGY: &str =
    "the run kept no energy log (om-loop writes energy.log since packet ENERGY-1)";
const NO_NAME: &str =
    "the run did not record its model's name (om-loop writes model.name since packet ENERGY-1)";
/// What the energy numbers do not hold.
pub(crate) const ENERGY_COVERS: &str = "this machine's own counters over the run's window: the whole CPU package or GPU, everything else the machine did included, no idle window taken away";
const PROVIDER_ENERGY: &str = "a model served over the network uses energy on the provider's machines, and no provider reports it";

/// The line of `run.txt` by which a run says it writes no transcript: a missing
/// one is then no sign of a folder that was changed.
pub const NO_TRANSCRIPT: &str = "transcript: not kept";

/// What an agent was doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Doing {
    Model,
    Tool,
    /// The wait before a retry, or for the coordinator's answer.
    Waiting,
}

/// A stretch of a run, in milliseconds of the loop's own clock.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub doing: Doing,
    pub from: u64,
    pub to: u64,
    pub turn: u32,
    /// The model attempt, or the index of the call in its turn.
    pub nth: u32,
}

/// How a tool call ended, as packet TEL-1 divides them. `RefusedRule` is this
/// build's: the loop's own rules (a budget, a readback that is due) refuse
/// calls that are neither malformed nor forbidden.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Ending {
    Passed,
    RefusedForm,
    RefusedRight,
    RefusedRule,
    Failed,
    TimedOut,
}

pub(crate) const ENDINGS: [(Ending, &str, &str); 6] = [
    (Ending::Passed, "passed", "Passed"),
    (Ending::RefusedForm, "refused_for_form", "Refused: form"),
    (
        Ending::RefusedRight,
        "refused_for_right",
        "Refused: no right",
    ),
    (
        Ending::RefusedRule,
        "refused_by_rule",
        "Refused: loop's rule",
    ),
    (Ending::Failed, "ran_and_failed", "Ran and failed"),
    (Ending::TimedOut, "timed_out", "Timed out"),
];

/// Where a call belongs. A word this does not know is an error and not a
/// "failed": a new disposition is placed here by the change that adds it.
pub(crate) fn ending(t: &ToolCallRow) -> Result<Ending, String> {
    let detail = t.detail.as_deref().unwrap_or("");
    let unknown = || {
        fault(
            "a tool call ended in a way this build does not place",
            format!("disposition={}, detail={detail}", t.disposition),
        )
    };
    Ok(match t.disposition.as_str() {
        "ran" => match detail {
            "exited" if t.detail_arg == Some(0) => Ending::Passed,
            "tool_returned" => Ending::Passed,
            "timed_out" => Ending::TimedOut,
            "exited" | "signaled" | "output_limit" | "tool_failed" => Ending::Failed,
            _ => return Err(unknown()),
        },
        "gated" => match detail {
            "executor_failed" => Ending::Failed,
            "no_grant" | "grant_exhausted" | "executor_not_attached" | "tool_not_offered" => {
                Ending::RefusedRight
            }
            _ => return Err(unknown()),
        },
        "refused" => refusal(detail).ok_or_else(unknown)?,
        "executor_failed" | "memory_failed" | "library_failed" | "finish_refused" => Ending::Failed,
        "finished" | "recalled" | "noted" | "memory" | "library_queried" | "proposed"
        | "restated" | "report_recalled" | "file_read" | "graph_walked" | "symbol_read"
        | "seam_walked" | "yielded" => Ending::Passed,
        _ => return Err(unknown()),
    })
}

fn refusal(word: &str) -> Option<Ending> {
    let word = word
        .strip_prefix("code_path_")
        .map_or_else(|| word.to_string(), |rest| format!("path_{rest}"));
    Some(match word.as_str() {
        "denied"
        | "path_escapes"
        | "path_excluded"
        | "path_symlink_component"
        | "path_out_of_slice"
        | "code_out_of_slice"
        | "not_yet_offered" => Ending::RefusedRight,
        "call_budget"
        | "tool_budget"
        | "skipped_time_up"
        | "skipped_cancelled"
        | "skipped_token_ceiling"
        | "phase_missing"
        | "same_approach"
        | "readback_due"
        | "readback_wrong"
        | "readback_not_due"
        | "redesign_due"
        | "same_proposal"
        | "proposal_not_due" => Ending::RefusedRule,
        "unknown_tool"
        | "finish_beside_others"
        | "yield_beside_others"
        | "reply_truncated"
        | "no_such_archive"
        | "no_such_cut" => Ending::RefusedForm,
        w if ["args_", "schema_", "attempt_", "path_", "graph_", "code_"]
            .iter()
            .any(|p| w.starts_with(p)) =>
        {
            Ending::RefusedForm
        }
        _ => return None,
    })
}

/// A number of a set, by nearest rank: the smallest value at least `percent`
/// of the set does not exceed. No interpolation, so it is a value that was
/// measured.
pub(crate) fn rank(sorted: &[u64], percent: usize) -> Option<u64> {
    let at = (sorted.len() * percent).div_ceil(100).max(1);
    sorted.get(at - 1).copied()
}

pub(crate) fn spread(mut all: Vec<u64>, why: impl Fn() -> String) -> Json {
    all.sort_unstable();
    match (rank(&all, 50), rank(&all, 95), all.last()) {
        (Some(mid), Some(high), Some(last)) => Json::Obj(vec![
            ("count", all.len().into()),
            ("median", mid.into()),
            ("p95", high.into()),
            ("longest", (*last).into()),
        ]),
        _ => Json::Absent(why()),
    }
}

/// An agent's record, verified.
pub struct Recorded {
    pub rows: Projection,
    /// The agent's model calls in the order it made them.
    pub calls: Vec<ModelCallRow>,
    pub times: Option<Times>,
    /// The run and the turn this one was started from, if from another.
    pub origin: Option<Origin>,
    /// What a server's record says of a call, by (turn, attempt). Empty when
    /// no `--record` was given.
    pub served: BTreeMap<(u32, u32), Served>,
    /// The digest of the seal's body for this run and the server records
    /// given (a signed seal of the same run has the same one), or why none
    /// was made.
    pub seal: Had<Digest32>,
    /// Every entry of the chain: its kind's word and its digest.
    pub chain: Vec<(&'static str, Digest32)>,
    pub(crate) spans: Vec<Span>,
    /// Whether the times log's requests were held to the transcript's, or
    /// why they were not.
    pub requests_checked: Had<bool>,
    /// Packet ENERGY-1: the machine's energy counters over the run, held to
    /// the run's plan, or why there are none.
    pub energy: Had<om_energy::Energy>,
    /// The name the model was asked under (`model.name`, held to the run's
    /// model identity), or why it is not known.
    pub model_name: Had<String>,
}

pub struct Agent {
    /// The slice's name in a dispatch, `loop` for a single run. The agent's
    /// log is `agents/NAME.json`.
    pub name: String,
    /// The record, or why there is none.
    pub record: Had<Recorded>,
}

impl Recorded {
    /// Reads the folder of one `om-loop` run. Its chain, its plan and its
    /// times log are verified first; anything that does not hold is an error
    /// and not a gap in the report.
    pub fn read(dir: &Path) -> Result<Recorded, String> {
        // `om-harness` opens these by name: a pipe there would hold the compile forever.
        for name in ["run.txt", "from.txt"] {
            if std::fs::metadata(dir.join(name)).is_ok_and(|m| !m.is_file()) {
                return Err(fault("not a regular file", name));
            }
        }
        let rows = om_telemetry::project_folder(dir).map_err(|e| e.to_string())?;
        let mut calls = rows.model_calls.clone();
        calls.sort_by_key(|c| (c.turn, c.attempt));
        let times = crate::run::harness_times(dir, rows.runs[0].plan).map_err(|e| e.to_string())?;
        let file = ["loop.log", "loop.partial.log"].map(|f| dir.join(f));
        let file = if file[0].exists() { &file[0] } else { &file[1] };
        let log = LoopLog::read_verified(file, rows.runs[0].run_id).map_err(|e| e.to_string())?;
        let origin = Origin::read(dir, &log).map_err(|e| e.to_string())?;
        let run = &rows.runs[0];
        let energy = om_energy::read(dir).map_err(|e| e.to_string())?;
        let head = energy.as_ref().map(|e| e.head);
        crate::run::as_named(dir, "energy_head", head, "energy.log").map_err(|e| e.to_string())?;
        let energy = match energy {
            None => Err(NO_ENERGY.to_string()),
            Some(e) if e.beside != run.plan => {
                return Err(fault(
                    "the energy log stands beside another run's plan",
                    format!("log={}, run={}", e.beside, run.plan),
                ))
            }
            Some(e) => Ok(e),
        };
        let model_name = match om_harness_model::meter::read_model_name(dir)? {
            None => Err(NO_NAME.to_string()),
            Some((id, _)) if id != run.model => {
                return Err(fault(
                    "model.name names another model identity than the run's",
                    format!("file={id}, run={}", run.model),
                ))
            }
            Some((_, name)) => Ok(name),
        };
        let word = |e: &LoopReceipt| (om_coord::loop_word(&e.body().kind), e.digest());
        let mut r = Recorded {
            chain: log.entries().iter().map(word).collect(),
            spans: spans(&rows)?,
            rows,
            calls,
            times,
            origin,
            served: BTreeMap::new(),
            seal: Err("no server record was given".into()),
            requests_checked: Err(NO_TAP.into()),
            energy,
            model_name,
        };
        // Later sums of these readings are made without a check.
        let read = r.rows.inputs.iter().map(|i| i.elapsed_millis);
        let began = r.times.as_ref().map(|t| t.unix_ms);
        if read
            .chain(began)
            .chain(r.origin.map(|o| o.start.elapsed))
            .any(|ms| ms > LATEST)
        {
            return Err(fault("a time in the record is beyond any clock", LATEST));
        }
        r.requests_checked = r.hold_times(dir)?;
        r.tools().iter().try_for_each(|t| ending(t).map(drop))?;
        Ok(r)
    }

    pub fn run(&self) -> &om_telemetry::RunRow {
        &self.rows.runs[0]
    }

    /// The loop closed, by its own word and not cut off.
    pub fn finished(&self) -> bool {
        self.run().close_receipt.is_some()
    }

    /// The times log is this run's: its calls are the transcript's requests in
    /// order, and there is one for each model attempt of the chain, but for
    /// the last ones when the loop could not ask. A run that ended in an
    /// error may have made a call more than its chain could record, so extra
    /// calls are refused only in a run that closed.
    ///
    /// A run killed before its end has no transcript (it is written at the
    /// end; `om-loop recover` keeps the chain and `store/`), so for a run that
    /// did not close and whose transcript is absent or lists no request the
    /// requests are not compared, and the report says so; the count against
    /// the chain's attempts below still holds. A transcript that cannot be
    /// read stays an error. A run that said in `run.txt` that it keeps none
    /// ([`NO_TRANSCRIPT`]) is not compared either.
    ///
    /// Returns whether the requests were compared, or why not.
    fn hold_times(&self, dir: &Path) -> Result<Had<bool>, String> {
        let Some(t) = &self.times else {
            return Ok(Err(NO_TAP.into()));
        };
        if self.finished() && !t.closed {
            return Err(fault(
                "the run closed and its times.log did not",
                format!("frames={}", t.frames.len()),
            ));
        }
        let timed: Vec<Digest32> = t
            .calls()
            .map(|(_, c)| c.request)
            .filter(|d| *d != Digest32::ZERO)
            .collect();
        let sent = transcript(dir)?;
        let facts = crate::run::own_lines(dir).map_err(|e| e.to_string())?;
        let checked = if sent.is_empty() && facts.iter().any(|l| l == NO_TRANSCRIPT) {
            Err(NOT_KEPT.to_string())
        } else if sent.is_empty() && !self.finished() {
            Err(UNWRITTEN.to_string())
        } else {
            Ok(true)
        };
        if checked.is_ok() && timed != sent {
            return Err(fault(
                "the calls of times.log are not the transcript's requests, in order",
                format!("calls={}, requests={}", timed.len(), sent.len()),
            ));
        }
        let made = self.calls.len().checked_sub(self.before());
        let made = made.ok_or_else(|| fault("from.txt names calls the chain lacks", self.before()));
        let (had, want) = (t.calls().count(), made?);
        if had < want.saturating_sub(self.not_asked()) || (self.finished() && had > want) {
            return Err(fault(
                "times.log does not hold one call for each model attempt of the chain",
                format!("calls={had}, attempts={want}"),
            ));
        }
        Ok(checked)
    }

    /// The model attempts of the chain that another run made.
    fn before(&self) -> usize {
        self.origin.map_or(0, |o| o.start.calls as usize)
    }

    /// The last attempts that failed before there was a request to send (a
    /// history too long to write down, files that can no longer be kept).
    /// Only these may have no call in `times.log`.
    fn not_asked(&self) -> usize {
        let last = self.calls.iter().rev();
        last.take_while(|c| c.failure.as_deref() == Some("unrenderable"))
            .count()
    }

    /// Why a call has no timing.
    fn untimed(&self, c: &ModelCallRow) -> &'static str {
        match self.origin {
            Some(o) if c.turn < o.turn && self.times.is_some() => BEFORE,
            _ if self.times.is_some() => NOT_ASKED,
            _ => NO_TAP,
        }
    }

    /// Each model attempt with its timing.
    pub(crate) fn timed(&self) -> impl Iterator<Item = (&ModelCallRow, Option<&Call>)> {
        let mut timed = self.times.iter().flat_map(Times::calls).map(|(_, c)| c);
        let before = self.before();
        let of = move |(i, c)| (c, if i < before { None } else { timed.next() });
        self.calls.iter().enumerate().map(of)
    }

    /// The tool calls in the order they were made.
    pub(crate) fn tools(&self) -> Vec<&ToolCallRow> {
        let mut all: Vec<&ToolCallRow> = self.rows.tool_calls.iter().collect();
        all.sort_by_key(|t| (t.turn, t.call_index));
        all
    }

    /// The decisions in the order they were taken.
    pub(crate) fn decisions(&self) -> Vec<&DecisionRow> {
        let mut all: Vec<&DecisionRow> = self.rows.decisions.iter().collect();
        all.sort_by_key(|d| (d.entry_seq, d.ordinal));
        all
    }

    /// The reading of the loop's clock a decision was taken on.
    pub(crate) fn when(&self, d: &DecisionRow) -> Option<u64> {
        let seq = d.input_seq?;
        // The rows are in the chain's order.
        let of = |i: &om_telemetry::InputRow| i.entry_seq;
        let at = self.rows.inputs.binary_search_by_key(&seq, of).ok()?;
        Some(self.rows.inputs[at].elapsed_millis)
    }

    /// First and last reading of the loop's clock.
    pub(crate) fn bounds(&self) -> Option<(u64, u64)> {
        let all = || self.rows.inputs.iter().map(|i| i.elapsed_millis);
        Some((all().min()?, all().max()?))
    }

    /// Milliseconds since 1970 at which the loop's clock read zero, by the
    /// machine's clock at the opening of the times log. It is held by the
    /// first model call, which both clocks saw: the loop read its own just
    /// before it, so the answer is late by the time it took to write that
    /// request.
    pub(crate) fn zero(&self) -> Option<u64> {
        let t = self.times.as_ref()?;
        let first = t.calls().next()?.1;
        let own = |s: &&Span| s.turn >= self.origin.map_or(0, |o| o.turn);
        let mut own = self.spans.iter().filter(own);
        let began = own.find(|s| s.doing == Doing::Model)?;
        (t.unix_ms + first.sent / 1_000_000).checked_sub(began.from)
    }

    /// Milliseconds since 1970 at which this run itself began, on the loop's
    /// clock: a run started from a turn of another goes on from that turn.
    pub(crate) fn started(&self) -> Option<u64> {
        let from = match &self.origin {
            Some(o) => o.start.elapsed,
            None => self.bounds()?.0,
        };
        Some(self.zero()? + from)
    }

    fn time_in(&self, doing: Doing) -> u64 {
        let of = self.spans.iter().filter(|s| s.doing == doing);
        of.map(|s| s.to - s.from).sum()
    }

    /// Model, tools, waiting and the rest of the time between the loop's
    /// first and last reading, in milliseconds.
    pub(crate) fn split(&self) -> Had<[u64; 4]> {
        let hooked = self.spans.iter().filter(|s| s.doing == Doing::Model);
        if self.calls.is_empty() || hooked.count() != self.calls.len() {
            return Err(NO_READING.into());
        }
        let (from, to) = self.bounds().ok_or(NO_READING)?;
        let [m, t, w] = [Doing::Model, Doing::Tool, Doing::Waiting].map(|d| self.time_in(d));
        let rest = (to - from).checked_sub(m + t + w).ok_or_else(|| {
            fault(
                "the parts of a run are longer than the run",
                format!("model={m}, tools={t}, waiting={w}, run={}", to - from),
            )
        })?;
        Ok([m, t, w, rest])
    }

    /// A count the endpoint gives with each reply, summed; absent as soon as
    /// one reply came without it, because the sum would then be too small.
    fn total(&self, of: impl Fn(&ModelCallRow, Option<&Call>) -> Option<u64>) -> Had<u64> {
        let (mut sum, mut lacking, mut replies) = (Some(0u64), 0usize, 0usize);
        for (c, t) in self.timed().filter(|(c, _)| c.reply.is_some()) {
            replies += 1;
            match of(c, t) {
                Some(n) => sum = sum.and_then(|s| s.checked_add(n)),
                None => lacking += 1,
            }
        }
        match (lacking, &self.times) {
            _ if replies == 0 => Err("no model call was answered".into()),
            (0, _) => sum.ok_or_else(|| "the counts the endpoint reported are too large to add".into()),
            (_, None) => Err(NO_TAP.into()),
            (n, _) if self.before() > 0 => Err(format!(
                "{n} of {replies} replies have none: the endpoint did not report it, or the run this one was started from has it"
            )),
            (n, _) => Err(format!(
                "the endpoint did not report it for {n} of {replies} replies"
            )),
        }
    }

    pub fn tokens(&self) -> [(&'static str, Had<u64>); 4] {
        [
            ("input", self.total(|c, _| c.prompt_tokens.map(u64::from))),
            (
                "output",
                self.total(|c, _| c.completion_tokens.map(u64::from)),
            ),
            ("thinking", self.total(|_, t| t?.thinking)),
            ("cached", self.total(|_, t| t?.cached)),
        ]
    }

    /// How many calls of each tool ended in each way, by the tool's name.
    pub(crate) fn by_tool(&self) -> Result<BTreeMap<String, BTreeMap<Ending, u32>>, String> {
        let mut out: BTreeMap<String, BTreeMap<Ending, u32>> = BTreeMap::new();
        for t in self.tools() {
            let ends = out.entry(tool_name(t)).or_default();
            *ends.entry(ending(t)?).or_default() += 1;
        }
        Ok(out)
    }

    pub(crate) fn count(&self, kind: DecisionKind, choice: Option<&str>) -> usize {
        let of = |d: &&DecisionRow| d.kind == kind && choice.is_none_or(|c| d.choice == c);
        self.rows.decisions.iter().filter(of).count()
    }
}

/// The tool's name, or for a name the plan does not offer the first digits
/// of its digest: the name is the model's own text.
pub(crate) fn tool_name(t: &ToolCallRow) -> String {
    let hex = t.name_digest.to_string();
    t.tool_name
        .clone()
        .unwrap_or_else(|| format!("not offered ({})", &hex[..12]))
}

/// The digests of the requests of a run's transcript, in order.
fn transcript(dir: &Path) -> Result<Vec<Digest32>, String> {
    // Only a regular file is read, and no link to one: a pipe left where an
    // exchange belongs would hold the compile forever.
    let digest = |p: &std::path::PathBuf| {
        om_private::read_regular(p, 1 << 32)
            .map(|bytes| om_harness::sha256(&bytes))
            .map_err(|e| std::io::Error::other(format!("{}: {e}", p.display())))
    };
    // A run killed before its end has no transcript folder: no request.
    if !dir.join("transcript").exists() {
        return Ok(Vec::new());
    }
    let files = crate::run::requests(dir).map_err(|e| e.to_string())?;
    let all: Result<_, std::io::Error> = files.iter().map(digest).collect();
    all.map_err(|e| fault("cannot read the transcript", e))
}

/// The stretches the loop read its clock on both sides of.
fn spans(rows: &Projection) -> Result<Vec<Span>, String> {
    let mut inputs: Vec<_> = rows.inputs.iter().collect();
    inputs.sort_by_key(|i| i.entry_seq);
    let mut out: Vec<Span> = Vec::new();
    for pair in inputs.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let doing = match b.point.as_str() {
            "after_model" => Doing::Model,
            "after_tool" => Doing::Tool,
            "after_wait" | "await_answer" => Doing::Waiting,
            _ => continue,
        };
        // What came before is the start: the turn's first reading or the end
        // of a wait for a model call, the reading before the call for a tool.
        let begins = match doing {
            Doing::Model => matches!(a.point.as_str(), "turn_start" | "after_wait"),
            Doing::Tool => a.point == "before_call" && a.point_arg == b.point_arg,
            Doing::Waiting => true,
        };
        if !begins {
            continue;
        }
        if b.elapsed_millis < a.elapsed_millis {
            return Err(fault(
                "the loop's clock went back",
                format!("entry={}", b.entry_seq),
            ));
        }
        out.push(Span {
            doing,
            from: a.elapsed_millis,
            to: b.elapsed_millis,
            turn: b.turn,
            nth: b.point_arg.unwrap_or(0),
        });
    }
    Ok(out)
}

/// Request sent to the first piece with content, in nanoseconds.
pub(crate) fn first_piece(call: Option<&Call>) -> Had<u64> {
    let call = call.ok_or(NO_TAP)?;
    match (call.how, call.pieces.first()) {
        (How::Streamed, Some(p)) => Ok(p - call.sent),
        (How::Streamed, None) => Err("the stream had no piece with content".into()),
        (How::AnsweredWhole, _) => {
            Err("the endpoint was asked for a stream and answered whole".into())
        }
        (How::NotAsked, _) => Err("a whole reply was asked for".into()),
        (How::NoReply, _) => Err("no reply came".into()),
    }
}

pub(crate) fn gaps(call: &Call) -> Vec<u64> {
    call.pieces.windows(2).map(|p| p[1] - p[0]).collect()
}

impl Agent {
    /// The agent's log: the fields of packet TEL-1's table, each measured or
    /// absent with its reason.
    pub(crate) fn log(&self, prices: Option<&Prices>) -> Result<Json, String> {
        let r = match &self.record {
            Ok(r) => r,
            Err(why) => {
                return Ok(Json::Obj(vec![
                    ("format", FORMAT.into()),
                    ("agent", self.name.as_str().into()),
                    ("record", Json::Absent(why.clone())),
                ]))
            }
        };
        let run = r.run();
        let untimed = || match &r.times {
            None => NO_TAP.to_string(),
            Some(_) => "no reply came in pieces".to_string(),
        };
        let firsts = r.timed().filter_map(|(_, t)| first_piece(t).ok()).collect();
        let between = r.timed().filter_map(|(_, t)| t).flat_map(gaps).collect();
        let stamp = |ms: Option<u64>| Json::from(ms.ok_or_else(|| NO_TAP.to_string()));
        let zero = r.zero();
        let split = r.split();
        let part = |i: usize| Json::from(split.clone().map(|s| s[i]));
        let total = split.clone().map(|s| s.iter().sum::<u64>());
        let mut tools = Vec::new();
        for (name, ends) in r.by_tool()? {
            let mut row = vec![
                ("tool", Json::from(name)),
                ("count", ends.values().sum::<u32>().into()),
            ];
            let of = |e| ends.get(&e).copied().unwrap_or(0);
            row.extend(ENDINGS.iter().map(|(e, key, _)| (*key, of(*e).into())));
            tools.push(Json::Obj(row));
        }
        let not_built = |what: &str| Json::Absent(format!("{what} not built yet"));
        Ok(Json::Obj(vec![
            ("format", FORMAT.into()),
            ("agent", self.name.as_str().into()),
            (
                "record",
                Json::Obj(vec![
                    ("head", run.run_id.into()),
                    ("plan", run.plan.into()),
                    ("model", run.model.into()),
                    ("entries", run.entries.into()),
                    ("finished", r.finished().into()),
                    (
                        "outcome",
                        run.outcome
                            .clone()
                            .ok_or_else(|| "the run ended in an error before its close".to_string())
                            .into(),
                    ),
                    (
                        "times",
                        r.times
                            .as_ref()
                            .map(|t| t.head)
                            .ok_or_else(|| NO_TAP.to_string())
                            .into(),
                    ),
                    ("requests_checked", r.requests_checked.clone().into()),
                    ("seal_body", r.seal.clone().into()),
                    (
                        "started_from",
                        match &r.origin {
                            None => Json::Absent("the run began at its first turn".into()),
                            Some(o) => Json::Obj(vec![
                                ("run", o.run.into()),
                                ("turn", o.turn.into()),
                                ("entries", o.start.entry.into()),
                                ("model_calls", o.start.calls.into()),
                                ("elapsed_ms", o.start.elapsed.into()),
                            ]),
                        },
                    ),
                ]),
            ),
            (
                "tokens",
                Json::Obj(r.tokens().map(|(k, v)| (k, v.into())).to_vec()),
            ),
            ("time_to_first_token_ns", spread(firsts, untimed)),
            ("gap_between_pieces_ns", spread(between, untimed)),
            (
                "gap_between_token_steps_ns",
                spread(
                    r.served.values().flat_map(|s| s.gaps.clone()).collect(),
                    || "only our own server's record has it, and none was given".into(),
                ),
            ),
            (
                "time_in_task_ms",
                Json::Obj(vec![
                    ("started_unix", stamp(r.started())),
                    (
                        "finished_unix",
                        stamp(zero.zip(r.bounds()).map(|(z, (_, to))| z + to)),
                    ),
                    ("total", total.into()),
                    ("model", part(0)),
                    ("tools", part(1)),
                    ("waiting", part(2)),
                    ("loop_itself", part(3)),
                ]),
            ),
            ("tool_calls", Json::List(tools)),
            (
                "quality",
                Json::Obj(vec![
                    (
                        "gate_passed",
                        r.count(DecisionKind::Attempt, Some("passed")).into(),
                    ),
                    (
                        "gate_failed",
                        (r.count(DecisionKind::Attempt, None)
                            - r.count(DecisionKind::Attempt, Some("passed")))
                        .into(),
                    ),
                    (
                        "finish_refused",
                        r.count(DecisionKind::FinishRefused, None).into(),
                    ),
                    (
                        "finish_passed_a_verifier",
                        (r.count(DecisionKind::FinishAccepted, Some("passed")) > 0).into(),
                    ),
                    ("redesigns", r.count(DecisionKind::Redesign, None).into()),
                    ("findings", Json::Absent(TASK_LEVEL.into())),
                    ("rollbacks", Json::Absent(TASK_LEVEL.into())),
                ]),
            ),
            ("engineering_decisions", Json::Absent(TASK_LEVEL.into())),
            ("packages", not_built("work packages with versions are")),
            ("cost", r.cost(prices).1),
            ("energy", r.energy_json()),
            ("model_calls", Json::List(r.call_rows())),
            ("tool_call_rows", Json::List(r.tool_rows()?)),
            ("decisions", Json::List(r.decision_rows())),
        ]))
    }
}

const FORMAT: &str = "om-report agent v2";

impl Recorded {
    /// What the run's model calls cost by the list, in pico-dollars, and the
    /// log's `cost` member.
    pub fn cost(&self, prices: Option<&Prices>) -> (Had<u64>, Json) {
        let [i, o, t, c] = self.tokens().map(|(_, v)| v);
        // Also what some replies reported when others did not.
        let hits = self.timed().filter_map(|(_, call)| call?.cached);
        cost_json(
            &self.model_name,
            prices,
            &Counts {
                input: i,
                output: o,
                thinking: t,
                cached: c,
                cached_reported: hits.fold(0, u64::saturating_add),
            },
        )
    }

    /// The µJ every counter of the machine read over the run.
    pub(crate) fn energy_uj(&self) -> Had<u64> {
        self.energy.as_ref().map_err(Clone::clone)?.total()
    }

    fn energy_json(&self) -> Json {
        let e = match &self.energy {
            Err(why) => return Json::Absent(why.clone()),
            Ok(e) => e,
        };
        let sources = e
            .sources
            .iter()
            .enumerate()
            .map(|(i, s)| {
                Json::Obj(vec![
                    ("source", s.kind.word().into()),
                    ("name", s.name.as_str().into()),
                    ("microjoules", e.used(i).into()),
                ])
            })
            .collect();
        Json::Obj(vec![
            ("log", e.head.into()),
            ("covers", ENERGY_COVERS.into()),
            (
                "window_ns",
                e.window()
                    .ok_or_else(|| "no reading was taken".to_string())
                    .into(),
            ),
            ("readings", e.readings.len().into()),
            ("microjoules", self.energy_uj().into()),
            ("sources", Json::List(sources)),
            (
                "not_read",
                Json::List(e.missing.iter().map(|m| m.as_str().into()).collect()),
            ),
            ("model_provider", Json::Absent(PROVIDER_ENERGY.into())),
        ])
    }

    fn call_rows(&self) -> Vec<Json> {
        let no_usage = || "the call was not answered".to_string();
        let said = |n: Option<u64>| n.ok_or_else(|| "the endpoint did not report it".to_string());
        let mut out = Vec::new();
        for (c, t) in self.timed() {
            let ms = c.latency_millis.ok_or_else(|| NO_READING.to_string());
            let mut row = vec![
                ("turn", Json::from(c.turn)),
                ("attempt", c.attempt.into()),
                ("receipt", c.receipt.into()),
                (
                    "ended",
                    c.failure
                        .clone()
                        .or(c.stop.clone())
                        .ok_or_else(|| "the chain gives no word for it".to_string())
                        .into(),
                ),
                ("input", c.prompt_tokens.ok_or_else(no_usage).into()),
                ("output", c.completion_tokens.ok_or_else(no_usage).into()),
                ("took_ms", ms.into()),
                (
                    "first_token_ns",
                    match t {
                        None => Json::Absent(self.untimed(c).into()),
                        t => first_piece(t).into(),
                    },
                ),
            ];
            if let Some(t) = t {
                row.push(("thinking", said(t.thinking).into()));
                row.push(("cached", said(t.cached).into()));
                row.push(("pieces", t.pieces.len().into()));
                row.push(("gap_ns", spread(gaps(t), || "fewer than two pieces".into())));
            }
            if let Some(s) = self.served.get(&(c.turn, c.attempt)) {
                row.push(("server", s.json()));
            }
            out.push(Json::Obj(row));
        }
        out
    }

    fn tool_rows(&self) -> Result<Vec<Json>, String> {
        let mut out = Vec::new();
        for t in self.tools() {
            let e = ending(t)?;
            let word = ENDINGS.iter().find(|(x, _, _)| *x == e).map_or("", |x| x.1);
            let none = || "the chain gives none".to_string();
            out.push(Json::Obj(vec![
                ("turn", t.turn.into()),
                ("index", t.call_index.into()),
                ("tool", tool_name(t).into()),
                ("receipt", t.receipt.into()),
                ("ending", word.into()),
                ("disposition", t.disposition.as_str().into()),
                ("detail", t.detail.clone().ok_or_else(none).into()),
                ("detail_number", t.detail_arg.ok_or_else(none).into()),
                (
                    "took_ms",
                    t.latency_millis
                        .ok_or_else(|| NO_READING.to_string())
                        .into(),
                ),
            ]));
        }
        Ok(out)
    }

    fn decision_rows(&self) -> Vec<Json> {
        let all = self.decisions();
        let row = |d: &&DecisionRow| {
            let when = self.when(d);
            Json::Obj(vec![
                ("entry", Json::from(d.entry_seq)),
                (
                    "turn",
                    d.turn
                        .ok_or_else(|| "taken outside a turn".to_string())
                        .into(),
                ),
                ("kind", d.kind.name().into()),
                ("choice", d.choice.as_str().into()),
                (
                    "number",
                    d.arg.ok_or_else(|| "it has none".to_string()).into(),
                ),
                (
                    "at_ms",
                    when.ok_or_else(|| "taken on no reading of the clock".to_string())
                        .into(),
                ),
                ("receipt", d.receipt.into()),
            ])
        };
        all.iter().map(row).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rank_is_a_value_that_was_measured() {
        let all: Vec<u64> = (1..=20).collect();
        assert_eq!(
            [rank(&all, 50), rank(&all, 95), rank(&all, 100)],
            [Some(10), Some(19), Some(20)]
        );
        assert_eq!((rank(&[7], 50), rank(&[], 50)), (Some(7), None));
    }

    /// Each word lands where TEL-1's table puts it, a path fault met by the
    /// code tool as the same fault met by the file tool, and a word nobody
    /// placed is not called a failure.
    #[test]
    fn a_refusal_is_for_form_for_right_or_by_rule() {
        for (word, want) in [
            ("schema_missing", Some(Ending::RefusedForm)),
            ("path_missing", Some(Ending::RefusedForm)),
            ("path_escapes", Some(Ending::RefusedRight)),
            ("code_path_escapes", Some(Ending::RefusedRight)),
            ("denied", Some(Ending::RefusedRight)),
            ("tool_budget", Some(Ending::RefusedRule)),
            ("a_new_word", None),
        ] {
            assert_eq!(refusal(word), want, "{word}");
        }
    }
}
