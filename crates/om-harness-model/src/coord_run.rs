//! Coordination of `om-loop` runs (packet COORD-3): the `--coord-*` run
//! options, the propose tool they declare, and the dispatcher's coordinator
//! policy file.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-3, from
//! evidence/review/coord-r22.txt (sections 3.4, 5 and 7). No source file is
//! carried.
//!
//! # The run options
//!
//! ```text
//! --coord-agent NAME --coord-spool DIR --coord-wait-ms N
//! [--coord-on-silence own|close] [--coord-max-redesigns N]
//! [--coord-same-approach N] [--coord-nudges]
//! ```
//!
//! `--coord-agent` and `--coord-spool` come together; every other
//! `--coord-*` option needs them. The plan then carries a coordination
//! policy (`om_harness::ir::harness_loop::CoordPolicy`) and declares
//! the tool `propose` ([`propose_tool`]); the run's bus is the spool
//! endpoint of NAME under DIR (`om_coord::SpoolEndpoint`), which
//! must be empty. `--coord-wait-ms` (0 ..= 86400000) is how long the pause
//! after a trigger waits for the coordinator's answer; it has no default,
//! because a wait the caller did not choose would decide whether the run
//! hears its coordinator. `--coord-on-silence` (default `own`) says what a
//! pause that hears nothing does: proceed with the run's own proposal, or
//! close the run `Stalled`. `--coord-max-redesigns` (1 ..= 8, default 2)
//! and `--coord-same-approach` (1 ..= 64, default 2) bound the redesigns.
//! `--coord-nudges` takes the coordinator's messages in at each turn start
//! (and after each tool under `--hooks`); without it they are taken in only
//! during a pause.
//!
//! The spool of NAME is the queues `DIR/NAME/up` and `down`, each file named
//! by its place and the SHA-256 of its bytes, and the one file
//! `DIR/NAME/tap.log`. The loop writes every chain entry
//! to `tap.log` as it is minted, sends its proposals and its done message to
//! `up/`, and reads the coordinator's nudges, orders, answers and cancels
//! from `down/`. A hard trigger (the stall limit, same-approach refusals, or
//! an order) pauses the run in a redesign: build tools are refused until a
//! `propose` call is taken. The record holds what the run took in (`Inbox`
//! entries), so the replay check answers from it and reads no spool. A
//! trigger past the redesigns closes the run `Stalled`.
//!
//! Refused, naming the options, before anything is written: a `--coord-*`
//! setting without `--coord-agent`; a spool that already holds files for
//! NAME; a run with no trigger that could ever start
//! a redesign (neither `--stall-limit`, whose stall limit and same-approach
//! refusals are the hard triggers, nor `--coord-nudges`, which lets an order
//! in); and `--build-tool propose` (a redesign refuses build tools until the
//! proposal is taken, so the tool that takes it cannot be one).

use crate::coord_sources::{AnswererEndpoint, EnvelopeFrom};
use om_coord::SpoolEndpoint;
use om_harness::ir::harness_loop::bus::{AnswererPolicy, CoordinatorPolicy};
use om_harness::ir::harness_loop::{
    CoordPolicy, OnSilence, ParamDecl, ParamType, ToolDecl, ToolOffer, ToolTarget, MAX_REDESIGNS,
    MAX_STALL_LIMIT,
};
use om_harness::LoopReceipt;
use std::path::{Path, PathBuf};

/// The default `--coord-max-redesigns`.
pub const DEFAULT_MAX_REDESIGNS: u32 = 2;
/// The default `--coord-same-approach`.
pub const DEFAULT_SAME_APPROACH: u32 = 2;
/// The longest answer wait, in milliseconds (one day).
pub const MAX_WAIT_MILLIS: u64 = 86_400_000;
/// The longest text of a proposal's field.
const PROPOSE_TEXT_BYTES: u32 = om_harness::ir::harness_loop::bus::MAX_BUS_TEXT_BYTES as u32;

/// The run options this module reads, with or without a value.
pub const VALUE_OPTIONS: &[&str] = &[
    "--coord-agent",
    "--coord-spool",
    "--coord-wait-ms",
    "--coord-on-silence",
    "--coord-max-redesigns",
    "--coord-same-approach",
];
/// The flag this module reads.
pub const FLAG_OPTIONS: &[&str] = &["--coord-nudges"];

/// The `--coord-*` options as given.
#[derive(Clone, Debug, Default)]
pub struct CoordFlags {
    pub agent: Option<String>,
    pub spool: Option<PathBuf>,
    pub wait_ms: Option<String>,
    pub on_silence: Option<String>,
    pub max_redesigns: Option<String>,
    pub same_approach: Option<String>,
    pub nudges: bool,
}

impl CoordFlags {
    /// Takes `option` with `value` when it is one of this module's options:
    /// `Ok(true)` when taken, `Ok(false)` when not one of them. An option
    /// given twice is refused.
    pub fn take(&mut self, option: &str, value: Option<String>) -> Result<bool, String> {
        fn once<T>(slot: &mut Option<T>, option: &str, v: T) -> Result<(), String> {
            if slot.is_some() {
                return Err(format!("{option} is given twice"));
            }
            *slot = Some(v);
            Ok(())
        }
        let need = |v: Option<String>| v.ok_or_else(|| format!("{option} needs a value"));
        match option {
            "--coord-agent" => once(&mut self.agent, option, need(value)?)?,
            "--coord-spool" => once(&mut self.spool, option, PathBuf::from(need(value)?))?,
            "--coord-wait-ms" => once(&mut self.wait_ms, option, need(value)?)?,
            "--coord-on-silence" => once(&mut self.on_silence, option, need(value)?)?,
            "--coord-max-redesigns" => once(&mut self.max_redesigns, option, need(value)?)?,
            "--coord-same-approach" => once(&mut self.same_approach, option, need(value)?)?,
            "--coord-nudges" => {
                if self.nudges {
                    return Err(format!("{option} is given twice"));
                }
                self.nudges = true;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn any_but_pair(&self) -> Option<&'static str> {
        if self.wait_ms.is_some() {
            Some("--coord-wait-ms")
        } else if self.on_silence.is_some() {
            Some("--coord-on-silence")
        } else if self.max_redesigns.is_some() {
            Some("--coord-max-redesigns")
        } else if self.same_approach.is_some() {
            Some("--coord-same-approach")
        } else if self.nudges {
            Some("--coord-nudges")
        } else {
            None
        }
    }
}

/// What the other run options say that coordination depends on.
#[derive(Clone, Copy, Debug)]
pub struct RunFacts<'a> {
    pub stall_limit: bool,
    pub build_tools: &'a [String],
}

/// A coordinated run: its policy and its spool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoordRun {
    pub policy: CoordPolicy,
    pub spool: PathBuf,
}

fn number<T: std::str::FromStr>(option: &str, text: &str) -> Result<T, String> {
    text.parse()
        .map_err(|_| format!("{option} needs a whole number, got {text:?}"))
}

fn silence(option: &str, text: &str) -> Result<OnSilence, String> {
    match text {
        "own" => Ok(OnSilence::Own),
        "close" => Ok(OnSilence::Close),
        other => Err(format!("{option} is own or close, got {other:?}")),
    }
}

fn valid_agent(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// The coordination of a run from its `--coord-*` options, or `None` when
/// none is given. Every refusal names the option.
pub fn resolve(flags: CoordFlags, run: RunFacts<'_>) -> Result<Option<CoordRun>, String> {
    let (agent, spool) = match (flags.agent.clone(), flags.spool.clone()) {
        (None, None) => {
            return match flags.any_but_pair() {
                Some(o) => Err(format!(
                    "{o} needs --coord-agent NAME and --coord-spool DIR: it is a setting of a coordinated run"
                )),
                None => Ok(None),
            };
        }
        (Some(_), None) => {
            return Err("--coord-agent needs --coord-spool DIR, the spool the run's messages and tap go through".to_string())
        }
        (None, Some(_)) => {
            return Err("--coord-spool needs --coord-agent NAME, the run's name in its brigade".to_string())
        }
        (Some(a), Some(s)) => (a, s),
    };
    if !valid_agent(&agent) {
        return Err(format!(
            "--coord-agent is 1 to 64 bytes of [A-Za-z0-9_-], got {agent:?}"
        ));
    }
    let wait = flags.wait_ms.as_deref().ok_or(
        "--coord-agent needs --coord-wait-ms N: how long the pause waits for the coordinator's answer (0 waits not at all)",
    )?;
    let answer_wait_millis: u64 = number("--coord-wait-ms", wait)?;
    if answer_wait_millis > MAX_WAIT_MILLIS {
        return Err(format!(
            "--coord-wait-ms is at most {MAX_WAIT_MILLIS}, got {answer_wait_millis}"
        ));
    }
    let on_silence = match &flags.on_silence {
        None => OnSilence::Own,
        Some(t) => silence("--coord-on-silence", t)?,
    };
    let max_redesigns = match &flags.max_redesigns {
        None => DEFAULT_MAX_REDESIGNS,
        Some(t) => number("--coord-max-redesigns", t)?,
    };
    if !(1..=MAX_REDESIGNS).contains(&max_redesigns) {
        return Err(format!(
            "--coord-max-redesigns is 1 ..= {MAX_REDESIGNS}, got {max_redesigns}"
        ));
    }
    let same_approach_limit = match &flags.same_approach {
        None => DEFAULT_SAME_APPROACH,
        Some(t) => number("--coord-same-approach", t)?,
    };
    if !(1..=MAX_STALL_LIMIT).contains(&same_approach_limit) {
        return Err(format!(
            "--coord-same-approach is 1 ..= {MAX_STALL_LIMIT}, got {same_approach_limit}"
        ));
    }
    if !run.stall_limit && !flags.nudges {
        return Err(
            "--coord-agent with neither --stall-limit nor --coord-nudges: no trigger could ever start a redesign (the stall limit and same-approach refusals need --stall-limit; an order is taken in only under --coord-nudges)"
                .to_string(),
        );
    }
    if run.build_tools.iter().any(|t| t == "propose") {
        return Err(
            "--build-tool propose beside --coord-agent: a redesign refuses build tools until its proposal is taken, so the tool that proposes cannot be one"
                .to_string(),
        );
    }
    Ok(Some(CoordRun {
        policy: CoordPolicy {
            agent: agent.into_bytes(),
            answer_wait_millis,
            on_silence,
            max_redesigns,
            same_approach_limit,
            nudges: flags.nudges,
        },
        spool,
    }))
}

impl CoordRun {
    /// The run's spool endpoint; the agent's queues must be empty.
    ///
    /// Second review, finding HV2-12: the spool holds what the run proposes
    /// and what it is answered, and the bus made it with the process's
    /// umask. It is made or closed here as this account's own directory
    /// that no other account can enter ([`om_private::keep`]), before
    /// it is handed to the bus: a link at the name, another account's
    /// directory and a shared (sticky) one are refused. A dispatcher, its
    /// children and the arms runner are one account, so the spool they
    /// share stays theirs.
    pub fn endpoint(&self) -> Result<SpoolEndpoint, String> {
        om_private::keep(&self.spool).map_err(|why| format!("--coord-spool {why}"))?;
        SpoolEndpoint::open(&self.spool, &self.policy.agent)
            .map_err(|e| format!("--coord-spool {}: {e}", self.spool.display()))
    }

    /// The endpoint of a run that goes on from a turn, whose chain before it
    /// is `shared`.
    pub fn reopen(&self, shared: &[LoopReceipt]) -> Result<SpoolEndpoint, String> {
        SpoolEndpoint::reopen(&self.spool, &self.policy.agent, shared)
            .map_err(|e| format!("--coord-spool {}: {e}", self.spool.display()))
    }

    /// The `run.txt` line of a coordinated run.
    pub fn line(&self) -> String {
        let p = &self.policy;
        format!(
            "coord: agent={} spool={} wait_ms={} on_silence={} max_redesigns={} same_approach={} nudges={}\n",
            String::from_utf8_lossy(&p.agent),
            self.spool.display(),
            p.answer_wait_millis,
            silence_text(p.on_silence),
            p.max_redesigns,
            p.same_approach_limit,
            if p.nudges { "on" } else { "off" }
        )
    }
}

fn silence_text(s: OnSilence) -> &'static str {
    match s {
        OnSilence::Own => "own",
        OnSilence::Close => "close",
    }
}

fn text_param(name: &[u8], required: bool, max_bytes: u32, description: &[u8]) -> ParamDecl {
    ParamDecl {
        name: name.to_vec(),
        ty: ParamType::Str { max_bytes },
        description: description.to_vec(),
        required,
        default: None,
        format: None,
    }
}

/// The propose tool a coordinated plan declares: `approach` and `why`
/// required, `ask_kind` and `ask_text` optional, in the order the plan
/// check requires.
pub fn propose_tool() -> ToolDecl {
    ToolDecl {
        offer: ToolOffer {
            name: b"propose".to_vec(),
            description: b"Propose a new approach after the run is told to redesign. Call it alone. The coordinator approves, amends or stops it; building waits until the proposal is taken. The same approach twice is refused.".to_vec(),
            params: vec![
                text_param(b"approach", true, PROPOSE_TEXT_BYTES, b"What you will do differently, concretely."),
                text_param(b"ask_kind", false, 16, b"Optional: research, hypothesis or advice, when you ask the coordinator for something."),
                text_param(b"ask_text", false, PROPOSE_TEXT_BYTES, b"Optional: what you ask for."),
                text_param(b"why", true, PROPOSE_TEXT_BYTES, b"Why the new approach should get past what stopped the earlier ones."),
            ],
        },
        target: ToolTarget::Propose,
    }
}

// ------------------------------------------------- the dispatcher's policy

/// The first line of a coordinator policy file.
pub const POLICY_HEADER: &str = "om-loop dispatch coord v1";

/// A dispatch's coordination (`om-loop dispatch --coord FILE`): the
/// coordinator's policy and the settings each child is given.
///
/// ```text
/// file = "om-loop dispatch coord v1" LF
///        "repeat-window " n LF      the monitor's repeated-call window
///        "repeat-count " n LF       repeats in the window that nudge
///        "failing-streak " n LF     failing calls in a row that nudge
///        "grace-turns " n LF        turns a nudge may go unheeded before an order
///        "envelope " ("none" | "past " sha256 " " margin) LF
///                                   the spend signal: none, or the envelope over a
///                                   past-runs file (`--past-runs FILE`)
///        "answerer " ("rule" | "seat" | "model " endpoint " " model " " window " " key-env-or-"-") LF
///                                   the rule, a person on the seat, or a model
///        "redesign-bound " n LF     the brigade's redesigns past which a proposal is stopped
///        "wait-ms " n LF            each child's --coord-wait-ms
///        "on-silence " ("own" | "close") LF
///        "max-redesigns " n LF      each child's --coord-max-redesigns
///        "same-approach " n LF      each child's --coord-same-approach
///        "nudges " ("on" | "off") LF
///        [ "governed " ("on" | "off") LF
///          [ "seat " ("on" | "off") LF ] ]
/// ```
///
/// The lines stand once each, in this order; `n` a decimal. No JSON. Every
/// refusal names the line. The `governed` and `seat` lines are optional
/// (absent is off), and `seat` only follows a written `governed`.
/// `governed on` shows each of the coordinator's nudges to a Shadow
/// regulator before it is sent (packet GOV-5, ONE_MIND.md §8.4.51); its
/// verdicts are in `coord/regulator.log` and the chain's `Governed`
/// entries, and nothing the children see changes. `seat on` (packet
/// EDGE-4, ONE_MIND.md §3.4.2.1) opens the spool's seat queue
/// `spool/.seat/in/`, where the edge writes a person's nudges, orders,
/// answers and cancels; each is a `Seat` entry of the coordinator's chain
/// before the message it causes. `answerer seat` needs it. `envelope past`
/// and `answerer model` are read by [`crate::coord_sources`] (findings 4
/// and 1 of the outside review, ONE_MIND.md §8.4.74).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchCoord {
    pub coordinator: CoordinatorPolicy,
    pub wait_ms: u64,
    pub on_silence: OnSilence,
    pub max_redesigns: u32,
    pub same_approach: u32,
    pub nudges: bool,
    /// Packet GOV-5: the coordinator's nudges are governed.
    pub governed: bool,
    /// `envelope past`: the policy's envelope is `None` until
    /// [`DispatchCoord::bind_past_runs`] is given the file.
    pub envelope_from: Option<EnvelopeFrom>,
    /// The bytes of the past-runs file, once bound.
    pub past_runs: Option<Vec<u8>>,
    /// `answerer model`: where the coordinator's model answers.
    pub answerer_endpoint: Option<AnswererEndpoint>,
}

/// The spool's directory under a dispatch's output directory.
pub const DISPATCH_SPOOL: &str = "spool";

/// Reads a coordinator policy file.
pub fn parse_dispatch_coord(bytes: &[u8]) -> Result<DispatchCoord, String> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| "the coordinator policy file is not UTF-8".to_string())?;
    let Some(body) = text.strip_suffix('\n') else {
        return Err("the coordinator policy file does not end in a line feed".to_string());
    };
    let mut lines = body.split('\n').enumerate();
    let fault =
        |n: usize, what: &str| format!("the coordinator policy file, line {}: {what}", n + 1);
    match lines.next() {
        Some((_, l)) if l == POLICY_HEADER => {}
        _ => {
            return Err(fault(
                0,
                &format!("the first line is not {POLICY_HEADER:?}"),
            ))
        }
    }
    let mut field = |key: &str| -> Result<(usize, String), String> {
        let Some((n, line)) = lines.next() else {
            return Err(format!(
                "the coordinator policy file ends before its `{key}` line"
            ));
        };
        match line.split_once(' ') {
            Some((k, v)) if k == key => Ok((n, v.to_string())),
            _ => Err(fault(n, &format!("expected `{key} VALUE`, got {line:?}"))),
        }
    };
    fn num<T: std::str::FromStr>(n: usize, key: &str, v: &str) -> Result<T, String> {
        let ok = !v.is_empty()
            && v.bytes().all(|b| b.is_ascii_digit())
            && (v == "0" || !v.starts_with('0'));
        let parsed = if ok { v.parse().ok() } else { None };
        parsed.ok_or_else(|| {
            format!(
                "the coordinator policy file, line {}: `{key}` needs a decimal, got {v:?}",
                n + 1
            )
        })
    }
    let (n, v) = field("repeat-window")?;
    let repeat_window: u32 = num(n, "repeat-window", &v)?;
    let (n, v) = field("repeat-count")?;
    let repeat_count: u32 = num(n, "repeat-count", &v)?;
    let (n, v) = field("failing-streak")?;
    let failing_streak: u32 = num(n, "failing-streak", &v)?;
    let (n, v) = field("grace-turns")?;
    let grace_turns: u32 = num(n, "grace-turns", &v)?;
    let (n, v) = field("envelope")?;
    let envelope_from =
        match v.as_str() {
            "none" => None,
            v => match v.strip_prefix("past ") {
                Some(rest) => Some(EnvelopeFrom::parse(rest).map_err(|e| fault(n, &e))?),
                None => return Err(fault(
                    n,
                    "the envelope is `none` or `past SHA256 MARGIN_PERMILLE` (a past-runs file)",
                )),
            },
        };
    let (n, v) = field("answerer")?;
    let answerer_line = n;
    let mut answerer_endpoint = None;
    let answerer = match v.as_str() {
        "rule" => AnswererPolicy::Rule,
        // Packet EDGE-4: a person on the seat answers (needs `seat on`).
        "seat" => AnswererPolicy::Seat,
        v => match v.strip_prefix("model ") {
            Some(rest) => {
                let e = AnswererEndpoint::parse(rest).map_err(|e| fault(n, &e))?;
                let identity = e.identity().map_err(|e| fault(n, &e))?;
                answerer_endpoint = Some(e);
                AnswererPolicy::Model { identity }
            }
            None => {
                return Err(fault(
                    n,
                    "the answerer is `rule`, `seat` or `model ENDPOINT MODEL WINDOW KEY_ENV`",
                ))
            }
        },
    };
    let (n, v) = field("redesign-bound")?;
    let redesign_bound: u32 = num(n, "redesign-bound", &v)?;
    let (n, v) = field("wait-ms")?;
    let wait_ms: u64 = num(n, "wait-ms", &v)?;
    if wait_ms > MAX_WAIT_MILLIS {
        return Err(fault(n, &format!("wait-ms is at most {MAX_WAIT_MILLIS}")));
    }
    let (n, v) = field("on-silence")?;
    let on_silence = silence("on-silence", &v).map_err(|e| fault(n, &e))?;
    let (n, v) = field("max-redesigns")?;
    let max_redesigns: u32 = num(n, "max-redesigns", &v)?;
    if !(1..=MAX_REDESIGNS).contains(&max_redesigns) {
        return Err(fault(n, &format!("max-redesigns is 1 ..= {MAX_REDESIGNS}")));
    }
    let (n, v) = field("same-approach")?;
    let same_approach: u32 = num(n, "same-approach", &v)?;
    if !(1..=MAX_STALL_LIMIT).contains(&same_approach) {
        return Err(fault(
            n,
            &format!("same-approach is 1 ..= {MAX_STALL_LIMIT}"),
        ));
    }
    let (n, v) = field("nudges")?;
    let nudges = match v.as_str() {
        "on" => true,
        "off" => false,
        _ => return Err(fault(n, "nudges is on or off")),
    };
    let governed = match lines.next() {
        None => false,
        Some((_, "governed on")) => true,
        Some((_, "governed off")) => false,
        Some((n, line)) => {
            return Err(fault(
                n,
                &format!(
                    "the line after `nudges` is `governed on` or `governed off`, got {line:?}"
                ),
            ))
        }
    };
    // Packet EDGE-4: the seat, after `governed` (which must then be
    // written out).
    let seat = match lines.next() {
        None => false,
        Some((_, "seat on")) => true,
        Some((_, "seat off")) => false,
        Some((n, line)) => {
            return Err(fault(
                n,
                &format!("the line after `governed` is `seat on` or `seat off`, got {line:?}"),
            ))
        }
    };
    if let Some((n, line)) = lines.next() {
        return Err(fault(n, &format!("a line after `seat`: {line:?}")));
    }
    if matches!(answerer, AnswererPolicy::Seat) && !seat {
        return Err(fault(
            answerer_line,
            "the answerer is `seat` and the file has no `seat on` line",
        ));
    }
    let coordinator = CoordinatorPolicy {
        repeat_window,
        repeat_count,
        failing_streak,
        grace_turns,
        envelope: None,
        answerer,
        redesign_bound,
        seat,
    };
    coordinator
        .check()
        .map_err(|e| format!("the coordinator policy file: {e}"))?;
    Ok(DispatchCoord {
        coordinator,
        wait_ms,
        on_silence,
        max_redesigns,
        same_approach,
        nudges,
        governed,
        envelope_from,
        past_runs: None,
        answerer_endpoint,
    })
}

impl DispatchCoord {
    /// Binds the past-runs file of an `envelope past` policy: the envelope
    /// is computed from it and set in the coordinator's policy. Refuses a
    /// file for a policy without the line, and a file that is not the one
    /// named. Until this is done the policy has no envelope, so every caller
    /// that opens, recovers or replays the coordinator calls it first
    /// ([`DispatchCoord::needs_past_runs`]).
    pub fn bind_past_runs(&mut self, bytes: Vec<u8>) -> Result<(), String> {
        let Some(from) = &self.envelope_from else {
            return Err("--past-runs is given and the policy's envelope is `none`".to_string());
        };
        self.coordinator.envelope = Some(from.envelope(&bytes)?);
        self.past_runs = Some(bytes);
        Ok(())
    }

    /// Refuses `envelope past` and `answerer model` where `what` does not
    /// open them (a coordinated plan of the edge, an arms run).
    pub fn without_outside_sources(&self, what: &str) -> Result<(), String> {
        if self.envelope_from.is_some() {
            return Err(format!(
                "the coordinator policy's `envelope past` is built for `om-loop dispatch` only, not for {what}"
            ));
        }
        if self.answerer_endpoint.is_some() {
            return Err(format!(
                "the coordinator policy's `answerer model` is built for `om-loop dispatch` only, not for {what}"
            ));
        }
        Ok(())
    }

    /// The policy names a past-runs file and none is bound yet.
    pub fn needs_past_runs(&self) -> bool {
        self.envelope_from.is_some() && self.past_runs.is_none()
    }

    /// The `--coord-*` arguments of the child named `agent`, whose spool is
    /// `spool` (relative to the child's working directory).
    pub fn child_args(&self, agent: &str, spool: &Path) -> Vec<String> {
        let mut out = vec![
            "--coord-agent".to_string(),
            agent.to_string(),
            "--coord-spool".to_string(),
            spool.display().to_string(),
            "--coord-wait-ms".to_string(),
            self.wait_ms.to_string(),
            "--coord-on-silence".to_string(),
            silence_text(self.on_silence).to_string(),
            "--coord-max-redesigns".to_string(),
            self.max_redesigns.to_string(),
            "--coord-same-approach".to_string(),
            self.same_approach.to_string(),
        ];
        if self.nudges {
            out.push("--coord-nudges".to_string());
        }
        out
    }

    /// Holds the children's settings to the rules a run holds them to,
    /// before a child starts: the template's arguments decide whether a
    /// trigger exists and whether `propose` is named a build tool.
    pub fn check_against(&self, template_args: &[String], agent: &str) -> Result<(), String> {
        let mut flags = CoordFlags::default();
        let args = self.child_args(agent, Path::new(DISPATCH_SPOOL));
        let mut it = args.into_iter();
        while let Some(a) = it.next() {
            let value = if FLAG_OPTIONS.contains(&a.as_str()) {
                None
            } else {
                it.next()
            };
            flags.take(&a, value)?;
        }
        let mut build_tools = Vec::new();
        let mut i = 0;
        while i < template_args.len() {
            if template_args[i] == "--build-tool" {
                if let Some(v) = template_args.get(i + 1) {
                    build_tools.push(v.clone());
                }
            }
            i += 1;
        }
        let has = |o: &str| template_args.iter().any(|a| a == o);
        resolve(
            flags,
            RunFacts {
                stall_limit: has("--stall-limit"),
                build_tools: &build_tools,
            },
        )
        .map(|_| ())
        .map_err(|e| format!("the coordinator policy file and the run template: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = "om-loop dispatch coord v1\nrepeat-window 8\nrepeat-count 3\nfailing-streak 4\ngrace-turns 3\nenvelope none\nanswerer rule\nredesign-bound 4\nwait-ms 30000\non-silence close\nmax-redesigns 2\nsame-approach 2\nnudges off\n";

    fn facts(stall: bool) -> RunFacts<'static> {
        RunFacts {
            stall_limit: stall,
            build_tools: &[],
        }
    }

    #[test]
    fn a_policy_file_reads_and_its_child_args_resolve_to_its_settings() {
        let d = parse_dispatch_coord(FILE.as_bytes()).unwrap();
        assert_eq!(d.coordinator, CoordinatorPolicy::with_defaults(4));
        assert_eq!(
            (d.wait_ms, d.on_silence, d.nudges),
            (30_000, OnSilence::Close, false)
        );
        let args: Vec<String> = ["--stall-limit".to_string(), "1".to_string()].to_vec();
        d.check_against(&args, "s1").unwrap();
        let e = d.check_against(&[], "s1").unwrap_err();
        assert!(e.contains("no trigger"), "{e}");
    }

    #[test]
    fn every_line_of_a_policy_file_is_held_to_its_rule_and_named() {
        for (from, to, want) in [
            ("envelope none", "envelope 100 3 1200", "line 6"),
            ("envelope none", "envelope past 12 1200", "line 6"),
            ("answerer rule", "answerer model", "line 7"),
            (
                "answerer rule",
                "answerer model http://127.0.0.1:1 m 10 -",
                "line 7",
            ),
            ("nudges off", "nudges maybe", "line 13"),
            ("repeat-count 3", "repeat-count 03", "line 3"),
            ("max-redesigns 2", "max-redesigns 9", "line 11"),
            ("wait-ms 30000", "wait 30000", "line 9"),
            ("repeat-count 3", "repeat-count 1", "repeat count"),
        ] {
            let bad = FILE.replace(from, to);
            let e = parse_dispatch_coord(bad.as_bytes()).unwrap_err();
            assert!(e.contains(want), "{to}: {e}");
        }
        let e = parse_dispatch_coord(format!("{FILE}extra 1\n").as_bytes()).unwrap_err();
        assert!(e.contains("line 14"), "{e}");
        assert!(parse_dispatch_coord(FILE.trim_end().as_bytes()).is_err());
    }

    #[test]
    fn the_run_options_need_their_pair_a_wait_and_a_trigger() {
        let mut f = CoordFlags::default();
        assert!(resolve(f.clone(), facts(true)).unwrap().is_none());
        f.nudges = true;
        assert!(resolve(f.clone(), facts(true))
            .unwrap_err()
            .contains("--coord-nudges needs --coord-agent"));
        f.agent = Some("a".to_string());
        assert!(resolve(f.clone(), facts(true))
            .unwrap_err()
            .contains("--coord-agent needs --coord-spool"));
        f.spool = Some(PathBuf::from("spool"));
        assert!(resolve(f.clone(), facts(true))
            .unwrap_err()
            .contains("--coord-wait-ms"));
        f.wait_ms = Some("0".to_string());
        let run = resolve(f.clone(), facts(false)).unwrap().unwrap();
        assert_eq!(run.policy.max_redesigns, DEFAULT_MAX_REDESIGNS);
        assert_eq!(run.policy.on_silence, OnSilence::Own);
        f.nudges = false;
        assert!(resolve(f.clone(), facts(false))
            .unwrap_err()
            .contains("no trigger"));
        f.agent = Some("a b".to_string());
        assert!(resolve(f.clone(), facts(true)).is_err());
        f.agent = Some("a".to_string());
        let tools = ["propose".to_string()];
        let e = resolve(
            f.clone(),
            RunFacts {
                build_tools: &tools,
                ..facts(true)
            },
        )
        .unwrap_err();
        assert!(e.contains("--build-tool propose"), "{e}");
        let mut g = CoordFlags::default();
        assert!(g.take("--coord-agent", Some("a".into())).unwrap());
        assert!(g.take("--coord-agent", Some("b".into())).is_err());
        assert!(!g.take("--model", Some("m".into())).unwrap());
    }

    /// Second review, finding HV2-12: the spool a run is given is closed to
    /// other accounts before the bus opens it, whether it stood open or is
    /// made here, and a link at its name is refused and not followed.
    #[cfg(unix)]
    #[test]
    fn a_run_s_spool_is_closed_to_other_accounts_before_it_is_opened() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("om-coord-spool-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let mode = |d: &Path| std::fs::metadata(d).unwrap().permissions().mode() & 0o7777;
        let run_on = |spool: &Path| {
            let flags = CoordFlags {
                agent: Some("a".to_string()),
                spool: Some(spool.to_path_buf()),
                wait_ms: Some("0".to_string()),
                ..CoordFlags::default()
            };
            resolve(flags, facts(true)).unwrap().unwrap()
        };
        // A spool that stood open to others, and one that did not stand.
        let stood = root.join("stood");
        std::fs::create_dir(&stood).unwrap();
        std::fs::set_permissions(&stood, std::fs::Permissions::from_mode(0o755)).unwrap();
        for spool in [stood, root.join("made")] {
            run_on(&spool).endpoint().unwrap();
            assert_eq!(mode(&spool), 0o700, "{}", spool.display());
        }
        // A link at the name: refused, and nothing is made where it points.
        let (target, link) = (root.join("target"), root.join("link"));
        std::fs::create_dir(&target).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let why = run_on(&link).endpoint().map(|_| ()).unwrap_err();
        assert!(
            why.starts_with("--coord-spool ") && why.contains("the name is a link"),
            "{why}"
        );
        assert_eq!(std::fs::read_dir(&target).unwrap().count(), 0);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
