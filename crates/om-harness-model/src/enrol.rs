//! `om-loop mind enrol`: text atoms from one finished harness run (packet
//! DIST-4, class X of the distillation protocol).
//!
//! Provenance: written in this repository (2026-12-22, ONE_MIND.md §8.4.31).
//! The three kinds are the enrolment rule of the owner's Coherent Memory
//! Playbook (a verified result, an invariant, a failure with its reason); no
//! source file is carried.
//!
//! ```text
//! om-loop mind enrol --run-dir DIR [--accept FILE] --out DIR [--dir MIND]
//! ```
//!
//! Nothing is taken on the model's word. The chain is read against its head
//! and replayed from its store, and a run that does not replay to the same
//! head gives nothing. A run that did not end in an accepted `finish`, or
//! that no verifier passed, gives nothing: its exploration is not knowledge.
//! The verifier is the plan's own (the pass digest in the chain) or an
//! acceptance record made outside the run: a text file of `PASS <command>`
//! and `FAIL <command>` lines, other lines ignored. That the file is about
//! this run is the caller's claim; the receipt names the file by digest.
//! One verifier's pass is not enough alone: `handback` (packet GOVERN-2)
//! says that a contract was answered, not that the work is right, so a run
//! it passed gives atoms only with an acceptance record.
//!
//! From an accepted run:
//!
//! - **verified-result**, one: the task, the finish summary, the evidence.
//! - **invariant**: a check that passed at two separate points of the run,
//!   by the same script, with other work between them. A check is a script
//!   that holds one of the acceptance record's own commands. A pass counts
//!   only when the script's exit status is the check's ([`status_speaks`]):
//!   under `/bin/sh -c`, `cargo test | tail` exits 0 whatever cargo did.
//! - **failure-with-reason**: a check that failed in the run (it exited
//!   nonzero, or its output holds cargo's own failure line) and that the
//!   acceptance record says passes on the run's result, with what was said and
//!   done until the check next showed no failure; and an attempt at the gate
//!   that failed and was answered, with its cause stated, by one that passed.
//!
//! The atoms and the receipt are functions of the run folder and the
//! acceptance record alone: a second enrolment writes the same bytes.

use crate::handback::HANDBACK;
use crate::shell;
use om_harness::ir::harness::{Digest32, Ended};
use om_harness::ir::harness_loop::{
    ArgValue, AttemptBody, CallArgs, Disposition, EntryKind, GateResult, LoopOutcome, LoopPlan,
    ModelReply, ToolTarget,
};
use om_harness::{replay_loop, sha256, DeliverableStore, DirStore, LoopLog};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str =
    "usage: om-loop mind enrol --run-dir DIR [--accept FILE] --out DIR [--dir MIND]";

/// The three kinds of text atom.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    VerifiedResult,
    Invariant,
    FailureWithReason,
}

impl Kind {
    pub const ALL: [Kind; 3] = [
        Kind::VerifiedResult,
        Kind::Invariant,
        Kind::FailureWithReason,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Kind::VerifiedResult => "verified-result",
            Kind::Invariant => "invariant",
            Kind::FailureWithReason => "failure-with-reason",
        }
    }
}

/// One atom's payload and the turns of the chain it was read from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextAtom {
    pub kind: Kind,
    pub payload: Vec<u8>,
    pub turns: Vec<u32>,
}

/// What one run gave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Enrolment {
    /// The head of the run's chain: the run's name in the mind.
    pub run: Digest32,
    pub atoms: Vec<TextAtom>,
    /// The receipt's bytes; their SHA-256 is the receipt the mind is given.
    pub receipt: Vec<u8>,
}

/// The payload text: a head line, then each field as `field NAME LENGTH`, its
/// bytes, and a line feed. The lengths make it readable without ambiguity.
fn payload(kind: Kind, fields: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = format!("om-atom 1 {}\n", kind.name()).into_bytes();
    for (name, bytes) in fields {
        out.extend_from_slice(format!("field {name} {}\n", bytes.len()).as_bytes());
        out.extend_from_slice(bytes);
        out.push(b'\n');
    }
    out
}

/// An acceptance record's commands. Refuses a record with a `FAIL` line or
/// with no `PASS` line.
fn accepted_checks(record: &str) -> Result<Vec<&str>, String> {
    if let Some(l) = record.lines().find(|l| l.starts_with("FAIL")) {
        return Err(format!("the acceptance record holds a failure (`{l}`)"));
    }
    let checks: Vec<&str> = record
        .lines()
        .filter_map(|l| l.strip_prefix("PASS "))
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .collect();
    if checks.is_empty() {
        return Err("the acceptance record holds no `PASS <command>` line".into());
    }
    Ok(checks)
}

/// Whether a script's exit status can only be 0 when every command in it
/// exited 0: commands joined by `&&`, and by pipes when the shell ran with
/// `pipefail`. Without it a pipe, and always `;`, `||`, a line break or a
/// background `&`, lets a later command answer for an earlier one; `!` turns a
/// failure into a pass. Quotes are not read, so a quoted `;` also says no: a
/// doubt is never a pass.
pub fn status_speaks(script: &str, pipefail: bool) -> bool {
    let plain = script
        .trim()
        .replace("&&", " ")
        .replace("2>&1", " ")
        .replace("&>", " ");
    let plain = if pipefail && !plain.contains("||") {
        plain.replace('|', " ")
    } else {
        plain
    };
    !plain.contains(['|', ';', '&', '\n', '`'])
        && !plain.contains("$(")
        && !plain.split_whitespace().any(|w| w == "!")
}

/// The lines cargo ends a failed build or test with.
const CARGO_FAILED: [&str; 3] = [
    "error: could not compile ",
    "error: test failed, ",
    "test result: FAILED",
];

/// Whether a check's output holds one of cargo's own failure lines. A failure
/// line is evidence of a failure whatever the script exited with; its absence
/// is evidence of nothing.
fn says_failed(output: &[u8]) -> bool {
    String::from_utf8_lossy(output)
        .lines()
        .any(|l| CARGO_FAILED.iter().any(|m| l.starts_with(m)))
}

/// Whether `script` holds `check` as whole words.
fn holds(script: &str, check: &str) -> bool {
    script.match_indices(check).any(|(at, _)| {
        let before = script[..at].chars().next_back();
        let after = script[at + check.len()..].chars().next();
        before.is_none_or(|c| c.is_whitespace() || c == '/')
            && after.is_none_or(|c| c.is_whitespace() || c == ';')
    })
}

/// One call an executor answered, as the run made it.
struct Ran {
    turn: u32,
    /// The tool's name and its arguments as sent.
    text: Vec<u8>,
    /// The script and the check it holds, when it holds one.
    check: Option<(String, String)>,
    exit: Option<i32>,
    /// The tool ran with `pipefail`, by the plan.
    pipefail: bool,
    /// A check that exited nonzero, or whose output says it failed.
    failed: bool,
    output: Digest32,
}

struct Scan {
    calls: Vec<Ran>,
    said: BTreeMap<u32, Vec<u8>>,
    attempts: Vec<AttemptBody>,
    finish: Option<(u32, Digest32, Option<Digest32>)>,
}

fn load<S: DeliverableStore>(store: &S, d: &Digest32, what: &str) -> Result<Vec<u8>, String> {
    store
        .get(d)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("the store does not hold the {what} the chain names (digest={d})"))
}

/// Whether the plan's tool of this name runs its script with `pipefail`.
fn pipefail(plan: &LoopPlan, tool: &[u8]) -> bool {
    plan.parts().tools.iter().any(|t| {
        t.offer.name == tool
            && matches!(&t.target, ToolTarget::Process(p) if shell::has_pipefail(p))
    })
}

fn scan<S: DeliverableStore>(
    plan: &LoopPlan,
    log: &LoopLog,
    store: &S,
    checks: &[&str],
) -> Result<Scan, String> {
    let mut out = Scan {
        calls: Vec::new(),
        said: BTreeMap::new(),
        attempts: Vec::new(),
        finish: None,
    };
    for entry in log.entries() {
        let turn = match &entry.body().kind {
            EntryKind::Attempt(a) => {
                out.attempts.push(*a);
                continue;
            }
            EntryKind::Turn(t) => t,
            _ => continue,
        };
        let Some(record) = &turn.reply else { continue };
        let reply = ModelReply::decode(&load(store, &record.digest, "reply")?)
            .map_err(|e| e.to_string())?;
        if !reply.text.is_empty() {
            out.said.insert(turn.turn, reply.text.clone());
        }
        for (i, call) in turn.calls.iter().enumerate() {
            match &call.disposition {
                Disposition::Finished { summary, pass } => {
                    out.finish = Some((turn.turn, *summary, *pass));
                }
                Disposition::Ran { ended, output, .. } => {
                    let asked = reply
                        .calls
                        .get(i)
                        .filter(|c| sha256(&c.call.id) == call.id)
                        .ok_or_else(|| {
                            format!(
                                "turn {} call {i}: the stored reply does not hold this call",
                                turn.turn
                            )
                        })?;
                    let mut text = asked.call.name.clone();
                    text.push(b' ');
                    let mut check = None;
                    if let CallArgs::Parsed { values, forward } = &asked.args {
                        text.extend_from_slice(forward);
                        check = values
                            .iter()
                            .filter_map(|(_, v)| match v {
                                ArgValue::Str(s) => std::str::from_utf8(s).ok(),
                                _ => None,
                            })
                            .find_map(|s| {
                                let c = checks.iter().find(|c| holds(s, c))?;
                                Some((s.to_string(), (*c).to_string()))
                            });
                    }
                    let exit = match ended {
                        Ended::Exited(code) => Some(*code),
                        _ => None,
                    };
                    let failed = check.is_some()
                        && (exit.is_some_and(|c| c != 0)
                            || says_failed(&load(store, output, "check output")?));
                    out.calls.push(Ran {
                        turn: turn.turn,
                        text,
                        check,
                        exit,
                        pipefail: pipefail(plan, &asked.call.name),
                        failed,
                        output: *output,
                    });
                }
                _ => {}
            }
        }
    }
    Ok(out)
}

/// Whether a script does nothing but move, build, check and print: work that
/// cannot have answered a failure. An agent often edits and checks in one
/// script, so holding a check does not make a script a bare one.
fn only_checks(script: &str) -> bool {
    script
        .split(['\n', ';'])
        .flat_map(|l| l.split("&&"))
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .all(|c| {
            let word = c.split_whitespace().next().unwrap_or("");
            word == "cd" || word == "echo" || word.rsplit('/').next() == Some("cargo")
        })
}

/// The calls after `from` up to and with `to` that did more than check.
fn work(calls: &[Ran], from: usize, to: usize) -> Vec<&Ran> {
    calls[from + 1..calls.len().min(to + 1)]
        .iter()
        .filter(|c| !c.check.as_ref().is_some_and(|(s, _)| only_checks(s)))
        .collect()
}

/// Derives the atoms of one closed, replayed chain. `accept` is the outside
/// acceptance record's bytes.
fn derive<S: DeliverableStore>(
    plan: &LoopPlan,
    log: &LoopLog,
    store: &S,
    accept: Option<&[u8]>,
) -> Result<Enrolment, Refusal> {
    if log.closed() != Some(LoopOutcome::Finished) {
        return Err(Refusal::NotKnowledge(format!(
            "the run did not end in an accepted finish (outcome={:?})",
            log.closed()
        )));
    }
    let record = accept
        .map(|b| std::str::from_utf8(b).map_err(|e| format!("the acceptance record: {e}")))
        .transpose()?;
    let checks = record.map(accepted_checks).transpose()?.unwrap_or_default();
    let s = scan(plan, log, store, &checks)?;
    let (turn, summary, pass) = s
        .finish
        .ok_or("the chain is closed as finished and holds no finish")?;
    let answered_only = plan
        .parts()
        .verifier
        .as_ref()
        .is_some_and(|v| v.name == HANDBACK.as_bytes());
    let evidence = match (record, pass) {
        (Some(r), _) => r.as_bytes().to_vec(),
        (None, Some(_)) if answered_only => {
            return Err(Refusal::NotKnowledge(format!(
                "the {HANDBACK} checker passed this run: its contract was answered, which does \
                 not say the work is right. Give the acceptance record (--accept)"
            )))
        }
        (None, Some(p)) => format!(
            "verifier {} pass {p}",
            plan.parts()
                .verifier
                .as_ref()
                .map_or("unnamed".into(), |v| String::from_utf8_lossy(&v.name))
        )
        .into_bytes(),
        (None, None) => {
            return Err(Refusal::NotKnowledge(
                "no verifier passed this run and no acceptance record was given (--accept)".into(),
            ))
        }
    };
    let summary = load(store, &summary, "finish summary")?;
    let mut atoms = vec![TextAtom {
        kind: Kind::VerifiedResult,
        payload: payload(
            Kind::VerifiedResult,
            &[
                ("task", &plan.parts().task),
                ("summary", &summary),
                ("evidence", &evidence),
            ],
        ),
        turns: vec![turn],
    }];

    let mut by_script: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, c) in s.calls.iter().enumerate() {
        if let Some((script, _)) = &c.check {
            by_script.entry(script).or_default().push(i);
        }
    }
    let (mut masked, mut alone, mut unexplained) = (0usize, 0usize, 0usize);
    for (script, at) in &by_script {
        let check = &s.calls[at[0]]
            .check
            .as_ref()
            .expect("grouped by its check")
            .1;
        let passed: Vec<usize> = at
            .iter()
            .copied()
            .filter(|i| s.calls[*i].exit == Some(0) && !s.calls[*i].failed)
            .collect();
        // An invariant: passes with work between the first and the last.
        match (passed.first(), passed.last()) {
            (Some(_), _) if !status_speaks(script, s.calls[at[0]].pipefail) => masked += 1,
            (Some(a), Some(b)) if a != b && !work(&s.calls, *a, *b).is_empty() => {
                atoms.push(TextAtom {
                    kind: Kind::Invariant,
                    payload: payload(
                        Kind::Invariant,
                        &[("check", check.as_bytes()), ("script", script.as_bytes())],
                    ),
                    turns: passed.iter().map(|i| s.calls[*i].turn).collect(),
                });
            }
            (Some(_), _) => alone += 1,
            _ => {}
        }
    }

    // Failures of a check. The acceptance record says the check passes on the
    // run's result, so every failure of it in the run was answered; the first
    // later call of the check that shows no failure (or the finish) bounds the
    // work that answered it.
    let mut by_check: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, c) in s.calls.iter().enumerate() {
        if let Some((_, check)) = &c.check {
            by_check.entry(check).or_default().push(i);
        }
    }
    let mut again = 0usize;
    for (check, at) in &by_check {
        for (k, f) in at.iter().copied().enumerate() {
            let c = &s.calls[f];
            if !c.failed {
                continue;
            }
            let next = at.get(k + 1).copied();
            if next.is_some_and(|n| s.calls[n].failed) {
                again += 1; // the last failure of a streak is the one answered
                continue;
            }
            let did = work(&s.calls, f, next.unwrap_or(s.calls.len()));
            if did.is_empty() {
                unexplained += 1;
                continue;
            }
            let mut done = Vec::new();
            for d in &did {
                done.extend_from_slice(&d.text);
                done.push(b'\n');
            }
            let to = next.map_or(turn, |n| s.calls[n].turn);
            let mut said = Vec::new();
            for (_, words) in s.said.range(c.turn + 1..=to) {
                said.extend_from_slice(words);
                said.push(b'\n');
            }
            let output = load(store, &c.output, "failing output")?;
            let script = &c.check.as_ref().expect("grouped by its check").0;
            atoms.push(TextAtom {
                kind: Kind::FailureWithReason,
                payload: payload(
                    Kind::FailureWithReason,
                    &[
                        ("check", check.as_bytes()),
                        ("script", script.as_bytes()),
                        ("failed", &output),
                        ("said", &said),
                        ("did", &done),
                    ],
                ),
                turns: vec![c.turn, to],
            });
        }
    }

    for a in &s.attempts {
        let GateResult::Failed(findings) = &a.result else {
            continue;
        };
        let answer = s.attempts.iter().find(|b| {
            b.gate == a.gate && b.answers == a.number && matches!(b.result, GateResult::Passed(_))
        });
        let Some(b) = answer else {
            unexplained += 1;
            continue;
        };
        let cause = load(store, &b.cause, "stated cause")?;
        let changes = load(store, &b.changes, "stated change")?;
        if cause.is_empty() || changes.is_empty() {
            unexplained += 1;
            continue;
        }
        let findings = load(store, findings, "findings")?;
        atoms.push(TextAtom {
            kind: Kind::FailureWithReason,
            payload: payload(
                Kind::FailureWithReason,
                &[
                    ("failed", &findings),
                    ("cause", &cause),
                    ("changes", &changes),
                ],
            ),
            turns: vec![a.turn, b.turn],
        });
    }

    let run = log.head();
    let mut text = String::from("om-enrol 1\n");
    let _ = writeln!(text, "run {run}\nplan {}", sha256(&plan.encode()));
    let _ = match accept {
        Some(bytes) => writeln!(text, "accepted_by record {}", sha256(bytes)),
        None => writeln!(text, "accepted_by {}", String::from_utf8_lossy(&evidence)),
    };
    let _ = writeln!(
        text,
        "calls_run {} check_calls {} attempts {}",
        s.calls.len(),
        s.calls.iter().filter(|c| c.check.is_some()).count(),
        s.attempts.len()
    );
    let _ = writeln!(
        text,
        "left_out scripts_whose_status_is_masked {masked} scripts_passed_once_or_with_nothing_between {alone} failures_followed_by_a_failure {again} failures_without_an_answer {unexplained}"
    );
    for a in &atoms {
        let turns: Vec<String> = a.turns.iter().map(u32::to_string).collect();
        let _ = writeln!(
            text,
            "atom {} {} {} turns {}",
            a.kind.name(),
            sha256(&a.payload),
            a.payload.len(),
            turns.join(",")
        );
    }
    for k in Kind::ALL {
        let n = atoms.iter().filter(|a| a.kind == k).count();
        let _ = writeln!(text, "count {} {n}", k.name());
    }
    let _ = writeln!(text, "minted {}", atoms.len());
    Ok(Enrolment {
        run,
        atoms,
        receipt: text.into_bytes(),
    })
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{e} (file={})", path.display()))
}

/// Why a run gave no atoms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// The run is not knowledge: it did not end in an accepted finish, or
    /// no verifier passed it. Not a fault: its exploration is not enrolled.
    NotKnowledge(String),
    /// Anything else: a file, the chain, the replay, the acceptance record.
    Fault(String),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::NotKnowledge(why) | Refusal::Fault(why) => f.write_str(why),
        }
    }
}

impl From<String> for Refusal {
    fn from(why: String) -> Refusal {
        Refusal::Fault(why)
    }
}

impl From<&str> for Refusal {
    fn from(why: &str) -> Refusal {
        Refusal::Fault(why.to_string())
    }
}

/// Reads a run folder, checks and replays its chain, and derives its atoms.
pub fn enrol(run_dir: &Path, accept: Option<&[u8]>) -> Result<Enrolment, String> {
    enrol_classified(run_dir, accept).map_err(|r| r.to_string())
}

/// [`enrol`], saying whether a refusal is a fault or a run that is not
/// knowledge.
pub fn enrol_classified(run_dir: &Path, accept: Option<&[u8]>) -> Result<Enrolment, Refusal> {
    let (plan, log, store) = replayed(run_dir)?;
    derive(&plan, &log, &store, accept)
}

/// What is known of how a run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Judged {
    /// [`enrol`] takes it, or it answered its last user turn without a finish
    /// and an acceptance record of passed checks was given.
    Accepted,
    /// Its acceptance record holds a failed check, or a limit of its own plan
    /// ended it before an accepted finish.
    Failed,
    /// Nobody said: no verifier and no record, a chain cut short, a run its
    /// caller cancelled or whose model could not be reached, a session that
    /// answered its last user turn and started no call with an effect.
    Unjudged,
}

/// The plan, chain and store of a run that replays, and how it was judged:
/// for a caller that wants the run and not its atoms (packet GOV-ACT).
pub fn judged(
    run_dir: &Path,
    accept: Option<&[u8]>,
) -> Result<(LoopPlan, LoopLog, DirStore, Judged), String> {
    let (plan, log, store) = replayed(run_dir).map_err(|r| r.to_string())?;
    let failed_check =
        accept.is_some_and(|r| r.split(|b| *b == b'\n').any(|l| l.starts_with(b"FAIL ")));
    let verdict = match log.closed() {
        None | Some(LoopOutcome::Cancelled | LoopOutcome::ModelFailed(_)) => Judged::Unjudged,
        Some(LoopOutcome::Finished) if !failed_check => match derive(&plan, &log, &store, accept) {
            Ok(_) => Judged::Accepted,
            Err(Refusal::NotKnowledge(_)) => Judged::Unjudged,
            Err(Refusal::Fault(why)) => return Err(why),
        },
        // The worker answered its last user turn and did not call finish. Its
        // own word is missing, not the outside checks'.
        Some(LoopOutcome::TurnsDone) if !failed_check => match accept.map(std::str::from_utf8) {
            None => Judged::Unjudged,
            Some(record) => {
                accepted_checks(record.map_err(|e| format!("the acceptance record: {e}"))?)?;
                // Checks that pass on the tree as it was say nothing of a
                // session that never started a call with an effect.
                let mut entries = log.entries().iter();
                if entries.any(|e| matches!(e.body().kind, EntryKind::Intent { .. })) {
                    Judged::Accepted
                } else {
                    Judged::Unjudged
                }
            }
        },
        Some(_) => Judged::Failed,
    };
    Ok((plan, log, store, verdict))
}

/// Reads a run folder, checks its chain and replays it.
fn replayed(run_dir: &Path) -> Result<(LoopPlan, LoopLog, DirStore), Refusal> {
    let plan = LoopPlan::decode(&read(&run_dir.join("plan.bin"))?).map_err(|e| e.to_string())?;
    let head = String::from_utf8_lossy(&read(&run_dir.join("loop.head"))?).into_owned();
    let head = om_mind::command::parse_digest("loop.head", head.trim())?;
    let log = LoopLog::read_verified(&run_dir.join("loop.log"), head).map_err(|e| e.to_string())?;
    let at = run_dir.join("store");
    if !at.is_dir() {
        return Err(format!("the run has no store (dir={})", at.display()).into());
    }
    let store = DirStore::open(at).map_err(|e| e.to_string())?;
    let again = replay_loop(&plan, &log, &store).map_err(|e| e.to_string())?;
    if again.log.head() != head {
        return Err(format!(
            "the run replays to another chain (recorded={head}, replayed={})",
            again.log.head()
        )
        .into());
    }
    // Packet GOV-ACT: a run its governor acted on, only by the choice its
    // past runs give.
    if plan.parts().policy.acting.is_some() {
        let kinds: Vec<_> = log.entries().iter().map(|e| &e.body().kind).collect();
        crate::regulate::verify_acting(run_dir, &plan, &kinds).map_err(|e| e.to_string())?;
    }
    Ok((plan, log, store))
}

/// Makes the folder the atoms are written to. Second review, finding
/// HV2-12: it was made with the process's umask, and the atoms are a run's
/// own content (its task, its causes, its result). It is now this account's
/// own directory that no other account can enter
/// ([`om_private::keep_empty`]). The rule of before stands: the
/// directory must be new, so a name anything stands at is refused before
/// anything is changed there.
fn new_folder(out: &Path) -> Result<(), String> {
    use om_private::NotKept;
    let refused = |why: &str| {
        format!(
            "--out must be a new directory: {why} (dir={})",
            out.display()
        )
    };
    if std::fs::symlink_metadata(out).is_ok() {
        return Err(refused(
            "something already stands at that name; name a directory that does not exist yet",
        ));
    }
    match om_private::keep_empty(out) {
        Ok(_) => Ok(()),
        Err(NotKept::Holds) => Err(refused(
            "files were put in it while it was made; name another directory",
        )),
        Err(NotKept::Refused(why)) => Err(refused(&why)),
    }
}

fn run(rest: &[String]) -> Result<Vec<String>, String> {
    let (mut run_dir, mut accept, mut out, mut mind) = (None, None, None, None);
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let slot = match flag.as_str() {
            "--run-dir" => &mut run_dir,
            "--accept" => &mut accept,
            "--out" => &mut out,
            "--dir" => &mut mind,
            other => return Err(format!("unknown flag {other}\n{USAGE}")),
        };
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        if slot.replace(PathBuf::from(value)).is_some() {
            return Err(format!("{flag} is given twice"));
        }
    }
    let run_dir = run_dir.ok_or_else(|| format!("--run-dir is required\n{USAGE}"))?;
    let out = out.ok_or_else(|| format!("--out is required\n{USAGE}"))?;
    let record = accept.as_deref().map(read).transpose()?;
    let e = enrol(&run_dir, record.as_deref())?;
    write_and_mint(&e, &out, mind)
}

/// Writes an enrolment's atoms and receipt into `out` (a new directory) and,
/// with a mind folder, mints them there.
fn write_and_mint(e: &Enrolment, out: &Path, mind: Option<PathBuf>) -> Result<Vec<String>, String> {
    new_folder(out)?;
    let write = |name: String, bytes: &[u8]| -> Result<PathBuf, String> {
        let p = out.join(name);
        std::fs::write(&p, bytes).map_err(|err| format!("{err} (file={})", p.display()))?;
        Ok(p)
    };
    let mut files = Vec::with_capacity(e.atoms.len());
    for (i, a) in e.atoms.iter().enumerate() {
        files.push(write(format!("{i:03}-{}.atom", a.kind.name()), &a.payload)?);
    }
    write("receipt.txt".into(), &e.receipt)?;
    let receipt = sha256(&e.receipt);
    let mut lines: Vec<String> = String::from_utf8_lossy(&e.receipt)
        .lines()
        .map(str::to_string)
        .collect();
    lines.push(format!("receipt {receipt}"));
    if let Some(dir) = mind {
        lines.extend(om_mind::command::run(
            "mint",
            &om_mind::command::Args {
                dir: Some(dir),
                run: Some(e.run),
                receipt: Some(receipt),
                class: Some(om_mind::AtomClass::Text),
                trajectory: true,
                files,
                ..Default::default()
            },
        )?);
    }
    Ok(lines)
}

/// The enrolment at close (packet CIRC-1): `om-loop run --enrol-mind MIND`.
/// The run folder's chain is read back and replayed, and when the run ended
/// in an accepted finish that its plan's verifier passed, its atoms are
/// written to `RUN/enrol/` and minted in `MIND`, bound to the run's head and
/// the enrolment receipt. A run that is not knowledge enrols nothing and
/// says why in one line; any other refusal is an error. There is no
/// acceptance record here: only the verifier the run itself carried counts.
pub fn enrol_at_close(run_dir: &Path, mind: &Path) -> Result<Vec<String>, String> {
    match enrol_classified(run_dir, None) {
        Ok(e) => {
            let mut lines = write_and_mint(&e, &run_dir.join("enrol"), Some(mind.to_path_buf()))?;
            lines.insert(
                0,
                format!("enrol: {} atoms into {}", e.atoms.len(), mind.display()),
            );
            Ok(lines)
        }
        Err(Refusal::NotKnowledge(why)) => Ok(vec![format!("enrol: nothing: {why}")]),
        Err(Refusal::Fault(why)) => Err(format!("the enrolment at close: {why}")),
    }
}

/// `om-loop mind enrol ...`.
pub fn enrol_command(rest: &[String]) -> ExitCode {
    match run(rest) {
        Ok(lines) => {
            for l in lines {
                println!("{l}");
            }
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("om-loop mind enrol: {why}");
            ExitCode::from(1)
        }
    }
}
