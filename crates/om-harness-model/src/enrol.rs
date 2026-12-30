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
//! From a run with a paper library (`papers.txt` in its folder; packet
//! CITE-1, ONE_MIND.md §8.4.87), whether or not its work was accepted:
//!
//! - **sourced-statement**: a statement the run cited with `cite`
//!   ([`om_cite::papers`]). The library is asked again here, from the
//!   arguments the stored reply holds, and must give the answer the chain
//!   holds. The statement is an atom only when a judge's run
//!   (`RUN/judge/run`, [`om_cite::judge`]), on a model of another name, said
//!   that the quote supports it. The verdicts are read from that run's own
//!   chain, replayed like any run's. A statement with no verdict, and every
//!   statement of a run with no judge, is named in the receipt and is no
//!   atom.
//!
//! Such a run's receipt is `om-enrol 2`. It names the model the run asked,
//! the library's manifest, the judge's run and model, and for each cited
//! statement its turn, the digests of that turn's request and reply, the
//! text, the quote's bytes and the verdict. A run without a library keeps
//! the receipt `om-enrol 1`, byte for byte.
//!
//! What the two checks leave open is stated, not hidden. `cite` holds the
//! quote to the text and the statement's numbers to the quote; whether the
//! words follow is the judge's verdict, and a judge is a model: its verdict
//! is a second reading, not a proof. "Another model" is a rule on the two
//! recorded names; that the two are of different families is recorded in
//! the roster of the campaign, not checked here.
//!
//! `om-loop mind cite-check --atoms DIR --papers DIR` puts every sourced
//! statement of an exported mind to the library again, with no run.
//!
//! The atoms and the receipt are functions of the run folder and the
//! acceptance record alone, and for a run with a library of that library
//! and of the judge's run inside the run folder: a second enrolment writes
//! the same bytes.

use crate::handback::HANDBACK;
use crate::{meter, shell};
use om_cite::judge;
use om_cite::papers::{self, Citation, Library};
use om_harness::ir::harness::{Digest32, Dispatch, Ended, ToolId};
use om_harness::ir::harness_loop::{
    ArgValue, AttemptBody, CallArgs, Disposition, EntryKind, GateResult, LoopOutcome, LoopPlan,
    ModelReply, ToolTarget,
};
use om_harness::{replay_loop, sha256, DeliverableStore, DirStore, LoopLog};
use om_mind::place::{self, Place};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str =
    "usage: om-loop mind enrol --run-dir DIR [--accept FILE] --out DIR [--dir MIND]";

/// The kinds of text atom: three from a run's own work, and the statement a
/// run cited from its paper library (packet CITE-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    VerifiedResult,
    Invariant,
    FailureWithReason,
    SourcedStatement,
}

impl Kind {
    pub const ALL: [Kind; 4] = [
        Kind::VerifiedResult,
        Kind::Invariant,
        Kind::FailureWithReason,
        Kind::SourcedStatement,
    ];
    /// The kinds a run's own work gives: the kinds an `om-enrol 1` receipt
    /// counts.
    pub const WORK: [Kind; 3] = [
        Kind::VerifiedResult,
        Kind::Invariant,
        Kind::FailureWithReason,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Kind::VerifiedResult => "verified-result",
            Kind::Invariant => "invariant",
            Kind::FailureWithReason => "failure-with-reason",
            Kind::SourcedStatement => "sourced-statement",
        }
    }
}

/// One atom's payload, the turns of the chain it was read from, and what
/// places it in the mind ([`om_mind::place`]). The place is in neither the
/// payload nor the receipt: an atom's id does not say where it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextAtom {
    pub kind: Kind,
    pub payload: Vec<u8>,
    pub turns: Vec<u32>,
    pub place: Place,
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

/// What a run's own work gave: its atoms, and the receipt's lines on how the
/// run was accepted and what was left out.
struct Work {
    atoms: Vec<TextAtom>,
    lines: String,
}

/// A receipt's last lines: each atom, the count of each kind, the total.
fn close_receipt(text: &mut String, atoms: &[TextAtom], kinds: &[Kind]) {
    for a in atoms {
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
    for k in kinds {
        let n = atoms.iter().filter(|a| a.kind == *k).count();
        let _ = writeln!(text, "count {} {n}", k.name());
    }
    let _ = writeln!(text, "minted {}", atoms.len());
}

/// The receipt of a run with no paper library: `om-enrol 1`, whose bytes are
/// those of before packet CITE-1.
fn receipt_1(run: Digest32, plan: &LoopPlan, work: Work) -> Enrolment {
    let mut text = String::from("om-enrol 1\n");
    let _ = writeln!(text, "run {run}\nplan {}", sha256(&plan.encode()));
    text.push_str(&work.lines);
    close_receipt(&mut text, &work.atoms, &Kind::WORK);
    Enrolment {
        run,
        atoms: work.atoms,
        receipt: text.into_bytes(),
    }
}

/// Derives the work atoms of one closed, replayed chain. `accept` is the
/// outside acceptance record's bytes.
fn derive<S: DeliverableStore>(
    plan: &LoopPlan,
    log: &LoopLog,
    store: &S,
    accept: Option<&[u8]>,
) -> Result<Work, Refusal> {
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
    // An atom of the run's work is placed by the first turn it was read
    // from, among the turns up to and with the finish.
    let placed = |turns: &[u32]| Place::Run {
        turn: turns.iter().min().map_or(0, |t| u64::from(*t)),
        of: u64::from(turn) + 1,
    };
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
        place: placed(&[turn]),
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
                let turns: Vec<u32> = passed.iter().map(|i| s.calls[*i].turn).collect();
                atoms.push(TextAtom {
                    kind: Kind::Invariant,
                    payload: payload(
                        Kind::Invariant,
                        &[("check", check.as_bytes()), ("script", script.as_bytes())],
                    ),
                    place: placed(&turns),
                    turns,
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
                place: placed(&[c.turn, to]),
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
            place: placed(&[a.turn, b.turn]),
        });
    }

    let mut text = String::new();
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
    Ok(Work { atoms, lines: text })
}

/// One call of a tool that an executor took, with the arguments the stored
/// reply holds for it.
struct Taken {
    turn: u32,
    /// The digests the chain holds of the turn's request and reply.
    request: Digest32,
    reply: Digest32,
    ended: Ended,
    output: Digest32,
    values: Vec<(Vec<u8>, ArgValue)>,
}

/// The calls of `tool` that the executor `executor` took, in the chain's
/// order. The arguments are the stored reply's, held to the digest the chain
/// has of the bytes the executor was sent.
fn taken<S: DeliverableStore>(
    log: &LoopLog,
    store: &S,
    executor: Digest32,
    tool: &ToolId,
) -> Result<Vec<Taken>, String> {
    let mut out = Vec::new();
    for entry in log.entries() {
        let EntryKind::Turn(turn) = &entry.body().kind else {
            continue;
        };
        let Some(record) = &turn.reply else { continue };
        let mut reply: Option<ModelReply> = None;
        for (i, call) in turn.calls.iter().enumerate() {
            let Disposition::Ran {
                dispatch: Dispatch::Tool { tool: t, args, .. },
                executor: e,
                ended,
                output,
                ..
            } = &call.disposition
            else {
                continue;
            };
            if t != tool || *e != executor {
                continue;
            }
            if reply.is_none() {
                let bytes = load(store, &record.digest, "reply")?;
                reply = Some(ModelReply::decode(&bytes).map_err(|e| e.to_string())?);
            }
            let asked = reply
                .as_ref()
                .and_then(|r| r.calls.get(i))
                .filter(|c| sha256(&c.call.id) == call.id);
            let Some(CallArgs::Parsed { values, forward }) = asked.map(|c| &c.args) else {
                return Err(format!(
                    "turn {} call {i}: the stored reply does not hold this call's arguments",
                    turn.turn
                ));
            };
            if sha256(forward) != *args {
                return Err(format!(
                    "turn {} call {i}: the stored reply's arguments are not the bytes the executor was sent",
                    turn.turn
                ));
            }
            out.push(Taken {
                turn: turn.turn,
                request: turn.request,
                reply: record.digest,
                ended: *ended,
                output: *output,
                values: values.clone(),
            });
        }
    }
    Ok(out)
}

fn value<'a>(values: &'a [(Vec<u8>, ArgValue)], name: &str) -> Option<&'a ArgValue> {
    values
        .iter()
        .find(|(n, _)| n == name.as_bytes())
        .map(|(_, v)| v)
}

fn text_of<'a>(values: &'a [(Vec<u8>, ArgValue)], name: &str) -> Option<&'a str> {
    match value(values, name)? {
        ArgValue::Str(s) => std::str::from_utf8(s).ok(),
        _ => None,
    }
}

/// One statement a run's library let through (packet CITE-1), checked again
/// against the library as it stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cited {
    pub turn: u32,
    /// The digests the chain holds of the turn's request and reply.
    pub request: Digest32,
    pub reply: Digest32,
    pub statement: String,
    pub quote: String,
    pub citation: Citation,
    /// The length in bytes of the text the quote stands in: with the
    /// citation's start and end it places the statement's atom.
    pub text_bytes: u64,
}

struct Citations {
    accepted: Vec<Cited>,
    /// `cite` calls the library refused, or that did not return.
    refused: usize,
    /// Accepted calls that repeat an earlier one's text, quote and statement.
    repeated: usize,
}

/// The `cite` calls of a run. Each one the run recorded as accepted is put
/// to the library again, from the arguments the stored reply holds, and must
/// give the answer the chain holds: a library that changed, or a chain whose
/// answer is not the library's, gives a fault and no atom.
fn citations<S: DeliverableStore>(
    lib: &Library,
    plan: &LoopPlan,
    log: &LoopLog,
    store: &S,
) -> Result<Citations, String> {
    let executor = papers::executor_identity(lib)?;
    let tool = papers::cite_tool();
    if plan
        .parts()
        .capabilities
        .find(&tool)
        .map(|(_, g)| g.executor)
        != Some(executor)
    {
        return Err(format!(
            "the run names the library with the manifest {}, and its plan does not grant `{}` to that library's executor",
            lib.manifest(),
            papers::CITE
        ));
    }
    let mut out = Citations {
        accepted: Vec::new(),
        refused: 0,
        repeated: 0,
    };
    for call in taken(log, store, executor, &tool)? {
        if call.ended != Ended::ToolReturned {
            out.refused += 1;
            continue;
        }
        let at = format!("turn {}: the citation the run recorded", call.turn);
        let (Some(paper), Some(quote), Some(statement)) = (
            text_of(&call.values, "paper"),
            text_of(&call.values, "quote"),
            text_of(&call.values, "statement"),
        ) else {
            return Err(format!("{at} lacks an argument"));
        };
        let citation = papers::cite(lib, paper, quote, statement)
            .map_err(|why| format!("{at} is refused by the library as it stands ({why})"))?;
        if sha256(citation.line().as_bytes()) != call.output {
            return Err(format!("{at} does not check to the answer the chain holds"));
        }
        if out
            .accepted
            .iter()
            .any(|c| c.citation == citation && c.statement == statement)
        {
            out.repeated += 1;
            continue;
        }
        let text_bytes = lib.text(&citation.text).map(|t| t.bytes).ok_or_else(|| {
            format!(
                "{at} names a text the library does not list (text={})",
                citation.text
            )
        })?;
        out.accepted.push(Cited {
            turn: call.turn,
            request: call.request,
            reply: call.reply,
            statement: statement.to_string(),
            quote: quote.to_string(),
            citation,
            text_bytes,
        });
    }
    Ok(out)
}

/// The atom of one cited statement: what was said, the words it rests on,
/// and where those words stand, so the atom can be checked against the
/// library with nothing else at hand (`om-loop mind cite-check`).
fn sourced(c: &Cited) -> TextAtom {
    let digest = c.citation.sha256.to_string();
    let span = format!("{}-{}", c.citation.start, c.citation.end);
    TextAtom {
        kind: Kind::SourcedStatement,
        payload: payload(
            Kind::SourcedStatement,
            &[
                ("statement", c.statement.as_bytes()),
                ("quote", c.quote.as_bytes()),
                ("text", c.citation.text.as_bytes()),
                ("sha256", digest.as_bytes()),
                ("bytes", span.as_bytes()),
                ("licence", c.citation.licence.as_bytes()),
                ("url", c.citation.url.as_bytes()),
            ],
        ),
        turns: vec![c.turn],
        place: Place::Text {
            id: c.citation.text.clone(),
            start: c.citation.start,
            end: c.citation.end,
            of: c.text_bytes,
        },
    }
}

fn items_of(cited: &[Cited]) -> Vec<judge::Item> {
    cited
        .iter()
        .map(|c| judge::Item {
            statement: c.statement.clone(),
            quote: c.quote.clone(),
        })
        .collect()
}

/// The model a run asked: the name `om-loop` wrote beside the chain, held
/// to the identity the chain opens with.
fn model_of(run_dir: &Path, log: &LoopLog) -> Result<Option<(Digest32, String)>, String> {
    let Some((identity, name)) = meter::read_model_name(run_dir)? else {
        return Ok(None);
    };
    let opened = log.entries().iter().find_map(|e| match &e.body().kind {
        EntryKind::Open { model, .. } => Some(*model),
        _ => None,
    });
    if opened != Some(identity) {
        return Err(format!(
            "{}/model.name names a model the run's chain does not open with (named={identity})",
            run_dir.display()
        ));
    }
    Ok(Some((identity, name)))
}

/// What a run's judge decided.
struct Judging {
    /// The judge run's head, its plan's digest and its model.
    run: Digest32,
    plan: Digest32,
    model: (Digest32, String),
    /// The verdicts it gave, by the item's number from 1.
    verdicts: BTreeMap<u32, bool>,
}

/// Reads the judge's run on `cited`, when the run folder holds one
/// (`RUN/judge/run`, [`om_cite::judge`]). The judge's chain is checked and
/// replayed like any run's. Its verdicts count only when its plan grants
/// `verdict` over exactly these statements and quotes, its task is the
/// judge's task for them, and its model does not have the first run's name.
fn judging(
    run_dir: &Path,
    cited: &[Cited],
    teacher: Option<&(Digest32, String)>,
) -> Result<Option<Judging>, String> {
    let dir = run_dir.join(judge::DIR_JUDGE).join(judge::DIR_RUN);
    if std::fs::symlink_metadata(&dir).is_err() {
        return Ok(None);
    }
    let fault = |why: String| format!("the judge's run: {why} (dir={})", dir.display());
    let items = items_of(cited);
    let bytes = judge::encode(&items)?;
    let (plan, log, store) = replayed(&dir).map_err(|r| fault(r.to_string()))?;
    let executor = judge::executor_identity(&bytes).map_err(fault)?;
    let tool = judge::verdict_tool();
    if plan
        .parts()
        .capabilities
        .find(&tool)
        .map(|(_, g)| g.executor)
        != Some(executor)
    {
        return Err(fault(
            "its plan does not grant `verdict` over this run's statements and quotes".into(),
        ));
    }
    if plan.parts().task != judge::task(&items) {
        return Err(fault(
            "its task is not the judge's task for this run's statements and quotes".into(),
        ));
    }
    let model = model_of(&dir, &log)
        .map_err(fault)?
        .ok_or_else(|| fault("it has no model.name".into()))?;
    if teacher.is_some_and(|t| t.1 == model.1) {
        return Err(fault(format!(
            "its model has the first run's name ({}); a statement is judged by another model",
            model.1
        )));
    }
    let mut verdicts = BTreeMap::new();
    for call in taken(&log, &store, executor, &tool).map_err(fault)? {
        if call.ended != Ended::ToolReturned {
            continue;
        }
        let (Some(ArgValue::Int(item)), Some(ArgValue::Bool(supported))) = (
            value(&call.values, "item"),
            value(&call.values, "supported"),
        ) else {
            return Err(fault(format!(
                "turn {}: a verdict lacks an argument",
                call.turn
            )));
        };
        let item = u32::try_from(*item).map_err(|_| {
            fault(format!(
                "turn {}: a verdict's item is out of range",
                call.turn
            ))
        })?;
        if sha256(judge::answer(item, *supported).as_bytes()) != call.output {
            return Err(fault(format!(
                "turn {}: a verdict does not check to the answer the chain holds",
                call.turn
            )));
        }
        if verdicts.insert(item, *supported).is_some() {
            return Err(fault(format!("two verdicts stand for item {item}")));
        }
    }
    Ok(Some(Judging {
        run: log.head(),
        plan: sha256(&plan.encode()),
        model,
        verdicts,
    }))
}

/// The enrolment of a run with a paper library (packet CITE-1): the receipt
/// `om-enrol 2`. A statement is an atom only when the library accepts its
/// citation again and the judge's run says the quote supports it; one with
/// no verdict, or with no judge, is named in the receipt and is no atom.
/// The citations need no accepted finish: where the words came from and
/// whether they support the statement are checked here, each on its own.
/// The run's own work is enrolled as without a library, and a run whose
/// work is not knowledge still gives its supported statements.
fn enrol_2<S: DeliverableStore>(
    run_dir: &Path,
    lib: &Library,
    plan: &LoopPlan,
    log: &LoopLog,
    store: &S,
    accept: Option<&[u8]>,
) -> Result<Enrolment, Refusal> {
    let run = log.head();
    let teacher = model_of(run_dir, log)?;
    let cited = citations(lib, plan, log, store)?;
    let judging = judging(run_dir, &cited.accepted, teacher.as_ref())?;
    let work = match derive(plan, log, store, accept) {
        Ok(work) => Ok(work),
        Err(Refusal::NotKnowledge(why)) => Err(why),
        Err(fault) => return Err(fault),
    };
    let mut text = String::from("om-enrol 2\n");
    let _ = writeln!(text, "run {run}\nplan {}", sha256(&plan.encode()));
    let _ = match &teacher {
        Some((identity, name)) => writeln!(text, "teacher {identity} {name}"),
        None => writeln!(text, "teacher unnamed"),
    };
    let _ = writeln!(text, "papers {}", lib.manifest());
    let _ = writeln!(
        text,
        "citations accepted {} refused {} repeated {}",
        cited.accepted.len(),
        cited.refused,
        cited.repeated
    );
    let _ = match &judging {
        Some(j) => writeln!(
            text,
            "judge run {} plan {} model {} {}",
            j.run, j.plan, j.model.0, j.model.1
        ),
        None => writeln!(text, "judge none"),
    };
    let mut statements = Vec::new();
    let (mut yes, mut no) = (0usize, 0usize);
    for (i, c) in cited.accepted.iter().enumerate() {
        let item = i as u32 + 1;
        let verdict = judging
            .as_ref()
            .and_then(|j| j.verdicts.get(&item).copied());
        let atom = sourced(c);
        let word = match verdict {
            Some(true) => "supported",
            Some(false) => "unsupported",
            None => "none",
        };
        let _ = writeln!(
            text,
            "cited {item} turn {} request {} reply {} text {} sha256 {} bytes {}-{} verdict {word} atom {}",
            c.turn,
            c.request,
            c.reply,
            c.citation.text,
            c.citation.sha256,
            c.citation.start,
            c.citation.end,
            sha256(&atom.payload)
        );
        match verdict {
            Some(true) => {
                yes += 1;
                statements.push(atom);
            }
            Some(false) => no += 1,
            None => {}
        }
    }
    let _ = writeln!(
        text,
        "verdicts supported {yes} unsupported {no} none {}",
        cited.accepted.len() - yes - no
    );
    let mut atoms = match work {
        Ok(work) => {
            text.push_str("work accepted\n");
            text.push_str(&work.lines);
            work.atoms
        }
        Err(why) => {
            let _ = writeln!(text, "work none: {}", why.replace('\n', " "));
            Vec::new()
        }
    };
    atoms.extend(statements);
    close_receipt(&mut text, &atoms, &Kind::ALL);
    Ok(Enrolment {
        run,
        atoms,
        receipt: text.into_bytes(),
    })
}

/// The statements and quotes of a run for its judge, in the run's order:
/// none for a run with no library, or none of whose citations its library
/// let through.
pub fn judge_items(run_dir: &Path) -> Result<Vec<judge::Item>, String> {
    let (plan, log, store) = replayed(run_dir).map_err(|r| r.to_string())?;
    let Some(lib) = papers::open_for_run(run_dir)? else {
        return Ok(Vec::new());
    };
    Ok(items_of(&citations(&lib, &plan, &log, &store)?.accepted))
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
    match papers::open_for_run(run_dir)? {
        None => Ok(receipt_1(
            log.head(),
            &plan,
            derive(&plan, &log, &store, accept)?,
        )),
        Some(lib) => enrol_2(run_dir, &lib, &plan, &log, &store, accept),
    }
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
/// with a mind folder, mints them there, each at the address its place gives
/// it ([`om_mind::place`], rule `om-place 1`). An atom the rule cannot place
/// stops the enrolment before anything is written.
fn write_and_mint(e: &Enrolment, out: &Path, mind: Option<PathBuf>) -> Result<Vec<String>, String> {
    let addresses = e
        .atoms
        .iter()
        .map(|a| place::address(&e.run, &a.place))
        .collect::<Result<Vec<_>, _>>()?;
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
    // A run with a library can give a receipt and no atom: nothing is minted.
    if let Some(dir) = mind.filter(|_| !e.atoms.is_empty()) {
        lines.extend(om_mind::command::run(
            "mint",
            &om_mind::command::Args {
                dir: Some(dir),
                run: Some(e.run),
                receipt: Some(receipt),
                class: Some(om_mind::AtomClass::Text),
                trajectory: true,
                files,
                addresses,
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
/// A run with a paper library (packet CITE-1) always writes `RUN/enrol/`
/// with its receipt, which names every cited statement; what is minted is
/// the statements its judge supported and, when its work was accepted, the
/// work's atoms. With no atom nothing is minted.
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

/// One field of a payload read back: its name and its value.
type Field<'a> = (&'a str, &'a [u8]);

/// A payload read back: its kind's name and its fields, in order. `None`
/// for bytes that are not a payload of [`payload`]'s form.
fn fields(bytes: &[u8]) -> Option<(&str, Vec<Field<'_>>)> {
    let line = |at: usize| {
        let end = at + bytes.get(at..)?.iter().position(|b| *b == b'\n')?;
        Some((std::str::from_utf8(&bytes[at..end]).ok()?, end + 1))
    };
    let (head, mut at) = line(0)?;
    let kind = head.strip_prefix("om-atom 1 ")?;
    let mut out = Vec::new();
    while at < bytes.len() {
        let (field, body) = line(at)?;
        let (name, len) = field.strip_prefix("field ")?.split_once(' ')?;
        let end = body.checked_add(len.parse::<usize>().ok()?)?;
        if bytes.get(end) != Some(&b'\n') {
            return None;
        }
        out.push((name, &bytes[body..end]));
        at = end + 1;
    }
    Some((kind, out))
}

/// Puts one stored sourced statement to the library again: the quote must
/// stand in the text the atom names, at the bytes it names, and the
/// statement's numbers must stand in the quote.
fn recheck(lib: &Library, fields: &[Field<'_>]) -> Result<(), String> {
    let get = |name: &str| {
        fields
            .iter()
            .find(|(n, _)| *n == name)
            .and_then(|(_, v)| std::str::from_utf8(v).ok())
            .ok_or_else(|| format!("the atom has no field `{name}`"))
    };
    let cited = papers::cite(lib, get("text")?, get("quote")?, get("statement")?)?;
    let stands = [
        ("sha256", cited.sha256.to_string()),
        ("bytes", format!("{}-{}", cited.start, cited.end)),
        ("licence", cited.licence),
        ("url", cited.url),
    ];
    for (name, now) in stands {
        let held = get(name)?;
        if held != now {
            return Err(format!(
                "the atom's `{name}` is {held}, and the library gives {now}"
            ));
        }
    }
    Ok(())
}

const CITE_CHECK_USAGE: &str = "usage: om-loop mind cite-check --atoms DIR --papers DIR";

/// `om-loop mind cite-check --atoms DIR --papers DIR` (packet CITE-1): every
/// sourced statement a mind holds, put to the paper library again with no
/// run and no model. `--atoms` is the folder `om-loop mind export` wrote:
/// each file is held to the payload digest its line of `atoms.txt` names,
/// so a file changed since the export is a fault. The lines say how many
/// atoms were read, how many are sourced statements, and how many of those
/// still stand; one that does not is named with the reason. Atoms of the
/// other kinds are counted and not judged here.
pub fn cite_check(atoms: &Path, lib: &Library) -> Result<(Vec<String>, usize), String> {
    lib.check_all()?;
    let listed = read(&atoms.join("atoms.txt"))?;
    let listed = String::from_utf8(listed).map_err(|_| "atoms.txt is not UTF-8".to_string())?;
    let (mut read_n, mut sourced, mut failed) = (0usize, 0usize, Vec::new());
    for l in listed.lines() {
        let words: Vec<&str> = l.split(' ').collect();
        let ["atom", id, "run", _, "receipt", _, "payload", digest, len] = words[..] else {
            return Err(format!("atoms.txt: not an atom's line: {l:?}"));
        };
        let file = atoms.join(format!("{id}.txt"));
        let bytes = read(&file)?;
        if sha256(&bytes).to_string() != digest || bytes.len().to_string() != len {
            return Err(format!(
                "the file is not the payload atoms.txt names (file={})",
                file.display()
            ));
        }
        read_n += 1;
        let Some((kind, fields)) = fields(&bytes) else {
            continue;
        };
        if kind != Kind::SourcedStatement.name() {
            continue;
        }
        sourced += 1;
        if let Err(why) = recheck(lib, &fields) {
            failed.push(format!("failed atom {id}: {why}"));
        }
    }
    let mut lines = vec![
        format!("library {}", lib.manifest()),
        format!("atoms {read_n} sourced {sourced}"),
        format!("stand {}", sourced - failed.len()),
        format!("failed {}", failed.len()),
    ];
    let n = failed.len();
    lines.extend(failed);
    Ok((lines, n))
}

/// `om-loop mind cite-check ...`: status 1 when a statement no longer
/// stands, or on any fault.
pub fn cite_check_command(rest: &[String]) -> ExitCode {
    let checked = || -> Result<(Vec<String>, usize), String> {
        let (mut atoms, mut lib) = (None, None);
        let mut it = rest.iter();
        while let Some(flag) = it.next() {
            let slot = match flag.as_str() {
                "--atoms" => &mut atoms,
                "--papers" => &mut lib,
                _ => return Err(CITE_CHECK_USAGE.to_string()),
            };
            let value = it.next().ok_or(CITE_CHECK_USAGE)?;
            if slot.replace(PathBuf::from(value)).is_some() {
                return Err(format!("{flag} is given twice"));
            }
        }
        let (Some(atoms), Some(lib)) = (atoms, lib) else {
            return Err(CITE_CHECK_USAGE.to_string());
        };
        cite_check(&atoms, &Library::open(&lib)?)
    };
    match checked() {
        Ok((lines, failed)) => {
            for l in lines {
                println!("{l}");
            }
            ExitCode::from(u8::from(failed > 0))
        }
        Err(why) => {
            eprintln!("om-loop mind cite-check: {why}");
            ExitCode::from(1)
        }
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
