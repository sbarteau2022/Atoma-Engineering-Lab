//! The lead's board: the master situation report, the packages it gave out,
//! and the audit's findings. What a package may do next is decided here.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-27).
//! No source file is carried. The rules are the owner's of 2026-12-25
//! (ONE_MIND.md section 8.4.71): the orchestrator writes the master report; a
//! given is certified or derived again, never assumed; a subagent hands its
//! package to the orchestrator alone; only the orchestrator puts a package
//! in the real folder, one at a time. And of 2026-12-27: every package is
//! signed by the seats named for it before the orchestrator gets it, and the
//! auditor and QA sign the whole after the last one is in.
//!
//! A package goes Working, Submitted (its fixed check passed in its own
//! workspace), Certified (every seat named for it signed the same files) and
//! Integrated. It leaves that line as Unfinished (it gave up, was stopped or
//! ran out) or Returned (a seat or the integration found a fault), and goes
//! back to Working in its next round.
//!
//! Every change is also a line of `board.jsonl` in the task's record.

use crate::givens::{Claim, Given, Reading, Standing};
use crate::meter::Allocation;
use om_json::Node;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Something the result must meet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Requirement {
    pub id: String,
    pub text: String,
    pub check: String,
}

/// Two sources that disagree, and which one governs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conflict {
    pub about: String,
    pub governs: String,
    pub superseded: String,
    pub because: String,
}

/// A lead's disposition records accountability, never certification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LimitReview {
    pub key: String,
    pub status: String,
    pub requirement: String,
    pub because: String,
}

/// A claim about the actual delivery. Re-read at every preflight and finish.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Evidence {
    pub requirement: String,
    pub target: String,
    pub quote: String,
    pub given: String,
    pub rule: String,
    pub status: String,
}

impl Evidence {
    pub fn dependencies(&self) -> Vec<String> {
        let mut names = crate::quantity::dependencies(&format!("value <- {}", self.rule));
        if !self.given.is_empty() && !names.contains(&self.given) {
            names.push(self.given.clone());
        }
        names
    }

    pub fn render(&self) -> String {
        format!(
            "{} [{}] {} {:?} given={} rule={}",
            self.requirement, self.status, self.target, self.quote, self.given, self.rule
        )
    }
}

/// The master situation report.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sitrep {
    pub objective: String,
    pub environment: String,
    pub givens: Vec<Given>,
    pub requirements: Vec<Requirement>,
    pub evidence: Vec<Evidence>,
    pub limit_reviews: Vec<LimitReview>,
    pub conflicts: Vec<Conflict>,
    pub decisions: Vec<String>,
    pub open: Vec<String>,
    pub failed: Vec<String>,
}

fn text(node: &Node, key: &str, of: &str) -> Result<String, String> {
    node.get(key)
        .and_then(|m| m.value.as_str())
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("{of} has no {key}"))
}

fn list<'n>(node: &'n Node, key: &str) -> &'n [Node] {
    node.get(key)
        .and_then(|m| m.value.as_array())
        .unwrap_or(&[])
}

/// The texts of a list, the empty ones left out.
pub fn texts(node: &Node, key: &str) -> Vec<String> {
    list(node, key)
        .iter()
        .filter_map(|n| n.as_str())
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

fn unique<'a>(names: impl Iterator<Item = &'a str>, of: &str) -> Result<(), String> {
    let mut seen = Vec::new();
    for name in names {
        if seen.contains(&name) {
            return Err(format!("two {of} are named {name:?}"));
        }
        seen.push(name);
    }
    Ok(())
}

impl Sitrep {
    /// Reads the arguments of a `sitrep` call. A given with no source is
    /// refused: it would be an assumption that reads as a fact. One with a
    /// source is a claim until [`crate::certify`] has certified it.
    /// Every fault is named in one answer: a report is a long call, and one
    /// fault at a time costs the lead one of them each.
    pub fn read(args: &Node) -> Result<Sitrep, String> {
        let mut faults: Vec<String> = Vec::new();
        if list(args, "requirements").is_empty() {
            faults.push("the report names no requirement: enter each result or file the task asks for as one, with how it is checked".to_string());
        }
        if texts(args, "open").is_empty() && list(args, "givens").is_empty() {
            faults.push("the report names no given: enter every value the work rests on with its source, those that a revision or memo changed above all; the brigade sees only what stands here. If the task has none, say so in open.".to_string());
        }
        let mut take = |node: &Node, key: &str, of: &str| {
            text(node, key, of).unwrap_or_else(|why| {
                faults.push(why);
                String::new()
            })
        };
        let mut report = Sitrep {
            objective: take(args, "objective", "the report"),
            environment: take(args, "environment", "the report"),
            givens: Vec::new(),
            requirements: list(args, "requirements")
                .iter()
                .map(|r| {
                    let id = take(r, "id", "a requirement");
                    let of = format!("the requirement {id:?}");
                    Requirement {
                        text: take(r, "text", &of),
                        check: take(r, "check", &of),
                        id,
                    }
                })
                .collect(),
            evidence: list(args, "evidence")
                .iter()
                .map(|m| {
                    let optional = |k| {
                        m.get(k)
                            .and_then(|x| x.value.as_str())
                            .unwrap_or_default()
                            .trim()
                            .to_string()
                    };
                    Evidence {
                        requirement: take(m, "requirement", "evidence"),
                        target: take(m, "target", "evidence"),
                        quote: take(m, "quote", "evidence"),
                        status: take(m, "status", "evidence"),
                        given: optional("given"),
                        rule: optional("rule"),
                    }
                })
                .collect(),
            limit_reviews: list(args, "limit_reviews")
                .iter()
                .map(|item| LimitReview {
                    key: take(item, "key", "limit review"),
                    status: take(item, "status", "limit review"),
                    requirement: item
                        .get("requirement")
                        .and_then(|m| m.value.as_str())
                        .unwrap_or_default()
                        .trim()
                        .to_string(),
                    because: take(item, "because", "limit review"),
                })
                .collect(),
            conflicts: list(args, "conflicts")
                .iter()
                .map(|c| {
                    let about = take(c, "about", "a conflict");
                    let of = format!("the conflict about {about:?}");
                    Conflict {
                        governs: take(c, "governs", &of),
                        superseded: take(c, "superseded", &of),
                        because: take(c, "because", &of),
                        about,
                    }
                })
                .collect(),
            decisions: texts(args, "decisions"),
            open: texts(args, "open"),
            failed: texts(args, "failed"),
        };
        for given in list(args, "givens") {
            match Given::read(given) {
                Ok(given) => report.givens.push(given),
                Err(why) => faults.push(why),
            }
        }
        let names = report.givens.iter().map(|g| g.name.as_str());
        faults.extend(unique(names, "givens").err());
        let ids = report.requirements.iter().map(|r| r.id.as_str());
        faults.extend(unique(ids, "requirements").err());
        faults.extend(
            unique(
                report.limit_reviews.iter().map(|r| r.key.as_str()),
                "limit reviews",
            )
            .err(),
        );
        for item in &report.evidence {
            if !report.requirements.iter().any(|r| r.id == item.requirement)
                || !matches!(item.status.as_str(), "met" | "unmet" | "open")
            {
                faults.push(format!(
                    "Evidence needs an existing requirement and met/unmet/open: {}",
                    item.requirement
                ));
            }
            for name in item.dependencies() {
                if !report.givens.iter().any(|g| g.name == name) {
                    faults.push(format!("{} cites unknown given {name}", item.requirement));
                }
            }
            if !item.rule.is_empty() && !crate::quantity::valid_rule(&item.rule) {
                faults.push(format!(
                    "{} needs a rule like load <= $capacity A",
                    item.requirement
                ));
            }
        }
        for c in &report.conflicts {
            if c.governs.eq_ignore_ascii_case(&c.superseded) {
                faults.push(format!(
                    "{} names the same governing and superseded evidence",
                    c.about
                ));
            }
        }
        for review in &report.limit_reviews {
            let valid = match review.status.as_str() {
                "linked" => report
                    .requirements
                    .iter()
                    .any(|r| r.id == review.requirement),
                "excluded" | "open" => review.requirement.is_empty(),
                _ => false,
            };
            if !valid {
                faults.push(format!(
                    "{} needs linked with an existing requirement id, or excluded/open without one",
                    review.key
                ));
            }
        }
        if faults.is_empty() {
            Ok(report)
        } else {
            Err(faults.join("\n"))
        }
    }

    fn render(&self) -> String {
        let mut out = format!(
            "Objective: {}\nEnvironment: {}\n",
            self.objective, self.environment
        );
        out.push_str("Givens:\n");
        for g in &self.givens {
            let _ = writeln!(out, "- {}", g.render());
        }
        out.push_str("Requirements:\n");
        for r in &self.requirements {
            let _ = writeln!(out, "- {}: {} (checked by: {})", r.id, r.text, r.check);
        }
        for e in &self.evidence {
            let _ = writeln!(out, "Delivery claim {}", e.render());
        }
        for r in &self.limit_reviews {
            let _ = writeln!(
                out,
                "Limit review {} {} {} ({})",
                r.key, r.status, r.requirement, r.because
            );
        }
        if !self.conflicts.is_empty() {
            out.push_str("Sources that disagree:\n");
        }
        for c in &self.conflicts {
            let _ = writeln!(
                out,
                "- {}: {} governs, not {}, because {}",
                c.about, c.governs, c.superseded, c.because
            );
        }
        for (title, lines) in [
            ("Decisions", &self.decisions),
            ("Open questions", &self.open),
            ("Approaches that failed", &self.failed),
        ] {
            if !lines.is_empty() {
                let _ = writeln!(out, "{title}:");
            }
            for line in lines {
                let _ = writeln!(out, "- {line}");
            }
        }
        out
    }
}

/// The scope of the signatures on the whole result.
pub const RESULT: &str = "result";
/// The name the lead has on the board.
pub const LEAD: &str = "lead";

/// Who signs work off. None of them wrote it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Seat {
    Auditor,
    Qa,
    Security,
    Staff,
}

impl Seat {
    pub const ALL: [Seat; 4] = [Seat::Auditor, Seat::Qa, Seat::Security, Seat::Staff];

    /// Its name in a tool's arguments and in the record.
    pub fn word(self) -> &'static str {
        match self {
            Seat::Auditor => "adversarial_auditor",
            Seat::Qa => "qa_engineer",
            Seat::Security => "security_compliance",
            Seat::Staff => "staff_engineer",
        }
    }

    pub fn of(word: &str) -> Option<Seat> {
        Seat::ALL.into_iter().find(|s| s.word() == word)
    }

    /// What stands before a package's name in the name of its signer.
    pub fn prefix(self) -> &'static str {
        match self {
            Seat::Auditor => "auditor",
            Seat::Qa => "qa",
            Seat::Security => "security",
            Seat::Staff => "staff",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum State {
    Working,
    /// Its check passed in its workspace on the files whose digests these are.
    Submitted(String),
    /// Why it has nothing to hand in.
    Unfinished(String),
    /// What was found wrong with it.
    Returned(Vec<String>),
    /// Every seat signed the files whose digests these are.
    Certified(String),
    Integrated(String),
}

impl State {
    pub fn word(&self) -> &'static str {
        match self {
            State::Working => "working",
            State::Submitted(_) => "submitted",
            State::Unfinished(_) => "unfinished",
            State::Returned(_) => "returned",
            State::Certified(_) => "certified",
            State::Integrated(_) => "integrated",
        }
    }
}

/// A package as the lead gave it out. Paths are absolute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Package {
    pub role: String,
    /// What to do, in the lead's words.
    pub task: String,
    /// The only paths it may write.
    pub owns: Vec<String>,
    /// The inputs it rests on.
    pub reads: Vec<String>,
    /// Names of givens, ids of requirements and names of packages before it.
    pub givens: Vec<String>,
    pub requirements: Vec<String>,
    pub needs: Vec<String>,
    /// What the signers must find true, besides the check.
    pub gates: Vec<String>,
    /// Kind of case, and what to do.
    pub edges: Vec<(String, String)>,
    pub check: String,
    /// Who must sign it.
    pub seats: Vec<Seat>,
    /// Why the auditor or QA is not among them.
    pub excused: String,
    /// Whether it may use the task's own applications.
    pub apps: bool,
    /// What each agent on it may use.
    pub allocation: Allocation,
    /// 1 for the first try; every handing back starts the next.
    pub round: u32,
    pub state: State,
}

/// What a seat filed on the files whose digests are `sums`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Filed {
    pub sums: String,
    pub findings: Vec<Finding>,
}

impl Filed {
    pub fn revoked(&self) -> bool {
        self.sums.starts_with("void:")
    }
}

/// A fault a signer found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub id: String,
    pub severity: String,
    pub place: String,
    pub what: String,
    pub evidence: String,
    pub open: bool,
}

impl Finding {
    /// Whether the task may not end over it.
    pub fn blocks(&self) -> bool {
        self.open && self.severity != "minor"
    }

    pub fn render(&self) -> String {
        format!(
            "{} [{}, {}] {}: {} Evidence: {}",
            self.id,
            self.severity,
            if self.open { "open" } else { "closed" },
            self.place,
            self.what,
            self.evidence
        )
    }
}

/// The findings of an auditor's `file_findings` call.
pub fn findings(args: &Node) -> Result<Vec<Finding>, String> {
    let found: Vec<Finding> = list(args, "findings")
        .iter()
        .map(|f| {
            let id = text(f, "id", "a finding")?;
            let of = format!("the finding {id:?}");
            Ok(Finding {
                severity: text(f, "severity", &of)?,
                place: text(f, "place", &of)?,
                what: text(f, "what", &of)?,
                evidence: text(f, "evidence", &of)?,
                open: text(f, "status", &of)? != "closed",
                id,
            })
        })
        .collect::<Result<_, String>>()?;
    unique(found.iter().map(|f| f.id.as_str()), "findings")?;
    Ok(found)
}

#[derive(Default)]
struct Held {
    sitrep: Option<Sitrep>,
    packages: BTreeMap<String, Package>,
    /// Every round of every package in the order given out, as it last stood.
    rounds: Vec<(String, Package)>,
    /// How often the whole result went to its signers.
    whole: u32,
    /// What each seat filed last on a package, or on the [`RESULT`].
    filed: BTreeMap<(String, Seat), Filed>,
    /// The calculator's workbooks each agent wrote, by path, as last written.
    books: BTreeMap<(String, String), String>,
    /// The spreadsheets the calculator wrote: whose books, and the digest.
    exports: BTreeMap<String, (String, String)>,
    /// Lines worked in the calculator by any agent.
    worked: usize,
    /// What the task's instructions state, once surveyed.
    claims: Option<Vec<Claim>>,
    limits: Vec<crate::documents::Limit>,
    /// The files the survey read.
    surveyed: Vec<String>,
    /// The hard constraints, in the order first filed.
    constraints: Vec<crate::constraints::Constraint>,
    /// What each given of the lead's workbook rests on, in the order entered.
    grounds: Vec<(String, crate::grounds::Ground)>,
    /// The givens the auditor is reading now.
    asked: Vec<String>,
    /// What the auditor read for each given, the last one last.
    readings: BTreeMap<String, Vec<Reading>>,
    /// Givens filed anew since the auditor last read them.
    refiled: BTreeSet<String>,
    /// How often the auditor was sent to read givens.
    sent: u32,
}

/// What keeps a set of seats from having signed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Unsigned {
    /// What they found that must be put right.
    pub faults: Vec<String>,
    /// Those that filed nothing on these files.
    pub silent: Vec<Seat>,
}

impl Unsigned {
    pub fn none(&self) -> bool {
        self.faults.is_empty() && self.silent.is_empty()
    }

    pub fn words(&self) -> Vec<String> {
        let silent = self
            .silent
            .iter()
            .map(|s| format!("{} has not signed these files", s.word()));
        self.faults.iter().cloned().chain(silent).collect()
    }
}

/// Shared by every agent of a task.
pub struct Board {
    held: Mutex<Held>,
    file: PathBuf,
}

impl Board {
    pub fn new(file: PathBuf) -> Board {
        Board {
            held: Mutex::new(Held::default()),
            file,
        }
    }

    /// An agent that panicked mid-change left a whole value: each change is
    /// one assignment.
    fn held(&self) -> MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Adds a line to the record: `fields` as strings, `event` first.
    /// `Err` is a record that cannot be written.
    pub fn note(&self, event: &str, fields: &[(&str, &str)]) -> Result<(), String> {
        let mut line = b"{\"event\":".to_vec();
        om_json::write_string(&mut line, event);
        for (key, value) in fields {
            line.push(b',');
            om_json::write_string(&mut line, key);
            line.push(b':');
            om_json::write_string(&mut line, value);
        }
        line.extend_from_slice(b"}\n");
        if let Some(dir) = self.file.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.file)
            .and_then(|mut f| f.write_all(&line))
            .map_err(|e| format!("the board's record {}: {e}", self.file.display()))
    }

    /// Files the master report. A given filed as before keeps its standing;
    /// any other starts as a claim. The packages that rest on a value that
    /// changed go back, and what was signed on them counts no more: returned
    /// are the words that say so.
    pub fn report(&self, mut sitrep: Sitrep) -> Result<Vec<String>, String> {
        if !sitrep.limit_reviews.is_empty() {
            let held = self.held();
            for review in &sitrep.limit_reviews {
                if !held.limits.iter().any(|limit| limit.key == review.key) {
                    return Err(format!(
                        "Unknown or stale limit {}. Check the current survey.",
                        review.key
                    ));
                }
            }
        }
        let previous = self.sitrep().unwrap_or_default();
        let global = previous.objective != sitrep.objective
            || previous.environment != sitrep.environment
            || previous.conflicts != sitrep.conflicts
            || previous.decisions != sitrep.decisions;
        let revised: Vec<_> = previous
            .requirements
            .iter()
            .filter(|r| !sitrep.requirements.contains(r))
            .map(|r| r.id.clone())
            .collect();
        // Delivery annotations retire whole-result sign-off, not the
        // completed packages whose work the lead is documenting.
        let added = previous.evidence != sitrep.evidence
            || sitrep
                .givens
                .iter()
                .any(|g| !previous.givens.iter().any(|o| o.name == g.name))
            || sitrep
                .requirements
                .iter()
                .any(|r| !previous.requirements.contains(r));
        let old = previous.givens;
        let mut changed: Vec<(String, String)> = Vec::new();
        for given in &mut sitrep.givens {
            given.standing = Standing::Claimed;
            let before = old.iter().find(|o| o.name == given.name);
            if let Some(before) = before {
                let as_filed = Given {
                    standing: Standing::Claimed,
                    ..before.clone()
                };
                if as_filed == *given {
                    given.standing = before.standing.clone();
                    continue;
                }
                if before.same_value(given) {
                    changed.push((given.name.clone(), "has revised evidence or meaning".into()));
                } else {
                    let how = format!("was {} and is {}", before.amount(), given.amount());
                    changed.push((given.name.clone(), how));
                }
            }
            let mut held = self.held();
            held.refiled.insert(given.name.clone());
            // Independent observations can settle a corrected amount or explanation.
            // They cannot establish a different quantity or source.
            if before.is_some_and(|b| {
                b.what != given.what
                    || b.document != given.document
                    || b.place != given.place
                    || b.quote != given.quote
                    || b.claim != given.claim
            }) {
                held.readings.remove(&given.name);
            }
        }
        for gone in &old {
            if !sitrep.givens.iter().any(|g| g.name == gone.name) {
                changed.push((gone.name.clone(), "is no longer in the report".to_string()));
                self.held().readings.remove(&gone.name);
            }
        }
        self.note("sitrep", &[("text", &sitrep.render())])?;
        self.held().sitrep = Some(sitrep);
        self.take_back(&changed, &revised, global, added)
    }

    /// Sends back every package that rests on a changed given, or on such a
    /// package.
    fn take_back(
        &self,
        changed: &[(String, String)],
        revised: &[String],
        global: bool,
        added: bool,
    ) -> Result<Vec<String>, String> {
        let packages = self.packages();
        let mut back: BTreeMap<String, String> = BTreeMap::new();
        loop {
            let before = back.len();
            for (name, package) in &packages {
                let done = matches!(
                    package.state,
                    State::Submitted(_) | State::Certified(_) | State::Integrated(_)
                );
                if !done || back.contains_key(name) {
                    continue;
                }
                let given = changed.iter().find(|(g, _)| package.givens.contains(g));
                let needed = package.needs.iter().find(|n| back.contains_key(*n));
                let why = match (given, needed) {
                    (Some((given, how)), _) => format!("the given {given} it rests on {how}"),
                    (_, Some(needed)) => format!("the package {needed} it rests on goes back"),
                    _ if global => "the governing instructions changed".into(),
                    _ if package.requirements.iter().any(|r| revised.contains(r)) => {
                        "a requirement or its check changed".into()
                    }
                    _ => continue,
                };
                back.insert(name.clone(), why);
            }
            if back.len() == before {
                break;
            }
        }
        for (name, why) in &back {
            self.move_to(name, State::Returned(vec![why.clone()]))?;
        }
        if global || added || !revised.is_empty() || !changed.is_empty() {
            if self.held().filed.keys().any(|(scope, _)| scope == RESULT) {
                self.note("invalidate_result", &[("reason", "the report changed")])?;
            }
            for ((scope, _), filed) in &mut self.held().filed {
                if scope == RESULT || back.contains_key(scope) {
                    filed.sums = "void: the report changed".to_string();
                }
            }
        }
        let words = back.iter().map(|(name, why)| {
            format!("Package {name} went back and its signatures count no more: {why}.")
        });
        Ok(words.collect())
    }

    /// Keeps what the task's instructions state, as surveyed in `files`.
    pub fn survey(&self, claims: Vec<Claim>, files: Vec<String>) -> Result<(), String> {
        self.record_survey(claims, files, Vec::new())
    }

    /// A survey can suggest false positives. Keep coverage advisory and
    /// separate from the executable acceptance checks.
    pub(crate) fn limit_coverage(&self) -> Option<String> {
        let held = self.held();
        if held.limits.is_empty() {
            return None;
        }
        let reviews = held
            .sitrep
            .as_ref()
            .map_or(&[][..], |r| r.limit_reviews.as_slice());
        let (mut linked, mut excluded, mut open) = (0, 0, 0);
        let mut pending = Vec::new();
        for (n, limit) in held.limits.iter().enumerate() {
            match reviews
                .iter()
                .find(|r| r.key == limit.key)
                .map(|r| r.status.as_str())
            {
                Some("linked") => linked += 1,
                Some("excluded") => excluded += 1,
                status => {
                    if status == Some("open") {
                        open += 1;
                    }
                    if pending.len() < 6 {
                        pending.push(format!("limit-{} {} {}", n + 1, limit.key, limit.rule));
                    }
                }
            }
        }
        let unreviewed = held.limits.len() - linked - excluded - open;
        let mut text=format!("Survey candidates (advisory): {unreviewed} unreviewed, {open} open, {linked} linked, {excluded} excluded. Links do not prove compliance.");
        if !pending.is_empty() {
            let _ = write!(
                text,
                " Inspect with graph and record limit_reviews in sitrep. First pending: {}",
                pending.join(", ")
            );
        }
        Some(text)
    }

    /// Files a hard constraint, or puts it in the place of the one of its id.
    pub(crate) fn constrain(&self, c: crate::constraints::Constraint) -> Result<(), String> {
        self.note(
            "constraint",
            &[
                ("id", &c.id),
                ("state", &c.state),
                ("rule", &c.rule),
                ("value", &c.value),
                ("unit", &c.unit),
                ("document", &c.document),
                ("clause", &c.clause),
                ("quote", &c.quote),
                ("shown_by", &c.shown_by),
                ("found", if c.found { "yes" } else { "no" }),
            ],
        )?;
        let mut held = self.held();
        match held.constraints.iter_mut().find(|old| old.id == c.id) {
            Some(old) => *old = c,
            None => held.constraints.push(c),
        }
        Ok(())
    }

    /// Keeps what a given of the lead's workbook rests on.
    pub(crate) fn ground(&self, name: &str, g: crate::grounds::Ground) -> Result<(), String> {
        let same = |held: &(String, crate::grounds::Ground)| held.0 == name && held.1 == g;
        if self.held().grounds.iter().any(same) {
            return Ok(());
        }
        self.note(
            "ground",
            &[
                ("given", name),
                ("amount", &g.amount),
                ("document", &g.basis.document),
                ("clause", &g.basis.clause),
                ("quote", &g.basis.quote),
                ("found", if g.found { "yes" } else { "no" }),
            ],
        )?;
        let mut held = self.held();
        held.grounds.retain(|(n, _)| n != name);
        held.grounds.push((name.to_string(), g));
        Ok(())
    }

    pub(crate) fn grounds(&self) -> Vec<(String, crate::grounds::Ground)> {
        self.held().grounds.clone()
    }

    pub(crate) fn constraints(&self) -> Vec<crate::constraints::Constraint> {
        self.held().constraints.clone()
    }

    pub(crate) fn limits(&self) -> Vec<crate::documents::Limit> {
        self.held().limits.clone()
    }

    pub(crate) fn record_survey(
        &self,
        claims: Vec<Claim>,
        files: Vec<String>,
        limits: Vec<crate::documents::Limit>,
    ) -> Result<(), String> {
        for limit in &limits {
            self.note(
                "limit_candidate",
                &[
                    ("key", &limit.key),
                    ("document", &limit.document),
                    ("place", &limit.place),
                    ("text", &limit.text),
                    ("quote", &limit.quote),
                    ("rule", &limit.rule),
                ],
            )?;
        }
        for claim in &claims {
            self.note(
                "claim",
                &[
                    ("id", &claim.id),
                    ("quote", &claim.quote),
                    (
                        "contradicted",
                        if claim.contradicted() {
                            "true"
                        } else {
                            "false"
                        },
                    ),
                    ("text", &claim.render()),
                ],
            )?;
        }
        let mut held = self.held();
        held.claims = Some(claims);
        if let Some(report) = held.sitrep.as_mut() {
            report
                .limit_reviews
                .retain(|review| limits.iter().any(|limit| limit.key == review.key));
        }
        held.limits = limits;
        held.surveyed = files;
        Ok(())
    }

    pub fn claims(&self) -> Option<Vec<Claim>> {
        self.held().claims.clone()
    }

    pub fn surveyed(&self) -> Vec<String> {
        self.held().surveyed.clone()
    }

    /// The number of the auditor's next reading, from 1.
    pub fn next_reading(&self) -> u32 {
        let mut held = self.held();
        held.sent += 1;
        held.sent
    }

    /// Names the givens the auditor is to read.
    pub fn ask(&self, names: Vec<String>) {
        self.held().asked = names;
    }

    pub fn asked(&self) -> Vec<String> {
        self.held().asked.clone()
    }

    /// Keeps what the auditor read for the givens it was asked for.
    pub fn read_givens(&self, by: &str, readings: Vec<Reading>) -> Result<(), String> {
        for r in &readings {
            self.note(
                "reading",
                &[
                    ("given", &r.name),
                    ("by", by),
                    ("value", &r.value),
                    ("unit", &r.unit),
                    ("document", &r.document),
                    ("place", &r.place),
                    ("quote", &r.quote),
                    ("doubts", &r.doubts),
                    ("conflict", &r.conflict),
                ],
            )?;
        }
        let mut held = self.held();
        held.asked.clear();
        for r in readings {
            held.refiled.remove(&r.name);
            held.readings.entry(r.name.clone()).or_default().push(r);
        }
        Ok(())
    }

    /// What the auditor read for a given, and whether the given was filed
    /// anew after that.
    pub fn readings(&self, name: &str) -> (Vec<Reading>, bool) {
        let held = self.held();
        let readings = held.readings.get(name).cloned().unwrap_or_default();
        (readings, held.refiled.contains(name))
    }

    /// Sets where a given stands.
    pub fn stand(&self, name: &str, standing: Standing) -> Result<(), String> {
        let (given, lost) = {
            let mut held = self.held();
            let givens = held.sitrep.as_mut().map(|s| &mut s.givens);
            let given = givens.and_then(|g| g.iter_mut().find(|g| g.name == name));
            let given = given.ok_or_else(|| format!("there is no given {name:?}"))?;
            let lost = given.standing.certified() && !standing.certified();
            given.standing = standing;
            (given.clone(), lost)
        };
        if lost {
            self.take_back(
                &[(name.into(), "lost certification".into())],
                &[],
                false,
                false,
            )?;
        }
        self.note(
            "given",
            &[
                ("name", name),
                ("standing", given.standing.word()),
                ("value", &given.value),
                ("unit", &given.unit),
                ("document", &given.document),
                ("place", &given.place),
                ("quote", &given.quote),
                ("claim", &given.claim),
                ("because", &given.because),
                ("text", &given.render()),
            ],
        )
    }

    pub fn sitrep(&self) -> Option<Sitrep> {
        self.held().sitrep.clone()
    }

    pub fn package(&self, name: &str) -> Option<Package> {
        self.held().packages.get(name).cloned()
    }

    pub fn packages(&self) -> BTreeMap<String, Package> {
        self.held().packages.clone()
    }

    pub fn put(&self, name: &str, package: Package) -> Result<(), String> {
        let detail = match &package.state {
            State::Unfinished(why) => why.clone(),
            State::Returned(faults) => faults.join("; "),
            State::Submitted(sums) | State::Certified(sums) | State::Integrated(sums) => {
                sums.clone()
            }
            State::Working => String::new(),
        };
        let seats: Vec<&str> = package.seats.iter().map(|s| s.word()).collect();
        self.note(
            "package",
            &[
                ("name", name),
                ("role", &package.role),
                ("round", &package.round.to_string()),
                ("state", package.state.word()),
                ("owns", &package.owns.join(", ")),
                ("reads", &package.reads.join(", ")),
                ("needs", &package.needs.join(", ")),
                ("requirements", &package.requirements.join(", ")),
                ("givens", &package.givens.join(", ")),
                ("check", &package.check),
                ("signoffs", &seats.join(", ")),
                ("signoffs_why", &package.excused),
                ("allocation", &package.allocation.words()),
                ("detail", &detail),
            ],
        )?;
        let mut held = self.held();
        let round = (name.to_string(), package.clone());
        let same = |(n, p): &&mut (String, Package)| n == name && p.round == package.round;
        match held.rounds.iter_mut().find(same) {
            Some(old) => *old = round,
            None => held.rounds.push(round),
        }
        held.packages.insert(name.to_string(), package);
        Ok(())
    }

    /// Every round of every package, in the order given out.
    pub fn rounds(&self) -> Vec<(String, Package)> {
        self.held().rounds.clone()
    }

    /// The number of the next reading of the whole result, from 1.
    pub fn next_whole(&self) -> u32 {
        let mut held = self.held();
        held.whole += 1;
        held.whole
    }

    /// Moves a package on.
    pub fn move_to(&self, name: &str, state: State) -> Result<(), String> {
        let package = self
            .package(name)
            .ok_or_else(|| format!("there is no package {name:?}"))?;
        self.put(name, Package { state, ..package })
    }

    /// Names of packages every seat signed that are not in the real folder yet.
    pub fn waiting(&self) -> Vec<String> {
        self.held()
            .packages
            .iter()
            .filter(|(_, p)| matches!(p.state, State::Certified(_)))
            .map(|(n, _)| n.clone())
            .collect()
    }

    /// Every path in the real folder that came from a package.
    pub fn integrated(&self) -> Vec<String> {
        self.held()
            .packages
            .values()
            .filter(|p| matches!(p.state, State::Integrated(_)))
            .flat_map(|p| p.owns.clone())
            .collect()
    }

    /// Files a seat's findings on `scope` (a package, or the [`RESULT`]),
    /// whose files have the digests `sums`. A finding it filed before and left
    /// open must be there again, open or closed: none is dropped unsaid.
    pub fn sign(
        &self,
        scope: &str,
        seat: Seat,
        sums: &str,
        findings: Vec<Finding>,
    ) -> Result<(), String> {
        let key = (scope.to_string(), seat);
        let lost: Vec<String> = self
            .held()
            .filed
            .get(&key)
            .iter()
            .flat_map(|f| &f.findings)
            .filter(|old| old.open && !findings.iter().any(|f| f.id == old.id))
            .map(|old| old.id.clone())
            .collect();
        if !lost.is_empty() {
            return Err(format!(
                "earlier findings are not answered: {}; file each again with its status",
                lost.join(", ")
            ));
        }
        let signs = !findings.iter().any(Finding::blocks);
        self.note(
            "signoff",
            &[
                ("scope", scope),
                ("seat", seat.word()),
                ("signed", if signs { "true" } else { "false" }),
                ("files", sums),
            ],
        )?;
        for f in &findings {
            self.note(
                "finding",
                &[
                    ("scope", scope),
                    ("seat", seat.word()),
                    ("id", &f.id),
                    ("severity", &f.severity),
                    ("status", if f.open { "open" } else { "closed" }),
                    ("place", &f.place),
                    ("what", &f.what),
                    ("evidence", &f.evidence),
                ],
            )?;
        }
        let sums = sums.to_string();
        self.held().filed.insert(key, Filed { sums, findings });
        Ok(())
    }

    pub fn filed(&self, scope: &str, seat: Seat) -> Option<Filed> {
        self.held().filed.get(&(scope.to_string(), seat)).cloned()
    }

    /// Everything filed, by scope and seat.
    pub fn all_filed(&self) -> BTreeMap<(String, Seat), Filed> {
        self.held().filed.clone()
    }

    /// Why files with the digests `sums` are not signed off by every one of
    /// `seats`: a fault each found, or that it filed nothing on them.
    pub fn unsigned(&self, scope: &str, seats: &[Seat], sums: &str) -> Unsigned {
        let mut out = Unsigned::default();
        for seat in seats {
            match self.filed(scope, *seat) {
                Some(filed) if filed.sums == sums => out.faults.extend(
                    filed
                        .findings
                        .iter()
                        .filter(|f| f.blocks())
                        .map(|f| format!("{}: {}", seat.word(), f.render())),
                ),
                _ => out.silent.push(*seat),
            }
        }
        out
    }

    /// Keeps the workbook that `agent` wrote with the calculator at `path`.
    pub fn book(&self, agent: &str, path: &str, text: &str) {
        let key = (agent.to_string(), path.to_string());
        self.held().books.insert(key, text.to_string());
    }

    /// The workbooks by agent and path.
    pub fn books(&self) -> BTreeMap<(String, String), String> {
        self.held().books.clone()
    }

    /// Keeps that the calculator wrote `agent`'s books as the spreadsheet
    /// `path`, whose digest is `sum`.
    pub fn export(&self, path: &str, agent: &str, sum: &str) -> Result<(), String> {
        let export = (agent.to_string(), sum.to_string());
        self.held().exports.insert(path.to_string(), export);
        self.note(
            "export",
            &[("path", path), ("books_of", agent), ("sha256", sum)],
        )
    }

    /// The spreadsheets the calculator wrote, by path: whose books are in
    /// each, and its digest when it was written.
    pub fn exports(&self) -> BTreeMap<String, (String, String)> {
        self.held().exports.clone()
    }

    pub fn add_worked(&self, lines: usize) {
        self.held().worked += lines;
    }

    pub fn worked(&self) -> usize {
        self.held().worked
    }

    /// The master report as the lead and the signers of the whole read it: no
    /// word of an engineer's own report is in it.
    pub fn render(&self) -> String {
        let held = self.held();
        let mut out = match &held.sitrep {
            Some(s) => s.render(),
            None => return "There is no master report yet.".to_string(),
        };
        if !held.packages.is_empty() {
            out.push_str("Packages:\n");
        }
        for (name, p) in &held.packages {
            let _ = writeln!(
                out,
                "- {name} ({}, round {}): {}; writes {}; check: {}",
                p.role,
                p.round,
                p.state.word(),
                if p.owns.is_empty() {
                    "nothing".to_string()
                } else {
                    p.owns.join(", ")
                },
                if p.check.is_empty() { "none" } else { &p.check }
            );
        }
        for ((scope, seat), filed) in &held.filed {
            for f in &filed.findings {
                let _ = writeln!(out, "- {} on {scope}: {}", seat.word(), f.render());
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(args: &str) -> Result<Sitrep, String> {
        Sitrep::read(&om_json::parse(args.as_bytes()).unwrap())
    }

    fn board(name: &str) -> Board {
        Board::new(
            std::env::temp_dir()
                .join(format!("om-ple-board-{}-{name}", std::process::id()))
                .join("board.jsonl"),
        )
    }

    #[test]
    fn a_given_without_a_source_is_refused() {
        let why = read(
            r#"{"objective":"o","environment":"e","requirements":[{"id":"R1","text":"t","check":"c"}],"givens":[{"name":"q","value":"5"}]}"#,
        )
        .unwrap_err();
        assert!(why.contains("the given \"q\" has no what"), "{why}");
        assert!(read(r#"{"objective":"o","environment":"e"}"#)
            .unwrap_err()
            .contains("no requirement"));
        let bare = |open: &str| {
            read(&format!(
                r#"{{"objective":"o","environment":"e","requirements":[{{"id":"R1","text":"t","check":"c"}}],"open":[{open}]}}"#
            ))
        };
        assert!(bare("").unwrap_err().contains("names no given"));
        // Every fault in one answer, not the first of them.
        let why = read(
            r#"{"objective":"o","requirements":[{"id":"R1","text":"t"},{"id":"R1","text":"t","check":"c"}],"givens":[{"name":"q","value":"5","what":"w"},{"name":"r","value":"5","what":"w","document":"a.csv","place":"line 2"}],"conflicts":[{"about":"a","governs":"b","superseded":"c"}]}"#,
        )
        .unwrap_err();
        for part in [
            "the report has no environment",
            "the requirement \"R1\" has no check",
            "the given \"q\" has no document",
            "the given \"q\" has no place",
            "the given \"r\" has no quote",
            "the conflict about \"a\" has no because",
        ] {
            assert!(why.contains(part), "{part}: {why}");
        }
        assert!(bare(r#""the task gives no values""#).is_ok());
    }

    #[test]
    fn an_open_finding_cannot_be_dropped_and_every_seat_signs_the_same_files() {
        let board = board("sign");
        let finding = |open| Finding {
            id: "F1".to_string(),
            severity: "blocking".to_string(),
            place: "results.json".to_string(),
            what: "wrong".to_string(),
            evidence: "x".to_string(),
            open,
        };
        let seats = [Seat::Auditor, Seat::Qa];
        let sign = |seat, sums, found| board.sign(RESULT, seat, sums, found);
        assert_eq!(board.unsigned(RESULT, &seats, "a").silent, seats);
        sign(Seat::Auditor, "a", vec![finding(true)]).unwrap();
        sign(Seat::Qa, "a", Vec::new()).unwrap();
        let left = board.unsigned(RESULT, &seats, "a");
        assert!(left.silent.is_empty() && left.faults[0].contains("F1"));
        let why = sign(Seat::Auditor, "b", Vec::new()).unwrap_err();
        assert!(why.contains("F1"), "{why}");
        sign(Seat::Auditor, "b", vec![finding(false)]).unwrap();
        // QA signed other files, and nobody signed the package of that name.
        assert_eq!(board.unsigned(RESULT, &seats, "b").silent, [Seat::Qa]);
        assert_eq!(board.unsigned("loads", &seats, "b").silent, seats);
        sign(Seat::Qa, "b", Vec::new()).unwrap();
        assert!(board.unsigned(RESULT, &seats, "b").none());
        let _ = std::fs::remove_dir_all(board.file.parent().unwrap());
    }

    #[test]
    fn every_revision_of_the_quantity_requires_fresh_readings() {
        let board = board("reworded");
        let report = |what: &str| {
            let text = format!(
                r#"{{"objective":"o","environment":"e","requirements":[{{"id":"R1","text":"t","check":"c"}}],"givens":[{{"name":"q","what":"{what}","value":"5","unit":"kPa","document":"loads.csv","place":"line 2","quote":"5"}}]}}"#
            );
            board.report(read(&text).unwrap()).unwrap();
        };
        let read_twice = || {
            for _ in 0..2 {
                let reading = Reading {
                    name: "q".to_string(),
                    doubts: "not found".to_string(),
                    ..Reading::default()
                };
                board.read_givens("auditor", vec![reading]).unwrap();
            }
            board.readings("q").0.len()
        };
        report("roof load");
        assert_eq!(read_twice(), 2);
        report("roof load, imposed");
        assert_eq!(board.readings("q").0.len(), 0);
        assert_eq!(read_twice(), 2);
        report("imposed load of the roof");
        let (readings, anew) = board.readings("q");
        assert_eq!((readings.len(), anew), (0, true));
        assert_eq!(read_twice(), 2);
        report("imposed load of the roof");
        assert_eq!(board.readings("q").0.len(), 2);
        for source in ["b.csv", "c.csv"] {
            let mut changed = board.sitrep().unwrap();
            changed.givens[0].document = source.into();
            board.report(changed).unwrap();
            assert!(board.readings("q").0.is_empty());
            assert_eq!(read_twice(), 2);
        }
        let _ = std::fs::remove_dir_all(board.file.parent().unwrap());
    }

    #[test]
    fn a_changed_given_takes_back_what_was_built_and_signed_on_it() {
        let board = board("changed");
        let report = |q: &str, w: &str| {
            let given = |name: &str, value: &str| {
                format!(
                    r#"{{"name":"{name}","what":"the load {name}","value":"{value}","unit":"kPa","document":"loads.csv","place":"line 2","quote":"{value}"}}"#
                )
            };
            board.report(
                read(&format!(
                    r#"{{"objective":"o","environment":"e","requirements":[{{"id":"R1","text":"t","check":"c"}}],"givens":[{},{}]}}"#,
                    given("q", q),
                    given("w", w)
                ))
                .unwrap(),
            )
        };
        assert!(report("5", "7").unwrap().is_empty());
        for name in ["q", "w"] {
            board.stand(name, Standing::Confirmed).unwrap();
        }
        let package = |givens: &[&str], needs: &[&str]| Package {
            role: "software_engineer".to_string(),
            task: "t".to_string(),
            owns: Vec::new(),
            reads: Vec::new(),
            givens: givens.iter().map(|g| g.to_string()).collect(),
            requirements: Vec::new(),
            needs: needs.iter().map(|n| n.to_string()).collect(),
            gates: Vec::new(),
            edges: Vec::new(),
            check: String::new(),
            seats: vec![Seat::Qa],
            excused: String::new(),
            apps: false,
            allocation: Allocation::default(),
            round: 1,
            state: State::Integrated("a".to_string()),
        };
        board.put("roof", package(&["q"], &[])).unwrap();
        board.put("wall", package(&["w"], &[])).unwrap();
        board.put("total", package(&[], &["roof"])).unwrap();
        // Named before all it rests on, so one look over them is not enough.
        board.put("abut", package(&[], &["total"])).unwrap();
        for scope in ["roof", "wall", RESULT] {
            board.sign(scope, Seat::Qa, "a", Vec::new()).unwrap();
        }
        // Filed again as it was: nothing moves.
        assert!(report("5", "7").unwrap().is_empty());
        assert!(board.sitrep().unwrap().givens[0].standing.certified());
        let mut changed = board.sitrep().unwrap();
        changed.givens[0].place = "line 3".into();
        for g in &mut changed.givens {
            g.standing = Standing::Claimed;
        }
        let said = board.report(changed).unwrap().join("\n");
        assert!(said.contains("roof") && said.contains("total"), "{said}");
        assert!(!said.contains("wall") && said.contains("revised evidence"));
        let givens = board.sitrep().unwrap().givens;
        assert_eq!(givens[0].standing, Standing::Claimed);
        assert_eq!(givens[1].standing, Standing::Confirmed);
        assert_eq!(board.package("wall").unwrap().state.word(), "integrated");
        for name in ["total", "abut"] {
            assert_eq!(board.package(name).unwrap().state.word(), "returned");
        }
        for (scope, signed) in [("roof", false), ("wall", true), (RESULT, false)] {
            let left = board.unsigned(scope, &[Seat::Qa], "a");
            assert_eq!(left.none(), signed, "{scope}");
        }
        let _ = std::fs::remove_dir_all(board.file.parent().unwrap());
    }

    #[test]
    fn requirements_revoke_only_affected_signatures_and_the_result() {
        let lab = crate::stand::desk("check");
        let board = &lab.desk.board;
        lab.report(r#"{"objective":"check","environment":"site","open":["no givens"],"requirements":[{"id":"R1","text":"a","check":"first"},{"id":"R2","text":"b","check":"second"}]}"#);
        for (name, id) in [("roof", "R1"), ("wall", "R2")] {
            lab.package(name, &[], &[id], State::Integrated("a".into()));
            board.sign(name, Seat::Qa, "a", vec![]).unwrap();
        }
        board.sign(RESULT, Seat::Qa, "a", vec![]).unwrap();
        let mut report = board.sitrep().unwrap();
        report.requirements.reverse();
        assert!(board.report(report.clone()).unwrap().is_empty());
        assert!(board.unsigned(RESULT, &[Seat::Qa], "a").none());
        report.requirements[0].check = "test again".into();
        assert_eq!(board.report(report).unwrap().len(), 1);
        assert!(board.unsigned("roof", &[Seat::Qa], "a").none());
        let live = crate::context::live(&lab.desk);
        assert!(live.contains("revoked") && live.contains("Recheck wall"));
        for scope in ["wall", RESULT] {
            assert!(!board.unsigned(scope, &[Seat::Qa], "a").none());
        }
    }

    #[test]
    fn what_the_board_counts_and_shows() {
        let board = board("counts");
        assert_eq!(board.render(), "There is no master report yet.");
        assert!(board.surveyed().is_empty());
        board.survey(Vec::new(), vec!["a.csv".to_string()]).unwrap();
        assert_eq!(board.surveyed(), ["a.csv"]);
        assert_eq!((board.next_reading(), board.next_reading()), (1, 2));
        board.add_worked(2);
        board.add_worked(3);
        assert_eq!(board.worked(), 5);
        let why = read(
            r#"{"objective":"o","environment":"e","requirements":[{"id":"R1","text":"t","check":"c"}],"givens":[{"name":"q","value":"5","what":"w","document":"a.csv","place":"line 2","quote":"5"},{"name":"q","value":"6","what":"w","document":"a.csv","place":"line 3","quote":"6"}]}"#,
        )
        .unwrap_err();
        assert!(why.contains("two givens are named \"q\""), "{why}");
        let sitrep = read(
            r#"{"objective":"o","environment":"e","requirements":[{"id":"R1","text":"t","check":"c"}],"open":["none"]}"#,
        )
        .unwrap();
        board.report(sitrep).unwrap();
        assert!(!board.render().contains("Packages:"));
        let package = Package {
            role: "software_engineer".to_string(),
            task: "t".to_string(),
            owns: Vec::new(),
            reads: Vec::new(),
            givens: Vec::new(),
            requirements: Vec::new(),
            needs: Vec::new(),
            gates: Vec::new(),
            edges: Vec::new(),
            check: "true".to_string(),
            seats: vec![Seat::Qa],
            excused: String::new(),
            apps: false,
            allocation: Allocation::default(),
            round: 1,
            state: State::Integrated("a".to_string()),
        };
        board.put("roof", package).unwrap();
        assert!(board.render().contains("Packages:\n- roof "));
        let _ = std::fs::remove_dir_all(board.file.parent().unwrap());
    }

    #[test]
    fn a_report_is_read_back_with_every_part_it_has_and_no_other() {
        let report = read(
            r#"{"objective":"the aim","environment":"the site","requirements":[{"id":"R1","text":"stands","check":"by test"}],"conflicts":[{"about":"the span","governs":"a.csv","superseded":"b.csv","because":"newer"}],"decisions":["steel"],"open":["the soil"]}"#,
        )
        .unwrap();
        let said = report.render();
        for part in [
            "the aim",
            "the site",
            "R1: stands (checked by: by test)",
            "Sources that disagree:\n- the span: a.csv governs, not b.csv, because newer",
            "Decisions:\n- steel",
            "Open questions:\n- the soil",
        ] {
            assert!(said.contains(part), "{part:?} is not in {said}");
        }
        assert!(!said.contains("Approaches that failed"), "{said}");
    }
}
