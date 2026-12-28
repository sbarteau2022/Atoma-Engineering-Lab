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

use crate::meter::Allocation;
use om_json::Node;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// A value the work rests on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Given {
    pub name: String,
    pub value: String,
    pub source: String,
}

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

/// The master situation report.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sitrep {
    pub objective: String,
    pub environment: String,
    pub givens: Vec<Given>,
    pub requirements: Vec<Requirement>,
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
    /// refused: it would be an assumption that reads as a fact.
    pub fn read(args: &Node) -> Result<Sitrep, String> {
        if list(args, "requirements").is_empty() {
            return Err("the report names no requirement: enter each result or file the task asks for as one, with how it is checked".to_string());
        }
        if texts(args, "open").is_empty() && list(args, "givens").is_empty() {
            return Err("the report names no given: enter every value the work rests on with its source, those that a revision or memo changed above all; the brigade sees only what stands here. If the task has none, say so in open.".to_string());
        }
        let report = Sitrep {
            objective: text(args, "objective", "the report")?,
            environment: text(args, "environment", "the report")?,
            givens: list(args, "givens")
                .iter()
                .map(|g| {
                    let name = text(g, "name", "a given")?;
                    let of = format!("the given {name:?}");
                    Ok(Given {
                        value: text(g, "value", &of)?,
                        source: text(g, "source", &of)?,
                        name,
                    })
                })
                .collect::<Result<_, String>>()?,
            requirements: list(args, "requirements")
                .iter()
                .map(|r| {
                    let id = text(r, "id", "a requirement")?;
                    let of = format!("the requirement {id:?}");
                    Ok(Requirement {
                        text: text(r, "text", &of)?,
                        check: text(r, "check", &of)?,
                        id,
                    })
                })
                .collect::<Result<_, String>>()?,
            conflicts: list(args, "conflicts")
                .iter()
                .map(|c| {
                    let about = text(c, "about", "a conflict")?;
                    let of = format!("the conflict about {about:?}");
                    Ok(Conflict {
                        governs: text(c, "governs", &of)?,
                        superseded: text(c, "superseded", &of)?,
                        because: text(c, "because", &of)?,
                        about,
                    })
                })
                .collect::<Result<_, String>>()?,
            decisions: texts(args, "decisions"),
            open: texts(args, "open"),
            failed: texts(args, "failed"),
        };
        if report.requirements.is_empty() {
            return Err("the report lists no requirement; read the task and state what each deliverable must meet".to_string());
        }
        unique(report.givens.iter().map(|g| g.name.as_str()), "givens")?;
        unique(
            report.requirements.iter().map(|r| r.id.as_str()),
            "requirements",
        )?;
        Ok(report)
    }

    fn render(&self) -> String {
        let mut out = format!(
            "Objective: {}\nEnvironment: {}\n",
            self.objective, self.environment
        );
        out.push_str("Givens:\n");
        for g in &self.givens {
            let _ = writeln!(out, "- {} = {} [{}]", g.name, g.value, g.source);
        }
        out.push_str("Requirements:\n");
        for r in &self.requirements {
            let _ = writeln!(out, "- {}: {} (checked by: {})", r.id, r.text, r.check);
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

    pub fn report(&self, sitrep: Sitrep) -> Result<(), String> {
        self.note("sitrep", &[("text", &sitrep.render())])?;
        self.held().sitrep = Some(sitrep);
        Ok(())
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
            r#"{"objective":"o","environment":"e","requirements":[{"id":"R1","text":"t","check":"c"}],"givens":[{"name":"q","value":"5 kPa","source":" "}]}"#,
        )
        .unwrap_err();
        assert_eq!(why, "the given \"q\" has no source");
        assert!(read(r#"{"objective":"o","environment":"e"}"#)
            .unwrap_err()
            .contains("no requirement"));
        let bare = |open: &str| {
            read(&format!(
                r#"{{"objective":"o","environment":"e","requirements":[{{"id":"R1","text":"t","check":"c"}}],"open":[{open}]}}"#
            ))
        };
        assert!(bare("").unwrap_err().contains("names no given"));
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
}
