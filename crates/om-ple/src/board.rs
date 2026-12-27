//! The lead's board: the master situation report, the packages it gave out,
//! and the audit's findings. What a package may do next is decided here.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-27).
//! No source file is carried. The rules are the owner's of 2026-12-25
//! (ONE_MIND.md section 8.4.71): the orchestrator writes the master report; a
//! given is certified or derived again, never assumed; a subagent hands its
//! package to the orchestrator alone; only the orchestrator puts a package
//! in the real folder, one at a time; an independent auditor reads the result.
//!
//! A package goes Working, Submitted (its fixed check passed in its own
//! workspace), Certified (QA signed it) and Integrated. It leaves that line
//! as Unfinished (it gave up, was stopped or ran out) or Returned (QA or the
//! integration found a fault), and goes back to Working when given out again.
//!
//! Every change is also a line of `board.jsonl` in the task's record.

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum State {
    Working,
    /// Its check passed in its workspace.
    Submitted,
    /// Why it has nothing to hand in.
    Unfinished(String),
    /// What was found wrong with it.
    Returned(Vec<String>),
    /// QA signed the files whose digests these are.
    Certified(String),
    Integrated,
}

impl State {
    fn word(&self) -> &'static str {
        match self {
            State::Working => "working",
            State::Submitted => "submitted",
            State::Unfinished(_) => "unfinished",
            State::Returned(_) => "returned",
            State::Certified(_) => "certified",
            State::Integrated => "integrated",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Package {
    pub role: String,
    pub owns: Vec<String>,
    pub check: String,
    pub state: State,
}

/// Something the auditor found.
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
    /// Filed by the auditor.
    findings: Vec<Finding>,
    /// The digests of the files the last audit read.
    audited: Option<String>,
    /// Lines worked in the calculator by any agent.
    worked: usize,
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

    pub fn put(&self, name: &str, package: Package) -> Result<(), String> {
        let detail = match &package.state {
            State::Unfinished(why) => why.clone(),
            State::Returned(faults) => faults.join("; "),
            State::Certified(sums) => sums.clone(),
            _ => String::new(),
        };
        self.note(
            "package",
            &[
                ("name", name),
                ("role", &package.role),
                ("state", package.state.word()),
                ("owns", &package.owns.join(", ")),
                ("check", &package.check),
                ("detail", &detail),
            ],
        )?;
        self.held().packages.insert(name.to_string(), package);
        Ok(())
    }

    /// Moves a package on.
    pub fn move_to(&self, name: &str, state: State) -> Result<(), String> {
        let package = self
            .package(name)
            .ok_or_else(|| format!("there is no package {name:?}"))?;
        self.put(name, Package { state, ..package })
    }

    /// Names of packages QA signed that are not in the real folder yet.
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
            .filter(|p| p.state == State::Integrated)
            .flat_map(|p| p.owns.clone())
            .collect()
    }

    /// Files an audit of the files whose digests are `sums`. A finding filed
    /// before must be there again, open or closed: none is dropped unsaid.
    pub fn audit(&self, sums: &str, found: Vec<Finding>) -> Result<(), String> {
        let lost: Vec<String> = self
            .held()
            .findings
            .iter()
            .filter(|old| old.open && !found.iter().any(|f| f.id == old.id))
            .map(|old| old.id.clone())
            .collect();
        if !lost.is_empty() {
            return Err(format!(
                "earlier findings are not answered: {}; file each again with its status",
                lost.join(", ")
            ));
        }
        let lines: Vec<String> = found.iter().map(Finding::render).collect();
        self.note("audit", &[("files", sums), ("findings", &lines.join("\n"))])?;
        let mut held = self.held();
        held.findings = found;
        held.audited = Some(sums.to_string());
        Ok(())
    }

    pub fn findings(&self) -> Vec<Finding> {
        self.held().findings.clone()
    }

    /// Whether the last audit read files with these digests.
    pub fn audited(&self, sums: &str) -> bool {
        self.held().audited.as_deref() == Some(sums)
    }

    pub fn add_worked(&self, lines: usize) {
        self.held().worked += lines;
    }

    pub fn worked(&self) -> usize {
        self.held().worked
    }

    /// The master report as the lead and the auditor read it: no word of an
    /// engineer's own report is in it.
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
                "- {name} ({}): {}; writes {}; check: {}",
                p.role,
                p.state.word(),
                if p.owns.is_empty() {
                    "nothing".to_string()
                } else {
                    p.owns.join(", ")
                },
                if p.check.is_empty() { "none" } else { &p.check }
            );
        }
        if !held.findings.is_empty() {
            out.push_str("Audit findings:\n");
        }
        for f in &held.findings {
            let _ = writeln!(out, "- {}", f.render());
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
    }

    #[test]
    fn an_open_finding_cannot_be_dropped() {
        let board = board("audit");
        let finding = |open| Finding {
            id: "F1".to_string(),
            severity: "blocking".to_string(),
            place: "results.json".to_string(),
            what: "wrong".to_string(),
            evidence: "x".to_string(),
            open,
        };
        board.audit("a", vec![finding(true)]).unwrap();
        assert!(board.findings()[0].blocks());
        assert!(board.audit("b", Vec::new()).unwrap_err().contains("F1"));
        assert!(board.audited("a"));
        board.audit("b", vec![finding(false)]).unwrap();
        assert!(board.audited("b") && !board.findings()[0].blocks());
        let _ = std::fs::remove_dir_all(board.file.parent().unwrap());
    }
}
