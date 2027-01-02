//! What a `finish` must pass, for each kind of agent.
//!
//! Provenance: written in this repository (packets DELIV-1, 2026-12-25, and
//! BRIGADE-PLE, 2026-12-27). No source file is carried.
//!
//! - The lead: every deliverable is there, and the reader of its format opens
//!   it as it is now ([`OPENED`]), an archive with each file in it, and the
//!   lead has seen what the archive holds; a file the task names that stood
//!   before the run is held to the same once the run has changed it
//!   ([`Desk::templates`]); then, for a lead with a brigade,
//!   there is a master report, every deliverable came from a package of the
//!   brigade, nothing certified is left out of the real folder, and the
//!   auditor and QA have signed the files as they are now; and some number was
//!   worked in the calculator, for as long as the files hold numbers, what they
//!   hold of it was rechecked, and the lead has seen which of their numbers
//!   are in no line of it ([`crate::traced`]).
//! - An engineer: the package's check passes in its workspace, what it owns is
//!   written, and its workbook's open lines were pointed out to it. Or it hands
//!   the package back as BLOCKED.
//! - A signer: it filed what it found on the files it was given, or that there
//!   is nothing.
//!
//! A scalar check that exhausts its retries leaves an explicit partial result.
//! The lead is refused at most [`REFUSALS`] times for each reason and not for ever: a
//! run that cannot satisfy a rule must still be able to end. What is waived
//! is a line of the board's record and of the log.

use crate::board::{State, LEAD, RESULT};
use crate::delegate::{
    books_of, result_files, spreadsheets, unpackaged, LEAST_LEFT, LEAST_TO_SIGN, WHOLE,
};
use crate::deliverables::missing;
use crate::packet::{Packet, Role, BLOCKED};
use crate::plan::Desk;
use crate::second;
use crate::session::Session;
use crate::traced::Numbers;
use crate::workspace;
use om_harness::{sha256, VerifierPort, VerifyAnswer};
use om_ir::OmError;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The name the plan gives a [`FinishGate`].
pub const FINISH_GATE: &[u8] = b"finish_gate";
/// How often the lead's finish is refused for one reason.
pub const REFUSALS: u32 = 3;
/// The formats whose reader is run on a deliverable at each finish. Three runs
/// of 2026-12-28 wrote their file as text from a program of their own, never
/// opened it, and said done. The grader could use none of the three, and the
/// reader that stood beside the harness all the while opens none of them
/// (ONE_MIND §8.4.82).
///
/// An archive is opened too, and each file in it of one of these formats: of
/// the 29 briefs of the dev set, 12 ask for one archive and nothing beside it,
/// and its end mark was all that was looked at (audit of 2026-12-30).
const OPENED: [&str; 10] = [
    "csv", "docx", "dxf", "fcstd", "ifc", "pdf", "pptx", "xlsm", "xlsx", "zip",
];
/// How many of an archive's files are named to the lead.
const MOST_NAMED: usize = 60;

/// What the reader of its format said of one version of a file.
#[derive(Clone, Default)]
struct Opened {
    /// Why it could not open it, if it could not.
    broken: Option<String>,
    /// The files in it, if it is an archive.
    members: Vec<String>,
}

/// Reopen final bytes on every check. A truncated transfer says nothing
/// about the original file. Never treat a signature as a full parse.
fn formats(session: &Session, paths: &[String]) -> (Vec<String>, Vec<String>) {
    let mut broken = Vec::new();
    let mut unknown = Vec::new();
    for path in paths {
        let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
        if !matches!(
            ext.as_str(),
            "json" | "jsonl" | "pdf" | "docx" | "xlsx" | "xlsm" | "pptx" | "zip"
        ) {
            continue;
        }
        let file = match session.read_file(path) {
            Ok(file) if !file.truncated => file,
            _ => {
                unknown.push(path.clone());
                continue;
            }
        };
        let bytes = file.bytes.as_slice();
        let issue = match ext.as_str() {
            "json" => om_json::parse(bytes)
                .err()
                .map(|e| format!("JSON decode failed: {e}")),
            "jsonl" => bytes
                .split(|b| *b == b'\n')
                .enumerate()
                .filter(|(_, line)| !line.iter().all(u8::is_ascii_whitespace))
                .find_map(|(i, line)| {
                    om_json::parse(line)
                        .err()
                        .map(|e| format!("JSON line {}: {e}", i + 1))
                }),
            "pdf" => (!bytes.starts_with(b"%PDF-")
                || !bytes.windows(5).rev().take(1024).any(|w| w == b"%%EOF"))
            .then(|| "missing PDF header or end marker".to_string()),
            _ => (!bytes
                .windows(4)
                .rev()
                .take(65557)
                .any(|w| w == b"PK\x05\x06"))
            .then(|| "missing ZIP end record".to_string()),
        };
        if let Some(why) = issue {
            broken.push(format!("{path}: {why}"));
        }
    }
    (broken, unknown)
}

/// Advises on the rows of requirements registers among `paths`.
const REGISTER: &str = include_str!("py/register.py");

/// What another reader could not look up in the registers handed in. Advice
/// only: it blocks nothing, and where it cannot run it says nothing.
fn registers(session: &Session, paths: &[String], held: &str) -> Vec<String> {
    let files: Vec<String> = paths
        .iter()
        .filter(|p| {
            let p = p.to_ascii_lowercase();
            [".zip", ".xlsx", ".csv"].iter().any(|e| p.ends_with(e))
        })
        .map(|p| crate::deliverables::quoted(p))
        .collect();
    if files.is_empty() {
        return Vec::new();
    }
    let command = format!(
        "python3 -I -S -c {} {} {}",
        crate::deliverables::quoted(REGISTER),
        crate::deliverables::quoted(held),
        files.join(" ")
    );
    match session.exec(&command, 30) {
        Ok(r) if r.exit_code == 0 && !r.timed_out && !r.truncated => r
            .output
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| format!("Register: {l}"))
            .collect(),
        _ => Vec::new(),
    }
}

/// Findings one answer of preflight shows.
const MOST_FOUND: usize = 30;

/// Lead-only observation. Coverage is a routing hint, not proof of compliance.
pub(crate) fn preflight(desk: &Desk, session: &Session) -> String {
    let files = result_files(desk);
    let mut findings = Vec::new();
    // Advice on the rows of registers, after what keeps the work from being done.
    let mut listed: Vec<String> = Vec::new();
    let mut targets = files.clone();
    if let Ok(made) = desk.made(&desk.templates) {
        targets.extend(made.into_iter().filter(|f| desk.templates.contains(f)));
        targets.sort();
        targets.dedup();
    }
    findings.extend(crate::evidence::review(
        desk,
        &targets,
        None,
        session
            .deadline
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(90)),
    ));
    findings.extend(crate::quantity::issue(desk, session, &desk.standing()));
    match missing(session, &files) {
        Err(e) => findings.push(format!("File inventory unavailable: {e}")),
        Ok(absent) => {
            let present: Vec<_> = files
                .iter()
                .filter(|p| !absent.contains(p))
                .cloned()
                .collect();
            findings.extend(absent.into_iter().map(|p| format!("Missing or empty: {p}")));
            let (broken, unknown) = formats(session, &present);
            findings.extend(broken);
            listed = registers(session, &present, &crate::constraints::rows(desk));
            let (bad, skipped) = crate::delivery::review(desk, session, &present, false);
            findings.extend(bad);
            findings.extend(
                skipped
                    .into_iter()
                    .map(|why| format!("Inspection incomplete: {why}")),
            );
            findings.extend(
                unknown
                    .into_iter()
                    .map(|p| format!("Check with its reader: {p}")),
            );
        }
    }
    if let Some(why) = crate::grounds::unfiled(desk) {
        findings.push(format!("Givens that no file holds ({why}): quote a document for each that one holds, and have the deliverable state the rest"));
    }
    if desk.board.constraints().is_empty() {
        if !desk.deliverables.is_empty() {
            findings.push("No hard constraint is filed: go through the governing documents and file what they set with constraints".to_string());
        }
    } else if let Some(why) = crate::constraints::unsettled(desk) {
        findings.push(format!("Hard constraints not settled: {why}"));
    }
    for ((scope, seat), filed) in desk.board.all_filed() {
        for f in filed.findings.iter().filter(|f| f.blocks()) {
            findings.push(format!("{scope} / {}: {}", seat.word(), f.render()));
        }
    }
    for ((agent, path), text) in desk.board.books() {
        match om_calc::Book::read(&text) {
            Ok(book) => findings.extend(
                book.open()
                    .into_iter()
                    .map(|(name, why)| format!("{agent} {path} {name}: {why}")),
            ),
            Err(e) => findings.push(format!("{agent} {path}: {e}")),
        }
    }
    if let Some(report) = desk.board.sitrep() {
        findings.extend(
            report
                .givens
                .iter()
                .filter(|g| !g.standing.certified())
                .map(|g| format!("Not certified: {}", g.render())),
        );
        let packages = desk.board.packages();
        for r in report.requirements {
            if !report.evidence.iter().any(|e| e.requirement == r.id)
                && !packages.values().any(|p| {
                    matches!(p.state, State::Integrated(_)) && p.requirements.contains(&r.id)
                })
            {
                findings.push(format!(
                    "{} has no integrated package. Check directly: {}. Link evidence in sitrep.",
                    r.id, r.check
                ));
            }
        }
        findings.extend(
            report
                .open
                .into_iter()
                .map(|s| format!("Open decision: {s}")),
        );
    }
    findings.extend(listed);
    let mut text = format!("{} tracked paths, {} findings. Checks include ZIP member integrity, directory inventories and selected syntax checks. Verify contents and hard constraints independently.", files.len(), findings.len());
    if desk
        .board
        .sitrep()
        .is_some_and(|r| r.evidence.iter().any(|e| e.target == "final"))
    {
        text.push_str("\nFinal message excerpts will be checked at finish.");
    }
    if let Some(coverage) = desk.board.limit_coverage() {
        text.push('\n');
        text.push_str(&coverage);
    }
    for finding in findings.iter().take(MOST_FOUND) {
        text.push_str("\n- ");
        text.extend(finding.chars().take(400));
    }
    if findings.len() > MOST_FOUND {
        text.push_str(&format!(
            "\n{} more findings are not shown.",
            findings.len() - MOST_FOUND
        ));
    }
    text
}

/// Asked by the loop at each `finish` of an agent.
pub struct FinishGate {
    desk: Arc<Desk>,
    /// `None` is the lead.
    packet: Option<Packet>,
    /// When the agent's work ends.
    ends: Instant,
    /// How often each reason has refused it.
    refused: BTreeMap<&'static str, u32>,
    /// What [`FinishGate::waive`] has said.
    waived: BTreeSet<String>,
    pub(crate) unresolved_delivery: Option<String>,
    pub(crate) unresolved_evidence: Option<String>,
    /// What the reader said of each version of a deliverable it was run on,
    /// by path and SHA-256.
    opened: BTreeMap<String, Opened>,
    /// The lines already logged about a deliverable no reader was run on.
    told: BTreeSet<String>,
}

impl FinishGate {
    pub fn new(desk: Arc<Desk>, packet: Option<Packet>, ends: Instant) -> FinishGate {
        FinishGate {
            desk,
            packet,
            ends,
            refused: BTreeMap::new(),
            waived: BTreeSet::new(),
            unresolved_delivery: None,
            unresolved_evidence: None,
            opened: BTreeMap::new(),
            told: BTreeSet::new(),
        }
    }

    /// What the reader of its format says of `path` as it is now. An `Err` is
    /// a check that could not be made, and says nothing of the file.
    fn open(&mut self, desk: &Desk, path: &str) -> Result<Opened, String> {
        let installed = desk.settings.readers.as_ref();
        let readers = installed.ok_or("the document readers are not installed")?;
        let file = desk.session.read_whole(path).map_err(|e| e.to_string())?;
        if file.truncated {
            return Err(format!("it is {} bytes, too long to read", file.size));
        }
        let key = format!("{path} {}", sha256(&file.bytes));
        if let Some(said) = self.opened.get(&key) {
            return Ok(said.clone());
        }
        let number = desk
            .documents
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = desk.records.join(format!("document-{number}"));
        let name = path.rsplit('/').next().unwrap_or(path);
        let ends = desk.session.deadline.unwrap_or(self.ends);
        let read = readers.read(&dir, name, &file.bytes, ends);
        if let Err(e) = std::fs::remove_dir_all(&dir) {
            desk.session.log(&format!("om-ple: {}: {e}", dir.display()));
        }
        let read = read?;
        let said = Opened {
            broken: read.broken,
            members: read.members,
        };
        self.opened.insert(key, said.clone());
        Ok(said)
    }

    /// Those of `paths` that the reader of their format cannot open, each with
    /// the reader's words, and what each archive among them holds. What could
    /// not be checked is said in the log.
    fn unopened(&mut self, desk: &Desk, paths: &[String]) -> (Vec<String>, Vec<String>) {
        let mut broken = Vec::new();
        let mut archives = Vec::new();
        for path in paths {
            let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
            if !OPENED.contains(&ext.as_str()) {
                continue;
            }
            match self.open(desk, path) {
                Ok(Opened {
                    broken: Some(why), ..
                }) => broken.push(format!("{path}: {why}")),
                Ok(Opened { members, .. }) if members.is_empty() => {}
                Ok(Opened { members, .. }) => {
                    let more = members.len().saturating_sub(MOST_NAMED);
                    let mut names = members[..members.len() - more].join(", ");
                    if more > 0 {
                        names.push_str(&format!(" (and {more} more)"));
                    }
                    archives.push(format!("{path} holds {} files: {names}", members.len()));
                }
                Err(e) => {
                    let line = format!("om-ple: {path} was not opened with its reader: {e}");
                    if self.told.insert(line.clone()) {
                        desk.session.log(&line);
                    }
                }
            }
        }
        (broken, archives)
    }

    /// The files the task names that stood before the run and that the run
    /// has written since. What could not be told is said in the log.
    fn remade(&mut self, desk: &Desk) -> Vec<String> {
        match desk.made(&desk.templates) {
            Ok(made) => made
                .into_iter()
                .filter(|p| desk.templates.contains(p))
                .collect(),
            Err(e) => {
                let line = format!(
                    "om-ple: whether the run changed a file it was given is not known: {e}"
                );
                if self.told.insert(line.clone()) {
                    desk.session.log(&line);
                }
                Vec::new()
            }
        }
    }

    /// Says in the log and the record that a rule was let go, once for each
    /// thing it was let go over, however often `finish` comes again.
    fn waive(&mut self, why: &str) {
        if !self.waived.insert(why.to_string()) {
            return;
        }
        self.desk
            .session
            .log(&format!("om-ple: finish is taken {why}"));
        if let Err(e) = self.desk.board.note("waived", &[("why", why)]) {
            self.desk.session.log(&format!("om-ple: {e}"));
        }
    }

    /// Whether `reason` may refuse once more, at most `most` times.
    fn may(&mut self, reason: &'static str, most: u32) -> bool {
        let count = self.refused.entry(reason).or_default();
        *count += 1;
        *count <= most
    }

    /// Why the lead may not finish, if it may not.
    #[cfg(test)]
    fn lead(&mut self) -> Option<String> {
        self.lead_summary("")
    }

    fn lead_summary(&mut self, summary: &str) -> Option<String> {
        let desk = self.desk.clone();
        let asked = desk.standing();
        if !desk.brigade()
            && crate::team::at_work(&desk).is_some()
            && self.may("active reader", REFUSALS)
        {
            return Some(
                "The independent reader is still working. Call team to wait or stop it.".into(),
            );
        }
        self.unresolved_delivery = crate::quantity::issue(&desk, &desk.session, &asked);
        if let Some(why) = self.unresolved_delivery.clone() {
            let late = self.ends.saturating_duration_since(Instant::now()) < LEAST_LEFT;
            if self.may("scalar delivery", if late { 1 } else { REFUSALS }) {
                return Some(why);
            }
        }
        let (issues, skipped) = crate::delivery::review(&desk, &desk.session, &asked, true);
        for note in skipped {
            if self.told.insert(note.clone()) {
                desk.session
                    .log(&format!("om-ple: inspection incomplete: {note}"));
            }
        }
        if !issues.is_empty() {
            let mut why = issues.join("; ");
            // Retain the document reader's member-level diagnosis alongside
            // the structural failure or recovery notice.
            let (unopened, _) = self.unopened(&desk, &asked);
            if !unopened.is_empty() {
                why.push_str(&format!(" The reader cannot open {}", unopened.join("; ")));
            }
            if self.may("contents", REFUSALS) {
                return Some(format!(
                    "Check the delivered contents before finishing: {why}"
                ));
            }
            self.waive(&format!("with unresolved delivery findings: {why}"));
        }
        match missing(&desk.session, &asked) {
            Err(e) => self.waive(&format!("with the deliverables unchecked: {e}")),
            Ok(missing) if missing.is_empty() => {
                // A file the run was given and has written since is its work too.
                let remade = self.remade(&desk);
                let files = [asked.as_slice(), remade.as_slice()].concat();
                let (broken, unknown) = formats(&desk.session, &files);
                if !unknown.is_empty() {
                    desk.session.log(&format!(
                        "om-ple: format unchecked for {}",
                        unknown.join(", ")
                    ));
                }
                if !broken.is_empty() {
                    let why = broken
                        .iter()
                        .take(5)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join("; ");
                    if self.may("format", REFUSALS) {
                        return Some(format!(
                            "Repair the output and reopen it before finishing: {why}"
                        ));
                    }
                    self.waive(&format!("with unresolved format findings: {why}"));
                }
                let (unopened, archives) = self.unopened(&desk, &files);
                if !unopened.is_empty() {
                    let why = unopened
                        .iter()
                        .take(5)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join("; ");
                    if self.may("reader", REFUSALS) {
                        return Some(format!("The task is not finished: the reader of its format cannot open {why}. A file that cannot be opened is likely to score nothing, whatever it holds. Read it with read_document, mend what the reader names, and call finish again. If another program you ran opens the file without fault, call finish again and say so in the summary."));
                    }
                    self.waive(&format!("though its reader cannot open {why}"));
                } else if !archives.is_empty() && self.may("archive", 1) {
                    return Some(format!("Before the task is finished, look at what is handed in: {}. Only what is in the archive scores. Compare this with every file the task asks to be in it, by exact name and folder. If one is missing, misnamed or in the wrong folder, mend it, make the archive again and call finish again. If it is complete, call finish again.", archives.join("; ")));
                }
                let strewn: Vec<&str> = asked
                    .iter()
                    .filter(|p| !desk.deliverables.contains(p))
                    .map(String::as_str)
                    .collect();
                if !strewn.is_empty() && self.may("folder", 1) {
                    return Some(format!("Before the task is finished: the task names these files without a folder, and they were found here: {}. If that is where the task or the project's own rules want them, call finish again. If not, move them and call finish again.", strewn.join(", ")));
                }
                if files.is_empty() && !desk.templates.is_empty() && self.may("unchanged", 1) {
                    return Some(format!("Before the task is finished: the task names these files, which stood before the run began and stand as they were: {}. No other file it asks for was found. If the task asks you to complete or change one of them, that work is not in the file: do it and call finish again. If they are only inputs and your work is elsewhere, call finish again.", desk.templates.join(", ")));
                }
            }
            Ok(missing) => {
                let missing = missing.join(", ");
                if self.may("missing", REFUSALS) {
                    return Some(format!("The task is not finished: these files the task asks for are missing or empty: {missing}. Work not in the named file scores nothing. Write each at its exact path and in its asked format, check it, then call finish again. If the task does not ask for one of them, call finish again and say so in the summary."));
                }
                self.waive(&format!("with {missing} missing or empty"));
            }
        }
        if desk.brigade() {
            for (reason, least, rule) in [
                ("team", Duration::ZERO, unwaited as Rule),
                ("report", LEAST_LEFT, unreported),
                ("packages", LEAST_LEFT, unbuilt),
                ("integration", Duration::ZERO, unintegrated),
                ("signatures", LEAST_TO_SIGN, unsigned),
            ] {
                let why = match rule(&desk) {
                    Ok(None) => continue,
                    Ok(Some(why)) => why,
                    Err(e) => {
                        self.waive(&format!("with the rule on {reason} unchecked: {e}"));
                        continue;
                    }
                };
                if self.ends.saturating_duration_since(Instant::now()) < least {
                    self.waive(&format!("for want of time, though {why}"));
                } else if self.may(reason, REFUSALS) {
                    return Some(format!("The task is not finished: {why}"));
                } else {
                    self.waive(&format!("though {why}"));
                }
            }
        }
        self.unresolved_evidence = None;
        if desk.board.sitrep().is_some_and(|r| !r.evidence.is_empty()) {
            let mut files = result_files(&desk);
            files.extend(self.remade(&desk));
            files.sort();
            files.dedup();
            let issues = crate::evidence::review(&desk, &files, Some(summary), self.ends);
            if !issues.is_empty() {
                let why = issues
                    .iter()
                    .take(8)
                    .map(|s| s.chars().take(400).collect::<String>())
                    .collect::<Vec<_>>()
                    .join("\n");
                let late = self.ends.saturating_duration_since(Instant::now()) < LEAST_LEFT;
                if self.may("delivery evidence", if late { 1 } else { REFUSALS }) {
                    return Some(format!("Reconcile delivery evidence before finishing. Report genuine failures honestly.\n{why}"));
                }
                self.unresolved_evidence = Some(why.clone());
                self.waive(&format!("with unresolved requirement evidence: {why}"));
            }
        }
        if !desk.brigade() {
            if let Some(why) = self.grounded(&desk) {
                return Some(why);
            }
        }
        if let Some(why) = self.second(&desk) {
            return Some(why);
        }
        let refusal = self.worked(&desk);
        if refusal.is_none() {
            if let Some(why) = &self.unresolved_delivery {
                self.waive(&format!("with unresolved scalar delivery: {why}"));
            }
        }
        refusal
    }

    /// What the lead's own lists still ask: the givens no file holds, and the
    /// hard constraints ([`crate::grounds`], [`crate::constraints`]).
    fn grounded(&mut self, desk: &Desk) -> Option<String> {
        if desk.board.constraints().is_empty()
            && desk.board.worked() > 0
            && !desk.deliverables.is_empty()
            // A filed report names its requirements.
            && desk.board.sitrep().is_none()
        {
            if self.may("no constraint", 1) {
                return Some("Before the task is finished: you filed no hard constraint. Go through the governing documents once more, file what each sets with constraints, check the files handed in against it, and call finish again. If no document sets any, call finish again.".to_string());
            }
            self.waive("with no hard constraint filed");
        }
        if let Some(why) = crate::grounds::unfiled(desk) {
            if self.may("grounds", 1) {
                return Some(format!("Before the task is finished: these givens rest on no file of the task ({why}). Where a document holds the same value, enter the given again under its name with document and quote; where it holds another, enter that under a new name and work what rests on it anew; say in the deliverable what the rest is and why. Then call finish again."));
            }
            self.waive(&format!("with givens that no file holds ({why})"));
        }
        if let Some(why) = crate::constraints::open(desk) {
            let late = self.ends.saturating_duration_since(Instant::now()) < LEAST_LEFT;
            if !late && self.may("constraints", REFUSALS - 1) {
                return Some(format!("The task is not finished: nobody has settled these hard constraints you filed ({why}). Check each against the files handed in, mend what fails, and file its state with what showed it: unmet where it cannot be met. Then call finish again."));
            }
            self.waive(&format!("with hard constraints not settled ({why})"));
        }
        if let Some(why) = crate::constraints::unmet(desk) {
            if self.may("unmet", 1) {
                return Some(format!("Before the task is finished: by your own list these hard constraints are not met ({why}). If any can still be met, meet it. Otherwise make sure the deliverable and your summary say so plainly, and call finish again."));
            }
            self.waive(&format!("with hard constraints said to be unmet ({why})"));
        }
        None
    }

    /// What the calculator still has to do with the files handed in: the
    /// model works no number in its head ([`crate::traced`]).
    fn worked(&mut self, desk: &Desk) -> Option<String> {
        let files = [desk.standing(), self.remade(desk)].concat();
        let numbers = Numbers::of(desk, &files);
        for why in &numbers.unread {
            let line = format!("om-ple: the numbers of {why} were not looked at");
            if self.told.insert(line.clone()) {
                desk.session.log(&line);
            }
        }
        let late = self.ends.saturating_duration_since(Instant::now()) < LEAST_LEFT;
        let pending = open_lines(desk, LEAD);
        if !pending.is_empty() && self.may("open calculations", 1) {
            return Some(format!("These calculations have no grounded second route: {}. Recheck the ones used in the answer from independent inputs. Exclude unused lines.", pending.join(", ")));
        }
        let resting = numbers.resting(desk, pending);
        if !resting.is_empty() {
            let resting = resting.join(", ");
            if !late && self.may("resting", REFUSALS - 1) {
                return Some(format!("The task is not finished: the files hold the values of these calculations, and none has a second route that stands on checked inputs: {resting}. Recheck each in calc by another route from values read in the sources, and correct the files where it differs."));
            }
            self.waive(&format!(
                "with values handed in and not rechecked: {resting}"
            ));
        }
        if desk.board.worked() == 0 {
            // A task that asks for no number must be able to end.
            let most = if desk.settings.adaptive && !desk.brigade() {
                u32::from(
                    !late
                        && self.unresolved_delivery.is_none()
                        && self.unresolved_evidence.is_none(),
                )
            } else if numbers.is_empty() || late {
                1
            } else {
                REFUSALS
            };
            if self.may("calculator", most) {
                return Some("Not one number of this task was worked in the calc tool. Enter the values you read as givens with their sources, work every engineering quantity you hand in there, recheck it by a second route, and correct the files where they differ. If the task asks for no number, call finish again.".to_string());
            }
            self.waive(&format!(
                "with no line worked in the calculator and {} numbers in the files",
                numbers.len()
            ));
        } else if let Some((count, named)) = numbers.untraced(desk) {
            if !late && self.may("untraced", 1) {
                return Some(format!("Before the task is finished: {count} of the {} numbers in the files handed in are in no line of your workbook and not in the task's words: {named}. Each must be read from a source or worked by a program, never in your head. Work in calc those you cannot name the source or the program of, correct the files where they differ, and call finish again. If all of them have one, call finish again.", numbers.len()));
            }
            self.waive(&format!(
                "with {count} of {} numbers in no line of the workbook",
                numbers.len()
            ));
        }
        None
    }

    /// What the second route still asks of the lead ([`crate::second`]).
    fn second(&mut self, desk: &Desk) -> Option<String> {
        if second::unworked(desk) {
            if self.ends.saturating_duration_since(Instant::now()) < second::LEAST {
                self.waive("for want of time, though no second route was worked");
            } else if self.may("second route", REFUSALS) {
                return Some("The task is not finished: nobody has worked it again without seeing your answer, and your own rechecks start from the inputs you read. Bring the files to a version you stand behind and call second_route.".to_string());
            } else {
                self.waive("though no second route was worked");
            }
            return None;
        }
        match second::differs(desk) {
            Ok(None) => None,
            Ok(Some(lines)) if self.may("differences", 1) => Some(format!(
                "These values of your files still differ from the second route:\n{lines}Correct what you have not settled from the source. For each value of yours that stands, say in the summary which words of which source settle it; then call finish again. The final answer lists what differs."
            )),
            Ok(Some(_)) => {
                self.waive("though values differ from the second route");
                None
            }
            Err(e) => {
                self.waive(&format!("with the second route uncompared: {e}"));
                None
            }
        }
    }

    fn child(&mut self, packet: &Packet, summary: &[u8]) -> Result<(), String> {
        let desk = self.desk.clone();
        // Any of them may hand its work back with the reason.
        if summary.trim_ascii_start().starts_with(BLOCKED.as_bytes()) {
            return Ok(());
        }
        match packet.role {
            Role::Engineer if packet.owns.is_empty() => Ok(()),
            Role::Engineer => {
                let checked = workspace::check(&desk, packet)
                    .map_err(|e| format!("The package's check could not be run: {e}"))?;
                if !checked.passed {
                    return Err(format!("The package is not handed in. {}", checked.said));
                }
                let unfit = workspace::unfit(&desk.session, packet)?;
                if !unfit.is_empty() {
                    return Err(format!(
                        "The package is not handed in: {}",
                        unfit.join("; ")
                    ));
                }
                let issues = crate::delivery::package(&desk, packet);
                if !issues.is_empty() {
                    return Err(format!("Check package contents: {}", issues.join("; ")));
                }
                let sums = workspace::sums(&desk.session, &packet.root, &packet.owns)?;
                let (_, stale) = spreadsheets(&desk, &sums)?;
                if !stale.is_empty() {
                    return Err(format!(
                        "The package is not handed in: {} is no longer what the calculator writes from your workbook. Export it again with calc.",
                        stale.join(", ")
                    ));
                }
                if books_of(&desk, &packet.agent())?.is_empty() && self.may("calculator", 1) {
                    return Err(UNWORKED.to_string());
                }
                let open = open_lines(&desk, &packet.agent());
                // Once: a line never changes, so a wrong one stays open.
                if !open.is_empty() && self.may("workbook", 1) {
                    return Err(format!(
                        "The package is not handed in: these lines of your workbook have no second route yet: {}. Recheck each one the files rest on, correct the files where it differs, and say in your report which lines are set aside; those who sign are shown what is still open.",
                        open.join(", ")
                    ));
                }
                Ok(())
            }
            Role::Second if packet.owns.is_empty() => Ok(()),
            Role::Second => {
                let unfit = workspace::unfit(&desk.session, packet)?;
                let placed: Vec<String> = packet.owns.iter().map(|p| packet.place(p)).collect();
                let broken = if unfit.is_empty() {
                    let mut issues = formats(&desk.session, &placed).0;
                    issues.extend(crate::delivery::package(&desk, packet));
                    issues
                } else {
                    unfit
                };
                if broken.is_empty() {
                    return Ok(());
                }
                let broken = broken.join("; ").replace(&packet.root, "");
                Err(format!("Your work is not handed in: {broken}"))
            }
            Role::Reader if desk.board.asked().is_empty() => Ok(()),
            Role::Reader => Err(format!(
                "You have filed no reading yet: call file_givens with every one of these, then finish: {}",
                desk.board.asked().join(", ")
            )),
            Role::Signer(seat) => match desk.board.filed(&packet.scope, seat) {
                Some(filed) if filed.sums == packet.sums => Ok(()),
                _ => Err(
                    "You have neither signed nor filed a fault: use your tool for it, then finish."
                        .to_string(),
                ),
            },
        }
    }
}

/// Agents still at work are stopped when the lead ends.
fn unwaited(desk: &Desk) -> Result<Option<String>, String> {
    Ok(crate::team::at_work(desk).map(|names| {
        format!(
            "the team is still at work ({}). Call team to wait for it, or stop what is no longer needed",
            names.join(", ")
        )
    }))
}

/// Why an engineer that never used the calculator is sent back, once.
const UNWORKED: &str = "The package is not handed in: Nothing of this package was worked in the calculator, and its gate asks for every quantity there. Enter the values you read as givens with their sources, work the quantities you hand in with calc, and recheck each by a second route. What only a program can work (a matrix, steps in time, a search) goes in as a given whose source is that program, and calc proves it another way: an equilibrium, a limiting case, the governing check. Correct the files where they differ. If the files hold no quantity, say so and finish again.";

/// The names of an agent's lines that may not be used yet.
fn open_lines(desk: &Desk, agent: &str) -> Vec<String> {
    desk.board
        .books()
        .into_iter()
        .filter(|((of, _), _)| of == agent)
        .filter_map(|(_, text)| om_calc::Book::read(&text).ok())
        .flat_map(|book| book.open().into_iter().map(|(name, _)| name))
        .collect()
}

/// A rule of the brigade over the whole task: why it is not met, if it is not.
type Rule = fn(&Desk) -> Result<Option<String>, String>;

fn unreported(desk: &Desk) -> Result<Option<String>, String> {
    Ok(desk.board.sitrep().is_none().then(|| {
        "there is no master report. File it with sitrep: the objective, every requirement, every given with its source.".to_string()
    }))
}

fn unbuilt(desk: &Desk) -> Result<Option<String>, String> {
    let files = unpackaged(desk);
    Ok((!files.is_empty()).then(|| {
        format!(
            "no package of the brigade made {}. Give the work out with delegate, each file to one owner with a check that fails when it is wrong, and integrate what is certified; what you wrote already can be an input of the package.",
            files.join(", ")
        )
    }))
}

fn unintegrated(desk: &Desk) -> Result<Option<String>, String> {
    let waiting = desk.board.waiting();
    Ok((!waiting.is_empty()).then(|| {
        format!(
            "these packages are certified and not integrated: {}.",
            waiting.join(", ")
        )
    }))
}

fn unsigned(desk: &Desk) -> Result<Option<String>, String> {
    let sums = workspace::sums(&desk.session, "", &result_files(desk))?;
    let left = desk.board.unsigned(RESULT, &WHOLE, &sums);
    Ok((!sums.is_empty() && !left.none()).then(|| {
        format!(
            "the files as they are now are not signed off. {}. Put right what is open, then call sign_off.",
            left.words().join("; ")
        )
    }))
}

impl VerifierPort for FinishGate {
    /// Never an `Err`: the loop would end the run with no answer over it.
    fn verify(&mut self, _name: &[u8], summary: &[u8]) -> Result<VerifyAnswer, OmError> {
        let refused = match self.packet.clone() {
            None => self.lead_summary(&String::from_utf8_lossy(summary)),
            Some(packet) => self.child(&packet, summary).err(),
        };
        Ok(match refused {
            None if self.unresolved_delivery.is_some() => {
                VerifyAnswer::Pass(b"partial: unresolved scalar delivery".to_vec())
            }
            None if self.unresolved_evidence.is_some() => {
                VerifyAnswer::Pass(b"partial: unresolved delivery evidence".to_vec())
            }
            None => VerifyAnswer::Pass(b"passed".to_vec()),
            Some(why) => VerifyAnswer::Fail(why.into_bytes()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Seat;
    use crate::givens::Standing;
    use crate::stand::{self, archive, with_readers, Stand};

    fn gate(stand: &Stand, ends: Instant) -> FinishGate {
        FinishGate::new(stand.desk.clone(), None, ends)
    }

    fn later() -> Instant {
        Instant::now() + Duration::from_secs(3600)
    }

    const REPORT: &str = r#"{"objective": "o", "environment": "e",
        "requirements": [{"id": "R1", "text": "a", "check": "c1"},
            {"id": "R2", "text": "b", "check": "c2"}, {"id": "R3", "text": "c", "check": "c3"}],
        "givens": [{"name": "q", "what": "w", "value": "5", "unit": "kPa", "document": "brief",
            "place": "p", "quote": "5 kPa"},
            {"name": "r", "what": "w", "value": "7", "unit": "m", "document": "brief",
            "place": "p", "quote": "7 m"}]}"#;

    /// A file whose bytes end early, or that no reader of its kind can take,
    /// is named; a good one and one of a kind that is not looked at are not.
    #[test]
    fn preflight_names_the_rows_of_a_register_nobody_could_look_up() {
        let mut lab = crate::stand::desk("Write register.csv");
        let path = lab.file(
            "register.csv",
            b"item,document,clause,value\nA,CR-1,8,5 %\nB,CR-1,9,0.3\n",
        );
        lab.change().deliverables = vec![path];
        let said = preflight(&lab.desk, &lab.desk.session);
        assert!(said.contains("Register: register.csv row 2: 5 %"), "{said}");
        assert!(!said.contains("row 3"), "{said}");
    }

    #[test]
    fn a_file_that_is_not_of_its_kind_is_named() {
        let stand = stand::desk("t");
        let long = [b"%PDF-1.7\n%%EOF".as_slice(), &[b' '; 2000]].concat();
        for (name, bytes, broken, unknown) in [
            ("a.json", b"{\"a\":1}".as_slice(), false, false),
            ("b.json", b"{", true, false),
            ("c.jsonl", b"1\n\n  \n{\"a\":2}\n", false, false),
            ("d.jsonl", b"1\n{\n", true, false),
            ("e.pdf", b"%PDF-1.7\nx\n%%EOF\n", false, false),
            ("f.pdf", b"%PDF-1.7\n", true, false),
            ("g.pdf", b"x\n%%EOF\n", true, false),
            ("h.pdf", &long, true, false),
            ("i.docx", b"PK\x03\x04..PK\x05\x06rest", false, false),
            ("j.zip", b"PK\x03\x04", true, false),
            ("k.txt", b"{", false, false),
            ("l.json", b"", true, false),
            ("cut-m.json", b"{", false, true),
        ] {
            let path = stand.file(name, bytes);
            let (b, u) = formats(&stand.desk.session, std::slice::from_ref(&path));
            assert_eq!(!b.is_empty(), broken, "{name}: {b:?}");
            assert_eq!(!u.is_empty(), unknown, "{name}: {u:?}");
        }
        let gone = format!("{}/gone.json", stand.app());
        assert_eq!(formats(&stand.desk.session, &[gone]).1.len(), 1);
    }

    /// Each rule of the brigade speaks where it is not met, and only there.
    #[test]
    fn a_rule_of_the_brigade_speaks_only_where_it_is_not_met() {
        let mut stand = stand::desk("t");
        let desk = &stand.desk;
        assert!(unreported(desk).unwrap().is_some());
        assert!(unbuilt(desk).unwrap().is_none());
        assert!(unintegrated(desk).unwrap().is_none());
        // No file is asked for, so there is nothing to sign.
        assert!(unsigned(desk).unwrap().is_none());

        let out = stand.file("out.csv", b"1\n");
        stand.change().deliverables = vec![out.clone()];
        stand.report(REPORT);
        assert!(unreported(&stand.desk).unwrap().is_none());
        assert!(unbuilt(&stand.desk).unwrap().unwrap().contains(&out));
        stand.package("p", &[&out], &["R1"], State::Certified("s".into()));
        assert!(unintegrated(&stand.desk).unwrap().unwrap().contains("p"));
        stand.package("p", &[&out], &["R1"], State::Integrated("s".into()));
        assert!(unbuilt(&stand.desk).unwrap().is_none());
        assert!(unintegrated(&stand.desk).unwrap().is_none());

        assert!(unsigned(&stand.desk).unwrap().is_some());
        let sums = workspace::sums(&stand.desk.session, "", &[out]).unwrap();
        for seat in [Seat::Auditor, Seat::Qa] {
            stand
                .desk
                .board
                .sign(RESULT, seat, &sums, Vec::new())
                .unwrap();
        }
        assert!(unsigned(&stand.desk).unwrap().is_none());
    }

    /// A rule that is not met refuses three times; with its time gone, a rule
    /// that needs time is let go and one that needs none still holds.
    #[test]
    fn a_rule_holds_as_long_as_there_is_time_for_it() {
        let mut stand = stand::desk("t");
        stand.change().settings.subagents = 2;
        stand.package("p", &[], &[], State::Certified("s".into()));
        let mut late = gate(&stand, Instant::now());
        for _ in 0..REFUSALS {
            let why = late.lead().unwrap();
            assert!(why.contains("not integrated"), "{why}");
        }
        let waived = stand.record("waived").join("\n");
        assert!(waived.contains("want of time") && waived.contains("master report"));
        // Spent: let go, and on to the calculator, which is asked for once.
        assert!(late.lead().unwrap().contains("calc tool"));
        assert_eq!(late.lead(), None);
        let lines = stand.record("waived").len();
        assert_eq!(late.lead(), None);
        assert_eq!(stand.record("waived").len(), lines, "said once each");

        let why = gate(&stand, later()).lead().unwrap();
        assert!(why.contains("master report"), "{why}");
    }

    /// Twelve of the 29 briefs of the dev set ask for one archive. Its end
    /// mark says nothing of what is in it: each file in it is opened, and the
    /// lead is shown once what it holds.
    #[test]
    fn an_archive_is_opened_with_every_file_in_it() {
        let mut stand = stand::desk("t");
        with_readers(&mut stand);
        let table: &[u8] = b"member,kN\nB1,12.5\n";
        let out = stand.file(
            "out/pack.zip",
            &archive(&[("pack/loads.csv", table), ("pack/result.json", b"{\"a\": ")]),
        );
        stand.change().deliverables = vec![out.clone()];
        let mut gate = gate(&stand, later());
        let why = gate.lead().unwrap();
        for part in [
            "cannot open",
            "1 of its 2 files",
            "pack/result.json: it is not JSON",
        ] {
            assert!(why.contains(part), "{part:?} is not in {why}");
        }
        // Mended: now the lead is shown what is handed in, once.
        stand.file(
            "out/pack.zip",
            &archive(&[
                ("pack/loads.csv", table),
                ("pack/result.json", b"{\"a\": 1}"),
            ]),
        );
        let why = gate.lead().unwrap();
        let holds = format!("{out} holds 2 files: pack/loads.csv, pack/result.json");
        assert!(why.contains(&holds), "{why}");
        assert!(gate.lead().unwrap().contains("calc tool"));
        // A file cut short is no archive.
        let whole = archive(&[("a.csv", table)]);
        stand.file(
            "out/pack.zip",
            &[&whole[..whole.len() - 30], &whole[whole.len() - 22..]].concat(),
        );
        let why = FinishGate::new(stand.desk.clone(), None, later())
            .lead()
            .unwrap();
        assert!(
            why.contains("restored prior archive") && why.contains("pack.zip"),
            "{why}"
        );
    }

    /// An archive of more files than the lead is shown names the first
    /// [`MOST_NAMED`] and counts the rest.
    #[test]
    fn a_large_archive_names_its_first_files_and_counts_the_rest() {
        let mut stand = stand::desk("t");
        with_readers(&mut stand);
        let names: Vec<String> = (0..=MOST_NAMED)
            .map(|i| format!("pack/n{i:02}.md"))
            .collect();
        let files: Vec<(&str, &[u8])> = names.iter().map(|n| (n.as_str(), &b"# n\n"[..])).collect();
        let out = stand.file("out/pack.zip", &archive(&files));
        stand.change().deliverables = vec![out.clone()];
        let why = gate(&stand, later()).lead().unwrap();
        let shown = names[..MOST_NAMED].join(", ");
        let holds = format!("{out} holds {} files: {shown} (and 1 more)", MOST_NAMED + 1);
        assert!(why.contains(&holds), "{why}");
        assert!(!why.contains(&names[MOST_NAMED]), "{why}");
    }

    /// A file the task names that stood before the run is an input or a form
    /// to fill in. Unchanged, with nothing else asked for, it is put to the
    /// lead once; written by the run, it is held to what a new file is.
    #[test]
    fn a_file_the_task_gave_is_looked_at_once_the_run_has_written_it() {
        let mut stand = stand::desk("t");
        let form = stand.file("model.json", b"{\"walls\": []}");
        let opening = workspace::Opening::read(&stand.desk.session, &stand.app()).unwrap();
        stand.change().opening = opening;
        stand.change().templates = vec![form.clone()];
        let mut gate = gate(&stand, later());
        let why = gate.lead().unwrap();
        assert!(
            why.contains("stand as they were") && why.contains(&form),
            "{why}"
        );
        // Said once: an input is no reason to hold the run.
        assert!(gate.lead().unwrap().contains("calc tool"));

        std::thread::sleep(Duration::from_millis(20));
        stand.file("model.json", b"{\"walls\": [");
        let mut gate = FinishGate::new(stand.desk.clone(), None, later());
        for _ in 0..REFUSALS {
            let why = gate.lead().unwrap();
            assert!(why.contains("model.json: JSON decode failed"), "{why}");
        }
        std::thread::sleep(Duration::from_millis(20));
        stand.file("model.json", b"{\"walls\": [1]}");
        let mut gate = FinishGate::new(stand.desk.clone(), None, later());
        assert!(gate.lead().unwrap().contains("calc tool"));
    }

    /// A file named without a folder is handed in wherever the working
    /// directory holds it, and is read there; the lead is told once where.
    #[test]
    fn a_file_named_without_a_folder_may_lie_in_one() {
        let mut stand = stand::desk("t");
        let out = format!("{}/out.json", stand.app());
        stand.change().deliverables = vec![out.clone()];
        stand.change().loose = vec![out];
        let mut gate = gate(&stand, later());
        assert!(gate.lead().unwrap().contains("missing or empty"));
        stand.file("Estimates/out.json", b"{");
        assert!(gate.lead().unwrap().contains("JSON decode failed"));
        let there = stand.file("Estimates/out.json", b"{}");
        let why = gate.lead().unwrap();
        assert!(why.contains("without a folder") && why.contains(&there));
        assert!(gate.lead().unwrap().contains("calc tool"));
    }

    #[test]
    fn a_missing_deliverable_refuses_three_times() {
        let mut stand = stand::desk("t");
        let out = format!("{}/out.csv", stand.app());
        stand.change().deliverables = vec![out];
        let mut gate = gate(&stand, later());
        for _ in 0..REFUSALS {
            assert!(gate.lead().unwrap().contains("missing or empty"));
        }
        assert!(gate.lead().unwrap().contains("calc tool"));
    }

    #[test]
    fn adaptive_solo_limits_calculator_friction_and_records_waivers() {
        let mut lab = stand::desk("Write measurements from the CAD program.");
        let out = lab.file("out.json", br#"{"width":10,"length":30}"#);
        lab.change().deliverables = vec![out];
        lab.change().settings.adaptive = true;
        lab.change().settings.subagents = 3;
        let mut regular = gate(&lab, later());
        assert!(regular.lead().unwrap().contains("calc tool"));
        assert_eq!(regular.lead(), None);
        let mut late = gate(&lab, Instant::now() + Duration::from_secs(60));
        assert_eq!(late.lead(), None);
        assert!(lab.record("waived").join("").contains("no line worked"));
    }

    #[test]
    fn unresolved_scalar_is_bounded_and_never_reported_as_clean() {
        let mut lab = stand::desk("Write mass, unit, source and accepted in shipment.json.");
        let out = lab.file(
            "shipment.json",
            br#"{"mass":3,"unit":"kg","source":"a","accepted":true}"#,
        );
        lab.change().deliverables = vec![out];
        lab.change().settings.adaptive = true;
        lab.change().settings.subagents = 3;
        lab.report(r#"{"objective":"Check mass","environment":"lab","requirements":[{"id":"R1","text":"mass","check":"mass <= 5 kg"}],"open":["no givens"]}"#);
        let mut g = gate(&lab, later());
        for _ in 0..REFUSALS {
            assert!(g.lead().unwrap().contains("compatible calc"));
        }
        assert_eq!(g.lead(), None);
        assert!(g.unresolved_delivery.is_some());
        assert!(lab
            .record("waived")
            .join("")
            .contains("unresolved scalar delivery"));
    }

    /// The model works no number in its head: as long as the files hold
    /// numbers the calculator is asked for again, then the lines they rest on
    /// need a second route, and the numbers of no line are named once.
    #[test]
    fn the_numbers_of_the_files_are_set_beside_the_workbook() {
        let mut stand = stand::desk("Use a snow load of 1.35 kPa.");
        let out = stand.file(
            "out.json",
            br#"{"load_kPa": 1.35, "moment_kNm": 62.5, "shear_kN": 88.8, "bolts": 4}"#,
        );
        stand.change().deliverables = vec![out];
        let mut unworked = gate(&stand, later());
        for _ in 0..REFUSALS {
            assert!(unworked.lead().unwrap().contains("calc tool"));
        }
        assert_eq!(unworked.lead(), None);
        let waived = stand.record("waived").join("");
        assert!(waived.contains("no line worked in the calculator and 4 numbers"));

        let mut book = om_calc::Book::new();
        let mut text = String::new();
        for json in [
            r#"{"given": "w", "value": "5", "unit": "kN/m", "source": "s"}"#,
            r#"{"given": "l", "value": "10", "unit": "m", "source": "s"}"#,
            r#"{"given": "k", "value": "8", "source": "s"}"#,
            r#"{"line": "m", "formula": "w*l*l/k", "unit": "kN*m", "why": "beam"}"#,
        ] {
            let node = om_json::parse(json.as_bytes()).unwrap();
            let entry = om_calc::Entry::from_json(&node, json.as_bytes()).unwrap();
            let shown = book.add(&entry).unwrap();
            text.push_str(&format!("{}\n", entry.to_json(&shown)));
        }
        stand.desk.board.book(LEAD, "/b.jsonl", &text);
        stand.desk.board.add_worked(4);
        let mut open = gate(&stand, later());
        // Numbers were worked and no document's limit was filed.
        assert!(open.lead().unwrap().contains("filed no hard constraint"));
        let why = open.lead().unwrap();
        assert!(why.contains("no grounded second route: m"), "{why}");
        for _ in 1..REFUSALS {
            let why = open.lead().unwrap();
            assert!(
                why.contains("the files hold the values") && why.contains(": m."),
                "{why}"
            );
        }
        // The load stands in the task's words, the moment in the workbook,
        // and four is a count.
        let why = open.lead().unwrap();
        assert!(
            why.contains("1 of the 4 numbers") && why.contains("shear_kN = 88.8"),
            "{why}"
        );
        assert!(
            !why.contains("moment") && !why.contains("load_kPa"),
            "{why}"
        );
        assert_eq!(open.lead(), None);
        assert!(stand
            .record("waived")
            .join("")
            .contains("1 of 4 numbers in no line"));
    }

    /// The second route is asked for while there is time for it, and what it
    /// differs in is put to the lead once.
    #[test]
    fn the_second_route_is_asked_for_and_its_differences_shown_once() {
        let mut stand = stand::desk("t");
        let out = stand.file("out.json", b"{\"kN\": 10}");
        stand.change().deliverables = vec![out.clone()];
        stand.change().settings.blind_check = true;
        let mut asked = gate(&stand, later());
        for _ in 0..REFUSALS {
            assert!(asked.lead().unwrap().contains("second_route"));
        }
        assert!(asked.lead().unwrap().contains("calc tool"));
        let mut late = gate(&stand, Instant::now() + Duration::from_secs(60));
        assert!(late.lead().unwrap().contains("calc tool"));
        assert!(stand.record("waived").join("").contains("second route"));

        *stand.desk.second.lock().unwrap() = Some(second::Second::of(&out, "{\"kN\": 20}"));
        let mut gate = gate(&stand, later());
        assert!(gate
            .lead()
            .unwrap()
            .contains("differ from the second route"));
        assert!(gate.lead().unwrap().contains("calc tool"));
        assert!(stand.record("waived").join("").contains("values differ"));
    }

    /// An agent's finish is taken when its own condition is met.
    #[test]
    fn each_role_finishes_on_its_own_condition() {
        let stand = stand::desk("t");
        let out = format!("{}/out.csv", stand.app());
        let owns = std::slice::from_ref(&out);
        // A command finds no link to follow where it was given no path.
        std::os::unix::fs::symlink("nowhere", format!("{}/a-link", stand.app())).unwrap();
        let mut gate = gate(&stand, later());

        for role in [Role::Engineer, Role::Second] {
            let none = stand.packet("none", role, &[], "false");
            assert_eq!(gate.child(&none, b"done"), Ok(()), "{role:?}");
        }
        let fails = stand.packet("fails", Role::Engineer, owns, "false");
        assert!(gate
            .child(&fails, b"done")
            .unwrap_err()
            .contains("not handed in"));
        assert_eq!(gate.child(&fails, b" BLOCKED: no file"), Ok(()));

        let works = stand.packet("works", Role::Engineer, owns, "true");
        let why = gate.child(&works, b"done").unwrap_err();
        assert!(why.contains("missing or empty"), "{why}");
        std::fs::write(works.place(&out), b"1").unwrap();
        let why = gate.child(&works, b"done").unwrap_err();
        assert!(why.contains("calculator"), "{why}");
        assert_eq!(gate.child(&works, b"done"), Ok(()));

        let second = stand.packet("second", Role::Second, owns, "");
        assert!(gate.child(&second, b"done").is_err());
        std::fs::write(second.place(&out), b"1").unwrap();
        assert_eq!(gate.child(&second, b"done"), Ok(()));

        let reader = stand.packet("reader", Role::Reader, &[], "");
        assert_eq!(gate.child(&reader, b"done"), Ok(()));
        stand.desk.board.ask(vec!["q".to_string()]);
        assert!(gate.child(&reader, b"done").unwrap_err().contains("q"));

        let signer = stand.packet("p", Role::Signer(Seat::Qa), &[], "");
        assert!(gate.child(&signer, b"done").is_err());
        stand
            .desk
            .board
            .sign("p", Seat::Qa, "old", Vec::new())
            .unwrap();
        assert!(gate.child(&signer, b"done").is_err());
        stand
            .desk
            .board
            .sign("p", Seat::Qa, "s1", Vec::new())
            .unwrap();
        assert_eq!(gate.child(&signer, b"done"), Ok(()));
    }

    /// What the lead is shown before it finishes names each thing still open.
    #[test]
    fn the_preflight_names_what_is_open_and_nothing_else() {
        let mut stand = stand::desk("t");
        let out = stand.file("out.json", b"{");
        let gone = format!("{}/gone.csv", stand.app());
        stand.change().deliverables = vec![out.clone(), gone.clone()];
        stand.report(REPORT);
        stand.desk.board.stand("r", Standing::Confirmed).unwrap();
        stand.package("a", &[], &["R1"], State::Integrated("s".into()));
        stand.package("b", &[], &["R2"], State::Certified("s".into()));
        let said = preflight(&stand.desk, &stand.desk.session);
        for named in [
            format!("Missing or empty: {gone}"),
            format!("{out}: JSON decode failed"),
            "Not certified: q".to_string(),
            "R2 has no integrated".to_string(),
            "R3 has no integrated".to_string(),
        ] {
            assert!(said.contains(&named), "{named}\n{said}");
        }
        for silent in [
            "R1 has no",
            "Not certified: r",
            &format!("Missing or empty: {out}"),
        ] {
            assert!(!said.contains(silent), "{silent}\n{said}");
        }
    }
}
