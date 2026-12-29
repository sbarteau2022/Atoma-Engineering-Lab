//! What a `finish` must pass, for each kind of agent.
//!
//! Provenance: written in this repository (packets DELIV-1, 2026-12-25, and
//! BRIGADE-PLE, 2026-12-27). No source file is carried.
//!
//! - The lead: every deliverable is there, and the reader of its format opens
//!   it as it is now ([`OPENED`]); then, for a lead with a brigade,
//!   there is a master report, every deliverable came from a package of the
//!   brigade, nothing certified is left out of the real folder, and the
//!   auditor and QA have signed the files as they are now; and some number was
//!   worked in the calculator.
//! - An engineer: the package's check passes in its workspace, what it owns is
//!   written, and its workbook's open lines were pointed out to it. Or it hands
//!   the package back as BLOCKED.
//! - A signer: it filed what it found on the files it was given, or that there
//!   is nothing.
//!
//! The lead is refused [`REFUSALS`] times for each reason and not for ever: a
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
const OPENED: [&str; 7] = ["csv", "docx", "dxf", "ifc", "pdf", "xlsm", "xlsx"];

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

/// Lead-only observation. Coverage is a routing hint, not proof of compliance.
pub(crate) fn preflight(desk: &Desk, session: &Session) -> String {
    let files = result_files(desk);
    let mut findings = Vec::new();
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
            findings.extend(
                unknown
                    .into_iter()
                    .map(|p| format!("Check with its reader: {p}")),
            );
        }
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
            if !packages
                .values()
                .any(|p| matches!(p.state, State::Integrated(_)) && p.requirements.contains(&r.id))
            {
                findings.push(format!(
                    "{} has no integrated package. Check directly: {}",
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
    let mut text = format!("{} tracked paths, {} findings. File checks cover sizes, JSON syntax and PDF/ZIP markers only. Verify contents and hard constraints independently.", files.len(), findings.len());
    for finding in findings.iter().take(24) {
        text.push_str("\n- ");
        text.extend(finding.chars().take(400));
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
    /// What the reader said of each version of a deliverable it was run on:
    /// path and SHA-256, and why it could not open it, if it could not.
    opened: BTreeMap<String, Option<String>>,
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
            opened: BTreeMap::new(),
            told: BTreeSet::new(),
        }
    }

    /// Why the reader of its format cannot open `path` as it is now, if it
    /// cannot. An `Err` is a check that could not be made, and says nothing of
    /// the file.
    fn open(&mut self, desk: &Desk, path: &str) -> Result<Option<String>, String> {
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
        let broken = read?.broken;
        self.opened.insert(key, broken.clone());
        Ok(broken)
    }

    /// The deliverables that the reader of their format cannot open, each with
    /// the reader's words. What could not be checked is said in the log.
    fn unopened(&mut self, desk: &Desk) -> Vec<String> {
        let mut broken = Vec::new();
        for path in &desk.deliverables {
            let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
            if !OPENED.contains(&ext.as_str()) {
                continue;
            }
            match self.open(desk, path) {
                Ok(None) => {}
                Ok(Some(why)) => broken.push(format!("{path}: {why}")),
                Err(e) => {
                    let line = format!("om-ple: {path} was not opened with its reader: {e}");
                    if self.told.insert(line.clone()) {
                        desk.session.log(&line);
                    }
                }
            }
        }
        broken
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
    fn lead(&mut self) -> Option<String> {
        let desk = self.desk.clone();
        match missing(&desk.session, &desk.deliverables) {
            Err(e) => self.waive(&format!("with the deliverables unchecked: {e}")),
            Ok(missing) if missing.is_empty() => {
                let (broken, unknown) = formats(&desk.session, &desk.deliverables);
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
                let unopened = self.unopened(&desk);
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
        if desk.settings.subagents > 0 {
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
        if let Some(why) = self.second(&desk) {
            return Some(why);
        }
        let pending = open_lines(&desk, LEAD);
        if !pending.is_empty() && self.may("open calculations", 1) {
            return Some(format!("These calculations have no grounded second route: {}. Recheck the ones used in the answer from independent inputs. Exclude unused lines.", pending.join(", ")));
        }
        if desk.board.worked() == 0 {
            if self.may("calculator", 1) {
                return Some("Not one number of this task was worked in the calc tool. Enter the values you read as givens with their sources, work every engineering quantity you hand in there, recheck it by a second route, and correct the files where they differ. If the task asks for no number, call finish again.".to_string());
            }
            self.waive("with no line worked in the calculator");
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
                    formats(&desk.session, &placed).0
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
            None => self.lead(),
            Some(packet) => self.child(&packet, summary).err(),
        };
        Ok(match refused {
            None => VerifyAnswer::Pass(b"passed".to_vec()),
            Some(why) => VerifyAnswer::Fail(why.into_bytes()),
        })
    }
}
