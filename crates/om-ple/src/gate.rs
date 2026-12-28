//! What a `finish` must pass, for each kind of agent.
//!
//! Provenance: written in this repository (packets DELIV-1, 2026-12-25, and
//! BRIGADE-PLE, 2026-12-27). No source file is carried.
//!
//! - The lead: every deliverable is there; then, for a lead with a brigade,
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

use crate::board::RESULT;
use crate::delegate::{result_files, spreadsheets, unpackaged, LEAST_LEFT, LEAST_TO_SIGN, WHOLE};
use crate::deliverables::missing;
use crate::packet::{Packet, Role, BLOCKED};
use crate::plan::Desk;
use crate::workspace;
use om_harness::{VerifierPort, VerifyAnswer};
use om_ir::OmError;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The name the plan gives a [`FinishGate`].
pub const FINISH_GATE: &[u8] = b"finish_gate";
/// How often the lead's finish is refused for one reason.
pub const REFUSALS: u32 = 3;

/// Asked by the loop at each `finish` of an agent.
pub struct FinishGate {
    desk: Arc<Desk>,
    /// `None` is the lead.
    packet: Option<Packet>,
    /// When the agent's work ends.
    ends: Instant,
    /// How often each reason has refused it.
    refused: BTreeMap<&'static str, u32>,
}

impl FinishGate {
    pub fn new(desk: Arc<Desk>, packet: Option<Packet>, ends: Instant) -> FinishGate {
        FinishGate {
            desk,
            packet,
            ends,
            refused: BTreeMap::new(),
        }
    }

    /// Says in the log and the record that a rule was let go.
    fn waive(&self, why: &str) {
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
            Ok(missing) if missing.is_empty() => {}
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
                ("report", LEAST_LEFT, unreported as Rule),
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
        if desk.board.worked() == 0 {
            if self.may("calculator", 1) {
                return Some("Not one number of this task was worked in the calc tool. Enter the values you read as givens with their sources, work every engineering quantity you hand in there, recheck it by a second route, and correct the files where they differ. If the task asks for no number, call finish again.".to_string());
            }
            self.waive("with no line worked in the calculator");
        }
        None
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
