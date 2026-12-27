//! What a `finish` must pass, for each kind of agent.
//!
//! Provenance: written in this repository (packets DELIV-1, 2026-12-25, and
//! BRIGADE-PLE, 2026-12-27). No source file is carried.
//!
//! - The lead: every deliverable is there; then, for a lead with a brigade,
//!   nothing certified is left out of the real folder, an auditor has read the
//!   files as they are now, and no blocking or major finding is open; and some
//!   number was worked in the calculator.
//! - An engineer: the package's check passes in its workspace and what it owns
//!   is written. Or it hands the package back as BLOCKED.
//! - QA: it signed the package or returned it.
//! - The auditor: it filed its findings, or that there are none.
//!
//! The lead is refused [`REFUSALS`] times for each reason and not for ever: a
//! run that cannot satisfy a rule must still be able to end. What is waived
//! is a line of the board's record and of the log.

use crate::board::State;
use crate::delegate::{audited_files, Packet, Role, BLOCKED, LEAST_FOR_AUDIT};
use crate::deliverables::missing;
use crate::plan::Desk;
use crate::workspace;
use om_harness::{VerifierPort, VerifyAnswer};
use om_ir::OmError;
use std::sync::Arc;
use std::time::Instant;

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
    missing: u32,
    brigade: u32,
    uncalculated: u32,
}

impl FinishGate {
    pub fn new(desk: Arc<Desk>, packet: Option<Packet>, ends: Instant) -> FinishGate {
        FinishGate {
            desk,
            packet,
            ends,
            missing: 0,
            brigade: 0,
            uncalculated: 0,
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

    /// Why the lead may not finish, if it may not.
    fn lead(&mut self) -> Option<String> {
        let desk = self.desk.clone();
        match missing(&desk.session, &desk.deliverables) {
            Err(e) => self.waive(&format!("with the deliverables unchecked: {e}")),
            Ok(missing) if missing.is_empty() => {}
            Ok(missing) => {
                let missing = missing.join(", ");
                if self.missing < REFUSALS {
                    self.missing += 1;
                    return Some(format!("The task is not finished: these files the task asks for are missing or empty: {missing}. Work not in the named file scores nothing. Write each at its exact path and in its asked format, check it, then call finish again. If the task does not ask for one of them, call finish again and say so in the summary."));
                }
                self.waive(&format!("with {missing} missing or empty"));
            }
        }
        if desk.settings.subagents > 0 {
            if let Some(why) = self.unaudited() {
                if self.ends.saturating_duration_since(Instant::now()) < LEAST_FOR_AUDIT {
                    self.waive(&format!("for want of time, though {why}"));
                } else if self.brigade < REFUSALS {
                    self.brigade += 1;
                    return Some(format!("The task is not finished: {why}"));
                } else {
                    self.waive(&format!("though {why}"));
                }
            }
        }
        if desk.board.worked() == 0 {
            if self.uncalculated == 0 {
                self.uncalculated += 1;
                return Some("Not one number of this task was worked in the calc tool. Enter the values you read as givens with their sources, work every engineering quantity you hand in there, recheck it by a second route, and correct the files where they differ. If the task asks for no number, call finish again.".to_string());
            }
            self.waive("with no line worked in the calculator");
        }
        None
    }

    fn unaudited(&self) -> Option<String> {
        let desk = &self.desk;
        let waiting = desk.board.waiting();
        if !waiting.is_empty() {
            return Some(format!(
                "these packages are certified and not integrated: {}.",
                waiting.join(", ")
            ));
        }
        let sums = match workspace::sums(&desk.session, "", &audited_files(desk)) {
            Ok(sums) => sums,
            Err(e) => {
                self.waive(&format!("with the audited files unread: {e}"));
                return None;
            }
        };
        if !sums.is_empty() && !desk.board.audited(&sums) {
            return Some("no auditor has read the files as they are now. File the master report with sitrep if there is none, then call audit.".to_string());
        }
        let open: Vec<String> = desk
            .board
            .findings()
            .iter()
            .filter(|f| f.blocks())
            .map(|f| f.id.clone())
            .collect();
        (!open.is_empty()).then(|| {
            format!(
                "these audit findings are open: {}. Fix the files and call audit again.",
                open.join(", ")
            )
        })
    }

    fn child(&self, packet: &Packet, summary: &[u8]) -> Result<(), String> {
        let desk = &self.desk;
        // Any of them may hand its work back with the reason.
        if summary.trim_ascii_start().starts_with(BLOCKED.as_bytes()) {
            return Ok(());
        }
        match packet.role {
            Role::Engineer if packet.owns.is_empty() => Ok(()),
            Role::Engineer => {
                let checked = workspace::check(
                    &desk.session,
                    &packet.root,
                    &desk.task.workdir,
                    &packet.check,
                    desk.task.limits.exec_timeout_sec,
                )
                .map_err(|e| format!("The package's check could not be run: {e}"))?;
                if !checked.passed {
                    return Err(format!("The package is not handed in. {}", checked.said));
                }
                let absent = workspace::absent(&desk.session, packet)?;
                if absent.is_empty() {
                    Ok(())
                } else {
                    Err(format!(
                        "The package is not handed in: these files are missing or empty: {}",
                        absent.join(", ")
                    ))
                }
            }
            Role::Qa => match desk.board.package(&packet.name).map(|p| p.state) {
                Some(State::Submitted) => {
                    Err("You have not signed or returned the package: call certify.".to_string())
                }
                _ => Ok(()),
            },
            Role::Auditor => {
                let sums = workspace::sums(&desk.session, "", &audited_files(desk))?;
                if desk.board.audited(&sums) {
                    Ok(())
                } else {
                    Err("You have filed nothing: call file_findings, with an empty list if there is nothing to find.".to_string())
                }
            }
        }
    }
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
