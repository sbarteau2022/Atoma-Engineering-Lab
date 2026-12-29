//! `om-loop --governed` (packet GOV-2, ONE_MIND.md §8.4.51): the regulator
//! port of a governed plan (version 22; 24 when it also has a reset policy,
//! which `om-loop` always makes lean), over om-regulator in Shadow mode.
//!
//! At each loop decision point the harness shows (reset or continue at the
//! context trigger; how many recalled entries to keep; and, from a
//! coordinator, wait or send a nudge) the port builds one
//! om-regulator [`Decision`] of the point's options, decides it in Shadow
//! (the default always runs) and appends the Decide receipt to
//! `regulator.log` in the run folder before it answers. The loop records the
//! verdict as a `Governed` entry naming that receipt, so the loop log and
//! the regulator log bind each other: the last `Governed` receipt is the
//! regulator log's head.
//!
//! Provenance: written in this repository (2026-12-24, packet GOV-2). No
//! source file is carried; it drives om-regulator's own `decide` and `replay`.
//!
//! What the verdict is, said plainly: every option's cost is its tokens
//! only, as the harness measured them (the request as it stands; a reset's
//! report at its budget; recalled text at the harness's bytes per token),
//! with predicted error zero and unit weight on tokens. So the shadow
//! verdict is "least tokens" until a preregistered predicted-error term
//! exists. Nothing is observed: om-regulator has no observation event for a
//! loop point, and what counts as consumption and as a finished task belongs
//! to the shadow-budget law (LESSON-1), which this port only reads once it
//! exists. A stopped run and a "blocked" hand-back are therefore never fed
//! to the regulator as gate failures: nothing is fed.
//!
//! [`ActingRegulator`] (packet GOV-ACT, §8.4.57) is the governor that acts:
//! om-regulator in Acting mode, asked once, at the first turn of an acting
//! plan, at what size of the request the loop resets. The acting plan's own
//! version is 23; `om-loop --governor-acts` needs a reset trigger, so the
//! plans it builds are version 24 (the lean reset). Each option is priced
//! by [`PastRuns::prices`], what an accepted past run cost under that trigger,
//! and the least one runs. Those runs are copied into the run
//! folder, so [`verify_acting`] prices every option again from them.
//!
//! No verdict's words reach the worker: the verdicts are in the regulator log
//! and in `Governed` entries, which no request, reset report or recall
//! renders. What an acting verdict changes is when the loop resets.

use crate::past_runs::{PastRuns, ResetCost, Rule};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use om_harness::agent::{trigger_options, LoopOption, LoopVerdict, RegulatorPort};
use om_harness::ir::harness_loop::{EntryKind, LoopPlan, LoopPoint};
use om_ir::digest::Digest32;
use om_ir::q32::Q32_31;
use om_ir::OmError;
use om_regulator::ir::regulator::{
    Bases, Calibration, Decision, DecisionPoint, EventBody, Mode, PlanAction, PlanCost, PlanOption,
    Policy, PolicyVersion, Subject, ThrottleRule, Weights,
};
use om_regulator::receipt::RegulatorLog;
use om_regulator::regulator::{replay, Regulator};

/// The regulator log's file name in the run folder.
pub const REGULATOR_LOG: &str = "regulator.log";

/// The past runs an acting governor chose from, in the run folder.
pub const PAST_RUNS: &str = "past-runs.txt";

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("om-loop governed: {what} ({detail})"))
}

/// The policy of a governed run: Shadow, unit weight on tokens and none on
/// the rest. Chosen, not calibrated; the regulator's types say so.
pub fn shadow_policy() -> Result<Policy, OmError> {
    policy(Mode::Shadow)
}

fn policy(mode: Mode) -> Result<Policy, OmError> {
    Policy::new(
        PolicyVersion(1),
        Bases::new(1, 1)?,
        mode,
        ThrottleRule::StrainedBand,
        1,
        Calibration::Uncalibrated {
            value: Q32_31::HALF,
        },
        Calibration::Uncalibrated {
            value: Weights::new(Q32_31::ZERO, Q32_31::ONE, Q32_31::ZERO, Q32_31::ZERO)?,
        },
    )
}

/// The Shadow regulator of one governed run and its log file.
pub struct ShadowRegulator {
    reg: Regulator,
    log: RegulatorLog,
    path: PathBuf,
}

impl ShadowRegulator {
    /// Opens the regulator of a new run in `run_dir`. Refuses a folder that
    /// already holds a regulator log: a run's verdicts are never appended
    /// to another's.
    pub fn create(run_dir: &Path) -> Result<ShadowRegulator, OmError> {
        ShadowRegulator::open(run_dir, shadow_policy()?)
    }

    fn open(run_dir: &Path, policy: Policy) -> Result<ShadowRegulator, OmError> {
        let path = run_dir.join(REGULATOR_LOG);
        if path.exists() {
            return Err(refuse(
                "the run folder already holds a regulator log",
                path.display(),
            ));
        }
        let me = ShadowRegulator {
            reg: Regulator::new(policy),
            log: RegulatorLog::new(policy),
            path,
        };
        me.write()?;
        Ok(me)
    }

    /// Packet GOV-5: the regulator of a coordinator being recovered. The
    /// log a dead coordinator left is begun again: recovery asks the fresh
    /// regulator at every nudge the journal holds, and each verdict must mint
    /// the journal's own `Governed` entry (the coordinator refuses one that
    /// differs), so the log it rebuilds is the one the chain names.
    pub fn restart(run_dir: &Path) -> Result<ShadowRegulator, OmError> {
        let path = run_dir.join(REGULATOR_LOG);
        if path.exists() {
            fs::remove_file(&path)
                .map_err(|e| refuse("cannot remove", format!("{}: {e}", path.display())))?;
        }
        ShadowRegulator::create(run_dir)
    }

    fn write(&self) -> Result<(), OmError> {
        let tmp = self.path.with_extension("log.tmp");
        let io = |what: &str, e: std::io::Error| refuse(what, format!("{}: {e}", tmp.display()));
        let mut f = fs::File::create(&tmp).map_err(|e| io("cannot create", e))?;
        f.write_all(&self.log.encode())
            .map_err(|e| io("cannot write", e))?;
        f.sync_all().map_err(|e| io("cannot sync", e))?;
        fs::rename(&tmp, &self.path).map_err(|e| io("cannot rename", e))
    }

    /// Decides, appends the receipt and writes the log. Returns the indices
    /// that ran and that were proposed, and the receipt's digest.
    fn settle(
        &mut self,
        decision: &Decision,
        place: &str,
    ) -> Result<(usize, usize, Digest32), OmError> {
        let out = self.reg.decide(Subject::Engine, decision)?;
        let proposed = out
            .verdict
            .proposed()
            .ok_or_else(|| refuse("the regulator proposed no option", place))?;
        let receipt = out
            .receipt
            .ok_or_else(|| refuse("the regulator wrote no receipt", place))?;
        let digest = receipt.digest();
        self.log.append(receipt)?;
        self.write()?;
        Ok((out.verdict.chosen(), proposed, digest))
    }
}

fn point_of(point: LoopPoint) -> DecisionPoint {
    match point {
        LoopPoint::Reset => DecisionPoint::ContextReset,
        LoopPoint::Recall => DecisionPoint::RecallCount,
        LoopPoint::Nudge => DecisionPoint::Nudge,
        LoopPoint::Trigger => DecisionPoint::ResetTrigger,
    }
}

/// The decision of a point's options at these costs in tokens.
fn decision(point: LoopPoint, default: u16, options: &[LoopOption]) -> Result<Decision, OmError> {
    let mut plan = Vec::with_capacity(options.len());
    for o in options {
        plan.push(PlanOption::new(
            action(point, o.value)?,
            PlanCost {
                expected_tokens: o.tokens,
                expected_micros: 0,
                pages: 0,
                predicted_error: Q32_31::ZERO,
                info_gain: None,
                expected_accepted: None,
            },
        )?);
    }
    let index = options
        .iter()
        .position(|o| o.value == default)
        .ok_or_else(|| refuse("the default is not an option", default))?;
    Decision::new(point_of(point), &plan, index)
}

/// The governor that acts (packet GOV-ACT): it chooses the run's reset
/// trigger, and the loop resets there.
pub struct ActingRegulator {
    inner: ShadowRegulator,
    past: PastRuns,
    reset: ResetCost,
}

impl ActingRegulator {
    /// Opens the acting regulator of a new run in `run_dir`, with the past
    /// runs it chooses from, which it copies there. Refuses a file of the
    /// paper rule, and past runs too few to price the plan's options
    /// ([`PastRuns::prices`]): a governor that has not seen what a reset costs
    /// has nothing to act on.
    /// Refuses past runs that are not the ones the plan names.
    pub fn create(
        run_dir: &Path,
        plan: &LoopPlan,
        window: u32,
        past: PastRuns,
    ) -> Result<ActingRegulator, OmError> {
        named_by(plan, &past)?;
        if past.rule == Rule::Paper {
            return Err(refuse(
                "the past runs are of version 1, whose price leaves out the turns a reset adds (make the file again with om-loop past-runs)",
                format!("sha256={}", past.digest()),
            ));
        }
        let reset = ResetCost::of(plan, window);
        priced(&past, reset, &trigger_options(plan, window))?;
        let inner = ShadowRegulator::open(run_dir, policy(Mode::Acting)?)?;
        past.write_new(&run_dir.join(PAST_RUNS))
            .map_err(OmError::Refused)?;
        Ok(ActingRegulator { inner, past, reset })
    }
}

/// The past runs are the ones whose digest the plan, and so the chain, names.
fn named_by(plan: &LoopPlan, past: &PastRuns) -> Result<(), OmError> {
    let (named, found) = (plan.parts().policy.acting, past.digest());
    if named != Some(found) {
        return Err(refuse(
            "the past runs are not the ones the plan names",
            format!("plan={named:?}, found={found}"),
        ));
    }
    Ok(())
}

fn priced(
    past: &PastRuns,
    reset: ResetCost,
    options: &[LoopOption],
) -> Result<Vec<LoopOption>, OmError> {
    let prices = past.prices(options, reset).map_err(OmError::Refused)?;
    Ok(options
        .iter()
        .zip(prices)
        .map(|(o, tokens)| LoopOption {
            value: o.value,
            tokens,
        })
        .collect())
}

impl RegulatorPort for ActingRegulator {
    fn decide(
        &mut self,
        point: LoopPoint,
        turn: u32,
        default: u16,
        options: &[LoopOption],
    ) -> Result<LoopVerdict, OmError> {
        let place = format!("turn={turn}, point={point:?}");
        if point != LoopPoint::Trigger {
            return Err(refuse(
                "an acting governor decides the reset trigger only",
                place,
            ));
        }
        let costs = priced(&self.past, self.reset, options)?;
        let (ran, proposed, receipt) = self
            .inner
            .settle(&decision(point, default, &costs)?, &place)?;
        if ran != proposed {
            return Err(refuse("an acting decision did not run its proposal", place));
        }
        let value = options
            .get(ran)
            .ok_or_else(|| refuse("the regulator chose no option", place))?
            .value;
        Ok(LoopVerdict {
            proposed: value,
            receipt,
        })
    }
}

fn action(point: LoopPoint, value: u16) -> Result<PlanAction, OmError> {
    Ok(match point {
        LoopPoint::Reset => match value {
            0 => PlanAction::Reset { reset: false },
            1 => PlanAction::Reset { reset: true },
            other => return Err(refuse("a reset option is not 0 or 1", other)),
        },
        LoopPoint::Recall => PlanAction::Recall { count: value },
        LoopPoint::Trigger => PlanAction::Trigger { permille: value },
        LoopPoint::Nudge => match value {
            0 => PlanAction::Nudge { nudge: false },
            1 => PlanAction::Nudge { nudge: true },
            other => return Err(refuse("a nudge option is not 0 or 1", other)),
        },
    })
}

impl RegulatorPort for ShadowRegulator {
    fn decide(
        &mut self,
        point: LoopPoint,
        turn: u32,
        default: u16,
        options: &[LoopOption],
    ) -> Result<LoopVerdict, OmError> {
        let place = format!("turn={turn}, point={point:?}");
        let decision = decision(point, default, options)?;
        let (ran, proposed, receipt) = self.settle(&decision, &place)?;
        if ran != decision.default_index() {
            return Err(refuse("a shadow decision did not keep the default", place));
        }
        let proposed = options
            .get(proposed)
            .ok_or_else(|| refuse("the regulator proposed no option", place))?
            .value;
        Ok(LoopVerdict { proposed, receipt })
    }
}

/// What [`verify_governed`] found.
#[derive(Debug, PartialEq, Eq)]
pub struct GovernedCheck {
    pub verdicts: usize,
    /// Verdicts whose proposal differs from the default that ran.
    pub moved: usize,
}

fn value_of(action: &PlanAction) -> Option<u16> {
    match action {
        PlanAction::Reset { reset } => Some(u16::from(*reset)),
        PlanAction::Recall { count } => Some(*count),
        PlanAction::Nudge { nudge } => Some(u16::from(*nudge)),
        PlanAction::Trigger { permille } => Some(*permille),
        _ => None,
    }
}

/// Packet GOV-6: the regulator log of a governed run replays, and it holds
/// exactly the run's `Governed` entries, in order: receipt for receipt, each
/// a Decide of the entry's point whose default and proposal are the entry's
/// values, and replaying the log gives a regulator whose head is the last
/// entry's receipt. `entries` are the loop log's entry kinds, in order.
pub fn verify_governed(run_dir: &Path, entries: &[&EntryKind]) -> Result<GovernedCheck, OmError> {
    let governed: Vec<_> = entries
        .iter()
        .filter_map(|k| match k {
            EntryKind::Governed {
                turn,
                point,
                default,
                proposed,
                receipt,
            } => Some((*turn, *point, *default, *proposed, *receipt)),
            _ => None,
        })
        .collect();
    verify_verdicts(run_dir, &governed)
}

/// Packet GOV-ACT: [`verify_governed`] for a run its governor acted on, and
/// each option of its decision priced again from the past runs in the run
/// folder, which must be the ones the plan names, under the governor's own
/// policy: the choice is the one those runs give, not only one that was
/// logged. The audit and the replay of the chain alone take any trigger the
/// plan lists; this check is what refuses the others, at the end of the run
/// and whenever a stored run is enrolled or read as a past run.
pub fn verify_acting(
    run_dir: &Path,
    plan: &LoopPlan,
    entries: &[&EntryKind],
) -> Result<GovernedCheck, OmError> {
    let check = verify_governed(run_dir, entries)?;
    let window = match entries.first() {
        Some(EntryKind::Open { window, .. }) => *window,
        _ => return Err(refuse("the chain does not begin with its open", "entry=0")),
    };
    let past = PastRuns::read(&run_dir.join(PAST_RUNS)).map_err(OmError::Refused)?;
    named_by(plan, &past)?;
    let options = trigger_options(plan, window);
    let default = options.first().map_or(0, |o| o.value);
    let costs = priced(&past, ResetCost::of(plan, window), &options)?;
    let want = decision(LoopPoint::Trigger, default, &costs)?;
    let bytes = crate::tree::read_record(&run_dir.join(REGULATOR_LOG))
        .map_err(|e| refuse("cannot read", format!("{REGULATOR_LOG}: {e}")))?;
    let head = entries.iter().rev().find_map(|k| match k {
        EntryKind::Governed { receipt, .. } => Some(*receipt),
        _ => None,
    });
    let log = RegulatorLog::decode_verified(&bytes, head.unwrap_or(Digest32::ZERO))?;
    if *log.policy() != policy(Mode::Acting)? {
        return Err(refuse(
            "the regulator log was not written under the acting governor's policy",
            format!("policy={:?}", log.policy()),
        ));
    }
    let decided: Vec<_> = log.receipts().iter().map(|r| &r.body().event).collect();
    match decided[..] {
        [EventBody::Decide(d)] if *d.decision() == want => Ok(check),
        _ => Err(refuse(
            "the governor's decision is not the one its past runs give",
            format!("decisions={}", decided.len()),
        )),
    }
}

/// Packet GOV-5: [`verify_governed`] for a coordinator's chain. Its
/// `Governed` entries are nudge points whose default, the nudge that was
/// sent, is 1; the turn shown is not in the chain and is not checked.
pub fn verify_coord_governed(
    dir: &Path,
    entries: &[&om_harness::ir::harness_loop::bus::CoordKind],
) -> Result<GovernedCheck, OmError> {
    use om_harness::ir::harness_loop::bus::CoordKind;
    let governed: Vec<_> = entries
        .iter()
        .filter_map(|k| match k {
            CoordKind::Governed { nudge, receipt, .. } => {
                Some((0, LoopPoint::Nudge, 1, u16::from(*nudge), *receipt))
            }
            _ => None,
        })
        .collect();
    verify_verdicts(dir, &governed)
}

fn verify_verdicts(
    run_dir: &Path,
    governed: &[(u32, LoopPoint, u16, u16, Digest32)],
) -> Result<GovernedCheck, OmError> {
    let path = run_dir.join(REGULATOR_LOG);
    let bytes = crate::tree::read_record(&path)
        .map_err(|e| refuse("cannot read", format!("{}: {e}", path.display())))?;
    let head = governed.last().map_or(Digest32::ZERO, |g| g.4);
    let log = RegulatorLog::decode_verified(&bytes, head)?;
    if log.receipts().len() != governed.len() {
        return Err(refuse(
            "the regulator log and the loop log do not hold the same verdicts",
            format!(
                "receipts={}, governed={}",
                log.receipts().len(),
                governed.len()
            ),
        ));
    }
    let mut moved = 0;
    for (i, (r, (turn, point, default, proposed, digest))) in
        log.receipts().iter().zip(governed).enumerate()
    {
        let place = |what: &str| refuse(what, format!("verdict={i}, turn={turn}, point={point:?}"));
        if r.digest() != *digest {
            return Err(place(
                "a governed entry names another receipt than the regulator log's",
            ));
        }
        let EventBody::Decide(d) = &r.body().event else {
            return Err(place(
                "a regulator receipt of a governed run is not a decision",
            ));
        };
        let want = point_of(*point);
        // The default runs in shadow; the proposal runs at a trigger.
        let ran = if *point == LoopPoint::Trigger {
            *proposed
        } else {
            *default
        };
        let opts = d.decision().options();
        let at = |k: Option<usize>| {
            k.and_then(|k| opts.get(k))
                .and_then(|o| value_of(&o.action()))
        };
        if d.decision().point() != want
            || at(Some(d.decision().default_index())) != Some(*default)
            || at(Some(d.verdict().chosen())) != Some(ran)
            || at(d.verdict().proposed()) != Some(*proposed)
        {
            return Err(place(
                "a receipt's point, default or proposal is not the governed entry's",
            ));
        }
        moved += usize::from(default != proposed);
    }
    let replayed = replay(&log)?;
    if replayed.head() != head {
        return Err(refuse(
            "the replayed regulator's head is not the last governed receipt",
            format!("replayed={}, governed={head}", replayed.head()),
        ));
    }
    Ok(GovernedCheck {
        verdicts: governed.len(),
        moved,
    })
}
