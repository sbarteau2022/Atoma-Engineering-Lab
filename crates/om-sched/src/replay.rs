//! Replay: an input log in, the state and the decision log out.
//!
//! Provenance: written in this repository (2026-12-13, record IR-A-SCHED-01,
//! ONE_MIND.md §4.6). The source
//! (`sbarteau2022/Rust-TS-Tokio-Inference-Engine` at `e2ef7dc524`) kept no
//! record of its inputs or its decisions (audit F9 and F10,
//! `evidence/intake/scheduler/AUDIT.txt`). No source file is carried.
//!
//! The decision log is a function of the input log and the policy. Replay
//! opens a core from the log's first record (which must be an `Open`), applies
//! every later input in order, and checks after each one that the input
//! receipt the core seals is the receipt the log holds. It returns the core in
//! the state the inputs lead to, and the decision log they produce. Compare it
//! with the log that was kept at run time with [`verify`], or by encoding both
//! and comparing the bytes.
//!
//! Replay needs nothing but the log and the policy: no clock, no engine, no
//! files.

use crate::abi::{RECORDED_ABI_VERSIONS, RT_ABI_VERSION};
use crate::log::{DecisionLog, InputLog};
use crate::machine::{Applied, SchedulerCore};
use crate::policy::{policy_digest, Policy};
use crate::record::InputEvent;
use om_ir::OmError;

/// What replaying an input log produced.
pub struct Replayed {
    /// The core, in the state the inputs lead to.
    pub core: SchedulerCore,
    /// The decisions the inputs produce.
    pub decisions: DecisionLog,
}

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("sched.replay: {what} ({detail})"))
}

/// Replays `inputs` under `policy`, with plans in this build's ABI version.
/// The record of an older build needs [`verify`], which finds its version.
///
/// Refuses a log that is empty, does not start with `Open`, was made under
/// another policy (its first body names the policy digest), or whose inputs
/// do not reproduce: the receipt the core seals for an input must equal the
/// receipt in the log, digest for digest.
pub fn replay(inputs: &InputLog, policy: Box<dyn Policy>) -> Result<Replayed, OmError> {
    replay_in(inputs, policy, RT_ABI_VERSION)
}

fn replay_in(
    inputs: &InputLog,
    policy: Box<dyn Policy>,
    version: u32,
) -> Result<Replayed, OmError> {
    let Some(first) = inputs.receipts().first() else {
        return Err(refuse("the input log is empty", "receipts=0"));
    };
    let supplied = policy_digest(policy.as_ref());
    if first.body().policy != supplied {
        return Err(refuse(
            "the log was made under another policy",
            format!(
                "log_policy={}, supplied_policy={}",
                first.body().policy,
                supplied
            ),
        ));
    }
    let InputEvent::Open {
        config,
        pages,
        snapshots,
    } = &first.body().event
    else {
        return Err(refuse(
            "the first input is not an Open",
            "receipt=0".to_string(),
        ));
    };
    let (mut core, applied) =
        SchedulerCore::open(config.clone(), pages.clone(), snapshots.clone(), policy)?;
    core.write_plans_in(version);
    let mut decisions = DecisionLog::new();
    let check = |index: usize, applied: Applied, decisions: &mut DecisionLog| {
        if applied.input.digest() != inputs.receipts()[index].digest() {
            return Err(refuse(
                "an input does not reproduce",
                format!(
                    "receipt={index}, sealed={}, logged={}",
                    applied.input.digest(),
                    inputs.receipts()[index].digest()
                ),
            ));
        }
        for d in applied.decisions {
            decisions.push(d)?;
        }
        Ok(())
    };
    check(0, applied, &mut decisions)?;
    for (index, receipt) in inputs.receipts().iter().enumerate().skip(1) {
        let applied = core.apply(receipt.body().event.clone());
        check(index, applied, &mut decisions)?;
    }
    Ok(Replayed { core, decisions })
}

/// Replays `inputs` and checks that the decisions equal `decisions`, receipt
/// by receipt and byte for byte, with plans in the ABI version the record was
/// made in ([`RECORDED_ABI_VERSIONS`]). Returns the replayed core on success.
pub fn verify(
    inputs: &InputLog,
    decisions: &DecisionLog,
    mut policy: Box<dyn Policy>,
) -> Result<SchedulerCore, OmError> {
    let mut tried = Vec::new();
    for version in RECORDED_ABI_VERSIONS {
        let replayed = replay_in(inputs, policy, version)?;
        if replayed.decisions.encode() == decisions.encode() {
            return Ok(replayed.core);
        }
        tried.push(format!("abi={version} head={}", replayed.decisions.head()));
        policy = replayed.core.into_policy();
    }
    Err(refuse(
        "the replayed decisions differ from the kept ones",
        format!(
            "kept={}, kept_head={}, replayed: {}",
            decisions.len(),
            decisions.head(),
            tried.join(", ")
        ),
    ))
}
