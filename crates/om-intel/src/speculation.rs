//! Which speculation options may be put before the regulator (ONE_MIND.md
//! §3.6, the fourth decision point; §3.4.5 K-R2 and K-R3).
//!
//! Provenance: ours. The source's prediction operator caps a draft length
//! and a lane count and leaves "which draft lengths are exact here" to its
//! caller; nothing in the source answers it.
//!
//! # The link between the kernel network and the forward-pass policy
//!
//! The regulator is only ever offered plans whose output token ids equal the
//! default plan's (§3.6, the set `Π_exact`), and the proof of that sits on
//! whoever enumerates the options, not on the regulator. For speculation the
//! proof is a property of kernels: a verify pass of `1 + L` rows gives the
//! tokens of `1 + L` one-row decode steps exactly when every operation of the
//! pass is computed by a variant that is row-invariant (K-R2) and that runs
//! in the verify phase. [`speculation_options`] is that enumerator. It asks
//! the kernel network ([`crate::kernels::coverage`]) for the band each
//! candidate would run in, offers the candidates whose every operation has
//! a variant there, and withholds the rest with the reason. A withheld
//! candidate never reaches a `Decision`, so no setting of the regulator can
//! choose a plan that is not shown exact (gate G-REG-5).
//!
//! # Rows of a candidate
//!
//! A sequence that decodes has one query row. With `L` drafted tokens its
//! verify step carries `1 + L` rows (`rt_abi.h`: `draft_count <= 16`, and a
//! result's `token_count` is "accepted drafts + 1"). The pass over the
//! weights carries those rows and the rows of every other sequence in the
//! plan, so the band is that of `other_rows + 1 + L` rows, and its context
//! is the longest any sequence of the pass reaches.
//!
//! # Lanes
//!
//! A lane is a multi-token-prediction head of the checkpoint (source design,
//! `docs/prediction-operator/DESIGN.md` §8: "`lanes_base` <= discovered MTP
//! heads (0 lanes if the checkpoint declares none)"). The model facts have
//! no field for such heads and the ABI step plan has none for lanes, so the
//! rows a lane adds are not defined anywhere this build can read. A
//! candidate with one lane or more is withheld for that stated reason; no
//! row count is assumed for it.
//!
//! # What this does not do
//!
//! It attaches no cost. The cost terms of an option (tokens, microseconds,
//! pages, predicted error) are measurements the caller holds; an offered
//! candidate becomes a `PlanOption` only when the caller has them.

use crate::kernels::{coverage, Entry, Machine, NoVariant};
use crate::resolve::Purpose;
use om_ir::core::Phase;
use om_ir::kernel::Band;
use om_ir::model::ModelFacts;
use om_ir::regulator::{PlanAction, MAX_DRAFTS};
use om_ir::OmError;
use std::fmt;

fn refuse(what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("intel.speculation: {what} ({detail})"))
}

/// The pass a sequence's next step would join.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pass {
    pub purpose: Purpose,
    /// Tokens the sequence holds before the step.
    pub context_tokens: u32,
    /// Query rows of the other sequences in the same plan.
    pub other_rows: u32,
    /// The longest context any other sequence of the plan reaches once the
    /// step is done; 0 when the sequence is alone.
    pub other_context_tokens: u32,
}

/// A candidate: draft tokens and lanes, as `PlanAction::Speculate` states
/// them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Candidate {
    pub draft_len: u8,
    pub lanes: u8,
}

impl Candidate {
    /// The plan with no draft and no lane: one decode row.
    pub const NONE: Candidate = Candidate {
        draft_len: 0,
        lanes: 0,
    };

    pub const fn action(self) -> PlanAction {
        PlanAction::Speculate {
            draft_len: self.draft_len,
            lanes: self.lanes,
        }
    }
}

/// A candidate that may be offered, and the band it runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offered {
    pub candidate: Candidate,
    pub band: Band,
}

/// Why a candidate may not be offered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Why {
    /// It asks for lanes, and neither the model facts nor the step plan
    /// state what a lane is for this model.
    LanesUndefined,
    /// An operation of the pass has no variant in the candidate's band.
    /// The first such operation in `Operation::ALL` order is carried.
    NoVariant { band: Band, missing: Box<NoVariant> },
}

impl fmt::Display for Why {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Why::LanesUndefined => f.write_str(
                "it asks for lanes, and the model facts state no multi-token-prediction head and \
                 the step plan has no field for a lane, so its rows are not defined",
            ),
            Why::NoVariant { missing, .. } => write!(f, "{missing}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Withheld {
    pub candidate: Candidate,
    pub why: Why,
}

/// The answer of [`speculation_options`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculationOptions {
    /// The default, [`Candidate::NONE`], first; then the offered candidates
    /// in the order they were given.
    pub offered: Vec<Offered>,
    /// The withheld candidates in the order they were given.
    pub withheld: Vec<Withheld>,
}

impl SpeculationOptions {
    /// The actions to build a `Decision` from, the default at index 0.
    pub fn actions(&self) -> Vec<PlanAction> {
        self.offered.iter().map(|o| o.candidate.action()).collect()
    }
}

fn band_of(pass: &Pass, candidate: Candidate) -> Result<Band, OmError> {
    let own_rows = 1 + u32::from(candidate.draft_len);
    let over = |what: &str| {
        refuse(
            what,
            format!(
                "context_tokens={}, other_rows={}, draft_len={}",
                pass.context_tokens, pass.other_rows, candidate.draft_len
            ),
        )
    };
    let rows = pass
        .other_rows
        .checked_add(own_rows)
        .ok_or_else(|| over("the rows of the pass do not fit 32 bits"))?;
    let own_context = pass
        .context_tokens
        .checked_add(own_rows)
        .ok_or_else(|| over("the context after the step does not fit 32 bits"))?;
    let phase = if candidate.draft_len == 0 {
        Phase::Decode
    } else {
        Phase::Verify
    };
    Band::of(phase, rows, own_context.max(pass.other_context_tokens))
}

/// The candidates that may be offered to the regulator for one sequence's
/// next step. See the module text.
///
/// The default, a step with no draft, is not passed: it is always evaluated
/// first, and if an operation of it has no variant the answer is that
/// refusal, since the sequence cannot step at all and there is nothing to
/// decide. Refuses a candidate above 16 draft tokens or 16 lanes (the
/// regulator's own limit), [`Candidate::NONE`] among the candidates, and a
/// candidate given twice.
pub fn speculation_options(
    registry: &[Entry],
    machine: &Machine<'_>,
    model: &ModelFacts,
    pass: &Pass,
    candidates: &[Candidate],
) -> Result<SpeculationOptions, OmError> {
    for (i, c) in candidates.iter().enumerate() {
        let at = format!(
            "candidate={i}, draft_len={}, lanes={}",
            c.draft_len, c.lanes
        );
        if c.draft_len > MAX_DRAFTS || c.lanes > MAX_DRAFTS {
            return Err(refuse(
                "a candidate is above 16 draft tokens or 16 lanes",
                at,
            ));
        }
        if *c == Candidate::NONE {
            return Err(refuse(
                "the default is among the candidates; it is always evaluated and is not passed",
                at,
            ));
        }
        if candidates[..i].contains(c) {
            return Err(refuse("a candidate is given twice", at));
        }
    }
    let first_missing = |band: Band| -> Result<Option<NoVariant>, OmError> {
        Ok(coverage(registry, machine, model, pass.purpose, band)?
            .into_iter()
            .find_map(|c| c.answer.err()))
    };
    let default_band = band_of(pass, Candidate::NONE)?;
    if let Some(missing) = first_missing(default_band)? {
        return Err(missing.into());
    }
    let mut out = SpeculationOptions {
        offered: vec![Offered {
            candidate: Candidate::NONE,
            band: default_band,
        }],
        withheld: Vec::new(),
    };
    for c in candidates {
        if c.lanes > 0 {
            out.withheld.push(Withheld {
                candidate: *c,
                why: Why::LanesUndefined,
            });
            continue;
        }
        let band = band_of(pass, *c)?;
        match first_missing(band)? {
            None => out.offered.push(Offered {
                candidate: *c,
                band,
            }),
            Some(missing) => out.withheld.push(Withheld {
                candidate: *c,
                why: Why::NoVariant {
                    band,
                    missing: Box::new(missing),
                },
            }),
        }
    }
    Ok(out)
}
