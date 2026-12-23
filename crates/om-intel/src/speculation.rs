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
//! proof is a property of kernels. A verify pass of `1 + L` rows for one
//! sequence stands for `1 + L` decode steps of that sequence, each of them
//! the pass's other rows and one row of its own. The two give the same
//! tokens when, for every operation the model needs,
//!
//! 1. the verify band has a variant, and it is shown row-invariant: every
//!    verify band requires that of the variant chosen for it, at any width
//!    (`Band::needs_row_invariance`), so a verify pass of 34 rows is held to
//!    it as one of 2 rows is;
//! 2. every decode band those steps fall in has a variant (the steps end at
//!    contexts one apart, so they can cross into the next context octave,
//!    where another variant may be chosen);
//! 3. each of those decode variants is shown row-invariant, also where the
//!    pass is wider than 32 rows and K-R2 alone would not ask it;
//! 4. each of those decode variants and the verify variant are of one
//!    family (`Entry::family_name`): row invariance compares a variant with
//!    itself, and only the family says two variants give the same bits.
//!
//! [`speculation_options`] is that enumerator. It offers the candidates for
//! which all four hold and withholds the rest with the reason ([`Why`]). A
//! withheld candidate never reaches a `Decision`, so no setting of the
//! regulator can choose a plan that is not shown exact (gate G-REG-5).
//!
//! The comparison is with decode steps that carry the same other rows as
//! the pass. What other sequences join or leave in later steps is not
//! known here and changes nothing under conditions 3 and 4, which make each
//! row's bits independent of the rows beside it.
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

use crate::kernels::{bind, Entry, Machine, Need, NoVariant, Registry};
use crate::resolve::Purpose;
use om_engine_ir::ids::Phase;
use om_engine_ir::kernel::{Band, KernelVariant, Operation};
use om_ir::HoleId;
use om_regulator::ir::regulator::{PlanAction, MAX_DRAFTS};
use std::fmt;
use std::num::NonZeroU32;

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
    /// An operation has no variant in `band`: the candidate's verify band,
    /// or a decode band of the steps it stands for (the band's phase says
    /// which). The first such operation in the order of the needs is
    /// carried, with the entries set aside and the hole.
    NoVariant { band: Band, missing: Box<NoVariant> },
    /// The variant chosen for `operation` in the decode band `band` is not
    /// shown row-invariant, so the decode steps are not shown to give the
    /// bits a row gives alone.
    NotRowInvariant {
        band: Band,
        operation: Operation,
        variant: KernelVariant,
    },
    /// The variants chosen for `operation` in a decode band and in the
    /// verify band are of two families.
    FamiliesDiffer {
        operation: Operation,
        decode_band: Band,
        decode: KernelVariant,
        decode_family: KernelVariant,
        verify_band: Band,
        verify: KernelVariant,
        verify_family: KernelVariant,
    },
}

impl fmt::Display for Why {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Why::LanesUndefined => f.write_str(
                "it asks for lanes, and the model facts state no multi-token-prediction head and \
                 the step plan has no field for a lane, so its rows are not defined",
            ),
            Why::NoVariant { band, missing } => match band.phase() {
                Phase::Verify | Phase::PrefillChunk => write!(f, "{missing}"),
                Phase::Decode => write!(
                    f,
                    "a decode step the draft stands for cannot be computed: {missing}"
                ),
            },
            Why::NotRowInvariant {
                band,
                operation,
                variant,
            } => write!(
                f,
                "{operation} is computed by {variant} in band [{band}], which is not shown to \
                 be row-invariant, so the verify pass is not shown to equal the decode steps it \
                 stands for (K-R2)"
            ),
            Why::FamiliesDiffer {
                operation,
                decode_band,
                decode,
                decode_family,
                verify_band,
                verify,
                verify_family,
            } => write!(
                f,
                "{operation} is computed by {decode} (family {decode_family}) in band \
                 [{decode_band}] and by {verify} (family {verify_family}) in band \
                 [{verify_band}], and two families are not shown to give the same bits (K-R2)"
            ),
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

/// Why there is no answer at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// A candidate is above the regulator's limit of draft tokens or lanes.
    AboveLimit {
        index: usize,
        candidate: Candidate,
    },
    /// [`Candidate::NONE`] was passed; it is always evaluated.
    DefaultGiven {
        index: usize,
    },
    GivenTwice {
        index: usize,
        candidate: Candidate,
    },
    /// The rows of the pass with this draft do not fit 32 bits.
    RowsOverflow {
        pass: Pass,
        draft_len: u8,
    },
    /// The context after the step with this draft does not fit 32 bits.
    ContextOverflow {
        pass: Pass,
        draft_len: u8,
    },
    /// The step with no draft has an operation with no variant, so the
    /// sequence cannot step and there is nothing to decide. Carries the
    /// typed refusal: the band, the entries set aside and the hole.
    CannotStep(Box<NoVariant>),
}

impl Refusal {
    /// The hole behind the refusal, when there is one. A caller that must
    /// answer with an `OmError` makes `OmError::hole` of it at its own edge
    /// and prints this refusal beside it.
    pub fn hole(&self) -> Option<HoleId> {
        match self {
            Refusal::CannotStep(missing) => Some(missing.hole()),
            Refusal::AboveLimit { .. }
            | Refusal::DefaultGiven { .. }
            | Refusal::GivenTwice { .. }
            | Refusal::RowsOverflow { .. }
            | Refusal::ContextOverflow { .. } => None,
        }
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let at = |f: &mut fmt::Formatter<'_>, what: &str, index: &usize, c: &Candidate| {
            write!(
                f,
                "intel.speculation: {what} (candidate={index}, draft_len={}, lanes={})",
                c.draft_len, c.lanes
            )
        };
        let over = |f: &mut fmt::Formatter<'_>, what: &str, pass: &Pass, draft_len: &u8| {
            write!(
                f,
                "intel.speculation: {what} (context_tokens={}, other_rows={}, draft_len={})",
                pass.context_tokens, pass.other_rows, draft_len
            )
        };
        match self {
            Refusal::AboveLimit { index, candidate } => at(
                f,
                "a candidate is above 16 draft tokens or 16 lanes",
                index,
                candidate,
            ),
            Refusal::DefaultGiven { index } => at(
                f,
                "the default is among the candidates; it is always evaluated and is not passed",
                index,
                &Candidate::NONE,
            ),
            Refusal::GivenTwice { index, candidate } => {
                at(f, "a candidate is given twice", index, candidate)
            }
            Refusal::RowsOverflow { pass, draft_len } => over(
                f,
                "the rows of the pass do not fit 32 bits",
                pass,
                draft_len,
            ),
            Refusal::ContextOverflow { pass, draft_len } => over(
                f,
                "the context after the step does not fit 32 bits",
                pass,
                draft_len,
            ),
            Refusal::CannotStep(missing) => write!(f, "{missing}"),
        }
    }
}

/// The bands of one candidate: its own pass, and the decode steps that pass
/// stands for (the default step first; one band per context octave the
/// steps end in).
struct Bands {
    own: Band,
    decode: Vec<Band>,
}

fn bands_of(pass: &Pass, draft_len: u8) -> Result<Bands, Refusal> {
    let draft = u32::from(draft_len);
    let rows_over = Refusal::RowsOverflow {
        pass: *pass,
        draft_len,
    };
    // One row of the sequence's own and the rows of the others: never zero.
    let decode_rows = NonZeroU32::MIN
        .checked_add(pass.other_rows)
        .ok_or(rows_over.clone())?;
    let own_rows = decode_rows.checked_add(draft).ok_or(rows_over)?;
    // The step ends one token past the context, and a draft of L at L more.
    let last = pass
        .context_tokens
        .checked_add(1)
        .and_then(|c| c.checked_add(draft))
        .ok_or(Refusal::ContextOverflow {
            pass: *pass,
            draft_len,
        })?;
    let context = |own: u32| own.max(pass.other_context_tokens);
    let mut decode: Vec<Band> = Vec::new();
    for step in 0..=draft {
        let band = Band::of_rows(Phase::Decode, decode_rows, context(last - draft + step));
        if decode.last() != Some(&band) {
            decode.push(band);
        }
    }
    let own = if draft_len == 0 {
        decode[0]
    } else {
        Band::of_rows(Phase::Verify, own_rows, context(last))
    };
    Ok(Bands { own, decode })
}

/// The candidates that may be offered to the regulator for one sequence's
/// next step. See the module text.
///
/// `needs` is what the model's forward pass needs
/// ([`crate::kernels::needs`]). The default, a step with no draft, is not
/// passed: it is always evaluated first, and if an operation of it has no
/// variant the answer is that refusal, since the sequence cannot step at all
/// and there is nothing to decide. Refuses a candidate above 16 draft tokens
/// or 16 lanes (the regulator's own limit), [`Candidate::NONE`] among the
/// candidates, and a candidate given twice.
pub fn speculation_options(
    registry: &Registry<'_>,
    machine: &Machine<'_>,
    needs: &[Need],
    pass: &Pass,
    candidates: &[Candidate],
) -> Result<SpeculationOptions, Refusal> {
    for (index, c) in candidates.iter().enumerate() {
        if c.draft_len > MAX_DRAFTS || c.lanes > MAX_DRAFTS {
            return Err(Refusal::AboveLimit {
                index,
                candidate: *c,
            });
        }
        if *c == Candidate::NONE {
            return Err(Refusal::DefaultGiven { index });
        }
        if candidates[..index].contains(c) {
            return Err(Refusal::GivenTwice {
                index,
                candidate: *c,
            });
        }
    }
    let bound = |band: Band| bind(registry, machine, needs, pass.purpose, band);
    let default_band = bands_of(pass, 0)?.own;
    let default = bound(default_band).map_err(|missing| Refusal::CannotStep(Box::new(missing)))?;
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
        let bands = bands_of(pass, c.draft_len)?;
        let why = match bound(bands.own) {
            Err(missing) => Some(Why::NoVariant {
                band: bands.own,
                missing: Box::new(missing),
            }),
            Ok(verify) => bands.decode.iter().find_map(|decode_band| {
                // The first decode band is the default step's, bound above.
                let decode = if *decode_band == default_band {
                    Ok(default.clone())
                } else {
                    bound(*decode_band)
                };
                match decode {
                    Err(missing) => Some(Why::NoVariant {
                        band: *decode_band,
                        missing: Box::new(missing),
                    }),
                    Ok(decode) => exact(*decode_band, &decode, bands.own, &verify),
                }
            }),
        };
        match why {
            None => out.offered.push(Offered {
                candidate: *c,
                band: bands.own,
            }),
            Some(why) => out.withheld.push(Withheld { candidate: *c, why }),
        }
    }
    Ok(out)
}

/// Conditions 3 and 4 of the module text for one decode band against the
/// verify band: the first operation, in the order of the needs, whose
/// decode variant is not shown row-invariant or is of another family than
/// its verify variant. Both lists are in the order of the needs.
fn exact(
    decode_band: Band,
    decode: &[(Operation, &Entry)],
    verify_band: Band,
    verify: &[(Operation, &Entry)],
) -> Option<Why> {
    decode
        .iter()
        .zip(verify)
        .find_map(|((operation, d), (_, v))| {
            if !d.row_invariance.is_proven() {
                Some(Why::NotRowInvariant {
                    band: decode_band,
                    operation: *operation,
                    variant: d.variant,
                })
            } else if d.family_name() != v.family_name() {
                Some(Why::FamiliesDiffer {
                    operation: *operation,
                    decode_band,
                    decode: d.variant,
                    decode_family: d.family_name(),
                    verify_band,
                    verify: v.variant,
                    verify_family: v.family_name(),
                })
            } else {
                None
            }
        })
}
