//! The regulator (ONE_MIND.md §3.6, gates G-REG-1 to G-REG-5): the conviction
//! law carried unchanged from the source, typed events with sealed, chained
//! receipts (a decision in Off writes none), a log that replays to a bit-identical state, a typed free-energy
//! verdict over enumerated plan options, and the three modes Off, Shadow and
//! Acting.
//!
//! The data and its canonical encoding are in `crate::ir::regulator`. This crate
//! computes and hashes:
//!
//! - [`law`], [`fixed`], [`observe`], [`cordic`]: the law, its Q32.31
//!   control projection and the decode adapter, with the source's arithmetic
//!   (per-function provenance in each file);
//! - [`operator`]: per-(sequence, key) state and the caps;
//! - [`free_energy`], [`drift`]: F, the choice, and the two directions of the
//!   admissible set;
//! - [`benefit`]: the benefit of a draft in Shadow (packet J-5), F per
//!   emitted token, derived in §3.6, a read-only report that is never in a
//!   receipt; and the version-2 objective `g` that a decision with `β` is
//!   scored by and receipted with (packet J-10a);
//! - [`belief`] and [`learning`]: each stream's Beta belief of the draft
//!   acceptance (packet J-10e) and what a proposer key carries from one
//!   stream to the next (packet J-11, withheld by default);
//! - [`balance`]: how long a stored draft should be, by what drafts of its
//!   kind would have saved so far (packet POOLS); a caller asks it by the
//!   Chance event and pays in what followed by the Settled event;
//! - [`counted`]: what to draft where nothing repeats, by counting how often
//!   each kind of hint was right (packet SPEC-D8);
//! - [`retired`]: the probability an observed outcome had before and after
//!   the law's update (§3.7.1 L7a), recorded by the Observe receipt;
//! - [`proposal`]: the one admission rule for a draft proposal (packet
//!   B1-LANE), whose verdict the Propose event records;
//! - [`selection`]: the in-motion selection controller (SV-8), with its own
//!   receipt chain, separate from the regulator's;
//! - [`epistemic`]: the information gain `I_L` of a draft (packet J-10b),
//!   `½·ln(1 + P⁻·J_L(a))`, refused when `a` or ρ̂ is null;
//! - [`select`]: the bounded selector of §3.7.7, the tie-break below least F
//!   in [`free_energy::argmin_bounded`];
//! - [`holding`]: the holding governor of §3.7.8 (packet J-8), which only
//!   shortens or stops drafting;
//! - [`hold`]: the hold state machine of §3.7.8 (packet J-9), Emit, Hold,
//!   Collapse and FailClosed, which consumes the governor's throttle;
//! - [`Regulator`]: the events, each answering one sealed [`Receipt`]; the
//!   Outcome event (packet SC-1b) scores a settled eviction, `-ln p` of what
//!   happened against the probability the caller predicted, and changes no
//!   conviction state; the Scored event (packet SC-1c) scores one settled
//!   eviction under each candidate predictor and accumulates per predictor
//!   the zero probabilities and the sum of finite surprises, from which
//!   [`Regulator::selected_predictor`] picks the lower (ties to Laplace);
//! - [`RegulatorLog`] and [`replay`]: the chain, verified against a head the
//!   caller holds, and the rebuild.
//!
//! Provenance: the law, projection and adapter are
//! `sandbox/regulator/src/rt/predict/{law,fixed,observe,operator}.rs` at
//! `e2ef7dc524`, audited in `evidence/intake/regulator/AUDIT.txt`. The
//! receipts, the verdict, F, the modes, replay and the drift types are ours:
//! the source had none of them (audit F1, V1, V2, Q1, E1 to E3).
//!
//! # Stated limits
//!
//! - **No measurement is claimed.** Every number the tests produce comes from
//!   generated streams or from Elle's synthetic fixture (audit O1). Nothing
//!   here says how kappa behaves on a real proposer.
//! - **The weights of F and rho are uncalibrated** and labelled so in their
//!   type ([`crate::ir::regulator::Calibration`]); the costs of an option are the
//!   caller's measurements and cannot be checked here. Rho is recorded and
//!   never read by the law; there is no rho estimator (PR-REG-1).
//! - **A free-energy speculation decision reads this regulator's belief.**
//!   Each draft option's `I` and posterior `E[N]` must equal what the
//!   stream's belief (the acting candidate's, [`learning`]) gives for that
//!   length, or `decide` refuses (audit R15, F2). So a Decide receipt shows
//!   the decision read the belief, and replay under another learning or seed
//!   refuses at the first such receipt. A log with no such decision still
//!   replays under any learning: the run's manifest has to bind it.
//!   Other costs (tokens, time, pages) remain the caller's.
//! - **The drift estimator's θ is unmeasured** (`H-REGULATOR-01`, [`drift`]).
//!   The formula is built (J-10c). Without θ, `estimate` refuses and decision
//!   receipts record a widening of zero.
//! - **A verifier verdict becomes one trial** (Pass is one
//!   accepted of one drafted, Fail none accepted of one) through the same adapter. That mapping is this crate's choice,
//!   uncalibrated.
//! - **The chain is a hash chain, not a signature.** It detects an edit, a
//!   removal, a swap, a repeat or a truncation against a head the caller
//!   holds; whoever can rewrite both can forge a log. See [`receipt`].
//! - **The log has no torn-tail recovery** (audit E5): a log with a partial
//!   last frame is refused whole.
//! - **Cost is argued and tested for allocation, not timed against a bound**
//!   (G-REG-3): the tests count heap allocations and check the shape of the
//!   cost, they do not assert a number of nanoseconds.
//! - **Control reads the integer path only.** Control decisions read the Q32.31 path;
//!   f64 kappa is report-only. `tests/operator_tests.rs` (`p_c5_l9_*`) and
//!   `tests/pins.rs` check the caps and the status at points where the two
//!   paths round differently.
//! - **The Q32.31 arithmetic lives in `om-fixed`** and is re-exported from
//!   [`cordic`]. The bodies are the same subset of the source's `cordic.rs`.

#![forbid(unsafe_code)]

pub mod balance;
pub mod belief;
pub mod benefit;
pub mod cordic;
pub mod counted;
pub mod drift;
pub mod epistemic;
pub mod fixed;
pub mod free_energy;
pub mod hold;
pub mod holding;
pub mod ir;
pub mod law;
pub mod learning;
pub mod observe;
pub mod operator;
pub mod proposal;
pub mod receipt;
pub mod regulator;
pub mod retired;
pub mod select;
pub mod selection;

pub use receipt::{body_digest, policy_digest, Receipt, RegulatorLog, LOG_MAGIC, LOG_VERSION};
pub use regulator::{replay, replay_with, Decided, Proposed, Regulator};
pub use selection::{
    selection_body_digest, Candidate, Controller, Decision, ExplorationShare, InitialRule,
    LosslessReceipt, Reason, SelectionHeader, SelectionLedger, SelectionReceipt,
    SelectionReceiptBody, SelectionTable, Site, Tie, Tuning, Vocabulary, MAX_COST, SELECTION_MAGIC,
    SELECTION_VERSION, WIDTH_SITE,
};
