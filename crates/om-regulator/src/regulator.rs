//! The regulator: one deterministic dissipative state machine outside the
//! model (ONE_MIND.md §3.6). Kappa is state; F is the objective; the only
//! output is a [`Verdict`] naming one of the options of a [`Decision`].
//!
//! Provenance: written in this repository (2026-12-13, ONE_MIND.md §3.6). The
//! source (record IR-C-REG-01, audit `evidence/intake/regulator/AUDIT.txt`)
//! had no receipts, verdict, F, modes, replay or drift types; the conviction
//! law it does have is carried in `law.rs`, `fixed.rs`, `observe.rs` and
//! `operator.rs`. No source file is carried.
//!
//! Every state change is one typed event ([`EventBody`]): `admit`, `observe`,
//! `skip`, `release`, `decide`, `propose`, `outcome`, `scored`, `chance`,
//! `settled`. Each returns one sealed [`Receipt`] chained to the one before (a decision in Off returns
//! none). [`replay`] rebuilds a regulator from a [`RegulatorLog`] by running
//! each recorded event again and requiring the same receipt digest, so a
//! replayed state is bit-identical to the live one for any interleaving of the
//! events, releases included (audit Q1).
//!
//! # Cost (gate G-REG-3)
//!
//! `observe`, `skip` and `decide` are O(log n) in live entries (a few ordered
//! map lookups), allocate nothing on the heap (every list is a fixed array, the
//! receipt is returned by value and hashed by streaming), take no lock and
//! perform no I/O. `admit` allocates the entries it reserves and `release`
//! frees them, O(k log n) for the k keys of the sequence. The first `chance`
//! of a sequence allocates its queue, and the first `settle` of a lane its
//! pools. The caller's
//! [`RegulatorLog::append`] is the caller's allocation. The receipt carries no
//! duration: a caller that measures one records it outside the chain.
//!
//! # Modes (gate G-REG-5)
//!
//! The mode is part of the policy and so of every receipt's policy digest.
//! Off returns the caller's default and writes no decision receipt. Shadow
//! computes F for every option and the throttle, writes the receipt with what
//! it would choose, and returns the default. Acting returns its choice; it
//! refuses a decision with `β` while the weights or `β` are uncalibrated
//! (today always), and every agent-loop option but the reset trigger. The
//! other events are receipted in every mode, but for `chance`, which Off
//! refuses: state tracking does not depend on the mode.

use crate::balance::Pools;
use crate::belief::AcceptanceBelief;
use crate::benefit::{self, score, BenefitRefusal, DraftScores, Scored};
use crate::drift::{compose, DriftEstimator, Throttle, Widening};
use crate::free_energy::{argmin, argmin_g, terms_of};
use crate::holding::{Governor, HoldingRefusal, SERVED_THRESHOLD};
use crate::ir::chance::{ChanceBody, Held, Price, SettledBody, MAX_LENGTHS};
use crate::ir::proposal::{ProposalBinding, ProposalHeader, ProposalVerdict};
use crate::ir::regulator::{
    AdmitBody, Calibration, Caps, ConvDef, DecideBody, Decision, EngineTelemetry, EventBody,
    FreeEnergyTerms, Happened, KappaDef, KeyList, Mode, ObsDef, ObservationSource, ObserveBody,
    OpDef, OptionTerms, OutcomeBody, OutcomeSurprise, PlanAction, Policy, Predictor,
    PredictorScore, ProposeBody, ProposerKey, Reading, ReceiptBody, ReleaseBody, ScoredBody, SeqId,
    SkipBody, SkipReason, SpecState, Subject, ThrottleRecord, ThrottleRule, Verdict, MAX_DRAFTS,
    MAX_KEYS_PER_SEQ, MAX_OPTIONS, MAX_PREDICTORS,
};
use crate::law::Status;
use crate::learning::{Candidate, KeyLearning, Learning, StreamLearning};
use crate::observe::{observe_spec, SpecObservation};
use crate::operator::{caps_for, not_admitted, reading_of, PredictionOperator};
use crate::proposal::admission;
use crate::receipt::{policy_digest, seal, Receipt, RegulatorLog};
use crate::retired::{self, Level};
use om_ir::digest::Digest32;
use om_ir::q32::Q32_31;
use om_ir::surprise::{NoSurprise, Surprise};
use om_ir::{HoleId, OmError};
use std::collections::{BTreeMap, VecDeque};

fn refuse(site: &str, what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

/// Packet SC-1b. The surprise of an eviction outcome: `p` is `predicted`
/// when the block was asked again and `1 - predicted` when it was not, and
/// the surprise is `-ln p` in Q32.31 nats by [`om_fixed::cordic::ln`], the
/// regulator's own CORDIC. A `p` that is zero in Q32.31 has no surprise and
/// is recorded as [`OutcomeSurprise::OutOfRange`]; `predicted` outside
/// `0..=1` is refused.
pub fn outcome_surprise(
    predicted: om_ir::q32::Q32_31,
    happened: Happened,
) -> Result<OutcomeSurprise, OmError> {
    use om_ir::q32::Q32_31;
    if predicted.0 < 0 || predicted.0 > Q32_31::ONE.0 {
        return Err(refuse(
            "regulator.outcome",
            "the predicted probability is outside 0..=1",
            format!("predicted_raw={}", predicted.0),
        ));
    }
    let p = match happened {
        Happened::AskedAgain => predicted,
        Happened::NotAskedAgain => Q32_31(Q32_31::ONE.0 - predicted.0),
    };
    if p.0 == 0 {
        return Ok(OutcomeSurprise::OutOfRange);
    }
    let ln = om_fixed::cordic::ln(p).map_err(|e| {
        refuse(
            "regulator.outcome",
            "ln refused a positive probability",
            format!("p_raw={}, cause=\"{e:?}\"", p.0),
        )
    })?;
    Ok(OutcomeSurprise::Nats(Q32_31(-ln.0)))
}

/// Packet SC-1b. The expected surprise of an eviction under its own
/// prediction, the binary entropy `H(P) = P·(-ln P) + (1-P)·(-ln(1-P))` in
/// Q32.31 nats, with [`outcome_surprise`] for each outcome and
/// [`om_fixed::cordic::mul`] for each product. An outcome whose probability
/// is zero contributes zero (its weight is that zero; `0·ln 0` is taken at
/// its limit, and that is the only value not computed). This is what the
/// regulator's `predicted_error` term means, "expected surprise", for an
/// eviction option: the sum over its victims.
pub fn expected_outcome_surprise(
    predicted: om_ir::q32::Q32_31,
) -> Result<om_ir::q32::Q32_31, OmError> {
    use om_ir::q32::Q32_31;
    let mut total: i64 = 0;
    for (weight, h) in [
        (predicted, Happened::AskedAgain),
        (Q32_31(Q32_31::ONE.0 - predicted.0), Happened::NotAskedAgain),
    ] {
        if let OutcomeSurprise::Nats(n) = outcome_surprise(predicted, h)? {
            total = total
                .checked_add(om_fixed::cordic::mul(weight, n).0)
                .ok_or_else(|| {
                    refuse(
                        "regulator.outcome",
                        "the expected surprise overflows",
                        format!("predicted_raw={}", predicted.0),
                    )
                })?;
        }
    }
    Ok(Q32_31(total))
}

/// Postulate P-S (§3.7.1 L7a). The first observation of a key, and an
/// observation whose scale is still zero, carry no probability. Neither does
/// one whose probability is below what Q32.31 holds: the receipt records that
/// by name and the regulator goes on.
fn surprise_of(
    before: &SpecState,
    obs: &SpecObservation,
    drafted: u32,
    accepted: u32,
) -> Result<Surprise, OmError> {
    let Some(mu) = before.mu() else {
        return Ok(Surprise::None(NoSurprise::First));
    };
    let scale = before.conv().dev_scale();
    if scale == 0.0 {
        return Ok(Surprise::None(NoSurprise::ScaleZero));
    }
    let mu_after = obs.state.mu().ok_or_else(|| {
        refuse(
            "regulator.observe",
            "the law left the acceptance level unset",
            format!("drafted={drafted}, accepted={accepted}"),
        )
    })?;
    let Some((p, p_prime)) = retired::probabilities(
        Level { mu, scale },
        Level {
            mu: mu_after,
            scale: obs.state.conv().dev_scale(),
        },
        drafted,
        accepted,
    )?
    else {
        return Ok(Surprise::None(NoSurprise::OutOfRange));
    };
    Ok(Surprise::Ratio {
        before: p,
        after: p_prime,
    })
}

/// What a decision returns: the verdict and the receipt that recorded it
/// (none in Off).
#[derive(Clone, Debug, PartialEq)]
pub struct Decided {
    pub verdict: Verdict,
    pub receipt: Option<Receipt>,
}

/// What putting a draft proposal to the admission rule returns: the verdict
/// and the receipt that recorded it.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposed {
    pub verdict: ProposalVerdict,
    pub receipt: Receipt,
}

/// The regulator. Plain data: equality compares every field, with every `f64`
/// by its bits, so two regulators are equal exactly when they are
/// bit-identical.
#[derive(Clone, Debug, PartialEq)]
pub struct Regulator {
    policy: Policy,
    policy_digest: Digest32,
    op: PredictionOperator,
    head: Digest32,
    next_seq: u64,
    /// Packet SC-1c. The accumulated surprise of each candidate predictor,
    /// by tag order (Laplace, cells), over every scored outcome.
    predictors: [Accumulated; MAX_PREDICTORS],
    /// Packet J-8 wiring (audit of 2026-12-21, finding 2). One holding
    /// governor per admitted (sequence, key), stepped by every Observe of
    /// that stream with the cap [`MAX_DRAFTS`] and read by the throttle. A
    /// decision that chose an empty draft steps it once too. A pure function
    /// of the stream's Observe and Decide events, so replay rebuilds it.
    governors: BTreeMap<(SeqId, ProposerKey), Governor>,
    /// Packets J-10e and J-11. Per admitted (sequence, key), the acceptance
    /// belief of the stream under each candidate in force, updated by every
    /// Observe with the exact conjugate rule (`belief.rs`, `learning.rs`).
    /// Dropped at Release.
    streams: BTreeMap<(SeqId, ProposerKey), StreamLearning>,
    /// Packet J-11. Per proposer key, what Release does not drop: the
    /// population belief and each candidate's accumulated surprise. A pure
    /// function of the seed and the Admit, Observe and Release events, so
    /// replay rebuilds it.
    learned: BTreeMap<ProposerKey, KeyLearning>,
    /// Packet J-11. Whether history is used. Withheld is the regulator
    /// before the packet.
    learning: Learning,
    /// Packet POOLS. Per proposer key, what drafts of each kind would have
    /// saved. Release does not drop it. Empty until a chance settles.
    pools: BTreeMap<ProposerKey, Pools>,
    /// Packet POOLS. Per admitted (sequence, key), the chances whose tokens
    /// do not all exist yet, oldest first, each with its receipt's number.
    /// Dropped at Release: nobody saw how they ended.
    open: BTreeMap<(SeqId, ProposerKey), VecDeque<(u64, ChanceBody)>>,
    /// The governors' strain threshold: [`SERVED_THRESHOLD`] (unmeasured).
    holding_threshold: Option<Q32_31>,
}

/// Packet SC-1c. The surprise one predictor has accumulated: the outcomes
/// it scored, how many it gave probability zero in Q32.31 (each one an
/// infinite surprise), and the sum of the finite surprises in Q32.31 raw
/// nats. Integers only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Accumulated {
    pub scored: u64,
    pub out_of_range: u64,
    pub nats_raw: i128,
}

impl Accumulated {
    /// The order of two accumulations: more infinite surprises is worse,
    /// then a larger finite sum.
    pub(crate) fn key(&self) -> (u64, i128) {
        (self.out_of_range, self.nats_raw)
    }
}

impl Regulator {
    pub fn new(policy: Policy) -> Regulator {
        Regulator::build(policy, Learning::Withheld, BTreeMap::new())
    }

    /// Packet J-11. A regulator that uses history as `learning` says, and
    /// starts from `seed`: what an earlier run's regulator had
    /// [`Regulator::learned`]. An empty seed is a first run.
    ///
    /// Audit R15, finding F1: refuses a seed in which the candidates
    /// `learning` puts in force have not all scored the same steps (a seed
    /// learned with history withheld, carried into a run that selects).
    /// Their sums could not be compared, and an unscored candidate's sum of
    /// zero would win on no evidence.
    pub fn with_learning(
        policy: Policy,
        learning: Learning,
        seed: &BTreeMap<ProposerKey, KeyLearning>,
    ) -> Result<Regulator, OmError> {
        for (key, learned) in seed {
            if let Some((index, scored, today)) = learned.uneven(learning) {
                return Err(refuse(
                    "regulator.seed",
                    "the seed's candidates have not scored the same steps, so their sums cannot be compared",
                    format!(
                        "key={key:?}, learning={learning:?}, candidate={index}, scored={scored}, today_scored={today}"
                    ),
                ));
            }
        }
        Ok(Regulator::build(policy, learning, seed.clone()))
    }

    fn build(
        policy: Policy,
        learning: Learning,
        learned: BTreeMap<ProposerKey, KeyLearning>,
    ) -> Regulator {
        Regulator {
            policy_digest: policy_digest(&policy),
            op: PredictionOperator::new(policy.bases(), policy.version()),
            policy,
            head: Digest32::ZERO,
            next_seq: 0,
            predictors: [Accumulated::default(); MAX_PREDICTORS],
            governors: BTreeMap::new(),
            streams: BTreeMap::new(),
            learned,
            learning,
            pools: BTreeMap::new(),
            open: BTreeMap::new(),
            holding_threshold: SERVED_THRESHOLD,
        }
    }

    /// Packet J-8. The holding governor of a live (sequence, key): its two
    /// valves' tension, drift and loss, the share and the acceptance
    /// estimate. The readout PR-HOLD-θ measures the threshold from.
    pub fn holding(&self, seq: SeqId, key: ProposerKey) -> Option<&Governor> {
        self.governors.get(&(seq, key))
    }

    /// Packet J-10e. The acceptance belief of a live (sequence, key): the
    /// Beta posterior the expected free energy of a speculation decision
    /// reads (its mean for `E[N]`, its information gain for `I`).
    ///
    /// Packet J-11: of the candidates in force it is the belief of the one
    /// with the least accumulated surprise for this key now.
    pub fn belief(&self, seq: SeqId, key: ProposerKey) -> Option<&AcceptanceBelief> {
        let stream = self.streams.get(&(seq, key))?;
        Some(stream.belief(self.acting_index(key)))
    }

    fn acting_index(&self, key: ProposerKey) -> usize {
        self.learned
            .get(&key)
            .map_or(0, |k| k.acting(self.learning))
    }

    /// Packet J-11. Whether history is used.
    pub fn learning(&self) -> Learning {
        self.learning
    }

    /// Packet J-11. The candidate whose belief a decision for `key` reads
    /// now. Before anything is scored, and always when history is withheld,
    /// it is [`crate::learning::TODAY`].
    pub fn acting(&self, key: ProposerKey) -> Candidate {
        self.learning.candidates()[self.acting_index(key)]
    }

    /// Packet J-11. What each proposer key has learned: the seed of the
    /// next run.
    pub fn learned(&self) -> &BTreeMap<ProposerKey, KeyLearning> {
        &self.learned
    }

    /// The throttle of a live (sequence, key) as a speculation decision
    /// would read it now: the kappa caps of the policy's rule, the widening
    /// and the holding governor. Read-only. The served draft lane asks it
    /// before it plans a draft (audit finding 1).
    pub fn throttle(&self, seq: SeqId, key: ProposerKey) -> Result<ThrottleRecord, OmError> {
        let state = *self
            .op
            .state_of(seq, key)
            .ok_or_else(|| not_admitted("regulator.throttle", seq, key))?;
        self.throttle_record(seq, key, state)
    }

    /// Packet SC-1c. What `predictor` has accumulated.
    pub fn accumulated(&self, predictor: Predictor) -> Accumulated {
        self.predictors[usize::from(predictor.tag() - 1)]
    }

    /// Packet SC-1c. The predictor with the least accumulated surprise
    /// (fewest infinite surprises, then the least sum of nats), ties to
    /// the lower tag, so to Laplace; Laplace before anything is scored.
    /// Model selection by surprise: it reads only the scored receipts, so
    /// a replay selects the same predictor at the same point.
    pub fn selected_predictor(&self) -> Predictor {
        // Two candidates today; ties keep Laplace (the lower tag).
        if self.accumulated(Predictor::Cells).key() < self.accumulated(Predictor::Laplace).key() {
            Predictor::Cells
        } else {
            Predictor::Laplace
        }
    }

    /// Event Scored (packet SC-1c): one settled eviction scored under every
    /// candidate predictor, each line `-ln p` of what happened by
    /// [`outcome_surprise`], and each predictor's accumulation advanced.
    /// Receipted in every mode. Refuses what [`ScoredBody::new`] refuses.
    pub fn score(
        &mut self,
        block: Digest32,
        buckets: (u8, u8),
        happened: Happened,
        predictions: &[(Predictor, om_ir::q32::Q32_31)],
    ) -> Result<Receipt, OmError> {
        self.ensure_seq()?;
        let mut lines = [PredictorScore {
            predictor: Predictor::Laplace,
            predicted: om_ir::q32::Q32_31::ZERO,
            surprise: OutcomeSurprise::OutOfRange,
        }; MAX_PREDICTORS];
        if predictions.len() > MAX_PREDICTORS {
            return Err(refuse(
                "regulator.scored",
                "a scored outcome needs 1 to 2 predictors",
                format!("count={}", predictions.len()),
            ));
        }
        for (i, (p, q)) in predictions.iter().enumerate() {
            lines[i] = PredictorScore {
                predictor: *p,
                predicted: *q,
                surprise: outcome_surprise(*q, happened)?,
            };
        }
        let body = ScoredBody::new(
            crate::ir::regulator::DecisionPoint::PageResidency,
            block,
            buckets,
            happened,
            &lines[..predictions.len()],
        )?;
        let mut next = self.predictors;
        for line in body.scores() {
            let a = &mut next[usize::from(line.predictor.tag() - 1)];
            a.scored += 1;
            match line.surprise {
                OutcomeSurprise::OutOfRange => a.out_of_range += 1,
                OutcomeSurprise::Nats(n) => {
                    a.nats_raw = a.nats_raw.checked_add(i128::from(n.0)).ok_or_else(|| {
                        refuse(
                            "regulator.scored",
                            "the accumulated surprise overflows",
                            format!("predictor={:?}", line.predictor),
                        )
                    })?
                }
            }
        }
        self.predictors = next;
        Ok(self.seal_event(EventBody::Scored(body)))
    }

    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// The digest of the last receipt this regulator minted, zero if none.
    pub fn head(&self) -> Digest32 {
        self.head
    }

    /// The sequence number the next receipt will carry.
    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    /// Live (sequence, key) entries.
    pub fn live_entries(&self) -> usize {
        self.op.len()
    }

    pub fn state_of(&self, seq: SeqId, key: ProposerKey) -> Option<&SpecState> {
        self.op.state_of(seq, key)
    }

    /// The integer reading of one entry, `None` if it is not live.
    pub fn reading(&self, seq: SeqId, key: ProposerKey) -> Option<Reading> {
        self.op
            .state_of(seq, key)
            .map(|st| reading_of(self.policy.bases(), st))
    }

    fn ensure_seq(&self) -> Result<(), OmError> {
        if self.next_seq == u64::MAX {
            return Err(refuse(
                "regulator.seal",
                "the receipt sequence number would wrap",
                format!("seq={}", self.next_seq),
            ));
        }
        Ok(())
    }

    /// Mints the receipt of an event that has already passed every check and
    /// advances the chain. Callers have run `ensure_seq`.
    fn seal_event(&mut self, event: EventBody) -> Receipt {
        let receipt = seal(ReceiptBody {
            conv_def: ConvDef::AsymLogOddsV1,
            obs_def: ObsDef::SpecAcceptDevV2,
            op_def: OpDef::PredOpV2,
            kappa_def: KappaDef::Conv,
            policy: self.policy_digest,
            prev: self.head,
            seq: self.next_seq,
            event,
        });
        self.head = receipt.digest();
        self.next_seq += 1;
        receipt
    }

    /// Event Admit: fresh neutral state for each of `keys` (strictly
    /// ascending) of a sequence that is not live. Refuses a live sequence and
    /// a policy's `max_entries` overrun. This is where entries are allocated.
    pub fn admit(&mut self, seq: SeqId, keys: &[ProposerKey]) -> Result<Receipt, OmError> {
        self.ensure_seq()?;
        let list = KeyList::new(keys)?;
        if self.op.is_live(seq) {
            return Err(refuse(
                "regulator.admit",
                "the sequence is already admitted",
                format!("seq={}", seq.0),
            ));
        }
        let after = self.op.len() + keys.len();
        if after > self.policy.max_entries() as usize {
            return Err(refuse(
                "regulator.admit",
                "the policy's entry limit would be exceeded",
                format!(
                    "live={}, adding={}, max={}",
                    self.op.len(),
                    keys.len(),
                    self.policy.max_entries()
                ),
            ));
        }
        // Checked for every key before any state changes.
        let mut opened = Vec::with_capacity(keys.len());
        for &key in keys {
            let gov = Governor::new(self.holding_threshold).map_err(|r| {
                refuse(
                    "regulator.admit",
                    "the holding threshold is out of range",
                    r,
                )
            })?;
            let stream = StreamLearning::open(
                self.learned.get(&key).unwrap_or(&KeyLearning::default()),
                self.learning,
            )
            .map_err(|r| {
                refuse(
                    "regulator.admit",
                    "the learned belief of the key is not a belief",
                    r,
                )
            })?;
            opened.push((key, gov, stream));
        }
        for (key, gov, stream) in opened {
            self.op.reserve(seq, key);
            self.governors.insert((seq, key), gov);
            self.streams.insert((seq, key), stream);
            self.learned.entry(key).or_default();
        }
        Ok(self.seal_event(EventBody::Admit(AdmitBody { seq, keys: list })))
    }

    /// Event Observe: one verified observation of an admitted key. The
    /// source is the only way confidence changes (G-REG-4).
    pub fn observe(
        &mut self,
        seq: SeqId,
        key: ProposerKey,
        source: ObservationSource,
    ) -> Result<Receipt, OmError> {
        self.ensure_seq()?;
        let st = *self
            .op
            .state_of(seq, key)
            .ok_or_else(|| not_admitted("regulator.observe", seq, key))?;
        let (drafted, accepted) = source.counts();
        let obs = observe_spec(&st, u32::from(drafted), u32::from(accepted)).map_err(|skip| {
            refuse(
                "regulator.observe",
                "the law refused a step that the source type already checked",
                format!("seq={}, skip={skip:?}", seq.0),
            )
        })?;
        let surprise = surprise_of(&st, &obs, u32::from(drafted), u32::from(accepted))?;
        // The governor steps on the same counts; checked before any state
        // changes so a refusal leaves the regulator as it was.
        let mut gov = *self
            .governors
            .get(&(seq, key))
            .ok_or_else(|| not_admitted("regulator.observe", seq, key))?;
        gov.step(drafted, accepted, MAX_DRAFTS).map_err(|r| {
            refuse(
                "regulator.observe",
                "the holding governor refused counts the source type already checked",
                format!("seq={}, refusal={r}", seq.0),
            )
        })?;
        let mut stream = *self
            .streams
            .get(&(seq, key))
            .ok_or_else(|| not_admitted("regulator.observe", seq, key))?;
        let mut learned = *self
            .learned
            .get(&key)
            .ok_or_else(|| not_admitted("regulator.observe", seq, key))?;
        stream
            .observe(&mut learned, drafted, accepted)
            .map_err(|r| {
                refuse(
                    "regulator.observe",
                    "the acceptance belief refused counts the source type already checked",
                    format!("seq={}, refusal={r}", seq.0),
                )
            })?;
        let body = ObserveBody {
            seq,
            key,
            source,
            state: obs.state,
            q: obs.q,
            mu_prev: obs.mu_prev,
            e: obs.e,
            law: obs.detail,
            reading: reading_of(self.policy.bases(), &obs.state),
            surprise,
        };
        self.op.replace(seq, key, obs.state)?;
        self.governors.insert((seq, key), gov);
        self.streams.insert((seq, key), stream);
        self.learned.insert(key, learned);
        Ok(self.seal_event(EventBody::Observe(body)))
    }

    /// Engine telemetry of one decode step as the engine reported it. Zero
    /// drafted is a Skip, not an observation; counts outside the contract and
    /// a missing receipt are a Skip with reason `EngineError`.
    pub fn observe_engine(
        &mut self,
        seq: SeqId,
        key: ProposerKey,
        drafted: u32,
        accepted: u32,
        engine_receipt: Digest32,
    ) -> Result<Receipt, OmError> {
        match EngineTelemetry::new(drafted, accepted, engine_receipt) {
            Ok(t) => self.observe(seq, key, ObservationSource::EngineTelemetry(t)),
            Err(e) => self.skip_counts(seq, key, e.skip_reason(), drafted, accepted),
        }
    }

    /// Event Skip: a step the caller knows is not an observation. No state
    /// change; the receipt records the state and the caps in force.
    pub fn skip(
        &mut self,
        seq: SeqId,
        key: ProposerKey,
        why: SkipReason,
    ) -> Result<Receipt, OmError> {
        self.skip_counts(seq, key, why, 0, 0)
    }

    fn skip_counts(
        &mut self,
        seq: SeqId,
        key: ProposerKey,
        why: SkipReason,
        drafted: u32,
        accepted: u32,
    ) -> Result<Receipt, OmError> {
        self.ensure_seq()?;
        let state = *self
            .op
            .state_of(seq, key)
            .ok_or_else(|| not_admitted("regulator.skip", seq, key))?;
        let r = reading_of(self.policy.bases(), &state);
        Ok(self.seal_event(EventBody::Skip(SkipBody {
            seq,
            key,
            why,
            drafted,
            accepted,
            state,
            l_cap: r.l_cap,
            lanes_cap: r.lanes_cap,
        })))
    }

    /// Event Outcome (packet SC-1b): the settled outcome of one eviction is
    /// scored. `predicted` is the probability, Q32.31, that the block would
    /// be asked again inside its window; the surprise is `-ln p` of what
    /// happened ([`outcome_surprise`]). No state changes besides the chain:
    /// the regulator's conviction state is per (sequence, key) speculation
    /// and an eviction outcome is not a speculation trial. Receipted in every
    /// mode, as every event but Decide is.
    pub fn outcome(
        &mut self,
        block: Digest32,
        buckets: (u8, u8),
        predicted: om_ir::q32::Q32_31,
        happened: Happened,
    ) -> Result<Receipt, OmError> {
        self.ensure_seq()?;
        let body = OutcomeBody::new(
            crate::ir::regulator::DecisionPoint::PageResidency,
            block,
            buckets.0,
            buckets.1,
            predicted,
            happened,
            outcome_surprise(predicted, happened)?,
        )?;
        Ok(self.seal_event(EventBody::Outcome(body)))
    }

    /// Event Release: all state of the sequence is discarded, in O(k log n)
    /// for its k keys. Refuses a sequence that is not live.
    pub fn release(&mut self, seq: SeqId) -> Result<Receipt, OmError> {
        self.ensure_seq()?;
        // Packet J-11 (U1): each key's stream goes to its population. Worked
        // out for every key before any state changes.
        let mut closed = [None; MAX_KEYS_PER_SEQ];
        let live = self
            .streams
            .range((seq, ProposerKey([0; 32]))..=(seq, ProposerKey([0xff; 32])));
        for (slot, (&(_, key), stream)) in closed.iter_mut().zip(live) {
            let mut learned = self.learned.get(&key).copied().unwrap_or_default();
            stream.close(&mut learned).map_err(|r| {
                refuse(
                    "regulator.release",
                    "the stream's counts do not fit the population belief",
                    format!("seq={}, refusal={r}", seq.0),
                )
            })?;
            *slot = Some((key, learned));
        }
        let (keys, n) = self.op.release_keys(seq)?;
        for (key, learned) in closed.into_iter().flatten() {
            self.learned.insert(key, learned);
        }
        for key in &keys[..n] {
            self.governors.remove(&(seq, *key));
            self.streams.remove(&(seq, *key));
            self.open.remove(&(seq, *key));
        }
        let list = KeyList::new(&keys[..n])?;
        Ok(self.seal_event(EventBody::Release(ReleaseBody { seq, keys: list })))
    }

    /// Event Chance (packet POOLS): lane `key` could draft for `seq` from
    /// evidence of the kind `held`. `prices` are the lengths that fit its
    /// proposal and what each costs; `default` is the length the caller drafts
    /// without the pools. Returns the length to draft: the rule's
    /// ([`crate::balance`]) in Acting, the default in Shadow. Off refuses. The
    /// caller owes a [`Regulator::settle`] once the tokens exist.
    pub fn chance(
        &mut self,
        seq: SeqId,
        key: ProposerKey,
        held: Held,
        prices: &[Price],
        default: u8,
    ) -> Result<(u8, Receipt), OmError> {
        self.ensure_seq()?;
        if self.op.state_of(seq, key).is_none() {
            return Err(not_admitted("regulator.chance", seq, key));
        }
        crate::ir::chance::check_prices(prices)?;
        let waiting = self.open.get(&(seq, key)).map_or(0, VecDeque::len);
        if waiting >= usize::from(MAX_DRAFTS) {
            // A chance settles within its longest draft, and a step makes one
            // and at least a token.
            return Err(refuse(
                "regulator.chance",
                "more chances wait for their tokens than a draft is long",
                format!("seq={}, waiting={waiting}", seq.0),
            ));
        }
        let (leak, says) = match self.pools.get(&key) {
            Some(pools) => pools.says(held, prices),
            None => (crate::ir::regulator::Leak::Per512, [0; MAX_LENGTHS]),
        };
        let mode = self.policy.mode();
        let says = &says[..prices.len()];
        let body = ChanceBody::new(seq, key, held, mode, leak, prices, says, default)?;
        self.open
            .entry((seq, key))
            .or_default()
            .push_back((self.next_seq, body));
        Ok((body.chosen(), self.seal_event(EventBody::Chance(body))))
    }

    /// Event Settled (packet POOLS): the first `right` tokens proposed at the
    /// oldest open chance of (`seq`, `key`) are the ones the sequence
    /// produced. The pools of the lane take it. Refuses when none is open.
    pub fn settle(&mut self, seq: SeqId, key: ProposerKey, right: u8) -> Result<Receipt, OmError> {
        self.ensure_seq()?;
        let queue = self.open.get_mut(&(seq, key));
        let Some((queue, (number, chance))) =
            queue.and_then(|q| q.front().copied().map(|c| (q, c)))
        else {
            return Err(refuse(
                "regulator.settle",
                "no chance is open",
                format!("seq={}, key={key:?}", seq.0),
            ));
        };
        let body = SettledBody::new(seq, key, number, chance.held(), chance.most(), right)?;
        queue.pop_front();
        self.pools
            .entry(key)
            .or_default()
            .take(chance.held(), chance.prices(), right);
        Ok(self.seal_event(EventBody::Settled(body)))
    }

    /// Event Propose (packet B1-LANE): puts a draft proposal of lane `key` for
    /// `seq` to the one admission rule ([`crate::proposal::admission`])
    /// against the state the sequence is in (`at`) and this regulator's
    /// policy digest, and records the verdict. A refused proposal is a
    /// receipted verdict, not an error; the error is a (sequence, key) that
    /// is not admitted. No state changes: what the drafts earn is an
    /// Observe of the verify pass, as for any engine telemetry.
    pub fn propose(
        &mut self,
        seq: SeqId,
        key: ProposerKey,
        header: ProposalHeader,
        at: ProposalBinding,
    ) -> Result<Proposed, OmError> {
        self.ensure_seq()?;
        if self.op.state_of(seq, key).is_none() {
            return Err(not_admitted("regulator.propose", seq, key));
        }
        let verdict = admission(&header, &at, self.policy_digest);
        let receipt = self.seal_event(EventBody::Propose(ProposeBody {
            seq,
            key,
            header,
            at,
            verdict,
        }));
        Ok(Proposed { verdict, receipt })
    }

    /// Event Decide. See the module documentation for the three modes.
    ///
    /// Kappa is read only to throttle: for a speculation decision the caps of
    /// the policy's [`ThrottleRule`] (and the holding governor) mark options
    /// inadmissible. F is computed from the options' costs and the policy's
    /// weights; a decision with `β` is scored by
    /// [`crate::benefit::objective`] instead. The regulator proposes the
    /// least-scoring admissible option; Acting returns it, Shadow and Off
    /// return the caller's default. Acting with no admissible option is a
    /// refusal.
    pub fn decide(&mut self, subject: Subject, decision: &Decision) -> Result<Decided, OmError> {
        let options = decision.options();
        if self.policy.mode() == Mode::Off {
            let verdict = Verdict::new(decision, Mode::Off, decision.default_index(), None, &[])?;
            return Ok(Decided {
                verdict,
                receipt: None,
            });
        }
        // Packet GOV: a decision of the agent loop is shadow only (Q12) but
        // for the reset trigger (packet GOV-ACT); an acting regulator does
        // not take another.
        if self.policy.mode() == Mode::Acting
            && options
                .iter()
                .any(|o| o.action().is_loop() && !o.action().may_act_in_loop())
        {
            return Err(crate::ir::regulator::ActingRefusal::Loop {
                option: decision.default_index(),
            }
            .into());
        }
        self.ensure_seq()?;
        let weights = self.policy.weights().value_uncalibrated();

        let mut throttle: Option<ThrottleRecord> = None;
        if decision.point() == crate::ir::regulator::DecisionPoint::Speculation {
            let Subject::Stream { seq, key } = subject else {
                return Err(refuse(
                    "regulator.decide",
                    "a speculation decision is about one stream",
                    "subject=Engine",
                ));
            };
            let state = *self
                .op
                .state_of(seq, key)
                .ok_or_else(|| not_admitted("regulator.decide", seq, key))?;
            throttle = Some(self.throttle_record(seq, key, state)?);
        }

        let filler = OptionTerms {
            admissible: false,
            terms: FreeEnergyTerms {
                surprise: 0,
                tokens: 0,
                micros: 0,
                pages: 0,
                total: 0,
                cost: 0,
                info_gain: 0,
                numer: 0,
                denom: 0,
            },
        };
        let mut terms = [filler; MAX_OPTIONS];
        for (slot, option) in terms.iter_mut().zip(options) {
            let admissible = match (&throttle, option.action()) {
                (Some(t), PlanAction::Speculate { draft_len, lanes }) => {
                    draft_len <= t.caps_used.draft && lanes <= t.caps_used.lanes
                }
                _ => true,
            };
            let terms = if let Some(beta) = decision.beta() {
                let Calibration::Uncalibrated { value: beta } = beta;
                benefit::objective(
                    &weights,
                    beta,
                    option.action(),
                    &option.cost(),
                    decision.acceptance(),
                )
                .map_err(|e| match e {
                    BenefitRefusal::Refused(err) => err,
                    other => OmError::Refused(other.to_string()),
                })?
            } else {
                terms_of(&weights, &option.cost())?
            };
            *slot = OptionTerms { admissible, terms };
        }
        let terms = &terms[..options.len()];
        self.bind_to_belief(subject, decision)?;
        let mode = self.policy.mode();
        if mode == Mode::Acting
            && decision.beta().is_some()
            && uncalibrated(self.policy.weights(), decision.beta())
        {
            return Err(refuse(
                "regulator.decide",
                "acting refuses an uncalibrated weight or beta",
                "calibration=uncalibrated",
            ));
        }
        let proposed = if decision.beta().is_some() {
            argmin_g(terms)?
        } else {
            argmin(terms)
        };
        let chosen = match mode {
            Mode::Shadow | Mode::Off => decision.default_index(),
            Mode::Acting => proposed.ok_or_else(|| {
                refuse(
                    "regulator.decide",
                    "no option is admissible under the throttle",
                    format!("point={:?}, options={}", decision.point(), options.len()),
                )
            })?,
        };
        let verdict = Verdict::new(decision, mode, chosen, proposed, terms)?;
        let body = DecideBody::new(subject, *decision, verdict, throttle)?;
        // A speculation step that drafts nothing is still a decode step of
        // the stream: its holding governor leaks by one step (u = 0, v = 0),
        // so a governor that answered Stop can recover. Without it a stopped
        // stream would never draft again and never be observed again.
        if let (Subject::Stream { seq, key }, Some(_)) = (subject, &throttle) {
            if let PlanAction::Speculate { draft_len: 0, .. } = options[chosen].action() {
                let gov = self
                    .governors
                    .get_mut(&(seq, key))
                    .ok_or_else(|| not_admitted("regulator.decide", seq, key))?;
                gov.step(0, 0, MAX_DRAFTS).map_err(|r| {
                    refuse(
                        "regulator.decide",
                        "the holding governor refused an empty step",
                        r,
                    )
                })?;
            }
        }
        let receipt = self.seal_event(EventBody::Decide(body));
        Ok(Decided {
            verdict,
            receipt: Some(receipt),
        })
    }

    /// Audit R15, finding F2. A free-energy speculation decision about one
    /// stream must have read this regulator's belief of that stream: each
    /// draft option's `I` and posterior `E[N]`, where given, equal what the
    /// belief the regulator holds now gives for that length. Without this
    /// a Decide receipt does not show that the decision read the (possibly
    /// learned) belief, and replay under another learning or seed would
    /// reproduce the receipts while rebuilding other beliefs. A version-1
    /// decision carries neither term and is not checked.
    fn bind_to_belief(&self, subject: Subject, decision: &Decision) -> Result<(), OmError> {
        let (Some(_), Subject::Stream { seq, key }) = (decision.beta(), subject) else {
            return Ok(());
        };
        if decision.point() != crate::ir::regulator::DecisionPoint::Speculation {
            return Ok(());
        }
        let belief = self
            .belief(seq, key)
            .ok_or_else(|| not_admitted("regulator.decide", seq, key))?;
        for (index, option) in decision.options().iter().enumerate() {
            let PlanAction::Speculate { draft_len, .. } = option.action() else {
                continue;
            };
            let cost = option.cost();
            let held = |what: &str, r: crate::belief::BeliefRefusal| {
                refuse(
                    "regulator.decide",
                    "the stream's belief refused a term of a draft option",
                    format!("option={index}, draft_len={draft_len}, term={what}, refusal={r}"),
                )
            };
            if let Some(given) = cost.info_gain {
                let own = belief
                    .information_gain(draft_len)
                    .map_err(|r| held("info_gain", r))?;
                if given != own {
                    return Err(refuse(
                        "regulator.decide",
                        "a draft option's information gain is not the stream's belief's",
                        format!(
                            "seq={}, option={index}, draft_len={draft_len}, given_raw={}, belief_raw={}, acting={:?}",
                            seq.0,
                            given.0,
                            own.0,
                            self.acting(key)
                        ),
                    ));
                }
            }
            if let Some(given) = cost.expected_accepted {
                let own = belief
                    .expected_accepted(draft_len)
                    .map_err(|r| held("expected_accepted", r))?;
                if given != own {
                    return Err(refuse(
                        "regulator.decide",
                        "a draft option's expected accepted count is not the stream's belief's",
                        format!(
                            "seq={}, option={index}, draft_len={draft_len}, given_raw={}, belief_raw={}, acting={:?}",
                            seq.0,
                            given.0,
                            own.0,
                            self.acting(key)
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// The Shadow benefit report of a speculation decision (§3.6, packet
    /// J-5): F per emitted token of each option, with the stream's level
    /// `mu` as the acceptance (POSTULATE M) and the throttle's caps as the
    /// admissible set. Read-only: no receipt, no state change, and `decide`
    /// does not read it, so Off and every recorded receipt are unchanged and
    /// Acting does not choose on this report. It is a pure function of the state
    /// the log replays to and the decision, so a replayed regulator gives the
    /// same report.
    pub fn score_drafts(
        &self,
        subject: Subject,
        decision: &Decision,
    ) -> Result<DraftScores, BenefitRefusal> {
        if self.policy.mode() == Mode::Off {
            return Err(BenefitRefusal::ModeOff);
        }
        if decision.point() != crate::ir::regulator::DecisionPoint::Speculation {
            return Err(BenefitRefusal::NotSpeculation { option: 0 });
        }
        let Subject::Stream { seq, key } = subject else {
            return Err(BenefitRefusal::Refused(refuse(
                "regulator.benefit",
                "a speculation decision is about one stream",
                "subject=Engine",
            )));
        };
        let state = *self
            .op
            .state_of(seq, key)
            .ok_or_else(|| BenefitRefusal::Refused(not_admitted("regulator.benefit", seq, key)))?;
        let mu = state.mu().ok_or(BenefitRefusal::NoAcceptanceEstimate)?;
        let acceptance = crate::cordic::from_f64(mu);
        let caps = self
            .throttle_record(seq, key, state)
            .map_err(BenefitRefusal::Refused)?
            .caps_used;
        let options = decision.options();
        let filler = Scored {
            action: PlanAction::Speculate {
                draft_len: 0,
                lanes: 0,
            },
            cost: options[0].cost(),
            acceptance,
            admissible: false,
        };
        let mut items = [filler; MAX_OPTIONS];
        for (slot, o) in items.iter_mut().zip(options) {
            let admissible = match o.action() {
                PlanAction::Speculate { draft_len, lanes } => {
                    draft_len <= caps.draft && lanes <= caps.lanes
                }
                _ => false,
            };
            *slot = Scored {
                action: o.action(),
                cost: o.cost(),
                acceptance,
                admissible,
            };
        }
        score(
            &self.policy.weights().value_uncalibrated(),
            &items[..options.len()],
            decision.default_index(),
        )
    }

    /// What kappa does to the caps of one stream. Kappa only subtracts
    /// ([`Throttle`]); the widening is zero while no drift estimator exists
    /// (`H-REGULATOR-01`, [`DriftEstimator`]). Any answer of the estimator
    /// other than that hole is a refusal naming the answer, never a panic and
    /// never read as "no widening".
    ///
    /// The holding governor of the stream (packet J-8) then may only
    /// shorten the draft cap ([`crate::holding::Throttle::apply`] never
    /// lengthens). While its threshold is unmeasured it answers
    /// `ThresholdNotMeasured` and keeps the cap; any other refusal is an
    /// error, never read as "keep".
    fn throttle_record(
        &self,
        seq: SeqId,
        key: ProposerKey,
        state: SpecState,
    ) -> Result<ThrottleRecord, OmError> {
        let bases = self.policy.bases();
        let reading = reading_of(bases, &state);
        let base = Caps {
            draft: bases.l_base(),
            lanes: bases.lanes_base(),
        };
        let (pl, pn) = caps_for(bases, reading.kappa_q);
        // `caps_for` never exceeds its base (the fraction is at most one
        // half over one half), and the bases are `u8`; the conversion still
        // refuses rather than wrap.
        let narrow = |v: u32, field: &str| {
            u8::try_from(v).map_err(|_| {
                refuse(
                    "regulator.throttle_record",
                    "a proportional cap exceeds its u8 base",
                    format!("field={field}, cap={v}"),
                )
            })
        };
        let proportional = Caps {
            draft: narrow(pl, "draft")?,
            lanes: narrow(pn, "lanes")?,
        };
        let band = if reading.status == Status::Strained {
            proportional
        } else {
            base
        };
        let rule = self.policy.rule();
        let in_force = match rule {
            ThrottleRule::StrainedBand => band,
            ThrottleRule::Proportional => proportional,
        };
        // θ is not measured, so the estimator refuses and the recorded
        // widening stays zero (H-REGULATOR-01, packet J-10c).
        // Only the named hole maps to zero: any other answer is a defect in
        // this call and must not be read as "no widening".
        let widening =
            match DriftEstimator.estimate(None, None) {
                Err(OmError::Hole {
                    id: HoleId::Regulator01,
                    ..
                }) => Widening::NONE,
                other => return Err(refuse(
                    "regulator.throttle_record",
                    "the drift estimator answered something other than H-REGULATOR-01 without θ",
                    format!("answer={other:?}"),
                )),
            };
        let mut used = compose(base, Throttle::from_caps(base, in_force), widening);
        let gov = self
            .governors
            .get(&(seq, key))
            .ok_or_else(|| not_admitted("regulator.throttle_record", seq, key))?;
        match gov.throttle() {
            Ok(t) => used.draft = t.apply(used.draft),
            Err(HoldingRefusal::ThresholdNotMeasured) => {}
            Err(other) => {
                return Err(refuse(
                    "regulator.throttle_record",
                    "the holding governor refused its own state",
                    other,
                ))
            }
        }
        Ok(ThrottleRecord {
            state,
            reading,
            rule,
            caps_band: band,
            caps_proportional: proportional,
            caps_used: used,
            widening: widening.caps(),
        })
    }

    /// Runs a recorded event again. [`replay`] uses it.
    pub fn apply(&mut self, event: &EventBody) -> Result<Receipt, OmError> {
        match event {
            EventBody::Admit(b) => self.admit(b.seq, b.keys.keys()),
            EventBody::Observe(b) => self.observe(b.seq, b.key, b.source),
            EventBody::Skip(b) => self.skip_counts(b.seq, b.key, b.why, b.drafted, b.accepted),
            EventBody::Release(b) => self.release(b.seq),
            EventBody::Propose(b) => Ok(self.propose(b.seq, b.key, b.header, b.at)?.receipt),
            EventBody::Outcome(b) => {
                self.outcome(b.block(), b.buckets(), b.predicted(), b.happened())
            }
            EventBody::Scored(b) => {
                let mut preds = [(Predictor::Laplace, om_ir::q32::Q32_31::ZERO); MAX_PREDICTORS];
                for (i, l) in b.scores().iter().enumerate() {
                    preds[i] = (l.predictor, l.predicted);
                }
                self.score(
                    b.block(),
                    b.buckets(),
                    b.happened(),
                    &preds[..b.scores().len()],
                )
            }
            EventBody::Chance(b) => Ok(self
                .chance(b.seq(), b.key(), b.held(), b.prices(), b.default())?
                .1),
            EventBody::Settled(b) => self.settle(b.seq(), b.key(), b.right()),
            EventBody::Decide(b) => {
                self.decide(b.subject(), b.decision())?
                    .receipt
                    .ok_or_else(|| {
                        refuse(
                            "regulator.replay",
                            "the log holds a decision receipt but the policy's mode is Off",
                            "mode=Off",
                        )
                    })
            }
        }
    }
}

/// Acting on a version-2 decision is closed while the weights or β are
/// uncalibrated. `Calibration` has no measured variant, so this is closed
/// today; a measured variant has to be named in this match.
fn uncalibrated(
    weights: Calibration<crate::ir::regulator::Weights>,
    beta: Option<Calibration<om_ir::q32::Q32_31>>,
) -> bool {
    let weights_closed = matches!(weights, Calibration::Uncalibrated { .. });
    let beta_closed = matches!(beta, Some(Calibration::Uncalibrated { .. }));
    weights_closed || beta_closed
}

/// Rebuilds a regulator from a verified log by running every recorded event
/// again under the log's policy and requiring each minted receipt to equal
/// the logged one. The result is bit-identical to the regulator that wrote the
/// log (gate G-REG-1). The first divergence is a refusal naming the receipt.
pub fn replay(log: &RegulatorLog) -> Result<Regulator, OmError> {
    replay_with(log, Learning::Withheld, &BTreeMap::new())
}

/// [`replay`] for a regulator made by [`Regulator::with_learning`]: the same
/// `learning` and the same `seed` the run started from. The events do not
/// say which they were; the run's manifest has to.
pub fn replay_with(
    log: &RegulatorLog,
    learning: Learning,
    seed: &BTreeMap<ProposerKey, KeyLearning>,
) -> Result<Regulator, OmError> {
    let mut regulator = Regulator::with_learning(*log.policy(), learning, seed)?;
    for (index, logged) in log.receipts().iter().enumerate() {
        if let crate::ir::regulator::EventBody::Observe(b) = &logged.body().event {
            if b.surprise == om_ir::surprise::Surprise::Absent {
                return Err(refuse(
                    "regulator.replay",
                    "the receipt has no surprise field",
                    format!("receipt={index}"),
                ));
            }
        }
        let minted = regulator.apply(&logged.body().event).map_err(|cause| {
            refuse(
                "regulator.replay",
                "an event could not be run again",
                format!("receipt={index}, cause=\"{cause}\""),
            )
        })?;
        if minted.digest() != logged.digest() {
            return Err(refuse(
                "regulator.replay",
                "a replayed receipt differs from the logged one",
                format!(
                    "receipt={index}, logged={}, replayed={}",
                    logged.digest(),
                    minted.digest()
                ),
            ));
        }
    }
    Ok(regulator)
}

#[cfg(test)]
mod holding_wiring {
    //! The holding governor inside the regulator (audit 2026-12-21, finding
    //! 2): stepped by Observe, read by the throttle, rebuilt by replay. The
    //! threshold is unmeasured on the served path; these tests set one on a
    //! private field to show what the throttle does once PR-HOLD-θ measures
    //! it.
    use super::*;
    use crate::ir::regulator::{Bases, PolicyVersion, Weights};

    fn policy(mode: Mode) -> Policy {
        Policy::new(
            PolicyVersion(1),
            Bases::new(MAX_DRAFTS, 1).unwrap(),
            mode,
            ThrottleRule::StrainedBand,
            8,
            Calibration::Uncalibrated {
                value: Q32_31::HALF,
            },
            Calibration::Uncalibrated {
                value: Weights::new(Q32_31::ONE, Q32_31::ONE, Q32_31::ZERO, Q32_31::ONE).unwrap(),
            },
        )
        .unwrap()
    }

    const K: ProposerKey = ProposerKey([7; 32]);

    /// Alternating all-accepted and all-rejected drafts of 16: the share
    /// swings by one every step, the largest drift there is.
    fn swing(reg: &mut Regulator, steps: u32) {
        for i in 0..steps {
            let accepted = if i % 2 == 0 { 16 } else { 0 };
            reg.observe_engine(SeqId(1), K, 16, accepted, Digest32([i as u8 + 1; 32]))
                .unwrap();
        }
    }

    #[test]
    fn the_served_threshold_is_unmeasured_and_keeps_every_cap() {
        let mut reg = Regulator::new(policy(Mode::Shadow));
        reg.admit(SeqId(1), &[K]).unwrap();
        swing(&mut reg, 40);
        let gov = reg.holding(SeqId(1), K).unwrap();
        assert_eq!(gov.steps(), 40, "every observation steps the governor");
        assert!(gov.fast().loss().0 > 0, "the readout moves");
        assert_eq!(
            gov.throttle(),
            Err(HoldingRefusal::ThresholdNotMeasured),
            "H-REGULATOR-01 stays open on the served path"
        );
        let t = reg.throttle(SeqId(1), K).unwrap();
        let mut keep = reg.clone();
        keep.holding_threshold = None;
        assert_eq!(t, keep.throttle(SeqId(1), K).unwrap());
    }

    #[test]
    fn a_measured_threshold_only_shortens_and_a_strained_fast_valve_stops() {
        let mut reg = Regulator::new(policy(Mode::Shadow));
        // A small strain line: any sustained swing crosses it.
        reg.holding_threshold = Some(Q32_31(Q32_31::ONE.0 / 64));
        reg.admit(SeqId(1), &[K]).unwrap();
        let before = reg.throttle(SeqId(1), K).unwrap().caps_used.draft;
        swing(&mut reg, 40);
        let gov = *reg.holding(SeqId(1), K).unwrap();
        assert_eq!(
            gov.throttle(),
            Ok(crate::holding::Throttle::Stop),
            "{gov:?}"
        );
        let after = reg.throttle(SeqId(1), K).unwrap().caps_used.draft;
        assert_eq!(after, 0, "the fast valve strained stops drafting");
        assert!(before > 0);
    }

    #[test]
    fn a_stopped_stream_leaks_on_each_empty_speculation_step_and_recovers() {
        use crate::ir::regulator::{DecisionPoint, PlanCost, PlanOption};
        let mut reg = Regulator::new(policy(Mode::Acting));
        reg.holding_threshold = Some(Q32_31(Q32_31::ONE.0 / 64));
        reg.admit(SeqId(1), &[K]).unwrap();
        swing(&mut reg, 40);
        assert_eq!(reg.throttle(SeqId(1), K).unwrap().caps_used.draft, 0);
        let cost = |t| PlanCost {
            expected_tokens: t,
            expected_micros: 0,
            pages: 0,
            predicted_error: Q32_31::ZERO,
            info_gain: None,
            expected_accepted: None,
        };
        let opts = [
            PlanOption::new(
                PlanAction::Speculate {
                    draft_len: 4,
                    lanes: 0,
                },
                cost(5),
            )
            .unwrap(),
            PlanOption::new(
                PlanAction::Speculate {
                    draft_len: 0,
                    lanes: 0,
                },
                cost(1),
            )
            .unwrap(),
        ];
        let d = Decision::new(DecisionPoint::Speculation, &opts, 0).unwrap();
        let subject = Subject::Stream {
            seq: SeqId(1),
            key: K,
        };
        let mut steps = 0;
        while reg.throttle(SeqId(1), K).unwrap().caps_used.draft == 0 {
            let v = reg.decide(subject, &d).unwrap().verdict;
            assert_eq!(v.chosen(), 1, "acting takes the only admissible option");
            steps += 1;
            assert!(steps < 200, "the stopped stream never recovered");
        }
        assert_eq!(reg.holding(SeqId(1), K).unwrap().steps(), 40 + steps);
    }

    #[test]
    fn release_drops_the_governor_and_replay_rebuilds_it() {
        let mut reg = Regulator::new(policy(Mode::Shadow));
        let mut log = crate::receipt::RegulatorLog::new(*reg.policy());
        log.append(reg.admit(SeqId(1), &[K]).unwrap()).unwrap();
        for i in 0..9u32 {
            let r = reg
                .observe_engine(SeqId(1), K, 4, i % 5, Digest32([i as u8 + 1; 32]))
                .unwrap();
            log.append(r).unwrap();
        }
        let replayed = replay(&log).unwrap();
        assert_eq!(replayed.holding(SeqId(1), K), reg.holding(SeqId(1), K));
        assert_eq!(replayed, reg);
        reg.release(SeqId(1)).unwrap();
        assert!(reg.holding(SeqId(1), K).is_none());
        assert!(reg.governors.is_empty());
        assert!(reg.streams.is_empty());
    }
}
