//! The amplitude ledger fed from a recorded run's regulator log (audit of
//! 2026-12-21, finding 4; packet P7-01's feed, ONE_MIND §3.7.1 and §3.7.4).
//!
//! Provenance: written in this repository. No source file is carried.
//!
//! P7-01 made the regulator emit the surprise each committed outcome retired
//! (the Observe receipt's `surprise`, postulate P-S) and `om_torus::feed`
//! step a ledger by `p' / p`. Nothing on the runtime path called the feed.
//! This module is that caller: it reads a run's verified regulator log and
//! steps one ledger per (sequence, key) stream, in receipt order, from its
//! Admit to its Release. It changes nothing in the run and writes nothing.
//!
//! The ledger has no default parameters (leak, drive, threshold, octave,
//! starting amplitude; `LedgerQ::new`): the caller supplies them, and a
//! refusal names the one that was refused. No value is chosen here.
//!
//! [`holding_series`] reads the other quantity the receipts determine
//! without recording it: the holding governor of each stream (packet J-8,
//! wired into the regulator 2026-12-21). It replays the log event by event,
//! requires every receipt to reproduce, and reads the governor after each
//! Observe. That is the readout PR-SPEC-1's θ is measured from.
//!
//! Why a replay of the log and not a step inside the decode loop: the
//! ledger's consumer (the D-2 state's radius, T-S1 and the new transformer)
//! does not exist on the served path yet, and every input the ledger needs
//! is in the receipts, so the replay gives the same ledger a live step would
//! (the feed is a pure function of the surprises in order) without adding
//! state to the step.

use crate::journal::read_regular;
use crate::policy::refuse;
use crate::run::{RunManifest, FILE_MANIFEST, FILE_REGULATOR};
use om_ir::digest::Digest32;
use om_ir::q32::Q32_31;
use om_ir::surprise::{NoSurprise, Surprise};
use om_ir::OmError;
use om_regulator::ir::regulator::{EventBody, ProposerKey, SeqId};
use om_regulator::{Regulator, RegulatorLog};
use om_torus::feed::{step, Feed, FeedReceipt, Taken};
use om_torus::ledger::LedgerQ;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

/// The ledger's parameters, every one the caller's. Two are equal when every
/// field has the same bits, so the type is `Eq` (a NaN equals itself here;
/// [`LedgerQ::new`] refuses it anyway).
#[derive(Clone, Copy, Debug)]
pub struct LedgerParams {
    /// The leak per step, in `[0, 1)`.
    pub rho: f64,
    /// The drive, at least zero.
    pub drive: f64,
    /// The crossing threshold.
    pub threshold: f64,
    /// The octave `U` a crossing shrinks the amplitude by (`e^-U`).
    pub octave: f64,
    /// The starting amplitude.
    pub amplitude: f64,
}

impl PartialEq for LedgerParams {
    fn eq(&self, other: &Self) -> bool {
        self.bits() == other.bits()
    }
}

impl Eq for LedgerParams {}

impl LedgerParams {
    fn bits(&self) -> [u64; 5] {
        [
            self.rho.to_bits(),
            self.drive.to_bits(),
            self.threshold.to_bits(),
            self.octave.to_bits(),
            self.amplitude.to_bits(),
        ]
    }

    fn ledger(&self) -> Result<LedgerQ, OmError> {
        LedgerQ::new(
            self.rho,
            self.drive,
            self.threshold,
            self.octave,
            self.amplitude,
        )
        .map_err(|r| {
            refuse(
                "drive.ledger",
                "the ledger refused its parameters",
                format!("refusal={r:?}, params={self:?}"),
            )
        })
    }
}

/// One stream's ledger after the run: every committed outcome of the
/// stream stepped it once, ratio or held.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamLedger {
    pub seq: SeqId,
    pub key: ProposerKey,
    pub feed: Feed,
    pub receipts: Vec<FeedReceipt>,
}

impl StreamLedger {
    /// Steps that multiplied a ratio into the ledger.
    pub fn ratio_steps(&self) -> usize {
        self.receipts
            .iter()
            .filter(|r| matches!(r.taken, Taken::Ratio(_)))
            .count()
    }
}

/// The ledgers of every stream of `log`, in the order their sequences were
/// admitted, keys ascending within one admission. A stream observed before
/// it was admitted, or a receipt whose surprise field is absent, is a
/// refusal naming the receipt.
pub fn feed_log(log: &RegulatorLog, params: LedgerParams) -> Result<Vec<StreamLedger>, OmError> {
    let fresh = params.ledger()?;
    let mut live: BTreeMap<(SeqId, ProposerKey), usize> = BTreeMap::new();
    let mut out: Vec<StreamLedger> = Vec::new();
    for (index, receipt) in log.receipts().iter().enumerate() {
        match &receipt.body().event {
            EventBody::Admit(b) => {
                for &key in b.keys.keys() {
                    live.insert((b.seq, key), out.len());
                    out.push(StreamLedger {
                        seq: b.seq,
                        key,
                        feed: Feed::new(fresh),
                        receipts: Vec::new(),
                    });
                }
            }
            EventBody::Observe(b) => {
                let at = *live.get(&(b.seq, b.key)).ok_or_else(|| {
                    refuse(
                        "drive.ledger",
                        "an observation of a stream that is not admitted",
                        format!("receipt={index}, seq={}", b.seq.0),
                    )
                })?;
                if b.surprise == Surprise::Absent {
                    return Err(refuse(
                        "drive.ledger",
                        "an observation has no surprise field; it predates P7-01 and is not read as zero",
                        format!("receipt={index}, seq={}", b.seq.0),
                    ));
                }
                let s = &mut out[at];
                let r = step(&mut s.feed, b.surprise).map_err(|e| {
                    refuse(
                        "drive.ledger",
                        "the feed refused a step",
                        format!("receipt={index}, {e}"),
                    )
                })?;
                s.receipts.push(r);
            }
            EventBody::Release(b) => {
                for &key in b.keys.keys() {
                    live.remove(&(b.seq, key));
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

/// The SHA-256 of every stream's feed receipts in order: index, the step
/// taken (a tag, then the ratio's raw bits or the held reason's tag), the
/// raw amplitude and the crossings, big-endian. Two runs fed the same way
/// give the same digest.
pub fn feed_digest(streams: &[StreamLedger]) -> Digest32 {
    let mut h = Sha256::new();
    h.update(b"om-drive-ledger-feed-v1");
    for s in streams {
        h.update(s.seq.0.to_be_bytes());
        h.update(s.key.0);
        h.update((s.receipts.len() as u64).to_be_bytes());
        for r in &s.receipts {
            h.update(r.index.to_be_bytes());
            match r.taken {
                Taken::Ratio(q) => {
                    h.update([1]);
                    h.update(q.0.to_be_bytes());
                }
                Taken::Held(why) => h.update([
                    2,
                    match why {
                        NoSurprise::First => 1,
                        NoSurprise::ScaleZero => 2,
                        NoSurprise::OutOfRange => 3,
                    },
                ]),
            }
            h.update(r.raw.0.to_be_bytes());
            h.update(r.crossings.to_be_bytes());
        }
    }
    Digest32(h.finalize().into())
}

/// Reads a run directory's regulator log, verified against the head its
/// manifest holds, and the manifest's digest.
pub fn read_regulator_log(dir: &Path) -> Result<(RegulatorLog, Digest32), OmError> {
    let read = |name: &str| {
        read_regular(&dir.join(name)).map_err(|e| {
            refuse(
                "drive.ledger",
                "a run file cannot be read",
                format!("file={name}, dir={}, {e}", dir.display()),
            )
        })
    };
    let manifest = RunManifest::decode(&read(FILE_MANIFEST)?)?;
    let log = RegulatorLog::decode_verified(&read(FILE_REGULATOR)?, manifest.heads.regulator)?;
    Ok((log, manifest.digest()))
}

/// The scheduler's decision log of a written run, verified against the
/// manifest's head (stage OFF's runner reads evictions, spills and restores
/// from it: `om-server decisions`).
pub fn read_decision_log(dir: &Path) -> Result<(om_sched::DecisionLog, Digest32), OmError> {
    let read = |name: &str| {
        read_regular(&dir.join(name)).map_err(|e| {
            refuse(
                "drive.ledger",
                "a run file cannot be read",
                format!("file={name}, dir={}, {e}", dir.display()),
            )
        })
    };
    let manifest = RunManifest::decode(&read(FILE_MANIFEST)?)?;
    let log = om_sched::DecisionLog::decode_verified(
        &read(crate::run::FILE_DECISIONS)?,
        manifest.heads.decision,
    )?;
    Ok((log, manifest.digest()))
}

/// The holding governor of one stream after one Observe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HoldingRow {
    /// The receipt's index in the log.
    pub receipt: usize,
    pub seq: SeqId,
    pub key: ProposerKey,
    pub drafted: u8,
    pub accepted: u8,
    pub slow_loss: Q32_31,
    pub fast_loss: Q32_31,
    /// Null before the stream's first drafted step.
    pub share: Option<Q32_31>,
    pub acceptance: Option<Q32_31>,
}

/// Replays `log` and reads each stream's governor after every Observe. A
/// receipt that does not reproduce is a refusal naming its index.
pub fn holding_series(log: &RegulatorLog) -> Result<Vec<HoldingRow>, OmError> {
    let mut reg = Regulator::new(*log.policy());
    let mut rows = Vec::new();
    for (index, receipt) in log.receipts().iter().enumerate() {
        let event = &receipt.body().event;
        let again = reg.apply(event)?;
        if again.digest() != receipt.digest() {
            return Err(refuse(
                "drive.readout",
                "a receipt does not reproduce",
                format!(
                    "receipt={index}, logged={}, replayed={}",
                    receipt.digest(),
                    again.digest()
                ),
            ));
        }
        if let EventBody::Observe(b) = event {
            let g = reg.holding(b.seq, b.key).ok_or_else(|| {
                refuse(
                    "drive.readout",
                    "an observed stream has no governor",
                    format!("receipt={index}, seq={}", b.seq.0),
                )
            })?;
            let (drafted, accepted) = b.source.counts();
            rows.push(HoldingRow {
                receipt: index,
                seq: b.seq,
                key: b.key,
                drafted,
                accepted,
                slow_loss: g.slow().loss(),
                fast_loss: g.fast().loss(),
                share: g.share(),
                acceptance: g.acceptance(),
            });
        }
    }
    Ok(rows)
}
