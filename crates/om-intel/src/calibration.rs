//! Calibration store (ONE_MIND.md §3.4.4, §8.4.9 SV-8 (a), hole
//! `H-CALIB-01`): the measured costs of this device's kernel variants, kept
//! between runs. A kernel record is shaped to be a candidate's seed cost in
//! the in-motion controller (`om_regulator::selection`); no program calls
//! [`in_motion`] or files a kernel record yet. `om-server --width-costs` reads
//! and writes the width records.
//!
//! Provenance: written in this repository (2026-12-15), rewritten 2026-12-18
//! after `evidence/review/kernel-policy-R15.txt`, and keyed by the model and
//! joined to the controller in library code the same day after
//! `evidence/review/sv8-join-R15.txt`. No source file is carried.
//! Extended by packet INT-3, 2026-12-22: computed device and engine keys,
//! width records, store version 4.
//!
//! Vocabulary: a record is keyed by the kernel registry's own operation, band
//! and variant (`om_engine_ir::kernel`) and holds nanoseconds per row of the pass,
//! the unit of [`crate::kernels::Cost`]. Every record is a measurement: the
//! store holds no prior and no estimate, because a variant without a
//! measurement is measured by the controller before it is ranked. A width
//! record holds the same unit for one scheduler width ([`WidthRecord`]), the
//! cost the width controller ranks.
//!
//! A store is filed under the device it was measured on
//! ([`DeviceFingerprint::of`]), the engine build that measured it
//! ([`EngineDigest::of`]), the model whose shapes it was measured on (the
//! cost of a row of `Linear` or `Head` depends on the matrices) and the
//! registry it describes. A store read under another of the four is refused
//! by name. A registry entry changed in any field that decides what an entry
//! is voids the store through the registry's digest; a changed native source,
//! build switch or MLX file voids it through the engine digest. MLX's library,
//! its headers and the files installed beside it are in that digest by their
//! bytes, read at the build, and an engine refuses to start on an MLX library
//! other than the one it was built with.
//!
//! What the key does not tell apart: two devices the probe describes alike
//! (it reports no GPU core count), the operating system's version and its
//! Metal compiler, environment variables MLX reads at run time, a compiler
//! replaced at the same path, and the Rust code around the native engine. A
//! seed that such a change made wrong is the controller's to correct by
//! measurement.
//!
//! [`in_motion`] is the join: the registry's lossless alternatives for one
//! ask (`kernels::choices`) and this store's records become the candidates
//! and seed costs of one `om_regulator::selection::Controller`.
//!
//! The encoding is canonical: one set of records has one byte string, and
//! `decode_for` refuses any other byte string (unknown id, a record out of
//! order or filed twice, a trailing byte). The encoding holds no checksum.
//! `om-server` replaces the file whole (a synced temporary file renamed over
//! it, then the directory synced; no lock).

use crate::kernels::{bands_within, Choices, Entry, Registry};
use om_engine_ir::ids::{BandId, OperationId, VariantId};
use om_engine_ir::kernel::{Band, Family, KernelVariant, Operation};
use om_engine_ir::substrate::{AccelFeature, AcceleratorArch, GpuFamily, Substrate};
use om_ir::digest::hex;
use om_ir::digest::Digest32;
use om_ir::{HoleId, OmError};
use om_regulator::ir::regulator::Policy;
use om_regulator::selection::{Candidate, Controller, LosslessReceipt, Site, Tuning, MAX_COST};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;

/// First bytes of a calibration store file.
pub const STORE_MAGIC: &[u8] = b"om-intel-calibration";
/// The store file version this build reads and writes.
pub const STORE_VERSION: u16 = 4;

/// Refusal name a changed engine build answers with.
pub const ENGINE_DIGEST_MISMATCH: &str = "ENGINE_DIGEST_MISMATCH";
/// Refusal name a changed kernel registry answers with.
pub const REGISTRY_MISMATCH: &str = "REGISTRY_MISMATCH";
/// Refusal name another model answers with.
pub const MODEL_MISMATCH: &str = "MODEL_MISMATCH";

/// Appends `bytes` with their length, so that two different lists of fields
/// never hash as one byte string.
fn put(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// The machine the records were measured on: a digest of the probe's records
/// ([`DeviceFingerprint::of`]). Selection never matches on a model number
/// string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceFingerprint([u8; 32]);

impl DeviceFingerprint {
    /// Every field of the hardware record but the CPU's display name, and the
    /// accelerator's kind, architecture id and probe answers (not the probe's
    /// free text). `accelerator` is `None` when the engine runs on the CPU
    /// reference executor. A device with no architecture id is refused: its
    /// costs could be read back on another architecture.
    pub fn of(
        substrate: &Substrate,
        accelerator: Option<&AcceleratorArch>,
    ) -> Result<DeviceFingerprint, OmError> {
        // A new field of the record stops this compiling until it is placed.
        let Substrate {
            os,
            arch,
            logical_cores,
            perf_cores,
            memory_bytes,
            page_bytes,
            backends,
            cpu_name: _,
        } = substrate;
        let mut h = Sha256::new();
        h.update(b"om-intel-device-v1");
        put(&mut h, os.name().as_bytes());
        put(&mut h, arch.name().as_bytes());
        h.update(logical_cores.to_le_bytes());
        // No core count is zero, so zero stands for "not reported".
        h.update(perf_cores.unwrap_or(0).to_le_bytes());
        h.update(memory_bytes.to_le_bytes());
        h.update(page_bytes.to_le_bytes());
        h.update(backends.bits().to_le_bytes());
        if let Some(a) = accelerator {
            let Some(id) = &a.arch_id else {
                return Err(OmError::Refused(format!(
                    "calibration.fingerprint: the accelerator reports no architecture id \
                     (kind={}, hole={})",
                    a.kind.name(),
                    HoleId::Accel01
                )));
            };
            put(&mut h, a.kind.name().as_bytes());
            put(&mut h, id.as_str().as_bytes());
            for f in GpuFamily::ALL {
                put(&mut h, a.family(*f).name().as_bytes());
            }
            for f in AccelFeature::ALL {
                put(&mut h, a.feature(*f).name().as_bytes());
            }
        }
        Ok(DeviceFingerprint(h.finalize().into()))
    }
}

/// The engine build that measured: a digest of what the native engine was
/// compiled from ([`EngineDigest::of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EngineDigest([u8; 32]);

impl EngineDigest {
    /// SHA-256 over named byte strings, in name order: the digests of the
    /// native sources and of MLX's files, and the build switches, as
    /// `om-engine-sys` states them (`ENGINE_BUILD`). Refused: an empty list,
    /// and a name listed twice.
    pub fn of(parts: &[(&str, &[u8])]) -> Result<EngineDigest, OmError> {
        let refuse = |what: String| {
            Err(OmError::Refused(format!(
                "calibration.engine_digest: {what}"
            )))
        };
        if parts.is_empty() {
            return refuse("nothing was compiled (parts=0)".into());
        }
        let mut sorted = parts.to_vec();
        sorted.sort_unstable_by_key(|(name, _)| *name);
        if let Some(twice) = sorted.windows(2).find(|w| w[0].0 == w[1].0) {
            return refuse(format!("a name is listed twice (name={})", twice[0].0));
        }
        let mut h = Sha256::new();
        h.update(b"om-intel-engine-build-v1");
        for (name, bytes) in sorted {
            put(&mut h, name.as_bytes());
            put(&mut h, bytes);
        }
        Ok(EngineDigest(h.finalize().into()))
    }

    /// A digest a test pins, from its text.
    #[cfg(test)]
    pub(crate) fn from_hex(text: &str) -> Option<EngineDigest> {
        om_ir::digest::unhex(text).map(EngineDigest)
    }
}

impl fmt::Display for EngineDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&hex(&self.0))
    }
}

/// The model the records were measured on: the digest of its weight files
/// (`om-weights-digest-v1`, `om_discover::Checkpoint::weights_digest`), which
/// fixes every shape and the quantization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WeightsDigest(pub [u8; 32]);

/// What one store is filed under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StoreKey {
    pub fingerprint: DeviceFingerprint,
    pub engine: EngineDigest,
    pub model: WeightsDigest,
    /// [`Registry::digest`] of the registry the records describe.
    pub registry: [u8; 32],
}

impl StoreKey {
    pub fn of(
        fingerprint: DeviceFingerprint,
        engine: EngineDigest,
        model: WeightsDigest,
        registry: &Registry<'_>,
    ) -> StoreKey {
        StoreKey {
            fingerprint,
            engine,
            model,
            registry: registry.digest(),
        }
    }

    /// SHA-256 over the key's four parts. A selection ledger's header names
    /// the store its seed costs came from by this digest.
    pub fn digest(&self) -> Digest32 {
        let mut h = Sha256::new();
        h.update(b"om-intel-calibration-key-v2");
        h.update(self.fingerprint.0);
        h.update(self.engine.0);
        h.update(self.model.0);
        h.update(self.registry);
        Digest32(h.finalize().into())
    }
}

/// One measured cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalibrationRecord {
    pub operation: Operation,
    pub band: Band,
    pub variant: KernelVariant,
    /// Nanoseconds per row of the pass. Never zero.
    pub ns_per_row: u64,
    /// Passes the cost is the mean of. Never zero.
    pub samples: u32,
    /// The run step of the last of them.
    pub at_step: u64,
}

/// One measured cost of a scheduler width (`om_regulator::selection`'s width
/// vocabulary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WidthRecord {
    /// The most sequences a step may hold, 1 to 65,535.
    pub width: u32,
    /// Nanoseconds per row of the steps planned under the width. Never zero.
    pub ns_per_row: u64,
    /// Steps the cost is the mean of. Never zero.
    pub samples: u32,
}

type Key = (OperationId, BandId, VariantId);

impl CalibrationRecord {
    fn key(&self) -> Key {
        (self.operation.id(), self.band.id(), self.variant.id())
    }
}

impl fmt::Display for CalibrationRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "operation={}, band={}, variant={}",
            self.operation, self.band, self.variant
        )
    }
}

/// The calibration store of one device, engine build, model and registry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalibrationStore {
    key: StoreKey,
    records: BTreeMap<Key, CalibrationRecord>,
    widths: BTreeMap<u32, WidthRecord>,
}

fn refuse(what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("calibration.store: {what} ({detail})"))
}

const HEADER: usize = STORE_MAGIC.len() + 2 + 32 + 32 + 32 + 32 + 4;
/// Three ids of two bytes, the cost, the sample count and the step.
const RECORD: usize = 3 * 2 + 8 + 4 + 8;
const WIDTH: usize = 4 + 8 + 4;
/// The bytes of the width count, which follows the kernel records.
const WIDTH_COUNT: usize = 4;

/// The largest scheduler width a record can be filed under.
pub const MAX_WIDTH: u32 = u16::MAX as u32;

/// Whether `entry` serves `operation` in all of `band`.
fn serves(entry: &Entry, operation: Operation, band: Band) -> bool {
    entry.operations.contains(&operation)
        && entry.phases.contains(&band.phase())
        && entry.rows.holds(band.rows())
        && entry.context.holds(band.context())
}

/// A cost a selection ledger can hold, over at least one measurement.
fn measured(what: impl fmt::Display, ns_per_row: u64, samples: u32) -> Result<(), OmError> {
    if ns_per_row > MAX_COST {
        return Err(refuse(
            "a cost above the largest cost a selection ledger holds",
            format!("{what}, ns_per_row={ns_per_row}, max={MAX_COST}"),
        ));
    }
    if ns_per_row == 0 || samples == 0 {
        return Err(refuse(
            "a cost of zero, or of no pass, is not a measurement",
            format!("{what}, ns_per_row={ns_per_row}, samples={samples}"),
        ));
    }
    Ok(())
}

impl CalibrationStore {
    /// An empty store for `registry` and this model on this device and
    /// engine build.
    pub fn new(
        fingerprint: DeviceFingerprint,
        engine: EngineDigest,
        model: WeightsDigest,
        registry: &Registry<'_>,
    ) -> CalibrationStore {
        CalibrationStore {
            key: StoreKey::of(fingerprint, engine, model, registry),
            records: BTreeMap::new(),
            widths: BTreeMap::new(),
        }
    }

    pub fn key(&self) -> &StoreKey {
        &self.key
    }

    /// Every operation, band and variant a kernel record can be filed under,
    /// each once, in canonical order: those an entry of `registry` serves.
    pub fn sites(registry: &Registry<'_>) -> Vec<(Operation, Band, KernelVariant)> {
        let mut sites = BTreeMap::new();
        for e in registry.entries() {
            for phase in e.phases {
                for band in bands_within(*phase, e.rows, e.context) {
                    for o in e.operations.iter().filter(|o| serves(e, **o, band)) {
                        sites.insert((o.id(), band.id(), e.variant.id()), (*o, band, e.variant));
                    }
                }
            }
        }
        sites.into_values().collect()
    }

    /// The bytes of the largest store `decode_for` accepts for `registry`: the
    /// header, one record for every site and one for every width. A reader need
    /// not take more.
    pub fn max_len(registry: &Registry<'_>) -> usize {
        HEADER + Self::sites(registry).len() * RECORD + WIDTH_COUNT + MAX_WIDTH as usize * WIDTH
    }

    /// What `insert` and `decode_for` hold of every record. `registry` is the
    /// store's: each of the two checks its digest once.
    fn admit(registry: &Registry<'_>, record: &CalibrationRecord) -> Result<(), OmError> {
        measured(record, record.ns_per_row, record.samples)?;
        let band = record.band;
        let registered = registry
            .entries()
            .iter()
            .any(|e| e.variant == record.variant && serves(e, record.operation, band));
        if !registered {
            return Err(refuse(
                "no registry entry of the variant serves the operation in the band",
                record,
            ));
        }
        Ok(())
    }

    /// File a measurement, replacing the one filed for the same operation,
    /// band and variant. Refused by name: a registry that is not the store's
    /// (`REGISTRY_MISMATCH`), a cost or sample count of zero, a cost above
    /// `om_regulator::selection::MAX_COST`, a variant the registry does not
    /// hold for the operation in the band.
    pub fn insert(
        &mut self,
        registry: &Registry<'_>,
        record: CalibrationRecord,
    ) -> Result<(), OmError> {
        let digest = registry.digest();
        if digest != self.key.registry {
            return Err(refuse(
                REGISTRY_MISMATCH,
                format!(
                    "store={}, registry={}",
                    hex(&self.key.registry),
                    hex(&digest)
                ),
            ));
        }
        Self::admit(registry, &record)?;
        self.records.insert(record.key(), record);
        Ok(())
    }

    pub fn get(
        &self,
        operation: Operation,
        band: Band,
        variant: KernelVariant,
    ) -> Option<&CalibrationRecord> {
        self.records.get(&(operation.id(), band.id(), variant.id()))
    }

    /// The measured cost of a variant at a site, in nanoseconds per row: the
    /// controller's seed cost. `None` when none is filed.
    pub fn seed(&self, operation: Operation, band: Band, variant: KernelVariant) -> Option<u64> {
        self.get(operation, band, variant).map(|r| r.ns_per_row)
    }

    /// In canonical order: by operation id, band id, variant id.
    pub fn records(&self) -> impl Iterator<Item = &CalibrationRecord> {
        self.records.values()
    }

    /// File a width's cost, replacing the one filed for the width. Refused by
    /// name: a width outside 1 to 65,535, a cost or sample count of zero, a
    /// cost above `om_regulator::selection::MAX_COST`.
    pub fn insert_width(&mut self, record: WidthRecord) -> Result<(), OmError> {
        let what = format!("width={}", record.width);
        if !(1..=MAX_WIDTH).contains(&record.width) {
            return Err(refuse("a width outside 1..=65535 is no candidate", what));
        }
        measured(what, record.ns_per_row, record.samples)?;
        self.widths.insert(record.width, record);
        Ok(())
    }

    /// The width records, by ascending width.
    pub fn widths(&self) -> impl Iterator<Item = &WidthRecord> {
        self.widths.values()
    }

    /// The number of kernel records.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// The canonical bytes, little-endian.
    ///
    /// ```text
    /// store   = "om-intel-calibration" (20 bytes)  version:u16 (=4)
    ///           fingerprint:32  engine:32  model:32  registry:32
    ///           record_count:u32  record*  width_count:u32  width*
    /// record  = operation:u16  band:u16  variant:u16
    ///           ns_per_row:u64  samples:u32  at_step:u64
    /// width   = width:u32  ns_per_row:u64  samples:u32
    /// ```
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(STORE_MAGIC);
        out.extend_from_slice(&STORE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.key.fingerprint.0);
        out.extend_from_slice(&self.key.engine.0);
        out.extend_from_slice(&self.key.model.0);
        out.extend_from_slice(&self.key.registry);
        out.extend_from_slice(&(self.records.len() as u32).to_le_bytes());
        for r in self.records.values() {
            out.extend_from_slice(&r.operation.id().0.to_le_bytes());
            out.extend_from_slice(&r.band.id().0.to_le_bytes());
            out.extend_from_slice(&r.variant.id().0.to_le_bytes());
            out.extend_from_slice(&r.ns_per_row.to_le_bytes());
            out.extend_from_slice(&r.samples.to_le_bytes());
            out.extend_from_slice(&r.at_step.to_le_bytes());
        }
        out.extend_from_slice(&(self.widths.len() as u32).to_le_bytes());
        for w in self.widths.values() {
            out.extend_from_slice(&w.width.to_le_bytes());
            out.extend_from_slice(&w.ns_per_row.to_le_bytes());
            out.extend_from_slice(&w.samples.to_le_bytes());
        }
        out
    }

    /// Read a store for this device, engine build, model and registry.
    /// Refused by name: bytes that are not a store of this version; another
    /// device; another engine build (`ENGINE_DIGEST_MISMATCH`); another
    /// model (`MODEL_MISMATCH`); another registry (`REGISTRY_MISMATCH`); a
    /// length that is not the header and the stated
    /// records exactly; an unknown id; records of either kind not in strictly
    /// ascending order; a record `insert` or `insert_width` would refuse.
    pub fn decode_for(
        bytes: &[u8],
        fingerprint: DeviceFingerprint,
        engine: EngineDigest,
        model: WeightsDigest,
        registry: &Registry<'_>,
    ) -> Result<CalibrationStore, OmError> {
        let short = || {
            refuse(
                "input ends inside the header",
                format!("len={}, header={HEADER}", bytes.len()),
            )
        };
        let (magic, rest) = bytes
            .split_at_checked(STORE_MAGIC.len())
            .ok_or_else(short)?;
        if magic != STORE_MAGIC {
            return Err(refuse(
                "not a calibration store",
                format!("first bytes={}, magic={}", hex(magic), hex(STORE_MAGIC)),
            ));
        }
        let u16_at = |b: &[u8], at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
        let u32_at = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let u64_at = |b: &[u8], at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        // Before the header's length: an earlier version has a shorter header.
        let version = u16_at(rest.get(..2).ok_or_else(short)?, 0);
        if version != STORE_VERSION {
            return Err(refuse(
                "store version is not the one this build reads",
                format!("file={version}, build={STORE_VERSION}"),
            ));
        }
        if bytes.len() < HEADER {
            return Err(short());
        }
        if rest[2..34] != fingerprint.0 {
            return Err(refuse(
                "the store was measured on another device",
                format!("file={}, device={}", hex(&rest[2..34]), hex(&fingerprint.0)),
            ));
        }
        if rest[34..66] != engine.0 {
            return Err(refuse(
                ENGINE_DIGEST_MISMATCH,
                format!("file={}, engine={engine}", hex(&rest[34..66])),
            ));
        }
        if rest[66..98] != model.0 {
            return Err(refuse(
                MODEL_MISMATCH,
                format!("file={}, model={}", hex(&rest[66..98]), hex(&model.0)),
            ));
        }
        let digest = registry.digest();
        if rest[98..130] != digest {
            return Err(refuse(
                REGISTRY_MISMATCH,
                format!("file={}, registry={}", hex(&rest[98..130]), hex(&digest)),
            ));
        }
        let count = u32_at(rest, 130) as usize;
        let body = &bytes[HEADER..];
        let length = || {
            refuse(
                "the length is not the header and the stated records",
                format!("records={count}, body_len={}", body.len()),
            )
        };
        let (records, tail) = count
            .checked_mul(RECORD)
            .and_then(|n| body.split_at_checked(n))
            .ok_or_else(length)?;
        let (width_count, widths) = tail.split_first_chunk::<4>().ok_or_else(length)?;
        if (u32::from_le_bytes(*width_count) as usize).checked_mul(WIDTH) != Some(widths.len()) {
            return Err(length());
        }
        let mut store = CalibrationStore::new(fingerprint, engine, model, registry);
        let mut last: Option<Key> = None;
        for (i, r) in records.as_chunks::<RECORD>().0.iter().enumerate() {
            let ids = (u16_at(r, 0), u16_at(r, 2), u16_at(r, 4));
            let unknown = |what: &str, id: u16| refuse(what, format!("record={i}, id={id}"));
            let operation = Operation::from_id(OperationId(ids.0))
                .ok_or_else(|| unknown("unknown operation id", ids.0))?;
            let band = Band::from_id(BandId(ids.1))
                .map_err(|e| refuse("unknown band id", format!("record={i}, id={}: {e}", ids.1)))?;
            let variant = KernelVariant::from_id(VariantId(ids.2))
                .ok_or_else(|| unknown("unknown variant id", ids.2))?;
            let record = CalibrationRecord {
                operation,
                band,
                variant,
                ns_per_row: u64_at(r, 6),
                samples: u32_at(r, 14),
                at_step: u64_at(r, 18),
            };
            if last.is_some_and(|l| l >= record.key()) {
                return Err(refuse(
                    "records are not in ascending order, or one is filed twice",
                    format!("record={i}"),
                ));
            }
            last = Some(record.key());
            Self::admit(registry, &record)?;
            store.records.insert(record.key(), record);
        }
        for (i, w) in widths.as_chunks::<WIDTH>().0.iter().enumerate() {
            let record = WidthRecord {
                width: u32_at(w, 0),
                ns_per_row: u64_at(w, 4),
                samples: u32_at(w, 12),
            };
            if store
                .widths
                .last_key_value()
                .is_some_and(|(&l, _)| l >= record.width)
            {
                return Err(refuse(
                    "width records are not in ascending order, or one is filed twice",
                    format!("record={i}"),
                ));
            }
            store.insert_width(record)?;
        }
        Ok(store)
    }
}

/// What one site's controller is built from: the join of the registry's
/// alternatives and the store's records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InMotion {
    pub site: Site,
    /// By variant id, one per alternative.
    pub candidates: Vec<Candidate>,
    /// The digest of the store's key ([`StoreKey::digest`]) when a candidate
    /// has a seed cost from it; `None` when none has.
    pub seeds_from: Option<Digest32>,
}

impl InMotion {
    /// The site's controller.
    pub fn controller(
        &self,
        policy: &Policy,
        tuning: Tuning,
        rng_seed: u64,
    ) -> Result<Controller, OmError> {
        Controller::new(
            policy,
            self.site,
            self.candidates.clone(),
            tuning,
            rng_seed,
            self.seeds_from,
        )
    }
}

/// How an entry's rows relate to its family's (K-R2), read from the entry.
pub fn lossless_receipt(family: Family) -> LosslessReceipt {
    match family {
        Family::Own => LosslessReceipt::FamilyDefinition,
        Family::EqualTo { .. } => LosslessReceipt::FamilyEqualRows,
    }
}

/// The candidates of one site's controller: every alternative `choices`
/// answered, with the marker its registry entry gives it
/// ([`lossless_receipt`]) and the seed cost `store` holds for it at the
/// site, if any.
///
/// Refused by name: alternatives of more than one family, or none; an
/// alternative that is not shown row invariant in a band that needs it; a
/// store filed under another registry than the one `choices` read
/// (`REGISTRY_MISMATCH`).
pub fn in_motion(
    choices: &Choices<'_>,
    store: Option<&CalibrationStore>,
) -> Result<InMotion, OmError> {
    let refuse = |what: &str, detail: String| {
        OmError::Refused(format!(
            "calibration.in_motion: {what} (operation={}, band={}{detail})",
            choices.operation, choices.band
        ))
    };
    if choices.entries.is_empty() {
        return Err(refuse("no alternative", String::new()));
    }
    for e in &choices.entries {
        if e.family_name() != choices.family {
            return Err(refuse(
                "an alternative of another family",
                format!(
                    ", variant={}, family={}, stated={}",
                    e.variant,
                    e.family_name(),
                    choices.family
                ),
            ));
        }
        if choices.band.needs_row_invariance() && !e.row_invariance.is_proven() {
            return Err(refuse(
                "an alternative not shown row invariant in a band that needs it",
                format!(", variant={}", e.variant),
            ));
        }
    }
    if let Some(store) = store {
        if store.key.registry != choices.registry {
            return Err(refuse(
                REGISTRY_MISMATCH,
                format!(
                    ", store={}, registry={}",
                    hex(&store.key.registry),
                    hex(&choices.registry)
                ),
            ));
        }
    }
    let mut candidates: Vec<Candidate> = choices
        .entries
        .iter()
        .map(|e| Candidate {
            variant: e.variant.id(),
            receipt: lossless_receipt(e.family),
            seed_cost: store.and_then(|s| s.seed(choices.operation, choices.band, e.variant)),
        })
        .collect();
    candidates.sort_by_key(|c| c.variant);
    let seeded = candidates.iter().any(|c| c.seed_cost.is_some());
    Ok(InMotion {
        site: Site {
            operation: choices.operation.id(),
            band: choices.band.id(),
        },
        candidates,
        seeds_from: store.filter(|_| seeded).map(|s| s.key.digest()),
    })
}
