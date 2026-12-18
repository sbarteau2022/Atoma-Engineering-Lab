//! Calibration store (ONE_MIND.md §3.4.4, §8.4.9 SV-8 (a), hole
//! `H-CALIB-01`): the measured costs of this device's kernel variants, kept
//! between runs. The in-motion controller (`om_regulator::selection`) reads a
//! record as a candidate's seed cost.
//!
//! Provenance: written in this repository (2026-12-15), rewritten 2026-12-18
//! after `evidence/review/kernel-policy-R15.txt`. No source file is carried.
//!
//! Vocabulary: a record is keyed by the kernel registry's own operation, band
//! and variant (`om_ir::kernel`) and holds nanoseconds per row of the pass,
//! the unit of [`crate::kernels::Cost`]. Every record is a measurement: the
//! store holds no prior and no estimate, because a variant without a
//! measurement is measured by the controller before it is ranked.
//!
//! A store is filed under the device it was measured on, the engine version
//! that measured it and the registry it describes. A store read under another
//! device, engine version or registry is refused by name, so a changed engine
//! or a changed kernel never serves a stale number.
//!
//! The encoding is canonical: one set of records has one byte string, and
//! `decode_for` refuses any other byte string (unknown id, a record out of
//! order or filed twice, a trailing byte). Durable replacement of the file
//! (checksum, atomic swap) is packet SV-9's.

use crate::kernels::Registry;
use om_ir::core::{BandId, OperationId, VariantId};
use om_ir::kernel::{Band, KernelVariant, Operation};
use om_ir::OmError;
use std::collections::BTreeMap;
use std::fmt;

/// First bytes of a calibration store file.
pub const STORE_MAGIC: &[u8] = b"om-intel-calibration";
/// The store file version this build reads and writes.
pub const STORE_VERSION: u16 = 2;

/// Refusal name a changed engine version answers with.
pub const ENGINE_VERSION_MISMATCH: &str = "ENGINE_VERSION_MISMATCH";
/// Refusal name a changed kernel registry answers with.
pub const REGISTRY_MISMATCH: &str = "REGISTRY_MISMATCH";

/// The machine the records were measured on: a digest of the probe's hardware
/// record. Selection never matches on a model number string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceFingerprint(pub [u8; 32]);

/// The engine version stamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EngineVersion(pub u32);

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// What one store is filed under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StoreKey {
    pub fingerprint: DeviceFingerprint,
    pub engine_version: EngineVersion,
    /// [`Registry::digest`] of the registry the records describe.
    pub registry: [u8; 32],
}

impl StoreKey {
    pub fn of(
        fingerprint: DeviceFingerprint,
        engine_version: EngineVersion,
        registry: &Registry<'_>,
    ) -> StoreKey {
        StoreKey {
            fingerprint,
            engine_version,
            registry: registry.digest(),
        }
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

/// The calibration store of one device, engine version and registry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalibrationStore {
    key: StoreKey,
    records: BTreeMap<Key, CalibrationRecord>,
}

fn refuse(what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("calibration.store: {what} ({detail})"))
}

const HEADER: usize = STORE_MAGIC.len() + 2 + 32 + 4 + 32 + 4;
const RECORD: usize = 2 + 2 + 2 + 8 + 4 + 8;

impl CalibrationStore {
    /// An empty store for `registry` on this device and engine version.
    pub fn new(
        fingerprint: DeviceFingerprint,
        engine_version: EngineVersion,
        registry: &Registry<'_>,
    ) -> CalibrationStore {
        CalibrationStore {
            key: StoreKey::of(fingerprint, engine_version, registry),
            records: BTreeMap::new(),
        }
    }

    pub fn key(&self) -> &StoreKey {
        &self.key
    }

    /// What `insert` and `decode_for` hold of every record.
    fn admit(&self, registry: &Registry<'_>, record: &CalibrationRecord) -> Result<(), OmError> {
        if registry.digest() != self.key.registry {
            return Err(refuse(
                "the registry is not the one the store is filed under",
                REGISTRY_MISMATCH,
            ));
        }
        if record.ns_per_row == 0 || record.samples == 0 {
            return Err(refuse(
                "a cost of zero, or of no pass, is not a measurement",
                format!(
                    "{record}, ns_per_row={}, samples={}",
                    record.ns_per_row, record.samples
                ),
            ));
        }
        let band = record.band;
        let registered = registry.entries().iter().any(|e| {
            e.variant == record.variant
                && e.operations.contains(&record.operation)
                && e.phases.contains(&band.phase())
                && e.rows.holds(band.rows())
                && e.context.holds(band.context())
        });
        if !registered {
            return Err(refuse(
                "no registry entry of the variant serves the operation in the band",
                record,
            ));
        }
        Ok(())
    }

    /// File a measurement, replacing the one filed for the same operation,
    /// band and variant. Refused by name: a registry that is not the store's,
    /// a cost or sample count of zero, a variant the registry does not hold
    /// for the operation in the band.
    pub fn insert(
        &mut self,
        registry: &Registry<'_>,
        record: CalibrationRecord,
    ) -> Result<(), OmError> {
        self.admit(registry, &record)?;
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

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// The canonical bytes, little-endian.
    ///
    /// ```text
    /// store   = "om-intel-calibration" (20 bytes)  version:u16 (=2)
    ///           fingerprint:32  engine_version:u32  registry:32
    ///           record_count:u32  record*
    /// record  = operation:u16  band:u16  variant:u16
    ///           ns_per_row:u64  samples:u32  at_step:u64
    /// ```
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER + RECORD * self.records.len());
        out.extend_from_slice(STORE_MAGIC);
        out.extend_from_slice(&STORE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.key.fingerprint.0);
        out.extend_from_slice(&self.key.engine_version.0.to_le_bytes());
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
        out
    }

    /// Read a store for this device, engine version and registry. Refused by
    /// name: bytes that are not a store of this version; another device;
    /// another engine version (`ENGINE_VERSION_MISMATCH`); another registry
    /// (`REGISTRY_MISMATCH`); a length that is not the header and the stated
    /// records exactly; an unknown id; records not in strictly ascending
    /// order; a record `insert` would refuse.
    pub fn decode_for(
        bytes: &[u8],
        fingerprint: DeviceFingerprint,
        engine_version: EngineVersion,
        registry: &Registry<'_>,
    ) -> Result<CalibrationStore, OmError> {
        if bytes.len() < HEADER {
            return Err(refuse(
                "input ends inside the header",
                format!("len={}, header={HEADER}", bytes.len()),
            ));
        }
        let (magic, rest) = bytes.split_at(STORE_MAGIC.len());
        if magic != STORE_MAGIC {
            return Err(refuse("not a calibration store", "magic"));
        }
        let u16_at = |b: &[u8], at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
        let u32_at = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let u64_at = |b: &[u8], at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        let version = u16_at(rest, 0);
        if version != STORE_VERSION {
            return Err(refuse(
                "store version is not the one this build reads",
                format!("file={version}, build={STORE_VERSION}"),
            ));
        }
        if rest[2..34] != fingerprint.0 {
            return Err(refuse(
                "the store was measured on another device",
                format!("file={}, device={}", hex(&rest[2..34]), hex(&fingerprint.0)),
            ));
        }
        let file_engine = u32_at(rest, 34);
        if file_engine != engine_version.0 {
            return Err(refuse(
                ENGINE_VERSION_MISMATCH,
                format!("file={file_engine}, engine={}", engine_version.0),
            ));
        }
        let digest = registry.digest();
        if rest[38..70] != digest {
            return Err(refuse(
                REGISTRY_MISMATCH,
                format!("file={}, registry={}", hex(&rest[38..70]), hex(&digest)),
            ));
        }
        let count = u32_at(rest, 70) as usize;
        let body = &rest[74..];
        if count.checked_mul(RECORD) != Some(body.len()) {
            return Err(refuse(
                "the length is not the header and the stated records",
                format!("records={count}, body_len={}", body.len()),
            ));
        }
        let mut store = CalibrationStore::new(fingerprint, engine_version, registry);
        let mut last: Option<Key> = None;
        for (i, r) in body.as_chunks::<RECORD>().0.iter().enumerate() {
            let ids = (u16_at(r, 0), u16_at(r, 2), u16_at(r, 4));
            let unknown = |what: &str, id: u16| refuse(what, format!("record={i}, id={id}"));
            let operation = Operation::from_id(OperationId(ids.0))
                .ok_or_else(|| unknown("unknown operation id", ids.0))?;
            let band =
                Band::from_id(BandId(ids.1)).map_err(|_| unknown("unknown band id", ids.1))?;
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
            store.admit(registry, &record)?;
            store.records.insert(record.key(), record);
        }
        Ok(store)
    }
}
