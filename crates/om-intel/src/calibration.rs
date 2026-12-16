//! Calibration store (ONE_MIND.md §3.4.4, §8.4.9 SV-8 (a), hole
//! `H-CALIB-01` first slice). The cost table SV-8's in-motion controller
//! reads.
//!
//! Provenance: written in this repository (AtomaIntelligence, 2026-12-15,
//! ONE_MIND.md §8.4.9 SV-8 and §3.4.4). No source file is carried.
//!
//! One record is identified by the tuple
//! `(DeviceFingerprint, EngineVersion, KernelSet)`: the machine the record was
//! made on, the engine version that made it, and the kernel set whose variants
//! it describes. A `RooflinePrior` cost is seeded from the device record and
//! model bytes; a `Measured` cost replaces it after timing a certified variant
//! on the real shapes at attach. A store whose engine version does not equal
//! the live one is refused by name (`ENGINE_VERSION_MISMATCH`), so a changed
//! engine version never serves a stale number.
//!
//! The on-disk format is a hand-rolled, versioned byte encoding. It stays
//! small and typed; the full persistence shape (CRC, atomic swap) is SV-9's
//! packet. The encoding is canonical: the same records in the same order
//! round-trip to the same bytes.

use crate::registry::KernelSetId;
use om_ir::substrate::{Arch, ArchId, Backend, CertKey, Os};
use om_ir::OmError;
use std::collections::BTreeMap;
use std::fmt;

/// First bytes of a calibration store file.
pub const STORE_MAGIC: &[u8] = b"om-intel-calibration";
/// The store file version this build reads and writes.
pub const STORE_VERSION: u16 = 1;

/// Refusal name a changed engine version answers with. Quoted in the packet
/// and in tests.
pub const ENGINE_VERSION_MISMATCH: &str = "ENGINE_VERSION_MISMATCH";

/// The machine the record was made on. The probe hashes its hardware record
/// into these bytes; selection never matches on a model number string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceFingerprint(pub [u8; 32]);

impl DeviceFingerprint {
    pub const ZERO: DeviceFingerprint = DeviceFingerprint([0; 32]);
}

impl fmt::Display for DeviceFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

/// The engine version stamp. A changed stamp refuses the old record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EngineVersion(pub u32);

impl fmt::Display for EngineVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

/// Which operation of the forward pass the record is about, named from the
/// kernel network (§3.4.5). A record may only name an operation the registered
/// kernel set actually implements; the controller never selects for one that
/// is unlisted here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Operation {
    /// The attention projection of one layer.
    Attention,
    /// The feed-forward of one layer (dense or MoE).
    FeedForward,
    /// A full forward of one decode step.
    DecodeStep,
}

impl Operation {
    pub const ALL: &'static [Operation] = &[
        Operation::Attention,
        Operation::FeedForward,
        Operation::DecodeStep,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Operation::Attention => "attention",
            Operation::FeedForward => "feed_forward",
            Operation::DecodeStep => "decode_step",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Operation::Attention => 0x01,
            Operation::FeedForward => 0x02,
            Operation::DecodeStep => 0x03,
        }
    }

    const fn from_tag(tag: u8) -> Option<Operation> {
        match tag {
            0x01 => Some(Operation::Attention),
            0x02 => Some(Operation::FeedForward),
            0x03 => Some(Operation::DecodeStep),
            _ => None,
        }
    }
}

/// Which band of a step: prefill or decode. The kernel network (§3.4.5)
/// registers one variant per `(operation, band)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Band {
    Prefill,
    Decode,
}

impl Band {
    pub const ALL: &'static [Band] = &[Band::Prefill, Band::Decode];

    pub const fn name(self) -> &'static str {
        match self {
            Band::Prefill => "prefill",
            Band::Decode => "decode",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Band::Prefill => 0x01,
            Band::Decode => 0x02,
        }
    }

    const fn from_tag(tag: u8) -> Option<Band> {
        match tag {
            0x01 => Some(Band::Prefill),
            0x02 => Some(Band::Decode),
            _ => None,
        }
    }
}

/// A named variant of a certified kernel. In the cloud half the oracle has one
/// entry per operation; the string lives so a later device-side packet can add
/// `metal-tile-128-tg-64` and friends without touching this type.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VariantId(String);

impl VariantId {
    /// The oracle has one entry per operation (SV-8 cloud half).
    pub const ORACLE: &'static str = "oracle";

    /// A variant name is a short printable ASCII identifier. It is refused if
    /// it is empty, if it is longer than 48 bytes, or if it contains a byte
    /// outside `[A-Za-z0-9_\-:.]`.
    pub fn new(text: &str) -> Result<VariantId, OmError> {
        if text.is_empty() || text.len() > 48 {
            return Err(OmError::Refused(format!(
                "calibration.variant: not a variant id (text=\"{text}\", len={})",
                text.len()
            )));
        }
        let ok = text.bytes().all(
            |b| matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-' | b':' | b'.'),
        );
        if !ok {
            return Err(OmError::Refused(format!(
                "calibration.variant: not a variant id (text=\"{text}\")"
            )));
        }
        Ok(VariantId(text.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The oracle entry a cloud record carries.
    pub fn oracle() -> VariantId {
        VariantId(VariantId::ORACLE.to_owned())
    }
}

impl fmt::Display for VariantId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The step count the record was written at. SV-8's controller counts steps
/// inside itself; the store carries the count so a read can tell a seed
/// record from one that has been through a decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct StepCount(pub u64);

/// Fixed-point cost in integer microseconds (Q0): no float, no clock type.
/// Cost is per one invocation of the operation at the record's band and
/// variant. The controller only compares costs of records carrying the same
/// `(operation, band)`, so the unit is stable across comparisons.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct FixedCost(pub u64);

impl FixedCost {
    pub const ZERO: FixedCost = FixedCost(0);
}

impl fmt::Display for FixedCost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}us", self.0)
    }
}

/// How the cost got into the record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RecordLabel {
    /// Seeded from the device record and model bytes; no kernel ran.
    RooflinePrior,
    /// Timed on the model's real shapes at attach.
    Measured,
}

impl RecordLabel {
    pub const fn name(self) -> &'static str {
        match self {
            RecordLabel::RooflinePrior => "roofline-prior",
            RecordLabel::Measured => "measured",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            RecordLabel::RooflinePrior => 0x01,
            RecordLabel::Measured => 0x02,
        }
    }

    const fn from_tag(tag: u8) -> Option<RecordLabel> {
        match tag {
            0x01 => Some(RecordLabel::RooflinePrior),
            0x02 => Some(RecordLabel::Measured),
            _ => None,
        }
    }
}

impl fmt::Display for RecordLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The key one record is filed under inside the slot picked by the store key.
/// Two records with the same slot key overwrite one another on `insert`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecordKey {
    pub cert_key: CertKey,
    pub operation: Operation,
    pub band: Band,
    pub variant: VariantId,
}

/// One stored calibration row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalibrationRecord {
    pub cert_key: CertKey,
    pub operation: Operation,
    pub band: Band,
    pub variant: VariantId,
    pub label: RecordLabel,
    pub cost: FixedCost,
    pub timestamp: StepCount,
}

impl CalibrationRecord {
    pub fn key(&self) -> RecordKey {
        RecordKey {
            cert_key: self.cert_key.clone(),
            operation: self.operation,
            band: self.band,
            variant: self.variant.clone(),
        }
    }
}

/// The key one store (file) is filed under.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StoreKey {
    pub fingerprint: DeviceFingerprint,
    pub engine_version: EngineVersion,
    pub kernel_set: KernelSetId,
}

impl fmt::Display for StoreKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}@{}@{}",
            self.fingerprint,
            self.engine_version,
            self.kernel_set.name(),
        )
    }
}

/// The calibration store. Records are kept in a `BTreeMap` so the serialised
/// order is canonical.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalibrationStore {
    key: StoreKey,
    records: BTreeMap<RecordKey, CalibrationRecord>,
}

fn refuse(what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("calibration.store: {what} ({detail})"))
}

impl CalibrationStore {
    /// A fresh, empty store under `key`.
    pub fn new(key: StoreKey) -> CalibrationStore {
        CalibrationStore {
            key,
            records: BTreeMap::new(),
        }
    }

    pub fn key(&self) -> &StoreKey {
        &self.key
    }

    /// Insert a record. A record whose `cert_key.backend` does not match a
    /// `Backend::Reference` build of this cloud half is refused: SV-8 (a) names
    /// the CPU oracle as the only variant of this packet.
    pub fn insert(&mut self, record: CalibrationRecord) -> Result<(), OmError> {
        // Cloud half: records are oracle (CPU) records. A device entry is
        // refused by name until the device packet is merged.
        if record.cert_key.backend != Backend::Reference {
            return Err(refuse(
                "the cloud half only files oracle (reference) records",
                format!(
                    "backend={}, operation={}, band={}, variant={}",
                    record.cert_key.backend.name(),
                    record.operation.name(),
                    record.band.name(),
                    record.variant,
                ),
            ));
        }
        self.records.insert(record.key(), record);
        Ok(())
    }

    /// Fetch a record under `key`.
    pub fn get(&self, key: &RecordKey) -> Option<&CalibrationRecord> {
        self.records.get(key)
    }

    /// Every record filed, in canonical order.
    pub fn records(&self) -> impl Iterator<Item = &CalibrationRecord> {
        self.records.values()
    }

    /// The number of filed records.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Canonical byte encoding. The same records in the same order round-trip
    /// to the same bytes (tested).
    ///
    /// ```text
    /// store   = "om-intel-calibration" (20 bytes)  version:u16 (=1)
    ///           fingerprint:32  engine_version:u32  kernel_set_tag:u8
    ///           record_count:u32  record*
    /// record  = backend_tag:u8  arch_id_len:u16  arch_id
    ///           operation_tag:u8  band_tag:u8
    ///           variant_len:u8  variant
    ///           label_tag:u8  cost:u64  timestamp:u64
    /// ```
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(STORE_MAGIC);
        out.extend_from_slice(&STORE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.key.fingerprint.0);
        out.extend_from_slice(&self.key.engine_version.0.to_le_bytes());
        out.push(kernel_set_tag(self.key.kernel_set));
        out.extend_from_slice(&(self.records.len() as u32).to_le_bytes());
        for r in self.records.values() {
            out.push(backend_tag(r.cert_key.backend));
            let arch = r.cert_key.arch_id.as_str().as_bytes();
            out.extend_from_slice(&(arch.len() as u16).to_le_bytes());
            out.extend_from_slice(arch);
            out.push(r.operation.tag());
            out.push(r.band.tag());
            let variant = r.variant.as_str().as_bytes();
            out.push(variant.len() as u8);
            out.extend_from_slice(variant);
            out.push(r.label.tag());
            out.extend_from_slice(&r.cost.0.to_le_bytes());
            out.extend_from_slice(&r.timestamp.0.to_le_bytes());
        }
        out
    }

    /// Decode and admit a store only if its key matches `expected`. A
    /// different `engine_version` is refused by name with
    /// `ENGINE_VERSION_MISMATCH` so a changed engine never serves the stale
    /// record (SV-8 (a) done-when clause).
    pub fn decode_for(bytes: &[u8], expected: &StoreKey) -> Result<CalibrationStore, OmError> {
        let magic = STORE_MAGIC.len();
        let header = magic + 2 + 32 + 4 + 1 + 4;
        if bytes.len() < header {
            return Err(refuse(
                "input ends inside the header",
                format!("offset=0, available={}", bytes.len()),
            ));
        }
        if &bytes[..magic] != STORE_MAGIC {
            return Err(refuse(
                "the input is not a calibration store",
                format!(
                    "offset=0, expected=\"{}\"",
                    String::from_utf8_lossy(STORE_MAGIC)
                ),
            ));
        }
        let version = u16::from_le_bytes([bytes[magic], bytes[magic + 1]]);
        if version != STORE_VERSION {
            return Err(refuse(
                "unknown store version",
                format!("offset={magic}, version={version}, supported={STORE_VERSION}"),
            ));
        }
        let mut pos = magic + 2;
        let mut fp = [0u8; 32];
        fp.copy_from_slice(&bytes[pos..pos + 32]);
        let fingerprint = DeviceFingerprint(fp);
        pos += 32;
        let ev = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        let engine_version = EngineVersion(ev);
        pos += 4;
        let kernel_set = kernel_set_from_tag(bytes[pos]).ok_or_else(|| {
            refuse(
                "unknown kernel-set tag",
                format!("offset={pos}, tag={:#x}", bytes[pos]),
            )
        })?;
        pos += 1;

        let key = StoreKey {
            fingerprint,
            engine_version,
            kernel_set,
        };

        // Mutant 1 (store refusal path): changed to
        //   if key.fingerprint != expected.fingerprint {
        //       return Err(refuse("device fingerprint mismatch", ...));
        //   }
        //   if key.kernel_set != expected.kernel_set { ... }
        //   // engine version comparison deleted
        // Caught by `tests/calibration.rs`
        // `a_changed_engine_version_refuses_the_stored_record_by_name` which
        // names ENGINE_VERSION_MISMATCH in its assertion.
        if key.engine_version != expected.engine_version {
            return Err(OmError::Refused(format!(
                "calibration.store: {ENGINE_VERSION_MISMATCH} (store_key={key}, expected={expected})"
            )));
        }
        if key.fingerprint != expected.fingerprint {
            return Err(refuse(
                "the stored record was made on another device",
                format!(
                    "store_fingerprint={}, expected={}",
                    key.fingerprint, expected.fingerprint
                ),
            ));
        }
        if key.kernel_set != expected.kernel_set {
            return Err(refuse(
                "the stored record is for another kernel set",
                format!(
                    "store_kernel_set={}, expected={}",
                    key.kernel_set.name(),
                    expected.kernel_set.name(),
                ),
            ));
        }

        let count = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        pos += 4;

        let mut records: BTreeMap<RecordKey, CalibrationRecord> = BTreeMap::new();
        for index in 0..count {
            check_room(bytes, pos, 1, "backend tag", index)?;
            let backend = backend_from_tag(bytes[pos]).ok_or_else(|| {
                refuse(
                    "unknown backend tag",
                    format!("offset={pos}, record={index}, tag={:#x}", bytes[pos]),
                )
            })?;
            pos += 1;
            check_room(bytes, pos, 2, "arch id length", index)?;
            let arch_len = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
            pos += 2;
            check_room(bytes, pos, arch_len, "arch id", index)?;
            let arch_bytes = &bytes[pos..pos + arch_len];
            let arch_text = std::str::from_utf8(arch_bytes).map_err(|_| {
                refuse(
                    "arch id is not UTF-8",
                    format!("offset={pos}, record={index}"),
                )
            })?;
            let arch_id = decode_arch_id(arch_text).map_err(|e| {
                refuse(
                    "arch id is not an identifier",
                    format!("offset={pos}, record={index}, cause=\"{e}\""),
                )
            })?;
            pos += arch_len;
            check_room(bytes, pos, 1, "operation tag", index)?;
            let operation = Operation::from_tag(bytes[pos]).ok_or_else(|| {
                refuse(
                    "unknown operation tag",
                    format!("offset={pos}, record={index}, tag={:#x}", bytes[pos]),
                )
            })?;
            pos += 1;
            check_room(bytes, pos, 1, "band tag", index)?;
            let band = Band::from_tag(bytes[pos]).ok_or_else(|| {
                refuse(
                    "unknown band tag",
                    format!("offset={pos}, record={index}, tag={:#x}", bytes[pos]),
                )
            })?;
            pos += 1;
            check_room(bytes, pos, 1, "variant length", index)?;
            let var_len = bytes[pos] as usize;
            pos += 1;
            check_room(bytes, pos, var_len, "variant", index)?;
            let var_text = std::str::from_utf8(&bytes[pos..pos + var_len]).map_err(|_| {
                refuse(
                    "variant id is not UTF-8",
                    format!("offset={pos}, record={index}"),
                )
            })?;
            let variant = VariantId::new(var_text)?;
            pos += var_len;
            check_room(bytes, pos, 1, "label tag", index)?;
            let label = RecordLabel::from_tag(bytes[pos]).ok_or_else(|| {
                refuse(
                    "unknown label tag",
                    format!("offset={pos}, record={index}, tag={:#x}", bytes[pos]),
                )
            })?;
            pos += 1;
            check_room(bytes, pos, 8, "cost", index)?;
            let cost = u64::from_le_bytes([
                bytes[pos],
                bytes[pos + 1],
                bytes[pos + 2],
                bytes[pos + 3],
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            pos += 8;
            check_room(bytes, pos, 8, "timestamp", index)?;
            let ts = u64::from_le_bytes([
                bytes[pos],
                bytes[pos + 1],
                bytes[pos + 2],
                bytes[pos + 3],
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            pos += 8;
            let record = CalibrationRecord {
                cert_key: CertKey { backend, arch_id },
                operation,
                band,
                variant,
                label,
                cost: FixedCost(cost),
                timestamp: StepCount(ts),
            };
            records.insert(record.key(), record);
        }
        if pos != bytes.len() {
            return Err(refuse(
                "unexpected trailing bytes",
                format!("offset={pos}, len={}", bytes.len()),
            ));
        }
        Ok(CalibrationStore { key, records })
    }
}

/// Reconstruct an `ArchId` from the stored text. `cpu:<os>-<isa>` is routed
/// through [`ArchId::cpu`] because [`ArchId::new`] reserves the prefix.
fn decode_arch_id(text: &str) -> Result<ArchId, OmError> {
    if let Some(rest) = text.strip_prefix("cpu:") {
        let (os_text, isa_text) = rest.split_once('-').ok_or_else(|| {
            OmError::Refused(format!(
                "arch_id: oracle key missing os/isa separator (got=\"{text}\")"
            ))
        })?;
        let os = match os_text {
            "linux" => Os::Linux,
            "macos" => Os::Macos,
            _ => {
                return Err(OmError::Refused(format!(
                    "arch_id: unknown oracle os (got=\"{os_text}\")"
                )))
            }
        };
        let arch = match isa_text {
            "x86_64" => Arch::X86_64,
            "arm64" => Arch::Arm64,
            _ => {
                return Err(OmError::Refused(format!(
                    "arch_id: unknown oracle isa (got=\"{isa_text}\")"
                )))
            }
        };
        Ok(ArchId::cpu(os, arch))
    } else {
        ArchId::new(text)
    }
}

fn check_room(
    bytes: &[u8],
    pos: usize,
    want: usize,
    field: &str,
    index: usize,
) -> Result<(), OmError> {
    if pos + want > bytes.len() {
        Err(refuse(
            "input ends inside a record",
            format!("offset={pos}, record={index}, field={field}, needed={want}"),
        ))
    } else {
        Ok(())
    }
}

const fn backend_tag(b: Backend) -> u8 {
    match b {
        Backend::Reference => 0x01,
        Backend::Mlx => 0x02,
    }
}

const fn backend_from_tag(tag: u8) -> Option<Backend> {
    match tag {
        0x01 => Some(Backend::Reference),
        0x02 => Some(Backend::Mlx),
        _ => None,
    }
}

const fn kernel_set_tag(id: KernelSetId) -> u8 {
    match id {
        KernelSetId::ReferenceOracle => 0x01,
    }
}

const fn kernel_set_from_tag(tag: u8) -> Option<KernelSetId> {
    match tag {
        0x01 => Some(KernelSetId::ReferenceOracle),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_ir::substrate::{Arch, ArchId, Backend, Os};

    fn oracle_key() -> StoreKey {
        StoreKey {
            fingerprint: DeviceFingerprint([0x42; 32]),
            engine_version: EngineVersion(7),
            kernel_set: KernelSetId::ReferenceOracle,
        }
    }

    fn oracle_record(cost: u64, label: RecordLabel) -> CalibrationRecord {
        CalibrationRecord {
            cert_key: CertKey {
                backend: Backend::Reference,
                arch_id: ArchId::cpu(Os::Linux, Arch::X86_64),
            },
            operation: Operation::DecodeStep,
            band: Band::Decode,
            variant: VariantId::oracle(),
            label,
            cost: FixedCost(cost),
            timestamp: StepCount(0),
        }
    }

    #[test]
    fn a_fresh_store_is_empty_and_carries_its_key() {
        let store = CalibrationStore::new(oracle_key());
        assert!(store.is_empty());
        assert_eq!(store.key(), &oracle_key());
    }

    #[test]
    fn the_cloud_half_refuses_a_device_backend_record_by_name() {
        let mut store = CalibrationStore::new(oracle_key());
        let mut record = oracle_record(1_000, RecordLabel::RooflinePrior);
        record.cert_key.backend = Backend::Mlx;
        record.cert_key.arch_id = ArchId::new("applegpu_g13s").unwrap();
        let e = store.insert(record).unwrap_err().to_string();
        assert!(
            e.contains("the cloud half only files oracle (reference) records"),
            "{e}"
        );
    }

    #[test]
    fn insert_and_get_round_trip_under_the_record_key() {
        let mut store = CalibrationStore::new(oracle_key());
        let record = oracle_record(1_500, RecordLabel::RooflinePrior);
        store.insert(record.clone()).unwrap();
        let key = record.key();
        assert_eq!(store.get(&key), Some(&record));
    }

    #[test]
    fn encode_and_decode_round_trip_under_the_same_store_key() {
        let mut store = CalibrationStore::new(oracle_key());
        store
            .insert(oracle_record(2_000, RecordLabel::Measured))
            .unwrap();
        let bytes = store.encode();
        let back = CalibrationStore::decode_for(&bytes, &oracle_key()).unwrap();
        assert_eq!(back, store);
        // Canonical: encoding the decoded store gives the same bytes.
        assert_eq!(back.encode(), bytes);
    }

    #[test]
    fn a_changed_engine_version_refuses_the_stored_record_by_name() {
        let mut store = CalibrationStore::new(oracle_key());
        store
            .insert(oracle_record(2_000, RecordLabel::Measured))
            .unwrap();
        let bytes = store.encode();
        let mut live = oracle_key();
        live.engine_version = EngineVersion(8);
        let e = CalibrationStore::decode_for(&bytes, &live)
            .unwrap_err()
            .to_string();
        assert!(e.contains(ENGINE_VERSION_MISMATCH), "{e}");
    }

    #[test]
    fn a_different_device_fingerprint_is_refused_naming_it() {
        let mut store = CalibrationStore::new(oracle_key());
        store
            .insert(oracle_record(2_000, RecordLabel::Measured))
            .unwrap();
        let bytes = store.encode();
        let mut live = oracle_key();
        live.fingerprint = DeviceFingerprint([0x11; 32]);
        let e = CalibrationStore::decode_for(&bytes, &live)
            .unwrap_err()
            .to_string();
        assert!(e.contains("another device"), "{e}");
    }

    #[test]
    fn a_variant_id_refuses_an_unprintable_byte() {
        assert!(VariantId::new("").is_err());
        assert!(VariantId::new("a b").is_err());
        assert!(VariantId::new(&"x".repeat(49)).is_err());
        assert_eq!(VariantId::new("oracle").unwrap().as_str(), "oracle");
    }
}
