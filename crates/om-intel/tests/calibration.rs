//! The calibration store against the shipped kernel registry.
//!
//! Provenance: written in this repository, 2026-12-18, with the store's
//! rewrite (`evidence/review/kernel-policy-R15.txt`) and extended the same
//! day (`evidence/review/sv8-join-R15.txt`: model key, digest scope). The costs are planted
//! integers that state what the store keeps and refuses; none is a
//! measurement of a kernel.

use om_intel::kernels::{Entry, Registry, VARIANTS};
use om_intel::{
    CalibrationRecord, CalibrationStore, DeviceFingerprint, EngineVersion, StoreKey, WeightsDigest,
    ENGINE_VERSION_MISMATCH, MODEL_MISMATCH, REGISTRY_MISMATCH, STORE_MAGIC, STORE_VERSION,
};
use om_ir::core::Phase;
use om_ir::kernel::{
    Band, Capability, DequantForm, KernelVariant, KindSet, Operation, RowInvariance, WeightAccept,
};
use om_ir::model::Dtype;
use om_regulator::selection::MAX_COST;

const DEVICE: DeviceFingerprint = DeviceFingerprint([7; 32]);
const ENGINE: EngineVersion = EngineVersion(3);
/// Stands for the digest of one model's weight files.
const MODEL: WeightsDigest = WeightsDigest([5; 32]);

fn shipped() -> Registry<'static> {
    Registry::shipped().unwrap()
}

fn decode_band() -> Band {
    Band::of(Phase::Decode, 4, 1024).unwrap()
}

/// `rt-qmv-rows` serves `Linear` for a decode pass of four rows.
fn joint(ns_per_row: u64) -> CalibrationRecord {
    CalibrationRecord {
        operation: Operation::Linear,
        band: decode_band(),
        variant: KernelVariant::RtQmvRows,
        ns_per_row,
        samples: 16,
        at_step: 40,
    }
}

fn head(ns_per_row: u64) -> CalibrationRecord {
    CalibrationRecord {
        operation: Operation::Head,
        ..joint(ns_per_row)
    }
}

fn two_records() -> CalibrationStore {
    let mut store = CalibrationStore::new(DEVICE, ENGINE, MODEL, &shipped());
    store.insert(&shipped(), joint(1_200)).unwrap();
    store.insert(&shipped(), head(90_000)).unwrap();
    store
}

fn refused(bytes: &[u8]) -> String {
    CalibrationStore::decode_for(bytes, DEVICE, ENGINE, MODEL, &shipped())
        .unwrap_err()
        .to_string()
}

#[test]
fn a_record_is_kept_under_the_registrys_own_operation_band_and_variant() {
    let store = two_records();
    assert_eq!(store.len(), 2);
    assert_eq!(
        store.seed(Operation::Linear, decode_band(), KernelVariant::RtQmvRows),
        Some(1_200)
    );
    // Another band, another variant: no record, so no seed.
    let other = Band::of(Phase::Decode, 9, 1024).unwrap();
    assert_ne!(other.id(), decode_band().id());
    assert_eq!(
        store.seed(Operation::Linear, other, KernelVariant::RtQmvRows),
        None
    );
    assert_eq!(
        store.seed(Operation::Linear, decode_band(), KernelVariant::MlxQmv),
        None
    );
    // A second measurement of one site replaces the first.
    let mut store = store;
    store.insert(&shipped(), joint(1_100)).unwrap();
    assert_eq!(store.len(), 2);
    assert_eq!(
        store.seed(Operation::Linear, decode_band(), KernelVariant::RtQmvRows),
        Some(1_100)
    );
}

#[test]
fn a_record_the_registry_does_not_hold_or_that_is_no_measurement_is_refused_by_name() {
    let mut store = CalibrationStore::new(DEVICE, ENGINE, MODEL, &shipped());
    // `mlx-qmv` is registered for one row, not for a pass of four.
    let e = store
        .insert(
            &shipped(),
            CalibrationRecord {
                variant: KernelVariant::MlxQmv,
                ..joint(1_000)
            },
        )
        .unwrap_err()
        .to_string();
    assert!(e.contains("no registry entry of the variant serves"), "{e}");
    assert!(e.contains("variant=mlx-qmv"), "{e}");
    // `rt-qmv-rows` does not serve attention.
    let e = store
        .insert(
            &shipped(),
            CalibrationRecord {
                operation: Operation::AttentionPaged,
                ..joint(1_000)
            },
        )
        .unwrap_err()
        .to_string();
    assert!(e.contains("no registry entry of the variant serves"), "{e}");
    for bad in [
        joint(0),
        CalibrationRecord {
            samples: 0,
            ..joint(5)
        },
    ] {
        let e = store.insert(&shipped(), bad).unwrap_err().to_string();
        assert!(e.contains("not a measurement"), "{e}");
    }
    // A cost the selection ledger could not hold.
    let e = store
        .insert(&shipped(), joint(MAX_COST + 1))
        .unwrap_err()
        .to_string();
    assert!(e.contains("above the largest cost"), "{e}");
    assert!(e.contains(&format!("max={MAX_COST}")), "{e}");
    assert!(store.is_empty());
    store.insert(&shipped(), joint(MAX_COST)).unwrap();
}

#[test]
fn the_bytes_are_canonical_and_round_trip() {
    let store = two_records();
    let bytes = store.encode();
    assert!(bytes.starts_with(STORE_MAGIC));
    assert_eq!(
        bytes[STORE_MAGIC.len()..STORE_MAGIC.len() + 2],
        STORE_VERSION.to_le_bytes()
    );
    let back = CalibrationStore::decode_for(&bytes, DEVICE, ENGINE, MODEL, &shipped()).unwrap();
    assert_eq!(back, store);
    assert_eq!(back.encode(), bytes);
    // Insertion order does not reach the bytes.
    let mut other = CalibrationStore::new(DEVICE, ENGINE, MODEL, &shipped());
    other.insert(&shipped(), head(90_000)).unwrap();
    other.insert(&shipped(), joint(1_200)).unwrap();
    assert_eq!(other.encode(), bytes);
}

#[test]
fn another_device_engine_version_model_or_registry_is_refused_by_name() {
    let bytes = two_records().encode();
    let hex = |b: [u8; 32]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let e = CalibrationStore::decode_for(
        &bytes,
        DeviceFingerprint([8; 32]),
        ENGINE,
        MODEL,
        &shipped(),
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("another device"), "{e}");
    let e = CalibrationStore::decode_for(&bytes, DEVICE, EngineVersion(4), MODEL, &shipped())
        .unwrap_err()
        .to_string();
    assert!(
        e.contains(ENGINE_VERSION_MISMATCH) && e.contains("file=3, engine=4"),
        "{e}"
    );
    // Another model: an 8-bit model's costs are not a 4-bit model's.
    let other = WeightsDigest([6; 32]);
    let e = CalibrationStore::decode_for(&bytes, DEVICE, ENGINE, other, &shipped())
        .unwrap_err()
        .to_string();
    assert!(e.contains(MODEL_MISMATCH), "{e}");
    assert!(
        e.contains(&format!("file={}, model={}", hex(MODEL.0), hex(other.0))),
        "{e}"
    );

    // A registry that lost its last entry is another registry.
    let fewer: Vec<Entry> = VARIANTS[..VARIANTS.len() - 1].to_vec();
    let fewer = Registry::new(&fewer).unwrap();
    assert_ne!(fewer.digest(), shipped().digest());
    let e = CalibrationStore::decode_for(&bytes, DEVICE, ENGINE, MODEL, &fewer)
        .unwrap_err()
        .to_string();
    assert!(e.contains(REGISTRY_MISMATCH), "{e}");
    let both = format!(
        "file={}, registry={}",
        hex(shipped().digest()),
        hex(fewer.digest())
    );
    assert!(e.contains(&both), "{e}");
    // And a store may not be filled against a registry it is not filed
    // under; the refusal gives both digests.
    let mut store = two_records();
    let e = store.insert(&fewer, joint(1)).unwrap_err().to_string();
    assert!(e.contains(REGISTRY_MISMATCH), "{e}");
    let both = format!(
        "store={}, registry={}",
        hex(shipped().digest()),
        hex(fewer.digest())
    );
    assert!(e.contains(&both), "{e}");
}

#[test]
fn the_store_key_digest_covers_its_four_parts() {
    let key = *two_records().key();
    assert_eq!(key, StoreKey::of(DEVICE, ENGINE, MODEL, &shipped()));
    let fewer: Vec<Entry> = VARIANTS[..VARIANTS.len() - 1].to_vec();
    let fewer = Registry::new(&fewer).unwrap();
    for other in [
        StoreKey::of(DeviceFingerprint([8; 32]), ENGINE, MODEL, &shipped()),
        StoreKey::of(DEVICE, EngineVersion(4), MODEL, &shipped()),
        StoreKey::of(DEVICE, ENGINE, WeightsDigest([6; 32]), &shipped()),
        StoreKey::of(DEVICE, ENGINE, MODEL, &fewer),
    ] {
        assert_ne!(other.digest(), key.digest());
    }
}

type Change = Box<dyn Fn(&mut Entry)>;

/// The shipped entries with one field of `rt-qmv-rows` changed.
fn changed(change: impl Fn(&mut Entry)) -> [u8; 32] {
    let mut entries: Vec<Entry> = VARIANTS.to_vec();
    let at = entries
        .iter()
        .position(|e| e.variant == KernelVariant::RtQmvRows)
        .unwrap();
    change(&mut entries[at]);
    // The digest is of the entries as they are; `Registry::new` would
    // refuse some of these changes, which is a different check.
    Registry::new(VARIANTS).unwrap();
    om_intel::kernels::digest_of(&entries)
}

#[test]
fn the_registry_digest_covers_every_field_selection_reads() {
    let shipped = shipped().digest();
    assert_eq!(changed(|_| {}), shipped);
    let joint = *VARIANTS
        .iter()
        .find(|e| e.variant == KernelVariant::RtQmvRows)
        .unwrap();
    // The entry as shipped, so that each change below is a change.
    assert!(joint.row_invariance.is_proven());
    assert!(!joint.certified.is_empty());
    assert_eq!(joint.capability, Capability::None);
    assert!(joint.form.is_some() && joint.form != Some(DequantForm::PerWeight));
    assert!(joint.elements.len() == 1 && joint.elements[0] != Dtype::F32);
    assert!(!joint.layer_kinds.is_empty());
    assert!(joint.weights != WeightAccept::ReadsNone);
    let changes: [(&str, Change); 14] = [
        ("row span", Box::new(|e| e.rows.max -= 1)),
        ("context span", Box::new(|e| e.context.max -= 1)),
        ("certificate", Box::new(|e| e.certified = &[])),
        (
            "row invariance",
            Box::new(|e| e.row_invariance = RowInvariance::NotShown),
        ),
        (
            "capability",
            Box::new(|e| e.capability = Capability::UnifiedMemory),
        ),
        ("layer kinds", Box::new(|e| e.layer_kinds = KindSet::NONE)),
        ("weights", Box::new(|e| e.weights = WeightAccept::ReadsNone)),
        (
            "weights list",
            Box::new(|e| e.weights = WeightAccept::Dense(&[Dtype::F32])),
        ),
        ("form", Box::new(|e| e.form = Some(DequantForm::PerWeight))),
        ("no form", Box::new(|e| e.form = None)),
        ("elements", Box::new(|e| e.elements = &[Dtype::F32])),
        ("phases", Box::new(|e| e.phases = &[])),
        ("operations", Box::new(|e| e.operations = &[])),
        (
            "family",
            Box::new(|e| e.family = om_ir::kernel::Family::Own),
        ),
    ];
    let mut seen = vec![shipped];
    for (what, change) in changes {
        let digest = changed(change);
        assert!(!seen.contains(&digest), "{what}");
        seen.push(digest);
    }
    // What an entry is does not depend on its measured costs.
    assert_eq!(changed(|e| e.costs = &[]), shipped);
}

#[test]
fn bytes_that_are_not_the_canonical_store_are_refused_by_name() {
    let good = two_records().encode();
    let header = good.len() - 2 * 26;
    assert_eq!(header, STORE_MAGIC.len() + 2 + 32 + 4 + 32 + 32 + 4);
    assert!(refused(&good[..header - 1]).contains("ends inside the header"));
    let mut bad = good.clone();
    bad[0] ^= 1;
    let e = refused(&bad);
    assert!(e.contains("not a calibration store"), "{e}");
    // The refusal shows the bytes it read and the bytes it wanted.
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    assert!(
        e.contains(&format!(
            "first bytes={}, magic={}",
            hex(&bad[..STORE_MAGIC.len()]),
            hex(STORE_MAGIC)
        )),
        "{e}"
    );
    let mut bad = good.clone();
    bad[STORE_MAGIC.len()] = 1;
    assert!(refused(&bad).contains("store version"));
    // One byte more, one record less.
    let mut bad = good.clone();
    bad.push(0);
    assert!(refused(&bad).contains("the length is not"));
    assert!(refused(&good[..good.len() - 26]).contains("the length is not"));
    // The two records swapped, and one record twice.
    let (a, b) = (&good[header..header + 26], &good[header + 26..]);
    let swapped = [&good[..header], b, a].concat();
    assert!(refused(&swapped).contains("not in ascending order"));
    let twice = [&good[..header], a, a].concat();
    assert!(refused(&twice).contains("not in ascending order"));
    // Unknown ids.
    for (at, what) in [
        (0, "unknown operation id"),
        (2, "unknown band id"),
        (4, "unknown variant id"),
    ] {
        let mut bad = good.clone();
        bad[header + at] = 0xFF;
        bad[header + at + 1] = 0xFF;
        let e = refused(&bad);
        assert!(e.contains(what), "{what}: {e}");
        assert!(e.contains("record=0, id=65535"), "{what}: {e}");
        // The band's own refusal is kept in the text.
        assert_eq!(e.contains("kernel.band"), at == 2, "{what}: {e}");
    }
    // A cost of zero in the file.
    let mut bad = good.clone();
    bad[header + 6..header + 14].fill(0);
    assert!(refused(&bad).contains("not a measurement"));
    // A variant the registry does not hold for the site.
    let mut bad = good.clone();
    bad[header + 4..header + 6].copy_from_slice(&KernelVariant::MlxArgmax.id().0.to_le_bytes());
    assert!(refused(&bad).contains("no registry entry of the variant serves"));
}
