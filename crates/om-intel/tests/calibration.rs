//! The calibration store against the shipped kernel registry.
//!
//! Provenance: written in this repository, 2026-12-18, with the store's
//! rewrite (`evidence/review/kernel-policy-R15.txt`). The costs are planted
//! integers that state what the store keeps and refuses; none is a
//! measurement of a kernel.

use om_intel::kernels::{Entry, Registry, VARIANTS};
use om_intel::{
    CalibrationRecord, CalibrationStore, DeviceFingerprint, EngineVersion, ENGINE_VERSION_MISMATCH,
    REGISTRY_MISMATCH, STORE_MAGIC, STORE_VERSION,
};
use om_ir::core::Phase;
use om_ir::kernel::{Band, KernelVariant, Operation};

const DEVICE: DeviceFingerprint = DeviceFingerprint([7; 32]);
const ENGINE: EngineVersion = EngineVersion(3);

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
    let mut store = CalibrationStore::new(DEVICE, ENGINE, &shipped());
    store.insert(&shipped(), joint(1_200)).unwrap();
    store.insert(&shipped(), head(90_000)).unwrap();
    store
}

fn refused(bytes: &[u8]) -> String {
    CalibrationStore::decode_for(bytes, DEVICE, ENGINE, &shipped())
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
    let mut store = CalibrationStore::new(DEVICE, ENGINE, &shipped());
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
    assert!(store.is_empty());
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
    let back = CalibrationStore::decode_for(&bytes, DEVICE, ENGINE, &shipped()).unwrap();
    assert_eq!(back, store);
    assert_eq!(back.encode(), bytes);
    // Insertion order does not reach the bytes.
    let mut other = CalibrationStore::new(DEVICE, ENGINE, &shipped());
    other.insert(&shipped(), head(90_000)).unwrap();
    other.insert(&shipped(), joint(1_200)).unwrap();
    assert_eq!(other.encode(), bytes);
}

#[test]
fn another_device_engine_version_or_registry_is_refused_by_name() {
    let bytes = two_records().encode();
    let e = CalibrationStore::decode_for(&bytes, DeviceFingerprint([8; 32]), ENGINE, &shipped())
        .unwrap_err()
        .to_string();
    assert!(e.contains("another device"), "{e}");
    let e = CalibrationStore::decode_for(&bytes, DEVICE, EngineVersion(4), &shipped())
        .unwrap_err()
        .to_string();
    assert!(
        e.contains(ENGINE_VERSION_MISMATCH) && e.contains("file=3, engine=4"),
        "{e}"
    );

    // A registry that lost its last entry is another registry.
    let fewer: Vec<Entry> = VARIANTS[..VARIANTS.len() - 1].to_vec();
    let fewer = Registry::new(&fewer).unwrap();
    assert_ne!(fewer.digest(), shipped().digest());
    let e = CalibrationStore::decode_for(&bytes, DEVICE, ENGINE, &fewer)
        .unwrap_err()
        .to_string();
    assert!(e.contains(REGISTRY_MISMATCH), "{e}");
    // So is one whose entry serves another row span.
    let mut respanned: Vec<Entry> = VARIANTS.to_vec();
    let at = respanned
        .iter()
        .position(|e| e.variant == KernelVariant::RtQmvRows)
        .unwrap();
    respanned[at].rows.max -= 1;
    let respanned = Registry::new(&respanned).unwrap();
    assert_ne!(respanned.digest(), shipped().digest());
    // And a store may not be filled against a registry it is not filed under.
    let mut store = two_records();
    let e = store.insert(&fewer, joint(1)).unwrap_err().to_string();
    assert!(e.contains(REGISTRY_MISMATCH), "{e}");
}

#[test]
fn bytes_that_are_not_the_canonical_store_are_refused_by_name() {
    let good = two_records().encode();
    let header = good.len() - 2 * 26;
    assert!(refused(&good[..header - 1]).contains("ends inside the header"));
    let mut bad = good.clone();
    bad[0] ^= 1;
    assert!(refused(&bad).contains("not a calibration store"));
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
