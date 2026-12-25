//! The calibration store against the shipped kernel registry.
//!
//! Provenance: written in this repository, 2026-12-18, with the store's
//! rewrite (`evidence/review/kernel-policy-R15.txt`) and extended the same
//! day (`evidence/review/sv8-join-R15.txt`: model key, digest scope). The costs are planted
//! integers that state what the store keeps and refuses; none is a
//! measurement of a kernel. The machines below are planted records too.
//!
//! Extended by packet INT-3 (2026-12-22): computed device and engine keys,
//! width records, store version 4, and the digest test of finding N4.

use om_engine_ir::ids::{BandId, Phase};
use om_engine_ir::kernel::{
    AffineAccept, Band, Capability, ContextSpan, DequantForm, Device, Family, KernelVariant,
    KindSet, Operation, RowInvariance, RowSpan, WeightAccept,
};
use om_engine_ir::model::{Dtype, LayerKind};
use om_engine_ir::substrate::{
    AcceleratorArch, AcceleratorKind, Arch, ArchId, Backend, Backends, Os, Substrate,
};
use om_intel::kernels::{digest_of, Cost, Entry, Registry, VARIANTS};
use om_intel::{
    CalibrationRecord, CalibrationStore, DeviceFingerprint, EngineDigest, KernelClass, Storage,
    StoreKey, SubstrateClass, WeightsDigest, WidthRecord, ENGINE_DIGEST_MISMATCH, MAX_WIDTH,
    MODEL_MISMATCH, REGISTRY_MISMATCH, STORE_MAGIC, STORE_VERSION,
};
use om_regulator::selection::MAX_COST;

fn substrate() -> Substrate {
    Substrate {
        os: Os::Macos,
        arch: Arch::Arm64,
        logical_cores: 8,
        perf_cores: Some(4),
        memory_bytes: 8 << 30,
        page_bytes: 16_384,
        backends: Backends::of(&[Backend::Reference, Backend::Mlx]),
        cpu_name: Some("label".into()),
    }
}

fn metal_arch(id: &str, families: u32, features: u32, note: Option<&str>) -> AcceleratorArch {
    AcceleratorArch::from_masks(
        AcceleratorKind::Metal,
        Some(ArchId::new(id).unwrap()),
        0b11_1111,
        families,
        0b111,
        features,
        note.map(str::to_owned),
    )
    .unwrap()
}

fn fingerprint(s: &Substrate, a: Option<&AcceleratorArch>) -> DeviceFingerprint {
    DeviceFingerprint::of(s, a).unwrap()
}

fn device() -> DeviceFingerprint {
    fingerprint(&substrate(), Some(&metal_arch("applegpu_g13s", 1, 1, None)))
}

fn other_device() -> DeviceFingerprint {
    fingerprint(&substrate(), Some(&metal_arch("applegpu_g14s", 1, 1, None)))
}

fn engine_of(parts: &[(&str, &[u8])]) -> EngineDigest {
    EngineDigest::of(parts).unwrap()
}

fn engine() -> EngineDigest {
    engine_of(&[("native/rt/a.cpp", b"int a;"), ("switch/opt-level", b"3")])
}

fn other_engine() -> EngineDigest {
    engine_of(&[("native/rt/a.cpp", b"int b;"), ("switch/opt-level", b"3")])
}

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
    let mut store = CalibrationStore::new(device(), engine(), MODEL, &shipped());
    store.insert(&shipped(), joint(1_200)).unwrap();
    store.insert(&shipped(), head(90_000)).unwrap();
    store
}

fn refused(bytes: &[u8]) -> String {
    CalibrationStore::decode_for(bytes, device(), engine(), MODEL, &shipped())
        .unwrap_err()
        .to_string()
}

#[test]
fn a_record_is_kept_under_the_registrys_own_operation_band_and_variant() {
    let store = two_records();
    assert_eq!(store.len(), 2);
    assert!(!store.is_empty());
    // By operation id: `linear` was filed first and comes first either way.
    assert!(Operation::Linear.id() < Operation::Head.id());
    let kept: Vec<_> = store.records().copied().collect();
    assert_eq!(kept, [joint(1_200), head(90_000)]);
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
    let mut store = CalibrationStore::new(device(), engine(), MODEL, &shipped());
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
    let back = CalibrationStore::decode_for(&bytes, device(), engine(), MODEL, &shipped()).unwrap();
    assert_eq!(back, store);
    assert_eq!(back.encode(), bytes);
    // Insertion order does not reach the bytes.
    let mut other = CalibrationStore::new(device(), engine(), MODEL, &shipped());
    other.insert(&shipped(), head(90_000)).unwrap();
    other.insert(&shipped(), joint(1_200)).unwrap();
    assert_eq!(other.encode(), bytes);
}

#[test]
fn another_device_engine_build_model_or_registry_is_refused_by_name() {
    let bytes = two_records().encode();
    let hex = |b: [u8; 32]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let e = CalibrationStore::decode_for(&bytes, other_device(), engine(), MODEL, &shipped())
        .unwrap_err()
        .to_string();
    assert!(e.contains("another device"), "{e}");
    let e = CalibrationStore::decode_for(&bytes, device(), other_engine(), MODEL, &shipped())
        .unwrap_err()
        .to_string();
    assert!(
        e.contains(ENGINE_DIGEST_MISMATCH)
            && e.contains(&format!("file={}, engine={}", engine(), other_engine())),
        "{e}"
    );
    // Another model: an 8-bit model's costs are not a 4-bit model's.
    let other = WeightsDigest([6; 32]);
    let e = CalibrationStore::decode_for(&bytes, device(), engine(), other, &shipped())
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
    let e = CalibrationStore::decode_for(&bytes, device(), engine(), MODEL, &fewer)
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
    assert_eq!(key, StoreKey::of(device(), engine(), MODEL, &shipped()));
    let fewer: Vec<Entry> = VARIANTS[..VARIANTS.len() - 1].to_vec();
    let fewer = Registry::new(&fewer).unwrap();
    for other in [
        StoreKey::of(other_device(), engine(), MODEL, &shipped()),
        StoreKey::of(device(), other_engine(), MODEL, &shipped()),
        StoreKey::of(device(), engine(), WeightsDigest([6; 32]), &shipped()),
        StoreKey::of(device(), engine(), MODEL, &fewer),
    ] {
        assert_ne!(other.digest(), key.digest());
    }
}

type Change = Box<dyn Fn(&mut Entry)>;

fn change(f: impl Fn(&mut Entry) + 'static) -> Change {
    Box::new(f)
}

/// The digest of the shipped entries with `rt-qmv-rows` changed. The digest
/// is of the entries as they are; `Registry::new` would refuse some of these
/// changes, which is a different check.
fn changed(c: &Change) -> [u8; 32] {
    let mut entries: Vec<Entry> = VARIANTS.to_vec();
    let at = entries
        .iter()
        .position(|e| e.variant == KernelVariant::RtQmvRows)
        .unwrap();
    c(&mut entries[at]);
    digest_of(&entries)
}

const AFFINE: AffineAccept = AffineAccept {
    bits: 4,
    group_size: 64,
    scale: Dtype::Bf16,
    bias: Dtype::Bf16,
};

fn weights(w: WeightAccept) -> Change {
    change(move |e| e.weights = w)
}

fn affine(a: AffineAccept) -> Change {
    weights(WeightAccept::Affine {
        bits: a.bits,
        group_size: a.group_size,
        scale: a.scale,
        bias: a.bias,
    })
}

fn checked(types: &'static [Dtype], check: &'static str) -> Change {
    weights(WeightAccept::DenseCheckedAtLoad { types, check })
}

fn certified(os: Os, arch: Arch) -> Change {
    change(move |e| {
        e.certified = if (os, arch) == (Os::Macos, Arch::Arm64) {
            &[(MAC, "planted")]
        } else if os == Os::Linux {
            &[(
                SubstrateClass {
                    os: Os::Linux,
                    arch: Arch::Arm64,
                },
                "planted",
            )]
        } else {
            &[(
                SubstrateClass {
                    os: Os::Macos,
                    arch: Arch::X86_64,
                },
                "planted",
            )]
        }
    })
}

const MAC: SubstrateClass = SubstrateClass {
    os: Os::Macos,
    arch: Arch::Arm64,
};

/// Finding N4 of `evidence/review/sv8-join-R15.txt`: two entries that differ
/// in one thing selection reads, with every list length kept, have two
/// digests.
#[test]
fn the_registry_digest_covers_every_field_selection_reads() {
    // A new field of an entry stops this test compiling until it is placed
    // below, or with `costs`.
    let Entry {
        variant: _,
        family: _,
        class: _,
        backend: _,
        device: _,
        capability: _,
        operations: _,
        layer_kinds: _,
        phases: _,
        rows: _,
        context: _,
        weights: _,
        form: _,
        element: _,
        stores: _,
        row_invariance: _,
        certified: _,
        costs: _,
    } = VARIANTS[0];
    assert_eq!(changed(&change(|_| {})), shipped().digest());

    fn family(of: KernelVariant) -> Change {
        change(move |e| {
            e.family = Family::EqualTo {
                variant: of,
                evidence: "planted",
            }
        })
    }
    fn of_variant(variant: KernelVariant) -> Change {
        change(move |e| {
            e.variant = variant;
            e.family = Family::EqualTo {
                variant: KernelVariant::MlxArgmax,
                evidence: "planted",
            };
        })
    }
    fn rows(min: u32, max: u32) -> Change {
        change(move |e| e.rows = RowSpan { min, max })
    }
    fn context(min: u32, max: u32) -> Change {
        change(move |e| e.context = ContextSpan { min, max })
    }
    fn stores(kv: Option<Dtype>, state: Option<Dtype>) -> Change {
        change(move |e| e.stores = Storage { kv, state })
    }
    let pairs: [(&str, Change, Change); 33] = [
        // One family on both sides, so that only the variant differs.
        (
            "variant",
            of_variant(KernelVariant::MlxQmv),
            of_variant(KernelVariant::MlxQmm),
        ),
        (
            "family",
            family(KernelVariant::MlxQmv),
            family(KernelVariant::MlxQmm),
        ),
        (
            "class",
            change(|e| e.class = KernelClass::Throughput),
            change(|e| e.class = KernelClass::Oracle),
        ),
        (
            "backend",
            change(|e| e.backend = Backend::Mlx),
            change(|e| e.backend = Backend::Reference),
        ),
        (
            "device",
            change(|e| e.device = Device::Accelerator(AcceleratorKind::Metal)),
            change(|e| e.device = Device::Accelerator(AcceleratorKind::MlxCpu)),
        ),
        (
            "capability",
            change(|e| e.capability = Capability::None),
            change(|e| e.capability = Capability::UnifiedMemory),
        ),
        (
            "operations",
            change(|e| e.operations = &[Operation::Linear]),
            change(|e| e.operations = &[Operation::Head]),
        ),
        (
            "layer kinds",
            change(|e| e.layer_kinds = KindSet::of(&[LayerKind::FullAttention])),
            change(|e| e.layer_kinds = KindSet::of(&[LayerKind::GatedDelta])),
        ),
        (
            "phases",
            change(|e| e.phases = &[Phase::Decode]),
            change(|e| e.phases = &[Phase::Verify]),
        ),
        ("rows from", rows(1, 9), rows(2, 9)),
        ("rows to", rows(1, 9), rows(1, 8)),
        ("context from", context(0, 9), context(1, 9)),
        ("context to", context(0, 9), context(0, 8)),
        (
            "weights kind",
            weights(WeightAccept::Dense(&[Dtype::F32])),
            checked(&[Dtype::F32], "planted"),
        ),
        (
            "no weights",
            weights(WeightAccept::ReadsNone),
            weights(WeightAccept::Dense(&[])),
        ),
        (
            "dense type",
            weights(WeightAccept::Dense(&[Dtype::F32])),
            weights(WeightAccept::Dense(&[Dtype::F16])),
        ),
        (
            "affine bits",
            affine(AFFINE),
            affine(AffineAccept { bits: 8, ..AFFINE }),
        ),
        (
            "affine group",
            affine(AFFINE),
            affine(AffineAccept {
                group_size: 32,
                ..AFFINE
            }),
        ),
        (
            "affine scale",
            affine(AFFINE),
            affine(AffineAccept {
                scale: Dtype::F32,
                ..AFFINE
            }),
        ),
        (
            "affine bias",
            affine(AFFINE),
            affine(AffineAccept {
                bias: Dtype::F32,
                ..AFFINE
            }),
        ),
        (
            "affine list",
            weights(WeightAccept::AffineOneOf(&[AFFINE])),
            weights(WeightAccept::AffineOneOf(&[AffineAccept {
                bits: 8,
                ..AFFINE
            }])),
        ),
        (
            "checked type",
            checked(&[Dtype::F32], "planted"),
            checked(&[Dtype::F16], "planted"),
        ),
        (
            "load check",
            checked(&[Dtype::F32], "planted"),
            checked(&[Dtype::F32], "another"),
        ),
        (
            "form",
            change(|e| e.form = Some(DequantForm::PerWeight)),
            change(|e| e.form = Some(DequantForm::Factored)),
        ),
        (
            "form stated",
            change(|e| e.form = Some(DequantForm::PerWeight)),
            change(|e| e.form = None),
        ),
        (
            "element",
            change(|e| e.element = Dtype::Bf16),
            change(|e| e.element = Dtype::F32),
        ),
        (
            "page store",
            stores(Some(Dtype::Bf16), None),
            stores(Some(Dtype::F32), None),
        ),
        (
            "state store",
            stores(None, Some(Dtype::Bf16)),
            stores(None, Some(Dtype::F32)),
        ),
        (
            "which store",
            stores(Some(Dtype::Bf16), None),
            stores(None, Some(Dtype::Bf16)),
        ),
        (
            "row invariance",
            change(|e| e.row_invariance = RowInvariance::Proven { evidence: "x" }),
            change(|e| e.row_invariance = RowInvariance::NotShown),
        ),
        (
            "certified os",
            certified(Os::Macos, Arch::Arm64),
            certified(Os::Linux, Arch::Arm64),
        ),
        (
            "certified arch",
            certified(Os::Macos, Arch::Arm64),
            certified(Os::Macos, Arch::X86_64),
        ),
        (
            "certificate count",
            certified(Os::Macos, Arch::Arm64),
            change(|e| e.certified = &[]),
        ),
    ];
    for (what, before, after) in &pairs {
        assert_ne!(changed(before), changed(after), "{what}");
    }
    // Measured costs are left out, as `Registry::digest` states: a cost is
    // not part of what a kernel is, and a new one keeps the measurements.
    const COSTS: &[Cost] = &[Cost {
        class: MAC,
        phase: Phase::Decode,
        rows: RowSpan::ANY,
        context: ContextSpan::ANY,
        ns_per_row: 1,
        bytes_per_row: 1,
        ledger: "planted",
    }];
    assert_eq!(changed(&change(|e| e.costs = COSTS)), shipped().digest());
}

fn width(width: u32, ns_per_row: u64) -> WidthRecord {
    WidthRecord {
        width,
        ns_per_row,
        samples: 8,
    }
}

fn with_widths() -> CalibrationStore {
    let mut store = two_records();
    store.insert_width(width(4, 500)).unwrap();
    store.insert_width(width(1, 900)).unwrap();
    store
}

fn widths(store: &CalibrationStore) -> Vec<WidthRecord> {
    store.widths().copied().collect()
}

#[test]
fn width_records_are_kept_by_width_and_round_trip() {
    let mut store = with_widths();
    assert_eq!(widths(&store), vec![width(1, 900), width(4, 500)]);
    store.insert_width(width(4, 450)).unwrap();
    assert_eq!(widths(&store), vec![width(1, 900), width(4, 450)]);
    let bytes = store.encode();
    let back = CalibrationStore::decode_for(&bytes, device(), engine(), MODEL, &shipped()).unwrap();
    assert_eq!(back, store);
    assert_eq!(back.encode(), bytes);
    // The documented layout, after the two kernel records.
    let mut tail = 2u32.to_le_bytes().to_vec();
    for (w, ns) in [(1u32, 900u64), (4, 450)] {
        tail.extend_from_slice(&w.to_le_bytes());
        tail.extend_from_slice(&ns.to_le_bytes());
        tail.extend_from_slice(&8u32.to_le_bytes());
    }
    assert_eq!(&bytes[bytes.len() - tail.len()..], &tail[..]);
}

/// AIN-6: the largest store is one record for every site an entry serves and
/// one for every width. The sites are counted here from the band ids alone.
#[test]
fn the_largest_store_holds_a_record_for_every_site_and_every_width() {
    let bands: Vec<Band> = (0..=u16::MAX)
        .filter_map(|id| Band::from_id(BandId(id)).ok())
        .collect();
    let mut store = CalibrationStore::new(device(), engine(), MODEL, &shipped());
    for (i, e) in VARIANTS.iter().enumerate() {
        for band in bands.iter().filter(|b| {
            e.phases.contains(&b.phase()) && e.rows.holds(b.rows()) && e.context.holds(b.context())
        }) {
            for operation in e.operations {
                let record = CalibrationRecord {
                    operation: *operation,
                    band: *band,
                    variant: e.variant,
                    ns_per_row: 1 + i as u64,
                    samples: 1,
                    at_step: 0,
                };
                store.insert(&shipped(), record).unwrap();
            }
        }
    }
    let sites: Vec<_> = store
        .records()
        .map(|r| (r.operation, r.band, r.variant))
        .collect();
    assert_eq!(CalibrationStore::sites(&shipped()), sites);
    for w in 1..=MAX_WIDTH {
        store.insert_width(width(w, 1)).unwrap();
    }
    let e = store.insert_width(width(MAX_WIDTH + 1, 1)).unwrap_err();
    assert!(e.to_string().contains("no candidate"), "{e}");
    let bytes = store.encode();
    assert_eq!(bytes.len(), CalibrationStore::max_len(&shipped()));
    let back = CalibrationStore::decode_for(&bytes, device(), engine(), MODEL, &shipped()).unwrap();
    assert_eq!(back, store);
    println!("sites={} max_len={}", sites.len(), bytes.len());
}

#[test]
fn a_width_record_that_is_no_measurement_of_a_width_is_refused_by_name() {
    let mut store = two_records();
    for (bad, what) in [
        (width(0, 5), "a width outside"),
        (width(65_536, 5), "a width outside"),
        (width(2, 0), "not a measurement"),
        (
            WidthRecord {
                samples: 0,
                ..width(2, 5)
            },
            "not a measurement",
        ),
        (width(2, MAX_COST + 1), "above the largest cost"),
    ] {
        let e = store.insert_width(bad).unwrap_err().to_string();
        assert!(e.contains(what), "{what}: {e}");
    }
    assert!(widths(&store).is_empty());
    store.insert_width(width(65_535, MAX_COST)).unwrap();
}

#[test]
fn width_bytes_that_are_not_canonical_are_refused_by_name() {
    let good = with_widths().encode();
    let at = good.len() - 2 * 16;
    let (a, b) = (&good[at..at + 16], &good[at + 16..]);
    for bad in [[&good[..at], b, a].concat(), [&good[..at], a, a].concat()] {
        let e = refused(&bad);
        assert!(
            e.contains("width records are not in ascending order"),
            "{e}"
        );
    }
    let mut bad = good.clone();
    bad[at + 4..at + 12].fill(0);
    assert!(refused(&bad).contains("not a measurement"));
    // One byte more, one less, and cut inside the width count.
    let longer = [&good[..], &[0]].concat();
    for bad in [&longer[..], &good[..good.len() - 1], &good[..at - 1]] {
        let e = refused(bad);
        assert!(e.contains("the length is not"), "{e}");
    }
}

#[test]
fn a_version_3_store_is_refused_by_its_version() {
    // Version 3: fingerprint, a u32 engine version, model, registry, count.
    // With one record it is shorter than a version 4 header.
    let mut old = STORE_MAGIC.to_vec();
    old.extend_from_slice(&3u16.to_le_bytes());
    old.extend_from_slice(&[0; 32]);
    old.extend_from_slice(&1u32.to_le_bytes());
    old.extend_from_slice(&[0; 64]);
    old.extend_from_slice(&1u32.to_le_bytes());
    old.extend_from_slice(&[1; 26]);
    let e = refused(&old);
    assert!(
        e.contains("store version") && e.contains("file=3, build=4"),
        "{e}"
    );
}

#[test]
fn the_fingerprint_is_of_the_hardware_record_and_the_arch_and_of_no_label() {
    let arch = metal_arch("applegpu_g13s", 1, 1, None);
    let base = fingerprint(&substrate(), Some(&arch));
    // Display labels and the probe's free text are not the device.
    let renamed = Substrate {
        cpu_name: None,
        ..substrate()
    };
    let noted = metal_arch("applegpu_g13s", 1, 1, Some("bf16: a compiler message"));
    assert_eq!(fingerprint(&renamed, Some(&noted)), base);

    let machines: [fn(&mut Substrate); 8] = [
        |s| s.os = Os::Linux,
        |s| s.arch = Arch::X86_64,
        |s| s.logical_cores = 10,
        |s| s.perf_cores = Some(6),
        |s| s.perf_cores = None,
        |s| s.memory_bytes = 16 << 30,
        |s| s.page_bytes = 4096,
        |s| s.backends = Backends::of(&[Backend::Reference]),
    ];
    let mut seen = vec![base];
    for change in machines {
        let mut s = substrate();
        change(&mut s);
        seen.push(fingerprint(&s, Some(&arch)));
    }
    seen.push(fingerprint(&substrate(), None));
    for (id, families, features) in [
        ("applegpu_g14s", 1, 1),
        ("applegpu_g13s", 3, 1),
        ("applegpu_g13s", 1, 3),
    ] {
        let a = metal_arch(id, families, features, None);
        seen.push(fingerprint(&substrate(), Some(&a)));
    }
    // The kind is read beside the id.
    for kind in [AcceleratorKind::MlxCpu, AcceleratorKind::Cuda] {
        let mut a = arch.clone();
        a.kind = kind;
        seen.push(fingerprint(&substrate(), Some(&a)));
    }
    for (i, one) in seen.iter().enumerate() {
        assert!(!seen[..i].contains(one), "case {i}");
    }
}

#[test]
fn a_device_with_no_architecture_id_has_no_fingerprint() {
    let unnamed =
        AcceleratorArch::from_masks(AcceleratorKind::Metal, None, 0, 0, 0, 0, None).unwrap();
    let e = DeviceFingerprint::of(&substrate(), Some(&unnamed))
        .unwrap_err()
        .to_string();
    assert!(e.contains("calibration.fingerprint"), "{e}");
    assert!(e.contains("no architecture id"), "{e}");
    assert!(e.contains("H-ACCEL-01"), "{e}");
}

#[test]
fn the_engine_digest_is_of_names_and_bytes_whatever_their_order() {
    let base = engine_of(&[("a", b"bc"), ("d", b"e")]);
    assert_eq!(engine_of(&[("d", b"e"), ("a", b"bc")]), base);
    let others: [&[(&str, &[u8])]; 5] = [
        // The same bytes cut elsewhere.
        &[("ab", b"c"), ("d", b"e")],
        &[("a", b"b"), ("cd", b"e")],
        &[("a", b"bc"), ("d", b"f")],
        &[("a", b"bc"), ("f", b"e")],
        &[("a", b"bc")],
    ];
    for parts in others {
        assert_ne!(engine_of(parts), base, "{parts:?}");
    }
}

#[test]
fn an_engine_digest_of_nothing_or_of_one_name_twice_is_refused_by_name() {
    let e = EngineDigest::of(&[]).unwrap_err().to_string();
    assert!(
        e.contains("calibration.engine_digest: nothing was compiled"),
        "{e}"
    );
    let e = EngineDigest::of(&[("a", b"1"), ("b", b"2"), ("a", b"3")])
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("a name is listed twice") && e.contains("name=a"),
        "{e}"
    );
}

#[test]
fn bytes_that_are_not_the_canonical_store_are_refused_by_name() {
    let good = two_records().encode();
    // Two kernel records, then the width count and no width record.
    let header = good.len() - 2 * 26 - 4;
    assert_eq!(header, STORE_MAGIC.len() + 2 + 32 + 32 + 32 + 32 + 4);
    assert!(refused(&good[..header - 1]).contains("ends inside the header"));
    // The header is whole, so what is missing is the records it states.
    assert!(refused(&good[..header]).contains("the length is not"));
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
    let (a, b) = (&good[header..header + 26], &good[header + 26..header + 52]);
    let none = &good[header + 52..];
    let swapped = [&good[..header], b, a, none].concat();
    assert!(refused(&swapped).contains("not in ascending order"));
    let twice = [&good[..header], a, a, none].concat();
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
