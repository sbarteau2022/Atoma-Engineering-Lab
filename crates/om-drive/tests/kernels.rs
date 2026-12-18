//! Packet B2-NET (ONE_MIND §3.4.5, K-R3): a run that binds kernels writes
//! step receipts of version 2, each naming the variant of every bound
//! operation of its band; `verify_run` reproduces such a run; and a run that
//! binds none writes the version 1 receipts it always wrote, byte for byte.
//!
//! The runs are on the reference executor. The registry has rows for two of
//! its operations, `position` and `attention_paged` (the oracle's other
//! arithmetic is a generated stand-in, no registry row), so the binding here
//! is what `bind_bands` gives for those two needs of the fixture model on
//! this machine, for verifying. It is the registry's answer, not a list
//! written here.
//!
//! Provenance: written in this repository for packet B2-NET (2026-12-18).

mod common;

use common::*;
use om_core::{CoreLog, Entry, KernelBinding};
use om_drive::run::FILE_CORE;
use om_drive::{verify_run, Driver, RunRecord};
use om_intel::kernels::{bands_within, bind_bands, needs, Machine, Registry};
use om_intel::Purpose;
use om_ir::core::{KernelChoice, NotReportedReason, Phase, Reported};
use om_ir::kernel::{ContextSpan, KernelVariant, Operation, RowSpan};
use om_ir::regulator::Mode;
use std::fs;

/// The longest context the bands are bound for: past every prompt plus
/// budget of the workload (52 tokens).
const CONTEXT: u32 = 1024;

/// The registry's kernels for the reference executor's two registered
/// operations, in every band a run of `shape` can step in: a prefill chunk of
/// up to `prefill_chunk` rows, and a decode row once a token is held. The
/// reference executor runs each sequence alone (`PassRule::Alone`).
fn reference_binding(f: &Fixture, shape: Shape) -> KernelBinding {
    let substrate = om_engine_sys::describe().expect("the probe runs on Linux and macOS");
    let machine = Machine {
        substrate: &substrate,
        accelerator: None,
    };
    let model_needs: Vec<_> = needs(&f.spec.model.facts())
        .unwrap()
        .into_iter()
        .filter(|n| matches!(n.operation, Operation::Position | Operation::AttentionPaged))
        .collect();
    assert_eq!(
        model_needs.len(),
        2,
        "the fixture has attention with a position"
    );
    let mut bands = bands_within(
        Phase::PrefillChunk,
        RowSpan {
            min: 1,
            max: shape.prefill_chunk,
        },
        ContextSpan {
            min: 1,
            max: CONTEXT,
        },
    );
    bands.extend(bands_within(
        Phase::Decode,
        RowSpan { min: 1, max: 1 },
        ContextSpan {
            min: 2,
            max: CONTEXT,
        },
    ));
    let registry = Registry::shipped().unwrap();
    let bound = bind_bands(&registry, &machine, &model_needs, Purpose::Verify, &bands).unwrap();
    KernelBinding::new(
        bound
            .into_iter()
            .map(|(band, chosen)| {
                let mut list: Vec<KernelChoice> = chosen
                    .into_iter()
                    .map(|(o, e)| KernelChoice {
                        operation: o.id(),
                        variant: e.variant.id(),
                        bytes_read: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
                    })
                    .collect();
                list.sort_by_key(|k| k.operation);
                (band.id(), list)
            })
            .collect(),
    )
    .unwrap()
}

/// Runs the workload to the end with the page digest check on (packet
/// B1-REC), failing on any step failure, and writes the run.
fn run(f: &Fixture, shape: Shape, dir: &Dir) -> RunRecord {
    let mut d = Driver::open(
        drive_config(f, shape, Mode::Shadow),
        &f.spec,
        f.identity.clone(),
    )
    .unwrap();
    d.set_page_digest_check(true);
    for r in workload() {
        d.submit(r).unwrap();
    }
    while !d.core().is_idle() {
        let r = d.step().unwrap();
        assert!(d.failures().is_empty(), "a step failed: {:?}", d.failures());
        if let om_drive::StepKind::NoPlan(_) = r.kind {
            panic!("stalled: {r:?}");
        }
    }
    d.finish(&dir.file("run")).unwrap()
}

fn core_log(rec: &RunRecord) -> CoreLog {
    CoreLog::decode_verified(
        &fs::read(rec.dir.join(FILE_CORE)).unwrap(),
        rec.manifest.heads.core,
    )
    .unwrap()
}

#[test]
fn a_run_that_binds_kernels_names_them_in_every_step_and_verifies() {
    for recurrent in [false, true] {
        let mut f = Fixture::new(recurrent);
        let shape = Shape::small();
        let binding = reference_binding(&f, shape);
        f.spec.kernels = Some(binding.clone());
        let dir = Dir::new("kernels-bound");
        let rec = run(&f, shape, &dir);
        let log = core_log(&rec);
        // (a) Every step is version 2 and names, for its band, the variant
        // the registry bound for each operation.
        let mut phases = [0usize; 2];
        for e in log.entries() {
            let Entry::Step(s) = e else { continue };
            let step = s.body();
            assert_eq!(step.version(), 2, "recurrent={recurrent}");
            let Reported::Value(band) = step.band else {
                panic!("a bound step states no band (recurrent={recurrent})");
            };
            let Reported::Value(list) = &step.kernels else {
                panic!("a bound step names no kernels (recurrent={recurrent})");
            };
            assert_eq!(Some(list.as_slice()), binding.get(band));
            let named: Vec<(u16, u16)> =
                list.iter().map(|k| (k.operation.0, k.variant.0)).collect();
            assert_eq!(
                named,
                vec![
                    (
                        Operation::Position.id().0,
                        KernelVariant::ReferencePosition.id().0
                    ),
                    (
                        Operation::AttentionPaged.id().0,
                        KernelVariant::ReferenceAttention.id().0
                    ),
                ]
            );
            phases[usize::from(step.phase == Phase::Decode)] += 1;
        }
        assert!(
            phases[0] > 0 && phases[1] > 0,
            "prefill and decode steps: {phases:?}"
        );
        // (b) The replay reproduces it, kernels and all.
        verify_run(&rec.dir, rec.digest, &f.spec).unwrap();
        // A replay that binds none cannot stand for a run that named them.
        let mut unbound = f.spec.clone();
        unbound.kernels = None;
        let e = verify_run(&rec.dir, rec.digest, &unbound)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("the run's steps name their kernels and the engine spec binds none"),
            "{e}"
        );
    }
}

/// The receipts of this workload with no kernels bound, as the build before
/// kernels were bound wrote them: main at 28de43b, the same workload and
/// `receipts` fold run there, twice, in separate processes, with the same
/// result. A run that binds none writes the same bytes.
///
/// Why not the core log head: the head's links cover each step's measured
/// part (`StepMeasured::wall_ns`, `encode_ns`, launch times), so it differs
/// from one process to the next on main as well. Each receipt's digest is the
/// SHA-256 of its body's canonical encoding (`StepReceipt::digest`), so the
/// fold of every entry's kind and digest pins every deterministic byte the log
/// holds, in order, and nothing that is measured.
const UNBOUND_RECEIPTS: [(bool, usize, &str); 2] = [
    (
        false,
        155,
        "17a2cfdde14f92bf1f8e62db0e985551edf8f930ea6e41aa012135a706c76c12",
    ),
    (
        true,
        195,
        "679b7398f75ebd9a1674ddf5914c64ed4c9092f9791861b02631311612b4ab72",
    ),
];

/// SHA-256 over every entry in log order: a kind byte (1 a step, 2 a
/// request) and the entry's receipt digest.
fn receipts(log: &CoreLog) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for e in log.entries() {
        h.update([match e {
            Entry::Step(_) => 1u8,
            Entry::Request(_) => 2u8,
        }]);
        h.update(e.digest().0);
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn a_run_that_binds_no_kernels_writes_version_1_byte_for_byte() {
    for (recurrent, entries, pinned) in UNBOUND_RECEIPTS {
        let f = Fixture::new(recurrent);
        assert!(f.spec.kernels.is_none());
        let dir = Dir::new("kernels-unbound");
        let rec = run(&f, Shape::small(), &dir);
        let log = core_log(&rec);
        assert!(log.kernels().is_none());
        for e in log.entries() {
            if let Entry::Step(s) = e {
                assert!(s.body().is_version_1());
                assert_eq!(
                    s.body().band,
                    Reported::NotReported(NotReportedReason::NoKernelRegistry)
                );
            }
        }
        assert_eq!(log.entries().len(), entries, "recurrent={recurrent}");
        assert_eq!(receipts(&log), pinned, "recurrent={recurrent}");
        verify_run(&rec.dir, rec.digest, &f.spec).unwrap();
    }
}
