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
use om_core::ir::{KernelChoice, NotReportedReason, Reported};
use om_core::{CoreLog, Entry, KernelBinding, StateScheme};
use om_drive::run::FILE_CORE;
use om_drive::{verify_run, DraftLane, DraftLength, Driver, EngineSpec, RunRecord};
use om_engine_ir::ids::{OperationId, Phase, VariantId};
use om_engine_ir::kernel::{Band, ContextSpan, KernelVariant, Operation, RowSpan};
use om_intel::kernels::{bands_within, bind_bands, needs, Machine, Registry};
use om_intel::Purpose;
use om_regulator::ir::regulator::Mode;
use std::fs;

/// The longest context the bands are bound for: past every prompt plus
/// budget of the workload (52 tokens).
const CONTEXT: u32 = 1024;

/// Every band a run of `shape` can step in: a prefill chunk of up to
/// `prefill_chunk` rows, and a decode row once a token is held.
fn bands_of(shape: Shape) -> Vec<Band> {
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
    bands
}

/// The registry's kernels for the reference executor's two registered
/// operations, in every band of [`bands_of`]. The reference executor runs
/// each sequence alone (`PassRule::Alone`).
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
    let bands = bands_of(shape);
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
    run_with(f, drive_config(f, shape, Mode::Shadow), dir)
}

fn run_with(f: &Fixture, cfg: om_drive::DriveConfig, dir: &Dir) -> RunRecord {
    run_as(f, cfg, dir, StateScheme::default())
}

fn run_as(f: &Fixture, cfg: om_drive::DriveConfig, dir: &Dir, states: StateScheme) -> RunRecord {
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    d.record_states_as(states).unwrap();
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
        verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
        // A replay that binds none cannot stand for a run that named them.
        let mut unbound = f.spec.clone();
        unbound.kernels = None;
        let e = verify_run(&rec.dir, rec.digest, &unbound, None)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("the run's steps name their kernels and the engine spec binds none"),
            "{e}"
        );
    }
}

/// A binding that names another triple of variants in every band: markers,
/// so that a step recorded in any band but its own names other kernels. It
/// is not a selection (the variants do not implement the operations; the
/// log checks ids, not what a variant does), and the run is the reference
/// executor's: this tests the band the recorder states, not the registry.
/// Per band, its kernels as (operation id, variant id) pairs.
type Markers = Vec<(Band, Vec<(u16, u16)>)>;

fn marker_binding(bands: &[Band]) -> (KernelBinding, Markers) {
    let all = KernelVariant::ALL;
    let n = all.len();
    assert!(bands.len() <= n * n * n, "a distinct triple for every band");
    let named: Vec<(Band, Vec<(u16, u16)>)> = bands
        .iter()
        .enumerate()
        .map(|(i, b)| {
            (
                *b,
                vec![
                    (Operation::Embed.id().0, all[i / (n * n)].id().0),
                    (Operation::Position.id().0, all[(i / n) % n].id().0),
                    (Operation::AttentionPaged.id().0, all[i % n].id().0),
                ],
            )
        })
        .collect();
    let binding = KernelBinding::new(
        named
            .iter()
            .map(|(b, list)| {
                (
                    b.id(),
                    list.iter()
                        .map(|&(o, v)| KernelChoice {
                            operation: OperationId(o),
                            variant: VariantId(v),
                            bytes_read: Reported::NotReported(
                                NotReportedReason::NoPerKernelCounters,
                            ),
                        })
                        .collect(),
                )
            })
            .collect(),
    )
    .unwrap();
    (binding, named)
}

/// Review blocker B3 of `evidence/review/b2-net-R15.txt`: each step names the
/// kernels of its own band. On the reference executor every sequence is its
/// own pass, so a step's band is its phase, its rows and its context after
/// the step (`position_start + rows`). With a different pair of variants in
/// every band, a step recorded at the context before the step, or in any
/// other band, names other kernels; the run must also replay.
#[test]
fn each_step_names_the_kernels_of_its_own_band() {
    for recurrent in [false, true] {
        let mut f = Fixture::new(recurrent);
        let shape = Shape::small();
        let (binding, named) = marker_binding(&bands_of(shape));
        f.spec.kernels = Some(binding);
        let dir = Dir::new("kernels-markers");
        let rec = run(&f, shape, &dir);
        let log = core_log(&rec);
        let of = |b: Band| named.iter().find(|(x, _)| *x == b).map(|(_, l)| l);
        let (mut steps, mut edge) = (0, 0);
        for e in log.entries() {
            let Entry::Step(s) = e else { continue };
            let step = s.body();
            let rows = step.input_tokens.len() as u32;
            let own = Band::of(step.phase, rows, step.position_start + rows).unwrap();
            let before = Band::of(step.phase, rows, step.position_start).unwrap();
            assert_eq!(
                step.band,
                Reported::Value(own.id()),
                "recurrent={recurrent} position_start={} rows={rows}",
                step.position_start
            );
            let Reported::Value(list) = &step.kernels else {
                panic!("a bound step names no kernels (recurrent={recurrent})");
            };
            let got: Vec<(u16, u16)> = list.iter().map(|k| (k.operation.0, k.variant.0)).collect();
            assert_eq!(Some(&got), of(own), "recurrent={recurrent} band={own}");
            steps += 1;
            if before != own {
                // At an octave edge the band before the step names other
                // kernels: a recorder that used it would be seen here.
                assert_ne!(of(before), Some(&got));
                edge += 1;
            }
        }
        assert!(steps > 0 && edge > 0, "steps={steps} edge={edge}");
        verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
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
///
/// Renewed for packet FX-5a (2026-12-23): a receipt hashes RT_ABI_VERSION,
/// which went from 3 to 4. Previous folds: recurrent=false
/// 17a2cfdde14f92bf1f8e62db0e985551edf8f930ea6e41aa012135a706c76c12,
/// recurrent=true
/// 679b7398f75ebd9a1674ddf5914c64ed4c9092f9791861b02631311612b4ab72.
/// Renewed again, recurrent=true alone, when states came to be digested by
/// leaves (core log version 2, 2026-12-23); a dense model has no states and
/// its fold did not move. Previous fold:
/// 672b84a7e3fdb2f88de65dfd0791313f3b9e5ca36afd84e49a845c69d2974405.
/// Packet MEM-6 (2026-12-25): the third row is the recurrent run under the
/// rule it ended, unchanged to the byte (`prompt_end_states`, the second
/// field); the second is the same workload without the states nothing read.
const UNBOUND_RECEIPTS: [(bool, bool, usize, &str); 3] = [
    (
        false,
        false,
        155,
        "01f590523afe4e835aead32929e36053839b97cfa2c408d2b322cc120ede2cc3",
    ),
    (
        true,
        false,
        194,
        "ff96751682d09878ccfb09f5c231668ad7e6a3c70ab8b7d169916d91a4ce123a",
    ),
    (
        true,
        true,
        195,
        "f0f49ad5ab5e1d725582c23778cee93f1edde2f0f1b84870ea850256714932a8",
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
    for (recurrent, prompt_end_states, entries, pinned) in UNBOUND_RECEIPTS {
        let f = Fixture::new(recurrent);
        assert!(f.spec.kernels.is_none());
        let dir = Dir::new("kernels-unbound");
        let mut cfg = drive_config(&f, Shape::small(), Mode::Shadow);
        cfg.sched.prompt_end_states = prompt_end_states;
        // The pins are older than the proof of what a step added.
        let rec = run_as(&f, cfg, &dir, StateScheme::Leaves);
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
        verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
        // A record of version 1 replays unbound even under a spec that
        // binds kernels (a run recorded before kernels were bound, verified
        // by today's attach): the record, not the spec, says whether its
        // steps name kernels.
        let mut bound = f.spec.clone();
        bound.kernels = Some(reference_binding(&f, Shape::small()));
        verify_run(&rec.dir, rec.digest, &bound, None).unwrap();
    }
}

/// A verify step of the draft lane (packet B1-LANE) runs the query and its
/// D drafts as one pass of 1 + D rows, then rolls the rejected rows back:
/// its receipt keeps the query and the accepted drafts, and its band is the
/// verify pass's, `Band::of(Verify, 1 + D, context + 1 + D)`, whatever was
/// accepted (the B1-LANE review, F5, found the forward record naming a
/// one-row decode band for it). With one draft a pass (`Fixed(1)`), every
/// verify step is a pass of two rows: each step names either its own plain
/// band or that verify band, a step that kept two decode rows names the
/// verify band, and the steps in verify bands are exactly the lane's passes.
/// With four, the band's rows are those of the pass, never fewer than kept.
#[test]
fn a_verify_step_names_the_band_of_its_pass_of_one_plus_d_rows() {
    let looping = |seed: u32, block: u32, times: u32| -> Vec<u32> {
        let b = prompt(seed, block);
        (0..times).flat_map(|_| b.clone()).collect()
    };
    // One draft a pass: accepted (two rows kept) and rejected (one).
    let (mut accepted, mut rejected) = (0u64, 0u64);
    for recurrent in [false, true] {
        for length in [DraftLength::Fixed(1), DraftLength::Fixed(4)] {
            let f = Fixture::new(recurrent);
            let shape = Shape::small();
            // Bound wide (decode and verify of 1 to 17 rows), so that a step
            // in a wrong band is seen by the assertions below rather than
            // refused by the log as unbound.
            let mut bands = bands_of(shape);
            for phase in [Phase::Decode, Phase::Verify] {
                bands.extend(bands_within(
                    phase,
                    RowSpan {
                        min: if phase == Phase::Decode { 2 } else { 1 },
                        max: 17,
                    },
                    ContextSpan {
                        min: 2,
                        max: CONTEXT,
                    },
                ));
            }
            let (binding, named) = marker_binding(&bands);
            let spec = EngineSpec {
                kernels: Some(binding),
                draft: Some(DraftLane {
                    length,
                    source: om_drive::DraftSource::Session,
                    efe_beta: None,
                }),
                ..f.spec.clone()
            };
            let mut cfg = drive_config(&f, shape, Mode::Shadow);
            cfg.regulator = om_drive::lane_regulator_policy(
                Mode::Shadow,
                2 * shape.max_running,
                om_drive::unit_weights().unwrap(),
            )
            .unwrap();
            let mut d = Driver::open(cfg, &spec, f.identity.clone()).unwrap();
            d.set_page_digest_check(true);
            for r in [
                request(1, looping(3, 5, 4), 24),
                request(2, looping(8, 7, 3), 30),
                request(3, prompt(5, 9), 20),
                request(4, looping(11, 3, 6), 28),
            ] {
                d.submit(r).unwrap();
            }
            while !d.core().is_idle() {
                let r = d.step().unwrap();
                assert!(d.failures().is_empty(), "a step failed: {:?}", d.failures());
                if let om_drive::StepKind::NoPlan(_) = r.kind {
                    panic!("stalled: {r:?}");
                }
            }
            let passes: u64 = d
                .lane_tables()
                .unwrap()
                .cost
                .values()
                .map(|c| c.passes)
                .sum();
            assert!(passes > 0, "{length:?}: the lane never drafted");
            let dir = Dir::new("kernels-verify");
            let rec = d.finish(&dir.file("run")).unwrap();
            let log = core_log(&rec);
            let of = |b: Band| named.iter().find(|(x, _)| *x == b).map(|(_, l)| l);
            let (mut verify, mut kept_two) = (0u64, 0u64);
            for e in log.entries() {
                let Entry::Step(s) = e else { continue };
                let step = s.body();
                let rows = step.input_tokens.len() as u32;
                let at = step.position_start;
                let Reported::Value(id) = step.band else {
                    panic!("a bound step names no band");
                };
                let band = bands
                    .iter()
                    .copied()
                    .find(|b| b.id() == id)
                    .expect("a band of the binding");
                let plain = Band::of(step.phase, rows, at + rows).unwrap();
                let ctx = format!("recurrent={recurrent} {length:?} at={at} rows={rows}");
                if band.phase() == Phase::Verify {
                    verify += 1;
                    assert_eq!(step.phase, Phase::Decode, "{ctx}");
                    match length {
                        DraftLength::Fixed(1) => {
                            assert_eq!(band, Band::of(Phase::Verify, 2, at + 2).unwrap(), "{ctx}")
                        }
                        _ => {
                            let (lo, hi) = band.rows().range();
                            assert!(lo >= 2 && hi <= 5 && hi >= rows, "{ctx} band={band}");
                        }
                    }
                } else {
                    assert_eq!(band, plain, "{ctx}");
                }
                if step.phase == Phase::Decode && rows == 2 {
                    kept_two += 1;
                    assert_eq!(band.phase(), Phase::Verify, "{ctx}");
                }
                let Reported::Value(list) = &step.kernels else {
                    panic!("a bound step names no kernels ({ctx})");
                };
                let got: Vec<(u16, u16)> =
                    list.iter().map(|k| (k.operation.0, k.variant.0)).collect();
                assert_eq!(Some(&got), of(band), "{ctx} band={band}");
            }
            assert_eq!(verify, passes, "recurrent={recurrent} {length:?}");
            if length == DraftLength::Fixed(1) {
                accepted += kept_two;
                rejected += passes - kept_two;
            }
            verify_run(&rec.dir, rec.digest, &spec, None).unwrap();
        }
    }
    assert!(
        accepted > 0 && rejected > 0,
        "accepted={accepted} rejected={rejected}"
    );
}

#[test]
fn hypercore_reuses_the_attached_bindings_across_requests_and_replays() {
    let mut f = Fixture::new(false);
    let s = Shape::small();
    let binding = reference_binding(&f, s);
    f.spec.kernels = Some(binding.clone());
    let mut d = Driver::open(
        drive_config(&f, s, Mode::Shadow),
        &f.spec,
        f.identity.clone(),
    )
    .unwrap();
    let watch = d.hypercore().watch();
    watch.track_routes();
    let mut previous = 0;
    for id in 1..=2 {
        d.submit(request(id, prompt(id as u32, 9), 24)).unwrap();
        run_checked(&mut d).unwrap();
        let snapshot = watch.read().unwrap();
        assert!(watch.history().contains(&snapshot));
        assert_eq!(snapshot.bound_operations, 2);
        assert_eq!(
            d.hypercore().bindings(snapshot.band),
            binding.get(snapshot.band.id())
        );
        let seen = d.hypercore().routes().map(|s| s.observations).sum::<u64>();
        assert!(seen > previous);
        previous = seen;
    }
    let dir = Dir::new("hypercore");
    let rec = d.finish(&dir.file("run")).unwrap();
    verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
}

#[test]
fn fused_observer_excludes_mixed_octaves_and_preserves_committed_tokens() {
    let f = Fixture::new(false);
    for (a, b, expect_route) in [(4, 8, false), (8, 8, true)] {
        let mut oracle = None;
        for enabled in [false, true] {
            let mut d = open_serial(
                &f,
                Shape {
                    prefix_cache: false,
                    ..Shape::small()
                },
                Mode::Shadow,
            );
            if !enabled {
                d.disable_observation_for_test();
            }
            d.submit(request(1, prompt(1, a), 6)).unwrap();
            d.submit(request(2, prompt(2, b), 6)).unwrap();
            run_checked(&mut d).unwrap();
            assert_eq!(
                d.hypercore().routes().any(|r| r.width == 2),
                enabled && expect_route
            );
            let tokens = d.take_produced();
            assert_eq!(tokens.len(), 12);
            assert_eq!(oracle.get_or_insert_with(|| tokens.clone()), &tokens);
        }
    }
}
