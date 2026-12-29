//! Provenance: written in this repository (first added in commit b9b5552,
//! 2026-12-13, "om-drive: the scheduler driver, with the regulator in shadow
//! and one set of four logs").

mod common;
use common::*;
use om_regulator::ir::regulator::Mode;

#[test]
fn smoke_dense() {
    let f = Fixture::new(false);
    let mut d = open(&f, Shape::small(), Mode::Shadow);
    d.submit(request(1, prompt(1, 10), 5)).unwrap();
    d.submit(request(2, prompt(2, 6), 4)).unwrap();
    run_checked(&mut d).unwrap();
    let ended = d.take_ended();
    println!("{ended:?}");
    println!("{:?}", d.stats());
    assert_eq!(ended.len(), 2);
}

#[test]
fn smoke_hgdn() {
    let f = Fixture::new(true);
    let mut d = open(&f, Shape::small(), Mode::Shadow);
    d.submit(request(1, prompt(1, 10), 5)).unwrap();
    d.submit(request(2, prompt(2, 6), 4)).unwrap();
    run_checked(&mut d).unwrap();
    let ended = d.take_ended();
    println!("{ended:?}");
    assert_eq!(ended.len(), 2);
}

#[test]
fn workload_runs_and_verifies() {
    let f = Fixture::new(false);
    let mut shape = Shape::small();
    shape.pages = 20;
    for mode in [Mode::Off, Mode::Shadow, Mode::Acting] {
        let run = run_workload(&f, shape, mode, "wl");
        println!(
            "{mode:?}: steps={} stats={:?} drive={:?} reg={} bytes={:?}",
            run.steps, run.stats, run.drive, run.regulator_receipts, run.record.bytes
        );
        let v = om_drive::verify_run(&run.record.dir, run.record.digest, &f.spec, None).unwrap();
        println!("{v:?}");
    }
}

#[test]
fn a_scheduler_of_another_vocabulary_than_the_engine_s_is_refused() {
    let f = common::Fixture::new(false);
    let mut cfg = common::drive_config(&f, common::Shape::small(), Mode::Shadow);
    cfg.sched.vocab_size += 1;
    let e = om_drive::Driver::open(cfg, &f.spec, f.identity.clone())
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("different vocabulary sizes"), "{e}");
}
