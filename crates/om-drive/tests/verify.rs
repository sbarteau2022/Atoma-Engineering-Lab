//! `verify_run`: fresh, then broken. Every byte flipped is a refusal that
//! names its file and a position.
//!
//! Provenance: written in this repository (first added in commit b9b5552,
//! 2026-12-13, "om-drive: the scheduler driver, with the regulator in shadow
//! and one set of four logs").

mod common;
use common::*;
use om_drive::run::{
    RunManifest, FILE_CORE, FILE_DECISIONS, FILE_FORWARD, FILE_INPUTS, FILE_MANIFEST,
    FILE_REGULATOR,
};
use om_drive::verify_run;
use om_ir::harness::Digest32;
use om_ir::regulator::Mode;
use std::fs;

const FILES: [&str; 6] = [
    FILE_INPUTS,
    FILE_DECISIONS,
    FILE_CORE,
    FILE_REGULATOR,
    FILE_FORWARD,
    FILE_MANIFEST,
];

/// A small run: five requests of the workload on a pool that still evicts.
fn small(f: &Fixture, mode: Mode, name: &str) -> Run {
    let reqs: Vec<_> = workload()
        .into_iter()
        .filter(|r| matches!(r.id, 1 | 2 | 3 | 5 | 8))
        .collect();
    let mut s = Shape::small();
    s.pages = 16;
    run_requests(f, s, mode, name, reqs)
}

#[test]
fn a_fresh_run_verifies_and_says_what_it_checked() {
    let f = Fixture::new(false);
    let run = small(&f, Mode::Shadow, "v-fresh");
    let v = verify_run(&run.record.dir, run.record.digest, &f.spec).unwrap();
    assert_eq!(v.manifest, run.record.manifest);
    assert_eq!(v.plans_rerun as u64, run.steps);
    assert_eq!(v.plans_failed_as_logged, 0);
    assert_eq!(v.inputs as u64, run.record.manifest.counts.inputs);
    // The manifest round-trips and is hashed.
    let bytes = fs::read(run.record.dir.join(FILE_MANIFEST)).unwrap();
    assert_eq!(bytes.len(), om_drive::run::MANIFEST_LEN);
    assert_eq!(RunManifest::decode(&bytes).unwrap(), run.record.manifest);
    assert_eq!(run.record.manifest.encode(), bytes);
    assert_eq!(&bytes[..21], b"om-drive-run-manifest");
    assert_eq!(
        &bytes[21..23],
        &om_drive::run::MANIFEST_VERSION.to_le_bytes()
    );
    // Wrong digest held: refused, naming the manifest.
    let e = verify_run(&run.record.dir, Digest32([7; 32]), &f.spec)
        .unwrap_err()
        .to_string();
    assert!(e.contains(FILE_MANIFEST) && e.contains("offset="), "{e}");
}

fn names_file_and_position(e: &str, file: &str) -> bool {
    e.contains(file)
        && [
            "offset=",
            "receipt=",
            "frame=",
            "position",
            "index=",
            "seq=",
            "step_index=",
        ]
        .iter()
        .any(|k| e.contains(k))
}

/// Flips one bit of every `stride`-th byte of every file, one at a time, and
/// requires verification to fail naming that file and a position. Returns
/// how many flips were tried per file.
fn sweep(f: &Fixture, run: &Run, stride: usize) -> Vec<(String, usize)> {
    let scratch = Dir::new("v-sweep");
    let work = scratch.file("run");
    fs::create_dir_all(&work).unwrap();
    for name in FILES {
        fs::copy(run.record.dir.join(name), work.join(name)).unwrap();
    }
    let mut tried = Vec::new();
    for name in FILES {
        let path = work.join(name);
        let original = fs::read(&path).unwrap();
        let mut n = 0;
        let mut bad: Vec<String> = Vec::new();
        let mut at = 0;
        while at < original.len() {
            let mut flipped = original.clone();
            flipped[at] ^= 1 << (at % 8);
            fs::write(&path, &flipped).unwrap();
            match verify_run(&work, run.record.digest, &f.spec) {
                Ok(_) => bad.push(format!("{name}@{at}: verified a flipped bit")),
                Err(e) => {
                    let e = e.to_string();
                    if !names_file_and_position(&e, name) {
                        bad.push(format!("{name}@{at}: {e}"));
                    }
                }
            }
            n += 1;
            at += stride;
        }
        fs::write(&path, &original).unwrap();
        assert!(
            bad.is_empty(),
            "{} failures, first: {:?}",
            bad.len(),
            &bad[..bad.len().min(3)]
        );
        tried.push((name.to_string(), n));
    }
    // Restored, it verifies again.
    verify_run(&work, run.record.digest, &f.spec).unwrap();
    tried
}

#[test]
fn every_seventh_byte_flipped_in_every_file_is_refused_naming_file_and_position() {
    let f = Fixture::new(false);
    let run = small(&f, Mode::Shadow, "v-flip7");
    println!(
        "file sizes (inputs, decisions, core, regulator, manifest): {:?}",
        run.record.bytes
    );
    let tried = sweep(&f, &run, 7);
    println!("single-bit flips refused, per file: {tried:?}");
    let total: usize = tried.iter().map(|t| t.1).sum();
    assert!(total as u64 >= run.record.bytes.iter().sum::<u64>() / 7);
}

#[test]
fn a_denser_sample_of_a_second_run_with_acting_and_recurrent_state() {
    let f = Fixture::new(true);
    let run = small(&f, Mode::Acting, "v-flip-hgdn");
    let tried = sweep(&f, &run, 31);
    println!("single-bit flips refused (recurrent, acting), per file: {tried:?}");
}

#[test]
fn swapping_two_heads_in_the_manifest_is_refused() {
    let f = Fixture::new(false);
    let run = small(&f, Mode::Shadow, "v-swap");
    let scratch = Dir::new("v-swap-work");
    let work = scratch.file("run");
    fs::create_dir_all(&work).unwrap();
    for name in FILES {
        fs::copy(run.record.dir.join(name), work.join(name)).unwrap();
    }
    let path = work.join(FILE_MANIFEST);
    let original = fs::read(&path).unwrap();
    // Heads sit at 23.., 32 bytes each: input, decision, core, regulator.
    let head = |i: usize| 23 + 32 * i;
    for (a, b) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
        // As a raw byte swap: the manifest's own digest no longer matches.
        let mut swapped = original.clone();
        for k in 0..32 {
            swapped.swap(head(a) + k, head(b) + k);
        }
        fs::write(&path, &swapped).unwrap();
        let e = verify_run(&work, run.record.digest, &f.spec)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(FILE_MANIFEST) && e.contains("own digest"),
            "{a}<->{b}: {e}"
        );

        // As a forger who recomputes the manifest's digest and tells the
        // verifier the new one: the logs refuse the heads.
        let mut m = RunManifest::decode(&original).unwrap();
        let mut heads = [
            m.heads.input,
            m.heads.decision,
            m.heads.core,
            m.heads.regulator,
        ];
        heads.swap(a, b);
        m.heads.input = heads[0];
        m.heads.decision = heads[1];
        m.heads.core = heads[2];
        m.heads.regulator = heads[3];
        fs::write(&path, m.encode()).unwrap();
        let e = verify_run(&work, m.digest(), &f.spec)
            .unwrap_err()
            .to_string();
        let first = [FILE_INPUTS, FILE_DECISIONS, FILE_CORE, FILE_REGULATOR][a.min(b)];
        assert!(e.contains(first), "{a}<->{b}: expected {first}: {e}");
    }
    fs::write(&path, &original).unwrap();
    verify_run(&work, run.record.digest, &f.spec).unwrap();
}

#[test]
fn the_other_manifest_fields_are_checked_against_the_logs() {
    let f = Fixture::new(false);
    let run = small(&f, Mode::Shadow, "v-fields");
    let scratch = Dir::new("v-fields-work");
    let work = scratch.file("run");
    fs::create_dir_all(&work).unwrap();
    for name in FILES {
        fs::copy(run.record.dir.join(name), work.join(name)).unwrap();
    }
    let good = run.record.manifest;
    let try_with = |m: RunManifest| {
        fs::write(work.join(FILE_MANIFEST), m.encode()).unwrap();
        verify_run(&work, m.digest(), &f.spec)
            .unwrap_err()
            .to_string()
    };
    let mut m = good;
    m.identity = Digest32([9; 32]);
    assert!(try_with(m).contains("identity"));
    let mut m = good;
    m.sched_policy = Digest32([9; 32]);
    assert!(try_with(m).contains("scheduler policy"));
    let mut m = good;
    m.regulator_policy = Digest32([9; 32]);
    assert!(try_with(m).contains("regulator policy"));
    let mut m = good;
    m.regulator_mode = Mode::Acting;
    assert!(try_with(m).contains("mode"));
    let mut m = good;
    m.counts.decisions += 1;
    assert!(try_with(m).contains("counts"));
}

#[test]
fn the_tick_length_is_bound_by_the_replay_when_a_deadline_makes_it_matter() {
    let f = Fixture::new(false);
    let mut d = open(&f, Shape::small(), Mode::Shadow);
    let mut r = request(1, prompt(1, 9), 6);
    r.deadline = Some(40);
    d.submit(r).unwrap();
    d.submit(request(2, prompt(2, 5), 3)).unwrap();
    run_checked(&mut d).unwrap();
    let dir = Dir::new("v-tick");
    let rec = d.finish(&dir.file("run")).unwrap();
    verify_run(&rec.dir, rec.digest, &f.spec).unwrap();
    // The core log holds (40 - 0) * 10 ms for request 1.
    let l = read_logs(&rec);
    let budgets: Vec<u32> = l
        .core
        .entries()
        .iter()
        .filter_map(|e| match e {
            om_core::Entry::Request(r) => Some(r.body().time_budget_ms),
            _ => None,
        })
        .collect();
    assert!(budgets.contains(&400), "{budgets:?}");
    assert!(
        budgets.contains(&u32::MAX),
        "no deadline is u32::MAX: {budgets:?}"
    );
    let mut m = rec.manifest;
    m.ms_per_tick = 11;
    fs::write(rec.dir.join(FILE_MANIFEST), m.encode()).unwrap();
    let e = verify_run(&rec.dir, m.digest(), &f.spec)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains(FILE_CORE) && e.contains("does not reproduce"),
        "{e}"
    );
}
