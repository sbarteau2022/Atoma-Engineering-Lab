//! `verify_run`: fresh, then broken. Every byte flipped is a refusal that
//! names its file and a position.
//!
//! Provenance: written in this repository (first added in commit b9b5552,
//! 2026-12-13, "om-drive: the scheduler driver, with the regulator in shadow
//! and one set of four logs").

mod common;
use common::*;
use om_drive::record::{ForwardLog, ForwardRecord, MAX_REQUEST_ID};
use om_drive::run::{
    verify_run_with, ForwardEnv, RunManifest, FILE_CORE, FILE_DECISIONS, FILE_FORWARD, FILE_INPUTS,
    FILE_MANIFEST, FILE_REGULATOR,
};
use om_drive::verify_run;
use om_ir::digest::Digest32;
use om_ir::error::OmError;
use om_ir::HoleId;
use om_regulator::ir::regulator::Mode;
use om_sched::log::{DecisionLog, InputBody, InputLog};
use om_sched::record::{Decision, InputEvent};
use std::fs;
use std::path::Path;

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
    let v = verify_run(&run.record.dir, run.record.digest, &f.spec, None).unwrap();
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
    let e = verify_run(&run.record.dir, Digest32([7; 32]), &f.spec, None)
        .unwrap_err()
        .to_string();
    assert!(e.contains(FILE_MANIFEST) && e.contains("offset="), "{e}");
}

/// A run made by the build at 2cf26053, before states were digested by leaves
/// and before a run recorded its activation (manifest version 2)
/// (`small` over `Fixture::new(true)`, copied file for file). It must verify
/// for as long as version 1 is read: the replay digests its states as the run
/// did. The same requests run today give the same steps but for the state
/// digests, so the two logs are never compared as if they were one version.
#[test]
fn a_run_recorded_with_version_1_state_digests_still_verifies() {
    let f = Fixture::new(true);
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/run-core-log-v1");
    let mut held = [0u8; 32];
    let hex = "f61d89cd76f4782e0633f2d9e6db2624ab291ac289ca635f68b4718b37ff19a2";
    for (i, b) in held.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
    }
    // The forward log records what the build links. That build linked no MLX,
    // so it had no accelerator probe; a build with one replays it as that one.
    let mut env = ForwardEnv::shipped().unwrap();
    env.accelerator = Err(OmError::hole(HoleId::Accel01));
    let v = verify_run_with(&dir, Digest32(held), &f.spec, &env).unwrap();
    assert_eq!((v.manifest.version, v.manifest.activation), (2, None));
    // A server states what it runs under; the run is too old to have said.
    match (
        om_engine_sys::describe_accelerator(),
        verify_run(&dir, Digest32(held), &f.spec, Some(&[])),
    ) {
        (Err(OmError::Hole { .. }), got) => assert_eq!(got.unwrap().manifest, v.manifest),
        // Past the activation, and refused at the forward log of another build.
        (_, got) => {
            let e = got.unwrap_err().to_string();
            assert!(e.contains("hole does not reproduce"), "{e}");
        }
    }
    let core = |dir: &std::path::Path, head| {
        let bytes = fs::read(dir.join(FILE_CORE)).unwrap();
        let log = om_core::CoreLog::decode_verified(&bytes, head).unwrap();
        assert_eq!(log.encode().unwrap(), bytes);
        (bytes[11], log)
    };
    let (version, old) = core(&dir, v.manifest.heads.core);
    assert_eq!((version, old.states()), (1, om_core::StateScheme::Whole));

    let run = small(&f, Mode::Shadow, "v-again");
    let (version, new) = core(&run.record.dir, run.record.manifest.heads.core);
    assert_eq!((version, new.states()), (3, om_core::StateScheme::Added));
    let states = |log: &om_core::CoreLog| -> Vec<_> {
        let steps = log.entries().iter().filter_map(|e| match e {
            om_core::Entry::Step(s) => Some(s.body().state_after.clone()),
            om_core::Entry::Request(_) => None,
        });
        steps.collect()
    };
    let (a, b) = (states(&old), states(&new));
    assert_eq!(a.len(), b.len());
    assert!(!a.is_empty() && a.iter().zip(&b).all(|(x, y)| x != y));
    let e = om_core::replay::compare(&old, &new)
        .unwrap_err()
        .to_string();
    assert!(e.contains("digest their states differently"), "{e}");

    // The version byte alone, changed to the other known version: refused.
    let mut forged = fs::read(dir.join(FILE_CORE)).unwrap();
    forged[11] = 2;
    assert!(om_core::CoreLog::decode_verified(&forged, v.manifest.heads.core).is_err());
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
    let copy = |folder: &str| {
        let work = scratch.file(folder);
        fs::create_dir_all(&work).unwrap();
        for name in FILES {
            fs::copy(run.record.dir.join(name), work.join(name)).unwrap();
        }
        work
    };
    // One copy of the run a thread, every `threads`-th flip each.
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let copies: Vec<_> = (0..threads).map(|t| copy(&format!("run{t}"))).collect();
    let (digest, spec) = (run.record.digest, &f.spec);
    let mut tried = Vec::new();
    for name in FILES {
        let original = fs::read(run.record.dir.join(name)).unwrap();
        let flips: Vec<usize> = (0..original.len()).step_by(stride).collect();
        let bad: Vec<String> = std::thread::scope(|scope| {
            let handles: Vec<_> = copies
                .iter()
                .enumerate()
                .map(|(t, work)| {
                    let (original, flips) = (&original, &flips);
                    scope.spawn(move || {
                        let path = work.join(name);
                        let mut bad = Vec::new();
                        for &at in flips.iter().skip(t).step_by(threads) {
                            let mut flipped = original.clone();
                            flipped[at] ^= 1 << (at % 8);
                            fs::write(&path, &flipped).unwrap();
                            match verify_run(work, digest, spec, None) {
                                Ok(_) => bad.push(format!("{name}@{at}: verified a flipped bit")),
                                Err(e) => {
                                    let e = e.to_string();
                                    if !names_file_and_position(&e, name) {
                                        bad.push(format!("{name}@{at}: {e}"));
                                    }
                                }
                            }
                        }
                        fs::write(&path, original).unwrap();
                        bad
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("a flip panicked"))
                .collect()
        });
        assert!(
            bad.is_empty(),
            "{} failures, first: {:?}",
            bad.len(),
            &bad[..bad.len().min(3)]
        );
        tried.push((name.to_string(), flips.len()));
    }
    // Restored, it verifies again.
    for work in &copies {
        verify_run(work, digest, spec, None).unwrap();
    }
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
        let e = verify_run(&work, run.record.digest, &f.spec, None)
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
        let e = verify_run(&work, m.digest(), &f.spec, None)
            .unwrap_err()
            .to_string();
        let first = [FILE_INPUTS, FILE_DECISIONS, FILE_CORE, FILE_REGULATOR][a.min(b)];
        assert!(e.contains(first), "{a}<->{b}: expected {first}: {e}");
    }
    fs::write(&path, &original).unwrap();
    verify_run(&work, run.record.digest, &f.spec, None).unwrap();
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
        verify_run(&work, m.digest(), &f.spec, None)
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
    verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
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
    let e = verify_run(&rec.dir, m.digest(), &f.spec, None)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains(FILE_CORE) && e.contains("does not reproduce"),
        "{e}"
    );
}

/// The core log of `run`, whose requests were each admitted once, made again
/// through the log's own calls, with `edit` applied to each step first and
/// `edit_end` to each request's end. Every digest and link after an edit is
/// recomputed, as a forger would.
fn relog(
    logs: &Logs,
    prompts: &[om_sched::types::Request],
    mut edit: impl FnMut(usize, &mut om_core::StepDraft),
    mut edit_end: impl FnMut(&mut om_core::RequestClose),
) -> om_core::CoreLog {
    let mut out = om_core::CoreLog::with_states(logs.core.identity(), logs.core.states());
    let mut n = 0;
    for (at, e) in logs.core.entries().iter().enumerate() {
        match e {
            om_core::Entry::Step(s) => {
                let b = s.body().clone();
                if b.step_index == 0 {
                    let end = logs.core.entries().iter().find_map(|e| match e {
                        om_core::Entry::Request(r) if r.body().request_id == b.request_id => {
                            Some(r.body())
                        }
                        _ => None,
                    });
                    let end = end.expect("it ended");
                    let asked = prompts.iter().find(|r| r.id == b.request_id).unwrap();
                    out.begin(om_core::RequestOpen {
                        request_id: b.request_id,
                        prompt: asked.prompt.clone(),
                        sampling: b.sampling,
                        token_budget: end.token_budget,
                        time_budget_ms: end.time_budget_ms,
                        pages_restored: end.pages_restored.clone(),
                        snapshots_restored: end.snapshots_restored.clone(),
                    })
                    .unwrap();
                }
                let mut d = om_core::StepDraft {
                    phase: b.phase,
                    position_start: b.position_start,
                    input_tokens: b.input_tokens,
                    outputs: b.outputs,
                    plan_id: b.plan_id,
                    engine_receipt: b.engine_receipt,
                    band: b.band,
                    launches: b.launches,
                    weight_bytes_read: b.weight_bytes_read,
                    pages_read: b.pages_read,
                    pages_appended: b.pages_appended,
                    state_after: b.state_after,
                    logits: b.logits,
                    store_calls: b.store_calls,
                    compiles: b.compiles,
                    graph_builds: b.graph_builds,
                    refusal: b.refusal,
                };
                edit(n, &mut d);
                n += 1;
                out.record_step(b.request_id, d, s.measured().clone())
                    .unwrap();
            }
            om_core::Entry::Request(r) => {
                let b = r.body();
                let mut close = om_core::RequestClose {
                    stop: b.stop,
                    pages_published: b.pages_published.clone(),
                    snapshots_published: b.snapshots_published.clone(),
                    kv_bytes_read: b.kv_bytes_read.clone(),
                    state_at_end: b.state_at_end,
                    page_at_end: b.page_at_end,
                };
                edit_end(&mut close);
                out.finish(b.request_id, close, r.measured().clone())
                    .unwrap_or_else(|e| panic!("entry {at}: {e}"));
            }
        }
    }
    out
}

/// Packets S-7a and STATE-ADD: the state's digests are computed off the
/// step's path, and a record holding another digest is still refused: of what
/// a step added, of a whole state, of the state a request ended with. The
/// forger has the whole log's chain, the manifest and its digest recomputed,
/// so only the replay can tell.
#[test]
fn a_planted_state_digest_is_refused_by_the_replay_at_every_step_and_end() {
    use om_core::ir::{Reported, StateProof};
    let f = Fixture::new(true);
    let reqs: Vec<_> = workload()
        .into_iter()
        .filter(|r| matches!(r.id, 2 | 8))
        .collect();
    let mut s = Shape::small();
    s.pages = 24;
    let run = run_requests(&f, s, Mode::Shadow, "v-state", reqs.clone());
    verify_run(&run.record.dir, run.record.digest, &f.spec, None).unwrap();
    let logs = read_logs(&run.record);
    let core = fs::read(run.record.dir.join(FILE_CORE)).unwrap();
    assert_eq!(
        relog(&logs, &reqs, |_, _| (), |_| ()).encode().unwrap(),
        core,
        "unedited, the log made again is the log of the run"
    );
    let refused = |forged: om_core::CoreLog, field: &str, at: &str| {
        let scratch = Dir::new("v-state-forged");
        let dir = scratch.file("run");
        fs::create_dir(&dir).unwrap();
        for name in FILES {
            fs::copy(run.record.dir.join(name), dir.join(name)).unwrap();
        }
        fs::write(dir.join(FILE_CORE), forged.encode().unwrap()).unwrap();
        let mut manifest = run.record.manifest;
        manifest.heads.core = forged.head();
        fs::write(dir.join(FILE_MANIFEST), manifest.encode()).unwrap();
        let e = verify_run(&dir, manifest.digest(), &f.spec, None)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("the core log does not reproduce") && e.contains(FILE_CORE),
            "{at}: {e}"
        );
        assert!(e.contains(field), "{at}: {e}");
    };
    // What the run recorded: a step of one token what it added, any other the
    // whole state. By step, which request it is of.
    let mut steps = Vec::new();
    for e in logs.core.entries() {
        let om_core::Entry::Step(s) = e else { continue };
        let b = s.body();
        let added = match b.state_after {
            Reported::Value(Some(StateProof::Added(_))) => true,
            Reported::Value(Some(StateProof::Whole(_))) => false,
            ref other => panic!("a step without its state's digest: {other:?}"),
        };
        assert_eq!(added, b.input_tokens.len() == 1, "{b:?}");
        steps.push((b.request_id, added));
    }
    assert!(steps.iter().any(|s| s.1) && steps.iter().any(|s| !s.1));
    for (at, (request, added)) in steps.iter().enumerate() {
        let last = steps.iter().rposition(|s| s.0 == *request) == Some(at);
        let mut hit = false;
        let edit = |n, d: &mut om_core::StepDraft| {
            if n == at {
                match &mut d.state_after {
                    Reported::Value(Some(StateProof::Whole(d) | StateProof::Added(d))) => {
                        d.0[0] ^= 1;
                    }
                    other => panic!("{other:?}"),
                }
                hit = true;
            }
        };
        // A whole state at the end is stated twice, and the forger edits both.
        let twice = |c: &mut om_core::RequestClose| {
            if last && !added {
                c.state_at_end = None;
            }
        };
        let forged = relog(&logs, &reqs, edit, twice);
        assert!(hit);
        refused(forged, "state_after", &format!("step {at}"));
    }
    // The page each step wrote last: by the row it added, or whole.
    let mut by_row = 0;
    for at in 0..steps.len() {
        let edit = |n, d: &mut om_core::StepDraft| {
            if n == at {
                let row = d.position_start % 4;
                by_row += u32::from(d.input_tokens.len() == 1 && (1..3).contains(&row));
                d.pages_appended.last_mut().unwrap().digest.0[0] ^= 1;
            }
        };
        let forged = relog(&logs, &reqs, edit, |_| ());
        refused(forged, "pages_appended", &format!("step {at}"));
    }
    assert!(by_row > 0 && by_row < steps.len() as u32);
    // The page each request ended in, where its last step proves a row.
    let mut pages = 0;
    for request in &reqs {
        let mut hit = false;
        let forged = relog(
            &logs,
            &reqs,
            |_, _| (),
            |c| {
                // The close names no request; its tokens tell them apart.
                if let Some(p) = c.page_at_end.as_mut().filter(|_| {
                    logs.core.entries().iter().any(|e| {
                        matches!(e, om_core::Entry::Request(r)
                            if r.body().request_id == request.id
                                && r.body().state_at_end == c.state_at_end)
                    })
                }) {
                    p.0[0] ^= 1;
                    hit = true;
                }
            },
        );
        if hit {
            pages += 1;
            refused(forged, "page_at_end", "end");
        }
    }
    assert!(pages > 0, "a request that ends in the middle of a page");
    // The state each request ended with, its steps untouched.
    let ends = logs.core.entries().iter().filter_map(|e| match e {
        om_core::Entry::Request(r) => Some(r.body().state_at_end),
        om_core::Entry::Step(_) => None,
    });
    let ends: Vec<_> = ends.map(|e| e.expect("a state at the end")).collect();
    assert_eq!(ends.len(), reqs.len());
    for end in ends {
        let forged = relog(
            &logs,
            &reqs,
            |_, _| (),
            |c| {
                if c.state_at_end == Some(end) {
                    c.state_at_end.as_mut().unwrap().0[0] ^= 1;
                }
            },
        );
        refused(forged, "state_at_end", "end");
    }
}

/// A record made where the accelerator probe answers otherwise is refused as
/// that, with what each build saw, and not only as a record that differs.
#[test]
fn a_record_of_another_machine_is_refused_as_that() {
    let f = Fixture::new(false);
    let mut there = ForwardEnv::shipped().unwrap();
    there.accelerator = match om_engine_sys::describe_accelerator() {
        Ok(_) => Err(OmError::hole(HoleId::Accel01)),
        Err(_) => Ok(None),
    };
    let dir = Dir::new("verify-other-machine");
    let run = om_drive::run::run_with_env(
        drive_config(&f, Shape::small(), Mode::Shadow),
        &f.spec,
        f.identity.clone(),
        vec![request(1, prompt(1, 12), 4)],
        &there,
        &dir.file("run"),
    )
    .unwrap();
    let e = verify_run(&run.record.dir, run.record.digest, &f.spec, None)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("recorded by another build or machine")
            && e.contains("logged=")
            && e.contains("replayed="),
        "{e}"
    );
}

/// A log's bytes made again over `bodies`, every number and link recomputed, as
/// a forger would; the head with them.
fn rechain<B: om_sched::log::Body>(header: Vec<u8>, bodies: Vec<B>) -> (Vec<u8>, Digest32) {
    let (mut bytes, mut head) = (header, Digest32::ZERO);
    for (n, mut body) in bodies.into_iter().enumerate() {
        body.link(n as u64, head);
        let encoded = body.encode();
        head = om_sched::log::sha256(&encoded);
        bytes.extend_from_slice(&u32::try_from(encoded.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(&encoded);
        bytes.extend_from_slice(&head.0);
    }
    (bytes, head)
}

/// Writes the run's decision log with `edit` applied to its bodies, and the
/// manifest that binds it.
fn redecide(
    dir: &Path,
    m: &mut RunManifest,
    edit: impl FnOnce(&mut Vec<om_sched::log::DecisionBody>),
) {
    let path = dir.join(FILE_DECISIONS);
    let log = DecisionLog::decode_verified(&fs::read(&path).unwrap(), m.heads.decision).unwrap();
    let mut bodies: Vec<_> = log.receipts().iter().map(|r| r.body().clone()).collect();
    edit(&mut bodies);
    m.counts.decisions = bodies.len() as u64;
    let (bytes, head) = rechain(DecisionLog::encode_header(), bodies);
    m.heads.decision = head;
    fs::write(path, bytes).unwrap();
}

/// A decision log made by hand may state a plan of no rows, whose cost is not
/// divided by them; and drafts granted to a step that was then not planned are
/// not the next step's.
#[test]
fn row_costs_reads_the_plans_the_decisions_state() {
    let f = Fixture::new(false);
    let run = small(&f, Mode::Shadow, "verify-rows");
    let dir = &run.record.dir;
    let costs = om_drive::run::row_costs(dir, &run.record.manifest).unwrap();
    let decisions = fs::read(dir.join(FILE_DECISIONS)).unwrap();

    let mut manifest = run.record.manifest;
    redecide(dir, &mut manifest, |bodies| {
        let at = bodies
            .iter()
            .position(|b| matches!(b.decision, Decision::Planned { .. }))
            .unwrap();
        let mut drafted = bodies[at].clone();
        drafted.decision = Decision::Drafted { seq: 1, drafts: 7 };
        let mut unplanned = drafted.clone();
        unplanned.decision = Decision::NoPlan {
            reason: om_sched::record::NoPlanReason::Idle,
        };
        bodies.splice(at..at, [drafted, unplanned]);
    });
    assert_eq!(om_drive::run::row_costs(dir, &manifest).unwrap(), costs);

    fs::write(dir.join(FILE_DECISIONS), decisions).unwrap();
    let mut manifest = run.record.manifest;
    redecide(dir, &mut manifest, |bodies| {
        for b in bodies {
            if let Decision::Planned { entries, .. } = &mut b.decision {
                entries.clear();
            }
        }
    });
    let e = om_drive::run::row_costs(dir, &manifest)
        .unwrap_err()
        .to_string();
    assert!(e.contains("a plan of no rows"), "{e}");
}

/// A serial run and its input events, to forge.
fn serial_run(f: &Fixture, name: &str) -> (om_drive::RunRecord, Dir, Vec<InputEvent>) {
    let mut d = open_serial(f, Shape::small(), Mode::Shadow);
    for id in [1, 2] {
        d.submit(request(id, prompt(id as u32, 9), 4)).unwrap();
    }
    run_checked(&mut d).unwrap();
    let dir = Dir::new(name);
    let record = d.finish(&dir.file("run")).unwrap();
    let events = read_logs(&record)
        .inputs
        .receipts()
        .iter()
        .map(|r| r.body().event.clone())
        .collect();
    (record, dir, events)
}

/// Writes `events` as the run's input log, under the run's own policy.
fn reinput(run: &om_drive::RunRecord, m: &mut RunManifest, events: &[InputEvent]) {
    let policy = m.sched_policy;
    let bodies: Vec<_> = events
        .iter()
        .map(|event| InputBody {
            seq: 0,
            prev: Digest32::ZERO,
            policy,
            event: event.clone(),
        })
        .collect();
    m.counts.inputs = bodies.len() as u64;
    let (bytes, head) = rechain(InputLog::encode_header(), bodies);
    m.heads.input = head;
    fs::write(run.dir.join(FILE_INPUTS), bytes).unwrap();
}

/// The first step result that sampled a token.
fn sampled(events: &mut [InputEvent]) -> &mut om_sched::abi::StepResult {
    events
        .iter_mut()
        .find_map(|e| match e {
            InputEvent::StepResult(r) if !r.tokens.is_empty() => Some(r),
            _ => None,
        })
        .unwrap()
}

/// An input log forged whole, chain and manifest with it: only the replay can
/// tell, and each forgery is refused as what it is.
#[test]
fn a_forged_input_log_is_refused_by_what_was_forged() {
    type Edit = fn(&mut Vec<InputEvent>);
    let table: [(&str, Edit); 8] = [
        ("oldest_in_flight=Some(", |e| sampled(e).plan_id += 100),
        ("is not the logged one", |e| sampled(e).status += 1),
        ("is not the logged one", |e| {
            sampled(e).seqs[0].seq_id += 100
        }),
        ("is not the logged one", |e| sampled(e).tokens[0] ^= 1),
        ("is not the logged one", |e| {
            sampled(e).receipt_sha256[0] ^= 1
        }),
        ("a second Open", |e| e.insert(1, e[0].clone())),
        ("plan_id=999, oldest_in_flight=Some(", |e| {
            let at = e
                .iter()
                .position(|x| matches!(x, InputEvent::StepResult(_)))
                .unwrap();
            let (plan_id, status) = (999, 1);
            e.insert(at, InputEvent::StepFailed { plan_id, status });
        }),
        ("result was never logged", |e| {
            let at = e
                .iter()
                .rposition(|x| matches!(x, InputEvent::StepResult(_)))
                .unwrap();
            e.truncate(at);
        }),
    ];
    let f = Fixture::new(false);
    let (run, _dir, events) = serial_run(&f, "v-forged");
    let mut m = run.manifest;
    reinput(&run, &mut m, &events);
    assert_eq!(m, run.manifest, "unedited, the log is the run's");
    for (n, (want, edit)) in table.iter().enumerate() {
        let mut forged = events.clone();
        edit(&mut forged);
        let mut m = run.manifest;
        reinput(&run, &mut m, &forged);
        fs::write(run.dir.join(FILE_MANIFEST), m.encode()).unwrap();
        let e = verify_run(&run.dir, m.digest(), &f.spec, None)
            .unwrap_err()
            .to_string();
        assert!(e.contains(want), "row {n}: {e}");
    }
}

/// Inputs and decisions cut after a step, consistent with each other, leave a
/// regulator log that holds more than the replay makes.
#[test]
fn a_regulator_log_longer_than_the_replay_is_refused_as_that() {
    let f = Fixture::new(false);
    let (run, _dir, mut events) = serial_run(&f, "v-regulator");
    let at = events
        .iter()
        .position(|e| matches!(e, InputEvent::StepResult(_)))
        .unwrap();
    events.truncate(at + 1);
    let mut m = run.manifest;
    reinput(&run, &mut m, &events);
    redecide(&run.dir, &mut m, |bodies| {
        bodies.retain(|b| b.input <= at as u64)
    });
    fs::write(run.dir.join(FILE_MANIFEST), m.encode()).unwrap();
    let e = verify_run(&run.dir, m.digest(), &f.spec, None)
        .unwrap_err()
        .to_string();
    assert!(e.contains("receipts the replay did not make"), "{e}");
}

/// A forward record moved to another step is refused as that, its plan and its
/// sequence each on their own.
#[test]
fn a_forward_record_of_another_step_is_refused_as_that() {
    let f = Fixture::new(false);
    let run = small(&f, Mode::Shadow, "v-step");
    let path = run.record.dir.join(FILE_FORWARD);
    let log =
        ForwardLog::decode_verified(&fs::read(&path).unwrap(), run.record.manifest.heads.forward)
            .unwrap();
    type Edit = fn(&mut ForwardRecord);
    let table: [Edit; 2] = [|r| r.plan_id += 100, |r| r.seq_id += 100];
    for edit in table {
        let mut records = log.records();
        edit(&mut records[0]);
        let forged = ForwardLog::from_records(log.mode(), records).unwrap();
        fs::write(&path, forged.encode()).unwrap();
        let mut m = run.record.manifest;
        m.heads.forward = forged.head();
        fs::write(run.record.dir.join(FILE_MANIFEST), m.encode()).unwrap();
        let e = verify_run(&run.record.dir, m.digest(), &f.spec, None)
            .unwrap_err()
            .to_string();
        assert!(e.contains("is for another step"), "{e}");
    }
}

/// What a run directory holds or lacks beside its logs: a closed run with its
/// journal still there is closed, and seeds that cannot be read are not absent
/// seeds. And a run of a request id past the limit is not made.
#[test]
fn what_stands_beside_the_logs_is_not_taken_for_something_else() {
    let f = Fixture::new(false);
    let run = small(&f, Mode::Shadow, "v-beside");
    let dir = &run.record.dir;
    fs::write(dir.join(om_drive::journal::FILE_CHECKPOINTS), b"left").unwrap();
    let e = om_drive::run::verify_unclosed(dir, &f.spec, None)
        .unwrap_err()
        .to_string();
    assert!(e.contains("the run closed"), "{e}");

    fs::create_dir(dir.join(om_drive::run::FILE_WIDTH_SEEDS)).unwrap();
    let e = verify_run(dir, run.record.digest, &f.spec, None)
        .unwrap_err()
        .to_string();
    assert!(e.contains("cannot read the file"), "{e}");

    for (id, taken) in [(MAX_REQUEST_ID, true), (MAX_REQUEST_ID + 1, false)] {
        let scratch = Dir::new("v-id");
        let out = om_drive::run::run_with_env(
            drive_config(&f, Shape::small(), Mode::Shadow),
            &f.spec,
            f.identity.clone(),
            vec![request(id, prompt(1, 5), 2)],
            &ForwardEnv::shipped().unwrap(),
            &scratch.file("run"),
        );
        match out {
            Ok(_) => assert!(taken, "id={id}"),
            Err(e) => assert!(!taken && e.to_string().contains("2^48"), "{e}"),
        }
    }
}

/// A manifest cut to its magic and version is still refused as its version,
/// and one byte shorter as its length.
#[test]
fn a_short_manifest_is_refused_as_its_version_when_it_has_one() {
    let f = Fixture::new(false);
    let run = small(&f, Mode::Off, "v-short");
    let mut bytes = run.record.manifest.encode();
    bytes[21] = 99;
    for (len, want) in [(22, "expected=389"), (23, "another version")] {
        let e = RunManifest::decode(&bytes[..len]).unwrap_err().to_string();
        assert!(e.contains(want), "length {len}: {e}");
    }
    let whole = run.record.manifest.encode();
    let e = RunManifest::decode(&whole[..whole.len() - 1])
        .unwrap_err()
        .to_string();
    assert!(e.contains("expected=389"), "{e}");
}
