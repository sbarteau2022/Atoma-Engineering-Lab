//! The activation record (packet INT-5): what a run is served under, bound by
//! the manifest and checked by `verify_run`.
//!
//! The entries here are inputs a test states; none is a probed or measured
//! value.
//!
//! Provenance: written in this repository (2026-12-22, packet INT-5).

mod common;
use common::*;
use om_drive::activation::{logged_entries, Activation, ActivationEntry};
use om_drive::run::{run_with_env, ForwardEnv, RunManifest, FILE_ACTIVATION, FILE_MANIFEST};
use om_drive::width::WidthSeeds;
use om_drive::{verify_run, DriveConfig, Driver, RunRecord, SchedPolicy};
use om_engine_ir::substrate::{Arch, Backends, Os, Substrate};
use om_ir::digest::Digest32;
use om_ir::{HoleId, OmError};
use om_regulator::ir::regulator::Mode;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::PathBuf;

fn entry(name: &str, value: &str) -> ActivationEntry {
    ActivationEntry::new(name, value, format!("the rule of {name}"))
}

fn attached() -> Vec<ActivationEntry> {
    vec![
        entry("engine", "reference-executor"),
        entry("kernels.00001", "norm=a linear=b"),
        entry("machine", "logical_cores=4"),
    ]
}

/// What a writer states of its configuration, and one value no log holds.
fn planned(cfg: &DriveConfig) -> Vec<ActivationEntry> {
    let mut out: Vec<_> = logged_entries(
        &cfg.sched,
        cfg.regulator.mode(),
        cfg.sched_policy,
        cfg.width_seeds.as_ref(),
    )
    .into_iter()
    .filter_map(|(name, value)| Some(entry(name, &value?)))
    .collect();
    out.push(entry("device_budget_bytes", "1000"));
    out
}

fn config(f: &Fixture, max_running: u32) -> DriveConfig {
    let mut s = Shape::small();
    s.pages = 16;
    s.max_running = max_running;
    s.max_seqs_per_step = max_running;
    let mut cfg = drive_config(f, s, Mode::Shadow);
    cfg.step_cost = om_drive::StepCost::Table(vec![100; 64]);
    cfg
}

struct Written {
    record: RunRecord,
    activation: Option<Activation>,
    _dir: Dir,
}

fn write(f: &Fixture, mut cfg: DriveConfig, stated: bool, name: &str) -> Written {
    let activation = stated.then(|| Activation::new(attached(), planned(&cfg)).unwrap());
    cfg.activation = activation.clone();
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    for r in workload().into_iter().filter(|r| matches!(r.id, 1..=3)) {
        d.submit(r).unwrap();
    }
    d.run_until_idle().unwrap();
    let dir = Dir::new(name);
    let record = d.finish(&dir.file("run")).unwrap();
    Written {
        record,
        activation,
        _dir: dir,
    }
}

/// A copy of a run directory, to be edited.
fn copy(run: &Written) -> (Dir, PathBuf) {
    let dir = Dir::new("act-copy");
    let work = dir.file("run");
    fs::create_dir_all(&work).unwrap();
    for f in fs::read_dir(&run.record.dir).unwrap() {
        let f = f.unwrap();
        fs::copy(f.path(), work.join(f.file_name())).unwrap();
    }
    (dir, work)
}

/// As a forger: puts `bytes` in the activation file, rebinds the manifest to
/// their trailing digest, and hands the verifier the new manifest digest.
fn forged(f: &Fixture, run: &Written, bytes: &[u8]) -> Result<(), String> {
    let (_dir, work) = copy(run);
    fs::write(work.join(FILE_ACTIVATION), bytes).unwrap();
    let mut m = run.record.manifest;
    m.activation = Some(Digest32(bytes[bytes.len() - 32..].try_into().unwrap()));
    fs::write(work.join(FILE_MANIFEST), m.encode()).unwrap();
    verify_run(&work, m.digest(), &f.spec, Some(&attached()))
        .map(|_| ())
        .map_err(|e| e.to_string())
}

fn without(entries: Vec<ActivationEntry>, name: &str) -> Vec<ActivationEntry> {
    entries.into_iter().filter(|e| e.name != name).collect()
}

fn with_value(mut entries: Vec<ActivationEntry>, name: &str, value: &str) -> Vec<ActivationEntry> {
    entries.iter_mut().find(|e| e.name == name).unwrap().value = value.to_string();
    entries
}

#[track_caller]
fn refused(r: Result<(), String>, what: &[&str]) {
    let e = r.expect_err("verified");
    for w in what {
        assert!(e.contains(w), "no \"{w}\" in: {e}");
    }
}

#[test]
fn a_run_binds_its_activation_and_absent_and_present_are_refused_both_ways() {
    let f = Fixture::new(false);
    let run = write(&f, config(&f, 3), true, "act-bound");
    let a = run.activation.as_ref().unwrap();
    let rec = &run.record;
    assert_eq!(rec.manifest.activation, Some(a.digest()));
    let bytes = fs::read(rec.dir.join(FILE_ACTIVATION)).unwrap();
    assert_eq!(bytes, a.encode());
    assert_eq!(&Activation::decode(&bytes).unwrap(), a);
    // The order a caller states the entries in is not part of them.
    let mut reversed = attached();
    reversed.reverse();
    let v = verify_run(&rec.dir, rec.digest, &f.spec, Some(&reversed)).unwrap();
    assert_eq!(v.manifest, rec.manifest);
    refused(
        verify_run(&rec.dir, rec.digest, &f.spec, None)
            .map(|_| ())
            .map_err(|e| e.to_string()),
        &[
            FILE_ACTIVATION,
            "records an activation and the caller states none",
        ],
    );

    let bare = write(&f, config(&f, 3), false, "act-none");
    let rec = &bare.record;
    assert_eq!(rec.manifest.activation, None);
    assert!(!rec.dir.join(FILE_ACTIVATION).exists());
    verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
    refused(
        verify_run(&rec.dir, rec.digest, &f.spec, Some(&attached()))
            .map(|_| ())
            .map_err(|e| e.to_string()),
        &[FILE_ACTIVATION, "the run records none"],
    );
}

#[test]
fn another_attachment_is_refused_naming_the_first_entry_and_both_values() {
    let f = Fixture::new(false);
    let run = write(&f, config(&f, 3), true, "act-attached");
    let under = |now: Vec<ActivationEntry>| {
        verify_run(&run.record.dir, run.record.digest, &f.spec, Some(&now))
            .map(|_| ())
            .map_err(|e| e.to_string())
    };
    refused(
        under(with_value(attached(), "kernels.00001", "norm=a linear=c")),
        &[
            "entry=kernels.00001",
            "recorded=\"norm=a linear=b\"",
            "computed=\"norm=a linear=c\"",
        ],
    );
    let mut source = attached();
    source[0].source = "another rule".into();
    refused(
        under(source),
        &[
            "entry=engine",
            "(source: the rule of engine)",
            "(source: another rule)",
        ],
    );
    refused(
        under(without(attached(), "kernels.00001")),
        &[
            "entry=kernels.00001",
            "recorded=\"norm=a linear=b\"",
            "computed=absent",
        ],
    );
    // The last entry has nothing after it to compare.
    refused(
        under(without(attached(), "machine")),
        &["entry=machine", "computed=absent"],
    );
    let mut more = attached();
    more.push(entry("proven_by", "y"));
    refused(
        under(more),
        &["entry=proven_by", "recorded=absent", "computed=\"y\""],
    );
    let mut more = attached();
    more.push(entry("accelerator", "x"));
    refused(
        under(more),
        &["entry=accelerator", "recorded=absent", "computed=\"x\""],
    );
}

#[test]
fn a_rewritten_activation_with_a_matching_manifest_is_refused_where_a_record_states_it() {
    let f = Fixture::new(false);
    let cfg = config(&f, 3);
    let run = write(&f, cfg.clone(), true, "act-forged");
    let forge = |attached: Vec<ActivationEntry>, planned: Vec<ActivationEntry>| {
        forged(
            &f,
            &run,
            &Activation::new(attached, planned).unwrap().encode(),
        )
    };
    forge(attached(), planned(&cfg)).unwrap();
    refused(
        forge(
            with_value(attached(), "machine", "logical_cores=8"),
            planned(&cfg),
        ),
        &["entry=machine", "logical_cores=4", "logical_cores=8"],
    );
    refused(
        forge(without(attached(), "engine"), planned(&cfg)),
        &["entry=engine", "recorded=absent"],
    );
    // Every entry a log states, changed and dropped.
    for e in planned(&cfg) {
        if e.name == "device_budget_bytes" {
            continue;
        }
        let name = format!("entry={}", e.name);
        refused(
            forge(attached(), with_value(planned(&cfg), &e.name, "999")),
            &[&name, "activation=999", &format!("record={}", e.value)],
        );
        refused(
            forge(attached(), without(planned(&cfg), &e.name)),
            &[&name, "activation=absent"],
        );
    }
    let mut seeded = planned(&cfg);
    seeded.push(entry("width_seeds", "0"));
    refused(
        forge(attached(), seeded),
        &["entry=width_seeds", "record=absent"],
    );
    // The other run's activation, whole: it states the other width.
    let other = write(&f, config(&f, 2), true, "act-other");
    refused(
        forged(&f, &run, &other.activation.as_ref().unwrap().encode()),
        &["entry=max_running", "activation=2", "record=3"],
    );
    // The limit: a value no log states is held by digest only. A forger who
    // also replaces the digest the verifier holds passes; the held one does
    // not.
    let budget = with_value(planned(&cfg), "device_budget_bytes", "2000");
    let bytes = Activation::new(attached(), budget).unwrap().encode();
    forged(&f, &run, &bytes).unwrap();
    let (_dir, work) = copy(&run);
    let mut m = run.record.manifest;
    m.activation = Some(Digest32(bytes[bytes.len() - 32..].try_into().unwrap()));
    fs::write(work.join(FILE_MANIFEST), m.encode()).unwrap();
    fs::write(work.join(FILE_ACTIVATION), &bytes).unwrap();
    let e = verify_run(&work, run.record.digest, &f.spec, Some(&attached())).unwrap_err();
    assert!(
        e.to_string().contains("not the one the caller holds"),
        "{e}"
    );
}

#[test]
fn the_width_seeds_entry_is_held_to_the_seeds_file() {
    let f = Fixture::new(false);
    let mut cfg = config(&f, 3);
    cfg.sched_policy = SchedPolicy::FcfsLaneWidth;
    cfg.width_seeds = Some(WidthSeeds {
        source: Digest32([3; 32]),
        costs: [(2, 50), (3, 40)].into_iter().collect(),
    });
    let run = write(&f, cfg.clone(), true, "act-seeds");
    let rec = &run.record;
    verify_run(&rec.dir, rec.digest, &f.spec, Some(&attached())).unwrap();
    for bad in [
        with_value(planned(&cfg), "width_seeds", "0"),
        without(planned(&cfg), "width_seeds"),
    ] {
        let bytes = Activation::new(attached(), bad).unwrap().encode();
        refused(forged(&f, &run, &bytes), &["entry=width_seeds"]);
    }
}

#[test]
fn a_changed_missing_or_unbound_activation_file_is_refused_naming_it() {
    let f = Fixture::new(false);
    let run = write(&f, config(&f, 3), true, "act-bytes");
    let (_dir, work) = copy(&run);
    let path = work.join(FILE_ACTIVATION);
    let original = fs::read(&path).unwrap();
    let check = || {
        verify_run(&work, run.record.digest, &f.spec, Some(&attached()))
            .map(|_| ())
            .map_err(|e| e.to_string())
    };
    for at in 0..original.len() {
        let mut bytes = original.clone();
        bytes[at] ^= 1 << (at % 8);
        fs::write(&path, &bytes).unwrap();
        refused(check(), &[FILE_ACTIVATION, "offset="]);
    }
    for cut in [0, 10, original.len() - 1] {
        fs::write(&path, &original[..cut]).unwrap();
        refused(
            check(),
            &[FILE_ACTIVATION, "ends inside a field", "offset="],
        );
    }
    fs::write(&path, [&original[..], &[0]].concat()).unwrap();
    refused(check(), &[FILE_ACTIVATION, "bytes follow the digest"]);
    fs::remove_file(&path).unwrap();
    refused(check(), &[FILE_ACTIVATION, "file_digest=none"]);
    fs::write(&path, &original).unwrap();
    check().unwrap();

    let bare = write(&f, config(&f, 3), false, "act-unbound");
    fs::write(bare.record.dir.join(FILE_ACTIVATION), &original).unwrap();
    refused(
        verify_run(&bare.record.dir, bare.record.digest, &f.spec, None)
            .map(|_| ())
            .map_err(|e| e.to_string()),
        &[FILE_ACTIVATION, "manifest=none"],
    );
}

/// The encoding of one entry, as the module states it.
fn encoded(e: &ActivationEntry) -> Vec<u8> {
    [&e.name, &e.value, &e.source]
        .iter()
        .flat_map(|t| [&(t.len() as u32).to_le_bytes()[..], t.as_bytes()].concat())
        .collect()
}

#[test]
fn one_set_of_entries_has_one_encoding() {
    let two = vec![entry("a", "1"), entry("b", "2")];
    let a = Activation::new(two.clone(), vec![]).unwrap();
    let bytes = a.encode();
    let (one, other) = (encoded(&two[0]), encoded(&two[1]));
    let at = bytes.windows(one.len()).position(|w| w == one).unwrap();
    let mut swapped = bytes[..at].to_vec();
    swapped.extend_from_slice(&other);
    swapped.extend_from_slice(&one);
    swapped.extend_from_slice(&bytes[at + one.len() + other.len()..bytes.len() - 32]);
    let mut h = Sha256::new();
    h.update(b"om-drive-activation-digest-v1\0");
    h.update(&swapped);
    swapped.extend_from_slice(&h.finalize());
    let e = Activation::decode(&swapped).unwrap_err().to_string();
    assert!(e.contains("strictly increasing"), "{e}");

    let twice = |attached: Vec<ActivationEntry>, planned: Vec<ActivationEntry>| {
        Activation::new(attached, planned).unwrap_err().to_string()
    };
    for e in [
        twice(vec![entry("a", "1"), entry("a", "2")], vec![]),
        twice(vec![entry("a", "1")], vec![entry("a", "1")]),
    ] {
        assert!(
            e.contains("a name is stated twice") && e.contains("entry=a"),
            "{e}"
        );
    }
    let e = twice(vec![entry("note", "n"), entry("note", "n")], vec![]);
    assert!(e.contains("strictly increasing"), "{e}");
    Activation::new(vec![entry("note", "m"), entry("note", "n")], vec![]).unwrap();

    let mut other_version = bytes.clone();
    other_version[19] = 2;
    let e = Activation::decode(&other_version).unwrap_err().to_string();
    assert!(
        e.contains("another version") && e.contains("version=2"),
        "{e}"
    );
}

/// A manifest written by the build of base commit 5ff2275 (version 2), by
/// the run [`write`] makes at width 3.
const VERSION_2: &str = "6f6d2d64726976652d72756e2d6d616e69666573740200bc1c9f5a84674e9bf13c6b7fa32b33bd28e4bedbc8f670ce34d9bc081cf503bc858823caa185b367096f99b56a4c5538b5ff2aa8493dd811e31aeccca98c03988d7d5042a734fa504ed7e495c3574ca0ab8b79c779eafba86e6f10257afa3fb8b23f25e4bd77f984dce71fed26be253b7131d6cabd11ea87cbd1ae023a7c3811cf33a7248c59971d27909ee10dff5b03cf875732f05399130354bc36de14b4dcb1b16eaf6b69ec2e7e56f14f054783a7f5bad2d4e59536d0531f0925b7e24598d0881f6ca1f1f3dd09748412f8fa89585ea78bd4d29a16d9efa38b8c85eb0cc6e638d6f22011409ded293093bd8aba66aab9ef19b13dd538e1cacb204a165e4b020a0000004a000000000000008b0000000000000026000000000000003700000000000000210000000000000076e7b984aa14d91bfb8d6181b70776e1d111b25356bd867992ab7fad73e9419e";

/// A manifest that says "none" and carries a digest is not an encoding.
#[test]
fn an_absent_activation_with_a_digest_is_refused() {
    let f = Fixture::new(false);
    let run = write(&f, config(&f, 3), true, "act-tag");
    let digest = run.record.manifest.activation.unwrap().0;
    let mut bytes = run.record.manifest.encode();
    let at = bytes.windows(32).position(|w| w == digest).unwrap() - 1;
    assert_eq!(bytes[at], 1);
    bytes[at] = 0;
    let body = bytes.len() - 32;
    let mut h = Sha256::new();
    h.update(b"om-drive-run-manifest-digest-v1\0");
    h.update(&bytes[..body]);
    bytes[body..].copy_from_slice(&h.finalize());
    let e = RunManifest::decode(&bytes).unwrap_err().to_string();
    assert!(
        e.contains("neither recorded nor absent") && e.contains("tag=0"),
        "{e}"
    );
}

/// Writer and verifier take the entries from one function, so a name on
/// another field's value would agree with itself: each is pinned here.
#[test]
fn each_logged_entry_states_its_own_field() {
    let f = Fixture::new(false);
    let mut s = config(&f, 3).sched;
    (s.page_tokens, s.page_count, s.snapshot_count) = (1, 2, 3);
    (s.max_running, s.max_seqs_per_step, s.token_budget) = (4, 5, 6);
    (s.prefill_chunk, s.max_waiting, s.checkpoint_stride) = (7, 8, Some(9));
    (s.prefix_cache, s.spill_snapshots) = (false, true);
    let got: Vec<_> = logged_entries(&s, Mode::Acting, SchedPolicy::FcfsLaneWidth, None)
        .into_iter()
        .map(|(name, value)| format!("{name}={}", value.as_deref().unwrap_or("absent")))
        .collect();
    assert_eq!(
        got,
        [
            "page_tokens=1",
            "page_count=2",
            "snapshot_count=3",
            "max_running=4",
            "max_seqs_per_step=5",
            "token_budget=6",
            "prefill_chunk=7",
            "max_waiting=8",
            "prefix=off",
            "checkpoint_stride=9",
            "spill_snapshots=true",
            "regulator=acting",
            "sched_policy=fcfs-lane+width",
            "width_seeds=absent",
            "piece_tokens=absent",
            "resume_value=absent",
        ]
    );
    // Packets PIECE-SERVE and MEM-8: stated only where they are on.
    (s.piece_tokens, s.resume_value) = (Some(10), true);
    let got: Vec<_> = logged_entries(&s, Mode::Acting, SchedPolicy::FcfsLaneWidth, None)
        .into_iter()
        .skip(14)
        .map(|(name, value)| format!("{name}={}", value.as_deref().unwrap_or("absent")))
        .collect();
    assert_eq!(got, ["piece_tokens=10", "resume_value=true"]);
}

#[test]
fn a_version_2_manifest_is_read_and_version_1_is_refused() {
    let bytes: Vec<u8> = (0..VERSION_2.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&VERSION_2[i..i + 2], 16).unwrap())
        .collect();
    let m = RunManifest::decode(&bytes).unwrap();
    assert_eq!((m.version, m.activation), (2, None));
    assert_eq!(m.encode(), bytes);
    // A version 3 manifest is not a version 2 one with bytes left over.
    let mut longer = bytes.clone();
    longer.extend_from_slice(&[0; 33]);
    let e = RunManifest::decode(&longer).unwrap_err().to_string();
    assert!(e.contains("not the length"), "{e}");
    let mut one = bytes.clone();
    one[21] = 1;
    let e = RunManifest::decode(&one).unwrap_err().to_string();
    assert!(
        e.contains("another version") && e.contains("version=1, expected=3"),
        "{e}"
    );
}

/// Recording an activation moves no other digest: these are what base commit
/// 5ff2275 wrote for this run (the core and regulator heads hold measured
/// times and are not pinned). The forward log records what the build links,
/// so base wrote another one with `mlx`.
///
/// Renewed for packet FX-5a (2026-12-23): `RT_ABI_VERSION` went from 3 to 4.
/// Every plan's bytes carry it and every receipt hashes it, so the decision
/// and input heads moved, with and without an activation alike. Previous
/// input head bc1c9f5a84674e9bf13c6b7fa32b33bd28e4bedbc8f670ce34d9bc081cf503bc,
/// decision head
/// 858823caa185b367096f99b56a4c5538b5ff2aa8493dd811e31aeccca98c0398.
///
/// Corrected 2026-12-26: the forward head follows whether an accelerator
/// probe answers, not the `mlx` feature alone. The forward log hashes each
/// step's kernel enumeration, and `enumerate` (`pipeline.rs`) refuses before
/// any kernel fit, with H-ACCEL-01, when `describe_accelerator()` fails.
/// It answers on macOS (Metal, `rt_accel_metal.mm`) with or without `mlx`,
/// and elsewhere only with `mlx` (`rt_accel_mlx.cpp`, CPU or CUDA device).
/// The fit after it reads no CPU name, core count or memory size, so every
/// answering host writes one head. A host where no probe answers is given a
/// stated machine ([`stated_machine_head`]): the real probe of the substrate
/// does not name every architecture (s390x), and its refusal would be in the
/// record instead of the hole. Keyed on `mlx` alone, this test failed on
/// every Mac build without `mlx`; keyed on macOS alone it would fail the
/// gate's Linux mlx-cpu job (R15 review of 56503e04).
#[test]
fn the_digests_of_what_did_not_change_are_the_base_commits() {
    let f = Fixture::new(false);
    let probed = cfg!(any(target_os = "macos", feature = "mlx"));
    let forward = if probed {
        "d786ac7bcbf2816c967afb605d76aaebddb9930b5cd46b18f10b69b65ee5ebdf"
    } else {
        "cf33a7248c59971d27909ee10dff5b03cf875732f05399130354bc36de14b4dc"
    };
    for stated in [false, true] {
        let m = write(&f, config(&f, 3), stated, "act-pins").record.manifest;
        for (got, base) in [
            (
                m.identity,
                "b1b16eaf6b69ec2e7e56f14f054783a7f5bad2d4e59536d0531f0925b7e24598",
            ),
            (
                m.sched_policy,
                "d0881f6ca1f1f3dd09748412f8fa89585ea78bd4d29a16d9efa38b8c85eb0cc6",
            ),
            (
                m.regulator_policy,
                "e638d6f22011409ded293093bd8aba66aab9ef19b13dd538e1cacb204a165e4b",
            ),
            (
                m.heads.input,
                "b8ec0ba92e1be2e1aff929319f1003f954e74b0152e3461a92b4c28828e453d5",
            ),
            (
                m.heads.decision,
                "25723b4e6cb138204bf92204f5860d2e1bff3a2a59dec849d27bcfe29b72548b",
            ),
            (
                if probed {
                    m.heads.forward
                } else {
                    stated_machine_head(&f)
                },
                forward,
            ),
        ] {
            assert_eq!(got.to_string(), base);
        }
    }
}

/// The forward log's head of the pinned run on a machine stated here: no
/// accelerator probe, and a substrate that nothing reads once that is so.
fn stated_machine_head(f: &Fixture) -> Digest32 {
    let mut env = ForwardEnv::shipped().unwrap();
    env.substrate = Ok(Substrate {
        os: Os::Linux,
        arch: Arch::X86_64,
        logical_cores: 1,
        perf_cores: None,
        memory_bytes: 1 << 30,
        page_bytes: 4096,
        backends: Backends::from_bits(0).unwrap(),
        cpu_name: None,
    });
    env.accelerator = Err(OmError::hole(HoleId::Accel01));
    let requests = workload()
        .into_iter()
        .filter(|r| matches!(r.id, 1..=3))
        .collect();
    let dir = Dir::new("act-stated-machine");
    run_with_env(
        config(f, 3),
        &f.spec,
        f.identity.clone(),
        requests,
        &env,
        &dir.file("run"),
    )
    .unwrap()
    .record
    .manifest
    .heads
    .forward
}

#[test]
fn a_run_with_a_step_planned_ahead_is_held_to_depth_two() {
    let f = Fixture::new(false);
    let mut cfg = config(&f, 3);
    cfg.pipeline_depth = 2;
    let mut two = planned(&cfg);
    two.push(entry("pipeline_depth", "2"));
    let run = write(&f, cfg.clone(), true, "act-depth");
    let rec = &run.record;
    let v = verify_run(&rec.dir, rec.digest, &f.spec, Some(&attached())).unwrap();
    assert_eq!(v.served.depth, 2, "no step of this run was planned ahead");
    let under = |planned| {
        let bytes = Activation::new(attached(), planned).unwrap().encode();
        forged(&f, &run, &bytes)
    };
    under(two.clone()).unwrap();
    refused(
        under(with_value(two, "pipeline_depth", "1")),
        &["entry=pipeline_depth", "activation=1", "record=2"],
    );
}

/// The file is read by the one reader of this project's records, whose
/// refusals say how much was wanted and how much there is.
#[test]
fn a_short_activation_is_refused_with_what_was_needed_and_what_is_there() {
    let entry = ActivationEntry::new("name", "value", "source");
    let bytes = Activation::new(vec![entry], vec![]).unwrap().encode();
    let cut = bytes.len() - 1;
    let e = Activation::decode(&bytes[..cut]).unwrap_err().to_string();
    for part in [
        "drive.activation: input ends inside a field",
        "field=digest",
        "needed=32",
        "available=31",
        &format!("offset={}", cut - 31),
    ] {
        assert!(e.contains(part), "{part}: {e}");
    }
}

/// Two runs that start from other width seeds state it.
#[test]
fn an_activation_states_the_digest_of_its_width_seeds() {
    let f = Fixture::new(false);
    let sched = sched_config(&f, Shape::small());
    let stated = |ns: u64| {
        let seeds = WidthSeeds {
            source: om_ir::digest::Digest32([1; 32]),
            costs: [(1, ns)].into_iter().collect(),
        };
        om_drive::activation::logged_entries(
            &sched,
            om_regulator::ir::regulator::Mode::Shadow,
            om_drive::SchedPolicy::FcfsLaneWidth,
            Some(&seeds),
        )
        .into_iter()
        .find(|(name, _)| *name == "width_seeds")
        .and_then(|(_, value)| value)
        .unwrap()
    };
    let (a, b) = (stated(10), stated(11));
    assert_eq!(
        (a.len(), a == stated(10), a == b),
        (64, true, false),
        "{a} {b}"
    );
}
