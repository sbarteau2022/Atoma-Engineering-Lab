//! Coordination option and policy-file unit tests (moved from `src/coord_run.rs`) plus PLAN-1 tests.
//!
//! Provenance: written in this repository (2027-01-01, packet PLAN-1, ONE_MIND.md §8.4.43).

use om_harness::ir::harness_loop::bus::{CoordinatorPolicy, PlanFirstPolicy};
use om_harness::ir::harness_loop::OnSilence;
use om_harness_model::coord_run::{
    parse_dispatch_coord, resolve, CoordFlags, RunFacts, DEFAULT_MAX_REDESIGNS,
};
use std::path::{Path, PathBuf};

const FILE: &str = "om-loop dispatch coord v1\nrepeat-window 8\nrepeat-count 3\nfailing-streak 4\ngrace-turns 3\nenvelope none\nanswerer rule\nredesign-bound 4\nwait-ms 30000\non-silence close\nmax-redesigns 2\nsame-approach 2\nnudges off\n";

fn facts(stall: bool) -> RunFacts<'static> {
    RunFacts {
        stall_limit: stall,
        build_tools: &[],
    }
}

#[test]
fn a_policy_file_reads_and_its_child_args_resolve_to_its_settings() {
    let d = parse_dispatch_coord(FILE.as_bytes()).unwrap();
    assert_eq!(d.coordinator, CoordinatorPolicy::with_defaults(4));
    assert_eq!(
        (d.wait_ms, d.on_silence, d.nudges),
        (30_000, OnSilence::Close, false)
    );
    let args: Vec<String> = ["--stall-limit".to_string(), "1".to_string()].to_vec();
    d.check_against(&args, "s1").unwrap();
    let e = d.check_against(&[], "s1").unwrap_err();
    assert!(e.contains("no trigger"), "{e}");
}

#[test]
fn plan_first_policy_file_and_cli_flags_enforce_rules() {
    let pf_file = format!("{FILE}governed off\nseat off\nplan-first 2000 10000\n");
    let d = parse_dispatch_coord(pf_file.as_bytes()).unwrap();
    assert_eq!(
        d.coordinator.plan_first,
        Some(PlanFirstPolicy {
            tranche: 2000,
            brigade_tokens: 10_000,
        })
    );
    let args = d.child_args("a1", Path::new("spool"));
    assert!(args.contains(&"--coord-plan-first".to_string()));
    assert!(args.contains(&"--coord-grant-tokens".to_string()));
    assert!(args.contains(&"2000".to_string()));
    // Silence-as-yes (`own`) is refused at start under --coord-plan-first.
    let mut f = CoordFlags {
        agent: Some("a".to_string()),
        spool: Some(PathBuf::from("spool")),
        wait_ms: Some("1000".to_string()),
        plan_first: true,
        grant_tokens: Some("2000".to_string()),
        on_silence: Some("own".to_string()),
        ..CoordFlags::default()
    };
    assert!(resolve(f.clone(), facts(false))
        .unwrap_err()
        .contains("silence"));
    // Nudges refused under --coord-plan-first.
    f.on_silence = None;
    f.nudges = true;
    assert!(resolve(f.clone(), facts(false))
        .unwrap_err()
        .contains("nudges"));
    // Valid plan-first defaults on_silence to Close and needs no --stall-limit.
    f.nudges = false;
    let r = resolve(f, facts(false)).unwrap().unwrap();
    assert_eq!(r.policy.on_silence, OnSilence::Close);
    assert_eq!(r.plan_first, Some(2000));
}

#[test]
fn every_line_of_a_policy_file_is_held_to_its_rule_and_named() {
    for (from, to, want) in [
        ("envelope none", "envelope 100 3 1200", "line 6"),
        ("envelope none", "envelope past 12 1200", "line 6"),
        ("answerer rule", "answerer model", "line 7"),
        (
            "answerer rule",
            "answerer model http://127.0.0.1:1 m 10 -",
            "line 7",
        ),
        ("nudges off", "nudges maybe", "line 13"),
        ("repeat-count 3", "repeat-count 03", "line 3"),
        ("max-redesigns 2", "max-redesigns 9", "line 11"),
        ("wait-ms 30000", "wait 30000", "line 9"),
        ("repeat-count 3", "repeat-count 1", "repeat count"),
    ] {
        let bad = FILE.replace(from, to);
        let e = parse_dispatch_coord(bad.as_bytes()).unwrap_err();
        assert!(e.contains(want), "{to}: {e}");
    }
    let e = parse_dispatch_coord(format!("{FILE}extra 1\n").as_bytes()).unwrap_err();
    assert!(e.contains("line 14"), "{e}");
    assert!(parse_dispatch_coord(FILE.trim_end().as_bytes()).is_err());
}

#[test]
fn the_run_options_need_their_pair_a_wait_and_a_trigger() {
    let mut f = CoordFlags::default();
    assert!(resolve(f.clone(), facts(true)).unwrap().is_none());
    f.nudges = true;
    assert!(resolve(f.clone(), facts(true))
        .unwrap_err()
        .contains("--coord-nudges needs --coord-agent"));
    f.agent = Some("a".to_string());
    assert!(resolve(f.clone(), facts(true))
        .unwrap_err()
        .contains("--coord-agent needs --coord-spool"));
    f.spool = Some(PathBuf::from("spool"));
    assert!(resolve(f.clone(), facts(true))
        .unwrap_err()
        .contains("--coord-wait-ms"));
    f.wait_ms = Some("0".to_string());
    let run = resolve(f.clone(), facts(false)).unwrap().unwrap();
    assert_eq!(run.policy.max_redesigns, DEFAULT_MAX_REDESIGNS);
    assert_eq!(run.policy.on_silence, OnSilence::Own);
    f.nudges = false;
    assert!(resolve(f.clone(), facts(false))
        .unwrap_err()
        .contains("no trigger"));
    f.agent = Some("a b".to_string());
    assert!(resolve(f.clone(), facts(true)).is_err());
    f.agent = Some("a".to_string());
    let tools = ["propose".to_string()];
    let e = resolve(
        f.clone(),
        RunFacts {
            build_tools: &tools,
            ..facts(true)
        },
    )
    .unwrap_err();
    assert!(e.contains("--build-tool propose"), "{e}");
    let mut g = CoordFlags::default();
    assert!(g.take("--coord-agent", Some("a".into())).unwrap());
    assert!(g.take("--coord-agent", Some("b".into())).is_err());
    assert!(!g.take("--model", Some("m".into())).unwrap());
}

#[cfg(unix)]
#[test]
fn a_run_s_spool_is_closed_to_other_accounts_before_it_is_opened() {
    use std::os::unix::fs::PermissionsExt;
    let root = std::env::temp_dir().join(format!("om-coord-spool-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let mode = |d: &Path| std::fs::metadata(d).unwrap().permissions().mode() & 0o7777;
    let run_on = |spool: &Path| {
        let flags = CoordFlags {
            agent: Some("a".to_string()),
            spool: Some(spool.to_path_buf()),
            wait_ms: Some("0".to_string()),
            ..CoordFlags::default()
        };
        resolve(flags, facts(true)).unwrap().unwrap()
    };
    let stood = root.join("stood");
    std::fs::create_dir(&stood).unwrap();
    std::fs::set_permissions(&stood, std::fs::Permissions::from_mode(0o755)).unwrap();
    for spool in [stood, root.join("made")] {
        run_on(&spool).endpoint().unwrap();
        assert_eq!(mode(&spool), 0o700, "{}", spool.display());
    }
    let (target, link) = (root.join("target"), root.join("link"));
    std::fs::create_dir(&target).unwrap();
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let why = run_on(&link).endpoint().map(|_| ()).unwrap_err();
    assert!(
        why.starts_with("--coord-spool ") && why.contains("the name is a link"),
        "{why}"
    );
    assert_eq!(std::fs::read_dir(&target).unwrap().count(), 0);
    std::fs::remove_dir_all(&root).unwrap();
}
