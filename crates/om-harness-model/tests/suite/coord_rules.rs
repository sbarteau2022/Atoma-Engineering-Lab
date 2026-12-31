//! What a coordinator policy file is held to: its header, and the run
//! template's arguments that decide whether a redesign could start.
//!
//! Provenance: written in this repository (2026-12-30).

use om_harness_model::coord_run::parse_dispatch_coord;

const FILE: &str = "om-loop dispatch coord v1\nrepeat-window 8\nrepeat-count 3\nfailing-streak 4\ngrace-turns 3\nenvelope none\nanswerer rule\nredesign-bound 4\nwait-ms 30000\non-silence close\nmax-redesigns 2\nsame-approach 2\nnudges off\n";

#[test]
fn a_policy_file_starts_with_its_header() {
    parse_dispatch_coord(FILE.as_bytes()).unwrap();
    let other = FILE.replace("coord v1", "coord v2");
    let e = parse_dispatch_coord(other.as_bytes()).unwrap_err();
    assert!(e.contains("line 1: the first line is not"), "{e}");
}

/// Without nudges only a stall limit can start a redesign, and `propose` is
/// no build tool: both are read off the template as it is written.
#[test]
fn a_template_s_stall_limit_and_build_tools_are_read() {
    let policy = parse_dispatch_coord(FILE.as_bytes()).unwrap();
    for (args, why) in [
        (&["--stall-limit"][..], None),
        (&["--x", "1"], Some("no trigger")),
        (&["--build-tool", "shell", "--stall-limit"], None),
        (&["--stall-limit", "propose", "x"], None),
        (
            &["--stall-limit", "--build-tool", "propose"],
            Some("--build-tool propose beside"),
        ),
    ] {
        let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        let said = policy.check_against(&args, "s1");
        match why {
            None => assert_eq!(said, Ok(()), "{args:?}"),
            Some(why) => assert!(said.as_ref().is_err_and(|e| e.contains(why)), "{said:?}"),
        }
    }
}

/// Each `--coord-*` option is one of the coordination's, and a pause or a
/// person's answer is waited for at most `MAX_WAIT_MILLIS`.
#[test]
fn each_coordination_option_is_taken_and_the_wait_is_bounded() {
    use om_harness_model::coord_run::{resolve, CoordFlags, RunFacts, MAX_WAIT_MILLIS};
    for option in [
        "--coord-agent",
        "--coord-spool",
        "--coord-wait-ms",
        "--coord-on-silence",
        "--coord-max-redesigns",
        "--coord-same-approach",
    ] {
        let mut flags = CoordFlags::default();
        let taken = flags.take(option, Some("1".to_string()));
        assert_eq!(taken, Ok(true), "{option}");
        let twice = flags.take(option, Some("1".to_string()));
        assert!(twice.unwrap_err().contains("given twice"), "{option}");
    }
    for (wait, taken) in [(MAX_WAIT_MILLIS, true), (MAX_WAIT_MILLIS + 1, false)] {
        let mut flags = CoordFlags::default();
        for (option, value) in [
            ("--coord-agent", "a".to_string()),
            ("--coord-spool", "spool".to_string()),
            ("--coord-wait-ms", wait.to_string()),
        ] {
            flags.take(option, Some(value)).unwrap();
        }
        let facts = RunFacts {
            stall_limit: true,
            build_tools: &[],
        };
        assert_eq!(resolve(flags, facts).is_ok(), taken, "{wait}");
    }
}

/// A policy file waits at most `MAX_WAIT_MILLIS`, and one that names a
/// past-runs envelope is refused where no outside source is opened.
#[test]
fn a_policy_file_bounds_its_wait_and_names_no_source_where_none_is_opened() {
    use om_harness_model::coord_run::MAX_WAIT_MILLIS;
    for (wait, taken) in [(MAX_WAIT_MILLIS, true), (MAX_WAIT_MILLIS + 1, false)] {
        let file = FILE.replace("wait-ms 30000", &format!("wait-ms {wait}"));
        let parsed = parse_dispatch_coord(file.as_bytes());
        assert_eq!(parsed.is_ok(), taken, "{wait}");
    }
    let past = format!("envelope past {} 1000", "ab".repeat(32));
    let file = FILE.replace("envelope none", &past);
    let policy = parse_dispatch_coord(file.as_bytes()).unwrap();
    let refused = policy.without_outside_sources("an arms run").unwrap_err();
    assert!(refused.contains("not for an arms run"), "{refused}");
}
