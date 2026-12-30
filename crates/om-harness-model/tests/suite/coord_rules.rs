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
