//! `om-ares events fill|check` as the program it is, over a committed run.
//!
//! Provenance: written in this repository (packet EDGE-3, 2026-12-25).

use std::path::Path;
use std::process::Command;

#[test]
fn the_command_fills_checks_and_says_by_its_exit_code_when_a_log_is_not_finished() {
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/harness/three-step");
    let run = std::env::temp_dir().join(format!("om-ares-command-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&run);
    std::fs::create_dir_all(&run).unwrap();
    for f in ["loop.log", "loop.head"] {
        std::fs::copy(from.join(f), run.join(f)).unwrap();
    }
    let om_ares = |args: &[&str]| {
        let o = Command::new(env!("CARGO_BIN_EXE_om-ares"))
            .args(args)
            .output()
            .unwrap();
        let said = [o.stdout, o.stderr].concat();
        (o.status.code(), String::from_utf8(said).unwrap())
    };
    let r = run.to_str().unwrap();
    let (code, said) = om_ares(&["events", "check", r]);
    assert_eq!(code, Some(1), "{said}");
    assert!(said.contains("cannot read the events log"), "{said}");

    let (code, said) = om_ares(&["events", "fill", r]);
    assert_eq!(code, Some(0), "{said}");
    let head = std::fs::read_to_string(run.join("loop.head")).unwrap();
    assert!(said.contains(head.trim()), "{said}");
    let (code, said) = om_ares(&["events", "check", r]);
    assert_eq!(code, Some(0), "{said}");

    let log = run.join("edge/events.log");
    let bytes = std::fs::read(&log).unwrap();
    std::fs::write(&log, &bytes[..bytes.len() - 1]).unwrap();
    let (code, said) = om_ares(&["events", "check", r]);
    assert_eq!(code, Some(1), "{said}");
    assert!(said.contains("is not finished"), "{said}");

    let (code, said) = om_ares(&["sevre"]);
    assert_eq!(code, Some(2), "{said}");
    assert!(said.contains("events, runs or serve"), "{said}");
    for args in [&[][..], &["events"], &["events", "show", r]] {
        assert_eq!(om_ares(args).0, Some(2), "{args:?}");
    }
    std::fs::remove_dir_all(&run).unwrap();
}
