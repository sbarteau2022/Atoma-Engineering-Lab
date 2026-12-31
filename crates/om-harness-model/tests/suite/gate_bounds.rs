//! What a gate file, a gate's run and the reading of a workspace refuse or
//! hold to, each at the case that decides it.
//!
//! Provenance: written in this repository (2026-12-30).

use super::common::*;
use om_harness_model::gate::{parse_gate, ready};
use om_harness_model::tree;
use om_harness_model::work_run::MAX_COPY;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

fn gate(lines: &str) -> String {
    format!("om-loop gate v1\n{lines}wall-seconds 30\n")
}

fn mode(path: &Path, mode: u32) {
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
}

/// A shell is refused where `-c` follows it, and not for its name alone; a
/// fault in the file names its line.
#[test]
fn a_shell_among_the_arguments_is_refused_only_with_c_after_it() {
    for (lines, refusal) in [
        ("program x\narg bash\n", None),
        ("program x\narg bash\narg f\n", None),
        ("program x\narg -c\narg sh\n", None),
        (
            "program x\narg sh\narg -c\n",
            Some("argument 1 is the shell"),
        ),
        (
            "program x\nprogram y\n",
            Some("program is given twice (line 3)"),
        ),
    ] {
        let said = parse_gate(gate(lines).as_bytes()).map(|_| ()).err();
        match refusal {
            None => assert_eq!(said, None, "{lines:?}"),
            Some(part) => assert!(said.as_ref().is_some_and(|s| s.contains(part)), "{said:?}"),
        }
    }
}

/// A gate's own `PATH` is where a bare program name is looked up, and only a
/// file that may be run is a program.
#[test]
fn a_gate_s_program_is_looked_up_on_its_own_path_and_must_be_runnable() {
    let dir = TempDir::new("gate-program");
    let bin = dir.path().join("bin");
    fs::create_dir_all(bin.join("folder")).unwrap();
    for (name, m) in [("check-it", 0o755), ("plain", 0o644)] {
        fs::write(bin.join(name), "#!/bin/sh\n").unwrap();
        mode(&bin.join(name), m);
    }
    let bin = bin.to_str().unwrap();
    for (lines, runs) in [
        (format!("program check-it\nenv PATH={bin}\n"), true),
        ("program check-it\ninherit PATH\n".to_string(), true),
        (format!("program {bin}/plain\n"), false),
        (format!("program {bin}/folder\n"), false),
    ] {
        let parsed = parse_gate(gate(&lines).as_bytes()).unwrap();
        let made = ready(parsed, dir.path(), &|_| Some(bin.into()));
        match made {
            Ok(_) => assert!(runs, "{lines:?} was made ready"),
            Err(why) => assert!(!runs && why.contains("not an executable file"), "{why}"),
        }
    }
}

/// At the wall what the gate's command started is killed with it.
#[test]
fn a_gate_past_its_wall_ends_what_its_command_started() {
    let dir = TempDir::new("gate-group");
    let program = dir.path().join("slow");
    fs::write(
        &program,
        "#!/bin/sh\n(sleep 3; : > late) >/dev/null 2>&1 &\nexec sleep 30\n",
    )
    .unwrap();
    mode(&program, 0o755);
    let text = format!(
        "om-loop gate v1\nprogram {}\nwall-seconds 1\n",
        program.display()
    );
    let parsed = parse_gate(text.as_bytes()).unwrap();
    let run = ready(parsed, dir.path(), &|_| None).unwrap().run().unwrap();
    assert!(!run.passed());
    std::thread::sleep(std::time::Duration::from_secs(4));
    assert!(
        !dir.path().join("late").exists(),
        "a child outlived the wall"
    );
}

/// `om-loop gate` that could not run a gate does not exit 0.
#[test]
fn a_gate_command_that_is_not_understood_exits_2() {
    for args in [&["gate"][..], &["gate", "--gate"], &["gate", "--what", "x"]] {
        assert_eq!(om_loop_args(args).status.code(), Some(2), "{args:?}");
    }
}

/// A file as long as a copy of a workspace may be is read whole, and one byte
/// more is refused rather than cut.
#[test]
fn a_file_longer_than_a_copy_may_be_is_refused() {
    let dir = TempDir::new("tree-long");
    let path = dir.path().join("long");
    let file = fs::File::create(&path).unwrap();
    for (len, read) in [(MAX_COPY, true), (MAX_COPY + 1, false)] {
        file.set_len(len).unwrap();
        match tree::contents(&path) {
            Ok(bytes) => assert!(read && bytes.len() as u64 == len, "{}", bytes.len()),
            Err(why) => assert!(!read && why.to_string().contains("is longer than"), "{why}"),
        }
    }
}

/// A size that could not be taken is a fault and not nothing; a folder this
/// account may not list counts for nothing, as no tree reads it either.
#[test]
fn a_size_that_cannot_be_taken_is_not_zero() {
    let dir = TempDir::new("tree-size");
    assert!(tree::size(&dir.path().join("none")).is_err());
    let root = dir.path().join("root");
    let closed = root.join("closed");
    fs::create_dir_all(&closed).unwrap();
    fs::write(root.join("a"), "abc").unwrap();
    fs::write(closed.join("b"), "de").unwrap();
    mode(&closed, 0o000);
    // The account that may list every folder counts what is in it.
    let listed = fs::read_dir(&closed).is_ok();
    let size = tree::size(&root);
    mode(&closed, 0o755);
    assert_eq!(size.unwrap(), if listed { 5 } else { 3 });
}

/// A file whose name is near the longest a name may be can still be put: the
/// name it is written at first is cut to fit, between two characters.
#[test]
fn a_file_with_the_longest_name_is_put() {
    let dir = TempDir::new("tree-name");
    let path = dir.path().join("é".repeat(127));
    tree::put(&path, b"x", 0o644).unwrap();
    assert_eq!(fs::read(&path).unwrap(), b"x");
}
