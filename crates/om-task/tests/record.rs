//! What is read of one run's folder, and what is refused of it.
//!
//! Provenance: written in this repository (2027-01-02, crate audit).

mod common;

use common::{energy, pipe, run, soon, Temp};
use om_task::agent::Recorded;

fn refused(dir: &std::path::Path) -> String {
    let dir = dir.to_path_buf();
    soon(move || Recorded::read(&dir).err()).expect("the folder was taken")
}

#[test]
fn a_closed_run_is_read_with_the_energy_log_run_txt_names() {
    let t = Temp::new("named");
    let plan = run(&t.0, &[0, 1, 2, 3, 4, 5]);
    // A run with no run.txt, and one whose run.txt names no head, are read.
    assert!(Recorded::read(&t.0).unwrap().energy.is_err());
    let head = energy(&t.0, plan);
    assert!(Recorded::read(&t.0).unwrap().energy.is_ok());
    std::fs::write(t.0.join("run.txt"), format!("energy_head: {head}\n")).unwrap();
    assert!(Recorded::read(&t.0).unwrap().energy.is_ok());
}

/// TSK-5: another log of the same plan, or none, where run.txt names one.
#[test]
fn an_energy_log_run_txt_does_not_name_is_refused() {
    let t = Temp::new("swapped");
    let plan = run(&t.0, &[0, 1, 2, 3]);
    let head = energy(&t.0, plan);
    std::fs::write(t.0.join("run.txt"), format!("energy_head: {head}\n")).unwrap();
    std::fs::remove_file(t.0.join("energy.log")).unwrap();
    assert!(refused(&t.0).contains("not the one run.txt names"));
    std::thread::sleep(std::time::Duration::from_millis(5));
    assert_ne!(energy(&t.0, plan), head);
    assert!(refused(&t.0).contains("not the one run.txt names"));
}

/// TSK-6: sums of these readings are made without a check.
#[test]
fn a_reading_no_clock_gives_is_refused() {
    let t = Temp::new("wild");
    run(&t.0, &[0, u64::MAX - 1]);
    assert!(refused(&t.0).contains("beyond any clock"));
}

/// TSK-8: a pipe under a name another crate opens.
#[test]
fn a_pipe_in_the_folder_is_refused_and_not_waited_on() {
    for name in ["run.txt", "from.txt"] {
        let t = Temp::new("pipe");
        run(&t.0, &[0, 1, 2, 3]);
        pipe(&t.0.join(name));
        assert!(refused(&t.0).contains("not a regular file"), "{name}");
    }
}
