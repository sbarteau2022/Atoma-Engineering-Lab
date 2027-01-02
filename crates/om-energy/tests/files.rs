//! The powercap tree's zones, and what `read` does with something else than
//! a log under the log's name.
//!
//! Provenance: written in this repository (2027-01-02, crate audit: ENE-1,
//! ENE-2).

use om_energy::{read, Probe, FILE_ENERGY};
use std::path::{Path, PathBuf};
use std::time::Duration;

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("om-energy-files-{}-{tag}", std::process::id()));
    std::fs::remove_dir_all(&d).ok();
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn zone(root: &Path, n: u32, name: &str, uj: u64) {
    let z = root.join(format!("sys/class/powercap/intel-rapl:{n}"));
    std::fs::create_dir_all(&z).unwrap();
    std::fs::write(z.join("name"), format!("{name}\n")).unwrap();
    std::fs::write(z.join("energy_uj"), format!("{uj}\n")).unwrap();
    std::fs::write(z.join("max_energy_range_uj"), "1000000\n").unwrap();
}

fn discover(root: &Path) -> (Vec<String>, Vec<String>) {
    let probe = Probe {
        root: root.to_path_buf(),
        nvml: None,
    };
    let (sources, missing) = probe.discover();
    (sources.into_iter().map(|s| s.name).collect(), missing)
}

#[test]
fn the_platform_zone_is_not_added_and_does_not_stand_in() {
    let d = dir("psys");
    zone(&d, 0, "package-0", 10);
    zone(&d, 1, "psys", 25);
    let (sources, missing) = discover(&d);
    assert_eq!(sources, ["intel-rapl:0 package-0"]);
    assert!(
        missing
            .iter()
            .any(|m| m.contains("intel-rapl:1 psys: not a package zone")),
        "{missing:?}"
    );

    let d = dir("psys-alone");
    zone(&d, 1, "psys", 25);
    let (sources, missing) = discover(&d);
    assert!(sources.is_empty(), "{sources:?}");
    for why in ["psys: not a package zone", "no package zone"] {
        assert!(missing.iter().any(|m| m.contains(why)), "{missing:?}");
    }
}

/// On a thread of its own: a read that waits for a pipe's writer fails the
/// test instead of holding it.
fn refusal(d: PathBuf) -> String {
    let (tell, told) = std::sync::mpsc::channel();
    std::thread::spawn(move || tell.send(read(&d).map(|_| ()).map_err(|e| e.to_string())));
    told.recv_timeout(Duration::from_secs(20))
        .expect("the read does not wait")
        .expect_err("the read is refused")
}

#[test]
fn a_pipe_a_link_and_a_log_over_the_bound_are_not_read() {
    let d = dir("pipe");
    let made = std::process::Command::new("mkfifo")
        .arg(d.join(FILE_ENERGY))
        .status();
    assert!(made.unwrap().success());
    assert!(refusal(d).contains("it is a pipe"));

    let d = dir("link");
    std::fs::write(d.join("elsewhere"), b"om-energy-log").unwrap();
    std::os::unix::fs::symlink(d.join("elsewhere"), d.join(FILE_ENERGY)).unwrap();
    assert!(refusal(d).contains("it is a link"));

    let d = dir("long");
    let file = std::fs::File::create(d.join(FILE_ENERGY)).unwrap();
    // Sparse: no disk is used.
    file.set_len(om_times::chain::LARGEST_LOG + 1).unwrap();
    let why = refusal(d.clone());
    assert!(why.contains("longer than"), "{why}");
    std::fs::remove_dir_all(d).unwrap();
}
