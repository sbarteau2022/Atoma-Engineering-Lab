//! The NVML side against a stand-in library built from the C below: a call
//! that never returns, a name with no end, a second library.
//!
//! Provenance: written in this repository (2027-01-02, crate audit: ENE-3,
//! ENE-4, ENE-5). The stand-in declares the entry points as `nvml.h` does;
//! no source file is carried.
//!
//! One library is loaded per process and a wait that ran out is kept for its
//! life, so each case runs this test binary again as a process of its own.

use om_energy::{read, Probe, Recorder};
use om_ir::digest::Digest32;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const STAND_IN: &str = r#"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
/* STAND_IN_HANG names a function that stops answering, after STAND_IN_AFTER calls. */
static void hang(const char *name) {
    static int calls;
    const char *which = getenv("STAND_IN_HANG"), *after = getenv("STAND_IN_AFTER");
    if (which && !strcmp(which, name) && calls++ >= (after ? atoi(after) : 0))
        for (;;) pause();
}
/* STAND_IN_REFUSE names a function that answers with an error. */
static int refused(const char *name) {
    const char *which = getenv("STAND_IN_REFUSE");
    return which && !strcmp(which, name) ? 3 : 0;
}
int nvmlInit_v2(void) { hang("init"); return refused("init"); }
int nvmlDeviceGetCount_v2(unsigned *n) {
    const char *count = getenv("STAND_IN_COUNT");
    hang("count");
    *n = count ? (unsigned)strtoul(count, 0, 10) : 1;
    return 0;
}
int nvmlDeviceGetHandleByIndex_v2(unsigned i, void **h) { hang("handle"); *h = (void *)1; return 0; }
int nvmlDeviceGetName(void *h, char *out, unsigned len) {
    hang("name");
    if (getenv("STAND_IN_NO_END")) memset(out, 'n', len);
    else strcpy(out, "Stand-in");
    return refused("name");
}
int nvmlDeviceGetTotalEnergyConsumption(void *h, unsigned long long *mj) {
    hang("energy");
    *mj = 7;
    return 0;
}
const char *nvmlErrorString(int r) { return "stand-in error"; }
"#;

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("om-energy-nvml-{}-{tag}", std::process::id()));
    std::fs::remove_dir_all(&d).ok();
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The stand-in library in `d`. Where there is no C compiler the tests
/// fail: they would otherwise pass without having looked.
fn build(d: &Path) -> PathBuf {
    let (source, lib) = (d.join("stand_in.c"), d.join("libstand_in.so"));
    std::fs::write(&source, STAND_IN).unwrap();
    let status = Command::new("cc")
        .args(["-shared", "-fPIC", "-o"])
        .arg(&lib)
        .arg(&source)
        .status()
        .expect("cc, to build the stand-in NVML");
    assert!(status.success(), "the stand-in does not compile");
    lib
}

/// Runs `case` of [`child`] in a process of its own, killed after a minute.
fn run(case: &str, lib: &Path, set: &[(&str, &str)]) -> std::thread::JoinHandle<()> {
    let folder = dir(case);
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", "child", "--nocapture"])
        // A failed assertion still says why, on the error stream.
        .stdout(Stdio::null())
        .env("OM_ENERGY_CASE", case)
        .env("OM_ENERGY_LIB", lib)
        .env("OM_ENERGY_DIR", &folder)
        .envs(set.iter().copied());
    let case = case.to_string();
    std::thread::spawn(move || {
        let mut process = command.spawn().unwrap();
        let since = Instant::now();
        loop {
            if let Some(status) = process.try_wait().unwrap() {
                assert!(status.success(), "{case}: {status}");
                break;
            }
            if since.elapsed() > Duration::from_secs(60) {
                process.kill().unwrap();
                panic!("{case}: did not end");
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        std::fs::remove_dir_all(folder).unwrap();
    })
}

#[test]
fn a_call_that_never_returns_holds_neither_start_nor_stop() {
    let d = dir("hang");
    let lib = build(&d);
    let mut cases: Vec<_> = ["init", "count", "handle", "name", "energy"]
        .into_iter()
        .map(|call| run(&format!("never-{call}"), &lib, &[("STAND_IN_HANG", call)]))
        .collect();
    // Answers for the start and then stops: the last reading meets it.
    cases.push(run(
        "later",
        &lib,
        &[("STAND_IN_HANG", "energy"), ("STAND_IN_AFTER", "2")],
    ));
    // Every process is waited for (or killed) before one failure ends this.
    let ended: Vec<_> = cases.into_iter().map(|case| case.join()).collect();
    assert!(ended.iter().all(Result::is_ok), "a case failed, said above");
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_name_with_no_end_and_a_second_library() {
    let d = dir("name");
    let lib = build(&d);
    run("no-end", &lib, &[("STAND_IN_NO_END", "1")])
        .join()
        .unwrap();
    run("second", &lib, &[]).join().unwrap();
    // More GPUs than a log can name: refused before a list of them is made.
    run("too-many", &lib, &[("STAND_IN_COUNT", "4000000000")])
        .join()
        .unwrap();
    for call in ["init", "name"] {
        let case = format!("refused-{call}");
        run(&case, &lib, &[("STAND_IN_REFUSE", call)])
            .join()
            .unwrap();
    }
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn child() {
    let Ok(case) = std::env::var("OM_ENERGY_CASE") else {
        return;
    };
    let folder = PathBuf::from(std::env::var("OM_ENERGY_DIR").unwrap());
    let probe = Probe {
        // No powercap tree there: the GPU is the only source.
        root: folder.clone(),
        nvml: Some(std::env::var("OM_ENERGY_LIB").unwrap()),
    };
    let since = Instant::now();
    let recorder = Recorder::start(
        &folder,
        Digest32([1; 32]),
        probe.clone(),
        Duration::from_secs(3600),
    )
    .unwrap();
    recorder.stop().unwrap();
    // One wait of five seconds at most: nothing is asked after it.
    assert!(since.elapsed() < Duration::from_secs(9), "{case}");
    let log = read(&folder).unwrap().unwrap();
    assert!(log.closed, "{case}");
    match case.as_str() {
        "no-end" | "refused-name" => assert_eq!(log.sources[0].name, "gpu 0 ?"),
        "refused-init" => assert!(
            log.missing
                .iter()
                .any(|m| m.contains("nvmlInit_v2 refused: stand-in error (NVML 3)")),
            "{:?}",
            log.missing
        ),
        "second" => {
            assert_eq!(log.sources[0].name, "gpu 0 Stand-in");
            assert_eq!(log.total(), Ok(0));
            let (sources, missing) = Probe {
                nvml: Some("/no/such/library".into()),
                ..probe
            }
            .discover();
            assert!(sources.is_empty());
            assert!(
                missing.iter().any(|m| m.contains("was loaded first")),
                "{missing:?}"
            );
        }
        "too-many" => {
            assert!(log.sources.is_empty(), "{:?}", log.sources.len());
            assert!(
                log.missing.iter().any(|m| m.contains("4000000000 GPUs")),
                "{:?}",
                log.missing
            );
        }
        "later" => {
            let why = log.total().unwrap_err();
            assert!(why.contains("did not answer within 5 s"), "{why}");
            not_asked_again(&probe);
        }
        _ => {
            assert!(log.sources.is_empty(), "{case}: {:?}", log.sources);
            assert!(
                log.missing
                    .iter()
                    .any(|m| m.contains("did not answer within 5 s")),
                "{case}: {:?}",
                log.missing
            );
            not_asked_again(&probe);
        }
    }
}

/// After one wait that ran out, a query says so at once.
fn not_asked_again(probe: &Probe) {
    let since = Instant::now();
    let (sources, missing) = probe.discover();
    assert!(since.elapsed() < Duration::from_secs(2), "asked again");
    assert!(sources.is_empty());
    assert!(
        missing.iter().any(|m| m.contains("not called again")),
        "{missing:?}"
    );
}
