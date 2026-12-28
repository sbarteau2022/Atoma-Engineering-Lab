//! Every scheduler log recorded in this repository still reads and still
//! gives the decisions it gave.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of
//! om-sched). The logs are runs of the server on the M1 (`evidence/m1/`) and
//! the driver's fixture. `MORE=<folder>` adds logs from a folder, such as the
//! unpacked `evidence/m1/ts1c/fd0e237/runs/*.tar.gz`.

use om_ir::digest::Digest32;
use om_sched::log::{DecisionLog, InputLog};
use om_sched::policy::{policy_digest, FcfsLane, FcfsLazyLru, FcfsReuse, Policy};
use om_sched::replay::verify;
use std::path::{Path, PathBuf};

fn find(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            find(&p, out);
        } else if p.file_name().is_some_and(|n| n == "inputs.log") {
            out.push(p);
        }
    }
}

/// A log's head is the digest its last frame ends with.
fn read(p: &Path) -> (Vec<u8>, Digest32) {
    let b = std::fs::read(p).unwrap();
    let head = Digest32(b[b.len() - 32..].try_into().unwrap());
    (b, head)
}

#[test]
fn every_recorded_run_still_gives_its_decisions() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut logs = Vec::new();
    find(&root.join("evidence"), &mut logs);
    find(&root.join("crates/om-drive/tests/fixtures"), &mut logs);
    // Six runs of 2026-12-16 to 12-22 (ABI version 3) and the fixture (4).
    assert_eq!(logs.len(), 7, "{logs:?}");
    if let Ok(more) = std::env::var("MORE") {
        find(Path::new(&more), &mut logs);
    }
    for p in &logs {
        let (bytes, head) = read(p);
        let inputs = InputLog::decode_verified(&bytes, head).unwrap();
        let (bytes, head) = read(&p.with_file_name("decisions.log"));
        let decisions = DecisionLog::decode_verified(&bytes, head).unwrap();
        let made_with = inputs.receipts()[0].body().policy;
        let policies: [Box<dyn Policy>; 3] = [
            Box::new(FcfsLazyLru),
            Box::new(FcfsReuse),
            Box::new(FcfsLane),
        ];
        let policy = policies
            .into_iter()
            .find(|q| policy_digest(q.as_ref()) == made_with)
            .unwrap_or_else(|| panic!("{p:?}: made under policy {made_with}, not here"));
        verify(&inputs, &decisions, policy).unwrap_or_else(|e| panic!("{p:?}: {e}"));
    }
}
