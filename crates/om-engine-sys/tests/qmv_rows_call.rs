//! The served path launches the row kernel at most four rows at a time.
//!
//! R-042 (PR-SPEC-S1, the M1 sitting at 659464b) found a verify pass of 8
//! rows costs 7.9 times one of 4 rows, each row past 4 adding about 55 ms
//! at either width and context. The suspect is the 8-row instance of
//! `rt_qmv_rows` (hypothesis H-ROWS-SPILL, ONE_MIND.md §6 under the block),
//! so `linear_rows` launches it `kQmvRowsPerCall` = 4 rows at a time while a
//! pass still groups up to `kQmvRowsMax` = 8 rows (the pass rule om-drive
//! reads from the same header). No cloud build compiles the MLX executor, so
//! this test reads the header and the executor as text and holds the
//! structure: the two constants, and `linear_rows` stepping by the per-call
//! cap and never by the pass cap. Whether the cap removes the cliff, and
//! whether every row keeps its bits, is shown only by the M1.
//!
//! Provenance: written in this repository (2026-12-19, engine thread).

use std::fs;
use std::path::Path;

fn read(rel: &str) -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"))
}

fn constant(header: &str, name: &str) -> i64 {
    let key = format!("constexpr int {name} = ");
    let hits: Vec<i64> = header
        .lines()
        .filter_map(|l| l.trim().strip_prefix(key.as_str()))
        .map(|rest| {
            rest.strip_suffix(';')
                .and_then(|n| n.trim().parse().ok())
                .unwrap_or_else(|| panic!("{name} is not a plain integer: {rest}"))
        })
        .collect();
    assert_eq!(
        hits.len(),
        1,
        "{name} is stated exactly once in rt_qmv_rows.h"
    );
    hits[0]
}

/// The body of `linear_rows` in the executor.
fn linear_rows(exec: &str) -> &str {
    let start = exec
        .find("mx::array linear_rows(")
        .expect("the executor defines linear_rows");
    let end = start + exec[start..].find("\n    }\n").expect("linear_rows closes");
    &exec[start..end]
}

#[test]
fn a_launch_takes_four_rows_and_a_pass_groups_eight() {
    let header = read("native/rt/rt_qmv_rows.h");
    assert_eq!(constant(&header, "kQmvRowsPerCall"), 4);
    assert_eq!(constant(&header, "kQmvRowsMax"), 8);
    assert!(header.contains("static_assert(kQmvRowsPerCall >= 1 && kQmvRowsPerCall <= kQmvRowsMax"));
}

#[test]
fn linear_rows_steps_by_the_per_call_cap_only() {
    let exec = read("native/rt/rt_mlx_model_executor.cpp");
    let body = linear_rows(&exec);
    assert!(
        body.contains("at += kQmvRowsPerCall"),
        "linear_rows steps by kQmvRowsPerCall:\n{body}"
    );
    assert!(
        body.contains("at + kQmvRowsPerCall"),
        "a launch ends kQmvRowsPerCall rows on:\n{body}"
    );
    assert!(
        body.contains("N <= kQmvRowsPerCall ? flat"),
        "one launch takes the whole x only up to the cap:\n{body}"
    );
    assert!(
        !body.contains("kQmvRowsMax"),
        "linear_rows no longer launches by the pass cap:\n{body}"
    );
    // There is one linear_rows; nothing else launches the row kernel on the served path.
    assert_eq!(exec.matches("mx::array linear_rows(").count(), 1);
    assert_eq!(
        exec.matches("rt_qmv_rows(").count(),
        1,
        "the row kernel is launched from linear_rows alone"
    );
}
