//! The served row kernel's per-thread state does not grow with the rows, and
//! `linear_rows` launches it once on every row of a pass.
//!
//! R-042 (PR-SPEC-S1, the M1 sitting at 659464b) found a verify pass of 8
//! rows costs 7.9 times one of 4 rows. The suspect (H-ROWS-SPILL, ONE_MIND.md
//! §6 under the block) was the thread state of `rt_qmv_rows`:
//! `x_thread[ROWS][..]`, `sum[ROWS]` and `result[ROWS][4]`, about 182
//! registers at 4 bits and 8 rows. On 2026-12-19 `linear_rows` was capped at
//! 4 rows a launch (`kQmvRowsPerCall`); on 2026-12-21 the kernel was rebuilt
//! instead: a thread holds the block's weights and one row of x at a time,
//! and the partial sums of one row block (`result[RB][4]`, RB =
//! `kQmvRowsBlock`), so a launch takes any number of rows and the cap is gone.
//! `kQmvRowsMax` stays: it is the pass grouping om-drive reads.
//!
//! No cloud build compiles Metal, so this test reads the header and the
//! executor as text and holds the structure: no per-thread array of the body
//! is dimensioned by `ROWS`, the launcher refuses no row count by a cap, and
//! `linear_rows` makes one launch with no per-call constant. Each check is
//! also run on planted faults, which it must refuse. Whether every row keeps
//! its bits on the GPU, and what the change costs, only the M1 shows;
//! `native/rt/tests/test_qmv_rows_emulated.cpp` runs the body on the CPU.
//!
//! Provenance: written in this repository (2026-12-19, engine thread);
//! rewritten 2026-12-21 for the rebuilt kernel; the check that weights are
//! unpacked once added 2026-12-22 (packet UNP).

use std::fs;
use std::path::Path;

fn read(rel: &str) -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"))
}

/// `constexpr int {name} = N;` stated exactly once, or why not.
fn constant(header: &str, name: &str) -> Result<i64, String> {
    let key = format!("constexpr int {name} = ");
    let hits: Vec<&str> = header
        .lines()
        .filter_map(|l| l.trim().strip_prefix(key.as_str()))
        .collect();
    match hits.as_slice() {
        [rest] => rest
            .strip_suffix(';')
            .and_then(|n| n.trim().parse().ok())
            .ok_or_else(|| format!("{name} is not a plain integer: {rest}")),
        _ => Err(format!(
            "{name} is stated {} times in rt_qmv_rows.h, not once",
            hits.len()
        )),
    }
}

/// The Metal body: the raw string of `rt_qmv_rows_body()`.
fn body(header: &str) -> Result<&str, String> {
    let start = header
        .find("return R\"METAL(")
        .ok_or("rt_qmv_rows.h holds no METAL raw string")?;
    let len = header[start..]
        .find(")METAL\"")
        .ok_or("the METAL raw string does not close")?;
    Ok(&header[start..start + len])
}

/// Every `thread` array of the body, as (line, its dimensions).
fn thread_arrays(body: &str) -> Vec<(String, Vec<String>)> {
    body.lines()
        .map(str::trim)
        .filter(|l| l.starts_with("thread ") && l.contains('['))
        .map(|l| {
            let decl = l.split('=').next().unwrap_or(l);
            let dims = decl
                .split('[')
                .skip(1)
                .map(|d| d.split(']').next().unwrap_or("").trim().to_string())
                .collect();
            (l.to_string(), dims)
        })
        .collect()
}

/// The thread state of the body is set by the width and the row block alone.
fn state_is_bounded(header: &str) -> Result<(), String> {
    let b = body(header)?;
    let arrays = thread_arrays(b);
    if arrays.is_empty() {
        return Err("the body declares no thread arrays".into());
    }
    for (line, dims) in &arrays {
        if dims.iter().any(|d| d.contains("ROWS")) {
            return Err(format!("a thread array is dimensioned by ROWS: {line}"));
        }
    }
    let rb_by_4 = ["RB".to_string(), "4".to_string()];
    if !arrays
        .iter()
        .any(|(l, d)| l.contains(" result[") && d.as_slice() == rb_by_4)
    {
        return Err("the partial sums are not result[RB][4]".into());
    }
    if !b.contains("m0 += RB * GROUP_BLOCKS") {
        return Err("the body does not step through the rows by row blocks".into());
    }
    let rb = constant(header, "kQmvRowsBlock")?;
    let groups = constant(header, "kQmvRowsGroupBlocks")?;
    if !(1..=8).contains(&rb) || !(1..=8).contains(&groups) {
        return Err(format!(
            "row block {rb} or blocks a threadgroup {groups} outside 1 to 8"
        ));
    }
    if !header.contains("{\"RB\", kQmvRowsBlock}") {
        return Err("the launcher does not pass kQmvRowsBlock as RB".into());
    }
    Ok(())
}

/// Weights become floats once a row block, before the rows stream through
/// them: the loop over the rows holds no mask and no conversion of a code
/// (packet UNP, ONE_MIND.md 8.4.27). An integer to float conversion costs an
/// M1 thread four multiply-adds, so one a row is most of the row's cost.
fn unpacked_once(header: &str) -> Result<(), String> {
    let b = body(header)?;
    let (_, rows) = b
        .split_once("for (int j = 0; j < RB; j++) {")
        .ok_or("the body has no loop over a row block")?;
    let (rows, _) = rows
        .split_once("ws += block_size")
        .ok_or("the loop over a row block does not end before the next block")?;
    for sign in ["half(", "wl[", "wh[", "0x0", "uint8_t", "uint16_t"] {
        if rows.contains(sign) {
            return Err(format!("a row unpacks weights again: {sign}"));
        }
    }
    if !rows.contains("codes[row][") {
        return Err("the rows do not read the unpacked codes".into());
    }
    Ok(())
}

/// The launcher refuses no row count by a cap, and no per-call cap is stated.
fn no_row_cap(header: &str) -> Result<(), String> {
    if header.contains("kQmvRowsPerCall") {
        return Err("rt_qmv_rows.h still states kQmvRowsPerCall".into());
    }
    let at = header
        .find("inline mlx::core::array rt_qmv_rows(")
        .ok_or("rt_qmv_rows.h defines no launcher")?;
    if !header[at..].contains("qmv_rows_refusal(call, std::numeric_limits<int>::max())") {
        return Err("the launcher refuses rows by a cap".into());
    }
    let max = constant(header, "kQmvRowsMax")?;
    if max < 2 {
        return Err(format!("kQmvRowsMax is {max}, below a pass of two"));
    }
    Ok(())
}

/// The body of `linear_rows` in the executor.
fn linear_rows(exec: &str) -> Result<&str, String> {
    let start = exec
        .find("mx::array linear_rows(")
        .ok_or("the executor defines no linear_rows")?;
    let len = exec[start..]
        .find("\n    }\n")
        .ok_or("linear_rows does not close")?;
    Ok(&exec[start..start + len])
}

/// On Metal `linear_rows` launches the kernel once, on every row. Off Metal
/// there is no row kernel and each row is a call of its own; that branch
/// returns first and is not looked at.
fn one_launch(exec: &str) -> Result<(), String> {
    let (_, body) = linear_rows(exec)?
        .split_once("\n        }\n")
        .filter(|(off_metal, _)| off_metal.contains("if (!rt::kMlxMetal) {"))
        .ok_or("linear_rows does not start with its branch off Metal")?;
    for word in ["kQmvRows", "for (", "mx::slice", "concatenate"] {
        if body.contains(word) {
            return Err(format!("linear_rows splits the rows ({word}):\n{body}"));
        }
    }
    if body.matches("rt_qmv_rows(").count() != 1 {
        return Err(format!(
            "linear_rows launches the kernel other than once:\n{body}"
        ));
    }
    if exec.matches("mx::array linear_rows(").count() != 1 {
        return Err("the executor defines linear_rows other than once".into());
    }
    if exec.matches("rt_qmv_rows(").count() != 1 {
        return Err("the row kernel is launched from somewhere other than linear_rows".into());
    }
    Ok(())
}

#[test]
fn the_thread_state_does_not_grow_with_the_rows() {
    let header = read("native/rt/rt_qmv_rows.h");
    state_is_bounded(&header).unwrap();
    assert_eq!(constant(&header, "kQmvRowsBlock"), Ok(4));
    assert_eq!(constant(&header, "kQmvRowsGroupBlocks"), Ok(4));
}

#[test]
fn the_weights_are_unpacked_once_for_a_row_block() {
    let header = read("native/rt/rt_qmv_rows.h");
    unpacked_once(&header).unwrap();
    let fault = header.replacen(
        "accum += x_thread[i] * codes[row][i];",
        "accum += x_thread[i] * wl[i];",
        1,
    );
    assert_ne!(fault, header, "the plant site is gone");
    assert!(unpacked_once(&fault)
        .unwrap_err()
        .contains("unpacks weights again"));
}

#[test]
fn a_launch_takes_any_rows_and_a_pass_groups_eight() {
    let header = read("native/rt/rt_qmv_rows.h");
    no_row_cap(&header).unwrap();
    assert_eq!(constant(&header, "kQmvRowsMax"), Ok(8));
}

#[test]
fn linear_rows_launches_once() {
    one_launch(&read("native/rt/rt_mlx_model_executor.cpp")).unwrap();
}

#[test]
fn planted_faults_are_refused() {
    let header = read("native/rt/rt_qmv_rows.h");
    let exec = read("native/rt/rt_mlx_model_executor.cpp");
    let plant = |text: &str, from: &str, to: &str| {
        assert!(text.contains(from), "the plant site is gone: {from}");
        text.replacen(from, to, 1)
    };
    // The old state: every row of x, and every row's partial sums.
    let fault = plant(
        &header,
        "thread float x_thread[values_per_thread];",
        "thread float x_thread[ROWS][values_per_thread];",
    );
    assert!(state_is_bounded(&fault)
        .unwrap_err()
        .contains("dimensioned by ROWS"));
    let fault = plant(
        &header,
        "thread float result[RB][4] = {{0}};",
        "thread float result[ROWS][4] = {{0}};",
    );
    assert!(state_is_bounded(&fault)
        .unwrap_err()
        .contains("dimensioned by ROWS"));
    // The per-call cap back in the header.
    let fault = plant(
        &header,
        "constexpr int kQmvRowsMax = 8;",
        "constexpr int kQmvRowsMax = 8;\nconstexpr int kQmvRowsPerCall = 4;",
    );
    assert!(no_row_cap(&fault).unwrap_err().contains("kQmvRowsPerCall"));
    // The launcher refusing rows above the pass grouping.
    let fault = plant(
        &header,
        "qmv_rows_refusal(call, std::numeric_limits<int>::max())",
        "qmv_rows_refusal(call, kQmvRowsMax)",
    );
    assert!(no_row_cap(&fault).unwrap_err().contains("by a cap"));
    // linear_rows splitting the rows again.
    let fault = plant(
        &exec,
        "        return mx::reshape(rt_qmv_rows(",
        "        for (int at = 0; at < N; at += 4) {}\n        return mx::reshape(rt_qmv_rows(",
    );
    assert!(one_launch(&fault).unwrap_err().contains("splits the rows"));
}
