//! Automatic aggregation (packet AGG-1, ONE_MIND.md §8.4.72): the report of
//! every closed run and every closed dispatch is compiled by the harness
//! itself, with no person and no model asking for it.
//!
//! Stewart, 2026-12-25 19:35Z: telemetry, observability and decision-log
//! tracking, "and that auto aggregation is non negotiable". Before this
//! packet `om-report compile` (packet REPORT) ran only when a person typed
//! it, so a run nobody compiled left no report.
//!
//! # What happens
//!
//! When `om-loop` (a run, a template run, an `acp` session's run) or
//! `om-loop dispatch` returns, and its folder holds a written record, the
//! program `om-report` that stands beside the running `om-loop` is started
//! as `om-report compile RUN --out RUN.report`. Its folder is the sibling
//! [`report_dir`]: the report is never written into the record it is made
//! from (`om-report` refuses that), and nothing is added to the run's own
//! folder, so the record and its seal are the same bytes with or without a
//! report.
//!
//! - **The model cannot manage it.** It runs after the loop has returned,
//!   in the harness's process tree, outside every jail, with an empty
//!   environment (a run's environment can hold a bearer token, finding
//!   HC-3). No tool, plan option or reply reaches it, and there is no
//!   option that turns it off.
//! - **It fails loud.** No `om-report` beside `om-loop`, a compile that is
//!   refused, or a report folder that is already there ends the command in
//!   an error that names the cause, with exit status 4 when the command
//!   itself held ([`exit_code`]); the record stays as written and sealed,
//!   and nothing of it is voided. A run that itself failed is still
//!   compiled when it left a record (`om-report` marks it unfinished).
//! - **A dispatch is compiled whole.** A slice's run (`--slice`) is not
//!   compiled on its own: per-agent logs compile only after the
//!   principal's final submission is sealed (TEL-1); the dispatch's report
//!   holds every slice. A later `om-loop govern review` or `govern
//!   integrate` compiles it again, beside the first ([`after_govern`]). `om-report` verifies the dispatch by `dispatch
//!   verify`'s own code before it reports a byte of it.
//! - **A server's record is not joined.** `--record SERVER_DIR` names the
//!   server that answered a sealed run; the harness does not know that
//!   folder, so the automatic report has no steps. `om-report compile`
//!   by hand with `--record`, into another folder, adds them.
//!
//! Provenance: written in this repository (packet AGG-1, 2026-12-25). No
//! source file is carried.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// What every refusal of this module begins with.
const PREFIX: &str = "automatic aggregation: ";

/// The program that compiles a report (crate `om-report`).
pub const PROGRAM: &str = "om-report";

/// The price list an automatic report is priced by, when it stands beside
/// `om-report` (packet ENERGY-1).
pub const PRICES: &str = "om-prices.txt";

/// What follows a record's folder name in its report's folder name.
pub const SUFFIX: &str = ".report";

/// The folder the report of the record in `dir` is written to: the sibling
/// `NAME.report`. `None` when `dir` has no last part to name it by.
pub fn report_dir(dir: &Path) -> Option<PathBuf> {
    let name = dir.file_name()?;
    let mut sibling = name.to_os_string();
    sibling.push(SUFFIX);
    Some(dir.with_file_name(sibling))
}

/// Where `om-report` must stand: beside the program that is running.
pub fn program_path() -> Result<PathBuf, String> {
    let me =
        std::env::current_exe().map_err(|e| format!("{PREFIX}cannot name this program: {e}"))?;
    let dir = me
        .parent()
        .ok_or_else(|| format!("{PREFIX}this program ({}) has no folder", me.display()))?;
    Ok(dir.join(PROGRAM))
}

/// Whether `dir` holds a record to report: a run leaves `run.txt` once it
/// is written (and `plan.bin` from its start), a dispatch its
/// `dispatch.record`. A command that stopped before writing either left
/// nothing to aggregate.
pub fn holds_record(dir: &Path) -> bool {
    ["run.txt", "plan.bin", "dispatch.record"]
        .iter()
        .any(|f| dir.join(f).is_file())
}

/// Compiles the report of the closed record in `dir` with the `om-report`
/// beside this program, into [`report_dir`]. Returns the line a person
/// reads: `report: DIR sums=HEX`.
pub fn compile(dir: &Path) -> Result<String, String> {
    compile_with(&program_path()?, dir)
}

/// [`compile`] with the program named (tests name the one cargo built).
pub fn compile_with(program: &Path, dir: &Path) -> Result<String, String> {
    if !program.is_file() {
        return Err(format!(
            "{PREFIX}{} is not there; om-loop needs om-report beside it (build both: cargo build -p om-harness-model -p om-report)",
            program.display()
        ));
    }
    let run = std::path::absolute(dir)
        .map_err(|e| format!("{PREFIX}cannot name {}: {e}", dir.display()))?;
    let out = report_dir(&run).ok_or_else(|| {
        format!(
            "{PREFIX}{} has no name to put a report beside",
            run.display()
        )
    })?;
    compile_into(program, &run, &out)
}

/// Compiles the report of the closed record `run` (an absolute path) into
/// `out` with `program`.
fn compile_into(program: &Path, run: &Path, out: &Path) -> Result<String, String> {
    if !program.is_file() {
        return Err(format!(
            "{PREFIX}{} is not there; om-loop needs om-report beside it (build both: cargo build -p om-harness-model -p om-report)",
            program.display()
        ));
    }
    let mut cmd = Command::new(program);
    cmd.env_clear()
        .arg("compile")
        .arg(run)
        .arg("--out")
        .arg(out);
    // Packet ENERGY-1: a price list beside the programs prices every
    // automatic report; without one the cost is absent with that reason.
    let prices = program.with_file_name(PRICES);
    if prices.is_file() {
        cmd.arg("--prices").arg(&prices);
    }
    let done = cmd
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("{PREFIX}cannot start {}: {e}", program.display()))?;
    let said = String::from_utf8_lossy(&done.stdout);
    if !done.status.success() {
        return Err(format!(
            "{PREFIX}om-report refused the record in {} (status={}): {}",
            run.display(),
            done.status,
            String::from_utf8_lossy(&done.stderr).trim()
        ));
    }
    let sums = said
        .trim()
        .strip_prefix("compiled: ")
        .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| {
            format!(
                "{PREFIX}om-report said {:?}, not the digest of a compiled report",
                said.trim()
            )
        })?;
    Ok(format!("report: {} sums={sums}", out.display()))
}

/// The exit status of a command that ended in `why`: 4 when the command
/// itself held and only its report failed (the record stands as written and
/// sealed, and nothing of it is voided), else 1.
pub fn exit_code(why: &str) -> u8 {
    if why.starts_with(PREFIX) {
        4
    } else {
        1
    }
}

/// Packet DEC-1: after `om-loop govern review` or `govern integrate` added
/// an entry to the governed record of the dispatch in `dir`, its report is
/// compiled again, into `NAME.report.govern-N` (N = the governed record's
/// entries), since the record it is made from has grown: the report made
/// at close stays as it was, and each later stage has its own. `said` is
/// the command's own answer, given back with the report's line after it.
pub fn after_govern(dir: &Path, said: String) -> Result<String, String> {
    let n = crate::govern::read_bodies(dir)?.len();
    let run = std::path::absolute(dir)
        .map_err(|e| format!("{PREFIX}cannot name {}: {e}", dir.display()))?;
    let base = report_dir(&run).ok_or_else(|| {
        format!(
            "{PREFIX}{} has no name to put a report beside",
            run.display()
        )
    })?;
    let mut name = base.into_os_string();
    name.push(format!(".govern-{n}"));
    let line = compile_into(&program_path()?, &run, Path::new(&name))?;
    Ok(format!("{said}{line}\n"))
}

/// The end of a command that wrote (or tried to write) a record in `dir`:
/// its own result, then the report. `skip` is true for a dispatch's slice.
/// The report's line is printed to standard error so a command's standard
/// output (a dispatch summary, an ACP stream) is unchanged.
pub fn at_close<T>(dir: &Path, skip: bool, result: Result<T, String>) -> Result<T, String> {
    if skip || !holds_record(dir) {
        return result;
    }
    let report = compile(dir);
    match (result, report) {
        (Ok(v), Ok(line)) => {
            eprintln!("{line}");
            Ok(v)
        }
        (Ok(_), Err(why)) => Err(why),
        (Err(run), Ok(line)) => {
            eprintln!("{line}");
            Err(run)
        }
        (Err(run), Err(why)) => Err(format!("{run}; and {why}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_report_is_a_sibling_never_inside() {
        let r = report_dir(Path::new("/tmp/runs/a")).unwrap();
        assert_eq!(r, PathBuf::from("/tmp/runs/a.report"));
        assert!(!r.starts_with("/tmp/runs/a/"));
        assert!(report_dir(Path::new("/")).is_none());
    }

    #[test]
    fn a_missing_program_is_refused_by_name() {
        let tmp = std::env::temp_dir().join("agg-1-missing");
        let why = compile_with(&tmp.join("om-report"), &tmp).unwrap_err();
        assert!(why.contains("is not there"), "{why}");
        assert!(why.contains("cargo build -p om-harness-model -p om-report"));
    }

    #[test]
    fn nothing_written_means_nothing_to_aggregate() {
        let tmp = std::env::temp_dir().join(format!("agg-1-empty-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        assert!(!holds_record(&tmp));
        let r: Result<u8, String> = at_close(&tmp, false, Ok(7));
        assert_eq!(r, Ok(7));
        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
