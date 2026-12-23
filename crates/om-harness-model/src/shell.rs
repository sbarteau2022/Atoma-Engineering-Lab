//! The `shell` tool `om-loop` offers: `/bin/bash -o pipefail -c <script>`.
//!
//! With `/bin/sh -c`, `cargo test | tail` exits 0 whatever cargo did, so the
//! model is told `exit_code=0` for a failed check, and nothing that reads the
//! run later can tell a pass from a failure (ONE_MIND.md §8.4.31: 406 check
//! scripts in the 96 recorded sessions of corpus c3). `pipefail` gives a
//! pipeline the status of its last command that failed. `/bin/sh` is not
//! enough: it is dash on Debian and Ubuntu, which refuses the option.
//!
//! What it does not repair: `a; b`, `a || b` and a line break still let a later
//! command answer for an earlier one; the tool's description says to use `&&`.
//! What it costs: a command whose reader stops early (`| head`) can now end by
//! SIGPIPE, and the pipeline says 141 where it used to say 0. That errs toward
//! a visible failure, never toward a false pass.
//!
//! # The jail (finding F-C1, PR-COORD-1, 2026-12-23)
//!
//! `om-loop` runs this tool's commands in a jail (om-jail, Landlock): they
//! can change files only in `DIR/work` and `DIR/shell-tmp` (`$TMPDIR`), read
//! the system directories, and reach nothing else, so a run cannot read a
//! host checkout or write a shared start state. The system message
//! ([`JAILED_SYSTEM_OPENING`]) and the description ([`JAIL_NOTE`]) say so. A
//! machine without Landlock is refused at start. `--shell-read PATH` and
//! `--shell-write PATH` (each repeatable, absolute) grant more, e.g. a
//! toolchain. `--unjailed-shell` runs as before, with the system message and
//! description of before, byte for byte. All three are refused beside
//! `--no-builtin-tools`, and the paths beside `--unjailed-shell`.
//!
//! Provenance: written in this repository (2026-12-22, packet DIST). No source
//! file is carried.

use om_harness::ir::harness_loop::ProcessTool;
use std::process::{Command, Stdio};

pub const PROGRAM: &str = "/bin/bash";
pub const FIXED_ARGS: [&str; 3] = ["-o", "pipefail", "-c"];
pub const DESCRIPTION: &str = "Run a shell script with /bin/bash -o pipefail -c in a scratch directory. The result starts with exit_code=N, then the script's standard output. A pipeline fails when any command in it fails, so a check piped through tail still reports its own failure; exit_code=141 means the reader of a pipe, such as head, stopped early. Join commands with && when the later ones need the earlier ones to pass.";

/// Appended to the tool's description when the shell is jailed (finding
/// F-C1, 2026-12-23): the model is told where it is and what it cannot reach,
/// so a wall it meets is not a surprise. The path is not named: the plan
/// binds no run's absolute path.
pub const JAIL_NOTE: &str = " The script starts in the scratch directory and can change files only there and under $TMPDIR; it can read the system's programs and libraries, and nothing else on the machine.";

/// The system message's first sentence when the shell is jailed. Without the
/// jail it stays "You are a careful assistant working in a scratch
/// directory.", byte for byte.
pub const JAILED_SYSTEM_OPENING: &str = "You are a careful assistant working in a scratch directory, the shell's current directory; use paths relative to it.";

/// The tool of before 2026-12-22, for `--pre-pipefail-shell`.
pub const OLD_PROGRAM: &str = "/bin/sh";
pub const OLD_FIXED_ARGS: [&str; 1] = ["-c"];
pub const OLD_DESCRIPTION: &str = "Run a shell script with /bin/sh -c in a scratch directory. The result starts with exit_code=N, then the script's standard output.";

/// Whether a process tool runs its script with `pipefail` set, by its declared
/// program and arguments.
pub fn has_pipefail(tool: &ProcessTool) -> bool {
    tool.program == PROGRAM.as_bytes() && tool.fixed_args.iter().eq(FIXED_ARGS.map(str::as_bytes))
}

/// Runs a pipeline whose first command fails and refuses a machine where the
/// shell is missing or does not report it.
pub fn check() -> Result<(), String> {
    let status = Command::new(PROGRAM)
        .args(FIXED_ARGS)
        .arg("exit 7 | true")
        .env_clear()
        .stdin(Stdio::null())
        .status()
        .map_err(|e| format!("the shell tool needs {PROGRAM}: {e}"))?;
    if status.code() != Some(7) {
        return Err(format!(
            "{PROGRAM} {} did not report a failed command in a pipeline (wanted exit code 7, got {status}); a check piped through another command would read as a pass",
            FIXED_ARGS.join(" ")
        ));
    }
    Ok(())
}
