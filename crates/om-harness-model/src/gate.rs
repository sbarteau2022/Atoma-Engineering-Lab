//! The test-command gate (packet COORD-4): the finish verifier
//! `--verifier test_command`, which runs one command in the run's workspace
//! and passes a `finish` only when that command exits with status 0 within
//! its wall. It is the gate PR-COORD-1 needs (card
//! `evidence/review/coord-r22.txt` section 7): coding tasks whose check is a
//! test that fails before the fix and passes after it.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-4. No
//! source file is carried.
//!
//! # The gate file (`--gate FILE`)
//!
//! Text, our own grammar, every line ending in a line feed:
//!
//! ```text
//! om-loop gate v1
//! program NAME          once: an absolute path, or a bare name looked up
//!                       on the gate's PATH (below)
//! arg TEXT              repeatable, in order: one argument each
//! wall-seconds N        once: 1 to 86400
//! env KEY=VALUE         repeatable: a variable of the command's environment
//! inherit KEY           repeatable: the variable KEY of om-loop's own
//!                       environment, which must be set
//! expect-output TEXT    repeatable: text the combined output must hold
//! protect PATH HEX      repeatable: a workspace file (relative, no `.` or
//!                       `..`) whose SHA-256 must still be HEX when the gate
//!                       runs; the task's tests, so a model cannot pass by
//!                       weakening them (packet COORD-4 audit)
//! ```
//!
//! The header is the first line; the other lines come in any order. A
//! variable is named once across `env` and `inherit`. An argument and an
//! expected text are not empty and hold no control character.
//!
//! # Argv only, never a shell
//!
//! The command is spawned with its arguments directly
//! (`std::process::Command`), never through a shell: a check piped through
//! another command hides whether it passed, because a pipe's status is its
//! last command's. So the file is refused, naming the reason, when:
//!
//! - the program is a shell (its last path component is one of
//!   [`SHELLS`]) or `env` (whose job the `env` lines do, and which would
//!   start any program, a shell included);
//! - an argument is a shell and a later one is `-c` (a wrapper such as
//!   `timeout 60 bash -c ...`);
//! - an argument is `-c` and any argument holds `|`.
//!
//! # How it runs (the run's confinement where it applies)
//!
//! As the run's process executor runs a command
//! (`om_harness::ProcessExecutor`): in one directory (here the run's
//! workspace), with a cleared environment plus exactly the variables named
//! (PATH is the executor's `/usr/bin:/bin:/usr/local/bin` unless the gate
//! names PATH), no stdin, a wall after which the process is killed. Two
//! differences, both stated: the executor drops stderr and the gate keeps
//! it, because a failing build reports on stderr and the findings must show
//! it (stdout and stderr share one pipe, so their order is the order they
//! were written); and the command runs in a process group of its own, which
//! is killed whole at the wall (`/bin/kill -KILL -- -PGID`), because a test
//! runner starts children of its own. The executor itself is not reused:
//! it has no combined output and no group kill. Only the last 8 KiB of
//! output are kept; the count of all bytes is reported.
//!
//! # The verdict
//!
//! Pass: the process exited with status 0 within the wall, the kept
//! output (its last 8 KiB) holds every `expect-output` text, and every
//! `protect` file still had its digest before the command ran. An expected
//! text guards a test filter that matches nothing (a test runner exits 0
//! having run no test) and a test renamed away. Anything else is Fail, whose
//! findings (shown to the model) begin `exit=` with the status (`exit=1`,
//! `exit=signal 9`, `exit=wall 600s`), name any expected text that is
//! missing and any protected file that is changed or missing, and end with
//! the last 8 KiB of combined output. A program that
//! cannot be started is an error of the port, not a verdict: the run fails
//! loud.
//!
//! # Identity
//!
//! The gate file's SHA-256 is printed on `run.txt`'s `gate:` line. The plan
//! carries the verifier only by name (`FinishVerifier { name }`, 1 to 64
//! bytes of `[A-Za-z0-9_-]`); there is no slot for a digest, so two runs
//! with different gates and otherwise the same plan have the same plan
//! digest. The digest is in `run.txt`, not in the plan.
//!
//! # Replay
//!
//! Replay never runs the gate: the loop stores every verifier answer by
//! digest and the replay's verifier reads them back in order
//! (the recorded verifier of `om_harness::agent::replay`).

use crate::dispatch::{decimal, digest_from_hex};
use om_harness::{sha256, VerifierPort, VerifyAnswer};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::ffi::OsString;
use std::io::Read;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// The verifier's name in the plan and on the command line.
pub const TEST_COMMAND: &str = "test_command";

/// The first line of a gate file.
pub const GATE_HEADER: &[u8] = b"om-loop gate v1\n";

/// Program names the gate refuses as a shell.
pub const SHELLS: [&str; 11] = [
    "sh", "bash", "dash", "zsh", "ksh", "mksh", "ash", "fish", "csh", "tcsh", "busybox",
];

/// The PATH of the run's process executor, the gate's unless it names one.
pub const EXECUTOR_PATH: &str = "/usr/bin:/bin:/usr/local/bin";

/// The most bytes of output the findings carry: the last 8 KiB.
pub const OUTPUT_TAIL_BYTES: usize = 8192;

/// The longest wall a gate may give.
pub const MAX_GATE_WALL_SECONDS: u64 = 86_400;

/// After the process exits, how long the output pipe is waited for while a
/// child of it still holds the pipe open.
const DRAIN_GRACE: Duration = Duration::from_secs(2);

/// How often the process is looked at.
const POLL: Duration = Duration::from_millis(5);

/// A gate file as read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gate {
    /// The `program` line, as written.
    pub program: String,
    pub args: Vec<String>,
    /// 1 to [`MAX_GATE_WALL_SECONDS`].
    pub wall_seconds: u64,
    /// `env` lines, in order.
    pub env: Vec<(String, String)>,
    /// `inherit` lines, in order.
    pub inherit: Vec<String>,
    /// `expect-output` lines, in order.
    pub expect: Vec<String>,
    /// `protect` lines, in order: a workspace file and the SHA-256 it must
    /// still have when the gate runs (the task's tests, so that a model
    /// cannot pass the gate by weakening them).
    pub protect: Vec<(String, Digest32)>,
    /// SHA-256 of the file's bytes.
    pub digest: Digest32,
}

fn fault(what: &str, line: usize) -> String {
    format!("the gate file: {what} (line {line})")
}

fn plain(text: &str) -> bool {
    !text.is_empty() && !text.chars().any(char::is_control)
}

fn env_key_ok(key: &str) -> bool {
    !key.is_empty()
        && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && !key.as_bytes()[0].is_ascii_digit()
}

/// The last path component of `text`.
fn base_name(text: &str) -> &str {
    text.rsplit('/').next().unwrap_or(text)
}

/// Refuses an argument list that would hand the check to a shell (the
/// module text). `program` is the `program` line.
pub fn refuse_shell(program: &str, args: &[String]) -> Result<(), String> {
    let name = base_name(program);
    if SHELLS.contains(&name) {
        return Err(format!(
            "the gate file: the program {program:?} is a shell; a gate runs one command by its argument list, never through a shell, because a check piped through another command hides whether it passed"
        ));
    }
    if name == "env" {
        return Err(format!(
            "the gate file: the program {program:?} is env, which starts any program (a shell included); name the program itself and give its variables on env lines"
        ));
    }
    for (i, a) in args.iter().enumerate() {
        if SHELLS.contains(&base_name(a)) && args[i + 1..].iter().any(|b| b == "-c") {
            return Err(format!(
                "the gate file: argument {} is the shell {a:?} followed by -c; a gate never runs its check through a shell",
                i + 1
            ));
        }
    }
    if args.iter().any(|a| a == "-c") {
        if let Some(a) = args.iter().find(|a| a.contains('|')) {
            return Err(format!(
                "the gate file: the argument {a:?} holds | beside a -c argument: a command string with a pipe hides the checked command's exit status"
            ));
        }
    }
    Ok(())
}

/// Reads a gate file (the module text).
pub fn parse_gate(bytes: &[u8]) -> Result<Gate, String> {
    if !bytes.starts_with(GATE_HEADER) {
        return Err(fault(
            "the file does not begin with the line \"om-loop gate v1\"",
            1,
        ));
    }
    let text = std::str::from_utf8(bytes).map_err(|_| fault("the file is not UTF-8", 1))?;
    if !text.ends_with('\n') {
        return Err(fault(
            "the last line does not end in a line feed",
            text.lines().count(),
        ));
    }
    let mut program: Option<String> = None;
    let mut args = Vec::new();
    let mut wall: Option<u64> = None;
    let mut env: Vec<(String, String)> = Vec::new();
    let mut inherit: Vec<String> = Vec::new();
    let mut expect = Vec::new();
    let mut protect: Vec<(String, Digest32)> = Vec::new();
    for (i, line) in text.lines().enumerate().skip(1) {
        let n = i + 1;
        let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
        match word {
            "program" => {
                if program.is_some() {
                    return Err(fault("program is given twice", n));
                }
                if !plain(rest) {
                    return Err(fault(
                        "the program is empty or holds a control character",
                        n,
                    ));
                }
                if !rest.starts_with('/') && rest.contains('/') {
                    return Err(fault(
                        "the program is neither an absolute path nor a bare name looked up on PATH",
                        n,
                    ));
                }
                program = Some(rest.to_string());
            }
            "arg" => {
                if !plain(rest) {
                    return Err(fault(
                        "an argument is empty or holds a control character",
                        n,
                    ));
                }
                args.push(rest.to_string());
            }
            "wall-seconds" => {
                if wall.is_some() {
                    return Err(fault("wall-seconds is given twice", n));
                }
                wall = Some(
                    decimal(rest.as_bytes())
                        .filter(|w| (1..=MAX_GATE_WALL_SECONDS).contains(w))
                        .ok_or_else(|| {
                            fault(
                                "wall-seconds is not a decimal from 1 to 86400 with no leading zero",
                                n,
                            )
                        })?,
                );
            }
            "env" | "inherit" => {
                let (key, value) = if word == "env" {
                    let Some((k, v)) = rest.split_once('=') else {
                        return Err(fault("an env line is not `env KEY=VALUE`", n));
                    };
                    (k, Some(v))
                } else {
                    (rest, None)
                };
                if !env_key_ok(key) {
                    return Err(fault("a variable's name is not [A-Za-z_][A-Za-z0-9_]*", n));
                }
                if value.is_some_and(|v| v.contains('\0')) {
                    return Err(fault("a variable's value holds NUL", n));
                }
                if env.iter().any(|(k, _)| k == key) || inherit.iter().any(|k| k == key) {
                    return Err(fault("a variable is named twice", n));
                }
                match value {
                    Some(v) => env.push((key.to_string(), v.to_string())),
                    None => inherit.push(key.to_string()),
                }
            }
            "expect-output" => {
                if !plain(rest) {
                    return Err(fault(
                        "an expected output is empty or holds a control character",
                        n,
                    ));
                }
                expect.push(rest.to_string());
            }
            "protect" => {
                let (path, hex) = rest.rsplit_once(' ').unwrap_or((rest, ""));
                let digest = digest_from_hex(hex).ok_or_else(|| {
                    fault("a protect line is not a path and a 64-digit SHA-256", n)
                })?;
                if !plain(path)
                    || path.starts_with('/')
                    || path
                        .split('/')
                        .any(|c| c.is_empty() || c == "." || c == "..")
                {
                    return Err(fault(
                        "a protected path is not relative inside the workspace",
                        n,
                    ));
                }
                if protect.iter().any(|(p, _)| p == path) {
                    return Err(fault("a path is protected twice", n));
                }
                protect.push((path.to_string(), digest));
            }
            _ => return Err(fault(
                "a line is not program, arg, wall-seconds, env, inherit, expect-output or protect",
                n,
            )),
        }
    }
    let Some(program) = program else {
        return Err(fault("program is not given", text.lines().count()));
    };
    let Some(wall_seconds) = wall else {
        return Err(fault("wall-seconds is not given", text.lines().count()));
    };
    refuse_shell(&program, &args)?;
    Ok(Gate {
        program,
        args,
        wall_seconds,
        env,
        inherit,
        expect,
        protect,
        digest: sha256(bytes),
    })
}

/// How the command ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateExit {
    /// It exited with this status.
    Code(i32),
    /// A signal ended it.
    Signal(i32),
    /// The wall passed; it was killed.
    Wall,
}

/// One run of the command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GateRun {
    pub exit: GateExit,
    /// The last [`OUTPUT_TAIL_BYTES`] bytes of combined output.
    pub tail: Vec<u8>,
    /// All bytes the command wrote.
    pub total: u64,
    /// `expect-output` texts the output does not hold.
    pub missing: Vec<String>,
    /// Protected files that are missing or no longer hold their digest.
    pub changed: Vec<String>,
}

impl GateRun {
    /// Whether the gate passed: status 0, within the wall, every expected
    /// text present, every protected file unchanged.
    pub fn passed(&self) -> bool {
        self.exit == GateExit::Code(0) && self.missing.is_empty() && self.changed.is_empty()
    }
}

/// A gate made ready to run in one directory: its environment resolved and
/// its program found.
#[derive(Clone, Debug)]
pub struct ReadyGate {
    pub gate: Gate,
    /// The workspace, absolute.
    pub dir: PathBuf,
    /// The program, absolute.
    pub program: PathBuf,
    /// The whole environment, in order: PATH first unless the gate names it.
    pub env: Vec<(String, String)>,
}

/// Resolves the gate against `dir` and `lookup` (om-loop's own environment,
/// for `inherit`): every inherited variable must be set, the directory must
/// exist, and the program must be an executable file.
pub fn ready(
    gate: Gate,
    dir: &Path,
    lookup: &dyn Fn(&str) -> Option<OsString>,
) -> Result<ReadyGate, String> {
    let dir = std::fs::canonicalize(dir)
        .map_err(|e| format!("the gate's workspace {}: {e}", dir.display()))?;
    if !dir.is_dir() {
        return Err(format!(
            "the gate's workspace {} is not a directory",
            dir.display()
        ));
    }
    let mut env: Vec<(String, String)> = Vec::new();
    let named =
        |k: &str| gate.env.iter().any(|(e, _)| e == k) || gate.inherit.iter().any(|e| e == k);
    if !named("PATH") {
        env.push(("PATH".to_string(), EXECUTOR_PATH.to_string()));
    }
    env.extend(gate.env.iter().cloned());
    for key in &gate.inherit {
        let value = lookup(key).ok_or_else(|| {
            format!("the gate file inherits {key}, which is not set in om-loop's environment")
        })?;
        let value = value
            .into_string()
            .map_err(|_| format!("the gate file inherits {key}, whose value is not UTF-8"))?;
        if value.contains('\0') {
            return Err(format!(
                "the gate file inherits {key}, whose value holds NUL"
            ));
        }
        env.push((key.clone(), value));
    }
    let program = if gate.program.starts_with('/') {
        PathBuf::from(&gate.program)
    } else {
        let path = env
            .iter()
            .find(|(k, _)| k == "PATH")
            .map(|(_, v)| v.clone())
            .unwrap_or_default();
        path.split(':')
            .filter(|d| d.starts_with('/'))
            .map(|d| Path::new(d).join(&gate.program))
            .find(|p| executable(p))
            .ok_or_else(|| {
                format!(
                    "the gate's program {:?} is on none of the absolute directories of its PATH {path:?}",
                    gate.program
                )
            })?
    };
    if !executable(&program) {
        return Err(format!(
            "the gate's program {} is not an executable file",
            program.display()
        ));
    }
    Ok(ReadyGate {
        gate,
        dir,
        program,
        env,
    })
}

/// The digest of the file a protected path names, read in pieces. A link is
/// followed, as it is when the file is named; a pipe or device is refused
/// without waiting at it.
fn digest_of(path: &Path) -> std::io::Result<Digest32> {
    let file = om_harness::open_to_read(&std::fs::canonicalize(path)?, u64::MAX)?;
    Ok(crate::tree::hashed(file, &mut std::io::sink())?.1)
}

fn executable(p: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

/// Kills the process group `pgid` whole. The group leader may be gone
/// already; its children are what this is for.
fn kill_group(pgid: u32) {
    // Best effort: a group with no member left makes kill exit non-zero,
    // which is the outcome wanted.
    let _ = Command::new("/bin/kill")
        .args(["-KILL", "--", &format!("-{pgid}")])
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

impl ReadyGate {
    /// Runs the command once (the module text). `Err`: it could not be
    /// started or watched.
    pub fn run(&self) -> Result<GateRun, String> {
        // The protected files are read before the command runs, so that
        // nothing the command does can hide a change the model made.
        let changed: Vec<String> = self
            .gate
            .protect
            .iter()
            .filter(|(path, want)| digest_of(&self.dir.join(path)).ok() != Some(*want))
            .map(|(path, _)| path.clone())
            .collect();
        let (mut reader, writer) =
            std::io::pipe().map_err(|e| format!("the gate: cannot make the output pipe: {e}"))?;
        let writer2 = writer
            .try_clone()
            .map_err(|e| format!("the gate: cannot share the output pipe: {e}"))?;
        let mut cmd = Command::new(&self.program);
        cmd.args(&self.gate.args)
            .current_dir(&self.dir)
            .env_clear()
            .envs(self.env.iter().map(|(k, v)| (k, v)))
            .stdin(Stdio::null())
            .stdout(writer)
            .stderr(writer2)
            .process_group(0);
        let spawned = cmd.spawn();
        // The parent's ends of the pipe close with the command, so the
        // reader sees the end when the process and its children are done.
        drop(cmd);
        let mut child = spawned
            .map_err(|e| format!("the gate: cannot start {}: {e}", self.program.display()))?;
        let pgid = child.id();
        let (tx, rx) = mpsc::channel::<(Vec<u8>, u64)>();
        thread::Builder::new()
            .spawn(move || {
                let mut tail: Vec<u8> = Vec::new();
                let mut total = 0u64;
                let mut buf = [0u8; 8192];
                loop {
                    match reader.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            total += n as u64;
                            tail.extend_from_slice(&buf[..n]);
                            if tail.len() > 2 * OUTPUT_TAIL_BYTES {
                                tail.drain(..tail.len() - OUTPUT_TAIL_BYTES);
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(_) => break,
                    }
                }
                if tail.len() > OUTPUT_TAIL_BYTES {
                    tail.drain(..tail.len() - OUTPUT_TAIL_BYTES);
                }
                // Nobody listening means the run is over.
                tx.send((tail, total)).ok();
            })
            .map_err(|e| format!("the gate: cannot start the output reader: {e}"))?;
        let deadline = Instant::now() + Duration::from_secs(self.gate.wall_seconds);
        let exit = loop {
            match child
                .try_wait()
                .map_err(|e| format!("the gate: cannot wait for the command: {e}"))?
            {
                Some(status) => {
                    use std::os::unix::process::ExitStatusExt;
                    break match (status.code(), status.signal()) {
                        (Some(c), _) => GateExit::Code(c),
                        (None, Some(s)) => GateExit::Signal(s),
                        (None, None) => GateExit::Signal(0),
                    };
                }
                None if Instant::now() >= deadline => {
                    kill_group(pgid);
                    child.kill().ok();
                    child
                        .wait()
                        .map_err(|e| format!("the gate: cannot reap the command: {e}"))?;
                    break GateExit::Wall;
                }
                None => thread::sleep(POLL),
            }
        };
        // The output: a child the command left may still hold the pipe; it
        // is given a short grace, then its group is killed.
        let got = match rx.recv_timeout(DRAIN_GRACE) {
            Ok(got) => got,
            Err(_) => {
                kill_group(pgid);
                rx.recv_timeout(DRAIN_GRACE).map_err(|_| {
                    "the gate: the output pipe is still held open after the process group was killed"
                        .to_string()
                })?
            }
        };
        let (tail, total) = got;
        // The expected texts are looked for in what is kept: the last 8 KiB,
        // where a test runner prints its verdicts. A text written earlier
        // than that is missing.
        let missing = missing_in(&tail, &self.gate.expect);
        Ok(GateRun {
            exit,
            tail,
            total,
            missing,
            changed,
        })
    }
}

fn missing_in(tail: &[u8], expect: &[String]) -> Vec<String> {
    let text = String::from_utf8_lossy(tail);
    expect
        .iter()
        .filter(|e| !text.contains(e.as_str()))
        .cloned()
        .collect()
}

/// The `exit=` text of a run.
pub fn exit_text(exit: GateExit, wall_seconds: u64) -> String {
    match exit {
        GateExit::Code(c) => format!("exit={c}"),
        GateExit::Signal(s) => format!("exit=signal {s}"),
        GateExit::Wall => format!("exit=wall {wall_seconds}s"),
    }
}

/// The bytes the verifier answers with: on a pass the receipt the loop
/// stores, on a fail the findings the model is shown. UTF-8 (the tail is
/// read lossily: a cut character becomes U+FFFD).
pub fn report(run: &GateRun, gate: &Gate) -> Vec<u8> {
    let mut text = String::new();
    text.push_str(&exit_text(run.exit, gate.wall_seconds));
    text.push('\n');
    text.push_str(&format!(
        "gate {} {}\n",
        TEST_COMMAND,
        if run.passed() { "passed" } else { "failed" }
    ));
    for m in &run.missing {
        text.push_str(&format!("expected output missing: {m}\n"));
    }
    for c in &run.changed {
        text.push_str(&format!(
            "protected file changed or missing: {c} (the task's tests may not be edited)\n"
        ));
    }
    text.push_str(&format!(
        "output: the last {} of {} bytes, stdout and stderr together\n",
        run.tail.len(),
        run.total
    ));
    text.push_str(&String::from_utf8_lossy(&run.tail));
    text.into_bytes()
}

/// The verifier `test_command` (the module text).
pub struct TestCommandVerifier {
    pub gate: ReadyGate,
}

impl VerifierPort for TestCommandVerifier {
    fn verify(&mut self, name: &[u8], _summary: &[u8]) -> Result<VerifyAnswer, OmError> {
        if name != TEST_COMMAND.as_bytes() {
            return Err(OmError::Refused(format!(
                "gate: this verifier is {TEST_COMMAND}, asked as {:?}",
                String::from_utf8_lossy(name)
            )));
        }
        let run = self.gate.run().map_err(OmError::Refused)?;
        let bytes = report(&run, &self.gate.gate);
        Ok(if run.passed() {
            VerifyAnswer::Pass(bytes)
        } else {
            VerifyAnswer::Fail(bytes)
        })
    }
}

/// The `gate:` line of `run.txt`: the digest, the program as found, the
/// arguments, the wall and the environment's names. After it, that the
/// command has no jail: it runs the code the model edited.
pub fn gate_line(g: &ReadyGate) -> String {
    let names: Vec<&str> = g.env.iter().map(|(k, _)| k.as_str()).collect();
    format!(
        "gate: {TEST_COMMAND} sha256={} program={} args={:?} wall-seconds={} env={} expect-output={} (the plan names the verifier only; this digest is not in the plan)\n{GATE_CONFINEMENT}",
        g.gate.digest,
        g.program.display(),
        g.gate.args,
        g.gate.wall_seconds,
        names.join(","),
        g.gate.expect.len()
    )
}

/// What confines the gate's command: nothing (HARDEN-1, the largest hole
/// left; a jail of its own is owed, ONE_MIND.md §8.4.48).
pub const GATE_CONFINEMENT: &str = "gate-confinement: os=none (the gate's command runs what the model edited with no jail, as this user, with the network, whatever the shell's jail closes)\n";

fn gate_usage(why: &str) -> ExitCode {
    eprintln!("om-loop gate: {why}");
    eprintln!("usage: om-loop gate --gate FILE --dir DIR");
    ExitCode::from(2)
}

/// `om-loop gate --gate FILE --dir DIR`: runs the gate once in DIR exactly
/// as the verifier `test_command` runs it, prints the gate's `run.txt` line
/// and the report, and exits 0 when it passed, 1 when it failed or could
/// not run, 2 on a usage error. How a task set's gates are verified before
/// and after a fix (`evidence/harness/coord1/VERIFY.txt`).
pub fn gate_command(args: &[String]) -> ExitCode {
    let mut file: Option<PathBuf> = None;
    let mut dir: Option<PathBuf> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let Some(v) = it.next() else {
            return gate_usage(&format!("{a} needs a value"));
        };
        match a.as_str() {
            "--gate" => file = Some(v.into()),
            "--dir" => dir = Some(v.into()),
            other => return gate_usage(&format!("unknown argument {other:?}")),
        }
    }
    let (Some(file), Some(dir)) = (file, dir) else {
        return gate_usage("--gate and --dir are required");
    };
    let ran = std::fs::read(&file)
        .map_err(|e| format!("cannot read the gate file {}: {e}", file.display()))
        .and_then(|b| parse_gate(&b))
        .and_then(|g| ready(g, &dir, &|k| std::env::var_os(k)))
        .and_then(|g| g.run().map(|r| (g, r)));
    match ran {
        Ok((g, r)) => {
            print!("{}", gate_line(&g));
            print!("{}", String::from_utf8_lossy(&report(&r, &g.gate)));
            if r.passed() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(why) => {
            eprintln!("om-loop gate: {why}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "om-gate-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn gate(lines: &str) -> Result<Gate, String> {
        parse_gate(format!("om-loop gate v1\n{lines}").as_bytes())
    }

    fn none(_: &str) -> Option<OsString> {
        None
    }

    #[test]
    fn a_gate_file_reads_every_line_and_pins_its_bytes() {
        let text = "om-loop gate v1\nprogram /bin/true\narg a b\narg -x\nwall-seconds 5\nenv A=1\ninherit HOME\nexpect-output ok\n";
        let g = parse_gate(text.as_bytes()).unwrap();
        assert_eq!(g.program, "/bin/true");
        assert_eq!(g.args, ["a b", "-x"]);
        assert_eq!(g.wall_seconds, 5);
        assert_eq!(g.env, [("A".to_string(), "1".to_string())]);
        assert_eq!(g.inherit, ["HOME"]);
        assert_eq!(g.expect, ["ok"]);
        assert_eq!(g.digest, sha256(text.as_bytes()));
    }

    #[test]
    fn a_malformed_gate_file_is_refused_by_name() {
        let cases = [
            ("program /bin/true\n", "wall-seconds is not given"),
            ("wall-seconds 5\n", "program is not given"),
            (
                "program /bin/true\nprogram /bin/true\nwall-seconds 5\n",
                "twice",
            ),
            ("program /bin/true\nwall-seconds 0\n", "1 to 86400"),
            ("program /bin/true\nwall-seconds 86401\n", "1 to 86400"),
            ("program /bin/true\nwall-seconds 05\n", "leading zero"),
            (
                "program bin/true\nwall-seconds 5\n",
                "neither an absolute path",
            ),
            (
                "program /bin/true\narg \nwall-seconds 5\n",
                "argument is empty",
            ),
            (
                "program /bin/true\nwall-seconds 5\nenv A\n",
                "env KEY=VALUE",
            ),
            (
                "program /bin/true\nwall-seconds 5\nenv A=1\ninherit A\n",
                "named twice",
            ),
            ("program /bin/true\nwall-seconds 5\nenv 1A=x\n", "[A-Za-z_]"),
            (
                "program /bin/true\nwall-seconds 5\nrun x\n",
                "a line is not",
            ),
        ];
        for (lines, why) in cases {
            let e = gate(lines).unwrap_err();
            assert!(e.contains(why), "{lines:?}: {e}");
        }
        assert!(parse_gate(b"om-loop gate v2\n")
            .unwrap_err()
            .contains("begin"));
        assert!(
            parse_gate(b"om-loop gate v1\nprogram /bin/true\nwall-seconds 5")
                .unwrap_err()
                .contains("line feed")
        );
    }

    #[test]
    fn a_shell_is_refused_with_the_reason() {
        for sh in ["sh", "/bin/bash", "/usr/bin/dash", "zsh"] {
            let e = gate(&format!(
                "program {sh}\narg -c\narg cargo test\nwall-seconds 5\n"
            ))
            .unwrap_err();
            assert!(e.contains("is a shell"), "{sh}: {e}");
            assert!(e.contains("hides whether it passed"), "{sh}: {e}");
        }
        let e = gate("program /usr/bin/env\narg sh\nwall-seconds 5\n").unwrap_err();
        assert!(e.contains("is env"), "{e}");
        let e = gate("program /usr/bin/timeout\narg 60\narg bash\narg -c\narg x\nwall-seconds 5\n")
            .unwrap_err();
        assert!(e.contains("followed by -c"), "{e}");
        let e = gate("program /usr/bin/python3\narg -c\narg print(1) | x\nwall-seconds 5\n")
            .unwrap_err();
        assert!(e.contains("holds |"), "{e}");
        // `|` with no -c is an argument like any other.
        gate("program /bin/echo\narg a|b\nwall-seconds 5\n").unwrap();
    }

    fn run_in(dir: &Path, lines: &str) -> GateRun {
        let g = gate(lines).unwrap();
        ready(g, dir, &none).unwrap().run().unwrap()
    }

    #[test]
    fn a_changed_or_missing_protected_file_fails_the_gate_even_at_status_zero() {
        let dir = tmp("protect");
        std::fs::write(dir.join("t.rs"), "assert!(x);").unwrap();
        let want = sha256(b"assert!(x);").to_string();
        let lines = format!("program ls\nwall-seconds 10\nprotect t.rs {want}\n");
        assert!(run_in(&dir, &lines).passed());
        std::fs::write(dir.join("t.rs"), "assert!(true);").unwrap();
        let r = run_in(&dir, &lines);
        assert_eq!(r.exit, GateExit::Code(0));
        assert!(!r.passed());
        assert_eq!(r.changed, ["t.rs"]);
        let text = String::from_utf8(report(&r, &gate(&lines).unwrap())).unwrap();
        assert!(
            text.contains("protected file changed or missing: t.rs"),
            "{text}"
        );
        std::fs::remove_file(dir.join("t.rs")).unwrap();
        assert_eq!(run_in(&dir, &lines).changed, ["t.rs"]);
        for bad in ["/abs", "../up", "a/./b", "a//b"] {
            let e = gate(&format!(
                "program ls\nwall-seconds 1\nprotect {bad} {want}\n"
            ))
            .unwrap_err();
            assert!(e.contains("not relative"), "{bad}: {e}");
        }
        assert!(gate("program ls\nwall-seconds 1\nprotect t.rs nothex\n").is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A protected path may be a link and its file of any length: what is
    /// compared is the digest of the file it names. A pipe there is refused.
    #[test]
    fn a_protected_file_behind_a_link_or_over_four_mebibytes_is_compared_by_its_digest() {
        let dir = tmp("protect-link");
        let long = vec![b'x'; (4 << 20) + 1];
        std::fs::write(dir.join("real.rs"), &long).unwrap();
        std::os::unix::fs::symlink("real.rs", dir.join("t.rs")).unwrap();
        let want = sha256(&long).to_string();
        let lines =
            format!("program ls\nwall-seconds 10\nprotect t.rs {want}\nprotect real.rs {want}\n");
        assert_eq!(run_in(&dir, &lines).changed, [""; 0]);
        std::fs::write(dir.join("other.rs"), "assert!(true);").unwrap();
        std::fs::remove_file(dir.join("t.rs")).unwrap();
        std::os::unix::fs::symlink("other.rs", dir.join("t.rs")).unwrap();
        assert_eq!(run_in(&dir, &lines).changed, ["t.rs"]);
        std::fs::remove_file(dir.join("t.rs")).unwrap();
        let made = std::process::Command::new("mkfifo")
            .arg(dir.join("t.rs"))
            .status();
        assert!(made.unwrap().success());
        assert_eq!(run_in(&dir, &lines).changed, ["t.rs"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_zero_status_passes_and_runs_in_the_workspace() {
        let dir = tmp("pass");
        std::fs::write(dir.join("marker"), "here").unwrap();
        let r = run_in(&dir, "program ls\nwall-seconds 10\nexpect-output marker\n");
        assert_eq!(r.exit, GateExit::Code(0));
        assert!(r.passed(), "{r:?}");
        let text =
            String::from_utf8(report(&r, &gate("program ls\nwall-seconds 10\n").unwrap())).unwrap();
        assert!(
            text.starts_with("exit=0\ngate test_command passed\n"),
            "{text}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_non_zero_status_fails_with_its_exit_and_the_output_of_both_streams() {
        let dir = tmp("fail");
        // ls of a missing name writes to stderr and exits non-zero.
        let r = run_in(&dir, "program ls\narg no-such-file\nwall-seconds 10\n");
        assert!(matches!(r.exit, GateExit::Code(c) if c != 0), "{r:?}");
        assert!(!r.passed());
        let g = gate("program ls\narg no-such-file\nwall-seconds 10\n").unwrap();
        let text = String::from_utf8(report(&r, &g)).unwrap();
        assert!(text.starts_with("exit=2\n"), "{text}");
        assert!(text.contains("no-such-file"), "stderr is kept: {text}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_zero_status_without_the_expected_output_fails() {
        let dir = tmp("expect");
        let r = run_in(&dir, "program /bin/echo\narg running 0 tests\nwall-seconds 10\nexpect-output test x ... ok\n");
        assert_eq!(r.exit, GateExit::Code(0));
        assert_eq!(r.missing, ["test x ... ok"]);
        assert!(!r.passed());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_wall_kills_the_command_and_its_children() {
        let dir = tmp("wall");
        let started = Instant::now();
        let r = run_in(&dir, "program /usr/bin/sleep\narg 30\nwall-seconds 1\n");
        assert_eq!(r.exit, GateExit::Wall);
        assert!(started.elapsed() < Duration::from_secs(10));
        let g = gate("program /usr/bin/sleep\narg 30\nwall-seconds 1\n").unwrap();
        assert!(String::from_utf8(report(&r, &g))
            .unwrap()
            .starts_with("exit=wall 1s\n"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn only_the_last_8_kib_are_kept() {
        let dir = tmp("tail");
        std::fs::write(dir.join("big"), vec![b'x'; 20_000]).unwrap();
        std::fs::write(dir.join("end"), b"THE-END").unwrap();
        let r = run_in(&dir, "program cat\narg big\narg end\nwall-seconds 10\n");
        assert_eq!(r.total, 20_007);
        assert_eq!(r.tail.len(), OUTPUT_TAIL_BYTES);
        assert!(r.tail.ends_with(b"THE-END"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_environment_is_cleared_and_inherit_must_be_set() {
        let dir = tmp("env");
        let g = gate("program env\nwall-seconds 10\n");
        assert!(g.is_err(), "env as the program is refused");
        let g = gate("program printenv\nwall-seconds 10\nenv ONE=1\ninherit TWO\n").unwrap();
        let e = ready(g.clone(), &dir, &none).unwrap_err();
        assert!(e.contains("inherits TWO"), "{e}");
        let r = ready(g, &dir, &|k| (k == "TWO").then(|| OsString::from("2")))
            .unwrap()
            .run()
            .unwrap();
        let out = String::from_utf8(r.tail).unwrap();
        let mut lines: Vec<&str> = out.lines().collect();
        lines.sort_unstable();
        let path = format!("PATH={EXECUTOR_PATH}");
        assert_eq!(lines, ["ONE=1", path.as_str(), "TWO=2"]);
        let e = ready(
            gate("program no-such-program-anywhere\nwall-seconds 1\n").unwrap(),
            &dir,
            &none,
        )
        .unwrap_err();
        assert!(e.contains("is on none of"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_verifier_answers_pass_and_fail_by_the_exit_status() {
        let dir = tmp("verifier");
        let mut v = TestCommandVerifier {
            gate: ready(
                gate("program ls\narg flag\nwall-seconds 10\n").unwrap(),
                &dir,
                &none,
            )
            .unwrap(),
        };
        match v.verify(b"test_command", b"").unwrap() {
            VerifyAnswer::Fail(b) => assert!(b.starts_with(b"exit=2\n")),
            other => panic!("{other:?}"),
        }
        std::fs::write(dir.join("flag"), "").unwrap();
        assert!(matches!(
            v.verify(b"test_command", b"").unwrap(),
            VerifyAnswer::Pass(_)
        ));
        assert!(v.verify(b"engineering_verify", b"").is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
