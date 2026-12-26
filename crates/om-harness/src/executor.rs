//! Executors: what actually runs a command or a tool call.
//!
//! Provenance: written in this repository (packet P5-05, ONE_MIND.md §3.6).
//! The research-grade harness
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`, record IR-C-HAR-01, audit
//! `evidence/intake/harness/AUDIT.txt`) met neither G-HAR-1 nor G-HAR-2, and
//! no code of it is carried.
//!
//! The trait is sealed. A receipt that says a call ran is only worth
//! something if every executor really runs the command. The old harness
//! accepted any process that answered one well-formed line (audit finding
//! X1). Here the executors are the ones in this crate, each tested against
//! real programs.
//!
//! [`ProcessExecutor`] is the one implementation that runs a process. It
//! spawns the command's program with its arguments directly
//! (`std::process::Command`, never a shell string), with a cleared environment
//! plus exactly the variables it was configured with (and `TMPDIR` where its
//! jail gives one), no stdin and no stderr, and reads stdout. The other
//! implementation, [`crate::tool::ToolExecutor`], makes tool calls over a
//! transport an edge crate supplies and runs no command.
//!
//! # Identity, scheme `om-harness-process-executor-v1`
//!
//! SHA-256 over: the scheme text, one 0x00 byte, the working directory as
//! `u32 length + bytes`, the number of environment entries as `u32`, each
//! entry as key and value (each `u32 length + bytes`), and the output limit as
//! `u64` little-endian. Changing how a process is spawned (stdin, stderr,
//! signal handling) takes a new scheme text, so two identities are equal only
//! if the same behaviour was configured.
//!
//! # Identity, scheme `om-harness-process-executor-v2` (a stable label)
//!
//! The first scheme binds the working directory's absolute path, so the same
//! work under two directories has two identities and two chains. A caller
//! that holds a stable name for the directory (a dispatched slice's path
//! under its dispatch's output directory) asks for the second scheme with
//! [`ProcessExecutor::labelled`]: SHA-256 over the second scheme's text, one
//! 0x00 byte, the label as `u32 length + bytes`, then the environment and
//! the output limit as in the first. The process still runs in the real,
//! absolute working directory; the label is only what the identity binds in
//! its place. A label is not empty, not absolute, holds no `..` component
//! and no NUL ([`check_label`]). The schemes' texts differ, so no labelled
//! identity equals an unlabelled one, and every caller of
//! [`ProcessExecutor::new`] keeps the identity it always had.
//!
//! # Identity, scheme `om-harness-process-executor-jail-v2` (a jailed executor)
//!
//! [`ProcessExecutor::jailed`] confines every command to the working
//! directory and the paths of a [`Jail`] (see [`crate::jail`]). Its identity
//! is SHA-256 over this scheme's text, one 0x00 byte, the identity the
//! executor had before (either scheme above), the Landlock rights the jail
//! handles as `u64` little-endian (0 on macOS), then the read paths and the
//! write paths, each list as a `u32` count and each path as
//! `u32 length + bytes`, then the temporary directory (given to every
//! command as `TMPDIR`) as a `u32` count of 0 or 1 and the path, then the
//! names of what the jail closes ([`Jail::closes`]) as a `u32` count and
//! each name as `u32 length + bytes`. A path under the working directory's
//! parent is bound relative to that parent (`../shell-tmp`), so a labelled
//! executor's identity stays free of the run's absolute path. A jailed
//! executor's identity never equals an unjailed one's, nor one of another
//! system's jail, whose names differ.
//!
//! The working directory and the jail's paths are followed once, by
//! `jailed`: every command of the executor gets the folders they led to
//! then, whatever an earlier command put at their names.
//!
//! Scheme `-jail-v1` was the jail of 2026-12-23, which limited files only
//! and bound no names. No command runs in it since 2026-12-25; the
//! identities recorded under it stay as they are, and a run that holds one
//! replays, since a replay starts no command.
//!
//! # Identity, scheme `om-harness-process-executor-tree-v1` (a supervised tree)
//!
//! [`ProcessExecutor::supervised`] ends every process a command started when
//! the command ends (audit finding H-04, `om_jail::tree`). Its identity is
//! SHA-256 over this scheme's text, one 0x00 byte and the identity the
//! executor had before (any scheme above, jailed or not), so a supervised
//! executor's identity never equals an unsupervised one's.
//!
//! # What the wall budget does and does not bound
//!
//! The call returns when the process has exited and closed its stdout, or when
//! the budget runs out, whichever is first. At the deadline the process is
//! killed (SIGKILL) and reaped.
//!
//! Unsupervised, a process the command started and left running is not
//! killed. Such a process can hold stdout open, so the call returns at the
//! deadline without waiting for the pipe, and the output is what had arrived.
//! The thread that read the pipe then ends with the next byte or when that
//! process closes it, not before; supervised calls leave no such thread.
//!
//! Supervised, the command leads its own process group, and its tree (the
//! group and every descendant seen, see `om_jail::tree`) is killed and checked
//! gone whenever the call ends: at the deadline, at the output limit, on an
//! error, and also when the command exits by itself. So a background process
//! (`server &`) does not outlive the call that started it, cannot write into
//! the workspace after the call's result is recorded, and cannot hold stdout
//! open: the call returns as soon as the command's own process has exited.
//! A process of the tree still alive after the check's bound is an error
//! naming it, never a silent success.

use crate::ir::harness::{Budget, Command, Digest32, Ended, ToolCall, ToolId, MAX_WALL_MILLIS};
use crate::sealed::Sealed;
use om_ir::OmError;
use om_jail::{Jail, Ruleset};
use sha2::{Digest, Sha256};
use std::ffi::OsStr;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::thread;
use std::time::{Duration, Instant};

/// Hashed first in a process executor's identity; it names the scheme.
pub const PROCESS_EXECUTOR_SCHEME: &str = "om-harness-process-executor-v1";

/// Hashed first in the identity of a process executor made with
/// [`ProcessExecutor::labelled`]: the scheme that binds a caller's stable
/// label in place of the working directory's absolute path.
pub const PROCESS_EXECUTOR_LABEL_SCHEME: &str = "om-harness-process-executor-v2";

/// Hashed first in the identity of a process executor made with
/// [`ProcessExecutor::jailed`].
pub const PROCESS_EXECUTOR_JAIL_SCHEME: &str = "om-harness-process-executor-jail-v2";

/// Hashed first in the identity of a process executor made with
/// [`ProcessExecutor::supervised`].
pub const PROCESS_EXECUTOR_TREE_SCHEME: &str = "om-harness-process-executor-tree-v1";

/// How often a supervised call records the command's descendants.
const OBSERVE_EVERY: Duration = Duration::from_millis(25);

/// The most bytes one read of a command's stdout takes.
const CHUNK_BYTES: usize = 8192;

/// How many chunks may wait between the thread that reads a command's stdout
/// and the call that keeps them: 512 KiB. When they wait, the reading stops,
/// the pipe fills and the command waits to write, so output that will be cut
/// at the limit never piles up in memory.
const QUEUE_CHUNKS: usize = 64;

/// Hands on what `from` yields, chunk by chunk, until it ends or fails or
/// nobody listens any more. A full queue holds it at `send`, and the end of
/// the listening call, which drops the receiver, always frees it from there.
fn forward(mut from: impl Read, to: &SyncSender<std::io::Result<Vec<u8>>>) {
    let mut buf = [0u8; CHUNK_BYTES];
    loop {
        match from.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if to.send(Ok(buf[..n].to_vec())).is_err() {
                    break;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => {
                // If nobody is listening the run is already over.
                to.send(Err(e)).ok();
                break;
            }
        }
    }
}

/// The most output bytes a process executor may be configured to keep.
pub const MAX_OUTPUT_LIMIT: u64 = 1 << 30;

/// How often the wait loop looks at the process and the clock.
const POLL: Duration = Duration::from_millis(2);

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.exec: {what} ({detail})"))
}

fn shown(bytes: &[u8]) -> String {
    format!("{:?}", String::from_utf8_lossy(bytes))
}

/// What running a command gave: how it ended and what it wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Execution {
    pub ended: Ended,
    /// Standard output. At most the executor's output limit.
    pub output: Vec<u8>,
}

/// What an executor does for the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutorKind {
    /// Runs process commands.
    Process,
    /// Makes tool calls.
    Tools,
}

/// The bounds one tool call runs under: the least of what the run and the
/// capability allow. The loop computes them; the executor enforces them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallLimits {
    /// The call is abandoned (and the executor's session ended) at this
    /// deadline.
    pub wall_millis: u64,
    /// The most bytes of reply the executor may read for the call.
    pub max_output_bytes: u64,
}

/// Something that runs a command or a tool call. Sealed; see the module docs.
pub trait Executor: Sealed {
    /// A digest of everything about this executor that can change a result.
    /// Never all zero: that value is how a receipt says no executor ran.
    fn identity(&self) -> Digest32;

    /// Whether this executor runs process commands or makes tool calls.
    fn kind(&self) -> ExecutorKind;

    /// Runs `command` for at most `budget.wall_millis`. A command that ran and
    /// ended badly is an `Ok(Execution)`; `Err` means it could not be run.
    /// An executor that makes tool calls refuses every command.
    fn execute(&self, command: &Command, budget: &Budget) -> Result<Execution, OmError>;

    /// Whether this executor can make a call of `tool`. A process executor
    /// offers none.
    fn offers(&self, _tool: &ToolId) -> bool {
        false
    }

    /// Makes the call under `limits`. `Ok` carries how it ended, one of
    /// `ToolReturned`, `ToolFailed`, `TimedOut` or `OutputLimit`, and the
    /// bytes the executor received as the result; `Err` means the call could
    /// not be made or the other side broke the protocol. A process executor
    /// refuses every tool call.
    fn call_tool(&self, call: &ToolCall, _limits: &CallLimits) -> Result<Execution, OmError> {
        Err(refuse(
            "this executor makes no tool calls",
            format!("tool={}", crate::tool::tool_label(&call.tool)),
        ))
    }
}

/// How a [`ProcessExecutor`] spawns processes.
#[derive(Clone, Debug)]
pub struct ProcessConfig {
    /// The directory every command runs in. Absolute, and it must exist.
    pub working_dir: PathBuf,
    /// The whole environment of the command, in this order. Nothing is
    /// inherited. Keys are non-empty, hold no `=` and no NUL, and are unique.
    pub env: Vec<(Vec<u8>, Vec<u8>)>,
    /// The most stdout bytes kept, 1 ..= [`MAX_OUTPUT_LIMIT`]. A process that
    /// writes more is killed.
    pub max_output_bytes: u64,
}

/// Runs a command as a child process.
#[derive(Debug)]
pub struct ProcessExecutor {
    config: ProcessConfig,
    identity: Digest32,
    /// The jail and its ruleset around the working directory, made once.
    jail: Option<(Jail, Ruleset)>,
    supervised: bool,
}

impl ProcessExecutor {
    /// Checks the configuration and derives the identity. Refuses a working
    /// directory that is relative or not a directory, a bad environment entry,
    /// and an output limit of 0 or above [`MAX_OUTPUT_LIMIT`].
    pub fn new(config: ProcessConfig) -> Result<ProcessExecutor, OmError> {
        if !config.working_dir.is_absolute() {
            return Err(refuse(
                "the working directory is not absolute",
                format!("dir={}", config.working_dir.display()),
            ));
        }
        if !config.working_dir.is_dir() {
            return Err(refuse(
                "the working directory is not a directory",
                format!("dir={}", config.working_dir.display()),
            ));
        }
        if config.max_output_bytes == 0 || config.max_output_bytes > MAX_OUTPUT_LIMIT {
            return Err(refuse(
                "the output limit is outside its range",
                format!(
                    "max_output_bytes={}, allowed=1..={MAX_OUTPUT_LIMIT}",
                    config.max_output_bytes
                ),
            ));
        }
        for (at, (key, value)) in config.env.iter().enumerate() {
            let bad = if key.is_empty() {
                Some("the key is empty")
            } else if key.contains(&b'=') || key.contains(&0) {
                Some("the key holds '=' or NUL")
            } else if value.contains(&0) {
                Some("the value holds NUL")
            } else if config.env[..at].iter().any(|(earlier, _)| earlier == key) {
                Some("the key occurs twice")
            } else {
                None
            };
            if let Some(why) = bad {
                return Err(refuse(
                    "an environment entry is not usable",
                    format!("entry={at}, key={}, why={why}", shown(key)),
                ));
            }
        }
        let identity = identity_of(&config);
        Ok(ProcessExecutor {
            config,
            identity,
            jail: None,
            supervised: false,
        })
    }

    /// [`ProcessExecutor::new`] under the label scheme
    /// ([`PROCESS_EXECUTOR_LABEL_SCHEME`]): the identity binds `label`, a
    /// stable name the caller holds for the working directory, and not the
    /// directory's absolute path. The commands run in `config.working_dir`
    /// as they do for `new`. Refuses what `new` refuses, and a label
    /// [`check_label`] refuses.
    pub fn labelled(config: ProcessConfig, label: &[u8]) -> Result<ProcessExecutor, OmError> {
        check_label(label)?;
        let mut executor = ProcessExecutor::new(config)?;
        executor.identity = labelled_identity_of(&executor.config, label);
        Ok(executor)
    }

    /// This executor with every command confined by `jail`
    /// ([`PROCESS_EXECUTOR_JAIL_SCHEME`]). Builds the ruleset of every call
    /// here, so a path it cannot hold is refused now rather than at the first
    /// call, and no call follows a path anew. Refuses an executor that is already jailed.
    pub fn jailed(mut self, jail: Jail) -> Result<ProcessExecutor, OmError> {
        if self.jail.is_some() {
            return Err(refuse("the executor is already jailed", "jailed twice"));
        }
        if jail.tmp().is_some() && self.config.env.iter().any(|(k, _)| k == b"TMPDIR") {
            return Err(refuse(
                "the jail gives TMPDIR and the environment already holds it",
                "TMPDIR",
            ));
        }
        let ruleset = jail
            .ruleset(&self.config.working_dir)
            .map_err(OmError::Refused)?;
        self.identity = jailed_identity_of(self.identity, &jail, &self.config.working_dir);
        self.jail = Some((jail, ruleset));
        Ok(self)
    }

    /// The jail every command runs under, if any.
    pub fn jail(&self) -> Option<&Jail> {
        self.jail.as_ref().map(|(jail, _)| jail)
    }

    /// This executor with every command's process tree ended and checked
    /// gone when the call ends ([`PROCESS_EXECUTOR_TREE_SCHEME`], module
    /// text). Refuses an executor that is already supervised. The command is
    /// spawned from the calling thread and dies with it, so call
    /// [`Executor::execute`] from a thread that outlives the call.
    pub fn supervised(mut self) -> Result<ProcessExecutor, OmError> {
        if self.supervised {
            return Err(refuse(
                "the executor is already supervised",
                "supervised twice",
            ));
        }
        let mut hasher = Sha256::new();
        hasher.update(PROCESS_EXECUTOR_TREE_SCHEME.as_bytes());
        hasher.update([0u8]);
        hasher.update(self.identity.0);
        self.identity = Digest32(hasher.finalize().into());
        self.supervised = true;
        Ok(self)
    }
}

/// The process of one call and, when supervised, its tree.
struct Running {
    child: Child,
    tree: Option<om_jail::tree::Tree>,
    observed: Instant,
}

impl Running {
    fn observe(&mut self) {
        if let Some(tree) = &mut self.tree {
            if self.observed.elapsed() >= OBSERVE_EVERY {
                tree.observe();
                self.observed = Instant::now();
            }
        }
    }

    /// Ends the call's processes: the whole tree when supervised, else the
    /// direct process only (and only if it has not exited).
    fn end(&mut self, program: &[u8], exited: bool) -> Result<(), OmError> {
        match &mut self.tree {
            Some(tree) => tree
                .end(&mut self.child, om_jail::tree::END_BOUND)
                .map(|_| ())
                .map_err(|why| {
                    refuse(
                        "the command's process tree could not be ended",
                        format!("program={}, cause=\"{why}\"", shown(program)),
                    )
                }),
            None if exited => Ok(()),
            None => stop(&mut self.child, program),
        }
    }
}

/// A path as the jail identity binds it: relative to the working directory's
/// parent when it lies under it, else absolute.
fn bound_path(path: &Path, working_dir: &Path) -> Vec<u8> {
    if let Some(parent) = working_dir.parent() {
        if let Ok(rest) = path.strip_prefix(parent) {
            let mut bound = b"../".to_vec();
            bound.extend_from_slice(rest.as_os_str().as_bytes());
            return bound;
        }
    }
    path.as_os_str().as_bytes().to_vec()
}

fn jailed_identity_of(base: Digest32, jail: &Jail, working_dir: &Path) -> Digest32 {
    let mut hasher = Sha256::new();
    hasher.update(PROCESS_EXECUTOR_JAIL_SCHEME.as_bytes());
    hasher.update([0u8]);
    hasher.update(base.0);
    hasher.update(jail.handled().to_le_bytes());
    let paths: [Vec<&Path>; 3] = [
        jail.read().collect(),
        jail.write().collect(),
        jail.tmp().into_iter().collect(),
    ];
    for paths in paths {
        hasher.update((paths.len() as u32).to_le_bytes());
        for path in paths {
            put_field(&mut hasher, &bound_path(path, working_dir));
        }
    }
    let closes = jail.closes();
    hasher.update((closes.len() as u32).to_le_bytes());
    closes
        .iter()
        .for_each(|name| put_field(&mut hasher, name.as_bytes()));
    Digest32(hasher.finalize().into())
}

/// Holds a label of the label scheme to its rule: not empty, not absolute,
/// no `..` component and no NUL. The components are what `/` separates.
pub fn check_label(label: &[u8]) -> Result<(), OmError> {
    let bad = if label.is_empty() {
        Some("it is empty")
    } else if label.contains(&0) {
        Some("it holds NUL")
    } else if label[0] == b'/' {
        Some("it is absolute")
    } else if label.split(|b| *b == b'/').any(|part| part == b"..") {
        Some("it holds a `..` component")
    } else {
        None
    };
    match bad {
        Some(why) => Err(refuse(
            "the executor label is not usable",
            format!("label={}, why={why}", shown(label)),
        )),
        None => Ok(()),
    }
}

fn put_field(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u32).to_le_bytes());
    hasher.update(bytes);
}

fn identity_of(config: &ProcessConfig) -> Digest32 {
    identity_under(
        PROCESS_EXECUTOR_SCHEME,
        config.working_dir.as_os_str().as_bytes(),
        config,
    )
}

fn labelled_identity_of(config: &ProcessConfig, label: &[u8]) -> Digest32 {
    identity_under(PROCESS_EXECUTOR_LABEL_SCHEME, label, config)
}

/// The identity under `scheme`, whose first field after the scheme text is
/// `place`: the working directory's path for the first scheme, the label
/// for the second.
fn identity_under(scheme: &str, place: &[u8], config: &ProcessConfig) -> Digest32 {
    let mut hasher = Sha256::new();
    hasher.update(scheme.as_bytes());
    hasher.update([0u8]);
    put_field(&mut hasher, place);
    hasher.update((config.env.len() as u32).to_le_bytes());
    for (key, value) in &config.env {
        put_field(&mut hasher, key);
        put_field(&mut hasher, value);
    }
    hasher.update(config.max_output_bytes.to_le_bytes());
    Digest32(hasher.finalize().into())
}

/// Kills the child and reaps it. Refuses, naming the cause, if the kill or
/// the wait failed; a wait is only made after a kill that succeeded, so it
/// cannot hang on a process that was not stopped.
fn stop(child: &mut Child, program: &[u8]) -> Result<(), OmError> {
    child.kill().map_err(|e| {
        refuse(
            "cannot kill the process",
            format!("program={}, error=\"{e}\"", shown(program)),
        )
    })?;
    child.wait().map(|_| ()).map_err(|e| {
        refuse(
            "cannot reap the killed process",
            format!("program={}, error=\"{e}\"", shown(program)),
        )
    })
}

impl Sealed for ProcessExecutor {}

impl Executor for ProcessExecutor {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn kind(&self) -> ExecutorKind {
        ExecutorKind::Process
    }

    fn execute(&self, command: &Command, budget: &Budget) -> Result<Execution, OmError> {
        let program = command.program.as_slice();
        if program.first() != Some(&b'/') {
            return Err(refuse(
                "the program path is not absolute",
                format!("program={}", shown(program)),
            ));
        }
        if budget.wall_millis == 0 || budget.wall_millis > MAX_WALL_MILLIS {
            return Err(refuse(
                "the wall budget is outside its range",
                format!(
                    "wall_millis={}, allowed=1..={MAX_WALL_MILLIS}",
                    budget.wall_millis
                ),
            ));
        }
        let start = OsStr::from_bytes(program);
        let mut spawn = match &self.jail {
            None => std::process::Command::new(start),
            Some((_, ruleset)) => ruleset.command(start),
        };
        if self.supervised {
            om_jail::tree::prepare(&mut spawn);
        }
        let child = spawn
            .args(command.args.iter().map(|a| OsStr::from_bytes(a)))
            .current_dir(&self.config.working_dir)
            .env_clear()
            .envs(
                self.config
                    .env
                    .iter()
                    .map(|(k, v)| (OsStr::from_bytes(k), OsStr::from_bytes(v))),
            )
            // A jail's temporary directory, after the configured entries.
            .envs(
                self.jail()
                    .and_then(Jail::tmp)
                    .map(|tmp| (OsStr::new("TMPDIR"), tmp.as_os_str())),
            )
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| {
                refuse(
                    "the program cannot be started",
                    format!("program={}, error=\"{e}\"", shown(program)),
                )
            })?;
        let started = Instant::now();
        let mut running = Running {
            tree: self.supervised.then(|| om_jail::tree::Tree::of(&child)),
            child,
            observed: started,
        };
        let Some(stdout) = running.child.stdout.take() else {
            running.end(program, false)?;
            return Err(refuse(
                "the process has no stdout pipe",
                format!("program={}", shown(program)),
            ));
        };

        let (tx, rx) = mpsc::sync_channel(QUEUE_CHUNKS);
        let reader = thread::Builder::new().spawn(move || forward(stdout, &tx));
        if let Err(e) = reader {
            running.end(program, false)?;
            return Err(refuse(
                "cannot start the thread that reads the output",
                format!("program={}, error=\"{e}\"", shown(program)),
            ));
        }

        // At most 24 hours, so this cannot overflow the clock.
        let deadline = started + Duration::from_millis(budget.wall_millis);
        let limit = self.config.max_output_bytes as usize;
        let mut output: Vec<u8> = Vec::new();
        let mut status = None;
        let mut closed = false;
        let mut tree_ended = false;
        let ended = loop {
            running.observe();
            if closed {
                thread::sleep(POLL);
            } else {
                match rx.recv_timeout(POLL) {
                    Ok(Ok(chunk)) => {
                        let room = limit - output.len();
                        if chunk.len() > room {
                            output.extend_from_slice(&chunk[..room]);
                            running.end(program, status.is_some())?;
                            break Ended::OutputLimit;
                        }
                        output.extend_from_slice(&chunk);
                    }
                    Ok(Err(e)) => {
                        running.end(program, status.is_some())?;
                        return Err(refuse(
                            "cannot read the process output",
                            format!("program={}, error=\"{e}\"", shown(program)),
                        ));
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => closed = true,
                }
            }
            if status.is_none() {
                match running.child.try_wait() {
                    Ok(found) => {
                        status = found;
                        // Supervised: the command's own process has exited,
                        // so what it left running ends now, and with it any
                        // hold on stdout; the output already written is
                        // still read to its end below.
                        if status.is_some() && running.tree.is_some() {
                            running.end(program, true)?;
                            tree_ended = true;
                        }
                    }
                    Err(e) => {
                        running.end(program, false)?;
                        return Err(refuse(
                            "cannot poll the process",
                            format!("program={}, error=\"{e}\"", shown(program)),
                        ));
                    }
                }
            }
            if let (Some(exit), true) = (status, closed) {
                break match exit.code() {
                    Some(code) => Ended::Exited(code),
                    None => Ended::Signaled,
                };
            }
            if Instant::now() >= deadline {
                if !tree_ended {
                    running.end(program, status.is_some())?;
                }
                break Ended::TimedOut;
            }
        };
        Ok(Execution { ended, output })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// Yields two bytes, then fails.
    struct Broken(bool);

    impl Read for Broken {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if std::mem::replace(&mut self.0, true) {
                return Err(std::io::Error::other("the pipe broke"));
            }
            buf[..2].copy_from_slice(b"ok");
            Ok(2)
        }
    }

    /// A stdout that cannot be read is not one that ended: the error reaches
    /// the call after what came before it.
    #[test]
    fn a_failed_read_is_handed_on_and_is_not_a_clean_end() {
        let (to, from) = mpsc::sync_channel(QUEUE_CHUNKS);
        forward(Broken(false), &to);
        drop(to);
        let got: Vec<_> = from.iter().map(|r| r.map_err(|e| e.to_string())).collect();
        assert_eq!(got, [Ok(b"ok".to_vec()), Err("the pipe broke".into())]);
    }

    /// Counts what is read through it.
    struct Counted<R>(R, Arc<AtomicUsize>);

    impl<R: Read> Read for Counted<R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.0.read(buf)?;
            self.1.fetch_add(n, Ordering::SeqCst);
            Ok(n)
        }
    }

    /// A real command that writes without end, and a call that does not take
    /// what was read: the reading stops at the bound, and ends when the call
    /// does.
    #[test]
    fn a_reader_nobody_drains_stops_at_the_bound_and_ends_with_the_call() {
        let mut child = std::process::Command::new("/bin/cat")
            .arg("/dev/zero")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let read = Arc::new(AtomicUsize::new(0));
        let out = child.stdout.take().unwrap();
        // Holds the pipe open, so that the command does not end with the
        // reader.
        let _held = std::os::fd::AsFd::as_fd(&out).try_clone_to_owned().unwrap();
        let from = Counted(out, read.clone());
        let (tx, rx) = mpsc::sync_channel(QUEUE_CHUNKS);
        let reader = thread::spawn(move || forward(from, &tx));
        let settled = || {
            let mut last = usize::MAX;
            loop {
                let now = read.load(Ordering::SeqCst);
                if now == last && now > 0 {
                    return now;
                }
                last = now;
                thread::sleep(Duration::from_millis(200));
                assert!(now < 1 << 30, "the reading does not stop: {now} bytes");
            }
        };
        // The queue, and the one chunk the reader holds in its hand.
        let bound = (64 + 1) * 8192;
        assert_eq!(settled(), bound);
        // One chunk taken lets one more in.
        assert_eq!(rx.recv().unwrap().unwrap().len(), CHUNK_BYTES);
        assert_eq!(settled(), bound + CHUNK_BYTES);
        // The call is over; the command still lives and still writes.
        drop(rx);
        reader.join().unwrap();
        assert!(child.try_wait().unwrap().is_none());
        child.kill().unwrap();
        child.wait().unwrap();
    }
}
