//! `om-loop arms` (packet COORD-3): the arms runner of the test PR-COORD-1
//! (card `evidence/review/coord-r22.txt` section 7). It runs one task set
//! under each arm, one real `om-loop` run per task and arm, and writes one
//! text table of the measures the test names. It decides nothing about the
//! predictions; it measures.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-3, from
//! evidence/review/coord-r22.txt section 7. No source file is carried.
//!
//! ```text
//! om-loop arms --template FILE --coord FILE --out OUT [--parallel N]
//!              [--task-set FILE [--repo DIR]] [--cells NAME,...]
//! ```
//!
//! # The task set
//!
//! FILE after `--template` is a run template of `om-loop dispatch`
//! ([`crate::dispatch::parse_template`]: `wall-seconds`, `arg` lines, one
//! `task NAME LEN` per task), held to the same list of run options. Its
//! arguments must give `--verifier` and `--stall-limit`: the test needs a
//! gate, or no attempt is ever made and only the nudge path is measured
//! (section 7), and arm C0's stop is the stall limit. Every arm runs every
//! task with exactly these arguments, so the tasks, the model and the
//! budgets are the same in every arm.
//!
//! # A task set with gates (packet COORD-4)
//!
//! With `--task-set FILE` ([`crate::task_set`]) the tasks come from the set
//! and the template gives only `wall-seconds` and `arg` lines (a `task`
//! line is refused). Its arguments must give `--verifier test_command` and
//! `--stall-limit`, and not `--gate` (the set gives each task its gate).
//! `--repo DIR` is the repository of the set's commit sources. Before any
//! run: every file the set names is checked against its digest, every gate
//! file is read ([`crate::gate::parse_gate`]), and every task's start state
//! is made once under OUT/start/NAME. Then every run of every cell works in
//! its own fresh copy, OUT/CELL/NAME/work, proven equal to the start by its
//! tree digest; it is the run's workspace and its shell's directory, and
//! the run is started with `--workspace CELL/NAME/work --workspace-commit
//! TREE --executor-label NAME/work --gate gates/NAME.txt` (TREE the start's
//! tree digest, so the plan names the start state, and the label keeps OUT's
//! path out of the executor's identity). OUT/task-set.txt and
//! OUT/gates/NAME.txt are the set and the gates as read. The table gains a
//! `task-set sha256=...` line after its header and one `start NAME tree=...
//! gate=...` line per task at its end; every other line is as without a set.
//!
//! # The arms
//!
//! `--coord FILE` is the dispatcher's coordinator policy file
//! ([`crate::coord_run::parse_dispatch_coord`]). Each arm is run with nudges
//! off and with nudges on; the file's `nudges` line is not used, and the
//! table names each cell's settings.
//!
//! - **C0** (today): the template's arguments only. The stall limit closes
//!   the run `Stalled`; no bus. **C0 with nudges on is not run**: the card
//!   asks for nudges with no redesign, and the plan this build makes has no
//!   such mode: under its coordination policy (first in plan version 19) an
//!   order and the run's own stall limit turn into redesigns. The table says
//!   so on the cell's line.
//! - **C1**: a redesign with no coordinator: `--coord-wait-ms 0
//!   --coord-on-silence own` and the file's redesign bounds, on a spool no
//!   one reads (OUT/C1-off/spool, OUT/C1-on/spool).
//! - **C2**: a redesign with the coordinator, the rule answerer: the file's
//!   children's settings, and one coordinator per cell over that cell's
//!   runs, pumped every 10 ms as `om-loop dispatch --coord` pumps it, its
//!   chain written to OUT/CELL/coord/ and replayed against the runs' taps
//!   before the table is written. With `governed on` in the coordinator file
//!   the regulator log beside the chain is verified against it too, and the
//!   cell's coordinator column gains `governed=N,moved=M`.
//!
//! - **W0** (packet KIT-3, run only when `--cells` names it): C0 with
//!   `--work-plans`, so the agent works by typed plans and has no shell.
//!   Against C0-off it is the trial of typed plans (ONE_MIND.md §8.4.43).
//! - **W1** (likewise): W0 with `--rerun-checks`. W0-off against it is the
//!   trial of using a check's result again.
//!
//! `--cells NAME,...` runs only the cells it names, in the table's order.
//! Cells run one after another in the order C0-off, C1-off, C1-on, C2-off,
//! C2-on, W0-off, W1-off; within a cell at most `--parallel N` runs at once (default 1).
//! Each run is `om-loop` started from OUT with `--out CELL/NAME` and the
//! task file `tasks/NAME.txt`, stopped at the template's wall.
//!
//! # The measures (OUT/results.txt)
//!
//! Read from each run's own chain (`CELL/NAME/loop.log` against
//! `loop.head`, replayed from its store with no model):
//!
//! - `passed`: runs that closed `Finished` (with a verifier, only a passing
//!   attempt finishes);
//! - `tokens`: the sum of the tokens each run's close records;
//! - `passed_per_mtok`: passed times 1,000,000 over tokens (the primary
//!   measure);
//! - `tokens_per_task`: tokens over the runs with a record;
//! - `redesigns`: `Redesign` entries;
//! - `redesign_then_pass`: redesigns followed, before the next redesign or
//!   the close, by an attempt the checker passed;
//! - `own_stop_failing`: runs that closed by the arm's own stop (`Stalled`
//!   or `Halted`) while their last attempt had failed the checker;
//! - `no_record`: runs that left no chain that verifies (a run stopped at
//!   the wall, a run that could not start); they count as not passed and
//!   add no tokens.
//!
//! A run's line also gives `calls` (tool calls that ran), `untyped` (calls
//! that did not pass their type: none of them ran), `checks` and
//! `checks_not_run` (the checks of its work plans that ran, and those answered
//! with the result of one that had) and `millis` (from its start to its end by
//! this process's clock; the one measure that a second run of the same replies
//! need not repeat).
//!
//! One line per cell, then one line per run. Text, no JSON. Exit 0 when
//! the table is written; 1 when refused before, when a coordinator does not
//! replay, or when the table is written and OUT could not be kept closed to
//! other accounts under a name safe to use; 2 on a usage error.

use crate::coord_run::{parse_dispatch_coord, DispatchCoord, DISPATCH_SPOOL};
use crate::dispatch::template_value;
use crate::dispatch::{parse_template, parse_template_settings, Template};
use crate::gate::{parse_gate, TEST_COMMAND};
use crate::record_lines::CommandFolder;
use crate::regulate::{verify_coord_governed, ShadowRegulator};
use crate::task_set::{copy_tree, materialize, parse_task_set, read_pinned, TaskSet};
use crate::work_recall::checks_of;
use om_coord::{read_recorded_tap, replay_coordinator, Coordinator, SpoolCoordinator};
use om_harness::ir::harness_loop::{
    Disposition, EntryKind, GateResult, LoopOutcome, LoopPlan, ModelReply, OnSilence, TurnBody,
};
use om_harness::{replay_loop, DeliverableStore, DirStore, LoopLog};
use om_ir::digest::Digest32;
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

/// How often running children are looked at (and a C2 coordinator pumped).
const POLL: Duration = Duration::from_millis(10);

/// The first line of the results.
pub const RESULTS_HEADER: &str = "om-loop arms results v1";

/// One arm with nudges off or on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    C0,
    C1,
    C2,
    W0,
    W1,
}

/// One cell of the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub arm: Arm,
    pub nudges: bool,
}

impl Cell {
    /// `C0-off` and so on: the cell's folder under OUT, its name in the
    /// table and the name `--cells` takes.
    pub fn name(&self) -> String {
        let arm = match self.arm {
            Arm::C0 => "C0",
            Arm::C1 => "C1",
            Arm::C2 => "C2",
            Arm::W0 => "W0",
            Arm::W1 => "W1",
        };
        format!("{arm}-{}", if self.nudges { "on" } else { "off" })
    }
}

/// The cells, in the order they run.
pub const CELLS: [Cell; 6] = [
    Cell {
        arm: Arm::C0,
        nudges: false,
    },
    Cell {
        arm: Arm::C0,
        nudges: true,
    },
    Cell {
        arm: Arm::C1,
        nudges: false,
    },
    Cell {
        arm: Arm::C1,
        nudges: true,
    },
    Cell {
        arm: Arm::C2,
        nudges: false,
    },
    Cell {
        arm: Arm::C2,
        nudges: true,
    },
];

/// The cells only `--cells` asks for: typed plans in the shell's place, and
/// those with each check run each time.
pub const WORK_CELLS: [Cell; 2] = [
    Cell {
        arm: Arm::W0,
        nudges: false,
    },
    Cell {
        arm: Arm::W1,
        nudges: false,
    },
];

/// The cells `--cells NAMES` names, in the table's order.
pub fn cells_named(names: &str) -> Result<Vec<Cell>, String> {
    let all: Vec<Cell> = CELLS.into_iter().chain(WORK_CELLS).collect();
    let names: Vec<&str> = names.split(',').collect();
    for (i, n) in names.iter().enumerate() {
        if !all.iter().any(|c| c.name() == *n) {
            let known: Vec<String> = all.iter().map(Cell::name).collect();
            return Err(format!(
                "--cells: no cell is named {n:?}; the cells are {}",
                known.join(", ")
            ));
        }
        if names[..i].contains(n) {
            return Err(format!("--cells names {n} twice"));
        }
    }
    let named = all.into_iter().filter(|c| names.contains(&&*c.name()));
    Ok(named.collect())
}

/// Why a cell is not run, when it is not.
pub fn not_run(cell: Cell) -> Option<&'static str> {
    match cell {
        Cell {
            arm: Arm::C0,
            nudges: true,
        } => Some(
            "not run: the card asks for nudges with no redesign, and this build's coordinated plan (version 20 or later; the policy came in version 19) turns an order and its own stall limit into redesigns; no plan has nudges alone",
        ),
        _ => None,
    }
}

/// The `--coord-*` arguments of a cell's run named `agent`; none for C0.
pub fn cell_args(cell: Cell, dc: &DispatchCoord, agent: &str) -> Vec<String> {
    let spool = PathBuf::from(cell.name()).join(DISPATCH_SPOOL);
    match cell.arm {
        Arm::C0 => Vec::new(),
        Arm::W0 => vec!["--work-plans".to_string()],
        Arm::W1 => vec!["--work-plans".to_string(), "--rerun-checks".to_string()],
        Arm::C1 => DispatchCoord {
            wait_ms: 0,
            on_silence: OnSilence::Own,
            nudges: cell.nudges,
            ..dc.clone()
        }
        .child_args(agent, &spool),
        Arm::C2 => DispatchCoord {
            nudges: cell.nudges,
            ..dc.clone()
        }
        .child_args(agent, &spool),
    }
}

/// What one run's chain says.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunMeasures {
    /// The run closed `Finished`.
    pub passed: bool,
    pub tokens: u64,
    pub redesigns: u32,
    pub redesign_then_pass: u32,
    pub own_stop_failing: bool,
    /// Tool calls that ran.
    pub calls: u32,
    /// Calls that did not pass their type.
    pub untyped: u32,
}

/// The measures of one chain (the module text).
pub fn measure(log: &LoopLog) -> Result<RunMeasures, String> {
    let entries = log.entries();
    let (outcome, tokens) = match entries.last().map(|e| &e.body().kind) {
        Some(EntryKind::Close {
            outcome, tokens, ..
        }) => (*outcome, *tokens),
        _ => return Err("the chain does not end in its close".to_string()),
    };
    let mut m = RunMeasures {
        passed: outcome == LoopOutcome::Finished,
        tokens,
        ..RunMeasures::default()
    };
    // Each redesign, and whether an attempt passed before the next one.
    let mut open_redesign = false;
    let mut last_attempt_failed = false;
    for e in entries {
        match &e.body().kind {
            EntryKind::Redesign { .. } => {
                m.redesigns += 1;
                open_redesign = true;
            }
            EntryKind::Attempt(a) => match a.result {
                GateResult::Passed(_) => {
                    last_attempt_failed = false;
                    if open_redesign {
                        m.redesign_then_pass += 1;
                        open_redesign = false;
                    }
                }
                GateResult::Failed(_) => last_attempt_failed = true,
            },
            EntryKind::Turn(t) => {
                for c in &t.calls {
                    m.calls += u32::from(matches!(c.disposition, Disposition::Ran { .. }));
                    m.untyped += u32::from(c.disposition.is_untyped());
                }
            }
            _ => {}
        }
    }
    m.own_stop_failing =
        matches!(outcome, LoopOutcome::Stalled | LoopOutcome::Halted) && last_attempt_failed;
    Ok(m)
}

/// A recorded run's folder opened to be read: its plan, its chain read
/// against its head, and its store. Nothing is made in the folder.
pub(crate) fn sealed_run(dir: &Path) -> Result<(LoopPlan, LoopLog, DirStore), String> {
    let read = |name: &str| {
        let path = dir.join(name);
        fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))
    };
    let plan = LoopPlan::decode(&read("plan.bin")?)
        .map_err(|e| format!("plan.bin does not decode: {e}"))?;
    let head = String::from_utf8_lossy(&read("loop.head")?).into_owned();
    let head = crate::dispatch::digest_from_hex(head.trim())
        .ok_or_else(|| format!("{}/loop.head is not a digest", dir.display()))?;
    let log = LoopLog::read_verified(&dir.join("loop.log"), head)
        .map_err(|e| format!("loop.log does not verify: {e}"))?;
    let at = dir.join("store");
    if !at.is_dir() {
        return Err(format!("the run has no store (dir={})", at.display()));
    }
    let store = DirStore::open(at).map_err(|e| e.to_string())?;
    Ok((plan, log, store))
}

/// A run's chain read against its head and replayed from its store, and that
/// store.
pub(crate) fn read_run(dir: &Path) -> Result<(LoopLog, DirStore), String> {
    let (plan, log, store) = sealed_run(dir)?;
    replay_loop(&plan, &log, &store).map_err(|e| format!("the run does not replay: {e}"))?;
    Ok((log, store))
}

/// The reply of a turn as the run's store keeps it: the log has a call's
/// name and arguments only as digests. `None` when the model gave none.
pub(crate) fn reply_of<S: DeliverableStore>(
    store: &S,
    turn: &TurnBody,
) -> Result<Option<ModelReply>, String> {
    let Some(record) = &turn.reply else {
        return Ok(None);
    };
    let bytes = store
        .get(&record.digest)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("the store does not hold turn {}'s reply", turn.turn))?;
    ModelReply::decode(&bytes)
        .map(Some)
        .map_err(|e| e.to_string())
}

/// One run's line of the table.
struct RunRow {
    task: String,
    exit: Exit,
    measured: Result<RunMeasures, String>,
}

/// One cell's totals.
#[derive(Default)]
struct Totals {
    tasks: u32,
    passed: u32,
    tokens: u64,
    with_record: u32,
    redesigns: u32,
    redesign_then_pass: u32,
    own_stop_failing: u32,
    no_record: u32,
}

fn totals(rows: &[RunRow]) -> Totals {
    let mut t = Totals::default();
    for r in rows {
        t.tasks += 1;
        match &r.measured {
            Ok(m) => {
                t.with_record += 1;
                t.passed += u32::from(m.passed);
                t.tokens += m.tokens;
                t.redesigns += m.redesigns;
                t.redesign_then_pass += m.redesign_then_pass;
                t.own_stop_failing += u32::from(m.own_stop_failing);
            }
            Err(_) => t.no_record += 1,
        }
    }
    t
}

/// `passed * 1e6 / tokens` with three decimals, from integers.
fn per_million(passed: u32, tokens: u64) -> String {
    if tokens == 0 {
        return "n/a".to_string();
    }
    let milli = u128::from(passed) * 1_000_000_000 / u128::from(tokens);
    format!("{}.{:03}", milli / 1000, milli % 1000)
}

/// The folder of the run of `name` in `cell`, made closed or checked
/// ([`om_private::keep`]). Second review, finding HV2-5: the command
/// that starts a run makes the run's folder, before a task's start state is
/// copied into it and before the run begins. Made by the copy it had the
/// umask's mode, and every run would record that its folder had stood open.
///
/// Review of the second round's fixes, finding H4-1: `keep` refuses under a
/// directory every account can write, and a run's command can make the
/// command's own folder one (`chmod 777`). The command's folder is closed
/// again first ([`CommandFolder::before_a_run`]), and so is the cell's or
/// the arm's under it ([`CommandFolder::run`]), so one such command does
/// not end the arms run or the trial at the next run's folder.
pub(crate) fn run_folder_of(
    folder: &mut CommandFolder,
    cell: &str,
    name: &str,
) -> Result<PathBuf, String> {
    folder.before_a_run()?;
    let dir = folder.out().join(cell).join(name);
    folder.run(&dir)?;
    Ok(dir)
}

fn spawn(
    exe: &Path,
    folder: &CommandFolder,
    args: &[String],
    name: &str,
    dir: &Path,
) -> Result<Child, String> {
    let stdout = fs::File::create(dir.with_extension("stdout"))
        .map_err(|e| format!("cannot create the stdout file of {name}: {e}"))?;
    let stderr = fs::File::create(dir.with_extension("stderr"))
        .map_err(|e| format!("cannot create the stderr file of {name}: {e}"))?;
    Command::new(exe)
        .args(args)
        .current_dir(folder.out())
        .env(crate::shell::LEAD_VAR, &folder.lead)
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(stderr)
        .spawn()
        .map_err(|e| format!("cannot start the run of {name}: {e}"))
}

/// How a run of a cell ended.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Exit {
    /// None: stopped at the wall, or by a signal.
    pub(crate) code: Option<i32>,
    pub(crate) millis: u128,
}

impl std::fmt::Display for Exit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.code {
            Some(c) => write!(f, "{c}"),
            None => f.write_str("none"),
        }
    }
}

/// Runs one cell: every task, at most `parallel` at once, each stopped at
/// `wall`, pumping `pump` at every look. Returns how each task's run ended,
/// in task order.
///
/// Second review, finding HV2-4: once a run ended or was stopped, its
/// folder is looked at again and closed ([`CommandFolder::child`]). A run that ends by
/// itself closes its own folder; one stopped at its wall did not get to.
/// What the check found is kept by `folder`, the command's own: a line for
/// each folder that had not stood closed.
pub(crate) fn run_cell(
    folder: &mut CommandFolder,
    runs: &[(String, Vec<String>)],
    cell: &str,
    parallel: usize,
    wall: u64,
    mut pump: Option<&mut dyn FnMut() -> Result<(), String>>,
) -> Result<Vec<Exit>, String> {
    let out = folder.out().to_path_buf();
    // The folder of run `i` and its name in a record line.
    let place = |i: usize| -> (PathBuf, String) {
        let name = &runs[i].0;
        (out.join(cell).join(name), format!("{cell}/{name}"))
    };
    let exe = std::env::current_exe().map_err(|e| format!("cannot name this program: {e}"))?;
    let mut exits = vec![Exit::default(); runs.len()];
    let wall = Duration::from_secs(wall);
    let mut pending: VecDeque<usize> = (0..runs.len()).collect();
    let mut running: Vec<(usize, Child, Instant)> = Vec::new();
    loop {
        while running.len() < parallel {
            let Some(i) = pending.pop_front() else { break };
            let (name, args) = &runs[i];
            let dir = run_folder_of(folder, cell, name)?;
            let child = spawn(&exe, folder, args, name, &dir)?;
            running.push((i, child, Instant::now()));
        }
        if running.is_empty() && pending.is_empty() {
            break;
        }
        std::thread::sleep(POLL);
        if let Some(p) = pump.as_mut() {
            if let Err(mut why) = p() {
                for (i, mut c, _) in running.drain(..) {
                    let _ = c.kill();
                    let _ = c.wait();
                    // No record is written on this way out: what the end
                    // check of the stopped run's folder found is said
                    // beside the fault.
                    let (dir, name) = place(i);
                    let line = folder.stopped(&dir, &name);
                    if !line.is_empty() {
                        why = format!("{why}; {}", line.trim_end());
                    }
                }
                return Err(why);
            }
        }
        let mut k = 0;
        while k < running.len() {
            let (i, child, started) = &mut running[k];
            let ran = started.elapsed();
            match child
                .try_wait()
                .map_err(|e| format!("cannot wait for a run: {e}"))?
            {
                Some(status) => {
                    exits[*i] = Exit {
                        code: status.code(),
                        millis: ran.as_millis(),
                    };
                    let (dir, name) = place(*i);
                    folder.child(&dir, &name);
                    running.swap_remove(k);
                }
                None if ran >= wall => {
                    child
                        .kill()
                        .map_err(|e| format!("cannot stop a run at its wall: {e}"))?;
                    child
                        .wait()
                        .map_err(|e| format!("cannot reap a run: {e}"))?;
                    exits[*i].millis = ran.as_millis();
                    let (dir, name) = place(*i);
                    folder.child(&dir, &name);
                    running.swap_remove(k);
                }
                None => k += 1,
            }
        }
    }
    Ok(exits)
}

/// What `arms` is asked.
pub struct ArmsRequest {
    pub template: Vec<u8>,
    pub coord: Vec<u8>,
    pub out: PathBuf,
    /// The most runs of a cell at once. The command takes 1 to 64; [`arms`]
    /// does not check it, and with 0 no run would ever start.
    pub parallel: usize,
    /// `--task-set FILE`: the file's path and bytes (packet COORD-4).
    pub task_set: Option<(PathBuf, Vec<u8>)>,
    /// `--repo DIR`: the repository of the set's commit sources.
    pub repo: Option<PathBuf>,
    /// The cells to run, in the table's order.
    pub cells: Vec<Cell>,
}

/// Whether `args` give `--verifier NAME`.
pub(crate) fn gives_verifier(args: &[String], name: &str) -> bool {
    template_value(args, "--verifier") == Some(name)
}

/// One task of a set, made ready: its start state's tree digest.
pub(crate) struct Started {
    pub(crate) name: String,
    pub(crate) tree: Digest32,
    pub(crate) gate: Digest32,
}

/// Checks every file a task set names against its digest and reads every
/// gate, before anything is written; returns the gates' bytes in task
/// order. `set_dir` is the set file's directory.
pub(crate) fn check_set(
    set: &TaskSet,
    set_dir: &Path,
    repo: Option<&Path>,
) -> Result<Vec<Vec<u8>>, String> {
    let mut gates = Vec::new();
    for t in &set.tasks {
        let bytes = read_pinned(set_dir, &t.gate, t.gate_sha256, "gate file")?;
        parse_gate(&bytes).map_err(|e| format!("task {}: {e}", t.name))?;
        gates.push(bytes);
        if let crate::task_set::Source::Commit {
            patch,
            patch_sha256,
            ..
        } = &t.source
        {
            read_pinned(set_dir, patch, *patch_sha256, "patch file")?;
            if repo.is_none() {
                return Err(format!(
                    "task {} starts from a commit, and no --repo names the repository",
                    t.name
                ));
            }
        }
    }
    Ok(gates)
}

/// Writes OUT/task-set.txt and OUT/gates/NAME.txt, and makes each task's
/// start state once under OUT/start/NAME. `credentials` are the variables
/// the runs name as credentials: the helper programs that make a start
/// state are started without them (second review, finding HV2-8).
pub(crate) fn lay_out_set(
    out: &Path,
    set: &TaskSet,
    set_bytes: &[u8],
    gates: &[Vec<u8>],
    set_dir: &Path,
    repo: Option<&Path>,
    credentials: &[String],
) -> Result<Vec<Started>, String> {
    fs::write(out.join("task-set.txt"), set_bytes).map_err(|e| e.to_string())?;
    fs::create_dir_all(out.join("gates")).map_err(|e| e.to_string())?;
    fs::create_dir_all(out.join("start")).map_err(|e| e.to_string())?;
    let repo = match repo {
        Some(r) => {
            Some(fs::canonicalize(r).map_err(|e| format!("the repository {}: {e}", r.display()))?)
        }
        None => None,
    };
    let mut started = Vec::new();
    for (t, g) in set.tasks.iter().zip(gates) {
        fs::write(out.join("gates").join(format!("{}.txt", t.name)), g)
            .map_err(|e| e.to_string())?;
        let tree = materialize(
            t,
            set_dir,
            repo.as_deref(),
            &out.join("start").join(&t.name),
            credentials,
        )?;
        started.push(Started {
            name: t.name.clone(),
            tree,
            gate: t.gate_sha256,
        });
    }
    Ok(started)
}

/// The set file's directory, resolved.
pub(crate) fn set_dir_of(file: &Path) -> Result<PathBuf, String> {
    let file =
        fs::canonicalize(file).map_err(|e| format!("the task set {}: {e}", file.display()))?;
    Ok(file.parent().map(Path::to_path_buf).unwrap_or_default())
}

/// What [`read_tasks`] reads: the template, the task names and texts, and
/// the task set when one is given.
type ReadTasks = (Template, Vec<(String, Vec<u8>)>, Option<TaskSet>);

/// Reads the template and, with a task set, the set; checks the gate rule
/// of each (the module text).
fn read_tasks(req: &ArmsRequest) -> Result<ReadTasks, String> {
    match &req.task_set {
        None => {
            let template = parse_template(&req.template)?;
            let has = |o: &str| template.args.iter().any(|a| a == o);
            if !has("--verifier") || !has("--stall-limit") {
                return Err(
                    "the task set's template must give --verifier and --stall-limit: PR-COORD-1 needs a gate, and arm C0's stop is the stall limit"
                        .to_string(),
                );
            }
            if gives_verifier(&template.args, TEST_COMMAND) {
                return Err(
                    "the template gives --verifier test_command and no --task-set: its gate and workspace are per task, which only a task set gives"
                        .to_string(),
                );
            }
            let tasks = template
                .tasks
                .iter()
                .map(|(n, t)| (String::from_utf8_lossy(n).into_owned(), t.clone()))
                .collect();
            Ok((template, tasks, None))
        }
        Some((_, bytes)) => {
            let template = parse_template_settings(&req.template)?;
            if !gives_verifier(&template.args, TEST_COMMAND)
                || !template.args.iter().any(|a| a == "--stall-limit")
            {
                return Err(
                    "with --task-set the template must give --verifier test_command and --stall-limit: every task is checked by its gate, and arm C0's stop is the stall limit"
                        .to_string(),
                );
            }
            let set = parse_task_set(bytes)?;
            let tasks = set
                .tasks
                .iter()
                .map(|t| (t.name.clone(), t.text.clone()))
                .collect();
            Ok((template, tasks, Some(set)))
        }
    }
}

/// Runs every cell and writes OUT/results.txt; returns its text.
///
/// Review of the second round's fixes, finding H4-1: once OUT is taken,
/// every way out closes it and says what the end check found
/// ([`CommandFolder::to_the_end`]).
pub fn arms(req: &ArmsRequest) -> Result<String, String> {
    CommandFolder::to_the_end("arms", |folder| arms_in(req, folder))
}

/// [`arms`], with the slot its folder goes into as soon as OUT is taken.
fn arms_in(req: &ArmsRequest, folder: &mut Option<CommandFolder>) -> Result<String, String> {
    let (template, tasks, set) = read_tasks(req)?;
    let dc = parse_dispatch_coord(&req.coord)?;
    dc.without_outside_sources("`om-loop arms`")?;
    let names: Vec<String> = tasks.iter().map(|(n, _)| n.clone()).collect();
    // Packet COORD-4: every file the set names is checked against its
    // digest and every gate read, before anything is written.
    let set_dir = match &req.task_set {
        Some((file, _)) => set_dir_of(file)?,
        None => PathBuf::new(),
    };
    let gates = match &set {
        Some(set) => check_set(set, &set_dir, req.repo.as_deref())?,
        None => Vec::new(),
    };
    // Every cell's settings are held to the rules a run holds them to before
    // anything is written.
    for &cell in &req.cells {
        if matches!(cell.arm, Arm::C1 | Arm::C2) {
            let probe = DispatchCoord {
                nudges: cell.nudges,
                ..dc.clone()
            };
            for n in &names {
                probe.check_against(&template.args, n)?;
            }
        }
    }
    // Review finding HC-2: OUT holds every task's text and the children's
    // output, and is this account's own closed directory before the first.
    crate::dispatch::new_or_empty(&req.out, "arms")?;
    let out = fs::canonicalize(&req.out).map_err(|e| e.to_string())?;
    let folder = folder.insert(CommandFolder::taken(&out)?);
    folder.lead = crate::shell::lead_of(&template.args)?;
    fs::create_dir_all(out.join("tasks"))
        .map_err(|e| format!("cannot create {}: {e}", req.out.display()))?;
    // Second review, finding HV2-8: each run holds the credential the
    // template names, and each run's own warning goes to a file under OUT.
    // It is said once here, where the operator reads, with what the cells
    // that run change of the template: a gate with a task set, and no shell
    // tool in the W cells.
    let mut reach = crate::record_lines::Reach::of_template(&template.args);
    let plans = |c: &Cell| matches!(c.arm, Arm::W0 | Arm::W1);
    let run: Vec<Cell> = (req.cells.iter().copied())
        .filter(|c| not_run(*c).is_none())
        .collect();
    reach.gate = set.is_some();
    reach.shell &= run.iter().any(|c| !plans(c));
    let credentials = reach.variables();
    let reach = crate::record_lines::children_s_reach("arms", &reach);
    for (n, t) in &tasks {
        let path = out.join("tasks").join(format!("{n}.txt"));
        fs::write(&path, t).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    }
    fs::write(out.join("template.txt"), &req.template).map_err(|e| e.to_string())?;
    fs::write(out.join("coord.txt"), &req.coord).map_err(|e| e.to_string())?;
    // Packet COORD-4: the set and its gates as read, and each task's start
    // state, made once.
    let started = match (&set, &req.task_set) {
        (Some(set), Some((_, bytes))) => {
            let repo = req.repo.as_deref();
            lay_out_set(&out, set, bytes, &gates, &set_dir, repo, &credentials)?
        }
        _ => Vec::new(),
    };

    let mut table = format!(
        "{RESULTS_HEADER}\ncell nudges coordinator tasks passed tokens passed_per_mtok tokens_per_task redesigns redesign_then_pass own_stop_failing no_record\n"
    );
    if let Some(set) = &set {
        table.push_str(&format!(
            "task-set sha256={} tasks={}\n",
            set.digest,
            set.tasks.len()
        ));
    }
    let mut details = String::new();
    for &cell in &req.cells {
        let cname = cell.name();
        if let Some(why) = not_run(cell) {
            table.push_str(&format!("{cname} on - {why}\n"));
            continue;
        }
        // Packet COORD-4: each run's fresh copy of its task's start.
        for st in &started {
            copy_tree(
                &out.join("start").join(&st.name),
                &run_folder_of(folder, &cname, &st.name)?.join("work"),
                st.tree,
            )?;
        }
        let runs: Vec<(String, Vec<String>)> = names
            .iter()
            .map(|n| {
                let mut args = template.args.clone();
                args.extend(["--out".to_string(), format!("{cname}/{n}")]);
                if let Some(st) = started.iter().find(|st| &st.name == n) {
                    args.extend([
                        "--workspace".to_string(),
                        format!("{cname}/{n}/work"),
                        "--workspace-commit".to_string(),
                        st.tree.to_string(),
                        "--executor-label".to_string(),
                        format!("{n}/work"),
                        "--gate".to_string(),
                        format!("gates/{n}.txt"),
                    ]);
                }
                args.extend(cell_args(cell, &dc, n));
                args.push(format!("tasks/{n}.txt"));
                (n.clone(), args)
            })
            .collect();
        let agents: Vec<Vec<u8>> = names.iter().map(|n| n.as_bytes().to_vec()).collect();
        let (exits, coordinator) = match cell.arm {
            // C1's runs make their own queues on a spool no one reads.
            Arm::C0 | Arm::C1 | Arm::W0 | Arm::W1 => (
                run_cell(
                    folder,
                    &runs,
                    &cname,
                    req.parallel,
                    template.wall_seconds,
                    None,
                )?,
                "none".to_string(),
            ),
            Arm::C2 => {
                let spool = out.join(&cname).join(DISPATCH_SPOOL);
                let err = |e: om_ir::OmError| format!("{cname}: the coordinator: {e}");
                let mut side = SpoolCoordinator::open(&spool, &agents).map_err(err)?;
                let store = DirStore::open(out.join(&cname).join("coord/store")).map_err(err)?;
                // Findings H-01/H-03: the chain is journaled as it is minted.
                let mut c = Coordinator::open_journaled(
                    dc.coordinator,
                    &agents,
                    store,
                    None,
                    &out.join(&cname).join("coord/coord.log"),
                )
                .map_err(err)?;
                // Packet GOV-5: a governed coordinator (`governed on` in the
                // coord file) shows each nudge to a Shadow regulator first;
                // its log sits beside the chain.
                let coord_dir = out.join(&cname).join("coord");
                let mut regulator = if dc.governed {
                    Some(ShadowRegulator::create(&coord_dir).map_err(err)?)
                } else {
                    None
                };
                if let Some(r) = regulator.as_mut() {
                    c.govern(r).map_err(err)?;
                }
                let exits = {
                    let mut pump =
                        || -> Result<(), String> { c.pump(&mut side).map(|_| ()).map_err(err) };
                    run_cell(
                        folder,
                        &runs,
                        &cname,
                        req.parallel,
                        template.wall_seconds,
                        Some(&mut pump),
                    )?
                };
                c.pump_rest(&mut side).map_err(err)?;
                let closed = c.close().map_err(err)?;
                let head = closed.log.head();
                let head_file = out.join(&cname).join("coord/coord.head");
                fs::write(&head_file, format!("{head}\n"))
                    .map_err(|e| format!("cannot write {}: {e}", head_file.display()))?;
                // The coordinator replays against the taps before the table
                // names it.
                let mut taps = Vec::new();
                for a in &agents {
                    let tap =
                        read_recorded_tap(&spool, a, &closed.log).map_err(|e| err(e.into()))?;
                    if let Some(t) = tap.chain {
                        taps.push((a.clone(), t));
                    }
                }
                let chains: Vec<(&[u8], &LoopLog)> =
                    taps.iter().map(|(a, l)| (a.as_slice(), l)).collect();
                let replayed =
                    replay_coordinator(&closed.log, &dc.coordinator, &closed.store, &chains)
                        .map_err(|e| format!("{cname}: the coordinator does not replay: {e}"))?;
                // The regulator log is bound to the chain before the table
                // names the cell governed.
                let governed = if dc.governed {
                    let kinds: Vec<_> = closed
                        .log
                        .entries()
                        .iter()
                        .map(|e| &e.body().kind)
                        .collect();
                    let g = verify_coord_governed(&coord_dir, &kinds)
                        .map_err(|e| format!("{cname}: the coordinator's regulator log: {e}"))?;
                    format!(",governed={},moved={}", g.verdicts, g.moved)
                } else {
                    String::new()
                };
                (
                    exits,
                    format!(
                        "rule(head={head},sent={},took={}{governed})",
                        replayed.sent, replayed.took
                    ),
                )
            }
        };
        let rows: Vec<RunRow> = names
            .iter()
            .zip(exits)
            .map(|(n, exit)| RunRow {
                task: n.clone(),
                exit,
                measured: read_run(&out.join(&cname).join(n)).and_then(|(log, _)| measure(&log)),
            })
            .collect();
        let t = totals(&rows);
        table.push_str(&format!(
            "{cname} {} {coordinator} {} {} {} {} {} {} {} {} {}\n",
            if cell.nudges { "on" } else { "off" },
            t.tasks,
            t.passed,
            t.tokens,
            per_million(t.passed, t.tokens),
            if t.with_record == 0 {
                "n/a".to_string()
            } else {
                (t.tokens / u64::from(t.with_record)).to_string()
            },
            t.redesigns,
            t.redesign_then_pass,
            t.own_stop_failing,
            t.no_record,
        ));
        for r in &rows {
            let exit = r.exit;
            let what = match &r.measured {
                Ok(m) => format!(
                    "passed={} tokens={} redesigns={} redesign_then_pass={} own_stop_failing={} calls={} untyped={}",
                    if m.passed { "yes" } else { "no" },
                    m.tokens,
                    m.redesigns,
                    m.redesign_then_pass,
                    if m.own_stop_failing { "yes" } else { "no" },
                    m.calls,
                    m.untyped,
                ),
                Err(why) => format!("no_record: {}", why.replace('\n', " ")),
            };
            let (ran, not_run) = checks_of(&out.join(&cname).join(&r.task));
            details.push_str(&format!(
                "run {cname} {} exit={exit} {what} checks={ran} checks_not_run={not_run} millis={}\n",
                r.task, exit.millis
            ));
        }
    }
    for st in &started {
        details.push_str(&format!(
            "start {} tree={} gate={}\n",
            st.name, st.tree, st.gate
        ));
    }
    // Second review, finding HV2-4: OUT was closed when the command began,
    // and a run's command can open it meanwhile (a jail does not govern a
    // mode). It is looked at again before the results are written. The
    // lines of the credential (finding HV2-8), of the runs' folders and of
    // OUT are empty for a command that names no credential and whose
    // folders stood closed: its results are byte for byte those of before.
    // Finding H4-1: the lines kept when OUT was closed before a run stand
    // before the end check's line.
    let (own_lines, unkept) = folder.at_the_end();
    let text = format!("{table}{details}{reach}{}{own_lines}", folder.children());
    let results = folder.way()?.join("results.txt");
    fs::write(&results, &text).map_err(|e| format!("cannot write {}: {e}", results.display()))?;
    folder.recorded();
    if let Some(unkept) = unkept {
        return Err(unkept.error("the folder of the arms run", "results.txt"));
    }
    Ok(text)
}

fn usage(why: &str) -> ExitCode {
    eprintln!("om-loop arms: {why}");
    eprintln!(
        "usage: om-loop arms --template FILE --coord FILE --out OUT [--parallel N] [--task-set FILE [--repo DIR]] [--cells NAME,...]"
    );
    ExitCode::from(2)
}

/// `om-loop arms ...` (the arguments after `arms`).
pub fn arms_command(args: &[String]) -> ExitCode {
    let mut template: Option<PathBuf> = None;
    let mut coord: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut parallel = 1usize;
    let mut task_set: Option<PathBuf> = None;
    let mut repo: Option<PathBuf> = None;
    let mut cells = CELLS.to_vec();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let Some(v) = it.next() else {
            return usage(&format!("{a} needs a value"));
        };
        match a.as_str() {
            "--template" => template = Some(v.into()),
            "--coord" => coord = Some(v.into()),
            "--out" => out = Some(v.into()),
            "--task-set" => task_set = Some(v.into()),
            "--repo" => repo = Some(v.into()),
            "--cells" => match cells_named(v) {
                Ok(named) => cells = named,
                Err(why) => return usage(&why),
            },
            "--parallel" => match v.parse::<usize>() {
                Ok(n) if (1..=crate::dispatch::MAX_PARALLEL).contains(&n) => parallel = n,
                _ => {
                    return usage(&format!(
                        "--parallel needs a number from 1 to {}, got {v:?}",
                        crate::dispatch::MAX_PARALLEL
                    ))
                }
            },
            other => return usage(&format!("unknown argument {other:?}")),
        }
    }
    let (Some(template), Some(coord), Some(out)) = (template, coord, out) else {
        return usage("--template, --coord and --out are required");
    };
    if repo.is_some() && task_set.is_none() {
        return usage("--repo needs --task-set: it is the repository of the set's commit sources");
    }
    let read = |p: &Path, what: &str| {
        fs::read(p).map_err(|e| format!("cannot read the {what} {}: {e}", p.display()))
    };
    let set = match &task_set {
        None => Ok(None),
        Some(p) => read(p, "task set").map(|b| Some((p.clone(), b))),
    };
    let req = match (
        read(&template, "template"),
        read(&coord, "coordinator policy file"),
        set,
    ) {
        (Ok(t), Ok(c), Ok(set)) => ArmsRequest {
            template: t,
            coord: c,
            out,
            parallel,
            task_set: set,
            repo,
            cells,
        },
        (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
            eprintln!("om-loop arms: {e}");
            return ExitCode::from(1);
        }
    };
    match arms(&req) {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("om-loop arms: {why}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_option_given_twice_is_read_as_a_run_takes_it() {
        let args = [
            "--verifier",
            "test_command",
            "--verifier",
            "engineering_verify",
        ];
        let args = args.map(str::to_string);
        assert!(!gives_verifier(&args, "test_command"));
        assert!(gives_verifier(&args, "engineering_verify"));
    }

    const FILE: &str = "om-loop dispatch coord v1\nrepeat-window 8\nrepeat-count 3\nfailing-streak 4\ngrace-turns 3\nenvelope none\nanswerer rule\nredesign-bound 4\nwait-ms 30000\non-silence close\nmax-redesigns 2\nsame-approach 2\nnudges off\n";

    #[test]
    fn each_cell_gives_its_runs_the_arm_s_settings() {
        let dc = parse_dispatch_coord(FILE.as_bytes()).unwrap();
        assert!(cell_args(CELLS[0], &dc, "t").is_empty());
        // The plans this build makes have typed calls, so a coordinated one
        // is version 20 or later, whatever the coordination policy's own.
        let why = not_run(CELLS[1]).unwrap();
        let v = om_harness::ir::harness_loop::LOOP_PLAN_VERSION_TYPED_CALLS;
        assert!(why.contains(&format!("(version {v} or later;")), "{why}");
        let c1 = cell_args(CELLS[3], &dc, "t").join(" ");
        assert_eq!(
            c1,
            "--coord-agent t --coord-spool C1-on/spool --coord-wait-ms 0 --coord-on-silence own --coord-max-redesigns 2 --coord-same-approach 2 --coord-nudges"
        );
        let c2 = cell_args(CELLS[4], &dc, "t").join(" ");
        assert_eq!(
            c2,
            "--coord-agent t --coord-spool C2-off/spool --coord-wait-ms 30000 --coord-on-silence close --coord-max-redesigns 2 --coord-same-approach 2"
        );
        let names: Vec<String> = CELLS.iter().map(Cell::name).collect();
        assert_eq!(
            names,
            ["C0-off", "C0-on", "C1-off", "C1-on", "C2-off", "C2-on"]
        );
        let named = cells_named("W1-off,W0-off,C0-off").unwrap();
        let [w0, w1] = WORK_CELLS;
        assert_eq!(named, [CELLS[0], w0, w1]);
        assert_eq!(cell_args(w0, &dc, "t"), ["--work-plans"]);
        assert_eq!(cell_args(w1, &dc, "t"), ["--work-plans", "--rerun-checks"]);
        let unknown = cells_named("W0-on").unwrap_err();
        assert!(unknown.ends_with("C2-on, W0-off, W1-off"), "{unknown}");
        assert!(cells_named("C0-off,C0-off").unwrap_err().contains("twice"));
    }

    /// Every run is told where the granted paths led before the first one.
    #[test]
    fn a_run_is_told_where_the_shell_s_paths_led() {
        let base = std::env::temp_dir().join(format!("om-arms-lead-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        om_private::keep(&base).unwrap();
        let mut folder = CommandFolder::taken(&base).unwrap();
        folder.lead = "read=[] write=[\"/x\"]".into();
        let args = ["-c", "printf %s \"$OM_LOOP_SHELL_GRANTS_LEAD\""].map(String::from);
        let dir = base.join("run");
        let mut child = spawn(Path::new("/bin/sh"), &folder, &args, "a run", &dir).unwrap();
        assert!(child.wait().unwrap().success());
        let told = fs::read_to_string(dir.with_extension("stdout")).unwrap();
        assert_eq!(told, folder.lead);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn passed_per_million_tokens_is_exact_to_three_places() {
        assert_eq!(per_million(1, 1_000_000), "1.000");
        assert_eq!(per_million(2, 3_000_000), "0.666");
        assert_eq!(per_million(3, 1_500), "2000.000");
        assert_eq!(per_million(1, 0), "n/a");
    }
}
