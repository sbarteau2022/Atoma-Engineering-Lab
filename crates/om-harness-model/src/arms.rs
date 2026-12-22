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
//!   such mode: a coordinated plan (version 19) turns an order and its own
//!   stall limit into redesigns. The table says so on the cell's line.
//! - **C1**: a redesign with no coordinator: `--coord-wait-ms 0
//!   --coord-on-silence own` and the file's redesign bounds, on a spool no
//!   one reads (OUT/C1-off/spool, OUT/C1-on/spool).
//! - **C2**: a redesign with the coordinator, the rule answerer: the file's
//!   children's settings, and one coordinator per cell over that cell's
//!   runs, pumped every 10 ms as `om-loop dispatch --coord` pumps it, its
//!   chain written to OUT/CELL/coord/ and replayed against the runs' taps
//!   before the table is written.
//!
//! Cells run one after another in the order C0-off, C1-off, C1-on, C2-off,
//! C2-on; within a cell at most `--parallel N` runs at once (default 1).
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
//! One line per cell, then one line per run. Text, no JSON. Exit 0 when
//! the table is written, 1 when refused before or a coordinator does not
//! replay, 2 on a usage error.

use crate::coord_run::{parse_dispatch_coord, DispatchCoord, DISPATCH_SPOOL};
use crate::dispatch::parse_template;
use om_harness::coord::{read_tap_chain, replay_coordinator, Coordinator, SpoolCoordinator};
use om_harness::{replay_loop, DirStore, LoopLog};
use om_ir::harness_loop::{EntryKind, GateResult, LoopOutcome, LoopPlan, OnSilence};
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
}

/// One cell of the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub arm: Arm,
    pub nudges: bool,
}

impl Cell {
    pub fn name(&self) -> String {
        let arm = match self.arm {
            Arm::C0 => "C0",
            Arm::C1 => "C1",
            Arm::C2 => "C2",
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

/// Why a cell is not run, when it is not.
pub fn not_run(cell: Cell) -> Option<&'static str> {
    match cell {
        Cell {
            arm: Arm::C0,
            nudges: true,
        } => Some(
            "not run: the card asks for nudges with no redesign, and this build's coordinated plan (version 19) turns an order and its own stall limit into redesigns; no plan has nudges alone",
        ),
        _ => None,
    }
}

/// The `--coord-*` arguments of a cell's run named `agent`; none for C0.
pub fn cell_args(cell: Cell, dc: &DispatchCoord, agent: &str) -> Vec<String> {
    let spool = PathBuf::from(cell.name()).join(DISPATCH_SPOOL);
    match cell.arm {
        Arm::C0 => Vec::new(),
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
    pub passed: bool,
    pub tokens: u64,
    pub redesigns: u32,
    pub redesign_then_pass: u32,
    pub own_stop_failing: bool,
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
            _ => {}
        }
    }
    m.own_stop_failing =
        matches!(outcome, LoopOutcome::Stalled | LoopOutcome::Halted) && last_attempt_failed;
    Ok(m)
}

/// A run's chain read against its head and replayed from its store.
fn read_run(dir: &Path) -> Result<LoopLog, String> {
    let head_text =
        fs::read_to_string(dir.join("loop.head")).map_err(|e| format!("no loop.head: {e}"))?;
    let head = crate::dispatch::digest_from_hex(head_text.trim())
        .ok_or_else(|| "loop.head is not a digest".to_string())?;
    let log = LoopLog::read_verified(&dir.join("loop.log"), head)
        .map_err(|e| format!("loop.log does not verify: {e}"))?;
    let plan = LoopPlan::decode(&fs::read(dir.join("plan.bin")).map_err(|e| e.to_string())?)
        .map_err(|e| format!("plan.bin does not decode: {e}"))?;
    let mut store = DirStore::open(dir.join("store")).map_err(|e| e.to_string())?;
    replay_loop(&plan, &log, &mut store).map_err(|e| format!("the run does not replay: {e}"))?;
    Ok(log)
}

/// One run's line of the table.
struct RunRow {
    task: String,
    exit: Option<i32>,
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

fn spawn(exe: &Path, out: &Path, args: &[String], name: &str, dir: &Path) -> Result<Child, String> {
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let stdout = fs::File::create(dir.with_extension("stdout"))
        .map_err(|e| format!("cannot create the stdout file of {name}: {e}"))?;
    let stderr = fs::File::create(dir.with_extension("stderr"))
        .map_err(|e| format!("cannot create the stderr file of {name}: {e}"))?;
    Command::new(exe)
        .args(args)
        .current_dir(out)
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(stderr)
        .spawn()
        .map_err(|e| format!("cannot start the run of {name}: {e}"))
}

/// Runs one cell: every task, at most `parallel` at once, each stopped at
/// `wall`, pumping `pump` at every look. Returns each task's exit code
/// (`None`: stopped at the wall or never started) in task order.
fn run_cell(
    out: &Path,
    runs: &[(String, Vec<String>)],
    cell: &str,
    parallel: usize,
    wall: u64,
    mut pump: Option<&mut dyn FnMut() -> Result<(), String>>,
) -> Result<Vec<Option<i32>>, String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot name this program: {e}"))?;
    let mut exits: Vec<Option<i32>> = vec![None; runs.len()];
    let mut pending: VecDeque<usize> = (0..runs.len()).collect();
    let mut running: Vec<(usize, Child, Instant)> = Vec::new();
    loop {
        while running.len() < parallel {
            let Some(i) = pending.pop_front() else { break };
            let (name, args) = &runs[i];
            let dir = out.join(cell).join(name);
            let child = spawn(&exe, out, args, name, &dir)?;
            running.push((i, child, Instant::now() + Duration::from_secs(wall)));
        }
        if running.is_empty() && pending.is_empty() {
            break;
        }
        std::thread::sleep(POLL);
        if let Some(p) = pump.as_mut() {
            if let Err(why) = p() {
                for (_, mut c, _) in running.drain(..) {
                    let _ = c.kill();
                    let _ = c.wait();
                }
                return Err(why);
            }
        }
        let mut k = 0;
        while k < running.len() {
            let (i, child, deadline) = &mut running[k];
            match child
                .try_wait()
                .map_err(|e| format!("cannot wait for a run: {e}"))?
            {
                Some(status) => {
                    exits[*i] = status.code();
                    running.swap_remove(k);
                }
                None if Instant::now() >= *deadline => {
                    child
                        .kill()
                        .map_err(|e| format!("cannot stop a run at its wall: {e}"))?;
                    child
                        .wait()
                        .map_err(|e| format!("cannot reap a run: {e}"))?;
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
    pub parallel: usize,
}

/// Runs every cell and writes OUT/results.txt; returns its text.
pub fn arms(req: &ArmsRequest) -> Result<String, String> {
    let template = parse_template(&req.template)?;
    let has = |o: &str| template.args.iter().any(|a| a == o);
    if !has("--verifier") || !has("--stall-limit") {
        return Err(
            "the task set's template must give --verifier and --stall-limit: PR-COORD-1 needs a gate, and arm C0's stop is the stall limit"
                .to_string(),
        );
    }
    let dc = parse_dispatch_coord(&req.coord)?;
    let names: Vec<String> = template
        .tasks
        .iter()
        .map(|(n, _)| String::from_utf8_lossy(n).into_owned())
        .collect();
    // Every cell's settings are held to the rules a run holds them to before
    // anything is written.
    for cell in CELLS {
        if cell.arm != Arm::C0 && not_run(cell).is_none() {
            let probe = DispatchCoord {
                nudges: cell.nudges,
                ..dc.clone()
            };
            for n in &names {
                probe.check_against(&template.args, n)?;
            }
        }
    }
    if let Ok(mut entries) = fs::read_dir(&req.out) {
        if entries.next().is_some() {
            return Err(format!(
                "{} already holds files; arms writes to a new or empty directory",
                req.out.display()
            ));
        }
    }
    fs::create_dir_all(req.out.join("tasks"))
        .map_err(|e| format!("cannot create {}: {e}", req.out.display()))?;
    let out = fs::canonicalize(&req.out).map_err(|e| e.to_string())?;
    for (n, t) in &template.tasks {
        let path = out
            .join("tasks")
            .join(format!("{}.txt", String::from_utf8_lossy(n)));
        fs::write(&path, t).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    }
    fs::write(out.join("template.txt"), &req.template).map_err(|e| e.to_string())?;
    fs::write(out.join("coord.txt"), &req.coord).map_err(|e| e.to_string())?;

    let mut table = format!(
        "{RESULTS_HEADER}\ncell nudges coordinator tasks passed tokens passed_per_mtok tokens_per_task redesigns redesign_then_pass own_stop_failing no_record\n"
    );
    let mut details = String::new();
    for cell in CELLS {
        let cname = cell.name();
        if let Some(why) = not_run(cell) {
            table.push_str(&format!("{cname} on - {why}\n"));
            continue;
        }
        let runs: Vec<(String, Vec<String>)> = names
            .iter()
            .map(|n| {
                let mut args = template.args.clone();
                args.extend(["--out".to_string(), format!("{cname}/{n}")]);
                args.extend(cell_args(cell, &dc, n));
                args.push(format!("tasks/{n}.txt"));
                (n.clone(), args)
            })
            .collect();
        let agents: Vec<Vec<u8>> = names.iter().map(|n| n.as_bytes().to_vec()).collect();
        let (exits, coordinator) = match cell.arm {
            // C1's runs make their own queues on a spool no one reads.
            Arm::C0 | Arm::C1 => (
                run_cell(
                    &out,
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
                let mut c = Coordinator::open(dc.coordinator, &agents, store, None).map_err(err)?;
                let exits = {
                    let mut pump =
                        || -> Result<(), String> { c.pump(&mut side).map(|_| ()).map_err(err) };
                    run_cell(
                        &out,
                        &runs,
                        &cname,
                        req.parallel,
                        template.wall_seconds,
                        Some(&mut pump),
                    )?
                };
                c.pump(&mut side).map_err(err)?;
                let closed = c.close().map_err(err)?;
                let head = closed
                    .log
                    .write_new(&out.join(&cname).join("coord/coord.log"))
                    .map_err(err)?;
                fs::write(
                    out.join(&cname).join("coord/coord.head"),
                    format!("{head}\n"),
                )
                .map_err(|e| e.to_string())?;
                // The coordinator replays against the taps before the table
                // names it.
                let mut taps = Vec::new();
                for a in &agents {
                    if let Some(t) = read_tap_chain(&spool, a).map_err(err)? {
                        taps.push((a.clone(), t));
                    }
                }
                let chains: Vec<(&[u8], &LoopLog)> =
                    taps.iter().map(|(a, l)| (a.as_slice(), l)).collect();
                let replayed =
                    replay_coordinator(&closed.log, &dc.coordinator, &closed.store, &chains)
                        .map_err(|e| format!("{cname}: the coordinator does not replay: {e}"))?;
                (
                    exits,
                    format!(
                        "rule(head={head},sent={},took={})",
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
                measured: read_run(&out.join(&cname).join(n)).and_then(|log| measure(&log)),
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
            let exit = r.exit.map_or("none".to_string(), |c| c.to_string());
            let what = match &r.measured {
                Ok(m) => format!(
                    "passed={} tokens={} redesigns={} redesign_then_pass={} own_stop_failing={}",
                    if m.passed { "yes" } else { "no" },
                    m.tokens,
                    m.redesigns,
                    m.redesign_then_pass,
                    if m.own_stop_failing { "yes" } else { "no" }
                ),
                Err(why) => format!("no_record: {}", why.replace('\n', " ")),
            };
            details.push_str(&format!("run {cname} {} exit={exit} {what}\n", r.task));
        }
    }
    let text = format!("{table}{details}");
    fs::write(out.join("results.txt"), &text).map_err(|e| e.to_string())?;
    Ok(text)
}

fn usage(why: &str) -> ExitCode {
    eprintln!("om-loop arms: {why}");
    eprintln!("usage: om-loop arms --template FILE --coord FILE --out OUT [--parallel N]");
    ExitCode::from(2)
}

/// `om-loop arms ...` (the arguments after `arms`).
pub fn arms_command(args: &[String]) -> ExitCode {
    let mut template: Option<PathBuf> = None;
    let mut coord: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut parallel = 1usize;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let Some(v) = it.next() else {
            return usage(&format!("{a} needs a value"));
        };
        match a.as_str() {
            "--template" => template = Some(v.into()),
            "--coord" => coord = Some(v.into()),
            "--out" => out = Some(v.into()),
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
    let read = |p: &Path, what: &str| {
        fs::read(p).map_err(|e| format!("cannot read the {what} {}: {e}", p.display()))
    };
    let req = match (
        read(&template, "template"),
        read(&coord, "coordinator policy file"),
    ) {
        (Ok(t), Ok(c)) => ArmsRequest {
            template: t,
            coord: c,
            out,
            parallel,
        },
        (Err(e), _) | (_, Err(e)) => {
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

    const FILE: &str = "om-loop dispatch coord v1\nrepeat-window 8\nrepeat-count 3\nfailing-streak 4\ngrace-turns 3\nenvelope none\nanswerer rule\nredesign-bound 4\nwait-ms 30000\non-silence close\nmax-redesigns 2\nsame-approach 2\nnudges off\n";

    #[test]
    fn each_cell_gives_its_runs_the_arm_s_settings() {
        let dc = parse_dispatch_coord(FILE.as_bytes()).unwrap();
        assert!(cell_args(CELLS[0], &dc, "t").is_empty());
        assert!(not_run(CELLS[1]).is_some());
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
    }

    #[test]
    fn passed_per_million_tokens_is_exact_to_three_places() {
        assert_eq!(per_million(1, 1_000_000), "1.000");
        assert_eq!(per_million(2, 3_000_000), "0.666");
        assert_eq!(per_million(3, 1_500), "2000.000");
        assert_eq!(per_million(1, 0), "n/a");
    }
}
