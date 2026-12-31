//! Runs work plans (packet KIT-3, ONE_MIND.md §8.4.43): the driver of
//! [`WorkCore`], and the gate of each kind of step.
//!
//! [`WorkRunner`] is the transport behind the `work` tool and the tools of a
//! run's kit. A call hands it a plan's canonical bytes, or a kit tool's texts,
//! never the model's JSON. It starts the steps the core allows, each on its
//! own thread, waits for one to end, tells the core, and goes on until the
//! core has an outcome. There is no async runtime: a step is a process to wait
//! for, and at most [`MAX_SOLUTIONS`](om_harness::ir::work_plan::MAX_SOLUTIONS)
//! run at once.
//!
//! # Where a step runs
//!
//! - A `read` runs in the workspace, which its jail grants read-only.
//! - An `edit` is made by the harness, and a `change` runs, in the solution's
//!   own copy of the workspace.
//! - A `check` runs in a clean copy: the workspace as the call found it with
//!   what the solution has changed in scope, and nothing else. The checks
//!   between two edits or changes share one.
//!
//! A check that ran before on the same files is not run: the result of that
//! run is used, and named ([`crate::work_recall`]). The checks of one copy are
//! used again together, up to the first that does not pass, or none is.
//!
//! The copies of a call are under `OUT/plan/N/`, are granted to no other
//! step's jail (a read sees the files directly in the folder of each call
//! before its own, and of its own call only its solution's step outputs) and are removed when they are no longer needed. The draft of
//! the run's kit is copied with the workspace. The paths of `--shell-write`
//! are not: every solution writes the same ones.
//!
//! # What a call leaves
//!
//! `OUT/plan/N/plan.bin` is written before anything runs (and `args.bin`, for
//! a kit tool); `report.txt` is the call's result; `events.txt` is every start
//! and end in the order they came, which is all the core decided from; and
//! `S.T*.out` is the whole output of a step. The report holds no time and no
//! path outside the run, so the same ends give the same report.
//!
//! # Faults
//!
//! What a plan did wrong is told to the model as the plan's failure. What the
//! harness could not do (a copy that does not match, a workspace changed
//! underneath, a disk that is full) is an `Err`, which ends the run and names
//! it.
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried.

use crate::shell::also;
use crate::tree::{self, at, Fault, Node, Tree};
use crate::work_core::{check_lists, last_checks, End, Fate, StepId, WorkCore};
use crate::work_recall::{Named, Ran, Results, NOT_RUN};
use om_harness::ir::harness::{Budget, Command, Ended, ToolId};
use om_harness::ir::work_plan::{decode_args, Class, KitTool, Order, Step, WorkPlan, DRAFT};
use om_harness::{
    sha256, CallLimits, Executor, Jail, ProcessConfig, ProcessExecutor, ToolTransport,
    TransportReply,
};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// Hashed first in the runner's identity. `v5` had no bound on what a
/// `change` leaves (`v6`: [`MAX_COPY`] in scope, [`MAX_READ`] in all). `v4` followed the names of what it
/// granted anew for each step, and ended a step's processes as
/// `om-harness-process-executor-tree-v1` did; the runs recorded under it
/// replay, since a replay runs no step.
pub const RUNNER_SCHEME: &str = "om-loop work runner v6";
/// The largest workspace a change plan copies, in bytes of its files.
pub const MAX_COPY: u64 = 512 << 20;
/// Most bytes of files in a copy that is read back after a `change`, in scope
/// or not: what bounds the time of reading it.
const MAX_READ: u64 = 16 * MAX_COPY;
/// Most bytes a script may write to its output.
pub const MAX_OUTPUT: u64 = 1 << 20;
/// Most bytes of a report.
pub const MAX_REPORT: usize = 15_000;
/// Most paths a line of a report names.
const MAX_PATHS: usize = 12;

/// The code of a script under `pipefail` when a program in a pipe was ended
/// by writing to a reader that had stopped: 128 and SIGPIPE.
const PIPE_CLOSED: i32 = 141;

fn exited(code: i32) -> String {
    let why = match code {
        PIPE_CLOSED => {
            ": a program was ended by writing to a pipe whose reader had stopped, as `head` does"
        }
        _ => "",
    };
    format!("exited with code {code}{why}")
}

/// Runs before every script: its errors go where its output goes, and it
/// starts in the workspace.
const BEFORE: &str = "exec 2>&1\ncd -- \"$WORK\" || exit 126\n";

/// What a runner is made of.
pub struct WorkConfig {
    /// The run's directory, absolute and free of links. `work` in it is the
    /// workspace.
    pub out: PathBuf,
    /// The environment of every script, beside its own `WORK` and `ARG_name`.
    pub env: Vec<(Vec<u8>, Vec<u8>)>,
    /// The jail of every script (HARDEN-1 finding H-7), with what it may
    /// read and write beyond its copy.
    pub grants: Jail,
    /// Whether the run has a kit: `OUT/kit` and `OUT/kit-draft`.
    pub kit: bool,
    /// Whether a check that ran on the same files is not run again.
    pub recall: bool,
    /// The tools: the one whose calls are plans (no `KitTool`), and the
    /// kit's.
    pub tools: Vec<(ToolId, Option<KitTool>)>,
}

/// The jails every step's is made from, each path followed once, before the
/// first script of the run (audit JAI-1, 2026-12-26: a script put a link at
/// the name of a granted folder, and the next step was given what the link
/// led to). A step adds only what the harness made for it.
struct Jails {
    /// Of a `read`: the workspace, and nothing to write.
    look: Jail,
    /// Of a script in a copy.
    copy: Jail,
}

impl Jails {
    fn of(on: &WorkConfig) -> Result<Jails, String> {
        let mut kit = Vec::new();
        if on.kit {
            kit.push(on.out.join("kit"));
            let packs = on.out.join(crate::kit_pack::RUN_PACKS);
            if packs.is_dir() {
                kit.push(packs);
            }
        }
        let mut seen = kit.clone();
        seen.push(on.out.join("work"));
        if on.kit {
            seen.push(on.out.join("kit-draft"));
        }
        Ok(Jails {
            look: also(on.grants.clone().read_only(), seen, Vec::new())?,
            copy: also(on.grants.clone(), kit, Vec::new())?,
        })
    }
}

pub struct WorkRunner {
    on: WorkConfig,
    jails: Jails,
    identity: Digest32,
    calls: usize,
    results: Mutex<Results>,
}

impl WorkRunner {
    /// Refuses a run directory that holds `plan` already, and a workspace that
    /// is a link or a mount of its own. A refusal leaves nothing behind.
    pub fn open(on: WorkConfig) -> Result<WorkRunner, String> {
        let work = on.out.join("work");
        if work.exists() && !tree::on_one_mount(&on.out, &work).map_err(|e| e.to_string())? {
            return Err(format!(
                "{} is a mount of its own: a kept solution is renamed into it from {}, which must \
                 be on one mount with it",
                work.display(),
                on.out.display()
            ));
        }
        if work.is_symlink() {
            let work = work.display();
            return Err(format!(
                "{work} is a link: the workspace must be that directory itself"
            ));
        }
        let jails = Jails::of(&on)?;
        let plans = on.out.join("plan");
        fs::create_dir(&plans).map_err(|e| format!("cannot create {}: {e}", plans.display()))?;
        let identity = identity(&on)?;
        Ok(WorkRunner {
            on,
            jails,
            identity,
            calls: 0,
            results: Mutex::default(),
        })
    }
}

/// Everything about the runner that can change a result. A path under the
/// run's directory is named from there, so that where the run is does not
/// count.
fn identity(on: &WorkConfig) -> Result<Digest32, String> {
    let mut h = RUNNER_SCHEME.as_bytes().to_vec();
    h.push(0);
    let mut put = |b: &[u8]| {
        h.extend_from_slice(&(b.len() as u32).to_le_bytes());
        h.extend_from_slice(b);
    };
    put(BEFORE.as_bytes());
    for (k, v) in &on.env {
        put(k);
        put(v);
    }
    let read = on.grants.read().map(|path| ("read", path));
    for (kind, path) in read.chain(on.grants.write().map(|path| ("write", path))) {
        put(kind.as_bytes());
        let path = path.strip_prefix(&on.out).unwrap_or(path);
        put(path.as_os_str().as_bytes());
    }
    put(if on.kit { b"kit" } else { b"no kit" });
    put(if on.recall { b"recall" } else { b"rerun" });
    // What a `change` may write in: with a kit, a draft of it as well.
    let draft = on.kit.then(|| on.out.join("kit"));
    let jail = also(on.grants.clone(), Vec::new(), draft.into_iter().collect())?;
    for n in [jail.handled(), MAX_COPY, MAX_OUTPUT, MAX_REPORT as u64] {
        put(&n.to_le_bytes());
    }
    for (tool, _) in &on.tools {
        put(&tool.name.0);
        put(&tool.schema.0);
    }
    // What the jail closes, by name.
    put(b"jail closes");
    jail.closes().iter().for_each(|name| put(name.as_bytes()));
    Ok(sha256(&h))
}

impl ToolTransport for WorkRunner {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn tools(&self) -> Vec<ToolId> {
        self.on.tools.iter().map(|(id, _)| *id).collect()
    }

    fn call(
        &mut self,
        tool: &ToolId,
        arguments: &[u8],
        limits: &CallLimits,
    ) -> Result<TransportReply, OmError> {
        let refuse = |what: String| OmError::Refused(format!("harness.work: {what}"));
        let Some((_, kit)) = self.on.tools.iter().find(|(id, _)| id == tool) else {
            return Err(refuse(format!("no such tool (schema={})", tool.schema)));
        };
        let (plan, args) = match kit {
            None => (WorkPlan::decode(arguments)?, Vec::new()),
            Some(kit) => (kit.plan.clone(), decode_args(arguments)?),
        };
        let class = plan.check().map_err(|m| refuse(m.to_string()))?;
        self.calls += 1;
        let (lists, of) = match class {
            Class::Look => (Vec::new(), Vec::new()),
            Class::Change => check_lists(&plan),
        };
        let parts = match class {
            Class::Look => plan.solutions.len(),
            // One more for the last checks run again.
            Class::Change => lists.len() + plan.solutions.len() + 1,
        };
        let call = Call {
            on: &self.on,
            jails: &self.jails,
            number: self.calls,
            dir: self.on.out.join("plan").join(self.calls.to_string()),
            work: self.on.out.join("work"),
            plan: &plan,
            class,
            args: &args,
            results: &self.results,
            lists,
            of,
            share: Duration::from_millis(limits.wall_millis / parts as u64),
        };
        let (passed, report) = call.run(arguments).map_err(|f| refuse(f.to_string()))?;
        Ok(match passed {
            true => TransportReply::Returned(report),
            false => TransportReply::Failed(report),
        })
    }
}

/// One call.
struct Call<'a> {
    on: &'a WorkConfig,
    jails: &'a Jails,
    number: usize,
    /// `OUT/plan/N`.
    dir: PathBuf,
    work: PathBuf,
    plan: &'a WorkPlan,
    class: Class,
    args: &'a [(String, String)],
    results: &'a Mutex<Results>,
    /// The distinct lists of last checks, and the one of each solution.
    lists: Vec<&'a [Step]>,
    of: Vec<usize>,
    /// The time of each list, of each solution and of the end.
    share: Duration,
}

/// What the steps of one list or one solution hand on to the next.
struct Lane {
    left: Duration,
    /// The solution's own copy, and its tree after the last step.
    own: Option<Part>,
    /// The checks since its last edit or change.
    checks: Option<Checks>,
    /// The workspace with what the solution changed in scope, and what it
    /// changed elsewhere.
    result: Option<(Tree, Vec<Vec<u8>>)>,
}

impl Lane {
    fn discard(self) {
        let clean = self.checks.and_then(|c| c.clean);
        self.own.into_iter().chain(clean).for_each(discard);
    }

    /// Ends the checks that share a clean copy.
    fn end_checks(&mut self) {
        let clean = self.checks.take().and_then(|c| c.clean);
        clean.into_iter().for_each(discard);
    }
}

/// Checks that share a clean copy.
struct Checks {
    /// The copy's start and the scripts asked for in it so far.
    named: Named,
    /// What came of the checks from here on when they ran before.
    before: VecDeque<Did>,
    /// The copy, once one of them has run.
    clean: Option<Part>,
}

struct Part {
    dir: PathBuf,
    tree: Tree,
}

impl Part {
    fn work(&self) -> PathBuf {
        self.dir.join("work")
    }
}

/// How a step ended, why it did not pass, and what it wrote.
struct Did {
    end: End,
    why: String,
    output: Vec<u8>,
    /// The code of a script that ended by itself.
    exit: Option<i32>,
    /// The file under `OUT/plan` that holds the output, if there is any.
    file: Option<String>,
    /// The check this is the result of, when this one did not run.
    from: Option<String>,
}

impl Did {
    fn passed() -> Did {
        Did {
            end: End::Passed,
            why: String::new(),
            output: Vec::new(),
            exit: None,
            file: None,
            from: None,
        }
    }

    fn not(why: impl Into<String>) -> Did {
        Did {
            end: End::Failed,
            why: why.into(),
            ..Did::passed()
        }
    }
}

type Dids = BTreeMap<StepId, Did>;

fn write(path: &Path, bytes: &[u8]) -> Result<(), Fault> {
    fs::write(path, bytes).map_err(|e| Fault::Io(format!("cannot write {}: {e}", path.display())))
}

fn create(dir: &Path) -> Result<(), Fault> {
    fs::create_dir(dir).map_err(|e| Fault::Io(format!("cannot create {}: {e}", dir.display())))
}

/// A fault in reading the workspace is the harness's, whatever its kind.
fn underneath(fault: Fault) -> Fault {
    Fault::Io(format!("the workspace: {fault}"))
}

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

impl Call<'_> {
    /// Runs the plan: whether it passed, and the report.
    fn run(&self, sent: &[u8]) -> Result<(bool, Vec<u8>), Fault> {
        create(&self.dir)?;
        write(&self.dir.join("plan.bin"), &self.plan.encode())?;
        if !self.args.is_empty() {
            write(&self.dir.join("args.bin"), sent)?;
        }
        let (passed, report) = match self.class {
            Class::Look if !self.has(|s| matches!(s, Step::Check { .. })) => {
                self.look_plan(&Tree::default())?
            }
            _ => match (self.start()?, self.class) {
                (Err(why), _) => (false, format!("not started: {why}\n")),
                (Ok(start), Class::Look) => self.look_plan(&start)?,
                (Ok(start), Class::Change) => self.change(&start)?,
            },
        };
        let report = format!("plan {}\n{report}", self.number);
        write(&self.dir.join("report.txt"), report.as_bytes())?;
        Ok((passed, report.into_bytes()))
    }

    fn has(&self, kind: impl Fn(&Step) -> bool) -> bool {
        self.plan.steps().any(kind)
    }

    fn look_plan(&self, start: &Tree) -> Result<(bool, String), Fault> {
        let (fates, dids, lanes) = self.drive(start)?;
        lanes.into_iter().for_each(Lane::discard);
        let passed = fates.iter().all(|f| *f == Fate::Passed);
        let first = match passed {
            true => "passed: every step passed\n",
            false => "did not pass: not every solution passed\n",
        };
        Ok((passed, self.report(first, &fates, &dids)))
    }

    /// The workspace and the kit's draft, or why the plan does not start: they
    /// cannot be copied, or it names a draft in a run without a kit. The type
    /// takes the name in either run, and an edit's path is in scope.
    fn start(&self) -> Result<Result<Tree, String>, Fault> {
        let draft = |path: &&String| path.starts_with(DRAFT);
        if let Some(path) = self.plan.scope.iter().find(draft).filter(|_| !self.on.kit) {
            return Ok(Err(format!(
                "{path} is in the draft of a kit, and this run has no kit; nothing under {DRAFT} \
                 is kept"
            )));
        }
        let mut bytes = tree::size(&self.work).map_err(underneath)?;
        if self.on.kit {
            bytes += tree::size(&at(&self.work, DRAFT.as_bytes())).map_err(underneath)?;
        }
        if bytes > MAX_COPY {
            return Ok(Err(format!(
                "an edit, a change and a check work on copies of the workspace, which holds {bytes} \
                 bytes; the most is {MAX_COPY}. A plan with only reads still runs"
            )));
        }
        let start = self.read(&self.work, &|_| None).map_err(underneath)?;
        Ok(match start.odd() {
            Some(odd) => Err(format!("the workspace cannot be copied: {odd}")),
            None => Ok(start),
        })
    }

    fn change(&self, start: &Tree) -> Result<(bool, String), Fault> {
        let (fates, dids, lanes) = self.drive(start)?;
        let before = start.digest().map_err(Fault::Io)?;
        let kept = fates.iter().position(|f| *f == Fate::Kept);
        let mut first = String::new();
        match kept {
            None => {
                first += "nothing kept: no solution passed. The workspace is as it was.\n";
                let _ = writeln!(first, "tree: {before}");
            }
            Some(s) => {
                let lane = &lanes[self.lists.len() + s];
                let (Some(own), Some((to, left))) = (&lane.own, &lane.result) else {
                    return Err(Fault::Io(format!("solutions[{s}] is kept and has no copy")));
                };
                let now = self.read(&self.work, &|_| None).map_err(underneath)?;
                self.same(&now, start).map_err(underneath)?;
                start
                    .turn_into(to, &own.work(), &self.work, &self.dir.join("putting"))
                    .map_err(underneath)?;
                let is = self
                    .read(&self.work, &|p| start.0.get(p))
                    .map_err(underneath)?;
                self.same(&is, to).map_err(underneath)?;
                let after = to.digest().map_err(Fault::Io)?;
                let _ = writeln!(first, "kept: solutions[{s}]\ntree: {before} to {after}");
                let _ = writeln!(first, "changed: {}", paths(&start.differs(to)));
                if !left.is_empty() {
                    let left: Vec<&[u8]> = left.iter().map(Vec::as_slice).collect();
                    let left = paths(&left);
                    let _ = writeln!(first, "not carried over, outside scope: {left}");
                }
            }
        }
        lanes.into_iter().for_each(Lane::discard);
        Ok((kept.is_some(), self.report(&first, &fates, &dids)))
    }

    /// Refuses a tree that is not the one it must be, naming where.
    fn same(&self, is: &Tree, must: &Tree) -> Result<(), Fault> {
        match is.differs(must).as_slice() {
            [] => Ok(()),
            other => Err(Fault::Io(format!(
                "it is not the tree it must be, at {}",
                paths(other)
            ))),
        }
    }

    /// Reads a workspace and, with a kit, the draft beside it.
    fn read<'k>(
        &self,
        work: &Path,
        known: &dyn Fn(&[u8]) -> Option<&'k Node>,
    ) -> Result<Tree, Fault> {
        let mut tree = Tree::default();
        tree.add(work, b"", known)?;
        if self.on.kit {
            tree.add(work, DRAFT.as_bytes(), known)?;
        }
        Ok(tree)
    }

    // ------------------------------------------------------------ the loop

    /// Runs the core to its outcome.
    fn drive(&self, start: &Tree) -> Result<(Vec<Fate>, Dids, Vec<Lane>), Fault> {
        if self.changes_beside() {
            self.forget();
        }
        let mut core = WorkCore::new(self.plan, self.class);
        let mut dids = Dids::new();
        let mut events = String::new();
        let mut end_left = self.share;
        let mut lanes: Vec<Option<Lane>> = (0..self.lists.len() + self.plan.solutions.len())
            .map(|_| {
                Some(Lane {
                    left: self.share,
                    own: None,
                    checks: None,
                    result: None,
                })
            })
            .collect();
        let (tx, rx) = mpsc::channel();
        // A return joins the threads first: no step outlives the call.
        let fates = thread::scope(|scope| {
            loop {
                for id in core.start() {
                    let _ = writeln!(events, "start {}", self.name(id));
                    let Some(mut lane) = lanes[self.lane(id)].take() else {
                        return Err(Fault::Io(format!("{id:?} has no lane")));
                    };
                    if let StepId::Again { .. } = id {
                        lane.left = end_left;
                    }
                    let tx = tx.clone();
                    scope.spawn(move || {
                        let ran =
                            catch_unwind(AssertUnwindSafe(|| self.step(id, &mut lane, start)));
                        let ran = ran.unwrap_or_else(|_| {
                            Err(Fault::Io(format!("the thread of {id:?} panicked")))
                        });
                        // Nobody listens once the call has failed.
                        let _ = tx.send((id, lane, ran));
                    });
                }
                if let Some(fates) = core.outcome() {
                    return Ok(fates);
                }
                let (id, lane, ran) = rx.recv().map_err(|e| Fault::Io(e.to_string()))?;
                let did = ran?;
                let _ = write!(events, "{} {}", word(did.end), self.name(id));
                let _ = match &did.from {
                    Some(from) => writeln!(events, ", {NOT_RUN}{from}"),
                    None => writeln!(events),
                };
                if let StepId::Again { .. } = id {
                    end_left = lane.left;
                }
                lanes[self.lane(id)] = Some(lane);
                core.done(id, did.end).map_err(Fault::Io)?;
                dids.insert(id, did);
            }
        })?;
        write(&self.dir.join("events.txt"), events.as_bytes())?;
        Ok((fates, dids, lanes.into_iter().flatten().collect()))
    }

    fn lane(&self, id: StepId) -> usize {
        match id {
            StepId::Untouched { list, .. } => list,
            StepId::Step { solution, .. } | StepId::Again { solution, .. } => {
                self.lists.len() + solution
            }
        }
    }

    /// The solution and step an id is about. A list of last checks is that of
    /// the first solution that has it.
    fn place(&self, id: StepId) -> (usize, usize) {
        let last = |s: usize, check| (s, last_checks(&self.plan.solutions[s].steps) + check);
        match id {
            StepId::Step { solution, step } => (solution, step),
            StepId::Again { solution, check } => last(solution, check),
            StepId::Untouched { list, check } => {
                let first = self.of.iter().position(|l| *l == list).unwrap_or_default();
                last(first, check)
            }
        }
    }

    fn name(&self, id: StepId) -> String {
        let (s, t) = self.place(id);
        let how = match id {
            StepId::Step { .. } => "",
            StepId::Untouched { .. } => " on the untouched workspace",
            StepId::Again { .. } => " run again alone",
        };
        let kind = self.plan.solutions[s].steps[t].kind();
        format!("solutions[{s}].steps[{t}] {kind}{how}")
    }

    // ------------------------------------------------------------- a step

    /// Runs one step. An `Err` is a fault of the harness.
    fn step(&self, id: StepId, lane: &mut Lane, start: &Tree) -> Result<Did, Fault> {
        let (s, t) = self.place(id);
        let did = match &self.plan.solutions[s].steps[t] {
            Step::Read { run } => self.look(s, run, lane),
            Step::Check { run, expect } => self.check(id, run, expect, lane, start),
            Step::Edit { path, find, put } => self
                .own(s, start, lane)
                .and_then(|()| self.edit(path, find, put, lane)),
            Step::Change { run } => self
                .own(s, start, lane)
                .and_then(|()| self.change_step(run, lane)),
        };
        let mut did = match did {
            Err(Fault::Moved(what)) => Did::not(format!(
                "something a script started is still changing the files: {what}"
            )),
            other => other?,
        };
        if did.file.is_none() && !did.output.is_empty() {
            let file = self.file(id);
            write(&self.on.out.join("plan").join(&file), &did.output)?;
            did.file = Some(file);
        }
        // Copies nothing needs any more go now, not at the end of the call.
        let checks = match id {
            StepId::Untouched { list, .. } => self.lists[list].len(),
            _ => {
                let steps = &self.plan.solutions[s].steps;
                steps.len() - last_checks(steps)
            }
        };
        let ended = match id {
            StepId::Step { step, .. } => step + 1 == self.plan.solutions[s].steps.len(),
            StepId::Untouched { check, .. } | StepId::Again { check, .. } => check + 1 == checks,
        };
        if did.end != End::Passed || ended {
            lane.end_checks();
        }
        if did.end != End::Passed && matches!(id, StepId::Step { .. }) {
            lane.own.take().into_iter().for_each(discard);
        }
        Ok(did)
    }

    /// The file under `OUT/plan` for the output of a step.
    fn file(&self, id: StepId) -> String {
        let (s, t) = self.place(id);
        let how = match id {
            StepId::Step { .. } => "",
            StepId::Untouched { .. } => ".untouched",
            StepId::Again { .. } => ".again",
        };
        format!("{}/{s}.{t}{how}.out", self.number)
    }

    /// A copy of the workspace as the call found it, with what a part needs
    /// beside it.
    fn copy(&self, name: &str, start: &Tree) -> Result<Part, Fault> {
        let dir = self.dir.join(name);
        let part = Part {
            dir,
            tree: Tree::default(),
        };
        for d in [&part.dir, &part.work(), &part.dir.join("tmp")] {
            create(d)?;
        }
        if self.on.kit {
            // The kit is not in scope of any plan, so a link to it does.
            let link = part.dir.join("kit");
            std::os::unix::fs::symlink(self.on.out.join("kit"), &link)
                .map_err(|e| Fault::Io(format!("cannot make the link {}: {e}", link.display())))?;
            // Packet PACK-1: and the packs rendered beside it, for `load_pack`.
            let packs = self.on.out.join(crate::kit_pack::RUN_PACKS);
            if packs.is_dir() {
                let link = part.dir.join(crate::kit_pack::RUN_PACKS);
                std::os::unix::fs::symlink(&packs, &link).map_err(|e| {
                    Fault::Io(format!("cannot make the link {}: {e}", link.display()))
                })?;
            }
        }
        start.copy(&self.work, &part.work()).map_err(underneath)?;
        Ok(part)
    }

    /// The solution's own copy, made at its first step. A step that changes
    /// it ends the checks before it.
    fn own(&self, s: usize, start: &Tree, lane: &mut Lane) -> Result<(), Fault> {
        lane.end_checks();
        if lane.own.is_none() {
            let mut part = self.copy(&format!("solution-{s}"), start)?;
            part.tree = start.clone();
            lane.own = Some(part);
        }
        Ok(())
    }

    /// A clean copy for the checks of a lane: the workspace, with what the
    /// solution has changed in scope if there is any.
    fn clean(&self, id: StepId, start: &Tree, lane: &Lane) -> Result<Part, Fault> {
        let (s, _) = self.place(id);
        let name = match id {
            StepId::Untouched { list, .. } => format!("untouched-{list}"),
            StepId::Step { .. } => format!("solution-{s}-clean"),
            StepId::Again { .. } => format!("solution-{s}-again"),
        };
        let mut part = self.copy(&name, start)?;
        let to = match (&lane.result, &lane.own) {
            (Some((to, _)), Some(own)) => {
                start.turn_into(to, &own.work(), &part.work(), &part.dir.join("putting"))?;
                to
            }
            _ => start,
        };
        part.tree = self.read(&part.work(), &|p| start.0.get(p))?;
        self.same(&part.tree, to)?;
        Ok(part)
    }

    fn in_scope(&self, path: &[u8]) -> bool {
        self.plan.in_scope(&String::from_utf8_lossy(path))
    }

    /// The tree of a part after a step, and what in scope differs. A file in
    /// scope is always read; one outside it is taken to be the one it was
    /// when its length, permissions and time are.
    fn after(&self, part: &Part) -> Result<(Tree, Vec<Vec<u8>>), Fault> {
        let known = |p: &[u8]| part.tree.0.get(p).filter(|_| !self.in_scope(p));
        let tree = self.read(&part.work(), &known)?;
        let paths = part.tree.differs(&tree).into_iter();
        let paths = paths.filter(|p| self.in_scope(p)).map(<[u8]>::to_vec);
        let paths = paths.collect();
        Ok((tree, paths))
    }

    // ------------------------------------------------------------ the gates

    /// `read`: exits 0, or [`PIPE_CLOSED`], and prints something.
    fn look(&self, s: usize, run: &str, lane: &mut Lane) -> Result<Did, Fault> {
        let dir = self.dir.join(format!("solution-{s}"));
        if lane.own.is_none() {
            for d in [&dir, &dir.join("work"), &dir.join("tmp")] {
                create(d)?;
            }
            lane.own = Some(Part {
                dir: dir.clone(),
                tree: Tree::default(),
            });
        }
        let read = outputs(&self.on.out.join("plan"), self.number, s)?;
        let jail = also(self.jails.look.clone(), read, Vec::new());
        let mut did = self.script(&dir, &self.work, jail, run, lane)?;
        if did.exit == Some(PIPE_CLOSED) {
            did.end = End::Passed;
            did.why.clear();
        }
        if did.end == End::Passed && did.output.trim_ascii().is_empty() {
            did.end = End::Failed;
            did.why = "printed nothing".to_string();
        }
        Ok(did)
    }

    /// `edit`: `find` occurs exactly once, or is empty and the file is new.
    /// No part of the path is a link.
    fn edit(&self, path: &str, find: &str, put: &str, lane: &mut Lane) -> Result<Did, Fault> {
        let Some(part) = &mut lane.own else {
            return Err(Fault::Io("an edit has no copy to work in".to_string()));
        };
        let work = part.work();
        let node = |p: &str| part.tree.0.get(p.as_bytes());
        let above = path.match_indices('/').map(|(i, _)| &path[..i]);
        let above: Vec<&str> = above.filter(|d| *d != "..").collect();
        for d in above.iter().chain([&path]) {
            if let Some(Node::Link(_)) = node(d) {
                return Ok(Did::not(format!("{d} is a link; an edit follows none")));
            }
        }
        if path.split('/').any(|name| name.len() > tree::MAX_NAME) {
            let why = format!("{path} has a name longer than {} bytes", tree::MAX_NAME);
            return Ok(Did::not(why));
        }
        for d in &above {
            if !matches!(node(d), None | Some(Node::Dir { .. })) {
                return Ok(Did::not(format!("{d} is not a directory")));
            }
        }
        let file = at(&work, path.as_bytes());
        match (node(path), find.is_empty()) {
            (None, true) => {
                for d in above.iter().filter(|d| node(d).is_none()) {
                    tree::make_dir(&at(&work, d.as_bytes()))?;
                }
                tree::put(&file, put.as_bytes(), 0o644)?;
            }
            (Some(_), true) => {
                return Ok(Did::not(format!(
                    "{path} is there already; an empty `find` makes a new file"
                )))
            }
            (None, false) => return Ok(Did::not(format!("there is no file {path}"))),
            (Some(Node::File { mode, .. }), false) => {
                let was = tree::contents(&file)?;
                let mut all = was
                    .windows(find.len())
                    .enumerate()
                    .filter(|(_, w)| *w == find.as_bytes())
                    .map(|(i, _)| i);
                // The report names the first few; the rest are only counted.
                let places: Vec<usize> = all.by_ref().take(MAX_PATHS).collect();
                let count = places.len() + all.count();
                let (1, [place]) = (count, &places[..]) else {
                    return Ok(Did::not(occurs(path, &was, &places, count)));
                };
                let place = *place;
                let mut is = was[..place].to_vec();
                is.extend_from_slice(put.as_bytes());
                is.extend_from_slice(&was[place + find.len()..]);
                tree::put(&file, &is, *mode)?;
            }
            (Some(_), false) => return Ok(Did::not(format!("{path} is not a file"))),
        }
        part.tree = self.after(part)?.0;
        Ok(Did::passed())
    }

    /// `change`: exits 0, changes something in scope, and leaves nothing in
    /// scope that cannot be carried over.
    fn change_step(&self, run: &str, lane: &mut Lane) -> Result<Did, Fault> {
        let mut part = lane
            .own
            .take()
            .ok_or_else(|| Fault::Io("a change has no copy to work in".to_string()))?;
        self.forget();
        let ran = self.copied(&part, run, lane);
        let gated = ran.and_then(|mut did| {
            if did.end != End::Passed {
                return Ok(did);
            }
            if let Some(why) = self.too_large(&part)? {
                (did.end, did.why) = (End::Failed, why);
                return Ok(did);
            }
            let (tree, changed) = self.after(&part)?;
            let why = changed.iter().find_map(|p| match tree.0.get(p) {
                Some(Node::Link(_)) => Some(format!("{} is now a link", tree::one_line(p))),
                Some(Node::Odd(why)) => Some(format!("{} is now {why}", tree::one_line(p))),
                _ => None,
            });
            let other = part.tree.differs(&tree);
            did.why = match (why, changed.is_empty(), other.is_empty()) {
                (Some(why), _, _) => format!("{why}, which cannot be carried over"),
                (None, false, _) => String::new(),
                (None, true, true) => "exited with code 0 and changed nothing".to_string(),
                (None, true, false) => format!(
                    "changed nothing in scope, only {}, outside it",
                    paths(&other)
                ),
            };
            if !did.why.is_empty() {
                did.end = End::Failed;
            }
            part.tree = tree;
            Ok(did)
        });
        lane.own = Some(part);
        gated
    }

    /// `check`: runs in a clean copy, or not at all when it ran there before.
    fn check(
        &self,
        id: StepId,
        run: &str,
        expect: &[String],
        lane: &mut Lane,
        start: &Tree,
    ) -> Result<Did, Fault> {
        if lane.checks.is_none() {
            lane.result = match &lane.own {
                Some(own) if self.class == Class::Change => {
                    match start.with_changes(&own.tree, &|p| self.in_scope(p)) {
                        Ok(made) => Some(made),
                        Err(why) => return Ok(Did::not(why)),
                    }
                }
                _ => None,
            };
            let tree = lane.result.as_ref().map_or(start, |(to, _)| to);
            let named = Named::new(tree, self.args).map_err(Fault::Io)?;
            lane.checks = Some(Checks {
                named,
                before: self.ran_before(id, named)?,
                clean: None,
            });
        }
        let Some(mut checks) = lane.checks.take() else {
            return Err(Fault::Io("a check has no place to run in".to_string()));
        };
        checks.named = checks.named.then(run);
        let did = match checks.before.pop_front() {
            Some(did) => Ok(did),
            None => self.run_check(id, run, expect, lane, start, &mut checks),
        };
        lane.checks = Some(checks);
        did
    }

    /// The checks from `id` to the solution's next edit or change, as they
    /// ran in a copy of the same start: up to the first that does not pass,
    /// and none unless each of them did run.
    fn ran_before(&self, id: StepId, mut named: Named) -> Result<VecDeque<Did>, Fault> {
        let (s, t) = self.place(id);
        let mut before = VecDeque::new();
        let results = self.results();
        for step in &self.plan.solutions[s].steps[t..] {
            let (run, expect) = match step {
                Step::Check { run, expect } => (run, expect),
                Step::Read { .. } => continue,
                Step::Edit { .. } | Step::Change { .. } => break,
            };
            named = named.then(run);
            let Some(ran) = results.get(named) else {
                return Ok(VecDeque::new());
            };
            let output = ran.output(&self.on.out.join("plan")).map_err(Fault::Io)?;
            let mut did = self.judge(ran.exit, output, &ran.changed, expect);
            did.file = ran.file.clone();
            did.from = Some(ran.name.clone());
            let passed = did.end == End::Passed;
            before.push_back(did);
            if !passed {
                break;
            }
        }
        Ok(before)
    }

    fn run_check(
        &self,
        id: StepId,
        run: &str,
        expect: &[String],
        lane: &mut Lane,
        start: &Tree,
        checks: &mut Checks,
    ) -> Result<Did, Fault> {
        if checks.clean.is_none() {
            checks.clean = Some(self.clean(id, start, lane)?);
        }
        let Some(part) = &checks.clean else {
            return Err(Fault::Io("a check has no copy to run in".to_string()));
        };
        let did = self.copied(part, run, lane)?;
        let Some(exit) = did.exit else {
            return Ok(did);
        };
        let changed = match exit {
            0 => part.tree.changed_at(&part.work())?,
            _ => Vec::new(),
        };
        if self.on.recall && self.alone(id) {
            let ran = Ran {
                exit,
                changed: changed.clone(),
                output: sha256(&did.output),
                name: format!("{} in plan {}", self.name(id), self.number),
                file: (!did.output.is_empty()).then(|| self.file(id)),
            };
            self.results().put(checks.named, ran);
        }
        Ok(self.judge(exit, did.output, &changed, expect))
    }

    /// The gate of a check: it exits 0, prints every text of `expect`, and
    /// changes or removes nothing in scope that was there.
    fn judge(&self, exit: i32, output: Vec<u8>, changed: &[Vec<u8>], expect: &[String]) -> Did {
        let has = |text: &str| output.windows(text.len()).any(|w| w == text.as_bytes());
        let missing = expect.iter().find(|t| !has(t));
        let changed = changed.iter().map(Vec::as_slice);
        let changed: Vec<&[u8]> = changed.filter(|p| self.in_scope(p)).collect();
        let why = match (exit, missing) {
            (0, Some(text)) => format!("exited with code 0 and did not print {text:?}"),
            (0, None) if changed.is_empty() => String::new(),
            (0, None) => format!("changed {}, which is in scope", paths(&changed)),
            _ => exited(exit),
        };
        Did {
            end: match why.is_empty() {
                true => End::Passed,
                false => End::Failed,
            },
            why,
            output,
            ..Did::passed()
        }
    }

    /// Whether solutions run beside each other in this call.
    fn beside(&self) -> bool {
        self.plan.order == Order::Parallel && self.plan.solutions.len() > 1
    }

    /// Whether a `change` runs beside other solutions and may write where they
    /// all can. Which of them came first is then chance, so no result is used
    /// until each has ended.
    fn changes_beside(&self) -> bool {
        self.beside()
            && self.on.grants.write().len() != 0
            && self.has(|s| matches!(s, Step::Change { .. }))
    }

    /// Whether nothing else of the call runs while this check does. A list
    /// that every solution shares has them all waiting for it.
    fn alone(&self, id: StepId) -> bool {
        match id {
            StepId::Again { .. } => true,
            StepId::Untouched { .. } => {
                !self.beside() || (self.lists.len() == 1 && !self.changes_beside())
            }
            StepId::Step { .. } => !self.beside(),
        }
    }

    fn results(&self) -> MutexGuard<'_, Results> {
        self.results.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A `change` script may write in the paths every script shares, which no
    /// result is named by.
    fn forget(&self) {
        if self.on.grants.write().len() != 0 {
            self.results().forget();
        }
    }

    /// Runs a script in a copy.
    fn copied(&self, part: &Part, run: &str, lane: &mut Lane) -> Result<Did, Fault> {
        let draft = self.on.kit.then(|| part.dir.join("kit-draft"));
        let draft = draft.into_iter().collect();
        let jail = also(self.jails.copy.clone(), Vec::new(), draft);
        self.script(&part.dir, &part.work(), jail, run, lane)
    }

    /// Why what a `change` left is not read back: the harness has no jail, and
    /// each path in scope is written into the workspace as a file of its own.
    fn too_large(&self, part: &Part) -> Result<Option<String>, Fault> {
        let (mut scoped, mut all) = (0u64, 0u64);
        let mut count = |path: &[u8], len: u64| {
            all = all.saturating_add(len);
            if self.in_scope(path) {
                scoped = scoped.saturating_add(len);
            }
        };
        tree::lengths(&part.work(), b"", &mut count).map_err(underneath)?;
        if self.on.kit {
            let draft = part.dir.join("kit-draft");
            tree::lengths(&draft, DRAFT.as_bytes(), &mut count).map_err(underneath)?;
        }
        Ok(if scoped > MAX_COPY {
            Some(format!(
                "its scope then holds {scoped} bytes; the most is {MAX_COPY}"
            ))
        } else {
            (all > MAX_READ)
                .then(|| format!("its copy then holds {all} bytes; the most read is {MAX_READ}"))
        })
    }

    /// Runs a script with `dir/work` as its working directory and `dir/tmp`
    /// for temporary files, in the workspace `work` and in `jail`. It passes when it exits
    /// 0; what it took is taken from its lane's time.
    fn script(
        &self,
        dir: &Path,
        work: &Path,
        jail: Result<Jail, String>,
        run: &str,
        lane: &mut Lane,
    ) -> Result<Did, Fault> {
        let whole = self.share.as_secs_f64();
        let out_of_time = format!("ran out of time: its share of the call is {whole:.1} seconds");
        if lane.left.as_millis() == 0 {
            return Ok(Did {
                end: End::TimedOut,
                ..Did::not(out_of_time)
            });
        }
        let mut env = self.on.env.clone();
        env.push((b"WORK".to_vec(), work.as_os_str().as_bytes().to_vec()));
        for (name, text) in self.args {
            env.push((
                format!("ARG_{name}").into_bytes(),
                text.clone().into_bytes(),
            ));
        }
        let io = |e: OmError| Fault::Io(e.to_string());
        let jail = jail.and_then(|j| j.with_tmp(dir.join("tmp")));
        let executor = ProcessExecutor::new(ProcessConfig {
            working_dir: dir.join("work"),
            env,
            max_output_bytes: MAX_OUTPUT,
        })
        .and_then(|e| e.jailed(jail.map_err(OmError::Refused)?))
        .and_then(ProcessExecutor::supervised)
        .map_err(io)?;
        let command = Command {
            program: b"/bin/bash".to_vec(),
            args: ["-o", "pipefail", "-c", &format!("{BEFORE}{run}")]
                .map(|a| a.as_bytes().to_vec())
                .to_vec(),
        };
        let budget = Budget {
            wall_millis: lane.left.as_millis() as u64,
        };
        let started = Instant::now();
        let ran = executor.execute(&command, &budget).map_err(io)?;
        lane.left = lane.left.saturating_sub(started.elapsed());
        let (end, why) = match ran.ended {
            Ended::Exited(0) => (End::Passed, String::new()),
            Ended::Exited(code) => (End::Failed, exited(code)),
            Ended::TimedOut => (End::TimedOut, out_of_time),
            Ended::OutputLimit => {
                let why = format!("wrote more than {MAX_OUTPUT} bytes and was stopped");
                (End::Cut, why)
            }
            // A crash is how some programs fail, so it is a failure.
            Ended::Signaled => (End::Failed, "was ended by a signal".to_string()),
            Ended::ToolReturned | Ended::ToolFailed => {
                return Err(Fault::Io("a process ended as a tool call does".to_string()))
            }
        };
        Ok(Did {
            end,
            why,
            output: ran.output,
            exit: match ran.ended {
                Ended::Exited(code) => Some(code),
                _ => None,
            },
            ..Did::passed()
        })
    }

    // ---------------------------------------------------------- the report

    /// `first`, what came of each solution, and what the scripts printed.
    fn report(&self, first: &str, fates: &[Fate], dids: &Dids) -> String {
        let mut report = first.to_string();
        let kept = fates.iter().position(|f| *f == Fate::Kept);
        for (s, fate) in fates.iter().enumerate() {
            let what = match fate {
                Fate::Kept => "passed, and is in the workspace now".to_string(),
                Fate::Passed => match kept {
                    Some(k) => format!("passed; not needed, solutions[{k}] comes first"),
                    None => "passed".to_string(),
                },
                Fate::NotNeeded => "not started: one before it was kept".to_string(),
                Fate::ProvesNothing => "not run: its last checks pass on the untouched \
                                        workspace, so they would prove nothing"
                    .to_string(),
                Fate::Stopped(id, _) => {
                    let (name, why) = (self.name(*id), dids.get(id).map_or("", |d| &d.why));
                    match id {
                        StepId::Untouched { .. } => format!(
                            "not run: {name} {why}, so a pass would not show that the \
                             solution made it pass"
                        ),
                        _ => format!("did not pass: {name} {why}"),
                    }
                }
            };
            let _ = writeln!(report, "solutions[{s}]: {what}");
        }
        // The scripts whose output says something: a run on the untouched
        // workspace only where it is why a solution did not run, a run again
        // only where it did not pass.
        let shown: Vec<(StepId, &Did, String)> = dids
            .iter()
            .filter(|(id, did)| match id {
                StepId::Step { solution, step } => self.plan.solutions[*solution].steps[*step]
                    .script()
                    .is_some(),
                StepId::Again { .. } => did.end != End::Passed,
                StepId::Untouched { list, .. } => {
                    let is_why = |s: usize| {
                        matches!(
                            fates[s],
                            Fate::ProvesNothing | Fate::Stopped(StepId::Untouched { .. }, _)
                        )
                    };
                    let has = |s: usize| self.of[s] == *list && is_why(s);
                    (0..fates.len()).any(has)
                }
            })
            .map(|(id, did)| (*id, did, lossy(&did.output)))
            .collect();
        let outputs: Vec<&str> = shown.iter().map(|(_, _, text)| text.as_str()).collect();
        let mark = mark(&outputs).map_or(String::new(), |mark| {
            let _ = writeln!(
                report,
                "\nSome output below reads like this report. Only a heading or a cut of this \
                 report holds {mark}"
            );
            format!(" {mark}")
        });
        let head = |id, did: &Did| {
            let from = did.from.as_ref();
            let from = from.map(|f| format!(" ({NOT_RUN}{f}, on the same files)"));
            let (name, end) = (self.name(id), word(did.end));
            format!("\n== {name}: {end}{}{mark} ==\n", from.unwrap_or_default())
        };
        let heads: usize = shown.iter().map(|(id, did, _)| head(*id, did).len()).sum();
        let sizes: Vec<usize> = shown.iter().map(|(_, _, text)| text.len()).collect();
        // A cut output has a line that says so.
        let room = MAX_REPORT.saturating_sub(report.len() + heads + 160 * shown.len());
        let most = share_of(&sizes, room);
        for (id, did, text) in &shown {
            report += &head(*id, did);
            if text.is_empty() {
                report += "(no output)\n";
            } else if text.len() <= most {
                report += text;
            } else {
                let (from, to) = middle(text, most);
                let _ = write!(
                    report,
                    "{}\n[... {} of {} bytes are not shown here; all of them are in \
                     ../plan/{}{mark} ...]\n{}",
                    &text[..from],
                    to - from,
                    text.len(),
                    did.file.as_deref().unwrap_or_default(),
                    &text[to..]
                );
            }
            if !report.ends_with('\n') {
                report.push('\n');
            }
        }
        report
    }
}

/// A mark for the headings and cuts of a report, where some output reads like
/// one or like what is above them: it is in no output, and the same outputs
/// give the same mark. The words count anywhere in a line, because the report
/// cuts a long output, and what follows the cut starts a line.
fn mark(outputs: &[&str]) -> Option<String> {
    let own = [
        "solutions[",
        "kept:",
        "bytes are not shown here",
        "of this report holds",
    ];
    if !outputs.iter().any(|o| own.iter().any(|w| o.contains(w))) {
        return None;
    }
    let mut digest = sha256(outputs.concat().as_bytes());
    loop {
        let mark = digest.to_string()[..8].to_string();
        if !outputs.iter().any(|o| o.contains(&mark)) {
            return Some(mark);
        }
        digest = sha256(&digest.0);
    }
}

fn word(end: End) -> &'static str {
    match end {
        End::Passed => "passed",
        End::Failed => "did not pass",
        End::Cut => "wrote too much",
        End::TimedOut => "ran out of time",
    }
}

/// The files a read of solution `s` in call `number` may see under
/// `OUT/plan`: of each call before it, those directly in its folder (its
/// plan, report, events and step outputs); of its own call, only its own
/// solution's step outputs, since when another solution's step ends is
/// timing. No folder in a call's folder: the copies and temporary files.
fn outputs(plans: &Path, number: usize, s: usize) -> Result<Vec<PathBuf>, Fault> {
    let own = format!("{s}.");
    let mut out = Vec::new();
    for (call, kind) in entries(plans)? {
        if !kind.is_dir() {
            continue;
        }
        let name = call.file_name().unwrap_or_default().to_string_lossy();
        let Ok(n) = name.parse::<usize>() else {
            return Err(Fault::Io(format!("{} is no call's folder", call.display())));
        };
        if n > number {
            continue;
        }
        for (file, kind) in entries(&call)? {
            let name = file.file_name().unwrap_or_default().to_string_lossy();
            let mine = name.starts_with(&own) && name.ends_with(".out");
            if kind.is_file() && (n < number || mine) {
                out.push(file);
            }
        }
    }
    Ok(out)
}

/// The entries of `dir`, each with its kind as the listing gives it. Another
/// solution of the call removes its folder at any moment
/// ([`discard`]): an entry gone before its kind is read is not there, and
/// leaves no fault. Any other error is one.
fn entries(dir: &Path) -> Result<Vec<(PathBuf, fs::FileType)>, Fault> {
    let fault = |e: std::io::Error| Fault::Io(format!("cannot list {}: {e}", dir.display()));
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).map_err(fault)? {
        let entry = entry.map_err(fault)?;
        match entry.file_type() {
            Ok(kind) => out.push((entry.path(), kind)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                let at = entry.path();
                return Err(Fault::Io(format!("cannot read {}: {e}", at.display())));
            }
        }
    }
    Ok(out)
}

/// Removes a copy. One that cannot be removed only takes room, so the call
/// goes on and the operator is told.
fn discard(part: Part) {
    if let Err(e) = tree::remove(&part.dir) {
        println!("work: a copy is left behind: {e}");
    }
}

fn occurs(path: &str, text: &[u8], places: &[usize], count: usize) -> String {
    if places.is_empty() {
        return format!("`find` does not occur in {path}; it must be there exactly once");
    }
    let line = |i: &usize| 1 + text[..*i].iter().filter(|b| **b == b'\n').count();
    let lines: Vec<String> = places.iter().map(|i| line(i).to_string()).collect();
    let more = if count > places.len() {
        " and more"
    } else {
        ""
    };
    format!(
        "`find` occurs {} times in {path}, on lines {}{more}; it must be there exactly once",
        count,
        lines.join(", ")
    )
}

/// The paths of a line: not what is under one named already, and at most
/// [`MAX_PATHS`]. They are ascending.
fn paths(all: &[&[u8]]) -> String {
    let mut named: Vec<&[u8]> = Vec::new();
    for path in all {
        let under = |up: &&[u8]| path.strip_prefix(*up).is_some_and(|r| r.starts_with(b"/"));
        if !named.iter().any(under) {
            named.push(path);
        }
    }
    let shown: Vec<String> = named
        .iter()
        .take(MAX_PATHS)
        .map(|p| tree::one_line(p))
        .collect();
    match named.len().saturating_sub(MAX_PATHS) {
        0 => shown.join(", "),
        n => format!("{} and {n} more", shown.join(", ")),
    }
}

/// The most bytes each text may have so that all of them fit in `room`: a
/// text shorter than its share leaves the rest to the others.
fn share_of(sizes: &[usize], mut room: usize) -> usize {
    let mut sizes = sizes.to_vec();
    sizes.sort_unstable();
    for (i, size) in sizes.iter().enumerate() {
        let share = room / (sizes.len() - i);
        if *size > share {
            return share;
        }
        room -= size;
    }
    usize::MAX
}

/// The bytes to leave out of the middle of `text` so that at most `keep` are
/// left, at character boundaries.
fn middle(text: &str, keep: usize) -> (usize, usize) {
    let (mut from, mut to) = (keep / 2, text.len() - keep / 2);
    while !text.is_char_boundary(from) {
        from -= 1;
    }
    while !text.is_char_boundary(to) {
        to += 1;
    }
    (from, to)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_cut_leaves_no_more_than_it_may_keep() {
        assert_eq!(super::middle("\u{1f600}\u{1f600}", 4), (0, 8));
    }
}
