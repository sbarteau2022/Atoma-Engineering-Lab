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
//!   what the solution has changed in scope, and nothing else. Checks that
//!   follow each other share one.
//!
//! The copies of a call are under `OUT/plan/N/`, are granted to no other
//! step's jail and are removed when they are no longer needed. The draft of
//! the run's kit is copied with the workspace. The paths of `--shell-write`
//! are not: every solution writes the same ones.
//!
//! # What a call leaves
//!
//! `OUT/plan/N/plan.bin` is written before anything runs (and `args.bin`, for
//! a kit tool); `report.txt` is the call's result; `events.txt` is every start
//! and end in the order they came, which is all the core decided from; and
//! `S.T*.out` is the whole output of a step the report had to cut. The report
//! holds no time and no path outside the run, so the same ends give the same
//! report.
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

use crate::tree::{self, at, Fault, Node, Tree};
use crate::work_core::{check_lists, last_checks, End, Fate, StepId, WorkCore};
use om_harness::ir::harness::{Budget, Command, Ended, ToolId};
use om_harness::ir::work_plan::{decode_args, Class, KitTool, Step, WorkPlan, DRAFT};
use om_harness::{
    sha256, CallLimits, Executor, Jail, ProcessConfig, ProcessExecutor, ToolTransport,
    TransportReply,
};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// Hashed first in the runner's identity.
pub const RUNNER_SCHEME: &str = "om-loop work runner v1";
/// The largest workspace a change plan copies, in bytes of its files.
pub const MAX_COPY: u64 = 512 << 20;
/// Most bytes a script may write to its output.
pub const MAX_OUTPUT: u64 = 1 << 20;
/// Most bytes of a report.
pub const MAX_REPORT: usize = 15_000;
/// Most paths a line of a report names.
const MAX_PATHS: usize = 12;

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
    /// What every script may read, and what it may write, beyond its copy.
    pub read: Vec<PathBuf>,
    pub write: Vec<PathBuf>,
    /// Whether the run has a kit: `OUT/kit` and `OUT/kit-draft`.
    pub kit: bool,
    /// The tools: the one whose calls are plans (no `KitTool`), and the
    /// kit's.
    pub tools: Vec<(ToolId, Option<KitTool>)>,
}

pub struct WorkRunner {
    on: WorkConfig,
    identity: Digest32,
    calls: usize,
}

impl WorkRunner {
    /// Refuses a run directory that holds `plan` already.
    pub fn open(on: WorkConfig) -> Result<WorkRunner, String> {
        let plans = on.out.join("plan");
        fs::create_dir(&plans).map_err(|e| format!("cannot create {}: {e}", plans.display()))?;
        let identity = identity(&on)?;
        Ok(WorkRunner {
            on,
            identity,
            calls: 0,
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
    for (kind, paths) in [("read", &on.read), ("write", &on.write)] {
        for path in paths {
            put(kind.as_bytes());
            let path = path.strip_prefix(&on.out).unwrap_or(path);
            put(path.as_os_str().as_bytes());
        }
    }
    put(if on.kit { b"kit" } else { b"no kit" });
    let jail = Jail::new(Vec::new(), Vec::new())?;
    for n in [jail.handled(), MAX_COPY, MAX_OUTPUT, MAX_REPORT as u64] {
        put(&n.to_le_bytes());
    }
    for (tool, _) in &on.tools {
        put(&tool.name.0);
        put(&tool.schema.0);
    }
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
            number: self.calls,
            dir: self.on.out.join("plan").join(self.calls.to_string()),
            work: self.on.out.join("work"),
            plan: &plan,
            class,
            args: &args,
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
    number: usize,
    /// `OUT/plan/N`.
    dir: PathBuf,
    work: PathBuf,
    plan: &'a WorkPlan,
    class: Class,
    args: &'a [(String, String)],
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
    /// The clean copy the last check ran in.
    clean: Option<Part>,
    /// The workspace with what the solution changed in scope, and what it
    /// changed elsewhere.
    result: Option<(Tree, Vec<Vec<u8>>)>,
}

impl Lane {
    fn discard(self) {
        self.own.into_iter().chain(self.clean).for_each(discard);
    }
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
}

impl Did {
    fn not(why: impl Into<String>) -> Did {
        Did {
            end: End::Failed,
            why: why.into(),
            output: Vec::new(),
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

fn lossy(path: &[u8]) -> String {
    String::from_utf8_lossy(path).into_owned()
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
            Class::Look => {
                let (fates, dids, lanes) = self.drive(&Tree::default())?;
                lanes.into_iter().for_each(Lane::discard);
                let passed = fates.iter().all(|f| *f == Fate::Passed);
                let first = match passed {
                    true => "passed: every read passed\n",
                    false => "did not pass: not every read passed\n",
                };
                (passed, self.report(first.to_string(), &fates, &dids)?)
            }
            Class::Change => match self.start()? {
                Err(why) => (false, format!("not started: {why}\n")),
                Ok(start) => self.change(&start)?,
            },
        };
        write(&self.dir.join("report.txt"), report.as_bytes())?;
        Ok((passed, report.into_bytes()))
    }

    /// The workspace and the kit's draft, or why they cannot be copied.
    fn start(&self) -> Result<Result<Tree, String>, Fault> {
        let mut bytes = tree::size(&self.work).map_err(underneath)?;
        if self.on.kit {
            bytes += tree::size(&at(&self.work, DRAFT.as_bytes())).map_err(underneath)?;
        }
        if bytes > MAX_COPY {
            return Ok(Err(format!(
                "a plan that changes files works on copies of the workspace, which holds {bytes} \
                 bytes; the most is {MAX_COPY}. A plan that only reads still runs"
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
                    .turn_into(to, &own.work(), &self.work)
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
        Ok((kept.is_some(), self.report(first, &fates, &dids)?))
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
        let mut core = WorkCore::new(self.plan, self.class);
        let mut dids = Dids::new();
        let mut events = String::new();
        let mut end_left = self.share;
        let mut lanes: Vec<Option<Lane>> = (0..self.lists.len() + self.plan.solutions.len())
            .map(|_| {
                Some(Lane {
                    left: self.share,
                    own: None,
                    clean: None,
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
                let _ = writeln!(events, "{} {}", word(did.end), self.name(id));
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
        let last = |s: usize, check| (s, last_checks(&self.plan.solutions[s]) + check);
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
        let kind = self.plan.solutions[s][t].kind();
        format!("solutions[{s}][{t}] {kind}{how}")
    }

    // ------------------------------------------------------------- a step

    /// Runs one step. An `Err` is a fault of the harness.
    fn step(&self, id: StepId, lane: &mut Lane, start: &Tree) -> Result<Did, Fault> {
        let (s, t) = self.place(id);
        let step = &self.plan.solutions[s][t];
        let did = match (id, step) {
            (_, Step::Read { run }) => self.look(s, run, lane),
            (StepId::Untouched { list, .. }, Step::Check { run, expect }) => {
                let name = format!("untouched-{list}");
                self.untouched(&name, start, lane)
                    .and_then(|()| self.check(run, expect, lane))
            }
            (_, Step::Check { run, expect }) => {
                let again = matches!(id, StepId::Again { .. });
                let name = format!("solution-{s}-{}", if again { "again" } else { "clean" });
                match self.clean(&name, start, lane) {
                    Ok(Ok(())) => self.check(run, expect, lane),
                    Ok(Err(why)) => Ok(Did::not(why)),
                    Err(e) => Err(e),
                }
            }
            (_, Step::Edit { path, find, put }) => self
                .own(s, start, lane)
                .and_then(|()| self.edit(path, find, put, lane)),
            (_, Step::Change { run }) => self
                .own(s, start, lane)
                .and_then(|()| self.change_step(run, lane)),
        };
        let did = match did {
            Err(Fault::Moved(what)) => Did::not(format!(
                "something a script started is still changing the files: {what}"
            )),
            other => other?,
        };
        // Copies nothing needs any more go now, not at the end of the call.
        let checks = match id {
            StepId::Untouched { list, .. } => self.lists[list].len(),
            _ => self.plan.solutions[s].len() - last_checks(&self.plan.solutions[s]),
        };
        let ended = match id {
            StepId::Step { step, .. } => step + 1 == self.plan.solutions[s].len(),
            StepId::Untouched { check, .. } | StepId::Again { check, .. } => check + 1 == checks,
        };
        if did.end != End::Passed || ended {
            lane.clean.take().into_iter().for_each(discard);
        }
        if did.end != End::Passed && matches!(id, StepId::Step { .. }) {
            lane.own.take().into_iter().for_each(discard);
        }
        Ok(did)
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
        }
        start.copy(&self.work, &part.work()).map_err(underneath)?;
        Ok(part)
    }

    fn untouched(&self, name: &str, start: &Tree, lane: &mut Lane) -> Result<(), Fault> {
        if lane.clean.is_none() {
            let mut part = self.copy(name, start)?;
            part.tree = self.read(&part.work(), &|p| start.0.get(p))?;
            self.same(&part.tree, start)?;
            lane.clean = Some(part);
        }
        Ok(())
    }

    /// The solution's own copy, made at its first step. A step that changes
    /// it ends the clean copy made before.
    fn own(&self, s: usize, start: &Tree, lane: &mut Lane) -> Result<(), Fault> {
        lane.clean.take().into_iter().for_each(discard);
        if lane.own.is_none() {
            let mut part = self.copy(&format!("solution-{s}"), start)?;
            part.tree = start.clone();
            lane.own = Some(part);
        }
        Ok(())
    }

    /// A clean copy with what the solution has changed in scope, unless the
    /// check before this one left it. `Err` inside: why what it changed cannot
    /// be carried over.
    fn clean(
        &self,
        name: &str,
        start: &Tree,
        lane: &mut Lane,
    ) -> Result<Result<(), String>, Fault> {
        if lane.clean.is_some() {
            return Ok(Ok(()));
        }
        let Some(own) = &lane.own else {
            return Err(Fault::Io(format!("{name} has nothing to copy")));
        };
        let (to, left) = match start.with_changes(&own.tree, &|p| self.in_scope(p)) {
            Ok(made) => made,
            Err(why) => return Ok(Err(why)),
        };
        let mut part = self.copy(name, start)?;
        start.turn_into(&to, &own.work(), &part.work())?;
        part.tree = self.read(&part.work(), &|p| start.0.get(p))?;
        self.same(&part.tree, &to)?;
        lane.clean = Some(part);
        lane.result = Some((to, left));
        Ok(Ok(()))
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

    /// `read`: exits 0 and prints something.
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
        let mut read = vec![self.work.clone(), self.on.out.join("plan")];
        read.extend(self.on.write.iter().cloned());
        if self.on.kit {
            read.push(self.on.out.join("kit-draft"));
        }
        let mut did = self.script(&dir, &self.work, read, Vec::new(), run, lane)?;
        if did.end == End::Passed && did.output.trim_ascii().is_empty() {
            did.end = End::Failed;
            did.why = "exited with code 0 and printed nothing".to_string();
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
                let places: Vec<usize> = was
                    .windows(find.len())
                    .enumerate()
                    .filter(|(_, w)| *w == find.as_bytes())
                    .map(|(i, _)| i)
                    .collect();
                let [place] = places[..] else {
                    return Ok(Did::not(occurs(path, &was, &places)));
                };
                let mut is = was[..place].to_vec();
                is.extend_from_slice(put.as_bytes());
                is.extend_from_slice(&was[place + find.len()..]);
                tree::put(&file, &is, *mode)?;
            }
            (Some(_), false) => return Ok(Did::not(format!("{path} is not a file"))),
        }
        part.tree = self.after(part)?.0;
        Ok(Did {
            end: End::Passed,
            why: String::new(),
            output: Vec::new(),
        })
    }

    /// `change`: exits 0, changes something in scope, and leaves nothing in
    /// scope that cannot be carried over.
    fn change_step(&self, run: &str, lane: &mut Lane) -> Result<Did, Fault> {
        let mut part = lane
            .own
            .take()
            .ok_or_else(|| Fault::Io("a change has no copy to work in".to_string()))?;
        let ran = self.copied(&part, run, lane);
        let gated = ran.and_then(|mut did| {
            if did.end != End::Passed {
                return Ok(did);
            }
            let (tree, changed) = self.after(&part)?;
            let why = changed.iter().find_map(|p| match tree.0.get(p) {
                Some(Node::Link(_)) => Some(format!("{} is now a link", lossy(p))),
                Some(Node::Odd(why)) => Some(format!("{} is now {why}", lossy(p))),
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

    /// `check`: exits 0, prints every text of `expect`, and changes or
    /// removes nothing in scope that was there.
    fn check(&self, run: &str, expect: &[String], lane: &mut Lane) -> Result<Did, Fault> {
        let mut part = lane
            .clean
            .take()
            .ok_or_else(|| Fault::Io("a check has no copy to run in".to_string()))?;
        let ran = self.copied(&part, run, lane);
        let gated = ran.and_then(|mut did| {
            if did.end != End::Passed {
                return Ok(did);
            }
            let has = |text: &str| did.output.windows(text.len()).any(|w| w == text.as_bytes());
            let missing = expect.iter().find(|t| !has(t));
            let (tree, changed) = self.after(&part)?;
            let was = |p: &&Vec<u8>| part.tree.0.contains_key(*p);
            let changed: Vec<&[u8]> = changed.iter().filter(was).map(Vec::as_slice).collect();
            if let Some(text) = missing {
                did.why = format!("exited with code 0 and did not print {text:?}");
            } else if !changed.is_empty() {
                did.why = format!("changed {}, which is in scope", paths(&changed));
            }
            if !did.why.is_empty() {
                did.end = End::Failed;
            }
            part.tree = tree;
            Ok(did)
        });
        lane.clean = Some(part);
        gated
    }

    /// Runs a script in a copy.
    fn copied(&self, part: &Part, run: &str, lane: &mut Lane) -> Result<Did, Fault> {
        let mut write = self.on.write.clone();
        if self.on.kit {
            write.push(part.dir.join("kit-draft"));
        }
        self.script(&part.dir, &part.work(), Vec::new(), write, run, lane)
    }

    /// Runs a script with `dir/work` as its working directory and `dir/tmp`
    /// for temporary files, in the workspace `work`. It passes when it exits
    /// 0; what it took is taken from its lane's time.
    fn script(
        &self,
        dir: &Path,
        work: &Path,
        mut read: Vec<PathBuf>,
        write: Vec<PathBuf>,
        run: &str,
        lane: &mut Lane,
    ) -> Result<Did, Fault> {
        let whole = self.share.as_secs_f64();
        let out_of_time = format!("ran out of time: its share of the call is {whole:.1} seconds");
        if lane.left.as_millis() == 0 {
            return Ok(Did {
                end: End::TimedOut,
                why: out_of_time,
                output: Vec::new(),
            });
        }
        read.extend(self.on.read.iter().cloned());
        if self.on.kit {
            read.push(self.on.out.join("kit"));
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
        let jail = Jail::new(read, write).and_then(|j| j.with_tmp(dir.join("tmp")));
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
            tool_calls: 1,
            wall_millis: lane.left.as_millis() as u64,
        };
        let started = Instant::now();
        let ran = executor.execute(&command, &budget).map_err(io)?;
        lane.left = lane.left.saturating_sub(started.elapsed());
        let (end, why) = match ran.ended {
            Ended::Exited(0) => (End::Passed, String::new()),
            Ended::Exited(code) => (End::Failed, format!("exited with code {code}")),
            Ended::TimedOut => (End::TimedOut, out_of_time),
            Ended::OutputLimit => {
                let why = format!("wrote more than {MAX_OUTPUT} bytes and was stopped");
                (End::Failed, why)
            }
            Ended::Signaled => (End::Failed, "was ended by a signal".to_string()),
            Ended::ToolReturned | Ended::ToolFailed => {
                return Err(Fault::Io("a process ended as a tool call does".to_string()))
            }
        };
        Ok(Did {
            end,
            why,
            output: ran.output,
        })
    }

    // ---------------------------------------------------------- the report

    /// `first`, what came of each solution, and what the scripts printed.
    fn report(&self, first: String, fates: &[Fate], dids: &Dids) -> Result<String, Fault> {
        let mut report = first;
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
                    let why = dids.get(id).map_or("", |d| &d.why);
                    format!("did not pass: {} {why}", self.name(*id))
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
                StepId::Step { solution, step } => {
                    self.plan.solutions[*solution][*step].script().is_some()
                }
                StepId::Again { .. } => did.end != End::Passed,
                StepId::Untouched { list, .. } => {
                    let has = |s: usize| self.of[s] == *list && fates[s] == Fate::ProvesNothing;
                    (0..fates.len()).any(has)
                }
            })
            .map(|(id, did)| (*id, did, lossy(&did.output)))
            .collect();
        let head = |id, did: &Did| format!("\n== {}: {} ==\n", self.name(id), word(did.end));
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
                let (s, t) = self.place(*id);
                let how = match id {
                    StepId::Step { .. } => "",
                    StepId::Untouched { .. } => ".untouched",
                    StepId::Again { .. } => ".again",
                };
                let file = format!("{s}.{t}{how}.out");
                write(&self.dir.join(&file), &did.output)?;
                let (from, to) = middle(text, most);
                let _ = write!(
                    report,
                    "{}\n[... {} of {} bytes are not shown here; all of them are in \
                     ../plan/{}/{file} ...]\n{}",
                    &text[..from],
                    to - from,
                    text.len(),
                    self.number,
                    &text[to..]
                );
            }
            if !report.ends_with('\n') {
                report.push('\n');
            }
        }
        Ok(report)
    }
}

fn word(end: End) -> &'static str {
    match end {
        End::Passed => "passed",
        End::Failed => "did not pass",
        End::TimedOut => "ran out of time",
    }
}

/// Removes a copy. One that cannot be removed only takes room, so the call
/// goes on and the operator is told.
fn discard(part: Part) {
    if let Err(e) = tree::remove(&part.dir) {
        println!("work: a copy is left behind: {e}");
    }
}

fn occurs(path: &str, text: &[u8], places: &[usize]) -> String {
    if places.is_empty() {
        return format!("`find` does not occur in {path}; it must be there exactly once");
    }
    let line = |i: &usize| 1 + text[..*i].iter().filter(|b| **b == b'\n').count();
    let lines: Vec<String> = places
        .iter()
        .take(MAX_PATHS)
        .map(|i| line(i).to_string())
        .collect();
    let more = if places.len() > MAX_PATHS {
        " and more"
    } else {
        ""
    };
    format!(
        "`find` occurs {} times in {path}, on lines {}{more}; it must be there exactly once",
        places.len(),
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
    let shown: Vec<String> = named.iter().take(MAX_PATHS).map(|p| lossy(p)).collect();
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
